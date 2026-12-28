#!/usr/bin/env python3
"""Wave M6-A Adversarial TDD RED & Algorithm-G CCT Suite.

Target: `features/grouped-moe/src/imma_repack.hip`
Scope : 0-ULP Hyper-Connection (GR) Weight Sharing (r2/r4) + Zero-CTA Skipping + 10x4x512 2-deep.

Ordered Requirements (N = 10):
  R1.1 (R1_SKIP_ZERO / R1_STRIDE):
       `imma_gr_fused_norm_down_and_up_gate_mean` computes `n_act = fused_inj ? (hc_lr + 4) : hc_lr`;
       `20x4x256` (r1 & r2) launches `pgrid.x = (n_act + 15) / 16` (or `>> 4`);
       `10x4x512` launches `pgrid.x = (n_act + 31) / 32` (or `>> 5`);
       ALL down and up kernels MUST still receive `n_pad` (NEVER `n_act`) as the `partials` stride.
  R1.2 (R1_10X4_2DEEP / R1_10X4_SYNC / R1_10X4_MEM):
       `imma_gr_fused_moe_combine_norm_down_10x4x512_kernel` adds 2-deep prefetch
       (`cur/nxt` + `#pragma unroll 1` + `(kt + 4 < k128_seg/k64_seg)` tail guard) in BOTH
       `IS_U4` and `!IS_U4` branches, keeping static SMEM <= 2,180 B, 0-LMEM, 0-atomic, and all
       `rbuf` + post-K-loop `sm.sx -> sm.red` `__syncthreads()` intact.
  R2.1 (R2_GUARD / R2_SMEM / R2_LMEM / R2_ATOMIC):
       `imma_gr_finish_up_gate_mean_32x256_rN_kernel<int R, bool IS_U4_UP, bool UPDATE_R>`
       inside `#if defined(__MUSA_BUILD__)`, `__launch_bounds__(256, 4)`, 0-atomic, 0-LMEM,
       static SMEM <= 1,088 B (R=2) and <= 1,664 B (R=4) (far below 2,540 B S80 4-Cluster budget).
  R2.2 (R2_PHASE1_SYNC / R2_2DEEP / R2_SHARED_META / R2_OOB):
       Phase 1 per-row prep ends with a convergent `__syncthreads()` OUTSIDE `if (r < m_rows)`
       (protecting `sm.prep` cross-row WAR and `s_lo` RAW; NO bare `__syncthreads()` inside
       `if (r < m_rows)` or thread-divergent guards); Phase 2 1-pass shared-weight ping-pong
       2-deep (`wA`/`wB` with `kt + 1 < k128/k64`); Phase 3 reads `wu_sums[mr]`/`wu_scales[mr]`
       once shared across rows; odd tail `m_rows < R` strictly 0-OOB on all global arrays.
  R3.1 (R3_GUARD / R3_SMEM / R3_LMEM / R3_ATOMIC):
       `imma_gr_fused_norm_down_20x4x256_r2_kernel<bool IS_U4, bool WRITE_PREV>`
       inside `#if defined(__MUSA_BUILD__)`, `__launch_bounds__(256, 4)`, 0-atomic, 0-LMEM,
       static SMEM <= 2,240 B (`sm` union `sx[512]` / `red{sr_a0[64],sr_a1[64],sr_w[64]}` +
       independent `s_wrms[16]/s_wmax[8]/s_wsum[8]`).
  R3.2 (R3_SMOOTH_ORDER / R3_ROW_SYNC / R3_2PASS_SYNC / R3_RED_WAR / R3_OOB):
       Row 0 & Row 1 write `gr_xn` strictly BEFORE `w_smooth` (`CF-03` invariant);
       convergent `__syncthreads()` between Row 0 and Row 1 strictly OUTSIDE `if (m_rows >= 2)`;
       Zero-Reload 2-Pass K-Half with cross-barrier Pass-1 first-tile prefetch and dual
       convergent `__syncthreads()` around Pass 0 -> Pass 1 swap; convergent `__syncthreads()`
       after K-loop before writing `sm.red` (`sm.sx -> sm.red` WAR); `m_rows == 1` strictly 0-OOB.
  R4   (R4_ENV_DEFAULT / R4_DISPATCH / R4_R1_RETAINED):
       `HERD_MUSA_GR_SHARE_WEIGHTS` defaults ON (`=0` falls back to `r1`);
       `rows == 1` -> `r1`; `rows >= 2 && !do_moe && share_on` -> `20x4x256_r2` (`z=(rows+1)>>1`);
       `rows == 2 && share_on` -> `32x256_rN<2>`; `rows >= 3 && share_on` -> `32x256_rN<4>`
       (`y=(rows+3)/4`); original `r1` kernels retained intact.
  R5   (CCT + 0-ULP IEEE-754 Oracle + >=10 Adversarial Counterexamples + Meta-QA 2 Goldens / 20 Mutants).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import random
import re
import struct
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[3]
REPACK_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"


# =============================================================================
# 1. C++ / HIP Lexical & Structural Helpers (Anti-Fragile, Comment/String Safe)
# =============================================================================

_TYPE_SIZE_ALIGN: dict[str, tuple[int, int]] = {
    "uint8_t": (1, 1),
    "int8_t": (1, 1),
    "unsigned char": (1, 1),
    "char": (1, 1),
    "bool": (1, 1),
    "uint16_t": (2, 2),
    "int16_t": (2, 2),
    "unsigned short": (2, 2),
    "short": (2, 2),
    "__half": (2, 2),
    "uint32_t": (4, 4),
    "int32_t": (4, 4),
    "unsigned int": (4, 4),
    "unsigned": (4, 4),
    "int": (4, 4),
    "float": (4, 4),
    "__half2": (4, 4),
    "uint64_t": (8, 8),
    "int64_t": (8, 8),
    "unsigned long long": (8, 8),
    "long long": (8, 8),
    "double": (8, 8),
    "uint2": (8, 8),
    "float2": (8, 8),
    "uint4": (16, 16),
    "int4": (16, 16),
    "float4": (16, 16),
}

_ATOMIC_RE = re.compile(
    r"\b(?:atomicAdd|atomicSub|atomicExch|atomicMin|atomicMax|atomicInc|atomicDec|"
    r"atomicCAS|atomicAnd|atomicOr|atomicXor)\s*\("
)

_SYNC_CALL_RE = re.compile(r"\b__syncthreads\s*\(\s*\)")
_BLOCK_SHFL_RE = re.compile(r"\bimma_block_(?:max|sum_u|sum_f)_(?:256|512)_shfl\s*\(")


def strip_comments_and_strings(src: str) -> str:
    """Replace comments and string/char literals with spaces while preserving line layout."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif c == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
        elif c in ('"', "'"):
            quote = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                if ch == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if ch == quote:
                    out.append(ch)
                    i += 1
                    break
                out.append("\n" if ch == "\n" else " ")
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def find_matching_delim(text: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    if open_idx < 0 or open_idx >= len(text) or text[open_idx] != open_ch:
        return -1
    depth = 0
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return idx
    return -1


def is_inside_musa_guard(clean_src: str, pos: int) -> bool:
    """Nesting-safe preprocessor stack check for `#if defined(__MUSA_BUILD__)`."""
    stack: list[bool] = []
    offset = 0
    for line in clean_src.splitlines(keepends=True):
        if offset > pos:
            break
        s = line.strip()
        if s.startswith("#"):
            m_if = re.match(r"^#\s*(if|ifdef|ifndef)\b(.*)", s)
            m_elif = re.match(r"^#\s*elif\b(.*)", s)
            m_else = re.match(r"^#\s*else\b", s)
            m_end = re.match(r"^#\s*endif\b", s)
            if m_if:
                kw, expr = m_if.group(1), m_if.group(2)
                is_musa = (
                    (kw == "ifdef" and bool(re.search(r"\b__MUSA_BUILD__\b", expr)))
                    or (
                        kw == "if"
                        and bool(re.search(r"defined\s*\(?\s*__MUSA_BUILD__\s*\)?", expr))
                        and not bool(re.search(r"!\s*defined\s*\(?\s*__MUSA_BUILD__\s*\)?", expr))
                    )
                )
                stack.append(is_musa)
            elif m_elif and stack:
                expr = m_elif.group(1)
                stack[-1] = (
                    bool(re.search(r"defined\s*\(?\s*__MUSA_BUILD__\s*\)?", expr))
                    and not bool(re.search(r"!\s*defined\s*\(?\s*__MUSA_BUILD__\s*\)?", expr))
                )
            elif m_else and stack:
                stack[-1] = False
            elif m_end and stack:
                stack.pop()
        offset += len(line)
    return any(stack)


@dataclass(frozen=True)
class FuncDef:
    name: str
    header: str
    body: str
    start: int
    end: int


def extract_function_def(clean_src: str, name: str, require_global: bool = False) -> FuncDef | None:
    """Locate a function/kernel definition (never matching forward declarations or calls)."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean_src):
        # Reject call sites preceded by '.', '->', '=', 'return', '<<<' etc., or with template args after name.
        open_p = m.end() - 1
        close_p = find_matching_delim(clean_src, open_p, "(", ")")
        if close_p < 0:
            continue
        after_p = clean_src[close_p + 1 :]
        m_brace = re.match(r"\s*(?:noexcept\s*)?(?:const\s*)?\{", after_p)
        if not m_brace:
            continue
        brace_open = close_p + 1 + m_brace.end() - 1
        brace_close = find_matching_delim(clean_src, brace_open, "{", "}")
        if brace_close < 0:
            continue
        # Walk backwards up to 500 chars to grab template / __global__ / return type header.
        win_start = max(0, m.start() - 500)
        prefix = clean_src[win_start : m.start()]
        # Trim prefix at the previous top-level ';' or '}' or preprocessor line.
        cut = max(prefix.rfind(";"), prefix.rfind("}"))
        hdr_start = win_start + (cut + 1 if cut >= 0 else 0)
        header = clean_src[hdr_start : brace_open].strip()
        # Reject calls inside another function body (header must have return type or __global__).
        if require_global and "__global__" not in header:
            continue
        if not require_global and not re.search(r"\b(?:void|bool|int|size_t|float|uint\d+_t|__global__|__device__)\b", header):
            continue
        body = clean_src[brace_open + 1 : brace_close]
        return FuncDef(name=name, header=header, body=body, start=hdr_start, end=brace_close + 1)
    return None


def _eval_int_expr(expr: str, env: dict[str, int]) -> int:
    s = expr.strip()
    if not s:
        return 1
    # Strip integer suffixes like 64u, 4UL, and C++ casts like size_t(x) / int(x)
    s = re.sub(r"\b(?:size_t|int|unsigned|uint32_t)\s*\(", "(", s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    # Handle simple ternary: (cond ? a : b)
    while "?" in s and ":" in s:
        m_tern = re.search(r"\(([^()?]+)\?([^():]+):([^()]+)\)", s)
        if not m_tern:
            m_tern = re.search(r"^([^?]+)\?([^:]+):(.+)$", s)
        if not m_tern:
            break
        cond_s, a_s, b_s = m_tern.group(1), m_tern.group(2), m_tern.group(3)
        cond_v = _eval_int_expr(cond_s, env)
        chosen = _eval_int_expr(a_s, env) if cond_v else _eval_int_expr(b_s, env)
        s = s[: m_tern.start()] + str(chosen) + s[m_tern.end() :]
    # Replace integer divisions `/` with `//`
    s = s.replace("/", "//")
    # Substitute known identifiers longest-first
    for k in sorted(env.keys(), key=len, reverse=True):
        s = re.sub(rf"\b{re.escape(k)}\b", str(env[k]), s)
    if not re.fullmatch(r"[\d\s+\-*()<>=!&|^%]+", s.replace("//", "/")):
        raise ValueError(f"Unsupported constexpr expression in SMEM parser: {expr!r} -> {s!r}")
    return int(eval(s, {"__builtins__": {}}, {}))


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align if align > 1 else val


def _parse_aggregate_fields(body: str, is_union: bool, env: dict[str, int]) -> tuple[int, int]:
    """Compute (size_bytes, align_bytes) of a C++ struct or union body."""
    i = 0
    n = len(body)
    cur_off = 0
    max_sz = 0
    max_al = 1
    while i < n:
        while i < n and body[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        m_agg = re.match(r"(struct|union)\b(?:\s+\w+)?\s*\{", body[i:])
        if m_agg:
            kind = m_agg.group(1)
            open_b = i + m_agg.end() - 1
            close_b = find_matching_delim(body, open_b, "{", "}")
            if close_b < 0:
                raise ValueError("Unclosed nested struct/union in __shared__")
            sub_sz, sub_al = _parse_aggregate_fields(body[open_b + 1 : close_b], kind == "union", env)
            semi = body.find(";", close_b + 1)
            if semi < 0:
                semi = n
            tail = body[close_b + 1 : semi].strip()
            count = 1
            for dim_m in re.finditer(r"\[([^\]]+)\]", tail):
                count *= _eval_int_expr(dim_m.group(1), env)
            field_sz = sub_sz * count
            max_al = max(max_al, sub_al)
            if is_union:
                max_sz = max(max_sz, field_sz)
            else:
                cur_off = _align_up(cur_off, sub_al) + field_sz
            i = semi + 1
            continue
        semi = body.find(";", i)
        if semi < 0:
            break
        stmt = body[i:semi].strip()
        i = semi + 1
        if not stmt:
            continue
        # Match `<type> var1[d1], var2[d2]`
        type_match = None
        for tname in sorted(_TYPE_SIZE_ALIGN.keys(), key=len, reverse=True):
            m_t = re.match(rf"^(?:alignas\s*\([^)]*\)\s*)?{re.escape(tname)}\b(.*)$", stmt)
            if m_t:
                type_match = (tname, m_t.group(1))
                break
        ptr = re.fullmatch(r"(?:const\s+)?\w+\s*\*\s*(\w+)", stmt)
        if ptr:
            rest, elem_sz, elem_al = ptr[1], 8, 8
        elif type_match is not None:
            tname, rest = type_match
            elem_sz, elem_al = _TYPE_SIZE_ALIGN[tname]
        else:
            raise ValueError(f"Unknown type in __shared__ aggregate: {stmt!r}")
        for decl in rest.split(","):
            decl = decl.strip()
            if not decl:
                continue
            count = 1
            for dim_m in re.finditer(r"\[([^\]]+)\]", decl):
                count *= _eval_int_expr(dim_m.group(1), env)
            field_sz = elem_sz * count
            max_al = max(max_al, elem_al)
            if is_union:
                max_sz = max(max_sz, field_sz)
            else:
                cur_off = _align_up(cur_off, elem_al) + field_sz
    total = _align_up(max_sz if is_union else cur_off, max_al)
    return total, max_al


def compute_static_smem_bytes(body: str, template_env: dict[str, int] | None = None) -> tuple[int, list[tuple[str, int]]]:
    """Sum all static `__shared__` declarations inside a kernel body with C++ alignment rules."""
    env = dict(template_env or {})
    # Collect constexpr int / size_t constants declared in the kernel body.
    for cm in re.finditer(r"\bconstexpr\s+(?:int|unsigned|size_t|uint32_t)\s+(\w+)\s*=\s*([^;]+);", body):
        cname, cexpr = cm.group(1), cm.group(2)
        try:
            env[cname] = _eval_int_expr(cexpr, env)
        except Exception:
            pass

    regions: list[tuple[str, int]] = []
    total = 0
    max_align = 1
    pos = 0
    while True:
        m = re.search(r"\b__shared__\s+", body[pos:])
        if not m:
            break
        start = pos + m.end()
        m_agg = re.match(r"(struct|union)\b(?:\s+\w+)?\s*\{", body[start:])
        if m_agg:
            kind = m_agg.group(1)
            open_b = start + m_agg.end() - 1
            close_b = find_matching_delim(body, open_b, "{", "}")
            if close_b < 0:
                raise ValueError("Unclosed __shared__ struct/union")
            sz, al = _parse_aggregate_fields(body[open_b + 1 : close_b], kind == "union", env)
            semi = body.find(";", close_b + 1)
            if semi < 0:
                semi = len(body)
            tail = body[close_b + 1 : semi].strip()
            count = 1
            for dim_m in re.finditer(r"\[([^\]]+)\]", tail):
                count *= _eval_int_expr(dim_m.group(1), env)
            reg_sz = sz * count
            total = _align_up(total, al) + reg_sz
            max_align = max(max_align, al)
            regions.append((f"{kind} {tail or 'anon'}", reg_sz))
            pos = semi + 1
            continue
        semi = body.find(";", start)
        if semi < 0:
            break
        stmt = body[start:semi].strip()
        pos = semi + 1
        sz, al = _parse_aggregate_fields(stmt + ";", False, env)
        total = _align_up(total, al) + sz
        max_align = max(max_align, al)
        regions.append((stmt, sz))
    return _align_up(total, max_align), regions


def find_local_arrays(body: str) -> list[str]:
    """Detect non-__shared__ stack local array declarations (0-LMEM guard)."""
    # Strip all __shared__ declarations (including aggregate bodies) first.
    masked: list[str] = []
    pos = 0
    n = len(body)
    while pos < n:
        m = re.search(r"\b__shared__\s+", body[pos:])
        if not m:
            masked.append(body[pos:])
            break
        masked.append(body[pos : pos + m.start()])
        start = pos + m.end()
        m_agg = re.match(r"(?:struct|union)\b(?:\s+\w+)?\s*\{", body[start:])
        if m_agg:
            open_b = start + m_agg.end() - 1
            close_b = find_matching_delim(body, open_b, "{", "}")
            semi = body.find(";", close_b + 1) if close_b >= 0 else n
            pos = (semi + 1) if semi >= 0 else n
        else:
            semi = body.find(";", start)
            pos = (semi + 1) if semi >= 0 else n
    no_shared = "".join(masked)
    type_alt = "|".join(re.escape(t) for t in sorted(_TYPE_SIZE_ALIGN.keys(), key=len, reverse=True))
    arr_re = re.compile(
        rf"(?<!\bstatic\s)(?<!\bconst\s)\b(?:(?:const\s+)?(?:{type_alt}))\s+(\w+)\s*\[\s*[^\]]+\s*\]"
    )
    hits: list[str] = []
    for m in arr_re.finditer(no_shared):
        # Ignore pointer-to-const casts or struct field decls if preceded by `static`
        pre = no_shared[max(0, m.start() - 32) : m.start()]
        if re.search(r"\bstatic\s+(?:constexpr\s+)?$", pre):
            continue
        hits.append(m.group(0).strip())
    return hits


def iter_if_blocks(code: str, cond_regex: str | None = None) -> list[tuple[str, str, int, int]]:
    """Return list of (cond_text, block_body, start_idx, end_idx) for braced `if (...) { ... }`."""
    out: list[tuple[str, str, int, int]] = []
    for m in re.finditer(r"\bif(?:\s+constexpr)?\s*\(", code):
        open_p = m.end() - 1
        close_p = find_matching_delim(code, open_p, "(", ")")
        if close_p < 0:
            continue
        cond = code[open_p + 1 : close_p]
        if cond_regex is not None and not re.search(cond_regex, cond):
            continue
        m_b = re.match(r"\s*\{", code[close_p + 1 :])
        if not m_b:
            continue
        b_open = close_p + 1 + m_b.end() - 1
        b_close = find_matching_delim(code, b_open, "{", "}")
        if b_close < 0:
            continue
        out.append((cond, code[b_open + 1 : b_close], m.start(), b_close + 1))
    return out


def iter_for_blocks(code: str, hdr_regex: str | None = None) -> list[tuple[str, str, int, int]]:
    """Return list of (for_header, block_body, start_idx, end_idx) for braced `for (...) { ... }`."""
    out: list[tuple[str, str, int, int]] = []
    for m in re.finditer(r"\bfor\s*\(", code):
        open_p = m.end() - 1
        close_p = find_matching_delim(code, open_p, "(", ")")
        if close_p < 0:
            continue
        hdr = code[open_p + 1 : close_p]
        if hdr_regex is not None and not re.search(hdr_regex, hdr):
            continue
        m_b = re.match(r"\s*\{", code[close_p + 1 :])
        if not m_b:
            continue
        b_open = close_p + 1 + m_b.end() - 1
        b_close = find_matching_delim(code, b_open, "{", "}")
        if b_close < 0:
            continue
        out.append((hdr, code[b_open + 1 : b_close], m.start(), b_close + 1))
    return out


def _mask_braced_if_blocks(code: str, cond_regex: str) -> str:
    """Replace matched `if (<cond>) { ... }` bodies with spaces so top-level scans ignore them."""
    chars = list(code)
    for _, _, s, e in iter_if_blocks(code, cond_regex):
        for k in range(s, e):
            if chars[k] != "\n":
                chars[k] = " "
    return "".join(chars)


def _extract_if_else_pair(code: str, cond_regex: str) -> tuple[str, str] | None:
    """Extract (then_body, else_body) for `if [constexpr] (<cond>) { ... } else { ... }`."""
    for _, then_body, _, end_idx in iter_if_blocks(code, cond_regex):
        m_else = re.match(r"\s*else\s*\{", code[end_idx:])
        if not m_else:
            continue
        e_open = end_idx + m_else.end() - 1
        e_close = find_matching_delim(code, e_open, "{", "}")
        if e_close < 0:
            continue
        return then_body, code[e_open + 1 : e_close]
    return None


def _check_no_thread_divergent_barriers(body: str, label: str, errs: list[str]) -> None:
    """Forbid __syncthreads() or block-shfl helpers inside tid/half/k4/lane-divergent `if` blocks."""
    div_re = r"\b(?:tid|half|k4|lane64|lane128|l128|k_sub)\b"
    for cond, blk, _, _ in iter_if_blocks(body, div_re):
        # Allow CTA-uniform guards that merely happen not to exist; any condition mentioning tid/half/k4 is thread-divergent.
        if _SYNC_CALL_RE.search(blk) or _BLOCK_SHFL_RE.search(blk):
            errs.append(f"{label}: thread-divergent barrier inside `if ({cond.strip()})`")


def _extract_kernel_launches(code: str) -> list[tuple[str, str, str, str]]:
    """Return list of (kernel_name, template_args, grid_cfg, call_args) for `fn<...><<<cfg>>>(args)`."""
    out: list[tuple[str, str, str, str]] = []
    pat = re.compile(r"\b(imma_gr_\w+)\s*<([^>]+)>\s*<<<")
    for m in pat.finditer(code):
        kname, targs = m.group(1), m.group(2).strip()
        cfg_end = code.find(">>>", m.end())
        if cfg_end < 0:
            continue
        cfg = code[m.end() : cfg_end].strip()
        open_p = code.find("(", cfg_end + 3)
        if open_p < 0:
            continue
        close_p = find_matching_delim(code, open_p, "(", ")")
        if close_p < 0:
            continue
        args = code[open_p + 1 : close_p]
        out.append((kname, targs, cfg, args))
    return out


def _split_top_level_args(args: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in args:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


# =============================================================================
# 2. Static Contract Auditors (R1..R4) — Independent of Implementation Style
# =============================================================================

def audit_r1_skip_zero_and_10x4_2deep(src: str) -> list[str]:
    errs: list[str] = []
    clean = strip_comments_and_strings(src)

    # --- R1.1 Host dispatch: n_act calculation, grid.x reduction, partials stride == n_pad ---
    disp = extract_function_def(clean, "imma_gr_fused_norm_down_and_up_gate_mean")
    if disp is None:
        return ["R1_SKIP_ZERO: missing host dispatcher `imma_gr_fused_norm_down_and_up_gate_mean`"]

    dbody = disp.body
    if not re.search(
        r"\bn_act\s*=\s*fused_inj\s*\?\s*\(?\s*hc_lr\s*\+\s*4\s*\)?\s*:\s*hc_lr\b",
        dbody,
    ):
        errs.append("R1_SKIP_ZERO: missing `n_act = fused_inj ? (hc_lr + 4) : hc_lr` in dispatcher")

    # Verify grid.x expression bound to 10x4x512 and 20x4x256 (r1 & r2)
    div32_n_act_re = re.compile(r"\(\s*n_act\s*\+\s*31\s*\)\s*(?:/\s*32|>>\s*5)")
    div16_n_act_re = re.compile(r"\(\s*n_act\s*\+\s*15\s*\)\s*(?:/\s*16|>>\s*4)")
    bad_npad32_re = re.compile(r"\bn_pad\s*(?:/\s*32|>>\s*5)")
    bad_npad16_re = re.compile(r"\bn_pad\s*(?:/\s*16|>>\s*4)")

    if not div32_n_act_re.search(dbody):
        errs.append("R1_SKIP_ZERO: `10x4x512` path must compute grid.x from `(n_act + 31) / 32`")
    if bad_npad32_re.search(dbody):
        errs.append("R1_SKIP_ZERO: dispatcher still contains legacy `n_pad / 32` for `10x4x512`")
    if not div16_n_act_re.search(dbody):
        errs.append("R1_SKIP_ZERO: `20x4x256` (r1/r2) path must compute grid.x from `(n_act + 15) / 16`")
    if bad_npad16_re.search(dbody):
        errs.append("R1_SKIP_ZERO: dispatcher still contains legacy `n_pad / 16` for `20x4x256`")

    # Verify EVERY down/up kernel launch passes `n_pad` (never `n_act`) as partials stride!
    launches = _extract_kernel_launches(dbody)
    if not launches:
        errs.append("R1_STRIDE: no GR kernel launches found in dispatcher")
    for kname, _, _, arg_str in launches:
        args = _split_top_level_args(arg_str)
        if kname == "imma_gr_fused_moe_combine_norm_down_10x4x512_kernel":
            # Arg 13 (0-based) is `int n_out_padded`
            if len(args) < 15 or args[13] != "n_pad":
                errs.append(f"R1_STRIDE: `{kname}` partials stride arg must be `n_pad`, got {args[13:14]}")
        elif kname in ("imma_gr_fused_norm_down_20x4x256_kernel", "imma_gr_fused_norm_down_20x4x256_r2_kernel"):
            slot = 8 if kname.endswith("_r2_kernel") and len(args) == 10 else 9
            if args[slot:slot+1] != ["n_pad"]:
                errs.append(f"R1_STRIDE: {kname} expected n_pad, got {args[slot:slot+1]}")
        elif kname in ("imma_gr_finish_up_gate_mean_32x256_kernel", "imma_gr_finish_up_gate_mean_32x256_rN_kernel"):
            # Arg 3 (0-based) is `int down_n_pad`
            if len(args) < 5 or args[3] != "n_pad":
                errs.append(f"R1_STRIDE: `{kname}` down_n_pad arg must be `n_pad`, got {args[3:4]}")

    # --- R1.2 10x4x512 kernel 2-deep prefetch + SMEM <= 2,180 B + 0-LMEM + 0-atomic + barriers ---
    k10 = extract_function_def(clean, "imma_gr_fused_moe_combine_norm_down_10x4x512_kernel", require_global=True)
    if k10 is None:
        errs.append("R1_10X4_2DEEP: missing `imma_gr_fused_moe_combine_norm_down_10x4x512_kernel`")
        return errs

    if not is_inside_musa_guard(clean, k10.start):
        errs.append("R1_10X4_MEM: `10x4x512` kernel must reside inside `#if defined(__MUSA_BUILD__)`")
    if _ATOMIC_RE.search(k10.body):
        errs.append("R1_10X4_MEM: `10x4x512` kernel must have 0 atomics")
    larrs = find_local_arrays(k10.body)
    if larrs:
        errs.append(f"R1_10X4_MEM: `10x4x512` kernel declares local stack array(s): {larrs}")
    try:
        smem10, _ = compute_static_smem_bytes(k10.body)
        if smem10 > 2180:
            errs.append(f"R1_10X4_MEM: `10x4x512` static SMEM {smem10} B exceeds 2,180 B cap")
    except Exception as exc:
        errs.append(f"R1_10X4_MEM: failed to parse `10x4x512` static SMEM: {exc}")

    pair = _extract_if_else_pair(k10.body, r"\bIS_U4\b")
    if pair is None:
        errs.append("R1_10X4_2DEEP: `10x4x512` missing `if constexpr (IS_U4) { ... } else { ... }`")
    else:
        u4_blk, u8_blk = pair
        for bname, blk, seg_var in (("IS_U4", u4_blk, "k128_seg"), ("!IS_U4", u8_blk, "k64_seg")):
            if not re.search(rf"\bif\s*\(\s*k_sub\s*<\s*{seg_var}\s*\)", blk):
                errs.append(f"R1_10X4_2DEEP: `{bname}` missing initial `if (k_sub < {seg_var})` prefetch guard")
            if "#pragma unroll 1" not in blk:
                errs.append(f"R1_10X4_2DEEP: `{bname}` missing `#pragma unroll 1` to prevent VGPR blowup")
            if not re.search(rf"\bkt\s*\+\s*4\s*<\s*{seg_var}\b", blk):
                errs.append(f"R1_10X4_2DEEP: `{bname}` missing tail-guarded 2-deep prefetch `(kt + 4 < {seg_var})`")
            if not re.search(r"\b(?:wv|cur)\s*=\s*(?:wv_nxt|nxt)\s*;", blk):
                errs.append(f"R1_10X4_2DEEP: `{bname}` missing cur/nxt register rotation (`wv = wv_nxt;`)")

    # Verify rbuf barriers (between wrms/wmax and wmax/wsum) AND post-K-loop sm.sx -> sm.red WAR barrier
    b_wrms = k10.body.find("rbuf.wrms")
    b_wmax = k10.body.find("rbuf.wmax")
    b_wsum = k10.body.find("rbuf.wsum")
    b_red = k10.body.find("sm.red.")
    k_loop_end = k10.body.rfind("sm.sx")
    if b_wrms < 0 or b_wmax < 0 or b_wsum < 0 or b_red < 0:
        errs.append("R1_10X4_SYNC: `10x4x512` missing expected `rbuf.{wrms,wmax,wsum}` or `sm.red` union")
    else:
        if not _SYNC_CALL_RE.search(k10.body[b_wrms:b_wmax]):
            errs.append("R1_10X4_SYNC: missing `__syncthreads()` between `rbuf.wrms` and `rbuf.wmax`")
        if not _SYNC_CALL_RE.search(k10.body[b_wmax:b_wsum]):
            errs.append("R1_10X4_SYNC: missing `__syncthreads()` between `rbuf.wmax` and `rbuf.wsum`")
        if k_loop_end >= b_red or not _SYNC_CALL_RE.search(k10.body[k_loop_end:b_red]):
            errs.append("R1_10X4_SYNC: missing post-K-loop `__syncthreads()` guarding `sm.sx -> sm.red` WAR")
    _check_no_thread_divergent_barriers(k10.body, "R1_10X4_SYNC", errs)
    return errs


def audit_r2_up_rN_kernel(src: str) -> list[str]:
    errs: list[str] = []
    clean = strip_comments_and_strings(src)

    k = extract_function_def(clean, "imma_gr_finish_up_gate_mean_32x256_rN_kernel", require_global=True)
    if k is None:
        return ["R2_GUARD: missing `imma_gr_finish_up_gate_mean_32x256_rN_kernel`"]

    # R2.1 Guards, template signature, launch bounds, 0-atomic, 0-LMEM, SMEM caps
    if not is_inside_musa_guard(clean, k.start):
        errs.append("R2_GUARD: `32x256_rN` must be inside `#if defined(__MUSA_BUILD__)`")
    if not re.search(
        r"template\s*<\s*int\s+R\s*,\s*bool\s+IS_U4_UP\s*,\s*bool\s+UPDATE_R\s*>",
        k.header,
    ):
        errs.append("R2_GUARD: `32x256_rN` must declare `template <int R, bool IS_U4_UP, bool UPDATE_R>`")
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", k.header):
        errs.append("R2_GUARD: `32x256_rN` must declare `__launch_bounds__(256, 4)`")
    if _ATOMIC_RE.search(k.body):
        errs.append("R2_ATOMIC: `32x256_rN` must have 0 atomics")
    larrs = find_local_arrays(k.body)
    if larrs:
        errs.append(f"R2_LMEM: `32x256_rN` declares local stack array(s): {larrs}")

    for r_val, cap in ((2, 1088), (4, 1664)):
        try:
            smem, _ = compute_static_smem_bytes(k.body, {"R": r_val})
            if smem > cap:
                errs.append(f"R2_SMEM: `32x256_rN<R={r_val}>` static SMEM {smem} B exceeds {cap} B cap")
        except Exception as exc:
            errs.append(f"R2_SMEM: failed to compute static SMEM for R={r_val}: {exc}")

    # R2.2 Phase 1 convergent __syncthreads() OUTSIDE `if (r < m_rows)` & zero bare sync inside `if (r < m_rows)`
    _check_no_thread_divergent_barriers(k.body, "R2_PHASE1_SYNC", errs)
    # Locate Phase 1 row loop (`for (... r = 0; r < R; ...)`).
    p1_loops = [
        (hdr, blk, s, e)
        for hdr, blk, s, e in iter_for_blocks(k.body)
        if re.search(r"\br\s*<\s*R\b", hdr) and ("imma_block_max_256_shfl" in blk or "s_lo" in blk)
    ]
    if not p1_loops:
        errs.append("R2_PHASE1_SYNC: missing Phase 1 per-row prep loop `for (int r = 0; r < R; ++r)`")
    else:
        _, p1_blk, _, p1_end = p1_loops[0]
        # Any bare __syncthreads() INSIDE `if (r < m_rows)` violates R2.2 contract.
        m_rows_ifs = iter_if_blocks(p1_blk, r"\br\s*<\s*m_rows\b|\brow_base\s*\+\s*r\s*<\s*rows\b")
        if not m_rows_ifs:
            errs.append("R2_OOB: Phase 1 loop missing `r < m_rows` odd-tail guard")
        for cond, if_blk, _, _ in m_rows_ifs:
            if _SYNC_CALL_RE.search(if_blk):
                errs.append(
                    f"R2_PHASE1_SYNC: bare `__syncthreads()` found INSIDE `if ({cond.strip()})`; "
                    "convergent barrier must be OUTSIDE `if (r < m_rows)`!"
                )
        # Outside `if (r < m_rows)`, Phase 1 loop body MUST contain a convergent `__syncthreads()`.
        p1_outer = _mask_braced_if_blocks(p1_blk, r"\br\s*<\s*m_rows\b|\brow_base\s*\+\s*r\s*<\s*rows\b")
        if not _SYNC_CALL_RE.search(p1_outer):
            errs.append(
                "R2_PHASE1_SYNC: Phase 1 loop missing convergent `__syncthreads()` OUTSIDE `if (r < m_rows)` "
                "to protect `sm.prep` cross-row WAR and `s_lo` RAW"
            )

        # Phase 2: 1-Pass shared-weight ping-pong 2-deep in BOTH IS_U4_UP and !IS_U4_UP
        after_p1 = k.body[p1_end:]
        up_pair = _extract_if_else_pair(after_p1, r"\bIS_U4_UP\b")
        if up_pair is None:
            errs.append("R2_2DEEP: missing `if constexpr (IS_U4_UP) { ... } else { ... }` Phase 2 block")
        else:
            u4_p2, u8_p2 = up_pair
            for bname, blk, k_var in (("IS_U4_UP", u4_p2, "k128"), ("!IS_U4_UP", u8_p2, "k64")):
                if "#pragma unroll 1" not in blk:
                    errs.append(f"R2_2DEEP: Phase 2 `{bname}` missing `#pragma unroll 1`")
                if not re.search(rf"\bkt\s*\+\s*1\s*<\s*{k_var}\b", blk):
                    errs.append(f"R2_2DEEP: Phase 2 `{bname}` missing ping-pong 2-deep prefetch `kt + 1 < {k_var}`")
                if "wpA" not in blk or "wpB" not in blk:
                    errs.append(f"R2_2DEEP: Phase 2 `{bname}` must use half-block ping-pong `wpA`/`wpB`")
                # Must share weights across R >= 2 / R >= 4 scalar accumulators
                if not re.search(r"if\s+constexpr\s*\(\s*R\s*>=\s*4\s*\)", blk):
                    errs.append(f"R2_2DEEP: Phase 2 `{bname}` missing `if constexpr (R >= 4)` scalar row sharing")

        # Phase 3: shared single read of wu_sums[mr] / wu_scales[mr] & m_rows OOB guard on out_mixed
        p3_idx = after_p1.find("wu_sums")
        if p3_idx < 0:
            errs.append("R2_SHARED_META: Phase 3 missing `wu_sums` lookup")
        else:
            p3 = after_p1[p3_idx:]
            # Must read wu_sums / wu_scales once per stream (outside per-row loop, or <= 2 occurrences total)
            if len(re.findall(r"\bwu_sums\s*\[", p3)) > 2 or len(re.findall(r"\bwu_scales\s*\[", p3)) > 2:
                errs.append("R2_SHARED_META: `wu_sums[mr]`/`wu_scales[mr]` must be read once and shared across rows")
            om_matches = list(re.finditer(r"\bout_mixed\s*\[", p3))
            if not om_matches:
                errs.append("R2_OOB: Phase 3 missing `out_mixed` store")
            else:
                om_pos = om_matches[0].start()
                # Must have convergent __syncthreads() before reading s_mix for out_mixed
                if not _SYNC_CALL_RE.search(p3[:om_pos]):
                    errs.append("R2_PHASE1_SYNC: Phase 3 missing `__syncthreads()` before reading `s_mix`")
                # Check odd-tail OOB guard on `out_mixed` writes (supports both loop `for (r)` and unrolled `if (1 < m_rows)`)
                tail_guard_re = re.compile(
                    r"\br\s*<\s*m_rows\b|\b[1-7]\s*<\s*m_rows\b|\bm_rows\s*>=\s*[2-8]\b|"
                    r"\bm_rows\s*>\s*[1-7]\b|\brow_base\s*\+\s*\w+\s*<\s*rows\b"
                )
                if len(om_matches) == 1:
                    om_ctx = p3[max(0, om_pos - 220) : om_pos]
                    if not tail_guard_re.search(om_ctx):
                        errs.append("R2_OOB: Phase 3 `out_mixed` loop store missing `m_rows` / `rows` odd-tail guard")
                else:
                    # Unrolled stores: row 0 is always valid (m_rows >= 1); every subsequent row store MUST be guarded!
                    for u_idx, m_om in enumerate(om_matches[1:], start=1):
                        line_start = p3.rfind("\n", 0, m_om.start())
                        stmt_ctx = p3[max(0, line_start) : m_om.start()]
                        if not tail_guard_re.search(stmt_ctx):
                            errs.append(
                                f"R2_OOB: Phase 3 unrolled `out_mixed` store #{u_idx} missing `m_rows` odd-tail guard"
                            )

    return errs


def _stmt_is_guarded_by(code: str, target_pos: int, cond_regex: str) -> bool:
    """Return True if `target_pos` lies inside a braced or single-statement `if (<cond_regex>)`."""
    for _, _, s, e in iter_if_blocks(code, cond_regex):
        if s <= target_pos < e:
            return True
    # Also support unbraced single-statement `if (<cond>) ... target;` on preceding text within same statement
    prev_semi = max(code.rfind(";", 0, target_pos), code.rfind("{", 0, target_pos), code.rfind("}", 0, target_pos))
    prefix = code[prev_semi + 1 : target_pos]
    for m in re.finditer(r"\bif(?:\s+constexpr)?\s*\(", prefix):
        cp = find_matching_delim(prefix, m.end() - 1, "(", ")")
        if cp >= 0 and re.search(cond_regex, prefix[m.end() : cp]):
            return True
    return False


def audit_r3_down_r2_kernel(src: str) -> list[str]:
    errs: list[str] = []
    clean = strip_comments_and_strings(src)

    k = extract_function_def(clean, "imma_gr_fused_norm_down_20x4x256_r2_kernel", require_global=True)
    if k is None:
        return ["R3_GUARD: missing `imma_gr_fused_norm_down_20x4x256_r2_kernel`"]

    project = extract_function_def(clean, "imma_gr_down_project_r2") if "imma_gr_down_project_r2<" in k.body else None
    if project:
        dispatcher = extract_function_def(clean, "imma_gr_fused_norm_down_and_up_gate_mean")
        if not dispatcher or "share_weights && rows == 2" not in dispatcher.body:
            errs.append("R3_OOB: fixed R2 requires two live rows")

    # R3.1 Guards, template signature, launch bounds, 0-atomic, 0-LMEM, SMEM <= 2,240 B
    if not is_inside_musa_guard(clean, k.start):
        errs.append("R3_GUARD: `20x4x256_r2` must be inside `#if defined(__MUSA_BUILD__)`")
    if not re.search(r"template\s*<\s*bool\s+IS_U4\s*,\s*bool\s+WRITE_PREV\s*>", k.header):
        errs.append("R3_GUARD: `20x4x256_r2` must declare `template <bool IS_U4, bool WRITE_PREV>`")
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", k.header):
        errs.append("R3_GUARD: `20x4x256_r2` must declare `__launch_bounds__(256, 4)`")
    if _ATOMIC_RE.search(k.body):
        errs.append("R3_ATOMIC: `20x4x256_r2` must have 0 atomics")
    larrs = find_local_arrays(k.body)
    if larrs:
        errs.append(f"R3_LMEM: `20x4x256_r2` declares local stack array(s): {larrs}")
    try:
        smem, _ = compute_static_smem_bytes(k.body)
        if smem > 2240:
            errs.append(f"R3_SMEM: `20x4x256_r2` static SMEM {smem} B exceeds 2,240 B cap")
    except Exception as exc:
        errs.append(f"R3_SMEM: failed to compute static SMEM: {exc}")

    # Verify independent s_wrms[16], plus s_wmax[8]/s_wsum[8] (either standalone or aliased in __shared__ union rbuf)
    if not re.search(r"__shared__\s+union\b", k.body):
        errs.append("R3_SMEM: `20x4x256_r2` must alias `sx[512]` and `red` in a `__shared__ union`")
    if not re.search(r"__shared__\s+\w+\s+s_wrms\s*\[\s*16\s*\]", k.body):
        errs.append("R3_SMEM: `20x4x256_r2` must declare independent `__shared__ ... s_wrms[16]`")
    has_standalone_ws = bool(
        re.search(r"__shared__\s+\w+\s+s_wmax\s*\[\s*8\s*\]", k.body)
        and re.search(r"__shared__\s+\w+\s+s_wsum\s*\[\s*8\s*\]", k.body)
    )
    has_union_rbuf = bool(
        re.search(r"__shared__\s+union\s*\{[^}]*\bfloat\s+wmax\s*\[\s*8\s*\]\s*;[^}]*\buint32_t\s+wsum\s*\[\s*8\s*\]\s*;", k.body)
    )
    if not (has_standalone_ws or has_union_rbuf):
        errs.append("R3_SMEM: `20x4x256_r2` must declare `__shared__` `s_wmax[8]`/`s_wsum[8]` (or `union rbuf { float wmax[8]; uint32_t wsum[8]; }`)")

    _check_no_thread_divergent_barriers(k.body, "R3_ROW_SYNC", errs)

    m2_re = r"\bm_rows\s*>=\s*2\b|\bm_rows\s*>\s*1\b|\b1\s*<\s*m_rows\b|\brow(?:0|_base)\s*\+\s*1\s*<\s*rows\b|\brow1\s*<\s*rows\b"

    # R3.2a & R3.2b: Support BOTH inline 2-row style AND DRY local lambda `auto <fn> = [&](...) { ... };`
    lam_match = None
    for m_lam in re.finditer(r"\bauto\s+(\w+)\s*=\s*\[\s*&\s*\]\s*\(", k.body):
        lp = find_matching_delim(k.body, m_lam.end() - 1, "(", ")")
        if lp < 0:
            continue
        m_lb = re.match(r"\s*(?:->\s*[^\{]+)?\{", k.body[lp + 1 :])
        if not m_lb:
            continue
        lb_open = lp + 1 + m_lb.end() - 1
        lb_close = find_matching_delim(k.body, lb_open, "{", "}")
        if lb_close < 0:
            continue
        lam_body = k.body[lb_open + 1 : lb_close]
        if "gr_xn" in lam_body and "imma_block_sum_u_256_shfl" in lam_body:
            lam_match = (m_lam.group(1), lam_body, m_lam.start(), lb_close + 1)
            break

    if lam_match is not None:
        lam_name, lam_body, _, lam_end = lam_match
        gx_p = lam_body.find("gr_xn")
        sm_p = lam_body.find("imma_apply_smooth_f4")
        if sm_p < 0:
            errs.append("R3_SMOOTH_ORDER: `20x4x256_r2` quant helper must apply optional `w_smooth` via `imma_apply_smooth_f4`")
        elif gx_p > sm_p:
            errs.append("R3_SMOOTH_ORDER: `gr_xn` write appears AFTER `imma_apply_smooth_f4` (CF-03 violation!)")

        after_lam = k.body[lam_end:]
        calls = list(re.finditer(rf"\b{re.escape(lam_name)}\s*\(", after_lam))
        if len(calls) < 2:
            errs.append(f"R3_ROW_SYNC: `20x4x256_r2` quant helper `{lam_name}` must be invoked for Row 0 and Row 1")
        else:
            c0_end = find_matching_delim(after_lam, calls[0].end() - 1, "(", ")") + 1
            c1_start = calls[1].start()
            # Row 1 invocation MUST be guarded by `m_rows >= 2`
            if not _stmt_is_guarded_by(after_lam, c1_start, m2_re):
                errs.append("R3_OOB: Row 1 prep missing `m_rows >= 2` odd-tail guard")
            # Convergent __syncthreads() between Row 0 call and Row 1 call strictly OUTSIDE `if (m_rows >= 2)`!
            after_lam_outer = _mask_braced_if_blocks(after_lam, m2_re)
            if not _SYNC_CALL_RE.search(after_lam_outer[c0_end:c1_start]):
                errs.append(
                    "R3_ROW_SYNC: missing convergent `__syncthreads()` between Row 0 and Row 1 "
                    "OUTSIDE `if (m_rows >= 2)` (protects s_wrms/s_wmax/s_wsum WAR & odd-tail convergence!)"
                )
    else:
        m_ri_loop = re.search(r"\bfor\s*\(\s*int\s+ri\s*=\s*0\s*;\s*ri\s*<\s*2\s*;\s*\+\+ri\s*\)\s*\{", k.body)
        ri_loop_body = None
        if m_ri_loop:
            rl_close = find_matching_delim(k.body, m_ri_loop.end() - 1, "{", "}")
            if rl_close > 0:
                ri_loop_body = k.body[m_ri_loop.end() : rl_close]
        if ri_loop_body is not None and "gr_xn" in ri_loop_body and "imma_block_sum_u_256_shfl" in ri_loop_body:
            gx_p = ri_loop_body.find("gr_xn")
            sm_p = ri_loop_body.find("imma_apply_smooth_f4")
            if sm_p < 0:
                errs.append("R3_SMOOTH_ORDER: `20x4x256_r2` `for (ri)` loop must apply optional `w_smooth` via `imma_apply_smooth_f4`")
            elif gx_p > sm_p:
                errs.append("R3_SMOOTH_ORDER: `gr_xn` write appears AFTER `imma_apply_smooth_f4` (CF-03 violation!)")
            ri_guard_re = r"\bri\s*<\s*m_rows\b|\bm_rows\s*>\s*ri\b"
            m_sum_u = re.search(r"\bimma_block_sum_u_256_shfl\s*\(", ri_loop_body)
            if not m_sum_u or (not project and not _stmt_is_guarded_by(ri_loop_body, m_sum_u.start(), ri_guard_re)):
                errs.append("R3_OOB: `for (ri)` prep missing `ri < m_rows` odd-tail guard")
            ri_outer = _mask_braced_if_blocks(ri_loop_body, ri_guard_re)
            if not _SYNC_CALL_RE.search(ri_outer):
                errs.append(
                    "R3_ROW_SYNC: missing convergent `__syncthreads()` inside `for (ri)` OUTSIDE `if (ri < m_rows)` "
                    "(protects s_wrms/rbuf WAR & odd-tail convergence!)"
                )
        else:
            gr_xn_positions = [m.start() for m in re.finditer(r"\bgr_xn\b", k.body)]
            smooth_positions = [m.start() for m in re.finditer(r"\bimma_apply_smooth_f4\b", k.body)]
            if len(gr_xn_positions) < 2:
                errs.append("R3_SMOOTH_ORDER: `20x4x256_r2` must write `gr_xn` for both Row 0 and Row 1")
            if len(smooth_positions) < 2:
                errs.append("R3_SMOOTH_ORDER: `20x4x256_r2` must apply optional `w_smooth` via `imma_apply_smooth_f4`")
            if gr_xn_positions and smooth_positions and gr_xn_positions[0] > smooth_positions[0]:
                errs.append("R3_SMOOTH_ORDER: Row 0 `gr_xn` write appears AFTER `imma_apply_smooth_f4` (CF-03 violation!)")

            sum_u_matches = list(re.finditer(r"\bimma_block_sum_u_256_shfl\s*\(", k.body))
            if len(sum_u_matches) < 2:
                errs.append("R3_ROW_SYNC: `20x4x256_r2` must quantize both Row 0 and Row 1 via `imma_block_sum_u_256_shfl`")
            else:
                r0_end = sum_u_matches[0].end()
                r1_sum_start = sum_u_matches[1].start()
                between = k.body[r0_end:r1_sum_start]
                r1_gx = between.find("gr_xn")
                r1_sm = between.find("imma_apply_smooth_f4")
                if r1_gx < 0 or (r1_sm >= 0 and r1_gx > r1_sm):
                    errs.append("R3_SMOOTH_ORDER: Row 1 `gr_xn` write must precede Row 1 `imma_apply_smooth_f4` (CF-03 violation!)")
                # Check Row 1 guard on full `k.body` (avoids truncating before closing brace of `if (m_rows >= 2)`)
                if not _stmt_is_guarded_by(k.body, r1_sum_start, m2_re):
                    errs.append("R3_OOB: Row 1 prep missing `m_rows >= 2` odd-tail guard")
                # Convergent __syncthreads() between Row 0 and Row 1 strictly OUTSIDE `if (m_rows >= 2)`!
                body_outer = _mask_braced_if_blocks(k.body, m2_re)
                if not _SYNC_CALL_RE.search(body_outer[r0_end:r1_sum_start]):
                    errs.append(
                        "R3_ROW_SYNC: missing convergent `__syncthreads()` between Row 0 and Row 1 "
                        "OUTSIDE `if (m_rows >= 2)` (protects s_wrms/s_wmax/s_wsum WAR & odd-tail convergence!)"
                    )

    # R3.2c: Zero-Reload 2-Pass K-Half in BOTH IS_U4 and !IS_U4 branches
    projection = project.body if project else k.body
    k_pair = _extract_if_else_pair(projection, r"\bIS_U4\b")
    if k_pair is None:
        errs.append("R3_2PASS_SYNC: `20x4x256_r2` missing `if constexpr (IS_U4) { ... } else { ... }` K-loop")
    else:
        u4_k, u8_k = k_pair
        # The factored projection has only one high-half swap for both dot types.
        paths = (("shared", projection),) if project else (("IS_U4", u4_k), ("!IS_U4", u8_k))
        for bname, blk in paths:
            outer_blk = _mask_braced_if_blocks(blk, m2_re)
            syncs = list(_SYNC_CALL_RE.finditer(outer_blk))
            if len(syncs) < 2:
                errs.append(
                    f"R3_2PASS_SYNC: `{bname}` must have dual convergent `__syncthreads()` "
                    f"(outside `if (m_rows >= 2)`) bracketing Pass 0 -> Pass 1 `q0_hi`/`q1_hi` swap"
                )
            else:
                swap_mid = blk[syncs[0].end() : syncs[1].start()]
                if "q0_hi" not in swap_mid or "q1_hi" not in swap_mid or ".sx" not in swap_mid:
                    errs.append(
                        f"R3_2PASS_SYNC: `{bname}` Pass 0 -> Pass 1 swap between dual `__syncthreads()` "
                        "must reload `q0_hi` and `q1_hi` into `sm.sx`"
                    )
                pre_swap = blk[: syncs[0].start()]
                if not re.search(r"k_half|kHalf|>>\s*1|/\s*2|\+\s*(?:8|16)\b", pre_swap):
                    errs.append(f"R3_2PASS_SYNC: `{bname}` missing cross-barrier Pass 1 first-tile prefetch in Pass 0")
            if "#pragma unroll 1" not in blk:
                errs.append(f"R3_2PASS_SYNC: `{bname}` missing `#pragma unroll 1`")

    # R3.2d: Convergent __syncthreads() after K-loop before writing sm.red (sm.sx -> sm.red WAR) & odd-tail partials OOB
    last_sx = projection.rfind(".sx")
    first_red = projection.find(".red.")
    if first_red < 0:
        errs.append("R3_RED_WAR: `20x4x256_r2` missing `sm.red.` reduction stage")
    else:
        if last_sx >= first_red:
            errs.append("R3_RED_WAR: `sm.sx` accessed after `sm.red.` begins")
        else:
            gap = _mask_braced_if_blocks(
                projection[last_sx:first_red],
                m2_re + r"|\bk4\s*==\s*0\b|\btid\s*<\s*16\b",
            )
            if not _SYNC_CALL_RE.search(gap):
                errs.append("R3_RED_WAR: missing convergent `__syncthreads()` between K-loop (`sm.sx`) and `sm.red` write")
        tail_part = projection[first_red:]
        if project:
            if not all(f"emit({i}, sm.red.sr_a{i})" in tail_part for i in range(2)):
                errs.append("R3_OOB: fixed R2 must emit both rows")
            return errs
        part_writes = list(re.finditer(r"\bpartials\s*\[", tail_part))
        if len(part_writes) < 2:
            errs.append("R3_OOB: `20x4x256_r2` epilogue must emit `partials` for Row 0 and Row 1")
        else:
            if not _stmt_is_guarded_by(tail_part, part_writes[1].start(), m2_re):
                errs.append("R3_OOB: `20x4x256_r2` Row 1 `partials` write missing `m_rows >= 2` odd-tail guard")

    return errs


def audit_r4_host_dispatch(src: str) -> list[str]:
    errs: list[str] = []
    clean = strip_comments_and_strings(src)

    # Original r1 kernels MUST remain intact
    for r1_name in (
        "imma_gr_fused_norm_down_20x4x256_kernel",
        "imma_gr_finish_up_gate_mean_32x256_kernel",
    ):
        if extract_function_def(clean, r1_name, require_global=True) is None:
            errs.append(f"R4_R1_RETAINED: original r1 kernel `{r1_name}` must be retained")

    disp = extract_function_def(clean, "imma_gr_fused_norm_down_and_up_gate_mean")
    if disp is None:
        return errs + ["R4_DISPATCH: missing `imma_gr_fused_norm_down_and_up_gate_mean`"]

    # Check raw (string-preserving, comment-stripped-only) env var & default ON semantics
    # Use raw src slice matching disp.start..disp.end so string literal `"HERD_MUSA_GR_SHARE_WEIGHTS"` is visible!
    raw_disp = src[disp.start : disp.end]
    if '"HERD_MUSA_GR_SHARE_WEIGHTS"' not in raw_disp and '"HERD_MUSA_GR_SHARE_WEIGHTS"' not in src:
        errs.append("R4_ENV_DEFAULT: missing `HERD_MUSA_GR_SHARE_WEIGHTS` env var toggle")
    else:
        # Locate the env-var lambda / helper (either inside disp or file-scope helper)
        env_idx = src.find('"HERD_MUSA_GR_SHARE_WEIGHTS"')
        env_win = src[env_idx : min(len(src), env_idx + 240)]
        # Default ON means: returns true when unset or v[0] != '0' (must NOT require v[0] == '1'!)
        if re.search(r"return\s+v\s*&&\s*v\s*\[\s*0\s*\]\s*==\s*'1'", env_win):
            errs.append("R4_ENV_DEFAULT: `HERD_MUSA_GR_SHARE_WEIGHTS` must default ON (not opt-in `v && v[0] == '1'`)")
        if not re.search(r"(?:!\s*\(\s*v\s*&&\s*v\s*\[\s*0\s*\]\s*==\s*'0'\s*\)|!\s*v\s*\|\|\s*v\s*\[\s*0\s*\]\s*!=\s*'0')", env_win):
            errs.append("R4_ENV_DEFAULT: `HERD_MUSA_GR_SHARE_WEIGHTS` must enable unless `v && v[0] == '0'`")

    dbody = disp.body
    launches = _extract_kernel_launches(dbody)
    by_name: dict[str, list[tuple[str, str, str]]] = {}
    for kname, targs, cfg, args in launches:
        by_name.setdefault(kname, []).append((targs, cfg, args))

    # Required kernel instantiations in dispatcher
    for req_k, req_count in (
        ("imma_gr_fused_norm_down_20x4x256_r2_kernel", 4),
        ("imma_gr_fused_norm_down_20x4x256_kernel", 4),
        ("imma_gr_finish_up_gate_mean_32x256_rN_kernel", 8),  # 4 for R=2 + 4 for R=4
        ("imma_gr_finish_up_gate_mean_32x256_kernel", 4),
    ):
        got = len(by_name.get(req_k, []))
        if got < req_count:
            errs.append(f"R4_DISPATCH: `{req_k}` expected >= {req_count} template launches, found {got}")

    # Verify R=2 and R=4 instantiations of 32x256_rN both exist
    up_rn = by_name.get("imma_gr_finish_up_gate_mean_32x256_rN_kernel", [])
    r2_insts = [t for t, _, _ in up_rn if re.match(r"^\s*2\s*,", t)]
    r4_insts = [t for t, _, _ in up_rn if re.match(r"^\s*4\s*,", t)]
    if len(r2_insts) < 4:
        errs.append(f"R4_DISPATCH: `32x256_rN<2, ...>` needs 4 (IS_U4_UP x UPDATE_R) launches, found {len(r2_insts)}")
    if len(r4_insts) < 4:
        errs.append(f"R4_DISPATCH: `32x256_rN<4, ...>` needs 4 (IS_U4_UP x UPDATE_R) launches, found {len(r4_insts)}")

    # Verify grid formulas for r2 z-dim and r4 y-dim
    if not re.search(r"\(\s*rows\s*\+\s*1\s*\)\s*(?:>>\s*1|/\s*2)", dbody):
        errs.append("R4_DISPATCH: `20x4x256_r2` missing `z = (rows + 1) >> 1` (or `/ 2`) grid formula")
    if not re.search(r"\(\s*rows\s*\+\s*3\s*\)\s*(?:>>\s*2|/\s*4)", dbody):
        errs.append("R4_DISPATCH: `32x256_rN<4>` missing `y = (rows + 3) / 4` (or `>> 2`) grid formula")

    return errs


def audit_all_m6a(src: str) -> list[str]:
    return (
        audit_r1_skip_zero_and_10x4_2deep(src)
        + audit_r2_up_rN_kernel(src)
        + audit_r3_down_r2_kernel(src)
        + audit_r4_host_dispatch(src)
    )


# =============================================================================
# 3. Exact IEEE-754 Float32 / Binary16 0-ULP Bit-Parity Simulator & Oracle
# =============================================================================

_CANARY_F32_BITS = 0x7FC01234  # Distinctive quiet-NaN payload canary for output buffers
_CANARY_F32 = struct.unpack("<f", struct.pack("<I", _CANARY_F32_BITS))[0]
_INPUT_GUARD_F32 = struct.unpack("<f", struct.pack("<f", 3.1415927))[0]  # Finite non-NaN guard for OOB-read input rows


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_fma(a: float, b: float, c: float) -> float:
    return f32(math.fma(f32(a), f32(b), f32(c)))


def f32_exp(x: float) -> float:
    x = f32(x)
    if x < -88.72283935546875:
        return 0.0
    if x > 88.72283935546875:
        return float("inf")
    return f32(math.exp(x))


def f32_rsqrt(x: float) -> float:
    return f32(1.0 / math.sqrt(f32(x)))


def float2int_rn(x: float) -> int:
    return int(round(f32(x)))


def fp16_to_f32(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<f", struct.unpack("<e", struct.pack("<H", u16 & 0xFFFF))[0]))[0]


def f32_to_fp16_u16(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", f32(x)))[0]


def dp4a_u8(a: int, b: int, acc: int) -> int:
    s = (
        (a & 0xFF) * (b & 0xFF)
        + ((a >> 8) & 0xFF) * ((b >> 8) & 0xFF)
        + ((a >> 16) & 0xFF) * ((b >> 16) & 0xFF)
        + ((a >> 24) & 0xFF) * ((b >> 24) & 0xFF)
    )
    return (acc + s) & 0xFFFFFFFF


def pack4_u8(v0: float, v1: float, v2: float, v3: float, inv: float) -> tuple[int, int]:
    q0 = max(-127, min(127, float2int_rn(f32(v0 * inv)))) + 128
    q1 = max(-127, min(127, float2int_rn(f32(v1 * inv)))) + 128
    q2 = max(-127, min(127, float2int_rn(f32(v2 * inv)))) + 128
    q3 = max(-127, min(127, float2int_rn(f32(v3 * inv)))) + 128
    word = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24)
    return word, q0 + q1 + q2 + q3


def _warp_xor_sum_f32(vals_32: list[float]) -> float:
    """Bit-exact 32-lane __shfl_xor_sync(16,8,4,2,1) float32 reduction."""
    v = [f32(x) for x in vals_32]
    for off in (16, 8, 4, 2, 1):
        v = [f32(v[i] + v[i ^ off]) for i in range(32)]
    return v[0]


def _warp_xor_max_f32(vals_32: list[float]) -> float:
    v = [f32(x) for x in vals_32]
    for off in (16, 8, 4, 2, 1):
        v = [f32(max(v[i], v[i ^ off])) for i in range(32)]
    return v[0]


def _warp_xor_sum_u32(vals_32: list[int]) -> int:
    v = [x & 0xFFFFFFFF for x in vals_32]
    for off in (16, 8, 4, 2, 1):
        v = [(v[i] + v[i ^ off]) & 0xFFFFFFFF for i in range(32)]
    return v[0]


def block_max_256(tid_vals: list[float]) -> float:
    sw = [_warp_xor_max_f32(tid_vals[w * 32 : (w + 1) * 32]) for w in range(8)]
    return f32(max(max(max(sw[0], sw[1]), max(sw[2], sw[3])), max(max(sw[4], sw[5]), max(sw[6], sw[7]))))


def block_sum_u_256(tid_vals: list[int]) -> int:
    sw = [_warp_xor_sum_u32(tid_vals[w * 32 : (w + 1) * 32]) for w in range(8)]
    return (((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]))) & 0xFFFFFFFF


def block_sum_f_512(tid_vals: list[float]) -> float:
    sw = [_warp_xor_sum_f32(tid_vals[w * 32 : (w + 1) * 32]) for w in range(16)]
    s = sw[0]
    for i in range(1, 16):
        s = f32(s + sw[i])
    return s


def block_max_512(tid_vals: list[float]) -> float:
    sw = [_warp_xor_max_f32(tid_vals[w * 32 : (w + 1) * 32]) for w in range(16)]
    m = sw[0]
    for i in range(1, 16):
        m = f32(max(m, sw[i]))
    return m


def block_sum_u_512(tid_vals: list[int]) -> int:
    sw = [_warp_xor_sum_u32(tid_vals[w * 32 : (w + 1) * 32]) for w in range(16)]
    s = sw[0]
    for i in range(1, 16):
        s = (s + sw[i]) & 0xFFFFFFFF
    return s


def _signed_i32(u: int) -> int:
    u &= 0xFFFFFFFF
    return u - 0x100000000 if (u & 0x80000000) else u


class SyntheticGrCase:
    """Full-geometry (n_in=8192, n_embd=2048, hc=4) deterministic test fixture with canary guards."""

    def __init__(
        self,
        seed: int,
        rows: int,
        hc_lr: int,
        n_pad: int,
        fused_inj: bool,
        is_u4_down: bool,
        is_u4_up: bool,
        write_prev: bool,
        do_moe: bool,
        smooth_mode: str,
        pattern: str,
    ) -> None:
        self.rng = random.Random(seed)
        self.rows = rows
        self.hc_lr = hc_lr
        self.n_pad = n_pad
        self.fused_inj = fused_inj
        self.n_act = hc_lr + 4 if fused_inj else hc_lr
        self.is_u4_down = is_u4_down
        self.is_u4_up = is_u4_up
        self.write_prev = write_prev
        self.do_moe = do_moe
        self.eps = f32(1e-6)
        self.down_out_scale = f32(0.875)
        self.up_out_scale = f32(1.125)
        self.n_used = 4

        # Extra guard row (+1) filled with canary values to prove strict 0-OOB on odd tail rows!
        self.alloc_rows = rows + 1

        def gen_vec(row_idx: int, length: int) -> list[float]:
            if row_idx >= rows:
                return [_CANARY_F32] * length
            if pattern == "all_zero_both":
                return [0.0] * length
            if pattern == "all_zero_row0" and row_idx == 0:
                return [0.0] * length
            if pattern == "all_zero_row1" and row_idx == 1:
                return [0.0] * length
            if pattern == "mixed_zero_nonzero_r4" and (row_idx % 2 == 1):
                return [0.0] * length
            if pattern == "half_contrast":
                # Low 1024 tiny, high 1024 huge -> brutally catches missing/broken Pass-1 q0_hi/q1_hi swap!
                out = []
                for k in range(length):
                    if (k % 2048) < 1024:
                        out.append(f32(self.rng.uniform(-0.02, 0.02)))
                    else:
                        out.append(f32(self.rng.uniform(-6.0, 6.0)))
                return out
            if pattern == "subnormal_tiny":
                return [f32(self.rng.uniform(-1e-18, 1e-18)) for _ in range(length)]
            if pattern == "large_sat":
                return [f32(self.rng.uniform(-180.0, 180.0)) for _ in range(length)]
            return [f32(self.rng.uniform(-2.5, 2.5)) for _ in range(length)]

        self.r_io_init: list[list[list[float]]] = [
            [gen_vec(r, 2048) for _ in range(4)] for r in range(self.alloc_rows)
        ]
        self.block_out: list[list[float]] = [gen_vec(r, 2048) for r in range(self.alloc_rows)]
        self.prev_inj: list[list[float]] = [
            ([f32(self.rng.uniform(-1.5, 1.5)) for _ in range(4)] if r < rows else [_CANARY_F32] * 4)
            for r in range(self.alloc_rows)
        ]
        self.w_norm: list[list[float]] = [
            [f32(self.rng.uniform(0.5, 1.8)) for _ in range(2048)] for _ in range(4)
        ]
        if smooth_mode == "non_unit" and is_u4_down:
            self.w_smooth: list[list[int]] | None = [
                [f32_to_fp16_u16(self.rng.choice([0.35, 0.5, 1.75, 2.5])) for _ in range(2048)]
                for _ in range(4)
            ]
        else:
            self.w_smooth = None

        # MoE combine inputs (when do_moe=True)
        self.fo: list[list[float]] = [gen_vec(r, 2048) for r in range(self.alloc_rows)]
        self.sg: list[float] = [f32(self.rng.uniform(-1.0, 1.0)) if r < rows else _CANARY_F32 for r in range(self.alloc_rows)]
        self.w_moe: list[list[float]] = [
            ([f32(self.rng.uniform(0.05, 0.5)) for _ in range(self.n_used)] if r < rows else [_CANARY_F32] * self.n_used)
            for r in range(self.alloc_rows)
        ]
        self.d_exp: list[list[list[float]]] = [
            [gen_vec(r, 2048) for _ in range(self.n_used)] for r in range(self.alloc_rows)
        ]

        # Packed down weights (subset of sub_g blocks built lazily per block for speed, deterministic per (sub_g, ks))
        self.wd_scales: list[float] = [
            f32(self.rng.uniform(0.01, 0.08)) if mr < self.n_act else 0.0 for mr in range(n_pad)
        ]
        # Up weights per stream c in [0..3], d in [0..2047] (generated deterministically per b32)
        self.wu_scales: list[float] = [f32(self.rng.uniform(0.01, 0.06)) for _ in range(4 * 2048)]
        self._down_blk_cache: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
        self._up_blk_cache: dict[int, tuple[list[list[list[tuple[int, int, int, int]]]], list[int]]] = {}

    def get_down_weight_words(self, sub_g: int, ks: int) -> list[tuple[int, int, int, int]]:
        """Return uint4 words for a 16-row down sub-block: shape [k_seg * 64] (indexed by [kt * 64 + lane64])."""
        key = (sub_g, ks)
        if key not in self._down_blk_cache:
            r = random.Random((sub_g + 1) * 10007 + ks * 997 + (1 if self.is_u4_down else 0))
            k_seg = 16 if self.is_u4_down else 32
            # 16 rows x 4 k4 = 64 lane64 entries per kt
            tbl = [
                (r.getrandbits(32), r.getrandbits(32), r.getrandbits(32), r.getrandbits(32))
                for _ in range(k_seg * 64)
            ]
            self._down_blk_cache[key] = tbl
        return self._down_blk_cache[key]

    def get_up_block(self, b32: int) -> tuple[list[list[list[tuple[int, int, int, int]]]], list[int]]:
        """Return (w_up[c][kt][l128] -> uint4, wu_sums_32[c*32 + row32])."""
        if b32 not in self._up_blk_cache:
            r = random.Random((b32 + 1) * 31337 + self.hc_lr * 17 + (1 if self.is_u4_up else 0))
            k_tiles = (self.hc_lr >> 7) if self.is_u4_up else (self.hc_lr >> 6)
            w_up = [
                [
                    [
                        (r.getrandbits(32), r.getrandbits(32), r.getrandbits(32), r.getrandbits(32))
                        for _ in range(128)
                    ]
                    for _ in range(k_tiles)
                ]
                for _ in range(4)
            ]
            wu_sums = [0] * (4 * 32)
            for c in range(4):
                for row32 in range(32):
                    ws = 0
                    for k4 in range(4):
                        l128 = row32 * 4 + k4
                        for kt in range(k_tiles):
                            w0, w1, w2, w3 = w_up[c][kt][l128]
                            if self.is_u4_up:
                                for ww in (w0, w1, w2, w3):
                                    ws = dp4a_u8(ww & 0x0F0F0F0F, 0x01010101, ws)
                                    ws = dp4a_u8((ww >> 4) & 0x0F0F0F0F, 0x01010101, ws)
                            else:
                                for ww in (w0, w1, w2, w3):
                                    ws = dp4a_u8(ww, 0x01010101, ws)
                    wu_sums[c * 32 + row32] = ws
            self._up_blk_cache[b32] = (w_up, wu_sums)
        return self._up_blk_cache[b32]


def _prep_row_20x4x256(
    case: SyntheticGrCase,
    row: int,
    ks: int,
    fault: str | None = None,
) -> tuple[list[int], list[int], float, int, list[float]]:
    """Simulate 256T RMSNorm (16-warp order) + optional w_smooth + quantize -> (sx_lo[256], sx_hi[256], xsc, xsu, gr_xn[2048])."""
    r_vec = case.r_io_init[row][ks]
    wn = case.w_norm[ks]
    c = list(r_vec)
    if case.write_prev:
        gw = f32(2.0 * f32(1.0 / f32(1.0 + f32_exp(f32(-case.prev_inj[row][ks] * 0.25)))))
        ao = case.block_out[row]
        c = [f32_fma(ao[i], gw, c[i]) for i in range(2048)]

    # Wave J3 16-warp reduction order (warps 0..7 on low half c0, warps 8..15 on high half c1)
    ss0_t = [f32(f32(f32(c[4 * t] * c[4 * t]) + f32(c[4 * t + 1] * c[4 * t + 1])) + f32(c[4 * t + 2] * c[4 * t + 2]) + f32(c[4 * t + 3] * c[4 * t + 3])) for t in range(256)]
    ss1_t = [f32(f32(f32(c[1024 + 4 * t] * c[1024 + 4 * t]) + f32(c[1024 + 4 * t + 1] * c[1024 + 4 * t + 1])) + f32(c[1024 + 4 * t + 2] * c[1024 + 4 * t + 2]) + f32(c[1024 + 4 * t + 3] * c[1024 + 4 * t + 3])) for t in range(256)]
    s_wrms = [_warp_xor_sum_f32(ss0_t[w * 32 : (w + 1) * 32]) for w in range(8)] + [
        _warp_xor_sum_f32(ss1_t[w * 32 : (w + 1) * 32]) for w in range(8)
    ]
    ss_tot = s_wrms[0]
    for i in range(1, 16):
        ss_tot = f32(ss_tot + s_wrms[i])
    inv = f32_rsqrt(f32(f32(ss_tot * f32(1.0 / 2048.0)) + case.eps))
    x = [f32(f32(c[i] * inv) * wn[i]) for i in range(2048)]

    if case.w_smooth is not None:
        sm_s = case.w_smooth[ks]
        q = [f32(x[i] * fp16_to_f32(sm_s[i])) for i in range(2048)]
    else:
        q = list(x)

    # Fault injection CE5: smooth factor erroneously pollutes gr_xn!
    gr_xn_out = list(q) if fault == "smooth_before_gr_xn" else list(x)

    am_t = [
        f32(
            max(
                max(max(abs(q[4 * t]), abs(q[4 * t + 1])), max(abs(q[4 * t + 2]), abs(q[4 * t + 3]))),
                max(max(abs(q[1024 + 4 * t]), abs(q[1024 + 4 * t + 1])), max(abs(q[1024 + 4 * t + 2]), abs(q[1024 + 4 * t + 3]))),
            )
        )
        for t in range(256)
    ]
    amax = block_max_256(am_t)
    xsc = f32(amax * f32(1.0 / 127.0)) if amax > 0.0 else 0.0
    qinv = f32(127.0 / amax) if amax > 0.0 else 0.0
    sx_lo = [0] * 256
    sx_hi = [0] * 256
    lsum_t = [0] * 256
    if amax > 0.0:
        for t in range(256):
            w0, s0 = pack4_u8(q[4 * t], q[4 * t + 1], q[4 * t + 2], q[4 * t + 3], qinv)
            w1, s1 = pack4_u8(q[1024 + 4 * t], q[1024 + 4 * t + 1], q[1024 + 4 * t + 2], q[1024 + 4 * t + 3], qinv)
            sx_lo[t] = w0
            sx_hi[t] = w1
            lsum_t[t] = s0 + s1
    else:
        sx_lo = [0x80808080] * 256
        sx_hi = [0x80808080] * 256
        lsum_t = [8 * 128] * 256
    xsu = block_sum_u_256(lsum_t)
    return sx_lo, sx_hi, xsc, xsu, gr_xn_out


def sim_down_20x4x256_r1(
    case: SyntheticGrCase, sub_gs: list[int]
) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    """Reference original r1 kernel over all `rows` and all `n_pad` (with canary tail row)."""
    gr_xn = [[[_CANARY_F32] * 2048 for _ in range(4)] for _ in range(case.alloc_rows)]
    partials = [[[_CANARY_F32] * case.n_pad for _ in range(4)] for _ in range(case.alloc_rows)]

    for row in range(case.rows):
        for ks in range(4):
            sx_lo, sx_hi, xsc, xsu, gx = _prep_row_20x4x256(case, row, ks)
            sx = sx_lo + sx_hi
            if 0 in sub_gs:
                gr_xn[row][ks] = gx
            k_seg = 16 if case.is_u4_down else 32
            for sub_g in sub_gs:
                w_tbl = case.get_down_weight_words(sub_g, ks)
                sr_a = [0] * 64
                sr_w = [0] * 64
                for k_sub in range(4):
                    for col16 in range(16):
                        acc_lanes = [0] * 4
                        ws_lanes = [0] * 4
                        for k4 in range(4):
                            lane64 = col16 * 4 + k4
                            acc = 0
                            wsum = 0
                            for kt in range(k_sub, k_seg, 4):
                                w0, w1, w2, w3 = w_tbl[kt * 64 + lane64]
                                if case.is_u4_down:
                                    base = kt * 32 + k4
                                    for idx, ww in enumerate((w0, w1, w2, w3)):
                                        lo = ww & 0x0F0F0F0F
                                        hi = (ww >> 4) & 0x0F0F0F0F
                                        acc = dp4a_u8(lo, sx[base + idx * 8], acc)
                                        acc = dp4a_u8(hi, sx[base + idx * 8 + 4], acc)
                                        wsum = dp4a_u8(lo, 0x01010101, wsum)
                                        wsum = dp4a_u8(hi, 0x01010101, wsum)
                                else:
                                    base = kt * 16 + k4
                                    for idx, ww in enumerate((w0, w1, w2, w3)):
                                        acc = dp4a_u8(ww, sx[base + idx * 4], acc)
                                        wsum = dp4a_u8(ww, 0x01010101, wsum)
                            acc_lanes[k4] = acc
                            ws_lanes[k4] = wsum
                        sr_a[k_sub * 16 + col16] = sum(acc_lanes) & 0xFFFFFFFF
                        sr_w[k_sub * 16 + col16] = sum(ws_lanes) & 0xFFFFFFFF
                for col16 in range(16):
                    dot_u = (sr_a[col16] + sr_a[16 + col16] + sr_a[32 + col16] + sr_a[48 + col16]) & 0xFFFFFFFF
                    ws_u = (sr_w[col16] + sr_w[16 + col16] + sr_w[32 + col16] + sr_w[48 + col16]) & 0xFFFFFFFF
                    if case.is_u4_down:
                        sd = _signed_i32(dot_u - ((ws_u << 7) & 0xFFFFFFFF) - ((xsu << 3) & 0xFFFFFFFF) + (2048 << 10))
                    else:
                        sd = _signed_i32(dot_u - (((ws_u + xsu) << 7) & 0xFFFFFFFF) + 2048 * 16384)
                    partials[row][ks][sub_g * 16 + col16] = f32(f32(float(sd)) * xsc)
    return gr_xn, partials


class BarrierDeadlockError(RuntimeError):
    pass


class OobWeightReadError(RuntimeError):
    pass


def sim_down_20x4x256_r2(
    case: SyntheticGrCase,
    sub_gs: list[int],
    fault: str | None = None,
) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    """Simulate Wave M6-A `20x4x256_r2` (Zero-Reload 2-Pass K-Half + skip-zero CTA) with optional fault injection."""
    gr_xn = [[[_CANARY_F32] * 2048 for _ in range(4)] for _ in range(case.alloc_rows)]
    # Notice: when fault == "stride_n_act", down writes with stride n_act into flat buffer while up reads with n_pad!
    partials = [[[_CANARY_F32] * case.n_pad for _ in range(4)] for _ in range(case.alloc_rows)]

    n_sub_active = (case.n_act + 15) // 16
    if fault == "skip_zero_miss_inj":
        n_sub_active = (case.hc_lr + 15) // 16
    active_sub_gs = [sg for sg in sub_gs if sg < n_sub_active]

    z_blocks = (case.rows + 1) >> 1
    k_seg = 16 if case.is_u4_down else 32
    k_half = k_seg >> 1

    for bz in range(z_blocks):
        row0 = bz * 2
        m_rows = min(2, case.rows - row0)
        for ks in range(4):
            sx_lo0, sx_hi0, xsc0, xsu0, gx0 = _prep_row_20x4x256(case, row0, ks, fault=fault)
            if 0 in active_sub_gs:
                gr_xn[row0][ks] = gx0

            # Fault CE1: barrier placed inside thread-divergent guard or Pass sync inside `if (m_rows >= 2)` when m_rows==1
            if fault == "sync_inside_m_rows_deadlock" and m_rows == 1:
                raise BarrierDeadlockError("Pass0->Pass1 barrier nested inside `if (m_rows >= 2)` skipped on odd tail")

            if m_rows >= 2:
                sx_lo1, sx_hi1, xsc1, xsu1, gx1 = _prep_row_20x4x256(case, row0 + 1, ks, fault=fault)
                if 0 in active_sub_gs:
                    gr_xn[row0 + 1][ks] = gx1
                # Fault CE2: missing Row 0 -> Row 1 convergent barrier -> Warp 0 in Row 1 clobbers s_wsum/s_wmax of Row 0!
                if fault == "missing_row0_row1_sync":
                    xsc0 = xsc1
                    xsu0 = xsu1
            else:
                sx_lo1 = [0x80808080] * 256
                sx_hi1 = [0x80808080] * 256
                xsc1, xsu1 = 0.0, 0

            for sub_g in active_sub_gs:
                w_tbl = case.get_down_weight_words(sub_g, ks)
                # Shared union buffer sm.sx[0..511] (2,048 B) aliased with sm.red (sr_a0[64], sr_a1[64], sr_w[64] = 768 B)
                sm_u32 = list(sx_lo0) + list(sx_lo1)
                acc0_g = [[0] * 4 for _ in range(64)]  # [k_sub*16+col16][k4]
                acc1_g = [[0] * 4 for _ in range(64)]
                ws_g = [[0] * 4 for _ in range(64)]

                # Pass 0: K[0..1023]
                for k_sub in range(4):
                    for col16 in range(16):
                        for k4 in range(4):
                            lane64 = col16 * 4 + k4
                            a0, a1, ws = 0, 0, 0
                            for kt in range(k_sub, k_half, 4):
                                w0, w1, w2, w3 = w_tbl[kt * 64 + lane64]
                                if case.is_u4_down:
                                    b0 = kt * 32 + k4
                                    b1 = 256 + b0
                                    for idx, ww in enumerate((w0, w1, w2, w3)):
                                        lo = ww & 0x0F0F0F0F
                                        hi = (ww >> 4) & 0x0F0F0F0F
                                        a0 = dp4a_u8(lo, sm_u32[b0 + idx * 8], a0)
                                        a0 = dp4a_u8(hi, sm_u32[b0 + idx * 8 + 4], a0)
                                        a1 = dp4a_u8(lo, sm_u32[b1 + idx * 8], a1)
                                        a1 = dp4a_u8(hi, sm_u32[b1 + idx * 8 + 4], a1)
                                        ws = dp4a_u8(lo, 0x01010101, ws)
                                        ws = dp4a_u8(hi, 0x01010101, ws)
                                else:
                                    b0 = kt * 16 + k4
                                    b1 = 256 + b0
                                    for idx, ww in enumerate((w0, w1, w2, w3)):
                                        a0 = dp4a_u8(ww, sm_u32[b0 + idx * 4], a0)
                                        a1 = dp4a_u8(ww, sm_u32[b1 + idx * 4], a1)
                                        ws = dp4a_u8(ww, 0x01010101, ws)
                            acc0_g[k_sub * 16 + col16][k4] = a0
                            acc1_g[k_sub * 16 + col16][k4] = a1
                            ws_g[k_sub * 16 + col16][k4] = ws

                # Swap sm.sx[0..511] -> K[1024..2047] (unless fault == "missing_pass1_swap")
                if fault != "missing_pass1_swap":
                    sm_u32 = list(sx_hi0) + list(sx_hi1)

                # Pass 1: K[1024..2047]
                # Fault CE3: missing sm.sx -> sm.red WAR barrier -> Warp 0 (k_sub=0, col16=0..7) finishes Pass 1 first
                # and writes sm.red.{sr_a0, sr_a1, sr_w}[0..7] into sm_u32[0..7], [64..71], [128..135] while Warp 1
                # (k_sub=0, col16=8..15) is still reading sm_u32[0..15], [64..79], [128..143]!
                for k_sub in range(4):
                    for col16 in range(16):
                        if fault == "missing_sx_red_war" and k_sub == 0 and col16 == 8:
                            for c_i in range(8):
                                sm_u32[c_i] = sum(acc0_g[c_i]) & 0xFFFFFFFF
                                sm_u32[64 + c_i] = sum(acc1_g[c_i]) & 0xFFFFFFFF
                                sm_u32[128 + c_i] = sum(ws_g[c_i]) & 0xFFFFFFFF
                        for k4 in range(4):
                            lane64 = col16 * 4 + k4
                            a0 = acc0_g[k_sub * 16 + col16][k4]
                            a1 = acc1_g[k_sub * 16 + col16][k4]
                            ws = ws_g[k_sub * 16 + col16][k4]
                            for kt in range(k_half + k_sub, k_seg, 4):
                                w0, w1, w2, w3 = w_tbl[kt * 64 + lane64]
                                kt_loc = kt - k_half
                                if case.is_u4_down:
                                    b0 = kt_loc * 32 + k4
                                    b1 = 256 + b0
                                    for idx, ww in enumerate((w0, w1, w2, w3)):
                                        lo = ww & 0x0F0F0F0F
                                        hi = (ww >> 4) & 0x0F0F0F0F
                                        a0 = dp4a_u8(lo, sm_u32[b0 + idx * 8], a0)
                                        a0 = dp4a_u8(hi, sm_u32[b0 + idx * 8 + 4], a0)
                                        a1 = dp4a_u8(lo, sm_u32[b1 + idx * 8], a1)
                                        a1 = dp4a_u8(hi, sm_u32[b1 + idx * 8 + 4], a1)
                                        ws = dp4a_u8(lo, 0x01010101, ws)
                                        ws = dp4a_u8(hi, 0x01010101, ws)
                                else:
                                    b0 = kt_loc * 16 + k4
                                    b1 = 256 + b0
                                    for idx, ww in enumerate((w0, w1, w2, w3)):
                                        a0 = dp4a_u8(ww, sm_u32[b0 + idx * 4], a0)
                                        a1 = dp4a_u8(ww, sm_u32[b1 + idx * 4], a1)
                                        ws = dp4a_u8(ww, 0x01010101, ws)
                            acc0_g[k_sub * 16 + col16][k4] = a0
                            acc1_g[k_sub * 16 + col16][k4] = a1
                            ws_g[k_sub * 16 + col16][k4] = ws

                # Reduction via sm.red
                sr_a0 = [sum(acc0_g[i]) & 0xFFFFFFFF for i in range(64)]
                sr_a1 = [sum(acc1_g[i]) & 0xFFFFFFFF for i in range(64)]
                sr_w = [sum(ws_g[i]) & 0xFFFFFFFF for i in range(64)]
                for col16 in range(16):
                    dot0 = (sr_a0[col16] + sr_a0[16 + col16] + sr_a0[32 + col16] + sr_a0[48 + col16]) & 0xFFFFFFFF
                    dot1 = (sr_a1[col16] + sr_a1[16 + col16] + sr_a1[32 + col16] + sr_a1[48 + col16]) & 0xFFFFFFFF
                    ws_u = (sr_w[col16] + sr_w[16 + col16] + sr_w[32 + col16] + sr_w[48 + col16]) & 0xFFFFFFFF
                    if case.is_u4_down:
                        sd0 = _signed_i32(dot0 - ((ws_u << 7) & 0xFFFFFFFF) - ((xsu0 << 3) & 0xFFFFFFFF) + (2048 << 10))
                        sd1 = _signed_i32(dot1 - ((ws_u << 7) & 0xFFFFFFFF) - ((xsu1 << 3) & 0xFFFFFFFF) + (2048 << 10))
                    else:
                        sd0 = _signed_i32(dot0 - (((ws_u + xsu0) << 7) & 0xFFFFFFFF) + 2048 * 16384)
                        sd1 = _signed_i32(dot1 - (((ws_u + xsu1) << 7) & 0xFFFFFFFF) + 2048 * 16384)
                    val0 = f32(f32(float(sd0)) * xsc0)
                    val1 = f32(f32(float(sd1)) * xsc1)
                    if fault == "stride_n_act":
                        # Flat write using wrong stride `n_act`, then decode back into `n_pad` slots -> cross-stream corruption!
                        flat0 = (row0 * 4 + ks) * case.n_act + sub_g * 16 + col16
                        r_dst, rem = divmod(flat0, 4 * case.n_pad)
                        ks_dst, mr_dst = divmod(rem, case.n_pad)
                        if r_dst < case.alloc_rows:
                            partials[r_dst][ks_dst][mr_dst] = val0
                    else:
                        partials[row0][ks][sub_g * 16 + col16] = val0
                    if m_rows >= 2 or fault == "oob_tail_write":
                        partials[row0 + 1][ks][sub_g * 16 + col16] = val1
    return gr_xn, partials


def sim_down_10x4x512(
    case: SyntheticGrCase, sub_gs_16: list[int], fault: str | None = None
) -> tuple[list[list[list[float]]], list[list[list[float]]], list[list[float]]]:
    """Simulate 10x4x512 (with 2-deep prefetch + skip-zero CTA) to verify 0-ULP and tail-guard fault."""
    gr_xn = [[[_CANARY_F32] * 2048 for _ in range(4)] for _ in range(case.alloc_rows)]
    partials = [[[_CANARY_F32] * case.n_pad for _ in range(4)] for _ in range(case.alloc_rows)]
    comb_out = [[_CANARY_F32] * 2048 for _ in range(case.alloc_rows)]

    b32_active = (case.n_act + 31) // 32
    b32_list = sorted({sg >> 1 for sg in sub_gs_16 if (sg >> 1) < b32_active})
    k_seg = 16 if case.is_u4_down else 32

    for row in range(case.rows):
        sgv = f32(1.0 / f32(1.0 + f32_exp(f32(-case.sg[row]))))
        f0 = [f32(case.fo[row][i] * sgv) for i in range(2048)]
        for k in range(case.n_used):
            wk = case.w_moe[row][k]
            dk = case.d_exp[row][k]
            f0 = [f32_fma(wk, dk[i], f0[i]) for i in range(2048)]
        if 0 in b32_list:
            comb_out[row] = list(f0)

        for ks in range(4):
            gw = f32(2.0 * f32(1.0 / f32(1.0 + f32_exp(f32(-case.prev_inj[row][ks] * 0.25)))))
            c0 = [f32_fma(f0[i], gw, case.r_io_init[row][ks][i]) for i in range(2048)]
            ss_t = [
                f32(f32(f32(c0[4 * t] * c0[4 * t]) + f32(c0[4 * t + 1] * c0[4 * t + 1])) + f32(c0[4 * t + 2] * c0[4 * t + 2]) + f32(c0[4 * t + 3] * c0[4 * t + 3]))
                for t in range(512)
            ]
            inv = f32_rsqrt(f32(f32(block_sum_f_512(ss_t) * f32(1.0 / 2048.0)) + case.eps))
            x0 = [f32(f32(c0[i] * inv) * case.w_norm[ks][i]) for i in range(2048)]
            if 0 in b32_list:
                gr_xn[row][ks] = list(x0)
            q0 = (
                [f32(x0[i] * fp16_to_f32(case.w_smooth[ks][i])) for i in range(2048)]
                if case.w_smooth is not None
                else list(x0)
            )
            am_t = [f32(max(max(abs(q0[4 * t]), abs(q0[4 * t + 1])), max(abs(q0[4 * t + 2]), abs(q0[4 * t + 3])))) for t in range(512)]
            amax = block_max_512(am_t)
            xsc = f32(amax * f32(1.0 / 127.0)) if amax > 0.0 else 0.0
            qinv = f32(127.0 / amax) if amax > 0.0 else 0.0
            sx = [0] * 512
            lsum_t = [0] * 512
            if amax > 0.0:
                for t in range(512):
                    w_q, ls = pack4_u8(q0[4 * t], q0[4 * t + 1], q0[4 * t + 2], q0[4 * t + 3], qinv)
                    sx[t] = w_q
                    lsum_t[t] = ls
            else:
                sx = [0x80808080] * 512
                lsum_t = [4 * 128] * 512
            xsu = block_sum_u_512(lsum_t)

            for b32 in b32_list:
                for sub_half in (0, 1):
                    sub_g = b32 * 2 + sub_half
                    w_tbl = case.get_down_weight_words(sub_g, ks)
                    for col16 in range(16):
                        dot_u = 0
                        ws_u = 0
                        for k_sub in range(4):
                            for k4 in range(4):
                                lane64 = col16 * 4 + k4
                                for kt in range(k_sub, k_seg, 4):
                                    # Check 2-deep prefetch bounds
                                    if fault == "missing_2deep_tail_guard" and (kt + 4 >= k_seg):
                                        raise OobWeightReadError(
                                            f"10x4x512 2-deep prefetch OOB at kt={kt}, kt+4={kt+4} >= k_seg={k_seg}"
                                        )
                                    w0, w1, w2, w3 = w_tbl[kt * 64 + lane64]
                                    if case.is_u4_down:
                                        base = kt * 32 + k4
                                        for idx, ww in enumerate((w0, w1, w2, w3)):
                                            lo = ww & 0x0F0F0F0F
                                            hi = (ww >> 4) & 0x0F0F0F0F
                                            dot_u = dp4a_u8(lo, sx[base + idx * 8], dot_u)
                                            dot_u = dp4a_u8(hi, sx[base + idx * 8 + 4], dot_u)
                                            ws_u = dp4a_u8(lo, 0x01010101, ws_u)
                                            ws_u = dp4a_u8(hi, 0x01010101, ws_u)
                                    else:
                                        base = kt * 16 + k4
                                        for idx, ww in enumerate((w0, w1, w2, w3)):
                                            dot_u = dp4a_u8(ww, sx[base + idx * 4], dot_u)
                                            ws_u = dp4a_u8(ww, 0x01010101, ws_u)
                        if case.is_u4_down:
                            sd = _signed_i32(dot_u - ((ws_u << 7) & 0xFFFFFFFF) - ((xsu << 3) & 0xFFFFFFFF) + (2048 << 10))
                        else:
                            sd = _signed_i32(dot_u - (((ws_u + xsu) << 7) & 0xFFFFFFFF) + 2048 * 16384)
                        mr = sub_g * 16 + col16
                        if mr < case.n_pad:
                            partials[row][ks][mr] = f32(f32(float(sd)) * xsc)
    return gr_xn, partials, comb_out


def sim_up_32x256_rN(
    case: SyntheticGrCase,
    R: int,
    partials: list[list[list[float]]],
    gr_xn: list[list[list[float]]],
    upd_ao: list[list[float]] | None,
    upd_inj: list[list[float]] | None,
    b32_list: list[int],
    fault: str | None = None,
) -> dict[str, object]:
    """Simulate `32x256` (R=1 reference) or `32x256_rN<R>` (R in {2, 4}) with canary tail tracking."""
    r_io = [[[v for v in case.r_io_init[r][c]] for c in range(4)] for r in range(case.alloc_rows)]
    gr_lo = [[_CANARY_F32] * case.hc_lr for _ in range(case.alloc_rows)]
    out_inj = [[_CANARY_F32] * 4 for _ in range(case.alloc_rows)]
    out_mixed = [[_CANARY_F32] * 2048 for _ in range(case.alloc_rows)]

    update_r = upd_ao is not None and upd_inj is not None
    y_blocks = (case.rows + R - 1) // R
    k_tiles = (case.hc_lr >> 7) if case.is_u4_up else (case.hc_lr >> 6)

    for by in range(y_blocks):
        row_base = by * R
        m_rows = min(R, case.rows - row_base)
        for b32 in b32_list:
            w_up, wu_sums = case.get_up_block(b32)
            s_lo: list[list[int]] = [[0] * 64 for _ in range(R)]
            s_lo_sc: list[float] = [0.0] * R
            s_lo_su: list[int] = [0] * R
            # Shared union `sm.prep.s_lo_q` simulated across rows to expose missing Phase-1 WAR barrier (CE9)
            prep_lo_q_prev: list[int] | None = None

            for r in range(R):
                if r >= m_rows and fault != "oob_tail_write":
                    continue
                row = row_base + r
                pbase = partials[row]

                def finish_dot(mr: int) -> float:
                    s4 = f32(f32(f32(pbase[0][mr] + pbase[1][mr]) + pbase[2][mr]) + pbase[3][mr])
                    return f32(s4 * f32(case.wd_scales[mr] * case.down_out_scale))

                if b32 == 0 and case.fused_inj:
                    for t in range(4):
                        out_inj[row][t] = finish_dot(case.hc_lr + t)

                y = [0.0] * 256
                for t in range(case.hc_lr):
                    v = f32(finish_dot(t) * 0.25)
                    yv = f32(v / f32(1.0 + f32_exp(f32(-v))))
                    y[t] = yv
                    if b32 == 0:
                        gr_lo[row][t] = yv

                row_amax = block_max_256([f32(abs(yv)) for yv in y])
                if update_r:
                    gw = [f32(2.0 * f32(1.0 / f32(1.0 + f32_exp(f32(-upd_inj[row][c] * 0.25))))) for c in range(4)]
                    for c in range(4):
                        for col in range(32):
                            d = b32 * 32 + col
                            r_io[row][c][d] = f32_fma(upd_ao[row][d], gw[c], r_io[row][c][d])

                lo_sc = f32((f32(row_amax * f32(1.0 / 127.0)) if row_amax > 0.0 else 0.0) * case.up_out_scale)
                lo_inv = f32(127.0 / row_amax) if row_amax > 0.0 else 0.0
                u_vals = [0] * 256
                lo_q = [0] * 256
                for t in range(case.hc_lr):
                    uv = (max(-127, min(127, float2int_rn(f32(y[t] * lo_inv)))) + 128) if row_amax > 0.0 else 128
                    u_vals[t] = uv
                    lo_q[t] = uv
                lo_su = block_sum_u_256(u_vals)
                if fault == "missing_phase1_prep_sync" and r == 1 and prep_lo_q_prev is not None:
                    # Simulate fast warp in r=1 overwriting s_lo_q before slow warp in r=0 finishes packing s_lo[0]!
                    for t in range(case.hc_lr >> 2):
                        s_lo[0][t] = lo_q[t * 4] | (lo_q[t * 4 + 1] << 8) | (lo_q[t * 4 + 2] << 16) | (lo_q[t * 4 + 3] << 24)
                prep_lo_q_prev = lo_q
                for t in range(case.hc_lr >> 2):
                    s_lo[r][t] = lo_q[t * 4] | (lo_q[t * 4 + 1] << 8) | (lo_q[t * 4 + 2] << 16) | (lo_q[t * 4 + 3] << 24)
                s_lo_sc[r] = lo_sc
                s_lo_su[r] = lo_su

            # Phase 2 & 3: shared weights across R rows
            for row32 in range(32):
                d = b32 * 32 + row32
                mix_halves = [[0.0, 0.0] for _ in range(R)]
                for half in (0, 1):
                    cA, cB = half * 2, half * 2 + 1
                    aA = [[0] * 4 for _ in range(R)]
                    aB = [[0] * 4 for _ in range(R)]
                    for k4 in range(4):
                        l128 = row32 * 4 + k4
                        for kt in range(k_tiles):
                            wA0, wA1, wA2, wA3 = w_up[cA][kt][l128]
                            wB0, wB1, wB2, wB3 = w_up[cB][kt][l128]
                            for r in range(R):
                                if case.is_u4_up:
                                    base = kt * 32 + k4
                                    xs = [s_lo[r][base + j * 4] for j in range(8)]
                                    for idx, ww in enumerate((wA0, wA1, wA2, wA3)):
                                        aA[r][k4] = dp4a_u8(ww & 0x0F0F0F0F, xs[idx * 2], aA[r][k4])
                                        aA[r][k4] = dp4a_u8((ww >> 4) & 0x0F0F0F0F, xs[idx * 2 + 1], aA[r][k4])
                                    for idx, ww in enumerate((wB0, wB1, wB2, wB3)):
                                        aB[r][k4] = dp4a_u8(ww & 0x0F0F0F0F, xs[idx * 2], aB[r][k4])
                                        aB[r][k4] = dp4a_u8((ww >> 4) & 0x0F0F0F0F, xs[idx * 2 + 1], aB[r][k4])
                                else:
                                    base = kt * 16 + k4
                                    xs = [s_lo[r][base + j * 4] for j in range(4)]
                                    for idx, ww in enumerate((wA0, wA1, wA2, wA3)):
                                        aA[r][k4] = dp4a_u8(ww, xs[idx], aA[r][k4])
                                    for idx, ww in enumerate((wB0, wB1, wB2, wB3)):
                                        aB[r][k4] = dp4a_u8(ww, xs[idx], aB[r][k4])
                    # Shared metadata read (1x per stream, reused across all r in [0..m_rows-1])
                    wsA = wu_sums[cA * 32 + row32]
                    wsB = wu_sums[cB * 32 + row32]
                    scA = case.wu_scales[cA * 2048 + d]
                    scB = case.wu_scales[cB * 2048 + d]
                    for r in range(R):
                        if r >= m_rows and fault != "oob_tail_write":
                            continue
                        row = row_base + r
                        dotA = sum(aA[r]) & 0xFFFFFFFF
                        dotB = sum(aB[r]) & 0xFFFFFFFF
                        mh = 0.0
                        for c_idx, dot_u, ws_m, sc_m in ((cA, dotA, wsA, scA), (cB, dotB, wsB, scB)):
                            if case.is_u4_up:
                                sd = _signed_i32(dot_u - ((ws_m << 7) & 0xFFFFFFFF) - ((s_lo_su[r] << 3) & 0xFFFFFFFF) + (case.hc_lr << 10))
                            else:
                                sd = _signed_i32(dot_u - (((ws_m + s_lo_su[r]) << 7) & 0xFFFFFFFF) + case.hc_lr * 16384)
                            gate = f32(f32(float(sd)) * f32(sc_m * s_lo_sc[r]))
                            xv = gr_xn[row][c_idx][d]
                            mh = f32_fma(xv, f32(1.0 / f32(1.0 + f32_exp(f32(-gate)))), mh)
                        mix_halves[r][half] = mh
                for r in range(R):
                    if r >= m_rows and fault != "oob_tail_write":
                        continue
                    row = row_base + r
                    out_mixed[row][d] = f32(f32(mix_halves[r][0] + mix_halves[r][1]) * 0.25)

    return {"r_io": r_io, "gr_lo": gr_lo, "out_inj": out_inj, "out_mixed": out_mixed}


def dispatch_oracle(rows: int, hc_lr: int, fused_inj: bool, do_moe: bool, env_share: str | None) -> tuple[str, int, int, str, int]:
    """Contract-derived host dispatch oracle for R1.1 + R4."""
    share_on = not (env_share is not None and env_share.startswith("0"))
    n_act = (hc_lr + 4) if fused_inj else hc_lr
    if do_moe:
        down_k = "10x4x512"
        down_gx = (n_act + 31) // 32
        down_gz = rows
    elif share_on and rows >= 2:
        down_k = "20x4x256_r2"
        down_gx = (n_act + 15) // 16
        down_gz = (rows + 1) >> 1
    else:
        down_k = "20x4x256_r1"
        down_gx = (n_act + 15) // 16
        down_gz = rows

    if share_on and rows >= 3:
        up_k = "32x256_r4"
        up_gy = (rows + 3) // 4
    elif share_on and rows == 2:
        up_k = "32x256_r2"
        up_gy = 1
    else:
        up_k = "32x256_r1"
        up_gy = rows
    return down_k, down_gx, down_gz, up_k, up_gy


# =============================================================================
# 4. Algorithm-G CCT Matrix (20 High-Interaction Coordinates)
# =============================================================================

@dataclass(frozen=True)
class CctRow:
    cid: str
    req_subset: tuple[str, ...]
    rows: int
    hc_lr: int
    n_pad: int
    fused_inj: bool
    do_moe: bool
    is_u4_down: bool
    is_u4_up: bool
    write_prev: bool
    smooth_mode: str
    pattern: str
    env_share: str | None


CCT_TABLE: tuple[CctRow, ...] = (
    CctRow("C01_b1_skip0_u8_u8",      ("R1.1", "R4"),                   1, 256, 320, True,  False, False, False, False, "none",     "normal_skew",           None),
    CctRow("C02_b2_u8_u8_wp",         ("R1.1", "R2", "R3", "R4"),       2, 256, 320, True,  False, False, False, True,  "none",     "normal_skew",           None),
    CctRow("C03_b2_u4_smooth_cf03",   ("R1.1", "R2", "R3", "R4"),       2, 256, 320, True,  False, True,  True,  True,  "non_unit", "half_contrast",         "1"),
    CctRow("C04_b2_u4_u8_noinj",      ("R1.1", "R2", "R3", "R4"),       2, 256, 256, False, False, True,  False, False, "non_unit", "normal_skew",           None),
    CctRow("C05_b2_lr128_u8_u4",      ("R1.1", "R2", "R3", "R4"),       2, 128, 192, True,  False, False, True,  True,  "none",     "half_contrast",         None),
    CctRow("C06_b2_zero_row0",        ("R2", "R3"),                     2, 256, 320, True,  False, False, False, False, "none",     "all_zero_row0",         None),
    CctRow("C07_b2_zero_row1",        ("R2", "R3"),                     2, 256, 320, True,  False, True,  True,  True,  "non_unit", "all_zero_row1",         None),
    CctRow("C08_b2_zero_both",        ("R2", "R3"),                     2, 128, 128, False, False, True,  False, False, "none",     "all_zero_both",         None),
    CctRow("C09_b3_odd_tail_r2_r4",   ("R1.1", "R2", "R3", "R4"),       3, 256, 320, True,  False, False, False, True,  "none",     "half_contrast",         None),
    CctRow("C10_b3_odd_u4_smooth",    ("R1.1", "R2", "R3", "R4"),       3, 128, 192, True,  False, True,  True,  False, "non_unit", "normal_skew",           None),
    CctRow("C11_b4_full_r4_u8",       ("R1.1", "R2", "R3", "R4"),       4, 256, 320, True,  False, False, False, True,  "none",     "mixed_zero_nonzero_r4", None),
    CctRow("C12_b4_full_r4_u4_sat",   ("R1.1", "R2", "R3", "R4"),       4, 256, 320, True,  False, True,  True,  True,  "non_unit", "large_sat",             None),
    CctRow("C13_b5_odd_m1_r4",        ("R1.1", "R2", "R3", "R4"),       5, 256, 320, True,  False, True,  False, True,  "non_unit", "normal_skew",           None),
    CctRow("C14_b7_odd_m3_r4",        ("R1.1", "R2", "R3", "R4"),       7, 128, 192, True,  False, False, True,  False, "none",     "half_contrast",         None),
    CctRow("C15_b8_2batch_r4_u8",     ("R1.1", "R2", "R3", "R4"),       8, 256, 320, True,  False, False, False, True,  "none",     "normal_skew",           None),
    CctRow("C16_b2_subnormal",        ("R2", "R3"),                     2, 256, 320, True,  False, False, True,  False, "none",     "subnormal_tiny",        None),
    CctRow("C17_b2_moe_10x4_u8",      ("R1.1", "R1.2", "R2", "R4"),     2, 256, 320, True,  True,  False, False, False, "none",     "normal_skew",           None),
    CctRow("C18_b3_moe_10x4_u4",      ("R1.1", "R1.2", "R2", "R4"),     3, 128, 192, True,  True,  True,  True,  False, "non_unit", "half_contrast",         None),
    CctRow("C19_b4_env_off_fallback", ("R1.1", "R4"),                   4, 256, 320, True,  False, False, False, True,  "none",     "normal_skew",           "0"),
    CctRow("C20_b1_moe_noinj",        ("R1.1", "R1.2", "R4"),           1, 256, 256, False, True,  True,  False, False, "none",     "normal_skew",           None),
)


# =============================================================================
# 5. Closed-Loop Meta-QA Fixtures (2 Distinct Golden Styles + 20 Mutants)
# =============================================================================

_GOLDEN_STYLE_A = r'''
#if defined(__MUSA_BUILD__)
template <bool IS_U4, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_20x4x256_kernel(const uint4* __restrict__ w, const float* __restrict__ r_io,
                                        const float* __restrict__ block_out, const float* __restrict__ prev_inj,
                                        const float* __restrict__ w_norm, const uint16_t* __restrict__ w_smooth,
                                        float* __restrict__ gr_xn, float* __restrict__ partials,
                                        int n_in, int n_out_padded, float eps) {
    __shared__ uint32_t sx[512];
}

template <bool IS_U4>
__global__ void __launch_bounds__(512, 2)
imma_gr_fused_moe_combine_norm_down_10x4x512_kernel(const uint4* __restrict__ w, const float* __restrict__ r_io,
                                                    const float* __restrict__ fo, const float* __restrict__ sg,
                                                    const float* __restrict__ d_exp, const float* __restrict__ w_moe,
                                                    const float* __restrict__ prev_inj, const float* __restrict__ w_norm,
                                                    const uint16_t* __restrict__ w_smooth, float* __restrict__ gr_xn,
                                                    float* __restrict__ comb_out, float* __restrict__ partials,
                                                    int n_in, int n_out_padded, int n_used, float eps) {
    __shared__ union {
        uint32_t sx[512];
        struct { unsigned int sr_a[128]; unsigned int sr_w[128]; } red;
    } sm;
    __shared__ union { float wrms[16]; float wmax[16]; uint32_t wsum[16]; } rbuf;
    __shared__ float s_wm[16];
    __shared__ float s_sg;
    const float inv = rsqrtf(imma_block_sum_f_512_shfl(ss, rbuf.wrms) * (1.0f / 2048.0f) + eps);
    __syncthreads();
    const float amax = imma_block_max_512_shfl(am, rbuf.wmax);
    __syncthreads();
    sm.sx[tid] = pack4_u8_from_f4(q0, qinv, lsum);
    const uint32_t xsu = imma_block_sum_u_512_shfl(lsum, rbuf.wsum);
    if constexpr (IS_U4) {
        const int k128_seg = (n_in >> 7) >> 2;
        if (k_sub < k128_seg) {
            uint4 wv = wp[size_t(kt_beg + k_sub) * 256u];
#pragma unroll 1
            for (int kt = k_sub; kt < k128_seg; kt += 4) {
                const uint4 wv_nxt = (kt + 4 < k128_seg) ? wp[size_t(kt_beg + kt + 4) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t* xp = sm.sx + kt * 32 + k4;
                wv = wv_nxt;
            }
        }
    } else {
        const int k64_seg = (n_in >> 6) >> 2;
        if (k_sub < k64_seg) {
            uint4 wv = wp[size_t(kt_beg + k_sub) * 256u];
#pragma unroll 1
            for (int kt = k_sub; kt < k64_seg; kt += 4) {
                const uint4 wv_nxt = (kt + 4 < k64_seg) ? wp[size_t(kt_beg + kt + 4) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t* xp = sm.sx + kt * 16 + k4;
                wv = wv_nxt;
            }
        }
    }
    __syncthreads();
    if (k4 == 0) { sm.red.sr_a[0] = acc; sm.red.sr_w[0] = wsum; }
    __syncthreads();
}

template <bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_gate_mean_32x256_kernel(const float* __restrict__ partials, const float* __restrict__ wd_scales,
                                          float down_out_scale, int down_n_pad, float* __restrict__ gr_lo,
                                          float* __restrict__ out_inj, bool fused_inj, const uint4* __restrict__ w_up,
                                          const float* __restrict__ wu_scales, const uint32_t* __restrict__ wu_sums,
                                          const float* __restrict__ gr_xn, float* __restrict__ out_mixed,
                                          float* __restrict__ r_io, const float* __restrict__ prev_ao,
                                          const float* __restrict__ prev_inj, float up_out_scale, int hc_lr) {
    __shared__ uint32_t s_lo[64];
}

template <bool IS_U4, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_20x4x256_r2_kernel(const uint4* __restrict__ w, const float* __restrict__ r_io,
                                           const float* __restrict__ block_out, const float* __restrict__ prev_inj,
                                           const float* __restrict__ w_norm, const uint16_t* __restrict__ w_smooth,
                                           float* __restrict__ gr_xn, float* __restrict__ partials,
                                           int n_in, int n_out_padded, int rows, float eps) {
    __shared__ union {
        uint32_t sx[512];
        struct { unsigned int sr_a0[64]; unsigned int sr_a1[64]; unsigned int sr_w[64]; } red;
    } sm;
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    const int row0 = int(blockIdx.z) * 2;
    const int m_rows = min(2, rows - row0);
    // Row 0
    if (sub_g == 0) { gr_xn[0] = x0.x; }
    if (w_smooth) { q0 = imma_apply_smooth_f4(q0, smooth_s, tid); }
    const float amax0 = imma_block_max_256_shfl(am0, s_wmax);
    sm.sx[tid] = pack4_u8_from_f4(q0, qinv0, lsum0);
    uint32_t q0_hi = pack4_u8_from_f4(q1, qinv0, lsum0);
    const uint32_t xsu0 = imma_block_sum_u_256_shfl(lsum0, s_wsum);
    __syncthreads(); // Row0 -> Row1 convergent barrier OUTSIDE if (m_rows >= 2)
    uint32_t q1_hi = 0x80808080u;
    if (m_rows >= 2) {
        if (sub_g == 0) { gr_xn[1] = x0.x; }
        if (w_smooth) { q0 = imma_apply_smooth_f4(q0, smooth_s, tid); }
        const float amax1 = imma_block_max_256_shfl(am1, s_wmax);
        sm.sx[256 + tid] = pack4_u8_from_f4(q0, qinv1, lsum1);
        q1_hi = pack4_u8_from_f4(q1, qinv1, lsum1);
        xsu1 = imma_block_sum_u_256_shfl(lsum1, s_wsum);
    }
    if constexpr (IS_U4) {
        const int k_half = k128_seg >> 1;
        uint4 wv = wp[size_t(kt_beg + k_sub) * 256u];
#pragma unroll 1
        for (int kt = k_sub; kt < k_half; kt += 4) {
            const uint4 wv_nxt = (kt + 4 < k_half) ? wp[size_t(kt_beg + kt + 4) * 256u] : wp[size_t(kt_beg + k_half + k_sub) * 256u];
            const uint32_t* xp0 = sm.sx + kt * 32 + k4;
            wv = wv_nxt;
        }
        __syncthreads();
        sm.sx[tid] = q0_hi;
        if (m_rows >= 2) sm.sx[256 + tid] = q1_hi;
        __syncthreads();
#pragma unroll 1
        for (int kt = k_half + k_sub; kt < k128_seg; kt += 4) {
            const uint32_t* xp0 = sm.sx + (kt - k_half) * 32 + k4;
        }
    } else {
        const int k_half = k64_seg >> 1;
        uint4 wv = wp[size_t(kt_beg + k_sub) * 256u];
#pragma unroll 1
        for (int kt = k_sub; kt < k_half; kt += 4) {
            const uint4 wv_nxt = (kt + 4 < k_half) ? wp[size_t(kt_beg + kt + 4) * 256u] : wp[size_t(kt_beg + k_half + k_sub) * 256u];
            const uint32_t* xp0 = sm.sx + kt * 16 + k4;
            wv = wv_nxt;
        }
        __syncthreads();
        sm.sx[tid] = q0_hi;
        if (m_rows >= 2) sm.sx[256 + tid] = q1_hi;
        __syncthreads();
#pragma unroll 1
        for (int kt = k_half + k_sub; kt < k64_seg; kt += 4) {
            const uint32_t* xp0 = sm.sx + (kt - k_half) * 16 + k4;
        }
    }
    __syncthreads();
    if (k4 == 0) { sm.red.sr_a0[0] = acc0; sm.red.sr_a1[0] = acc1; sm.red.sr_w[0] = wsum; }
    __syncthreads();
    if (tid < 16) {
        partials[row0] = float(sd0) * xsc0;
        if (m_rows >= 2) partials[row0 + 1] = float(sd1) * xsc1;
    }
}

template <int R, bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_gate_mean_32x256_rN_kernel(const float* __restrict__ partials, const float* __restrict__ wd_scales,
                                             float down_out_scale, int down_n_pad, float* __restrict__ gr_lo,
                                             float* __restrict__ out_inj, bool fused_inj, const uint4* __restrict__ w_up,
                                             const float* __restrict__ wu_scales, const uint32_t* __restrict__ wu_sums,
                                             const float* __restrict__ gr_xn, float* __restrict__ out_mixed,
                                             float* __restrict__ r_io, const float* __restrict__ prev_ao,
                                             const float* __restrict__ prev_inj, float up_out_scale, int hc_lr, int rows) {
    static_assert(R == 2 || R == 4);
    const int row_base = int(blockIdx.y) * R;
    const int m_rows = min(R, rows - row_base);
    __shared__ union {
        struct { float s_wmax[8]; uint32_t s_wsum[8]; uint8_t s_lo_q[256]; float s_gw[4]; float s_ao[32]; } prep;
        float s_mix[R * 32];
    } sm;
    __shared__ uint32_t s_lo[R * 64];
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];
    for (int r = 0; r < R; ++r) {
        if (r < m_rows) {
            const float row_amax = imma_block_max_256_shfl(fabsf(y), sm.prep.s_wmax);
            const uint32_t lo_su = imma_block_sum_u_256_shfl(u, sm.prep.s_wsum);
            if (tid < (hc_lr >> 2)) s_lo[r * 64 + tid] = 0u;
        }
        __syncthreads();
    }
    if constexpr (IS_U4_UP) {
        const uint4* wpA = w_up; const uint4* wpB = w_up;
#pragma unroll 1
        for (int kt = 0; kt < k128; ++kt) {
            if constexpr (R >= 4) { aA2 = 0; }
            if (kt + 1 < k128) wA = wpA[size_t(kt + 1) * 256u];
        }
    } else {
        const uint4* wpA = w_up; const uint4* wpB = w_up;
#pragma unroll 1
        for (int kt = 0; kt < k64; ++kt) {
            if constexpr (R >= 4) { aA2 = 0; }
            if (kt + 1 < k64) wA = wpA[size_t(kt + 1) * 256u];
        }
    }
    if (k4 == 0) {
        const uint32_t wsA = wu_sums[mrA]; const float scA = wu_scales[mrA];
        const uint32_t wsB = wu_sums[mrB]; const float scB = wu_scales[mrB];
        if (half == 1) sm.s_mix[0] = 0.0f;
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        for (int r = 0; r < R; ++r) {
            if (r < m_rows) out_mixed[size_t(row_base + r) * 2048u + size_t(d)] = 0.0f;
        }
    }
}

bool imma_gr_fused_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                              float* r_io, const float* block_out, const float* prev_inj,
                                              const float* w_norm, float* gr_xn, float* gr_lo,
                                              float* out_inj, float* out_mixed,
                                              int hc_lr, int n_embd, int hc, int rows, float eps,
                                              bool write_prev, bool fused_inj,
                                              const ImmaGrFusedMoeCombine* moe_combine,
                                              void* work_scratch, size_t work_bytes, void* stream) {
    static const bool share_on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_SHARE_WEIGHTS");
        return !(v && v[0] == '0');
    }();
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    if (do_moe) {
        const dim3 pgrid(unsigned((n_act + 31) / 32), 4u, unsigned(rows));
        imma_gr_fused_moe_combine_norm_down_10x4x512_kernel<true><<<pgrid, 512, 0, s>>>(
            wd_u4, r_io, fo, sg, d, w, inj, w_norm, wd_sm, gr_xn, comb_buf, partials, w_down.n_in, n_pad, n_used, eps);
        imma_gr_fused_moe_combine_norm_down_10x4x512_kernel<false><<<pgrid, 512, 0, s>>>(
            wd_u4, r_io, fo, sg, d, w, inj, w_norm, nullptr, gr_xn, comb_buf, partials, w_down.n_in, n_pad, n_used, eps);
    } else if (share_on && rows >= 2) {
        const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 1) >> 1));
        imma_gr_fused_norm_down_20x4x256_r2_kernel<true, true><<<pgrid, 256, 0, s>>>(wd_u4, r_io, block_out, prev_inj, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
        imma_gr_fused_norm_down_20x4x256_r2_kernel<false, true><<<pgrid, 256, 0, s>>>(wd_u4, r_io, block_out, prev_inj, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
        imma_gr_fused_norm_down_20x4x256_r2_kernel<true, false><<<pgrid, 256, 0, s>>>(wd_u4, r_io, nullptr, nullptr, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
        imma_gr_fused_norm_down_20x4x256_r2_kernel<false, false><<<pgrid, 256, 0, s>>>(wd_u4, r_io, nullptr, nullptr, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
    } else {
        const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned(rows));
        imma_gr_fused_norm_down_20x4x256_kernel<true, true><<<pgrid, 256, 0, s>>>(wd_u4, r_io, block_out, prev_inj, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, eps);
        imma_gr_fused_norm_down_20x4x256_kernel<false, true><<<pgrid, 256, 0, s>>>(wd_u4, r_io, block_out, prev_inj, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, eps);
        imma_gr_fused_norm_down_20x4x256_kernel<true, false><<<pgrid, 256, 0, s>>>(wd_u4, r_io, nullptr, nullptr, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, eps);
        imma_gr_fused_norm_down_20x4x256_kernel<false, false><<<pgrid, 256, 0, s>>>(wd_u4, r_io, nullptr, nullptr, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, eps);
    }
    if (share_on && rows >= 3) {
        const dim3 ugrid(64u, unsigned((rows + 3) / 4));
        imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, true, true><<<ugrid, 256, 0, s>>>(partials, wd_sc, dos, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, uos, hc_lr, rows);
        imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, true, false><<<ugrid, 256, 0, s>>>(partials, wd_sc, dos, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, uos, hc_lr, rows);
        imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, false, true><<<ugrid, 256, 0, s>>>(partials, wd_sc, dos, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, uos, hc_lr, rows);
        imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, false, false><<<ugrid, 256, 0, s>>>(partials, wd_sc, dos, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, uos, hc_lr, rows);
    } else if (share_on && rows == 2) {
        const dim3 ugrid(64u, 1u);
        imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, true, true><<<ugrid, 256, 0, s>>>(partials, wd_sc, dos, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, uos, hc_lr, rows);
        imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, true, false><<<ugrid, 256, 0, s>>>(partials, wd_sc, dos, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, uos, hc_lr, rows);
        imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, false, true><<<ugrid, 256, 0, s>>>(partials, wd_sc, dos, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, uos, hc_lr, rows);
        imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, false, false><<<ugrid, 256, 0, s>>>(partials, wd_sc, dos, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, uos, hc_lr, rows);
    } else {
        const dim3 ugrid(64u, unsigned(rows));
        imma_gr_finish_up_gate_mean_32x256_kernel<true, true><<<ugrid, 256, 0, s>>>(partials, wd_sc, dos, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, uos, hc_lr);
        imma_gr_finish_up_gate_mean_32x256_kernel<true, false><<<ugrid, 256, 0, s>>>(partials, wd_sc, dos, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, uos, hc_lr);
        imma_gr_finish_up_gate_mean_32x256_kernel<false, true><<<ugrid, 256, 0, s>>>(partials, wd_sc, dos, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, upd_ao, upd_inj, uos, hc_lr);
        imma_gr_finish_up_gate_mean_32x256_kernel<false, false><<<ugrid, 256, 0, s>>>(partials, wd_sc, dos, n_pad, gr_lo, out_inj, fused_inj, wu_u4, wu_sc, wu_su, gr_xn, out_mixed, r_io, nullptr, nullptr, uos, hc_lr);
    }
    return true;
}
#endif
'''

_GOLDEN_STYLE_B = (
    _GOLDEN_STYLE_A
    .replace("unsigned((n_act + 31) / 32)", "unsigned((n_act + 31) >> 5)")
    .replace("unsigned((n_act + 15) / 16)", "unsigned((n_act + 15) >> 4)")
    .replace("unsigned((rows + 1) >> 1)", "unsigned((rows + 1) / 2)")
    .replace("unsigned((rows + 3) / 4)", "unsigned((rows + 3) >> 2)")
    .replace("return !(v && v[0] == '0');", "return !v || v[0] != '0';")
    .replace(
        "        for (int r = 0; r < R; ++r) {\n"
        "            if (r < m_rows) out_mixed[size_t(row_base + r) * 2048u + size_t(d)] = 0.0f;\n"
        "        }",
        "        out_mixed[size_t(row_base + 0) * 2048u + size_t(d)] = 0.0f;\n"
        "        if (1 < m_rows) out_mixed[size_t(row_base + 1) * 2048u + size_t(d)] = 0.0f;\n"
        "        if constexpr (R >= 4) if (2 < m_rows) out_mixed[size_t(row_base + 2) * 2048u + size_t(d)] = 0.0f;\n"
        "        if constexpr (R >= 4) if (3 < m_rows) out_mixed[size_t(row_base + 3) * 2048u + size_t(d)] = 0.0f;",
    )
    .replace(
        "    // Row 0\n"
        "    if (sub_g == 0) { gr_xn[0] = x0.x; }\n"
        "    if (w_smooth) { q0 = imma_apply_smooth_f4(q0, smooth_s, tid); }\n"
        "    const float amax0 = imma_block_max_256_shfl(am0, s_wmax);\n"
        "    sm.sx[tid] = pack4_u8_from_f4(q0, qinv0, lsum0);\n"
        "    uint32_t q0_hi = pack4_u8_from_f4(q1, qinv0, lsum0);\n"
        "    const uint32_t xsu0 = imma_block_sum_u_256_shfl(lsum0, s_wsum);\n"
        "    __syncthreads(); // Row0 -> Row1 convergent barrier OUTSIDE if (m_rows >= 2)\n"
        "    uint32_t q1_hi = 0x80808080u;\n"
        "    if (m_rows >= 2) {\n"
        "        if (sub_g == 0) { gr_xn[1] = x0.x; }\n"
        "        if (w_smooth) { q0 = imma_apply_smooth_f4(q0, smooth_s, tid); }\n"
        "        const float amax1 = imma_block_max_256_shfl(am1, s_wmax);\n"
        "        sm.sx[256 + tid] = pack4_u8_from_f4(q0, qinv1, lsum1);\n"
        "        q1_hi = pack4_u8_from_f4(q1, qinv1, lsum1);\n"
        "        xsu1 = imma_block_sum_u_256_shfl(lsum1, s_wsum);\n"
        "    }",
        "    auto quant_row = [&](int r_idx, uint32_t* sx_dst, float& oxsc, uint32_t& oxsu, uint32_t& oqhi) {\n"
        "        if (sub_g == 0) { gr_xn[r_idx] = x0.x; }\n"
        "        if (w_smooth) { q0 = imma_apply_smooth_f4(q0, smooth_s, tid); }\n"
        "        const float amax = imma_block_max_256_shfl(am0, s_wmax);\n"
        "        sx_dst[tid] = pack4_u8_from_f4(q0, qinv0, lsum0);\n"
        "        oqhi = pack4_u8_from_f4(q1, qinv0, lsum0);\n"
        "        oxsu = imma_block_sum_u_256_shfl(lsum0, s_wsum);\n"
        "    };\n"
        "    uint32_t q0_hi = 0x80808080u, q1_hi = 0x80808080u;\n"
        "    quant_row(row0, sm.sx, xsc0, xsu0, q0_hi);\n"
        "    __syncthreads();\n"
        "    if (m_rows >= 2) { quant_row(row0 + 1, sm.sx + 256, xsc1, xsu1, q1_hi); }\n"
        "    __syncthreads();",
    )
    .replace("uint32_t sx[512];", "constexpr int kSxW = 512; uint32_t sx[kSxW];", 1)
)


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    if old not in src:
        raise AssertionError(f"Mutant {label} anchor not found: {old!r}")
    return src.replace(old, new, 1)


def _replace_nth(src: str, old: str, new: str, nth: int, label: str) -> str:
    idx = -1
    start = 0
    for _ in range(nth):
        idx = src.find(old, start)
        if idx < 0:
            raise AssertionError(f"Mutant {label} anchor #{nth} not found: {old!r}")
        start = idx + len(old)
    return src[:idx] + new + src[idx + len(old) :]


# 20 single-fault mutants mapped to expected rule prefix
META_MUTANTS: tuple[tuple[str, str, object], ...] = (
    ("M01_down_stride_uses_n_act", "R1_STRIDE",
     lambda s: _replace_once(s, "w_down.n_in, n_pad, rows, eps", "w_down.n_in, n_act, rows, eps", "M01")),
    ("M02_20x4x256_grid_still_n_pad", "R1_SKIP_ZERO",
     lambda s: _replace_once(s, "unsigned((n_act + 15) / 16)", "unsigned(n_pad / 16)", "M02")),
    ("M03_10x4x512_grid_still_n_pad", "R1_SKIP_ZERO",
     lambda s: _replace_once(s, "unsigned((n_act + 31) / 32)", "unsigned(n_pad / 32)", "M03")),
    ("M04_10x4x512_u4_missing_2deep", "R1_10X4_2DEEP",
     lambda s: _replace_once(s, "const uint4 wv_nxt = (kt + 4 < k128_seg) ? wp[size_t(kt_beg + kt + 4) * 256u] : make_uint4(0u, 0u, 0u, 0u);", "const uint4 wv = wp[0];", "M04")),
    ("M05_10x4x512_u8_missing_tail_guard", "R1_10X4_2DEEP",
     lambda s: _replace_once(s, "(kt + 4 < k64_seg) ? wp[size_t(kt_beg + kt + 4) * 256u] : make_uint4(0u, 0u, 0u, 0u)", "wp[size_t(kt_beg + kt + 4) * 256u]", "M05")),
    ("M06_10x4x512_missing_sx_red_sync", "R1_10X4_SYNC",
     lambda s: _replace_once(s, "__syncthreads();\n    if (k4 == 0) { sm.red.sr_a[0] = acc;", "if (k4 == 0) { sm.red.sr_a[0] = acc;", "M06")),
    ("M07_up_rN_smem_over_budget", "R2_SMEM",
     lambda s: _replace_once(s, "__shared__ uint32_t s_lo[R * 64];", "__shared__ uint32_t s_lo[R * 64]; __shared__ float bloat[512];", "M07")),
    ("M08_up_rN_local_array_lmem", "R2_LMEM",
     lambda s: _replace_once(s, "static_assert(R == 2 || R == 4);", "static_assert(R == 2 || R == 4); unsigned int acc_arr[4];", "M08")),
    ("M09_up_rN_global_atomic", "R2_ATOMIC",
     lambda s: _replace_once(s, "static_assert(R == 2 || R == 4);", "static_assert(R == 2 || R == 4); atomicAdd(r_io, 1.0f);", "M09")),
    ("M10_up_rN_sync_inside_m_rows_guard", "R2_PHASE1_SYNC",
     lambda s: _replace_once(s, "            if (tid < (hc_lr >> 2)) s_lo[r * 64 + tid] = 0u;\n        }\n        __syncthreads();", "            if (tid < (hc_lr >> 2)) s_lo[r * 64 + tid] = 0u;\n            __syncthreads();\n        }", "M10")),
    ("M11_up_rN_missing_2deep_tail_guard", "R2_2DEEP",
     lambda s: _replace_once(s, "if (kt + 1 < k128) wA = wpA[size_t(kt + 1) * 256u];", "wA = wpA[size_t(kt) * 256u];", "M11")),
    ("M12_up_rN_missing_m_rows_oob_guard", "R2_OOB",
     lambda s: _replace_once(s, "if (r < m_rows) out_mixed[size_t(row_base + r) * 2048u + size_t(d)] = 0.0f;", "out_mixed[size_t(row_base + r) * 2048u + size_t(d)] = 0.0f;", "M12")),
    ("M13_down_r2_smem_over_2240", "R3_SMEM",
     lambda s: _replace_once(s, "__shared__ union {\n        uint32_t sx[512];\n        struct { unsigned int sr_a0[64]; unsigned int sr_a1[64]; unsigned int sr_w[64]; } red;\n    } sm;", "__shared__ uint32_t sx[512]; __shared__ unsigned int sr_a0[64]; __shared__ unsigned int sr_a1[64]; __shared__ unsigned int sr_w[64];", "M13")),
    ("M14_down_r2_local_array_lmem", "R3_LMEM",
     lambda s: _replace_once(s, "const int row0 = int(blockIdx.z) * 2;", "const int row0 = int(blockIdx.z) * 2; uint32_t acc[2];", "M14")),
    ("M15_down_r2_smooth_before_gr_xn", "R3_SMOOTH_ORDER",
     lambda s: _replace_once(s, "if (sub_g == 0) { gr_xn[0] = x0.x; }\n    if (w_smooth) { q0 = imma_apply_smooth_f4(q0, smooth_s, tid); }", "if (w_smooth) { q0 = imma_apply_smooth_f4(q0, smooth_s, tid); }\n    if (sub_g == 0) { gr_xn[0] = x0.x; }", "M15")),
    ("M16_down_r2_missing_row0_row1_sync", "R3_ROW_SYNC",
     lambda s: _replace_once(s, "__syncthreads(); // Row0 -> Row1 convergent barrier OUTSIDE if (m_rows >= 2)", "// dropped row0->row1 sync", "M16")),
    ("M17_down_r2_missing_pass_switch_sync", "R3_2PASS_SYNC",
     lambda s: _replace_once(s, "__syncthreads();\n        sm.sx[tid] = q0_hi;", "sm.sx[tid] = q0_hi;", "M17")),
    ("M18_down_r2_missing_sx_red_war_sync", "R3_RED_WAR",
     lambda s: _replace_once(s, "__syncthreads();\n    if (k4 == 0) { sm.red.sr_a0[0] = acc0;", "if (k4 == 0) { sm.red.sr_a0[0] = acc0;", "M18")),
    ("M19_dispatch_default_off", "R4_ENV_DEFAULT",
     lambda s: _replace_once(s, "return !(v && v[0] == '0');", "return v && v[0] == '1';", "M19")),
    ("M20_dispatch_missing_r4_fallback", "R4_DISPATCH",
     lambda s: _replace_once(s, "imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, true, true>", "imma_gr_finish_up_gate_mean_32x256_kernel<true, true>", "M20")),
    ("M21_down_r2_sync_inside_k_sub_div", "R3_ROW_SYNC",
     lambda s: _replace_once(s, "__syncthreads();\n        sm.sx[tid] = q0_hi;\n        if (m_rows >= 2) sm.sx[256 + tid] = q1_hi;\n        __syncthreads();", "if (k_sub < k_half) { __syncthreads(); sm.sx[tid] = q0_hi; if (m_rows >= 2) sm.sx[256 + tid] = q1_hi; __syncthreads(); }", "M21")),
)


# =============================================================================
# 6. UnitTest / Pytest Suite
# =============================================================================

class TestWaveM6AGrWeightSharing(unittest.TestCase):
    def test_section1_cct_0ulp_oracle_and_canaries(self) -> None:
        """20-row Algorithm-G CCT table: exact dispatch + 0-ULP IEEE-754 parity + 0-OOB canaries."""
        for idx, row in enumerate(CCT_TABLE):
            with self.subTest(case=row.cid):
                # 1. Dispatch coordinate oracle
                dk, dgx, dgz, uk, ugy = dispatch_oracle(
                    row.rows, row.hc_lr, row.fused_inj, row.do_moe, row.env_share
                )
                n_act = row.hc_lr + 4 if row.fused_inj else row.hc_lr
                if row.do_moe:
                    self.assertEqual(dk, "10x4x512")
                    self.assertEqual(dgx, (n_act + 31) // 32)
                    self.assertEqual(dgz, row.rows)
                elif row.env_share != "0" and row.rows >= 2:
                    self.assertEqual(dk, "20x4x256_r2")
                    self.assertEqual(dgx, (n_act + 15) // 16)
                    self.assertEqual(dgz, (row.rows + 1) >> 1)
                else:
                    self.assertEqual(dk, "20x4x256_r1")
                    self.assertEqual(dgx, (n_act + 15) // 16)
                    self.assertEqual(dgz, row.rows)

                if row.env_share != "0" and row.rows >= 3:
                    self.assertEqual(uk, "32x256_r4")
                    self.assertEqual(ugy, (row.rows + 3) // 4)
                elif row.env_share != "0" and row.rows == 2:
                    self.assertEqual(uk, "32x256_r2")
                    self.assertEqual(ugy, 1)
                else:
                    self.assertEqual(uk, "32x256_r1")
                    self.assertEqual(ugy, row.rows)

                # 2. Full K=2048 0-ULP numerical bit-parity (new r2/r4+skip0 vs original r1)
                case = SyntheticGrCase(
                    seed=1000 + idx * 37,
                    rows=row.rows,
                    hc_lr=row.hc_lr,
                    n_pad=row.n_pad,
                    fused_inj=row.fused_inj,
                    is_u4_down=row.is_u4_down,
                    is_u4_up=row.is_u4_up,
                    write_prev=row.write_prev,
                    do_moe=row.do_moe,
                    smooth_mode=row.smooth_mode,
                    pattern=row.pattern,
                )
                # Representative sub_g set covering sub_g=0 (gr_xn), mid, last active (fused_inj!), and skipped zero CTA!
                last_act_sg = (n_act + 15) // 16 - 1
                sub_gs = sorted({0, last_act_sg} | ({last_act_sg + 1} if (last_act_sg + 1) * 16 < row.n_pad else set()))
                b32_sel = [0, 63]

                if row.do_moe:
                    gx_m, pt_m, cb_m = sim_down_10x4x512(case, sub_gs)
                    # Verify skipped zero CTA never overwrote canary in [n_act_blk..n_pad)
                    if (last_act_sg + 1) * 16 < row.n_pad and ((last_act_sg + 1) >> 1) >= (n_act + 31) // 32:
                        for r in range(row.rows):
                            for ks in range(4):
                                self.assertEqual(f32_bits(pt_m[r][ks][(last_act_sg + 1) * 16]), _CANARY_F32_BITS)
                    # Fill active partials for up comparison (using deterministic non-zero values for untouched mid blocks)
                    for r in range(row.rows):
                        for ks in range(4):
                            for mr in range(n_act):
                                if f32_bits(pt_m[r][ks][mr]) == _CANARY_F32_BITS:
                                    pt_m[r][ks][mr] = f32(((r + 1) * 0.13 + (ks + 1) * 0.07) * ((mr % 7) - 3))
                    up_ref = sim_up_32x256_rN(case, 1, pt_m, gx_m, cb_m, case.prev_inj, b32_sel)
                    up_R = 4 if (row.env_share != "0" and row.rows >= 3) else (2 if (row.env_share != "0" and row.rows == 2) else 1)
                    up_new = sim_up_32x256_rN(case, up_R, pt_m, gx_m, cb_m, case.prev_inj, b32_sel)
                else:
                    gx_ref, pt_ref = sim_down_20x4x256_r1(case, sub_gs)
                    gx_new, pt_new = sim_down_20x4x256_r2(case, sub_gs) if (row.env_share != "0" and row.rows >= 2) else (gx_ref, pt_ref)

                    # Bit-exact gr_xn and active partials comparison
                    for r in range(row.rows):
                        for ks in range(4):
                            self.assertEqual(
                                [f32_bits(v) for v in gx_new[r][ks]],
                                [f32_bits(v) for v in gx_ref[r][ks]],
                                f"{row.cid}: gr_xn bit mismatch at row={r}, ks={ks}",
                            )
                            for sg in sub_gs:
                                if sg <= last_act_sg:
                                    for c16 in range(16):
                                        mr = sg * 16 + c16
                                        self.assertEqual(
                                            f32_bits(pt_new[r][ks][mr]),
                                            f32_bits(pt_ref[r][ks][mr]),
                                            f"{row.cid}: partials bit mismatch at row={r}, ks={ks}, mr={mr}",
                                        )
                                elif row.env_share != "0" and row.rows >= 2:
                                    # Skipped zero CTA must remain untouched canary!
                                    self.assertEqual(
                                        f32_bits(pt_new[r][ks][sg * 16]),
                                        _CANARY_F32_BITS,
                                        f"{row.cid}: skipped zero CTA unexpectedly wrote partials[{sg * 16}]",
                                    )
                    # Guard row canary in gr_xn and partials must remain 100% intact
                    for ks in range(4):
                        self.assertEqual(f32_bits(gx_new[row.rows][ks][0]), _CANARY_F32_BITS)
                        self.assertEqual(f32_bits(pt_new[row.rows][ks][0]), _CANARY_F32_BITS)

                    # Populate remaining active mr slots identically for both ref and new, then verify up_32x256_rN
                    for r in range(row.rows):
                        for ks in range(4):
                            for mr in range(n_act):
                                if f32_bits(pt_new[r][ks][mr]) == _CANARY_F32_BITS:
                                    val = f32(((r + 1) * 0.11 + (ks + 1) * 0.05) * ((mr % 11) - 5))
                                    pt_ref[r][ks][mr] = val
                                    pt_new[r][ks][mr] = val

                    upd_ao = case.block_out if row.write_prev else None
                    upd_inj = case.prev_inj if row.write_prev else None
                    up_ref = sim_up_32x256_rN(case, 1, pt_ref, gx_ref, upd_ao, upd_inj, b32_sel)
                    up_R = 4 if (row.env_share != "0" and row.rows >= 3) else (2 if (row.env_share != "0" and row.rows == 2) else 1)
                    up_new = sim_up_32x256_rN(case, up_R, pt_new, gx_new, upd_ao, upd_inj, b32_sel)

                # 0-ULP bit-exact parity across out_mixed, gr_lo, out_inj, r_io + canary row integrity
                for r in range(row.rows):
                    for b32 in b32_sel:
                        for col in range(32):
                            d = b32 * 32 + col
                            self.assertEqual(
                                f32_bits(up_new["out_mixed"][r][d]),
                                f32_bits(up_ref["out_mixed"][r][d]),
                                f"{row.cid}: out_mixed 0-ULP mismatch at row={r}, d={d}",
                            )
                            for c in range(4):
                                self.assertEqual(
                                    f32_bits(up_new["r_io"][r][c][d]),
                                    f32_bits(up_ref["r_io"][r][c][d]),
                                    f"{row.cid}: r_io 0-ULP mismatch at row={r}, c={c}, d={d}",
                                )
                    self.assertEqual(
                        [f32_bits(v) for v in up_new["gr_lo"][r]],
                        [f32_bits(v) for v in up_ref["gr_lo"][r]],
                    )
                    if row.fused_inj:
                        self.assertEqual(
                            [f32_bits(v) for v in up_new["out_inj"][r]],
                            [f32_bits(v) for v in up_ref["out_inj"][r]],
                        )
                # Guard row canary in ALL up outputs must remain 100% untouched!
                self.assertEqual(f32_bits(up_new["out_mixed"][row.rows][0]), _CANARY_F32_BITS)
                self.assertEqual(f32_bits(up_new["gr_lo"][row.rows][0]), _CANARY_F32_BITS)
                self.assertEqual(f32_bits(up_new["out_inj"][row.rows][0]), _CANARY_F32_BITS)
                self.assertEqual(f32_bits(up_new["r_io"][row.rows][0][0]), _CANARY_F32_BITS)

    def test_section2_ten_adversarial_behavioral_counterexamples(self) -> None:
        """10 constructive counterexamples proving each DevOps shortcut breaks 0-ULP, safety, or deadlocks."""
        # CE01: barrier nested inside `if (m_rows >= 2)` deadlocks / skips Pass swap on odd tail (rows=3)
        c_odd = SyntheticGrCase(201, 3, 256, 320, True, False, False, False, False, "none", "normal_skew")
        with self.assertRaises(BarrierDeadlockError):
            sim_down_20x4x256_r2(c_odd, [0], fault="sync_inside_m_rows_deadlock")

        # CE02: missing Row 0 -> Row 1 convergent barrier clobbers Row 0 s_wmax/s_wsum
        c_r2 = SyntheticGrCase(202, 2, 256, 320, True, False, False, False, False, "none", "normal_skew")
        _, pt_ok = sim_down_20x4x256_r2(c_r2, [0])
        _, pt_bad = sim_down_20x4x256_r2(c_r2, [0], fault="missing_row0_row1_sync")
        self.assertNotEqual([f32_bits(v) for v in pt_bad[0][0][:16]], [f32_bits(v) for v in pt_ok[0][0][:16]])

        # CE03: missing K-loop -> sm.red WAR barrier corrupts Pass 1 slow warp reads of sm.sx
        _, pt_war = sim_down_20x4x256_r2(c_r2, [0], fault="missing_sx_red_war")
        self.assertNotEqual([f32_bits(v) for v in pt_war[0][0][:16]], [f32_bits(v) for v in pt_ok[0][0][:16]])

        # CE04: partials stride wrongly set to n_act (260) instead of n_pad (320) corrupts stream ks=1..3
        _, pt_str = sim_down_20x4x256_r2(c_r2, [0], fault="stride_n_act")
        self.assertNotEqual([f32_bits(v) for v in pt_str[0][1][:16]], [f32_bits(v) for v in pt_ok[0][1][:16]])

        # CE05: w_smooth applied before gr_xn write (CF-03 algebraic corruption)
        c_sm = SyntheticGrCase(205, 2, 256, 320, True, True, True, False, False, "non_unit", "normal_skew")
        gx_ok, _ = sim_down_20x4x256_r2(c_sm, [0])
        gx_bad, _ = sim_down_20x4x256_r2(c_sm, [0], fault="smooth_before_gr_xn")
        self.assertNotEqual([f32_bits(v) for v in gx_bad[0][0][:32]], [f32_bits(v) for v in gx_ok[0][0][:32]])

        # CE06: odd tail (rows=3) OOB write clobbers canary row 3 in partials and out_mixed/r_io
        gx_odd, pt_odd_bad = sim_down_20x4x256_r2(c_odd, [0], fault="oob_tail_write")
        self.assertNotEqual(f32_bits(pt_odd_bad[3][0][0]), _CANARY_F32_BITS)
        # Fill valid active partials + finite garbage in guard row 3 (avoiding NaN-payload pass-through masking OOB!)
        for r in range(4):
            for ks in range(4):
                for mr in range(260):
                    pt_odd_bad[r][ks][mr] = f32(0.05 * ((r + mr) % 5 + 1))
        for ks in range(4):
            gx_odd[3][ks] = [_INPUT_GUARD_F32] * 2048
        up_oob = sim_up_32x256_rN(c_odd, 4, pt_odd_bad, gx_odd, c_odd.block_out, c_odd.prev_inj, [0], fault="oob_tail_write")
        self.assertNotEqual(f32_bits(up_oob["out_mixed"][3][0]), _CANARY_F32_BITS)
        self.assertNotEqual(f32_bits(up_oob["gr_lo"][3][0]), _CANARY_F32_BITS)

        # CE07: missing Pass-1 q0_hi/q1_hi swap causes catastrophic error under half_contrast input
        c_hc = SyntheticGrCase(207, 2, 256, 320, True, True, False, False, False, "none", "half_contrast")
        _, pt_hc_ok = sim_down_20x4x256_r2(c_hc, [0])
        _, pt_hc_bad = sim_down_20x4x256_r2(c_hc, [0], fault="missing_pass1_swap")
        self.assertNotEqual([f32_bits(v) for v in pt_hc_bad[0][0][:16]], [f32_bits(v) for v in pt_hc_ok[0][0][:16]])

        # CE08: 10x4x512 2-deep prefetch missing tail guard `(kt + 4 < k*_seg)` triggers OOB weight read
        c_moe = SyntheticGrCase(208, 2, 256, 320, True, True, False, False, True, "none", "normal_skew")
        with self.assertRaises(OobWeightReadError):
            sim_down_10x4x512(c_moe, [0], fault="missing_2deep_tail_guard")

        # CE09: 32x256_rN missing Phase 1 cross-row convergent barrier corrupts r=0 s_lo via r=1 sm.prep WAR
        gx_c2, pt_c2 = sim_down_20x4x256_r2(c_r2, [0])
        for r in range(2):
            for ks in range(4):
                for mr in range(260):
                    pt_c2[r][ks][mr] = f32((1.5 if r == 0 else -2.3) * ((mr % 9) - 4) * 0.1)
        up_good = sim_up_32x256_rN(c_r2, 2, pt_c2, gx_c2, None, None, [0])
        up_war = sim_up_32x256_rN(c_r2, 2, pt_c2, gx_c2, None, None, [0], fault="missing_phase1_prep_sync")
        self.assertNotEqual(
            [f32_bits(v) for v in up_war["out_mixed"][0][:32]],
            [f32_bits(v) for v in up_good["out_mixed"][0][:32]],
        )

        # CE10: skip-zero grid wrongly drops fused_inj (+4 rows -> block 16) leaving partials[256..259] uncomputed!
        _, pt_miss_inj = sim_down_20x4x256_r2(c_r2, [0, 16], fault="skip_zero_miss_inj")
        self.assertEqual(f32_bits(pt_miss_inj[0][0][256]), _CANARY_F32_BITS)

    def test_section3_closed_loop_meta_qa(self) -> None:
        """Meta-QA: 2 distinct Golden styles (0 FP) + 20/20 single-fault mutants precisely killed."""
        for gname, gsrc in (("Golden_Style_A", _GOLDEN_STYLE_A), ("Golden_Style_B", _GOLDEN_STYLE_B)):
            errs = audit_all_m6a(gsrc)
            self.assertEqual(errs, [], f"Meta-QA False Positive on {gname}: {errs}")

        for mname, expected_prefix, mut_fn in META_MUTANTS:
            with self.subTest(mutant=mname):
                mutated = mut_fn(_GOLDEN_STYLE_A)
                self.assertNotEqual(mutated, _GOLDEN_STYLE_A, f"Mutant {mname} was a no-op")
                errs = audit_all_m6a(mutated)
                self.assertTrue(errs, f"Meta-QA False Negative: mutant {mname} escaped undetected!")
                self.assertTrue(
                    any(e.startswith(expected_prefix) for e in errs),
                    f"Meta-QA Wrong Rule on {mname}: expected prefix {expected_prefix!r}, got {errs}",
                )

    def test_section4_live_repo_contract_audit(self) -> None:
        """Audit live `features/grouped-moe/src/imma_repack.hip` against all R1..R4 contracts."""
        src = REPACK_PATH.read_text(encoding="utf-8")
        errs = audit_all_m6a(src)
        self.assertEqual(
            errs,
            [],
            "Live repo `features/grouped-moe/src/imma_repack.hip` failed "
            f"{len(errs)} Wave M6-A contract rule(s):\n  - " + "\n  - ".join(errs),
        )


def _run_cli() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestWaveM6AGrWeightSharing)
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    if res.wasSuccessful():
        clean = strip_comments_and_strings(REPACK_PATH.read_text(encoding="utf-8"))
        k10 = extract_function_def(clean, "imma_gr_fused_moe_combine_norm_down_10x4x512_kernel", True)
        kr2 = extract_function_def(clean, "imma_gr_fused_norm_down_20x4x256_r2_kernel", True)
        krn = extract_function_def(clean, "imma_gr_finish_up_gate_mean_32x256_rN_kernel", True)
        s10 = compute_static_smem_bytes(k10.body)[0] if k10 else -1
        sr2 = compute_static_smem_bytes(kr2.body)[0] if kr2 else -1
        su2 = compute_static_smem_bytes(krn.body, {"R": 2})[0] if krn else -1
        su4 = compute_static_smem_bytes(krn.body, {"R": 4})[0] if krn else -1
        print(
            f"\n[Wave M6-A PASS] CCT={len(CCT_TABLE)} rows (0-ULP + 0-OOB), 10/10 counterexamples, "
            f"Meta-QA=2 Goldens (0 FP) + {len(META_MUTANTS)}/{len(META_MUTANTS)} mutants killed; "
            f"Live SMEM: 10x4x512={s10}B, 20x4x256_r2={sr2}B, 32x256_rN<2>={su2}B, <4>={su4}B."
        )
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(_run_cli())
