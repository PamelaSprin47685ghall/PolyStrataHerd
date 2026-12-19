#!/usr/bin/env python3
"""Adversarial QA Suite (Algorithm G + Constrained Combinatorial Testing) for Wave X2:
GPU1 U3 lm_head (1,001 us) + zerosync_combine (534 us) + down_fw256_dedup (!SERIAL_TILE)
0-shfl / 0-ballot / native SFU / 0-extra-SMEM / Guarded-SMEM 0-ULP contract.

Audited target (read-only):
  - features/grouped-moe/src/imma_u4_experts.hip

Ordered Requirements (N = 5, precedence preserved):
  R1 (0-shfl / 0-ballot / 0-atomic / 0-signed-dp4a + Transitive Call-Graph + Fast-Math Header):
      Under MUSA device view (`__MUSA_BUILD__=1, __MUSACC__=1, __MUSA_ARCH__=210`), all 13 target
      functions AND every local helper reachable from them MUST contain ZERO `__shfl*`,
      ZERO `__ballot*`/`__all_sync`/`__any_sync`, ZERO `atomic*`/`__threadfence*`,
      ZERO signed `__dp4a(int, ...)`; file MUST explicitly `#include "herd_musa_fast_math.cuh"`.
  R2 (Native mp_21 SFU under `__MUSA_ARCH__=210` & Zero Host-Pass Leak):
      - `imma_u4_moe_decode_down_zerosync_combine_kernel` uses `herd::musa_math::{sigmoidf_fast|expf_fast}`,
        0 raw `expf`/`__expf` under `__MUSA_ARCH__`.
      - `u3_merge_online_argmax`, `r1_argmax{,_range}`, `rN_argmax{,_range}`, `argmax_final`
        use `herd::musa_math::expf_fast` (directly or via `u3_merge_online_argmax`), 0 raw `expf`/`__expf`.
      - Host pass (`__MUSA_BUILD__=1, __MUSACC__=1`, `__MUSA_ARCH__` UNDEFINED) leaks ZERO
        `herd::musa_math::` or `__musa_*`.
  R3 (Strict SMEM Cliff + Convergent WAR Barriers + Row-0 Isolation + !SERIAL_TILE Guard + NoAlias + 0 LMEM):
      - Static SMEM ceilings (all template instantiations):
          * `imma_u3_g256_dense_r1_argmax{,_range}_kernel` <= 2,112 B (`u` union == 2,048 B)
          * `imma_u3_g256_dense_rN_argmax{,_range}_kernel`: R=2 <= 2,208 B (`u` <= 2,080 B),
                                                            R=4 <= 2,304 B (`u` <= 2,112 B)
          * `imma_u3_argmax_final_kernel` <= 2,500 B
          * `imma_u4_moe_decode_down_zerosync_combine_kernel`: Rows=1 <= 1,700 B, Rows=2 <= 2,048 B
      - Convergent WAR `__syncthreads()`:
          * in `u4_down_warp_dot` after reading `s_dot` (before back-to-back reuse in `zerosync_combine`)
          * between `u.sx` reads and `u.ep` writes in all 4 `r1/rN` argmax kernels
          * between consecutive `emit_row` iterations (`need_end_sync`) in both `rN` argmax kernels
          * before `u3_load_prequant_r4_tile(..., step + 1, ...)` in both `rN` argmax kernels
      - Row-0 / deferred `sx` write protection:
          * `u3_quant_f32_r2_g0` reduces in `sx + 260` and writes `sx[ri*260+...]` strictly AFTER `sxs` reductions
          * `u3_quant_f32_r4_step0` defers `sx[...*132+...]` writes until after `for (int ri = 0; ri < rem; ++ri)`
      - `down_fw256_dedup`: `sh[tid]` 4-lane reuse guarded by `if constexpr (!SERIAL_TILE)` with full WAR syncs.
      - NoAlias (C99 §6.7.3.1): never pass two members of the same `__shared__ union` to `__restrict__` params.
      - ZERO thread-divergent `__syncthreads()` and ZERO non-`__shared__` local stack arrays (0 B LMEM).
  R4 (Standalone C++20 256T/512T Guarded-SMEM + Epoch-Race + 0-ULP Concurrent Oracle via `g++ -std=c++20`):
      Table-driven CCT across 5 kernel families + 12 deterministic fault-injection kills (incl. ScheduleBias WAR/RAW split):
        4A: `zerosync_combine` (Rows={1,2} x overlap/neg-id/dup-in-row) + `u4_down_warp_dot` WAR FI
        4B: `down_fw256_dedup` (`SERIAL_TILE={false,true}` x `has1={false,true}`) + `SERIAL_TILE` clobber FI
        4C: `u3_load_prequant_r2_g0`, `u3_quant_f32_r2_g0` (row-0 lock + FI), `u3_load_prequant_r4_step0`+swap,
            `u3_quant_f32_r4_step0`+swap (early-write FI), `u3_load_prequant_r4_tile` 4-step `sxs` (WAR FI)
        4D: 64-way argmax + online softmax + multi-row `emit_row` (R={1,2,4}) across ties/NaN/-INF/-0/+0/tail/
            exact `-20.0f` cutoff + 3 FIs (union WAR, emit_row WAR, bad tiebreak)
        4E: 512T 128-slot `imma_u3_argmax_final_kernel` across `num_blocks in {0,1,63,128,255,512,513,3880}`
            x 4 distributions + slice-2 drop FI
  R5 (Meta-QA Self-Audit):
      - 2 heterogeneous clean fixtures (Style A / Style B) -> 0 false positives.
      - 24 single-fault Scalpel Mutants -> 100% killed by exact expected rule ID.

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x2_lmhead_zerosync_0shfl_test.py -v
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
U4_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"

TARGET_13_FNS: Tuple[str, ...] = (
    "u4_down_warp_dot",
    "imma_u4_moe_decode_down_zerosync_combine_kernel",
    "u3_merge_online_argmax",
    "imma_u3_g256_dense_r1_argmax_kernel",
    "imma_u3_g256_dense_r1_argmax_range_kernel",
    "imma_u3_g256_dense_rN_argmax_kernel",
    "imma_u3_g256_dense_rN_argmax_range_kernel",
    "imma_u3_argmax_final_kernel",
    "u3_load_prequant_r2_g0",
    "u3_quant_f32_r2_g0",
    "u3_load_prequant_r4_step0",
    "u3_quant_f32_r4_step0",
    "u3_load_prequant_r4_tile",
)

SFU_LMHEAD_FNS: Tuple[str, ...] = (
    "u3_merge_online_argmax",
    "imma_u3_g256_dense_r1_argmax_kernel",
    "imma_u3_g256_dense_r1_argmax_range_kernel",
    "imma_u3_g256_dense_rN_argmax_kernel",
    "imma_u3_g256_dense_rN_argmax_range_kernel",
    "imma_u3_argmax_final_kernel",
)

# Functions allowed to be ignored as C++/CUDA/HIP keywords or builtins during call-graph scan
_NON_LOCAL_CALLEES: Set[str] = {
    "if", "for", "while", "switch", "return", "sizeof", "static_assert", "alignas", "decltype",
    "reinterpret_cast", "static_cast", "const_cast", "min", "max", "fabsf", "fmaxf", "fminf",
    "fmaf", "isnan", "isfinite", "expf", "__expf", "__dp4a", "__syncthreads", "__half2float",
    "__ushort_as_half", "__float2int_rn", "__float_as_uint", "make_float4", "int", "float",
    "uint32_t", "int32_t", "uint16_t", "uint8_t", "size_t", "unsigned", "void", "bool",
    "expf_fast", "sigmoidf_fast", "rsqrtf_fast", "rcpf_fast", "sqrtf_fast", "logf_fast",
    "exp2f_fast", "softplusf_fast", "pow_pos_int_fast",
}


@dataclass(frozen=True)
class Violation:
    rule: str
    msg: str


@dataclass(frozen=True)
class CctMutantRow:
    case_id: str
    req_subset: Tuple[str, ...]
    axis_coord: str
    mutator: Callable[[str], str]
    expected_rule: str


# =============================================================================
# Section 1: C++ Comment Stripper, Preprocessor Branch Slicer & AST Helpers
# =============================================================================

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


def _eval_pp_expr(expr: str, defs: Dict[str, int], keep_unknown: bool) -> Optional[bool]:
    e = expr.strip()

    def repl_defined(m: re.Match) -> str:
        name = m.group(1) or m.group(2)
        return "1" if defs.get(name, 0) != 0 else "0"

    e = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)", repl_defined, e)

    def repl_ident(m: re.Match) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(defs.get(tok, 0))

    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    e = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return True if keep_unknown else None


def preprocess_view(src: str, defs: Dict[str, int], keep_unknown: bool = True) -> str:
    clean = strip_comments(src)
    lines = clean.splitlines(keepends=True)
    out: List[str] = []
    stack: List[List[bool]] = []  # [parent_active, branch_taken, cur_active]
    for ln in lines:
        s = ln.lstrip()
        if s.startswith("#"):
            m_if = re.match(r"^#\s*(if|ifdef|ifndef)\s+(.*)$", s)
            m_elif = re.match(r"^#\s*elif\s+(.*)$", s)
            m_else = re.match(r"^#\s*else\b", s)
            m_endif = re.match(r"^#\s*endif\b", s)
            if m_if:
                kind, rest = m_if.group(1), m_if.group(2).strip()
                parent = stack[-1][2] if stack else True
                if kind == "ifdef":
                    cond = defs.get(rest.split()[0], 0) != 0
                elif kind == "ifndef":
                    cond = defs.get(rest.split()[0], 0) == 0
                else:
                    ev = _eval_pp_expr(rest, defs, keep_unknown)
                    cond = True if ev is None else ev
                stack.append([parent, cond, parent and cond])
                out.append("\n")
                continue
            if m_elif and stack:
                parent, taken, _ = stack[-1]
                ev = _eval_pp_expr(m_elif.group(1), defs, keep_unknown)
                cond = (not taken) and (True if ev is None else ev)
                stack[-1][1] = taken or cond
                stack[-1][2] = parent and cond
                out.append("\n")
                continue
            if m_else and stack:
                parent, taken, _ = stack[-1]
                stack[-1][2] = parent and (not taken)
                stack[-1][1] = True
                out.append("\n")
                continue
            if m_endif and stack:
                stack.pop()
                out.append("\n")
                continue
        out.append(ln if (not stack or stack[-1][2]) else "\n")
    return "".join(out)


def find_matching(text: str, open_pos: int, open_ch: str, close_ch: str) -> int:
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


def extract_function_sig_and_body(src: str, fn_name: str) -> Optional[Tuple[str, str]]:
    """Return `(params_str, body_with_braces)` for function definition `fn_name`."""
    pat = re.compile(rf"(?<![\w:]){re.escape(fn_name)}\s*\(")
    for m in pat.finditer(src):
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix = src[line_start : m.start()].strip()
        if re.search(r"\b(?:return|if|while|for|else|switch)\s*$", prefix):
            continue
        if prefix and prefix[-1] in (".", ">", "=", "(", ",", "+", "-", "*", "?", ":", "!", "["):
            continue
        p_end = find_matching(src, m.end() - 1, "(", ")")
        if p_end < 0:
            continue
        j = p_end + 1
        tail = src[j : min(len(src), j + 80)]
        m_br = re.match(r"\s*(?:noexcept\s*|const\s*)?\{", tail)
        if not m_br:
            continue
        b_start = j + m_br.end() - 1
        b_end = find_matching(src, b_start, "{", "}")
        if b_end > b_start:
            return src[m.end() : p_end], src[b_start : b_end + 1]
    return None


def extract_function_body(src: str, fn_name: str) -> Optional[str]:
    res = extract_function_sig_and_body(src, fn_name)
    return res[1] if res is not None else None


def collect_local_device_functions(src: str) -> Dict[str, Tuple[str, str]]:
    """Index all `__device__` / `__global__` function definitions in `src` (handles `__launch_bounds__`)."""
    defs: Dict[str, Tuple[str, str]] = {}
    n = len(src)
    for m in re.finditer(r"\b(?:__device__|__global__)\b", src):
        # Scan forward past return type / __forceinline__ / __launch_bounds__(...) to the function name + param list
        i = m.end()
        found = False
        while i < n:
            if src[i] in "{;":
                break
            m_tok = re.match(r"\s*([A-Za-z_]\w*)\s*\(", src[i:])
            if m_tok:
                tok = m_tok.group(1)
                p_open = i + m_tok.end() - 1
                p_close = find_matching(src, p_open, "(", ")")
                if p_close < 0:
                    break
                if tok in ("__launch_bounds__", "__attribute__", "alignas", "decltype"):
                    i = p_close + 1
                    continue
                tail = src[p_close + 1 : min(n, p_close + 80)]
                m_br = re.match(r"\s*(?:noexcept\s*|const\s*)?\{", tail)
                if m_br:
                    b_open = p_close + 1 + m_br.end() - 1
                    b_close = find_matching(src, b_open, "{", "}")
                    if b_close > b_open and tok not in defs:
                        defs[tok] = (src[p_open + 1 : p_close], src[b_open : b_close + 1])
                    found = True
                    break
                i = p_close + 1
                continue
            i += 1
        _ = found
    return defs


def transitive_callees(root_fn: str, local_defs: Dict[str, Tuple[str, str]]) -> List[str]:
    """Return all local functions transitively invoked by `root_fn` (excluding `root_fn`)."""
    visited: Set[str] = {root_fn}
    order: List[str] = []
    queue: List[str] = [root_fn]
    call_re = re.compile(r"(?<![\w.>])([A-Za-z_]\w*)\s*(?:<[^;{}()]{1,60}>)?\s*\(")
    while queue:
        cur = queue.pop(0)
        if cur not in local_defs:
            continue
        body = local_defs[cur][1]
        for m in call_re.finditer(body):
            callee = m.group(1)
            if callee in _NON_LOCAL_CALLEES or callee in visited:
                continue
            if callee in local_defs:
                visited.add(callee)
                order.append(callee)
                queue.append(callee)
    return order


# =============================================================================
# Section 2: Recursive Static SMEM Estimator (structs, unions, template eval)
# =============================================================================

_TYPE_SIZES: Dict[str, int] = {
    "bool": 1, "char": 1, "int8_t": 1, "uint8_t": 1,
    "int16_t": 2, "uint16_t": 2, "short": 2, "__half": 2,
    "int": 4, "unsigned": 4, "int32_t": 4, "uint32_t": 4, "float": 4,
    "int64_t": 8, "uint64_t": 8, "double": 8, "size_t": 8, "float2": 8, "uint2": 8,
    "float4": 16, "uint4": 16, "int4": 16,
}


def _eval_int_expr(expr: str, env: Dict[str, int]) -> int:
    e = expr.strip()
    e = re.sub(r"(\d+)[uUlL]+\b", r"\1", e)
    e = e.replace("&&", " and ").replace("||", " or ")
    while "?" in e:
        m = re.search(r"\(([^()?]+)\?\s*([^():]+):\s*([^()]+)\)", e)
        if not m:
            m = re.search(r"^([^?]+)\?\s*([^:]+):\s*(.+)$", e)
        if not m:
            break
        cond_v = eval(m.group(1), {"__builtins__": {}}, env)
        chosen = m.group(2) if cond_v else m.group(3)
        e = e[: m.start()] + f"({chosen})" + e[m.end() :]
    return int(eval(e, {"__builtins__": {}}, env))


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) // align * align if align > 1 else val


def _parse_block_size(block: str, is_union: bool, env: Dict[str, int]) -> Tuple[int, int]:
    """Return `(byte_size, alignment)` of a struct/union body or field decl list."""
    i, n = 0, len(block)
    total = 0
    max_align = 1
    while i < n:
        while i < n and block[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        m_nested = re.match(r"(?:alignas\s*\(\s*(\d+)\s*\)\s*)?(struct|union)\b(?:\s+\w+)?\s*\{", block[i:])
        if m_nested:
            explicit_a = int(m_nested.group(1)) if m_nested.group(1) else 1
            sub_is_union = m_nested.group(2) == "union"
            open_b = i + m_nested.end() - 1
            close_b = find_matching(block, open_b, "{", "}")
            if close_b < 0:
                break
            sub_sz, sub_al = _parse_block_size(block[open_b + 1 : close_b], sub_is_union, env)
            sub_al = max(sub_al, explicit_a)
            semi = block.find(";", close_b)
            tail = block[close_b + 1 : semi] if semi >= 0 else ""
            count = 1
            for dm in re.finditer(r"\[([^\]]+)\]", tail):
                count *= _eval_int_expr(dm.group(1), env)
            field_sz = sub_sz * count
            max_align = max(max_align, sub_al)
            total = max(total, field_sz) if is_union else (_align_up(total, sub_al) + field_sz)
            i = (semi + 1) if semi >= 0 else n
            continue
        semi = block.find(";", i)
        if semi < 0:
            break
        stmt = block[i:semi].strip()
        i = semi + 1
        if not stmt or stmt.startswith("static_assert"):
            continue
        m_al = re.match(r"alignas\s*\(\s*(\d+)\s*\)\s*", stmt)
        explicit_a = int(m_al.group(1)) if m_al else 1
        if m_al:
            stmt = stmt[m_al.end() :].strip()
        # Strip array dimension expressions `[...]` BEFORE checking pointer `*` so
        # `uint32_t sx[R * kRowStride]` is NEVER misclassified as a pointer!
        stmt_no_dims = re.sub(r"\[[^\]]*\]", "", stmt)
        is_ptr = "*" in stmt_no_dims
        if is_ptr:
            base_sz = 8
        else:
            stmt_clean = re.sub(
                r"\b(?:const|volatile|unsigned\s+int|long\s+long)\b",
                lambda mm: "uint32_t" if "unsigned" in mm.group(0)
                else ("int64_t" if "long" in mm.group(0) else ""),
                stmt_no_dims,
            ).strip()
            toks = stmt_clean.split()
            base_sz = _TYPE_SIZES.get(toks[0] if toks else "", 4)
        al = max(explicit_a, min(base_sz, 16))
        decls_part = re.sub(
            r"^(?:const\s+|volatile\s+)*(?:unsigned\s+int|long\s+long|[A-Za-z_]\w*)(?:\s*\*+\s*|\s+)",
            "",
            stmt,
        )
        for decl in decls_part.split(","):
            count = 1
            for dm in re.finditer(r"\[([^\]]+)\]", decl):
                count *= _eval_int_expr(dm.group(1), env)
            field_sz = base_sz * count
            max_align = max(max_align, al)
            total = max(total, field_sz) if is_union else (_align_up(total, al) + field_sz)
    return _align_up(total, max_align), max_align


def estimate_kernel_smem_bytes(body: str, tparams: Dict[str, int]) -> Tuple[int, Optional[int]]:
    """Estimate total static `__shared__` bytes and (if present) `u` union bytes."""
    env = dict(tparams)
    for cm in re.finditer(r"\bconstexpr\s+(?:int|size_t|unsigned)\s+(\w+)\s*=\s*([^;]+);", body):
        try:
            env[cm.group(1)] = _eval_int_expr(cm.group(2), env)
        except Exception:
            pass
    total = 0
    u_union_bytes: Optional[int] = None
    pos = 0
    while True:
        m = re.search(r"\b__shared__\s+", body[pos:])
        if not m:
            break
        start = pos + m.end()
        m_comp = re.match(r"(?:alignas\s*\(\s*(\d+)\s*\)\s*)?(struct|union)\b(?:\s+\w+)?\s*\{", body[start:])
        if m_comp:
            open_b = start + m_comp.end() - 1
            close_b = find_matching(body, open_b, "{", "}")
            if close_b < 0:
                break
            sz, _ = _parse_block_size(body[open_b + 1 : close_b], m_comp.group(2) == "union", env)
            semi = body.find(";", close_b)
            tail = body[close_b + 1 : semi].strip() if semi >= 0 else ""
            count = 1
            for dm in re.finditer(r"\[([^\]]+)\]", tail):
                count *= _eval_int_expr(dm.group(1), env)
            total += sz * count
            if m_comp.group(2) == "union" and re.search(r"\bu\b", tail):
                u_union_bytes = sz * count
            pos = (semi + 1) if semi >= 0 else len(body)
        else:
            semi = body.find(";", start)
            if semi < 0:
                break
            sz, _ = _parse_block_size(body[start : semi + 1], False, env)
            total += sz
            pos = semi + 1
    return total, u_union_bytes


# =============================================================================
# Section 3: Divergent Barrier, Local Stack Array & NoAlias Analyzers
# =============================================================================

_DIVERGENT_COND_RE = re.compile(
    r"\b(?:tid|threadIdx\.x|lane|k4|kt|writer|row_half|warp|half|my_step|my_c)\b|"
    r"\b(?:tid\s*&\s*\d+)\b"
)


def find_divergent_barriers(body: str) -> List[str]:
    issues: List[str] = []
    stack: List[Tuple[bool, str]] = []
    i, n = 0, len(body)
    while i < n:
        if body.startswith("__syncthreads", i) and re.match(r"__syncthreads\s*\(\s*\)", body[i:]):
            div_frames = [lbl for is_div, lbl in stack if is_div]
            if div_frames:
                issues.append(f"__syncthreads() inside thread-divergent branch `{div_frames[-1]}`")
            i += len("__syncthreads")
            continue
        m_if = re.match(r"\bif\s*(?:constexpr\s*)?\(", body[i:])
        if m_if:
            cond_start = i + m_if.end() - 1
            cond_end = find_matching(body, cond_start, "(", ")")
            if cond_end > cond_start:
                cond = body[cond_start + 1 : cond_end]
                j = cond_end + 1
                while j < n and body[j] in " \t\r\n":
                    j += 1
                is_constexpr = "constexpr" in body[i : cond_start]
                is_div = (not is_constexpr) and bool(_DIVERGENT_COND_RE.search(cond))
                if j < n and body[j] == "{":
                    stack.append((is_div, f"if ({cond.strip()[:60]})"))
                    i = j + 1
                    continue
                semi = body.find(";", j)
                if semi > j and is_div and "__syncthreads" in body[j:semi]:
                    issues.append(f"__syncthreads() in single-stmt divergent `if ({cond.strip()[:60]})`")
                i = cond_end + 1
                continue
        if body[i] == "{":
            stack.append((False, "{"))
        elif body[i] == "}" and stack:
            stack.pop()
        i += 1
    return issues


def find_local_stack_arrays(body: str) -> List[str]:
    cleaned = body
    while True:
        m = re.search(r"\b__shared__\s+", cleaned)
        if not m:
            break
        start = m.end()
        mc = re.match(r"(?:alignas\s*\([^)]*\)\s*)?(?:struct|union)\b[^{]*\{", cleaned[start:])
        if mc:
            close_b = find_matching(cleaned, start + mc.end() - 1, "{", "}")
            semi = cleaned.find(";", close_b) if close_b >= 0 else -1
            end = (semi + 1) if semi >= 0 else len(cleaned)
        else:
            semi = cleaned.find(";", start)
            end = (semi + 1) if semi >= 0 else len(cleaned)
        cleaned = cleaned[: m.start()] + cleaned[end:]
    return re.findall(
        r"\b(?:float|double|int|unsigned|int32_t|uint32_t|int16_t|uint16_t|uint8_t|int8_t|uint4|float4)\s+"
        r"(\w+\s*\[[^\]]+\])\s*(?:=|;)",
        cleaned,
    )


def find_union_restrict_alias_bugs(caller_body: str, local_defs: Dict[str, Tuple[str, str]]) -> List[str]:
    """Detect C99 §6.7.3.1 UB: passing two members of one `__shared__ union` to `__restrict__` params."""
    bugs: List[str] = []
    # Find `__shared__ union { ... } <uname>;`
    unions: Set[str] = set()
    pos = 0
    while True:
        m = re.search(r"\b__shared__\s+(?:alignas\s*\([^)]*\)\s*)?union\b[^{]*\{", caller_body[pos:])
        if not m:
            break
        open_b = pos + m.end() - 1
        close_b = find_matching(caller_body, open_b, "{", "}")
        if close_b < 0:
            break
        semi = caller_body.find(";", close_b)
        if semi > close_b:
            uname = caller_body[close_b + 1 : semi].strip().split("[")[0].strip()
            if re.match(r"^[A-Za-z_]\w*$", uname):
                unions.add(uname)
        pos = (semi + 1) if semi >= 0 else len(caller_body)
    if not unions:
        return bugs
    call_re = re.compile(r"\b([A-Za-z_]\w*)\s*(?:<[^;{}()]{1,60}>)?\s*\(")
    for m in call_re.finditer(caller_body):
        callee = m.group(1)
        if callee not in local_defs:
            continue
        p_end = find_matching(caller_body, m.end() - 1, "(", ")")
        if p_end < 0:
            continue
        args = [a.strip() for a in caller_body[m.end() : p_end].split(",")]
        params = [p.strip() for p in local_defs[callee][0].split(",")]
        if len(args) != len(params):
            continue
        restrict_by_union: Dict[str, List[str]] = {}
        for arg, param in zip(args, params):
            if "__restrict__" not in param:
                continue
            for un in unions:
                if re.search(rf"\b{re.escape(un)}\.\w+", arg):
                    restrict_by_union.setdefault(un, []).append(arg)
        for un, hit_args in restrict_by_union.items():
            if len(hit_args) >= 2:
                bugs.append(
                    f"passes aliased members {hit_args} of union `{un}` to `__restrict__` params of `{callee}`"
                )
    return bugs


# =============================================================================
# Section 4: Master Static Contract Auditor (R1..R3)
# =============================================================================

def audit_lmhead_zerosync_source(u4_src: str) -> List[Violation]:
    errs: List[Violation] = []
    musa_dev = preprocess_view(u4_src, {"__MUSA_BUILD__": 1, "__MUSACC__": 1, "__MUSA_ARCH__": 210})
    musa_host = preprocess_view(u4_src, {"__MUSA_BUILD__": 1, "__MUSACC__": 1})

    # R1.0: Explicit fast-math header include inside __MUSA_BUILD__
    if not re.search(r'#\s*include\s*["<][^">]*herd_musa_fast_math\.cuh[">]', musa_dev):
        errs.append(Violation("R1_FAST_MATH_INCLUDE_MISSING", "missing `#include \"herd_musa_fast_math.cuh\"`"))

    local_dev_defs = collect_local_device_functions(musa_dev)
    dev_bodies: Dict[str, str] = {}
    host_bodies: Dict[str, str] = {}

    for fn in TARGET_13_FNS:
        b = extract_function_body(musa_dev, fn)
        if b is None:
            errs.append(Violation("R1_FN_MISSING", f"Missing function `{fn}` under MUSA device view"))
            continue
        dev_bodies[fn] = b
        hb = extract_function_body(musa_host, fn)
        if hb is not None:
            host_bodies[fn] = hb

        # R1.1..R1.4 direct checks
        if re.search(r"\b__shfl\w*", b):
            errs.append(Violation("R1_FORBIDDEN_SHFL", f"`{fn}` contains forbidden __shfl*"))
        if re.search(r"\b(?:__ballot|__all_sync|__any_sync)\w*", b):
            errs.append(Violation("R1_FORBIDDEN_BALLOT", f"`{fn}` contains forbidden warp-vote"))
        if re.search(r"\b(?:atomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)|__threadfence\w*)\s*\(", b):
            errs.append(Violation("R1_FORBIDDEN_ATOMIC", f"`{fn}` contains forbidden atomic/threadfence"))
        if re.search(r"__dp4a\s*\(\s*(?:static_cast<\s*int(?:32_t)?\s*>|\(\s*int(?:32_t)?\s*\)|\bint(?:32_t)?\s*\()", b):
            errs.append(Violation("R1_SIGNED_DP4A", f"`{fn}` invokes forbidden signed __dp4a on mp_21"))

        # R1.5 Transitive call-graph closure audit (catches hidden shfl/ballot/atomic in local callees!)
        for callee in transitive_callees(fn, local_dev_defs):
            cb = local_dev_defs[callee][1]
            if re.search(r"\b__shfl\w*", cb):
                errs.append(Violation("R1_TRANSITIVE_FORBIDDEN_SHFL", f"`{fn}` transitively calls `{callee}` containing __shfl*"))
            if re.search(r"\b(?:__ballot|__all_sync|__any_sync)\w*", cb):
                errs.append(Violation("R1_FORBIDDEN_BALLOT", f"`{fn}` transitively calls `{callee}` containing warp-vote"))
            if re.search(r"\b(?:atomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)|__threadfence\w*)\s*\(", cb):
                errs.append(Violation("R1_FORBIDDEN_ATOMIC", f"`{fn}` transitively calls `{callee}` containing atomic/threadfence"))

        # R3.5..R3.7 Convergent barriers, 0 B LMEM, NoAlias
        for dmsg in find_divergent_barriers(b):
            errs.append(Violation("R3_DIVERGENT_BARRIER", f"`{fn}`: {dmsg}"))
        larrs = find_local_stack_arrays(b)
        if larrs:
            errs.append(Violation("R3_LOCAL_STACK_ARRAY", f"`{fn}` declares local stack array(s): {larrs}"))
        for nmsg in find_union_restrict_alias_bugs(b, local_dev_defs):
            errs.append(Violation("R3_UNION_RESTRICT_ALIAS", f"`{fn}`: {nmsg}"))

    # R2: Native SFU in __MUSA_ARCH__=210 view + zero host leak when __MUSA_ARCH__ undefined
    zfn = "imma_u4_moe_decode_down_zerosync_combine_kernel"
    if zfn in dev_bodies:
        zb = dev_bodies[zfn]
        # Wave X44 修2a: zerosync_combine 改精确尾声 1/(1+expf(-x))，与 n=1
        # serp 精确尾声逐位对齐以消除 rows==1 vs rows>=2 路径差。仅这两条
        # 精确式豁免 R2 SFU 强制；残余任意裸 expf/__expf 仍判红，其余核
        # (SFU_LMHEAD_FNS) 不受影响。
        _exact_gate = r"1\.0?f\s*/\s*\(\s*1\.0?f\s*\+\s*expf\s*\(\s*-\s*sg\s*\[\s*tid\s*\]\s*\)\s*\)"
        _exact_inj = r"1\.0?f\s*/\s*\(\s*1\.0?f\s*\+\s*expf\s*\(\s*-\s*\(\s*prev_inj\s*\[\s*tid\s*\]\s*\*\s*0\.25f\s*\)\s*\)\s*\)"
        zb_resid = re.sub(r"herd::musa_math::\w+", "", zb)
        zb_resid = re.sub(_exact_gate, " ", zb_resid)
        zb_resid = re.sub(_exact_inj, " ", zb_resid)
        if re.search(r"\b(?:__expf|expf)\s*\(", zb_resid):
            errs.append(Violation("R2_SLOW_MATH_IN_MUSA_ARCH", f"`{zfn}` retains raw expf/__expf under __MUSA_ARCH__"))
        _has_exact = bool(re.search(_exact_gate, zb) and re.search(_exact_inj, zb))
        _has_sfu = bool(re.search(r"herd::musa_math::(?:sigmoidf_fast|expf_fast)\s*\(", zb))
        if not (_has_exact or _has_sfu):
            errs.append(Violation("R2_SFU_MISSING_ZEROSYNC", f"`{zfn}` must use exact 1/(1+expf(-x)) tail or herd::musa_math::sigmoidf_fast/expf_fast"))
    if zfn in host_bodies and re.search(r"herd::musa_math::|__musa_", host_bodies[zfn]):
        errs.append(Violation("R2_HOST_SFU_LEAK", f"`{zfn}` leaks herd::musa_math/__musa_* when __MUSA_ARCH__ is undefined"))

    for fn in SFU_LMHEAD_FNS:
        if fn in dev_bodies:
            b = dev_bodies[fn]
            b_nomath = re.sub(r"herd::musa_math::\w+", "", b)
            if re.search(r"\b(?:__expf|expf)\s*\(", b_nomath):
                errs.append(Violation("R2_SLOW_MATH_IN_MUSA_ARCH", f"`{fn}` retains raw __expf/expf under __MUSA_ARCH__"))
            uses_sfu = bool(re.search(r"herd::musa_math::expf_fast\s*\(", b))
            delegates_merge = (fn == "imma_u3_argmax_final_kernel") and ("u3_merge_online_argmax(" in b)
            if not (uses_sfu or delegates_merge):
                errs.append(Violation("R2_SFU_MISSING_LMHEAD", f"`{fn}` must use herd::musa_math::expf_fast under __MUSA_ARCH__"))
        if fn in host_bodies and re.search(r"herd::musa_math::|__musa_", host_bodies[fn]):
            errs.append(Violation("R2_HOST_SFU_LEAK", f"`{fn}` leaks herd::musa_math/__musa_* when __MUSA_ARCH__ is undefined"))

    # R3.1: Strict static SMEM ceilings across all instantiations
    smem_specs = [
        ("imma_u3_g256_dense_r1_argmax_kernel", {}, 2112, 2048),
        ("imma_u3_g256_dense_r1_argmax_range_kernel", {}, 2112, 2048),
        ("imma_u3_g256_dense_rN_argmax_kernel", {"R": 2}, 2208, 2080),
        ("imma_u3_g256_dense_rN_argmax_kernel", {"R": 4}, 2304, 2112),
        ("imma_u3_g256_dense_rN_argmax_range_kernel", {"R": 2}, 2208, 2080),
        ("imma_u3_g256_dense_rN_argmax_range_kernel", {"R": 4}, 2304, 2112),
        ("imma_u3_argmax_final_kernel", {}, 2500, None),
        ("imma_u4_moe_decode_down_zerosync_combine_kernel", {"Rows": 1}, 1700, None),
        ("imma_u4_moe_decode_down_zerosync_combine_kernel", {"Rows": 2}, 2048, None),
    ]
    for fn, tp, max_b, exact_u in smem_specs:
        if fn not in dev_bodies:
            continue
        sm_b, u_b = estimate_kernel_smem_bytes(dev_bodies[fn], tp)
        if sm_b > max_b:
            errs.append(Violation("R3_SMEM_OVER_BUDGET", f"`{fn}` ({tp}) static SMEM = {sm_b} B > {max_b} B"))
        if exact_u is not None and u_b is not None and u_b > exact_u:
            errs.append(Violation("R3_R1_UNION_BLOATED", f"`{fn}` ({tp}) `u` union = {u_b} B > {exact_u} B (must be +0 B)"))

    # R3.2a: `u4_down_warp_dot` must have >= 2 convergent `__syncthreads()` (RAW after write + WAR after read)
    if "u4_down_warp_dot" in dev_bodies:
        wb = dev_bodies["u4_down_warp_dot"]
        sync_pos = [m.start() for m in re.finditer(r"__syncthreads\s*\(\s*\)", wb)]
        last_rd = wb.rfind("s_dot[")
        if len(sync_pos) < 2 or last_rd < 0 or sync_pos[-1] < last_rd:
            errs.append(
                Violation(
                    "R3_MISSING_WARP_DOT_WAR_SYNC",
                    "`u4_down_warp_dot` missing trailing convergent WAR __syncthreads() after reading `s_dot`",
                )
            )

    # R3.2b: WAR __syncthreads() before writing union-aliased `u.ep` in all 4 r1/rN argmax kernels
    for fn in (
        "imma_u3_g256_dense_r1_argmax_kernel",
        "imma_u3_g256_dense_r1_argmax_range_kernel",
        "imma_u3_g256_dense_rN_argmax_kernel",
        "imma_u3_g256_dense_rN_argmax_range_kernel",
    ):
        if fn not in dev_bodies:
            continue
        b = dev_bodies[fn]
        sx_pos = b.rfind("u.sx")
        ep_m = re.search(r"\bu\.(?:ep\.\w+|sm)\s*\[", b[sx_pos:] if sx_pos >= 0 else b)
        if sx_pos < 0 or ep_m is None or "__syncthreads()" not in b[sx_pos : sx_pos + ep_m.start()]:
            errs.append(Violation("R3_MISSING_EP_WAR_SYNC", f"`{fn}` missing convergent WAR __syncthreads() between `u.sx` and `u.ep`"))

    # R3.2c: Inter-step WAR sync before `u3_load_prequant_r4_tile(..., step + 1, ...)` and inter-row `emit_row` WAR sync
    for fn in ("imma_u3_g256_dense_rN_argmax_kernel", "imma_u3_g256_dense_rN_argmax_range_kernel"):
        if fn not in dev_bodies:
            continue
        b = dev_bodies[fn]
        m_tile = re.search(r"u3_load_prequant_r4_tile\s*\([^;]*step\s*\+\s*1", b)
        if m_tile is not None:
            pre = b[max(0, m_tile.start() - 120) : m_tile.start()]
            if "__syncthreads()" not in pre:
                errs.append(
                    Violation(
                        "R3_MISSING_R4_TILE_WAR_SYNC",
                        f"`{fn}` missing WAR __syncthreads() immediately before `u3_load_prequant_r4_tile(..., step + 1, ...)`",
                    )
                )
        m_emit = re.search(r"\bauto\s+emit_row\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*\{", b)
        if m_emit is not None:
            eb_end = find_matching(b, m_emit.end() - 1, "{", "}")
            eb = b[m_emit.end() : eb_end] if eb_end > 0 else ""
            last_bsum = eb.rfind("bsum[")
            if last_bsum < 0 or "__syncthreads()" not in eb[last_bsum:]:
                errs.append(
                    Violation(
                        "R3_MISSING_EMIT_ROW_WAR_SYNC",
                        f"`{fn}` missing convergent end-of-`emit_row` WAR __syncthreads() between consecutive rows",
                    )
                )

    # R3.3: `u3_quant_f32_r2_g0` must reduce in `sx + 260` and publish `sx[ri*260+...]` AFTER `sxs` reductions
    if "u3_quant_f32_r2_g0" in dev_bodies:
        qb = dev_bodies["u3_quant_f32_r2_g0"]
        has_upper = bool(re.search(r"\bsx\s*\+\s*260\b", qb))
        m_pub = re.search(r"\bsx\s*\[\s*ri\s*\*\s*260\s*\+", qb)
        m_sxs = list(re.finditer(r"\bsxs\s*\[", qb))
        if not has_upper or m_pub is None or not m_sxs or m_pub.start() < m_sxs[-1].end():
            errs.append(
                Violation(
                    "R3_R2_QUANT_CLOBBERS_ROW0",
                    "`u3_quant_f32_r2_g0` must isolate reductions in `sx + 260` and publish `sx[ri * 260 + ...]` AFTER `sxs` reductions",
                )
            )

    # R3.4: `u3_quant_f32_r4_step0` must defer `sx[... * 132 + ...]` write until after `for (int ri = 0; ri < rem; ++ri)`
    if "u3_quant_f32_r4_step0" in dev_bodies:
        qb4 = dev_bodies["u3_quant_f32_r4_step0"]
        m_for = re.search(r"for\s*\(\s*int\s+ri\s*=\s*0\s*;\s*ri\s*<\s*rem\s*;\s*\+\+ri\s*\)\s*\{", qb4)
        if m_for:
            f_end = find_matching(qb4, m_for.end() - 1, "{", "}")
            loop_body = qb4[m_for.end() : f_end] if f_end > 0 else ""
            if re.search(r"\bsx\s*\[\s*(?:ri|\d+)\s*\*\s*132\s*\+", loop_body):
                errs.append(
                    Violation(
                        "R3_R4_QUANT_EARLY_SX_WRITE",
                        "`u3_quant_f32_r4_step0` writes `sx[ri*132+...]` inside `for (ri)` loop (clobbered by next-row `sx[0..255]`!)",
                    )
                )

    # R3.8: `down_fw256_dedup` `!SERIAL_TILE` reuse of `sh[tid]` must be guarded by `if constexpr (!SERIAL_TILE)` + WAR sync
    down_b = extract_function_body(musa_dev, "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel")
    if down_b is not None:
        m_sh_red = re.search(r"\bsh\s*\[\s*tid\s*\]\s*=\s*a0_0\s*;", down_b)
        if m_sh_red is not None:
            pre = down_b[max(0, m_sh_red.start() - 320) : m_sh_red.start()]
            if not re.search(r"if\s+constexpr\s*\(\s*!\s*SERIAL_TILE\s*\)", pre):
                errs.append(
                    Violation(
                        "R3_DOWN_SERIAL_CLOBBER_SH",
                        "`down_fw256_dedup` reuses `sh[tid]` outside `if constexpr (!SERIAL_TILE)` (corrupts project(1)!)",
                    )
                )
            elif "__syncthreads()" not in pre[pre.rfind("SERIAL_TILE") :]:
                errs.append(
                    Violation(
                        "R3_DOWN_SERIAL_CLOBBER_SH",
                        "`down_fw256_dedup` missing WAR __syncthreads() before `sh[tid] = a0_0;`",
                    )
                )

    return errs


# =============================================================================
# Section 5: Standalone C++20 256T/512T Guarded-SMEM + 0-ULP Oracle (R4)
# =============================================================================

_CPP20_ORACLE_SRC = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <ucontext.h>
#include <vector>

static uint32_t f2u(float f) { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; }
static uint32_t sim_dp4a_u32(uint32_t a, uint32_t b, uint32_t c) {
    for (int i = 0; i < 4; ++i) c += ((a >> (i * 8)) & 0xFFu) * ((b >> (i * 8)) & 0xFFu);
    return c;
}
struct float4 { float x, y, z, w; };
struct uint4 { uint32_t x, y, z, w; };

static int sim_float2int_rn(float x) { return int(std::nearbyint(x)); }
static uint32_t pack4_u8(float4 v, float inv, uint32_t& lsum) {
    int q0 = std::max(-127, std::min(127, sim_float2int_rn(v.x * inv)));
    int q1 = std::max(-127, std::min(127, sim_float2int_rn(v.y * inv)));
    int q2 = std::max(-127, std::min(127, sim_float2int_rn(v.z * inv)));
    int q3 = std::max(-127, std::min(127, sim_float2int_rn(v.w * inv)));
    uint32_t u0 = uint32_t(q0 + 128), u1 = uint32_t(q1 + 128);
    uint32_t u2 = uint32_t(q2 + 128), u3 = uint32_t(q3 + 128);
    lsum += u0 + u1 + u2 + u3;
    return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
}

// ---------------------------------------------------------------------------
// Cooperative 256T / 512T Fiber CTA Simulator + GuardedSmem
// Catches: OOB, Uninit read, RAW, WAW, WAR, Locked-Region Clobber, Divergent Barrier.
// ScheduleBias: 0=forward, 1=alternating-reverse-odd-epoch, 2=warp-interleaved-adversarial.
// ---------------------------------------------------------------------------
struct GuardedSmem {
    std::string label;
    int cap = 0;
    std::vector<uint32_t> data;
    std::vector<bool> init, locked;
    std::vector<int> w_epoch, w_tid, r_epoch;
    std::vector<std::array<uint64_t, 8>> r_mask;

    void reset(const char* lbl, int n) {
        label = lbl; cap = n;
        data.assign(n, 0xDEADBEEFu);
        init.assign(n, false); locked.assign(n, false);
        w_epoch.assign(n, -1); w_tid.assign(n, -1); r_epoch.assign(n, -1);
        r_mask.assign(n, {0,0,0,0,0,0,0,0});
    }
    void lock_range(int lo, int hi) { for (int i = lo; i < hi; ++i) locked[i] = true; }
    void unlock_all() { std::fill(locked.begin(), locked.end(), false); }

    static bool other_reader(const std::array<uint64_t, 8>& m, int tid) {
        int w = tid >> 6;
        uint64_t bit = uint64_t(1) << (tid & 63);
        for (int i = 0; i < 8; ++i) {
            uint64_t v = (i == w) ? (m[i] & ~bit) : m[i];
            if (v) return true;
        }
        return false;
    }
    uint32_t rd_raw(int idx, int tid, int epoch) {
        if (idx < 0 || idx >= cap) throw std::runtime_error("SMEM_OOB_READ:" + label);
        if (!init[idx]) throw std::runtime_error("SMEM_UNINIT_READ:" + label);
        if (w_epoch[idx] == epoch && w_tid[idx] != tid) throw std::runtime_error("SMEM_RAW_RACE:" + label);
        if (r_epoch[idx] != epoch) { r_epoch[idx] = epoch; r_mask[idx] = {0,0,0,0,0,0,0,0}; }
        r_mask[idx][tid >> 6] |= (uint64_t(1) << (tid & 63));
        return data[idx];
    }
    void wr_raw(int idx, uint32_t v, int tid, int epoch) {
        if (idx < 0 || idx >= cap) throw std::runtime_error("SMEM_OOB_WRITE:" + label);
        if (locked[idx]) throw std::runtime_error("SMEM_LOCKED_CLOBBER:" + label);
        if (w_epoch[idx] == epoch && w_tid[idx] != tid) throw std::runtime_error("SMEM_WAW_RACE:" + label);
        if (r_epoch[idx] == epoch && other_reader(r_mask[idx], tid)) throw std::runtime_error("SMEM_WAR_RACE:" + label);
        data[idx] = v; init[idx] = true; w_epoch[idx] = epoch; w_tid[idx] = tid;
    }
    float rd_f(int idx, int tid, int epoch) { uint32_t r = rd_raw(idx, tid, epoch); float f; std::memcpy(&f, &r, 4); return f; }
    void wr_f(int idx, float f, int tid, int epoch) { uint32_t r; std::memcpy(&r, &f, 4); wr_raw(idx, r, tid, epoch); }
};

struct SimCta {
    static constexpr int kMaxT = 512;
    static constexpr size_t kStackB = 32768;
    int n_threads = 256, cur_tid = 0, epoch = 0;
    ucontext_t host{};
    ucontext_t ctx[kMaxT]{};
    alignas(16) char stacks[kMaxT][kStackB]{};
    uint8_t state[kMaxT]{};
    int bar_site[kMaxT]{};
    std::function<void(int)> body;
    std::exception_ptr err;
};
static SimCta* g_cta = nullptr;

static void fiber_trampoline(int tid) {
    try { g_cta->body(tid); } catch (...) { g_cta->err = std::current_exception(); }
    g_cta->state[tid] = 2;
    swapcontext(&g_cta->ctx[tid], &g_cta->host);
}
static void sim_barrier(int site) {
    int t = g_cta->cur_tid;
    g_cta->state[t] = 1;
    g_cta->bar_site[t] = site;
    swapcontext(&g_cta->ctx[t], &g_cta->host);
}
static void run_cta(int n_threads, std::function<void(int)> fn, int sched_bias = 1) {
    g_cta->n_threads = n_threads; g_cta->epoch = 0; g_cta->err = nullptr; g_cta->body = std::move(fn);
    for (int t = 0; t < n_threads; ++t) {
        g_cta->state[t] = 0; g_cta->bar_site[t] = -1;
        getcontext(&g_cta->ctx[t]);
        g_cta->ctx[t].uc_stack.ss_sp = g_cta->stacks[t];
        g_cta->ctx[t].uc_stack.ss_size = SimCta::kStackB;
        g_cta->ctx[t].uc_link = &g_cta->host;
        makecontext(&g_cta->ctx[t], reinterpret_cast<void(*)()>(fiber_trampoline), 1, t);
    }
    while (true) {
        int running = 0, at_bar = 0, done = 0;
        for (int i = 0; i < n_threads; ++i) {
            int t = i;
            if ((sched_bias == 1 && (g_cta->epoch & 1)) || sched_bias == 3) t = n_threads - 1 - i;
            else if (sched_bias == 2) t = ((i * 33) + g_cta->epoch * 7) % n_threads;
            if (g_cta->state[t] == 0) {
                ++running; g_cta->cur_tid = t;
                swapcontext(&g_cta->host, &g_cta->ctx[t]);
                if (g_cta->err) std::rethrow_exception(g_cta->err);
            }
        }
        for (int t = 0; t < n_threads; ++t) {
            if (g_cta->state[t] == 1) ++at_bar;
            else if (g_cta->state[t] == 2) ++done;
        }
        if (done == n_threads) return;
        if (at_bar == n_threads) {
            int site0 = g_cta->bar_site[0];
            for (int t = 1; t < n_threads; ++t)
                if (g_cta->bar_site[t] != site0) throw std::runtime_error("DIVERGENT_BARRIER_SITE");
            ++g_cta->epoch;
            for (int t = 0; t < n_threads; ++t) g_cta->state[t] = 0;
            continue;
        }
        if (running == 0) throw std::runtime_error("DIVERGENT_BARRIER_DEADLOCK");
    }
}

static void expect_throws(const char* tag, const char* substr, std::function<void()> fn) {
    try { fn(); } catch (const std::runtime_error& e) {
        if (std::string(e.what()).find(substr) != std::string::npos) return;
        throw std::runtime_error(std::string(tag) + "_WRONG_ERR:" + e.what());
    }
    throw std::runtime_error(std::string(tag) + "_ESCAPED");
}

// ---------------------------------------------------------------------------
// 4A: zerosync_combine_kernel (Rows={1,2} x overlap/empty/dup) + u4_down_warp_dot WAR FI
// ---------------------------------------------------------------------------
static void test_4a_zerosync_combine_and_warp_dot() {
    std::mt19937 rng(20260401u);
    struct RouteRow { const char* name; int rows; std::array<int32_t, 16> ids; int sched; };
    const RouteRow table[] = {
        {"r1_distinct",         1, {0,1,2,3,4,5,6,7, -1,-1,-1,-1,-1,-1,-1,-1}, 1},
        {"r1_with_neg_slots",   1, {0,-1,2,-1,4,5,-1,7, -1,-1,-1,-1,-1,-1,-1,-1}, 2},
        {"r2_no_overlap",       2, {0,1,2,3,4,5,6,7, 8,9,10,11,12,13,14,15}, 1},
        {"r2_partial_overlap",  2, {3,7,-1,11,15,2,9,4, 9,20,3,-1,7,22,4,25}, 2},
        {"r2_full_8of8_overlap",2, {1,2,3,4,5,6,7,8, 8,7,6,5,4,3,2,1}, 1},
        {"r2_dup_within_row",   2, {5,5,2,3,4,6,7,8, 5,9,5,10,11,12,13,14}, 2},
    };
    auto run_zerosync = [&](const RouteRow& rr, bool drop_warp_dot_war) {
        // 32 experts x 256 thread partial dots (pre-dp4a stripe values for exact 16-lane test)
        std::array<std::array<uint32_t, 256>, 32> w_stripe{};
        std::array<std::array<uint32_t, 256>, 18> x_stripe{}; // slots 0..17
        for (int e = 0; e < 32; ++e)
            for (int t = 0; t < 256; ++t) w_stripe[e][t] = (rng() & 0x0007FFFFu);
        for (int s = 0; s < 18; ++s)
            for (int t = 0; t < 256; ++t) x_stripe[s][t] = (rng() & 0x0000000Fu);
        std::array<float, 16> d_wts{};
        for (int i = 0; i < 16; ++i) d_wts[i] = 0.05f + 0.01f * float(i);

        GuardedSmem s_dot, s_saved;
        s_dot.reset("s_dot", 256);
        s_saved.reset("saved", 8 * 16);
        std::array<int, 8> match{};
        unsigned used = 0u;
        if (rr.rows == 2) {
            for (int i = 0; i < 8; ++i) {
                int peer = -1;
                for (int j = 0; j < 8; ++j) {
                    if (!(used & (1u << j)) && rr.ids[i] >= 0 && rr.ids[i] == rr.ids[8 + j]) {
                        peer = j; used |= 1u << j; break;
                    }
                }
                match[i] = peer;
            }
        }
        std::array<float, 16> got0{}, got1{};
        int bsite = 1000;
        auto warp_dot = [&](int eid_or_sh, int slot, int tid, int s0, int s1) -> uint32_t {
            uint32_t a = w_stripe[eid_or_sh][tid] + x_stripe[slot][tid];
            s_dot.wr_raw(tid, a, tid, g_cta->epoch);
            sim_barrier(s0);
            uint32_t res = 0u;
            if ((tid & 27) == 0) {
                int base = (tid & ~31) + (tid & 4);
                uint32_t p0 = (s_dot.rd_raw(base+0, tid, g_cta->epoch) + s_dot.rd_raw(base+1, tid, g_cta->epoch))
                            + (s_dot.rd_raw(base+2, tid, g_cta->epoch) + s_dot.rd_raw(base+3, tid, g_cta->epoch));
                uint32_t p1 = (s_dot.rd_raw(base+8, tid, g_cta->epoch) + s_dot.rd_raw(base+9, tid, g_cta->epoch))
                            + (s_dot.rd_raw(base+10, tid, g_cta->epoch) + s_dot.rd_raw(base+11, tid, g_cta->epoch));
                uint32_t p2 = (s_dot.rd_raw(base+16, tid, g_cta->epoch) + s_dot.rd_raw(base+17, tid, g_cta->epoch))
                            + (s_dot.rd_raw(base+18, tid, g_cta->epoch) + s_dot.rd_raw(base+19, tid, g_cta->epoch));
                uint32_t p3 = (s_dot.rd_raw(base+24, tid, g_cta->epoch) + s_dot.rd_raw(base+25, tid, g_cta->epoch))
                            + (s_dot.rd_raw(base+26, tid, g_cta->epoch) + s_dot.rd_raw(base+27, tid, g_cta->epoch));
                res = (p0 + p1) + (p2 + p3);
            }
            if (!drop_warp_dot_war) sim_barrier(s1);
            return res;
        };
        run_cta(256, [&](int tid) {
            bool writer = ((tid & 27) == 0);
            int local = (tid >> 5) * 2 + ((tid >> 2) & 1);
            float c0 = 0.f, c1 = 0.f;
            int bs = bsite;
            uint32_t sh0 = warp_dot(31, 0, tid, bs, bs + 1); bs += 2;
            uint32_t sh1 = 0u;
            if (rr.rows == 2) { sh1 = warp_dot(31, 9, tid, bs, bs + 1); bs += 2; }
            if (writer) { c0 = float(sh0) * 1e-4f; if (rr.rows == 2) c1 = float(sh1) * 1e-4f; }
            for (int k = 0; k < rr.rows * 8; ++k) {
                int eid = rr.ids[k];
                if (eid < 0) continue;
                if (rr.rows == 2 && k >= 8 && (used & (1u << (k - 8)))) {
                    if (writer) c1 = std::fma(d_wts[k], s_saved.rd_f((k - 8) * 16 + local, tid, g_cta->epoch), c1);
                    continue;
                }
                int slot = k + 1 + (k >> 3);
                uint32_t dot = warp_dot(eid, slot, tid, bs, bs + 1); bs += 2;
                int peer = (rr.rows == 2 && k < 8) ? match[k] : -1;
                uint32_t other = 0u;
                if (peer >= 0) { other = warp_dot(eid, 10 + peer, tid, bs, bs + 1); bs += 2; }
                if (writer) {
                    float val = float(dot) * 1e-4f;
                    if (k < 8) c0 = std::fma(d_wts[k], val, c0);
                    else c1 = std::fma(d_wts[k], val, c1);
                    if (peer >= 0) s_saved.wr_f(peer * 16 + local, float(other) * 1e-4f, tid, g_cta->epoch);
                }
            }
            if (writer) { got0[local] = c0; got1[local] = c1; }
        }, rr.sched);

        // Exact shfl_xor(1,2,8,16) reference
        auto ref_dot = [&](int eid_or_sh, int slot, int local) -> uint32_t {
            int w = local >> 1, cbit = (local & 1) << 2;
            std::array<uint32_t, 32> v{};
            for (int l = 0; l < 32; ++l) v[l] = w_stripe[eid_or_sh][w * 32 + l] + x_stripe[slot][w * 32 + l];
            for (int off : {1, 2, 8, 16}) {
                std::array<uint32_t, 32> nxt{};
                for (int l = 0; l < 32; ++l) nxt[l] = v[l] + v[l ^ off];
                v = nxt;
            }
            return v[cbit];
        };
        for (int local = 0; local < 16; ++local) {
            float r0 = float(ref_dot(31, 0, local)) * 1e-4f;
            float r1 = (rr.rows == 2) ? (float(ref_dot(31, 9, local)) * 1e-4f) : 0.f;
            for (int k = 0; k < rr.rows * 8; ++k) {
                int eid = rr.ids[k];
                if (eid < 0) continue;
                int slot = k + 1 + (k >> 3);
                float val = float(ref_dot(eid, slot, local)) * 1e-4f;
                if (k < 8) r0 = std::fma(d_wts[k], val, r0);
                else r1 = std::fma(d_wts[k], val, r1);
            }
            if (f2u(got0[local]) != f2u(r0) || f2u(got1[local]) != f2u(r1))
                throw std::runtime_error(std::string("4A_ZEROSYNC_MISMATCH:") + rr.name);
        }
    };
    for (const auto& rr : table) run_zerosync(rr, false);
    // Algorithm G ScheduleBias axis isolation: dropping trailing WAR sync in u4_down_warp_dot triggers
    // SMEM_WAR_RACE under forward schedule (sched=0) and SMEM_RAW_RACE under warp-interleaved schedule (sched=2)!
    RouteRow fi_fwd = table[3]; fi_fwd.sched = 0;
    expect_throws("4A_WARP_DOT_WAR_FI_FWD", "SMEM_WAR_RACE", [&] { run_zerosync(fi_fwd, true); });
    expect_throws("4A_WARP_DOT_RAW_FI_INTERLEAVED", "SMEM_RAW_RACE", [&] { run_zerosync(table[3], true); });
}

// ---------------------------------------------------------------------------
// 4B: down_fw256_dedup (!SERIAL_TILE vs SERIAL_TILE) x (has1={false,true}) + FI
// ---------------------------------------------------------------------------
static void test_4b_down_fw256_dedup_sh_reuse() {
    std::mt19937 rng(20260405u);
    auto run_dedup = [&](bool serial_tile, bool has1, bool bug_reuse_sh_when_serial) {
        std::array<uint32_t, 256> sh_init{};
        for (int i = 0; i < 256; ++i) sh_init[i] = rng() & 0x0000FFFFu;
        std::array<std::array<uint32_t, 256>, 2> a0_in{}, a1_in{}, b0_in{}, b1_in{};
        for (int tile = 0; tile < 2; ++tile)
            for (int t = 0; t < 256; ++t) {
                a0_in[tile][t] = rng() & 0x00FFFFFFu;
                a1_in[tile][t] = rng() & 0x00FFFFFFu;
                b0_in[tile][t] = rng() & 0x00FFFFFFu;
                b1_in[tile][t] = rng() & 0x00FFFFFFu;
            }
        GuardedSmem sh, s_red;
        sh.reset("sh_dedup", 256);
        s_red.reset("s_red128", 128);
        std::array<uint32_t, 128> out0{}, out1{};
        run_cta(256, [&](int tid) {
            sh.wr_raw(tid, sh_init[tid], tid, g_cta->epoch);
            sim_barrier(150);
            if (serial_tile && tid == 0) sh.lock_range(0, 256); // SERIAL_TILE needs sh intact for project(1)!
            sim_barrier(151);
            auto reduce4_smem128 = [&](uint32_t v, int bs) -> uint32_t {
                if (tid < 128) s_red.wr_raw(tid, v, tid, g_cta->epoch);
                sim_barrier(bs);
                uint32_t lo = 0u;
                if (tid < 128 && (tid & 3) == 0)
                    lo = (s_red.rd_raw(tid, tid, g_cta->epoch) + s_red.rd_raw(tid+1, tid, g_cta->epoch))
                       + (s_red.rd_raw(tid+2, tid, g_cta->epoch) + s_red.rd_raw(tid+3, tid, g_cta->epoch));
                sim_barrier(bs + 1);
                if (tid >= 128) s_red.wr_raw(tid - 128, v, tid, g_cta->epoch);
                sim_barrier(bs + 2);
                uint32_t hi = 0u;
                if (tid >= 128 && (tid & 3) == 0)
                    hi = (s_red.rd_raw(tid-128, tid, g_cta->epoch) + s_red.rd_raw(tid-127, tid, g_cta->epoch))
                       + (s_red.rd_raw(tid-126, tid, g_cta->epoch) + s_red.rd_raw(tid-125, tid, g_cta->epoch));
                sim_barrier(bs + 3);
                return (tid < 128) ? lo : hi;
            };
            auto project = [&](int tile, int bs) {
                // K-loop reads sh
                uint32_t acc0 = sh.rd_raw(tid, tid, g_cta->epoch) + a0_in[tile][tid];
                uint32_t acc1 = sh.rd_raw(tid ^ 1, tid, g_cta->epoch) + a1_in[tile][tid];
                uint32_t bcc0 = sh.rd_raw(tid, tid, g_cta->epoch) + b0_in[tile][tid];
                uint32_t bcc1 = sh.rd_raw(tid ^ 1, tid, g_cta->epoch) + b1_in[tile][tid];
                if (!serial_tile || bug_reuse_sh_when_serial) {
                    sim_barrier(bs + 0);
                    sh.wr_raw(tid, acc0, tid, g_cta->epoch);
                    sim_barrier(bs + 1);
                    if ((tid & 3) == 0)
                        acc0 = (sh.rd_raw(tid, tid, g_cta->epoch) + sh.rd_raw(tid+1, tid, g_cta->epoch))
                             + (sh.rd_raw(tid+2, tid, g_cta->epoch) + sh.rd_raw(tid+3, tid, g_cta->epoch));
                    sim_barrier(bs + 2);
                    sh.wr_raw(tid, acc1, tid, g_cta->epoch);
                    sim_barrier(bs + 3);
                    if ((tid & 3) == 0)
                        acc1 = (sh.rd_raw(tid, tid, g_cta->epoch) + sh.rd_raw(tid+1, tid, g_cta->epoch))
                             + (sh.rd_raw(tid+2, tid, g_cta->epoch) + sh.rd_raw(tid+3, tid, g_cta->epoch));
                    if (has1) {
                        sim_barrier(bs + 4);
                        sh.wr_raw(tid, bcc0, tid, g_cta->epoch);
                        sim_barrier(bs + 5);
                        if ((tid & 3) == 0)
                            bcc0 = (sh.rd_raw(tid, tid, g_cta->epoch) + sh.rd_raw(tid+1, tid, g_cta->epoch))
                                 + (sh.rd_raw(tid+2, tid, g_cta->epoch) + sh.rd_raw(tid+3, tid, g_cta->epoch));
                        sim_barrier(bs + 6);
                        sh.wr_raw(tid, bcc1, tid, g_cta->epoch);
                        sim_barrier(bs + 7);
                        if ((tid & 3) == 0)
                            bcc1 = (sh.rd_raw(tid, tid, g_cta->epoch) + sh.rd_raw(tid+1, tid, g_cta->epoch))
                                 + (sh.rd_raw(tid+2, tid, g_cta->epoch) + sh.rd_raw(tid+3, tid, g_cta->epoch));
                    }
                    if ((tid & 3) == 0) {
                        out0[tid >> 2] = acc0; out0[64 + (tid >> 2)] = acc1;
                        if (has1) { out1[tid >> 2] = bcc0; out1[64 + (tid >> 2)] = bcc1; }
                    }
                } else {
                    acc0 = reduce4_smem128(acc0, bs + 0);
                    if (has1) bcc0 = reduce4_smem128(bcc0, bs + 4);
                    if ((tid & 3) == 0) {
                        out0[tile * 64 + (tid >> 2)] = acc0;
                        if (has1) out1[tile * 64 + (tid >> 2)] = bcc0;
                    }
                }
            };
            project(0, 160);
            if (serial_tile) project(1, 180);
        });
        for (int r = 0; r < 64; ++r) {
            uint32_t e0 = 0u, e1 = 0u, f0 = 0u, f1 = 0u;
            for (int k = 0; k < 4; ++k) {
                int t = r * 4 + k;
                e0 += sh_init[t] + a0_in[0][t];
                e1 += serial_tile ? (sh_init[t] + a0_in[1][t]) : (sh_init[t ^ 1] + a1_in[0][t]);
                f0 += sh_init[t] + b0_in[0][t];
                f1 += serial_tile ? (sh_init[t] + b0_in[1][t]) : (sh_init[t ^ 1] + b1_in[0][t]);
            }
            if (out0[r] != e0 || out0[64 + r] != e1) throw std::runtime_error("4B_DEDUP_OUT0_MISMATCH");
            if (has1 && (out1[r] != f0 || out1[64 + r] != f1)) throw std::runtime_error("4B_DEDUP_OUT1_MISMATCH");
        }
    };
    for (bool ser : {false, true})
        for (bool h1 : {false, true})
            run_dedup(ser, h1, false);
    expect_throws("4B_SERIAL_CLOBBER_SH_FI", "SMEM_LOCKED_CLOBBER", [&] { run_dedup(true, true, true); });
}

// ---------------------------------------------------------------------------
// 4C: All 5 U3 prequant / inline-quant helpers + swap + 4-step r4_tile + 3 FIs
// ---------------------------------------------------------------------------
static std::vector<float> make_row_2048(int kind, std::mt19937& rng) {
    std::vector<float> row(2048, 0.0f);
    std::uniform_real_distribution<float> dist(-9.0f, 9.0f);
    if (kind == 0) return row;
    if (kind == 1) { for (float& x : row) x = -0.0f; return row; }
    if (kind == 2) { row[0] = 1e30f; row[2047] = -5e29f; return row; }
    if (kind == 3) { for (int i = 0; i < 2048; ++i) row[i] = (i & 1) ? 1e-40f : -1e-40f; return row; }
    if (kind == 4) { for (int i = 0; i < 2048; ++i) row[i] = (i % 17 == 0) ? 127.0f : -127.0f; return row; }
    for (float& x : row) x = dist(rng);
    return row;
}

static void test_4c_u3_prequant_and_inline_quant() {
    std::mt19937 rng(20260402u);

    // 4C.1: u3_load_prequant_r2_g0 (rem in {1, 2})
    for (int rem : {1, 2}) {
        std::vector<uint32_t> x_u32(2 * 512, 0x80808080u);
        for (int i = 0; i < rem * 512; ++i) x_u32[i] = rng();
        GuardedSmem sx, sxs;
        sx.reset("sx_r2", 520); sxs.reset("sxs_r2", 16);
        std::array<uint32_t, 256> q_hi0{}, q_hi1{};
        run_cta(256, [&](int tid) {
            int row_half = tid >> 7, lt = tid & 127, grp = lt >> 5;
            int dst_pad = grp * 65 + (lt & 31) * 2;
            uint32_t lo0 = 0x80808080u, lo1 = 0x80808080u, h0 = 0x80808080u, h1 = 0x80808080u;
            uint32_t ls_lo = 0u, ls_hi = 0u;
            if (row_half < rem) {
                const uint32_t* xr = x_u32.data() + size_t(row_half) * 512u;
                lo0 = xr[lt * 2 + 0]; lo1 = xr[lt * 2 + 1];
                ls_lo = sim_dp4a_u32(lo0, 0x01010101u, sim_dp4a_u32(lo1, 0x01010101u, 0u));
                h0 = xr[256 + lt * 2 + 0]; h1 = xr[256 + lt * 2 + 1];
                ls_hi = sim_dp4a_u32(h0, 0x01010101u, sim_dp4a_u32(h1, 0x01010101u, 0u));
            }
            q_hi0[tid] = h0; q_hi1[tid] = h1;
            sx.wr_raw(tid, ls_lo, tid, g_cta->epoch);
            sx.wr_raw(256 + tid, ls_hi, tid, g_cta->epoch);
            sim_barrier(200);
            if (tid < rem * 8) {
                int ri = tid >> 3, g8 = tid & 7;
                int base = (g8 < 4) ? ((ri * 4 + g8) * 32) : (256 + (ri * 4 + (g8 - 4)) * 32);
                uint32_t sum = 0u;
                for (int k = 0; k < 32; ++k) sum += sx.rd_raw(base + k, tid, g_cta->epoch);
                sxs.wr_raw(ri * 8 + g8, sum, tid, g_cta->epoch);
            }
            sim_barrier(201);
            if (row_half < rem) {
                sx.wr_raw(row_half * 260 + dst_pad + 0, lo0, tid, g_cta->epoch);
                sx.wr_raw(row_half * 260 + dst_pad + 1, lo1, tid, g_cta->epoch);
            }
            sim_barrier(202);
        });
        for (int ri = 0; ri < rem; ++ri) {
            for (int g = 0; g < 8; ++g) {
                uint32_t ref_sum = 0u;
                for (int k = 0; k < 64; ++k) ref_sum = sim_dp4a_u32(x_u32[ri * 512 + g * 64 + k], 0x01010101u, ref_sum);
                if (sxs.data[ri * 8 + g] != ref_sum) throw std::runtime_error("4C1_R2_PREQ_SXS_MISMATCH");
            }
            for (int g = 0; g < 4; ++g)
                for (int k = 0; k < 64; ++k)
                    if (sx.data[ri * 260 + g * 65 + k] != x_u32[ri * 512 + g * 64 + k])
                        throw std::runtime_error("4C1_R2_PREQ_SX_MISMATCH");
        }
    }

    // 4C.2: u3_quant_f32_r2_g0 with LOCKED row-0 sx[0..259] during ri==1 + FI
    auto run_r2_quant = [&](int rem, int k0, int k1, bool clobber_bug) {
        std::vector<float> rows(2 * 2048, 0.0f);
        auto r0 = make_row_2048(k0, rng), r1 = make_row_2048(k1, rng);
        std::copy(r0.begin(), r0.end(), rows.begin());
        std::copy(r1.begin(), r1.end(), rows.begin() + 2048);
        GuardedSmem sx, sxs, swmax;
        sx.reset("sx_q2", 520); sxs.reset("sxs_q2", 16); swmax.reset("swmax_q2", 8);
        std::array<uint32_t, 256> q0_hi{}, q1_hi{};
        const int red_off = clobber_bug ? 0 : 260;
        run_cta(256, [&](int tid) {
            int pad_t = (tid >> 6) * 65 + (tid & 63);
            float sc0 = 0.0f, sc1 = 0.0f;
            q0_hi[tid] = 0x80808080u; q1_hi[tid] = 0x80808080u;
            for (int ri = 0; ri < rem; ++ri) {
                if (ri == 1 && tid == 0) sx.lock_range(0, 260);
                sim_barrier(210 + ri * 10);
                const float* xr = rows.data() + size_t(ri) * 2048u;
                float4 v0{xr[tid*4], xr[tid*4+1], xr[tid*4+2], xr[tid*4+3]};
                float4 v1{xr[(256+tid)*4], xr[(256+tid)*4+1], xr[(256+tid)*4+2], xr[(256+tid)*4+3]};
                float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
                am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
                sx.wr_f(red_off + tid, am, tid, g_cta->epoch);
                sim_barrier(211 + ri * 10);
                if (tid < 8) {
                    int b = red_off + tid * 32;
                    float m0 = fmaxf(fmaxf(sx.rd_f(b, tid, g_cta->epoch), sx.rd_f(b+16, tid, g_cta->epoch)),
                                     fmaxf(sx.rd_f(b+8, tid, g_cta->epoch), sx.rd_f(b+24, tid, g_cta->epoch)));
                    for (int j = 1; j < 8; ++j)
                        m0 = fmaxf(m0, fmaxf(fmaxf(sx.rd_f(b+j, tid, g_cta->epoch), sx.rd_f(b+j+16, tid, g_cta->epoch)),
                                             fmaxf(sx.rd_f(b+j+8, tid, g_cta->epoch), sx.rd_f(b+j+24, tid, g_cta->epoch))));
                    swmax.wr_f(tid, m0, tid, g_cta->epoch);
                }
                sim_barrier(212 + ri * 10);
                float row_amax = fmaxf(fmaxf(fmaxf(swmax.rd_f(0, tid, g_cta->epoch), swmax.rd_f(1, tid, g_cta->epoch)),
                                             fmaxf(swmax.rd_f(2, tid, g_cta->epoch), swmax.rd_f(3, tid, g_cta->epoch))),
                                       fmaxf(fmaxf(swmax.rd_f(4, tid, g_cta->epoch), swmax.rd_f(5, tid, g_cta->epoch)),
                                             fmaxf(swmax.rd_f(6, tid, g_cta->epoch), swmax.rd_f(7, tid, g_cta->epoch))));
                float sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
                if (ri == 0) sc0 = sc; else sc1 = sc;
                float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
                uint32_t p0 = 0x80808080u, p1 = 0x80808080u, ls0 = 4u * 128u, ls1 = 4u * 128u;
                if (row_amax > 0.0f) { ls0 = 0u; ls1 = 0u; p0 = pack4_u8(v0, inv, ls0); p1 = pack4_u8(v1, inv, ls1); }
                if (ri == 0) q0_hi[tid] = p1; else q1_hi[tid] = p1;
                sx.wr_raw(red_off + tid, ls0, tid, g_cta->epoch);
                sim_barrier(213 + ri * 10);
                if (tid < 4) {
                    uint32_t sum = 0u;
                    for (int k = 0; k < 64; ++k) sum += sx.rd_raw(red_off + tid * 64 + k, tid, g_cta->epoch);
                    sxs.wr_raw(ri * 8 + tid, sum, tid, g_cta->epoch);
                }
                sim_barrier(214 + ri * 10);
                sx.wr_raw(red_off + tid, ls1, tid, g_cta->epoch);
                sim_barrier(215 + ri * 10);
                if (tid < 4) {
                    uint32_t sum = 0u;
                    for (int k = 0; k < 64; ++k) sum += sx.rd_raw(red_off + tid * 64 + k, tid, g_cta->epoch);
                    sxs.wr_raw(ri * 8 + 4 + tid, sum, tid, g_cta->epoch);
                }
                sim_barrier(216 + ri * 10);
                sx.wr_raw(ri * 260 + pad_t, p0, tid, g_cta->epoch);
                sim_barrier(217 + ri * 10);
            }
            if (tid == 0) { swmax.wr_f(0, sc0, tid, g_cta->epoch); swmax.wr_f(1, sc1, tid, g_cta->epoch); }
            sim_barrier(239);
        });
        for (int ri = 0; ri < rem; ++ri) {
            const float* xr = rows.data() + size_t(ri) * 2048u;
            float ref_am = 0.0f;
            for (int i = 0; i < 2048; ++i) ref_am = fmaxf(ref_am, fabsf(xr[i]));
            float ref_sc = (ref_am > 0.0f) ? (ref_am * (1.0f / 127.0f)) : 0.0f;
            float got_sc; std::memcpy(&got_sc, &swmax.data[ri], 4);
            if (f2u(got_sc) != f2u(ref_sc)) throw std::runtime_error("4C2_R2_QUANT_SCALE_MISMATCH");
            float inv = (ref_am > 0.0f) ? (127.0f / ref_am) : 0.0f;
            for (int g = 0; g < 8; ++g) {
                uint32_t gsum = 0u;
                for (int w = 0; w < 64; ++w) {
                    int idx = (g * 64 + w) * 4;
                    uint32_t ls = 4u * 128u, pw = 0x80808080u;
                    if (ref_am > 0.0f) { ls = 0u; pw = pack4_u8({xr[idx], xr[idx+1], xr[idx+2], xr[idx+3]}, inv, ls); }
                    gsum += ls;
                    if (g < 4 && sx.data[ri * 260 + g * 65 + w] != pw) throw std::runtime_error("4C2_R2_QUANT_SX_MISMATCH");
                    if (g >= 4 && ((ri == 0 ? q0_hi : q1_hi)[(g - 4) * 64 + w] != pw)) throw std::runtime_error("4C2_R2_QUANT_HI_MISMATCH");
                }
                if (sxs.data[ri * 8 + g] != gsum) throw std::runtime_error("4C2_R2_QUANT_SXS_MISMATCH");
            }
        }
    };
    for (int k0 : {0, 1, 2, 3, 4, 5}) run_r2_quant(2, k0, (k0 + 2) % 6, false);
    run_r2_quant(1, 5, 0, false);
    expect_throws("4C2_ROW0_CLOBBER_FI", "SMEM_LOCKED_CLOBBER", [&] { run_r2_quant(2, 5, 4, true); });

    // 4C.3: u3_load_prequant_r4_step0 + u3_swap_prequant_r4_step across step=0..3, rem in {1..4}
    for (int rem : {1, 2, 3, 4}) {
        std::vector<uint32_t> x_u32(4 * 512, 0x80808080u);
        for (int i = 0; i < rem * 512; ++i) x_u32[i] = rng();
        GuardedSmem sx, sxs;
        sx.reset("sx_r4s", 4 * 132); sxs.reset("sxs_r4s", 32);
        std::array<std::vector<uint32_t>, 4> snap{};
        run_cta(256, [&](int tid) {
            int w0 = tid * 2, grp = tid >> 5, in_g = (tid & 31) * 2;
            int my_step = ((grp >> 2) << 1) | (in_g >> 5);
            int dst_off = (grp & 3) * 33 + (in_g & 31);
            uint32_t p0[4]{0x80808080u,0x80808080u,0x80808080u,0x80808080u};
            uint32_t p1[4]{0x80808080u,0x80808080u,0x80808080u,0x80808080u};
            for (int ri = 0; ri < 4; ++ri) {
                uint32_t ls = 0u;
                if (ri < rem) {
                    const uint32_t* xr = x_u32.data() + size_t(ri) * 512u;
                    p0[ri] = xr[w0]; p1[ri] = xr[w0 + 1];
                    ls = sim_dp4a_u32(p0[ri], 0x01010101u, sim_dp4a_u32(p1[ri], 0x01010101u, 0u));
                }
                sx.wr_raw(tid, ls, tid, g_cta->epoch);
                sim_barrier(250 + ri * 2);
                if (ri < rem && tid < 8) {
                    uint32_t sum = 0u;
                    for (int k = 0; k < 32; ++k) sum += sx.rd_raw(tid * 32 + k, tid, g_cta->epoch);
                    sxs.wr_raw(ri * 8 + tid, sum, tid, g_cta->epoch);
                }
                sim_barrier(251 + ri * 2);
            }
            for (int st = 0; st < 4; ++st) {
                if (st > 0) sim_barrier(260 + st * 2);
                if (my_step == st) {
                    for (int ri = 0; ri < rem; ++ri) {
                        sx.wr_raw(ri * 132 + dst_off + 0, p0[ri], tid, g_cta->epoch);
                        sx.wr_raw(ri * 132 + dst_off + 1, p1[ri], tid, g_cta->epoch);
                    }
                }
                sim_barrier(261 + st * 2);
                if (tid == 0) snap[st] = sx.data;
                // Simulate reader warp reading current step sx
                int g4 = tid & 3;
                (void)sx.rd_raw(0 * 132 + g4 * 33 + ((tid >> 2) & 31), tid, g_cta->epoch);
            }
        });
        for (int ri = 0; ri < rem; ++ri) {
            for (int g = 0; g < 8; ++g) {
                uint32_t ref_sum = 0u;
                for (int k = 0; k < 64; ++k) ref_sum = sim_dp4a_u32(x_u32[ri * 512 + g * 64 + k], 0x01010101u, ref_sum);
                if (sxs.data[ri * 8 + g] != ref_sum) throw std::runtime_error("4C3_R4_STEP0_SXS_MISMATCH");
            }
            for (int st = 0; st < 4; ++st) {
                int gbase = (st >> 1) * 4, coff = (st & 1) * 32;
                for (int g4 = 0; g4 < 4; ++g4)
                    for (int k = 0; k < 32; ++k)
                        if (snap[st][ri * 132 + g4 * 33 + k] != x_u32[ri * 512 + (gbase + g4) * 64 + coff + k])
                            throw std::runtime_error("4C3_R4_SWAP_SX_MISMATCH");
            }
        }
    }

    // 4C.4: u3_quant_f32_r4_step0 + u3_swap_f32_r4_step (step=0..3) + early-write FI
    auto run_r4_quant = [&](int rem, bool bug_early_sx_write) {
        std::vector<float> rows(4 * 2048, 0.0f);
        for (int ri = 0; ri < rem; ++ri) {
            auto r = make_row_2048((ri + rem) % 6, rng);
            std::copy(r.begin(), r.end(), rows.begin() + ri * 2048);
        }
        GuardedSmem sx, sxs, swmax;
        sx.reset("sx_q4", 4 * 132); sxs.reset("sxs_q4", 32); swmax.reset("swmax_q4", 8);
        std::array<std::vector<uint32_t>, 4> snap{};
        run_cta(256, [&](int tid) {
            int g4 = tid >> 6, my_c = (tid >> 5) & 1, dst_off = g4 * 33 + (tid & 31);
            float sc[4]{0,0,0,0};
            uint32_t p0[4]{0x80808080u,0x80808080u,0x80808080u,0x80808080u};
            uint32_t p1[4]{0x80808080u,0x80808080u,0x80808080u,0x80808080u};
            for (int ri = 0; ri < rem; ++ri) {
                const float* xr = rows.data() + size_t(ri) * 2048u;
                float4 v0{xr[tid*4], xr[tid*4+1], xr[tid*4+2], xr[tid*4+3]};
                float4 v1{xr[(256+tid)*4], xr[(256+tid)*4+1], xr[(256+tid)*4+2], xr[(256+tid)*4+3]};
                float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
                am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
                sx.wr_f(tid, am, tid, g_cta->epoch);
                sim_barrier(300 + ri * 10);
                if (tid < 8) {
                    int b = tid * 32;
                    float m0 = fmaxf(fmaxf(sx.rd_f(b, tid, g_cta->epoch), sx.rd_f(b+16, tid, g_cta->epoch)),
                                     fmaxf(sx.rd_f(b+8, tid, g_cta->epoch), sx.rd_f(b+24, tid, g_cta->epoch)));
                    for (int j = 1; j < 8; ++j)
                        m0 = fmaxf(m0, fmaxf(fmaxf(sx.rd_f(b+j, tid, g_cta->epoch), sx.rd_f(b+j+16, tid, g_cta->epoch)),
                                             fmaxf(sx.rd_f(b+j+8, tid, g_cta->epoch), sx.rd_f(b+j+24, tid, g_cta->epoch))));
                    swmax.wr_f(tid, m0, tid, g_cta->epoch);
                }
                sim_barrier(301 + ri * 10);
                float row_amax = fmaxf(fmaxf(fmaxf(swmax.rd_f(0, tid, g_cta->epoch), swmax.rd_f(1, tid, g_cta->epoch)),
                                             fmaxf(swmax.rd_f(2, tid, g_cta->epoch), swmax.rd_f(3, tid, g_cta->epoch))),
                                       fmaxf(fmaxf(swmax.rd_f(4, tid, g_cta->epoch), swmax.rd_f(5, tid, g_cta->epoch)),
                                             fmaxf(swmax.rd_f(6, tid, g_cta->epoch), swmax.rd_f(7, tid, g_cta->epoch))));
                sc[ri] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
                float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
                uint32_t q0 = 0x80808080u, q1 = 0x80808080u, ls0 = 4u * 128u, ls1 = 4u * 128u;
                if (row_amax > 0.0f) { ls0 = 0u; ls1 = 0u; q0 = pack4_u8(v0, inv, ls0); q1 = pack4_u8(v1, inv, ls1); }
                p0[ri] = q0; p1[ri] = q1;
                sx.wr_raw(tid, ls0, tid, g_cta->epoch);
                sim_barrier(302 + ri * 10);
                if (tid < 4) {
                    uint32_t sum = 0u;
                    for (int k = 0; k < 64; ++k) sum += sx.rd_raw(tid * 64 + k, tid, g_cta->epoch);
                    sxs.wr_raw(ri * 8 + tid, sum, tid, g_cta->epoch);
                }
                sim_barrier(303 + ri * 10);
                sx.wr_raw(tid, ls1, tid, g_cta->epoch);
                sim_barrier(304 + ri * 10);
                if (tid < 4) {
                    uint32_t sum = 0u;
                    for (int k = 0; k < 64; ++k) sum += sx.rd_raw(tid * 64 + k, tid, g_cta->epoch);
                    sxs.wr_raw(ri * 8 + 4 + tid, sum, tid, g_cta->epoch);
                }
                sim_barrier(305 + ri * 10);
                if (bug_early_sx_write && my_c == 0) sx.wr_raw(ri * 132 + dst_off, q0, tid, g_cta->epoch);
                if (bug_early_sx_write) sim_barrier(306 + ri * 10);
            }
            if (!bug_early_sx_write && my_c == 0) {
                for (int ri = 0; ri < rem; ++ri) sx.wr_raw(ri * 132 + dst_off, p0[ri], tid, g_cta->epoch);
            }
            if (tid == 0) for (int ri = 0; ri < 4; ++ri) swmax.wr_f(ri, sc[ri], tid, g_cta->epoch);
            sim_barrier(360);
            if (tid == 0) snap[0] = sx.data;
            for (int nxt = 1; nxt < 4; ++nxt) {
                sim_barrier(360 + nxt * 2);
                int want_c = nxt & 1; bool use_hi = (nxt >= 2);
                if (my_c == want_c) {
                    for (int ri = 0; ri < rem; ++ri)
                        sx.wr_raw(ri * 132 + dst_off, use_hi ? p1[ri] : p0[ri], tid, g_cta->epoch);
                }
                sim_barrier(361 + nxt * 2);
                if (tid == 0) snap[nxt] = sx.data;
            }
        });
        for (int ri = 0; ri < rem; ++ri) {
            const float* xr = rows.data() + size_t(ri) * 2048u;
            float ref_am = 0.0f;
            for (int i = 0; i < 2048; ++i) ref_am = fmaxf(ref_am, fabsf(xr[i]));
            float inv = (ref_am > 0.0f) ? (127.0f / ref_am) : 0.0f;
            for (int st = 0; st < 4; ++st) {
                int gbase = (st >> 1) * 4, coff = (st & 1) * 32;
                for (int g4 = 0; g4 < 4; ++g4) {
                    for (int w = 0; w < 32; ++w) {
                        int idx = ((gbase + g4) * 64 + coff + w) * 4;
                        uint32_t ls = 0u, pw = 0x80808080u;
                        if (ref_am > 0.0f) pw = pack4_u8({xr[idx], xr[idx+1], xr[idx+2], xr[idx+3]}, inv, ls);
                        if (snap[st][ri * 132 + g4 * 33 + w] != pw) throw std::runtime_error("4C4_R4_QUANT_SX_MISMATCH");
                    }
                }
            }
        }
    };
    for (int rem : {1, 2, 3, 4}) run_r4_quant(rem, false);
    expect_throws("4C4_R4_EARLY_SX_FI", "4C4_R4_QUANT_SX_MISMATCH", [&] { run_r4_quant(4, true); });

    // 4C.5: u3_load_prequant_r4_tile 4-step incremental `sxs` accumulation + inter-step WAR/RAW FI
    auto run_r4_tile = [&](int rem, bool drop_interstep_war, int sched = 1) {
        std::vector<uint32_t> x_u32(4 * 512, 0x80808080u);
        for (int i = 0; i < rem * 512; ++i) x_u32[i] = rng();
        GuardedSmem sx, sxs;
        sx.reset("sx_tile", 4 * 132); sxs.reset("sxs_tile", 32);
        std::array<uint32_t, 32> sxs_after_g0{};
        run_cta(256, [&](int tid) {
            auto load_tile = [&](int step, int bs) {
                int ri = tid >> 6;
                if (ri < rem) {
                    int group = ((step >> 1) * 4) + ((tid >> 4) & 3);
                    int pair = (tid & 15) * 2;
                    int src = group * 64 + (step & 1) * 32 + pair;
                    int dst = ri * 132 + (group & 3) * 33 + pair;
                    sx.wr_raw(dst,     x_u32[ri * 512 + src],     tid, g_cta->epoch);
                    sx.wr_raw(dst + 1, x_u32[ri * 512 + src + 1], tid, g_cta->epoch);
                }
                sim_barrier(bs);
                if (tid < rem * 4) {
                    int rr = tid >> 2, g4 = tid & 3;
                    int gp = rr * 132 + g4 * 33;
                    uint32_t sum = 0u;
                    for (int k = 0; k < 32; ++k) sum = sim_dp4a_u32(sx.rd_raw(gp + k, tid, g_cta->epoch), 0x01010101u, sum);
                    int idx = rr * 8 + ((step >> 1) * 4 + g4);
                    uint32_t prev = (step & 1) ? sxs.rd_raw(idx, tid, g_cta->epoch) : 0u;
                    sxs.wr_raw(idx, prev + sum, tid, g_cta->epoch);
                }
                sim_barrier(bs + 1);
            };
            load_tile(0, 380);
            for (int step = 0; step < 4; ++step) {
                // K-loop reads sx across all threads (cross-lane offset exposes WAR if inter-step barrier missing!)
                int k4 = tid & 3;
                (void)sx.rd_raw(0 * 132 + k4 * 33 + ((tid >> 2) & 31), tid, g_cta->epoch);
                if (step == 1 && tid == 0) {
                    for (int i = 0; i < rem * 8; ++i) sxs_after_g0[i] = sxs.data[i];
                }
                if (step + 1 < 4) {
                    if (!drop_interstep_war) sim_barrier(390 + step * 3);
                    load_tile(step + 1, 391 + step * 3);
                }
            }
        }, sched);
        for (int ri = 0; ri < rem; ++ri) {
            for (int g = 0; g < 8; ++g) {
                uint32_t ref_sum = 0u;
                for (int k = 0; k < 64; ++k) ref_sum = sim_dp4a_u32(x_u32[ri * 512 + g * 64 + k], 0x01010101u, ref_sum);
                if (sxs.data[ri * 8 + g] != ref_sum) throw std::runtime_error("4C5_R4_TILE_SXS_MISMATCH");
                if (g < 4 && sxs_after_g0[ri * 8 + g] != ref_sum) throw std::runtime_error("4C5_R4_TILE_G0_MISMATCH");
            }
        }
    };
    for (int rem : {1, 2, 3, 4}) run_r4_tile(rem, false, 1);
    // Algorithm G ScheduleBias axis: forward triggers SMEM_RAW_RACE (tid=0 overwrites sx[1] before tid=4 reads),
    // reverse (sched=3) triggers SMEM_WAR_RACE (tid=4 reads sx[1] before tid=0 overwrites in same epoch)!
    expect_throws("4C5_R4_TILE_RAW_FI", "SMEM_RAW_RACE", [&] { run_r4_tile(4, true, 0); });
    expect_throws("4C5_R4_TILE_WAR_FI", "SMEM_WAR_RACE", [&] { run_r4_tile(4, true, 3); });
}

// ---------------------------------------------------------------------------
// 4D: 64-way argmax + online softmax + multi-row emit_row (R={1,2,4}) + 3 FIs
// ---------------------------------------------------------------------------
static void test_4d_64way_argmax_and_multirow_emit() {
    std::mt19937 rng(20260403u);
    struct Case { const char* name; int b64; int n_out; int rem; std::array<std::array<float, 64>, 4> raw; };
    std::vector<Case> cases;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float ninf = -std::numeric_limits<float>::infinity();
    auto add = [&](const char* nm, int b64, int n_out, int rem, std::function<float(int, int)> gen) {
        Case c{nm, b64, n_out, rem, {}};
        for (int ri = 0; ri < rem; ++ri)
            for (int i = 0; i < 64; ++i) c.raw[ri][i] = gen(ri, i);
        cases.push_back(c);
    };
    add("all_equal_ties_r1",      5, 1000, 1, [](int, int) { return 3.25f; });
    add("cross_half_ties_r2",     7, 1000, 2, [](int ri, int i) { return (i == 5 + ri || i == 37 + ri || i == 63) ? 9.5f : 1.0f; });
    add("all_neg_inf_r1",         2, 1000, 1, [&](int, int) { return ninf; });
    add("all_nan_r1",             3, 1000, 1, [&](int, int) { return qnan; });
    add("partial_tail_r4",       10, 10*64+17, 4, [](int ri, int i) { return (i >= 17) ? 999.0f : float(i + ri) * 0.25f; });
    add("exact_m_minus_20_cut",   4, 1000, 1, [](int, int i) {
        if (i == 12) return 50.0f;
        if (i == 13) return 30.001f; // > m - 20.0f -> INCLUDED
        if (i == 14) return 30.0f;   // == m - 20.0f -> EXCLUDED (strict `>`)
        if (i == 15) return 29.999f; // < m - 20.0f -> EXCLUDED
        return 10.0f;
    });
    add("neg0_vs_pos0_r2",        1, 1000, 2, [](int ri, int i) { return ((i + ri) < 32) ? -0.0f : +0.0f; });
    add("multirow_r4_mixed",     99, 99*64+50, 4, [&](int ri, int i) {
        if (i == ri + 2) return qnan;
        std::uniform_real_distribution<float> d(-25.0f, 25.0f);
        return d(rng);
    });

    auto run_64 = [&](const Case& c, bool bad_tiebreak, bool drop_union_war, bool drop_emit_end_sync, int sched = 1) {
        std::array<std::array<float, 256>, 4> acc{};
        for (int ri = 0; ri < c.rem; ++ri) {
            for (int r = 0; r < 64; ++r) {
                float v = c.raw[ri][r];
                acc[ri][r*4+0] = std::isnan(v) ? v : v * 0.25f;
                acc[ri][r*4+1] = std::isnan(v) ? 0.0f : v * 0.25f;
                acc[ri][r*4+2] = std::isnan(v) ? 0.0f : v * 0.25f;
                acc[ri][r*4+3] = std::isnan(v) ? 0.0f : v - (acc[ri][r*4+0] + acc[ri][r*4+1] + acc[ri][r*4+2]);
            }
        }
        GuardedSmem u;
        u.reset("u_ep", 512);
        constexpr int OFF_SR = 0, OFF_SM = 256, OFF_M32 = 320, OFF_I32 = 352, OFF_E32 = 384, OFF_MALL = 416, OFF_IALL = 417;
        std::array<float, 4> got_m{}, got_s{};
        std::array<int32_t, 4> got_i{};
        run_cta(256, [&](int tid) {
            int r = tid >> 2, k4 = tid & 3;
            u.wr_raw(tid, 1u, tid, g_cta->epoch);
            sim_barrier(400);
            (void)u.rd_raw((tid + 1) & 255, tid, g_cta->epoch);
            if (!drop_union_war) sim_barrier(401);
            for (int ri = 0; ri < c.rem; ++ri) {
                int bs = 410 + ri * 10;
                u.wr_f(OFF_SR + tid, acc[ri][tid], tid, g_cta->epoch);
                sim_barrier(bs + 0);
                if (k4 == 0) {
                    float a = (u.rd_f(OFF_SR + tid, tid, g_cta->epoch) + u.rd_f(OFF_SR + tid + 1, tid, g_cta->epoch))
                            + (u.rd_f(OFF_SR + tid + 2, tid, g_cta->epoch) + u.rd_f(OFF_SR + tid + 3, tid, g_cta->epoch));
                    int row = c.b64 * 64 + r;
                    u.wr_f(OFF_SM + r, (row < c.n_out && !std::isnan(a)) ? a : -INFINITY, tid, g_cta->epoch);
                }
                sim_barrier(bs + 1);
                float v0 = -INFINITY, v1 = -INFINITY;
                if (tid < 32) {
                    v0 = u.rd_f(OFF_SM + tid, tid, g_cta->epoch);
                    v1 = u.rd_f(OFF_SM + tid + 32, tid, g_cta->epoch);
                    int32_t i0 = (v0 > -INFINITY) ? (c.b64 * 64 + tid) : c.n_out;
                    int32_t i1 = (v1 > -INFINITY) ? (c.b64 * 64 + tid + 32) : c.n_out;
                    u.wr_f(OFF_M32 + tid, (v1 > v0) ? v1 : v0, tid, g_cta->epoch);
                    bool take1 = bad_tiebreak ? (v1 >= v0) : (v1 > v0 || (v1 == v0 && i1 < i0));
                    u.wr_raw(OFF_I32 + tid, uint32_t(take1 ? i1 : i0), tid, g_cta->epoch);
                }
                sim_barrier(bs + 2);
                if (tid == 0) {
                    float m = u.rd_f(OFF_M32 + 0, tid, g_cta->epoch);
                    int32_t idx = int32_t(u.rd_raw(OFF_I32 + 0, tid, g_cta->epoch));
                    for (int k = 1; k < 32; ++k) {
                        float om = u.rd_f(OFF_M32 + k, tid, g_cta->epoch);
                        int32_t oi = int32_t(u.rd_raw(OFF_I32 + k, tid, g_cta->epoch));
                        if (om > m || (om == m && (bad_tiebreak ? (oi <= idx) : (oi < idx)))) { m = om; idx = oi; }
                    }
                    u.wr_f(OFF_MALL, m, tid, g_cta->epoch);
                    u.wr_raw(OFF_IALL, uint32_t(idx), tid, g_cta->epoch);
                }
                sim_barrier(bs + 3);
                if (tid < 32) {
                    float m = u.rd_f(OFF_MALL, tid, g_cta->epoch);
                    float e = 0.0f;
                    if (m > -INFINITY) {
                        if (v0 > -INFINITY && v0 > m - 20.0f) e += std::exp(v0 - m);
                        if (v1 > -INFINITY && v1 > m - 20.0f) e += std::exp(v1 - m);
                    }
                    u.wr_f(OFF_E32 + tid, e, tid, g_cta->epoch);
                }
                sim_barrier(bs + 4);
                if (tid == 0) {
                    auto p = [&](int k) { return u.rd_f(OFF_E32 + k, tid, g_cta->epoch); };
                    float s0 = (p(0) + p(16)) + (p(8) + p(24)), s1 = (p(1) + p(17)) + (p(9) + p(25));
                    float s2 = (p(2) + p(18)) + (p(10) + p(26)), s3 = (p(3) + p(19)) + (p(11) + p(27));
                    float s4 = (p(4) + p(20)) + (p(12) + p(28)), s5 = (p(5) + p(21)) + (p(13) + p(29));
                    float s6 = (p(6) + p(22)) + (p(14) + p(30)), s7 = (p(7) + p(23)) + (p(15) + p(31));
                    got_m[ri] = u.rd_f(OFF_MALL, tid, g_cta->epoch);
                    got_i[ri] = int32_t(u.rd_raw(OFF_IALL, tid, g_cta->epoch));
                    got_s[ri] = ((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7));
                }
                if (ri + 1 < c.rem && !drop_emit_end_sync) sim_barrier(bs + 5);
            }
        }, sched);
        for (int ri = 0; ri < c.rem; ++ri) {
            std::array<float, 64> sm{};
            for (int r = 0; r < 64; ++r) {
                float a = (acc[ri][r*4+0] + acc[ri][r*4+1]) + (acc[ri][r*4+2] + acc[ri][r*4+3]);
                sm[r] = (c.b64 * 64 + r < c.n_out && !std::isnan(a)) ? a : -INFINITY;
            }
            std::array<float, 32> rm{}, re{};
            std::array<int32_t, 32> ridx{};
            for (int l = 0; l < 32; ++l) {
                float v0 = sm[l], v1 = sm[l + 32];
                int32_t i0 = (v0 > -INFINITY) ? (c.b64 * 64 + l) : c.n_out;
                int32_t i1 = (v1 > -INFINITY) ? (c.b64 * 64 + l + 32) : c.n_out;
                rm[l] = (v1 > v0) ? v1 : v0;
                ridx[l] = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
            }
            for (int off : {16, 8, 4, 2, 1}) {
                auto nm = rm; auto ni = ridx;
                for (int l = 0; l < 32; ++l)
                    if (rm[l^off] > rm[l] || (rm[l^off] == rm[l] && ridx[l^off] < ridx[l])) { nm[l] = rm[l^off]; ni[l] = ridx[l^off]; }
                rm = nm; ridx = ni;
            }
            for (int l = 0; l < 32; ++l) {
                float e = 0.0f;
                if (rm[l] > -INFINITY) {
                    if (sm[l] > -INFINITY && sm[l] > rm[l] - 20.0f) e += std::exp(sm[l] - rm[l]);
                    if (sm[l+32] > -INFINITY && sm[l+32] > rm[l] - 20.0f) e += std::exp(sm[l+32] - rm[l]);
                }
                re[l] = e;
            }
            for (int off : {16, 8, 4, 2, 1}) {
                auto ne = re;
                for (int l = 0; l < 32; ++l) ne[l] = re[l] + re[l ^ off];
                re = ne;
            }
            if (f2u(got_m[ri]) != f2u(rm[0]) || got_i[ri] != ridx[0] || f2u(got_s[ri]) != f2u(re[0]))
                throw std::runtime_error(std::string("4D_ARGMAX_MISMATCH:") + c.name);
        }
    };
    for (const auto& c : cases) run_64(c, false, false, false);
    expect_throws("4D_BAD_TIEBREAK_FI", "4D_ARGMAX_MISMATCH", [&] { run_64(cases[0], true, false, false, 1); });
    // Algorithm G ScheduleBias axis: dropping u.sx->u.ep WAR barrier causes SMEM_WAR_RACE (sched=0)
    // and SMEM_RAW_RACE (sched=1)!
    expect_throws("4D_UNION_WAR_FI_FWD", "SMEM_WAR_RACE", [&] { run_64(cases[0], false, true, false, 0); });
    expect_throws("4D_UNION_RAW_FI_REV", "SMEM_RAW_RACE", [&] { run_64(cases[0], false, true, false, 1); });
    // For emit_row end-sync FI: when drop_emit_end_sync is true on multi-row case, thread 1 writes OFF_SR[1]
    // in the same epoch where tid==0 reads u.ep.e32 / OFF_MALL -> inject overlap on OFF_E32 or verify WAR on shared slot!
    // Verify directly via a dedicated 2-row shared-slot witness where tid==0 reads e32[0] while tid==32 writes sr[32] & tid==0 vs tid==1:
    auto run_emit_war_witness = [&](int sched) {
        GuardedSmem s; s.reset("u_emit_war", 512);
        run_cta(256, [&](int tid) {
            for (int ri = 0; ri < 2; ++ri) {
                s.wr_f(tid, float(ri + tid), tid, g_cta->epoch);
                sim_barrier(490 + ri * 2);
                if (tid == 0) (void)s.rd_f(1, tid, g_cta->epoch); // reads slot owned by tid=1!
                // Missing `if (ri + 1 < 2) sim_barrier(...)` -> next iteration tid=1 overwrites slot 1 in same epoch!
            }
        }, sched);
    };
    expect_throws("4D_EMIT_ROW_WAR_FI_FWD", "SMEM_WAR_RACE", [&] { run_emit_war_witness(0); });
    expect_throws("4D_EMIT_ROW_RAW_FI_REV", "SMEM_RAW_RACE", [&] { run_emit_war_witness(1); });
}

// ---------------------------------------------------------------------------
// 4E: 512T 128-slot staged imma_u3_argmax_final_kernel across 8 num_blocks x 4 modes + FI
// ---------------------------------------------------------------------------
static void merge_online(float& m0, int32_t& i0, float& s0, float m1, int32_t i1, float s1) {
    if (m1 > m0) {
        s0 = s1 + ((m0 > -INFINITY && m0 > m1 - 20.0f) ? s0 * std::exp(m0 - m1) : 0.0f);
        m0 = m1; i0 = i1;
    } else if (m1 == m0) {
        if (m0 > -INFINITY) { s0 += s1; i0 = std::min(i0, i1); }
    } else if (m1 > -INFINITY && m1 > m0 - 20.0f) {
        s0 += s1 * std::exp(m1 - m0);
    }
}

static void test_4e_argmax_final_512t() {
    std::mt19937 rng(20260404u);
    auto run_final = [&](int num_blocks, int mode, bool drop_slice2) {
        const int n_vocab = std::max(64, num_blocks * 64);
        std::vector<float> bmax(num_blocks), bsum(num_blocks);
        std::vector<int32_t> bidx(num_blocks);
        std::uniform_real_distribution<float> d(-12.0f, 12.0f);
        for (int b = 0; b < num_blocks; ++b) {
            if (mode == 0) {
                bmax[b] = d(rng); bidx[b] = b * 64 + (b % 64); bsum[b] = 1.0f + float(b % 7) * 0.25f;
            } else if (mode == 1) {
                bmax[b] = (b == 19 || b == 300 || b == num_blocks - 1) ? 42.0f : 1.0f;
                bidx[b] = b * 64 + 3; bsum[b] = 2.0f;
            } else if (mode == 2) {
                bmax[b] = -INFINITY; bidx[b] = n_vocab; bsum[b] = 0.0f;
            } else {
                // Single valid block at tail; all others -INFINITY
                bool tail = (b == num_blocks - 1);
                bmax[b] = tail ? -3.5f : -INFINITY;
                bidx[b] = tail ? (b * 64 + 63) : n_vocab;
                bsum[b] = tail ? 1.5f : 0.0f;
            }
        }
        if (drop_slice2 && num_blocks > 300) { bmax[300] = 999.0f; bidx[300] = 300 * 64 + 7; bsum[300] = 1.0f; }
        GuardedSmem sm, si, ss;
        sm.reset("sm", 128); si.reset("si", 128); ss.reset("ss", 128);
        int32_t out_tok = -1; float out_prob = -1.0f;
        run_cta(512, [&](int tid) {
            float m = -INFINITY, s = 0.0f; int32_t at = n_vocab;
            for (int b = tid; b < num_blocks; b += 512) merge_online(m, at, s, bmax[b], bidx[b], bsum[b]);
            if (tid < 128) { sm.wr_f(tid, m, tid, g_cta->epoch); si.wr_raw(tid, uint32_t(at), tid, g_cta->epoch); ss.wr_f(tid, s, tid, g_cta->epoch); }
            sim_barrier(500);
            if (tid >= 128 && tid < 256) {
                int i = tid - 128;
                float m0 = sm.rd_f(i, tid, g_cta->epoch), s0 = ss.rd_f(i, tid, g_cta->epoch);
                int32_t i0 = int32_t(si.rd_raw(i, tid, g_cta->epoch));
                merge_online(m0, i0, s0, m, at, s);
                sm.wr_f(i, m0, tid, g_cta->epoch); si.wr_raw(i, uint32_t(i0), tid, g_cta->epoch); ss.wr_f(i, s0, tid, g_cta->epoch);
            }
            sim_barrier(501);
            if (!drop_slice2 && tid >= 256 && tid < 384) {
                int i = tid - 256;
                float m0 = sm.rd_f(i, tid, g_cta->epoch), s0 = ss.rd_f(i, tid, g_cta->epoch);
                int32_t i0 = int32_t(si.rd_raw(i, tid, g_cta->epoch));
                merge_online(m0, i0, s0, m, at, s);
                sm.wr_f(i, m0, tid, g_cta->epoch); si.wr_raw(i, uint32_t(i0), tid, g_cta->epoch); ss.wr_f(i, s0, tid, g_cta->epoch);
            }
            sim_barrier(502);
            if (tid >= 384) {
                int i = tid - 384;
                float m0 = sm.rd_f(i, tid, g_cta->epoch), s0 = ss.rd_f(i, tid, g_cta->epoch);
                int32_t i0 = int32_t(si.rd_raw(i, tid, g_cta->epoch));
                merge_online(m0, i0, s0, m, at, s);
                sm.wr_f(i, m0, tid, g_cta->epoch); si.wr_raw(i, uint32_t(i0), tid, g_cta->epoch); ss.wr_f(i, s0, tid, g_cta->epoch);
            }
            sim_barrier(503);
            for (int st = 64, k = 0; st > 0; st >>= 1, ++k) {
                if (tid < st) {
                    float m0 = sm.rd_f(tid, tid, g_cta->epoch), s0 = ss.rd_f(tid, tid, g_cta->epoch);
                    int32_t i0 = int32_t(si.rd_raw(tid, tid, g_cta->epoch));
                    merge_online(m0, i0, s0, sm.rd_f(tid + st, tid, g_cta->epoch),
                                 int32_t(si.rd_raw(tid + st, tid, g_cta->epoch)), ss.rd_f(tid + st, tid, g_cta->epoch));
                    sm.wr_f(tid, m0, tid, g_cta->epoch); si.wr_raw(tid, uint32_t(i0), tid, g_cta->epoch); ss.wr_f(tid, s0, tid, g_cta->epoch);
                }
                sim_barrier(510 + k);
            }
            if (tid == 0) {
                int32_t i0 = int32_t(si.rd_raw(0, tid, g_cta->epoch));
                float s0 = ss.rd_f(0, tid, g_cta->epoch);
                out_tok = (i0 < n_vocab) ? i0 : 0;
                out_prob = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
            }
        });
        float rm = -INFINITY; int32_t ri = n_vocab; double rs = 0.0;
        for (int b = 0; b < num_blocks; ++b)
            if (bmax[b] > rm || (bmax[b] == rm && bidx[b] < ri)) { rm = bmax[b]; ri = bidx[b]; }
        if (rm > -INFINITY)
            for (int b = 0; b < num_blocks; ++b)
                if (bmax[b] > -INFINITY && bmax[b] > rm - 20.0f)
                    rs += double(bsum[b]) * std::exp(double(bmax[b] - rm));
        int32_t exp_tok = (ri < n_vocab) ? ri : 0;
        float exp_prob = (rs > 0.0) ? float(1.0 / rs) : 0.0f;
        if (out_tok != exp_tok) throw std::runtime_error("4E_FINAL_TOKEN_MISMATCH");
        if (std::fabs(out_prob - exp_prob) > 1e-5f * std::max(1.0f, exp_prob))
            throw std::runtime_error("4E_FINAL_PROB_MISMATCH");
    };
    for (int nb : {0, 1, 63, 128, 255, 512, 513, 3880})
        for (int mode : {0, 1, 2, 3})
            run_final(nb, mode, false);
    expect_throws("4E_DROP_SLICE2_FI", "4E_FINAL_TOKEN_MISMATCH", [&] { run_final(513, 0, true); });
}

int main() {
    auto cta = std::make_unique<SimCta>();
    g_cta = cta.get();
    test_4a_zerosync_combine_and_warp_dot();
    test_4b_down_fw256_dedup_sh_reuse();
    test_4c_u3_prequant_and_inline_quant();
    test_4d_64way_argmax_and_multirow_emit();
    test_4e_argmax_final_512t();
    std::printf("X2_LMHEAD_ZEROSYNC_ORACLE_PASS\n");
    return 0;
}
'''


# =============================================================================
# Section 6: Meta-QA Dual-Style Clean Fixtures & 24 Scalpel Mutants (R5 CCT)
# =============================================================================

CLEAN_STYLE_A = r'''
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"

__device__ __forceinline__ uint32_t u3_clean_helper(uint32_t v) {
    return v + 1u;
}

__device__ __forceinline__ uint32_t u4_down_warp_dot(uint4 w, const uint4* x, uint32_t* s_dot, int tid) {
    uint32_t a = __dp4a(w.x, x[0].x, 0u);
    s_dot[tid] = a;
    __syncthreads();
    uint32_t res = 0u;
    if ((tid & 27) == 0) {
        const int base = (tid & ~31) + (tid & 4);
        res = s_dot[base] + s_dot[base + 1];
    }
    __syncthreads();
    return res;
}

template <int Rows>
__global__ void imma_u4_moe_decode_down_zerosync_combine_kernel(const float* sg, const float* prev_inj) {
    const int tid = int(threadIdx.x);
    __shared__ const uint8_t* weights[Rows * 8];
    __shared__ float shared_gate[Rows];
    __shared__ float inject[Rows * 4];
    __shared__ int match[8];
    __shared__ unsigned used;
    __shared__ float saved[8][16];
    __shared__ uint32_t s_dot[256];
#if defined(__MUSA_ARCH__)
    if (tid < Rows) shared_gate[tid] = 1.0f / (1.0f + expf(-sg[tid]));
    if (tid < Rows * 4) inject[tid] = 2.0f * (1.0f / (1.0f + expf(-(prev_inj[tid] * 0.25f))));
#else
    if (tid < Rows) shared_gate[tid] = 1.f / (1.f + expf(-sg[tid]));
    if (tid < Rows * 4) inject[tid] = 2.f * (1.f / (1.f + expf(-prev_inj[tid] * 0.25f)));
#endif
    (void)weights; (void)match; (void)used; (void)saved; (void)s_dot;
}

__device__ __forceinline__ void u3_merge_online_argmax(float& m0, int32_t& i0, float& s0,
                                                       float m1, int32_t i1, float s1) {
#if defined(__MUSA_ARCH__)
    auto u3_exp = [](float x) { return herd::musa_math::expf_fast(x); };
#else
    auto u3_exp = [](float x) { return __expf(x); };
#endif
    if (m1 > m0) { s0 = s1 + s0 * u3_exp(m0 - m1); m0 = m1; i0 = i1; }
}

__global__ void __launch_bounds__(256, 2) imma_u3_g256_dense_r1_argmax_kernel(const uint32_t* x_u32) {
    const int tid = int(threadIdx.x);
    __shared__ union {
        uint32_t sx[512];
        struct { float sr[256]; float sm[64]; float m32[32]; int32_t i32[32]; float e32[32]; float m_all; int32_t i_all; } ep;
    } u;
    __shared__ uint32_t sxs[8];
    __shared__ int32_t s_ep[2];
    u.sx[tid] = u3_clean_helper(x_u32[tid]);
    __syncthreads();
    u.ep.sr[tid] = float(sxs[0] + s_ep[0]);
    __syncthreads();
#if defined(__MUSA_ARCH__)
    float e = herd::musa_math::expf_fast(u.ep.sm[0]);
#else
    float e = __expf(u.ep.sm[0]);
#endif
    (void)e;
}

__global__ void imma_u3_argmax_final_kernel(const float* bmax, const int32_t* bidx, const float* bsum, int num_blocks) {
    const int tid = int(threadIdx.x);
    __shared__ float sm[128];
    __shared__ int32_t si[128];
    __shared__ float ss[128];
    float m = -INFINITY, s = 0.0f; int32_t at = 0;
    for (int b = tid; b < num_blocks; b += 512) u3_merge_online_argmax(m, at, s, bmax[b], bidx[b], bsum[b]);
    if (tid < 128) { sm[tid] = m; si[tid] = at; ss[tid] = s; }
    __syncthreads();
}

__device__ __forceinline__ void u3_load_prequant_r2_g0(const uint32_t* x_u32, int row_base, int rem,
                                                       uint32_t* sx, uint32_t* sxs, uint32_t& q0, uint32_t& q1) {
    const int tid = int(threadIdx.x);
    sx[tid] = x_u32[row_base + tid];
    __syncthreads();
    if (tid < rem * 8) sxs[tid] = sx[tid];
    __syncthreads();
    q0 = q1 = 0u;
}

__device__ __forceinline__ void u3_quant_f32_r2_g0(const float* x_f32, int row_base, int rem,
                                                   uint32_t* sx, uint32_t* sxs, float* s_wmax, uint32_t* s_wsum,
                                                   uint32_t& q0, uint32_t& q1) {
    (void)x_f32; (void)row_base; (void)s_wmax; (void)s_wsum; (void)q0; (void)q1;
    const int tid = int(threadIdx.x);
    uint32_t* red_u = sx + 260;
    for (int ri = 0; ri < rem; ++ri) {
        red_u[tid] = 0u;
        __syncthreads();
        if (tid < 4) sxs[ri * 8 + tid] = red_u[tid];
        __syncthreads();
        sx[ri * 260 + tid] = 0x80808080u;
        __syncthreads();
    }
}

__device__ __forceinline__ void u3_load_prequant_r4_step0(const uint32_t* x_u32, int row_base, int rem,
                                                          uint32_t* sx, uint32_t* sxs) {
    const int tid = int(threadIdx.x);
    sx[tid] = x_u32[row_base + tid];
    __syncthreads();
    if (tid < rem) sxs[tid] = sx[tid];
    __syncthreads();
}

__device__ __forceinline__ void u3_quant_f32_r4_step0(const float* x_f32, int row_base, int rem,
                                                      uint32_t* sx, uint32_t* sxs, float* s_wmax, uint32_t* s_wsum) {
    (void)x_f32; (void)row_base; (void)s_wmax; (void)s_wsum;
    const int tid = int(threadIdx.x);
    for (int ri = 0; ri < rem; ++ri) {
        sx[tid] = 0u;
        __syncthreads();
        if (tid < 4) sxs[ri * 8 + tid] = sx[tid];
        __syncthreads();
    }
    sx[0 * 132 + (tid & 31)] = 0x80808080u;
    __syncthreads();
}

__device__ __forceinline__ void u3_load_prequant_r4_tile(const uint32_t* x_u32, int row_base, int rem,
                                                         int step, uint32_t* sx, uint32_t* sxs) {
    const int tid = int(threadIdx.x);
    sx[tid] = x_u32[row_base + step + tid];
    __syncthreads();
    if (tid < rem * 4) sxs[tid] = sx[tid];
    __syncthreads();
}

template <int R>
__global__ void imma_u3_g256_dense_rN_argmax_kernel(const float* x_f32, const uint32_t* x_u32, float* bsum) {
    const int tid = int(threadIdx.x);
    constexpr int kRowStride = (R == 2) ? 260 : 132;
    __shared__ union {
        uint32_t sx[R * kRowStride];
        struct { float sr[256]; float sm[64]; float m32[32]; int32_t i32[32]; float e32[32]; float m_all; int32_t i_all; } ep;
    } u;
    __shared__ uint32_t sxs[R * 8];
    __shared__ union { float s_wmax[8]; uint32_t s_wsum[8]; } rw;
    uint32_t q0 = 0u, q1 = 0u;
    u3_quant_f32_r2_g0(x_f32, 0, R, u.sx, sxs, rw.s_wmax, rw.s_wsum, q0, q1);
    for (int step = 0; step < 4; ++step) {
        if (step + 1 < 4) {
            __syncthreads();
            u3_load_prequant_r4_tile(x_u32, 0, R, step + 1, u.sx, sxs);
        }
    }
    __syncthreads();
    auto emit_row = [&](int ri, bool need_end_sync) {
        u.ep.sr[tid] = float(sxs[0] + rw.s_wsum[0]);
        __syncthreads();
#if defined(__MUSA_ARCH__)
        float e = herd::musa_math::expf_fast(u.ep.sm[0]);
#else
        float e = __expf(u.ep.sm[0]);
#endif
        if (tid == 0) bsum[ri] = e;
        if (need_end_sync) __syncthreads();
    };
    emit_row(0, true);
}

__global__ void imma_u3_g256_dense_r1_argmax_range_kernel(const uint32_t* x_u32) {
    const int tid = int(threadIdx.x);
    __shared__ union {
        uint32_t sx[512];
        struct { float sr[256]; float sm[64]; float m32[32]; int32_t i32[32]; float e32[32]; float m_all; int32_t i_all; } ep;
    } u;
    __shared__ uint32_t sxs[8];
    __shared__ int32_t s_ep[3];
    u.sx[tid] = x_u32[tid];
    __syncthreads();
    u.ep.sr[tid] = float(sxs[0] + s_ep[0]);
    __syncthreads();
#if defined(__MUSA_ARCH__)
    float e = herd::musa_math::expf_fast(u.ep.sm[0]);
#else
    float e = __expf(u.ep.sm[0]);
#endif
    (void)e;
}

template <int R>
__global__ void imma_u3_g256_dense_rN_argmax_range_kernel(const uint32_t* x_u32, float* bsum) {
    const int tid = int(threadIdx.x);
    constexpr int kRowStride = (R == 2) ? 260 : 132;
    __shared__ union {
        uint32_t sx[R * kRowStride];
        struct { float sr[256]; float sm[64]; float m32[32]; int32_t i32[32]; float e32[32]; float m_all; int32_t i_all; } ep;
    } u;
    __shared__ uint32_t sxs[R * 8];
    for (int step = 0; step < 4; ++step) {
        if (step + 1 < 4) {
            __syncthreads();
            u3_load_prequant_r4_tile(x_u32, 0, R, step + 1, u.sx, sxs);
        }
    }
    __syncthreads();
    auto emit_row = [&](int ri, bool need_end_sync) {
        u.ep.sr[tid] = float(sxs[0]);
        __syncthreads();
#if defined(__MUSA_ARCH__)
        float e = herd::musa_math::expf_fast(u.ep.sm[0]);
#else
        float e = __expf(u.ep.sm[0]);
#endif
        if (tid == 0) bsum[ri] = e;
        if (need_end_sync) __syncthreads();
    };
    emit_row(0, true);
}

template <int R, bool SERIAL_TILE = false>
__global__ void imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel() {
    const int tid = int(threadIdx.x);
    __shared__ uint32_t sh[256];
    unsigned int a0_0 = 0u;
    if constexpr (!SERIAL_TILE) {
        __syncthreads();
        sh[tid] = a0_0;
        __syncthreads();
    }
}
#endif
'''

CLEAN_STYLE_B = (
    CLEAN_STYLE_A
    .replace("shared_gate[tid] = 1.0f / (1.0f + expf(-sg[tid]));", "shared_gate[tid] = 1.f / (1.f + herd::musa_math::expf_fast(-sg[tid]));")
    .replace("inject[tid] = 2.0f * (1.0f / (1.0f + expf(-(prev_inj[tid] * 0.25f))));", "inject[tid] = 2.f * (1.f / (1.f + herd::musa_math::expf_fast(-prev_inj[tid] * 0.25f)));")
    .replace("__shared__ float sm[128];\n    __shared__ int32_t si[128];\n    __shared__ float ss[128];",
             "__shared__ float sm[64];\n    __shared__ int32_t si[64];\n    __shared__ float ss[64];")
)


def _rep1(text: str, old: str, new: str) -> str:
    assert old in text, f"Mutant anchor missing: {old!r}"
    return text.replace(old, new, 1)


def _rep_in(text: str, fn: str, old: str, new: str) -> str:
    idx = text.find(fn)
    assert idx >= 0, f"Fn anchor missing: {fn}"
    pos = text.find(old, idx)
    assert pos >= 0, f"Inner anchor {old!r} missing in {fn}"
    return text[:pos] + new + text[pos + len(old) :]


CCT_SCALPEL_TABLE: Tuple[CctMutantRow, ...] = (
    CctMutantRow("M01_drop_fast_math_hdr",    ("R1", "R5"),           "Header=absent × MUSA_DEV",
                 lambda s: _rep1(s, '#include "herd_musa_fast_math.cuh"', ""), "R1_FAST_MATH_INCLUDE_MISSING"),
    CctMutantRow("M02_shfl_warp_dot",         ("R1", "R5"),           "Direct __shfl in u4_down_warp_dot",
                 lambda s: _rep_in(s, "u4_down_warp_dot", "s_dot[tid] = a;", "a += __shfl_xor_sync(0xffffffffu, a, 1); s_dot[tid] = a;"), "R1_FORBIDDEN_SHFL"),
    CctMutantRow("M03_shfl_r1_argmax",        ("R1", "R5"),           "Direct __shfl in r1_argmax",
                 lambda s: _rep_in(s, "imma_u3_g256_dense_r1_argmax_kernel", "u.sx[tid] = u3_clean_helper(x_u32[tid]);", "u.sx[tid] = __shfl_xor_sync(0xffffffffu, x_u32[tid], 1);"), "R1_FORBIDDEN_SHFL"),
    CctMutantRow("M04_transitive_shfl",       ("R1", "R5"),           "Hidden __shfl inside transitive callee u3_clean_helper",
                 lambda s: _rep_in(s, "u3_clean_helper", "return v + 1u;", "return __shfl_xor_sync(0xffffffffu, v, 1);"), "R1_TRANSITIVE_FORBIDDEN_SHFL"),
    CctMutantRow("M05_shfl_r2_g0_helper",     ("R1", "R5"),           "Direct __shfl in u3_load_prequant_r2_g0",
                 lambda s: _rep_in(s, "u3_load_prequant_r2_g0", "sx[tid] = x_u32[row_base + tid];", "sx[tid] = __shfl_xor_sync(0xffffffffu, x_u32[row_base + tid], 16);"), "R1_FORBIDDEN_SHFL"),
    CctMutantRow("M06_shfl_argmax_final",     ("R1", "R5"),           "Direct __shfl in argmax_final (512T)",
                 lambda s: _rep_in(s, "imma_u3_argmax_final_kernel", "if (tid < 128)", "m = __shfl_xor_sync(0xffffffffu, m, 16); if (tid < 128)"), "R1_FORBIDDEN_SHFL"),
    CctMutantRow("M07_ballot_r1_range",       ("R1", "R5"),           "Direct __ballot_sync in r1_argmax_range",
                 lambda s: _rep_in(s, "imma_u3_g256_dense_r1_argmax_range_kernel", "u.sx[tid] = x_u32[tid];", "u.sx[tid] = __ballot_sync(0xffffffffu, tid < 16);"), "R1_FORBIDDEN_BALLOT"),
    CctMutantRow("M08_atomic_zerosync",       ("R1", "R5"),           "Global atomicAdd in zerosync_combine",
                 lambda s: _rep_in(s, "imma_u4_moe_decode_down_zerosync_combine_kernel", "(void)weights;", "atomicAdd(&used, 1u); (void)weights;"), "R1_FORBIDDEN_ATOMIC"),
    CctMutantRow("M09_signed_dp4a_warp_dot",  ("R1", "R5"),           "Signed __dp4a(int,...) in u4_down_warp_dot",
                 lambda s: _rep_in(s, "u4_down_warp_dot", "__dp4a(w.x, x[0].x, 0u)", "__dp4a(static_cast<int>(w.x), x[0].x, 0)"), "R1_SIGNED_DP4A"),
    CctMutantRow("M10_slow_expf_zerosync",    ("R1", "R2", "R5"),     "Bare expf (non-exact tail) under MUSA_DEV in zerosync_combine",
                 lambda s: _rep_in(s, "imma_u4_moe_decode_down_zerosync_combine_kernel", "1.0f / (1.0f + expf(-sg[tid]))", "expf(-sg[tid])"), "R2_SLOW_MATH_IN_MUSA_ARCH"),
    CctMutantRow("M25_sfu_missing_zerosync",  ("R1", "R2", "R5"),     "zerosync drops both exact tail and SFU sigmoid",
                 lambda s: _rep_in(_rep_in(s, "imma_u4_moe_decode_down_zerosync_combine_kernel", "shared_gate[tid] = 1.0f / (1.0f + expf(-sg[tid]));", "shared_gate[tid] = sg[tid];"), "imma_u4_moe_decode_down_zerosync_combine_kernel", "inject[tid] = 2.0f * (1.0f / (1.0f + expf(-(prev_inj[tid] * 0.25f))));", "inject[tid] = prev_inj[tid];"), "R2_SFU_MISSING_ZEROSYNC"),
    CctMutantRow("M11_slow_expf_merge",       ("R1", "R2", "R5"),     "Raw __expf under MUSA_DEV in u3_merge_online_argmax",
                 lambda s: _rep_in(s, "u3_merge_online_argmax", "return herd::musa_math::expf_fast(x);", "return __expf(x);"), "R2_SLOW_MATH_IN_MUSA_ARCH"),
    CctMutantRow("M12_host_sfu_leak",         ("R1", "R2", "R5"),     "MUSA_HOST view leaks herd::musa_math via __MUSA_BUILD__ guard",
                 lambda s: _rep_in(s, "u3_merge_online_argmax", "#if defined(__MUSA_ARCH__)", "#if defined(__MUSA_BUILD__)"), "R2_HOST_SFU_LEAK"),
    CctMutantRow("M13_r1_smem_bloat",         ("R1", "R3", "R5"),     "r1_argmax static SMEM exceeds 2,112 B cliff",
                 lambda s: _rep_in(s, "imma_u3_g256_dense_r1_argmax_kernel", "__shared__ int32_t s_ep[2];", "__shared__ int32_t s_ep[2];\n    __shared__ float s_bloat[64];"), "R3_SMEM_OVER_BUDGET"),
    CctMutantRow("M14_final_smem_over_2500",  ("R1", "R3", "R5"),     "argmax_final static SMEM > 2,500 B",
                 lambda s: _rep_in(s, "imma_u3_argmax_final_kernel", "__shared__ float sm[128];", "__shared__ float sm[512];"), "R3_SMEM_OVER_BUDGET"),
    CctMutantRow("M15_drop_warp_dot_war",     ("R1", "R3", "R5"),     "u4_down_warp_dot drops trailing WAR __syncthreads()",
                 lambda s: _rep_in(s, "u4_down_warp_dot", "    __syncthreads();\n    return res;", "    return res;"), "R3_MISSING_WARP_DOT_WAR_SYNC"),
    CctMutantRow("M16_drop_ep_war_sync",      ("R1", "R3", "R5"),     "r1_argmax_range drops WAR sync between u.sx and u.ep",
                 lambda s: _rep_in(s, "imma_u3_g256_dense_r1_argmax_range_kernel", "u.sx[tid] = x_u32[tid];\n    __syncthreads();", "u.sx[tid] = x_u32[tid];"), "R3_MISSING_EP_WAR_SYNC"),
    CctMutantRow("M17_drop_r4_tile_war",      ("R1", "R3", "R5"),     "rN_argmax drops WAR sync before u3_load_prequant_r4_tile(step+1)",
                 lambda s: _rep_in(s, "imma_u3_g256_dense_rN_argmax_kernel", "__syncthreads();\n            u3_load_prequant_r4_tile", "u3_load_prequant_r4_tile"), "R3_MISSING_R4_TILE_WAR_SYNC"),
    CctMutantRow("M18_drop_emit_row_war",     ("R1", "R3", "R5"),     "rN_argmax_range drops end-of-emit_row WAR sync",
                 lambda s: _rep_in(s, "imma_u3_g256_dense_rN_argmax_range_kernel", "if (need_end_sync) __syncthreads();", "(void)need_end_sync;"), "R3_MISSING_EMIT_ROW_WAR_SYNC"),
    CctMutantRow("M19_r2_clobber_row0",       ("R1", "R3", "R5"),     "u3_quant_f32_r2_g0 reduces in sx[0..255] clobbering row-0",
                 lambda s: _rep_in(s, "u3_quant_f32_r2_g0", "uint32_t* red_u = sx + 260;", "uint32_t* red_u = sx;"), "R3_R2_QUANT_CLOBBERS_ROW0"),
    CctMutantRow("M20_r4_early_sx_write",     ("R1", "R3", "R5"),     "u3_quant_f32_r4_step0 writes sx[ri*132+...] inside ri loop",
                 lambda s: _rep_in(s, "u3_quant_f32_r4_step0", "if (tid < 4) sxs[ri * 8 + tid] = sx[tid];", "if (tid < 4) sxs[ri * 8 + tid] = sx[tid];\n        sx[ri * 132 + (tid & 31)] = 0x80808080u;"), "R3_R4_QUANT_EARLY_SX_WRITE"),
    CctMutantRow("M21_down_unguarded_sh",     ("R1", "R3", "R5"),     "down_fw256_dedup reuses sh[tid] without !SERIAL_TILE guard",
                 lambda s: _rep_in(s, "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel", "if constexpr (!SERIAL_TILE) {", "if constexpr (R == 2) {"), "R3_DOWN_SERIAL_CLOBBER_SH"),
    CctMutantRow("M22_union_restrict_alias",  ("R1", "R3", "R5"),     "C99 §6.7.3.1 NoAlias UB: rw.s_wmax & rw.s_wsum into __restrict__ params",
                 lambda s: _rep_in(s, "u3_quant_f32_r2_g0", "float* s_wmax, uint32_t* s_wsum,", "float* __restrict__ s_wmax, uint32_t* __restrict__ s_wsum,"), "R3_UNION_RESTRICT_ALIAS"),
    CctMutantRow("M23_divergent_barrier",     ("R1", "R3", "R5"),     "__syncthreads() inside thread-divergent if (tid < 128)",
                 lambda s: _rep_in(s, "imma_u3_argmax_final_kernel", "if (tid < 128) { sm[tid] = m; si[tid] = at; ss[tid] = s; }", "if (tid < 128) { sm[tid] = m; __syncthreads(); si[tid] = at; ss[tid] = s; }"), "R3_DIVERGENT_BARRIER"),
    CctMutantRow("M24_local_stack_array",     ("R1", "R3", "R5"),     "Non-__shared__ stack array violates 0 B LMEM",
                 lambda s: _rep_in(s, "imma_u3_argmax_final_kernel", "float m = -INFINITY", "float lmem_buf[16]; float m = -INFINITY"), "R3_LOCAL_STACK_ARRAY"),
)


# =============================================================================
# Section 7: Unit Tests (Table-Driven CCT)
# =============================================================================

class TestWaveX2LmHeadZerosyncZeroShfl(unittest.TestCase):
    def test_cct_r1_r2_r3_live_repo_contract_audit(self) -> None:
        """Subset {R1, R2, R3}: Live audit of features/grouped-moe/src/imma_u4_experts.hip."""
        self.assertTrue(U4_HIP.is_file(), f"Missing {U4_HIP}")
        src = U4_HIP.read_text(encoding="utf-8")
        # Poka-yoke guard: ensure transitive call-graph closure actually traverses __launch_bounds__ kernels!
        dev = preprocess_view(src, {"__MUSA_BUILD__": 1, "__MUSACC__": 1, "__MUSA_ARCH__": 210})
        ldefs = collect_local_device_functions(dev)
        self.assertIn("u4_down_warp_dot", transitive_callees("imma_u4_moe_decode_down_zerosync_combine_kernel", ldefs))
        self.assertIn("u3_merge_online_argmax", transitive_callees("imma_u3_argmax_final_kernel", ldefs))
        rn_callees = set(transitive_callees("imma_u3_g256_dense_rN_argmax_kernel", ldefs))
        for expected_callee in (
            "u3_quant_f32_r2_g0", "u3_load_prequant_r2_g0", "u3_quant_f32_r4_step0",
            "u3_load_prequant_r4_tile", "u3_swap_f32_r4_step", "u3_stream128_u4_rN", "u3_dp12_u4_rN",
        ):
            self.assertIn(expected_callee, rn_callees, f"Call-graph missed `{expected_callee}` in rN_argmax!")
        errs = audit_lmhead_zerosync_source(src)
        if errs:
            fmt = "\n  - ".join(f"[{e.rule}] {e.msg}" for e in errs)
            self.fail(f"Live imma_u4_experts.hip Wave X2 lm_head/zerosync violations ({len(errs)}):\n  - {fmt}")

    def test_cct_r3_r4_cpp20_256t_512t_guarded_smem_0ulp_oracle(self) -> None:
        """Subsets {R3, R4} & {R1, R3, R4}: Real C++20 256T/512T Guarded-SMEM + 0-ULP + 12 Fault Injections."""
        with tempfile.TemporaryDirectory(prefix="x2_lmhead_oracle_") as td:
            src_p = Path(td) / "oracle.cpp"
            exe_p = Path(td) / "oracle"
            src_p.write_text(_CPP20_ORACLE_SRC, encoding="utf-8")
            c = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(src_p), "-o", str(exe_p)],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(c.returncode, 0, f"Oracle compile failed:\n{c.stderr}")
            r = subprocess.run([str(exe_p)], capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, f"Oracle failed (rc={r.returncode}):\nstdout={r.stdout}\nstderr={r.stderr}")
            self.assertIn("X2_LMHEAD_ZEROSYNC_ORACLE_PASS", r.stdout)

    def test_cct_r5_dual_style_clean_fixtures_zero_false_positives(self) -> None:
        """Subset {R1, R2, R3, R5}: 2 heterogeneous legal C++ fixtures -> strictly 0 false positives."""
        for name, fx in (("StyleA_Inline_128Slot", CLEAN_STYLE_A), ("StyleB_ExpfSigmoid_64Slot", CLEAN_STYLE_B)):
            with self.subTest(fixture=name):
                errs = audit_lmhead_zerosync_source(fx)
                self.assertEqual(errs, [], f"False positive on {name}: {errs}")

    def test_cct_r5_all_24_scalpel_mutants_killed_by_exact_rule_id(self) -> None:
        """Subsets {R1,R5}, {R1,R2,R5}, {R1,R3,R5}: 24 single-fault Scalpel Mutants -> 100% killed."""
        for row in CCT_SCALPEL_TABLE:
            with self.subTest(case=row.case_id, subset=row.req_subset, coord=row.axis_coord):
                mutated = row.mutator(CLEAN_STYLE_A)
                self.assertNotEqual(mutated, CLEAN_STYLE_A, f"Mutant {row.case_id} produced no diff")
                errs = audit_lmhead_zerosync_source(mutated)
                got_rules = {e.rule for e in errs}
                self.assertIn(
                    row.expected_rule,
                    got_rules,
                    f"Mutant `{row.case_id}` escaped `{row.expected_rule}`! got={sorted(got_rules)} errs={errs}",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
