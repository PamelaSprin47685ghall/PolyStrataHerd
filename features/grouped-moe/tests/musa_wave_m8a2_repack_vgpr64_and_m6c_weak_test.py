#!/usr/bin/env python3
"""
Wave M8-A Slice 2 Adversarial TDD RED & Constrained Combinatorial Test (CCT) Suite:
  1. R1: `imma_gr_fused_norm_down_20x4x256_r2_kernel` VGPR<=64 compaction (0-ULP, CF-03 safe)
  2. R2: `imma_qsa_mixed_prep_rN_kernel` VGPR<=64 & SGPR<=240 compaction + `n_rot > 128` IDX guard
  3. R3: `turboquant-kv/src/seams_cuda.cpp` Wave M6-C weak-symbol fix + 39-param C ABI parity
  4. R4: IEEE-754 float32/FP16 0-ULP Oracle + Algorithm-G CCT + Adversarial Counterexamples
         + Closed-Loop Meta-QA (2 distinct-style Goldens 0-FP + 17 single-fault mutants 100% kill)

Standalone zero-dependency runner (compatible with direct `python3`, `unittest`, and `pytest`):
    PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_m8a2_repack_vgpr64_and_m6c_weak_test.py -v

Ordered Requirement Vector (N = 4 groups, error-prone blind spots first):
  R1 [GR `20x4x256_r2` VGPR<=64 Compaction — `features/grouped-moe/src/imma_repack.hip`]:
     - R1_ROW_MEM_BARRIER: `asm volatile("" ::: "memory")` between Row 0 and Row 1 to block LLVM
       GVN caching `w_norm(8)+w_smooth(4..8)=12..16 VGPRs` across rows.
     - R1_WRITE_PREV_SPLIT: `if constexpr (WRITE_PREV)` loads & consumes `ao4[tid]` before loading
       `ao4[256 + tid]` (eliminates 8-VGPR simultaneous `a0/a1` liveness).
     - R1_NORM_INPLACE_LEFT_ASSOC: splits `wn4[tid]` / `wn4[256 + tid]` in-place on `c0/c1` while
       STRICTLY preserving IEEE-754 left-associative `(c * inv) * w` (forbids `c * (inv * w)`
       right-association which causes >=1 ULP drift!).
     - R1_CF03_SMOOTH_ORDER: `if (sub_g == 0)` writes `gr_xn` strictly BEFORE `imma_apply_smooth_f4`
       (CF-03 zero SmoothQuant pollution); retains `s_wrms[8 + (tid >> 5)] = ss1;` and `s_wrms[0..3]`
       staging for `xsc0/1, xsu0/1`.
     - R1_KLOOP_WP_XP0_COMPACT: absorbs `kt_beg` into `wp` pointer init (zero `kt_beg` inside K-loops),
       collapses `xp0/xp1` into single base pointer `xp0`, retains all 4 `#pragma unroll 1` K-loops,
       cross-barrier `k_half + k_sub` prefetch, and convergent Pass0->1 & `sm.sx->sm.red` barriers.
     - R1_SMEM_LMEM_BOUNDS: `#if defined(__MUSA_BUILD__)`, `__launch_bounds__(256, 4)`, 0-LMEM
       local stack arrays, 0-atomic, static SMEM <= 2,176 B.

  R2 [QSA `imma_qsa_mixed_prep_rN` VGPR<=64 & SGPR<=240 + `n_rot>128` Guard]:
     - R2_SLIM_KERNEL_ARGS: host `ImmaQsaMixedPrepDesc` in `imma_repack.hpp` stays ABI-unchanged;
       internal slim kernel args struct (`QsaMatSlim` + `QsaKernelArgs`) drops all 5 unused host
       fields (`n_in`, `n_out`, `n_out_padded`, `is_u3`, `smooth_off`).
     - R2_C64_UNPACK_SERIAL: `qsa_c64_accum_one_pass` eliminates 8-way simultaneous `l0..l3, h0..h3`,
       keeping <=2 live U4 mask VGPRs between `__dp4a` consumptions.
     - R2_UNIFIED_2PASS_SKELETON: `__launch_bounds__(256, 4)`; unified 5-role 2-Pass GEMV skeleton
       (`1 <= calls(qsa_c64_accum_one_pass) <= 8`, single Pass0->1 `sm.sx` swap instead of 5 copies);
       stages CTA-uniform `xsc/xsu` in SMEM; static SMEM <= 2,540 B for R=1 & R=2 (<=3 KiB cliff).
     - R2_SAW4_RUNTIME_AND_UNROLL1: `qsa_saw4_encode_convergent` takes runtime `bool half_only`
       (no `template <bool HALF_ONLY>`) with `#pragma unroll 1` on `for (int c = 0; c < 4; ++c)`;
       all 64-row archive loops `for (int i = 0; i < 64; ++i)` carry `#pragma unroll 1`; R==2 heavy
       post-processing uses `#pragma unroll 1` row loops (no unrolled dual `finish_k_row`/`finish_v_half_row`)
       while preserving R==2 SMEM union live-value safety (`sm.f256` snapshotted before `sm.saw`!).
     - R2_NROT_128_GUARD: host `imma_qsa_mixed_prep_rN` rejects `d.has_idx && d.n_rot > 128`
       (prevents 128-dim `sm.saw.sv[0][tid + half]` OOB), while STILL permitting `!d.has_idx` with
       `128 < d.n_rot <= 256` (no over-broad rejection!).
     - R2_M6C_INVARIANTS_PRESERVED: `#if defined(__MUSA_BUILD__)`, 0-LMEM, 0-atomic (`__ballot_sync`),
       0 divergent `__syncthreads()`, canonical `kQsaSign1/2[128]`, Q/K `1.0f/sqrtf`, IDX `rsqrtf`,
       `0x7c00u` sentinel, `(pos & 63) == 63` 64-row archive.

  R3 [M6-C Weak-Symbol Linkage Fix & 39-Param ABI Parity — `seams_cuda.cpp` <-> `grouped-moe/src/seams.cpp`]:
     - R3_NO_GROUPED_MOE_INCLUDE: `turboquant-kv/src/seams_cuda.cpp` includes zero `grouped-moe` headers.
     - R3_WEAK_DECL_UNDER_MUSA: declares `extern "C" __attribute__((weak)) bool herd_imma_qsa_mixed_prep_rN(...) noexcept;`
       inside `#if defined(__MUSA_BUILD__)`.
     - R3_ABI_39_PARAMS_EXACT: normalized 39-parameter C ABI signature (return type, `noexcept`,
       exact count == 39, per-param canonical type `0..38`) matches `grouped-moe/src/seams.cpp` 100%.
     - R3_WEAK_FIRST_DLSYM_FALLBACK: `q4attn` resolves weak symbol first (`&herd_imma_qsa_mixed_prep_rN`)
       and falls back to `dlsym(RTLD_DEFAULT, "herd_imma_qsa_mixed_prep_rN")` ONLY when weak symbol is
       null (fixes 0% hit rate under static link without `-rdynamic`), invoked before `e->lin_mixed`.

  R4 [IEEE-754 0-ULP Oracle + Algorithm-G CCT + Counterexamples CE01-CE07 + Meta-QA (2 Goldens, 17 Mutants)].
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
import random
import re
import struct
import sys
import unittest
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
REPACK_HPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hpp"
GM_SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
TQ_SEAMS_CPP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp"


# =============================================================================
# 1. C++ / HIP Comment, Preprocessor, Aggregate-SMEM, Barrier & ABI Parsers
# =============================================================================

_PRIM_TYPE_MAP: Dict[str, Tuple[int, int]] = {
    "unsigned long long": (8, 8),
    "unsigned short": (2, 2),
    "unsigned int": (4, 4),
    "unsigned char": (1, 1),
    "signed char": (1, 1),
    "long long": (8, 8),
    "uint64_t": (8, 8),
    "int64_t": (8, 8),
    "uint32_t": (4, 4),
    "int32_t": (4, 4),
    "uint16_t": (2, 2),
    "int16_t": (2, 2),
    "uint8_t": (1, 1),
    "int8_t": (1, 1),
    "size_t": (8, 8),
    "uintptr_t": (8, 8),
    "unsigned": (4, 4),
    "double": (8, 8),
    "float4": (16, 16),
    "float2": (8, 8),
    "float": (4, 4),
    "uint4": (16, 16),
    "uint2": (8, 8),
    "int4": (16, 16),
    "int2": (8, 8),
    "__half2": (4, 4),
    "__half": (2, 2),
    "short": (2, 2),
    "char": (1, 1),
    "bool": (1, 1),
    "int": (4, 4),
    "void*": (8, 8),
}

_ATOMIC_RE = re.compile(
    r"\b(?:atomicAdd|atomicSub|atomicExch|atomicMin|atomicMax|atomicInc|atomicDec|"
    r"atomicCAS|atomicAnd|atomicOr|atomicXor)\s*\("
)

_THREAD_DEP_IDENT = re.compile(
    r"\b(?:tid|lane|sub|warp|lane_id|warp_id|k4|r64|th|tx|threadIdx)\b"
)

K_INV_SQRT_128 = struct.unpack("<f", struct.pack("<f", 0.08838834764831845))[0]
K_RMS_STEP_MULT = struct.unpack("<f", struct.pack("<f", 0.3356))[0]

K_SIGN1: Tuple[int, ...] = (
    -1, 1, 1, -1, -1, 1, -1, 1, -1, -1, 1, 1, 1, 1, 1, 1,
    1, -1, 1, -1, 1, -1, -1, 1, 1, 1, -1, 1, 1, -1, -1, -1,
    -1, 1, 1, -1, 1, 1, -1, 1, -1, 1, 1, -1, -1, 1, -1, 1,
    1, 1, 1, -1, -1, -1, -1, -1, 1, -1, 1, 1, 1, 1, -1, 1,
    -1, -1, 1, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1, 1, 1,
    1, -1, -1, 1, 1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1, -1,
    -1, 1, 1, -1, 1, -1, 1, -1, 1, 1, 1, 1, -1, 1, -1, 1,
    1, -1, 1, 1, -1, -1, -1, -1, -1, 1, 1, -1, 1, 1, -1, 1,
)

K_SIGN2: Tuple[int, ...] = (
    1, 1, 1, 1, -1, 1, 1, -1, 1, -1, -1, -1, 1, -1, -1, -1,
    1, 1, -1, -1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1, 1, 1,
    1, 1, -1, -1, -1, 1, -1, -1, -1, -1, -1, -1, 1, 1, 1, -1,
    1, -1, 1, 1, 1, -1, -1, 1, -1, -1, -1, -1, -1, -1, 1, 1,
    1, -1, 1, -1, -1, -1, -1, 1, -1, 1, -1, 1, -1, -1, 1, 1,
    -1, 1, -1, 1, 1, -1, 1, -1, -1, -1, -1, 1, -1, -1, 1, -1,
    1, -1, 1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, -1, -1, 1,
    -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, -1,
)


def strip_cpp_comments(src: str, blank_strings: bool = False) -> str:
    """Strip C/C++ comments preserving line layout; optionally blank string/char bodies."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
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
                    out.append("  " if blank_strings else (ch + src[i + 1]))
                    i += 2
                    continue
                if ch == quote:
                    out.append(ch)
                    i += 1
                    break
                out.append(("\n" if ch == "\n" else " ") if blank_strings else ch)
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def find_matching_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    if open_idx < 0 or open_idx >= len(src) or src[open_idx] != open_ch:
        return -1
    depth = 0
    for i in range(open_idx, len(src)):
        ch = src[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def is_pos_under_musa_build(src: str, target_pos: int) -> bool:
    """Nested preprocessor stack tracker checking whether `target_pos` is guarded by `__MUSA_BUILD__`."""
    clean = strip_cpp_comments(src, blank_strings=True)
    stack: List[Tuple[bool, bool]] = []  # (is_musa_guard, active_branch)
    pos = 0
    for line in clean.splitlines(keepends=True):
        if pos >= target_pos:
            break
        s = line.lstrip()
        if s.startswith("#"):
            m = re.match(r"#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", s)
            if m:
                kw, rest = m.group(1), m.group(2)
                if kw == "ifdef":
                    is_m = bool(re.search(r"\b__MUSA_BUILD__\b", rest))
                    stack.append((is_m, True))
                elif kw == "ifndef":
                    is_m = bool(re.search(r"\b__MUSA_BUILD__\b", rest))
                    stack.append((is_m, False))
                elif kw == "if":
                    has_m = bool(re.search(r"\b__MUSA_BUILD__\b", rest))
                    neg = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", rest))
                    stack.append((has_m, not neg))
                elif kw == "elif" and stack:
                    has_m = bool(re.search(r"\b__MUSA_BUILD__\b", rest))
                    neg = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", rest))
                    stack[-1] = (has_m, not neg)
                elif kw == "else" and stack:
                    is_m, act = stack[-1]
                    stack[-1] = (is_m, not act)
                elif kw == "endif" and stack:
                    stack.pop()
        pos += len(line)
    return any(is_m and act for is_m, act in stack)


def extract_function_block(src: str, name_regex: str) -> Optional[Tuple[str, str, int, int]]:
    """Return `(header, body, start_idx, end_idx)` for function definition matching `name_regex`."""
    clean = strip_cpp_comments(src, blank_strings=False)
    for m in re.finditer(name_regex, clean):
        p_open = clean.find("(", m.end() - 1)
        if p_open == -1:
            continue
        p_close = find_matching_delim(clean, p_open, "(", ")")
        if p_close == -1:
            continue
        k = p_close + 1
        brace = -1
        while k < len(clean):
            ch = clean[k]
            if ch == "{":
                brace = k
                break
            if ch == ";":
                break
            k += 1
        if brace == -1:
            continue
        end_b = find_matching_delim(clean, brace, "{", "}")
        if end_b == -1:
            continue
        # Walk backwards up to 420 chars to capture template<...> / __global__ / extern "C" / attributes
        hdr_start = max(0, clean.rfind(";", 0, m.start()) + 1)
        hdr_start = max(hdr_start, clean.rfind("}", 0, m.start()) + 1)
        # Skip preprocessor directive lines inside the header window
        hdr_raw = clean[hdr_start:brace]
        hdr_lines = [ln for ln in hdr_raw.splitlines() if not ln.lstrip().startswith("#")]
        header = "\n".join(hdr_lines).strip()
        return header, clean[brace + 1:end_b], m.start(), end_b + 1
    return None


def extract_named_struct_body(src: str, struct_name: str) -> Optional[Tuple[str, int, int]]:
    """Return `(body, start_idx, end_idx)` of `struct <struct_name> { ... };`."""
    clean = strip_cpp_comments(src, blank_strings=True)
    m = re.search(rf"\b(?:struct|union)\s+{re.escape(struct_name)}\s*\{{", clean)
    if not m:
        return None
    ob = m.end() - 1
    cb = find_matching_delim(clean, ob, "{", "}")
    if cb == -1:
        return None
    return clean[ob + 1:cb], m.start(), cb + 1


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align if align > 1 else val


def _eval_dim_expr(expr: str, env: Dict[str, int]) -> int:
    e = expr.strip()
    for k, v in sorted(env.items(), key=lambda kv: -len(kv[0])):
        e = re.sub(rf"\b{re.escape(k)}\b", str(v), e)
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    if not re.fullmatch(r"[0-9+\-*/()\s]+", e):
        raise ValueError(f"Unsupported dim expr: {expr!r} -> {e!r}")
    return int(eval(e, {"__builtins__": {}}, {}))


def _extract_constexpr_ints(body: str, base_env: Dict[str, int]) -> Dict[str, int]:
    env = dict(base_env)
    for m in re.finditer(r"\bconstexpr\s+(?:int|unsigned|size_t|uint32_t)\s+(\w+)\s*=\s*([^;]+);", body):
        try:
            env[m.group(1)] = _eval_dim_expr(m.group(2), env)
        except Exception:
            pass
    return env


def _measure_aggregate_members(
    body: str,
    is_union: bool,
    env: Dict[str, int],
    custom_types: Dict[str, Tuple[int, int]],
) -> Tuple[int, int]:
    """Recursively compute `(size, align)` of struct/union member declarations."""
    type_map = dict(_PRIM_TYPE_MAP)
    type_map.update(custom_types)
    sorted_types = sorted(type_map.keys(), key=len, reverse=True)
    size = 0
    max_align = 1
    i = 0
    n = len(body)
    while i < n:
        while i < n and body[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        m_sub = re.match(r"(?:alignas\s*\(([^)]+)\)\s*)?(struct|union)\b(?:\s+\w+)?\s*\{", body[i:])
        if m_sub:
            al_ov = _eval_dim_expr(m_sub.group(1), env) if m_sub.group(1) else 1
            kind = m_sub.group(2)
            ob = i + m_sub.end() - 1
            cb = find_matching_delim(body, ob, "{", "}")
            if cb == -1:
                raise ValueError("Unbalanced nested struct/union")
            semi = body.find(";", cb + 1)
            if semi == -1:
                raise ValueError("Missing ';' after nested struct/union")
            sub_sz, sub_al = _measure_aggregate_members(body[ob + 1:cb], kind == "union", env, custom_types)
            tail = body[cb + 1:semi]
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", tail):
                mult *= _eval_dim_expr(dm.group(1), env)
            fld_sz = sub_sz * mult
            sub_al = max(sub_al, al_ov)
            max_align = max(max_align, sub_al)
            size = max(size, fld_sz) if is_union else (_align_up(size, sub_al) + fld_sz)
            i = semi + 1
            continue
        semi = body.find(";", i)
        if semi == -1:
            break
        stmt = body[i:semi].strip()
        i = semi + 1
        if not stmt or stmt.startswith("static_assert") or stmt.startswith("using ") or stmt.startswith("typedef "):
            continue
        stmt_clean = re.sub(r"\b(?:volatile|const|mutable)\b", "", stmt).strip()
        stmt_clean = re.sub(r"\bstd::", "", stmt_clean)
        stmt_clean = re.sub(r"\s*=\s*[^,]+", "", stmt_clean)
        # Pointer fields take 8 bytes / 8 align on 64-bit device ABI
        if "*" in stmt_clean.split(",")[0]:
            fld_sz, fld_al = 8, 8
            for decl in stmt_clean.split(","):
                mult = 1
                for dm in re.finditer(r"\[([^\]]+)\]", decl):
                    mult *= _eval_dim_expr(dm.group(1), env)
                max_align = max(max_align, fld_al)
                size = max(size, fld_sz * mult) if is_union else (_align_up(size, fld_al) + fld_sz * mult)
            continue
        matched_type = None
        rest = ""
        for tname in sorted_types:
            if re.match(rf"^{re.escape(tname)}\b", stmt_clean):
                matched_type = tname
                rest = stmt_clean[len(tname):].strip()
                break
        if matched_type is None:
            raise ValueError(f"Unrecognized aggregate member type: {stmt!r}")
        base_sz, base_al = type_map[matched_type]
        for decl in rest.split(","):
            decl = decl.strip()
            if not decl:
                continue
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", decl):
                mult *= _eval_dim_expr(dm.group(1), env)
            fld_sz = base_sz * mult
            max_align = max(max_align, base_al)
            size = max(size, fld_sz) if is_union else (_align_up(size, base_al) + fld_sz)
    return _align_up(size, max_align), max_align


def collect_named_aggregates(file_src: str, env: Dict[str, int]) -> Dict[str, Tuple[int, int]]:
    clean = strip_cpp_comments(file_src, blank_strings=True)
    found: Dict[str, Tuple[int, int]] = {}
    for _ in range(4):
        changed = False
        for m in re.finditer(r"\b(struct|union)\s+([A-Za-z_]\w*)\s*\{", clean):
            kind, name = m.group(1), m.group(2)
            if name in found:
                continue
            ob = m.end() - 1
            cb = find_matching_delim(clean, ob, "{", "}")
            if cb == -1:
                continue
            try:
                found[name] = _measure_aggregate_members(clean[ob + 1:cb], kind == "union", env, found)
                changed = True
            except Exception:
                continue
        if not changed:
            break
    return found


def compute_static_smem_bytes(
    kernel_body: str,
    template_env: Dict[str, int],
    file_src: str = "",
) -> Tuple[int, List[Tuple[str, int]]]:
    clean = strip_cpp_comments(kernel_body, blank_strings=True)
    env = _extract_constexpr_ints(clean, {
        "kSawGroupDim": 128,
        "kIdxDim": 128,
        "kIdxRing": 32,
        **template_env,
    })
    custom_types = collect_named_aggregates(file_src, env) if file_src else {}
    entries: List[Tuple[str, int]] = []
    total = 0
    pos = 0
    for m in re.finditer(r"\b__shared__\b", clean):
        if m.start() < pos:
            continue
        j = m.end()
        while j < len(clean) and clean[j] in " \t\r\n":
            j += 1
        al_ov = 1
        m_al = re.match(r"alignas\s*\(([^)]+)\)\s*", clean[j:])
        if m_al:
            al_ov = _eval_dim_expr(m_al.group(1), env)
            j += m_al.end()
        m_agg = re.match(r"(union|struct)\b(?:\s+\w+)?\s*\{", clean[j:])
        if m_agg:
            kind = m_agg.group(1)
            ob = j + m_agg.end() - 1
            cb = find_matching_delim(clean, ob, "{", "}")
            if cb == -1:
                raise ValueError("Unbalanced __shared__ aggregate")
            semi = clean.find(";", cb + 1)
            if semi == -1:
                raise ValueError("Missing ';' after __shared__ aggregate")
            sz, al = _measure_aggregate_members(clean[ob + 1:cb], kind == "union", env, custom_types)
            tail = clean[cb + 1:semi]
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", tail):
                mult *= _eval_dim_expr(dm.group(1), env)
            sz *= mult
            al = max(al, al_ov)
            total = _align_up(total, al) + sz
            entries.append((f"__shared__ {kind} {tail.strip()}", sz))
            pos = semi + 1
        else:
            semi = clean.find(";", j)
            if semi == -1:
                break
            stmt = clean[j:semi].strip()
            sz, al = _measure_aggregate_members(stmt + ";", False, env, custom_types)
            al = max(al, al_ov)
            total = _align_up(total, al) + sz
            entries.append((f"__shared__ {stmt}", sz))
            pos = semi + 1
    return total, entries


def strip_shared_and_static_decls(body: str) -> str:
    clean = strip_cpp_comments(body, blank_strings=True)
    out: List[str] = []
    i = 0
    n = len(clean)
    pat = re.compile(r"\b(?:__shared__|__constant__|static\s+constexpr)\b")
    while i < n:
        m = pat.search(clean, i)
        if not m:
            out.append(clean[i:])
            break
        out.append(clean[i:m.start()])
        j = m.end()
        while j < n:
            if clean[j] == "{":
                cb = find_matching_delim(clean, j, "{", "}")
                if cb == -1:
                    j = n
                    break
                j = cb + 1
                continue
            if clean[j] == ";":
                j += 1
                break
            j += 1
        i = j
    return "".join(out)


def find_local_stack_arrays(body: str) -> List[str]:
    """Detect non-__shared__ local stack array declarations (0-LMEM violation)."""
    stripped = strip_shared_and_static_decls(body)
    types = (
        r"(?:const\s+)?(?:unsigned\s+short|unsigned\s+int|unsigned\s+char|long\s+long|"
        r"signed\s+char|int8_t|uint8_t|int16_t|uint16_t|int32_t|uint32_t|int64_t|uint64_t|"
        r"float|double|int|short|char|bool|__half|__half2|float2|float4|uint2|uint4|int2|int4)"
    )
    return [
        m.group(0).strip()
        for m in re.finditer(rf"(?<![\w:])({types})\s+([A-Za-z_]\w*)\s*(\[[^\]]+\])+", stripped)
    ]


def find_divergent_syncthreads(body: str) -> List[str]:
    clean = strip_cpp_comments(body, blank_strings=True)
    violations: List[str] = []
    for m in re.finditer(r"\bif\s*(?:constexpr\s*)?\(", clean):
        po = clean.find("(", m.start())
        pc = find_matching_delim(clean, po, "(", ")")
        if pc == -1:
            continue
        cond = clean[po + 1:pc]
        if not _THREAD_DEP_IDENT.search(cond):
            continue
        k = pc + 1
        while k < len(clean) and clean[k] in " \t\r\n":
            k += 1
        if k >= len(clean):
            continue
        if clean[k] == "{":
            eb = find_matching_delim(clean, k, "{", "}")
            if eb == -1:
                continue
            bsrc = clean[k + 1:eb]
            after = eb + 1
        else:
            semi = clean.find(";", k)
            if semi == -1:
                continue
            bsrc = clean[k:semi + 1]
            after = semi + 1
        if "__syncthreads" in bsrc:
            violations.append(f"if ({cond.strip()}) contains __syncthreads()")
        m_else = re.match(r"\s*else\b", clean[after:])
        if m_else:
            ek = after + m_else.end()
            while ek < len(clean) and clean[ek] in " \t\r\n":
                ek += 1
            if ek < len(clean) and clean[ek] == "{":
                ee = find_matching_delim(clean, ek, "{", "}")
                if ee != -1 and "__syncthreads" in clean[ek + 1:ee]:
                    violations.append(f"else of if ({cond.strip()}) contains __syncthreads()")
            elif ek < len(clean):
                es = clean.find(";", ek)
                if es != -1 and "__syncthreads" in clean[ek:es + 1]:
                    violations.append(f"else of if ({cond.strip()}) contains __syncthreads()")
    return violations


_CPP_TYPE_KEYWORDS = {
    "void", "bool", "char", "short", "int", "long", "float", "double",
    "signed", "unsigned", "const", "volatile", "restrict", "__restrict__",
    "uint8_t", "int8_t", "uint16_t", "int16_t", "uint32_t", "int32_t",
    "uint64_t", "int64_t", "size_t", "intptr_t", "uintptr_t",
}


def canonicalize_cpp_param_type(param_raw: str) -> str:
    """Normalize a single C/C++ parameter declaration to its canonical ABI type (name stripped)."""
    s = param_raw.strip()
    if not s:
        return ""
    s = re.sub(r"\b__restrict__\b|\b__restrict\b|\brestrict\b", " ", s)
    s = re.sub(r"\bstd::", "", s)
    s = re.sub(r"\s*=\s*.*$", "", s)  # strip default value if any
    # Tokenize keeping `*`, `&`, identifiers
    toks = re.findall(r"[A-Za-z_]\w*|\*|&", s)
    if not toks:
        return ""
    # Strip trailing parameter identifier if present (not a type keyword and preceded by type or ptr)
    if len(toks) >= 2 and re.fullmatch(r"[A-Za-z_]\w*", toks[-1]) and toks[-1] not in _CPP_TYPE_KEYWORDS:
        toks = toks[:-1]
    # Normalize `T const *` -> `const T *`
    norm_toks: List[str] = []
    i = 0
    while i < len(toks):
        if i + 1 < len(toks) and toks[i] != "*" and toks[i] != "const" and toks[i + 1] == "const":
            # Move `const` before the base type segment
            j = len(norm_toks)
            while j > 0 and norm_toks[j - 1] not in ("*", "&"):
                j -= 1
            norm_toks.insert(j, "const")
            norm_toks.append(toks[i])
            i += 2
            continue
        norm_toks.append(toks[i])
        i += 1
    out = " ".join(norm_toks)
    out = re.sub(r"\blong\s+long\s+int\b", "long long", out)
    out = re.sub(r"\bunsigned\s+int\b", "unsigned", out)
    out = re.sub(r"\s*\*\s*", "*", out)
    out = re.sub(r"\s*&\s*", "&", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def split_top_level_params(param_str: str) -> List[str]:
    params: List[str] = []
    cur: List[str] = []
    depth_p = 0
    depth_a = 0
    for ch in param_str:
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p = max(0, depth_p - 1)
        elif ch == "<":
            depth_a += 1
        elif ch == ">":
            depth_a = max(0, depth_a - 1)
        elif ch == "," and depth_p == 0 and depth_a == 0:
            params.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        params.append(tail)
    return params


def extract_c_abi_signature(
    src: str,
    func_name: str,
    require_weak: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Extract C ABI declaration or definition of `func_name`.
    Returns dict with keys: `ret`, `params`, `noexcept`, `is_weak`, `is_extern_c`, `pos`, `under_musa`.
    """
    clean = strip_cpp_comments(src, blank_strings=False)
    for m in re.finditer(rf"\b{re.escape(func_name)}\s*\(", clean):
        po = m.end() - 1
        pc = find_matching_delim(clean, po, "(", ")")
        if pc == -1:
            continue
        # Ensure this is a declaration/definition (preceded by a return type like `bool`), not a call
        prefix_start = max(0, clean.rfind(";", 0, m.start()) + 1)
        # Keep enclosing `extern "C" {` visible by also checking outer window
        stmt_prefix_start = max(prefix_start, clean.rfind("}", 0, m.start()) + 1)
        # Do not stop at `{` of `extern "C" {`
        last_brace = clean.rfind("{", 0, m.start())
        if last_brace != -1 and last_brace >= stmt_prefix_start:
            before_brace = clean[max(0, last_brace - 40):last_brace]
            if not re.search(r'extern\s+"C"\s*$', before_brace):
                stmt_prefix_start = last_brace + 1
        prefix = clean[stmt_prefix_start:m.start()]
        prefix_no_pp = "\n".join(ln for ln in prefix.splitlines() if not ln.lstrip().startswith("#"))
        # Skip function calls / pointer-typedefs / cast sites
        if not re.search(r"\bbool\b", prefix_no_pp):
            continue
        if re.search(r"\breturn\b|\bif\b|=", prefix_no_pp):
            continue
        # Scan suffix up to `;` or `{`
        k = pc + 1
        while k < len(clean) and clean[k] not in ";{":
            k += 1
        if k >= len(clean):
            continue
        suffix = clean[pc + 1:k]
        is_def = clean[k] == "{"
        if require_weak and is_def:
            continue
        outer_ctx = clean[max(0, m.start() - 320):m.start()]
        is_extern_c = bool(
            re.search(r'extern\s+"C"', prefix_no_pp)
            or re.search(r'extern\s+"C"\s*\{', outer_ctx)
        )
        is_weak = bool(
            re.search(r"__attribute__\s*\(\s*\([^)]*\bweak\b[^)]*\)\s*\)", prefix_no_pp)
            or re.search(r"__attribute__\s*\(\s*\([^)]*\bweak\b[^)]*\)\s*\)", suffix)
        )
        if require_weak and not is_weak:
            continue
        has_noexcept = bool(re.search(r"\bnoexcept\b", suffix))
        raw_params = split_top_level_params(clean[po + 1:pc])
        norm_params = [canonicalize_cpp_param_type(p) for p in raw_params]
        return {
            "ret": "bool",
            "params": norm_params,
            "noexcept": has_noexcept,
            "is_weak": is_weak,
            "is_extern_c": is_extern_c,
            "pos": m.start(),
            "under_musa": is_pos_under_musa_build(src, m.start()),
            "is_def": is_def,
        }
    return None


# =============================================================================
# 2. Static Contract Auditors (R1, R2, R3)
# =============================================================================

def audit_r1_gr_down_r2(repack_hip_src: str) -> List[str]:
    """Audit R1: `imma_gr_fused_norm_down_20x4x256_r2_kernel` VGPR<=64 compaction & 0-ULP/CF-03."""
    v: List[str] = []
    fn = extract_function_block(repack_hip_src, r"\bimma_gr_fused_norm_down_20x4x256_r2_kernel\s*\(")
    if fn is None:
        return ["R1_SMEM_LMEM_BOUNDS: imma_gr_fused_norm_down_20x4x256_r2_kernel not found"]
    k_hdr, k_body, k_pos, _ = fn
    clean_body = strip_cpp_comments(k_body, blank_strings=False)

    # 1. R1_SMEM_LMEM_BOUNDS: MUSA guard, launch_bounds(256, 4), 0-LMEM, 0-atomic, SMEM <= 2,176 B
    if not is_pos_under_musa_build(repack_hip_src, k_pos):
        v.append("R1_SMEM_LMEM_BOUNDS: imma_gr_fused_norm_down_20x4x256_r2_kernel not under #if defined(__MUSA_BUILD__)")
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", k_hdr):
        v.append("R1_SMEM_LMEM_BOUNDS: missing __launch_bounds__(256, 4)")
    lmem = find_local_stack_arrays(k_body)
    if lmem:
        v.append(f"R1_SMEM_LMEM_BOUNDS: forbidden local stack arrays (LMEM risk): {lmem}")
    atomics = _ATOMIC_RE.findall(clean_body)
    if atomics:
        v.append(f"R1_SMEM_LMEM_BOUNDS: forbidden atomics: {sorted(set(atomics))}")
    try:
        smem_b, ents = compute_static_smem_bytes(k_body, {}, file_src=repack_hip_src)
        if smem_b == 0 or smem_b > 2176:
            v.append(f"R1_SMEM_LMEM_BOUNDS: static SMEM={smem_b} B (expected 1..2176 B) entries={ents}")
    except Exception as exc:
        v.append(f"R1_SMEM_LMEM_BOUNDS: failed to parse static SMEM: {exc}")

    # Extract `quant_row` lambda body OR Wave M10-T1 single `for (int ri = 0; ri < 2; ++ri)` loop body
    m_qr = re.search(r"\bauto\s+quant_row\s*=\s*\[[^\]]*\]\s*\(", clean_body)
    qr_body = ""
    qr_end_in_k = 0
    is_ri_loop_style = False
    if m_qr:
        po = clean_body.find("(", m_qr.start())
        pc = find_matching_delim(clean_body, po, "(", ")")
        ob = clean_body.find("{", pc + 1)
        cb = find_matching_delim(clean_body, ob, "{", "}")
        if ob != -1 and cb != -1:
            qr_body = clean_body[ob + 1:cb]
            qr_end_in_k = cb + 1
    else:
        m_ri = re.search(r"\bfor\s*\(\s*int\s+ri\s*=\s*0\s*;\s*ri\s*<\s*2\s*;\s*\+\+ri\s*\)\s*\{", clean_body)
        if m_ri:
            ob = m_ri.end() - 1
            cb = find_matching_delim(clean_body, ob, "{", "}")
            if cb != -1:
                qr_body = clean_body[ob + 1:cb]
                qr_end_in_k = cb + 1
                is_ri_loop_style = True
        if not qr_body:
            v.append("R1_CF03_SMOOTH_ORDER: cannot locate `quant_row` lambda or `for (int ri = 0; ri < 2; ++ri)` inside gr_down_r2")

    # 2. R1_ROW_MEM_BARRIER: `asm volatile(... "memory")` between Row 0 and Row 1 (or inside `for (ri)` loop)
    asm_pat = re.compile(r"\b(?:__asm__|asm)\s+(?:__volatile__|volatile)\s*\([^)]*\"memory\"[^)]*\)")
    if is_ri_loop_style:
        has_row_barrier = bool(asm_pat.search(qr_body))
    else:
        m_call0 = re.search(r"\bquant_row\s*\(\s*row_base\s*,", clean_body[qr_end_in_k:])
        m_call1 = re.search(r"\bquant_row\s*\(\s*row_base\s*\+\s*1\s*,", clean_body[qr_end_in_k:])
        between_rows = ""
        if m_call0 and m_call1 and m_call1.start() > m_call0.end():
            between_rows = clean_body[qr_end_in_k + m_call0.end():qr_end_in_k + m_call1.start()]
        has_row_barrier = bool(asm_pat.search(between_rows)) or bool(
            qr_body and asm_pat.search(qr_body[max(0, len(qr_body) - 240):])
        )
    if not has_row_barrier:
        v.append(
            'R1_ROW_MEM_BARRIER: missing `asm volatile("" ::: "memory")` between Row 0 and Row 1 '
            '(needed to stop LLVM GVN caching w_norm/w_smooth across rows!)'
        )

    # 3. R1_WRITE_PREV_SPLIT: `ao4[tid]` consumed via fmaf BEFORE loading `ao4[256 + tid]`
    if qr_body:
        m_wp = re.search(r"\bif\s+constexpr\s*\(\s*WRITE_PREV\s*\)\s*\{", qr_body)
        if not m_wp:
            v.append("R1_WRITE_PREV_SPLIT: missing `if constexpr (WRITE_PREV)` block in quant_row")
        else:
            wb_end = find_matching_delim(qr_body, m_wp.end() - 1, "{", "}")
            wp_blk = qr_body[m_wp.end():wb_end] if wb_end != -1 else ""
            m_ld0 = re.search(r"\[\s*tid\s*\]", wp_blk)
            m_ld1 = re.search(r"\[\s*(?:256\s*\+\s*tid|tid\s*\+\s*256)\s*\]", wp_blk)
            m_fma = re.search(r"\bfmaf\s*\(", wp_blk)
            if not (m_ld0 and m_ld1 and m_fma):
                v.append("R1_WRITE_PREV_SPLIT: WRITE_PREV block missing half loads or fmaf")
            elif not (m_ld0.start() < m_fma.start() < m_ld1.start()):
                v.append(
                    "R1_WRITE_PREV_SPLIT: WRITE_PREV loads both ao4[tid] and ao4[256 + tid] before "
                    "consuming the first half (8 simultaneous live VGPRs — split into sequential scopes!)"
                )

        # 4. R1_NORM_INPLACE_LEFT_ASSOC: split wn4[tid]/wn4[256+tid] in-place on c0/c1, strictly left-assoc
        m_inv = re.search(r"\binv\s*=\s*rsqrtf\s*\(", qr_body)
        m_sm_if = re.search(r"\bif\s*\(\s*w_smooth\s*\)", qr_body)
        if not m_inv:
            v.append("R1_NORM_INPLACE_LEFT_ASSOC: missing `inv = rsqrtf(...)` in quant_row")
        else:
            norm_end = m_sm_if.start() if m_sm_if else len(qr_body)
            norm_sec = qr_body[m_inv.start():norm_end]
            m_w0 = re.search(r"wn4\s*\[\s*tid\s*\]", norm_sec)
            m_w1 = re.search(r"wn4\s*\[\s*(?:256\s*\+\s*tid|tid\s*\+\s*256)\s*\]", norm_sec)
            if not (m_w0 and m_w1):
                v.append("R1_NORM_INPLACE_LEFT_ASSOC: missing wn4[tid] and wn4[256 + tid] loads")
            else:
                between_w = norm_sec[m_w0.end():m_w1.start()]
                # First half must already apply `* inv` and multiply by w0 (or write xn4[tid]) before loading w1
                if not (re.search(r"\bc0\.\w\b", between_w) and re.search(r"\binv\b", between_w)):
                    v.append(
                        "R1_NORM_INPLACE_LEFT_ASSOC: wn4[tid] and wn4[256 + tid] loaded back-to-back "
                        "(must split into sequential half-0 / half-1 in-place updates on c0/c1!)"
                    )
            # Forbid keeping simultaneous extra `float4 x0 = ...; float4 x1 = ...;` copies alive
            if re.search(r"\bfloat4\s+x0\b", norm_sec) and re.search(r"\bfloat4\s+x1\b", norm_sec):
                v.append(
                    "R1_NORM_INPLACE_LEFT_ASSOC: allocates separate `float4 x0/x1` instead of "
                    "in-place updating `c0/c1` (wastes 8 live VGPRs!)"
                )
            # Forbid right-associative `c * (inv * w)` or `inv * w0.x` pre-multiply (breaks 0-ULP!),
            # while allowing left-associative `c0.x * inv * w0.x` and `(c0.x * inv) * w0.x`.
            right_assoc_hits: List[str] = []
            for rm in re.finditer(r"\(\s*inv\s*\*\s*\w+\.[xyzw]|\(\s*\w+\.[xyzw]\s*\*\s*inv\s*\)\s*\*\s*c[01]\.", norm_sec):
                right_assoc_hits.append(rm.group(0))
            for rm in re.finditer(r"\binv\s*\*\s*\w+\.[xyzw]\b", norm_sec):
                # Left-associative `c0.x * inv * w0.x` has `*` immediately preceding `inv`;
                # pre-computing `= inv * w0.x` or `c0.x * (inv * w0.x)` does NOT!
                prev_idx = rm.start() - 1
                while prev_idx >= 0 and norm_sec[prev_idx] in " \t\r\n":
                    prev_idx -= 1
                if prev_idx < 0 or norm_sec[prev_idx] != "*":
                    right_assoc_hits.append(rm.group(0))
            if right_assoc_hits:
                v.append(
                    f"R1_NORM_INPLACE_LEFT_ASSOC: forbidden right-associative `(inv * w)` detected "
                    f"(breaks IEEE-754 0-ULP vs `(c * inv) * w`!): {right_assoc_hits}"
                )
            # Verify left-associative in-place update on c0 (aggregate, component assign, or `*=`)
            has_left_assoc = bool(
                re.search(r"\bc0\.x\s*(?:\*=\s*inv\b|=\s*\(?\s*c0\.x\s*\*\s*inv\b)", norm_sec)
                or re.search(r"\bc0\s*=\s*\{\s*\(?\s*c0\.x\s*\*\s*inv\b", norm_sec)
            )
            if not has_left_assoc:
                v.append(
                    "R1_NORM_INPLACE_LEFT_ASSOC: expected in-place left-associative `c0 = {(c0.x * inv) * w0.x, ...}` "
                    "or `c0.x = (c0.x * inv) * w0.x` / `c0.x *= inv; c0.x *= w0.x;` in quant_row"
                )

        # 5. R1_CF03_SMOOTH_ORDER: gr_xn written strictly before imma_apply_smooth_f4; retain s_wrms contracts
        m_sm_call = re.search(r"\bimma_apply_smooth_f4\s*\(", qr_body)
        xn_writes = [
            m.start()
            for m in re.finditer(
                r"(?:\bxn4\s*\[|reinterpret_cast\s*<\s*float4\s*\*\s*>\s*\(\s*gr_xn[^)]*\)\s*\[|\bgr_xn\s*\[)",
                qr_body,
            )
        ]
        if len(xn_writes) < 2 or "gr_xn" not in qr_body:
            v.append("R1_CF03_SMOOTH_ORDER: missing both half `gr_xn` writebacks in quant_row")
        elif not m_sm_call:
            v.append("R1_CF03_SMOOTH_ORDER: missing `imma_apply_smooth_f4` in quant_row")
        elif max(xn_writes) > m_sm_call.start():
            v.append(
                "R1_CF03_SMOOTH_ORDER: `gr_xn` writeback occurs AFTER `imma_apply_smooth_f4` "
                "(violates CF-03 — SmoothQuant contaminates gr_xn!)"
            )
        if not re.search(r"s_wrms\s*\[\s*8\s*\+\s*\(\s*tid\s*>>\s*5\s*\)\s*\]\s*=\s*ss1\s*;", qr_body):
            v.append("R1_CF03_SMOOTH_ORDER: missing `s_wrms[8 + (tid >> 5)] = ss1;` (required by wave_j_lookup)")
    has_swrms_stage = bool(
        re.search(r"s_wrms\s*\[\s*0\s*\]\s*=\s*xsc0", clean_body)
        and re.search(r"s_wrms\s*\[\s*1\s*\]\s*=\s*xsc1", clean_body)
    )
    has_sep_stage = bool(
        is_ri_loop_style
        and re.search(r"\bs_ep\b[^;\n]*\[\s*ri\s*\]\s*=", qr_body)
        and re.search(r"\bs_ep\b[^;\n]*\[\s*2\s*\+\s*ri\s*\]\s*=", qr_body)
    )
    if not (has_swrms_stage or has_sep_stage):
        v.append("R1_CF03_SMOOTH_ORDER: missing s_wrms[0..3] or s_ep[0..3] staging of xsc0/1 & xsu0/1")

    # 6. R1_KLOOP_WP_XP0_COMPACT: kt_beg absorbed into wp, single xp0 pointer, 4 unroll-1 K-loops
    m_isu4 = re.search(r"\bif\s+constexpr\s*\(\s*IS_U4\s*\)\s*\{", clean_body)
    if not m_isu4:
        v.append("R1_KLOOP_WP_XP0_COMPACT: missing `if constexpr (IS_U4)` K-loop split")
    else:
        u4_end = find_matching_delim(clean_body, m_isu4.end() - 1, "{", "}")
        m_else = re.match(r"\s*else\s*\{", clean_body[u4_end + 1:]) if u4_end != -1 else None
        if not m_else:
            v.append("R1_KLOOP_WP_XP0_COMPACT: missing `else` (!IS_U4) branch")
        else:
            u8_ob = u4_end + 1 + m_else.end() - 1
            u8_end = find_matching_delim(clean_body, u8_ob, "{", "}")
            branches = [
                ("IS_U4", clean_body[m_isu4.end():u4_end]),
                ("!IS_U4", clean_body[u8_ob + 1:u8_end]),
            ]
            total_unroll1_loops = 0
            for bname, bsrc in branches:
                # wp pointer init must absorb kt_beg (or ks*k128_seg/k64_seg) and K-loops must NOT add kt_beg
                m_wp_init = re.search(r"const\s+uint4\s*\*\s*wp\s*=\s*([^;]+);", bsrc)
                if not m_wp_init:
                    v.append(f"R1_KLOOP_WP_XP0_COMPACT: {bname} missing `const uint4* wp = ...;`")
                elif not re.search(r"\b(?:kt_beg|ks)\b", m_wp_init.group(1)):
                    v.append(
                        f"R1_KLOOP_WP_XP0_COMPACT: {bname} `wp` base init does not absorb `kt_beg`/`ks` "
                        "(keeps live `kt_beg` VGPR across K-loop!)"
                    )
                if re.search(r"\bconst\s+uint32_t\s*\*\s*xp1\s*=", bsrc):
                    v.append(
                        f"R1_KLOOP_WP_XP0_COMPACT: {bname} still allocates separate `xp1` pointer "
                        "(collapse to single `xp0` with +256 offset!)"
                    )
                # Inspect every `#pragma unroll 1` K-loop inside branch
                loops_in_b = 0
                for lm in re.finditer(r"#\s*pragma\s+unroll\s+1\s*\n\s*for\s*\(\s*int\s+kt\b[^{]*\{", bsrc):
                    loops_in_b += 1
                    lb_end = find_matching_delim(bsrc, lm.end() - 1, "{", "}")
                    lbody = bsrc[lm.end():lb_end] if lb_end != -1 else ""
                    if re.search(r"\bkt_beg\b", lbody):
                        v.append(
                            f"R1_KLOOP_WP_XP0_COMPACT: {bname} K-loop #{loops_in_b} still references `kt_beg` "
                            "inside loop body (absorb kt_beg into wp base!)"
                        )
                if loops_in_b != 2:
                    v.append(f"R1_KLOOP_WP_XP0_COMPACT: {bname} expected 2 `#pragma unroll 1` K-loops, got {loops_in_b}")
                total_unroll1_loops += loops_in_b
                if not re.search(r"k_half\s*\+\s*k_sub", bsrc):
                    v.append(f"R1_KLOOP_WP_XP0_COMPACT: {bname} missing Pass 0->1 cross-barrier prefetch `k_half + k_sub`")
            if total_unroll1_loops != 4:
                v.append(f"R1_KLOOP_WP_XP0_COMPACT: expected 4 total `#pragma unroll 1` K-loops, got {total_unroll1_loops}")

    return v


def audit_r2_qsa_mixed_prep(repack_hip_src: str, repack_hpp_src: str) -> List[str]:
    """Audit R2: QSA fused kernel VGPR<=64 & SGPR<=240 compaction + `n_rot > 128` IDX guard."""
    v: List[str] = []

    # 1. R2_SLIM_KERNEL_ARGS: Host ImmaQsaMixedPrepDesc untouched + internal slim kernel args
    hpp_desc = extract_named_struct_body(repack_hpp_src, "ImmaQsaMixedPrepDesc")
    if hpp_desc is None:
        v.append("R2_SLIM_KERNEL_ARGS: host `struct ImmaQsaMixedPrepDesc` missing in imma_repack.hpp")
    else:
        hpp_body = hpp_desc[0]
        required_host_fields = (
            "ImmaGrMatDesc wq", "ImmaGrMatDesc wk", "ImmaGrMatDesc wv", "ImmaGrMatDesc widx",
            "has_idx", "qg_out", "q_out", "q_norm", "k_norm",
            "k_codes", "k_scales", "v_codes", "v_scales",
            "idx_k_norm", "idx_raw_ring", "idx_pool", "idx_block",
            "n_rot", "theta_scale", "pos", "turn0", "rows", "eps", "at", "hot_k", "hot_v",
        )
        for fld in required_host_fields:
            if not re.search(rf"\b{re.escape(fld)}\b", hpp_body):
                v.append(f"R2_SLIM_KERNEL_ARGS: host ImmaQsaMixedPrepDesc ABI altered (missing `{fld}`)")

    kern = extract_function_block(repack_hip_src, r"\bimma_qsa_mixed_prep_rN_kernel\s*\(")
    launcher = extract_function_block(repack_hip_src, r"\bbool\s+imma_qsa_mixed_prep_rN\s*\(")
    c64_fn = extract_function_block(repack_hip_src, r"\bqsa_c64_accum_one_pass\s*\(")
    saw4_fn = extract_function_block(repack_hip_src, r"\bqsa_saw4_encode_convergent\s*\(")
    if kern is None:
        return v + ["R2_UNIFIED_2PASS_SKELETON: imma_qsa_mixed_prep_rN_kernel not found"]
    if launcher is None:
        return v + ["R2_NROT_128_GUARD: bool imma_qsa_mixed_prep_rN launcher not found"]

    k_hdr, k_body, k_pos, _ = kern
    l_hdr, l_body, l_pos, _ = launcher

    # Check kernel argument struct is NOT the bloated host `ImmaQsaMixedPrepDesc`
    m_karg = re.search(r"imma_qsa_mixed_prep_rN_kernel\s*\(\s*(?:const\s+)?([A-Za-z_]\w*)\s+(\w+)\s*\)", k_hdr)
    if not m_karg:
        v.append("R2_SLIM_KERNEL_ARGS: cannot parse slim kernel arg struct type in imma_qsa_mixed_prep_rN_kernel(...)")
    else:
        karg_type = m_karg.group(1)
        if karg_type == "ImmaQsaMixedPrepDesc":
            v.append(
                "R2_SLIM_KERNEL_ARGS: kernel still takes full host `ImmaQsaMixedPrepDesc` by value "
                "(446 SGPR bloat — introduce slim `QsaKernelArgs` + `QsaMatSlim`!)"
            )
        else:
            karg_struct = extract_named_struct_body(repack_hip_src, karg_type)
            if karg_struct is None:
                v.append(f"R2_SLIM_KERNEL_ARGS: slim arg struct `{karg_type}` definition not found in imma_repack.hip")
            else:
                ks_body = karg_struct[0]
                if "ImmaGrMatDesc" in ks_body:
                    v.append(
                        f"R2_SLIM_KERNEL_ARGS: `{karg_type}` still embeds bloated `ImmaGrMatDesc` "
                        "(must use slim matrix struct dropping n_in/n_out/n_out_padded/is_u3/smooth_off!)"
                    )
                # Inspect slim matrix struct type referenced by wq/wk/wv/widx inside karg_type
                m_mat_t = re.search(r"\b([A-Za-z_]\w*)\s+wq\b", ks_body)
                if not m_mat_t:
                    v.append(f"R2_SLIM_KERNEL_ARGS: `{karg_type}` missing slim matrix field `wq`")
                else:
                    mat_struct = extract_named_struct_body(repack_hip_src, m_mat_t.group(1))
                    if mat_struct is None:
                        v.append(f"R2_SLIM_KERNEL_ARGS: slim matrix struct `{m_mat_t.group(1)}` definition not found")
                    else:
                        ms_body = mat_struct[0]
                        dead_fields = ("n_in", "n_out", "n_out_padded", "is_u3", "smooth_off")
                        found_dead = [df for df in dead_fields if re.search(rf"\b{df}\b", ms_body)]
                        if found_dead:
                            v.append(
                                f"R2_SLIM_KERNEL_ARGS: `{m_mat_t.group(1)}` retains dead host fields {found_dead}"
                            )
                        for req_f in ("base", "scales_off", "wsums_off", "out_scale", "is_u4"):
                            if not re.search(rf"\b{req_f}\b", ms_body):
                                v.append(f"R2_SLIM_KERNEL_ARGS: `{m_mat_t.group(1)}` missing required field `{req_f}`")
                        # Poka-yoke narrowing guard: if scales_off/wsums_off are narrowed from size_t to uint32_t,
                        # host entry MUST range-check against UINT32_MAX / 0xFFFFFFFF to prevent silent 64->32 truncation!
                        narrows_u32 = bool(re.search(r"\buint32_t\s+(?:scales_off|wsums_off)\b", ms_body))
                        if narrows_u32:
                            clean_l_pre = strip_cpp_comments(l_body, blank_strings=True)
                            has_u32_guard = bool(
                                re.search(
                                    r"(?:scales_off|wsums_off)[^;]*(?:0x[fF]{8}[uUlL]*|UINT32_MAX|numeric_limits\s*<\s*uint32_t\s*>::max\s*\(\s*\)|>>\s*32)",
                                    clean_l_pre,
                                )
                            )
                            if not has_u32_guard:
                                v.append(
                                    f"R2_SLIM_KERNEL_ARGS: `{m_mat_t.group(1)}` narrows `scales_off`/`wsums_off` "
                                    "from `size_t` to `uint32_t` without host-side 32-bit overflow guard in "
                                    "`imma_qsa_mixed_prep_rN` (silent >4 GiB truncation risk!)"
                                )
                # Check dead fields aren't pasted at top level of karg_type either (like unused `rows`)
                try:
                    aggs = collect_named_aggregates(repack_hip_src, {})
                    if karg_type in aggs:
                        sz_bytes = aggs[karg_type][0]
                        if sz_bytes > 288:
                            v.append(f"R2_SLIM_KERNEL_ARGS: `{karg_type}` size={sz_bytes} B exceeds 288 B slim budget")
                except Exception:
                    pass

    # 2. R2_C64_UNPACK_SERIAL: eliminate 8-way simultaneous `l0..l3, h0..h3` in `qsa_c64_accum_one_pass`
    if c64_fn is None:
        v.append("R2_C64_UNPACK_SERIAL: qsa_c64_accum_one_pass not found")
    else:
        _, c64_body, _, _ = c64_fn
        clean_c64 = strip_cpp_comments(c64_body, blank_strings=True)
        m_c64_u4 = re.search(r"\bif\s*\(\s*is_u4\s*\)\s*\{", clean_c64)
        if not m_c64_u4:
            v.append("R2_C64_UNPACK_SERIAL: missing `if (is_u4)` branch in qsa_c64_accum_one_pass")
        else:
            u4_cb = find_matching_delim(clean_c64, m_c64_u4.end() - 1, "{", "}")
            u4_blk = clean_c64[m_c64_u4.end():u4_cb] if u4_cb != -1 else ""
            # Count max consecutive `0x0F0F0F0Fu` masks issued before a `__dp4a` consumes them
            tokens = list(re.finditer(r"(0x0[fF]0[fF]0[fF]0[fF][uU]?|\b__dp4a\b)", u4_blk))
            max_unconsumed_masks = 0
            cur_masks = 0
            for tm in tokens:
                if tm.group(0).lower().startswith("0x"):
                    cur_masks += 1
                    max_unconsumed_masks = max(max_unconsumed_masks, cur_masks)
                else:
                    cur_masks = 0
            if max_unconsumed_masks > 2:
                v.append(
                    f"R2_C64_UNPACK_SERIAL: qsa_c64_accum_one_pass holds {max_unconsumed_masks} concurrent "
                    "U4 mask VGPRs before __dp4a (max allowed <= 2 — unpack one uint32_t word at a time!)"
                )
            if not re.search(r"#\s*pragma\s+unroll\s+1", u4_blk):
                v.append("R2_C64_UNPACK_SERIAL: qsa_c64_accum_one_pass is_u4 K-loop missing `#pragma unroll 1`")

    # 3. R2_UNIFIED_2PASS_SKELETON: launch_bounds(256, 4), unified 2-Pass skeleton, xsc/xsu in SMEM, SMEM <= 2,540 B
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", k_hdr):
        v.append("R2_UNIFIED_2PASS_SKELETON: imma_qsa_mixed_prep_rN_kernel must use `__launch_bounds__(256, 4)` (not 2)")

    clean_k = strip_cpp_comments(k_body, blank_strings=True)
    c64_calls = re.findall(r"\bqsa_c64_accum_one_pass\s*(?:<[^>]+>)?\s*\(", clean_k)
    if len(c64_calls) == 0 or len(c64_calls) > 8:
        v.append(
            f"R2_UNIFIED_2PASS_SKELETON: expected 1..8 `qsa_c64_accum_one_pass` call sites in unified "
            f"2-Pass skeleton, found {len(c64_calls)} (5-role copy-paste bloat!)"
        )
    swap_sites = re.findall(r"\bsm\.sx\s*\[\s*tid\s*\]\s*=\s*q0_hi\b", clean_k)
    if len(swap_sites) != 1:
        v.append(
            f"R2_UNIFIED_2PASS_SKELETON: expected exactly 1 unified Pass0->Pass1 `sm.sx[tid] = q0_hi` "
            f"swap site across all 5 roles, found {len(swap_sites)}"
        )

    # Check CTA-uniform xsc/xsu parked in SMEM (brace-balanced extraction handles `__shared__ struct { ... };`)
    shared_decls: List[str] = []
    scan_pos = 0
    for sm_m in re.finditer(r"\b__shared__\b", clean_k):
        if sm_m.start() < scan_pos:
            continue
        j = sm_m.end()
        while j < len(clean_k):
            if clean_k[j] == "{":
                cb = find_matching_delim(clean_k, j, "{", "}")
                if cb == -1:
                    j = len(clean_k)
                    break
                j = cb + 1
                continue
            if clean_k[j] == ";":
                shared_decls.append(clean_k[sm_m.start():j + 1])
                scan_pos = j + 1
                break
            j += 1
    shared_blob = "\n".join(shared_decls)
    has_smem_xsc = bool(
        re.search(r"\b(?:s_xsc|xsc|sc)\s*\[\s*2\s*\]", shared_blob)
        and re.search(r"\b(?:s_xsu|xsu|su)\s*\[\s*2\s*\]", shared_blob)
    )
    if not has_smem_xsc:
        v.append(
            "R2_UNIFIED_2PASS_SKELETON: CTA-uniform `xsc[2]` / `xsu[2]` must be staged in `__shared__` "
            "memory (frees 4 live VGPRs across the unified 2-Pass K-loop!)"
        )

    # Static SMEM strictly <= 2,540 B for R=1 and R=2
    helper_bodies = [fn_t[1] for fn_t in (c64_fn, saw4_fn) if fn_t is not None]
    all_bodies = [k_body] + helper_bodies
    for r_val in (1, 2):
        try:
            total_b = 0
            all_ents: List[Tuple[str, int]] = []
            for bdy in all_bodies:
                sb, ents = compute_static_smem_bytes(bdy, {"R": r_val}, file_src=repack_hip_src)
                total_b += sb
                all_ents.extend(ents)
            if total_b == 0 or total_b > 2540:
                v.append(
                    f"R2_UNIFIED_2PASS_SKELETON: R={r_val} static SMEM={total_b} B exceeds 2,540 B "
                    f"(3 KiB S80 4-Cluster cliff!) entries={all_ents}"
                )
        except Exception as exc:
            v.append(f"R2_UNIFIED_2PASS_SKELETON: failed to compute R={r_val} static SMEM: {exc}")

    # 4. R2_SAW4_RUNTIME_AND_UNROLL1: runtime `bool half_only`, unroll-1 on c<4, 64-row archive & R==2 postproc
    if saw4_fn is None:
        v.append("R2_SAW4_RUNTIME_AND_UNROLL1: qsa_saw4_encode_convergent not found")
    else:
        s_hdr, s_body, _, _ = saw4_fn
        clean_s = strip_cpp_comments(s_body, blank_strings=True)
        if re.search(r"\btemplate\s*<\s*bool\b", s_hdr):
            v.append(
                "R2_SAW4_RUNTIME_AND_UNROLL1: qsa_saw4_encode_convergent must drop `template <bool HALF_ONLY>` "
                "and accept runtime `bool half_only` (merges K/V SAW4 code copies!)"
            )
        if not re.search(r"\bbool\s+\w*half\w*\b", s_hdr, re.IGNORECASE):
            v.append("R2_SAW4_RUNTIME_AND_UNROLL1: qsa_saw4_encode_convergent missing runtime `bool half_only` parameter")
        if re.search(r"\bqsa_saw4_encode_convergent\s*<", clean_k):
            v.append("R2_SAW4_RUNTIME_AND_UNROLL1: call sites still pass template arg `<true>/<false>` to qsa_saw4_encode_convergent")
        # 4-candidate loop `for (int c = 0; c < 4; ++c)` must have `#pragma unroll 1`
        m_c4 = re.search(r"for\s*\(\s*int\s+c\s*=\s*0\s*;\s*c\s*<\s*4\s*;\s*\+\+c\s*\)", clean_s)
        if not m_c4:
            v.append("R2_SAW4_RUNTIME_AND_UNROLL1: missing `for (int c = 0; c < 4; ++c)` in qsa_saw4_encode_convergent")
        else:
            pre_c4 = clean_s[max(0, m_c4.start() - 60):m_c4.start()]
            if not re.search(r"#\s*pragma\s+unroll\s+1\b", pre_c4):
                v.append(
                    "R2_SAW4_RUNTIME_AND_UNROLL1: `for (int c = 0; c < 4; ++c)` in qsa_saw4_encode_convergent "
                    "must use `#pragma unroll 1` (bare `#pragma unroll` explodes VGPRs!)"
                )

    # Every 64-row archive loop `for (int i = 0; i < 63|64; ++i)` must carry `#pragma unroll 1`
    # (Wave M10-R4B narrowed to `i < 63` + register-direct 64th row encode to avoid global read-back).
    arch_loops = list(re.finditer(r"for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*(?:63|64)\s*;\s*\+\+\1\s*\)", clean_k))
    if len(arch_loops) < 2:
        v.append(f"R2_SAW4_RUNTIME_AND_UNROLL1: expected >=2 64-row archive loops (K & V), found {len(arch_loops)}")
    for idx_a, am in enumerate(arch_loops):
        pre_a = clean_k[max(0, am.start() - 60):am.start()]
        if not re.search(r"#\s*pragma\s+unroll\s+1\b", pre_a):
            v.append(f"R2_SAW4_RUNTIME_AND_UNROLL1: 64-row hot-tail archive loop #{idx_a + 1} missing `#pragma unroll 1`")

    # R==2 heavy post-processing (K & V at minimum) must NOT unroll two separate calls to finish_k_row/finish_v_half_row
    for fn_lbl in ("finish_k_row", "finish_v_half_row"):
        # Exclude lambda declaration itself; count actual invocations `fn_lbl(`
        calls = [
            m for m in re.finditer(rf"\b{fn_lbl}\s*\(", clean_k)
            if not re.search(r"=\s*\[", clean_k[max(0, m.start() - 20):m.start()])
        ]
        if len(calls) >= 2:
            v.append(
                f"R2_SAW4_RUNTIME_AND_UNROLL1: `{fn_lbl}` is still invoked {len(calls)} times unrolled "
                "(collapse R==2 post-processing into `#pragma unroll 1 for (int ri = 0; ri < R; ++ri)`!)"
            )
    r_loops = list(re.finditer(
        r"#\s*pragma\s+unroll\s+1\s*\n\s*for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*R\s*;\s*\+\+\1\s*\)\s*\{",
        clean_k,
    ))
    if len(r_loops) < 2:
        v.append(
            f"R2_SAW4_RUNTIME_AND_UNROLL1: expected >=2 `#pragma unroll 1 for (int ri = 0; ri < R; ++ri)` "
            f"post-processing loops (K/V/Q/IDX), found {len(r_loops)}"
        )
    # R==2 SMEM union live safety inside EVERY `for (int ri = 0; ri < R; ++ri)` loop:
    for lm in re.finditer(r"for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*R\s*;\s*\+\+\1\s*\)\s*\{", clean_k):
        lvar = lm.group(1)
        lb = find_matching_delim(clean_k, lm.end() - 1, "{", "}")
        if lb == -1:
            continue
        lbody = clean_k[lm.end():lb]
        reads_f256 = bool(re.search(rf"\bsm\.f256\s*\[\s*{re.escape(lvar)}\s*\]", lbody))
        uses_saw = bool(re.search(r"\bsm\.saw\b|\bkQsaSign1\b|\bqsa_saw4_encode_convergent\b", lbody))
        if reads_f256 and uses_saw:
            v.append(
                f"R2_SAW4_RUNTIME_AND_UNROLL1: SMEM union clobber bug — `for (int {lvar} = 0; {lvar} < R; ++{lvar})` "
                "reads `sm.f256[{lvar}]` while overwriting aliased `sm.saw`!"
            )

    # 5. R2_NROT_128_GUARD: host entry rejects `d.has_idx && d.n_rot > 128`, keeps `d.n_rot > 256` for non-IDX
    clean_l = strip_cpp_comments(l_body, blank_strings=True)
    has_direct_guard = bool(re.search(
        r"\bif\s*\(\s*(?:d\.has_idx\s*&&\s*d\.n_rot\s*>\s*128|d\.n_rot\s*>\s*128\s*&&\s*d\.has_idx)\s*\)\s*return\s+false\s*;",
        clean_l,
    ))
    has_scoped_guard = False
    m_hidx = re.search(r"\bif\s*\(\s*d\.has_idx\s*\)\s*\{", clean_l)
    if m_hidx:
        hb = find_matching_delim(clean_l, m_hidx.end() - 1, "{", "}")
        if hb != -1:
            hblk = clean_l[m_hidx.end():hb]
            if re.search(r"\bd\.n_rot\s*>\s*128\b[^;]*return\s+false\s*;", hblk, re.DOTALL):
                has_scoped_guard = True
    if not (has_direct_guard or has_scoped_guard):
        v.append(
            "R2_NROT_128_GUARD: host `imma_qsa_mixed_prep_rN` missing `if (d.has_idx && d.n_rot > 128) return false;` "
            "(prevents 128-dim sm.saw.sv[0][tid + half] OOB in Role 3 IDX!)"
        )
    # Anti-overkill check: must NOT unconditionally reject `n_rot > 128` for non-IDX layers!
    if re.search(r"\bif\s*\([^)]*d\.n_rot\s*<\s*0\s*\|\|\s*d\.n_rot\s*>\s*128\b", clean_l):
        v.append(
            "R2_NROT_128_GUARD: unconditionally rejecting `d.n_rot > 128` breaks non-IDX QSA layers "
            "with `128 < n_rot <= 256` (must guard ONLY when `d.has_idx`!)"
        )

    # 6. R2_M6C_INVARIANTS_PRESERVED
    combined = "\n".join(all_bodies)
    if not is_pos_under_musa_build(repack_hip_src, k_pos) or not is_pos_under_musa_build(repack_hip_src, l_pos):
        v.append("R2_M6C_INVARIANTS_PRESERVED: QSA kernel/launcher must stay under `#if defined(__MUSA_BUILD__)`")
    lmem_hits: List[str] = []
    for bdy in all_bodies:
        lmem_hits.extend(find_local_stack_arrays(bdy))
    if lmem_hits:
        v.append(f"R2_M6C_INVARIANTS_PRESERVED: forbidden local stack arrays (LMEM): {lmem_hits}")
    atomics = _ATOMIC_RE.findall(combined)
    if atomics:
        v.append(f"R2_M6C_INVARIANTS_PRESERVED: forbidden atomics: {sorted(set(atomics))}")
    if "__ballot_sync" not in combined:
        v.append("R2_M6C_INVARIANTS_PRESERVED: missing zero-atomic `__ballot_sync`")
    div_syncs: List[str] = []
    for bdy in all_bodies:
        div_syncs.extend(find_divergent_syncthreads(bdy))
    if div_syncs:
        v.append(f"R2_M6C_INVARIANTS_PRESERVED: thread-divergent __syncthreads(): {div_syncs}")
    if not re.search(r"1\.0f\s*/\s*sqrtf\s*\(", combined) or "rsqrtf(" not in combined:
        v.append("R2_M6C_INVARIANTS_PRESERVED: missing Q/K `1.0f/sqrtf` or IDX `rsqrtf`")
    if not re.search(r"0x7c00u?", combined, re.IGNORECASE):
        v.append("R2_M6C_INVARIANTS_PRESERVED: missing `0x7c00u` non-finite sentinel")
    if not (re.search(r"&\s*63\s*\)\s*==\s*63", combined) and re.search(r"-\s*63\b", combined)):
        v.append("R2_M6C_INVARIANTS_PRESERVED: missing `(pos & 63) == 63` 64-row archive")
    clean_file = strip_cpp_comments(repack_hip_src, blank_strings=True)
    for tag, exp_tbl in (("Sign1", K_SIGN1), ("Sign2", K_SIGN2)):
        for tm in re.finditer(rf"\b(k\w*{tag})\s*\[\s*128\s*\]\s*=\s*\{{([^}}]+)\}}", clean_file):
            vals = tuple(int(tok) for tok in re.findall(r"-?\d+", tm.group(2)))
            if vals != exp_tbl:
                v.append(f"R2_M6C_INVARIANTS_PRESERVED: {tm.group(1)}[128] deviates from canonical {tag}")

    return v


def audit_r3_m6c_weak_abi(tq_seams_src: str, gm_seams_src: str) -> List[str]:
    """Audit R3: `seams_cuda.cpp` weak symbol fix, 39-param C ABI parity, and weak-first binding."""
    v: List[str] = []
    tq_clean = strip_cpp_comments(tq_seams_src, blank_strings=False)

    # 1. R3_NO_GROUPED_MOE_INCLUDE: zero `#include` of grouped-moe headers
    for inc in re.finditer(r'^\s*#\s*include\s*[<"]([^">]+)[">]', tq_clean, re.MULTILINE):
        hdr = inc.group(1)
        if any(tok in hdr for tok in ("grouped-moe", "grouped_moe", "imma_repack", "imma_u4", "musa_sym_pp")):
            v.append(f"R3_NO_GROUPED_MOE_INCLUDE: forbidden header include '{hdr}' in turboquant-kv/src/seams_cuda.cpp")

    # 2. R3_WEAK_DECL_UNDER_MUSA: `extern "C" __attribute__((weak)) bool herd_imma_qsa_mixed_prep_rN(...) noexcept;`
    weak_sig = extract_c_abi_signature(tq_seams_src, "herd_imma_qsa_mixed_prep_rN", require_weak=True)
    if weak_sig is None:
        v.append(
            'R3_WEAK_DECL_UNDER_MUSA: seams_cuda.cpp missing `extern "C" __attribute__((weak)) '
            "bool herd_imma_qsa_mixed_prep_rN(...) noexcept;` declaration"
        )
    else:
        if not weak_sig["is_extern_c"]:
            v.append('R3_WEAK_DECL_UNDER_MUSA: weak declaration missing `extern "C"` linkage')
        if not weak_sig["under_musa"]:
            v.append("R3_WEAK_DECL_UNDER_MUSA: weak declaration must be guarded under `#if defined(__MUSA_BUILD__)`")
        if not weak_sig["noexcept"]:
            v.append("R3_ABI_39_PARAMS_EXACT: weak declaration missing `noexcept` specifier")

    # 3. R3_ABI_39_PARAMS_EXACT: exact 39-param canonical type match against grouped-moe/src/seams.cpp
    exp_sig = extract_c_abi_signature(gm_seams_src, "herd_imma_qsa_mixed_prep_rN", require_weak=False)
    if exp_sig is None or not exp_sig["is_def"]:
        v.append("R3_ABI_39_PARAMS_EXACT: cannot locate export definition `herd_imma_qsa_mixed_prep_rN` in grouped-moe/src/seams.cpp")
    else:
        exp_params = exp_sig["params"]
        if len(exp_params) != 39:
            v.append(f"R3_ABI_39_PARAMS_EXACT: grouped-moe export expected 39 params, found {len(exp_params)}")
        if weak_sig is not None:
            weak_params = weak_sig["params"]
            if len(weak_params) != 39:
                v.append(
                    f"R3_ABI_39_PARAMS_EXACT: seams_cuda.cpp weak decl has {len(weak_params)} params "
                    f"(expected 39 matching grouped-moe/src/seams.cpp!)"
                )
            else:
                mismatches = [
                    f"param#{i}: weak='{wp}' vs export='{ep}'"
                    for i, (wp, ep) in enumerate(zip(weak_params, exp_params))
                    if wp != ep
                ]
                if mismatches:
                    v.append(f"R3_ABI_39_PARAMS_EXACT: 39-param C ABI mismatch: {'; '.join(mismatches[:6])}")

    # 4. R3_WEAK_FIRST_DLSYM_FALLBACK: q4attn resolves weak symbol FIRST, falls back to dlsym only when null
    q4_fn = extract_function_block(tq_seams_src, r"\bvoid\s+q4attn\s*\(")
    if q4_fn is None:
        v.append("R3_WEAK_FIRST_DLSYM_FALLBACK: cannot locate `void q4attn(...)` in seams_cuda.cpp")
    else:
        _, q4_body, _, _ = q4_fn
        m_lin = re.search(r"\be->lin_mixed\s*\(", q4_body)
        pre_lin = q4_body[:m_lin.start()] if m_lin else q4_body
        m_dlsym = re.search(
            r'dlsym\s*\(\s*RTLD_DEFAULT\s*,\s*"herd_imma_qsa_mixed_prep_rN"\s*\)',
            pre_lin,
        )
        if not m_dlsym:
            v.append(
                'R3_WEAK_FIRST_DLSYM_FALLBACK: missing `dlsym(RTLD_DEFAULT, "herd_imma_qsa_mixed_prep_rN")` '
                "fallback before e->lin_mixed in q4attn"
            )
        # Look for direct weak symbol reference (unquoted identifier) BEFORE dlsym fallback
        pre_blank = strip_cpp_comments(pre_lin, blank_strings=True)
        weak_ref_m = re.search(r"(?:&\s*)?\bherd_imma_qsa_mixed_prep_rN\b", pre_blank)
        if not weak_ref_m:
            v.append(
                "R3_WEAK_FIRST_DLSYM_FALLBACK: q4attn does not reference weak symbol "
                "`herd_imma_qsa_mixed_prep_rN` directly (pure dlsym yields 0% hit without -rdynamic!)"
            )
        elif m_dlsym:
            # Verify weak symbol check/take happens BEFORE dlsym fallback, and dlsym is conditional (`? ... :` or `if (!fn)`)
            dlsym_pos_blank = re.search(r"\bdlsym\s*\(\s*RTLD_DEFAULT\s*,", pre_blank)
            if dlsym_pos_blank and weak_ref_m.start() > dlsym_pos_blank.start():
                v.append(
                    "R3_WEAK_FIRST_DLSYM_FALLBACK: weak symbol reference appears AFTER dlsym "
                    "(must prioritize weak symbol and fall back to dlsym only when null!)"
                )
            elif dlsym_pos_blank:
                between = pre_blank[weak_ref_m.start():dlsym_pos_blank.start()]
                is_conditional = bool(
                    re.search(r"\?[^;]*:", between, re.DOTALL)
                    or re.search(r"\bif\s*\(\s*!\s*\w+", between)
                    or re.search(r"\bif\s*\(\s*(?:&\s*)?\w+\s*\)\s*return\b", between)
                    or re.search(r"\|\|", between)
                )
                if not is_conditional:
                    v.append(
                        "R3_WEAK_FIRST_DLSYM_FALLBACK: dlsym fallback is not guarded by weak-symbol null check "
                        "(e.g. `herd_imma_qsa_mixed_prep_rN ? &herd_imma_qsa_mixed_prep_rN : reinterpret_cast<...>(dlsym(...))`)"
                    )

    return v


# =============================================================================
# 3. IEEE-754 float32 / FP16 Helpers & Guarded SMEM Union / Bounded Array
# =============================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_sub(a: float, b: float) -> float:
    return f32(f32(a) - f32(b))


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def f32_div(a: float, b: float) -> float:
    return f32(f32(a) / f32(b))


def f32_fma(a: float, b: float, c: float) -> float:
    return f32(math.fma(f32(a), f32(b), f32(c)) if hasattr(math, "fma") else (float(f32(a)) * float(f32(b)) + float(f32(c))))


def f32_sqrt(x: float) -> float:
    return f32(math.sqrt(f32(x)))


def f32_rsqrt(x: float) -> float:
    return f32(1.0 / math.sqrt(f32(x)))


def f32_exp(x: float) -> float:
    return f32(math.exp(f32(x)))


def float2int_rn(x: float) -> int:
    return int(round(f32(x)))  # Python round() uses IEEE round-to-nearest-even


def f32_to_fp16_bits(x: float) -> int:
    val = f32(x)
    if math.isnan(val):
        return 0x7E00
    if math.isinf(val):
        return 0xFC00 if math.copysign(1.0, val) < 0 else 0x7C00
    try:
        return struct.unpack("<H", struct.pack("<e", val))[0]
    except OverflowError:
        return 0xFC00 if math.copysign(1.0, val) < 0 else 0x7C00


def fp16_bits_to_f32(bits: int) -> float:
    return f32(struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0])


def dp4a_u8(a: int, b: int, acc: int) -> int:
    s = acc & 0xFFFFFFFF
    for sh in (0, 8, 16, 24):
        s = (s + (((a >> sh) & 0xFF) * ((b >> sh) & 0xFF))) & 0xFFFFFFFF
    return s


def pack4_u8(vals: Sequence[float], qinv: float) -> Tuple[int, int]:
    w = 0
    lsum = 0
    for i, x in enumerate(vals):
        q = max(-127, min(127, float2int_rn(f32_mul(x, qinv)))) + 128
        w |= (q & 0xFF) << (8 * i)
        lsum += q
    return w, lsum


def apply_smooth_f4(vals: Sequence[float], smooth_fp16: Sequence[int]) -> List[float]:
    return [f32_mul(vals[i], fp16_bits_to_f32(smooth_fp16[i])) for i in range(4)]


class SmemUnionClobberError(AssertionError):
    """Raised when a simulated kernel reads aliased `sm.f256` after `sm.saw` overwrote the union."""


class SmemOobError(IndexError):
    """Raised when IDX RoPE accesses `sm.saw.sv[0][idx]` with `idx >= 128`."""


class GuardedSmemUnion:
    """Active poison detector modeling the `sm.f256` <-> `sm.saw` SMEM union."""

    def __init__(self) -> None:
        self._owner: str = "sx"
        self.f256: List[List[float]] = [[0.0] * 256 for _ in range(2)]
        self.sv: List[List[float]] = [[0.0] * 128 for _ in range(2)]

    def write_f256(self, r: int, idx: int, val: float) -> None:
        self._owner = "f256"
        self.f256[r][idx] = f32(val)

    def read_f256(self, r: int, idx: int) -> float:
        if self._owner != "f256":
            raise SmemUnionClobberError(
                f"Read sm.f256[{r}][{idx}] while SMEM union is owned/clobbered by `{self._owner}`!"
            )
        return self.f256[r][idx]

    def write_saw_sv(self, sub: int, idx: int, val: float) -> None:
        if not (0 <= idx < 128):
            raise SmemOobError(f"sm.saw.sv[{sub}][{idx}] out of 128-element bounds!")
        if self._owner == "f256":
            # Poison f256 on ownership transition to simulate real hardware union clobber
            self.f256 = [[float("nan")] * 256 for _ in range(2)]
        self._owner = "saw"
        self.sv[sub][idx] = f32(val)

    def read_saw_sv(self, sub: int, idx: int) -> float:
        if not (0 <= idx < 128):
            raise SmemOobError(f"sm.saw.sv[{sub}][{idx}] out of 128-element bounds!")
        if self._owner != "saw":
            raise SmemUnionClobberError(f"Read sm.saw.sv[{sub}][{idx}] while owner is `{self._owner}`!")
        return self.sv[sub][idx]


# =============================================================================
# 4. Oracle Models: R1 (GR 20x4x256_r2), R2 (QSA Unified 2-Pass & IDX Guard), R3 (Weak Bind)
# =============================================================================

def sim_gr_down_r2(
    *,
    is_u4: bool,
    write_prev: bool,
    m_rows: int,
    sub_g: int,
    r_io: List[List[float]],          # [m_rows][2048]
    block_out: List[List[float]],     # [m_rows][2048]
    prev_inj: List[float],            # [m_rows]
    w_norm: List[float],              # [2048]
    w_smooth: Optional[List[int]],    # optional [2048] fp16 bits
    weights_u32: List[List[int]],     # [16][k_words]: 16 output rows x (256 u4 words or 512 u8 words)
    eps: float = 1e-6,
    mode: str = "reference",          # "reference" | "r1_compact" | "bug_right_assoc" | "bug_cf03"
) -> Tuple[List[List[float]], List[List[float]]]:
    """
    Bit-exact IEEE-754 float32 simulator of `imma_gr_fused_norm_down_20x4x256_r2_kernel` for one
    CTA `(sub_g, ks, row_base)` covering 16 output channels and `m_rows in {1, 2}` rows.
    Returns `(gr_xn_out[m_rows][2048], partials_out[m_rows][16])`.
    """
    assert m_rows in (1, 2)
    gr_xn: List[List[float]] = [[-999.0] * 2048 for _ in range(m_rows)]
    sx_lo: List[List[int]] = [[0x80808080] * 256 for _ in range(2)]
    sx_hi: List[List[int]] = [[0x80808080] * 256 for _ in range(2)]
    xsc = [0.0, 0.0]
    xsu = [0, 0]

    for ri in range(m_rows):
        c0 = [list(map(f32, r_io[ri][t * 4:(t + 1) * 4])) for t in range(256)]
        c1 = [list(map(f32, r_io[ri][(256 + t) * 4:(257 + t) * 4])) for t in range(256)]
        if write_prev:
            gw = f32_mul(2.0, f32_div(1.0, f32_add(1.0, f32_exp(f32_mul(-f32(prev_inj[ri]), 0.25)))))
            for t in range(256):
                a0 = [f32(block_out[ri][t * 4 + j]) for j in range(4)]
                for j in range(4):
                    c0[t][j] = f32_fma(a0[j], gw, c0[t][j])
            for t in range(256):
                a1 = [f32(block_out[ri][(256 + t) * 4 + j]) for j in range(4)]
                for j in range(4):
                    c1[t][j] = f32_fma(a1[j], gw, c1[t][j])

        # Exact 16-warp Wave J3 reduction order (8 warps for c0, 8 warps for c1)
        s_wrms = [0.0] * 16
        for w in range(8):
            ss0_lanes = [
                f32_add(f32_add(f32_mul(c0[w * 32 + l][0], c0[w * 32 + l][0]),
                                f32_mul(c0[w * 32 + l][1], c0[w * 32 + l][1])),
                        f32_add(f32_mul(c0[w * 32 + l][2], c0[w * 32 + l][2]),
                                f32_mul(c0[w * 32 + l][3], c0[w * 32 + l][3])))
                for l in range(32)
            ]
            ss1_lanes = [
                f32_add(f32_add(f32_mul(c1[w * 32 + l][0], c1[w * 32 + l][0]),
                                f32_mul(c1[w * 32 + l][1], c1[w * 32 + l][1])),
                        f32_add(f32_mul(c1[w * 32 + l][2], c1[w * 32 + l][2]),
                                f32_mul(c1[w * 32 + l][3], c1[w * 32 + l][3])))
                for l in range(32)
            ]
            for off in (16, 8, 4, 2, 1):
                ss0_lanes = [f32_add(ss0_lanes[l], ss0_lanes[l ^ off]) for l in range(32)]
                ss1_lanes = [f32_add(ss1_lanes[l], ss1_lanes[l ^ off]) for l in range(32)]
            s_wrms[w] = ss0_lanes[0]
            s_wrms[8 + w] = ss1_lanes[0]
        ss_tot = s_wrms[0]
        for i in range(1, 16):
            ss_tot = f32_add(ss_tot, s_wrms[i])
        inv = f32_rsqrt(f32_add(f32_mul(ss_tot, f32(1.0 / 2048.0)), f32(eps)))

        q0_all: List[List[float]] = []
        q1_all: List[List[float]] = []
        for t in range(256):
            w0 = [f32(w_norm[t * 4 + j]) for j in range(4)]
            w1 = [f32(w_norm[(256 + t) * 4 + j]) for j in range(4)]
            if mode == "bug_right_assoc":
                x0 = [f32_mul(c0[t][j], f32_mul(inv, w0[j])) for j in range(4)]
                x1 = [f32_mul(c1[t][j], f32_mul(inv, w1[j])) for j in range(4)]
            else:
                # Both "reference" and "r1_compact" enforce strict left-associative `(c * inv) * w`
                x0 = [f32_mul(f32_mul(c0[t][j], inv), w0[j]) for j in range(4)]
                x1 = [f32_mul(f32_mul(c1[t][j], inv), w1[j]) for j in range(4)]
            if mode == "bug_cf03":
                if w_smooth is not None:
                    x0 = apply_smooth_f4(x0, w_smooth[t * 4:(t + 1) * 4])
                    x1 = apply_smooth_f4(x1, w_smooth[(256 + t) * 4:(257 + t) * 4])
                if sub_g == 0:
                    gr_xn[ri][t * 4:(t + 1) * 4] = x0
                    gr_xn[ri][(256 + t) * 4:(257 + t) * 4] = x1
                q0_all.append(x0)
                q1_all.append(x1)
            else:
                if sub_g == 0:
                    gr_xn[ri][t * 4:(t + 1) * 4] = x0
                    gr_xn[ri][(256 + t) * 4:(257 + t) * 4] = x1
                if w_smooth is not None:
                    q0_all.append(apply_smooth_f4(x0, w_smooth[t * 4:(t + 1) * 4]))
                    q1_all.append(apply_smooth_f4(x1, w_smooth[(256 + t) * 4:(257 + t) * 4]))
                else:
                    q0_all.append(x0)
                    q1_all.append(x1)

        amax = f32(0.0)
        for t in range(256):
            for val in q0_all[t] + q1_all[t]:
                av = f32(abs(val))
                if av > amax:
                    amax = av
        xsc[ri] = f32_mul(amax, f32(1.0 / 127.0)) if amax > 0.0 else f32(0.0)
        qinv = f32_div(127.0, amax) if amax > 0.0 else f32(0.0)
        tot_lsum = 0
        for t in range(256):
            if amax > 0.0:
                wlo, s0 = pack4_u8(q0_all[t], qinv)
                whi, s1 = pack4_u8(q1_all[t], qinv)
                sx_lo[ri][t] = wlo
                sx_hi[ri][t] = whi
                tot_lsum = (tot_lsum + s0 + s1) & 0xFFFFFFFF
            else:
                sx_lo[ri][t] = 0x80808080
                sx_hi[ri][t] = 0x80808080
                tot_lsum = (tot_lsum + 8 * 128) & 0xFFFFFFFF
        xsu[ri] = tot_lsum

    # 2-Pass K-Half dot product (exact integer accumulation)
    partials: List[List[float]] = [[0.0] * 16 for _ in range(m_rows)]
    for ch in range(16):
        dot0, dot1, wsum = 0, 0, 0
        if is_u4:
            # Pass 0: words 0..127 (each word unpacks lo/hi -> 2 x 4-byte dot against sx_lo)
            for p_idx, sx_cur in ((0, sx_lo), (1, sx_hi)):
                base_w = p_idx * 128
                for kt in range(8):
                    for lane_k4 in range(4):
                        for wi in range(4):
                            ww = weights_u32[ch][base_w + kt * 16 + wi * 4 + lane_k4]
                            lo = ww & 0x0F0F0F0F
                            hi = (ww >> 4) & 0x0F0F0F0F
                            ko = kt * 32 + wi * 8 + lane_k4
                            dot0 = dp4a_u8(lo, sx_cur[0][ko], dot0)
                            dot0 = dp4a_u8(hi, sx_cur[0][ko + 4], dot0)
                            dot1 = dp4a_u8(lo, sx_cur[1][ko], dot1)
                            dot1 = dp4a_u8(hi, sx_cur[1][ko + 4], dot1)
                            wsum = dp4a_u8(lo, 0x01010101, wsum)
                            wsum = dp4a_u8(hi, 0x01010101, wsum)
            for ri, dotv in ((0, dot0), (1, dot1)):
                if ri < m_rows:
                    sd = (dotv - (wsum << 7) - (xsu[ri] << 3) + (2048 << 10)) & 0xFFFFFFFF
                    if sd >= 0x80000000:
                        sd -= 0x100000000
                    partials[ri][ch] = f32_mul(f32(sd), xsc[ri])
        else:
            for p_idx, sx_cur in ((0, sx_lo), (1, sx_hi)):
                base_w = p_idx * 256
                for kt in range(16):
                    for lane_k4 in range(4):
                        for wi in range(4):
                            ww = weights_u32[ch][base_w + kt * 16 + wi * 4 + lane_k4]
                            ko = kt * 16 + wi * 4 + lane_k4
                            dot0 = dp4a_u8(ww, sx_cur[0][ko], dot0)
                            dot1 = dp4a_u8(ww, sx_cur[1][ko], dot1)
                            wsum = dp4a_u8(ww, 0x01010101, wsum)
            for ri, dotv in ((0, dot0), (1, dot1)):
                if ri < m_rows:
                    sd = (dotv - ((wsum + xsu[ri]) << 7) + 2048 * 16384) & 0xFFFFFFFF
                    if sd >= 0x80000000:
                        sd -= 0x100000000
                    partials[ri][ch] = f32_mul(f32(sd), xsc[ri])
    return gr_xn, partials


def qsa_host_validate(
    *,
    rows: int,
    has_idx: bool,
    n_rot: int,
    idx_block: int,
    mode: str = "r2_fixed",  # "r2_fixed" | "bug_no_nrot_guard" | "bug_overbroad_guard"
) -> bool:
    """Host entry validation model for `imma_qsa_mixed_prep_rN`."""
    if rows not in (1, 2):
        return False
    if has_idx:
        if idx_block <= 0 or idx_block > 31:
            return False
        if mode == "r2_fixed" and n_rot > 128:
            return False
    if mode == "bug_overbroad_guard":
        if n_rot < 0 or n_rot > 128 or (n_rot & 1) != 0:
            return False
    else:
        if n_rot < 0 or n_rot > 256 or (n_rot & 1) != 0:
            return False
    return True


def _saw4_encode_128(y_vec: List[float], bad: bool) -> Tuple[List[int], int]:
    """Bit-exact 128-dim 4-candidate MSE SAW4 encoder matching `qsa_saw4_encode_convergent`."""
    if bad:
        return [0] * 64, 0x7C00
    y = [f32(v) for v in y_vec]
    peak = f32(0.0)
    sq_sum = f32(0.0)
    # 4-warp tree reduction matching kernel
    wpk = [f32(0.0)] * 4
    wss = [f32(0.0)] * 4
    for w in range(4):
        p = f32(0.0)
        s = [f32_mul(y[w * 32 + l], y[w * 32 + l]) for l in range(32)]
        for l in range(32):
            av = f32(abs(y[w * 32 + l]))
            if av > p:
                p = av
        for off in (16, 8, 4, 2, 1):
            s = [f32_add(s[l], s[l ^ off]) for l in range(32)]
        wpk[w] = p
        wss[w] = s[0]
    peak = max(wpk)
    sq_sum = f32_add(f32_add(wss[0], wss[1]), f32_add(wss[2], wss[3]))
    rms = f32_sqrt(f32_mul(sq_sum, f32(1.0 / 128.0)))
    if peak == 0.0:
        best_bits = 0x3C00
    else:
        cands = [
            f32_mul(peak, f32(1.0 / 7.0)),
            f32_mul(peak, f32(0.85 / 7.0)),
            f32_mul(peak, f32(0.72 / 7.0)),
            f32_mul(K_RMS_STEP_MULT, rms),
        ]
        cand_bits: List[int] = []
        for c in cands:
            bits = f32_to_fp16_bits(min(c, f32(65504.0)))
            if (not math.isfinite(c)) or bits >= 0x7C00:
                bits = 0x7BFF
            elif bits == 0:
                bits = 0x0001
            cand_bits.append(bits)
        best_bits = cand_bits[0]
        best_err = float("inf")
        for bits in cand_bits:
            stored = fp16_bits_to_f32(bits)
            werr = [f32(0.0)] * 4
            for w in range(4):
                el = []
                for l in range(32):
                    yv = y[w * 32 + l]
                    mag = min(f32_div(f32(abs(yv)), stored), f32(7.0))
                    qi = min(7, float2int_rn(mag))
                    if yv < 0.0:
                        qi = -qi
                    diff = f32_sub(yv, f32_mul(f32(qi), stored))
                    el.append(f32_mul(diff, diff))
                for off in (16, 8, 4, 2, 1):
                    el = [f32_add(el[l], el[l ^ off]) for l in range(32)]
                werr[w] = el[0]
            tot = f32_add(f32_add(werr[0], werr[1]), f32_add(werr[2], werr[3]))
            if tot < best_err:
                best_err = tot
                best_bits = bits
    stored = fp16_bits_to_f32(best_bits)
    qs: List[int] = []
    for yv in y:
        mag = min(f32_div(f32(abs(yv)), stored), f32(7.0))
        qi = min(7, float2int_rn(mag))
        if yv < 0.0:
            qi = -qi
        qs.append(qi & 0xF)
    codes = [(qs[2 * i] | (qs[2 * i + 1] << 4)) & 0xFF for i in range(64)]
    return codes, best_bits


def _wht_128(raw_128: List[float], smem: GuardedSmemUnion, sub: int) -> Tuple[List[float], bool]:
    """128-point Rademacher WHT matching `imma_qsa_mixed_prep_rN_kernel`."""
    bad = any(not math.isfinite(v) for v in raw_128)
    x = [f32_mul(v, f32(K_SIGN1[i])) if math.isfinite(v) else f32(0.0) for i, v in enumerate(raw_128)]
    for st in (1, 2, 4, 8, 16):
        x = [f32_sub(x[i ^ st], x[i]) if (i & st) else f32_add(x[i], x[i ^ st]) for i in range(128)]
    for i in range(128):
        smem.write_saw_sv(sub, i, x[i])
    x = [
        f32_sub(smem.read_saw_sv(sub, i ^ 32), x[i]) if (i & 32) else f32_add(x[i], smem.read_saw_sv(sub, i ^ 32))
        for i in range(128)
    ]
    for i in range(128):
        smem.write_saw_sv(sub, i, x[i])
    x = [
        f32_sub(smem.read_saw_sv(sub, i ^ 64), x[i]) if (i & 64) else f32_add(x[i], smem.read_saw_sv(sub, i ^ 64))
        for i in range(128)
    ]
    y = [f32_mul(x[i], f32_mul(K_INV_SQRT_128, f32(K_SIGN2[i]))) for i in range(128)]
    if any(not math.isfinite(v) for v in y):
        bad = True
    return y, bad


def sim_qsa_role_unified(
    *,
    role: str,                 # "K" | "V" | "IDX" | "Q" | "GATE"
    rows: int,
    is_u4: bool,
    use_hot: bool,
    n_rot: int,
    idx_block: int,
    pos: int,
    turn0: int,
    f256_in: List[List[float]],    # [rows][256] (or [rows][128] for V/IDX, [rows][64] for GATE)
    norm_w: List[float],
    theta_scale: float = 0.99,
    eps: float = 1e-6,
    bug_union_clobber: bool = False,
) -> Dict[str, Any]:
    """
    Simulate unified 5-role post-GEMV path with `GuardedSmemUnion` and bounded 128-elem `sv[0]`.
    Validates R==2 union live safety, runtime `half_only` K/V SAW4, 64-row archive, and IDX n_rot<=128.
    """
    smem = GuardedSmemUnion()
    dim = 64 if role == "GATE" else (128 if role in ("V", "IDX") else 256)
    for r in range(rows):
        for i in range(dim):
            smem.write_f256(r, i, f256_in[r][i])

    if role == "GATE":
        return {"qg_out": [[smem.read_f256(r, i) for i in range(64)] for r in range(rows)]}

    if role == "Q":
        # Must snapshot norm+rope for ALL rows BEFORE touching sm.saw!
        pre_rows: List[List[float]] = []
        for r in range(rows):
            xr = [smem.read_f256(r, i) for i in range(256)]
            ss_w = [f32(0.0)] * 8
            for w in range(8):
                sl = [f32_mul(xr[w * 32 + l], xr[w * 32 + l]) for l in range(32)]
                for off in (16, 8, 4, 2, 1):
                    sl = [f32_add(sl[l], sl[l ^ off]) for l in range(32)]
                ss_w[w] = sl[0]
            ss = f32_add(f32_add(f32_add(ss_w[0], ss_w[1]), f32_add(ss_w[2], ss_w[3])),
                         f32_add(f32_add(ss_w[4], ss_w[5]), f32_add(ss_w[6], ss_w[7])))
            scale = f32_div(1.0, f32_sqrt(f32_add(f32_mul(ss, f32(1.0 / 256.0)), f32(eps))))
            half = n_rot >> 1
            out_r = [f32(0.0)] * 256
            for tid in range(256):
                if tid >= n_rot:
                    out_r[tid] = f32_mul(f32_mul(xr[tid], scale), norm_w[tid])
                else:
                    j = tid if tid < half else (tid - half)
                    theta = f32_mul(f32(turn0 + r), f32(math.pow(f32(theta_scale), f32(j))))
                    s_v, c_v = f32(math.sin(theta)), f32(math.cos(theta))
                    x0 = f32_mul(f32_mul(xr[j], scale), norm_w[j])
                    x1 = f32_mul(f32_mul(xr[j + half], scale), norm_w[j + half])
                    out_r[tid] = f32_sub(f32_mul(x0, c_v), f32_mul(x1, s_v)) if tid < half else f32_add(f32_mul(x0, s_v), f32_mul(x1, c_v))
            pre_rows.append(out_r)
        q_out = []
        for r in range(rows):
            y_lo, _ = _wht_128(pre_rows[r][:128], smem, 0)
            y_hi, _ = _wht_128(pre_rows[r][128:], smem, 1)
            q_out.append(y_lo + y_hi)
        return {"q_out": q_out}

    if role == "V":
        snaps = [] if bug_union_clobber else [[smem.read_f256(r, i) for i in range(128)] for r in range(rows)]
        v_codes, v_scales, hot_v = {}, {}, {}
        for r in range(rows):
            raw = [smem.read_f256(r, i) for i in range(128)] if bug_union_clobber else snaps[r]
            y, bad = _wht_128(raw, smem, 0)
            tpos = pos + r
            if use_hot:
                hot_v[tpos & 127] = [0x7C00 if bad else f32_to_fp16_bits(v) for v in y]
                if (tpos & 63) == 63:
                    # Archive simulated on target_pos slot
                    hy = [fp16_bits_to_f32(b) for b in hot_v[tpos & 127]]
                    hbad = any(not math.isfinite(v) for v in hy)
                    v_codes[tpos], v_scales[tpos] = _saw4_encode_128(hy, hbad)
            else:
                v_codes[tpos], v_scales[tpos] = _saw4_encode_128(y, bad)
        return {"v_codes": v_codes, "v_scales": v_scales, "hot_v": hot_v}

    if role == "K":
        snaps = [] if bug_union_clobber else [[smem.read_f256(r, i) for i in range(256)] for r in range(rows)]
        k_codes, k_scales, hot_k = {}, {}, {}
        for r in range(rows):
            xr = [smem.read_f256(r, i) for i in range(256)] if bug_union_clobber else snaps[r]
            y_lo, b0 = _wht_128(xr[:128], smem, 0)
            y_hi, b1 = _wht_128(xr[128:], smem, 1)
            tpos = pos + r
            if use_hot:
                hot_k[tpos & 127] = (
                    [0x7C00 if b0 else f32_to_fp16_bits(v) for v in y_lo] +
                    [0x7C00 if b1 else f32_to_fp16_bits(v) for v in y_hi]
                )
                if (tpos & 63) == 63:
                    hy0 = [fp16_bits_to_f32(b) for b in hot_k[tpos & 127][:128]]
                    k_codes[tpos], k_scales[tpos] = _saw4_encode_128(hy0, any(not math.isfinite(v) for v in hy0))
            else:
                k_codes[tpos], k_scales[tpos] = _saw4_encode_128(y_lo, b0)
        return {"k_codes": k_codes, "k_scales": k_scales, "hot_k": hot_k}

    if role == "IDX":
        snaps = [[smem.read_f256(r, i) for i in range(128)] for r in range(rows)]
        pool_out: Dict[int, List[float]] = {}
        ring: Dict[int, List[float]] = {}
        for r in range(rows):
            tpos = pos + r
            trn = turn0 + r
            if tpos % idx_block == idx_block - 1:
                m_vec = [f32_mul(snaps[r][i], f32(1.0 / float(idx_block))) for i in range(128)]
                ss = f32(0.0)
                for i in range(128):
                    ss = f32_add(ss, f32_mul(m_vec[i], m_vec[i]))
                inv = f32_rsqrt(f32_add(f32_mul(ss, f32(1.0 / 128.0)), f32(eps)))
                for tid in range(128):
                    smem.write_saw_sv(0, tid, f32_mul(f32_mul(m_vec[tid], inv), norm_w[tid]))
                half = n_rot >> 1
                dst = [f32(0.0)] * 128
                for tid in range(half):
                    theta = f32_mul(f32(trn - (idx_block - 1)), f32(math.pow(f32(theta_scale), f32(tid))))
                    s_v, c_v = f32(math.sin(theta)), f32(math.cos(theta))
                    x0 = smem.read_saw_sv(0, tid)
                    x1 = smem.read_saw_sv(0, tid + half)  # Raises SmemOobError if n_rot > 128!
                    dst[tid] = f32_sub(f32_mul(x0, c_v), f32_mul(x1, s_v))
                    dst[tid + half] = f32_add(f32_mul(x0, s_v), f32_mul(x1, c_v))
                for tid in range(n_rot, 128):
                    dst[tid] = smem.read_saw_sv(0, tid)
                pool_out[tpos // idx_block] = dst
            ring[tpos & 31] = list(snaps[r])
        return {"idx_pool": pool_out, "idx_raw_ring": ring}

    raise ValueError(f"Unknown role: {role}")


def resolve_m6c_symbol(
    weak_fn: Optional[str],
    dlsym_fn: Optional[str],
    *,
    use_weak_first: bool,
) -> Optional[str]:
    """Model static-link vs dynamic-link symbol binding in `turboquant-kv/src/seams_cuda.cpp`."""
    if use_weak_first:
        return weak_fn if weak_fn is not None else dlsym_fn
    return dlsym_fn


# =============================================================================
# 5. Closed-Loop Meta-QA: 2 Distinct-Style Golden Fixtures + 17 Single-Fault Mutants
# =============================================================================

_CANONICAL_39_PARAMS_A = """
    const void* wq_p, float wq_scale, int wq_n_in, int wq_n_out,
    const void* wk_p, float wk_scale, int wk_n_in, int wk_n_out,
    const void* wv_p, float wv_scale, int wv_n_in, int wv_n_out,
    const void* widx_p, float widx_scale, int widx_n_in, int widx_n_out,
    const float* x, float* qg_out, float* q_out,
    const float* q_norm, const float* k_norm,
    void* k_codes, uint16_t* k_scales, void* v_codes, uint16_t* v_scales,
    const float* idx_k_norm, float* idx_raw_ring, float* idx_pool,
    int idx_block, int n_rot, float theta_scale,
    long long pos, long long turn0, int rows, float eps,
    const long long* at, uint16_t* hot_k, uint16_t* hot_v,
    void* stream
""".strip()

_CANONICAL_39_PARAMS_B = """
    void const*, float, int, int,
    void const*, float, int, int,
    void const*, float, int, int,
    void const*, float, int, int,
    float const*, float*, float*,
    float const*, float const*,
    void*, std::uint16_t*, void*, std::uint16_t*,
    float const*, float*, float*,
    int, int, float,
    long long int, long long, int, float,
    long long const*, std::uint16_t*, std::uint16_t*,
    void*
""".strip()

_GOLDEN_HPP = """
#pragma once
#include <cstdint>
namespace herd::grouped_moe {
struct ImmaGrMatDesc {
    const void* base = nullptr;
    size_t scales_off = 0;
    size_t wsums_off = 0;
    int n_in = 0;
    int n_out = 0;
    int n_out_padded = 0;
    bool is_u4 = false;
    float out_scale = 1.0f;
    bool is_u3 = false;
};
struct ImmaQsaMixedPrepDesc {
    ImmaGrMatDesc wq{};
    ImmaGrMatDesc wk{};
    ImmaGrMatDesc wv{};
    ImmaGrMatDesc widx{};
    bool has_idx = false;
    const float* x = nullptr;
    float* qg_out = nullptr;
    float* q_out = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    uint8_t* k_codes = nullptr;
    uint16_t* k_scales = nullptr;
    uint8_t* v_codes = nullptr;
    uint16_t* v_scales = nullptr;
    const float* idx_k_norm = nullptr;
    float* idx_raw_ring = nullptr;
    float* idx_pool = nullptr;
    int idx_block = 0;
    int n_rot = 64;
    float theta_scale = 0.0f;
    long long pos = 0;
    long long turn0 = 0;
    int rows = 1;
    float eps = 1e-6f;
    const long long* at = nullptr;
    uint16_t* hot_k = nullptr;
    uint16_t* hot_v = nullptr;
};
bool imma_qsa_mixed_prep_rN(const ImmaQsaMixedPrepDesc& d, void* stream);
}
"""

_GOLDEN_GM_SEAMS = f"""
extern "C" __attribute__((visibility("default"))) bool herd_imma_qsa_mixed_prep_rN(
    {_CANONICAL_39_PARAMS_A}) noexcept {{
    return true;
}}
"""

_GOLDEN_TQ_SEAMS_A = f"""
#include <dlfcn.h>
#include <cstdint>

#if defined(__MUSA_BUILD__)
extern "C" __attribute__((weak)) bool herd_imma_qsa_mixed_prep_rN(
    {_CANONICAL_39_PARAMS_A}) noexcept;
#endif

void q4attn(Engine* e) {{
#if defined(__MUSA_BUILD__)
    using QsaFusedPrepFn = bool (*)(
        {_CANONICAL_39_PARAMS_B}) noexcept;
    static const QsaFusedPrepFn fused_qsa_prep_fn =
        herd_imma_qsa_mixed_prep_rN
            ? &herd_imma_qsa_mixed_prep_rN
            : reinterpret_cast<QsaFusedPrepFn>(dlsym(RTLD_DEFAULT, "herd_imma_qsa_mixed_prep_rN"));
    if (fused_qsa_prep_fn && fused_qsa_prep_fn(e)) {{
        q4apply();
        q4project_out();
        return;
    }}
#endif
    e->lin_mixed(nullptr, nullptr, 3, 1);
}}
"""

_GOLDEN_TQ_SEAMS_B = f"""
#include <dlfcn.h>
#include <cstdint>

#if defined(__MUSA_BUILD__)
extern "C" {{
bool herd_imma_qsa_mixed_prep_rN(
    {_CANONICAL_39_PARAMS_B}) noexcept __attribute__((weak));
}}
#endif

void q4attn(Engine* e) {{
#if defined(__MUSA_BUILD__)
    using Fn = decltype(&herd_imma_qsa_mixed_prep_rN);
    static const Fn fn = []() noexcept -> Fn {{
        const Fn weak_fn = &herd_imma_qsa_mixed_prep_rN;
        if (weak_fn) return weak_fn;
        return reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, "herd_imma_qsa_mixed_prep_rN"));
    }}();
    if (fn && fn(e)) {{
        q4apply();
        q4project_out();
        return;
    }}
#endif
    e->lin_mixed(nullptr, nullptr, 3, 1);
}}
"""

_SIGN1_CPP = ",".join(str(x) for x in K_SIGN1)
_SIGN2_CPP = ",".join(str(x) for x in K_SIGN2)

_GOLDEN_HIP_A = f"""
#if defined(__MUSA_BUILD__)
namespace herd::grouped_moe {{
namespace {{

template <bool IS_U4, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_20x4x256_r2_kernel(const uint4* __restrict__ w,
                                           const float* __restrict__ r_io,
                                           const float* __restrict__ block_out,
                                           const float* __restrict__ prev_inj,
                                           const float* __restrict__ w_norm,
                                           const uint16_t* __restrict__ w_smooth,
                                           float* __restrict__ gr_xn,
                                           float* __restrict__ partials,
                                           int n_in, int n_out_padded, int rows, float eps) {{
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int row_base = int(blockIdx.z) * 2;
    const int m_rows = (row_base + 1 < rows) ? 2 : 1;
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int tid = int(threadIdx.x);

    __shared__ union {{
        uint32_t sx[512];
        struct {{
            unsigned int sr_a0[64];
            unsigned int sr_a1[64];
            unsigned int sr_w[64];
        }} red;
    }} sm;
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];

    auto quant_row = [&](int r_idx, uint32_t* sx_dst, float& out_xsc, uint32_t& out_xsu, uint32_t& out_q_hi) {{
        const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);
        float4 c0 = r4[tid];
        float4 c1 = r4[256 + tid];
        if constexpr (WRITE_PREV) {{
            const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f)));
            const float4* ao4 = reinterpret_cast<const float4*>(block_out + size_t(r_idx) * 2048u);
            {{
                const float4 a0 = ao4[tid];
                c0.x = fmaf(a0.x, gw, c0.x); c0.y = fmaf(a0.y, gw, c0.y);
                c0.z = fmaf(a0.z, gw, c0.z); c0.w = fmaf(a0.w, gw, c0.w);
            }}
            {{
                const float4 a1 = ao4[256 + tid];
                c1.x = fmaf(a1.x, gw, c1.x); c1.y = fmaf(a1.y, gw, c1.y);
                c1.z = fmaf(a1.z, gw, c1.z); c1.w = fmaf(a1.w, gw, c1.w);
            }}
        }}
        float ss0 = c0.x * c0.x + c0.y * c0.y + c0.z * c0.z + c0.w * c0.w;
        float ss1 = c1.x * c1.x + c1.y * c1.y + c1.z * c1.z + c1.w * c1.w;
        if ((tid & 31) == 0) {{
            s_wrms[tid >> 5] = ss0;
            s_wrms[8 + (tid >> 5)] = ss1;
        }}
        __syncthreads();
        float ss_tot = s_wrms[0];
        const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
        float4* xn4 = reinterpret_cast<float4*>(gr_xn + stream_off);
        {{
            const float4 w0 = wn4[tid];
            c0.x = c0.x * inv * w0.x; c0.y = c0.y * inv * w0.y;
            c0.z = c0.z * inv * w0.z; c0.w = c0.w * inv * w0.w;
            if (sub_g == 0) xn4[tid] = c0;
        }}
        {{
            const float4 w1 = wn4[256 + tid];
            c1.x = c1.x * inv * w1.x; c1.y = c1.y * inv * w1.y;
            c1.z = c1.z * inv * w1.z; c1.w = c1.w * inv * w1.w;
            if (sub_g == 0) xn4[256 + tid] = c1;
        }}
        if (w_smooth) {{
            const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
            c0 = imma_apply_smooth_f4(c0, smooth_s, tid);
            c1 = imma_apply_smooth_f4(c1, smooth_s, 256 + tid);
        }}
        out_xsc = 1.0f;
        out_q_hi = 0x80808080u;
        out_xsu = 0u;
    }};

    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u;
    uint32_t q0_hi = 0x80808080u, q1_hi = 0x80808080u;

    quant_row(row_base, sm.sx, xsc0, xsu0, q0_hi);
    __syncthreads();
    asm volatile("" ::: "memory");
    if (m_rows >= 2) {{
        quant_row(row_base + 1, sm.sx + 256, xsc1, xsu1, q1_hi);
    }} else {{
        sm.sx[256 + tid] = 0x80808080u;
    }}
    if (tid == 0) {{
        s_wrms[0] = xsc0;
        s_wrms[1] = xsc1;
        reinterpret_cast<uint32_t*>(s_wrms)[2] = xsu0;
        reinterpret_cast<uint32_t*>(s_wrms)[3] = xsu1;
    }}
    __syncthreads();

    const int lane64 = tid & 63;
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;
    unsigned int acc0 = 0u, acc1 = 0u, wsum = 0u;

    if constexpr (IS_U4) {{
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int k_half = k128_seg >> 1;
        const int kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64) + size_t(kt_beg) * 256u;
        auto dp_u4_r2_w = [&](uint32_t ww, const uint32_t* xp0) {{
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(lo, xp0[0], acc0); acc0 = __dp4a(hi, xp0[4], acc0);
            acc1 = __dp4a(lo, xp0[256], acc1); acc1 = __dp4a(hi, xp0[260], acc1);
            wsum = __dp4a(lo, 0x01010101u, wsum); wsum = __dp4a(hi, 0x01010101u, wsum);
        }};
        uint4 wv = make_uint4(0u, 0u, 0u, 0u);
        if (k_sub < k_half) {{
            wv = wp[size_t(k_sub) * 256u];
#pragma unroll 1
            for (int kt = k_sub; kt < k_half; kt += 4) {{
                const uint4 wv_nxt = (kt + 4 < k_half) ? wp[size_t(kt + 4) * 256u] : wp[size_t(k_half + k_sub) * 256u];
                const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                dp_u4_r2_w(wv.x, xp0 + 0); dp_u4_r2_w(wv.y, xp0 + 8);
                dp_u4_r2_w(wv.z, xp0 + 16); dp_u4_r2_w(wv.w, xp0 + 24);
                wv = wv_nxt;
            }}
        }}
        __syncthreads();
        sm.sx[tid] = q0_hi;
        sm.sx[256 + tid] = q1_hi;
        __syncthreads();
        if (k_sub < k_half) {{
#pragma unroll 1
            for (int kt = k_sub; kt < k_half; kt += 4) {{
                const uint4 wv_nxt = (kt + 4 < k_half) ? wp[size_t(k_half + kt + 4) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t* xp0 = sm.sx + kt * 32 + k4;
                dp_u4_r2_w(wv.x, xp0 + 0); dp_u4_r2_w(wv.y, xp0 + 8);
                dp_u4_r2_w(wv.z, xp0 + 16); dp_u4_r2_w(wv.w, xp0 + 24);
                wv = wv_nxt;
            }}
        }}
    }} else {{
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int k_half = k64_seg >> 1;
        const int kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64) + size_t(kt_beg) * 256u;
        uint4 wv = make_uint4(0u, 0u, 0u, 0u);
        if (k_sub < k_half) {{
            wv = wp[size_t(k_sub) * 256u];
#pragma unroll 1
            for (int kt = k_sub; kt < k_half; kt += 4) {{
                const uint4 wv_nxt = (kt + 4 < k_half) ? wp[size_t(kt + 4) * 256u] : wp[size_t(k_half + k_sub) * 256u];
                const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                acc0 = __dp4a(wv.x, xp0[0], acc0); acc1 = __dp4a(wv.x, xp0[256], acc1);
                wsum = __dp4a(wv.x, 0x01010101u, wsum);
                wv = wv_nxt;
            }}
        }}
        __syncthreads();
        sm.sx[tid] = q0_hi;
        sm.sx[256 + tid] = q1_hi;
        __syncthreads();
        if (k_sub < k_half) {{
#pragma unroll 1
            for (int kt = k_sub; kt < k_half; kt += 4) {{
                const uint4 wv_nxt = (kt + 4 < k_half) ? wp[size_t(k_half + kt + 4) * 256u] : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                acc0 = __dp4a(wv.x, xp0[0], acc0); acc1 = __dp4a(wv.x, xp0[256], acc1);
                wsum = __dp4a(wv.x, 0x01010101u, wsum);
                wv = wv_nxt;
            }}
        }}
    }}
    __syncthreads();
    if (k4 == 0) {{ sm.red.sr_a0[0] = acc0; sm.red.sr_a1[0] = acc1; sm.red.sr_w[0] = wsum; }}
    __syncthreads();
}}

__device__ __constant__ int8_t kQsaSign1[128] = {{ {_SIGN1_CPP} }};
__device__ __constant__ int8_t kQsaSign2[128] = {{ {_SIGN2_CPP} }};

struct QsaMatSlim {{
    const void* base;
    size_t scales_off;
    size_t wsums_off;
    float out_scale;
    bool is_u4;
}};

struct QsaKernelArgs {{
    QsaMatSlim wq, wk, wv, widx;
    const float* x;
    float* qg_out;
    float* q_out;
    const float* q_norm;
    const float* k_norm;
    uint8_t* k_codes;
    uint16_t* k_scales;
    uint8_t* v_codes;
    uint16_t* v_scales;
    const float* idx_k_norm;
    float* idx_raw_ring;
    float* idx_pool;
    const long long* at;
    uint16_t* hot_k;
    uint16_t* hot_v;
    long long pos;
    long long turn0;
    float theta_scale;
    float eps;
    int idx_block;
    int n_rot;
    bool has_idx;
}};

template <int R>
__device__ __forceinline__ void qsa_c64_accum_one_pass(
    bool is_u4, const uint4* __restrict__ w_base, int b64, int pass,
    const uint32_t* __restrict__ sx, int tid, int k4,
    uint32_t& acc0, uint32_t& acc1) {{
    if (is_u4) {{
        const uint4* wp = w_base + size_t(b64) * 16u * 256u + size_t(tid) + size_t(pass * 8) * 256u;
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 8; ++kt) {{
            uint4 w_nxt;
            if (kt + 1 < 8) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t* xp0 = sx + kt * 32 + k4;
            auto dp_w = [&](uint32_t wv, int o) {{
                const uint32_t lo = wv & 0x0F0F0F0Fu;
                const uint32_t hi = (wv >> 4) & 0x0F0F0F0Fu;
                acc0 = __dp4a(lo, xp0[o], acc0); acc0 = __dp4a(hi, xp0[o + 4], acc0);
                if constexpr (R == 2) {{
                    acc1 = __dp4a(lo, xp0[256 + o], acc1); acc1 = __dp4a(hi, xp0[256 + o + 4], acc1);
                }}
            }};
            dp_w(w_cur.x, 0); dp_w(w_cur.y, 8); dp_w(w_cur.z, 16); dp_w(w_cur.w, 24);
            w_cur = w_nxt;
        }}
    }} else {{
        const uint4* wp = w_base + size_t(b64) * 32u * 256u + size_t(tid) + size_t(pass * 16) * 256u;
        uint4 w_cur = wp[0];
#pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {{
            uint4 w_nxt;
            if (kt + 1 < 16) w_nxt = wp[size_t(kt + 1) * 256u];
            const uint32_t* xp0 = sx + kt * 16 + k4;
            acc0 = __dp4a(w_cur.x, xp0[0], acc0); acc0 = __dp4a(w_cur.y, xp0[4], acc0);
            acc0 = __dp4a(w_cur.z, xp0[8], acc0); acc0 = __dp4a(w_cur.w, xp0[12], acc0);
            if constexpr (R == 2) {{
                acc1 = __dp4a(w_cur.x, xp0[256], acc1); acc1 = __dp4a(w_cur.y, xp0[260], acc1);
                acc1 = __dp4a(w_cur.z, xp0[264], acc1); acc1 = __dp4a(w_cur.w, xp0[268], acc1);
            }}
            w_cur = w_nxt;
        }}
    }}
}}

struct QsaSawSmem {{
    float sv[2][128];
    float s_wpk[2][4];
    float s_wss[2][4];
    float s_werr[2][4][4];
    uint16_t cand_bits[2][4];
    uint16_t s_scale_bits[2];
    uint8_t s_q[2][128];
}};

__device__ __noinline__ void qsa_saw4_encode_convergent(
    bool half_only, float y, int bad_flag,
    uint8_t* __restrict__ codes_base, uint16_t* __restrict__ scales_base,
    int kvh, int fixed_vh, long long target_pos, int tid, QsaSawSmem& saw) {{
    const bool active = half_only ? (tid < 128) : true;
    const int sub = half_only ? 0 : (tid >> 7);
    const int lane = tid & 127;
    __syncthreads();
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {{
        float e = active ? y : 0.0f;
        if (active && (lane & 31) == 0) saw.s_werr[sub][c][lane >> 5] = e;
    }}
    __syncthreads();
    if (active && bad_flag != 0 && lane == 0) *scales_base = 0x7c00u;
}}

template <int R, bool USE_HOT>
__global__ void __launch_bounds__(256, 4)
imma_qsa_mixed_prep_rN_kernel(QsaKernelArgs d) {{
    static_assert(R == 1 || R == 2);
    __shared__ union {{
        uint32_t sx[512];
        float f256[2][256];
        QsaSawSmem saw;
    }} sm;
    __shared__ union {{
        float s_wmax[8];
        uint32_t s_wsum[8];
        float sw_r[8];
        uint32_t sw_bad[8];
    }} rw;
    __shared__ float s_xsc[2];
    __shared__ uint32_t s_xsu[2];

    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;
    const int q_base = d.has_idx ? 7 : 6;
    const int g_base = q_base + 16;
    if (blk >= g_base + 64) return;

    uint32_t q0_hi = 0x80808080u, q1_hi = 0x80808080u;
    if (tid == 0) {{ s_xsc[0] = 1.0f; s_xsc[1] = 1.0f; s_xsu[0] = 0u; s_xsu[1] = 0u; }}
    __syncthreads();

    // Unified 5-Role 2-Pass GEMV skeleton
    QsaMatSlim mat = (blk >= q_base) ? d.wq : (blk < 2 ? d.wk : (blk < 6 ? d.wv : d.widx));
    const int n_blk = (blk >= g_base) ? 1 : ((blk >= q_base || blk < 2) ? 4 : 2);
    const int b64_0 = (blk >= g_base) ? (((blk - g_base) >> 2) * 8 + 4 + ((blk - g_base) & 3))
                    : (blk >= q_base) ? ((blk - q_base) * 8)
                    : (blk < 2) ? (blk * 4)
                    : (blk < 6) ? (((blk - 2) >> 1) * 4 + ((blk - 2) & 1) * 2) : 0;
    const uint4* w_base = static_cast<const uint4*>(mat.base);
    uint32_t a0_0 = 0u, a0_1 = 0u, a0_2 = 0u, a0_3 = 0u;
    uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
    auto run_pass = [&](int pass) {{
        qsa_c64_accum_one_pass<R>(mat.is_u4, w_base, b64_0 + 0, pass, sm.sx, tid, k4, a0_0, a1_0);
        if (n_blk >= 2) qsa_c64_accum_one_pass<R>(mat.is_u4, w_base, b64_0 + 1, pass, sm.sx, tid, k4, a0_1, a1_1);
        if (n_blk >= 4) {{
            qsa_c64_accum_one_pass<R>(mat.is_u4, w_base, b64_0 + 2, pass, sm.sx, tid, k4, a0_2, a1_2);
            qsa_c64_accum_one_pass<R>(mat.is_u4, w_base, b64_0 + 3, pass, sm.sx, tid, k4, a0_3, a1_3);
        }}
    }};
    run_pass(0);
    __syncthreads();
    sm.sx[tid] = q0_hi;
    if constexpr (R == 2) sm.sx[256 + tid] = q1_hi;
    __syncthreads();
    run_pass(1);
    __syncthreads();

    if (blk >= g_base) {{
        if (k4 == 0) d.qg_out[b64_0 * 64 + r64] = float(a0_0) * s_xsc[0];
        return;
    }}
    if (blk < 2) {{
        const float raw0 = sm.f256[0][tid];
        const float raw1 = (R == 2) ? sm.f256[1][tid] : 0.0f;
        __syncthreads();
        const float scale = 1.0f / sqrtf(1.0f + d.eps);
        auto finish_k_row = [&](float raw, long long target_pos) {{
            const uint32_t m = __ballot_sync(0xffffffffu, !isfinite(raw));
            float y = raw * scale * float(kQsaSign1[tid & 127]) * float(kQsaSign2[tid & 127]);
            if constexpr (USE_HOT) {{
                if ((target_pos & 63) == 63) {{
                    const long long blk_start = target_pos - 63;
#pragma unroll 1
                    for (int i = 0; i < 64; ++i) {{
                        qsa_saw4_encode_convergent(false, y, int(m != 0u), d.k_codes, d.k_scales, blk, 0, blk_start + i, tid, sm.saw);
                        __syncthreads();
                    }}
                }}
            }} else {{
                qsa_saw4_encode_convergent(false, y, int(m != 0u), d.k_codes, d.k_scales, blk, 0, target_pos, tid, sm.saw);
            }}
        }};
#pragma unroll 1
        for (int ri = 0; ri < R; ++ri) {{
            if (ri > 0) __syncthreads();
            finish_k_row(ri == 0 ? raw0 : raw1, d.pos + ri);
        }}
        return;
    }}
    if (blk < 6) {{
        const float raw0 = (tid < 128) ? sm.f256[0][tid] : 0.0f;
        const float raw1 = (R == 2 && tid < 128) ? sm.f256[1][tid] : 0.0f;
        __syncthreads();
        auto finish_v_half_row = [&](float raw, long long target_pos) {{
            if constexpr (USE_HOT) {{
                if ((target_pos & 63) == 63) {{
                    const long long blk_start = target_pos - 63;
#pragma unroll 1
                    for (int i = 0; i < 64; ++i) {{
                        qsa_saw4_encode_convergent(true, raw, 0, d.v_codes, d.v_scales, 0, 0, blk_start + i, tid, sm.saw);
                        __syncthreads();
                    }}
                }}
            }} else {{
                qsa_saw4_encode_convergent(true, raw, 0, d.v_codes, d.v_scales, 0, 0, target_pos, tid, sm.saw);
            }}
        }};
#pragma unroll 1
        for (int ri = 0; ri < R; ++ri) {{
            if (ri > 0) __syncthreads();
            finish_v_half_row(ri == 0 ? raw0 : raw1, d.pos + ri);
        }}
        return;
    }}
    if (d.has_idx && blk == 6) {{
        const float inv = rsqrtf(1.0f + d.eps);
        if (tid < 128) d.idx_raw_ring[tid] = inv;
    }}
}}
}} // anonymous namespace

bool imma_qsa_mixed_prep_rN(const ImmaQsaMixedPrepDesc& d, void* stream) {{
    if (d.rows != 1 && d.rows != 2) return false;
    if (d.has_idx && d.n_rot > 128) return false;
    if (d.n_rot < 0 || d.n_rot > 256 || (d.n_rot & 1) != 0) return false;
    QsaKernelArgs ka{{}};
    const unsigned grid_x = d.has_idx ? 87u : 86u;
    imma_qsa_mixed_prep_rN_kernel<1, true><<<grid_x, 256, 0, static_cast<cudaStream_t>(stream)>>>(ka);
    return true;
}}
}}
#endif
"""

# Golden Style B: distinctly different legal idioms (aggregate `c0 = {(c0.x*inv)*w0.x, ...}`,
# direct `reinterpret_cast<float4*>(gr_xn + stream_off)[...]`, asm inside quant_row tail,
# uint32_t narrowed offsets WITH host 32-bit overflow guard, scoped `if (d.has_idx) { if (d.n_rot > 128) return false; }`,
# grouped `qx` SMEM struct).
_GOLDEN_HIP_B = (
    _GOLDEN_HIP_A
    .replace(
        '        float4* xn4 = reinterpret_cast<float4*>(gr_xn + stream_off);\n'
        '        {\n'
        '            const float4 w0 = wn4[tid];\n'
        '            c0.x = c0.x * inv * w0.x; c0.y = c0.y * inv * w0.y;\n'
        '            c0.z = c0.z * inv * w0.z; c0.w = c0.w * inv * w0.w;\n'
        '            if (sub_g == 0) xn4[tid] = c0;\n'
        '        }\n'
        '        {\n'
        '            const float4 w1 = wn4[256 + tid];\n'
        '            c1.x = c1.x * inv * w1.x; c1.y = c1.y * inv * w1.y;\n'
        '            c1.z = c1.z * inv * w1.z; c1.w = c1.w * inv * w1.w;\n'
        '            if (sub_g == 0) xn4[256 + tid] = c1;\n'
        '        }',
        '        {\n'
        '            const float4 w0 = wn4[tid];\n'
        '            c0 = {(c0.x * inv) * w0.x, (c0.y * inv) * w0.y, (c0.z * inv) * w0.z, (c0.w * inv) * w0.w};\n'
        '            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = c0;\n'
        '        }\n'
        '        {\n'
        '            const float4 w1 = wn4[256 + tid];\n'
        '            c1 = {(c1.x * inv) * w1.x, (c1.y * inv) * w1.y, (c1.z * inv) * w1.z, (c1.w * inv) * w1.w};\n'
        '            if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + stream_off)[256 + tid] = c1;\n'
        '        }',
    )
    .replace(
        '    __syncthreads();\n    asm volatile("" ::: "memory");\n    if (m_rows >= 2) {',
        '    __syncthreads();\n    if (m_rows >= 2) {',
    )
    .replace(
        '        out_xsu = 0u;\n    };',
        '        out_xsu = 0u;\n        __asm__ __volatile__("" ::: "memory");\n    };',
    )
    .replace(
        '    size_t scales_off;\n    size_t wsums_off;',
        '    uint32_t scales_off;\n    uint32_t wsums_off;',
    )
    .replace(
        '    __shared__ float s_xsc[2];\n    __shared__ uint32_t s_xsu[2];',
        '    __shared__ struct { float xsc[2]; uint32_t xsu[2]; } qx;',
    )
    .replace('s_xsc[', 'qx.xsc[')
    .replace('s_xsu[', 'qx.xsu[')
    .replace(
        '    if (d.has_idx && d.n_rot > 128) return false;',
        '    if (d.has_idx) {\n        if (d.n_rot > 128) return false;\n    }\n'
        '    if (d.wq.scales_off > 0xFFFFFFFFull || d.wq.wsums_off > 0xFFFFFFFFull) return false;',
    )
)


@dataclasses.dataclass(frozen=True)
class MutantSpec:
    mid: str
    expected_prefix: str
    target: str  # "hip" | "hpp" | "tq"
    old: str
    new: str


SINGLE_FAULT_MUTANTS: Tuple[MutantSpec, ...] = (
    # R1 mutants (5)
    MutantSpec(
        "M01_R1_NO_MEM_BARRIER", "R1_ROW_MEM_BARRIER", "hip",
        '    asm volatile("" ::: "memory");\n', "",
    ),
    MutantSpec(
        "M02_R1_WRITE_PREV_BOTH_LIVE", "R1_WRITE_PREV_SPLIT", "hip",
        """            {
                const float4 a0 = ao4[tid];
                c0.x = fmaf(a0.x, gw, c0.x); c0.y = fmaf(a0.y, gw, c0.y);
                c0.z = fmaf(a0.z, gw, c0.z); c0.w = fmaf(a0.w, gw, c0.w);
            }
            {
                const float4 a1 = ao4[256 + tid];
                c1.x = fmaf(a1.x, gw, c1.x); c1.y = fmaf(a1.y, gw, c1.y);
                c1.z = fmaf(a1.z, gw, c1.z); c1.w = fmaf(a1.w, gw, c1.w);
            }""",
        """            const float4 a0 = ao4[tid];
            const float4 a1 = ao4[256 + tid];
            c0.x = fmaf(a0.x, gw, c0.x); c1.x = fmaf(a1.x, gw, c1.x);""",
    ),
    MutantSpec(
        "M03_R1_RIGHT_ASSOC_ULP", "R1_NORM_INPLACE_LEFT_ASSOC", "hip",
        "c0.x = c0.x * inv * w0.x;",
        "c0.x = c0.x * (inv * w0.x);",
    ),
    MutantSpec(
        "M04_R1_CF03_SMOOTH_BEFORE_GRXN", "R1_CF03_SMOOTH_ORDER", "hip",
        """        {
            const float4 w1 = wn4[256 + tid];
            c1.x = c1.x * inv * w1.x; c1.y = c1.y * inv * w1.y;
            c1.z = c1.z * inv * w1.z; c1.w = c1.w * inv * w1.w;
            if (sub_g == 0) xn4[256 + tid] = c1;
        }
        if (w_smooth) {
            const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
            c0 = imma_apply_smooth_f4(c0, smooth_s, tid);
            c1 = imma_apply_smooth_f4(c1, smooth_s, 256 + tid);
        }""",
        """        {
            const float4 w1 = wn4[256 + tid];
            c1.x = c1.x * inv * w1.x; c1.y = c1.y * inv * w1.y;
            c1.z = c1.z * inv * w1.z; c1.w = c1.w * inv * w1.w;
        }
        if (w_smooth) {
            const uint16_t* smooth_s = w_smooth + size_t(ks) * 2048u;
            c0 = imma_apply_smooth_f4(c0, smooth_s, tid);
            c1 = imma_apply_smooth_f4(c1, smooth_s, 256 + tid);
        }
        if (sub_g == 0) xn4[256 + tid] = c1;""",
    ),
    MutantSpec(
        "M05_R1_KLOOP_SEPARATE_XP1", "R1_KLOOP_WP_XP0_COMPACT", "hip",
        "const uint32_t* xp0 = sm.sx + kt * 32 + k4;",
        "const uint32_t* xp0 = sm.sx + kt * 32 + k4;\n                const uint32_t* xp1 = xp0 + 256;",
    ),
    # R2 mutants (9)
    MutantSpec(
        "M06a_R2_DEAD_FIELD_IN_SLIM", "R2_SLIM_KERNEL_ARGS", "hip",
        "    bool is_u4;\n};",
        "    bool is_u4;\n    int n_in;\n    size_t smooth_off;\n};",
    ),
    MutantSpec(
        "M06b_R2_U32_OFFSET_NO_BOUNDS_GUARD", "R2_SLIM_KERNEL_ARGS", "hip",
        "    size_t scales_off;\n    size_t wsums_off;",
        "    uint32_t scales_off;\n    uint32_t wsums_off;",
    ),
    MutantSpec(
        "M07_R2_HOST_DESC_MUTATED", "R2_SLIM_KERNEL_ARGS", "hpp",
        "    int n_rot = 64;\n", "",
    ),
    MutantSpec(
        "M08_R2_C64_8WAY_MASKS", "R2_C64_UNPACK_SERIAL", "hip",
        """            auto dp_w = [&](uint32_t wv, int o) {
                const uint32_t lo = wv & 0x0F0F0F0Fu;
                const uint32_t hi = (wv >> 4) & 0x0F0F0F0Fu;
                acc0 = __dp4a(lo, xp0[o], acc0); acc0 = __dp4a(hi, xp0[o + 4], acc0);
                if constexpr (R == 2) {
                    acc1 = __dp4a(lo, xp0[256 + o], acc1); acc1 = __dp4a(hi, xp0[256 + o + 4], acc1);
                }
            };
            dp_w(w_cur.x, 0); dp_w(w_cur.y, 8); dp_w(w_cur.z, 16); dp_w(w_cur.w, 24);""",
        """            const uint32_t l0 = w_cur.x & 0x0F0F0F0Fu, h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
            const uint32_t l1 = w_cur.y & 0x0F0F0F0Fu, h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
            acc0 = __dp4a(l0, xp0[0], acc0); acc0 = __dp4a(h0, xp0[4], acc0);
            acc0 = __dp4a(l1, xp0[8], acc0); acc0 = __dp4a(h1, xp0[12], acc0);""",
    ),
    MutantSpec(
        "M09_R2_LAUNCH_BOUNDS_2", "R2_UNIFIED_2PASS_SKELETON", "hip",
        "__global__ void __launch_bounds__(256, 4)\nimma_qsa_mixed_prep_rN_kernel",
        "__global__ void __launch_bounds__(256, 2)\nimma_qsa_mixed_prep_rN_kernel",
    ),
    MutantSpec(
        "M10_R2_NO_SMEM_XSC_XSU", "R2_UNIFIED_2PASS_SKELETON", "hip",
        "    __shared__ float s_xsc[2];\n    __shared__ uint32_t s_xsu[2];",
        "    float xsc0 = 1.0f, xsc1 = 1.0f; uint32_t xsu0 = 0u, xsu1 = 0u;",
    ),
    MutantSpec(
        "M11_R2_SAW4_TEMPLATE_UNROLL", "R2_SAW4_RUNTIME_AND_UNROLL1", "hip",
        "#pragma unroll 1\n    for (int c = 0; c < 4; ++c) {",
        "#pragma unroll\n    for (int c = 0; c < 4; ++c) {",
    ),
    MutantSpec(
        "M12_R2_UNION_CLOBBER_LOOP", "R2_SAW4_RUNTIME_AND_UNROLL1", "hip",
        """        for (int ri = 0; ri < R; ++ri) {
            if (ri > 0) __syncthreads();
            finish_k_row(ri == 0 ? raw0 : raw1, d.pos + ri);
        }""",
        """        for (int ri = 0; ri < R; ++ri) {
            if (ri > 0) __syncthreads();
            finish_k_row(sm.f256[ri][tid], d.pos + ri);
            qsa_saw4_encode_convergent(false, sm.f256[ri][tid], 0, d.k_codes, d.k_scales, blk, 0, d.pos + ri, tid, sm.saw);
        }""",
    ),
    MutantSpec(
        "M13a_R2_MISSING_NROT_128_GUARD", "R2_NROT_128_GUARD", "hip",
        "    if (d.has_idx && d.n_rot > 128) return false;\n", "",
    ),
    MutantSpec(
        "M13b_R2_OVERBROAD_NROT_128_GUARD", "R2_NROT_128_GUARD", "hip",
        "    if (d.n_rot < 0 || d.n_rot > 256 || (d.n_rot & 1) != 0) return false;",
        "    if (d.n_rot < 0 || d.n_rot > 128 || (d.n_rot & 1) != 0) return false;",
    ),
    # R3 mutants (5)
    MutantSpec(
        "M14_R3_FORBIDDEN_GM_INCLUDE", "R3_NO_GROUPED_MOE_INCLUDE", "tq",
        "#include <dlfcn.h>",
        '#include <dlfcn.h>\n#include "imma_repack.hpp"',
    ),
    MutantSpec(
        "M15a_R3_PURE_DLSYM_NO_WEAK_REF", "R3_WEAK_FIRST_DLSYM_FALLBACK", "tq",
        """    static const QsaFusedPrepFn fused_qsa_prep_fn =
        herd_imma_qsa_mixed_prep_rN
            ? &herd_imma_qsa_mixed_prep_rN
            : reinterpret_cast<QsaFusedPrepFn>(dlsym(RTLD_DEFAULT, "herd_imma_qsa_mixed_prep_rN"));""",
        """    static const QsaFusedPrepFn fused_qsa_prep_fn =
        reinterpret_cast<QsaFusedPrepFn>(dlsym(RTLD_DEFAULT, "herd_imma_qsa_mixed_prep_rN"));""",
    ),
    MutantSpec(
        "M15b_R3_UNCONDITIONAL_DLSYM_OVERWRITE", "R3_WEAK_FIRST_DLSYM_FALLBACK", "tq",
        """    static const QsaFusedPrepFn fused_qsa_prep_fn =
        herd_imma_qsa_mixed_prep_rN
            ? &herd_imma_qsa_mixed_prep_rN
            : reinterpret_cast<QsaFusedPrepFn>(dlsym(RTLD_DEFAULT, "herd_imma_qsa_mixed_prep_rN"));""",
        """    static const QsaFusedPrepFn fused_qsa_prep_fn = []() {
        auto p = &herd_imma_qsa_mixed_prep_rN;
        p = reinterpret_cast<QsaFusedPrepFn>(dlsym(RTLD_DEFAULT, "herd_imma_qsa_mixed_prep_rN"));
        return p;
    }();""",
    ),
    MutantSpec(
        "M16_R3_ABI_PARAM_TYPE_MISMATCH", "R3_ABI_39_PARAMS_EXACT", "tq",
        "long long pos, long long turn0, int rows, float eps,",
        "int pos, long long turn0, int rows, float eps,",
    ),
)


# =============================================================================
# 6. Unit Test Suite: Algorithm-G CCT, Counterexamples, Meta-QA, Live Repo RED
# =============================================================================

class TestWaveM8A2OracleAndCCT(unittest.TestCase):
    """R4: Algorithm-G Constrained Combinatorial Testing & Constructive Counterexamples."""

    def test_cct1_gr_down_r2_bit_exact_and_cf03(self) -> None:
        """
        CCT-1 table covering (IS_U4, WRITE_PREV, has_smooth, m_rows, sub_g, regime):
        proves R1 in-place split compaction is 0-ULP bit-exact vs reference on BOTH `gr_xn` and `partials`.
        """
        rng = random.Random(20261211)
        # Compact table-driven rows covering all critical pairwise/boundary interactions
        cases = [
            # (tag, is_u4, write_prev, has_smooth, m_rows, sub_g, regime)
            ("u4_wp1_sm1_r2_g0_norm",   True,  True,  True,  2, 0, "normal"),
            ("u8_wp1_sm1_r2_g0_norm",   False, True,  True,  2, 0, "normal"),
            ("u4_wp0_sm0_r2_g1_norm",   True,  False, False, 2, 1, "normal"),
            ("u8_wp0_sm1_r1_g0_odd",    False, False, True,  1, 0, "normal"),
            ("u4_wp1_sm0_r1_g0_zero",   True,  True,  False, 1, 0, "all_zero"),
            ("u8_wp1_sm1_r2_g0_cancel", False, True,  True,  2, 0, "large_cancel"),
            ("u4_wp0_sm1_r2_g0_assoc",  True,  False, True,  2, 0, "assoc_witness"),
        ]
        for tag, is_u4, write_prev, has_smooth, m_rows, sub_g, regime in cases:
            with self.subTest(case=tag):
                if regime == "all_zero":
                    r_io = [[0.0] * 2048 for _ in range(m_rows)]
                    b_out = [[0.0] * 2048 for _ in range(m_rows)]
                    prev_inj = [0.0] * m_rows
                elif regime == "large_cancel":
                    r_io = [[f32((1e3 if (i & 1) == 0 else -1e3) + rng.uniform(-0.2, 0.2)) for i in range(2048)] for _ in range(m_rows)]
                    b_out = [[f32(rng.uniform(-5.0, 5.0)) for _ in range(2048)] for _ in range(m_rows)]
                    prev_inj = [f32(rng.uniform(-4.0, 4.0)) for _ in range(m_rows)]
                elif regime == "assoc_witness":
                    r_io = [[f32(1.0000007 + 0.0013 * ((i * 7 + r) % 97)) for i in range(2048)] for r in range(m_rows)]
                    b_out = [[0.0] * 2048 for _ in range(m_rows)]
                    prev_inj = [0.0] * m_rows
                else:
                    r_io = [[f32(rng.uniform(-3.0, 3.0)) for _ in range(2048)] for _ in range(m_rows)]
                    b_out = [[f32(rng.uniform(-2.0, 2.0)) for _ in range(2048)] for _ in range(m_rows)]
                    prev_inj = [f32(rng.uniform(-3.0, 3.0)) for _ in range(m_rows)]
                w_norm = [f32(rng.uniform(0.3, 2.7)) for _ in range(2048)]
                w_smooth = [f32_to_fp16_bits(rng.uniform(0.5, 2.5)) for _ in range(2048)] if has_smooth else None
                k_words = 256 if is_u4 else 512
                weights = [[rng.getrandbits(32) for _ in range(k_words)] for _ in range(16)]

                ref_xn, ref_p = sim_gr_down_r2(
                    is_u4=is_u4, write_prev=write_prev, m_rows=m_rows, sub_g=sub_g,
                    r_io=r_io, block_out=b_out, prev_inj=prev_inj,
                    w_norm=w_norm, w_smooth=w_smooth, weights_u32=weights, mode="reference",
                )
                cmp_xn, cmp_p = sim_gr_down_r2(
                    is_u4=is_u4, write_prev=write_prev, m_rows=m_rows, sub_g=sub_g,
                    r_io=r_io, block_out=b_out, prev_inj=prev_inj,
                    w_norm=w_norm, w_smooth=w_smooth, weights_u32=weights, mode="r1_compact",
                )
                for r in range(m_rows):
                    self.assertEqual([f32_u32(x) for x in ref_xn[r]], [f32_u32(x) for x in cmp_xn[r]])
                    self.assertEqual([f32_u32(x) for x in ref_p[r]], [f32_u32(x) for x in cmp_p[r]])
                    if sub_g != 0:
                        self.assertTrue(all(x == -999.0 for x in cmp_xn[r]), "sub_g != 0 must never touch gr_xn")

    def test_counterexamples_ce01_ce02_ce03_gr_down_r2(self) -> None:
        """
        CE01: Right-associative `c * (inv * w)` produces >=1 ULP drift vs `(c * inv) * w`.
        CE02: Applying SmoothQuant before writing `gr_xn` destroys CF-03 invariant.
        CE03: Non-trivial smooth factor keeps `gr_xn` untouched while changing quantized `partials`.
        """
        # CE01: Concrete IEEE-754 witness
        c = f32(1.3729183)
        inv = f32(0.7318491)
        w = f32(1.6180339)
        lhs_bits = f32_u32(f32_mul(f32_mul(c, inv), w))
        rhs_bits = f32_u32(f32_mul(c, f32_mul(inv, w)))
        self.assertNotEqual(lhs_bits, rhs_bits, "CE01 witness must exhibit real >=1 ULP associative drift")

        # CE02 & CE03: End-to-end gr_down_r2 verification
        rng = random.Random(77)
        r_io = [[f32(rng.uniform(0.5, 2.0)) for _ in range(2048)]]
        b_out = [[0.0] * 2048]
        w_norm = [f32(1.13) for _ in range(2048)]
        w_smooth = [f32_to_fp16_bits(2.0) for _ in range(2048)]  # 2x scale
        weights = [[0x12345678] * 256 for _ in range(16)]
        ref_xn_nosm, _ = sim_gr_down_r2(
            is_u4=True, write_prev=False, m_rows=1, sub_g=0,
            r_io=r_io, block_out=b_out, prev_inj=[0.0],
            w_norm=w_norm, w_smooth=None, weights_u32=weights, mode="r1_compact",
        )
        ref_xn_sm, _ = sim_gr_down_r2(
            is_u4=True, write_prev=False, m_rows=1, sub_g=0,
            r_io=r_io, block_out=b_out, prev_inj=[0.0],
            w_norm=w_norm, w_smooth=w_smooth, weights_u32=weights, mode="r1_compact",
        )
        bug_xn_cf03, _ = sim_gr_down_r2(
            is_u4=True, write_prev=False, m_rows=1, sub_g=0,
            r_io=r_io, block_out=b_out, prev_inj=[0.0],
            w_norm=w_norm, w_smooth=w_smooth, weights_u32=weights, mode="bug_cf03",
        )
        self.assertEqual([f32_u32(x) for x in ref_xn_nosm[0]], [f32_u32(x) for x in ref_xn_sm[0]])
        self.assertNotEqual([f32_u32(x) for x in ref_xn_sm[0]], [f32_u32(x) for x in bug_xn_cf03[0]])

    def test_cct2_qsa_unified_roles_and_nrot_guard_and_ce04_ce05_ce06(self) -> None:
        """
        CCT-2: Unified 5-role post-GEMV with `GuardedSmemUnion`, 64-row archive, non-finite sentinel,
        and `n_rot > 128` IDX host guard + counterexamples CE04/CE05/CE06.
        """
        # Host guard CCT table: (has_idx, n_rot, expected_r2_fixed, expected_overbroad_bug)
        guard_rows = [
            (False, 0,   True,  True),
            (False, 64,  True,  True),
            (False, 128, True,  True),
            (False, 192, True,  False),  # CE06 witness: valid non-IDX QSA layer!
            (False, 256, True,  False),
            (False, 258, False, False),
            (True,  64,  True,  True),
            (True,  128, True,  True),
            (True,  130, False, False),  # CE04 witness: IDX 128-dim RoPE OOB!
            (True,  192, False, False),
            (True,  256, False, False),
            (True,  63,  False, False),  # Odd n_rot rejected
        ]
        for has_idx, n_rot, exp_ok, exp_overbroad in guard_rows:
            with self.subTest(has_idx=has_idx, n_rot=n_rot):
                self.assertEqual(
                    qsa_host_validate(rows=2, has_idx=has_idx, n_rot=n_rot, idx_block=4, mode="r2_fixed"),
                    exp_ok,
                )
                self.assertEqual(
                    qsa_host_validate(rows=2, has_idx=has_idx, n_rot=n_rot, idx_block=4, mode="bug_overbroad_guard"),
                    exp_overbroad,
                )

        # CE04: Without `has_idx && n_rot > 128` guard, Role 3 IDX hits SmemOobError on `sv[0][tid + half]`
        rng = random.Random(99)
        f128 = [[f32(rng.uniform(-1.0, 1.0)) for _ in range(128)] for _ in range(2)]
        norm128 = [f32(1.0) for _ in range(128)]
        with self.assertRaises(SmemOobError):
            sim_qsa_role_unified(
                role="IDX", rows=2, is_u4=True, use_hot=False, n_rot=192,
                idx_block=4, pos=3, turn0=3, f256_in=f128, norm_w=norm128,
            )
        # With n_rot == 128 (exact upper boundary), IDX succeeds with zero OOB
        ok_idx = sim_qsa_role_unified(
            role="IDX", rows=2, is_u4=True, use_hot=False, n_rot=128,
            idx_block=4, pos=3, turn0=3, f256_in=f128, norm_w=norm128,
        )
        self.assertIn(0, ok_idx["idx_pool"])
        self.assertEqual(len(ok_idx["idx_pool"][0]), 128)

        # CE05: R==2 SMEM union clobber if row loop reads sm.f256[ri] while writing sm.saw
        f256 = [[f32(rng.uniform(-1.5, 1.5)) for _ in range(256)] for _ in range(2)]
        norm256 = [f32(1.0) for _ in range(256)]
        for role in ("K", "V"):
            with self.assertRaises(SmemUnionClobberError):
                sim_qsa_role_unified(
                    role=role, rows=2, is_u4=False, use_hot=True, n_rot=64,
                    idx_block=0, pos=62, turn0=62, f256_in=f256, norm_w=norm256,
                    bug_union_clobber=True,
                )
            # Clean snapshot before loop passes with 0 clobber, triggering 64-row archive on pos=63
            res = sim_qsa_role_unified(
                role=role, rows=2, is_u4=False, use_hot=True, n_rot=64,
                idx_block=0, pos=62, turn0=62, f256_in=f256, norm_w=norm256,
                bug_union_clobber=False,
            )
            scale_key = "k_scales" if role == "K" else "v_scales"
            self.assertIn(63, res[scale_key])

        # Non-finite NaN injection produces exact 0x7c00 sentinel
        f_nan = [list(f128[0])]
        f_nan[0][17] = float("nan")
        nan_res = sim_qsa_role_unified(
            role="V", rows=1, is_u4=True, use_hot=False, n_rot=64,
            idx_block=0, pos=5, turn0=5, f256_in=f_nan, norm_w=norm128,
        )
        self.assertEqual(nan_res["v_scales"][5], 0x7C00)
        self.assertEqual(nan_res["v_codes"][5], [0] * 64)

        # Q-Fused with non-IDX n_rot=256 (full head_dim) succeeds cleanly
        q_res = sim_qsa_role_unified(
            role="Q", rows=2, is_u4=True, use_hot=False, n_rot=256,
            idx_block=0, pos=10, turn0=10, f256_in=f256, norm_w=norm256,
        )
        self.assertEqual(len(q_res["q_out"]), 2)
        self.assertTrue(all(math.isfinite(v) for row in q_res["q_out"] for v in row))

        # Bit-packed `cfg` round-trip (has_idx | idx_block<<8 | n_rot<<16) + CE08 (64->32 offset truncation)
        for has_idx, idx_blk, n_rot in ((False, 0, 0), (False, 0, 256), (True, 1, 64), (True, 31, 128)):
            cfg = (1 if has_idx else 0) | ((idx_blk & 0xFF) << 8) | ((n_rot & 0xFFFF) << 16)
            self.assertEqual((cfg & 1) != 0, has_idx)
            self.assertEqual((cfg >> 8) & 0xFF, idx_blk)
            self.assertEqual((cfg >> 16) & 0xFFFF, n_rot)
        # CE08: unguarded static_cast<uint32_t>(size_t) silently truncates >4 GiB arena offsets
        huge_off = (1 << 32) + 0x1040
        self.assertNotEqual(huge_off & 0xFFFFFFFF, huge_off)

    def test_cct3_weak_symbol_four_quadrant_and_ce07(self) -> None:
        """
        CCT-3 (full 2x2 product) + CE07: proves pure `dlsym` yields 0% hit under static linking
        without `-rdynamic`, whereas `weak || dlsym` hits 100% across both static & dynamic links.
        """
        matrix = [
            # (weak_fn, dlsym_fn, exp_weak_first, exp_pure_dlsym)
            ("weak_addr", None,         "weak_addr", None),        # CE07: S80 static link (no -rdynamic)!
            (None,        "dlsym_addr", "dlsym_addr", "dlsym_addr"),
            ("weak_addr", "dlsym_addr", "weak_addr",  "dlsym_addr"),
            (None,        None,         None,         None),
        ]
        for w_fn, d_fn, exp_new, exp_old in matrix:
            with self.subTest(weak=w_fn, dlsym=d_fn):
                self.assertEqual(resolve_m6c_symbol(w_fn, d_fn, use_weak_first=True), exp_new)
                self.assertEqual(resolve_m6c_symbol(w_fn, d_fn, use_weak_first=False), exp_old)


class TestWaveM8A2ClosedLoopMetaQA(unittest.TestCase):
    """R4 Closed-Loop Meta-QA: 2 distinct-style Goldens (0 FP) + 19 single-fault mutants (100% kill)."""

    def test_meta_qa_two_distinct_goldens_zero_fp(self) -> None:
        for style, hip_src, tq_src in (
            ("GoldenStyleA", _GOLDEN_HIP_A, _GOLDEN_TQ_SEAMS_A),
            ("GoldenStyleB", _GOLDEN_HIP_B, _GOLDEN_TQ_SEAMS_B),
        ):
            with self.subTest(style=style):
                self.assertEqual(audit_r1_gr_down_r2(hip_src), [])
                self.assertEqual(audit_r2_qsa_mixed_prep(hip_src, _GOLDEN_HPP), [])
                self.assertEqual(audit_r3_m6c_weak_abi(tq_src, _GOLDEN_GM_SEAMS), [])

    def test_meta_qa_19_single_fault_mutants_100pct_kill(self) -> None:
        self.assertGreaterEqual(len(SINGLE_FAULT_MUTANTS), 19)
        for m in SINGLE_FAULT_MUTANTS:
            with self.subTest(mutant=m.mid):
                hip, hpp, tq = _GOLDEN_HIP_A, _GOLDEN_HPP, _GOLDEN_TQ_SEAMS_A
                if m.target == "hip":
                    self.assertIn(m.old, hip, f"Mutant anchor missing in Golden HIP: {m.mid}")
                    hip = hip.replace(m.old, m.new, 1)
                elif m.target == "hpp":
                    self.assertIn(m.old, hpp, f"Mutant anchor missing in Golden HPP: {m.mid}")
                    hpp = hpp.replace(m.old, m.new, 1)
                elif m.target == "tq":
                    self.assertIn(m.old, tq, f"Mutant anchor missing in Golden TQ: {m.mid}")
                    tq = tq.replace(m.old, m.new, 1)
                else:
                    self.fail(f"Unknown target {m.target}")

                errs = (
                    audit_r1_gr_down_r2(hip)
                    + audit_r2_qsa_mixed_prep(hip, hpp)
                    + audit_r3_m6c_weak_abi(tq, _GOLDEN_GM_SEAMS)
                )
                self.assertTrue(errs, f"Mutant {m.mid} escaped detection (0 errors)!")
                self.assertTrue(
                    any(e.startswith(m.expected_prefix) for e in errs),
                    f"Mutant {m.mid} caught wrong rule! expected prefix={m.expected_prefix}, got={errs}",
                )


class TestWaveM8A2LiveRepoContracts(unittest.TestCase):
    """Live Repo Contract Audit (R1, R2, R3) against current working tree."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.hip_src = REPACK_HIP.read_text(encoding="utf-8")
        cls.hpp_src = REPACK_HPP.read_text(encoding="utf-8")
        cls.gm_src = GM_SEAMS_CPP.read_text(encoding="utf-8")
        cls.tq_src = TQ_SEAMS_CPP.read_text(encoding="utf-8")

    def test_r1_live_gr_down_r2_vgpr64_contracts(self) -> None:
        errs = audit_r1_gr_down_r2(self.hip_src)
        self.assertEqual(errs, [], "R1 live repo violations:\n  - " + "\n  - ".join(errs))

    def test_r2_live_qsa_mixed_prep_vgpr64_and_nrot_guard(self) -> None:
        errs = audit_r2_qsa_mixed_prep(self.hip_src, self.hpp_src)
        self.assertEqual(errs, [], "R2 live repo violations:\n  - " + "\n  - ".join(errs))

    def test_r3_live_m6c_weak_symbol_and_39_param_abi(self) -> None:
        errs = audit_r3_m6c_weak_abi(self.tq_src, self.gm_src)
        self.assertEqual(errs, [], "R3 live repo violations:\n  - " + "\n  - ".join(errs))


if __name__ == "__main__":
    unittest.main()
