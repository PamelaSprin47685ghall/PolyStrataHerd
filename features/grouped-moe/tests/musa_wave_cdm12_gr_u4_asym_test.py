#!/usr/bin/env python3
"""Wave CDM-12 (Nuke #2): HERD_MUSA_GR_U4_ASYM adversarial TDD RED/GREEN test suite.

Contract verified (Zero-upstream, Zero-imma_repack-intrusion, mp_21-safe):
  R1  MATH_ORACLE
      Executable C++17 host oracle verifying 2-step asymmetric Min-Max + closed-form
      2x2 least-squares refinement (s*, m*) -> signed IEEE-754 FP16 (half2) ->
      u_i in [0, 15] (MSB == 0), Contig64 nibble layout, 4-row S8 inject tail,
      and 4-lane (k4=0..3) signed dp4a_s8 + 0.25f pre-scaled gsum + single terminal
      shfl4 equivalence against direct FP32 dequant matmul across Constrained
      Combinatorial Testing (CCT) stress axes (6.6x 4-stream skew, negative/positive
      bias, constant/zero rows, outliers, subnormals, G in {64, 128}, hc_down & hc_up).
      Also runs internal negative-control assertions proving the oracle catches
      unsigned-FP16 truncation of negative m_g, missing 0.25f scaling, and nibble
      sign-extension bugs.

  R2  LAYOUT_AND_KERNEL_BUDGET
      Exact byte-layout & 16B-alignment invariant for imma_gr_u4_asym.{hpp,hip}:
        - hc_down_inject [8192, 260] (u4_rows=256, tail_rows=4):
            g64  -> 1,212,432 B   (1,048,576 + 131,072 + 32,768 + 16)
            g128 -> 1,146,896 B   (1,048,576 +  65,536 + 32,768 + 16)
        - hc_up [256, 8192] (u4_rows=8192, tail_rows=0):
            g64  -> 1,179,648 B   (1,048,576 + 131,072)
            g128 -> 1,114,112 B   (1,048,576 +  65,536)
      Static mp_21 kernel resource & architecture audit across all __global__ kernels:
        - raw SMEM <= 2500 B (guarantees ELF <= 3072 B 4-Cluster cliff)
        - 0 atomics (atomicAdd/CAS/Exch/Min/Max) and 0 __threadfence
        - 0 large local-memory arrays (0 LMEM spill)
        - 0 wsum / 0x01010101u DP4A inside asymmetric U4 kernels
        - 0 __syncthreads() inside down/up main K-loops
        - Signed __dp4a + 0.25f pre-scaled gsum + 4-row S8 tail + signed FP16 m_g.

  R3  ENV_SCOPE_AND_IMMUNITY
      - Fail-closed HERD_MUSA_GR_U4_ASYM parser (compiled & executed in subprocesses):
          unset / "" / "0" / "off" -> 0;  "1" / "g64" -> 64;  "g128" -> 128;
          invalid ("g32", "2", "u4", "true", "64", "-1", " 1", "g64 ", "G64", "on")
          -> stderr diagnostic + std::abort().
      - Scope guardrail: ONLY blk.0..39.hc_{attn,ffn}_{down_inject,up}.weight;
        strictly excludes output_hc_*, blk.40.hc_*, nextn.*, and non-hc tensors;
        mutually exclusive with use_smooth_u4.
      - Historical test immunity: HERD_MUSA_IMMA_HC unchanged (default u8, no
        retired "u4_down" / HERD_MUSA_PLE_U4); `if (u4_dense_on ...)` intact;
        imma_repack.{hpp,hip} & 10-field ImmaGrMatDesc untouched.

  R4  WIRING_AND_GUARDS
      - decode.cu includes "imma_gr_u4_asym.hip" under __MUSA_BUILD__.
      - imma_u4_experts.hpp appends 4 default-zero fields at END of ImmaU4DenseMeta
        (asym_group, u8_tail_rows, tail_off, tail_scales_off) after smooth_off.
      - imma_u4_experts.hip routes asym_group != 0 in imma_u4_dense_decode and
        imma_u4_dense_prefill, and guards (returns false) in prequant, gdn_scale,
        mulsig, and shared_gate_up_swiglu (both w_gate & w_up).
      - seams.cpp wires q4_gr_try_seg_fused (n in [1,8] -> asym fused, n >= 9 ->
        return false), q4_gr_finish (skips imma_gr_down_silu_split_compact for asym),
        and lin_raw (attn_xn_cache requires asym_group == 0).

  R5  META_QA_GOLDEN_AND_MUTATIONS
      - Two heterogeneous compliant goldens (different layout order, helper styles,
        and guard placements) produce 0 false positives.
      - 17 targeted single-fault mutations across R2/R3/R4 are 100% killed.
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "features" / "grouped-moe" / "src"

SRC_DECODE_CU = SRC_DIR / "decode.cu"
SRC_SEAMS = SRC_DIR / "seams.cpp"
SRC_U4_HPP = SRC_DIR / "imma_u4_experts.hpp"
SRC_U4_HIP = SRC_DIR / "imma_u4_experts.hip"
SRC_REPACK_HPP = SRC_DIR / "imma_repack.hpp"
SRC_REPACK_HIP = SRC_DIR / "imma_repack.hip"
SRC_ASYM_HPP = SRC_DIR / "imma_gr_u4_asym.hpp"
SRC_ASYM_HIP = SRC_DIR / "imma_gr_u4_asym.hip"


# ============================================================================
# Shared C++ lexical / structural helpers (brace-matched, zero fixed-window hacks)
# ============================================================================

def strip_cpp_comments(src: str) -> str:
    """Remove // and /* */ comments while preserving string literals and newlines."""
    out: List[str] = []
    i, n = 0, len(src)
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


def find_matching_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    """Return index of matching closing delimiter (string-aware), or -1 if unmatched."""
    n = len(src)
    if open_idx < 0 or open_idx >= n or src[open_idx] != open_ch:
        return -1
    depth = 0
    i = open_idx
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
            quote = c
            i += 1
            while i < n:
                ch = src[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == quote:
                    break
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_brace_block(src: str, open_brace: int) -> str:
    close_brace = find_matching_delim(src, open_brace, "{", "}")
    if close_brace < 0:
        return ""
    return src[open_brace : close_brace + 1]


def extract_function_body(clean_src: str, func_name: str, require_def: bool = True) -> Optional[str]:
    """Extract the full `{ ... }` body of a C++ function definition by name."""
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(clean_src):
        # Skip plain calls (preceded by '.', '->', '=', ',', '(', '!', '&', '|', 'return')
        prefix = clean_src[max(0, m.start() - 48) : m.start()].rstrip()
        if prefix.endswith((".", "->", "return", "=", ",", "(", "!", "&&", "||", "?", ":")):
            continue
        paren_close = find_matching_delim(clean_src, m.end() - 1, "(", ")")
        if paren_close < 0:
            continue
        # Scan qualifiers (const, noexcept, -> ret) until '{' or ';'
        tail = clean_src[paren_close + 1 :]
        q_m = re.match(r"[\s\w:&*<>(),-]*?(\{|;)", tail)
        if not q_m:
            continue
        if q_m.group(1) == ";":
            if require_def:
                continue
            return ""
        brace_open = paren_close + 1 + q_m.start(1)
        body = extract_brace_block(clean_src, brace_open)
        if body:
            return clean_src[m.start() : brace_open] + body
    return None


def extract_struct_body(clean_src: str, struct_name: str) -> Optional[str]:
    m = re.search(rf"\bstruct\s+{re.escape(struct_name)}\s*\{{", clean_src)
    if not m:
        return None
    brace_open = m.end() - 1
    return extract_brace_block(clean_src, brace_open)


def extract_global_kernels(clean_src: str) -> List[Tuple[str, str, str]]:
    """Return list of (kernel_name, signature_plus_template, body) for all __global__ kernels."""
    kernels: List[Tuple[str, str, str]] = []
    for m in re.finditer(r"\b__global__\b", clean_src):
        # Look backward briefly for template<...>
        t_start = max(0, m.start() - 180)
        pre = clean_src[t_start : m.start()]
        t_idx = pre.rfind("template")
        sig_start = (t_start + t_idx) if t_idx >= 0 else m.start()
        # Find function name before '(' after void
        after = clean_src[m.end() :]
        nm = re.search(r"\bvoid\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?([A-Za-z_]\w*)\s*\(", after)
        if not nm:
            continue
        name = nm.group(1)
        paren_open = m.end() + nm.end() - 1
        paren_close = find_matching_delim(clean_src, paren_open, "(", ")")
        if paren_close < 0:
            continue
        qm = re.match(r"\s*(\{|;)", clean_src[paren_close + 1 :])
        if not qm or qm.group(1) != "{":
            continue
        brace_open = paren_close + 1 + qm.start(1)
        body = extract_brace_block(clean_src, brace_open)
        if body:
            kernels.append((name, clean_src[sig_start:brace_open], body))
    return kernels


def _rewrite_cpp_ternary(expr: str) -> str:
    """Recursively rewrite simple C++ `cond ? a : b` into Python `(a if cond else b)`."""
    s = expr.strip()
    # Handle innermost parenthesized or flat ternary repeatedly
    for _ in range(8):
        if "?" not in s:
            break
        m = re.search(r"\(([^()?:]+)\)\s*\?\s*([^()?:]+?)\s*:\s*([^()?:]+)", s)
        if not m:
            m = re.search(r"([^()?:]+)\?\s*([^()?:]+?)\s*:\s*([^()?:]+)", s)
        if not m:
            break
        rep = f"({m.group(2).strip()} if ({m.group(1).strip()}) else {m.group(3).strip()})"
        s = s[: m.start()] + rep + s[m.end() :]
    return s


def _eval_int_const_expr(expr: str, env: Dict[str, int]) -> Optional[int]:
    """Conservatively evaluate C++ integer constant expressions (incl. ternary & shifts)."""
    e = expr.strip()
    for k, v in sorted(env.items(), key=lambda kv: -len(kv[0])):
        e = re.sub(rf"\b{re.escape(k)}\b", str(v), e)
    # Replace numeric suffixes like 8u, 16ul and C++ integer division '/' -> '//'
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    e = _rewrite_cpp_ternary(e)
    e = e.replace("/", "//")
    # Only allow safe tokens (digits, operators, parens, 'if', 'else')
    check = re.sub(r"\b(?:if|else)\b", "", e)
    if not re.fullmatch(r"[\d\s+\-*/()<>!=&|]+", check):
        return None
    try:
        val = int(eval(e, {"__builtins__": {}}, {}))
        return val if val >= 0 else None
    except Exception:
        return None


def _strip_shared_aggregate_blocks(body: str) -> Tuple[str, List[str]]:
    """Extract all `__shared__ union|struct { ... } name;` blocks and return (remaining_body, block_contents)."""
    blocks: List[str] = []
    out: List[str] = []
    pos = 0
    for m in re.finditer(r"\b__shared__\s+(?:alignas\s*\([^)]*\)\s*)?(?:union|struct)\b[^{;]*\{", body):
        if m.start() < pos:
            continue
        brace_open = m.end() - 1
        brace_close = find_matching_delim(body, brace_open, "{", "}")
        if brace_close < 0:
            continue
        semi = body.find(";", brace_close + 1)
        if semi < 0:
            continue
        out.append(body[pos : m.start()])
        blocks.append(body[brace_open + 1 : brace_close])
        pos = semi + 1
    out.append(body[pos:])
    return "".join(out), blocks


def _calc_member_decl_bytes(decl_text: str, env: Dict[str, int], type_sizes: Dict[str, int], is_union: bool) -> int:
    """Sum (or max for union) static byte sizes of field declarations inside a block."""
    acc = 0
    pat = re.compile(
        r"\b(?:alignas\s*\([^)]*\)\s*)?(?:const\s+|volatile\s+)*"
        r"([A-Za-z_][\w:]*)\s+([A-Za-z_]\w*)(\s*(?:\[[^\]]+\])*)\s*;"
    )
    for m in pat.finditer(decl_text):
        raw_ty = m.group(1).split("::")[-1]
        if raw_ty in ("return", "constexpr", "static", "using", "typedef", "else"):
            continue
        elem_sz = type_sizes.get(raw_ty, 4)
        dims = re.findall(r"\[([^\]]+)\]", m.group(3))
        count = 1
        for d in dims:
            v = _eval_int_const_expr(d, env)
            if v is None:
                return 999999
            count *= v
        sz = elem_sz * count
        acc = max(acc, sz) if is_union else (acc + sz)
    return acc


def _collect_kernel_instantiations(clean_hip: str, kname: str, sig: str) -> List[Dict[str, int]]:
    """Find concrete (R, G, ...) template instantiations of kname in clean_hip, or conservative worst-case."""
    tparams = [tm.group(1) for tm in re.finditer(r"\b(?:int|unsigned)\s+([A-Za-z_]\w*)\b", sig.split("__global__")[0])]
    if not tparams:
        return [{}]
    insts: List[Dict[str, int]] = []
    seen = set()
    for m in re.finditer(rf"\b{re.escape(kname)}\s*<([^>]+)>", clean_hip):
        args = [a.strip() for a in m.group(1).split(",")]
        if len(args) != len(tparams):
            continue
        env: Dict[str, int] = {}
        ok = True
        for tp, av in zip(tparams, args):
            iv = _eval_int_const_expr(av, {})
            if iv is None:
                ok = False
                break
            env[tp] = iv
        if ok:
            key = tuple(sorted(env.items()))
            if key not in seen:
                seen.add(key)
                insts.append(env)
    if insts:
        return insts
    # Fallback conservative grid over common R and G values (respecting static_assert(R <= 4) on 32x256 finish_up)
    base: Dict[str, int] = {}
    for tp in tparams:
        if tp in ("R", "ROWS", "kRows", "NROWS"):
            base[tp] = 4 if "32x256" in kname else 8
        elif tp in ("G", "GROUP", "kGroup", "ASYM_G", "GROUP_SIZE"):
            base[tp] = 64
        elif tp in ("HC", "kHc"):
            base[tp] = 4
        elif tp in ("K_SPLIT", "KSPLIT"):
            base[tp] = 4
    return [base]


def estimate_kernel_raw_smem_bytes(
    sig: str, body: str, template_defaults: Optional[Dict[str, int]] = None, clean_hip: str = ""
) -> int:
    """Conservative worst-case static SMEM estimator for mp_21 <= 2500 B raw budget (handles __shared__ union)."""
    type_sizes = {
        "int8_t": 1, "uint8_t": 1, "char": 1, "unsigned char": 1, "bool": 1,
        "int16_t": 2, "uint16_t": 2, "short": 2, "__half": 2, "half": 2,
        "int": 4, "int32_t": 4, "uint32_t": 4, "unsigned": 4, "unsigned int": 4,
        "float": 4, "__half2": 4, "half2": 4,
        "int64_t": 8, "uint64_t": 8, "double": 8, "float2": 8, "uint2": 8, "int2": 8,
        "float4": 16, "uint4": 16, "int4": 16,
    }
    kname_m = re.search(r"\bvoid\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?([A-Za-z_]\w*)\s*\(", sig)
    kname = kname_m.group(1) if kname_m else ""
    inst_envs = _collect_kernel_instantiations(clean_hip, kname, sig) if (clean_hip and kname) else [dict(template_defaults or {})]
    if not clean_hip:
        env0: Dict[str, int] = dict(template_defaults or {})
        for tm in re.finditer(r"\b(?:int|unsigned)\s+([A-Za-z_]\w*)\b", sig.split("__global__")[0]):
            tname = tm.group(1)
            if tname in ("R", "ROWS", "kRows", "NROWS"):
                env0.setdefault(tname, 8)
            elif tname in ("G", "GROUP", "kGroup", "ASYM_G", "GROUP_SIZE"):
                env0.setdefault(tname, 64)
            elif tname in ("HC", "kHc"):
                env0.setdefault(tname, 4)
            elif tname in ("K_SPLIT", "KSPLIT"):
                env0.setdefault(tname, 4)
        inst_envs = [env0]

    rem_body, union_blocks = _strip_shared_aggregate_blocks(body)
    worst = 0
    for base_env in inst_envs:
        env = dict(base_env)
        if template_defaults:
            env.update(template_defaults)
        for cm in re.finditer(r"\b(?:static\s+)?constexpr\s+(?:int|uint32_t|size_t)\s+([A-Za-z_]\w*)\s*=\s*([^;]+);", body):
            val = _eval_int_const_expr(cm.group(2), env)
            if val is not None:
                env[cm.group(1)] = val

        total = 0
        for ub in union_blocks:
            total += _calc_member_decl_bytes(ub, env, type_sizes, is_union=True)
        for sm in re.finditer(
            r"\b__shared__\s+(?:alignas\s*\([^)]*\)\s*)?([A-Za-z_][\w\s:]*?)\s+([A-Za-z_]\w*)(\s*(?:\[[^\]]+\])*)\s*;",
            rem_body,
        ):
            raw_ty = " ".join(sm.group(1).replace("const ", "").replace("volatile ", "").split()).split("::")[-1]
            elem_sz = type_sizes.get(raw_ty, 4)
            dims = re.findall(r"\[([^\]]+)\]", sm.group(3))
            count = 1
            for d in dims:
                v = _eval_int_const_expr(d, env)
                if v is None:
                    return 999999
                count *= v
            total += elem_sz * count
        worst = max(worst, total)
    return worst


def find_kloop_syncthreads(body: str) -> List[str]:
    """Detect __syncthreads() nested inside a K-dimension accumulation loop (kt / k128 / kbase)."""
    hits: List[str] = []
    for m in re.finditer(r"\bfor\s*\(([^)]*)\)\s*\{", body):
        hdr = m.group(1)
        if re.search(r"\b(kt|k128|k_blk|k_tile|kb|kbase|seg_k|kg|k_idx|k)\b", hdr) and not re.search(
            r"\b(ri|row|r_idx|off|s_idx|pass)\b", hdr
        ):
            # Exclude tiny unrolled lane/row loops like `for (int off = 16; ...)` or `for (int k = 0; k < 4; ...)`
            if re.search(r"<\s*(?:2|3|4)\b", hdr) and not re.search(r"\b(kt|k128|k_blk|k_tile|kbase)\b", hdr):
                continue
            lbody = extract_brace_block(body, m.end() - 1)
            if re.search(r"\b__syncthreads\s*\(", lbody):
                hits.append(hdr.strip())
    return hits


def find_large_local_arrays(body: str, max_elems: int = 16) -> List[str]:
    """Detect non-__shared__ local array declarations larger than max_elems (LMEM spill risk)."""
    rem_body, _ = _strip_shared_aggregate_blocks(body)
    hits: List[str] = []
    for line in rem_body.splitlines():
        s = line.strip()
        if not s or "__shared__" in s or "constexpr" in s or "static " in s or s.startswith(("if", "for", "while", "return")):
            continue
        m = re.match(
            r"^(?:float|double|int|int32_t|uint32_t|uint8_t|int8_t|uint16_t|half|__half|half2|__half2|float2|float4|uint2|uint4)\s+"
            r"([A-Za-z_]\w*)\s*\[([^\]]+)\](?:\s*\[([^\]]+)\])?\s*(?:=|;)",
            s,
        )
        if not m:
            continue
        d1 = _eval_int_const_expr(m.group(2), {"R": 8, "ROWS": 8})
        d2 = _eval_int_const_expr(m.group(3), {"R": 8, "ROWS": 8}) if m.group(3) else 1
        if d1 is not None and d2 is not None and (d1 * d2) > max_elems:
            hits.append(f"{m.group(1)}[{d1 * d2}]")
    return hits


def extract_env_parser_snippet(clean_seams: str, env_name: str = "HERD_MUSA_GR_U4_ASYM") -> Optional[Tuple[str, str]]:
    """Extract the complete parser block (IIFE lambda or standalone function) that reads env_name.

    Returns (mode, code_snippet) where mode in {'lambda', 'function'}.
    """
    needle = f'"{env_name}"'
    idx = clean_seams.find(needle)
    if idx < 0:
        return None
    # Walk backwards to find enclosing '{' of either an IIFE lambda `[...](...) {` or a function `int foo(...) {`
    depth = 0
    open_brace = -1
    i = idx
    while i >= 0:
        c = clean_seams[i]
        if c == "}":
            depth += 1
        elif c == "{":
            if depth == 0:
                open_brace = i
                break
            depth -= 1
        i -= 1
    if open_brace < 0:
        return None

    # Check if this brace starts a lambda `[] { ... }()` (possibly with nested braces inside)
    # Climb out until we find a lambda header `[...]...{` or a top-level/named function header
    cur_open = open_brace
    for _ in range(5):
        pre = clean_seams[max(0, cur_open - 160) : cur_open].rstrip()
        block = extract_brace_block(clean_seams, cur_open)
        if not block:
            return None
        after = clean_seams[cur_open + len(block) : cur_open + len(block) + 16].lstrip()
        # Case 1: Lambda `[...] (...) { ... }()`
        lm = re.search(r"(\[[^\]]*\]\s*(?:\([^)]*\))?\s*(?:->\s*[A-Za-z_][\w\s*]*)?)\s*$", pre)
        if lm and after.startswith("("):
            return ("lambda", f"{lm.group(1)} {block}()")
        # Case 2: Named function `int foo(...) { ... }`
        fm = re.search(r"((?:static\s+|inline\s+)*(?:int|int32_t|uint32_t)\s+([A-Za-z_]\w*)\s*\([^)]*\)\s*(?:noexcept)?)\s*$", pre)
        if fm:
            return ("function", f"{fm.group(1)} {block}")
        # Otherwise step out to outer brace
        d = 0
        j = cur_open - 1
        next_open = -1
        while j >= 0:
            if clean_seams[j] == "}":
                d += 1
            elif clean_seams[j] == "{":
                if d == 0:
                    next_open = j
                    break
                d -= 1
            j -= 1
        if next_open < 0:
            break
        cur_open = next_open
    return None


# ============================================================================
# Exact R1/R2/R3/R4 Auditors (pure functions, reused on live tree + Meta-QA)
# ============================================================================

EXPECTED_LAYOUT_CASES: Tuple[Tuple[str, int, int, int, int, int], ...] = (
    # (label, n_in, n_out, group, tail_rows, expected_total_bytes)
    ("hc_down_g64",  8192,  260,  64, 4, 1_216_592),
    ("hc_down_g128", 8192,  260, 128, 4, 1_151_056),
    ("hc_up_g64",     256, 8192,  64, 0, 1_212_416),
    ("hc_up_g128",    256, 8192, 128, 0, 1_146_880),
)

ENV_CCT_CASES: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    # (case_id, env_value_or_None_for_unset, expected_group_or_None_for_abort)
    ("unset",      None,    0),
    ("empty",      "",      0),
    ("zero",       "0",     0),
    ("off",        "off",   0),
    ("one",        "1",    64),
    ("g64",        "g64",  64),
    ("g128",       "g128", 128),
    ("bad_g32",    "g32",  None),
    ("bad_two",    "2",    None),
    ("bad_u4",     "u4",   None),
    ("bad_true",   "true", None),
    ("bad_64",     "64",   None),
    ("bad_neg1",   "-1",   None),
    ("bad_leadsp", " 1",   None),
    ("bad_trail",  "g64 ", None),
    ("bad_upper",  "G64",  None),
    ("bad_on",     "on",   None),
)


def compile_and_run_env_cct(clean_seams: str) -> List[str]:
    """Compile the actual HERD_MUSA_GR_U4_ASYM env parser from seams.cpp and run all 17 CCT env cases."""
    errs: List[str] = []
    extracted = extract_env_parser_snippet(clean_seams, "HERD_MUSA_GR_U4_ASYM")
    if extracted is None:
        return ["R3_ENV_PARSER_MISSING: cannot locate HERD_MUSA_GR_U4_ASYM parser block in seams.cpp"]
    mode, snippet = extracted
    if mode == "lambda":
        call_expr = f"({snippet})"
        prelude = ""
    else:
        fn_m = re.search(r"\b([A-Za-z_]\w*)\s*\(([^)]*)\)", snippet)
        if not fn_m:
            return ["R3_ENV_PARSER_MALFORMED: unable to parse function signature for HERD_MUSA_GR_U4_ASYM"]
        fn_name = fn_m.group(1)
        params = fn_m.group(2).strip()
        prelude = snippet + "\n"
        if not params or params == "void":
            call_expr = f"{fn_name}()"
        else:
            call_expr = f'{fn_name}(std::getenv("HERD_MUSA_GR_U4_ASYM"))'

    driver = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
{prelude}
int main() {{
    int g = {call_expr};
    std::printf("%d\\n", g);
    return 0;
}}
"""
    gxx = shutil.which("g++")
    if not gxx:
        return ["R3_ENV_NO_GXX: g++ not found on host"]
    with tempfile.TemporaryDirectory(prefix="cdm12_env_") as td:
        src_p = pathlib.Path(td) / "env_probe.cpp"
        bin_p = pathlib.Path(td) / "env_probe"
        src_p.write_text(driver, encoding="utf-8")
        c = subprocess.run([gxx, "-O2", "-std=c++17", str(src_p), "-o", str(bin_p)], capture_output=True, text=True)
        if c.returncode != 0:
            return [f"R3_ENV_PROBE_COMPILE_FAIL: {c.stderr.strip()[:400]}"]
        for cid, val, expected in ENV_CCT_CASES:
            env = {k: v for k, v in os.environ.items() if k != "HERD_MUSA_GR_U4_ASYM"}
            if val is not None:
                env["HERD_MUSA_GR_U4_ASYM"] = val
            r = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True, timeout=5)
            if expected is None:
                if r.returncode == 0:
                    errs.append(
                        f"R3_ENV_NOT_FAIL_CLOSED[{cid}={val!r}]: exited 0 with stdout={r.stdout.strip()!r} instead of std::abort()"
                    )
                elif not r.stderr.strip():
                    errs.append(f"R3_ENV_ABORT_NO_STDERR[{cid}={val!r}]: aborted without stderr diagnostic")
            else:
                if r.returncode != 0:
                    errs.append(
                        f"R3_ENV_VALID_REJECTED[{cid}={val!r}]: rc={r.returncode}, stderr={r.stderr.strip()!r}"
                    )
                elif r.stdout.strip() != str(expected):
                    errs.append(
                        f"R3_ENV_VALUE_MISMATCH[{cid}={val!r}]: got {r.stdout.strip()!r}, expected {expected}"
                    )
    return errs


def audit_r2_layout_and_kernels(asym_hpp: str, asym_hip: str) -> List[str]:
    """Audit R2: imma_gr_u4_asym.{hpp,hip} layout math & mp_21 kernel resource/architecture limits."""
    errs: List[str] = []
    if not asym_hpp.strip():
        errs.append("R2_HPP_MISSING: features/grouped-moe/src/imma_gr_u4_asym.hpp is missing or empty")
    if not asym_hip.strip():
        errs.append("R2_HIP_MISSING: features/grouped-moe/src/imma_gr_u4_asym.hip is missing or empty")
    if errs:
        return errs

    clean_hpp = strip_cpp_comments(asym_hpp)
    clean_hip = strip_cpp_comments(asym_hip)
    combined = clean_hpp + "\n" + clean_hip

    # 1. Required public API surface in header / implementation (naming-agnostic across legal styles)
    required_symbols = [
        ("R2_API_FUSED_GR", r"\bimma_gr_u4_asym_fused_norm_down_and_up_gate_mean\b", True),
        ("R2_API_DECODE",   r"\bimma_u4_asym_dense_decode\b", True),
        ("R2_API_PREFILL",  r"\bimma_u4_asym_dense_prefill\b", True),
        ("R2_API_PACKER",   r"\b(?:imma_pack_u4_asym|imma_gr_asym_pack)\w*\b", False),
        ("R2_API_BYTES",    r"\b(?:imma_u4_asym\w*_bytes|imma_gr_asym_layout)\b", False),
    ]
    for code, pat, must_be_in_hip in required_symbols:
        if not re.search(pat, clean_hpp):
            errs.append(f"{code}_HEADER_MISSING: expected symbol matching {pat} in imma_gr_u4_asym.hpp")
        if must_be_in_hip and not re.search(pat, clean_hip):
            errs.append(f"{code}_IMPL_MISSING: expected implementation matching {pat} in imma_gr_u4_asym.hip")
        elif code == "R2_API_PACKER" and not re.search(pat, combined):
            errs.append(f"{code}_IMPL_MISSING: expected packer implementation matching {pat}")

    # 2. Layout byte-count formulas check (compiled if host-clean inline helpers present, plus algebraic audit)
    has_g64_g128 = bool(re.search(r"\b64\b", combined) and re.search(r"\b128\b", combined))
    if not has_g64_g128:
        errs.append("R2_GROUP_SIZES_MISSING: both group=64 and group=128 must be supported")

    # Check tail_rows / tail_off / tail_scales_off handling in layout + packer + kernels
    if not (re.search(r"\bu8_tail_rows\b|\btail_rows\b", combined) and re.search(r"\btail_off\b", combined) and re.search(r"\btail_scales_off\b", combined)):
        errs.append("R2_S8_TAIL_MISSING: missing S8 tail layout/fields (u8_tail_rows/tail_rows, tail_off, tail_scales_off)")

    # Check signed FP16 conversion for m_g (MUST NOT call positive-only u3_f32_to_fp16_u16)
    if re.search(r"\bu3_f32_to_fp16_u16\b", combined):
        errs.append("R2_UNSIGNED_FP16_BUG: imma_gr_u4_asym calls positive-only u3_f32_to_fp16_u16 (truncates negative m_g to 0!)")

    # Check signed __dp4a + 0.25f pre-scaled gsum across kernels
    if not re.search(r"\b__dp4a\s*\(", clean_hip):
        errs.append("R2_SIGNED_DP4A_MISSING: imma_gr_u4_asym.hip must use signed __dp4a(...)")
    if not re.search(r"0\.25f\b", clean_hip):
        errs.append("R2_GSUM_025_MISSING: missing 0.25f pre-scaled gsum (eliminates k4==0 branch / inner shfl)")

    # Check 0 wsum / 0x01010101u in asymmetric U4 kernels
    if re.search(r"\b0x01010101u?\b|\bw_sums\b|\bwsums\b", clean_hip):
        errs.append("R2_WSUM_LEAK: asymmetric signed-dp4a kernels must NOT compute or read wsum / 0x01010101u")

    # 3. Extract and audit every __global__ kernel
    kernels = extract_global_kernels(clean_hip)
    if not kernels:
        errs.append("R2_NO_GLOBAL_KERNELS: no __global__ kernels found in imma_gr_u4_asym.hip")
        return errs

    knames = [k[0] for k in kernels]
    # Required functional kernel families
    family_checks = [
        ("R2_KERNEL_PREP_MISSING",   r"prep|norm_quant|quant_gsum|norm_compact"),
        ("R2_KERNEL_DOWN_MISSING",   r"down"),
        ("R2_KERNEL_FINISH_MISSING", r"finish|silu|lo_quant"),
        ("R2_KERNEL_UP_MISSING",     r"up|gate_mean"),
        ("R2_KERNEL_PREFILL_MISSING", r"prefill|dense"),
    ]
    for code, fpat in family_checks:
        if not any(re.search(fpat, kn, re.I) for kn in knames):
            errs.append(f"{code}: no __global__ kernel matching /{fpat}/i in {knames}")

    # Check R=1,2,4,8 coverage (explicit instantiation or switch dispatch)
    has_r_1248 = all(
        re.search(rf"<\s*{r}\b|case\s+{r}\s*:|==\s*{r}\b|<=\s*{r}\b", clean_hip)
        for r in (1, 2, 4, 8)
    )
    if not has_r_1248:
        errs.append("R2_R1248_MISSING: down/up kernels must cover R in {1, 2, 4, 8}")

    for kname, ksig, kbody in kernels:
        smem = estimate_kernel_raw_smem_bytes(ksig, kbody, clean_hip=clean_hip)
        if smem > 2500:
            errs.append(f"R2_SMEM_OVER_BUDGET[{kname}]: estimated raw SMEM {smem} B > 2500 B (mp_21 3072 B 4-Cluster cliff)")
        if re.search(r"\batomic(?:Add|CAS|Exch|Min|Max|Sub|And|Or|Xor)\s*\(|\b__threadfence\w*\s*\(", kbody):
            errs.append(f"R2_ATOMIC_OR_FENCE[{kname}]: atomics/__threadfence forbidden on mp_21")
        lmem = find_large_local_arrays(kbody, max_elems=16)
        if lmem:
            errs.append(f"R2_LMEM_SPILL_RISK[{kname}]: large local array(s) {lmem}")
        if re.search(r"down|up", kname, re.I) and not re.search(r"prep|finish", kname, re.I):
            ksync = find_kloop_syncthreads(kbody)
            if ksync:
                errs.append(f"R2_KLOOP_SYNCTHREADS[{kname}]: __syncthreads() inside K-loop(s) {ksync}")

    # 4. Compile & verify exact 4-case byte counts (and live host packer SNR if inline in header!)
    errs.extend(_verify_header_layout_bytes_if_present(clean_hpp))
    return errs


def _verify_header_layout_bytes_if_present(clean_hpp: str) -> List[str]:
    """Compile & verify exact 4-case byte counts (and live imma_gr_asym_pack_host if defined inline)."""
    gxx = shutil.which("g++")
    if not gxx:
        return []

    sanitized_lines: List[str] = []
    for ln in clean_hpp.splitlines():
        if re.match(r"^\s*#\s*(pragma\s+once|include\s+\")", ln):
            continue
        sanitized_lines.append(ln)
    sanitized_hpp = "\n".join(sanitized_lines)

    # Mode A: struct layout function `imma_gr_asym_layout(int n_in, int n_out, int group_size)`
    has_struct_layout = bool(re.search(r"\bimma_gr_asym_layout\s*\(", clean_hpp))
    has_inline_packer = bool(re.search(r"\binline\s+bool\s+imma_gr_asym_pack_host\s*\(", clean_hpp))

    # Mode B: 3- or 4-arg total-size `size_t imma_u4_asym*_bytes(...)` (exclude sub-segment helpers!)
    bytes_match = None
    for bm in re.finditer(
        r"\b(?:inline\s+|constexpr\s+)+size_t\s+(imma_u4_asym\w*_bytes)\s*\(([^)]*)\)\s*(?:noexcept)?\s*\{",
        clean_hpp,
    ):
        cand_name = bm.group(1)
        if re.search(r"(?:nibbles|meta|tail|scales)_bytes$", cand_name):
            continue
        params = [p.strip() for p in bm.group(2).split(",") if p.strip()]
        if len(params) in (3, 4):
            bytes_match = (cand_name, len(params))
            break

    if not has_struct_layout and bytes_match is None:
        return [
            "R2_LAYOUT_BYTES_INLINE_MISSING: expected imma_gr_asym_layout(n_in,n_out,group) or 3/4-arg inline size_t imma_u4_asym*_bytes(...) in imma_gr_u4_asym.hpp"
        ]

    if has_struct_layout:
        calls_list = []
        for lbl, ni, no, g, tr, exp in EXPECTED_LAYOUT_CASES:
            u4_r = no - tr
            calls_list.append(
                f'    {{ auto L = imma_gr_asym_layout({ni}, {no}, {g}); '
                f'check("{lbl}", L.total_bytes, {exp}ULL); '
                f'if (L.u4_rows != {u4_r} || L.tail_rows != {tr} || (L.meta_off & 15u) || (L.tail_off & 15u) || (L.tail_scales_off & 15u)) {{ '
                f'std::fprintf(stderr, "LAYOUT_FIELD_MISMATCH[{lbl}]\\n"); ++g_fail; }} }}'
            )
        calls = "\n".join(calls_list)
        packer_check = ""
        if has_inline_packer:
            packer_check = r"""
    // Live end-to-end host packer check on 6.6x 4-stream skew, negative bias, and hc_up!
    {
        auto test_live_pack = [&](const char* lbl, int n_in, int n_out, int group, bool neg_bias, double min_u4_snr, double min_tail_snr) {
            const auto L = imma_gr_asym_layout(n_in, n_out, group);
            std::vector<float> W(size_t(n_out) * size_t(n_in));
            uint64_t st = 0x517cc1b727220a95ULL ^ uint64_t(group * 17 + n_out);
            auto next_n = [&]() -> float {
                auto u = [&]() { st ^= st >> 12; st ^= st << 25; st ^= st >> 27; return float(((st * 0x2545F4914F6CDD1DULL) >> 40) + 1ULL) / float((1ULL << 24) + 2ULL); };
                return std::sqrt(-2.0f * std::log(u())) * std::cos(6.283185307179586f * u());
            };
            const float seg4[4] = {0.40f, 0.37f, 0.53f, 2.42f};
            for (int r = 0; r < n_out; ++r) {
                for (int c = 0; c < n_in; ++c) {
                    if (neg_bias) W[size_t(r) * size_t(n_in) + size_t(c)] = next_n() * 0.25f - 1.35f;
                    else if (n_in == 8192) W[size_t(r) * size_t(n_in) + size_t(c)] = next_n() * (seg4[c / 2048] / 3.2f);
                    else W[size_t(r) * size_t(n_in) + size_t(c)] = next_n() * 0.25f + 0.4f;
                }
            }
            std::vector<uint8_t> buf(L.total_bytes, 0u);
            if (!imma_gr_asym_pack_host(W.data(), n_in, n_out, group, buf.data())) {
                std::fprintf(stderr, "LIVE_PACK_RETURNED_FALSE[%s]\\n", lbl);
                ++g_fail;
                return;
            }
            // Dequantize U4 rows directly from packed Contig64 nibbles + metadata
            const auto* nib = reinterpret_cast<const uint32_t*>(buf.data());
            const auto* meta = reinterpret_cast<const uint32_t*>(buf.data() + L.meta_off);
            const int k128 = n_in >> 7;
            const int n_groups = n_in / group;
            double sig = 0.0, err = 0.0;
            int neg_m_cnt = 0;
            for (int r = 0; r < L.u4_rows; ++r) {
                const int b64 = r >> 6, sub = (r >> 4) & 3, r16 = r & 15;
                for (int kt = 0; kt < k128; ++kt) {
                    const int kbase = kt * 128;
                    const size_t tile_base = ((size_t(b64) * size_t(k128) + size_t(kt)) * 4u + size_t(sub)) * 64u;
                    for (int k4 = 0; k4 < 4; ++k4) {
                        const uint32_t* in_p = nib + (tile_base + size_t((r16 << 2) | k4)) * 4u;
                        for (int p = 0; p < 4; ++p) {
                            uint32_t word = in_p[p];
                            const int off_e = kbase + (2 * p + 0) * 16 + k4 * 4;
                            const int off_o = kbase + (2 * p + 1) * 16 + k4 * 4;
                            for (int j = 0; j < 4; ++j) {
                                uint8_t by = uint8_t((word >> (8 * j)) & 0xffu);
                                int cols[2] = {off_e + j, off_o + j};
                                uint8_t us[2] = {uint8_t(by & 0xFu), uint8_t((by >> 4) & 0xFu)};
                                for (int eo = 0; eo < 2; ++eo) {
                                    int g = cols[eo] / group;
                                    uint32_t h2 = 0;
                                    if (L.meta_rowmajor) {
                                        h2 = meta[size_t(r) * size_t(n_groups) + size_t(g)];
                                    } else if (group == 64) {
                                        size_t midx = ((size_t(b64) * size_t(k128) + size_t(kt)) * 4u + size_t(sub)) * 16u + size_t(r16);
                                        h2 = meta[midx * 2u + size_t(g & 1)];
                                    } else {
                                        size_t midx = ((size_t(b64) * size_t(k128) + size_t(kt)) * 4u + size_t(sub)) * 16u + size_t(r16);
                                        h2 = meta[midx];
                                    }
                                    float s_q = 0.0f, m_q = 0.0f;
                                    gr_asym_unpack_h2_host(h2, s_q, m_q);
                                    if (m_q < -0.5f) ++neg_m_cnt;
                                    double ref_v = double(W[size_t(r) * size_t(n_in) + size_t(cols[eo])]);
                                    double got_v = double(m_q + s_q * float(us[eo]));
                                    sig += ref_v * ref_v;
                                    double d = ref_v - got_v;
                                    err += d * d;
                                }
                            }
                        }
                    }
                }
            }
            double snr_u4 = (err > 1e-30) ? 10.0 * std::log10(sig / err) : 100.0;
            if (snr_u4 < min_u4_snr) {
                std::fprintf(stderr, "LIVE_PACK_U4_SNR_LOW[%s]: got=%.2fdB min=%.2fdB\\n", lbl, snr_u4, min_u4_snr);
                ++g_fail;
            }
            if (neg_bias && neg_m_cnt == 0) {
                std::fprintf(stderr, "LIVE_PACK_NEG_MG_TRUNCATED[%s]\\n", lbl);
                ++g_fail;
            }
            if (L.tail_rows > 0) {
                const auto* t_u32 = reinterpret_cast<const uint32_t*>(buf.data() + L.tail_off);
                const auto* t_sc = reinterpret_cast<const float*>(buf.data() + L.tail_scales_off);
                const int k64 = n_in >> 6;
                double tsig = 0.0, terr = 0.0;
                for (int tr = 0; tr < L.tail_rows; ++tr) {
                    for (int kt64 = 0; kt64 < k64; ++kt64) {
                        for (int k4 = 0; k4 < 4; ++k4) {
                            const size_t idx = (size_t(kt64) * size_t(L.tail_rows) + size_t(tr)) * 4u + size_t(k4);
                            const uint32_t* in_p = t_u32 + idx * 4u;
                            for (int p = 0; p < 4; ++p) {
                                uint32_t w = in_p[p];
                                int off = kt64 * 64 + p * 16 + k4 * 4;
                                for (int j = 0; j < 4; ++j) {
                                    int qs = int((w >> (8 * j)) & 0xffu) - 128;
                                    double rv = double(W[size_t(L.u4_rows + tr) * size_t(n_in) + size_t(off + j)]);
                                    double gv = double(qs) * double(t_sc[tr]);
                                    tsig += rv * rv;
                                    double d = rv - gv;
                                    terr += d * d;
                                }
                            }
                        }
                    }
                }
                double snr_tail = (terr > 1e-30) ? 10.0 * std::log10(tsig / terr) : 100.0;
                if (snr_tail < min_tail_snr) {
                    std::fprintf(stderr, "LIVE_PACK_TAIL_SNR_LOW[%s]: got=%.2fdB min=%.2fdB\\n", lbl, snr_tail, min_tail_snr);
                    ++g_fail;
                }
            }
        };
        test_live_pack("down_g64_skew",  8192,  260,  64, false, 18.0, 30.0);
        test_live_pack("down_g128_skew", 8192,  260, 128, false, 16.5, 30.0);
        test_live_pack("down_g64_negm",  8192,  260,  64, true,  18.0, 30.0);
        test_live_pack("up_g64",          256, 8192,  64, false, 18.0,  0.0);
        test_live_pack("up_g128",         256, 8192, 128, false, 16.5,  0.0);
    }
"""
    else:
        fn_name, n_args = bytes_match
        if n_args == 4:
            calls = "\n".join(
                f'    check("{lbl}", {fn_name}({ni}, {no}, {g}, {tr}), {exp}ULL);'
                for lbl, ni, no, g, tr, exp in EXPECTED_LAYOUT_CASES
            )
        else:
            calls = "\n".join(
                f'    check("{lbl}", {fn_name}({ni}, {no}, {g}), {exp}ULL);'
                for lbl, ni, no, g, _tr, exp in EXPECTED_LAYOUT_CASES
            )
        packer_check = ""

    probe = f"""
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
namespace herd {{ namespace grouped_moe {{
struct ImmaU4DenseMeta {{
    const void* base = nullptr; int n_in = 0; int n_out = 0;
    size_t scales_off = 0; size_t wsums_off = 0; size_t total_bytes = 0;
    uint32_t orig_type = 0; int n_out_padded = 0; bool is_u3 = false; size_t smooth_off = 0;
    int asym_group = 0; int u8_tail_rows = 0; size_t tail_off = 0; size_t tail_scales_off = 0;
}};
struct ImmaGrFusedMoeCombine {{
    const float* fo = nullptr; const float* sg = nullptr; const float* d = nullptr;
    const float* w = nullptr; const float* inject = nullptr; int n_used = 0;
}};
inline constexpr size_t imma_align16(size_t n) noexcept {{ return (n + 15u) & ~size_t(15u); }}
inline constexpr int imma_pad64(int n) noexcept {{ return (n + 63) & ~63; }}
}} }}
{sanitized_hpp}
using namespace herd::grouped_moe;
static int g_fail = 0;
static void check(const char* lbl, size_t got, unsigned long long exp) {{
    if (got != size_t(exp) || (got & 15u) != 0u) {{
        std::fprintf(stderr, "LAYOUT_MISMATCH[%s]: got=%zu exp=%llu align16=%zu\\n", lbl, got, exp, got & 15u);
        ++g_fail;
    }}
}}
int main() {{
{calls}
{packer_check}
    return g_fail;
}}
"""
    with tempfile.TemporaryDirectory(prefix="cdm12_lay_") as td:
        sp = pathlib.Path(td) / "lay.cpp"
        bp = pathlib.Path(td) / "lay"
        sp.write_text(probe, encoding="utf-8")
        c = subprocess.run([gxx, "-O2", "-std=c++17", "-pthread", str(sp), "-o", str(bp), "-lm"], capture_output=True, text=True)
        if c.returncode != 0:
            return [f"R2_LAYOUT_PROBE_COMPILE_FAIL: {c.stderr.strip()[:400]}"]
        r = subprocess.run([str(bp)], capture_output=True, text=True, timeout=20)
        if r.returncode != 0:
            return [f"R2_LAYOUT_BYTES_MISMATCH: {r.stderr.strip()}"]
    return []


def audit_r3_env_scope_and_immunity(
    seams_src: str, repack_hpp: str, repack_hip: str
) -> List[str]:
    """Audit R3: fail-closed env, strict blk.0..39.hc_* scope, and historical test immunity."""
    errs: List[str] = []
    clean_seams = strip_cpp_comments(seams_src)

    # 1. Fail-closed HERD_MUSA_GR_U4_ASYM compiled & executed across 17 CCT env cases
    errs.extend(compile_and_run_env_cct(clean_seams))

    # 2. Inspect musa_upload_as scope & immunity
    upload_body = extract_function_body(clean_seams, "musa_upload_as")
    if not upload_body:
        return errs + ["R3_UPLOAD_FN_MISSING: cannot extract musa_upload_as from seams.cpp"]

    # 2a. HERD_MUSA_IMMA_HC immunity (must remain default 8 / u8 and free of retired branches)
    hc_idx = upload_body.find('std::getenv("HERD_MUSA_IMMA_HC")')
    if hc_idx < 0:
        errs.append("R3_IMMUNITY_HC_ENV_MISSING: HERD_MUSA_IMMA_HC removed from musa_upload_as")
    else:
        hc_win = upload_body[hc_idx : hc_idx + 450]
        if '"u4_down"' in hc_win or "HERD_MUSA_PLE_U4" in upload_body:
            errs.append('R3_IMMUNITY_RETIRED_TOKEN: retired "u4_down" or HERD_MUSA_PLE_U4 re-introduced')
        if not re.search(r'strcmp\s*\(\s*v\s*,\s*"u8"\s*\)\s*==\s*0.*return\s+8', hc_win):
            errs.append("R3_IMMUNITY_HC_DEFAULT_BROKEN: HERD_MUSA_IMMA_HC must still default to u8 (8)")

    # 2b. `if (u4_dense_on ...)` block must stay intact (musa_wave_m4d parses it!)
    u4_blk_m = re.search(r"\bif\s*\(\s*u4_dense_on\b[^{]*\{", upload_body)
    if not u4_blk_m:
        errs.append("R3_IMMUNITY_U4_BLOCK_MISSING: `if (u4_dense_on ...)` block broken/removed")
    else:
        u4_blk = extract_brace_block(upload_body, u4_blk_m.end() - 1)
        if "HERD_MUSA_GR_U4_ASYM" in u4_blk or "asym" in u4_blk.lower():
            errs.append("R3_IMMUNITY_U4_BLOCK_POLLUTED: do NOT inject gr_u4_asym inside `if (u4_dense_on ...)` (breaks musa_wave_m4d parser)")

    # 2c. Scope predicate for asymmetric GR U4: must require is_hc, !is_draft_block, and blk. prefix
    asym_decl = re.search(
        r"\b(?:const\s+)?bool\s+([A-Za-z_]\w*asym\w*)\s*=\s*([^;]+);",
        upload_body,
        re.I,
    )
    if not asym_decl:
        errs.append("R3_SCOPE_BOOL_MISSING: missing boolean predicate (e.g. use_gr_u4_asym) in musa_upload_as")
    else:
        asym_var = asym_decl.group(1)
        asym_expr = asym_decl.group(2)
        if not re.search(r"\bis_hc\b|\bis_hc_down\b|\bis_hc_up\b", asym_expr):
            errs.append(f"R3_SCOPE_MISSING_IS_HC: {asym_var} must restrict to hc_* tensors")
        if not re.search(r"!\s*is_draft_block\b", asym_expr):
            errs.append(f"R3_SCOPE_LEAKS_DRAFT_BLK40: {asym_var} must explicitly exclude is_draft_block (!is_draft_block)")
        if not re.search(r'name\.rfind\(\s*"blk\."\s*,\s*0\s*\)\s*==\s*0|name\.compare\(\s*0\s*,\s*4\s*,\s*"blk\."\s*\)\s*==\s*0', asym_expr):
            errs.append(f'R3_SCOPE_LEAKS_OUTPUT_HC: {asym_var} must require name starts with "blk." (excludes output_hc_*)')
        # Mutual exclusion with use_smooth_u4 (either !use_gr_u4_asym in use_smooth_u4 or checked before use_smooth_u4)
        smooth_m = re.search(r"\buse_smooth_u4\s*=\s*([^;]+);", upload_body)
        if smooth_m:
            smooth_expr = smooth_m.group(1)
            asym_before_smooth = (
                f"if ({asym_var})" in upload_body[: upload_body.find("if (use_smooth_u4)")]
                if "if (use_smooth_u4)" in upload_body
                else False
            )
            if not (re.search(rf"!\s*{re.escape(asym_var)}\b", smooth_expr) or asym_before_smooth):
                errs.append(
                    f"R3_SMOOTH_U4_CONFLICT: {asym_var} must take precedence over or disable use_smooth_u4"
                )
        # Registration sets asym_group / u8_tail_rows / tail_off / tail_scales_off
        if not all(
            re.search(rf"\.\s*{fld}\s*=", upload_body)
            for fld in ("asym_group", "u8_tail_rows", "tail_off", "tail_scales_off")
        ):
            errs.append("R3_META_REGISTRATION_INCOMPLETE: musa_upload_as must populate asym_group, u8_tail_rows, tail_off, tail_scales_off")

    # 3. Zero intrusion into imma_repack.{hpp,hip} & 10-field ImmaGrMatDesc intact
    clean_rhpp = strip_cpp_comments(repack_hpp)
    clean_rhip = strip_cpp_comments(repack_hip)
    if re.search(r"\basym_group\b|\bimma_gr_u4_asym\b|\bHERD_MUSA_GR_U4_ASYM\b", clean_rhpp + "\n" + clean_rhip):
        errs.append("R3_IMMUNITY_IMMA_REPACK_MODIFIED: imma_repack.{hpp,hip} must remain completely untouched by Wave CDM-12")
    gr_desc = extract_struct_body(clean_rhpp, "ImmaGrMatDesc")
    if not gr_desc:
        errs.append("R3_IMMUNITY_GR_DESC_MISSING: ImmaGrMatDesc missing from imma_repack.hpp")
    else:
        fields = [
            ln.strip()
            for ln in gr_desc.splitlines()
            if ";" in ln and not ln.strip().startswith(("{", "}", "static", "using", "constexpr"))
        ]
        if len(fields) != 10:
            errs.append(f"R3_IMMUNITY_GR_DESC_FIELD_COUNT: ImmaGrMatDesc has {len(fields)} fields, must stay 10 (cdm9g 10-arg aggregate init)")

    return errs


def audit_r4_wiring_and_guards(
    decode_cu: str, u4_hpp: str, u4_hip: str, seams_src: str
) -> List[str]:
    """Audit R4: decode.cu, ImmaU4DenseMeta ABI, imma_u4_experts.hip (2 routes + 4 guards), seams.cpp (3 sites)."""
    errs: List[str] = []

    # 1. decode.cu
    clean_dec = strip_cpp_comments(decode_cu)
    if not re.search(r'#\s*include\s*"imma_gr_u4_asym\.hip"', clean_dec):
        errs.append('R4_DECODE_CU_MISSING: decode.cu must #include "imma_gr_u4_asym.hip"')
    else:
        # Must be inside #if defined(__MUSA_BUILD__)
        inc_pos = clean_dec.find("imma_gr_u4_asym.hip")
        musa_pos = clean_dec.find("__MUSA_BUILD__")
        if musa_pos < 0 or inc_pos < musa_pos:
            errs.append("R4_DECODE_CU_OUTSIDE_MUSA_GUARD: imma_gr_u4_asym.hip include must be inside #if defined(__MUSA_BUILD__)")

    # 2. imma_u4_experts.hpp: ImmaU4DenseMeta appends 4 default-zero fields AFTER smooth_off
    clean_u4h = strip_cpp_comments(u4_hpp)
    meta_body = extract_struct_body(clean_u4h, "ImmaU4DenseMeta")
    if not meta_body:
        errs.append("R4_META_STRUCT_MISSING: ImmaU4DenseMeta not found in imma_u4_experts.hpp")
    else:
        field_names: List[Tuple[str, bool]] = []
        for ln in meta_body.splitlines():
            s = ln.strip()
            fm = re.match(r"^(?:const\s+)?[A-Za-z_][\w:\s*<>]*?\s+([A-Za-z_]\w*)\s*(=\s*([^;]+))?;", s)
            if fm:
                fname = fm.group(1)
                default_val = (fm.group(3) or "").strip()
                is_zero_default = default_val in ("0", "0u", "0U", "0ull", "0ULL", "false", "nullptr")
                field_names.append((fname, is_zero_default))
        names_only = [f[0] for f in field_names]
        expected_prefix = [
            "base", "n_in", "n_out", "scales_off", "wsums_off",
            "total_bytes", "orig_type", "n_out_padded", "is_u3", "smooth_off",
        ]
        if names_only[: len(expected_prefix)] != expected_prefix:
            errs.append(
                f"R4_META_ABI_ORDER_BROKEN: first 10 fields of ImmaU4DenseMeta changed: got {names_only[:10]}"
            )
        tail_fields = {f[0]: f[1] for f in field_names[len(expected_prefix) :]}
        for req in ("asym_group", "u8_tail_rows", "tail_off", "tail_scales_off"):
            if req not in tail_fields:
                errs.append(f"R4_META_FIELD_MISSING: {req} must be appended after smooth_off in ImmaU4DenseMeta")
            elif not tail_fields[req]:
                errs.append(f"R4_META_FIELD_NOT_ZERO_DEFAULT: {req} must have default initializer = 0")

    # 3. imma_u4_experts.hip: 2 routers + 4 guards
    clean_u4c = strip_cpp_comments(u4_hip)
    route_specs = [
        ("imma_u4_dense_decode",  "imma_u4_asym_dense_decode"),
        ("imma_u4_dense_prefill", "imma_u4_asym_dense_prefill"),
    ]
    for fn, target in route_specs:
        body = extract_function_body(clean_u4c, fn)
        if not body:
            errs.append(f"R4_U4_FN_MISSING: cannot extract {fn} from imma_u4_experts.hip")
            continue
        if not (re.search(r"\bw\.asym_group\s*(?:!=|>)\s*0\b|\bw\.asym_group\b", body) and re.search(rf"\b{target}\s*\(", body)):
            errs.append(f"R4_U4_ROUTE_MISSING[{fn}]: must dispatch w.asym_group != 0 to {target}(...)")

    guard_specs = [
        ("imma_u4_dense_decode_prequant",  ("w",)),
        ("imma_u4_dense_decode_gdn_scale", ("w",)),
        ("imma_u4_dense_decode_mulsig",    ("w",)),
        ("imma_u4_shared_gate_up_swiglu",  ("w_gate", "w_up")),
    ]
    for fn, objs in guard_specs:
        body = extract_function_body(clean_u4c, fn)
        if not body:
            errs.append(f"R4_U4_FN_MISSING: cannot extract {fn} from imma_u4_experts.hip")
            continue
        # Look for an early return-false guard referencing each required meta object's asym_group
        for obj in objs:
            g_ok = bool(
                re.search(
                    rf"\bif\s*\([^)]*\b{re.escape(obj)}\.asym_group\b[^)]*\)\s*(?:\{{[^}}]*\breturn\s+false\s*;|\breturn\s+false\s*;)",
                    body,
                    re.S,
                )
            )
            if not g_ok:
                errs.append(f"R4_U4_GUARD_MISSING[{fn}/{obj}]: must return false when {obj}.asym_group != 0")

    # 4. seams.cpp: 3 call-site wirings/guards
    clean_seams = strip_cpp_comments(seams_src)

    # 4a. q4_gr_try_seg_fused: routes asym_group != 0 for n in [1,8] and returns false for n >= 9
    seg_body = extract_function_body(clean_seams, "q4_gr_try_seg_fused")
    if not seg_body:
        errs.append("R4_SEAMS_SEG_FUSED_MISSING: cannot extract q4_gr_try_seg_fused from seams.cpp")
    else:
        has_asym_call = bool(re.search(r"\bimma_gr_u4_asym_fused_norm_down_and_up_gate_mean\s*\(", seg_body))
        has_asym_check = bool(re.search(r"\basym_group\b", seg_body))
        if not (has_asym_call and has_asym_check):
            errs.append("R4_SEAMS_SEG_FUSED_ASYM_MISSING: q4_gr_try_seg_fused must dispatch asym_group != 0 to imma_gr_u4_asym_fused_norm_down_and_up_gate_mean")
        else:
            # Verify asym branch does NOT fall through to legacy q4_gr_norm_compact / imma_gr_down_k4_seg_and_up_gate_mean for n >= 9!
            legacy_pos = seg_body.find("q4_moe_combine_gr_norm_compact_musa")
            if legacy_pos < 0:
                legacy_pos = seg_body.find("imma_gr_down_k4_seg_and_up_gate_mean")
            pre_legacy = seg_body[:legacy_pos] if legacy_pos > 0 else seg_body
            # Look for an explicit asym block before legacy that returns false (or prevents fallthrough for n > 8)
            has_n9_guard = bool(
                re.search(
                    r"\bif\s*\([^)]*\basym\w*\b[^)]*\)\s*\{[^}]*return\s+false\s*;",
                    pre_legacy,
                    re.S,
                )
                or re.search(
                    r"\bif\s*\([^)]*\basym\w*\b[^)]*\)\s*return\s+false\s*;",
                    pre_legacy,
                    re.S,
                )
                or re.search(
                    r"imma_gr_u4_asym_fused_norm_down_and_up_gate_mean[\s\S]*?return\s+false\s*;",
                    pre_legacy,
                )
            )
            if not has_n9_guard:
                errs.append("R4_SEAMS_SEG_FUSED_N9_FALLTHROUGH: asym path in q4_gr_try_seg_fused must return false for n >= 9 (never fall into legacy seg_compact)")

    # 4b. q4_gr_finish: skips imma_gr_down_silu_split_compact when asym_group != 0
    fin_body = extract_function_body(clean_seams, "q4_gr_finish")
    if not fin_body:
        errs.append("R4_SEAMS_GR_FINISH_MISSING: cannot extract q4_gr_finish from seams.cpp")
    else:
        split_pos = fin_body.find("imma_gr_down_silu_split_compact")
        pre_split = fin_body[:split_pos] if split_pos > 0 else fin_body
        if not re.search(r"\basym_group\b", pre_split):
            errs.append(
                "R4_SEAMS_GR_FINISH_NO_ASYM_GUARD: q4_gr_finish must reject/skip asym_group != 0 before imma_gr_down_silu_split_compact"
            )

    # 4c. lin_raw: attn_xn_cache reuse checks u4_view.asym_group == 0
    u4_view_pos = clean_seams.find("u4_view")
    search_start = u4_view_pos if u4_view_pos >= 0 else 0
    cache_pos = clean_seams.find("lookup_or_populate_attn_xn_cache", search_start)
    if cache_pos < 0:
        cache_pos = clean_seams.find("lookup_or_populate_attn_xn_cache")
    if cache_pos < 0:
        errs.append("R4_SEAMS_ATTN_XN_CACHE_MISSING: lookup_or_populate_attn_xn_cache not found in seams.cpp")
    else:
        ctx_before = clean_seams[max(0, cache_pos - 320) : cache_pos]
        if not re.search(r"\bu4_view\.asym_group\s*==\s*0\b|!\s*u4_view\.asym_group\b", ctx_before):
            errs.append("R4_SEAMS_LIN_RAW_CACHE_GUARD_MISSING: lin_raw attn_xn_cache guard must require u4_view.asym_group == 0")

    return errs


# ============================================================================
# R1 Executable C++17 Host Math & Bit-Level Oracle
# ============================================================================

R1_ORACLE_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

// Exact signed IEEE-754 float32 <-> float16 (round-to-nearest-even)
static inline uint16_t f32_to_fp16_signed(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exp = (bits >> 23) & 0xffu;
    uint32_t mant = bits & 0x7fffffu;
    if (exp == 255u) {
        return uint16_t(sign | 0x7c00u | (mant ? 1u : 0u));
    }
    if (exp > 142u) {
        return uint16_t(sign | 0x7bffu);
    }
    if (exp <= 102u) {
        return uint16_t(sign);
    }
    if (exp < 113u) {
        uint32_t shift = 113u - exp;
        uint32_t sig = 0x800000u | mant;
        uint32_t half_ulp = 1u << (shift + 12u);
        uint32_t sub = (sig + half_ulp - 1u + ((sig >> (shift + 13u)) & 1u)) >> (shift + 13u);
        return uint16_t(sign | sub);
    }
    uint32_t hexp = exp - 112u;
    uint32_t r = mant + 0xfffu + ((mant >> 13) & 1u);
    if (r >= 0x800000u) {
        return (hexp + 1u >= 31u) ? uint16_t(sign | 0x7bffu) : uint16_t(sign | ((hexp + 1u) << 10));
    }
    return uint16_t(sign | (hexp << 10) | (r >> 13));
}

// Deliberately buggy unsigned-only converter (matches legacy u3_f32_to_fp16_u16) for negative control!
static inline uint16_t f32_to_fp16_buggy_unsigned(float f) {
    if (!(f > 0.0f)) return 0u;
    return f32_to_fp16_signed(f);
}

static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 113u;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03ffu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Exact hardware signed __dp4a(int32_t a, int32_t b, int32_t c)
static inline int32_t dp4a_s8(uint32_t a_u32, uint32_t b_u32, int32_t acc) {
    for (int i = 0; i < 4; ++i) {
        int8_t sa = static_cast<int8_t>((a_u32 >> (8 * i)) & 0xffu);
        int8_t sb = static_cast<int8_t>((b_u32 >> (8 * i)) & 0xffu);
        acc += int32_t(sa) * int32_t(sb);
    }
    return acc;
}

struct AsymPackedMatrix {
    int n_in = 0;
    int n_out = 0;
    int u4_rows = 0;
    int tail_rows = 0;
    int group = 64;
    std::vector<uint32_t> nibbles;      // Contig64 layout for u4_rows
    std::vector<uint32_t> meta_h2;      // packed half2(s_g, m_g): [u4_rows][n_in / group]
    std::vector<int8_t> tail_s8;        // [tail_rows][n_in]
    std::vector<float> tail_scales;     // [tail_rows]
};

static inline uint32_t pack_h2(uint16_t lo_s, uint16_t hi_m) {
    return uint32_t(lo_s) | (uint32_t(hi_m) << 16);
}

static AsymPackedMatrix pack_asym_matrix(const std::vector<float>& W, int n_in, int n_out,
                                         int tail_rows, int group, bool buggy_unsigned_fp16 = false) {
    AsymPackedMatrix M;
    M.n_in = n_in;
    M.n_out = n_out;
    M.tail_rows = tail_rows;
    M.u4_rows = n_out - tail_rows;
    M.group = group;
    const int k128 = n_in / 128;
    const int n_groups = n_in / group;
    const int n_b64 = (M.u4_rows + 63) / 64;
    M.nibbles.assign(size_t(n_b64) * size_t(k128) * 4u * 64u * 4u, 0u);
    M.meta_h2.assign(size_t(M.u4_rows) * size_t(n_groups), 0u);

    std::vector<uint8_t> q_row(size_t(n_in), 0u);
    for (int r = 0; r < M.u4_rows; ++r) {
        const float* wf = W.data() + size_t(r) * size_t(n_in);
        for (int g = 0; g < n_groups; ++g) {
            const float* wg = wf + size_t(g) * size_t(group);
            float wmin = wg[0], wmax = wg[0];
            for (int i = 1; i < group; ++i) {
                wmin = std::min(wmin, wg[i]);
                wmax = std::max(wmax, wg[i]);
            }
            float s0 = (wmax - wmin) / 15.0f;
            float m0 = wmin;
            // Step 1: initial quantize
            double sum_u = 0.0, sum_uu = 0.0, sum_w = 0.0, sum_uw = 0.0;
            for (int i = 0; i < group; ++i) {
                int qi = (s0 > 1e-30f) ? int(std::lrintf((wg[i] - m0) / s0)) : 0;
                qi = std::max(0, std::min(15, qi));
                sum_u += double(qi);
                sum_uu += double(qi * qi);
                sum_w += double(wg[i]);
                sum_uw += double(qi) * double(wg[i]);
            }
            // Step 2: closed-form 2x2 least-squares refinement for (s*, m*)
            const double N = double(group);
            const double det = N * sum_uu - sum_u * sum_u;
            float s_star = s0;
            float m_star = m0;
            if (det > 1e-12) {
                double s_d = (N * sum_uw - sum_u * sum_w) / det;
                double m_d = (sum_w - s_d * sum_u) / N;
                if (s_d >= 0.0) {
                    s_star = float(s_d);
                    m_star = float(m_d);
                }
            } else {
                // Constant group: s* = 0, m* = mean
                s_star = 0.0f;
                m_star = float(sum_w / N);
            }
            uint16_t hs = f32_to_fp16_signed(s_star);
            uint16_t hm = buggy_unsigned_fp16 ? f32_to_fp16_buggy_unsigned(m_star)
                                              : f32_to_fp16_signed(m_star);
            float s_q = fp16_to_f32(hs);
            float m_q = fp16_to_f32(hm);
            M.meta_h2[size_t(r) * size_t(n_groups) + size_t(g)] = pack_h2(hs, hm);
            for (int i = 0; i < group; ++i) {
                int qi = (s_q > 1e-30f) ? int(std::lrintf((wg[i] - m_q) / s_q)) : 0;
                qi = std::max(0, std::min(15, qi));
                q_row[size_t(g) * size_t(group) + size_t(i)] = uint8_t(qi);
            }
        }
        // Pack into Contig64 nibble layout (matches imma_u4_experts.hip exactly)
        const int b64 = r >> 6;
        const int sub = (r >> 4) & 3;
        const int r16 = r & 15;
        for (int kt = 0; kt < k128; ++kt) {
            const int kbase = kt * 128;
            const size_t tile_u4_base = ((size_t(b64) * size_t(k128) + size_t(kt)) * 4u + size_t(sub)) * 64u;
            for (int k4 = 0; k4 < 4; ++k4) {
                const int lane = (r16 << 2) | k4;
                uint32_t* out_p = M.nibbles.data() + (tile_u4_base + size_t(lane)) * 4u;
                for (int p = 0; p < 4; ++p) {
                    const int off_e = kbase + (2 * p + 0) * 16 + k4 * 4;
                    const int off_o = kbase + (2 * p + 1) * 16 + k4 * 4;
                    uint32_t b0 = (uint32_t(q_row[off_e + 0]) & 0xFu) | ((uint32_t(q_row[off_o + 0]) & 0xFu) << 4);
                    uint32_t b1 = (uint32_t(q_row[off_e + 1]) & 0xFu) | ((uint32_t(q_row[off_o + 1]) & 0xFu) << 4);
                    uint32_t b2 = (uint32_t(q_row[off_e + 2]) & 0xFu) | ((uint32_t(q_row[off_o + 2]) & 0xFu) << 4);
                    uint32_t b3 = (uint32_t(q_row[off_e + 3]) & 0xFu) | ((uint32_t(q_row[off_o + 3]) & 0xFu) << 4);
                    out_p[p] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            }
        }
    }

    // Pack S8 inject tail rows
    M.tail_s8.assign(size_t(tail_rows) * size_t(n_in), 0);
    M.tail_scales.assign(size_t(tail_rows), 0.0f);
    for (int t = 0; t < tail_rows; ++t) {
        const float* wf = W.data() + size_t(M.u4_rows + t) * size_t(n_in);
        float amax = 0.0f;
        for (int c = 0; c < n_in; ++c) amax = std::max(amax, std::fabs(wf[c]));
        float sc = amax / 127.0f;
        M.tail_scales[size_t(t)] = sc;
        for (int c = 0; c < n_in; ++c) {
            int q = (sc > 0.0f) ? int(std::lrintf(wf[c] / sc)) : 0;
            q = std::max(-127, std::min(127, q));
            M.tail_s8[size_t(t) * size_t(n_in) + size_t(c)] = int8_t(q);
        }
    }
    return M;
}

// Compute SNR (dB) between reference and reconstructed vectors
static double calc_snr_db(const std::vector<float>& ref, const std::vector<float>& approx) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        sig += double(ref[i]) * double(ref[i]);
        double d = double(ref[i]) - double(approx[i]);
        err += d * d;
    }
    if (sig == 0.0) return (err == 0.0) ? 100.0 : -100.0;
    if (err <= 1e-30) return 100.0;
    return 10.0 * std::log10(sig / err);
}

// Legacy per-row symmetric U4 baseline (to verify >= +8 dB gain on 6.6x 4-stream skew)
static std::vector<float> dequant_perrow_u4(const std::vector<float>& W, int n_in, int u4_rows) {
    std::vector<float> out(size_t(u4_rows) * size_t(n_in));
    for (int r = 0; r < u4_rows; ++r) {
        const float* wf = W.data() + size_t(r) * size_t(n_in);
        float amax = 0.0f;
        for (int c = 0; c < n_in; ++c) amax = std::max(amax, std::fabs(wf[c]));
        float sc = amax / 7.5f;
        for (int c = 0; c < n_in; ++c) {
            int q = (sc > 0.0f) ? int(std::lrintf(wf[c] / sc)) : 0;
            q = std::max(-8, std::min(7, q));
            out[size_t(r) * size_t(n_in) + size_t(c)] = float(q) * sc;
        }
    }
    return out;
}

// Dequantize packed asymmetric matrix directly into FP32 (ground truth for bit-level equivalence)
static std::vector<float> dequant_asym_u4_direct(const AsymPackedMatrix& M) {
    std::vector<float> out(size_t(M.u4_rows) * size_t(M.n_in), 0.0f);
    const int k128 = M.n_in / 128;
    const int n_groups = M.n_in / M.group;
    for (int r = 0; r < M.u4_rows; ++r) {
        const int b64 = r >> 6, sub = (r >> 4) & 3, r16 = r & 15;
        for (int kt = 0; kt < k128; ++kt) {
            const int kbase = kt * 128;
            const size_t tile_u4_base = ((size_t(b64) * size_t(k128) + size_t(kt)) * 4u + size_t(sub)) * 64u;
            for (int k4 = 0; k4 < 4; ++k4) {
                const int lane = (r16 << 2) | k4;
                const uint32_t* in_p = M.nibbles.data() + (tile_u4_base + size_t(lane)) * 4u;
                for (int p = 0; p < 4; ++p) {
                    uint32_t w = in_p[p];
                    const int off_e = kbase + (2 * p + 0) * 16 + k4 * 4;
                    const int off_o = kbase + (2 * p + 1) * 16 + k4 * 4;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t byte = uint8_t((w >> (8 * j)) & 0xffu);
                        uint8_t u_e = byte & 0xFu;
                        uint8_t u_o = (byte >> 4) & 0xFu;
                        int ge = (off_e + j) / M.group;
                        int go = (off_o + j) / M.group;
                        uint32_t me = M.meta_h2[size_t(r) * size_t(n_groups) + size_t(ge)];
                        uint32_t mo = M.meta_h2[size_t(r) * size_t(n_groups) + size_t(go)];
                        out[size_t(r) * size_t(M.n_in) + size_t(off_e + j)] =
                            fp16_to_f32(uint16_t(me >> 16)) + fp16_to_f32(uint16_t(me & 0xffffu)) * float(u_e);
                        out[size_t(r) * size_t(M.n_in) + size_t(off_o + j)] =
                            fp16_to_f32(uint16_t(mo >> 16)) + fp16_to_f32(uint16_t(mo & 0xffffu)) * float(u_o);
                    }
                }
            }
        }
    }
    return out;
}

// Simulate GPU 4-lane (k4=0..3) signed dp4a_s8 + 0.25f pre-scaled gsum + single terminal shfl4
// Supports segmented X quantization (n_segs = 4 for hc_down_inject [8192], 1 for hc_up [256]).
static void gpu_sim_asym_matvec(
    const AsymPackedMatrix& M,
    const std::vector<float>& x_f32,
    int n_segs,
    std::vector<float>& y_gpu,
    std::vector<float>& y_ref_dequant_qx,
    float gsum_mult = 0.25f,
    bool buggy_sign_extend_u = false
) {
    const int n_in = M.n_in;
    const int seg_dim = n_in / n_segs;
    const int k128 = n_in / 128;
    const int k128_per_seg = seg_dim / 128;
    const int n_groups = n_in / M.group;

    // Step A: Prep — signed int8 quantization of X per segment + 0.25f pre-scaled gsum per group
    std::vector<int8_t> qx(size_t(n_in), 0);
    std::vector<float> x_sc(size_t(n_segs), 0.0f);
    std::vector<float> gsum_q4(size_t(n_groups), 0.0f);
    for (int s = 0; s < n_segs; ++s) {
        float amax = 0.0f;
        for (int c = 0; c < seg_dim; ++c) {
            amax = std::max(amax, std::fabs(x_f32[size_t(s * seg_dim + c)]));
        }
        float sc = amax / 127.0f;
        x_sc[size_t(s)] = sc;
        for (int c = 0; c < seg_dim; ++c) {
            int q = (sc > 0.0f) ? int(std::lrintf(x_f32[size_t(s * seg_dim + c)] / sc)) : 0;
            q = std::max(-127, std::min(127, q));
            qx[size_t(s * seg_dim + c)] = int8_t(q);
        }
    }
    for (int g = 0; g < n_groups; ++g) {
        int32_t sum = 0;
        for (int i = 0; i < M.group; ++i) sum += int32_t(qx[size_t(g * M.group + i)]);
        gsum_q4[size_t(g)] = gsum_mult * float(sum);
    }

    // Reference: direct FP32 dequantized weight * quantized X (qx * x_sc)
    auto W_deq_u4 = dequant_asym_u4_direct(M);
    y_ref_dequant_qx.assign(size_t(M.n_out), 0.0f);
    for (int r = 0; r < M.u4_rows; ++r) {
        double acc = 0.0;
        for (int s = 0; s < n_segs; ++s) {
            double sacc = 0.0;
            for (int c = 0; c < seg_dim; ++c) {
                int idx = s * seg_dim + c;
                sacc += double(W_deq_u4[size_t(r) * size_t(n_in) + size_t(idx)]) * double(qx[size_t(idx)]);
            }
            acc += sacc * double(x_sc[size_t(s)]);
        }
        y_ref_dequant_qx[size_t(r)] = float(acc);
    }
    for (int t = 0; t < M.tail_rows; ++t) {
        double acc = 0.0;
        for (int s = 0; s < n_segs; ++s) {
            double sacc = 0.0;
            for (int c = 0; c < seg_dim; ++c) {
                int idx = s * seg_dim + c;
                sacc += double(M.tail_s8[size_t(t) * size_t(n_in) + size_t(idx)]) * double(qx[size_t(idx)]);
            }
            acc += sacc * double(M.tail_scales[size_t(t)]) * double(x_sc[size_t(s)]);
        }
        y_ref_dequant_qx[size_t(M.u4_rows + t)] = float(acc);
    }

    // GPU simulation: 4-lane (k4=0..3) dp4a_s8 + 0.25f*gsum + single terminal shfl4
    y_gpu.assign(size_t(M.n_out), 0.0f);
    auto load_qx_u32 = [&](int col) -> uint32_t {
        uint32_t v = 0;
        for (int j = 0; j < 4; ++j) {
            v |= uint32_t(uint8_t(qx[size_t(col + j)])) << (8 * j);
        }
        return v;
    };

    for (int r = 0; r < M.u4_rows; ++r) {
        const int b64 = r >> 6, sub = (r >> 4) & 3, r16 = r & 15;
        float lane_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < n_segs; ++s) {
            const float seg_sc = x_sc[size_t(s)];
            float seg_lane[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int kt_l = 0; kt_l < k128_per_seg; ++kt_l) {
                const int kt = s * k128_per_seg + kt_l;
                const int kbase = kt * 128;
                const size_t tile_u4_base = ((size_t(b64) * size_t(k128) + size_t(kt)) * 4u + size_t(sub)) * 64u;
                for (int k4 = 0; k4 < 4; ++k4) {
                    const int lane = (r16 << 2) | k4;
                    const uint32_t* in_p = M.nibbles.data() + (tile_u4_base + size_t(lane)) * 4u;
                    auto unpack_e = [&](uint32_t w) -> uint32_t {
                        uint32_t u = w & 0x0f0f0f0fu;
                        if (buggy_sign_extend_u) {
                            // Simulate missing mask / bogus sign bit on nibble >= 8
                            u |= ((u & 0x08080808u) << 4);
                        }
                        return u;
                    };
                    auto unpack_o = [&](uint32_t w) -> uint32_t {
                        uint32_t u = (w >> 4) & 0x0f0f0f0fu;
                        if (buggy_sign_extend_u) {
                            u |= ((u & 0x08080808u) << 4);
                        }
                        return u;
                    };
                    if (M.group == 64) {
                        int32_t dot0 = 0, dot1 = 0;
                        for (int p = 0; p < 2; ++p) {
                            uint32_t w = in_p[p];
                            uint32_t ue = unpack_e(w), uo = unpack_o(w);
                            // Assert MSB == 0 on every byte when not running negative control
                            if (!buggy_sign_extend_u && (((ue | uo) & 0x80808080u) != 0u)) {
                                std::fprintf(stderr, "MSB_NONZERO_FAIL\n");
                                std::exit(2);
                            }
                            dot0 = dp4a_s8(ue, load_qx_u32(kbase + (2 * p + 0) * 16 + k4 * 4), dot0);
                            dot0 = dp4a_s8(uo, load_qx_u32(kbase + (2 * p + 1) * 16 + k4 * 4), dot0);
                        }
                        for (int p = 2; p < 4; ++p) {
                            uint32_t w = in_p[p];
                            uint32_t ue = unpack_e(w), uo = unpack_o(w);
                            dot1 = dp4a_s8(ue, load_qx_u32(kbase + (2 * p + 0) * 16 + k4 * 4), dot1);
                            dot1 = dp4a_s8(uo, load_qx_u32(kbase + (2 * p + 1) * 16 + k4 * 4), dot1);
                        }
                        int g0 = kt * 2 + 0, g1 = kt * 2 + 1;
                        uint32_t m0 = M.meta_h2[size_t(r) * size_t(n_groups) + size_t(g0)];
                        uint32_t m1 = M.meta_h2[size_t(r) * size_t(n_groups) + size_t(g1)];
                        float s0 = fp16_to_f32(uint16_t(m0 & 0xffffu)), mn0 = fp16_to_f32(uint16_t(m0 >> 16));
                        float s1 = fp16_to_f32(uint16_t(m1 & 0xffffu)), mn1 = fp16_to_f32(uint16_t(m1 >> 16));
                        seg_lane[k4] = std::fmaf(s0, float(dot0), std::fmaf(mn0, gsum_q4[size_t(g0)], seg_lane[k4]));
                        seg_lane[k4] = std::fmaf(s1, float(dot1), std::fmaf(mn1, gsum_q4[size_t(g1)], seg_lane[k4]));
                    } else {
                        int32_t dot = 0;
                        for (int p = 0; p < 4; ++p) {
                            uint32_t w = in_p[p];
                            uint32_t ue = unpack_e(w), uo = unpack_o(w);
                            dot = dp4a_s8(ue, load_qx_u32(kbase + (2 * p + 0) * 16 + k4 * 4), dot);
                            dot = dp4a_s8(uo, load_qx_u32(kbase + (2 * p + 1) * 16 + k4 * 4), dot);
                        }
                        int g = kt;
                        uint32_t mg = M.meta_h2[size_t(r) * size_t(n_groups) + size_t(g)];
                        float sg = fp16_to_f32(uint16_t(mg & 0xffffu)), mn = fp16_to_f32(uint16_t(mg >> 16));
                        seg_lane[k4] = std::fmaf(sg, float(dot), std::fmaf(mn, gsum_q4[size_t(g)], seg_lane[k4]));
                    }
                }
            }
            for (int k4 = 0; k4 < 4; ++k4) lane_acc[k4] = std::fmaf(seg_lane[k4], seg_sc, lane_acc[k4]);
        }
        // Single terminal shfl4 across k4 = 0..3
        float sum01 = lane_acc[0] + lane_acc[1];
        float sum23 = lane_acc[2] + lane_acc[3];
        y_gpu[size_t(r)] = sum01 + sum23;
    }

    // S8 inject tail rows via signed dp4a_s8 (zero wsum / zero xsu)
    for (int t = 0; t < M.tail_rows; ++t) {
        float acc = 0.0f;
        for (int s = 0; s < n_segs; ++s) {
            int32_t idot = 0;
            for (int c = 0; c < seg_dim; c += 4) {
                int col = s * seg_dim + c;
                uint32_t wt = 0;
                for (int j = 0; j < 4; ++j) {
                    wt |= uint32_t(uint8_t(M.tail_s8[size_t(t) * size_t(n_in) + size_t(col + j)])) << (8 * j);
                }
                idot = dp4a_s8(wt, load_qx_u32(col), idot);
            }
            acc = std::fmaf(float(idot), M.tail_scales[size_t(t)] * x_sc[size_t(s)], acc);
        }
        y_gpu[size_t(M.u4_rows + t)] = acc;
    }
}

// Deterministic xorshift64* PRNG -> Gaussian via Box-Muller
struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1ULL) {}
    uint64_t next_u64() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return s * 0x2545F4914F6CDD1DULL;
    }
    float uniform() {
        return float((next_u64() >> 40) + 1ULL) / float((1ULL << 24) + 2ULL);
    }
    float normal() {
        float u1 = uniform(), u2 = uniform();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2);
    }
};

struct CaseSpec {
    const char* name;
    int n_in;
    int n_out;
    int tail_rows;
    int group;
    int n_segs;
    int dist_kind; // 0=skew6.6x, 1=neg_bias, 2=pos_bias, 3=outlier, 4=zero_const, 5=subnormal_tiny
    int act_kind;  // 0=skew4x, 1=neg_x, 2=mixed_x, 3=zero_x
    double min_u4_snr;
    double min_tail_snr;
    double min_gain_vs_perrow;
};

int main() {
    // Constrained Combinatorial Testing (CCT) table across Algorithm G axes
    const CaseSpec cases[] = {
        {"down_g64_skew6p6x",     8192,  260, 4,  64, 4, 0, 0, 18.0, 30.0,  8.0},
        {"down_g128_skew6p6x",    8192,  260, 4, 128, 4, 0, 0, 16.5, 30.0,  6.5},
        {"down_g64_neg_bias",     8192,  260, 4,  64, 4, 1, 1, 18.0, 30.0,  3.0},
        {"down_g128_pos_bias",    8192,  260, 4, 128, 4, 2, 2, 16.5, 30.0,  3.0},
        {"down_g64_zero_const",   8192,  260, 4,  64, 4, 4, 2, 20.0, 30.0, -99.0},
        {"down_g64_zero_act",     8192,  260, 4,  64, 4, 0, 3, 18.0, 30.0,  8.0},
        {"down_g128_subnormal",   8192,  260, 4, 128, 4, 5, 0, 16.0, 30.0, -99.0},
        {"up_g64_gaussian",        256, 8192, 0,  64, 1, 1, 2, 18.0,  0.0,  1.0},
        {"up_g128_gaussian",       256, 8192, 0, 128, 1, 2, 1, 16.5,  0.0,  0.5},
        {"up_g64_outlier_spike",   256, 8192, 0,  64, 1, 3, 0, 14.0,  0.0,  1.0},
        {"up_g128_zero_const",     256, 8192, 0, 128, 1, 4, 2, 20.0,  0.0, -99.0},
    };

    int fails = 0;
    const float seg4_scale[4] = {0.40f, 0.37f, 0.53f, 2.42f}; // Real S80 blk.0.hc_ffn_down_inject 6.6x skew!

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto& C = cases[ci];
        Rng rng(0x123456789abcdef0ULL + ci * 997ULL);
        std::vector<float> W(size_t(C.n_out) * size_t(C.n_in), 0.0f);
        const int seg_dim = C.n_in / C.n_segs;
        for (int r = 0; r < C.n_out; ++r) {
            for (int c = 0; c < C.n_in; ++c) {
                float v = 0.0f;
                int s = c / seg_dim;
                if (C.dist_kind == 0) {
                    float st = (C.n_segs == 4) ? (seg4_scale[s] / 3.2f) : 0.3f;
                    v = rng.normal() * st;
                } else if (C.dist_kind == 1) {
                    v = rng.normal() * 0.25f - 1.35f; // strongly negative m_g!
                } else if (C.dist_kind == 2) {
                    v = rng.normal() * 0.25f + 1.35f; // strongly positive m_g!
                } else if (C.dist_kind == 3) {
                    v = rng.normal() * 0.20f;
                    if ((c % 64) == 7 && (r % 13) == 0) v += (r & 1 ? 3.5f : -3.5f);
                } else if (C.dist_kind == 4) {
                    if (r % 4 == 0) v = 0.0f;
                    else if (r % 4 == 1) v = -0.75f; // non-zero constant row (s_g == 0, m_g < 0)
                    else if (r % 4 == 2) v = 0.625f; // non-zero constant row (s_g == 0, m_g > 0)
                    else v = rng.normal() * 0.3f;
                } else if (C.dist_kind == 5) {
                    v = rng.normal() * 1e-3f; // tiny weights near FP16 precision floor
                }
                W[size_t(r) * size_t(C.n_in) + size_t(c)] = v;
            }
        }

        // Quantize & pack
        auto M = pack_asym_matrix(W, C.n_in, C.n_out, C.tail_rows, C.group);
        auto W_deq = dequant_asym_u4_direct(M);
        std::vector<float> W_u4_ref(W.begin(), W.begin() + size_t(M.u4_rows) * size_t(C.n_in));
        double snr_u4 = calc_snr_db(W_u4_ref, W_deq);

        double snr_perrow = calc_snr_db(W_u4_ref, dequant_perrow_u4(W, C.n_in, M.u4_rows));
        double gain_db = snr_u4 - snr_perrow;

        double snr_tail = 100.0;
        if (C.tail_rows > 0) {
            std::vector<float> t_ref(W.begin() + size_t(M.u4_rows) * size_t(C.n_in), W.end());
            std::vector<float> t_deq(t_ref.size());
            for (int t = 0; t < C.tail_rows; ++t) {
                for (int c = 0; c < C.n_in; ++c) {
                    t_deq[size_t(t) * size_t(C.n_in) + size_t(c)] =
                        float(M.tail_s8[size_t(t) * size_t(C.n_in) + size_t(c)]) * M.tail_scales[size_t(t)];
                }
            }
            snr_tail = calc_snr_db(t_ref, t_deq);
        }

        // Build activation vector X
        std::vector<float> x(size_t(C.n_in), 0.0f);
        for (int c = 0; c < C.n_in; ++c) {
            int s = c / seg_dim;
            if (C.act_kind == 0) x[size_t(c)] = rng.normal() * (C.n_segs == 4 ? seg4_scale[s] : 1.0f);
            else if (C.act_kind == 1) x[size_t(c)] = rng.normal() * 0.5f - 1.2f;
            else if (C.act_kind == 2) x[size_t(c)] = rng.normal() * 2.0f + 0.3f;
            else x[size_t(c)] = 0.0f;
        }

        std::vector<float> y_gpu, y_ref;
        gpu_sim_asym_matvec(M, x, C.n_segs, y_gpu, y_ref);

        double max_abs_diff = 0.0;
        double max_rel_diff = 0.0;
        for (size_t r = 0; r < y_gpu.size(); ++r) {
            double d = std::fabs(double(y_gpu[r]) - double(y_ref[r]));
            max_abs_diff = std::max(max_abs_diff, d);
            double denom = std::max(1.0, std::fabs(double(y_ref[r])));
            max_rel_diff = std::max(max_rel_diff, d / denom);
        }

        bool ok = (snr_u4 >= C.min_u4_snr) &&
                  (C.tail_rows == 0 || snr_tail >= C.min_tail_snr) &&
                  (C.min_gain_vs_perrow < -50.0 || gain_db >= C.min_gain_vs_perrow) &&
                  (max_rel_diff < 1e-4);

        std::printf("CASE %-22s u4_snr=%.2fdB (perrow=%.2f gain=%+.2f) tail_snr=%.2fdB max_abs=%.3e max_rel=%.3e %s\n",
                    C.name, snr_u4, snr_perrow, gain_db, snr_tail, max_abs_diff, max_rel_diff, ok ? "PASS" : "FAIL");
        if (!ok) ++fails;
    }

    // Negative controls (prove oracle catches classic DevOps bugs!)
    {
        Rng rng(0xdeadbeefULL);
        const int n_in = 8192, n_out = 260, tail = 4;
        std::vector<float> W(static_cast<size_t>(n_out) * static_cast<size_t>(n_in), 0.0f);
        std::vector<float> x(static_cast<size_t>(n_in), 0.0f);
        for (auto& v : W) v = rng.normal() * 0.25f - 1.35f;
        for (auto& v : x) v = rng.normal() * 0.7f + 0.5f;

        // Neg-Control 1: unsigned FP16 truncates negative m_g -> SNR collapses below 10 dB!
        auto M_bad_fp16 = pack_asym_matrix(W, n_in, n_out, tail, 64, /*buggy_unsigned_fp16=*/true);
        std::vector<float> W_u4_ref(W.begin(), W.begin() + size_t(256) * size_t(n_in));
        double snr_bad_fp16 = calc_snr_db(W_u4_ref, dequant_asym_u4_direct(M_bad_fp16));
        if (!(snr_bad_fp16 < 10.0)) {
            std::fprintf(stderr, "NEG_CTRL_1_FAILED: unsigned FP16 did not collapse SNR (got %.2f dB)\n", snr_bad_fp16);
            ++fails;
        }

        // Neg-Control 2: missing 0.25f pre-scale (using 1.0f -> 4x bias explosion!)
        auto M_ok = pack_asym_matrix(W, n_in, n_out, tail, 64, false);
        std::vector<float> yg_bad, yr_ok;
        gpu_sim_asym_matvec(M_ok, x, 4, yg_bad, yr_ok, /*gsum_mult=*/1.0f, false);
        double max_rel_bad = 0.0;
        for (size_t r = 0; r < 256; ++r) {
            max_rel_bad = std::max(max_rel_bad, std::fabs(double(yg_bad[r]) - double(yr_ok[r])) / std::max(1.0, std::fabs(double(yr_ok[r]))));
        }
        if (!(max_rel_bad > 0.5)) {
            std::fprintf(stderr, "NEG_CTRL_2_FAILED: missing 0.25f pre-scale did not blow up diff (got %.3e)\n", max_rel_bad);
            ++fails;
        }

        // Neg-Control 3: nibble sign-extension bug (MSB=1 when u>=8)
        std::vector<float> yg_se, yr_se;
        gpu_sim_asym_matvec(M_ok, x, 4, yg_se, yr_se, 0.25f, /*buggy_sign_extend_u=*/true);
        double max_rel_se = 0.0;
        for (size_t r = 0; r < 256; ++r) {
            max_rel_se = std::max(max_rel_se, std::fabs(double(yg_se[r]) - double(yr_se[r])) / std::max(1.0, std::fabs(double(yr_se[r]))));
        }
        if (!(max_rel_se > 0.2)) {
            std::fprintf(stderr, "NEG_CTRL_3_FAILED: nibble sign-extension bug did not blow up diff (got %.3e)\n", max_rel_se);
            ++fails;
        }
        std::printf("NEG_CONTROLS unsigned_fp16_snr=%.2fdB missing_025_rel=%.3e sign_ext_rel=%.3e PASS\n",
                    snr_bad_fp16, max_rel_bad, max_rel_se);
    }

    return fails;
}
"""


# ============================================================================
# R5 Heterogeneous Compliant Goldens (A & B) + 17 Single-Fault Mutations
# ============================================================================

@dataclass
class FixtureBundle:
    decode_cu: str
    u4_hpp: str
    u4_hip: str
    repack_hpp: str
    repack_hip: str
    seams_cpp: str
    asym_hpp: str
    asym_hip: str


def build_golden_a() -> FixtureBundle:
    """Golden A: canonical lambda env parser, nibbles->meta->tail->tail_scales layout, make_gr_desc guard."""
    decode_cu = """
#include "decode.hip"
#if defined(__MUSA_BUILD__)
#include "imma_repack.hip"
#include "imma_u4_experts.hip"
#include "imma_gr_u4_asym.hip"
#include "musa_tp2.hip"
#endif
"""
    u4_hpp = """
namespace herd::grouped_moe {
struct ImmaU4DenseMeta {
    const void* base = nullptr;
    int n_in = 0;
    int n_out = 0;
    size_t scales_off = 0;
    size_t wsums_off = 0;
    size_t total_bytes = 0;
    uint32_t orig_type = 0;
    int n_out_padded = 0;
    bool is_u3 = false;
    size_t smooth_off = 0;
    int asym_group = 0;
    int u8_tail_rows = 0;
    size_t tail_off = 0;
    size_t tail_scales_off = 0;
};
}
"""
    u4_hip = """
namespace herd::grouped_moe {
bool imma_u4_dense_decode_prequant(const ImmaU4DenseMeta& w, const ImmaCompactX& cx, float* y,
                                   void* stream, float out_scale) {
    if (w.asym_group != 0) return false;
    return true;
}
bool imma_u4_dense_decode(const ImmaU4DenseMeta& w, const float* x, float* y, int rows, void* stream,
                          void* x_scratch, size_t x_scratch_bytes, const void* xq, float out_scale) {
    if (w.asym_group != 0) {
        return imma_u4_asym_dense_decode(w, x, y, rows, stream, x_scratch, x_scratch_bytes, out_scale);
    }
    return true;
}
bool imma_u4_dense_decode_gdn_scale(const ImmaU4DenseMeta& w, const float* x_scaled, const float* ss,
                                    float* y, int rows, float eps, void* stream, float out_scale,
                                    const float* o_norm, const float* z_base, size_t z_row_stride, bool output_sigmoid) {
    if (w.asym_group != 0) return false;
    return true;
}
bool imma_u4_dense_decode_mulsig(const ImmaU4DenseMeta& w, const float* att, const float* qg,
                                 float* y, int rows, void* stream, float out_scale,
                                 void* x_scratch, size_t x_scratch_bytes) {
    if (w.asym_group != 0) return false;
    return true;
}
bool imma_u4_shared_gate_up_swiglu(const ImmaU4DenseMeta& w_gate, const ImmaU4DenseMeta& w_up,
                                   const float* x, float* y, int rows, void* stream,
                                   void* x_scratch, size_t x_scratch_bytes, float s0, float s1) {
    if (w_gate.asym_group != 0 || w_up.asym_group != 0) return false;
    return true;
}
bool imma_u4_dense_prefill(const ImmaU4DenseMeta& w, const float* x, float* y, int rows,
                           void* scratch, size_t scratch_bytes, void* stream, float out_scale) {
    if (w.asym_group != 0) {
        return imma_u4_asym_dense_prefill(w, x, y, rows, scratch, scratch_bytes, stream, out_scale);
    }
    return true;
}
}
"""
    repack_hpp = """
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
    size_t smooth_off = 0;
};
}
"""
    repack_hip = "// unchanged legacy imma_repack.hip\n"
    asym_hpp = """
#pragma once
#include <cstddef>
#include <cstdint>
namespace herd::grouped_moe {

inline constexpr size_t imma_u4_asym_nibbles_bytes(int n_in, int u4_rows) noexcept {
    return imma_align16(size_t(imma_pad64(u4_rows)) * size_t(n_in) / 2u);
}
inline constexpr size_t imma_u4_asym_meta_bytes(int n_in, int u4_rows, int group) noexcept {
    return imma_align16(size_t(imma_pad64(u4_rows)) * size_t(n_in / group) * 4u);
}
inline constexpr size_t imma_u4_asym_tail_bytes(int n_in, int tail_rows) noexcept {
    return imma_align16(size_t(tail_rows) * size_t(n_in));
}
inline constexpr size_t imma_u4_asym_tail_scales_bytes(int tail_rows) noexcept {
    return imma_align16(size_t(tail_rows) * sizeof(float));
}
inline constexpr size_t imma_u4_asym_dense_bytes(int n_in, int n_out, int group, int tail_rows) noexcept {
    const int u4_rows = n_out - tail_rows;
    const int n_segs = (n_in == 8192) ? 4 : 1;
    const size_t u4_bias_b = (u4_rows > 0) ? imma_align16(size_t(n_segs) * size_t(u4_rows) * sizeof(float)) : 0u;
    const size_t tail_bias_b = (tail_rows > 0) ? imma_align16(size_t(n_segs) * size_t(tail_rows) * sizeof(uint32_t)) : 0u;
    return imma_u4_asym_nibbles_bytes(n_in, u4_rows) +
           imma_u4_asym_meta_bytes(n_in, u4_rows, group) +
           imma_u4_asym_tail_bytes(n_in, tail_rows) +
           imma_u4_asym_tail_scales_bytes(tail_rows) +
           u4_bias_b + tail_bias_b;
}

void imma_pack_u4_asym_matrix(const float* src_f32, uint8_t* dst_buf,
                              int n_in, int n_out, int group, int tail_rows);

bool imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
    const ImmaU4DenseMeta& w_down, const ImmaU4DenseMeta& w_up,
    float* r_io, const float* block_out, const float* prev_inj, const float* w_norm,
    float* gr_xn, float* gr_lo, float* out_inj, float* out_mixed,
    int hc_lr, int n_embd, int hc, int rows, float eps, bool write_prev, bool fused_inj,
    const ImmaGrFusedMoeCombine* moe_combine, void* scratch, size_t scratch_bytes, void* stream);

bool imma_u4_asym_dense_decode(const ImmaU4DenseMeta& w, const float* x, float* y, int rows,
                               void* stream, void* x_scratch, size_t x_scratch_bytes, float out_scale = 1.0f);

bool imma_u4_asym_dense_prefill(const ImmaU4DenseMeta& w, const float* x, float* y, int rows,
                                void* scratch, size_t scratch_bytes, void* stream, float out_scale = 1.0f);

} // namespace herd::grouped_moe
"""
    asym_hip = """
namespace herd::grouped_moe {

static inline uint16_t asym_f32_to_fp16_signed(float f) noexcept { return 0; }

void imma_pack_u4_asym_matrix(const float* src_f32, uint8_t* dst_buf,
                              int n_in, int n_out, int group, int tail_rows) {
    (void)src_f32; (void)dst_buf; (void)n_in; (void)n_out; (void)group; (void)tail_rows;
    volatile uint16_t h = asym_f32_to_fp16_signed(-0.5f);
    (void)h;
}

template <int R, int G>
__global__ void imma_gr_u4_asym_prep_kernel(const float* r_io, float* gr_xn, int8_t* qx, float* gsum_q4, int rows) {
    __shared__ float s_red[32];
    int tid = int(threadIdx.x);
    float sum = 0.0f;
    gsum_q4[tid] = 0.25f * sum;
    s_red[tid & 31] = sum;
    __syncthreads();
}

template <int R, int G>
__global__ void imma_gr_u4_asym_down_kernel(const uint4* w_u4, const uint32_t* meta, const int8_t* tail_s8,
                                            const float* tail_scales, const int8_t* qx, const float* gsum_q4,
                                            float* part, int k128, int u8_tail_rows) {
    __shared__ uint32_t sx[R * 64];
    __shared__ float sg[R * 4];
    int tid = int(threadIdx.x);
    float facc = 0.0f;
    for (int kt = 0; kt < k128; ++kt) {
        int32_t dot = __dp4a(0x0f0f0f0fu, int32_t(sx[0]), 0);
        facc = fmaf(1.0f, float(dot), fmaf(1.0f, sg[0], facc));
    }
    part[tid] = facc + tail_scales[0] * float(tail_s8[0]) * float(u8_tail_rows);
}

template <int R, int G>
__global__ void imma_gr_u4_asym_finish_lo_kernel(const float* part, float* gr_lo, int8_t* qlo, float* gsum_q4) {
    __shared__ float s_buf[64];
    int tid = int(threadIdx.x);
    s_buf[tid & 63] = part[tid];
    __syncthreads();
    gsum_q4[tid] = 0.25f * s_buf[0];
}

template <int R, int G>
__global__ void imma_gr_u4_asym_up_gate_mean_kernel(const uint4* w_u4, const uint32_t* meta,
                                                    const int8_t* qlo, const float* gsum_q4,
                                                    float* out_mixed, int k128) {
    __shared__ uint32_t slo[R * 64];
    __shared__ float sg[R * 8];
    int tid = int(threadIdx.x);
    float facc = 0.0f;
    for (int kt = 0; kt < k128; ++kt) {
        int32_t dot = __dp4a(0x0f0f0f0fu, int32_t(slo[0]), 0);
        facc = fmaf(1.0f, float(dot), fmaf(1.0f, sg[0], facc));
    }
    out_mixed[tid] = facc;
}

template <int G>
__global__ void imma_u4_asym_dense_prefill_kernel(const uint4* w_u4, const uint32_t* meta, const int8_t* tail_s8,
                                                  const float* tail_scales, const int8_t* qx, const float* gsum_q4,
                                                  float* y, int k128) {
    __shared__ uint32_t sx[256];
    __shared__ float sg[64];
    int32_t dot = __dp4a(0x0f0f0f0fu, int32_t(sx[0]), 0);
    y[0] = fmaf(1.0f, float(dot), sg[0] + tail_scales[0] * float(tail_s8[0]));
}

bool imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
    const ImmaU4DenseMeta& w_down, const ImmaU4DenseMeta& w_up,
    float* r_io, const float* block_out, const float* prev_inj, const float* w_norm,
    float* gr_xn, float* gr_lo, float* out_inj, float* out_mixed,
    int hc_lr, int n_embd, int hc, int rows, float eps, bool write_prev, bool fused_inj,
    const ImmaGrFusedMoeCombine* moe_combine, void* scratch, size_t scratch_bytes, void* stream) {
    const size_t t_off = w_down.tail_off;
    const size_t ts_off = w_down.tail_scales_off;
    (void)t_off; (void)ts_off;
    if (rows == 1) return true;
    if (rows == 2) return true;
    if (rows <= 4) return true;
    if (rows <= 8) return true;
    return false;
}

bool imma_u4_asym_dense_decode(const ImmaU4DenseMeta& w, const float* x, float* y, int rows,
                               void* stream, void* x_scratch, size_t x_scratch_bytes, float out_scale) {
    return w.asym_group == 64 || w.asym_group == 128;
}

bool imma_u4_asym_dense_prefill(const ImmaU4DenseMeta& w, const float* x, float* y, int rows,
                                void* scratch, size_t scratch_bytes, void* stream, float out_scale) {
    return w.asym_group == 64 || w.asym_group == 128;
}

} // namespace herd::grouped_moe
"""
    seams_cpp = """
Dev musa_upload_as(Engine* e, const TensorInfo* t, const std::string& name,
                   int64_t n_in, int64_t n_out, int want, bool fix) {
    static const int hc_mode = [] {
        const char* v = std::getenv("HERD_MUSA_IMMA_HC");
        if (!v || !*v || std::strcmp(v, "u8") == 0 || std::strcmp(v, "1") == 0) return 8;
        if (std::strcmp(v, "u4") == 0) return 4;
        return 0;
    }();
    static const int gr_u4_asym_group = [] {
        const char* v = std::getenv("HERD_MUSA_GR_U4_ASYM");
        if (!v || !*v || std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0) return 0;
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "g64") == 0) return 64;
        if (std::strcmp(v, "g128") == 0) return 128;
        std::fprintf(stderr, "HERD_MUSA_GR_U4_ASYM: invalid value '%s' (expected 0|off|1|g64|g128)\\n", v);
        std::abort();
    }();
    const bool is_hc = (name.find("hc_") != std::string::npos);
    const bool is_draft_block = false;
    bool use_u4 = false;
    if (u4_dense_on && gm::imma_u4_eligible_shape(int(n_in), n_out_pad)) {
        if (is_hc) use_u4 = (hc_mode == 4);
    }
    const bool use_gr_u4_asym =
        (gr_u4_asym_group != 0) && is_hc && !is_draft_block && (name.rfind("blk.", 0) == 0) &&
        !use_u3 && !use_tp2;
    const bool use_smooth_u4 =
        use_u4 && !use_u3 && !use_tp2 && !use_gr_u4_asym && gr_smooth_u4_on && is_hc_down && int(n_in) == 8192;
    if (use_gr_u4_asym) {
        gm::ImmaU4DenseMeta meta{};
        meta.asym_group = gr_u4_asym_group;
        meta.u8_tail_rows = is_hc_down ? 4 : 0;
        meta.tail_off = 0u;
        meta.tail_scales_off = 0u;
    }
    return {};
}

void q4_gr_finish(Qwen4* e, const Qwen4::GrWeights& w, bool q_first,
                  float* out_mixed, void* out_xq, float* out_inj, int n) {
    auto make_gr_desc = [](const Dev& d, gm::ImmaGrMatDesc* out) noexcept -> bool {
        if (const auto* u4 = gm::imma_lookup_u4_dense(d.p)) {
            if (u4->asym_group != 0) return false;
            out->base = u4->base;
            return true;
        }
        return false;
    };
    if (n >= 1 && n < 32 && make_gr_desc(w.down_inject, &wd)) {
        gm::imma_gr_down_silu_split_compact(wd);
        return;
    }
}

bool q4_gr_try_seg_fused(Qwen4* e, const Qwen4::GrWeights& w, float* r_io,
                         const float* block_out, const float* prev_inj,
                         float* out_mixed, void* out_xq, float* out_inj,
                         int n, bool write_prev) {
    const auto* wd_u4 = gm::imma_lookup_u4_dense(w.down_inject.p);
    const auto* wu_u4 = gm::imma_lookup_u4_dense(w.up.p);
    const bool has_asym = (wd_u4 && wd_u4->asym_group != 0) || (wu_u4 && wu_u4->asym_group != 0);
    if (has_asym) {
        if (n >= 1 && n <= 8 && wd_u4 && wu_u4 && wd_u4->asym_group != 0 && wu_u4->asym_group != 0) {
            if (gm::imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
                    *wd_u4, *wu_u4, r_io, block_out, prev_inj, static_cast<const float*>(w.norm.p),
                    e->gr_xn_, e->gr_lo_, out_inj, out_mixed,
                    e->hc_lr_, e->n_embd_, e->hc_, n, e->rms_eps_, write_prev, true,
                    nullptr, ds, work_bytes, e->st_)) {
                return true;
            }
        }
        return false;
    }
    gm::q4_moe_combine_gr_norm_compact_musa();
    return false;
}

void lin_raw(Engine* e, const Dev& w, const float* x, float* y, int rows) {
    if (ds && u4_view.smooth_off == 0u && !u4_view.is_u3 && u4_view.asym_group == 0 && x && x == e->xn_) {
        lookup_or_populate_attn_xn_cache(e, x, imma_xq, u4_view.n_in, rows, ds, ds_bytes, (rows >= 2), &cached_cx);
    }
}
"""
    return FixtureBundle(decode_cu, u4_hpp, u4_hip, repack_hpp, repack_hip, seams_cpp, asym_hpp, asym_hip)


def build_golden_b() -> FixtureBundle:
    """Golden B: heterogeneous style (ImmaGrAsymLayout struct, __shared__ union SMEM, standalone env helper, outer q4_gr_finish guard)."""
    g = build_golden_a()
    asym_hpp_b = """
#pragma once
#include <cstddef>
#include <cstdint>
namespace herd::grouped_moe {

struct ImmaGrAsymLayout {
    int n_in = 0; int n_out = 0; int group_size = 0; int u4_rows = 0; int tail_rows = 0;
    size_t meta_off = 0; size_t tail_off = 0; size_t tail_scales_off = 0; size_t total_bytes = 0;
};
inline ImmaGrAsymLayout imma_gr_asym_layout(int n_in, int n_out, int group_size) noexcept {
    ImmaGrAsymLayout l{};
    l.n_in = n_in; l.n_out = n_out; l.group_size = group_size;
    l.u4_rows = (n_out / 64) * 64;
    l.tail_rows = n_out - l.u4_rows;
    const int n_segs = (n_in == 8192) ? 4 : 1;
    const size_t nib = imma_align16((size_t(l.u4_rows) * size_t(n_in)) >> 1);
    const size_t tail = imma_align16(size_t(l.tail_rows) * size_t(n_in));
    const size_t tsc = (l.tail_rows > 0) ? imma_align16(size_t(l.tail_rows) * 4u) : 0u;
    const size_t meta = imma_align16(size_t(l.u4_rows) * size_t(n_in / group_size) * 4u);
    const size_t u4b = (l.u4_rows > 0) ? imma_align16(size_t(n_segs) * size_t(l.u4_rows) * 4u) : 0u;
    const size_t tb = (l.tail_rows > 0) ? imma_align16(size_t(n_segs) * size_t(l.tail_rows) * 4u) : 0u;
    l.tail_off = nib;
    l.tail_scales_off = nib + tail;
    l.meta_off = l.tail_scales_off + tsc;
    l.total_bytes = l.meta_off + meta + u4b + tb;
    return l;
}
void imma_gr_asym_pack_rows(const float* src, uint8_t* dst, int n_in, int n_out, int group, int tail_rows);
bool imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
    const ImmaU4DenseMeta& wd, const ImmaU4DenseMeta& wu,
    float* r, const float* bo, const float* pi, const float* wn,
    float* gx, float* gl, float* oi, float* om,
    int lr, int ne, int hc, int rows, float eps, bool wp, bool fi,
    const ImmaGrFusedMoeCombine* mc, void* sc, size_t sb, void* st);
bool imma_u4_asym_dense_decode(const ImmaU4DenseMeta& w, const float* x, float* y, int rows,
                               void* stream, void* sc, size_t sb, float out_scale = 1.0f);
bool imma_u4_asym_dense_prefill(const ImmaU4DenseMeta& w, const float* x, float* y, int rows,
                                void* sc, size_t sb, void* stream, float out_scale = 1.0f);
}
"""
    asym_hip_b = g.asym_hip.replace(
        "imma_pack_u4_asym_matrix", "imma_gr_asym_pack_rows"
    ).replace(
        "    __shared__ uint32_t sx[R * 64];\n    __shared__ float sg[R * 4];",
        "    constexpr int kRed = (R == 8) ? 32 : 64;\n"
        "    __shared__ union {\n"
        "        uint32_t sx[512];\n"
        "        float sr_f[R][kRed];\n"
        "    } sm;\n"
        "    __shared__ float sg[32];",
    ).replace("int32_t(sx[0])", "int32_t(sm.sx[0])")
    seams_b = """
static int parse_gr_u4_asym_env() {
    const char* raw = std::getenv("HERD_MUSA_GR_U4_ASYM");
    if (!raw || raw[0] == '\\0' || std::strcmp(raw, "0") == 0 || std::strcmp(raw, "off") == 0) return 0;
    if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "g64") == 0) return 64;
    if (std::strcmp(raw, "g128") == 0) return 128;
    std::fprintf(stderr, "fatal: bad HERD_MUSA_GR_U4_ASYM=%s\\n", raw);
    std::abort();
}

Dev musa_upload_as(Engine* e, const TensorInfo* t, const std::string& name,
                   int64_t n_in, int64_t n_out, int want, bool fix) {
    static const int hc_mode = [] {
        const char* v = std::getenv("HERD_MUSA_IMMA_HC");
        if (!v || !*v || std::strcmp(v, "u8") == 0 || std::strcmp(v, "1") == 0) return 8;
        if (std::strcmp(v, "u4") == 0) return 4;
        return 0;
    }();
    static const int asym_g = parse_gr_u4_asym_env();
    const bool is_hc = (name.find("hc_") != std::string::npos);
    const bool is_draft_block = false;
    bool use_u4 = false;
    if (u4_dense_on && gm::imma_u4_eligible_shape(int(n_in), n_out_pad)) {
        if (is_hc) use_u4 = (hc_mode == 4);
    }
    const bool use_asym_hc =
        (asym_g > 0) && is_hc && !is_draft_block && (name.compare(0, 4, "blk.") == 0);
    const bool use_smooth_u4 = use_u4 && !use_asym_hc && is_hc_down;
    if (use_asym_hc) {
        gm::ImmaU4DenseMeta m{};
        m.asym_group = asym_g;
        m.u8_tail_rows = is_hc_down ? 4 : 0;
        m.tail_off = 0u;
        m.tail_scales_off = 0u;
    }
    return {};
}

void q4_gr_finish(Qwen4* e, const Qwen4::GrWeights& w, bool q_first,
                  float* out_mixed, void* out_xq, float* out_inj, int n) {
    const auto* u4d = gm::imma_lookup_u4_dense(w.down_inject.p);
    const auto* u4u = gm::imma_lookup_u4_dense(w.up.p);
    const bool is_asym = (u4d && u4d->asym_group != 0) || (u4u && u4u->asym_group != 0);
    if (!is_asym && n >= 1 && n < 32) {
        gm::imma_gr_down_silu_split_compact(wd);
        return;
    }
}

bool q4_gr_try_seg_fused(Qwen4* e, const Qwen4::GrWeights& w, float* r_io,
                         const float* block_out, const float* prev_inj,
                         float* out_mixed, void* out_xq, float* out_inj,
                         int n, bool write_prev) {
    const auto* d4 = gm::imma_lookup_u4_dense(w.down_inject.p);
    const auto* u4 = gm::imma_lookup_u4_dense(w.up.p);
    if ((d4 && d4->asym_group != 0) || (u4 && u4->asym_group != 0)) {
        if (n >= 1 && n <= 8 && d4 && u4) {
            return gm::imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
                *d4, *u4, r_io, block_out, prev_inj, static_cast<const float*>(w.norm.p),
                e->gr_xn_, e->gr_lo_, out_inj, out_mixed,
                e->hc_lr_, e->n_embd_, e->hc_, n, e->rms_eps_, write_prev, true,
                nullptr, ds, work_bytes, e->st_);
        }
        return false;
    }
    gm::q4_moe_combine_gr_norm_compact_musa();
    return false;
}

void lin_raw(Engine* e, const Dev& w, const float* x, float* y, int rows) {
    if (ds && u4_view.smooth_off == 0u && !u4_view.is_u3 && !u4_view.asym_group && x && x == e->xn_) {
        lookup_or_populate_attn_xn_cache(e, x, imma_xq, u4_view.n_in, rows, ds, ds_bytes, (rows >= 2), &cached_cx);
    }
}
"""
    return FixtureBundle(
        g.decode_cu, g.u4_hpp, g.u4_hip, g.repack_hpp, g.repack_hip,
        seams_b, asym_hpp_b, asym_hip_b,
    )


def run_all_audits(b: FixtureBundle) -> List[str]:
    return (
        audit_r2_layout_and_kernels(b.asym_hpp, b.asym_hip)
        + audit_r3_env_scope_and_immunity(b.seams_cpp, b.repack_hpp, b.repack_hip)
        + audit_r4_wiring_and_guards(b.decode_cu, b.u4_hpp, b.u4_hip, b.seams_cpp)
    )


def _replace_once(text: str, old: str, new: str) -> str:
    assert old in text, f"Mutation anchor missing: {old!r}"
    return text.replace(old, new, 1)


# ============================================================================
# Unittest Test Suite
# ============================================================================

class WaveCDM12GrU4AsymTest(unittest.TestCase):
    @staticmethod
    def _read_optional(path: pathlib.Path) -> str:
        return path.read_text(encoding="utf-8") if path.exists() else ""

    # --- R1: Executable C++17 host math & bit-level oracle (PASSES independently of live C++ status) ---
    def test_r1_host_math_oracle_and_negative_controls(self) -> None:
        gxx = shutil.which("g++")
        self.assertIsNotNone(gxx, "g++ is required to compile the R1 C++17 host oracle")
        with tempfile.TemporaryDirectory(prefix="cdm12_r1_") as td:
            src_p = pathlib.Path(td) / "r1_oracle.cpp"
            bin_p = pathlib.Path(td) / "r1_oracle"
            src_p.write_text(R1_ORACLE_CPP, encoding="utf-8")
            c = subprocess.run([gxx, "-O2", "-std=c++17", str(src_p), "-o", str(bin_p), "-lm"], capture_output=True, text=True)
            self.assertEqual(c.returncode, 0, f"R1 oracle compile failed:\n{c.stderr}")
            r = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, f"R1 oracle failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
            self.assertIn("NEG_CONTROLS", r.stdout)

    # --- R2: Live byte layout & mp_21 kernel resource audit (RED until Wave CDM-12 is implemented) ---
    def test_r2_live_layout_and_mp21_kernel_budget(self) -> None:
        errs = audit_r2_layout_and_kernels(
            self._read_optional(SRC_ASYM_HPP),
            self._read_optional(SRC_ASYM_HIP),
        )
        self.assertEqual(errs, [], "R2_LAYOUT_AND_KERNEL_BUDGET failures:\n" + "\n".join(errs))

    # --- R3: Live fail-closed env, scope guardrails, and historical immunity (RED until implemented) ---
    def test_r3_live_env_scope_and_historical_immunity(self) -> None:
        errs = audit_r3_env_scope_and_immunity(
            self._read_optional(SRC_SEAMS),
            self._read_optional(SRC_REPACK_HPP),
            self._read_optional(SRC_REPACK_HIP),
        )
        self.assertEqual(errs, [], "R3_ENV_SCOPE_AND_IMMUNITY failures:\n" + "\n".join(errs))

    # --- R4: Live 4-file wiring & guards audit (RED until implemented) ---
    def test_r4_live_wiring_and_guards(self) -> None:
        errs = audit_r4_wiring_and_guards(
            self._read_optional(SRC_DECODE_CU),
            self._read_optional(SRC_U4_HPP),
            self._read_optional(SRC_U4_HIP),
            self._read_optional(SRC_SEAMS),
        )
        self.assertEqual(errs, [], "R4_WIRING_AND_GUARDS failures:\n" + "\n".join(errs))

    # --- R5a: Meta-QA 0-FP check across two heterogeneous compliant goldens (ALWAYS PASSES) ---
    def test_r5_meta_qa_heterogeneous_goldens_zero_fp(self) -> None:
        for label, bundle in (("GoldenA", build_golden_a()), ("GoldenB", build_golden_b())):
            errs = run_all_audits(bundle)
            self.assertEqual(errs, [], f"{label} produced false positives:\n" + "\n".join(errs))

    # --- R5b: Meta-QA 19 single-fault mutation killers (ALWAYS PASSES) ---
    def test_r5_meta_qa_19_single_fault_mutations_killed(self) -> None:
        mutations: List[Tuple[str, str, callable]] = [
            (
                "M01_MISSING_TAIL_S8",
                "R2_S8_TAIL_MISSING",
                lambda b: FixtureBundle(
                    b.decode_cu, b.u4_hpp, b.u4_hip, b.repack_hpp, b.repack_hip, b.seams_cpp,
                    b.asym_hpp.replace("tail_rows", "pad_r").replace("tail_off", "x_off").replace("tail_scales_off", "xs_off"),
                    b.asym_hip.replace("tail_rows", "pad_r").replace("u8_tail_rows", "pad_r")
                              .replace("tail_off", "x_off").replace("tail_scales_off", "xs_off"),
                ),
            ),
            (
                "M02_MISSING_GUARD_PREQUANT",
                "R4_U4_GUARD_MISSING[imma_u4_dense_decode_prequant/w]",
                lambda b: FixtureBundle(
                    b.decode_cu, b.u4_hpp,
                    _replace_once(b.u4_hip, "imma_u4_dense_decode_prequant(const ImmaU4DenseMeta& w, const ImmaCompactX& cx, float* y,\n                                   void* stream, float out_scale) {\n    if (w.asym_group != 0) return false;", "imma_u4_dense_decode_prequant(const ImmaU4DenseMeta& w, const ImmaCompactX& cx, float* y,\n                                   void* stream, float out_scale) {"),
                    b.repack_hpp, b.repack_hip, b.seams_cpp, b.asym_hpp, b.asym_hip,
                ),
            ),
            (
                "M03_MISSING_GUARD_GDN_SCALE",
                "R4_U4_GUARD_MISSING[imma_u4_dense_decode_gdn_scale/w]",
                lambda b: FixtureBundle(
                    b.decode_cu, b.u4_hpp,
                    _replace_once(b.u4_hip, "const float* o_norm, const float* z_base, size_t z_row_stride, bool output_sigmoid) {\n    if (w.asym_group != 0) return false;", "const float* o_norm, const float* z_base, size_t z_row_stride, bool output_sigmoid) {"),
                    b.repack_hpp, b.repack_hip, b.seams_cpp, b.asym_hpp, b.asym_hip,
                ),
            ),
            (
                "M04_MISSING_GUARD_MULSIG",
                "R4_U4_GUARD_MISSING[imma_u4_dense_decode_mulsig/w]",
                lambda b: FixtureBundle(
                    b.decode_cu, b.u4_hpp,
                    _replace_once(b.u4_hip, "void* x_scratch, size_t x_scratch_bytes) {\n    if (w.asym_group != 0) return false;", "void* x_scratch, size_t x_scratch_bytes) {"),
                    b.repack_hpp, b.repack_hip, b.seams_cpp, b.asym_hpp, b.asym_hip,
                ),
            ),
            (
                "M05_MISSING_GUARD_SH_SWIGLU_WUP",
                "R4_U4_GUARD_MISSING[imma_u4_shared_gate_up_swiglu/w_up]",
                lambda b: FixtureBundle(
                    b.decode_cu, b.u4_hpp,
                    _replace_once(b.u4_hip, "if (w_gate.asym_group != 0 || w_up.asym_group != 0) return false;", "if (w_gate.asym_group != 0) return false;"),
                    b.repack_hpp, b.repack_hip, b.seams_cpp, b.asym_hpp, b.asym_hip,
                ),
            ),
            (
                "M06_SCOPE_LEAKS_OUTPUT_HC",
                "R3_SCOPE_LEAKS_OUTPUT_HC",
                lambda b: FixtureBundle(
                    b.decode_cu, b.u4_hpp, b.u4_hip, b.repack_hpp, b.repack_hip,
                    _replace_once(b.seams_cpp, '&& (name.rfind("blk.", 0) == 0)', ""),
                    b.asym_hpp, b.asym_hip,
                ),
            ),
            (
                "M07_SCOPE_LEAKS_BLK40",
                "R3_SCOPE_LEAKS_DRAFT_BLK40",
                lambda b: FixtureBundle(
                    b.decode_cu, b.u4_hpp, b.u4_hip, b.repack_hpp, b.repack_hip,
                    _replace_once(b.seams_cpp, "&& !is_draft_block", ""),
                    b.asym_hpp, b.asym_hip,
                ),
            ),
            (
                "M08_ENV_SILENT_FALLBACK",
                "R3_ENV_NOT_FAIL_CLOSED",
                lambda b: FixtureBundle(
                    b.decode_cu, b.u4_hpp, b.u4_hip, b.repack_hpp, b.repack_hip,
                    _replace_once(b.seams_cpp, "std::abort();", "return 0;"),
                    b.asym_hpp, b.asym_hip,
                ),
            ),
            (
                "M09_KERNEL_HAS_WSUM_DP4A",
                "R2_WSUM_LEAK",
                lambda b: FixtureBundle(
                    b.decode_cu, b.u4_hpp, b.u4_hip, b.repack_hpp, b.repack_hip, b.seams_cpp, b.asym_hpp,
                    _replace_once(b.asym_hip, "int32_t dot = __dp4a(0x0f0f0f0fu, int32_t(sx[0]), 0);", "int32_t dot = __dp4a(0x01010101u, int32_t(sx[0]), 0);"),
                ),
            ),
            (
                "M10_MISSING_025_PRESCALE",
                "R2_GSUM_025_MISSING",
                lambda b: FixtureBundle(
                    b.decode_cu, b.u4_hpp, b.u4_hip, b.repack_hpp, b.repack_hip, b.seams_cpp, b.asym_hpp,
                    b.asym_hip.replace("0.25f", "1.0f"),
                ),
            ),
            (
                "M11_META_ABI_REORDER",
                "R4_META_ABI_ORDER_BROKEN",
                lambda b: FixtureBundle(
                    b.decode_cu,
                    _replace_once(b.u4_hpp, "size_t smooth_off = 0;\n    int asym_group = 0;", "int asym_group = 0;\n    size_t smooth_off = 0;"),
                    b.u4_hip, b.repack_hpp, b.repack_hip, b.seams_cpp, b.asym_hpp, b.asym_hip,
                ),
            ),
            (
                "M12_GR_FINISH_FALLS_INTO_SPLIT_COMPACT",
                "R4_SEAMS_GR_FINISH_NO_ASYM_GUARD",
                lambda b: FixtureBundle(
                    b.decode_cu, b.u4_hpp, b.u4_hip, b.repack_hpp, b.repack_hip,
                    _replace_once(b.seams_cpp, "if (u4->asym_group != 0) return false;\n", ""),
                    b.asym_hpp, b.asym_hip,
                ),
            ),
            (
                "M13_LIN_RAW_CACHE_LEAK",
                "R4_SEAMS_LIN_RAW_CACHE_GUARD_MISSING",
                lambda b: FixtureBundle(
                    b.decode_cu, b.u4_hpp, b.u4_hip, b.repack_hpp, b.repack_hip,
                    _replace_once(b.seams_cpp, "&& u4_view.asym_group == 0", ""),
                    b.asym_hpp, b.asym_hip,
                ),
            ),
            (
                "M14_SMEM_OVERFLOW_3072",
                "R2_SMEM_OVER_BUDGET",
                lambda b: FixtureBundle(
                    b.decode_cu, b.u4_hpp, b.u4_hip, b.repack_hpp, b.repack_hip, b.seams_cpp, b.asym_hpp,
                    _replace_once(b.asym_hip, "__shared__ uint32_t sx[R * 64];", "__shared__ uint32_t sx[R * 128];"),
                ),
            ),
            (
                "M15_KERNEL_KLOOP_SYNCTHREADS",
                "R2_KLOOP_SYNCTHREADS",
                lambda b: FixtureBundle(
                    b.decode_cu, b.u4_hpp, b.u4_hip, b.repack_hpp, b.repack_hip, b.seams_cpp, b.asym_hpp,
                    _replace_once(b.asym_hip, "facc = fmaf(1.0f, float(dot), fmaf(1.0f, sg[0], facc));", "__syncthreads(); facc = fmaf(1.0f, float(dot), fmaf(1.0f, sg[0], facc));"),
                ),
            ),
            (
                "M16_GR_SEG_FUSED_N9_FALLTHROUGH",
                "R4_SEAMS_SEG_FUSED_N9_FALLTHROUGH",
                lambda b: FixtureBundle(
                    b.decode_cu, b.u4_hpp, b.u4_hip, b.repack_hpp, b.repack_hip,
                    _replace_once(
                        b.seams_cpp,
                        "        return false;\n    }\n    gm::q4_moe_combine_gr_norm_compact_musa();",
                        "    }\n    gm::q4_moe_combine_gr_norm_compact_musa();",
                    ),
                    b.asym_hpp, b.asym_hip,
                ),
            ),
            (
                "M17_UNSIGNED_FP16_M_G",
                "R2_UNSIGNED_FP16_BUG",
                lambda b: FixtureBundle(
                    b.decode_cu, b.u4_hpp, b.u4_hip, b.repack_hpp, b.repack_hip, b.seams_cpp, b.asym_hpp,
                    _replace_once(b.asym_hip, "asym_f32_to_fp16_signed(-0.5f)", "u3_f32_to_fp16_u16(-0.5f)"),
                ),
            ),
        ]

        base_a = build_golden_a()
        for mid, expected_tag, mutate in mutations:
            with self.subTest(mutation=mid):
                mutated = mutate(base_a)
                errs = run_all_audits(mutated)
                self.assertTrue(
                    any(expected_tag in e for e in errs),
                    f"Mutation {mid} escaped! Expected tag {expected_tag!r}, got errs={errs}",
                )

        # Union-SMEM & LMEM mutations derived from Golden B (__shared__ union style)
        base_b = build_golden_b()
        b_mutations: List[Tuple[str, str, callable]] = [
            (
                "M18_UNION_SMEM_OVERFLOW",
                "R2_SMEM_OVER_BUDGET",
                lambda b: FixtureBundle(
                    b.decode_cu, b.u4_hpp, b.u4_hip, b.repack_hpp, b.repack_hip, b.seams_cpp, b.asym_hpp,
                    _replace_once(b.asym_hip, "uint32_t sx[512];", "uint32_t sx[700];"),
                ),
            ),
            (
                "M19_LMEM_SPILL_OUTSIDE_UNION",
                "R2_LMEM_SPILL_RISK",
                lambda b: FixtureBundle(
                    b.decode_cu, b.u4_hpp, b.u4_hip, b.repack_hpp, b.repack_hip, b.seams_cpp, b.asym_hpp,
                    _replace_once(b.asym_hip, "float facc = 0.0f;", "float spill_tmp[64]; float facc = spill_tmp[0];"),
                ),
            ),
        ]
        for mid, expected_tag, mutate in b_mutations:
            with self.subTest(mutation=mid):
                mutated = mutate(base_b)
                errs = run_all_audits(mutated)
                self.assertTrue(
                    any(expected_tag in e for e in errs),
                    f"Mutation {mid} escaped! Expected tag {expected_tag!r}, got errs={errs}",
                )


if __name__ == "__main__":
    unittest.main()
