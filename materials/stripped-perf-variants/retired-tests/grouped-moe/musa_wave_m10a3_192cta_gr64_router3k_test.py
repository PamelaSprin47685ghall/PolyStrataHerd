#!/usr/bin/env python3
"""Wave M10-A Slice 3 adversarial verification suite (imma_repack.hip).

Covers three MTT S80 (mp_21) roofline targets in `features/grouped-moe/src/imma_repack.hip`:
  - Group 1 (R01..R03): `imma_mixed2_gdn_conv_gates_r{1,2}` 193 -> 192 CTA tail-wave elimination
    (piggybacking 1 row of U8 beta_alpha onto `tid < 4` of CTAs `b64 < ba_n_out`, guarding
    `nb_wqkv >= ba.n_out`, strictly convergent barriers, and exact `expf`/`logf` 0-ULP parity).
  - Group 2 (R04..R05): `imma_gr_fused_norm_down_20x4x256_r2_kernel` VGPR trim (`67 -> <=64` cliff)
    preserving the 3 KiB SMEM tier, 0-LMEM, 16-warp 0-ULP RMSNorm, `CF-03` `gr_xn`-before-`w_smooth`,
    and zero WAR hazard on retired `s_wrms` / convergent Pass 0->1 swap.
  - Group 3 (R06..R08): `imma_u8_router_shgate_inline_rN_kernel<SHGATE_BF16, 4>` 4-Pass K-Quarter
    `sx[512]` breaking the 3 KiB 4-Cluster SMEM cliff (`8,788 B -> <= 2,676 B`), including full
    2048-dim `xn_u32_out` writeback across all 4 quarters (Q0..Q3) with strict tail-row guards.

Verification architecture:
  1. Static C++/HIP structural, symbolic SMEM (kernel + called __device__ helpers), barrier
     convergence, and guard auditors (`R01..R08`).
  2. Exact IEEE-754 float32 / uint32 0-ULP Python simulation oracles + Constrained Combinatorial
     Testing (CCT, Algorithm-G axes) with compact outcome signatures & falsifying witnesses.
  3. Closed-loop Meta-QA: 2 distinct valid Golden styles (0% false positives) + 24 targeted
     single-point adversarial mutations (100% kill rate).
  4. Live repository audit against `features/grouped-moe/src/imma_repack.hip`.

Pure Python stdlib; runnable via `python3`, `unittest`, or `pytest`.
"""

from __future__ import annotations

import importlib
import math
import pathlib
import random
import re
import struct
import unittest
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
REPACK_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

# MTT S80 mp_21 hardware SMEM 4-Cluster cliff and driver metadata budget.
MP21_3K_CLIFF_BYTES = 3072
MP21_META_EST = 532

_resource_test = "musa_wave_m8a2_repack_vgpr64_and_m6c_weak_test"
RESOURCES = (importlib.import_module(f".{_resource_test}", __package__) if __package__
             else importlib.import_module(_resource_test))

# Ordered Requirements List (N = 8, highest-risk / most error-prone first).
ORDERED_REQUIREMENTS: Tuple[str, ...] = (
    "R01_GDN_MIXED2_192CTA_GRID_AND_GUARD",
    "R02_GDN_MIXED2_BETA_ALPHA_PIGGYBACK_LAYOUT",
    "R03_GDN_MIXED2_CONVERGENT_BARRIERS_AND_EXPF",
    "R04_GR_R2_SMEM3K_0LMEM_AND_0ULP_INVARIANTS",
    "R05_GR_R2_VGPR_TRIM_AND_WAR_SAFETY",
    "R06_ROUTER_SHGATE_R4_SMEM3K_CLIFF",
    "R07_ROUTER_SHGATE_R4_XN_U32_OUT_FULL_2048",
    "R08_ROUTER_SHGATE_R4_4PASS_SK8_CONVERGENT",
)


# =============================================================================
# 1. C++/HIP Source Parsing & Symbolic SMEM / Barrier Analysis Utilities
# =============================================================================

def strip_cpp_comments(src: str) -> str:
    """Remove // and /* */ comments while preserving string literals and newlines."""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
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
            i = min(n, i + 2)
        else:
            out.append(c)
            i += 1
    return "".join(out)


def find_matching(text: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i, n = open_pos, len(text)
    while i < n:
        ch = text[i]
        if ch == '"' or ch == "'":
            q = ch
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function(clean: str, name: str) -> Optional[Dict[str, object]]:
    """Extract function header, body, and start index by exact identifier name."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean):
        lparen = m.end() - 1
        rparen = find_matching(clean, lparen, "(", ")")
        if rparen < 0:
            continue
        j = rparen + 1
        while j < len(clean) and clean[j] in " \t\r\n":
            j += 1
        # Allow noexcept / trailing qualifiers before '{'
        qual_m = re.match(r"(?:noexcept\s*|const\s*)*\{", clean[j:])
        if not qual_m:
            continue
        lbrace = j + qual_m.end() - 1
        rbrace = find_matching(clean, lbrace, "{", "}")
        if rbrace < 0:
            continue
        line_start = clean.rfind("\n", 0, m.start())
        hdr_start = max(0, line_start - 260)
        header = clean[hdr_start:lbrace]
        # Skip control flow / call expressions mistaken as definitions
        if re.search(r"\b(?:if|for|while|switch|return)\s*$", clean[max(0, m.start() - 16):m.start()]):
            continue
        return {
            "name": name,
            "header": header,
            "params": clean[lparen + 1:rparen],
            "body": clean[lbrace + 1:rbrace],
            "start": m.start(),
            "end": rbrace + 1,
        }
    return None


def is_inside_musa_guard(clean: str, pos: int) -> bool:
    """Return True if byte offset `pos` sits inside an active `#if defined(__MUSA_BUILD__)`."""
    stack: List[bool] = []
    for m in re.finditer(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b([^\n]*)", clean[:pos], re.M):
        kw, rest = m.group(1), m.group(2)
        if kw == "if":
            stack.append(bool(re.search(r"\b__MUSA_BUILD__\b", rest)) and not bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__", rest)))
        elif kw == "ifdef":
            stack.append(bool(re.search(r"\b__MUSA_BUILD__\b", rest)))
        elif kw == "ifndef":
            stack.append(False)
        elif kw == "elif":
            if stack:
                stack[-1] = bool(re.search(r"\b__MUSA_BUILD__\b", rest)) and not bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__", rest))
        elif kw == "else":
            if stack:
                stack[-1] = False
        elif kw == "endif":
            if stack:
                stack.pop()
    return any(stack)


_TYPE_SIZES: Dict[str, int] = {
    "uint8_t": 1,
    "int8_t": 1,
    "char": 1,
    "uint16_t": 2,
    "int16_t": 2,
    "half": 2,
    "__half": 2,
    "uint32_t": 4,
    "int32_t": 4,
    "int": 4,
    "unsigned": 4,
    "unsigned int": 4,
    "float": 4,
    "uint64_t": 8,
    "int64_t": 8,
    "double": 8,
    "uint2": 8,
    "float2": 8,
    "uint4": 16,
    "float4": 16,
}


def eval_int_expr(expr: str, env: Dict[str, int]) -> int:
    s = expr.strip()
    # Replace ternary `(cond ? a : b)` recursively
    for _ in range(8):
        m = re.search(r"\(([^()?:]+)\?([^()?:]+):([^()?:]+)\)", s)
        if not m:
            m = re.search(r"([^?:]+)\?([^?:]+):([^?:]+)", s)
        if not m:
            break
        cond_v = eval_int_expr(m.group(1), env)
        chosen = m.group(2) if cond_v else m.group(3)
        s = s[:m.start()] + f"({chosen.strip()})" + s[m.end():]
    for k in sorted(env.keys(), key=len, reverse=True):
        s = re.sub(rf"\b{re.escape(k)}\b", str(env[k]), s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    s = s.replace("/", "//")
    if not re.fullmatch(r"[\d\s+\-*/%()=!<>&|]+", s):
        raise ValueError(f"Unsupported integer expression: {expr!r} -> {s!r}")
    return int(eval(s, {"__builtins__": {}}, {}))


def _size_of_block(block: str, env: Dict[str, int], is_union: bool) -> int:
    """Compute conservative size in bytes of a C++ struct/union body."""
    total = 0
    max_sz = 0
    i, n = 0, len(block)
    while i < n:
        m = re.search(r"\b(struct|union)\s*\{", block[i:])
        if m:
            # First process simple declarations before nested struct/union
            prefix = block[i:i + m.start()]
            sub_sz = _size_of_simple_decls(prefix, env, is_union)
            if is_union:
                max_sz = max(max_sz, sub_sz)
            else:
                total += sub_sz
            lbrace = i + m.end() - 1
            rbrace = find_matching(block, lbrace, "{", "}")
            if rbrace < 0:
                break
            inner_sz = _size_of_block(block[lbrace + 1:rbrace], env, m.group(1) == "union")
            semi = block.find(";", rbrace + 1)
            if semi < 0:
                semi = n
            if is_union:
                max_sz = max(max_sz, inner_sz)
            else:
                total += inner_sz
            i = semi + 1
        else:
            sub_sz = _size_of_simple_decls(block[i:], env, is_union)
            if is_union:
                max_sz = max(max_sz, sub_sz)
            else:
                total += sub_sz
            break
    return max_sz if is_union else total


def _size_of_simple_decls(text: str, env: Dict[str, int], is_union: bool) -> int:
    total = 0
    max_sz = 0
    for stmt in text.split(";"):
        stmt = stmt.strip()
        if not stmt:
            continue
        m = re.match(
            r"^(?:alignas\s*\([^)]+\)\s*)?(unsigned\s+int|uint8_t|int8_t|char|uint16_t|int16_t|__half|half|"
            r"uint32_t|int32_t|int|unsigned|float|uint64_t|int64_t|double|uint2|float2|uint4|float4)\s+(.+)$",
            stmt,
        )
        if not m:
            continue
        ty_sz = _TYPE_SIZES[re.sub(r"\s+", " ", m.group(1))]
        for var in m.group(2).split(","):
            var = var.strip()
            dims = re.findall(r"\[([^\]]+)\]", var)
            elems = 1
            for d in dims:
                elems *= eval_int_expr(d, env)
            sz = ty_sz * elems
            if is_union:
                max_sz = max(max_sz, sz)
            else:
                total += sz
    return max_sz if is_union else total


def parse_shared_bytes(body: str, env: Dict[str, int]) -> int:
    """Sum all `__shared__` declarations inside a single function body."""
    total = 0
    i, n = 0, len(body)
    while i < n:
        m = re.search(r"(?:alignas\s*\([^)]+\)\s*)?__shared__\s+", body[i:])
        if not m:
            break
        pos = i + m.end()
        agg = re.match(r"(union|struct)\s*\{", body[pos:])
        if agg:
            lbrace = pos + agg.end() - 1
            rbrace = find_matching(body, lbrace, "{", "}")
            if rbrace < 0:
                break
            total += _size_of_block(body[lbrace + 1:rbrace], env, agg.group(1) == "union")
            semi = body.find(";", rbrace + 1)
            i = (semi + 1) if semi >= 0 else n
        else:
            semi = body.find(";", pos)
            if semi < 0:
                break
            total += _size_of_simple_decls(body[pos:semi], env, is_union=False)
            i = semi + 1
    return total


def parse_kernel_and_helper_shared_bytes(
    clean: str,
    kernel_body: str,
    env: Dict[str, int],
    helper_names: Sequence[str],
) -> int:
    """Account for BOTH kernel-body and actively-called `__device__` helper `__shared__` bytes."""
    total = parse_shared_bytes(kernel_body, env)
    for hname in helper_names:
        if re.search(rf"\b{re.escape(hname)}\s*(?:<[^>]*>)?\s*\(", kernel_body):
            hf = extract_function(clean, hname)
            if hf:
                total += parse_shared_bytes(str(hf["body"]), env)
    return total


def find_local_stack_arrays(body: str) -> List[str]:
    """Detect non-__shared__ local array declarations that risk mp_21 LMEM spill."""
    # Remove __shared__ blocks first
    scrubbed = re.sub(r"__shared__\s+(?:union|struct)\s*\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}[^;]*;", "", body)
    scrubbed = re.sub(r"__shared__\s+[^;]+;", "", scrubbed)
    scrubbed = re.sub(r"\bstatic\s+const(?:expr)?\s+[^;]+;", "", scrubbed)
    pat = re.compile(
        r"(?<!__shared__\s)\b(?:const\s+)?(?:float|double|int|unsigned(?:\s+int)?|"
        r"uint8_t|int8_t|uint16_t|int16_t|uint32_t|int32_t|uint64_t|int64_t|uint2|uint4|float2|float4)\s+"
        r"([A-Za-z_]\w*)\s*\[\s*[^\]]+\s*\]"
    )
    return [m.group(1) for m in pat.finditer(scrubbed)]


def extract_if_blocks(body: str, cond_regex: str) -> List[Tuple[str, int, int]]:
    """Extract all `if (<cond matching cond_regex>) { ... }` blocks and their spans."""
    out: List[Tuple[str, int, int]] = []
    for m in re.finditer(r"\bif\s*(?:constexpr\s*)?\(", body):
        lparen = m.end() - 1
        rparen = find_matching(body, lparen, "(", ")")
        if rparen < 0:
            continue
        cond = body[lparen + 1:rparen]
        if not re.search(cond_regex, cond):
            continue
        j = rparen + 1
        while j < len(body) and body[j] in " \t\r\n":
            j += 1
        if j < len(body) and body[j] == "{":
            rb = find_matching(body, j, "{", "}")
            if rb > j:
                out.append((body[j + 1:rb], m.start(), rb + 1))
        else:
            semi = body.find(";", j)
            if semi > j:
                out.append((body[j:semi + 1], m.start(), semi + 1))
    return out


def extract_if_else_branches(body: str, cond_regex: str) -> Optional[Tuple[str, Optional[str], int, int]]:
    """Locate first `if [constexpr] (<cond_regex>) { then } [else { els }]`."""
    for m in re.finditer(r"\bif\s*(?:constexpr\s*)?\(", body):
        lparen = m.end() - 1
        rparen = find_matching(body, lparen, "(", ")")
        if rparen < 0:
            continue
        if not re.search(cond_regex, body[lparen + 1:rparen]):
            continue
        j = rparen + 1
        while j < len(body) and body[j] in " \t\r\n":
            j += 1
        if j >= len(body) or body[j] != "{":
            continue
        rb = find_matching(body, j, "{", "}")
        if rb < 0:
            continue
        then_blk = body[j + 1:rb]
        k = rb + 1
        while k < len(body) and body[k] in " \t\r\n":
            k += 1
        else_blk: Optional[str] = None
        end_pos = rb + 1
        if body[k:k + 4] == "else" and (k + 4 == len(body) or not body[k + 4].isalnum()):
            p = k + 4
            while p < len(body) and body[p] in " \t\r\n":
                p += 1
            if p < len(body) and body[p] == "{":
                erb = find_matching(body, p, "{", "}")
                if erb > p:
                    else_blk = body[p + 1:erb]
                    end_pos = erb + 1
        return then_blk, else_blk, m.start(), end_pos
    return None


def find_divergent_syncthreads(body: str, divergent_cond_patterns: Sequence[str]) -> List[str]:
    """Return descriptions of any `__syncthreads()` sitting inside a thread/CTA-divergent `if`."""
    bad: List[str] = []
    for pat in divergent_cond_patterns:
        for blk, _, _ in extract_if_blocks(body, pat):
            if "__syncthreads" in blk:
                bad.append(f"__syncthreads() inside divergent `if (... {pat} ...)`")
    return bad


# =============================================================================
# 2. Static Auditors for Ordered Requirements R01..R08
# =============================================================================

def audit_group1_gdn_mixed2_192cta(src: str) -> List[str]:
    """Audit R01, R02, R03 on `imma_mixed2_gdn_conv_gates_r{1,2}` kernels and launchers."""
    clean = strip_cpp_comments(src)
    errs: List[str] = []

    # --- R01: Launchers emit strictly `unsigned(nb_wqkv)` and guard `nb_wqkv >= ba.n_out` ---
    for lname, kname in (
        ("imma_mixed2_gdn_conv_gates_r1", "imma_mixed2_gdn_conv_gates_r1_kernel"),
        ("imma_mixed2_gdn_conv_gates_r2", "imma_mixed2_gdn_conv_gates_r2_kernel"),
    ):
        lf = extract_function(clean, lname)
        if not lf:
            errs.append(f"R01_GDN_MIXED2_192CTA_GRID_AND_GUARD: missing launcher `{lname}`")
            continue
        lb = str(lf["body"])
        if not is_inside_musa_guard(clean, int(lf["start"])):
            errs.append(f"R01_GDN_MIXED2_192CTA_GRID_AND_GUARD: `{lname}` outside __MUSA_BUILD__")

        # Must launch strictly `nb_wqkv` (NO `1 + nb_wqkv` / `nb_wqkv + 1` 193-CTA tail wave!)
        if re.search(rf"\b{kname}\s*<<<\s*(?:unsigned\s*\(\s*)?(?:1\s*\+\s*nb_wqkv|nb_wqkv\s*\+\s*1)\b", lb):
            errs.append(f"R01_GDN_MIXED2_192CTA_GRID_AND_GUARD: `{lname}` still launches 193-CTA `1 + nb_wqkv` tail wave!")
        if not re.search(rf"\b{kname}\s*<<<\s*(?:unsigned\s*\(\s*nb_wqkv\s*\)|static_cast<\s*unsigned\s*>\s*\(\s*nb_wqkv\s*\)|nb_wqkv)\s*,\s*256\s*,", lb):
            errs.append(f"R01_GDN_MIXED2_192CTA_GRID_AND_GUARD: `{lname}` must launch `{kname}<<<unsigned(nb_wqkv), 256, ...>>>`")

        # Must guard `nb_wqkv >= ba.n_out` (or `nb_wqkv < ba.n_out` / `nb_wqkv < 2 * v_heads` -> return false)
        has_ba_guard = bool(
            re.search(r"\bif\s*\([^)]*\bnb_wqkv\s*<\s*(?:ba\.n_out|2\s*\*\s*v_heads|ba_np)\b[^)]*\)\s*(?:\{\s*)?return\s+false\s*;", lb)
            or re.search(r"\bif\s*\([^)]*\b(?:ba\.n_out|2\s*\*\s*v_heads|ba_np)\s*>\s*nb_wqkv\b[^)]*\)\s*(?:\{\s*)?return\s+false\s*;", lb)
            or re.search(r"\bif\s*\(\s*!\s*\(\s*nb_wqkv\s*>=\s*(?:ba\.n_out|2\s*\*\s*v_heads)\s*\)\s*\)\s*(?:\{\s*)?return\s+false\s*;", lb)
        )
        if not has_ba_guard:
            errs.append(
                f"R01_GDN_MIXED2_192CTA_GRID_AND_GUARD: `{lname}` missing fail-closed `nb_wqkv < ba.n_out` "
                "guard (would silently skip beta_alpha rows when nb_wqkv < ba.n_out!)"
            )

    # --- R02 & R03: Kernels piggyback 1 beta_alpha row on `tid < 4` of CTAs `b64 < ba_n_out` ---
    for kname, is_r2 in (
        ("imma_mixed2_gdn_conv_gates_r1_kernel", False),
        ("imma_mixed2_gdn_conv_gates_r2_kernel", True),
    ):
        kf = extract_function(clean, kname)
        if not kf:
            errs.append(f"R02_GDN_MIXED2_BETA_ALPHA_PIGGYBACK_LAYOUT: missing kernel `{kname}`")
            continue
        kh = str(kf["header"])
        kb = str(kf["body"])
        if not is_inside_musa_guard(clean, int(kf["start"])):
            errs.append(f"R02_GDN_MIXED2_BETA_ALPHA_PIGGYBACK_LAYOUT: `{kname}` outside __MUSA_BUILD__")
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", kh):
            errs.append(f"R03_GDN_MIXED2_CONVERGENT_BARRIERS_AND_EXPF: `{kname}` must keep `__launch_bounds__(256, 4)`")
        if re.search(r"\batomic\w*\s*\(", kb):
            errs.append(f"R03_GDN_MIXED2_CONVERGENT_BARRIERS_AND_EXPF: `{kname}` forbids atomics")
        bad_arr = find_local_stack_arrays(kb)
        if bad_arr:
            errs.append(f"R03_GDN_MIXED2_CONVERGENT_BARRIERS_AND_EXPF: `{kname}` local stack array {bad_arr} risks LMEM")

        # Must NOT retain old dedicated `if (blk == 0)` beta_alpha branch or `b64 = blk - 1`
        if re.search(r"\bif\s*\(\s*(?:blk|b64)\s*==\s*0\s*\)", kb):
            errs.append(f"R02_GDN_MIXED2_BETA_ALPHA_PIGGYBACK_LAYOUT: `{kname}` still has legacy `if (blk == 0)` branch")
        if re.search(r"\b(?:blk|blockIdx\.x)\s*-\s*1\b", kb):
            errs.append(f"R02_GDN_MIXED2_BETA_ALPHA_PIGGYBACK_LAYOUT: `{kname}` still shifts `b64 = blk - 1` (off-by-1!)")

        # Must guard `b64 < ba_n_out` and `tid < 4`
        if not re.search(r"\b(?:b64|blk)\s*<\s*ba_n_out\b", kb):
            errs.append(f"R02_GDN_MIXED2_BETA_ALPHA_PIGGYBACK_LAYOUT: `{kname}` missing `b64 < ba_n_out` piggyback check")
        if not re.search(r"\btid\s*<\s*4\b", kb):
            errs.append(f"R02_GDN_MIXED2_BETA_ALPHA_PIGGYBACK_LAYOUT: `{kname}` missing `tid < 4` 4-lane piggyback check")

        # Contig64 U8 row offset for row `b64`: must multiply `b64` by 4 (or `<< 2`) and add `k4` / `tid`!
        has_ba_row_offset = bool(
            re.search(
                r"(?:\(\s*)?(?:size_t\s*\(\s*)?(?:b64|blk)\s*\)?\s*(?:\*\s*4u?|<<\s*2)\s*\)?\s*\+\s*(?:size_t\s*\(\s*)?(?:k4|tid)\b",
                kb,
            )
            or re.search(
                r"size_t\s*\(\s*(?:b64|blk)\s*(?:\*\s*4u?|<<\s*2)\s*\+\s*(?:k4|tid)\s*\)",
                kb,
            )
        )
        if not has_ba_row_offset:
            errs.append(
                f"R02_GDN_MIXED2_BETA_ALPHA_PIGGYBACK_LAYOUT: `{kname}` missing Contig64 U8 row offset "
                "`b64 * 4 + (k4|tid)` for piggybacked beta_alpha load!"
            )

        # Output write must index `beta_out[b64]` / `alpha_out[b64 - v_heads]` (not stale `r64`!)
        if re.search(r"\bbeta_out\s*\[\s*(?:v_heads\s*\+\s*)?r64\s*\]", kb):
            errs.append(f"R02_GDN_MIXED2_BETA_ALPHA_PIGGYBACK_LAYOUT: `{kname}` writes `beta_out[r64]` instead of `b64`!")
        if not re.search(r"\bbeta_out\s*\[\s*(?:b64|blk)\s*\]", kb):
            errs.append(f"R02_GDN_MIXED2_BETA_ALPHA_PIGGYBACK_LAYOUT: `{kname}` missing `beta_out[b64]` write")
        if not re.search(r"\b(?:b64|blk)\s*-\s*v_heads\b", kb):
            errs.append(f"R02_GDN_MIXED2_BETA_ALPHA_PIGGYBACK_LAYOUT: `{kname}` missing `b64 - v_heads` alpha index")

        # R02 (r2 specific): must process beta_alpha in 2 passes across the Pass 0 -> Pass 1 `sx` swap!
        if is_r2:
            # Find the convergent `sx[tid] = q0_hi` swap
            swap_m = re.search(r"\bsx\s*\[\s*tid\s*\]\s*=\s*q0_hi\s*;", kb)
            if not swap_m:
                errs.append(f"R02_GDN_MIXED2_BETA_ALPHA_PIGGYBACK_LAYOUT: `{kname}` missing `sx[tid] = q0_hi;` K-half swap")
            else:
                before_swap = kb[:swap_m.start()]
                after_swap = kb[swap_m.end():]
                # Both halves must accumulate `ba` (either 2 loops `kt < 16` & `kt < 32/k64`, or 1 unified 2-pass loop)
                ba_before = bool(re.search(r"\bba_base\b|\bba_wp\b|\bbap\b|\bw_ba\b", before_swap))
                ba_after = bool(re.search(r"\bba_wp\b|\bbap\b|\bw_ba\b|\bba_acc|\bbeta_out\b", after_swap))
                if not (ba_before and ba_after):
                    errs.append(
                        f"R02_GDN_MIXED2_BETA_ALPHA_PIGGYBACK_LAYOUT: `{kname}` must split beta_alpha "
                        "Pass 0 (K[0..1023]) BEFORE `sx[tid] = q0_hi` and Pass 1 (K[1024..2047]) AFTER swap!"
                    )
                # Ensure `beta_out` / `alpha_out` write happens strictly AFTER Pass 1 (after swap)
                if re.search(r"\bbeta_out\s*\[|\balpha_out\s*\[", before_swap):
                    errs.append(
                        f"R02_GDN_MIXED2_BETA_ALPHA_PIGGYBACK_LAYOUT: `{kname}` writes beta/alpha BEFORE Pass 1 K-half swap!"
                    )
            if "__popc" not in kb:
                errs.append(f"R03_GDN_MIXED2_CONVERGENT_BARRIERS_AND_EXPF: `{kname}` lost `__popc` snap_past slot indexing")

        # R03: Divergent __syncthreads() strictly forbidden inside b64 < ba_n_out, tid < 4, k4 == 0!
        div_errs = find_divergent_syncthreads(
            kb,
            (
                r"\b(?:b64|blk)\s*<\s*ba_n_out\b",
                r"\btid\s*<\s*4\b",
                r"\bk4\s*==\s*0\b",
                r"\btid\s*==\s*0\b",
                r"\bmr\s*<\s*wqkv_n_out\b",
            ),
        )
        for de in div_errs:
            errs.append(f"R03_GDN_MIXED2_CONVERGENT_BARRIERS_AND_EXPF: `{kname}` {de}")

        # R03: Active-lane shuffle mask safety inside `if (... tid < 4 ...)` (0xffffffffu inside tid<4 is UB on ITS!)
        for t4_blk, _, _ in extract_if_blocks(kb, r"\btid\s*<\s*4\b"):
            if re.search(r"__shfl_xor_sync\s*\(\s*0xffffffffu?\b", t4_blk, re.I):
                errs.append(
                    f"R03_GDN_MIXED2_CONVERGENT_BARRIERS_AND_EXPF: `{kname}` calls `__shfl_xor_sync(0xffffffffu, ...)` "
                    "inside `if (... tid < 4 ...)` — inactive lanes 4..31 cause ITS UB! Use mask `0xfu` (or hoist outside `tid < 4`)."
                )

        # R03: Exact expf/logf only, NO __expf, preserve overflow guard `> 20.0f` and exact `fmaf(..., __fmul_rn(...))`
        if re.search(r"\b__expf\s*\(", kb):
            errs.append(f"R03_GDN_MIXED2_CONVERGENT_BARRIERS_AND_EXPF: `{kname}` uses `__expf` (breaks 0-ULP parity; must use `expf`)")
        if "expf(" not in kb or "logf(" not in kb or "20.0f" not in kb:
            errs.append(f"R03_GDN_MIXED2_CONVERGENT_BARRIERS_AND_EXPF: `{kname}` missing exact `expf`/`logf`/`20.0f` softplus guard")
        if "__fmul_rn" not in kb or "fmaf(" not in kb:
            errs.append(f"R03_GDN_MIXED2_CONVERGENT_BARRIERS_AND_EXPF: `{kname}` missing exact `fmaf(..., __fmul_rn(...))` conv4")

        # R03: Symbolic SMEM <= 3,072 B
        helpers = ["inline_quant_fp32_2048_r2_half0"] if is_r2 else ["inline_quant_fp32_2048_to_sx"]
        raw_smem = parse_kernel_and_helper_shared_bytes(clean, kb, {}, helpers)
        if raw_smem + MP21_META_EST > MP21_3K_CLIFF_BYTES:
            errs.append(
                f"R03_GDN_MIXED2_CONVERGENT_BARRIERS_AND_EXPF: `{kname}` SMEM {raw_smem}+{MP21_META_EST} > {MP21_3K_CLIFF_BYTES} B"
            )

    return errs


def audit_group2_gr_r2_vgpr64(src: str) -> List[str]:
    """Audit R04 & R05 on `imma_gr_fused_norm_down_20x4x256_r2_kernel`."""
    clean = strip_cpp_comments(src)
    errs: List[str] = []
    kname = "imma_gr_fused_norm_down_20x4x256_r2_kernel"
    kf = extract_function(clean, kname)
    if not kf:
        return [f"R04_GR_R2_SMEM3K_0LMEM_AND_0ULP_INVARIANTS: missing `{kname}`"]

    kh = str(kf["header"])
    kb = str(kf["body"])
    helper = extract_function(clean, "imma_gr_down_project_r2") if "imma_gr_down_project_r2<" in kb else None
    projection = str(helper["body"]) if helper else kb
    if helper:
        kb += projection
    if not is_inside_musa_guard(clean, int(kf["start"])):
        errs.append(f"R04_GR_R2_SMEM3K_0LMEM_AND_0ULP_INVARIANTS: `{kname}` outside __MUSA_BUILD__")
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", kh):
        errs.append(f"R04_GR_R2_SMEM3K_0LMEM_AND_0ULP_INVARIANTS: `{kname}` must preserve `__launch_bounds__(256, 4)`")
    if re.search(r"\batomic\w*\s*\(", kb):
        errs.append(f"R04_GR_R2_SMEM3K_0LMEM_AND_0ULP_INVARIANTS: `{kname}` forbids atomics")
    bad_arr = find_local_stack_arrays(kb)
    if bad_arr:
        errs.append(f"R04_GR_R2_SMEM3K_0LMEM_AND_0ULP_INVARIANTS: `{kname}` local stack arrays {bad_arr} risk LMEM")

    # Include the 64-bit pointer fields and alignment of the projection descriptor.
    raw_smem, _ = RESOURCES.compute_static_smem_bytes(kb, {})
    if raw_smem + MP21_META_EST > MP21_3K_CLIFF_BYTES:
        errs.append(f"R04_GR_R2_SMEM3K_0LMEM_AND_0ULP_INVARIANTS: `{kname}` SMEM {raw_smem}+{MP21_META_EST} > {MP21_3K_CLIFF_BYTES} B")
    if raw_smem > 2240:
        errs.append(f"R04_GR_R2_SMEM3K_0LMEM_AND_0ULP_INVARIANTS: `{kname}` raw SMEM {raw_smem} B exceeds GR budget (2240 B)")

    # 16-warp RMSNorm tree, exact expf (no __expf), CF-03 gr_xn before w_smooth
    if "s_wrms[8 + (tid >> 5)] = ss1;" not in kb:
        errs.append(f"R04_GR_R2_SMEM3K_0LMEM_AND_0ULP_INVARIANTS: `{kname}` broke 16-warp RMSNorm tree (`s_wrms[8 + (tid >> 5)] = ss1;`)")
    if re.search(r"\b__expf\s*\(", kb):
        errs.append(f"R04_GR_R2_SMEM3K_0LMEM_AND_0ULP_INVARIANTS: `{kname}` uses `__expf` (breaks 0-ULP parity)")
    m_grxn = re.search(r"\bgr_xn\s*\+", kb)
    m_smth = re.search(r"\bimma_apply_smooth_f4\s*\(", kb)
    if not m_grxn or not m_smth or m_grxn.start() > m_smth.start():
        errs.append(f"R04_GR_R2_SMEM3K_0LMEM_AND_0ULP_INVARIANTS: `{kname}` violates CF-03 (`gr_xn` must be written strictly BEFORE `imma_apply_smooth_f4`)")

    # --- R05: VGPR trim measures + zero WAR / convergent Pass 0->1 swap ---
    # 1. Epilogue (`if (tid < 16)`) must NOT hold live cross-K-loop `row_base`/`ks`/`sub_g`/`m_rows`
    #    unless either (a) parked in retired `s_wrms[4..7]` OR (b) recomputed inside `if (tid < 16)` from blockIdx!
    ep_blks = extract_if_blocks(kb, r"\btid\s*<\s*16\b")
    if not ep_blks:
        errs.append(f"R05_GR_R2_VGPR_TRIM_AND_WAR_SAFETY: `{kname}` missing `if (tid < 16)` epilogue")
    else:
        ep_blk, ep_start, _ = ep_blks[-1]
        parked_meta = bool(
            re.search(r"s_wrms\s*\)\s*\[\s*4\s*\]", ep_blk)
            and re.search(r"s_wrms\s*\)\s*\[\s*5\s*\]", ep_blk)
            and re.search(r"s_wrms\s*\)\s*\[\s*6\s*\]", ep_blk)
        )
        recomputed_meta = bool(
            re.search(r"\bblockIdx\.z\b", ep_blk)
            and re.search(r"\bblockIdx\.y\b", ep_blk)
            and re.search(r"\bblockIdx\.x\b", ep_blk)
        )
        # Fixed two-row projection has no row_base/m_rows; the two tile indices
        # live in the CTA descriptor instead of aliasing the RMS scratch.
        fixed_meta = helper and all(re.search(rf"\bs_ep\s*\[\s*{i}\s*\]", ep_blk) for i in (4, 5))
        if not (parked_meta or recomputed_meta or fixed_meta):
            errs.append(
                f"R05_GR_R2_VGPR_TRIM_AND_WAR_SAFETY: `{kname}` epilogue still keeps `row_base`/`m_rows`/`ks`/`sub_g` "
                "live across the K-loop (must park in retired `s_wrms[4..7]` or rematerialize from `blockIdx` inside `if (tid < 16)`!)"
            )
        # If parked in s_wrms[4..7], verify write happens under `if (tid == 0)` strictly AFTER a `__syncthreads()`
        # following `quant_row` and strictly BEFORE a `__syncthreads()` preceding K-loop/epilogue!
        if parked_meta:
            m_park = re.search(r"s_wrms\s*\)\s*\[\s*4\s*\]\s*=", kb[:ep_start])
            m_q1 = re.search(r"\bquant_row\s*\(", kb)
            if not m_park:
                errs.append(f"R05_GR_R2_VGPR_TRIM_AND_WAR_SAFETY: `{kname}` reads `s_wrms[4]` in epilogue without parking it!")
            else:
                # Must NOT touch s_wrms[8..15] or store thread-private q0_hi/q1_hi into s_wrms
                park_ctx = kb[max(0, m_park.start() - 200):min(len(kb), m_park.end() + 260)]
                if re.search(r"s_wrms\s*\)\s*\[\s*(?:[89]|1\d)\s*\]\s*=", park_ctx):
                    errs.append(f"R05_GR_R2_VGPR_TRIM_AND_WAR_SAFETY: `{kname}` overwrites `s_wrms[8..15]`!")
                if re.search(r"s_wrms[^\n;]*=\s*q[01]_hi\b", park_ctx):
                    errs.append(f"R05_GR_R2_VGPR_TRIM_AND_WAR_SAFETY: `{kname}` illegally stores thread-private `q0_hi/q1_hi` into 16-float `s_wrms`!")
                # Must have a RAW `__syncthreads()` between parking `s_wrms[4..7]` and K-loop/epilogue
                if "__syncthreads" not in kb[m_park.end():ep_start]:
                    errs.append(f"R05_GR_R2_VGPR_TRIM_AND_WAR_SAFETY: `{kname}` missing RAW `__syncthreads()` after parking `s_wrms[4..7]`")
                # Must have a WAR `__syncthreads()` between last `quant_row` call and `s_wrms[4]` parking
                last_qr = list(re.finditer(r"\bquant_row\s*\(", kb[:m_park.start()]))
                if last_qr:
                    # quant_row itself ends with imma_block_sum_u_256_shfl (which contains >=1 barrier after s_wrms read),
                    # OR explicit __syncthreads() between quant_row and parking. Verify quant_row actually runs imma_block_sum_u_256_shfl.
                    if "imma_block_sum_u_256_shfl" not in kb[:m_park.start()]:
                        errs.append(f"R05_GR_R2_VGPR_TRIM_AND_WAR_SAFETY: `{kname}` WAR hazard on `s_wrms` before parking")
                if m_q1 and m_park.start() < m_q1.start():
                    errs.append(f"R05_GR_R2_VGPR_TRIM_AND_WAR_SAFETY: `{kname}` parks `s_wrms[4..7]` BEFORE `quant_row`!")

    # 2. Inner K-loop VGPR trim: must have `#pragma unroll 1` AND break LLVM SMEM GVN / advance `wp` in-place
    #    (at least one of: `asm volatile("" ::: "memory")` inside K-loop, or `wp +=` in-place advance)
    if_is_u4 = extract_if_else_branches(projection, r"\bIS_U4\b")
    if not if_is_u4 or if_is_u4[1] is None:
        errs.append(f"R05_GR_R2_VGPR_TRIM_AND_WAR_SAFETY: `{kname}` missing `if constexpr (IS_U4) ... else ...` K-loops")
    else:
        u4_blk, u8_blk, _, _ = if_is_u4
        # The factored implementation shares both passes and the swap; only
        # the per-word dot is inside the U4/U8 specialization.
        passes = (("shared", projection),) if helper else (("IS_U4=true", u4_blk), ("IS_U4=false", u8_blk))
        for tag, blk in passes:
            if "#pragma unroll 1" not in blk:
                errs.append(f"R05_GR_R2_VGPR_TRIM_AND_WAR_SAFETY: `{kname}` ({tag}) missing `#pragma unroll 1`")
            has_kloop_trim = bool(
                re.search(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)', blk)
                or re.search(r"\bwp\s*\+=", blk)
            )
            if not has_kloop_trim:
                errs.append(
                    f"R05_GR_R2_VGPR_TRIM_AND_WAR_SAFETY: `{kname}` ({tag}) missing K-loop VGPR trim "
                    '(`wp +=` in-place advance or `asm volatile("" ::: "memory")` GVN break to cross <=64 VGPR cliff!)'
                )
            # Convergent Pass 0 -> Pass 1 swap must NOT sit inside `if (k_sub < k_half)`
            for div_e in find_divergent_syncthreads(blk, (r"\bk_sub\s*<\s*(?:k_half|kHalf)\b",)):
                errs.append(f"R05_GR_R2_VGPR_TRIM_AND_WAR_SAFETY: `{kname}` ({tag}) {div_e}")
            # Must still have both WAR and RAW `__syncthreads()` around `sm.sx[tid] = q0_hi;`
            m_sw = re.search(r"\bsm\.sx\s*\[\s*tid\s*\]\s*=\s*q0_hi\s*;", blk)
            if not m_sw:
                errs.append(f"R05_GR_R2_VGPR_TRIM_AND_WAR_SAFETY: `{kname}` ({tag}) missing Pass 0->1 `sm.sx[tid] = q0_hi;` swap")
            else:
                if "__syncthreads" not in blk[:m_sw.start()] or "__syncthreads" not in blk[m_sw.end():]:
                    errs.append(f"R05_GR_R2_VGPR_TRIM_AND_WAR_SAFETY: `{kname}` ({tag}) missing WAR or RAW `__syncthreads()` around `q0_hi` swap")

    return errs


def audit_group3_router_shgate_r4_3kb(src: str) -> List[str]:
    """Audit R06, R07, R08 on `imma_u8_router_shgate_inline_rN_kernel`."""
    clean = strip_cpp_comments(src)
    errs: List[str] = []
    kname = "imma_u8_router_shgate_inline_rN_kernel"
    kf = extract_function(clean, kname)
    if not kf:
        return [f"R06_ROUTER_SHGATE_R4_SMEM3K_CLIFF: missing `{kname}`"]

    kh = str(kf["header"])
    kb = str(kf["body"])
    if not is_inside_musa_guard(clean, int(kf["start"])):
        errs.append(f"R06_ROUTER_SHGATE_R4_SMEM3K_CLIFF: `{kname}` outside __MUSA_BUILD__")
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", kh):
        errs.append(f"R06_ROUTER_SHGATE_R4_SMEM3K_CLIFF: `{kname}` must keep `__launch_bounds__(256, 4)`")
    if re.search(r"\batomic\w*\s*\(", kb):
        errs.append(f"R06_ROUTER_SHGATE_R4_SMEM3K_CLIFF: `{kname}` forbids atomics")
    bad_arr = find_local_stack_arrays(kb)
    if bad_arr:
        errs.append(f"R06_ROUTER_SHGATE_R4_SMEM3K_CLIFF: `{kname}` local stack array {bad_arr} risks LMEM")

    # --- R06: Unified `sx[512]` & SMEM <= 3,072 B for BOTH R==2 and R==4 ---
    if re.search(r"\buint32_t\s+sx\s*\[\s*(?:\(\s*R\s*==\s*2\s*\)\s*\?|R\s*\*\s*512|2048)", kb):
        errs.append(f"R06_ROUTER_SHGATE_R4_SMEM3K_CLIFF: `{kname}` still allocates `sx[R * 512]` (> 8 KiB for R==4!)")
    if not re.search(r"\buint32_t\s+sx\s*\[\s*512\s*\]\s*;", kb):
        errs.append(f"R06_ROUTER_SHGATE_R4_SMEM3K_CLIFF: `{kname}` must unify `uint32_t sx[512];` inside `sm` union")

    if "inline_quant_fp32_2048_rN_to_sx" in kb:
        errs.append(f"R06_ROUTER_SHGATE_R4_SMEM3K_CLIFF: `{kname}` still calls `inline_quant_fp32_2048_rN_to_sx` (requires 8 KiB sx!)")
    # Extract the exact 8 quarter-register argument names bound by `inline_quant_fp32_2048_r4_qtr0(...)`
    # Signature: (x, rows, sx, xsc0, xsu0, qa0, qb0, xsc1, xsu1, qa1, qb1, xsc2, xsu2, qa2, qb2, xsc3, xsu3, qa3, qb3)
    m_qtr = re.search(r"\binline_quant_fp32_2048_r4_qtr0\s*\(([^;{}]*?)\)\s*;", kb)
    qtr_vars: Optional[Tuple[str, ...]] = None
    if not m_qtr:
        errs.append(f"R06_ROUTER_SHGATE_R4_SMEM3K_CLIFF: `{kname}` must call `inline_quant_fp32_2048_r4_qtr0` for R==4")
    else:
        qtr_args = [a.strip() for a in m_qtr.group(1).split(",")]
        if len(qtr_args) != 19:
            errs.append(
                f"R06_ROUTER_SHGATE_R4_SMEM3K_CLIFF: `{kname}` passes {len(qtr_args)} args to "
                "`inline_quant_fp32_2048_r4_qtr0` (expected 19)"
            )
        else:
            qtr_vars = tuple(qtr_args[i] for i in (5, 6, 9, 10, 13, 14, 17, 18))
            if any(not re.fullmatch(r"[A-Za-z_]\w*", v) for v in qtr_vars) or len(set(qtr_vars)) != 8:
                errs.append(
                    f"R06_ROUTER_SHGATE_R4_SMEM3K_CLIFF: `{kname}` quarter-register args {qtr_vars} "
                    "must be 8 distinct scalar variables"
                )

    for r_val, helpers in (
        (2, ("inline_quant_fp32_2048_r2_half0",)),
        (4, ("inline_quant_fp32_2048_r4_qtr0",)),
    ):
        try:
            raw_smem = parse_kernel_and_helper_shared_bytes(clean, kb, {"R": r_val}, helpers)
        except ValueError as exc:
            errs.append(f"R06_ROUTER_SHGATE_R4_SMEM3K_CLIFF: `{kname}` (R={r_val}) SMEM parse error: {exc}")
            continue
        if raw_smem + MP21_META_EST > MP21_3K_CLIFF_BYTES:
            errs.append(
                f"R06_ROUTER_SHGATE_R4_SMEM3K_CLIFF: `{kname}` (R={r_val}) SMEM "
                f"{raw_smem}+{MP21_META_EST} > {MP21_3K_CLIFF_BYTES} B!"
            )

    # --- R07: `blk == 0 && xn_u32_out` MUST write ALL 4 quarters (Q0..Q3 = full 2048 dims) for R==4 ---
    xn_blks = extract_if_blocks(kb, r"\bblk\s*==\s*0\s*&&\s*xn_u32_out\b")
    if not xn_blks:
        errs.append(f"R07_ROUTER_SHGATE_R4_XN_U32_OUT_FULL_2048: `{kname}` missing `if (blk == 0 && xn_u32_out)` writeback")
    else:
        # Combine all `blk == 0 && xn_u32_out` blocks (supports either single direct register dump OR per-pass dump)
        xn_all = "\n".join(b for b, _, _ in xn_blks)
        # Must NOT index `sm.sx[512 + ...]` / `sm.sx[1024 + ...]` / `sm.sx[1536 + ...]` (OOB on sx[512]!)
        if re.search(r"\bsm\.sx\s*\[\s*(?:512|768|1024|1280|1536|1792)\s*\+", xn_all):
            errs.append(
                f"R07_ROUTER_SHGATE_R4_XN_U32_OUT_FULL_2048: `{kname}` reads `sm.sx[512+|1024+|1536+]` "
                "inside `xn_u32_out` writeback (OOB on `sx[512]`!)"
            )

        # Verify all 4 quarters for rows 0..3 are actually written in R==4:
        # Style A (direct register writeback after r4_qtr0): references all 8 bound quarter vars from r4_qtr0
        #   (whether named `q_a0/q_a1` or reusing `q0_hi/q1_hi`) with `tid < 128` + `else` and 512-word row stride.
        # Style B (4-pass loop writeback): inside 4-pass loop writes `xn_u32_out[... p * 128 ...]` for all 4 passes `p=0..3`.
        all_8_in_xn = bool(qtr_vars) and all(re.search(rf"\b{re.escape(v)}\b", xn_all) for v in qtr_vars)
        has_dst_lambda_stride = bool(
            re.search(r"\bdst\s*\[\s*256\s*\+\s*tid\s*\]", xn_all)
            and re.search(r"\bdst\s*\[\s*tid\s*\]", xn_all)
            and re.search(r"(?:size_t\s*\(\s*\w+\s*\)|\b\w+)\s*\*\s*512u?", xn_all)
        )
        style_a = bool(
            all_8_in_xn
            and re.search(r"\btid\s*<\s*128\b", xn_all)
            and (
                (re.search(r"256\s*\+\s*tid", xn_all) and re.search(r"(?:768|512\s*\+\s*256)\s*\+\s*tid", xn_all)
                 and re.search(r"(?:1280|1024\s*\+\s*256)\s*\+\s*tid", xn_all)
                 and re.search(r"(?:1792|1536\s*\+\s*256)\s*\+\s*tid", xn_all))
                or re.search(r"\*\s*512u?\s*\+\s*256u?\s*\+\s*(?:size_t\s*\(\s*)?tid\b", xn_all)
                or has_dst_lambda_stride
            )
        )
        style_b = bool(
            re.search(r"\bxn_u32_out\s*\[[^\]]*\*\s*128u?\b", xn_all)
            and re.search(r"\btid\s*<\s*128\b", xn_all)
            and len(xn_blks) >= 2
        ) or bool(
            # Single `if (blk == 0 && xn_u32_out)` inside `for (int p = 0; p < 4; ++p)` loop
            re.search(r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*4\b[\s\S]*?\bif\s*\(\s*blk\s*==\s*0\s*&&\s*xn_u32_out\b[\s\S]*?\*\s*128", kb)
        )
        if not (style_a or style_b):
            errs.append(
                f"R07_ROUTER_SHGATE_R4_XN_U32_OUT_FULL_2048: `{kname}` (R==4) does NOT write all 4 K-Quarters "
                "(Q0..Q3 = full 2048 dims across rows 0..3) to `xn_u32_out`!"
            )

        # Must guard tail rows (`1 < rows`, `2 < rows`, `3 < rows` or `ri < rows`) so rows==3 never clobbers xn_sc_out!
        has_tail_row_guards = bool(
            (re.search(r"\b1\s*<\s*rows\b|\brows\s*>\s*1\b", xn_all)
             and re.search(r"\b2\s*<\s*rows\b|\brows\s*>\s*2\b", xn_all)
             and re.search(r"\b3\s*<\s*rows\b|\brows\s*>\s*3\b", xn_all))
            or re.search(r"\b(?:ri|r)\s*<\s*rows\b", xn_all)
        )
        if not has_tail_row_guards:
            errs.append(
                f"R07_ROUTER_SHGATE_R4_XN_U32_OUT_FULL_2048: `{kname}` missing per-row `< rows` guards in `xn_u32_out` "
                "(rows==3 would overwrite adjacent `xn_sc_out`!)"
            )

        # Verify xn_sc_out and xn_su_out writes are still present for rows 0..3
        if "xn_sc_out" not in xn_all or "xn_su_out" not in xn_all:
            errs.append(f"R07_ROUTER_SHGATE_R4_XN_U32_OUT_FULL_2048: `{kname}` missing `xn_sc_out`/`xn_su_out` writes")

    # --- R08: R==4 4-Pass SK8 loop uses 128-word row stride, convergent quarter swap, no OOB sm.sx ---
    # Locate SK8 compute region (between `const uint4* wp = w64` and `acc0 += __shfl_xor_sync`)
    m_wp = re.search(r"\bconst\s+uint4\s*\*\s*wp\s*=\s*w64\b", kb)
    m_shfl = re.search(r"\bacc0\s*\+=\s*__shfl_xor_sync\b", kb)
    if not m_wp or not m_shfl or m_wp.start() >= m_shfl.start():
        errs.append(f"R08_ROUTER_SHGATE_R4_4PASS_SK8_CONVERGENT: `{kname}` cannot locate SK8 compute loop")
    else:
        sk8 = kb[m_wp.start():m_shfl.start()]
        # Must NOT reference legacy `sm.sx + 1024` or `sm.sx + 1536` or `sm.sx + 512` (OOB on sx[512]!)
        if re.search(r"\bsm\.sx\s*\+\s*(?:\([^)]*512[^)]*\)|512|1024|1536)\b", sk8):
            errs.append(
                f"R08_ROUTER_SHGATE_R4_4PASS_SK8_CONVERGENT: `{kname}` SK8 loop still indexes `sm.sx + 512/1024/1536` "
                "(OOB on `sx[512]`! Must use 128-word row stride: 0 / 128 / 256 / 384)"
            )
        # Must use 128 / 256 / 384 row strides for R==4
        if not (
            re.search(r"\b128\b", sk8)
            and re.search(r"\b256\b", sk8)
            and re.search(r"\b384\b", sk8)
        ):
            errs.append(
                f"R08_ROUTER_SHGATE_R4_4PASS_SK8_CONVERGENT: `{kname}` SK8 loop missing 4-Pass K-Quarter "
                "row strides (0, 128, 256, 384) for R==4"
            )
        # Must swap ALL 8 bound quarter variables (qa0..3 for Q1/Q2 and qb0..3 for Q3) inside SK8 loop!
        if qtr_vars:
            missing_swap = [v for v in qtr_vars if not re.search(rf"\b{re.escape(v)}\b", sk8)]
            if missing_swap:
                errs.append(
                    f"R08_ROUTER_SHGATE_R4_4PASS_SK8_CONVERGENT: `{kname}` SK8 loop missing quarter swap "
                    f"for bound variable(s): {missing_swap}"
                )
        # Divergent barriers forbidden inside SK8 loop!
        # NOTE: `if (kt == k_sub + 8)` in R==2 is CONVERGENT (all 256 threads hit iter 1 simultaneously),
        # whereas `k_sub < ...` / `k_sub == 0` / `tid < 128` / `tid >= 128` are DIVERGENT!
        for div_e in find_divergent_syncthreads(
            sk8,
            (
                r"\btid\s*<\s*128\b",
                r"\btid\s*>=\s*128\b",
                r"\bblk\s*==\s*0\b",
                r"\bk_sub\s*(?:<|>|<=|>=|==\s*\d|!=\s*\d)",
                r"\brows\b",
            ),
        ):
            errs.append(f"R08_ROUTER_SHGATE_R4_4PASS_SK8_CONVERGENT: `{kname}` SK8 loop {div_e}")
        # Must keep `#pragma unroll 1` and >=2 `__syncthreads()` around quarter swaps
        if "#pragma unroll 1" not in sk8:
            errs.append(f"R08_ROUTER_SHGATE_R4_4PASS_SK8_CONVERGENT: `{kname}` SK8 loop missing `#pragma unroll 1`")
        if sk8.count("__syncthreads") < 2:
            errs.append(f"R08_ROUTER_SHGATE_R4_4PASS_SK8_CONVERGENT: `{kname}` SK8 loop missing WAR+RAW `__syncthreads()` around quarter swaps")

    # Must still preserve convergent `sm.sx -> sm.sr` WAR barrier and `SHGATE_BF16` branch
    if "SHGATE_BF16" not in kb or "sm.sr[" not in kb:
        errs.append(f"R08_ROUTER_SHGATE_R4_4PASS_SK8_CONVERGENT: `{kname}` damaged `SHGATE_BF16` or `sm.sr` reduction")

    return errs


def audit_all(src: str) -> List[str]:
    return (
        audit_group1_gdn_mixed2_192cta(src)
        + audit_group2_gr_r2_vgpr64(src)
        + audit_group3_router_shgate_r4_3kb(src)
    )


# =============================================================================
# 3. Exact IEEE-754 float32 / uint32 0-ULP Mathematical Oracles & CCT Tables
# =============================================================================

_F32_MAX = 3.4028234663852886e38


def f32(x: float) -> float:
    xf = float(x)
    if math.isnan(xf):
        return float("nan")
    if math.isinf(xf) or abs(xf) > _F32_MAX:
        return math.copysign(float("inf"), xf)
    return struct.unpack("<f", struct.pack("<f", xf))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def f32_fma(a: float, b: float, c: float) -> float:
    # IEEE-754 fused multiply-add rounded once to binary32
    return f32(math.fma(f32(a), f32(b), f32(c)) if hasattr(math, "fma") else (float(f32(a)) * float(f32(b)) + float(f32(c))))


def f32_exp(x: float) -> float:
    xf = f32(x)
    if math.isnan(xf):
        return float("nan")
    if xf > 88.72283935546875:
        return float("inf")
    if xf < -104.0:
        return 0.0
    return f32(math.exp(xf))


def f32_log(x: float) -> float:
    return f32(math.log(f32(x)))


def f32_rsqrt(x: float) -> float:
    return f32(1.0 / math.sqrt(f32(x)))


def u32(x: int) -> int:
    return x & 0xFFFFFFFF


def i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def dp4a_u8(a: int, b: int, acc: int) -> int:
    s = acc
    for sh in (0, 8, 16, 24):
        s += ((a >> sh) & 0xFF) * ((b >> sh) & 0xFF)
    return u32(s)


def round_to_even_int(x: float) -> int:
    return int(round(f32(x)))


def quant_row_2048(x_row: Sequence[float]) -> Tuple[List[int], float, int]:
    """Exact bit-identical Python replica of `pack4_u8_from_f4` over 2048 floats -> 512 uint32 words."""
    assert len(x_row) == 2048
    amax = f32(0.0)
    for v in x_row:
        av = f32(abs(f32(v)))
        if av > amax:
            amax = av
    xsc = f32_mul(amax, f32(1.0 / 127.0)) if amax > 0.0 else f32(0.0)
    inv = f32(f32(127.0) / amax) if amax > 0.0 else f32(0.0)
    words: List[int] = [0] * 512
    xsu = 0
    if amax > 0.0:
        for w_i in range(512):
            base = w_i * 4
            a = max(-127, min(127, round_to_even_int(f32_mul(x_row[base + 0], inv)))) + 128
            b = max(-127, min(127, round_to_even_int(f32_mul(x_row[base + 1], inv)))) + 128
            c = max(-127, min(127, round_to_even_int(f32_mul(x_row[base + 2], inv)))) + 128
            d = max(-127, min(127, round_to_even_int(f32_mul(x_row[base + 3], inv)))) + 128
            xsu = u32(xsu + a + b + c + d)
            words[w_i] = a | (b << 8) | (c << 16) | (d << 24)
    else:
        for w_i in range(512):
            words[w_i] = 0x80808080
        xsu = 2048 * 128
    return words, xsc, xsu


def pack_u8_contig64_weights(w_rows: Sequence[Sequence[int]]) -> Tuple[List[Tuple[int, int, int, int]], List[int]]:
    """Pack [n_out, 2048] uint8 weights (already offset +128) into exact Contig64 U8 uint4 tiles.

    Layout for 1 b64 block (64 rows x 2048 cols = 32 k64 tiles x 256 threads x uint4):
      index = b64 * 32 * 256 + kt * 256 + r64 * 4 + k4
      uint4.{x,y,z,w} holds K words at kt*16 + k4 + {0, 4, 8, 12}.
    """
    n_out = len(w_rows)
    assert n_out % 64 == 0
    nb = n_out // 64
    tiles: List[Tuple[int, int, int, int]] = [(0, 0, 0, 0)] * (nb * 32 * 256)
    wsums: List[int] = [0] * n_out
    for r in range(n_out):
        row = w_rows[r]
        wsums[r] = u32(sum(row))
        b64 = r // 64
        r64 = r % 64
        for kt in range(32):
            for k4 in range(4):
                w4 = []
                for j in (0, 4, 8, 12):
                    w_idx = kt * 16 + k4 + j
                    c0 = row[w_idx * 4 + 0]
                    c1 = row[w_idx * 4 + 1]
                    c2 = row[w_idx * 4 + 2]
                    c3 = row[w_idx * 4 + 3]
                    w4.append(c0 | (c1 << 8) | (c2 << 16) | (c3 << 24))
                tiles[(b64 * 32 + kt) * 256 + r64 * 4 + k4] = (w4[0], w4[1], w4[2], w4[3])
    return tiles, wsums


def _gdn_ba_epilogue(
    acc: int, wsu: int, xsu: int, ws: float, xsc: float,
    row_id: int, v_heads: int, dt: Sequence[float], a: Sequence[float],
    bug_fast_expf: bool = False,
) -> Tuple[str, int, float]:
    sd = i32(u32(acc - u32((wsu + xsu) << 7) + 2048 * 16384))
    val = f32_mul(f32(sd), f32_mul(ws, xsc))
    def _exp(z: float) -> float:
        e = f32_exp(z)
        if bug_fast_expf:
            # Perturb by 2 ULPs to simulate __expf SFU divergence
            bits = f32_bits(e)
            return struct.unpack("<f", struct.pack("<I", bits ^ 2))[0]
        return e
    if row_id < v_heads:
        out = f32(f32(1.0) / f32_add(f32(1.0), _exp(f32(-val))))
        return ("beta", row_id, out)
    i = row_id - v_heads
    g = f32_add(val, f32(dt[i]))
    sp = g if g > f32(20.0) else f32_log(f32_add(f32(1.0), _exp(g)))
    out = _exp(f32_mul(sp, f32(a[i])))
    return ("alpha", i, out)


def sim_gdn_mixed2_beta_alpha_ref(
    x_rows: Sequence[Sequence[float]],
    ba_tiles: Sequence[Tuple[int, int, int, int]],
    ba_scales: Sequence[float],
    ba_wsums: Sequence[int],
    ba_os: float,
    v_heads: int,
    dt: Sequence[float],
    a: Sequence[float],
) -> Tuple[List[float], List[float]]:
    """Reference 193-CTA `blk == 0` beta_alpha computation (rows in {1, 2})."""
    R = len(x_rows)
    ba_n_out = 2 * v_heads
    qs = [quant_row_2048(r) for r in x_rows]
    beta = [f32(0.0)] * (R * v_heads)
    alpha = [f32(0.0)] * (R * v_heads)
    for r64 in range(ba_n_out):
        accs = [[0] * 4 for _ in range(R)]
        for kt in range(32):
            for k4 in range(4):
                w = ba_tiles[kt * 256 + r64 * 4 + k4]
                for ri in range(R):
                    sx = qs[ri][0]
                    ko = kt * 16 + k4
                    a_v = accs[ri][k4]
                    a_v = dp4a_u8(w[0], sx[ko + 0], a_v)
                    a_v = dp4a_u8(w[1], sx[ko + 4], a_v)
                    a_v = dp4a_u8(w[2], sx[ko + 8], a_v)
                    a_v = dp4a_u8(w[3], sx[ko + 12], a_v)
                    accs[ri][k4] = a_v
        for ri in range(R):
            # 4-lane shfl_xor(1), shfl_xor(2)
            t01 = u32(accs[ri][0] + accs[ri][1])
            t23 = u32(accs[ri][2] + accs[ri][3])
            tot = u32(t01 + t23)
            ws = f32_mul(ba_scales[r64], ba_os)
            kind, idx, val = _gdn_ba_epilogue(tot, ba_wsums[r64], qs[ri][2], ws, qs[ri][1], r64, v_heads, dt, a)
            if kind == "beta":
                beta[ri * v_heads + idx] = val
            else:
                alpha[ri * v_heads + idx] = val
    return beta, alpha


def sim_gdn_mixed2_beta_alpha_192cta(
    x_rows: Sequence[Sequence[float]],
    nb_wqkv: int,
    ba_tiles: Sequence[Tuple[int, int, int, int]],
    ba_scales: Sequence[float],
    ba_wsums: Sequence[int],
    ba_os: float,
    v_heads: int,
    dt: Sequence[float],
    a: Sequence[float],
    *,
    defect: str = "none",
) -> Tuple[bool, List[float], List[float]]:
    """Exact 192-CTA piggyback simulation with explicit defect injectors for falsification."""
    R = len(x_rows)
    ba_n_out = 2 * v_heads
    if defect != "unguarded_small_nb" and nb_wqkv < ba_n_out:
        return False, [], []

    qs = [quant_row_2048(r) for r in x_rows]
    # Sentinel NaN to prove uninitialized rows fail loudly!
    beta = [float("nan")] * (R * v_heads)
    alpha = [float("nan")] * (R * v_heads)

    for b64 in range(nb_wqkv):
        if b64 >= ba_n_out:
            continue
        # Prepare sx[512] identically to kernel (R==1: full 512 words; R==2: Pass 0 = [0..255]/[256..511], Pass 1 = hi)
        if R == 1:
            sx = list(qs[0][0])
            q_hi = None
        else:
            sx = list(qs[0][0][:256]) + list(qs[1][0][:256])
            q_hi = list(qs[0][0][256:]) + list(qs[1][0][256:])

        accs = [[0] * 4 for _ in range(R)]
        # Pass 0 (R==1: all 32 tiles; R==2: tiles 0..15)
        k_mid = 32 if R == 1 else 16
        for kt in range(k_mid):
            for k4 in range(4):
                if defect == "tid_zero_collapse":
                    t_idx = kt * 256 + k4
                elif defect == "wrong_row_stride_64":
                    t_idx = (kt * 256 + b64 * 64 + k4) % len(ba_tiles)
                else:
                    t_idx = kt * 256 + b64 * 4 + k4
                w = ba_tiles[t_idx]
                ko = kt * 16 + k4
                for ri in range(R):
                    base_off = ri * 256 + ko
                    a_v = accs[ri][k4]
                    a_v = dp4a_u8(w[0], sx[base_off + 0], a_v)
                    a_v = dp4a_u8(w[1], sx[base_off + 4], a_v)
                    a_v = dp4a_u8(w[2], sx[base_off + 8], a_v)
                    a_v = dp4a_u8(w[3], sx[base_off + 12], a_v)
                    accs[ri][k4] = a_v

        if R == 2:
            if defect != "pass1_before_swap":
                sx = q_hi
            for kt in range(16, 32):
                for k4 in range(4):
                    if defect == "tid_zero_collapse":
                        t_idx = kt * 256 + k4
                    elif defect == "wrong_row_stride_64":
                        t_idx = (kt * 256 + b64 * 64 + k4) % len(ba_tiles)
                    else:
                        t_idx = kt * 256 + b64 * 4 + k4
                    w = ba_tiles[t_idx]
                    ko = (kt - 16) * 16 + k4
                    for ri in range(R):
                        base_off = ri * 256 + ko
                        a_v = accs[ri][k4]
                        a_v = dp4a_u8(w[0], sx[base_off + 0], a_v)
                        a_v = dp4a_u8(w[1], sx[base_off + 4], a_v)
                        a_v = dp4a_u8(w[2], sx[base_off + 8], a_v)
                        a_v = dp4a_u8(w[3], sx[base_off + 12], a_v)
                        accs[ri][k4] = a_v

        for ri in range(R):
            tot = u32(u32(accs[ri][0] + accs[ri][1]) + u32(accs[ri][2] + accs[ri][3]))
            ws = f32_mul(ba_scales[b64], ba_os)
            kind, idx, val = _gdn_ba_epilogue(
                tot, ba_wsums[b64], qs[ri][2], ws, qs[ri][1],
                b64, v_heads, dt, a, bug_fast_expf=(defect == "fast_expf"),
            )
            if kind == "beta":
                beta[ri * v_heads + idx] = val
            else:
                alpha[ri * v_heads + idx] = val

    return True, beta, alpha


def sim_gr_r2_kernel(
    r_io: Sequence[Sequence[float]],
    block_out: Sequence[Sequence[float]],
    prev_inj: Sequence[float],
    w_norm: Sequence[float],
    w_smooth: Optional[Sequence[float]],
    w_u8_tiles: Sequence[Tuple[int, int, int, int]],
    rows: int,
    ks: int,
    sub_g: int,
    write_prev: bool,
    eps: float,
    *,
    defect: str = "none",
) -> Tuple[List[List[float]], List[List[float]]]:
    """Simulate `imma_gr_fused_norm_down_20x4x256_r2_kernel` (U8 path) for rows in 1..4."""
    b64 = sub_g >> 2
    sub = sub_g & 3
    gr_xn_out: List[List[float]] = []
    partials_out: List[List[float]] = []

    for row_base in range(0, rows, 2):
        m_rows = 2 if (row_base + 1 < rows) else 1
        s_wrms = [f32(0.0)] * 16
        q_lo = [[0x80808080] * 256, [0x80808080] * 256]
        q_hi = [[0x80808080] * 256, [0x80808080] * 256]
        xsc = [f32(0.0), f32(0.0)]
        xsu = [0, 0]

        for ri in range(m_rows):
            r_idx = row_base + ri
            c = [f32(v) for v in r_io[r_idx]]
            if write_prev:
                gw = f32_mul(f32(2.0), f32(f32(1.0) / f32_add(f32(1.0), f32_exp(f32_mul(f32(-prev_inj[r_idx]), f32(0.25))))))
                for i in range(2048):
                    c[i] = f32_fma(block_out[r_idx][i], gw, c[i])

            # 16-warp RMSNorm tree: warps 0..7 sum c0 (0..1023), warps 8..15 sum c1 (1024..2047)
            for w_id in range(8):
                s0 = f32(0.0)
                s1 = f32(0.0)
                for lane in range(32):
                    tid = w_id * 32 + lane
                    for k in range(4):
                        v0 = c[tid * 4 + k]
                        v1 = c[(256 + tid) * 4 + k]
                        s0 = f32_add(s0, f32_mul(v0, v0))
                        s1 = f32_add(s1, f32_mul(v1, v1))
                s_wrms[w_id] = s0
                s_wrms[8 + w_id] = s1

            if defect == "s_wrms_war_early_park":
                # Bug: parking row_base/m_rows/ks/sub_g into s_wrms[4..7] BEFORE RMSNorm reads s_wrms[4..7]!
                s_wrms[4] = struct.unpack("<f", struct.pack("<i", row_base))[0]
                s_wrms[5] = struct.unpack("<f", struct.pack("<i", m_rows))[0]
                s_wrms[6] = struct.unpack("<f", struct.pack("<i", ks))[0]
                s_wrms[7] = struct.unpack("<f", struct.pack("<i", sub_g))[0]

            ss_tot = s_wrms[0]
            for i in range(1, 16):
                ss_tot = f32_add(ss_tot, s_wrms[i])
            inv = f32_rsqrt(f32_add(f32_mul(ss_tot, f32(1.0 / 2048.0)), f32(eps)))

            xn = [f32_mul(f32_mul(c[i], inv), f32(w_norm[i])) for i in range(2048)]
            if w_smooth is not None and defect == "cf03_smooth_before_grxn":
                xn = [f32_mul(xn[i], f32(w_smooth[i])) for i in range(2048)]
            gr_xn_out.append(list(xn))

            q_in = [f32_mul(xn[i], f32(w_smooth[i])) for i in range(2048)] if (w_smooth is not None and defect != "cf03_smooth_before_grxn") else xn
            words, sc, su = quant_row_2048(q_in)
            q_lo[ri] = words[:256]
            q_hi[ri] = words[256:]
            xsc[ri] = sc
            xsu[ri] = su

        # Safe parking into retired s_wrms[0..7] AFTER quant_row & barrier
        ep_meta = (xsc[0], xsc[1], xsu[0], xsu[1], row_base, m_rows, ks, sub_g)

        # 2-Pass K-Half U8 matvec across 16 output rows (`sub*16 + row16`)
        sx = list(q_lo[0]) + list(q_lo[1])
        acc = [[0, 0] for _ in range(16)]
        wsum = [0] * 16
        for pass_i in (0, 1):
            if pass_i == 1:
                sx = list(q_hi[0]) + list(q_hi[1])
            for k_sub in range(4):
                for kt in range(k_sub, 16, 4):
                    kt_global = kt if pass_i == 0 else (16 + kt)
                    if pass_i == 1 and defect == "wp_step_drift":
                        kt_global = (kt_global + 4) % 32
                    for row16 in range(16):
                        r64 = sub * 16 + row16
                        for k4 in range(4):
                            w = w_u8_tiles[(b64 * 32 + kt_global) * 256 + r64 * 4 + k4]
                            ko = kt * 16 + k4
                            for j_idx, j_off in enumerate((0, 4, 8, 12)):
                                acc[row16][0] = dp4a_u8(w[j_idx], sx[ko + j_off], acc[row16][0])
                                acc[row16][1] = dp4a_u8(w[j_idx], sx[256 + ko + j_off], acc[row16][1])
                                wsum[row16] = dp4a_u8(w[j_idx], 0x01010101, wsum[row16])

        for ri in range(ep_meta[5]):
            sc_r = ep_meta[0] if ri == 0 else ep_meta[1]
            su_r = ep_meta[2] if ri == 0 else ep_meta[3]
            row_p = []
            for row16 in range(16):
                sd = i32(u32(acc[row16][ri] - u32((wsum[row16] + su_r) << 7) + 2048 * 16384))
                row_p.append(f32_mul(f32(sd), sc_r))
            partials_out.append(row_p)

    return gr_xn_out, partials_out


def sim_router_shgate_r4_ref_1pass(
    xn_rows: Sequence[Sequence[float]],
    w64_tiles: Sequence[Tuple[int, int, int, int]],
    w_scales: Sequence[float],
    w_sums: Sequence[int],
    w_shgate: Sequence[float],
    router_scale: float,
    n_expert: int,
) -> Tuple[List[int], List[float], List[int], List[float], List[float]]:
    """Reference 1-Pass `sx[2048]` router_shgate_inline_rN<false, 4> over rows in 1..8."""
    total_rows = len(xn_rows)
    xn_u32: List[int] = [0] * (total_rows * 512)
    xn_sc: List[float] = [f32(0.0)] * total_rows
    xn_su: List[int] = [0] * total_rows
    rl_out: List[float] = [f32(0.0)] * (total_rows * n_expert)
    sg_out: List[float] = [f32(0.0)] * total_rows

    for row_base in range(0, total_rows, 4):
        rem = min(4, total_rows - row_base)
        qs = [quant_row_2048(xn_rows[row_base + ri]) for ri in range(rem)]
        for ri in range(rem):
            xn_u32[(row_base + ri) * 512:(row_base + ri + 1) * 512] = qs[ri][0]
            xn_sc[row_base + ri] = qs[ri][1]
            xn_su[row_base + ri] = qs[ri][2]
            acc_sg = f32(0.0)
            for j in range(2048):
                acc_sg = f32_fma(w_shgate[j], xn_rows[row_base + ri][j], acc_sg)
            sg_out[row_base + ri] = acc_sg

        for blk in range((n_expert + 7) // 8):
            b64 = blk >> 3
            for t8 in range(8):
                mr = blk * 8 + t8
                if mr >= n_expert:
                    continue
                r64 = (blk & 7) * 8 + t8
                ws = f32_mul(w_scales[mr], router_scale)
                wsu = w_sums[mr]
                for ri in range(rem):
                    sx = qs[ri][0]
                    acc = 0
                    for kt in range(32):
                        for k4 in range(4):
                            w = w64_tiles[(b64 * 32 + kt) * 256 + r64 * 4 + k4]
                            ko = kt * 16 + k4
                            acc = dp4a_u8(w[0], sx[ko + 0], acc)
                            acc = dp4a_u8(w[1], sx[ko + 4], acc)
                            acc = dp4a_u8(w[2], sx[ko + 8], acc)
                            acc = dp4a_u8(w[3], sx[ko + 12], acc)
                    sd = i32(u32(acc - u32((wsu + qs[ri][2]) << 7) + 2048 * 16384))
                    rl_out[(row_base + ri) * n_expert + mr] = f32_mul(f32(sd), f32_mul(ws, qs[ri][1]))

    return xn_u32, xn_sc, xn_su, rl_out, sg_out


def sim_router_shgate_r4_4pass_sx512(
    xn_rows: Sequence[Sequence[float]],
    w64_tiles: Sequence[Tuple[int, int, int, int]],
    w_scales: Sequence[float],
    w_sums: Sequence[int],
    w_shgate: Sequence[float],
    router_scale: float,
    n_expert: int,
    *,
    defect: str = "none",
) -> Tuple[List[int], List[float], List[int], List[float], List[float], bool]:
    """Exact 256-thread 4-Pass K-Quarter `sx[512]` simulation with canary overflow detector."""
    total_rows = len(xn_rows)
    CANARY = 0xDEADBEEF
    canary_len = 512
    # Allocate canary tail immediately after `total_rows * 512` to catch rows==3 clobbering xn_sc_out!
    xn_u32_buf: List[int] = [0xCCCCCCCC] * (total_rows * 512) + [CANARY] * canary_len
    xn_sc: List[float] = [f32(0.0)] * total_rows
    xn_su: List[int] = [0] * total_rows
    rl_out: List[float] = [f32(0.0)] * (total_rows * n_expert)
    sg_out: List[float] = [f32(0.0)] * total_rows

    for row_base in range(0, total_rows, 4):
        rem = min(4, total_rows - row_base)
        # Simulate `inline_quant_fp32_2048_r4_qtr0` per thread tid in 0..255
        sx = [0x80808080] * 512
        q_a = [[0x80808080] * 256 for _ in range(4)]
        q_b = [[0x80808080] * 256 for _ in range(4)]
        xsc = [f32(0.0)] * 4
        xsu = [0] * 4
        for ri in range(4):
            if ri < rem:
                words, sc, su = quant_row_2048(xn_rows[row_base + ri])
                xsc[ri] = sc
                xsu[ri] = su
                for tid in range(256):
                    v_lo = words[tid]
                    v_hi = words[256 + tid]
                    if tid < 128:
                        sx[ri * 128 + tid] = v_lo     # Q0 in sx
                        q_a[ri][tid] = v_hi           # Q2 in q_a[tid<128]
                    else:
                        q_a[ri][tid] = v_lo           # Q1 in q_a[tid>=128]
                        q_b[ri][tid] = v_hi           # Q3 in q_b[tid>=128]
                acc_sg = f32(0.0)
                for j in range(2048):
                    acc_sg = f32_fma(w_shgate[j], xn_rows[row_base + ri][j], acc_sg)
                sg_out[row_base + ri] = acc_sg

        # Simulate `blk == 0 && xn_u32_out` writeback across all 4 quarters
        row_limit = 4 if defect == "missing_tail_row_guard" else rem
        for ri in range(row_limit):
            dst_base = (row_base + ri) * 512
            for tid in range(256):
                if defect == "drop_q1_q2_q3":
                    if tid < 128:
                        xn_u32_buf[dst_base + tid] = sx[ri * 128 + tid]
                elif defect == "swap_q1_q2":
                    # Classic blind spot: assuming q_a[tid<128] is Q1 instead of Q2!
                    if tid < 128:
                        xn_u32_buf[dst_base + tid] = sx[ri * 128 + tid]
                        xn_u32_buf[dst_base + 128 + tid] = q_a[ri][tid]
                    else:
                        xn_u32_buf[dst_base + 128 + tid] = q_a[ri][tid]
                        xn_u32_buf[dst_base + 256 + tid] = q_b[ri][tid]
                else:
                    if tid < 128:
                        xn_u32_buf[dst_base + tid] = sx[ri * 128 + tid]     # Q0 -> [0..127]
                        xn_u32_buf[dst_base + 256 + tid] = q_a[ri][tid]     # Q2 -> [256..383]
                    else:
                        xn_u32_buf[dst_base + tid] = q_a[ri][tid]           # Q1 -> [128..255]
                        xn_u32_buf[dst_base + 256 + tid] = q_b[ri][tid]     # Q3 -> [384..511]
        for ri in range(rem):
            xn_sc[row_base + ri] = xsc[ri]
            xn_su[row_base + ri] = xsu[ri]

        # Simulate 32-CTA SK8 4-Pass K-Quarter (`sx[512]` = 4 rows x 128 words)
        for blk in range((n_expert + 7) // 8):
            b64 = blk >> 3
            sx_cta = list(sx)
            acc = [[0] * 8 for _ in range(4)]  # [ri][t8]
            for p in range(4):
                if p == 1:
                    for ri in range(4):
                        for tid in range(128, 256):
                            sx_cta[ri * 128 + (tid - 128)] = q_a[ri][tid]
                elif p == 2:
                    for ri in range(4):
                        for tid in range(128):
                            sx_cta[ri * 128 + tid] = q_a[ri][tid]
                elif p == 3:
                    for ri in range(4):
                        for tid in range(128, 256):
                            sx_cta[ri * 128 + (tid - 128)] = q_b[ri][tid]
                for k_sub in range(8):
                    kt = p * 8 + k_sub
                    for t8 in range(8):
                        r64 = (blk & 7) * 8 + t8
                        for k4 in range(4):
                            w = w64_tiles[(b64 * 32 + kt) * 256 + r64 * 4 + k4]
                            ko = (kt * 16 + k4) if defect == "legacy_kt_oob" else (k_sub * 16 + k4)
                            for ri in range(rem):
                                base_off = (ri * 512 + ko) if defect == "legacy_stride512_oob" else (ri * 128 + ko)
                                if base_off + 12 >= 512:
                                    raise IndexError(f"sm.sx OOB at {base_off + 12} >= 512")
                                a_v = acc[ri][t8]
                                a_v = dp4a_u8(w[0], sx_cta[base_off + 0], a_v)
                                a_v = dp4a_u8(w[1], sx_cta[base_off + 4], a_v)
                                a_v = dp4a_u8(w[2], sx_cta[base_off + 8], a_v)
                                a_v = dp4a_u8(w[3], sx_cta[base_off + 12], a_v)
                                acc[ri][t8] = a_v

            for t8 in range(8):
                mr = blk * 8 + t8
                if mr >= n_expert:
                    continue
                ws = f32_mul(w_scales[mr], router_scale)
                wsu = w_sums[mr]
                for ri in range(rem):
                    sd = i32(u32(acc[ri][t8] - u32((wsu + xsu[ri]) << 7) + 2048 * 16384))
                    rl_out[(row_base + ri) * n_expert + mr] = f32_mul(f32(sd), f32_mul(ws, xsc[ri]))

    canary_ok = all(v == CANARY for v in xn_u32_buf[total_rows * 512:])
    return xn_u32_buf[:total_rows * 512], xn_sc, xn_su, rl_out, sg_out, canary_ok


# =============================================================================
# 4. Closed-Loop Meta-QA Fixtures: 2 Distinct Valid Goldens + 24 Mutants
# =============================================================================

_COMMON_HELPERS = r"""
#if defined(__MUSA_BUILD__)
__device__ __forceinline__ void
inline_quant_fp32_2048_to_sx(const float* __restrict__ x, uint32_t* sx, float& x_scale, uint32_t& x_sum) {
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
}
__device__ __forceinline__ void
inline_quant_fp32_2048_r2_half0(const float* __restrict__ x, int rows, uint32_t* sx,
                                float& xsc0, uint32_t& xsu0, uint32_t& q0_hi,
                                float& xsc1, uint32_t& xsu1, uint32_t& q1_hi) {
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
}
__device__ __forceinline__ void
inline_quant_fp32_2048_r4_qtr0(const float* __restrict__ x, int rows, uint32_t* sx,
                               float& xsc0, uint32_t& xsu0, uint32_t& q_a0, uint32_t& q_b0,
                               float& xsc1, uint32_t& xsu1, uint32_t& q_a1, uint32_t& q_b1,
                               float& xsc2, uint32_t& xsu2, uint32_t& q_a2, uint32_t& q_b2,
                               float& xsc3, uint32_t& xsu3, uint32_t& q_a3, uint32_t& q_b3) {
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
}
"""

GOLDEN_STYLE_A = _COMMON_HELPERS + r"""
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
                                           int n_in, int n_out_padded, int rows, float eps) {
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int row_base = int(blockIdx.z) * 2;
    const int m_rows = (row_base + 1 < rows) ? 2 : 1;
    const int b64 = sub_g >> 2;
    const int sub = sub_g & 3;
    const int tid = int(threadIdx.x);
    __shared__ union {
        uint32_t sx[512];
        struct { unsigned int sr_a0[64]; unsigned int sr_a1[64]; unsigned int sr_w[64]; } red;
    } sm;
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    auto quant_row = [&](int r_idx, uint32_t* sx_dst, float& out_xsc, uint32_t& out_xsu, uint32_t& out_q_hi) {
        float gw = 1.0f / (1.0f + expf(-prev_inj[r_idx]));
        float ss0 = 0.0f, ss1 = 0.0f;
        if ((tid & 31) == 0) { s_wrms[tid >> 5] = ss0; s_wrms[8 + (tid >> 5)] = ss1; }
        __syncthreads();
        if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + r_idx)[tid] = make_float4(0,0,0,0);
        if (w_smooth) imma_apply_smooth_f4(make_float4(0,0,0,0), w_smooth, tid);
        out_xsu = imma_block_sum_u_256_shfl(0u, s_wsum);
    };
    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0x80808080u, q1_hi = 0x80808080u;
    quant_row(row_base, sm.sx, xsc0, xsu0, q0_hi);
    __syncthreads();
    if (m_rows >= 2) quant_row(row_base + 1, sm.sx + 256, xsc1, xsu1, q1_hi);
    if (tid == 0) {
        s_wrms[0] = xsc0; s_wrms[1] = xsc1;
        reinterpret_cast<uint32_t*>(s_wrms)[2] = xsu0;
        reinterpret_cast<uint32_t*>(s_wrms)[3] = xsu1;
        reinterpret_cast<int32_t*>(s_wrms)[4] = row_base;
        reinterpret_cast<int32_t*>(s_wrms)[5] = m_rows;
        reinterpret_cast<int32_t*>(s_wrms)[6] = ks;
        reinterpret_cast<int32_t*>(s_wrms)[7] = sub_g;
    }
    __syncthreads();
    const int k_sub = tid >> 6;
    const int k4 = tid & 3;
    unsigned int acc0 = 0u, acc1 = 0u, wsum = 0u;
    if constexpr (IS_U4) {
        const int k_half = 8;
        const uint4* wp = w + size_t(k_sub) * 256u;
        if (k_sub < k_half) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_half; kt += 4) {
                asm volatile("" ::: "memory");
                wp += 1024u;
            }
        }
        __syncthreads();
        sm.sx[tid] = q0_hi;
        sm.sx[256 + tid] = q1_hi;
        __syncthreads();
        if (k_sub < k_half) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_half; kt += 4) {
                asm volatile("" ::: "memory");
                wp += 1024u;
            }
        }
    } else {
        const int k_half = 16;
        const uint4* wp = w + size_t(k_sub) * 256u;
        if (k_sub < k_half) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_half; kt += 4) {
                asm volatile("" ::: "memory");
                wp += 1024u;
            }
        }
        __syncthreads();
        sm.sx[tid] = q0_hi;
        sm.sx[256 + tid] = q1_hi;
        __syncthreads();
        if (k_sub < k_half) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_half; kt += 4) {
                asm volatile("" ::: "memory");
                wp += 1024u;
            }
        }
    }
    __syncthreads();
    if (tid < 16) {
        const int ep_row_base = reinterpret_cast<const int32_t*>(s_wrms)[4];
        const int ep_m_rows = reinterpret_cast<const int32_t*>(s_wrms)[5];
        const int ep_ks = reinterpret_cast<const int32_t*>(s_wrms)[6];
        const int ep_sub_g = reinterpret_cast<const int32_t*>(s_wrms)[7];
        partials[ep_row_base + ep_ks + ep_sub_g + ep_m_rows] = 0.0f;
    }
}

__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_r1_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    __shared__ uint32_t sx[512];
    float x_scale; uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);
    const int b64 = int(blockIdx.x);
    if (b64 >= nb_wqkv) return;
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;
    if (b64 < ba_n_out && tid < 4) {
        const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
        const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_wb) + size_t(b64 * 4 + k4);
        unsigned int ba_acc = 0u;
        for (int kt = 0; kt < 32; ++kt) {
            const uint4 wv = ba_wp[size_t(kt) * 256u];
            const uint32_t* xp = sx + kt * 16 + k4;
            ba_acc = __dp4a(wv.x, xp[0], ba_acc);
        }
        ba_acc += __shfl_xor_sync(0xfu, ba_acc, 1);
        ba_acc += __shfl_xor_sync(0xfu, ba_acc, 2);
        if (tid == 0) {
            const float val = float(ba_acc) * ba_os * x_scale;
            if (b64 < v_heads) {
                beta_out[b64] = 1.0f / (1.0f + expf(-val));
            } else {
                const int i = b64 - v_heads;
                const float g = val + dt[i];
                alpha_out[i] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[i]);
            }
        }
    }
    const float sum = fmaf(1.0f, 1.0f, __fmul_rn(1.0f, 1.0f));
    qkv_out[0] = sum * (1.0f / (1.0f + expf(-sum)));
}

__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_r2_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    __shared__ uint32_t sx[512];
    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
    inline_quant_fp32_2048_r2_half0(x, 2, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    const int b64 = int(blockIdx.x);
    if (b64 >= nb_wqkv) return;
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    unsigned int ba_acc0 = 0u, ba_acc1 = 0u;
    const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(b64 * 4 + k4);
    if (b64 < ba_n_out && tid < 4) {
        for (int kt = 0; kt < 16; ++kt) {
            const uint4 wv = ba_wp[size_t(kt) * 256u];
            ba_acc0 = __dp4a(wv.x, sx[kt * 16 + k4], ba_acc0);
            ba_acc1 = __dp4a(wv.x, sx[256 + kt * 16 + k4], ba_acc1);
        }
    }
    __syncthreads();
    sx[tid] = q0_hi;
    sx[256 + tid] = q1_hi;
    __syncthreads();
    if (b64 < ba_n_out && tid < 4) {
        for (int kt = 16; kt < 32; ++kt) {
            const uint4 wv = ba_wp[size_t(kt) * 256u];
            ba_acc0 = __dp4a(wv.x, sx[(kt - 16) * 16 + k4], ba_acc0);
            ba_acc1 = __dp4a(wv.x, sx[256 + (kt - 16) * 16 + k4], ba_acc1);
        }
        ba_acc0 += __shfl_xor_sync(0xfu, ba_acc0, 1);
        ba_acc0 += __shfl_xor_sync(0xfu, ba_acc0, 2);
        ba_acc1 += __shfl_xor_sync(0xfu, ba_acc1, 1);
        ba_acc1 += __shfl_xor_sync(0xfu, ba_acc1, 2);
        if (tid == 0) {
            const float val0 = float(ba_acc0) * ba_os * xsc0;
            const float val1 = float(ba_acc1) * ba_os * xsc1;
            if (b64 < v_heads) {
                beta_out[b64] = 1.0f / (1.0f + expf(-val0));
                beta_out[v_heads + b64] = 1.0f / (1.0f + expf(-val1));
            } else {
                const int i = b64 - v_heads;
                const float g0 = val0 + dt[i];
                const float g1 = val1 + dt[i];
                alpha_out[i] = expf((g0 > 20.0f ? g0 : logf(1.0f + expf(g0))) * a[i]);
                alpha_out[v_heads + i] = expf((g1 > 20.0f ? g1 : logf(1.0f + expf(g1))) * a[i]);
            }
        }
    }
    const size_t slot1 = size_t(__popc(snaps & 1u)) * snap_stride;
    const float sum0 = fmaf(1.0f, 1.0f, __fmul_rn(1.0f, 1.0f));
    qkv_out[slot1] = sum0 * (1.0f / (1.0f + expf(-sum0)));
}

template <bool SHGATE_BF16, int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_inline_rN_kernel(const uint4* __restrict__ w64,
                                       const float* __restrict__ w_scales,
                                       const uint32_t* __restrict__ w_sums,
                                       const void* __restrict__ w_shgate,
                                       const float* __restrict__ xn_f32,
                                       uint32_t* __restrict__ xn_u32_out,
                                       float* __restrict__ xn_sc_out,
                                       uint32_t* __restrict__ xn_su_out,
                                       float* __restrict__ rl_out,
                                       float* __restrict__ sg_out,
                                       float router_scale, int n_expert, int rows) {
    static_assert(R == 2 || R == 4);
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ union {
        float sf[8];
        uint32_t sx[512];
        unsigned int sr[R * 64];
    } sm;
    if (blk == 0) {
        if constexpr (SHGATE_BF16) { sg_out[0] = 0.0f; }
        __syncthreads();
    }
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q0_hi = 0u, q1_hi = 0u;
    uint32_t q_a0 = 0u, q_b0 = 0u, q_a1 = 0u, q_b1 = 0u, q_a2 = 0u, q_b2 = 0u, q_a3 = 0u, q_b3 = 0u;
    if constexpr (R == 2) {
        inline_quant_fp32_2048_r2_half0(xn_f32, rows, sm.sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        inline_quant_fp32_2048_r4_qtr0(xn_f32, rows, sm.sx,
            xsc0, xsu0, q_a0, q_b0, xsc1, xsu1, q_a1, q_b1,
            xsc2, xsu2, q_a2, q_b2, xsc3, xsu3, q_a3, q_b3);
    }
    if (blk == 0 && xn_u32_out) {
        if constexpr (R == 2) {
            xn_u32_out[tid] = sm.sx[tid];
            xn_u32_out[256 + tid] = q0_hi;
            if (1 < rows) { xn_u32_out[512 + tid] = sm.sx[256 + tid]; xn_u32_out[768 + tid] = q1_hi; }
        } else {
            if (tid < 128) {
                xn_u32_out[tid] = sm.sx[tid];
                xn_u32_out[256 + tid] = q_a0;
                if (1 < rows) { xn_u32_out[512 + tid] = sm.sx[128 + tid]; xn_u32_out[768 + tid] = q_a1; }
                if (2 < rows) { xn_u32_out[1024 + tid] = sm.sx[256 + tid]; xn_u32_out[1280 + tid] = q_a2; }
                if (3 < rows) { xn_u32_out[1536 + tid] = sm.sx[384 + tid]; xn_u32_out[1792 + tid] = q_a3; }
            } else {
                xn_u32_out[tid] = q_a0;
                xn_u32_out[256 + tid] = q_b0;
                if (1 < rows) { xn_u32_out[512 + tid] = q_a1; xn_u32_out[768 + tid] = q_b1; }
                if (2 < rows) { xn_u32_out[1024 + tid] = q_a2; xn_u32_out[1280 + tid] = q_b2; }
                if (3 < rows) { xn_u32_out[1536 + tid] = q_a3; xn_u32_out[1792 + tid] = q_b3; }
            }
        }
        if (tid == 0) {
            xn_sc_out[0] = xsc0; xn_su_out[0] = xsu0;
            if (1 < rows) { xn_sc_out[1] = xsc1; xn_su_out[1] = xsu1; }
            if constexpr (R == 4) {
                if (2 < rows) { xn_sc_out[2] = xsc2; xn_su_out[2] = xsu2; }
                if (3 < rows) { xn_sc_out[3] = xsc3; xn_su_out[3] = xsu3; }
            }
        }
    }
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const uint4* wp = w64;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 wv = wp[size_t(k_sub) * 256u];
    if constexpr (R == 2) {
#pragma unroll 1
        for (int kt = k_sub; kt < 32; kt += 8) {
            const uint32_t* xp0 = sm.sx + (kt & 15) * 16 + k4;
            const uint32_t* xp1 = sm.sx + 256 + (kt & 15) * 16 + k4;
            acc0 = __dp4a(wv.x, xp0[0], acc0); acc1 = __dp4a(wv.x, xp1[0], acc1);
            if (kt == k_sub + 8) { __syncthreads(); sm.sx[tid] = q0_hi; sm.sx[256 + tid] = q1_hi; __syncthreads(); }
        }
    } else {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const uint32_t* xp0 = sm.sx + k_sub * 16 + k4;
            const uint32_t* xp1 = sm.sx + 128 + k_sub * 16 + k4;
            const uint32_t* xp2 = sm.sx + 256 + k_sub * 16 + k4;
            const uint32_t* xp3 = sm.sx + 384 + k_sub * 16 + k4;
            acc0 = __dp4a(wv.x, xp0[0], acc0); acc1 = __dp4a(wv.x, xp1[0], acc1);
            acc2 = __dp4a(wv.x, xp2[0], acc2); acc3 = __dp4a(wv.x, xp3[0], acc3);
            if (p < 3) {
                __syncthreads();
                if (p == 0 && tid >= 128) {
                    const int lt = tid - 128;
                    sm.sx[lt] = q_a0; sm.sx[128 + lt] = q_a1; sm.sx[256 + lt] = q_a2; sm.sx[384 + lt] = q_a3;
                } else if (p == 1 && tid < 128) {
                    sm.sx[tid] = q_a0; sm.sx[128 + tid] = q_a1; sm.sx[256 + tid] = q_a2; sm.sx[384 + tid] = q_a3;
                } else if (p == 2 && tid >= 128) {
                    const int lt = tid - 128;
                    sm.sx[lt] = q_b0; sm.sx[128 + lt] = q_b1; sm.sx[256 + lt] = q_b2; sm.sx[384 + lt] = q_b3;
                }
                __syncthreads();
            }
        }
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    __syncthreads();
    sm.sr[0] = acc0;
}

bool imma_mixed2_gdn_conv_gates_r1(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream) {
    const int nb_wqkv = wqkv.n_out >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    imma_mixed2_gdn_conv_gates_r1_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(x);
    return true;
}

bool imma_mixed2_gdn_conv_gates_r2(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream) {
    const int nb_wqkv = wqkv.n_out >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    imma_mixed2_gdn_conv_gates_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(x);
    return true;
}
#endif
"""

# Style B: distinct valid implementation style (blockIdx rematerialization in gr_r2 epilogue,
# per-pass xn_u32_out writeback in router_r4, hoisted shfl outside tid<4 in gdn_r1/r2).
GOLDEN_STYLE_B = _COMMON_HELPERS + r"""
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
                                           int n_in, int n_out_padded, int rows, float eps) {
    const int tid = int(threadIdx.x);
    __shared__ union {
        uint32_t sx[512];
        struct { unsigned int sr_a0[64]; unsigned int sr_a1[64]; unsigned int sr_w[64]; } red;
    } sm;
    __shared__ float s_wrms[16];
    __shared__ union { float wmax[8]; uint32_t wsum[8]; } rbuf;
    auto quant_row = [&](int r_idx, uint32_t* sx_dst, float& out_xsc, uint32_t& out_xsu, uint32_t& out_q_hi) {
        float gw = 1.0f / (1.0f + expf(-prev_inj[r_idx]));
        float ss0 = 0.0f, ss1 = 0.0f;
        if ((tid & 31) == 0) { s_wrms[tid >> 5] = ss0; s_wrms[8 + (tid >> 5)] = ss1; }
        __syncthreads();
        if (blockIdx.x == 0) reinterpret_cast<float4*>(gr_xn + r_idx)[tid] = make_float4(0,0,0,0);
        if (w_smooth) imma_apply_smooth_f4(make_float4(0,0,0,0), w_smooth, tid);
        out_xsu = imma_block_sum_u_256_shfl(0u, rbuf.wsum);
    };
    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0x80808080u, q1_hi = 0x80808080u;
    quant_row(int(blockIdx.z) * 2, sm.sx, xsc0, xsu0, q0_hi);
    __syncthreads();
    if (int(blockIdx.z) * 2 + 1 < rows) quant_row(int(blockIdx.z) * 2 + 1, sm.sx + 256, xsc1, xsu1, q1_hi);
    __syncthreads();
    const int k_sub = tid >> 6;
    if constexpr (IS_U4) {
        const int k_half = 8;
        const uint4* wp = w + size_t(k_sub) * 256u;
        if (k_sub < k_half) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_half; kt += 4) { wp += 1024u; }
        }
        __syncthreads();
        sm.sx[tid] = q0_hi; sm.sx[256 + tid] = q1_hi;
        __syncthreads();
        if (k_sub < k_half) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_half; kt += 4) { wp += 1024u; }
        }
    } else {
        const int k_half = 16;
        const uint4* wp = w + size_t(k_sub) * 256u;
        if (k_sub < k_half) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_half; kt += 4) { wp += 1024u; }
        }
        __syncthreads();
        sm.sx[tid] = q0_hi; sm.sx[256 + tid] = q1_hi;
        __syncthreads();
        if (k_sub < k_half) {
#pragma unroll 1
            for (int kt = k_sub; kt < k_half; kt += 4) { wp += 1024u; }
        }
    }
    __syncthreads();
    if (tid < 16) {
        const int ep_sub_g = int(blockIdx.x);
        const int ep_ks = int(blockIdx.y);
        const int ep_row_base = int(blockIdx.z) * 2;
        partials[(size_t(ep_row_base) * 4u + size_t(ep_ks)) * size_t(n_out_padded) + size_t(ep_sub_g * 16 + tid)] = 0.0f;
    }
}

__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_r1_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    __shared__ uint32_t sx[512];
    float x_scale; uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(x, sx, x_scale, x_sum);
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    unsigned int ba_acc = 0u;
    if (blk < ba_n_out && tid < 4) {
        const uint4* bap = reinterpret_cast<const uint4*>(ba_base) + (size_t(blk) << 2) + size_t(tid);
        for (int kt = 0; kt < 32; ++kt) {
            const uint4 wv = bap[size_t(kt) * 256u];
            ba_acc = __dp4a(wv.x, sx[kt * 16 + k4], ba_acc);
        }
    }
    ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 1);
    ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 2);
    if (blk < ba_n_out && tid == 0) {
        const float val = float(ba_acc) * ba_os * x_scale;
        if (blk < v_heads) beta_out[blk] = 1.0f / (1.0f + expf(-val));
        else {
            const int i = blk - v_heads;
            const float g = val + dt[i];
            alpha_out[i] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[i]);
        }
    }
    const float sum = fmaf(1.0f, 1.0f, __fmul_rn(1.0f, 1.0f));
    qkv_out[0] = sum * (1.0f / (1.0f + expf(-sum)));
}

__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_r2_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    __shared__ uint32_t sx[512];
    float xsc0 = 0.0f, xsc1 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
    inline_quant_fp32_2048_r2_half0(x, 2, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    unsigned int ba_acc0 = 0u, ba_acc1 = 0u;
    const uint4* bap = reinterpret_cast<const uint4*>(ba_base) + size_t(blk * 4 + k4);
    if (blk < ba_n_out && tid < 4) {
        for (int kt = 0; kt < 16; ++kt) {
            const uint4 wv = bap[size_t(kt) * 256u];
            ba_acc0 = __dp4a(wv.x, sx[kt * 16 + k4], ba_acc0);
            ba_acc1 = __dp4a(wv.x, sx[256 + kt * 16 + k4], ba_acc1);
        }
    }
    __syncthreads();
    sx[tid] = q0_hi;
    sx[256 + tid] = q1_hi;
    __syncthreads();
    if (blk < ba_n_out && tid < 4) {
        for (int kt = 16; kt < 32; ++kt) {
            const uint4 wv = bap[size_t(kt) * 256u];
            ba_acc0 = __dp4a(wv.x, sx[(kt - 16) * 16 + k4], ba_acc0);
            ba_acc1 = __dp4a(wv.x, sx[256 + (kt - 16) * 16 + k4], ba_acc1);
        }
    }
    ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 1); ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 2);
    ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 1); ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 2);
    if (blk < ba_n_out && tid == 0) {
        const float val0 = float(ba_acc0) * ba_os * xsc0;
        const float val1 = float(ba_acc1) * ba_os * xsc1;
        if (blk < v_heads) {
            beta_out[blk] = 1.0f / (1.0f + expf(-val0));
            beta_out[v_heads + blk] = 1.0f / (1.0f + expf(-val1));
        } else {
            const int i = blk - v_heads;
            const float g0 = val0 + dt[i];
            const float g1 = val1 + dt[i];
            alpha_out[i] = expf((g0 > 20.0f ? g0 : logf(1.0f + expf(g0))) * a[i]);
            alpha_out[v_heads + i] = expf((g1 > 20.0f ? g1 : logf(1.0f + expf(g1))) * a[i]);
        }
    }
    const size_t slot1 = size_t(__popc(snaps & 1u)) * snap_stride;
    const float sum0 = fmaf(1.0f, 1.0f, __fmul_rn(1.0f, 1.0f));
    qkv_out[slot1] = sum0 * (1.0f / (1.0f + expf(-sum0)));
}

template <bool SHGATE_BF16, int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_inline_rN_kernel(const uint4* __restrict__ w64,
                                       const float* __restrict__ w_scales,
                                       const uint32_t* __restrict__ w_sums,
                                       const void* __restrict__ w_shgate,
                                       const float* __restrict__ xn_f32,
                                       uint32_t* __restrict__ xn_u32_out,
                                       float* __restrict__ xn_sc_out,
                                       uint32_t* __restrict__ xn_su_out,
                                       float* __restrict__ rl_out,
                                       float* __restrict__ sg_out,
                                       float router_scale, int n_expert, int rows) {
    static_assert(R == 2 || R == 4);
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ union {
        float sf[8];
        uint32_t sx[512];
        unsigned int sr[R * 64];
    } sm;
    if (blk == 0) {
        if constexpr (SHGATE_BF16) { sg_out[0] = 0.0f; }
        __syncthreads();
    }
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q0_hi = 0u, q1_hi = 0u;
    uint32_t q_a0 = 0u, q_b0 = 0u, q_a1 = 0u, q_b1 = 0u, q_a2 = 0u, q_b2 = 0u, q_a3 = 0u, q_b3 = 0u;
    if constexpr (R == 2) {
        inline_quant_fp32_2048_r2_half0(xn_f32, rows, sm.sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
        if (blk == 0 && xn_u32_out) {
            xn_u32_out[tid] = sm.sx[tid]; xn_u32_out[256 + tid] = q0_hi;
            if (1 < rows) { xn_u32_out[512 + tid] = sm.sx[256 + tid]; xn_u32_out[768 + tid] = q1_hi; }
            if (tid == 0) { xn_sc_out[0] = xsc0; xn_su_out[0] = xsu0; if (1 < rows) { xn_sc_out[1] = xsc1; xn_su_out[1] = xsu1; } }
        }
    } else {
        inline_quant_fp32_2048_r4_qtr0(xn_f32, rows, sm.sx,
            xsc0, xsu0, q_a0, q_b0, xsc1, xsu1, q_a1, q_b1,
            xsc2, xsu2, q_a2, q_b2, xsc3, xsu3, q_a3, q_b3);
        if (blk == 0 && xn_u32_out && tid == 0) {
            xn_sc_out[0] = xsc0; xn_su_out[0] = xsu0;
            if (1 < rows) { xn_sc_out[1] = xsc1; xn_su_out[1] = xsu1; }
            if (2 < rows) { xn_sc_out[2] = xsc2; xn_su_out[2] = xsu2; }
            if (3 < rows) { xn_sc_out[3] = xsc3; xn_su_out[3] = xsu3; }
        }
    }
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const uint4* wp = w64;
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 wv = wp[size_t(k_sub) * 256u];
    if constexpr (R == 2) {
#pragma unroll 1
        for (int kt = k_sub; kt < 32; kt += 8) {
            const uint32_t* xp0 = sm.sx + (kt & 15) * 16 + k4;
            const uint32_t* xp1 = sm.sx + 256 + (kt & 15) * 16 + k4;
            acc0 = __dp4a(wv.x, xp0[0], acc0); acc1 = __dp4a(wv.x, xp1[0], acc1);
            if (kt == k_sub + 8) { __syncthreads(); sm.sx[tid] = q0_hi; sm.sx[256 + tid] = q1_hi; __syncthreads(); }
        }
    } else {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            if (blk == 0 && xn_u32_out) {
                if (tid < 128) {
                    for (int ri = 0; ri < 4; ++ri) {
                        if (ri < rows) xn_u32_out[ri * 512 + p * 128 + tid] = sm.sx[ri * 128 + tid];
                    }
                }
            }
            const uint32_t* xp0 = sm.sx + k_sub * 16 + k4;
            const uint32_t* xp1 = sm.sx + 128 + k_sub * 16 + k4;
            const uint32_t* xp2 = sm.sx + 256 + k_sub * 16 + k4;
            const uint32_t* xp3 = sm.sx + 384 + k_sub * 16 + k4;
            acc0 = __dp4a(wv.x, xp0[0], acc0); acc1 = __dp4a(wv.x, xp1[0], acc1);
            acc2 = __dp4a(wv.x, xp2[0], acc2); acc3 = __dp4a(wv.x, xp3[0], acc3);
            if (p < 3) {
                __syncthreads();
                if (p == 0 && tid >= 128) {
                    const int lt = tid - 128;
                    sm.sx[lt] = q_a0; sm.sx[128 + lt] = q_a1; sm.sx[256 + lt] = q_a2; sm.sx[384 + lt] = q_a3;
                } else if (p == 1 && tid < 128) {
                    sm.sx[tid] = q_a0; sm.sx[128 + tid] = q_a1; sm.sx[256 + tid] = q_a2; sm.sx[384 + tid] = q_a3;
                } else if (p == 2 && tid >= 128) {
                    const int lt = tid - 128;
                    sm.sx[lt] = q_b0; sm.sx[128 + lt] = q_b1; sm.sx[256 + lt] = q_b2; sm.sx[384 + lt] = q_b3;
                }
                __syncthreads();
            }
        }
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    __syncthreads();
    sm.sr[0] = acc0;
}

bool imma_mixed2_gdn_conv_gates_r1(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream) {
    const int nb_wqkv = wqkv.n_out >> 6;
    if (!(nb_wqkv >= 2 * v_heads)) return false;
    imma_mixed2_gdn_conv_gates_r1_kernel<<<nb_wqkv, 256, 0, s>>>(x);
    return true;
}

bool imma_mixed2_gdn_conv_gates_r2(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream) {
    const int nb_wqkv = wqkv.n_out >> 6;
    if (ba.n_out > nb_wqkv) return false;
    imma_mixed2_gdn_conv_gates_r2_kernel<<<static_cast<unsigned>(nb_wqkv), 256, 0, s>>>(x);
    return true;
}
#endif
"""


@dataclass(frozen=True)
class MutantCase:
    mid: str
    req_prefix: str
    old: str
    new: str
    count: int = 1


MUTANTS_27: Tuple[MutantCase, ...] = (
    # Group 1 (R01..R03): GDN mixed2 192-CTA piggyback
    MutantCase("M01_r1_still_193cta", "R01_GDN_MIXED2_192CTA_GRID_AND_GUARD",
               "imma_mixed2_gdn_conv_gates_r1_kernel<<<unsigned(nb_wqkv), 256",
               "imma_mixed2_gdn_conv_gates_r1_kernel<<<unsigned(1 + nb_wqkv), 256"),
    MutantCase("M02_r2_still_193cta", "R01_GDN_MIXED2_192CTA_GRID_AND_GUARD",
               "imma_mixed2_gdn_conv_gates_r2_kernel<<<unsigned(nb_wqkv), 256",
               "imma_mixed2_gdn_conv_gates_r2_kernel<<<unsigned(1 + nb_wqkv), 256"),
    MutantCase("M03_r1_drop_nb_ge_ba_guard", "R01_GDN_MIXED2_192CTA_GRID_AND_GUARD",
               "if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;",
               "if (nb_wqkv <= 0) return false;", count=1),
    MutantCase("M04_r2_drop_nb_ge_ba_guard", "R01_GDN_MIXED2_192CTA_GRID_AND_GUARD",
               "if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;",
               "if (nb_wqkv <= 0) return false;", count=2),
    MutantCase("M05_r1_wrong_ba_row_offset", "R02_GDN_MIXED2_BETA_ALPHA_PIGGYBACK_LAYOUT",
               "const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_wb) + size_t(b64 * 4 + k4);",
               "const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_wb) + size_t(tid);"),
    MutantCase("M06_r1_stale_beta_r64_write", "R02_GDN_MIXED2_BETA_ALPHA_PIGGYBACK_LAYOUT",
               "beta_out[b64] = 1.0f / (1.0f + expf(-val));",
               "beta_out[r64] = 1.0f / (1.0f + expf(-val));"),
    MutantCase("M07_r2_ba_written_before_swap", "R02_GDN_MIXED2_BETA_ALPHA_PIGGYBACK_LAYOUT",
               "ba_acc1 = __dp4a(wv.x, sx[256 + kt * 16 + k4], ba_acc1);\n        }\n    }",
               "ba_acc1 = __dp4a(wv.x, sx[256 + kt * 16 + k4], ba_acc1);\n        }\n        beta_out[b64] = 0.0f;\n    }"),
    MutantCase("M08_r1_divergent_sync_in_tid4", "R03_GDN_MIXED2_CONVERGENT_BARRIERS_AND_EXPF",
               "ba_acc += __shfl_xor_sync(0xfu, ba_acc, 1);",
               "__syncthreads(); ba_acc += __shfl_xor_sync(0xfu, ba_acc, 1);"),
    MutantCase("M09_r2_full_warp_mask_in_tid4", "R03_GDN_MIXED2_CONVERGENT_BARRIERS_AND_EXPF",
               "ba_acc0 += __shfl_xor_sync(0xfu, ba_acc0, 1);",
               "ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 1);"),
    MutantCase("M10_r2_fast_expf_in_beta", "R03_GDN_MIXED2_CONVERGENT_BARRIERS_AND_EXPF",
               "beta_out[b64] = 1.0f / (1.0f + expf(-val0));",
               "beta_out[b64] = 1.0f / (1.0f + __expf(-val0));"),
    MutantCase("M11_r1_drop_softplus_20f_guard", "R03_GDN_MIXED2_CONVERGENT_BARRIERS_AND_EXPF",
               "alpha_out[i] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[i]);",
               "alpha_out[i] = expf(logf(1.0f + expf(g)) * a[i]);"),
    # Group 2 (R04..R05): GR r2 VGPR trim & WAR safety
    MutantCase("M12_gr_r2_break_16warp_rms", "R04_GR_R2_SMEM3K_0LMEM_AND_0ULP_INVARIANTS",
               "s_wrms[8 + (tid >> 5)] = ss1;",
               "s_wrms[tid >> 5] += ss1;"),
    MutantCase("M13_gr_r2_cf03_smooth_before_grxn", "R04_GR_R2_SMEM3K_0LMEM_AND_0ULP_INVARIANTS",
               "if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + r_idx)[tid] = make_float4(0,0,0,0);\n"
               "        if (w_smooth) imma_apply_smooth_f4(make_float4(0,0,0,0), w_smooth, tid);",
               "if (w_smooth) imma_apply_smooth_f4(make_float4(0,0,0,0), w_smooth, tid);\n"
               "        if (sub_g == 0) reinterpret_cast<float4*>(gr_xn + r_idx)[tid] = make_float4(0,0,0,0);"),
    MutantCase("M14_gr_r2_drop_epilogue_meta_sink", "R05_GR_R2_VGPR_TRIM_AND_WAR_SAFETY",
               "const int ep_row_base = reinterpret_cast<const int32_t*>(s_wrms)[4];\n"
               "        const int ep_m_rows = reinterpret_cast<const int32_t*>(s_wrms)[5];\n"
               "        const int ep_ks = reinterpret_cast<const int32_t*>(s_wrms)[6];\n"
               "        const int ep_sub_g = reinterpret_cast<const int32_t*>(s_wrms)[7];",
               "const int ep_row_base = row_base; const int ep_m_rows = m_rows; const int ep_ks = ks; const int ep_sub_g = sub_g;"),
    MutantCase("M15_gr_r2_drop_kloop_vgpr_trim", "R05_GR_R2_VGPR_TRIM_AND_WAR_SAFETY",
               'asm volatile("" ::: "memory");\n                wp += 1024u;',
               "const uint4 wv = wp[kt * 256u];", count=2),
    MutantCase("M16_gr_r2_divergent_sync_in_ksub", "R05_GR_R2_VGPR_TRIM_AND_WAR_SAFETY",
               'asm volatile("" ::: "memory");\n                wp += 1024u;',
               '__syncthreads(); asm volatile("" ::: "memory"); wp += 1024u;'),
    MutantCase("M17_gr_r2_park_q0hi_into_swrms", "R05_GR_R2_VGPR_TRIM_AND_WAR_SAFETY",
               "reinterpret_cast<int32_t*>(s_wrms)[7] = sub_g;",
               "reinterpret_cast<uint32_t*>(s_wrms)[7] = q0_hi;"),
    # Group 3 (R06..R08): router_shgate_inline_rN<4> 4-Pass sx[512]
    MutantCase("M18_router_still_sx_r512", "R06_ROUTER_SHGATE_R4_SMEM3K_CLIFF",
               "float sf[8];\n        uint32_t sx[512];",
               "float sf[8];\n        uint32_t sx[(R == 2) ? 512 : (R * 512)];"),
    MutantCase("M19_router_still_calls_rN_to_sx", "R06_ROUTER_SHGATE_R4_SMEM3K_CLIFF",
               "inline_quant_fp32_2048_r4_qtr0(xn_f32,",
               "inline_quant_fp32_2048_rN_to_sx<R>(xn_f32,"),
    MutantCase("M20_router_r4_drop_q1_q2_q3_writeback", "R07_ROUTER_SHGATE_R4_XN_U32_OUT_FULL_2048",
               "xn_u32_out[256 + tid] = q_b0;\n"
               "                if (1 < rows) { xn_u32_out[512 + tid] = q_a1; xn_u32_out[768 + tid] = q_b1; }\n"
               "                if (2 < rows) { xn_u32_out[1024 + tid] = q_a2; xn_u32_out[1280 + tid] = q_b2; }\n"
               "                if (3 < rows) { xn_u32_out[1536 + tid] = q_a3; xn_u32_out[1792 + tid] = q_b3; }",
               "// dropped Q3 writeback"),
    MutantCase("M21_router_r4_drop_tail_row_guards", "R07_ROUTER_SHGATE_R4_XN_U32_OUT_FULL_2048",
               "if (1 < rows) { xn_u32_out[512 + tid] = sm.sx[128 + tid]; xn_u32_out[768 + tid] = q_a1; }\n"
               "                if (2 < rows) { xn_u32_out[1024 + tid] = sm.sx[256 + tid]; xn_u32_out[1280 + tid] = q_a2; }\n"
               "                if (3 < rows) { xn_u32_out[1536 + tid] = sm.sx[384 + tid]; xn_u32_out[1792 + tid] = q_a3; }\n"
               "            } else {\n"
               "                xn_u32_out[tid] = q_a0;\n"
               "                xn_u32_out[256 + tid] = q_b0;\n"
               "                if (1 < rows) { xn_u32_out[512 + tid] = q_a1; xn_u32_out[768 + tid] = q_b1; }\n"
               "                if (2 < rows) { xn_u32_out[1024 + tid] = q_a2; xn_u32_out[1280 + tid] = q_b2; }\n"
               "                if (3 < rows) { xn_u32_out[1536 + tid] = q_a3; xn_u32_out[1792 + tid] = q_b3; }\n"
               "            }\n"
               "        }\n"
               "        if (tid == 0) {\n"
               "            xn_sc_out[0] = xsc0; xn_su_out[0] = xsu0;\n"
               "            if (1 < rows) { xn_sc_out[1] = xsc1; xn_su_out[1] = xsu1; }\n"
               "            if constexpr (R == 4) {\n"
               "                if (2 < rows) { xn_sc_out[2] = xsc2; xn_su_out[2] = xsu2; }\n"
               "                if (3 < rows) { xn_sc_out[3] = xsc3; xn_su_out[3] = xsu3; }\n"
               "            }\n"
               "        }",
               "{ xn_u32_out[512 + tid] = sm.sx[128 + tid]; xn_u32_out[768 + tid] = q_a1; }\n"
               "                { xn_u32_out[1024 + tid] = sm.sx[256 + tid]; xn_u32_out[1280 + tid] = q_a2; }\n"
               "                { xn_u32_out[1536 + tid] = sm.sx[384 + tid]; xn_u32_out[1792 + tid] = q_a3; }\n"
               "            } else {\n"
               "                xn_u32_out[tid] = q_a0;\n"
               "                xn_u32_out[256 + tid] = q_b0;\n"
               "                { xn_u32_out[512 + tid] = q_a1; xn_u32_out[768 + tid] = q_b1; }\n"
               "                { xn_u32_out[1024 + tid] = q_a2; xn_u32_out[1280 + tid] = q_b2; }\n"
               "                { xn_u32_out[1536 + tid] = q_a3; xn_u32_out[1792 + tid] = q_b3; }\n"
               "            }\n"
               "        }\n"
               "        if (tid == 0) {\n"
               "            xn_sc_out[0] = xsc0; xn_su_out[0] = xsu0;\n"
               "        }"),
    MutantCase("M22_router_r4_sk8_legacy_stride1024_oob", "R08_ROUTER_SHGATE_R4_4PASS_SK8_CONVERGENT",
               "const uint32_t* xp2 = sm.sx + 256 + k_sub * 16 + k4;",
               "const uint32_t* xp2 = sm.sx + 1024 + k_sub * 16 + k4;"),
    MutantCase("M23_router_r4_divergent_sync_in_tid128", "R08_ROUTER_SHGATE_R4_4PASS_SK8_CONVERGENT",
               "sm.sx[tid] = q_a0; sm.sx[128 + tid] = q_a1;",
               "__syncthreads(); sm.sx[tid] = q_a0; sm.sx[128 + tid] = q_a1;"),
    MutantCase("M24_router_r4_local_stack_array_lmem", "R06_ROUTER_SHGATE_R4_SMEM3K_CLIFF",
               "uint32_t q_a0 = 0u, q_b0 = 0u, q_a1 = 0u, q_b1 = 0u, q_a2 = 0u, q_b2 = 0u, q_a3 = 0u, q_b3 = 0u;",
               "uint32_t q_a[4]; uint32_t q_a0 = 0u, q_b0 = 0u, q_a1 = 0u, q_b1 = 0u, q_a2 = 0u, q_b2 = 0u, q_a3 = 0u, q_b3 = 0u;"),
    MutantCase("M25_router_r4_drop_single_qb2_swap", "R08_ROUTER_SHGATE_R4_4PASS_SK8_CONVERGENT",
               "sm.sx[lt] = q_b0; sm.sx[128 + lt] = q_b1; sm.sx[256 + lt] = q_b2; sm.sx[384 + lt] = q_b3;",
               "sm.sx[lt] = q_b0; sm.sx[128 + lt] = q_b1; sm.sx[256 + lt] = q_a2; sm.sx[384 + lt] = q_b3;"),
    MutantCase("M26_router_r4_divergent_ksub_lt4_sync", "R08_ROUTER_SHGATE_R4_4PASS_SK8_CONVERGENT",
               "if (p < 3) {\n                __syncthreads();",
               "if (k_sub < 4) {\n                __syncthreads();"),
    MutantCase("M27_router_r4_dup_qtr_arg_alias", "R06_ROUTER_SHGATE_R4_SMEM3K_CLIFF",
               "xsc2, xsu2, q_a2, q_b2, xsc3, xsu3, q_a3, q_b3);",
               "xsc2, xsu2, q_a2, q_b2, xsc3, xsu3, q_a2, q_b3);"),
)

# Style C: router reuses `q0_hi/q1_hi` + `store_row_qtr` lambda + unified `kt` loop (`p = kt >> 3`)
GOLDEN_STYLE_C = GOLDEN_STYLE_A.replace(
    "    uint32_t q0_hi = 0u, q1_hi = 0u;\n"
    "    uint32_t q_a0 = 0u, q_b0 = 0u, q_a1 = 0u, q_b1 = 0u, q_a2 = 0u, q_b2 = 0u, q_a3 = 0u, q_b3 = 0u;\n"
    "    if constexpr (R == 2) {\n"
    "        inline_quant_fp32_2048_r2_half0(xn_f32, rows, sm.sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);\n"
    "    } else {\n"
    "        inline_quant_fp32_2048_r4_qtr0(xn_f32, rows, sm.sx,\n"
    "            xsc0, xsu0, q_a0, q_b0, xsc1, xsu1, q_a1, q_b1,\n"
    "            xsc2, xsu2, q_a2, q_b2, xsc3, xsu3, q_a3, q_b3);\n"
    "    }\n"
    "    if (blk == 0 && xn_u32_out) {\n"
    "        if constexpr (R == 2) {\n"
    "            xn_u32_out[tid] = sm.sx[tid];\n"
    "            xn_u32_out[256 + tid] = q0_hi;\n"
    "            if (1 < rows) { xn_u32_out[512 + tid] = sm.sx[256 + tid]; xn_u32_out[768 + tid] = q1_hi; }\n"
    "        } else {\n"
    "            if (tid < 128) {\n"
    "                xn_u32_out[tid] = sm.sx[tid];\n"
    "                xn_u32_out[256 + tid] = q_a0;\n"
    "                if (1 < rows) { xn_u32_out[512 + tid] = sm.sx[128 + tid]; xn_u32_out[768 + tid] = q_a1; }\n"
    "                if (2 < rows) { xn_u32_out[1024 + tid] = sm.sx[256 + tid]; xn_u32_out[1280 + tid] = q_a2; }\n"
    "                if (3 < rows) { xn_u32_out[1536 + tid] = sm.sx[384 + tid]; xn_u32_out[1792 + tid] = q_a3; }\n"
    "            } else {\n"
    "                xn_u32_out[tid] = q_a0;\n"
    "                xn_u32_out[256 + tid] = q_b0;\n"
    "                if (1 < rows) { xn_u32_out[512 + tid] = q_a1; xn_u32_out[768 + tid] = q_b1; }\n"
    "                if (2 < rows) { xn_u32_out[1024 + tid] = q_a2; xn_u32_out[1280 + tid] = q_b2; }\n"
    "                if (3 < rows) { xn_u32_out[1536 + tid] = q_a3; xn_u32_out[1792 + tid] = q_b3; }\n"
    "            }\n"
    "        }",
    "    uint32_t q0_hi = 0u, q_b0 = 0u, q1_hi = 0u, q_b1 = 0u, q_a2 = 0u, q_b2 = 0u, q_a3 = 0u, q_b3 = 0u;\n"
    "    if constexpr (R == 2) {\n"
    "        inline_quant_fp32_2048_r2_half0(xn_f32, rows, sm.sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);\n"
    "    } else {\n"
    "        inline_quant_fp32_2048_r4_qtr0(xn_f32, rows, sm.sx,\n"
    "            xsc0, xsu0, q0_hi, q_b0, xsc1, xsu1, q1_hi, q_b1,\n"
    "            xsc2, xsu2, q_a2, q_b2, xsc3, xsu3, q_a3, q_b3);\n"
    "    }\n"
    "    if (blk == 0 && xn_u32_out) {\n"
    "        if constexpr (R == 2) {\n"
    "            xn_u32_out[tid] = sm.sx[tid];\n"
    "            xn_u32_out[256 + tid] = q0_hi;\n"
    "            if (1 < rows) { xn_u32_out[512 + tid] = sm.sx[256 + tid]; xn_u32_out[768 + tid] = q1_hi; }\n"
    "        } else {\n"
    "            auto store_row_qtr = [&](int ri, uint32_t qa, uint32_t qb) {\n"
    "                uint32_t* dst = xn_u32_out + size_t(ri) * 512u;\n"
    "                if (tid < 128) { dst[tid] = sm.sx[ri * 128 + tid]; dst[256 + tid] = qa; }\n"
    "                else { dst[tid] = qa; dst[256 + tid] = qb; }\n"
    "            };\n"
    "            store_row_qtr(0, q0_hi, q_b0);\n"
    "            if (1 < rows) store_row_qtr(1, q1_hi, q_b1);\n"
    "            if (2 < rows) store_row_qtr(2, q_a2, q_b2);\n"
    "            if (3 < rows) store_row_qtr(3, q_a3, q_b3);\n"
    "        }",
).replace(
    "sm.sx[lt] = q_a0; sm.sx[128 + lt] = q_a1;",
    "sm.sx[lt] = q0_hi; sm.sx[128 + lt] = q1_hi;",
).replace(
    "sm.sx[tid] = q_a0; sm.sx[128 + tid] = q_a1;",
    "sm.sx[tid] = q0_hi; sm.sx[128 + tid] = q1_hi;",
)


# =============================================================================
# 5. Test Suite (CCT Oracles + Closed-Loop Meta-QA + Live Repo Contract Audit)
# =============================================================================

class TestWaveM10A3Repack192CtaGr64Router3K(unittest.TestCase):
    # --- 1. Oracle 1 & CCT Table 1: GDN mixed2 192-CTA Piggyback (R01 x R02 x R03) ---
    def test_01_cct_oracle_gdn_mixed2_192cta_0ulp_and_witnesses(self) -> None:
        rng = random.Random(20261211)
        x0 = [f32(rng.uniform(-1.7, 1.7)) for _ in range(2048)]
        x1 = [f32(rng.uniform(-2.3, 2.3)) for _ in range(2048)]
        x_zero = [f32(0.0)] * 2048
        w_ba_rows = [[rng.randint(1, 254) for _ in range(2048)] for _ in range(64)]
        ba_tiles, ba_wsums = pack_u8_contig64_weights(w_ba_rows)
        ba_scales = [f32(rng.uniform(0.0005, 0.004)) for _ in range(64)]
        ba_os = f32(0.95)
        # Mix normal dt/a with extreme g > 20.0f overflow regime on odd heads!
        dt_mix = [f32(25.0 if (i % 3 == 0) else rng.uniform(-3.5, 3.5)) for i in range(32)]
        a_mix = [f32(-rng.uniform(0.05, 0.4)) for _ in range(32)]

        # Compact CCT Table 1: (case_id, x_rows, nb_wqkv, v_heads, defect, expect_ok, expect_0ulp)
        cct_rows = [
            # Faithful 192-CTA piggyback interactions (r1 & r2, full & smaller v_heads, exact boundary nb==ba_n_out, zero row)
            ("C1_r1_192_vh32_mix20f",     [x0],        192, 32, "none", True,  True),
            ("C2_r2_192_vh32_mix20f",     [x0, x1],    192, 32, "none", True,  True),
            ("C3_r2_exact_nb64_vh32",     [x0, x1],     64, 32, "none", True,  True),
            ("C4_r1_nb64_vh16_zero_row",  [x_zero],     64, 16, "none", True,  True),
            # Boundary fail-closed: nb_wqkv < ba.n_out MUST reject
            ("C5_r2_reject_nb32_lt_64",   [x0, x1],     32, 32, "none", False, False),
            # Distinct falsifying witnesses (lazy DevOps blind spots)
            ("W1_unguarded_nb32_nan",     [x0, x1],     32, 32, "unguarded_small_nb", True, False),
            ("W2_wrong_row_stride_64",    [x0, x1],    192, 32, "wrong_row_stride_64", True, False),
            ("W3_tid_zero_collapse",      [x0],        192, 32, "tid_zero_collapse",  True, False),
            ("W4_r2_pass1_before_swap",   [x0, x1],    192, 32, "pass1_before_swap",  True, False),
            ("W5_fast_expf_ulp_drift",    [x0, x1],    192, 32, "fast_expf",          True, False),
        ]

        for cid, x_rows, nb_wqkv, vh, defect, exp_ok, exp_exact in cct_rows:
            with self.subTest(case=cid):
                ref_b, ref_a = sim_gdn_mixed2_beta_alpha_ref(
                    x_rows, ba_tiles, ba_scales, ba_wsums, ba_os, vh, dt_mix, a_mix,
                )
                ok, got_b, got_a = sim_gdn_mixed2_beta_alpha_192cta(
                    x_rows, nb_wqkv, ba_tiles, ba_scales, ba_wsums, ba_os, vh, dt_mix, a_mix,
                    defect=defect,
                )
                self.assertEqual(ok, exp_ok, f"{cid}: unexpected launch acceptance")
                if not ok:
                    continue
                all_finite = all(math.isfinite(v) for v in got_b + got_a)
                bit_exact = (
                    all_finite
                    and [f32_bits(v) for v in got_b] == [f32_bits(v) for v in ref_b]
                    and [f32_bits(v) for v in got_a] == [f32_bits(v) for v in ref_a]
                )
                self.assertEqual(bit_exact, exp_exact, f"{cid}: 0-ULP parity mismatch (all_finite={all_finite})")

    # --- 2. Oracle 2 & CCT Table 2: GR r2 VGPR-trimmed 0-ULP & WAR witnesses (R04 x R05) ---
    def test_02_cct_oracle_gr_r2_0ulp_and_war_witnesses(self) -> None:
        rng = random.Random(20261212)
        r_io = [[f32(rng.uniform(-2.0, 2.0)) for _ in range(2048)] for _ in range(4)]
        block_out = [[f32(rng.uniform(-1.5, 1.5)) for _ in range(2048)] for _ in range(4)]
        prev_inj = [f32(rng.uniform(-4.0, 4.0)) for _ in range(4)]
        w_norm = [f32(rng.uniform(0.5, 1.8)) for _ in range(2048)]
        w_smooth = [f32(rng.uniform(0.3, 3.0)) for _ in range(2048)]
        w_rows = [[rng.randint(1, 254) for _ in range(2048)] for _ in range(64)]
        w_tiles, _ = pack_u8_contig64_weights(w_rows)

        # Compact CCT Table 2: (case_id, rows, write_prev, use_smooth, defect, expect_grxn_exact, expect_part_exact)
        cct_rows = [
            ("G1_r1_nowp_nosm",       1, False, False, "none",                  True,  True),
            ("G2_r2_wp_smooth",       2, True,  True,  "none",                  True,  True),
            ("G3_r3_odd_tail_wp",     3, True,  True,  "none",                  True,  True),
            ("G4_r4_nowp_smooth",     4, False, True,  "none",                  True,  True),
            # Distinct falsifying witnesses
            ("W1_swrms_war_early",    2, True,  False, "s_wrms_war_early_park", False, False),
            ("W2_wp_step_drift",      2, True,  False, "wp_step_drift",         True,  False),
            ("W3_cf03_smooth_grxn",   2, True,  True,  "cf03_smooth_before_grxn", False, True),
        ]

        for cid, rows, wp, use_sm, defect, exp_grxn, exp_part in cct_rows:
            with self.subTest(case=cid):
                sm = w_smooth if use_sm else None
                ref_xn, ref_p = sim_gr_r2_kernel(
                    r_io, block_out, prev_inj, w_norm, sm, w_tiles, rows, ks=1, sub_g=2, write_prev=wp, eps=1e-6,
                )
                got_xn, got_p = sim_gr_r2_kernel(
                    r_io, block_out, prev_inj, w_norm, sm, w_tiles, rows, ks=1, sub_g=2, write_prev=wp, eps=1e-6,
                    defect=defect,
                )
                grxn_exact = [[f32_bits(v) for v in row] for row in got_xn] == [[f32_bits(v) for v in row] for row in ref_xn]
                part_exact = [[f32_bits(v) for v in row] for row in got_p] == [[f32_bits(v) for v in row] for row in ref_p]
                self.assertEqual((grxn_exact, part_exact), (exp_grxn, exp_part), f"{cid}: unexpected parity signature")

    # --- 3. Oracle 3 & CCT Table 3: router_shgate_inline_rN<4> 4-Pass sx[512] & full 2048 xn_u32_out (R06 x R07 x R08) ---
    def test_03_cct_oracle_router_r4_4pass_xn_u32_out_and_witnesses(self) -> None:
        rng = random.Random(20261213)
        xn_all = [[f32(rng.uniform(-3.0, 3.0)) for _ in range(2048)] for _ in range(8)]
        xn_all[2] = [f32(0.0)] * 2048  # zero-row edge case inside rows=3/4/5!
        w_rows = [[rng.randint(1, 254) for _ in range(2048)] for _ in range(64)]
        w64_tiles, w_sums = pack_u8_contig64_weights(w_rows)
        w_scales = [f32(rng.uniform(0.001, 0.01)) for _ in range(64)]
        w_shgate = [f32(rng.uniform(-0.5, 0.5)) for _ in range(2048)]
        rscale = f32(0.875)

        # Compact CCT Table 3: (case_id, rows, n_expert, defect, expect_exc, expect_xn_exact, expect_rl_exact, expect_canary)
        cct_rows = [
            # Faithful 4-Pass K-Quarter across all row counts (including odd tails 3, 5, 7 & non-multiple n_expert=60)
            ("R1_rows3_tail_zero_e64",    3, 64, "none",                   False, True,  True,  True),
            ("R2_rows4_full_e64",         4, 64, "none",                   False, True,  True,  True),
            ("R3_rows5_2ctay_e60",        5, 60, "none",                   False, True,  True,  True),
            ("R4_rows7_2ctay_e64",        7, 64, "none",                   False, True,  True,  True),
            ("R5_rows8_2ctay_e64",        8, 64, "none",                   False, True,  True,  True),
            # Distinct adversarial witnesses
            ("W1_drop_q1_q2_q3",          4, 64, "drop_q1_q2_q3",          False, False, True,  True),
            ("W2_swap_q1_q2",             4, 64, "swap_q1_q2",             False, False, True,  True),
            ("W3_rows3_clobber_canary",   3, 64, "missing_tail_row_guard", False, True,  True,  False),
            ("W4_sk8_stride512_oob",      4, 64, "legacy_stride512_oob",   True,  False, False, False),
            ("W5_sk8_legacy_kt_oob",      4, 64, "legacy_kt_oob",          True,  False, False, False),
        ]

        for cid, rows, n_exp, defect, exp_exc, exp_xn, exp_rl, exp_canary in cct_rows:
            with self.subTest(case=cid):
                ref_u32, ref_sc, ref_su, ref_rl, ref_sg = sim_router_shgate_r4_ref_1pass(
                    xn_all[:rows], w64_tiles, w_scales, w_sums, w_shgate, rscale, n_exp,
                )
                if exp_exc:
                    with self.assertRaises(IndexError, msg=f"{cid}: expected sm.sx[512] OOB exception"):
                        sim_router_shgate_r4_4pass_sx512(
                            xn_all[:rows], w64_tiles, w_scales, w_sums, w_shgate, rscale, n_exp, defect=defect,
                        )
                    continue
                got_u32, got_sc, got_su, got_rl, got_sg, canary_ok = sim_router_shgate_r4_4pass_sx512(
                    xn_all[:rows], w64_tiles, w_scales, w_sums, w_shgate, rscale, n_exp, defect=defect,
                )
                xn_exact = (got_u32 == ref_u32) and ([f32_bits(v) for v in got_sc] == [f32_bits(v) for v in ref_sc]) and (got_su == ref_su)
                rl_exact = ([f32_bits(v) for v in got_rl] == [f32_bits(v) for v in ref_rl]) and ([f32_bits(v) for v in got_sg] == [f32_bits(v) for v in ref_sg])
                self.assertEqual((xn_exact, rl_exact, canary_ok), (exp_xn, exp_rl, exp_canary), f"{cid}: unexpected signature")

    # --- 4. Closed-Loop Meta-QA: 3 Valid Golden Styles (0% False Positives) ---
    def test_04_meta_qa_goldens_zero_false_positives(self) -> None:
        self.assertNotEqual(GOLDEN_STYLE_C, GOLDEN_STYLE_A, "GOLDEN_STYLE_C replacement must be active")
        for name, src in (
            ("GOLDEN_STYLE_A", GOLDEN_STYLE_A),
            ("GOLDEN_STYLE_B", GOLDEN_STYLE_B),
            ("GOLDEN_STYLE_C", GOLDEN_STYLE_C),
        ):
            with self.subTest(golden=name):
                errs = audit_all(src)
                self.assertEqual(errs, [], f"{name} triggered false positives:\n  " + "\n  ".join(errs))

    # --- 5. Closed-Loop Meta-QA: 27 Single-Point Adversarial Mutants (100% Kill Rate) ---
    def test_05_meta_qa_27_mutants_100pct_kill(self) -> None:
        killed = 0
        for mut in MUTANTS_27:
            with self.subTest(mutant=mut.mid):
                self.assertIn(mut.old, GOLDEN_STYLE_A, f"{mut.mid}: anchor not found in GOLDEN_STYLE_A")
                mutated = GOLDEN_STYLE_A.replace(mut.old, mut.new, mut.count)
                self.assertNotEqual(mutated, GOLDEN_STYLE_A, f"{mut.mid}: no-op mutation")
                errs = audit_all(mutated)
                matched = [e for e in errs if e.startswith(mut.req_prefix)]
                self.assertTrue(
                    matched,
                    f"{mut.mid}: SURVIVED! Expected error prefixed `{mut.req_prefix}`, got {errs}",
                )
                killed += 1
        self.assertEqual(killed, len(MUTANTS_27))

    # --- 6..8. Live Repository Audits against `features/grouped-moe/src/imma_repack.hip` ---
    def test_06_live_repo_gdn_mixed2_192cta(self) -> None:
        src = REPACK_PATH.read_text(encoding="utf-8")
        errs = audit_group1_gdn_mixed2_192cta(src)
        self.assertEqual(errs, [], "Live imma_repack.hip failed Group 1 (R01..R03):\n  " + "\n  ".join(errs))

    def test_07_live_repo_gr_r2_vgpr64(self) -> None:
        src = REPACK_PATH.read_text(encoding="utf-8")
        errs = audit_group2_gr_r2_vgpr64(src)
        self.assertEqual(errs, [], "Live imma_repack.hip failed Group 2 (R04..R05):\n  " + "\n  ".join(errs))

    def test_08_live_repo_router_shgate_r4_3kb(self) -> None:
        src = REPACK_PATH.read_text(encoding="utf-8")
        errs = audit_group3_router_shgate_r4_3kb(src)
        self.assertEqual(errs, [], "Live imma_repack.hip failed Group 3 (R06..R08):\n  " + "\n  ".join(errs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
