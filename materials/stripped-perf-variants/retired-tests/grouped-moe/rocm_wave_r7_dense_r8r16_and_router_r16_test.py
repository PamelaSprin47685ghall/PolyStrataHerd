#!/usr/bin/env python3
"""
Adversarial TDD Contract & Verification Suite for Wave R7:
  ROCm Dense U4/U8 R=8/R=16 Compact-LDS Kernels + Shared GU R=8 + Router fast_rN rows<=16 (gfx1030)

Ordered Requirements (N = 5, preserving precedence):
  1. R1_U4_DENSE_R8_R16_COMPACT_LDS (`features/grouped-moe/src/imma_u4_experts.hip`)
       - 4-mode preprocessor balance audit (HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, CUDA_CXX_HOST).
       - `imma_u4_c64_fw_rN_kernel<THREADS, USE_SX, R, SX_STRIDE = 1024>` supports R in {2, 4, 8, 16}
         and SX_STRIDE in {512, 1024}, sizing `smem[USE_SX ? (R * SX_STRIDE) : 1]` (never hardcoded
         `R * 1024`), clamping out-of-range input rows to `row_base`, and guarding every output write
         with `row_base + r < rows`.
       - USE_SX / LDS safety invariants:
           * `SX_STRIDE == 512` MUST ONLY be dispatched when `n_in <= 2048` (k_u32 <= 512; prevents
             silent SMEM overwrite on n_in == 4096).
           * `<..., true, 16, 1024>` is STRICTLY FORBIDDEN (64 KiB LDS CU overflow).
           * `n_in > 4096` MUST dispatch `USE_SX == false`.
       - HIP `imma_u4_dense_decode_prequant` AND `imma_u4_dense_prefill` both route via compact-LDS
         R=16 (`rows >= 9 && n_in <= 2048 && n_pad >= 2048 && (n_pad / 64) >= 32`, y_blocks =
         `(rows + 15) / 16`), R=8 (`rows >= 5`, y_blocks = `(rows + 7) / 8`), and R=4 (`rows <= 4`,
         y_blocks = `(rows + 3) / 4`).
       - MUSA zero-regression: `MUSA_DEVICE` MUST NOT instantiate `R=8`/`R=16` on `imma_u4_c64_fw_rN_kernel`
         and default `SX_STRIDE = 1024` preserves all MUSA call sites unchanged.
       - 0-ULP bit-exact Python oracle across `rows in {5, 7, 8, 9, 13, 15, 16}` with tail-row canary
         buffers verifying zero out-of-bounds writes.

  2. R2_SHARED_GU_R8 (`features/grouped-moe/src/imma_u4_experts.hip`)
       - `imma_u4_shared_gu_swiglu_fw128_r4_kernel<bool USE_SX, int R = 4>` supports R in {4, 8},
         computes `row_base = int(blockIdx.y) * R` (never hardcoded `* 4`), sizes
         `sx[USE_SX ? (R * 512) : 1]`, loads `wg_u4`/`wu_u4` once per K-tile across all R rows,
         and guards every `h_buf` write with `r_idx < rows` / `if (r_idx >= rows) return;`.
       - HIP `imma_u4_shared_gate_up_swiglu` dispatches R=8 with `grid.y = (rows + 7) / 8` for
         `rows >= 5` and retains R=4 with `grid.y = (rows + 3) / 4` for `rows <= 4`, gating
         `USE_SX = true` strictly on `n_in <= 2048`. MUSA path untouched.
       - 0-ULP bit-exact Python SwiGLU + clamp oracle across `rows in {1, 4, 5, 7, 8, 9, 13, 15, 16}`.

  3. R3_U8_DENSE_R8_R16_COMPACT_LDS (`features/grouped-moe/src/imma_repack.hip`)
       - Isomorphic safety, compact-LDS, tail-row guard, decode+prefill (`imma_u8_decode_prequant`
         AND `imma_u8_prefill_multi`) routing, MUSA 0-regression, and 0-ULP Python oracle for
         `imma_u8_c64_fw_rN_kernel<THREADS, USE_SX, R, SX_STRIDE = 1024>`.

  4. R4_ROUTER_R16_AND_LIVE_GFX1030_ISA (`imma_repack.hip` + `imma_u4_experts.hip`)
       - `imma_u8_router_and_shgate` widens inline/fast Router path to `rows <= 16` under HIP while
         keeping MUSA strictly at `rows <= 8`.
       - Preserves `codes_b + sc_b + su_b <= x_scratch_bytes` byte-budget guard (`rows=16` requires
         32,896 B <= 896 KiB; falsifies 32,768 B under-allocation), `rgrid(grid_x, (rows + 3) / 4)`
         covering all 16 rows, `out_cx` writeback, and 6-pointer `blockIdx.y * R` shifting in BOTH
         `imma_u8_router_shgate_fast_rN_kernel` and `imma_u8_router_shgate_inline_rN_kernel`.
       - Live `/opt/rocm/bin/hipcc --offload-arch=gfx1030 -std=c++20 -O3 --cuda-device-only -S`
         audit on both `.hip` translation units verifying every new R=8/R=16 kernel + Router fast_rN
         emits: `private_segment_fixed_size == 0` (zero VGPR spill), `group_segment_fixed_size <= 32768`,
         `flat_load_dwordx4 == 0`, and `v_dot4_u32_u8 > 0`.

  5. R5_ADVERSARIAL_20_MUTANT_KILL_MATRIX
       - 0 false positives on canonical golden fixtures.
       - 20/20 targeted single-fault adversarial mutants killed by exact rule prefix.

Algorithm G Coordinate Axes:
  - Build mode axis   : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, CUDA_CXX_HOST}
  - Row count axis    : {1, 2, 4, 5, 7, 8, 9, 12, 13, 15, 16, 17, 32}
  - K-dimension axis  : {512, 2048, 4096, 6144}
  - N-padded axis     : {512, 1024, 2048, 4096, 6144}
  - Scratch byte axis : {32768, 32896, 917504} (exact 16-row router scratch boundary!)

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r7_dense_r8r16_and_router_r16_test.py -v
"""

from __future__ import annotations

import math
import os
import random
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
HIP_COMPAT = REPO_ROOT / "third_party" / "upstream" / "engine" / "include" / "strata" / "hip_compat"

SRC_U4_EXP = GM_SRC / "imma_u4_experts.hip"
SRC_REPACK = GM_SRC / "imma_repack.hip"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_U4_DENSE_R8_R16_COMPACT_LDS",
    "R2_SHARED_GU_R8",
    "R3_U8_DENSE_R8_R16_COMPACT_LDS",
    "R4_ROUTER_R16_AND_LIVE_GFX1030_ISA",
    "R5_ADVERSARIAL_20_MUTANT_KILL_MATRIX",
)

MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIPCC__": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
        "__AMDGCN__": 1,
    },
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
        "STRATA_ENABLE_MUSA": 1,
    },
    "CUDA_CXX_HOST": {
        "STRATA_USE_CUDA": 1,
    },
}


@dataclass(frozen=True)
class Finding:
    rule: str
    file: str
    detail: str


# ---------------------------------------------------------------------------
# Comment stripper & strict-balance 4-mode C++ conditional preprocessor
# ---------------------------------------------------------------------------
def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str = False
    in_chr = False
    while i < n:
        c = src[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
            i += 1
        elif c == "'":
            in_chr = True
            out.append(c)
            i += 1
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


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    s = re.sub(r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)", lambda m: "1" if m.group(1) in macros else "0", expr)
    s = re.sub(r"defined\s+([A-Za-z_]\w*)", lambda m: "1" if m.group(1) in macros else "0", s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"(?<![=!<>])!(?!=)", " not ", s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)

    def repl_id(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(macros.get(tok, 0))

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl_id, s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_mode(src: str, base_macros: Dict[str, int]) -> Tuple[str, List[str]]:
    clean = strip_comments(src)
    lines = clean.splitlines()
    # Join backslash-continued directive lines
    joined: List[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        while ln.rstrip().endswith("\\") and i + 1 < len(lines):
            ln = ln.rstrip()[:-1] + " " + lines[i + 1].lstrip()
            i += 1
        joined.append(ln)
        i += 1

    macros = dict(base_macros)
    # Stack entries: (parent_active, branch_active, any_branch_taken)
    stack: List[Tuple[bool, bool, bool]] = []
    out: List[str] = []
    errors: List[str] = []

    def is_active() -> bool:
        return all(b for _, b, _ in stack)

    for idx, ln in enumerate(joined, 1):
        m = re.match(r"^\s*#\s*(ifdef|ifndef|if|elif|else|endif|define|undef)\b(.*)$", ln)
        if not m:
            if is_active():
                out.append(ln)
            continue
        kind, rest = m.group(1), m.group(2).strip()
        if kind == "ifdef":
            pa = is_active()
            tok = rest.split()[0] if rest.split() else ""
            cond = (tok in macros) if pa else False
            stack.append((pa, cond, cond))
        elif kind == "ifndef":
            pa = is_active()
            tok = rest.split()[0] if rest.split() else ""
            cond = (tok not in macros) if pa else False
            stack.append((pa, cond, cond))
        elif kind == "if":
            pa = is_active()
            cond = _eval_pp_expr(rest, macros) if pa else False
            stack.append((pa, cond, cond))
        elif kind == "elif":
            if not stack:
                errors.append(f"line {idx}: #elif without #if")
                continue
            pa, _, taken = stack.pop()
            cond = (pa and (not taken) and _eval_pp_expr(rest, macros))
            stack.append((pa, cond, taken or cond))
        elif kind == "else":
            if not stack:
                errors.append(f"line {idx}: #else without #if")
                continue
            pa, _, taken = stack.pop()
            cond = pa and (not taken)
            stack.append((pa, cond, True))
        elif kind == "endif":
            if not stack:
                errors.append(f"line {idx}: #endif without #if")
                continue
            stack.pop()
        elif kind == "define" and is_active():
            dm = re.match(r"^([A-Za-z_]\w*)(?:\s+(.*))?$", rest)
            if dm and "(" not in rest.split()[0]:
                val_s = (dm.group(2) or "1").strip()
                try:
                    val = int(re.sub(r"[uUlL]+$", "", val_s), 0)
                except ValueError:
                    val = 1
                macros[dm.group(1)] = val
        elif kind == "undef" and is_active():
            tok = rest.split()[0] if rest.split() else ""
            macros.pop(tok, None)

    if stack:
        errors.append(f"unclosed #if blocks: {len(stack)}")
    return "\n".join(out), errors


def extract_function_with_header(src: str, name: str) -> Optional[Tuple[str, str]]:
    """Return (header_including_template, body_inside_braces) for a C++/HIP function definition."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        # Walk forward past parameter list
        i = m.end() - 1
        depth = 0
        n = len(src)
        while i < n:
            if src[i] == "(":
                depth += 1
            elif src[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if depth != 0:
            continue
        # Skip qualifiers (noexcept, const, -> type) until '{' or ';'
        j = i + 1
        while j < n and src[j] not in "{;":
            j += 1
        if j >= n or src[j] != "{":
            continue
        # Ensure this is not a call inside an expression (check previous non-space token before name)
        k = m.start() - 1
        while k >= 0 and src[k].isspace():
            k -= 1
        if k >= 0 and src[k] in "=,(+-*/&|?:!>":
            continue
        # Grab header backwards up to preceding '}' or ';' or start of file
        h_start = m.start()
        while h_start > 0 and src[h_start - 1] not in "};":
            h_start -= 1
        header = src[h_start:j].strip()
        # Extract balanced brace body
        bdepth = 0
        p = j
        while p < n:
            if src[p] == "{":
                bdepth += 1
            elif src[p] == "}":
                bdepth -= 1
                if bdepth == 0:
                    return header, src[j + 1 : p]
            p += 1
    return None


def extract_function_body(src: str, name: str) -> Optional[str]:
    res = extract_function_with_header(src, name)
    return res[1] if res else None


def resolve_dispatch_body_with_helpers(src: str, fn_name: str, helper_prefix: str) -> Optional[str]:
    """Return function body concatenated with any called local helper definitions matching helper_prefix."""
    body = extract_function_body(src, fn_name)
    if body is None:
        return None
    seen = {fn_name}
    parts = [body]
    queue = [body]
    pat = re.compile(rf"\b({re.escape(helper_prefix)}[A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\(")
    while queue:
        cur = queue.pop()
        for m in pat.finditer(cur):
            hname = m.group(1)
            if hname in seen:
                continue
            seen.add(hname)
            hbody = extract_function_body(src, hname)
            if hbody is not None:
                parts.append(f"\n/* HELPER:{hname} */\n" + hbody)
                queue.append(hbody)
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Semantic Kernel Launch Parser (extracts <THREADS, USE_SX, R, SX_STRIDE> + grid)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DenseLaunchSite:
    threads: int
    use_sx: bool
    r: int
    sx_stride: int
    grid_expr: str
    context_before: str


def find_dense_c64_launches(code: str, kernel_name: str) -> List[DenseLaunchSite]:
    out: List[DenseLaunchSite] = []
    pat = re.compile(
        rf"\b{re.escape(kernel_name)}\s*<\s*([^>]+?)\s*>\s*<<<\s*([^,]+?)\s*,",
        re.S,
    )
    for m in pat.finditer(code):
        targs = [a.strip() for a in m.group(1).split(",")]
        if len(targs) not in (3, 4):
            continue
        try:
            threads = int(targs[0])
            use_sx = {"true": True, "false": False}[targs[1]]
            r = int(targs[2])
            sx_stride = int(targs[3]) if len(targs) == 4 else 1024
        except (ValueError, KeyError):
            continue
        ctx_start = max(0, m.start() - 1200)
        out.append(
            DenseLaunchSite(
                threads=threads,
                use_sx=use_sx,
                r=r,
                sx_stride=sx_stride,
                grid_expr=m.group(2).strip(),
                context_before=code[ctx_start : m.start()],
            )
        )
    return out


# ---------------------------------------------------------------------------
# Static & Semantic Contract Auditors (R1, R2, R3, R4)
# ---------------------------------------------------------------------------
def _audit_dense_kernel_and_dispatch(
    *,
    hip_dev: str,
    musa_dev: str,
    file_label: str,
    req_prefix: str,
    kernel_name: str,
    decode_fn: str,
    prefill_fn: str,
    helper_prefix: str,
) -> List[Finding]:
    findings: List[Finding] = []

    # 1) Kernel header & body checks under HIP_DEVICE
    kinfo = extract_function_with_header(hip_dev, kernel_name)
    if kinfo is None:
        return [Finding(f"{req_prefix}_KERNEL_MISSING", file_label, f"{kernel_name} missing in HIP_DEVICE")]
    khdr, kbody = kinfo

    # Template must have default SX_STRIDE = 1024 so MUSA 3-arg calls keep 0-regression
    if not re.search(r"int\s+SX_STRIDE\s*=\s*1024", khdr):
        findings.append(
            Finding(
                f"{req_prefix}_SX_STRIDE_DEFAULT",
                file_label,
                f"{kernel_name} must declare 4th template parameter `int SX_STRIDE = 1024`",
            )
        )
    # static_assert must allow R in {2,4,8,16} and SX_STRIDE in {512,1024}
    for rv in (2, 4, 8, 16):
        if not re.search(rf"\bR\s*==\s*{rv}\b", kbody):
            findings.append(
                Finding(
                    f"{req_prefix}_R_SUPPORT_{rv}",
                    file_label,
                    f"{kernel_name} missing static_assert/support for R == {rv}",
                )
            )
    if not (re.search(r"\bSX_STRIDE\s*==\s*512\b", kbody) and re.search(r"\bSX_STRIDE\s*==\s*1024\b", kbody)):
        findings.append(
            Finding(
                f"{req_prefix}_SX_STRIDE_ASSERT",
                file_label,
                f"{kernel_name} must static_assert SX_STRIDE == 512 || SX_STRIDE == 1024",
            )
        )
    # SMEM MUST be parameterized by SX_STRIDE (never hardcoded R * 1024!)
    if not re.search(r"__shared__[^;]*\[\s*USE_SX\s*\?\s*\(\s*R\s*\*\s*SX_STRIDE\s*\)\s*:\s*1\s*\]", kbody):
        findings.append(
            Finding(
                f"{req_prefix}_SMEM_STRIDE",
                file_label,
                f"{kernel_name} must size smem with `USE_SX ? (R * SX_STRIDE) : 1` (never hardcoded R * 1024)",
            )
        )
    if re.search(r"smem\s*\[\s*(?:1024|2048|3072)\s*\+", kbody):
        findings.append(
            Finding(
                f"{req_prefix}_SMEM_HARDCODED_OFFSET",
                file_label,
                f"{kernel_name} still uses hardcoded 1024/2048/3072 smem offset instead of r * SX_STRIDE",
            )
        )
    # Tail-row input clamp + output write guard (prevent OOB read/write when rows % R != 0)
    has_in_clamp = bool(
        re.search(r"row_base\s*\+\s*\w+\s*<\s*rows\s*\)?\s*\?", kbody)
        or re.search(r"\b(\w+)\s*=\s*row_base\s*\+\s*\w+\s*;[^;]*\1\s*<\s*rows\s*\)?\s*\?", kbody)
    )
    if not has_in_clamp:
        findings.append(
            Finding(
                f"{req_prefix}_TAIL_INPUT_CLAMP",
                file_label,
                f"{kernel_name} missing `row_base + r < rows ? ... : row_base` safe input clamp",
            )
        )
    has_out_guard = bool(
        re.search(r"if\s*\([^)]*row_base\s*\+\s*\w+\s*<\s*rows[^)]*\)", kbody)
        or re.search(r"if\s*\([^)]*rows\s*>\s*row_base\s*\+\s*\w+[^)]*\)", kbody)
        or re.search(
            r"\b(\w+)\s*=\s*row_base\s*\+\s*\w+\s*;\s*if\s*\([^)]*(?:\1\s*<\s*rows|rows\s*>\s*\1)[^)]*\)",
            kbody,
        )
    )
    if not has_out_guard:
        findings.append(
            Finding(
                f"{req_prefix}_TAIL_OUT_GUARD",
                file_label,
                f"{kernel_name} missing `row_base + r < rows` output write guard (tail rows OOB!)",
            )
        )

    # 2) Dispatch checks on BOTH decode_fn and prefill_fn under HIP_DEVICE
    for role_tag, fn_name in (("DECODE", decode_fn), ("PREFILL", prefill_fn)):
        dbody = resolve_dispatch_body_with_helpers(hip_dev, fn_name, helper_prefix)
        if dbody is None:
            findings.append(Finding(f"{req_prefix}_{role_tag}_MISSING", file_label, f"{fn_name} missing in HIP_DEVICE"))
            continue
        launches = find_dense_c64_launches(dbody, kernel_name)
        if not launches:
            findings.append(
                Finding(f"{req_prefix}_{role_tag}_NO_LAUNCH", file_label, f"{fn_name} has no {kernel_name} launches")
            )
            continue

        # Must have R=16 (<256, true, 16, 512>), R=8 (sx=512, sx=1024, use_sx=false), and R=4
        r16_sites = [L for L in launches if L.r == 16]
        r8_sites = [L for L in launches if L.r == 8]
        r4_sites = [L for L in launches if L.r == 4]

        if not any(L.threads == 256 and L.use_sx and L.sx_stride == 512 for L in r16_sites):
            findings.append(
                Finding(
                    f"{req_prefix}_{role_tag}_R16_MISSING",
                    file_label,
                    f"{fn_name} missing HIP R=16 compact-LDS launch `<256, true, 16, 512>`",
                )
            )
        if not any(L.use_sx and L.sx_stride == 512 for L in r8_sites):
            findings.append(
                Finding(
                    f"{req_prefix}_{role_tag}_R8_SX512_MISSING",
                    file_label,
                    f"{fn_name} missing HIP R=8 SX_STRIDE=512 launch",
                )
            )
        if not any(L.use_sx and L.sx_stride == 1024 for L in r8_sites):
            findings.append(
                Finding(
                    f"{req_prefix}_{role_tag}_R8_SX1024_MISSING",
                    file_label,
                    f"{fn_name} missing HIP R=8 SX_STRIDE=1024 launch (for 2048 < n_in <= 4096)",
                )
            )
        if not any((not L.use_sx) for L in r8_sites):
            findings.append(
                Finding(
                    f"{req_prefix}_{role_tag}_R8_NOSX_MISSING",
                    file_label,
                    f"{fn_name} missing HIP R=8 USE_SX=false launch (for n_in > 4096)",
                )
            )
        if not r4_sites:
            findings.append(
                Finding(
                    f"{req_prefix}_{role_tag}_R4_MISSING",
                    file_label,
                    f"{fn_name} missing HIP R=4 launch for rows <= 4",
                )
            )

        # Safety invariant 1: FORBID <*, true, 16, 1024> (64 KiB CU LDS overflow!)
        for L in launches:
            if L.use_sx and (L.r * L.sx_stride * 4) > 32768:
                findings.append(
                    Finding(
                        f"{req_prefix}_{role_tag}_LDS_OVERFLOW",
                        file_label,
                        f"{fn_name} launches <{L.threads},{L.use_sx},{L.r},{L.sx_stride}> requiring "
                        f"{L.r * L.sx_stride * 4} B LDS (> 32 KiB cap!)",
                    )
                )

        # Safety invariant 2: Every SX_STRIDE==512 USE_SX==true launch MUST be guarded by n_in/k <= 2048
        # (and NEVER guarded by <= 4096!)
        for L in launches:
            if L.use_sx and L.sx_stride == 512:
                # Inspect the tightest preceding `if (...)` condition on n_in / k
                near = L.context_before[-500:]
                has_le_2048 = bool(re.search(r"\b(?:n_in|w\.n_in|k)\s*<=\s*2048\b", near))
                bad_le_4096 = bool(
                    re.search(r"\bif\s*\([^)]*(?:n_in|w\.n_in|k)\s*<=\s*4096[^)]*\)\s*\{[^}]*$", near)
                )
                if (not has_le_2048) or bad_le_4096:
                    findings.append(
                        Finding(
                            f"{req_prefix}_{role_tag}_SX512_GUARD_BUG",
                            file_label,
                            f"{fn_name} dispatches SX_STRIDE=512 without strict `n_in/k <= 2048` guard "
                            f"(SMEM overwrite risk for n_in=4096!)",
                        )
                    )

        # Safety invariant 3: R=16 dispatch MUST guard rows>=9, n_in/k<=2048, n_pad>=2048 (and blocks_x>=32),
        # and compute y_blocks with `(rows + 15) / 16` (or `>> 4`)
        for L in r16_sites:
            near = L.context_before[-600:]
            has_r9 = bool(re.search(r"\b(?:rows|cx\.rows)\s*(?:>=\s*9|>\s*8)\b", near))
            has_k2048 = bool(re.search(r"\b(?:n_in|w\.n_in|k)\s*<=\s*2048\b", near))
            # Wave R20-2A single-launch wo_r16_mode==1 uses grid(n_pad/32, 1u) with <128,true,16,512>.
            is_single_launch_wo = (
                L.threads == 128
                and L.r == 16
                and L.sx_stride == 512
                and bool(re.search(r"\bwo_r16_mode\s*==\s*1\b", near))
                and bool(re.search(r",\s*1u\s*\)", L.grid_expr + near))
            )
            has_npad = bool(
                re.search(r"\bn_pad\s*>=\s*(?:2048|16384)\b", near)
                or re.search(r"\(\s*n_pad\s*/\s*64\s*\)\s*>=\s*(?:32|256)\b", near)
                or (is_single_launch_wo and re.search(r"\bn_pad\s*>=\s*1024\b", near))
            )
            has_y16 = bool(
                re.search(r"\(\s*(?:rows|cx\.rows)\s*\+\s*15\s*\)\s*(?:/\s*16|>>\s*4)", near + L.grid_expr)
                or is_single_launch_wo
            )
            if not (has_r9 and has_k2048 and has_npad):
                findings.append(
                    Finding(
                        f"{req_prefix}_{role_tag}_R16_GUARD",
                        file_label,
                        f"{fn_name} R=16 launch missing rows>=9 / n_in<=2048 / n_pad>=2048 guard",
                    )
                )
            if not has_y16:
                findings.append(
                    Finding(
                        f"{req_prefix}_{role_tag}_R16_YBLOCKS",
                        file_label,
                        f"{fn_name} R=16 launch missing `(rows + 15) / 16` y_blocks calculation",
                    )
                )

        # Safety invariant 4: R=8 dispatch MUST guard rows>=5 (or calibrated rows>=16) and use `(rows + 7) / 8`
        r8_near_all = "\n".join(L.context_before[-700:] + " " + L.grid_expr for L in r8_sites)
        if r8_sites:
            has_r5 = bool(re.search(r"\b(?:rows|cx\.rows)\s*(?:>=\s*(?:5|16)|>\s*(?:4|15))\b", r8_near_all))
            has_y8 = bool(re.search(r"\(\s*(?:rows|cx\.rows)\s*\+\s*7\s*\)\s*(?:/\s*8|>>\s*3)", r8_near_all))
            # Detect classic copy-paste bug: setting y_blocks = (rows + 3) / 4 right inside the R=8 branch!
            r8_branch_snippet = r8_sites[0].context_before[-450:]
            bad_y4_in_r8 = bool(
                re.search(
                    r"(?:rows|cx\.rows)\s*(?:>=\s*(?:5|16)|>\s*(?:4|15))[^;]*\b\w+\s*=\s*(?:unsigned\s*)?\(\s*\(\s*(?:rows|cx\.rows)\s*\+\s*3\s*\)\s*/\s*4",
                    r8_branch_snippet,
                    re.S,
                )
            )
            if not has_r5:
                findings.append(
                    Finding(
                        f"{req_prefix}_{role_tag}_R8_GUARD",
                        file_label,
                        f"{fn_name} R=8 launch missing `rows >= 5` guard",
                    )
                )
            if (not has_y8) or bad_y4_in_r8:
                findings.append(
                    Finding(
                        f"{req_prefix}_{role_tag}_R8_YBLOCKS",
                        file_label,
                        f"{fn_name} R=8 launch must use `(rows + 7) / 8` (never copy-pasted `(rows + 3) / 4`!)",
                    )
                )

    # 3) MUSA zero-regression: MUSA_DEVICE MUST NOT launch R=8 or R=16 of `kernel_name`
    musa_launches = find_dense_c64_launches(musa_dev, kernel_name)
    for L in musa_launches:
        if L.r >= 8 or L.sx_stride != 1024:
            findings.append(
                Finding(
                    f"{req_prefix}_MUSA_LEAK",
                    file_label,
                    f"MUSA_DEVICE leaked {kernel_name}<{L.threads},{L.use_sx},{L.r},{L.sx_stride}>",
                )
            )

    return findings


def audit_r1_u4_dense(u4_src: str) -> List[Finding]:
    findings: List[Finding] = []
    modes: Dict[str, str] = {}
    for mname, mmacros in MODES.items():
        pp, errs = preprocess_mode(u4_src, mmacros)
        if errs:
            findings.append(Finding("R1_PP_IMBALANCE", "imma_u4_experts.hip", f"{mname}: {errs}"))
        modes[mname] = pp
    findings.extend(
        _audit_dense_kernel_and_dispatch(
            hip_dev=modes["HIP_DEVICE"],
            musa_dev=modes["MUSA_DEVICE"],
            file_label="imma_u4_experts.hip",
            req_prefix="R1_U4",
            kernel_name="imma_u4_c64_fw_rN_kernel",
            decode_fn="imma_u4_dense_decode_prequant",
            prefill_fn="imma_u4_dense_prefill",
            helper_prefix="launch_u4_c64_fw",
        )
    )
    return findings


def audit_r2_shared_gu(u4_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_dev, errs_h = preprocess_mode(u4_src, MODES["HIP_DEVICE"])
    musa_dev, errs_m = preprocess_mode(u4_src, MODES["MUSA_DEVICE"])
    if errs_h or errs_m:
        findings.append(Finding("R2_PP_IMBALANCE", "imma_u4_experts.hip", f"hip={errs_h} musa={errs_m}"))

    kname = "imma_u4_shared_gu_swiglu_fw128_r4_kernel"
    kinfo = extract_function_with_header(hip_dev, kname)
    if kinfo is None:
        return [Finding("R2_SHGU_KERNEL_MISSING", "imma_u4_experts.hip", f"{kname} missing in HIP_DEVICE")]
    khdr, kbody = kinfo

    if not re.search(r"int\s+R\s*=\s*4", khdr):
        findings.append(
            Finding("R2_SHGU_TEMPLATE_R", "imma_u4_experts.hip", f"{kname} must declare `int R = 4` default template arg")
        )
    if not (re.search(r"\bR\s*==\s*4\b", kbody) and re.search(r"\bR\s*==\s*8\b", kbody)):
        findings.append(
            Finding("R2_SHGU_STATIC_ASSERT_R", "imma_u4_experts.hip", f"{kname} must support R == 4 || R == 8")
        )
    # CRITICAL bug catch: row_base MUST multiply by R, NEVER hardcoded `* 4`!
    if not re.search(r"\brow_base\s*=\s*(?:int\s*\(\s*blockIdx\.y\s*\)|blockIdx\.y)\s*\*\s*R\b", kbody):
        findings.append(
            Finding(
                "R2_SHGU_ROW_BASE_R",
                "imma_u4_experts.hip",
                f"{kname} must compute `row_base = int(blockIdx.y) * R` (hardcoded `* 4` corrupts R=8!)",
            )
        )
    if not re.search(r"__shared__[^;]*\[\s*USE_SX\s*\?\s*\(\s*R\s*\*\s*512\s*\)\s*:\s*1\s*\]", kbody):
        findings.append(
            Finding("R2_SHGU_SMEM_R512", "imma_u4_experts.hip", f"{kname} must size `sx[USE_SX ? (R * 512) : 1]`")
        )
    if not re.search(r"if\s*\(\s*r_idx\s*>=\s*rows\s*\)\s*return\s*;|if\s*\(\s*r_idx\s*<\s*rows\s*\)", kbody):
        findings.append(
            Finding("R2_SHGU_EMIT_GUARD", "imma_u4_experts.hip", f"{kname} emit must guard `r_idx < rows` / `r_idx >= rows`")
        )

    # Dispatch checks in imma_u4_shared_gate_up_swiglu (HIP)
    dbody = extract_function_body(hip_dev, "imma_u4_shared_gate_up_swiglu")
    if dbody is None:
        findings.append(Finding("R2_SHGU_DISPATCH_MISSING", "imma_u4_experts.hip", "imma_u4_shared_gate_up_swiglu missing"))
    else:
        r8_pat = re.compile(rf"{kname}\s*<\s*(true|false)\s*,\s*8\s*>\s*<<<\s*([^,]+),")
        r4_pat = re.compile(rf"{kname}\s*<\s*(true|false)(?:\s*,\s*4)?\s*>\s*<<<\s*([^,]+),")
        r8_hits = list(r8_pat.finditer(dbody))
        r4_hits = list(r4_pat.finditer(dbody))
        r8_sx = {m.group(1) for m in r8_hits}
        if r8_sx != {"true", "false"}:
            findings.append(
                Finding(
                    "R2_SHGU_R8_DISPATCH_MISSING",
                    "imma_u4_experts.hip",
                    f"imma_u4_shared_gate_up_swiglu must dispatch both `<true, 8>` and `<false, 8>` (got {sorted(r8_sx)})",
                )
            )
        if not r4_hits:
            findings.append(
                Finding("R2_SHGU_R4_DISPATCH_MISSING", "imma_u4_experts.hip", "imma_u4_shared_gate_up_swiglu missing R=4 dispatch")
            )
        if r8_hits:
            ctx = dbody[max(0, r8_hits[0].start() - 400) : r8_hits[0].start()]
            has_r5 = bool(re.search(r"\brows\s*(?:>=\s*5|>\s*4)\b", ctx))
            has_y8 = bool(re.search(r"\(\s*rows\s*\+\s*7\s*\)\s*(?:/\s*8|>>\s*3)", ctx + r8_hits[0].group(2)))
            bad_y4 = bool(
                re.search(r"\brows\s*(?:>=\s*5|>\s*4)[^;]*\(\s*rows\s*\+\s*3\s*\)\s*/\s*4", ctx, re.S)
            )
            has_nin = bool(re.search(r"\bw_gate\.n_in\s*<=\s*2048\b", ctx))
            if not has_r5:
                findings.append(Finding("R2_SHGU_R8_GUARD", "imma_u4_experts.hip", "Shared GU R=8 missing `rows >= 5` guard"))
            if (not has_y8) or bad_y4:
                findings.append(
                    Finding(
                        "R2_SHGU_R8_YBLOCKS",
                        "imma_u4_experts.hip",
                        "Shared GU R=8 must use `(rows + 7) / 8` (not `(rows + 3) / 4`!)",
                    )
                )
            if not has_nin:
                findings.append(
                    Finding("R2_SHGU_USE_SX_GUARD", "imma_u4_experts.hip", "Shared GU USE_SX=true must guard `w_gate.n_in <= 2048`")
                )

    # MUSA zero-regression: ROCm-only kernel must not appear in MUSA_DEVICE
    if kname in musa_dev:
        findings.append(Finding("R2_SHGU_MUSA_LEAK", "imma_u4_experts.hip", f"{kname} leaked into MUSA_DEVICE"))
    return findings


def audit_r3_u8_dense(repack_src: str) -> List[Finding]:
    findings: List[Finding] = []
    modes: Dict[str, str] = {}
    for mname, mmacros in MODES.items():
        pp, errs = preprocess_mode(repack_src, mmacros)
        if errs:
            findings.append(Finding("R3_PP_IMBALANCE", "imma_repack.hip", f"{mname}: {errs}"))
        modes[mname] = pp
    findings.extend(
        _audit_dense_kernel_and_dispatch(
            hip_dev=modes["HIP_DEVICE"],
            musa_dev=modes["MUSA_DEVICE"],
            file_label="imma_repack.hip",
            req_prefix="R3_U8",
            kernel_name="imma_u8_c64_fw_rN_kernel",
            decode_fn="imma_u8_decode_prequant",
            prefill_fn="imma_u8_prefill_multi",
            helper_prefix="launch_u8_c64_fw",
        )
    )
    return findings


def audit_r4_router_r16(repack_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_dev, errs_h = preprocess_mode(repack_src, MODES["HIP_DEVICE"])
    hip_host, errs_hh = preprocess_mode(repack_src, MODES["HIP_CXX_HOST"])
    musa_dev, errs_m = preprocess_mode(repack_src, MODES["MUSA_DEVICE"])
    if errs_h or errs_hh or errs_m:
        findings.append(Finding("R4_PP_IMBALANCE", "imma_repack.hip", f"hip={errs_h} host={errs_hh} musa={errs_m}"))

    def extract_router_inline_cap(fn_body: str) -> Optional[int]:
        # Support either literal `rows <= 16` or `constexpr int kMax... = 16; ... rows <= kMax...`
        m_lit = re.search(r"rows\s*>=\s*1\s*&&\s*rows\s*<=\s*(\d+)\s*&&\s*w_router\.n_in\s*==\s*2048", fn_body)
        if m_lit:
            return int(m_lit.group(1))
        m_var = re.search(r"rows\s*>=\s*1\s*&&\s*rows\s*<=\s*([A-Za-z_]\w*)\s*&&\s*w_router\.n_in\s*==\s*2048", fn_body)
        if m_var:
            vname = m_var.group(1)
            mv = re.search(rf"\b{re.escape(vname)}\s*=\s*(\d+)\b", fn_body)
            if mv:
                return int(mv.group(1))
        return None

    for mode_tag, pp in (("HIP_DEVICE", hip_dev), ("HIP_CXX_HOST", hip_host)):
        rbody = extract_function_body(pp, "imma_u8_router_and_shgate")
        if rbody is None:
            findings.append(Finding("R4_ROUTER_FN_MISSING", "imma_repack.hip", f"imma_u8_router_and_shgate missing in {mode_tag}"))
            continue
        cap = extract_router_inline_cap(rbody)
        if cap != 16:
            findings.append(
                Finding(
                    "R4_ROUTER_HIP_CAP",
                    "imma_repack.hip",
                    f"imma_u8_router_and_shgate inline/fast row cap in {mode_tag} must be 16 (got {cap})",
                )
            )
        if not re.search(r"codes_b\s*\+\s*sc_b\s*\+\s*su_b\s*<=\s*x_scratch_bytes", rbody):
            findings.append(
                Finding(
                    "R4_ROUTER_SCRATCH_GUARD",
                    "imma_repack.hip",
                    f"imma_u8_router_and_shgate missing `codes_b + sc_b + su_b <= x_scratch_bytes` guard in {mode_tag}",
                )
            )
        has_rgrid4 = bool(
            re.search(r"rgrid\s*\(\s*grid_x\s*,\s*unsigned\s*\(\s*\(\s*rows\s*\+\s*3\s*\)\s*/\s*4\s*\)\s*\)", rbody)
            or re.search(
                r"grid_y\s*=\s*unsigned\s*\(\s*\(\s*rows\s*\+\s*3\s*\)\s*/\s*4\s*\)\s*;\s*const\s+dim3\s+rgrid\s*\(\s*grid_x\s*,\s*grid_y\s*\)",
                rbody,
            )
        )
        if not has_rgrid4:
            findings.append(
                Finding(
                    "R4_ROUTER_RGRID_Y",
                    "imma_repack.hip",
                    f"imma_u8_router_and_shgate missing `rgrid(grid_x, unsigned((rows + 3) / 4))` in {mode_tag}",
                )
            )
        if not (
            re.search(r"out_cx->x_u32\s*=\s*xu\s*;", rbody)
            and re.search(r"out_cx->rows\s*=\s*rows\s*;", rbody)
        ):
            findings.append(
                Finding("R4_ROUTER_OUT_CX", "imma_repack.hip", f"imma_u8_router_and_shgate missing out_cx writeback in {mode_tag}")
            )

    # MUSA zero-regression: MUSA_DEVICE MUST keep inline/fast router cap strictly == 8
    rmusa = extract_function_body(musa_dev, "imma_u8_router_and_shgate")
    if rmusa is None:
        findings.append(Finding("R4_ROUTER_MUSA_MISSING", "imma_repack.hip", "imma_u8_router_and_shgate missing in MUSA_DEVICE"))
    else:
        mcap = extract_router_inline_cap(rmusa)
        if mcap != 8:
            findings.append(
                Finding(
                    "R4_ROUTER_MUSA_LEAK",
                    "imma_repack.hip",
                    f"MUSA_DEVICE router inline/fast cap must stay 8 (got {mcap} — leaked HIP R16!)",
                )
            )

    # Both multi-row router kernels MUST shift all 6 row-indexed pointers by `row_base = int(blockIdx.y) * R`
    for rk in ("imma_u8_router_shgate_fast_rN_kernel", "imma_u8_router_shgate_inline_rN_kernel"):
        kb = extract_function_body(hip_dev, rk)
        if kb is None:
            findings.append(Finding("R4_ROUTER_KERNEL_MISSING", "imma_repack.hip", f"{rk} missing in HIP_DEVICE"))
            continue
        req_shifts = [
            (r"row_base\s*=\s*int\s*\(\s*blockIdx\.y\s*\)\s*\*\s*R\s*;", "row_base = blockIdx.y * R"),
            (r"rem\s*=\s*min\s*\(\s*R\s*,\s*rows\s*-\s*row_base\s*\)\s*;", "rem = min(R, rows - row_base)"),
            (r"xn_f32\s*\+=\s*size_t\s*\(\s*row_base\s*\)\s*\*\s*2048u\s*;", "xn_f32 shift"),
            (r"xn_u32_out\s*\+=\s*size_t\s*\(\s*row_base\s*\)\s*\*\s*512u\s*;", "xn_u32_out shift"),
            (r"xn_sc_out\s*\+=\s*row_base\s*;", "xn_sc_out shift"),
            (r"xn_su_out\s*\+=\s*row_base\s*;", "xn_su_out shift"),
            (r"rl_out\s*\+=\s*size_t\s*\(\s*row_base\s*\)\s*\*\s*size_t\s*\(\s*n_expert\s*\)\s*;", "rl_out shift"),
            (r"sg_out\s*\+=\s*row_base\s*;", "sg_out shift"),
        ]
        for pat, desc in req_shifts:
            if not re.search(pat, kb):
                findings.append(Finding("R4_ROUTER_PTR_SHIFT", "imma_repack.hip", f"{rk} missing {desc}"))
    return findings


def audit_all_wave_r7(u4_src: str, repack_src: str) -> List[Finding]:
    return (
        audit_r1_u4_dense(u4_src)
        + audit_r2_shared_gu(u4_src)
        + audit_r3_u8_dense(repack_src)
        + audit_r4_router_r16(repack_src)
    )


# ---------------------------------------------------------------------------
# Algorithm G Routing & Byte-Budget Oracles + 0-ULP Numerical Oracles
# ---------------------------------------------------------------------------
def f32(x: float) -> float:
    if math.isnan(x) or math.isinf(x):
        return x
    if abs(x) > 3.4028234663852886e38:
        return math.copysign(float("inf"), x)
    return struct.unpack("<f", struct.pack("<f", x))[0]


def align16(n: int) -> int:
    return (n + 15) & ~15


def dense_rocm_route_oracle(rows: int, n_in: int, n_pad: int) -> Tuple[str, int, bool, int, int, int, int, int]:
    """
    Contract routing specification for ROCm Dense U4/U8 (rows >= 1).
    Returns: (kernel_kind, threads, use_sx, R, sx_stride, grid_x, grid_y, lds_bytes).
    """
    if rows == 1:
        use_sx = n_in <= 4096
        if n_pad >= 2048:
            return ("fw_r1", 256, use_sx, 1, 1024, n_pad // 64, 1, 4096 if use_sx else 4)
        return ("fw_r1", 128, use_sx, 1, 1024, n_pad // 32, 1, 4096 if use_sx else 4)
    if rows >= 9 and n_in <= 2048 and n_pad >= 2048 and (n_pad // 64) >= 32:
        r, sx_stride, use_sx = 16, 512, True
        gx = n_pad // 64
        gy = (rows + 15) // 16
        return ("fw_rN", 256, use_sx, r, sx_stride, gx, gy, r * sx_stride * 4)
    if rows >= 5:
        r = 8
        gy = (rows + 7) // 8
        threads, gx = (256, n_pad // 64) if n_pad >= 2048 else (128, n_pad // 32)
        if n_in <= 2048:
            return ("fw_rN", threads, True, r, 512, gx, gy, r * 512 * 4)
        if n_in <= 4096:
            return ("fw_rN", threads, True, r, 1024, gx, gy, r * 1024 * 4)
        return ("fw_rN", threads, False, r, 1024, gx, gy, 4)
    r = 4
    gy = (rows + 3) // 4
    threads, gx = (256, n_pad // 64) if n_pad >= 2048 else (128, n_pad // 32)
    if n_in <= 2048:
        return ("fw_rN", threads, True, r, 512, gx, gy, r * 512 * 4)
    if n_in <= 4096:
        return ("fw_rN", threads, True, r, 1024, gx, gy, r * 1024 * 4)
    return ("fw_rN", threads, False, r, 1024, gx, gy, 4)


def shared_gu_rocm_route_oracle(rows: int, n_in: int, n_ff: int) -> Tuple[bool, int, int, int, int]:
    """Returns (use_sx, R, grid_x, grid_y, lds_bytes)."""
    use_sx = n_in <= 2048
    r = 8 if rows >= 5 else 4
    gx = n_ff // 32
    gy = (rows + r - 1) // r
    lds = (r * 512 * 4) if use_sx else 4
    return (use_sx, r, gx, gy, lds)


def router_inline_budget_oracle(rows: int, n_in: int, n_expert: int, scratch_bytes: int, is_hip: bool) -> Tuple[bool, int, int]:
    """Returns (takes_inline_fast_path, need_bytes, grid_y)."""
    cap = 16 if is_hip else 8
    codes_b = align16(rows * 2048)
    sc_b = align16(rows * 4)
    su_b = align16(rows * 4)
    need = codes_b + sc_b + su_b
    eligible = (
        1 <= rows <= cap
        and n_in == 2048
        and n_expert > 0
        and (n_expert & 63) == 0
        and need <= scratch_bytes
    )
    gy = 1 if rows <= 2 else (rows + 3) // 4
    return (eligible, need, gy)


def simulate_u4_c64_fw(
    w_nib: List[List[int]],
    w_scales: List[float],
    w_sums: List[int],
    x_u8: List[List[int]],
    x_scales: List[float],
    x_sums: List[int],
    out_scale: float,
    tile_r: int,
    sx_stride_u32: int,
    use_sx: bool,
    sentinel: float = float("nan"),
) -> Tuple[List[List[float]], List[float]]:
    """
    Bit-exact simulation of `imma_u4_c64_fw_rN_kernel<*, USE_SX, tile_r, sx_stride_u32>`
    with explicit tail sentinel slots to catch any OOB row write or SMEM stride overrun.
    """
    rows = len(x_u8)
    n_out = len(w_nib)
    n_in = len(w_nib[0])
    k_u32 = n_in // 4
    if use_sx and k_u32 > sx_stride_u32:
        raise AssertionError(f"SMEM OVERRUN: k_u32={k_u32} > sx_stride={sx_stride_u32}")

    # Allocate rows + 2 canary rows at tail
    buf = [[sentinel for _ in range(n_out)] for _ in range(rows + 2)]
    bias_k = (n_in << 10) & 0xFFFFFFFF
    y_blocks = (rows + tile_r - 1) // tile_r
    for by in range(y_blocks):
        row_base = by * tile_r
        if row_base >= rows:
            continue
        r_idx = [(row_base + r) if (row_base + r < rows) else row_base for r in range(tile_r)]
        # Simulate SMEM tile with exact sx_stride_u32 layout
        smem: List[int] = [0] * (tile_r * sx_stride_u32 * 4)
        if use_sx:
            for r in range(tile_r):
                base = r * sx_stride_u32 * 4
                smem[base : base + n_in] = x_u8[r_idx[r]]
        for o in range(n_out):
            acc = [0] * tile_r
            wn = w_nib[o]
            for r in range(tile_r):
                src = smem[r * sx_stride_u32 * 4 : r * sx_stride_u32 * 4 + n_in] if use_sx else x_u8[r_idx[r]]
                s = 0
                for k in range(n_in):
                    s = (s + wn[k] * src[k]) & 0xFFFFFFFF
                acc[r] = s
            ws = f32(f32(w_scales[o]) * f32(out_scale))
            wsu7 = (w_sums[o] << 7) & 0xFFFFFFFF
            for r in range(tile_r):
                if r == 0 or (row_base + r < rows):
                    ri = r_idx[r]
                    raw_u32 = (acc[r] - wsu7 - ((x_sums[ri] << 3) & 0xFFFFFFFF) + bias_k) & 0xFFFFFFFF
                    raw_i32 = raw_u32 - 0x100000000 if (raw_u32 & 0x80000000) else raw_u32
                    buf[row_base + r][o] = f32(f32(float(raw_i32)) * f32(ws * f32(x_scales[ri])))
    return buf[:rows], [buf[rows][0], buf[rows + 1][0]]


def simulate_u8_c64_fw(
    w_u8: List[List[int]],
    w_scales: List[float],
    w_sums: List[int],
    x_u8: List[List[int]],
    x_scales: List[float],
    x_sums: List[int],
    out_scale: float,
    tile_r: int,
    sx_stride_u32: int,
    use_sx: bool,
    sentinel: float = float("nan"),
) -> Tuple[List[List[float]], List[float]]:
    rows = len(x_u8)
    n_out = len(w_u8)
    k_dim = len(w_u8[0])
    k_u32 = k_dim // 4
    if use_sx and k_u32 > sx_stride_u32:
        raise AssertionError(f"SMEM OVERRUN: k_u32={k_u32} > sx_stride={sx_stride_u32}")

    buf = [[sentinel for _ in range(n_out)] for _ in range(rows + 2)]
    bias_c = (k_dim * 16384) & 0xFFFFFFFF
    y_blocks = (rows + tile_r - 1) // tile_r
    for by in range(y_blocks):
        row_base = by * tile_r
        if row_base >= rows:
            continue
        r_idx = [(row_base + r) if (row_base + r < rows) else row_base for r in range(tile_r)]
        for o in range(n_out):
            acc = [0] * tile_r
            wr = w_u8[o]
            for r in range(tile_r):
                xr = x_u8[r_idx[r]]
                s = 0
                for k in range(k_dim):
                    s = (s + wr[k] * xr[k]) & 0xFFFFFFFF
                acc[r] = s
            ws = f32(f32(w_scales[o]) * f32(out_scale))
            wsu = w_sums[o]
            for r in range(tile_r):
                if r == 0 or (row_base + r < rows):
                    ri = r_idx[r]
                    raw_u32 = (acc[r] - (((wsu + x_sums[ri]) << 7) & 0xFFFFFFFF) + bias_c) & 0xFFFFFFFF
                    raw_i32 = raw_u32 - 0x100000000 if (raw_u32 & 0x80000000) else raw_u32
                    buf[row_base + r][o] = f32(f32(float(raw_i32)) * f32(ws * f32(x_scales[ri])))
    return buf[:rows], [buf[rows][0], buf[rows + 1][0]]


def simulate_shared_gu(
    wg_nib: List[List[int]],
    wg_sc: List[float],
    wg_sum: List[int],
    wu_nib: List[List[int]],
    wu_sc: List[float],
    wu_sum: List[int],
    x_u8: List[List[int]],
    x_sc: List[float],
    x_sum: List[int],
    clamp_limit: float,
    g_scale: float,
    u_scale: float,
    tile_r: int,
    sentinel: float = float("nan"),
) -> Tuple[List[List[float]], List[float]]:
    rows = len(x_u8)
    n_ff = len(wg_nib)
    n_in = len(wg_nib[0])
    buf = [[sentinel for _ in range(n_ff)] for _ in range(rows + 2)]
    bias_k = (n_in << 10) & 0xFFFFFFFF
    y_blocks = (rows + tile_r - 1) // tile_r
    for by in range(y_blocks):
        row_base = by * tile_r
        if row_base >= rows:
            continue
        r_idx = [(row_base + r) if (row_base + r < rows) else row_base for r in range(tile_r)]
        for o in range(n_ff):
            wgs7 = (wg_sum[o] << 7) & 0xFFFFFFFF
            wus7 = (wu_sum[o] << 7) & 0xFFFFFFFF
            wgf = f32(f32(wg_sc[o]) * f32(g_scale))
            wuf = f32(f32(wu_sc[o]) * f32(u_scale))
            for r in range(tile_r):
                ri = row_base + r
                if ri >= rows:
                    continue
                xr = x_u8[r_idx[r]]
                dg = sum(wg_nib[o][k] * xr[k] for k in range(n_in)) & 0xFFFFFFFF
                du = sum(wu_nib[o][k] * xr[k] for k in range(n_in)) & 0xFFFFFFFF
                xsu3 = (x_sum[ri] << 3) & 0xFFFFFFFF
                xs = f32(x_sc[ri])
                rg = (dg - wgs7 - xsu3 + bias_k) & 0xFFFFFFFF
                ru = (du - wus7 - xsu3 + bias_k) & 0xFFFFFFFF
                rg_i = rg - 0x100000000 if (rg & 0x80000000) else rg
                ru_i = ru - 0x100000000 if (ru & 0x80000000) else ru
                gv = f32(f32(float(rg_i)) * f32(wgf * xs))
                uv = f32(f32(float(ru_i)) * f32(wuf * xs))
                if clamp_limit > 0.0:
                    gv = min(gv, f32(clamp_limit))
                    uv = min(max(uv, f32(-clamp_limit)), f32(clamp_limit))
                if -gv > 88.722839:
                    sig = 0.0
                else:
                    sig = f32(gv / f32(1.0 + f32(math.exp(-gv))))
                buf[ri][o] = f32(sig * uv)
    return buf[:rows], [buf[rows][0], buf[rows + 1][0]]


# ---------------------------------------------------------------------------
# Canonical Golden Fixtures (for 0-FP verification + 20-Mutant Kill Matrix)
# ---------------------------------------------------------------------------
GOLDEN_U4_SRC = r"""
template <int THREADS, bool USE_SX, int R, int SX_STRIDE = 1024>
__global__ void __launch_bounds__(THREADS, (R >= 8) ? 2 : (THREADS == 256 ? 3 : 6))
imma_u4_c64_fw_rN_kernel(const uint4* w_u4, const float* w_scales, const uint32_t* w_sums,
                         const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums,
                         float* y, int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(THREADS == 128 || THREADS == 256);
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    static_assert(SX_STRIDE == 512 || SX_STRIDE == 1024);
    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;
    __shared__ unsigned int smem[USE_SX ? (R * SX_STRIDE) : 1];
    int r_idx[R];
    for (int r = 0; r < R; ++r) r_idx[r] = (row_base + r < rows) ? (row_base + r) : row_base;
    if constexpr (USE_SX) {
        for (int r = 0; r < R; ++r) smem[r * SX_STRIDE + threadIdx.x] = x_u32[r_idx[r]];
        __syncthreads();
    }
    if ((threadIdx.x & 3) == 0) {
        for (int r = 0; r < R; ++r) {
            if (r == 0 || row_base + r < rows) y[size_t(row_base + r) * size_t(logical_n_out)] = 0.0f;
        }
    }
}

#if !defined(__MUSA_BUILD__)
template <bool USE_SX, int R = 4>
__global__ void __launch_bounds__(128, (R == 8) ? 4 : 8)
imma_u4_shared_gu_swiglu_fw128_r4_kernel(const uint4* wg_u4, const float* wg_scales, const uint32_t* wg_sums,
                                         const uint4* wu_u4, const float* wu_scales, const uint32_t* wu_sums,
                                         const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums,
                                         float* h_buf, int n_in, int n_ff, int rows,
                                         float clamp_limit, float gate_scale, float up_scale) {
    static_assert(R == 4 || R == 8);
    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;
    __shared__ uint32_t sx[USE_SX ? (R * 512) : 1];
    auto emit = [&](int r_idx, unsigned int dg, unsigned int du) {
        if (r_idx >= rows) return;
        h_buf[size_t(r_idx) * size_t(n_ff)] = float(dg + du);
    };
    for (int r = 0; r < R; ++r) emit(row_base + r, 0u, 0u);
}

static inline void launch_u4_c64_fw_rocm(const uint4* w_u4, const float* w_scales, const uint32_t* w_sums,
                                         const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums,
                                         float* y, int n_in, int n_out, int n_pad, int rows, float out_scale,
                                         cudaStream_t st) {
    if (rows >= 9 && n_in <= 2048 && n_pad >= 2048 && (n_pad / 64) >= 32) {
        const dim3 grid(unsigned(n_pad / 64), unsigned((rows + 15) / 16));
        imma_u4_c64_fw_rN_kernel<256, true, 16, 512><<<grid, 256, 0, st>>>(
            w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        return;
    }
    if (rows >= 5) {
        const unsigned y_blocks = unsigned((rows + 7) / 8);
        if (n_pad >= 2048) {
            const dim3 grid(unsigned(n_pad / 64), y_blocks);
            if (n_in <= 2048) {
                imma_u4_c64_fw_rN_kernel<256, true, 8, 512><<<grid, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
            } else if (n_in <= 4096) {
                imma_u4_c64_fw_rN_kernel<256, true, 8, 1024><<<grid, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
            } else {
                imma_u4_c64_fw_rN_kernel<256, false, 8, 1024><<<grid, 256, 0, st>>>(
                    w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
            }
        } else {
            const dim3 grid(unsigned(n_pad / 32), y_blocks);
            if (n_in <= 2048) {
                imma_u4_c64_fw_rN_kernel<128, true, 8, 512><<<grid, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
            } else if (n_in <= 4096) {
                imma_u4_c64_fw_rN_kernel<128, true, 8, 1024><<<grid, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
            } else {
                imma_u4_c64_fw_rN_kernel<128, false, 8, 1024><<<grid, 128, 0, st>>>(
                    w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
            }
        }
        return;
    }
    const unsigned y_blocks = unsigned((rows + 3) / 4);
    if (n_pad >= 2048) {
        const dim3 grid(unsigned(n_pad / 64), y_blocks);
        if (n_in <= 2048) {
            imma_u4_c64_fw_rN_kernel<256, true, 4, 512><<<grid, 256, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        } else if (n_in <= 4096) {
            imma_u4_c64_fw_rN_kernel<256, true, 4, 1024><<<grid, 256, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        } else {
            imma_u4_c64_fw_rN_kernel<256, false, 4, 1024><<<grid, 256, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        }
    } else {
        const dim3 grid(unsigned(n_pad / 32), y_blocks);
        if (n_in <= 2048) {
            imma_u4_c64_fw_rN_kernel<128, true, 4, 512><<<grid, 128, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        } else if (n_in <= 4096) {
            imma_u4_c64_fw_rN_kernel<128, true, 4, 1024><<<grid, 128, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        } else {
            imma_u4_c64_fw_rN_kernel<128, false, 4, 1024><<<grid, 128, 0, st>>>(
                w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);
        }
    }
}
#endif

bool imma_u4_dense_decode_prequant(const ImmaU4DenseMeta& w, const ImmaCompactX& cx, float* y, void* stream, float out_scale) {
#if defined(__MUSA_BUILD__)
    imma_u4_c64_fw_rN_kernel<256, true, 2><<<1, 256, 0, st>>>(w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, cx.rows, out_scale);
#else
    launch_u4_c64_fw_rocm(w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, n_pad, cx.rows, out_scale, st);
#endif
    return true;
}

bool imma_u4_shared_gate_up_swiglu(const ImmaU4DenseMeta& w_gate, const ImmaU4DenseMeta& w_up, int rows, void* stream) {
#if defined(__MUSA_BUILD__)
    return true;
#else
    if (rows >= 5) {
        const dim3 grid(unsigned(w_gate.n_out / 32), unsigned((rows + 7) / 8));
        if (w_gate.n_in <= 2048) {
            imma_u4_shared_gu_swiglu_fw128_r4_kernel<true, 8><<<grid, 128, 0, st>>>(wg_u4, wg_sc, wg_sum, wu_u4, wu_sc, wu_sum, cx.x_u32, cx.x_scales, cx.x_sums, h_buf, w_gate.n_in, w_gate.n_out, rows, clamp_limit, gate_scale, up_scale);
        } else {
            imma_u4_shared_gu_swiglu_fw128_r4_kernel<false, 8><<<grid, 128, 0, st>>>(wg_u4, wg_sc, wg_sum, wu_u4, wu_sc, wu_sum, cx.x_u32, cx.x_scales, cx.x_sums, h_buf, w_gate.n_in, w_gate.n_out, rows, clamp_limit, gate_scale, up_scale);
        }
    } else {
        const dim3 grid(unsigned(w_gate.n_out / 32), unsigned((rows + 3) / 4));
        if (w_gate.n_in <= 2048) {
            imma_u4_shared_gu_swiglu_fw128_r4_kernel<true, 4><<<grid, 128, 0, st>>>(wg_u4, wg_sc, wg_sum, wu_u4, wu_sc, wu_sum, cx.x_u32, cx.x_scales, cx.x_sums, h_buf, w_gate.n_in, w_gate.n_out, rows, clamp_limit, gate_scale, up_scale);
        } else {
            imma_u4_shared_gu_swiglu_fw128_r4_kernel<false, 4><<<grid, 128, 0, st>>>(wg_u4, wg_sc, wg_sum, wu_u4, wu_sc, wu_sum, cx.x_u32, cx.x_scales, cx.x_sums, h_buf, w_gate.n_in, w_gate.n_out, rows, clamp_limit, gate_scale, up_scale);
        }
    }
#endif
    return true;
}

bool imma_u4_dense_prefill(const ImmaU4DenseMeta& w, const float* x, float* y, int rows, void* scratch, size_t scratch_bytes, void* stream, float out_scale) {
#if defined(__MUSA_BUILD__)
    return true;
#else
    launch_u4_c64_fw_rocm(w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, n_pad, rows, out_scale, st);
#endif
    return true;
}
"""

GOLDEN_REPACK_SRC = r"""
template <int THREADS, bool USE_SX, int R, int SX_STRIDE = 1024>
__global__ void __launch_bounds__(THREADS, (R >= 8) ? 2 : (THREADS == 256 ? 3 : 6))
imma_u8_c64_fw_rN_kernel(const uint4* w64, const float* w_scales, const uint32_t* w_sums,
                         const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums,
                         float* y, float out_scale, int logical_n_out, int k, int rows) {
    static_assert(THREADS == 128 || THREADS == 256);
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    static_assert(SX_STRIDE == 512 || SX_STRIDE == 1024);
    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;
    __shared__ unsigned int smem[USE_SX ? (R * SX_STRIDE) : 1];
    int r_idx[R];
    for (int r = 0; r < R; ++r) r_idx[r] = (row_base + r < rows) ? (row_base + r) : row_base;
    if constexpr (USE_SX) {
        for (int r = 0; r < R; ++r) smem[r * SX_STRIDE + threadIdx.x] = x_u32[r_idx[r]];
        __syncthreads();
    }
    if ((threadIdx.x & 3) == 0) {
        for (int r = 0; r < R; ++r) {
            if (r == 0 || row_base + r < rows) y[size_t(row_base + r) * size_t(logical_n_out)] = 0.0f;
        }
    }
}

template <bool SHGATE_BF16, int R>
__global__ void imma_u8_router_shgate_inline_rN_kernel(const float* xn_f32, uint32_t* xn_u32_out, float* xn_sc_out,
                                                        uint32_t* xn_su_out, float* rl_out, float* sg_out,
                                                        int n_expert, int rows) {
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, rows - row_base);
    if (rem <= 0) return;
    xn_f32 += size_t(row_base) * 2048u;
    if (xn_u32_out) xn_u32_out += size_t(row_base) * 512u;
    if (xn_sc_out) xn_sc_out += row_base;
    if (xn_su_out) xn_su_out += row_base;
    rl_out += size_t(row_base) * size_t(n_expert);
    sg_out += row_base;
    rows = rem;
}

template <bool SHGATE_BF16, int R>
__global__ void imma_u8_router_shgate_fast_rN_kernel(const float* xn_f32, uint32_t* xn_u32_out, float* xn_sc_out,
                                                      uint32_t* xn_su_out, float* rl_out, float* sg_out,
                                                      int n_expert, int rows) {
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, rows - row_base);
    if (rem <= 0) return;
    xn_f32 += size_t(row_base) * 2048u;
    if (xn_u32_out) xn_u32_out += size_t(row_base) * 512u;
    if (xn_sc_out) xn_sc_out += row_base;
    if (xn_su_out) xn_su_out += row_base;
    rl_out += size_t(row_base) * size_t(n_expert);
    sg_out += row_base;
    rows = rem;
}

#if !defined(__MUSA_BUILD__)
static inline void launch_u8_c64_fw_rocm(const uint4* w64, const float* w_scales, const uint32_t* w_sums,
                                         const uint32_t* x_u32, const float* x_scales, const uint32_t* x_sums,
                                         float* y, float out_scale, int n_out, int n_pad, int k, int rows,
                                         cudaStream_t s) {
    if (rows >= 9 && k <= 2048 && n_pad >= 2048 && (n_pad / 64) >= 32) {
        const dim3 grid(unsigned(n_pad / 64), unsigned((rows + 15) / 16));
        imma_u8_c64_fw_rN_kernel<256, true, 16, 512><<<grid, 256, 0, s>>>(
            w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, n_out, k, rows);
        return;
    }
    if (rows >= 5) {
        const unsigned y_blocks = unsigned((rows + 7) / 8);
        if (n_pad >= 2048) {
            const dim3 grid(unsigned(n_pad / 64), y_blocks);
            if (k <= 2048) {
                imma_u8_c64_fw_rN_kernel<256, true, 8, 512><<<grid, 256, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, n_out, k, rows);
            } else if (k <= 4096) {
                imma_u8_c64_fw_rN_kernel<256, true, 8, 1024><<<grid, 256, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, n_out, k, rows);
            } else {
                imma_u8_c64_fw_rN_kernel<256, false, 8, 1024><<<grid, 256, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, n_out, k, rows);
            }
        } else {
            const dim3 grid(unsigned(n_pad / 32), y_blocks);
            if (k <= 2048) {
                imma_u8_c64_fw_rN_kernel<128, true, 8, 512><<<grid, 128, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, n_out, k, rows);
            } else if (k <= 4096) {
                imma_u8_c64_fw_rN_kernel<128, true, 8, 1024><<<grid, 128, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, n_out, k, rows);
            } else {
                imma_u8_c64_fw_rN_kernel<128, false, 8, 1024><<<grid, 128, 0, s>>>(
                    w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, n_out, k, rows);
            }
        }
        return;
    }
    const unsigned y_blocks = unsigned((rows + 3) / 4);
    if (n_pad >= 2048) {
        const dim3 grid(unsigned(n_pad / 64), y_blocks);
        if (k <= 2048) {
            imma_u8_c64_fw_rN_kernel<256, true, 4, 512><<<grid, 256, 0, s>>>(
                w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, n_out, k, rows);
        } else if (k <= 4096) {
            imma_u8_c64_fw_rN_kernel<256, true, 4, 1024><<<grid, 256, 0, s>>>(
                w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, n_out, k, rows);
        } else {
            imma_u8_c64_fw_rN_kernel<256, false, 4, 1024><<<grid, 256, 0, s>>>(
                w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, n_out, k, rows);
        }
    } else {
        const dim3 grid(unsigned(n_pad / 32), y_blocks);
        if (k <= 2048) {
            imma_u8_c64_fw_rN_kernel<128, true, 4, 512><<<grid, 128, 0, s>>>(
                w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, n_out, k, rows);
        } else if (k <= 4096) {
            imma_u8_c64_fw_rN_kernel<128, true, 4, 1024><<<grid, 128, 0, s>>>(
                w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, n_out, k, rows);
        } else {
            imma_u8_c64_fw_rN_kernel<128, false, 4, 1024><<<grid, 128, 0, s>>>(
                w64, w_scales, w_sums, x_u32, x_scales, x_sums, y, out_scale, n_out, k, rows);
        }
    }
}
#endif

bool imma_u8_decode_prequant(const ImmaU8Meta& w, const ImmaCompactX& cx, float* y, void* stream, float out_scale) {
#if defined(__MUSA_BUILD__)
    imma_u8_c64_fw_rN_kernel<256, true, 2><<<1, 256, 0, s>>>(w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, w.n_in, cx.rows);
#else
    launch_u8_c64_fw_rocm(w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, out_scale, w.n_out, n_pad, w.n_in, cx.rows, s);
#endif
    return true;
}

bool imma_u8_router_and_shgate(const ImmaU8Meta& w_router, int rows, size_t x_scratch_bytes, ImmaCompactX* out_cx) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr int kMaxInlineRouterRows = 16;
#else
    constexpr int kMaxInlineRouterRows = 8;
#endif
    if (rows >= 1 && rows <= kMaxInlineRouterRows && w_router.n_in == 2048 && w_router.n_out > 0 && (w_router.n_out & 63) == 0) {
        if (codes_b + sc_b + su_b <= x_scratch_bytes) {
            const dim3 rgrid(grid_x, unsigned((rows + 3) / 4));
            imma_u8_router_shgate_fast_rN_kernel<true, 4><<<rgrid, 256, 0, s>>>(xn, xu, xsc, xsu, rl_out, sg_out, w_router.n_out, rows);
            if (out_cx) {
                out_cx->x_u32 = xu;
                out_cx->rows = rows;
            }
            return true;
        }
    }
    return false;
}

bool imma_u8_prefill_multi(const ImmaU8Meta* const* ws, float* const* ys, int count, const float* x, int rows) {
#if defined(__MUSA_BUILD__)
    return true;
#else
    launch_u8_c64_fw_rocm(w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, ys[i], oscale, w.n_out, n_pad, k, rows, s);
#endif
    return true;
}
"""


# ---------------------------------------------------------------------------
# Live hipcc gfx1030 AMDGCN Metadata & ISA Audit Helper
# ---------------------------------------------------------------------------
def compile_and_audit_gfx1030_isa(src_path: Path, required_patterns: Sequence[Tuple[str, str]]) -> List[str]:
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    if not Path(hipcc).exists():
        raise unittest.SkipTest("hipcc not available")
    errors: List[str] = []
    with tempfile.TemporaryDirectory(prefix="wave_r7_isa_") as td:
        asm_path = Path(td) / (src_path.stem + ".s")
        cmd = [
            hipcc,
            "--offload-arch=gfx1030",
            "-std=c++20",
            "-O3",
            "--cuda-device-only",
            "-S",
            "-DSTRATA_USE_HIP",
            "-D__HIP_PLATFORM_AMD__",
            f"-I{HIP_COMPAT}",
            f"-I{REPO_ROOT / 'third_party/upstream/engine/src/kernels'}",
            f"-I{GM_SRC}",
            f"-I{REPO_ROOT / 'features/grouped-moe/include'}",
            f"-I{REPO_ROOT / 'third_party/upstream/engine/src/poly'}",
            f"-I{REPO_ROOT / 'third_party/upstream/engine/include'}",
            str(src_path),
            "-o",
            str(asm_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.returncode != 0 or not asm_path.exists():
            return [f"hipcc failed rc={res.returncode}: {(res.stderr or res.stdout)[-1200:]}"]
        asm = asm_path.read_text(encoding="utf-8", errors="replace")

        # Parse .amdgpu_metadata entries (amdhsa.kernels list items delimited by `- .args:`)
        # Note: `.group_segment_fixed_size` precedes `.name` inside each YAML block!
        meta_by_name: Dict[str, Tuple[int, int, int]] = {}
        ksec_idx = asm.find("amdhsa.kernels:")
        ksec = asm[ksec_idx:] if ksec_idx >= 0 else asm
        for m in re.finditer(r"- \.args:.*?(?=\n  - \.args:|\namdhsa\.|\Z)", ksec, re.S):
            blk = m.group(0)
            nm_m = re.search(r"\.name:\s+(\S+)", blk)
            vgpr = re.search(r"\.vgpr_count:\s+(\d+)", blk)
            lds = re.search(r"\.group_segment_fixed_size:\s+(\d+)", blk)
            spil = re.search(r"\.private_segment_fixed_size:\s+(\d+)", blk)
            if nm_m and vgpr and lds and spil:
                meta_by_name[nm_m.group(1)] = (int(vgpr.group(1)), int(lds.group(1)), int(spil.group(1)))

        for label, rx in required_patterns:
            matched_names = [nm for nm in meta_by_name if re.search(rx, nm)]
            if not matched_names:
                errors.append(f"{src_path.name}: missing gfx1030 kernel symbol for {label} (/{rx}/)")
                continue
            for nm in matched_names:
                vgpr_c, lds_b, spill_b = meta_by_name[nm]
                if spill_b != 0:
                    errors.append(f"{label} ({nm}): VGPR spill detected! private_segment_fixed_size={spill_b} != 0")
                if lds_b > 32768:
                    errors.append(f"{label} ({nm}): LDS overflow! group_segment_fixed_size={lds_b} > 32768")
                # Check body ISA for flat_load_dwordx4 == 0 and v_dot4_u32_u8 > 0
                body_m = re.search(rf"^{re.escape(nm)}:\s*$(.+?)^\.Lfunc_end", asm, re.M | re.S)
                if body_m:
                    body = body_m.group(1)
                    flat_x4 = len(re.findall(r"\bflat_load_dwordx4\b", body))
                    dot4 = len(re.findall(r"\bv_dot4_u32_u8\b", body))
                    if flat_x4 != 0:
                        errors.append(f"{label} ({nm}): flat_load_dwordx4={flat_x4} (expected 0)")
                    if dot4 <= 0:
                        errors.append(f"{label} ({nm}): v_dot4_u32_u8={dot4} (expected > 0)")
    return errors


# ---------------------------------------------------------------------------
# Test Suite (Table-Driven CCT over 2^N Requirement Subsets)
# ---------------------------------------------------------------------------
class RocmWaveR7DenseR8R16AndRouterR16Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.u4_src = SRC_U4_EXP.read_text(encoding="utf-8")
        cls.repack_src = SRC_REPACK.read_text(encoding="utf-8")

    # Subset {R1} + {R1, R2}: Live static contract + Dense U4 CCT routing + 0-ULP oracle
    def test_subset_r1_u4_dense_r8_r16_contract_cct_and_oracle(self) -> None:
        findings = audit_r1_u4_dense(self.u4_src)
        self.assertEqual(
            findings,
            [],
            "R1 U4 Dense contract violations:\n" + "\n".join(f"  {f.rule}: {f.detail}" for f in findings),
        )

        # Algorithm G Constrained Combinatorial Routing Table (rows x n_in x n_pad)
        # Every feasible coordinate checks exact (kind, threads, use_sx, R, sx_stride, gx, gy, lds<=32768).
        cct_rows: Sequence[Tuple[int, int, int, Tuple[str, int, bool, int, int, int, int, int]]] = [
            # rows, n_in, n_pad -> expected (kind, threads, use_sx, R, sx_stride, gx, gy, lds_bytes)
            (1,  512,  512,  ("fw_r1", 128, True,  1,  1024, 16,  1, 4096)),
            (1,  2048, 2048, ("fw_r1", 256, True,  1,  1024, 32,  1, 4096)),
            (1,  6144, 2048, ("fw_r1", 256, False, 1,  1024, 32,  1, 4)),
            (2,  2048, 2048, ("fw_rN", 256, True,  4,  512,  32,  1, 8192)),
            (4,  2048, 512,  ("fw_rN", 128, True,  4,  512,  16,  1, 8192)),
            (4,  4096, 2048, ("fw_rN", 256, True,  4,  1024, 32,  1, 16384)),
            (4,  6144, 4096, ("fw_rN", 256, False, 4,  1024, 64,  1, 4)),
            (5,  2048, 2048, ("fw_rN", 256, True,  8,  512,  32,  1, 16384)),
            (8,  2048, 4096, ("fw_rN", 256, True,  8,  512,  64,  1, 16384)),
            (8,  4096, 2048, ("fw_rN", 256, True,  8,  1024, 32,  1, 32768)),
            (8,  6144, 2048, ("fw_rN", 256, False, 8,  1024, 32,  1, 4)),
            (8,  2048, 1024, ("fw_rN", 128, True,  8,  512,  32,  1, 16384)),
            (9,  2048, 2048, ("fw_rN", 256, True,  16, 512,  32,  1, 32768)),  # boundary: rows=9, blocks_x=32 -> R16!
            (9,  2048, 1024, ("fw_rN", 128, True,  8,  512,  32,  2, 16384)),  # small n_pad stays R8 (grid.y=2 for CU occ!)
            (15, 2048, 6144, ("fw_rN", 256, True,  16, 512,  96,  1, 32768)),  # non-multiple tail row 15 -> R16!
            (16, 2048, 6144, ("fw_rN", 256, True,  16, 512,  96,  1, 32768)),  # B=8 MTP QKV/gate -> 1-pass R16!
            (16, 4096, 2048, ("fw_rN", 256, True,  8,  1024, 32,  2, 32768)),  # n_in=4096 MUST NOT hit R16 (64K LDS!)
            (16, 6144, 2048, ("fw_rN", 256, False, 8,  1024, 32,  2, 4)),      # n_in=6144 MUST disable USE_SX!
            (32, 2048, 4096, ("fw_rN", 256, True,  16, 512,  64,  2, 32768)),  # prefill rows=32 -> grid.y=2
        ]
        for rows, n_in, n_pad, expected in cct_rows:
            got = dense_rocm_route_oracle(rows, n_in, n_pad)
            self.assertEqual(got, expected, f"CCT mismatch at (rows={rows}, n_in={n_in}, n_pad={n_pad})")
            self.assertLessEqual(got[7], 32768, f"LDS > 32 KiB at {(rows, n_in, n_pad)}: {got}")
            if got[2]:  # use_sx
                self.assertLessEqual(n_in // 4, got[4], f"k_u32 > sx_stride SMEM overrun at {(rows, n_in, n_pad)}")

        # 0-ULP bit-exact Python oracle across non-divisible & exact rows with tail canary
        rng = random.Random(20261215)
        for n_in, sx_s in ((128, 512), (256, 1024)):
            n_out = 16
            w_nib = [[rng.randint(0, 15) for _ in range(n_in)] for _ in range(n_out)]
            w_sc = [f32(rng.uniform(-0.15, 0.15)) for _ in range(n_out)]
            w_su = [sum(row) for row in w_nib]
            for rows in (5, 7, 8, 9, 13, 15, 16):
                x_u8 = [[rng.randint(1, 255) for _ in range(n_in)] for _ in range(rows)]
                x_sc = [f32(rng.uniform(0.01, 0.5)) for _ in range(rows)]
                x_su = [sum(row) for row in x_u8]
                ref, ref_can = simulate_u4_c64_fw(w_nib, w_sc, w_su, x_u8, x_sc, x_su, 0.75, 4, sx_s, True)
                for tile_r in (8, 16):
                    out, can = simulate_u4_c64_fw(w_nib, w_sc, w_su, x_u8, x_sc, x_su, 0.75, tile_r, sx_s, True)
                    self.assertEqual(out, ref, f"U4 0-ULP mismatch at rows={rows}, tile_r={tile_r}, n_in={n_in}")
                    self.assertTrue(all(math.isnan(c) for c in can), f"Tail OOB write detected for rows={rows}, tile_r={tile_r}!")
                self.assertTrue(all(math.isnan(c) for c in ref_can))

        # Falsification witness: n_in=4096 with SX_STRIDE=512 MUST explode SMEM bounds
        with self.assertRaises(AssertionError):
            simulate_u4_c64_fw([[0] * 4096], [1.0], [0], [[128] * 4096] * 8, [1.0] * 8, [128 * 4096] * 8, 1.0, 8, 512, True)

    # Subset {R2} + {R1, R2}: Shared GU R=8 contract, routing CCT & 0-ULP SwiGLU oracle
    def test_subset_r2_shared_gu_r8_contract_cct_and_oracle(self) -> None:
        findings = audit_r2_shared_gu(self.u4_src)
        self.assertEqual(
            findings,
            [],
            "R2 Shared GU contract violations:\n" + "\n".join(f"  {f.rule}: {f.detail}" for f in findings),
        )

        # CCT table: rows x n_in x n_ff -> (use_sx, R, gx, gy, lds)
        sh_cct = [
            (1,  2048, 512, (True,  4, 16, 1, 8192)),
            (4,  2048, 512, (True,  4, 16, 1, 8192)),
            (4,  4096, 512, (False, 4, 16, 1, 4)),
            (5,  2048, 512, (True,  8, 16, 1, 16384)),
            (8,  2048, 512, (True,  8, 16, 1, 16384)),
            (9,  2048, 512, (True,  8, 16, 2, 16384)),
            (15, 2048, 512, (True,  8, 16, 2, 16384)),
            (16, 2048, 512, (True,  8, 16, 2, 16384)),
            (16, 4096, 512, (False, 8, 16, 2, 4)),
        ]
        for rows, n_in, n_ff, expected in sh_cct:
            got = shared_gu_rocm_route_oracle(rows, n_in, n_ff)
            self.assertEqual(got, expected, f"Shared GU CCT mismatch at {(rows, n_in, n_ff)}")
            self.assertLessEqual(got[4], 32768)

        # 0-ULP bit-exact SwiGLU + clamp oracle across rows with tail canary
        rng = random.Random(70707)
        n_in, n_ff = 64, 12
        wg = [[rng.randint(0, 15) for _ in range(n_in)] for _ in range(n_ff)]
        wu = [[rng.randint(0, 15) for _ in range(n_in)] for _ in range(n_ff)]
        wg_sc = [f32(rng.uniform(-0.08, 0.08)) for _ in range(n_ff)]
        wu_sc = [f32(rng.uniform(-0.08, 0.08)) for _ in range(n_ff)]
        wg_su = [sum(r) for r in wg]
        wu_su = [sum(r) for r in wu]
        for rows in (1, 4, 5, 7, 8, 9, 13, 15, 16):
            x_u8 = [[rng.randint(1, 255) for _ in range(n_in)] for _ in range(rows)]
            x_sc = [f32(rng.uniform(0.02, 0.4)) for _ in range(rows)]
            x_su = [sum(r) for r in x_u8]
            ref, _ = simulate_shared_gu(wg, wg_sc, wg_su, wu, wu_sc, wu_su, x_u8, x_sc, x_su, 7.0, 1.0, 1.0, 4)
            out8, can8 = simulate_shared_gu(wg, wg_sc, wg_su, wu, wu_sc, wu_su, x_u8, x_sc, x_su, 7.0, 1.0, 1.0, 8)
            self.assertEqual(out8, ref, f"Shared GU R=8 vs R=4 0-ULP mismatch at rows={rows}")
            self.assertTrue(all(math.isnan(c) for c in can8), f"Shared GU tail OOB write at rows={rows}!")

    # Subset {R3} + {R1, R3}: Dense U8 R=8/R=16 contract + 0-ULP oracle
    def test_subset_r3_u8_dense_r8_r16_contract_and_oracle(self) -> None:
        findings = audit_r3_u8_dense(self.repack_src)
        self.assertEqual(
            findings,
            [],
            "R3 U8 Dense contract violations:\n" + "\n".join(f"  {f.rule}: {f.detail}" for f in findings),
        )

        rng = random.Random(88888)
        n_in, n_out = 128, 16
        w_u8 = [[rng.randint(1, 255) for _ in range(n_in)] for _ in range(n_out)]
        w_sc = [f32(rng.uniform(-0.05, 0.05)) for _ in range(n_out)]
        w_su = [sum(r) for r in w_u8]
        for rows in (5, 7, 8, 9, 13, 15, 16):
            x_u8 = [[rng.randint(1, 255) for _ in range(n_in)] for _ in range(rows)]
            x_sc = [f32(rng.uniform(0.01, 0.3)) for _ in range(rows)]
            x_su = [sum(r) for r in x_u8]
            ref, _ = simulate_u8_c64_fw(w_u8, w_sc, w_su, x_u8, x_sc, x_su, 1.25, 4, 512, True)
            for tile_r in (8, 16):
                out, can = simulate_u8_c64_fw(w_u8, w_sc, w_su, x_u8, x_sc, x_su, 1.25, tile_r, 512, True)
                self.assertEqual(out, ref, f"U8 0-ULP mismatch at rows={rows}, tile_r={tile_r}")
                self.assertTrue(all(math.isnan(c) for c in can), f"U8 tail OOB write at rows={rows}, tile_r={tile_r}!")

    # Subset {R4} + {R3, R4} + {R1, R2, R3, R4}: Router R16 contract + Scratch CCT + Live hipcc gfx1030 ISA audit
    def test_subset_r4_router_r16_scratch_cct_and_live_gfx1030_isa(self) -> None:
        findings = audit_r4_router_r16(self.repack_src)
        self.assertEqual(
            findings,
            [],
            "R4 Router R16 contract violations:\n" + "\n".join(f"  {f.rule}: {f.detail}" for f in findings),
        )

        # Algorithm G Router scratch & mode CCT: rows x scratch_bytes x is_hip -> (eligible, need, gy)
        # Critical boundary witness: rows=16 needs 16*2048 + 64 + 64 = 32,896 B; 32,768 B MUST fall back!
        router_cct = [
            (1,  917504, True,  (True,   2080, 1)),
            (8,  917504, True,  (True,  16448, 2)),
            (8,  917504, False, (True,  16448, 2)),
            (9,  917504, True,  (True,  18528, 3)),
            (9,  917504, False, (False, 18528, 3)),  # MUSA MUST reject rows=9!
            (12, 917504, True,  (True,  24672, 3)),
            (15, 917504, True,  (True,  30848, 4)),
            (16, 917504, True,  (True,  32896, 4)),  # HIP B=8 MTP exact 16-row hit!
            (16, 32896,  True,  (True,  32896, 4)),  # exact byte boundary -> PASS
            (16, 32768,  True,  (False, 32896, 4)),  # missing sc_b + su_b -> MUST reject!
            (16, 917504, False, (False, 32896, 4)),  # MUSA MUST reject rows=16!
            (17, 917504, True,  (False, 34976, 5)),  # rows=17 exceeds HIP cap 16 -> fallback
        ]
        for rows, sb, is_hip, expected in router_cct:
            got = router_inline_budget_oracle(rows, 2048, 256, sb, is_hip)
            self.assertEqual(got, expected, f"Router CCT mismatch at (rows={rows}, sb={sb}, hip={is_hip})")

        # Live hipcc --offload-arch=gfx1030 ISA & .amdgpu_metadata audit (zero spill, <=32 KiB LDS, 0 flat_load_dwordx4)
        u4_isa_errs = compile_and_audit_gfx1030_isa(
            SRC_U4_EXP,
            [
                ("U4_fw<256,true,16,512>",  r"imma_u4_c64_fw_rN_kernelILi256ELb1ELi16ELi512ELb[01]EE"),
                ("U4_fw<256,true,8,512>",   r"imma_u4_c64_fw_rN_kernelILi256ELb1ELi8ELi512ELb[01]EE"),
                ("U4_fw<256,true,8,1024>",  r"imma_u4_c64_fw_rN_kernelILi256ELb1ELi8ELi1024ELb[01]EE"),
                ("U4_fw<256,true,4,512>",   r"imma_u4_c64_fw_rN_kernelILi256ELb1ELi4ELi512ELb[01]EE"),
                ("U4_fw<128,true,4,512>",   r"imma_u4_c64_fw_rN_kernelILi128ELb1ELi4ELi512ELb[01]EE"),
                ("SharedGU<true,8>",        r"imma_u4_shared_gu_swiglu_fw128_r4_kernelILb1ELi8EE"),
                ("SharedGU<false,8>",       r"imma_u4_shared_gu_swiglu_fw128_r4_kernelILb0ELi8EE"),
                ("SharedGU<true,4>",        r"imma_u4_shared_gu_swiglu_fw128_r4_kernelILb1ELi4EE"),
            ],
        )
        self.assertEqual(u4_isa_errs, [], "Live gfx1030 ISA audit failed on imma_u4_experts.hip:\n" + "\n".join(u4_isa_errs))

        repack_isa_errs = compile_and_audit_gfx1030_isa(
            SRC_REPACK,
            [
                ("U8_fw<256,true,16,512>",  r"imma_u8_c64_fw_rN_kernelILi256ELb1ELi16ELi512ELb[01]EE"),
                ("U8_fw<256,true,8,512>",   r"imma_u8_c64_fw_rN_kernelILi256ELb1ELi8ELi512ELb[01]EE"),
                ("U8_fw<256,true,8,1024>",  r"imma_u8_c64_fw_rN_kernelILi256ELb1ELi8ELi1024ELb[01]EE"),
                ("U8_fw<128,true,8,512>",   r"imma_u8_c64_fw_rN_kernelILi128ELb1ELi8ELi512ELb[01]EE"),
                ("U8_fw<128,true,8,1024>",  r"imma_u8_c64_fw_rN_kernelILi128ELb1ELi8ELi1024ELb[01]EE"),
                ("RouterFast<true,4>",      r"imma_u8_router_shgate_fast_rN_kernelILb1ELi4ELb[01]ELb[01]EE"),
                ("RouterFast<false,4>",     r"imma_u8_router_shgate_fast_rN_kernelILb0ELi4ELb[01]ELb[01]EE"),
            ],
        )
        self.assertEqual(
            repack_isa_errs,
            [],
            "Live gfx1030 ISA audit failed on imma_repack.hip:\n" + "\n".join(repack_isa_errs),
        )

    # Subset {R5}: 0-FP Golden Baseline + 20/20 Single-Fault Adversarial Mutant Kill Matrix
    def test_subset_r5_adversarial_20_mutant_kill_matrix(self) -> None:
        # 0-FP check on canonical golden fixtures
        golden_findings = audit_all_wave_r7(GOLDEN_U4_SRC, GOLDEN_REPACK_SRC)
        self.assertEqual(
            golden_findings,
            [],
            "False positives on golden fixtures:\n" + "\n".join(f"  {f.rule}: {f.detail}" for f in golden_findings),
        )

        # Table of 20 single-fault adversarial mutants:
        # (id, target_file, old_snippet, new_snippet, expected_rule_prefix)
        mutants: Sequence[Tuple[str, str, str, str, str]] = (
            # --- R1: U4 Dense R=8/R=16 & Compact LDS (M01..M09) ---
            ("M01", "u4", "R == 8 || R == 16", "R == 8", "R1_U4_R_SUPPORT_16"),
            ("M02", "u4", "smem[USE_SX ? (R * SX_STRIDE) : 1]", "smem[USE_SX ? (R * 1024) : 1]", "R1_U4_SMEM_STRIDE"),
            ("M03", "u4", "if (r == 0 || row_base + r < rows)", "if (true)", "R1_U4_TAIL_OUT_GUARD"),
            ("M04", "u4", "if (n_in <= 2048) {\n                imma_u4_c64_fw_rN_kernel<256, true, 8, 512>",
                          "if (n_in <= 4096) {\n                imma_u4_c64_fw_rN_kernel<256, true, 8, 512>",
                          "R1_U4_DECODE_SX512_GUARD_BUG"),
            ("M05", "u4", "imma_u4_c64_fw_rN_kernel<256, true, 16, 512>",
                          "imma_u4_c64_fw_rN_kernel<256, true, 16, 1024>",
                          "R1_U4_DECODE_LDS_OVERFLOW"),
            ("M06", "u4", "const unsigned y_blocks = unsigned((rows + 7) / 8);",
                          "const unsigned y_blocks = unsigned((rows + 3) / 4);",
                          "R1_U4_DECODE_R8_YBLOCKS"),
            ("M07", "u4", "if (rows >= 9 && n_in <= 2048 && n_pad >= 2048 && (n_pad / 64) >= 32) {\n"
                          "        const dim3 grid(unsigned(n_pad / 64), unsigned((rows + 15) / 16));\n"
                          "        imma_u4_c64_fw_rN_kernel<256, true, 16, 512><<<grid, 256, 0, st>>>(\n"
                          "            w_u4, w_scales, w_sums, x_u32, x_scales, x_sums, y, n_in, n_out, rows, out_scale);\n"
                          "        return;\n"
                          "    }",
                          "/* removed R=16 fast path */",
                          "R1_U4_DECODE_R16_MISSING"),
            ("M08", "u4", "bool imma_u4_dense_prefill(const ImmaU4DenseMeta& w, const float* x, float* y, int rows, void* scratch, size_t scratch_bytes, void* stream, float out_scale) {\n"
                          "#if defined(__MUSA_BUILD__)\n"
                          "    return true;\n"
                          "#else\n"
                          "    launch_u4_c64_fw_rocm(w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, n_pad, rows, out_scale, st);",
                          "bool imma_u4_dense_prefill(const ImmaU4DenseMeta& w, const float* x, float* y, int rows, void* scratch, size_t scratch_bytes, void* stream, float out_scale) {\n"
                          "#if defined(__MUSA_BUILD__)\n"
                          "    return true;\n"
                          "#else\n"
                          "    imma_u4_c64_fw_rN_kernel<256, true, 4><<<grid, 256, 0, st>>>(w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y, w.n_in, w.n_out, rows, out_scale);",
                          "R1_U4_PREFILL_R16_MISSING"),
            ("M09", "u4", "imma_u4_c64_fw_rN_kernel<256, true, 2><<<1, 256, 0, st>>>",
                          "imma_u4_c64_fw_rN_kernel<256, true, 16, 512><<<1, 256, 0, st>>>",
                          "R1_U4_MUSA_LEAK"),
            # --- R2: Shared GU R=8 (M10..M13) ---
            ("M10", "u4", "const int row_base = int(blockIdx.y) * R;\n    if (row_base >= rows) return;\n    __shared__ uint32_t sx",
                          "const int row_base = int(blockIdx.y) * 4;\n    if (row_base >= rows) return;\n    __shared__ uint32_t sx",
                          "R2_SHGU_ROW_BASE_R"),
            ("M11", "u4", "if (r_idx >= rows) return;", "/* dropped tail guard */", "R2_SHGU_EMIT_GUARD"),
            ("M12", "u4", "const dim3 grid(unsigned(w_gate.n_out / 32), unsigned((rows + 7) / 8));",
                          "const dim3 grid(unsigned(w_gate.n_out / 32), unsigned((rows + 3) / 4));",
                          "R2_SHGU_R8_YBLOCKS"),
            ("M13", "u4", "imma_u4_shared_gu_swiglu_fw128_r4_kernel<true, 8>",
                          "imma_u4_shared_gu_swiglu_fw128_r4_kernel<true, 4>",
                          "R2_SHGU_R8_DISPATCH_MISSING"),
            # --- R3: U8 Dense R=8/R=16 & Compact LDS (M14..M17) ---
            ("M14", "repack", "smem[USE_SX ? (R * SX_STRIDE) : 1]", "smem[USE_SX ? (R * 1024) : 1]", "R3_U8_SMEM_STRIDE"),
            ("M15", "repack", "if (k <= 2048) {\n                imma_u8_c64_fw_rN_kernel<256, true, 8, 512>",
                              "if (k <= 4096) {\n                imma_u8_c64_fw_rN_kernel<256, true, 8, 512>",
                              "R3_U8_DECODE_SX512_GUARD_BUG"),
            ("M16", "repack", "bool imma_u8_prefill_multi(const ImmaU8Meta* const* ws, float* const* ys, int count, const float* x, int rows) {\n"
                              "#if defined(__MUSA_BUILD__)\n"
                              "    return true;\n"
                              "#else\n"
                              "    launch_u8_c64_fw_rocm(w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, ys[i], oscale, w.n_out, n_pad, k, rows, s);",
                              "bool imma_u8_prefill_multi(const ImmaU8Meta* const* ws, float* const* ys, int count, const float* x, int rows) {\n"
                              "#if defined(__MUSA_BUILD__)\n"
                              "    return true;\n"
                              "#else\n"
                              "    imma_u8_c64_fw_rN_kernel<256, true, 4><<<grid, 256, 0, s>>>(w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, ys[i], oscale, w.n_out, k, rows);",
                              "R3_U8_PREFILL_R16_MISSING"),
            ("M17", "repack", "imma_u8_c64_fw_rN_kernel<256, true, 2><<<1, 256, 0, s>>>",
                              "imma_u8_c64_fw_rN_kernel<256, true, 8, 512><<<1, 256, 0, s>>>",
                              "R3_U8_MUSA_LEAK"),
            # --- R4: Router R16 & MUSA Isolation (M18..M20) ---
            ("M18", "repack", "constexpr int kMaxInlineRouterRows = 16;",
                              "constexpr int kMaxInlineRouterRows = 8;",
                              "R4_ROUTER_HIP_CAP"),
            ("M19", "repack", "constexpr int kMaxInlineRouterRows = 8;",
                              "constexpr int kMaxInlineRouterRows = 16;",
                              "R4_ROUTER_MUSA_LEAK"),
            ("M20", "repack", "if (codes_b + sc_b + su_b <= x_scratch_bytes)",
                              "if (true)",
                              "R4_ROUTER_SCRATCH_GUARD"),
        )
        self.assertEqual(len(mutants), 20)
        for mid, which, old, new, expected_prefix in mutants:
            u4_m, rp_m = GOLDEN_U4_SRC, GOLDEN_REPACK_SRC
            if which == "u4":
                self.assertIn(old, u4_m, f"{mid}: mutant anchor missing in GOLDEN_U4_SRC")
                u4_m = u4_m.replace(old, new, 1)
                self.assertNotEqual(u4_m, GOLDEN_U4_SRC, f"{mid}: no-op mutant")
            else:
                self.assertIn(old, rp_m, f"{mid}: mutant anchor missing in GOLDEN_REPACK_SRC")
                rp_m = rp_m.replace(old, new, 1)
                self.assertNotEqual(rp_m, GOLDEN_REPACK_SRC, f"{mid}: no-op mutant")

            m_findings = audit_all_wave_r7(u4_m, rp_m)
            rules = [f.rule for f in m_findings]
            self.assertTrue(
                any(r.startswith(expected_prefix) for r in rules),
                f"{mid} escaped kill! expected rule prefix '{expected_prefix}', got {rules}",
            )


if __name__ == "__main__":
    unittest.main()
