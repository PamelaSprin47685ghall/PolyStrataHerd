#!/usr/bin/env python3
"""
Adversarial TDD Contract & Verification Suite for Wave R8-B:
  Slice 8C: ROCm MoE R=16 HIP non-volatile s_sel (<=64 VGPR, 0 flat_load glc dlc, MUSA 14/14 volatile parity)
  Slice 8D: GR U4 Asymmetric INPLACE_R in-place residual writeback + fail-closed env + 0-ULP oracle

Ordered Requirements (N = 5, preserving precedence):
  1. R1_MOE_R16_HIP_NONVOLATILE_SSEL_AND_BARRIER_SAFETY (`features/grouped-moe/src/imma_u4_experts.hip`)
       - Strict 4-mode `#if/#endif` balance + active-branch macro expansion preprocessor audit
         across {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, CUDA_CXX_HOST}.
       - Under HIP_DEVICE, BOTH `imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel` and
         `imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel` eliminate every
         post-barrier `const volatile auto& sel = s_sel;` (expanding to non-volatile `const auto&`).
       - Memory-visibility redline (BOTH HIP_DEVICE and MUSA_DEVICE): preserve the pre-write
         `__syncthreads()` before `if (tid == 0)` writes `s_sel.*` AND the post-write
         `__syncthreads()` strictly between the `tid == 0` write block and the first `s_sel` read.
       - MUSA zero-regression redline: under MUSA_DEVICE, all 14 (7 GU + 7 Down) post-barrier
         `const volatile auto& sel = ...s_sel` references remain 100% intact.

  2. R2_MOE_R16_LIVE_GFX1030_VGPR_AND_FLAT_LOAD_AUDIT (live `/opt/rocm/bin/hipcc` ISA + `.amdgpu_metadata`)
       - Compiles `imma_u4_experts.hip` with `--offload-arch=gfx1030 -std=c++20 -O3 --cuda-device-only -S`.
       - For all instantiated `MoE_GU_r16` and `MoE_Down_r16` kernels:
           * `private_segment_fixed_size == 0` (strictly zero register spill)
           * `flat_load_dwordx4 == 0` and 0 `flat_load.*glc` / `flat_load.*dlc` instructions
           * `global_load_dwordx4 > 0` and `v_dot4_u32_u8 > 0`
           * RDNA2 64-VGPR occupancy cliff: all `MoE_GU_r16` `SPLIT_PROJ=true` instances AND
             all `MoE_Down_r16` `SERIAL_TILE=true` instances satisfy `vgpr_count <= 64`.

  3. R3_GR_INPLACE_R_ENV_FAILCLOSED_AND_PREP_CONTRACT (`features/grouped-moe/src/imma_gr_u4_asym.hip`)
       - Live `g++ -std=c++20 -O2 -Wall -Wextra -Werror` compilation & 17-row subprocess CCT on
         extracted `imma_gr_u4_asym_inplace_r_enabled()` (`HERD_MUSA_GR_U4_ASYM_INPLACE_R`):
           * unset / "" / "1" -> true (rc=0)
           * "0" -> false (rc=0)
           * 13 malformed inputs -> SIGABRT + stderr containing both `FATAL` and
             `HERD_MUSA_GR_U4_ASYM_INPLACE_R`.
       - 4-mode preprocessor & lexical-order audit:
           * `imma_gr_prep_norm_quant_s8_kernel<int G, bool DO_MOE, bool WRITE_PREV, bool INPLACE_R = false>`
             takes mutable `float* __restrict__ r_io`.
           * Under `DO_MOE`, `comb_out` write is guarded by `if constexpr (!INPLACE_R)`.
           * Under BOTH `DO_MOE` and `WRITE_PREV`, `if constexpr (INPLACE_R)` writes BOTH halves
             (`r4_w[tid] = f0; r4_w[256 + tid] = f1;`) to `r_io + stream_off` strictly AFTER
             residual FMA and strictly BEFORE RMSNorm overwrites `f0/f1`.
           * In `dispatch_gr_fused_g<G>` main 4-launch path: `use_inplace_r = inplace_r && (do_moe || write_prev)`,
             `comb_b_stage = use_inplace_r ? 0u : comb_b`, `need_b > work_bytes` guard preserved,
             `use_inplace_r` dispatches `<G, ..., true>` with `update_r = false` (no double injection!),
             while `!use_inplace_r` retains `<G, ..., false>` + `update_r = true` (preserving `up<G,16,true>`).

  4. R4_GR_INPLACE_R_NUMERIC_ORACLE_AND_LIVE_ISA (`imma_gr_u4_asym.hip`)
       - Live `hipcc --offload-arch=gfx1030 -std=c++20 -O3 --cuda-device-only -S` audit on
         `imma_gr_u4_asym.hip`: all 4 `INPLACE_R=true` prep instances (`G in {64,128} x {DO_MOE,WRITE_PREV}`)
         exist with `private_segment_fixed_size == 0`, `group_segment_fixed_size <= 2500`,
         `flat_load_dwordx4 == 0`, and vector `store_dwordx4` writes present; fallback `INPLACE_R=false`
         and `up<G,16,true/false>` instances remain intact.
       - Algorithm G cross-axis CCT (`inplace_r_env x do_moe x write_prev x rows x fused2_on x work_bytes`)
         including exact `comb_b = 128 KiB` scratch-savings boundary at `rows=16`.
       - 0-ULP bit-exact Python oracle across `{DO_MOE, WRITE_PREV, PLAIN} x rows in {1, 4, 8, 16}`
         plus 3 falsifying counterexamples (writeback after RMSNorm, double residual injection, zero injection).

  5. R5_ADVERSARIAL_24_MUTANT_KILL_MATRIX
       - 0 false positives on canonical golden fixtures (and on live sources once implemented).
       - 24/24 targeted single-fault adversarial mutants killed by exact rule prefix.

Algorithm G Coordinate Axes:
  - Build mode axis     : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, CUDA_CXX_HOST}
  - Env value axis      : {unset, "", "1", "0", 13 malformed strings}
  - Residual mode axis  : {DO_MOE, WRITE_PREV, PLAIN}
  - Row count axis      : {1, 2, 4, 8, 16}
  - Fused2 flag axis    : {False, True}
  - Work scratch axis   : {need_inplace - 16, need_inplace, need_deferred - 16, need_deferred}

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r8b_moe_vgpr_and_gr_inplace_test.py -v
"""

from __future__ import annotations

import math
import os
import random
import re
import shutil
import signal
import struct
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
HIP_COMPAT = REPO_ROOT / "third_party" / "upstream" / "engine" / "include" / "strata" / "hip_compat"

SRC_U4_EXP = GM_SRC / "imma_u4_experts.hip"
SRC_GR_ASYM = GM_SRC / "imma_gr_u4_asym.hip"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_MOE_R16_HIP_NONVOLATILE_SSEL_AND_BARRIER_SAFETY",
    "R2_MOE_R16_LIVE_GFX1030_VGPR_AND_FLAT_LOAD_AUDIT",
    "R3_GR_INPLACE_R_ENV_FAILCLOSED_AND_PREP_CONTRACT",
    "R4_GR_INPLACE_R_NUMERIC_ORACLE_AND_LIVE_ISA",
    "R5_ADVERSARIAL_24_MUTANT_KILL_MATRIX",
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

GU_R16_NAME = "imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel"
DOWN_R16_NAME = "imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel"
GR_PREP_NAME = "imma_gr_prep_norm_quant_s8_kernel"
GR_DISPATCH_NAME = "dispatch_gr_fused_g"
GR_ENV_FN_NAME = "imma_gr_u4_asym_inplace_r_enabled"


@dataclass(frozen=True)
class Finding:
    rule: str
    file: str
    detail: str


# ---------------------------------------------------------------------------
# Comment stripper & strict-balance 4-mode preprocessor with macro expansion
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


def _split_macro_args(arg_str: str) -> List[str]:
    args: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in arg_str:
        if ch in "([{":
            depth += 1
            cur.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur or args:
        args.append("".join(cur).strip())
    return args


def _expand_func_macro_in_line(line: str, name: str, params: List[str], body: str) -> str:
    """Expand function-like macro invocations `name(a, b, ...)` in a single C++ line."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    out: List[str] = []
    pos = 0
    n = len(line)
    while pos < n:
        m = pat.search(line, pos)
        if not m:
            out.append(line[pos:])
            break
        out.append(line[pos : m.start()])
        i = m.end()
        depth = 1
        while i < n and depth > 0:
            if line[i] == "(":
                depth += 1
            elif line[i] == ")":
                depth -= 1
            i += 1
        if depth != 0:
            out.append(line[m.start() :])
            break
        raw_args = line[m.end() : i - 1]
        actuals = _split_macro_args(raw_args) if params else []
        if len(actuals) != len(params):
            out.append(line[m.start() : i])
            pos = i
            continue
        expanded = body
        for p, a in zip(params, actuals):
            expanded = re.sub(rf"\b{re.escape(p)}\b", lambda _m, val=a: val, expanded)
        out.append(expanded)
        pos = i
    return "".join(out)


def preprocess_mode(src: str, base_macros: Dict[str, int], expand_macros: bool = True) -> Tuple[str, List[str]]:
    """
    Strict-balance conditional preprocessor with active-branch `#define`/`#undef` tracking
    and safe function/object macro expansion (needed to faithfully audit `HERD_MOE_R16_SEL_REF`
    or any custom macro wrapper across HIP_DEVICE vs MUSA_DEVICE).
    """
    clean = strip_comments(src)
    lines = clean.splitlines()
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
    func_macros: Dict[str, Tuple[List[str], str]] = {}
    obj_macros: Dict[str, str] = {}
    # Stack entries: (parent_active, branch_active, any_branch_taken)
    stack: List[Tuple[bool, bool, bool]] = []
    out: List[str] = []
    errors: List[str] = []

    def is_active() -> bool:
        return all(b for _, b, _ in stack)

    def apply_macros(text: str) -> str:
        if not expand_macros or (not func_macros and not obj_macros):
            return text
        cur = text
        for _ in range(3):
            nxt = cur
            for mname, (params, body) in func_macros.items():
                if mname in nxt:
                    nxt = _expand_func_macro_in_line(nxt, mname, params, body)
            for mname, body in obj_macros.items():
                if mname in nxt and body:
                    nxt = re.sub(rf"\b{re.escape(mname)}\b", lambda _m, val=body: val, nxt)
            if nxt == cur:
                break
            cur = nxt
        return cur

    for idx, ln in enumerate(joined, 1):
        m = re.match(r"^\s*#\s*(ifdef|ifndef|if|elif|else|endif|define|undef)\b(.*)$", ln)
        if not m:
            if is_active():
                out.append(apply_macros(ln))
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
                errors.append(f"line {idx}: stray #elif without matching #if")
                continue
            pa, _cur_b, taken = stack.pop()
            cond = (pa and not taken and _eval_pp_expr(rest, macros))
            stack.append((pa, cond, taken or cond))
        elif kind == "else":
            if not stack:
                errors.append(f"line {idx}: stray #else without matching #if")
                continue
            pa, _cur_b, taken = stack.pop()
            cond = pa and not taken
            stack.append((pa, cond, True))
        elif kind == "endif":
            if not stack:
                errors.append(f"line {idx}: stray #endif without matching #if")
                continue
            stack.pop()
        elif kind == "define":
            if is_active() and rest:
                fm = re.match(r"^([A-Za-z_]\w*)\(([^)]*)\)\s*(.*)$", rest)
                if fm:
                    mname = fm.group(1)
                    params = [p.strip() for p in fm.group(2).split(",") if p.strip()]
                    body = fm.group(3).strip()
                    macros[mname] = 1
                    # Track function-like macros whose bodies touch volatile/sel/auto/ref/s_sel
                    if re.search(r"\b(volatile|auto|sel|s_sel|const)\b", body):
                        func_macros[mname] = (params, body)
                else:
                    om = re.match(r"^([A-Za-z_]\w*)(?:\s+(.*))?$", rest)
                    if om:
                        mname = om.group(1)
                        body = (om.group(2) or "").strip()
                        try:
                            macros[mname] = int(body, 0) if body else 1
                        except ValueError:
                            macros[mname] = 1
                        if body and re.search(r"\b(volatile|auto|sel|s_sel)\b", body) and mname not in base_macros:
                            obj_macros[mname] = body
        elif kind == "undef":
            if is_active() and rest:
                tok = rest.split()[0]
                macros.pop(tok, None)
                func_macros.pop(tok, None)
                obj_macros.pop(tok, None)

    if stack:
        errors.append(f"unterminated preprocessor conditional: {len(stack)} unclosed #if block(s)")
    return "\n".join(out), errors


def extract_function_block(text: str, fn_name: str) -> Optional[Tuple[str, str]]:
    """
    Extract `(header_with_template, body_inside_braces)` for a C++/HIP function definition.
    Skips forward declarations ending with `;`.
    """
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(text):
        # Match balanced parameter list
        i = m.end()
        pdepth = 1
        n = len(text)
        while i < n and pdepth > 0:
            if text[i] == "(":
                pdepth += 1
            elif text[i] == ")":
                pdepth -= 1
            i += 1
        if pdepth != 0:
            continue
        # Scan qualifiers (const / noexcept) until `{` or `;`
        j = i
        while j < n and text[j] not in "{;":
            j += 1
        if j >= n or text[j] != "{":
            continue
        # Capture clean header starting right after the previous declaration/block (`}` or `;`)
        hdr_start = max(0, m.start() - 400)
        prev_sep = max(text.rfind("}", hdr_start, m.start()), text.rfind(";", hdr_start, m.start()))
        if prev_sep >= 0:
            hdr_start = prev_sep + 1
        t_pos = text.rfind("template", hdr_start, m.start())
        if t_pos >= 0:
            hdr_start = t_pos
        header = text[hdr_start:j].lstrip()
        # Match balanced function body `{ ... }`
        bdepth = 1
        k = j + 1
        while k < n and bdepth > 0:
            if text[k] == "{":
                bdepth += 1
            elif text[k] == "}":
                bdepth -= 1
            k += 1
        if bdepth != 0:
            continue
        return header, text[j + 1 : k - 1]
    return None


def extract_brace_block_after(text: str, start_idx: int) -> Optional[Tuple[int, int, str]]:
    """Find the first `{ ... }` block starting at or after `start_idx`, returning `(open_idx, close_idx, inner)`."""
    n = len(text)
    j = text.find("{", start_idx)
    if j < 0:
        return None
    depth = 1
    k = j + 1
    while k < n and depth > 0:
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
        k += 1
    if depth != 0:
        return None
    return j, k, text[j + 1 : k - 1]


# ---------------------------------------------------------------------------
# R1 Auditor: MoE R16 HIP non-volatile s_sel + barrier safety + MUSA 14/14 parity
# ---------------------------------------------------------------------------
VOLATILE_SSEL_RE = re.compile(r"\bvolatile\b[^;\n]*\bs_sel\b")
CONST_VOLATILE_AUTO_SSEL_RE = re.compile(
    r"\bconst\s+volatile\s+auto\s*&\s*sel\s*=\s*\(?\s*s_sel\s*\)?\s*;"
)
NONVOLATILE_AUTO_SSEL_RE = re.compile(
    r"\bconst\s+auto\s*&\s*sel\s*=\s*\(?\s*s_sel\s*\)?\s*;"
)
TID0_SSEL_WRITE_RE = re.compile(r"\bif\s*\(\s*tid\s*==\s*0\s*\)\s*\{")
SYNC_RE = re.compile(r"\b__syncthreads\s*\(\s*\)\s*;")


def _find_ssel_write_block(body: str) -> Optional[Tuple[int, int]]:
    """Locate the `if (tid == 0) { ... s_sel. ... }` publication block inside an R16 MoE kernel."""
    for m in TID0_SSEL_WRITE_RE.finditer(body):
        blk = extract_brace_block_after(body, m.start())
        if blk is None:
            continue
        _open_i, close_i, inner = blk
        if "s_sel." in inner and "s_sel.cnt" in inner:
            return m.start(), close_i
    return None


def audit_r1_moe_r16_ssel(u4_src: str) -> List[Finding]:
    findings: List[Finding] = []
    mode_texts: Dict[str, str] = {}
    for mname, macros in MODES.items():
        pp, errs = preprocess_mode(u4_src, macros, expand_macros=True)
        for e in errs:
            findings.append(Finding("R1_PP_IMBALANCE", "imma_u4_experts.hip", f"{mname}: {e}"))
        mode_texts[mname] = pp

    kernel_specs = [
        (GU_R16_NAME, 7, ("cnt", "tok_lo", "dst_lo", "out_base", "x_u32", "wg_sc")),
        (DOWN_R16_NAME, 7, ("cnt", "dst_lo", "out_base", "d_ptr0", "h_u32_preq", "wd_sc")),
    ]

    for mname in ("HIP_DEVICE", "MUSA_DEVICE"):
        txt = mode_texts[mname]
        for kname, expected_cnt, required_fields in kernel_specs:
            blk = extract_function_block(txt, kname)
            if blk is None:
                findings.append(Finding("R1_KERNEL_MISSING", "imma_u4_experts.hip", f"{mname}: missing {kname}"))
                continue
            _hdr, body = blk

            # Locate `if (tid == 0) { s_sel... }` publication block
            wspan = _find_ssel_write_block(body)
            if wspan is None:
                findings.append(
                    Finding(
                        "R1_SSEL_WRITE_BLOCK_MISSING",
                        "imma_u4_experts.hip",
                        f"{mname}:{kname} missing `if (tid == 0)` s_sel publication block",
                    )
                )
                continue
            w_start, w_end = wspan

            # Pre-write barrier redline: `__syncthreads()` must occur shortly before `if (tid == 0)`
            pre_window = body[max(0, w_start - 300) : w_start]
            if not SYNC_RE.search(pre_window):
                findings.append(
                    Finding(
                        "R1_SSEL_PRE_WRITE_BARRIER_MISSING",
                        "imma_u4_experts.hip",
                        f"{mname}:{kname} missing `__syncthreads()` before `if (tid == 0)` s_sel publish",
                    )
                )

            # Post-write barrier redline: `__syncthreads()` MUST appear strictly AFTER `if (tid == 0)`
            # and strictly BEFORE the first post-write `s_sel` read!
            after_write = body[w_end:]
            first_read_m = re.search(r"\bs_sel\b", after_write)
            if first_read_m is None:
                findings.append(
                    Finding(
                        "R1_SSEL_READS_MISSING",
                        "imma_u4_experts.hip",
                        f"{mname}:{kname} has zero post-write `s_sel` reads",
                    )
                )
                continue
            between = after_write[: first_read_m.start()]
            if not SYNC_RE.search(between):
                findings.append(
                    Finding(
                        "R1_SSEL_POST_WRITE_BARRIER_MISSING",
                        "imma_u4_experts.hip",
                        f"{mname}:{kname} missing `__syncthreads()` between `tid==0` s_sel write and first read",
                    )
                )

            # Confirm core s_sel fields are still genuinely read in the post-write region
            for fld in required_fields:
                if not re.search(rf"\b(?:sel|s_sel)\.{re.escape(fld)}\b", after_write):
                    findings.append(
                        Finding(
                            "R1_SSEL_FIELD_READ_MISSING",
                            "imma_u4_experts.hip",
                            f"{mname}:{kname} missing post-barrier read of .{fld}",
                        )
                    )

            if mname == "HIP_DEVICE":
                vol_hits = VOLATILE_SSEL_RE.findall(after_write)
                if vol_hits:
                    findings.append(
                        Finding(
                            "R1_HIP_SSEL_STILL_VOLATILE",
                            "imma_u4_experts.hip",
                            f"HIP_DEVICE:{kname} still has {len(vol_hits)} volatile `s_sel` reference(s): {vol_hits[:2]}",
                        )
                    )
                nonvol_refs = NONVOLATILE_AUTO_SSEL_RE.findall(after_write)
                direct_reads = re.findall(r"\bs_sel\.[A-Za-z_]\w*\b", after_write)
                if len(nonvol_refs) < expected_cnt and len(direct_reads) < expected_cnt:
                    findings.append(
                        Finding(
                            "R1_HIP_NONVOLATILE_REF_COUNT",
                            "imma_u4_experts.hip",
                            f"HIP_DEVICE:{kname} expected >= {expected_cnt} non-volatile s_sel reads, "
                            f"found {len(nonvol_refs)} ref(s) and {len(direct_reads)} direct read(s)",
                        )
                    )
            else:
                # MUSA_DEVICE zero-regression redline: all 7 per kernel (14 total) volatile refs MUST stay
                musa_vol_cnt = len(CONST_VOLATILE_AUTO_SSEL_RE.findall(after_write))
                if musa_vol_cnt != expected_cnt:
                    findings.append(
                        Finding(
                            "R1_MUSA_SSEL_VOLATILE_REGRESSION",
                            "imma_u4_experts.hip",
                            f"MUSA_DEVICE:{kname} expected exactly {expected_cnt} `const volatile auto& sel = s_sel;` "
                            f"bindings, found {musa_vol_cnt}",
                        )
                    )
    return findings


# ---------------------------------------------------------------------------
# R3 Auditor: GR INPLACE_R fail-closed env + prep lexical-order + dispatch
# ---------------------------------------------------------------------------
def _extract_if_else_branch(text: str, anchor_re: str) -> Optional[Tuple[int, int, str]]:
    m = re.search(anchor_re, text)
    if not m:
        return None
    blk = extract_brace_block_after(text, m.end() - 1)
    if blk is None:
        return None
    open_i, close_i, inner = blk
    return m.start(), close_i, inner


def audit_r3_gr_inplace_r(gr_src: str) -> List[Finding]:
    findings: List[Finding] = []
    mode_texts: Dict[str, str] = {}
    for mname, macros in MODES.items():
        pp, errs = preprocess_mode(gr_src, macros, expand_macros=False)
        for e in errs:
            findings.append(Finding("R3_PP_IMBALANCE", "imma_gr_u4_asym.hip", f"{mname}: {e}"))
        mode_texts[mname] = pp

    # 1. Fail-closed toggle function `imma_gr_u4_asym_inplace_r_enabled()`
    for mname in ("HIP_DEVICE", "HIP_CXX_HOST", "MUSA_DEVICE"):
        txt = mode_texts[mname]
        env_blk = extract_function_block(txt, GR_ENV_FN_NAME)
        if env_blk is None:
            findings.append(
                Finding("R3_ENV_FN_MISSING", "imma_gr_u4_asym.hip", f"{mname}: missing {GR_ENV_FN_NAME}()")
            )
            continue
        _ehdr, ebody = env_blk
        if "HERD_MUSA_GR_U4_ASYM_INPLACE_R" not in ebody:
            findings.append(
                Finding(
                    "R3_ENV_VAR_NAME",
                    "imma_gr_u4_asym.hip",
                    f"{mname}: {GR_ENV_FN_NAME} does not query HERD_MUSA_GR_U4_ASYM_INPLACE_R",
                )
            )
        if not re.search(r"if\s*\(\s*!\s*v\s*\|\|\s*!\s*\*\s*v\s*\)\s*return\s+true\s*;", ebody):
            findings.append(
                Finding(
                    "R3_ENV_DEFAULT_ON",
                    "imma_gr_u4_asym.hip",
                    f"{mname}: {GR_ENV_FN_NAME} must default unset/empty to true",
                )
            )
        if not re.search(r"std::abort\s*\(\s*\)\s*;", ebody) or "FATAL" not in ebody:
            findings.append(
                Finding(
                    "R3_ENV_FAILCLOSED",
                    "imma_gr_u4_asym.hip",
                    f"{mname}: {GR_ENV_FN_NAME} must fail-closed with FATAL stderr + std::abort()",
                )
            )

    # 2. Prep kernel signature, comb_out guard, in-place writeback & strict lexical order before RMSNorm
    for mname in ("HIP_DEVICE", "MUSA_DEVICE"):
        txt = mode_texts[mname]
        prep_blk = extract_function_block(txt, GR_PREP_NAME)
        if prep_blk is None:
            findings.append(
                Finding("R3_PREP_KERNEL_MISSING", "imma_gr_u4_asym.hip", f"{mname}: missing {GR_PREP_NAME}")
            )
            continue
        phdr, pbody = prep_blk

        # Template parameter: bool INPLACE_R = false
        if not re.search(
            r"template\s*<\s*int\s+G\s*,\s*bool\s+DO_MOE\s*,\s*bool\s+WRITE_PREV\s*,\s*bool\s+INPLACE_R\s*=\s*false\s*>",
            phdr,
        ):
            findings.append(
                Finding(
                    "R3_PREP_TEMPLATE_SIG",
                    "imma_gr_u4_asym.hip",
                    f"{mname}: {GR_PREP_NAME} must declare `<int G, bool DO_MOE, bool WRITE_PREV, bool INPLACE_R = false>`",
                )
            )

        # First parameter must be mutable `float* __restrict__ r_io` (NOT `const float*`)
        param_m = re.search(rf"{re.escape(GR_PREP_NAME)}\s*\(([^)]*)\)", phdr, re.S)
        first_param = param_m.group(1).split(",")[0].strip() if param_m else ""
        if re.search(r"\bconst\b", first_param) or not re.search(r"\bfloat\s*\*\s*__restrict__\s*r_io\b", first_param):
            findings.append(
                Finding(
                    "R3_PREP_RIO_CONST",
                    "imma_gr_u4_asym.hip",
                    f"{mname}: {GR_PREP_NAME} first parameter must be mutable `float* __restrict__ r_io`, got `{first_param}`",
                )
            )

        # Locate RMSNorm anchor (MUST follow both INPLACE_R writeback blocks!)
        rms_m = re.search(r"\bconst\s+float\s+ss0\s*=\s*f0\.x\s*\*\s*f0\.x", pbody)
        if rms_m is None:
            findings.append(
                Finding("R3_PREP_RMSNORM_ANCHOR", "imma_gr_u4_asym.hip", f"{mname}: missing RMSNorm ss0 anchor")
            )
            continue
        rms_pos = rms_m.start()

        # Verify zero r_io writes AFTER RMSNorm starts (catches moving writeback after normalization!)
        post_rms = pbody[rms_pos:]
        if re.search(r"r_io\s*\+\s*stream_off", post_rms) or re.search(r"\br4_w\b", post_rms):
            findings.append(
                Finding(
                    "R3_PREP_INPLACE_ORDER",
                    "imma_gr_u4_asym.hip",
                    f"{mname}: {GR_PREP_NAME} writes `r_io` AFTER RMSNorm overwrites f0/f1 (corrupts residual!)",
                )
            )

        pre_rms = pbody[:rms_pos]
        # Extract DO_MOE branch and WRITE_PREV branch strictly inside pre_rms
        domoe_branch = _extract_if_else_branch(pre_rms, r"\bif\s+constexpr\s*\(\s*DO_MOE\s*\)\s*\{")
        wprev_branch = _extract_if_else_branch(pre_rms, r"\belse\s+if\s+constexpr\s*\(\s*WRITE_PREV\s*\)\s*\{")
        if domoe_branch is None:
            findings.append(
                Finding("R3_PREP_DOMOE_BRANCH", "imma_gr_u4_asym.hip", f"{mname}: missing DO_MOE branch before RMSNorm")
            )
        else:
            _ds, _de, dbody = domoe_branch
            # comb_out write MUST be guarded by `if constexpr (!INPLACE_R)`
            not_inp = _extract_if_else_branch(dbody, r"\bif\s+constexpr\s*\(\s*!\s*INPLACE_R\s*\)\s*\{")
            if not_inp is None or "comb_out" not in not_inp[2]:
                findings.append(
                    Finding(
                        "R3_PREP_DOMOE_COMBOUT_GUARD",
                        "imma_gr_u4_asym.hip",
                        f"{mname}: DO_MOE `comb_out` write must be guarded by `if constexpr (!INPLACE_R)`",
                    )
                )
            # FMA must precede `if constexpr (INPLACE_R)` writeback
            fma_matches = list(re.finditer(r"\bf1\s*=\s*\{\s*fmaf\s*\(", dbody))
            inp_blk = _extract_if_else_branch(dbody, r"\bif\s+constexpr\s*\(\s*INPLACE_R\s*\)\s*\{")
            if inp_blk is None:
                findings.append(
                    Finding(
                        "R3_PREP_DOMOE_INPLACE_WRITE",
                        "imma_gr_u4_asym.hip",
                        f"{mname}: DO_MOE missing `if constexpr (INPLACE_R)` in-place r_io writeback before RMSNorm",
                    )
                )
            else:
                inp_start, _inp_end, inp_inner = inp_blk
                if not fma_matches or inp_start < fma_matches[-1].start():
                    findings.append(
                        Finding(
                            "R3_PREP_INPLACE_ORDER",
                            "imma_gr_u4_asym.hip",
                            f"{mname}: DO_MOE INPLACE_R writeback must occur AFTER residual FMA",
                        )
                    )
                has_ptr = bool(re.search(r"reinterpret_cast\s*<\s*float4\s*\*\s*>\s*\(\s*r_io\s*\+\s*stream_off\s*\)", inp_inner))
                has_lo = bool(re.search(r"\[\s*tid\s*\]\s*=\s*f0\s*;", inp_inner))
                has_hi = bool(re.search(r"\[\s*256\s*\+\s*tid\s*\]\s*=\s*f1\s*;", inp_inner))
                if not has_ptr:
                    findings.append(
                        Finding(
                            "R3_PREP_DOMOE_INPLACE_WRITE",
                            "imma_gr_u4_asym.hip",
                            f"{mname}: DO_MOE INPLACE_R block missing float4* store to `r_io + stream_off`",
                        )
                    )
                if not (has_lo and has_hi):
                    findings.append(
                        Finding(
                            "R3_PREP_INPLACE_HALF_WRITE",
                            "imma_gr_u4_asym.hip",
                            f"{mname}: DO_MOE INPLACE_R block must store BOTH [tid]=f0 and [256+tid]=f1",
                        )
                    )

        if wprev_branch is None:
            findings.append(
                Finding("R3_PREP_WRITEPREV_BRANCH", "imma_gr_u4_asym.hip", f"{mname}: missing WRITE_PREV branch before RMSNorm")
            )
        else:
            _ws, _we, wbody = wprev_branch
            fma_matches = list(re.finditer(r"\bf1\s*=\s*\{\s*fmaf\s*\(", wbody))
            inp_blk = _extract_if_else_branch(wbody, r"\bif\s+constexpr\s*\(\s*INPLACE_R\s*\)\s*\{")
            if inp_blk is None:
                findings.append(
                    Finding(
                        "R3_PREP_WRITEPREV_INPLACE_WRITE",
                        "imma_gr_u4_asym.hip",
                        f"{mname}: WRITE_PREV missing `if constexpr (INPLACE_R)` in-place r_io writeback before RMSNorm",
                    )
                )
            else:
                inp_start, _inp_end, inp_inner = inp_blk
                if not fma_matches or inp_start < fma_matches[-1].start():
                    findings.append(
                        Finding(
                            "R3_PREP_INPLACE_ORDER",
                            "imma_gr_u4_asym.hip",
                            f"{mname}: WRITE_PREV INPLACE_R writeback must occur AFTER residual FMA",
                        )
                    )
                has_ptr = bool(re.search(r"reinterpret_cast\s*<\s*float4\s*\*\s*>\s*\(\s*r_io\s*\+\s*stream_off\s*\)", inp_inner))
                has_lo = bool(re.search(r"\[\s*tid\s*\]\s*=\s*f0\s*;", inp_inner))
                has_hi = bool(re.search(r"\[\s*256\s*\+\s*tid\s*\]\s*=\s*f1\s*;", inp_inner))
                if not has_ptr:
                    findings.append(
                        Finding(
                            "R3_PREP_WRITEPREV_INPLACE_WRITE",
                            "imma_gr_u4_asym.hip",
                            f"{mname}: WRITE_PREV INPLACE_R block missing float4* store to `r_io + stream_off`",
                        )
                    )
                if not (has_lo and has_hi):
                    findings.append(
                        Finding(
                            "R3_PREP_INPLACE_HALF_WRITE",
                            "imma_gr_u4_asym.hip",
                            f"{mname}: WRITE_PREV INPLACE_R block must store BOTH [tid]=f0 and [256+tid]=f1",
                        )
                    )

    # 3. dispatch_gr_fused_g main 4-launch path contract
    for mname in ("HIP_DEVICE", "HIP_CXX_HOST", "MUSA_DEVICE"):
        txt = mode_texts[mname]
        disp_blk = extract_function_block(txt, GR_DISPATCH_NAME)
        if disp_blk is None:
            findings.append(
                Finding("R3_DISPATCH_MISSING", "imma_gr_u4_asym.hip", f"{mname}: missing {GR_DISPATCH_NAME}")
            )
            continue
        _dhdr, dbody = disp_blk

        if not re.search(rf"\b{re.escape(GR_ENV_FN_NAME)}\s*\(\s*\)", dbody):
            findings.append(
                Finding(
                    "R3_DISPATCH_ENV_CALL",
                    "imma_gr_u4_asym.hip",
                    f"{mname}: {GR_DISPATCH_NAME} does not call {GR_ENV_FN_NAME}()",
                )
            )

        # Isolate main 4-launch path strictly AFTER `stage2_b`
        s2_m = re.search(r"\bstage2_b\s*=", dbody)
        down_m = re.search(r"imma_gr_down_u4_asym_rN_kernel\s*<", dbody)
        if s2_m is None or down_m is None or down_m.start() <= s2_m.start():
            findings.append(
                Finding("R3_DISPATCH_STAGE_ANCHOR", "imma_gr_u4_asym.hip", f"{mname}: missing stage2_b..down anchor")
            )
            continue
        main_prep = dbody[s2_m.start() : down_m.start()]

        if not re.search(
            r"\buse_inplace_r\s*=\s*inplace_r\s*&&\s*\(\s*(?:do_moe\s*\|\|\s*write_prev|write_prev\s*\|\|\s*do_moe)\s*\)\s*;",
            main_prep,
        ):
            findings.append(
                Finding(
                    "R3_DISPATCH_USE_INPLACE_EXPR",
                    "imma_gr_u4_asym.hip",
                    f"{mname}: main path must define `use_inplace_r = inplace_r && (do_moe || write_prev);`",
                )
            )
        if not re.search(r"\bcomb_b_stage\s*=\s*use_inplace_r\s*\?\s*0u?\s*:\s*comb_b\s*;", main_prep):
            findings.append(
                Finding(
                    "R3_DISPATCH_COMB_STAGE",
                    "imma_gr_u4_asym.hip",
                    f"{mname}: main path must compute `comb_b_stage = use_inplace_r ? 0u : comb_b;`",
                )
            )
        if not re.search(r"\bneed_b\s*=\s*part_b\s*\+\s*comb_b_stage\s*\+", main_prep):
            findings.append(
                Finding(
                    "R3_DISPATCH_COMB_STAGE",
                    "imma_gr_u4_asym.hip",
                    f"{mname}: main path `need_b` must use `comb_b_stage` (not raw `comb_b`)",
                )
            )
        if not re.search(r"\bif\s*\(\s*need_b\s*>\s*work_bytes\s*\)\s*return\s+false\s*;", main_prep):
            findings.append(
                Finding(
                    "R3_DISPATCH_SCRATCH_GUARD",
                    "imma_gr_u4_asym.hip",
                    f"{mname}: main 4-launch path missing `if (need_b > work_bytes) return false;`",
                )
            )
        if not re.search(r"\bcomb_buf\s*=\s*\(\s*do_moe\s*&&\s*!\s*use_inplace_r\s*\)\s*\?", main_prep):
            findings.append(
                Finding(
                    "R3_DISPATCH_COMB_BUF_GUARD",
                    "imma_gr_u4_asym.hip",
                    f"{mname}: `comb_buf` must be nullptr when `use_inplace_r` is true",
                )
            )

        # Audit do_moe / write_prev / plain dispatch branches inside main_prep
        domoe_disp = _extract_if_else_branch(main_prep, r"\bif\s*\(\s*do_moe\s*\)\s*\{")
        wprev_disp = _extract_if_else_branch(main_prep, r"\belse\s+if\s*\(\s*write_prev\s*\)\s*\{")
        if domoe_disp is None or wprev_disp is None:
            findings.append(
                Finding("R3_DISPATCH_BRANCHES", "imma_gr_u4_asym.hip", f"{mname}: missing do_moe / write_prev dispatch")
            )
        else:
            for bname, bbody, tmpl_prefix in (
                ("do_moe", domoe_disp[2], r"G(?:_DOWN)?\s*,\s*true\s*,\s*false"),
                ("write_prev", wprev_disp[2], r"G(?:_DOWN)?\s*,\s*false\s*,\s*true"),
            ):
                true_br = _extract_if_else_branch(bbody, r"\bif\s*\(\s*use_inplace_r\s*\)\s*\{")
                if true_br is None:
                    findings.append(
                        Finding(
                            "R3_DISPATCH_INPLACE_BRANCH",
                            "imma_gr_u4_asym.hip",
                            f"{mname}:{bname} missing `if (use_inplace_r)` branch",
                        )
                    )
                    continue
                tb_start, tb_end, tb_inner = true_br
                if not re.search(rf"{GR_PREP_NAME}\s*<\s*{tmpl_prefix}\s*,\s*true\s*>", tb_inner):
                    findings.append(
                        Finding(
                            "R3_DISPATCH_INPLACE_LAUNCH",
                            "imma_gr_u4_asym.hip",
                            f"{mname}:{bname} `if (use_inplace_r)` must launch `<{tmpl_prefix}, true>`",
                        )
                    )
                if re.search(r"\bupdate_r\s*=\s*true\s*;", tb_inner):
                    findings.append(
                        Finding(
                            "R3_DISPATCH_DOUBLE_UPDATE_R",
                            "imma_gr_u4_asym.hip",
                            f"{mname}:{bname} `if (use_inplace_r)` MUST NOT set `update_r = true` (double residual injection!)",
                        )
                    )
                if bname == "do_moe" and "comb_buf" in tb_inner:
                    findings.append(
                        Finding(
                            "R3_DISPATCH_COMB_BUF_GUARD",
                            "imma_gr_u4_asym.hip",
                            f"{mname}:do_moe `if (use_inplace_r)` must pass `nullptr`, not `comb_buf`",
                        )
                    )
                else_br = _extract_if_else_branch(bbody[tb_end:], r"\belse\s*\{")
                if else_br is None:
                    findings.append(
                        Finding(
                            "R3_DISPATCH_FALLBACK_BRANCH",
                            "imma_gr_u4_asym.hip",
                            f"{mname}:{bname} missing `else` fallback branch for INPLACE_R=0",
                        )
                    )
                else:
                    eb_inner = else_br[2]
                    if not re.search(rf"{GR_PREP_NAME}\s*<\s*{tmpl_prefix}\s*,\s*false\s*>", eb_inner):
                        findings.append(
                            Finding(
                                "R3_DISPATCH_FALLBACK_LAUNCH",
                                "imma_gr_u4_asym.hip",
                                f"{mname}:{bname} `else` fallback must launch `<{tmpl_prefix}, false>`",
                            )
                        )
                    if not re.search(r"\bupdate_r\s*=\s*true\s*;", eb_inner):
                        findings.append(
                            Finding(
                                "R3_DISPATCH_FALLBACK_UPDATE_R",
                                "imma_gr_u4_asym.hip",
                                f"{mname}:{bname} `else` fallback MUST set `update_r = true` (zero residual injection!)",
                            )
                        )

        # Verify downstream `launch_gr_up_kernel` still forwards runtime `update_r` (keeps up<G,16,true/false> alive)
        post_down = dbody[down_m.start() :]
        if mname in ("HIP_DEVICE", "HIP_CXX_HOST"):
            if not re.search(r"launch_gr_up_kernel\s*<\s*G(?:_UP)?\s*,\s*16\s*>\s*\([^;]*\bupdate_r\b", post_down, re.S):
                findings.append(
                    Finding(
                        "R3_DISPATCH_UP_R16_UPDATE_R",
                        "imma_gr_u4_asym.hip",
                        f"{mname}: `launch_gr_up_kernel<G, 16>` must continue passing `update_r` (preserves R6 compatibility)",
                    )
                )
    return findings


# ---------------------------------------------------------------------------
# Live `hipcc --offload-arch=gfx1030 -O3 --cuda-device-only -S` ISA Parser
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    lds: int
    spill: int
    flat_load_x4: int
    flat_load_glc_dlc: int
    global_load_x4: int
    store_x4: int
    dot4: int


def compile_gfx1030_isa(src_path: Path, target_regexes: Sequence[str]) -> Tuple[Dict[str, KernelIsaStats], Optional[str]]:
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    if not Path(hipcc).exists():
        raise unittest.SkipTest("hipcc not available on host")
    with tempfile.TemporaryDirectory(prefix="wave_r8b_isa_") as td:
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
            f"-I{REPO_ROOT / 'third_party/upstream/engine/include'}",
            f"-I{REPO_ROOT / 'third_party/upstream/engine/src/kernels/cuda'}",
            f"-I{REPO_ROOT / 'third_party/upstream/engine/src/kernels'}",
            f"-I{GM_SRC}",
            f"-I{REPO_ROOT / 'features/grouped-moe/include'}",
            f"-I{REPO_ROOT / 'third_party/upstream/engine/src/poly'}",
            str(src_path),
            "-o",
            str(asm_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        if res.returncode != 0 or not asm_path.exists():
            return {}, f"hipcc failed rc={res.returncode}: {(res.stderr or res.stdout)[-1400:]}"
        asm = asm_path.read_text(encoding="utf-8", errors="replace")

    # Parse YAML `.amdgpu_metadata` entries (each starts at `\n  - .args:`) in O(N) linear time
    meta: Dict[str, Tuple[int, int, int, int]] = {}
    ksec_idx = asm.find("amdhsa.kernels:")
    ksec = asm[ksec_idx:] if ksec_idx >= 0 else asm
    for blk in ksec.split("\n  - .args:")[1:]:
        end_i = blk.find("\namdhsa.")
        if end_i >= 0:
            blk = blk[:end_i]
        nm_m = re.search(r"\.name:\s+(\S+)", blk)
        vgpr_m = re.search(r"\.vgpr_count:\s+(\d+)", blk)
        sgpr_m = re.search(r"\.sgpr_count:\s+(\d+)", blk)
        lds_m = re.search(r"\.group_segment_fixed_size:\s+(\d+)", blk)
        spil_m = re.search(r"\.private_segment_fixed_size:\s+(\d+)", blk)
        if nm_m and vgpr_m and lds_m and spil_m:
            meta[nm_m.group(1)] = (
                int(vgpr_m.group(1)),
                int(sgpr_m.group(1)) if sgpr_m else 0,
                int(lds_m.group(1)),
                int(spil_m.group(1)),
            )

    stats: Dict[str, KernelIsaStats] = {}
    for nm, (vgpr, sgpr, lds, spill) in meta.items():
        if not any(re.search(rx, nm) for rx in target_regexes):
            continue
        pos = asm.find("\n" + nm + ":")
        if pos < 0 and asm.startswith(nm + ":"):
            pos = 0
        end = asm.find("\n.Lfunc_end", pos) if pos >= 0 else -1
        if pos < 0 or end <= pos:
            return {}, f"failed to locate assembly body for symbol {nm}"
        body = asm[pos:end]
        flat_x4 = len(re.findall(r"\bflat_load_dwordx4\b", body))
        flat_glc = len(re.findall(r"\bflat_load_\w+[^\n]*(?:\bglc\b|\bdlc\b)", body))
        glob_x4 = len(re.findall(r"\bglobal_load_dwordx4\b", body))
        store_x4 = len(re.findall(r"\b(?:global|flat)_store_dwordx4\b", body))
        dot4 = len(re.findall(r"\bv_dot4_u32_u8\b", body))
        stats[nm] = KernelIsaStats(
            name=nm,
            vgpr=vgpr,
            sgpr=sgpr,
            lds=lds,
            spill=spill,
            flat_load_x4=flat_x4,
            flat_load_glc_dlc=flat_glc,
            global_load_x4=glob_x4,
            store_x4=store_x4,
            dot4=dot4,
        )
    return stats, None


# ---------------------------------------------------------------------------
# Algorithm G Cross-Axis Dispatch Oracle & 0-ULP Numerical Equivalence Oracle
# ---------------------------------------------------------------------------
def f32(x: float) -> float:
    if math.isnan(x) or math.isinf(x):
        return x
    if abs(x) > 3.4028234663852886e38:
        return math.copysign(float("inf"), x)
    return struct.unpack("<f", struct.pack("<f", x))[0]


def fma_f32(a: float, b: float, c: float) -> float:
    return f32(math.fma(f32(a), f32(b), f32(c)))


def sigmoid_f32(x: float) -> float:
    x = f32(x)
    if x < -88.0:
        return 0.0
    return f32(1.0 / f32(1.0 + f32(math.exp(-x))))


def align16(n: int) -> int:
    return (n + 15) & ~15


def gr_inplace_dispatch_oracle(
    *,
    inplace_r_env: bool,
    do_moe: bool,
    write_prev: bool,
    rows: int,
    fused2_on: bool,
    work_bytes: int,
    g_size: int = 128,
    hc_lr: int = 256,
    fused_inj: bool = True,
) -> Tuple[str, bool, bool, int]:
    """
    Exact contract oracle for `dispatch_gr_fused_g<G>` across Algorithm G coordinates.
    Returns `(outcome, prep_inplace_r, up_update_r, need_bytes)`:
      outcome in {"FUSED2_2LAUNCH", "FUSED_UP_R4_3LAUNCH", "MAIN_4LAUNCH", "REJECT_OOM"}.
    """
    n_act = (hc_lr + 4) if fused_inj else hc_lr
    part_stride = (n_act + 15) & ~15
    part_b = align16(rows * 4 * part_stride * 4)
    comb_b = align16(rows * 2048 * 4) if do_moe else 0

    if fused2_on and rows in (1, 2):
        need = part_b + comb_b
        if need > work_bytes:
            return ("REJECT_OOM", False, False, need)
        return ("FUSED2_2LAUNCH", False, do_moe or write_prev, need)

    seg_groups = 2048 // g_size
    up_groups = 256 // g_size
    stage1_b = (
        align16(4 * rows * 512 * 4)
        + align16(4 * rows * 4)
        + align16(4 * rows * seg_groups * 4)
        + align16(4 * rows * 4)
    )
    stage2_b = align16(rows * 64 * 4) + align16(rows * 4) + align16(rows * up_groups * 4)
    use_inplace = inplace_r_env and (do_moe or write_prev)
    comb_b_stage = 0 if use_inplace else comb_b
    use_fused_up_r4 = fused2_on and rows in (3, 4)
    need = part_b + comb_b_stage + (stage1_b if use_fused_up_r4 else max(stage1_b, stage2_b))
    if need > work_bytes:
        return ("REJECT_OOM", False, False, need)
    prep_inplace = use_inplace
    up_update_r = (do_moe or write_prev) and (not use_inplace)
    kind = "FUSED_UP_R4_3LAUNCH" if use_fused_up_r4 else "MAIN_4LAUNCH"
    return (kind, prep_inplace, up_update_r, need)


def simulate_gr_prep_and_up(
    *,
    mode: str,  # "DO_MOE" | "WRITE_PREV" | "PLAIN"
    rows: int,
    d_seg: int,
    inplace_r: bool,
    r_io_init: List[List[List[float]]],  # [rows][4][d_seg]
    w_norm: List[List[float]],           # [4][d_seg]
    prev_inj: List[List[float]],         # [rows][4]
    block_out: List[List[float]],        # [rows][d_seg]
    fo: List[List[float]],               # [rows][d_seg]
    sg: List[float],                     # [rows]
    d_exp: List[List[List[float]]],      # [rows][n_used][d_seg]
    w_moe: List[List[float]],            # [rows][n_used]
    up_gate: List[List[List[float]]],    # [rows][4][d_seg] simulated sigmoid up gates
    eps: float = 1e-6,
    bug_mode: str = "NONE",              # "NONE" | "WRITE_AFTER_RMSNORM" | "DOUBLE_UPDATE_R" | "ZERO_UPDATE_R"
) -> Tuple[List[List[List[float]]], List[List[List[float]]], List[List[float]]]:
    """
    Bit-faithful 0-ULP reference simulation comparing INPLACE_R=true (prep writes r_io before RMSNorm,
    up runs UPDATE_R=false) against INPLACE_R=false (prep writes comb_buf, up runs UPDATE_R=true),
    plus 3 falsifying bug modes.
    """
    r_io = [[[f32(r_io_init[r][ks][j]) for j in range(d_seg)] for ks in range(4)] for r in range(rows)]
    gr_xn = [[[0.0] * d_seg for _ in range(4)] for _ in range(rows)]
    comb_buf = [[0.0] * d_seg for _ in range(rows)]
    n_used = len(w_moe[0]) if mode == "DO_MOE" else 0

    # Stage 1: prep_norm_quant_s8
    for r in range(rows):
        for ks in range(4):
            if mode == "DO_MOE":
                sgv = sigmoid_f32(sg[r])
                comb = [f32(fo[r][j] * sgv) for j in range(d_seg)]
                for k in range(n_used):
                    wk = f32(w_moe[r][k])
                    for j in range(d_seg):
                        comb[j] = fma_f32(wk, d_exp[r][k][j], comb[j])
                if (not inplace_r or bug_mode == "DOUBLE_UPDATE_R") and ks == 0:
                    comb_buf[r] = list(comb)
                gw = f32(2.0 * sigmoid_f32(f32(prev_inj[r][ks] * 0.25)))
                f_vals = [fma_f32(comb[j], gw, r_io[r][ks][j]) for j in range(d_seg)]
                if inplace_r and bug_mode != "WRITE_AFTER_RMSNORM":
                    r_io[r][ks] = list(f_vals)
            elif mode == "WRITE_PREV":
                gw = f32(2.0 * sigmoid_f32(f32(prev_inj[r][ks] * 0.25)))
                f_vals = [fma_f32(block_out[r][j], gw, r_io[r][ks][j]) for j in range(d_seg)]
                if inplace_r and bug_mode != "WRITE_AFTER_RMSNORM":
                    r_io[r][ks] = list(f_vals)
            else:
                f_vals = list(r_io[r][ks])

            # RMSNorm overwrites f_vals -> gr_xn
            ss = 0.0
            for j in range(d_seg):
                ss = f32(ss + f32(f_vals[j] * f_vals[j]))
            inv = f32(1.0 / math.sqrt(f32(ss * f32(1.0 / float(d_seg)) + eps)))
            xn = [f32(f32(f_vals[j] * inv) * w_norm[ks][j]) for j in range(d_seg)]
            gr_xn[r][ks] = xn
            if inplace_r and mode in ("DO_MOE", "WRITE_PREV") and bug_mode == "WRITE_AFTER_RMSNORM":
                r_io[r][ks] = list(xn)  # BUG: writes normalized gr_xn instead of unnormalized residual!

    # Stage 4: up_gate_mean (optional deferred r_io update + weighted mean of gr_xn)
    do_up_update = (mode in ("DO_MOE", "WRITE_PREV")) and (not inplace_r)
    if bug_mode == "DOUBLE_UPDATE_R":
        do_up_update = True
    elif bug_mode == "ZERO_UPDATE_R":
        do_up_update = False

    if do_up_update:
        upd_ao = comb_buf if mode == "DO_MOE" else block_out
        for r in range(rows):
            for ks in range(4):
                gw = f32(2.0 * sigmoid_f32(f32(prev_inj[r][ks] * 0.25)))
                for j in range(d_seg):
                    r_io[r][ks][j] = fma_f32(upd_ao[r][j], gw, r_io[r][ks][j])

    out_mixed = [[0.0] * d_seg for _ in range(rows)]
    for r in range(rows):
        for j in range(d_seg):
            acc = 0.0
            for ks in range(4):
                acc = fma_f32(gr_xn[r][ks][j], up_gate[r][ks][j], acc)
            out_mixed[r][j] = f32(acc * 0.25)

    return r_io, gr_xn, out_mixed


# ---------------------------------------------------------------------------
# Canonical Golden Fixtures (for 0-FP verification + 24-Mutant Kill Matrix)
# ---------------------------------------------------------------------------
GOLDEN_U4_SRC = r"""
#if defined(__HIP_DEVICE_COMPILE__)
#define HERD_MOE_R16_SEL_REF(s) const auto& sel = (s)
#else
#define HERD_MOE_R16_SEL_REF(s) const volatile auto& sel = (s)
#endif

template <bool HAS_SHARED, bool SPLIT_PROJ = true>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel(const void* const* d_slots_layer, int n) {
    const int tid = int(threadIdx.x);
    __shared__ struct {
        const float* wg_sc; const uint32_t* wg_sum; const float* wu_sc; const uint32_t* wu_sum;
        float* out_base; const uint32_t* x_u32; const float* x_scales; const uint32_t* x_sums;
        const uint8_t* g_ptr0; const uint8_t* u_ptr0;
        uint64_t dst_lo; uint64_t dst_hi; uint64_t tok_lo; uint64_t tok_hi;
        float g_oscale; float u_oscale; float cl; int cnt;
    } s_sel;
    __syncthreads();
    if (tid == 0) {
        s_sel.wg_sc = nullptr; s_sel.out_base = nullptr; s_sel.x_u32 = nullptr;
        s_sel.dst_lo = 0; s_sel.tok_lo = 0; s_sel.cnt = n;
    }
    __syncthreads();
    int cnt = n;
    { HERD_MOE_R16_SEL_REF(s_sel); cnt = sel.cnt; }
    { HERD_MOE_R16_SEL_REF(s_sel); (void)sel.tok_lo; }
    { HERD_MOE_R16_SEL_REF(s_sel); (void)sel.x_u32; }
    { HERD_MOE_R16_SEL_REF(s_sel); (void)sel.g_ptr0; }
    { HERD_MOE_R16_SEL_REF(s_sel); (void)sel.x_u32; }
    { HERD_MOE_R16_SEL_REF(s_sel); (void)sel.wg_sc; (void)sel.dst_lo; (void)sel.out_base; }
    { HERD_MOE_R16_SEL_REF(s_sel); cnt = sel.cnt; }
}

template <bool HAS_SHARED, bool SERIAL_TILE = true, bool PREQUANT_H = true>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel(const void* const* d_slots_layer, int n) {
    const int tid = int(threadIdx.x);
    __shared__ struct {
        const float* h_base; const float* wd_sc; const uint32_t* wd_sum; float* out_base;
        const uint8_t* d_ptr0; const uint32_t* h_u32_preq; const float* h_sc_preq; const uint32_t* h_su_preq;
        uint64_t dst_lo; uint64_t dst_hi; float d_oscale; int cnt; int n_embd; int base_off;
    } s_sel;
    __syncthreads();
    if (tid == 0) {
        s_sel.h_base = nullptr; s_sel.wd_sc = nullptr; s_sel.out_base = nullptr;
        s_sel.d_ptr0 = nullptr; s_sel.h_u32_preq = nullptr; s_sel.dst_lo = 0; s_sel.cnt = n;
    }
    __syncthreads();
    int cnt = n;
    { HERD_MOE_R16_SEL_REF(s_sel); cnt = sel.cnt; }
    { HERD_MOE_R16_SEL_REF(s_sel); (void)sel.dst_lo; }
    { HERD_MOE_R16_SEL_REF(s_sel); (void)sel.h_u32_preq; }
    { HERD_MOE_R16_SEL_REF(s_sel); (void)sel.h_base; }
    { HERD_MOE_R16_SEL_REF(s_sel); (void)sel.d_ptr0; }
    { HERD_MOE_R16_SEL_REF(s_sel); (void)sel.wd_sc; (void)sel.out_base; }
    { HERD_MOE_R16_SEL_REF(s_sel); cnt = sel.cnt; }
}
"""

GOLDEN_GR_SRC = r"""
template <int G, bool DO_MOE, bool WRITE_PREV, bool INPLACE_R = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_prep_norm_quant_s8_kernel(float* __restrict__ r_io,
                                  const float* __restrict__ block_out,
                                  const float* __restrict__ fo,
                                  const float* __restrict__ sg,
                                  const float* __restrict__ d_exp,
                                  const float* __restrict__ w_moe,
                                  const float* __restrict__ prev_inj,
                                  const float* __restrict__ w_norm,
                                  float* __restrict__ gr_xn,
                                  float* __restrict__ comb_out,
                                  uint32_t* __restrict__ seg_u32,
                                  float* __restrict__ seg_sc,
                                  float* __restrict__ seg_gsum,
                                  int32_t* __restrict__ seg_xsum,
                                  int n_used, int rows, float eps) {
    const int ks = int(blockIdx.x), r_idx = int(blockIdx.y), tid = int(threadIdx.x);
    const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
    float4 f0, f1;
    if constexpr (DO_MOE) {
        if constexpr (!INPLACE_R) {
            if (ks == 0 && comb_out) {
                float4* co4 = reinterpret_cast<float4*>(comb_out + size_t(r_idx) * 2048u);
                co4[tid] = f0;
                co4[256 + tid] = f1;
            }
        }
        const float gw = 2.0f * gr_asym_sigmoidf(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        const float4 r0 = r4[tid];
        const float4 r1 = r4[256 + tid];
        f0 = {fmaf(f0.x, gw, r0.x), fmaf(f0.y, gw, r0.y), fmaf(f0.z, gw, r0.z), fmaf(f0.w, gw, r0.w)};
        f1 = {fmaf(f1.x, gw, r1.x), fmaf(f1.y, gw, r1.y), fmaf(f1.z, gw, r1.z), fmaf(f1.w, gw, r1.w)};
        if constexpr (INPLACE_R) {
            float4* r4_w = reinterpret_cast<float4*>(r_io + stream_off);
            r4_w[tid] = f0;
            r4_w[256 + tid] = f1;
        }
    } else if constexpr (WRITE_PREV) {
        const float gw = 2.0f * gr_asym_sigmoidf(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        const float4* b4 = reinterpret_cast<const float4*>(block_out + size_t(r_idx) * 2048u);
        const float4 r0 = r4[tid]; const float4 b0 = b4[tid];
        const float4 r1 = r4[256 + tid]; const float4 b1 = b4[256 + tid];
        f0 = {fmaf(b0.x, gw, r0.x), fmaf(b0.y, gw, r0.y), fmaf(b0.z, gw, r0.z), fmaf(b0.w, gw, r0.w)};
        f1 = {fmaf(b1.x, gw, r1.x), fmaf(b1.y, gw, r1.y), fmaf(b1.z, gw, r1.z), fmaf(b1.w, gw, r1.w)};
        if constexpr (INPLACE_R) {
            float4* r4_w = reinterpret_cast<float4*>(r_io + stream_off);
            r4_w[tid] = f0;
            r4_w[256 + tid] = f1;
        }
    } else {
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        f0 = r4[tid];
        f1 = r4[256 + tid];
    }
    const float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
    const float inv = gr_asym_rsqrtf(ss0 * (1.0f / 2048.0f) + eps);
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm + size_t(ks) * 2048u);
    (void)inv; (void)wn4;
}

inline bool imma_gr_u4_asym_inplace_r_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_U4_ASYM_INPLACE_R");
        if (!v || !*v) return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_U4_ASYM_INPLACE_R='%s'\n", v);
        std::abort();
    }();
    return enabled;
}

template <int G>
bool dispatch_gr_fused_g(int rows, size_t work_bytes, bool do_moe, bool write_prev) noexcept {
    const bool fused2_on = true;
    const bool inplace_r = imma_gr_u4_asym_inplace_r_enabled();
    const size_t part_b = 4096u, comb_b = do_moe ? 131072u : 0u;
    const size_t stage1_b = 1024u, stage2_b = 512u;
    const bool use_inplace_r = inplace_r && (do_moe || write_prev);
    const size_t comb_b_stage = use_inplace_r ? 0u : comb_b;
    const bool use_fused_up_r4 = fused2_on && (rows == 3 || rows == 4);
    const size_t need_b = part_b + comb_b_stage + (use_fused_up_r4 ? stage1_b : std::max(stage1_b, stage2_b));
    if (need_b > work_bytes) return false;
    auto* comb_buf = (do_moe && !use_inplace_r) ? reinterpret_cast<float*>(sb + part_b) : nullptr;
    uint8_t* stage_ptr = sb + part_b + comb_b_stage;
    bool update_r = false;
    if (do_moe) {
        if (use_inplace_r) {
            imma_gr_prep_norm_quant_s8_kernel<G, true, false, true><<<prep_grid, 256, 0, s>>>(r_io, nullptr);
        } else {
            imma_gr_prep_norm_quant_s8_kernel<G, true, false, false><<<prep_grid, 256, 0, s>>>(r_io, comb_buf);
            update_r = true;
        }
    } else if (write_prev) {
        if (use_inplace_r) {
            imma_gr_prep_norm_quant_s8_kernel<G, false, true, true><<<prep_grid, 256, 0, s>>>(r_io, nullptr);
        } else {
            imma_gr_prep_norm_quant_s8_kernel<G, false, true, false><<<prep_grid, 256, 0, s>>>(r_io, nullptr);
            update_r = true;
        }
    } else {
        imma_gr_prep_norm_quant_s8_kernel<G, false, false, false><<<prep_grid, 256, 0, s>>>(r_io, nullptr);
    }
    imma_gr_down_u4_asym_rN_kernel<G, 16><<<down_grid, 256, 0, s>>>();
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (rows >= 9) {
        launch_gr_up_kernel<G, 16>(lo_u32, r_io, upd_ao, upd_inj, hc_lr, rows, update_r, s);
    }
#endif
    return true;
}
"""


def _sub_once(pattern: str, repl: str, flags: int = 0) -> Callable[[str], str]:
    rx = re.compile(pattern, flags)

    def _fn(src: str) -> str:
        out, n = rx.subn(repl, src, count=1)
        if n != 1:
            raise AssertionError(f"Mutant regex failed to match (count={n}): {pattern}")
        return out

    return _fn


# ---------------------------------------------------------------------------
# Test Suite (Table-Driven CCT over 2^N Requirement Subsets)
# ---------------------------------------------------------------------------
class RocmWaveR8BMoeVgprAndGrInplaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.u4_src = SRC_U4_EXP.read_text(encoding="utf-8")
        cls.gr_src = SRC_GR_ASYM.read_text(encoding="utf-8")

    # Subset {R1}: MoE R16 4-mode preprocessor, non-volatile HIP, barrier redline, MUSA 14/14 parity
    def test_subset_r1_moe_r16_nonvolatile_ssel_and_barrier_contract(self) -> None:
        findings = audit_r1_moe_r16_ssel(self.u4_src)
        self.assertEqual(
            findings,
            [],
            "R1 MoE R16 s_sel contract violations:\n" + "\n".join(f"  {f.rule}: {f.detail}" for f in findings),
        )

    # Subset {R1, R2}: Live gfx1030 hipcc ISA & .amdgpu_metadata audit for MoE R16 GU & Down
    def test_subset_r1_r2_moe_r16_live_gfx1030_vgpr_and_flat_load_audit(self) -> None:
        stats, err = compile_gfx1030_isa(
            SRC_U4_EXP,
            [
                r"imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel",
                r"imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel",
            ],
        )
        self.assertIsNone(err, f"Live hipcc compile failed for imma_u4_experts.hip:\n{err}")

        gu_split = [
            st for nm, st in stats.items()
            if re.search(r"gu_sk2_dedup_subr2_r16_256_kernelILb[01]ELb1E(?:Li\d+E)?(?:Lb[01]E)?E", nm)
        ]
        gu_all = [st for nm, st in stats.items() if "gu_sk2_dedup_subr2_r16_256_kernel" in nm]
        dn_serial = [
            st
            for nm, st in stats.items()
            if re.search(r"down_fw256_dedup_subr2_r16_inline_q512_kernelILb[01]ELb1ELb[01]E(?:Li\d+E)?E", nm)
        ]
        dn_all = [st for nm, st in stats.items() if "down_fw256_dedup_subr2_r16_inline_q512_kernel" in nm]

        self.assertGreaterEqual(len(gu_split), 1, "Missing live gfx1030 MoE_GU_r16 SPLIT_PROJ=true instance")
        self.assertGreaterEqual(len(dn_serial), 1, "Missing live gfx1030 MoE_Down_r16 SERIAL_TILE=true instance")

        failures: List[str] = []
        for st in gu_all + dn_all:
            if st.spill != 0:
                failures.append(f"{st.name}: VGPR spill detected! private_segment_fixed_size={st.spill}")
            if st.flat_load_x4 != 0:
                failures.append(f"{st.name}: flat_load_dwordx4={st.flat_load_x4} (expected 0)")
            if st.flat_load_glc_dlc != 0:
                failures.append(
                    f"{st.name}: flat_load glc/dlc={st.flat_load_glc_dlc} (expected 0 after removing s_sel volatile)"
                )
            if st.global_load_x4 <= 0:
                failures.append(f"{st.name}: global_load_dwordx4={st.global_load_x4} (expected > 0)")
            if st.dot4 <= 0:
                failures.append(f"{st.name}: v_dot4_u32_u8={st.dot4} (expected > 0)")

        # RDNA2 64-VGPR occupancy cliff (3 WG/CU -> 4 WG/CU)
        for st in gu_split:
            if st.vgpr > 64:
                failures.append(
                    f"MoE_GU_r16 SPLIT_PROJ=true ({st.name}): vgpr_count={st.vgpr} > 64 (missed 4 WG/CU occupancy cliff!)"
                )
        for st in dn_serial:
            if st.vgpr > 64:
                failures.append(
                    f"MoE_Down_r16 SERIAL_TILE=true ({st.name}): vgpr_count={st.vgpr} > 64 (missed 64-VGPR budget!)"
                )

        summary = "\n".join(
            f"  {st.name[-72:]:72s} vgpr={st.vgpr:3d} sgpr={st.sgpr:3d} lds={st.lds:4d} "
            f"spill={st.spill} flat_glc={st.flat_load_glc_dlc} flat_x4={st.flat_load_x4} "
            f"glob_x4={st.global_load_x4} dot4={st.dot4}"
            for st in sorted(gu_all + dn_all, key=lambda x: x.name)
        )
        self.assertEqual(failures, [], "R2 MoE R16 live gfx1030 ISA violations:\n" + "\n".join(failures) + "\nObserved:\n" + summary)

    # Subset {R3}: GR INPLACE_R static 4-mode contract + live g++ 17-row fail-closed env CCT
    def test_subset_r3_gr_inplace_r_contract_and_live_gxx_env_cct(self) -> None:
        findings = audit_r3_gr_inplace_r(self.gr_src)
        self.assertEqual(
            findings,
            [],
            "R3 GR INPLACE_R contract violations:\n" + "\n".join(f"  {f.rule}: {f.detail}" for f in findings),
        )

        # Extract live `imma_gr_u4_asym_inplace_r_enabled()` from source and compile with g++ -Wall -Wextra -Werror
        hip_host, pp_errs = preprocess_mode(self.gr_src, MODES["HIP_CXX_HOST"], expand_macros=False)
        self.assertEqual(pp_errs, [])
        env_blk = extract_function_block(hip_host, GR_ENV_FN_NAME)
        self.assertIsNotNone(env_blk, f"{GR_ENV_FN_NAME} missing in HIP_CXX_HOST")
        ehdr, ebody = env_blk  # type: ignore[misc]
        fn_src = f"{ehdr}{{\n{ebody}\n}}"

        driver = f"""
#include <cstdio>
#include <cstdlib>
{fn_src}
int main() {{
    const bool v = {GR_ENV_FN_NAME}();
    std::printf("%d\\n", v ? 1 : 0);
    return 0;
}}
"""
        gxx = shutil.which("g++") or "/usr/bin/g++"
        with tempfile.TemporaryDirectory(prefix="wave_r8b_env_") as td:
            cpp_p = Path(td) / "env_driver.cpp"
            bin_p = Path(td) / "env_driver"
            cpp_p.write_text(driver, encoding="utf-8")
            c_res = subprocess.run(
                [gxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(cpp_p), "-o", str(bin_p)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(
                c_res.returncode,
                0,
                f"g++ -Wall -Wextra -Werror failed compiling live {GR_ENV_FN_NAME}:\n{c_res.stderr}",
            )

            # 17-row Constrained Combinatorial single-variable CCT table
            # (env_val, expect_abort, expect_stdout)
            env_cct: Sequence[Tuple[Optional[str], bool, str]] = [
                (None, False, "1"),
                ("", False, "1"),
                ("1", False, "1"),
                ("0", False, "0"),
                ("true", True, ""),
                ("false", True, ""),
                ("2", True, ""),
                ("-1", True, ""),
                ("1 ", True, ""),
                (" 1", True, ""),
                (" 0", True, ""),
                ("0 ", True, ""),
                ("00", True, ""),
                ("01", True, ""),
                ("yes", True, ""),
                ("on", True, ""),
                ("inplace", True, ""),
            ]
            for val, exp_abort, exp_out in env_cct:
                env = os.environ.copy()
                env.pop("HERD_MUSA_GR_U4_ASYM_INPLACE_R", None)
                if val is not None:
                    env["HERD_MUSA_GR_U4_ASYM_INPLACE_R"] = val
                r = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True, timeout=15)
                if exp_abort:
                    is_sigabrt = (r.returncode == -signal.SIGABRT) or (r.returncode == 128 + signal.SIGABRT)
                    self.assertTrue(
                        is_sigabrt,
                        f"env={val!r}: expected SIGABRT, got rc={r.returncode} stdout={r.stdout!r} stderr={r.stderr!r}",
                    )
                    self.assertIn("FATAL", r.stderr, f"env={val!r}: stderr missing FATAL: {r.stderr!r}")
                    self.assertIn(
                        "HERD_MUSA_GR_U4_ASYM_INPLACE_R",
                        r.stderr,
                        f"env={val!r}: stderr missing env var name: {r.stderr!r}",
                    )
                else:
                    self.assertEqual(r.returncode, 0, f"env={val!r}: unexpected rc={r.returncode} stderr={r.stderr!r}")
                    self.assertEqual(r.stdout.strip(), exp_out, f"env={val!r}: unexpected stdout={r.stdout!r}")

    # Subset {R3, R4}: Live gfx1030 ISA + Algorithm G CCT + 0-ULP Oracle + 3 Falsifying Counterexamples
    def test_subset_r3_r4_gr_inplace_live_isa_cct_and_numeric_oracle(self) -> None:
        # 1. Live hipcc gfx1030 ISA audit on imma_gr_u4_asym.hip
        stats, err = compile_gfx1030_isa(
            SRC_GR_ASYM,
            [
                r"imma_gr_prep_norm_quant_s8_kernel",
                r"imma_gr_up_gate_mean_u4_asym_128cta_rN_kernelILi(?:64|128)ELi16E",
            ],
        )
        self.assertIsNone(err, f"Live hipcc compile failed for imma_gr_u4_asym.hip:\n{err}")

        required_inplace_prep = [
            ("prep<64, DO_MOE, INPLACE_R=true>", r"imma_gr_prep_norm_quant_s8_kernelILi64ELb1ELb0ELb1EE"),
            ("prep<64, WRITE_PREV, INPLACE_R=true>", r"imma_gr_prep_norm_quant_s8_kernelILi64ELb0ELb1ELb1EE"),
            ("prep<128, DO_MOE, INPLACE_R=true>", r"imma_gr_prep_norm_quant_s8_kernelILi128ELb1ELb0ELb1EE"),
            ("prep<128, WRITE_PREV, INPLACE_R=true>", r"imma_gr_prep_norm_quant_s8_kernelILi128ELb0ELb1ELb1EE"),
        ]
        required_compat = [
            ("prep<128, DO_MOE, INPLACE_R=false>", r"imma_gr_prep_norm_quant_s8_kernelILi128ELb1ELb0ELb0EE"),
            ("prep<128, WRITE_PREV, INPLACE_R=false>", r"imma_gr_prep_norm_quant_s8_kernelILi128ELb0ELb1ELb0EE"),
            ("up<128, 16, UPDATE_R=false>", r"imma_gr_up_gate_mean_u4_asym_128cta_rN_kernelILi128ELi16ELb0EE"),
            ("up<128, 16, UPDATE_R=true>", r"imma_gr_up_gate_mean_u4_asym_128cta_rN_kernelILi128ELi16ELb1EE"),
        ]

        isa_failures: List[str] = []
        for label, rx in required_inplace_prep:
            matches = [st for nm, st in stats.items() if re.search(rx, nm)]
            if not matches:
                isa_failures.append(f"Missing live gfx1030 symbol for {label} (/{rx}/)")
                continue
            for st in matches:
                if st.spill != 0:
                    isa_failures.append(f"{label}: VGPR spill detected (private_segment_fixed_size={st.spill})")
                if st.lds > 2500:
                    isa_failures.append(f"{label}: LDS={st.lds} > 2500 B budget")
                if st.flat_load_x4 != 0:
                    isa_failures.append(f"{label}: flat_load_dwordx4={st.flat_load_x4} (expected 0)")
                if st.store_x4 < 4:
                    isa_failures.append(f"{label}: expected >=4 vector store_dwordx4 (2 gr_xn + 2 in-place r_io), got {st.store_x4}")

        for label, rx in required_compat:
            matches = [st for nm, st in stats.items() if re.search(rx, nm)]
            if not matches:
                isa_failures.append(f"Missing R6/fallback compatibility symbol for {label} (/{rx}/)")
            else:
                for st in matches:
                    if st.spill != 0:
                        isa_failures.append(f"{label}: VGPR spill={st.spill}")
                    if st.flat_load_x4 != 0:
                        isa_failures.append(f"{label}: flat_load_dwordx4={st.flat_load_x4}")

        self.assertEqual(isa_failures, [], "R4 GR INPLACE_R live gfx1030 ISA violations:\n" + "\n".join(isa_failures))

        # 2. Algorithm G Cross-Axis CCT (exact scratch boundary witnesses at rows=16 comb_b=131072 B)
        # Compute exact need_b at rows=16, g=128, do_moe=True
        _, _, _, need_r16_inp = gr_inplace_dispatch_oracle(
            inplace_r_env=True, do_moe=True, write_prev=False, rows=16, fused2_on=True, work_bytes=10**9
        )
        _, _, _, need_r16_def = gr_inplace_dispatch_oracle(
            inplace_r_env=False, do_moe=True, write_prev=False, rows=16, fused2_on=True, work_bytes=10**9
        )
        self.assertEqual(need_r16_def - need_r16_inp, 16 * 2048 * 4, "INPLACE_R must save exactly 128 KiB comb_b at rows=16")

        # (inplace_r_env, do_moe, write_prev, rows, fused2_on, work_bytes, expected_sig)
        cct_table: Sequence[Tuple[bool, bool, bool, int, bool, int, Tuple[str, bool, bool]]] = [
            # Exact comb_b savings boundary witness: work_bytes fits INPLACE_R but OOMs deferred!
            (True,  True,  False, 16, True,  need_r16_inp,      ("MAIN_4LAUNCH",        True,  False)),
            (False, True,  False, 16, True,  need_r16_inp,      ("REJECT_OOM",          False, False)),
            (True,  True,  False, 16, True,  need_r16_inp - 16, ("REJECT_OOM",          False, False)),
            (False, True,  False, 16, True,  need_r16_def,      ("MAIN_4LAUNCH",        False, True)),
            # WRITE_PREV rows=16 & rows=8
            (True,  False, True,  16, True,  need_r16_inp,      ("MAIN_4LAUNCH",        True,  False)),
            (False, False, True,  16, True,  need_r16_inp,      ("MAIN_4LAUNCH",        False, True)),
            (True,  False, True,  8,  True,  need_r16_inp,      ("MAIN_4LAUNCH",        True,  False)),
            # PLAIN (!do_moe && !write_prev): use_inplace_r MUST be False regardless of env
            (True,  False, False, 16, True,  need_r16_inp,      ("MAIN_4LAUNCH",        False, False)),
            (False, False, False, 16, True,  need_r16_inp,      ("MAIN_4LAUNCH",        False, False)),
            # rows=4 fused2_on=True (3-launch) vs fused2_on=False (4-launch)
            (True,  True,  False, 4,  True,  need_r16_def,      ("FUSED_UP_R4_3LAUNCH", True,  False)),
            (False, True,  False, 4,  True,  need_r16_def,      ("FUSED_UP_R4_3LAUNCH", False, True)),
            (True,  False, True,  4,  False, need_r16_def,      ("MAIN_4LAUNCH",        True,  False)),
            # rows in {1, 2} with fused2_on=True MUST preserve untouched 2-launch path
            (True,  True,  False, 2,  True,  need_r16_def,      ("FUSED2_2LAUNCH",      False, True)),
            (True,  False, True,  1,  True,  need_r16_def,      ("FUSED2_2LAUNCH",      False, True)),
            (True,  True,  False, 2,  False, need_r16_def,      ("MAIN_4LAUNCH",        True,  False)),
        ]
        for env_on, do_moe, wprev, rows, f2, wb, exp in cct_table:
            got = gr_inplace_dispatch_oracle(
                inplace_r_env=env_on, do_moe=do_moe, write_prev=wprev, rows=rows, fused2_on=f2, work_bytes=wb
            )[:3]
            self.assertEqual(
                got,
                exp,
                f"CCT mismatch at (env={env_on}, moe={do_moe}, wprev={wprev}, rows={rows}, f2={f2}, wb={wb})",
            )

        # 3. 0-ULP Bit-Exact Numerical Equivalence Oracle + 3 Falsifying Counterexamples
        rng = random.Random(20261215)
        d_seg = 16
        n_used = 4
        for rows in (1, 4, 8, 16):
            r_io_init = [[[rng.uniform(-2.5, 2.5) for _ in range(d_seg)] for _ in range(4)] for _ in range(rows)]
            w_norm = [[rng.uniform(0.5, 1.8) for _ in range(d_seg)] for _ in range(4)]
            prev_inj = [[rng.uniform(-3.0, 3.0) for _ in range(4)] for _ in range(rows)]
            block_out = [[rng.uniform(-2.0, 2.0) for _ in range(d_seg)] for _ in range(rows)]
            fo = [[rng.uniform(-1.5, 1.5) for _ in range(d_seg)] for _ in range(rows)]
            sg = [rng.uniform(-2.0, 2.0) for _ in range(rows)]
            d_exp = [[[rng.uniform(-1.5, 1.5) for _ in range(d_seg)] for _ in range(n_used)] for _ in range(rows)]
            w_moe = [[rng.uniform(0.05, 0.35) for _ in range(n_used)] for _ in range(rows)]
            up_gate = [[[rng.uniform(0.1, 0.9) for _ in range(d_seg)] for _ in range(4)] for _ in range(rows)]

            for mode in ("DO_MOE", "WRITE_PREV", "PLAIN"):
                r_def, xn_def, mix_def = simulate_gr_prep_and_up(
                    mode=mode, rows=rows, d_seg=d_seg, inplace_r=False,
                    r_io_init=r_io_init, w_norm=w_norm, prev_inj=prev_inj,
                    block_out=block_out, fo=fo, sg=sg, d_exp=d_exp, w_moe=w_moe, up_gate=up_gate,
                )
                r_inp, xn_inp, mix_inp = simulate_gr_prep_and_up(
                    mode=mode, rows=rows, d_seg=d_seg, inplace_r=True,
                    r_io_init=r_io_init, w_norm=w_norm, prev_inj=prev_inj,
                    block_out=block_out, fo=fo, sg=sg, d_exp=d_exp, w_moe=w_moe, up_gate=up_gate,
                )
                # Strict 0-ULP bit equality across all 3 tensors!
                self.assertEqual(r_inp, r_def, f"r_io 0-ULP mismatch for mode={mode}, rows={rows}")
                self.assertEqual(xn_inp, xn_def, f"gr_xn 0-ULP mismatch for mode={mode}, rows={rows}")
                self.assertEqual(mix_inp, mix_def, f"out_mixed 0-ULP mismatch for mode={mode}, rows={rows}")

                # Falsifying counterexamples on active residual modes
                if mode in ("DO_MOE", "WRITE_PREV") and rows == 16:
                    for bug_mode, expect_min_err in (
                        ("WRITE_AFTER_RMSNORM", 0.5),
                        ("DOUBLE_UPDATE_R", 0.5),
                        ("ZERO_UPDATE_R", 0.5),
                    ):
                        r_bug, _, _ = simulate_gr_prep_and_up(
                            mode=mode, rows=rows, d_seg=d_seg, inplace_r=(bug_mode != "ZERO_UPDATE_R"),
                            r_io_init=r_io_init, w_norm=w_norm, prev_inj=prev_inj,
                            block_out=block_out, fo=fo, sg=sg, d_exp=d_exp, w_moe=w_moe, up_gate=up_gate,
                            bug_mode=bug_mode,
                        )
                        max_err = max(
                            abs(r_bug[r][ks][j] - r_def[r][ks][j])
                            for r in range(rows) for ks in range(4) for j in range(d_seg)
                        )
                        self.assertGreater(
                            max_err,
                            expect_min_err,
                            f"Counterexample {bug_mode} on {mode} failed to diverge (max_err={max_err})",
                        )

    # Subset {R1, R3, R5}: 24-Mutant Adversarial Kill Matrix (golden fixtures + live sources if green)
    def test_subset_r5_adversarial_24_mutant_kill_matrix(self) -> None:
        # 1. Zero false positives on canonical golden fixtures
        self.assertEqual(audit_r1_moe_r16_ssel(GOLDEN_U4_SRC), [], "False positive on GOLDEN_U4_SRC")
        self.assertEqual(audit_r3_gr_inplace_r(GOLDEN_GR_SRC), [], "False positive on GOLDEN_GR_SRC")

        u4_mutants: Sequence[Tuple[str, Callable[[str], str], str]] = [
            (
                "M01_HIP_RESIDUAL_VOLATILE_IN_GU",
                _sub_once(
                    r"(imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel[\s\S]*?)HERD_MOE_R16_SEL_REF\s*\(\s*s_sel\s*\)\s*;",
                    r"\1const volatile auto& sel = s_sel;",
                ),
                "R1_HIP_SSEL_STILL_VOLATILE",
            ),
            (
                "M02_HIP_RESIDUAL_VOLATILE_IN_DOWN",
                _sub_once(
                    r"(imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel[\s\S]*?)HERD_MOE_R16_SEL_REF\s*\(\s*s_sel\s*\)\s*;",
                    r"\1const volatile auto& sel = s_sel;",
                ),
                "R1_HIP_SSEL_STILL_VOLATILE",
            ),
            (
                "M03_HIP_MACRO_KEEPS_VOLATILE",
                _sub_once(
                    r"(#define\s+HERD_MOE_R16_SEL_REF\s*\(\s*s\s*\)\s+)const\s+auto\s*&\s*sel\s*=\s*\(\s*s\s*\)",
                    r"\1const volatile auto& sel = (s)",
                ),
                "R1_HIP_SSEL_STILL_VOLATILE",
            ),
            (
                "M04_MUSA_LOSES_VOLATILE_IN_MACRO",
                _sub_once(
                    r"(#define\s+HERD_MOE_R16_SEL_REF\s*\(\s*s\s*\)\s+)const\s+volatile\s+auto\s*&\s*sel\s*=\s*\(\s*s\s*\)",
                    r"\1const auto& sel = (s)",
                ),
                "R1_MUSA_SSEL_VOLATILE_REGRESSION",
            ),
            (
                "M05_MUSA_LOSES_ONE_VOLATILE_IN_GU",
                _sub_once(
                    r"(imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel[\s\S]*?)HERD_MOE_R16_SEL_REF\s*\(\s*s_sel\s*\)\s*;",
                    r"\1const auto& sel = s_sel;",
                ),
                "R1_MUSA_SSEL_VOLATILE_REGRESSION",
            ),
            (
                "M06_MUSA_LOSES_ONE_VOLATILE_IN_DOWN",
                _sub_once(
                    r"(imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel[\s\S]*?)HERD_MOE_R16_SEL_REF\s*\(\s*s_sel\s*\)\s*;",
                    r"\1const auto& sel = s_sel;",
                ),
                "R1_MUSA_SSEL_VOLATILE_REGRESSION",
            ),
            (
                "M07_DROP_GU_POST_SSEL_BARRIER",
                _sub_once(
                    r"(imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel[\s\S]*?s_sel\.cnt\s*=\s*[^;]+;[\s\S]*?\}\s*)__syncthreads\s*\(\s*\)\s*;",
                    r"\1/* dropped post-write barrier */",
                ),
                "R1_SSEL_POST_WRITE_BARRIER_MISSING",
            ),
            (
                "M08_DROP_DOWN_POST_SSEL_BARRIER",
                _sub_once(
                    r"(imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel[\s\S]*?s_sel\.base_off\s*=\s*[^;]+;[\s\S]*?\}|imma_u4_moe_decode_down_fw256_dedup_subr2_r16_inline_q512_kernel[\s\S]*?s_sel\.cnt\s*=\s*[^;]+;[\s\S]*?\})(\s*)__syncthreads\s*\(\s*\)\s*;",
                    r"\1\2/* dropped post-write barrier */",
                ),
                "R1_SSEL_POST_WRITE_BARRIER_MISSING",
            ),
            (
                "M09_DROP_GU_PRE_SSEL_BARRIER",
                _sub_once(
                    r"(imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel[\s\S]*?)__syncthreads\s*\(\s*\)\s*;(\s*if\s*\(\s*tid\s*==\s*0\s*\)\s*\{\s*s_sel\.)",
                    r"\1/* dropped pre-write barrier */\2",
                ),
                "R1_SSEL_PRE_WRITE_BARRIER_MISSING",
            ),
            (
                "M10_UNBALANCED_PP_IN_U4",
                _sub_once(
                    r"(#define\s+HERD_MOE_R16_SEL_REF[^\n]*\n)#endif",
                    r"\1/* dropped #endif */",
                ),
                "R1_PP_IMBALANCE",
            ),
        ]

        gr_mutants: Sequence[Tuple[str, Callable[[str], str], str]] = [
            (
                "M11_PREP_DROP_INPLACE_DEFAULT_FALSE",
                _sub_once(
                    r"template\s*<\s*int\s+G\s*,\s*bool\s+DO_MOE\s*,\s*bool\s+WRITE_PREV\s*,\s*bool\s+INPLACE_R\s*=\s*false\s*>",
                    "template <int G, bool DO_MOE, bool WRITE_PREV, bool INPLACE_R>",
                ),
                "R3_PREP_TEMPLATE_SIG",
            ),
            (
                "M12_PREP_RIO_STAYS_CONST",
                _sub_once(
                    r"(imma_gr_prep_norm_quant_s8_kernel\s*\(\s*)float\s*\*\s*__restrict__\s*r_io",
                    r"\1const float* __restrict__ r_io",
                ),
                "R3_PREP_RIO_CONST",
            ),
            (
                "M13_PREP_DOMOE_UNPROTECTED_COMBOUT",
                _sub_once(
                    r"if\s+constexpr\s*\(\s*!\s*INPLACE_R\s*\)\s*\{(\s*if\s*\(\s*ks\s*==\s*0\s*&&\s*comb_out\s*\)\s*\{[^}]*\})\s*\}",
                    r"\1",
                ),
                "R3_PREP_DOMOE_COMBOUT_GUARD",
            ),
            (
                "M14_PREP_DOMOE_DROP_INPLACE_WRITE",
                _sub_once(
                    r"(if\s+constexpr\s*\(\s*DO_MOE\s*\)[\s\S]*?)if\s+constexpr\s*\(\s*INPLACE_R\s*\)\s*\{[^}]*\}",
                    r"\1/* dropped DO_MOE inplace write */",
                ),
                "R3_PREP_DOMOE_INPLACE_WRITE",
            ),
            (
                "M15_PREP_WRITEPREV_DROP_INPLACE_WRITE",
                _sub_once(
                    r"(else\s+if\s+constexpr\s*\(\s*WRITE_PREV\s*\)[\s\S]*?)if\s+constexpr\s*\(\s*INPLACE_R\s*\)\s*\{[^}]*\}",
                    r"\1/* dropped WRITE_PREV inplace write */",
                ),
                "R3_PREP_WRITEPREV_INPLACE_WRITE",
            ),
            (
                "M16_PREP_DROP_HI_HALF_WRITE",
                _sub_once(
                    r"(if\s+constexpr\s*\(\s*INPLACE_R\s*\)\s*\{[^}]*?)r4_w\s*\[\s*256\s*\+\s*tid\s*\]\s*=\s*f1\s*;",
                    r"\1/* dropped hi half store */",
                ),
                "R3_PREP_INPLACE_HALF_WRITE",
            ),
            (
                "M17_PREP_MOVE_INPLACE_AFTER_RMSNORM",
                _sub_once(
                    r"(const\s+float\s+ss0\s*=\s*f0\.x\s*\*\s*f0\.x[^\n]*\n)",
                    r"\1    if constexpr (INPLACE_R) { float4* r4_w = reinterpret_cast<float4*>(r_io + stream_off); r4_w[tid] = f0; r4_w[256 + tid] = f1; }\n",
                ),
                "R3_PREP_INPLACE_ORDER",
            ),
            (
                "M18_ENV_DROP_ABORT_ON_INVALID",
                _sub_once(
                    r"(imma_gr_u4_asym_inplace_r_enabled[\s\S]*?)std::abort\s*\(\s*\)\s*;",
                    r"\1return false;",
                ),
                "R3_ENV_FAILCLOSED",
            ),
            (
                "M19_ENV_WRONG_DEFAULT_FALSE",
                _sub_once(
                    r"(imma_gr_u4_asym_inplace_r_enabled[\s\S]*?if\s*\(\s*!\s*v\s*\|\|\s*!\s*\*\s*v\s*\)\s*return\s+)true\s*;",
                    r"\1false;",
                ),
                "R3_ENV_DEFAULT_ON",
            ),
            (
                "M20_DISPATCH_FORGET_CLEAR_UPDATE_R_DOMOE",
                _sub_once(
                    r"(if\s*\(\s*do_moe\s*\)\s*\{\s*if\s*\(\s*use_inplace_r\s*\)\s*\{[^}]*?)(\})",
                    r"\1 update_r = true; \2",
                ),
                "R3_DISPATCH_DOUBLE_UPDATE_R",
            ),
            (
                "M21_DISPATCH_FORGET_CLEAR_UPDATE_R_WRITEPREV",
                _sub_once(
                    r"(else\s+if\s*\(\s*write_prev\s*\)\s*\{\s*if\s*\(\s*use_inplace_r\s*\)\s*\{[^}]*?)(\})",
                    r"\1 update_r = true; \2",
                ),
                "R3_DISPATCH_DOUBLE_UPDATE_R",
            ),
            (
                "M22_DISPATCH_DROP_FALLBACK_UPDATE_R",
                _sub_once(
                    r"(if\s*\(\s*do_moe\s*\)\s*\{\s*if\s*\(\s*use_inplace_r\s*\)\s*\{[^}]*\}\s*else\s*\{[^}]*?)update_r\s*=\s*true\s*;",
                    r"\1/* dropped fallback update_r */",
                ),
                "R3_DISPATCH_FALLBACK_UPDATE_R",
            ),
            (
                "M23_DISPATCH_COMB_B_NOT_ZEROED",
                _sub_once(
                    r"comb_b_stage\s*=\s*use_inplace_r\s*\?\s*0u?\s*:\s*comb_b\s*;",
                    "comb_b_stage = comb_b;",
                ),
                "R3_DISPATCH_COMB_STAGE",
            ),
            (
                "M24_DISPATCH_DROP_NEED_B_GUARD",
                _sub_once(
                    r"(stage2_b[\s\S]*?)if\s*\(\s*need_b\s*>\s*work_bytes\s*\)\s*return\s+false\s*;",
                    r"\1/* dropped scratch guard */",
                ),
                "R3_DISPATCH_SCRATCH_GUARD",
            ),
        ]

        # Run all 24 mutants against canonical golden fixtures first (always verifies auditor integrity)
        for mname, mut_fn, exp_prefix in u4_mutants:
            mutated = mut_fn(GOLDEN_U4_SRC)
            self.assertNotEqual(mutated, GOLDEN_U4_SRC, f"{mname} was a no-op on GOLDEN_U4_SRC")
            fs = audit_r1_moe_r16_ssel(mutated)
            self.assertTrue(
                any(f.rule.startswith(exp_prefix) for f in fs),
                f"{mname} escaped GOLDEN_U4_SRC! expected={exp_prefix}, got={[f.rule for f in fs]}",
            )
        for mname, mut_fn, exp_prefix in gr_mutants:
            mutated = mut_fn(GOLDEN_GR_SRC)
            self.assertNotEqual(mutated, GOLDEN_GR_SRC, f"{mname} was a no-op on GOLDEN_GR_SRC")
            fs = audit_r3_gr_inplace_r(mutated)
            self.assertTrue(
                any(f.rule.startswith(exp_prefix) for f in fs),
                f"{mname} escaped GOLDEN_GR_SRC! expected={exp_prefix}, got={[f.rule for f in fs]}",
            )

        # Whenever live source is already green, ALSO run all mutants directly on live source!
        if audit_r1_moe_r16_ssel(self.u4_src) == []:
            # Only apply macro-specific mutants M01..M06, M10 if source defines HERD_MOE_R16_SEL_REF
            uses_macro = "HERD_MOE_R16_SEL_REF" in self.u4_src
            for mname, mut_fn, exp_prefix in u4_mutants:
                if (not uses_macro) and mname in (
                    "M01_HIP_RESIDUAL_VOLATILE_IN_GU",
                    "M02_HIP_RESIDUAL_VOLATILE_IN_DOWN",
                    "M03_HIP_MACRO_KEEPS_VOLATILE",
                    "M04_MUSA_LOSES_VOLATILE_IN_MACRO",
                    "M05_MUSA_LOSES_ONE_VOLATILE_IN_GU",
                    "M06_MUSA_LOSES_ONE_VOLATILE_IN_DOWN",
                    "M10_UNBALANCED_PP_IN_U4",
                ):
                    continue
                mutated = mut_fn(self.u4_src)
                self.assertNotEqual(mutated, self.u4_src, f"{mname} was a no-op on live imma_u4_experts.hip")
                fs = audit_r1_moe_r16_ssel(mutated)
                self.assertTrue(
                    any(f.rule.startswith(exp_prefix) for f in fs),
                    f"{mname} escaped LIVE imma_u4_experts.hip! expected={exp_prefix}, got={[f.rule for f in fs]}",
                )

        if audit_r3_gr_inplace_r(self.gr_src) == []:
            for mname, mut_fn, exp_prefix in gr_mutants:
                mutated = mut_fn(self.gr_src)
                self.assertNotEqual(mutated, self.gr_src, f"{mname} was a no-op on live imma_gr_u4_asym.hip")
                fs = audit_r3_gr_inplace_r(mutated)
                self.assertTrue(
                    any(f.rule.startswith(exp_prefix) for f in fs),
                    f"{mname} escaped LIVE imma_gr_u4_asym.hip! expected={exp_prefix}, got={[f.rule for f in fs]}",
                )


if __name__ == "__main__":
    unittest.main()
