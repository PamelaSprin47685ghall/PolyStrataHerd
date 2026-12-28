#!/usr/bin/env python3
"""
Wave R14-A Adversarial Acceptance & Regression Suite
====================================================
Targets:
  - features/grouped-moe/src/musa_sym_tp2.hpp
  - features/grouped-moe/src/musa_sym_tp2.hip
  - features/grouped-moe/src/seams.cpp

Ordered Requirements (N = 6, precedence preserved):
  R1_API_DESCRIPTOR_AND_ENV_FAILCLOSED:
    - HIP-only 8-slot fixed-length batched copy descriptor (`SymTp2CopyPtrs8` or
      unified batch struct) & host entry `sym_tp2_batched_copy_f32_ptrs(...)` in
      `musa_sym_tp2.hpp`; strict MUSA isolation (zero leak into MUSA_CXX_HOST / MUSA_DEVICE).
    - Fail-closed env toggle `HERD_ROCM_MTP_BATCH_COPY` in `seams.cpp`, verified via
      live `g++ -std=c++20` subprocess probe across 10 coordinates:
      `unset / "" / "1" -> 1`, `"0" -> 0`, `"2" / "-1" / "abc" / "01" / "1 " / "true" -> SIGABRT + stderr`.
  R2_BATCHED_COPY_KERNEL_ALIGN_TAIL_GRID_AND_ISOLATION:
    - HIP-only `sym_tp2_batched_copy_f32_ptrs_kernel` in `musa_sym_tp2.hip` (4-mode preprocess clean).
    - 128-bit `float4` fast path when BOTH `dst` and `src` are 16B-aligned, exact scalar tail
      for `n_floats & 3`, and safe scalar fallback when either pointer is not 16B-aligned.
    - Host entry guards: `count < 1 || count > 8 || !stream -> false`; `n_floats == 0 -> true` (0 launches);
      any `k < count` null `dst[k]`/`src[k]` -> `false` (0 launches); `k >= count` nulls allowed.
    - Adaptive 2D grid `(ctas_per_op, count)` scaling up (`>= 8` CTAs/op) for multi-MiB `state_` copies.
  R3_SEAMS_PHASE_B_BATCH_WIRING_AND_RUN_ROWS_PINNED_H2D:
    - `sym_tp2_bgen_step_pair` Phase B: when `eng_batch_blk40` and `HERD_ROCM_MTP_BATCH_COPY` enabled,
      batches all `hn_` D2D copies (both `kept_arr[i] == 1` row `2*i` and `kept_arr[i] == 2` row `2*i+1`)
      into 1 `sym_tp2_batched_copy_f32_ptrs` call and all miss `state_` rollbacks into 0/1 call;
      preserves full per-slot `cudaMemcpyAsync` fallback (when env=0 or batch call returns false) and
      `!eng_batch_blk40` `draft_rows` fallback.
    - `sym_tp2_run_rows_pair`: under HIP, eliminates pageable `std::vector` H2D for `n <= 16` (`b8_mtp`)
      using per-rank pinned host staging guarded by paired `cudaEventSynchronize` (before CPU write) and
      `cudaEventRecord` (after async H2D), with capacity check + safe fallback on overflow/alloc failure.
  R4_LIVE_CPP20_256T_EXEC_AND_CCT_MATRIX:
    - Extracts real descriptor, kernel, and host dispatcher from `musa_sym_tp2.{hpp,hip}`, compiles with
      `g++ -std=c++20 -O2 -pthread -fsanitize=address,undefined`, and runs a 16-case Algorithm G CCT
      matrix covering `count x n_floats x alignment x IEEE-754 bit patterns (-0.0, qNaN, sNaN, Inf,
      subnormals) x 64B canaries x negative fail-closed checks x adaptive grid assertions`.
  R5_LIVE_GFX1030_ISA_GATES:
    - Real `/opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1030 -S --cuda-device-only` on
      `musa_sym_tp2.hip`: `sym_tp2_batched_copy_f32_ptrs_kernel` MUST satisfy
      `vgpr <= 24, spill == 0, priv == 0, lds == 0, flat == 0, global_load_dwordx4 >= 1, global_store_dwordx4 >= 1`.
  R6_ADVERSARIAL_MUTANT_KILL_MATRIX:
    - 0 false positives on clean fixture (static + live env + live 256T CCT), and 14/14 single-fault
      mutants killed (10 static/env + 4 compiling live 256T ASan+UBSan runtime mutants).

Algorithm G Coordinates:
  build_mode(4) x count(7) x n_floats(9) x align16(4) x null_state(5) x
  phase_b_mode(5) x run_rows_n(4) x env_toggle(10).
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
GM_INC = REPO_ROOT / "features" / "grouped-moe" / "include"
UPSTREAM_INC = REPO_ROOT / "third_party" / "upstream" / "engine" / "include"
HIP_COMPAT_INC = UPSTREAM_INC / "strata" / "hip_compat"

SRC_HPP = GM_SRC / "musa_sym_tp2.hpp"
SRC_HIP = GM_SRC / "musa_sym_tp2.hip"
SRC_SEAMS = GM_SRC / "seams.cpp"

ENV_BATCH_COPY = "HERD_ROCM_MTP_BATCH_COPY"
FN_BATCH_COPY = "sym_tp2_batched_copy_f32_ptrs"
K_BATCH_COPY = "sym_tp2_batched_copy_f32_ptrs_kernel"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_API_DESCRIPTOR_AND_ENV_FAILCLOSED",
    "R2_BATCHED_COPY_KERNEL_ALIGN_TAIL_GRID_AND_ISOLATION",
    "R3_SEAMS_PHASE_B_BATCH_WIRING_AND_RUN_ROWS_PINNED_H2D",
    "R4_LIVE_CPP20_256T_EXEC_AND_CCT_MATRIX",
    "R5_LIVE_GFX1030_ISA_GATES",
    "R6_ADVERSARIAL_MUTANT_KILL_MATRIX",
)

MEANINGFUL_SUBSETS: Tuple[Tuple[str, ...], ...] = (
    ("R1_API_DESCRIPTOR_AND_ENV_FAILCLOSED",),
    ("R1_API_DESCRIPTOR_AND_ENV_FAILCLOSED", "R2_BATCHED_COPY_KERNEL_ALIGN_TAIL_GRID_AND_ISOLATION"),
    ("R1_API_DESCRIPTOR_AND_ENV_FAILCLOSED", "R3_SEAMS_PHASE_B_BATCH_WIRING_AND_RUN_ROWS_PINNED_H2D"),
    (
        "R1_API_DESCRIPTOR_AND_ENV_FAILCLOSED",
        "R2_BATCHED_COPY_KERNEL_ALIGN_TAIL_GRID_AND_ISOLATION",
        "R4_LIVE_CPP20_256T_EXEC_AND_CCT_MATRIX",
    ),
    (
        "R1_API_DESCRIPTOR_AND_ENV_FAILCLOSED",
        "R2_BATCHED_COPY_KERNEL_ALIGN_TAIL_GRID_AND_ISOLATION",
        "R5_LIVE_GFX1030_ISA_GATES",
    ),
    ORDERED_REQS,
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
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
        "STRATA_ENABLE_MUSA": 1,
    },
    "MUSA_CXX_HOST": {
        "__MUSA_BUILD__": 1,
        "STRATA_ENABLE_MUSA": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
}


@dataclass(frozen=True)
class Finding:
    rule: str
    detail: str


# ============================================================================
# C/C++ Preprocessor & Comment-Safe Parsing Utilities
# ============================================================================

def strip_comments_preserve_newlines(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        elif c in ('"', "'"):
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
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    e = expr.strip()
    e = re.sub(r"//.*", "", e)
    e = re.sub(r"/\*.*?\*/", "", e).strip()
    e = re.sub(
        r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)",
        lambda m: "1" if m.group(1) in macros else "0",
        e,
    )
    e = re.sub(
        r"\bdefined\s+([A-Za-z_]\w*)",
        lambda m: "1" if m.group(1) in macros else "0",
        e,
    )
    e = re.sub(
        r"\b([A-Za-z_]\w*)\b",
        lambda m: str(macros.get(m.group(1), 0)),
        e,
    )
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_source(src: str, macros: Dict[str, int]) -> Tuple[str, List[str]]:
    errors: List[str] = []
    lines = src.splitlines(keepends=True)
    stack: List[Tuple[bool, bool, bool]] = []
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m_dir = re.match(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", line)
        if m_dir:
            joined = line
            while joined.rstrip("\r\n").endswith("\\") and i + 1 < len(lines):
                joined = joined.rstrip("\r\n")[:-1] + " " + lines[i + 1]
                i += 1
            m_dir = re.match(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", joined, re.S)
            kind = m_dir.group(1)
            arg = m_dir.group(2).strip()
            parent_active = stack[-1][2] if stack else True
            if kind == "if":
                cond = _eval_pp_expr(arg, macros) if parent_active else False
                stack.append((parent_active, cond, parent_active and cond))
            elif kind == "ifdef":
                tok = arg.split()[0] if arg.split() else ""
                cond = (tok in macros) if parent_active else False
                stack.append((parent_active, cond, parent_active and cond))
            elif kind == "ifndef":
                tok = arg.split()[0] if arg.split() else ""
                cond = (tok not in macros) if parent_active else False
                stack.append((parent_active, cond, parent_active and cond))
            elif kind == "elif":
                if not stack:
                    errors.append(f"unmatched #elif at line {i + 1}")
                else:
                    p_act, taken, _ = stack.pop()
                    cond = (not taken) and _eval_pp_expr(arg, macros) if p_act else False
                    stack.append((p_act, taken or cond, p_act and cond))
            elif kind == "else":
                if not stack:
                    errors.append(f"unmatched #else at line {i + 1}")
                else:
                    p_act, taken, _ = stack.pop()
                    cur = p_act and (not taken)
                    stack.append((p_act, True, cur))
            elif kind == "endif":
                if not stack:
                    errors.append(f"unmatched #endif at line {i + 1}")
                else:
                    stack.pop()
            out.append("\n")
        else:
            if not stack or stack[-1][2]:
                out.append(line)
            else:
                out.append("\n")
        i += 1
    if stack:
        errors.append(f"unclosed #if depth={len(stack)}")
    return strip_comments_preserve_newlines("".join(out)), errors


def find_balanced_block(src: str, start_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i, n = start_idx, len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                elif src[i] == q:
                    i += 1
                    break
                else:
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


def extract_function_def(src: str, name: str) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = find_balanced_block(src, lp, "(", ")")
        if rp < 0:
            continue
        # Verify this is a definition (followed by optional qualifiers then `{`)
        tail = src[rp + 1:min(len(src), rp + 120)]
        m_br = re.match(r"^(?:\s*(?:const|noexcept|override|final|__host__|__device__|\b\w+\s*\([^)]*\)))*\s*\{", tail)
        if not m_br:
            continue
        # Reject call sites inside another expression (e.g. `if (foo(...)) {`)
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix_on_line = src[line_start:m.start()].strip()
        if prefix_on_line.startswith(("if", "while", "for", "switch", "return", "else")):
            continue
        if prefix_on_line.endswith(("=", "(", ",", "&&", "||", "!", "?", ":", "->", ".")):
            continue
        # Walk backwards to capture return type / attributes / __global__
        hdr_start = line_start
        prev_nl = src.rfind("\n", 0, max(0, line_start - 1))
        for _ in range(3):
            if prev_nl < 0:
                break
            prev_ln = src[prev_nl + 1:hdr_start].strip()
            if prev_ln.startswith(("template", "__global__", "__device__", "__host__", "static", "inline", "bool", "void", "extern")):
                hdr_start = prev_nl + 1
                prev_nl = src.rfind("\n", 0, max(0, hdr_start - 1))
            else:
                break
        open_brace = rp + 1 + m_br.end() - 1
        close_brace = find_balanced_block(src, open_brace, "{", "}")
        if close_brace < 0:
            continue
        return src[hdr_start:close_brace + 1]
    return None


def extract_function_body(src: str, name: str) -> Optional[str]:
    fdef = extract_function_def(src, name)
    if fdef is None:
        return None
    bi = fdef.find("{")
    return fdef[bi:] if bi >= 0 else None


def extract_struct_def(src: str, struct_name: str) -> Optional[str]:
    m = re.search(rf"\bstruct\s+{re.escape(struct_name)}\s*\{{", src)
    if not m:
        return None
    ob = src.find("{", m.start())
    cb = find_balanced_block(src, ob, "{", "}")
    if cb < 0:
        return None
    semi = src.find(";", cb)
    return src[m.start():(semi + 1 if semi >= 0 else cb + 1)]


# ============================================================================
# Static Contract Auditors (R1, R2, R3)
# ============================================================================

def audit_r1_api_and_env(hpp_src: str, seams_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hpp_hip, e_hh = preprocess_source(hpp_src, MODES["HIP_CXX_HOST"])
    hpp_musa, e_hm = preprocess_source(hpp_src, MODES["MUSA_CXX_HOST"])
    seams_hip, e_sh = preprocess_source(seams_src, MODES["HIP_CXX_HOST"])
    seams_musa, e_sm = preprocess_source(seams_src, MODES["MUSA_CXX_HOST"])
    if e_hh or e_hm or e_sh or e_sm:
        findings.append(Finding("R1_PP_ERROR", f"hpp=({e_hh},{e_hm}) seams=({e_sh},{e_sm})"))

    # 1. Header must declare batched copy function under HIP_CXX_HOST
    m_decl = re.search(
        rf"\bbool\s+{FN_BATCH_COPY}\s*\(([^)]*)\)\s*noexcept\s*;",
        hpp_hip,
        re.S,
    )
    if not m_decl:
        findings.append(Finding("R1_HPP_DECL_MISSING", f"{FN_BATCH_COPY} declaration missing under HIP_CXX_HOST"))
    else:
        params = m_decl.group(1)
        if "n_floats" not in params and "size_t" not in params:
            findings.append(Finding("R1_HPP_PARAMS_MISSING_LEN", f"{FN_BATCH_COPY} missing size_t n_floats param"))
        if "stream" not in params:
            findings.append(Finding("R1_HPP_PARAMS_MISSING_STREAM", f"{FN_BATCH_COPY} missing void* stream param"))

    # 2. Header must declare 8-slot POD copy descriptor struct under HIP_CXX_HOST
    desc_structs = re.findall(
        r"\bstruct\s+(SymTp2Copy\w*)\s*\{([^}]*)\}\s*;",
        hpp_hip,
        re.S,
    )
    valid_desc = False
    for sname, sbody in desc_structs:
        has_dst = bool(re.search(r"\bfloat\s*\*\s*\w+\s*\[\s*8\s*\]", sbody))
        has_src = bool(re.search(r"\bconst\s+float\s*\*\s*\w+\s*\[\s*8\s*\]", sbody))
        has_generic_ptr = bool(re.search(r"\b(?:const\s+)?(?:float|void)\s*\*\s*\w+\s*\[\s*8\s*\]", sbody))
        if (has_dst and has_src) or has_generic_ptr:
            valid_desc = True
    if not valid_desc:
        findings.append(
            Finding(
                "R1_HPP_DESCRIPTOR_MISSING",
                "musa_sym_tp2.hpp missing HIP-only 8-slot SymTp2Copy* POD struct (e.g. SymTp2CopyPtrs8)",
            )
        )

    # 3. MUSA isolation: neither descriptor nor function may leak into MUSA_CXX_HOST
    if FN_BATCH_COPY in hpp_musa or re.search(r"\bstruct\s+SymTp2Copy\w*\b", hpp_musa):
        findings.append(
            Finding("R1_HPP_MUSA_LEAK", f"{FN_BATCH_COPY} or SymTp2Copy* leaked into MUSA_CXX_HOST")
        )

    # 4. seams.cpp must reference HERD_ROCM_MTP_BATCH_COPY with fail-closed FATAL + abort under HIP_CXX_HOST
    if ENV_BATCH_COPY not in seams_hip:
        findings.append(Finding("R1_ENV_MISSING", f"{ENV_BATCH_COPY} missing in seams.cpp under HIP_CXX_HOST"))
    else:
        m_env = re.search(re.escape(ENV_BATCH_COPY), seams_hip)
        win = seams_hip[max(0, m_env.start() - 1200):min(len(seams_hip), m_env.end() + 800)]
        if "abort" not in win or "FATAL" not in win:
            findings.append(
                Finding("R1_ENV_NOT_FAILCLOSED", f"{ENV_BATCH_COPY} parser missing FATAL stderr + std::abort()")
            )
    if ENV_BATCH_COPY in seams_musa:
        findings.append(Finding("R1_ENV_MUSA_LEAK", f"{ENV_BATCH_COPY} leaked into MUSA_CXX_HOST"))

    return findings


def audit_r2_batched_copy_kernel(hip_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_dev, e_hd = preprocess_source(hip_src, MODES["HIP_DEVICE"])
    hip_host, e_hh = preprocess_source(hip_src, MODES["HIP_CXX_HOST"])
    musa_dev, e_md = preprocess_source(hip_src, MODES["MUSA_DEVICE"])
    musa_host, e_mh = preprocess_source(hip_src, MODES["MUSA_CXX_HOST"])
    if e_hd or e_hh or e_md or e_mh:
        findings.append(Finding("R2_PP_ERROR", f"hip=({e_hd},{e_hh}) musa=({e_md},{e_mh})"))

    # 1. MUSA isolation
    if K_BATCH_COPY in musa_dev or FN_BATCH_COPY in musa_host:
        findings.append(Finding("R2_HIP_MUSA_LEAK", f"{K_BATCH_COPY}/{FN_BATCH_COPY} leaked into MUSA build"))

    # 2. Kernel contract under HIP_DEVICE
    kdef = extract_function_def(hip_dev, K_BATCH_COPY)
    if kdef is None:
        findings.append(Finding("R2_KERNEL_MISSING", f"{K_BATCH_COPY} missing under HIP_DEVICE"))
    else:
        kbody = kdef[kdef.find("{"):]
        if "__launch_bounds__" not in kdef:
            findings.append(Finding("R2_KERNEL_NO_LAUNCH_BOUNDS", f"{K_BATCH_COPY} missing __launch_bounds__"))
        if "blockIdx.y" not in kbody:
            findings.append(Finding("R2_KERNEL_NOT_2D_GRID", f"{K_BATCH_COPY} missing blockIdx.y 2D batch dimension"))
        if "float4" not in kbody:
            findings.append(Finding("R2_KERNEL_NO_FLOAT4", f"{K_BATCH_COPY} missing 128-bit float4 vectorized path"))
        # Must check 16B alignment of BOTH dst and src before float4 cast
        has_align16 = bool(
            re.search(r"&\s*(?:15u?|0x[fF]u?)\b", kbody)
            and "uintptr_t" in kbody
        )
        if not has_align16:
            findings.append(
                Finding("R2_KERNEL_NO_ALIGN16_GUARD", f"{K_BATCH_COPY} missing 16B alignment check before float4 load/store")
            )
        # Must handle non-multiple-of-4 tail elements AND/OR unaligned scalar loop
        has_tail = bool(
            re.search(r"(?:n_vec4\s*\*\s*4|<<\s*2|&\s*3u?|tail)", kbody)
            and re.search(r"\bdst\s*\[[^\]]+\]\s*=\s*src\s*\[", kbody)
        )
        if not has_tail:
            findings.append(
                Finding("R2_KERNEL_NO_SCALAR_TAIL_OR_FALLBACK", f"{K_BATCH_COPY} missing scalar tail / unaligned fallback")
            )
        # Must not alter bit patterns via arithmetic (must be raw copy, zero __shared__ LDS)
        if "__shared__" in kbody:
            findings.append(Finding("R2_KERNEL_UNNEEDED_LDS", f"{K_BATCH_COPY} should use 0 B LDS"))

    # 3. Host wrapper contract under HIP_CXX_HOST
    hbody = extract_function_body(hip_host, FN_BATCH_COPY)
    if hbody is None:
        findings.append(Finding("R2_HOST_FN_MISSING", f"{FN_BATCH_COPY} missing under HIP_CXX_HOST"))
    else:
        if not re.search(r"count\s*<\s*1|count\s*<=\s*0", hbody) or not re.search(r"count\s*>\s*8", hbody):
            findings.append(Finding("R2_HOST_COUNT_GUARD_MISSING", f"{FN_BATCH_COPY} missing count in [1..8] guard"))
        if not re.search(r"!\s*stream|stream\s*==\s*nullptr", hbody):
            findings.append(Finding("R2_HOST_STREAM_GUARD_MISSING", f"{FN_BATCH_COPY} missing null stream guard"))
        if not re.search(r"n_floats\s*==\s*0", hbody):
            findings.append(Finding("R2_HOST_ZERO_LEN_GUARD_MISSING", f"{FN_BATCH_COPY} missing n_floats == 0 no-op guard"))
        if not re.search(r"for\s*\([^)]*count[^)]*\)", hbody):
            findings.append(Finding("R2_HOST_NULLPTR_LOOP_MISSING", f"{FN_BATCH_COPY} missing k < count null-pointer validation loop"))
        if "dim3" not in hbody or K_BATCH_COPY not in hbody:
            findings.append(Finding("R2_HOST_LAUNCH_MISSING", f"{FN_BATCH_COPY} missing 2D dim3 launch of {K_BATCH_COPY}"))

    return findings


def audit_r3_seams_phase_b_and_pinned(seams_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_host, e_hh = preprocess_source(seams_src, MODES["HIP_CXX_HOST"])
    musa_host, e_mh = preprocess_source(seams_src, MODES["MUSA_CXX_HOST"])
    if e_hh or e_mh:
        findings.append(Finding("R3_PP_ERROR", f"hip={e_hh} musa={e_mh}"))

    # --- Part A: sym_tp2_bgen_step_pair Phase B batched hn_ + state_ D2D wiring ---
    bgen = extract_function_body(hip_host, "sym_tp2_bgen_step_pair")
    if bgen is None:
        findings.append(Finding("R3_BGEN_MISSING", "sym_tp2_bgen_step_pair missing under HIP_CXX_HOST"))
    else:
        # Isolate commit_all closure
        m_ca = re.search(r"auto\s+commit_all\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*\{", bgen)
        if not m_ca:
            findings.append(Finding("R3_COMMIT_ALL_MISSING", "commit_all closure not found in sym_tp2_bgen_step_pair"))
        else:
            ob = bgen.find("{", m_ca.start())
            cb = find_balanced_block(bgen, ob, "{", "}")
            ca_body = bgen[ob:cb + 1] if cb > ob else ""

            if not re.search(r"batch_copy_enabled|mtp_batch_copy", ca_body, re.I) and ENV_BATCH_COPY not in ca_body:
                findings.append(
                    Finding("R3_PHASE_B_ENV_UNWIRED", "commit_all Phase B does not check HERD_ROCM_MTP_BATCH_COPY toggle")
                )
            if FN_BATCH_COPY not in ca_body:
                findings.append(
                    Finding("R3_PHASE_B_BATCH_COPY_UNWIRED", f"commit_all Phase B does not call {FN_BATCH_COPY}")
                )
            else:
                # Must batch BOTH hn_ copies (for kept==1 and kept==2/eng_batch_blk40) AND state_ rollbacks (kept==1)
                batch_calls = list(re.finditer(rf"\b{FN_BATCH_COPY}\s*\(", ca_body))
                # Must pass dh (for hn_) and rec_n_ (for state_)
                has_hn_batch = bool(re.search(rf"{FN_BATCH_COPY}\s*\([^;]*\bdh\b", ca_body, re.S))
                has_state_batch = bool(re.search(rf"{FN_BATCH_COPY}\s*\([^;]*\brec_n_\b", ca_body, re.S))
                if not has_hn_batch:
                    findings.append(
                        Finding("R3_PHASE_B_HN_NOT_BATCHED", f"Phase B does not batch hn_ (dh) copies into {FN_BATCH_COPY}")
                    )
                if not has_state_batch:
                    findings.append(
                        Finding("R3_PHASE_B_STATE_NOT_BATCHED", f"Phase B does not batch miss state_ (rec_n_) rollbacks into {FN_BATCH_COPY}")
                    )
                # Must NOT unconditionally run per-slot cudaMemcpyAsync(eng->hn_, ...) inside the `for (int i = 0; i < m; ++i)` loop
                # when batch copy is enabled; instead it must be guarded or inside a fallback branch!
                m_loop = re.search(r"for\s*\(\s*int\s+i\s*=\s*0\s*;\s*i\s*<\s*m\s*;\s*\+\+i\s*\)\s*\{", ca_body)
                if m_loop:
                    lob = ca_body.find("{", m_loop.start())
                    lcb = find_balanced_block(ca_body, lob, "{", "}")
                    loop_body = ca_body[lob:lcb + 1] if lcb > lob else ""
                    # Check that the batch-copy launch occurs OUTSIDE the per-slot loop!
                    if m_loop.start() < batch_calls[0].start() < lcb:
                        findings.append(
                            Finding("R3_PHASE_B_BATCH_INSIDE_LOOP", f"{FN_BATCH_COPY} called inside per-slot loop instead of once after collecting pointers")
                        )
                    # Verify kept==1 and eng_batch_blk40 both collect hn_ pointers instead of unconditional cudaMemcpyAsync
                    if "eng->hn_" not in loop_body:
                        findings.append(Finding("R3_PHASE_B_LOOP_MISSING_HN", "Phase B loop does not capture eng->hn_ after eng->hold(seqs[i])"))
                    # Check unguarded cudaMemcpyAsync(eng->hn_, ...) directly after kept_arr[i] == 1 / eng_batch_blk40
                    if re.search(r"else\s+if\s*\(\s*eng_batch_blk40\s*\)\s*\{\s*\(void\)\s*cudaMemcpyAsync\s*\(\s*eng->hn_", loop_body):
                        findings.append(
                            Finding("R3_PHASE_B_UNGUARDED_MEMCPY_HIT", "Phase B hit branch still unconditionally calls per-slot cudaMemcpyAsync(eng->hn_, ...)")
                        )
                    # Check fallback draft_rows preserved
                    if "eng->draft_rows" not in loop_body:
                        findings.append(
                            Finding("R3_PHASE_B_FALLBACK_DRAFT_ROWS_LOST", "Phase B lost !eng_batch_blk40 eng->draft_rows fallback")
                        )
                # Must preserve cudaMemcpyAsync fallback if batch copy disabled or returns false
                if "cudaMemcpyDeviceToDevice" not in ca_body:
                    findings.append(
                        Finding("R3_PHASE_B_D2D_FALLBACK_LOST", "Phase B lost cudaMemcpyAsync D2D fallback when batch copy disabled/fails")
                    )

    # --- Part B: sym_tp2_run_rows_pair pinned H2D staging under HIP ---
    run_rows = extract_function_body(hip_host, "sym_tp2_run_rows_pair")
    if run_rows is None:
        findings.append(Finding("R3_RUN_ROWS_MISSING", "sym_tp2_run_rows_pair missing under HIP_CXX_HOST"))
    else:
        # Must NOT unconditionally allocate pageable `std::vector<float> h_emb(size_t(n) * e_row)` for n <= 16!
        if re.search(r"std::vector\s*<\s*float\s*>\s+h_emb\s*\(\s*size_t\s*\(\s*n\s*\)\s*\*\s*e_row\s*\)\s*;", run_rows):
            findings.append(
                Finding(
                    "R3_RUN_ROWS_STILL_UNCONDITIONAL_PAGEABLE_VEC",
                    "sym_tp2_run_rows_pair still unconditionally allocates pageable std::vector<float> h_emb(n * e_row) for H2D",
                )
            )
        # Must use pinned staging (either dedicated hipHostMalloc/cudaHostAlloc staging or e->h_r_ / e->h_at_)
        has_pinned_buf = bool(
            re.search(r"cudaHostAlloc|hipHostMalloc|pinned|e0->h_r_|e->h_r_", run_rows, re.I)
        )
        if not has_pinned_buf:
            findings.append(
                Finding("R3_RUN_ROWS_NO_PINNED_STAGING", "sym_tp2_run_rows_pair lacks pinned host staging buffer for H2D")
            )
        # Must cover n <= 16 (b8_mtp verify uses n = 16, whereas e->h_at_ cap may only be batch+1 = 9!)
        # If it only checks `n <= at_cap0` without a dedicated >= 16 pinned staging buffer, n=16 falls back to pageable!
        uses_dedicated_pinned = bool(
            re.search(r"cudaHostAlloc|hipHostMalloc|sym_tp2_.*pinned", hip_host, re.I)
            and re.search(r"pinned|staging|hr_emb|stage_emb", run_rows, re.I)
        )
        uses_split_emb_pinned = bool(
            re.search(r"use_pinned_emb|emb_pinned", run_rows)
            and re.search(r"e0->h_r_", run_rows)
        )
        if not (uses_dedicated_pinned or uses_split_emb_pinned):
            findings.append(
                Finding(
                    "R3_RUN_ROWS_PINNED_MISSES_N16",
                    "sym_tp2_run_rows_pair must support pinned H2D for n=16 (dedicated pinned staging or split emb/at check; at_cap=batch+1=9 < 16!)",
                )
            )
        # CRITICAL: Must synchronize event BEFORE overwriting pinned staging buffer, and record event AFTER async H2D!
        has_wait_ev = bool(
            re.search(r"sym_tp2_wait_hr_event|cudaEventSynchronize", run_rows)
            or (
                re.search(r"sym_tp2_\w*pinned\w*\s*\(", run_rows)
                and re.search(r"cudaEventSynchronize", hip_host)
            )
        )
        has_rec_ev = bool(
            re.search(r"sym_tp2_record_hr_event|cudaEventRecord", run_rows)
        )
        if not has_wait_ev:
            findings.append(
                Finding("R3_RUN_ROWS_NO_EVENT_WAIT", "sym_tp2_run_rows_pair missing cudaEventSynchronize / wait_hr_event before writing pinned buffer (DMA race!)")
            )
        if not has_rec_ev:
            findings.append(
                Finding("R3_RUN_ROWS_NO_EVENT_RECORD", "sym_tp2_run_rows_pair missing cudaEventRecord / record_hr_event after async H2D (DMA race!)")
            )
        # Must preserve fallback buffer (std::vector) when capacity exceeded or pinned unavailable
        if "std::vector<float>" not in run_rows:
            findings.append(
                Finding("R3_RUN_ROWS_NO_FALLBACK_VEC", "sym_tp2_run_rows_pair missing std::vector<float> fallback when pinned staging unavailable/overflowed")
            )

    # MUSA_CXX_HOST must not reference HIP-only batch copy symbol
    if FN_BATCH_COPY in musa_host:
        findings.append(Finding("R3_SEAMS_MUSA_LEAK", f"{FN_BATCH_COPY} leaked into MUSA_CXX_HOST seams.cpp"))

    return findings


# ============================================================================
# Live g++ Subprocess Fail-Closed Env Probe (HERD_ROCM_MTP_BATCH_COPY)
# ============================================================================

def extract_batch_copy_env_parser(seams_src: str) -> Optional[Tuple[str, str]]:
    hip_host, errs = preprocess_source(seams_src, MODES["HIP_CXX_HOST"])
    if errs:
        return None
    m_env = re.search(rf'std::getenv\s*\(\s*"{ENV_BATCH_COPY}"\s*\)', hip_host)
    if not m_env:
        return None
    before = hip_host[:m_env.start()]
    fn_matches = list(
        re.finditer(r"\b(?:static\s+)?(?:inline\s+)?bool\s+([A-Za-z_]\w*)\s*\(\s*\)", before)
    )
    if not fn_matches:
        return None
    caller_name = fn_matches[-1].group(1)
    caller_def = extract_function_def(hip_host, caller_name)
    if not caller_def:
        return None
    snippet = ""
    # Check if caller delegates to a parse helper
    m_helper = re.search(r"\b([A-Za-z_]\w*parse\w*)\s*\(", caller_def)
    if m_helper:
        hdef = extract_function_def(hip_host, m_helper.group(1))
        if hdef:
            snippet += hdef + "\n"
    snippet += caller_def + "\n"
    return snippet, caller_name


def run_live_env_probe(seams_src: str) -> Tuple[List[Tuple[Optional[str], str]], List[str]]:
    extracted = extract_batch_copy_env_parser(seams_src)
    if extracted is None:
        return [], [f"Could not extract {ENV_BATCH_COPY} parser from seams.cpp"]
    snippet, caller_name = extracted
    gxx = shutil.which("g++")
    if not gxx:
        return [], ["g++ not found"]

    cpp_code = f"""
#include <cstdio>
#include <cstdlib>
{snippet}
int main() {{
    bool v = {caller_name}();
    std::printf("VAL=%d\\n", v ? 1 : 0);
    return 0;
}}
"""
    coords: List[Tuple[Optional[str], Optional[int]]] = [
        (None, 1),
        ("", 1),
        ("1", 1),
        ("0", 0),
        ("2", None),
        ("-1", None),
        ("abc", None),
        ("01", None),
        ("1 ", None),
        ("true", None),
    ]
    obs_list: List[Tuple[Optional[str], str]] = []
    errors: List[str] = []
    with tempfile.TemporaryDirectory(prefix="r14a_env_") as td:
        cpp_p = Path(td) / "probe.cpp"
        bin_p = Path(td) / "probe"
        cpp_p.write_text(cpp_code)
        cproc = subprocess.run([gxx, "-std=c++20", "-O2", str(cpp_p), "-o", str(bin_p)],
                               capture_output=True, text=True, timeout=30)
        if cproc.returncode != 0:
            return [], [f"g++ compile env probe failed:\n{cproc.stderr}"]
        for val, expected in coords:
            env = {k: v for k, v in os.environ.items() if k != ENV_BATCH_COPY}
            if val is not None:
                env[ENV_BATCH_COPY] = val
            p = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True, timeout=10)
            if expected is not None:
                obs = f"rc={p.returncode},out={p.stdout.strip()}"
                obs_list.append((val, obs))
                if p.returncode != 0 or p.stdout.strip() != f"VAL={expected}":
                    errors.append(f"env={val!r}: expected VAL={expected}, got {obs}, err={p.stderr!r}")
            else:
                aborted = (p.returncode == -signal.SIGABRT) or (p.returncode == 128 + signal.SIGABRT)
                obs = f"rc={p.returncode},aborted={aborted}"
                obs_list.append((val, obs))
                if not aborted:
                    errors.append(f"env={val!r}: expected SIGABRT, got rc={p.returncode} out={p.stdout!r} err={p.stderr!r}")
                if not p.stderr.strip():
                    errors.append(f"env={val!r}: aborted without stderr diagnostic")
    return obs_list, errors


# ============================================================================
# Live C++20 256T ASan+UBSan Kernel & Host Execution Harness (R4 & R6)
# ============================================================================

def _extract_descriptor_decls(hpp_hip: str) -> Tuple[str, List[Tuple[str, str]]]:
    """Extract all `struct SymTp2Copy*` definitions from preprocessed musa_sym_tp2.hpp."""
    decls: List[str] = []
    infos: List[Tuple[str, str]] = []
    for m in re.finditer(r"\bstruct\s+(SymTp2Copy\w*)\s*\{", hpp_hip):
        sname = m.group(1)
        sdef = extract_struct_def(hpp_hip, sname)
        if sdef:
            decls.append(sdef)
            infos.append((sname, sdef))
    return "\n".join(decls), infos


def _detect_call_shape(hpp_hip: str, infos: List[Tuple[str, str]]) -> Optional[Dict[str, str]]:
    """
    Support BOTH valid API shapes without brittle name locking:
      Shape A (2 structs / 5 params):
        sym_tp2_batched_copy_f32_ptrs(dsts, srcs, n_floats, count, stream)
      Shape B (1 combined struct / 4 params):
        sym_tp2_batched_copy_f32_ptrs(batch, n_floats, count, stream)
    """
    m = re.search(rf"\bbool\s+{FN_BATCH_COPY}\s*\(([^)]*)\)\s*noexcept\s*;", hpp_hip, re.S)
    if not m:
        return None
    params = [p.strip() for p in m.group(1).split(",") if p.strip()]
    struct_map = {nm: body for nm, body in infos}

    def _type_name(param: str) -> str:
        p = re.sub(r"\bconst\b", "", param).replace("&", " ").strip()
        return p.split()[0] if p.split() else ""

    def _find_array_field(sbody: str, want_const: Optional[bool]) -> Optional[str]:
        for fm in re.finditer(r"(const\s+)?(?:float|void)\s*\*\s*(\w+)\s*\[\s*8\s*\]", sbody):
            is_c = bool(fm.group(1))
            if want_const is None or is_c == want_const:
                return fm.group(2)
        return None

    if len(params) == 5:
        t0, t1 = _type_name(params[0]), _type_name(params[1])
        if t0 in struct_map and t1 in struct_map:
            f0 = _find_array_field(struct_map[t0], None)
            f1 = _find_array_field(struct_map[t1], None)
            if f0 and f1:
                return {
                    "shape": "split",
                    "dst_type": t0,
                    "src_type": t1,
                    "dst_field": f0,
                    "src_field": f1,
                }
    elif len(params) == 4:
        t0 = _type_name(params[0])
        if t0 in struct_map:
            sbody = struct_map[t0]
            fd = _find_array_field(sbody, False)
            fs = _find_array_field(sbody, True)
            if not (fd and fs):
                # Fallback: match by field names dst/src
                md = re.search(r"\bfloat\s*\*\s*(\w*dst\w*)\s*\[\s*8\s*\]", sbody)
                ms = re.search(r"\b(?:const\s+)?float\s*\*\s*(\w*src\w*)\s*\[\s*8\s*\]", sbody)
                fd = md.group(1) if md else fd
                fs = ms.group(1) if ms else fs
            if fd and fs:
                return {
                    "shape": "combined",
                    "batch_type": t0,
                    "dst_field": fd,
                    "src_field": fs,
                }
    return None


def _rewrite_host_launch_to_sim(host_def: str) -> str:
    """Rewrite `K_BATCH_COPY<<<grid, block, 0, st>>>(args...)` to call our C++20 grid executor."""
    # Match `sym_tp2_batched_copy_f32_ptrs_kernel<<<...>>>(`
    m = re.search(rf"\b{K_BATCH_COPY}\s*<<<(.*?)>>>\s*\(", host_def, re.S)
    if not m:
        return host_def
    cfg = m.group(1)
    # Split cfg at top-level commas (respecting parens inside dim3(...))
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in cfg:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    grid_expr = parts[0] if len(parts) >= 1 else "dim3(1u, 1u)"
    block_expr = parts[1] if len(parts) >= 2 else "256u"
    lp = m.end() - 1
    rp = find_balanced_block(host_def, lp, "(", ")")
    if rp < 0:
        return host_def
    args_str = host_def[lp + 1:rp]
    repl = (
        f"sim_launch_2d({grid_expr}, {block_expr}, [&](dim3 g_, dim3 b_) {{\n"
        f"    (void)g_; (void)b_;\n"
        f"    {K_BATCH_COPY}({args_str});\n"
        f"}})"
    )
    return host_def[:m.start()] + repl + host_def[rp + 1:]


def _sanitize_kernel_for_host_cpp(kdef: str) -> str:
    code = kdef
    code = re.sub(r"__global__\s+void\s+__launch_bounds__\s*\([^)]*\)", "static void", code)
    code = re.sub(r"__global__\s+void", "static void", code)
    code = code.replace("__restrict__", "")
    code = re.sub(r"\bblockIdx\.x\b", "g_tls_bx", code)
    code = re.sub(r"\bblockIdx\.y\b", "g_tls_by", code)
    code = re.sub(r"\bgridDim\.x\b", "g_tls_gx", code)
    code = re.sub(r"\bgridDim\.y\b", "g_tls_gy", code)
    code = re.sub(r"\bblockDim\.x\b", "g_tls_bdx", code)
    code = re.sub(r"\bthreadIdx\.x\b", "g_tls_tx", code)
    return code


def build_and_run_live_cpp20_cct(
    hpp_src: str,
    hip_src: str,
    mutate_fn: Optional[Callable[[str], str]] = None,
) -> Tuple[bool, str]:
    gxx = shutil.which("g++")
    if not gxx:
        return False, "g++ not found"

    hpp_hip, e_h = preprocess_source(hpp_src, MODES["HIP_CXX_HOST"])
    hip_dev, e_d = preprocess_source(hip_src, MODES["HIP_DEVICE"])
    hip_host, e_ho = preprocess_source(hip_src, MODES["HIP_CXX_HOST"])
    if e_h or e_d or e_ho:
        return False, f"Preprocess errors: hpp={e_h} dev={e_d} host={e_ho}"

    desc_code, desc_infos = _extract_descriptor_decls(hpp_hip)
    shape = _detect_call_shape(hpp_hip, desc_infos)
    kdef = extract_function_def(hip_dev, K_BATCH_COPY)
    hdef = extract_function_def(hip_host, FN_BATCH_COPY)
    if not desc_code or not shape or not kdef or not hdef:
        return False, (
            f"R4_EXTRACT_MISSING: desc={bool(desc_code)} shape={shape} "
            f"kernel={bool(kdef)} host={bool(hdef)}"
        )

    kcode = _sanitize_kernel_for_host_cpp(kdef)
    hcode = _rewrite_host_launch_to_sim(hdef)
    combined = desc_code + "\n" + kcode + "\n" + hcode + "\n"
    if mutate_fn is not None:
        combined = mutate_fn(combined)

    if shape["shape"] == "split":
        call_helper = f"""
static bool invoke_batch_copy(float* const dsts_in[8], const float* const srcs_in[8],
                              size_t n_floats, int count, void* stream) {{
    {shape['dst_type']} d{{}};
    {shape['src_type']} s{{}};
    for (int i = 0; i < 8; ++i) {{
        d.{shape['dst_field']}[i] = dsts_in[i];
        s.{shape['src_field']}[i] = srcs_in[i];
    }}
    return {FN_BATCH_COPY}(d, s, n_floats, count, stream);
}}
"""
    else:
        call_helper = f"""
static bool invoke_batch_copy(float* const dsts_in[8], const float* const srcs_in[8],
                              size_t n_floats, int count, void* stream) {{
    {shape['batch_type']} b{{}};
    for (int i = 0; i < 8; ++i) {{
        b.{shape['dst_field']}[i] = dsts_in[i];
        b.{shape['src_field']}[i] = srcs_in[i];
    }}
    return {FN_BATCH_COPY}(b, n_floats, count, stream);
}}
"""

    harness = f"""
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

struct alignas(16) float4 {{ float x, y, z, w; }};
struct dim3 {{
    unsigned x, y, z;
    dim3(unsigned x_ = 1u, unsigned y_ = 1u, unsigned z_ = 1u) : x(x_), y(y_), z(z_) {{}}
}};
using cudaStream_t = void*;

static thread_local unsigned g_tls_bx = 0, g_tls_by = 0;
static thread_local unsigned g_tls_gx = 1, g_tls_gy = 1;
static thread_local unsigned g_tls_bdx = 256, g_tls_tx = 0;

struct LaunchRecord {{
    dim3 grid;
    dim3 block;
}};
static std::vector<LaunchRecord> g_launches;
static bool g_dry_run_only = false;

template <typename Fn>
static void sim_launch_2d(dim3 grid, dim3 block, Fn&& fn) {{
    g_launches.push_back(LaunchRecord{{grid, block}});
    if (g_dry_run_only) return;
    // Execute CTAs concurrently across up to 8 worker threads, every CTA running all block.x threads!
    const unsigned total_ctas = grid.x * grid.y;
    std::atomic<unsigned> next_cta{{0}};
    const unsigned n_workers = std::min<unsigned>(total_ctas, 8u);
    std::vector<std::thread> workers;
    workers.reserve(n_workers);
    for (unsigned w = 0; w < n_workers; ++w) {{
        workers.emplace_back([&]() {{
            while (true) {{
                const unsigned cid = next_cta.fetch_add(1u, std::memory_order_relaxed);
                if (cid >= total_ctas) break;
                const unsigned bx = cid % grid.x;
                const unsigned by = cid / grid.x;
                g_tls_bx = bx;
                g_tls_by = by;
                g_tls_gx = grid.x;
                g_tls_gy = grid.y;
                g_tls_bdx = block.x;
                for (unsigned tx = 0; tx < block.x; ++tx) {{
                    g_tls_tx = tx;
                    fn(grid, block);
                }}
            }}
        }});
    }}
    for (auto& th : workers) th.join();
}}

{combined}

{call_helper}

static constexpr uint32_t kCanary = 0xDEADBEEFu;

// Deterministic IEEE-754 adversarial bit generator (includes -0.0, qNaN, sNaN, +-Inf, subnormals)
static uint32_t adv_bits(int slot, size_t idx) {{
    static constexpr uint32_t kSpecial[12] = {{
        0x00000000u, // +0.0
        0x80000000u, // -0.0
        0x7F800000u, // +Inf
        0xFF800000u, // -Inf
        0x7FC00001u, // qNaN payload 1
        0x7FC12345u, // qNaN payload 0x12345
        0x7F800001u, // sNaN payload 1
        0xFFC0DEADu, // -qNaN
        0x00000001u, // min pos subnormal
        0x80000001u, // min neg subnormal
        0x7F7FFFFFu, // FLT_MAX
        0xFF7FFFFFu, // -FLT_MAX
    }};
    if (idx < 12) return kSpecial[(idx + size_t(slot)) % 12];
    uint32_t x = uint32_t((size_t(slot + 1) * 0x9E3779B9u) ^ (idx * 0x85EBCA6Bu));
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return x;
}}

static bool verify_copy_case(const char* name, int count, size_t n_floats,
                             size_t dst_misalign_floats, size_t src_misalign_floats,
                             bool null_beyond_count) {{
    const size_t pad = 16; // 64 bytes canary before and after
    std::vector<std::vector<uint32_t>> src_raw(8), dst_raw(8);
    float* dsts[8] = {{}};
    const float* srcs[8] = {{}};
    for (int i = 0; i < count; ++i) {{
        // Allocate aligned base via vector<uint32_t> + explicit alignment slack
        src_raw[i].assign(pad + 4 + src_misalign_floats + n_floats + pad, kCanary);
        dst_raw[i].assign(pad + 4 + dst_misalign_floats + n_floats + pad, kCanary);
        auto align16_idx = [](uint32_t* p, size_t min_idx) -> size_t {{
            uintptr_t a = reinterpret_cast<uintptr_t>(p + min_idx);
            size_t rem = (16u - (a & 15u)) & 15u;
            return min_idx + rem / 4u;
        }};
        size_t s0 = align16_idx(src_raw[i].data(), pad) + src_misalign_floats;
        size_t d0 = align16_idx(dst_raw[i].data(), pad) + dst_misalign_floats;
        for (size_t k = 0; k < n_floats; ++k) {{
            src_raw[i][s0 + k] = adv_bits(i, k);
            dst_raw[i][d0 + k] = 0xA5A5A5A5u;
        }}
        srcs[i] = reinterpret_cast<const float*>(src_raw[i].data() + s0);
        dsts[i] = reinterpret_cast<float*>(dst_raw[i].data() + d0);
    }}
    if (!null_beyond_count) {{
        for (int i = count; i < 8; ++i) {{
            dsts[i] = reinterpret_cast<float*>(0x1000u);
            srcs[i] = reinterpret_cast<const float*>(0x1000u);
        }}
    }}

    g_launches.clear();
    g_dry_run_only = false;
    int fake_stream = 1;
    bool ok = invoke_batch_copy(dsts, srcs, n_floats, count, &fake_stream);
    if (!ok) {{
        std::fprintf(stderr, "FAIL[%s]: returned false\\n", name);
        return false;
    }}
    if (n_floats == 0) {{
        if (!g_launches.empty()) {{
            std::fprintf(stderr, "FAIL[%s]: n_floats==0 should launch 0 kernels, got %zu\\n", name, g_launches.size());
            return false;
        }}
        return true;
    }}
    if (g_launches.size() != 1) {{
        std::fprintf(stderr, "FAIL[%s]: expected 1 kernel launch, got %zu\\n", name, g_launches.size());
        return false;
    }}
    if (g_launches[0].grid.y != unsigned(count)) {{
        std::fprintf(stderr, "FAIL[%s]: grid.y=%u != count=%d\\n", name, g_launches[0].grid.y, count);
        return false;
    }}
    for (int i = 0; i < count; ++i) {{
        auto align16_idx = [](uint32_t* p, size_t min_idx) -> size_t {{
            uintptr_t a = reinterpret_cast<uintptr_t>(p + min_idx);
            size_t rem = (16u - (a & 15u)) & 15u;
            return min_idx + rem / 4u;
        }};
        size_t s0 = align16_idx(src_raw[i].data(), pad) + src_misalign_floats;
        size_t d0 = align16_idx(dst_raw[i].data(), pad) + dst_misalign_floats;
        for (size_t k = 0; k < d0; ++k) {{
            if (dst_raw[i][k] != kCanary) {{
                std::fprintf(stderr, "FAIL[%s]: pre-canary corrupted slot=%d idx=%zu\\n", name, i, k);
                return false;
            }}
        }}
        for (size_t k = d0 + n_floats; k < dst_raw[i].size(); ++k) {{
            if (dst_raw[i][k] != kCanary) {{
                std::fprintf(stderr, "FAIL[%s]: post-canary corrupted slot=%d idx=%zu\\n", name, i, k);
                return false;
            }}
        }}
        for (size_t k = 0; k < n_floats; ++k) {{
            if (dst_raw[i][d0 + k] != src_raw[i][s0 + k]) {{
                std::fprintf(stderr, "FAIL[%s]: bit mismatch slot=%d k=%zu got=0x%08x exp=0x%08x\\n",
                             name, i, k, dst_raw[i][d0 + k], src_raw[i][s0 + k]);
                return false;
            }}
        }}
    }}
    return true;
}}

int main() {{
    // 1. Positive Algorithm G CCT matrix (11 distinct witnesses covering all axes!)
    struct PosCase {{ const char* name; int cnt; size_t nf; size_t dm; size_t sm; bool null_tail; }};
    const PosCase pos[] = {{
        {{"ZERO_LEN_NOOP",           8,      0, 0, 0, true }},
        {{"SINGLE_FLOAT_1OP",        1,      1, 0, 0, true }},
        {{"TAIL3_2OPS_ALIGNED",      2,      3, 0, 0, true }},
        {{"EXACT4_5OPS_ALIGNED",     5,      4, 0, 0, true }},
        {{"TAIL7_8OPS_ALIGNED",      8,      7, 0, 0, true }},
        {{"ODD_1025_5OPS_ALIGNED",   5,   1025, 0, 0, true }},
        {{"HN_32KIB_8OPS_ALIGNED",   8,   8192, 0, 0, true }},
        {{"STATE_512KIB_2OPS",       2, 131072, 0, 0, true }},
        {{"DST_4B_MISALIGN_1027",    4,   1027, 1, 0, true }},
        {{"SRC_4B_MISALIGN_1029",    4,   1029, 0, 2, true }},
        {{"BOTH_4B_MISALIGN_8195",   3,   8195, 3, 1, false}},
    }};
    for (const auto& c : pos) {{
        if (!verify_copy_case(c.name, c.cnt, c.nf, c.dm, c.sm, c.null_tail)) return 1;
    }}

    // 2. Adaptive grid scaling check on 16 MiB state_ rollback (dry run to avoid 128 MiB CPU memcpy)
    {{
        std::vector<float> dummy(16, 1.0f);
        float* ds[8] = {{}};
        const float* ss[8] = {{}};
        for (int i = 0; i < 2; ++i) {{ ds[i] = dummy.data(); ss[i] = dummy.data(); }}
        g_launches.clear();
        g_dry_run_only = true;
        int st = 1;
        bool ok = invoke_batch_copy(ds, ss, 4194304u, 2, &st); // 16 MiB per op
        g_dry_run_only = false;
        if (!ok || g_launches.size() != 1) {{
            std::fprintf(stderr, "FAIL[LARGE_16MIB_GRID]: ok=%d launches=%zu\\n", int(ok), g_launches.size());
            return 2;
        }}
        if (g_launches[0].grid.x < 8u || g_launches[0].grid.y != 2u) {{
            std::fprintf(stderr, "FAIL[LARGE_16MIB_GRID]: ctas_per_op=%u (< 8!) grid.y=%u\\n",
                         g_launches[0].grid.x, g_launches[0].grid.y);
            return 3;
        }}
    }}

    // 3. Negative fail-closed coordinates (5 witnesses: count=-1,0,9; null stream; null dst/src < count)
    {{
        std::vector<uint32_t> buf(64, kCanary);
        float* fp = reinterpret_cast<float*>(buf.data());
        float* ds[8] = {{fp, fp, fp, fp, fp, fp, fp, fp}};
        const float* ss[8] = {{fp, fp, fp, fp, fp, fp, fp, fp}};
        int st = 1;
        auto check_reject = [&](const char* tag, float* d_arr[8], const float* s_arr[8], int cnt, void* stream) -> bool {{
            g_launches.clear();
            bool r = invoke_batch_copy(d_arr, s_arr, 16, cnt, stream);
            if (r || !g_launches.empty()) {{
                std::fprintf(stderr, "FAIL[%s]: expected false & 0 launches, got r=%d launches=%zu\\n",
                             tag, int(r), g_launches.size());
                return false;
            }}
            for (uint32_t v : buf) {{
                if (v != kCanary) {{
                    std::fprintf(stderr, "FAIL[%s]: buffer mutated on rejected call!\\n", tag);
                    return false;
                }}
            }}
            return true;
        }};
        if (!check_reject("NEG_COUNT_M1", ds, ss, -1, &st)) return 4;
        if (!check_reject("NEG_COUNT_0",  ds, ss,  0, &st)) return 4;
        if (!check_reject("NEG_COUNT_9",  ds, ss,  9, &st)) return 4;
        if (!check_reject("NEG_NULL_ST",  ds, ss,  2, nullptr)) return 4;
        float* ds_bad[8] = {{fp, fp, nullptr, fp, fp, fp, fp, fp}};
        if (!check_reject("NEG_NULL_DST", ds_bad, ss, 3, &st)) return 4;
        const float* ss_bad[8] = {{fp, fp, fp, nullptr, fp, fp, fp, fp}};
        if (!check_reject("NEG_NULL_SRC", ds, ss_bad, 4, &st)) return 4;
    }}

    std::printf("LIVE_R14A_CCT_OK pos=11 grid_16m=1 neg=6\\n");
    return 0;
}}
"""
    with tempfile.TemporaryDirectory(prefix="r14a_live_") as td:
        cpp_p = Path(td) / "sim.cpp"
        bin_p = Path(td) / "sim"
        cpp_p.write_text(harness)
        cproc = subprocess.run(
            [
                gxx, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                str(cpp_p), "-o", str(bin_p),
            ],
            capture_output=True, text=True, timeout=60,
        )
        if cproc.returncode != 0:
            return False, f"g++ compile failed:\n{cproc.stderr}"
        env = dict(os.environ)
        env.setdefault("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1")
        env.setdefault("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        rproc = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True, timeout=45)
        if rproc.returncode != 0:
            return False, f"rc={rproc.returncode} stdout={rproc.stdout!r} stderr={rproc.stderr!r}"
        return True, rproc.stdout.strip()


# ============================================================================
# Live gfx1030 ISA Hard Gates (R5)
# ============================================================================

@dataclass
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    vgpr_spill: int
    sgpr_spill: int
    priv: int
    lds: int
    flat_all: int
    global_load_dwordx4: int
    global_store_dwordx4: int


def compile_gfx1030_isa(src_path: Path) -> Tuple[Dict[str, KernelIsaStats], str]:
    hipcc = Path("/opt/rocm/bin/hipcc")
    if not hipcc.exists():
        found = shutil.which("hipcc")
        if not found:
            return {}, "hipcc not found"
        hipcc = Path(found)

    with tempfile.TemporaryDirectory(prefix="r14a_isa_") as td:
        asm_p = Path(td) / "musa_sym_tp2.s"
        cmd = [
            str(hipcc), "-O3", "-std=c++20", "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP", "-D__HIP_PLATFORM_AMD__",
            f"-I{HIP_COMPAT_INC}", f"-I{GM_SRC}", f"-I{GM_INC}", f"-I{UPSTREAM_INC}",
            "-S", "--cuda-device-only", str(src_path), "-o", str(asm_p),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            return {}, f"hipcc failed rc={p.returncode}:\n{p.stderr}"
        txt = asm_p.read_text()

    meta: Dict[str, Dict[str, int]] = {}
    ym = re.search(r"amdhsa\.kernels:\s*\n(.*?)\namdhsa\.target:", txt, re.S)
    if ym:
        for blk in re.split(r"\n\s*-\s+\.", "\n" + ym.group(1))[1:]:
            blk = "." + blk
            nm = re.search(r"\.name:\s+(\S+)", blk)
            if not nm:
                continue
            def _g(k: str) -> int:
                mm = re.search(rf"\.{k}:\s+(\d+)", blk)
                return int(mm.group(1)) if mm else -1
            meta[nm.group(1)] = {
                "vgpr": _g("vgpr_count"),
                "sgpr": _g("sgpr_count"),
                "vgpr_spill": _g("vgpr_spill_count"),
                "sgpr_spill": _g("sgpr_spill_count"),
                "priv": _g("private_segment_fixed_size"),
                "lds": _g("group_segment_fixed_size"),
            }

    stats: Dict[str, KernelIsaStats] = {}
    for m in re.finditer(r"^(_Z\S+):\s*; @\1\n(.*?)(?=\n\.Lfunc_end\d+:)", txt, re.M | re.S):
        kname, body = m.group(1), m.group(2)
        md = meta.get(kname)
        if not md:
            continue
        stats[kname] = KernelIsaStats(
            name=kname,
            vgpr=md["vgpr"],
            sgpr=md["sgpr"],
            vgpr_spill=md["vgpr_spill"],
            sgpr_spill=md["sgpr_spill"],
            priv=md["priv"],
            lds=md["lds"],
            flat_all=len(re.findall(r"\bflat_(?:load|store)\w*", body)),
            global_load_dwordx4=len(re.findall(r"\bglobal_load_dwordx4\b", body)),
            global_store_dwordx4=len(re.findall(r"\bglobal_store_dwordx4\b", body)),
        )
    return stats, ""


# ============================================================================
# Clean Synthetic Fixture for Zero-FP + 14-Mutant Adversarial Kill Matrix (R6)
# ============================================================================

CLEAN_HPP = r"""
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
struct SymTp2CopyDsts8 {
    float* p[8];
};
struct SymTp2CopySrcs8 {
    const float* p[8];
};
bool sym_tp2_batched_copy_f32_ptrs(SymTp2CopyDsts8 dsts, SymTp2CopySrcs8 srcs,
                                   size_t n_floats, int count, void* stream) noexcept;
#endif
"""

CLEAN_HIP = r"""
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(256, 4)
sym_tp2_batched_copy_f32_ptrs_kernel(SymTp2CopyDsts8 dsts, SymTp2CopySrcs8 srcs,
                                     size_t n_floats) {
    const int op = int(blockIdx.y);
    float* __restrict__ dst = dsts.p[op];
    const float* __restrict__ src = srcs.p[op];
    const size_t tid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    const size_t stride = size_t(gridDim.x) * size_t(blockDim.x);
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u);
    if (aligned16) {
        const size_t n_vec4 = n_floats >> 2;
        float4* __restrict__ d4 = reinterpret_cast<float4*>(dst);
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src);
        for (size_t i = tid; i < n_vec4; i += stride) {
            d4[i] = s4[i];
        }
        const size_t tail_base = n_vec4 << 2;
        for (size_t i = tail_base + tid; i < n_floats; i += stride) {
            dst[i] = src[i];
        }
    } else {
        for (size_t i = tid; i < n_floats; i += stride) {
            dst[i] = src[i];
        }
    }
}

bool sym_tp2_batched_copy_f32_ptrs(SymTp2CopyDsts8 dsts, SymTp2CopySrcs8 srcs,
                                   size_t n_floats, int count, void* stream) noexcept {
    if (count < 1 || count > 8 || !stream) return false;
    for (int k = 0; k < count; ++k) {
        if (!dsts.p[k] || !srcs.p[k]) return false;
    }
    if (n_floats == 0) return true;
    const size_t n_vec4 = (n_floats + 3u) >> 2;
    unsigned ctas_per_op = unsigned((n_vec4 + 1023u) / 1024u);
    if (ctas_per_op < 1u) ctas_per_op = 1u;
    if (ctas_per_op > 32u) ctas_per_op = 32u;
    sym_tp2_batched_copy_f32_ptrs_kernel<<<dim3(ctas_per_op, unsigned(count)), 256u, 0,
                                           static_cast<cudaStream_t>(stream)>>>(
        dsts, srcs, n_floats);
    return true;
}
#endif
"""

CLEAN_SEAMS = r"""
#if defined(STRATA_USE_HIP)
bool sym_tp2_parse_rocm_mtp_batch_copy_env_value(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr, "[herd-sym-tp2] FATAL: invalid HERD_ROCM_MTP_BATCH_COPY='%s'\n", v);
    std::abort();
}

bool sym_tp2_rocm_mtp_batch_copy_enabled() noexcept {
    static const bool enabled =
        sym_tp2_parse_rocm_mtp_batch_copy_env_value(std::getenv("HERD_ROCM_MTP_BATCH_COPY"));
    return enabled;
}

struct SymTp2PinnedStage {
    float* emb[2] = {nullptr, nullptr};
    long long* at[2] = {nullptr, nullptr};
    size_t cap_rows = 0;
    size_t cap_embd = 0;
    bool ensure(size_t rows, size_t embd) {
        if (rows <= cap_rows && embd <= cap_embd && emb[0] && emb[1] && at[0] && at[1]) return true;
        void* p = nullptr;
        if (cudaHostAlloc(&p, rows * embd * sizeof(float), 0) != cudaSuccess) return false;
        return true;
    }
};
#endif

bool sym_tp2_run_rows_pair(Engine* e0, Engine* e1, const int* seqs, const int32_t* tokens, int n) {
    const size_t e_row = size_t(e0->n_embd_);
    std::vector<float> h_emb_fb;
    std::vector<long long> h_at_fb;
    float* emb_dst0 = nullptr;
    long long* at_dst0 = nullptr;
#if defined(STRATA_USE_HIP)
    static SymTp2PinnedStage pinned;
    const bool use_pinned = (n <= 16) && pinned.ensure(16, e_row);
    if (use_pinned) {
        sym_tp2_wait_hr_event(e0);
        sym_tp2_wait_hr_event(e1);
        emb_dst0 = pinned.emb[0];
        at_dst0 = pinned.at[0];
    } else {
        h_emb_fb.resize(size_t(n) * e_row);
        h_at_fb.resize(size_t(n) * 2u);
        emb_dst0 = h_emb_fb.data();
        at_dst0 = h_at_fb.data();
    }
#else
    h_emb_fb.resize(size_t(n) * e_row);
    h_at_fb.resize(size_t(n) * 2u);
    emb_dst0 = h_emb_fb.data();
    at_dst0 = h_at_fb.data();
#endif
    auto stage = [&](Engine* e, int rank) {
        const float* src_emb = use_pinned ? pinned.emb[rank] : h_emb_fb.data();
        const long long* src_at = use_pinned ? pinned.at[rank] : h_at_fb.data();
        cudaMemcpyAsync(e->cur_, src_emb, size_t(n) * e_row * sizeof(float), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(e->at_, src_at, size_t(n) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st);
        if (use_pinned) sym_tp2_record_hr_event(e);
    };
    stage(e0, 0);
    stage(e1, 1);
    return true;
}

bool sym_tp2_bgen_step_pair(Engine& e0, void* session) {
#if defined(STRATA_USE_HIP)
    auto commit_all = [&](Engine* eng) {
        const bool use_batch_copy = sym_tp2_rocm_mtp_batch_copy_enabled() && m <= 8;
        gm::SymTp2CopyDsts8 hn_dsts{};
        gm::SymTp2CopySrcs8 hn_srcs{};
        int n_hn = 0;
        gm::SymTp2CopyDsts8 st_dsts{};
        gm::SymTp2CopySrcs8 st_srcs{};
        int n_st = 0;
        for (int i = 0; i < m; ++i) {
            eng->hold(seqs[i]);
            if (kept_arr[i] == 1) {
                if (eng->rec_n_ > 0 && eng->step_snap_) {
                    if (use_batch_copy) {
                        st_dsts.p[n_st] = eng->state_;
                        st_srcs.p[n_st] = eng->step_snap_ + size_t(i) * eng->rec_n_;
                        ++n_st;
                    } else {
                        (void)cudaMemcpyAsync(eng->state_, eng->step_snap_ + size_t(i) * eng->rec_n_,
                                              eng->rec_n_ * sizeof(float), cudaMemcpyDeviceToDevice, st);
                    }
                }
                if (use_batch_copy) {
                    hn_dsts.p[n_hn] = eng->hn_;
                    hn_srcs.p[n_hn] = eng->r_ + size_t(2 * i) * dh;
                    ++n_hn;
                } else {
                    (void)cudaMemcpyAsync(eng->hn_, eng->r_ + size_t(2 * i) * dh,
                                          dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
                }
            } else if (eng_batch_blk40) {
                if (use_batch_copy) {
                    hn_dsts.p[n_hn] = eng->hn_;
                    hn_srcs.p[n_hn] = eng->r_ + size_t(2 * i + 1) * dh;
                    ++n_hn;
                } else {
                    (void)cudaMemcpyAsync(eng->hn_, eng->r_ + size_t(2 * i + 1) * dh,
                                          dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
                }
            } else {
                (void)cudaMemcpyAsync(eng->hn_ + dh, eng->r_ + size_t(2 * i) * dh,
                                      2u * dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
                eng->draft_rows(pair_toks, 1, 2);
            }
        }
        if (n_st > 0 && !gm::sym_tp2_batched_copy_f32_ptrs(st_dsts, st_srcs, eng->rec_n_, n_st, st)) {
            for (int k = 0; k < n_st; ++k) {
                (void)cudaMemcpyAsync(st_dsts.p[k], st_srcs.p[k], eng->rec_n_ * sizeof(float), cudaMemcpyDeviceToDevice, st);
            }
        }
        if (n_hn > 0 && !gm::sym_tp2_batched_copy_f32_ptrs(hn_dsts, hn_srcs, dh, n_hn, st)) {
            for (int k = 0; k < n_hn; ++k) {
                (void)cudaMemcpyAsync(hn_dsts.p[k], hn_srcs.p[k], dh * sizeof(float), cudaMemcpyDeviceToDevice, st);
            }
        }
    };
#endif
    return true;
}
"""


# ============================================================================
# Test Suite
# ============================================================================

class TestWaveR14AMtpBatchCopyAndPinned(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_src = SRC_HPP.read_text()
        cls.hip_src = SRC_HIP.read_text()
        cls.seams_src = SRC_SEAMS.read_text()

    def test_01_r1_api_descriptor_and_live_env_failclosed(self) -> None:
        """{R1}: HIP-only 8-slot copy descriptor, host API, MUSA isolation & 10-coord live g++ env probe."""
        findings = audit_r1_api_and_env(self.hpp_src, self.seams_src)
        self.assertEqual(
            findings,
            [],
            "R1 static contract violations:\n" + "\n".join(f"  - [{f.rule}] {f.detail}" for f in findings),
        )
        obs, errs = run_live_env_probe(self.seams_src)
        self.assertEqual(errs, [], f"R1 live env probe failed (obs={obs}):\n" + "\n".join(errs))
        self.assertEqual(len(obs), 10)

    def test_02_r2_batched_copy_kernel_and_host_contract(self) -> None:
        """{R1, R2}: 4-mode preprocess, 16B aligned float4 + scalar tail/fallback, 2D grid & host guards."""
        findings = audit_r2_batched_copy_kernel(self.hip_src)
        self.assertEqual(
            findings,
            [],
            "R2 kernel/host contract violations:\n" + "\n".join(f"  - [{f.rule}] {f.detail}" for f in findings),
        )

    def test_03_r3_seams_phase_b_batch_wiring_and_pinned_h2d(self) -> None:
        """{R1, R3}: Phase B batched hn_ + state_ D2D wiring & sym_tp2_run_rows_pair pinned H2D (n<=16)."""
        findings = audit_r3_seams_phase_b_and_pinned(self.seams_src)
        self.assertEqual(
            findings,
            [],
            "R3 seams wiring / pinned H2D violations:\n" + "\n".join(f"  - [{f.rule}] {f.detail}" for f in findings),
        )

    def test_04_r4_live_cpp20_256t_exec_and_cct_matrix(self) -> None:
        """{R1, R2, R4}: Live 256T ASan+UBSan execution across 18 Algorithm G CCT witnesses."""
        ok, msg = build_and_run_live_cpp20_cct(self.hpp_src, self.hip_src)
        self.assertTrue(ok, f"R4 live C++20 256T CCT execution failed:\n{msg}")

    def test_05_r5_live_gfx1030_isa_hard_gates(self) -> None:
        """{R1, R2, R5}: Live hipcc gfx1030 ISA gates (vg<=24, sp=0, priv=0, lds=0, flat=0, g4 load+store)."""
        stats, err = compile_gfx1030_isa(SRC_HIP)
        self.assertEqual(err, "", f"R5 hipcc compilation failed: {err}")
        ks = [st for nm, st in stats.items() if K_BATCH_COPY in nm]
        self.assertTrue(ks, f"R5: {K_BATCH_COPY} not found in gfx1030 ISA")
        failures: List[str] = []
        for st in ks:
            if st.vgpr > 24:
                failures.append(f"{st.name}: vgpr={st.vgpr} > 24")
            if st.vgpr_spill != 0 or st.sgpr_spill != 0:
                failures.append(f"{st.name}: spill={st.vgpr_spill}/{st.sgpr_spill} != 0")
            if st.priv != 0:
                failures.append(f"{st.name}: priv={st.priv} != 0")
            if st.lds != 0:
                failures.append(f"{st.name}: lds={st.lds} != 0")
            if st.flat_all != 0:
                failures.append(f"{st.name}: flat_all={st.flat_all} != 0")
            if st.global_load_dwordx4 < 1:
                failures.append(f"{st.name}: global_load_dwordx4={st.global_load_dwordx4} < 1")
            if st.global_store_dwordx4 < 1:
                failures.append(f"{st.name}: global_store_dwordx4={st.global_store_dwordx4} < 1")
        self.assertEqual(failures, [], "R5 gfx1030 ISA gate failures:\n" + "\n".join(failures))

    def test_06_r6_adversarial_14_mutant_kill_matrix(self) -> None:
        """{R1..R6}: 0 false positives on clean fixture + 14/14 mutant kills (10 static/env + 4 live 256T)."""
        # 1. Clean fixture MUST produce 0 findings across all auditors, env probe, and live 256T CCT!
        clean_f = (
            audit_r1_api_and_env(CLEAN_HPP, CLEAN_SEAMS)
            + audit_r2_batched_copy_kernel(CLEAN_HIP)
            + audit_r3_seams_phase_b_and_pinned(CLEAN_SEAMS)
        )
        self.assertEqual(clean_f, [], f"Clean fixture false positives: {clean_f}")
        obs, env_errs = run_live_env_probe(CLEAN_SEAMS)
        self.assertEqual(env_errs, [], f"Clean fixture env probe failed: {env_errs} ({obs})")
        live_ok, live_msg = build_and_run_live_cpp20_cct(CLEAN_HPP, CLEAN_HIP)
        self.assertTrue(live_ok, f"Clean fixture live 256T failed:\n{live_msg}")

        # 2. 10 static & live-env single-fault mutants (M01..M10)
        static_mutants: List[Tuple[str, str, Callable[[str], str], str]] = [
            (
                "M01_HPP_MUSA_LEAK",
                "hpp",
                lambda s: s.replace("#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)", "#if 1", 1),
                "R1_HPP_MUSA_LEAK",
            ),
            (
                "M02_HIP_KERNEL_MUSA_LEAK",
                "hip",
                lambda s: s.replace("#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)", "#if 1", 1),
                "R2_HIP_MUSA_LEAK",
            ),
            (
                "M03_ENV_DROP_ABORT",
                "seams_env",
                lambda s: s.replace("std::abort();", "return false;", 1),
                "ENV_SIGABRT",
            ),
            (
                "M04_ENV_ACCEPT_INVALID_2",
                "seams_env",
                lambda s: s.replace("if (v[0] == '1' && v[1] == '\\0') return true;",
                                    "if ((v[0] == '1' || v[0] == '2') && v[1] == '\\0') return true;", 1),
                "ENV_SIGABRT",
            ),
            (
                "M05_PHASE_B_UNCONDITIONAL_MEMCPY",
                "seams",
                lambda s: s.replace(
                    "if (use_batch_copy) {\n                    hn_dsts.p[n_hn] = eng->hn_;\n                    hn_srcs.p[n_hn] = eng->r_ + size_t(2 * i + 1) * dh;\n                    ++n_hn;\n                } else {\n                    (void)cudaMemcpyAsync(eng->hn_, eng->r_ + size_t(2 * i + 1) * dh,\n                                          dh * sizeof(float), cudaMemcpyDeviceToDevice, st);\n                }",
                    "(void)cudaMemcpyAsync(eng->hn_, eng->r_ + size_t(2 * i + 1) * dh, dh * sizeof(float), cudaMemcpyDeviceToDevice, st);",
                    1,
                ),
                "R3_PHASE_B_UNGUARDED_MEMCPY_HIT",
            ),
            (
                "M06_PHASE_B_DROP_STATE_ROLLBACK",
                "seams",
                lambda s: s.replace(
                    "if (n_st > 0 && !gm::sym_tp2_batched_copy_f32_ptrs(st_dsts, st_srcs, eng->rec_n_, n_st, st)) {",
                    "if (false) {",
                    1,
                ),
                "R3_PHASE_B_STATE_NOT_BATCHED",
            ),
            (
                "M07_PHASE_B_DROP_FALLBACK_DRAFT_ROWS",
                "seams",
                lambda s: s.replace("eng->draft_rows(pair_toks, 1, 2);", "/* dropped fallback */", 1),
                "R3_PHASE_B_FALLBACK_DRAFT_ROWS_LOST",
            ),
            (
                "M08_PINNED_DROP_WAIT_EVENT",
                "seams",
                lambda s: s.replace("sym_tp2_wait_hr_event(e0);\n        sym_tp2_wait_hr_event(e1);", "/* race! */", 1),
                "R3_RUN_ROWS_NO_EVENT_WAIT",
            ),
            (
                "M09_PINNED_DROP_RECORD_EVENT",
                "seams",
                lambda s: s.replace("if (use_pinned) sym_tp2_record_hr_event(e);", "/* race! */", 1),
                "R3_RUN_ROWS_NO_EVENT_RECORD",
            ),
            (
                "M10_PINNED_NO_FALLBACK_VEC",
                "seams",
                lambda s: s.replace("std::vector<float> h_emb_fb;", "float* h_emb_fb = nullptr;", 1),
                "R3_RUN_ROWS_NO_FALLBACK_VEC",
            ),
        ]

        for mname, target, mfn, expected_rule in static_mutants:
            with self.subTest(mutant=mname):
                if target == "hpp":
                    mut = mfn(CLEAN_HPP)
                    self.assertNotEqual(mut, CLEAN_HPP, f"{mname}: no-op mutation")
                    rules = {f.rule for f in audit_r1_api_and_env(mut, CLEAN_SEAMS)}
                    self.assertIn(expected_rule, rules, f"{mname}: expected {expected_rule}, got {rules}")
                elif target == "hip":
                    mut = mfn(CLEAN_HIP)
                    self.assertNotEqual(mut, CLEAN_HIP, f"{mname}: no-op mutation")
                    rules = {f.rule for f in audit_r2_batched_copy_kernel(mut)}
                    self.assertIn(expected_rule, rules, f"{mname}: expected {expected_rule}, got {rules}")
                elif target == "seams":
                    mut = mfn(CLEAN_SEAMS)
                    self.assertNotEqual(mut, CLEAN_SEAMS, f"{mname}: no-op mutation")
                    rules = {f.rule for f in audit_r3_seams_phase_b_and_pinned(mut)}
                    self.assertIn(expected_rule, rules, f"{mname}: expected {expected_rule}, got {rules}")
                elif target == "seams_env":
                    mut = mfn(CLEAN_SEAMS)
                    self.assertNotEqual(mut, CLEAN_SEAMS, f"{mname}: no-op mutation")
                    _, errs = run_live_env_probe(mut)
                    self.assertTrue(errs, f"{mname}: live env probe failed to kill mutant!")

        # 3. 4 LIVE 256T ASan+UBSan runtime mutants (M11..M14) — all compile cleanly and die at runtime!
        live_mutants: List[Tuple[str, Callable[[str], str], Tuple[str, ...]]] = [
            (
                "M11_LIVE_DROP_TAIL_SCALAR",
                lambda s: s.replace(
                    "for (size_t i = tail_base + tid; i < n_floats; i += stride) {\n            dst[i] = src[i];\n        }",
                    "/* dropped tail copy */",
                    1,
                ),
                ("bit mismatch",),
            ),
            (
                "M12_LIVE_DROP_ALIGN16_GUARD",
                lambda s: s.replace("if (aligned16)", "if (true)", 1),
                ("misaligned",),
            ),
            (
                "M13_LIVE_DROP_NULLPTR_CHECK",
                lambda s: s.replace("if (!dsts.p[k] || !srcs.p[k]) return false;", "/* dropped null guard */", 1),
                ("neg_null", "null pointer", "segv"),
            ),
            (
                "M14_LIVE_HARDCODE_1CTA_FOR_LARGE",
                lambda s: s.replace("unsigned ctas_per_op = unsigned((n_vec4 + 1023u) / 1024u);",
                                    "unsigned ctas_per_op = 1u;", 1),
                ("large_16mib_grid",),
            ),
        ]
        for mname, mfn, expected_tokens in live_mutants:
            with self.subTest(mutant=mname):
                ok, msg = build_and_run_live_cpp20_cct(CLEAN_HPP, CLEAN_HIP, mutate_fn=mfn)
                self.assertFalse(ok, f"{mname}: live 256T CCT failed to kill runtime mutant! msg={msg}")
                self.assertNotIn("g++ compile failed", msg, f"{mname}: mutant failed at compile instead of runtime:\n{msg}")
                low = msg.lower()
                self.assertTrue(
                    any(tok in low for tok in expected_tokens),
                    f"{mname}: killed for unexpected reason (expected any of {expected_tokens}):\n{msg}",
                )


if __name__ == "__main__":
    unittest.main()
