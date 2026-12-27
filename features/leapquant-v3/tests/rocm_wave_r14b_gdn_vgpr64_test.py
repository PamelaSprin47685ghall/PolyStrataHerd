#!/usr/bin/env python3
"""
Wave R14-B Adversarial Acceptance, 512-Thread 0-ULP Oracle & Live gfx1030 ISA Suite
===================================================================================
Target:
  - features/leapquant-v3/src/gdn_leap.hip
    (Raw-FP16 32-CTA x 512T GDN kernels eliminating the ROCm LLVM 71..83 VGPR cliff ->
     <=64 VGPR for 2 CTA/CU RDNA2 occupancy, 0 spill, 0 LMEM, 0 flat, 0-ULP exact,
     and 0 MUSA/CUDA regression).

Compressed Ordered Requirements (N = 5, precedence preserved):
  1. R1_4MODE_PREPROC_MUSA_ISOLATION_AND_PURE_DATA_BARRIERS
       - Strict 4-mode `#if/#elif/#else/#endif` balance across
         {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, CUDA_DEVICE}.
       - Zero AMDGCN `"+v"` / `"=v"` / `__builtin_amdgcn_*` leakage into
         MUSA_DEVICE, CUDA_DEVICE, or HIP_CXX_HOST; zero MUSA `"+R"` / `musa_math`
         leakage into HIP_DEVICE.
       - MUSA zero-regression redline: preserve `raw_fp16_dot8_decay` `"+R"(dc)`,
         `raw_fp16_update8_dotq` 4x `"+R"(out_w.{x,y,z,w})`, and `musa_body`
         16x `"+R"(s0..s3)` + `FIXED_ROWS==0` `"+R"(t)`.
       - HIP pure data-dependency barrier redline inside `raw_fp16_dot8_decay` and
         `raw_fp16_update8_dotq`: every `asm volatile` MUST use an empty instruction
         template `""` (0-ULP semantic identity) and MUST NOT carry a `"memory"` clobber.
         `raw_fp16_update8_dotq` MUST preserve:
           (a) R9-D entry barrier on `w.{x,y,z,w}` before first `__half22float2`,
           (b) R14-B mid-chunk retirement barrier between `w.y` pack and `k4[1]/q4[1]`
               binding at least `out_w.x`, `out_w.y`, `o_acc`,
           (c) R14-B tail retirement barrier after `w.w` pack before `return out_w`
               binding at least `out_w.z`, `out_w.w`, `o_acc`.

  2. R2_ARITHMETIC_STRUCTURAL_AND_LAUNCH_BOUNDS_INTEGRITY
       - Anti-cheat redline under HIP_DEVICE:
           * `raw_fp16_dot8_decay`: 128-bit `float4` `k4[0]`/`k4[1]`, 4x `__half22float2`,
             8x `* dc`, 7x `fmaf`, 0 local arrays, 0 bare `rcpf`.
           * `raw_fp16_update8_dotq`: 128-bit `float4` `k4[0..1]`/`q4[0..1]`, 4x `__half22float2`,
             8x `* dc`, 16x `fmaf`, 4x `__floats2half2_rn` (no `_rz` downgrade), 0 local arrays,
             0 bare `rcpf`.
           * `leap_q4_gdn_raw_fp16_head32_512_musa_body`: 4x named `uint4 s0..s3`, 0 local arrays,
             4x `raw_fp16_dot8_decay` + 4x `raw_fp16_update8_dotq`; `dev_sigmoid` free of `rcpf`.
           * All 3 HIP-reachable 512T GDN Raw-FP16 `__global__` kernels (`head32_512`, `seqs4`,
             `seqs8`) MUST retain `__launch_bounds__(512, 2)`.
           * `leap_q4_gdn_raw_fp16_state_only_rN` MUST retain all 4 `FIXED_ROWS` 1..4 dispatches.

  3. R3_LIVE_CPP20_512T_ASAN_UBSAN_0ULP_ORACLE
       - Extracts REAL `HIP_DEVICE` functions (`dev_sigmoid`, `dev_output_gate`,
         `musa_fold_sum128_lane`, `leap_snap_hit`, `leap_snap_off`, `raw_fp16_dot8_decay`,
         `raw_fp16_update8_dotq`, `leap_q4_gdn_raw_fp16_head32_512_musa_body`) from
         `gdn_leap.hip`, validates every AMDGCN inline-asm empty template & writable lvalue
         operand at compile time, compiles with `g++ -std=c++20 -O2 -ffp-contract=off -pthread
         -fsanitize=address,undefined`, and runs:
           * Part A: 8 adversarial micro-kernel 0-ULP witnesses (normal, subnormal/-0.0,
             ties-to-even, FMA-vs-nonFMA cancellation trap, FP16 overflow-to-Inf,
             forget `dc=0` & identity `dc=1,delta=0`, chained 4-chunk `o_acc`, neg decay).
           * Part B: 16 true 512-thread (`std::barrier(512)` + 16x Wave32 `std::barrier(32)`)
             Algorithm G CCT witnesses across `{INLINE_L2_QK, EXACT_SQRT, WRITE_Q8,
             FIXED_ROWS(0..4), output_sigmoid, k_heads(8,16,6), rows(1..5), snaps(0,1,5,15),
             z_stride, dirty qNaN SMEM, 64B canary guards}` verifying bit-exact 0-ULP parity on
             `out`, `state_fp16`, `snap_state`, `LeapQ8Block`, and `FIXED_ROWS==1..4` vs `0`.

  4. R4_LIVE_GFX1030_ISA_VGPR64_FULL_MATRIX
       - Real `/opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1030 -S --cuda-device-only`
         on `gdn_leap.hip` with order-independent YAML kernel block parsing cross-checked against
         `.amdhsa_*` assembly directives.
       - Hard table-driven gates on ALL 18 HIP-reachable 512T GDN Raw-FP16 instantiations
         (`WRITE_PH128=false` across `head32_512{FIXED=0..4, USE_SEQS=0..1, INLINE=0..1, WQ8=0..1}`,
         `seqs4{WQ8=0..1, INLINE=0..1}`, `seqs8{WQ8=0..1, INLINE=0..1}`):
           * `1 <= vgpr_count <= 64` (RDNA2 512T 2 CTA/CU cliff!)
           * `vgpr_spill_count == 0`, `sgpr_spill_count == 0`, `private_segment_fixed_size == 0`
           * `group_segment_fixed_size <= 2112`, `max_flat_workgroup_size == 512`
           * `flat_all == 0`, `global_load_dwordx4 >= 4`, `global_store_dwordx4 >= 4`
           * `24 <= ds_read_b128 <= 32`, `ds_swizzle_b32 >= 8`
           * `v_rcp_f32 <= v_div_fixup_f32` (ISA-level zero-bare-rcp redline)
           * Exact `(INLINE_L2_QK, EXACT_SQRT)` `v_sqrt_f32` / `v_rsq_f32` contract.
       - Companion non-regression guard on all 6 `WRITE_PH128=true` instantiations
         (`vspill == 0, sspill == 0, priv == 0, lds <= 2112, maxwg == 512, flat == 0, vrcp <= vdiv`).

  5. R5_ADVERSARIAL_18_MUTANT_KILL_MATRIX
       - 0 false positives on clean static + clean live 512T fixtures;
       - 18/18 single-fault mutants killed with exact rule prefix:
           * 11 static contract mutants (R1/R2),
           * 4 live 512-thread C++20 ASan+UBSan runtime mutants (R3),
           * 3 live `/opt/rocm/bin/hipcc` gfx1030 ISA mutants (R4).

Algorithm G Coordinates:
  build_mode(4) x kernel_family(3) x use_seqs(2) x inline_l2_qk(2) x exact_sqrt(2) x
  write_q8(2) x fixed_rows(5) x output_sigmoid(2) x k_heads(3) x rows(5) x snaps(4) x
  input_dist(8).

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/leapquant-v3/tests/rocm_wave_r14b_gdn_vgpr64_test.py -v
"""

from __future__ import annotations

import concurrent.futures
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[3]
LQ_SRC = REPO_ROOT / "features" / "leapquant-v3" / "src"
LQ_INC = REPO_ROOT / "features" / "leapquant-v3" / "include"
KV_INC = REPO_ROOT / "features" / "kv-runtime" / "include"
CORE_INC = REPO_ROOT / "features" / "core" / "include"
MUSA_INC = REPO_ROOT / "features" / "musa-compat" / "include"
UP_ENG = REPO_ROOT / "third_party" / "upstream" / "engine"
HIP_COMPAT = UP_ENG / "include" / "strata" / "hip_compat"

SRC_GDN_HIP = LQ_SRC / "gdn_leap.hip"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_4MODE_PREPROC_MUSA_ISOLATION_AND_PURE_DATA_BARRIERS",
    "R2_ARITHMETIC_STRUCTURAL_AND_LAUNCH_BOUNDS_INTEGRITY",
    "R3_LIVE_CPP20_512T_ASAN_UBSAN_0ULP_ORACLE",
    "R4_LIVE_GFX1030_ISA_VGPR64_FULL_MATRIX",
    "R5_ADVERSARIAL_18_MUTANT_KILL_MATRIX",
)

MEANINGFUL_SUBSETS: Tuple[Tuple[str, ...], ...] = (
    ("R1_4MODE_PREPROC_MUSA_ISOLATION_AND_PURE_DATA_BARRIERS",),
    (
        "R1_4MODE_PREPROC_MUSA_ISOLATION_AND_PURE_DATA_BARRIERS",
        "R2_ARITHMETIC_STRUCTURAL_AND_LAUNCH_BOUNDS_INTEGRITY",
    ),
    (
        "R1_4MODE_PREPROC_MUSA_ISOLATION_AND_PURE_DATA_BARRIERS",
        "R2_ARITHMETIC_STRUCTURAL_AND_LAUNCH_BOUNDS_INTEGRITY",
        "R3_LIVE_CPP20_512T_ASAN_UBSAN_0ULP_ORACLE",
    ),
    (
        "R1_4MODE_PREPROC_MUSA_ISOLATION_AND_PURE_DATA_BARRIERS",
        "R2_ARITHMETIC_STRUCTURAL_AND_LAUNCH_BOUNDS_INTEGRITY",
        "R4_LIVE_GFX1030_ISA_VGPR64_FULL_MATRIX",
    ),
    ORDERED_REQS,
)

# Algorithm G build-mode axis coordinates.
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
        "__CUDACC__": 1,
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
        "STRATA_ENABLE_MUSA": 1,
    },
    "CUDA_DEVICE": {
        "__CUDACC__": 1,
        "__CUDA_ARCH__": 860,
        "HERD_LEAP_CUDA": 1,
    },
}


@dataclass(frozen=True)
class Finding:
    rule: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.rule}] {self.detail}"


@dataclass(frozen=True)
class AsmStmt:
    raw: str
    template: str
    outputs: str
    inputs: str
    clobbers: str
    pos: int


@dataclass(frozen=True)
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    vgpr_spill: int
    sgpr_spill: int
    lds: int
    priv: int
    max_wg: int
    amdhsa_next_free_vgpr: int
    amdhsa_lds: int
    amdhsa_priv: int
    flat_all: int
    global_load_dwordx4: int
    global_store_dwordx4: int
    ds_read_b128: int
    ds_swizzle_b32: int
    v_sqrt_f32: int
    v_rsq_f32: int
    v_rcp_f32: int
    v_div_fixup_f32: int


@dataclass(frozen=True)
class IsaGateSpec:
    """Algorithm G coordinate row for one gfx1030 Raw-FP16 512T GDN kernel instantiation."""
    label: str
    symbol_substr: str
    tag: str
    inline_l2_qk: bool
    exact_sqrt: bool
    write_q8: bool
    write_ph128: bool
    hip_reachable: bool
    max_vgpr: Optional[int]  # 64 for all HIP-reachable 512T kernels; None for unreachable PH128


# Full 18 HIP-reachable + 6 companion WRITE_PH128=true Raw-FP16 512T kernel matrix.
ISA_KERNEL_TABLE: Tuple[IsaGateSpec, ...] = (
    # ---- head32_512 single-seq (USE_SEQS=0), WRITE_PH128=false ----
    IsaGateSpec("head32<S0,L0,Q0,F0,P0>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb0ELb0ELb0ELi0ELb0ELb0ELb0ELb0EE", False, False, False, False, True, 64),
    IsaGateSpec("head32<S0,L0,Q1,F0,P0>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb0ELb0ELb1ELi0ELb0ELb0ELb0ELb0EE", False, False, True,  False, True, 64),
    IsaGateSpec("head32<S0,L1,Q0,F0,P0>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb0ELb1ELb0ELi0ELb0ELb0ELb0ELb0EE", True,  False, False, False, True, 64),
    IsaGateSpec("head32<S0,L1,Q1,F0,P0>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb0ELb1ELb1ELi0ELb0ELb0ELb0ELb0EE", True,  False, True,  False, True, 64),
    IsaGateSpec("head32<S0,L1,Q0,F1,P0>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb0ELb1ELb0ELi1ELb0ELb0ELb0ELb0EE", True,  False, False, False, True, 64),
    IsaGateSpec("head32<S0,L1,Q0,F2,P0>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb0ELb1ELb0ELi2ELb0ELb0ELb0ELb0EE", True,  False, False, False, True, 64),
    IsaGateSpec("head32<S0,L1,Q0,F3,P0>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb0ELb1ELb0ELi3ELb0ELb0ELb0ELb0EE", True,  False, False, False, True, 64),
    IsaGateSpec("head32<S0,L1,Q0,F4,P0>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb0ELb1ELb0ELi4ELb0ELb0ELb0ELb0EE", True,  False, False, False, True, 64),
    # ---- head32_512 multi-seq fallback (USE_SEQS=1, seqs>8), WRITE_PH128=false ----
    IsaGateSpec("head32<S1,L0,Q0,F0,P0>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb1ELb0ELb0ELi0ELb0ELb0ELb0ELb0EE", False, False, False, False, True, 64),
    IsaGateSpec("head32<S1,L0,Q1,F0,P0>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb1ELb0ELb1ELi0ELb0ELb0ELb0ELb0EE", False, False, True,  False, True, 64),
    # ---- seqs4 (1..4 seqs), WRITE_PH128=false ----
    IsaGateSpec("seqs4<Q0,L0,P0>", "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel", "ILb0ELb0ELb0ELi0ELb0ELb0EE", False, False, False, False, True, 64),
    IsaGateSpec("seqs4<Q1,L0,P0>", "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel", "ILb1ELb0ELb0ELi0ELb0ELb0EE", False, False, True,  False, True, 64),
    IsaGateSpec("seqs4<Q0,L1,P0>", "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel", "ILb0ELb1ELb0ELi0ELb0ELb0EE", True,  True,  False, False, True, 64),
    IsaGateSpec("seqs4<Q1,L1,P0>", "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel", "ILb1ELb1ELb0ELi0ELb0ELb0EE", True,  True,  True,  False, True, 60),
    # ---- seqs8 (5..8 seqs / O-07 B=8), WRITE_PH128=false ----
    IsaGateSpec("seqs8<Q0,L0>", "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel", "ILb0ELb0ELb0ELb0ELb0EE", False, False, False, False, True, 64),
    IsaGateSpec("seqs8<Q1,L0>", "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel", "ILb1ELb0ELb0ELb0ELb0EE", False, False, True,  False, True, 64),
    IsaGateSpec("seqs8<Q0,L1>", "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel", "ILb0ELb0ELb1ELb0ELb0EE", True,  False, False, False, True, 64),
    IsaGateSpec("seqs8<Q1,L1>", "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel", "ILb1ELb0ELb1ELb0ELb0EE", True,  False, True,  False, True, 60),
    # ---- Companion WRITE_PH128=true instantiations (seams_qwen4 sets use_ph128=false on HIP) ----
    IsaGateSpec("head32<S0,L1,Q0,F0,P1>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb0ELb1ELb0ELi0ELb1ELb0ELb0ELb0EE", True, False, False, True, False, None),
    IsaGateSpec("head32<S0,L1,Q0,F1,P1>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb0ELb1ELb0ELi1ELb1ELb0ELb0ELb0EE", True, False, False, True, False, None),
    IsaGateSpec("head32<S0,L1,Q0,F2,P1>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb0ELb1ELb0ELi2ELb1ELb0ELb0ELb0EE", True, False, False, True, False, None),
    IsaGateSpec("head32<S0,L1,Q0,F3,P1>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb0ELb1ELb0ELi3ELb1ELb0ELb0ELb0EE", True, False, False, True, False, None),
    IsaGateSpec("head32<S0,L1,Q0,F4,P1>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb0ELb1ELb0ELi4ELb1ELb0ELb0ELb0EE", True, False, False, True, False, None),
    IsaGateSpec("seqs4<Q0,L1,P1>",        "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel", "ILb0ELb1ELb1ELi0ELb0ELb0EE",       True, True,  False, True, False, None),
)


# =============================================================================
# 1. Comment-Safe C++ / Preprocessor / Function / Inline-Asm Parsers
# =============================================================================

def strip_comments(src: str, *, blank_strings: bool = False) -> str:
    """Strip // and /* */ comments while preserving newlines and string safety."""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and i + 1 < n and src[i + 1] == "*":
            out.append("  ")
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
        elif ch in ('"', "'"):
            q = ch
            out.append(" " if blank_strings else ch)
            i += 1
            while i < n and src[i] != q:
                if src[i] == "\\" and i + 1 < n:
                    out.append("  " if blank_strings else src[i : i + 2])
                    i += 2
                else:
                    out.append("\n" if src[i] == "\n" else (" " if blank_strings else src[i]))
                    i += 1
            if i < n:
                out.append(" " if blank_strings else src[i])
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    s = strip_comments(expr).strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in macros else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, s)
    s = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(macros.get(m.group(1), 0)), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_view(src: str, macros: Dict[str, int]) -> Tuple[str, List[str]]:
    """Evaluate #if/#ifdef/#ifndef/#elif/#else/#endif keeping only active lines."""
    lines = src.splitlines(keepends=True)
    # Stack frames: [parent_active, any_branch_taken, current_active, seen_else]
    stack: List[List[bool]] = []
    out: List[str] = []
    errors: List[str] = []
    idx = 0
    while idx < len(lines):
        raw_line = lines[idx]
        line = raw_line
        while line.rstrip("\r\n").endswith("\\") and idx + 1 < len(lines):
            idx += 1
            line = line.rstrip("\r\n")[:-1] + " " + lines[idx]
        idx += 1

        m = re.match(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", line)
        if not m:
            active = all(frame[2] for frame in stack)
            out.append(line if active else "\n")
            continue

        kw = m.group(1)
        arg = m.group(2).strip()
        if kw == "if":
            parent = all(frame[2] for frame in stack)
            cond = parent and _eval_pp_expr(arg, macros)
            stack.append([parent, cond, cond, False])
        elif kw == "ifdef":
            parent = all(frame[2] for frame in stack)
            name = arg.split()[0] if arg else ""
            cond = parent and (name in macros)
            stack.append([parent, cond, cond, False])
        elif kw == "ifndef":
            parent = all(frame[2] for frame in stack)
            name = arg.split()[0] if arg else ""
            cond = parent and (name not in macros)
            stack.append([parent, cond, cond, False])
        elif kw == "elif":
            if not stack or stack[-1][3]:
                errors.append(f"line {idx}: stray #elif")
            else:
                parent, taken, _, _ = stack[-1]
                cond = parent and (not taken) and _eval_pp_expr(arg, macros)
                stack[-1][1] = taken or cond
                stack[-1][2] = cond
        elif kw == "else":
            if not stack or stack[-1][3]:
                errors.append(f"line {idx}: stray #else")
            else:
                parent, taken, _, _ = stack[-1]
                cond = parent and (not taken)
                stack[-1][1] = True
                stack[-1][2] = cond
                stack[-1][3] = True
        elif kw == "endif":
            if not stack:
                errors.append(f"line {idx}: stray #endif")
            else:
                stack.pop()
        out.append("\n")

    if stack:
        errors.append(f"unclosed #if blocks: depth={len(stack)}")
    return "".join(out), errors


def find_matching_brace(src: str, open_pos: int) -> int:
    depth = 0
    i, n = open_pos, len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n and src[i] != q:
                i += 2 if (src[i] == "\\" and i + 1 < n) else 1
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_def(src: str, fn_name: str, *, include_template: bool = True) -> Optional[str]:
    """Extract full C++/HIP function definition (including optional template<...> header)."""
    clean = strip_comments(src)
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(clean):
        # Verify it's a definition, not a call site: scan to matching ')' then '{'
        pos = m.end() - 1
        depth = 0
        end_paren = -1
        for i in range(pos, len(clean)):
            if clean[i] == "(":
                depth += 1
            elif clean[i] == ")":
                depth -= 1
                if depth == 0:
                    end_paren = i
                    break
        if end_paren < 0:
            continue
        # Skip trailing qualifiers (const, noexcept, -> ret) up to '{' or ';'
        j = end_paren + 1
        while j < len(clean) and clean[j] not in "{;":
            j += 1
        if j >= len(clean) or clean[j] != "{":
            continue
        close_brace = find_matching_brace(clean, j)
        if close_brace < 0:
            continue
        # Walk backwards to start of declaration (previous ';' or '}' or start of file)
        start = m.start()
        while start > 0 and clean[start - 1] not in ";{}":
            start -= 1
        # Exclude stray preprocessor directives at leading boundary
        chunk = clean[start : close_brace + 1].lstrip()
        if not include_template:
            chunk = re.sub(r"^template\s*<[^>]*>\s*", "", chunk, flags=re.S)
        # Skip accidental `if (...)` false matches
        header = chunk.split("{", 1)[0]
        if re.search(r"\b(if|for|while|switch|return)\b", header.split(fn_name, 1)[0]):
            continue
        return chunk
    return None


def parse_asm_statements(fn_code: str) -> List[AsmStmt]:
    """Parse all `asm [volatile] (template [: out [: in [: clob]]]);` statements."""
    stmts: List[AsmStmt] = []
    pat = re.compile(r"\b(?:__asm__|asm)\s+(?:volatile\s*)?\(")
    for m in pat.finditer(fn_code):
        i = m.end()
        depth = 1
        in_str: Optional[str] = None
        while i < len(fn_code) and depth > 0:
            ch = fn_code[i]
            if in_str is not None:
                if ch == "\\" and i + 1 < len(fn_code):
                    i += 2
                    continue
                if ch == in_str:
                    in_str = None
            else:
                if ch in ('"', "'"):
                    in_str = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
            i += 1
        if depth != 0:
            continue
        inner = fn_code[m.end() : i - 1]
        # Split top-level ':' outside strings and parens
        parts: List[str] = []
        buf: List[str] = []
        pdepth = 0
        squote: Optional[str] = None
        k = 0
        while k < len(inner):
            ch = inner[k]
            if squote is not None:
                buf.append(ch)
                if ch == "\\" and k + 1 < len(inner):
                    buf.append(inner[k + 1])
                    k += 2
                    continue
                if ch == squote:
                    squote = None
                k += 1
                continue
            if ch in ('"', "'"):
                squote = ch
                buf.append(ch)
            elif ch == "(":
                pdepth += 1
                buf.append(ch)
            elif ch == ")":
                pdepth -= 1
                buf.append(ch)
            elif ch == ":" and pdepth == 0:
                parts.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
            k += 1
        parts.append("".join(buf).strip())
        while len(parts) < 4:
            parts.append("")
        # Normalize string literal template
        tpl_raw = parts[0]
        tpl_joined = "".join(re.findall(r'"((?:\\.|[^"\\])*)"', tpl_raw))
        stmts.append(
            AsmStmt(
                raw=fn_code[m.start() : i],
                template=tpl_joined,
                outputs=parts[1],
                inputs=parts[2],
                clobbers=parts[3],
                pos=m.start(),
            )
        )
    return stmts


def asm_v_operands(stmt: AsmStmt) -> List[str]:
    """Return operand expressions bound with AMDGCN `+v` constraint in an AsmStmt."""
    return [m.group(1).strip() for m in re.finditer(r'"\+v"\s*\(([^)]+)\)', stmt.outputs)]


def asm_amdgcn_operands(stmt: AsmStmt) -> List[str]:
    """Return operand expressions bound with AMDGCN `+v` or `+s` register constraints."""
    return [m.group(1).strip() for m in re.finditer(r'"\+[vs]"\s*\(([^)]+)\)', stmt.outputs)]


def asm_r_operands(stmt: AsmStmt) -> List[str]:
    """Return operand expressions bound with MUSA `+R` constraint in an AsmStmt."""
    return [m.group(1).strip() for m in re.finditer(r'"\+R"\s*\(([^)]+)\)', stmt.outputs)]


# =============================================================================
# 2. R1 & R2 Static Contract Auditors (4-Mode Preprocessor + Structural)
# =============================================================================

def audit_r1_4mode_and_barriers(gdn_hip_src: str) -> List[Finding]:
    findings: List[Finding] = []
    views: Dict[str, str] = {}
    for mode, macros in MODES.items():
        view, errs = preprocess_view(gdn_hip_src, macros)
        if errs:
            findings.append(Finding("R1_PP_UNBALANCED", f"{mode}: {'; '.join(errs[:5])}"))
        views[mode] = view

    # Cross-platform isolation: zero AMDGCN `+v`/`=v`/`__builtin_amdgcn_` outside HIP_DEVICE
    for non_hip_mode in ("MUSA_DEVICE", "CUDA_DEVICE", "HIP_CXX_HOST"):
        v = views[non_hip_mode]
        for fn in ("raw_fp16_dot8_decay", "raw_fp16_update8_dotq", "leap_q4_gdn_raw_fp16_head32_512_musa_body"):
            fn_code = extract_function_def(v, fn)
            if fn_code is None:
                if non_hip_mode == "MUSA_DEVICE":
                    findings.append(Finding("R1_MUSA_FN_MISSING", f"{non_hip_mode}: missing {fn}"))
                continue
            if re.search(r'"[+=]?[vs]"\s*\(|__builtin_amdgcn_', fn_code):
                findings.append(
                    Finding(
                        "R1_AMDGCN_LEAK_OUTSIDE_HIP_DEV",
                        f"{non_hip_mode}: {fn} leaked AMDGCN constraint or builtin",
                    )
                )

    # Zero MUSA `+R` or `musa_math` leakage into HIP_DEVICE
    hip_v = views["HIP_DEVICE"]
    hip_dot = extract_function_def(hip_v, "raw_fp16_dot8_decay")
    hip_upd = extract_function_def(hip_v, "raw_fp16_update8_dotq")
    hip_body = extract_function_def(hip_v, "leap_q4_gdn_raw_fp16_head32_512_musa_body")
    for fn_name, fn_code in (
        ("raw_fp16_dot8_decay", hip_dot),
        ("raw_fp16_update8_dotq", hip_upd),
        ("leap_q4_gdn_raw_fp16_head32_512_musa_body", hip_body),
    ):
        if fn_code is None:
            findings.append(Finding("R1_HIP_FN_MISSING", f"HIP_DEVICE: missing {fn_name}"))
            continue
        if re.search(r'"[+=]?R"\s*\(|musa_math::', fn_code):
            findings.append(Finding("R1_MUSA_LEAK_INTO_HIP", f"HIP_DEVICE: {fn_name} leaked MUSA asm/math"))

    # MUSA zero-regression redline
    musa_v = views["MUSA_DEVICE"]
    m_dot = extract_function_def(musa_v, "raw_fp16_dot8_decay") or ""
    m_upd = extract_function_def(musa_v, "raw_fp16_update8_dotq") or ""
    m_body = extract_function_def(musa_v, "leap_q4_gdn_raw_fp16_head32_512_musa_body") or ""

    m_dot_r = [op for st in parse_asm_statements(m_dot) for op in asm_r_operands(st)]
    if "dc" not in m_dot_r:
        findings.append(Finding("R1_MUSA_DOT_R_REGRESSION", "MUSA_DEVICE: raw_fp16_dot8_decay missing +R(dc)"))

    m_upd_r = {op for st in parse_asm_statements(m_upd) for op in asm_r_operands(st)}
    for req_op in ("out_w.x", "out_w.y", "out_w.z", "out_w.w"):
        if req_op not in m_upd_r:
            findings.append(
                Finding("R1_MUSA_UPD_R_REGRESSION", f"MUSA_DEVICE: raw_fp16_update8_dotq missing +R({req_op})")
            )

    m_body_r = {op for st in parse_asm_statements(m_body) for op in asm_r_operands(st)}
    for s_idx in range(4):
        for comp in ("x", "y", "z", "w"):
            op = f"s{s_idx}.{comp}"
            if op not in m_body_r:
                findings.append(
                    Finding("R1_MUSA_BODY_R_REGRESSION", f"MUSA_DEVICE: musa_body missing +R({op})")
                )
    if "t" not in m_body_r:
        findings.append(Finding("R1_MUSA_BODY_T_REGRESSION", "MUSA_DEVICE: musa_body missing +R(t)"))

    # HIP pure data-dependency barrier audit inside dot8_decay & update8_dotq
    if hip_dot is not None:
        dot_asms = parse_asm_statements(hip_dot)
        for st in dot_asms:
            if st.template != "":
                findings.append(
                    Finding("R1_HIP_NONEMPTY_ASM_TPL", f"dot8_decay has non-empty asm template: {st.template!r}")
                )
            if '"memory"' in st.clobbers:
                findings.append(Finding("R1_HIP_HELPER_MEM_CLOBBER", "dot8_decay asm must NOT carry memory clobber"))
        if not any("p" in asm_v_operands(st) for st in dot_asms):
            findings.append(Finding("R1_HIP_DOT_P_BARRIER_MISSING", "dot8_decay missing +v(p) barrier"))

    if hip_upd is not None:
        upd_asms = parse_asm_statements(hip_upd)
        for st in upd_asms:
            if st.template != "":
                findings.append(
                    Finding("R1_HIP_NONEMPTY_ASM_TPL", f"update8_dotq has non-empty asm template: {st.template!r}")
                )
            if '"memory"' in st.clobbers:
                findings.append(
                    Finding("R1_HIP_HELPER_MEM_CLOBBER", f"update8_dotq asm carries forbidden memory clobber: {st.raw}")
                )

        first_unpack = hip_upd.find("__half22float2")
        pos_out_y = hip_upd.find("out_w.y")
        pos_k4_1 = hip_upd.find("k4[1]")
        pos_out_w = hip_upd.find("out_w.w")
        pos_ret = hip_upd.rfind("return out_w")

        # (a) R9-D entry barrier before first __half22float2
        entry_ops = {op for st in upd_asms if st.pos < first_unpack for op in asm_v_operands(st)}
        if not {"w.x", "w.y", "w.z", "w.w"}.issubset(entry_ops):
            findings.append(
                Finding(
                    "R1_R9D_ENTRY_BARRIER_MISSING",
                    f"update8_dotq missing R9-D entry +v(w.x..w.w) before first unpack (found {sorted(entry_ops)})",
                )
            )

        # (b) R14-B mid-chunk barrier between out_w.y and k4[1]
        mid_ops = {
            op
            for st in upd_asms
            if pos_out_y != -1 and pos_k4_1 != -1 and pos_out_y < st.pos < pos_k4_1
            for op in asm_v_operands(st)
        }
        if not {"out_w.x", "out_w.y", "o_acc"}.issubset(mid_ops):
            findings.append(
                Finding(
                    "R1_R14B_MID_BARRIER_MISSING",
                    f"update8_dotq missing R14-B mid +v(out_w.x,out_w.y,o_acc) between out_w.y and k4[1] "
                    f"(found {sorted(mid_ops)})",
                )
            )

        # (c) R14-B tail barrier between out_w.w and return out_w
        tail_ops = {
            op
            for st in upd_asms
            if pos_out_w != -1 and pos_ret != -1 and pos_out_w < st.pos < pos_ret
            for op in asm_v_operands(st)
        }
        if not {"out_w.z", "out_w.w", "o_acc"}.issubset(tail_ops):
            findings.append(
                Finding(
                    "R1_R14B_TAIL_BARRIER_MISSING",
                    f"update8_dotq missing R14-B tail +v(out_w.z,out_w.w,o_acc) before return "
                    f"(found {sorted(tail_ops)})",
                )
            )

    return findings


def audit_r2_arithmetic_and_launch_bounds(gdn_hip_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_v, _ = preprocess_view(gdn_hip_src, MODES["HIP_DEVICE"])

    dot = extract_function_def(hip_v, "raw_fp16_dot8_decay")
    upd = extract_function_def(hip_v, "raw_fp16_update8_dotq")
    body = extract_function_def(hip_v, "leap_q4_gdn_raw_fp16_head32_512_musa_body")
    sig = extract_function_def(hip_v, "dev_sigmoid")
    host_rn = extract_function_def(hip_v, "leap_q4_gdn_raw_fp16_state_only_rN")

    if dot is None or upd is None or body is None:
        findings.append(Finding("R2_CORE_FN_MISSING", "missing dot8_decay / update8_dotq / musa_body in HIP_DEVICE"))
        return findings

    # Local-array (LMEM) ban in helpers & register-resident recurrence body (excluding __shared__)
    local_arr_re = re.compile(r"\b(?:float|uint4|uint32_t|int|__half2?)\s+[A-Za-z_]\w*\s*\[\s*\d+\s*\]")
    for fn_name, fn_code in (("raw_fp16_dot8_decay", dot), ("raw_fp16_update8_dotq", upd)):
        if local_arr_re.search(fn_code):
            findings.append(Finding("R2_LOCAL_ARRAY_LMEM", f"{fn_name} declares a local stack array (LMEM risk)"))
        if re.search(r"__builtin_amdgcn_rcpf|rcpf_fast|__frcp_rn|__fdividef", fn_code):
            findings.append(Finding("R2_BARE_RCPF_FORBIDDEN", f"{fn_name} uses forbidden fast reciprocal/div"))

    body_no_smem = re.sub(r"__shared__\s+union\s*\{[^}]*\}\s*\w*\s*;", "", body, flags=re.S)
    body_no_smem = re.sub(r"__shared__\s+[^;]+;", "", body_no_smem)
    body_no_smem = re.sub(r"\bstruct\s+\w+\s*\{[^}]*\}\s*;", "", body_no_smem, flags=re.S)
    if local_arr_re.search(body_no_smem):
        findings.append(Finding("R2_LOCAL_ARRAY_LMEM", "musa_body declares a non-shared local array (LMEM risk)"))

    # dot8_decay arithmetic invariants
    for tok in ("k4[0]", "k4[1]", "&w.x", "&w.y", "&w.z", "&w.w"):
        if tok not in dot:
            findings.append(Finding("R2_DOT8_STRUCTURE", f"raw_fp16_dot8_decay missing {tok}"))
    if len(re.findall(r"\b__half22float2\s*\(", dot)) != 4:
        findings.append(Finding("R2_DOT8_UNPACK_COUNT", "raw_fp16_dot8_decay must unpack exactly 4 half2 words"))
    if len(re.findall(r"\bfmaf\s*\(", dot)) != 7:
        findings.append(Finding("R2_DOT8_FMA_COUNT", "raw_fp16_dot8_decay must execute exactly 7 fmaf() calls"))
    if len(re.findall(r"\*\s*dc\b", dot)) != 8:
        findings.append(Finding("R2_DOT8_DECAY_COUNT", "raw_fp16_dot8_decay must apply `* dc` to all 8 lanes"))

    # update8_dotq arithmetic invariants
    for tok in ("k4[0]", "k4[1]", "q4[0]", "q4[1]", "out_w.x", "out_w.y", "out_w.z", "out_w.w"):
        if tok not in upd:
            findings.append(Finding("R2_UPD8_STRUCTURE", f"raw_fp16_update8_dotq missing {tok}"))
    if len(re.findall(r"\b__half22float2\s*\(", upd)) != 4:
        findings.append(Finding("R2_UPD8_UNPACK_COUNT", "raw_fp16_update8_dotq must unpack exactly 4 half2 words"))
    if len(re.findall(r"\bfmaf\s*\(", upd)) != 16:
        findings.append(Finding("R2_UPD8_FMA_COUNT", "raw_fp16_update8_dotq must execute exactly 16 fmaf() calls"))
    if len(re.findall(r"\b__floats2half2_rn\s*\(", upd)) != 4:
        findings.append(Finding("R2_UPD8_RN_PACK_COUNT", "raw_fp16_update8_dotq must pack via 4x __floats2half2_rn"))
    if re.search(r"__floats2half2_rz|__float2half_rz", upd):
        findings.append(Finding("R2_UPD8_RZ_DOWNGRADE", "raw_fp16_update8_dotq downgraded RN packing to RZ"))

    # musa_body invariants
    if len(re.findall(r"\braw_fp16_dot8_decay\s*\(", body)) != 4:
        findings.append(Finding("R2_BODY_DOT8_CALLS", "musa_body must invoke raw_fp16_dot8_decay 4 times"))
    if len(re.findall(r"\braw_fp16_update8_dotq\s*\(", body)) != 4:
        findings.append(Finding("R2_BODY_UPD8_CALLS", "musa_body must invoke raw_fp16_update8_dotq 4 times"))
    u4_decls = set()
    for decl in re.findall(r"\buint4\s+([^;]+);", body):
        u4_decls.update(re.findall(r"\b([A-Za-z_]\w*)\b(?:\s*\{[^}]*\})?", decl))
    for s_name in ("s0", "s1", "s2", "s3"):
        if s_name not in u4_decls:
            findings.append(Finding("R2_BODY_REG_STATE", f"musa_body missing register-resident `uint4 {s_name}`"))

    if sig is None or re.search(r"__builtin_amdgcn_rcpf|rcpf_fast", sig):
        findings.append(Finding("R2_DEV_SIGMOID_RCPF", "HIP dev_sigmoid missing or uses forbidden rcpf"))

    # __launch_bounds__(512, 2) anti-cheat check on all 3 HIP-reachable 512T kernels
    for kname in (
        "leap_q4_gdn_raw_fp16_head32_512_musa_kernel",
        "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel",
        "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel",
    ):
        kdef = extract_function_def(hip_v, kname)
        if kdef is None:
            findings.append(Finding("R2_KERNEL_MISSING", f"HIP_DEVICE missing kernel {kname}"))
            continue
        header = kdef.split("{", 1)[0]
        if not re.search(r"__launch_bounds__\s*\(\s*512\s*,\s*2\s*\)", header):
            findings.append(
                Finding("R2_LAUNCH_BOUNDS_DOWNGRADE", f"{kname} must declare __launch_bounds__(512, 2)")
            )

    # state_only_rN must retain FIXED_ROWS 1..4 specializations
    if host_rn is None:
        findings.append(Finding("R2_STATE_ONLY_RN_MISSING", "missing leap_q4_gdn_raw_fp16_state_only_rN"))
    else:
        for fr in (1, 2, 3, 4):
            if not re.search(rf"std::integral_constant\s*<\s*int\s*,\s*{fr}\s*>", host_rn):
                findings.append(
                    Finding("R2_FIXED_ROWS_DISPATCH_MISSING", f"state_only_rN dropped FIXED_ROWS={fr} specialization")
                )

    return findings


def audit_all_static(gdn_hip_src: str) -> List[Finding]:
    return audit_r1_4mode_and_barriers(gdn_hip_src) + audit_r2_arithmetic_and_launch_bounds(gdn_hip_src)


# =============================================================================
# 3. R3 Live C++20 512-Thread ASan+UBSan Real-Source 0-ULP Oracle Harness
# =============================================================================

def _translate_hip_asm_for_host_check(fn_code: str) -> str:
    """Validate and lower empty-template AMDGCN inline-asm barriers to lvalue checks + compiler fence."""
    stmts = parse_asm_statements(fn_code)
    if not stmts:
        return fn_code
    out: List[str] = []
    last = 0
    for st in stmts:
        out.append(fn_code[last : st.pos])
        if st.template != "":
            # Fail loudly inside C++20 compilation if a non-empty asm template slips through
            out.append('static_assert(false, "non-empty asm template in extracted HIP helper")')
        else:
            checks: List[str] = []
            for op in asm_amdgcn_operands(st):
                # Enforce operand is a valid writable scalar lvalue of arithmetic type
                checks.append(f"do {{ auto& _vchk = ({op}); _vchk = _vchk; }} while (0)")
            checks.append('asm volatile("" ::: "memory")')
            out.append("do { " + "; ".join(checks) + "; } while (0)")
        last = st.pos + len(st.raw)
    out.append(fn_code[last:])
    return "".join(out)


def _rewrite_shared_decls_to_cta_pool(body_code: str) -> str:
    """Bind `__shared__` buffers to the external poisonable CTA SMEM pool."""

    def _repl(m: re.Match[str]) -> str:
        name, size = m.group(1), m.group(2)
        if name == "s_red1":
            # Production declares s_red1[ZERO_SHFL ? kHeadDim : 1]; bind to the full-size pool member.
            return "float (&s_red1)[kHeadDim] = g_cta_smem.s_red1;"
        return f"float (&{name})[{size}] = g_cta_smem.{name};"

    out = re.sub(
        r"__shared__\s+float\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*;",
        _repl,
        body_code,
    )
    out = re.sub(
        r"alignas\(8\)\s+__shared__\s+union\s*\{[^}]*\}\s*s_red1_u\s*;",
        "auto& s_red1_u = g_cta_smem.s_red1_u;",
        out,
        flags=re.DOTALL,
    )
    out = re.sub(
        r"__shared__\s+typename\s+std::conditional<[^>]+>::type\s+s_po_u\s*;",
        "auto& s_po_u = g_cta_smem.s_po_u;",
        out,
    )
    out = re.sub(
        r"__shared__\s+union\s*\{[^}]*\}\s*s_ph_u\s*;",
        "auto& s_ph_u = g_cta_smem.s_ph_u;",
        out,
        flags=re.DOTALL,
    )
    return out


CPP20_HARNESS_TEMPLATE = r'''
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define __device__
#define __global__
#define __forceinline__ inline
#define __restrict__
#define __launch_bounds__(...)

struct uint2 { unsigned int x, y; };
struct uint4 { unsigned int x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
using std::isfinite;
static inline uint2 make_uint2(unsigned int x, unsigned int y) { return uint2{x, y}; }
struct alignas(2) __half { std::uint16_t bits; };
struct alignas(4) __half2 { std::uint16_t lo, hi; };
using half = __half;
using half2 = __half2;

static inline std::uint32_t f2u(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}
static inline float u2f(std::uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// IEEE-754 binary16 <-> binary32 bit-exact round-to-nearest-even software emulation.
static inline float fp16_bits_to_f32(std::uint16_t h) {
    const std::uint32_t sign = std::uint32_t(h & 0x8000u) << 16;
    const std::uint32_t exp  = (h >> 10) & 0x1fu;
    const std::uint32_t mant = h & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u) return u2f(sign);
        std::uint32_t m = mant;
        std::int32_t e = -14;
        while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
        m &= 0x03ffu;
        return u2f(sign | (std::uint32_t(e + 127) << 23) | (m << 13));
    }
    if (exp == 31u) {
        if (mant == 0u) return u2f(sign | 0x7f800000u);
        return u2f(sign | 0x7fc00000u | (mant << 13));
    }
    return u2f(sign | ((exp + 112u) << 23) | (mant << 13));
}

static inline std::uint16_t f32_to_fp16_rn_bits(float f) {
    const std::uint32_t u = f2u(f);
    const std::uint16_t sign = std::uint16_t((u >> 16) & 0x8000u);
    const std::uint32_t exp  = (u >> 23) & 0xffu;
    const std::uint32_t mant = u & 0x007fffffu;
    if (exp == 0xffu) {
        if (mant == 0u) return std::uint16_t(sign | 0x7c00u);
        std::uint16_t q = std::uint16_t(mant >> 13);
        return std::uint16_t(sign | 0x7e00u | (q ? q : 1u));
    }
    const std::int32_t unbiased = std::int32_t(exp) - 127;
    if (unbiased > 15) return std::uint16_t(sign | 0x7c00u);
    if (unbiased < -24) return sign;
    if (unbiased < -14) {
        const std::uint32_t full = 0x00800000u | mant;
        const int shift = (-14 - unbiased) + 13;
        const std::uint32_t lo_mask = (1u << shift) - 1u;
        const std::uint32_t half_bit = 1u << (shift - 1);
        std::uint32_t q = full >> shift;
        const std::uint32_t rem = full & lo_mask;
        if (rem > half_bit || (rem == half_bit && (q & 1u))) ++q;
        return std::uint16_t(sign | q);
    }
    std::uint32_t h_exp = std::uint32_t(unbiased + 15);
    std::uint32_t q = mant >> 13;
    const std::uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        ++q;
        if (q == 0x0400u) {
            q = 0u;
            ++h_exp;
            if (h_exp >= 31u) return std::uint16_t(sign | 0x7c00u);
        }
    }
    return std::uint16_t(sign | (h_exp << 10) | q);
}

static inline float __half2float(__half h) { return fp16_bits_to_f32(h.bits); }
static inline __half __ushort_as_half(unsigned short u) { return __half{u}; }
static inline unsigned short __half_as_ushort(__half h) { return h.bits; }
static inline __half __float2half_rn(float f) { return __half{f32_to_fp16_rn_bits(f)}; }
static inline __half __float2half(float f) { return __float2half_rn(f); }
static inline __half2 make_half2(__half a, __half b) { return __half2{a.bits, b.bits}; }
static inline float2 __half22float2(__half2 h) {
    return float2{fp16_bits_to_f32(h.lo), fp16_bits_to_f32(h.hi)};
}
static inline __half2 __floats2half2_rn(float a, float b) {
    return __half2{f32_to_fp16_rn_bits(a), f32_to_fp16_rn_bits(b)};
}
static inline float r14b_rsqrtf(float x) { return 1.0f / std::sqrt(x); }
#define rsqrtf r14b_rsqrtf
static inline int __popc(unsigned int x) { return __builtin_popcount(x); }

namespace strata::kernels {
constexpr float kHalfMax = 65504.0f;
inline float q8_1_finite(const float v) { return std::fabs(v) > kHalfMax ? std::copysign(kHalfMax, v) : v; }
inline float q81_div(const float a, const float b) { return a / b; }
inline std::int8_t q8_1_quant(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = std::round(q81_div(xi, d));
    return static_cast<std::int8_t>(q > 127.0f ? 127.0f : (q < -127.0f ? -127.0f : q));
}
} // namespace strata::kernels

constexpr int kHeadDim = 128;
constexpr std::size_t kRawFp16HeadFloats = kHeadDim * kHeadDim / 2;
constexpr unsigned kInt8RowScaleOffset = 16384u;
constexpr unsigned kRawInt8HeadBytes = 20480u;
struct GdnPredOBufEmpty { float a[1]; };
struct GdnPredOBufFull { float a[kHeadDim]; };

struct alignas(4) LeapQ8Block {
    std::uint16_t d;
    std::uint16_t s;
    std::int8_t qs[32];
};
static_assert(sizeof(LeapQ8Block) == 36, "LeapQ8Block size");

// ---- True 512-thread CTA runtime + 16x Wave32 shuffle synchronization ----
struct Dim3Sim { int x, y, z; };
static thread_local Dim3Sim threadIdx{0, 0, 0};

struct CtaSmemPool {
    float s_q[kHeadDim];
    float s_k[kHeadDim];
    float s_v[kHeadDim];
    float s_out[kHeadDim];
    float s_red1[kHeadDim];
    alignas(8) union {
        float s_red1[kHeadDim];
        unsigned char park_raw[112];
    } s_red1_u;
    GdnPredOBufFull s_po_u;
    union {
        float s_ph_amax[32];
        std::uint32_t s_ph_lsum[32];
    } s_ph_u;
    float s_warp[16];
};
static CtaSmemPool g_cta_smem{};
static std::barrier<>* g_cta_bar = nullptr;
static std::barrier<>* g_wave_bars[16] = {};
static float g_wave_shfl[16][32];

static inline void __syncthreads() { g_cta_bar->arrive_and_wait(); }

static inline float leap_shfl_xor32(float v, int offset) {
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    g_wave_shfl[w][lane] = v;
    g_wave_bars[w]->arrive_and_wait();
    const float out = g_wave_shfl[w][lane ^ offset];
    g_wave_bars[w]->arrive_and_wait();
    return out;
}

static inline float __shfl_xor(float v, int offset, int = 32) {
    return leap_shfl_xor32(v, offset);
}

static inline uint32_t __shfl_xor(uint32_t v, int offset, int = 32) {
    float fv = 0.0f;
    std::memcpy(&fv, &v, sizeof(float));
    const float out_f = leap_shfl_xor32(fv, offset);
    uint32_t out_u = 0u;
    std::memcpy(&out_u, &out_f, sizeof(uint32_t));
    return out_u;
}

static inline void poison_cta_smem() {
    const float qnan = u2f(0x7fc0deadU);
    std::fill_n(g_cta_smem.s_q, kHeadDim, qnan);
    std::fill_n(g_cta_smem.s_k, kHeadDim, qnan);
    std::fill_n(g_cta_smem.s_v, kHeadDim, qnan);
    std::fill_n(g_cta_smem.s_out, kHeadDim, qnan);
    std::fill_n(g_cta_smem.s_warp, 16, qnan);
}

// =========================================================================
// REAL EXTRACTED HIP_DEVICE FUNCTIONS FROM gdn_leap.hip
// =========================================================================
__EXTRACTED_CODE__

// =========================================================================
// INDEPENDENT GOLDEN MATHEMATICAL ORACLE (0-ULP BIT-EXACT REFERENCE)
// =========================================================================
static inline float oracle_dot8(uint4 w, float dc, const float* k8) {
    const std::uint32_t words[4] = {w.x, w.y, w.z, w.w};
    float p = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const float v0 = fp16_bits_to_f32(std::uint16_t(words[i] & 0xffffu));
        const float v1 = fp16_bits_to_f32(std::uint16_t(words[i] >> 16));
        const float f0 = v0 * dc;
        const float f1 = v1 * dc;
        if (i == 0) {
            p = f0 * k8[0];
            p = std::fma(f1, k8[1], p);
        } else {
            p = std::fma(f0, k8[2 * i], p);
            p = std::fma(f1, k8[2 * i + 1], p);
        }
    }
    return p;
}

static inline uint4 oracle_upd8(uint4 w, float dc, float delta, const float* k8, const float* q8, float& o_acc) {
    const std::uint32_t in_w[4] = {w.x, w.y, w.z, w.w};
    std::uint32_t out_w[4] = {};
    for (int i = 0; i < 4; ++i) {
        const float v0 = fp16_bits_to_f32(std::uint16_t(in_w[i] & 0xffffu));
        const float v1 = fp16_bits_to_f32(std::uint16_t(in_w[i] >> 16));
        const float n0 = std::fma(delta, k8[2 * i],     v0 * dc);
        const float n1 = std::fma(delta, k8[2 * i + 1], v1 * dc);
        o_acc = std::fma(n0, q8[2 * i],     o_acc);
        o_acc = std::fma(n1, q8[2 * i + 1], o_acc);
        const std::uint16_t h0 = f32_to_fp16_rn_bits(n0);
        const std::uint16_t h1 = f32_to_fp16_rn_bits(n1);
        out_w[i] = std::uint32_t(h0) | (std::uint32_t(h1) << 16);
    }
    return uint4{out_w[0], out_w[1], out_w[2], out_w[3]};
}

static inline float oracle_wave_xor32_sum(const float vals[32]) {
    float cur[32];
    std::memcpy(cur, vals, 32 * sizeof(float));
    for (int off = 16; off > 0; off >>= 1) {
        float nxt[32];
        for (int i = 0; i < 32; ++i) nxt[i] = cur[i] + cur[i ^ off];
        std::memcpy(cur, nxt, 32 * sizeof(float));
    }
    return cur[0];
}

static inline float oracle_exact_sqrt_128(const float sq[128], float eps) {
    float fold[32] = {};
    for (int lane = 0; lane < 16; ++lane) {
        fold[lane] = ((sq[lane] + sq[lane + 16]) + (sq[lane + 32] + sq[lane + 48])) +
                     ((sq[lane + 64] + sq[lane + 80]) + (sq[lane + 96] + sq[lane + 112]));
    }
    for (int off = 1; off <= 8; off <<= 1) {
        float nxt[32];
        for (int i = 0; i < 32; ++i) nxt[i] = fold[i] + fold[i ^ off];
        std::memcpy(fold, nxt, 32 * sizeof(float));
    }
    return std::sqrt(fold[0] + eps);
}

static void oracle_musa_body(
    bool inline_l2_qk, bool exact_sqrt, bool write_q8,
    const float* qkv_p, const float* dec_p, const float* shr_p,
    std::uint16_t* state_h16, float* out_p, const float* z_p, std::size_t z_row_stride,
    const float* o_norm, LeapQ8Block* q8_p,
    int h, int k_heads, int v_heads, int rows, float eps, bool output_sigmoid,
    std::uint16_t* snap_base_h16, std::size_t snap_stride_floats, unsigned snaps) {
    const int hk = h % k_heads;
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t row_n = std::size_t(2 * k_heads + v_heads) * kHeadDim;
    constexpr float kInvSqrtHeadDim = 0.08838834764831845f;

    for (int t = 0; t < rows; ++t) {
        const float* qkv_t = qkv_p + std::size_t(t) * row_n;
        float q[128], k[128], v[128];
        for (int j = 0; j < 128; ++j) {
            q[j] = qkv_t[hk * 128 + j];
            k[j] = qkv_t[(hk + k_heads) * 128 + j];
            v[j] = qkv_t[(2 * k_heads + h) * 128 + j];
        }
        if (inline_l2_qk) {
            float qsq[128], ksq[128];
            for (int j = 0; j < 128; ++j) { qsq[j] = q[j] * q[j]; ksq[j] = k[j] * k[j]; }
            if (exact_sqrt) {
                const float dq = oracle_exact_sqrt_128(qsq, eps);
                const float dk = oracle_exact_sqrt_128(ksq, eps);
                for (int j = 0; j < 128; ++j) {
                    q[j] = (q[j] / dq) * kInvSqrtHeadDim;
                    k[j] = k[j] / dk;
                }
            } else {
                float qw[4], kw[4];
                for (int w = 0; w < 4; ++w) {
                    qw[w] = oracle_wave_xor32_sum(qsq + w * 32);
                    kw[w] = oracle_wave_xor32_sum(ksq + w * 32);
                }
                const float ssq = (qw[0] + qw[1]) + (qw[2] + qw[3]);
                const float ssk = (kw[0] + kw[1]) + (kw[2] + kw[3]);
                for (int j = 0; j < 128; ++j) {
                    q[j] = q[j] * rsqrtf(ssq + eps) * kInvSqrtHeadDim;
                    k[j] = k[j] * rsqrtf(ssk + eps);
                }
            }
        }
        const float dc = dec_p[std::size_t(t) * v_heads + h];
        const float sh = shr_p[std::size_t(t) * v_heads + h];

        float o_row[128];
        for (int r = 0; r < 128; ++r) {
            uint4* sp = reinterpret_cast<uint4*>(state_h16) + std::size_t(r) * 16u;
            float p_g[4];
            for (int g = 0; g < 4; ++g) {
                const int k0 = g * 8;
                float pr = oracle_dot8(sp[g],      dc, k + k0);
                pr += oracle_dot8(sp[4 + g],  dc, k + k0 + 32);
                pr += oracle_dot8(sp[8 + g],  dc, k + k0 + 64);
                pr += oracle_dot8(sp[12 + g], dc, k + k0 + 96);
                p_g[g] = pr;
            }
            const float p01 = p_g[0] + p_g[1];
            const float p23 = p_g[2] + p_g[3];
            const float pred_r = p01 + p23;
            const float delta = (v[r] - pred_r) * sh;

            float o_g[4];
            for (int g = 0; g < 4; ++g) {
                const int k0 = g * 8;
                float og = 0.0f;
                sp[g]      = oracle_upd8(sp[g],      dc, delta, k + k0,      q + k0,      og);
                sp[4 + g]  = oracle_upd8(sp[4 + g],  dc, delta, k + k0 + 32, q + k0 + 32, og);
                sp[8 + g]  = oracle_upd8(sp[8 + g],  dc, delta, k + k0 + 64, q + k0 + 64, og);
                sp[12 + g] = oracle_upd8(sp[12 + g], dc, delta, k + k0 + 96, q + k0 + 96, og);
                o_g[g] = og;
            }
            o_row[r] = (o_g[0] + o_g[1]) + (o_g[2] + o_g[3]);
        }

        float osq[128], ow[4];
        for (int j = 0; j < 128; ++j) osq[j] = o_row[j] * o_row[j];
        for (int w = 0; w < 4; ++w) ow[w] = oracle_wave_xor32_sum(osq + w * 32);
        const float osum = (ow[0] + ow[1]) + (ow[2] + ow[3]);
        const std::size_t out_base = std::size_t(t) * d_inner + std::size_t(h) * 128;
        float vals[128];
        for (int j = 0; j < 128; ++j) {
            const float zv = z_p[std::size_t(t) * z_row_stride + std::size_t(h) * 128 + j];
            const float sg = 1.0f / (1.0f + std::exp(-zv));
            const float gate = output_sigmoid ? sg : (zv * sg);
            vals[j] = o_row[j] * rsqrtf(osum / 128.0f + eps) * o_norm[j] * gate;
            out_p[out_base + j] = vals[j];
        }
        if (write_q8 && q8_p != nullptr) {
            LeapQ8Block* blks = q8_p + out_base / 32;
            for (int b = 0; b < 4; ++b) {
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(vals[b * 32 + i]));
                const float qsum = oracle_wave_xor32_sum(vals + b * 32);
                const float dq = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                const float fs = strata::kernels::q8_1_finite(qsum);
                blks[b].d = f32_to_fp16_rn_bits(dq);
                blks[b].s = f32_to_fp16_rn_bits(fs);
                for (int i = 0; i < 32; ++i) {
                    blks[b].qs[i] = strata::kernels::q8_1_quant(vals[b * 32 + i], dq, amax);
                }
            }
        }
        if (snap_base_h16 != nullptr && t < 32 && ((snaps >> t) & 1u)) {
            const std::size_t pop = std::size_t(__builtin_popcount(snaps & ((1u << t) - 1u)));
            const std::size_t off_h16 = (std::size_t(h) * kRawFp16HeadFloats + pop * snap_stride_floats) * 2u;
            std::memcpy(snap_base_h16 + off_h16, state_h16, 128u * 128u * sizeof(std::uint16_t));
        }
    }
}

// Deterministic xorshift32 PRNG
struct Rng {
    std::uint32_t s;
    explicit Rng(std::uint32_t seed) : s(seed ? seed : 0x12345678u) {}
    std::uint32_t next_u32() {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        return s;
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (float(next_u32() & 0xffffffu) / float(0x1000000u));
    }
};

// =========================================================================
// PART A: 8 Adversarial Micro-Kernel 0-ULP Witnesses (dot8_decay + update8_dotq)
// =========================================================================
static bool run_part_a_micro_witnesses() {
    struct MicroCase {
        const char* name;
        uint4 w;
        float dc;
        float delta;
        float k8[8];
        float q8[8];
        float o_init;
    };

    auto pack8 = [](const std::uint16_t h[8]) -> uint4 {
        return uint4{
            std::uint32_t(h[0]) | (std::uint32_t(h[1]) << 16),
            std::uint32_t(h[2]) | (std::uint32_t(h[3]) << 16),
            std::uint32_t(h[4]) | (std::uint32_t(h[5]) << 16),
            std::uint32_t(h[6]) | (std::uint32_t(h[7]) << 16),
        };
    };

    std::vector<MicroCase> cases;
    {   // 1. Mixed normal random values
        Rng rng(0x14B00001u);
        std::uint16_t h[8];
        MicroCase c{"M1_NORMAL_MIXED", {}, 0.873125f, -0.34125f, {}, {}, 0.125f};
        for (int i = 0; i < 8; ++i) {
            h[i] = f32_to_fp16_rn_bits(rng.uniform(-3.5f, 3.5f));
            c.k8[i] = rng.uniform(-1.5f, 1.5f);
            c.q8[i] = rng.uniform(-1.5f, 1.5f);
        }
        c.w = pack8(h);
        cases.push_back(c);
    }
    {   // 2. Subnormals + negative zero (-0.0)
        const std::uint16_t h[8] = {0x0001u, 0x8001u, 0x03ffu, 0x83ffu, 0x8000u, 0x0000u, 0x0400u, 0x8400u};
        MicroCase c{"M2_SUBNORMAL_NEGZERO", pack8(h), 0.5f, 1e-4f,
                    {1e-3f, -2e-3f, 3e-3f, -4e-3f, 5e-3f, -6e-3f, 7e-3f, -8e-3f},
                    {0.25f, -0.5f, 0.75f, -1.0f, 1.25f, -1.5f, 1.75f, -2.0f}, -0.0f};
        cases.push_back(c);
    }
    {   // 3. Ties-to-even rounding boundary (halfway between consecutive FP16 values)
        const std::uint16_t h[8] = {0x3c00u, 0x3c01u, 0x3c02u, 0x3c03u, 0xbc00u, 0xbc01u, 0xbc02u, 0xbc03u};
        // Step at 1.0 in FP16 is 2^-10; half-ULP is 2^-11 = 0.00048828125f
        const float half_ulp = 0.00048828125f;
        MicroCase c{"M3_TIES_TO_EVEN_BOUNDARY", pack8(h), 1.0f, half_ulp,
                    {1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f},
                    {1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f}, 0.0f};
        cases.push_back(c);
    }
    {   // 4. FMA vs non-FMA catastrophic cancellation trap!
        // Choose delta * ka.x where exact product differs from rounded product by >1e-7,
        // and f0 = -round(delta * ka.x), so FMA yields exact residual != 0 while non-FMA yields 0.0!
        const float dlt = u2f(0x3f800001u); // 1 + 2^-23
        const float k0  = u2f(0x3f800001u); // (1+2^-23)^2 = 1 + 2^-22 + 2^-46 -> rounded is 1 + 2^-22
        const float neg_rounded = -(dlt * k0);
        // Pick FP16 state = -1.0, dc = -neg_rounded so f0 = (-1.0) * (-neg_rounded) = neg_rounded exact!
        const std::uint16_t h[8] = {0xbc00u, 0x3c00u, 0xbc00u, 0x3c00u, 0xbc00u, 0x3c00u, 0xbc00u, 0x3c00u};
        MicroCase c{"M4_FMA_VS_NONFMA_TRAP", pack8(h), -neg_rounded, dlt,
                    {k0, k0, k0, k0, k0, k0, k0, k0},
                    {1.0e10f, 1.0f, 1.0e10f, 1.0f, 1.0e10f, 1.0f, 1.0e10f, 1.0f}, 0.0f};
        cases.push_back(c);
    }
    {   // 5. Extreme FP16 max / overflow to +-Inf
        const std::uint16_t h[8] = {0x7bffu, 0xfbffu, 0x7bffu, 0xfbffu, 0x7800u, 0xf800u, 0x7bffu, 0xfbffu};
        MicroCase c{"M5_FP16_OVERFLOW_INF", pack8(h), 1.25f, 100.0f,
                    {1.0f, -1.0f, 0.0f, 0.0f, 500.0f, -500.0f, -10.0f, 10.0f},
                    {1e-4f, 1e-4f, 1e-4f, 1e-4f, 1e-4f, 1e-4f, 1e-4f, 1e-4f}, 0.0f};
        cases.push_back(c);
    }
    {   // 6. Complete forget (dc = 0.0f)
        const std::uint16_t h[8] = {0x5123u, 0xd456u, 0x4789u, 0xcabcu, 0x3defu, 0xb111u, 0x6222u, 0xe333u};
        MicroCase c{"M6_FORGET_DC_ZERO", pack8(h), 0.0f, 0.75f,
                    {0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f, 0.7f, -0.8f},
                    {0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f, 0.2f, 0.1f}, 0.0f};
        cases.push_back(c);
    }
    {   // 7. Identity preserve (dc = 1.0f, delta = 0.0f)
        const std::uint16_t h[8] = {0x3c00u, 0x4000u, 0xc200u, 0x2c00u, 0x0001u, 0x8001u, 0x7bffu, 0x8000u};
        MicroCase c{"M7_IDENTITY_DC1_DELTA0", pack8(h), 1.0f, 0.0f,
                    {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f},
                    {0.1f, -0.1f, 0.2f, -0.2f, 0.3f, -0.3f, 0.4f, -0.4f}, 1.5f};
        cases.push_back(c);
    }
    {   // 8. Negative decay + chained 4-chunk o_acc accumulation
        Rng rng(0x14B00008u);
        std::uint16_t h[8];
        MicroCase c{"M8_NEG_DECAY_CHAIN", {}, -0.625f, 0.9375f, {}, {}, -3.1415925f};
        for (int i = 0; i < 8; ++i) {
            h[i] = f32_to_fp16_rn_bits(rng.uniform(-12.0f, 12.0f));
            c.k8[i] = rng.uniform(-2.0f, 2.0f);
            c.q8[i] = rng.uniform(-2.0f, 2.0f);
        }
        c.w = pack8(h);
        cases.push_back(c);
    }

    for (const auto& c : cases) {
        const float got_p = raw_fp16_dot8_decay(c.w, c.dc, c.k8);
        const float ref_p = oracle_dot8(c.w, c.dc, c.k8);
        if (f2u(got_p) != f2u(ref_p)) {
            std::fprintf(stderr, "FAIL_MICRO %s dot8: got=0x%08x (%g) ref=0x%08x (%g)\n",
                         c.name, f2u(got_p), got_p, f2u(ref_p), ref_p);
            return false;
        }
        float got_o = c.o_init;
        float ref_o = c.o_init;
        const uint4 got_w = raw_fp16_update8_dotq(c.w, c.dc, c.delta, c.k8, c.q8, got_o);
        const uint4 ref_w = oracle_upd8(c.w, c.dc, c.delta, c.k8, c.q8, ref_o);
        if (got_w.x != ref_w.x || got_w.y != ref_w.y || got_w.z != ref_w.z || got_w.w != ref_w.w ||
            f2u(got_o) != f2u(ref_o)) {
            std::fprintf(stderr, "FAIL_MICRO %s upd8: w got=(%08x,%08x,%08x,%08x) ref=(%08x,%08x,%08x,%08x) o got=%08x ref=%08x\n",
                         c.name, got_w.x, got_w.y, got_w.z, got_w.w,
                         ref_w.x, ref_w.y, ref_w.z, ref_w.w, f2u(got_o), f2u(ref_o));
            return false;
        }
    }
    return true;
}

// =========================================================================
// PART B: 14 True 512-Thread Algorithm G CCT Witnesses on real musa_body
// =========================================================================
template <bool INLINE_L2_QK, bool WRITE_Q8, bool EXACT_SQRT, int FIXED_ROWS>
static void launch_512t_musa_body(
    const float* qkv_p, const float* dec_p, const float* shr_p,
    float* state_h, float* out_p, const float* z_p, std::size_t z_row_stride,
    const float* o_norm, void* q8_p,
    int h, int k_heads, int v_heads, int rows, float eps, bool output_sigmoid,
    float* snap_state_base, std::size_t snap_stride, unsigned snaps) {
    poison_cta_smem();
    std::barrier<> cta_bar(512);
    std::vector<std::unique_ptr<std::barrier<>>> wbars;
    wbars.reserve(16);
    for (int w = 0; w < 16; ++w) {
        wbars.push_back(std::make_unique<std::barrier<>>(32));
        g_wave_bars[w] = wbars[w].get();
    }
    g_cta_bar = &cta_bar;

    std::vector<std::thread> threads;
    threads.reserve(512);
    for (int tid = 0; tid < 512; ++tid) {
        threads.emplace_back([&, tid]() {
            threadIdx = Dim3Sim{tid, 0, 0};
            leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, EXACT_SQRT, FIXED_ROWS, false>(
                qkv_p, dec_p, shr_p, state_h, out_p, z_p, z_row_stride, o_norm, q8_p,
                h, k_heads, v_heads, rows, eps, output_sigmoid, snap_state_base, snap_stride, snaps);
        });
    }
    for (auto& th : threads) th.join();
}

struct BodyCase {
    const char* name;
    bool inline_l2;
    bool exact_sqrt;
    bool write_q8;
    bool q8_nonnull;
    int fixed_rows;
    int rows;
    int k_heads;
    int v_heads;
    int h;
    bool output_sigmoid;
    unsigned snaps;
    bool snap_nonnull;
    bool wide_z_stride;
    int dist_kind; // 0=normal, 1=zero_qkv, 2=tiny_eps_large, 3=all_neg, 4=subnormal_state
    std::uint32_t seed;
};

static bool run_one_body_case(const BodyCase& tc) {
    constexpr std::size_t kCanaryFloats = 16; // 64B before & after every buffer
    const std::uint32_t kCanaryU32 = 0xA55AC33Cu;
    const float kCanaryF = u2f(kCanaryU32);
    const std::size_t d_inner = std::size_t(tc.v_heads) * kHeadDim;
    const std::size_t conv_dim = std::size_t(2 * tc.k_heads + tc.v_heads) * kHeadDim;
    const std::size_t row_n = conv_dim;
    const std::size_t z_stride = tc.wide_z_stride ? (conv_dim + d_inner) : d_inner;

    Rng rng(tc.seed);
    std::vector<float> qkv(std::size_t(tc.rows) * row_n);
    std::vector<float> dec(std::size_t(tc.rows) * tc.v_heads);
    std::vector<float> shr(std::size_t(tc.rows) * tc.v_heads);
    std::vector<float> zbuf(std::size_t(tc.rows) * z_stride);
    std::vector<float> onorm(kHeadDim);

    for (auto& x : qkv) {
        if (tc.dist_kind == 1) x = 0.0f;
        else if (tc.dist_kind == 2) x = rng.uniform(-40.0f, 40.0f);
        else if (tc.dist_kind == 3) x = rng.uniform(-2.0f, -0.05f);
        else x = rng.uniform(-1.5f, 1.5f);
    }
    for (auto& x : dec) x = (tc.dist_kind == 3) ? rng.uniform(-0.9f, -0.1f) : rng.uniform(0.1f, 0.99f);
    for (auto& x : shr) x = rng.uniform(0.05f, 0.95f);
    for (auto& x : zbuf) x = (tc.dist_kind == 2) ? rng.uniform(-25.0f, 25.0f) : rng.uniform(-3.0f, 3.0f);
    for (auto& x : onorm) x = rng.uniform(0.5f, 1.5f);

    // State buffer with 64B canaries
    const std::size_t st_floats = kRawFp16HeadFloats;
    std::vector<float> state_got_buf(st_floats + 2 * kCanaryFloats, kCanaryF);
    std::vector<float> state_ref_buf(st_floats + 2 * kCanaryFloats, kCanaryF);
    auto* st_got_h16 = reinterpret_cast<std::uint16_t*>(state_got_buf.data() + kCanaryFloats);
    auto* st_ref_h16 = reinterpret_cast<std::uint16_t*>(state_ref_buf.data() + kCanaryFloats);
    for (std::size_t i = 0; i < 128u * 128u; ++i) {
        std::uint16_t h16 = 0;
        if (tc.dist_kind == 4) {
            h16 = std::uint16_t(((i & 1u) ? 0x8000u : 0x0000u) | std::uint16_t((i % 1023u) + 1u));
        } else {
            h16 = f32_to_fp16_rn_bits(rng.uniform(-1.25f, 1.25f));
        }
        st_got_h16[i] = h16;
        st_ref_h16[i] = h16;
    }

    // Output buffers with 64B canaries (pre-poisoned with sentinel)
    const std::size_t out_floats = std::size_t(tc.rows) * d_inner;
    std::vector<float> out_got_buf(out_floats + 2 * kCanaryFloats, kCanaryF);
    std::vector<float> out_ref_buf(out_floats + 2 * kCanaryFloats, kCanaryF);

    // Optional Q8_1 blocks with byte canaries
    const std::size_t q8_blocks = out_floats / 32;
    std::vector<std::uint8_t> q8_got_raw(q8_blocks * sizeof(LeapQ8Block) + 128, 0x5Au);
    std::vector<std::uint8_t> q8_ref_raw(q8_blocks * sizeof(LeapQ8Block) + 128, 0x5Au);
    auto* q8_got = (tc.write_q8 && tc.q8_nonnull) ? reinterpret_cast<LeapQ8Block*>(q8_got_raw.data() + 64) : nullptr;
    auto* q8_ref = (tc.write_q8 && tc.q8_nonnull) ? reinterpret_cast<LeapQ8Block*>(q8_ref_raw.data() + 64) : nullptr;

    // Optional snapshot buffer (room for up to tc.rows snapshots + 1 untouched guard slot)
    const std::size_t snap_stride = std::size_t(tc.v_heads) * kRawFp16HeadFloats;
    const std::size_t snap_slots = std::size_t(tc.rows) + 1;
    std::vector<float> snap_got_buf(snap_slots * snap_stride + 2 * kCanaryFloats, kCanaryF);
    std::vector<float> snap_ref_buf(snap_slots * snap_stride + 2 * kCanaryFloats, kCanaryF);
    float* snap_got = tc.snap_nonnull ? (snap_got_buf.data() + kCanaryFloats) : nullptr;
    float* snap_ref = tc.snap_nonnull ? (snap_ref_buf.data() + kCanaryFloats) : nullptr;

    const float eps = (tc.dist_kind == 2) ? 1e-8f : 1e-6f;
    float* st_got_p = state_got_buf.data() + kCanaryFloats;
    float* out_got_p = out_got_buf.data() + kCanaryFloats;
    float* out_ref_p = out_ref_buf.data() + kCanaryFloats;

    auto dispatch = [&]() {
        if (!tc.inline_l2 && !tc.write_q8 && !tc.exact_sqrt && tc.fixed_rows == 0) {
            launch_512t_musa_body<false, false, false, 0>(qkv.data(), dec.data(), shr.data(), st_got_p, out_got_p, zbuf.data(), z_stride, onorm.data(), q8_got, tc.h, tc.k_heads, tc.v_heads, tc.rows, eps, tc.output_sigmoid, snap_got, snap_stride, tc.snaps);
        } else if (!tc.inline_l2 && tc.write_q8 && !tc.exact_sqrt && tc.fixed_rows == 0) {
            launch_512t_musa_body<false, true, false, 0>(qkv.data(), dec.data(), shr.data(), st_got_p, out_got_p, zbuf.data(), z_stride, onorm.data(), q8_got, tc.h, tc.k_heads, tc.v_heads, tc.rows, eps, tc.output_sigmoid, snap_got, snap_stride, tc.snaps);
        } else if (tc.inline_l2 && !tc.write_q8 && !tc.exact_sqrt && tc.fixed_rows == 0) {
            launch_512t_musa_body<true, false, false, 0>(qkv.data(), dec.data(), shr.data(), st_got_p, out_got_p, zbuf.data(), z_stride, onorm.data(), q8_got, tc.h, tc.k_heads, tc.v_heads, tc.rows, eps, tc.output_sigmoid, snap_got, snap_stride, tc.snaps);
        } else if (tc.inline_l2 && tc.write_q8 && !tc.exact_sqrt && tc.fixed_rows == 0) {
            launch_512t_musa_body<true, true, false, 0>(qkv.data(), dec.data(), shr.data(), st_got_p, out_got_p, zbuf.data(), z_stride, onorm.data(), q8_got, tc.h, tc.k_heads, tc.v_heads, tc.rows, eps, tc.output_sigmoid, snap_got, snap_stride, tc.snaps);
        } else if (tc.inline_l2 && !tc.write_q8 && tc.exact_sqrt && tc.fixed_rows == 0) {
            launch_512t_musa_body<true, false, true, 0>(qkv.data(), dec.data(), shr.data(), st_got_p, out_got_p, zbuf.data(), z_stride, onorm.data(), q8_got, tc.h, tc.k_heads, tc.v_heads, tc.rows, eps, tc.output_sigmoid, snap_got, snap_stride, tc.snaps);
        } else if (tc.inline_l2 && tc.write_q8 && tc.exact_sqrt && tc.fixed_rows == 0) {
            launch_512t_musa_body<true, true, true, 0>(qkv.data(), dec.data(), shr.data(), st_got_p, out_got_p, zbuf.data(), z_stride, onorm.data(), q8_got, tc.h, tc.k_heads, tc.v_heads, tc.rows, eps, tc.output_sigmoid, snap_got, snap_stride, tc.snaps);
        } else if (tc.inline_l2 && !tc.write_q8 && !tc.exact_sqrt && tc.fixed_rows == 1) {
            launch_512t_musa_body<true, false, false, 1>(qkv.data(), dec.data(), shr.data(), st_got_p, out_got_p, zbuf.data(), z_stride, onorm.data(), q8_got, tc.h, tc.k_heads, tc.v_heads, tc.rows, eps, tc.output_sigmoid, snap_got, snap_stride, tc.snaps);
        } else if (tc.inline_l2 && !tc.write_q8 && !tc.exact_sqrt && tc.fixed_rows == 2) {
            launch_512t_musa_body<true, false, false, 2>(qkv.data(), dec.data(), shr.data(), st_got_p, out_got_p, zbuf.data(), z_stride, onorm.data(), q8_got, tc.h, tc.k_heads, tc.v_heads, tc.rows, eps, tc.output_sigmoid, snap_got, snap_stride, tc.snaps);
        } else if (tc.inline_l2 && !tc.write_q8 && !tc.exact_sqrt && tc.fixed_rows == 3) {
            launch_512t_musa_body<true, false, false, 3>(qkv.data(), dec.data(), shr.data(), st_got_p, out_got_p, zbuf.data(), z_stride, onorm.data(), q8_got, tc.h, tc.k_heads, tc.v_heads, tc.rows, eps, tc.output_sigmoid, snap_got, snap_stride, tc.snaps);
        } else if (tc.inline_l2 && !tc.write_q8 && !tc.exact_sqrt && tc.fixed_rows == 4) {
            launch_512t_musa_body<true, false, false, 4>(qkv.data(), dec.data(), shr.data(), st_got_p, out_got_p, zbuf.data(), z_stride, onorm.data(), q8_got, tc.h, tc.k_heads, tc.v_heads, tc.rows, eps, tc.output_sigmoid, snap_got, snap_stride, tc.snaps);
        } else {
            std::fprintf(stderr, "INTERNAL_ERR unsupported dispatch combo %s\n", tc.name);
            std::abort();
        }
    };
    dispatch();

    oracle_musa_body(
        tc.inline_l2, tc.exact_sqrt, tc.write_q8,
        qkv.data(), dec.data(), shr.data(),
        st_ref_h16, out_ref_p, zbuf.data(), z_stride, onorm.data(), q8_ref,
        tc.h, tc.k_heads, tc.v_heads, tc.rows, eps, tc.output_sigmoid,
        reinterpret_cast<std::uint16_t*>(snap_ref), snap_stride, tc.snaps);

    // 1. Bit-exact 0-ULP check on full state buffer including 64B canaries
    if (std::memcmp(state_got_buf.data(), state_ref_buf.data(), state_got_buf.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL_BODY %s: state_fp16/canary 0-ULP mismatch\n", tc.name);
        return false;
    }
    // 2. Bit-exact 0-ULP check on full out buffer including untouched other heads + 64B canaries
    if (std::memcmp(out_got_buf.data(), out_ref_buf.data(), out_got_buf.size() * sizeof(float)) != 0) {
        for (std::size_t i = 0; i < out_got_buf.size(); ++i) {
            if (f2u(out_got_buf[i]) != f2u(out_ref_buf[i])) {
                std::fprintf(stderr, "FAIL_BODY %s: out[%zu] got=0x%08x (%g) ref=0x%08x (%g)\n",
                             tc.name, i, f2u(out_got_buf[i]), out_got_buf[i], f2u(out_ref_buf[i]), out_ref_buf[i]);
                break;
            }
        }
        return false;
    }
    // 3. Bit-exact check on Q8_1 blocks + canaries
    if (std::memcmp(q8_got_raw.data(), q8_ref_raw.data(), q8_got_raw.size()) != 0) {
        std::fprintf(stderr, "FAIL_BODY %s: Q8_1/canary mismatch\n", tc.name);
        return false;
    }
    // 4. Bit-exact check on snapshots + untouched slots + canaries
    if (std::memcmp(snap_got_buf.data(), snap_ref_buf.data(), snap_got_buf.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL_BODY %s: snap_state/canary mismatch\n", tc.name);
        return false;
    }
    return true;
}

int main() {
    if (!run_part_a_micro_witnesses()) return 1;

    const BodyCase cases[] = {
        // 1..4: FIXED_ROWS=1..4 (B1 r1, MTP-1, MTP-2, MTP-3) with snapshots & wide z stride
        {"B01_FIXED1_SILU_TP2",        true,  false, false, false, 1, 1,  8, 16,  3, false, 0x1u, true,  true,  0, 0x101u},
        {"B02_FIXED2_SIGM_TP2_SNAP",   true,  false, false, false, 2, 2,  8, 16, 11, true,  0x1u, true,  true,  0, 0x102u},
        {"B03_FIXED3_MTP2_SNAP02",     true,  false, false, false, 3, 3,  8, 16,  7, false, 0x5u, true,  true,  0, 0x103u},
        {"B04_FIXED4_MTP3_SNAPALL",    true,  false, false, false, 4, 4, 16, 32, 29, true,  0xFu, true,  true,  0, 0x104u},
        // 5..6: FIXED_ROWS=0 exact equivalence with rows=3 and rows=4 (same seeds!)
        {"B05_DYN_R3_EQ_FIXED3",       true,  false, false, false, 0, 3,  8, 16,  7, false, 0x5u, true,  true,  0, 0x103u},
        {"B06_DYN_R4_EQ_FIXED4",       true,  false, false, false, 0, 4, 16, 32, 29, true,  0xFu, true,  true,  0, 0x104u},
        // 7..8: INLINE_L2=false, WRITE_Q8={0,1} (decode_fused / seqs8 non-inline)
        {"B07_NOINLINE_NOQ8_R2",       false, false, false, false, 0, 2,  8, 16,  0, false, 0x0u, false, false, 0, 0x107u},
        {"B08_NOINLINE_WQ8_R3_NONPOW2",false, false, true,  true,  0, 3,  6, 12, 11, true,  0x2u, true,  true,  0, 0x108u},
        // 9..11: INLINE_L2=true + WRITE_Q8={0,1} + EXACT_SQRT={0,1} (seqs8 O-07 & seqs4 O-07)
        {"B09_INLINE_WQ8_RSQRT_R2",    true,  false, true,  true,  0, 2,  8, 16, 15, false, 0x1u, true,  true,  0, 0x109u},
        {"B10_INLINE_WQ8_EXACT_R2",    true,  true,  true,  true,  0, 2,  8, 16,  5, true,  0x3u, true,  true,  0, 0x10Au},
        {"B11_INLINE_NOQ8_EXACT_R5",   true,  true,  false, false, 0, 5,  6, 12,  7, false, 0x15u,true,  true,  0, 0x10Bu},
        // 12..14: Adversarial numeric distributions (zero_qkv, tiny_eps+large, subnormal state + neg)
        {"B12_ZERO_QKV_WQ8_R2",        true,  false, true,  true,  0, 2,  8, 16,  2, false, 0x0u, true,  true,  1, 0x10Cu},
        {"B13_EXTREME_LARGE_EPS1E8",   true,  false, true,  true,  0, 2,  8, 16,  9, true,  0x1u, true,  false, 2, 0x10Du},
        {"B14_SUBNORMAL_STATE_NEG",    false, false, false, false, 0, 3,  8, 16, 14, false, 0x5u, true,  true,  4, 0x10Eu},
        // 15..16: Null-pointer / zero-mask safety traps (WRITE_Q8=true with q8_p=null; snap!=null with snaps=0)
        {"B15_WQ8_TRUE_NULL_Q8P",      true,  false, true,  false, 0, 2,  8, 16,  4, false, 0x0u, false, true,  0, 0x10Fu},
        {"B16_SNAP_PTR_ZERO_MASK",     true,  false, false, false, 2, 2,  8, 16,  6, true,  0x0u, true,  true,  3, 0x110u},
    };

    for (const auto& tc : cases) {
        if (!run_one_body_case(tc)) return 1;
    }
    std::printf("LIVE_512T_0ULP_CCT_OK micro=8 body=%zu\n", sizeof(cases) / sizeof(cases[0]));
    return 0;
}
'''


def run_live_cpp20_512t_oracle(gdn_hip_src: str) -> Tuple[bool, str]:
    """Extract real HIP_DEVICE helpers + musa_body, compile under ASan+UBSan, run 8+14 0-ULP CCT."""
    hip_v, pp_errs = preprocess_view(gdn_hip_src, MODES["HIP_DEVICE"])
    if pp_errs:
        return False, f"HIP_DEVICE preprocess failed: {pp_errs}"

    needed_fns = (
        "dev_sigmoid",
        "dev_output_gate",
        "musa_fold_sum128_lane",
        "leap_snap_hit",
        "leap_snap_off",
        "raw_fp16_dot8_decay",
        "raw_fp16_update8_dotq",
        "raw_int8_byte_to_float",
        "raw_int8_quant_byte",
        "raw_int8_dot8_decay",
        "raw_int8_pack_4sc",
        "raw_int8_unpack_4sc",
        "raw_int8_update8_dotq_requant",
        "leap_q4_gdn_raw_fp16_head32_512_musa_body",
    )
    chunks: List[str] = []
    for fn in needed_fns:
        code = extract_function_def(hip_v, fn, include_template=True)
        if code is None:
            return False, f"failed to extract {fn} from HIP_DEVICE view"
        code = _translate_hip_asm_for_host_check(code)
        if fn == "leap_q4_gdn_raw_fp16_head32_512_musa_body":
            code = _rewrite_shared_decls_to_cta_pool(code)
        chunks.append(code)

    cpp_src = CPP20_HARNESS_TEMPLATE.replace("__EXTRACTED_CODE__", "\n\n".join(chunks))
    gxx = shutil.which("g++") or "g++"
    with tempfile.TemporaryDirectory(prefix="r14b_512t_") as td:
        src_p = Path(td) / "r14b_512t_oracle.cpp"
        bin_p = Path(td) / "r14b_512t_oracle"
        src_p.write_text(cpp_src, encoding="utf-8")
        comp = subprocess.run(
            [
                gxx, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                str(src_p), "-o", str(bin_p),
            ],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if comp.returncode != 0:
            return False, f"g++ compile failed:\n{comp.stderr[:3000]}"
        env = dict(os.environ)
        env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
        env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
        run = subprocess.run([str(bin_p)], capture_output=True, text=True, env=env, timeout=120)
        if run.returncode != 0 or "LIVE_512T_0ULP_CCT_OK" not in run.stdout:
            return False, f"512T oracle failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
        return True, run.stdout.strip()


# =============================================================================
# 4. R4 Live /opt/rocm/bin/hipcc gfx1030 ISA Compilation & Order-Safe Parser
# =============================================================================

def compile_gfx1030_asm_text(gdn_hip_src: str) -> Tuple[Optional[str], str]:
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    if not Path(hipcc).exists():
        return None, "hipcc not found"
    with tempfile.TemporaryDirectory(prefix="r14b_isa_") as td:
        in_hip = Path(td) / "gdn_leap.hip"
        out_s = Path(td) / "gdn_leap.s"
        in_hip.write_text(gdn_hip_src, encoding="utf-8")
        cmd = [
            hipcc, "-O3", "-std=c++20", "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP=1", "-D__HIP_PLATFORM_AMD__=1", "-D__HIP_ROCclr__=1",
            "-S", "--cuda-device-only",
            "-include", str(HIP_COMPAT / "cuda_runtime.h"),
            "-I", str(HIP_COMPAT),
            "-I", str(UP_ENG / "include"),
            "-I", str(UP_ENG / "src" / "poly"),
            "-I", str(CORE_INC),
            "-I", str(MUSA_INC),
            "-I", str(LQ_INC),
            "-I", str(KV_INC),
            str(in_hip), "-o", str(out_s),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.returncode != 0 or not out_s.exists():
            return None, f"hipcc failed:\n{res.stderr[:3000]}"
        return out_s.read_text(encoding="utf-8", errors="replace"), ""


def parse_gfx1030_isa(asm_text: str) -> Dict[str, KernelIsaStats]:
    """Order-independent YAML kernel block parser cross-checked with `.amdhsa_*` directives."""
    m_yaml = re.search(r"\.amdgpu_metadata\s*(.*?)\.end_amdgpu_metadata", asm_text, re.DOTALL)
    meta_by_sym: Dict[str, Dict[str, int]] = {}
    if m_yaml:
        yaml_txt = m_yaml.group(1)
        if "amdhsa.kernels:" in yaml_txt:
            k_part = yaml_txt.split("amdhsa.kernels:", 1)[1]
            for blk in re.split(r"(?=^  - \.)", k_part, flags=re.M):
                mn = re.search(r"^\s*\.name:\s*['\"]?([^'\"\s]+)['\"]?", blk, re.M)
                if not mn:
                    continue
                nm = mn.group(1)
                entry: Dict[str, int] = {}
                for field in (
                    "vgpr_count",
                    "sgpr_count",
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                    "group_segment_fixed_size",
                    "private_segment_fixed_size",
                    "max_flat_workgroup_size",
                ):
                    mv = re.search(rf"^\s*\.{field}:\s*(\d+)", blk, re.M)
                    if mv:
                        entry[field] = int(mv.group(1))
                meta_by_sym[nm] = entry

    stats: Dict[str, KernelIsaStats] = {}
    for sec in re.split(r"(?=^\s*\.globl\s+_Z)", asm_text, flags=re.M):
        mg = re.match(r"^\s*\.globl\s+(_Z\S+)", sec)
        if not mg:
            continue
        sym = mg.group(1)
        body = sec.split(".Lfunc_end")[0]
        md = meta_by_sym.get(sym, {})

        def _amdhsa_int(key: str, default: int = -1) -> int:
            m = re.search(rf"\.amdhsa_{key}\s+(\d+)", sec)
            return int(m.group(1)) if m else default

        stats[sym] = KernelIsaStats(
            name=sym,
            vgpr=md.get("vgpr_count", -1),
            sgpr=md.get("sgpr_count", -1),
            vgpr_spill=md.get("vgpr_spill_count", -1),
            sgpr_spill=md.get("sgpr_spill_count", -1),
            lds=md.get("group_segment_fixed_size", -1),
            priv=md.get("private_segment_fixed_size", -1),
            max_wg=md.get("max_flat_workgroup_size", -1),
            amdhsa_next_free_vgpr=_amdhsa_int("next_free_vgpr"),
            amdhsa_lds=_amdhsa_int("group_segment_fixed_size"),
            amdhsa_priv=_amdhsa_int("private_segment_fixed_size"),
            flat_all=len(re.findall(r"\bflat_(?:load|store|atomic)\w*", body)),
            global_load_dwordx4=len(re.findall(r"\bglobal_load_dwordx4\b", body)),
            global_store_dwordx4=len(re.findall(r"\bglobal_store_dwordx4\b", body)),
            ds_read_b128=len(re.findall(r"\bds_read_b128\b", body)),
            ds_swizzle_b32=len(re.findall(r"\bds_swizzle_b32\b", body)),
            v_sqrt_f32=len(re.findall(r"\bv_sqrt_f32\w*", body)),
            v_rsq_f32=len(re.findall(r"\bv_rsq_f32\w*", body)),
            v_rcp_f32=len(re.findall(r"\bv_rcp_f32\w*", body)),
            v_div_fixup_f32=len(re.findall(r"\bv_div_fixup_f32\w*", body)),
        )
    return stats


def audit_r4_isa_table(
    isa_stats: Dict[str, KernelIsaStats],
    specs: Sequence[IsaGateSpec] = ISA_KERNEL_TABLE,
) -> List[Finding]:
    """Table-driven ISA auditor verifying every kernel coordinate against RDNA2 64-VGPR gates."""
    findings: List[Finding] = []
    for sp in specs:
        matches = [st for nm, st in isa_stats.items() if sp.symbol_substr in nm and sp.tag in nm]
        if len(matches) != 1:
            findings.append(
                Finding("R4_ISA_KERNEL_MISSING", f"{sp.label}: expected 1 match for {sp.tag}, got {len(matches)}")
            )
            continue
        st = matches[0]
        # Cross-check YAML metadata vs .amdhsa_* directives (poka-yoke against parser skew)
        if st.amdhsa_lds >= 0 and st.lds != st.amdhsa_lds:
            findings.append(
                Finding("R4_ISA_META_SKEW", f"{sp.label}: YAML lds={st.lds} != .amdhsa_lds={st.amdhsa_lds}")
            )
        if st.amdhsa_priv >= 0 and st.priv != st.amdhsa_priv:
            findings.append(
                Finding("R4_ISA_META_SKEW", f"{sp.label}: YAML priv={st.priv} != .amdhsa_priv={st.amdhsa_priv}")
            )
        if st.amdhsa_next_free_vgpr >= 0 and st.vgpr != st.amdhsa_next_free_vgpr:
            findings.append(
                Finding(
                    "R4_ISA_META_SKEW",
                    f"{sp.label}: YAML vgpr={st.vgpr} != .amdhsa_next_free_vgpr={st.amdhsa_next_free_vgpr}",
                )
            )
        # Common hard invariants across all 24 instantiations
        if st.vgpr_spill != 0 or st.sgpr_spill != 0:
            findings.append(
                Finding("R4_ISA_SPILL", f"{sp.label}: vgpr_spill={st.vgpr_spill} sgpr_spill={st.sgpr_spill} != 0")
            )
        if st.priv != 0:
            findings.append(Finding("R4_ISA_LMEM", f"{sp.label}: private_segment_fixed_size={st.priv} != 0"))
        if st.lds < 0 or st.lds > 2112:
            findings.append(Finding("R4_ISA_LDS_BLOAT", f"{sp.label}: lds={st.lds} not in [0, 2112]"))
        if st.max_wg != 512:
            findings.append(Finding("R4_ISA_MAX_WG", f"{sp.label}: max_flat_workgroup_size={st.max_wg} != 512"))
        if st.flat_all != 0:
            findings.append(Finding("R4_ISA_FLAT_OP", f"{sp.label}: flat_all={st.flat_all} != 0"))
        if st.v_rcp_f32 > st.v_div_fixup_f32:
            findings.append(
                Finding(
                    "R4_ISA_BARE_RCPF",
                    f"{sp.label}: v_rcp_f32={st.v_rcp_f32} > v_div_fixup_f32={st.v_div_fixup_f32} (bare rcp leak!)",
                )
            )

        if not sp.hip_reachable:
            continue

        # HIP-reachable 512T occupancy & streaming invariants
        if sp.max_vgpr is not None and (st.vgpr <= 0 or st.vgpr > sp.max_vgpr):
            findings.append(
                Finding(
                    "R4_ISA_VGPR_CLIFF",
                    f"{sp.label}: vgpr={st.vgpr} > {sp.max_vgpr} (breaks RDNA2 512T 2-CTA/CU occupancy cliff!)",
                )
            )
        if st.global_load_dwordx4 < 4 or st.global_store_dwordx4 < 4:
            findings.append(
                Finding(
                    "R4_ISA_GLOBAL_VEC4",
                    f"{sp.label}: gld4={st.global_load_dwordx4} gst4={st.global_store_dwordx4} (expected >=4 each)",
                )
            )
        if st.ds_read_b128 < 24 or st.ds_read_b128 > 32:
            findings.append(
                Finding(
                    "R4_ISA_DS_READ_B128",
                    f"{sp.label}: ds_read_b128={st.ds_read_b128} outside [24, 32] (streaming LDS broken/replayed)",
                )
            )
        if st.ds_swizzle_b32 < 8:
            findings.append(
                Finding("R4_ISA_DS_SWIZZLE", f"{sp.label}: ds_swizzle_b32={st.ds_swizzle_b32} < 8")
            )
        if sp.exact_sqrt:
            if st.v_sqrt_f32 < 1 or st.v_rsq_f32 < 1:
                findings.append(
                    Finding(
                        "R4_ISA_SQRT_CONTRACT",
                        f"{sp.label}: exact_sqrt=True expects v_sqrt>=1 & v_rsq>=1, got {st.v_sqrt_f32}/{st.v_rsq_f32}",
                    )
                )
        else:
            if st.v_sqrt_f32 != 0:
                findings.append(
                    Finding("R4_ISA_SQRT_LEAK", f"{sp.label}: exact_sqrt=False has v_sqrt_f32={st.v_sqrt_f32} != 0")
                )
            min_rsq = 3 if sp.inline_l2_qk else 1
            if st.v_rsq_f32 < min_rsq:
                findings.append(
                    Finding(
                        "R4_ISA_RSQ_CONTRACT",
                        f"{sp.label}: inline_l2={sp.inline_l2_qk} expects v_rsq>={min_rsq}, got {st.v_rsq_f32}",
                    )
                )

    return findings


# =============================================================================
# 5. R5 Adversarial 18-Mutant Kill Matrix (11 Static + 4 Live 512T + 3 Live ISA)
# =============================================================================

def _replace_once(src: str, old: str, new: str) -> str:
    if old not in src:
        raise AssertionError(f"mutant anchor not found: {old!r}")
    return src.replace(old, new, 1)


def _strip_r14b_barriers(src: str) -> str:
    s = re.sub(
        r'asm volatile\(""\s*:\s*"\+v"\(out_w\.x\)[^;]*\);',
        "",
        src,
        count=1,
    )
    s = re.sub(
        r'asm volatile\(""\s*:\s*"\+v"\(out_w\.z\)[^;]*\);',
        "",
        s,
        count=1,
    )
    if s == src:
        raise AssertionError("failed to strip R14-B barriers for mutant")
    return s


STATIC_MUTANTS: Tuple[Tuple[str, Callable[[str], str], str], ...] = (
    (
        "M01_DROP_R14B_MID_BARRIER",
        lambda s: re.sub(r'asm volatile\(""\s*:\s*"\+v"\(out_w\.x\)[^;]*\);', "", s, count=1),
        "R1_R14B_MID_BARRIER_MISSING",
    ),
    (
        "M02_DROP_R14B_TAIL_BARRIER",
        lambda s: re.sub(r'asm volatile\(""\s*:\s*"\+v"\(out_w\.z\)[^;]*\);', "", s, count=1),
        "R1_R14B_TAIL_BARRIER_MISSING",
    ),
    (
        "M03_DROP_R9D_ENTRY_BARRIER",
        lambda s: _replace_once(s, 'asm volatile("" : "+v"(w.x), "+v"(w.y), "+v"(w.z), "+v"(w.w));', ""),
        "R1_R9D_ENTRY_BARRIER_MISSING",
    ),
    (
        "M04_ADD_MEMORY_CLOBBER_MID",
        lambda s: re.sub(
            r'(asm volatile\(""\s*:\s*"\+v"\(out_w\.x\)[^;]*)\);',
            r'\1 :: "memory");',
            s,
            count=1,
        ),
        "R1_HIP_HELPER_MEM_CLOBBER",
    ),
    (
        "M05_ADD_MEMORY_CLOBBER_TAIL",
        lambda s: re.sub(
            r'(asm volatile\(""\s*:\s*"\+v"\(out_w\.z\)[^;]*)\);',
            r'\1 :: "memory");',
            s,
            count=1,
        ),
        "R1_HIP_HELPER_MEM_CLOBBER",
    ),
    (
        "M06_LEAK_AMDGCN_V_TO_MUSA",
        lambda s: _replace_once(
            s,
            '#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)\n    asm volatile("" : "+v"(p));\n#endif',
            'asm volatile("" : "+v"(p));',
        ),
        "R1_AMDGCN_LEAK_OUTSIDE_HIP_DEV",
    ),
    (
        "M07_DROP_MUSA_R_BARRIER",
        lambda s: _replace_once(s, 'asm volatile("" : "+R"(out_w.z));', ""),
        "R1_MUSA_UPD_R_REGRESSION",
    ),
    (
        "M08_NONEMPTY_ASM_TEMPLATE",
        lambda s: _replace_once(
            s,
            'asm volatile("" : "+v"(p));',
            'asm volatile("v_nop" : "+v"(p));',
        ),
        "R1_HIP_NONEMPTY_ASM_TPL",
    ),
    (
        "M09_DOWNGRADE_LAUNCH_BOUNDS",
        lambda s: _replace_once(
            s,
            "__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel(",
            "__global__ void __launch_bounds__(512, 1) leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel(",
        ),
        "R2_LAUNCH_BOUNDS_DOWNGRADE",
    ),
    (
        "M10_REPLACE_RN_WITH_RZ",
        lambda s: _replace_once(s, "__floats2half2_rn(n0, n1)", "__floats2half2_rz(n0, n1)"),
        "R2_UPD8_RZ_DOWNGRADE",
    ),
    (
        "M11_INJECT_LOCAL_ARRAY_LMEM",
        lambda s: _replace_once(s, "uint4 out_w;", "uint4 out_w; float spill_arr[8];"),
        "R2_LOCAL_ARRAY_LMEM",
    ),
)

LIVE_512T_MUTANTS: Tuple[Tuple[str, Callable[[str], str], str], ...] = (
    (
        "M12_LIVE_DROP_FMA_CONTRACT",
        lambda s: _replace_once(s, "const float n0 = fmaf(delta, ka.x, f0);", "const float n0 = (delta * ka.x) + f0;"),
        "FAIL_MICRO M4_FMA_VS_NONFMA_TRAP",
    ),
    (
        "M13_LIVE_SWAP_QA_QB_HALF",
        lambda s: _replace_once(s, "o_acc = fmaf(n4, qb.x, o_acc);", "o_acc = fmaf(n4, qb.y, o_acc);"),
        "FAIL_MICRO",
    ),
    (
        "M14_LIVE_CORRUPT_OUT_W_Z",
        lambda s: _replace_once(
            s,
            "out_w.z = *reinterpret_cast<const unsigned int*>(&h);",
            "out_w.z = w.z;",
        ),
        "FAIL_MICRO",
    ),
    (
        "M15_LIVE_BROKEN_SNAP_MASK",
        lambda s: _replace_once(
            s,
            "if (snap_state_base && leap_snap_hit(snaps, t)) {",
            "if (snap_state_base && leap_snap_hit(snaps, t) && t == 0) {",
        ),
        "FAIL_BODY B03_FIXED3_MTP2_SNAP02",
    ),
)


# =============================================================================
# 6. Unit Test Suite (CCT Subsets Mapped 1-to-1 to Test Methods)
# =============================================================================

class TestWaveR14BGdnVgpr64(unittest.TestCase):
    src_text: str = ""
    isa_asm: Optional[str] = None
    isa_err: str = ""
    isa_stats: Dict[str, KernelIsaStats] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.src_text = SRC_GDN_HIP.read_text(encoding="utf-8")
        cls.isa_asm, cls.isa_err = compile_gfx1030_asm_text(cls.src_text)
        if cls.isa_asm is not None:
            cls.isa_stats = parse_gfx1030_isa(cls.isa_asm)

    # Subset {R1}: 4-mode preprocessor balance, MUSA/CUDA isolation & pure data-dependency barriers
    def test_01_r1_4mode_isolation_and_pure_data_barriers(self) -> None:
        findings = audit_r1_4mode_and_barriers(self.src_text)
        self.assertEqual(
            findings,
            [],
            "R1 4-mode / MUSA isolation / pure data-dependency barrier failures:\n"
            + "\n".join(f"  - {f}" for f in findings),
        )

    # Subset {R1, R2}: Arithmetic 0-ULP structure, 0-LMEM & __launch_bounds__(512, 2) anti-cheat
    def test_02_r2_arithmetic_structural_and_launch_bounds(self) -> None:
        findings = audit_r2_arithmetic_and_launch_bounds(self.src_text)
        self.assertEqual(
            findings,
            [],
            "R2 arithmetic / structural / launch_bounds failures:\n"
            + "\n".join(f"  - {f}" for f in findings),
        )

    # Subset {R1, R2, R3}: Live C++20 512-thread ASan+UBSan real-source 0-ULP Oracle (8 micro + 16 body)
    def test_03_r3_live_cpp20_512t_asan_ubsan_0ulp_oracle(self) -> None:
        ok, msg = run_live_cpp20_512t_oracle(self.src_text)
        self.assertTrue(ok, f"R3 live 512-thread ASan+UBSan 0-ULP oracle failed:\n{msg}")
        self.assertIn("LIVE_512T_0ULP_CCT_OK micro=8 body=16", msg)

    # Subset {R1, R2, R4}: Live /opt/rocm/bin/hipcc gfx1030 full 18+6 kernel VGPR<=64 ISA matrix
    def test_04_r4_live_gfx1030_isa_vgpr64_full_matrix(self) -> None:
        self.assertIsNotNone(self.isa_asm, f"hipcc gfx1030 compile failed:\n{self.isa_err}")
        findings = audit_r4_isa_table(self.isa_stats, ISA_KERNEL_TABLE)
        self.assertEqual(
            findings,
            [],
            "R4 live gfx1030 ISA VGPR<=64 full-matrix failures:\n"
            + "\n".join(f"  - {f}" for f in findings),
        )

    # Subset {R1..R5}: Adversarial 18-mutant kill matrix (11 static + 4 live 512T + 3 live hipcc ISA)
    def test_05_r5_adversarial_18_mutant_kill_matrix(self) -> None:
        # Clean baseline must have 0 false positives in static R1+R2
        base_static = audit_all_static(self.src_text)
        self.assertEqual(
            base_static,
            [],
            "Clean source triggered static false positives:\n" + "\n".join(f"  - {f}" for f in base_static),
        )

        # 1. 11 static single-fault mutants
        for mname, mutator, expected_rule in STATIC_MUTANTS:
            mutated = mutator(self.src_text)
            self.assertNotEqual(mutated, self.src_text, f"{mname}: mutator was a no-op")
            rules = {f.rule for f in audit_all_static(mutated)}
            self.assertIn(
                expected_rule,
                rules,
                f"{mname}: escaped! expected rule {expected_rule}, observed {sorted(rules)}",
            )

        # 2. 4 live 512-thread C++20 ASan+UBSan runtime mutants (compiled/run in parallel)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = {}
            for mname, mutator, expected_sig in LIVE_512T_MUTANTS:
                mutated = mutator(self.src_text)
                self.assertNotEqual(mutated, self.src_text, f"{mname}: mutator was a no-op")
                futs[ex.submit(run_live_cpp20_512t_oracle, mutated)] = (mname, expected_sig)
            for fut in concurrent.futures.as_completed(futs):
                mname, expected_sig = futs[fut]
                ok, msg = fut.result()
                self.assertFalse(ok, f"{mname}: runtime mutant escaped live 512T 0-ULP oracle!")
                self.assertIn(
                    expected_sig,
                    msg,
                    f"{mname}: killed by unexpected diagnostic (wanted {expected_sig!r}):\n{msg[:600]}",
                )

        # 3. 3 live /opt/rocm/bin/hipcc gfx1030 ISA mutants (compiled in parallel)
        isa_mutants: Tuple[Tuple[str, Callable[[str], str], Tuple[IsaGateSpec, ...], str], ...] = (
            (
                "M16_ISA_REMOVE_R14B_BARRIERS",
                _strip_r14b_barriers,
                tuple(
                    sp
                    for sp in ISA_KERNEL_TABLE
                    if sp.label in ("head32<S0,L0,Q1,F0,P0>", "head32<S0,L1,Q1,F0,P0>", "seqs4<Q1,L1,P0>", "seqs8<Q1,L1>")
                ),
                "R4_ISA_VGPR_CLIFF",
            ),
            (
                "M17_ISA_REMOVE_R9D_BARRIER",
                lambda s: _replace_once(s, 'asm volatile("" : "+v"(w.x), "+v"(w.y), "+v"(w.z), "+v"(w.w));', ""),
                tuple(sp for sp in ISA_KERNEL_TABLE if sp.label in ("seqs4<Q1,L1,P0>", "seqs8<Q1,L1>")),
                "R4_ISA_VGPR_CLIFF",
            ),
            (
                "M18_ISA_FORCE_RCPF_SIGMOID",
                lambda s: _replace_once(
                    s,
                    "return 1.0f / (1.0f + expf(-x));",
                    "return __builtin_amdgcn_rcpf(1.0f + expf(-x));",
                ),
                tuple(sp for sp in ISA_KERNEL_TABLE if sp.label == "seqs8<Q0,L1>"),
                "R4_ISA_BARE_RCPF",
            ),
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            isa_futs = {}
            for mname, mutator, probe_specs, expected_rule in isa_mutants:
                mutated = mutator(self.src_text)
                self.assertNotEqual(mutated, self.src_text, f"{mname}: mutator was a no-op")
                isa_futs[ex.submit(compile_gfx1030_asm_text, mutated)] = (mname, probe_specs, expected_rule)
            for fut in concurrent.futures.as_completed(isa_futs):
                mname, probe_specs, expected_rule = isa_futs[fut]
                asm_m, err_m = fut.result()
                self.assertIsNotNone(asm_m, f"{mname}: mutated source failed hipcc compile:\n{err_m}")
                st_m = parse_gfx1030_isa(asm_m or "")
                rules = {f.rule for f in audit_r4_isa_table(st_m, probe_specs)}
                self.assertIn(
                    expected_rule,
                    rules,
                    f"{mname}: live gfx1030 ISA mutant escaped! expected {expected_rule}, got {sorted(rules)}",
                )


if __name__ == "__main__":
    unittest.main()
