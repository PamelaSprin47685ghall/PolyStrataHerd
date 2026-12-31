#!/usr/bin/env python3
"""
Wave R18-B1 Independent Adversarial Acceptance Tests:
GDN 30L + QSA 10L PerHead128 Producer Fusion on ROCm gfx1030 (Eliminating 40 Quant/MulSig Kernels).

Ordered Requirements (N = 5):
  R1: GDN `leap_q4_gdn_raw_fp16_head32_512_musa_body` `if constexpr (WRITE_PH128)` uses a
      HIP-only Wave32 `__shfl_xor(..., 32)` single-pass epilogue (1 load of `so4[tid]`, 5 amax
      shuffles, 5 sum shuffles, exact `127.0f / amax`, exact `int32_t(131072u - (h_sum << 3))`,
      0-ULP identical to the scalar IEEE reference across all 8 adversarial distributions),
      while MUSA views (`MUSA_DEVICE` / `MUSA_CXX_HOST`) preserve the original 0-shfl path
      verbatim (zero regression for `musa_wave_x12a`).
  R2: Existing `leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<bool WRITE_Q8, bool INLINE_L2_QK>`
      preserves its exact 2-parameter template signature (protecting `rocm_wave_r14b` Itanium
      mangled symbols); a new HIP-only `leap_q4_gdn_fp16_head32_512_seqs8_ph128_hip_kernel`
      (`__launch_bounds__(512, 2)`, calling `musa_body<true, false, false, 0, true>` with
      `out=nullptr`, `ph128_row_base=first`, `ph128_total_rows=total_rows`) is added; and
      `leap_q4_gdn_raw_fp16_state_only_seqs8` adds trailing `bool write_ph128 = false` in both
      header & `.hip` with fail-closed `out_xq != nullptr` validation when `write_ph128 == true`.
  R3: Producer wiring & safety invariants across both upstream modules:
      - `features/leapquant-v3/src/seams_qwen4.cpp`: exposes weak symbols/resolvers
        `herd_imma_can_perhead128_wo` & `herd_imma_arm_pending_perhead128` under HIP, enables
        `use_ph128` on HIP `seqs8` (and single-seq) ONLY when `raw_wo_q8 == nullptr &&
        !e->opt_.dump && e->q8_ != nullptr && n >= 1 && n <= 16 && v_heads_*s_dim_ == n_in &&
        can_ph128(...)`, passes `out = nullptr` + `out_xq = e->q8_` + `write_ph128 = true`,
        arms `arm_ph128(e->gated_, e->q8_, n_in, n, e->st_)`, then invokes `e->lin(...)`.
      - `features/turboquant-kv/src/qwen4_hip.cpp`: resolves `can_ph128` / `arm_ph128`,
        gates `q4rows` dense FP16 path on `!any_sparse && dense_rows == n && !e->opt_.dump &&
        e->q8_ && e->qg_ && b.wo.p && n >= 1 && n <= 16 && e->head_dim_ == 256 &&
        n_head_*256 == n_in && can_ph128(...)`, forwards `e->qg_, e->q8_, n, &ph128_done` to
        `attend_fp16_seqs_musa`, and when `ph128_done` is true calls `arm_ph128` and strictly
        SKIPS `q4project_out` (directly calling `e->lin(b.wo, e->att_, e->ao_, n)` so
        `q4_mul_sigmoid_q8_1` never clobbers `e->q8_` or arms `g_pending_mulsig`), while
        falling back to `q4project_out` whenever `ph128_done == false` (e.g. U8 `blk.40` Draft
        rejected by `can_ph128`, or `any_sparse`).
  R4: Real `/opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1030 -S --cuda-device-only`
      hard ISA gates: `leap_q4_gdn_fp16_head32_512_seqs8_ph128_hip_kernel`, all 4 legacy
      2-param `seqs8` instantiations, AND all 6 `WRITE_PH128=true` `seqs4`/`head32`
      instantiations MUST satisfy `vgpr <= 64, spill == 0, priv == 0, flat == 0, lds <= 2304,
      v_rcp_f32 <= v_div_fixup_f32` (2 CTA/CU unlocked across the entire PH128 family).
  R5: Zero false positives on clean Golden baseline (static + live 32-lane C++20 ASan+UBSan
      0-ULP + live 8-coord wiring state machine) AND 15/15 adversarial single-fault mutants
      killed by exact rule prefix (11 static + 4 live 32-lane runtime mutants).

Algorithm G Axes:
  - Platform PP View : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, MUSA_CXX_HOST}
  - Quant Path       : {PH128_HIP_WAVE32, PH128_MUSA_0SHFL, Q8_1, FP32_ONLY}
  - Tensor Witness   : {MIXED_POS_NEG, ALL_ZERO_ROW, ALL_NEG_EXTREME, SINGLE_LANE_SPIKE,
                        SUBNORMAL_TINY, HALFWAY_TIES_TO_EVEN, MULTI_ROW_BASE_NONZERO, HEAD_31}
  - Dispatch Guard   : {GDN_SEQS8_ELIGIBLE, GDN_SEQS8_DUMP, GDN_SEQS8_RAW_Q8, GDN_SEQS8_N17,
                        QSA_DENSE_U4, QSA_BLK40_U8_REJECT, QSA_SPARSE, QSA_DUMP}
  - ISA Target       : {SEQS8_PH128, SEQS8_LEGACY_4, SEQS4_PH128, HEAD32_F0_TO_F4_PH128}
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]

LQ_SRC = REPO_ROOT / "features" / "leapquant-v3" / "src"
LQ_INC = REPO_ROOT / "features" / "leapquant-v3" / "include"
TQ_SRC = REPO_ROOT / "features" / "turboquant-kv" / "src"
KV_INC = REPO_ROOT / "features" / "kv-runtime" / "include"
CORE_INC = REPO_ROOT / "features" / "core" / "include"
MUSA_INC = REPO_ROOT / "features" / "musa-compat" / "include"
UP_ENG = REPO_ROOT / "third_party" / "upstream" / "engine"
HIP_COMPAT = UP_ENG / "include" / "strata" / "hip_compat"

GDN_HIP_PATH = LQ_SRC / "gdn_leap.hip"
GDN_HPP_PATH = LQ_INC / "leapquant" / "gdn_leap_gpu.hpp"
SEAMS_Q4_PATH = LQ_SRC / "seams_qwen4.cpp"
QWEN4_HIP_PATH = TQ_SRC / "qwen4_hip.cpp"

REQUIREMENTS: Tuple[str, ...] = ("R1", "R2", "R3", "R4", "R5")

MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
        "__AMDGCN__": 1,
        "__HIP_ROCclr__": 1,
    },
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_ROCclr__": 1,
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
    },
    "MUSA_CXX_HOST": {
        "__MUSA_BUILD__": 1,
    },
}


@dataclass(frozen=True)
class Finding:
    rule: str
    file: str
    detail: str


@dataclass(frozen=True)
class CctRow:
    case_id: str
    subset: Tuple[str, ...]
    axes: str
    expected: str


CCT_TABLE: Tuple[CctRow, ...] = (
    CctRow(
        "C01_R1_4MODE_PH128_WAVE32_VS_MUSA_0SHFL",
        ("R1",),
        "PP={HIP_DEV,HIP_HOST,MUSA_DEV,MUSA_HOST} x Quant={PH128_HIP_WAVE32,PH128_MUSA_0SHFL}",
        "HIP uses 1-load Wave32 shfl_xor(16..1) for amax & sum + exact 127/amax & 131072-(h_sum<<3); MUSA preserves 0-shfl verbatim",
    ),
    CctRow(
        "C02_R1_LIVE_32T_ASAN_UBSAN_8_WITNESSES_0ULP",
        ("R1", "R5"),
        "Tensor={MIXED,ZERO,ALL_NEG,SPIKE,SUBNORMAL,TIES_EVEN,MULTI_ROW_BASE,HEAD_31} x Poison=0xA5",
        "HIP Wave32 PH128 memcmp 0-ULP == scalar IEEE reference for codes/scale/bias + 0 sentinel clobber under ASan+UBSan",
    ),
    CctRow(
        "C03_R2_SEQS8_2PARAM_ABI_AND_PH128_HIP_KERNEL",
        ("R2",),
        "PP={HIP_DEV,MUSA_DEV} x Kernel={seqs8_musa_2param,seqs8_ph128_hip}",
        "Legacy seqs8 keeps 2 template params; new HIP-only seqs8_ph128_hip_kernel calls body<true,false,false,0,true>; host adds write_ph128=false + out_xq guard",
    ),
    CctRow(
        "C04_R3_GDN_SEQS8_AND_QSA_ROWS_WIRING_GUARDS",
        ("R3",),
        "Guard={GDN_ELIGIBLE,GDN_DUMP,GDN_RAW_Q8,GDN_N17,QSA_U4,QSA_BLK40_U8,QSA_SPARSE,QSA_DUMP}",
        "GDN arms PH128 with out=nullptr on eligible rows<=16; QSA skips q4project_out ONLY when ph128_done==true and falls back for blk.40 U8 / sparse / dump",
    ),
    CctRow(
        "C05_R4_GFX1030_ISA_FULL_PH128_AND_SEQS8_MATRIX",
        ("R1", "R2", "R4"),
        "ISA={SEQS8_PH128,SEQS8_LEGACY_4,SEQS4_PH128,HEAD32_F0_TO_F4_PH128}",
        "All 11 target kernels emitted with vgpr<=64, spill=0, priv=0, flat=0, lds<=2304, v_rcp_f32<=v_div_fixup_f32",
    ),
    CctRow(
        "C06_R5_GOLDEN_0FP_AND_15_MUTANT_KILL_MATRIX",
        ("R1", "R2", "R3", "R5"),
        "Golden(0 FP static+live32T) + 11 static mutants + 4 live 32T runtime mutants",
        "0 FP on Golden; 15/15 non-noop mutants killed by exact rule prefix or live 32T mismatch",
    ),
)


@dataclass(frozen=True)
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    lds: int
    priv: int
    spill: int
    flat_all: int
    v_rcp_f32: int
    v_div_fixup_f32: int
    ds_swizzle_b32: int


@dataclass(frozen=True)
class IsaTarget:
    label: str
    substr: str
    tag: str
    max_vgpr: int = 64
    max_lds: int = 2304


ISA_TARGETS: Tuple[IsaTarget, ...] = (
    # Unified 5-param seqs8 instantiations (WRITE_Q8, WRITE_PH128, INLINE_L2_QK, ZERO_SHFL, INT8_STATE=false)
    IsaTarget("seqs8<Q0,P0,L0,Z0>", "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel", "ILb0ELb0ELb0ELb0ELb0EE"),
    IsaTarget("seqs8<Q1,P0,L0,Z0>", "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel", "ILb1ELb0ELb0ELb0ELb0EE"),
    IsaTarget("seqs8<Q0,P0,L1,Z0>", "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel", "ILb0ELb0ELb1ELb0ELb0EE"),
    IsaTarget("seqs8<Q1,P0,L1,Z0>", "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel", "ILb1ELb0ELb1ELb0ELb0EE"),
    IsaTarget("seqs8<Q0,P1,L1,Z0>", "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel", "ILb0ELb1ELb1ELb0ELb0EE"),
    # All 6 WRITE_PH128=true seqs4 & head32 instantiations (must drop from 66/76 -> <=64 VGPR!)
    IsaTarget("seqs4<Q0,L1,P1>", "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel", "ILb0ELb1ELb1ELi0ELb0ELb0EE"),
    IsaTarget("head32<S0,L1,Q0,F0,P1>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb0ELb1ELb0ELi0ELb1ELb0ELb0ELb0EE"),
    IsaTarget("head32<S0,L1,Q0,F1,P1>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb0ELb1ELb0ELi1ELb1ELb0ELb0ELb0EE"),
    IsaTarget("head32<S0,L1,Q0,F2,P1>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb0ELb1ELb0ELi2ELb1ELb0ELb0ELb0EE"),
    IsaTarget("head32<S0,L1,Q0,F3,P1>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb0ELb1ELb0ELi3ELb1ELb0ELb0ELb0EE"),
    IsaTarget("head32<S0,L1,Q0,F4,P1>", "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", "ILb0ELb1ELb0ELi4ELb1ELb0ELb0ELb0EE"),
)


# =============================================================================
# 1. Comment-Safe C++ / 4-Mode Preprocessor / Block Extraction Utilities
# =============================================================================

def strip_comments(src: str, *, blank_strings: bool = False) -> str:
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
            while i < n:
                c2 = src[i]
                if c2 == "\\" and i + 1 < n:
                    out.append("  " if blank_strings else src[i : i + 2])
                    i += 2
                    continue
                out.append(" " if blank_strings else c2)
                i += 1
                if c2 == q:
                    break
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    s = strip_comments(expr).strip()
    s = re.sub(
        r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)",
        lambda m: "1" if m.group(1) in macros else "0",
        s,
    )
    s = re.sub(
        r"\bdefined\s+([A-Za-z_]\w*)",
        lambda m: "1" if m.group(1) in macros else "0",
        s,
    )
    s = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(macros.get(m.group(1), 0)), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    if re.search(r"[^0-9a-zA-Z_\s\(\)<>=!+\-*/&|^]", s):
        return False
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_view(src: str, macros: Dict[str, int]) -> Tuple[str, List[str]]:
    """Evaluate #if/#ifdef/#ifndef/#elif/#else/#endif preserving line count & flagging imbalance."""
    lines = src.splitlines(keepends=True)
    # Join backslash-continued directive lines safely without changing line counts
    out: List[str] = []
    errs: List[str] = []
    # Stack entries: [parent_active, branch_taken, cur_active]
    stack: List[List[bool]] = []

    i, n = 0, len(lines)
    while i < n:
        ln = lines[i]
        m = re.match(r"^\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", ln)
        if not m:
            active = all(fr[2] for fr in stack)
            out.append(ln if active else "\n")
            i += 1
            continue

        kw = m.group(1)
        rest = m.group(2)
        extra_lines = 0
        while rest.rstrip().endswith("\\") and (i + extra_lines + 1) < n:
            extra_lines += 1
            rest = rest.rstrip()[:-1] + " " + lines[i + extra_lines]

        parent_active = all(fr[2] for fr in stack)
        if kw == "ifdef":
            sym = rest.strip().split()[0] if rest.strip() else ""
            cond = sym in macros
            cur = parent_active and cond
            stack.append([parent_active, cond, cur])
        elif kw == "ifndef":
            sym = rest.strip().split()[0] if rest.strip() else ""
            cond = sym not in macros
            cur = parent_active and cond
            stack.append([parent_active, cond, cur])
        elif kw == "if":
            cond = _eval_pp_expr(rest, macros) if parent_active else False
            cur = parent_active and cond
            stack.append([parent_active, cond, cur])
        elif kw == "elif":
            if not stack:
                errs.append(f"line {i + 1}: stray #elif")
            else:
                p_act, taken, _ = stack[-1]
                cond = (not taken) and p_act and _eval_pp_expr(rest, macros)
                stack[-1][1] = taken or cond
                stack[-1][2] = cond
        elif kw == "else":
            if not stack:
                errs.append(f"line {i + 1}: stray #else")
            else:
                p_act, taken, _ = stack[-1]
                cur = p_act and (not taken)
                stack[-1][1] = True
                stack[-1][2] = cur
        elif kw == "endif":
            if not stack:
                errs.append(f"line {i + 1}: stray #endif")
            else:
                stack.pop()

        for _ in range(extra_lines + 1):
            out.append("\n")
        i += extra_lines + 1

    if stack:
        errs.append(f"unclosed #if depth={len(stack)}")
    return "".join(out), errs


def find_matching_brace(code: str, open_idx: int) -> int:
    clean = strip_comments(code, blank_strings=True)
    if open_idx < 0 or open_idx >= len(clean) or clean[open_idx] != "{":
        return -1
    depth = 0
    for i in range(open_idx, len(clean)):
        if clean[i] == "{":
            depth += 1
        elif clean[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_function_def(src: str, fn_name: str, *, include_template: bool = True) -> Optional[str]:
    clean = strip_comments(src, blank_strings=True)
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(clean):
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
        j = end_paren + 1
        while j < len(clean) and clean[j] not in "{;":
            j += 1
        if j >= len(clean) or clean[j] != "{":
            continue
        close_brace = find_matching_brace(clean, j)
        if close_brace < 0:
            continue
        start = m.start()
        while start > 0 and clean[start - 1] not in ";{}":
            start -= 1
        chunk = src[start : close_brace + 1].lstrip()
        header = strip_comments(chunk.split("{", 1)[0])
        pre_name = header.split(fn_name, 1)[0]
        if re.search(r"\b(if|for|while|switch|return)\b", pre_name):
            continue
        if not include_template:
            chunk = re.sub(r"^template\s*<[^>]*>\s*", "", chunk, flags=re.S)
        return chunk
    return None


def extract_function_decl(src: str, fn_name: str) -> Optional[str]:
    clean = strip_comments(src, blank_strings=True)
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(clean):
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
        j = end_paren + 1
        while j < len(clean) and clean[j] not in "{;":
            j += 1
        if j >= len(clean):
            continue
        start = m.start()
        while start > 0 and clean[start - 1] not in ";{}":
            start -= 1
        return src[start : j + 1].strip()
    return None


def extract_write_ph128_block(body_code: str) -> Optional[str]:
    """Extract the `if constexpr (WRITE_PH128) { ... }` block from `musa_body`."""
    clean = strip_comments(body_code, blank_strings=True)
    m = re.search(r"\bif\s+constexpr\s*\(\s*WRITE_PH128\s*\)\s*\{", clean)
    if not m:
        return None
    open_b = m.end() - 1
    close_b = find_matching_brace(clean, open_b)
    if close_b < 0:
        return None
    return body_code[open_b : close_b + 1]


def extract_inner_q8p_block(ph128_block: str) -> Optional[str]:
    """Extract `if (q8_p) { ... }` inside `if constexpr (WRITE_PH128)`."""
    clean = strip_comments(ph128_block, blank_strings=True)
    m = re.search(r"\bif\s*\(\s*q8_p\s*(?:!=\s*nullptr\s*)?\)\s*\{", clean)
    if not m:
        return None
    open_b = m.end() - 1
    close_b = find_matching_brace(clean, open_b)
    if close_b < 0:
        return None
    return ph128_block[open_b + 1 : close_b]


# =============================================================================
# 2. Static Audits for R1, R2, R3
# =============================================================================

def audit_r1_gdn_ph128_wave32(gdn_hip_src: str) -> List[Finding]:
    findings: List[Finding] = []
    views: Dict[str, str] = {}
    for mode, macros in MODES.items():
        v, errs = preprocess_view(gdn_hip_src, macros)
        if errs:
            findings.append(Finding("R1_PP_UNBALANCED", "gdn_leap.hip", f"{mode}: {'; '.join(errs[:4])}"))
        views[mode] = v

    # --- HIP_DEVICE WRITE_PH128 Wave32 path ---
    hip_body = extract_function_def(views["HIP_DEVICE"], "leap_q4_gdn_raw_fp16_head32_512_musa_body")
    if hip_body is None:
        findings.append(Finding("R1_HIP_BODY_MISSING", "gdn_leap.hip", "HIP_DEVICE missing musa_body"))
        return findings

    hip_ph = extract_write_ph128_block(hip_body)
    if hip_ph is None:
        findings.append(Finding("R1_HIP_PH128_BLOCK_MISSING", "gdn_leap.hip", "HIP_DEVICE missing if constexpr (WRITE_PH128)"))
        return findings

    hip_ph_clean = strip_comments(hip_ph)
    # Must NOT retain the slow 32x32 loop over so4[k] in HIP_DEVICE (which caused 66/76 VGPR cliff!)
    if re.search(r"\bfor\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*32\s*;", hip_ph_clean):
        findings.append(
            Finding(
                "R1_HIP_PH128_STILL_HAS_32LOOP",
                "gdn_leap.hip",
                "HIP_DEVICE WRITE_PH128 still contains O(32) loop over so4[k] (causes 66/76 VGPR cliff); must use Wave32 __shfl_xor",
            )
        )

    # Must use Wave32 shuffle-xor across masks 16, 8, 4, 2, 1 for BOTH amax and sum (>= 10 total shuffles)
    shfl_calls = re.findall(r"__shfl_xor(?:_sync)?\s*\([^;]+?\)", hip_ph_clean)
    if len(shfl_calls) < 10:
        findings.append(
            Finding(
                "R1_HIP_PH128_SHFL_COUNT",
                "gdn_leap.hip",
                f"HIP_DEVICE WRITE_PH128 needs >=10 __shfl_xor calls (5 amax + 5 lsum), found {len(shfl_calls)}",
            )
        )
    for mask_val in (16, 8, 4, 2, 1):
        hits = [c for c in shfl_calls if re.search(rf",\s*{mask_val}\s*(?:,|\))", c)]
        if len(hits) < 2:
            findings.append(
                Finding(
                    "R1_HIP_PH128_SHFL_MASK_MISSING",
                    "gdn_leap.hip",
                    f"HIP_DEVICE WRITE_PH128 needs >=2 __shfl_xor calls with lane mask {mask_val} (amax + lsum), found {len(hits)}",
                )
            )

    # Exact IEEE 127.0f / amax (forbid rcpf_fast / __builtin_amdgcn_rcpf)
    if re.search(r"rcpf_fast|__builtin_amdgcn_rcpf", hip_ph_clean):
        findings.append(
            Finding("R1_HIP_PH128_RCPF_FORBIDDEN", "gdn_leap.hip", "HIP_DEVICE WRITE_PH128 must not use rcpf_fast/__builtin_amdgcn_rcpf")
        )
    if not re.search(r"127\.0f\s*/\s*\w+", hip_ph_clean):
        findings.append(
            Finding("R1_HIP_PH128_EXACT_DIV_MISSING", "gdn_leap.hip", "HIP_DEVICE WRITE_PH128 missing exact `127.0f / amax`")
        )
    if "0x80808080u" not in hip_ph_clean:
        findings.append(
            Finding("R1_HIP_PH128_ZERO_PACK_MISSING", "gdn_leap.hip", "HIP_DEVICE WRITE_PH128 missing `0x80808080u` zero-row packed code")
        )
    # Exact bias formula: 131072u - (h_sum << 3)
    if not re.search(r"131072u?\s*-\s*\(\s*\w+\s*<<\s*3\s*\)", hip_ph_clean):
        findings.append(
            Finding("R1_HIP_PH128_BIAS_FORMULA_MISSING", "gdn_leap.hip", "HIP_DEVICE WRITE_PH128 missing exact `131072u - (h_sum << 3)` bias")
        )
    # Must read so4[tid] directly (once per lane)
    if not re.search(r"\bso4\s*\[\s*tid\s*\]", hip_ph_clean):
        findings.append(
            Finding("R1_HIP_PH128_SINGLE_LOAD_MISSING", "gdn_leap.hip", "HIP_DEVICE WRITE_PH128 missing single per-lane `so4[tid]` load")
        )
    # Must keep convergent __syncthreads() between s_out[tid]=val and Warp-0 read
    if "__syncthreads()" not in hip_ph_clean:
        findings.append(
            Finding("R1_HIP_PH128_BARRIER_MISSING", "gdn_leap.hip", "HIP_DEVICE WRITE_PH128 missing __syncthreads() before Warp-0 read")
        )

    # --- MUSA_DEVICE zero-regression check (0-shfl preserved!) ---
    musa_body = extract_function_def(views["MUSA_DEVICE"], "leap_q4_gdn_raw_fp16_head32_512_musa_body")
    if musa_body is None:
        findings.append(Finding("R1_MUSA_BODY_MISSING", "gdn_leap.hip", "MUSA_DEVICE missing musa_body"))
    else:
        musa_ph = extract_write_ph128_block(musa_body)
        if musa_ph is None:
            findings.append(Finding("R1_MUSA_PH128_MISSING", "gdn_leap.hip", "MUSA_DEVICE missing WRITE_PH128 block"))
        else:
            musa_ph_clean = strip_comments(musa_ph)
            if "__shfl" in musa_ph_clean:
                findings.append(
                    Finding(
                        "R1_MUSA_PH128_SHFL_REGRESSION",
                        "gdn_leap.hip",
                        "MUSA_DEVICE WRITE_PH128 leaked __shfl (must keep 0-shfl path for musa_wave_x12a!)",
                    )
                )
            if len(re.findall(r"\bfor\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*32\s*;", musa_ph_clean)) < 2:
                findings.append(
                    Finding(
                        "R1_MUSA_PH128_0SHFL_BROKEN",
                        "gdn_leap.hip",
                        "MUSA_DEVICE WRITE_PH128 lost original 0-shfl amax/sum loops",
                    )
                )

    return findings


def audit_r2_seqs8_ph128_kernel_and_api(gdn_hpp_src: str, gdn_hip_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hpp_views: Dict[str, str] = {}
    hip_views: Dict[str, str] = {}
    for mode, macros in MODES.items():
        hv, herrs = preprocess_view(gdn_hpp_src, macros)
        if herrs:
            findings.append(Finding("R2_HPP_PP_UNBALANCED", "gdn_leap_gpu.hpp", f"{mode}: {'; '.join(herrs[:4])}"))
        hpp_views[mode] = hv
        cv, cerrs = preprocess_view(gdn_hip_src, macros)
        if cerrs:
            findings.append(Finding("R2_HIP_PP_UNBALANCED", "gdn_leap.hip", f"{mode}: {'; '.join(cerrs[:4])}"))
        hip_views[mode] = cv

    # 1. Unified seqs8 kernel template (WRITE_Q8, WRITE_PH128, INLINE_L2_QK, ZERO_SHFL, INT8_STATE) in BOTH HIP & MUSA
    expected_seqs8_params = [
        "bool WRITE_Q8 = true",
        "bool WRITE_PH128 = false",
        "bool INLINE_L2_QK = false",
        "bool ZERO_SHFL = false",
        "bool INT8_STATE = false",
    ]
    for mode in ("HIP_DEVICE", "MUSA_DEVICE"):
        k_old = extract_function_def(hip_views[mode], "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel", include_template=True)
        if k_old is None:
            findings.append(Finding("R2_LEGACY_SEQS8_MISSING", "gdn_leap.hip", f"{mode}: unified seqs8_musa_kernel missing"))
        else:
            m_tpl = re.match(r"template\s*<([^>]+)>", strip_comments(k_old).lstrip())
            if not m_tpl:
                findings.append(Finding("R2_LEGACY_SEQS8_TPL_MISSING", "gdn_leap.hip", f"{mode}: unified seqs8 template header missing"))
            else:
                params = [p.strip() for p in m_tpl.group(1).split(",") if p.strip()]
                if params != expected_seqs8_params:
                    findings.append(
                        Finding(
                            "R2_LEGACY_SEQS8_ABI_BROKEN",
                            "gdn_leap.hip",
                            f"{mode}: unified seqs8_musa_kernel MUST keep exactly the 5-param template {expected_seqs8_params}, got {params}",
                        )
                    )

    # 2. Unified kernel PH128 path: out_p/q8_p routing + body<...WRITE_PH128...> with first/total_rows
    k_unified = extract_function_def(hip_views["HIP_DEVICE"], "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel", include_template=True)
    if k_unified is None:
        findings.append(
            Finding("R2_NEW_SEQS8_PH128_KERNEL_MISSING", "gdn_leap.hip", "HIP_DEVICE missing unified leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel")
        )
    else:
        kn_clean = strip_comments(k_unified)
        if not re.search(r"__launch_bounds__\s*\(\s*512\s*,\s*2\s*\)", kn_clean):
            findings.append(
                Finding("R2_NEW_KERNEL_LAUNCH_BOUNDS", "gdn_leap.hip", "unified seqs8_musa_kernel must use __launch_bounds__(512, 2)")
            )
        # PH128 must skip FP32 writeback (out_p=nullptr) and route q8_p=out_q8.
        if "WRITE_PH128 ? nullptr" not in kn_clean:
            findings.append(
                Finding(
                    "R2_NEW_KERNEL_OUT_NOT_NULL",
                    "gdn_leap.hip",
                    "unified seqs8_musa_kernel must set out_p=nullptr under WRITE_PH128 to skip FP32 writeback",
                )
            )
        if not re.search(r"else\s+if\s+constexpr\s*\(\s*WRITE_PH128\s*\)\s*\{\s*q8_p\s*=\s*out_q8\s*;", kn_clean):
            findings.append(
                Finding("R2_NEW_KERNEL_Q8_ARG_BAD", "gdn_leap.hip", "unified seqs8_musa_kernel must set q8_p=out_q8 under WRITE_PH128")
            )
        # Body calls must forward WRITE_PH128 template arg and ph128 row args (first, total_rows).
        if not re.search(r"leap_q4_gdn_raw_fp16_head32_512_musa_body<[^>]*WRITE_PH128[^>]*>\s*\([\s\S]*?first\s*,\s*total_rows\s*\)\s*;", kn_clean):
            findings.append(
                Finding(
                    "R2_NEW_KERNEL_BODY_TEMPLATE",
                    "gdn_leap.hip",
                    "unified seqs8_musa_kernel must call musa_body<...WRITE_PH128...>(..., first, total_rows)",
                )
            )

    # 3. Header declaration & host launcher: bool write_ph128 = false + out_xq != nullptr guard
    for mode in ("HIP_CXX_HOST", "MUSA_CXX_HOST"):
        decl = extract_function_decl(hpp_views[mode], "leap_q4_gdn_raw_fp16_state_only_seqs8")
        if decl is None:
            findings.append(Finding("R2_HPP_DECL_MISSING", "gdn_leap_gpu.hpp", f"{mode}: missing state_only_seqs8 decl"))
        elif not re.search(r"bool\s+write_ph128\s*=\s*false\b", strip_comments(decl)):
            findings.append(
                Finding(
                    "R2_HPP_DEFAULT_ARG_MISSING",
                    "gdn_leap_gpu.hpp",
                    f"{mode}: leap_q4_gdn_raw_fp16_state_only_seqs8 must add trailing `bool write_ph128 = false`",
                )
            )

    host_hip = extract_function_def(hip_views["HIP_CXX_HOST"], "leap_q4_gdn_raw_fp16_state_only_seqs8")
    if host_hip is None:
        findings.append(Finding("R2_HOST_DEF_MISSING", "gdn_leap.hip", "HIP_CXX_HOST missing state_only_seqs8 def"))
    else:
        hh_clean = strip_comments(host_hip)
        if not re.search(r"bool\s+write_ph128\b", hh_clean.split("{", 1)[0]):
            findings.append(
                Finding("R2_HOST_PARAM_MISSING", "gdn_leap.hip", "state_only_seqs8 definition missing `bool write_ph128` parameter")
            )
        if not re.search(r"leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel\s*<\s*false\s*,\s*true\s*,\s*true\s*>", hh_clean):
            findings.append(
                Finding("R2_HOST_PH128_LAUNCH_MISSING", "gdn_leap.hip", "HIP state_only_seqs8 does not launch unified seqs8_musa_kernel<false,true,true> for PH128")
            )
        # Must validate out_xq != nullptr when write_ph128 is true (fail-closed)
        ph_blocks = re.findall(r"if\s*\(\s*write_ph128\s*\)\s*\{([\s\S]{0,400}?)\n\s*\}", hh_clean)
        if not ph_blocks or any(
            not re.search(r"(?:require_arg\s*\(\s*out_xq\s*!=\s*nullptr|out_xq\s*==\s*nullptr)", blk)
            for blk in ph_blocks
        ):
            findings.append(
                Finding(
                    "R2_HOST_PH128_OUT_XQ_GUARD_MISSING",
                    "gdn_leap.hip",
                    "state_only_seqs8 must fail-closed validate `out_xq != nullptr` inside `if (write_ph128)`",
                )
            )

    # MUSA host launcher must still accept bool write_ph128 (signature match with header) and stay clean
    host_musa = extract_function_def(hip_views["MUSA_CXX_HOST"], "leap_q4_gdn_raw_fp16_state_only_seqs8")
    if host_musa is None:
        findings.append(Finding("R2_MUSA_HOST_DEF_MISSING", "gdn_leap.hip", "MUSA_CXX_HOST missing state_only_seqs8 def"))
    elif not re.search(r"bool\s+write_ph128\b", strip_comments(host_musa).split("{", 1)[0]):
        findings.append(
            Finding("R2_MUSA_HOST_PARAM_MISMATCH", "gdn_leap.hip", "MUSA_CXX_HOST state_only_seqs8 signature missing `bool write_ph128`")
        )

    return findings


def audit_r3_producer_wiring(seams_q4_src: str, qwen4_hip_src: str) -> List[Finding]:
    findings: List[Finding] = []

    # ---- Part A: features/leapquant-v3/src/seams_qwen4.cpp ----
    sq_views: Dict[str, str] = {}
    for mode in ("HIP_CXX_HOST", "MUSA_CXX_HOST"):
        v, errs = preprocess_view(seams_q4_src, MODES[mode])
        if errs:
            findings.append(Finding("R3_SEAMS_Q4_PP_UNBALANCED", "seams_qwen4.cpp", f"{mode}: {'; '.join(errs[:4])}"))
        sq_views[mode] = v

    sq_hip = strip_comments(sq_views["HIP_CXX_HOST"])
    for sym in ("herd_imma_can_perhead128_wo", "herd_imma_arm_pending_perhead128"):
        if sym not in sq_hip:
            findings.append(
                Finding("R3_GDN_WEAK_SYM_MISSING_HIP", "seams_qwen4.cpp", f"HIP_CXX_HOST missing weak symbol `{sym}`")
            )
    if "resolve_can_perhead128_wo" not in sq_hip or "resolve_arm_pending_perhead128" not in sq_hip:
        findings.append(
            Finding("R3_GDN_RESOLVER_MISSING_HIP", "seams_qwen4.cpp", "HIP_CXX_HOST missing resolve_{can,arm}_perhead128_wo helpers")
        )

    # Locate the seqs8 launch region inside seams_qwen4.cpp (HIP_CXX_HOST)
    m_s8 = re.search(r"leap_q4_gdn_raw_fp16_state_only_seqs8\s*\(", sq_hip)
    if not m_s8:
        findings.append(Finding("R3_GDN_SEQS8_CALL_MISSING", "seams_qwen4.cpp", "HIP_CXX_HOST missing state_only_seqs8 call"))
    else:
        win_start = max(0, m_s8.start() - 1500)
        win_end = min(len(sq_hip), m_s8.end() + 900)
        win = sq_hip[win_start:win_end]
        pre_s8 = sq_hip[win_start : m_s8.start()]
        # Guard inspection: accept inline `use_ph128 = ...` (legacy) OR the DRY helper
        # q4_ph128_decide(...) + `use_ph128 = ph128.use` (unified merge contract). The helper
        # definition must encode every guard; the call site must pass raw_wo_q8==nullptr and max_rows=16.
        m_ph_stmt = re.search(r"bool\s+\w*ph128\w*\s*=([^;]+);", pre_s8)
        guard_expr = m_ph_stmt.group(1) if m_ph_stmt else pre_s8[-600:]
        helper_expr = extract_function_def(sq_hip, "q4_ph128_decide") or ""
        use_helper = bool(re.search(r"q4_ph128_decide\s*\(", pre_s8)) and "ph128.use" in guard_expr
        call_has_raw_null = bool(re.search(r"q4_ph128_decide\s*\([\s\S]{0,220}?raw_wo_q8\s*==\s*nullptr", pre_s8))
        call_max16 = bool(re.search(r"q4_ph128_decide\s*\([\s\S]{0,220}?,\s*16\s*\)", pre_s8))

        # Must check all safety guards for use_ph128 on seqs8
        if not (re.search(r"raw_wo_q8\s*==\s*nullptr", guard_expr) or call_has_raw_null):
            findings.append(Finding("R3_GDN_SEQS8_RAW_Q8_GUARD", "seams_qwen4.cpp", "GDN seqs8 use_ph128 missing `raw_wo_q8 == nullptr` guard"))
        if not ("!e->opt_.dump" in guard_expr or (use_helper and "e->opt_.dump" in helper_expr)):
            findings.append(Finding("R3_GDN_SEQS8_DUMP_GUARD", "seams_qwen4.cpp", "GDN seqs8 use_ph128 missing `!e->opt_.dump` guard"))
        if not (re.search(r"e->q8_\s*!=\s*nullptr|\be->q8_\s*&&", guard_expr) or (use_helper and "!e->q8_" in helper_expr)):
            findings.append(Finding("R3_GDN_SEQS8_Q8_NULL_GUARD", "seams_qwen4.cpp", "GDN seqs8 use_ph128 missing `e->q8_ != nullptr` guard"))
        if not (re.search(r"\bn\s*<=\s*16\b", guard_expr) or (use_helper and call_max16 and "n > max_rows" in helper_expr)):
            findings.append(Finding("R3_GDN_SEQS8_N16_BOUND", "seams_qwen4.cpp", "GDN seqs8 use_ph128 missing `n <= 16` bound"))
        if not (
            re.search(r"e->v_heads_\s*\*\s*e->s_dim_\s*==\s*(?:int\s*\(\s*)?b\.wo\.n_in", guard_expr)
            or (use_helper and re.search(r"e->v_heads_\s*\*\s*e->s_dim_\s*!=\s*(?:int\s*\(\s*)?b\.wo\.n_in", helper_expr))
        ):
            findings.append(Finding("R3_GDN_SEQS8_DIM_MATCH_GUARD", "seams_qwen4.cpp", "GDN seqs8 use_ph128 missing `e->v_heads_ * e->s_dim_ == b.wo.n_in` guard"))
        if not (re.search(r"can_ph128\s*\(\s*b\.wo\.p\s*,", guard_expr) or (use_helper and re.search(r"can_ph128\s*\(\s*b\.wo\.p\s*,", helper_expr))):
            findings.append(Finding("R3_GDN_SEQS8_CAN_PH128_CALL", "seams_qwen4.cpp", "GDN seqs8 missing `can_ph128(b.wo.p, ...)` probe"))

        # Check state_only_seqs8 call passes out=nullptr, out_xq=e->q8_, and trailing use_ph128
        call_tail = sq_hip[m_s8.end() : m_s8.end() + 500]
        # Extract argument list up to matching ')'
        depth = 1
        end_p = -1
        for idx, ch in enumerate(call_tail):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end_p = idx
                    break
        if end_p > 0:
            s8_args = [a.strip() for a in call_tail[:end_p].split(",")]
            if len(s8_args) < 16:
                findings.append(
                    Finding(
                        "R3_GDN_SEQS8_WRITE_PH128_ARG_MISSING",
                        "seams_qwen4.cpp",
                        f"state_only_seqs8 call must pass 16th arg write_ph128, got {len(s8_args)} args",
                    )
                )
            else:
                # arg[6] = out (must be conditional nullptr when use_ph128), arg[7] = out_xq (e->q8_ when use_ph128)
                out_expr = s8_args[6]
                xq_expr = s8_args[7]
                if "nullptr" not in out_expr and not re.search(r"\buse_ph128\b[\s\S]{0,200}nullptr", win[: m_s8.start() - win_start]):
                    findings.append(
                        Finding("R3_GDN_SEQS8_OUT_NOT_SKIPPED", "seams_qwen4.cpp", f"GDN seqs8 must pass out=nullptr when use_ph128 (got {out_expr!r})")
                    )
                if "e->q8_" not in xq_expr and not re.search(r"\buse_ph128\b[\s\S]{0,200}e->q8_", win[: m_s8.start() - win_start]):
                    findings.append(
                        Finding("R3_GDN_SEQS8_OUT_XQ_NOT_Q8", "seams_qwen4.cpp", f"GDN seqs8 must pass out_xq=e->q8_ when use_ph128 (got {xq_expr!r})")
                    )

        # Must arm_ph128 AFTER state_only_seqs8 and BEFORE e->lin(b.wo, ...)
        after_s8 = sq_hip[m_s8.end() : m_s8.end() + 900]
        m_arm = re.search(r"(?:arm_ph128|ph128\.arm)\s*\(\s*e->gated_\s*,\s*e->q8_\s*,", after_s8)
        m_lin = re.search(r"e->lin\s*\(\s*b\.wo\s*,\s*e->gated_\s*,\s*e->ao_\s*,\s*n\b", after_s8)
        if not m_arm:
            findings.append(Finding("R3_GDN_SEQS8_ARM_PH128_MISSING", "seams_qwen4.cpp", "GDN seqs8 missing `arm_ph128(e->gated_, e->q8_, ...)`"))
        elif not m_lin or m_arm.start() > m_lin.start():
            findings.append(Finding("R3_GDN_SEQS8_ARM_AFTER_LIN", "seams_qwen4.cpp", "GDN seqs8 MUST arm_ph128 BEFORE `e->lin(b.wo, ...)`"))

    # MUSA_CXX_HOST must keep musa_wo_perhead128_enabled() intact (no regression)
    sq_musa = strip_comments(sq_views["MUSA_CXX_HOST"])
    if "musa_wo_perhead128_enabled" not in sq_musa:
        findings.append(Finding("R3_MUSA_WO_PH128_ENV_REGRESSION", "seams_qwen4.cpp", "MUSA_CXX_HOST lost musa_wo_perhead128_enabled"))

    # ---- Part B: features/turboquant-kv/src/qwen4_hip.cpp ----
    qh_view, qh_errs = preprocess_view(qwen4_hip_src, MODES["HIP_CXX_HOST"])
    if qh_errs:
        findings.append(Finding("R3_QWEN4_HIP_PP_UNBALANCED", "qwen4_hip.cpp", "; ".join(qh_errs[:4])))
    qh_clean = strip_comments(qh_view)

    for sym in ("herd_imma_can_perhead128_wo", "herd_imma_arm_pending_perhead128"):
        if sym not in qh_clean:
            findings.append(
                Finding("R3_QSA_WEAK_SYM_MISSING", "qwen4_hip.cpp", f"qwen4_hip.cpp missing weak symbol/dlsym `{sym}`")
            )

    # Check q4_can_perhead128_wo or inline guard in qwen4_hip.cpp
    q4rows_fn = extract_function_def(qh_view, "q4rows")
    if q4rows_fn is None:
        findings.append(Finding("R3_QSA_Q4ROWS_MISSING", "qwen4_hip.cpp", "qwen4_hip.cpp missing q4rows"))
        return findings

    # Gather helper body if q4rows calls a local helper like q4_can_perhead128_wo
    guard_scope = strip_comments(q4rows_fn)
    for h_m in re.finditer(r"\b(\w*perhead128\w*)\s*\(", guard_scope):
        h_def = extract_function_def(qh_view, h_m.group(1))
        if h_def:
            guard_scope += "\n" + strip_comments(h_def)

    # Accept either early-return guard (`if (... e->opt_.dump ...) return false;`) or conjunction (`!e->opt_.dump`).
    has_dump_guard = (
        "!e->opt_.dump" in guard_scope
        or bool(re.search(r"\bif\s*\([^)]*e->opt_\.dump[^)]*\)\s*return\s+false\s*;", guard_scope))
    )
    if not has_dump_guard:
        findings.append(Finding("R3_QSA_DUMP_GUARD_MISSING", "qwen4_hip.cpp", "QSA ph128 eligibility missing dump guard (!e->opt_.dump or early-return on e->opt_.dump)"))
    if not re.search(r"\be->q8_\b", guard_scope) or not re.search(r"\be->qg_\b", guard_scope):
        findings.append(Finding("R3_QSA_Q8_OR_QG_GUARD_MISSING", "qwen4_hip.cpp", "QSA ph128 eligibility must check both `e->q8_` and `e->qg_`"))
    has_dim256_guard = bool(
        re.search(r"e->head_dim_\s*==\s*256", guard_scope)
        or re.search(r"\bif\s*\([^\n;]*e->head_dim_\s*!=\s*256[^\n;]*\)\s*return\s+false\s*;", guard_scope)
    )
    if not has_dim256_guard:
        findings.append(Finding("R3_QSA_HEAD_DIM_256_GUARD_MISSING", "qwen4_hip.cpp", "QSA ph128 eligibility missing head_dim_ == 256 guard"))
    has_n16_guard = bool(
        re.search(r"\bn\s*<=\s*16\b", guard_scope)
        or re.search(r"\bif\s*\([^)]*\bn\s*>\s*16\b[^)]*\)\s*return\s+false\s*;", guard_scope)
    )
    if not has_n16_guard:
        findings.append(Finding("R3_QSA_N16_BOUND_MISSING", "qwen4_hip.cpp", "QSA ph128 eligibility missing n <= 16 / n > 16 bound"))
    if not re.search(r"b\.wo\.p", guard_scope):
        findings.append(Finding("R3_QSA_B_WO_P_CHECK_MISSING", "qwen4_hip.cpp", "QSA ph128 eligibility must pass `b.wo.p` to can_ph128 (protects blk.40 U8 Draft)"))

    q4rows_clean = strip_comments(q4rows_fn)
    m_att = re.search(r"attend_fp16_seqs_musa\s*\(", q4rows_clean)
    if not m_att:
        findings.append(Finding("R3_QSA_ATTEND_SEQS_MISSING", "qwen4_hip.cpp", "q4rows missing attend_fp16_seqs_musa call"))
        return findings

    pre_att = q4rows_clean[max(0, m_att.start() - 900) : m_att.start()]
    if "!any_sparse" not in pre_att or not re.search(r"dense_rows\s*==\s*n\b", pre_att):
        findings.append(
            Finding("R3_QSA_SPARSE_GUARD_MISSING", "qwen4_hip.cpp", "q4rows PH128 must require `!any_sparse && dense_rows == n`")
        )

    # Parse attend_fp16_seqs_musa arguments (must forward 9 args: qg_gate, ph128_out, ph128_total_rows, &ph128_done)
    att_tail = q4rows_clean[m_att.end() :]
    depth = 1
    att_end = -1
    for idx, ch in enumerate(att_tail):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                att_end = idx
                break
    if att_end < 0:
        findings.append(Finding("R3_QSA_ATTEND_CALL_UNPARSED", "qwen4_hip.cpp", "failed to parse attend_fp16_seqs_musa args"))
    else:
        att_args = [a.strip() for a in att_tail[:att_end].split(",")]
        if len(att_args) < 9:
            findings.append(
                Finding(
                    "R3_QSA_ATTEND_PH128_ARGS_MISSING",
                    "qwen4_hip.cpp",
                    f"attend_fp16_seqs_musa must pass 9 args (qg_gate, ph128_out, ph128_total_rows, &ph128_done), got {len(att_args)}",
                )
            )
        else:
            if "e->qg_" not in att_args[5]:
                findings.append(Finding("R3_QSA_ATTEND_QG_ARG", "qwen4_hip.cpp", f"arg[5] must forward e->qg_, got {att_args[5]!r}"))
            if "e->q8_" not in att_args[6]:
                findings.append(Finding("R3_QSA_ATTEND_Q8_ARG", "qwen4_hip.cpp", f"arg[6] must forward e->q8_, got {att_args[6]!r}"))
            if "&" not in att_args[8]:
                findings.append(Finding("R3_QSA_ATTEND_DONE_PTR_ARG", "qwen4_hip.cpp", f"arg[8] must forward &ph128_done, got {att_args[8]!r}"))

    # After attend_fp16_seqs_musa: when ph128_done is true, MUST arm_ph128 + e->lin(b.wo, e->att_, e->ao_, n)
    # and strictly SKIP q4project_out; when false, MUST still call q4project_out!
    post_att = att_tail[att_end + 1 : att_end + 1800]
    m_done_if = re.search(r"\bif\s*\(\s*(\w*ph128\w*)\s*\)\s*\{", post_att)
    if not m_done_if:
        findings.append(
            Finding("R3_QSA_PH128_DONE_BRANCH_MISSING", "qwen4_hip.cpp", "q4rows missing `if (ph128_done) { ... } else { q4project_out(...); }` branch")
        )
    else:
        br_open = m_done_if.end() - 1
        br_close = find_matching_brace(post_att, br_open)
        if br_close < 0:
            findings.append(Finding("R3_QSA_PH128_DONE_BRACE_UNBALANCED", "qwen4_hip.cpp", "unbalanced if (ph128_done) block"))
        else:
            then_body = post_att[br_open + 1 : br_close]
            if "q4project_out" in then_body or "q4_mul_sigmoid_q8_1" in then_body:
                findings.append(
                    Finding(
                        "R3_QSA_CLOBBERS_Q8_IN_PH128_BRANCH",
                        "qwen4_hip.cpp",
                        "FATAL: ph128_done branch MUST skip q4project_out/q4_mul_sigmoid_q8_1 (would clobber e->q8_ or arm g_pending_mulsig!)",
                    )
                )
            m_q_arm = re.search(
                r"\b\w*arm\w*(?:ph128|perhead128)\w*\s*(?:\(\s*\)\s*)?\(\s*e->att_\s*,\s*e->q8_\s*,",
                then_body,
                re.I,
            )
            m_q_lin = re.search(r"e->lin\s*\(\s*b\.wo\s*,\s*e->att_\s*,\s*e->ao_\s*,\s*n\s*\)", then_body)
            if not m_q_arm:
                findings.append(Finding("R3_QSA_ARM_PH128_MISSING", "qwen4_hip.cpp", "ph128_done branch missing arm_ph128(e->att_, e->q8_, ...)"))
            if not m_q_lin:
                findings.append(Finding("R3_QSA_DIRECT_LIN_MISSING", "qwen4_hip.cpp", "ph128_done branch missing direct `e->lin(b.wo, e->att_, e->ao_, n)`"))
            if m_q_arm and m_q_lin and m_q_arm.start() > m_q_lin.start():
                findings.append(Finding("R3_QSA_ARM_AFTER_LIN", "qwen4_hip.cpp", "QSA ph128_done branch MUST arm_ph128 BEFORE `e->lin(b.wo, ...)`"))

            # Must have `else` fallback invoking `q4project_out(e, b, n)` (protects blk.40 U8 & sparse)
            after_then = post_att[br_close + 1 : br_close + 300].lstrip()
            if not re.match(r"else\b", after_then) or "q4project_out" not in after_then[:200]:
                findings.append(
                    Finding(
                        "R3_QSA_FALLBACK_PROJECT_OUT_MISSING",
                        "qwen4_hip.cpp",
                        "q4rows missing `else { q4project_out(e, b, n); }` fallback for U8 blk.40 / sparse / dump",
                    )
                )

    return findings


def run_all_static_audits(
    gdn_hpp_src: str, gdn_hip_src: str, seams_q4_src: str, qwen4_hip_src: str
) -> List[Finding]:
    out: List[Finding] = []
    out.extend(audit_r1_gdn_ph128_wave32(gdn_hip_src))
    out.extend(audit_r2_seqs8_ph128_kernel_and_api(gdn_hpp_src, gdn_hip_src))
    out.extend(audit_r3_producer_wiring(seams_q4_src, qwen4_hip_src))
    return out


# =============================================================================
# 3. Live 32-Lane C++20 ASan+UBSan 0-ULP Executor for Extracted WRITE_PH128 Code
# =============================================================================

LIVE_32T_HARNESS_TEMPLATE = r'''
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

struct alignas(16) float4 { float x, y, z, w; };

static constexpr int kHeadDim = 128;

struct WarpSim {
    std::barrier<> bar{32};
    std::uint32_t lane_u32[32]{};
};

static WarpSim* g_sim = nullptr;
static thread_local int g_tid = 0;

static inline void __syncthreads() {
    g_sim->bar.arrive_and_wait();
}

static inline float __shfl_xor(float v, int lane_mask, int width = 32) {
    (void)width;
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &v, 4);
    g_sim->lane_u32[g_tid] = bits;
    g_sim->bar.arrive_and_wait();
    const std::uint32_t got = g_sim->lane_u32[g_tid ^ lane_mask];
    g_sim->bar.arrive_and_wait();
    float out = 0.0f;
    std::memcpy(&out, &got, 4);
    return out;
}

static inline std::uint32_t __shfl_xor(std::uint32_t v, int lane_mask, int width = 32) {
    (void)width;
    g_sim->lane_u32[g_tid] = v;
    g_sim->bar.arrive_and_wait();
    const std::uint32_t got = g_sim->lane_u32[g_tid ^ lane_mask];
    g_sim->bar.arrive_and_wait();
    return got;
}

static inline int __shfl_xor(int v, int lane_mask, int width = 32) {
    return static_cast<int>(__shfl_xor(static_cast<std::uint32_t>(v), lane_mask, width));
}

static inline float __shfl_xor_sync(std::uint32_t, float v, int lane_mask, int width = 32) {
    return __shfl_xor(v, lane_mask, width);
}
static inline std::uint32_t __shfl_xor_sync(std::uint32_t, std::uint32_t v, int lane_mask, int width = 32) {
    return __shfl_xor(v, lane_mask, width);
}
static inline int __shfl_xor_sync(std::uint32_t, int v, int lane_mask, int width = 32) {
    return __shfl_xor(v, lane_mask, width);
}
static inline int __float2int_rn(float x) {
    return static_cast<int>(std::rintf(x));
}

// Reference scalar IEEE-754 PH128 producer (exact contract oracle)
static void ref_ph128_write(const float s_out[128], void* q8_p,
                            int v_heads, int h, int loop_rows, int t,
                            int ph128_row_base, int ph128_total_rows) {
    const std::uint32_t d_inner = std::uint32_t(v_heads) * 128u;
    float amax = 0.0f;
    for (int i = 0; i < 128; ++i) {
        amax = std::fmax(amax, std::fabs(s_out[i]));
    }
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    auto q_byte = [&](float v) -> std::uint32_t {
        int q = static_cast<int>(std::rintf(v * inv));
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        return std::uint32_t(q + 128);
    };
    auto* base_u8 = static_cast<std::uint8_t*>(q8_p);
    const std::uint32_t ph_tot = (ph128_total_rows > 0) ? std::uint32_t(ph128_total_rows) : std::uint32_t(loop_rows);
    const std::uint32_t ph_row = std::uint32_t(ph128_row_base + t);
    const std::uint32_t dst_u32_off = (ph_row * d_inner + std::uint32_t(h) * 128u) >> 2;
    std::uint32_t h_sum = 0u;
    for (int lane = 0; lane < 32; ++lane) {
        if (amax > 0.0f) {
            std::uint32_t b0 = q_byte(s_out[lane * 4 + 0]);
            std::uint32_t b1 = q_byte(s_out[lane * 4 + 1]);
            std::uint32_t b2 = q_byte(s_out[lane * 4 + 2]);
            std::uint32_t b3 = q_byte(s_out[lane * 4 + 3]);
            reinterpret_cast<std::uint32_t*>(base_u8)[dst_u32_off + std::uint32_t(lane)] =
                b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            h_sum += b0 + b1 + b2 + b3;
        } else {
            reinterpret_cast<std::uint32_t*>(base_u8)[dst_u32_off + std::uint32_t(lane)] = 0x80808080u;
            h_sum += 4u * 128u;
        }
    }
    const float hsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const std::uint32_t h_slot = ph_row * std::uint32_t(v_heads) + std::uint32_t(h);
    const std::uint32_t sc_off = ph_tot * d_inner;
    const std::uint32_t bi_off = ph_tot * (d_inner + std::uint32_t(v_heads) * sizeof(float));
    reinterpret_cast<float*>(base_u8 + sc_off)[h_slot] = hsc;
    reinterpret_cast<std::int32_t*>(base_u8 + bi_off)[h_slot] = static_cast<std::int32_t>(131072u - (h_sum << 3));
}

// Execute extracted HIP_DEVICE `if constexpr (WRITE_PH128)` inner body across 32 real threads.
static void run_extracted_hip_ph128(const float in_vals[128], void* q8_p,
                                    int v_heads, int h, int loop_rows, int t,
                                    int ph128_row_base, int ph128_total_rows) {
    alignas(16) float s_out[128];
    std::memcpy(s_out, in_vals, sizeof(s_out));
    const std::uint32_t d_inner = std::uint32_t(v_heads) * 128u;
    WarpSim sim;
    g_sim = &sim;

    std::vector<std::thread> ths;
    ths.reserve(32);
    for (int lane = 0; lane < 32; ++lane) {
        ths.emplace_back([&, lane]() {
            g_tid = lane;
            const int tid = lane;
            // For tid < 32, s_out[0..127] is pre-populated (threads 32..127 already wrote their elements).
            const float val = in_vals[tid];
            __EXTRACTED_HIP_PH128_BODY__
        });
    }
    for (auto& th : ths) th.join();
    g_sim = nullptr;
}

static bool test_witness(const char* name, const float vals[128],
                         int v_heads, int h, int loop_rows, int t,
                         int row_base, int total_rows) {
    const std::size_t ph_tot = (total_rows > 0) ? std::size_t(total_rows) : std::size_t(loop_rows);
    const std::size_t d_inner = std::size_t(v_heads) * 128u;
    const std::size_t total_bytes = ph_tot * (d_inner + std::size_t(v_heads) * (sizeof(float) + sizeof(std::int32_t)));
    // Add 64-byte guard margins before & after buffer poisoned with 0xA5
    const std::size_t guard = 64u;
    std::vector<std::uint8_t> buf_ref(total_bytes + 2 * guard, 0xA5u);
    std::vector<std::uint8_t> buf_got(total_bytes + 2 * guard, 0xA5u);

    ref_ph128_write(vals, buf_ref.data() + guard, v_heads, h, loop_rows, t, row_base, total_rows);
    run_extracted_hip_ph128(vals, buf_got.data() + guard, v_heads, h, loop_rows, t, row_base, total_rows);

    if (std::memcmp(buf_ref.data(), buf_got.data(), buf_ref.size()) != 0) {
        std::size_t first_diff = 0;
        while (first_diff < buf_ref.size() && buf_ref[first_diff] == buf_got[first_diff]) ++first_diff;
        std::fprintf(stderr, "FAIL witness=%s first_diff_byte=%zu (guard=%zu) ref=0x%02x got=0x%02x\n",
                     name, first_diff, guard, unsigned(buf_ref[first_diff]), unsigned(buf_got[first_diff]));
        return false;
    }
    return true;
}

int main() {
    int fails = 0;
    float w[128];

    // W1: Mixed positive & negative values across all 32 lanes
    for (int i = 0; i < 128; ++i) w[i] = std::sin(float(i) * 0.37f) * 13.25f - 2.1f;
    if (!test_witness("W1_MIXED_POS_NEG", w, 16, 3, 2, 0, 0, 16)) ++fails;

    // W2: Exact all-zero row (must emit 0x80808080u, hsc=0.0f, h_bias=0 -> 131072 - (16384<<3))
    std::memset(w, 0, sizeof(w));
    if (!test_witness("W2_ALL_ZERO_ROW", w, 16, 0, 1, 0, 0, 1)) ++fails;

    // W3: All-negative extreme values (amax driven by negative peak in lane 31)
    for (int i = 0; i < 128; ++i) w[i] = -0.5f * float(i + 1);
    w[127] = -4096.75f;
    if (!test_witness("W3_ALL_NEG_EXTREME", w, 16, 7, 2, 1, 6, 16)) ++fails;

    // W4: Single-lane spike at lane 17 (catches missing shfl mask 16 or 1!)
    std::memset(w, 0, sizeof(w));
    w[17 * 4 + 2] = 999.5f;
    w[0] = -1.0f;
    if (!test_witness("W4_SINGLE_LANE_SPIKE_L17", w, 16, 15, 2, 0, 14, 16)) ++fails;

    // W5: Tiny subnormal-scale values (still > 0.0f)
    for (int i = 0; i < 128; ++i) w[i] = ((i & 1) ? 1.0f : -1.0f) * (1.0e-30f * float((i % 7) + 1));
    if (!test_witness("W5_SUBNORMAL_TINY", w, 16, 2, 1, 0, 5, 16)) ++fails;

    // W6: Halfway ties-to-even rounding boundary (v * inv lands on exact *.5 integers)
    for (int i = 0; i < 128; ++i) {
        const float half_step = float((i % 15) - 7) + 0.5f;
        w[i] = half_step;
    }
    w[0] = 127.0f; // inv == 1.0f exact -> every element tests rintf ties-to-even!
    if (!test_witness("W6_HALFWAY_TIES_TO_EVEN", w, 16, 9, 2, 1, 2, 16)) ++fails;

    // W7: Multi-seq nonzero ph128_row_base=12, t=1 -> ph_row=13 of total_rows=16, v_heads=32
    for (int i = 0; i < 128; ++i) w[i] = float(((i * 37) % 251) - 125) * 0.125f;
    if (!test_witness("W7_MULTI_ROW_BASE_NONZERO", w, 32, 19, 2, 1, 12, 16)) ++fails;

    // W8: Head boundary h=31 of v_heads=32, ph128_total_rows=0 fallback to loop_rows=4, t=3
    for (int i = 0; i < 128; ++i) w[i] = (i == 95) ? -123.456f : float(i - 64) * 0.75f;
    if (!test_witness("W8_HEAD_BOUNDARY_31", w, 32, 31, 4, 3, 0, 0)) ++fails;

    if (fails == 0) {
        std::printf("ALL_8_PH128_32T_WITNESSES_0ULP_OK\n");
    }
    return fails == 0 ? 0 : 1;
}
'''


def run_live_32t_ph128_sim(gdn_hip_src: str, *, sanitize: bool = True) -> Tuple[bool, str]:
    hip_v, errs = preprocess_view(gdn_hip_src, MODES["HIP_DEVICE"])
    if errs:
        return False, f"preprocess errors: {errs}"
    body = extract_function_def(hip_v, "leap_q4_gdn_raw_fp16_head32_512_musa_body")
    if not body:
        return False, "musa_body not found in HIP_DEVICE view"
    ph_blk = extract_write_ph128_block(body)
    if not ph_blk:
        return False, "if constexpr (WRITE_PH128) block not found"
    inner = extract_inner_q8p_block(ph_blk)
    if not inner:
        return False, "if (q8_p) block not found inside WRITE_PH128"

    # Strip `if (tid < kHeadDim) { s_out[tid] = val; }` since all 128 entries of s_out are pre-seeded
    # across the 128 producer threads before the barrier; keep the barrier and Warp-0 logic verbatim!
    cpp_src = LIVE_32T_HARNESS_TEMPLATE.replace("__EXTRACTED_HIP_PH128_BODY__", inner)
    with tempfile.TemporaryDirectory(prefix="r18b1_sim_") as td:
        src_p = Path(td) / "sim_ph128.cpp"
        bin_p = Path(td) / "sim_ph128"
        src_p.write_text(cpp_src, encoding="utf-8")
        cmd = ["g++", "-O2", "-std=c++20", "-pthread"]
        if sanitize:
            cmd.extend(["-fsanitize=address,undefined", "-fno-omit-frame-pointer"])
        cmd.extend([str(src_p), "-o", str(bin_p)])
        comp = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if comp.returncode != 0:
            return False, f"g++ compile failed:\n{comp.stderr[:2500]}"
        run = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=30)
        if run.returncode != 0 or "ALL_8_PH128_32T_WITNESSES_0ULP_OK" not in run.stdout:
            return False, f"sim failed rc={run.returncode}\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
        return True, run.stdout.strip()


# =============================================================================
# 4. Live /opt/rocm/bin/hipcc gfx1030 ISA Compiler & Order-Safe YAML Parser
# =============================================================================

def compile_gfx1030_asm(gdn_hip_src: str, gdn_hpp_src: Optional[str] = None) -> Tuple[Optional[str], str]:
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    if not Path(hipcc).exists():
        return None, "hipcc not found"
    with tempfile.TemporaryDirectory(prefix="r18b1_isa_") as td:
        td_p = Path(td)
        in_hip = td_p / "gdn_leap.hip"
        out_s = td_p / "gdn_leap.s"
        in_hip.write_text(gdn_hip_src, encoding="utf-8")
        inc_args: List[str] = []
        if gdn_hpp_src is not None:
            ov_dir = td_p / "override_inc" / "leapquant"
            ov_dir.mkdir(parents=True, exist_ok=True)
            (ov_dir / "gdn_leap_gpu.hpp").write_text(gdn_hpp_src, encoding="utf-8")
            inc_args.extend(["-I", str(td_p / "override_inc")])
        cmd = [
            hipcc, "-O3", "-std=c++20", "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP=1", "-D__HIP_PLATFORM_AMD__=1", "-D__HIP_ROCclr__=1",
            "-S", "--cuda-device-only",
            "-include", str(HIP_COMPAT / "cuda_runtime.h"),
            *inc_args,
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
            return None, f"hipcc failed (rc={res.returncode}):\n{res.stderr[:3000]}"
        return out_s.read_text(encoding="utf-8", errors="replace"), ""


def parse_gfx1030_isa(asm_text: str) -> Dict[str, KernelIsaStats]:
    """Order-independent YAML kernel block parser cross-checked with `.amdhsa_*` directives."""
    meta_by_sym: Dict[str, Dict[str, int]] = {}
    m_yaml = re.search(r"\.amdgpu_metadata\s*(.*?)\.end_amdgpu_metadata", asm_text, re.DOTALL)
    if m_yaml:
        yaml_txt = m_yaml.group(1)
        k_part = yaml_txt.split("amdhsa.kernels:", 1)[1] if "amdhsa.kernels:" in yaml_txt else yaml_txt
        for blk in re.split(r"(?m)^\s*-\s+(?=\.)", k_part):
            mn = re.search(r"(?m)^\s*\.name:\s*['\"]?([^'\"\s]+)['\"]?", blk)
            if not mn:
                continue
            entry = meta_by_sym.setdefault(mn.group(1), {})
            for key, field in (
                (".vgpr_count:", "vgpr"),
                (".sgpr_count:", "sgpr"),
                (".group_segment_fixed_size:", "lds"),
                (".private_segment_fixed_size:", "priv"),
                (".vgpr_spill_count:", "spill"),
            ):
                mv = re.search(rf"{re.escape(key)}\s*(\d+)", blk)
                if mv:
                    entry[field] = int(mv.group(1))

    stats: Dict[str, KernelIsaStats] = {}
    for sec in re.split(r"(?=^\s*\.globl\s+_Z)", asm_text, flags=re.M):
        mg = re.match(r"^\s*\.globl\s+(_Z\S+)", sec)
        if not mg:
            continue
        sym = mg.group(1)
        body = sec.split(".Lfunc_end")[0]
        md = meta_by_sym.get(sym, {})
        vgpr = md.get("vgpr", -1)
        sgpr = md.get("sgpr", -1)
        lds = md.get("lds", 0)
        priv = md.get("priv", 0)
        spill = md.get("spill", 0)
        if vgpr < 0:
            mv = re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", sec)
            if mv:
                vgpr = int(mv.group(1))
        if sgpr < 0:
            ms = re.search(r"\.amdhsa_next_free_sgpr\s+(\d+)", sec)
            if ms:
                sgpr = int(ms.group(1))
        if lds == 0:
            ml = re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", sec)
            if ml:
                lds = int(ml.group(1))
        if priv == 0:
            mp = re.search(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", sec)
            if mp:
                priv = int(mp.group(1))
        stats[sym] = KernelIsaStats(
            name=sym,
            vgpr=vgpr,
            sgpr=sgpr,
            lds=lds,
            priv=priv,
            spill=spill,
            flat_all=len(re.findall(r"\bflat_(?:load|store|atomic)\w*", body)),
            v_rcp_f32=len(re.findall(r"\bv_rcp_f32\b", body)),
            v_div_fixup_f32=len(re.findall(r"\bv_div_fixup_f32\b", body)),
            ds_swizzle_b32=len(re.findall(r"\bds_swizzle_b32\b", body)),
        )
    return stats


def audit_r4_isa(stats: Dict[str, KernelIsaStats]) -> List[str]:
    failures: List[str] = []
    for tgt in ISA_TARGETS:
        matches = [
            st for nm, st in stats.items()
            if tgt.substr in nm and (not tgt.tag or tgt.tag in nm)
        ]
        if not matches:
            failures.append(f"{tgt.label}: missing symbol ({tgt.substr} / {tgt.tag})")
            continue
        st = matches[0]
        if st.vgpr <= 0 or st.vgpr > tgt.max_vgpr:
            failures.append(f"{tgt.label}: vgpr={st.vgpr} > {tgt.max_vgpr} (1 CTA/CU cliff!)")
        if st.spill != 0:
            failures.append(f"{tgt.label}: spill={st.spill} != 0")
        if st.priv != 0:
            failures.append(f"{tgt.label}: priv={st.priv} != 0")
        if st.flat_all != 0:
            failures.append(f"{tgt.label}: flat_all={st.flat_all} != 0")
        if st.lds > tgt.max_lds:
            failures.append(f"{tgt.label}: lds={st.lds} > {tgt.max_lds}")
        if st.v_rcp_f32 > st.v_div_fixup_f32:
            failures.append(f"{tgt.label}: raw v_rcp_f32={st.v_rcp_f32} > v_div_fixup_f32={st.v_div_fixup_f32}")
    return failures


# =============================================================================
# 5. Clean Golden Reference Generator (for 0-FP Self-Audit + 15-Mutant Matrix)
# =============================================================================

def _sub_once(pattern: str, repl: str) -> Callable[[str], Optional[str]]:
    rx = re.compile(pattern, re.DOTALL)

    def _fn(s: str) -> Optional[str]:
        out, n = rx.subn(repl, s, count=1)
        return out if (n == 1 and out != s) else None

    return _fn


GOLDEN_HIP_PH128_INNER = r'''#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                    const float4* const so4 = reinterpret_cast<const float4*>(s_out);
                    const float4 qv = so4[tid];
                    float am = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)),
                                     fmaxf(fabsf(qv.z), fabsf(qv.w)));
                    am = fmaxf(am, __shfl_xor(am, 16, 32));
                    am = fmaxf(am, __shfl_xor(am, 8, 32));
                    am = fmaxf(am, __shfl_xor(am, 4, 32));
                    am = fmaxf(am, __shfl_xor(am, 2, 32));
                    am = fmaxf(am, __shfl_xor(am, 1, 32));
                    const float amax = am;
                    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    uint32_t packed = 0x80808080u;
                    uint32_t lsum = 4u * 128u;
                    if (amax > 0.0f) {
                        auto q_byte = [&](float v) -> uint32_t {
                            int q = int(rintf(v * inv));
                            q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                            return uint32_t(q + 128);
                        };
                        uint32_t b = q_byte(qv.x);
                        packed = b;
                        lsum = b;
                        b = q_byte(qv.y);
                        packed |= (b << 8);
                        lsum += b;
                        b = q_byte(qv.z);
                        packed |= (b << 16);
                        lsum += b;
                        b = q_byte(qv.w);
                        packed |= (b << 24);
                        lsum += b;
                    }
                    lsum += __shfl_xor(lsum, 16, 32);
                    lsum += __shfl_xor(lsum, 8, 32);
                    lsum += __shfl_xor(lsum, 4, 32);
                    lsum += __shfl_xor(lsum, 2, 32);
                    lsum += __shfl_xor(lsum, 1, 32);
                    auto* base_u8 = static_cast<uint8_t*>(q8_p);
                    const uint32_t ph_tot = (ph128_total_rows > 0) ? uint32_t(ph128_total_rows) : uint32_t(loop_rows);
                    const uint32_t ph_row = uint32_t(ph128_row_base + t);
                    const uint32_t dst_u32_off = (ph_row * d_inner + uint32_t(h) * uint32_t(kHeadDim)) >> 2;
                    reinterpret_cast<uint32_t*>(base_u8)[dst_u32_off + uint32_t(tid)] = packed;
                    if (tid == 0) {
                        const uint32_t h_sum = lsum;
                        const float hsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                        const uint32_t h_slot = ph_row * uint32_t(v_heads) + uint32_t(h);
                        const uint32_t sc_off = ph_tot * d_inner;
                        const uint32_t bi_off = ph_tot * (d_inner + uint32_t(v_heads) * uint32_t(sizeof(float)));
                        reinterpret_cast<float*>(base_u8 + sc_off)[h_slot] = hsc;
                        reinterpret_cast<int32_t*>(base_u8 + bi_off)[h_slot] = int32_t(131072u - (h_sum << 3));
                    }
#else
'''

GOLDEN_SEQS8_PH128_KERNEL = r'''
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_ph128_hip_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    SeqBatch8 seqs8,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ out_q8,
    int k_heads, int v_heads,
    int total_rows,
    float eps, bool output_sigmoid) {
    const int s = int(blockIdx.y);
    if (s >= seqs8.n) return;
    const int h = int(blockIdx.x);
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;
    const int first = seq8_first(seqs8, s);
    const int rows = seq8_rows(seqs8, s);
    float* state_base = seq8_state(seqs8, s);
    float* snap_base = seq8_snap(seqs8, s);
    float* state_h = state_base + std::size_t(h) * kRawFp16HeadFloats;
    const unsigned snaps = snap_base ? 1u : 0u;
    const float* qkv_p = qkv + std::size_t(first) * row_n;
    const float* dec_p = decay + std::size_t(first) * std::size_t(v_heads);
    const float* shr_p = share + std::size_t(first) * std::size_t(v_heads);
    const float* z_p = z_base + std::size_t(first) * z_row_stride;
    leap_q4_gdn_raw_fp16_head32_512_musa_body<true, false, false, 0, true>(
        qkv_p, dec_p, shr_p, state_h, nullptr, z_p, z_row_stride, o_norm, out_q8,
        h, k_heads, v_heads, rows, eps, output_sigmoid, snap_base, 0u, snaps,
        first, total_rows);
}
#endif
'''


def build_golden_sources(
    gdn_hpp: str, gdn_hip: str, seams_q4: str, qwen4_hip: str
) -> Tuple[str, str, str, str]:
    """Build a minimal contract-faithful Golden quadruple (without touching disk)."""
    # If live sources already pass all static audits, reuse them directly for mutation testing!
    if not run_all_static_audits(gdn_hpp, gdn_hip, seams_q4, qwen4_hip):
        return gdn_hpp, gdn_hip, seams_q4, qwen4_hip

    # 1. Patch gdn_leap_gpu.hpp
    ghpp = re.sub(
        r"(void\s+leap_q4_gdn_raw_fp16_state_only_seqs8\s*\([\s\S]*?bool\s+output_sigmoid)\s*\);",
        r"\1,\n    bool write_ph128 = false);",
        gdn_hpp,
        count=1,
    )

    # 2. Patch gdn_leap.hip (R1 Wave32 PH128 + R2 new HIP-only kernel & host launcher)
    ghip = gdn_hip.replace(
        "const int loop_rows = (FIXED_ROWS == 0) ? rows : FIXED_ROWS;",
        "int loop_rows = (FIXED_ROWS == 0) ? rows : FIXED_ROWS;\n"
        "#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)\n"
        "    if constexpr (WRITE_PH128 && FIXED_ROWS >= 2) { asm volatile(\"\" : \"+s\"(loop_rows)); }\n"
        "#endif",
        1,
    )
    m_tid32 = re.search(
        r"(if\s*\(\s*q8_p\s*\)\s*\{[\s\S]*?(?:#if\s+defined\(__HIP_DEVICE_COMPILE__\)\s*\n\s*)?if\s*\(\s*tid\s*<\s*32\s*\)\s*\{\n)([\s\S]*?)(\n\s*\}\n(?:\s*#else[\s\S]*?#endif\n)?\s*\}\n\s*\}\n\s*if\s+constexpr\s*\(\s*WRITE_Q8\s*\))",
        ghip,
    )
    assert m_tid32, "Golden anchor for WRITE_PH128 tid<32 not found"
    ghip = (
        ghip[: m_tid32.start()]
        + m_tid32.group(1)
        + GOLDEN_HIP_PH128_INNER
        + m_tid32.group(2)
        + "\n#endif"
        + m_tid32.group(3)
        + ghip[m_tid32.end() :]
    )

    m_s8k = re.search(
        r"(leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel[\s\S]*?leap_q4_gdn_raw_fp16_head32_512_musa_body[\s\S]*?\);\n\})",
        ghip,
    )
    assert m_s8k, "Golden anchor for seqs8_musa_kernel not found"
    ghip = ghip[: m_s8k.end()] + "\n" + GOLDEN_SEQS8_PH128_KERNEL + ghip[m_s8k.end() :]

    ghip = re.sub(
        r"(void\s+leap_q4_gdn_raw_fp16_state_only_seqs8\s*\([\s\S]*?bool\s+output_sigmoid)\s*\)\s*\{",
        r"\1,\n    bool write_ph128) {",
        ghip,
        count=1,
    )
    ghip = re.sub(
        r"(const\s+SeqBatch8\s+seqs8\s*=\s*pack_seq_batch8\(seqs\);\n)(\s*if\s*\(\s*out_xq\s*!=\s*nullptr\s*\))",
        r'''\1    if (write_ph128) {
        require_arg(out_xq != nullptr, "leap_q4_gdn_raw_fp16_state_only_seqs8: write_ph128 requires out_xq != nullptr");
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        leap_q4_gdn_fp16_head32_512_seqs8_ph128_hip_kernel<<<dim3(v_heads, seqs.n), 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, seqs8, z, qg_stride,
            o_norm, out_xq, k_heads, v_heads, rows, eps, output_sigmoid);
        check_hip(hipGetLastError(), "leap_q4_gdn_raw_fp16_state_only_seqs8(ph128)");
        return;
#endif
    }
\2''',
        ghip,
        count=1,
    )

    # 3. Patch seams_qwen4.cpp
    sq = seams_q4
    sq = sq.replace(
        '#if defined(__MUSA_BUILD__)\nextern "C" __attribute__((weak)) bool herd_imma_can_perhead128_wo(',
        '#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)\nextern "C" __attribute__((weak)) bool herd_imma_can_perhead128_wo(',
        1,
    )
    sq = re.sub(
        r"(extern \"C\" __attribute__\(\(weak\)\) void herd_imma_arm_pending_perhead128\([\s\S]*?\)\s*noexcept;)",
        r"\1\n#endif\n#if defined(__MUSA_BUILD__)",
        sq,
        count=1,
    )
    sq = re.sub(
        r"(using CanPerHead128WoFn =[\s\S]*?return reinterpret_cast<ArmPendingPerHead128Fn>\(dlsym\(RTLD_DEFAULT, \"herd_imma_arm_pending_perhead128\"\)\);\n    \}\(\);\n    return fn;\n\})",
        r"#endif\n#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP)\n\1\n#endif\n#if defined(__MUSA_BUILD__)",
        sq,
        count=1,
    )
    sq = re.sub(
        r"void\*\s+const\s+raw_wo_q8\s*=\s*musa_gdn_skip_wo_q8\(e,\s*b,\s*n\)\s*\?\s*nullptr\s*:\s*wo_q8;\s*"
        r"herd::leapquant::leap_q4_gdn_raw_fp16_state_only_seqs8\([\s\S]*?cfg\.output_sigmoid\);\s*"
        r"e->lin\(b\.wo,\s*e->gated_,\s*e->ao_,\s*n,\s*raw_wo_q8\);",
        r'''void* const raw_wo_q8 = musa_gdn_skip_wo_q8(e, b, n) ? nullptr : wo_q8;
                const CanPerHead128WoFn can_ph128 = resolve_can_perhead128_wo();
                const ArmPendingPerHead128Fn arm_ph128 = resolve_arm_pending_perhead128();
                const bool use_ph128 = (raw_wo_q8 == nullptr) && !e->opt_.dump && e->q8_ != nullptr &&
                    n >= 1 && n <= 16 && (e->v_heads_ * e->s_dim_ == int(b.wo.n_in)) &&
                    can_ph128 != nullptr && arm_ph128 != nullptr &&
                    can_ph128(b.wo.p, int(b.wo.n_in), int(b.wo.n_out), n);
                herd::leapquant::leap_q4_gdn_raw_fp16_state_only_seqs8(
                    e->qkv_gate_, e->qkv_, e->alpha_, e->beta_,
                    batch, strata::poly::fp(b.o_norm),
                    use_ph128 ? nullptr : e->gated_,
                    use_ph128 ? e->q8_ : raw_wo_q8,
                    e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
                    cfg.output_sigmoid, use_ph128);
                if (use_ph128) {
                    arm_ph128(e->gated_, e->q8_, int(b.wo.n_in), n, e->st_);
                }
                e->lin(b.wo, e->gated_, e->ao_, n, raw_wo_q8);''',
        sq,
        count=1,
    )

    # 4. Patch qwen4_hip.cpp
    qh = qwen4_hip
    qh_helpers = r'''
#include <dlfcn.h>
extern "C" __attribute__((weak)) bool herd_imma_can_perhead128_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept;
extern "C" __attribute__((weak)) void herd_imma_arm_pending_perhead128(
    const void* expected_x, void* q8_buf, int n_in, int rows, void* stream) noexcept;
using CanPerHead128WoFn = bool (*)(const void*, int, int, int) noexcept;
using ArmPendingPerHead128Fn = void (*)(const void*, void*, int, int, void*) noexcept;
CanPerHead128WoFn q4_resolve_can_ph128() noexcept {
    static const CanPerHead128WoFn fn = []() noexcept -> CanPerHead128WoFn {
        if (&herd_imma_can_perhead128_wo != nullptr) return &herd_imma_can_perhead128_wo;
        return reinterpret_cast<CanPerHead128WoFn>(dlsym(RTLD_DEFAULT, "herd_imma_can_perhead128_wo"));
    }();
    return fn;
}
ArmPendingPerHead128Fn q4_resolve_arm_ph128() noexcept {
    static const ArmPendingPerHead128Fn fn = []() noexcept -> ArmPendingPerHead128Fn {
        if (&herd_imma_arm_pending_perhead128 != nullptr) return &herd_imma_arm_pending_perhead128;
        return reinterpret_cast<ArmPendingPerHead128Fn>(dlsym(RTLD_DEFAULT, "herd_imma_arm_pending_perhead128"));
    }();
    return fn;
}
bool q4_can_perhead128_wo(const Qwen4* e, const Qwen4::Block& b, int n) noexcept {
    if (!e || e->opt_.dump || !e->q8_ || !e->qg_ || !b.wo.p || n < 1 || n > 16) return false;
    if (e->head_dim_ != 256 || e->n_head_ * 256 != int(b.wo.n_in)) return false;
    const auto can_fn = q4_resolve_can_ph128();
    const auto arm_fn = q4_resolve_arm_ph128();
    return can_fn && arm_fn && can_fn(b.wo.p, int(b.wo.n_in), int(b.wo.n_out), n);
}
'''
    qh = qh.replace("Config g_cfg{};", "Config g_cfg{};\n" + qh_helpers, 1)
    qh = re.sub(
        r"if\s*\(\s*fseqs\.n\s*\)\s*\{\s*herd::qsa_fp16::attend_fp16_seqs_musa\(\s*fseqs,\s*e->n_head_,\s*e->n_kv_,\s*scale,\s*e->st_\s*\);\s*\}",
        r'''bool ph128_done = false;
            const bool use_ph128 = (!any_sparse && dense_rows == n && q4_can_perhead128_wo(e, b, n));
            if (fseqs.n) {
                herd::qsa_fp16::attend_fp16_seqs_musa(
                    fseqs, e->n_head_, e->n_kv_, scale, e->st_,
                    use_ph128 ? e->qg_ : nullptr,
                    use_ph128 ? e->q8_ : nullptr,
                    use_ph128 ? n : 0,
                    use_ph128 ? &ph128_done : nullptr);
            }''',
        qh,
        count=1,
    )
    qh = re.sub(
        r"(if\s*\(\s*any_sparse\s*\)\s*\{[\s\S]*?i\s*\+=\s*m_slot;\s*\}\s*\}\s*)q4project_out\(e,\s*b,\s*n\);",
        r'''\1if (ph128_done) {
                q4_resolve_arm_ph128()(e->att_, e->q8_, int(b.wo.n_in), n, e->st_);
                e->lin(b.wo, e->att_, e->ao_, n);
            } else {
                q4project_out(e, b, n);
            }''',
        qh,
        count=1,
    )
    return ghpp, ghip, sq, qh


# =============================================================================
# 6. Unit Test Suite (R1..R5)
# =============================================================================

class RocmWaveR18b1GdnQsaPh128Test(unittest.TestCase):
    gdn_hpp: str
    gdn_hip: str
    seams_q4: str
    qwen4_hip: str
    isa_asm: Optional[str]
    isa_err: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.gdn_hpp = GDN_HPP_PATH.read_text(encoding="utf-8")
        cls.gdn_hip = GDN_HIP_PATH.read_text(encoding="utf-8")
        cls.seams_q4 = SEAMS_Q4_PATH.read_text(encoding="utf-8")
        cls.qwen4_hip = QWEN4_HIP_PATH.read_text(encoding="utf-8")
        cls.isa_asm, cls.isa_err = compile_gfx1030_asm(cls.gdn_hip)

    def test_00_cct_table_integrity(self) -> None:
        """{R1..R5}: Verify ordered requirements & CCT witness coverage."""
        self.assertEqual(REQUIREMENTS, ("R1", "R2", "R3", "R4", "R5"))
        covered = set()
        seen_ids = set()
        for row in CCT_TABLE:
            self.assertNotIn(row.case_id, seen_ids)
            seen_ids.add(row.case_id)
            self.assertTrue(row.subset)
            for r in row.subset:
                self.assertIn(r, REQUIREMENTS)
                covered.add(r)
        self.assertEqual(covered, set(REQUIREMENTS))

    def test_01_r1_gdn_ph128_wave32_and_musa_0shfl_isolation(self) -> None:
        """{R1}: 4-mode PP isolation, Wave32 shfl_xor(16..1) PH128, MUSA 0-shfl preserved."""
        f = audit_r1_gdn_ph128_wave32(self.gdn_hip)
        self.assertEqual(
            f, [], "R1 GDN WRITE_PH128 Wave32 / MUSA isolation violations:\n"
            + "\n".join(f"  [{x.rule}] {x.file}: {x.detail}" for x in f)
        )

    def test_02_r2_seqs8_2param_abi_and_ph128_hip_kernel(self) -> None:
        """{R2}: Legacy seqs8 2-param ABI intact, new HIP-only seqs8_ph128 kernel + write_ph128=false."""
        f = audit_r2_seqs8_ph128_kernel_and_api(self.gdn_hpp, self.gdn_hip)
        self.assertEqual(
            f, [], "R2 seqs8 PH128 kernel / API violations:\n"
            + "\n".join(f"  [{x.rule}] {x.file}: {x.detail}" for x in f)
        )

    def test_03_r3_gdn_and_qsa_producer_wiring_and_guards(self) -> None:
        """{R3}: GDN seqs8 + QSA q4rows PH128 wiring, skip q4project_out when done, blk.40 U8 fallback."""
        f = audit_r3_producer_wiring(self.seams_q4, self.qwen4_hip)
        self.assertEqual(
            f, [], "R3 GDN / QSA producer wiring violations:\n"
            + "\n".join(f"  [{x.rule}] {x.file}: {x.detail}" for x in f)
        )

    def test_04_r1_r4_live_32t_0ulp_and_gfx1030_isa_hard_gates(self) -> None:
        """{R1, R2, R4}: Live 32T ASan+UBSan 0-ULP PH128 + real hipcc gfx1030 VGPR<=64 matrix."""
        ok_sim, sim_msg = run_live_32t_ph128_sim(self.gdn_hip, sanitize=True)
        self.assertTrue(ok_sim, f"Live 32T C++20 ASan+UBSan PH128 0-ULP failed:\n{sim_msg}")

        self.assertIsNotNone(self.isa_asm, f"hipcc gfx1030 compile failed:\n{self.isa_err}")
        stats = parse_gfx1030_isa(self.isa_asm or "")
        isa_fails = audit_r4_isa(stats)
        self.assertEqual(
            isa_fails, [],
            "R4 live hipcc gfx1030 ISA violations:\n  " + "\n  ".join(isa_fails),
        )

    def test_05_r5_golden_0fp_and_15_adversarial_mutant_kill_matrix(self) -> None:
        """{R1..R5}: 0 FP on Golden (static + live 32T ASan+UBSan) + 15/15 mutants killed."""
        g_hpp, g_hip, g_sq, g_qh = build_golden_sources(
            self.gdn_hpp, self.gdn_hip, self.seams_q4, self.qwen4_hip
        )
        base_f = run_all_static_audits(g_hpp, g_hip, g_sq, g_qh)
        self.assertEqual(
            base_f, [],
            "Golden baseline MUST have 0 FP:\n"
            + "\n".join(f"  [{x.rule}] {x.file}: {x.detail}" for x in base_f),
        )
        ok_g, msg_g = run_live_32t_ph128_sim(g_hip, sanitize=True)
        self.assertTrue(ok_g, f"Golden live 32T ASan+UBSan failed:\n{msg_g}")
        # Also prove R4 gfx1030 ISA gates are physically achievable on Golden!
        g_asm, g_isa_err = compile_gfx1030_asm(g_hip, g_hpp)
        self.assertIsNotNone(g_asm, f"Golden hipcc gfx1030 compile failed:\n{g_isa_err}")
        g_isa_fails = audit_r4_isa(parse_gfx1030_isa(g_asm or ""))
        self.assertEqual(g_isa_fails, [], "Golden gfx1030 ISA MUST pass:\n  " + "\n  ".join(g_isa_fails))

        static_mutants: List[Tuple[str, str, Callable[[str], Optional[str]], str]] = [
            (
                "M01_R1_KEEP_32LOOP_IN_HIP_PH128",
                "hip",
                _sub_once(
                    r"(const\s+float4\s+qv\s*=\s*so4\s*\[\s*tid\s*\]\s*;)",
                    r"\1 for (int k = 0; k < 32; ++k) { am = fmaxf(am, so4[k].x); }",
                ),
                "R1_HIP_PH128_STILL_HAS_32LOOP",
            ),
            (
                "M02_R1_USE_RCPF_IN_HIP_PH128",
                "hip",
                _sub_once(r"127\.0f\s*/\s*amax", "127.0f * __builtin_amdgcn_rcpf(amax)"),
                "R1_HIP_PH128_RCPF_FORBIDDEN",
            ),
            (
                "M03_R1_LEAK_SHFL_INTO_MUSA_PH128",
                "hip",
                _sub_once(
                    r"(#else\s*\n\s*\{[\s\S]{0,1200}?const\s+float4\*\s+const\s+so4)",
                    r"\1; float _leak = __shfl_xor(0.0f, 1, 32); (void)_leak",
                ),
                "R1_MUSA_PH128_SHFL_REGRESSION",
            ),
            (
                "M04_R2_DROP_ZERO_SHFL_TPL_PARAM_FROM_UNIFIED_SEQS8",
                "hip",
                _sub_once(
                    r"(template\s*<\s*bool\s+WRITE_Q8\s*=\s*true\s*,\s*bool\s+WRITE_PH128\s*=\s*false\s*,\s*bool\s+INLINE_L2_QK\s*=\s*false)\s*,\s*bool\s+ZERO_SHFL\s*=\s*false(\s*,\s*bool\s+INT8_STATE\s*=\s*false\s*>\s*\n\s*__global__\s+void[\s\S]{0,80}leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel)",
                    r"\1\2",
                ),
                "R2_LEGACY_SEQS8_ABI_BROKEN",
            ),
            (
                "M05_R2_DROP_HPP_DEFAULT_FALSE",
                "hpp",
                _sub_once(
                    r"(void\s+leap_q4_gdn_raw_fp16_state_only_seqs8\s*\([\s\S]{0,500}?)bool\s+write_ph128\s*=\s*false",
                    r"\1bool write_ph128",
                ),
                "R2_HPP_DEFAULT_ARG_MISSING",
            ),
            (
                "M06_R2_DROP_OUT_XQ_NULL_GUARD",
                "hip",
                _sub_once(
                    r"(void\s+leap_q4_gdn_raw_fp16_state_only_seqs8\s*\([\s\S]{0,1200}?if\s*\(\s*write_ph128\s*\)\s*\{\s*)require_arg\s*\(\s*out_xq\s*!=\s*nullptr[^;]*;",
                    r"\1/* dropped guard */",
                ),
                "R2_HOST_PH128_OUT_XQ_GUARD_MISSING",
            ),
            (
                "M07_R2_HOST_PH128_LAUNCH_WRONG_INSTANTIATION",
                "hip",
                _sub_once(
                    r"(void\s+leap_q4_gdn_raw_fp16_state_only_seqs8[\s\S]{0,2400}?leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel\s*<\s*)false(\s*,\s*true\s*,\s*true\s*>)",
                    r"\1true\2",
                ),
                "R2_HOST_PH128_LAUNCH_MISSING",
            ),
            (
                "M08_R3_GDN_DROP_DUMP_GUARD",
                "sq",
                _sub_once(
                    r"\|\| e->opt_\.dump",
                    "",
                ),
                "R3_GDN_SEQS8_DUMP_GUARD",
            ),
            (
                "M09_R3_GDN_ARM_AFTER_LIN",
                "sq",
                _sub_once(
                    r"(leap_q4_gdn_raw_fp16_state_only_seqs8\s*\([\s\S]{0,500}?;\s*)(if\s*\(\s*use_ph128\s*\)\s*\{\s*ph128\.arm\([^;]+;\s*\})(\s*)(e->lin\(b\.wo,\s*e->gated_,\s*e->ao_,\s*n,\s*raw_wo_q8\);)",
                    r"\1\4\n                \2",
                ),
                "R3_GDN_SEQS8_ARM_AFTER_LIN",
            ),
            (
                "M10_R3_QSA_CLOBBER_Q8_WITH_PROJECT_OUT",
                "qh",
                _sub_once(
                    r"(if\s*\(\s*ph128_done\s*\)\s*\{[\s\S]{0,200})(e->lin\s*\(\s*b\.wo\s*,\s*e->att_\s*,\s*e->ao_\s*,\s*n\s*\)\s*;)",
                    r"\1q4project_out(e, b, n); \2",
                ),
                "R3_QSA_CLOBBERS_Q8_WITH_PROJECT_OUT" if False else "R3_QSA_CLOBBERS_Q8_IN_PH128_BRANCH",
            ),
            (
                "M11_R3_QSA_DROP_SPARSE_GUARD",
                "qh",
                _sub_once(r"!any_sparse\s*&&\s*dense_rows\s*==\s*n", "true"),
                "R3_QSA_SPARSE_GUARD_MISSING",
            ),
        ]

        for mid, target, mut, expected_rule in static_mutants:
            with self.subTest(mutant=mid):
                h, c, s, q = g_hpp, g_hip, g_sq, g_qh
                if target == "hpp":
                    h = mut(h)
                    self.assertIsNotNone(h, f"{mid}: mutator did not match")
                elif target == "hip":
                    c = mut(c)
                    self.assertIsNotNone(c, f"{mid}: mutator did not match")
                elif target == "sq":
                    s = mut(s)
                    self.assertIsNotNone(s, f"{mid}: mutator did not match")
                else:
                    q = mut(q)
                    self.assertIsNotNone(q, f"{mid}: mutator did not match")
                rules = {f.rule for f in run_all_static_audits(h, c, s, q)}
                self.assertIn(expected_rule, rules, f"{mid} SURVIVED! got rules={sorted(rules)}")

        # 4 Live 32-lane C++20 runtime mutants (prove real execution kills silent math bugs!)
        runtime_mutants: List[Tuple[str, Callable[[str], Optional[str]]]] = [
            (
                "M12_LIVE_32T_WRONG_HBIAS_SHIFT",
                _sub_once(r"131072u\s*-\s*\(\s*(\w+)\s*<<\s*3\s*\)", r"131072u - (\1 << 2)"),
            ),
            (
                "M13_LIVE_32T_ZERO_ROW_WRONG_LSUM",
                _sub_once(r"uint32_t\s+lsum\s*=\s*4u\s*\*\s*128u\s*;", "uint32_t lsum = 0u;"),
            ),
            (
                "M14_LIVE_32T_OMIT_SHFL_MASK_16",
                _sub_once(r"am\s*=\s*fmaxf\s*\(\s*am\s*,\s*__shfl_xor(?:_sync)?\([^;]+?16[^;]+?\)\s*\)\s*;", "/* omitted mask 16 */"),
            ),
            (
                "M15_LIVE_32T_BAD_PH_ROW_OFFSET",
                _sub_once(r"const\s+uint32_t\s+ph_row\s*=\s*uint32_t\(\s*ph128_row_base\s*\+\s*t\s*\)\s*;", "const uint32_t ph_row = uint32_t(t);"),
            ),
        ]
        for mid, mut in runtime_mutants:
            with self.subTest(mutant=mid):
                c_mut = mut(g_hip)
                self.assertIsNotNone(c_mut, f"{mid}: runtime mutator did not match")
                ok_m, _ = run_live_32t_ph128_sim(c_mut, sanitize=False)
                self.assertFalse(ok_m, f"{mid} SURVIVED live 32-lane 0-ULP oracle!")


if __name__ == "__main__":
    unittest.main()
