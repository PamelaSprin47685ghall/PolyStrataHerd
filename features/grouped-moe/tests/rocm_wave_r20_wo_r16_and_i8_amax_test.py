#!/usr/bin/env python3
"""Adversarial TDD RED/GREEN acceptance test suite for ROCm Wave R20-2A:
  1) `wo` R=16 Single-Launch (`features/grouped-moe/src/imma_u4_experts.hip`):
     - `imma_u4_c64_fw_perhead128_rN_kernel<128, 16, 512>`: HIP-only R=16 support
       (32 KiB 1-pass LDS, chunked 4-row + sched_barrier(0), launch_bounds <= 2 for R=16),
       dispatched single-launch `grid=(n_pad/32, 1)` for `rows in [9..16]` inside
       `imma_u4_dense_decode_perhead128` (eliminating 2x weight reload from grid.y=2).
     - `imma_u4_c64_fw_rN_kernel<128, true, 16, 512>`: HIP-only `wo_r16_mode == 1`
       single-launch `grid=(n_pad/32, 1)` for `rows in [9..16], n_in <= 2048`
       (32 KiB 1-pass LDS, <= 64 VGPR, 0 spill).
     - Strict boundary preservation: `rows in [1..4]` -> R=4 (8 KiB), `rows in [5..8]` ->
       R=8 (16 KiB), `rows in [9..16]` (including non-multiple 9, 11, 15, 16) zero OOB
       reads/writes; MUSA 0-leak.
  2) MoE R16 GU `SUB_R=4` HIP-only 1-Pass 8 KiB LDS (`features/grouped-moe/src/imma_u4_experts.hip`):
     - `imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<HAS_SHARED, true, 4>` expands
       `kSxWords` to `SUB_R * 512` (2048 u32 = 8 KiB) under HIP for 1-pass K-loop (0 swap
       barriers, 0 second x_u32 global read, <= 48 VGPR, 0 spill, 0 flat, LDS <= 8704 B,
       s_barrier strictly reduced by >= 2 vs 9-barrier 2-pass).
     - MUSA compilation strictly preserves 2-pass `SUB_R * 256` (<= 4480 B SMEM).
  3) `i8g64` FP16 `amax` Encoding Fix (`features/grouped-moe/src/musa_sym_tp2.hip`):
     - `sym_tp2_i8_pack_write<64>` / `sym_tp2_i8_read_and_sum<64>` store FP16 `amax`
       (not `amax / 127`) in the existing 64B tail (`kSymTp2I8RowStrideU32 == 528u`, 0 extra
       wire bytes), multiplying by `1.0f / 127.0f` on both local `my_sc` and remote
       `peer_sc` for exact 0-ULP Rank0 == Rank1 bit symmetry and 128x wider FP16 normal range.
     - Adversarial regimes: small residuals `amax in {6.5e-5, 1e-4, 5e-4, 2e-3, 6e-3}`
       (rel RMSE <= 0.006, falsifying old subnormal collapse), FP16 underflow `amax = 1e-9`
       (am > 0 but f16(am) == 0 -> ZERO div-by-zero / Inf / NaN under UBSan), exact zero,
       extreme outlier `amax = 1e5` (clamped, finite, isolated, 0-ULP symmetric), and
       `i8g256` / `fp16` zero regression.

Ordered Requirement List (N = 5, precedence preserved):
  R1_WO_R16_SINGLE_LAUNCH_AND_4MODE
  R2_MOE_R16_GU_SUBR4_1PASS_8K_LDS_AND_4MODE
  R3_I8G64_FP16_AMAX_SUBNORMAL_AND_UNDERFLOW_SAFE
  R4_GFX1030_LIVE_ISA_HARD_GATES
  R5_GOLDEN_AND_12_ADVERSARIAL_MUTANT_KILL_MATRIX

Algorithm G Axes:
  - Axis A (BuildMode) : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, MUSA_CXX_HOST}
  - Axis B (WoKernel)  : {PH128, FW_RN} x rows={1,4,5,8,9,11,15,16} x n_in={256,2048}
  - Axis C (MoE_R16_GU): SPLIT_PROJ={T,F} x HAS_SHARED={T(256,512),F} x cnt={0(neg1,oob),1,2,3,4,6,10}
  - Axis D (I8_AR)     : GROUP_SZ={64,256} x {normal, 6.5e-5, 1e-4, 5e-4, 2e-3, 6e-3, 1e-9, 0.0, 1e5}
  - Axis E (Hardware)  : Live hipcc gfx1030 ISA gates x {Golden(0 FP), 12 single-fault mutants}

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r20_wo_r16_and_i8_amax_test.py -v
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

ROOT = Path(__file__).resolve().parents[3]
GM_SRC = ROOT / "features" / "grouped-moe" / "src"
SRC_U4 = GM_SRC / "imma_u4_experts.hip"
SRC_TP2 = GM_SRC / "musa_sym_tp2.hip"
HIP_COMPAT = ROOT / "third_party" / "upstream" / "engine" / "include" / "strata" / "hip_compat"
UPSTREAM_INC = ROOT / "third_party" / "upstream" / "engine" / "include"

K_PH128 = "imma_u4_c64_fw_perhead128_rN_kernel"
K_FW_RN = "imma_u4_c64_fw_rN_kernel"
K_GU_R16 = "imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel"
FN_PH128_DISP = "imma_u4_dense_decode_perhead128"
FN_PREQ_DISP = "imma_u4_dense_decode_prequant"
FN_I8_PACK = "sym_tp2_i8_pack_write"
FN_I8_READ = "sym_tp2_i8_read_and_sum"

PREPROC_MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIPCC__": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
        "__clang__": 1,
        "__AMDGCN__": 1,
    },
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 220,
    },
    "MUSA_CXX_HOST": {
        "__MUSA_BUILD__": 1,
    },
}

ORDERED_REQUIREMENTS: Tuple[str, ...] = (
    "R1_WO_R16_SINGLE_LAUNCH_AND_4MODE",
    "R2_MOE_R16_GU_SUBR4_1PASS_8K_LDS_AND_4MODE",
    "R3_I8G64_FP16_AMAX_SUBNORMAL_AND_UNDERFLOW_SAFE",
    "R4_GFX1030_LIVE_ISA_HARD_GATES",
    "R5_GOLDEN_AND_12_ADVERSARIAL_MUTANT_KILL_MATRIX",
)

# Constrained Combinatorial Testing (CCT) Table: error-prone multi-axis interactions first
CCT_ROWS: Tuple[Tuple[str, Tuple[str, ...], str, str], ...] = (
    (
        "W01_R1_WO_R16_4MODE_AND_DISPATCH",
        ("R1",),
        "BuildMode=4-mode x {PH128<128,{4,8,16},512>, FW_RN<128,T,16,512>} x rows={1..16}",
        "HIP rows 9..16 single-launch grid.y==1, rows 1..4/5..8 preserved, MUSA 0-leak",
    ),
    (
        "W02_R2_MOE_R16_GU_1PASS_4MODE_ISOLATION",
        ("R2",),
        "BuildMode=4-mode x GU_R16<SH, SPLIT_PROJ, SUB_R=4> x kSxWords/pass-structure",
        "HIP SPLIT_PROJ&&SUB_R==4 1-pass 8KiB LDS; MUSA strictly 2-pass <=4480B",
    ),
    (
        "W03_R3_I8G64_AMAX_STATIC_CONTRACT",
        ("R3",),
        "BuildMode=4-mode x {pack_write, read_and_sum} x wire-stride=528u x 0-ULP asm",
        "kSymTp2I8RowStrideU32==528u, read_and_sum<64> scales by 1/127, 0-ULP asm preserved",
    ),
    (
        "W04_R1_WO_R16_128T_ASAN_TIGHT_HEAP",
        ("R1",),
        "128T ASan+UBSan x {PH128<16>, FW_RN<16>} x rows={9,11,15,16} x n_in={256,2048} x n_out={19,32}",
        "0-ULP vs exact ref, tight-heap 0 OOB reads/writes, trailing canary intact",
    ),
    (
        "W05_R2_MOE_R16_GU_256T_ASAN_1PASS_0ULP",
        ("R2",),
        "256T ASan+UBSan x SPLIT_PROJ={T,F} x SH={T(256,512),F} x cnt={0(neg1,oob),1,2,3,4,6,10}",
        "neg1/oob bars==0; 1-pass bars<=5(sh)/<=6(routed) per chunk; 0-ULP bit-exact SwiGLU",
    ),
    (
        "W06_R3_I8G64_256T_DUALRANK_ASAN_UBSAN",
        ("R3",),
        "256T Dual-Rank ASan+UBSan x {g64,g256} x amax={6.5e-5,1e-4,5e-4,2e-3,6e-3,1e-9,0,1e5,1.0}",
        "g64 small RMSE<=0.006 & wire==f16(amax); 1e-9 0-UBSan/0-NaN; 1e5 isolated; 0-ULP R0==R1",
    ),
    (
        "W07_R4_LIVE_GFX1030_ISA_HARD_GATES",
        ("R1", "R2", "R3", "R4"),
        "hipcc gfx1030 -O3 -S x {PH128<4,8,16>, FW_RN<128,T,16>, GU_R16<T/F,T,4>, I8_AR<64,256>}",
        "PH128/FW<16>: vg<=64 sp=0 flat=0 lds=32768; GU<4>: vg<=48 lds<=8704 bar<=7; I8: vg<=64 glc>=1",
    ),
    (
        "W08_R5_GOLDEN_AND_12_MUTANTS",
        ("R1", "R2", "R3", "R5"),
        "Self-contained Golden (0 FP) + 12 verified non-noop single-fault adversarial mutants",
        "0 FP on Golden; 12/12 mutants killed by exact static rule or live ASan+UBSan oracle",
    ),
)

_ISA_CACHE: Dict[Path, Dict[str, "KernelIsaStats"]] = {}


@dataclass(frozen=True)
class Finding:
    rule: str
    detail: str


@dataclass(frozen=True)
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    spill_v: int
    spill_s: int
    priv: int
    lds: int
    flat_all: int
    s_barrier: int
    v_dot4_u32_u8: int
    glc_x2: int
    glc_x1: int


# ---------------------------------------------------------------------------
# 1. Comment Stripper + Exact 4-Mode C Preprocessor + Braced Function Extractor
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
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
                if ch == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if ch == q:
                    break
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> bool:
    e = expr.strip()

    def repl_def(m: re.Match[str]) -> str:
        nm = m.group(1) or m.group(2)
        return "1" if nm in defs else "0"

    e = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_def, e)
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)

    def repl_id(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(defs.get(tok, 0))

    e = re.sub(r"\b[A-Za-z_]\w*\b", repl_id, e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_view(src: str, defs: Dict[str, int]) -> Tuple[str, Optional[str]]:
    clean = strip_comments(src)
    lines = clean.splitlines(keepends=True)
    # stack entries: [parent_active, branch_taken, current_active, seen_else]
    stack: List[List[bool]] = []
    out: List[str] = []
    idx = 0
    while idx < len(lines):
        raw = lines[idx]
        idx += 1
        s = raw.lstrip()
        if s.startswith("#"):
            while raw.rstrip("\r\n").endswith("\\") and idx < len(lines):
                raw = raw.rstrip("\r\n")[:-1] + " " + lines[idx]
                idx += 1
            d = raw.lstrip()
            m_if = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", d, re.S)
            if m_if:
                kw = m_if.group(1)
                arg = m_if.group(2).strip()
                parent = stack[-1][2] if stack else True
                if kw == "ifdef":
                    cond = parent and (arg.split()[0] in defs if arg else False)
                    stack.append([parent, cond, cond, False])
                elif kw == "ifndef":
                    cond = parent and (arg.split()[0] not in defs if arg else False)
                    stack.append([parent, cond, cond, False])
                elif kw == "if":
                    cond = parent and _eval_pp_expr(arg, defs)
                    stack.append([parent, cond, cond, False])
                elif kw == "elif":
                    if not stack or stack[-1][3]:
                        return "", f"unbalanced #elif at line {idx}"
                    p_act, taken, _, _ = stack[-1]
                    cond = p_act and (not taken) and _eval_pp_expr(arg, defs)
                    stack[-1][1] = taken or cond
                    stack[-1][2] = cond
                elif kw == "else":
                    if not stack or stack[-1][3]:
                        return "", f"unbalanced #else at line {idx}"
                    p_act, taken, _, _ = stack[-1]
                    stack[-1][2] = p_act and (not taken)
                    stack[-1][1] = True
                    stack[-1][3] = True
                elif kw == "endif":
                    if not stack:
                        return "", f"unbalanced #endif at line {idx}"
                    stack.pop()
                continue
        if not stack or stack[-1][2]:
            out.append(raw)
    if stack:
        return "", f"unclosed preprocessor block(s): depth={len(stack)}"
    return "".join(out), None


def find_matching_brace(text: str, open_idx: int) -> int:
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == q:
                    i += 1
                    break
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


def extract_function(text: str, name: str) -> Optional[str]:
    """O(N) linear anchor extractor (zero nested-quantifier regex backtracking)."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(text):
        # Verify this looks like a function definition (preceded by return type / specifier,
        # not a call expression like `foo(` or `return foo(` or `if (foo(`).
        line_start = text.rfind("\n", 0, m.start()) + 1
        prefix_same_line = text[line_start : m.start()].strip()
        if prefix_same_line:
            if any(ch in prefix_same_line for ch in ("=", "(", ",", "?", ":", "!", "&", "|", ";")):
                continue
            if re.search(r"\b(?:return|if|else|while|for|switch|case)\b", prefix_same_line):
                continue
        paren = text.find("(", m.start())
        if paren < 0:
            continue
        pdepth = 0
        j = paren
        while j < len(text):
            ch = text[j]
            if ch == "(":
                pdepth += 1
            elif ch == ")":
                pdepth -= 1
                if pdepth == 0:
                    break
            j += 1
        if j >= len(text):
            continue
        k = j + 1
        while k < len(text) and text[k] not in "{;":
            k += 1
        if k >= len(text) or text[k] != "{":
            continue
        # Ensure nothing between ')' and '{' looks like a call or control-flow header.
        between = text[j + 1 : k].strip()
        if between and not re.fullmatch(r"(?:const|noexcept(?:\s*\([^)]*\))?|override|final|\s)+", between):
            continue
        end = find_matching_brace(text, k)
        if end < 0:
            continue
        # Walk backwards line-by-line to capture template<...> / __global__ / __launch_bounds__ headers.
        sig_start = line_start
        cur = line_start
        for _ in range(12):
            if cur <= 0:
                break
            prev_end = cur - 1
            prev_start = text.rfind("\n", 0, prev_end) + 1
            prev_line = text[prev_start:prev_end].strip()
            if not prev_line:
                cur = prev_start
                continue
            if prev_line.startswith(("#", "}", "{")) or prev_line.endswith((";", "{", "}")):
                break
            if re.match(
                r"^(?:template\s*<|__global__|__device__|__host__|__forceinline__|__launch_bounds__|static|inline|constexpr|void|bool|int|uint\w+|float\w*|size_t)",
                prev_line,
            ):
                sig_start = prev_start
                cur = prev_start
            else:
                break
        return text[sig_start : end + 1]
    return None


def extract_named_block(body: str, header_regex: str) -> Optional[str]:
    m = re.search(header_regex, body, re.S)
    if not m:
        return None
    brace = body.find("{", m.end() - 1)
    if brace < 0:
        return None
    end = find_matching_brace(body, brace)
    if end < 0:
        return None
    return body[m.start() : end + 1]


# ---------------------------------------------------------------------------
# 2. Static Auditors: R1 (WO R16), R2 (MoE R16 GU 1-Pass), R3 (i8g64 amax)
# ---------------------------------------------------------------------------

def audit_r1_wo_r16(u4_src: str) -> List[Finding]:
    findings: List[Finding] = []
    views: Dict[str, str] = {}
    for mname, defs in PREPROC_MODES.items():
        v, err = preprocess_view(u4_src, defs)
        if err:
            findings.append(Finding("R1_PP_IMBALANCE", f"{mname}: {err}"))
            return findings
        views[mname] = v

    hip_dev = views["HIP_DEVICE"]
    hip_host = views["HIP_CXX_HOST"]
    musa_dev = views["MUSA_DEVICE"]
    musa_host = views["MUSA_CXX_HOST"]

    # 1. MUSA isolation: PH128 full-width kernel must NEVER leak to MUSA; MUSA rows<=8 preserved.
    if K_PH128 in musa_dev or K_PH128 in musa_host:
        findings.append(Finding("R1_MUSA_PH128_LEAK", f"{K_PH128} leaked into MUSA view"))
    musa_ph_disp = extract_function(musa_host, FN_PH128_DISP)
    if not musa_ph_disp or "px.rows > 8" not in musa_ph_disp:
        findings.append(Finding("R1_MUSA_PH128_REGRESSION", f"MUSA {FN_PH128_DISP} lost rows<=8 guard"))

    # 2. HIP PH128 kernel supports R == 16 with safe launch_bounds and chunked 4-row path.
    ph_k = extract_function(hip_dev, K_PH128)
    if not ph_k:
        findings.append(Finding("R1_PH128_KERNEL_MISSING", f"{K_PH128} missing in HIP_DEVICE"))
    else:
        if not re.search(r"static_assert\s*\([^;]*R\s*==\s*16[^;]*\)", ph_k):
            findings.append(Finding("R1_PH128_NO_R16_STATIC_ASSERT", f"{K_PH128} static_assert does not permit R == 16"))
        if re.search(r"__launch_bounds__\s*\(\s*THREADS\s*,\s*4\s*\)", ph_k):
            findings.append(
                Finding(
                    "R1_PH128_UNSAFE_LAUNCH_BOUNDS",
                    f"{K_PH128} hardcodes __launch_bounds__(THREADS, 4) for 32 KiB R=16 (forces spill / violates 2 CTA/CU)",
                )
            )
        if not re.search(r"if\s+constexpr\s*\(\s*R\s*(?:==\s*16|>=\s*16)\s*\)", ph_k):
            findings.append(Finding("R1_PH128_R16_LOOP_MISSING", f"{K_PH128} missing `if constexpr (R == 16)` body"))

    # 3. HIP PH128 host dispatch: rows in [1..4] -> R=4 (grid.y=1), [5..8] -> R=8 (grid.y=1),
    #    [9..16] -> R=16 SINGLE-LAUNCH grid.y=1 (ZERO grid.y=(px.rows+7)/8 reload!).
    hip_ph_disp = extract_function(hip_host, FN_PH128_DISP)
    if not hip_ph_disp:
        findings.append(Finding("R1_PH128_DISPATCH_MISSING", f"{FN_PH128_DISP} missing in HIP_CXX_HOST"))
    else:
        sub_2048 = extract_named_block(hip_ph_disp, r"if\s*\(\s*w\.n_in\s*<=\s*2048\s*\)\s*\{")
        if not sub_2048:
            findings.append(Finding("R1_PH128_2048_BRANCH_MISSING", f"{FN_PH128_DISP} missing `w.n_in <= 2048` branch"))
        else:
            if not re.search(rf"{K_PH128}\s*<\s*128\s*,\s*4\s*,\s*512\s*>", sub_2048):
                findings.append(Finding("R1_PH128_R4_REGRESSION", f"{FN_PH128_DISP} lost R=4 dispatch"))
            if not re.search(rf"{K_PH128}\s*<\s*128\s*,\s*8\s*,\s*512\s*>", sub_2048):
                findings.append(Finding("R1_PH128_R8_REGRESSION", f"{FN_PH128_DISP} lost R=8 dispatch"))
            if not re.search(rf"{K_PH128}\s*<\s*128\s*,\s*16\s*,\s*512\s*>", sub_2048):
                findings.append(Finding("R1_PH128_R16_SINGLE_LAUNCH_MISSING", f"{FN_PH128_DISP} does not dispatch {K_PH128}<128, 16, 512> for rows 9..16"))
            if re.search(r"\(\s*px\.rows\s*\+\s*7\s*\)\s*/\s*8", sub_2048):
                findings.append(Finding("R1_PH128_GRID_Y2_RELOAD", f"{FN_PH128_DISP} still uses grid.y=(px.rows+7)/8 (2x weight reload!)"))

    # 4. HIP FW_RN `wo_r16_mode == 1`: single-launch <128, true, 16, 512> with grid.y=1.
    fw_k = extract_function(hip_dev, K_FW_RN)
    if not fw_k:
        findings.append(Finding("R1_FW_RN_KERNEL_MISSING", f"{K_FW_RN} missing in HIP_DEVICE"))
    else:
        if not re.search(r"static_assert\s*\([^;]*R\s*==\s*16[^;]*\)", fw_k):
            findings.append(Finding("R1_FW_RN_NO_R16", f"{K_FW_RN} does not permit R == 16"))

    hip_preq = extract_function(hip_host, FN_PREQ_DISP)
    if not hip_preq:
        findings.append(Finding("R1_PREQ_DISPATCH_MISSING", f"{FN_PREQ_DISP} missing in HIP_CXX_HOST"))
    else:
        wo1_blk = extract_named_block(hip_preq, r"if\s*\(\s*wo_r16_mode\s*==\s*1\b[^{]*\)\s*\{")
        if not wo1_blk:
            findings.append(Finding("R1_WO_MODE1_MISSING", f"{FN_PREQ_DISP} missing `wo_r16_mode == 1` branch"))
        else:
            if not re.search(rf"{K_FW_RN}\s*<\s*128\s*,\s*true\s*,\s*16\s*,\s*512\s*>", wo1_blk):
                findings.append(Finding("R1_WO_MODE1_R16_MISSING", f"wo_r16_mode == 1 does not dispatch {K_FW_RN}<128, true, 16, 512>"))
            if re.search(r"\(\s*cx\.rows\s*\+\s*7\s*\)\s*/\s*8", wo1_blk):
                findings.append(Finding("R1_WO_MODE1_GRID_Y2_RELOAD", "wo_r16_mode == 1 still uses grid.y=(cx.rows+7)/8 (2x weight reload!)"))
            if re.search(rf"{K_FW_RN}\s*<\s*128\s*,\s*true\s*,\s*8\s*,\s*512\s*>", wo1_blk):
                findings.append(Finding("R1_WO_MODE1_STILL_R8", "wo_r16_mode == 1 still references R=8 kernel"))

    # MUSA must never see wo_r16_mode
    musa_preq = extract_function(musa_host, FN_PREQ_DISP)
    if musa_preq and "wo_r16_mode" in musa_preq:
        findings.append(Finding("R1_MUSA_WO_MODE_LEAK", "wo_r16_mode leaked into MUSA_CXX_HOST"))

    return findings


def _eval_gu_constexprs(kbody: str, split_proj: bool, sub_r: int) -> Dict[str, int]:
    """Evaluate sequential `constexpr (bool|int|size_t) name = expr;` bindings inside GU kernel."""
    env: Dict[str, object] = {
        "SPLIT_PROJ": bool(split_proj),
        "SUB_R": int(sub_r),
        "true": True,
        "false": False,
    }
    def _c_ternary_to_py(expr: str) -> str:
        # Handle nested C `cond ? a : b` recursively from innermost ternary out.
        e = expr.strip()
        e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
        e = e.replace("&&", " and ").replace("||", " or ")
        e = re.sub(r"!(?!=)", " not ", e)
        # Parse ternary at top-level (accounting for parens).
        def conv(s: str) -> str:
            s = s.strip()
            if s.startswith("(") and s.endswith(")"):
                d = 0
                wraps = True
                for idx, ch in enumerate(s):
                    if ch == "(":
                        d += 1
                    elif ch == ")":
                        d -= 1
                        if d == 0 and idx < len(s) - 1:
                            wraps = False
                            break
                if wraps:
                    return "(" + conv(s[1:-1]) + ")"
            # Find outermost '?' at paren depth 0
            d = 0
            q_pos = -1
            for idx, ch in enumerate(s):
                if ch == "(":
                    d += 1
                elif ch == ")":
                    d -= 1
                elif ch == "?" and d == 0:
                    q_pos = idx
                    break
            if q_pos < 0:
                return s
            # Find matching ':' at depth 0 (accounting for nested '?'/':')
            d = 0
            nested_q = 0
            c_pos = -1
            for idx in range(q_pos + 1, len(s)):
                ch = s[idx]
                if ch == "(":
                    d += 1
                elif ch == ")":
                    d -= 1
                elif d == 0:
                    if ch == "?":
                        nested_q += 1
                    elif ch == ":":
                        if nested_q == 0:
                            c_pos = idx
                            break
                        nested_q -= 1
            if c_pos < 0:
                return s
            cond = conv(s[:q_pos])
            t_br = conv(s[q_pos + 1 : c_pos])
            f_br = conv(s[c_pos + 1 :])
            return f"(({t_br}) if ({cond}) else ({f_br}))"
        return conv(e)

    for m in re.finditer(
        r"\bconstexpr\s+(?:bool|int|unsigned|size_t)\s+([A-Za-z_]\w*)\s*=\s*([^;]+);",
        kbody,
    ):
        nm, raw_expr = m.group(1), m.group(2)
        py_expr = _c_ternary_to_py(raw_expr)
        try:
            val = eval(py_expr, {"__builtins__": {}}, env)
            env[nm] = val
        except Exception:
            pass
    return {k: int(v) for k, v in env.items() if isinstance(v, (bool, int))}


def audit_r2_moe_r16_gu_1pass(u4_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_dev, err_h = preprocess_view(u4_src, PREPROC_MODES["HIP_DEVICE"])
    musa_dev, err_m = preprocess_view(u4_src, PREPROC_MODES["MUSA_DEVICE"])
    if err_h or err_m:
        findings.append(Finding("R2_PP_IMBALANCE", f"err_h={err_h} err_m={err_m}"))
        return findings

    hip_gu = extract_function(hip_dev, K_GU_R16)
    musa_gu = extract_function(musa_dev, K_GU_R16)
    if not hip_gu:
        findings.append(Finding("R2_HIP_GU_MISSING", f"{K_GU_R16} missing in HIP_DEVICE"))
        return findings
    if not musa_gu:
        findings.append(Finding("R2_MUSA_GU_MISSING", f"{K_GU_R16} missing in MUSA_DEVICE"))
        return findings

    # 1. MUSA strict isolation via exact constexpr evaluation across all (SPLIT_PROJ x SUB_R) instances!
    for sp in (True, False):
        for sr in (2, 4):
            mv = _eval_gu_constexprs(musa_gu, sp, sr)
            sx_w = mv.get("kSxWords", -1)
            if sx_w != sr * 256:
                findings.append(
                    Finding(
                        "R2_MUSA_LDS_LEAK",
                        f"MUSA {K_GU_R16}<SPLIT_PROJ={sp}, SUB_R={sr}> kSxWords={sx_w} != {sr * 256} (SMEM cliff leak!)",
                    )
                )
            if "kPasses" in mv and mv["kPasses"] != 2:
                findings.append(
                    Finding(
                        "R2_MUSA_2PASS_LOST",
                        f"MUSA {K_GU_R16}<SPLIT_PROJ={sp}, SUB_R={sr}> kPasses={mv['kPasses']} != 2",
                    )
                )
    if not re.search(r"static_assert\s*\([^;]*4480u?[^;]*\)", musa_gu):
        findings.append(Finding("R2_MUSA_SMEM_ASSERT_LOST", f"MUSA {K_GU_R16} lost 4480 B SMEM cliff static_assert"))
    if not re.search(r"for\s*\(\s*int\s+pass\s*=\s*0\s*;\s*pass\s*<\s*(?:2|k\w*Pass\w*)\s*;", musa_gu):
        findings.append(Finding("R2_MUSA_2PASS_LOST", f"MUSA {K_GU_R16} lost pass loop"))

    # 2. HIP 1-pass 8 KiB LDS contract for SPLIT_PROJ && SUB_R == 4 via exact constexpr evaluation!
    hv_s4 = _eval_gu_constexprs(hip_gu, True, 4)
    if hv_s4.get("kSxWords", -1) != 2048:
        findings.append(
            Finding(
                "R2_HIP_GU_STILL_2PASS_SX",
                f"HIP {K_GU_R16}<SPLIT_PROJ=true, SUB_R=4> kSxWords={hv_s4.get('kSxWords')} != 2048 (8 KiB 1-pass required!)",
            )
        )
    if "kPasses" in hv_s4 and hv_s4["kPasses"] != 1:
        findings.append(
            Finding(
                "R2_HIP_GU_STILL_2PASS_LOOP",
                f"HIP {K_GU_R16}<SPLIT_PROJ=true, SUB_R=4> kPasses={hv_s4['kPasses']} != 1",
            )
        )
    # Must instantiate dp_u4_exact with 512 stride (or constexpr stride resolving to 512) for 1-pass!
    if not re.search(r"dp_u4_exact\s*<\s*[124]\s*,\s*(?:512|[A-Za-z_]\w*)", hip_gu):
        findings.append(Finding("R2_HIP_GU_DP_STRIDE_MISSING", f"HIP {K_GU_R16} missing dp_u4_exact call"))
    elif re.search(r"dp_u4_exact\s*<\s*4\s*,\s*256\s*,", hip_gu) and not re.search(r"dp_u4_exact\s*<\s*4\s*,\s*(?:512|k\w*Stride)", hip_gu):
        findings.append(
            Finding(
                "R2_HIP_GU_DP_HARDCODED_256",
                f"HIP {K_GU_R16} hardcodes dp_u4_exact<4, 256, ...> without 512 stride for 1-pass 8 KiB LDS",
            )
        )
    # Must preserve scalar eid < 0 early exit before first __syncthreads()!
    bar_pos = hip_gu.find("__syncthreads")
    eid_pos = hip_gu.find("if (eid < 0) return;")
    if eid_pos < 0 or (bar_pos >= 0 and eid_pos > bar_pos):
        findings.append(Finding("R2_HIP_GU_EARLY_EXIT_REGRESSION", f"HIP {K_GU_R16} lost 0-barrier `if (eid < 0) return;` before __syncthreads()"))

    return findings


def audit_r3_i8g64_amax_static(tp2_src: str) -> List[Finding]:
    findings: List[Finding] = []
    hip_dev, err_h = preprocess_view(tp2_src, PREPROC_MODES["HIP_DEVICE"])
    if err_h:
        findings.append(Finding("R3_PP_IMBALANCE", f"HIP_DEVICE: {err_h}"))
        return findings

    if not re.search(r"constexpr\s+size_t\s+kSymTp2I8RowStrideU32\s*=\s*528u\s*;", hip_dev):
        findings.append(Finding("R3_WIRE_STRIDE_ALTERED", "kSymTp2I8RowStrideU32 must remain 528u (0 extra wire bytes)"))

    pack_fn = extract_function(hip_dev, FN_I8_PACK)
    read_fn = extract_function(hip_dev, FN_I8_READ)
    if not pack_fn or not read_fn:
        findings.append(Finding("R3_I8_HELPERS_MISSING", f"missing {FN_I8_PACK} or {FN_I8_READ} in HIP_DEVICE"))
        return findings

    # 1. Pack must NOT convert `raw_sc` (= am/127) to half on the g64 branch!
    if re.search(r"__float2half_rn\s*\(\s*sym_tp2_clamp_f16\s*\(\s*raw_sc\s*\)\s*\)", pack_fn) or re.search(
        r"__float2half_rn\s*\(\s*raw_sc\s*\)", pack_fn
    ):
        findings.append(
            Finding(
                "R3_PACK_STILL_STORES_RAW_SC_F16",
                f"{FN_I8_PACK}<64> still converts raw_sc (am/127) to FP16 instead of amax!",
            )
        )

    # 2. Read side for GROUP_SZ == 64 must multiply unpacked half by (1.0f / 127.0f) (or / 127.0f).
    if not re.search(r"(?:1\.0f\s*/\s*127\.0f|/\s*127\.0f)", read_fn):
        findings.append(
            Finding(
                "R3_READ_MISSING_INV127_SCALE",
                f"{FN_I8_READ}<64> missing `* (1.0f / 127.0f)` dequantization factor for FP16 amax wire format",
            )
        )

    # 3. Zero-ULP symmetric FMA-contraction fence and coherent volatile loads must remain intact.
    if 'asm("" : "+v"' not in read_fn and 'asm volatile("" : "+v"' not in read_fn:
        findings.append(Finding("R3_READ_LOST_0ULP_ASM_FENCE", f"{FN_I8_READ} lost 0-ULP anti-FMA asm fence"))
    if "sym_tp2_ld_vol_u2" not in read_fn or "sym_tp2_ld_vol_u32" not in read_fn:
        findings.append(Finding("R3_READ_LOST_VOLATILE_GLC_LOAD", f"{FN_I8_READ} lost sym_tp2_ld_vol_u2/u32 coherent loads"))

    return findings


# ---------------------------------------------------------------------------
# 3. Hostification & Live C++20 128T/256T ASan+UBSan Oracles
# ---------------------------------------------------------------------------

def _hostify_device_code(code: str) -> str:
    c = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", code)
    c = re.sub(r"\basm\s+(?:volatile\s*)?\([^;]*\)\s*;", "((void)0);", c)
    c = re.sub(r"\b__builtin_amdgcn_sched_barrier\s*\([^)]*\)", "((void)0)", c)
    c = re.sub(r"\b__shared__\b", "static", c)
    return c


def _compile_and_run_cpp(
    cpp_src: str,
    tmpdir: Path,
    tag: str,
    sanitize: bool = True,
    opt: str = "-O2",
    timeout_s: int = 90,
) -> Tuple[int, str, str]:
    tmpdir.mkdir(parents=True, exist_ok=True)
    cpp_path = tmpdir / f"{tag}.cpp"
    bin_path = tmpdir / tag
    cpp_path.write_text(cpp_src, encoding="utf-8")
    cmd = ["g++", "-std=c++20", opt, "-ffp-contract=off", "-pthread"]
    if sanitize:
        cmd += [
            "-fsanitize=address,undefined,float-divide-by-zero,float-cast-overflow",
            "-fno-sanitize-recover=all",
            "-fno-omit-frame-pointer",
        ]
    cmd += [str(cpp_path), "-o", str(bin_path)]
    comp = subprocess.run(cmd, text=True, capture_output=True, timeout=60)
    if comp.returncode != 0:
        return -999, "", f"COMPILE_FAIL:\n{comp.stderr[-2000:]}"
    env = dict(os.environ)
    env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    run = subprocess.run([str(bin_path)], text=True, capture_output=True, timeout=timeout_s, env=env)
    return run.returncode, run.stdout, run.stderr


_COMMON_HOST_RUNTIME_CPP = r"""
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define HERD_GLOBAL_PTR(T) T*
#define HERD_AS_GLOBAL(T, ptr) (reinterpret_cast<T*>(ptr))
#define HERD_MOE_R16_SEL_REF(s) const auto& sel = (s)
#define HERD_KEEP_REG_1(a) ((void)(a))

struct Dim3 { unsigned int x = 0, y = 0, z = 0; };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };

static inline uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

using std::min;
using std::max;

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t acc = c;
    for (int i = 0; i < 4; ++i) {
        acc += ((a >> (i * 8)) & 0xFFu) * ((b >> (i * 8)) & 0xFFu);
    }
    return acc;
}
static inline int __float2int_rn(float x) {
    return static_cast<int>(std::nearbyint(x));
}
namespace herd::musa_math {
static inline float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}
}
"""


def run_live_wo_r16_128t_oracle(u4_src: str, tmpdir: Path, sanitize: bool = True) -> List[Finding]:
    """Live 128T ASan+UBSan oracle for BOTH PH128<128,16,512> and FW_RN<128,true,16,512>
    across tight-heap rows in {9, 11, 15, 16}, n_in in {256, 2048}, non-multiple n_out={19, 32}."""
    hip_dev, err = preprocess_view(u4_src, PREPROC_MODES["HIP_DEVICE"])
    if err:
        return [Finding("R1_SIM_PP_ERR", err)]
    ph_k = extract_function(hip_dev, K_PH128)
    fw_k = extract_function(hip_dev, K_FW_RN)
    if not ph_k or not fw_k:
        return [Finding("R1_SIM_EXTRACT_FAIL", "cannot extract PH128 or FW_RN kernel")]

    cpp = (
        _COMMON_HOST_RUNTIME_CPP
        + """
struct SimCta128 {
    std::barrier<> cta_bar{128};
    std::barrier<> wave_bar[4] = {
        std::barrier<>{32}, std::barrier<>{32}, std::barrier<>{32}, std::barrier<>{32}
    };
    uint32_t shfl_buf[4][32] = {};
    std::atomic<uint64_t> bar_calls{0};
};
thread_local Dim3 blockIdx{}, threadIdx{}, blockDim{128, 1, 1}, gridDim{1, 1, 1};
thread_local SimCta128* g_cta = nullptr;

static inline void __syncthreads() {
    g_cta->bar_calls.fetch_add(1, std::memory_order_relaxed);
    g_cta->cta_bar.arrive_and_wait();
}
static inline uint32_t __shfl_xor_sync(uint32_t, uint32_t v, int mask) {
    int w = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31);
    g_cta->shfl_buf[w][lane] = v;
    g_cta->wave_bar[w].arrive_and_wait();
    uint32_t r = g_cta->shfl_buf[w][lane ^ mask];
    g_cta->wave_bar[w].arrive_and_wait();
    return r;
}
static inline float __shfl_xor(float v, int mask, int = 32) {
    uint32_t u = 0; std::memcpy(&u, &v, 4);
    uint32_t r = __shfl_xor_sync(0xffffffffu, u, mask);
    float f = 0; std::memcpy(&f, &r, 4);
    return f;
}

"""
        + _hostify_device_code(fw_k)
        + "\n"
        + _hostify_device_code(ph_k)
        + r"""

static uint32_t rng_u32(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

static bool test_ph128_r16(int rows, int n_in, int logical_n_out, uint32_t seed) {
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int n_pad = ((logical_n_out + 63) / 64) * 64;
    const int n_b64 = n_pad / 64;
    const int n_b32 = n_pad / 32;

    std::vector<uint4> w_u4(size_t(n_b64) * size_t(k128) * 256u);
    for (auto& v : w_u4) {
        v = make_uint4(rng_u32(seed), rng_u32(seed), rng_u32(seed), rng_u32(seed));
    }
    std::vector<float> w_scales(static_cast<size_t>(logical_n_out));
    for (int i = 0; i < logical_n_out; ++i) {
        w_scales[i] = 0.01f * (float(int(rng_u32(seed) % 201) - 100) / 100.0f);
    }
    // Tight heap allocations (exact `rows`) so ANY OOB read at ri >= rows triggers ASan immediately!
    std::vector<uint32_t> x_u32(size_t(rows) * size_t(k_u32));
    for (auto& x : x_u32) x = rng_u32(seed);
    std::vector<float> h_scale(size_t(rows) * size_t(k128));
    std::vector<int32_t> h_bias(size_t(rows) * size_t(k128));
    for (size_t i = 0; i < h_scale.size(); ++i) {
        h_scale[i] = 0.005f * (float(int(rng_u32(seed) % 200) - 100) / 100.0f);
        h_bias[i] = int32_t(rng_u32(seed) % 800001u) - 400000;
    }
    const float out_scale = 0.75f;
    // Also test trailing canary right after rows*logical_n_out (and separately tight allocation).
    constexpr uint32_t kCanaryBits = 0x7FC0BEEFu;
    float canary_f = 0.0f; std::memcpy(&canary_f, &kCanaryBits, 4);
    std::vector<float> y_tight(size_t(rows) * size_t(logical_n_out), canary_f);
    std::vector<float> y_can(size_t(rows + 2) * size_t(logical_n_out), canary_f);

    for (int pass_buf = 0; pass_buf < 2; ++pass_buf) {
        float* y_ptr = (pass_buf == 0) ? y_tight.data() : y_can.data();
        for (int b32 = 0; b32 < n_b32; ++b32) {
            SimCta128 cta;
            std::vector<std::thread> ths;
            ths.reserve(128);
            for (int t = 0; t < 128; ++t) {
                ths.emplace_back([&, t]() {
                    g_cta = &cta;
                    blockIdx = {unsigned(b32), 0u, 0u};
                    gridDim = {unsigned(n_b32), 1u, 1u};
                    threadIdx = {unsigned(t), 0u, 0u};
                    imma_u4_c64_fw_perhead128_rN_kernel<128, 16, 512>(
                        w_u4.data(), w_scales.data(), x_u32.data(),
                        h_scale.data(), h_bias.data(), y_ptr,
                        n_in, logical_n_out, rows, out_scale);
                });
            }
            for (auto& th : ths) th.join();
            // 1-pass contract: exactly 1 __syncthreads() per thread!
            if (cta.bar_calls.load() != 128u) {
                std::printf("FAIL[PH128] rows=%d b32=%d expected 1 barrier (128 calls), got %llu\n",
                            rows, b32, static_cast<unsigned long long>(cta.bar_calls.load()));
                return false;
            }
        }
    }

    // Check trailing canary untouched on rows..rows+1
    for (size_t i = size_t(rows) * size_t(logical_n_out); i < y_can.size(); ++i) {
        uint32_t bits = 0; std::memcpy(&bits, &y_can[i], 4);
        if (bits != kCanaryBits) {
            std::printf("FAIL[PH128] OOB write into y canary at idx=%zu (rows=%d n_out=%d)\n",
                        i, rows, logical_n_out);
            return false;
        }
    }

    // Exact lane-wise reference check (0-ULP on lane sum, exact double reference)
    for (int r = 0; r < rows; ++r) {
        for (int row = 0; row < logical_n_out; ++row) {
            const int b32 = row / 32;
            const int b64 = b32 >> 1;
            const int local_r = row % 32;
            const int lane_base = (b32 & 1) * 128 + local_r * 4;
            float lane_acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (int kt = 0; kt < k128; ++kt) {
                const uint32_t h_off = uint32_t(r * k128 + kt);
                const float hs = h_scale[h_off];
                for (int k4 = 0; k4 < 4; ++k4) {
                    const uint4 wv = w_u4[size_t(b64) * size_t(k128) * 256u + size_t(kt) * 256u + size_t(lane_base + k4)];
                    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
                    uint32_t wsu = 0u, dot = 0u;
                    for (int q = 0; q < 4; ++q) {
                        uint32_t lo = ww[q] & 0x0F0F0F0Fu, hi = (ww[q] >> 4) & 0x0F0F0F0Fu;
                        wsu = __dp4a(lo, 0x01010101u, wsu);
                        wsu = __dp4a(hi, 0x01010101u, wsu);
                        const uint32_t* xp = x_u32.data() + size_t(r) * size_t(k_u32) + size_t(kt * 32 + k4 + q * 8);
                        dot = __dp4a(lo, xp[0], dot);
                        dot = __dp4a(hi, xp[4], dot);
                    }
                    const int32_t hb = (k4 == 0) ? h_bias[h_off] : 0;
                    const int32_t adj = int32_t(dot - (wsu << 7)) + hb;
                    lane_acc[k4] = fmaf(float(adj), hs, lane_acc[k4]);
                }
            }
            const float ref = ((lane_acc[0] + lane_acc[1]) + (lane_acc[2] + lane_acc[3])) * (w_scales[row] * out_scale);
            const float got = y_tight[size_t(r) * size_t(logical_n_out) + size_t(row)];
            uint32_t bu = 0, bg = 0;
            std::memcpy(&bu, &ref, 4);
            std::memcpy(&bg, &got, 4);
            if (bu != bg) {
                std::printf("FAIL[PH128] 0-ULP mismatch rows=%d r=%d col=%d got=%g (0x%08x) ref=%g (0x%08x)\n",
                            rows, r, row, got, bg, ref, bu);
                return false;
            }
        }
    }
    return true;
}

static bool test_fw_rn_r16(int rows, int n_in, int logical_n_out, uint32_t seed) {
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int n_pad = ((logical_n_out + 63) / 64) * 64;
    const int n_b64 = n_pad / 64;
    const int n_b32 = n_pad / 32;

    std::vector<uint4> w_u4(size_t(n_b64) * size_t(k128) * 256u);
    for (auto& v : w_u4) v = make_uint4(rng_u32(seed), rng_u32(seed), rng_u32(seed), rng_u32(seed));
    std::vector<float> w_scales(static_cast<size_t>(logical_n_out));
    std::vector<uint32_t> w_sums(static_cast<size_t>(logical_n_out));
    for (int i = 0; i < logical_n_out; ++i) {
        w_scales[i] = 0.01f * (float(int(rng_u32(seed) % 201) - 100) / 100.0f);
        w_sums[i] = rng_u32(seed) % 16000u;
    }
    // Tight heap allocations (exact `rows`)!
    std::vector<uint32_t> x_u32(size_t(rows) * size_t(k_u32));
    for (auto& x : x_u32) x = rng_u32(seed);
    std::vector<float> x_scales(static_cast<size_t>(rows));
    std::vector<uint32_t> x_sums(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
        x_scales[r] = 0.005f * (float(int(rng_u32(seed) % 200) - 100) / 100.0f);
        x_sums[r] = rng_u32(seed) % 300000u;
    }
    const float out_scale = 0.85f;
    constexpr uint32_t kCanaryBits = 0x7FC0BEEFu;
    float canary_f = 0.0f; std::memcpy(&canary_f, &kCanaryBits, 4);
    std::vector<float> y_tight(size_t(rows) * size_t(logical_n_out), canary_f);
    std::vector<float> y_can(size_t(rows + 2) * size_t(logical_n_out), canary_f);

    for (int pass_buf = 0; pass_buf < 2; ++pass_buf) {
        float* y_ptr = (pass_buf == 0) ? y_tight.data() : y_can.data();
        for (int b32 = 0; b32 < n_b32; ++b32) {
            SimCta128 cta;
            std::vector<std::thread> ths;
            ths.reserve(128);
            for (int t = 0; t < 128; ++t) {
                ths.emplace_back([&, t]() {
                    g_cta = &cta;
                    blockIdx = {unsigned(b32), 0u, 0u};
                    gridDim = {unsigned(n_b32), 1u, 1u};
                    threadIdx = {unsigned(t), 0u, 0u};
                    imma_u4_c64_fw_rN_kernel<128, true, 16, 512>(
                        w_u4.data(), w_scales.data(), w_sums.data(),
                        x_u32.data(), x_scales.data(), x_sums.data(),
                        y_ptr, n_in, logical_n_out, rows, out_scale);
                });
            }
            for (auto& th : ths) th.join();
            if (cta.bar_calls.load() != 128u) {
                std::printf("FAIL[FW_RN] rows=%d b32=%d expected 1 barrier (128 calls), got %llu\n",
                            rows, b32, static_cast<unsigned long long>(cta.bar_calls.load()));
                return false;
            }
        }
    }

    for (size_t i = size_t(rows) * size_t(logical_n_out); i < y_can.size(); ++i) {
        uint32_t bits = 0; std::memcpy(&bits, &y_can[i], 4);
        if (bits != kCanaryBits) {
            std::printf("FAIL[FW_RN] OOB write into y canary at idx=%zu (rows=%d n_out=%d)\n",
                        i, rows, logical_n_out);
            return false;
        }
    }

    const uint32_t bias_k = uint32_t(n_in) << 10;
    for (int r = 0; r < rows; ++r) {
        for (int row = 0; row < logical_n_out; ++row) {
            const int b32 = row / 32;
            const int b64 = b32 >> 1;
            const int local_r = row % 32;
            const int lane_base = (b32 & 1) * 128 + local_r * 4;
            uint32_t acc = 0u;
            for (int kt = 0; kt < k128; ++kt) {
                for (int k4 = 0; k4 < 4; ++k4) {
                    const uint4 wv = w_u4[size_t(b64) * size_t(k128) * 256u + size_t(kt) * 256u + size_t(lane_base + k4)];
                    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
                    for (int q = 0; q < 4; ++q) {
                        uint32_t lo = ww[q] & 0x0F0F0F0Fu, hi = (ww[q] >> 4) & 0x0F0F0F0Fu;
                        const uint32_t* xp = x_u32.data() + size_t(r) * size_t(k_u32) + size_t(kt * 32 + k4 + q * 8);
                        acc = __dp4a(lo, xp[0], acc);
                        acc = __dp4a(hi, xp[4], acc);
                    }
                }
            }
            const float ref = float(int32_t(acc - (w_sums[row] << 7) - (x_sums[r] << 3) + bias_k)) *
                              (w_scales[row] * out_scale * x_scales[r]);
            const float got = y_tight[size_t(r) * size_t(logical_n_out) + size_t(row)];
            uint32_t bu = 0, bg = 0;
            std::memcpy(&bu, &ref, 4);
            std::memcpy(&bg, &got, 4);
            if (bu != bg) {
                std::printf("FAIL[FW_RN] 0-ULP mismatch rows=%d r=%d col=%d got=%g (0x%08x) ref=%g (0x%08x)\n",
                            rows, r, row, got, bg, ref, bu);
                return false;
            }
        }
    }
    return true;
}

int main() {
    const struct { int rows; int n_in; int n_out; uint32_t seed; } cases[] = {
        {9,  256,  19, 0x1001u},
        {11, 256,  32, 0x2002u},
        {15, 2048, 32, 0x3003u},
        {16, 2048, 32, 0x4004u},
    };
    for (const auto& c : cases) {
        if (!test_ph128_r16(c.rows, c.n_in, c.n_out, c.seed)) return 2;
        if (!test_fw_rn_r16(c.rows, c.n_in, c.n_out, c.seed ^ 0x55AAu)) return 3;
    }
    std::printf("WO_R16_128T_OK\n");
    return 0;
}
"""
    )
    rc, out, err_s = _compile_and_run_cpp(cpp, tmpdir, "wo_r16_128t_sim", sanitize=sanitize)
    if rc != 0 or "WO_R16_128T_OK" not in out:
        return [Finding("R1_SIM_WO_R16_FAIL", f"rc={rc} out={out!r} err={err_s[-1500:]}")]
    return []


def run_live_moe_r16_gu_256t_oracle(u4_src: str, tmpdir: Path, sanitize: bool = True) -> List[Finding]:
    """Live 256T ASan+UBSan oracle for MoE R16 GU SUB_R=4 1-pass (8 KiB LDS):
    verifies 0-barrier eid<0/a>=rr exit, 1-pass barrier count (<=5 shared / <=6 routed per chunk),
    multi-chunk cnt in {1,2,3,4,6,10}, HAS_SHARED in {T(256,512), F}, and 0-ULP bit-exact SwiGLU."""
    hip_dev, err = preprocess_view(u4_src, PREPROC_MODES["HIP_DEVICE"])
    if err:
        return [Finding("R2_SIM_PP_ERR", err)]
    parts: List[str] = []
    for fname in ("u4_reduce4_u32_pair_smem", "u4_r16_pack_put", "u4_r16_pack_get16", "dp_u4_exact", K_GU_R16):
        fn = extract_function(hip_dev, fname)
        if not fn:
            return [Finding("R2_SIM_EXTRACT_FAIL", f"cannot extract {fname} from HIP_DEVICE")]
        parts.append(_hostify_device_code(fn))

    cpp = (
        _COMMON_HOST_RUNTIME_CPP
        + """
struct SimCta256 {
    std::barrier<> cta_bar{256};
    std::barrier<> wave_bar[8] = {
        std::barrier<>{32}, std::barrier<>{32}, std::barrier<>{32}, std::barrier<>{32},
        std::barrier<>{32}, std::barrier<>{32}, std::barrier<>{32}, std::barrier<>{32}
    };
    uint32_t shfl_buf[8][32] = {};
    std::atomic<uint64_t> bar_calls{0};
};
thread_local Dim3 blockIdx{}, threadIdx{}, blockDim{256, 1, 1}, gridDim{1, 1, 1};
thread_local SimCta256* g_cta = nullptr;

static inline void __syncthreads() {
    g_cta->bar_calls.fetch_add(1, std::memory_order_relaxed);
    g_cta->cta_bar.arrive_and_wait();
}
static inline uint32_t __shfl_xor_sync(uint32_t, uint32_t v, int mask) {
    int w = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31);
    g_cta->shfl_buf[w][lane] = v;
    g_cta->wave_bar[w].arrive_and_wait();
    uint32_t r = g_cta->shfl_buf[w][lane ^ mask];
    g_cta->wave_bar[w].arrive_and_wait();
    return r;
}

"""
        + "\n\n".join(parts)
        + r"""

static uint32_t rng_u32(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

static float ref_gu_swiglu(const uint4* w_g, const float* wg_sc, const uint32_t* wg_su,
                           const uint4* w_u, const float* wu_sc, const uint32_t* wu_su,
                           const uint32_t* x_row, float x_sc, uint32_t x_su,
                           int row, float g_os, float u_os, float cl) {
    const int b32 = row / 32;
    const int b64 = b32 >> 1;
    const int col = row % 32;
    const int lane_base = (b32 & 1) * 128 + col * 4;
    uint32_t dg = 0u, du = 0u;
    for (int k = 0; k < 16; ++k) {
        for (int k4 = 0; k4 < 4; ++k4) {
            const size_t idx = size_t(b64) * 16u * 256u + size_t(k) * 256u + size_t(lane_base + k4);
            const uint4 wg = w_g[idx], wu = w_u[idx];
            const uint32_t gw[4] = {wg.x, wg.y, wg.z, wg.w};
            const uint32_t uw[4] = {wu.x, wu.y, wu.z, wu.w};
            for (int q = 0; q < 4; ++q) {
                const uint32_t* xp = x_row + size_t(k * 32 + k4 + q * 8);
                dg = __dp4a(gw[q] & 0x0F0F0F0Fu, xp[0], dg);
                dg = __dp4a((gw[q] >> 4) & 0x0F0F0F0Fu, xp[4], dg);
                du = __dp4a(uw[q] & 0x0F0F0F0Fu, xp[0], du);
                du = __dp4a((uw[q] >> 4) & 0x0F0F0F0Fu, xp[4], du);
            }
        }
    }
    const int32_t sg_i = int32_t(dg - (wg_su[row] << 7) - (x_su << 3) + (2048u << 10));
    const int32_t su_i = int32_t(du - (wu_su[row] << 7) - (x_su << 3) + (2048u << 10));
    float gv = float(sg_i) * (wg_sc[row] * g_os * x_sc);
    float uv = float(su_i) * (wu_sc[row] * u_os * x_sc);
    if (cl > 0.0f) {
        gv = fminf(gv, cl);
        uv = fminf(fmaxf(uv, -cl), cl);
    }
    return (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
}

template <bool HAS_SHARED, bool SPLIT_PROJ>
static bool run_case(const char* tag, int n, int sh_n_ff, const std::vector<int32_t>& ids,
                     int target_bx, int target_by, int expect_max_bars_per_thread,
                     bool expect_zero_bar, uint32_t seed) {
    const int rr = n * 8;
    constexpr int n_exp = 4;
    // Build compact expert buffers: gate_u4 (8 b64 * 16 * 256 * 16B = 512 KiB) + up_u4 (512 KiB) + sc(2KiB) + su(2KiB)
    constexpr size_t kMatU4Bytes = 8u * 16u * 256u * sizeof(uint4); // 524288 B (n_ff=512 -> 8 b64)
    constexpr size_t kScBytes = 512u * sizeof(float);
    constexpr size_t kSuBytes = 512u * sizeof(uint32_t);
    constexpr size_t kHalfStride = kMatU4Bytes + kScBytes + kSuBytes;
    constexpr size_t kGateOff = 0u;
    constexpr size_t kUpOff = kHalfStride;
    constexpr size_t kScOff = kMatU4Bytes;
    constexpr size_t kSuOff = kMatU4Bytes + kScBytes;

    std::vector<std::vector<uint8_t>> exps(n_exp + 1);
    std::vector<const void*> slot_ptrs(n_exp);
    for (int e = 0; e <= n_exp; ++e) {
        exps[e].resize(2u * kHalfStride);
        auto* u32p = reinterpret_cast<uint32_t*>(exps[e].data());
        for (size_t i = 0; i < exps[e].size() / 4u; ++i) u32p[i] = rng_u32(seed);
        for (size_t off : {kGateOff, kUpOff}) {
            auto* scp = reinterpret_cast<float*>(exps[e].data() + off + kScOff);
            auto* sup = reinterpret_cast<uint32_t*>(exps[e].data() + off + kSuOff);
            for (int r = 0; r < 512; ++r) {
                scp[r] = 0.008f * (float(int(rng_u32(seed) % 201) - 100) / 100.0f);
                sup[r] = rng_u32(seed) % 14000u;
            }
        }
        if (e < n_exp) slot_ptrs[e] = exps[e].data();
    }
    const uint8_t* sh_g = exps[n_exp].data() + kGateOff;
    const uint8_t* sh_u = exps[n_exp].data() + kUpOff;

    // Distinct asymmetric x_u32 across all n rows AND between [0..255] and [256..511] (kills ROW_STRIDE=256 bug!)
    std::vector<uint32_t> x_u32(size_t(n) * 512u);
    std::vector<float> x_scales(static_cast<size_t>(n));
    std::vector<uint32_t> x_sums(static_cast<size_t>(n));
    for (int r = 0; r < n; ++r) {
        for (int i = 0; i < 512; ++i) {
            x_u32[size_t(r) * 512u + size_t(i)] = rng_u32(seed) ^ uint32_t((r + 1) * 0x01010101u) ^ (i >= 256 ? 0x5A5A5A5Au : 0u);
        }
        x_scales[r] = 0.004f * (float(int(rng_u32(seed) % 200) - 100) / 100.0f);
        x_sums[r] = rng_u32(seed) % 260000u;
    }

    constexpr uint32_t kCanary = 0x7FC0BEEFu;
    float cf = 0.0f; std::memcpy(&cf, &kCanary, 4);
    std::vector<float> h_buf(size_t(rr) * 512u, cf);
    std::vector<float> sh_h_buf(size_t(n) * size_t(sh_n_ff), cf);
    const float clamp_lim = 7.0f;
    const float sh_gs = 0.9f, sh_us = 1.1f;

    SimCta256 cta;
    std::vector<std::thread> ths;
    ths.reserve(256);
    for (int t = 0; t < 256; ++t) {
        ths.emplace_back([&, t]() {
            g_cta = &cta;
            blockIdx = {unsigned(target_bx), unsigned(target_by), 0u};
            gridDim = {16u, unsigned(rr + 16), 1u};
            threadIdx = {unsigned(t), 0u, 0u};
            imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel<HAS_SHARED, SPLIT_PROJ, 4>(
                slot_ptrs.data(), ids.data(),
                x_u32.data(), x_scales.data(), x_sums.data(),
                h_buf.data(),
                kGateOff, kUpOff, kScOff, kSuOff,
                n, rr, clamp_lim,
                sh_g, kScOff, kSuOff,
                sh_u, kScOff, kSuOff,
                sh_h_buf.data(), clamp_lim, sh_gs, sh_us, sh_n_ff);
        });
    }
    for (auto& th : ths) th.join();

    const uint64_t bars_per_t = cta.bar_calls.load() / 256u;
    if (expect_zero_bar) {
        if (cta.bar_calls.load() != 0u) {
            std::printf("FAIL[%s] expected 0 barriers on early exit, got %llu\n",
                        tag, static_cast<unsigned long long>(cta.bar_calls.load()));
            return false;
        }
        return true;
    }
    if (expect_max_bars_per_thread > 0 && int(bars_per_t) > expect_max_bars_per_thread) {
        std::printf("FAIL[%s] barrier budget exceeded: got %llu/thread > max %d (1-pass contract violated!)\n",
                    tag, static_cast<unsigned long long>(bars_per_t), expect_max_bars_per_thread);
        return false;
    }

    // Verify every written output against exact CPU golden reference (0-ULP bit-exact!)
    const int sh_rows_per_slot = (sh_n_ff == 256) ? 8 : 4;
    const int sh_slots = HAS_SHARED ? ((n + sh_rows_per_slot - 1) / sh_rows_per_slot) : 0;
    const bool is_sh = HAS_SHARED && (target_by < sh_slots);
    const int b32_eff = (is_sh && sh_n_ff == 256) ? (target_bx & 7) : target_bx;

    if (is_sh) {
        const int sh_half = (sh_n_ff == 256) ? (target_bx >> 3) : 0;
        const int r0 = target_by * sh_rows_per_slot + sh_half * 4;
        const int cnt = std::min(4, std::max(0, n - r0));
        for (int i = 0; i < cnt; ++i) {
            const int tk = r0 + i;
            for (int col = 0; col < 32; ++col) {
                const int row = b32_eff * 32 + col;
                const float ref = ref_gu_swiglu(
                    reinterpret_cast<const uint4*>(sh_g),
                    reinterpret_cast<const float*>(sh_g + kScOff),
                    reinterpret_cast<const uint32_t*>(sh_g + kSuOff),
                    reinterpret_cast<const uint4*>(sh_u),
                    reinterpret_cast<const float*>(sh_u + kScOff),
                    reinterpret_cast<const uint32_t*>(sh_u + kSuOff),
                    x_u32.data() + size_t(tk) * 512u, x_scales[tk], x_sums[tk],
                    row, sh_gs, sh_us, clamp_lim);
                const float got = sh_h_buf[size_t(tk) * size_t(sh_n_ff) + size_t(row)];
                uint32_t br = 0, bg = 0; std::memcpy(&br, &ref, 4); std::memcpy(&bg, &got, 4);
                if (br != bg) {
                    std::printf("FAIL[%s] SH 0-ULP mismatch tk=%d row=%d got=%g (0x%08x) ref=%g (0x%08x)\n",
                                tag, tk, row, got, bg, ref, br);
                    return false;
                }
            }
        }
    } else {
        const int a = target_by - sh_slots;
        const int eid = ids[a];
        const uint8_t* eb = exps[eid].data();
        const int tok0 = a >> 3;
        std::vector<std::pair<int, int>> expected_slots;
        expected_slots.push_back({a, tok0});
        for (int tn = tok0 + 1; tn < n; ++tn) {
            for (int s = 0; s < 8; ++s) {
                if (ids[tn * 8 + s] == eid) {
                    expected_slots.push_back({tn * 8 + s, tn});
                    break;
                }
            }
        }
        for (auto [dst_a, tk] : expected_slots) {
            for (int col = 0; col < 32; ++col) {
                const int row = b32_eff * 32 + col;
                const float ref = ref_gu_swiglu(
                    reinterpret_cast<const uint4*>(eb + kGateOff),
                    reinterpret_cast<const float*>(eb + kGateOff + kScOff),
                    reinterpret_cast<const uint32_t*>(eb + kGateOff + kSuOff),
                    reinterpret_cast<const uint4*>(eb + kUpOff),
                    reinterpret_cast<const float*>(eb + kUpOff + kScOff),
                    reinterpret_cast<const uint32_t*>(eb + kUpOff + kSuOff),
                    x_u32.data() + size_t(tk) * 512u, x_scales[tk], x_sums[tk],
                    row, 1.0f, 1.0f, clamp_lim);
                const float got = h_buf[size_t(dst_a) * 512u + size_t(row)];
                uint32_t br = 0, bg = 0; std::memcpy(&br, &ref, 4); std::memcpy(&bg, &got, 4);
                if (br != bg) {
                    std::printf("FAIL[%s] ROUTED 0-ULP mismatch dst_a=%d tk=%d row=%d got=%g (0x%08x) ref=%g (0x%08x)\n",
                                tag, dst_a, tk, row, got, bg, ref, br);
                    return false;
                }
            }
        }
    }
    return true;
}

int main() {
    const int n = 12;
    const int rr = n * 8;
    std::vector<int32_t> ids(rr, -1);
    // Token 0..9 all select eid=2 (cnt=10 -> exercises 3 chunks: 4 + 4 + 2!)
    for (int t = 0; t < 10; ++t) ids[t * 8 + 0] = 2;
    // Token 0..3 select eid=1 (cnt=4 -> single full 4-row chunk!)
    for (int t = 0; t < 4; ++t) ids[t * 8 + 1] = 1;
    // Token 0..5 select eid=3 (cnt=6 -> 2 chunks: 4 + 2!)
    for (int t = 0; t < 6; ++t) ids[t * 8 + 2] = 3;
    // Token 0 alone selects eid=0 (cnt=1 -> single 1-row chunk!)
    ids[0 * 8 + 3] = 0;
    // Slot 4 stays -1 (tests 0-barrier early exit)

    // For HAS_SHARED=true, sh_n_ff=256, n=12: sh_rows_per_slot=8 -> sh_slots=2.
    // 1) Early exit: eid == -1 and a == rr -> strictly 0 barriers!
    if (!run_case<true, true>("early_neg1", n, 256, ids, 3, 2 + 4, 0, true, 0x111u)) return 2;
    if (!run_case<true, true>("early_oob",  n, 256, ids, 3, 2 + rr, 0, true, 0x112u)) return 2;

    // 2) Single-chunk 1-pass barrier budget:
    //    Old 2-pass used 7 (shared) / 8 (routed) barriers per chunk; 1-pass uses <= 5 (shared) / <= 6 (routed)!
    if (!run_case<true, true>("sh256_half0",  n, 256, ids, 2, 0, 5, false, 0x201u)) return 3;
    if (!run_case<true, true>("sh256_half1",  n, 256, ids, 10, 0, 5, false, 0x202u)) return 3;
    if (!run_case<true, true>("sh512_slot0",  n, 512, ids, 5, 0, 5, false, 0x203u)) return 3;
    if (!run_case<false, true>("routed_cnt1", n, 512, ids, 1, 3, 6, false, 0x301u)) return 4;
    if (!run_case<false, true>("routed_cnt4", n, 512, ids, 4, 1, 6, false, 0x302u)) return 4;
    // 3) Multi-chunk (cnt=6 -> 2 chunks, cnt=10 -> 3 chunks): verifies inter-chunk WAR barrier & 0-ULP!
    if (!run_case<false, true>("routed_cnt6",  n, 512, ids, 7, 2, 10, false, 0x303u)) return 5;
    if (!run_case<true,  true>("routed_cnt10", n, 256, ids, 6, 2 + 0, 14, false, 0x304u)) return 6;
    // 4) Non-SPLIT_PROJ path must also remain 0-ULP intact!
    if (!run_case<false, false>("nosplit_cnt4", n, 512, ids, 2, 1, 0, false, 0x401u)) return 7;

    std::printf("MOE_R16_GU_256T_OK\n");
    return 0;
}
"""
    )
    rc, out, err_s = _compile_and_run_cpp(cpp, tmpdir, "moe_r16_gu_256t_sim", sanitize=sanitize)
    if rc != 0 or "MOE_R16_GU_256T_OK" not in out:
        return [Finding("R2_SIM_MOE_GU_FAIL", f"rc={rc} out={out!r} err={err_s[-1500:]}")]
    return []


def run_live_i8g64_dualrank_256t_oracle(tp2_src: str, tmpdir: Path, sanitize: bool = True) -> List[Finding]:
    """Live 256T Dual-Rank ASan+UBSan oracle for sym_tp2_i8_pack_write & sym_tp2_i8_read_and_sum:
    covers small subnormal-trap residuals (6.5e-5, 1e-4, 5e-4, 2e-3, 6e-3), FP16 underflow
    (1e-9 -> zero div-by-zero!), exact zero, extreme outlier (1e5), wire amax contract,
    strict 0-ULP Rank0 == Rank1 bit symmetry, and i8g256 regression."""
    hip_dev, err = preprocess_view(tp2_src, PREPROC_MODES["HIP_DEVICE"])
    if err:
        return [Finding("R3_SIM_PP_ERR", err)]
    pack_fn = extract_function(hip_dev, FN_I8_PACK)
    read_fn = extract_function(hip_dev, FN_I8_READ)
    if not pack_fn or not read_fn:
        return [Finding("R3_SIM_EXTRACT_FAIL", "cannot extract sym_tp2_i8_pack_write / read_and_sum")]

    dev_code = _hostify_device_code(pack_fn) + "\n\n" + _hostify_device_code(read_fn)
    cpp = (
        _COMMON_HOST_RUNTIME_CPP
        + r"""
// IEEE-754 exact F32 <-> F16 (round-to-nearest-even, full subnormal & underflow support)
static inline uint16_t f32_to_f16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0u) return uint16_t(sign | 0x7E00u | (mant >> 13));
        return uint16_t(sign | 0x7C00u);
    }
    int32_t e = int32_t(exp) - 127 + 15;
    if (e >= 31) return uint16_t(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return uint16_t(sign);
        uint32_t m = mant | 0x800000u;
        uint32_t shift = uint32_t(14 - e);
        uint32_t half_bit = 1u << (shift - 1u);
        uint32_t rem_mask = (1u << shift) - 1u;
        uint32_t rem = m & rem_mask;
        uint32_t res = m >> shift;
        if (rem > half_bit || (rem == half_bit && (res & 1u))) ++res;
        return uint16_t(sign | res);
    }
    uint32_t r = mant + 0x0FFFu + ((mant >> 13) & 1u);
    if (r >= 0x00800000u) {
        return (e + 1 >= 31) ? uint16_t(sign | 0x7C00u) : uint16_t(sign | (uint32_t(e + 1) << 10));
    }
    return uint16_t(sign | (uint32_t(e) << 10) | (r >> 13));
}

static inline float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) bits = sign;
        else {
            uint32_t m = mant, e = 113u;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            bits = sign | (e << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

struct __half { uint16_t bits = 0u; __half() = default; explicit __half(uint16_t b) : bits(b) {} };
static inline __half __float2half_rn(float f) { return __half{f32_to_f16_bits(f)}; }
static inline float __half2float(__half h) { return f16_bits_to_f32(h.bits); }
static inline uint16_t __half_as_ushort(__half h) { return h.bits; }
static inline __half __ushort_as_half(uint16_t u) { return __half{u}; }
static inline float sym_tp2_clamp_f16(float x) { return fminf(fmaxf(x, -65504.0f), 65504.0f); }

struct DualCta {
    std::barrier<> cta_bar{256};
    std::barrier<> wave_bar[8] = {
        std::barrier<>{32}, std::barrier<>{32}, std::barrier<>{32}, std::barrier<>{32},
        std::barrier<>{32}, std::barrier<>{32}, std::barrier<>{32}, std::barrier<>{32}
    };
    uint32_t shfl_buf[8][32] = {};
};
thread_local Dim3 threadIdx{}, blockIdx{}, blockDim{256, 1, 1}, gridDim{1, 1, 1};
thread_local DualCta* g_cta = nullptr;

static inline uint32_t __shfl_xor(uint32_t v, int mask, int = 32) {
    int w = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31);
    g_cta->shfl_buf[w][lane] = v;
    g_cta->wave_bar[w].arrive_and_wait();
    uint32_t r = g_cta->shfl_buf[w][lane ^ mask];
    g_cta->wave_bar[w].arrive_and_wait();
    return r;
}
static inline float __shfl_xor(float v, int mask, int width = 32) {
    uint32_t u = 0; std::memcpy(&u, &v, 4);
    uint32_t r = __shfl_xor(u, mask, width);
    float f = 0; std::memcpy(&f, &r, 4);
    return f;
}
static inline uint32_t __shfl(uint32_t v, int src_lane, int = 32) {
    int w = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31);
    g_cta->shfl_buf[w][lane] = v;
    g_cta->wave_bar[w].arrive_and_wait();
    uint32_t r = g_cta->shfl_buf[w][src_lane & 31];
    g_cta->wave_bar[w].arrive_and_wait();
    return r;
}
static inline uint2 sym_tp2_ld_vol_u2(const void* p) {
    std::atomic_thread_fence(std::memory_order_acquire);
    return *reinterpret_cast<const uint2*>(p);
}
static inline uint32_t sym_tp2_ld_vol_u32(const void* p) {
    std::atomic_thread_fence(std::memory_order_acquire);
    return *reinterpret_cast<const uint32_t*>(p);
}

namespace rank0_sim {
"""
        + dev_code
        + """
} // namespace rank0_sim
namespace rank1_sim {
"""
        + dev_code
        + r"""
} // namespace rank1_sim

static uint32_t rng_u32(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
static float rng_unit(uint32_t& s) {
    return float(int32_t(rng_u32(s) & 0xFFFFu) - 32768) / 32768.0f;
}

template <int GROUP_SZ>
static bool run_dualrank_row(const char* tag,
                             const std::vector<float>& in0,
                             const std::vector<float>& in1,
                             std::vector<float>& out0,
                             std::vector<float>& out1,
                             std::vector<uint32_t>& wire0,
                             std::vector<uint32_t>& wire1) {
    wire0.assign(528u, 0xA5A5A5A5u);
    wire1.assign(528u, 0xA5A5A5A5u);
    out0.assign(2048u, 0.0f);
    out1.assign(2048u, 0.0f);
    std::barrier<> inter_rank_bar(512);
    DualCta cta0, cta1;
    auto run_rank = [&](int rk, DualCta* cta) {
        std::vector<std::thread> ths;
        ths.reserve(256);
        for (int t = 0; t < 256; ++t) {
            ths.emplace_back([&, t]() {
                g_cta = cta;
                threadIdx = {unsigned(t), 0u, 0u};
                const auto* inp = (rk == 0) ? in0.data() : in1.data();
                float4 a0 = make_float4(inp[t * 8 + 0], inp[t * 8 + 1], inp[t * 8 + 2], inp[t * 8 + 3]);
                float4 a1 = make_float4(inp[t * 8 + 4], inp[t * 8 + 5], inp[t * 8 + 6], inp[t * 8 + 7]);
                uint2 pk{0u, 0u};
                float my_sc = 0.0f;
                uint32_t* my_dst = (rk == 0) ? wire0.data() : wire1.data();
                const uint32_t* peer_src = (rk == 0) ? wire1.data() : wire0.data();
                if (rk == 0) rank0_sim::sym_tp2_i8_pack_write<GROUP_SZ>(a0, a1, my_dst, t, pk, my_sc);
                else         rank1_sim::sym_tp2_i8_pack_write<GROUP_SZ>(a0, a1, my_dst, t, pk, my_sc);
                inter_rank_bar.arrive_and_wait();
                float4 tot0{}, tot1{};
                if (rk == 0) rank0_sim::sym_tp2_i8_read_and_sum<GROUP_SZ>(pk, my_sc, peer_src, t, tot0, tot1);
                else         rank1_sim::sym_tp2_i8_read_and_sum<GROUP_SZ>(pk, my_sc, peer_src, t, tot0, tot1);
                float* op = (rk == 0) ? out0.data() : out1.data();
                op[t * 8 + 0] = tot0.x; op[t * 8 + 1] = tot0.y; op[t * 8 + 2] = tot0.z; op[t * 8 + 3] = tot0.w;
                op[t * 8 + 4] = tot1.x; op[t * 8 + 5] = tot1.y; op[t * 8 + 6] = tot1.z; op[t * 8 + 7] = tot1.w;
            });
        }
        for (auto& th : ths) th.join();
    };
    std::thread r0(run_rank, 0, &cta0), r1(run_rank, 1, &cta1);
    r0.join(); r1.join();

    // Universal invariant 1: every output is finite & 0-ULP Rank0 == Rank1 bit-exact!
    for (int i = 0; i < 2048; ++i) {
        if (!std::isfinite(out0[i]) || !std::isfinite(out1[i])) {
            std::printf("FAIL[%s] non-finite output at i=%d: r0=%g r1=%g\n", tag, i, out0[i], out1[i]);
            return false;
        }
        uint32_t b0 = 0, b1 = 0;
        std::memcpy(&b0, &out0[i], 4);
        std::memcpy(&b1, &out1[i], 4);
        if (b0 != b1) {
            std::printf("FAIL[%s] 0-ULP ASYMMETRY at i=%d: r0=%g (0x%08x) != r1=%g (0x%08x)\n",
                        tag, i, out0[i], b0, out1[i], b1);
            return false;
        }
    }
    return true;
}

static double group_rel_rmse(const std::vector<float>& got,
                             const std::vector<float>& in0,
                             const std::vector<float>& in1,
                             int beg, int len) {
    double se = 0.0, sr = 0.0;
    for (int i = beg; i < beg + len; ++i) {
        double ex = double(in0[i]) + double(in1[i]);
        double d = double(got[i]) - ex;
        se += d * d;
        sr += ex * ex;
    }
    return std::sqrt(se / std::max(sr, 1e-30));
}

int main() {
    uint32_t seed = 0xCAFE2026u;
    std::vector<float> in0(2048u, 0.0f), in1(2048u, 0.0f), out0, out1;
    std::vector<uint32_t> wire0, wire1;

    // ----------------------------------------------------------------------
    // Case A (i8g64): Pack ALL adversarial regimes into distinct 64-elem groups!
    //   g0: amax = 6.5e-5 (just above FP16 normal min 6.10e-5; old am/127 -> 5.1e-7 subnormal collapse!)
    //   g1: amax = 1.0e-4 (old am/127 -> 7.87e-7 subnormal -> ~1.6% scale error!)
    //   g2: amax = 5.0e-4
    //   g3: amax = 2.0e-3
    //   g4: amax = 6.0e-3
    //   g5: amax = 1.0e-9 (FP16 underflow: am > 0, f16(am) == 0 -> kills missing am_f16>0 guard & div-by-zero!)
    //   g6: amax = 0.0    (exact zero group)
    //   g7: amax = 1.0e5  (extreme outlier > 65504 -> clamped, finite, 0-ULP symmetric, isolated)
    //   g8..g31: mixed normal amplitudes [0.05 .. 12.0]
    // ----------------------------------------------------------------------
    const float g_amps[32] = {
        6.5e-5f, 1.0e-4f, 5.0e-4f, 2.0e-3f, 6.0e-3f, 1.0e-9f, 0.0f, 1.0e5f,
        0.05f, 0.2f, 0.8f, 1.5f, 3.0f, 7.5f, 12.0f, 0.01f,
        6.5e-5f, 1.0e-4f, 5.0e-4f, 2.0e-3f, 6.0e-3f, 0.5f, 1.0f, 2.0f,
        0.1f, 0.3f, 0.7f, 1.2f, 4.0f, 9.0f, 0.02f, 0.4f,
    };
    for (int g = 0; g < 32; ++g) {
        const float amp = g_amps[g];
        for (int j = 0; j < 64; ++j) {
            const int idx = g * 64 + j;
            if (amp == 0.0f) {
                in0[idx] = 0.0f; in1[idx] = 0.0f;
            } else if (g == 5) {
                // Include exact 0.0f alongside +/-1e-9 so 0.0f * (127.0f/0.0f) -> NaN immediately!
                in0[idx] = (j == 0) ? amp : ((j & 1) ? 0.0f : -0.5f * amp);
                in1[idx] = (j == 1) ? -amp : ((j & 1) ? 0.25f * amp : 0.0f);
            } else {
                // Force exact peak +/-amp at j==0/j==1 so amax == amp deterministically,
                // and fill remaining lanes with well-conditioned non-cancelling distribution.
                if (j == 0) { in0[idx] = amp; in1[idx] = 0.6f * amp; }
                else if (j == 1) { in0[idx] = 0.5f * amp; in1[idx] = amp; }
                else {
                    float a = rng_unit(seed) * 0.9f * amp;
                    float b = rng_unit(seed) * 0.9f * amp;
                    // Avoid near-exact cancellation so rel RMSE reflects quantization accurately.
                    if (std::fabs(a + b) < 0.15f * amp) b = (a >= 0.0f ? 0.35f : -0.35f) * amp;
                    in0[idx] = a; in1[idx] = b;
                }
            }
        }
    }

    if (!run_dualrank_row<64>("i8g64_adversarial", in0, in1, out0, out1, wire0, wire1)) return 2;

    // Verify wire tail stores FP16(clamp(amax)) (NOT amax/127)!
    for (int g = 0; g < 32; ++g) {
        const uint32_t pair = wire0[512u + size_t(g >> 1)];
        const uint16_t hb = (g & 1) ? uint16_t(pair >> 16) : uint16_t(pair & 0xFFFFu);
        const float w_val = f16_bits_to_f32(hb);
        const float exp_amax = f16_bits_to_f32(f32_to_f16_bits(sym_tp2_clamp_f16(g_amps[g])));
        if (g == 5 || g == 6) {
            if (w_val != 0.0f) {
                std::printf("FAIL[i8g64] g=%d expected wire half == 0.0f, got %g\n", g, w_val);
                return 3;
            }
        } else {
            const double rel = std::fabs(double(w_val) - double(exp_amax)) / std::max(double(exp_amax), 1e-12);
            if (rel > 0.02) {
                std::printf("FAIL[i8g64] g=%d wire half=%g != expected amax=%g (rel=%.4f; still storing am/127?)\n",
                            g, w_val, exp_amax, rel);
                return 4;
            }
        }
    }

    // Verify small subnormal-trap groups (g0..g4, g16..g20) AND all normal groups meet rel RMSE <= 0.006!
    for (int g = 0; g < 32; ++g) {
        if (g == 5 || g == 6) {
            // Underflow (am_f16 == 0) & zero group MUST emit strictly zero wire payload words (0x00000000u)
            // so no NaN/Inf/garbage int8 codes are ever serialized on wire!
            for (int w = 0; w < 16; ++w) {
                const uint32_t w0 = wire0[size_t(g * 16 + w)];
                const uint32_t w1 = wire1[size_t(g * 16 + w)];
                if (w0 != 0u || w1 != 0u) {
                    std::printf("FAIL[i8g64] underflow/zero group g=%d word=%d non-zero wire payload w0=0x%08x w1=0x%08x\n",
                                g, w, w0, w1);
                    return 5;
                }
            }
            for (int j = 0; j < 64; ++j) {
                if (out0[g * 64 + j] != 0.0f) {
                    std::printf("FAIL[i8g64] underflow/zero group g=%d lane=%d got %g != 0\n",
                                g, j, out0[g * 64 + j]);
                    return 5;
                }
            }
            continue;
        }
        if (g == 7) continue; // clamped outlier (already verified finite + 0-ULP symmetric)
        const double rmse = group_rel_rmse(out0, in0, in1, g * 64, 64);
        if (rmse > 0.006) {
            std::printf("FAIL[i8g64] g=%d (amax=%g) rel RMSE=%.6f > 0.006 (subnormal collapse or wrong scale!)\n",
                        g, g_amps[g], rmse);
            return 6;
        }
    }

    // ----------------------------------------------------------------------
    // Case B (i8g256 regression): FP32 scale = amax / 127.0f preserved!
    //   8 groups of 256 elems: {1e-4, 2e-3, 1e-9, 0.0, 1e5, 0.5, 2.0, 8.0}
    // ----------------------------------------------------------------------
    const float g256_amps[8] = {1.0e-4f, 2.0e-3f, 1.0e-9f, 0.0f, 1.0e5f, 0.5f, 2.0f, 8.0f};
    for (int g = 0; g < 8; ++g) {
        const float amp = g256_amps[g];
        for (int j = 0; j < 256; ++j) {
            const int idx = g * 256 + j;
            if (amp == 0.0f) { in0[idx] = 0.0f; in1[idx] = 0.0f; }
            else if (j == 0) { in0[idx] = amp; in1[idx] = 0.6f * amp; }
            else if (j == 1) { in0[idx] = 0.5f * amp; in1[idx] = amp; }
            else {
                float a = rng_unit(seed) * 0.9f * amp;
                float b = rng_unit(seed) * 0.9f * amp;
                if (std::fabs(a + b) < 0.15f * amp) b = (a >= 0.0f ? 0.35f : -0.35f) * amp;
                in0[idx] = a; in1[idx] = b;
            }
        }
    }
    if (!run_dualrank_row<256>("i8g256_regression", in0, in1, out0, out1, wire0, wire1)) return 7;
    for (int g = 0; g < 8; ++g) {
        float w_sc = 0.0f;
        std::memcpy(&w_sc, &wire0[512u + size_t(g)], 4);
        const float exp_sc = g256_amps[g] * (1.0f / 127.0f);
        if (g == 3) {
            if (w_sc != 0.0f) { std::printf("FAIL[i8g256] zero group wire scale != 0\n"); return 8; }
            continue;
        }
        const double srel = std::fabs(double(w_sc) - double(exp_sc)) / std::max(double(exp_sc), 1e-30);
        if (srel > 1e-5) {
            std::printf("FAIL[i8g256] g=%d wire FP32 scale regressed: got=%g exp=%g\n", g, w_sc, exp_sc);
            return 9;
        }
        const double rmse = group_rel_rmse(out0, in0, in1, g * 256, 256);
        if (rmse > 0.008) {
            std::printf("FAIL[i8g256] g=%d (amp=%g) rel RMSE=%.6f > 0.008\n", g, g256_amps[g], rmse);
            return 10;
        }
    }

    std::printf("I8G64_AMAX_256T_OK\n");
    return 0;
}
"""
    )
    rc, out, err_s = _compile_and_run_cpp(cpp, tmpdir, "i8g64_dualrank_256t_sim", sanitize=sanitize)
    if rc != 0 or "I8G64_AMAX_256T_OK" not in out:
        return [Finding("R3_SIM_I8G64_FAIL", f"rc={rc} out={out!r} err={err_s[-1500:]}")]
    return []


# ---------------------------------------------------------------------------
# 4. Live hipcc --offload-arch=gfx1030 ISA Auditor (R4)
# ---------------------------------------------------------------------------

def compile_gfx1030_isa(src_path: Path) -> Dict[str, KernelIsaStats]:
    if src_path in _ISA_CACHE:
        return _ISA_CACHE[src_path]
    hipcc = Path("/opt/rocm/bin/hipcc")
    if not hipcc.exists():
        found = shutil.which("hipcc")
        if not found:
            raise unittest.SkipTest("hipcc not found")
        hipcc = Path(found)

    with tempfile.TemporaryDirectory(prefix="r20_2a_isa_") as td:
        asm_path = Path(td) / (src_path.stem + ".s")
        cmd = [
            str(hipcc), "-O3", "-std=c++20", "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP", "-D__HIP_PLATFORM_AMD__",
            f"-I{HIP_COMPAT}",
            f"-I{GM_SRC}",
            f"-I{ROOT / 'features' / 'grouped-moe' / 'include'}",
            f"-I{UPSTREAM_INC}",
            "-S", "--cuda-device-only", str(src_path), "-o", str(asm_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=240)
        if res.returncode != 0 or not asm_path.exists():
            raise AssertionError(f"hipcc -S failed for {src_path.name}:\n{res.stderr[-2500:]}")
        txt = asm_path.read_text(encoding="utf-8", errors="ignore")

    meta: Dict[str, Dict[str, int]] = {}
    ym = re.search(r"amdhsa\.kernels:\s*\n(.*?)\namdhsa\.target:", txt, re.S)
    assert ym, f"amdhsa.kernels metadata missing in {src_path.name}"
    for blk in re.split(r"\n\s*-\s+\.", "\n" + ym.group(1))[1:]:
        blk = "." + blk
        nm = re.search(r"\.name:\s+(\S+)", blk)
        if not nm:
            continue

        def gi(k: str) -> int:
            mm = re.search(rf"\.{k}:\s+(\d+)", blk)
            return int(mm.group(1)) if mm else -1

        meta[nm.group(1)] = {
            "vgpr": gi("vgpr_count"),
            "sgpr": gi("sgpr_count"),
            "spill_v": gi("vgpr_spill_count"),
            "spill_s": gi("sgpr_spill_count"),
            "priv": gi("private_segment_fixed_size"),
            "lds": gi("group_segment_fixed_size"),
        }

    bodies: Dict[str, str] = {}
    for m in re.finditer(r"^(_Z\S+):\s*; @\1\n(.*?)(?=\n\.Lfunc_end\d+:)", txt, re.M | re.S):
        bodies[m.group(1)] = m.group(2)

    out: Dict[str, KernelIsaStats] = {}
    for name, md in meta.items():
        b = bodies.get(name, "")
        out[name] = KernelIsaStats(
            name=name,
            vgpr=md["vgpr"],
            sgpr=md["sgpr"],
            spill_v=md["spill_v"],
            spill_s=md["spill_s"],
            priv=md["priv"],
            lds=md["lds"],
            flat_all=len(re.findall(r"\bflat_(?:load|store|atomic)\w*", b)),
            s_barrier=len(re.findall(r"\bs_barrier\b", b)),
            v_dot4_u32_u8=len(re.findall(r"\bv_dot4_u32_u8\b", b)),
            glc_x2=len(re.findall(r"\bglobal_load_dwordx2\b[^\n]*\bglc\b", b)),
            glc_x1=len(re.findall(r"\bglobal_load_dword\b[^\n]*\bglc\b", b)),
        )
    _ISA_CACHE[src_path] = out
    return out


# ---------------------------------------------------------------------------
# 5. Self-Contained Clean Golden Fixtures & 12-Mutant Adversarial Kill Matrix (R5)
# ---------------------------------------------------------------------------

GOLDEN_U4_SRC = r"""
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ void u4_reduce4_u32_pair_smem(unsigned int& a, unsigned int& b, uint32_t* s512) {
    (void)s512;
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    b += __shfl_xor_sync(0xffffffffu, b, 1);
    b += __shfl_xor_sync(0xffffffffu, b, 2);
}
#else
__device__ __forceinline__ void u4_reduce4_u32_pair_smem(unsigned int& a, unsigned int& b, uint32_t* s512) {
    const int tid = int(threadIdx.x);
    s512[tid] = a; s512[256 + tid] = b; __syncthreads();
    if ((tid & 3) == 0) {
        a = (s512[tid] + s512[tid + 1]) + (s512[tid + 2] + s512[tid + 3]);
        b = (s512[256 + tid] + s512[256 + tid + 1]) + (s512[256 + tid + 2] + s512[256 + tid + 3]);
    }
    __syncthreads();
}
#endif

__device__ __forceinline__ void u4_r16_pack_put(uint64_t& lo, uint64_t& hi, int pos, uint32_t val) noexcept {
    if (pos < 8) lo |= uint64_t(val & 0xFFu) << (pos * 8);
    else hi |= uint64_t(val & 0xFFu) << ((pos - 8) * 8);
}

__device__ __forceinline__ uint32_t u4_r16_pack_get16(uint64_t lo, uint64_t hi, int off) noexcept {
    if (off < 8) return uint32_t((lo >> (off * 8)) & 0xFFFFu);
    return uint32_t((hi >> ((off - 8) * 8)) & 0xFFFFu);
}

template <int M, int ROW_STRIDE, bool FENCE_TAIL = false>
__device__ __forceinline__ void dp_u4_exact(const uint4& w, const uint32_t* xp,
                                            unsigned int& a0, unsigned int& a1,
                                            unsigned int& a2, unsigned int& a3) {
    static_assert(M == 1 || M == 2 || M == 4);
    auto step_w = [&](uint32_t ww, int off) {
        const uint32_t lo = ww & 0x0F0F0F0Fu;
        const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
        a0 = __dp4a(lo, xp[off], a0); a0 = __dp4a(hi, xp[off + 4], a0);
        if constexpr (M >= 2) {
            a1 = __dp4a(lo, xp[ROW_STRIDE + off], a1); a1 = __dp4a(hi, xp[ROW_STRIDE + off + 4], a1);
        }
        if constexpr (M >= 4) {
            a2 = __dp4a(lo, xp[2 * ROW_STRIDE + off], a2); a2 = __dp4a(hi, xp[2 * ROW_STRIDE + off + 4], a2);
            a3 = __dp4a(lo, xp[3 * ROW_STRIDE + off], a3); a3 = __dp4a(hi, xp[3 * ROW_STRIDE + off + 4], a3);
        }
    };
    step_w(w.x, 0); step_w(w.y, 8); step_w(w.z, 16); step_w(w.w, 24);
}

template <int THREADS, bool USE_SX, int R, int SX_STRIDE = 1024>
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(THREADS, THREADS == 128 && R == 8 ? 4 : R >= 8 ? 2 : THREADS == 256 ? 3 : 6)
#else
__global__ void __launch_bounds__(THREADS, R >= 8 ? 2 : THREADS == 256 ? 3 : 6)
#endif
imma_u4_c64_fw_rN_kernel(const uint4* __restrict__ w_u4,
                         const float* __restrict__ w_scales,
                         const uint32_t* __restrict__ w_sums,
                         const uint32_t* __restrict__ x_u32,
                         const float* __restrict__ x_scales,
                         const uint32_t* __restrict__ x_sums,
                         float* __restrict__ y,
                         int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(THREADS == 128 || THREADS == 256);
    static_assert(R == 2 || R == 4 || R == 8 || R == 16);
    static_assert(SX_STRIDE == 512 || SX_STRIDE == 1024);
    constexpr int kRowsPerCta = THREADS / 4;
    const int tid = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int k4 = tid & 3;
    int b64, lane_off;
    if constexpr (THREADS == 256) { b64 = int(blockIdx.x); lane_off = tid; }
    else { const int b32 = int(blockIdx.x); b64 = b32 >> 1; lane_off = (b32 & 1) * 128 + tid; }
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(lane_off);
    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;
    __shared__ unsigned int smem[USE_SX ? (R * SX_STRIDE) : 1];
    if constexpr (USE_SX) {
        for (int r = 0; r < R; ++r) {
            const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
            const uint32_t* xr = x_u32 + size_t(ri) * size_t(k_u32);
            for (int i = tid; i < k_u32; i += THREADS) smem[r * SX_STRIDE + i] = xr[i];
        }
        __syncthreads();
    }
    unsigned int acc[R];
    for (int r = 0; r < R; ++r) acc[r] = 0u;
    for (int kt = 0; kt < k128; ++kt) {
        const uint4 w_cur = wp[size_t(kt) * 256u];
        const int ko = kt * 32 + k4;
        auto dp4 = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu, hi = (ww >> 4) & 0x0F0F0F0Fu;
            for (int r = 0; r < R; ++r) {
                const uint32_t* xp = smem + r * SX_STRIDE + ko + off;
                acc[r] = __dp4a(lo, xp[0], acc[r]);
                acc[r] = __dp4a(hi, xp[4], acc[r]);
            }
        };
        dp4(w_cur.x, 0); dp4(w_cur.y, 8); dp4(w_cur.z, 16); dp4(w_cur.w, 24);
    }
    for (int r = 0; r < R; ++r) {
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 1);
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 2);
    }
    if (k4 == 0) {
        const int row = int(blockIdx.x) * kRowsPerCta + (tid >> 2);
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const uint32_t wsu7 = w_sums[row] << 7;
            const uint32_t bias_k = uint32_t(n_in) << 10;
            const size_t ldo = size_t(logical_n_out);
            float* y_base = y + size_t(row_base) * ldo;
            for (int r = 0; r < R; ++r) {
                const int ri = row_base + r;
                if (r == 0 || ri < rows) {
                    y_base[size_t(r) * ldo + size_t(row)] =
                        float(int32_t(acc[r] - wsu7 - (x_sums[ri] << 3) + bias_k)) * (ws * x_scales[ri]);
                }
            }
        }
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
template <int THREADS, int R, int SX_STRIDE = 512>
__global__ void __launch_bounds__(THREADS, R == 16 ? 2 : 4)
imma_u4_c64_fw_perhead128_rN_kernel(const uint4* __restrict__ w_u4,
                                    const float* __restrict__ w_scales,
                                    const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ h_scale,
                                    const int32_t* __restrict__ h_bias,
                                    float* __restrict__ y,
                                    int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(THREADS == 128 || THREADS == 256);
    static_assert(R == 4 || R == 8 || R == 16);
    static_assert(SX_STRIDE == 512);
    constexpr int kRowsPerCta = THREADS / 4;
    const int tid = int(threadIdx.x);
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int k4 = tid & 3;
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + tid;
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(lane_off);
    const int row_base = int(blockIdx.y) * R;
    if (row_base >= rows) return;
    __shared__ uint32_t smem[R * SX_STRIDE];
    for (int r = 0; r < R; ++r) {
        const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
        const uint32_t* xr = x_u32 + size_t(ri) * size_t(k_u32);
        for (int i = tid; i < k_u32; i += THREADS) smem[r * SX_STRIDE + i] = xr[i];
    }
    __syncthreads();
    float acc_f[R];
    for (int r = 0; r < R; ++r) acc_f[r] = 0.0f;
    for (int kt = 0; kt < k128; ++kt) {
        const uint4 w_cur = wp[size_t(kt) * 256u];
        const int ko = kt * 32 + k4;
        uint32_t wsu_g = 0u;
        auto accum_wsu = [&](uint32_t ww) {
            wsu_g = __dp4a(ww & 0x0F0F0F0Fu, 0x01010101u, wsu_g);
            wsu_g = __dp4a((ww >> 4) & 0x0F0F0F0Fu, 0x01010101u, wsu_g);
        };
        accum_wsu(w_cur.x); accum_wsu(w_cur.y); accum_wsu(w_cur.z); accum_wsu(w_cur.w);
        const uint32_t wsu7 = wsu_g << 7;
        auto run_row4 = [&](int r0, float& f0, float& f1, float& f2, float& f3) {
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
            auto dp4_w = [&](uint32_t ww, int off) {
                const uint32_t lo = ww & 0x0F0F0F0Fu, hi = (ww >> 4) & 0x0F0F0F0Fu;
                const uint32_t* xp = smem + r0 * SX_STRIDE + ko + off;
                d0 = __dp4a(lo, xp[0 * SX_STRIDE + 0], d0); d0 = __dp4a(hi, xp[0 * SX_STRIDE + 4], d0);
                d1 = __dp4a(lo, xp[1 * SX_STRIDE + 0], d1); d1 = __dp4a(hi, xp[1 * SX_STRIDE + 4], d1);
                d2 = __dp4a(lo, xp[2 * SX_STRIDE + 0], d2); d2 = __dp4a(hi, xp[2 * SX_STRIDE + 4], d2);
                d3 = __dp4a(lo, xp[3 * SX_STRIDE + 0], d3); d3 = __dp4a(hi, xp[3 * SX_STRIDE + 4], d3);
            };
            dp4_w(w_cur.x, 0); dp4_w(w_cur.y, 8); dp4_w(w_cur.z, 16); dp4_w(w_cur.w, 24);
            auto fin1 = [&](int r, uint32_t dv, float& acc) {
                const int ri = (row_base + r < rows) ? (row_base + r) : row_base;
                const uint32_t h_off = uint32_t(ri * k128 + kt);
                const int32_t hb = ((k4 == 0) ? -1 : 0) & h_bias[h_off];
                acc = fmaf(float(int32_t(dv - wsu7) + hb), h_scale[h_off], acc);
            };
            fin1(r0 + 0, d0, f0); fin1(r0 + 1, d1, f1); fin1(r0 + 2, d2, f2); fin1(r0 + 3, d3, f3);
        };
        run_row4(0, acc_f[0], acc_f[1], acc_f[2], acc_f[3]);
        if constexpr (R >= 8) { run_row4(4, acc_f[4], acc_f[5], acc_f[6], acc_f[7]); }
        if constexpr (R == 16) {
            run_row4(8, acc_f[8], acc_f[9], acc_f[10], acc_f[11]);
            run_row4(12, acc_f[12], acc_f[13], acc_f[14], acc_f[15]);
        }
    }
    for (int r = 0; r < R; ++r) {
        acc_f[r] += __shfl_xor(acc_f[r], 1, 32);
        acc_f[r] += __shfl_xor(acc_f[r], 2, 32);
    }
    if (k4 == 0) {
        const int row = int(blockIdx.x) * kRowsPerCta + (tid >> 2);
        if (row < logical_n_out) {
            const float ws = w_scales[row] * out_scale;
            const size_t ldo = size_t(logical_n_out);
            float* y_base = y + size_t(row_base) * ldo;
            for (int r = 0; r < R; ++r) {
                const int ri = row_base + r;
                if (r == 0 || ri < rows) y_base[size_t(r) * ldo + size_t(row)] = acc_f[r] * ws;
            }
        }
    }
}
#endif

template <bool HAS_SHARED, bool SPLIT_PROJ = false, int SUB_R = 2>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_subr2_r16_256_kernel(const void* const* __restrict__ d_slots_layer,
                                                     const int32_t* __restrict__ d_ids,
                                                     const uint32_t* __restrict__ x_u32,
                                                     const float* __restrict__ x_scales,
                                                     const uint32_t* __restrict__ x_sums,
                                                     float* __restrict__ h_buf,
                                                     size_t gate_off, size_t up_off,
                                                     size_t gu_scales_off, size_t gu_wsums_off,
                                                     int n, int rr, float clamp_limit,
                                                     const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                                     const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                                     float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale,
                                                     int sh_n_ff = 512) {
    static_assert(SUB_R == 2 || SUB_R == 4);
    constexpr int kSubR = SUB_R;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr bool kOnePass = SPLIT_PROJ && (SUB_R == 4);
    constexpr int kSxWords = kOnePass ? (SUB_R * 512) : (SUB_R * 256);
    constexpr int kRowStride = kOnePass ? 512 : 256;
#else
    constexpr bool kOnePass = false;
    constexpr int kSxWords = SUB_R * 256;
    constexpr int kRowStride = 256;
#endif
    constexpr int kMaxSlots = 128;
    const int b32 = int(blockIdx.x);
    const int by = int(blockIdx.y);
    const int sh_rows_per_slot = (sh_n_ff == 256) ? (2 * kSubR) : kSubR;
    const int sh_slots = HAS_SHARED ? ((n + sh_rows_per_slot - 1) / sh_rows_per_slot) : 0;
    const bool is_sh = HAS_SHARED && (by < sh_slots);
    const int b32_eff = (is_sh && sh_n_ff == 256) ? (b32 & 7) : b32;
    const int a = is_sh ? rr : (by - sh_slots);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[kSxWords];
        int32_t ids[kMaxSlots];
        struct { unsigned int sp_g[kSubR * 32]; unsigned int sp_u[kSubR * 32]; } sp;
    } sm;
    alignas(8) __shared__ struct {
        HERD_GLOBAL_PTR(const float) wg_sc;
        HERD_GLOBAL_PTR(const uint32_t) wg_sum;
        HERD_GLOBAL_PTR(const float) wu_sc;
        HERD_GLOBAL_PTR(const uint32_t) wu_sum;
        HERD_GLOBAL_PTR(float) out_base;
        HERD_GLOBAL_PTR(const uint32_t) x_u32;
        HERD_GLOBAL_PTR(const float) x_scales;
        HERD_GLOBAL_PTR(const uint32_t) x_sums;
        const uint8_t* g_ptr0;
        const uint8_t* u_ptr0;
        uint64_t dst_lo, dst_hi, tok_lo, tok_hi;
        float g_oscale, u_oscale, cl;
        int cnt, out_stride, b32_eff;
    } s_sel;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    static_assert(sizeof(sm) + sizeof(s_sel) <= (kOnePass ? 8704u : ((SUB_R == 2) ? 2240u : 4480u)));
#else
    static_assert(sizeof(sm) + sizeof(s_sel) <= ((SUB_R == 2) ? 2240u : 4480u));
#endif

    int eid = 0;
    if (!is_sh) {
        if (a >= rr) return;
        eid = HERD_AS_GLOBAL(const int32_t, d_ids)[a];
        if (eid < 0) return;
        if (tid < kMaxSlots) sm.ids[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }
    int cnt = 0;
    uint64_t dst_lo = 0ULL, dst_hi = 0ULL, tok_lo = 0ULL, tok_hi = 0ULL;
    if (is_sh) {
        const int sh_half = (sh_n_ff == 256) ? (b32 >> 3) : 0;
        const int r0 = by * sh_rows_per_slot + sh_half * kSubR;
        if (r0 >= n) return;
        cnt = min(kSubR, n - r0);
        for (int i = 0; i < cnt; ++i) {
            u4_r16_pack_put(dst_lo, dst_hi, i, uint32_t(r0 + i));
            u4_r16_pack_put(tok_lo, tok_hi, i, uint32_t(r0 + i));
        }
    } else {
        const int tok = a >> 3, slot = a & 7;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) if (sm.ids[tok * 8 + s] == eid) first_in_tok = false;
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) if (sm.ids[idx] == eid) return;
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            u4_r16_pack_put(tok_lo, tok_hi, 0, uint32_t(tok));
            for (int tn = tok + 1; tn < n; ++tn) {
                for (int s = 0; s < 8; ++s) {
                    if (sm.ids[tn * 8 + s] == eid) {
                        u4_r16_pack_put(dst_lo, dst_hi, cnt, uint32_t(tn * 8 + s));
                        u4_r16_pack_put(tok_lo, tok_hi, cnt, uint32_t(tn));
                        ++cnt; break;
                    }
                }
            }
        } else {
            cnt = 1;
            u4_r16_pack_put(dst_lo, dst_hi, 0, uint32_t(a));
            u4_r16_pack_put(tok_lo, tok_hi, 0, uint32_t(tok));
        }
    }
    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : nullptr;
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : nullptr;
    if (!is_sh) {
        const uint8_t* exp_base = static_cast<const uint8_t*>(HERD_AS_GLOBAL(const void* const, d_slots_layer)[eid]);
        if (!exp_base) return;
        g_ptr0 = exp_base + gate_off; u_ptr0 = exp_base + up_off;
    }
    const int half0 = tid >> 7, lt0 = tid & 127, k4_0 = lt0 & 3;
    const int b64 = b32_eff >> 1, lane_off = (b32_eff & 1) * 128 + lt0;
    constexpr int kTiles = kOnePass ? 16 : (SPLIT_PROJ ? 8 : 4);
    const int kt_beg = SPLIT_PROJ ? 0 : half0 * 4;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off) + size_t(kt_beg) * 256u;
    HERD_GLOBAL_PTR(const uint4) const wgp = HERD_AS_GLOBAL(const uint4, SPLIT_PROJ && half0 == 1 ? u_ptr0 : g_ptr0) + w_base;
    HERD_GLOBAL_PTR(const uint4) const wup = SPLIT_PROJ ? nullptr : (HERD_AS_GLOBAL(const uint4, u_ptr0) + w_base);
    const int ko_base = kt_beg * 32 + k4_0;
    __syncthreads();
    if (tid == 0) {
        s_sel.wg_sc = HERD_AS_GLOBAL(const float, g_ptr0 + (is_sh ? sh_g_sc_off : gu_scales_off));
        s_sel.wg_sum = HERD_AS_GLOBAL(const uint32_t, g_ptr0 + (is_sh ? sh_g_su_off : gu_wsums_off));
        s_sel.wu_sc = HERD_AS_GLOBAL(const float, u_ptr0 + (is_sh ? sh_u_sc_off : gu_scales_off));
        s_sel.wu_sum = HERD_AS_GLOBAL(const uint32_t, u_ptr0 + (is_sh ? sh_u_su_off : gu_wsums_off));
        s_sel.out_base = HERD_AS_GLOBAL(float, is_sh ? sh_h_buf : h_buf);
        s_sel.x_u32 = HERD_AS_GLOBAL(const uint32_t, x_u32);
        s_sel.x_scales = HERD_AS_GLOBAL(const float, x_scales);
        s_sel.x_sums = HERD_AS_GLOBAL(const uint32_t, x_sums);
        s_sel.g_ptr0 = g_ptr0; s_sel.u_ptr0 = u_ptr0;
        s_sel.dst_lo = dst_lo; s_sel.dst_hi = dst_hi;
        s_sel.tok_lo = tok_lo; s_sel.tok_hi = tok_hi;
        s_sel.g_oscale = is_sh ? sh_g_scale : 1.0f;
        s_sel.u_oscale = is_sh ? sh_u_scale : 1.0f;
        s_sel.cl = is_sh ? sh_clamp : clamp_limit;
        s_sel.cnt = cnt; s_sel.out_stride = is_sh ? sh_n_ff : 512; s_sel.b32_eff = b32_eff;
    }
    __syncthreads();
    struct Tag1 { enum { value = 1 }; };
    struct Tag2 { enum { value = 2 }; };
    struct Tag4 { enum { value = 4 }; };
    for (int off = 0; off < cnt; off += kSubR) {
        const bool has1 = (off + 1 < cnt);
        const bool has2 = (SUB_R == 4) && (off + 2 < cnt);
        const bool has3 = (SUB_R == 4) && (off + 3 < cnt);
        auto token_pair = [&](int sub_off) -> uint32_t {
            HERD_MOE_R16_SEL_REF(s_sel);
            return u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, sub_off);
        };
        uint32_t q0_hi = 0u, q1_hi = 0u, q2_hi = 0u, q3_hi = 0u;
        {
            const uint32_t t_sub = token_pair(off);
            HERD_GLOBAL_PTR(const uint32_t) x_cur = HERD_AS_GLOBAL(const uint32_t, x_u32);
            HERD_GLOBAL_PTR(const uint32_t) x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;
            sm.sx[tid] = x0[tid];
            if constexpr (kOnePass) sm.sx[256 + tid] = x0[256 + tid];
            else if constexpr (!SPLIT_PROJ) q0_hi = x0[256 + tid];
            if (has1) {
                HERD_GLOBAL_PTR(const uint32_t) x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;
                sm.sx[kRowStride + tid] = x1[tid];
                if constexpr (kOnePass) sm.sx[kRowStride + 256 + tid] = x1[256 + tid];
                else if constexpr (!SPLIT_PROJ) q1_hi = x1[256 + tid];
            }
            if constexpr (SUB_R == 4) {
                if (has2) {
                    const uint32_t t_sub2 = token_pair(off + 2);
                    HERD_GLOBAL_PTR(const uint32_t) x2 = x_cur + size_t(t_sub2 & 0xFFu) * 512u;
                    sm.sx[2 * kRowStride + tid] = x2[tid];
                    if constexpr (kOnePass) sm.sx[2 * kRowStride + 256 + tid] = x2[256 + tid];
                    else if constexpr (!SPLIT_PROJ) q2_hi = x2[256 + tid];
                    if (has3) {
                        HERD_GLOBAL_PTR(const uint32_t) x3 = x_cur + size_t((t_sub2 >> 8) & 0xFFu) * 512u;
                        sm.sx[3 * kRowStride + tid] = x3[tid];
                        if constexpr (kOnePass) sm.sx[3 * kRowStride + 256 + tid] = x3[256 + tid];
                        else if constexpr (!SPLIT_PROJ) q3_hi = x3[256 + tid];
                    }
                }
            }
        }
        __syncthreads();
        unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
        struct QuadAcc { unsigned int v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u; } au{};
        HERD_GLOBAL_PTR(const uint4) wg_it = wgp;
        HERD_GLOBAL_PTR(const uint4) wu_it = wup;
        constexpr int kPasses = kOnePass ? 1 : 2;
        for (int pass = 0; pass < kPasses; ++pass) {
            auto run_k = [&](auto m_tag) {
                constexpr int M = decltype(m_tag)::value;
                auto dp_u4 = [&](const uint4& w, const uint32_t* xp, unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3) {
                    if constexpr (M == 1) dp_u4_exact<1, kRowStride, !SPLIT_PROJ>(w, xp, a0, a1, a2, a3);
                    else if constexpr (M == 2) dp_u4_exact<2, kRowStride, !SPLIT_PROJ>(w, xp, a0, a1, a2, a3);
                    else dp_u4_exact<4, kRowStride, !SPLIT_PROJ>(w, xp, a0, a1, a2, a3);
                };
                for (int k = 0; k < kTiles; ++k) {
                    const int ko = (SPLIT_PROJ ? (tid & 3) : ko_base) + k * 32;
                    dp_u4(wg_it[0], sm.sx + ko, ag0, ag1, ag2, ag3);
                    wg_it += (k + 1 < kTiles) ? 256u : ((9u - kTiles) * 256u);
                    if constexpr (!SPLIT_PROJ) {
                        dp_u4(wu_it[0], sm.sx + ko, au.v0, au.v1, au.v2, au.v3);
                        wu_it += (k + 1 < kTiles) ? 256u : ((9u - kTiles) * 256u);
                    }
                }
            };
            if constexpr (SUB_R == 4) { if (has2) run_k(Tag4{}); else if (has1) run_k(Tag2{}); else run_k(Tag1{}); }
            else { if (has1) run_k(Tag2{}); else run_k(Tag1{}); }
            if constexpr (!kOnePass) {
                if (pass == 0) {
                    __syncthreads();
                    if constexpr (SPLIT_PROJ) {
                        const uint32_t t_sub = token_pair(off);
                        HERD_GLOBAL_PTR(const uint32_t) x_cur = HERD_AS_GLOBAL(const uint32_t, x_u32);
                        sm.sx[tid] = (x_cur + size_t(t_sub & 0xFFu) * 512u)[256 + tid];
                        if (has1) sm.sx[256 + tid] = (x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u)[256 + tid];
                        if constexpr (SUB_R == 4) {
                            if (has2) {
                                const uint32_t t_sub2 = token_pair(off + 2);
                                sm.sx[512 + tid] = (x_cur + size_t(t_sub2 & 0xFFu) * 512u)[256 + tid];
                                if (has3) sm.sx[768 + tid] = (x_cur + size_t((t_sub2 >> 8) & 0xFFu) * 512u)[256 + tid];
                            }
                        }
                    } else {
                        sm.sx[tid] = q0_hi;
                        if (has1) sm.sx[256 + tid] = q1_hi;
                        if constexpr (SUB_R == 4) { if (has2) sm.sx[512 + tid] = q2_hi; if (has3) sm.sx[768 + tid] = q3_hi; }
                    }
                    __syncthreads();
                }
            }
        }
        __syncthreads();
        if constexpr (SPLIT_PROJ) {
            u4_reduce4_u32_pair_smem(ag0, ag1, sm.sx);
            if constexpr (SUB_R == 4) { if (has2) u4_reduce4_u32_pair_smem(ag2, ag3, sm.sx); }
        } else {
            u4_reduce4_u32_pair_smem(ag0, au.v0, sm.sx);
            if (has1) u4_reduce4_u32_pair_smem(ag1, au.v1, sm.sx);
            if constexpr (SUB_R == 4) {
                if (has2) u4_reduce4_u32_pair_smem(ag2, au.v2, sm.sx);
                if (has3) u4_reduce4_u32_pair_smem(ag3, au.v3, sm.sx);
            }
        }
        {
            const int half = tid >> 7, lt = tid & 127, k4 = lt & 3;
            if (half == 1 && k4 == 0) {
                const int col = lt >> 2;
                if constexpr (!SPLIT_PROJ) { sm.sp.sp_g[col] = ag0; sm.sp.sp_u[col] = au.v0; } else { sm.sp.sp_u[col] = ag0; }
                if (has1) { if constexpr (!SPLIT_PROJ) { sm.sp.sp_g[32 + col] = ag1; sm.sp.sp_u[32 + col] = au.v1; } else { sm.sp.sp_u[32 + col] = ag1; } }
                if constexpr (SUB_R == 4) {
                    if (has2) { if constexpr (!SPLIT_PROJ) { sm.sp.sp_g[64 + col] = ag2; sm.sp.sp_u[64 + col] = au.v2; } else { sm.sp.sp_u[64 + col] = ag2; } }
                    if (has3) { if constexpr (!SPLIT_PROJ) { sm.sp.sp_g[96 + col] = ag3; sm.sp.sp_u[96 + col] = au.v3; } else { sm.sp.sp_u[96 + col] = ag3; } }
                }
            }
            __syncthreads();
            if (half == 0 && k4 == 0) {
                const int col = lt >> 2;
                HERD_MOE_R16_SEL_REF(s_sel);
                const int row = sel.b32_eff * 32 + col;
                const uint32_t wgs7 = sel.wg_sum[row] << 7, wus7 = sel.wu_sum[row] << 7;
                const float wgs_c = sel.wg_sc[row] * sel.g_oscale, wus_c = sel.wu_sc[row] * sel.u_oscale;
                const uint32_t ep_d = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off);
                const uint32_t ep_t = u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off);
                uint32_t ep_d2 = 0u, ep_t2 = 0u;
                if constexpr (SUB_R == 4) { if (has2) { ep_d2 = u4_r16_pack_get16(sel.dst_lo, sel.dst_hi, off + 2); ep_t2 = u4_r16_pack_get16(sel.tok_lo, sel.tok_hi, off + 2); } }
                auto emit_row = [&](int slot_idx, int tk, unsigned int dg, unsigned int du) {
                    const uint32_t xsu = sel.x_sums[tk]; const float xs = sel.x_scales[tk];
                    float gv = float(int32_t(dg - wgs7 - (xsu << 3) + (2048u << 10))) * (wgs_c * xs);
                    float uv = float(int32_t(du - wus7 - (xsu << 3) + (2048u << 10))) * (wus_c * xs);
                    if (sel.cl > 0.0f) { gv = fminf(gv, sel.cl); uv = fminf(fmaxf(uv, -sel.cl), sel.cl); }
                    sel.out_base[size_t(slot_idx) * size_t(sel.out_stride) + size_t(row)] =
                        (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
                };
                if constexpr (SPLIT_PROJ) {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu), ag0, sm.sp.sp_u[col]);
                    if (has1) emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu), ag1, sm.sp.sp_u[32 + col]);
                    if constexpr (SUB_R == 4) {
                        if (has2) emit_row(int(ep_d2 & 0xFFu), int(ep_t2 & 0xFFu), ag2, sm.sp.sp_u[64 + col]);
                        if (has3) emit_row(int((ep_d2 >> 8) & 0xFFu), int((ep_t2 >> 8) & 0xFFu), ag3, sm.sp.sp_u[96 + col]);
                    }
                } else {
                    emit_row(int(ep_d & 0xFFu), int(ep_t & 0xFFu), ag0 + sm.sp.sp_g[col], au.v0 + sm.sp.sp_u[col]);
                    if (has1) emit_row(int((ep_d >> 8) & 0xFFu), int((ep_t >> 8) & 0xFFu), ag1 + sm.sp.sp_g[32 + col], au.v1 + sm.sp.sp_u[32 + col]);
                    if constexpr (SUB_R == 4) {
                        if (has2) emit_row(int(ep_d2 & 0xFFu), int(ep_t2 & 0xFFu), ag2 + sm.sp.sp_g[64 + col], au.v2 + sm.sp.sp_u[64 + col]);
                        if (has3) emit_row(int((ep_d2 >> 8) & 0xFFu), int((ep_t2 >> 8) & 0xFFu), ag3 + sm.sp.sp_g[96 + col], au.v3 + sm.sp.sp_u[96 + col]);
                    }
                }
            }
        }
        if (off + kSubR < cnt) __syncthreads();
    }
}

bool imma_u4_dense_decode_perhead128(const ImmaU4DenseMeta& w, const ImmaPerHead128X& px, float* y,
                                     void* stream, float out_scale) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (px.rows < 1 || px.rows > 16) return false;
#else
    if (px.rows < 1 || px.rows > 8) return false;
#endif
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    if (w.n_in <= 2048) {
        if (px.rows <= 4) {
            const dim3 grid(unsigned(n_pad / 32), 1u);
            imma_u4_c64_fw_perhead128_rN_kernel<128, 4, 512><<<grid, 128, 0, st>>>(w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        } else if (px.rows <= 8) {
            const dim3 grid(unsigned(n_pad / 32), 1u);
            imma_u4_c64_fw_perhead128_rN_kernel<128, 8, 512><<<grid, 128, 0, st>>>(w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        } else {
            const dim3 grid(unsigned(n_pad / 32), 1u);
            imma_u4_c64_fw_perhead128_rN_kernel<128, 16, 512><<<grid, 128, 0, st>>>(w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);
        }
        return true;
    }
#endif
    return true;
}

bool imma_u4_dense_decode_prequant(const ImmaU4DenseMeta& w, const ImmaCompactX& cx, float* y,
                                   void* stream, float out_scale) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    const int wo_r16_mode = imma_rocm_wo_r16_mode();
    if (wo_r16_mode == 1 && cx.rows >= 9 && cx.rows <= 16 &&
        w.n_in <= 2048 && n_pad >= 1024 && n_pad <= 4096 && ((n_pad & 31) == 0)) {
        const dim3 grid(unsigned(n_pad / 32), 1u);
        imma_u4_c64_fw_rN_kernel<128, true, 16, 512><<<grid, 128, 0, st>>>(
            w_u4, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, y,
            w.n_in, w.n_out, cx.rows, out_scale);
        return true;
    }
#endif
    return true;
}
"""

GOLDEN_TP2_SRC = r"""
constexpr size_t kSymTp2I8RowStrideU32 = 528u;

template <int GROUP_SZ>
__device__ __forceinline__ void sym_tp2_i8_pack_write(
    float4 a0, float4 a1, uint32_t* __restrict__ row_dst_u32, int tid,
    uint2& my_packed, float& my_sc) {
    static_assert(GROUP_SZ == 64 || GROUP_SZ == 256);
    float am = fmaxf(fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))),
                     fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    if constexpr (GROUP_SZ == 256) {
        am = fmaxf(am, __shfl_xor(am, 8, 32));
        am = fmaxf(am, __shfl_xor(am, 16, 32));
        const float raw_sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        auto q1 = [&](float v) -> uint32_t {
            const int qi = max(-127, min(127, __float2int_rn(v * inv)));
            return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
        };
        uint2 pk = make_uint2(0u, 0u);
        if (am > 0.0f) {
            pk.x = q1(a0.x) | (q1(a0.y) << 8) | (q1(a0.z) << 16) | (q1(a0.w) << 24);
            pk.y = q1(a1.x) | (q1(a1.y) << 8) | (q1(a1.z) << 16) | (q1(a1.w) << 24);
        }
        reinterpret_cast<uint2*>(row_dst_u32)[tid] = pk;
        my_packed = pk;
        my_sc = raw_sc;
        if ((tid & 31) == 0) {
            uint32_t bits = 0u;
            __builtin_memcpy(&bits, &raw_sc, sizeof(bits));
            row_dst_u32[512u + size_t(tid >> 5)] = bits;
        }
    } else {
        const __half ham = __float2half_rn(sym_tp2_clamp_f16(am));
        const float am_f16 = __half2float(ham);
        my_sc = am_f16 * (1.0f / 127.0f);
        const float inv = (am_f16 > 0.0f) ? (127.0f / am_f16) : 0.0f;
        auto q1 = [&](float v) -> uint32_t {
            const int qi = max(-127, min(127, __float2int_rn(v * inv)));
            return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
        };
        uint2 pk = make_uint2(0u, 0u);
        if (am_f16 > 0.0f) {
            pk.x = q1(a0.x) | (q1(a0.y) << 8) | (q1(a0.z) << 16) | (q1(a0.w) << 24);
            pk.y = q1(a1.x) | (q1(a1.y) << 8) | (q1(a1.z) << 16) | (q1(a1.w) << 24);
        }
        reinterpret_cast<uint2*>(row_dst_u32)[tid] = pk;
        my_packed = pk;
        const uint16_t hbits = __half_as_ushort(ham);
        const uint16_t partner = static_cast<uint16_t>(__shfl_xor(static_cast<uint32_t>(hbits), 8, 32));
        if ((tid & 15) == 0) {
            const uint32_t pair_u32 = uint32_t(hbits) | (uint32_t(partner) << 16);
            row_dst_u32[512u + size_t(tid >> 4)] = pair_u32;
        }
    }
}

template <int GROUP_SZ>
__device__ __forceinline__ void sym_tp2_i8_read_and_sum(
    uint2 my_pk, float my_sc, const uint32_t* __restrict__ row_src_u32, int tid,
    float4& tot0, float4& tot1) {
    static_assert(GROUP_SZ == 64 || GROUP_SZ == 256);
    const uint2 peer_pk = sym_tp2_ld_vol_u2(row_src_u32 + size_t(tid) * 2u);
    float peer_sc = 0.0f;
    if constexpr (GROUP_SZ == 256) {
        uint32_t bits = 0u;
        if ((tid & 31) == 0) bits = sym_tp2_ld_vol_u32(row_src_u32 + 512u + size_t(tid >> 5));
        bits = __shfl(bits, 0, 32);
        __builtin_memcpy(&peer_sc, &bits, sizeof(peer_sc));
    } else {
        uint32_t pair_u32 = 0u;
        if ((tid & 15) == 0) pair_u32 = sym_tp2_ld_vol_u32(row_src_u32 + 512u + size_t(tid >> 4));
        pair_u32 = __shfl(pair_u32, tid & 16, 32);
        const uint16_t hb = ((tid & 8) == 0) ? uint16_t(pair_u32 & 0xFFFFu) : uint16_t(pair_u32 >> 16);
        peer_sc = __half2float(__ushort_as_half(hb)) * (1.0f / 127.0f);
    }
    auto sym_add = [my_sc, peer_sc](uint32_t wa, uint32_t wb, int shift) -> float {
        const float fa = float(static_cast<int8_t>((wa >> shift) & 0xFFu));
        const float fb = float(static_cast<int8_t>((wb >> shift) & 0xFFu));
        float pa = fa * my_sc;
        float pb = fb * peer_sc;
#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__)
        asm("" : "+v"(pa));
        asm("" : "+v"(pb));
#endif
        return pa + pb;
    };
    tot0 = make_float4(
        sym_add(my_pk.x, peer_pk.x, 0), sym_add(my_pk.x, peer_pk.x, 8),
        sym_add(my_pk.x, peer_pk.x, 16), sym_add(my_pk.x, peer_pk.x, 24));
    tot1 = make_float4(
        sym_add(my_pk.y, peer_pk.y, 0), sym_add(my_pk.y, peer_pk.y, 8),
        sym_add(my_pk.y, peer_pk.y, 16), sym_add(my_pk.y, peer_pk.y, 24));
}
"""


def _sub_once(src: str, old: str, new: str, label: str) -> str:
    if old not in src:
        raise AssertionError(f"Mutant {label} anchor not found in golden fixture!")
    out = src.replace(old, new, 1)
    assert out != src, f"Mutant {label} was a no-op!"
    return out


# ---------------------------------------------------------------------------
# 6. UnitTest Suite (Table-Driven CCT Witnesses W01..W08)
# ---------------------------------------------------------------------------

class TestWaveR20WoR16AndI8AmaxAdversarial(unittest.TestCase):
    def test_w01_r1_wo_r16_4mode_and_single_launch_dispatch(self) -> None:
        u4_src = SRC_U4.read_text(encoding="utf-8")
        findings = audit_r1_wo_r16(u4_src)
        self.assertEqual(
            findings, [],
            "R1 WO R=16 single-launch audit failures:\n" + "\n".join(f"{f.rule}: {f.detail}" for f in findings),
        )

    def test_w02_r2_moe_r16_gu_1pass_4mode_isolation(self) -> None:
        u4_src = SRC_U4.read_text(encoding="utf-8")
        findings = audit_r2_moe_r16_gu_1pass(u4_src)
        self.assertEqual(
            findings, [],
            "R2 MoE R16 GU 1-pass 8KiB LDS audit failures:\n" + "\n".join(f"{f.rule}: {f.detail}" for f in findings),
        )

    def test_w03_r3_i8g64_amax_static_contract(self) -> None:
        tp2_src = SRC_TP2.read_text(encoding="utf-8")
        findings = audit_r3_i8g64_amax_static(tp2_src)
        self.assertEqual(
            findings, [],
            "R3 i8g64 FP16 amax static audit failures:\n" + "\n".join(f"{f.rule}: {f.detail}" for f in findings),
        )

    def test_w04_r1_wo_r16_live_128t_asan_tight_heap_oracle(self) -> None:
        u4_src = SRC_U4.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory(prefix="r20_w04_") as td:
            findings = run_live_wo_r16_128t_oracle(u4_src, Path(td), sanitize=True)
        self.assertEqual(
            findings, [],
            "W04 live 128T WO R=16 ASan+UBSan oracle failures:\n" + "\n".join(f"{f.rule}: {f.detail}" for f in findings),
        )

    def test_w05_r2_moe_r16_gu_live_256t_asan_1pass_0ulp(self) -> None:
        u4_src = SRC_U4.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory(prefix="r20_w05_") as td:
            findings = run_live_moe_r16_gu_256t_oracle(u4_src, Path(td), sanitize=True)
        self.assertEqual(
            findings, [],
            "W05 live 256T MoE R16 GU 1-pass ASan+UBSan oracle failures:\n" + "\n".join(f"{f.rule}: {f.detail}" for f in findings),
        )

    def test_w06_r3_i8g64_live_256t_dualrank_asan_ubsan(self) -> None:
        tp2_src = SRC_TP2.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory(prefix="r20_w06_") as td:
            findings = run_live_i8g64_dualrank_256t_oracle(tp2_src, Path(td), sanitize=True)
        self.assertEqual(
            findings, [],
            "W06 live 256T i8g64 Dual-Rank ASan+UBSan oracle failures:\n" + "\n".join(f"{f.rule}: {f.detail}" for f in findings),
        )

    def test_w07_r4_live_gfx1030_isa_hard_gates(self) -> None:
        u4_isa = compile_gfx1030_isa(SRC_U4)
        tp2_isa = compile_gfx1030_isa(SRC_TP2)
        fails: List[str] = []

        def find_one(isa_map: Dict[str, KernelIsaStats], regex: str, label: str) -> Optional[KernelIsaStats]:
            hits = [st for nm, st in isa_map.items() if re.search(regex, nm)]
            if not hits:
                fails.append(f"missing kernel {label} (pattern={regex!r})")
                return None
            return hits[0]

        # 1. PerHead128 R={4, 8, 16}: VGPR<=64, 0 spill, 0 priv, 0 flat, exact LDS == R*2048
        for r_val, exp_lds in ((4, 8192), (8, 16384), (16, 32768)):
            st = find_one(u4_isa, rf"{K_PH128}ILi128ELi{r_val}ELi512EE", f"PH128<128,{r_val},512>")
            if st:
                if st.vgpr > 64:
                    fails.append(f"PH128<{r_val}>: vgpr={st.vgpr} > 64")
                if st.spill_v != 0 or st.spill_s != 0 or st.priv != 0:
                    fails.append(f"PH128<{r_val}>: spill=({st.spill_v},{st.spill_s}) priv={st.priv} != 0")
                if st.flat_all != 0:
                    fails.append(f"PH128<{r_val}>: flat={st.flat_all} != 0")
                if st.lds != exp_lds:
                    fails.append(f"PH128<{r_val}>: lds={st.lds} != {exp_lds}")
                if st.v_dot4_u32_u8 < 1:
                    fails.append(f"PH128<{r_val}>: v_dot4_u32_u8={st.v_dot4_u32_u8} < 1")

        # 2. FW_RN<128, true, 16, 512>: VGPR<=64, 0 spill, 0 priv, 0 flat, LDS == 32768
        st_fw16 = find_one(u4_isa, rf"{K_FW_RN}ILi128ELb1ELi16ELi512EE", "FW_RN<128,true,16,512>")
        if st_fw16:
            if st_fw16.vgpr > 64:
                fails.append(f"FW_RN<128,T,16,512>: vgpr={st_fw16.vgpr} > 64")
            if st_fw16.spill_v != 0 or st_fw16.spill_s != 0 or st_fw16.priv != 0:
                fails.append(f"FW_RN<128,T,16,512>: spill=({st_fw16.spill_v},{st_fw16.spill_s}) priv={st_fw16.priv} != 0")
            if st_fw16.flat_all != 0:
                fails.append(f"FW_RN<128,T,16,512>: flat={st_fw16.flat_all} != 0")
            if st_fw16.lds != 32768:
                fails.append(f"FW_RN<128,T,16,512>: lds={st_fw16.lds} != 32768")
            if st_fw16.v_dot4_u32_u8 < 1:
                fails.append(f"FW_RN<128,T,16,512>: v_dot4_u32_u8={st_fw16.v_dot4_u32_u8} < 1")

        # 3. MoE R16 GU <true/false, true, 4>: VGPR<=48, 0 spill, 0 priv, 0 flat, 8192<=LDS<=8704, s_barrier<=7
        for sh_b in (1, 0):
            st_gu = find_one(u4_isa, rf"{K_GU_R16}ILb{sh_b}ELb1ELi4EE", f"GU_R16<{bool(sh_b)},true,4>")
            if st_gu:
                if st_gu.vgpr > 48:
                    fails.append(f"GU_R16<{sh_b},1,4>: vgpr={st_gu.vgpr} > 48")
                if st_gu.spill_v != 0 or st_gu.spill_s != 0 or st_gu.priv != 0:
                    fails.append(f"GU_R16<{sh_b},1,4>: spill=({st_gu.spill_v},{st_gu.spill_s}) priv={st_gu.priv} != 0")
                if st_gu.flat_all != 0:
                    fails.append(f"GU_R16<{sh_b},1,4>: flat={st_gu.flat_all} != 0")
                if not (8192 <= st_gu.lds <= 8704):
                    fails.append(f"GU_R16<{sh_b},1,4>: lds={st_gu.lds} not in [8192, 8704] (not 1-pass 8KiB LDS!)")
                if st_gu.s_barrier > 7:
                    fails.append(f"GU_R16<{sh_b},1,4>: s_barrier={st_gu.s_barrier} > 7 (must drop >=2 barriers vs old 9!)")
                if st_gu.v_dot4_u32_u8 < 1:
                    fails.append(f"GU_R16<{sh_b},1,4>: v_dot4_u32_u8={st_gu.v_dot4_u32_u8} < 1")

        # 4. sym_tp2 INT8 AR kernels (all 4 families x <64/256>): VGPR<=64, 0 spill, 0 priv, 0 flat, glc_x2>=1, glc_x1>=1
        i8_targets = (
            ("sym_tp2_allreduce_i8_perrow_kernelILi64EE", "allreduce_i8<64>"),
            ("sym_tp2_allreduce_i8_perrow_kernelILi256EE", "allreduce_i8<256>"),
            ("sym_tp2_moe_combine_ar_gr_write_i8_perrow_kernelILi64EE", "moe_combine_ar_i8<64>"),
            ("sym_tp2_moe_combine_ar_gr_write_i8_perrow_kernelILi256EE", "moe_combine_ar_i8<256>"),
            ("sym_tp2_allreduce_i8_gr_prep_perrow_kernelILi128ELi64EE", "ar_i8_gr_prep<128,64>"),
            ("sym_tp2_allreduce_i8_gr_prep_perrow_kernelILi128ELi256EE", "ar_i8_gr_prep<128,256>"),
            ("sym_tp2_moe_combine_ar_gr_write_i8_gr_prep_perrow_kernelILi128ELi64EE", "moe_ar_i8_gr_prep<128,64>"),
            ("sym_tp2_moe_combine_ar_gr_write_i8_gr_prep_perrow_kernelILi128ELi256EE", "moe_ar_i8_gr_prep<128,256>"),
        )
        for pat, lbl in i8_targets:
            st_i8 = find_one(tp2_isa, pat, lbl)
            if st_i8:
                if st_i8.vgpr > 64:
                    fails.append(f"{lbl}: vgpr={st_i8.vgpr} > 64")
                if st_i8.spill_v != 0 or st_i8.spill_s != 0 or st_i8.priv != 0:
                    fails.append(f"{lbl}: spill=({st_i8.spill_v},{st_i8.spill_s}) priv={st_i8.priv} != 0")
                if st_i8.flat_all != 0:
                    fails.append(f"{lbl}: flat={st_i8.flat_all} != 0")
                if st_i8.glc_x2 < 1 or st_i8.glc_x1 < 1:
                    fails.append(f"{lbl}: glc_x2={st_i8.glc_x2} glc_x1={st_i8.glc_x1} < 1")

        self.assertEqual(fails, [], "W07 live gfx1030 ISA hard gate failures:\n" + "\n".join(fails))

    def test_w08_r5_golden_zero_fp_and_12_mutant_kill_matrix(self) -> None:
        with tempfile.TemporaryDirectory(prefix="r20_w08_") as td:
            td_p = Path(td)
            # 1. Golden baseline MUST have 0 false positives across ALL static audits + ALL 3 live ASan+UBSan oracles!
            g_fails = (
                audit_r1_wo_r16(GOLDEN_U4_SRC)
                + audit_r2_moe_r16_gu_1pass(GOLDEN_U4_SRC)
                + audit_r3_i8g64_amax_static(GOLDEN_TP2_SRC)
                + run_live_wo_r16_128t_oracle(GOLDEN_U4_SRC, td_p / "golden_wo", sanitize=True)
                + run_live_moe_r16_gu_256t_oracle(GOLDEN_U4_SRC, td_p / "golden_gu", sanitize=True)
                + run_live_i8g64_dualrank_256t_oracle(GOLDEN_TP2_SRC, td_p / "golden_i8", sanitize=True)
            )
            self.assertEqual(
                g_fails, [],
                "Canonical Golden baseline produced false positives:\n"
                + "\n".join(f"{f.rule}: {f.detail}" for f in g_fails),
            )

            # 2. 12-Mutant Adversarial Kill Matrix (each row: name, target, old, new, runner_kind, exp_rule_prefix)
            mutants: Tuple[Tuple[str, str, str, str, str, str], ...] = (
                (
                    "M01_PH128_REVERT_GRID_Y2",
                    "u4",
                    "        } else if (px.rows <= 8) {\n"
                    "            const dim3 grid(unsigned(n_pad / 32), 1u);\n"
                    "            imma_u4_c64_fw_perhead128_rN_kernel<128, 8, 512><<<grid, 128, 0, st>>>(w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);\n"
                    "        } else {\n"
                    "            const dim3 grid(unsigned(n_pad / 32), 1u);\n"
                    "            imma_u4_c64_fw_perhead128_rN_kernel<128, 16, 512><<<grid, 128, 0, st>>>(w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);",
                    "        } else {\n"
                    "            const dim3 grid(unsigned(n_pad / 32), unsigned((px.rows + 7) / 8));\n"
                    "            imma_u4_c64_fw_perhead128_rN_kernel<128, 8, 512><<<grid, 128, 0, st>>>(w_u4, w_scales, px.x_u32, px.h_scale, px.h_bias, y, w.n_in, w.n_out, px.rows, out_scale);",
                    "r1_static",
                    "R1_PH128_",
                ),
                (
                    "M02_WO_MODE1_REVERT_GRID_Y2",
                    "u4",
                    "        const dim3 grid(unsigned(n_pad / 32), 1u);\n"
                    "        imma_u4_c64_fw_rN_kernel<128, true, 16, 512><<<grid, 128, 0, st>>>(",
                    "        const dim3 grid(unsigned(n_pad / 32), unsigned((cx.rows + 7) / 8));\n"
                    "        imma_u4_c64_fw_rN_kernel<128, true, 8, 512><<<grid, 128, 0, st>>>(",
                    "r1_static",
                    "R1_WO_MODE1_",
                ),
                (
                    "M03_PH128_R16_DROP_Y_BOUNDS_OOB",
                    "u4",
                    "if (r == 0 || ri < rows) y_base[size_t(r) * ldo + size_t(row)] = acc_f[r] * ws;",
                    "y_base[size_t(r) * ldo + size_t(row)] = acc_f[r] * ws;",
                    "wo_sim",
                    "R1_SIM_WO_R16_FAIL",
                ),
                (
                    "M04_FW_RN_R16_DROP_Y_BOUNDS_OOB",
                    "u4",
                    "                if (r == 0 || ri < rows) {\n"
                    "                    y_base[size_t(r) * ldo + size_t(row)] =",
                    "                if (true) {\n"
                    "                    y_base[size_t(r) * ldo + size_t(row)] =",
                    "wo_sim",
                    "R1_SIM_WO_R16_FAIL",
                ),
                (
                    "M05_PH128_LEAK_TO_MUSA",
                    "u4",
                    "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)\n"
                    "template <int THREADS, int R, int SX_STRIDE = 512>",
                    "#if 1\n"
                    "template <int THREADS, int R, int SX_STRIDE = 512>",
                    "r1_static",
                    "R1_MUSA_PH128_LEAK",
                ),
                (
                    "M06_MOE_R16_GU_MUSA_LDS_LEAK",
                    "u4",
                    "#else\n"
                    "    constexpr bool kOnePass = false;\n"
                    "    constexpr int kSxWords = SUB_R * 256;",
                    "#else\n"
                    "    constexpr bool kOnePass = true;\n"
                    "    constexpr int kSxWords = SUB_R * 512;",
                    "r2_static",
                    "R2_MUSA_LDS_LEAK",
                ),
                (
                    "M07_MOE_R16_GU_REVERT_2PASS_IN_HIP",
                    "u4",
                    "    constexpr bool kOnePass = SPLIT_PROJ && (SUB_R == 4);\n"
                    "    constexpr int kSxWords = kOnePass ? (SUB_R * 512) : (SUB_R * 256);\n"
                    "    constexpr int kRowStride = kOnePass ? 512 : 256;",
                    "    constexpr bool kOnePass = false;\n"
                    "    constexpr int kSxWords = SUB_R * 256;\n"
                    "    constexpr int kRowStride = 256;",
                    "gu_both",
                    "R2_",
                ),
                (
                    "M08_MOE_R16_GU_WRONG_ROW_STRIDE_256",
                    "u4",
                    "    constexpr int kRowStride = kOnePass ? 512 : 256;",
                    "    constexpr int kRowStride = 256;",
                    "gu_sim",
                    "R2_SIM_MOE_GU_FAIL",
                ),
                (
                    "M09_I8G64_REVERT_STORE_AM_DIV_127",
                    "tp2",
                    "        const __half ham = __float2half_rn(sym_tp2_clamp_f16(am));\n"
                    "        const float am_f16 = __half2float(ham);\n"
                    "        my_sc = am_f16 * (1.0f / 127.0f);\n"
                    "        const float inv = (am_f16 > 0.0f) ? (127.0f / am_f16) : 0.0f;",
                    "        const float raw_sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;\n"
                    "        const __half ham = __float2half_rn(sym_tp2_clamp_f16(raw_sc));\n"
                    "        const float am_f16 = __half2float(ham);\n"
                    "        my_sc = am_f16;\n"
                    "        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;",
                    "i8_both",
                    "R3_",
                ),
                (
                    "M10_I8G64_DIV_ZERO_ON_UNDERFLOW_AM_1E9",
                    "tp2",
                    "        const float inv = (am_f16 > 0.0f) ? (127.0f / am_f16) : 0.0f;\n"
                    "        auto q1 = [&](float v) -> uint32_t {\n"
                    "            const int qi = max(-127, min(127, __float2int_rn(v * inv)));\n"
                    "            return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));\n"
                    "        };\n"
                    "        uint2 pk = make_uint2(0u, 0u);\n"
                    "        if (am_f16 > 0.0f) {",
                    "        const float inv = (am > 0.0f) ? (127.0f / am_f16) : 0.0f;\n"
                    "        auto q1 = [&](float v) -> uint32_t {\n"
                    "            const int qi = max(-127, min(127, __float2int_rn(v * inv)));\n"
                    "            return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));\n"
                    "        };\n"
                    "        uint2 pk = make_uint2(0u, 0u);\n"
                    "        if (am > 0.0f) {",
                    "i8_sim",
                    "R3_SIM_I8G64_FAIL",
                ),
                (
                    "M11_I8G64_ASYMMETRIC_MY_SC_BREAKS_0ULP",
                    "tp2",
                    "        my_sc = am_f16 * (1.0f / 127.0f);",
                    "        my_sc = am * (1.0f / 127.0f);",
                    "i8_sim",
                    "R3_SIM_I8G64_FAIL",
                ),
                (
                    "M12_I8G64_FORGOT_DEQUANT_DIV_127",
                    "tp2",
                    "        peer_sc = __half2float(__ushort_as_half(hb)) * (1.0f / 127.0f);",
                    "        peer_sc = __half2float(__ushort_as_half(hb));",
                    "i8_both",
                    "R3_",
                ),
            )

            for idx, (mname, tgt, old, new, kind, exp_prefix) in enumerate(mutants, 1):
                with self.subTest(mutant=mname):
                    u4_m = _sub_once(GOLDEN_U4_SRC, old, new, mname) if tgt == "u4" else GOLDEN_U4_SRC
                    tp2_m = _sub_once(GOLDEN_TP2_SRC, old, new, mname) if tgt == "tp2" else GOLDEN_TP2_SRC
                    mdir = td_p / f"m{idx:02d}_{mname}"
                    fnds: List[Finding] = []
                    if kind == "r1_static":
                        fnds = audit_r1_wo_r16(u4_m)
                    elif kind == "r2_static":
                        fnds = audit_r2_moe_r16_gu_1pass(u4_m)
                    elif kind == "wo_sim":
                        fnds = run_live_wo_r16_128t_oracle(u4_m, mdir, sanitize=True)
                    elif kind == "gu_sim":
                        fnds = run_live_moe_r16_gu_256t_oracle(u4_m, mdir, sanitize=True)
                    elif kind == "gu_both":
                        f_st = audit_r2_moe_r16_gu_1pass(u4_m)
                        f_sm = run_live_moe_r16_gu_256t_oracle(u4_m, mdir, sanitize=True)
                        self.assertTrue(f_st, f"{mname} escaped R2 static audit!")
                        self.assertTrue(f_sm, f"{mname} escaped R2 live 256T barrier oracle!")
                        fnds = f_st + f_sm
                    elif kind == "i8_sim":
                        fnds = run_live_i8g64_dualrank_256t_oracle(tp2_m, mdir, sanitize=True)
                    elif kind == "i8_both":
                        f_st = audit_r3_i8g64_amax_static(tp2_m)
                        f_sm = run_live_i8g64_dualrank_256t_oracle(tp2_m, mdir, sanitize=True)
                        self.assertTrue(f_st, f"{mname} escaped R3 static audit!")
                        self.assertTrue(f_sm, f"{mname} escaped R3 live 256T dual-rank oracle!")
                        fnds = f_st + f_sm
                    else:
                        raise AssertionError(f"Unknown mutant kind {kind}")
                    rules = [f.rule for f in fnds]
                    self.assertTrue(
                        any(r.startswith(exp_prefix) for r in rules),
                        f"Mutant {mname} ESCAPED! expected prefix {exp_prefix!r}, got {rules}",
                    )


if __name__ == "__main__":
    unittest.main()
