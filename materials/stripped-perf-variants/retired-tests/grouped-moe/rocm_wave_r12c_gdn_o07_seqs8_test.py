#!/usr/bin/env python3
"""
Adversarial TDD Contract & Live Verification Suite for Wave R12-C:
GDN O-07 `seqs8` Fusion + 64-VGPR Dedicated Tail-CTA Kernel + 6-File Wiring.

Ordered Requirements (N = 6, preserving precedence):
  1. R1_API_STRUCTS_AND_ENV_FAILCLOSED
     - `imma_repack.hpp` declares `ImmaGdnSeqConv8` (8 sequence slots) and
       `imma_mixed2_u4u8_prequant_gdn_conv_seqs8(...)`, while preserving legacy
       `ImmaGdnSeqConv4` and `imma_mixed2_u4u8_prequant_gdn_conv_seqs4(...)`.
     - `gdn_leap_gpu.hpp` declares `leap_q4_gdn_raw_fp16_state_only_seqs8(...)`
       under `#if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)`,
       while preserving `leap_q4_gdn_raw_fp16_state_only_seqs4(...)`.
     - `seams.cpp` exports `extern "C" bool herd_imma_gdn_mixed2_conv_gates_seqs8(...)`
       gated by fail-closed env toggle `HERD_ROCM_GDN_FUSE_CONV_SEQS8`:
       unset / "" / "1" -> true (1); "0" -> false (0); any invalid value
       ("-1", "2", "abc", "01", "1 ", "true") calls `std::abort()` (verified via live `g++` probe).
  2. R2_SEQ_BOUNDARY_2D_GROUPING_AND_TAIL_CTA_KERNEL
     - `imma_repack.hip` defines HIP-only `template <int R> imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel`
       (`__launch_bounds__(256, 4)`, `R in {4, 8}`) and `imma_mixed2_u4u8_prequant_gdn_conv_seqs8(...)`.
     - Host validates `rows in [2..16]`, `n_seq in [1..8]`, per-seq `rows in {1, 2}`,
       bounds `first >= 0 && first + cnt <= rows`, non-null `past`, 8-slot `seen_past` dedup,
       exact disjoint row coverage `covered == ((1u << unsigned(rows)) - 1u)`, and packs sequences
       strictly on sequence boundaries into `n_groups in {1, 2}` groups (each `<= 4 seqs && <= 8 rows`),
       NEVER splitting a 2-row sequence across `blockIdx.y` groups; returns `false` if unpackable.
     - Launches 2D grid `dim3(unsigned(nb_wqkv + 1), unsigned(n_groups))`, block 256:
       * `blk == nb_wqkv` (dedicated tail CTA) exclusively computes all `ba_n_out <= 64` rows of
         U8 `beta_alpha` + `alpha_out`/`beta_out` and returns early.
       * `blk < nb_wqkv` computes ONLY U4 `wqkv` + causal conv4 + `z` with ZERO `ba0..ba7` / `do_ba`
         register leakage, loads `conv_w` via 128-bit `float4`, and NEVER uses `__builtin_amdgcn_rcpf`
         or `sigmoidf_fast` for sigmoid on HIP (must use exact `1.0f / (1.0f + expf(-...))`).
     - On HIP, `imma_mixed2_u4u8_prequant_gdn_conv_seqs4` (`rows in [2..8]`) also routes through the
       64-VGPR dedicated tail-CTA path; on MUSA (`MUSA_DEVICE`), legacy `seqs4_rN_kernel` (192-CTA
       `nb_wqkv` LPT piggyback) stays 100% untouched and the HIP kernel does not leak into MUSA.
  3. R3_GDN_LEAP_SEQS8_INLINE_L2_AND_SEAMS_QWEN4_WIRING
     - `gdn_leap.hip::leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel` adds `bool INLINE_L2_QK = false`
       (backward-compatible with existing 1-arg `<true>`/`<false>` instantiations) and passes
       `EXACT_SQRT = false` on HIP when `INLINE_L2_QK == true` (verified zero-drift `rsqrtf` path).
     - `leap_q4_gdn_raw_fp16_state_only_seqs8` validates `1 <= seqs.n <= 8` and dispatches
       `seqs8_musa_kernel<true/false, true>`.
     - `gdn_leap.hip::dev_sigmoid` on HIP remains free of `__builtin_amdgcn_rcpf`.
     - `seams_qwen4.cpp` declares weak `herd_imma_gdn_mixed2_conv_gates_seqs8` on HIP, unlocks
       O-07 fusion for `n in [2..16], conv.n in [1..8]` calling `herd_imma_gdn_mixed2_conv_gates_seqs8` +
       `leap_q4_gdn_raw_fp16_state_only_seqs8` with clean fallback, leaks zero MUSA-only symbols
       (`rocm_wave_r1b` R6), and preserves `rocm_wave_r1b` / `rocm_wave_r5b` fallback blocks.
  4. R4_LIVE_256T_KERNEL_EXEC_AND_CCT_MATRIX
     - Live C++20 256-thread (`std::barrier(256)` + 8x Wave32 `std::barrier(32)`) + ASan/UBSan
       execution of the REAL extracted `imma_mixed2_u4u8_prequant_gdn_conv_seqs8` host launcher
       and `imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel` across 21 Algorithm G CCT cases
       (12 positive/adversarial boundary cases including `R9_CROSS8_NO_SPLIT [1,2,2,2,2]`,
       `B8_R15_ASYM_BOUNDARY [2,2,2,1,2,2,2,2]`, `B8_R8_8x1_NODRAFT`, `B8_R16_UNIFORM`,
       `FULL_WIDTH_V32_K16`, `EXTREME_ZERO_AND_NEG_SCALE`, `OUT_OF_ORDER_SEQ_SLOTS` +
       9 negative/malformed cases verifying `false` return, 0 launches, 0 byte clobber),
       verifying 0-ULP bit-exact match on all outputs (`qkv_out`, `qkv_gate_out`, `past`, `snap`,
       `alpha_out`, `beta_out`) and 0 canary/ASan violations.
  5. R5_LIVE_GFX1030_ISA_GATES
     - Real `/opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1030 -DSTRATA_USE_HIP -D__HIP_PLATFORM_AMD__ -S --cuda-device-only`:
       * `imma_repack.hip`: `imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel<4>` and `<8>`:
         `vgpr <= 64`, `spill == 0`, `priv == 0`, `flat_load_dwordx4 == 0`, `flat_all == 0`,
         `lds <= 2560`, `global_load_dwordx4 >= 1`, `v_dot4_u32_u8 >= 1`, `ds_swizzle_b32 >= 4`.
       * `gdn_leap.hip`: `leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, true>` (and `<true, true>`):
         `vgpr <= 64`, `spill == 0`, `priv == 0`, `flat_all == 0`, `lds <= 2304`,
         `v_sqrt_f32 == 0`, `v_rsq_f32 >= 1`.
  6. R6_ADVERSARIAL_16_MUTANT_KILL_MATRIX
     - 16 single-fault mutants (14 static contract mutants + 2 live 256-thread runtime mutants)
       proving 0 false positives on clean fixtures and 16/16 kills.

Algorithm G Coordinate Axes:
  - Build mode axis     : {HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, CUDA_CXX_HOST}
  - Env toggle axis     : {unset, "", "1", "0", "-1", "2", "abc", "01", "1 ", "true"}
  - Rows / n_seq axis   : {(2,1), (4,4), (8,4), (8,8), (9,5)[1,2,2,2,2], (9,5)[2,2,2,2,1],
                           (10,6), (12,6), (15,8)[2,2,2,1,2,2,2,2], (16,8)} + negatives {1, 17, n_seq=0,9}
  - Seq boundary axis   : {aligned_at_8, crosses_row_7_8, out_of_order_slots, dup_past_0_7, hole, overlap}
  - Geometry axis       : {TP2 (k=8,v=16,ba=32), Full (k=16,v=32,ba=64), bad_wqkv, bad_ba_pad}
  - Snapshot / value    : {snap_null, snap_nonnull, mixed_snap, zero_row, neg_scale, g>20, g<-20}
  - CTA schedule axis   : {forward, reverse, interleaved_gy}

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r12c_gdn_o07_seqs8_test.py -v
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import tempfile
import textwrap
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
LQ_SRC = REPO_ROOT / "features" / "leapquant-v3" / "src"
LQ_INC = REPO_ROOT / "features" / "leapquant-v3" / "include"
UP_ENG = REPO_ROOT / "third_party" / "upstream" / "engine"
HIP_COMPAT = UP_ENG / "include" / "strata" / "hip_compat"

SRC_REPACK_HPP = GM_SRC / "imma_repack.hpp"
SRC_REPACK_HIP = GM_SRC / "imma_repack.hip"
SRC_SEAMS_GM = GM_SRC / "seams.cpp"
SRC_GDN_HPP = LQ_INC / "leapquant" / "gdn_leap_gpu.hpp"
SRC_GDN_HIP = LQ_SRC / "gdn_leap.hip"
SRC_SEAMS_Q4 = LQ_SRC / "seams_qwen4.cpp"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_API_STRUCTS_AND_ENV_FAILCLOSED",
    "R2_SEQ_BOUNDARY_2D_GROUPING_AND_TAIL_CTA_KERNEL",
    "R3_GDN_LEAP_SEQS8_INLINE_L2_AND_SEAMS_QWEN4_WIRING",
    "R4_LIVE_256T_KERNEL_EXEC_AND_CCT_MATRIX",
    "R5_LIVE_GFX1030_ISA_GATES",
    "R6_ADVERSARIAL_16_MUTANT_KILL_MATRIX",
)

MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIPCC__": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
        "__AMDGCN__": 1,
        "__gfx1030__": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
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
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
    "CUDA_CXX_HOST": {
        "STRATA_USE_CUDA": 1,
        "__CUDACC__": 1,
        "__CUDA_ARCH__": 860,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
}

FORBIDDEN_SEAMS_Q4_HIP_MUSA_SYMBOLS: Tuple[str, ...] = (
    # Wave R18-B enabled herd_imma_can_perhead128_wo on HIP/ROCm; keep strictly MUSA-only symbols forbidden.
    "leap_gdn_raw_fp16_prewarm_barrier",
    "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity",
    "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN",
    "g_q4_rec_pingpong_ready",
)

REQUIRED_SEAMS_Q4_R1B_CALLS: Tuple[Tuple[str, int], ...] = (
    ("leap_q4_gdn_raw_fp16_decode_fused", 1),
    ("leap_q4_gdn_raw_fp16_step_seqs_fused", 1),
    ("leap_gdn_raw_fp16_step", 3),
    ("leap_gdn_raw_fp16_to_fp32", 1),
    ("leap_gdn_fp32_to_raw_fp16", 1),
)

KERNEL_SEQS8_HIP = "imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel"
HOST_SEQS8 = "imma_mixed2_u4u8_prequant_gdn_conv_seqs8"
HOST_SEQS4 = "imma_mixed2_u4u8_prequant_gdn_conv_seqs4"
KERNEL_SEQS4_LEGACY = "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel"
EXPORT_SEQS8 = "herd_imma_gdn_mixed2_conv_gates_seqs8"
ENV_SEQS8 = "HERD_ROCM_GDN_FUSE_CONV_SEQS8"
GDN_KERNEL_SEQS8 = "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel"
GDN_HOST_STATE_SEQS8 = "leap_q4_gdn_raw_fp16_state_only_seqs8"
GDN_HOST_STATE_SEQS4 = "leap_q4_gdn_raw_fp16_state_only_seqs4"


@dataclass(frozen=True)
class Finding:
    rule: str
    detail: str


@dataclass(frozen=True)
class KernelIsaStats:
    name: str
    vgpr: int
    sgpr: int
    lds: int
    priv: int
    spill: int
    flat_all: int
    flat_load_dwordx4: int
    global_load_dwordx4: int
    v_dot4_u32_u8: int
    ds_swizzle_b32: int
    v_sqrt_f32: int
    v_rsq_f32: int
    s_barrier: int


# ---------------------------------------------------------------------------
# Strict C/C++ comment/string sanitizer & conditional preprocessor evaluator
# ---------------------------------------------------------------------------

def strip_c_comments_and_strings(text: str, keep_strings: bool = False) -> str:
    """Replace C/C++ comments (and optionally strings/chars) with spaces, preserving line count."""
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if c == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n and not (text[i] == "*" and i + 1 < n and text[i + 1] == "/"):
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            if i < n:
                out.append("  ")
                i += 2
            continue
        if c in ('"', "'"):
            quote = c
            out.append(c if keep_strings else " ")
            i += 1
            while i < n:
                ch = text[i]
                if ch == "\\" and i + 1 < n:
                    if keep_strings:
                        out.append(text[i : i + 2])
                    else:
                        out.append("\n" if text[i + 1] == "\n" else "  ")
                    i += 2
                    continue
                if ch == quote:
                    out.append(ch if keep_strings else " ")
                    i += 1
                    break
                out.append(ch if (keep_strings or ch == "\n") else " ")
                i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    """Evaluate a C/C++ #if/#elif expression against macro table."""
    clean = strip_c_comments_and_strings(expr, keep_strings=False).strip()
    clean = re.sub(
        r"\bdefined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)",
        lambda m: "1" if m.group(1) in macros else "0",
        clean,
    )
    clean = re.sub(
        r"\bdefined\s+([A-Za-z_][A-Za-z0-9_]*)\b",
        lambda m: "1" if m.group(1) in macros else "0",
        clean,
    )
    clean = re.sub(
        r"\b__has_builtin\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)",
        lambda _m: "1" if "__AMDGCN__" in macros else "0",
        clean,
    )

    def _repl_ident(m: re.Match[str]) -> str:
        ident = m.group(0)
        if ident in ("and", "or", "not"):
            return ident
        return str(macros.get(ident, 0))

    clean = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", _repl_ident, clean)
    clean = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", clean)
    clean = clean.replace("&&", " and ").replace("||", " or ")
    clean = re.sub(r"!(?!=)", " not ", clean)
    try:
        return bool(eval(clean, {"__builtins__": {}}, {}))  # noqa: S307
    except Exception:
        return False


def preprocess_source(text: str, macros: Dict[str, int]) -> Tuple[str, List[str]]:
    """Filter source through C/C++ conditional compilation; also report unbalanced directives."""
    lines = text.splitlines(keepends=True)
    # Join backslash-continued preprocessor lines for accurate condition parsing while preserving line count
    out_lines: List[str] = []
    # Stack entries: (parent_active, branch_taken, cur_active)
    stack: List[Tuple[bool, bool, bool]] = []
    errors: List[str] = []

    i = 0
    n = len(lines)
    while i < n:
        raw_line = lines[i]
        m = re.match(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", raw_line)
        if not m:
            active = all(entry[2] for entry in stack)
            out_lines.append(raw_line if active else "\n")
            i += 1
            continue

        directive = m.group(1)
        rest = m.group(2)
        span = 1
        while rest.rstrip().endswith("\\") and i + span < n:
            rest = rest.rstrip()[:-1] + " " + lines[i + span]
            span += 1

        parent_active = all(entry[2] for entry in stack)
        if directive == "if":
            cond = parent_active and _eval_pp_expr(rest, macros)
            stack.append((parent_active, cond, cond))
        elif directive == "ifdef":
            sym = rest.strip().split()[0] if rest.strip() else ""
            cond = parent_active and (sym in macros)
            stack.append((parent_active, cond, cond))
        elif directive == "ifndef":
            sym = rest.strip().split()[0] if rest.strip() else ""
            cond = parent_active and (sym not in macros)
            stack.append((parent_active, cond, cond))
        elif directive == "elif":
            if not stack:
                errors.append(f"unmatched #elif at line {i + 1}")
            else:
                p_act, taken, _ = stack.pop()
                cond = p_act and (not taken) and _eval_pp_expr(rest, macros)
                stack.append((p_act, taken or cond, cond))
        elif directive == "else":
            if not stack:
                errors.append(f"unmatched #else at line {i + 1}")
            else:
                p_act, taken, _ = stack.pop()
                cond = p_act and (not taken)
                stack.append((p_act, True, cond))
        elif directive == "endif":
            if not stack:
                errors.append(f"unmatched #endif at line {i + 1}")
            else:
                stack.pop()

        for _ in range(span):
            out_lines.append("\n")
        i += span

    if stack:
        errors.append(f"{len(stack)} unclosed #if/#ifdef/#ifndef block(s)")
    return "".join(out_lines), errors


# ---------------------------------------------------------------------------
# Brace-balanced C++ declaration / function / struct extractors
# ---------------------------------------------------------------------------

def _find_matching(text: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for idx in range(open_pos, len(text)):
        ch = text[idx]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return idx
    return -1


def extract_function_block(
    text: str,
    name: str,
    require_global: bool = False,
) -> Optional[str]:
    """Extract full C++ function/kernel definition (including template header & qualifiers)."""
    san = strip_c_comments_and_strings(text, keep_strings=False)
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(san):
        # Reject member access `->name(` or `.name(`
        pre = san[max(0, m.start() - 4) : m.start()].rstrip()
        if pre.endswith((".", "->", "::")):
            # Allow namespace-qualified definition only if not an invocation; check later via '{'
            if pre.endswith((".", "->")):
                continue
        paren_open = m.end() - 1
        paren_close = _find_matching(san, paren_open, "(", ")")
        if paren_close < 0:
            continue
        # Scan after ')' for optional qualifiers (noexcept, const, -> ret) before '{'
        tail = san[paren_close + 1 : min(len(san), paren_close + 160)]
        m_brace = re.match(r"^(?:\s*(?:noexcept(?:\([^)]*\))?|const|override|final|->\s*[^{;]+))*\s*\{", tail)
        if not m_brace:
            continue
        brace_open = paren_close + 1 + m_brace.end() - 1
        brace_close = _find_matching(san, brace_open, "{", "}")
        if brace_close < 0:
            continue

        # Walk backward to find statement/declaration start
        hdr_start = m.start()
        while hdr_start > 0:
            prev_nl = san.rfind("\n", 0, hdr_start)
            line_start = 0 if prev_nl < 0 else prev_nl + 1
            line_txt = san[line_start:hdr_start].strip()
            # Stop if previous line ended a prior block/declaration
            if prev_nl >= 0:
                prev_prev_nl = san.rfind("\n", 0, prev_nl)
                prev_line = san[(0 if prev_prev_nl < 0 else prev_prev_nl + 1) : prev_nl].strip()
                if prev_line == "" or prev_line.endswith((";", "}", "{")):
                    hdr_start = line_start
                    break
                hdr_start = prev_nl
            else:
                hdr_start = 0
                break

        # Also include preceding `template <...>` / `__global__` / `extern "C"` lines
        for _ in range(8):
            prev_nl = san.rfind("\n", 0, max(0, hdr_start - 1))
            if hdr_start == 0:
                break
            line_start = 0 if prev_nl < 0 else prev_nl + 1
            prev_line = san[line_start:hdr_start].strip()
            if (
                prev_line.startswith(("template", "__global__", "__device__", "static", "inline", "extern", "__attribute__"))
                or "__launch_bounds__" in prev_line
            ):
                hdr_start = line_start
            else:
                break

        block = text[hdr_start : brace_close + 1]
        if require_global and "__global__" not in strip_c_comments_and_strings(block[: m.start() - hdr_start + 32]):
            continue
        return block
    return None


def extract_struct_block(text: str, name: str) -> Optional[str]:
    """Extract `struct Name { ... };` definition."""
    san = strip_c_comments_and_strings(text, keep_strings=False)
    m = re.search(rf"\bstruct\s+(?:alignas\([^)]+\)\s+)?{re.escape(name)}\s*\{{", san)
    if not m:
        return None
    brace_open = m.end() - 1
    brace_close = _find_matching(san, brace_open, "{", "}")
    if brace_close < 0:
        return None
    semi = san.find(";", brace_close)
    end = (semi + 1) if semi >= 0 else (brace_close + 1)
    return text[m.start() : end]


def extract_declaration(text: str, name: str) -> Optional[str]:
    """Extract a function prototype declaration ending with `;` (or definition header)."""
    san = strip_c_comments_and_strings(text, keep_strings=False)
    for m in re.finditer(rf"\b{re.escape(name)}\s*\(", san):
        paren_open = m.end() - 1
        paren_close = _find_matching(san, paren_open, "(", ")")
        if paren_close < 0:
            continue
        tail = san[paren_close + 1 : min(len(san), paren_close + 120)]
        m_end = re.match(r"^(?:\s*(?:noexcept|__attribute__\s*\(\([^)]*\)\)))*\s*;", tail)
        if not m_end:
            continue
        # Walk back to start of return type / extern "C"
        line_start = san.rfind("\n", 0, m.start()) + 1
        prev_start = san.rfind("\n", 0, max(0, line_start - 1)) + 1
        prefix = san[prev_start:line_start].strip()
        start = prev_start if prefix.startswith(("extern", "bool", "void", "__attribute__")) else line_start
        return text[start : paren_close + 1 + m_end.end()]
    return None


def find_function_containing(text: str, needle: str) -> Optional[Tuple[str, str]]:
    """Find the enclosing C++ function definition (name, full_source) containing `needle`."""
    idx = text.find(needle)
    if idx < 0:
        return None
    san = strip_c_comments_and_strings(text, keep_strings=False)
    # Scan backwards for enclosing function opening '{' at depth 0 relative to top-level / namespace
    candidates: List[Tuple[int, str, str]] = []
    fn_pat = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*(?:noexcept\s*)?(?:->\s*[^{;]+)?\{")
    for m in fn_pat.finditer(san):
        if m.start() > idx:
            break
        fn_name = m.group(1)
        if fn_name in ("if", "for", "while", "switch", "catch", "sizeof", "alignas", "static_assert"):
            continue
        brace_open = m.end() - 1
        brace_close = _find_matching(san, brace_open, "{", "}")
        if brace_open < idx < brace_close:
            block = extract_function_block(text, fn_name)
            if block and needle in block:
                candidates.append((brace_close - brace_open, fn_name, block))
    if not candidates:
        return None
    # Pick tightest enclosing named function (not an inner lambda)
    candidates.sort(key=lambda x: x[0])
    _, fn_name, block = candidates[0]
    return fn_name, block


# ---------------------------------------------------------------------------
# Core Contract Auditors (pure functions so mutants can be tested directly!)
# ---------------------------------------------------------------------------

def audit_r1_api_and_env(
    repack_hpp: str,
    gdn_hpp: str,
    seams_gm: str,
) -> List[Finding]:
    findings: List[Finding] = []
    for fname, src in (
        ("imma_repack.hpp", repack_hpp),
        ("gdn_leap_gpu.hpp", gdn_hpp),
        ("seams.cpp", seams_gm),
    ):
        for mname, macros in MODES.items():
            _, errs = preprocess_source(src, macros)
            if errs:
                findings.append(Finding("R1_PP_UNBALANCED", f"{fname} [{mname}]: {errs}"))

    # 1. imma_repack.hpp in HIP & MUSA
    for mname in ("HIP_CXX_HOST", "HIP_DEVICE", "MUSA_DEVICE"):
        pp, _ = preprocess_source(repack_hpp, MODES[mname])
        clean = strip_c_comments_and_strings(pp, keep_strings=False)
        if not extract_struct_block(pp, "ImmaGdnSeqConv4"):
            findings.append(Finding("R1_LEGACY_SEQS4_STRUCT_LOST", f"imma_repack.hpp [{mname}] lost ImmaGdnSeqConv4"))
        if not extract_declaration(pp, HOST_SEQS4):
            findings.append(Finding("R1_LEGACY_SEQS4_DECL_LOST", f"imma_repack.hpp [{mname}] lost {HOST_SEQS4}"))

        if mname.startswith("HIP"):
            st8 = extract_struct_block(pp, "ImmaGdnSeqConv8")
            if not st8:
                findings.append(Finding("R1_SEQS8_STRUCT_MISSING", f"imma_repack.hpp [{mname}] missing ImmaGdnSeqConv8"))
            else:
                st8_c = strip_c_comments_and_strings(st8, keep_strings=False)
                has_array8 = bool(
                    re.search(r"\bfirst\s*\[\s*8\s*\]", st8_c)
                    and re.search(r"\brows\s*\[\s*8\s*\]", st8_c)
                    and re.search(r"\bpast\s*\[\s*8\s*\]", st8_c)
                    and re.search(r"\bsnap\s*\[\s*8\s*\]", st8_c)
                )
                has_scalar8 = all(
                    f"first{i}" in st8_c and f"rows{i}" in st8_c and f"past{i}" in st8_c and f"snap{i}" in st8_c
                    for i in range(8)
                )
                has_nested = ("ImmaGdnSeqConv4" in st8_c and "grp0" in st8_c and "grp1" in st8_c)
                if not (has_array8 or has_scalar8 or has_nested):
                    findings.append(
                        Finding(
                            "R1_SEQS8_STRUCT_CAPACITY",
                            f"ImmaGdnSeqConv8 [{mname}] does not represent 8 sequence slots (first/rows/past/snap)",
                        )
                    )
            decl8 = extract_declaration(pp, HOST_SEQS8)
            if not decl8:
                findings.append(Finding("R1_SEQS8_DECL_MISSING", f"imma_repack.hpp [{mname}] missing {HOST_SEQS8}"))
            elif "ImmaGdnSeqConv8" not in decl8 or "ImmaCompactX" not in decl8:
                findings.append(
                    Finding(
                        "R1_SEQS8_DECL_SIGNATURE",
                        f"{HOST_SEQS8} [{mname}] declaration missing ImmaGdnSeqConv8 or ImmaCompactX parameter",
                    )
                )

    # 2. gdn_leap_gpu.hpp in HIP & MUSA
    for mname in ("HIP_CXX_HOST", "MUSA_DEVICE"):
        pp, _ = preprocess_source(gdn_hpp, MODES[mname])
        if not extract_declaration(pp, GDN_HOST_STATE_SEQS4):
            findings.append(
                Finding("R1_GDN_LEGACY_SEQS4_LOST", f"gdn_leap_gpu.hpp [{mname}] lost {GDN_HOST_STATE_SEQS4}")
            )
        decl_gdn8 = extract_declaration(pp, GDN_HOST_STATE_SEQS8)
        if not decl_gdn8:
            findings.append(
                Finding("R1_GDN_SEQS8_DECL_MISSING", f"gdn_leap_gpu.hpp [{mname}] missing {GDN_HOST_STATE_SEQS8}")
            )
        elif "SeqBatch" not in decl_gdn8:
            findings.append(
                Finding("R1_GDN_SEQS8_DECL_SIGNATURE", f"{GDN_HOST_STATE_SEQS8} [{mname}] missing SeqBatch parameter")
            )

    # 3. seams.cpp export + fail-closed env switch
    seams_hip, _ = preprocess_source(seams_gm, MODES["HIP_CXX_HOST"])
    seams_hip_c = strip_c_comments_and_strings(seams_hip, keep_strings=True)
    if f'"{ENV_SEQS8}"' not in seams_hip_c:
        findings.append(Finding("R1_SEAMS_ENV_MISSING", f"seams.cpp [HIP] missing getenv(\"{ENV_SEQS8}\")"))
    else:
        env_fn = find_function_containing(seams_hip, ENV_SEQS8)
        if not env_fn:
            findings.append(Finding("R1_SEAMS_ENV_HELPER_MISSING", f"seams.cpp [HIP] cannot locate helper reading {ENV_SEQS8}"))
        else:
            _, env_body = env_fn
            env_c = strip_c_comments_and_strings(env_body, keep_strings=False)
            if "abort(" not in env_c:
                findings.append(Finding("R1_ENV_NOT_FAILCLOSED", f"{ENV_SEQS8} parser does not call std::abort() on invalid values"))

    exp_fn = extract_function_block(seams_hip, EXPORT_SEQS8)
    if not exp_fn:
        findings.append(Finding("R1_SEAMS_EXPORT_MISSING", f"seams.cpp [HIP] missing extern \"C\" {EXPORT_SEQS8}"))
    else:
        exp_c = strip_c_comments_and_strings(exp_fn, keep_strings=True)
        if 'extern "C"' not in exp_c:
            findings.append(Finding("R1_SEAMS_EXPORT_NOT_EXTERN_C", f"{EXPORT_SEQS8} must have extern \"C\" linkage"))
        if "imma_repack_active()" not in exp_c:
            findings.append(Finding("R1_SEAMS_EXPORT_NO_REPACK_GUARD", f"{EXPORT_SEQS8} missing imma_repack_active() guard"))
        if not re.search(r"rows\s*>\s*16|rows\s*<=\s*16", exp_c):
            findings.append(Finding("R1_SEAMS_EXPORT_ROWS16_GUARD", f"{EXPORT_SEQS8} missing rows <= 16 guard"))
        if not re.search(r"n_seq\s*>\s*8|n_seq\s*<=\s*8", exp_c):
            findings.append(Finding("R1_SEAMS_EXPORT_NSEQ8_GUARD", f"{EXPORT_SEQS8} missing n_seq <= 8 guard"))
        if f"gm::{HOST_SEQS8}" not in exp_c and f"{HOST_SEQS8}(" not in exp_c:
            findings.append(Finding("R1_SEAMS_EXPORT_NO_CALLEE", f"{EXPORT_SEQS8} does not call gm::{HOST_SEQS8}"))

    return findings


def audit_r2_repack_kernel_and_grouping(repack_hip: str) -> List[Finding]:
    findings: List[Finding] = []
    for mname, macros in MODES.items():
        _, errs = preprocess_source(repack_hip, macros)
        if errs:
            findings.append(Finding("R2_PP_UNBALANCED", f"imma_repack.hip [{mname}]: {errs}"))

    hip_dev, _ = preprocess_source(repack_hip, MODES["HIP_DEVICE"])
    hip_host, _ = preprocess_source(repack_hip, MODES["HIP_CXX_HOST"])
    musa_dev, _ = preprocess_source(repack_hip, MODES["MUSA_DEVICE"])

    # 1. MUSA isolation & legacy seqs4 preservation
    if KERNEL_SEQS8_HIP in strip_c_comments_and_strings(musa_dev, keep_strings=False):
        findings.append(Finding("R2_MUSA_LEAKS_HIP_KERNEL", f"{KERNEL_SEQS8_HIP} leaked into MUSA_DEVICE build"))
    musa_k4 = extract_function_block(musa_dev, KERNEL_SEQS4_LEGACY, require_global=True)
    if not musa_k4:
        findings.append(Finding("R2_MUSA_LEGACY_K4_LOST", f"MUSA_DEVICE lost {KERNEL_SEQS4_LEGACY}"))
    musa_h4 = extract_function_block(musa_dev, HOST_SEQS4)
    if not musa_h4:
        findings.append(Finding("R2_MUSA_LEGACY_H4_LOST", f"MUSA_DEVICE lost {HOST_SEQS4}"))
    else:
        musa_h4_c = strip_c_comments_and_strings(musa_h4, keep_strings=False)
        if not re.search(rf"{KERNEL_SEQS4_LEGACY}\s*<\s*[48]\s*>\s*<<<\s*unsigned\s*\(\s*nb_wqkv\s*\)", musa_h4_c):
            findings.append(Finding("R2_MUSA_LEGACY_H4_GRID", f"MUSA_DEVICE {HOST_SEQS4} lost nb_wqkv 192-CTA launch"))

    # 2. HIP seqs8 dedicated tail-CTA kernel contract
    k8 = extract_function_block(hip_dev, KERNEL_SEQS8_HIP, require_global=True)
    if not k8:
        findings.append(Finding("R2_HIP_K8_MISSING", f"imma_repack.hip [HIP_DEVICE] missing __global__ {KERNEL_SEQS8_HIP}"))
    else:
        k8_c = strip_c_comments_and_strings(k8, keep_strings=False)
        m_lb = re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*(\d+)\s*\)", k8_c)
        if not m_lb or int(m_lb.group(1)) < 4:
            findings.append(Finding("R2_K8_LAUNCH_BOUNDS", f"{KERNEL_SEQS8_HIP} must use __launch_bounds__(256, N>=4)"))
        if "blockIdx.y" not in k8_c:
            findings.append(Finding("R2_K8_NO_BLOCKIDX_Y", f"{KERNEL_SEQS8_HIP} does not read blockIdx.y for 2D group dispatch"))

        # Precision redline: NO __builtin_amdgcn_rcpf or sigmoidf_fast in HIP!
        if "__builtin_amdgcn_rcpf" in k8_c:
            findings.append(Finding("R2_K8_FORBIDDEN_RCPF", f"{KERNEL_SEQS8_HIP} uses forbidden __builtin_amdgcn_rcpf"))
        if "sigmoidf_fast" in k8_c:
            findings.append(Finding("R2_K8_FORBIDDEN_SIGMOIDF_FAST", f"{KERNEL_SEQS8_HIP} uses sigmoidf_fast on HIP"))
        if not re.search(r"1\.0f\s*/\s*\(\s*1\.0f\s*\+\s*expf\s*\(", k8_c):
            findings.append(Finding("R2_K8_EXACT_SIGMOID_MISSING", f"{KERNEL_SEQS8_HIP} missing exact 1.0f / (1.0f + expf(-x))"))

        # conv_w must use 128-bit float4 load
        if not re.search(r"reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\(\s*conv_w\s*\)", k8_c):
            findings.append(Finding("R2_K8_CONV_W_NOT_FLOAT4", f"{KERNEL_SEQS8_HIP} must load conv_w as 128-bit const float4*"))

        # Dedicated tail CTA isolation: must branch `if (blk == nb_wqkv)` with early return,
        # and outside that block must NOT contain `do_ba`, `ba0`..`ba7`, `dp_ba_word`, or `ba_base`!
        m_tail = re.search(r"\bif\s*\(\s*(?:blk\s*==\s*nb_wqkv|nb_wqkv\s*==\s*blk)\s*\)\s*\{", k8_c)
        if not m_tail:
            findings.append(Finding("R2_K8_NO_TAIL_CTA_BRANCH", f"{KERNEL_SEQS8_HIP} missing dedicated `if (blk == nb_wqkv)` tail CTA branch"))
        else:
            tail_open = m_tail.end() - 1
            tail_close = _find_matching(k8_c, tail_open, "{", "}")
            if tail_close < 0:
                findings.append(Finding("R2_K8_TAIL_CTA_UNBALANCED", f"{KERNEL_SEQS8_HIP} unbalanced tail CTA brace"))
            else:
                tail_body = k8_c[tail_open : tail_close + 1]
                if "return;" not in tail_body:
                    findings.append(Finding("R2_K8_TAIL_NO_EARLY_RETURN", f"{KERNEL_SEQS8_HIP} tail CTA branch must return early to sever live ranges"))
                if "ba_base" not in tail_body or "beta_out" not in tail_body or "alpha_out" not in tail_body:
                    findings.append(Finding("R2_K8_TAIL_INCOMPLETE", f"{KERNEL_SEQS8_HIP} tail CTA branch missing ba_base/beta_out/alpha_out"))
                # Verify body outside the tail CTA branch has ZERO ba accumulator leakage
                body_open = k8_c.find("{", k8_c.find(KERNEL_SEQS8_HIP))
                wqkv_part = k8_c[body_open:m_tail.start()] + k8_c[tail_close + 1 :]
                if re.search(r"\b(?:do_ba|dp_ba_word|ba0|ba1|ba2|ba3|ba4|ba5|ba6|ba7|ba_base|ba_row)\b", wqkv_part):
                    findings.append(
                        Finding(
                            "R2_K8_BA_LEAKED_INTO_WQKV",
                            f"{KERNEL_SEQS8_HIP} leaks ba/do_ba state into blk < nb_wqkv wqkv path (causes 79-VGPR cliff)",
                        )
                    )

    # 3. Host seqs8 dispatcher + validation + 2D sequence-boundary grouping (include same-file helper calls!)
    h8 = extract_function_block(hip_host, HOST_SEQS8)
    if not h8:
        findings.append(Finding("R2_HIP_H8_MISSING", f"imma_repack.hip [HIP_CXX_HOST] missing {HOST_SEQS8}"))
    else:
        h8_combined = h8
        for callee in sorted(set(re.findall(r"\b(imma_[A-Za-z0-9_]+)\s*\(", h8))):
            if callee in (HOST_SEQS8, HOST_SEQS4, KERNEL_SEQS8_HIP, KERNEL_SEQS4_LEGACY):
                continue
            hb = extract_function_block(hip_host, callee)
            if hb:
                h8_combined += "\n" + hb
        h8_c = strip_c_comments_and_strings(h8_combined, keep_strings=False)
        h8_self_c = strip_c_comments_and_strings(h8, keep_strings=False)
        if not re.search(r"rows\s*<\s*2\s*\|\|\s*rows\s*>\s*16|rows\s*>\s*16", h8_c):
            findings.append(Finding("R2_H8_ROWS16_GUARD", f"{HOST_SEQS8} missing rows in [2..16] guard"))
        if not re.search(r"n_seq\s*<\s*1\s*\|\|\s*n_seq\s*>\s*8|n_seq\s*>\s*8", h8_c):
            findings.append(Finding("R2_H8_NSEQ8_GUARD", f"{HOST_SEQS8} missing n_seq in [1..8] guard"))
        has_past_dedup = bool(
            re.search(r"seen_past\s*\[\s*8\s*\]", h8_c)
            or re.search(r"past\s*\[[^\]]+\]\s*==\s*(?:sc\.)?past\s*\[[^\]]+\]", h8_c)
            or re.search(r"seen_past\s*\[[^\]]+\]\s*==\s*[A-Za-z_]", h8_c)
        )
        if not has_past_dedup:
            findings.append(Finding("R2_H8_SEEN_PAST_DEDUP", f"{HOST_SEQS8} missing 8-slot duplicate past pointer guard"))
        if not re.search(r"covered\s*!=\s*\(\(\s*1u\s*<<\s*(?:unsigned\s*\(\s*rows\s*\)|rows)\s*\)\s*-\s*1u\s*\)", h8_c):
            findings.append(Finding("R2_H8_COVERED_MASK", f"{HOST_SEQS8} missing exact covered == ((1u << rows) - 1u) check"))
        has_inline_2d = bool(
            re.search(
                rf"{KERNEL_SEQS8_HIP}\s*<\s*[48]\s*>\s*<<<\s*dim3\s*\(\s*unsigned\s*\(\s*nb_wqkv\s*\+\s*1\s*\)\s*,",
                h8_self_c,
            )
        )
        has_var_2d = bool(
            re.search(r"\bdim3\s+(\w+)\s*\(\s*unsigned\s*\(\s*nb_wqkv\s*\+\s*1\s*\)\s*,", h8_self_c)
            and re.search(rf"{KERNEL_SEQS8_HIP}\s*<\s*[48]\s*>\s*<<<\s*\w+\s*,\s*256\b", h8_self_c)
        )
        if not (has_inline_2d or has_var_2d):
            findings.append(
                Finding(
                    "R2_H8_2D_TAIL_LAUNCH",
                    f"{HOST_SEQS8} must launch {KERNEL_SEQS8_HIP}<4|8> with 2D dim3(unsigned(nb_wqkv + 1), unsigned(n_groups))",
                )
            )

    # 4. HIP seqs4 should reuse the <=64-VGPR seqs8 path
    hip_h4 = extract_function_block(hip_host, HOST_SEQS4)
    if not hip_h4:
        findings.append(Finding("R2_HIP_H4_MISSING", f"imma_repack.hip [HIP_CXX_HOST] missing {HOST_SEQS4}"))
    else:
        hip_h4_c = strip_c_comments_and_strings(hip_h4, keep_strings=False)
        if HOST_SEQS8 not in hip_h4_c and KERNEL_SEQS8_HIP not in hip_h4_c:
            findings.append(
                Finding(
                    "R2_HIP_H4_NOT_REUSING_64VGPR",
                    f"HIP {HOST_SEQS4} does not route through 64-VGPR {HOST_SEQS8} / {KERNEL_SEQS8_HIP}",
                )
            )

    return findings


def audit_r3_gdn_leap_and_seams_qwen4(gdn_hip: str, seams_q4: str) -> List[Finding]:
    findings: List[Finding] = []
    for fname, src in (("gdn_leap.hip", gdn_hip), ("seams_qwen4.cpp", seams_q4)):
        for mname, macros in MODES.items():
            _, errs = preprocess_source(src, macros)
            if errs:
                findings.append(Finding("R3_PP_UNBALANCED", f"{fname} [{mname}]: {errs}"))

    gdn_hip_dev, _ = preprocess_source(gdn_hip, MODES["HIP_DEVICE"])
    gdn_hip_host, _ = preprocess_source(gdn_hip, MODES["HIP_CXX_HOST"])
    q4_hip, _ = preprocess_source(seams_q4, MODES["HIP_CXX_HOST"])
    q4_musa, _ = preprocess_source(seams_q4, MODES["MUSA_DEVICE"])

    # 1. gdn_leap.hip: dev_sigmoid must stay free of __builtin_amdgcn_rcpf
    dsig = extract_function_block(gdn_hip_dev, "dev_sigmoid")
    if dsig and "__builtin_amdgcn_rcpf" in strip_c_comments_and_strings(dsig, keep_strings=False):
        findings.append(Finding("R3_GDN_DEV_SIGMOID_RCPF", "gdn_leap.hip::dev_sigmoid [HIP] must NOT use __builtin_amdgcn_rcpf"))

    # 2. gdn_leap.hip: seqs8_musa_kernel template INLINE_L2_QK = false & EXACT_SQRT = false
    k_gdn8 = extract_function_block(gdn_hip_dev, GDN_KERNEL_SEQS8, require_global=True)
    if not k_gdn8:
        findings.append(Finding("R3_GDN_K_SEQS8_MISSING", f"gdn_leap.hip [HIP_DEVICE] missing {GDN_KERNEL_SEQS8}"))
    else:
        k_gdn8_c = strip_c_comments_and_strings(k_gdn8, keep_strings=False)
        # Unified 5-param seqs8 template (R12-C + R18-B1 PH128 + ZERO_SHFL + INT8_STATE).
        if not re.search(
            r"template\s*<\s*bool\s+WRITE_Q8\s*=\s*true\s*,\s*bool\s+WRITE_PH128\s*=\s*false\s*,\s*"
            r"bool\s+INLINE_L2_QK\s*=\s*false\s*,\s*bool\s+ZERO_SHFL\s*=\s*false\s*,\s*bool\s+INT8_STATE\s*=\s*false\s*>",
            k_gdn8_c,
        ):
            findings.append(
                Finding(
                    "R3_GDN_K_SEQS8_TEMPLATE",
                    f"{GDN_KERNEL_SEQS8} must have unified 5-param template <WRITE_Q8, WRITE_PH128, INLINE_L2_QK, ZERO_SHFL, INT8_STATE>",
                )
            )
        # Inspect the INLINE_L2_QK/ZERO_SHFL branch (all body calls must keep EXACT_SQRT=false).
        body_matches = re.findall(
            r"leap_q4_gdn_raw_fp16_head32_512_musa_body\s*<\s*([^>]+)>",
            k_gdn8_c,
        )
        if not body_matches:
            findings.append(Finding("R3_GDN_K_SEQS8_BODY_CALL", f"{GDN_KERNEL_SEQS8} missing musa_body call"))
        else:
            targs = [a.strip() for a in body_matches[-1].split(",")]
            if len(targs) < 2 or targs[0] != "INLINE_L2_QK" or targs[1] != "WRITE_Q8":
                findings.append(
                    Finding(
                        "R3_GDN_K_SEQS8_TARGS",
                        f"{GDN_KERNEL_SEQS8} musa_body template args `{targs}` must start with <INLINE_L2_QK, WRITE_Q8>",
                    )
                )
            for bm in body_matches:
                bt = [a.strip() for a in bm.split(",")]
                if len(bt) >= 3 and bt[2] not in ("false", "0"):
                    findings.append(
                        Finding(
                            "R3_GDN_K_SEQS8_EXACT_SQRT",
                            f"{GDN_KERNEL_SEQS8} [HIP] passes EXACT_SQRT=`{bt[2]}`, must be `false` (rsqrtf path)",
                        )
                    )

    # 3. gdn_leap.hip: leap_q4_gdn_raw_fp16_state_only_seqs8 host wrapper
    h_gdn8 = extract_function_block(gdn_hip_host, GDN_HOST_STATE_SEQS8)
    if not h_gdn8:
        findings.append(Finding("R3_GDN_HOST_STATE_SEQS8_MISSING", f"gdn_leap.hip [HIP] missing {GDN_HOST_STATE_SEQS8}"))
    else:
        h_gdn8_c = strip_c_comments_and_strings(h_gdn8, keep_strings=False)
        if not re.search(r"seqs\.n\s*<=\s*8", h_gdn8_c):
            findings.append(Finding("R3_GDN_HOST_STATE_SEQS8_NSEQ8", f"{GDN_HOST_STATE_SEQS8} must require `seqs.n <= 8`"))
        if re.search(r"seqs\.n\s*<=\s*4\b", h_gdn8_c):
            findings.append(Finding("R3_GDN_HOST_STATE_SEQS8_STALE_4", f"{GDN_HOST_STATE_SEQS8} erroneously caps `seqs.n <= 4`"))
        if "pack_seq_batch8(" not in h_gdn8_c:
            findings.append(Finding("R3_GDN_HOST_STATE_SEQS8_PACK8", f"{GDN_HOST_STATE_SEQS8} must call pack_seq_batch8(seqs)"))
        if not re.search(rf"{GDN_KERNEL_SEQS8}\s*<\s*false\s*,\s*false\s*,\s*true(?:\s*,\s*false\s*,\s*(?:false|true))?\s*>", h_gdn8_c):
            findings.append(Finding("R3_GDN_HOST_STATE_SEQS8_LAUNCH_FALSE", f"{GDN_HOST_STATE_SEQS8} missing <false, false, true> launch"))
        if not re.search(rf"{GDN_KERNEL_SEQS8}\s*<\s*true\s*,\s*false\s*,\s*true(?:\s*,\s*false\s*,\s*(?:false|true))?\s*>", h_gdn8_c):
            findings.append(Finding("R3_GDN_HOST_STATE_SEQS8_LAUNCH_TRUE", f"{GDN_HOST_STATE_SEQS8} missing <true, false, true> launch"))

    # 4. seams_qwen4.cpp: weak symbol + HIP O-07 n<=16 / conv.n<=8 wiring + R1B/R5B regression guards
    q4_hip_c = strip_c_comments_and_strings(q4_hip, keep_strings=True)
    if not extract_declaration(q4_hip, EXPORT_SEQS8):
        findings.append(Finding("R3_Q4_WEAK_DECL_MISSING", f"seams_qwen4.cpp [HIP] missing weak decl for {EXPORT_SEQS8}"))
    for sym in FORBIDDEN_SEAMS_Q4_HIP_MUSA_SYMBOLS:
        if re.search(rf"\b{re.escape(sym)}\b", strip_c_comments_and_strings(q4_hip, keep_strings=False)):
            findings.append(Finding("R3_Q4_MUSA_SYM_LEAK", f"seams_qwen4.cpp [HIP] leaks MUSA-only symbol `{sym}`"))

    gdn_fn = extract_function_block(q4_hip, "gdn")
    if not gdn_fn:
        findings.append(Finding("R3_Q4_GDN_FN_MISSING", "seams_qwen4.cpp [HIP] missing gdn()"))
    else:
        gdn_c = strip_c_comments_and_strings(gdn_fn, keep_strings=True)
        gdn_nostr = strip_c_comments_and_strings(gdn_fn, keep_strings=False)
        if EXPORT_SEQS8 not in gdn_nostr:
            findings.append(Finding("R3_Q4_GDN_NO_EXPORT_SEQS8", f"seams_qwen4.cpp::gdn() [HIP] does not call {EXPORT_SEQS8}"))
        if GDN_HOST_STATE_SEQS8 not in gdn_nostr:
            findings.append(Finding("R3_Q4_GDN_NO_STATE_SEQS8", f"seams_qwen4.cpp::gdn() [HIP] does not call {GDN_HOST_STATE_SEQS8}"))
        if not re.search(r"n\s*<=\s*16", gdn_nostr) or not re.search(r"conv\.n\s*<=\s*8", gdn_nostr):
            findings.append(Finding("R3_Q4_GDN_NO_N16_SEQ8", "seams_qwen4.cpp::gdn() [HIP] does not unlock n <= 16 && conv.n <= 8"))
        # Preserve rocm_wave_r1b R6 required calls
        for callee, min_cnt in REQUIRED_SEAMS_Q4_R1B_CALLS:
            cnt = len(re.findall(rf"\b{re.escape(callee)}\s*\(", gdn_nostr))
            if cnt < min_cnt:
                findings.append(Finding("R3_Q4_R1B_REGRESSION", f"seams_qwen4.cpp::gdn() [HIP] calls {callee} {cnt}x < {min_cnt}x"))
        # Preserve rocm_wave_r5b SeqStates::kMax boundary block
        if "SeqStates::kMax" not in gdn_c:
            findings.append(Finding("R3_Q4_R5B_REGRESSION", "seams_qwen4.cpp::gdn() [HIP] lost SeqStates::kMax guard"))

    # MUSA seams_qwen4 must preserve dparity path
    if "leap_q4_gdn_raw_fp16_state_only_seqs4_dparity" not in strip_c_comments_and_strings(q4_musa, keep_strings=False):
        findings.append(Finding("R3_Q4_MUSA_REGRESSION", "seams_qwen4.cpp [MUSA] lost dparity path"))

    return findings


# ---------------------------------------------------------------------------
# Live g++ Fail-Closed Env Probe
# ---------------------------------------------------------------------------

def run_live_env_probe(seams_gm: str) -> List[str]:
    seams_hip, _ = preprocess_source(seams_gm, MODES["HIP_CXX_HOST"])
    env_fn = find_function_containing(seams_hip, ENV_SEQS8)
    if not env_fn:
        return [f"cannot extract {ENV_SEQS8} env parser from seams.cpp"]
    fn_name, fn_code = env_fn

    # Strip `static const` inside helper ONLY IF needed? No: each subprocess executes once!
    cpp_src = textwrap.dedent(
        f"""
        #include <cstdio>
        #include <cstdlib>
        #include <cstring>

        {fn_code}

        int main() {{
            bool v = {fn_name}();
            std::printf("%d\\n", v ? 1 : 0);
            return 0;
        }}
        """
    )

    matrix: List[Tuple[Optional[str], Optional[int], bool]] = [
        (None, 1, False),
        ("", 1, False),
        ("1", 1, False),
        ("0", 0, False),
        ("-1", None, True),
        ("2", None, True),
        ("abc", None, True),
        ("01", None, True),
        ("1 ", None, True),
        ("true", None, True),
    ]

    errs: List[str] = []
    with tempfile.TemporaryDirectory(prefix="r12c_env_") as td:
        src_p = Path(td) / "probe.cpp"
        bin_p = Path(td) / "probe"
        src_p.write_text(cpp_src, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if comp.returncode != 0:
            return [f"g++ compile failed for {fn_name}:\n{comp.stderr}\n{cpp_src}"]

        for val, exp_out, exp_abort in matrix:
            env = os.environ.copy()
            if val is None:
                env.pop(ENV_SEQS8, None)
            else:
                env[ENV_SEQS8] = val
            res = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True, timeout=10)
            aborted = (res.returncode == -signal.SIGABRT) or (res.returncode == 128 + signal.SIGABRT)
            if exp_abort:
                if not aborted:
                    errs.append(f"{ENV_SEQS8}={val!r}: expected SIGABRT, got rc={res.returncode}, out={res.stdout!r}")
            else:
                if res.returncode != 0 or res.stdout.strip() != str(exp_out):
                    errs.append(
                        f"{ENV_SEQS8}={val!r}: expected rc=0 out={exp_out}, got rc={res.returncode} out={res.stdout!r} err={res.stderr!r}"
                    )
    return errs


# ---------------------------------------------------------------------------
# Live C++20 256-Thread ASan+UBSan Execution Harness (REAL extracted kernel + host!)
# ---------------------------------------------------------------------------

def _extract_repack_live_snippets(repack_hpp: str, repack_hip: str) -> Tuple[Optional[Dict[str, str]], List[str]]:
    hpp_hip, e1 = preprocess_source(repack_hpp, MODES["HIP_CXX_HOST"])
    hip_dev, e2 = preprocess_source(repack_hip, MODES["HIP_DEVICE"])
    hip_host, e3 = preprocess_source(repack_hip, MODES["HIP_CXX_HOST"])
    errs = e1 + e2 + e3
    if errs:
        return None, errs

    st_cx = extract_struct_block(hpp_hip, "ImmaCompactX")
    st_mat = extract_struct_block(hpp_hip, "ImmaGrMatDesc")
    st_c4 = extract_struct_block(hpp_hip, "ImmaGdnSeqConv4")
    st_c8 = extract_struct_block(hpp_hip, "ImmaGdnSeqConv8")
    fn_red1 = extract_function_block(hip_dev, "imma_reduce4_u32_smem")
    fn_red2 = extract_function_block(hip_dev, "imma_reduce4_u32_pair_smem")
    fn_k8 = extract_function_block(hip_dev, KERNEL_SEQS8_HIP, require_global=True)
    fn_h8 = extract_function_block(hip_host, HOST_SEQS8)
    fn_h4 = extract_function_block(hip_host, HOST_SEQS4)

    missing = []
    for nm, val in (
        ("ImmaCompactX", st_cx),
        ("ImmaGrMatDesc", st_mat),
        ("ImmaGdnSeqConv4", st_c4),
        ("ImmaGdnSeqConv8", st_c8),
        (KERNEL_SEQS8_HIP, fn_k8),
        (HOST_SEQS8, fn_h8),
    ):
        if not val:
            missing.append(nm)
    if missing:
        return None, [f"missing live extraction symbol(s): {', '.join(missing)}"]

    # Collect same-file helper functions (e.g., imma_pack_gdn_seq_conv8_groups) called by fn_k8 / fn_h8 / fn_h4
    helper_fns: List[str] = []
    seen_fns = {
        KERNEL_SEQS8_HIP, HOST_SEQS8, HOST_SEQS4, KERNEL_SEQS4_LEGACY,
        "imma_reduce4_u32_smem", "imma_reduce4_u32_pair_smem",
    }
    work_code = (fn_k8 or "") + "\n" + (fn_h8 or "") + "\n" + (fn_h4 or "")
    for _ in range(3):
        added = False
        for cand in sorted(set(re.findall(r"\b(imma_[A-Za-z0-9_]+)\s*\(", work_code))):
            if cand in seen_fns:
                continue
            hb = extract_function_block(hip_host, cand) or extract_function_block(hip_dev, cand)
            if hb:
                helper_fns.append(hb)
                seen_fns.add(cand)
                work_code += "\n" + hb
                added = True
        if not added:
            break

    # Collect any helper struct declared in hip_dev/hip_host that fn_k8, fn_h8, fn_h4, or helper_fns reference
    extra_structs: List[str] = []
    seen_structs = {"ImmaCompactX", "ImmaGrMatDesc", "ImmaGdnSeqConv4", "ImmaGdnSeqConv8"}
    for cand in sorted(set(re.findall(r"\b(Imma[A-Za-z0-9_]+)\b", work_code))):
        if cand in seen_structs:
            continue
        sb = extract_struct_block(hip_dev, cand) or extract_struct_block(hip_host, cand) or extract_struct_block(hpp_hip, cand)
        if sb:
            extra_structs.append(sb)
            seen_structs.add(cand)

    return {
        "st_cx": st_cx or "",
        "st_mat": st_mat or "",
        "st_c4": st_c4 or "",
        "st_c8": st_c8 or "",
        "extra_structs": "\n".join(extra_structs),
        "helper_fns": "\n".join(helper_fns),
        "fn_red1": fn_red1 or "",
        "fn_red2": fn_red2 or "",
        "fn_k8": fn_k8 or "",
        "fn_h8": fn_h8 or "",
        "fn_h4": fn_h4 or "",
    }, []


def _adapt_kernel_for_cpu_256t(fn_k8: str) -> str:
    """Rewrite GPU qualifiers & __shared__ in the real kernel for 256-thread C++20 lockstep execution."""
    code = fn_k8
    code = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", code)
    code = re.sub(r"\b__global__\b", "", code)
    code = re.sub(r"\b__restrict__\b", "", code)
    # Turn `__shared__ union { ... } sm;` into shared static storage poisoned before each CTA
    # Support both `__shared__ union { ... } name;` and `__shared__ Type name[...];`
    def _repl_shared(m: re.Match[str]) -> str:
        return "alignas(16) static "

    code = re.sub(r"\b__shared__\s+", _repl_shared, code)
    return code


def _adapt_host_for_cpu_256t(fn_h8: str) -> str:
    """Rewrite `kernel<R><<<grid, block, shmem, stream>>>(args...)` into CPU 256T dispatcher."""
    code = fn_h8
    # Replace cudaStream_t cast harmlessly
    pat = re.compile(
        rf"({re.escape(KERNEL_SEQS8_HIP)}\s*<\s*([48])\s*>)\s*<<<\s*([^>]+?)\s*>>>\s*\(",
        re.DOTALL,
    )

    def _repl(m: re.Match[str]) -> str:
        r_val = m.group(2)
        launch_cfg = m.group(3)
        parts = [p.strip() for p in launch_cfg.split(",")]
        grid_expr = parts[0] if len(parts) >= 1 else "dim3(1u)"
        block_expr = parts[1] if len(parts) >= 2 else "256u"
        return f"dispatch_seqs8_256t<{r_val}>(dim3({grid_expr}), dim3({block_expr}), "

    return pat.sub(_repl, code)


def run_live_256t_kernel_cct(
    repack_hpp: str,
    repack_hip: str,
    runtime_mutant: Optional[str] = None,
) -> Tuple[bool, str]:
    """Compile and execute the REAL extracted kernel+host on 256 threads with ASan+UBSan."""
    snips, errs = _extract_repack_live_snippets(repack_hpp, repack_hip)
    if errs or not snips:
        return False, "; ".join(errs)

    k8_cpu = _adapt_kernel_for_cpu_256t(snips["fn_k8"])
    h8_cpu = _adapt_host_for_cpu_256t(snips["fn_h8"])
    h4_cpu = _adapt_host_for_cpu_256t(snips["fn_h4"]) if snips.get("fn_h4") else ""
    helpers_cpu = re.sub(r"\b__device__\b", "", snips.get("helper_fns", ""))
    helpers_cpu = re.sub(r"\b__forceinline__\b", "inline", helpers_cpu)

    # Optional live runtime mutation injection for R6 mutant kill verification!
    # Every runtime mutant MUST compile cleanly and be killed at RUNTIME by our 0-ULP/contract/Sanitizer checks.
    if runtime_mutant == "M15_LIVE_256T_SPLIT_ROW8_TEAR":
        # Force group 1 row_base to hard row 8 instead of sequence boundary
        mutated_h = re.sub(
            r"\b((?:groups\.)?(?:row_base1|g1_row_base|base1|rb1))\s*=\s*[^;]+;",
            r"\1 = 8;",
            helpers_cpu + "\n/*__SEP__*/\n" + h8_cpu,
            count=1,
        )
        if mutated_h != (helpers_cpu + "\n/*__SEP__*/\n" + h8_cpu):
            helpers_cpu, h8_cpu = mutated_h.split("\n/*__SEP__*/\n", 1)
        else:
            mutated_k = re.sub(
                r"\bconst\s+int\s+([A-Za-z0-9_]*row_base[A-Za-z0-9_]*)\s*=\s*([^;]+);",
                r"const int \1 = (blockIdx.y == 1) ? 8 : (\2);",
                k8_cpu,
                count=1,
            )
            if mutated_k == k8_cpu:
                return False, "MUTANT_BIND_FAILED: M15_LIVE_256T_SPLIT_ROW8_TEAR"
            k8_cpu = mutated_k
    elif runtime_mutant == "M16_LIVE_256T_GLOBAL_ROW_IN_SV":
        # Corrupt local sm.sv lookup on gy == 1 (wrapped modulo R so it is a silent math corruption, not a compile error)
        mutated_k = re.sub(
            r"sm\.sv\s*\[\s*([A-Za-z0-9_+\-\s]+)\s*\]\s*\[\s*col\s*\]",
            r"sm.sv[((\1) + int(blockIdx.y)) & (R - 1)][col]",
            k8_cpu,
            count=1,
        )
        if mutated_k == k8_cpu:
            return False, "MUTANT_BIND_FAILED: M16_LIVE_256T_GLOBAL_ROW_IN_SV"
        k8_cpu = mutated_k
    elif runtime_mutant == "M17_LIVE_256T_R_FROM_GRP0_ONLY":
        # Lazy bug: choose <4> vs <8> solely from grp_rows0 <= 4, ignoring grp_rows1 == 8!
        mutated_h = re.sub(
            r"\bconst\s+int\s+max_grp_rows\s*=\s*[^;]+;",
            "const int max_grp_rows = groups.grp_rows0;",
            h8_cpu,
            count=1,
        )
        if mutated_h == h8_cpu:
            mutated_h = re.sub(
                r"\bif\s*\(\s*max_grp_rows\s*<=\s*4\s*\)",
                "if (groups.grp_rows0 <= 4)",
                h8_cpu,
                count=1,
            )
        if mutated_h == h8_cpu:
            return False, "MUTANT_BIND_FAILED: M17_LIVE_256T_R_FROM_GRP0_ONLY"
        h8_cpu = mutated_h

    def _clean_dev_inline(src: str) -> str:
        s = re.sub(r"\b__device__\b", "", src)
        s = re.sub(r"\b__forceinline__\b", "inline", s)
        s = re.sub(r"\binline\s+inline\b", "inline", s)
        return s

    red1_cpu = _clean_dev_inline(snips["fn_red1"])
    red2_cpu = _clean_dev_inline(snips["fn_red2"])

    harness_cpp = textwrap.dedent(
        f"""
        #include <algorithm>
        #include <atomic>
        #include <barrier>
        #include <bit>
        #include <cmath>
        #include <cstdint>
        #include <cstdio>
        #include <cstdlib>
        #include <cstring>
        #include <functional>
        #include <mutex>
        #include <thread>
        #include <vector>

        // Minimal GPU emulation runtime (Wave32 barriers + 256T block barrier)
        struct dim3 {{
            unsigned x, y, z;
            constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {{}}
        }};
        struct uint4 {{ uint32_t x, y, z, w; }};
        struct alignas(16) float4 {{ float x, y, z, w; }};
        inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {{ return {{x, y, z, w}}; }}
        using cudaStream_t = void*;

        struct Idx3 {{ int x = 0, y = 0, z = 0; }};
        static Idx3 blockIdx{{}};
        static dim3 gridDim{{1, 1, 1}};
        static dim3 blockDim{{256, 1, 1}};
        static thread_local Idx3 threadIdx{{}};

        static std::barrier<>* g_cta_bar = nullptr;
        static std::barrier<>* g_wave_bar[8] = {{}};
        static uint32_t g_shfl_u32[256] = {{}};

        inline void __syncthreads() {{
            g_cta_bar->arrive_and_wait();
        }}

        inline uint32_t __shfl_xor_sync(uint32_t /*mask*/, uint32_t val, int lane_mask) {{
            const int tid = threadIdx.x;
            const int wid = tid >> 5;
            const int lane = tid & 31;
            g_shfl_u32[tid] = val;
            g_wave_bar[wid]->arrive_and_wait();
            const uint32_t res = g_shfl_u32[(wid << 5) | (lane ^ lane_mask)];
            g_wave_bar[wid]->arrive_and_wait();
            return res;
        }}

        inline uint32_t __shfl_xor(uint32_t val, int lane_mask, int /*width*/ = 32) {{
            return __shfl_xor_sync(0xffffffffu, val, lane_mask);
        }}

        inline unsigned int __dp4a(unsigned int a, unsigned int b, unsigned int c) {{
            unsigned int s = c;
            for (int i = 0; i < 4; ++i) {{
                const unsigned int ba = (a >> (i * 8)) & 0xFFu;
                const unsigned int bb = (b >> (i * 8)) & 0xFFu;
                s += ba * bb;
            }}
            return s;
        }}

        inline int __dp4a(int a, int b, int c) {{
            return static_cast<int>(__dp4a(static_cast<unsigned int>(a), static_cast<unsigned int>(b), static_cast<unsigned int>(c)));
        }}

        // Launch telemetry
        struct LaunchLog {{
            int count = 0;
            unsigned gx = 0, gy = 0, bx = 0;
            int r_tmpl = 0;
            int schedule_mode = 0; // 0=fwd, 1=rev, 2=interleaved_gy
        }} g_log;

        // Extracted real headers & helpers
        {snips["st_cx"]}
        {snips["st_mat"]}
        {snips["st_c4"]}
        {snips["st_c8"]}
        {snips["extra_structs"]}

        {red1_cpu}
        {red2_cpu}

        // Extracted REAL kernel under test
        {k8_cpu}

        // Persistent 256-thread worker pool for fast lockstep CTA execution
        struct Pool256 {{
            std::barrier<> cta_bar{{256}};
            std::barrier<> wave_bars[8]{{
                std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32),
                std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32),
            }};
            std::barrier<> start_bar{{257}};
            std::barrier<> done_bar{{257}};
            std::atomic<bool> stop{{false}};
            std::function<void()> fn;
            std::vector<std::thread> workers;

            Pool256() {{
                g_cta_bar = &cta_bar;
                for (int w = 0; w < 8; ++w) g_wave_bar[w] = &wave_bars[w];
                workers.reserve(256);
                for (int t = 0; t < 256; ++t) {{
                    workers.emplace_back([this, t]() {{
                        threadIdx = {{t, 0, 0}};
                        while (true) {{
                            start_bar.arrive_and_wait();
                            if (stop.load(std::memory_order_acquire)) break;
                            fn();
                            done_bar.arrive_and_wait();
                        }}
                    }});
                }}
            }}
            ~Pool256() {{
                stop.store(true, std::memory_order_release);
                start_bar.arrive_and_wait();
                for (auto& w : workers) w.join();
            }}
            void run_cta(int bx, int by, std::function<void()> f) {{
                blockIdx = {{bx, by, 0}};
                fn = std::move(f);
                start_bar.arrive_and_wait();
                done_bar.arrive_and_wait();
            }}
        }};
        static Pool256* g_pool = nullptr;

        template <int R, typename... Args>
        void dispatch_seqs8_256t(dim3 grid, dim3 block, Args... args) {{
            g_log.count++;
            g_log.gx = grid.x;
            g_log.gy = grid.y;
            g_log.bx = block.x;
            g_log.r_tmpl = R;
            gridDim = grid;
            blockDim = block;
            if (block.x != 256) {{
                std::fprintf(stderr, "FATAL: expected block.x==256, got %u\\n", block.x);
                std::abort();
            }}
            std::vector<std::pair<int, int>> order;
            order.reserve(grid.x * grid.y);
            if (g_log.schedule_mode == 2) {{
                for (unsigned x = 0; x < grid.x; ++x)
                    for (unsigned y = 0; y < grid.y; ++y)
                        order.emplace_back(int(x), int(y));
            }} else {{
                for (unsigned y = 0; y < grid.y; ++y)
                    for (unsigned x = 0; x < grid.x; ++x)
                        order.emplace_back(int(x), int(y));
                if (g_log.schedule_mode == 1) std::reverse(order.begin(), order.end());
            }}
            for (auto [bx, by] : order) {{
                g_pool->run_cta(bx, by, [&]() {{
                    {KERNEL_SEQS8_HIP}<R>(args...);
                }});
            }}
        }}

        // Extracted REAL same-file helper(s) & host launcher under test
        {helpers_cpu}
        {h8_cpu}
        {h4_cpu}

        // Compile-time adaptive ImmaGdnSeqConv8 filler (supports array[8] OR scalar0..7)
        template <typename T>
        void fill_seq_conv8(T& sc, int n_seq, const int* firsts, const int* counts,
                            float* const* pasts, float* const* snaps) {{
            sc = T{{}};
            sc.n_seq = n_seq;
            if constexpr (requires {{ sc.first[0]; sc.rows[0]; sc.past[0]; sc.snap[0]; }}) {{
                for (int i = 0; i < n_seq && i < 8; ++i) {{
                    sc.first[i] = firsts[i];
                    sc.rows[i] = counts[i];
                    sc.past[i] = pasts[i];
                    sc.snap[i] = snaps[i];
                }}
            }} else if constexpr (requires {{ sc.first0; sc.first7; sc.past7; }}) {{
                if (n_seq > 0) {{ sc.first0 = firsts[0]; sc.rows0 = counts[0]; sc.past0 = pasts[0]; sc.snap0 = snaps[0]; }}
                if (n_seq > 1) {{ sc.first1 = firsts[1]; sc.rows1 = counts[1]; sc.past1 = pasts[1]; sc.snap1 = snaps[1]; }}
                if (n_seq > 2) {{ sc.first2 = firsts[2]; sc.rows2 = counts[2]; sc.past2 = pasts[2]; sc.snap2 = snaps[2]; }}
                if (n_seq > 3) {{ sc.first3 = firsts[3]; sc.rows3 = counts[3]; sc.past3 = pasts[3]; sc.snap3 = snaps[3]; }}
                if (n_seq > 4) {{ sc.first4 = firsts[4]; sc.rows4 = counts[4]; sc.past4 = pasts[4]; sc.snap4 = snaps[4]; }}
                if (n_seq > 5) {{ sc.first5 = firsts[5]; sc.rows5 = counts[5]; sc.past5 = pasts[5]; sc.snap5 = snaps[5]; }}
                if (n_seq > 6) {{ sc.first6 = firsts[6]; sc.rows6 = counts[6]; sc.past6 = pasts[6]; sc.snap6 = snaps[6]; }}
                if (n_seq > 7) {{ sc.first7 = firsts[7]; sc.rows7 = counts[7]; sc.past7 = pasts[7]; sc.snap7 = snaps[7]; }}
            }} else {{
                static_assert(sizeof(T) == 0, "Unsupported ImmaGdnSeqConv8 layout");
            }}
        }}

        // Deterministic PRNG
        struct Rng {{
            uint64_t s;
            explicit Rng(uint64_t seed) : s(seed) {{}}
            uint32_t u32() {{
                s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
                return static_cast<uint32_t>((s * 0x2545F4914F6CDD1DULL) >> 32);
            }}
            float f32(float lo, float hi) {{
                return lo + (hi - lo) * (static_cast<float>(u32() & 0xFFFFFFu) / 16777216.0f);
            }}
        }};

        constexpr uint32_t kCanaryBits = 0x7FC0BEEFu;
        inline float canary_f32() {{
            float f;
            std::memcpy(&f, &kCanaryBits, sizeof(f));
            return f;
        }}
        inline bool is_canary(float f) {{
            uint32_t b;
            std::memcpy(&b, &f, sizeof(b));
            return b == kCanaryBits;
        }}
        inline bool bit_eq(float a, float b) {{
            uint32_t ua, ub;
            std::memcpy(&ua, &a, sizeof(ua));
            std::memcpy(&ub, &b, sizeof(ub));
            return ua == ub;
        }}

        // Independent CPU golden reference oracle (exact mathematical contract)
        struct CaseSpec {{
            const char* name;
            int k_heads;
            int v_heads;
            int rows;
            std::vector<int> firsts;
            std::vector<int> counts;
            std::vector<bool> has_snap;
            bool extreme_regime;
            int schedule_mode;
            int expect_groups; // >0 expect true with exact groups; 0 expect either true or false (out-of-order); -1 expect false
            bool bad_wqkv_shape = false;
            bool bad_ba_pad = false;
            bool dup_past_0_last = false;
            bool null_last_past = false;
            int force_n_seq = -1;
            int expect_r = 0; // 0=any, 4 or 8=require exact R template instantiation
            std::vector<uint8_t> d_parity = {{}};
            bool via_seqs4 = false;
        }};

        bool run_case(const CaseSpec& cs, uint64_t seed) {{
            Rng rng(seed);
            const int n_in = 2048;
            const int conv_dim = (2 * cs.k_heads + cs.v_heads) * 128;
            const int d_inner = cs.v_heads * 128;
            const int wqkv_n_out = cs.bad_wqkv_shape ? (conv_dim + d_inner + 64) : (conv_dim + d_inner);
            const int wqkv_np = ((wqkv_n_out + 63) / 64) * 64;
            const int nb_wqkv = wqkv_np / 64;
            const int ba_n_out = 2 * cs.v_heads;
            const int ba_np = cs.bad_ba_pad ? 128 : 64;

            // Allocate U4 wqkv buffer: [nb_wqkv][16][256] uint4 + scales[wqkv_n_out] + wsums[wqkv_n_out]
            const size_t u4_code_bytes = size_t(nb_wqkv) * 16u * 256u * sizeof(uint4);
            const size_t u4_sc_off = (u4_code_bytes + 15u) & ~size_t(15u);
            const size_t u4_ws_off = (u4_sc_off + size_t(wqkv_n_out) * sizeof(float) + 15u) & ~size_t(15u);
            const size_t u4_tot = (u4_ws_off + size_t(wqkv_n_out) * sizeof(uint32_t) + 15u) & ~size_t(15u);
            std::vector<uint8_t> wqkv_buf(u4_tot, 0u);
            auto* wqkv_u4 = reinterpret_cast<uint4*>(wqkv_buf.data());
            auto* wqkv_sc = reinterpret_cast<float*>(wqkv_buf.data() + u4_sc_off);
            auto* wqkv_ws = reinterpret_cast<uint32_t*>(wqkv_buf.data() + u4_ws_off);

            for (int blk = 0; blk < nb_wqkv; ++blk) {{
                for (int kt = 0; kt < 16; ++kt) {{
                    for (int tid = 0; tid < 256; ++tid) {{
                        uint4 w{{rng.u32(), rng.u32(), rng.u32(), rng.u32()}};
                        wqkv_u4[(size_t(blk) * 16u + size_t(kt)) * 256u + size_t(tid)] = w;
                    }}
                }}
            }}
            for (int mr = 0; mr < wqkv_n_out; ++mr) {{
                wqkv_sc[mr] = rng.f32(0.001f, 0.015f);
                const int blk = mr >> 6;
                const int r64 = mr & 63;
                uint32_t wsum = 0u;
                for (int kt = 0; kt < 16; ++kt) {{
                    for (int k4 = 0; k4 < 4; ++k4) {{
                        uint4 w = wqkv_u4[(size_t(blk) * 16u + size_t(kt)) * 256u + size_t(r64 * 4 + k4)];
                        uint32_t ws[4] = {{w.x, w.y, w.z, w.w}};
                        for (uint32_t ww : ws) {{
                            wsum = __dp4a(ww & 0x0F0F0F0Fu, 0x01010101u, wsum);
                            wsum = __dp4a((ww >> 4) & 0x0F0F0F0Fu, 0x01010101u, wsum);
                        }}
                    }}
                }}
                wqkv_ws[mr] = wsum;
            }}

            // Allocate U8 ba buffer: [32][256] uint4 + scales[ba_n_out] + wsums[ba_n_out]
            const size_t u8_code_bytes = 32u * 256u * sizeof(uint4);
            const size_t u8_sc_off = (u8_code_bytes + 15u) & ~size_t(15u);
            const size_t u8_ws_off = (u8_sc_off + size_t(ba_n_out) * sizeof(float) + 15u) & ~size_t(15u);
            const size_t u8_tot = (u8_ws_off + size_t(ba_n_out) * sizeof(uint32_t) + 15u) & ~size_t(15u);
            std::vector<uint8_t> ba_buf(u8_tot, 0u);
            auto* ba_u4 = reinterpret_cast<uint4*>(ba_buf.data());
            auto* ba_sc = reinterpret_cast<float*>(ba_buf.data() + u8_sc_off);
            auto* ba_ws = reinterpret_cast<uint32_t*>(ba_buf.data() + u8_ws_off);
            for (int kt = 0; kt < 32; ++kt) {{
                for (int tid = 0; tid < 256; ++tid) {{
                    ba_u4[size_t(kt) * 256u + size_t(tid)] = {{rng.u32(), rng.u32(), rng.u32(), rng.u32()}};
                }}
            }}
            for (int mr = 0; mr < ba_n_out; ++mr) {{
                ba_sc[mr] = cs.extreme_regime ? rng.f32(0.05f, 0.25f) : rng.f32(0.0005f, 0.005f);
                uint32_t wsum = 0u;
                for (int kt = 0; kt < 32; ++kt) {{
                    for (int k4 = 0; k4 < 4; ++k4) {{
                        uint4 bw = ba_u4[size_t(kt) * 256u + size_t(mr * 4 + k4)];
                        wsum = __dp4a(bw.x, 0x01010101u, wsum);
                        wsum = __dp4a(bw.y, 0x01010101u, wsum);
                        wsum = __dp4a(bw.z, 0x01010101u, wsum);
                        wsum = __dp4a(bw.w, 0x01010101u, wsum);
                    }}
                }}
                ba_ws[mr] = wsum;
            }}

            const int alloc_rows = std::max(1, cs.rows);
            std::vector<uint32_t> x_u32(static_cast<size_t>(alloc_rows) * 512u);
            std::vector<float> x_scales(static_cast<size_t>(alloc_rows));
            std::vector<uint32_t> x_sums(static_cast<size_t>(alloc_rows));
            for (int r = 0; r < alloc_rows; ++r) {{
                if (cs.extreme_regime && (r == 0 || r == alloc_rows - 1)) {{
                    std::fill(x_u32.begin() + size_t(r) * 512u, x_u32.begin() + size_t(r + 1) * 512u, 0x80808080u);
                    x_scales[r] = 0.0f;
                    x_sums[r] = 2048u * 128u;
                }} else {{
                    uint32_t xs = 0u;
                    for (int i = 0; i < 512; ++i) {{
                        uint32_t v = rng.u32();
                        x_u32[size_t(r) * 512u + size_t(i)] = v;
                        xs = __dp4a(v, 0x01010101u, xs);
                    }}
                    x_scales[r] = rng.f32(0.002f, 0.02f);
                    x_sums[r] = xs;
                }}
            }}

            // conv_w (16B aligned via std::vector<float4>)
            std::vector<float4> conv_w4(static_cast<size_t>(conv_dim));
            for (int mr = 0; mr < conv_dim; ++mr) {{
                conv_w4[mr] = {{rng.f32(-0.5f, 0.5f), rng.f32(-0.5f, 0.5f), rng.f32(-0.5f, 0.5f), rng.f32(-0.5f, 0.5f)}};
            }}
            const float* conv_w = reinterpret_cast<const float*>(conv_w4.data());

            std::vector<float> dt(static_cast<size_t>(cs.v_heads)), a_vec(static_cast<size_t>(cs.v_heads));
            for (int h = 0; h < cs.v_heads; ++h) {{
                if (cs.extreme_regime) {{
                    dt[h] = (h % 2 == 0) ? 25.0f : -28.0f;
                    a_vec[h] = -0.05f;
                }} else {{
                    dt[h] = rng.f32(-2.0f, 2.0f);
                    a_vec[h] = rng.f32(-0.5f, -0.05f);
                }}
            }}

            // Canary-padded output buffers
            constexpr size_t kPad = 64;
            std::vector<float> qkv_gate_buf(size_t(alloc_rows) * size_t(wqkv_n_out) + 2 * kPad, canary_f32());
            std::vector<float> qkv_out_buf(size_t(alloc_rows) * size_t(conv_dim) + 2 * kPad, canary_f32());
            std::vector<float> alpha_buf(size_t(alloc_rows) * size_t(cs.v_heads) + 2 * kPad, canary_f32());
            std::vector<float> beta_buf(size_t(alloc_rows) * size_t(cs.v_heads) + 2 * kPad, canary_f32());

            float* qkv_gate_out = qkv_gate_buf.data() + kPad;
            float* qkv_out = qkv_out_buf.data() + kPad;
            float* alpha_out = alpha_buf.data() + kPad;
            float* beta_out = beta_buf.data() + kPad;

            const int n_seq_actual = int(cs.firsts.size());
            const int n_seq_pass = (cs.force_n_seq >= 0) ? cs.force_n_seq : n_seq_actual;
            std::vector<std::vector<float>> past_vecs(size_t(std::max(1, n_seq_actual)));
            std::vector<std::vector<float>> past_ref(size_t(std::max(1, n_seq_actual)));
            std::vector<std::vector<float>> snap_vecs(size_t(std::max(1, n_seq_actual)));
            std::vector<std::vector<float>> snap_ref(size_t(std::max(1, n_seq_actual)));
            std::vector<float*> past_ptrs(size_t(std::max(1, n_seq_pass)), nullptr);
            std::vector<float*> snap_ptrs(size_t(std::max(1, n_seq_pass)), nullptr);
            for (int s = 0; s < n_seq_actual; ++s) {{
                past_vecs[s].resize(size_t(conv_dim) * 3u + 2 * kPad, canary_f32());
                for (size_t i = 0; i < size_t(conv_dim) * 3u; ++i) past_vecs[s][kPad + i] = rng.f32(-1.0f, 1.0f);
                past_ref[s] = past_vecs[s];
                past_ptrs[s] = past_vecs[s].data() + kPad;
                if (s < int(cs.has_snap.size()) && cs.has_snap[s]) {{
                    snap_vecs[s].resize(size_t(conv_dim) * 3u + 2 * kPad, canary_f32());
                    if (!cs.d_parity.empty()) {{
                        for (size_t i = 0; i < size_t(conv_dim) * 3u; ++i) snap_vecs[s][kPad + i] = rng.f32(-1.0f, 1.0f);
                    }}
                    snap_ref[s] = snap_vecs[s];
                    snap_ptrs[s] = snap_vecs[s].data() + kPad;
                }}
            }}
            if (cs.dup_past_0_last && n_seq_actual >= 2) {{
                past_ptrs[n_seq_actual - 1] = past_ptrs[0];
            }}
            if (cs.null_last_past && n_seq_actual >= 1) {{
                past_ptrs[n_seq_actual - 1] = nullptr;
            }}

            const float wqkv_os = cs.extreme_regime ? -0.75f : 1.0f;
            const float ba_os = cs.extreme_regime ? -1.25f : 1.0f;
            ImmaGrMatDesc d_wqkv{{wqkv_buf.data(), u4_sc_off, u4_ws_off, n_in, wqkv_n_out, wqkv_np, true, wqkv_os, false, 0u}};
            ImmaGrMatDesc d_ba{{ba_buf.data(), u8_sc_off, u8_ws_off, n_in, ba_n_out, ba_np, false, ba_os, false, 0u}};
            ImmaCompactX cx{{x_u32.data(), x_scales.data(), x_sums.data(), n_in, cs.rows}};

            ImmaGdnSeqConv8 sc{{}};
            fill_seq_conv8(sc, n_seq_pass, cs.firsts.data(), cs.counts.data(), past_ptrs.data(), snap_ptrs.data());
            const bool use_d_parity = !cs.d_parity.empty();
            if constexpr (requires {{ sc.d_parity; }}) {{
                if (use_d_parity) sc.d_parity = cs.d_parity.data();
            }} else {{
                if (use_d_parity) return true; // skip d_parity extension if struct omits d_parity
            }}

            g_log = LaunchLog{{}};
            g_log.schedule_mode = cs.schedule_mode;
            int dummy_stream = 1;
            bool ok = false;
            if (cs.via_seqs4) {{
                ImmaGdnSeqConv4 sc4{{}};
                sc4.n_seq = n_seq_pass;
                if (n_seq_actual > 0) {{ sc4.first0 = cs.firsts[0]; sc4.rows0 = cs.counts[0]; sc4.past0 = past_ptrs[0]; sc4.snap0 = snap_ptrs[0]; }}
                if (n_seq_actual > 1) {{ sc4.first1 = cs.firsts[1]; sc4.rows1 = cs.counts[1]; sc4.past1 = past_ptrs[1]; sc4.snap1 = snap_ptrs[1]; }}
                if (n_seq_actual > 2) {{ sc4.first2 = cs.firsts[2]; sc4.rows2 = cs.counts[2]; sc4.past2 = past_ptrs[2]; sc4.snap2 = snap_ptrs[2]; }}
                if (n_seq_actual > 3) {{ sc4.first3 = cs.firsts[3]; sc4.rows3 = cs.counts[3]; sc4.past3 = past_ptrs[3]; sc4.snap3 = snap_ptrs[3]; }}
                if constexpr (requires {{ sc4.d_parity; }}) {{
                    if (use_d_parity) sc4.d_parity = cs.d_parity.data();
                }}
                ok = {HOST_SEQS4}(
                    d_wqkv, d_ba, cx, qkv_gate_out, conv_w, sc4,
                    qkv_out, dt.data(), a_vec.data(), alpha_out, beta_out,
                    cs.k_heads, cs.v_heads, &dummy_stream);
            }} else {{
                ok = {HOST_SEQS8}(
                    d_wqkv, d_ba, cx, qkv_gate_out, conv_w, sc,
                    qkv_out, dt.data(), a_vec.data(), alpha_out, beta_out,
                    cs.k_heads, cs.v_heads, &dummy_stream);
            }}

            if (cs.expect_groups < 0) {{
                if (ok) {{
                    std::fprintf(stderr, "FAIL[%s]: expected false, got true!\\n", cs.name);
                    return false;
                }}
                if (g_log.count != 0) {{
                    std::fprintf(stderr, "FAIL[%s]: negative case launched %d kernels!\\n", cs.name, g_log.count);
                    return false;
                }}
                // Verify zero bytes modified
                for (float f : qkv_out_buf) if (!is_canary(f)) {{ std::fprintf(stderr, "FAIL[%s]: qkv_out clobbered!\\n", cs.name); return false; }}
                for (float f : alpha_buf) if (!is_canary(f)) {{ std::fprintf(stderr, "FAIL[%s]: alpha clobbered!\\n", cs.name); return false; }}
                for (float f : beta_buf) if (!is_canary(f)) {{ std::fprintf(stderr, "FAIL[%s]: beta clobbered!\\n", cs.name); return false; }}
                for (int s = 0; s < n_seq_actual; ++s) {{
                    if (std::memcmp(past_vecs[s].data(), past_ref[s].data(), past_vecs[s].size() * sizeof(float)) != 0) {{
                        std::fprintf(stderr, "FAIL[%s]: past[%d] clobbered!\\n", cs.name, s); return false;
                    }}
                    if (!snap_vecs[s].empty() &&
                        std::memcmp(snap_vecs[s].data(), snap_ref[s].data(), snap_vecs[s].size() * sizeof(float)) != 0) {{
                        std::fprintf(stderr, "FAIL[%s]: snap[%d] clobbered!\\n", cs.name, s); return false;
                    }}
                }}
                return true;
            }}

            if (cs.expect_groups == 0 && !ok) {{
                // Out-of-order fail-closed rejection is legal if zero side effects
                if (g_log.count != 0) {{
                    std::fprintf(stderr, "FAIL[%s]: rejected out-of-order case still launched kernel!\\n", cs.name);
                    return false;
                }}
                return true;
            }}

            if (!ok) {{
                std::fprintf(stderr, "FAIL[%s]: expected true, got false!\\n", cs.name);
                return false;
            }}
            if (g_log.count != 1) {{
                std::fprintf(stderr, "FAIL[%s]: expected 1 kernel launch, got %d\\n", cs.name, g_log.count);
                return false;
            }}
            if (g_log.gx != unsigned(nb_wqkv + 1)) {{
                std::fprintf(stderr, "FAIL[%s]: expected grid.x=%u (nb_wqkv+1), got %u\\n", cs.name, unsigned(nb_wqkv + 1), g_log.gx);
                return false;
            }}
            if (cs.expect_groups > 0 && g_log.gy != unsigned(cs.expect_groups)) {{
                std::fprintf(stderr, "FAIL[%s]: expected grid.y=%d, got %u\\n", cs.name, cs.expect_groups, g_log.gy);
                return false;
            }}
            if (cs.expect_r > 0 && g_log.r_tmpl != cs.expect_r) {{
                std::fprintf(stderr, "FAIL[%s]: expected R=%d kernel, got R=%d\\n", cs.name, cs.expect_r, g_log.r_tmpl);
                return false;
            }}

            // Compute exact golden reference
            std::vector<float> ref_qkv_gate(size_t(cs.rows) * size_t(wqkv_n_out), canary_f32());
            std::vector<float> ref_qkv_out(size_t(cs.rows) * size_t(conv_dim), 0.0f);
            std::vector<float> ref_alpha(size_t(cs.rows) * size_t(cs.v_heads), 0.0f);
            std::vector<float> ref_beta(size_t(cs.rows) * size_t(cs.v_heads), 0.0f);

            // 1. Golden U4 wqkv
            std::vector<float> wqkv_mat(size_t(cs.rows) * size_t(wqkv_n_out), 0.0f);
            for (int mr = 0; mr < wqkv_n_out; ++mr) {{
                const int blk = mr >> 6;
                const int r64 = mr & 63;
                const float ws = wqkv_sc[mr] * wqkv_os;
                const uint32_t wsu = wqkv_ws[mr];
                for (int r = 0; r < cs.rows; ++r) {{
                    uint32_t acc = 0u;
                    for (int k4 = 0; k4 < 4; ++k4) {{
                        uint32_t lane_acc = 0u;
                        for (int kt = 0; kt < 16; ++kt) {{
                            uint4 w = wqkv_u4[(size_t(blk) * 16u + size_t(kt)) * 256u + size_t(r64 * 4 + k4)];
                            const uint32_t* xp = x_u32.data() + size_t(r) * 512u + size_t(kt * 32 + k4);
                            lane_acc = __dp4a(w.x & 0x0F0F0F0Fu, xp[0],  lane_acc);
                            lane_acc = __dp4a((w.x >> 4) & 0x0F0F0F0Fu, xp[4],  lane_acc);
                            lane_acc = __dp4a(w.y & 0x0F0F0F0Fu, xp[8],  lane_acc);
                            lane_acc = __dp4a((w.y >> 4) & 0x0F0F0F0Fu, xp[12], lane_acc);
                            lane_acc = __dp4a(w.z & 0x0F0F0F0Fu, xp[16], lane_acc);
                            lane_acc = __dp4a((w.z >> 4) & 0x0F0F0F0Fu, xp[20], lane_acc);
                            lane_acc = __dp4a(w.w & 0x0F0F0F0Fu, xp[24], lane_acc);
                            lane_acc = __dp4a((w.w >> 4) & 0x0F0F0F0Fu, xp[28], lane_acc);
                        }}
                        acc += lane_acc;
                    }}
                    const int32_t sd = int32_t(acc - (wsu << 7) - (x_sums[r] << 3) + (2048u << 10));
                    const float val = float(sd) * (ws * x_scales[r]);
                    wqkv_mat[size_t(r) * size_t(wqkv_n_out) + size_t(mr)] = val;
                    if (mr >= conv_dim) {{
                        ref_qkv_gate[size_t(r) * size_t(wqkv_n_out) + size_t(mr)] = val;
                    }}
                }}
            }}

            // 2. Golden causal conv4 + SiLU + past/snap (with optional d_parity double-buffer flip)
            for (int s = 0; s < n_seq_actual; ++s) {{
                const int first = cs.firsts[s];
                const int cnt = cs.counts[s];
                const bool has_snap_s = !snap_ref[s].empty();
                const bool flip = use_d_parity && (s < int(cs.d_parity.size())) && (cs.d_parity[s] != 0u);
                float* cur_base = (flip && has_snap_s) ? (snap_ref[s].data() + kPad) : (past_ref[s].data() + kPad);
                float* alt_base = has_snap_s ? ((flip) ? (past_ref[s].data() + kPad) : (snap_ref[s].data() + kPad)) : nullptr;
                for (int mr = 0; mr < conv_dim; ++mr) {{
                    const float4 w4 = conv_w4[mr];
                    float* p = cur_base + size_t(mr) * 3u;
                    float s0 = p[0], s1 = p[1], s2 = p[2];
                    for (int r = 0; r < cnt; ++r) {{
                        const int row = first + r;
                        const float vr = wqkv_mat[size_t(row) * size_t(wqkv_n_out) + size_t(mr)];
                        const float sum = s0 * w4.x + s1 * w4.y + s2 * w4.z + vr * w4.w;
                        s0 = s1; s1 = s2; s2 = vr;
                        if (r == 0 && alt_base && (!use_d_parity || cnt == 2)) {{
                            float* ps = alt_base + size_t(mr) * 3u;
                            ps[0] = s0; ps[1] = s1; ps[2] = s2;
                        }}
                        ref_qkv_out[size_t(row) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
                    }}
                    p[0] = s0; p[1] = s1; p[2] = s2;
                }}
            }}

            // 3. Golden U8 beta_alpha + gates
            for (int mr = 0; mr < ba_n_out; ++mr) {{
                const float ws = ba_sc[mr] * ba_os;
                const uint32_t wsu = ba_ws[mr];
                for (int r = 0; r < cs.rows; ++r) {{
                    uint32_t acc = 0u;
                    for (int k4 = 0; k4 < 4; ++k4) {{
                        uint32_t lane_acc = 0u;
                        for (int kt = 0; kt < 32; ++kt) {{
                            uint4 bw = ba_u4[size_t(kt) * 256u + size_t(mr * 4 + k4)];
                            const uint32_t* xp = x_u32.data() + size_t(r) * 512u + size_t(kt * 16 + k4);
                            lane_acc = __dp4a(bw.x, xp[0],  lane_acc);
                            lane_acc = __dp4a(bw.y, xp[4],  lane_acc);
                            lane_acc = __dp4a(bw.z, xp[8],  lane_acc);
                            lane_acc = __dp4a(bw.w, xp[12], lane_acc);
                        }}
                        acc += lane_acc;
                    }}
                    const float vb = float(int32_t(acc - ((wsu + x_sums[r]) << 7) + 2048u * 16384u)) * (ws * x_scales[r]);
                    if (mr < cs.v_heads) {{
                        ref_beta[size_t(r) * size_t(cs.v_heads) + size_t(mr)] = 1.0f / (1.0f + expf(-vb));
                    }} else {{
                        const int h = mr - cs.v_heads;
                        const float g = vb + dt[h];
                        ref_alpha[size_t(r) * size_t(cs.v_heads) + size_t(h)] =
                            expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_vec[h]);
                    }}
                }}
            }}

            // 4. Strict 0-ULP bit-exact verification + canary verification
            for (size_t i = 0; i < kPad; ++i) {{
                if (!is_canary(qkv_gate_buf[i]) || !is_canary(qkv_gate_buf[qkv_gate_buf.size() - 1 - i]) ||
                    !is_canary(qkv_out_buf[i])  || !is_canary(qkv_out_buf[qkv_out_buf.size() - 1 - i]) ||
                    !is_canary(alpha_buf[i])    || !is_canary(alpha_buf[alpha_buf.size() - 1 - i]) ||
                    !is_canary(beta_buf[i])     || !is_canary(beta_buf[beta_buf.size() - 1 - i])) {{
                    std::fprintf(stderr, "FAIL[%s]: output buffer canary corrupted!\\n", cs.name);
                    return false;
                }}
            }}
            for (size_t i = 0; i < ref_qkv_out.size(); ++i) {{
                if (!bit_eq(qkv_out[i], ref_qkv_out[i])) {{
                    std::fprintf(stderr, "FAIL[%s]: qkv_out[%zu] got=%.8g ref=%.8g\\n", cs.name, i, qkv_out[i], ref_qkv_out[i]);
                    return false;
                }}
            }}
            for (int r = 0; r < cs.rows; ++r) {{
                for (int mr = 0; mr < wqkv_n_out; ++mr) {{
                    const size_t idx = size_t(r) * size_t(wqkv_n_out) + size_t(mr);
                    if (mr < conv_dim) {{
                        if (!is_canary(qkv_gate_out[idx])) {{
                            std::fprintf(stderr, "FAIL[%s]: qkv_gate_out[r=%d,mr=%d < conv_dim] unexpectedly overwritten!\\n", cs.name, r, mr);
                            return false;
                        }}
                    }} else if (!bit_eq(qkv_gate_out[idx], ref_qkv_gate[idx])) {{
                        std::fprintf(stderr, "FAIL[%s]: z qkv_gate_out[r=%d,mr=%d] got=%.8g ref=%.8g\\n", cs.name, r, mr, qkv_gate_out[idx], ref_qkv_gate[idx]);
                        return false;
                    }}
                }}
            }}
            for (size_t i = 0; i < ref_alpha.size(); ++i) {{
                if (!bit_eq(alpha_out[i], ref_alpha[i])) {{
                    std::fprintf(stderr, "FAIL[%s]: alpha[%zu] got=%.8g ref=%.8g\\n", cs.name, i, alpha_out[i], ref_alpha[i]);
                    return false;
                }}
            }}
            for (size_t i = 0; i < ref_beta.size(); ++i) {{
                if (!bit_eq(beta_out[i], ref_beta[i])) {{
                    std::fprintf(stderr, "FAIL[%s]: beta[%zu] got=%.8g ref=%.8g\\n", cs.name, i, beta_out[i], ref_beta[i]);
                    return false;
                }}
            }}
            for (int s = 0; s < n_seq_actual; ++s) {{
                for (size_t i = 0; i < past_vecs[s].size(); ++i) {{
                    if (!bit_eq(past_vecs[s][i], past_ref[s][i])) {{
                        std::fprintf(stderr, "FAIL[%s]: past[%d][%zu] mismatch got=%.8g ref=%.8g\\n", cs.name, s, i, past_vecs[s][i], past_ref[s][i]);
                        return false;
                    }}
                }}
                if (!snap_vecs[s].empty()) {{
                    for (size_t i = 0; i < snap_vecs[s].size(); ++i) {{
                        if (!bit_eq(snap_vecs[s][i], snap_ref[s][i])) {{
                            std::fprintf(stderr, "FAIL[%s]: snap[%d][%zu] mismatch got=%.8g ref=%.8g\\n", cs.name, s, i, snap_vecs[s][i], snap_ref[s][i]);
                            return false;
                        }}
                    }}
                }}
            }}
            return true;
        }}

        int main() {{
            Pool256 pool;
            g_pool = &pool;

            std::vector<CaseSpec> cases = {{
                // Positive & adversarial boundary CCT rows (18) — span ba_n_out in {{8, 32, 64}} & R in {{4, 8}}
                {{"B8_R16_UNIFORM",                8, 16, 16, {{0,2,4,6,8,10,12,14}}, {{2,2,2,2,2,2,2,2}}, {{1,0,1,0,1,0,1,0}}, false, 2, 2, false, false, false, false, -1, 8}},
                {{"B8_R15_ASYM_BOUNDARY",          2,  4, 15, {{0,2,4,6,7,9,11,13}},  {{2,2,2,1,2,2,2,2}}, {{1,1,0,1,1,0,1,1}}, false, 1, 2, false, false, false, false, -1, 8}},
                {{"B8_R12_GRP0_4_GRP1_8_R8_REQ",   2,  4, 12, {{0,1,2,3,4,6,8,10}},   {{1,1,1,1,2,2,2,2}}, {{1,0,1,0,1,1,0,1}}, false, 2, 2, false, false, false, false, -1, 8}},
                {{"B6_R6_6x1_ASYM_R4_2GRP",        2,  4,  6, {{0,1,2,3,4,5}},        {{1,1,1,1,1,1}},     {{1,0,1,0,1,1}},     false, 1, 2, false, false, false, false, -1, 4}},
                {{"B5_R8_5SEQ_FORCE_2GRP",         2,  4,  8, {{0,1,3,5,7}},          {{1,2,2,2,1}},       {{1,1,0,1,1}},       false, 2, 2, false, false, false, false, -1, 8}},
                {{"R9_CROSS8_NO_SPLIT",            2,  4,  9, {{0,1,3,5,7}},          {{1,2,2,2,2}},       {{1,1,1,1,1}},       false, 2, 2, false, false, false, false, -1, 8}},
                {{"R9_CROSS8_22221_4SEQ_CAP",      2,  4,  9, {{0,2,4,6,8}},          {{2,2,2,2,1}},       {{0,1,0,1,1}},       false, 1, 2, false, false, false, false, -1, 8}},
                {{"B8_R8_8x1_NODRAFT",             2,  4,  8, {{0,1,2,3,4,5,6,7}},    {{1,1,1,1,1,1,1,1}}, {{0,0,0,0,0,0,0,0}}, false, 2, 2, false, false, false, false, -1, 4}},
                {{"B4_R8_4x2",                     2,  4,  8, {{0,2,4,6}},            {{2,2,2,2}},         {{1,0,1,0}},         false, 0, 1, false, false, false, false, -1, 8}},
                {{"B4_R4_4x1",                     2,  4,  4, {{0,1,2,3}},            {{1,1,1,1}},         {{1,1,1,1}},         false, 1, 1, false, false, false, false, -1, 4}},
                {{"SINGLE_SEQ_R2",                 2,  4,  2, {{0}},                  {{2}},               {{1}},               false, 0, 1, false, false, false, false, -1, 4}},
                {{"SIX_SEQ_R10_MIXED_1_2",         2,  4, 10, {{0,2,3,5,6,8}},        {{2,1,2,1,2,2}},     {{1,0,1,1,0,1}},     false, 2, 2, false, false, false, false, -1, 8}},
                {{"EXTREME_ZERO_NEG_SCALE",        2,  4, 10, {{0,2,4,5,7,9}},        {{2,2,1,2,2,1}},     {{1,1,1,1,1,1}},     true,  1, 2, false, false, false, false, -1, 8}},
                {{"FULL_WIDTH_V32_K16",           16, 32, 12, {{0,2,4,6,8,10}},       {{2,2,2,2,2,2}},     {{0,1,0,1,0,1}},     false, 2, 2, false, false, false, false, -1, 8}},
                {{"OUT_OF_ORDER_SEQ_SLOTS",        2,  4,  9, {{5,0,7,2,4}},          {{2,2,2,2,1}},       {{1,1,1,1,1}},       false, 0, 0}},
                {{"D_PARITY_B8_MIXED_FLIP",        2,  4, 13, {{0,2,3,5,7,9,10,12}},  {{2,1,2,2,2,1,2,1}}, {{1,1,1,0,1,1,1,1}}, false, 2, 2, false, false, false, false, -1, 8, {{1,0,1,1,0,1,1,0}}, false}},
                {{"HIP_SEQS4_REUSE_R4",            2,  4,  4, {{0,1,2,3}},            {{1,1,1,1}},         {{1,0,1,1}},         false, 1, 1, false, false, false, false, -1, 4, {{}}, true}},
                {{"HIP_SEQS4_REUSE_R8_DPARITY",    2,  4,  7, {{0,2,3,5}},            {{2,1,2,2}},         {{1,1,1,1}},         false, 2, 1, false, false, false, false, -1, 8, {{1,1,0,1}}, true}},
                // Negative / malformed fail-closed CCT rows (13)
                {{"NEG_ROWS_1",                    2,  4,  1, {{0}},                  {{1}},               {{0}},               false, 0, -1}},
                {{"NEG_ROWS_17",                   2,  4, 17, {{0,2,4,6,8,10,12,14}}, {{2,2,2,2,2,2,2,2}}, {{0,0,0,0,0,0,0,0}}, false, 0, -1}},
                {{"NEG_NSEQ_0",                    2,  4,  4, {{0}},                  {{2}},               {{0}},               false, 0, -1, false, false, false, false, 0}},
                {{"NEG_NSEQ_9",                    2,  4,  8, {{0,1,2,3,4,5,6,7}},    {{1,1,1,1,1,1,1,1}}, {{0,0,0,0,0,0,0,0}}, false, 0, -1, false, false, false, false, 9}},
                {{"NEG_SEQ_ROWS_3",                2,  4,  3, {{0}},                  {{3}},               {{0}},               false, 0, -1}},
                {{"NEG_DUP_PAST_0_7",              2,  4, 16, {{0,2,4,6,8,10,12,14}}, {{2,2,2,2,2,2,2,2}}, {{0,0,0,0,0,0,0,0}}, false, 0, -1, false, false, true,  false}},
                {{"NEG_HOLE_COVERED",              2,  4,  4, {{0,3}},                {{2,2}},             {{0,0}},             false, 0, -1}},
                {{"NEG_OVERLAP_COVERED",           2,  4,  3, {{0,1}},                {{2,2}},             {{0,0}},             false, 0, -1}},
                {{"NEG_NULL_PAST",                 2,  4, 12, {{0,2,4,6,8,10}},       {{2,2,2,2,2,2}},     {{0,0,0,0,0,0}},     false, 0, -1, false, false, false, true}},
                {{"NEG_BAD_WQKV_SHAPE",            2,  4,  8, {{0,2,4,6}},            {{2,2,2,2}},         {{0,0,0,0}},         false, 0, -1, true,  false}},
                {{"NEG_BAD_BA_PAD",                2,  4,  8, {{0,2,4,6}},            {{2,2,2,2}},         {{0,0,0,0}},         false, 0, -1, false, true}},
                {{"NEG_D_PARITY_UNSORTED",         2,  4,  6, {{2,0,4}},              {{2,2,2}},           {{1,1,1}},           false, 0, -1, false, false, false, false, -1, 0, {{1,0,1}}, false}},
                {{"NEG_HIP_SEQS4_ROWS_9",          2,  4,  9, {{0,2,4,6}},            {{2,2,2,2}},         {{0,0,0,0}},         false, 0, -1, false, false, false, false, -1, 0, {{}}, true}},
            }};

            int passed = 0;
            for (size_t i = 0; i < cases.size(); ++i) {{
                if (!run_case(cases[i], 0x9E3779B97F4A7C15ULL + i * 1315423911ULL)) {{
                    return 1;
                }}
                ++passed;
            }}
            std::printf("LIVE_256T_CCT_OK %d/%zu\\n", passed, cases.size());
            return 0;
        }}
        """
    )

    with tempfile.TemporaryDirectory(prefix="r12c_live256_") as td:
        src_p = Path(td) / "live256.cpp"
        bin_p = Path(td) / "live256"
        src_p.write_text(harness_cpp, encoding="utf-8")

        # Try with ASan+UBSan first (required when supported on host)
        cmd = [
            "g++", "-std=c++20", "-O2", "-ffp-contract=off", "-pthread",
            "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
            "-D__HIP_DEVICE_COMPILE__=1", "-DSTRATA_USE_HIP=1", "-D__HIP_PLATFORM_AMD__=1",
            str(src_p), "-o", str(bin_p),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if comp.returncode != 0:
            return False, f"live 256T compile failed:\n{comp.stderr[:3000]}"

        run_env = os.environ.copy()
        run_env["ASAN_OPTIONS"] = "detect_leaks=0:abort_on_error=1:halt_on_error=1"
        run_env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
        res = subprocess.run([str(bin_p)], env=run_env, capture_output=True, text=True, timeout=60)
        if res.returncode != 0:
            return False, f"live 256T run failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
        return True, res.stdout.strip()


# ---------------------------------------------------------------------------
# Live gfx1030 ISA Compilation & Metadata Parser
# ---------------------------------------------------------------------------

def compile_gfx1030_asm(src_path: Path, extra_inc: Sequence[Path]) -> Tuple[Optional[str], str]:
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    if not Path(hipcc).exists():
        return None, "hipcc not found"
    with tempfile.TemporaryDirectory(prefix="r12c_isa_") as td:
        out_s = Path(td) / (src_path.stem + ".s")
        cmd = [
            hipcc, "-O3", "-std=c++20", "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP=1", "-D__HIP_PLATFORM_AMD__=1", "-D__HIP_ROCclr__=1",
            "-S", "--cuda-device-only",
            "-include", str(HIP_COMPAT / "cuda_runtime.h"),
            "-I", str(HIP_COMPAT),
            "-I", str(UP_ENG / "include"),
            "-I", str(UP_ENG / "src" / "poly"),
            "-I", str(REPO_ROOT / "features" / "core" / "include"),
            "-I", str(REPO_ROOT / "features" / "musa-compat" / "include"),
        ]
        for inc in extra_inc:
            cmd.extend(["-I", str(inc)])
        cmd.extend([str(src_path), "-o", str(out_s)])
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.returncode != 0 or not out_s.exists():
            return None, f"hipcc failed ({src_path.name}):\n{res.stderr[:3000]}"
        return out_s.read_text(encoding="utf-8", errors="replace"), ""


def parse_gfx1030_isa(asm_text: str) -> Dict[str, KernelIsaStats]:
    """Parse `.amdgpu_metadata` + per-kernel instruction counts from hipcc gfx1030 assembly."""
    meta_by_sym: Dict[str, Dict[str, int]] = {}
    m_yaml = re.search(r"\.amdgpu_metadata\s*(.*?)\.end_amdgpu_metadata", asm_text, re.DOTALL)
    if m_yaml:
        # Split per-kernel YAML items because .group_segment_fixed_size precedes .name in ROCm LLVM metadata.
        for blk in re.split(r"(?m)^\s*-\s+(?=\.)", m_yaml.group(1)):
            m_nm = re.search(r"(?m)^\s*\.name:\s*['\"]?([^'\"\s]+)['\"]?", blk)
            if not m_nm:
                continue
            cur_name = m_nm.group(1)
            entry = meta_by_sym.setdefault(cur_name, {})
            for key, field in (
                (".vgpr_count:", "vgpr"),
                (".sgpr_count:", "sgpr"),
                (".group_segment_fixed_size:", "lds"),
                (".private_segment_fixed_size:", "priv"),
                (".vgpr_spill_count:", "spill"),
            ):
                m_val = re.search(rf"{re.escape(key)}\s*(\d+)", blk)
                if m_val:
                    entry[field] = int(m_val.group(1))

    stats: Dict[str, KernelIsaStats] = {}
    sections = re.split(r"(?=^\s*\.globl\s+_Z)", asm_text, flags=re.M)
    for sec in sections:
        m_g = re.match(r"^\s*\.globl\s+(_Z\S+)", sec)
        if not m_g:
            continue
        sym = m_g.group(1)
        body = sec.split(".Lfunc_end")[0]
        md = meta_by_sym.get(sym, {})
        # Fallback: parse inline .amdhsa_* directives if metadata missing
        vgpr = md.get("vgpr", -1)
        sgpr = md.get("sgpr", -1)
        lds = md.get("lds", 0)
        priv = md.get("priv", 0)
        spill = md.get("spill", 0)
        if vgpr < 0:
            m_v = re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", sec)
            if m_v:
                vgpr = int(m_v.group(1))
        if sgpr < 0:
            m_s = re.search(r"\.amdhsa_next_free_sgpr\s+(\d+)", sec)
            if m_s:
                sgpr = int(m_s.group(1))
        if lds == 0:
            m_l = re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", sec)
            if m_l:
                lds = int(m_l.group(1))
        if priv == 0:
            m_p = re.search(r"\.amdhsa_private_segment_fixed_size\s+(\d+)", sec)
            if m_p:
                priv = int(m_p.group(1))

        stats[sym] = KernelIsaStats(
            name=sym,
            vgpr=vgpr,
            sgpr=sgpr,
            lds=lds,
            priv=priv,
            spill=spill,
            flat_all=len(re.findall(r"\bflat_(?:load|store|atomic)\w*", body)),
            flat_load_dwordx4=len(re.findall(r"\bflat_load_dwordx4\b", body)),
            global_load_dwordx4=len(re.findall(r"\bglobal_load_dwordx4\b", body)),
            v_dot4_u32_u8=len(re.findall(r"\bv_dot4c?_u32_u8\b", body)),
            ds_swizzle_b32=len(re.findall(r"\bds_swizzle_b32\b", body)),
            v_sqrt_f32=len(re.findall(r"\bv_sqrt_f32(?:_e32|_e64|_dpp|_sdwa)?\b", body)),
            v_rsq_f32=len(re.findall(r"\bv_rsq_f32(?:_e32|_e64|_dpp|_sdwa)?\b", body)),
            s_barrier=len(re.findall(r"\bs_barrier\b", body)),
        )
    return stats


# ---------------------------------------------------------------------------
# Clean Contract Fixtures for 16-Mutant Kill Matrix (self-verifying even in RED!)
# ---------------------------------------------------------------------------

def _build_clean_contract_fixtures() -> Dict[str, str]:
    repack_hpp = textwrap.dedent(
        """
        #pragma once
        #include <cstddef>
        #include <cstdint>
        struct ImmaCompactX { const uint32_t* x_u32; const float* x_scales; const uint32_t* x_sums; int n_in; int rows; };
        struct ImmaGrMatDesc { const void* base; size_t scales_off; size_t wsums_off; int n_in; int n_out; int n_out_padded; bool is_u4; float out_scale; bool is_u3; size_t smooth_off; };
        #if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        struct ImmaGdnSeqConv4 {
            int n_seq = 0;
            int first0 = 0, rows0 = 0, first1 = 0, rows1 = 0, first2 = 0, rows2 = 0, first3 = 0, rows3 = 0;
            float* past0 = nullptr; float* snap0 = nullptr;
            float* past1 = nullptr; float* snap1 = nullptr;
            float* past2 = nullptr; float* snap2 = nullptr;
            float* past3 = nullptr; float* snap3 = nullptr;
        };
        struct ImmaGdnSeqConv8 {
            int n_seq = 0;
            int first[8] = {};
            int rows[8] = {};
            float* past[8] = {};
            float* snap[8] = {};
        };
        bool imma_mixed2_u4u8_prequant_gdn_conv_seqs4(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
            const ImmaCompactX& cx, float* qkv_gate_out, const float* conv_w, const ImmaGdnSeqConv4& sc,
            float* qkv_out, const float* dt, const float* a, float* alpha_out, float* beta_out,
            int k_heads, int v_heads, void* stream);
        bool imma_mixed2_u4u8_prequant_gdn_conv_seqs8(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
            const ImmaCompactX& cx, float* qkv_gate_out, const float* conv_w, const ImmaGdnSeqConv8& sc,
            float* qkv_out, const float* dt, const float* a, float* alpha_out, float* beta_out,
            int k_heads, int v_heads, void* stream);
        #endif
        """
    )

    repack_hip = textwrap.dedent(
        """
        #if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        template <int R>
        __global__ void __launch_bounds__(256, 4)
        imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel(int nb_wqkv) { (void)nb_wqkv; }

        #if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        template <int R>
        __global__ void __launch_bounds__(256, 4)
        imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel(
            int nb_wqkv, const void* ba_base, const float* conv_w,
            float* qkv_out, float* beta_out, float* alpha_out) {
            const int blk = int(blockIdx.x);
            const int gy = int(blockIdx.y);
            if (blk == nb_wqkv) {
                (void)ba_base; (void)gy;
                beta_out[0] = 1.0f / (1.0f + expf(-0.0f));
                alpha_out[0] = expf(0.0f);
                return;
            }
            const float4 w4 = reinterpret_cast<const float4*>(conv_w)[blk];
            const float sum = w4.x + w4.y + w4.z + w4.w;
            qkv_out[0] = sum * (1.0f / (1.0f + expf(-sum)));
        }

        bool imma_mixed2_u4u8_prequant_gdn_conv_seqs8(
            const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba, const ImmaCompactX& cx,
            float* qkv_gate_out, const float* conv_w, const ImmaGdnSeqConv8& sc,
            float* qkv_out, const float* dt, const float* a, float* alpha_out, float* beta_out,
            int k_heads, int v_heads, void* stream) {
            const int rows = cx.rows;
            if (rows < 2 || rows > 16 || sc.n_seq < 1 || sc.n_seq > 8) return false;
            unsigned covered = 0u;
            float* seen_past[8] = {};
            for (int i = 0; i < sc.n_seq; ++i) {
                seen_past[i] = sc.past[i];
                covered |= 1u << unsigned(sc.first[i]);
            }
            if (covered != ((1u << unsigned(rows)) - 1u)) return false;
            int nb_wqkv = wqkv.n_out_padded >> 6;
            int n_groups = 2;
            imma_mixed2_u4u8_prequant_gdn_conv_seqs8_hip_kernel<8><<<dim3(unsigned(nb_wqkv + 1), unsigned(n_groups)), 256, 0, stream>>>(
                nb_wqkv, ba.base, conv_w, qkv_out, beta_out, alpha_out);
            (void)qkv_gate_out; (void)dt; (void)a; (void)k_heads; (void)v_heads; (void)seen_past;
            return true;
        }
        #endif

        bool imma_mixed2_u4u8_prequant_gdn_conv_seqs4(
            const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba, const ImmaCompactX& cx,
            float* qkv_gate_out, const float* conv_w, const ImmaGdnSeqConv4& sc,
            float* qkv_out, const float* dt, const float* a, float* alpha_out, float* beta_out,
            int k_heads, int v_heads, void* stream) {
        #if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            ImmaGdnSeqConv8 sc8{};
            return imma_mixed2_u4u8_prequant_gdn_conv_seqs8(
                wqkv, ba, cx, qkv_gate_out, conv_w, sc8, qkv_out, dt, a, alpha_out, beta_out, k_heads, v_heads, stream);
        #else
            int nb_wqkv = wqkv.n_out_padded >> 6;
            imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<8><<<unsigned(nb_wqkv), 256, 0, stream>>>(nb_wqkv);
            (void)ba; (void)cx; (void)qkv_gate_out; (void)conv_w; (void)sc; (void)qkv_out; (void)dt; (void)a; (void)alpha_out; (void)beta_out; (void)k_heads; (void)v_heads;
            return true;
        #endif
        }
        #endif
        """
    )

    gdn_hpp = textwrap.dedent(
        """
        #if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        void leap_q4_gdn_raw_fp16_state_only_seqs4(const SeqBatch& seqs);
        void leap_q4_gdn_raw_fp16_state_only_seqs8(const SeqBatch& seqs);
        #endif
        """
    )

    gdn_hip = textwrap.dedent(
        """
        __device__ __forceinline__ float dev_sigmoid(float x) {
        #if defined(__MUSA_BUILD__)
            return herd::musa_math::sigmoidf_fast(x);
        #else
            return 1.0f / (1.0f + expf(-x));
        #endif
        }

        #if defined(__MUSA_BUILD__) || defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        template <bool WRITE_Q8 = true, bool WRITE_PH128 = false, bool INLINE_L2_QK = false, bool ZERO_SHFL = false, bool INT8_STATE = false>
        __global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel(int x) {
            leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, false>(x);
        }

        void leap_q4_gdn_raw_fp16_state_only_seqs8(const SeqBatch& seqs, void* out_xq, int v_heads, void* st) {
            require_arg(v_heads > 0 && seqs.n <= 8, "seqs8");
            const SeqBatch8 seqs8 = pack_seq_batch8(seqs);
            if (out_xq != nullptr) {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true, false, true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(0);
            } else {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, false, true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(0);
            }
            (void)seqs8;
        }
        #endif
        """
    )

    seams_gm = textwrap.dedent(
        """
        static inline bool rocm_gdn_fuse_conv_seqs8_enabled() noexcept {
            static const bool enabled = []() noexcept -> bool {
                const char* v = std::getenv("HERD_ROCM_GDN_FUSE_CONV_SEQS8");
                if (!v || v[0] == '\\0' || (v[0] == '1' && v[1] == '\\0')) return true;
                if (v[0] == '0' && v[1] == '\\0') return false;
                std::fprintf(stderr, "invalid HERD_ROCM_GDN_FUSE_CONV_SEQS8='%s'\\n", v);
                std::abort();
            }();
            return enabled;
        }

        extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_seqs8(
            int rows, int n_seq) noexcept {
        #if defined(STRATA_USE_HIP)
            if (!imma_repack_active()) return false;
        #endif
            if (!rocm_gdn_fuse_conv_seqs8_enabled()) return false;
            if (rows < 2 || rows > 16 || n_seq < 1 || n_seq > 8) return false;
            return gm::imma_mixed2_u4u8_prequant_gdn_conv_seqs8();
        }
        """
    )

    seams_q4 = textwrap.dedent(
        """
        #if defined(STRATA_USE_HIP)
        extern "C" __attribute__((weak)) bool herd_imma_gdn_mixed2_conv_gates_seqs8(int rows, int n_seq) noexcept;
        #endif
        void gdn(int n) {
            const int cap = strata::poly::SeqStates::kMax; (void)cap;
        #if defined(STRATA_USE_HIP)
            if (n >= 2 && n <= 16) {
                if (conv.n >= 1 && conv.n <= 8) {
                    if (herd_imma_gdn_mixed2_conv_gates_seqs8(n, conv.n)) {
                        leap_q4_gdn_raw_fp16_state_only_seqs8();
                        return;
                    }
                }
            }
        #endif
        #if defined(__MUSA_BUILD__)
            leap_q4_gdn_raw_fp16_state_only_seqs4_dparity();
        #endif
            leap_q4_gdn_raw_fp16_decode_fused();
            leap_q4_gdn_raw_fp16_step_seqs_fused();
            leap_gdn_raw_fp16_step();
            leap_gdn_raw_fp16_step();
            leap_gdn_raw_fp16_step();
            leap_gdn_raw_fp16_to_fp32();
            leap_gdn_fp32_to_raw_fp16();
        }
        """
    )

    return {
        "repack_hpp": repack_hpp,
        "repack_hip": repack_hip,
        "gdn_hpp": gdn_hpp,
        "gdn_hip": gdn_hip,
        "seams_gm": seams_gm,
        "seams_q4": seams_q4,
    }


def _audit_all_static(fx: Dict[str, str]) -> List[Finding]:
    return (
        audit_r1_api_and_env(fx["repack_hpp"], fx["gdn_hpp"], fx["seams_gm"])
        + audit_r2_repack_kernel_and_grouping(fx["repack_hip"])
        + audit_r3_gdn_leap_and_seams_qwen4(fx["gdn_hip"], fx["seams_q4"])
    )


# ---------------------------------------------------------------------------
# Unittest Suite (6 Ordered Tests Covering All 2^N Meaningful Subsets)
# ---------------------------------------------------------------------------

class TestWaveR12cGdnO07Seqs8Adversarial(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repack_hpp = SRC_REPACK_HPP.read_text(encoding="utf-8")
        cls.repack_hip = SRC_REPACK_HIP.read_text(encoding="utf-8")
        cls.seams_gm = SRC_SEAMS_GM.read_text(encoding="utf-8")
        cls.gdn_hpp = SRC_GDN_HPP.read_text(encoding="utf-8")
        cls.gdn_hip = SRC_GDN_HIP.read_text(encoding="utf-8")
        cls.seams_q4 = SRC_SEAMS_Q4.read_text(encoding="utf-8")

    # Subset {R1}: API declarations, 4-mode preprocessing, live g++ fail-closed env probe
    def test_01_r1_api_structs_and_live_env_failclosed(self) -> None:
        findings = audit_r1_api_and_env(self.repack_hpp, self.gdn_hpp, self.seams_gm)
        self.assertEqual(
            findings,
            [],
            "R1 static contract failures:\n" + "\n".join(f"  - [{f.rule}] {f.detail}" for f in findings),
        )
        env_errs = run_live_env_probe(self.seams_gm)
        self.assertEqual(env_errs, [], "R1 live g++ env probe failures:\n" + "\n".join(env_errs))

    # Subset {R1, R2}: sequence-boundary 2D grouping, dedicated tail CTA, MUSA preservation, 0-rcpf redline
    def test_02_r2_seq_boundary_2d_grouping_and_tail_cta_kernel(self) -> None:
        findings = audit_r2_repack_kernel_and_grouping(self.repack_hip)
        self.assertEqual(
            findings,
            [],
            "R2 kernel/grouping contract failures:\n" + "\n".join(f"  - [{f.rule}] {f.detail}" for f in findings),
        )

    # Subset {R1, R3}: gdn_leap seqs8 INLINE_L2_QK & state_only_seqs8 + seams_qwen4 wiring & R1B/R5B guards
    def test_03_r3_gdn_leap_seqs8_inline_l2_and_seams_qwen4(self) -> None:
        findings = audit_r3_gdn_leap_and_seams_qwen4(self.gdn_hip, self.seams_q4)
        self.assertEqual(
            findings,
            [],
            "R3 gdn_leap/seams_qwen4 contract failures:\n"
            + "\n".join(f"  - [{f.rule}] {f.detail}" for f in findings),
        )

    # Interaction Subset {R1, R2, R4}: LIVE C++20 256-thread ASan+UBSan execution of real kernel + host across 23 CCT rows
    def test_04_r4_live_256t_kernel_and_host_cct_matrix(self) -> None:
        ok, msg = run_live_256t_kernel_cct(self.repack_hpp, self.repack_hip)
        self.assertTrue(ok, f"R4 live 256T ASan+UBSan CCT failed:\n{msg}")
        self.assertIn("LIVE_256T_CCT_OK", msg)

    # Subset {R2, R3, R5}: LIVE gfx1030 ISA gates on BOTH imma_repack.hip AND gdn_leap.hip
    def test_05_r5_live_gfx1030_isa_gates(self) -> None:
        # 1. imma_repack.hip: seqs8_hip_kernel<4> and <8> must crush 79-VGPR cliff -> <= 64!
        asm_rep, err_rep = compile_gfx1030_asm(SRC_REPACK_HIP, [GM_SRC])
        self.assertIsNotNone(asm_rep, f"imma_repack.hip gfx1030 compile failed:\n{err_rep}")
        st_rep = parse_gfx1030_isa(asm_rep or "")

        rep_fails: List[str] = []
        for r_val in (4, 8):
            matches = [
                st for nm, st in st_rep.items()
                if KERNEL_SEQS8_HIP in nm and f"ILi{r_val}EE" in nm
            ]
            if not matches:
                rep_fails.append(f"missing {KERNEL_SEQS8_HIP}<{r_val}> in gfx1030 assembly")
                continue
            st = matches[0]
            if st.vgpr <= 0 or st.vgpr > 64:
                rep_fails.append(f"{KERNEL_SEQS8_HIP}<{r_val}>: vgpr={st.vgpr} > 64 (VGPR cliff!)")
            if st.spill != 0:
                rep_fails.append(f"{KERNEL_SEQS8_HIP}<{r_val}>: spill={st.spill} != 0")
            if st.priv != 0:
                rep_fails.append(f"{KERNEL_SEQS8_HIP}<{r_val}>: priv={st.priv} != 0")
            if st.flat_load_dwordx4 != 0 or st.flat_all != 0:
                rep_fails.append(
                    f"{KERNEL_SEQS8_HIP}<{r_val}>: flat_load_dwordx4={st.flat_load_dwordx4} flat_all={st.flat_all} != 0"
                )
            # Wave R17-C + R19-B2a2: HIP R==4 uses 1-pass 8 KiB LDS, R==8 uses 1-pass 16 KiB LDS (0 swap-barriers, 4 CTA/CU).
            max_lds = 8192 if r_val == 4 else 16384
            if st.lds > max_lds:
                rep_fails.append(f"{KERNEL_SEQS8_HIP}<{r_val}>: lds={st.lds} > {max_lds}")
            if st.global_load_dwordx4 < 1:
                rep_fails.append(f"{KERNEL_SEQS8_HIP}<{r_val}>: global_load_dwordx4={st.global_load_dwordx4} < 1")
            if st.v_dot4_u32_u8 < 1:
                rep_fails.append(f"{KERNEL_SEQS8_HIP}<{r_val}>: v_dot4_u32_u8={st.v_dot4_u32_u8} < 1")
            if st.ds_swizzle_b32 < 4:
                rep_fails.append(f"{KERNEL_SEQS8_HIP}<{r_val}>: ds_swizzle_b32={st.ds_swizzle_b32} < 4")

        self.assertEqual(rep_fails, [], "imma_repack.hip gfx1030 ISA failures:\n" + "\n".join(rep_fails))

        # 2. gdn_leap.hip: seqs8_musa_kernel<false, true> (and <true, true>) <= 64 VGPR, 0 spill, 0 sqrtf
        asm_gdn, err_gdn = compile_gfx1030_asm(
            SRC_GDN_HIP,
            [LQ_INC, REPO_ROOT / "features" / "kv-runtime" / "include"],
        )
        self.assertIsNotNone(asm_gdn, f"gdn_leap.hip gfx1030 compile failed:\n{err_gdn}")
        st_gdn = parse_gfx1030_isa(asm_gdn or "")

        gdn_fails: List[str] = []
        for wq8, tag in ((0, "ILb0ELb0ELb1ELb0ELb0EE"), (1, "ILb1ELb0ELb1ELb0ELb0EE")):
            matches = [
                st for nm, st in st_gdn.items()
                if GDN_KERNEL_SEQS8 in nm and tag in nm
            ]
            if not matches:
                gdn_fails.append(f"missing {GDN_KERNEL_SEQS8}<{bool(wq8)}, true> ({tag}) in gfx1030 assembly")
                continue
            st = matches[0]
            if st.vgpr <= 0 or st.vgpr > 64:
                gdn_fails.append(f"{GDN_KERNEL_SEQS8}<{wq8},1>: vgpr={st.vgpr} > 64")
            if st.spill != 0:
                gdn_fails.append(f"{GDN_KERNEL_SEQS8}<{wq8},1>: spill={st.spill} != 0")
            if st.priv != 0:
                gdn_fails.append(f"{GDN_KERNEL_SEQS8}<{wq8},1>: priv={st.priv} != 0")
            if st.flat_all != 0:
                gdn_fails.append(f"{GDN_KERNEL_SEQS8}<{wq8},1>: flat_all={st.flat_all} != 0")
            if st.lds > 2304:
                gdn_fails.append(f"{GDN_KERNEL_SEQS8}<{wq8},1>: lds={st.lds} > 2304")
            if st.v_sqrt_f32 != 0:
                gdn_fails.append(f"{GDN_KERNEL_SEQS8}<{wq8},1>: v_sqrt_f32={st.v_sqrt_f32} != 0 (EXACT_SQRT leaked!)")
            if st.v_rsq_f32 < 3:
                gdn_fails.append(f"{GDN_KERNEL_SEQS8}<{wq8},1>: v_rsq_f32={st.v_rsq_f32} < 3 (expected Q+K inline L2 + RMSNorm)")

        self.assertEqual(gdn_fails, [], "gdn_leap.hip gfx1030 ISA failures:\n" + "\n".join(gdn_fails))

    # Subset {R6}: 17-mutant adversarial kill matrix (14 static + 3 live 256T runtime mutants)
    def test_06_r6_adversarial_17_mutant_kill_matrix(self) -> None:
        clean = _build_clean_contract_fixtures()
        base_findings = _audit_all_static(clean)
        self.assertEqual(
            base_findings,
            [],
            "Clean contract fixture had false positives:\n"
            + "\n".join(f"  - [{f.rule}] {f.detail}" for f in base_findings),
        )

        # Table-driven 14 static mutants: (name, key, pattern, replacement)
        static_mutants: List[Tuple[str, str, str, str]] = [
            ("M01_ENV_NO_ABORT", "seams_gm", r"std::abort\(\);", "return true;"),
            ("M02_SEQS8_MISSING_DECL", "repack_hpp", r"bool imma_mixed2_u4u8_prequant_gdn_conv_seqs8\([^;]+\);", ""),
            ("M03_STATE_ONLY_SEQS8_MISSING", "gdn_hpp", r"void leap_q4_gdn_raw_fp16_state_only_seqs8\([^;]+\);", ""),
            ("M04_KERNEL_LEAKS_BA_INTO_WQKV", "repack_hip", r"const float sum =", "unsigned int ba0 = 0u; (void)ba0; const float sum ="),
            ("M05_KERNEL_MISSING_TAIL_CTA", "repack_hip", r"nb_wqkv\s*\+\s*1", "nb_wqkv"),
            ("M06_KERNEL_USES_RCPF_SIGMOID", "repack_hip", r"1\.0f / \(1\.0f \+ expf\(-sum\)\)", "__builtin_amdgcn_rcpf(1.0f + expf(-sum))"),
            ("M07_KERNEL_SCALAR_CONV_W", "repack_hip", r"const float4 w4 = reinterpret_cast<const float4\*>\(conv_w\)\[blk\];", "float4 w4{conv_w[0], conv_w[1], conv_w[2], conv_w[3]};"),
            ("M08_HOST_MISSES_DUP_PAST_CHECK", "repack_hip", r"float\* seen_past\[8\] = \{\};", "/* no dedup */"),
            ("M09_HOST_CAPS_ROWS_AT_8", "repack_hip", r"rows > 16", "rows > 8"),
            ("M10_GDN_SEQS8_CAPS_NSEQ_AT_4", "gdn_hip", r"seqs\.n <= 8", "seqs.n <= 4"),
            ("M11_GDN_SEQS8_EXACT_SQRT_TRUE", "gdn_hip", r"<INLINE_L2_QK, WRITE_Q8, false>", "<INLINE_L2_QK, WRITE_Q8, true>"),
            ("M12_SEAMS_Q4_LEAKS_MUSA_SYM", "seams_q4", r"leap_q4_gdn_raw_fp16_state_only_seqs8\(\);", "leap_q4_gdn_raw_fp16_state_only_seqs8(); leap_gdn_raw_fp16_prewarm_barrier();"),
            ("M13_SEAMS_Q4_NO_SEQS8_WIRING", "seams_q4", r"herd_imma_gdn_mixed2_conv_gates_seqs8\(n, conv\.n\)", "false"),
            ("M14_MUSA_SEQS4_BROKEN", "repack_hip", r"imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<8><<<unsigned\(nb_wqkv\)", "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<8><<<unsigned(nb_wqkv + 1)"),
        ]

        survivors: List[str] = []
        for mname, key, pat, repl in static_mutants:
            mutated = dict(clean)
            new_txt, n_sub = re.subn(pat, repl, mutated[key], count=1)
            self.assertEqual(n_sub, 1, f"Mutant {mname} pattern failed to apply to fixture[{key}]")
            mutated[key] = new_txt
            m_findings = _audit_all_static(mutated)
            if not m_findings:
                survivors.append(mname)

        self.assertEqual(survivors, [], f"Static mutant(s) survived: {survivors}")

        # 3 LIVE 256-thread runtime mutants (MUST compile cleanly and be killed at RUNTIME by 0-ULP/contract checks!)
        snips, sn_errs = _extract_repack_live_snippets(self.repack_hpp, self.repack_hip)
        if not sn_errs and snips:
            rt_bad: List[str] = []
            for rt_mut, exp_tokens in (
                ("M15_LIVE_256T_SPLIT_ROW8_TEAR", ("FAIL[B8_R15_ASYM_BOUNDARY]", "runtime error:", "AddressSanitizer")),
                ("M16_LIVE_256T_GLOBAL_ROW_IN_SV", ("FAIL[B8_R16_UNIFORM]", "runtime error:", "AddressSanitizer")),
                ("M17_LIVE_256T_R_FROM_GRP0_ONLY", ("FAIL[B8_R12_GRP0_4_GRP1_8_R8_REQ]", "index 4 out of bounds", "runtime error:", "AddressSanitizer")),
            ):
                ok_m, msg_m = run_live_256t_kernel_cct(self.repack_hpp, self.repack_hip, runtime_mutant=rt_mut)
                if ok_m:
                    rt_bad.append(f"{rt_mut}: SURVIVED (passed unexpectedly!)")
                elif "compile failed" in msg_m or "MUTANT_BIND_FAILED" in msg_m:
                    rt_bad.append(f"{rt_mut}: INVALID KILL (compile/bind error instead of runtime detection): {msg_m[:300]}")
                elif "live 256T run failed" not in msg_m or not any(tok in msg_m for tok in exp_tokens):
                    rt_bad.append(f"{rt_mut}: expected runtime kill matching {exp_tokens}, got: {msg_m[:300]}")
            self.assertEqual(rt_bad, [], "Live 256T runtime mutant kill check failed:\n" + "\n".join(rt_bad))


if __name__ == "__main__":
    unittest.main()
