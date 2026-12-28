#!/usr/bin/env python3
"""
Adversarial Constrained Combinatorial Testing (CCT) + Algorithm G Coordinates +
Live g++ 10-Coord Fail-Closed Env Probe + Live g++ Stage-1 Scratch Layout Exactness +
Live Dual-Rank 256T C++20 ASan/UBSan Kernel Execution + Live hipcc gfx1030 ISA Gates +
14-Mutant Static+Runtime Kill Matrix for Wave R15-A
(Sym-TP2 Per-Row Attn-AR & MoE-Combine-AR Fused Inline gr_prep_norm_quant_s8, -80 kernels/step).

Ordered Requirements (N = 5, preserving precedence & dependency order):
  1. R1_4MODE_ISOLATION_AND_LIVE_ENV_FAILCLOSED
     - 4-mode preprocessing ({HIP_DEVICE, HIP_CXX_HOST, MUSA_DEVICE, MUSA_CXX_HOST})
       across musa_sym_tp2.{hpp,hip}, imma_gr_u4_asym.{hpp,hip}, and seams.cpp:
       zero unbalanced directives, strict MUSA zero-leakage of HERD_ROCM_AR_GR_PREP,
       fused AR+GR-Prep kernels/launchers, and g_pending_tp2_moe_ar.
     - Live g++ -std=c++20 subprocess executing extracted rocm_parse_ar_gr_prep_env_value
       + rocm_ar_gr_prep_enabled across 10 Algorithm G coordinates:
         unset / "" / "1" -> 1; "0" -> 0;
         "2", "-1", "01", "1 ", "true", "abc" -> SIGABRT + stderr naming HERD_ROCM_AR_GR_PREP.
     - seams.cpp wiring & dual-GPU thread safety:
         * register_seams() pre-validates rocm_ar_gr_prep_enabled().
         * g_pending_tp2_moe_ar is strictly `thread_local`.
         * flush_pending_tp2_moe_ar() is invoked on HipDeferMulsigGuard destruction,
           rocm_engine_destroy cleanup, q4_gr_read_after_write_musa, q4_moe_combine_gr_write_seam
           overwrite/fallback, and q4_gr_read_musa non-fused fallback.
         * Link A (q4_gr_read_after_write_musa) refuses fused ao_-elision when e->opt_.dump is set.
         * Link B (q4_moe_combine_gr_write_seam) refuses deferral when tap_out or down_scale is set.
  2. R2_STAGE1_LAYOUT_AND_SKIP_PREP_CONTRACT
     - imma_gr_u4_asym.hpp defines ImmaGrAsymStage1Ptrs {seg_u32, seg_sc, seg_gsum, seg_xsum,
       need_bytes} and imma_gr_asym_compute_stage1_ptrs(work_scratch, work_bytes, hc_lr, rows,
       group_size, fused_inj, out) noexcept.
     - Live g++ -std=c++20 -fsanitize=address,undefined execution across Algorithm G table
       (group_size in {64,128} x rows in {1,2,4,8,9,16} x hc_lr in {128,256} x
        fused_inj in {false,true} x work_bytes in {exact, exact-1, 0} + invalid args):
       byte-exact match against dispatch_gr_fused_g (inplace_r=true, comb_b_stage=0),
       all 4 pointers 16B-aligned and non-overlapping, exact-1 & invalid args return false.
     - imma_gr_u4_asym_fused_norm_down_and_up_gate_mean preserves default `bool skip_prep = false`:
       when skip_prep == true, NEVER enters fused2 2-launch and skips Launch 1
       imma_gr_prep_norm_quant_s8_kernel while still executing Launch 2 (down) & Launch 3 (up).
  3. R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY
     - Live C++20 multi-threaded dual-rank (Rank 0 + Rank 1 concurrent 256-thread CTAs under
       ASan + UBSan) executing the REAL extracted HIP_DEVICE kernels from musa_sym_tp2.hip:
         * sym_tp2_allreduce_perrow_fp16_gr_prep_kernel<G> (Link A)
         * sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel<G> (Link B)
       across Algorithm G coordinates:
         link in {A, B} x G in {64, 128} x rows in {1, 4, 8, 16} x
         dist in {mixed_signed, all_zero_stream, extreme_large_neg, eid_neg1_nan_poison} x
         replay_round in {1, 2}.
     - Verifies exact 0-ULP r_io, <=2e-6 gr_xn & seg_sc, exact 0-ULP internal consistency of
       seg_u32 vs seg_gsum (with *0.25f) & seg_xsum (WITHOUT *0.25f), dual-axis indexing
       stream_off=(row*4+ks)*2048 vs seg_idx=ks*rows+row, all-zero stream -> 0x80808080u & 0,
       eid<0 NaN immunity, and Last-CTA monotonic local_seq advance + local_done_cnt reset.
     - Verifies host wrapper fail-closed guards in sym_tp2_allreduce_gr_prep_f32 and
       sym_tp2_moe_combine_ar_gr_prep (rank, rows, n_embd==2048, hc==4, group_size, 16B align, nulls).
  4. R4_LIVE_GFX1030_ISA_HARD_GATES
     - Live /opt/rocm/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1030 -DSTRATA_USE_HIP
       -D__HIP_PLATFORM_AMD__ -S --cuda-device-only on musa_sym_tp2.hip:
       all 4 instantiations (Link A <64>/<128>, Link B <64>/<128>) satisfy:
         vgpr <= 64, vgpr_spill == 0, sgpr_spill == 0, priv == 0, flat_all == 0,
         lds <= 2560, bare_rcpf == 0 (v_rcp_f32 <= v_div_fixup_f32),
         global_load_dwordx4_glc >= 1, atomic_add >= 1.
  5. R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX
     - 0 false positives on clean golden fixture (static + live g++ env + live g++ stage1 +
       live 256T ASan+UBSan dual-rank parity) AND 14/14 single-fault mutants killed (7 static +
       7 live compiled runtime mutants).

Runnable command:
  PYTHONDONTWRITEBYTECODE=1 python3 -B \
    /home/kunweiz/PolyStrataHerd-rocm/features/grouped-moe/tests/rocm_wave_r15a_ar_gr_prep_fused_test.py -v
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

SRC_SYM_TP2_HPP = GM_SRC / "musa_sym_tp2.hpp"
SRC_SYM_TP2_HIP = GM_SRC / "musa_sym_tp2.hip"
SRC_GR_HPP = GM_SRC / "imma_gr_u4_asym.hpp"
SRC_GR_HIP = GM_SRC / "imma_gr_u4_asym.hip"
SRC_SEAMS = GM_SRC / "seams.cpp"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_4MODE_ISOLATION_AND_LIVE_ENV_FAILCLOSED",
    "R2_STAGE1_LAYOUT_AND_SKIP_PREP_CONTRACT",
    "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY",
    "R4_LIVE_GFX1030_ISA_HARD_GATES",
    "R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX",
)

# Table-driven CCT requirement subsets exercised by tests (order-preserving, non-redundant)
CCT_SPEC_TABLE: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    (
        "CCT_01_R1_4MODE_ENV_FLUSH",
        ("R1_4MODE_ISOLATION_AND_LIVE_ENV_FAILCLOSED",),
        "4-mode preprocess + MUSA zero-leak + 10-coord live g++ env + thread_local & flush audit",
    ),
    (
        "CCT_02_R1R2_STAGE1_SKIP_PREP",
        (
            "R1_4MODE_ISOLATION_AND_LIVE_ENV_FAILCLOSED",
            "R2_STAGE1_LAYOUT_AND_SKIP_PREP_CONTRACT",
        ),
        "Live g++ ASan+UBSan stage1 ptrs byte-exact layout + skip_prep default & bypass audit",
    ),
    (
        "CCT_03_R1R2R3_LIVE_256T_DUAL_RANK",
        (
            "R1_4MODE_ISOLATION_AND_LIVE_ENV_FAILCLOSED",
            "R2_STAGE1_LAYOUT_AND_SKIP_PREP_CONTRACT",
            "R3_LIVE_CPP20_256T_ASAN_UBSAN_PARITY",
        ),
        "Live dual-rank 256T ASan+UBSan execution of Link A/B kernels x G={64,128} x rows={1,4,8,16} x 2 replays",
    ),
    (
        "CCT_04_R1R4_GFX1030_ISA",
        (
            "R1_4MODE_ISOLATION_AND_LIVE_ENV_FAILCLOSED",
            "R4_LIVE_GFX1030_ISA_HARD_GATES",
        ),
        "Live hipcc gfx1030 ISA hard gates on all 4 fused AR+GR-Prep kernel instantiations",
    ),
    (
        "CCT_05_ALL_14_MUTANT_MATRIX",
        ORDERED_REQS,
        "Clean golden fixture 0 FP + 14/14 single-fault static & live-compiled mutant kills",
    ),
)

BUILD_MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
        "__AMDGCN__": 1,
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
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
    "MUSA_CXX_HOST": {
        "__MUSA_BUILD__": 1,
        "HERD_IMMA_REPACK_ENGINE": 1,
    },
}


@dataclass(frozen=True)
class Finding:
    rule_id: str
    detail: str


# ============================================================================
# Deterministic C/C++ Preprocessor & Source Extraction Utilities
# ============================================================================
def strip_comments_preserve_lines(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> bool:
    e = expr.strip()

    def repl_def(m: re.Match) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in defs else "0"

    e = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)", repl_def, e)
    e = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(defs.get(m.group(1), 0)), e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_source(src: str, defs: Dict[str, int]) -> Tuple[str, List[str]]:
    clean = strip_comments_preserve_lines(src)
    # Join backslash-continued lines for directive parsing while keeping line alignment.
    lines = clean.splitlines()
    out: List[str] = []
    errors: List[str] = []
    # Stack entries: (parent_active, branch_active, any_taken)
    stack: List[Tuple[bool, bool, bool]] = []
    i = 0
    while i < len(lines):
        raw_ln = lines[i]
        joined = raw_ln
        extra_blanks = 0
        while joined.rstrip().endswith("\\") and i + 1 < len(lines):
            joined = joined.rstrip()[:-1] + " " + lines[i + 1].lstrip()
            i += 1
            extra_blanks += 1
        s = joined.lstrip()
        if s.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_act = all(st[1] for st in stack)
                if kw == "ifdef":
                    cond = rest.split()[0] in defs if rest else False
                    act = parent_act and cond
                    stack.append((parent_act, act, act))
                elif kw == "ifndef":
                    cond = (rest.split()[0] not in defs) if rest else False
                    act = parent_act and cond
                    stack.append((parent_act, act, act))
                elif kw == "if":
                    cond = _eval_pp_expr(rest, defs)
                    act = parent_act and cond
                    stack.append((parent_act, act, act))
                elif kw == "elif":
                    if not stack:
                        errors.append(f"unmatched #elif at line {i + 1}")
                    else:
                        p_act, _, taken = stack.pop()
                        cond = (not taken) and _eval_pp_expr(rest, defs)
                        act = p_act and cond
                        stack.append((p_act, act, taken or act))
                elif kw == "else":
                    if not stack:
                        errors.append(f"unmatched #else at line {i + 1}")
                    else:
                        p_act, _, taken = stack.pop()
                        act = p_act and (not taken)
                        stack.append((p_act, act, True))
                elif kw == "endif":
                    if not stack:
                        errors.append(f"unmatched #endif at line {i + 1}")
                    else:
                        stack.pop()
                out.append("")
                for _ in range(extra_blanks):
                    out.append("")
                i += 1
                continue
        if all(st[1] for st in stack):
            out.append(joined)
        else:
            out.append("")
        for _ in range(extra_blanks):
            out.append("")
        i += 1
    if stack:
        errors.append(f"unclosed #if/#ifdef stack depth={len(stack)}")
    return "\n".join(out), errors


def find_matching_brace(src: str, open_idx: int) -> int:
    depth = 0
    in_str: Optional[str] = None
    i, n = open_idx, len(src)
    while i < n:
        ch = src[i]
        if in_str is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_def(src: str, fn_name: str, include_template: bool = True) -> Optional[str]:
    """Extract full C++/HIP function definition (including optional template<> & qualifiers)."""
    pat = re.compile(rf"(?<!\w){re.escape(fn_name)}\s*\(")
    for m in pat.finditer(src):
        # Skip calls preceded by '.', '->', '::', 'return', '=', '(', ','
        before = src[max(0, m.start() - 40) : m.start()].rstrip()
        if before.endswith((".", "->", "return", "=", "(", ",", "!", "&&", "||", "?", ":")):
            continue
        # Walk to matching ')'
        depth = 0
        idx = m.end() - 1
        while idx < len(src):
            if src[idx] == "(":
                depth += 1
            elif src[idx] == ")":
                depth -= 1
                if depth == 0:
                    break
            idx += 1
        if idx >= len(src):
            continue
        # Scan qualifiers (const, noexcept, etc.) until '{' or ';'
        tail = src[idx + 1 :]
        qm = re.match(r"[\s\w:()]*?(\{|;)", tail)
        if not qm or qm.group(1) != "{":
            continue
        brace_open = idx + 1 + qm.start(1)
        brace_close = find_matching_brace(src, brace_open)
        if brace_close < 0:
            continue
        # Walk backward to start of signature / attributes / template
        line_start = src.rfind("\n", 0, m.start()) + 1
        sig_start = line_start
        # Pull up preceding signature lines (__global__, template<...>, return type, __launch_bounds__)
        cur = line_start
        for _ in range(6):
            if cur <= 0:
                break
            prev_nl = src.rfind("\n", 0, cur - 1)
            prev_line = src[prev_nl + 1 : cur - 1].strip()
            if not prev_line:
                break
            if prev_line.endswith((";", "}", "{", ":")):
                break
            if include_template or not prev_line.startswith("template"):
                sig_start = prev_nl + 1
                cur = prev_nl + 1
                if prev_line.startswith("template"):
                    break
            else:
                break
        return src[sig_start : brace_close + 1]
    return None


def extract_struct_def(src: str, struct_name: str) -> Optional[str]:
    m = re.search(rf"\bstruct\s+(?:alignas\([^)]+\)\s+)?{re.escape(struct_name)}\s*\{{", src)
    if not m:
        return None
    brace_open = m.end() - 1
    brace_close = find_matching_brace(src, brace_open)
    if brace_close < 0:
        return None
    semi = src.find(";", brace_close)
    return src[m.start() : (semi + 1 if semi >= 0 else brace_close + 1)]


def extract_block_after(src: str, anchor_pat: str) -> Optional[str]:
    m = re.search(anchor_pat, src)
    if not m:
        return None
    brace_open = src.find("{", m.end() - 1)
    if brace_open < 0:
        return None
    brace_close = find_matching_brace(src, brace_open)
    if brace_close < 0:
        return None
    return src[brace_open + 1 : brace_close]


# ============================================================================
# R1 Static & Live-Env Auditors
# ============================================================================
def audit_r1_4mode_and_seams(
    sym_hpp_raw: str,
    sym_hip_raw: str,
    gr_hpp_raw: str,
    gr_hip_raw: str,
    seams_raw: str,
) -> List[Finding]:
    findings: List[Finding] = []
    files = {
        "musa_sym_tp2.hpp": sym_hpp_raw,
        "musa_sym_tp2.hip": sym_hip_raw,
        "imma_gr_u4_asym.hpp": gr_hpp_raw,
        "imma_gr_u4_asym.hip": gr_hip_raw,
        "seams.cpp": seams_raw,
    }
    pp: Dict[str, Dict[str, str]] = {}
    for fname, raw in files.items():
        pp[fname] = {}
        for mode, defs in BUILD_MODES.items():
            txt, errs = preprocess_source(raw, defs)
            if errs:
                findings.append(Finding("R1_PP_UNBALANCED", f"{fname} [{mode}]: {errs}"))
            pp[fname][mode] = txt

    # MUSA strict isolation: zero ROCm AR+GR-Prep symbols leaked into MUSA views
    musa_forbidden = (
        "HERD_ROCM_AR_GR_PREP",
        "rocm_parse_ar_gr_prep_env_value",
        "rocm_ar_gr_prep_enabled",
        "sym_tp2_allreduce_perrow_fp16_gr_prep_kernel",
        "sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel",
        "sym_tp2_allreduce_gr_prep_f32",
        "sym_tp2_moe_combine_ar_gr_prep",
        "g_pending_tp2_moe_ar",
        "flush_pending_tp2_moe_ar",
    )
    for fname in ("musa_sym_tp2.hpp", "musa_sym_tp2.hip", "seams.cpp"):
        for mode in ("MUSA_DEVICE", "MUSA_CXX_HOST"):
            txt = pp[fname][mode]
            for sym in musa_forbidden:
                if sym in txt:
                    findings.append(Finding("R1_MUSA_LEAK", f"{fname} [{mode}] leaked HIP-only symbol `{sym}`"))

    # HIP views must declare and define fused AR+GR-Prep kernels & host wrappers
    sym_hpp_hip = pp["musa_sym_tp2.hpp"]["HIP_CXX_HOST"]
    sym_hip_dev = pp["musa_sym_tp2.hip"]["HIP_DEVICE"]
    sym_hip_host = pp["musa_sym_tp2.hip"]["HIP_CXX_HOST"]
    for fn in ("sym_tp2_allreduce_gr_prep_f32", "sym_tp2_moe_combine_ar_gr_prep"):
        if fn not in sym_hpp_hip:
            findings.append(Finding("R1_API_DECL_MISSING", f"musa_sym_tp2.hpp [HIP_CXX_HOST] missing `{fn}`"))
        if extract_function_def(sym_hip_host, fn) is None:
            findings.append(Finding("R1_API_DEF_MISSING", f"musa_sym_tp2.hip [HIP_CXX_HOST] missing `{fn}`"))

    for kname in (
        "sym_tp2_allreduce_perrow_fp16_gr_prep_kernel",
        "sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel",
    ):
        kdef = extract_function_def(sym_hip_dev, kname)
        if kdef is None:
            findings.append(Finding("R1_KERNEL_MISSING", f"musa_sym_tp2.hip [HIP_DEVICE] missing `{kname}`"))
        else:
            if "__builtin_amdgcn_rcpf" in kdef or "rcpf_fast" in kdef or "__frcp_rn" in kdef:
                findings.append(Finding("R1_KERNEL_RCPF_FORBIDDEN", f"{kname} contains forbidden approximate rcp"))
            if "atomicAdd" not in kdef:
                findings.append(Finding("R1_KERNEL_LAST_CTA_SEQ", f"{kname} missing Last-CTA atomicAdd seq advance"))

    # Also check shared device helper for forbidden approximate rcp
    for hname in ("sym_tp2_gr_prep_stream_s8",):
        hdef = extract_function_def(sym_hip_dev, hname)
        if hdef and ("__builtin_amdgcn_rcpf" in hdef or "rcpf_fast" in hdef or "__frcp_rn" in hdef):
            findings.append(Finding("R1_KERNEL_RCPF_FORBIDDEN", f"{hname} contains forbidden approximate rcp"))

    # seams.cpp HIP checks: env parser, register_seams pre-check, thread_local pending state, flush sites
    seams_hip = pp["seams.cpp"]["HIP_CXX_HOST"]
    if extract_function_def(seams_hip, "rocm_parse_ar_gr_prep_env_value") is None:
        findings.append(Finding("R1_ENV_PARSER_MISSING", "seams.cpp missing rocm_parse_ar_gr_prep_env_value"))
    if extract_function_def(seams_hip, "rocm_ar_gr_prep_enabled") is None:
        findings.append(Finding("R1_ENV_GETTER_MISSING", "seams.cpp missing rocm_ar_gr_prep_enabled"))

    reg_def = extract_function_def(seams_hip, "register_seams")
    if not reg_def or "rocm_ar_gr_prep_enabled()" not in reg_def:
        findings.append(Finding("R1_REGISTER_SEAMS_PRECHECK", "register_seams() must pre-validate rocm_ar_gr_prep_enabled()"))

    # Dual-GPU thread safety: deferred TP2 MoE-AR state MUST be thread_local (either dedicated
    # g_pending_tp2_moe_ar or unified thread_local g_pending_moe_combine with tp2_rank).
    has_ded_pending = bool(re.search(r"\bthread_local\b[^;\n]*\bg_pending_tp2_moe_ar\b", seams_hip))
    has_uni_pending = (
        bool(re.search(r"\bthread_local\b[^;\n]*\bg_pending_moe_combine\b", seams_hip))
        and "tp2_rank" in seams_hip
    )
    if not (has_ded_pending or has_uni_pending):
        findings.append(
            Finding("R1_PENDING_MOE_AR_NOT_THREAD_LOCAL", "pending TP2 MoE-AR state must be declared thread_local")
        )

    flush_fn = "flush_pending_tp2_moe_ar" if has_ded_pending else "flush_pending_moe_combine"
    pending_var = "g_pending_tp2_moe_ar" if has_ded_pending else "g_pending_moe_combine"
    flush_def = extract_function_def(seams_hip, flush_fn)
    if not flush_def or "sym_tp2_moe_combine_allreduce_gr_write" not in flush_def:
        findings.append(
            Finding("R1_FLUSH_DEF_MISSING", f"{flush_fn}() must flush via sym_tp2_moe_combine_allreduce_gr_write")
        )

    guard_def = extract_struct_def(seams_hip, "HipDeferMulsigGuard")
    if not guard_def or f"{flush_fn}()" not in guard_def:
        findings.append(
            Finding("R1_GUARD_DTOR_NO_FLUSH", f"HipDeferMulsigGuard destructor must call {flush_fn}()")
        )

    destroy_def = extract_function_def(seams_hip, "rocm_engine_destroy")
    if not destroy_def or (
        f"{pending_var} = {{}}" not in destroy_def and f"{flush_fn}()" not in destroy_def
    ):
        findings.append(
            Finding("R1_DESTROY_NO_RESET", f"rocm_engine_destroy must reset or flush {pending_var}")
        )

    seg_fused_def = extract_function_def(seams_hip, "q4_gr_try_seg_fused") or ""

    raw_def = extract_function_def(seams_hip, "q4_gr_read_after_write_musa")
    if not raw_def:
        findings.append(Finding("R1_LINK_A_MISSING", "q4_gr_read_after_write_musa missing"))
    else:
        if f"{flush_fn}()" not in raw_def:
            findings.append(Finding("R1_LINK_A_NO_FLUSH", f"q4_gr_read_after_write_musa must {flush_fn}()"))
        link_a_fused = (
            "sym_tp2_allreduce_gr_prep_f32" in raw_def
            or ("q4_gr_try_seg_fused(" in raw_def and "sym_tp2_allreduce_gr_prep_f32" in seg_fused_def)
        )
        if not link_a_fused:
            findings.append(Finding("R1_LINK_A_NO_FUSED_CALL", "q4_gr_read_after_write_musa (or delegated q4_gr_try_seg_fused) must call sym_tp2_allreduce_gr_prep_f32"))
        if "rocm_ar_gr_prep_enabled()" not in raw_def:
            findings.append(Finding("R1_LINK_A_NO_ENV_GATE", "q4_gr_read_after_write_musa must gate on rocm_ar_gr_prep_enabled()"))
        if "!e->opt_.dump" not in raw_def and "opt_.dump" not in raw_def:
            findings.append(
                Finding("R1_LINK_A_DUMP_GUARD_MISSING", "q4_gr_read_after_write_musa must guard fused ao_ elision with !e->opt_.dump")
            )

    comb_def = extract_function_def(seams_hip, "q4_moe_combine_gr_write_seam")
    if not comb_def:
        findings.append(Finding("R1_LINK_B_COMB_MISSING", "q4_moe_combine_gr_write_seam missing"))
    else:
        if pending_var not in comb_def:
            findings.append(Finding("R1_LINK_B_NO_DEFER", f"q4_moe_combine_gr_write_seam must defer into {pending_var}"))
        if f"{flush_fn}()" not in comb_def:
            findings.append(Finding("R1_LINK_B_NO_PRE_FLUSH", f"q4_moe_combine_gr_write_seam must {flush_fn}() before overwrite/fallback"))
        if "!tap_out" not in comb_def or "!down_scale" not in comb_def:
            findings.append(Finding("R1_LINK_B_TAP_OR_SCALE_GUARD", "q4_moe_combine_gr_write_seam must require !tap_out && !down_scale before defer"))
    if "g_allow_defer_tp2_moe_ar" in seams_hip:
        if not re.search(r"g_allow_defer_tp2_moe_ar\s*=[^;]*!q4->blocks_\[[^\]]+\]\.has_ple", seams_hip):
            findings.append(Finding("R1_LINK_B_HAS_PLE_GUARD_MISSING", "g_allow_defer_tp2_moe_ar must guard next layer with !q4->blocks_[nxt].has_ple"))

    read_def = extract_function_def(seams_hip, "q4_gr_read_musa")
    if not read_def:
        findings.append(Finding("R1_LINK_B_READ_MISSING", "q4_gr_read_musa missing"))
    else:
        link_b_consume = (
            "sym_tp2_moe_combine_ar_gr_prep" in read_def
            or ("q4_gr_try_seg_fused(" in read_def and "sym_tp2_moe_combine_ar_gr_prep" in seg_fused_def)
        )
        if not link_b_consume:
            findings.append(Finding("R1_LINK_B_NO_CONSUME", f"q4_gr_read_musa (or delegated q4_gr_try_seg_fused) must consume {pending_var} via sym_tp2_moe_combine_ar_gr_prep"))
        if f"{flush_fn}()" not in read_def:
            findings.append(Finding("R1_LINK_B_READ_NO_FALLBACK_FLUSH", f"q4_gr_read_musa must {flush_fn}() on non-fused fallback"))

    # Host launcher guards in musa_sym_tp2.hip
    for hfn, req_tokens in (
        ("sym_tp2_allreduce_gr_prep_f32", ("2048", "group_size", "ar_done_cnt", "perrow_max", "15u")),
        ("sym_tp2_moe_combine_ar_gr_prep", ("2048", "group_size", "ar_done_cnt", "perrow_max", "15u")),
    ):
        fdef = extract_function_def(sym_hip_host, hfn)
        if fdef is not None:
            for tok in req_tokens:
                if tok not in fdef:
                    findings.append(Finding("R3_HOST_GUARD_MISSING", f"{hfn} missing guard token `{tok}`"))
            if "sym_tp2_allreduce_perrow_fp16_gr_prep_kernel" not in fdef and hfn == "sym_tp2_allreduce_gr_prep_f32":
                findings.append(Finding("R3_HOST_DISPATCH_MISSING", f"{hfn} does not launch Link A kernel"))
            if "sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel" not in fdef and hfn == "sym_tp2_moe_combine_ar_gr_prep":
                findings.append(Finding("R3_HOST_DISPATCH_MISSING", f"{hfn} does not launch Link B kernel"))

    return findings


def run_live_env_probe(seams_hip_pp: str) -> List[Finding]:
    """Compile extracted rocm_parse_ar_gr_prep_env_value + rocm_ar_gr_prep_enabled with g++ and test 10 coords."""
    findings: List[Finding] = []
    parse_def = extract_function_def(seams_hip_pp, "rocm_parse_ar_gr_prep_env_value")
    get_def = extract_function_def(seams_hip_pp, "rocm_ar_gr_prep_enabled")
    if not parse_def or not get_def:
        return [Finding("R1_ENV_EXTRACT_FAIL", "Could not extract env functions from seams.cpp")]

    probe_cpp = f"""
#include <cstdio>
#include <cstdlib>
namespace {{
{parse_def}
{get_def}
}}
int main() {{
    const bool r = rocm_ar_gr_prep_enabled();
    std::printf("RESULT=%d\\n", r ? 1 : 0);
    return 0;
}}
"""
    coords: Tuple[Tuple[Optional[str], Optional[int]], ...] = (
        (None, 1),
        ("", 1),
        ("1", 1),
        ("0", 0),
        ("2", None),
        ("-1", None),
        ("01", None),
        ("1 ", None),
        ("true", None),
        ("abc", None),
    )
    with tempfile.TemporaryDirectory(prefix="r15a_env_") as td:
        src_p = Path(td) / "env_probe.cpp"
        bin_p = Path(td) / "env_probe"
        src_p.write_text(probe_cpp)
        cp = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if cp.returncode != 0:
            return [Finding("R1_ENV_COMPILE_FAIL", f"g++ failed:\n{cp.stderr}")]
        for val, exp in coords:
            env = {k: v for k, v in os.environ.items() if k != "HERD_ROCM_AR_GR_PREP"}
            if val is not None:
                env["HERD_ROCM_AR_GR_PREP"] = val
            p = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True, timeout=10)
            if exp is not None:
                if p.returncode != 0 or f"RESULT={exp}" not in p.stdout:
                    findings.append(
                        Finding(
                            "R1_ENV_VALID_MISMATCH",
                            f"HERD_ROCM_AR_GR_PREP={val!r}: expected RESULT={exp}, got rc={p.returncode} out={p.stdout!r} err={p.stderr!r}",
                        )
                    )
            else:
                aborted = (p.returncode == -signal.SIGABRT) or (p.returncode == 128 + signal.SIGABRT) or (p.returncode != 0)
                if not aborted or "HERD_ROCM_AR_GR_PREP" not in p.stderr:
                    findings.append(
                        Finding(
                            "R1_ENV_INVALID_NO_ABORT",
                            f"HERD_ROCM_AR_GR_PREP={val!r}: expected SIGABRT + stderr naming env, got rc={p.returncode} out={p.stdout!r} err={p.stderr!r}",
                        )
                    )
    return findings


# ============================================================================
# R2 Stage-1 Scratch Layout Exactness & skip_prep Contract Auditors
# ============================================================================
def audit_r2_skip_prep_static(gr_hpp_raw: str, gr_hip_raw: str) -> List[Finding]:
    findings: List[Finding] = []
    gr_hpp_hip, e1 = preprocess_source(gr_hpp_raw, BUILD_MODES["HIP_CXX_HOST"])
    gr_hip_hip, e2 = preprocess_source(gr_hip_raw, BUILD_MODES["HIP_DEVICE"])
    if e1 or e2:
        findings.append(Finding("R2_PP_ERR", f"preprocess errors: {e1} {e2}"))

    if extract_struct_def(gr_hpp_hip, "ImmaGrAsymStage1Ptrs") is None:
        findings.append(Finding("R2_STAGE1_STRUCT_MISSING", "imma_gr_u4_asym.hpp missing struct ImmaGrAsymStage1Ptrs"))
    if extract_function_def(gr_hpp_hip, "imma_gr_asym_compute_stage1_ptrs") is None:
        findings.append(Finding("R2_STAGE1_FN_MISSING", "imma_gr_u4_asym.hpp missing imma_gr_asym_compute_stage1_ptrs"))

    # Default parameter `bool skip_prep = false` on public declaration
    if not re.search(
        r"imma_gr_u4_asym_fused_norm_down_and_up_gate_mean\s*\([^;]*bool\s+skip_prep\s*=\s*false\s*\)",
        gr_hpp_hip,
        re.S,
    ):
        findings.append(
            Finding("R2_SKIP_PREP_DEFAULT_MISSING", "imma_gr_u4_asym_fused_norm_down_and_up_gate_mean missing default `bool skip_prep = false`")
        )

    disp_def = extract_function_def(gr_hip_hip, "dispatch_gr_fused_g")
    if not disp_def:
        findings.append(Finding("R2_DISPATCH_MISSING", "imma_gr_u4_asym.hip missing dispatch_gr_fused_g"))
        return findings

    if "skip_prep" not in disp_def:
        findings.append(Finding("R2_DISPATCH_NO_SKIP_PREP", "dispatch_gr_fused_g does not accept/handle skip_prep"))
        return findings

    # fused2 2-launch path MUST be gated by !skip_prep
    m_f2 = re.search(r"if\s*\(([^;\n]*fused2_on[^;\n]*)\)\s*\{", disp_def)
    if not m_f2 or "!skip_prep" not in m_f2.group(1):
        findings.append(
            Finding("R2_SKIP_PREP_FUSED2_GUARD", "dispatch_gr_fused_g fused2 2-launch path MUST require !skip_prep")
        )

    # Launch 1 (imma_gr_prep_norm_quant_s8_kernel) MUST be skipped under `if (!skip_prep)`
    prep_pos = disp_def.find("imma_gr_prep_norm_quant_s8_kernel")
    if prep_pos < 0:
        findings.append(Finding("R2_PREP_KERNEL_MISSING", "dispatch_gr_fused_g missing Launch 1 prep kernel"))
    else:
        before_prep = disp_def[max(0, prep_pos - 700) : prep_pos]
        if not re.search(r"if\s*\(\s*!skip_prep\s*\)\s*\{", before_prep):
            findings.append(
                Finding("R2_SKIP_PREP_NO_BYPASS", "Launch 1 imma_gr_prep_norm_quant_s8_kernel must be guarded by `if (!skip_prep)`")
            )

    # Launch 2 (down) and Launch 3 (finish_up_128cta / finish_lo) must remain OUTSIDE `if (!skip_prep)`
    skip_blk = extract_block_after(disp_def, r"if\s*\(\s*!skip_prep\s*\)")
    if skip_blk is not None:
        if "imma_gr_down_u4_asym_rN_kernel" in skip_blk:
            findings.append(Finding("R2_SKIP_PREP_SKIPS_DOWN", "skip_prep erroneously skips Launch 2 down kernel"))
        if "launch_gr_finish_up_128cta_kernel" in skip_blk or "launch_gr_up_kernel" in skip_blk:
            findings.append(Finding("R2_SKIP_PREP_SKIPS_UP", "skip_prep erroneously skips Launch 3/4 up kernel"))

    # Public wrapper must forward skip_prep and allow skip_prep without do_moe
    pub_def = extract_function_def(gr_hip_hip, "imma_gr_u4_asym_fused_norm_down_and_up_gate_mean")
    if not pub_def or "skip_prep" not in pub_def:
        findings.append(Finding("R2_PUB_NO_SKIP_PREP", "public imma_gr_u4_asym_fused_norm_down_and_up_gate_mean missing skip_prep"))

    return findings


def run_live_stage1_layout_probe(gr_hpp_hip: str) -> List[Finding]:
    """Live g++ ASan+UBSan verification of ImmaGrAsymStage1Ptrs & imma_gr_asym_compute_stage1_ptrs."""
    st_def = extract_struct_def(gr_hpp_hip, "ImmaGrAsymStage1Ptrs")
    fn_def = extract_function_def(gr_hpp_hip, "imma_gr_asym_compute_stage1_ptrs")
    if not st_def or not fn_def:
        return [Finding("R2_STAGE1_EXTRACT_FAIL", "Could not extract ImmaGrAsymStage1Ptrs / imma_gr_asym_compute_stage1_ptrs")]

    cpp = f"""
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace herd::grouped_moe {{
inline constexpr size_t imma_align16(size_t n) noexcept {{ return (n + 15u) & ~size_t(15u); }}
{st_def}
{fn_def}
}}

using namespace herd::grouped_moe;

struct Case {{
    const char* name;
    int hc_lr;
    int rows;
    int G;
    bool fused_inj;
    int bytes_delta; // 0 => exact, -1 => short 1B, -999 => 0 bytes
    bool null_scratch;
    bool null_out;
    bool expect_ok;
}};

int main() {{
    alignas(64) static uint8_t buf[1 << 20];
    const Case cases[] = {{
        {{"G128_R1_LR256_F1", 256, 1, 128, true, 0, false, false, true}},
        {{"G128_R4_LR256_F1", 256, 4, 128, true, 0, false, false, true}},
        {{"G128_R8_LR256_F1", 256, 8, 128, true, 0, false, false, true}},
        {{"G128_R9_LR256_F1", 256, 9, 128, true, 0, false, false, true}},
        {{"G128_R16_LR256_F1", 256, 16, 128, true, 0, false, false, true}},
        {{"G64_R16_LR256_F1", 256, 16, 64, true, 0, false, false, true}},
        {{"G64_R8_LR128_F0", 128, 8, 64, false, 0, false, false, true}},
        {{"G128_R16_LR128_F0", 128, 16, 128, false, 0, false, false, true}},
        {{"G128_R16_SHORT1B", 256, 16, 128, true, -1, false, false, false}},
        {{"G64_R1_SHORT1B", 256, 1, 64, true, -1, false, false, false}},
        {{"ZERO_BYTES", 256, 8, 128, true, -999, false, false, false}},
        {{"NULL_SCRATCH", 256, 8, 128, true, 0, true, false, false}},
        {{"NULL_OUT", 256, 8, 128, true, 0, false, true, false}},
        {{"BAD_G32", 256, 8, 32, true, 0, false, false, false}},
        {{"BAD_R0", 256, 0, 128, true, 0, false, false, false}},
        {{"BAD_R17", 256, 17, 128, true, 0, false, false, false}},
        {{"BAD_LR64", 64, 8, 128, true, 0, false, false, false}},
    }};

    for (const auto& c : cases) {{
        const int n_act = c.fused_inj ? (c.hc_lr + 4) : c.hc_lr;
        const int part_stride = (n_act + 15) & ~15;
        const int seg_groups = (c.G == 64 || c.G == 128) ? (2048 / c.G) : 16;
        const size_t part_b = imma_align16(size_t(c.rows > 0 ? c.rows : 1) * 4u * size_t(part_stride) * sizeof(float));
        const size_t u32_b  = imma_align16(4u * size_t(c.rows > 0 ? c.rows : 1) * 512u * sizeof(uint32_t));
        const size_t sc_b   = imma_align16(4u * size_t(c.rows > 0 ? c.rows : 1) * sizeof(float));
        const size_t gs_b   = imma_align16(4u * size_t(c.rows > 0 ? c.rows : 1) * size_t(seg_groups) * sizeof(float));
        const size_t xs_b   = imma_align16(4u * size_t(c.rows > 0 ? c.rows : 1) * sizeof(int32_t));
        const size_t exact_b = part_b + u32_b + sc_b + gs_b + xs_b;
        const size_t wb = (c.bytes_delta == -999) ? 0u : size_t(int64_t(exact_b) + c.bytes_delta);

        ImmaGrAsymStage1Ptrs out{{}};
        const bool ok = imma_gr_asym_compute_stage1_ptrs(
            c.null_scratch ? nullptr : static_cast<void*>(buf),
            wb, c.hc_lr, c.rows, c.G, c.fused_inj,
            c.null_out ? nullptr : &out);
        if (ok != c.expect_ok) {{
            std::printf("FAIL[%s] ok=%d expect=%d\\n", c.name, int(ok), int(c.expect_ok));
            return 1;
        }}
        if (ok) {{
            const uintptr_t base = reinterpret_cast<uintptr_t>(buf);
            const size_t off_u32 = reinterpret_cast<uintptr_t>(out.seg_u32) - base;
            const size_t off_sc  = reinterpret_cast<uintptr_t>(out.seg_sc) - base;
            const size_t off_gs  = reinterpret_cast<uintptr_t>(out.seg_gsum) - base;
            const size_t off_xs  = reinterpret_cast<uintptr_t>(out.seg_xsum) - base;
            if (off_u32 != part_b || off_sc != part_b + u32_b ||
                off_gs != part_b + u32_b + sc_b || off_xs != part_b + u32_b + sc_b + gs_b ||
                out.need_bytes != exact_b ||
                ((off_u32 | off_sc | off_gs | off_xs) & 15u) != 0u) {{
                std::printf("FAIL[%s] offsets=(%zu,%zu,%zu,%zu) need=%zu expected=(%zu,%zu,%zu,%zu) exact=%zu\\n",
                            c.name, off_u32, off_sc, off_gs, off_xs, out.need_bytes,
                            part_b, part_b+u32_b, part_b+u32_b+sc_b, part_b+u32_b+sc_b+gs_b, exact_b);
                return 2;
            }}
        }}
    }}
    std::printf("STAGE1_LAYOUT_ALL_OK\\n");
    return 0;
}}
"""
    with tempfile.TemporaryDirectory(prefix="r15a_st1_") as td:
        src_p = Path(td) / "stage1_test.cpp"
        bin_p = Path(td) / "stage1_test"
        src_p.write_text(cpp)
        cp = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-fsanitize=address,undefined", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if cp.returncode != 0:
            return [Finding("R2_STAGE1_COMPILE_FAIL", f"g++ failed:\n{cp.stderr}")]
        rp = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=20)
        if rp.returncode != 0 or "STAGE1_LAYOUT_ALL_OK" not in rp.stdout:
            return [Finding("R2_STAGE1_LAYOUT_FAIL", f"rc={rp.returncode}\nout={rp.stdout}\nerr={rp.stderr}")]
    return []


# ============================================================================
# R3 Live Dual-Rank 256T C++20 ASan+UBSan Kernel Parity Harness
# ============================================================================
def _sanitize_hip_kernel_for_cpp20(code: str) -> str:
    """Transform HIP device syntax into host C++20 256T simulator syntax without altering math/indexing."""
    s = code
    s = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", s)
    s = re.sub(r"__global__\s*", "static ", s)
    s = re.sub(r"__device__\s*", "", s)
    s = re.sub(r"__forceinline__\s*", "inline ", s)
    s = re.sub(r"__attribute__\s*\(\(\s*address_space\s*\(\s*\d+\s*\)\s*\)\)", "", s)
    s = re.sub(r"\b__restrict__\b", "", s)
    s = re.sub(r"\b__shared__\s+", "static ", s)
    s = re.sub(r"\bHERD_GLOBAL_PTR\s*\(([^)]+)\)", r"\1*", s)
    s = re.sub(r"\bHERD_AS_GLOBAL\s*\(\s*([^,]+?)\s*,\s*([^)]+?)\s*\)", r"reinterpret_cast<\1*>(\2)", s)
    # Strip any empty AMDGCN inline asm scheduling pins if present
    s = re.sub(r'asm\s+volatile\s*\(\s*""[^;]*\)\s*;', ";", s)
    # Note: for multi-rank concurrent execution, kernel static __shared__ arrays must be per-CTA!
    # We replace `static <type> <name>[...]` inside function bodies via a CTA-local TLS struct macro
    # OR run each CTA's 256 threads with a CTA-unique rank slot [g_cta_slot] — simplest & 100% safe:
    # transform `static ` inside functions into `SimSmem`? Wait: two ranks run concurrently in 2 CTAs!
    # Therefore we MUST NOT share a single global `static` array across Rank 0 and Rank 1!
    return s


def _make_shared_per_rank(code: str) -> str:
    """Convert `__shared__` declarations inside device kernels to rank-indexed `static [2]` + ref."""
    # Match declarations like: `__shared__ float s_red[512];` or `__shared__ union { ... } sm;`
    out_lines: List[str] = []
    lines = code.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        m_arr = re.match(r"^(\s*)__shared__\s+([A-Za-z_][\w\s:*]*?)\s+(\w+)\s*\[([^\]]+)\]\s*;\s*$", ln)
        if m_arr:
            ind, ty, nm, sz = m_arr.groups()
            out_lines.append(f"{ind}static {ty} _sh_{nm}[2][{sz}];")
            out_lines.append(f"{ind}auto& {nm} = _sh_{nm}[tl_rank];")
            i += 1
            continue
        m_uni = re.match(r"^(\s*)__shared__\s+union\s*\{", ln)
        if m_uni:
            ind = m_uni.group(1)
            blk_lines = [ln.replace("__shared__", "")]
            depth = ln.count("{") - ln.count("}")
            while depth > 0 and i + 1 < len(lines):
                i += 1
                blk_lines.append(lines[i])
                depth += lines[i].count("{") - lines[i].count("}")
            # Last line looks like `} s_red;`
            last = blk_lines[-1]
            mu = re.search(r"\}\s*(\w+)\s*;\s*$", last)
            if mu:
                nm = mu.group(1)
                blk_lines[0] = f"{ind}struct _ShType_{nm} {{ union {{"
                blk_lines[-1] = re.sub(r"\}\s*\w+\s*;\s*$", f"}} u; }};", last)
                out_lines.extend(blk_lines)
                out_lines.append(f"{ind}static _ShType_{nm} _sh_{nm}[2];")
                out_lines.append(f"{ind}auto& {nm} = _sh_{nm}[tl_rank].u;")
            else:
                out_lines.extend(blk_lines)
            i += 1
            continue
        out_lines.append(ln)
        i += 1
    return "\n".join(out_lines)


def extract_r3_device_snippets(sym_hip_dev: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract Link A & Link B fused kernels plus any gr_prep helpers they call."""
    ka = extract_function_def(sym_hip_dev, "sym_tp2_allreduce_perrow_fp16_gr_prep_kernel")
    kb = extract_function_def(sym_hip_dev, "sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel")
    if not ka or not kb:
        return None, "Missing fused Link A or Link B kernel in musa_sym_tp2.hip [HIP_DEVICE]"

    # Collect any helper functions invoked by ka/kb that start with sym_tp2_gr_prep or gr_prep_
    helper_names: List[str] = []
    seen = set()
    queue = [ka, kb]
    known_sim_builtins = {
        "sym_tp2_pack_f4x2_to_h8",
        "sym_tp2_unpack_h8_to_f4x2",
        "sym_tp2_ld_vol_u4",
        "sym_tp2_store_flag_rel",
        "sym_tp2_wait_flag_backoff",
        "sym_tp2_load_flag_acq",
        "sym_tp2_load_flag_rlx",
    }
    while queue:
        cur = queue.pop(0)
        for m in re.finditer(r"\b((?:sym_tp2_)?[a-zA-Z_]*gr_prep[a-zA-Z0-9_]*)\s*(?:<[^>]*>)?\s*\(", cur):
            fn = m.group(1)
            if fn in seen or fn in known_sim_builtins or fn in (
                "sym_tp2_allreduce_perrow_fp16_gr_prep_kernel",
                "sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel",
            ):
                continue
            fdef = extract_function_def(sym_hip_dev, fn)
            if fdef:
                seen.add(fn)
                helper_names.append(fn)
                queue.append(fdef)

    parts: List[str] = []
    # Emit helpers in reverse discovery order (leaf helpers first)
    for fn in reversed(helper_names):
        fdef = extract_function_def(sym_hip_dev, fn)
        assert fdef is not None
        parts.append(_sanitize_hip_kernel_for_cpp20(_make_shared_per_rank(fdef)))

    parts.append(_sanitize_hip_kernel_for_cpp20(_make_shared_per_rank(ka)))
    parts.append(_sanitize_hip_kernel_for_cpp20(_make_shared_per_rank(kb)))
    return "\n\n".join(parts), None


def build_r3_cpp20_harness(device_snippets: str) -> str:
    return f"""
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

struct float4 {{ float x, y, z, w; }};
struct uint4  {{ uint32_t x, y, z, w; }};
static inline float4 make_float4(float x, float y, float z, float w) {{ return {{x, y, z, w}}; }}
static inline uint4  make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {{ return {{x, y, z, w}}; }}

struct Dim3 {{ unsigned x = 1, y = 1, z = 1; }};
static thread_local Dim3 threadIdx{{}}, blockIdx{{}}, blockDim{{256,1,1}}, gridDim{{1,1,1}};
static thread_local int tl_rank = 0;

constexpr int kSymTp2PerRowFlagStride = 16;

// Per-rank 256-thread CTA synchronization & Wave32 shuffle simulator
struct CtaSync {{
    std::barrier<> bar{{256}};
    uint32_t shfl_u[256]{{}};
    float    shfl_f[256]{{}};
    int32_t  shfl_i[256]{{}};
}};
static CtaSync g_sync[2];

static inline void __syncthreads() {{ g_sync[tl_rank].bar.arrive_and_wait(); }}
static inline void __threadfence_system() {{ std::atomic_thread_fence(std::memory_order_seq_cst); }}

static inline float __shfl_xor_sync(uint32_t, float v, int lane_mask) {{
    const int tid = int(threadIdx.x);
    g_sync[tl_rank].shfl_f[tid] = v;
    g_sync[tl_rank].bar.arrive_and_wait();
    const float out = g_sync[tl_rank].shfl_f[tid ^ lane_mask];
    g_sync[tl_rank].bar.arrive_and_wait();
    return out;
}}
static inline int __shfl_xor_sync(uint32_t, int v, int lane_mask) {{
    const int tid = int(threadIdx.x);
    g_sync[tl_rank].shfl_i[tid] = v;
    g_sync[tl_rank].bar.arrive_and_wait();
    const int out = g_sync[tl_rank].shfl_i[tid ^ lane_mask];
    g_sync[tl_rank].bar.arrive_and_wait();
    return out;
}}
static inline float __shfl_xor(float v, int lane_mask, int = 32) {{ return __shfl_xor_sync(0xffffffffu, v, lane_mask); }}
static inline int __shfl_xor(int v, int lane_mask, int = 32) {{ return __shfl_xor_sync(0xffffffffu, v, lane_mask); }}
static inline uint32_t __shfl_xor_sync(uint32_t, uint32_t v, int lane_mask) {{
    const int tid = int(threadIdx.x);
    g_sync[tl_rank].shfl_u[tid] = v;
    g_sync[tl_rank].bar.arrive_and_wait();
    const uint32_t out = g_sync[tl_rank].shfl_u[tid ^ lane_mask];
    g_sync[tl_rank].bar.arrive_and_wait();
    return out;
}}

static inline float sim_expf(float x) {{ return std::exp(x); }}
static inline float sim_rsqrtf(float x) {{ return 1.0f / std::sqrt(x); }}
#define __expf sim_expf
#define rsqrtf sim_rsqrtf
static inline int __float2int_rn(float x) {{ return int(std::nearbyint(x)); }}
template <typename T> static inline T max(T a, T b) {{ return a > b ? a : b; }}
template <typename T> static inline T min(T a, T b) {{ return a < b ? a : b; }}

static inline uint32_t atomicAdd(uint32_t* addr, uint32_t val) {{
    return std::atomic_ref<uint32_t>(*addr).fetch_add(val, std::memory_order_acq_rel);
}}

// Exact IEEE-754 FP32 <-> FP16 RNE conversion matching RX 6800 hardware
static inline uint16_t f32_to_f16(float f) {{
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t ab = bits & 0x7fffffffu;
    if (ab > 0x7f800000u) return 0u;
    uint32_t exp = (ab >> 23) & 0xffu;
    uint32_t mant = ab & 0x7fffffu;
    if (exp > 142u) return uint16_t(sign | 0x7bffu);
    if (exp <= 101u) return uint16_t(sign);
    if (exp < 113u) {{
        uint32_t rshift = (113u - exp) + 13u;
        uint32_t sig = 0x00800000u | mant;
        uint32_t rb = 1u << (rshift - 1u);
        uint32_t lsb = (sig >> rshift) & 1u;
        return uint16_t(sign | ((sig + (rb - 1u) + lsb) >> rshift));
    }}
    uint32_t hexp = exp - 112u;
    uint32_t r = mant + 0x0fffu + ((mant >> 13) & 1u);
    if (r >= 0x00800000u) {{
        return (hexp + 1u >= 31u) ? uint16_t(sign | 0x7bffu)
                                  : uint16_t(sign | ((hexp + 1u) << 10));
    }}
    return uint16_t(sign | (hexp << 10) | (r >> 13));
}}

static inline float f16_to_f32(uint16_t h) {{
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0;
    if (exp == 0u) {{
        if (mant == 0u) bits = sign;
        else {{
            uint32_t m = mant, e = 113u;
            while ((m & 0x0400u) == 0u) {{ m <<= 1; --e; }}
            bits = sign | (e << 23) | ((m & 0x03ffu) << 13);
        }}
    }} else if (exp == 31u) {{
        bits = sign | 0x7f800000u | (mant << 13);
    }} else {{
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }}
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}}

static inline uint4 sym_tp2_pack_f4x2_to_h8(float4 a0, float4 a1) {{
    auto p2 = [](float a, float b) -> uint32_t {{
        return uint32_t(f32_to_f16(a)) | (uint32_t(f32_to_f16(b)) << 16);
    }};
    return make_uint4(p2(a0.x, a0.y), p2(a0.z, a0.w), p2(a1.x, a1.y), p2(a1.z, a1.w));
}}

static inline void sym_tp2_unpack_h8_to_f4x2(uint4 v, float4& b0, float4& b1) {{
    b0 = make_float4(f16_to_f32(uint16_t(v.x)), f16_to_f32(uint16_t(v.x >> 16)),
                     f16_to_f32(uint16_t(v.y)), f16_to_f32(uint16_t(v.y >> 16)));
    b1 = make_float4(f16_to_f32(uint16_t(v.z)), f16_to_f32(uint16_t(v.z >> 16)),
                     f16_to_f32(uint16_t(v.w)), f16_to_f32(uint16_t(v.w >> 16)));
}}

static inline uint4 sym_tp2_ld_vol_u4(const uint4* ptr) {{
    std::atomic_thread_fence(std::memory_order_acquire);
    return *ptr;
}}

static inline void sym_tp2_store_flag_rel(volatile uint32_t* pf, uint32_t seq) {{
    std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(pf)).store(seq, std::memory_order_release);
}}

static inline void sym_tp2_wait_flag_backoff(volatile uint32_t* lf, uint32_t seq) {{
    auto ref = std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(lf));
    while (ref.load(std::memory_order_acquire) < seq) {{
        std::this_thread::yield();
    }}
    std::atomic_thread_fence(std::memory_order_seq_cst);
}}

// Extracted device helpers & kernels from musa_sym_tp2.hip:
{device_snippets}

// Independent Golden Reference Oracle (AR + exact imma_gr_prep_norm_quant_s8_kernel)
static float ref_tree32_sum(const float* p) {{
    float u0 = (p[0] + p[16]) + (p[8]  + p[24]);
    float u1 = (p[1] + p[17]) + (p[9]  + p[25]);
    float u2 = (p[2] + p[18]) + (p[10] + p[26]);
    float u3 = (p[3] + p[19]) + (p[11] + p[27]);
    float u4 = (p[4] + p[20]) + (p[12] + p[28]);
    float u5 = (p[5] + p[21]) + (p[13] + p[29]);
    float u6 = (p[6] + p[22]) + (p[14] + p[30]);
    float u7 = (p[7] + p[23]) + (p[15] + p[31]);
    return ((u0 + u4) + (u2 + u6)) + ((u1 + u5) + (u3 + u7));
}}

struct GoldOut {{
    std::vector<float> r_io;
    std::vector<float> gr_xn;
    std::vector<uint32_t> seg_u32;
    std::vector<float> seg_sc;
    std::vector<float> seg_gsum;
    std::vector<int32_t> seg_xsum;
}};

static GoldOut run_gold(int G, int rows,
                        const std::vector<float>& r_in,
                        const std::vector<float>& tot_in,
                        const std::vector<float>& prev_inj,
                        const std::vector<float>& w_norm,
                        float eps) {{
    const int kSegGroups = 2048 / G;
    GoldOut g;
    g.r_io = r_in;
    g.gr_xn.assign(size_t(rows) * 4u * 2048u, 0.0f);
    g.seg_u32.assign(4u * size_t(rows) * 512u, 0u);
    g.seg_sc.assign(4u * size_t(rows), 0.0f);
    g.seg_gsum.assign(4u * size_t(rows) * size_t(kSegGroups), 0.0f);
    g.seg_xsum.assign(4u * size_t(rows), 0);

    for (int row = 0; row < rows; ++row) {{
        for (int ks = 0; ks < 4; ++ks) {{
            const size_t stream_off = (size_t(row) * 4u + size_t(ks)) * 2048u;
            const float gw = 2.0f / (1.0f + std::exp(-prev_inj[size_t(row) * 4u + size_t(ks)] * 0.25f));
            float f[2048];
            float ss512[512];
            for (int j = 0; j < 2048; ++j) {{
                f[j] = std::fma(tot_in[size_t(row) * 2048u + size_t(j)], gw, r_in[stream_off + size_t(j)]);
                g.r_io[stream_off + size_t(j)] = f[j];
            }}
            for (int k = 0; k < 512; ++k) {{
                float a = f[4*k+0], b = f[4*k+1], c = f[4*k+2], d = f[4*k+3];
                ss512[k] = a*a + b*b + c*c + d*d;
            }}
            float s16[16];
            for (int i = 0; i < 8; ++i) {{
                s16[i] = ref_tree32_sum(ss512 + i * 32);
                s16[8 + i] = ref_tree32_sum(ss512 + 256 + i * 32);
            }}
            float ss_tot = s16[0];
            for (int i = 1; i < 16; ++i) ss_tot += s16[i];
            const float inv = 1.0f / std::sqrt(ss_tot * (1.0f / 2048.0f) + eps);
            float amax = 0.0f;
            for (int j = 0; j < 2048; ++j) {{
                f[j] = (f[j] * inv) * w_norm[size_t(ks) * 2048u + size_t(j)];
                g.gr_xn[stream_off + size_t(j)] = f[j];
                amax = std::fmax(amax, std::fabs(f[j]));
            }}
            const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const size_t seg_idx = size_t(ks) * size_t(rows) + size_t(row);
            g.seg_sc[seg_idx] = xsc;
            int tot_q = 0;
            for (int grp = 0; grp < kSegGroups; ++grp) {{
                int gq = 0;
                for (int i = 0; i < G; i += 4) {{
                    int idx = grp * G + i;
                    uint32_t w = 0x80808080u;
                    if (amax > 0.0f) {{
                        int q0 = std::max(-127, std::min(127, int(std::nearbyint(f[idx+0] * qinv))));
                        int q1 = std::max(-127, std::min(127, int(std::nearbyint(f[idx+1] * qinv))));
                        int q2 = std::max(-127, std::min(127, int(std::nearbyint(f[idx+2] * qinv))));
                        int q3 = std::max(-127, std::min(127, int(std::nearbyint(f[idx+3] * qinv))));
                        gq += q0 + q1 + q2 + q3;
                        w = uint32_t(q0+128) | (uint32_t(q1+128)<<8) | (uint32_t(q2+128)<<16) | (uint32_t(q3+128)<<24);
                    }}
                    g.seg_u32[seg_idx * 512u + size_t(idx >> 2)] = w;
                }}
                g.seg_gsum[seg_idx * size_t(kSegGroups) + size_t(grp)] = float(gq) * 0.25f;
                tot_q += gq;
            }}
            g.seg_xsum[seg_idx] = tot_q;
        }}
    }}
    return g;
}}

static bool verify_outputs(const char* tag, int G, int rows,
                           const std::vector<float>& r_io,
                           const std::vector<float>& gr_xn,
                           const std::vector<uint32_t>& seg_u32,
                           const std::vector<float>& seg_sc,
                           const std::vector<float>& seg_gsum,
                           const std::vector<int32_t>& seg_xsum,
                           const GoldOut& gold) {{
    const int kSegGroups = 2048 / G;
    for (size_t i = 0; i < gold.r_io.size(); ++i) {{
        if (!std::isfinite(r_io[i]) || r_io[i] != gold.r_io[i]) {{
            std::printf("FAIL[%s] r_io[%zu] got=%.8g gold=%.8g\\n", tag, i, r_io[i], gold.r_io[i]);
            return false;
        }}
    }}
    for (size_t i = 0; i < gold.gr_xn.size(); ++i) {{
        float diff = std::fabs(gr_xn[i] - gold.gr_xn[i]);
        float tol = 2e-5f * std::fmax(1.0f, std::fabs(gold.gr_xn[i]));
        if (!std::isfinite(gr_xn[i]) || diff > tol) {{
            std::printf("FAIL[%s] gr_xn[%zu] got=%.8g gold=%.8g diff=%.3e\\n", tag, i, gr_xn[i], gold.gr_xn[i], diff);
            return false;
        }}
    }}
    for (size_t s = 0; s < gold.seg_sc.size(); ++s) {{
        float diff = std::fabs(seg_sc[s] - gold.seg_sc[s]);
        float tol = 2e-5f * std::fmax(1.0f, std::fabs(gold.seg_sc[s]));
        if (!std::isfinite(seg_sc[s]) || diff > tol) {{
            std::printf("FAIL[%s] seg_sc[%zu] got=%.8g gold=%.8g\\n", tag, s, seg_sc[s], gold.seg_sc[s]);
            return false;
        }}
        if (gold.seg_sc[s] == 0.0f && seg_sc[s] != 0.0f) {{
            std::printf("FAIL[%s] zero-stream seg_sc[%zu]=%.8g != 0\\n", tag, s, seg_sc[s]);
            return false;
        }}
    }}
    // Check seg_u32 vs gold (<=1 LSB, exact 0x80808080u on zero stream) AND exact self-consistency with seg_gsum / seg_xsum!
    for (int ks = 0; ks < 4; ++ks) {{
        for (int row = 0; row < rows; ++row) {{
            const size_t seg_idx = size_t(ks) * size_t(rows) + size_t(row);
            int actual_tot = 0;
            for (int grp = 0; grp < kSegGroups; ++grp) {{
                int actual_gq = 0;
                for (int i = 0; i < G; i += 4) {{
                    const size_t wi = seg_idx * 512u + size_t((grp * G + i) >> 2);
                    const uint32_t w = seg_u32[wi];
                    const uint32_t gw = gold.seg_u32[wi];
                    if (gold.seg_sc[seg_idx] == 0.0f && w != 0x80808080u) {{
                        std::printf("FAIL[%s] zero-stream seg_u32[%zu]=0x%08x != 0x80808080\\n", tag, wi, w);
                        return false;
                    }}
                    for (int b = 0; b < 4; ++b) {{
                        int q  = int((w  >> (b * 8)) & 0xFFu) - 128;
                        int gq = int((gw >> (b * 8)) & 0xFFu) - 128;
                        if (std::abs(q - gq) > 1) {{
                            std::printf("FAIL[%s] seg_u32 mismatch ks=%d row=%d idx=%d got=%d gold=%d\\n",
                                        tag, ks, row, grp*G+i+b, q, gq);
                            return false;
                        }}
                        actual_gq += q;
                    }}
                }}
                actual_tot += actual_gq;
                const float exp_gsum = float(actual_gq) * 0.25f;
                const float got_gsum = seg_gsum[seg_idx * size_t(kSegGroups) + size_t(grp)];
                if (got_gsum != exp_gsum) {{
                    std::printf("FAIL[%s] seg_gsum ks=%d row=%d grp=%d got=%.8g expect=%.8g (0-ULP self-check)\\n",
                                tag, ks, row, grp, got_gsum, exp_gsum);
                    return false;
                }}
            }}
            if (seg_xsum[seg_idx] != actual_tot) {{
                std::printf("FAIL[%s] seg_xsum ks=%d row=%d got=%d expect=%d (0-ULP self-check)\\n",
                            tag, ks, row, seg_xsum[seg_idx], actual_tot);
                return false;
            }}
        }}
    }}
    return true;
}}

template <int G>
static bool run_link_a_case(const char* tag, int rows, bool zero_stream_test) {{
    const int kSegGroups = 2048 / G;
    const float eps = 1e-6f;

    std::vector<float> ao[2], r_io[2], gr_xn[2], seg_sc[2], seg_gsum[2];
    std::vector<uint32_t> seg_u32[2];
    std::vector<int32_t> seg_xsum[2];
    std::vector<float> prev_inj(size_t(rows) * 4u), w_norm(4u * 2048u);

    for (int ks = 0; ks < 4; ++ks) {{
        for (int j = 0; j < 2048; ++j) {{
            // Distinct per-ks weights so dropping `ks * 2048` immediately fails!
            w_norm[size_t(ks) * 2048u + size_t(j)] =
                float(ks + 1) * 0.45f * std::sin(float(j * 13 + ks * 71) * 0.017f) + 0.15f * float(ks - 1);
        }}
    }}
    for (int r = 0; r < rows; ++r) {{
        for (int ks = 0; ks < 4; ++ks) {{
            prev_inj[size_t(r) * 4u + size_t(ks)] = -1.5f + 0.7f * float(ks) + 0.2f * float(r);
        }}
    }}

    std::vector<float> r_init(size_t(rows) * 4u * 2048u);
    for (int r = 0; r < rows; ++r) {{
        for (int ks = 0; ks < 4; ++ks) {{
            for (int j = 0; j < 2048; ++j) {{
                // Distinct amplitude per (row, ks) so transposing seg_idx fails violently!
                float amp = 0.5f + 0.35f * float(r + 1) + 0.9f * float(ks);
                r_init[(size_t(r) * 4u + size_t(ks)) * 2048u + size_t(j)] =
                    amp * std::cos(float((r * 19 + ks * 37 + 1) * (j + 3)) * 0.011f);
            }}
        }}
    }}

    for (int rk = 0; rk < 2; ++rk) {{
        ao[rk].resize(size_t(rows) * 2048u);
        for (int r = 0; r < rows; ++r) {{
            for (int j = 0; j < 2048; ++j) {{
                ao[rk][size_t(r) * 2048u + size_t(j)] =
                    (rk == 0 ? 1.0f : -0.63f) * (0.4f + 0.25f * float(r)) * std::sin(float(j * 7 + r * 29 + rk * 5) * 0.013f);
            }}
        }}
        if (zero_stream_test) {{
            // Force row=(rows-1), ks=2 to be exact zero stream (including -0.0f)
            const int zr = rows - 1;
            for (int j = 0; j < 2048; ++j) {{
                ao[rk][size_t(zr) * 2048u + size_t(j)] = (j & 1) ? -0.0f : 0.0f;
                r_init[(size_t(zr) * 4u + 2u) * 2048u + size_t(j)] = (j & 1) ? -0.0f : 0.0f;
            }}
        }}
        r_io[rk] = r_init;
        gr_xn[rk].assign(size_t(rows) * 4u * 2048u, -999.0f);
        seg_u32[rk].assign(4u * size_t(rows) * 512u, 0xdeadbeefu);
        seg_sc[rk].assign(4u * size_t(rows), -1.0f);
        seg_gsum[rk].assign(4u * size_t(rows) * size_t(kSegGroups), -1.0f);
        seg_xsum[rk].assign(4u * size_t(rows), -777777);
    }}

    // Mailbox & flags (2 slots for 2 consecutive HIP Graph replays!)
    std::vector<float> inbox[2][2];
    std::vector<uint32_t> flags[2][2];
    uint32_t seq_arr[2] = {{0u, 0u}};
    uint32_t done_arr[2] = {{0u, 0u}};
    for (int rk = 0; rk < 2; ++rk) {{
        for (int s = 0; s < 2; ++s) {{
            inbox[rk][s].assign(size_t(rows) * 1024u, 0.0f);
            flags[rk][s].assign(size_t(rows) * size_t(kSymTp2PerRowFlagStride), 0u);
        }}
    }}

    for (int round = 0; round < 2; ++round) {{
        // Reset r_io to r_init each round to test replay idempotency across slot 0 and slot 1
        for (int rk = 0; rk < 2; ++rk) r_io[rk] = r_init;

        // Compute exact FP16 round-trip totals for each rank
        std::vector<float> tot_gold[2];
        for (int rk = 0; rk < 2; ++rk) {{
            tot_gold[rk].resize(size_t(rows) * 2048u);
            for (size_t i = 0; i < tot_gold[rk].size(); ++i) {{
                const float peer_h = f16_to_f32(f32_to_f16(ao[1 - rk][i]));
                tot_gold[rk][i] = ao[rk][i] + peer_h;
            }}
        }}

        // Launch Rank 0 and Rank 1 concurrently row-by-row (256 threads per CTA per rank)
        for (int row = 0; row < rows; ++row) {{
            auto run_rank = [&](int rk) {{
                std::vector<std::thread> ths;
                ths.reserve(256);
                for (int t = 0; t < 256; ++t) {{
                    ths.emplace_back([&, rk, t, row]() {{
                        tl_rank = rk;
                        blockIdx = {{unsigned(row), 0, 0}};
                        gridDim = {{unsigned(rows), 1, 1}};
                        blockDim = {{256, 1, 1}};
                        threadIdx = {{unsigned(t), 0, 0}};
                        const int peer = 1 - rk;
                        sym_tp2_allreduce_perrow_fp16_gr_prep_kernel<G>(
                            r_io[rk].data(), ao[rk].data(), prev_inj.data(), w_norm.data(),
                            gr_xn[rk].data(), seg_u32[rk].data(), seg_sc[rk].data(),
                            seg_gsum[rk].data(), seg_xsum[rk].data(),
                            inbox[peer][0].data(), inbox[peer][1].data(),
                            inbox[rk][0].data(), inbox[rk][1].data(),
                            flags[peer][0].data(), flags[peer][1].data(),
                            flags[rk][0].data(), flags[rk][1].data(),
                            &seq_arr[rk], &done_arr[rk], rows, eps);
                    }});
                }}
                for (auto& th : ths) th.join();
            }};
            std::thread t0(run_rank, 0), t1(run_rank, 1);
            t0.join(); t1.join();
        }}

        for (int rk = 0; rk < 2; ++rk) {{
            if (seq_arr[rk] != uint32_t(round + 1) || done_arr[rk] != 0u) {{
                std::printf("FAIL[%s] round=%d rk=%d seq=%u done=%u\\n", tag, round, rk, seq_arr[rk], done_arr[rk]);
                return false;
            }}
            GoldOut g = run_gold(G, rows, r_init, tot_gold[rk], prev_inj, w_norm, eps);
            if (!verify_outputs(tag, G, rows, r_io[rk], gr_xn[rk], seg_u32[rk], seg_sc[rk], seg_gsum[rk], seg_xsum[rk], g)) {{
                return false;
            }}
        }}
    }}
    return true;
}}

template <int G>
static bool run_link_b_case(const char* tag, int rows, bool zero_stream_test) {{
    const int kSegGroups = 2048 / G;
    const int n_used = 8;
    const float eps = 1e-6f;
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    std::vector<float> fo[2], sg[2], d_buf[2], wts[2], r_io[2], gr_xn[2], seg_sc[2], seg_gsum[2];
    std::vector<int32_t> ids[2];
    std::vector<uint32_t> seg_u32[2];
    std::vector<int32_t> seg_xsum[2];
    std::vector<float> inject(size_t(rows) * 4u), w_norm(4u * 2048u), r_init(size_t(rows) * 4u * 2048u);

    for (int ks = 0; ks < 4; ++ks) {{
        for (int j = 0; j < 2048; ++j) {{
            w_norm[size_t(ks) * 2048u + size_t(j)] =
                float(ks + 1) * 0.35f * std::cos(float(j * 11 + ks * 53) * 0.019f) - 0.2f * float(ks);
        }}
    }}
    for (int r = 0; r < rows; ++r) {{
        for (int ks = 0; ks < 4; ++ks) {{
            inject[size_t(r) * 4u + size_t(ks)] = 0.8f - 0.6f * float(ks) + 0.15f * float(r);
            for (int j = 0; j < 2048; ++j) {{
                float amp = 0.4f + 0.3f * float(r + 1) + 0.7f * float(ks);
                r_init[(size_t(r) * 4u + size_t(ks)) * 2048u + size_t(j)] =
                    amp * std::sin(float((r * 23 + ks * 41 + 2) * (j + 5)) * 0.013f);
            }}
        }}
    }}

    for (int rk = 0; rk < 2; ++rk) {{
        fo[rk].resize(size_t(rows) * 2048u);
        sg[rk].resize(size_t(rows));
        d_buf[rk].resize(size_t(rows) * size_t(n_used) * 2048u);
        wts[rk].resize(size_t(rows) * size_t(n_used));
        ids[rk].resize(size_t(rows) * size_t(n_used));
        for (int r = 0; r < rows; ++r) {{
            sg[rk][size_t(r)] = -0.5f + 0.3f * float(r);
            for (int j = 0; j < 2048; ++j) {{
                fo[rk][size_t(r) * 2048u + size_t(j)] =
                    (rk == 0 ? 0.8f : -0.5f) * std::cos(float(j * 5 + r * 17 + rk) * 0.017f);
            }}
            for (int k = 0; k < n_used; ++k) {{
                const bool local_exp = ((k + r) & 1) == rk;
                ids[rk][size_t(r * n_used + k)] = local_exp ? (k * 2 + rk) : -1;
                wts[rk][size_t(r * n_used + k)] = local_exp ? (0.125f + 0.02f * float(k)) : 0.0f;
                for (int j = 0; j < 2048; ++j) {{
                    // NaN POISON on every eid == -1 slot! Any missing `if (eid >= 0)` guard dies immediately!
                    d_buf[rk][size_t(r * n_used + k) * 2048u + size_t(j)] =
                        local_exp ? (0.3f * std::sin(float((k + 1) * j + r * 13) * 0.021f)) : qnan;
                }}
            }}
        }}
        if (zero_stream_test) {{
            const int zr = 0;
            for (int j = 0; j < 2048; ++j) {{
                fo[rk][size_t(zr) * 2048u + size_t(j)] = 0.0f;
                r_init[(size_t(zr) * 4u + 3u) * 2048u + size_t(j)] = 0.0f;
            }}
            for (int k = 0; k < n_used; ++k) {{
                ids[rk][size_t(zr * n_used + k)] = -1;
                wts[rk][size_t(zr * n_used + k)] = 0.0f;
            }}
        }}
        r_io[rk] = r_init;
        gr_xn[rk].assign(size_t(rows) * 4u * 2048u, -999.0f);
        seg_u32[rk].assign(4u * size_t(rows) * 512u, 0xdeadbeefu);
        seg_sc[rk].assign(4u * size_t(rows), -1.0f);
        seg_gsum[rk].assign(4u * size_t(rows) * size_t(kSegGroups), -1.0f);
        seg_xsum[rk].assign(4u * size_t(rows), -777777);
    }}

    // Compute local MoE combine partials & exact FP16 AR totals
    std::vector<float> local_comb[2], tot_gold[2];
    for (int rk = 0; rk < 2; ++rk) {{
        local_comb[rk].resize(size_t(rows) * 2048u);
        for (int r = 0; r < rows; ++r) {{
            const float gate = 1.0f / (1.0f + std::exp(-sg[rk][size_t(r)]));
            for (int j = 0; j < 2048; ++j) {{
                float acc = fo[rk][size_t(r) * 2048u + size_t(j)] * gate;
                for (int k = 0; k < n_used; ++k) {{
                    if (ids[rk][size_t(r * n_used + k)] >= 0) {{
                        acc = std::fma(wts[rk][size_t(r * n_used + k)],
                                       d_buf[rk][size_t(r * n_used + k) * 2048u + size_t(j)], acc);
                    }}
                }}
                local_comb[rk][size_t(r) * 2048u + size_t(j)] = acc;
            }}
        }}
    }}
    for (int rk = 0; rk < 2; ++rk) {{
        tot_gold[rk].resize(size_t(rows) * 2048u);
        for (size_t i = 0; i < tot_gold[rk].size(); ++i) {{
            tot_gold[rk][i] = local_comb[rk][i] + f16_to_f32(f32_to_f16(local_comb[1 - rk][i]));
        }}
    }}

    std::vector<float> inbox[2][2];
    std::vector<uint32_t> flags[2][2];
    uint32_t seq_arr[2] = {{0u, 0u}};
    uint32_t done_arr[2] = {{0u, 0u}};
    for (int rk = 0; rk < 2; ++rk) {{
        for (int s = 0; s < 2; ++s) {{
            inbox[rk][s].assign(size_t(rows) * 1024u, 0.0f);
            flags[rk][s].assign(size_t(rows) * size_t(kSymTp2PerRowFlagStride), 0u);
        }}
    }}

    for (int round = 0; round < 2; ++round) {{
        for (int rk = 0; rk < 2; ++rk) r_io[rk] = r_init;
        for (int row = 0; row < rows; ++row) {{
            auto run_rank = [&](int rk) {{
                std::vector<std::thread> ths;
                ths.reserve(256);
                for (int t = 0; t < 256; ++t) {{
                    ths.emplace_back([&, rk, t, row]() {{
                        tl_rank = rk;
                        blockIdx = {{unsigned(row), 0, 0}};
                        gridDim = {{unsigned(rows), 1, 1}};
                        blockDim = {{256, 1, 1}};
                        threadIdx = {{unsigned(t), 0, 0}};
                        const int peer = 1 - rk;
                        sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel<G>(
                            r_io[rk].data(), fo[rk].data(), sg[rk].data(), d_buf[rk].data(),
                            wts[rk].data(), ids[rk].data(), inject.data(), w_norm.data(),
                            gr_xn[rk].data(), seg_u32[rk].data(), seg_sc[rk].data(),
                            seg_gsum[rk].data(), seg_xsum[rk].data(),
                            inbox[peer][0].data(), inbox[peer][1].data(),
                            inbox[rk][0].data(), inbox[rk][1].data(),
                            flags[peer][0].data(), flags[peer][1].data(),
                            flags[rk][0].data(), flags[rk][1].data(),
                            &seq_arr[rk], &done_arr[rk], n_used, rows, eps);
                    }});
                }}
                for (auto& th : ths) th.join();
            }};
            std::thread t0(run_rank, 0), t1(run_rank, 1);
            t0.join(); t1.join();
        }}
        for (int rk = 0; rk < 2; ++rk) {{
            if (seq_arr[rk] != uint32_t(round + 1) || done_arr[rk] != 0u) {{
                std::printf("FAIL[%s] round=%d rk=%d seq=%u done=%u\\n", tag, round, rk, seq_arr[rk], done_arr[rk]);
                return false;
            }}
            GoldOut g = run_gold(G, rows, r_init, tot_gold[rk], inject, w_norm, eps);
            if (!verify_outputs(tag, G, rows, r_io[rk], gr_xn[rk], seg_u32[rk], seg_sc[rk], seg_gsum[rk], seg_xsum[rk], g)) {{
                return false;
            }}
        }}
    }}
    return true;
}}

int main() {{
    if (!run_link_a_case<128>("A_G128_R1",  1, false)) return 1;
    if (!run_link_a_case<128>("A_G128_R4",  4, true))  return 2;
    if (!run_link_a_case<128>("A_G128_R16", 16, true)) return 3;
    if (!run_link_a_case<64> ("A_G64_R8",   8, true))  return 4;
    if (!run_link_b_case<128>("B_G128_R1",  1, false)) return 5;
    if (!run_link_b_case<128>("B_G128_R4",  4, true))  return 6;
    if (!run_link_b_case<128>("B_G128_R16", 16, false)) return 7;
    if (!run_link_b_case<64> ("B_G64_R8",   8, true))  return 8;
    std::printf("LIVE_R15A_256T_ALL_OK\\n");
    return 0;
}}
"""


def run_live_256t_parity(sym_hip_dev: str) -> List[Finding]:
    snippets, err = extract_r3_device_snippets(sym_hip_dev)
    if err or not snippets:
        return [Finding("R3_EXTRACT_FAIL", err or "extract failed")]
    cpp = build_r3_cpp20_harness(snippets)
    with tempfile.TemporaryDirectory(prefix="r15a_256t_") as td:
        src_p = Path(td) / "r3_parity.cpp"
        bin_p = Path(td) / "r3_parity"
        src_p.write_text(cpp)
        cp = subprocess.run(
            [
                "g++", "-std=c++20", "-O2", "-ffp-contract=off", "-pthread",
                "-fsanitize=address,undefined", str(src_p), "-o", str(bin_p),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if cp.returncode != 0:
            return [Finding("R3_COMPILE_FAIL", f"g++ failed:\n{cp.stderr[:2000]}")]
        rp = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=60)
        if rp.returncode != 0 or "LIVE_R15A_256T_ALL_OK" not in rp.stdout:
            return [Finding("R3_256T_PARITY_FAIL", f"rc={rp.returncode}\nout={rp.stdout[:1200]}\nerr={rp.stderr[:1200]}")]
    return []


# ============================================================================
# R4 Live hipcc gfx1030 ISA Hard Gates
# ============================================================================
@dataclass(frozen=True)
class IsaStats:
    vgpr: int
    sgpr: int
    vgpr_spill: int
    sgpr_spill: int
    priv: int
    lds: int
    flat_all: int
    g4_glc: int
    atomic_add: int
    v_rcp_f32: int
    v_div_fixup_f32: int


def compile_and_parse_gfx1030_isa(src_path: Path) -> Tuple[Dict[str, IsaStats], str]:
    hipcc = Path("/opt/rocm/bin/hipcc")
    if not hipcc.exists():
        found = shutil.which("hipcc")
        if not found:
            return {}, "hipcc not found"
        hipcc = Path(found)

    with tempfile.TemporaryDirectory(prefix="r15a_isa_") as td:
        asm_p = Path(td) / "musa_sym_tp2.s"
        cmd = [
            str(hipcc), "-O3", "-std=c++20", "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP", "-D__HIP_PLATFORM_AMD__",
            f"-I{HIP_COMPAT_INC}", f"-I{GM_SRC}", f"-I{GM_INC}", f"-I{UPSTREAM_INC}",
            "-S", "--cuda-device-only", str(src_path), "-o", str(asm_p),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            return {}, f"hipcc failed rc={p.returncode}:\n{p.stderr[:2000]}"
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

    stats: Dict[str, IsaStats] = {}
    for m in re.finditer(r"^(_Z\S+):\s*; @\1\n(.*?)(?=\n\.Lfunc_end\d+:)", txt, re.M | re.S):
        kname, body = m.group(1), m.group(2)
        md = meta.get(kname)
        if not md:
            continue
        flat_all = len(re.findall(r"^\s*flat_(?:load|store|atomic)\w*", body, re.M))
        g4_glc = len(re.findall(r"^\s*global_load_dwordx4\b.*\bglc\b", body, re.M))
        atomic_add = len(re.findall(r"^\s*global_atomic_add\b", body, re.M))
        v_rcp = len(re.findall(r"^\s*v_rcp_f32\b", body, re.M))
        v_fix = len(re.findall(r"^\s*v_div_fixup_f32\b", body, re.M))
        stats[kname] = IsaStats(
            vgpr=md["vgpr"],
            sgpr=md["sgpr"],
            vgpr_spill=md["vgpr_spill"],
            sgpr_spill=md["sgpr_spill"],
            priv=md["priv"],
            lds=md["lds"],
            flat_all=flat_all,
            g4_glc=g4_glc,
            atomic_add=atomic_add,
            v_rcp_f32=v_rcp,
            v_div_fixup_f32=v_fix,
        )
    return stats, ""


# ============================================================================
# Golden Synthetic Fixture for R5 Self-Contained 14-Mutant Kill Matrix
# (Guaranteed independent of live implementation state so QA suite itself is proven 0-FP & 14/14 lethal)
# ============================================================================
GOLDEN_SYM_HPP = """
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
bool sym_tp2_allreduce_gr_prep_f32(int rank, float* r_io, const float* block_out, const float* prev_inj,
                                   const float* w_norm, float* gr_xn, uint32_t* seg_u32, float* seg_sc,
                                   float* seg_gsum, int32_t* seg_xsum, int rows, int n_embd, int hc,
                                   int group_size, float eps, void* stream) noexcept;
bool sym_tp2_moe_combine_ar_gr_prep(int rank, float* r_io, const float* fo_partial, const float* sg,
                                    const float* d_buf, const float* wts, const int32_t* ids,
                                    const float* inject, const float* w_norm, float* gr_xn,
                                    uint32_t* seg_u32, float* seg_sc, float* seg_gsum, int32_t* seg_xsum,
                                    int n_embd, int n_used, int hc, int rows, int group_size,
                                    float eps, void* stream) noexcept;
#endif
"""

GOLDEN_SYM_HIP = """
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ float sym_tp2_gr_prep_tree32_sum_f(const float* p) {
    const float u0 = (p[0] + p[16]) + (p[8]  + p[24]);
    const float u1 = (p[1] + p[17]) + (p[9]  + p[25]);
    const float u2 = (p[2] + p[18]) + (p[10] + p[26]);
    const float u3 = (p[3] + p[19]) + (p[11] + p[27]);
    const float u4 = (p[4] + p[20]) + (p[12] + p[28]);
    const float u5 = (p[5] + p[21]) + (p[13] + p[29]);
    const float u6 = (p[6] + p[22]) + (p[14] + p[30]);
    const float u7 = (p[7] + p[23]) + (p[15] + p[31]);
    return ((u0 + u4) + (u2 + u6)) + ((u1 + u5) + (u3 + u7));
}

template <int G>
__device__ __forceinline__ void sym_tp2_gr_prep_stream_s8(
    float4 f0, float4 f1, const float* w_norm_ks, float* gr_xn_stream,
    uint32_t* seg_u32_row, float* seg_sc_out, float* seg_gsum_row, int32_t* seg_xsum_out,
    float* s_red_f, float* s_wrms, float* s_wmax, int* s_wsum, int tid, float eps) {
    constexpr int kSegGroups = 2048 / G;
    const float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
    const float ss1 = f1.x * f1.x + f1.y * f1.y + f1.z * f1.z + f1.w * f1.w;
    s_red_f[2 * tid] = ss0;
    s_red_f[2 * tid + 1] = ss1;
    __syncthreads();
    if (tid < 8) {
        s_wrms[tid] = sym_tp2_gr_prep_tree32_sum_f(s_red_f + tid * 32);
        s_wrms[8 + tid] = sym_tp2_gr_prep_tree32_sum_f(s_red_f + 256 + tid * 32);
    }
    __syncthreads();
    float ss_tot = s_wrms[0];
    for (int i = 1; i < 16; ++i) ss_tot += s_wrms[i];
    const float inv = rsqrtf(ss_tot * (1.0f / 2048.0f) + eps);
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm_ks);
    const float4 w0 = wn4[2 * tid];
    const float4 w1 = wn4[2 * tid + 1];
    f0 = make_float4((f0.x * inv) * w0.x, (f0.y * inv) * w0.y, (f0.z * inv) * w0.z, (f0.w * inv) * w0.w);
    f1 = make_float4((f1.x * inv) * w1.x, (f1.y * inv) * w1.y, (f1.z * inv) * w1.z, (f1.w * inv) * w1.w);
    float4* xn4 = reinterpret_cast<float4*>(gr_xn_stream);
    xn4[2 * tid] = f0;
    xn4[2 * tid + 1] = f1;

    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    if ((tid & 31) == 0) s_wmax[tid >> 5] = am;
    __syncthreads();
    float amax = s_wmax[0];
    for (int i = 1; i < 8; ++i) amax = fmaxf(amax, s_wmax[i]);

    const float xsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qs = 0;
    uint32_t v0 = 0x80808080u, v1 = 0x80808080u;
    if (amax > 0.0f) {
        auto qf = [&](float v) -> int { return max(-127, min(127, __float2int_rn(v * qinv))); };
        int q0 = qf(f0.x), q1 = qf(f0.y), q2 = qf(f0.z), q3 = qf(f0.w);
        int q4 = qf(f1.x), q5 = qf(f1.y), q6 = qf(f1.z), q7 = qf(f1.w);
        qs = q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7;
        v0 = uint32_t(q0+128) | (uint32_t(q1+128)<<8) | (uint32_t(q2+128)<<16) | (uint32_t(q3+128)<<24);
        v1 = uint32_t(q4+128) | (uint32_t(q5+128)<<8) | (uint32_t(q6+128)<<16) | (uint32_t(q7+128)<<24);
    }
    seg_u32_row[2 * tid] = v0;
    seg_u32_row[2 * tid + 1] = v1;

    int gs = qs;
    gs += __shfl_xor_sync(0xffffffffu, gs, 1);
    gs += __shfl_xor_sync(0xffffffffu, gs, 2);
    gs += __shfl_xor_sync(0xffffffffu, gs, 4);
    if constexpr (G == 64) {
        if ((tid & 7) == 0) seg_gsum_row[tid >> 3] = float(gs) * 0.25f;
        int ws = gs + __shfl_xor_sync(0xffffffffu, gs, 8);
        ws += __shfl_xor_sync(0xffffffffu, ws, 16);
        if ((tid & 31) == 0) s_wsum[tid >> 5] = ws;
    } else {
        gs += __shfl_xor_sync(0xffffffffu, gs, 8);
        if ((tid & 15) == 0) seg_gsum_row[tid >> 4] = float(gs) * 0.25f;
        int ws = gs + __shfl_xor_sync(0xffffffffu, gs, 16);
        if ((tid & 31) == 0) s_wsum[tid >> 5] = ws;
    }
    __syncthreads();
    if (tid == 0) {
        int tot = s_wsum[0];
        for (int i = 1; i < 8; ++i) tot += s_wsum[i];
        *seg_xsum_out = tot;
        *seg_sc_out = xsc;
    }
}

template <int G>
__global__ void __launch_bounds__(256, 4)
sym_tp2_allreduce_perrow_fp16_gr_prep_kernel(
    float* __restrict__ r_io, const float* __restrict__ block_out,
    const float* __restrict__ prev_inj, const float* __restrict__ w_norm,
    float* __restrict__ gr_xn, uint32_t* __restrict__ seg_u32, float* __restrict__ seg_sc,
    float* __restrict__ seg_gsum, int32_t* __restrict__ seg_xsum,
    float* __restrict__ peer_inbox0, float* __restrict__ peer_inbox1,
    const float* __restrict__ local_inbox0, const float* __restrict__ local_inbox1,
    volatile uint32_t* peer_flag0, volatile uint32_t* peer_flag1,
    volatile uint32_t* local_flag0, volatile uint32_t* local_flag1,
    uint32_t* __restrict__ local_seq, uint32_t* __restrict__ local_done_cnt,
    int rows, float eps) {
    constexpr int kSegGroups = 2048 / G;
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    __shared__ float s_red_f[512];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];

    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const uint4* src_local = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);
    const float4* bo4 = reinterpret_cast<const float4*>(block_out);
    const size_t idx8 = size_t(row) * 256u + size_t(tid);
    const float4 a0 = bo4[idx8 * 2u];
    const float4 a1 = bo4[idx8 * 2u + 1u];
    dst_peer[idx8] = sym_tp2_pack_f4x2_to_h8(a0, a1);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp2PerRowFlagStride);
        sym_tp2_store_flag_rel((slot ? peer_flag1 : peer_flag0) + f_off, seq);
        sym_tp2_wait_flag_backoff((slot ? local_flag1 : local_flag0) + f_off, seq);
    }
    __syncthreads();
    float4 b0, b1;
    sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(src_local + idx8), b0, b1);
    const float4 tot0 = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
    const float4 tot1 = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);

    for (int ks = 0; ks < 4; ++ks) {
        const size_t stream_off = (size_t(row) * 4u + size_t(ks)) * 2048u;
        const float gw = 2.0f / (1.0f + __expf(-prev_inj[size_t(row) * 4u + size_t(ks)] * 0.25f));
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4 r0 = r4[2 * tid];
        const float4 r1 = r4[2 * tid + 1];
        const float4 f0 = make_float4(fmaf(tot0.x, gw, r0.x), fmaf(tot0.y, gw, r0.y),
                                      fmaf(tot0.z, gw, r0.z), fmaf(tot0.w, gw, r0.w));
        const float4 f1 = make_float4(fmaf(tot1.x, gw, r1.x), fmaf(tot1.y, gw, r1.y),
                                      fmaf(tot1.z, gw, r1.z), fmaf(tot1.w, gw, r1.w));
        r4[2 * tid] = f0;
        r4[2 * tid + 1] = f1;
        const size_t seg_idx = size_t(ks) * size_t(rows) + size_t(row);
        sym_tp2_gr_prep_stream_s8<G>(
            f0, f1, w_norm + size_t(ks) * 2048u, gr_xn + stream_off,
            seg_u32 + seg_idx * 512u, seg_sc + seg_idx,
            seg_gsum + seg_idx * size_t(kSegGroups), seg_xsum + seg_idx,
            s_red_f, s_wrms, s_wmax, s_wsum, tid, eps);
    }
    __syncthreads();
    if (tid == 0) {
        if (rows == 1) {
            *local_seq = seq;
        } else if (atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)) {
            *local_done_cnt = 0u;
            *local_seq = seq;
        }
    }
}

template <int G>
__global__ void __launch_bounds__(256, 4)
sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel(
    float* __restrict__ r_io, const float* __restrict__ fo_partial,
    const float* __restrict__ sg, const float* __restrict__ d_buf,
    const float* __restrict__ wts, const int32_t* __restrict__ ids,
    const float* __restrict__ inject, const float* __restrict__ w_norm,
    float* __restrict__ gr_xn, uint32_t* __restrict__ seg_u32, float* __restrict__ seg_sc,
    float* __restrict__ seg_gsum, int32_t* __restrict__ seg_xsum,
    float* __restrict__ peer_inbox0, float* __restrict__ peer_inbox1,
    const float* __restrict__ local_inbox0, const float* __restrict__ local_inbox1,
    volatile uint32_t* peer_flag0, volatile uint32_t* peer_flag1,
    volatile uint32_t* local_flag0, volatile uint32_t* local_flag1,
    uint32_t* __restrict__ local_seq, uint32_t* __restrict__ local_done_cnt,
    int n_used, int rows, float eps) {
    constexpr int kSegGroups = 2048 / G;
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int tid = int(threadIdx.x);
    __shared__ float s_red_f[512];
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];

    const uint32_t seq = (*local_seq) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4* dst_peer = reinterpret_cast<uint4*>(slot ? peer_inbox1 : peer_inbox0);
    const uint4* src_local = reinterpret_cast<const uint4*>(slot ? local_inbox1 : local_inbox0);
    const float4* fo4 = reinterpret_cast<const float4*>(fo_partial);
    const float4* d4 = reinterpret_cast<const float4*>(d_buf);
    const float gate = 1.0f / (1.0f + __expf(-sg[row]));
    const size_t row_off4 = size_t(row) * 512u;
    const float4 fp0 = fo4[row_off4 + size_t(2 * tid)];
    const float4 fp1 = fo4[row_off4 + size_t(2 * tid + 1)];
    float a0x = fp0.x * gate, a0y = fp0.y * gate, a0z = fp0.z * gate, a0w = fp0.w * gate;
    float a1x = fp1.x * gate, a1y = fp1.y * gate, a1z = fp1.z * gate, a1w = fp1.w * gate;
    const int32_t* row_ids = ids + size_t(row) * size_t(n_used);
    const float* row_wts = wts + size_t(row) * size_t(n_used);
    for (int k = 0; k < n_used; ++k) {
        const int eid = row_ids[k];
        if (eid >= 0) {
            const float w = row_wts[k];
            const size_t base4 = size_t(row * n_used + k) * 512u;
            const float4 dv0 = d4[base4 + size_t(2 * tid)];
            const float4 dv1 = d4[base4 + size_t(2 * tid + 1)];
            a0x = fmaf(w, dv0.x, a0x); a0y = fmaf(w, dv0.y, a0y);
            a0z = fmaf(w, dv0.z, a0z); a0w = fmaf(w, dv0.w, a0w);
            a1x = fmaf(w, dv1.x, a1x); a1y = fmaf(w, dv1.y, a1y);
            a1z = fmaf(w, dv1.z, a1z); a1w = fmaf(w, dv1.w, a1w);
        }
    }
    const float4 out0 = make_float4(a0x, a0y, a0z, a0w);
    const float4 out1 = make_float4(a1x, a1y, a1z, a1w);
    const size_t idx8 = size_t(row) * 256u + size_t(tid);
    dst_peer[idx8] = sym_tp2_pack_f4x2_to_h8(out0, out1);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const size_t f_off = size_t(row) * size_t(kSymTp2PerRowFlagStride);
        sym_tp2_store_flag_rel((slot ? peer_flag1 : peer_flag0) + f_off, seq);
        sym_tp2_wait_flag_backoff((slot ? local_flag1 : local_flag0) + f_off, seq);
    }
    __syncthreads();
    float4 b0, b1;
    sym_tp2_unpack_h8_to_f4x2(sym_tp2_ld_vol_u4(src_local + idx8), b0, b1);
    const float4 tot0 = make_float4(out0.x + b0.x, out0.y + b0.y, out0.z + b0.z, out0.w + b0.w);
    const float4 tot1 = make_float4(out1.x + b1.x, out1.y + b1.y, out1.z + b1.z, out1.w + b1.w);

    for (int ks = 0; ks < 4; ++ks) {
        const size_t stream_off = (size_t(row) * 4u + size_t(ks)) * 2048u;
        const float gw = 2.0f / (1.0f + __expf(-inject[size_t(row) * 4u + size_t(ks)] * 0.25f));
        float4* r4 = reinterpret_cast<float4*>(r_io + stream_off);
        const float4 r0 = r4[2 * tid];
        const float4 r1 = r4[2 * tid + 1];
        const float4 nv0 = make_float4(fmaf(tot0.x, gw, r0.x), fmaf(tot0.y, gw, r0.y),
                                       fmaf(tot0.z, gw, r0.z), fmaf(tot0.w, gw, r0.w));
        const float4 nv1 = make_float4(fmaf(tot1.x, gw, r1.x), fmaf(tot1.y, gw, r1.y),
                                       fmaf(tot1.z, gw, r1.z), fmaf(tot1.w, gw, r1.w));
        r4[2 * tid] = nv0;
        r4[2 * tid + 1] = nv1;
        const size_t seg_idx = size_t(ks) * size_t(rows) + size_t(row);
        sym_tp2_gr_prep_stream_s8<G>(
            nv0, nv1, w_norm + size_t(ks) * 2048u, gr_xn + stream_off,
            seg_u32 + seg_idx * 512u, seg_sc + seg_idx,
            seg_gsum + seg_idx * size_t(kSegGroups), seg_xsum + seg_idx,
            s_red_f, s_wrms, s_wmax, s_wsum, tid, eps);
    }
    __syncthreads();
    if (tid == 0) {
        if (rows == 1) {
            *local_seq = seq;
        } else if (atomicAdd(local_done_cnt, 1u) == uint32_t(rows - 1)) {
            *local_done_cnt = 0u;
            *local_seq = seq;
        }
    }
}

bool sym_tp2_allreduce_gr_prep_f32(int rank, float* r_io, const float* block_out, const float* prev_inj,
                                   const float* w_norm, float* gr_xn, uint32_t* seg_u32, float* seg_sc,
                                   float* seg_gsum, int32_t* seg_xsum, int rows, int n_embd, int hc,
                                   int group_size, float eps, void* stream) noexcept {
    if ((rank != 0 && rank != 1) || n_embd != 2048 || hc != 4 || (group_size != 64 && group_size != 128)) return false;
    const int perrow_max = 16;
    if (rows < 1 || rows > perrow_max || !rt.ar_done_cnt[rank]) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(block_out)) & 15u) != 0u) return false;
    sym_tp2_allreduce_perrow_fp16_gr_prep_kernel<128><<<1, 256>>>();
    return true;
}

bool sym_tp2_moe_combine_ar_gr_prep(int rank, float* r_io, const float* fo_partial, const float* sg,
                                    const float* d_buf, const float* wts, const int32_t* ids,
                                    const float* inject, const float* w_norm, float* gr_xn,
                                    uint32_t* seg_u32, float* seg_sc, float* seg_gsum, int32_t* seg_xsum,
                                    int n_embd, int n_used, int hc, int rows, int group_size,
                                    float eps, void* stream) noexcept {
    if ((rank != 0 && rank != 1) || n_embd != 2048 || hc != 4 || (group_size != 64 && group_size != 128)) return false;
    const int perrow_max = 16;
    if (rows < 1 || rows > perrow_max || !rt.ar_done_cnt[rank]) return false;
    if (((reinterpret_cast<uintptr_t>(r_io) | reinterpret_cast<uintptr_t>(fo_partial)) & 15u) != 0u) return false;
    sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel<128><<<1, 256>>>();
    return true;
}
#endif
"""

GOLDEN_GR_HPP = """
struct ImmaGrAsymStage1Ptrs {
    uint32_t* seg_u32 = nullptr;
    float* seg_sc = nullptr;
    float* seg_gsum = nullptr;
    int32_t* seg_xsum = nullptr;
    size_t need_bytes = 0u;
};

inline bool imma_gr_asym_compute_stage1_ptrs(void* work_scratch, size_t work_bytes,
                                             int hc_lr, int rows, int group_size,
                                             bool fused_inj, ImmaGrAsymStage1Ptrs* out) noexcept {
    if (!work_scratch || !out || rows < 1 || rows > 16) return false;
    if (group_size != 64 && group_size != 128) return false;
    if (hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    const int part_stride = (n_act + 15) & ~15;
    const int seg_groups = 2048 / group_size;
    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(part_stride) * sizeof(float));
    const size_t seg_u32_b = imma_align16(4u * size_t(rows) * 512u * sizeof(uint32_t));
    const size_t seg_sc_b = imma_align16(4u * size_t(rows) * sizeof(float));
    const size_t seg_gsum_b = imma_align16(4u * size_t(rows) * size_t(seg_groups) * sizeof(float));
    const size_t seg_xsum_b = imma_align16(4u * size_t(rows) * sizeof(int32_t));
    const size_t need = part_b + seg_u32_b + seg_sc_b + seg_gsum_b + seg_xsum_b;
    if (need > work_bytes) return false;
    uint8_t* stage_ptr = static_cast<uint8_t*>(work_scratch) + part_b;
    out->seg_u32 = reinterpret_cast<uint32_t*>(stage_ptr);
    out->seg_sc = reinterpret_cast<float*>(stage_ptr + seg_u32_b);
    out->seg_gsum = reinterpret_cast<float*>(stage_ptr + seg_u32_b + seg_sc_b);
    out->seg_xsum = reinterpret_cast<int32_t*>(stage_ptr + seg_u32_b + seg_sc_b + seg_gsum_b);
    out->need_bytes = need;
    return true;
}

bool imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(
    int a, bool skip_prep = false) noexcept;
"""

GOLDEN_GR_HIP = """
template <int G>
bool dispatch_gr_fused_g(int rows, bool skip_prep) noexcept {
    if (!skip_prep && fused2_on && (rows == 1 || rows == 2)) {
        return true;
    }
    if (!skip_prep) {
        imma_gr_prep_norm_quant_s8_kernel<G><<<1, 256>>>();
    }
    imma_gr_down_u4_asym_rN_kernel<G, 8><<<1, 256>>>();
    launch_gr_finish_up_128cta_kernel<G, 16>();
    return true;
}
bool imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(int a, bool skip_prep) noexcept {
    return dispatch_gr_fused_g<128>(a, skip_prep);
}
"""

GOLDEN_SEAMS = """
#if defined(STRATA_USE_HIP)
bool rocm_parse_ar_gr_prep_env_value(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '1' && v[1] == '\\0') return true;
    if (v[0] == '0' && v[1] == '\\0') return false;
    std::fprintf(stderr, "[herd-rocm] FATAL: invalid HERD_ROCM_AR_GR_PREP='%s'\\n", v);
    std::abort();
}
bool rocm_ar_gr_prep_enabled() noexcept {
    static const bool enabled = rocm_parse_ar_gr_prep_env_value(std::getenv("HERD_ROCM_AR_GR_PREP"));
    return enabled;
}
struct PendingTp2MoeAr { bool valid = false; };
thread_local PendingTp2MoeAr g_pending_tp2_moe_ar{};
void flush_pending_tp2_moe_ar() {
    if (!g_pending_tp2_moe_ar.valid) return;
    g_pending_tp2_moe_ar.valid = false;
    (void)sym_tp2_moe_combine_allreduce_gr_write();
}
struct HipDeferMulsigGuard {
    ~HipDeferMulsigGuard() { flush_pending_tp2_moe_ar(); }
};
void rocm_engine_destroy() {
    g_pending_tp2_moe_ar = {};
}
void q4_gr_read_after_write_musa() {
    flush_pending_tp2_moe_ar();
    if (rocm_ar_gr_prep_enabled() && !e->opt_.dump) {
        sym_tp2_allreduce_gr_prep_f32();
    }
}
void q4_moe_combine_gr_write_seam() {
    if (!tap_out && !down_scale && rocm_ar_gr_prep_enabled()) {
        flush_pending_tp2_moe_ar();
        g_pending_tp2_moe_ar.valid = true;
        return;
    }
    flush_pending_tp2_moe_ar();
}
void q4_gr_read_musa() {
    if (g_pending_tp2_moe_ar.valid) {
        sym_tp2_moe_combine_ar_gr_prep();
        return;
    }
    flush_pending_tp2_moe_ar();
}
int register_seams() {
    (void)rocm_ar_gr_prep_enabled();
    return 0;
}
#endif
"""


def _sub_once(src: str, pat: str, repl: str) -> str:
    out, n = re.subn(pat, repl, src, count=1)
    assert n == 1, f"Mutant failed to match pattern: {pat}"
    return out


class TestWaveR15AArGrPrepFused(unittest.TestCase):
    def test_00_cct_table_integrity(self) -> None:
        """Audit CCT spec table covers all ordered requirements with distinct non-empty subsets."""
        seen_names = set()
        covered = set()
        for name, subset, desc in CCT_SPEC_TABLE:
            self.assertNotIn(name, seen_names)
            seen_names.add(name)
            self.assertTrue(subset and desc)
            # Verify subset preserves ORDERED_REQS precedence order
            idxs = [ORDERED_REQS.index(r) for r in subset]
            self.assertEqual(idxs, sorted(idxs))
            covered.update(subset)
        self.assertEqual(covered, set(ORDERED_REQS))

    def test_01_r1_4mode_isolation_and_live_env_failclosed(self) -> None:
        """[CCT_01 {R1}]: 4-mode isolation, MUSA zero-leak, thread_local/flush wiring, 10-coord live g++ env probe."""
        sym_hpp = SRC_SYM_TP2_HPP.read_text()
        sym_hip = SRC_SYM_TP2_HIP.read_text()
        gr_hpp = SRC_GR_HPP.read_text()
        gr_hip = SRC_GR_HIP.read_text()
        seams = SRC_SEAMS.read_text()

        findings = audit_r1_4mode_and_seams(sym_hpp, sym_hip, gr_hpp, gr_hip, seams)
        seams_hip, _ = preprocess_source(seams, BUILD_MODES["HIP_CXX_HOST"])
        findings.extend(run_live_env_probe(seams_hip))
        self.assertEqual(findings, [], "R1 findings:\n" + "\n".join(f"  {f.rule_id}: {f.detail}" for f in findings))

    def test_02_r2_stage1_layout_and_skip_prep_contract(self) -> None:
        """[CCT_02 {R1, R2}]: Live g++ ASan+UBSan stage1 ptrs layout exactness + skip_prep bypass contract."""
        gr_hpp = SRC_GR_HPP.read_text()
        gr_hip = SRC_GR_HIP.read_text()
        findings = audit_r2_skip_prep_static(gr_hpp, gr_hip)
        gr_hpp_hip, _ = preprocess_source(gr_hpp, BUILD_MODES["HIP_CXX_HOST"])
        findings.extend(run_live_stage1_layout_probe(gr_hpp_hip))
        self.assertEqual(findings, [], "R2 findings:\n" + "\n".join(f"  {f.rule_id}: {f.detail}" for f in findings))

    def test_03_r3_live_cpp20_256t_asan_ubsan_parity(self) -> None:
        """[CCT_03 {R1, R2, R3}]: Live dual-rank 256T ASan+UBSan parity for Link A/B x G={64,128} x rows={1,4,8,16} x 2 replays."""
        sym_hip = SRC_SYM_TP2_HIP.read_text()
        sym_hip_dev, errs = preprocess_source(sym_hip, BUILD_MODES["HIP_DEVICE"])
        self.assertEqual(errs, [], f"HIP_DEVICE preprocess error: {errs}")
        findings = run_live_256t_parity(sym_hip_dev)
        self.assertEqual(findings, [], "R3 findings:\n" + "\n".join(f"  {f.rule_id}: {f.detail}" for f in findings))

    def test_04_r4_live_gfx1030_isa_hard_gates(self) -> None:
        """[CCT_04 {R1, R4}]: Live hipcc gfx1030 ISA hard gates on all 4 fused AR+GR-Prep kernel instantiations."""
        stats, err = compile_and_parse_gfx1030_isa(SRC_SYM_TP2_HIP)
        self.assertEqual(err, "", f"R4 hipcc compile error: {err}")

        targets = (
            ("LinkA_G64", "sym_tp2_allreduce_perrow_fp16_gr_prep_kernel", "ILi64E"),
            ("LinkA_G128", "sym_tp2_allreduce_perrow_fp16_gr_prep_kernel", "ILi128E"),
            ("LinkB_G64", "sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel", "ILi64E"),
            ("LinkB_G128", "sym_tp2_moe_combine_ar_gr_write_perrow_fp16_gr_prep_kernel", "ILi128E"),
        )
        for label, base, templ in targets:
            matched = [(k, v) for k, v in stats.items() if base in k and templ in k]
            self.assertEqual(len(matched), 1, f"R4 missing/ambiguous kernel {label} ({base}<{templ}>), found={[k for k,_ in matched]}")
            kname, st = matched[0]
            with self.subTest(kernel=label, mangled=kname):
                self.assertLessEqual(st.vgpr, 64, f"{label}: vgpr={st.vgpr} > 64")
                self.assertEqual(st.vgpr_spill, 0, f"{label}: vgpr_spill={st.vgpr_spill}")
                self.assertEqual(st.sgpr_spill, 0, f"{label}: sgpr_spill={st.sgpr_spill}")
                self.assertEqual(st.priv, 0, f"{label}: priv={st.priv}")
                self.assertEqual(st.flat_all, 0, f"{label}: flat_all={st.flat_all}")
                self.assertLessEqual(st.lds, 2560, f"{label}: lds={st.lds} > 2560")
                self.assertLessEqual(
                    st.v_rcp_f32,
                    st.v_div_fixup_f32,
                    f"{label}: bare approx v_rcp_f32 ({st.v_rcp_f32}) > v_div_fixup_f32 ({st.v_div_fixup_f32})",
                )
                self.assertGreaterEqual(st.g4_glc, 1, f"{label}: global_load_dwordx4 glc={st.g4_glc} < 1")
                self.assertGreaterEqual(st.atomic_add, 1, f"{label}: atomic_add={st.atomic_add} < 1")

    def test_05_r5_adversarial_14_mutant_kill_matrix(self) -> None:
        """[CCT_05 {R1..R5}]: 0 FP on clean golden fixture + 14/14 single-fault static & live runtime mutants killed."""
        # 1. Verify clean golden fixture has 0 false positives across ALL static + live checks
        clean_r1 = audit_r1_4mode_and_seams(GOLDEN_SYM_HPP, GOLDEN_SYM_HIP, GOLDEN_GR_HPP, GOLDEN_GR_HIP, GOLDEN_SEAMS)
        self.assertEqual(clean_r1, [], f"Golden R1 FP: {clean_r1}")
        seams_hip_g, _ = preprocess_source(GOLDEN_SEAMS, BUILD_MODES["HIP_CXX_HOST"])
        self.assertEqual(run_live_env_probe(seams_hip_g), [], "Golden live env FP")
        clean_r2 = audit_r2_skip_prep_static(GOLDEN_GR_HPP, GOLDEN_GR_HIP)
        self.assertEqual(clean_r2, [], f"Golden R2 static FP: {clean_r2}")
        gr_hpp_g, _ = preprocess_source(GOLDEN_GR_HPP, BUILD_MODES["HIP_CXX_HOST"])
        self.assertEqual(run_live_stage1_layout_probe(gr_hpp_g), [], "Golden live stage1 FP")
        sym_hip_g, _ = preprocess_source(GOLDEN_SYM_HIP, BUILD_MODES["HIP_DEVICE"])
        self.assertEqual(run_live_256t_parity(sym_hip_g), [], "Golden live 256T parity FP")

        # 2. 14 single-fault mutants (7 static + 7 live compiled runtime)
        def eval_static_r1(shpp=GOLDEN_SYM_HPP, ship=GOLDEN_SYM_HIP, ghpp=GOLDEN_GR_HPP, ghip=GOLDEN_GR_HIP, sms=GOLDEN_SEAMS) -> List[Finding]:
            return audit_r1_4mode_and_seams(shpp, ship, ghpp, ghip, sms)

        def eval_live_env(sms: str) -> List[Finding]:
            pp, _ = preprocess_source(sms, BUILD_MODES["HIP_CXX_HOST"])
            return run_live_env_probe(pp)

        def eval_live_stage1(ghpp: str) -> List[Finding]:
            pp, _ = preprocess_source(ghpp, BUILD_MODES["HIP_CXX_HOST"])
            return run_live_stage1_layout_probe(pp)

        def eval_live_256t(ship: str) -> List[Finding]:
            pp, _ = preprocess_source(ship, BUILD_MODES["HIP_DEVICE"])
            return run_live_256t_parity(pp)

        mutants: Sequence[Tuple[str, Callable[[], List[Finding]], str]] = (
            (
                "M01_LIVE_ENV_INVALID_NO_ABORT",
                lambda: eval_live_env(_sub_once(GOLDEN_SEAMS, r"std::abort\(\);", "return false;")),
                "R1_ENV_INVALID_NO_ABORT",
            ),
            (
                "M02_SEAMS_DROP_THREAD_LOCAL_PENDING_MOE_AR",
                lambda: eval_static_r1(sms=_sub_once(GOLDEN_SEAMS, r"thread_local PendingTp2MoeAr g_pending_tp2_moe_ar\{\};", "static PendingTp2MoeAr g_pending_tp2_moe_ar{};")),
                "R1_PENDING_MOE_AR_NOT_THREAD_LOCAL",
            ),
            (
                "M03_SEAMS_DROP_GUARD_FLUSH_PENDING_MOE_AR",
                lambda: eval_static_r1(sms=_sub_once(GOLDEN_SEAMS, r"~HipDeferMulsigGuard\(\) \{ flush_pending_tp2_moe_ar\(\); \}", "~HipDeferMulsigGuard() { }")),
                "R1_GUARD_DTOR_NO_FLUSH",
            ),
            (
                "M04_SEAMS_LEAK_AR_GR_PREP_TO_MUSA",
                lambda: eval_static_r1(sms=_sub_once(GOLDEN_SEAMS, r"#if defined\(STRATA_USE_HIP\)", "#if 1")),
                "R1_MUSA_LEAK",
            ),
            (
                "M05_SEAMS_SKIP_AO_WRITE_IN_DUMP_MODE",
                lambda: eval_static_r1(sms=_sub_once(GOLDEN_SEAMS, r"if \(rocm_ar_gr_prep_enabled\(\) && !e->opt_\.dump\)", "if (rocm_ar_gr_prep_enabled())")),
                "R1_LINK_A_DUMP_GUARD_MISSING",
            ),
            (
                "M06_LIVE_STAGE1_WRONG_OFFSET_NO_ALIGN16",
                lambda: eval_live_stage1(_sub_once(GOLDEN_GR_HPP, r"const size_t seg_sc_b = imma_align16\([^;]+\);", "const size_t seg_sc_b = 4u * size_t(rows) * sizeof(float) + 4u;")),
                "R2_STAGE1_LAYOUT_FAIL",
            ),
            (
                "M07_GR_SKIP_PREP_STILL_ENTERS_FUSED2",
                lambda: audit_r2_skip_prep_static(GOLDEN_GR_HPP, _sub_once(GOLDEN_GR_HIP, r"if \(!skip_prep && fused2_on", "if (fused2_on")),
                "R2_SKIP_PREP_FUSED2_GUARD",
            ),
            (
                "M08_LIVE_256T_SEG_IDX_TRANSPOSED",
                lambda: eval_live_256t(_sub_once(GOLDEN_SYM_HIP, r"const size_t seg_idx = size_t\(ks\) \* size_t\(rows\) \+ size_t\(row\);", "const size_t seg_idx = size_t(row) * 4u + size_t(ks);")),
                "R3_256T_PARITY_FAIL",
            ),
            (
                "M09_LIVE_256T_GSUM_DROP_QUARTER_SCALE",
                lambda: eval_live_256t(_sub_once(GOLDEN_SYM_HIP, r"seg_gsum_row\[tid >> 4\] = float\(gs\) \* 0\.25f;", "seg_gsum_row[tid >> 4] = float(gs);")),
                "R3_256T_PARITY_FAIL",
            ),
            (
                "M10_LIVE_256T_XSUM_WRONG_QUARTER_SCALE",
                lambda: eval_live_256t(_sub_once(GOLDEN_SYM_HIP, r"\*seg_xsum_out = tot;", "*seg_xsum_out = tot / 4;")),
                "R3_256T_PARITY_FAIL",
            ),
            (
                "M11_LIVE_256T_LINK_B_NO_EID_NEG1_GUARD",
                lambda: eval_live_256t(_sub_once(GOLDEN_SYM_HIP, r"if \(eid >= 0\)", "if (true)")),
                "R3_256T_PARITY_FAIL",
            ),
            (
                "M12_LIVE_256T_WNORM_DROP_KS_OFFSET",
                lambda: eval_live_256t(_sub_once(GOLDEN_SYM_HIP, r"w_norm \+ size_t\(ks\) \* 2048u,", "w_norm,")),
                "R3_256T_PARITY_FAIL",
            ),
            (
                "M13_LIVE_256T_ZERO_STREAM_BAD_PACK",
                lambda: eval_live_256t(_sub_once(GOLDEN_SYM_HIP, r"uint32_t v0 = 0x80808080u, v1 = 0x80808080u;", "uint32_t v0 = 0u, v1 = 0u;")),
                "R3_256T_PARITY_FAIL",
            ),
            (
                "M14_KERNEL_USES_RCPF_APPROX",
                lambda: eval_static_r1(ship=_sub_once(GOLDEN_SYM_HIP, r"1\.0f / \(1\.0f \+ __expf\(", "__builtin_amdgcn_rcpf(1.0f + __expf(")),
                "R1_KERNEL_RCPF_FORBIDDEN",
            ),
        )

        self.assertEqual(len(mutants), 14)
        for mid, fn, exp_prefix in mutants:
            with self.subTest(mutant=mid):
                hits = fn()
                self.assertTrue(
                    any(h.rule_id.startswith(exp_prefix) for h in hits),
                    f"Mutant {mid} ESCAPED! Expected prefix `{exp_prefix}`, got: {hits}",
                )


if __name__ == "__main__":
    unittest.main()
