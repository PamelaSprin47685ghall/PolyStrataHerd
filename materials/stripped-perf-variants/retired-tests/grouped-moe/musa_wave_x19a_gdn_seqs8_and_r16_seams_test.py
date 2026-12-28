#!/usr/bin/env python3
"""Wave X19-A independent adversarial TDD suite (pure CPU, no source edits, no remote GPU).

Covers Wave X19-A1 (seams.cpp + imma_repack.hip) and Wave X19-A2 (gdn_leap_gpu.hpp +
gdn_leap.hip + seams_qwen4.cpp):
  R1  Static contract audit:
      - q4_moe_sum_later unlocks n in [1..16] (whole_rec_ || (!graphs && !recording)),
        keeps tp2/sym_ep2 fail-closed, rows_of_/card_rows/n_ff_shexp==512 guards;
      - lin_raw PH128 consumption and herd_imma_can/arm_perhead128 accept rows <= 16;
      - imma_u8_router_and_shgate inline quant + fast_rN_kernel<4> accept rows <= 16.
  R2  Static contract audit:
      - gdn_leap_gpu.hpp step_seqs_fused gains trailing bool write_ph128 = false;
      - seqs8 kernel gains WRITE_PH128 + total_rows, forwards body<..., WRITE_PH128>(first, total_rows);
      - step_seqs_fused dispatches seqs8<false,true> + seqs4 support/guard;
      - seams_qwen4 generic rows_of_ path computes use_ph128 (n<=16, conv.n<=8), passes
        gdn_out_fp32/gdn_out_q/write_ph128 and calls arm_ph128 after return.
  R3  C++20 UBSan behavioral oracles:
      - q4_moe_sum_later decision matrix;
      - router rows 1..16 grid coverage & 128 KiB scratch bound;
      - PH128 layout/alignment/capacity for seqs8 total_rows 9..16.
  R4  12 single-fault mutants on a clean canonical fixture, each killed by its exact rule id.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[3]
SEAMS = ROOT / "features/grouped-moe/src/seams.cpp"
REPACK = ROOT / "features/grouped-moe/src/imma_repack.hip"
GDN_HPP = ROOT / "features/leapquant-v3/include/leapquant/gdn_leap_gpu.hpp"
GDN_HIP = ROOT / "features/leapquant-v3/src/gdn_leap.hip"
SEAMS_Q4 = ROOT / "features/leapquant-v3/src/seams_qwen4.cpp"


def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _match_brace(src: str, open_idx: int) -> int:
    depth = 0
    i = open_idx
    n = len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
            continue
        if ch in ('"', "'"):
            in_str = ch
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


def extract_function(src: str, name: str, prefix_pat: str = r"(?:bool|void|int|float)\b") -> Optional[str]:
    clean = strip_comments(src)
    pat = re.compile(prefix_pat + r"[\s\w:*&<>]*\b" + re.escape(name) + r"\s*\([^)]*\)[^{;]*\{", re.S)
    m = pat.search(clean)
    if not m:
        return None
    open_idx = m.end() - 1
    close_idx = _match_brace(clean, open_idx)
    if close_idx < 0:
        return None
    return clean[m.start() : close_idx + 1]


def extract_block_after(src: str, needle_regex: str, span: int = 3500) -> Optional[str]:
    clean = strip_comments(src)
    m = re.search(needle_regex, clean)
    if not m:
        return None
    open_idx = clean.find("{", m.end() - 1)
    if open_idx < 0 or open_idx - m.end() > 200:
        return None
    close_idx = _match_brace(clean, open_idx)
    if close_idx < 0:
        return None
    return clean[m.start() : close_idx + 1]


# ---------------------------------------------------------------------------
# R1 static audit: seams.cpp + imma_repack.hip
# ---------------------------------------------------------------------------

def audit_r1_seams(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    fn = extract_function(src, "q4_moe_sum_later")
    if fn is None:
        return [("R1_MOE_SUM_LATER_FN_MISSING", "q4_moe_sum_later not found in seams.cpp")]

    # tp2/sym_ep2 fail-closed guard must remain (checked before anything else).
    if not re.search(
        r"if\s*\(\s*(?:gm::)?tp2_is_ready\s*\(\s*\)\s*\|\|\s*(?:gm::)?sym_ep2_is_ready\s*\(\s*\)\s*\)\s*return\s+false\s*;",
        fn,
    ):
        errs.append(("R1_MOE_SUM_LATER_GUARD_TP2_MISSING",
                     "q4_moe_sum_later must keep `if (gm::tp2_is_ready() || gm::sym_ep2_is_ready()) return false;`"))

    if not re.search(r"original_q4_moe_sum_later\s*\(\s*e\s*,\s*n\s*\)", fn):
        errs.append(("R1_MOE_SUM_LATER_ORIG_MISSING", "q4_moe_sum_later must retain original_q4_moe_sum_later(e, n)"))

    # Final return expression (after original_q4_moe_sum_later check).
    rets = list(re.finditer(r"\breturn\s+([^;]+);", fn))
    final_ret = rets[-1].group(1) if rets else ""

    if not re.search(r"\bn\s*>=\s*1\s*&&\s*n\s*<=\s*16\b", final_ret):
        errs.append(("R1_MOE_SUM_LATER_N16_MISSING",
                     f"final return must allow n <= 16; got: {final_ret[:200]}"))
    if re.search(r"\bn\s*<=\s*8\b", final_ret):
        errs.append(("R1_MOE_SUM_LATER_N16_MISSING",
                     "final return still caps n <= 8"))

    if not re.search(r"whole_rec_", final_ret):
        errs.append(("R1_MOE_SUM_LATER_WHOLE_REC_MISSING",
                     "final return must allow whole_rec_ (or !graphs && !recording_)"))
    if not re.search(r"!\s*e->opt_\.graphs\s*&&\s*!\s*e->recording_", final_ret):
        errs.append(("R1_MOE_SUM_LATER_WHOLE_REC_MISSING",
                     "final return must allow `!e->opt_.graphs && !e->recording_` for non-graph paths"))

    required_guards = [
        ("R1_MOE_SUM_LATER_GUARD_ROWS_OF_MISSING", r"!\s*e->rows_of_", "!e->rows_of_"),
        ("R1_MOE_SUM_LATER_GUARD_CARD_ROWS_MISSING",
         r"n\s*\*\s*e->n_used_\s*<=\s*e->card_rows\s*\(\s*\)|e->n_used_\s*\*\s*n\s*<=\s*e->card_rows\s*\(\s*\)",
         "n * e->n_used_ <= e->card_rows()"),
        ("R1_MOE_SUM_LATER_GUARD_ALL_CACHED_MISSING", r"e->all_cached\s*\(\s*\)", "e->all_cached()"),
        ("R1_MOE_SUM_LATER_GUARD_CARD_FAR_MISSING", r"!\s*e->card_far_", "!e->card_far_"),
        ("R1_MOE_SUM_LATER_GUARD_BELL_MISSING", r"!\s*e->bell_", "!e->bell_"),
        ("R1_MOE_SUM_LATER_GUARD_DUMP_MISSING", r"!\s*e->opt_\.dump", "!e->opt_.dump"),
        ("R1_MOE_SUM_LATER_GUARD_BLOCK_PASS_MISSING", r"!\s*e->block_pass_", "!e->block_pass_"),
        ("R1_MOE_SUM_LATER_NFF512_MISSING", r"e->n_ff_shexp_\s*==\s*512", "e->n_ff_shexp_ == 512"),
    ]
    for code, pat, text in required_guards:
        if not re.search(pat, final_ret):
            errs.append((code, f"final return missing guard `{text}`"))

    # lin_raw PH128 consumption block widened to rows <= 16.
    ph_block = extract_block_after(src, r"if\s*\(\s*g_pending_ph128\.valid\s*\)")
    if ph_block is None:
        errs.append(("R1_LIN_RAW_PH128_BLOCK_MISSING", "g_pending_ph128 consumption block not found"))
    else:
        if not re.search(r"\brows\s*>=\s*1\s*&&\s*rows\s*<=\s*16\b", ph_block):
            errs.append(("R1_LIN_RAW_PH128_R16_MISSING",
                         "lin_raw g_pending_ph128 consumer must accept rows <= 16"))
        if not re.search(r"imma_u4_dense_decode_perhead128", ph_block):
            errs.append(("R1_LIN_RAW_PH128_R16_MISSING",
                         "lin_raw g_pending_ph128 block must still call imma_u4_dense_decode_perhead128"))

    can_fn = extract_function(src, "herd_imma_can_perhead128_wo")
    if can_fn is None:
        errs.append(("R1_PERHEAD128_CAN_FN_MISSING", "herd_imma_can_perhead128_wo not found"))
    else:
        if not re.search(r"\brows\s*>\s*16\b", can_fn) or re.search(r"\brows\s*>\s*8\b", can_fn):
            errs.append(("R1_PERHEAD128_CAN_R16_MISSING",
                         "herd_imma_can_perhead128_wo must reject rows > 16 (not rows > 8)"))

    arm_fn = extract_function(src, "herd_imma_arm_pending_perhead128")
    if arm_fn is None:
        errs.append(("R1_PERHEAD128_ARM_FN_MISSING", "herd_imma_arm_pending_perhead128 not found"))
    else:
        if not re.search(r"\brows\s*>\s*16\b", arm_fn) or re.search(r"\brows\s*>\s*8\b", arm_fn):
            errs.append(("R1_PERHEAD128_ARM_R16_MISSING",
                         "herd_imma_arm_pending_perhead128 must reject rows > 16 (not rows > 8)"))

    return errs


def audit_r1_repack(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    fn = extract_function(src, "imma_u8_router_and_shgate")
    if fn is None:
        return [("R1_ROUTER_FN_MISSING", "imma_u8_router_and_shgate not found in imma_repack.hip")]

    if not re.search(r"\brows\s*>=\s*1\s*&&\s*rows\s*<=\s*16\b", fn):
        errs.append(("R1_ROUTER_INLINE_R16_MISSING",
                     "imma_u8_router_and_shgate inline quant gate must allow rows <= 16"))
    if re.search(r"if\s*\(\s*rows\s*>=\s*1\s*&&\s*rows\s*<=\s*8\b", fn):
        errs.append(("R1_ROUTER_INLINE_R16_MISSING",
                     "imma_u8_router_and_shgate still contains rows <= 8 inline gate"))

    if not re.search(r"rgrid\s*\(\s*grid_x\s*,\s*unsigned\s*\(\s*\(\s*rows\s*\+\s*3\s*\)\s*/\s*4\s*\)\s*\)", fn):
        errs.append(("R1_ROUTER_FAST_R4_MISSING",
                     "imma_u8_router_and_shgate must build rgrid(grid_x, unsigned((rows + 3) / 4))"))
    if not re.search(r"fast_rN_kernel\s*<[^>]*,\s*4\s*>\s*<<<", fn):
        errs.append(("R1_ROUTER_FAST_R4_MISSING",
                     "imma_u8_router_and_shgate must dispatch fast_rN_kernel<..., 4>"))

    if not re.search(r"HERD_MUSA_ROUTER_FAST", fn):
        errs.append(("R1_ROUTER_FAST_ENV_MISSING", "HERD_MUSA_ROUTER_FAST fail-closed toggle missing"))
    if not re.search(r"std::abort\s*\(\s*\)", fn):
        errs.append(("R1_ROUTER_FAST_ENV_MISSING", "HERD_MUSA_ROUTER_FAST invalid value must abort"))
    if not re.search(r"codes_b\s*\+\s*sc_b\s*\+\s*su_b\s*<=\s*x_scratch_bytes", fn):
        errs.append(("R1_ROUTER_SCRATCH_GUARD_MISSING",
                     "imma_u8_router_and_shgate must retain codes_b + sc_b + su_b <= x_scratch_bytes guard"))

    return errs


# ---------------------------------------------------------------------------
# R2 static audit: ABI + GDN seqs8 + seams_qwen4 wiring
# ---------------------------------------------------------------------------

def audit_r2_hpp(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(src)
    m = re.search(r"void\s+leap_q4_gdn_raw_fp16_step_seqs_fused\s*\(([^;]*?)\)\s*;", clean, re.S)
    if not m:
        return [("R2_GDN_STEP_FUSED_DECL_MISSING", "leap_q4_gdn_raw_fp16_step_seqs_fused declaration not found")]
    params = m.group(1)
    if not re.search(r"bool\s+write_ph128\s*=\s*false\b", params):
        errs.append(("R2_GDN_STEP_FUSED_DECL_WRITE_PH128_MISSING",
                     "declaration must append `bool write_ph128 = false` as default trailing parameter"))
    return errs


def audit_r2_hip(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(src)

    # Locate seqs8 kernel definition (template line + signature + body).
    km = re.search(r"template\s*<[^>]*>\s*__global__[^{]*\b"
                   r"leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel\s*\(", clean, re.S)
    seqs8_body = None
    seqs8_sig = ""
    if km is None:
        errs.append(("R2_SEQS8_KERNEL_MISSING", "seqs8 kernel definition not found"))
    else:
        # Find opening brace of kernel body after signature.
        m_sig = re.search(r"leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel\s*\(([^)]*)\)", clean[km.start():], re.S)
        if m_sig:
            seqs8_sig = m_sig.group(1)
        ob = clean.find("{", km.start() + (m_sig.end() if m_sig else 0))
        cb = _match_brace(clean, ob) if ob >= 0 else -1
        if ob >= 0 and cb > ob:
            seqs8_body = clean[km.start() : cb + 1]
            template_txt = clean[km.start() : clean.find("__global__", km.start())]
            if not re.search(r"bool\s+WRITE_Q8\s*=\s*true\s*,\s*bool\s+WRITE_PH128\s*=\s*false", template_txt):
                errs.append(("R2_SEQS8_TEMPLATE_PH128_MISSING",
                             "seqs8 kernel template must be <bool WRITE_Q8 = true, bool WRITE_PH128 = false>"))
            if not re.search(r"\bint\s+total_rows\s*=\s*0\b", seqs8_sig):
                errs.append(("R2_SEQS8_TOTAL_ROWS_MISSING",
                             "seqs8 kernel must accept `int total_rows = 0`"))
            if not re.search(r"if\s+constexpr\s*\(\s*WRITE_PH128\s*\)\s*\{\s*q8_p\s*=\s*out_q8\s*;", seqs8_body, re.S):
                errs.append(("R2_SEQS8_Q8P_ASSIGN_MISSING",
                             "seqs8 kernel must set q8_p = out_q8 under WRITE_PH128"))
            body_call = re.search(r"leap_q4_gdn_raw_fp16_head32_512_musa_body\s*<([^>]*)>\s*\(([^;]*?)\)\s*;",
                                  seqs8_body, re.S)
            if not body_call:
                errs.append(("R2_SEQS8_BODY_FORWARD_MISSING",
                             "seqs8 kernel must call leap_q4_gdn_raw_fp16_head32_512_musa_body<...>"))
            else:
                targs = body_call.group(1)
                cargs = body_call.group(2)
                if "WRITE_PH128" not in targs:
                    errs.append(("R2_SEQS8_BODY_FORWARD_MISSING",
                                 "seqs8 body call template args must forward WRITE_PH128"))
                if not (re.search(r"\bfirst\b", cargs) and re.search(r"\btotal_rows\b", cargs)):
                    errs.append(("R2_SEQS8_BODY_FORWARD_MISSING",
                                 "seqs8 body call must forward `first` and `total_rows` PH128 base args"))

    # step_seqs_fused definition in .hip
    fn = extract_function(src, "leap_q4_gdn_raw_fp16_step_seqs_fused")
    if fn is None:
        errs.append(("R2_STEP_FUSED_DEF_MISSING", "step_seqs_fused definition not found in gdn_leap.hip"))
    else:
        sig = fn.split("{", 1)[0]
        if not re.search(r"\bbool\s+write_ph128\b", sig):
            errs.append(("R2_STEP_FUSED_DEF_WRITE_PH128_MISSING",
                         "step_seqs_fused definition must accept trailing bool write_ph128"))
        # seqs8 WRITE_PH128 dispatch
        m8 = re.search(r"leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel\s*<\s*false\s*,\s*true\s*>", fn)
        if not m8:
            errs.append(("R2_STEP_FUSED_SEQS8_PH128_DISPATCH_MISSING",
                         "step_seqs_fused must instantiate seqs8_musa_kernel<false, true>"))
        else:
            ctx = fn[max(0, m8.start() - 500) : m8.end() + 500]
            if "write_ph128" not in ctx:
                errs.append(("R2_STEP_FUSED_SEQS8_PH128_DISPATCH_MISSING",
                             "seqs8<false,true> dispatch must be guarded by write_ph128"))
        # seqs4 support or explicit guard
        m4 = re.search(r"leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel\s*<\s*false\s*,\s*false\s*,\s*true\s*>", fn)
        seqs4_guard = re.search(r"require_arg\s*\([^;]*write_ph128[^;]*\)", fn, re.S)
        if m4:
            ctx4 = fn[max(0, m4.start() - 500) : m4.end() + 500]
            if "write_ph128" not in ctx4:
                errs.append(("R2_STEP_FUSED_SEQS4_OR_GUARD_MISSING",
                             "seqs4<false,false,true> dispatch must be guarded by write_ph128"))
        elif not seqs4_guard:
            errs.append(("R2_STEP_FUSED_SEQS4_OR_GUARD_MISSING",
                         "step_seqs_fused must either support seqs4 WRITE_PH128 or guard write_ph128 via require_arg"))

    return errs


def audit_r2_seams_q4(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(src)
    call_idx = clean.find("leap_q4_gdn_raw_fp16_step_seqs_fused(")
    if call_idx < 0:
        return [("R2_SEAMS_Q4_STEP_CALL_MISSING",
                 "leap_q4_gdn_raw_fp16_step_seqs_fused call not found in seams_qwen4.cpp")]

    # Extract full call arguments (balanced parens).
    open_p = clean.find("(", call_idx)
    depth = 0
    i = open_p
    while i < len(clean):
        if clean[i] == "(":
            depth += 1
        elif clean[i] == ")":
            depth -= 1
            if depth == 0:
                break
        i += 1
    call_args = clean[open_p + 1 : i] if i < len(clean) else ""
    before = clean[max(0, call_idx - 2500) : call_idx]
    after = clean[i + 1 : min(len(clean), i + 1500)]

    # Gate computation: must contain n <= 16, conv.n <= 8, can_ph128/arm_ph128, musa_wo_perhead128_enabled,
    # raw_wo_q8 == nullptr, e->q8_ != nullptr, !e->opt_.dump, v_heads_*s_dim_ == b.wo.n_in.
    gate_win = before[-1600:]
    gate_checks = [
        ("musa_wo_perhead128_enabled", r"musa_wo_perhead128_enabled\s*\(\s*\)"),
        ("raw_wo_q8 == nullptr", r"raw_wo_q8\s*==\s*nullptr"),
        ("!e->opt_.dump", r"!\s*e->opt_\.dump"),
        ("e->q8_ != nullptr", r"e->q8_\s*!=\s*nullptr"),
        ("n <= 16", r"\bn\s*>=\s*[12]\s*&&\s*n\s*<=\s*16\b"),
        ("conv.n <= 8", r"conv\.n\s*>=\s*1\s*&&\s*conv\.n\s*<=\s*8\b"),
        ("can_ph128", r"\bcan_ph128\b"),
        ("arm_ph128", r"\barm_ph128\b"),
    ]
    for label, pat in gate_checks:
        if not re.search(pat, gate_win):
            errs.append(("R2_SEAMS_Q4_PH128_GATE_MISSING",
                         f"generic rows_of_ use_ph128 gate missing `{label}` near step_seqs_fused call"))

    if not re.search(r"\bgdn_out_q\s*=\s*use_ph128\s*\?\s*e->q8_\s*:\s*raw_wo_q8\s*;", gate_win):
        errs.append(("R2_SEAMS_Q4_OUT_Q_MISSING",
                     "must define `gdn_out_q = use_ph128 ? e->q8_ : raw_wo_q8;`"))
    if not re.search(r"\bgdn_out_fp32\s*=\s*use_ph128\s*\?\s*nullptr\s*:\s*e->gated_\s*;", gate_win):
        errs.append(("R2_SEAMS_Q4_OUT_FP32_MISSING",
                     "must define `gdn_out_fp32 = use_ph128 ? nullptr : e->gated_;`"))

    if not re.search(r"\bgdn_out_fp32\b", call_args):
        errs.append(("R2_SEAMS_Q4_OUT_FP32_MISSING", "step_seqs_fused call must pass gdn_out_fp32"))
    if not re.search(r"\bgdn_out_q\b", call_args):
        errs.append(("R2_SEAMS_Q4_OUT_Q_MISSING", "step_seqs_fused call must pass gdn_out_q"))
    # write_ph128 must be passed as trailing arg (or followed by optional trailing d_parity in Wave X20-B).
    if not re.search(r"(?:,\s*use_ph128(?:\s*,\s*d_parity)?\s*$|\bwrite_ph128\s*=\s*use_ph128\b)", call_args.strip()):
        errs.append(("R2_SEAMS_Q4_WRITE_PH128_ARG_MISSING",
                     "step_seqs_fused call must pass write_ph128 = use_ph128"))

    if not re.search(
        r"if\s*\(\s*use_ph128\s*\)\s*\{?\s*arm_ph128\s*\(\s*e->gated_\s*,\s*e->q8_\s*,\s*int\s*\(\s*b\.wo\.n_in\s*\)\s*,\s*n\s*,\s*e->st_\s*\)\s*;",
        after,
    ):
        errs.append(("R2_SEAMS_Q4_ARM_CALL_MISSING",
                     "after step_seqs_fused must call `if (use_ph128) arm_ph128(e->gated_, e->q8_, int(b.wo.n_in), n, e->st_);`"))

    return errs


# ---------------------------------------------------------------------------
# R3 C++20 UBSan behavioral oracle
# ---------------------------------------------------------------------------

ORACLE_CPP = r'''
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

struct SumState {
    int n;
    bool whole_rec;
    bool graphs;
    bool recording;
    bool all_cached;
    bool card_far;
    bool bell;
    bool rows_of;
    bool dump;
    bool block_pass;
    bool tp2_ready;
    bool sym_ep2_ready;
    int n_used;
    int card_rows;
    int n_ff_shexp;
};

static bool expected_sum_later(const SumState& s) {
    if (s.tp2_ready || s.sym_ep2_ready) return false;
    const bool orig = s.whole_rec && !s.bell && !s.rows_of && !s.dump && s.n >= 1 && s.n <= 8;
    if (orig) return true;
    return (s.whole_rec || (!s.graphs && !s.recording)) &&
           s.all_cached && !s.card_far && !s.bell && !s.rows_of &&
           !s.dump && !s.block_pass &&
           s.n >= 1 && s.n <= 16 &&
           (s.n * s.n_used <= s.card_rows) &&
           s.n_ff_shexp == 512;
}

static size_t align16(size_t x) { return (x + 15u) & ~size_t(15u); }

static size_t ph128_row_bytes(int n_in) {
    return size_t(n_in) + size_t(n_in >> 7) * (sizeof(float) + sizeof(int32_t));
}

int main() {
    // --- Oracle 1: q4_moe_sum_later decision matrix ---
    int checked1 = 0;
    for (int n : {0, 1, 8, 9, 16, 17}) {
        for (int whole : {0, 1}) {
            for (int graphs : {0, 1}) {
                for (int rows_of : {0, 1}) {
                    for (int cr : {64, 128, 272}) {
                        for (int tp2 : {0, 1}) {
                            SumState s{};
                            s.n = n;
                            s.whole_rec = whole != 0;
                            s.graphs = graphs != 0;
                            s.recording = false;
                            s.all_cached = true;
                            s.card_far = false;
                            s.bell = false;
                            s.rows_of = rows_of != 0;
                            s.dump = false;
                            s.block_pass = false;
                            s.tp2_ready = tp2 != 0;
                            s.sym_ep2_ready = false;
                            s.n_used = 8;
                            s.card_rows = cr;
                            s.n_ff_shexp = 512;
                            bool got = expected_sum_later(s);
                            if (tp2) {
                                if (got) { std::printf("FAIL O1_TP2_GUARD\n"); return 1; }
                            }
                            if (rows_of && got) { std::printf("FAIL O1_ROWS_OF_GUARD\n"); return 1; }
                            if (n >= 9 && n <= 16 && n * 8 > cr && got) {
                                std::printf("FAIL O1_CARD_ROWS_GUARD n=%d cr=%d\n", n, cr); return 1;
                            }
                            if (tp2 == 0 && n == 16 && whole == 0 && graphs == 0 && rows_of == 0 && cr == 128 && got != true) {
                                std::printf("FAIL O1_WS_N16_OPEN\n"); return 1;
                            }
                            if (tp2 == 0 && n == 9 && whole == 0 && graphs == 1 && rows_of == 0 && got) {
                                std::printf("FAIL O1_GRAPHS_NOT_WHOLE\n"); return 1;
                            }
                            ++checked1;
                        }
                    }
                }
            }
        }
    }
    // Additional failure-path axes: bell / dump / block_pass / all_cached / card_far / recording
    for (int bad = 0; bad < 6; ++bad) {
        SumState s{};
        s.n = 12; s.whole_rec = false; s.graphs = false; s.recording = false;
        s.all_cached = true; s.card_far = false; s.bell = false; s.rows_of = false;
        s.dump = false; s.block_pass = false; s.tp2_ready = false; s.sym_ep2_ready = false;
        s.n_used = 8; s.card_rows = 272; s.n_ff_shexp = 512;
        if (bad == 0) s.bell = true;
        if (bad == 1) s.dump = true;
        if (bad == 2) s.block_pass = true;
        if (bad == 3) s.all_cached = false;
        if (bad == 4) s.card_far = true;
        if (bad == 5) s.n_ff_shexp = 256;
        if (expected_sum_later(s)) { std::printf("FAIL O1_BAD_AXIS_%d\n", bad); return 1; }
        ++checked1;
    }

    // --- Oracle 2: router rows 1..16 grid coverage & 128 KiB scratch bound ---
    int checked2 = 0;
    const size_t kMoeXnCacheBytes = size_t(128) << 10;
    const size_t scratch_budget = kMoeXnCacheBytes - 256u;
    for (int n_expert : {256, 512, 1024}) {
        for (int rows = 1; rows <= 16; ++rows) {
            const int grid_y = (rows + 3) / 4;
            std::vector<int> seen(size_t(rows), 0);
            for (int by = 0; by < grid_y; ++by) {
                const int row_base = by * 4;
                const int rem = std::min(4, rows - row_base);
                for (int ri = 0; ri < rem; ++ri) {
                    const int r = row_base + ri;
                    if (r < 0 || r >= rows) { std::printf("FAIL O2_OOB\n"); return 1; }
                    seen[size_t(r)]++;
                }
            }
            for (int r = 0; r < rows; ++r) {
                if (seen[size_t(r)] != 1) { std::printf("FAIL O2_COVER rows=%d r=%d\n", rows, r); return 1; }
            }
            const size_t codes_b = align16(size_t(rows) * 2048u);
            const size_t sc_b = align16(size_t(rows) * sizeof(float));
            const size_t su_b = align16(size_t(rows) * sizeof(uint32_t));
            if (codes_b + sc_b + su_b > scratch_budget) {
                std::printf("FAIL O2_SCRATCH rows=%d\n", rows); return 1;
            }
            const int grid_x = (n_expert + 7) >> 3;
            if (grid_x * 8 < n_expert) { std::printf("FAIL O2_GRIDX\n"); return 1; }
            ++checked2;
        }
    }

    // --- Oracle 3: seqs8 WRITE_PH128 layout/alignment/capacity ---
    int checked3 = 0;
    const int d_inner = 4096;
    const size_t q8_cap = size_t(16) * 4608u; // e->q8_ row width >= 4608 for 16 rows
    for (int total_rows = 9; total_rows <= 16; ++total_rows) {
        // Build seq batches with n in [5..8], each 1 or 2 rows summing exactly to total_rows.
        for (int nseq = 5; nseq <= 8; ++nseq) {
            if (total_rows < nseq || total_rows > 2 * nseq) continue;
            std::vector<int> rows(size_t(nseq), 1);
            int rem = total_rows - nseq;
            for (int s = 0; s < nseq && rem > 0; ++s, --rem) rows[size_t(s)] = 2;
            int sum = 0;
            for (int r : rows) sum += r;
            if (sum != total_rows) { std::printf("FAIL O3_BATCH_BUILD\n"); return 1; }
            const bool use_seqs4 = (nseq <= 4);
            const bool use_seqs8 = (!use_seqs4 && nseq <= 8);
            if (!use_seqs8) { std::printf("FAIL O3_SEQS8_SELECT\n"); return 1; }

            const size_t row_b = ph128_row_bytes(d_inner); // 4352
            if (row_b != 4352u) { std::printf("FAIL O3_ROW_BYTES\n"); return 1; }
            const size_t total_bytes = size_t(total_rows) * row_b;
            if (total_bytes > q8_cap) { std::printf("FAIL O3_CAP\n"); return 1; }
            const size_t x_region = size_t(total_rows) * 4096u;
            const size_t sc_region = size_t(total_rows) * 32u * sizeof(float);
            const size_t bi_region = size_t(total_rows) * 32u * sizeof(int32_t);
            if (x_region + sc_region + bi_region != total_bytes) {
                std::printf("FAIL O3_REGION_SUM\n"); return 1;
            }
            std::vector<int> covered(size_t(total_rows), 0);
            int first = 0;
            for (int s = 0; s < nseq; ++s) {
                // Pointer arithmetic used by seqs8 body with q8_p = out_q8.
                const size_t row0 = size_t(first);
                if (row0 + size_t(rows[size_t(s)]) > size_t(total_rows)) {
                    std::printf("FAIL O3_ROW_RANGE\n"); return 1;
                }
                for (int rr = 0; rr < rows[size_t(s)]; ++rr) {
                    const size_t row = row0 + size_t(rr);
                    const size_t x_off = row * size_t(1024) * sizeof(uint32_t);
                    const size_t sc_off = x_region + row * size_t(32) * sizeof(float);
                    const size_t bi_off = x_region + sc_region + row * size_t(32) * sizeof(int32_t);
                    if (x_off + size_t(1024) * sizeof(uint32_t) > x_region) {
                        std::printf("FAIL O3_X_OVERLAP\n"); return 1;
                    }
                    if (sc_off < x_region || sc_off + size_t(32) * sizeof(float) > x_region + sc_region) {
                        std::printf("FAIL O3_SC_RANGE\n"); return 1;
                    }
                    if (bi_off < x_region + sc_region || bi_off + size_t(32) * sizeof(int32_t) > total_bytes) {
                        std::printf("FAIL O3_BI_RANGE\n"); return 1;
                    }
                    if ((x_off % 16u) != 0 || (sc_off % 16u) != 0 || (bi_off % 16u) != 0) {
                        std::printf("FAIL O3_ALIGN\n"); return 1;
                    }
                    covered[row]++;
                }
                first += rows[size_t(s)];
            }
            if (first != total_rows) { std::printf("FAIL O3_FIRST_TOTAL\n"); return 1; }
            for (int r = 0; r < total_rows; ++r) {
                if (covered[size_t(r)] != 1) { std::printf("FAIL O3_COVER r=%d\n", r); return 1; }
            }
            ++checked3;
        }
    }

    std::printf("ORACLE_X19A_OK checked1=%d checked2=%d checked3=%d\n", checked1, checked2, checked3);
    return 0;
}
'''


# ---------------------------------------------------------------------------
# R4 clean fixture + 12 single-fault mutants
# ---------------------------------------------------------------------------

FIX_SEAMS = r'''
bool q4_moe_sum_later(const Qwen4* e, int n) {
    if (gm::tp2_is_ready() || gm::sym_ep2_is_ready()) return false;
    if (e && gm::sym_tp2_lookup_engine(e) != nullptr) {
        return e->all_cached() && !e->card_far_ && !e->bell_ && !e->opt_.dump && !e->block_pass_ &&
               n >= 1 && n <= 31 && (n * e->n_used_ <= e->card_rows()) &&
               (e->n_ff_shexp_ == 256 || e->n_ff_shexp_ == 512);
    }
    if (original_q4_moe_sum_later(e, n)) return true;
    return e && (e->whole_rec_ || (!e->opt_.graphs && !e->recording_)) &&
           e->all_cached() && !e->card_far_ && !e->bell_ && !e->rows_of_ &&
           !e->opt_.dump && !e->block_pass_ &&
           n >= 1 && n <= 16 && (n * e->n_used_ <= e->card_rows()) &&
           e->n_ff_shexp_ == 512;
}

void lin_raw_dummy() {
    if (g_pending_ph128.valid) {
        const auto p = g_pending_ph128;
        clear_pending_ph128();
        if (rows >= 1 && rows <= 16) {
            const gm::ImmaPerHead128X px = gm::imma_ph128_view_from_q8(p.q8, u4->n_in, rows);
            if (gm::imma_u4_dense_decode_perhead128(*u4, px, y, e->st_, w.scale)) return;
        }
    }
}

extern "C" bool herd_imma_can_perhead128_wo(
    const void* wo_p, int n_in, int n_out, int rows) noexcept {
    if (!wo_p || rows < 1 || rows > 16 || (n_in != 2048 && n_in != 4096)) return false;
    return true;
}

extern "C" void herd_imma_arm_pending_perhead128(
    const void* expected_x, void* q8_buf, int n_in, int rows, void* stream) noexcept {
    if (!expected_x || !q8_buf || (n_in != 2048 && n_in != 4096) || rows < 1 || rows > 16 || !stream) {
        clear_pending_ph128();
        return;
    }
    g_pending_ph128 = {expected_x, q8_buf, n_in, rows, stream, true};
}
'''

FIX_REPACK = r'''
bool imma_u8_router_and_shgate(const ImmaU8Meta& w_router, const void* w_shgate, bool shgate_bf16,
                               const float* xn, float* rl_out, float* sg_out,
                               int rows, void* x_scratch, size_t x_scratch_bytes,
                               void* stream, float router_scale, ImmaCompactX* out_cx) {
    static const bool router_fast = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_ROUTER_FAST");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_ROUTER_FAST\n");
        std::abort();
    }();
    if (rows >= 1 && rows <= 16 && w_router.n_in == 2048 && w_router.n_out > 0 && (w_router.n_out & 63) == 0) {
        const size_t codes_b = imma_align16(size_t(rows) * 2048u);
        const size_t sc_b = imma_align16(size_t(rows) * sizeof(float));
        const size_t su_b = imma_align16(size_t(rows) * sizeof(uint32_t));
        if (codes_b + sc_b + su_b <= x_scratch_bytes) {
            const unsigned grid_x = unsigned((w_router.n_out + 7) >> 3);
            if (rows == 1) {
                (void)shgate_bf16;
            } else {
                const dim3 rgrid(grid_x, unsigned((rows + 3) / 4));
                if (router_fast) {
                    imma_u8_router_shgate_fast_rN_kernel<true, 4><<<rgrid, 256, 0, s>>>(
                        w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out,
                        router_scale, w_router.n_out, rows);
                }
            }
            return true;
        }
    }
    (void)x_scratch;
    (void)out_cx;
    return false;
}
'''

FIX_GDN_HPP = r'''
void leap_q4_gdn_raw_fp16_step_seqs_fused(
    const float* qkv_gate,
    const float* beta_alpha,
    const float* conv_w,
    float* const* past,
    float* const* past_snap,
    float* qkv_tmp,
    float* alpha_tmp,
    float* beta_tmp,
    const float* dt,
    const float* a,
    const SeqBatch& seqs,
    const float* o_norm,
    float* out,
    int dim,
    int n_head,
    int k_heads,
    int rows,
    float norm_eps,
    void* stream,
    bool output_sigmoid,
    void* out_q8 = nullptr,
    bool write_ph128 = false);
'''

FIX_GDN_HIP = r'''
template <bool WRITE_Q8 = true, bool WRITE_PH128 = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    SeqBatch8 seqs8,
    float* __restrict__ out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ out_q8,
    int k_heads, int v_heads,
    float eps, bool output_sigmoid,
    int total_rows = 0) {
    const int first = seq8_first(seqs8, s);
    void* q8_p = nullptr;
    if constexpr (WRITE_Q8) {
        q8_p = out_q8 ? (static_cast<LeapQ8Block*>(out_q8) + (std::size_t(first) * d_inner) / 32) : nullptr;
    } else if constexpr (WRITE_PH128) {
        q8_p = out_q8;
    }
    leap_q4_gdn_raw_fp16_head32_512_musa_body<false, WRITE_Q8, false, 0, WRITE_PH128>(
        qkv_p, dec_p, shr_p, state_h, out_p, z_p, z_row_stride, o_norm, q8_p,
        h, k_heads, v_heads, rows, eps, output_sigmoid, snap_base, 0u, snaps, first, total_rows);
}

void leap_q4_gdn_raw_fp16_step_seqs_fused(
    const float* qkv_gate, const float* beta_alpha, const float* conv_w,
    float* const* past, float* const* past_snap, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
    const float* dt, const float* a, const SeqBatch& seqs, const float* o_norm, float* out,
    int dim, int n_head, int k_heads, int rows, float norm_eps, void* stream,
    bool output_sigmoid, void* out_q8, bool write_ph128) {
    const bool use_seqs4 = (seqs.n <= 4);
    const bool use_seqs8 = (!use_seqs4 && seqs.n <= 8);
    require_arg(!write_ph128 || (use_seqs8 || use_seqs4), "write_ph128 requires seqs4 or seqs8");
    if (write_ph128 && use_seqs4 && out_q8 != nullptr) {
        leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
            qkv_tmp, alpha_tmp, beta_tmp, seqs4, out, z, qg_stride, o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
    } else if (use_seqs8) {
        if (write_ph128 && out_q8 != nullptr) {
            leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride, o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid, rows);
        } else if (out_q8 != nullptr) {
            leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, seqs8, out, z, qg_stride, o_norm, out_q8, k_heads, v_heads, norm_eps, output_sigmoid);
        }
    }
}
'''

FIX_SEAMS_Q4 = r'''
void q4rows() {
    void* const raw_wo_q8 = musa_gdn_skip_wo_q8(e, b, n) ? nullptr : wo_q8;
    if (raw_fp16) {
        if (packed_proj) {
            const CanPerHead128WoFn can_ph128 = resolve_can_perhead128_wo();
            const ArmPendingPerHead128Fn arm_ph128 = resolve_arm_pending_perhead128();
            const bool use_ph128 = packed_proj && musa_wo_perhead128_enabled() && raw_wo_q8 == nullptr &&
                !e->opt_.dump && e->q8_ != nullptr && n >= 1 && n <= 16 && conv.n >= 1 && conv.n <= 8 &&
                (e->v_heads_ * e->s_dim_ == int(b.wo.n_in)) &&
                can_ph128 != nullptr && arm_ph128 != nullptr &&
                can_ph128(b.wo.p, int(b.wo.n_in), int(b.wo.n_out), n);
            void* const gdn_out_q = use_ph128 ? e->q8_ : raw_wo_q8;
            float* const gdn_out_fp32 = use_ph128 ? nullptr : e->gated_;
            herd::leapquant::leap_q4_gdn_raw_fp16_step_seqs_fused(
                e->qkv_gate_, e->beta_alpha_, strata::poly::fp(b.conv), conv.state, conv.snap,
                e->qkv_, e->alpha_, e->beta_, strata::poly::fp(b.dt), strata::poly::fp(b.a),
                batch, strata::poly::fp(b.o_norm), gdn_out_fp32,
                e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
                cfg.output_sigmoid, gdn_out_q, use_ph128);
            if (use_ph128) {
                arm_ph128(e->gated_, e->q8_, int(b.wo.n_in), n, e->st_);
            }
            e->lin(b.wo, e->gated_, e->ao_, n, raw_wo_q8);
        }
    }
}
'''


def run_all_audits(files: Dict[str, str]) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    errs.extend(audit_r1_seams(files["seams"]))
    errs.extend(audit_r1_repack(files["repack"]))
    errs.extend(audit_r2_hpp(files["hpp"]))
    errs.extend(audit_r2_hip(files["hip"]))
    errs.extend(audit_r2_seams_q4(files["seams_q4"]))
    return errs


def clean_fixture_files() -> Dict[str, str]:
    return {
        "seams": FIX_SEAMS,
        "repack": FIX_REPACK,
        "hpp": FIX_GDN_HPP,
        "hip": FIX_GDN_HIP,
        "seams_q4": FIX_SEAMS_Q4,
    }


def live_files() -> Dict[str, str]:
    return {
        "seams": SEAMS.read_text(),
        "repack": REPACK.read_text(),
        "hpp": GDN_HPP.read_text(),
        "hip": GDN_HIP.read_text(),
        "seams_q4": SEAMS_Q4.read_text(),
    }


def _replace_once(files: Dict[str, str], key: str, old: str, new: str) -> Optional[Dict[str, str]]:
    out = dict(files)
    text = out[key]
    if old not in text:
        return None
    out[key] = text.replace(old, new, 1)
    return out


class TestWaveX19a(unittest.TestCase):
    def _assert_no_errs(self, errs: List[Tuple[str, str]], label: str) -> None:
        if errs:
            lines = "\n".join(f"  - [{c}] {m}" for c, m in errs)
            self.fail(f"{label} failed with {len(errs)} violation(s):\n{lines}")

    def test_r1_seams_moe_sum_later16_ph128_abi16_and_router_fast16(self) -> None:
        live = live_files()
        errs = audit_r1_seams(live["seams"]) + audit_r1_repack(live["repack"])
        self._assert_no_errs(errs, "R1_SEAMS_MOE_SUM_LATER16_PH128_ABI16_AND_ROUTER_FAST16")

    def test_r2_gdn_seqs8_write_ph128_abi_and_seams_qwen4_wiring(self) -> None:
        live = live_files()
        errs = audit_r2_hpp(live["hpp"]) + audit_r2_hip(live["hip"]) + audit_r2_seams_q4(live["seams_q4"])
        self._assert_no_errs(errs, "R2_GDN_SEQS8_WRITE_PH128_ABI_AND_SEAMS_QWEN4_WIRING")

    def test_r3_cpp20_moe_sum_later_router16_and_ph128_layout_oracle(self) -> None:
        exe = self._compile_cpp(ORACLE_CPP, "x19a_oracle")
        self.assertIsNotNone(exe, "C++20 UBSan oracle compile failed")
        assert exe is not None
        r = subprocess.run([str(exe)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f"oracle failed rc={r.returncode}\nstdout={r.stdout}\nstderr={r.stderr}")
        self.assertIn("ORACLE_X19A_OK", r.stdout)

    def test_r4_adversarial_12_single_fault_mutants(self) -> None:
        fixture = clean_fixture_files()
        self._assert_no_errs(run_all_audits(fixture), "CLEAN_FIXTURE_SELF_CHECK")

        mutants = [
            ("M01_MOE_SUM_LATER_REVERT_N8", "seams",
             "n >= 1 && n <= 16 && (n * e->n_used_ <= e->card_rows())",
             "n >= 1 && n <= 8 && (n * e->n_used_ <= e->card_rows())",
             "R1_MOE_SUM_LATER_N16_MISSING"),
            ("M02_MOE_SUM_LATER_DROP_ROWS_OF_GUARD", "seams",
             "!e->bell_ && !e->rows_of_ &&\n           !e->opt_.dump",
             "!e->bell_ &&\n           !e->opt_.dump",
             "R1_MOE_SUM_LATER_GUARD_ROWS_OF_MISSING"),
            ("M03_MOE_SUM_LATER_DROP_CARD_ROWS_GUARD", "seams",
             "n >= 1 && n <= 16 && (n * e->n_used_ <= e->card_rows()) &&\n           e->n_ff_shexp_ == 512;",
             "n >= 1 && n <= 16 &&\n           e->n_ff_shexp_ == 512;",
             "R1_MOE_SUM_LATER_GUARD_CARD_ROWS_MISSING"),
            ("M04_MOE_SUM_LATER_DROP_TP2_GUARD", "seams",
             "if (gm::tp2_is_ready() || gm::sym_ep2_is_ready()) return false;\n",
             "",
             "R1_MOE_SUM_LATER_GUARD_TP2_MISSING"),
            ("M05_LIN_RAW_PH128_REVERT_R8", "seams",
             "if (rows >= 1 && rows <= 16) {",
             "if (rows >= 1 && rows <= 8) {",
             "R1_LIN_RAW_PH128_R16_MISSING"),
            ("M06_PERHEAD128_CAN_REVERT_R8", "seams",
             "if (!wo_p || rows < 1 || rows > 16 || (n_in != 2048 && n_in != 4096)) return false;",
             "if (!wo_p || rows < 1 || rows > 8 || (n_in != 2048 && n_in != 4096)) return false;",
             "R1_PERHEAD128_CAN_R16_MISSING"),
            ("M07_PERHEAD128_ARM_REVERT_R8", "seams",
             "(n_in != 2048 && n_in != 4096) || rows < 1 || rows > 16 || !stream)",
             "(n_in != 2048 && n_in != 4096) || rows < 1 || rows > 8 || !stream)",
             "R1_PERHEAD128_ARM_R16_MISSING"),
            ("M08_ROUTER_INLINE_REVERT_R8", "repack",
             "if (rows >= 1 && rows <= 16 && w_router.n_in == 2048",
             "if (rows >= 1 && rows <= 8 && w_router.n_in == 2048",
             "R1_ROUTER_INLINE_R16_MISSING"),
            ("M09_SEQS8_DROP_WRITE_PH128_TEMPLATE", "hip",
             "template <bool WRITE_Q8 = true, bool WRITE_PH128 = false>\n__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel(",
             "template <bool WRITE_Q8 = true>\n__global__ void __launch_bounds__(512, 2) leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel(",
             "R2_SEQS8_TEMPLATE_PH128_MISSING"),
            ("M10_STEP_FUSED_DROP_SEQS8_PH128_DISPATCH", "hip",
             "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, true><<<",
             "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true><<<",
             "R2_STEP_FUSED_SEQS8_PH128_DISPATCH_MISSING"),
            ("M11_SEAMS_Q4_DROP_ARM_PH128", "seams_q4",
             "if (use_ph128) {\n                arm_ph128(e->gated_, e->q8_, int(b.wo.n_in), n, e->st_);\n            }\n",
             "",
             "R2_SEAMS_Q4_ARM_CALL_MISSING"),
            ("M12_SEAMS_Q4_DROP_WRITE_PH128_ARG", "seams_q4",
             "cfg.output_sigmoid, gdn_out_q, use_ph128);",
             "cfg.output_sigmoid, gdn_out_q, false);",
             "R2_SEAMS_Q4_WRITE_PH128_ARG_MISSING"),
        ]

        killed = []
        for name, key, old, new, expected_code in mutants:
            mutated = _replace_once(fixture, key, old, new)
            self.assertIsNotNone(mutated, f"{name}: mutation anchor not found in clean fixture")
            assert mutated is not None
            errs = run_all_audits(mutated)
            codes = {c for c, _ in errs}
            self.assertIn(expected_code, codes,
                          f"{name} escaped! expected {expected_code}, got {sorted(codes)}")
            killed.append(name)
        self.assertEqual(len(killed), 12, f"expected 12 mutants killed, got {len(killed)}")

    def _compile_cpp(self, code: str, stem: str) -> Optional[Path]:
        tmpdir = Path(tempfile.mkdtemp(prefix="herd_qa_wave_x19a_"))
        src = tmpdir / f"{stem}.cpp"
        exe = tmpdir / stem
        src.write_text(code)
        r = subprocess.run(
            ["g++", "-std=c++20", "-O1", "-fsanitize=undefined", "-fno-sanitize-recover=all",
             str(src), "-o", str(exe)],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            print(f"[compile failed] {stem}:\n{r.stderr[:1500]}")
            return None
        return exe


if __name__ == "__main__":
    unittest.main(verbosity=2)
