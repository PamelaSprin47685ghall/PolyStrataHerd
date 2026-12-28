#!/usr/bin/env python3
"""Wave X21-C Independent Adversarial TDD Suite (pure CPU, no source edits, no remote GPU).

Covered contract slices:
  R1: Cross-file static contract audit (musa_sym_pp.{hpp,hip}, imma_repack.hip,
      turboquant-kv/src/seams_cuda.cpp, grouped-moe/src/seams.cpp).
  R2: 10-point fail-closed CCT on live `musa_drw2b_singlepass_r16_enabled()`.
  R3: C++20 UBSan oracle:
      (a) exhaustive singlepass vs 2-bank fallback causal model over
          sub_m in [5..8] x hit_n in [1..8] x env in {0,1} x ok in {0,1} x all sub-membership masks;
      (b) 2x32 chunking offset 0-ULP oracle for imma_u8_decode_prequant
          (rows in {33,36,48,60,64} x n_in in {2048,4096} x n_out in {2000,2048,4000,4096},
          adversarial n_out != n_pad catches y + c0*n_pad bug).
  R4: 20 single-fault mutants over a canonical clean fixture killed by exact rule IDs.
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
GM = ROOT / "features/grouped-moe/src"
TQ = ROOT / "features/turboquant-kv/src"
HPP = GM / "musa_sym_pp.hpp"
HIP = GM / "musa_sym_pp.hip"
REPACK = GM / "imma_repack.hip"
SMUSA = TQ / "seams_cuda.cpp"
SEAMS = GM / "seams.cpp"

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x21c_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Source helpers
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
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
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == q:
                    break
            continue
        out.append(c)
        i += 1
    return "".join(out)


def match_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i, n = open_idx, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                ch = src[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == q:
                    break
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def find_function_span(src: str, name: str) -> Optional[Tuple[int, int, str]]:
    """Return (start, end_exclusive, text) for a function definition `... name(...) ... { ... }`."""
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = match_delim(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1 :]
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?\{", tail)
        if not mb:
            continue
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix = src[line_start : m.start()].strip()
        if re.search(r"\b(?:return|if|else|while|for|switch|case)\b\s*$", prefix):
            continue
        lb = rp + 1 + mb.end() - 1
        rb = match_delim(src, lb, "{", "}")
        if rb < 0:
            continue
        start = line_start
        while start > 0:
            prev_end = start - 1
            prev_nl = src.rfind("\n", 0, prev_end)
            prev_ln = src[prev_nl + 1 : prev_end + 1].strip()
            if any(k in prev_ln for k in ("__global__", "__device__", "__launch_bounds__", "template")):
                start = prev_nl + 1
                continue
            break
        return start, rb + 1, src[start : rb + 1]
    return None


def extract_function(src: str, name: str) -> Optional[str]:
    sp = find_function_span(src, name)
    return sp[2] if sp else None


# ---------------------------------------------------------------------------
# R1 static audit (bundle of 5 files)
# ---------------------------------------------------------------------------

def audit_r1_bundle(b: Dict[str, str]) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    hpp = strip_comments(b["hpp"])
    hip = strip_comments(b["hip"])
    repack = strip_comments(b["repack"])
    smusa = strip_comments(b["smusa"])
    seams = strip_comments(b["seams"])

    # ---- 1. musa_sym_pp.hpp ----
    if not re.search(r"\bstruct\s+SymMtpHPtrs16\s*\{\s*const\s+float\s*\*\s*p\s*\[\s*16\s*\]\s*;\s*\}\s*;", hpp, re.S):
        errs.append(("R1_HPP_HPTCS16_STRUCT_MISSING", "musa_sym_pp.hpp missing `struct SymMtpHPtrs16 { const float* p[16]; };`"))
    if not re.search(
        r"\bbool\s+sym_pp_stage_drw2b_hptrs16\s*\(\s*int\s+slot\s*,\s*const\s+SymMtpHPtrs16\s*&\s*h_ptrs\s*,"
        r"\s*int\s+count\s*,\s*void\s*\*\s*st1\s*,\s*const\s+float\s*\*\s*const\s*\*\*\s*out_d_ptrs\s*\)\s*"
        r"(?:noexcept\s*)?;",
        hpp, re.S,
    ):
        errs.append(("R1_HPP_DRW2B_HPTCS16_DECL_MISSING", "musa_sym_pp.hpp missing sym_pp_stage_drw2b_hptrs16 declaration"))
    if not (re.search(r"\bstruct\s+SymMtpHPtrs8\b", hpp) and re.search(r"\bsym_pp_stage_drw2b_hptrs\s*\(", hpp)):
        errs.append(("R1_HPP_LEGACY_HPTCS8_REMOVED", "musa_sym_pp.hpp must retain SymMtpHPtrs8 and sym_pp_stage_drw2b_hptrs"))
    if not re.search(
        r"\binline\s+bool\s+sym_pp_stage_drw2b_hptrs16\s*\([^)]*\)\s*noexcept\s*\{\s*return\s+false\s*;\s*\}",
        hpp, re.S,
    ):
        errs.append(("R1_HPP_STUB_HPTCS16_MISSING", "musa_sym_pp.hpp non-MUSA stub for sym_pp_stage_drw2b_hptrs16 missing"))

    # ---- 2. musa_sym_pp.hip ----
    f16 = extract_function(hip, "sym_pp_stage_drw2b_hptrs16")
    if f16 is None:
        errs.append(("R1_HIP_HPTCS16_STAGE_MISSING", "musa_sym_pp.hip missing sym_pp_stage_drw2b_hptrs16 definition"))
    else:
        helper_body = ""
        guard_ok = bool(re.search(r"\bcount\s*>\s*16\b|\b16\s*<\s*count\b|\bcount\s*<=\s*16\b", f16))
        if not guard_ok:
            f16_body = f16[f16.find("{") :] if "{" in f16 else f16
            m_del = re.search(r"(\w+)\s*\(\s*[^;]*,\s*16\s*,", f16_body)
            if m_del:
                helper_body = extract_function(hip, m_del.group(1)) or ""
                if re.search(r"\bcount\s*>\s*max_cap\b|\bmax_cap\s*<\s*count\b|\bcount\s*<=\s*max_cap\b", helper_body):
                    guard_ok = True
        if not guard_ok:
            errs.append(("R1_HIP_HPTCS16_COUNT_GUARD", "sym_pp_stage_drw2b_hptrs16 must accept count in [1..16]"))
        if re.search(r"\bcount\s*>\s*8\b|\b8\s*<\s*count\b", f16):
            errs.append(("R1_HIP_HPTCS16_COUNT_GUARD", "sym_pp_stage_drw2b_hptrs16 still rejects count > 8"))
        # Buffer allocation must hold 16 pointers (shared or dedicated).
        alloc16 = re.compile(r"16u?\s*\*\s*sizeof\s*\(\s*(?:const\s+)?float\s*\*\s*\)")
        fbuf = extract_function(hip, "sym_pp_drw2b_hptrs_buf")
        if fbuf is not None:
            malloc16 = re.search(r"cudaMalloc\s*\([^)]*16u?\s*\*\s*sizeof\s*\(\s*(?:const\s+)?float\s*\*\s*\)", fbuf)
            host16 = re.search(r"cudaHostAlloc\s*\([^)]*16u?\s*\*\s*sizeof\s*\(\s*(?:const\s+)?float\s*\*\s*\)", fbuf)
            if not (malloc16 and host16):
                errs.append(("R1_HIP_HPTCS16_BUF_SIZE16",
                             "shared drw2b hptrs staging buffer must allocate 16 * sizeof(const float*) for both device and pinned host"))
        elif not alloc16.search(hip):
            errs.append(("R1_HIP_HPTCS16_BUF_SIZE16",
                         "musa_sym_pp.hip missing 16 * sizeof(const float*) allocation for hptrs16 staging"))
        # Zero-fill must reach index 15 (either directly or through a delegated helper).
        combined_guard = f16 + "\n" + helper_body
        if not re.search(r"<\s*16\s*;\s*\+\+k\s*\)\s*hp\s*\[\s*k\s*\]\s*=\s*nullptr", combined_guard):
            errs.append(("R1_HIP_HPTCS16_ZERO_FILL",
                         "sym_pp_stage_drw2b_hptrs16 must null-fill hp[count..15]"))

    # Keep legacy 8-pointer staging intact
    if not extract_function(hip, "sym_pp_stage_drw2b_hptrs"):
        errs.append(("R1_HIP_LEGACY_HPTCS8_STAGE_REMOVED", "musa_sym_pp.hip must retain sym_pp_stage_drw2b_hptrs"))

    fch = extract_function(hip, "sym_mtp_eh_concat_dptrs")
    if fch is None:
        errs.append(("R1_HIP_EH_CONCAT_GUARD", "sym_mtp_eh_concat_dptrs not found"))
    else:
        ok_m = re.search(r"\bm\s*>\s*16\b|\bm\s*<=\s*16\b", fch)
        ok_hc = re.search(r"\bm\s*\*\s*hc\s*>\s*64\b|\bm\s*\*\s*hc\s*<=\s*64\b", fch)
        bad_m = re.search(r"\bm\s*>\s*8\b", fch)
        bad_hc = re.search(r"\bm\s*\*\s*hc\s*>\s*32\b", fch)
        if not (ok_m and ok_hc) or bad_m or bad_hc:
            errs.append(("R1_HIP_EH_CONCAT_GUARD",
                         "sym_mtp_eh_concat_dptrs must allow m <= 16 and m * hc <= 64 (not 8 / 32)"))

    # ---- 3. imma_repack.hip ----
    feh = extract_function(repack, "imma_u8_eh_concat_compact_4096_dptrs")
    if feh is None:
        errs.append(("R1_REPACK_EH_DPTRS_GUARD", "imma_u8_eh_concat_compact_4096_dptrs not found"))
    else:
        ok_rows = re.search(r"\brows\s*>\s*16\b|\brows\s*<=\s*16\b", feh)
        ok_tot = re.search(r"\btotal_rows\s*>\s*64\b|\btotal_rows\s*<=\s*64\b", feh)
        bad_rows = re.search(r"\brows\s*>\s*8\b", feh)
        bad_tot = re.search(r"\btotal_rows\s*>\s*32\b", feh)
        if not (ok_rows and ok_tot) or bad_rows or bad_tot:
            errs.append(("R1_REPACK_EH_DPTRS_GUARD",
                         "imma_u8_eh_concat_compact_4096_dptrs must allow rows <= 16 and total_rows <= 64"))

    fdec = extract_function(repack, "imma_u8_decode_prequant")
    if fdec is None:
        errs.append(("R1_REPACK_DECODE_ROWS32_REJECT", "imma_u8_decode_prequant not found"))
    else:
        if re.search(r"if\s*\([^)]*cx\.rows\s*>\s*32[^)]*\)\s*(?:\{\s*)?return\s+false", fdec):
            errs.append(("R1_REPACK_DECODE_ROWS32_REJECT",
                         "imma_u8_decode_prequant still rejects cx.rows > 32 instead of 2x32 chunking"))
        m_loop = re.search(r"for\s*\(\s*(?:int|std::size_t|size_t)?\s*c0\s*=[^)]*\)", fdec)
        m_rec = (re.search(r"\bc0\s*=\s*32\b", fdec)
                 and re.search(r"imma_u8_decode_prequant\s*\(\s*w\s*,\s*cx1\b", fdec))
        if (not m_loop and not m_rec) or "32" not in fdec:
            errs.append(("R1_REPACK_DECODE_CHUNK_LOOP",
                         "imma_u8_decode_prequant missing 2x32 chunk loop/recursion over c0"))
        else:
            # Extract statements/expressions involving c0 and verify slice offsets.
            stmts = re.split(r";", fdec)
            def has_c0_stmt(*needles: str, forbid: Tuple[str, ...] = ()) -> bool:
                for st in stmts:
                    if "c0" not in st:
                        continue
                    if not all(re.search(nd, st, re.S) for nd in needles):
                        continue
                    if any(re.search(fb, st, re.S) for fb in forbid):
                        continue
                    return True
                return False

            if not has_c0_stmt(r"\bx_u32\b|\bx_u32_c\b",
                               r"(?:n_in\s*>>\s*2|n_in\s*/\s*4|k_u32\s*=\s*w\.n_in\s*>>\s*2|\bku32\b)"):
                errs.append(("R1_REPACK_DECODE_X_U32_OFFSET",
                             "imma_u8_decode_prequant chunking must offset x_u32 by c0 * (n_in / 4) words"))
            if not has_c0_stmt(r"\bx_scales\b|\bx_scales_c\b"):
                errs.append(("R1_REPACK_DECODE_X_SCALES_OFFSET",
                             "imma_u8_decode_prequant chunking must offset x_scales by c0"))
            if not has_c0_stmt(r"\bx_sums\b|\bx_sums_c\b"):
                errs.append(("R1_REPACK_DECODE_X_SUMS_OFFSET",
                             "imma_u8_decode_prequant chunking must offset x_sums by c0"))
            # Output slice offset: must multiply c0 by n_out, NEVER n_pad!
            if not has_c0_stmt(r"\by\b|\by_c\b",
                               r"(?:w\.n_out|\bn_out\b|logical_n_out)",
                               forbid=(r"\bn_pad\b",)):
                errs.append(("R1_REPACK_DECODE_Y_OFFSET",
                             "imma_u8_decode_prequant chunking must offset y by c0 * w.n_out (not n_pad)"))

    # ---- 4. features/turboquant-kv/src/seams_cuda.cpp ----
    fprep = extract_function(smusa, "herd_q4_drw2b_prep_all")
    if fprep is None:
        errs.append(("R1_SMUSA_PREP_ALL_GUARD", "herd_q4_drw2b_prep_all not found"))
    else:
        ok_hn = re.search(r"\bhit_n\s*>\s*8\b|\bhit_n\s*<=\s*8\b", fprep)
        ok_sm = re.search(r"\bsub_m\s*>\s*8\b|\bsub_m\s*<=\s*8\b", fprep)
        ok_tot = re.search(r"\btot_m\s*>\s*16\b|\btot_m\s*<=\s*16\b", fprep)
        bad_hn = re.search(r"\bhit_n\s*>\s*4\b", fprep)
        bad_sm = re.search(r"\bsub_m\s*>\s*4\b", fprep)
        if not (ok_hn and ok_sm and ok_tot) or bad_hn or bad_sm:
            errs.append(("R1_SMUSA_PREP_ALL_GUARD",
                         "herd_q4_drw2b_prep_all must allow hit_n <= 8, sub_m <= 8, tot_m <= 16"))

    # ---- 5. features/grouped-moe/src/seams.cpp ----
    fenv = extract_function(seams, "musa_drw2b_singlepass_r16_enabled")
    if fenv is None:
        errs.append(("R1_SEAMS_ENV_FN_MISSING", "seams.cpp missing musa_drw2b_singlepass_r16_enabled()"))
        errs.append(("R1_SEAMS_ENV_NAME_MISSING", "seams.cpp missing HERD_MUSA_DRW2B_SINGLEPASS_R16 env variable"))
        errs.append(("R1_SEAMS_ENV_FAILCLOSED", "seams.cpp missing fail-closed abort on invalid env"))
    else:
        if not re.search(r'getenv\s*\(\s*"HERD_MUSA_DRW2B_SINGLEPASS_R16"\s*\)', fenv):
            errs.append(("R1_SEAMS_ENV_NAME_MISSING",
                         "musa_drw2b_singlepass_r16_enabled must read HERD_MUSA_DRW2B_SINGLEPASS_R16"))
        if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", fenv):
            errs.append(("R1_SEAMS_ENV_FAILCLOSED",
                         "musa_drw2b_singlepass_r16_enabled invalid value must abort fail-closed"))
        if not (re.search(r"'0'\s*&&\s*v\s*\[\s*1\s*\]\s*==\s*'\\0'|v\s*\[\s*0\s*\]\s*==\s*'0'", fenv)
                or re.search(r'v\s*==\s*"0"|strcmp\s*\([^)]*"0"', fenv)):
            errs.append(("R1_SEAMS_ENV_FAILCLOSED",
                         "musa_drw2b_singlepass_r16_enabled must map '0' -> false and unset/''/'1' -> true"))

    ffused = extract_function(seams, "sym_pp_draft_rows_and_batch_fused_argmax")
    if ffused is None:
        errs.append(("R1_SEAMS_FUSED_GUARDS_MISSING", "sym_pp_draft_rows_and_batch_fused_argmax not found"))
    else:
        if not (re.search(r"\bhit_n\s*>\s*8\b|\bhit_n\s*<=\s*8\b", ffused)
                and re.search(r"\bsub_m\s*>\s*8\b|\bsub_m\s*<=\s*8\b", ffused)
                and (re.search(r"\btot_m\s*>\s*16\b|\btot_m\s*<=\s*16\b", ffused))
                and (re.search(r"\btotal_s\s*>\s*64\b|\btotal_s\s*<=\s*64\b", ffused))
                and not re.search(r"\bhit_n\s*>\s*4\b", ffused)
                and not re.search(r"\bsub_m\s*>\s*4\b", ffused)
                and not re.search(r"\btotal_s\s*>\s*32\b", ffused)):
            errs.append(("R1_SEAMS_FUSED_GUARDS_MISSING",
                         "sym_pp_draft_rows_and_batch_fused_argmax must allow hit_n<=8, sub_m<=8, tot_m<=16, total_s<=64"))
        for arr in ("all_pos", "all_turn", "all_rows"):
            if not re.search(rf"\b{arr}\s*\[\s*16\s*\]", ffused):
                errs.append(("R1_SEAMS_FUSED_STACK_ARRAYS",
                             f"sym_pp_draft_rows_and_batch_fused_argmax must size {arr}[16]"))
        if re.search(r"need_emb_elems\s*=\s*8u?\s*\*\s*e_row", ffused) or not re.search(
            r"need_emb_elems\s*=\s*[^;]*\b16u?\s*\*\s*e_row", ffused
        ):
            errs.append(("R1_SEAMS_FUSED_EMB_BYTES",
                         "sym_pp_draft_rows_and_batch_fused_argmax need_emb_elems must be 16 * e_row"))
        if not re.search(r"\bsym_pp_stage_drw2b_hptrs16\s*\(", ffused):
            errs.append(("R1_SEAMS_FUSED_HPTCS16_STAGE",
                         "sym_pp_draft_rows_and_batch_fused_argmax must call sym_pp_stage_drw2b_hptrs16"))
        if not re.search(r"\btot_m\s*>\s*8\b|\btot_m\s*<=\s*8\b", ffused):
            errs.append(("R1_SEAMS_FUSED_HPTCS16_STAGE",
                         "sym_pp_draft_rows_and_batch_fused_argmax must dispatch hptrs16 for tot_m > 8 and hptrs8 for <= 8"))

    # Singlepass priority + args + 2-bank fallback retention in seams.cpp
    env_span = find_function_span(seams, "musa_drw2b_singlepass_r16_enabled")
    env_end = env_span[1] if env_span else 0
    usage_m = None
    for m in re.finditer(r"\bmusa_drw2b_singlepass_r16_enabled\s*\(\s*\)", seams):
        if m.start() >= env_end:
            usage_m = m
            break
    if usage_m is None:
        errs.append(("R1_SEAMS_SINGLEPASS_PRIORITY",
                     "seams.cpp never calls musa_drw2b_singlepass_r16_enabled()"))
        errs.append(("R1_SEAMS_SINGLEPASS_CALL_ARGS", "singlepass call site missing"))
        errs.append(("R1_SEAMS_SINGLEPASS_ALLOW_GRAPH", "singlepass call site missing"))
    else:
        pos_usage = usage_m.start()
        pos_hit = seams.find("struct HitChunk", pos_usage)
        pos_xor = seams.find("drbt_slot ^ 1", pos_usage)
        if pos_hit < 0 or pos_xor < 0 or not (pos_usage < pos_hit and pos_usage < pos_xor):
            errs.append(("R1_SEAMS_SINGLEPASS_PRIORITY",
                         "singlepass branch must be attempted before X20-A 2-bank HitChunk bucketing"))
        call_pos = seams.find("sym_pp_draft_rows_and_batch_fused_argmax", pos_usage)
        args = None
        if call_pos >= 0 and call_pos - pos_usage <= 3000:
            lp = seams.find("(", call_pos)
            rp = match_delim(seams, lp, "(", ")") if lp >= 0 else -1
            if rp > lp:
                args = seams[lp + 1 : rp]
        if args is None:
            errs.append(("R1_SEAMS_SINGLEPASS_CALL_ARGS",
                         "singlepass branch must call sym_pp_draft_rows_and_batch_fused_argmax"))
            errs.append(("R1_SEAMS_SINGLEPASS_ALLOW_GRAPH",
                         "singlepass call must pass drw2b_r16_graph as allow_graph"))
        else:
            required = [
                r"pending_drwb->hit_seqs", r"pending_drwb->hit_tok1", r"pending_drwb->hit_pos",
                r"pending_drwb->hit_n", r"\bsub_seqs\b", r"\bsub_toks\b", r"\bsub_hn_offs\b",
                r"\bsub_m\b", r"\bded_d_picks\b", r"\bded_h_picks\b", r"\bdrbt_slot\b",
            ]
            if any(not re.search(req, args) for req in required):
                errs.append(("R1_SEAMS_SINGLEPASS_CALL_ARGS",
                             f"singlepass call missing required args; got: `{' '.join(args.split())[:220]}`"))
            if not re.search(r"\bdrw2b_r16_graph\b", args):
                errs.append(("R1_SEAMS_SINGLEPASS_ALLOW_GRAPH",
                             "singlepass call must pass drw2b_r16_graph (eager default) as allow_graph, not true"))
    if "struct HitChunk" not in seams or "drbt_slot ^ 1" not in seams:
        errs.append(("R1_SEAMS_2BANK_FALLBACK_REMOVED",
                     "X20-A 2-bank HitChunk fallback (drbt_slot ^ 1) must be retained"))

    return errs


def live_bundle() -> Dict[str, str]:
    return {
        "hpp": HPP.read_text(encoding="utf-8"),
        "hip": HIP.read_text(encoding="utf-8"),
        "repack": REPACK.read_text(encoding="utf-8"),
        "smusa": SMUSA.read_text(encoding="utf-8"),
        "seams": SEAMS.read_text(encoding="utf-8"),
    }


# ---------------------------------------------------------------------------
# Canonical clean fixture (for R4 mutation kill checks)
# ---------------------------------------------------------------------------

CLEAN_HPP = r'''
namespace herd::grouped_moe {
struct SymMtpHPtrs8 {
    const float* p[8];
};
struct SymMtpHPtrs16 {
    const float* p[16];
};
bool sym_pp_stage_drw2b_hptrs(int slot, const SymMtpHPtrs8& h_ptrs, int count, void* st1,
                              const float* const** out_d_ptrs) noexcept;
bool sym_pp_stage_drw2b_hptrs16(int slot, const SymMtpHPtrs16& h_ptrs, int count, void* st1,
                                const float* const** out_d_ptrs) noexcept;
}
#else
inline bool sym_pp_stage_drw2b_hptrs16(int, const SymMtpHPtrs16&, int, void*, const float* const**) noexcept { return false; }
#endif
'''

CLEAN_HIP = r'''
static bool sym_pp_drw2b_hptrs_buf(int sb, const float*** out_d, const float*** out_h) noexcept {
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice(1);
    const float** dp = nullptr;
    const float** hp = nullptr;
    cudaEvent_t ev = nullptr;
    if (cudaMalloc(&dp, 16u * sizeof(const float*)) != cudaSuccess || !dp ||
        cudaHostAlloc(&hp, 16u * sizeof(const float*), cudaHostAllocDefault) != cudaSuccess || !hp ||
        cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess || !ev) {
        return false;
    }
    return true;
}

bool sym_pp_stage_drw2b_hptrs(int slot, const SymMtpHPtrs8& h_ptrs, int count, void* st1,
                              const float* const** out_d_ptrs) noexcept {
    if (!st1 || !out_d_ptrs || count < 1 || count > 8 || !sym_pp_is_ready()) return false;
    const float** dp = nullptr;
    const float** hp = nullptr;
    if (!sym_pp_drw2b_hptrs_buf(slot & 1, &dp, &hp)) return false;
    for (int k = 0; k < count; ++k) hp[k] = h_ptrs.p[k];
    for (int k = count; k < 8; ++k) hp[k] = nullptr;
    *out_d_ptrs = dp;
    return true;
}

bool sym_pp_stage_drw2b_hptrs16(int slot, const SymMtpHPtrs16& h_ptrs, int count, void* st1,
                                const float* const** out_d_ptrs) noexcept {
    if (!st1 || !out_d_ptrs || count < 1 || count > 16 || !sym_pp_is_ready()) return false;
    const float** dp = nullptr;
    const float** hp = nullptr;
    if (!sym_pp_drw2b_hptrs_buf(slot & 1, &dp, &hp)) return false;
    for (int k = 0; k < count; ++k) hp[k] = h_ptrs.p[k];
    for (int k = count; k < 16; ++k) hp[k] = nullptr;
    *out_d_ptrs = dp;
    return true;
}

bool sym_mtp_eh_concat_dptrs(const float* e, const float* const* d_h_ptrs,
                             const float* w_enorm, const float* w_hnorm,
                             float* eh_in, int n_embd, int hc, int m, float eps,
                             void* stream) noexcept {
    if (!e || !d_h_ptrs || !w_enorm || !w_hnorm || !eh_in || n_embd <= 0 || hc <= 0 || m < 1 || m > 16 || m * hc > 64) return false;
    return true;
}
'''

CLEAN_REPACK = r'''
bool imma_u8_eh_concat_compact_4096_dptrs(const float* e, const float* const* d_h_ptrs,
                                          const float* w_enorm, const float* w_hnorm,
                                          int n_embd, int hc, int rows, float eps,
                                          void* x_scratch, size_t x_scratch_bytes,
                                          void* stream, ImmaCompactX* out_cx) {
    if (!e || !d_h_ptrs || !w_enorm || !w_hnorm || !x_scratch || !stream || !out_cx) return false;
    if (n_embd != 2048 || hc < 1 || rows < 1 || rows > 16) return false;
    const int total_rows = rows * hc;
    if (total_rows < 1 || total_rows > 64) return false;
    return true;
}

bool imma_u8_decode_prequant(const ImmaU8Meta& w, const ImmaCompactX& cx, float* y,
                             void* stream, float out_scale) {
    if (!w.base || !cx.x_u32 || !cx.x_scales || !cx.x_sums || !y || !stream) return false;
    if (cx.n_in != w.n_in || cx.rows < 1) return false;
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    if (cx.rows > 32) {
        for (int c0 = 0; c0 < cx.rows; c0 += 32) {
            const int cn = (cx.rows - c0 < 32) ? (cx.rows - c0) : 32;
            const uint32_t* x_u32_c = cx.x_u32 + size_t(c0) * size_t(w.n_in >> 2);
            const float* x_scales_c = cx.x_scales + c0;
            const uint32_t* x_sums_c = cx.x_sums + c0;
            float* y_c = y + size_t(c0) * size_t(w.n_out);
            (void)cn; (void)x_u32_c; (void)x_scales_c; (void)x_sums_c; (void)y_c; (void)n_pad;
        }
        return true;
    }
    return true;
}
'''

CLEAN_SMUSA = r'''
extern "C" __attribute__((visibility("default"))) bool herd_q4_drw2b_prep_all(
    void* engine_ptr, int il, int hit_n, int sub_m, bool* out_any_sparse) noexcept {
    if (out_any_sparse) *out_any_sparse = false;
    if (!engine_ptr || !out_any_sparse) return false;
    if (hit_n < 1 || hit_n > 8 || sub_m < 2 || sub_m > 8) return false;
    const int tot_m = hit_n + sub_m;
    if (tot_m < 3 || tot_m > 16 || tot_m > herd::qsa_fp16::Fp16RowCaches::kMax) return false;
    return true;
}
'''

CLEAN_SEAMS = r'''
inline bool musa_drw2b_singlepass_r16_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DRW2B_SINGLEPASS_R16");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "[herd-musa] invalid HERD_MUSA_DRW2B_SINGLEPASS_R16='%s' (expected 0|1); refusing to guess\n", v);
        std::abort();
    }();
    return on;
}

bool sym_pp_draft_rows_and_batch_fused_argmax(Qwen4* e,
                                              const int* hit_seqs, const int32_t* hit_toks,
                                              const int64_t* hit_pos, int hit_n,
                                              const int* sub_seqs, const int32_t* sub_toks,
                                              const int* sub_hn_offs, int sub_m,
                                              Likeliest* d_dst, Likeliest* h_dst,
                                              int drbt_slot = 0,
                                              bool allow_graph = true) {
    if (!e || !hit_seqs || !hit_toks || !hit_pos || !sub_seqs || !sub_toks || !d_dst || !h_dst ||
        hit_n < 1 || hit_n > 8 || sub_m < 2 || sub_m > 8) {
        return false;
    }
    const int tot_m = hit_n + sub_m;
    if (tot_m < 3 || tot_m > 16 || !e->all_cached()) return false;
    const int total_s = tot_m * e->hc_;
    if (total_s > 64) return false;
    int64_t all_pos[16] = {};
    int64_t all_turn[16] = {};
    Engine::Row all_rows[16]{};
    const size_t e_row = size_t(e->n_embd_);
    const size_t need_emb_elems = 16u * e_row;
    (void)need_emb_elems;
    gm::SymMtpHPtrs8 h_ptrs8{};
    gm::SymMtpHPtrs16 h_ptrs16{};
    const float* const* d_h_ptrs = nullptr;
    if (tot_m > 8) {
        if (!gm::sym_pp_stage_drw2b_hptrs16(drbt_slot, h_ptrs16, tot_m, e->st_, &d_h_ptrs)) return false;
    } else {
        if (!gm::sym_pp_stage_drw2b_hptrs(drbt_slot, h_ptrs8, tot_m, e->st_, &d_h_ptrs)) return false;
    }
    (void)all_pos; (void)all_turn; (void)all_rows; (void)d_h_ptrs;
    return true;
}

void draft_group_and_maybe_launch_nxt(int sub_m) {
    static const bool drw2b_r16_graph = false;
    if (sub_m > 4 && musa_drw2b_singlepass_r16_enabled() && pending_drwb && pending_drwb->deferred &&
        pending_drwb->hit_n >= 1 && pending_drwb->hit_n <= 8) {
        if (sym_pp_draft_rows_and_batch_fused_argmax(
                q4_1, pending_drwb->hit_seqs, pending_drwb->hit_tok1, pending_drwb->hit_pos,
                pending_drwb->hit_n, sub_seqs, sub_toks, sub_hn_offs, sub_m,
                ded_d_picks, ded_h_picks, drbt_slot, drw2b_r16_graph)) {
            pending_drwb->deferred = false;
            pending_drwb->hit_n = 0;
            for (int j = 0; j < non_sub_m; ++j) flush_slot_hn_off(non_sub_idxs[j]);
            for (int j = 0; j < sub_m; ++j) {
                const int s = sub_seqs[j];
                seq_ahead_pos_ref(e1, s) = seq_pos_ref(e1, s);
                seq_ahead_tok_ref(e1, s) = sub_toks[j];
            }
            return;
        }
    }
    if (sub_m > 4 && sub_m <= 8 && pending_drwb && pending_drwb->deferred &&
        pending_drwb->hit_n >= 1 && pending_drwb->hit_n <= 8) {
        struct HitChunk { int n = 0; int seqs[4]{}; };
        HitChunk hc0{}, hc1{};
        if (hc0.n + hc1.n == pending_drwb->hit_n) {
            sym_pp_draft_rows_and_batch_fused_argmax(
                q4_1, hc1.seqs, hc1.tok1, hc1.pos, hc1.n,
                sub_seqs + 4, sub_toks + 4, sub_hn_offs + 4, 4,
                ded_d_picks + 4, ded_h_picks + 4, drbt_slot ^ 1, drw2b_r16_graph);
        }
    }
}
'''


def clean_fixture() -> Dict[str, str]:
    return {
        "hpp": CLEAN_HPP,
        "hip": CLEAN_HIP,
        "repack": CLEAN_REPACK,
        "smusa": CLEAN_SMUSA,
        "seams": CLEAN_SEAMS,
    }


# ---------------------------------------------------------------------------
# R2 compiler helpers
# ---------------------------------------------------------------------------

def compile_cpp20(src: str, tag: str, sanitize: bool = False) -> Tuple[Optional[pathlib.Path], str]:
    import hashlib

    h = hashlib.sha256((tag + ("-ubsan" if sanitize else "") + src).encode()).hexdigest()[:16]
    exe = CACHE_DIR / f"{tag}_{h}"
    if exe.exists():
        return exe, ""
    cpp = CACHE_DIR / f"{tag}_{h}.cpp"
    cpp.write_text(src, encoding="utf-8")
    cmd = ["g++", "-std=c++20", "-O2"]
    if sanitize:
        cmd += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
    cmd += [str(cpp), "-o", str(exe)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        return None, (r.stderr or r.stdout)[:1200]
    return exe, ""


# ---------------------------------------------------------------------------
# R3 C++20 UBSan Oracle source
# ---------------------------------------------------------------------------

ORACLE_SRC = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static inline int popcnt(unsigned x) {
    int c = 0;
    while (x) { c += int(x & 1u); x >>= 1; }
    return c;
}

struct Ev { int kind; int id; }; // 0 = hit_kv, 1 = sub_attend

static bool check_singlepass_events(const std::vector<Ev>& ev, int hit_n, int sub_m) {
    // Every hit_kv must strictly precede every sub_attend.
    int last_hit = -1, first_sub = int(ev.size());
    int n_hit = 0, n_sub = 0;
    for (int i = 0; i < int(ev.size()); ++i) {
        if (ev[i].kind == 0) { last_hit = i; ++n_hit; }
        else { if (first_sub == int(ev.size())) first_sub = i; ++n_sub; }
    }
    if (n_hit != hit_n || n_sub != sub_m) return false;
    if (hit_n > 0 && sub_m > 0 && !(last_hit < first_sub)) return false;
    return true;
}

static bool check_chunk_events(const std::vector<Ev>& ev, int hit_n, int sub_m,
                               const std::vector<int>& hit_seq,
                               const std::vector<int>& sub_seq) {
    // Each sub_attend id u (0..sub_m-1) must follow the hit_kv of sub_seq[u] if that seq is in hit_seq.
    std::vector<int> hit_pos(hit_seq.size(), -1);
    int n_sub = 0;
    for (int i = 0; i < int(ev.size()); ++i) {
        if (ev[i].kind == 0) {
            for (size_t j = 0; j < hit_seq.size(); ++j) {
                if (hit_seq[j] == ev[i].id) hit_pos[j] = i;
            }
        } else {
            ++n_sub;
            for (int h = 0; h < int(hit_seq.size()); ++h) {
                if (hit_seq[h] == sub_seq[ev[i].id] && hit_pos[h] >= 0 && hit_pos[h] >= i)
                    return false; // sub attended before its own hit KV commit
            }
        }
    }
    if (n_sub != sub_m) return false;
    // Also require all hit_kv events emitted exactly once each.
    int n_hit = 0;
    for (auto& e : ev) if (e.kind == 0) ++n_hit;
    return n_hit == hit_n;
}

static void part_a_causal_model() {
    long long combos = 0;
    for (int sub_m = 5; sub_m <= 8; ++sub_m) {
        const int masks = 1 << sub_m;
        for (int hit_n = 1; hit_n <= 8; ++hit_n) {
            for (int mask = 0; mask < masks; ++mask) {
                if (popcnt((unsigned)mask) > hit_n) continue;
                std::vector<int> sub_seq, hit_seq;
                for (int u = 0; u < sub_m; ++u) sub_seq.push_back(100 + u);
                for (int u = 0; u < sub_m; ++u) if (mask & (1 << u)) hit_seq.push_back(100 + u);
                for (int o = 0; int(hit_seq.size()) < hit_n; ++o) hit_seq.push_back(900 + o);
                for (int env = 0; env <= 1; ++env) {
                    for (int ok = 0; ok <= 1; ++ok) {
                        ++combos;
                        const bool singlepass = (env == 1 && ok == 1);
                        std::vector<Ev> ev;
                        int passes = 0;
                        if (singlepass) {
                            passes = 1;
                            for (int s : hit_seq) ev.push_back({0, s});
                            for (int u = 0; u < sub_m; ++u) ev.push_back({1, u});
                            if (!check_singlepass_events(ev, hit_n, sub_m)) {
                                std::fprintf(stderr, "singlepass ordering fail sub_m=%d hit_n=%d mask=%d\n", sub_m, hit_n, mask);
                                std::exit(1);
                            }
                        } else {
                            passes = 2;
                            // X20-A 2-bank Poka-Yoke partition: hits in sub[0..3] -> hc0, sub[4..] -> hc1,
                            // orphans fill remaining capacity (4 per chunk).
                            std::vector<int> hc0, hc1, orphans;
                            for (int s : hit_seq) {
                                int bucket = -1;
                                for (int u = 0; u < 4; ++u) if (sub_seq[u] == s) bucket = 0;
                                if (bucket < 0) for (int u = 4; u < sub_m; ++u) if (sub_seq[u] == s) bucket = 1;
                                if (bucket == 0 && hc0.size() < 4) hc0.push_back(s);
                                else if (bucket == 1 && hc1.size() < 4) hc1.push_back(s);
                                else orphans.push_back(s);
                            }
                            for (int s : orphans) {
                                if (hc0.size() < 4) hc0.push_back(s);
                                else if (hc1.size() < 4) hc1.push_back(s);
                                else {
                                    std::fprintf(stderr, "2-bank bucket overflow sub_m=%d hit_n=%d\n", sub_m, hit_n);
                                    std::exit(1);
                                }
                            }
                            // Chunk 0: hc0 hit KV then sub[0..3] attends (drbt_slot bank)
                            for (int s : hc0) ev.push_back({0, s});
                            for (int u = 0; u < std::min(4, sub_m); ++u) ev.push_back({1, u});
                            // Chunk 1: hc1 hit KV then sub[4..] attends (drbt_slot ^ 1 bank)
                            for (int s : hc1) ev.push_back({0, s});
                            for (int u = 4; u < sub_m; ++u) ev.push_back({1, u});
                            if (!check_chunk_events(ev, hit_n, sub_m, hit_seq, sub_seq)) {
                                std::fprintf(stderr, "2bank ordering fail sub_m=%d hit_n=%d mask=%d\n", sub_m, hit_n, mask);
                                std::exit(1);
                            }
                            // Poka-Yoke exactness: every sub-index hit must live in its own chunk.
                            for (int s : hit_seq) {
                                for (int u = 0; u < sub_m; ++u) {
                                    if (sub_seq[u] != s) continue;
                                    bool in0 = std::find(hc0.begin(), hc0.end(), s) != hc0.end();
                                    bool in1 = std::find(hc1.begin(), hc1.end(), s) != hc1.end();
                                    if ((u < 4 && !in0) || (u >= 4 && !in1)) {
                                        std::fprintf(stderr, "Poka-Yoke membership violation u=%d\n", u);
                                        std::exit(1);
                                    }
                                }
                            }
                        }
                        if (singlepass && passes != 1) { std::fprintf(stderr, "singlepass passes != 1\n"); std::exit(1); }
                        if (!singlepass && passes != 2) { std::fprintf(stderr, "fallback passes != 2\n"); std::exit(1); }
                    }
                }
            }
        }
    }
    // Non-vacuity negative control: interleaved event order must be rejected.
    std::vector<Ev> bad = {{0, 1}, {1, 0}, {0, 2}, {1, 1}};
    if (check_singlepass_events(bad, 2, 2)) {
        std::fprintf(stderr, "negative control failed: interleaved order accepted\n");
        std::exit(1);
    }
    std::printf("PART_A_OK combos=%lld\n", combos);
}

static inline uint32_t dp4a_u8(uint32_t a, uint32_t b) {
    int32_t s = 0;
    for (int i = 0; i < 4; ++i) {
        int8_t av = int8_t((a >> (8 * i)) & 0xffu);
        int8_t bv = int8_t((b >> (8 * i)) & 0xffu);
        s += int32_t(av) * int32_t(bv);
    }
    return uint32_t(s);
}

static void part_b_decode_prequant_slicing() {
    const int rows_list[] = {33, 36, 48, 60, 64};
    const int nin_list[] = {2048, 4096};
    const int nout_list[] = {2000, 2048, 4000, 4096};
    long long cases = 0;
    for (int rows : rows_list) {
        for (int n_in : nin_list) {
            const int n_pad = ((rows + 63) / 64) * 64; // unused except sanity
            (void)n_pad;
            const int ku = n_in / 4;
            for (int n_out : nout_list) {
                ++cases;
                std::vector<uint32_t> X_u32(size_t(rows) * ku);
                std::vector<float> X_scales(rows);
                std::vector<uint32_t> X_sums(rows);
                std::vector<uint32_t> W_u32(size_t(n_out) * ku);
                std::vector<float> W_scales(n_out);
                std::vector<uint32_t> W_sums(n_out);
                for (size_t i = 0; i < X_u32.size(); ++i) X_u32[i] = uint32_t((i * 2654435761u) & 0x07070707u);
                for (int r = 0; r < rows; ++r) {
                    X_scales[r] = 0.01f * float(r + 1);
                    X_sums[r] = uint32_t(r * 13 + 7);
                }
                for (size_t i = 0; i < W_u32.size(); ++i) W_u32[i] = uint32_t((i * 40503u) & 0x07070707u);
                for (int c = 0; c < n_out; ++c) {
                    W_scales[c] = 0.02f * float((c % 17) + 1);
                    W_sums[c] = uint32_t((c * 7) % 251);
                }
                auto compute_ref = [&](int r, int c, bool wrong_x, bool wrong_y_stride, int c0) -> float {
                    const int x_row = r; // local row index
                    const int x_base = wrong_x ? (c0 * n_in) : (x_row * ku);
                    uint32_t dot = 0;
                    for (int k = 0; k < ku; ++k) dot = dot + dp4a_u8(W_u32[size_t(c) * ku + k], X_u32[size_t(x_base) + k]);
                    const int32_t d = int32_t(dot - ((W_sums[c] + X_sums[r]) << 7) + uint32_t(n_in) * 16384u);
                    (void)wrong_y_stride;
                    return float(d) * (W_scales[c] * X_scales[r]);
                };
                std::vector<float> Y_ref(size_t(rows) * n_out);
                for (int r = 0; r < rows; ++r) {
                    for (int c = 0; c < n_out; ++c) {
                        Y_ref[size_t(r) * n_out + c] = compute_ref(r, c, false, false, 0);
                    }
                }
                // Correct 2x32 chunk simulation with contract offsets.
                std::vector<float> Y_chunk(size_t(rows) * n_out, 0.0f);
                for (int c0 = 0; c0 < rows; c0 += 32) {
                    const int cn = std::min(32, rows - c0);
                    const uint32_t* x_u32_c = X_u32.data() + size_t(c0) * size_t(ku);
                    const float* x_scales_c = X_scales.data() + c0;
                    const uint32_t* x_sums_c = X_sums.data() + c0;
                    float* y_c = Y_chunk.data() + size_t(c0) * size_t(n_out);
                    for (int rl = 0; rl < cn; ++rl) {
                        for (int c = 0; c < n_out; ++c) {
                            uint32_t dot = 0;
                            for (int k = 0; k < ku; ++k) {
                                dot = dot + dp4a_u8(W_u32[size_t(c) * ku + k], x_u32_c[size_t(rl) * ku + k]);
                            }
                            const int32_t d = int32_t(dot - ((W_sums[c] + x_sums_c[rl]) << 7) + uint32_t(n_in) * 16384u);
                            y_c[size_t(rl) * n_out + c] = float(d) * (W_scales[c] * x_scales_c[rl]);
                        }
                    }
                }
                if (std::memcmp(Y_ref.data(), Y_chunk.data(), Y_ref.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "chunk offset mismatch rows=%d nin=%d nout=%d\n", rows, n_in, n_out);
                    std::exit(1);
                }
                // Negative controls: n_out != n_pad (2000->2048, 4000->4032) catches n_pad y-stride bug.
                if (n_out != ((n_out + 63) / 64) * 64) {
                    std::vector<float> Y_bad(size_t(rows) * n_out, 0.0f);
                    const int n_pad_wrong = ((n_out + 63) / 64) * 64;
                    for (int c0 = 0; c0 < rows; c0 += 32) {
                        const int cn = std::min(32, rows - c0);
                        for (int rl = 0; rl < cn; ++rl) {
                            for (int c = 0; c < n_out; ++c) {
                                uint32_t dot = 0;
                                for (int k = 0; k < ku; ++k) {
                                    dot = dot + dp4a_u8(W_u32[size_t(c) * ku + k], X_u32[size_t(c0 + rl) * ku + k]);
                                }
                                const int32_t d = int32_t(dot - ((W_sums[c] + X_sums[c0 + rl]) << 7) + uint32_t(n_in) * 16384u);
                                const size_t off = size_t(c0) * size_t(n_pad_wrong) + size_t(rl) * n_out + c;
                                if (off < Y_bad.size()) Y_bad[off] = float(d) * (W_scales[c] * X_scales[c0 + rl]);
                            }
                        }
                    }
                    if (std::memcmp(Y_ref.data(), Y_bad.data(), Y_ref.size() * sizeof(float)) == 0) {
                        std::fprintf(stderr, "negative control failed: n_pad bug not detected nout=%d\n", n_out);
                        std::exit(1);
                    }
                }
                // Negative control: x_u32 word offset forgot /4 -> OOB or mismatch detected.
                if (rows > 32) {
                    bool caught = false;
                    for (int c0 = 0; c0 < rows && !caught; c0 += 32) {
                        if (size_t(c0) * size_t(n_in) >= X_u32.size()) caught = true;
                    }
                    if (!caught) {
                        std::fprintf(stderr, "negative control failed: wrong x_u32 offset not detected\n");
                        std::exit(1);
                    }
                }
            }
        }
    }
    std::printf("PART_B_OK cases=%lld\n", cases);
}

int main() {
    part_a_causal_model();
    part_b_decode_prequant_slicing();
    std::printf("X21C_ORACLE_OK\n");
    return 0;
}
'''


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------

class TestWaveX21cDrw2bSinglepassR16(unittest.TestCase):
    def test_r1_static_contract_audit_live(self) -> None:
        errs = audit_r1_bundle(live_bundle())
        if errs:
            self.fail("R1 live static contract audit failed:\n" + "\n".join(
                f"  [{c}] {m}" for c, m in errs[:40]
            ))

    def test_r1_clean_fixture_self_check(self) -> None:
        errs = audit_r1_bundle(clean_fixture())
        self.assertEqual(errs, [], f"clean fixture must pass audit_r1_bundle, got: {errs}")

    def test_r2_failclosed_env_cct_10_points(self) -> None:
        seams = strip_comments(SEAMS.read_text(encoding="utf-8"))
        fn = extract_function(seams, "musa_drw2b_singlepass_r16_enabled")
        self.assertIsNotNone(fn, "musa_drw2b_singlepass_r16_enabled() not found in seams.cpp")
        src = (
            "#include <cstdlib>\n#include <cstdio>\n#include <cstring>\n"
            + fn
            + "\nint main() { std::printf(\"%d\\n\", musa_drw2b_singlepass_r16_enabled() ? 1 : 0); return 0; }\n"
        )
        exe, cerr = compile_cpp20(src, "x21c_env")
        self.assertIsNotNone(exe, f"env CCT compile failed: {cerr}")
        assert exe is not None
        valid = [(None, "1"), ("", "1"), ("1", "1"), ("0", "0")]
        for val, want in valid:
            env = os.environ.copy()
            env.pop("HERD_MUSA_DRW2B_SINGLEPASS_R16", None)
            if val is not None:
                env["HERD_MUSA_DRW2B_SINGLEPASS_R16"] = val
            r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=15)
            self.assertEqual(r.returncode, 0, f"valid env {val!r} aborted: {r.stderr[:300]}")
            self.assertEqual(r.stdout.strip(), want, f"env {val!r}: expected {want}, got {r.stdout!r}")
        for val in ("2", "-1", "true", "01", "1 ", "abc"):
            env = os.environ.copy()
            env["HERD_MUSA_DRW2B_SINGLEPASS_R16"] = val
            r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(r.returncode, 0, f"illegal env {val!r} did not fail-closed")
            self.assertTrue((r.stderr or "").strip(), f"illegal env {val!r} printed no diagnostic")

    def test_r3_cpp20_ubsan_causal_and_offset_oracle(self) -> None:
        exe, cerr = compile_cpp20(ORACLE_SRC, "x21c_oracle", sanitize=True)
        self.assertIsNotNone(exe, f"oracle compile failed: {cerr}")
        assert exe is not None
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, f"oracle failed rc={r.returncode}\nstdout={r.stdout}\nstderr={r.stderr}")
        self.assertIn("PART_A_OK", r.stdout)
        self.assertIn("PART_B_OK", r.stdout)
        self.assertIn("X21C_ORACLE_OK", r.stdout)

    def test_r4_20_adversarial_single_fault_mutants(self) -> None:
        clean = clean_fixture()
        base_errs = audit_r1_bundle(clean)
        self.assertEqual(base_errs, [], f"clean fixture invalid before mutation: {base_errs}")

        mutants: List[Tuple[str, Dict[str, str], str]] = []

        def add(name: str, key: str, old: str, new: str, expected: str) -> None:
            assert old in clean[key], f"mutant {name}: replacement target not found in {key}: {old!r}"
            mut = dict(clean)
            mut[key] = clean[key].replace(old, new, 1)
            mutants.append((name, mut, expected))

        # M01: SymMtpHPtrs16 struct removed
        add("M01_DROP_HPTCS16_STRUCT", "hpp",
            "struct SymMtpHPtrs16 {\n    const float* p[16];\n};",
            "/* removed */",
            "R1_HPP_HPTCS16_STRUCT_MISSING")
        # M02: hptrs16 declaration removed
        add("M02_DROP_HPTCS16_DECL", "hpp",
            "bool sym_pp_stage_drw2b_hptrs16(int slot, const SymMtpHPtrs16& h_ptrs, int count, void* st1,\n"
            "                                const float* const** out_d_ptrs) noexcept;",
            "",
            "R1_HPP_DRW2B_HPTCS16_DECL_MISSING")
        # M03: non-MUSA stub removed
        add("M03_DROP_HPTCS16_STUB", "hpp",
            "inline bool sym_pp_stage_drw2b_hptrs16(int, const SymMtpHPtrs16&, int, void*, const float* const**) noexcept { return false; }\n",
            "",
            "R1_HPP_STUB_HPTCS16_MISSING")
        # M04: hip hptrs16 count guard keeps >8
        add("M04_HPTCS16_COUNT_LIMIT_8", "hip",
            "if (!st1 || !out_d_ptrs || count < 1 || count > 16 || !sym_pp_is_ready()) return false;",
            "if (!st1 || !out_d_ptrs || count < 1 || count > 8 || !sym_pp_is_ready()) return false;",
            "R1_HIP_HPTCS16_COUNT_GUARD")
        # M05: buffer alloc still 8 pointers
        add("M05_HPTCS16_BUF_ALLOC_8", "hip",
            "cudaMalloc(&dp, 16u * sizeof(const float*))",
            "cudaMalloc(&dp, 8u * sizeof(const float*))",
            "R1_HIP_HPTCS16_BUF_SIZE16")
        # M06: eh_concat_dptrs guard stays 8/32
        add("M06_EH_CONCAT_GUARD_8_32", "hip",
            "m < 1 || m > 16 || m * hc > 64",
            "m < 1 || m > 8 || m * hc > 32",
            "R1_HIP_EH_CONCAT_GUARD")
        # M07: repack eh_concat rows guard stays <=8
        add("M07_REPACK_EH_ROWS_8", "repack",
            "if (n_embd != 2048 || hc < 1 || rows < 1 || rows > 16) return false;",
            "if (n_embd != 2048 || hc < 1 || rows < 1 || rows > 8) return false;",
            "R1_REPACK_EH_DPTRS_GUARD")
        # M08: repack eh_concat total_rows guard stays <=32
        add("M08_REPACK_EH_TOTAL32", "repack",
            "if (total_rows < 1 || total_rows > 64) return false;",
            "if (total_rows < 1 || total_rows > 32) return false;",
            "R1_REPACK_EH_DPTRS_GUARD")
        # M09: decode_prequant rejects rows > 32
        add("M09_DECODE_REJECT_ROWS32", "repack",
            "if (cx.n_in != w.n_in || cx.rows < 1) return false;",
            "if (cx.n_in != w.n_in || cx.rows < 1 || cx.rows > 32) return false;",
            "R1_REPACK_DECODE_ROWS32_REJECT")
        # M10: decode_prequant chunk x_u32 offset forgets /4 words
        add("M10_DECODE_XU32_FORGET_WORD", "repack",
            "const uint32_t* x_u32_c = cx.x_u32 + size_t(c0) * size_t(w.n_in >> 2);",
            "const uint32_t* x_u32_c = cx.x_u32 + size_t(c0) * size_t(w.n_in);",
            "R1_REPACK_DECODE_X_U32_OFFSET")
        # M11: decode_prequant chunk y offset wrongly uses n_pad
        add("M11_DECODE_Y_USES_NPAD", "repack",
            "float* y_c = y + size_t(c0) * size_t(w.n_out);",
            "float* y_c = y + size_t(c0) * size_t(n_pad);",
            "R1_REPACK_DECODE_Y_OFFSET")
        # M12: prep_all hit_n guard stays <=4
        add("M12_PREP_ALL_HIT4", "smusa",
            "if (hit_n < 1 || hit_n > 8 || sub_m < 2 || sub_m > 8) return false;",
            "if (hit_n < 1 || hit_n > 4 || sub_m < 2 || sub_m > 8) return false;",
            "R1_SMUSA_PREP_ALL_GUARD")
        # M13: env fn fail-closed abort removed
        add("M13_ENV_NO_ABORT", "seams",
            "std::abort();",
            "return true;",
            "R1_SEAMS_ENV_FAILCLOSED")
        # M14: env var name typo
        add("M14_ENV_WRONG_NAME", "seams",
            "HERD_MUSA_DRW2B_SINGLEPASS_R16",
            "HERD_MUSA_DRW2B_SINGLEPASS_R32",
            "R1_SEAMS_ENV_NAME_MISSING")
        # M15: fused_argmax tot_m guard stays <=8
        add("M15_FUSED_TOTM_8", "seams",
            "if (tot_m < 3 || tot_m > 16 || !e->all_cached()) return false;",
            "if (tot_m < 3 || tot_m > 8 || !e->all_cached()) return false;",
            "R1_SEAMS_FUSED_GUARDS_MISSING")
        # M16: stack arrays stay [8]
        add("M16_FUSED_STACK_8", "seams",
            "int64_t all_pos[16] = {};",
            "int64_t all_pos[8] = {};",
            "R1_SEAMS_FUSED_STACK_ARRAYS")
        # M17: emb buffer stays 8 * e_row
        add("M17_FUSED_EMB_8ROW", "seams",
            "const size_t need_emb_elems = 16u * e_row;",
            "const size_t need_emb_elems = 8u * e_row;",
            "R1_SEAMS_FUSED_EMB_BYTES")
        # M18: hptrs16 staging call removed / replaced by hptrs8
        add("M18_FUSED_NO_HPTCS16_STAGE", "seams",
            "if (!gm::sym_pp_stage_drw2b_hptrs16(drbt_slot, h_ptrs16, tot_m, e->st_, &d_h_ptrs)) return false;",
            "(void)h_ptrs16;",
            "R1_SEAMS_FUSED_HPTCS16_STAGE")
        # M19: singlepass allow_graph passes literal true instead of drw2b_r16_graph
        add("M19_SINGLEPASS_ALLOW_GRAPH_TRUE", "seams",
            "ded_d_picks, ded_h_picks, drbt_slot, drw2b_r16_graph)) {",
            "ded_d_picks, ded_h_picks, drbt_slot, true)) {",
            "R1_SEAMS_SINGLEPASS_ALLOW_GRAPH")
        # M20: 2-bank fallback removed
        add("M20_DROP_2BANK_FALLBACK", "seams",
            "struct HitChunk { int n = 0; int seqs[4]{}; };",
            "/* fallback removed */",
            "R1_SEAMS_2BANK_FALLBACK_REMOVED")

        killed = []
        for name, mut, expected in mutants:
            errs = audit_r1_bundle(mut)
            ids = [c for c, _m in errs]
            if expected not in ids:
                raise AssertionError(f"Mutant {name} not killed by {expected}; got {sorted(set(ids))}")
            killed.append(name)
        self.assertEqual(len(killed), 20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
