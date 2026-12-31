#!/usr/bin/env python3
"""Wave X18-B Independent Adversarial TDD RED Test Suite.

Ordered Requirement List (N = 4):
  R1_ENV_B16_TRUE_R16_FAILCLOSED_CCT
  R2_PACKED_8SLOT_16ROW_CONTRACT_DPARITY_GUARD_AND_PARITY8
  R3_CPP20_MULTIGROUP_AND_CHUNKING_BEHAVIORAL_ORACLE
  R4_ADVERSARIAL_12_SINGLE_FAULT_MUTANTS

Pure CPU (g++ -std=c++20 real-extracted env CCT + static contract audit +
C++20 grouping/chunking/multi-bank ping-pong behavioral oracle + 12 surgical
single-fault mutants). Never touches source files or remote GPU.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from typing import List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
SYM_PP_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "musa_sym_pp.hip"

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x18b_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Lightweight C++ lexical helpers (string/comment safe)
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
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


def find_matching(src: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i = open_pos
    n = len(src)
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


def extract_function(src: str, name: str) -> Optional[str]:
    pat = re.compile(rf"(?:^|\n)[ \t]*(?:[A-Za-z_][\w:<>,\"() \t*&\[\]]*?\s+)?\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        ls = src.rfind("\n", 0, m.start() + 1) + 1
        prefix = src[ls : m.end() - 1].strip()
        if re.match(r"^(?:return|if|else|while|for|switch)\b", prefix):
            continue
        lp = m.end() - 1
        rp = find_matching(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1 :]
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?(?:override\s*)?\{", tail)
        if not mb:
            continue
        lb = rp + 1 + mb.end() - 1
        rb = find_matching(src, lb, "{", "}")
        if rb < 0:
            continue
        start = ls
        prev_nl = src.rfind("\n", 0, max(0, start - 1))
        prev_ln = src[prev_nl + 1 : start].strip() if prev_nl >= 0 else ""
        if prev_ln.startswith("template"):
            start = prev_nl + 1
        return src[start : rb + 1]
    return None


def extract_fn_brace(src: str, name: str) -> Optional[str]:
    """Extract a zero-arg function definition from its line start through matching brace."""
    pat = re.compile(
        r"\b" + re.escape(name) + r"\s*\(\s*\)\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?\{"
    )
    m = pat.search(src)
    if not m:
        return None
    lb = m.end() - 1
    rb = find_matching(src, lb, "{", "}")
    if rb < 0:
        return None
    ls = src.rfind("\n", 0, m.start()) + 1
    return src[ls : rb + 1]


def extract_struct_body(src: str, struct_name: str) -> Optional[str]:
    pat = re.compile(r"\bstruct\s+" + re.escape(struct_name) + r"\s*(?:final\s*)?\{")
    m = pat.search(src)
    if not m:
        return None
    lb = m.end() - 1
    rb = find_matching(src, lb, "{", "}")
    if rb < 0:
        return None
    return src[lb + 1 : rb]


def slice_between(src: str, start_pat: str, end_pat: str) -> Optional[str]:
    ms = re.search(start_pat, src)
    if not ms:
        return None
    start = ms.start()
    me = re.search(end_pat, src[ms.end() :])
    if not me:
        return src[start:]
    end = ms.end() + me.start()
    return src[start:end]


def compile_cached_cpp(code: str, tag: str) -> pathlib.Path:
    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    src_p = BUILD_CACHE / f"{tag}_{digest}.cpp"
    bin_p = BUILD_CACHE / f"{tag}_{digest}.bin"
    if not bin_p.exists():
        src_p.write_text(code, encoding="utf-8")
        res = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Wno-unused-parameter",
             "-Wno-unused-function", "-o", str(bin_p), str(src_p)],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise AssertionError(f"g++ compile failed ({tag}):\n{res.stderr}\n{res.stdout}")
    return bin_p


# =============================================================================
# R1: HERD_MUSA_B16_TRUE_R16 Fail-Closed CCT
# =============================================================================

R1_COORDS: Tuple[Tuple[str, Optional[str], Optional[bool]], ...] = (
    ("unset_true", None, True),
    ("empty_true", "", True),
    ("explicit_1", "1", True),
    ("explicit_0", "0", False),
    ("bad_2", "2", None),
    ("bad_neg1", "-1", None),
    ("bad_true", "true", None),
    ("bad_01", "01", None),
    ("bad_trailing_space", "1 ", None),
    ("bad_alpha", "abc", None),
)


def audit_r1_env_cct(seams_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(seams_src)
    fn = extract_fn_brace(clean, "musa_b16_true_r16_enabled")
    if fn is None:
        return [("R1_ENV_FN_MISSING", "musa_b16_true_r16_enabled() missing in seams.cpp")]

    cpp = (
        "#include <cstdio>\n#include <cstdlib>\n"
        + fn + "\n"
        + 'int main() { std::printf("VAL=%d\\n", musa_b16_true_r16_enabled() ? 1 : 0); return 0; }\n'
    )
    exe = compile_cached_cpp(cpp, "x18b_r1_env")
    for label, val, exp in R1_COORDS:
        env = dict(os.environ)
        env.pop("HERD_MUSA_B16_TRUE_R16", None)
        if val is not None:
            env["HERD_MUSA_B16_TRUE_R16"] = val
        r = subprocess.run([str(exe)], capture_output=True, text=True, env=env)
        if exp is None:
            aborted = (r.returncode == -signal.SIGABRT) or (r.returncode == 128 + signal.SIGABRT) or (r.returncode != 0)
            if r.returncode == 0 or not aborted:
                errs.append((
                    "R1_INVALID_ACCEPTED",
                    f"{label} ({val!r}) did not abort! rc={r.returncode} out={r.stdout!r}",
                ))
            elif not r.stderr.strip():
                errs.append(("R1_INVALID_SILENT", f"{label} ({val!r}) aborted without stderr"))
        else:
            want = 1 if exp else 0
            if r.returncode != 0 or f"VAL={want}" not in r.stdout:
                errs.append((
                    "R1_DEFAULT_MISMATCH",
                    f"{label} ({val!r}) expected VAL={want}, got rc={r.returncode} out={r.stdout!r}",
                ))
    return errs


# =============================================================================
# R2: Packed 8-slot/16-row Contract + dparity Guard + Parity8 Buffer Audit
# =============================================================================

def audit_r2_parity8(sym_hip_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(sym_hip_src)
    buf_fn = extract_function(clean, "sym_pp_gdn_parity_buf")
    stage_fn = extract_function(clean, "sym_pp_stage_gdn_parity")
    if buf_fn is None or stage_fn is None:
        return [("R2_PARITY_FN_MISSING", "sym_pp_gdn_parity_buf / sym_pp_stage_gdn_parity missing in musa_sym_pp.hip")]

    # sym_pp_gdn_parity_buf: device + pinned host allocation & zero-init must be 8 bytes (not 4).
    if not re.search(r"cudaMalloc\s*\([^;]*?,\s*8u\s*\)", buf_fn):
        errs.append(("R2_PARITY_ALLOC_NOT_8", "sym_pp_gdn_parity_buf cudaMalloc must request 8u bytes"))
    if not re.search(r"cudaHostAlloc\s*\([^;]*?,\s*8u\s*,", buf_fn):
        errs.append(("R2_PARITY_ALLOC_NOT_8", "sym_pp_gdn_parity_buf cudaHostAlloc must request 8u bytes"))
    if not re.search(r"memset\s*\(\s*hp\s*,\s*0\s*,\s*8u\s*\)", buf_fn):
        errs.append(("R2_PARITY_ALLOC_NOT_8", "sym_pp_gdn_parity_buf memset must zero 8u bytes"))
    if re.search(
        r"cudaMalloc\s*\([^;]*?,\s*4u\s*\)|cudaHostAlloc\s*\([^;]*?,\s*4u\s*,|memset\s*\(\s*hp\s*,\s*0\s*,\s*4u\s*\)",
        buf_fn,
    ):
        errs.append(("R2_PARITY_ALLOC_NOT_8", "sym_pp_gdn_parity_buf still uses stale 4u allocation/memset"))

    # sym_pp_stage_gdn_parity: allow count <= 8, reject > 8, and clear hp[count..7].
    if (not re.search(r"\bcount\s*>\s*8\b", stage_fn)) or re.search(r"\bcount\s*>\s*4\b", stage_fn):
        errs.append((
            "R2_PARITY_COUNT_CAP_NOT_8",
            "sym_pp_stage_gdn_parity must allow count <= 8 and reject count > 8 (not count > 4)",
        ))
    if not re.search(
        r"for\s*\(\s*int\s+k\s*=\s*count\s*;\s*k\s*<\s*8\s*;[^)]*\)\s*hp\s*\[\s*k\s*\]\s*=\s*0u?\s*;",
        stage_fn,
    ):
        errs.append((
            "R2_PARITY_TAIL_CLEAR_NOT_8",
            "sym_pp_stage_gdn_parity must clear tail hp[count..7] = 0",
        ))
    return errs


def audit_r2_seams(seams_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(seams_src)
    fn = extract_function(clean, "musa_sym_pp_bgen_mtp_packed_tiktok")
    if fn is None:
        return [("R2_FN_MISSING", "musa_sym_pp_bgen_mtp_packed_tiktok missing in seams.cpp")]

    # --- 1) Namespace-scope structs: PackedStageRows / PackedRow0Preload ---
    psr = extract_struct_body(clean, "PackedStageRows")
    if psr is None:
        errs.append(("R2_PACKED_STAGE_ROWS_MAX_SLOTS_NOT_8", "struct PackedStageRows missing"))
    else:
        if not re.search(r"\bmax_slots\s*=\s*8\b", psr):
            errs.append(("R2_PACKED_STAGE_ROWS_MAX_SLOTS_NOT_8", "PackedStageRows::max_slots must be 8"))
        if not re.search(r"\bmax_rows\s*=\s*(?:2\s*\*\s*max_slots|16)\b", psr):
            errs.append(("R2_PACKED_STAGE_ROWS_MAX_ROWS_NOT_16", "PackedStageRows::max_rows must be 2*max_slots (=16)"))

    prp = extract_struct_body(clean, "PackedRow0Preload")
    if prp is None:
        errs.append(("R2_PRELOAD_ARRAY_NOT_8", "struct PackedRow0Preload missing"))
    else:
        if (not re.search(r"\btoks\s*\[\s*8\s*\]", prp)) or (not re.search(r"\bpos\s*\[\s*8\s*\]", prp)) or \
           re.search(r"\b(?:toks|pos)\s*\[\s*4\s*\]", prp):
            errs.append(("R2_PRELOAD_ARRAY_NOT_8", "PackedRow0Preload toks/pos arrays must be [8] (no stale [4])"))

    # --- 2) Inner structs ---
    pge = extract_struct_body(fn, "PendingGroupEmit")
    if pge is None or not re.search(r"\bentries\s*\[\s*24\s*\]", pge):
        errs.append(("R2_PENDING_EMIT_ENTRIES_NOT_24", "PendingGroupEmit::entries must be [24] (8 slots x 3 lines)"))

    dgr = extract_struct_body(fn, "DeferredGroupStateRestore")
    if dgr is None or not re.search(r"\bitems\s*\[\s*8\s*\]", dgr):
        errs.append(("R2_DEFER_ST1_ITEMS_NOT_8", "DeferredGroupStateRestore::items must be [8]"))

    drwb_merge = extract_struct_body(fn, "PendingDrwbMerge")
    if drwb_merge is None:
        errs.append(("R2_DRWB_MERGE_ARRAYS_NOT_8", "struct PendingDrwbMerge missing"))
    else:
        for fld in ("hit_seqs", "hit_tok1", "hit_pos", "hit_k"):
            if (not re.search(rf"\b{fld}\s*\[\s*8\s*\]", drwb_merge)) or re.search(rf"\b{fld}\s*\[\s*4\s*\]", drwb_merge):
                errs.append(("R2_DRWB_MERGE_ARRAYS_NOT_8", f"PendingDrwbMerge::{fld} must be [8]"))

    # --- 3) Entry geometry / guards ---
    if not (re.search(r"\btrue_r16\b", fn) and re.search(r"\bmusa_b16_true_r16_enabled\s*\(\s*\)", fn)):
        errs.append(("R2_TRUE_R16_ENV_MISSING", "packed_tiktok must derive true_r16 via musa_b16_true_r16_enabled()"))

    if not (re.search(r"\bN\s*<=\s*8\s*\|\|\s*true_r16\b", fn) and
            re.search(r"\?\s*2\s*:\s*\(\s*\(\s*N\s*\+\s*3\s*\)\s*/\s*4\s*\)", fn)):
        errs.append((
            "R2_N_GROUPS_TRUE_R16_FORMULA_MISSING",
            "n_groups must be (N <= 8 || true_r16) ? 2 : ((N + 3) / 4)",
        ))

    if not re.search(r"\bmax_g_cap\s*=\s*true_r16\s*\?\s*8\s*:\s*4\b", fn):
        errs.append(("R2_MAX_G_CAP_MISSING", "packed_tiktok must define max_g_cap = true_r16 ? 8 : 4"))

    if not re.search(r"\bmax_g\s*>\s*max_g_cap\b", fn):
        errs.append(("R2_MAX_G_GUARD_NOT_CAP", "packed_tiktok must guard max_g > max_g_cap"))

    has_e0_buf = re.search(r"e0\.buf_rows_\s*<[^|;]*\bmax_rows\b", fn) is not None
    has_e1_buf = re.search(r"e1->buf_rows_\s*<[^|;]*\bmax_rows\b", fn) is not None
    if not (has_e0_buf and has_e1_buf):
        errs.append((
            "R2_BUF_ROWS_GUARD_MISSING",
            "packed_tiktok must guard e0.buf_rows_ and e1->buf_rows_ against max_rows (token-row scratch capacity)",
        ))

    m_dp = re.search(r"const\s+bool\s+use_dparity_pp\s*=([^;]*);", fn)
    if (not m_dp) or (not re.search(r"\bmax_g\s*<=\s*(?:4|8)\b", m_dp.group(1))):
        errs.append((
            "R2_DPARITY_GUARD_MISSING",
            "use_dparity_pp must be gated by (max_g <= 4) or (max_g <= 8) (Wave X20-A/B seqs8_dparity)",
        ))

    # --- 4) preload buffer / row0 preload guard ---
    if not re.search(
        r"preload_emb_buf\s*\(\s*(?:8u|8|size_t\s*\(\s*8\s*\))\s*\*\s*"
        r"(?:size_t\s*\(\s*e0\.n_embd_\s*\)|e0\.n_embd_)\s*\)",
        fn,
    ):
        errs.append(("R2_PRELOAD_BUF_NOT_8", "preload_emb_buf must allocate 8u * size_t(e0.n_embd_)"))

    preload_slice = slice_between(fn, r"auto\s+preload_group_row0", r"auto\s+launch_grp_stage0")
    if preload_slice is None:
        errs.append(("R2_PRELOAD_ROW0_CAP_STILL_4", "preload_group_row0 lambda missing"))
    else:
        if (not re.search(r"\bm\s*>\s*8\b", preload_slice)) or re.search(r"\bm\s*>\s*4\b", preload_slice):
            errs.append(("R2_PRELOAD_ROW0_CAP_STILL_4", "preload_group_row0 must allow m <= 8 (not m > 4)"))

    # --- 5) launch_grp_stage0 / stage1 per-slot arrays [8] ---
    for tag, start_re, end_re in (
        ("R2_STAGE0_ARRAYS_NOT_8", r"auto\s+launch_grp_stage0", r"auto\s+launch_grp_stage1"),
        ("R2_STAGE1_ARRAYS_NOT_8", r"auto\s+launch_grp_stage1", r"void\*\s+dr_picks_d_raw"),
    ):
        sl = slice_between(fn, start_re, end_re)
        if sl is None:
            errs.append((tag, f"lambda slice missing for {start_re}"))
            continue
        bad = False
        for name in ("seqs", "toks", "wlens", "snaps", "slot_parity"):
            if (not re.search(rf"\b{name}\s*\[\s*8\s*\]", sl)) or re.search(rf"\b{name}\s*\[\s*4\s*\]", sl):
                bad = True
        if bad:
            errs.append((tag, "stage lambda seqs/toks/wlens/snaps/slot_parity arrays must be [8] (no [4])"))

    # --- 6) prev_wlens[8] ---
    if (not re.search(r"\bprev_wlens\s*\[\s*8\s*\]", fn)) or re.search(r"\bprev_wlens\s*\[\s*4\s*\]", fn):
        errs.append(("R2_PREV_WLENS_NOT_8", "steady loop prev_wlens must be [8] (no stale [4])"))

    # --- 7) emit_group entries cap 24 (no stale 12) ---
    emit_slice = slice_between(fn, r"auto\s+emit_group", r"std::vector<float>\s+preload_emb_buf")
    if emit_slice is None:
        errs.append(("R2_EMIT_CAP_STILL_12", "emit_group lambda slice missing"))
    else:
        if (not re.search(r"pge\.count\s*<\s*24\b", emit_slice)) or re.search(r"pge\.count\s*<\s*12\b", emit_slice):
            errs.append(("R2_EMIT_CAP_STILL_12", "emit_group must cap pge.count < 24 (8 slots x 3 lines), not 12"))

    # --- 8) keep_group_gpu1: [8] arrays, hit_n < 8, defer_st1 guard, defer_drwb 4-cap, DRWB 4-slot chunking ---
    keep_slice = slice_between(fn, r"auto\s+keep_group_gpu1", r"struct\s+PendingGroupEmit")
    if keep_slice is None:
        errs.append(("R2_KEEP_ARRAYS_NOT_8", "keep_group_gpu1 lambda slice missing"))
    else:
        arr_bad = False
        for name in ("first_arr", "hit_k", "hit_seqs", "hit_tok1", "hit_pos", "batched_hit"):
            if (not re.search(rf"\b{name}\s*\[\s*8\s*\]", keep_slice)) or re.search(rf"\b{name}\s*\[\s*4\s*\]", keep_slice):
                arr_bad = True
        if arr_bad:
            errs.append(("R2_KEEP_ARRAYS_NOT_8", "keep_group_gpu1 per-slot arrays must be [8] (no stale [4])"))

        if (not re.search(r"\bhit_n\s*<\s*8\b", keep_slice)) or re.search(r"\bhit_n\s*<\s*4\b", keep_slice):
            errs.append(("R2_KEEP_HIT_CAP_STILL_4", "keep_group_gpu1 hit collection must allow hit_n < 8 (not < 4)"))

        if (not re.search(r"defer_st1->n\s*<\s*8\b", keep_slice)) or re.search(r"defer_st1->n\s*<\s*4\b", keep_slice):
            errs.append(("R2_DEFER_ST1_GUARD_STILL_4", "keep_group_gpu1 must allow defer_st1->n < 8 (not < 4)"))

        m_dd = re.search(r"const\s+bool\s+defer_drwb\s*=([^;]*);", keep_slice)
        if (not m_dd) or (not re.search(r"\bm\s*<=\s*4\b", m_dd.group(1))) or (not re.search(r"\bhit_n\s*<=\s*4\b", m_dd.group(1))):
            errs.append(("R2_DEFER_DRWB_MISSING_4CAP", "defer_drwb must require both m <= 4 and hit_n <= 4"))

        m_block = re.search(r"if\s*\(\s*hit_n\s*>=\s*1\s*&&\s*!defer_drwb\s*\)\s*\{", keep_slice)
        if not m_block:
            errs.append(("R2_KEEP_DRWB_NOT_CHUNKED", "keep_group_gpu1 non-deferred DRWB block missing"))
        else:
            lb = m_block.end() - 1
            rb = find_matching(keep_slice, lb, "{", "}")
            block = keep_slice[lb : rb + 1] if rb > lb else ""
            has_chunk_loop = re.search(r"\+=\s*4\b", block) is not None
            has_offsets = (
                re.search(r"sym_pp_draft_rows_batch\s*\(\s*q4_1\s*,\s*hit_seqs\s*\+", block) is not None
                and re.search(r"hit_tok1\s*\+", block) is not None
            )
            if (not has_chunk_loop) or (not has_offsets):
                errs.append((
                    "R2_KEEP_DRWB_NOT_CHUNKED",
                    "keep_group_gpu1 must batch DRWB hits in <=4-slot chunks (loop += 4 + hit_seqs/hit_tok1 offsets)",
                ))

    # --- 9) flush_pending_drwb: [8] saved_pos + <=4 chunking ---
    flush_slice = slice_between(fn, r"auto\s+flush_pending_drwb", r"auto\s+draft_group_and_maybe_launch_nxt")
    if flush_slice is None:
        errs.append(("R2_FLUSH_PENDING_DRWB_NOT_CHUNKED", "flush_pending_drwb lambda slice missing"))
    else:
        has_saved8 = re.search(r"\bsaved_pos\s*\[\s*8\s*\]", flush_slice) is not None and \
                     re.search(r"\bsaved_pos\s*\[\s*4\s*\]", flush_slice) is None
        has_chunk_loop = re.search(r"\+=\s*4\b", flush_slice) is not None
        has_offsets = (
            re.search(r"sym_pp_draft_rows_batch\s*\(\s*q4_1\s*,\s*p->hit_seqs\s*\+", flush_slice) is not None
            and re.search(r"p->hit_tok1\s*\+", flush_slice) is not None
        )
        if not (has_saved8 and has_chunk_loop and has_offsets):
            errs.append((
                "R2_FLUSH_PENDING_DRWB_NOT_CHUNKED",
                "flush_pending_drwb must use saved_pos[8] and batch <=4-slot chunks (loop += 4 + p->hit_seqs/hit_tok1 offsets)",
            ))

    # --- 10) draft_group_and_maybe_launch_nxt: [8] arrays + sub_m>4 2-bank ping-pong chunking ---
    draft_slice = slice_between(fn, r"auto\s+draft_group_and_maybe_launch_nxt", r"\btry\s*\{")
    if draft_slice is None:
        errs.append(("R2_DRAFT_SUB_ARRAYS_NOT_8", "draft_group_and_maybe_launch_nxt lambda slice missing"))
    else:
        sub_bad = False
        for name in ("sub_idxs", "sub_seqs", "sub_toks", "sub_hn_offs", "non_sub_idxs"):
            # Distinguish array declarations (`int sub_idxs[4];`) from legitimate element access (`sub_idxs[4]`).
            decl_4 = re.search(
                rf"(?:int|int32_t|float|bool)\s+{name}\s*\[\s*4\s*\]\s*(?:=|;|\{{)",
                draft_slice,
            ) is not None
            if (not re.search(rf"\b{name}\s*\[\s*8\s*\]", draft_slice)) or decl_4:
                sub_bad = True
        if sub_bad:
            errs.append(("R2_DRAFT_SUB_ARRAYS_NOT_8", "draft_group sub_* / non_sub_idxs arrays must be declared [8] (no stale [4] declaration)"))

        has_gt4 = re.search(r"\bsub_m\s*>\s*4\b|\bsub_m\s*>=\s*5\b", draft_slice) is not None
        has_pingpong = re.search(r"\bdrbt_slot\s*\^\s*1\b", draft_slice) is not None
        has_d_off4 = (
            re.search(r"ded_d_picks\s*\+\s*4\b", draft_slice) is not None
            or re.search(r"ded_d_picks\s*\[\s*4\s*\]", draft_slice) is not None
        )
        has_h_off4 = (
            re.search(r"ded_h_picks\s*\+\s*4\b", draft_slice) is not None
            or re.search(r"ded_h_picks\s*\[\s*4\s*\]", draft_slice) is not None
        )
        if not (has_gt4 and has_pingpong and has_d_off4 and has_h_off4):
            errs.append((
                "R2_SUBM_GT4_PINGPONG_MISSING",
                "draft_group must handle sub_m > 4 via 2-bank ping-pong (drbt_slot ^ 1 + ded_{d,h}_picks + 4 offsets)",
            ))
        has_tail5_literal = re.search(
            r"(?:sub_m\s*-\s*4\s*==\s*1|\bc1\s*==\s*1|\brem\s*==\s*1|\btail\s*==\s*1|\bsub_m\s*==\s*5\b)",
            draft_slice,
        ) is not None
        has_tail5_else = (
            re.search(r"sub_idxs\s*\[\s*4\s*\]", draft_slice) is not None
            and re.search(r"launch_draft_one\s*\(\s*sub_idxs\s*\[\s*4\s*\]", draft_slice) is not None
        )
        has_tail5 = has_tail5_literal or has_tail5_else
        if not has_tail5:
            errs.append((
                "R2_SUBM5_TAIL_MISSING",
                "draft_group must handle sub_m == 5 (4 + 1 tail slot) without calling batched DRBT with m=1",
            ))

    return errs


# =============================================================================
# R3: Independent C++20 Multi-Group Grouping & 4-Slot Chunking Oracle
# =============================================================================

ORACLE_CPP = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

struct Geometry {
    int N = 0;
    bool true_r16 = false;
    int n_groups = 0;
    int max_g = 0;
    int max_rows = 0;
    int max_g_cap = 0;
    std::vector<int> group_sz;
    bool ok = false;
};

static Geometry calc_geometry(int N, bool r16_env) {
    Geometry g;
    g.N = N;
    g.true_r16 = (N > 8) && r16_env;
    g.n_groups = (N <= 8 || g.true_r16) ? 2 : ((N + 3) / 4);
    g.max_g = (N + g.n_groups - 1) / g.n_groups;
    g.max_g_cap = g.true_r16 ? 8 : 4;
    g.max_rows = 2 * g.max_g;
    const int base_sz = N / g.n_groups;
    const int rem_sz = N % g.n_groups;
    for (int grp = 0; grp < g.n_groups; ++grp) {
        g.group_sz.push_back(base_sz + (grp < rem_sz ? 1 : 0));
    }
    g.ok = (g.n_groups >= 2 && g.n_groups <= 4 && g.max_g >= 1 &&
            g.max_g <= g.max_g_cap && g.max_rows == 2 * g.max_g && g.max_rows <= 16);
    int sum = 0;
    for (int sz : g.group_sz) {
        if (sz < 1 || sz > g.max_g_cap) g.ok = false;
        sum += sz;
    }
    if (sum != N || int(g.group_sz.size()) != g.n_groups) g.ok = false;
    return g;
}

static bool check_geometry() {
    for (int N = 4; N <= 16; ++N) {
        for (int env = 0; env <= 1; ++env) {
            Geometry g = calc_geometry(N, env != 0);
            const bool dparity_ok = (g.max_g <= 4);
            if (!g.ok) {
                std::printf("GEOM_FAIL N=%d env=%d ng=%d mg=%d cap=%d\n",
                            N, env, g.n_groups, g.max_g, g.max_g_cap);
                return false;
            }
            if (N == 16 && env == 1) {
                if (!(g.true_r16 && g.n_groups == 2 && g.max_g == 8 && g.max_rows == 16 &&
                      g.group_sz.size() == 2 && g.group_sz[0] == 8 && g.group_sz[1] == 8))
                    return false;
                if (dparity_ok) return false;
            } else if (N == 16 && env == 0) {
                if (!(!g.true_r16 && g.n_groups == 4 && g.max_g == 4 && g.max_rows == 8))
                    return false;
                if (!dparity_ok) return false;
            } else if (N >= 9 && N <= 15 && env == 1) {
                if (!(g.true_r16 && g.n_groups == 2 && g.max_g == (N + 1) / 2 &&
                      g.max_rows == 2 * g.max_g))
                    return false;
                if (g.max_g > 4 && dparity_ok) return false;
            } else if (N >= 13 && env == 0) {
                if (!(!g.true_r16 && g.n_groups == 4 && g.max_g == 4 && g.max_rows == 8))
                    return false;
            } else if (N >= 9 && N <= 12 && env == 0) {
                if (!(!g.true_r16 && g.n_groups == 3 && g.max_g == (N + 2) / 3 && g.max_g <= 4))
                    return false;
            } else { // N = 4..8
                if (!(!g.true_r16 && g.n_groups == 2 && g.max_g <= 4 && g.max_rows <= 8))
                    return false;
                if (!dparity_ok) return false;
            }
        }
    }
    return true;
}

struct DrwbChunk { int base; int cnt; };
static std::vector<DrwbChunk> chunk4(int total) {
    std::vector<DrwbChunk> out;
    for (int base = 0; base < total; base += 4) {
        out.push_back({base, std::min(4, total - base)});
    }
    return out;
}

static bool check_drwb_chunks() {
    for (int hit_n = 0; hit_n <= 8; ++hit_n) {
        std::vector<DrwbChunk> cs = chunk4(hit_n);
        std::vector<int> seen(hit_n, 0);
        int covered = 0;
        for (const auto& c : cs) {
            if (c.cnt < 1 || c.cnt > 4 || c.base < 0 || c.base + c.cnt > hit_n) return false;
            for (int j = 0; j < c.cnt; ++j) {
                const int idx = c.base + j;
                if (idx < 0 || idx >= hit_n || seen[idx]++) return false;
                ++covered;
            }
        }
        if (covered != hit_n) return false;
        if ((hit_n == 0 && !cs.empty()) || (hit_n > 0 && int(cs.size()) != (hit_n + 3) / 4))
            return false;
        for (int m = 1; m <= 8; ++m) {
            const bool defer = (hit_n >= 1 && hit_n <= 4 && m >= 2 && m <= 4 && (hit_n + m <= 8));
            if (defer && (m > 4 || hit_n > 4)) return false;
            if (m > 4 && defer) return false;
            if (hit_n > 4 && defer) return false;
        }
    }
    return true;
}

struct DrbtPlan {
    std::vector<int> batch0;
    std::vector<int> batch1;
    std::vector<int> tail;
    int slot0 = -1;
    int slot1 = -1;
    bool ok = false;
};

static DrbtPlan plan_drbt(int sub_m, int drbt_slot) {
    DrbtPlan p;
    if (sub_m < 0 || sub_m > 8) return p;
    if (sub_m <= 4) {
        for (int i = 0; i < sub_m; ++i) p.batch0.push_back(i);
        p.slot0 = drbt_slot;
        p.ok = true;
        return p;
    }
    for (int i = 0; i < 4; ++i) p.batch0.push_back(i);
    p.slot0 = drbt_slot;
    const int c1 = sub_m - 4;
    if (c1 >= 2) {
        for (int i = 4; i < sub_m; ++i) p.batch1.push_back(i);
        p.slot1 = drbt_slot ^ 1;
    } else {
        p.tail.push_back(4);
    }
    p.ok = true;
    return p;
}

static bool check_drbt_plans() {
    for (int sub_m = 0; sub_m <= 8; ++sub_m) {
        for (int drbt_slot = 0; drbt_slot <= 1; ++drbt_slot) {
            DrbtPlan p = plan_drbt(sub_m, drbt_slot);
            if (!p.ok) return false;
            std::vector<int> seen(sub_m, 0);
            int covered = 0;
            for (int idx : p.batch0) {
                if (idx < 0 || idx >= sub_m || idx >= 4 || seen[idx]++) return false;
                ++covered;
            }
            for (int idx : p.batch1) {
                if (idx < 4 || idx >= 8 || idx >= sub_m || seen[idx]++) return false;
                ++covered;
            }
            for (int idx : p.tail) {
                if (idx < 0 || idx >= sub_m || seen[idx]++) return false;
                ++covered;
            }
            if (covered != sub_m) return false;
            for (int i = 0; i < sub_m; ++i)
                if (!seen[i]) return false;
            if (sub_m <= 4) {
                if (!p.batch1.empty() || !p.tail.empty()) return false;
                continue;
            }
            if (!p.batch1.empty()) {
                if (p.slot1 != (p.slot0 ^ 1) || p.slot0 == p.slot1) return false;
            } else {
                if (sub_m != 5 || p.tail.size() != 1 || p.tail[0] != 4) return false;
                if (p.slot1 != -1) return false;
            }
            if (sub_m == 8 && p.batch1.size() != 4) return false;
            if (sub_m == 5 && !p.batch1.empty()) return false;
        }
    }
    return true;
}

int main() {
    if (!check_geometry()) { std::printf("ORACLE_FAIL geometry\n"); return 1; }
    if (!check_drwb_chunks()) { std::printf("ORACLE_FAIL drwb_chunks\n"); return 1; }
    if (!check_drbt_plans()) { std::printf("ORACLE_FAIL drbt_plans\n"); return 1; }
    std::printf("ORACLE_OK\n");
    return 0;
}
"""


def audit_r3_behavioral_oracle(seams_src: str, sym_hip_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    pre = audit_r2_parity8(sym_hip_src) + audit_r2_seams(seams_src)
    if pre:
        errs.append(("R3_SOURCE_CONTRACT_RED", "; ".join(c for c, _ in pre[:6])))
        return errs
    exe = compile_cached_cpp(ORACLE_CPP, "x18b_r3_oracle")
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    if r.returncode != 0 or "ORACLE_OK" not in r.stdout:
        errs.append(("R3_ORACLE_FAILED", f"rc={r.returncode} out={r.stdout!r} err={r.stderr!r}"))
    return errs


# =============================================================================
# R4: 12 Surgical Single-Fault Mutants
# =============================================================================

def run_12_mutants(seams_raw: str, sym_hip_raw: str) -> List[str]:
    fails: List[str] = []

    def expect_code(name: str, errs: Sequence[Tuple[str, str]], prefix: str) -> None:
        codes = [c for c, _ in errs]
        if not any(c.startswith(prefix) for c in codes):
            fails.append(f"MUTANT SURVIVED {name}: expected {prefix}*, got {codes}")

    clean_s = strip_comments(seams_raw)
    clean_h = strip_comments(sym_hip_raw)

    # M01: env default flipped to false (unset branch returns false)
    fn_env = extract_fn_brace(clean_s, "musa_b16_true_r16_enabled")
    assert fn_env is not None, "M01 target musa_b16_true_r16_enabled missing"
    fn_env_mut = re.sub(r"return\s+true\s*;", "return false;", fn_env, count=1)
    assert fn_env_mut != fn_env, "M01 failed to apply"
    m01 = clean_s.replace(fn_env, fn_env_mut, 1)
    expect_code("M01_ENV_DEFAULT_FALSE", audit_r1_env_cct(m01), "R1_DEFAULT_MISMATCH")

    # M02: invalid value no longer aborts (returns false instead of std::abort())
    fn_env_mut2 = re.sub(r"\b(?:std::)?abort\s*\(\s*\)\s*;", "return false;", fn_env, count=1)
    assert fn_env_mut2 != fn_env, "M02 failed to apply"
    m02 = clean_s.replace(fn_env, fn_env_mut2, 1)
    expect_code("M02_ENV_INVALID_NO_ABORT", audit_r1_env_cct(m02), "R1_INVALID_ACCEPTED")

    # M03: sym_pp_stage_gdn_parity count cap reverted to > 4
    fn_stage = extract_function(clean_h, "sym_pp_stage_gdn_parity")
    assert fn_stage is not None, "M03 target sym_pp_stage_gdn_parity missing"
    fn_stage_mut = re.sub(r"\bcount\s*>\s*8\b", "count > 4", fn_stage, count=1)
    assert fn_stage_mut != fn_stage, "M03 failed to mutate count > 8"
    m03 = clean_h.replace(fn_stage, fn_stage_mut, 1)
    expect_code("M03_PARITY_COUNT_CAP_4", audit_r2_parity8(m03), "R2_PARITY_COUNT_CAP_NOT_8")

    # M04: parity buffer allocations reverted to 4u
    fn_buf = extract_function(clean_h, "sym_pp_gdn_parity_buf")
    assert fn_buf is not None, "M04 target sym_pp_gdn_parity_buf missing"
    fn_buf_mut = re.sub(r"\b8u\b", "4u", fn_buf)
    assert fn_buf_mut != fn_buf, "M04 failed to apply"
    m04 = clean_h.replace(fn_buf, fn_buf_mut, 1)
    expect_code("M04_PARITY_ALLOC_4U", audit_r2_parity8(m04), "R2_PARITY_ALLOC_NOT_8")

    # M05: PackedStageRows::max_slots reverted to 4
    m05 = re.sub(r"(\bmax_slots\s*=\s*)8(\s*;)", r"\g<1>4\g<2>", clean_s, count=1)
    assert m05 != clean_s, "M05 failed to apply"
    expect_code("M05_MAX_SLOTS_4", audit_r2_seams(m05), "R2_PACKED_STAGE_ROWS_MAX_SLOTS_NOT_8")

    # M06: PendingGroupEmit::entries reverted to 12
    m06 = re.sub(r"(\bentries\s*\[\s*)24(\s*\])", r"\g<1>12\g<2>", clean_s, count=1)
    assert m06 != clean_s, "M06 failed to apply"
    expect_code("M06_ENTRIES_12", audit_r2_seams(m06), "R2_PENDING_EMIT_ENTRIES_NOT_24")

    # M07: remove (max_g <= 4|8) guard from use_dparity_pp
    m07, n07 = re.subn(
        r"(const\s+bool\s+use_dparity_pp\s*=[^;]*?)(\(?\s*max_g\s*<=\s*(?:4|8)\s*\)?\s*&&\s*)",
        r"\1",
        clean_s, count=1,
    )
    assert n07 == 1 and m07 != clean_s, "M07 failed to remove max_g <= 4|8 guard"
    expect_code("M07_DPARITY_GUARD_REMOVED", audit_r2_seams(m07), "R2_DPARITY_GUARD_MISSING")

    # M08: defer_drwb loosened to allow m = 8
    keep_fn = extract_function(clean_s, "musa_sym_pp_bgen_mtp_packed_tiktok")
    assert keep_fn is not None
    m_dd = re.search(r"(const\s+bool\s+defer_drwb\s*=\s*[^;]*?)(\bm\s*<=\s*4\b)", keep_fn)
    assert m_dd is not None, "M08 failed to locate defer_drwb m <= 4"
    keep_mut8 = keep_fn[:m_dd.start(2)] + "m <= 8" + keep_fn[m_dd.end(2):]
    m08 = clean_s.replace(keep_fn, keep_mut8, 1)
    assert m08 != clean_s, "M08 failed to apply"
    expect_code("M08_DEFER_DRWB_M_8", audit_r2_seams(m08), "R2_DEFER_DRWB_MISSING_4CAP")

    # M09: drop sub_m > 4 ping-pong (`drbt_slot ^ 1` -> `drbt_slot`)
    draft_slice = slice_between(keep_fn, r"auto\s+draft_group_and_maybe_launch_nxt", r"\btry\s*\{")
    assert draft_slice is not None
    if re.search(r"\bdrbt_slot\s*\^\s*1\b", draft_slice):
        draft_mut9 = re.sub(r"\bdrbt_slot\s*\^\s*1\b", "drbt_slot", draft_slice)
        m09 = clean_s.replace(draft_slice, draft_mut9, 1)
    else:
        draft_mut9 = re.sub(r"\^\s*1\b", "", draft_slice, count=1)
        m09 = clean_s.replace(draft_slice, draft_mut9, 1)
    assert m09 != clean_s, "M09 failed to apply"
    expect_code("M09_NO_DRBT_SLOT_XOR1", audit_r2_seams(m09), "R2_SUBM_GT4_PINGPONG_MISSING")

    # M10: drop `ded_d_picks + 4` offset causing pick-slot overwrite
    if re.search(r"ded_d_picks\s*\+\s*4\b", draft_slice):
        draft_mut10 = re.sub(r"ded_d_picks\s*\+\s*4\b", "ded_d_picks", draft_slice)
    elif re.search(r"ded_d_picks\s*\[\s*4\s*\]", draft_slice):
        draft_mut10 = re.sub(r"ded_d_picks\s*\[\s*4\s*\]", "ded_d_picks[0]", draft_slice)
    else:
        raise AssertionError("M10 target ded_d_picks + 4 offset missing")
    m10 = clean_s.replace(draft_slice, draft_mut10, 1)
    assert m10 != clean_s, "M10 failed to apply"
    expect_code("M10_NO_D_PICKS_OFFSET4", audit_r2_seams(m10), "R2_SUBM_GT4_PINGPONG_MISSING")

    # M11: keep_group_gpu1 DRWB chunking disabled (chunk step 4 -> 8)
    keep_slice = slice_between(keep_fn, r"auto\s+keep_group_gpu1", r"struct\s+PendingGroupEmit")
    assert keep_slice is not None
    m_block = re.search(r"if\s*\(\s*hit_n\s*>=\s*1\s*&&\s*!defer_drwb\s*\)\s*\{", keep_slice)
    assert m_block is not None, "M11 DRWB block missing"
    lb = m_block.end() - 1
    rb = find_matching(keep_slice, lb, "{", "}")
    assert rb > lb
    drwb_block = keep_slice[lb : rb + 1]
    if re.search(r"\+=\s*4\b", drwb_block):
        drwb_mut = re.sub(r"\+=\s*4\b", "+= 8", drwb_block, count=1)
    else:
        raise AssertionError("M11 chunk step += 4 missing")
    keep_mut11 = keep_slice[:lb] + drwb_mut + keep_slice[rb + 1:]
    m11 = clean_s.replace(keep_slice, keep_mut11, 1)
    assert m11 != clean_s, "M11 failed to apply"
    expect_code("M11_KEEP_DRWB_NO_CHUNK", audit_r2_seams(m11), "R2_KEEP_DRWB_NOT_CHUNKED")

    # M12: buf_rows_ guard deleted (simulated by renaming buf_rows_ -> card_rows_ inside entry fn)
    assert keep_fn is not None
    keep_mut12 = keep_fn.replace("buf_rows_", "card_rows_")
    assert keep_mut12 != keep_fn, "M12 failed to apply (no buf_rows_ guard in packed_tiktok)"
    m12 = clean_s.replace(keep_fn, keep_mut12, 1)
    expect_code("M12_NO_BUF_ROWS_GUARD", audit_r2_seams(m12), "R2_BUF_ROWS_GUARD_MISSING")

    return fails


class TestWaveX18bB16TrueR16Packed(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.seams = SEAMS_CPP.read_text(encoding="utf-8")
        cls.sym_hip = SYM_PP_HIP.read_text(encoding="utf-8")

    def test_r1_env_b16_true_r16_failclosed_cct(self) -> None:
        errs = audit_r1_env_cct(self.seams)
        self.assertEqual(errs, [], f"R1 failures: {errs}")

    def test_r2_packed_8slot_16row_contract_and_parity8(self) -> None:
        errs = audit_r2_parity8(self.sym_hip) + audit_r2_seams(self.seams)
        self.assertEqual(errs, [], f"R2 failures: {errs}")

    def test_r3_cpp20_multigroup_and_chunking_oracle(self) -> None:
        errs = audit_r3_behavioral_oracle(self.seams, self.sym_hip)
        self.assertEqual(errs, [], f"R3 failures: {errs}")

    def test_r4_adversarial_12_single_fault_mutants(self) -> None:
        pre = (
            audit_r1_env_cct(self.seams)
            + audit_r2_parity8(self.sym_hip)
            + audit_r2_seams(self.seams)
            + audit_r3_behavioral_oracle(self.seams, self.sym_hip)
        )
        self.assertEqual(pre, [], f"R4 blocked by live RED in R1..R3: {pre}")
        fails = run_12_mutants(self.seams, self.sym_hip)
        self.assertEqual(fails, [], "\n".join(fails))


if __name__ == "__main__":
    unittest.main()
