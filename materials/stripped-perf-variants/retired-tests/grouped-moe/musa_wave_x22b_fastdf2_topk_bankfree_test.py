#!/usr/bin/env python3
"""Wave X22-B Independent Adversarial QA Suite: FastDF2 topk16 bank-conflict freedom.

Ordered Requirement List (N = 3):
  R1_COL_MAJOR_PART_AND_SINGLE_READ_CONSIDER
  R2_MERGE_REGISTER_CACHE_4CLUSTER_AND_PROF_SUBEVENTS
  R3_PROF_SUBEVENT_BOUNDARIES_AND_X19D_COMPAT

Constrained Combinatorial Testing coverage (2^N subsets = 8):
  - R1 alone: column-major sv[16][32]/si[16][32], single-read consider, sv[h][t] merge read,
    s_head, 1..2 barriers outside loops, X17A float4 compatibility.
  - R2 alone: merge rv[4]/ri[4] register cache, no 8 KiB sv/si shared arrays, <=2560 B SMEM,
    no initial global->SMEM barrier, tie guards + tree reduction + 31-way tid==0 scan.
  - R3 alone: ev[7]/rec[7], mark(3)->part->mark(5)->merge->mark(6)->select->mark(4),
    elapsed ev[3]->ev[5] / ev[5]->ev[6] / ev[6]->ev[4], original total/seg and fprintf fields.
  - R1+R2 interactions: part writes 64x16 candidate table; merge consumes it via rv[4]/ri[4]
    stride 256 with column-major indexing and -inf->-1 -> idx<0 skip. Full joint UBSan oracle.
  - R1+R3 / R2+R3: draft mark positions relative to actual kernel launches; SMEM/register cache
    invariants combined with profiler guard event lifecycle.
  - R1+R2+R3: full static audit + 20 single-fault mutants + C++20 UBSan 0-ULP joint oracle
    across 13 adversarial table rows (degenerate n_vocab=1, <16 ties, all -inf, unaligned rows,
    signed zeros, subnormals, +/-inf, single-thread dominance, 248320 full vocab).

Pure CPU (static contract audit + g++ -std=c++20 UBSan behavioral oracle).
Never touches remote GPU or implementation files.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
FAST_HIP = GM_SRC / "musa_fast_dflash2.hip"

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x22b_cache"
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


def find_matching(src: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i, n = open_pos, len(src)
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


def function_span(src: str, name: str) -> Optional[Tuple[int, int]]:
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = find_matching(src, lp, "(", ")")
        if rp < 0:
            continue
        j = rp + 1
        while j < len(src) and src[j].isspace():
            j += 1
        if j >= len(src) or src[j] != "{":
            continue
        rb = find_matching(src, j, "{", "}")
        if rb < 0:
            continue
        start = src.rfind("\n", 0, m.start()) + 1
        while True:
            prev_end = start - 1
            if prev_end <= 0:
                break
            prev_nl = src.rfind("\n", 0, prev_end)
            prev_ln = src[prev_nl + 1 : prev_end + 1].strip()
            if any(k in prev_ln for k in ("__global__", "__launch_bounds__", "template")):
                start = prev_nl + 1
                continue
            break
        return start, rb + 1
    return None


def extract_function(src: str, name: str) -> Optional[str]:
    sp = function_span(src, name)
    return src[sp[0] : sp[1]] if sp else None


def struct_span(src: str, name: str) -> Optional[Tuple[int, int]]:
    m = re.search(rf"\bstruct\s+{re.escape(name)}\b", src)
    if not m:
        return None
    lb = src.find("{", m.end())
    if lb < 0:
        return None
    rb = find_matching(src, lb, "{", "}")
    if rb < 0:
        return None
    return m.start(), rb + 1


def extract_struct(src: str, name: str) -> Optional[str]:
    sp = struct_span(src, name)
    return src[sp[0] : sp[1]] if sp else None


def find_loop_bodies(fn: str) -> List[str]:
    bodies: List[str] = []
    for m in re.finditer(r"\b(?:for|while)\s*\(", fn):
        lp = m.end() - 1
        rp = find_matching(fn, lp, "(", ")")
        if rp < 0:
            continue
        j = rp + 1
        while j < len(fn) and fn[j].isspace():
            j += 1
        if j < len(fn) and fn[j] == "{":
            rb = find_matching(fn, j, "{", "}")
            if rb > j:
                bodies.append(fn[j + 1 : rb])
    return bodies


def has_loop_syncthreads(fn: str) -> bool:
    for body in find_loop_bodies(fn):
        if re.search(r"\b__syncthreads\s*\(", body):
            return True
    if re.search(r"\b(?:for|while)\s*\([^)]*\)\s*__syncthreads\s*\(", fn):
        return True
    return False


def count_syncthreads(fn: str) -> int:
    return len(re.findall(r"\b__syncthreads\s*\(", fn))


_DIM_TABLE = {
    "kFastDf2TopPartThreads": 32,
    "kFastDf2TopBlocks": 64,
    "kFastDf2TopCands": 1024,
    "kTopK": 16,
    "kMaxRows": 8,
    "kMaxDrafts": 7,
    "kRing": 2064,
}


def _eval_dim(expr: str) -> int:
    e = expr.strip()
    for k, v in _DIM_TABLE.items():
        e = re.sub(rf"\b{re.escape(k)}\b", str(v), e)
    if re.fullmatch(r"[0-9+\s*()]+", e):
        try:
            return int(eval(e, {"__builtins__": {}}, {}))  # nosec - digits/operators only
        except Exception:
            pass
    return 32


def smem_bytes(fn: str) -> int:
    total = 0
    for m in re.finditer(r"__shared__\s+([^;]+);", fn):
        decl = m.group(1).strip()
        if "extern" in decl:
            continue
        if "uint8_t" in decl or re.search(r"\b(?:char|bool|unsigned\s+char)\b", decl):
            elem = 1
        elif "uint16_t" in decl or "int16_t" in decl or "short" in decl:
            elem = 2
        elif "double" in decl or "int64" in decl or "uint64" in decl:
            elem = 8
        elif "float4" in decl or "uint4" in decl or "int4" in decl:
            elem = 16
        else:
            elem = 4
        brackets = re.findall(r"\[\s*([^\]]+?)\s*\]", decl)
        if not brackets:
            total += elem
            continue
        prod = 1
        for b in brackets:
            prod *= _eval_dim(b)
        total += prod * elem
    return total


def _const_int_value(clean: str, name: str, known: dict) -> Optional[int]:
    m = re.search(rf"\b{re.escape(name)}\s*=\s*([^;]+);", clean)
    if not m:
        return None
    expr = m.group(1).strip()
    for k, v in known.items():
        expr = re.sub(rf"\b{re.escape(k)}\b", str(v), expr)
    if re.fullmatch(r"[0-9+\-*/\s()]+", expr):
        try:
            return int(eval(expr, {"__builtins__": {}}, {}))  # nosec - digits/operators only
        except Exception:
            return None
    return None


# ---------------------------------------------------------------------------
# R1 static audit: part kernel (column-major + single-read consider)
# ---------------------------------------------------------------------------

def audit_part(part: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    # Column-major shared declarations (reject old row-major sv[32][16]/si[32][16]).
    if not re.search(
        r"__shared__\s+float\s+sv\s*\[\s*16\s*\]\s*\[\s*(?:kFastDf2TopPartThreads|32)\s*\]\s*;",
        part,
    ):
        errs.append(("R1_PART_ROW_MAJOR_SMEM", "missing column-major `__shared__ float sv[16][kFastDf2TopPartThreads]`"))
    if not re.search(
        r"__shared__\s+int32_t\s+si\s*\[\s*16\s*\]\s*\[\s*(?:kFastDf2TopPartThreads|32)\s*\]\s*;",
        part,
    ):
        errs.append(("R1_PART_ROW_MAJOR_SMEM", "missing column-major `__shared__ int32_t si[16][kFastDf2TopPartThreads]`"))
    if re.search(
        r"__shared__\s+float\s+sv\s*\[\s*(?:kFastDf2TopPartThreads|32)\s*\]\s*\[\s*16\s*\]\s*;",
        part,
    ) or re.search(
        r"__shared__\s+int32_t\s+si\s*\[\s*(?:kFastDf2TopPartThreads|32)\s*\]\s*\[\s*16\s*\]\s*;",
        part,
    ):
        errs.append(("R1_PART_ROW_MAJOR_SMEM", "part kernel still declares row-major sv[32][16] or si[32][16]"))
    if not re.search(
        r"__shared__\s+uint8_t\s+s_head\s*\[\s*(?:kFastDf2TopPartThreads|32)\s*\]\s*;",
        part,
    ):
        errs.append(("R1_PART_S_HEAD_MISSING", "missing `__shared__ uint8_t s_head[kFastDf2TopPartThreads]`"))

    # Initialization must use column-major indexing.
    if not (
        re.search(r"sv\s*\[\s*j\s*\]\s*\[\s*tid\s*\]\s*=\s*-INFINITY\s*;", part)
        and re.search(r"si\s*\[\s*j\s*\]\s*\[\s*tid\s*\]\s*=\s*0x7fffffff\s*;", part, re.I)
    ):
        errs.append(("R1_PART_INIT_ROW_MAJOR", "missing column-major init `sv[j][tid]=-INF; si[j][tid]=0x7fffffff;`"))

    # Any sv[tid]/si[tid] anywhere in part is a row-major regression.
    if re.search(r"\bsv\s*\[\s*tid\s*\]", part) or re.search(r"\bsi\s*\[\s*tid\s*\]", part):
        errs.append(("R1_PART_ROW_MAJOR_INDEX", "part kernel indexes sv[tid] or si[tid] (row-major regression)"))

    # X16-A filter guard.
    if not re.search(
        r"if\s*\(\s*!\s*fast_df2_better_cand\s*\(\s*v\s*,\s*id\s*,\s*thresh_v\s*,\s*thresh_i\s*\)\s*\)\s*return\s*;",
        part,
    ):
        errs.append(("R1_PART_CONSIDER_FILTER_MISSING", "missing exact `if (!fast_df2_better_cand(v, id, thresh_v, thresh_i)) return;`"))

    # X17-A insertion loop + single SMEM read per candidate in column-major layout.
    m_loop = re.search(
        r"#\s*pragma\s+unroll\s+1\s*\n\s*for\s*\(\s*int\s+j\s*=\s*0\s*;\s*j\s*<\s*16\s*;\s*\+\+\s*j\s*\)",
        part,
    )
    if not m_loop:
        errs.append(("R1_PART_UNROLL1_LOOP_MISSING", "missing `#pragma unroll 1 for (int j = 0; j < 16; ++j)`"))
    else:
        ob = part.find("{", m_loop.end() - 1)
        rb = find_matching(part, ob, "{", "}")
        jbody = part[ob + 1 : rb] if rb > ob else ""
        m_sv = re.search(
            r"(?:const\s+)?float\s+([A-Za-z_]\w*)\s*=\s*sv\s*\[\s*j\s*\]\s*\[\s*tid\s*\]\s*;",
            jbody,
        )
        m_si = re.search(
            r"(?:const\s+)?(?:int32_t|int)\s+([A-Za-z_]\w*)\s*=\s*si\s*\[\s*j\s*\]\s*\[\s*tid\s*\]\s*;",
            jbody,
        )
        if not m_sv or not m_si:
            errs.append(("R1_PART_CONSIDER_DOUBLE_READ", "j-loop must read sv[j][tid] and si[j][tid] once into locals"))
        else:
            sv_loc, si_loc = m_sv.group(1), m_si.group(1)
            mc = re.search(r"fast_df2_better_cand\s*\(([^)]*)\)", jbody)
            if not mc:
                errs.append(("R1_PART_CONSIDER_SWAP_BAD", "j-loop missing fast_df2_better_cand swap comparison"))
            else:
                args = [a.strip() for a in mc.group(1).split(",")]
                if len(args) != 4 or args[2] != sv_loc or args[3] != si_loc:
                    errs.append((
                        "R1_PART_CONSIDER_DOUBLE_READ",
                        f"j-loop comparator must reuse single-read locals ({sv_loc},{si_loc}), got args={args}",
                    ))
            if not (
                re.search(r"sv\s*\[\s*j\s*\]\s*\[\s*tid\s*\]\s*=", jbody)
                and re.search(r"si\s*\[\s*j\s*\]\s*\[\s*tid\s*\]\s*=", jbody)
            ):
                errs.append(("R1_PART_CONSIDER_SWAP_BAD", "j-loop must write back swapped values to sv[j][tid]/si[j][tid]"))

    # Tail threshold refresh must use column-major sv[15][tid]/si[15][tid].
    if not (
        re.search(r"thresh_v\s*=\s*sv\s*\[\s*15\s*\]\s*\[\s*tid\s*\]\s*;", part)
        and re.search(r"thresh_i\s*=\s*si\s*\[\s*15\s*\]\s*\[\s*tid\s*\]\s*;", part)
    ):
        errs.append(("R1_PART_THRESH_COL_MAJOR_MISSING", "threshold refresh must read column-major sv[15][tid]/si[15][tid]"))

    # X17-A float4 single-instance contract.
    norm = re.sub(r"\s+", "", part)
    if "consider(vals[lane4]" not in norm:
        errs.append(("R1_PART_FLOAT4_CONTRACT_MISSING", "missing single-instance `consider(vals[lane4], ...)`"))
    if re.search(r"consider\s*\(\s*v4\s*\.", part):
        errs.append(("R1_PART_FLOAT4_CONTRACT_MISSING", "float4 scan expanded 4x consider(v4.*), breaking x17a"))

    # tid==0 k-way merge must read column-major sv[h][t]/si[h][t], never transposed sv[t][h].
    if not (
        re.search(r"\bsv\s*\[\s*[A-Za-z_]\w*\s*\]\s*\[\s*t\s*\]", part)
        and re.search(r"\bsi\s*\[\s*[A-Za-z_]\w*\s*\]\s*\[\s*t\s*\]", part)
    ):
        errs.append(("R1_PART_MERGE_INDEX_BAD", "tid==0 k-way merge must read column-major sv[h][t]/si[h][t]"))
    if re.search(r"\bsv\s*\[\s*t\s*\]", part) or re.search(r"\bsi\s*\[\s*t\s*\]", part):
        errs.append(("R1_PART_MERGE_INDEX_BAD", "tid==0 k-way merge uses transposed sv[t][h]/si[t][h] (OOB/race)"))

    # Barrier discipline + post-barrier serial merge.
    nb = count_syncthreads(part)
    if nb < 1 or nb > 2:
        errs.append(("R1_PART_BARRIER_COUNT", f"expected 1..2 __syncthreads() in part kernel, got {nb}"))
    if has_loop_syncthreads(part):
        errs.append(("R1_PART_BARRIER_LOOP", "__syncthreads() appears inside a loop in part kernel"))
    sync_pos = [m.start() for m in re.finditer(r"\b__syncthreads\s*\(", part)]
    if sync_pos:
        tail = part[sync_pos[-1] :]
        if "s_head" not in tail or "fast_df2_better_cand" not in tail:
            errs.append(("R1_PART_MERGE_SHARED_MISSING", "post-barrier k-way merge missing s_head/fast_df2_better_cand"))
        if not re.search(r"if\s*\(\s*tid\s*==\s*0\s*\)", tail):
            errs.append(("R1_PART_MERGE_SHARED_MISSING", "post-barrier 32-way merge must run under `if (tid == 0)`"))
        if not re.search(r"==\s*-INFINITY\s*\)\s*\?\s*-1\s*:", tail):
            errs.append(("R1_PART_NEGINF_GUARD_MISSING", "missing `cidx = (wv == -INFINITY) ? -1 : wi` guard"))

    # Forbidden constructs and stack/SMEM budgets.
    if re.search(r"__shfl|atomic", part):
        errs.append(("R1_PART_SHFL_ATOMIC_FORBIDDEN", "part kernel must not use __shfl* or atomic*"))
    for lm in re.finditer(
        r"(?m)^\s*(?!__shared__)(?:const\s+)?(?:float|int32_t|uint32_t|int|uint8_t)\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]",
        part,
    ):
        if int(lm.group(2)) > 8:
            errs.append(("R1_PART_LOCAL_ARRAY_TOO_BIG", f"large local stack array `{lm.group(0).strip()}` forbidden"))
    sm = smem_bytes(part)
    if sm > 4160:
        errs.append(("R1_PART_SMEM_OVER_BUDGET", f"part SMEM={sm} B > 4160 B"))

    return errs


# ---------------------------------------------------------------------------
# R1 static audit: merge kernel (register cache + 4-Cluster)
# ---------------------------------------------------------------------------

def audit_merge(merge: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    # 8 KiB sv/si shared arrays must be gone; any residual sv[/si[ identifier is a regression.
    if re.search(r"__shared__\s+(?:float|int32_t)\s+s[vi]\s*\[", merge) or re.search(r"\bs[vi]\s*\[", merge):
        errs.append(("R1_MERGE_SMEM_8K_REGRESSED", "merge kernel still declares/uses shared sv[]/si[]"))

    # Per-thread 4-candidate register cache.
    if not (re.search(r"\bfloat\s+rv\s*\[\s*4\s*\]\s*;", merge) and re.search(r"\bint32_t\s+ri\s*\[\s*4\s*\]\s*;", merge)):
        errs.append(("R1_MERGE_REG_CACHE_MISSING", "merge kernel missing register cache `float rv[4]; int32_t ri[4];`"))

    # Load loop must map tid + m*256 into cval/cidx with exact stride.
    load_found = False
    stride_bad = True
    for lm in re.finditer(r"for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*4\s*;\s*\+\+\s*\1\s*\)", merge):
        mvar = lm.group(1)
        ob = merge.find("{", lm.end() - 1)
        rb = find_matching(merge, ob, "{", "}")
        if rb <= ob:
            continue
        body = merge[ob + 1 : rb]
        has_rv = re.search(rf"rv\s*\[\s*{re.escape(mvar)}\s*\]\s*=\s*cval\s*\[", body)
        has_ri = re.search(rf"ri\s*\[\s*{re.escape(mvar)}\s*\]\s*=\s*cidx\s*\[", body)
        if has_rv and has_ri:
            load_found = True
            if re.search(rf"\btid\s*\+\s*{re.escape(mvar)}\s*\*\s*256\b|\btid\s*\+\s*256\s*\*\s*{re.escape(mvar)}\b", body):
                stride_bad = False
            break
    if not load_found:
        errs.append(("R1_MERGE_REG_CACHE_MISSING", "merge kernel missing rv/ri load loop from cval/cidx"))
    elif stride_bad:
        errs.append(("R1_MERGE_REG_STRIDE_BAD", "merge candidate stride must be tid + m * 256 (4 candidates x 256 threads)"))

    # Initial global->SMEM barrier must be removed, k-loop must scan rv/ri registers.
    m_kloop = re.search(r"for\s*\(\s*int\s+k\s*=\s*0\s*;\s*k\s*<\s*16\s*;\s*\+\+\s*k\s*\)", merge)
    if not m_kloop:
        errs.append(("R1_MERGE_KLOOP_MISSING", "merge kernel missing 16-round `for (int k = 0; k < 16; ++k)` loop"))
    else:
        head = merge[: m_kloop.start()]
        if re.search(r"\b__syncthreads\s*\(", head):
            errs.append(("R1_MERGE_INITIAL_BARRIER_PRESENT", "merge kernel still has initial __syncthreads() before k-loop"))
        ob = merge.find("{", m_kloop.end() - 1)
        rb = find_matching(merge, ob, "{", "}")
        kbody = merge[ob + 1 : rb] if rb > ob else ""
        if not (re.search(r"\brv\s*\[", kbody) and re.search(r"\bri\s*\[", kbody)):
            errs.append(("R1_MERGE_REG_SCAN_MISSING", "k-loop must scan register arrays rv[]/ri[] instead of shared sv/si"))

    # Preserved tie-order, -inf guard, 8-step->32-winner tree, 31-way tid==0 scan.
    if "fast_df2_better_cand" not in merge or "prev_v" not in merge or "prev_id" not in merge:
        errs.append(("R1_MERGE_TIE_ORDER_MISSING", "merge kernel must preserve prev_v/prev_id + fast_df2_better_cand"))
    elif not re.search(r"(?<![<>=!])>\s*prev_id\b", merge):
        errs.append(("R1_MERGE_TIE_ORDER_MISSING", "merge kernel must preserve strict `idx > prev_id` tie advance"))
    if not re.search(r"==\s*-INFINITY\s*\)\s*\?\s*0\s*:", merge):
        errs.append(("R1_MERGE_NEGINF_GUARD_MISSING", "merge kernel missing `(wv == -INFINITY) ? 0 : wi` guard"))

    if not re.search(
        r"for\s*\(\s*int\s+st\s*=\s*128\s*;\s*st\s*>=\s*32\s*;\s*st\s*>>=\s*1\s*\)",
        merge,
    ):
        errs.append(("R1_MERGE_TREE_OR_TID0_BAD", "merge kernel must preserve `for (int st = 128; st >= 32; st >>= 1)`"))
    if not (
        re.search(r"__shared__\s+float\s+s_red_v\s*\[\s*256\s*\]\s*;", merge)
        and re.search(r"__shared__\s+int32_t\s+s_red_i\s*\[\s*256\s*\]\s*;", merge)
        and re.search(r"if\s*\(\s*tid\s*==\s*0\s*\)", merge)
        and re.search(r"for\s*\(\s*int\s+t\s*=\s*1\s*;\s*t\s*<\s*32\s*;\s*\+\+\s*t\s*\)", merge)
        and "s_win_v" in merge
        and "s_win_i" in merge
    ):
        errs.append(("R1_MERGE_TREE_OR_TID0_BAD", "merge kernel missing s_red_v/s_red_i or tid==0 31-step scan/s_win_v/s_win_i"))

    # Static textual call sites: 3 (post-s_red, inside st tree, post-tid0) execute over the loops;
    # the old initial global->SMEM barrier must be gone (checked above).
    nb = count_syncthreads(merge)
    if nb < 3:
        errs.append(("R1_MERGE_BARRIER_COUNT_BAD", f"merge kernel has only {nb} __syncthreads() call sites (expected >=3)"))
    if re.search(r"__shfl|atomic", merge):
        errs.append(("R1_MERGE_SHFL_ATOMIC_FORBIDDEN", "merge kernel must not use __shfl* or atomic*"))
    for lm in re.finditer(
        r"(?m)^\s*(?!__shared__)(?:const\s+)?(?:float|int32_t|uint32_t|int|uint8_t)\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]",
        merge,
    ):
        if int(lm.group(2)) > 8:
            errs.append(("R1_MERGE_LOCAL_ARRAY_TOO_BIG", f"large local stack array `{lm.group(0).strip()}` forbidden"))
    sm = smem_bytes(merge)
    if sm > 2560:
        errs.append(("R1_MERGE_SMEM_OVER_BUDGET", f"merge SMEM={sm} B > 2560 B (4-Cluster budget)"))
    return errs


# ---------------------------------------------------------------------------
# R1/R3 static audit: FastDf2ProfGuard ev[7] + draft mark boundaries
# ---------------------------------------------------------------------------

def _split_top_level_args(s: str) -> List[str]:
    args: List[str] = []
    cur: List[str] = []
    depth = 0
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c in ('"', "'"):
            q = c
            cur.append(c)
            i += 1
            while i < n:
                ch = s[i]
                cur.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    cur.append(s[i])
                    i += 1
                elif ch == q:
                    break
            continue
        if c == "(":
            depth += 1
            cur.append(c)
        elif c == ")":
            depth -= 1
            cur.append(c)
        elif c == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
        i += 1
    if cur or args:
        args.append("".join(cur).strip())
    return args


def _extract_fprintf_parts(guard: str) -> Optional[Tuple[str, List[str]]]:
    m = re.search(r"(?:std::)?fprintf\s*\(", guard)
    if not m:
        return None
    lp = m.end() - 1
    rp = find_matching(guard, lp, "(", ")")
    if rp < 0:
        return None
    args = _split_top_level_args(guard[lp + 1 : rp])
    if len(args) < 3:
        return None
    fmt = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', args[1]))
    return fmt, args[2:]


def audit_profiling(clean: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    guard = extract_struct(clean, "FastDf2ProfGuard")
    if not guard:
        return [("R1_PROF_GUARD_MISSING", "struct FastDf2ProfGuard not found")]

    if not (re.search(r"cudaEvent_t\s+ev\s*\[\s*7\s*\]", guard) and re.search(r"bool\s+rec\s*\[\s*7\s*\]", guard)):
        errs.append(("R1_PROF_EV7_MISSING", "FastDf2ProfGuard must declare ev[7] and rec[7]"))

    loops7 = re.findall(r"for\s*\(\s*int\s+i\s*=\s*0\s*;\s*i\s*<\s*7\s*;\s*\+\+\s*i\s*\)", guard)
    loops5 = re.findall(r"for\s*\(\s*int\s+i\s*=\s*0\s*;\s*i\s*<\s*5\s*;\s*\+\+\s*i\s*\)", guard)
    if len(loops5) > 0 or len(loops7) < 3:
        errs.append(("R1_PROF_LOOP_NOT_7", f"init/finish/destructor event loops must all be i<7 (found loops7={len(loops7)}, loops5={len(loops5)})"))

    # Sub-event elapsed pairs: part=ev[3]->ev[5], merge=ev[5]->ev[6], sel=ev[6]->ev[4].
    def _dest(pat_events: str) -> Optional[str]:
        mm = re.search(
            r"cudaEventElapsedTime\s*\(\s*&\s*([A-Za-z_]\w*)\s*,\s*" + pat_events + r"\s*\)",
            guard,
        )
        return mm.group(1) if mm else None

    part_v = _dest(r"ev\s*\[\s*3\s*\]\s*,\s*ev\s*\[\s*5\s*\]")
    merge_v = _dest(r"ev\s*\[\s*5\s*\]\s*,\s*ev\s*\[\s*6\s*\]")
    sel_v = _dest(r"ev\s*\[\s*6\s*\]\s*,\s*ev\s*\[\s*4\s*\]")
    if not (part_v and merge_v and sel_v):
        errs.append(("R1_PROF_SUBEVENT_RANGE_BAD", f"missing elapsed pairs part=ev[3]->ev[5]({part_v}), merge=ev[5]->ev[6]({merge_v}), sel=ev[6]->ev[4]({sel_v})"))

    if not re.search(
        r"cudaEventElapsedTime\s*\(\s*&\s*\w+\s*,\s*ev\s*\[\s*0\s*\]\s*,\s*ev\s*\[\s*4\s*\]\s*\)",
        guard,
    ):
        errs.append(("R1_PROF_TOTAL_RANGE_BAD", "total elapsed must remain ev[0]->ev[4]"))
    if not re.search(
        r"cudaEventElapsedTime\s*\(\s*&seg\s*\[\s*i\s*\]\s*,\s*ev\s*\[\s*i\s*\]\s*,\s*ev\s*\[\s*i\s*\+\s*1\s*\]\s*\)",
        guard,
    ):
        errs.append(("R1_PROF_ORIG_SEG_BROKEN", "original 4-segment loop ev[i]->ev[i+1] must remain"))

    fp = _extract_fprintf_parts(guard)
    if fp is None:
        errs.append(("R1_PROF_FORMAT_MISSING", "cannot parse fprintf format/args in FastDf2ProfGuard::finish"))
    else:
        fmt, args = fp
        if not re.search(r"total\s*=\s*%\.3fms", fmt):
            errs.append(("R1_PROF_FORMAT_MISSING", "fprintf must retain total=%.3fms"))
        if not re.search(
            r"ingest\s*=\s*%\.3f\s+layers\s*=\s*%\.3f\s+head\s*=\s*%\.3f\s+topk_sel\s*=\s*%\.3f",
            fmt,
        ):
            errs.append(("R1_PROF_FORMAT_MISSING", "fprintf must retain `(ingest=%.3f layers=%.3f head=%.3f topk_sel=%.3f)` fields"))
        # Use `(?<![A-Za-z0-9_])` so `sel=%.3f` does not false-match inside `topk_sel=%.3f`.
        mf_part = re.search(r"(?<![A-Za-z0-9_])part\s*=\s*%\.3f", fmt)
        mf_merge = re.search(r"(?<![A-Za-z0-9_])merge\s*=\s*%\.3f", fmt)
        mf_sel = re.search(r"(?<![A-Za-z0-9_])sel\s*=\s*%\.3f", fmt)
        if not (mf_part and mf_merge and mf_sel and mf_part.start() < mf_merge.start() < mf_sel.start()):
            errs.append(("R1_PROF_FORMAT_MISSING", f"fprintf must append `part=%.3f merge=%.3f sel=%.3f` in order, got fmt={fmt!r}"))
        if part_v and merge_v and sel_v:
            arg_text = ",".join(args)
            arg_idx = {}
            for key, var in (("part", part_v), ("merge", merge_v), ("sel", sel_v)):
                if not re.search(rf"\b{re.escape(var)}\b", arg_text):
                    errs.append(("R1_PROF_PRINT_ARGS_BAD", f"fprintf args missing sub-event variable `{var}`"))
                else:
                    arg_idx[key] = next(
                        (i for i, a in enumerate(args) if re.search(rf"\b{re.escape(var)}\b", a)),
                        -1,
                    )
            if arg_idx.get("part", 999) >= arg_idx.get("merge", 999) or arg_idx.get("merge", 999) >= arg_idx.get("sel", 999):
                errs.append(("R1_PROF_PRINT_ARGS_BAD", f"fprintf args must pass part,merge,sel in that order; got {arg_idx}"))

    # Draft mark ordering relative to the three launches.
    m_part_launch = re.search(r"fast_df2_topk16_part_kernel\s*<<<", clean)
    m_merge_launch = re.search(r"fast_df2_topk16_merge_kernel\s*<<<", clean)
    m_select_launch = re.search(r"fast_df2_select_kernel\s*<<<", clean)
    mark_pos: dict = {}
    for mm in re.finditer(r"profg\s*\.\s*mark\s*\(\s*(\d+)\s*,\s*st\s*\)", clean):
        mark_pos.setdefault(int(mm.group(1)), []).append(mm.start())
    if not (m_part_launch and m_merge_launch and m_select_launch):
        errs.append(("R1_PROF_DRAFT_MARK_ORDER_BAD", "missing one of part/merge/select launches in draft()"))
    else:
        p_launch = m_part_launch.start()
        m_launch = m_merge_launch.start()
        s_launch = m_select_launch.start()
        needed = [3, 5, 6, 4]
        if any(len(mark_pos.get(k, [])) != 1 for k in needed):
            errs.append(("R1_PROF_DRAFT_MARK_ORDER_BAD", f"expected exactly one mark(3/5/6/4), got { {k: len(v) for k,v in mark_pos.items()} }"))
        else:
            if not (mark_pos[3][0] < p_launch < mark_pos[5][0] < m_launch < mark_pos[6][0] < s_launch < mark_pos[4][0]):
                errs.append((
                    "R1_PROF_DRAFT_MARK_ORDER_BAD",
                    f"expected mark3<part<mark5<merge<mark6<select<mark4, got "
                    f"{mark_pos[3][0]},{p_launch},{mark_pos[5][0]},{m_launch},{mark_pos[6][0]},{s_launch},{mark_pos[4][0]}",
                ))

    # X19-D token compatibility (scope: guard + draft).
    for tok in ("cudaEventCreate", "cudaEventRecord", "cudaEventElapsedTime", "cudaEventDestroy", "musa_fast_df2_prof_enabled"):
        if tok not in clean:
            errs.append(("R1_PROF_X19D_COMPAT_MISSING", f"missing x19d profiling token `{tok}`"))

    return errs


# ---------------------------------------------------------------------------
# Combined static audit
# ---------------------------------------------------------------------------

def audit_static(src: str) -> List[Tuple[str, str]]:
    clean = strip_comments(src)
    errs: List[Tuple[str, str]] = []
    known = {"kFastDf2TopBlocks": 64, "kFastDf2TopPartThreads": 32, "kFastDf2TopCands": 1024}
    for name, want in (
        ("kFastDf2TopBlocks", 64),
        ("kFastDf2TopPartThreads", 32),
        ("kFastDf2TopCands", 1024),
    ):
        got = _const_int_value(clean, name, known)
        if got != want:
            errs.append(("R1_TOPK16_CONST_MISSING", f"constant `{name}` expected {want}, got {got}"))

    part = extract_function(clean, "fast_df2_topk16_part_kernel")
    if part is None:
        errs.append(("R1_TOPK16_PART_MISSING", "fast_df2_topk16_part_kernel not found"))
    else:
        errs += audit_part(part)

    merge = extract_function(clean, "fast_df2_topk16_merge_kernel")
    if merge is None:
        errs.append(("R1_TOPK16_MERGE_MISSING", "fast_df2_topk16_merge_kernel not found"))
    else:
        errs += audit_merge(merge)

    errs += audit_profiling(clean)

    # x20e select compatibility (lightweight; select itself is unchanged by X22-B).
    sel = extract_function(clean, "fast_df2_select_kernel")
    if sel is None:
        errs.append(("R1_SELECT_COMPAT_BAD", "fast_df2_select_kernel missing"))
    else:
        if "__launch_bounds__(256, 4)" not in sel.replace(" ", "").replace("__launch_bounds__(256,4)", "__launch_bounds__(256, 4)"):
            # normalize whitespace check
            if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", sel):
                errs.append(("R1_SELECT_COMPAT_BAD", "fast_df2_select_kernel lost __launch_bounds__(256, 4)"))
        if not re.search(r"if\s*\(\s*rank\s*!=\s*256\s*\)\s*return\s*;", sel):
            errs.append(("R1_SELECT_COMPAT_BAD", "fast_df2_select_kernel lost `if (rank != 256) return;`"))
        if re.search(r"__shfl|atomic", sel):
            errs.append(("R1_SELECT_COMPAT_BAD", "fast_df2_select_kernel must remain __shfl/atomic-free"))

    # x15a file-wide forbidden tokens.
    if re.search(r"__shfl|inttoptr", clean):
        errs.append(("R1_X15A_FORBIDDEN_SYMBOL", "file must remain free of __shfl* and inttoptr"))

    return errs


# ---------------------------------------------------------------------------
# R2 C++20 UBSan 0-ULP Oracle (part + merge joint)
# ---------------------------------------------------------------------------

ORACLE_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

constexpr int kBlocks = 64;
constexpr int kThreads = 32;
constexpr int kCands = 1024;

static const float NEG_INF = -std::numeric_limits<float>::infinity();
static const float POS_INF = std::numeric_limits<float>::infinity();

static inline bool better_cand(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

static inline uint32_t fbits(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static inline bool fequal(float a, float b) {
    return fbits(a) == fbits(b);
}

static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void fill_logits(std::vector<float>& logits, int nd, int64_t n_vocab,
                        const std::string& pat, uint64_t seed) {
    uint64_t rng = seed ^ 0x123456789abcdef0ULL;
    static const float negzero_vals[5] = {0.0f, -0.0f, 1.0f, -1.0f, 2.0f};
    static const float special_vals[12] = {
        NEG_INF,
        -std::numeric_limits<float>::max(),
        -std::numeric_limits<float>::denorm_min(),
        -0.0f,
        0.0f,
        std::numeric_limits<float>::denorm_min(),
        1.0f,
        -1.0f,
        1e-38f,
        -1e-38f,
        std::numeric_limits<float>::max(),
        POS_INF,
    };
    for (int r = 0; r < nd; ++r) {
        float* rowp = logits.data() + size_t(r) * size_t(n_vocab);
        for (int64_t i = 0; i < n_vocab; ++i) {
            float v = 0.0f;
            if (pat == "all_equal_tie") {
                v = 1.25f;
            } else if (pat == "all_neginf") {
                v = NEG_INF;
            } else if (pat == "desc") {
                v = float(n_vocab - i);
            } else if (pat == "asc") {
                v = float(i % 1000000);
            } else if (pat == "ramp") {
                v = float(int(i % 7) - 3) + float((i / 3) % 5) * 0.5f;
            } else if (pat == "random_ties") {
                const int k = int(splitmix64(rng) % 33u) - 16;
                v = float(k) * 0.25f;
                if ((splitmix64(rng) & 63ULL) == 0ULL) v = NEG_INF;
            } else if (pat == "negzero_ties") {
                v = negzero_vals[size_t(splitmix64(rng) % 5u)];
            } else if (pat == "edge_special") {
                v = special_vals[size_t(splitmix64(rng) % 12u)];
            } else if (pat == "single_thread_dom") {
                // n_vocab=65536 => cs=1024. Block 0 thread 0 visits q = 0,32,...,224
                // (i.e. i in [0,1024) with (i/4)%32==0). Give those 32 logits high distinct
                // values and all others negative low values.
                if (i < 1024 && ((i / 4) % 32) == 0) {
                    const int64_t q = i / 4;
                    v = 1000.0f - float(q) * 0.5f;
                } else {
                    v = -50.0f + float(i % 13);
                }
            } else {
                v = float((i % 17) - 8);
            }
            rowp[i] = v;
        }
    }
}

static void run_part_block(const float* logits, int64_t n_vocab, int row, int blk,
                           float* cval_out, int32_t* cidx_out, bool transpose_bug) {
    float sv[16][kThreads];
    int32_t si[16][kThreads];
    uint8_t s_head[kThreads];
    for (int t = 0; t < kThreads; ++t) {
        for (int j = 0; j < 16; ++j) {
            sv[j][t] = NEG_INF;
            si[j][t] = 0x7fffffff;
        }
    }

    const int64_t cs = (n_vocab + i64_t(kBlocks) - 1) / i64_t(kBlocks);
    const int64_t c0 = int64_t(blk) * cs;
    const int64_t c1 = (c0 + cs < n_vocab) ? (c0 + cs) : n_vocab;
    const float* lrow = logits + size_t(row) * size_t(n_vocab);

    for (int t = 0; t < kThreads; ++t) {
        float thresh_v = NEG_INF;
        int32_t thresh_i = 0x7fffffff;
        auto consider = [&](float v, int32_t id) {
            if (!better_cand(v, id, thresh_v, thresh_i)) return;
            float cv = v;
            int32_t ci = id;
            for (int j = 0; j < 16; ++j) {
                const float cur_v = sv[j][t];
                const int32_t cur_i = si[j][t];
                if (better_cand(cv, ci, cur_v, cur_i)) {
                    sv[j][t] = cv;
                    si[j][t] = ci;
                    cv = cur_v;
                    ci = cur_i;
                }
            }
            thresh_v = sv[15][t];
            thresh_i = si[15][t];
        };

        const int64_t a0 = (c0 + 3) & ~int64_t(3);
        const int64_t a1 = c1 & ~int64_t(3);
        const bool aligned_row = ((reinterpret_cast<uintptr_t>(lrow) & 15u) == 0u) && (a0 < a1);
        if (aligned_row) {
            for (int64_t i = c0 + int64_t(t); i < a0; i += int64_t(kThreads)) {
                consider(lrow[i], static_cast<int32_t>(i));
            }
            const int64_t q0 = a0 >> 2;
            const int64_t q1 = a1 >> 2;
            for (int64_t q = q0 + int64_t(t); q < q1; q += int64_t(kThreads)) {
                const int32_t base_id = static_cast<int32_t>(q << 2);
                for (int lane4 = 0; lane4 < 4; ++lane4) {
                    consider(lrow[(q << 2) + int64_t(lane4)], base_id + lane4);
                }
            }
            for (int64_t i = a1 + int64_t(t); i < c1; i += int64_t(kThreads)) {
                consider(lrow[i], static_cast<int32_t>(i));
            }
        } else {
            for (int64_t i = c0 + int64_t(t); i < c1; i += int64_t(kThreads)) {
                consider(lrow[i], static_cast<int32_t>(i));
            }
        }
    }

    for (int t = 0; t < kThreads; ++t) s_head[t] = 0u;
    const size_t out_base = (size_t(row) * size_t(kBlocks) + size_t(blk)) * 16u;
    for (int k = 0; k < 16; ++k) {
        int win_t = 0;
        float wv = NEG_INF;
        int32_t wi = 0x7fffffff;
        for (int t = 0; t < kThreads; ++t) {
            const int h = int(s_head[t]);
            if (h < 16) {
                float cv;
                int32_t ci;
                if (transpose_bug) {
                    // Simulate a developer leaving row/col transposed sv[t][h] / si[t][h]
                    // under the new [16][32] layout (safe emulation with t & 15).
                    cv = sv[t & 15][h];
                    ci = si[t & 15][h];
                } else {
                    cv = sv[h][t];
                    ci = si[h][t];
                }
                if (better_cand(cv, ci, wv, wi)) {
                    wv = cv;
                    wi = ci;
                    win_t = t;
                }
            }
        }
        cval_out[out_base + size_t(k)] = wv;
        cidx_out[out_base + size_t(k)] = (wv == NEG_INF) ? -1 : wi;
        ++s_head[win_t];
    }
}

static void simulate_merge_row(const float* cval_all, const int32_t* cidx_all, int row,
                               float* out_val, int32_t* out_tok) {
    float rv[256][4];
    int32_t ri[256][4];
    const size_t base = size_t(row) * size_t(kBlocks) * 16u;
    for (int t = 0; t < 256; ++t) {
        for (int m = 0; m < 4; ++m) {
            const size_t i = size_t(t) + size_t(m) * 256u;
            rv[t][m] = cval_all[base + i];
            ri[t][m] = cidx_all[base + i];
        }
    }

    float s_red_v[256];
    int32_t s_red_i[256];
    float s_win_v = NEG_INF;
    int32_t s_win_i = 0x7fffffff;
    float prev_v = POS_INF;
    int32_t prev_id = -1;

    for (int k = 0; k < 16; ++k) {
        for (int t = 0; t < 256; ++t) {
            float bv = NEG_INF;
            int32_t bi = 0x7fffffff;
            for (int m = 0; m < 4; ++m) {
                const int32_t idx = ri[t][m];
                if (idx < 0) continue;
                const float v = rv[t][m];
                if (!((v < prev_v) || (v == prev_v && idx > prev_id))) continue;
                if (better_cand(v, idx, bv, bi)) {
                    bv = v;
                    bi = idx;
                }
            }
            s_red_v[t] = bv;
            s_red_i[t] = bi;
        }
        for (int st = 128; st >= 32; st >>= 1) {
            for (int t = 0; t < st; ++t) {
                if (better_cand(s_red_v[t + st], s_red_i[t + st], s_red_v[t], s_red_i[t])) {
                    s_red_v[t] = s_red_v[t + st];
                    s_red_i[t] = s_red_i[t + st];
                }
            }
        }
        {
            float wv = s_red_v[0];
            int32_t wi = s_red_i[0];
            for (int t = 1; t < 32; ++t) {
                if (better_cand(s_red_v[t], s_red_i[t], wv, wi)) {
                    wv = s_red_v[t];
                    wi = s_red_i[t];
                }
            }
            out_val[size_t(row) * 16u + size_t(k)] = wv;
            out_tok[size_t(row) * 16u + size_t(k)] = (wv == NEG_INF) ? 0 : wi;
            s_win_v = wv;
            s_win_i = wi;
        }
        prev_v = s_win_v;
        prev_id = s_win_i;
    }
}

static void reference_chunk_top16(const float* lrow, int64_t c0, int64_t c1,
                                  std::vector<std::pair<float, int32_t>>& out) {
    std::vector<std::pair<float, int32_t>> v;
    if (c1 > c0) {
        v.reserve(size_t(c1 - c0));
        for (int64_t i = c0; i < c1; ++i) {
            v.emplace_back(lrow[i], static_cast<int32_t>(i));
        }
    }
    auto cmp = [](const auto& a, const auto& b) {
        return better_cand(a.first, a.second, b.first, b.second);
    };
    if (v.size() > 16) {
        std::partial_sort(v.begin(), v.begin() + 16, v.end(), cmp);
    } else {
        std::sort(v.begin(), v.end(), cmp);
    }
    out.clear();
    out.reserve(16);
    for (int k = 0; k < 16; ++k) {
        if (size_t(k) < v.size()) out.push_back(v[size_t(k)]);
        else out.emplace_back(NEG_INF, 0x7fffffff);
    }
}

static void reference_global_top16(const float* lrow, int64_t n_vocab,
                                   float* out_val, int32_t* out_tok) {
    std::vector<std::pair<float, int32_t>> v;
    v.reserve(size_t(n_vocab));
    for (int64_t i = 0; i < n_vocab; ++i) {
        v.emplace_back(lrow[i], static_cast<int32_t>(i));
    }
    auto cmp = [](const auto& a, const auto& b) {
        return better_cand(a.first, a.second, b.first, b.second);
    };
    if (v.size() > 16) {
        std::partial_sort(v.begin(), v.begin() + 16, v.end(), cmp);
    } else {
        std::sort(v.begin(), v.end(), cmp);
    }
    for (int k = 0; k < 16; ++k) {
        if (size_t(k) < v.size()) {
            const float val = v[size_t(k)].first;
            const int32_t id = v[size_t(k)].second;
            out_val[k] = val;
            out_tok[k] = (val == NEG_INF) ? 0 : id;
        } else {
            out_val[k] = NEG_INF;
            out_tok[k] = 0;
        }
    }
}

static int run_case(const std::string& pattern, int nd, int64_t n_vocab, uint64_t seed) {
    std::vector<float> logits(size_t(nd) * size_t(n_vocab));
    fill_logits(logits, nd, n_vocab, pattern, seed);

    const size_t part_n = size_t(nd) * size_t(kBlocks) * 16u;
    std::vector<float> part_val(part_n);
    std::vector<int32_t> part_idx(part_n);
    for (int row = 0; row < nd; ++row) {
        for (int blk = 0; blk < kBlocks; ++blk) {
            run_part_block(logits.data(), n_vocab, row, blk,
                           part_val.data(), part_idx.data(), false);
        }
    }

    std::vector<float> merge_val(size_t(nd) * 16u);
    std::vector<int32_t> merge_tok(size_t(nd) * 16u);
    for (int row = 0; row < nd; ++row) {
        simulate_merge_row(part_val.data(), part_idx.data(), row,
                           merge_val.data(), merge_tok.data());
    }

    int part_mis = 0;
    int merge_mis = 0;
    std::vector<std::pair<float, int32_t>> ref_chunk;
    for (int row = 0; row < nd; ++row) {
        const float* lrow = logits.data() + size_t(row) * size_t(n_vocab);
        const int64_t cs = (n_vocab + int64_t(kBlocks) - 1) / int64_t(kBlocks);
        for (int blk = 0; blk < kBlocks; ++blk) {
            const int64_t c0 = int64_t(blk) * cs;
            const int64_t c1 = (c0 + cs < n_vocab) ? (c0 + cs) : n_vocab;
            reference_chunk_top16(lrow, c0, c1, ref_chunk);
            const size_t ob = (size_t(row) * size_t(kBlocks) + size_t(blk)) * 16u;
            for (int k = 0; k < 16; ++k) {
                const float exp_v = ref_chunk[size_t(k)].first;
                const int32_t exp_i = (exp_v == NEG_INF) ? -1 : ref_chunk[size_t(k)].second;
                if (!fequal(part_val[ob + size_t(k)], exp_v) || part_idx[ob + size_t(k)] != exp_i) {
                    if (part_mis < 4) {
                        std::printf("  PART_MISMATCH row=%d blk=%d k=%d got=(%.9g/%08x,%d) exp=(%.9g/%08x,%d)\n",
                                    row, blk, k,
                                    double(part_val[ob + size_t(k)]), unsigned(fbits(part_val[ob + size_t(k)])),
                                    int(part_idx[ob + size_t(k)]),
                                    double(exp_v), unsigned(fbits(exp_v)), int(exp_i));
                    }
                    ++part_mis;
                }
            }
        }
    }

    for (int row = 0; row < nd; ++row) {
        const float* lrow = logits.data() + size_t(row) * size_t(n_vocab);
        float ref_v[16];
        int32_t ref_t[16];
        reference_global_top16(lrow, n_vocab, ref_v, ref_t);
        for (int k = 0; k < 16; ++k) {
            const float got_v = merge_val[size_t(row) * 16u + size_t(k)];
            const int32_t got_t = merge_tok[size_t(row) * 16u + size_t(k)];
            if (!fequal(got_v, ref_v[k]) || got_t != ref_t[k]) {
                if (merge_mis < 4) {
                    std::printf("  MERGE_MISMATCH row=%d k=%d got=(%.9g/%08x,%d) exp=(%.9g/%08x,%d)\n",
                                row, k, double(got_v), unsigned(fbits(got_v)), int(got_t),
                                double(ref_v[k]), unsigned(fbits(ref_v[k])), int(ref_t[k]));
                }
                ++merge_mis;
            }
        }
    }

    int transpose_detected = -1;
    if (pattern == "single_thread_dom") {
        std::vector<float> tp_val(part_n);
        std::vector<int32_t> tp_idx(part_n);
        for (int row = 0; row < nd; ++row) {
            for (int blk = 0; blk < kBlocks; ++blk) {
                run_part_block(logits.data(), n_vocab, row, blk,
                               tp_val.data(), tp_idx.data(), true);
            }
        }
        bool diff = false;
        for (size_t i = 0; i < part_n; ++i) {
            if (!fequal(tp_val[i], part_val[i]) || tp_idx[i] != part_idx[i]) {
                diff = true;
                break;
            }
        }
        transpose_detected = diff ? 1 : 0;
    }

    std::printf("CASE %s nd=%d n_vocab=%lld part_mis=%d merge_mis=%d transpose=%d\n",
                pattern.c_str(), nd, (long long)n_vocab, part_mis, merge_mis, transpose_detected);
    return (part_mis == 0 && merge_mis == 0 && transpose_detected != 0) ? 0 : 1;
}

int main(int argc, char** argv) {
    if ((argc - 1) % 4 != 0) {
        std::printf("bad args\n");
        return 2;
    }
    bool seen_transpose = false;
    for (int a = 1; a < argc; a += 4) {
        const std::string pattern = argv[a];
        const int nd = std::atoi(argv[a + 1]);
        const long long n_vocab = std::atoll(argv[a + 2]);
        const unsigned long long seed = std::strtoull(argv[a + 3], nullptr, 0);
        const int rc = run_case(pattern, nd, static_cast<int64_t>(n_vocab), static_cast<uint64_t>(seed));
        if (pattern == "single_thread_dom") {
            // run_case already verifies transpose_detected != 0.
            seen_transpose = true;
        }
        if (rc != 0) return 1;
    }
    std::printf("ALL_CASES_OK transpose_witness_seen=%d\n", seen_transpose ? 1 : 0);
    return 0;
}
""".replace("i64_t(kBlocks)", "int64_t(kBlocks)")  # defensive typo fix if any


# Table-driven case rows: pattern, nd, n_vocab, seed.
ORACLE_CASES: List[Tuple[str, int, int, int]] = [
    # Degenerate single-token + empty blocks.
    ("random_ties", 1, 1, 1),
    # Fewer than 16 elements: all ties + trailing -inf sentinels.
    ("all_equal_tie", 1, 15, 2),
    # Exact 16 all -inf: part cidx=-1 skip -> merge tok=0.
    ("all_neginf", 1, 16, 3),
    # 17 elements across 64 blocks with chunk size 1 + row 1 unaligned pointer.
    ("ramp", 2, 17, 4),
    # 63 elements: block 0 only + ties.
    ("random_ties", 1, 63, 5),
    # 64 elements: signed-zero ties.
    ("negzero_ties", 1, 64, 6),
    # 200 elements, nd=2: edge specials (subnormal, +/-inf, +/-0, max).
    ("edge_special", 2, 200, 7),
    # 3880 elements: cs=61 (non-multiple of 4 -> prefix/suffix aligned path).
    ("random_ties", 2, 3880, 8),
    # 3880 all-equal ties: tie-break across part/merge.
    ("all_equal_tie", 1, 3880, 9),
    # 3881 elements, nd=2: row 1 pointer unaligned -> scalar fallback path.
    ("random_ties", 2, 3881, 10),
    # Single-thread dominance: catches transposed sv[t][h] merge read.
    ("single_thread_dom", 1, 65536, 11),
    # 248320 full vocab random ties (full production head size).
    ("random_ties", 1, 248320, 12),
    # 1000 ascending values, nd=2.
    ("asc", 2, 1000, 13),
]


def compile_and_run_oracle() -> Tuple[int, str, str]:
    gxx = "g++"
    src_hash = hashlib.sha256(ORACLE_CPP.encode("utf-8")).hexdigest()[:16]
    exe = CACHE_DIR / f"x22b_oracle_{src_hash}"
    if not exe.exists():
        cpp = CACHE_DIR / f"x22b_oracle_{src_hash}.cpp"
        cpp.write_text(ORACLE_CPP, encoding="utf-8")
        cmd = [
            gxx, "-std=c++20", "-O1",
            "-fsanitize=undefined", "-fno-sanitize-recover=undefined",
            str(cpp), "-o", str(exe),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if comp.returncode != 0:
            return 127, "", f"compile failed: {comp.stderr[:3000]}"
    args = [str(exe)]
    for pattern, nd, n_vocab, seed in ORACLE_CASES:
        args += [pattern, str(nd), str(n_vocab), str(seed)]
    run = subprocess.run(args, capture_output=True, text=True, timeout=120)
    return run.returncode, run.stdout, run.stderr


# ---------------------------------------------------------------------------
# R4 single-fault mutation harness
# ---------------------------------------------------------------------------

def _mutate_in_function(clean: str, fn_name: str, pattern: str, repl: str, flags=0) -> str:
    sp = function_span(clean, fn_name)
    if not sp:
        raise AssertionError(f"function span not found: {fn_name}")
    s, e = sp
    fn = clean[s:e]
    fn2, n = re.subn(pattern, repl, fn, count=1, flags=flags)
    if n != 1:
        raise AssertionError(f"mutant anchor not matched once in {fn_name}: {pattern!r} (n={n})")
    return clean[:s] + fn2 + clean[e:]


def _mutate_in_struct(clean: str, st_name: str, pattern: str, repl: str, flags=0, count: int = 1) -> str:
    sp = struct_span(clean, st_name)
    if not sp:
        raise AssertionError(f"struct span not found: {st_name}")
    s, e = sp
    body = clean[s:e]
    body2, n = re.subn(pattern, repl, body, count=count, flags=flags)
    if n == 0:
        raise AssertionError(f"mutant anchor not matched in {st_name}: {pattern!r}")
    return clean[:s] + body2 + clean[e:]


def _mutate_clean(clean: str, pattern: str, repl: str, flags=0) -> str:
    out, n = re.subn(pattern, repl, clean, count=1, flags=flags)
    if n != 1:
        raise AssertionError(f"mutant anchor not matched once: {pattern!r} (n={n})")
    return out


def run_mutants(clean: str) -> List[Tuple[str, str, bool]]:
    results: List[Tuple[str, str, bool]] = []

    def check(name: str, mutated: str, code: str) -> None:
        codes = [c for c, _ in audit_static(mutated)]
        results.append((name, code, code in codes))

    # M01: revert column-major sv declaration to row-major [32][16].
    check(
        "M01_PART_ROW_MAJOR_DECL",
        _mutate_in_function(
            clean, "fast_df2_topk16_part_kernel",
            r"__shared__\s+float\s+sv\s*\[\s*16\s*\]\s*\[\s*kFastDf2TopPartThreads\s*\]\s*;",
            "__shared__ float sv[kFastDf2TopPartThreads][16];",
        ),
        "R1_PART_ROW_MAJOR_SMEM",
    )

    # M02: revert init indexing to sv[tid][j] / si[tid][j].
    m02 = _mutate_in_function(
        clean, "fast_df2_topk16_part_kernel",
        r"sv\s*\[\s*j\s*\]\s*\[\s*tid\s*\]\s*=\s*-INFINITY\s*;",
        "sv[tid][j] = -INFINITY;",
    )
    m02 = _mutate_in_function(
        m02, "fast_df2_topk16_part_kernel",
        r"si\s*\[\s*j\s*\]\s*\[\s*tid\s*\]\s*=\s*0x7fffffff\s*;",
        "si[tid][j] = 0x7fffffff;",
    )
    check("M02_PART_INIT_ROW_MAJOR", m02, "R1_PART_INIT_ROW_MAJOR")

    # M03: comparator re-reads sv[j][tid]/si[j][tid] directly (double SMEM read).
    check(
        "M03_PART_CONSIDER_DOUBLE_READ",
        _mutate_in_function(
            clean, "fast_df2_topk16_part_kernel",
            r"fast_df2_better_cand\s*\(\s*cv\s*,\s*ci\s*,\s*cur_v\s*,\s*cur_i\s*\)",
            "fast_df2_better_cand(cv, ci, sv[j][tid], si[j][tid])",
        ),
        "R1_PART_CONSIDER_DOUBLE_READ",
    )

    # M04: threshold refresh regresses to row-major sv[tid][15].
    check(
        "M04_PART_THRESH_ROW_MAJOR",
        _mutate_in_function(
            clean, "fast_df2_topk16_part_kernel",
            r"thresh_v\s*=\s*sv\s*\[\s*15\s*\]\s*\[\s*tid\s*\]\s*;",
            "thresh_v = sv[tid][15];",
        ),
        "R1_PART_THRESH_COL_MAJOR_MISSING",
    )

    # M05: tid==0 merge reads transposed sv[t][h].
    check(
        "M05_PART_MERGE_TRANSPOSED",
        _mutate_in_function(
            clean, "fast_df2_topk16_part_kernel",
            r"const\s+float\s+cv\s*=\s*sv\s*\[\s*h\s*\]\s*\[\s*t\s*\]\s*;",
            "const float cv = sv[t][h];",
        ),
        "R1_PART_MERGE_INDEX_BAD",
    )

    # M06: barrier injected inside the 16-step j loop.
    check(
        "M06_PART_LOOP_BARRIER",
        _mutate_in_function(
            clean, "fast_df2_topk16_part_kernel",
            r"for\s*\(\s*int\s+j\s*=\s*0\s*;\s*j\s*<\s*16\s*;\s*\+\+\s*j\s*\)\s*\{",
            "for (int j = 0; j < 16; ++j) { __syncthreads();",
        ),
        "R1_PART_BARRIER_LOOP",
    )

    # M07: forbidden __shfl injected into part.
    check(
        "M07_PART_SHFL_INJECT",
        _mutate_in_function(
            clean, "fast_df2_topk16_part_kernel",
            r"const\s+int\s+tid\s*=\s*int\s*\(\s*threadIdx\.x\s*\)\s*;",
            "const int tid = int(threadIdx.x); (void)__shfl_xor_sync(0xffffffffu, tid, 1);",
        ),
        "R1_PART_SHFL_ATOMIC_FORBIDDEN",
    )

    # M08: merge re-introduces 8 KiB shared sv[kFastDf2TopCands].
    check(
        "M08_MERGE_KEEP_8K_SMEM",
        _mutate_in_function(
            clean, "fast_df2_topk16_merge_kernel",
            r"__shared__\s+float\s+s_red_v\s*\[\s*256\s*\]\s*;",
            "__shared__ float sv[kFastDf2TopCands];\n    __shared__ float s_red_v[256];",
        ),
        "R1_MERGE_SMEM_8K_REGRESSED",
    )

    # M09: merge drops cval load into rv[m].
    check(
        "M09_MERGE_DROP_RV_LOAD",
        _mutate_in_function(
            clean, "fast_df2_topk16_merge_kernel",
            r"rv\s*\[\s*m\s*\]\s*=\s*cval\s*\[[^\]]*\]\s*;",
            "rv[m] = 0.0f;",
        ),
        "R1_MERGE_REG_CACHE_MISSING",
    )

    # M10: merge tie guard weakened idx > prev_id -> idx >= prev_id.
    check(
        "M10_MERGE_TIE_GUARD_BROKEN",
        _mutate_in_function(
            clean, "fast_df2_topk16_merge_kernel",
            r"idx\s*>\s*prev_id",
            "idx >= prev_id",
        ),
        "R1_MERGE_TIE_ORDER_MISSING",
    )

    # M11: merge tree regresses to full 8-step st >= 1.
    check(
        "M11_MERGE_FULL_TREE",
        _mutate_in_function(
            clean, "fast_df2_topk16_merge_kernel",
            r"for\s*\(\s*int\s+st\s*=\s*128\s*;\s*st\s*>=\s*32\s*;\s*st\s*>>=\s*1\s*\)",
            "for (int st = 128; st >= 1; st >>= 1)",
        ),
        "R1_MERGE_TREE_OR_TID0_BAD",
    )

    # M12: merge drops -INFINITY -> 0 tok guard.
    check(
        "M12_MERGE_DROP_NEGINF_GUARD",
        _mutate_in_function(
            clean, "fast_df2_topk16_merge_kernel",
            r"\(\s*wv\s*==\s*-INFINITY\s*\)\s*\?\s*0\s*:\s*wi",
            "wi",
        ),
        "R1_MERGE_NEGINF_GUARD_MISSING",
    )

    # M13: forbidden __shfl injected into merge.
    check(
        "M13_MERGE_SHFL_INJECT",
        _mutate_in_function(
            clean, "fast_df2_topk16_merge_kernel",
            r"const\s+int\s+tid\s*=\s*int\s*\(\s*threadIdx\.x\s*\)\s*;",
            "const int tid = int(threadIdx.x); (void)__shfl_down_sync(0xffffffffu, tid, 1);",
        ),
        "R1_MERGE_SHFL_ATOMIC_FORBIDDEN",
    )

    # M14: profiling guard ev[7] regressed to ev[5].
    check(
        "M14_PROF_EV7_REGRESSED",
        _mutate_in_struct(
            clean, "FastDf2ProfGuard",
            r"cudaEvent_t\s+ev\s*\[\s*7\s*\]",
            "cudaEvent_t ev[5]",
        ),
        "R1_PROF_EV7_MISSING",
    )

    # M15: profiling event loops regressed from i<7 to i<5 across guard.
    check(
        "M15_PROF_LOOP_REGRESSED",
        _mutate_in_struct(
            clean, "FastDf2ProfGuard",
            r"i\s*<\s*7",
            "i < 5",
            count=0,
        ),
        "R1_PROF_LOOP_NOT_7",
    )

    # M16: mark(5) removed between part and merge.
    check(
        "M16_PROF_MISSING_MARK5",
        _mutate_clean(
            clean,
            r"profg\s*\.\s*mark\s*\(\s*5\s*,\s*st\s*\)\s*;",
            "/* dropped mark5 */",
        ),
        "R1_PROF_DRAFT_MARK_ORDER_BAD",
    )

    # M17: mark(6) removed between merge and select.
    check(
        "M17_PROF_MISSING_MARK6",
        _mutate_clean(
            clean,
            r"profg\s*\.\s*mark\s*\(\s*6\s*,\s*st\s*\)\s*;",
            "/* dropped mark6 */",
        ),
        "R1_PROF_DRAFT_MARK_ORDER_BAD",
    )

    # M18: part elapsed pair ev[3]->ev[5] corrupted to ev[3]->ev[6].
    check(
        "M18_PROF_PART_RANGE_BAD",
        _mutate_in_struct(
            clean, "FastDf2ProfGuard",
            r"(cudaEventElapsedTime\s*\(\s*&\w+\s*,\s*ev\s*\[\s*3\s*\]\s*,\s*)ev\s*\[\s*5\s*\]",
            r"\1ev[6]",
        ),
        "R1_PROF_SUBEVENT_RANGE_BAD",
    )

    # M19: fprintf drops part=%.3f format field.
    check(
        "M19_PROF_FORMAT_MISSING",
        _mutate_in_struct(
            clean, "FastDf2ProfGuard",
            r"part\s*=\s*%\.3f",
            "part=BAD",
        ),
        "R1_PROF_FORMAT_MISSING",
    )

    # M20: merge register load stride tid + m*256 corrupted to m*128.
    check(
        "M20_MERGE_STRIDE_BAD",
        _mutate_in_function(
            clean, "fast_df2_topk16_merge_kernel",
            r"tid\s*\+\s*m\s*\*\s*256",
            "tid + m * 128",
        ),
        "R1_MERGE_REG_STRIDE_BAD",
    )

    # M21: fprintf sub-event args swapped (part_ms, merge_ms -> merge_ms, part_ms).
    check(
        "M21_PROF_PRINT_ARGS_SWAPPED",
        _mutate_in_struct(
            clean, "FastDf2ProfGuard",
            r"part_ms\s*,\s*merge_ms\s*,\s*sel_ms",
            "merge_ms, part_ms, sel_ms",
        ),
        "R1_PROF_PRINT_ARGS_BAD",
    )

    return results


# ---------------------------------------------------------------------------
# Test suite
# ---------------------------------------------------------------------------

class TestWaveX22bFastDf2TopkBankfree(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = FAST_HIP.read_text(encoding="utf-8")
        cls.clean = strip_comments(cls.src)

    def test_r1_static_contract_part_merge_prof(self) -> None:
        errs = audit_static(self.clean)
        self.assertEqual(errs, [], f"R1 static contract audit failed:\n" + "\n".join(f"  {c}: {m}" for c, m in errs))

    def test_r2_cpp20_ubsan_part_merge_0ulp_oracle(self) -> None:
        rc, out, err = compile_and_run_oracle()
        self.assertEqual(rc, 0, f"R2 UBSan oracle failed rc={rc}\nSTDOUT:\n{out}\nSTDERR:\n{err[:2000]}")
        self.assertIn("ALL_CASES_OK", out)
        self.assertIn("transpose_witness_seen=1", out)
        self.assertNotIn("runtime error:", err)

    def test_r3_profiling_sub_events_and_x19d_compat(self) -> None:
        errs = audit_profiling(self.clean)
        self.assertEqual(errs, [], f"R3 profiling audit failed:\n" + "\n".join(f"  {c}: {m}" for c, m in errs))
        guard = extract_struct(self.clean, "FastDf2ProfGuard")
        self.assertIsNotNone(guard)
        assert guard is not None
        # Confirm sub-event pairs exist exactly once each and original formatting survives.
        for pat in (
            r"cudaEventElapsedTime\s*\(\s*&\w+\s*,\s*ev\s*\[\s*3\s*\]\s*,\s*ev\s*\[\s*5\s*\]\s*\)",
            r"cudaEventElapsedTime\s*\(\s*&\w+\s*,\s*ev\s*\[\s*5\s*\]\s*,\s*ev\s*\[\s*6\s*\]\s*\)",
            r"cudaEventElapsedTime\s*\(\s*&\w+\s*,\s*ev\s*\[\s*6\s*\]\s*,\s*ev\s*\[\s*4\s*\]\s*\)",
        ):
            self.assertEqual(len(re.findall(pat, guard)), 1, f"expected one elapsed pair matching {pat}")
        fp = _extract_fprintf_parts(guard)
        self.assertIsNotNone(fp)
        assert fp is not None
        fmt, args = fp
        self.assertIn("topk_sel=%.3f", fmt)
        self.assertIn("part=%.3f", fmt)
        self.assertIn("merge=%.3f", fmt)
        self.assertIn("sel=%.3f", fmt)
        self.assertGreaterEqual(len(args), 8)

    def test_r4_adversarial_21_single_fault_mutants(self) -> None:
        # Baseline must be clean so mutation kills are attributable to the single fault.
        base_errs = audit_static(self.clean)
        self.assertEqual(base_errs, [], f"R4 base static audit failed:\n" + "\n".join(f"  {c}: {m}" for c, m in base_errs))
        results = run_mutants(self.clean)
        self.assertGreaterEqual(len(results), 15, "must cover at least 15 single-fault mutants")
        missed = [(n, code) for n, code, killed in results if not killed]
        self.assertEqual(missed, [], f"mutants escaped audit: {missed}")
        self.assertEqual(len(results), 21)


if __name__ == "__main__":
    unittest.main(verbosity=2)
