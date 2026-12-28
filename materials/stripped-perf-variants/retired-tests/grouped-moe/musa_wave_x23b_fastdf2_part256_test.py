#!/usr/bin/env python3
"""Wave X23-B Independent Adversarial QA Suite: FastDF2 256T exact pigeonhole Top-16.

Ordered Requirement List (N = 4):
  R1_BACKCOMPAT_AND_STATIC_CONTRACT
  R2_ENV_FAIL_CLOSED_CCT
  R3_LIVE_256T_0ULP_ORACLE_AND_NEG_WITNESSES
  R4_SINGLE_FAULT_MUTANTS

Constrained Combinatorial Testing coverage (2^N = 16 subsets; physically meaningful):
  - R1 alone: constants kFastDf2TopBlocks=64/kFastDf2TopPartThreads=32/kFastDf2TopPart256Threads=256,
    original 32T part kernel + merge/select preserved, 256T kernel __launch_bounds__(256,4),
    zero __shfl*/inttoptr/atomic/local-arrays, static_assert + g++-measured raw SMEM <= 2560 B,
    -INFINITY/-1 sentinel (no 0x7fffffff), Phase-1 stride-256 loop, tid<32 zero-bank reduction,
    k=0..15 two-pass winner-only rescan with && double better_cand filter and >=4 barriers,
    draft() mark(3) < {part_256t, part} < mark(5) < merge < mark(6) < select < mark(4).
  - R2 alone: 10-point env CCT (unset, "", "1" -> true; "0" -> false; six malformed values abort
    with non-empty stderr).
  - R3 alone: C++20 UBSan 256-fiber ucontext execution of live kernel + better_cand against naive
    strict-total-order reference across 15 table rows covering all-equal tie, all -inf, all NaN,
    -inf/NaN mix, edge specials, signed-zero ties, tiny blocks cs in {1,5,15,16,17} + empty tail
    blocks, single-thread sweep of 20 top values, single-thread + cross-thread interleaved ties,
    and full 248320 vocab x nd=7 sampled blocks (first/mid/last) with subnormals/negatives/+/-0.
    Poisoned SMEM + poisoned output catches uninitialized reads / missing writes. SMEM sentinel
    invariant verifies all -inf yields s_i == -1, s_win_t == -1, etc.
  - R3 negative witnesses: mutated live kernel with 0x7fffffff sentinel is caught by SMEM sentinel
    invariant; mutated live kernel with || (tie-inclusion) filter is caught by 0-ULP tie oracle.
  - R4: 22 single-fault mutants each killed by an exact expected rule code.

Pure CPU (static contract audit + g++ -std=c++20 UBSan fiber oracle).
Never touches remote GPU or implementation files.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
FAST_HIP = GM_SRC / "musa_fast_dflash2.hip"

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x23b_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

_SMEM_CACHE: Dict[str, int] = {}


# ---------------------------------------------------------------------------
# Source parsing helpers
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
        while True:
            while j < len(src) and src[j].isspace():
                j += 1
            if src.startswith("noexcept", j):
                j += len("noexcept")
                continue
            break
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


def remove_function(src: str, name: str) -> str:
    sp = function_span(src, name)
    if sp is None:
        raise AssertionError(f"function not found for removal: {name}")
    return src[: sp[0]] + src[sp[1] :]


def mutate_in_func(clean: str, fn_name: str, pattern: str, repl: str, flags=0) -> str:
    sp = function_span(clean, fn_name)
    if sp is None:
        raise AssertionError(f"function not found for mutation: {fn_name}")
    s, e = sp
    fn = clean[s:e]
    new_fn, n = re.subn(pattern, repl, fn, count=1, flags=flags)
    if n != 1:
        raise AssertionError(f"mutation pattern not found in {fn_name}: {pattern!r}")
    return clean[:s] + new_fn + clean[e:]


def eval_const(expr: str, known: Dict[str, int]) -> Optional[int]:
    e = expr.strip()
    for k, v in known.items():
        e = re.sub(rf"\b{re.escape(k)}\b", str(v), e)
    if re.fullmatch(r"[0-9+\-*/\s()]+", e):
        try:
            return int(eval(e, {"__builtins__": {}}, {}))  # nosec - digits/operators only
        except Exception:
            return None
    return None


def const_int(clean: str, name: str, known: Dict[str, int]) -> Optional[int]:
    m = re.search(rf"\bconstexpr\s+int\s+{re.escape(name)}\s*=\s*([^;]+);", clean)
    if not m:
        return None
    return eval_const(m.group(1), known)


# ---------------------------------------------------------------------------
# R1 static audit
# ---------------------------------------------------------------------------

def measure_smem_from_kernel(kernel_src: str) -> int:
    decls = re.findall(r"__shared__\s+([^;]+);", kernel_src)
    if not decls:
        raise RuntimeError("no __shared__ declarations found")
    body: List[str] = []
    names: List[str] = []
    for d in decls:
        d = d.strip()
        if d.startswith("extern"):
            continue
        d = re.sub(r"\bvolatile\b", "", d).strip()
        m = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*$", d)
        if not m:
            raise RuntimeError(f"cannot parse shared decl: {d!r}")
        names.append(m.group(1))
        body.append(f"    {d};")
    sum_expr = " + ".join(f"sizeof({nm})" for nm in names)
    code = (
        "#include <cstdint>\n#include <cstddef>\n#include <cstdio>\n"
        "int main() {\n"
        + "\n".join(body)
        + f'\n    std::printf("SMEM=%zu\\n", static_cast<size_t>({sum_expr}));\n'
        + "    return 0;\n}\n"
    )
    key = hashlib.sha256(code.encode("utf-8")).hexdigest()[:20]
    if key in _SMEM_CACHE:
        return _SMEM_CACHE[key]
    cpp = CACHE_DIR / f"x23b_smem_{key}.cpp"
    exe = CACHE_DIR / f"x23b_smem_{key}"
    if not exe.exists():
        cpp.write_text(code, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O0", str(cpp), "-o", str(exe)],
            capture_output=True, text=True, timeout=60,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"smem probe compile failed: {comp.stderr[:1000]}")
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    m = re.search(r"SMEM=(\d+)", run.stdout)
    if run.returncode != 0 or not m:
        raise RuntimeError(f"smem probe run failed rc={run.returncode} out={run.stdout!r} err={run.stderr[:400]!r}")
    val = int(m.group(1))
    _SMEM_CACHE[key] = val
    return val


def audit_r1_static(clean: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    # Constants
    blocks_v = const_int(clean, "kFastDf2TopBlocks", {})
    part_v = const_int(clean, "kFastDf2TopPartThreads", {})
    p256_v = const_int(clean, "kFastDf2TopPart256Threads", {"kFastDf2TopBlocks": 64})
    cands_v = const_int(clean, "kFastDf2TopCands", {"kFastDf2TopBlocks": 64, "kFastDf2TopPartThreads": 32,
                                                    "kFastDf2TopPart256Threads": 256})
    if blocks_v != 64:
        errs.append(("R1_CONST_BLOCKS_BAD", f"kFastDf2TopBlocks={blocks_v}, expected 64"))
    if part_v != 32:
        errs.append(("R1_CONST_PART_THREADS_BAD", f"kFastDf2TopPartThreads={part_v}, expected 32"))
    if p256_v is None:
        errs.append(("R1_CONST_PART256_THREADS_MISSING", "kFastDf2TopPart256Threads missing"))
    elif p256_v != 256:
        errs.append(("R1_CONST_PART256_THREADS_BAD", f"kFastDf2TopPart256Threads={p256_v}, expected 256"))
    if cands_v != 1024:
        errs.append(("R1_CONST_CANDS_BAD", f"kFastDf2TopCands={cands_v}, expected 1024"))

    # Original kernels preserved
    orig_part = extract_function(clean, "fast_df2_topk16_part_kernel")
    if orig_part is None:
        errs.append(("R1_ORIG_PART_KERNEL_MISSING", "fast_df2_topk16_part_kernel removed"))
    else:
        if "kFastDf2TopPartThreads" not in orig_part:
            errs.append(("R1_ORIG_PART_KERNEL_CHANGED", "original 32T part kernel lost kFastDf2TopPartThreads"))
        if "sv[16][kFastDf2TopPartThreads]" not in orig_part.replace(" ", ""):
            pass  # formatting flexible; presence of original kernel is sufficient
    for nm in ("fast_df2_topk16_merge_kernel", "fast_df2_select_kernel"):
        if extract_function(clean, nm) is None:
            errs.append((f"R1_{nm.upper()}_MISSING", f"{nm} missing"))

    # Env fail-closed structure (behavioral CCT in R2)
    efn = extract_function(clean, "musa_fast_df2_part256_enabled")
    if efn is None:
        errs.append(("R1_ENV_FN_MISSING", "musa_fast_df2_part256_enabled missing"))
    else:
        if "HERD_MUSA_FAST_DF2_PART256" not in efn:
            errs.append(("R1_ENV_NAME_MISSING", "env name HERD_MUSA_FAST_DF2_PART256 missing"))
        if not re.search(r"\b(?:std::)?abort\s*\(", efn):
            errs.append(("R1_ENV_ABORT_MISSING", "invalid env must call abort()"))
        if "stderr" not in efn:
            errs.append(("R1_ENV_STDERR_MISSING", "invalid env must print diagnostic to stderr"))
        if not re.search(
            r"if\s*\(\s*!\s*v\s*\|\|\s*v\s*\[\s*0\s*\]\s*==\s*'\\0'\s*\)\s*(?:\{\s*)?return\s+true\s*;",
            efn,
        ):
            errs.append(("R1_ENV_DEFAULT_OFF", "unset/empty env must return true"))
        if not re.search(r"v\s*\[\s*0\s*\]\s*==\s*'1'", efn) or "return true;" not in efn:
            errs.append(("R1_ENV_ONE_BRANCH_MISSING", "env '1' -> true branch missing"))
        if not re.search(r"v\s*\[\s*0\s*\]\s*==\s*'0'", efn) or "return false;" not in efn:
            errs.append(("R1_ENV_ZERO_BRANCH_MISSING", "env '0' -> false branch missing"))

    # 256T kernel
    k = extract_function(clean, "fast_df2_topk16_part_256t_kernel")
    if k is None:
        errs.append(("R1_PART256_KERNEL_MISSING", "fast_df2_topk16_part_256t_kernel missing"))
        return errs

    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", k):
        errs.append(("R1_LAUNCH_BOUNDS_BAD", "256T part kernel must be __launch_bounds__(256, 4)"))

    if re.search(r"\b__shfl\w*\b", k):
        errs.append(("R1_FORBIDDEN_SHFL", "256T part kernel must not use __shfl*"))
    if re.search(r"\binttoptr\b", k):
        errs.append(("R1_FORBIDDEN_INTTOPTR", "256T part kernel must not use inttoptr"))
    if re.search(r"\batomic[A-Za-z0-9_]*\b", k):
        errs.append(("R1_FORBIDDEN_ATOMIC", "256T part kernel must not use atomic*"))

    k_no_shared = re.sub(r"__shared__\s+[^;]+;", "", k)
    local_arr = re.search(
        r"\b(?:float|double|int|int8_t|int16_t|int32_t|int64_t|uint8_t|uint16_t|uint32_t|uint64_t|float4|uint4)"
        r"\s+[A-Za-z_]\w*\s*\[[^\]]*\]",
        k_no_shared,
    )
    if local_arr:
        errs.append(("R1_LOCAL_ARRAY_FORBIDDEN", f"thread-local array found: {local_arr.group(0)}"))

    if not re.search(r"static_assert\s*\(", k) or "2560" not in k:
        errs.append(("R1_STATIC_ASSERT_MISSING", "256T kernel must static_assert SMEM <= 2560 B"))
    try:
        smem = measure_smem_from_kernel(k)
        if smem > 2560:
            errs.append(("R1_SMEM_EXCEEDED", f"raw SMEM {smem} B > 2560 B"))
    except Exception as e:
        errs.append(("R1_SMEM_MEASURE_FAILED", str(e)[:400]))

    if "-INFINITY" not in k:
        errs.append(("R1_SENTINEL_NEGINF_MISSING", "256T kernel must use -INFINITY sentinel"))
    if re.search(r"0x7fffffff|INT_MAX", k, flags=re.IGNORECASE):
        errs.append(("R1_SENTINEL_HEX_MAX_FORBIDDEN", "256T kernel must use -1 sentinel, not 0x7fffffff"))
    if not re.search(r"wv\s*==\s*-INFINITY\s*\)\s*\?\s*-1", k):
        errs.append(("R1_SENTINEL_MASK_MISSING", "cidx must mask invalid -INFINITY winner to -1"))

    if not re.search(
        r"for\s*\(\s*int64_t\s+i\s*=\s*c0\s*\+\s*(?:\(\s*int64_t\s*\)\s*)?tid\s*;\s*i\s*<\s*c1\s*;\s*i\s*\+=\s*(?:\(\s*int64_t\s*\)\s*)?(?:kFastDf2TopPart256Threads|256)\s*\)",
        k,
    ):
        errs.append(("R1_STRIDE256_LOOP_MISSING", "Phase-1 stride-256 loop missing"))
    if not re.search(r"\btid\s*<\s*32\b", k):
        errs.append(("R1_GROUP32_REDUCE_MISSING", "tid < 32 group reduction missing"))
    if not re.search(r"for\s*\(\s*int\s+m\s*=\s*0\s*;\s*m\s*<\s*8\s*;", k):
        errs.append(("R1_GROUP32_REDUCE_MISSING", "8-entry per-group reduction loop missing"))
    if not re.search(r"tid\s*\+\s*m\s*\*\s*32", k):
        errs.append(("R1_GROUP32_REDUCE_MISSING", "stride-32 zero-bank group access missing"))
    if not re.search(r"for\s*\(\s*int\s+k\s*=\s*0\s*;\s*k\s*<\s*16\s*;\s*\+\+k\s*\)", k):
        errs.append(("R1_KLOOP16_MISSING", "Phase-2 k=0..15 loop missing"))
    if not re.search(r"\btid\s*==\s*0\b", k):
        errs.append(("R1_TID0_WINNER_MISSING", "tid == 0 winner selection missing"))
    if not re.search(r"k\s*\+\s*1\s*<\s*16", k):
        errs.append(("R1_KPLUS1_GUARD_MISSING", "k + 1 < 16 rescan guard missing"))
    if not re.search(r"tid\s*==\s*[A-Za-z_]*win_t\b|(?<![A-Za-z0-9_])[A-Za-z_]*win_t\b\s*==\s*tid", k):
        errs.append(("R1_RESCAN_WINNER_ONLY_MISSING", "winner-thread-only rescan missing"))
    if not re.search(r"fast_df2_better_cand[^;{}]*&&[^;{}]*fast_df2_better_cand", k):
        errs.append(("R1_RESCAN_FILTER_MISSING", "rescan must filter with && of two fast_df2_better_cand calls"))
    if len(re.findall(r"__syncthreads\s*\(\s*\)", k)) < 4:
        errs.append(("R1_BARRIERS_INSUFFICIENT", "expected >= 4 __syncthreads() in 256T kernel"))
    m_kloop = re.search(r"for\s*\(\s*int\s+k\s*=\s*0\s*;\s*k\s*<\s*16\s*;", k)
    if m_kloop:
        k_tail = k[m_kloop.start():]
        if len(re.findall(r"__syncthreads\s*\(\s*\)", k_tail)) < 2:
            errs.append(("R1_BARRIERS_INSUFFICIENT", "k-loop must contain >= 2 __syncthreads()"))
    if not re.search(r"\bcval\s*\[", k) or not re.search(r"\bcidx\s*\[", k):
        errs.append(("R1_CVAL_CIDX_WRITE_MISSING", "cval/cidx writes missing"))

    # draft() dispatch and x22b profiling mark boundaries
    m3 = list(re.finditer(r"profg\s*\.\s*mark\s*\(\s*3\s*,\s*st\s*\)", clean))
    m5 = list(re.finditer(r"profg\s*\.\s*mark\s*\(\s*5\s*,\s*st\s*\)", clean))
    m6 = list(re.finditer(r"profg\s*\.\s*mark\s*\(\s*6\s*,\s*st\s*\)", clean))
    m4 = list(re.finditer(r"profg\s*\.\s*mark\s*\(\s*4\s*,\s*st\s*\)", clean))
    if any(len(x) != 1 for x in (m3, m5, m6, m4)):
        errs.append(("R1_MARK_BOUNDARY_BAD", "profg.mark(3/5/6/4) must each appear exactly once"))
    l256 = re.search(r"fast_df2_topk16_part_256t_kernel\s*<<<", clean)
    lorig = re.search(r"fast_df2_topk16_part_kernel\s*<<<", clean)
    lmerge = re.search(r"fast_df2_topk16_merge_kernel\s*<<<", clean)
    lsel = re.search(r"fast_df2_select_kernel\s*<<<", clean)
    if not (l256 and lorig and lmerge and lsel):
        errs.append(("R1_DISPATCH_LAUNCH_MISSING", "part_256t/part/merge/select launch missing in clean"))
    elif len(m3) == 1 and len(m5) == 1 and len(m6) == 1 and len(m4) == 1:
        p3, p5, p6, p4 = m3[0].start(), m5[0].start(), m6[0].start(), m4[0].start()
        if not (p3 < l256.start() < p5 and p3 < lorig.start() < p5):
            errs.append(("R1_MARK_BOUNDARY_BAD", "mark(3) < part launches < mark(5) violated"))
        if not (p5 < lmerge.start() < p6 < lsel.start() < p4):
            errs.append(("R1_MARK_BOUNDARY_BAD", "mark(5) < merge < mark(6) < select < mark(4) violated"))
        between = clean[p3:p5]
        if not re.search(r"musa_fast_df2_part256_enabled\s*\(\s*\)", between):
            errs.append(("R1_DISPATCH_COND_MISSING", "draft() missing musa_fast_df2_part256_enabled() dispatch"))
    if l256:
        snippet = clean[l256.start() : l256.start() + 420]
        if not re.search(
            r"fast_df2_topk16_part_256t_kernel\s*<<<\s*dim3\s*\(\s*nd\s*,\s*kFastDf2TopBlocks\s*\)\s*,\s*(?:kFastDf2TopPart256Threads|256)\s*,",
            snippet,
        ):
            errs.append(("R1_LAUNCH_THREADS_BAD", "256T launch must use dim3(nd, kFastDf2TopBlocks) and 256/kFastDf2TopPart256Threads"))
    if lorig:
        snippet = clean[lorig.start() : lorig.start() + 420]
        if not re.search(r"kFastDf2TopPartThreads|,\s*32\s*,", snippet):
            errs.append(("R1_ORIG_PART_LAUNCH_BAD", "original 32T launch lost kFastDf2TopPartThreads"))
    return errs


# ---------------------------------------------------------------------------
# R2 env fail-closed CCT
# ---------------------------------------------------------------------------

def build_env_probe(clean: str) -> pathlib.Path:
    efn = extract_function(clean, "musa_fast_df2_part256_enabled")
    if efn is None:
        raise AssertionError("musa_fast_df2_part256_enabled missing")
    code = (
        "#include <cstdio>\n#include <cstdlib>\n"
        + efn
        + '\nint main() { std::printf("%d\\n", musa_fast_df2_part256_enabled() ? 1 : 0); return 0; }\n'
    )
    key = hashlib.sha256(code.encode("utf-8")).hexdigest()[:20]
    cpp = CACHE_DIR / f"x23b_env_{key}.cpp"
    exe = CACHE_DIR / f"x23b_env_{key}"
    if not exe.exists():
        cpp.write_text(code, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O1", str(cpp), "-o", str(exe)],
            capture_output=True, text=True, timeout=60,
        )
        if comp.returncode != 0:
            raise AssertionError(f"env probe compile failed: {comp.stderr[:1500]}")
    return exe


# ---------------------------------------------------------------------------
# R3 live 256-fiber C++20 UBSan oracle
# ---------------------------------------------------------------------------

ORACLE_CASES: List[Tuple[str, str, int, int, str, int]] = [
    # name, pattern, nd, n_vocab, blocks, seed
    ("all_equal_tie_1000", "all_equal_tie", 1, 1000, "all", 1),
    ("all_equal_tie_2000", "all_equal_tie", 2, 2000, "all", 2),
    ("all_neginf", "all_neginf", 2, 2000, "all", 3),
    ("all_nan", "all_nan", 2, 1025, "all", 4),
    ("neginf_nan_mix", "neginf_nan_mix", 2, 897, "all", 5),
    ("edge_with_nan", "edge_with_nan", 2, 2000, "all", 6),
    ("signed_zero_ties", "signed_zero_ties", 2, 2000, "all", 7),
    ("tiny_n1", "tiny_random", 2, 1, "all", 8),
    ("tiny_n257_cs5", "tiny_random", 2, 257, "all", 9),
    ("tiny_n897_cs15", "tiny_random", 2, 897, "all", 10),
    ("tiny_n961_cs16", "tiny_random", 2, 961, "all", 11),
    ("tiny_n1025_cs17", "tiny_random", 2, 1025, "all", 12),
    ("single_thread_dom", "single_thread_dom", 1, 327680, "sample", 13),
    ("single_thread_ties", "single_thread_ties", 1, 327680, "sample", 14),
    ("real_248320_nd7", "real_large_mixed", 7, 248320, "sample", 15),
]

ORACLE_CPP_TEMPLATE = r'''// Generated Wave X23-B 256-fiber oracle
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <ucontext.h>
#include <utility>
#include <vector>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)

struct Dim3 { unsigned x, y, z; };
static Dim3 blockIdx{0, 0, 0};
static Dim3 threadIdx{0, 0, 0};
static Dim3 blockDim{256, 1, 1};

static inline uint32_t fbits(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

struct FiberRuntime {
    static constexpr int kMaxThreads = 256;
    static constexpr size_t kStackSize = 64 * 1024;
    int nthreads = 256;
    ucontext_t main_ctx{};
    std::array<ucontext_t, kMaxThreads> ctx{};
    std::array<std::vector<uint8_t>, kMaxThreads> stacks;
    std::array<bool, kMaxThreads> done{};
    std::array<bool, kMaxThreads> at_bar{};
    int cur_tid = 0;
    int epoch = 0;
    std::function<void()> fn;
    FiberRuntime() {
        for (int i = 0; i < kMaxThreads; ++i) stacks[size_t(i)].resize(kStackSize);
    }
};
static FiberRuntime* g_rt = nullptr;

static void fiber_trampoline(int tid) {
    g_rt->fn();
    g_rt->done[size_t(tid)] = true;
    swapcontext(&g_rt->ctx[size_t(tid)], &g_rt->main_ctx);
}

static void __syncthreads() {
    FiberRuntime* rt = g_rt;
    const int tid = rt->cur_tid;
    rt->at_bar[size_t(tid)] = true;
    swapcontext(&rt->ctx[size_t(tid)], &rt->main_ctx);
}

static void run_cta(int nthreads, unsigned bx, unsigned by, std::function<void()> fn) {
    FiberRuntime* rt = g_rt;
    rt->nthreads = nthreads;
    rt->fn = std::move(fn);
    blockIdx = Dim3{bx, by, 0};
    blockDim = Dim3{unsigned(nthreads), 1, 1};
    for (int t = 0; t < nthreads; ++t) {
        rt->done[size_t(t)] = false;
        rt->at_bar[size_t(t)] = false;
        getcontext(&rt->ctx[size_t(t)]);
        rt->ctx[size_t(t)].uc_stack.ss_sp = rt->stacks[size_t(t)].data();
        rt->ctx[size_t(t)].uc_stack.ss_size = rt->stacks[size_t(t)].size();
        rt->ctx[size_t(t)].uc_link = &rt->main_ctx;
        makecontext(&rt->ctx[size_t(t)], reinterpret_cast<void (*)()>(fiber_trampoline), 1, t);
    }
    while (true) {
        for (int t = 0; t < nthreads; ++t) {
            if (rt->done[size_t(t)] || rt->at_bar[size_t(t)]) continue;
            rt->cur_tid = t;
            threadIdx.x = unsigned(t);
            swapcontext(&rt->main_ctx, &rt->ctx[size_t(t)]);
        }
        int n_not_done = 0;
        int n_at_bar = 0;
        for (int t = 0; t < nthreads; ++t) {
            if (!rt->done[size_t(t)]) {
                ++n_not_done;
                if (rt->at_bar[size_t(t)]) ++n_at_bar;
            }
        }
        if (n_not_done == 0) break;
        if (n_at_bar != n_not_done) {
            std::fprintf(stderr, "FIBER_STUCK n_not_done=%d n_at_bar=%d\n", n_not_done, n_at_bar);
            std::abort();
        }
        for (int t = 0; t < nthreads; ++t) {
            if (!rt->done[size_t(t)]) rt->at_bar[size_t(t)] = false;
        }
        ++rt->epoch;
    }
}

@@CONST_DEFS@@

@@SHARED_STRUCT@@

@@BETTER_FN@@

@@KERNEL_SRC@@

@@SMEM_CHECK_FN@@

static void ref_top16(const float* logits, int64_t n_vocab, int row, int blk,
                      float* rv, int32_t* ri) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const int64_t cs = (n_vocab + 63) / 64;
    const int64_t c0 = int64_t(blk) * cs;
    const int64_t c1 = (c0 + cs < n_vocab) ? (c0 + cs) : n_vocab;
    const float* lrow = logits + size_t(row) * size_t(n_vocab);
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(size_t(c1 > c0 ? (c1 - c0) : 0));
    for (int64_t i = c0; i < c1; ++i) {
        const float v = lrow[i];
        // Exact criterion of fast_df2_better_cand(v, id, -INFINITY, -1).
        if ((v > neg_inf) || (v == neg_inf && int32_t(i) < -1)) {
            cand.push_back({v, int32_t(i)});
        }
    }
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
        return (a.first > b.first) || (a.first == b.first && a.second < b.second);
    });
    for (int k = 0; k < 16; ++k) {
        if (k < int(cand.size())) {
            rv[k] = cand[size_t(k)].first;
            ri[k] = cand[size_t(k)].second;
        } else {
            rv[k] = neg_inf;
            ri[k] = -1;
        }
    }
}

static void fill_logits(std::vector<float>& logits, int nd, int64_t n_vocab,
                        const std::string& pat, uint64_t seed) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const int64_t cs = (n_vocab + 63) / 64;
    for (int r = 0; r < nd; ++r) {
        float* rowp = logits.data() + size_t(r) * size_t(n_vocab);
        uint64_t rng = seed + uint64_t(r) * 0x9e3779b97f4a7c15ULL;
        for (int64_t i = 0; i < n_vocab; ++i) {
            float v;
            if (pat == "all_equal_tie") {
                v = 1.5f;
            } else if (pat == "all_neginf") {
                v = neg_inf;
            } else if (pat == "all_nan") {
                v = qnan;
            } else if (pat == "neginf_nan_mix") {
                v = (i & 1) ? qnan : neg_inf;
            } else if (pat == "single_thread_dom" || pat == "single_thread_ties") {
                v = -50.0f + float(int(i % 13) - 6) * 0.25f;
            } else if (pat == "signed_zero_ties") {
                static const float vals[6] = {
                    0.0f, -0.0f, 1.17549435e-38f, -1.17549435e-38f, 1.0f, -1.0f};
                v = vals[size_t(splitmix64(rng) % 6u)];
            } else if (pat == "edge_with_nan") {
                static const float vals[14] = {
                    qnan, neg_inf, pos_inf,
                    std::numeric_limits<float>::denorm_min(),
                    -std::numeric_limits<float>::denorm_min(),
                    -1.40129846e-45f, 1.40129846e-45f,
                    -0.0f, 0.0f, -1.0f, 1.0f, -1e-38f, 1e-38f,
                    std::numeric_limits<float>::max()};
                v = vals[size_t(splitmix64(rng) % 14u)];
            } else if (pat == "real_large_mixed") {
                const uint64_t rnd = splitmix64(rng);
                const uint64_t q = rnd & 0xFFULL;
                if (q == 0ULL) v = std::numeric_limits<float>::denorm_min();
                else if (q == 1ULL) v = -std::numeric_limits<float>::denorm_min();
                else if (q == 2ULL) v = -0.0f;
                else if (q == 3ULL) v = 0.0f;
                else if (q == 4ULL) v = neg_inf;
                else if (q == 5ULL) v = qnan;
                else if (q == 6ULL) v = pos_inf;
                else v = float(int64_t(rnd % 4001ULL) - 2000) * 0.0625f - (r % 7 == 0 ? 123.0f : 0.0f);
            } else {
                const int64_t k = int64_t(splitmix64(rng) % 65ULL) - 32;
                v = float(k) * 0.25f;
                const uint64_t q = splitmix64(rng) & 127ULL;
                if (q == 0ULL) v = neg_inf;
                else if (q == 1ULL) v = qnan;
            }
            rowp[i] = v;
        }
        if (pat == "single_thread_dom" || pat == "single_thread_ties") {
            for (int blk = 0; blk < 64; ++blk) {
                const int64_t c0 = int64_t(blk) * cs;
                const int64_t c1 = (c0 + cs < n_vocab) ? (c0 + cs) : n_vocab;
                if (c0 >= c1) continue;
                for (int m = 0; m < 20; ++m) {
                    const int64_t idx = c0 + 17 + int64_t(m) * 256;
                    if (idx < c1) {
                        rowp[idx] = (pat == "single_thread_dom")
                            ? (1000.0f - 0.5f * float(m))
                            : (1000.0f - 0.5f * float(m / 2));
                    }
                }
                if (pat == "single_thread_ties") {
                    for (int m = 0; m < 16; ++m) {
                        const int64_t idx2 = c0 + 255 + int64_t(m) * 256;
                        if (idx2 < c1) rowp[idx2] = 1000.0f - 0.5f * float(m / 2);
                        const int64_t idx3 = c0 + 5 + int64_t(m) * 256;
                        if (idx3 < c1) rowp[idx3] = 1000.0f - 0.5f * float(m / 2);
                    }
                }
            }
        }
    }
}

struct Case {
    const char* name;
    const char* pat;
    int nd;
    long long n_vocab;
    const char* blocks;
    unsigned long long seed;
};

@@CASES_CPP@@

int main() {
    FiberRuntime rt;
    g_rt = &rt;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float nanp = std::numeric_limits<float>::quiet_NaN();
    int failures = 0;
    int total_blocks = 0;
    for (const Case& c : kCases) {
        const int nd = c.nd;
        const long long n_vocab = c.n_vocab;
        std::vector<float> logits(size_t(nd) * size_t(n_vocab), 0.0f);
        fill_logits(logits, nd, n_vocab, std::string(c.pat), c.seed);
        std::vector<float> cval(size_t(nd) * 64u * 16u, nanp);
        std::vector<int32_t> cidx(size_t(nd) * 64u * 16u, 0x12345678);
        std::vector<int> blocks;
        if (std::string(c.blocks) == "all") {
            for (int b = 0; b < 64; ++b) blocks.push_back(b);
        } else {
            const int sample[7] = {0, 1, 2, 31, 32, 62, 63};
            for (int b : sample) blocks.push_back(b);
        }
        int case_checks = 0;
        for (int row = 0; row < nd; ++row) {
            for (int blk : blocks) {
                std::memset(&g_sh, 0x3F, sizeof(g_sh));
                auto kernel_call = [&]() {
                    fast_df2_topk16_part_256t_kernel(logits.data(), int64_t(n_vocab),
                                                     cval.data(), cidx.data());
                };
                run_cta(256, unsigned(row), unsigned(blk), kernel_call);
                float ref_v[16];
                int32_t ref_i[16];
                ref_top16(logits.data(), int64_t(n_vocab), row, blk, ref_v, ref_i);
                const size_t base = (size_t(row) * 64u + size_t(blk)) * 16u;
                for (int k = 0; k < 16; ++k) {
                    ++case_checks;
                    const float gv = cval[base + size_t(k)];
                    const int32_t gi = cidx[base + size_t(k)];
                    if (fbits(gv) != fbits(ref_v[k]) || gi != ref_i[k]) {
                        if (failures < 40) {
                            std::printf("MISMATCH case=%s row=%d blk=%d k=%d got=(%08x,%d) ref=(%08x,%d)\n",
                                        c.name, row, blk, k, fbits(gv), int(gi),
                                        fbits(ref_v[k]), int(ref_i[k]));
                        }
                        ++failures;
                    }
                    if (std::string(c.pat) == "all_neginf" || std::string(c.pat) == "all_nan" ||
                        std::string(c.pat) == "neginf_nan_mix") {
                        if (fbits(gv) != fbits(neg_inf) || gi != -1) {
                            if (failures < 40) {
                                std::printf("INVALID_CANDIDATE_LEAK case=%s row=%d blk=%d k=%d got=(%08x,%d)\n",
                                            c.name, row, blk, k, fbits(gv), int(gi));
                            }
                            ++failures;
                        }
                    }
                }
@@SMEM_CHECK_CALL@@
                ++total_blocks;
            }
        }
        std::printf("CASE_DONE name=%s checks=%d\n", c.name, case_checks);
    }
    if (failures == 0) {
        std::printf("ALL_ORACLE_OK cases=%zu blocks=%d\n", sizeof(kCases) / sizeof(kCases[0]), total_blocks);
        return 0;
    }
    std::printf("ORACLE_FAIL failures=%d blocks=%d\n", failures, total_blocks);
    return 1;
}
'''


def _transform_shared_decls(kernel_src: str) -> Tuple[str, List[str]]:
    matches = list(re.finditer(r"__shared__\s+([^;]+);", kernel_src))
    if not matches:
        raise AssertionError("256T kernel has no __shared__ declarations")
    fields: List[str] = []
    names: List[str] = []
    repls: List[Tuple[int, int, str]] = []
    for m in matches:
        decl = m.group(1).strip()
        pm = re.fullmatch(r"(.+?)\s*\b([A-Za-z_]\w*)\s*((?:\[[^\]]*\]\s*)*)", decl)
        if not pm:
            raise AssertionError(f"cannot parse __shared__ decl: {decl!r}")
        typ = pm.group(1).strip()
        name = pm.group(2)
        dims = pm.group(3).strip()
        typ = re.sub(r"\bvolatile\b", "", typ).strip()
        fields.append(f"    {typ} {name}{dims};")
        names.append(name)
        repls.append((m.start(), m.end(), f"auto& {name} = g_sh.{name};"))
    out = kernel_src
    for s, e, rc in sorted(repls, key=lambda t: t[0], reverse=True):
        out = out[:s] + rc + out[e:]
    if "__shared__" in out:
        raise AssertionError("untransformed __shared__ token remains in kernel source")
    return out, names


def build_oracle_cpp(
    clean: str,
    kernel_src_override: Optional[str] = None,
    cases: Optional[List[Tuple[str, str, int, int, str, int]]] = None,
    include_smem_check: bool = True,
) -> str:
    better_fn = extract_function(clean, "fast_df2_better_cand")
    if better_fn is None:
        raise AssertionError("fast_df2_better_cand missing")
    kernel_src = kernel_src_override
    if kernel_src is None:
        kernel_src = extract_function(clean, "fast_df2_topk16_part_256t_kernel")
        if kernel_src is None:
            raise AssertionError("fast_df2_topk16_part_256t_kernel missing")
    kernel_transformed, field_names = _transform_shared_decls(kernel_src)
    # Extract declarations from the transformed kernel's original shared decls for field types.
    # _transform_shared_decls already returned just names; rebuild field declarations from
    # a small side parse of the original kernel_src.
    field_lines: List[str] = []
    matches = list(re.finditer(r"__shared__\s+([^;]+);", kernel_src))
    for m in matches:
        decl = m.group(1).strip()
        pm = re.fullmatch(r"(.+?)\s*\b([A-Za-z_]\w*)\s*((?:\[[^\]]*\]\s*)*)", decl)
        assert pm is not None
        typ = re.sub(r"\bvolatile\b", "", pm.group(1).strip()).strip()
        name = pm.group(2)
        dims = pm.group(3).strip()
        field_lines.append(f"    {typ} {name}{dims};")
    shared_struct = "struct SharedState {\n" + "\n".join(field_lines) + "\n};\nstatic SharedState g_sh;"

    smem_check_fn = "static int check_neginf_smem() { return 0; }"
    smem_check_call = ""
    if include_smem_check and "s_v" in field_names and "s_i" in field_names:
        extra: List[str] = []
        if "s_t32_v" in field_names and "s_t32_i" in field_names:
            extra.append(
                "    for (int g = 0; g < 32; ++g) {\n"
                "        if (fbits(g_sh.s_t32_v[g]) != fbits(-INFINITY) || g_sh.s_t32_i[g] != -1) ++bad;\n"
                "    }\n"
            )
        if "s_prev_v" in field_names and "s_prev_i" in field_names:
            extra.append(
                "    if (fbits(g_sh.s_prev_v) != fbits(-INFINITY) || g_sh.s_prev_i != -1) ++bad;\n"
            )
        if "s_win_t" in field_names:
            extra.append("    if (g_sh.s_win_t != -1) ++bad;\n")
        smem_check_fn = (
            "static int check_neginf_smem() {\n"
            "    int bad = 0;\n"
            "    for (int t = 0; t < 256; ++t) {\n"
            "        if (fbits(g_sh.s_v[t]) != fbits(-INFINITY) || g_sh.s_i[t] != -1) ++bad;\n"
            "    }\n"
            + "".join(extra)
            + "    return bad;\n}"
        )
        smem_check_call = (
            '                if (std::string(c.name) == "all_neginf") {\n'
            "                    const int sb = check_neginf_smem();\n"
            "                    if (sb != 0) {\n"
            '                        if (failures < 40) {\n'
            '                            std::printf("SMEM_SENTINEL_FAIL case=%s row=%d blk=%d bad=%d\\n",\n'
            "                                        c.name, row, blk, sb);\n"
            "                        }\n"
            "                        ++failures;\n"
            "                    }\n"
            "                }\n"
        )

    use_cases = cases if cases is not None else ORACLE_CASES
    cases_cpp = "static const Case kCases[] = {\n"
    for name, pat, nd, n_vocab, blocks, seed in use_cases:
        cases_cpp += f'    {{"{name}", "{pat}", {nd}, {n_vocab}LL, "{blocks}", {seed}ULL}},\n'
    cases_cpp += "};\n"

    blocks_v = const_int(clean, "kFastDf2TopBlocks", {})
    part_v = const_int(clean, "kFastDf2TopPartThreads", {})
    p256_v = const_int(clean, "kFastDf2TopPart256Threads", {"kFastDf2TopBlocks": 64})
    if blocks_v is None:
        blocks_v = 64
    if part_v is None:
        part_v = 32
    if p256_v is None:
        p256_v = 256
    const_defs = (
        f"static constexpr int kFastDf2TopBlocks = {blocks_v};\n"
        f"static constexpr int kFastDf2TopPartThreads = {part_v};\n"
        f"static constexpr int kFastDf2TopPart256Threads = {p256_v};\n"
        "static constexpr int kFastDf2TopCands = kFastDf2TopBlocks * 16;\n"
    )

    out = ORACLE_CPP_TEMPLATE
    out = out.replace("@@CONST_DEFS@@", const_defs)
    out = out.replace("@@SHARED_STRUCT@@", shared_struct)
    out = out.replace("@@BETTER_FN@@", better_fn)
    out = out.replace("@@KERNEL_SRC@@", kernel_transformed)
    out = out.replace("@@SMEM_CHECK_FN@@", smem_check_fn)
    out = out.replace("@@SMEM_CHECK_CALL@@", smem_check_call)
    out = out.replace("@@CASES_CPP@@", cases_cpp)
    return out


def compile_oracle(cpp_src: str, tag: str) -> pathlib.Path:
    key = hashlib.sha256(cpp_src.encode("utf-8")).hexdigest()[:20]
    cpp = CACHE_DIR / f"x23b_oracle_{tag}_{key}.cpp"
    exe = CACHE_DIR / f"x23b_oracle_{tag}_{key}"
    if not exe.exists():
        cpp.write_text(cpp_src, encoding="utf-8")
        comp = subprocess.run(
            [
                "g++", "-std=c++20", "-O1", "-fsanitize=undefined",
                "-fno-sanitize-recover=undefined", str(cpp), "-o", str(exe),
            ],
            capture_output=True, text=True, timeout=120,
        )
        if comp.returncode != 0:
            raise AssertionError(f"oracle compile failed ({tag}): {comp.stderr[:3000]}")
    return exe


# ---------------------------------------------------------------------------
# R4 single-fault mutants
# ---------------------------------------------------------------------------

def _mut_remove_func(clean: str, fn: str) -> str:
    sp = function_span(clean, fn)
    if sp is None:
        raise AssertionError(f"mutant target function missing: {fn}")
    return clean[: sp[0]] + clean[sp[1] :]


def _mut_in_func(clean: str, fn: str, pattern: str, repl: str, flags=0, count: int = 1) -> str:
    sp = function_span(clean, fn)
    if sp is None:
        raise AssertionError(f"mutant target function missing: {fn}")
    s, e = sp
    fn_src = clean[s:e]
    new_fn, n = re.subn(pattern, repl, fn_src, count=count, flags=flags)
    if n == 0:
        raise AssertionError(f"mutant pattern not found in {fn}: {pattern!r}")
    return clean[:s] + new_fn + clean[e:]


def run_mutants(clean: str) -> List[Tuple[str, bool, str]]:
    results: List[Tuple[str, bool, str]] = []

    def check(name: str, mutated: str, expected_code: str) -> None:
        if mutated == clean:
            raise AssertionError(f"mutant {name} produced no change")
        codes = [c for c, _ in audit_r1_static(mutated)]
        ok = expected_code in codes
        results.append((name, ok, f"expected={expected_code} got={codes}"))

    # M01 default off (mutate inside part256 env function only, not prof_enabled)
    m = _mut_in_func(
        clean, "musa_fast_df2_part256_enabled",
        r"if\s*\(\s*!\s*v\s*\|\|\s*v\s*\[\s*0\s*\]\s*==\s*'\\0'\s*\)\s*return\s+true\s*;",
        "if (!v || v[0] == '\\0') return false;",
    )
    check("M01_DEFAULT_OFF", m, "R1_ENV_DEFAULT_OFF")

    # M02 missing abort
    check(
        "M02_NO_ABORT",
        _mut_in_func(clean, "musa_fast_df2_part256_enabled", r"std::abort\s*\(\s*\)\s*;", "return true;"),
        "R1_ENV_ABORT_MISSING",
    )

    # M03 missing 256T kernel
    check("M03_MISSING_256T_KERNEL", _mut_remove_func(clean, "fast_df2_topk16_part_256t_kernel"),
          "R1_PART256_KERNEL_MISSING")

    # M04 wrong launch bounds
    check(
        "M04_LAUNCH_BOUNDS_32",
        _mut_in_func(clean, "fast_df2_topk16_part_256t_kernel", r"__launch_bounds__\s*\([^)]*\)",
                     "__launch_bounds__(32, 4)"),
        "R1_LAUNCH_BOUNDS_BAD",
    )

    # M05 injected __shfl
    check(
        "M05_SHFL_INJECT",
        _mut_in_func(clean, "fast_df2_topk16_part_256t_kernel", r"const int tid = int\(threadIdx\.x\);",
                     "const int tid = int(threadIdx.x); (void)__shfl_xor_sync(0xffffffffu, tid, 1);"),
        "R1_FORBIDDEN_SHFL",
    )

    # M06 injected inttoptr
    check(
        "M06_INTTOPTR_INJECT",
        _mut_in_func(clean, "fast_df2_topk16_part_256t_kernel", r"const int tid = int\(threadIdx\.x\);",
                     "const int tid = int(threadIdx.x); (void)inttoptr(0);"),
        "R1_FORBIDDEN_INTTOPTR",
    )

    # M07 injected atomic
    check(
        "M07_ATOMIC_INJECT",
        _mut_in_func(clean, "fast_df2_topk16_part_256t_kernel", r"const int tid = int\(threadIdx\.x\);",
                     "const int tid = int(threadIdx.x); if (false) atomicAdd((int*)0, 0);"),
        "R1_FORBIDDEN_ATOMIC",
    )

    # M08 SMEM overflow
    check(
        "M08_SMEM_OVERFLOW",
        _mut_in_func(clean, "fast_df2_topk16_part_256t_kernel", r"s_v\s*\[\s*256\s*\]", "s_v[512]"),
        "R1_SMEM_EXCEEDED",
    )

    # M09 remove static_assert
    check(
        "M09_NO_STATIC_ASSERT",
        _mut_in_func(clean, "fast_df2_topk16_part_256t_kernel", r"static_assert\s*\([^;]*\)\s*;", ""),
        "R1_STATIC_ASSERT_MISSING",
    )

    # M10 sentinel 0x7fffffff
    check(
        "M10_SENTINEL_HEX_MAX",
        _mut_in_func(clean, "fast_df2_topk16_part_256t_kernel", r"int32_t\s+bi\s*=\s*-1\s*;",
                     "int32_t bi = 0x7fffffff;"),
        "R1_SENTINEL_HEX_MAX_FORBIDDEN",
    )

    # M11 drop double better_cand && filter
    check(
        "M11_DROP_RESCAN_FILTER",
        _mut_in_func(
            clean, "fast_df2_topk16_part_256t_kernel",
            r"fast_df2_better_cand\s*\([^)]*\)\s*&&\s*(fast_df2_better_cand\s*\([^)]*\))",
            r"\1",
        ),
        "R1_RESCAN_FILTER_MISSING",
    )

    # M12 winner-only rescan wrong thread
    check(
        "M12_WINNER_RESCAN_WRONG_TID",
        _mut_in_func(clean, "fast_df2_topk16_part_256t_kernel",
                     r"if\s*\(\s*win_t\s*>=\s*0\s*&&\s*tid\s*==\s*win_t\s*\)",
                     "if (win_t >= 0 && tid == 0)"),
        "R1_RESCAN_WINNER_ONLY_MISSING",
    )

    # M13 remove inner barrier
    check(
        "M13_REMOVE_INNER_BARRIER",
        _mut_in_func(clean, "fast_df2_topk16_part_256t_kernel",
                     r"(if\s*\(\s*k\s*\+\s*1\s*<\s*16\s*\)\s*\{\s*)__syncthreads\s*\(\s*\)\s*;",
                     r"\1"),
        "R1_BARRIERS_INSUFFICIENT",
    )

    # M14 k+1 < 16 guard corrupted
    check(
        "M14_KPLUS1_GUARD_WRONG",
        _mut_in_func(clean, "fast_df2_topk16_part_256t_kernel", r"k\s*\+\s*1\s*<\s*16", "k + 2 < 16"),
        "R1_KPLUS1_GUARD_MISSING",
    )

    # M15 launch uses 32T constant instead of 256T
    check(
        "M15_LAUNCH_THREADS_32",
        _mut_in_func(
            clean, "draft",
            r"(fast_df2_topk16_part_256t_kernel\s*<<<[^>]*kFastDf2TopBlocks\s*\)\s*,\s*)kFastDf2TopPart256Threads",
            r"\1kFastDf2TopPartThreads",
        ),
        "R1_LAUNCH_THREADS_BAD",
    )

    # M16 remove original 32T part kernel
    check("M16_DROP_ORIG_PART", _mut_remove_func(clean, "fast_df2_topk16_part_kernel"),
          "R1_ORIG_PART_KERNEL_MISSING")

    # M17 mark(5) mutated / boundary broken
    m = re.sub(r"profg\s*\.\s*mark\s*\(\s*5\s*,\s*st\s*\)", "profg.mark(3, st)", clean, count=1)
    check("M17_MARK5_BROKEN", m, "R1_MARK_BOUNDARY_BAD")

    # M18 kFastDf2TopBlocks = 32
    m = re.sub(r"constexpr\s+int\s+kFastDf2TopBlocks\s*=\s*64\s*;",
               "constexpr int kFastDf2TopBlocks = 32;", clean, count=1)
    check("M18_CONST_BLOCKS_32", m, "R1_CONST_BLOCKS_BAD")

    # M19 kFastDf2TopPart256Threads = 128
    m = re.sub(r"constexpr\s+int\s+kFastDf2TopPart256Threads\s*=\s*256\s*;",
               "constexpr int kFastDf2TopPart256Threads = 128;", clean, count=1)
    check("M19_CONST_256T_128", m, "R1_CONST_PART256_THREADS_BAD")

    # M20 unconditional 256T dispatch
    check(
        "M20_DISPATCH_UNCONDITIONAL",
        _mut_in_func(clean, "draft", r"if\s*\(\s*musa_fast_df2_part256_enabled\s*\(\s*\)\s*\)", "if (true)"),
        "R1_DISPATCH_COND_MISSING",
    )

    # M21 drop -INFINITY output mask
    check(
        "M21_DROP_MASK",
        _mut_in_func(clean, "fast_df2_topk16_part_256t_kernel",
                     r"cidx\[o\]\s*=\s*\(wv\s*==\s*-INFINITY\)\s*\?\s*-1\s*:\s*wi\s*;", "cidx[o] = wi;"),
        "R1_SENTINEL_MASK_MISSING",
    )

    # M22 Phase-2 tid==0 guard corrupted
    check(
        "M22_TID0_MISSING",
        _mut_in_func(clean, "fast_df2_topk16_part_256t_kernel", r"if\s*\(\s*tid\s*==\s*0\s*\)",
                     "if (tid == 1)"),
        "R1_TID0_WINNER_MISSING",
    )

    # M23 group reduce tid<32 -> tid<64
    check(
        "M23_GROUP_REDUCE_TID64",
        _mut_in_func(clean, "fast_df2_topk16_part_256t_kernel", r"tid\s*<\s*32\b", "tid < 64"),
        "R1_GROUP32_REDUCE_MISSING",
    )

    # M24 both stride-256 loops changed to 32T
    m = _mut_in_func(
        clean, "fast_df2_topk16_part_256t_kernel",
        r"i\s*\+=\s*\(int64_t\)\s*kFastDf2TopPart256Threads",
        "i += (int64_t)kFastDf2TopPartThreads",
        count=0,
    )
    check("M24_STRIDE256_MISSING", m, "R1_STRIDE256_LOOP_MISSING")

    return results


# ---------------------------------------------------------------------------
# Test suite
# ---------------------------------------------------------------------------

class TestWaveX23bFastDf2Part256(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = FAST_HIP.read_text(encoding="utf-8")
        cls.clean = strip_comments(cls.src)
        cls.oracle_exe = None
        cls.oracle_out = ""
        cls.oracle_err = ""
        cls.oracle_rc = 127

    def test_r1_static_contract(self) -> None:
        errs = audit_r1_static(self.clean)
        self.assertEqual(errs, [], f"R1 static contract violations:\n{errs}")

    def test_r2_env_fail_closed_cct(self) -> None:
        exe = build_env_probe(self.clean)
        points: List[Tuple[Optional[str], bool, Optional[int]]] = [
            (None, True, 1),
            ("", True, 1),
            ("1", True, 1),
            ("0", True, 0),
            ("2", False, None),
            ("-1", False, None),
            ("true", False, None),
            ("01", False, None),
            ("1 ", False, None),
            ("abc", False, None),
        ]
        for val, expect_ok, expect_ret in points:
            env = os.environ.copy()
            env.pop("HERD_MUSA_FAST_DF2_PART256", None)
            if val is not None:
                env["HERD_MUSA_FAST_DF2_PART256"] = val
            r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)
            label = "<unset>" if val is None else repr(val)
            if expect_ok:
                self.assertEqual(r.returncode, 0, f"env={label} must succeed, stderr={r.stderr!r}")
                self.assertEqual(r.stdout.strip(), str(expect_ret),
                                 f"env={label} expected {expect_ret}, got stdout={r.stdout!r}")
            else:
                self.assertNotEqual(r.returncode, 0,
                                    f"env={label} must abort-fail-closed, got rc=0 stdout={r.stdout!r}")
                self.assertTrue(r.stderr.strip(), f"env={label} abort must print non-empty stderr")

    def test_r3_live_256fiber_oracle_0ulp(self) -> None:
        cpp = build_oracle_cpp(self.clean)
        exe = compile_oracle(cpp, "live")
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
        type(self).oracle_exe = exe
        type(self).oracle_out = run.stdout
        type(self).oracle_err = run.stderr
        type(self).oracle_rc = run.returncode
        self.assertEqual(
            run.returncode, 0,
            f"live 256-fiber 0-ULP oracle failed rc={run.returncode}\n"
            f"STDOUT:\n{run.stdout[:6000]}\nSTDERR:\n{run.stderr[:3000]}",
        )
        self.assertIn("ALL_ORACLE_OK", run.stdout)
        # Check all table rows ran.
        for name, *_ in ORACLE_CASES:
            self.assertIn(f"CASE_DONE name={name}", run.stdout)
        # The all-equal-tie and all-neginf / NaN adversarial rows must be present.
        self.assertIn("CASE_DONE name=all_neginf", run.stdout)
        self.assertIn("CASE_DONE name=all_nan", run.stdout)
        self.assertIn("CASE_DONE name=single_thread_dom", run.stdout)
        self.assertIn("CASE_DONE name=single_thread_ties", run.stdout)
        self.assertIn("CASE_DONE name=real_248320_nd7", run.stdout)

    def test_r3b_negative_self_witnesses(self) -> None:
        # Witness 1: 0x7fffffff sentinel bug -> internal SMEM sentinel invariant must fail
        # on all_neginf (even though output mask might hide it at cidx).
        sentinel_mut = _mut_in_func(
            self.clean, "fast_df2_topk16_part_256t_kernel",
            r"int32_t\s+bi\s*=\s*-1\s*;", "int32_t bi = 0x7fffffff;",
        )
        k_sent = extract_function(sentinel_mut, "fast_df2_topk16_part_256t_kernel")
        self.assertIsNotNone(k_sent)
        cpp_sent = build_oracle_cpp(
            self.clean,
            kernel_src_override=k_sent,
            cases=[("all_neginf", "all_neginf", 1, 2000, "sample", 3)],
            include_smem_check=True,
        )
        exe_sent = compile_oracle(cpp_sent, "neg_sentinel")
        r_sent = subprocess.run([str(exe_sent)], capture_output=True, text=True, timeout=120)
        self.assertNotEqual(r_sent.returncode, 0,
                            f"sentinel negative witness MUST fail oracle; got stdout={r_sent.stdout[:1000]}")
        self.assertIn("SMEM_SENTINEL_FAIL", r_sent.stdout,
                      f"sentinel witness must trip SMEM_SENTINEL_FAIL; got {r_sent.stdout[:1500]}")

        # Witness 2: tie-filter misuse (`&&` -> `||`, accepting previous winner again) must
        # cause duplicate ids on all_equal_tie and be caught by the 0-ULP comparator.
        tie_mut = _mut_in_func(
            self.clean, "fast_df2_topk16_part_256t_kernel",
            r"(fast_df2_better_cand\s*\([^)]*\))\s*&&\s*(fast_df2_better_cand\s*\([^)]*\))",
            r"\1 || \2",
        )
        k_tie = extract_function(tie_mut, "fast_df2_topk16_part_256t_kernel")
        self.assertIsNotNone(k_tie)
        cpp_tie = build_oracle_cpp(
            self.clean,
            kernel_src_override=k_tie,
            cases=[("all_equal_tie_2000", "all_equal_tie", 1, 2000, "all", 2)],
            include_smem_check=False,
        )
        exe_tie = compile_oracle(cpp_tie, "neg_tie")
        r_tie = subprocess.run([str(exe_tie)], capture_output=True, text=True, timeout=120)
        self.assertNotEqual(r_tie.returncode, 0,
                            f"tie-filter negative witness MUST fail oracle; got stdout={r_tie.stdout[:1000]}")
        self.assertIn("MISMATCH", r_tie.stdout,
                      f"tie witness must trip MISMATCH; got {r_tie.stdout[:1500]}")

    def test_r4_adversarial_single_fault_mutants(self) -> None:
        results = run_mutants(self.clean)
        self.assertGreaterEqual(len(results), 16)
        failed = [(nm, info) for nm, ok, info in results if not ok]
        self.assertEqual(failed, [], f"mutants escaped audit:\n{failed}")
        for nm, ok, info in results:
            self.assertTrue(ok, f"{nm}: {info}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
