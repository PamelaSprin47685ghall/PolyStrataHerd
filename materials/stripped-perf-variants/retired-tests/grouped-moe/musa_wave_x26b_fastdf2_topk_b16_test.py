#!/usr/bin/env python3
"""Wave X26-B Independent Adversarial QA Suite: FastDF2 16-block 256T 4-Cluster Top-16.

Ordered Requirement List (N = 4):
  R1_STATIC_AND_DRAFT_CONTRACT
  R2_ENV_FAIL_CLOSED_CCT
  R3_LIVE_256_FIBER_0ULP_ORACLE_AND_NEG_WITNESS
  R4_SINGLE_FAULT_MUTANTS

Constrained Combinatorial Testing coverage (2^N = 16 subsets; physically meaningful):
  - R1 alone: preserved constants (64/32/256/1024) and original kernels (32T part, 256T part,
    merge, select) untouched; new constants kFastDf2TopB16Blocks=16, kFastDf2TopB16Cands=256;
    fail-closed env musa_fast_df2_topk_b16_enabled (HERD_MUSA_FAST_DF2_TOPK_B16);
    new part_b16 & merge_b16 kernels: __launch_bounds__(256,4), 0 __shfl*, 0 atomic*, 0 inttoptr,
    0 thread-local arrays, static_assert + g++-measured raw SMEM <= 2560 B, -INFINITY/-1 sentinels
    (no 0x7fffffff), part writes cval/cidx using kFastDf2TopB16Blocks, merge uses
    kFastDf2TopB16Cands, k=0..15 loop, <=4 textual __syncthreads() (>=2 in loop), mask
    -INFINITY -> tok=0; draft() mark(3) < part_b16/old part < mark(5) < merge_b16/old merge <
    mark(6) < select < mark(4), consistent single-boolean gating of part_b16 & merge_b16,
    exact grid dim3(nd, kFastDf2TopB16Blocks) / nd x 256.
  - R2 alone: 10-point fail-closed CCT (unset, "", "1" -> true; "0" -> false; six malformed
    values -> non-zero exit + non-empty stderr).
  - R3 alone: C++20 UBSan 256-fiber end-to-end oracle extracting LIVE part_b16 + merge_b16 +
    fast_df2_better_cand and running part_b16 over all 16 blocks then merge_b16 per row,
    compared bit-exactly (fbits) + token-exact against an independent strict-total-order
    reference. Table rows target:
      * single-thread Top-16 dominance (16 elements in blk 0 tid 0 -> scalar Top-2 cache then
        14 global rescans; plus 4-element dominance -> exhausted rescan returning -INF/-1);
      * single-thread tie dominance & cross-thread interleaved ties (+0.0f/-0.0f sign preservation,
        equal-value larger-id ordering);
      * misaligned logits pointers (offset +1/+2/+3 floats) and odd vocab boundaries where
        c0/c1 are not 4-aligned, plus aligned offset +4;
      * all NaN, all -INFINITY, NaN/-INF/+INF/finite mixes, negative finite (-1e30f) ties;
      * tiny vocab {1, 2, 15, 16, 17, 63, 257, 1025} (empty tail blocks c0 >= c1);
      * real shape nd=7 x 248320 (full blocks + merge for rows 0 and 6; sampled blocks 0,7,15
        for remaining rows).
    Poisoned SMEM (0x3F fill) before every CTA catches uninitialized shared reads.
    Negative witness: corrupted output token / value must be caught by the same comparator.
  - R4: >=24 single-fault mutants on a clean fixture, each killed by its exact rule ID.

Pure CPU (static contract audit + g++ -std=c++20 UBSan 256-fiber oracle).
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

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x26b_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

_SMEM_CACHE: Dict[str, int] = {}
_CPP_CACHE: Dict[str, pathlib.Path] = {}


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


def compact(s: str) -> str:
    return re.sub(r"\s+", "", s)


def extract_kernel(clean: str, name: str) -> Optional[str]:
    pat = re.compile(r"__global__[^;{}]*?\b" + re.escape(name) + r"\s*\(", re.S)
    for m in pat.finditer(clean):
        op = clean.find("(", m.end() - 1)
        if op < 0:
            continue
        cp = find_matching(clean, op, "(", ")")
        if cp < 0:
            continue
        ob = clean.find("{", cp + 1)
        if ob < 0:
            continue
        cb = find_matching(clean, ob, "{", "}")
        if cb > ob:
            return clean[m.start():cb + 1]
    return None


def extract_function(clean: str, name: str) -> Optional[str]:
    """Extract a plain/non-template function definition starting at its return type line."""
    pat = re.compile(r"(?:static\s+)?(?:inline\s+)?bool\s+(?:" + re.escape(name) + r")\s*\(", re.S)
    m = pat.search(clean)
    if not m:
        # fallback: tolerate __device__ __forceinline__ bool name(
        pat2 = re.compile(r"(?:__device__\s+)?(?:__forceinline__\s+)?(?:static\s+)?(?:inline\s+)?bool\s+"
                          + re.escape(name) + r"\s*\(", re.S)
        m = pat2.search(clean)
        if not m:
            return None
    op = clean.find("(", m.end() - 1)
    if op < 0:
        return None
    cp = find_matching(clean, op, "(", ")")
    if cp < 0:
        return None
    j = cp + 1
    while j < len(clean) and clean[j].isspace():
        j += 1
    # skip noexcept / const qualifiers
    for qual in ("noexcept", "const"):
        if clean.startswith(qual, j):
            j += len(qual)
            while j < len(clean) and clean[j].isspace():
                j += 1
    if j >= len(clean) or clean[j] != "{":
        return None
    cb = find_matching(clean, j, "{", "}")
    if cb < 0:
        return None
    return clean[m.start():cb + 1]


def extract_draft(clean: str) -> Optional[str]:
    for pat in (r"MusaFastDflash2\s*::\s*draft\s*\(", r"\bdraft_fixture\s*\("):
        m = re.search(pat, clean)
        if not m:
            continue
        op = clean.find("(", m.end() - 1)
        cp = find_matching(clean, op, "(", ")")
        if cp < 0:
            continue
        j = cp + 1
        while j < len(clean) and clean[j].isspace():
            j += 1
        if j < len(clean) and clean[j] == "{":
            cb = find_matching(clean, j, "{", "}")
            if cb > j:
                # include return-type prefix line if available (not needed for audit)
                return clean[m.start():cb + 1]
    return None


def parse_param_names(fn_text: str, name: str) -> Optional[List[str]]:
    m = re.search(r"\b" + re.escape(name) + r"\s*\(", fn_text)
    if not m:
        return None
    op = fn_text.find("(", m.end() - 1)
    cp = find_matching(fn_text, op, "(", ")")
    if cp < 0:
        return None
    plist = fn_text[op + 1:cp].strip()
    if not plist or plist == "void":
        return []
    parts: List[str] = []
    depth = 0
    cur: List[str] = []
    for ch in plist:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    names: List[str] = []
    for p in parts:
        mm = re.search(r"([A-Za-z_]\w*)\s*$", p)
        if not mm:
            return None
        names.append(mm.group(1))
    return names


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
# SMEM measurement (g++ sizeof probe)
# ---------------------------------------------------------------------------

def _split_shared_decls(decl_body: str) -> List[Tuple[str, str, str]]:
    """Parse `__shared__ ...;` payload into (type, name, dims) tuples."""
    parts = [p.strip() for p in decl_body.split(",")]
    out: List[Tuple[str, str, str]] = []
    base_type = ""
    for idx, p in enumerate(parts):
        if idx == 0:
            pm = re.fullmatch(r"(.+?)\s*\b([A-Za-z_]\w*)\s*((?:\[[^\]]*\]\s*)*)", p)
            if not pm:
                raise RuntimeError(f"cannot parse shared decl: {p!r}")
            base_type = re.sub(r"\bvolatile\b", "", pm.group(1).strip()).strip()
            name = pm.group(2)
            dims = pm.group(3).strip()
        else:
            pm = re.fullmatch(r"([A-Za-z_]\w*)\s*((?:\[[^\]]*\]\s*)*)", p)
            if not pm:
                raise RuntimeError(f"cannot parse shared decl part: {p!r}")
            name = pm.group(1)
            dims = pm.group(2).strip()
        out.append((base_type, name, dims))
    return out


def measure_smem_from_kernel(kernel_src: str) -> int:
    decls = re.findall(r"__shared__\s+([^;]+);", kernel_src)
    if not decls:
        raise RuntimeError("no __shared__ declarations found")
    body: List[str] = []
    names: List[str] = []
    for d in decls:
        for typ, name, dims in _split_shared_decls(d):
            names.append(name)
            body.append(f"    {typ} {name}{dims};")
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
    cpp = CACHE_DIR / f"x26b_smem_{key}.cpp"
    exe = CACHE_DIR / f"x26b_smem_{key}"
    if not exe.exists():
        cpp.write_text(code, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O0", str(cpp), "-o", str(exe)],
            capture_output=True, text=True, timeout=60,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"smem probe compile failed: {comp.stderr[:800]}")
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    m = re.search(r"SMEM=(\d+)", run.stdout)
    if run.returncode != 0 or not m:
        raise RuntimeError(f"smem probe run failed rc={run.returncode} out={run.stdout!r}")
    val = int(m.group(1))
    _SMEM_CACHE[key] = val
    return val


def measure_smem_safe(kernel_src: str) -> Tuple[Optional[int], Optional[str]]:
    try:
        return measure_smem_from_kernel(kernel_src), None
    except Exception as e:
        return None, str(e)


# ---------------------------------------------------------------------------
# R1 static contract audit
# ---------------------------------------------------------------------------

def _enclosing_if_cond(src: str, pos: int) -> Optional[str]:
    best: Optional[str] = None
    for m in re.finditer(r"\bif\s*\(", src[:pos]):
        op = src.find("(", m.start())
        cp = find_matching(src, op, "(", ")")
        if cp < 0 or cp >= pos:
            continue
        j = cp + 1
        while j < len(src) and src[j].isspace():
            j += 1
        if j < len(src) and src[j] == "{":
            cb = find_matching(src, j, "{", "}")
            if cb > pos:
                best = src[op + 1:cp]
    return best


def audit_r1_static(raw_src: str) -> List[Tuple[str, str]]:
    clean = strip_comments(raw_src)
    errs: List[Tuple[str, str]] = []

    # ---- preserved constants ----
    blocks_v = const_int(clean, "kFastDf2TopBlocks", {})
    part_v = const_int(clean, "kFastDf2TopPartThreads", {})
    p256_v = const_int(clean, "kFastDf2TopPart256Threads", {"kFastDf2TopBlocks": 64})
    cands_v = const_int(clean, "kFastDf2TopCands",
                        {"kFastDf2TopBlocks": 64, "kFastDf2TopPartThreads": 32,
                         "kFastDf2TopPart256Threads": 256})
    if blocks_v != 64 or part_v != 32 or p256_v != 256 or cands_v != 1024:
        errs.append(("R1_PRESERVED_CONST_BAD",
                     f"legacy constants changed: blocks={blocks_v} part={part_v} "
                     f"p256={p256_v} cands={cands_v}"))

    known_b16 = {"kFastDf2TopBlocks": 64, "kFastDf2TopPartThreads": 32,
                 "kFastDf2TopPart256Threads": 256}
    b16_blocks = const_int(clean, "kFastDf2TopB16Blocks", known_b16)
    if b16_blocks is None:
        errs.append(("R1_B16_CONST_MISSING", "kFastDf2TopB16Blocks missing"))
    elif b16_blocks != 16:
        errs.append(("R1_B16_CONST_BAD", f"kFastDf2TopB16Blocks={b16_blocks}, expected 16"))
    known_cands = dict(known_b16)
    if b16_blocks is not None:
        known_cands["kFastDf2TopB16Blocks"] = b16_blocks
    else:
        known_cands["kFastDf2TopB16Blocks"] = 16
    b16_cands = const_int(clean, "kFastDf2TopB16Cands", known_cands)
    if b16_cands is None:
        errs.append(("R1_B16_CONST_MISSING", "kFastDf2TopB16Cands missing"))
    elif b16_cands != 256:
        errs.append(("R1_B16_CONST_BAD", f"kFastDf2TopB16Cands={b16_cands}, expected 256"))

    # ---- preserved original kernels ----
    for nm in ("fast_df2_topk16_part_kernel", "fast_df2_topk16_part_256t_kernel",
               "fast_df2_topk16_merge_kernel", "fast_df2_select_kernel"):
        if extract_kernel(clean, nm) is None:
            errs.append(("R1_ORIG_KERNEL_MISSING", f"original kernel {nm} missing"))
    if "fast_df2_topk16_part_kernel" in clean:
        pass  # existence already checked

    # ---- env fail-closed toggle ----
    efn = extract_function(clean, "musa_fast_df2_topk_b16_enabled")
    if efn is None:
        errs.append(("R1_ENV_MISSING", "musa_fast_df2_topk_b16_enabled missing"))
    else:
        if "HERD_MUSA_FAST_DF2_TOPK_B16" not in efn:
            errs.append(("R1_ENV_NAME_MISSING", "env name HERD_MUSA_FAST_DF2_TOPK_B16 missing"))
        if not re.search(
            r"if\s*\(\s*!\s*v\s*\|\|\s*v\s*\[\s*0\s*\]\s*==\s*'\\0'\s*\)\s*(?:\{\s*)?return\s+true\s*;",
            efn,
        ):
            errs.append(("R1_ENV_DEFAULT_ON_MISSING", "unset/empty env must return true"))
        if not re.search(r"\b(?:std::)?abort\s*\(", efn):
            errs.append(("R1_ENV_ABORT_MISSING", "invalid env must call abort()"))
        if "stderr" not in efn:
            errs.append(("R1_ENV_STDERR_MISSING", "invalid env must print diagnostic to stderr"))

    # ---- new kernels ----
    part_b16 = extract_kernel(clean, "fast_df2_topk16_part_256t_b16_kernel")
    merge_b16 = extract_kernel(clean, "fast_df2_topk16_merge_b16_kernel")
    if part_b16 is None:
        errs.append(("R1_PART_B16_MISSING", "fast_df2_topk16_part_256t_b16_kernel missing"))
    if merge_b16 is None:
        errs.append(("R1_MERGE_B16_MISSING", "fast_df2_topk16_merge_b16_kernel missing"))

    for tag, k in (("PART_B16", part_b16), ("MERGE_B16", merge_b16)):
        if k is None:
            continue
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", k):
            errs.append((f"R1_{tag}_LAUNCH_BOUNDS_BAD", f"{tag} kernel must be __launch_bounds__(256, 4)"))
        if re.search(r"\b__shfl\w*\b", k):
            errs.append((f"R1_{tag}_SHFL_FORBIDDEN", f"{tag} kernel must not use __shfl*"))
        if re.search(r"\batomic[A-Za-z0-9_]*\b", k):
            errs.append((f"R1_{tag}_ATOMIC_FORBIDDEN", f"{tag} kernel must not use atomic*"))
        if re.search(r"\binttoptr\b", k):
            errs.append((f"R1_{tag}_INTTOPTR_FORBIDDEN", f"{tag} kernel must not use inttoptr"))
        k_no_shared = re.sub(r"__shared__\s+[^;]+;", "", k)
        local_arr = re.search(
            r"\b(?:float|double|int|int8_t|int16_t|int32_t|int64_t|uint8_t|uint16_t|uint32_t|uint64_t|"
            r"float4|uint4|uint2)\s+[A-Za-z_]\w*\s*\[[^\]]*\]",
            k_no_shared,
        )
        if local_arr:
            errs.append((f"R1_{tag}_LOCAL_ARRAY_FORBIDDEN",
                         f"{tag} kernel has thread-local array: {local_arr.group(0)}"))
        if not re.search(r"\bstatic_assert\s*\(", k) or "2560" not in k:
            errs.append((f"R1_{tag}_STATIC_ASSERT_MISSING",
                         f"{tag} kernel must static_assert SMEM <= 2560 B"))
        sz, serr = measure_smem_safe(k)
        if sz is None:
            errs.append((f"R1_{tag}_SMEM_MEASURE_FAILED", serr or "measure failed"))
        elif sz > 2560:
            errs.append((f"R1_{tag}_SMEM_EXCEEDED", f"{tag} raw SMEM {sz} B > 2560 B"))
        if re.search(r"0x7fffffff|INT_MAX", k, flags=re.IGNORECASE):
            errs.append((f"R1_{tag}_SENTINEL_HEX_MAX_FORBIDDEN",
                         f"{tag} kernel must use -1 sentinel, not 0x7fffffff/INT_MAX"))

    if part_b16 is not None:
        if "-INFINITY" not in part_b16:
            errs.append(("R1_PART_B16_NEGINF_MISSING", "part_b16 kernel must use -INFINITY sentinel"))
        if not re.search(r"\bcval\s*\[", part_b16) or not re.search(r"\bcidx\s*\[", part_b16):
            errs.append(("R1_PART_B16_OUTPUT_WRITE_MISSING", "part_b16 must write cval and cidx"))
        if not (re.search(r"cidx\s*\[[^\]]*\]\s*=[^;]*\?\s*-1\b", part_b16)
                or re.search(r"cidx\s*\[[^\]]*\]\s*=\s*-1", part_b16)):
            errs.append(("R1_PART_B16_NEG1_SENTINEL_MISSING",
                         "part_b16 must mask -INFINITY candidates to cidx = -1"))
        if not re.search(r"kFastDf2TopB16Blocks", part_b16):
            errs.append(("R1_PART_B16_BLOCKS_CONST_MISSING",
                         "part_b16 output index must use kFastDf2TopB16Blocks"))
        pnames = parse_param_names(part_b16, "fast_df2_topk16_part_256t_b16_kernel") or []
        joined = " ".join(pnames)
        for req in ("logits", "n_vocab", "cval", "cidx"):
            if req not in joined:
                errs.append(("R1_PART_B16_SIGNATURE_BAD",
                             f"part_b16 missing parameter `{req}` (params={pnames})"))

    if merge_b16 is not None:
        if not re.search(r"for\s*\(\s*int\s+k\s*=\s*0\s*;\s*k\s*<\s*16\s*;", merge_b16):
            errs.append(("R1_MERGE_B16_KLOOP_MISSING", "merge_b16 must have k=0..15 loop"))
        nb = len(re.findall(r"__syncthreads\s*\(\s*\)", merge_b16))
        m_kl = re.search(r"for\s*\(\s*int\s+k\s*=\s*0\s*;\s*k\s*<\s*16\s*;", merge_b16)
        nb_loop = 0
        if m_kl:
            ob = merge_b16.find("{", m_kl.end())
            if ob >= 0:
                cb = find_matching(merge_b16, ob, "{", "}")
                if cb > ob:
                    nb_loop = len(re.findall(r"__syncthreads\s*\(\s*\)", merge_b16[ob:cb + 1]))
        if nb > 4 or nb < 3 or nb_loop < 2:
            errs.append(("R1_MERGE_B16_BARRIERS_BAD",
                         f"merge_b16 must have 3..4 textual __syncthreads() with >=2 in k-loop "
                         f"(total={nb}, loop={nb_loop})"))
        if not re.search(r"\bbase\s*=\s*[^;]*(?:kFastDf2TopB16Cands|\b256\b)", merge_b16):
            errs.append(("R1_MERGE_B16_CAND_BASE_BAD",
                         "merge_b16 must compute base stride from kFastDf2TopB16Cands (256)"))
        if "-INFINITY" not in merge_b16 or not re.search(
            r"\([^)]*-INFINITY\s*\)[^;]*\?\s*0\b|tok\s*\[[^\]]*\]\s*=[^;]*-INFINITY[^;]*\b0\b",
            merge_b16,
        ):
            errs.append(("R1_MERGE_B16_TOK_ZERO_MASK_MISSING",
                         "merge_b16 must map -INFINITY winner to tok=0"))
        mnames = parse_param_names(merge_b16, "fast_df2_topk16_merge_b16_kernel") or []
        joined = " ".join(mnames)
        for req in ("cval", "cidx", "val", "tok"):
            if req not in joined:
                errs.append(("R1_MERGE_B16_SIGNATURE_BAD",
                             f"merge_b16 missing parameter `{req}` (params={mnames})"))

    # ---- draft() wiring & profg.mark boundaries ----
    draft = extract_draft(clean)
    if draft is None:
        errs.append(("R1_DRAFT_MISSING", "draft function not found"))
    else:
        marks: Dict[int, List[int]] = {}
        for mm in re.finditer(r"profg\s*\.\s*mark\s*\(\s*(\d+)\s*,\s*st\s*\)", draft):
            marks.setdefault(int(mm.group(1)), []).append(mm.start())
        for mk in (3, 5, 6, 4):
            if len(marks.get(mk, [])) != 1:
                errs.append(("R1_DRAFT_MARK_BOUNDARY_BAD",
                             f"draft must have exactly one profg.mark({mk}, st) (got {len(marks.get(mk, []))})"))
        if all(len(marks.get(mk, [])) == 1 for mk in (3, 5, 6, 4)):
            p3, p5, p6, p4 = marks[3][0], marks[5][0], marks[6][0], marks[4][0]
            if not (p3 < p5 < p6 < p4):
                errs.append(("R1_DRAFT_MARK_BOUNDARY_BAD",
                             f"draft mark order must be 3 < 5 < 6 < 4 (got {p3},{p5},{p6},{p4})"))
            seg_part = draft[p3:p5]
            seg_merge = draft[p5:p6]

            # part_b16 launch
            m_pb = re.search(r"fast_df2_topk16_part_256t_b16_kernel\s*<<<([^>]+)>>>", seg_part)
            if not m_pb:
                errs.append(("R1_DRAFT_PART_B16_MISSING",
                             "draft mark(3)..mark(5) missing part_b16 launch"))
                part_pos = None
            else:
                part_pos = p3 + m_pb.start()
                cfg = compact(m_pb.group(1))
                if not re.search(r"dim3\(nd,(?:kFastDf2TopB16Blocks|16u?)\),(?:kFastDf2TopPart256Threads|256u?)(?:,|$)",
                                 cfg):
                    errs.append(("R1_DRAFT_PART_B16_GRID_BAD",
                                 f"part_b16 launch grid must be dim3(nd, kFastDf2TopB16Blocks), 256T; got `{m_pb.group(1)}`"))

            # old part fallbacks preserved
            if not re.search(r"fast_df2_topk16_part_256t_kernel\s*<<<", seg_part):
                errs.append(("R1_DRAFT_OLD_PART_REMOVED",
                             "draft mark(3)..mark(5) lost part_256t fallback launch"))
            if not re.search(r"fast_df2_topk16_part_kernel\s*<<<", seg_part):
                errs.append(("R1_DRAFT_OLD_PART_REMOVED",
                             "draft mark(3)..mark(5) lost 32T part fallback launch"))

            # merge_b16 launch
            m_mb = re.search(r"fast_df2_topk16_merge_b16_kernel\s*<<<([^>]+)>>>", seg_merge)
            if not m_mb:
                errs.append(("R1_DRAFT_MERGE_B16_MISSING",
                             "draft mark(5)..mark(6) missing merge_b16 launch"))
                merge_pos = None
            else:
                merge_pos = p5 + m_mb.start()
                cfgm = compact(m_mb.group(1))
                if not re.match(r"(?:nd|dim3\(nd\)),256u?(?:,|$)", cfgm):
                    errs.append(("R1_DRAFT_MERGE_B16_GRID_BAD",
                                 f"merge_b16 launch grid must be <<<nd, 256>>>; got `{m_mb.group(1)}`"))
            if not re.search(r"fast_df2_topk16_merge_kernel\s*<<<", seg_merge):
                errs.append(("R1_DRAFT_OLD_MERGE_REMOVED",
                             "draft mark(5)..mark(6) lost old merge fallback launch"))

            # consistent single-boolean gating
            if "musa_fast_df2_topk_b16_enabled" not in draft:
                errs.append(("R1_DRAFT_ENV_MISSING",
                             "draft never calls musa_fast_df2_topk_b16_enabled()"))
            else:
                gm = re.search(r"(?:const\s+)?bool\s+(\w+)\s*=\s*musa_fast_df2_topk_b16_enabled\s*\(\s*\)",
                               draft)
                gate_var = gm.group(1) if gm else None

                def _gate_ok(cond: Optional[str]) -> bool:
                    if not cond:
                        return False
                    if gate_var and re.search(rf"\b{re.escape(gate_var)}\b", cond):
                        return True
                    return "musa_fast_df2_topk_b16_enabled" in cond

                if part_pos is not None:
                    pcond = _enclosing_if_cond(draft, part_pos)
                    if not _gate_ok(pcond):
                        errs.append(("R1_DRAFT_GATE_MISMATCH",
                                     f"part_b16 launch not gated by topk_b16 boolean: cond={pcond!r}"))
                if merge_pos is not None:
                    mcond = _enclosing_if_cond(draft, merge_pos)
                    if not _gate_ok(mcond):
                        errs.append(("R1_DRAFT_GATE_MISMATCH",
                                     f"merge_b16 launch not gated by same topk_b16 boolean: cond={mcond!r}"))
                if gate_var is not None:
                    # Ensure merge and part not using distinct local booleans.
                    if part_pos is not None and merge_pos is not None:
                        pc = _enclosing_if_cond(draft, part_pos) or ""
                        mc = _enclosing_if_cond(draft, merge_pos) or ""
                        if (gate_var in pc) != (gate_var in mc):
                            errs.append(("R1_DRAFT_GATE_MISMATCH",
                                         "part_b16 and merge_b16 gated by different conditions"))

    return errs


# ---------------------------------------------------------------------------
# R2 fail-closed env CCT
# ---------------------------------------------------------------------------

def compile_cpp(code: str, tag: str) -> Optional[pathlib.Path]:
    key = hashlib.sha256(code.encode("utf-8")).hexdigest()[:20]
    cpp = CACHE_DIR / f"x26b_{tag}_{key}.cpp"
    exe = CACHE_DIR / f"x26b_{tag}_{key}"
    if exe in _CPP_CACHE.values():
        return exe
    cpp.write_text(code, encoding="utf-8")
    comp = subprocess.run(
        ["g++", "-std=c++20", "-O1", str(cpp), "-o", str(exe)],
        capture_output=True, text=True, timeout=120,
    )
    if comp.returncode != 0:
        return None
    _CPP_CACHE[key] = exe
    return exe


def run_env_cct(live_clean: str) -> Tuple[bool, str]:
    efn = extract_function(live_clean, "musa_fast_df2_topk_b16_enabled")
    if efn is None:
        return False, "musa_fast_df2_topk_b16_enabled not found in musa_fast_dflash2.hip"
    code = (
        "#include <cstdio>\n#include <cstdlib>\n"
        + efn
        + '\nint main() { std::printf("%d\\n", musa_fast_df2_topk_b16_enabled() ? 1 : 0); return 0; }\n'
    )
    key = hashlib.sha256(code.encode("utf-8")).hexdigest()[:20]
    cpp = CACHE_DIR / f"x26b_env_{key}.cpp"
    exe = CACHE_DIR / f"x26b_env_{key}"
    cpp.write_text(code, encoding="utf-8")
    comp = subprocess.run(
        ["g++", "-std=c++20", "-O1", str(cpp), "-o", str(exe)],
        capture_output=True, text=True, timeout=60,
    )
    if comp.returncode != 0:
        return False, f"env probe compile failed: {comp.stderr[:800]}"
    cases: List[Tuple[Optional[str], Optional[str]]] = [
        (None, "1"), ("", "1"), ("1", "1"), ("0", "0"),
        ("2", None), ("-1", None), ("true", None), ("01", None), ("1 ", None), ("abc", None),
    ]
    for val, expect in cases:
        env = os.environ.copy()
        env.pop("HERD_MUSA_FAST_DF2_TOPK_B16", None)
        if val is not None:
            env["HERD_MUSA_FAST_DF2_TOPK_B16"] = val
        r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)
        if expect is not None:
            if r.returncode != 0 or r.stdout.strip() != expect:
                return False, (f"valid env {val!r} expected {expect}, got rc={r.returncode} "
                               f"stdout={r.stdout!r} stderr={r.stderr!r}")
        else:
            if r.returncode == 0:
                return False, f"invalid env {val!r} must abort (got rc=0 stdout={r.stdout!r})"
            if not r.stderr.strip():
                return False, f"invalid env {val!r} aborted without stderr diagnostic"
    return True, "10/10 fail-closed env cases OK"


# ---------------------------------------------------------------------------
# R3 live 256-fiber C++20 UBSan 0-ULP end-to-end oracle
# ---------------------------------------------------------------------------

ORACLE_CPP_TEMPLATE = r'''// Generated Wave X26-B 256-fiber end-to-end oracle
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
#define __restrict__ __restrict

using std::min;
using std::max;

struct alignas(16) float4 { float x, y, z, w; };
struct alignas(16) uint4 { unsigned int x, y, z, w; };
struct alignas(8) uint2 { unsigned int x, y; };

struct Dim3 { unsigned x, y, z; };
static Dim3 blockIdx{0, 0, 0};
static Dim3 threadIdx{0, 0, 0};
static Dim3 blockDim{256, 1, 1};

static inline uint32_t fbits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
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
    static constexpr size_t kStackSize = 128 * 1024;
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

@@SHARED_STRUCTS@@

@@BETTER_FN@@

@@KERNELS@@

static void ref_block_top16(const float* logits, int64_t n_vocab, int row, int blk,
                            float* rv, int32_t* ri) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const int64_t cs = (n_vocab + (int64_t)kFastDf2TopB16Blocks - 1) / (int64_t)kFastDf2TopB16Blocks;
    const int64_t c0 = int64_t(blk) * cs;
    const int64_t c1 = (c0 + cs < n_vocab) ? (c0 + cs) : n_vocab;
    const float* lrow = logits + size_t(row) * size_t(n_vocab);
    std::vector<std::pair<float, int32_t>> cand;
    if (c1 > c0) cand.reserve(size_t(c1 - c0));
    for (int64_t i = c0; i < c1; ++i) {
        const float v = lrow[i];
        if (v > neg_inf) cand.push_back({v, int32_t(i)});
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

static void ref_row_top16(const float* logits, int64_t n_vocab, int row,
                          float* rv, int32_t* rt) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float* lrow = logits + size_t(row) * size_t(n_vocab);
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(256);
    for (int64_t i = 0; i < n_vocab; ++i) {
        const float v = lrow[i];
        if (v > neg_inf) cand.push_back({v, int32_t(i)});
    }
    if (cand.size() > 16) {
        std::partial_sort(cand.begin(), cand.begin() + 16, cand.end(),
                          [](const auto& a, const auto& b) {
                              return (a.first > b.first) ||
                                     (a.first == b.first && a.second < b.second);
                          });
    } else {
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
            return (a.first > b.first) || (a.first == b.first && a.second < b.second);
        });
    }
    for (int k = 0; k < 16; ++k) {
        if (k < int(cand.size())) {
            rv[k] = cand[size_t(k)].first;
            rt[k] = cand[size_t(k)].second;
        } else {
            rv[k] = neg_inf;
            rt[k] = 0;
        }
    }
}

static int compare_outputs(const float* gv, const int32_t* gt,
                           const float* rv, const int32_t* rt, int n) {
    int bad = 0;
    for (int k = 0; k < n; ++k) {
        if (fbits(gv[k]) != fbits(rv[k]) || gt[k] != rt[k]) ++bad;
    }
    return bad;
}

static void fill_logits(float* logits, int nd, int64_t n_vocab,
                        const std::string& pat, uint64_t seed) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (int r = 0; r < nd; ++r) {
        float* rowp = logits + size_t(r) * size_t(n_vocab);
        uint64_t rng = seed + uint64_t(r) * 0x9e3779b97f4a7c15ULL;
        for (int64_t i = 0; i < n_vocab; ++i) {
            float v;
            if (pat == "single_thread_dom16" || pat == "single_thread_dom4") {
                v = -40.0f + float(int(splitmix64(rng) % 65u) - 32) * 0.25f;
            } else if (pat == "single_thread_ties16") {
                v = -60.0f + float(int(splitmix64(rng) % 41u) - 20) * 0.25f;
            } else if (pat == "signed_zero_ties") {
                static const float vals[8] = {
                    0.0f, -0.0f, 1.0f, -1.0f, 1e-38f, -1e-38f, 0.5f, -0.5f};
                v = vals[size_t(splitmix64(rng) % 8u)];
            } else if (pat == "all_nan") {
                v = qnan;
            } else if (pat == "all_neginf") {
                v = neg_inf;
            } else if (pat == "nan_mix") {
                const uint64_t q = splitmix64(rng) % 12u;
                if (q == 0 || q == 3 || q == 7) v = qnan;
                else if (q == 1 || q == 5) v = neg_inf;
                else if (q == 2) v = pos_inf;
                else if (q == 4) v = 0.0f;
                else if (q == 6) v = -0.0f;
                else if (q == 8) v = -1e30f;
                else if (q == 9) v = 1e30f;
                else v = float(int(splitmix64(rng) % 2001u) - 1000) * 0.125f;
            } else if (pat == "neg_finite") {
                const uint64_t q = splitmix64(rng) % 16u;
                if (q < 6) v = -1e30f;
                else if (q == 6) v = neg_inf;
                else if (q == 7) v = qnan;
                else if (q == 8) v = 0.0f;
                else if (q == 9) v = -0.0f;
                else v = -1e28f - float(splitmix64(rng) % 100000u) * 1e20f;
            } else if (pat == "real_248320" || pat == "real_4097" || pat == "random_mix") {
                const uint64_t rnd = splitmix64(rng);
                const uint64_t q = rnd & 0xFFULL;
                if (q == 0ULL) v = std::numeric_limits<float>::denorm_min();
                else if (q == 1ULL) v = -std::numeric_limits<float>::denorm_min();
                else if (q == 2ULL) v = -0.0f;
                else if (q == 3ULL) v = 0.0f;
                else if (q == 4ULL) v = neg_inf;
                else if (q == 5ULL) v = qnan;
                else if (q == 6ULL) v = pos_inf;
                else if (q == 7ULL) v = -1e30f;
                else v = float(int64_t(rnd % 8001ULL) - 4000) * 0.125f;
            } else {
                static const float vals[10] = {
                    0.0f, -0.0f, 1.0f, -1.0f, qnan, neg_inf, pos_inf, 1e-38f, -1e-38f, 0.25f};
                v = vals[size_t(splitmix64(rng) % 10u)];
            }
            rowp[i] = v;
        }
        if (pat == "single_thread_dom16" || pat == "single_thread_ties16") {
            // cs >= 4096 => 16 elements in block 0 thread 0 (indices 0 + m*256).
            for (int m = 0; m < 16; ++m) {
                const int64_t idx = int64_t(m) * 256;
                if (idx < n_vocab) {
                    rowp[idx] = (pat == "single_thread_dom16")
                        ? (1000.0f - 0.5f * float(m))
                        : 1000.0f;
                }
            }
            if (pat == "single_thread_ties16") {
                // Interleave equal values on thread 1 (indices 1 + m*256) with larger ids:
                // strict order must alternate 0, 1, 256, 257, ...
                for (int m = 0; m < 16; ++m) {
                    const int64_t idx = 1 + int64_t(m) * 256;
                    if (idx < n_vocab) rowp[idx] = 1000.0f;
                }
                // Also add -0.0f ties at thread 2 (equal to +0.0f) to verify sign copying.
                for (int m = 0; m < 8; ++m) {
                    const int64_t idx = 2 + int64_t(m) * 256;
                    if (idx < n_vocab) rowp[idx] = -0.0f;
                }
            }
        } else if (pat == "single_thread_dom4") {
            // cs = 1024 => 4 elements in block 0 thread 0 (0, 256, 512, 768).
            for (int m = 0; m < 4; ++m) {
                const int64_t idx = int64_t(m) * 256;
                if (idx < n_vocab) rowp[idx] = 900.0f - 100.0f * float(m);
            }
        }
    }
}

struct Case {
    const char* name;
    int nd;
    long long n_vocab;
    const char* pat;
    int align_off;
    int full_rows;
    unsigned long long seed;
};

@@CASES_CPP@@

int main() {
    FiberRuntime rt;
    g_rt = &rt;
    int failures = 0;
    int total_blocks = 0;
    int total_checks = 0;
    bool neg_witness_done = false;

    for (const Case& c : kCases) {
        const int nd = c.nd;
        const int64_t n_vocab = int64_t(c.n_vocab);
        const size_t total_floats = size_t(nd) * size_t(n_vocab) + size_t(c.align_off) + 8u;
        std::vector<float> logits_storage(total_floats, 0.0f);
        float* logits_ptr = logits_storage.data() + c.align_off;
        fill_logits(logits_ptr, nd, n_vocab, std::string(c.pat), c.seed);
        const size_t cand_stride = (size_t)kFastDf2TopB16Blocks * 16u;
        std::vector<float> cval(size_t(nd) * cand_stride, std::numeric_limits<float>::quiet_NaN());
        std::vector<int32_t> cidx(size_t(nd) * cand_stride, 0x12345678);
        std::vector<float> topval(size_t(nd) * 16u, std::numeric_limits<float>::quiet_NaN());
        std::vector<int32_t> toptok(size_t(nd) * 16u, 0x12345678);
        int case_blocks = 0;

        for (int row = 0; row < nd; ++row) {
            const bool full_row = (row < c.full_rows) || (c.full_rows < 0);
            int blocks_to_run[16];
            int nblocks_to_run = 0;
            if (full_row) {
                for (int b = 0; b < kFastDf2TopB16Blocks; ++b) blocks_to_run[nblocks_to_run++] = b;
            } else {
                const int sample[3] = {0, 7, kFastDf2TopB16Blocks - 1};
                for (int b : sample) {
                    if (b >= 0 && b < kFastDf2TopB16Blocks) blocks_to_run[nblocks_to_run++] = b;
                }
            }
            for (int bi = 0; bi < nblocks_to_run; ++bi) {
                const int blk = blocks_to_run[bi];
                std::memset(&g_sh_part, 0x3F, sizeof(g_sh_part));
                auto part_call = [&]() {
                    @@PART_CALL@@;
                };
                // For part_b16 grid: blockIdx.x = row, blockIdx.y = blk.
                run_cta(256, unsigned(row), unsigned(blk), part_call);
                float ref_v[16];
                int32_t ref_i[16];
                ref_block_top16(logits_ptr, n_vocab, row, blk, ref_v, ref_i);
                const size_t base = (size_t(row) * (size_t)kFastDf2TopB16Blocks + (size_t)blk) * 16u;
                for (int k = 0; k < 16; ++k) {
                    ++total_checks;
                    const float gv = cval[base + size_t(k)];
                    const int32_t gi = cidx[base + size_t(k)];
                    if (fbits(gv) != fbits(ref_v[k]) || gi != ref_i[k]) {
                        if (failures < 40) {
                            std::printf("PART_MISMATCH case=%s row=%d blk=%d k=%d got=(%08x,%d) ref=(%08x,%d)\n",
                                        c.name, row, blk, k, fbits(gv), int(gi),
                                        fbits(ref_v[k]), int(ref_i[k]));
                        }
                        ++failures;
                    }
                }
                ++total_blocks;
                ++case_blocks;
            }
            if (full_row) {
                std::memset(&g_sh_merge, 0x3F, sizeof(g_sh_merge));
                auto merge_call = [&]() {
                    @@MERGE_CALL@@;
                };
                // merge_b16 grid: blockIdx.x = row only.
                run_cta(256, unsigned(row), 0u, merge_call);
                float ref_v[16];
                int32_t ref_t[16];
                ref_row_top16(logits_ptr, n_vocab, row, ref_v, ref_t);
                const float* got_v = &topval[size_t(row) * 16u];
                const int32_t* got_t = &toptok[size_t(row) * 16u];
                const int bad = compare_outputs(got_v, got_t, ref_v, ref_t, 16);
                total_checks += 16;
                if (bad != 0) {
                    if (failures < 40) {
                        std::printf("MERGE_MISMATCH case=%s row=%d bad=%d\n", c.name, row, bad);
                        for (int k = 0; k < 16; ++k) {
                            if (fbits(got_v[k]) != fbits(ref_v[k]) || got_t[k] != ref_t[k]) {
                                std::printf("  k=%d got=(%08x,%d) ref=(%08x,%d)\n",
                                            k, fbits(got_v[k]), int(got_t[k]),
                                            fbits(ref_v[k]), int(ref_t[k]));
                            }
                        }
                    }
                    failures += bad;
                }
                if (!neg_witness_done && std::string(c.name) == "single_thread_dom16") {
                    // Negative witness: corrupt token and value; comparator must catch both.
                    std::vector<float> bv(got_v, got_v + 16);
                    std::vector<int32_t> bt(got_t, got_t + 16);
                    bt[0] = int32_t(n_vocab) + 777;
                    if (compare_outputs(bv.data(), bt.data(), ref_v, ref_t, 16) == 0) {
                        std::printf("NEG_WITNESS_FAIL token corruption not detected\n");
                        return 2;
                    }
                    bt[0] = got_t[0];
                    bv[3] = std::nextafter(bv[3], std::numeric_limits<float>::infinity());
                    if (compare_outputs(bv.data(), bt.data(), ref_v, ref_t, 16) == 0) {
                        std::printf("NEG_WITNESS_FAIL value corruption not detected\n");
                        return 2;
                    }
                    neg_witness_done = true;
                }
            }
        }
        std::printf("CASE_DONE name=%s blocks=%d\n", c.name, case_blocks);
    }
    if (!neg_witness_done) {
        std::printf("NEG_WITNESS_FAIL not executed\n");
        return 2;
    }
    if (failures == 0) {
        std::printf("ALL_ORACLE_OK cases=%zu blocks=%d checks=%d\n",
                    sizeof(kCases) / sizeof(kCases[0]), total_blocks, total_checks);
        std::printf("NEG_WITNESS_OK\n");
        return 0;
    }
    std::printf("ORACLE_FAIL failures=%d blocks=%d checks=%d\n", failures, total_blocks, total_checks);
    return 1;
}
'''

ORACLE_CASES: List[Tuple[str, str, int, int, str, int, int, int]] = [
    # name, pattern, nd, n_vocab, blocks?, align_off, full_rows, seed
    # Tuple format fixed below as (name, pat, nd, n_vocab, align_off, full_rows, seed)
    ("single_thread_dom16", "single_thread_dom16", 1, 65536, 0, 1, 101),
    ("single_thread_dom4", "single_thread_dom4", 2, 16384, 0, 2, 102),
    ("single_thread_ties16", "single_thread_ties16", 1, 65536, 0, 1, 103),
    ("signed_zero_ties", "signed_zero_ties", 2, 8192, 0, 2, 104),
    ("all_nan", "all_nan", 2, 4097, 0, 2, 105),
    ("all_neginf", "all_neginf", 2, 4097, 0, 2, 106),
    ("nan_mix", "nan_mix", 2, 16385, 0, 2, 107),
    ("neg_finite", "neg_finite", 2, 8193, 0, 2, 108),
    ("unaligned_off1", "random_mix", 2, 4097, 1, 2, 109),
    ("unaligned_off2", "random_mix", 2, 4099, 2, 2, 110),
    ("unaligned_off3", "random_mix", 2, 4101, 3, 2, 111),
    ("aligned_off4", "random_mix", 2, 4100, 4, 2, 112),
    ("tiny_n1", "random_mix", 2, 1, 0, 2, 113),
    ("tiny_n2", "random_mix", 2, 2, 0, 2, 114),
    ("tiny_n15", "random_mix", 1, 15, 0, 1, 115),
    ("tiny_n16", "random_mix", 1, 16, 0, 1, 116),
    ("tiny_n17", "random_mix", 2, 17, 0, 2, 117),
    ("tiny_n63", "random_mix", 1, 63, 0, 1, 118),
    ("tiny_n257", "random_mix", 1, 257, 0, 1, 119),
    ("tiny_n1025", "random_mix", 1, 1025, 0, 1, 120),
    ("real_248320", "real_248320", 7, 248320, 0, 2, 987654321),
]


def _transform_shared_decls(kernel_src: str, prefix: str) -> Tuple[str, List[str]]:
    matches = list(re.finditer(r"__shared__\s+([^;]+);", kernel_src))
    if not matches:
        raise AssertionError(f"kernel {prefix} has no __shared__ declarations")
    fields: List[str] = []
    names: List[str] = []
    repls: List[Tuple[int, int, str]] = []
    for m in matches:
        decl = m.group(1).strip()
        for typ, name, dims in _split_shared_decls(decl):
            fields.append(f"    {typ} {name}{dims};")
            names.append(name)
        # Replace the whole declaration with references for each name.
        parts = [p.strip() for p in decl.split(",")]
        # parse names in order
        dnames: List[str] = []
        first = re.fullmatch(r"(.+?)\s*\b([A-Za-z_]\w*)\s*((?:\[[^\]]*\]\s*)*)", parts[0])
        assert first is not None
        dnames.append(first.group(2))
        for p in parts[1:]:
            pm = re.fullmatch(r"([A-Za-z_]\w*)\s*((?:\[[^\]]*\]\s*)*)", p)
            assert pm is not None
            dnames.append(pm.group(1))
        rc = " ".join(f"auto& {nm} = g_sh_{prefix}.{nm};" for nm in dnames)
        repls.append((m.start(), m.end(), rc))
    out = kernel_src
    for s, e, rc in sorted(repls, key=lambda t: t[0], reverse=True):
        out = out[:s] + rc + out[e:]
    if "__shared__" in out:
        raise AssertionError(f"untransformed __shared__ token remains in {prefix}")
    return out, fields


def _kernel_call_expr(fn_text: str, name: str, kind: str) -> str:
    names = parse_param_names(fn_text, name)
    if names is None:
        raise AssertionError(f"cannot parse parameters of {name}")
    exprs: List[str] = []
    for p in names:
        pl = p.lower()
        if "logits" in pl:
            exprs.append("logits_ptr")
        elif "vocab" in pl:
            exprs.append("int64_t(n_vocab)")
        elif "cval" in pl:
            exprs.append("cval.data()")
        elif "cidx" in pl:
            exprs.append("cidx.data()")
        elif pl == "val" or pl.endswith("val") or "topval" in pl:
            exprs.append("topval.data()")
        elif "tok" in pl:
            exprs.append("toptok.data()")
        else:
            raise AssertionError(f"unsupported parameter `{p}` in {name} ({kind})")
    return f"{name}({', '.join(exprs)})"


def build_oracle_cpp(clean: str) -> str:
    better_fn = extract_function(clean, "fast_df2_better_cand")
    if better_fn is None:
        raise AssertionError("fast_df2_better_cand missing")
    part_raw = extract_kernel(clean, "fast_df2_topk16_part_256t_b16_kernel")
    if part_raw is None:
        raise AssertionError("fast_df2_topk16_part_256t_b16_kernel missing")
    merge_raw = extract_kernel(clean, "fast_df2_topk16_merge_b16_kernel")
    if merge_raw is None:
        raise AssertionError("fast_df2_topk16_merge_b16_kernel missing")

    part_t, part_fields = _transform_shared_decls(part_raw, "part")
    merge_t, merge_fields = _transform_shared_decls(merge_raw, "merge")

    shared_structs = (
        "struct SharedPart {\n" + "\n".join(part_fields) + "\n};\nstatic SharedPart g_sh_part;\n"
        "struct SharedMerge {\n" + "\n".join(merge_fields) + "\n};\nstatic SharedMerge g_sh_merge;\n"
    )

    blocks_v = const_int(clean, "kFastDf2TopB16Blocks", {})
    cands_v = const_int(clean, "kFastDf2TopB16Cands", {"kFastDf2TopB16Blocks": blocks_v or 16})
    const_defs = (
        f"static constexpr int kFastDf2TopB16Blocks = {blocks_v if blocks_v is not None else 16};\n"
        f"static constexpr int kFastDf2TopB16Cands = {cands_v if cands_v is not None else 256};\n"
        "static constexpr int kFastDf2TopBlocks = 64;\n"
        "static constexpr int kFastDf2TopPartThreads = 32;\n"
        "static constexpr int kFastDf2TopPart256Threads = 256;\n"
        "static constexpr int kFastDf2TopCands = 1024;\n"
    )

    cases_cpp = "static const Case kCases[] = {\n"
    for name, pat, nd, n_vocab, align_off, full_rows, seed in ORACLE_CASES:
        cases_cpp += f'    {{"{name}", {nd}, {n_vocab}LL, "{pat}", {align_off}, {full_rows}, {seed}ULL}},\n'
    cases_cpp += "};\n"

    part_call = _kernel_call_expr(part_raw, "fast_df2_topk16_part_256t_b16_kernel", "part")
    merge_call = _kernel_call_expr(merge_raw, "fast_df2_topk16_merge_b16_kernel", "merge")

    out = ORACLE_CPP_TEMPLATE
    out = out.replace("@@CONST_DEFS@@", const_defs)
    out = out.replace("@@SHARED_STRUCTS@@", shared_structs)
    out = out.replace("@@BETTER_FN@@", better_fn)
    out = out.replace("@@KERNELS@@", part_t + "\n\n" + merge_t)
    out = out.replace("@@CASES_CPP@@", cases_cpp)
    out = out.replace("@@PART_CALL@@", part_call)
    out = out.replace("@@MERGE_CALL@@", merge_call)
    return out


def compile_and_run_oracle(clean: str, tag: str = "live") -> Tuple[Optional[str], str, str]:
    try:
        cpp_src = build_oracle_cpp(clean)
    except AssertionError as e:
        return None, "", f"oracle generation failed: {e}"
    key = hashlib.sha256(cpp_src.encode("utf-8")).hexdigest()[:20]
    cpp = CACHE_DIR / f"x26b_oracle_{tag}_{key}.cpp"
    exe = CACHE_DIR / f"x26b_oracle_{tag}_{key}"
    cpp.write_text(cpp_src, encoding="utf-8")
    comp = subprocess.run(
        ["g++", "-std=c++20", "-O1", "-fsanitize=undefined", "-fno-sanitize-recover=all",
         str(cpp), "-o", str(exe)],
        capture_output=True, text=True, timeout=120,
    )
    if comp.returncode != 0:
        return None, "", f"oracle compile failed:\n{comp.stderr[:2500]}"
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
    return str(exe), run.stdout, run.stderr + f"\n[oracle rc={run.returncode}]"


# ---------------------------------------------------------------------------
# R4 clean fixture + mutants
# ---------------------------------------------------------------------------

CLEAN_FIXTURE = r'''
constexpr int kFastDf2TopBlocks = 64;
constexpr int kFastDf2TopPartThreads = 32;
constexpr int kFastDf2TopPart256Threads = 256;
constexpr int kFastDf2TopCands = kFastDf2TopBlocks * 16;
constexpr int kFastDf2TopB16Blocks = 16;
constexpr int kFastDf2TopB16Cands = kFastDf2TopB16Blocks * 16;

__device__ __forceinline__ bool fast_df2_better_cand(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__global__ void __launch_bounds__(32)
fast_df2_topk16_part_kernel(const float* logits, int64_t n_vocab, float* cval, int32_t* cidx) {
    (void)logits; (void)n_vocab; (void)cval; (void)cidx;
}

__global__ void __launch_bounds__(256, 4)
fast_df2_topk16_part_256t_kernel(const float* logits, int64_t n_vocab, float* cval, int32_t* cidx) {
    (void)logits; (void)n_vocab; (void)cval; (void)cidx;
}

__global__ void __launch_bounds__(256)
fast_df2_topk16_merge_kernel(const float* cval, const int32_t* cidx, float* val, int32_t* tok) {
    (void)cval; (void)cidx; (void)val; (void)tok;
}

__global__ void __launch_bounds__(256, 4)
fast_df2_select_kernel(const float* cval, const int32_t* cidx, float* val, int32_t* tok) {
    (void)cval; (void)cidx; (void)val; (void)tok;
}

static inline bool musa_fast_df2_part256_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_FAST_DF2_PART256");
    if (!v || v[0] == '\0') return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr, "bad\n");
    std::abort();
}

static inline bool musa_fast_df2_topk_b16_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_FAST_DF2_TOPK_B16");
    if (!v || v[0] == '\0') return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr, "[herd-fast-df2] FATAL: invalid HERD_MUSA_FAST_DF2_TOPK_B16='%s'\n", v);
    std::abort();
}

__global__ void __launch_bounds__(256, 4)
fast_df2_topk16_part_256t_b16_kernel(const float* __restrict__ logits, int64_t n_vocab,
                                     float* __restrict__ cval, int32_t* __restrict__ cidx) {
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    __shared__ float s_t32_v[32];
    __shared__ int32_t s_t32_i[32];
    __shared__ int32_t s_t32_w[32];
    __shared__ float s_prev_v;
    __shared__ int32_t s_prev_i;
    __shared__ int32_t s_win_t;
    static_assert(sizeof(s_v) + sizeof(s_i) + sizeof(s_t32_v) + sizeof(s_t32_i) + sizeof(s_t32_w) +
                  sizeof(s_prev_v) + sizeof(s_prev_i) + sizeof(s_win_t) <= 2560u,
                  "smem <= 2560");
    const int tid = int(threadIdx.x);
    const int row = int(blockIdx.x);
    const int blk = int(blockIdx.y);
    (void)logits; (void)n_vocab;
    if (tid == 0) {
        s_prev_v = -INFINITY;
        s_prev_i = -1;
        s_win_t = -1;
        const size_t o = ((size_t)row * (size_t)kFastDf2TopB16Blocks + (size_t)blk) * 16u;
        cval[o] = -INFINITY;
        cidx[o] = (s_prev_v == -INFINITY) ? -1 : s_prev_i;
    }
}

__global__ void __launch_bounds__(256, 4)
fast_df2_topk16_merge_b16_kernel(const float* __restrict__ cval, const int32_t* __restrict__ cidx,
                                 float* __restrict__ val, int32_t* __restrict__ tok) {
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    __shared__ float s_t32_v[32];
    __shared__ int32_t s_t32_i[32];
    __shared__ int32_t s_t32_w[32];
    __shared__ int32_t s_win_t;
    static_assert(sizeof(s_v) + sizeof(s_i) + sizeof(s_t32_v) + sizeof(s_t32_i) + sizeof(s_t32_w) +
                  sizeof(s_win_t) <= 2560u,
                  "smem <= 2560");
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const size_t base = (size_t)row * (size_t)kFastDf2TopB16Cands;
    const int32_t ci0 = cidx[base + (size_t)tid];
    const float cv0 = (ci0 >= 0) ? cval[base + (size_t)tid] : -INFINITY;
    s_v[tid] = cv0;
    s_i[tid] = ci0;
    __syncthreads();
    if (tid < 32) {
        float bv = -INFINITY;
        int32_t bi = -1;
        for (int m = 0; m < 8; ++m) {
            const int idx = tid + m * 32;
            if (fast_df2_better_cand(s_v[idx], s_i[idx], bv, bi)) { bv = s_v[idx]; bi = s_i[idx]; }
        }
        s_t32_v[tid] = bv;
        s_t32_i[tid] = bi;
        s_t32_w[tid] = tid;
    }
    __syncthreads();
#pragma unroll 1
    for (int k = 0; k < 16; ++k) {
        if (tid == 0) {
            float wv = -INFINITY;
            int32_t wi = -1;
            int32_t wt = -1;
#pragma unroll 1
            for (int g = 0; g < 32; ++g) {
                if (fast_df2_better_cand(s_t32_v[g], s_t32_i[g], wv, wi)) {
                    wv = s_t32_v[g]; wi = s_t32_i[g]; wt = s_t32_w[g];
                }
            }
            const size_t o = (size_t)row * 16u + (size_t)k;
            val[o] = wv;
            tok[o] = (wv == -INFINITY) ? 0 : wi;
            s_win_t = (wi >= 0) ? wt : -1;
        }
        if (k + 1 < 16) {
            __syncthreads();
            const int wt = s_win_t;
            if (wt >= 0 && tid == wt) {
                const int g = wt & 31;
                float bv = -INFINITY;
                int32_t bi = -1;
                int32_t bw = -1;
                for (int m = 0; m < 8; ++m) {
                    const int idx = g + m * 32;
                    if (fast_df2_better_cand(s_v[idx], s_i[idx], bv, bi)) {
                        bv = s_v[idx]; bi = s_i[idx]; bw = idx;
                    }
                }
                s_t32_v[g] = bv; s_t32_i[g] = bi; s_t32_w[g] = bw;
            }
            __syncthreads();
        }
    }
}

struct ProfgFixture { void mark(int, void*) {} };

static bool draft_fixture(int nd, float* cval, int32_t* cidx, float* topval, int32_t* toptok, void* st) {
    ProfgFixture profg;
    int64_t n_vocab = 248320;
    profg.mark(3, st);
    const bool topk_b16 = musa_fast_df2_topk_b16_enabled();
    if (topk_b16) {
        fast_df2_topk16_part_256t_b16_kernel<<<dim3(nd, kFastDf2TopB16Blocks), kFastDf2TopPart256Threads, 0, st>>>(nullptr, n_vocab, cval, cidx);
    } else if (musa_fast_df2_part256_enabled()) {
        fast_df2_topk16_part_256t_kernel<<<dim3(nd, kFastDf2TopBlocks), kFastDf2TopPart256Threads, 0, st>>>(nullptr, n_vocab, cval, cidx);
    } else {
        fast_df2_topk16_part_kernel<<<dim3(nd, kFastDf2TopBlocks), kFastDf2TopPartThreads, 0, st>>>(nullptr, n_vocab, cval, cidx);
    }
    profg.mark(5, st);
    if (topk_b16) {
        fast_df2_topk16_merge_b16_kernel<<<nd, 256, 0, st>>>(cval, cidx, topval, toptok);
    } else {
        fast_df2_topk16_merge_kernel<<<nd, 256, 0, st>>>(cval, cidx, topval, toptok);
    }
    profg.mark(6, st);
    fast_df2_select_kernel<<<1, 256, 0, st>>>(nullptr, nullptr, nullptr, nullptr);
    profg.mark(4, st);
    return true;
}
'''


def _replace_in_span(src: str, name: str, old: str, new: str) -> str:
    if name == "draft_fixture":
        pos = src.find("static bool draft_fixture")
        if pos < 0:
            raise AssertionError("draft_fixture missing")
        ob = src.find("{", pos)
        cb = find_matching(src, ob, "{", "}")
        span = src[pos:cb + 1]
        if old not in span:
            raise AssertionError(f"anchor not found in draft_fixture: {old!r}")
        return src[:pos] + span.replace(old, new, 1) + src[cb + 1:]
    k = extract_kernel(src, name)
    if k is None:
        raise AssertionError(f"kernel {name} missing")
    if old not in k:
        raise AssertionError(f"anchor not found in {name}: {old!r}")
    return src.replace(k, k.replace(old, new, 1), 1)


def _build_mutants(live_clean: str) -> List[Tuple[str, str, str]]:
    base = CLEAN_FIXTURE
    muts: List[Tuple[str, str, str]] = []

    def add(name: str, new_src: str, expected: str) -> None:
        muts.append((name, new_src, expected))

    # constants
    add("M01_PRESERVED_BLOCKS_CHANGED",
        _replace_in_span(base, "draft_fixture", "constexpr int kFastDf2TopBlocks = 64;",
                         "constexpr int kFastDf2TopBlocks = 32;") if False else
        base.replace("constexpr int kFastDf2TopBlocks = 64;", "constexpr int kFastDf2TopBlocks = 32;", 1),
        "R1_PRESERVED_CONST_BAD")
    add("M02_PRESERVED_CANDS_CHANGED",
        base.replace("constexpr int kFastDf2TopCands = kFastDf2TopBlocks * 16;",
                     "constexpr int kFastDf2TopCands = kFastDf2TopBlocks * 8;", 1),
        "R1_PRESERVED_CONST_BAD")
    add("M03_B16_BLOCKS_WRONG",
        base.replace("constexpr int kFastDf2TopB16Blocks = 16;",
                     "constexpr int kFastDf2TopB16Blocks = 15;", 1),
        "R1_B16_CONST_BAD")
    add("M04_B16_CANDS_WRONG",
        base.replace("constexpr int kFastDf2TopB16Cands = kFastDf2TopB16Blocks * 16;",
                     "constexpr int kFastDf2TopB16Cands = kFastDf2TopB16Blocks * 8;", 1),
        "R1_B16_CONST_BAD")
    add("M05_ORIG_PART_REMOVED",
        base.replace("fast_df2_topk16_part_kernel(", "fast_df2_topk16_part_kernel_rm(", 1),
        "R1_ORIG_KERNEL_MISSING")
    add("M06_ORIG_MERGE_REMOVED",
        base.replace("fast_df2_topk16_merge_kernel(", "fast_df2_topk16_merge_kernel_rm(", 1),
        "R1_ORIG_KERNEL_MISSING")
    add("M07_PART_B16_MISSING",
        base.replace("fast_df2_topk16_part_256t_b16_kernel(", "fast_df2_topk16_part_256t_b16_kernel_rm(", 1),
        "R1_PART_B16_MISSING")
    add("M08_MERGE_B16_MISSING",
        base.replace("fast_df2_topk16_merge_b16_kernel(", "fast_df2_topk16_merge_b16_kernel_rm(", 1),
        "R1_MERGE_B16_MISSING")

    # env mutants
    efn_pos = base.find("static inline bool musa_fast_df2_topk_b16_enabled")
    efn_end = base.find("}", base.find("{", efn_pos))
    efn_span = base[efn_pos:efn_end + 1]
    add("M09_ENV_WRONG_NAME",
        base.replace(efn_span, efn_span.replace("HERD_MUSA_FAST_DF2_TOPK_B16", "HERD_WRONG_ENV")),
        "R1_ENV_NAME_MISSING")
    add("M10_ENV_DEFAULT_OFF",
        base.replace(efn_span,
                     efn_span.replace("if (!v || v[0] == '\\0') return true;",
                                      "if (!v || v[0] == '\\0') return false;")),
        "R1_ENV_DEFAULT_ON_MISSING")
    add("M11_ENV_NO_ABORT",
        base.replace(efn_span, efn_span.replace("std::abort();", "return false;")),
        "R1_ENV_ABORT_MISSING")
    add("M12_ENV_NO_STDERR",
        base.replace(efn_span, efn_span.replace("std::fprintf(stderr,", "std::printf(")),
        "R1_ENV_STDERR_MISSING")

    # per-kernel mutants
    add("M13_PART_B16_LB_BAD",
        _replace_in_span(base, "fast_df2_topk16_part_256t_b16_kernel",
                         "__launch_bounds__(256, 4)", "__launch_bounds__(256, 2)"),
        "R1_PART_B16_LAUNCH_BOUNDS_BAD")
    add("M14_MERGE_B16_LB_BAD",
        _replace_in_span(base, "fast_df2_topk16_merge_b16_kernel",
                         "__launch_bounds__(256, 4)", "__launch_bounds__(256, 2)"),
        "R1_MERGE_B16_LAUNCH_BOUNDS_BAD")
    add("M15_PART_B16_SHFL",
        _replace_in_span(base, "fast_df2_topk16_part_256t_b16_kernel",
                         "if (tid == 0) {",
                         "if (tid == 0) { (void)__shfl_xor_sync(0xffffffffu, tid, 1);"),
        "R1_PART_B16_SHFL_FORBIDDEN")
    add("M16_MERGE_B16_SHFL",
        _replace_in_span(base, "fast_df2_topk16_merge_b16_kernel",
                         "if (tid == 0) {",
                         "if (tid == 0) { (void)__shfl_xor_sync(0xffffffffu, tid, 1);"),
        "R1_MERGE_B16_SHFL_FORBIDDEN")
    add("M17_PART_B16_ATOMIC",
        _replace_in_span(base, "fast_df2_topk16_part_256t_b16_kernel",
                         "if (tid == 0) {",
                         "if (tid == 0) { atomicAdd((unsigned int*)&s_win_t, 0u);"),
        "R1_PART_B16_ATOMIC_FORBIDDEN")
    add("M18_MERGE_B16_ATOMIC",
        _replace_in_span(base, "fast_df2_topk16_merge_b16_kernel",
                         "if (tid == 0) {",
                         "if (tid == 0) { atomicAdd((unsigned int*)&s_win_t, 0u);"),
        "R1_MERGE_B16_ATOMIC_FORBIDDEN")
    add("M19_MERGE_B16_INTTOPTR",
        _replace_in_span(base, "fast_df2_topk16_merge_b16_kernel",
                         "const int row = int(blockIdx.x);",
                         "const int row = int(blockIdx.x); int inttoptr = 0; (void)inttoptr;"),
        "R1_MERGE_B16_INTTOPTR_FORBIDDEN")
    add("M20_PART_B16_LOCAL_ARRAY",
        _replace_in_span(base, "fast_df2_topk16_part_256t_b16_kernel",
                         "const int tid = int(threadIdx.x);",
                         "const int tid = int(threadIdx.x); float rv[2] = {0.0f, 0.0f}; (void)rv;"),
        "R1_PART_B16_LOCAL_ARRAY_FORBIDDEN")
    add("M21_MERGE_B16_LOCAL_ARRAY",
        _replace_in_span(base, "fast_df2_topk16_merge_b16_kernel",
                         "const int tid = int(threadIdx.x);",
                         "const int tid = int(threadIdx.x); float rv[4] = {0,0,0,0}; (void)rv;"),
        "R1_MERGE_B16_LOCAL_ARRAY_FORBIDDEN")
    add("M22_PART_B16_STATIC_ASSERT_BAD",
        _replace_in_span(base, "fast_df2_topk16_part_256t_b16_kernel",
                         "static_assert(sizeof(s_v) + sizeof(s_i) + sizeof(s_t32_v) + sizeof(s_t32_i) + sizeof(s_t32_w) +\n"
                         "                  sizeof(s_prev_v) + sizeof(s_prev_i) + sizeof(s_win_t) <= 2560u,\n"
                         "                  \"smem <= 2560\");",
                         ""),
        "R1_PART_B16_STATIC_ASSERT_MISSING")
    add("M23_MERGE_B16_STATIC_ASSERT_BAD",
        _replace_in_span(base, "fast_df2_topk16_merge_b16_kernel",
                         "static_assert(sizeof(s_v) + sizeof(s_i) + sizeof(s_t32_v) + sizeof(s_t32_i) + sizeof(s_t32_w) +\n"
                         "                  sizeof(s_win_t) <= 2560u,\n"
                         "                  \"smem <= 2560\");",
                         ""),
        "R1_MERGE_B16_STATIC_ASSERT_MISSING")
    add("M24_PART_B16_SMEM_EXCEEDED",
        _replace_in_span(base, "fast_df2_topk16_part_256t_b16_kernel",
                         "__shared__ float s_v[256];", "__shared__ float s_v[1024];"),
        "R1_PART_B16_SMEM_EXCEEDED")
    add("M25_MERGE_B16_SMEM_EXCEEDED",
        _replace_in_span(base, "fast_df2_topk16_merge_b16_kernel",
                         "__shared__ float s_v[256];", "__shared__ float s_v[1024];"),
        "R1_MERGE_B16_SMEM_EXCEEDED")
    add("M26_PART_B16_HEX_SENTINEL",
        _replace_in_span(base, "fast_df2_topk16_part_256t_b16_kernel",
                         "if (tid == 0) {",
                         "if (tid == 0) { int bad_sent = 0x7fffffff; (void)bad_sent;"),
        "R1_PART_B16_SENTINEL_HEX_MAX_FORBIDDEN")
    add("M27_MERGE_B16_TOK_MASK_REMOVED",
        _replace_in_span(base, "fast_df2_topk16_merge_b16_kernel",
                         "tok[o] = (wv == -INFINITY) ? 0 : wi;", "tok[o] = wi;"),
        "R1_MERGE_B16_TOK_ZERO_MASK_MISSING")
    add("M28_MERGE_B16_BARRIERS_BLOWN",
        _replace_in_span(base, "fast_df2_topk16_merge_b16_kernel",
                         "if (tid == 0) {",
                         "if (tid == 0) { __syncthreads(); __syncthreads(); __syncthreads();"),
        "R1_MERGE_B16_BARRIERS_BAD")

    # draft mutants
    add("M29_DRAFT_PART_B16_MISSING",
        _replace_in_span(base, "draft_fixture",
                         "fast_df2_topk16_part_256t_b16_kernel<<<", "disabled_part<<<"),
        "R1_DRAFT_PART_B16_MISSING")
    add("M30_DRAFT_PART_B16_GRID_BAD",
        _replace_in_span(base, "draft_fixture",
                         "dim3(nd, kFastDf2TopB16Blocks)", "dim3(kFastDf2TopB16Blocks, nd)"),
        "R1_DRAFT_PART_B16_GRID_BAD")
    add("M31_DRAFT_MERGE_B16_MISSING",
        _replace_in_span(base, "draft_fixture",
                         "fast_df2_topk16_merge_b16_kernel<<<", "disabled_merge<<<"),
        "R1_DRAFT_MERGE_B16_MISSING")
    add("M32_DRAFT_OLD_PART_REMOVED",
        _replace_in_span(base, "draft_fixture",
                         "fast_df2_topk16_part_256t_kernel<<<", "disabled_old256<<<"),
        "R1_DRAFT_OLD_PART_REMOVED")
    add("M33_DRAFT_GATE_MISMATCH",
        _replace_in_span(base, "draft_fixture",
                         "if (topk_b16) {\n        fast_df2_topk16_merge_b16_kernel",
                         "if (true) {\n        fast_df2_topk16_merge_b16_kernel"),
        "R1_DRAFT_GATE_MISMATCH")
    add("M34_DRAFT_ENV_CALL_REMOVED",
        _replace_in_span(base, "draft_fixture",
                         "const bool topk_b16 = musa_fast_df2_topk_b16_enabled();",
                         "const bool topk_b16 = true;"),
        "R1_DRAFT_ENV_MISSING")
    add("M35_DRAFT_MARK_BOUNDARY_BAD",
        _replace_in_span(base, "draft_fixture",
                         "profg.mark(6, st);", "profg.mark(5, st);"),
        "R1_DRAFT_MARK_BOUNDARY_BAD")
    pk36 = extract_kernel(base, "fast_df2_topk16_part_256t_b16_kernel")
    assert pk36 is not None
    add("M36_PART_B16_NEGINF_REMOVED",
        base.replace(pk36, pk36.replace("-INFINITY", "0.0f"), 1),
        "R1_PART_B16_NEGINF_MISSING")
    add("M37_MERGE_B16_KLOOP_REMOVED",
        _replace_in_span(base, "fast_df2_topk16_merge_b16_kernel",
                         "for (int k = 0; k < 16; ++k)", "for (int k = 0; k < 15; ++k)"),
        "R1_MERGE_B16_KLOOP_MISSING")
    add("M38_MERGE_B16_CAND_BASE_BAD",
        _replace_in_span(base, "fast_df2_topk16_merge_b16_kernel",
                         "kFastDf2TopB16Cands", "kFastDf2TopCands"),
        "R1_MERGE_B16_CAND_BASE_BAD")
    add("M39_PART_B16_NEG1_MASK_REMOVED",
        _replace_in_span(base, "fast_df2_topk16_part_256t_b16_kernel",
                         "cidx[o] = (s_prev_v == -INFINITY) ? -1 : s_prev_i;",
                         "cidx[o] = s_prev_i;"),
        "R1_PART_B16_NEG1_SENTINEL_MISSING")
    add("M40_DRAFT_OLD_MERGE_REMOVED",
        _replace_in_span(base, "draft_fixture",
                         "fast_df2_topk16_merge_kernel<<<", "disabled_oldmerge<<<"),
        "R1_DRAFT_OLD_MERGE_REMOVED")
    add("M41_DRAFT_PART_B16_GRID_THREADS_BAD",
        _replace_in_span(base, "draft_fixture",
                         "kFastDf2TopPart256Threads, 0, st>>>(nullptr, n_vocab, cval, cidx);\n    } else if",
                         "128, 0, st>>>(nullptr, n_vocab, cval, cidx);\n    } else if"),
        "R1_DRAFT_PART_B16_GRID_BAD")

    assert len(muts) >= 24
    return muts


# ---------------------------------------------------------------------------
# Unittest suite
# ---------------------------------------------------------------------------

class TestWaveX26bFastDf2TopkB16(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.live_raw = FAST_HIP.read_text()
        cls.live_clean = strip_comments(cls.live_raw)

    def test_r1_static_contract_live(self) -> None:
        errs = audit_r1_static(self.live_raw)
        if errs:
            msg = "\n".join(f"  [{rid}] {desc}" for rid, desc in errs)
            self.fail(f"R1 live static contract failed ({len(errs)} rule(s)):\n{msg}")

    def test_r2_env_fail_closed_cct(self) -> None:
        ok, msg = run_env_cct(self.live_clean)
        self.assertTrue(ok, msg)

    def test_r3_live_oracle_end_to_end_0ulp(self) -> None:
        _, out, err = compile_and_run_oracle(self.live_clean, "live")
        if "ALL_ORACLE_OK" not in out:
            self.fail(f"R3 oracle failed:\nSTDOUT:\n{out[-3000:]}\nSTDERR:\n{err[-3000:]}")
        self.assertIn("NEG_WITNESS_OK", out, f"R3 negative witness failed:\n{out[-2000:]}")
        self.assertRegex(out, r"ALL_ORACLE_OK cases=\d+ blocks=\d+ checks=\d+")
        m = re.search(r"ALL_ORACLE_OK cases=(\d+) blocks=(\d+) checks=(\d+)", out)
        assert m
        self.assertGreaterEqual(int(m.group(1)), len(ORACLE_CASES))
        self.assertGreater(int(m.group(2)), 100)
        self.assertGreater(int(m.group(3)), 5000)

    def test_r4_adversarial_single_fault_mutants(self) -> None:
        base_errs = audit_r1_static(CLEAN_FIXTURE)
        self.assertEqual(base_errs, [],
                         "clean fixture must have zero errors before mutant audit:\n" +
                         "\n".join(f"  {a}: {b}" for a, b in base_errs))
        mutants = _build_mutants(self.live_clean)
        missed: List[str] = []
        for name, src, expected in mutants:
            errs = [c for c, _ in audit_r1_static(src)]
            if expected not in errs:
                missed.append(f"{name}: expected {expected}, got {errs}")
        if missed:
            self.fail(f"R4 missed {len(missed)}/{len(mutants)} mutants:\n" + "\n".join(missed[:30]))
        self.assertGreaterEqual(len(mutants), 24)


if __name__ == "__main__":
    unittest.main(verbosity=2)
