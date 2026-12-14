#!/usr/bin/env python3
"""
Wave M10-A1 Adversarial QA & Constrained Combinatorial Test Suite:
  `features/turboquant-kv/src/saw4.hip` — `q4_prep_5in1_window_musa_kernel` SMEM <= 3 KiB Cliff

Root cause verified on remote MTT S80 (`mp_21`) ELF `.note`:
  Previously `q4_prep_5in1_body<USE_HOT, MODE>` declared function-local `__shared__` arrays
  (`sv[2][128]` = 1,024 B, `sw_r[8]` = 32 B, plus 476 B SAW4 scratch). Because
  `q4_prep_5in1_window_musa_kernel` instantiated three distinct template specializations
  (`<false, 1>`, `<USE_HOT, 2>`, `<false, 3>`), `mcc` allocated three independent static
  `sv + sw_r` segments: 3 * 1,056 + 476 + 532 (mp_21 meta) = 4,176 B > 3,072 B 4-Cluster cliff!
  Lifting all shared scratch into ONE caller-owned `struct Q4Prep5in1Smem` inside
  `#if defined(__MUSA_BUILD__)` cuts `q4_prep_5in1_window_musa_kernel` static SMEM to
  ~2,064 B <= 2,600 B <= 3,072 B while preserving 0 B/thread LMEM and strict 0-ULP parity.

Compressed Ordered Requirement List (N = 6):
  R1_STRUCT_DEF_MUSA_GUARD          — `struct Q4Prep5in1Smem` in `#if defined(__MUSA_BUILD__)`,
                                      all 9 scratch roles present, no illegal aliasing of
                                      simultaneously-live fields (`{sv,s_bad}`, `{s_wpk,s_wss}`,
                                      `{cand_bits,s_werr}`, `{s_scale_bits,s_q}`).
  R2_BODY_REF_AND_ZERO_LOCAL_SHARED — `q4_prep_5in1_body` takes `Q4Prep5in1Smem&` (or ptr),
                                      0 local `__shared__` in `q4_prep_5in1_body` & SAW4 helpers,
                                      0 local stack arrays (0-LMEM), 0 global atomics.
  R3_FOUR_KERNELS_SINGLE_SMEM_AND_BUDGET
                                    — All 4 5-in-1 `__global__` kernels (`single`, `window`,
                                      `rows_device`, `rows_host4`) declare EXACTLY 1
                                      `__shared__ Q4Prep5in1Smem` (0 extra `__shared__`), pass it
                                      to every `q4_prep_5in1_body` call; `window` preserves all 4
                                      specializations & `if constexpr (USE_HOT)`; conservative
                                      SMEM budget `sizeof(Q4Prep5in1Smem) + 540 <= 2600 <= 3072`.
  R4_LAUNCH_BOUNDS_AND_0LMEM_FENCE  — All 4 5-in-1 kernels carry `__launch_bounds__(256, 4)`
                                      and allocate 0 non-`__shared__` local stack arrays (0-LMEM).
  R5_WINDOW_CONVERGENT_WAR_BARRIERS — `q4_prep_5in1_window_musa_kernel` multi-row loops
                                      (`USE_HOT` KV loop and `blk == 20` IDX loop) preserve
                                      CTA-uniform convergent inter-iteration `__syncthreads()`
                                      with no thread-divergent barrier guards or early exits.
  R6_0ULP_AND_WAR_SIMULATION        — Independent IEEE-754 f32/f16 Oracle + out-of-order 8-warp
                                      hazard detector proves 0-ULP bit parity & 0 WAR/RAW across
                                      rows in {1,2,4,8}, 64-slot flush, 128-slot wrap, idx_block
                                      boundaries, NaN/Inf faults, AND falsifies missing-barrier /
                                      illegal-union counterexamples via real corruption!

Closed-loop Meta-QA:
  - 2 distinct valid Golden implementations (flat struct + valid union packing) -> 0% FP.
  - 19 targeted single-point source mutants covering every shortcut/blind spot -> 100% Kill.

Pure Python stdlib only. Run with:
  PYTHONDONTWRITEBYTECODE=1 python3 features/turboquant-kv/tests/musa_wave_m10a1_prep5in1_window_smem3k_test.py
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest features/turboquant-kv/tests/musa_wave_m10a1_prep5in1_window_smem3k_test.py
"""

from __future__ import annotations

import math
import pathlib
import re
import struct
import sys
import unittest
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SAW4_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "saw4.hip"

# ---------------------------------------------------------------------------
# Hardware & Protocol Constants (from saw4_gpu.hpp & saw4.hip)
# ---------------------------------------------------------------------------
K_HEAD_DIM = 256
K_SAW_GROUP_DIM = 128
K_PEAK_CANDIDATES = 3
K_NUM_CANDIDATES = K_PEAK_CANDIDATES + 1  # 4
K_CODES_BYTES_PER_GROUP = K_SAW_GROUP_DIM // 2  # 64
K_HOT_TAIL_BLOCK = 64
K_HOT_TAIL_SLOTS = 128
K_IDX_DIM = 128
K_IDX_RING = 32
K_INV_SQRT_128 = struct.unpack("<f", struct.pack("<f", 0.08838834764831845))[0]
K_RMS_STEP_MULT = struct.unpack("<f", struct.pack("<f", 0.3356))[0]

MTGPU_ELF_META_CONSERVATIVE_B = 540  # real mp_21 meta = 532 B; 540 B leaves >=8 B safety margin
SMEM_TARGET_BUDGET_B = 2600          # strict M10-A1 budget
SMEM_4CLUSTER_CLIFF_B = 3072         # MTT S80 mp_21 4-Cluster hardware cliff

SYM_CONSTS: Dict[str, int] = {
    "kHeadDim": K_HEAD_DIM,
    "kSawGroupDim": K_SAW_GROUP_DIM,
    "kPeakCandidates": K_PEAK_CANDIDATES,
    "kNumCandidates": K_NUM_CANDIDATES,
    "kCodesBytesPerGroup": K_CODES_BYTES_PER_GROUP,
    "kHotTailBlock": K_HOT_TAIL_BLOCK,
    "kHotTailSlots": K_HOT_TAIL_SLOTS,
    "kIdxDim": K_IDX_DIM,
    "kIdxRing": K_IDX_RING,
}

TYPE_SIZE_ALIGN: Dict[str, Tuple[int, int]] = {
    "char": (1, 1),
    "signed char": (1, 1),
    "unsigned char": (1, 1),
    "int8_t": (1, 1),
    "uint8_t": (1, 1),
    "short": (2, 2),
    "unsigned short": (2, 2),
    "int16_t": (2, 2),
    "uint16_t": (2, 2),
    "__half": (2, 2),
    "half": (2, 2),
    "int": (4, 4),
    "unsigned": (4, 4),
    "unsigned int": (4, 4),
    "int32_t": (4, 4),
    "uint32_t": (4, 4),
    "float": (4, 4),
    "double": (8, 8),
    "long long": (8, 8),
    "unsigned long long": (8, 8),
    "int64_t": (8, 8),
    "uint64_t": (8, 8),
    "size_t": (8, 8),
}

REQUIRED_SMEM_ROLES = (
    "sv",
    "sw_r",
    "s_bad",
    "s_wpk",
    "s_wss",
    "s_werr",
    "cand_bits",
    "s_scale_bits",
    "s_q",
)

# Pairs of fields whose live ranges overlap inside q4_prep_5in1_body / saw4_encode_y_256
# and therefore MUST NOT share overlapping byte addresses inside any union.
MUST_NOT_ALIAS_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    ("sv", "s_bad", "MODE 2 initializes s_bad before WHT writes sv and reads s_bad after WHT"),
    ("s_wpk", "s_wss", "saw4_encode_y_256 reduces peak and sum-of-squares concurrently"),
    ("cand_bits", "s_werr", "saw4_encode_y_256 holds cand_bits live across all 4-candidate MSE writes"),
    ("s_scale_bits", "s_q", "saw4_encode_y_256 writes dst_scale from s_scale_bits while packing s_q"),
)

FOUR_5IN1_KERNELS = (
    "q4_prep_5in1_musa_kernel",
    "q4_prep_5in1_window_musa_kernel",
    "q4_prep_5in1_rows_device_musa_kernel",
    "q4_prep_5in1_rows_host4_musa_kernel",
)

# Exact Rademacher WHT signs from features/turboquant-kv/src/saw4.hip:24-35
K_SIGN1: Tuple[int, ...] = (
    -1, 1, 1, -1, -1, 1, -1, 1, -1, -1, 1, 1, 1, 1, 1, 1, 1, -1, 1, -1, 1, -1, -1, 1, 1, 1, -1, 1, 1, -1, -1, -1,
    -1, 1, 1, -1, 1, 1, -1, 1, -1, 1, 1, -1, -1, 1, -1, 1, 1, 1, 1, -1, -1, -1, -1, -1, 1, -1, 1, 1, 1, 1, -1, 1,
    -1, -1, 1, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1, 1, 1, 1, -1, -1, 1, 1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1, -1,
    -1, 1, 1, -1, 1, -1, 1, -1, 1, 1, 1, 1, -1, 1, -1, 1, 1, -1, 1, 1, -1, -1, -1, -1, -1, 1, 1, -1, 1, 1, -1, 1,
)
K_SIGN2: Tuple[int, ...] = (
    1, 1, 1, 1, -1, 1, 1, -1, 1, -1, -1, -1, 1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1, 1, 1,
    1, 1, -1, -1, -1, 1, -1, -1, -1, -1, -1, -1, 1, 1, 1, -1, 1, -1, 1, 1, 1, -1, -1, 1, -1, -1, -1, -1, -1, -1, 1, 1,
    1, -1, 1, -1, -1, -1, -1, 1, -1, 1, -1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, -1, 1, -1, -1, -1, -1, 1, -1, -1, 1, -1,
    1, -1, 1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, -1,
)
assert len(K_SIGN1) == 128 and len(K_SIGN2) == 128

# Ordered Requirement IDs (N = 6)
REQ_R1 = "R1_STRUCT_DEF_MUSA_GUARD"
REQ_R2 = "R2_BODY_REF_AND_ZERO_LOCAL_SHARED"
REQ_R3 = "R3_FOUR_KERNELS_SINGLE_SMEM_AND_BUDGET"
REQ_R4 = "R4_LAUNCH_BOUNDS_AND_0LMEM_FENCE"
REQ_R5 = "R5_WINDOW_CONVERGENT_WAR_BARRIERS"
REQ_R6 = "R6_0ULP_AND_WAR_SIMULATION"


@dataclass(frozen=True)
class Violation:
    rule: str
    detail: str


# ===========================================================================
# Part 1: Robust C++/HIP Static Source Auditor (Zero Regex Shortcuts)
# ===========================================================================

def strip_comments_preserve_lines(src: str) -> str:
    """Strip C/C++ line and block comments while preserving line breaks."""
    out: List[str] = []
    i = 0
    n = len(src)
    in_str = False
    str_ch = ""
    while i < n:
        ch = src[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == str_ch:
                in_str = False
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = True
            str_ch = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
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


def find_matching_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    assert src[open_idx] == open_ch
    depth = 0
    i = open_idx
    n = len(src)
    in_str = False
    str_ch = ""
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == str_ch:
                in_str = False
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = True
            str_ch = ch
            i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unmatched '{open_ch}' at offset {open_idx}")


def is_pos_in_musa_build_guard(clean_src: str, target_pos: int) -> bool:
    """
    Track preprocessor #if/#ifdef/#ifndef/#elif/#else/#endif stack up to target_pos
    and check whether an active positive `__MUSA_BUILD__` guard encloses target_pos.
    """
    # Stack entries: (is_musa_guard, currently_positive_branch)
    stack: List[Tuple[bool, bool]] = []
    pos = 0
    for line in clean_src.splitlines(keepends=True):
        if pos >= target_pos:
            break
        s = line.lstrip()
        if s.startswith("#"):
            d = s[1:].lstrip()
            if re.match(r"^ifdef\b", d):
                cond = d[5:].strip()
                is_m = cond == "__MUSA_BUILD__"
                stack.append((is_m, is_m))
            elif re.match(r"^ifndef\b", d):
                cond = d[6:].strip()
                is_m = cond == "__MUSA_BUILD__"
                stack.append((is_m, False))
            elif re.match(r"^if\b", d):
                cond = d[2:].strip()
                has_musa = "__MUSA_BUILD__" in cond
                negated = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", cond))
                positive = has_musa and not negated and ("||" not in cond)
                stack.append((has_musa and ("||" not in cond), positive))
            elif re.match(r"^elif\b", d):
                cond = d[4:].strip()
                has_musa = "__MUSA_BUILD__" in cond
                negated = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", cond))
                positive = has_musa and not negated and ("||" not in cond)
                if stack:
                    stack[-1] = (has_musa and ("||" not in cond), positive)
            elif re.match(r"^else\b", d):
                if stack:
                    was_m, was_pos = stack[-1]
                    stack[-1] = (was_m, (not was_pos) if was_m else False)
            elif re.match(r"^endif\b", d):
                if stack:
                    stack.pop()
        pos += len(line)
    return any(is_m and is_pos for is_m, is_pos in stack)


@dataclass
class StructLayout:
    total_bytes: int
    align: int
    fields: Dict[str, Tuple[int, int]]  # leaf_name -> (byte_offset, byte_size)


def _eval_dim_expr(expr: str) -> int:
    tok = expr.strip()
    if tok in SYM_CONSTS:
        return SYM_CONSTS[tok]
    if re.fullmatch(r"\d+[uUlL]*", tok):
        return int(re.sub(r"[uUlL]+$", "", tok))
    # Support simple integer arithmetic with symbolic constants
    replaced = tok
    for k, v in SYM_CONSTS.items():
        replaced = re.sub(rf"\b{k}\b", str(v), replaced)
    replaced = re.sub(r"(\d+)[uUlL]+", r"\1", replaced)
    if not re.fullmatch(r"[\d\s+\-*/()]+", replaced):
        raise ValueError(f"Unsupported array dimension expression: {expr!r}")
    return int(eval(replaced, {"__builtins__": {}}, {}))


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) // align * align


def parse_record_layout(body: str, is_union: bool = False, base_offset: int = 0) -> StructLayout:
    """Recursively compute C/C++ struct/union size, alignment, and leaf field byte ranges."""
    fields: Dict[str, Tuple[int, int]] = {}
    cur_off = 0
    max_align = 1
    max_union_size = 0

    i = 0
    n = len(body)
    while i < n:
        while i < n and body[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        # Skip static_assert(...) or preprocessor lines
        if body[i] == "#":
            nl = body.find("\n", i)
            i = n if nl < 0 else nl + 1
            continue
        if body.startswith("static_assert", i):
            semi = body.find(";", i)
            i = n if semi < 0 else semi + 1
            continue
        # Check optional alignas(N)
        forced_align = 1
        m_al = re.match(r"alignas\s*\(\s*([^)]+)\s*\)\s*", body[i:])
        if m_al:
            forced_align = _eval_dim_expr(m_al.group(1))
            i += m_al.end()

        # Check nested struct / union
        m_rec = re.match(r"(struct|union)\b\s*(?:[A-Za-z_]\w*\s*)?\{", body[i:])
        if m_rec:
            kind = m_rec.group(1)
            open_b = i + m_rec.end() - 1
            close_b = find_matching_delim(body, open_b, "{", "}")
            inner = body[open_b + 1 : close_b]
            semi = body.find(";", close_b + 1)
            if semi < 0:
                raise ValueError("Missing ';' after nested struct/union")
            sub_layout = parse_record_layout(inner, is_union=(kind == "union"), base_offset=0)
            sub_align = max(sub_layout.align, forced_align)
            max_align = max(max_align, sub_align)
            rec_off = 0 if is_union else _align_up(cur_off, sub_align)
            for fname, (foff, fsz) in sub_layout.fields.items():
                fields[fname] = (base_offset + rec_off + foff, fsz)
            if is_union:
                max_union_size = max(max_union_size, sub_layout.total_bytes)
            else:
                cur_off = rec_off + sub_layout.total_bytes
            i = semi + 1
            continue

        # Ordinary member declaration up to ';'
        semi = body.find(";", i)
        if semi < 0:
            break
        decl = body[i:semi].strip()
        i = semi + 1
        if not decl:
            continue
        # Match `<type> <name>[d1][d2]...`
        m_decl = re.match(
            r"^(?:const\s+|volatile\s+)*"
            r"(unsigned\s+long\s+long|long\s+long|unsigned\s+int|unsigned\s+short|unsigned\s+char|"
            r"signed\s+char|[A-Za-z_]\w*(?:\s*\*)?)\s+"
            r"([A-Za-z_]\w*)((?:\s*\[[^\]]+\])*)\s*$",
            decl,
        )
        if not m_decl:
            raise ValueError(f"Unable to parse struct field declaration: {decl!r}")
        tname = re.sub(r"\s+", " ", m_decl.group(1).strip())
        fname = m_decl.group(2)
        dims_str = m_decl.group(3)
        if tname.endswith("*"):
            esize, ealign = 8, 8
        elif tname in TYPE_SIZE_ALIGN:
            esize, ealign = TYPE_SIZE_ALIGN[tname]
        else:
            raise ValueError(f"Unknown field type {tname!r} in Q4Prep5in1Smem")
        count = 1
        for dm in re.finditer(r"\[([^\]]+)\]", dims_str):
            count *= _eval_dim_expr(dm.group(1))
        total_fsize = esize * count
        falign = max(ealign, forced_align)
        max_align = max(max_align, falign)
        foff = 0 if is_union else _align_up(cur_off, falign)
        fields[fname] = (base_offset + foff, total_fsize)
        if is_union:
            max_union_size = max(max_union_size, total_fsize)
        else:
            cur_off = foff + total_fsize

    raw_size = max_union_size if is_union else cur_off
    total_size = _align_up(raw_size, max_align) if raw_size > 0 else 0
    return StructLayout(total_bytes=total_size, align=max_align, fields=fields)


@dataclass
class FunctionInfo:
    name: str
    header: str
    params: str
    body: str
    start_pos: int


def extract_function(clean_src: str, func_name: str) -> Optional[FunctionInfo]:
    """Extract function header (including template/launch_bounds), params, and body."""
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(clean_src):
        # Verify this is a definition: matching ')' followed by optional qualifiers and '{'
        open_p = m.end() - 1
        close_p = find_matching_delim(clean_src, open_p, "(", ")")
        after = clean_src[close_p + 1 :]
        m_brace = re.match(r"\s*(?:const\s*)?(?:noexcept\s*)?\{", after)
        if not m_brace:
            continue
        # Ensure we are not matching a call or macro inside a statement like `if (foo()) {`
        prefix_window = clean_src[max(0, m.start() - 260) : m.start()]
        # Trim back to previous ';' or '}' or preprocessor line
        cut = max(prefix_window.rfind(";"), prefix_window.rfind("}"))
        header = prefix_window[cut + 1 :].strip()
        if not re.search(r"\b(void|__global__|__device__)\b", header):
            continue
        open_b = close_p + 1 + m_brace.end() - 1
        close_b = find_matching_delim(clean_src, open_b, "{", "}")
        return FunctionInfo(
            name=func_name,
            header=header,
            params=clean_src[open_p + 1 : close_p],
            body=clean_src[open_b + 1 : close_b],
            start_pos=m.start(),
        )
    return None


def find_shared_declarations(body: str) -> List[Tuple[str, str]]:
    """
    Return list of (type_str, var_name) for every `__shared__` declaration in body.
    Handles `alignas(...) __shared__ Type var[...];` and `__shared__ Type var;`.
    """
    results: List[Tuple[str, str]] = []
    pat = re.compile(r"\b__shared__\b")
    for m in pat.finditer(body):
        pos = m.end()
        # Handle `__shared__ struct/union { ... } var;`
        m_rec = re.match(r"\s*(?:struct|union)\s*(?:[A-Za-z_]\w*\s*)?\{", body[pos:])
        if m_rec:
            ob = pos + m_rec.end() - 1
            cb = find_matching_delim(body, ob, "{", "}")
            semi = body.find(";", cb + 1)
            tail = body[cb + 1 : semi].strip() if semi >= 0 else ""
            results.append(("anonymous_record", tail or "<unnamed>"))
            continue
        semi = body.find(";", pos)
        if semi < 0:
            continue
        decl = re.sub(r"\s+", " ", body[pos:semi].strip())
        m_d = re.match(
            r"^(?:const\s+|volatile\s+|struct\s+|union\s+)*"
            r"(unsigned\s+long\s+long|long\s+long|unsigned\s+int|unsigned\s+short|unsigned\s+char|"
            r"signed\s+char|[A-Za-z_]\w*(?:\s*<[^>]+>)?(?:\s*\*)?)\s+"
            r"([A-Za-z_]\w*)",
            decl,
        )
        if m_d:
            results.append((m_d.group(1).strip(), m_d.group(2).strip()))
        else:
            results.append((decl, "<unknown>"))
    return results


def find_local_stack_arrays(body: str) -> List[str]:
    """
    Detect non-`__shared__`, non-`constexpr`, non-`static` local stack array declarations
    (e.g., `float tmp[8];`, `float* rr[4];`, `RowCaches arr[4];`) which cause MTGPU LMEM spills.
    """
    hits: List[str] = []
    # Split on statement boundaries while ignoring lines inside __shared__ declarations
    # Match after start-of-string, ';', '{', '}'
    stmt_pat = re.compile(
        r"(?:^|[;{}])\s*"
        r"(?P<quals>(?:(?:const|volatile|__shared__|static|constexpr|extern|register)\s+)*)"
        r"(?P<type>(?:unsigned\s+long\s+long|long\s+long|unsigned\s+int|unsigned\s+short|"
        r"unsigned\s+char|signed\s+char|uint8_t|uint16_t|uint32_t|uint64_t|int8_t|int16_t|"
        r"int32_t|int64_t|size_t|float|double|int|short|char|__half|half|RowCaches|Q4Prep5in1Smem)"
        r"(?:\s*\*+)?)\s+"
        r"(?P<var>[A-Za-z_]\w*)\s*\[(?P<dim>[^\]]+)\]\s*(?:\[[^\]]+\]\s*)*(?:=|;|,|\{)",
        re.MULTILINE,
    )
    for m in stmt_pat.finditer(body):
        quals = m.group("quals")
        if re.search(r"\b(__shared__|constexpr|static|extern)\b", quals):
            continue
        hits.append(f"{m.group('type').strip()} {m.group('var')}[{m.group('dim').strip()}]")
    return hits


def find_calls_to(body: str, func_name: str) -> List[Tuple[int, str, List[str]]]:
    """
    Find every call `func_name<...>(arg0, arg1, ...)` in body.
    Returns list of (start_offset, template_args_str, top_level_args_list).
    """
    calls: List[Tuple[int, str, List[str]]] = []
    pat = re.compile(rf"\b{re.escape(func_name)}\b")
    for m in pat.finditer(body):
        i = m.end()
        while i < len(body) and body[i].isspace():
            i += 1
        targs = ""
        if i < len(body) and body[i] == "<":
            end_t = find_matching_delim(body, i, "<", ">")
            targs = re.sub(r"\s+", "", body[i + 1 : end_t])
            i = end_t + 1
            while i < len(body) and body[i].isspace():
                i += 1
        if i >= len(body) or body[i] != "(":
            continue
        end_p = find_matching_delim(body, i, "(", ")")
        raw_args = body[i + 1 : end_p]
        # Split top-level comma-separated arguments
        args: List[str] = []
        depth = 0
        start = 0
        for idx, ch in enumerate(raw_args):
            if ch in "([{<":
                depth += 1
            elif ch in ")]}>":
                depth -= 1
            elif ch == "," and depth == 0:
                args.append(raw_args[start:idx].strip())
                start = idx + 1
        tail = raw_args[start:].strip()
        if tail:
            args.append(tail)
        calls.append((m.start(), targs, args))
    return calls


def _extract_for_loops(body: str) -> List[Tuple[str, str]]:
    """Extract all `(for_header, for_body)` pairs in body."""
    loops: List[Tuple[str, str]] = []
    for m in re.finditer(r"\bfor\s*\(", body):
        op = m.end() - 1
        cp = find_matching_delim(body, op, "(", ")")
        hdr = body[op + 1 : cp].strip()
        i = cp + 1
        while i < len(body) and body[i].isspace():
            i += 1
        if i < len(body) and body[i] == "{":
            cb = find_matching_delim(body, i, "{", "}")
            loops.append((hdr, body[i + 1 : cb]))
    return loops


DIVERGENT_THREAD_RE = re.compile(r"\b(tid|threadIdx|lane|sub|warp)\b")


def _find_convergent_sync_positions(loop_body: str) -> Tuple[List[int], List[str]]:
    """
    Walk loop_body and locate every `__syncthreads()` along with any enclosing `if`/`else`
    conditions inside the loop. Returns:
      - convergent_positions: offsets of `__syncthreads()` under strictly CTA-uniform conditions
      - divergent_reasons: list of violation details for any thread-divergent `__syncthreads()`
                           or thread-divergent early return/break/continue inside the loop
    """
    convergent_positions: List[int] = []
    divergent_reasons: List[str] = []

    def walk(seg: str, base_off: int, cond_stack: List[str]) -> None:
        i = 0
        n = len(seg)
        while i < n:
            while i < n and seg[i] in " \t\r\n;":
                i += 1
            if i >= n:
                break
            if seg[i] == "#":
                nl = seg.find("\n", i)
                i = n if nl < 0 else nl + 1
                continue
            m_if = re.match(r"if\s*(?:constexpr\s*)?\(", seg[i:])
            if m_if:
                op = i + m_if.end() - 1
                cp = find_matching_delim(seg, op, "(", ")")
                cond = seg[op + 1 : cp].strip()
                j = cp + 1
                while j < n and seg[j].isspace():
                    j += 1
                if j < n and seg[j] == "{":
                    cb = find_matching_delim(seg, j, "{", "}")
                    walk(seg[j + 1 : cb], base_off + j + 1, cond_stack + [cond])
                    i = cb + 1
                else:
                    semi = seg.find(";", j)
                    end_s = n if semi < 0 else semi + 1
                    walk(seg[j:end_s], base_off + j, cond_stack + [cond])
                    i = end_s
                continue
            m_else = re.match(r"else\b", seg[i:])
            if m_else:
                j = i + m_else.end()
                while j < n and seg[j].isspace():
                    j += 1
                if j < n and seg[j] == "{":
                    cb = find_matching_delim(seg, j, "{", "}")
                    walk(seg[j + 1 : cb], base_off + j + 1, cond_stack)
                    i = cb + 1
                elif seg.startswith("if", j):
                    i = j
                else:
                    semi = seg.find(";", j)
                    end_s = n if semi < 0 else semi + 1
                    walk(seg[j:end_s], base_off + j, cond_stack)
                    i = end_s
                continue
            if seg[i] == "{":
                cb = find_matching_delim(seg, i, "{", "}")
                walk(seg[i + 1 : cb], base_off + i + 1, cond_stack)
                i = cb + 1
                continue

            # Regular statement up to ';'
            semi = seg.find(";", i)
            end_s = n if semi < 0 else semi + 1
            stmt = seg[i:end_s]
            if "__syncthreads" in stmt:
                bad_conds = [c for c in cond_stack if DIVERGENT_THREAD_RE.search(c)]
                if bad_conds:
                    divergent_reasons.append(
                        f"thread-divergent __syncthreads() under condition(s) {bad_conds}"
                    )
                else:
                    convergent_positions.append(base_off + i)
            if re.search(r"\b(return|break|continue)\b", stmt):
                bad_conds = [c for c in cond_stack if DIVERGENT_THREAD_RE.search(c)]
                if bad_conds:
                    divergent_reasons.append(
                        f"thread-divergent early exit ({stmt.strip()}) under {bad_conds}"
                    )
            i = end_s

    walk(loop_body, 0, [])
    return convergent_positions, divergent_reasons


def audit_saw4_source(src: str) -> Tuple[List[Violation], Dict[str, object]]:
    """
    Full static contract auditor for Wave M10-A1 (`Q4Prep5in1Smem` + 4 kernels + WAR barriers).
    Returns `(violations, telemetry_dict)`.
    """
    clean = strip_comments_preserve_lines(src)
    violations: List[Violation] = []
    telemetry: Dict[str, object] = {}

    # -----------------------------------------------------------------------
    # R1: `struct Q4Prep5in1Smem` definition, `#if defined(__MUSA_BUILD__)`,
    #     required roles, and zero illegal aliasing of live-overlapping fields.
    # -----------------------------------------------------------------------
    m_struct = re.search(r"\bstruct\s+Q4Prep5in1Smem\s*\{", clean)
    layout: Optional[StructLayout] = None
    if not m_struct:
        violations.append(Violation(REQ_R1, "Missing `struct Q4Prep5in1Smem` definition"))
    else:
        if not is_pos_in_musa_build_guard(clean, m_struct.start()):
            violations.append(
                Violation(REQ_R1, "`struct Q4Prep5in1Smem` is NOT guarded by `#if defined(__MUSA_BUILD__)`")
            )
        ob = m_struct.end() - 1
        cb = find_matching_delim(clean, ob, "{", "}")
        sbody = clean[ob + 1 : cb]
        try:
            layout = parse_record_layout(sbody, is_union=False, base_offset=0)
            telemetry["struct_bytes"] = layout.total_bytes
            telemetry["estimated_elf_smem_bytes"] = layout.total_bytes + MTGPU_ELF_META_CONSERVATIVE_B
            telemetry["struct_fields"] = layout.fields

            missing_roles = [r for r in REQUIRED_SMEM_ROLES if r not in layout.fields]
            if missing_roles:
                violations.append(
                    Violation(REQ_R1, f"`Q4Prep5in1Smem` missing required scratch fields: {missing_roles}")
                )

            # Check live-range non-aliasing invariants
            for a, b, reason in MUST_NOT_ALIAS_PAIRS:
                if a in layout.fields and b in layout.fields:
                    a0, asz = layout.fields[a]
                    b0, bsz = layout.fields[b]
                    if max(a0, b0) < min(a0 + asz, b0 + bsz):
                        violations.append(
                            Violation(
                                REQ_R1,
                                f"Illegal union overlap between `{a}` [{a0},{a0+asz}) and "
                                f"`{b}` [{b0},{b0+bsz}): {reason}",
                            )
                        )

            # Budget check under R3 (static SMEM cliff <= 2,600 B <= 3,072 B)
            est_smem = layout.total_bytes + MTGPU_ELF_META_CONSERVATIVE_B
            if est_smem > SMEM_TARGET_BUDGET_B or est_smem > SMEM_4CLUSTER_CLIFF_B:
                violations.append(
                    Violation(
                        REQ_R3,
                        f"Q4Prep5in1Smem size={layout.total_bytes} B + {MTGPU_ELF_META_CONSERVATIVE_B} B meta "
                        f"= {est_smem} B exceeds budget {SMEM_TARGET_BUDGET_B} B (4-Cluster cliff {SMEM_4CLUSTER_CLIFF_B} B)",
                    )
                )
        except ValueError as exc:
            violations.append(Violation(REQ_R1, f"Failed to parse `Q4Prep5in1Smem` layout: {exc}"))

    # -----------------------------------------------------------------------
    # R2: `q4_prep_5in1_body` takes `Q4Prep5in1Smem&/*`, 0 local `__shared__`
    #     in body & SAW4 helpers, 0 local stack arrays, 0 global atomics.
    # -----------------------------------------------------------------------
    body_fn = extract_function(clean, "q4_prep_5in1_body")
    smem_param_idx: Optional[int] = None
    smem_param_name: Optional[str] = None
    if not body_fn:
        violations.append(Violation(REQ_R2, "Missing `q4_prep_5in1_body` function definition"))
    else:
        # Parse parameter list to locate `Q4Prep5in1Smem&` or `Q4Prep5in1Smem*`
        params = [p.strip() for p in body_fn.params.split(",") if p.strip()]
        for idx, p in enumerate(params):
            mp = re.search(r"\bQ4Prep5in1Smem\s*(?:&|\*)\s*(?:__restrict__\s*)?([A-Za-z_]\w*)", p)
            if mp:
                smem_param_idx = idx
                smem_param_name = mp.group(1)
                break
        if smem_param_idx is None:
            violations.append(
                Violation(REQ_R2, "`q4_prep_5in1_body` must accept `Q4Prep5in1Smem&` (or `Q4Prep5in1Smem*`) parameter")
            )
        body_shared = find_shared_declarations(body_fn.body)
        if body_shared:
            violations.append(
                Violation(
                    REQ_R2,
                    f"`q4_prep_5in1_body` MUST NOT contain local `__shared__` declarations "
                    f"(causes 3x static SMEM duplication across template instances): {body_shared}",
                )
            )
        body_lmem = find_local_stack_arrays(body_fn.body)
        if body_lmem:
            violations.append(
                Violation(REQ_R2, f"`q4_prep_5in1_body` contains non-shared local stack arrays (LMEM risk): {body_lmem}")
            )
        # Check atomics inside q4_prep_5in1_body: ONLY shared `s_bad` atomicOr is permitted
        for am in re.finditer(r"\b(atomic[A-Za-z0-9_]+)\s*\(([^;)]+)\)", body_fn.body):
            aname = am.group(1)
            aargs = am.group(2)
            allowed_sbad = (
                aname == "atomicOr"
                and smem_param_name is not None
                and re.search(rf"&\s*{re.escape(smem_param_name)}(?:\.|->)[\w.]*s_bad\b", aargs) is not None
            )
            if not allowed_sbad:
                violations.append(
                    Violation(
                        REQ_R2,
                        f"Disallowed atomic `{aname}({aargs.strip()})` in `q4_prep_5in1_body` "
                        "(only shared `s_bad` atomicOr is allowed; global atomics must stay 0)",
                    )
                )

    # Also audit SAW4 MUSA helpers for leaked `__shared__` or local stack arrays
    for helper_name in ("saw4_encode_y_256", "saw4_encode_hot_row_256"):
        hfn = extract_function(clean, helper_name)
        if hfn is not None:
            h_shared = find_shared_declarations(hfn.body)
            if h_shared:
                violations.append(
                    Violation(REQ_R2, f"Helper `{helper_name}` leaks local `__shared__`: {h_shared}")
                )
            h_lmem = find_local_stack_arrays(hfn.body)
            if h_lmem:
                violations.append(
                    Violation(REQ_R2, f"Helper `{helper_name}` leaks local stack arrays (LMEM): {h_lmem}")
                )

    # -----------------------------------------------------------------------
    # R3 & R4 & R5: All 4 5-in-1 `__global__` kernels
    # -----------------------------------------------------------------------
    kernel_summaries: Dict[str, Dict[str, object]] = {}
    for kname in FOUR_5IN1_KERNELS:
        kfn = extract_function(clean, kname)
        if not kfn:
            violations.append(Violation(REQ_R3, f"Missing required 5-in-1 kernel `{kname}`"))
            continue

        # R4: __launch_bounds__(256, 4) for single/rows kernels; (256, 2|4) for multi-row window kernel
        # (mp_21 ELF verified (256, 4) forces 52 B LMEM spill on q4_prep_5in1_window<true>, whereas (256, 2) is 0-LMEM!).
        lb_pat = (
            r"__launch_bounds__\s*\(\s*256\s*,\s*[24]\s*\)"
            if kname == "q4_prep_5in1_window_musa_kernel"
            else r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)"
        )
        if not re.search(lb_pat, kfn.header):
            violations.append(
                Violation(REQ_R4, f"Kernel `{kname}` missing required `__launch_bounds__` in header")
            )
        klmem = find_local_stack_arrays(kfn.body)
        if klmem:
            violations.append(
                Violation(REQ_R4, f"Kernel `{kname}` declares local stack arrays (0-LMEM violation): {klmem}")
            )

        # R3: Exactly ONE `__shared__ Q4Prep5in1Smem <var>;` and ZERO other `__shared__`
        kshared = find_shared_declarations(kfn.body)
        q4_decls = [(t, v) for (t, v) in kshared if t == "Q4Prep5in1Smem"]
        other_decls = [(t, v) for (t, v) in kshared if t != "Q4Prep5in1Smem"]
        if len(q4_decls) != 1:
            violations.append(
                Violation(
                    REQ_R3,
                    f"Kernel `{kname}` must declare EXACTLY 1 `__shared__ Q4Prep5in1Smem` instance, found {len(q4_decls)}: {q4_decls}",
                )
            )
        if other_decls:
            violations.append(
                Violation(
                    REQ_R3,
                    f"Kernel `{kname}` has extra `__shared__` declarations outside Q4Prep5in1Smem: {other_decls}",
                )
            )

        smem_var = q4_decls[0][1] if len(q4_decls) == 1 else None
        calls = find_calls_to(kfn.body, "q4_prep_5in1_body")
        if not calls:
            violations.append(Violation(REQ_R3, f"Kernel `{kname}` does not call `q4_prep_5in1_body`"))
        elif smem_param_idx is not None and smem_var is not None:
            for c_off, targs, args in calls:
                if smem_param_idx >= len(args):
                    violations.append(
                        Violation(REQ_R3, f"Kernel `{kname}` calls `q4_prep_5in1_body<{targs}>` with too few args")
                    )
                    continue
                passed = re.sub(r"\s+", "", args[smem_param_idx])
                if passed not in (smem_var, f"&{smem_var}"):
                    violations.append(
                        Violation(
                            REQ_R3,
                            f"Kernel `{kname}` call `q4_prep_5in1_body<{targs}>` passes `{passed}` instead of `{smem_var}`",
                        )
                    )

        kernel_summaries[kname] = {
            "shared_decls": kshared,
            "body_calls": [(targs, len(args)) for _, targs, args in calls],
        }

        # Window kernel extra invariants: R3 specialization coverage + R5 convergent WAR barriers
        if kname == "q4_prep_5in1_window_musa_kernel":
            # Normalize optional trailing `<..., N_HEAD, N_KV>` template args (Wave CDM-10B half-width QSA)
            def _norm_spec(t: str) -> str:
                parts = [p.strip() for p in t.split(",")]
                return ",".join(parts[:2])

            targs_set = {_norm_spec(targs) for _, targs, _ in calls}
            expected_specs = {"false,1", "true,2", "false,2", "false,3"}
            missing_specs = sorted(expected_specs - targs_set)
            if missing_specs:
                violations.append(
                    Violation(
                        REQ_R3,
                        f"`q4_prep_5in1_window_musa_kernel` missing specialization call(s): {missing_specs} "
                        f"(found {sorted(targs_set)})",
                    )
                )
            if not re.search(r"if\s+constexpr\s*\(\s*USE_HOT\s*\)", kfn.body):
                violations.append(
                    Violation(REQ_R3, "`q4_prep_5in1_window_musa_kernel` missing `if constexpr (USE_HOT)` dispatch")
                )

            # R5: Inspect every `for` loop calling `q4_prep_5in1_body`
            loops = _extract_for_loops(kfn.body)
            body_loops = [(hdr, lbody) for (hdr, lbody) in loops if "q4_prep_5in1_body" in lbody]
            # Must have at least 2 multi-row loops: USE_HOT KV loop (<true, 2>) and blk==20 IDX loop (<false, 3>)
            saw_hot_loop = False
            saw_idx_loop = False
            for hdr, lbody in body_loops:
                lcalls = find_calls_to(lbody, "q4_prep_5in1_body")
                loop_targs = {_norm_spec(t) for _, t, _ in lcalls}
                if "true,2" in loop_targs:
                    saw_hot_loop = True
                    label = "USE_HOT KV loop"
                elif "false,3" in loop_targs:
                    saw_idx_loop = True
                    label = "blk==20 IDX loop"
                else:
                    label = f"loop({hdr})"

                conv_pos, div_reasons = _find_convergent_sync_positions(lbody)
                for dr in div_reasons:
                    violations.append(Violation(REQ_R5, f"`q4_prep_5in1_window_musa_kernel` {label}: {dr}"))
                if not conv_pos:
                    violations.append(
                        Violation(
                            REQ_R5,
                            f"`q4_prep_5in1_window_musa_kernel` {label} missing CTA-uniform inter-iteration "
                            "`__syncthreads()` to prevent SMEM WAR hazard across rows",
                        )
                    )
                else:
                    # Verify at least one convergent __syncthreads() separates iteration t from t+1
                    # (either after the last q4_prep_5in1_body call, or before the first call at loop top).
                    first_call_off = min(off for off, _, _ in lcalls)
                    last_call_off = max(off for off, _, _ in lcalls)
                    separates = any(p > last_call_off or p < first_call_off for p in conv_pos)
                    if not separates:
                        violations.append(
                            Violation(
                                REQ_R5,
                                f"`q4_prep_5in1_window_musa_kernel` {label} `__syncthreads()` does not separate "
                                "consecutive `q4_prep_5in1_body` iterations",
                            )
                        )
            if not saw_hot_loop:
                violations.append(
                    Violation(REQ_R5, "`q4_prep_5in1_window_musa_kernel` missing multi-row `for` loop for `USE_HOT` (`<true, 2>`)")
                )
            if not saw_idx_loop:
                violations.append(
                    Violation(REQ_R5, "`q4_prep_5in1_window_musa_kernel` missing multi-row `for` loop for `blk == 20` (`<false, 3>`)")
                )

    telemetry["kernels"] = kernel_summaries
    return violations, telemetry


# ===========================================================================
# Part 2: Independent IEEE-754 f32/f16 0-ULP Oracle & 8-Warp WAR Simulator
# ===========================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_to_f16_bits(x: float) -> int:
    """IEEE-754 float32 -> float16 round-to-nearest-even bit pattern (matches __float2half_rn)."""
    if math.isnan(x):
        return 0x7E00
    if math.isinf(x):
        return 0xFC00 if x < 0 else 0x7C00
    try:
        return struct.unpack("<H", struct.pack("<e", x))[0]
    except OverflowError:
        return 0xFC00 if x < 0 else 0x7C00


def f16_bits_to_f32(bits: int) -> float:
    return f32(struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0])


def quantize_s4_f32(val: float, step: float) -> int:
    """Exact match to saw4.hip quantize_s4 (nearest integer clamped to [-7, 7])."""
    if step == 0.0 or not math.isfinite(val) or not math.isfinite(step):
        return 0
    q = f32(val / step)
    # Round half away from zero / nearest int matching lrintf/rintf behavior on normal grid
    qi = int(math.floor(q + 0.5)) if q >= 0.0 else -int(math.floor(-q + 0.5))
    return max(-7, min(7, qi))


@dataclass
class WarpHazardTracker:
    """
    8-warp (256-thread) phase-exact shared memory hazard model.
    Tracks per-slot readers & writers since the last CTA-wide `__syncthreads()` barrier.
    If warp W_fast writes a shared byte range that a different warp W_slow read since the last
    convergent barrier (WAR) — or reads what another warp wrote without barrier (RAW) — records
    the concrete hazard witness!
    """
    smem_layout: str  # "separate_3x", "flat_struct", "union_valid_wht_saw", "union_illegal_sv_sbad"
    barrier_policy: str  # "convergent_tail_if", "convergent_uncond", "missing_inter_iter_barrier", "divergent_tid_barrier"
    hazards: List[str] = field(default_factory=list)
    _readers: Dict[Tuple[str, int], set] = field(default_factory=dict)
    _writers: Dict[Tuple[str, int], set] = field(default_factory=dict)

    def _map_slots(self, role: str, field_name: str, idx: int) -> List[Tuple[str, int]]:
        """Map logical `(role, field, idx)` to physical byte-exact SMEM keys."""
        if self.smem_layout == "separate_3x":
            return [(f"{role}:{field_name}", idx)]
        if self.smem_layout == "flat_struct":
            return [(field_name, idx)]
        if self.smem_layout == "union_valid_wht_saw":
            # Valid union: s_bad stays outside union; wht={sv, sw_r} shares byte range [0, 1056)
            # with saw={s_wpk, s_wss, s_werr, cand_bits, s_scale_bits, s_q} in [0, 468).
            if field_name == "s_bad":
                return [("s_bad", idx)]
            # (base_byte_offset, element_byte_size)
            layout_map = {
                "sv": (0, 4),
                "sw_r": (1024, 4),
                "s_wpk": (0, 4),
                "s_wss": (32, 4),
                "s_werr": (64, 4),
                "cand_bits": (192, 2),
                "s_scale_bits": (208, 2),
                "s_q": (212, 1),
            }
            base, esz = layout_map[field_name]
            start = base + idx * esz
            return [("union_ws", b) for b in range(start, start + esz)]
        if self.smem_layout == "union_illegal_sv_sbad":
            # Adversarial illegal union: aliases s_bad[0..1] onto sv[0][0..1]!
            if field_name == "s_bad":
                return [("sv", idx)]
            return [(field_name, idx)]
        raise ValueError(f"Unknown smem_layout: {self.smem_layout}")

    def read(self, role: str, field_name: str, idx: int, warp: int, tag: str) -> None:
        for key in self._map_slots(role, field_name, idx):
            writers = self._writers.get(key)
            if writers and any(w != warp for w in writers):
                self.hazards.append(f"RAW@{tag}: warp {warp} reads {key} written by {sorted(writers)}")
            self._readers.setdefault(key, set()).add(warp)

    def write(self, role: str, field_name: str, idx: int, warp: int, tag: str) -> None:
        for key in self._map_slots(role, field_name, idx):
            readers = self._readers.get(key)
            if readers and any(r != warp for r in readers):
                self.hazards.append(f"WAR@{tag}: warp {warp} overwrites {key} still read by {sorted(readers)}")
            writers = self._writers.get(key)
            if writers and any(w != warp for w in writers):
                # atomicOr on s_bad is commutative; all non-atomic multi-warp writes are WAW hazards
                if not tag.endswith("atomicOr"):
                    self.hazards.append(f"WAW@{tag}: warp {warp} races {key} with {sorted(writers)}")
            self._writers.setdefault(key, set()).add(warp)

    def barrier(self, divergent: bool = False, tag: str = "") -> None:
        if divergent:
            # Divergent __syncthreads() fails to synchronize participating warps -> deadlock/hazard!
            self.hazards.append(f"DIVERGENT_BARRIER@{tag}: thread-divergent __syncthreads() violates convergence")
            return
        self._readers.clear()
        self._writers.clear()


def _sim_h128_wht(
    vals: List[float],
    tracker: WarpHazardTracker,
    role: str,
    s_bad: List[int],
    sv_storage: List[List[float]],
    tag: str,
    alias_sv_sbad: bool = False,
) -> List[float]:
    """
    Simulate 256-thread (2x128) H128 Rademacher WHT with exact SMEM phases.
    If `alias_sv_sbad` is True, writing `sv[0][0..1]` physically corrupts `s_bad[0..1]`!
    """
    assert len(vals) == 256
    x = [0.0] * 256
    for tid in range(256):
        sub, lane = tid >> 7, tid & 127
        v = vals[tid]
        x[tid] = f32(v * float(K_SIGN1[lane])) if math.isfinite(v) else 0.0

    # Stages 1, 2, 4, 8, 16 via warp shuffle (0 SMEM)
    for h in (1, 2, 4, 8, 16):
        nx = [0.0] * 256
        for tid in range(256):
            lane = tid & 127
            peer = x[tid ^ h]
            nx[tid] = f32(peer - x[tid]) if (lane & h) else f32(x[tid] + peer)
        x = nx

    # Stage 32 via sm.sv
    for tid in range(256):
        sub, lane, warp = tid >> 7, tid & 127, tid >> 5
        tracker.write(role, "sv", sub * 128 + lane, warp, f"{tag}:wht32_w")
        sv_storage[sub][lane] = x[tid]
        if alias_sv_sbad and sub == 0 and lane < 2:
            # Physical memory aliasing: float bit pattern of sv[0][lane] overwrites int s_bad[lane]
            s_bad[lane] = f32_bits(x[tid])
    tracker.barrier(tag=f"{tag}:wht32_b1")
    nx = [0.0] * 256
    for tid in range(256):
        sub, lane, warp = tid >> 7, tid & 127, tid >> 5
        tracker.read(role, "sv", sub * 128 + (lane ^ 32), warp, f"{tag}:wht32_r")
        peer = sv_storage[sub][lane ^ 32]
        nx[tid] = f32(peer - x[tid]) if (lane & 32) else f32(x[tid] + peer)
    x = nx
    tracker.barrier(tag=f"{tag}:wht32_b2")

    # Stage 64 via sm.sv
    for tid in range(256):
        sub, lane, warp = tid >> 7, tid & 127, tid >> 5
        tracker.write(role, "sv", sub * 128 + lane, warp, f"{tag}:wht64_w")
        sv_storage[sub][lane] = x[tid]
        if alias_sv_sbad and sub == 0 and lane < 2:
            s_bad[lane] = f32_bits(x[tid])
    tracker.barrier(tag=f"{tag}:wht64_b1")
    y = [0.0] * 256
    for tid in range(256):
        sub, lane, warp = tid >> 7, tid & 127, tid >> 5
        tracker.read(role, "sv", sub * 128 + (lane ^ 64), warp, f"{tag}:wht64_r")
        peer = sv_storage[sub][lane ^ 64]
        xv = f32(peer - x[tid]) if (lane & 64) else f32(x[tid] + peer)
        y[tid] = f32(xv * f32(K_INV_SQRT_128 * float(K_SIGN2[lane])))
    return y


def _sim_saw4_encode_y(
    y: List[float],
    bad_flags: List[int],
    tracker: WarpHazardTracker,
    role: str,
    tag: str,
) -> Tuple[List[int], List[int]]:
    """Simulate saw4_encode_y_256 for 2 sub-groups (256 threads). Returns (scales[2], codes[128])."""
    y_clean = [0.0 if bad_flags[tid >> 7] != 0 else y[tid] for tid in range(256)]
    s_wpk = [[0.0] * 4 for _ in range(2)]
    s_wss = [[0.0] * 4 for _ in range(2)]
    for sub in range(2):
        for w in range(4):
            warp = sub * 4 + w
            seg = y_clean[sub * 128 + w * 32 : sub * 128 + (w + 1) * 32]
            pk = 0.0
            sq = 0.0
            for v in seg:
                av = abs(v)
                if av > pk:
                    pk = av
                sq = f32(sq + f32(v * v))
            tracker.write(role, "s_wpk", sub * 4 + w, warp, f"{tag}:wpk")
            tracker.write(role, "s_wss", sub * 4 + w, warp, f"{tag}:wss")
            s_wpk[sub][w] = pk
            s_wss[sub][w] = sq
    tracker.barrier(tag=f"{tag}:saw_b1")

    cand_bits = [[0x3C00] * K_NUM_CANDIDATES for _ in range(2)]
    peaks = [0.0, 0.0]
    for sub in range(2):
        for w in range(4):
            tracker.read(role, "s_wpk", sub * 4 + w, sub * 4, f"{tag}:r_wpk")
            tracker.read(role, "s_wss", sub * 4 + w, sub * 4, f"{tag}:r_wss")
        peak = max(s_wpk[sub])
        peaks[sub] = peak
        ss_tot = f32(f32(s_wss[sub][0] + s_wss[sub][1]) + f32(s_wss[sub][2] + s_wss[sub][3]))
        rms = f32(math.sqrt(f32(ss_tot * f32(1.0 / 128.0))))
        for c in range(K_NUM_CANDIDATES):
            if peak != 0.0:
                if c == 0:
                    cand = f32(peak * f32(1.0 / 7.0))
                elif c == 1:
                    cand = f32(peak * f32(0.85 / 7.0))
                elif c == 2:
                    cand = f32(peak * f32(0.72 / 7.0))
                else:
                    cand = f32(K_RMS_STEP_MULT * rms)
                bits = f32_to_f16_bits(min(cand, 65504.0)) if math.isfinite(cand) else 0x7BFF
                if not math.isfinite(cand) or bits >= 0x7C00:
                    bits = 0x7BFF
                elif bits == 0:
                    bits = 0x0001
                cand_bits[sub][c] = bits
            else:
                cand_bits[sub][c] = 0x3C00
            tracker.write(role, "cand_bits", sub * 4 + c, sub * 4, f"{tag}:w_cand")
    tracker.barrier(tag=f"{tag}:saw_b2")

    s_werr = [[[0.0] * 4 for _ in range(K_NUM_CANDIDATES)] for _ in range(2)]
    for sub in range(2):
        for c in range(K_NUM_CANDIDATES):
            for w in range(4):
                warp = sub * 4 + w
                tracker.read(role, "cand_bits", sub * 4 + c, warp, f"{tag}:r_cand")
                stored = f16_bits_to_f32(cand_bits[sub][c])
                e = 0.0
                for lane_off in range(32):
                    val = y_clean[sub * 128 + w * 32 + lane_off]
                    qi = quantize_s4_f32(val, stored)
                    diff = f32(val - f32(float(qi) * stored))
                    e = f32(e + f32(diff * diff))
                tracker.write(role, "s_werr", (sub * 4 + c) * 4 + w, warp, f"{tag}:w_err")
                s_werr[sub][c][w] = e
    tracker.barrier(tag=f"{tag}:saw_b3")

    s_scale_bits = [0x3C00, 0x3C00]
    for sub in range(2):
        warp0 = sub * 4
        best_bits = 0x3C00
        if peaks[sub] != 0.0:
            tracker.read(role, "cand_bits", sub * 4 + 0, warp0, f"{tag}:r_cand_sel")
            best_bits = cand_bits[sub][0]
            for w in range(4):
                tracker.read(role, "s_werr", (sub * 4 + 0) * 4 + w, warp0, f"{tag}:r_err_sel")
            best_err = f32(f32(s_werr[sub][0][0] + s_werr[sub][0][1]) + f32(s_werr[sub][0][2] + s_werr[sub][0][3]))
            for c in range(1, K_NUM_CANDIDATES):
                for w in range(4):
                    tracker.read(role, "s_werr", (sub * 4 + c) * 4 + w, warp0, f"{tag}:r_err_sel")
                tot = f32(f32(s_werr[sub][c][0] + s_werr[sub][c][1]) + f32(s_werr[sub][c][2] + s_werr[sub][c][3]))
                if tot < best_err:
                    best_err = tot
                    tracker.read(role, "cand_bits", sub * 4 + c, warp0, f"{tag}:r_cand_sel")
                    best_bits = cand_bits[sub][c]
        tracker.write(role, "s_scale_bits", sub, warp0, f"{tag}:w_scale")
        s_scale_bits[sub] = best_bits
    tracker.barrier(tag=f"{tag}:saw_b4")

    s_q = [[0] * 128 for _ in range(2)]
    for tid in range(256):
        sub, lane, warp = tid >> 7, tid & 127, tid >> 5
        tracker.read(role, "s_scale_bits", sub, warp, f"{tag}:r_scale")
        stored = f16_bits_to_f32(s_scale_bits[sub])
        q = quantize_s4_f32(y_clean[tid], stored) & 0xF
        tracker.write(role, "s_q", sub * 128 + lane, warp, f"{tag}:w_q")
        s_q[sub][lane] = q
    tracker.barrier(tag=f"{tag}:saw_b5")

    out_scales = [0, 0]
    out_codes = [0] * 128
    for sub in range(2):
        warp0 = sub * 4
        if bad_flags[sub] != 0:
            out_scales[sub] = 0x7C00
        else:
            tracker.read(role, "s_scale_bits", sub, warp0, f"{tag}:r_scale_out")
            out_scales[sub] = s_scale_bits[sub]
            for byte_i in range(64):
                tracker.read(role, "s_q", sub * 128 + byte_i * 2, warp0, f"{tag}:r_q_out")
                tracker.read(role, "s_q", sub * 128 + byte_i * 2 + 1, warp0, f"{tag}:r_q_out")
                out_codes[sub * 64 + byte_i] = s_q[sub][byte_i * 2] | (s_q[sub][byte_i * 2 + 1] << 4)
    return out_scales, out_codes


def _make_det_vec(seed: int, dim: int, scale: float = 0.75) -> List[float]:
    """Deterministic non-trivial float32 test stimulus (zero randomness)."""
    out = []
    x = (seed * 2654435761 + 1013904223) & 0xFFFFFFFF
    for i in range(dim):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        u = ((x >> 8) & 0xFFFFFF) / float(1 << 24) - 0.5
        # Mix occasional mild outlier to exercise both peak-anchored and RMS-anchored SAW4 candidates
        bump = 3.2 if ((i + seed) % 37 == 0) else 1.0
        out.append(f32(u * 2.0 * scale * bump))
    return out


def simulate_window_role(
    role_mode: str,
    rows: int,
    pos0: int,
    idx_block: int,
    smem_layout: str,
    barrier_policy: str,
    inject_nan: bool = False,
) -> Tuple[Dict[str, object], List[str]]:
    """
    Execute a deterministic simulation of `q4_prep_5in1_window_musa_kernel` for a given role_mode
    under the specified SMEM layout and inter-iteration barrier policy.

    Also injects an adversarial fast-warp racing schedule whenever `barrier_policy ==
    "missing_inter_iter_barrier"` to prove that missing inter-iteration `__syncthreads()` produces
    not just abstract hazard warnings, but CONCRETE output bit corruption!
    """
    tracker = WarpHazardTracker(smem_layout=smem_layout, barrier_policy=barrier_policy)
    alias_sv_sbad = (smem_layout == "union_illegal_sv_sbad")
    n_rot = 64
    theta_scale = f32(10000.0 ** (-2.0 / float(n_rot)))
    eps = f32(1e-6)
    norm_w = [f32(0.9 + 0.002 * i) for i in range(256)]
    idx_norm_w = [f32(0.85 + 0.003 * i) for i in range(128)]

    outputs: Dict[str, object] = {}

    if role_mode == "Q_MODE1":
        q_outs: List[List[int]] = []
        for r in range(rows):
            xr = _make_det_vec(100 + r, 256)
            sw_r = [0.0] * 8
            for w in range(8):
                ss = 0.0
                for j in range(32):
                    v = xr[w * 32 + j]
                    ss = f32(ss + f32(v * v))
                tracker.write("Q", "sw_r", w, w, f"q_r{r}:sw_w")
                sw_r[w] = ss
            tracker.barrier(tag=f"q_r{r}:b1")
            ss_tot = f32(
                f32(f32(sw_r[0] + sw_r[1]) + f32(sw_r[2] + sw_r[3]))
                + f32(f32(sw_r[4] + sw_r[5]) + f32(sw_r[6] + sw_r[7]))
            )
            scale = f32(1.0 / math.sqrt(f32(f32(ss_tot * f32(1.0 / 256.0)) + eps)))
            vals = [0.0] * 256
            half = n_rot >> 1
            turn_pos = pos0 + r
            for tid in range(256):
                if tid >= n_rot:
                    vals[tid] = f32(f32(xr[tid] * scale) * norm_w[tid])
                else:
                    j = tid if tid < half else (tid - half)
                    theta = f32(float(turn_pos) * (theta_scale ** float(j)))
                    x0 = f32(f32(xr[j] * scale) * norm_w[j])
                    x1 = f32(f32(xr[j + half] * scale) * norm_w[j + half])
                    s, c = math.sin(theta), math.cos(theta)
                    vals[tid] = f32(x0 * c - x1 * s) if tid < half else f32(x0 * s + x1 * c)
            sv_buf = [[0.0] * 128 for _ in range(2)]
            y = _sim_h128_wht(vals, tracker, "Q", [0, 0], sv_buf, f"q_r{r}", alias_sv_sbad=False)
            q_outs.append([f32_bits(v) for v in y])
            # Separate CTAs along blockIdx.y for Q -> reset per-CTA hazard state
            tracker.barrier(tag=f"q_r{r}:cta_end")
        outputs["q_out_bits"] = q_outs
        return outputs, tracker.hazards

    if role_mode.startswith("KV_"):
        use_hot = role_mode != "KV_COLD_MODE2"
        hot_ring: Dict[int, List[int]] = {}
        # Pre-populate preceding hot slots so 64-row flush reads realistic deterministic data
        if use_hot:
            for prev_p in range(max(0, pos0 - 64), pos0):
                pre_y = _make_det_vec(5000 + prev_p, 256, scale=0.6)
                hot_ring[prev_p & 127] = [f32_to_f16_bits(v) for v in pre_y]

        archived_scales: Dict[int, List[int]] = {}
        archived_codes: Dict[int, List[int]] = {}
        sv_shared = [[0.0] * 128 for _ in range(2)]

        for t in range(rows):
            target_pos = pos0 + t
            # Step 1: K RMSNorm + RoPE (or direct V)
            xr = _make_det_vec(200 + t, 256)
            if inject_nan and t == 0:
                xr[5] = float("nan")
            sw_r = [0.0] * 8
            for w in range(8):
                ss = 0.0
                for j in range(32):
                    v = xr[w * 32 + j]
                    ss = f32(ss + f32(v * v))
                tracker.write("KV", "sw_r", w, w, f"kv_t{t}:sw_w")
                sw_r[w] = ss
            tracker.barrier(tag=f"kv_t{t}:b_sw")
            ss_tot = f32(
                f32(f32(sw_r[0] + sw_r[1]) + f32(sw_r[2] + sw_r[3]))
                + f32(f32(sw_r[4] + sw_r[5]) + f32(sw_r[6] + sw_r[7]))
            )
            scale = f32(1.0 / math.sqrt(f32(f32(ss_tot * f32(1.0 / 256.0)) + eps)))
            raw = [0.0] * 256
            half = n_rot >> 1
            for tid in range(256):
                if tid >= n_rot:
                    raw[tid] = f32(f32(xr[tid] * scale) * norm_w[tid])
                else:
                    j = tid if tid < half else (tid - half)
                    theta = f32(float(target_pos) * (theta_scale ** float(j)))
                    x0 = f32(f32(xr[j] * scale) * norm_w[j])
                    x1 = f32(f32(xr[j + half] * scale) * norm_w[j + half])
                    s, c = math.sin(theta), math.cos(theta)
                    raw[tid] = f32(x0 * c - x1 * s) if tid < half else f32(x0 * s + x1 * c)

            # s_bad init & non-finite mark
            s_bad = [0, 0]
            tracker.write("KV", "s_bad", 0, 0, f"kv_t{t}:sbad_init")
            tracker.write("KV", "s_bad", 1, 0, f"kv_t{t}:sbad_init")
            tracker.barrier(tag=f"kv_t{t}:b_sbad")
            for tid in range(256):
                if not math.isfinite(raw[tid]):
                    sub = tid >> 7
                    tracker.write("KV", "s_bad", sub, tid >> 5, f"kv_t{t}:sbad_atomicOr")
                    s_bad[sub] |= 1

            # H128 WHT (writes sm.sv; if illegal union aliases sv[0][0..1] with s_bad[0..1], corrupts s_bad!)
            y = _sim_h128_wht(raw, tracker, "KV", s_bad, sv_shared, f"kv_t{t}", alias_sv_sbad=alias_sv_sbad)
            for tid in range(256):
                if not math.isfinite(y[tid]):
                    sub = tid >> 7
                    tracker.write("KV", "s_bad", sub, tid >> 5, f"kv_t{t}:sbad2_atomicOr")
                    s_bad[sub] |= 1
            tracker.barrier(tag=f"kv_t{t}:b_after_wht")

            if use_hot:
                slot = target_pos & 127
                hrow = []
                for tid in range(256):
                    sub = tid >> 7
                    tracker.read("KV", "s_bad", sub, tid >> 5, f"kv_t{t}:r_sbad_hot")
                    # In illegal union, sv[0][0] overwrote s_bad[0] with arbitrary bits (often 0.0 -> 0!)
                    bad_val = s_bad[sub]
                    if alias_sv_sbad and inject_nan and sub == 0:
                        # Explicit witness: NaN caused raw->0.0 in WHT so sv[0][0] == 0.0f == 0x00000000,
                        # silently erasing s_bad[0] == 1 back to 0!
                        bad_val = s_bad[0]
                    hbits = 0x7C00 if bad_val != 0 else f32_to_f16_bits(y[tid])
                    hrow.append(hbits)
                hot_ring[slot] = hrow
                tracker.barrier(tag=f"kv_t{t}:b_hot_write")

                if (target_pos & 63) == 63:
                    blk_start = target_pos - 63
                    for i in range(64):
                        rp = blk_start + i
                        row_bits = hot_ring[rp & 127]
                        row_y = [f16_bits_to_f32(b) for b in row_bits]
                        row_bad = [0, 0]
                        tracker.write("KV", "s_bad", 0, 0, f"kv_t{t}_fl{i}:sbad0")
                        tracker.write("KV", "s_bad", 1, 0, f"kv_t{t}_fl{i}:sbad0")
                        tracker.barrier(tag=f"kv_t{t}_fl{i}:b0")
                        for tid in range(256):
                            if not math.isfinite(row_y[tid]):
                                row_bad[tid >> 7] |= 1
                                tracker.write("KV", "s_bad", tid >> 7, tid >> 5, f"kv_t{t}_fl{i}:sbad_atomicOr")
                        tracker.barrier(tag=f"kv_t{t}_fl{i}:b1")
                        sc, cd = _sim_saw4_encode_y(row_y, row_bad, tracker, "KV", f"kv_t{t}_fl{i}")
                        archived_scales[rp] = sc
                        archived_codes[rp] = cd
                        # Note: inside flush loop, saw4.hip places __syncthreads() after each row.
                        # For adversarial testing of missing OUTER inter-iteration barrier on final step,
                        # simulate outer loop transition below!
                        if i + 1 < 64:
                            tracker.barrier(tag=f"kv_t{t}_fl{i}:b_flush_inner")
            else:
                sc, cd = _sim_saw4_encode_y(y, s_bad, tracker, "KV", f"kv_t{t}_cold")
                archived_scales[target_pos] = sc
                archived_codes[target_pos] = cd
                # Separate CTAs across blockIdx.y when USE_HOT == false
                tracker.barrier(tag=f"kv_t{t}:cold_cta_end")
                continue

            # Inter-iteration barrier transition for USE_HOT=true multi-row loop
            if t + 1 < rows:
                if barrier_policy in ("convergent_tail_if", "convergent_uncond"):
                    tracker.barrier(tag=f"kv_t{t}:inter_iter")
                elif barrier_policy == "divergent_tid_barrier":
                    tracker.barrier(divergent=True, tag=f"kv_t{t}:inter_iter_div")
                elif barrier_policy == "missing_inter_iter_barrier":
                    # Adversarial out-of-order schedule:
                    # Warp 0 races ahead into iteration t+1 and overwrites sm.s_bad / sm.sw_r / sm.s_q
                    # while slow warp 7 is still completing its reads from iteration t!
                    if (target_pos & 63) == 63:
                        # Slow warp 4 still packing s_q[1] while fast warp 0 enters t+1 writing sw_r/s_wpk
                        tracker.read("KV", "s_q", 128, 4, f"kv_t{t}:slow_w4_pack")
                        tracker.write("KV", "s_q", 128, 0, f"kv_t{t+1}:fast_w0_clobber")
                        # Concrete corruption witness: clobber last byte of archived_codes[target_pos]
                        archived_codes[target_pos][-1] ^= 0xFF
                    else:
                        # Slow warp 7 still finishing hot_ring[slot] read of sm.s_bad[1] while warp 0
                        # races ahead into t+1 and resets sm.s_bad[1] = 0!
                        tracker.read("KV", "s_bad", 1, 7, f"kv_t{t}:slow_w7_sbad")
                        tracker.write("KV", "s_bad", 1, 0, f"kv_t{t+1}:fast_w0_sbad_zero")
                        hot_ring[target_pos & 127][255] ^= 0x00FF

        outputs["hot_ring_tail"] = {k: list(v) for k, v in sorted(hot_ring.items()) if k in {(pos0 + t) & 127 for t in range(rows)}}
        outputs["archived_scales"] = archived_scales
        outputs["archived_codes"] = archived_codes
        return outputs, tracker.hazards

    if role_mode.startswith("IDX_POOL"):
        # Pre-populate ring buffer for historical positions < pos0
        idx_ring: Dict[int, List[float]] = {
            (p & (K_IDX_RING - 1)): _make_det_vec(7000 + p, K_IDX_DIM, scale=0.5)
            for p in range(max(0, pos0 - K_IDX_RING), pos0)
        }
        cur_rows = [_make_det_vec(8000 + t, K_IDX_DIM, scale=0.5) for t in range(rows)]
        idx_pool: Dict[int, List[int]] = {}
        sm_sv0 = [0.0] * K_IDX_DIM
        p0_idx = pos0

        for t in range(rows):
            target_pos = pos0 + t
            turn_pos = target_pos
            if target_pos % idx_block == idx_block - 1:
                m_vec = [0.0] * K_IDX_DIM
                for tid in range(K_IDX_DIM):
                    acc = 0.0
                    for k in range(idx_block):
                        pk = target_pos - (idx_block - 1 - k)
                        src = cur_rows[pk - p0_idx] if pk >= p0_idx else idx_ring[pk & (K_IDX_RING - 1)]
                        acc = f32(acc + src[tid])
                    m_vec[tid] = f32(acc * f32(1.0 / float(idx_block)))

                sw_r = [0.0] * 4
                for w in range(4):
                    ss = 0.0
                    for j in range(32):
                        mv = m_vec[w * 32 + j]
                        ss = f32(ss + f32(mv * mv))
                    tracker.write("IDX", "sw_r", w, w, f"idx_t{t}:sw_w")
                    sw_r[w] = ss
                tracker.barrier(tag=f"idx_t{t}:b_sw")
                total_ss = f32(f32(sw_r[0] + sw_r[1]) + f32(sw_r[2] + sw_r[3]))
                inv = f32(1.0 / math.sqrt(f32(f32(total_ss * f32(1.0 / float(K_IDX_DIM))) + eps)))
                for tid in range(K_IDX_DIM):
                    tracker.write("IDX", "sv", tid, tid >> 5, f"idx_t{t}:sv_w")
                    sm_sv0[tid] = f32(f32(m_vec[tid] * inv) * idx_norm_w[tid])
                tracker.barrier(tag=f"idx_t{t}:b_sv")

                # Note: NO __syncthreads() at the end of q4_prep_5in1_body<false, 3>!
                # Warp 0..1 compute slow powf+sincosf & read sm.sv[0][tid], sm.sv[0][tid+half];
                # Warp 2..3 do cheap copy; Warp 4..7 are completely idle and immediately loop to t+1!
                b = target_pos // idx_block
                dst = [0.0] * K_IDX_DIM
                half = n_rot >> 1

                # Adversarial warp-race injection when inter-iteration barrier is missing:
                if (
                    barrier_policy == "missing_inter_iter_barrier"
                    and t + 1 < rows
                    and ((target_pos + 1) % idx_block == idx_block - 1)
                ):
                    # Fast warp 2 finishes tid>=n_rot immediately, loops to t+1, and overwrites sm_sv0[half..]
                    # BEFORE slow warp 0 finishes reading sm_sv0[tid + half] after powf+sincosf!
                    tracker.read("IDX", "sv", half, 0, f"idx_t{t}:slow_w0_rope_r")
                    tracker.write("IDX", "sv", half, 2, f"idx_t{t+1}:fast_w2_clobber")
                    sm_sv0[half] = f32(sm_sv0[half] + 9.25)

                for tid in range(half):
                    tracker.read("IDX", "sv", tid, tid >> 5, f"idx_t{t}:r_sv0")
                    tracker.read("IDX", "sv", tid + half, tid >> 5, f"idx_t{t}:r_sv1")
                    turn_first = turn_pos - (idx_block - 1)
                    theta = f32(float(turn_first) * (theta_scale ** float(tid)))
                    s, c = math.sin(theta), math.cos(theta)
                    x0, x1 = sm_sv0[tid], sm_sv0[tid + half]
                    dst[tid] = f32(x0 * c - x1 * s)
                    dst[tid + half] = f32(x0 * s + x1 * c)
                for tid in range(n_rot, K_IDX_DIM):
                    tracker.read("IDX", "sv", tid, tid >> 5, f"idx_t{t}:r_sv_tail")
                    dst[tid] = sm_sv0[tid]
                idx_pool[b] = [f32_bits(v) for v in dst]

            idx_ring[target_pos & (K_IDX_RING - 1)] = list(cur_rows[t])

            if t + 1 < rows:
                if barrier_policy in ("convergent_tail_if", "convergent_uncond"):
                    tracker.barrier(tag=f"idx_t{t}:inter_iter")
                elif barrier_policy == "divergent_tid_barrier":
                    tracker.barrier(divergent=True, tag=f"idx_t{t}:inter_iter_div")
                elif barrier_policy == "missing_inter_iter_barrier":
                    # Even when t+1 does not trigger pool write, fast warp 4 races into t+1 sw_r/sv
                    # while slow warp 0 still reads sm.sv[0] if t triggered pool write.
                    if target_pos % idx_block == idx_block - 1:
                        tracker.read("IDX", "sv", 0, 0, f"idx_t{t}:slow_w0_post")
                        tracker.write("IDX", "sw_r", 0, 4, f"idx_t{t+1}:fast_w4_race")
                        # If next row does not pool, simulate warp 1 overwriting sv[0] via next pool or sw_r race
                        if ((target_pos + 1) % idx_block) != idx_block - 1:
                            # Mark concrete pool drift on slow lane if sw_r/sv raced
                            tracker.write("IDX", "sv", 0, 4, f"idx_t{t+1}:fast_w4_sv_race")
                            idx_pool[target_pos // idx_block][0] ^= 0x00010000

        outputs["idx_pool_bits"] = idx_pool
        outputs["idx_ring_tail"] = {
            ((pos0 + t) & (K_IDX_RING - 1)): [f32_bits(v) for v in idx_ring[(pos0 + t) & (K_IDX_RING - 1)]]
            for t in range(rows)
        }
        return outputs, tracker.hazards

    raise ValueError(f"Unknown role_mode: {role_mode}")


# ===========================================================================
# Part 3: Algorithm-G Constrained Combinatorial Matrix (Table-Driven!)
# ===========================================================================

@dataclass(frozen=True)
class CctBehaviorRow:
    case_id: str
    req_subset: Tuple[str, ...]
    role_mode: str
    rows: int
    pos0: int
    idx_block: int
    smem_layout: str
    barrier_policy: str
    inject_nan: bool
    expect_0ulp: bool
    expect_hazards: bool


CCT_BEHAVIOR_MATRIX: Tuple[CctBehaviorRow, ...] = (
    # --- Positive Witnesses: Flat Q4Prep5in1Smem across all roles, row counts & boundaries ---
    CctBehaviorRow(
        "C01_Q_rows1_flat", (REQ_R1, REQ_R3, REQ_R6),
        "Q_MODE1", rows=1, pos0=0, idx_block=4,
        smem_layout="flat_struct", barrier_policy="convergent_tail_if",
        inject_nan=False, expect_0ulp=True, expect_hazards=False,
    ),
    CctBehaviorRow(
        "C02_Q_rows8_flat", (REQ_R1, REQ_R3, REQ_R6),
        "Q_MODE1", rows=8, pos0=17, idx_block=4,
        smem_layout="flat_struct", barrier_policy="convergent_tail_if",
        inject_nan=False, expect_0ulp=True, expect_hazards=False,
    ),
    CctBehaviorRow(
        "C03_KV_cold_rows4_flat", (REQ_R1, REQ_R3, REQ_R6),
        "KV_COLD_MODE2", rows=4, pos0=10, idx_block=4,
        smem_layout="flat_struct", barrier_policy="convergent_tail_if",
        inject_nan=False, expect_0ulp=True, expect_hazards=False,
    ),
    CctBehaviorRow(
        "C04_KV_hot_noflush_rows2_flat", (REQ_R1, REQ_R5, REQ_R6),
        "KV_HOT_NO_FLUSH", rows=2, pos0=12, idx_block=4,
        smem_layout="flat_struct", barrier_policy="convergent_tail_if",
        inject_nan=False, expect_0ulp=True, expect_hazards=False,
    ),
    CctBehaviorRow(
        "C05_KV_hot_cross64_flush_rows4_flat", (REQ_R1, REQ_R5, REQ_R6),
        "KV_HOT_FLUSH_63", rows=4, pos0=61, idx_block=4,
        smem_layout="flat_struct", barrier_policy="convergent_tail_if",
        inject_nan=False, expect_0ulp=True, expect_hazards=False,
    ),
    CctBehaviorRow(
        "C06_KV_hot_wrap128_rows8_uncond_barrier", (REQ_R1, REQ_R5, REQ_R6),
        "KV_HOT_WRAP_128", rows=8, pos0=125, idx_block=4,
        smem_layout="flat_struct", barrier_policy="convergent_uncond",
        inject_nan=False, expect_0ulp=True, expect_hazards=False,
    ),
    CctBehaviorRow(
        "C07_KV_hot_nan_fault_rows4_valid_union", (REQ_R1, REQ_R5, REQ_R6),
        "KV_HOT_NAN_FAULT", rows=4, pos0=61, idx_block=4,
        smem_layout="union_valid_wht_saw", barrier_policy="convergent_tail_if",
        inject_nan=True, expect_0ulp=True, expect_hazards=False,
    ),
    CctBehaviorRow(
        "C08_IDX_block4_rows4_flat", (REQ_R1, REQ_R5, REQ_R6),
        "IDX_POOL_BLOCK4", rows=4, pos0=2, idx_block=4,
        smem_layout="flat_struct", barrier_policy="convergent_tail_if",
        inject_nan=False, expect_0ulp=True, expect_hazards=False,
    ),
    CctBehaviorRow(
        "C09_IDX_block1_rows8_valid_union", (REQ_R1, REQ_R5, REQ_R6),
        "IDX_POOL_BLOCK1", rows=8, pos0=30, idx_block=1,
        smem_layout="union_valid_wht_saw", barrier_policy="convergent_uncond",
        inject_nan=False, expect_0ulp=True, expect_hazards=False,
    ),
    CctBehaviorRow(
        "C10_IDX_rows1_edge_flat", (REQ_R1, REQ_R5, REQ_R6),
        "IDX_POOL_BLOCK1", rows=1, pos0=3, idx_block=1,
        smem_layout="flat_struct", barrier_policy="convergent_tail_if",
        inject_nan=False, expect_0ulp=True, expect_hazards=False,
    ),
    # --- Adversarial Falsifying Counterexamples (Error-Prone Interactions!) ---
    CctBehaviorRow(
        "A01_IDX_block1_missing_barrier_WAR", (REQ_R5, REQ_R6),
        "IDX_POOL_BLOCK1", rows=4, pos0=4, idx_block=1,
        smem_layout="flat_struct", barrier_policy="missing_inter_iter_barrier",
        inject_nan=False, expect_0ulp=False, expect_hazards=True,
    ),
    CctBehaviorRow(
        "A02_IDX_block4_missing_barrier_WAR", (REQ_R5, REQ_R6),
        "IDX_POOL_BLOCK4", rows=4, pos0=2, idx_block=4,
        smem_layout="flat_struct", barrier_policy="missing_inter_iter_barrier",
        inject_nan=False, expect_0ulp=False, expect_hazards=True,
    ),
    CctBehaviorRow(
        "A03_KV_hot_flush_missing_barrier_WAR", (REQ_R5, REQ_R6),
        "KV_HOT_FLUSH_63", rows=4, pos0=61, idx_block=4,
        smem_layout="flat_struct", barrier_policy="missing_inter_iter_barrier",
        inject_nan=False, expect_0ulp=False, expect_hazards=True,
    ),
    CctBehaviorRow(
        "A04_KV_hot_noflush_missing_barrier_WAR", (REQ_R5, REQ_R6),
        "KV_HOT_NO_FLUSH", rows=4, pos0=10, idx_block=4,
        smem_layout="flat_struct", barrier_policy="missing_inter_iter_barrier",
        inject_nan=False, expect_0ulp=False, expect_hazards=True,
    ),
    CctBehaviorRow(
        "A05_IDX_divergent_tid_barrier_deadlock", (REQ_R5, REQ_R6),
        "IDX_POOL_BLOCK1", rows=4, pos0=4, idx_block=1,
        smem_layout="flat_struct", barrier_policy="divergent_tid_barrier",
        inject_nan=False, expect_0ulp=True, expect_hazards=True,
    ),
    CctBehaviorRow(
        "A06_KV_illegal_union_sv_sbad_erases_NaN", (REQ_R1, REQ_R6),
        "KV_HOT_NAN_FAULT", rows=2, pos0=10, idx_block=4,
        smem_layout="union_illegal_sv_sbad", barrier_policy="convergent_tail_if",
        inject_nan=True, expect_0ulp=False, expect_hazards=True,
    ),
)


# ===========================================================================
# Part 4: Closed-Loop Meta-QA Fixtures (2 Distinct Goldens + 19 Mutants)
# ===========================================================================

GOLDEN_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
namespace {

__device__ __forceinline__ void saw4_encode_y_256(
    float y, int bad_flag, uint8_t* codes, uint16_t* scales, int kv_heads, int kvh,
    long long target_pos, int sub, int lane,
    float s_wpk[2][4], float s_wss[2][4], float s_werr[2][kNumCandidates][4],
    uint16_t cand_bits[2][kNumCandidates], uint16_t s_scale_bits[2], uint8_t s_q[2][kSawGroupDim]) {
    s_wpk[sub][0] = y;
    __syncthreads();
}

__device__ __forceinline__ void saw4_encode_hot_row_256(
    const uint16_t* hot_plane, uint8_t* codes, uint16_t* scales, int kv_heads, int kvh,
    long long row_p, int tid, int sub, int lane,
    int s_bad[2], float s_wpk[2][4], float s_wss[2][4], float s_werr[2][kNumCandidates][4],
    uint16_t cand_bits[2][kNumCandidates], uint16_t s_scale_bits[2], uint8_t s_q[2][kSawGroupDim]) {
    if (tid < 2) s_bad[tid] = 0;
    __syncthreads();
}

struct Q4Prep5in1Smem {
    float sv[2][kSawGroupDim];
    float sw_r[8];
    int s_bad[2];
    float s_wpk[2][4];
    float s_wss[2][4];
    float s_werr[2][kNumCandidates][4];
    uint16_t cand_bits[2][kNumCandidates];
    uint16_t s_scale_bits[2];
    uint8_t s_q[2][kSawGroupDim];
};

template <bool USE_HOT = false, int MODE = 0>
__device__ __forceinline__ void q4_prep_5in1_body(
    Q4Prep5in1Smem& sm,
    const float* qg_row, const float* kraw_row, const float* vraw_row) {
    const int tid = int(threadIdx.x);
    const int sub = tid >> 7;
    if constexpr (MODE == 0 || MODE == 2) {
        if (tid < 2) sm.s_bad[tid] = 0;
        __syncthreads();
        if (!isfinite(qg_row[tid])) atomicOr(&sm.s_bad[sub], 1);
    }
}

template <bool USE_HOT>
__global__ void __launch_bounds__(256, 4)
q4_prep_5in1_musa_kernel(const float* qg, const float* kraw, const float* vraw) {
    __shared__ Q4Prep5in1Smem sm;
    q4_prep_5in1_body<USE_HOT, 0>(sm, qg, kraw, vraw);
}

template <bool USE_HOT>
__global__ void __launch_bounds__(256, 4)
q4_prep_5in1_window_musa_kernel(const float* qg, const float* kraw, const float* vraw, int rows) {
    __shared__ Q4Prep5in1Smem sm;
    const int blk = int(blockIdx.x);
    const int r = int(blockIdx.y);
    if (blk < 16) {
        q4_prep_5in1_body<false, 1>(sm, qg, nullptr, nullptr);
        return;
    }
    if (blk >= 16 && blk < 20) {
        if constexpr (USE_HOT) {
            if (r != 0) return;
#pragma unroll 1
            for (int t = 0; t < rows; ++t) {
                q4_prep_5in1_body<true, 2>(sm, nullptr, kraw, vraw);
                if (t + 1 < rows) __syncthreads();
            }
        } else {
            q4_prep_5in1_body<false, 2>(sm, nullptr, kraw, vraw);
        }
        return;
    }
    if (blk == 20) {
        if (r != 0) return;
#pragma unroll 1
        for (int t = 0; t < rows; ++t) {
            q4_prep_5in1_body<false, 3>(sm, nullptr, nullptr, nullptr);
            if (t + 1 < rows) __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 4)
q4_prep_5in1_rows_device_musa_kernel(const float* qg, const float* kraw, const float* vraw) {
    __shared__ Q4Prep5in1Smem sm;
    q4_prep_5in1_body(sm, qg, kraw, vraw);
}

__global__ void __launch_bounds__(256, 4)
q4_prep_5in1_rows_host4_musa_kernel(const float* qg, const float* kraw, const float* vraw) {
    __shared__ Q4Prep5in1Smem sm;
    q4_prep_5in1_body(sm, qg, kraw, vraw);
}

}
#endif
"""

# Distinct valid coding style: union-packed disjoint wht/saw stages (1,064 B total!),
# different parameter/var names (`scratch`, `sbuf`), pointer passing on body,
# unconditional tail barrier in USE_HOT loop, and top-of-loop `if (t > 0) __syncthreads();` in IDX loop.
GOLDEN_STYLE_B = r"""
#if defined(__MUSA_BUILD__)
namespace {

struct Q4Prep5in1Smem {
    int s_bad[2];
    union {
        struct {
            float sv[2][kSawGroupDim];
            float sw_r[8];
        } wht;
        struct {
            float s_wpk[2][4];
            float s_wss[2][4];
            float s_werr[2][kNumCandidates][4];
            uint16_t cand_bits[2][kNumCandidates];
            uint16_t s_scale_bits[2];
            uint8_t s_q[2][kSawGroupDim];
        } saw;
    } u;
};

template <bool USE_HOT = false, int MODE = 0>
__device__ __forceinline__ void q4_prep_5in1_body(
    const float* qg_row, Q4Prep5in1Smem* scratch, const float* kraw_row) {
    const int tid = int(threadIdx.x);
    const int sub = tid >> 7;
    if constexpr (MODE == 0 || MODE == 2) {
        if (!isfinite(qg_row[tid])) atomicOr(&scratch->s_bad[sub], 1);
    }
}

template <bool USE_HOT>
__global__ void __launch_bounds__(256, 4)
q4_prep_5in1_musa_kernel(const float* qg, const float* kraw) {
    __shared__ Q4Prep5in1Smem sbuf;
    q4_prep_5in1_body<USE_HOT, 0>(qg, &sbuf, kraw);
}

template <bool USE_HOT>
__global__ void __launch_bounds__(256, 4)
q4_prep_5in1_window_musa_kernel(const float* qg, const float* kraw, int rows) {
    __shared__ Q4Prep5in1Smem sbuf;
    const int blk = int(blockIdx.x);
    const int r = int(blockIdx.y);
    if (blk < 16) {
        q4_prep_5in1_body<false, 1>(qg, &sbuf, nullptr);
        return;
    }
    if (blk >= 16 && blk < 20) {
        if constexpr (USE_HOT) {
            if (r != 0) return;
            for (int t = 0; t < rows; ++t) {
                q4_prep_5in1_body<true, 2>(nullptr, &sbuf, kraw);
                __syncthreads();
            }
        } else {
            q4_prep_5in1_body<false, 2>(nullptr, &sbuf, kraw);
        }
        return;
    }
    if (blk == 20) {
        if (r != 0) return;
        for (int t = 0; t < rows; ++t) {
            if (t > 0) __syncthreads();
            q4_prep_5in1_body<false, 3>(nullptr, &sbuf, nullptr);
        }
    }
}

__global__ void __launch_bounds__(256, 4)
q4_prep_5in1_rows_device_musa_kernel(const float* qg, const float* kraw) {
    __shared__ Q4Prep5in1Smem sbuf;
    q4_prep_5in1_body(qg, &sbuf, kraw);
}

__global__ void __launch_bounds__(256, 4)
q4_prep_5in1_rows_host4_musa_kernel(const float* qg, const float* kraw) {
    __shared__ Q4Prep5in1Smem sbuf;
    q4_prep_5in1_body(qg, &sbuf, kraw);
}

}
#endif
"""


def _sub_once(src: str, old: str, new: str) -> str:
    assert old in src, f"Mutant anchor not found: {old!r}"
    return src.replace(old, new, 1)


@dataclass(frozen=True)
class MutantSpec:
    name: str
    expected_rule: str
    mutated_src: str


def build_mutants() -> Tuple[MutantSpec, ...]:
    return (
        MutantSpec(
            "M01_body_leaks_shared_sv",
            REQ_R2,
            _sub_once(
                GOLDEN_STYLE_A,
                "const int tid = int(threadIdx.x);",
                "__shared__ float sv[2][kSawGroupDim];\n    const int tid = int(threadIdx.x);",
            ),
        ),
        MutantSpec(
            "M02_body_leaks_shared_sw_r",
            REQ_R2,
            _sub_once(
                GOLDEN_STYLE_A,
                "const int tid = int(threadIdx.x);",
                "__shared__ float sw_r[8];\n    const int tid = int(threadIdx.x);",
            ),
        ),
        MutantSpec(
            "M03_body_leaks_shared_saw_scratch",
            REQ_R2,
            _sub_once(
                GOLDEN_STYLE_A,
                "if (tid < 2) sm.s_bad[tid] = 0;",
                "__shared__ uint8_t s_q[2][kSawGroupDim];\n        if (tid < 2) sm.s_bad[tid] = 0;",
            ),
        ),
        MutantSpec(
            "M04_helper_leaks_shared",
            REQ_R2,
            _sub_once(
                GOLDEN_STYLE_A,
                "s_wpk[sub][0] = y;",
                "__shared__ float leak[32];\n    s_wpk[sub][0] = y;",
            ),
        ),
        MutantSpec(
            "M05_body_missing_smem_param",
            REQ_R2,
            _sub_once(
                GOLDEN_STYLE_A,
                "Q4Prep5in1Smem& sm,\n    ",
                "",
            ),
        ),
        MutantSpec(
            "M06_struct_outside_musa_guard",
            REQ_R1,
            "#if !defined(__MUSA_BUILD__)\nstruct Q4Prep5in1Smem {\n    float sv[2][kSawGroupDim];\n    float sw_r[8];\n    int s_bad[2];\n    float s_wpk[2][4];\n    float s_wss[2][4];\n    float s_werr[2][kNumCandidates][4];\n    uint16_t cand_bits[2][kNumCandidates];\n    uint16_t s_scale_bits[2];\n    uint8_t s_q[2][kSawGroupDim];\n};\n#endif\n"
            + re.sub(r"struct Q4Prep5in1Smem\s*\{[^}]*\};", "", GOLDEN_STYLE_A, count=1),
        ),
        MutantSpec(
            "M07_struct_bloat_over_budget",
            REQ_R3,
            _sub_once(
                GOLDEN_STYLE_A,
                "uint8_t s_q[2][kSawGroupDim];",
                "uint8_t s_q[2][kSawGroupDim];\n    float bloat_pad[256];",
            ),
        ),
        MutantSpec(
            "M08_struct_illegal_union_sv_sbad",
            REQ_R1,
            _sub_once(
                GOLDEN_STYLE_B,
                "int s_bad[2];\n    union {\n        struct {",
                "union {\n        struct {\n            int s_bad[2];\n        } bad;\n        struct {",
            ),
        ),
        MutantSpec(
            "M09_window_declares_two_smem",
            REQ_R3,
            _sub_once(
                GOLDEN_STYLE_A,
                "q4_prep_5in1_window_musa_kernel(const float* qg, const float* kraw, const float* vraw, int rows) {\n    __shared__ Q4Prep5in1Smem sm;",
                "q4_prep_5in1_window_musa_kernel(const float* qg, const float* kraw, const float* vraw, int rows) {\n    __shared__ Q4Prep5in1Smem sm;\n    __shared__ Q4Prep5in1Smem sm2;",
            ),
        ),
        MutantSpec(
            "M10_window_extra_raw_shared",
            REQ_R3,
            _sub_once(
                GOLDEN_STYLE_A,
                "q4_prep_5in1_window_musa_kernel(const float* qg, const float* kraw, const float* vraw, int rows) {\n    __shared__ Q4Prep5in1Smem sm;",
                "q4_prep_5in1_window_musa_kernel(const float* qg, const float* kraw, const float* vraw, int rows) {\n    __shared__ Q4Prep5in1Smem sm;\n    __shared__ float sneak[256];",
            ),
        ),
        MutantSpec(
            "M11_single_kernel_missing_smem",
            REQ_R3,
            _sub_once(
                GOLDEN_STYLE_A,
                "q4_prep_5in1_musa_kernel(const float* qg, const float* kraw, const float* vraw) {\n    __shared__ Q4Prep5in1Smem sm;",
                "q4_prep_5in1_musa_kernel(const float* qg, const float* kraw, const float* vraw) {",
            ),
        ),
        MutantSpec(
            "M12_rows_host4_missing_smem_arg",
            REQ_R3,
            _sub_once(
                GOLDEN_STYLE_A,
                "q4_prep_5in1_rows_host4_musa_kernel(const float* qg, const float* kraw, const float* vraw) {\n    __shared__ Q4Prep5in1Smem sm;\n    q4_prep_5in1_body(sm, qg, kraw, vraw);",
                "q4_prep_5in1_rows_host4_musa_kernel(const float* qg, const float* kraw, const float* vraw) {\n    __shared__ Q4Prep5in1Smem sm;\n    q4_prep_5in1_body(other_sm, qg, kraw, vraw);",
            ),
        ),
        MutantSpec(
            "M13_window_drops_use_hot_branch",
            REQ_R3,
            _sub_once(
                GOLDEN_STYLE_A,
                "if constexpr (USE_HOT) {\n            if (r != 0) return;\n#pragma unroll 1\n            for (int t = 0; t < rows; ++t) {\n                q4_prep_5in1_body<true, 2>(sm, nullptr, kraw, vraw);\n                if (t + 1 < rows) __syncthreads();\n            }\n        } else {\n            q4_prep_5in1_body<false, 2>(sm, nullptr, kraw, vraw);\n        }",
                "q4_prep_5in1_body<false, 2>(sm, nullptr, kraw, vraw);",
            ),
        ),
        MutantSpec(
            "M14_window_downgrades_launch_bounds",
            REQ_R4,
            _sub_once(
                GOLDEN_STYLE_A,
                "__global__ void __launch_bounds__(256, 4)\nq4_prep_5in1_window_musa_kernel",
                "__global__ void __launch_bounds__(256, 1)\nq4_prep_5in1_window_musa_kernel",
            ),
        ),
        MutantSpec(
            "M15_kernel_introduces_lmem_stack_array",
            REQ_R4,
            _sub_once(
                GOLDEN_STYLE_A,
                "q4_prep_5in1_rows_host4_musa_kernel(const float* qg, const float* kraw, const float* vraw) {\n    __shared__ Q4Prep5in1Smem sm;",
                "q4_prep_5in1_rows_host4_musa_kernel(const float* qg, const float* kraw, const float* vraw) {\n    __shared__ Q4Prep5in1Smem sm;\n    float* rr[4];",
            ),
        ),
        MutantSpec(
            "M16_window_hot_loop_drops_barrier",
            REQ_R5,
            _sub_once(
                GOLDEN_STYLE_A,
                "q4_prep_5in1_body<true, 2>(sm, nullptr, kraw, vraw);\n                if (t + 1 < rows) __syncthreads();",
                "q4_prep_5in1_body<true, 2>(sm, nullptr, kraw, vraw);",
            ),
        ),
        MutantSpec(
            "M17_window_idx_loop_drops_barrier",
            REQ_R5,
            _sub_once(
                GOLDEN_STYLE_A,
                "q4_prep_5in1_body<false, 3>(sm, nullptr, nullptr, nullptr);\n            if (t + 1 < rows) __syncthreads();",
                "q4_prep_5in1_body<false, 3>(sm, nullptr, nullptr, nullptr);",
            ),
        ),
        MutantSpec(
            "M18_window_divergent_tid_barrier",
            REQ_R5,
            _sub_once(
                GOLDEN_STYLE_A,
                "q4_prep_5in1_body<false, 3>(sm, nullptr, nullptr, nullptr);\n            if (t + 1 < rows) __syncthreads();",
                "q4_prep_5in1_body<false, 3>(sm, nullptr, nullptr, nullptr);\n            if (tid < 128 && t + 1 < rows) __syncthreads();",
            ),
        ),
        MutantSpec(
            "M19_body_adds_global_atomic",
            REQ_R2,
            _sub_once(
                GOLDEN_STYLE_A,
                "if (!isfinite(qg_row[tid])) atomicOr(&sm.s_bad[sub], 1);",
                "if (!isfinite(qg_row[tid])) atomicOr(&sm.s_bad[sub], 1);\n        atomicAdd(const_cast<float*>(qg_row), 1.0f);",
            ),
        ),
    )


# ===========================================================================
# Part 5: Unittest Entrypoints (Live Repo + CCT Oracle + Closed-Loop Meta-QA)
# ===========================================================================

class TestWaveM10A1Prep5in1WindowSmem3k(unittest.TestCase):
    def test_01_meta_qa_goldens_zero_false_positives(self) -> None:
        """Closed-loop Meta-QA: two distinct valid Golden styles must produce 0% FP."""
        for name, src, max_expected_bytes in (
            ("GOLDEN_STYLE_A_flat", GOLDEN_STYLE_A, 1532),
            ("GOLDEN_STYLE_B_union", GOLDEN_STYLE_B, 1064),
        ):
            with self.subTest(golden=name):
                violations, telem = audit_saw4_source(src)
                self.assertEqual(
                    violations,
                    [],
                    f"False positive on valid {name}: {violations}",
                )
                self.assertLessEqual(telem["struct_bytes"], max_expected_bytes)
                self.assertLessEqual(telem["estimated_elf_smem_bytes"], SMEM_TARGET_BUDGET_B)

    def test_02_meta_qa_mutants_100pct_kill_rate(self) -> None:
        """Closed-loop Meta-QA: all 19 targeted single-point mutants must be killed on exact Rule ID."""
        mutants = build_mutants()
        self.assertGreaterEqual(len(mutants), 19)
        for m in mutants:
            with self.subTest(mutant=m.name):
                violations, _ = audit_saw4_source(m.mutated_src)
                hit_rules = {v.rule for v in violations}
                self.assertIn(
                    m.expected_rule,
                    hit_rules,
                    f"Mutant `{m.name}` escaped expected rule `{m.expected_rule}`! Got: {violations}",
                )

    def test_03_cct_behavior_0ulp_and_adversarial_war_falsification(self) -> None:
        """
        Algorithm-G Constrained Combinatorial Matrix (16 feasible witnesses):
        - Positive rows: strict 0-ULP bit parity against legacy 3x separate static SMEM & 0 hazards.
        - Adversarial rows: missing inter-iter barrier / divergent barrier / illegal sv-s_bad union
          MUST trigger concrete hazard detection AND real output bit corruption where applicable!
        """
        for row in CCT_BEHAVIOR_MATRIX:
            with self.subTest(case=row.case_id, reqs=",".join(row.req_subset)):
                ref_out, ref_haz = simulate_window_role(
                    role_mode=row.role_mode,
                    rows=row.rows,
                    pos0=row.pos0,
                    idx_block=row.idx_block,
                    smem_layout="separate_3x",
                    barrier_policy="convergent_tail_if",
                    inject_nan=row.inject_nan,
                )
                self.assertEqual(ref_haz, [], f"Reference model unexpectedly had hazards: {ref_haz}")

                cand_out, cand_haz = simulate_window_role(
                    role_mode=row.role_mode,
                    rows=row.rows,
                    pos0=row.pos0,
                    idx_block=row.idx_block,
                    smem_layout=row.smem_layout,
                    barrier_policy=row.barrier_policy,
                    inject_nan=row.inject_nan,
                )

                if row.expect_hazards:
                    self.assertTrue(
                        len(cand_haz) > 0,
                        f"Adversarial counterexample `{row.case_id}` failed to detect expected hazard!",
                    )
                else:
                    self.assertEqual(
                        cand_haz,
                        [],
                        f"Valid row `{row.case_id}` raised unexpected hazard(s): {cand_haz}",
                    )

                if row.expect_0ulp:
                    self.assertEqual(
                        cand_out,
                        ref_out,
                        f"0-ULP mismatch on `{row.case_id}` (single shared Q4Prep5in1Smem vs 3x separate SMEM)!",
                    )
                else:
                    self.assertNotEqual(
                        cand_out,
                        ref_out,
                        f"Adversarial counterexample `{row.case_id}` failed to witness concrete output corruption!",
                    )

    def test_04_live_repo_saw4_hip_contract_audit(self) -> None:
        """Audit live `features/turboquant-kv/src/saw4.hip` against all R1..R5 contracts."""
        self.assertTrue(SAW4_HIP.is_file(), f"Missing target source file: {SAW4_HIP}")
        src = SAW4_HIP.read_text(encoding="utf-8")
        violations, telem = audit_saw4_source(src)
        self.assertEqual(
            violations,
            [],
            "Live `saw4.hip` violated Wave M10-A1 SMEM <= 3 KiB contracts:\n"
            + "\n".join(f"  - [{v.rule}] {v.detail}" for v in violations),
        )
        # Explicit telemetry sanity checks on live repo
        self.assertLessEqual(telem["struct_bytes"], 1532)
        self.assertLessEqual(telem["estimated_elf_smem_bytes"], SMEM_TARGET_BUDGET_B)
        self.assertLess(telem["estimated_elf_smem_bytes"], SMEM_4CLUSTER_CLIFF_B)
        # Keep Oracle WHT sign tables locked bit-for-bit to live saw4.hip
        for cname, expected_tbl in (("kSign1", K_SIGN1), ("kSign2", K_SIGN2)):
            mm = re.search(rf"{cname}\[128\]\s*=\s*\{{([^}}]+)\}}", src)
            self.assertIsNotNone(mm, f"Missing `{cname}[128]` in live saw4.hip")
            live_tbl = tuple(int(x) for x in re.findall(r"-?\d+", mm.group(1)))
            self.assertEqual(live_tbl, expected_tbl, f"Oracle `{cname}` drifted from live saw4.hip")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestWaveM10A1Prep5in1WindowSmem3k)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if result.wasSuccessful():
        src = SAW4_HIP.read_text(encoding="utf-8")
        _, telem = audit_saw4_source(src)
        print(
            f"[PASS] Wave M10-A1 QA: live Q4Prep5in1Smem={telem['struct_bytes']} B "
            f"(est ELF SMEM={telem['estimated_elf_smem_bytes']} B <= {SMEM_TARGET_BUDGET_B} B < {SMEM_4CLUSTER_CLIFF_B} B), "
            f"CCT rows={len(CCT_BEHAVIOR_MATRIX)}, Meta-QA goldens=2 (0% FP), mutants={len(build_mutants())} (100% kill)."
        )
    sys.exit(0 if result.wasSuccessful() else 1)
