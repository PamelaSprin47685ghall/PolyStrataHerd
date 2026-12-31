#!/usr/bin/env python3
"""Wave X41-B Independent Adversarial QA Test Suite:
Eliminate the sole 136 B Local-Memory SPILL hot kernels in `decode.cu.o`:
  - `imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel<R>` (`R in {4, 8}`)
  - `imma_mixed2_u4u8_prequant_gdn_conv_r8_kernel`

Ordered Requirement Set (N = 3, R1 < R2 < R3):
  R1_STATIC_0SPILL_CONTRACT:
    - Both kernels serialize `do_ba` (`if (tid < 32)`) into Wave X20-C single-acc
      row-serial loops (`#pragma unroll 1` over `r` and `k4i`, single `ba` acc,
      zero parallel `ba0..ba7` / `dp_ba_word` unroll explosion), preserving
      `sm.sx[r * 32 + tid] = ba;` and both `__syncthreads()` barriers in `do_ba`.
    - `load_x_bounded` uses 32-bit `uint32_t` indexing (zero 64-bit `size_t`
      index expansion) while keeping `(r < rows) ? ... : 0x80808080u`.
    - Main K-loop (`for (int kt = 0; kt < 16; ++kt)`) has `#pragma unroll 1`,
      single-operand X32-A LICM barriers under `#if defined(__MUSA_ARCH__)`
      (`asm volatile("" : "+R"(kt) :: "memory");` and `asm volatile("" : "+R"(tid));`,
      strictly forbidding multi-`+R` operand merging), an `asm volatile("" ::: "memory");`
      live-range split strictly between `dp_word(w_cur.y, ...)` and `dp_word(w_cur.z, ...)`,
      mutable `tid` (compiles cleanly under `__MUSA_ARCH__`), preserved 1-deep `w_nxt`
      prefetch, and 0 `__syncthreads()` inside the K-loop.
    - Existing locks remain intact (`__launch_bounds__(256, 4)`, `sizeof(sm) <= 2048u`,
      0 `__shfl*`, 0 `atomic*`, 0 thread-local arrays).
  R2_256FIBER_0ULP_EPOCH_AND_MPROTECT:
    - Real-extracted kernels (`seqs4_slc<4>`, `seqs4_slc<8>`, `r8`) + real-extracted
      reduction helpers (`imma_tree32_sum_u`, `imma_reduce4_u32_pair_smem`) compiled
      with `g++ -std=c++20 -O2 -ffp-contract=off -fsanitize=undefined`.
    - 256-fiber `ucontext` cooperative scheduler (Forward / Reverse / Prime schedules),
      lethal `0x5A` SMEM poisoning before every CTA, and a 512-word Barrier-Epoch
      SMEM RAW/WAR/WAW/UNINIT detector intercepting every `sm.sx` and `sm.sv` access.
    - Table-driven Constrained Combinatorial Testing over Algorithm G axes:
      `kernel {slc<4>, slc<8>, r8} x rows {1..8} x ba_row {0, vh-1, vh, 2*vh-1, OOR-, OOR+, overlap_conv}`
      `x d_parity {null, all0, all1, mixed} x snaps {0x00, 0x01, 0xA5, 0xFF, null_ptr}`
      `x sched {Forward, Reverse, Prime}` + real Qwen4 `(16, 32)` 192-CTA boundary slice
      + extreme scales / softplus >20 saturation / FMA cancellation witnesses.
    - Tight `mprotect(PROT_NONE)` front/back guard-page subprocesses (preceded by an
      independent 1-byte OOB `SIGSEGV` positive witness) proving inactive rows (`r >= rows`)
      never touch OOB `x_u32`, `ba_base`, `wqkv_base`, `beta_out`, `alpha_out`, `qkv_out`,
      `qkv_gate_out`, `past`, or `snap_past`.
  R3_ADVERSARIAL_MUTATION_KILL_MATRIX:
    - 16 surgical single-fault mutants (12 static/compile-time + 4 dynamic compiled:
      Barrier-Epoch RAW race, 0-ULP sm.sx corruption, `mprotect` OOB `SIGSEGV`,
      `__MUSA_ARCH__` `const int tid` compile failure) — 16/16 killed.

Pure local CPU + `g++ -std=c++20`. Never modifies repo files or touches remote GPU.
"""

from __future__ import annotations

import pathlib
import re
import shutil
import signal
import subprocess
import tempfile
import unittest
from typing import Callable, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
REPACK_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

K_SLC = "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel"
K_R8 = "imma_mixed2_u4u8_prequant_gdn_conv_r8_kernel"


# =============================================================================
# Lexical parsing & real-source extraction helpers
# =============================================================================

def mask_source(src: str) -> str:
    """Blank comments and string/char literal bodies while preserving length and newlines."""
    out = list(src)
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            out[i] = out[i + 1] = " "
            i += 2
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
            continue
        if c == "/" and nxt == "*":
            out[i] = out[i + 1] = " "
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] != "\n":
                    out[i] = " "
                i += 1
            if i + 1 < n:
                out[i] = out[i + 1] = " "
                i += 2
            continue
        if c in ('"', "'"):
            q = c
            out[i] = " "
            i += 1
            while i < n:
                if src[i] == "\\":
                    out[i] = " "
                    if i + 1 < n:
                        out[i + 1] = " "
                    i += 2
                    continue
                if src[i] == q:
                    out[i] = " "
                    i += 1
                    break
                if src[i] != "\n":
                    out[i] = " "
                i += 1
            continue
        i += 1
    return "".join(out)


def find_matching(masked: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(open_idx, len(masked)):
        ch = masked[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_function_def(src: str, name: str) -> Optional[Tuple[str, str, str]]:
    """Return (full_def_with_template_and_attrs, params_str, body_str) or None."""
    masked = mask_source(src)
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(masked):
        po = m.end() - 1
        pc = find_matching(masked, po, "(", ")")
        if pc < 0:
            continue
        rest = masked[pc + 1 :]
        m_brace = re.match(r"[\s\w:()\"<>]*\{", rest)
        if not m_brace:
            continue
        bo = pc + 1 + m_brace.end() - 1
        bc = find_matching(masked, bo, "{", "}")
        if bc < 0:
            continue
        # Walk backwards across declaration prefix lines (template / __global__ / __device__).
        line_start = src.rfind("\n", 0, m.start()) + 1
        start = line_start
        while start > 0:
            prev_end = start - 1
            prev_start = src.rfind("\n", 0, prev_end) + 1
            prev_line = masked[prev_start:prev_end].strip()
            if (
                prev_line.startswith("template")
                or "__global__" in prev_line
                or "__device__" in prev_line
                or "__launch_bounds__" in prev_line
                or "__forceinline__" in prev_line
                or prev_line in ("static", "inline", "static inline")
            ):
                start = prev_start
            else:
                break
        return src[start : bc + 1], src[po + 1 : pc], src[bo + 1 : bc]
    return None


def extract_block_after_pattern(src: str, pattern: str) -> Optional[Tuple[int, int, str]]:
    """Find first `{ ... }` block following regex `pattern` on masked `src`. Returns (start, end, raw_block)."""
    masked = mask_source(src)
    m = re.search(pattern, masked)
    if not m:
        return None
    bo = masked.find("{", m.end() - 1)
    if bo < 0:
        return None
    bc = find_matching(masked, bo, "{", "}")
    if bc < 0:
        return None
    return m.start(), bc + 1, src[m.start() : bc + 1]


def find_local_arrays_in_body(body: str) -> List[str]:
    clean = mask_source(body)
    while True:
        m = re.search(r"\b__shared__\s+(?:union|struct)(?:\s+\w+)?\s*\{", clean)
        if not m:
            break
        bo = clean.find("{", m.start())
        bc = find_matching(clean, bo, "{", "}")
        if bc < 0:
            break
        semi = clean.find(";", bc + 1)
        end = semi + 1 if semi >= 0 else bc + 1
        clean = clean[: m.start()] + " " * (end - m.start()) + clean[end:]
    clean = re.sub(r"\b__shared__\b[^;]*;", " ", clean)
    pat = re.compile(
        r"(?:^|[;{])\s*(?:const\s+)?(?:float|double|int|unsigned(?:\s+int)?|"
        r"uint\d+_t|int\d+_t|half2?|float[24]|uint[24]|int[24])\s+([A-Za-z_]\w*)\s*\[\s*[^\]]+\s*\]"
    )
    return [m.group(0).strip() for m in pat.finditer(clean)]


def extract_musa_arch_regions(raw_code: str) -> List[Tuple[int, int]]:
    """Return character ranges of `#if defined(__MUSA_ARCH__)` active branches (before `#else`/`#endif`)."""
    regions: List[Tuple[int, int]] = []
    stack: List[Tuple[bool, int, bool]] = []  # (is_musa_arch, start_pos, in_else)
    pos = 0
    for line in raw_code.splitlines(keepends=True):
        s = line.strip()
        if s.startswith("#if"):
            is_ma = bool(re.match(r"#if\s+defined\s*\(\s*__MUSA_ARCH__\s*\)|#ifdef\s+__MUSA_ARCH__\b", s))
            stack.append((is_ma, pos + len(line), False))
        elif s.startswith("#else") or s.startswith("#elif"):
            if stack:
                is_ma, st, in_else = stack[-1]
                if is_ma and not in_else:
                    regions.append((st, pos))
                stack[-1] = (is_ma, st, True)
        elif s.startswith("#endif"):
            if stack:
                is_ma, st, in_else = stack.pop()
                if is_ma and not in_else:
                    regions.append((st, pos))
        pos += len(line)
    return regions


def inside_any_region(idx: int, regions: Sequence[Tuple[int, int]]) -> bool:
    return any(lo <= idx < hi for lo, hi in regions)


def find_asm_statements(raw_code: str) -> List[Tuple[int, str]]:
    """Return list of (offset, raw_statement) for every `asm ...;` in `raw_code` (ignoring comments)."""
    out: List[Tuple[int, str]] = []
    # Strip comments only (keep string literals so asm constraints remain visible).
    no_cmt = list(raw_code)
    i, n = 0, len(raw_code)
    while i < n:
        c = raw_code[i]
        nxt = raw_code[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            while i < n and raw_code[i] != "\n":
                no_cmt[i] = " "
                i += 1
            continue
        if c == "/" and nxt == "*":
            no_cmt[i] = no_cmt[i + 1] = " "
            i += 2
            while i + 1 < n and not (raw_code[i] == "*" and raw_code[i + 1] == "/"):
                if raw_code[i] != "\n":
                    no_cmt[i] = " "
                i += 1
            if i + 1 < n:
                no_cmt[i] = no_cmt[i + 1] = " "
                i += 2
            continue
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if raw_code[i] == "\\":
                    i += 2
                    continue
                if raw_code[i] == q:
                    i += 1
                    break
                i += 1
            continue
        i += 1
    clean = "".join(no_cmt)
    for m in re.finditer(r"\b(?:__asm__|asm)\s*(?:volatile\s*)?\(", clean):
        po = clean.find("(", m.start())
        # Match parens respecting strings
        depth = 0
        j = po
        in_str: Optional[str] = None
        while j < len(clean):
            ch = clean[j]
            if in_str:
                if ch == "\\":
                    j += 2
                    continue
                if ch == in_str:
                    in_str = None
            else:
                if ch in ('"', "'"):
                    in_str = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        break
            j += 1
        semi = clean.find(";", j)
        end = (semi + 1) if semi >= 0 else (j + 1)
        out.append((m.start(), clean[m.start() : end]))
    return out


# =============================================================================
# R1: Static 0-SPILL & Legacy-Lock Contract Auditor
# =============================================================================

def audit_kernel_0spill(kname: str, kfull: str, kbody: str, is_templated_r: bool) -> List[Tuple[str, str]]:
    """Return list of (rule_id, detail) violations for one GDN SLC kernel."""
    errs: List[Tuple[str, str]] = []
    tag = "SLC" if is_templated_r else "R8"

    def add(code: str, msg: str) -> None:
        errs.append((f"{code}_{tag}", f"{kname}: {msg}"))

    kmasked = mask_source(kfull)
    kbmasked = mask_source(kbody)
    header = kmasked.split("{", 1)[0]

    # 1. Core occupancy / SMEM / safety locks (compatible with x17b & x40_gdn_conv_r8)
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", header):
        add("R1_LB", "missing __launch_bounds__(256, 4)")
    if is_templated_r and not (re.search(r"\bR\s*==\s*4\b", kbmasked) and re.search(r"\bR\s*==\s*8\b", kbmasked)):
        add("R1_TEMPLATE_R", "must support R in {4, 8}")
    if "load_chunk" in kbmasked:
        add("R1_NO_LOAD_CHUNK", "SLC-direct kernel must not use load_chunk")
    if re.search(r"\b__shfl\w*\s*\(", kbmasked):
        add("R1_0SHFL", "must be 0-__shfl")
    if re.search(r"\batomic[A-Za-z0-9_]*\s*\(", kbmasked):
        add("R1_0ATOMIC", "must be 0-atomic")
    local_arrs = find_local_arrays_in_body(kbody)
    if local_arrs:
        add("R1_0LMEM", f"thread-local arrays forbidden: {local_arrs}")
    if not re.search(r"\b__shared__\s+union(?:\s+\w+)?\s*\{", kbmasked):
        add("R1_SMEM_UNION", "missing __shared__ union")
    if not re.search(r"static_assert\s*\(\s*sizeof\s*\([^)]+\)\s*(?:==|<=)\s*2048u?\b", kbmasked):
        add("R1_SMEM_ASSERT", "missing static_assert(sizeof(sm) <= 2048u)")

    # 2. Mutable `tid` required for `asm volatile("" : "+R"(tid));` under __MUSA_ARCH__
    if re.search(r"\bconst\s+int\s+tid\s*=", kbmasked):
        add("R1_TID_MUTABLE", "`tid` must be mutable `int tid = ...` so `+R(tid)` compiles under __MUSA_ARCH__")
    elif not re.search(r"\bint\s+tid\s*=\s*(?:int\s*\(\s*)?threadIdx\.x", kbmasked):
        add("R1_TID_DECL", "missing `int tid = int(threadIdx.x);`")

    # 3. `load_x_bounded` 32-bit index narrowing & OOB guard
    lxb = extract_block_after_pattern(kbody, r"\bauto\s+load_x_bounded\s*=")
    if not lxb:
        add("R1_LXB_MISSING", "missing `load_x_bounded` lambda")
    else:
        lxb_raw = lxb[2]
        lxb_m = mask_source(lxb_raw)
        if not re.search(r"\br\s*<\s*rows\b", lxb_m) or "0x80808080" not in lxb_m.lower():
            add("R1_LXB_OOB_GUARD", "load_x_bounded must guard `r < rows` with `0x80808080u`")
        if re.search(r"\b(?:size_t|uint64_t|int64_t|uintptr_t)\b", lxb_m):
            add("R1_LXB_64BIT_IDX", "load_x_bounded must use 32-bit uint32_t indexing (64-bit size_t causes VGPR bloat)")
        if not re.search(
            r"x_u32\s*\[\s*(?:uint32_t\s*\(\s*r\s*\)\s*\*\s*512u?\s*\+\s*uint32_t\s*\(\s*wo\s*\)|"
            r"uint32_t\s*\(\s*r\s*\*\s*512u?\s*\+\s*wo\s*\))\s*\]",
            lxb_m,
        ):
            add("R1_LXB_U32_FORM", f"load_x_bounded must index x_u32 with 32-bit uint32_t math; got: {lxb_raw.strip()}")

    # 4. `if (do_ba)` row-serialized single-accumulator X20-C loop (eliminates V=124 / PRIV=136 B spill)
    doba = extract_block_after_pattern(kbody, r"\bif\s*\(\s*do_ba\s*\)")
    if not doba:
        add("R1_DOBA_MISSING", "missing `if (do_ba)` block")
    else:
        doba_raw = doba[2]
        doba_m = mask_source(doba_raw)
        t32 = extract_block_after_pattern(doba_raw, r"\bif\s*\(\s*tid\s*<\s*32\s*\)")
        if not t32:
            add("R1_DOBA_TID32", "missing `if (tid < 32)` block inside `if (do_ba)`")
        else:
            t32_raw = t32[2]
            t32_m = mask_source(t32_raw)
            if re.search(r"\bba[1-7]\b", t32_m) or "dp_ba_word" in t32_m:
                add("R1_DOBA_NO_UNROLLED_8ACC", "forbid parallel ba0..ba7 accumulators / dp_ba_word unroll in do_ba")
            if re.search(r"#pragma\s+unroll\s*(?:\n|$|(?![1]\b)\d+)", t32_raw):
                add("R1_DOBA_FORBID_FULL_UNROLL", "do_ba loops must use `#pragma unroll 1`, never bare `#pragma unroll`")
            r_bound = r"R" if is_templated_r else r"8"
            if not re.search(
                rf"#pragma\s+unroll\s+1\s*\n\s*for\s*\(\s*int\s+r\s*=\s*0\s*;\s*r\s*<\s*{r_bound}\s*;\s*\+\+r\s*\)",
                t32_raw,
            ):
                add("R1_DOBA_ROW_LOOP", f"missing `#pragma unroll 1` row-serial loop `for (int r = 0; r < {r_bound}; ++r)`")
            if not re.search(
                r"#pragma\s+unroll\s+1\s*\n\s*for\s*\(\s*int\s+k4i\s*=\s*0\s*;\s*k4i\s*<\s*4\s*;\s*\+\+k4i\s*\)",
                t32_raw,
            ):
                add("R1_DOBA_K4I_LOOP", "missing `#pragma unroll 1` inner loop `for (int k4i = 0; k4i < 4; ++k4i)`")
            if not re.search(r"\b(?:unsigned\s+int|uint32_t)\s+ba\s*=\s*0u?\s*;", t32_m):
                add("R1_DOBA_SINGLE_ACC", "missing single accumulator `unsigned int ba = 0u;` inside row loop")
            if len(re.findall(r"\bload_x_bounded\s*\(\s*r\s*,", t32_m)) < 4:
                add("R1_DOBA_LOAD_X_BOUNDED", "do_ba must load all 4 words via `load_x_bounded(r, ...)`")
            if not re.search(r"sm\.sx\s*\[\s*r\s*\*\s*32\s*\+\s*tid\s*\]\s*=\s*ba\s*;", t32_m):
                add("R1_DOBA_SMEM_STORE", "do_ba must store single acc to `sm.sx[r * 32 + tid] = ba;`")
            # Ensure both barriers exist inside `if (do_ba)`: Sync1 after tid<32 write, Sync2 at end of do_ba
            after_t32 = doba_m[t32[1] :]
            syncs = [m.start() for m in re.finditer(r"\b__syncthreads\s*\(\s*\)", after_t32)]
            tree_m = re.search(r"\bimma_tree32_sum_u\s*\(", after_t32)
            if len(syncs) < 2 or tree_m is None or not (syncs[0] < tree_m.start() < syncs[-1]):
                add(
                    "R1_DOBA_BARRIERS",
                    "if (do_ba) must keep Sync1 between sm.sx write & imma_tree32_sum_u AND Sync2 after beta/alpha write",
                )

    # 5. Main K-loop: `#pragma unroll 1`, X32-A single-operand LICM fences under __MUSA_ARCH__,
    #    mid-loop memory fence between w_cur.y and w_cur.z, preserved w_nxt 1-deep prefetch, 0 barriers.
    kloop = extract_block_after_pattern(
        kbody,
        r"#pragma\s+unroll\s+1\s*\n\s*for\s*\(\s*int\s+kt\s*=\s*0\s*;\s*kt\s*<\s*16\s*;\s*\+\+kt\s*\)",
    )
    if not kloop:
        add("R1_KLOOP_MISSING", "missing `#pragma unroll 1` main K-loop `for (int kt = 0; kt < 16; ++kt)`")
    else:
        kl_raw = kloop[2]
        kl_m = mask_source(kl_raw)
        if re.search(r"\b__syncthreads\s*\(", kl_m):
            add("R1_KLOOP_0BARRIER", "main K-loop must contain 0 __syncthreads()")
        # Preserved 1-deep w_nxt prefetch (CDM-5A law)
        if not (
            re.search(r"\bw_nxt\b", kl_m)
            and re.search(r"kt\s*\+\s*1\s*<\s*16", kl_m)
            and re.search(r"w_cur\s*=\s*w_nxt\s*;", kl_m)
        ):
            add("R1_KLOOP_WNXT_PREFETCH", "must preserve 1-deep `w_nxt` prefetch (CDM-5A)")

        ma_regions = extract_musa_arch_regions(kl_raw)
        asms = find_asm_statements(kl_raw)
        found_kt_fence = False
        found_tid_fence = False
        mid_fence_positions: List[int] = []

        for off, stmt in asms:
            plus_r_count = len(re.findall(r'"\s*\+R\s*"', stmt))
            if plus_r_count > 1:
                add("R1_NO_MULTI_PLUS_R", f"multi-+R operand asm forbidden on mp_21: {stmt.strip()}")
            if re.search(r'"\s*\+R\s*"\s*\(\s*kt\s*\)', stmt) and '"memory"' in stmt:
                if inside_any_region(off, ma_regions):
                    found_kt_fence = True
                else:
                    add("R1_LICM_KT_GUARD", "`+R(kt)` asm must sit inside `#if defined(__MUSA_ARCH__)`")
            if re.search(r'"\s*\+R\s*"\s*\(\s*tid\s*\)', stmt):
                if inside_any_region(off, ma_regions):
                    found_tid_fence = True
                else:
                    add("R1_LICM_TID_GUARD", "`+R(tid)` asm must sit inside `#if defined(__MUSA_ARCH__)`")
            if plus_r_count == 0 and '"memory"' in stmt and re.search(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)', stmt):
                mid_fence_positions.append(off)

        if not found_kt_fence:
            add("R1_LICM_KT", 'missing `#if defined(__MUSA_ARCH__)` single-operand `asm volatile("" : "+R"(kt) :: "memory");`')
        if not found_tid_fence:
            add("R1_LICM_TID", 'missing `#if defined(__MUSA_ARCH__)` single-operand `asm volatile("" : "+R"(tid));`')

        m_wy = re.search(r"dp_word\s*\(\s*w_cur\.y\b", kl_m)
        m_wz = re.search(r"dp_word\s*\(\s*w_cur\.z\b", kl_m)
        if not (m_wy and m_wz and any(m_wy.end() <= p <= m_wz.start() for p in mid_fence_positions)):
            add("R1_MID_MEM_FENCE", 'missing `asm volatile("" ::: "memory");` between `dp_word(w_cur.y, ...)` and `dp_word(w_cur.z, ...)`')

    # Whole-kernel sweep against multi-+R operand erratum
    for _off, stmt in find_asm_statements(kbody):
        if len(re.findall(r'"\s*\+R\s*"', stmt)) > 1:
            add("R1_GLOBAL_MULTI_PLUS_R", f"multi-+R asm anywhere in kernel forbidden on mp_21: {stmt.strip()}")

    return errs


def audit_all_static(hip_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    for kname, is_tpl in ((K_SLC, True), (K_R8, False)):
        kdef = extract_function_def(hip_src, kname)
        if kdef is None:
            errs.append((f"R1_MISSING_{'SLC' if is_tpl else 'R8'}", f"missing kernel {kname}"))
        else:
            errs.extend(audit_kernel_0spill(kname, kdef[0], kdef[2], is_tpl))
    return errs


# =============================================================================
# Source-to-Tracked-SMEM Rewriter (for 256-fiber Barrier-Epoch RAW/WAR/WAW check)
# =============================================================================

def rewrite_helper_to_tracked(fn_src: str, name: str) -> str:
    """Templatize pointer parameter of real extracted SMEM reduction helper so TrackedSlice passes through."""
    if name == "imma_tree32_sum_u":
        res, n = re.subn(
            r"uint32_t\s+imma_tree32_sum_u\s*\(\s*const\s+uint32_t\s*\*\s*(\w+)\s*\)",
            r"uint32_t imma_tree32_sum_u(_SmemPtr \1)",
            fn_src,
            count=1,
        )
        if n != 1:
            raise RuntimeError("failed to templatize imma_tree32_sum_u")
        return "template <typename _SmemPtr>\n" + res
    if name == "imma_reduce4_u32_pair_smem":
        res, n = re.subn(
            r"void\s+imma_reduce4_u32_pair_smem\s*\(\s*unsigned\s+int\s*&\s*(\w+)\s*,\s*unsigned\s+int\s*&\s*(\w+)\s*,\s*uint32_t\s*\*\s*(\w+)\s*\)",
            r"void imma_reduce4_u32_pair_smem(unsigned int& \1, unsigned int& \2, _SmemPtr \3)",
            fn_src,
            count=1,
        )
        if n != 1:
            raise RuntimeError("failed to templatize imma_reduce4_u32_pair_smem")
        return "template <typename _SmemPtr>\n" + res
    raise ValueError(name)


def rewrite_kernel_for_tracked_256fiber(kernel_src: str, is_templated_r: bool) -> str:
    """Replace `__shared__ union { ... } sm;` with size check on original union + TrackedGdnSmem<R>."""
    masked = mask_source(kernel_src)
    m = re.search(r"\b__shared__\s+union\s*\{", masked)
    if not m:
        raise RuntimeError("cannot find `__shared__ union {` in kernel")
    bo = masked.find("{", m.start())
    bc = find_matching(masked, bo, "{", "}")
    if bc < 0:
        raise RuntimeError("unmatched brace in __shared__ union")
    semi = masked.find(";", bc + 1)
    if semi < 0:
        raise RuntimeError("missing semicolon after __shared__ union")
    var_name = kernel_src[bc + 1 : semi].strip()
    inner = kernel_src[bo + 1 : bc]
    r_expr = "R" if is_templated_r else "8"
    replacement = (
        f"union _OrigGdnSmem {{{inner}}};\n"
        f"    static_assert(sizeof(_OrigGdnSmem) <= 2048u, \"original SMEM union exceeds 2,048 B\");\n"
        f"    TrackedGdnSmem<{r_expr}> {var_name};"
    )
    out = kernel_src[: m.start()] + replacement + kernel_src[semi + 1 :]
    # Rewrite kernel's own `static_assert(sizeof(sm) ...)` to check `_OrigGdnSmem`
    out = re.sub(
        rf"sizeof\s*\(\s*{re.escape(var_name)}\s*\)",
        "sizeof(_OrigGdnSmem)",
        out,
    )
    return out


# =============================================================================
# C++20 256-Fiber ucontext + 0x5A Poison + Barrier-Epoch + mprotect Harness
# =============================================================================

HARNESS_PRELUDE = r'''
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <stdexcept>
#include <functional>
#include <ucontext.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static

using std::size_t;

struct Dim3 { int x, y, z; };
static Dim3 threadIdx{0, 0, 0};
static Dim3 blockIdx{0, 0, 0};

struct alignas(16) uint4 {
    uint32_t x, y, z, w;
    uint4() = default;
    uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) : x(a), y(b), z(c), w(d) {}
};
static inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return uint4(a, b, c, d);
}

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t s = c;
    s += ((a >>  0) & 0xFFu) * ((b >>  0) & 0xFFu);
    s += ((a >>  8) & 0xFFu) * ((b >>  8) & 0xFFu);
    s += ((a >> 16) & 0xFFu) * ((b >> 16) & 0xFFu);
    s += ((a >> 24) & 0xFFu) * ((b >> 24) & 0xFFu);
    return s;
}

static inline int __popc(unsigned int x) { return __builtin_popcount(x); }

static inline float __fmul_rn(float a, float b) {
    volatile float p = a * b;
    return p;
}

struct ImmaGdnSeqConv4 {
    int n_seq = 0;
    int first0 = 0, rows0 = 0;
    int first1 = 0, rows1 = 0;
    int first2 = 0, rows2 = 0;
    int first3 = 0, rows3 = 0;
    float* past0 = nullptr; float* snap0 = nullptr;
    float* past1 = nullptr; float* snap1 = nullptr;
    float* past2 = nullptr; float* snap2 = nullptr;
    float* past3 = nullptr; float* snap3 = nullptr;
    const uint8_t* d_parity = nullptr;
};

// ============================================================================
// 256-Fiber ucontext Scheduler + Lethal 0x5A SMEM Poison + Barrier-Epoch Detector
// ============================================================================
static constexpr int kFib = 256;
static constexpr size_t kStackSz = 128 * 1024;

alignas(16) static uint32_t g_smem_words[512];
struct SmemWordMeta {
    int write_epoch;
    int write_lane;
    int read_epoch;
    int read_lane; // >=0 single reader lane, -2 multiple readers in this epoch
};
static SmemWordMeta g_smem_meta[512];
static int g_barrier_epoch = 0;
static int g_current_lane = 0;
static int g_current_bx = 0;
static std::string g_race_error;

static inline void smem_check_bounds(int idx) {
    if (idx < 0 || idx >= 512) {
        g_race_error = "SMEM_OOB idx=" + std::to_string(idx) + " lane=" + std::to_string(g_current_lane);
        throw std::runtime_error(g_race_error);
    }
}

static inline uint32_t smem_read_word(int idx) {
    smem_check_bounds(idx);
    auto& m = g_smem_meta[idx];
    if (m.write_epoch < 0) {
        g_race_error = "SMEM_UNINIT_READ word=" + std::to_string(idx) +
                       " lane=" + std::to_string(g_current_lane) +
                       " epoch=" + std::to_string(g_barrier_epoch) +
                       " bx=" + std::to_string(g_current_bx);
        throw std::runtime_error(g_race_error);
    }
    if (m.write_epoch == g_barrier_epoch && m.write_lane != g_current_lane) {
        g_race_error = "SMEM_RAW_RACE word=" + std::to_string(idx) +
                       " writer=" + std::to_string(m.write_lane) +
                       " reader=" + std::to_string(g_current_lane) +
                       " epoch=" + std::to_string(g_barrier_epoch) +
                       " bx=" + std::to_string(g_current_bx);
        throw std::runtime_error(g_race_error);
    }
    if (m.read_epoch != g_barrier_epoch) {
        m.read_epoch = g_barrier_epoch;
        m.read_lane = g_current_lane;
    } else if (m.read_lane != g_current_lane) {
        m.read_lane = -2; // multiple readers in same epoch (RAR is legal)
    }
    return g_smem_words[idx];
}

static inline void smem_write_word(int idx, uint32_t val) {
    smem_check_bounds(idx);
    auto& m = g_smem_meta[idx];
    if (m.write_epoch == g_barrier_epoch && m.write_lane != g_current_lane) {
        g_race_error = "SMEM_WAW_RACE word=" + std::to_string(idx) +
                       " prev_writer=" + std::to_string(m.write_lane) +
                       " writer=" + std::to_string(g_current_lane) +
                       " epoch=" + std::to_string(g_barrier_epoch) +
                       " bx=" + std::to_string(g_current_bx);
        throw std::runtime_error(g_race_error);
    }
    if (m.read_epoch == g_barrier_epoch && m.read_lane != g_current_lane) {
        g_race_error = "SMEM_WAR_RACE word=" + std::to_string(idx) +
                       " reader=" + std::to_string(m.read_lane) +
                       " writer=" + std::to_string(g_current_lane) +
                       " epoch=" + std::to_string(g_barrier_epoch) +
                       " bx=" + std::to_string(g_current_bx);
        throw std::runtime_error(g_race_error);
    }
    m.write_epoch = g_barrier_epoch;
    m.write_lane = g_current_lane;
    g_smem_words[idx] = val;
}

struct TrackedU32Ref {
    int idx;
    operator uint32_t() const { return smem_read_word(idx); }
    TrackedU32Ref& operator=(uint32_t v) { smem_write_word(idx, v); return *this; }
};

struct TrackedF32Ref {
    int idx;
    operator float() const {
        uint32_t u = smem_read_word(idx);
        float f;
        std::memcpy(&f, &u, sizeof(float));
        return f;
    }
    TrackedF32Ref& operator=(float f) {
        uint32_t u;
        std::memcpy(&u, &f, sizeof(uint32_t));
        smem_write_word(idx, u);
        return *this;
    }
};

struct TrackedU32Ptr {
    int base = 0;
    TrackedU32Ref operator[](int off) const { return TrackedU32Ref{base + off}; }
    TrackedU32Ptr operator+(int off) const { return TrackedU32Ptr{base + off}; }
};

struct TrackedF32Row {
    int base = 0;
    TrackedF32Ref operator[](int col) const { return TrackedF32Ref{base + col}; }
};

template <int R>
struct TrackedF32Mat {
    TrackedF32Row operator[](int r) const {
        if (r < 0 || r >= R) {
            throw std::runtime_error("SMEM_SV_ROW_OOB r=" + std::to_string(r));
        }
        return TrackedF32Row{r * 64};
    }
};

template <int R>
struct TrackedGdnSmem {
    TrackedU32Ptr sx{0};
    TrackedF32Mat<R> sv{};
};

struct Fiber {
    ucontext_t ctx;
    char* stack;
    int state; // 0=ready, 1=barrier, 2=done
};
static Fiber g_fib[kFib];
static ucontext_t g_sched_ctx;
static std::function<void()> g_cta_body;
static long long g_swaps = 0;
static int g_deadlock = 0;
static bool g_stacks_ready = false;
static std::exception_ptr g_fiber_exc = nullptr;

static void sched_alloc_stacks() {
    if (g_stacks_ready) return;
    for (int i = 0; i < kFib; ++i) {
        void* p = mmap(nullptr, kStackSz, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { std::perror("mmap stack"); std::abort(); }
        g_fib[i].stack = static_cast<char*>(p);
    }
    g_stacks_ready = true;
}

static void fiber_entry() {
    const int lane = g_current_lane;
    try {
        g_cta_body();
    } catch (...) {
        g_fiber_exc = std::current_exception();
        g_fib[lane].state = 2;
        swapcontext(&g_fib[lane].ctx, &g_sched_ctx);
        std::abort();
    }
    g_fib[lane].state = 2;
    swapcontext(&g_fib[lane].ctx, &g_sched_ctx);
    std::abort();
}

static inline void __syncthreads() {
    const int lane = g_current_lane;
    g_fib[lane].state = 1;
    swapcontext(&g_fib[lane].ctx, &g_sched_ctx);
}

static void run_cta_256(int bx, int sched_mode, const std::function<void()>& fn) {
    sched_alloc_stacks();
    // Lethal 0x5A poison (u32=0x5A5A5A5A != 0x80808080, f32=+9.6e15 > 0) + reset Barrier-Epoch metadata.
    std::memset(g_smem_words, 0x5A, sizeof(g_smem_words));
    for (int i = 0; i < 512; ++i) g_smem_meta[i] = {-1, -1, -1, -1};
    g_barrier_epoch = 0;
    g_current_bx = bx;
    g_race_error.clear();
    g_fiber_exc = nullptr;
    g_cta_body = fn;
    g_deadlock = 0;
    g_swaps = 0;
    blockIdx = {bx, 0, 0};

    for (int i = 0; i < kFib; ++i) {
        g_fib[i].state = 0;
        if (getcontext(&g_fib[i].ctx) != 0) { std::perror("getcontext"); std::abort(); }
        g_fib[i].ctx.uc_stack.ss_sp = g_fib[i].stack;
        g_fib[i].ctx.uc_stack.ss_size = kStackSz;
        g_fib[i].ctx.uc_link = &g_sched_ctx;
        makecontext(&g_fib[i].ctx, fiber_entry, 0);
    }

    int phase = 0;
    while (true) {
        if (g_fiber_exc) std::rethrow_exception(g_fiber_exc);
        int ready = 0, barr = 0, done = 0;
        for (int i = 0; i < kFib; ++i) {
            if (g_fib[i].state == 0) ++ready;
            else if (g_fib[i].state == 1) ++barr;
            else if (g_fib[i].state == 2) ++done;
        }
        if (done == kFib) break;
        if (g_swaps > 80000000LL) { g_deadlock = 1; break; }
        if (ready == 0) {
            if (barr == kFib) {
                for (int i = 0; i < kFib; ++i) g_fib[i].state = 0;
                ++g_barrier_epoch;
                ++phase;
                continue;
            }
            g_deadlock = 1;
            break;
        }
        int pick = -1;
        if (sched_mode == 0) {
            for (int i = 0; i < kFib; ++i) if (g_fib[i].state == 0) { pick = i; break; }
        } else if (sched_mode == 1) {
            for (int i = kFib - 1; i >= 0; --i) if (g_fib[i].state == 0) { pick = i; break; }
        } else {
            const int start = (phase * 73 + 19) & (kFib - 1);
            for (int k = 0; k < kFib; ++k) {
                const int idx = (start + k * 101) & (kFib - 1);
                if (g_fib[idx].state == 0) { pick = idx; break; }
            }
        }
        if (pick < 0) { g_deadlock = 1; break; }
        g_current_lane = pick;
        threadIdx = {pick, 0, 0};
        swapcontext(&g_sched_ctx, &g_fib[pick].ctx);
        ++g_swaps;
    }
    if (g_fiber_exc) std::rethrow_exception(g_fiber_exc);
    if (g_deadlock) throw std::runtime_error("256-fiber barrier deadlock (divergent __syncthreads)");
}

// ============================================================================
// Extracted real helpers + extracted real kernels (injected below)
// ============================================================================
@EXTRACTED_CODE@

// ============================================================================
// Independent Pure-Scalar Contig64 Packers & 0-ULP Ground-Truth Oracle
// ============================================================================
struct Lcg {
    uint32_t s;
    explicit Lcg(uint32_t seed) : s(seed) {}
    uint32_t next() { s = s * 1664525u + 1013904223u; return s; }
    float uniform(float lo, float hi) {
        return lo + (float(next() & 0xFFFFFFu) / float(0x1000000u)) * (hi - lo);
    }
};

struct PackedMat {
    std::vector<uint8_t> raw;
    size_t scales_off = 0;
    size_t wsums_off = 0;
    int n_out = 0;
    int n_pad = 0;
};

static inline size_t align16(size_t x) { return (x + 15u) & ~size_t(15u); }

// Pack U4 logical weights w_u4[mr * 2048 + c] (0..15) into Contig64 layout for n_in = 2048.
static PackedMat pack_u4_contig64_2048(const std::vector<uint8_t>& w_u4,
                                       const std::vector<float>& scales,
                                       int n_out, int n_pad) {
    PackedMat out;
    out.n_out = n_out;
    out.n_pad = n_pad;
    const int nb = n_pad / 64;
    const size_t data_bytes = size_t(nb) * 16u * 256u * sizeof(uint4);
    out.scales_off = align16(data_bytes);
    out.wsums_off = align16(out.scales_off + size_t(n_pad) * sizeof(float));
    const size_t total = align16(out.wsums_off + size_t(n_pad) * sizeof(uint32_t));
    out.raw.assign(total, 0u);

    auto* wp = reinterpret_cast<uint4*>(out.raw.data());
    auto* sc = reinterpret_cast<float*>(out.raw.data() + out.scales_off);
    auto* ws = reinterpret_cast<uint32_t*>(out.raw.data() + out.wsums_off);

    for (int mr = 0; mr < n_out; ++mr) {
        sc[mr] = scales[size_t(mr)];
        uint32_t rsum = 0u;
        const int blk = mr >> 6;
        const int r64 = mr & 63;
        for (int c = 0; c < 2048; ++c) {
            const uint32_t v = uint32_t(w_u4[size_t(mr) * 2048u + size_t(c)] & 0xFu);
            rsum += v;
            const int wo = c >> 2;
            const int b = c & 3;
            const int kt = wo >> 5;
            const int rem = wo & 31;
            const int k4 = rem & 3;
            const int g8 = rem >> 3;
            const int is_hi = (rem >> 2) & 1;
            const int tid = r64 * 4 + k4;
            uint4& cell = wp[size_t(blk) * 16u * 256u + size_t(kt) * 256u + size_t(tid)];
            uint32_t* wfield = (g8 == 0) ? &cell.x : (g8 == 1) ? &cell.y : (g8 == 2) ? &cell.z : &cell.w;
            *wfield |= (v << (b * 8 + (is_hi ? 4 : 0)));
        }
        ws[mr] = rsum;
    }
    return out;
}

// Pack U8 logical weights w_u8[mr * 2048 + c] (0..255) into Contig64 layout for ba (n_in = 2048).
// Kernel reads: bwp = base + ba_row * 4; bwp[tid * 256 + k4i] -> words at ko = tid*16 + k4i + {0,4,8,12}.
static PackedMat pack_u8_contig64_2048(const std::vector<uint8_t>& w_u8,
                                       const std::vector<float>& scales,
                                       int n_out) {
    PackedMat out;
    out.n_out = n_out;
    out.n_pad = ((n_out + 63) / 64) * 64;
    const size_t data_bytes = size_t(32) * 256u * sizeof(uint4); // >= 64 rows x 512 u32
    const size_t row_cap = size_t(std::max(out.n_pad, 64));
    const size_t need_data = std::max(data_bytes, (size_t(31) * 256u + size_t(row_cap) * 4u + 4u) * sizeof(uint4));
    out.scales_off = align16(need_data);
    out.wsums_off = align16(out.scales_off + row_cap * sizeof(float));
    const size_t total = align16(out.wsums_off + row_cap * sizeof(uint32_t));
    out.raw.assign(total, 0u);

    auto* wp = reinterpret_cast<uint4*>(out.raw.data());
    auto* sc = reinterpret_cast<float*>(out.raw.data() + out.scales_off);
    auto* ws = reinterpret_cast<uint32_t*>(out.raw.data() + out.wsums_off);

    for (int mr = 0; mr < n_out; ++mr) {
        sc[mr] = scales[size_t(mr)];
        uint32_t rsum = 0u;
        for (int c = 0; c < 2048; ++c) rsum += uint32_t(w_u8[size_t(mr) * 2048u + size_t(c)]);
        ws[mr] = rsum;
        for (int tile = 0; tile < 32; ++tile) {
            for (int k4i = 0; k4i < 4; ++k4i) {
                auto pack_word = [&](int wo) -> uint32_t {
                    const size_t base = size_t(mr) * 2048u + size_t(wo) * 4u;
                    return uint32_t(w_u8[base + 0])
                         | (uint32_t(w_u8[base + 1]) << 8)
                         | (uint32_t(w_u8[base + 2]) << 16)
                         | (uint32_t(w_u8[base + 3]) << 24);
                };
                const int ko = tile * 16 + k4i;
                wp[size_t(mr * 4) + size_t(tile) * 256u + size_t(k4i)] = make_uint4(
                    pack_word(ko + 0), pack_word(ko + 4), pack_word(ko + 8), pack_word(ko + 12));
            }
        }
    }
    return out;
}

static bool bit_eq_f(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

static void assert_vec_0ulp(const char* name, const std::vector<float>& got,
                            const std::vector<float>& ref, const char* tag) {
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "[%s] %s size mismatch %zu vs %zu\n", tag, name, got.size(), ref.size());
        std::exit(2);
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (!bit_eq_f(got[i], ref[i])) {
            uint32_t ug, ur;
            std::memcpy(&ug, &got[i], 4);
            std::memcpy(&ur, &ref[i], 4);
            std::fprintf(stderr, "[%s] %s 0-ULP mismatch at [%zu]: got=%.9g (0x%08x) ref=%.9g (0x%08x)\n",
                         tag, name, i, got[i], ug, ref[i], ur);
            std::exit(3);
        }
    }
}

// Guard-page allocator (front + back PROT_NONE pages; right-aligns payload against trailing guard page
// when align_right=true so 1-element OOB read/write immediately triggers hardware SIGSEGV).
struct GuardedBuf {
    void* base = nullptr;
    size_t map_len = 0;
    uint8_t* ptr = nullptr;
    size_t payload_bytes = 0;

    static GuardedBuf alloc(size_t bytes, bool align_right) {
        const size_t pg = size_t(sysconf(_SC_PAGESIZE));
        const size_t body = std::max<size_t>(pg, ((bytes + pg - 1) / pg) * pg);
        const size_t total = pg + body + pg;
        void* p = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { std::perror("mmap guard"); std::abort(); }
        if (mprotect(p, pg, PROT_NONE) != 0) { std::perror("mprotect front"); std::abort(); }
        if (mprotect(static_cast<uint8_t*>(p) + pg + body, pg, PROT_NONE) != 0) {
            std::perror("mprotect back"); std::abort();
        }
        uint8_t* mid = static_cast<uint8_t*>(p) + pg;
        std::memset(mid, 0xCC, body);
        uint8_t* pay = align_right ? (mid + body - bytes) : mid;
        // Ensure 16-byte alignment when possible (only shifts if bytes itself not 16B aligned).
        if (align_right && (reinterpret_cast<uintptr_t>(pay) & 15u) != 0u && bytes >= 16u) {
            // Keep tight back guard: exact-byte OOB catches even 4B reads; caller chooses align_right=true on 4B-aligned payloads.
        }
        return GuardedBuf{p, total, pay, bytes};
    }
    void release() {
        if (base) { munmap(base, map_len); base = nullptr; ptr = nullptr; }
    }
};

struct SeqSpec {
    int first = 0;
    int cnt = 0;
    bool has_snap = true;
    uint8_t parity = 0;
};

struct CaseRow {
    const char* name;
    int kind; // 0=slc<4>, 1=slc<8>, 2=r8
    int rows;
    int conv_dim;
    int v_heads;
    int wqkv_n_out;
    int nb_wqkv;
    int sched_mode;
    bool use_d_parity;
    std::vector<SeqSpec> seqs; // used by slc<4> / slc<8>
    unsigned snaps;            // used by r8
    bool snap_past_nonnull;    // used by r8
    int data_mode;             // 0=random, 1=extreme/sat/neg, 2=fma_cancel, 3=all_zero_ff
    std::vector<int> blks;     // empty => run all 0..nb_wqkv-1
    uint32_t seed;
};

static void run_case_0ulp(const CaseRow& c) {
    Lcg rng(c.seed);
    const int n_in = 2048;
    const int ba_n_out = 2 * c.v_heads;
    const int n_pad = c.nb_wqkv * 64;

    // 1. Build quantized compact X (rows x 2048 uint8 packed into 512 u32)
    std::vector<uint8_t> x_bytes(size_t(c.rows) * size_t(n_in));
    std::vector<uint32_t> x_u32(size_t(c.rows) * 512u, 0u);
    std::vector<float> x_scales(size_t(c.rows));
    std::vector<uint32_t> x_sums(size_t(c.rows), 0u);
    for (int r = 0; r < c.rows; ++r) {
        if (c.data_mode == 1) x_scales[r] = (r & 1) ? -0.075f : 0.0625f;
        else if (c.data_mode == 3) x_scales[r] = (r == 0) ? 0.0f : 0.03125f;
        else x_scales[r] = rng.uniform(-0.08f, 0.08f);
        uint32_t xs = 0u;
        for (int k = 0; k < n_in; ++k) {
            uint8_t v = 0;
            if (c.data_mode == 3) v = (r == 0) ? 0u : ((r == 1) ? 0xFFu : 0x80u);
            else if (c.data_mode == 1) v = uint8_t(((k * 17 + r * 31) & 1) ? 0xFFu : 0x01u);
            else v = uint8_t(rng.next() & 0xFFu);
            x_bytes[size_t(r) * size_t(n_in) + size_t(k)] = v;
            xs += v;
        }
        x_sums[r] = xs;
        for (int wo = 0; wo < 512; ++wo) {
            const size_t b = size_t(r) * size_t(n_in) + size_t(wo) * 4u;
            x_u32[size_t(r) * 512u + size_t(wo)] = uint32_t(x_bytes[b + 0])
                | (uint32_t(x_bytes[b + 1]) << 8)
                | (uint32_t(x_bytes[b + 2]) << 16)
                | (uint32_t(x_bytes[b + 3]) << 24);
        }
    }

    // 2. Build wqkv U4 & ba U8
    std::vector<uint8_t> wqkv_u4(size_t(c.wqkv_n_out) * size_t(n_in));
    std::vector<float> wqkv_sc(size_t(c.wqkv_n_out));
    for (int mr = 0; mr < c.wqkv_n_out; ++mr) {
        wqkv_sc[mr] = (c.data_mode == 1) ? ((mr & 1) ? -0.02f : 0.03f) : rng.uniform(-0.04f, 0.04f);
        for (int k = 0; k < n_in; ++k) {
            wqkv_u4[size_t(mr) * size_t(n_in) + size_t(k)] =
                (c.data_mode == 3) ? uint8_t((mr & 1) ? 15u : 0u) : uint8_t(rng.next() & 0xFu);
        }
    }
    const float wqkv_os = (c.data_mode == 1) ? -1.25f : 0.75f;
    PackedMat pm_wqkv = pack_u4_contig64_2048(wqkv_u4, wqkv_sc, c.wqkv_n_out, n_pad);

    std::vector<uint8_t> ba_u8(size_t(ba_n_out) * size_t(n_in));
    std::vector<float> ba_sc(static_cast<size_t>(ba_n_out), 0.0f);
    for (int mr = 0; mr < ba_n_out; ++mr) {
        ba_sc[mr] = (c.data_mode == 1) ? 0.05f : rng.uniform(-0.03f, 0.03f);
        for (int k = 0; k < n_in; ++k) {
            ba_u8[size_t(mr) * size_t(n_in) + size_t(k)] =
                (c.data_mode == 3) ? uint8_t((mr & 1) ? 0xFFu : 0x80u) : uint8_t(rng.next() & 0xFFu);
        }
    }
    const float ba_os = (c.data_mode == 1) ? 1.5f : 0.85f;
    PackedMat pm_ba = pack_u8_contig64_2048(ba_u8, ba_sc, ba_n_out);

    // 3. Build conv_w, dt, a
    std::vector<float> conv_w(size_t(c.conv_dim) * 4u);
    for (int mr = 0; mr < c.conv_dim; ++mr) {
        if (c.data_mode == 2) {
            // FMA cancellation witness: non-exact products whose sum cancels to small residual.
            conv_w[size_t(mr) * 4u + 0] = 1.0000003f;
            conv_w[size_t(mr) * 4u + 1] = -1.0000001f;
            conv_w[size_t(mr) * 4u + 2] = 0.33333334f;
            conv_w[size_t(mr) * 4u + 3] = -0.33333328f;
        } else {
            for (int j = 0; j < 4; ++j) conv_w[size_t(mr) * 4u + size_t(j)] = rng.uniform(-0.6f, 0.6f);
        }
    }
    std::vector<float> dt(size_t(c.v_heads)), a_vec(size_t(c.v_heads));
    for (int h = 0; h < c.v_heads; ++h) {
        // Deliberately trigger g > 20.0f saturation on even heads in extreme mode
        dt[h] = (c.data_mode == 1 && (h % 2 == 0)) ? 26.5f : rng.uniform(-2.5f, 3.5f);
        a_vec[h] = rng.uniform(-0.4f, -0.02f);
    }

    // 4. Determine active block list
    std::vector<int> blks = c.blks;
    if (blks.empty()) {
        for (int b = 0; b < c.nb_wqkv; ++b) blks.push_back(b);
    }
    const int z_start = c.conv_dim >> 6;
    const int ba_start = (z_start + ba_n_out <= c.nb_wqkv) ? z_start : 0;

    // Helper: compute pure-scalar exact matmul values for a given blk
    auto scalar_wqkv = [&](int r, int mr) -> float {
        const auto* wb = pm_wqkv.raw.data();
        const float ws = reinterpret_cast<const float*>(wb + pm_wqkv.scales_off)[mr] * wqkv_os;
        const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + pm_wqkv.wsums_off)[mr];
        uint32_t dot = 0u;
        for (int k = 0; k < n_in; ++k) {
            dot += uint32_t(wqkv_u4[size_t(mr) * size_t(n_in) + size_t(k)]) *
                   uint32_t(x_bytes[size_t(r) * size_t(n_in) + size_t(k)]);
        }
        const int32_t sd = int32_t(dot - (wsu << 7) - (x_sums[r] << 3) + (2048u << 10));
        return float(sd) * (ws * x_scales[r]);
    };

    // Outputs with sentinel fill so untouched regions are also verified!
    const float kSentinel = -777.25f;
    std::vector<float> qkv_gate_got(size_t(c.rows) * size_t(c.wqkv_n_out), kSentinel);
    std::vector<float> qkv_gate_ref = qkv_gate_got;
    std::vector<float> qkv_out_got(size_t(c.rows) * size_t(c.conv_dim), kSentinel);
    std::vector<float> qkv_out_ref = qkv_out_got;
    std::vector<float> beta_got(size_t(c.rows) * size_t(c.v_heads), kSentinel);
    std::vector<float> beta_ref = beta_got;
    std::vector<float> alpha_got(size_t(c.rows) * size_t(c.v_heads), kSentinel);
    std::vector<float> alpha_ref = alpha_got;

    // Scalar oracle for ba_row across executed blocks
    for (int blk : blks) {
        if (blk >= c.nb_wqkv) continue;
        const int ba_row = blk - ba_start;
        if (ba_row >= 0 && ba_row < ba_n_out && ba_row < 2 * c.v_heads) {
            const auto* ba_wb = pm_ba.raw.data();
            const float ws = reinterpret_cast<const float*>(ba_wb + pm_ba.scales_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + pm_ba.wsums_off)[ba_row];
            const int r_cap = (c.kind == 0) ? 4 : 8;
            for (int r = 0; r < c.rows && r < r_cap; ++r) {
                uint32_t dot = 0u;
                for (int k = 0; k < n_in; ++k) {
                    dot += uint32_t(ba_u8[size_t(ba_row) * size_t(n_in) + size_t(k)]) *
                           uint32_t(x_bytes[size_t(r) * size_t(n_in) + size_t(k)]);
                }
                const float vb = float(int32_t(dot - ((wsu + x_sums[r]) << 7) + 2048u * 16384u)) * (ws * x_scales[r]);
                if (ba_row < c.v_heads) {
                    beta_ref[size_t(r) * size_t(c.v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-vb));
                } else {
                    const int h = ba_row - c.v_heads;
                    const float g = vb + dt[h];
                    alpha_ref[size_t(r) * size_t(c.v_heads) + size_t(h)] =
                        expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_vec[h]);
                }
            }
        }
    }

    if (c.kind == 0 || c.kind == 1) {
        // Multi-seq seqs4_slc<4> or seqs4_slc<8>
        const int n_seq = int(c.seqs.size());
        std::vector<std::vector<float>> past_got(static_cast<size_t>(n_seq));
        std::vector<std::vector<float>> past_ref(static_cast<size_t>(n_seq));
        std::vector<std::vector<float>> snap_got(static_cast<size_t>(n_seq));
        std::vector<std::vector<float>> snap_ref(static_cast<size_t>(n_seq));
        std::vector<uint8_t> parity_buf(size_t(n_seq), 0u);
        for (int s = 0; s < n_seq; ++s) {
            past_got[s].resize(size_t(c.conv_dim) * 3u);
            snap_got[s].resize(size_t(c.conv_dim) * 3u);
            for (size_t i = 0; i < past_got[s].size(); ++i) {
                past_got[s][i] = rng.uniform(-1.2f, 1.2f);
                snap_got[s][i] = rng.uniform(-1.2f, 1.2f);
            }
            past_ref[s] = past_got[s];
            snap_ref[s] = snap_got[s];
            parity_buf[s] = c.seqs[s].parity;
        }
        ImmaGdnSeqConv4 sc{};
        sc.n_seq = n_seq;
        sc.d_parity = c.use_d_parity ? parity_buf.data() : nullptr;
        auto bind_seq = [&](int idx, int& f, int& rr, float*& p, float*& sn) {
            if (idx < n_seq) {
                f = c.seqs[idx].first;
                rr = c.seqs[idx].cnt;
                p = past_got[idx].data();
                sn = c.seqs[idx].has_snap ? snap_got[idx].data() : nullptr;
            }
        };
        bind_seq(0, sc.first0, sc.rows0, sc.past0, sc.snap0);
        bind_seq(1, sc.first1, sc.rows1, sc.past1, sc.snap1);
        bind_seq(2, sc.first2, sc.rows2, sc.past2, sc.snap2);
        bind_seq(3, sc.first3, sc.rows3, sc.past3, sc.snap3);

        // Scalar ground truth for executed blocks
        for (int blk : blks) {
            if (blk >= c.nb_wqkv) continue;
            for (int col = 0; col < 64; ++col) {
                const int mr = blk * 64 + col;
                if (mr < c.conv_dim) {
                    const float* wc = conv_w.data() + size_t(mr) * 4u;
                    for (int s = 0; s < n_seq; ++s) {
                        const bool flip = c.use_d_parity && (parity_buf[s] != 0u);
                        const bool has_sn = c.seqs[s].has_snap;
                        float* cur_p = (flip && has_sn) ? snap_ref[s].data() : past_ref[s].data();
                        float* alt_p = (flip && has_sn) ? past_ref[s].data() : (has_sn ? snap_ref[s].data() : nullptr);
                        float* p = cur_p + size_t(mr) * 3u;
                        float s0 = p[0], s1 = p[1], s2 = p[2];
                        for (int r = 0; r < c.seqs[s].cnt; ++r) {
                            const int row = c.seqs[s].first + r;
                            const float vr = scalar_wqkv(row, mr);
                            const float sum = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + vr * wc[3];
                            s0 = s1; s1 = s2; s2 = vr;
                            if (r == 0 && alt_p && (!c.use_d_parity || c.seqs[s].cnt == 2)) {
                                float* ps = alt_p + size_t(mr) * 3u;
                                ps[0] = s0; ps[1] = s1; ps[2] = s2;
                            }
                            qkv_out_ref[size_t(row) * size_t(c.conv_dim) + size_t(mr)] =
                                sum * (1.0f / (1.0f + expf(-sum)));
                        }
                        p[0] = s0; p[1] = s1; p[2] = s2;
                    }
                } else if (mr < c.wqkv_n_out) {
                    for (int r = 0; r < c.rows; ++r) {
                        qkv_gate_ref[size_t(r) * size_t(c.wqkv_n_out) + size_t(mr)] = scalar_wqkv(r, mr);
                    }
                }
            }
        }

        for (int blk : blks) {
            run_cta_256(blk, c.sched_mode, [&] {
                if (c.kind == 0) {
                    imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel<4>(
                        x_u32.data(), x_scales.data(), x_sums.data(), c.rows,
                        pm_wqkv.raw.data(), pm_wqkv.scales_off, pm_wqkv.wsums_off, c.wqkv_n_out, c.nb_wqkv, wqkv_os,
                        pm_ba.raw.data(), pm_ba.scales_off, pm_ba.wsums_off, ba_n_out, ba_os,
                        qkv_gate_got.data(), conv_w.data(), sc, qkv_out_got.data(),
                        dt.data(), a_vec.data(), alpha_got.data(), beta_got.data(),
                        c.conv_dim, c.v_heads);
                } else {
                    imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel<8>(
                        x_u32.data(), x_scales.data(), x_sums.data(), c.rows,
                        pm_wqkv.raw.data(), pm_wqkv.scales_off, pm_wqkv.wsums_off, c.wqkv_n_out, c.nb_wqkv, wqkv_os,
                        pm_ba.raw.data(), pm_ba.scales_off, pm_ba.wsums_off, ba_n_out, ba_os,
                        qkv_gate_got.data(), conv_w.data(), sc, qkv_out_got.data(),
                        dt.data(), a_vec.data(), alpha_got.data(), beta_got.data(),
                        c.conv_dim, c.v_heads);
                }
            });
        }

        assert_vec_0ulp("qkv_gate_out", qkv_gate_got, qkv_gate_ref, c.name);
        assert_vec_0ulp("qkv_out", qkv_out_got, qkv_out_ref, c.name);
        assert_vec_0ulp("beta_out", beta_got, beta_ref, c.name);
        assert_vec_0ulp("alpha_out", alpha_got, alpha_ref, c.name);
        for (int s = 0; s < n_seq; ++s) {
            assert_vec_0ulp("past_s", past_got[s], past_ref[s], c.name);
            assert_vec_0ulp("snap_s", snap_got[s], snap_ref[s], c.name);
        }
    } else {
        // Single-seq r8_kernel with arbitrary snaps bitmask
        std::vector<float> past_got(size_t(c.conv_dim) * 3u);
        for (size_t i = 0; i < past_got.size(); ++i) {
            past_got[i] = (c.data_mode == 2) ? (1.0f + 0.001f * float(i & 15u)) : rng.uniform(-1.5f, 1.5f);
        }
        std::vector<float> past_ref = past_got;
        const size_t snap_stride = size_t(c.conv_dim) * 3u + 17u; // deliberate non-aligned gap sentinel
        const int n_snaps = __builtin_popcount(c.snaps & ((1u << c.rows) - 1u));
        std::vector<float> snap_got(size_t(std::max(1, n_snaps)) * snap_stride, kSentinel);
        std::vector<float> snap_ref = snap_got;

        for (int blk : blks) {
            if (blk >= c.nb_wqkv) continue;
            for (int col = 0; col < 64; ++col) {
                const int mr = blk * 64 + col;
                if (mr < c.conv_dim) {
                    const float* wc = conv_w.data() + size_t(mr) * 4u;
                    float* st = past_ref.data() + size_t(mr) * 3u;
                    float s0 = st[0], s1 = st[1], s2 = st[2];
                    for (int r = 0; r < c.rows; ++r) {
                        const float vr = scalar_wqkv(r, mr);
                        const float sum = fmaf(vr, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
                        s0 = s1; s1 = s2; s2 = vr;
                        if (c.snap_past_nonnull && ((c.snaps >> r) & 1u)) {
                            const size_t slot = size_t(__builtin_popcount(c.snaps & ((1u << r) - 1u))) * snap_stride;
                            float* dst = snap_ref.data() + slot + size_t(mr) * 3u;
                            dst[0] = s0; dst[1] = s1; dst[2] = s2;
                        }
                        qkv_out_ref[size_t(r) * size_t(c.conv_dim) + size_t(mr)] =
                            sum * (1.0f / (1.0f + expf(-sum)));
                    }
                    st[0] = s0; st[1] = s1; st[2] = s2;
                } else if (mr < c.wqkv_n_out) {
                    for (int r = 0; r < c.rows; ++r) {
                        qkv_gate_ref[size_t(r) * size_t(c.wqkv_n_out) + size_t(mr)] = scalar_wqkv(r, mr);
                    }
                }
            }
        }

        for (int blk : blks) {
            run_cta_256(blk, c.sched_mode, [&] {
                imma_mixed2_u4u8_prequant_gdn_conv_r8_kernel(
                    x_u32.data(), x_scales.data(), x_sums.data(), c.rows,
                    pm_wqkv.raw.data(), pm_wqkv.scales_off, pm_wqkv.wsums_off, c.wqkv_n_out, c.nb_wqkv, wqkv_os,
                    pm_ba.raw.data(), pm_ba.scales_off, pm_ba.wsums_off, ba_n_out, ba_os,
                    qkv_gate_got.data(), conv_w.data(), past_got.data(), qkv_out_got.data(),
                    dt.data(), a_vec.data(), alpha_got.data(), beta_got.data(),
                    c.conv_dim, c.v_heads,
                    c.snap_past_nonnull ? snap_got.data() : nullptr, snap_stride, c.snaps);
            });
        }

        assert_vec_0ulp("qkv_gate_out", qkv_gate_got, qkv_gate_ref, c.name);
        assert_vec_0ulp("qkv_out", qkv_out_got, qkv_out_ref, c.name);
        assert_vec_0ulp("past", past_got, past_ref, c.name);
        assert_vec_0ulp("snap_past", snap_got, snap_ref, c.name);
        assert_vec_0ulp("beta_out", beta_got, beta_ref, c.name);
        assert_vec_0ulp("alpha_out", alpha_got, alpha_ref, c.name);
    }
    std::printf("PASS_CASE %s\n", c.name);
}

static void run_mprotect_oob(int kind, int rows, bool align_right) {
    // Tight guard pages on ALL active buffers: x_u32, x_scales, x_sums, wqkv, ba,
    // qkv_gate_out, qkv_out, past, snap, beta_out, alpha_out.
    const int conv_dim = 256, v_heads = 4, ba_n_out = 8, wqkv_n_out = 768, nb_wqkv = 12;
    const int n_pad = nb_wqkv * 64;
    Lcg rng(9911u + uint32_t(kind * 100 + rows));

    std::vector<uint8_t> wqkv_u4(size_t(wqkv_n_out) * 2048u, 5u);
    std::vector<float> wqkv_sc(size_t(wqkv_n_out), 0.02f);
    PackedMat pm_wqkv = pack_u4_contig64_2048(wqkv_u4, wqkv_sc, wqkv_n_out, n_pad);

    std::vector<uint8_t> ba_u8(size_t(ba_n_out) * 2048u, 0x93u);
    std::vector<float> ba_sc(size_t(ba_n_out), 0.01f);
    PackedMat pm_ba = pack_u8_contig64_2048(ba_u8, ba_sc, ba_n_out);

    auto g_xu32 = GuardedBuf::alloc(size_t(rows) * 512u * sizeof(uint32_t), align_right);
    auto g_xsc  = GuardedBuf::alloc(size_t(rows) * sizeof(float), align_right);
    auto g_xsu  = GuardedBuf::alloc(size_t(rows) * sizeof(uint32_t), align_right);
    auto g_wqkv = GuardedBuf::alloc(pm_wqkv.raw.size(), align_right);
    auto g_ba   = GuardedBuf::alloc(pm_ba.raw.size(), align_right);
    auto g_qg   = GuardedBuf::alloc(size_t(rows) * size_t(wqkv_n_out) * sizeof(float), align_right);
    auto g_qo   = GuardedBuf::alloc(size_t(rows) * size_t(conv_dim) * sizeof(float), align_right);
    auto g_cw   = GuardedBuf::alloc(size_t(conv_dim) * 4u * sizeof(float), align_right);
    auto g_past = GuardedBuf::alloc(size_t(conv_dim) * 3u * sizeof(float), align_right);
    auto g_snap = GuardedBuf::alloc(size_t(conv_dim) * 3u * sizeof(float) * size_t(kind == 2 ? 2 : 1), align_right);
    auto g_dt   = GuardedBuf::alloc(size_t(v_heads) * sizeof(float), align_right);
    auto g_a    = GuardedBuf::alloc(size_t(v_heads) * sizeof(float), align_right);
    auto g_al   = GuardedBuf::alloc(size_t(rows) * size_t(v_heads) * sizeof(float), align_right);
    auto g_be   = GuardedBuf::alloc(size_t(rows) * size_t(v_heads) * sizeof(float), align_right);

    auto* xu32 = reinterpret_cast<uint32_t*>(g_xu32.ptr);
    auto* xsc  = reinterpret_cast<float*>(g_xsc.ptr);
    auto* xsu  = reinterpret_cast<uint32_t*>(g_xsu.ptr);
    for (int r = 0; r < rows; ++r) {
        xsc[r] = 0.05f;
        xsu[r] = 2048u * 128u;
        for (int wo = 0; wo < 512; ++wo) xu32[size_t(r) * 512u + size_t(wo)] = 0x81828384u ^ rng.next();
    }
    std::memcpy(g_wqkv.ptr, pm_wqkv.raw.data(), pm_wqkv.raw.size());
    std::memcpy(g_ba.ptr, pm_ba.raw.data(), pm_ba.raw.size());
    auto* cw = reinterpret_cast<float*>(g_cw.ptr);
    for (int i = 0; i < conv_dim * 4; ++i) cw[i] = 0.25f;
    auto* past = reinterpret_cast<float*>(g_past.ptr);
    for (int i = 0; i < conv_dim * 3; ++i) past[i] = 0.1f;
    auto* dt = reinterpret_cast<float*>(g_dt.ptr);
    auto* av = reinterpret_cast<float*>(g_a.ptr);
    for (int h = 0; h < v_heads; ++h) { dt[h] = 0.5f; av[h] = -0.2f; }

    ImmaGdnSeqConv4 sc{};
    sc.n_seq = 1;
    sc.first0 = 0;
    sc.rows0 = rows;
    sc.past0 = past;
    sc.snap0 = reinterpret_cast<float*>(g_snap.ptr);

    for (int blk = 0; blk < nb_wqkv; ++blk) {
        run_cta_256(blk, 1, [&] {
            if (kind == 0) {
                imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel<4>(
                    xu32, xsc, xsu, rows,
                    g_wqkv.ptr, pm_wqkv.scales_off, pm_wqkv.wsums_off, wqkv_n_out, nb_wqkv, 1.0f,
                    g_ba.ptr, pm_ba.scales_off, pm_ba.wsums_off, ba_n_out, 1.0f,
                    reinterpret_cast<float*>(g_qg.ptr), cw, sc, reinterpret_cast<float*>(g_qo.ptr),
                    dt, av, reinterpret_cast<float*>(g_al.ptr), reinterpret_cast<float*>(g_be.ptr),
                    conv_dim, v_heads);
            } else if (kind == 1) {
                imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel<8>(
                    xu32, xsc, xsu, rows,
                    g_wqkv.ptr, pm_wqkv.scales_off, pm_wqkv.wsums_off, wqkv_n_out, nb_wqkv, 1.0f,
                    g_ba.ptr, pm_ba.scales_off, pm_ba.wsums_off, ba_n_out, 1.0f,
                    reinterpret_cast<float*>(g_qg.ptr), cw, sc, reinterpret_cast<float*>(g_qo.ptr),
                    dt, av, reinterpret_cast<float*>(g_al.ptr), reinterpret_cast<float*>(g_be.ptr),
                    conv_dim, v_heads);
            } else {
                imma_mixed2_u4u8_prequant_gdn_conv_r8_kernel(
                    xu32, xsc, xsu, rows,
                    g_wqkv.ptr, pm_wqkv.scales_off, pm_wqkv.wsums_off, wqkv_n_out, nb_wqkv, 1.0f,
                    g_ba.ptr, pm_ba.scales_off, pm_ba.wsums_off, ba_n_out, 1.0f,
                    reinterpret_cast<float*>(g_qg.ptr), cw, past, reinterpret_cast<float*>(g_qo.ptr),
                    dt, av, reinterpret_cast<float*>(g_al.ptr), reinterpret_cast<float*>(g_be.ptr),
                    conv_dim, v_heads,
                    reinterpret_cast<float*>(g_snap.ptr), size_t(conv_dim) * 3u, 0x5u);
            }
        });
    }

    g_xu32.release(); g_xsc.release(); g_xsu.release(); g_wqkv.release(); g_ba.release();
    g_qg.release(); g_qo.release(); g_cw.release(); g_past.release(); g_snap.release();
    g_dt.release(); g_a.release(); g_al.release(); g_be.release();
    std::printf("PASS_MPROTECT kind=%d rows=%d align_right=%d\n", kind, rows, int(align_right));
}

int main(int argc, char** argv) {
    const std::string mode = (argc >= 2) ? argv[1] : "all";

    if (mode == "sigsegv_witness") {
        auto gb = GuardedBuf::alloc(64, true);
        volatile uint8_t x = gb.ptr[64]; // 1 byte into trailing PROT_NONE page -> SIGSEGV!
        (void)x;
        return 0;
    }
    if (mode == "mprotect_all") {
        for (bool ar : {true, false}) {
            run_mprotect_oob(0, 1, ar);
            run_mprotect_oob(0, 2, ar);
            run_mprotect_oob(0, 3, ar);
            run_mprotect_oob(1, 1, ar);
            run_mprotect_oob(1, 5, ar);
            run_mprotect_oob(1, 7, ar);
            run_mprotect_oob(2, 5, ar);
            run_mprotect_oob(2, 6, ar);
        }
        return 0;
    }
    if (mode == "mprotect_r8_5") {
        run_mprotect_oob(2, 5, true);
        return 0;
    }
    if (mode == "fast_slc8") {
        // Minimal fast witness for dynamic mutant kill (covers do_ba + conv4 + gate + reverse sched)
        run_case_0ulp({"mut_slc8_r6_rev", 1, 6, 256, 4, 768, 12, 1, true,
                       {{0, 2, true, 0}, {2, 2, true, 1}, {4, 2, false, 1}}, 0u, false, 0,
                       {0, 4, 7, 8, 11}, 7001u});
        return 0;
    }

    // Compact Algorithm-G Table-Driven CCT Matrix across all 3 kernels & interactions:
    // Axes: kernel {slc<4>, slc<8>, r8} x rows {1..8} x ba_row {0, vh-1, vh, 2*vh-1, OOR-, OOR+, conv_overlap}
    //       x d_parity {null, 0, 1, mixed} x snaps {0, 0x01, 0xA5, 0xFF, null} x sched {0, 1, 2}
    const std::vector<CaseRow> table = {
        // --- slc<4>: rows 1, 2, 3, 4; d_parity null/0/1/mixed; ba_row all boundaries + OOR+ ---
        {"slc4_r1_nullpar_fwd",      0, 1, 256, 4, 896, 14, 0, false, {{0, 1, true, 0}}, 0u, false, 0, {}, 101u},
        {"slc4_r2_par0_rev",         0, 2, 256, 4, 768, 12, 1, true,  {{0, 2, true, 0}}, 0u, false, 1, {}, 102u},
        {"slc4_r3_par1_prime",       0, 3, 256, 4, 768, 12, 2, true,  {{0, 1, true, 1}, {1, 2, true, 1}}, 0u, false, 0, {}, 103u},
        {"slc4_r4_mixed_overlap_ba", 0, 4, 256, 4, 512,  8, 1, true,  {{0, 1, false, 0}, {1, 2, true, 1}, {3, 1, true, 0}}, 0u, false, 3, {}, 104u},

        // --- slc<8>: rows 1, 4, 5, 6, 7, 8; d_parity null/0/1/mixed; tail wqkv_n_out%64!=0 ---
        {"slc8_r1_degenerate_rev",   1, 1, 256, 4, 768, 12, 1, false, {{0, 1, true, 0}}, 0u, false, 3, {}, 201u},
        {"slc8_r5_mixed_par_prime",  1, 5, 256, 4, 880, 14, 2, true,  {{0, 2, true, 0}, {2, 1, true, 1}, {3, 2, true, 1}}, 0u, false, 0, {}, 202u},
        {"slc8_r6_extreme_sat_rev",  1, 6, 256, 4, 768, 12, 1, true,  {{0, 2, true, 1}, {2, 2, true, 0}, {4, 2, false, 1}}, 0u, false, 1, {}, 203u},
        {"slc8_r7_nullpar_fwd",      1, 7, 256, 4, 512,  8, 0, false, {{0, 2, true, 0}, {2, 2, true, 0}, {4, 2, false, 0}, {6, 1, true, 0}}, 0u, false, 0, {}, 204u},
        {"slc8_r8_4seq_mixed_rev",   1, 8, 256, 4, 768, 12, 1, true,  {{0, 2, true, 0}, {2, 2, true, 1}, {4, 2, true, 0}, {6, 2, true, 1}}, 0u, false, 0, {}, 205u},

        // --- r8_kernel: rows 1, 5, 6, 7, 8; snaps {0, 0x01, 0xA5, 0xFF, null_ptr}; FMA cancellation ---
        {"r8_r1_snaps0_fwd",         2, 1, 256, 4, 768, 12, 0, false, {}, 0x00u, true,  0, {}, 301u},
        {"r8_r5_snaps01_rev",        2, 5, 256, 4, 896, 14, 1, false, {}, 0x01u, true,  1, {}, 302u},
        {"r8_r6_snapsA5_prime",      2, 6, 256, 4, 768, 12, 2, false, {}, 0xA5u, true,  2, {}, 303u},
        {"r8_r7_snapsFF_null_rev",   2, 7, 256, 4, 512,  8, 1, false, {}, 0xFFu, false, 3, {}, 304u},
        {"r8_r8_snapsFF_prime",      2, 8, 256, 4, 768, 12, 2, false, {}, 0xFFu, true,  0, {}, 305u},

        // --- Real Qwen4 (k_heads=16, v_heads=32, conv_dim=8192, nb_wqkv=192) critical boundary blocks ---
        // blk=0 (conv start), 127 (conv end), 128 (ba_row=0), 159 (ba_row=vh-1),
        // 160 (ba_row=vh), 191 (ba_row=2*vh-1), 192 (blk >= nb_wqkv early-return guard!)
        {"qwen4_192cta_slc8_r8",     1, 8, 8192, 32, 12288, 192, 1, true,
         {{0, 2, true, 0}, {2, 2, true, 1}, {4, 2, true, 0}, {6, 2, true, 1}},
         0u, false, 0, {0, 127, 128, 159, 160, 191, 192}, 401u},
        {"qwen4_192cta_r8_r5_A5",    2, 5, 8192, 32, 12288, 192, 2, false,
         {}, 0xA5u, true, 1, {0, 127, 128, 159, 160, 191, 192}, 402u},
    };

    for (const auto& row : table) {
        run_case_0ulp(row);
    }
    std::printf("ALL_0ULP_OK count=%zu\n", table.size());
    return 0;
}
'''

MUSA_SYNTAX_CHECK_PRELUDE = r'''
#define __MUSA_ARCH__ 210
#include <cstdint>
#include <cstddef>
#include <cmath>
#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
using std::size_t;
struct Dim3 { int x, y, z; };
static Dim3 threadIdx{0, 0, 0};
static Dim3 blockIdx{0, 0, 0};
struct alignas(16) uint4 { uint32_t x, y, z, w; };
static inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return {a, b, c, d}; }
static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) { return a + b + c; }
static inline int __popc(unsigned int x) { return __builtin_popcount(x); }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline void __syncthreads() {}
namespace herd::musa_math {
static inline float sigmoidf_fast(float x) { return x; }
static inline float expf_fast(float x) { return x; }
static inline float softplusf_fast(float x) { return x; }
}
struct ImmaGdnSeqConv4 {
    int n_seq = 0;
    int first0 = 0, rows0 = 0, first1 = 0, rows1 = 0, first2 = 0, rows2 = 0, first3 = 0, rows3 = 0;
    float *past0 = nullptr, *snap0 = nullptr, *past1 = nullptr, *snap1 = nullptr;
    float *past2 = nullptr, *snap2 = nullptr, *past3 = nullptr, *snap3 = nullptr;
    const uint8_t* d_parity = nullptr;
};
@BODY@
void _instantiate() {
    auto p4 = &imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel<4>;
    auto p8 = &imma_mixed2_u4u8_prequant_gdn_conv_seqs4_slc_rN_kernel<8>;
    auto pr = &imma_mixed2_u4u8_prequant_gdn_conv_r8_kernel;
    (void)p4; (void)p8; (void)pr;
}
'''


def build_extracted_bundle(hip_src: str, for_musa_syntax: bool = False) -> str:
    h1 = extract_function_def(hip_src, "imma_tree32_sum_u")
    h2 = extract_function_def(hip_src, "imma_reduce4_u32_pair_smem")
    k_slc = extract_function_def(hip_src, K_SLC)
    k_r8 = extract_function_def(hip_src, K_R8)
    if not (h1 and h2 and k_slc and k_r8):
        raise RuntimeError("failed to extract helpers or target kernels from imma_repack.hip")
    if for_musa_syntax:
        # Map mtgpu "+R" register constraint to host x86 "+r" purely to compile-check mutability/types under __MUSA_ARCH__.
        body = "\n\n".join([h1[0], h2[0], k_slc[0], k_r8[0]])
        body = re.sub(r'"\s*\+R\s*"', '"+r"', body)
        return MUSA_SYNTAX_CHECK_PRELUDE.replace("@BODY@", body)
    parts = [
        rewrite_helper_to_tracked(h1[0], "imma_tree32_sum_u"),
        rewrite_helper_to_tracked(h2[0], "imma_reduce4_u32_pair_smem"),
        rewrite_kernel_for_tracked_256fiber(k_slc[0], is_templated_r=True),
        rewrite_kernel_for_tracked_256fiber(k_r8[0], is_templated_r=False),
    ]
    return HARNESS_PRELUDE.replace("@EXTRACTED_CODE@", "\n\n".join(parts))


def compile_cpp20(cxx: str, src_code: str, out_path: pathlib.Path, syntax_only: bool = False) -> subprocess.CompletedProcess:
    cpp_path = out_path.with_suffix(".cpp")
    cpp_path.write_text(src_code, encoding="utf-8")
    cmd = [
        cxx, "-std=c++20", "-O2", "-ffp-contract=off",
        "-Wall", "-Wextra", "-Wno-unused-function", "-Wno-unused-parameter", "-Wno-unknown-pragmas",
    ]
    if syntax_only:
        cmd += ["-fsyntax-only", str(cpp_path)]
    else:
        cmd += [
            "-fsanitize=undefined", "-fno-sanitize-recover=all",
            str(cpp_path), "-o", str(out_path), "-lm",
        ]
    return subprocess.run(cmd, capture_output=True, text=True)


# =============================================================================
# Test Suite
# =============================================================================

class TestWaveX41GdnSlc0Spill(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hip_src = REPACK_HIP.read_text(encoding="utf-8")
        cls.cxx = shutil.which("g++") or shutil.which("c++")
        if not cls.cxx:
            raise unittest.SkipTest("g++/c++ compiler not available")
        cls.tmpdir = tempfile.TemporaryDirectory(prefix="wave_x41_gdn_slc_0spill_")
        cls.tmp = pathlib.Path(cls.tmpdir.name)

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "tmpdir"):
            cls.tmpdir.cleanup()

    def test_r1_static_0spill_contract_and_musa_arch_syntax(self) -> None:
        """Subset {R1}: Static 0-SPILL audit on both kernels + __MUSA_ARCH__ syntax check."""
        errs = audit_all_static(self.hip_src)
        self.assertEqual(
            errs, [],
            "R1 static 0-SPILL contract violations:\n" + "\n".join(f"  {c}: {m}" for c, m in errs),
        )
        # Compile-check __MUSA_ARCH__ branch (catches const tid, undeclared vars, bad asm syntax)
        syn_code = build_extracted_bundle(self.hip_src, for_musa_syntax=True)
        res = compile_cpp20(self.cxx, syn_code, self.tmp / "musa_syntax_ok", syntax_only=True)
        self.assertEqual(res.returncode, 0, f"__MUSA_ARCH__ syntax compile failed:\n{res.stderr}")

    def test_r2_256fiber_0ulp_barrier_epoch_and_mprotect(self) -> None:
        """Subset {R1, R2}: 256-fiber ucontext 0-ULP + Barrier-Epoch RAW/WAR/WAW + mprotect guards."""
        exe = self.tmp / "gdn_slc_0spill_oracle"
        bundle = build_extracted_bundle(self.hip_src, for_musa_syntax=False)
        comp = compile_cpp20(self.cxx, bundle, exe, syntax_only=False)
        self.assertEqual(comp.returncode, 0, f"Oracle harness compile failed:\n{comp.stderr}")

        # 1. Full Algorithm-G 0-ULP + 0x5A poison + Barrier-Epoch race table
        r_all = subprocess.run([str(exe), "all"], capture_output=True, text=True, timeout=180)
        self.assertEqual(
            r_all.returncode, 0,
            f"256-fiber 0-ULP / Barrier-Epoch check failed (rc={r_all.returncode}):\n"
            f"STDOUT:\n{r_all.stdout}\nSTDERR:\n{r_all.stderr}",
        )
        self.assertIn("ALL_0ULP_OK count=16", r_all.stdout)

        # 2. Positive SIGSEGV witness proving PROT_NONE guard pages actually trap OOB accesses
        r_wit = subprocess.run([str(exe), "sigsegv_witness"], capture_output=True, text=True, timeout=30)
        self.assertEqual(
            r_wit.returncode, -signal.SIGSEGV,
            f"Positive mprotect witness must crash with SIGSEGV (-11), got rc={r_wit.returncode}",
        )

        # 3. Tight front & back PROT_NONE guard pages across slc<4>, slc<8>, r8 with rows < R
        r_mp = subprocess.run([str(exe), "mprotect_all"], capture_output=True, text=True, timeout=120)
        self.assertEqual(
            r_mp.returncode, 0,
            f"mprotect OOB guard test failed (rc={r_mp.returncode}):\nSTDOUT:\n{r_mp.stdout}\nSTDERR:\n{r_mp.stderr}",
        )
        self.assertEqual(r_mp.stdout.count("PASS_MPROTECT"), 16)

    def test_r3_adversarial_16_single_fault_mutants(self) -> None:
        """Subset {R1, R2, R3}: 16 surgical single-fault mutants (static, compile-time, RAW, 0-ULP, SIGSEGV)."""
        def mutate_in_kernel(src: str, kname: str, fn: Callable[[str], str]) -> str:
            kdef = extract_function_def(src, kname)
            self.assertIsNotNone(kdef, f"cannot find {kname}")
            orig = kdef[0]
            mut = fn(orig)
            self.assertNotEqual(mut, orig, f"mutant transform was a no-op on {kname}")
            return src.replace(orig, mut, 1)

        # --- Part A: 12 static / __MUSA_ARCH__ compile-time single-fault mutants ---
        static_mutants: List[Tuple[str, str, Callable[[str], str], str]] = [
            (
                "M01_SLC_BA_UNROLLED_8ACC", K_SLC,
                lambda s: s.replace("unsigned int ba = 0u;", "unsigned int ba0 = 0u, ba1 = 0u; unsigned int ba = 0u;", 1),
                "R1_DOBA_NO_UNROLLED_8ACC_SLC",
            ),
            (
                "M02_R8_BA_UNROLLED_8ACC", K_R8,
                lambda s: s.replace("unsigned int ba = 0u;", "unsigned int ba = 0u, ba7 = 0u;", 1),
                "R1_DOBA_NO_UNROLLED_8ACC_R8",
            ),
            (
                "M03_SLC_DROP_UNROLL1_BA_ROW", K_SLC,
                lambda s: re.sub(
                    r"#pragma\s+unroll\s+1(\s*\n\s*for\s*\(\s*int\s+r\s*=\s*0)",
                    r"#pragma unroll\1", s, count=1,
                ),
                "R1_DOBA_FORBID_FULL_UNROLL_SLC",
            ),
            (
                "M04_R8_DROP_UNROLL1_BA_K4I", K_R8,
                lambda s: re.sub(
                    r"#pragma\s+unroll\s+1(\s*\n\s*for\s*\(\s*int\s+k4i\s*=\s*0)",
                    r"#pragma unroll\1", s, count=1,
                ),
                "R1_DOBA_FORBID_FULL_UNROLL_R8",
            ),
            (
                "M05_SLC_64BIT_LOAD_X", K_SLC,
                lambda s: s.replace(
                    "x_u32[uint32_t(r) * 512u + uint32_t(wo)]",
                    "x_u32[size_t(r) * 512u + size_t(wo)]", 1,
                ),
                "R1_LXB_64BIT_IDX_SLC",
            ),
            (
                "M06_R8_64BIT_LOAD_X", K_R8,
                lambda s: s.replace(
                    "x_u32[uint32_t(r) * 512u + uint32_t(wo)]",
                    "x_u32[size_t(r) * 512u + size_t(wo)]", 1,
                ),
                "R1_LXB_64BIT_IDX_R8",
            ),
            (
                "M07_SLC_DROP_LICM_KT", K_SLC,
                lambda s: re.sub(r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*kt\s*\)\s*::\s*"memory"\s*\)\s*;', "", s, count=1),
                "R1_LICM_KT_SLC",
            ),
            (
                "M08_R8_DROP_LICM_TID", K_R8,
                lambda s: re.sub(r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*tid\s*\)\s*\)\s*;', "", s, count=1),
                "R1_LICM_TID_R8",
            ),
            (
                "M09_SLC_MERGE_DUAL_PLUS_R", K_SLC,
                lambda s: re.sub(
                    r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*kt\s*\)\s*::\s*"memory"\s*\)\s*;\s*'
                    r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*tid\s*\)\s*\)\s*;',
                    'asm volatile("" : "+R"(kt), "+R"(tid) :: "memory");',
                    s, count=1,
                ),
                "R1_NO_MULTI_PLUS_R_SLC",
            ),
            (
                "M10_R8_DROP_MID_MEM_FENCE", K_R8,
                lambda s: re.sub(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)\s*;', "", s, count=1),
                "R1_MID_MEM_FENCE_R8",
            ),
            (
                "M11_SLC_DROP_WNXT_PREFETCH", K_SLC,
                lambda s: s.replace("w_cur = w_nxt;", "w_cur = wp[size_t(kt) * 256u];", 1),
                "R1_KLOOP_WNXT_PREFETCH_SLC",
            ),
            (
                "M14_R8_DROP_DOBA_SYNC2", K_R8,
                lambda s: re.sub(
                    r"(__syncthreads\(\);\s*\n\s*\}\s*\n\s*\n\s*unsigned int acc0)",
                    r"// dropped sync2\n    }\n\n    unsigned int acc0",
                    s, count=1,
                ),
                "R1_DOBA_BARRIERS_R8",
            ),
        ]

        for mname, kname, mfn, expected_rule in static_mutants:
            msrc = mutate_in_kernel(self.hip_src, kname, mfn)
            errs = audit_all_static(msrc)
            codes = {c for c, _ in errs}
            self.assertIn(
                expected_rule, codes,
                f"Static mutant {mname} survived! Expected {expected_rule}, got {errs}",
            )

        # --- Part B: M12 (`const int tid`) killed by BOTH static audit AND __MUSA_ARCH__ compilation ---
        m12_src = mutate_in_kernel(
            self.hip_src, K_SLC,
            lambda s: s.replace("int tid = int(threadIdx.x);", "const int tid = int(threadIdx.x);", 1),
        )
        m12_codes = {c for c, _ in audit_all_static(m12_src)}
        self.assertIn("R1_TID_MUTABLE_SLC", m12_codes, "M12_SLC_CONST_TID not caught statically")
        m12_syn = compile_cpp20(
            self.cxx, build_extracted_bundle(m12_src, for_musa_syntax=True),
            self.tmp / "m12_const_tid", syntax_only=True,
        )
        self.assertNotEqual(m12_syn.returncode, 0, "M12_SLC_CONST_TID must fail __MUSA_ARCH__ compile")

        # --- Part C: M13 (drop do_ba Sync1) killed by dynamic 256-fiber Barrier-Epoch RAW detector ---
        m13_src = mutate_in_kernel(
            self.hip_src, K_SLC,
            lambda s: s.replace(
                "sm.sx[r * 32 + tid] = ba;\n            }\n        }\n        __syncthreads();",
                "sm.sx[r * 32 + tid] = ba;\n            }\n        }\n        // M13 dropped Sync1",
                1,
            ),
        )
        exe_m13 = self.tmp / "m13_drop_sync1"
        c13 = compile_cpp20(self.cxx, build_extracted_bundle(m13_src, False), exe_m13)
        self.assertEqual(c13.returncode, 0, f"M13 compile failed:\n{c13.stderr}")
        r13 = subprocess.run([str(exe_m13), "fast_slc8"], capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r13.returncode, 0, "M13_SLC_DROP_DOBA_SYNC1 survived dynamic 256-fiber run!")
        self.assertTrue(
            "SMEM_RAW_RACE" in r13.stderr or "SMEM_UNINIT_READ" in r13.stderr or "0-ULP mismatch" in r13.stderr,
            f"M13 died for unexpected reason:\n{r13.stderr}",
        )

        # --- Part D: M15 (wrong sm.sx[tid * 8 + r] index) killed by dynamic 256-fiber 0-ULP oracle ---
        m15_src = mutate_in_kernel(
            self.hip_src, K_SLC,
            lambda s: s.replace("sm.sx[r * 32 + tid] = ba;", "sm.sx[tid * 8 + r] = ba;", 1),
        )
        exe_m15 = self.tmp / "m15_bad_sx_idx"
        c15 = compile_cpp20(self.cxx, build_extracted_bundle(m15_src, False), exe_m15)
        self.assertEqual(c15.returncode, 0, f"M15 compile failed:\n{c15.stderr}")
        r15 = subprocess.run([str(exe_m15), "fast_slc8"], capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r15.returncode, 0, "M15_SLC_BAD_SM_SX_INDEX survived dynamic 0-ULP oracle!")
        self.assertTrue(
            "0-ULP mismatch" in r15.stderr or "SMEM_" in r15.stderr,
            f"M15 died for unexpected reason:\n{r15.stderr}",
        )

        # --- Part E: M16 (drop r < rows guard in r8_kernel) killed by hardware mprotect SIGSEGV ---
        m16_src = mutate_in_kernel(
            self.hip_src, K_R8,
            lambda s: s.replace("(r < rows) ? x_u32", "(true) ? x_u32", 1),
        )
        exe_m16 = self.tmp / "m16_drop_rows_guard"
        c16 = compile_cpp20(self.cxx, build_extracted_bundle(m16_src, False), exe_m16)
        self.assertEqual(c16.returncode, 0, f"M16 compile failed:\n{c16.stderr}")
        r16 = subprocess.run([str(exe_m16), "mprotect_r8_5"], capture_output=True, text=True, timeout=60)
        self.assertEqual(
            r16.returncode, -signal.SIGSEGV,
            f"M16_R8_DROP_ROWS_GUARD must die with hardware SIGSEGV (-11), got rc={r16.returncode}:\n{r16.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
