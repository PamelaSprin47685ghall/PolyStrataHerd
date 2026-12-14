#!/usr/bin/env python3
"""
Wave M4-E1 Independent Adversarial QA & Algorithm-G CCT Test Suite
Target: B=4/8 Batched Multi-Row blk.40 MTP Draft (m in [2..4]) in 1 Whole-Draft MUSA Graph
        (0x44524254) + sym_mtp_eh_concat_ptrs + Dedicated GPU1 8-slot dr_picks buffer.

Ordered Requirement Contract (R1..R4):
  R1 (musa_sym_pp.{hpp,hip}):
    R1.1  SymMtpHPtrs { const float* p[4]; }, sym_mtp_eh_concat_ptrs, sym_pp_draft_picks_buf
          declared in musa_sym_pp.hpp and defined in musa_sym_pp.hip under #if defined(__MUSA_BUILD__).
    R1.2  sym_mtp_eh_concat_ptrs_kernel: inside __MUSA_BUILD__, __launch_bounds__(256...),
          grid m*hc & block 256, 0 global atomics (S80 Static Global-Atomic Degrade Law),
          0 non-__shared__ local stack arrays (0-LMEM), static SMEM <= 256 B (typ. 32..64 B),
          exact per-slot h_ptrs.p[t] indexing + fmaf + rsqrtf formula, and convergent
          __syncthreads() WAR barrier whenever a single __shared__ reduction buffer is reused
          between sse and ssh block reductions.
    R1.3  sym_pp_draft_picks_buf: GPU1 (dev 1) allocation (capacity >= 4, elem >= 8 B) for both
          device (cudaMalloc) and pinned host (cudaHostAlloc/cudaMallocHost), capture-safe
          (pre-allocated outside capture or cudaStreamIsCapturing guard), AND sym_cleanup_all()
          frees BOTH (cudaFree + cudaFreeHost) and resets pointers to nullptr (Mystery 2 zero-leak).

  R2 (seams.cpp :: sym_pp_draft_batch_fused_argmax):
    R2.1  Env gate HERD_MUSA_BATCHED_DRAFT (default ON; disabled only when v[0] == '0').
    R2.2  Bounds & RAII guards: m in [2..4], m*hc_ <= rows_, m <= max(1, buf_rows_/2) (prevents
          gr_xn_ OOB), m <= rows_ (h_r_ staging), per-slot seqs[k] + image_at(pos_k) +
          pos_k < room(1) guard, RAII RestoreBound for e->bound_.
    R2.3  Graph-external multi-row staging: ev_hr_ sync + single m*e_row H2D to cur_ + ev_hr_ record;
          sym_pp_host_at(..., m*2) with wait/mark_h2d_done + single m*2*sizeof(long long) H2D to at_.
    R2.4  Whole-Draft Batch Graph namespace 0x44524254 (distinct from single-slot 0x44524654);
          wkey encodes m, all seqs[k], per-slot head_key(il, 1), dr, (prompt_lent_||work_lent_),
          and (opt_.window > 2).
    R2.5  Strict in-Graph execution order & invariants:
          DeferMoeCombineGuard + g_allow_defer_moe_combine=false + RowsOfResetGuard
          -> sym_mtp_eh_concat_ptrs with per-slot seq_state(seqs[k], e->hn_) (forbid contiguous hn_)
          -> d_proj_ (m*hc_)
          -> gr_read(B.hc_attn, ..., m)
          -> rows_of_ set -> block_attend(0, m) -> UNCONDITIONAL rows_of_=nullptr; n_rows_of_=0
             BEFORE gr_read_after_write / moe_router / moe_shared / moe_card / layer_tail!
          -> gr_read_after_write(B.hc_ffn) -> moe_router -> moe_shared -> moe_card -> layer_tail
          -> flush_pending_moe_combine()
          -> per-slot `own` D2D copy ONLY when (e->opt_.window > 2)
          -> gr_read(e->d_hc_head_, ..., m)
          -> imma_u3_lmhead_argmax(..., m, d_dst, ...) (FORBID sym_lmhead_launch_gpu0 / run_gpu1!)
          -> single m*sizeof(*h_dst) D2H to h_dst.

  R3 (seams.cpp :: musa_sym_pp_bgen_mtp_packed_tiktok wiring):
    R3.1  Queries sym_pp_draft_picks_buf outside Graph; draft_group_and_maybe_launch_nxt packs
          draftable subset (sub_m >= 2) into 1 sym_pp_draft_batch_fused_argmax call -> 1x
          cudaEventRecord(ev_dr, st1) -> enqueues launch_grp_stage1(g_nxt, mb_nxt) BEFORE
          cudaEventSynchronize(ev_dr) ONLY when draft picks buffer is disjoint from e1->h_picks_
          -> 1x cudaEventSynchronize(ev_dr) collecting all sub_m guesses.
    R3.2  On batched draft success, updates e1->ahead_pos_ = e1->pos_ and e1->ahead_tok_ = sl.next
          for EVERY drafted slot via e1->hold(seq) so keep_slot_gpu1 hits first=1.
    R3.3  Clean fallback to per-slot launch_draft_one when batched draft returns false, sub_m == 1,
          or HERD_MUSA_BATCHED_DRAFT=0.

  R4 (Behavioral Verification):
    - IEEE-754 float32 0-ULP oracle for sym_mtp_eh_concat_ptrs vs upstream q4_mtp_eh_concat.
    - Algorithm-G Constrained Combinatorial Testing (CCT) state-machine matrix (18 rows).
    - 8 constructive adversarial counterexamples (falsifying shortcuts, races, leaks, deadlocks).
    - Closed-loop Meta-QA self-check: 2 distinct Golden C++ styles (0 FP) + 18 single-fault mutants
      (100% killed with exact rule tag).

Stdlib-only, runnable via `python3 features/grouped-moe/tests/musa_wave_m4e1_batched_draft_test.py`
or `pytest`.
"""

from __future__ import annotations

import math
import os
import re
import struct
import sys
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
SYM_HPP_PATH = REPO_ROOT / "features/grouped-moe/src/musa_sym_pp.hpp"
SYM_HIP_PATH = REPO_ROOT / "features/grouped-moe/src/musa_sym_pp.hip"
SEAMS_CPP_PATH = REPO_ROOT / "features/grouped-moe/src/seams.cpp"

# =============================================================================
# Section 1: C/C++ Source Parsing & Preprocessor-Aware Audit Primitives
# =============================================================================

_ATOMIC_RE = re.compile(
    r"\b(?:atomicAdd|atomicSub|atomicExch|atomicCAS|atomicMin|atomicMax|"
    r"atomicInc|atomicDec|atomicAnd|atomicOr|atomicXor|"
    r"atomicAdd_system|atomicCAS_system|__atomic_fetch_add|__atomic_exchange_n)\b"
)

# Non-__shared__ local array declaration in device code (e.g. `float tmp[8];`)
_LOCAL_ARRAY_RE = re.compile(
    r"(?:^|[;{}])\s*(?!__shared__\b|static\s+__shared__\b|extern\s+__shared__\b|constexpr\b)"
    r"(?:const\s+)?(?:unsigned\s+|signed\s+)?"
    r"(?:float|double|int|uint32_t|int32_t|uint64_t|int64_t|uint16_t|int16_t|uint8_t|int8_t|"
    r"short|char|long|bool|half|__half|float2|float4|uint2|uint4|int4)\s+"
    r"([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*(?:=|;)",
    re.MULTILINE,
)

_SHARED_ARRAY_RE = re.compile(
    r"__shared__\s+(?:const\s+)?(?:unsigned\s+|signed\s+)?"
    r"(float|double|int|uint32_t|int32_t|uint64_t|int64_t|uint16_t|int16_t|uint8_t|int8_t|half|__half)\s+"
    r"([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]"
)

_TYPE_BYTES = {
    "uint8_t": 1,
    "int8_t": 1,
    "uint16_t": 2,
    "int16_t": 2,
    "half": 2,
    "__half": 2,
    "float": 4,
    "int": 4,
    "uint32_t": 4,
    "int32_t": 4,
    "double": 8,
    "uint64_t": 8,
    "int64_t": 8,
}


def strip_cpp_comments(src: str) -> str:
    """Strip C/C++ comments while preserving string literals and line count."""
    out: List[str] = []
    i = 0
    n = len(src)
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


def musa_build_mask_by_offset(src: str) -> List[Tuple[int, int, bool]]:
    """
    Track preprocessor #if/#ifdef/#ifndef/#elif/#else/#endif nesting and return
    (line_start_offset, line_end_offset, inside_musa_build_true_branch).
    """
    regions: List[Tuple[int, int, bool]] = []
    # Stack entries: (is_musa_directive, active_branch)
    stack: List[Tuple[bool, bool]] = []
    offset = 0
    for line in src.splitlines(keepends=True):
        s = line.lstrip()
        if s.startswith("#"):
            m_if = re.match(r"#\s*(if|ifdef|ifndef)\b(.*)", s)
            m_elif = re.match(r"#\s*elif\b(.*)", s)
            m_else = re.match(r"#\s*else\b", s)
            m_endif = re.match(r"#\s*endif\b", s)
            if m_if:
                kind, expr = m_if.group(1), m_if.group(2)
                if kind == "ifdef" and "__MUSA_BUILD__" in expr:
                    stack.append((True, True))
                elif kind == "ifndef" and "__MUSA_BUILD__" in expr:
                    stack.append((True, False))
                elif kind == "if" and "__MUSA_BUILD__" in expr:
                    negated = bool(re.search(r"!\s*(?:defined\s*\(\s*)?__MUSA_BUILD__", expr))
                    stack.append((True, not negated))
                else:
                    stack.append((False, True))
            elif m_elif and stack:
                is_m, _ = stack[-1]
                expr = m_elif.group(1)
                if "__MUSA_BUILD__" in expr:
                    negated = bool(re.search(r"!\s*(?:defined\s*\(\s*)?__MUSA_BUILD__", expr))
                    stack[-1] = (True, not negated)
                elif is_m:
                    stack[-1] = (True, False)
            elif m_else and stack:
                is_m, active = stack[-1]
                if is_m:
                    stack[-1] = (True, not active)
            elif m_endif and stack:
                stack.pop()
        in_musa = any(is_m and active for is_m, active in stack) and not any(
            is_m and not active for is_m, active in stack
        )
        regions.append((offset, offset + len(line), in_musa))
        offset += len(line)
    return regions


def is_offset_in_musa_build(regions: List[Tuple[int, int, bool]], pos: int) -> bool:
    lo, hi = 0, len(regions) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        s, e, flag = regions[mid]
        if pos < s:
            hi = mid - 1
        elif pos >= e:
            lo = mid + 1
        else:
            return flag
    return False


def find_matching_brace(src: str, open_idx: int) -> int:
    """Return index of matching '}' for '{' at open_idx, ignoring string literals."""
    assert src[open_idx] == "{"
    depth = 0
    in_str: Optional[str] = None
    i = open_idx
    n = len(src)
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


def extract_function_def(src: str, func_name: str) -> Optional[Tuple[int, str, str]]:
    """
    Find definition (not forward declaration) of `func_name`.
    Returns (match_start, full_signature_prefix, body_including_braces) or None.
    """
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(src):
        # Verify preceding token looks like a declaration/definition, not a call/member access
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix_same_line = src[line_start : m.start()].strip()
        if prefix_same_line.endswith((".", "->", "::", "=", "(", ",", "!", "&&", "||", "return")):
            continue
        if re.search(r"\b(?:if|while|for|switch)\s*\($", prefix_same_line):
            continue
        # Walk balanced parentheses for argument list
        p = src.find("(", m.start())
        depth = 0
        i = p
        n = len(src)
        while i < n:
            if src[i] == "(":
                depth += 1
            elif src[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if depth != 0:
            continue
        # After ')', allow optional cv/noexcept/override qualifiers before '{' or ';'
        j = i + 1
        while j < n and src[j] in " \t\r\n":
            j += 1
        qual_m = re.match(r"(?:(?:const|noexcept|override|final|__host__|__device__)\b\s*)*", src[j:])
        if qual_m:
            j += qual_m.end()
        if j < n and src[j] == "{":
            end_brace = find_matching_brace(src, j)
            if end_brace < 0:
                continue
            # Grab up to 3 lines before for template / __global__ / __launch_bounds__
            ctx_start = m.start()
            for _ in range(4):
                prev_nl = src.rfind("\n", 0, max(0, ctx_start - 1))
                if prev_nl < 0:
                    ctx_start = 0
                    break
                ctx_start = prev_nl + 1
            sig_prefix = src[ctx_start:j]
            return m.start(), sig_prefix, src[j : end_brace + 1]
    return None


def extract_named_lambda_body(func_body: str, var_name: str) -> Optional[str]:
    """Extract body `{...}` of `auto <var_name> = [...](...) { ... };`."""
    m = re.search(rf"\b{re.escape(var_name)}\s*=\s*\[[^\]]*\]\s*\([^)]*\)(?:\s*->\s*[^\{{\n]+)?\s*\{{", func_body)
    if not m:
        return None
    brace_pos = func_body.find("{", m.end() - 1)
    if brace_pos < 0:
        return None
    end_pos = find_matching_brace(func_body, brace_pos)
    if end_pos < 0:
        return None
    return func_body[brace_pos : end_pos + 1]


def extract_exec_graph_lambda_body(func_body: str) -> Optional[str]:
    """Extract body `{...}` of the lambda passed to `sym_pp_exec_graph(...)`."""
    m = re.search(r"\bsym_pp_exec_graph\s*\(", func_body)
    if not m:
        return None
    lam = re.search(r"\[\s*&\s*\]\s*(?:\([^)]*\))?\s*\{", func_body[m.end() :])
    if not lam:
        return None
    brace_pos = m.end() + lam.end() - 1
    end_pos = find_matching_brace(func_body, brace_pos)
    if end_pos < 0:
        return None
    return func_body[brace_pos : end_pos + 1]


# =============================================================================
# Section 2: Static Source Contract Auditor (R1, R2, R3)
# =============================================================================


@dataclass
class AuditFinding:
    rule: str
    passed: bool
    detail: str


def _parse_int_const(expr: str) -> Optional[int]:
    e = expr.strip()
    if re.fullmatch(r"\d+", e):
        return int(e)
    m = re.fullmatch(r"(\d+)\s*\*\s*(\d+)", e)
    if m:
        return int(m.group(1)) * int(m.group(2))
    return None


def _check_war_sync_in_eh_concat(kernel_body: str, hip_clean: str) -> Tuple[bool, str]:
    """
    Semantic WAR hazard check for sym_mtp_eh_concat_ptrs_kernel:
    If the kernel reuses a SINGLE __shared__ reduction buffer (e.g. `part[8]`) across two
    sequential block reductions (for sse and ssh), there MUST be a convergent (non-tid-divergent)
    __syncthreads() strictly between the two reductions (either inside the kernel or at the tail
    of the reduction helper).
    If it uses two distinct __shared__ arrays (e.g. part_e[8], part_h[8]), or a single combined
    2-channel reduction helper (sse, ssh reduced together), no inter-reduction WAR exists.
    """
    shared_decls = _SHARED_ARRAY_RE.findall(kernel_body)
    shared_names = [name for _, name, _ in shared_decls]

    # Case 1: Two distinct shared arrays (e.g. part_e and part_h) -> no shared buffer reuse WAR.
    if len(set(shared_names)) >= 2:
        return True, f"distinct shared buffers {sorted(set(shared_names))}"

    # Case 2: Detect helper calls that pass a shared buffer or reduce sse/ssh.
    # Look for calls passing the single shared array name (e.g., `block_sum_256(sse, part)`).
    if len(shared_names) == 1:
        sname = shared_names[0]
        # Find helper calls taking `sname`
        call_re = re.compile(rf"\b([A-Za-z_]\w*)\s*\(([^;{{}}]*\b{re.escape(sname)}\b[^;{{}}]*)\)")
        calls = list(call_re.finditer(kernel_body))
        if len(calls) >= 2:
            # Check whether the helper itself ends with __syncthreads() AFTER reading sname
            helper_name = calls[0].group(1)
            helper_def = extract_function_def(hip_clean, helper_name)
            helper_has_trailing_sync = False
            if helper_def is not None:
                hbody = helper_def[2]
                # A trailing barrier after final broadcast read of shared array protects reuse
                last_sync = hbody.rfind("__syncthreads()")
                last_ret = hbody.rfind("return")
                if last_sync >= 0 and (last_ret < 0 or last_sync < last_ret):
                    # Verify sync occurs AFTER the second use / broadcast of the shared param
                    # (Wait: in typical block_sum_256, there is a sync before reading part,
                    # and returning part[0] without a trailing sync still leaves a WAR hazard
                    # because lane 0..31 in warp 0 read part[0..7] while fast warp 1 enters the
                    # NEXT block_sum and overwrites part[1]!)
                    # Only safe if there are >= 2 __syncthreads() in helper AND one occurs AFTER
                    # the final read of the shared array parameter.
                    param_m = re.search(rf"\b{re.escape(helper_name)}\s*\(([^)]*)\)", hip_clean[helper_def[0] :])
                    sparam = None
                    if param_m:
                        parts = [p.strip() for p in param_m.group(1).split(",")]
                        for p in parts:
                            if "*" in p or "[" in p:
                                toks = re.findall(r"[A-Za-z_]\w*", p)
                                if toks:
                                    sparam = toks[-1]
                    if sparam:
                        uses = [u.start() for u in re.finditer(rf"\b{re.escape(sparam)}\s*\[", hbody)]
                        syncs = [u.start() for u in re.finditer(r"\b__syncthreads\s*\(\s*\)", hbody)]
                        if uses and syncs and syncs[-1] > uses[-1]:
                            helper_has_trailing_sync = True
            between = kernel_body[calls[0].end() : calls[1].start()]
            # Verify convergent __syncthreads() in `between` (not inside `if (...tid...)`)
            if helper_has_trailing_sync:
                return True, f"helper {helper_name} has post-read trailing __syncthreads()"
            if "__syncthreads()" in between:
                # Ensure it is not nested inside a tid/lane-divergent `if`
                bad_div = re.search(
                    r"\bif\s*\([^)]*(?:tid|threadIdx|lane|wid|warp)[^)]*\)\s*(?:\{[^{}]*__syncthreads\(\)|__syncthreads\(\))",
                    between,
                    re.DOTALL,
                )
                if bad_div:
                    return False, "divergent __syncthreads() inside thread-predicated branch between sse/ssh reductions"
                return True, f"convergent __syncthreads() between {helper_name} calls reusing {sname}"
            return (
                False,
                f"WAR race: single shared buffer `{sname}` reused across 2 `{helper_name}` calls with NO __syncthreads() between them",
            )

        # Inline reduction directly writing `sname[...]` twice (no helper):
        writes = list(re.finditer(rf"\b{re.escape(sname)}\s*\[[^\]]+\]\s*=", kernel_body))
        if len(writes) >= 2:
            # Must have at least 3 barriers for 2 sequential reductions (write1 -> sync -> read1 -> sync -> write2 -> sync -> read2)
            # OR at least 1 barrier strictly between read1 and write2.
            sync_positions = [m.start() for m in re.finditer(r"\b__syncthreads\s*\(\s*\)", kernel_body)]
            between_w = [p for p in sync_positions if writes[0].end() < p < writes[1].start()]
            if len(between_w) >= 2:
                return True, f"inline reuse of `{sname}` protected by {len(between_w)} barriers between write1 and write2"
            return (
                False,
                f"WAR race: inline reuse of `{sname}` has only {len(between_w)} __syncthreads() between write1 and write2 (need >= 2: read-after-write + write-after-read)",
            )
        # Single shared array used in a single combined 2-channel reduction (e.g. `sse` and `ssh` reduced in one pass)
        if len(calls) == 1 and re.search(r"\bsse\b", calls[0].group(2)) and re.search(r"\bssh\b", calls[0].group(2)):
            return True, f"combined dual-channel reduction on `{sname}`"
        if len(writes) == 1 and "__syncthreads()" in kernel_body:
            return True, f"single write pass to `{sname}` with __syncthreads()"

    # Case 3: Pure warp-shuffle or helper-encapsulated shared reduction
    if len(shared_names) == 0:
        # Check if two helper calls happen with a helper containing __shared__
        if "__syncthreads()" in kernel_body or re.search(r"__shfl_", kernel_body):
            return True, "warp-shuffle / helper-encapsulated reduction"
        return False, "no visible block-wide reduction synchronization in sym_mtp_eh_concat_ptrs_kernel"

    return False, f"unverified shared buffer reuse pattern for {shared_names}"


def audit_r1_musa_sym_pp(hpp_raw: str, hip_raw: str) -> List[AuditFinding]:
    findings: List[AuditFinding] = []
    hpp = strip_cpp_comments(hpp_raw)
    hip = strip_cpp_comments(hip_raw)
    hpp_musa = musa_build_mask_by_offset(hpp)
    hip_musa = musa_build_mask_by_offset(hip)

    # --- R1.1 Declarations & Definitions ---
    m_struct = re.search(r"\bstruct\s+SymMtpHPtrs\s*\{([^}]*)\}", hpp, re.DOTALL)
    has_struct_p4 = bool(m_struct and re.search(r"\bconst\s+float\s*\*\s*\w+\s*\[\s*4\s*\]\s*;", m_struct.group(1)))
    m_eh_decl = re.search(r"\bbool\s+sym_mtp_eh_concat_ptrs\s*\([^;]*\)\s*(?:noexcept\s*)?;", hpp, re.DOTALL)
    m_dp_decl = re.search(
        r"\bbool\s+sym_pp_draft_picks_buf\s*\(\s*void\s*\*\*\s*\w*\s*,\s*void\s*\*\*\s*\w*\s*,\s*int\s*\*\s*\w*\s*\)\s*(?:noexcept\s*)?;",
        hpp,
        re.DOTALL,
    )
    eh_decl_in_musa = bool(m_eh_decl and is_offset_in_musa_build(hpp_musa, m_eh_decl.start()))
    dp_decl_in_musa = bool(m_dp_decl and is_offset_in_musa_build(hpp_musa, m_dp_decl.start()))

    eh_fn = extract_function_def(hip, "sym_mtp_eh_concat_ptrs")
    dp_fn = extract_function_def(hip, "sym_pp_draft_picks_buf")
    eh_def_in_musa = bool(eh_fn and is_offset_in_musa_build(hip_musa, eh_fn[0]))
    dp_def_in_musa = bool(dp_fn and is_offset_in_musa_build(hip_musa, dp_fn[0]))

    r1_1_errs: List[str] = []
    if not has_struct_p4:
        r1_1_errs.append("missing `struct SymMtpHPtrs { const float* p[4]; }` in musa_sym_pp.hpp")
    if not eh_decl_in_musa:
        r1_1_errs.append("missing `sym_mtp_eh_concat_ptrs` declaration under __MUSA_BUILD__ in musa_sym_pp.hpp")
    if not dp_decl_in_musa:
        r1_1_errs.append("missing `sym_pp_draft_picks_buf` declaration under __MUSA_BUILD__ in musa_sym_pp.hpp")
    if not eh_def_in_musa:
        r1_1_errs.append("missing `sym_mtp_eh_concat_ptrs` definition under __MUSA_BUILD__ in musa_sym_pp.hip")
    if not dp_def_in_musa:
        r1_1_errs.append("missing `sym_pp_draft_picks_buf` definition under __MUSA_BUILD__ in musa_sym_pp.hip")
    findings.append(AuditFinding("R1.1", not r1_1_errs, "OK" if not r1_1_errs else "; ".join(r1_1_errs)))

    # --- R1.2 sym_mtp_eh_concat_ptrs_kernel ---
    k_fn = extract_function_def(hip, "sym_mtp_eh_concat_ptrs_kernel")
    r1_2_errs: List[str] = []
    if k_fn is None:
        r1_2_errs.append("missing `sym_mtp_eh_concat_ptrs_kernel` definition in musa_sym_pp.hip")
    else:
        k_off, k_sig, k_body = k_fn
        if not is_offset_in_musa_build(hip_musa, k_off):
            r1_2_errs.append("kernel not guarded by #if defined(__MUSA_BUILD__)")
        if "__global__" not in k_sig:
            r1_2_errs.append("missing __global__ qualifier on sym_mtp_eh_concat_ptrs_kernel")
        if not re.search(r"__launch_bounds__\s*\(\s*256\b", k_sig):
            r1_2_errs.append("missing __launch_bounds__(256...) on sym_mtp_eh_concat_ptrs_kernel")
        # 0 global atomics (kernel + called helper if any)
        if _ATOMIC_RE.search(k_body):
            r1_2_errs.append("FORBIDDEN global atomic in sym_mtp_eh_concat_ptrs_kernel (violates S80 atomic degrade law)")
        # 0 non-__shared__ local stack arrays (0-LMEM)
        lmem_hits = _LOCAL_ARRAY_RE.findall(k_body)
        if lmem_hits:
            r1_2_errs.append(f"FORBIDDEN non-__shared__ local array(s) in kernel (LMEM hazard): {lmem_hits}")
        # Static SMEM <= 256 B
        smem_bytes = 0
        for ty, _nm, sz_expr in _SHARED_ARRAY_RE.findall(k_body):
            cnt = _parse_int_const(sz_expr)
            if cnt is None:
                r1_2_errs.append(f"non-constant __shared__ array size `{sz_expr}`")
            else:
                smem_bytes += _TYPE_BYTES.get(ty, 4) * cnt
        if smem_bytes > 256:
            r1_2_errs.append(f"static SMEM {smem_bytes} B > 256 B budget")
        # Formula & per-slot h_ptrs.p[t]
        if not re.search(r"\bh_ptrs\.\w+\s*\[\s*t\s*\]", k_body):
            r1_2_errs.append("kernel must index per-slot `h_ptrs.p[t]` (forbid contiguous h_ptrs.p[0] shortcut)")
        if not re.search(r"\bfmaf\s*\(", k_body):
            r1_2_errs.append("kernel missing `fmaf` sum-of-squares (required for 0-ULP parity with q4_mtp_eh_concat)")
        if not re.search(r"\brsqrtf\s*\(", k_body):
            r1_2_errs.append("kernel missing `rsqrtf` RMSNorm inverse")
        # Check t = blockIdx.x / hc (direct OR via local `b = ...blockIdx.x...; t = b / hc`)
        has_slot_decode = bool(
            re.search(r"blockIdx\.x\s*\)*\s*/\s*hc\b", k_body)
            or (
                re.search(r"\b([A-Za-z_]\w*)\s*=\s*(?:int\s*\(\s*)?blockIdx\.x\b", k_body)
                and re.search(r"\bt\s*=\s*[A-Za-z_]\w*\s*/\s*hc\b", k_body)
            )
        )
        if not has_slot_decode:
            r1_2_errs.append("kernel missing `t = blockIdx.x / hc` slot decode")
        # WAR sync check
        war_ok, war_msg = _check_war_sync_in_eh_concat(k_body, hip)
        if not war_ok:
            r1_2_errs.append(war_msg)
    # Check host wrapper launch grid/block & bounds
    if eh_fn is not None:
        eh_body = eh_fn[2]
        if not re.search(r"sym_mtp_eh_concat_ptrs_kernel\s*<<<[^>]*\bm\s*\*\s*hc\b[^>]*,\s*256u?\b", eh_body):
            # Also allow variable `grid = m * hc`
            has_grid_var = bool(
                re.search(r"=\s*[^;]*\bm\s*\*\s*hc\b", eh_body)
                and re.search(r"sym_mtp_eh_concat_ptrs_kernel\s*<<<[^,]+,\s*256u?\b", eh_body)
            )
            if not has_grid_var:
                r1_2_errs.append("host wrapper must launch sym_mtp_eh_concat_ptrs_kernel with grid=m*hc, block=256")
        if not re.search(r"\bm\s*<\s*1\b|\bm\s*<=\s*0\b|\bm\s*>\s*4\b", eh_body):
            r1_2_errs.append("host wrapper missing `m in [1..4]` bounds validation")
    findings.append(AuditFinding("R1.2", not r1_2_errs, "OK" if not r1_2_errs else "; ".join(r1_2_errs)))

    # --- R1.3 sym_pp_draft_picks_buf & sym_cleanup_all Mystery 2 Zero-Leak ---
    r1_3_errs: List[str] = []
    cleanup_fn = extract_function_def(hip, "sym_cleanup_all")
    init_fn = extract_function_def(hip, "sym_pp_init_runtime")
    if dp_fn is None:
        r1_3_errs.append("missing `sym_pp_draft_picks_buf` definition")
    elif cleanup_fn is None:
        r1_3_errs.append("missing `sym_cleanup_all` definition")
    else:
        dp_body = dp_fn[2]
        cl_body = cleanup_fn[2]
        init_body = init_fn[2] if init_fn is not None else ""

        # Discover exact device & host runtime member names from `*out_d = ...` / `*out_h = ...` or allocs
        dev_member: Optional[str] = None
        host_member: Optional[str] = None
        m_od = re.search(r"\*\s*out_d\s*=\s*(?:[A-Za-z_]\w*\s*(?:\.|->)\s*)?([A-Za-z_]\w*)\s*;", dp_body)
        m_oh = re.search(r"\*\s*out_h\s*=\s*(?:[A-Za-z_]\w*\s*(?:\.|->)\s*)?([A-Za-z_]\w*)\s*;", dp_body)
        if m_od:
            dev_member = m_od.group(1)
        if m_oh:
            host_member = m_oh.group(1)
        if not dev_member:
            m_dm = re.search(r"cudaMalloc\s*\(\s*(?:\([^)]*\))?\s*&\s*(?:[A-Za-z_]\w*\.)?([A-Za-z_]\w*)", dp_body)
            if m_dm:
                dev_member = m_dm.group(1)
        if not host_member:
            m_hm = re.search(
                r"(?:cudaHostAlloc|cudaMallocHost)\s*\(\s*(?:\([^)]*\))?\s*&\s*(?:[A-Za-z_]\w*\.)?([A-Za-z_]\w*)",
                dp_body,
            )
            if m_hm:
                host_member = m_hm.group(1)

        if not dev_member or not host_member:
            r1_3_errs.append("could not identify both device and pinned-host dr_picks member pointers in sym_pp_draft_picks_buf")
        else:
            alloc_scope = dp_body + "\n" + init_body
            # Trace optional local temp pointers assigned into member (e.g. `cudaMalloc(&d_buf, ...); rt.dr_picks_d = d_buf;`)
            dev_alloc_targets = {dev_member}
            for m_asgn in re.finditer(rf"\b{re.escape(dev_member)}\s*=\s*([A-Za-z_]\w*)\s*;", alloc_scope):
                if m_asgn.group(1) not in ("nullptr", "NULL"):
                    dev_alloc_targets.add(m_asgn.group(1))
            host_alloc_targets = {host_member}
            for m_asgn in re.finditer(rf"\b{re.escape(host_member)}\s*=\s*([A-Za-z_]\w*)\s*;", alloc_scope):
                if m_asgn.group(1) not in ("nullptr", "NULL"):
                    host_alloc_targets.add(m_asgn.group(1))

            dev_alloc_pat = "|".join(re.escape(t) for t in dev_alloc_targets)
            host_alloc_pat = "|".join(re.escape(t) for t in host_alloc_targets)

            # Verify device allocated with cudaMalloc and host allocated with cudaHostAlloc/cudaMallocHost
            if not re.search(rf"cudaMalloc\s*\([^;]*&\s*(?:[A-Za-z_]\w*\.)?(?:{dev_alloc_pat})\b", alloc_scope):
                r1_3_errs.append(f"device buffer `{dev_member}` not allocated via cudaMalloc")
            if not re.search(
                rf"(?:cudaHostAlloc|cudaMallocHost)\s*\([^;]*&\s*(?:[A-Za-z_]\w*\.)?(?:{host_alloc_pat})\b",
                alloc_scope,
            ):
                r1_3_errs.append(f"host buffer `{host_member}` not allocated via cudaHostAlloc/cudaMallocHost")
            # Verify GPU1 device selection around allocation
            in_dp_alloc = bool(re.search(rf"cudaMalloc\s*\([^;]*&\s*(?:[A-Za-z_]\w*\.)?(?:{dev_alloc_pat})\b", dp_body))
            alloc_host_fn = dp_body if in_dp_alloc else init_body
            if not re.search(r"cudaSetDevice\s*\(\s*1\s*\)", alloc_host_fn):
                r1_3_errs.append("dr_picks allocation missing cudaSetDevice(1) for GPU1 ownership")
            # Verify capacity >= 4 (either direct literal >= 4 or member initialized from constant >= 4)
            m_cap_out = re.search(r"\*\s*out_cap\s*=\s*([^;]+);", dp_body)
            cap_ok = False
            if m_cap_out:
                cap_rhs = m_cap_out.group(1).strip()
                if re.fullmatch(r"\d+", cap_rhs):
                    cap_ok = int(cap_rhs) >= 4
                else:
                    # Check numeric constants >= 4 assigned to kCap / cap_rhs / dr_picks_cap in alloc_scope
                    consts = [int(x) for x in re.findall(r"\bkCap\s*=\s*(\d+)|\bdr_picks_cap\s*=\s*(\d+)", alloc_scope) for x in x if x]
                    cap_ok = (not consts and bool(re.search(r"[A-Za-z_]\w*", cap_rhs))) or any(v >= 4 for v in consts)
            if not cap_ok:
                r1_3_errs.append("sym_pp_draft_picks_buf must output capacity >= 4 via *out_cap")
            # Capture-safety: either pre-allocated in sym_pp_init_runtime OR guarded against capture
            pre_alloc_in_init = bool(
                re.search(rf"cudaMalloc\s*\([^;]*&\s*(?:[A-Za-z_]\w*\.)?(?:{dev_alloc_pat})\b", init_body)
                and not in_dp_alloc
            )
            capture_guard_in_dp = bool(re.search(r"cudaStreamIsCapturing|musaStreamIsCapturing", dp_body))
            if not (pre_alloc_in_init or capture_guard_in_dp):
                r1_3_errs.append(
                    "capture-safety violation: lazy cudaMalloc inside sym_pp_draft_picks_buf without "
                    "cudaStreamIsCapturing guard or pre-allocation in sym_pp_init_runtime"
                )
            # Mystery 2 Zero-Leak check in sym_cleanup_all()
            if not re.search(rf"cudaFree\s*\([^;]*\b{re.escape(dev_member)}\b", cl_body):
                r1_3_errs.append(f"Mystery 2 LEAK: sym_cleanup_all() missing cudaFree({dev_member})")
            if not re.search(rf"\b{re.escape(dev_member)}\s*=\s*(?:nullptr|NULL|0)\s*;", cl_body):
                r1_3_errs.append(f"Mystery 2 DANGLING PTR: sym_cleanup_all() does not reset `{dev_member} = nullptr`")
            if not re.search(rf"cudaFreeHost\s*\([^;]*\b{re.escape(host_member)}\b", cl_body):
                r1_3_errs.append(f"Mystery 2 LEAK: sym_cleanup_all() missing cudaFreeHost({host_member})")
            if re.search(rf"cudaFree\s*\([^;]*\b{re.escape(host_member)}\b", cl_body):
                r1_3_errs.append(f"BUG: sym_cleanup_all() calls cudaFree (not cudaFreeHost) on pinned host `{host_member}`")
            if not re.search(rf"\b{re.escape(host_member)}\s*=\s*(?:nullptr|NULL|0)\s*;", cl_body):
                r1_3_errs.append(f"Mystery 2 DANGLING PTR: sym_cleanup_all() does not reset `{host_member} = nullptr`")
    findings.append(AuditFinding("R1.3", not r1_3_errs, "OK" if not r1_3_errs else "; ".join(r1_3_errs)))
    return findings


def audit_r2_batched_draft_seams(seams_raw: str) -> List[AuditFinding]:
    findings: List[AuditFinding] = []
    seams = strip_cpp_comments(seams_raw)
    fn = extract_function_def(seams, "sym_pp_draft_batch_fused_argmax")
    if fn is None:
        for tag in ("R2.1", "R2.2", "R2.3", "R2.4", "R2.5"):
            findings.append(AuditFinding(tag, False, "missing `sym_pp_draft_batch_fused_argmax` in seams.cpp"))
        return findings

    _off, _sig, body = fn

    # --- R2.1 Env toggle HERD_MUSA_BATCHED_DRAFT (default ON) ---
    r2_1_errs: List[str] = []
    if '"HERD_MUSA_BATCHED_DRAFT"' not in body:
        r2_1_errs.append("missing env gate `HERD_MUSA_BATCHED_DRAFT`")
    elif not re.search(r"v\s*&&\s*v\s*\[\s*0\s*\]\s*==\s*'0'|v\s*!=\s*nullptr\s*&&\s*v\s*\[\s*0\s*\]\s*==\s*'0'", body):
        # Also allow `!(v && v[0] == '0')` or `std::strcmp(v, "0") != 0`
        if not re.search(r"strcmp\s*\(\s*\w+\s*,\s*\"0\"\s*\)", body):
            r2_1_errs.append("HERD_MUSA_BATCHED_DRAFT must default ON and disable only on `'0'`")
    findings.append(AuditFinding("R2.1", not r2_1_errs, "OK" if not r2_1_errs else "; ".join(r2_1_errs)))

    # --- R2.2 Bounds & RAII Guards ---
    r2_2_errs: List[str] = []
    if not (
        re.search(r"\bm\s*<\s*2\b[^;]*\bm\s*>\s*4\b", body)
        or re.search(r"\bm\s*>=\s*2\b[^;]*\bm\s*<=\s*4\b", body)
    ):
        r2_2_errs.append("missing `m in [2..4]` guard")
    if not re.search(r"\bm\s*\*\s*e->hc_\s*(?:>|<=)\s*e->rows_|e->hc_\s*\*\s*m\s*(?:>|<=)\s*e->rows_", body):
        r2_2_errs.append("missing `m * e->hc_ <= e->rows_` guard")
    # gr_xn_ capacity: m <= max(1, buf_rows_/2)  OR  m * 2 <= buf_rows_  OR  buf_rows_ / 2 < m  OR  buf_rows_ >> 1
    has_buf_rows_half = bool(
        re.search(
            r"e->buf_rows_\s*(?:/\s*2|>>\s*1)|"
            r"(?:2\s*\*\s*m|m\s*\*\s*2)\s*(?:>|<=)\s*e->buf_rows_|"
            r"e->buf_rows_\s*(?:<|>=)\s*(?:2\s*\*\s*m|m\s*\*\s*2)",
            body,
        )
    )
    if not has_buf_rows_half:
        r2_2_errs.append("missing `m <= buf_rows_ / 2` gr_xn_ capacity guard (OOB hazard for B=8 m=4!)")
    if not re.search(r"\be->image_at\s*\(", body):
        r2_2_errs.append("missing per-slot `e->image_at(pos_k)` check")
    if not re.search(r"\be->room\s*\(\s*1\s*\)", body):
        r2_2_errs.append("missing `pos_k < e->room(1)` KV OOB guard")
    if not (
        re.search(r"\be->bound_\b", body)
        and re.search(r"~[A-Za-z_]\w*\s*\(\s*\)\s*\{[^}]*(?:bound_|->hold\s*\(|\.hold\s*\()", body, re.DOTALL)
    ):
        r2_2_errs.append("missing RAII RestoreBound guard restoring `e->bound_` on exit")
    findings.append(AuditFinding("R2.2", not r2_2_errs, "OK" if not r2_2_errs else "; ".join(r2_2_errs)))

    # --- R2.3 Graph-External Staging ---
    lam = extract_exec_graph_lambda_body(body)
    pre_graph = body[: body.find("sym_pp_exec_graph")] if "sym_pp_exec_graph" in body else body
    r2_3_errs: List[str] = []
    if "e->ev_hr_" not in pre_graph:
        r2_3_errs.append("missing `e->ev_hr_` staging protection before graph")
    has_hr_h2d = bool(
        re.search(r"cudaMemcpyAsync\s*\(\s*e->cur_\s*,\s*e->h_r_(?:\s*\+[^,]*)?\s*,[^;]*cudaMemcpyHostToDevice", pre_graph, re.DOTALL)
    )
    if not has_hr_h2d:
        # Also accept Wave M10-C isolated local staging pointer derived from `e->h_r_`:
        # `float* h_r_dst = e->h_r_ + ...; cudaMemcpyAsync(e->cur_, h_r_dst, ..., cudaMemcpyHostToDevice, ...)`
        for pm in re.finditer(r"float\s*\*\s*(\w+)\s*=\s*e->h_r_\b[^;]*;", pre_graph):
            pvar = re.escape(pm.group(1))
            if re.search(rf"cudaMemcpyAsync\s*\(\s*e->cur_\s*,\s*{pvar}\s*,[^;]*cudaMemcpyHostToDevice", pre_graph, re.DOTALL):
                has_hr_h2d = True
                break
    if not has_hr_h2d:
        r2_3_errs.append("missing single batched H2D copy from `e->h_r_` to `e->cur_` outside graph")
    if not re.search(r"sym_pp_host_at\s*\([^;]*\*\s*2u?|sym_pp_host_at\s*\([^;]*2u?\s*\*", pre_graph):
        r2_3_errs.append("missing `sym_pp_host_at(..., m * 2)` pinned staging outside graph")
    if "sym_pp_wait_h2d_done" not in pre_graph or "sym_pp_mark_h2d_done" not in pre_graph:
        r2_3_errs.append("missing `sym_pp_wait_h2d_done` / `sym_pp_mark_h2d_done` around `e->at_` H2D")
    if not re.search(r"cudaMemcpyAsync\s*\(\s*e->at_\s*,[^;]*cudaMemcpyHostToDevice", pre_graph, re.DOTALL):
        r2_3_errs.append("missing single batched H2D copy to `e->at_` outside graph")
    findings.append(AuditFinding("R2.3", not r2_3_errs, "OK" if not r2_3_errs else "; ".join(r2_3_errs)))

    # --- R2.4 Whole-Draft Batch Graph Namespace 0x44524254 & wkey ---
    r2_4_errs: List[str] = []
    if "0x44524254" not in pre_graph:
        r2_4_errs.append("missing distinct Whole-Draft Batch Graph namespace `0x44524254` ('DRBT')")
    if "0x44524654" in pre_graph:
        r2_4_errs.append("NAMESPACE COLLISION: uses single-slot `0x44524654` instead of `0x44524254`")
    # Locate wkey block
    wkey_idx = pre_graph.find("wkey")
    wkey_sec = pre_graph[wkey_idx:] if wkey_idx >= 0 else ""
    if not re.search(r"wkey\.push_back\s*\(\s*m\s*\)", wkey_sec):
        r2_4_errs.append("wkey missing `m`")
    if not re.search(r"wkey\.push_back\s*\([^)]*seqs\s*\[", wkey_sec):
        r2_4_errs.append("wkey missing per-slot `seqs[k]`")
    # Per-slot head_key(il, 1): either queried directly inside wkey loop (brace-balanced to allow inner if/else)
    # OR cached in an array in a 0..m loop then pushed into wkey
    def _extract_for_m_bodies(src: str) -> List[str]:
        bodies: List[str] = []
        for fm in re.finditer(r"for\s*\([^)]*<\s*m\b[^)]*\)[^{;]*\{", src, re.DOTALL):
            open_pos = fm.end() - 1
            depth = 0
            end_pos = -1
            for ci in range(open_pos, len(src)):
                ch = src[ci]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end_pos = ci + 1
                        break
            if end_pos > open_pos:
                bodies.append(src[open_pos:end_pos])
        return bodies

    direct_hk = any(
        re.search(r"head_key\s*\(\s*il\s*,\s*1\s*\)", lb)
        and re.search(r"wkey\.push_back\s*\([^)]*(?:head_key\s*\(\s*il\s*,\s*1\s*\)|seq_room_key_for)", lb)
        for lb in _extract_for_m_bodies(wkey_sec)
    )
    cached_hk = False
    for lb in _extract_for_m_bodies(pre_graph):
        cm = re.search(r"\b([A-Za-z_]\w*)\s*\[\s*\w+\s*\]\s*=\s*e->head_key\s*\(\s*il\s*,\s*1\s*\)", lb)
        if cm and re.search(rf"wkey\.push_back\s*\([^)]*\b{re.escape(cm.group(1))}\s*\[", wkey_sec):
            cached_hk = True
            break
    if not (direct_hk or cached_hk):
        r2_4_errs.append("wkey missing per-slot `e->head_key(il, 1)` gathered in a `0..m` loop")
    if not re.search(r"wkey\.push_back\s*\(\s*dr\s*\)", wkey_sec):
        r2_4_errs.append("wkey missing `dr` (draft_rows)")
    if not re.search(r"prompt_lent_\s*\|\|\s*e->work_lent_", wkey_sec):
        r2_4_errs.append("wkey missing `(e->prompt_lent_ || e->work_lent_)`")
    save_own_m = re.search(
        r"\b(?:const\s+)?bool\s+([A-Za-z_]\w*)\s*=\s*[^;]*\be->opt_\.window\s*(?:>\s*2|>=\s*3)",
        pre_graph,
    )
    if not (
        re.search(r"opt_\.window\s*>\s*2", wkey_sec)
        or (save_own_m and re.search(rf"wkey\.push_back\s*\([^;]*\b{re.escape(save_own_m.group(1))}\b", wkey_sec))
    ):
        r2_4_errs.append("wkey missing `(e->opt_.window > 2)`")
    # Graph captures raw d_dst / h_dst pointers inside imma_u3_lmhead_argmax + D2H copy -> wkey MUST encode output dst identity!
    has_dst_in_wkey = bool(
        re.search(r"wkey\.push_back\s*\([^)]*(?:d_dst|h_dst|dst_slot|dst_key|dst_hash)", wkey_sec)
        or (
            re.search(r"\b([A-Za-z_]\w*)\s*=\s*reinterpret_cast<uintptr_t>\s*\(\s*d_dst\s*\)", wkey_sec)
            and re.search(r"wkey\.push_back\s*\(", wkey_sec)
        )
    )
    if not has_dst_in_wkey:
        r2_4_errs.append(
            "GRAPH PTR ALIASING HAZARD: wkey omits `d_dst`/`h_dst` (or `dst_slot`) identity despite "
            "baking raw `d_dst`/`h_dst` pointers into the recorded MUSA Graph!"
        )
    findings.append(AuditFinding("R2.4", not r2_4_errs, "OK" if not r2_4_errs else "; ".join(r2_4_errs)))

    # --- R2.5 In-Graph Execution Order & Invariants ---
    r2_5_errs: List[str] = []
    if lam is None:
        r2_5_errs.append("missing `sym_pp_exec_graph` lambda body")
    else:
        # Forbidden shortcuts inside batched draft
        if re.search(r"\bq4_mtp_eh_concat\s*\(", lam):
            r2_5_errs.append("FORBIDDEN contiguous `q4_mtp_eh_concat` in batched draft (must use `sym_mtp_eh_concat_ptrs`)")
        if re.search(r"\bsym_lmhead_launch_gpu0\b|\bsym_lmhead_run_gpu1\b", lam):
            r2_5_errs.append("FORBIDDEN dual-GPU split lm_head inside multi-stream batched draft (deadlocks GPU0 stage0!)")
        # Must build h_ptrs via seq_state(seqs[k], e->hn_)
        if not re.search(r"seq_state\s*\(\s*seqs\s*\[\s*\w+\s*\]\s*,\s*e->hn_\s*\)", body):
            r2_5_errs.append("missing per-slot `e->seq_state(seqs[k], e->hn_)` for SymMtpHPtrs (forbid contiguous hn_)")
        # DeferMoeCombineGuard + g_allow_defer_moe_combine = false
        if "DeferMoeCombineGuard" not in lam or not re.search(r"g_allow_defer_moe_combine\s*=\s*false\s*;", lam):
            r2_5_errs.append("missing DeferMoeCombineGuard + `g_allow_defer_moe_combine = false` inside graph")
        # RAII guard for rows_of_
        if not re.search(r"~[A-Za-z_]\w*\s*\(\s*\)\s*\{[^}]*rows_of_\s*=\s*nullptr", lam, re.DOTALL):
            r2_5_errs.append("missing RAII RowsOfResetGuard restoring `rows_of_ = nullptr` on exception")

        # Strict topological order checks inside Graph lambda
        stages = [
            ("sym_mtp_eh_concat_ptrs", r"\bsym_mtp_eh_concat_ptrs\s*\("),
            ("d_proj_", r"\be->lin\s*\(\s*e->d_proj_"),
            ("gr_read(hc_attn)", r"\be->gr_read\s*\(\s*B\.hc_attn"),
            ("set_rows_of", r"\be->rows_of_\s*=\s*(?!nullptr\b)"),
            ("block_attend(0,m)", r"\be->block_attend\s*\(\s*0\s*,\s*m\s*\)"),
            ("clear_rows_of", r"\be->rows_of_\s*=\s*nullptr\s*;"),
            ("gr_read_after_write(hc_ffn)", r"\be->gr_read_after_write\s*\(\s*B\.hc_ffn"),
            ("moe_router", r"\be->moe_router\s*\(\s*L\s*,\s*m\s*\)"),
            ("moe_shared", r"\be->moe_shared\s*\(\s*L\s*,\s*il\s*,\s*m\s*\)"),
            ("moe_card", r"\be->moe_card\s*\(\s*L\s*,\s*il\s*,\s*m\b"),
            ("layer_tail", r"\be->layer_tail\s*\(\s*L\s*,\s*il\s*,\s*m\s*\)"),
            ("gr_read(d_hc_head_)", r"\be->gr_read\s*\(\s*e->d_hc_head_"),
            ("imma_u3_lmhead_argmax", r"\bimma_u3_lmhead_argmax\s*\("),
            ("d2h_h_dst", r"cudaMemcpyAsync\s*\(\s*h_dst\s*,\s*d_dst\s*,[^;]*cudaMemcpyDeviceToHost"),
        ]
        # Note: clear_rows_of must be matched AFTER block_attend (ignoring the RAII destructor definition above!)
        pos_map: Dict[str, int] = {}
        search_cursor = 0
        for label, pat in stages:
            # For clear_rows_of, search strictly after block_attend
            start_from = pos_map.get("block_attend(0,m)", 0) if label == "clear_rows_of" else 0
            m_st = re.search(pat, lam[start_from:], re.DOTALL)
            if not m_st:
                r2_5_errs.append(f"missing in-Graph stage `{label}`")
            else:
                pos_map[label] = start_from + m_st.start()

        # Verify strict monotonicity across present stages
        ordered_names = [s[0] for s in stages if s[0] in pos_map]
        for a, b in zip(ordered_names, ordered_names[1:]):
            if pos_map[a] >= pos_map[b]:
                r2_5_errs.append(f"ORDER VIOLATION inside graph: `{a}` must strictly precede `{b}`")

        # Also check n_rows_of_ = 0 right next to clear_rows_of (before gr_read_after_write)
        if "block_attend(0,m)" in pos_map and "gr_read_after_write(hc_ffn)" in pos_map:
            between_attn_ffn = lam[pos_map["block_attend(0,m)"] : pos_map["gr_read_after_write(hc_ffn)"]]
            if not (
                re.search(r"\be->rows_of_\s*=\s*nullptr\s*;", between_attn_ffn)
                and re.search(r"\be->n_rows_of_\s*=\s*0\s*;", between_attn_ffn)
            ):
                r2_5_errs.append(
                    "CRITICAL: `e->rows_of_ = nullptr; e->n_rows_of_ = 0;` must execute unconditionally "
                    "between `block_attend(0, m)` and `gr_read_after_write(B.hc_ffn)`!"
                )

        # Verify flush_pending_moe_combine() called after layer_tail
        if "layer_tail" in pos_map and "gr_read(d_hc_head_)" in pos_map:
            tail_to_head = lam[pos_map["layer_tail"] : pos_map["gr_read(d_hc_head_)"]]
            if "flush_pending_moe_combine()" not in tail_to_head:
                r2_5_errs.append("missing `flush_pending_moe_combine()` after `layer_tail`")
            # Check `own` D2D copy is strictly gated by `if (e->opt_.window > 2)` or Wave M10-I `if (save_own)`
            has_own_d2d = bool(re.search(r"cudaMemcpyDeviceToDevice", tail_to_head))
            if has_own_d2d:
                m_win = re.search(r"\bif\s*\(\s*e->opt_\.window\s*>\s*2\s*\)\s*\{", tail_to_head)
                if not m_win and save_own_m:
                    m_win = re.search(
                        rf"\bif\s*\(\s*{re.escape(save_own_m.group(1))}\s*\)\s*\{{",
                        tail_to_head,
                    )
                if not m_win:
                    r2_5_errs.append("`own` D2D copy must be gated by `if (e->opt_.window > 2)` (or `save_own`) (waste for window<=2!)")
                else:
                    end_w = find_matching_brace(tail_to_head, m_win.end() - 1)
                    outside = tail_to_head[: m_win.start()] + (tail_to_head[end_w + 1 :] if end_w >= 0 else "")
                    if "cudaMemcpyDeviceToDevice" in outside:
                        r2_5_errs.append("unconditional D2D copy outside `if (e->opt_.window > 2)`")
            else:
                r2_5_errs.append("missing `if (e->opt_.window > 2)` per-slot `own` D2D copy")

    findings.append(AuditFinding("R2.5", not r2_5_errs, "OK" if not r2_5_errs else "; ".join(r2_5_errs)))
    return findings


def audit_r3_packed_tiktok_wiring(seams_raw: str) -> List[AuditFinding]:
    findings: List[AuditFinding] = []
    seams = strip_cpp_comments(seams_raw)
    pk_fn = extract_function_def(seams, "musa_sym_pp_bgen_mtp_packed_tiktok")
    if pk_fn is None:
        for tag in ("R3.1", "R3.2", "R3.3"):
            findings.append(AuditFinding(tag, False, "missing `musa_sym_pp_bgen_mtp_packed_tiktok` in seams.cpp"))
        return findings

    pk_body = pk_fn[2]
    dr_lam = extract_named_lambda_body(pk_body, "draft_group_and_maybe_launch_nxt")
    if dr_lam is None:
        for tag in ("R3.1", "R3.2", "R3.3"):
            findings.append(AuditFinding(tag, False, "missing `draft_group_and_maybe_launch_nxt` lambda in packed_tiktok"))
        return findings

    # --- R3.1 Dedicated dr_picks + 1-launch batched draft + disjoint-guarded overlap ---
    r3_1_errs: List[str] = []
    batch_fn = extract_function_def(seams, "sym_pp_draft_batch_fused_argmax")
    batch_fn_body = batch_fn[2] if batch_fn is not None else ""
    if "sym_pp_draft_picks_buf" not in pk_body:
        r3_1_errs.append("packed_tiktok does not query `sym_pp_draft_picks_buf` for dedicated GPU1 dr_picks")
    if "sym_pp_draft_batch_fused_argmax" not in dr_lam:
        r3_1_errs.append("draft_group_and_maybe_launch_nxt does not call `sym_pp_draft_batch_fused_argmax`")
    else:
        b_idx = dr_lam.find("sym_pp_draft_batch_fused_argmax")
        before_b = dr_lam[:b_idx]
        # Restrict the audit to the successful batched arm. The fallback can
        # synchronize the same event, but cannot protect batched picks.
        after_b = re.split(r"\breturn\s*;", dr_lam[b_idx:], maxsplit=1)[0]
        wait = extract_named_lambda_body(pk_body, "wait_draft")
        if wait:
            after_b = re.sub(r"\bwait_draft\s*\([^;]*?\)\s*;", lambda _: wait, after_b)
        m_rec = re.search(r"cudaEventRecord\s*\(\s*ev_dr\s*,\s*st1\s*\)", after_b)
        m_sync = re.search(r"cudaEventSynchronize\s*\(\s*ev_dr\s*\)", after_b)
        if not m_rec:
            r3_1_errs.append("batched draft path missing `cudaEventRecord(ev_dr, st1)`")
        if not m_sync:
            r3_1_errs.append("batched draft path missing `cudaEventSynchronize(ev_dr)`")
        if m_rec and m_sync:
            if m_rec.start() >= m_sync.start():
                r3_1_errs.append("`cudaEventRecord(ev_dr, st1)` must precede `cudaEventSynchronize(ev_dr)`")
            between_rec_sync = after_b[m_rec.end() : m_sync.start()]
            # If stage1 is launched before sync, it MUST be proved disjoint from e1->h_picks_:
            # either (a) guarded explicitly right before launch_grp_stage1, OR
            #        (b) entire batched fast path is gated on dedicated `have_ded_dr_picks`/`has_ded_dr_picks`
            #            AND passes dedicated `ded_d_picks`/`ded_h_picks` (never `e1->h_picks_`)!
            m_st1_pre = re.search(r"launch_grp_stage1\s*\(\s*g_nxt\s*,\s*mb_nxt\s*\)", between_rec_sync)
            if not m_st1_pre:
                r3_1_errs.append(
                    "batched draft misses overlapping `launch_grp_stage1(g_nxt, mb_nxt)` before `ev_dr` sync "
                    "when picks buffer is disjoint"
                )
            else:
                pre_st1 = between_rec_sync[: m_st1_pre.start()]
                inner_disjoint_guard = bool(
                    re.search(
                        r"\bif\s*\([^)]*(?:disjoint|ded_dr|dr_picks|has_ded|have_ded|use_ded|dr_disjoint|picks_disjoint)[^)]*\)",
                        pre_st1,
                    )
                )
                call_args_m = re.search(r"sym_pp_draft_batch_fused_argmax\s*\(([^)]*)\)", after_b)
                call_args = call_args_m.group(1) if call_args_m else ""
                outer_dedicated_only = bool(
                    re.search(
                        r"\bif\s*\([^)]*(?:have_ded_dr_picks|has_ded_dr_picks|use_ded_dr_picks)[^)]*\)",
                        before_b,
                    )
                    and ("ded_d_picks" in call_args or "dr_picks_d" in call_args)
                    and ("e1->d_picks_" not in call_args and "e1->h_picks_" not in call_args)
                )
                if not (inner_disjoint_guard or outer_dedicated_only):
                    r3_1_errs.append(
                        "DATA RACE: `launch_grp_stage1(g_nxt, mb_nxt)` before `cudaEventSynchronize(ev_dr)` "
                        "is NOT guarded by a disjoint dr_picks condition (clobbers shared e1->h_picks_!)"
                    )
        # Ensure batched path handles sub_m >= 2 (partial active subsets) and ensures cover(pos + 1)
        # either in caller lambda or inside sym_pp_draft_batch_fused_argmax.
        if not re.search(r"\b(?:sub_m|dm|dr_m|n_dr|cnt)\s*>=\s*2\b", dr_lam):
            r3_1_errs.append("batched draft missing `sub_m >= 2` threshold for partial active subsets")
        if not (re.search(r"e1->cover\s*\(", dr_lam) or re.search(r"\be->cover\s*\(", batch_fn_body)):
            r3_1_errs.append("batched draft path missing `cover(pos + 1)` in caller or sym_pp_draft_batch_fused_argmax")
    findings.append(AuditFinding("R3.1", not r3_1_errs, "OK" if not r3_1_errs else "; ".join(r3_1_errs)))

    # --- R3.2 Per-slot ahead_pos_ & ahead_tok_ update on batched draft success ---
    r3_2_errs: List[str] = []
    if "sym_pp_draft_batch_fused_argmax" not in dr_lam:
        r3_2_errs.append("no batched draft path -> missing per-slot ahead_pos_/ahead_tok_ update")
    else:
        b_idx = dr_lam.find("sym_pp_draft_batch_fused_argmax")
        batch_sec = dr_lam[b_idx:]
        # Cut before fallback loop if fallback follows batched return
        m_ret = re.search(r"\breturn\s*;", batch_sec)
        if m_ret:
            batch_sec = batch_sec[: m_ret.end()]
        has_seq_ref_update = bool(
            re.search(r"seq_ahead_pos_ref\s*\(\s*e1\s*,", batch_sec)
            and re.search(r"seq_ahead_tok_ref\s*\(\s*e1\s*,", batch_sec)
        )
        has_hold_update = (
            "ahead_pos_" in batch_sec
            and "ahead_tok_" in batch_sec
            and bool(re.search(r"e1->hold\s*\(", batch_sec))
        )
        if not (has_hold_update or has_seq_ref_update):
            if "ahead_pos_" not in batch_sec or "ahead_tok_" not in batch_sec:
                r3_2_errs.append(
                    "batched draft success path missing per-slot `e1->ahead_pos_ = ...` and `e1->ahead_tok_ = ...` "
                    "(causes keep_slot_gpu1 to fall back to first=0 and recompute draft_rows!)"
                )
            else:
                r3_2_errs.append(
                    "batched draft updates ahead_pos_/ahead_tok_ without calling `e1->hold(seq)` or `seq_ahead_*_ref(e1, s)` per slot!"
                )
    findings.append(AuditFinding("R3.2", not r3_2_errs, "OK" if not r3_2_errs else "; ".join(r3_2_errs)))

    # --- R3.3 Clean fallback to launch_draft_one ---
    r3_3_errs: List[str] = []
    if "launch_draft_one" not in dr_lam:
        r3_3_errs.append("missing fallback to `launch_draft_one` when batched draft returns false or sub_m == 1")
    findings.append(AuditFinding("R3.3", not r3_3_errs, "OK" if not r3_3_errs else "; ".join(r3_3_errs)))
    return findings


def audit_all_sources(hpp_raw: str, hip_raw: str, seams_raw: str) -> List[AuditFinding]:
    return (
        audit_r1_musa_sym_pp(hpp_raw, hip_raw)
        + audit_r2_batched_draft_seams(seams_raw)
        + audit_r3_packed_tiktok_wiring(seams_raw)
    )


# =============================================================================
# Section 3: IEEE-754 Float32 0-ULP Oracle for sym_mtp_eh_concat_ptrs
# =============================================================================


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def f32_fma(a: float, b: float, c: float) -> float:
    # Exact fused multiply-add rounded once to IEEE-754 float32
    return f32(math.fma(f32(a), f32(b), f32(c)))


def f32_rsqrt(x: float) -> float:
    return f32(1.0 / math.sqrt(f32(x)))


def _block_sum_256_f32(vals: Sequence[float]) -> float:
    """Exact bit-accurate model of 256-thread 8-warp tree reduction in float32."""
    assert len(vals) == 256
    part = [0.0] * 8
    for wid in range(8):
        # Warp shuffle down: offset 16, 8, 4, 2, 1
        lane = [f32(vals[wid * 32 + i]) for i in range(32)]
        for off in (16, 8, 4, 2, 1):
            nxt = list(lane)
            for i in range(32):
                if i + off < 32:
                    nxt[i] = f32(lane[i] + lane[i + off])
            lane = nxt
        part[wid] = lane[0]
    # Warp 0 reduces part[0..7] with shuffle down 4, 2, 1
    w0 = [f32(part[i]) if i < 8 else 0.0 for i in range(32)]
    for off in (4, 2, 1):
        nxt = list(w0)
        for i in range(32):
            if i + off < 32:
                nxt[i] = f32(w0[i] + w0[i + off])
        w0 = nxt
    return w0[0]


def oracle_upstream_q4_mtp_eh_concat_single(
    e_row: Sequence[float],
    h_slot: Sequence[float],
    w_enorm: Sequence[float],
    w_hnorm: Sequence[float],
    n_embd: int,
    hc: int,
    eps: float,
) -> List[float]:
    """Exact upstream q4_mtp_eh_concat_kernel (qwen4.cu:1008-1030) for 1 sequence."""
    out = [0.0] * (hc * 2 * n_embd)
    f_embd = f32(float(n_embd))
    f_eps = f32(eps)
    for c in range(hc):
        sse_t = [0.0] * 256
        ssh_t = [0.0] * 256
        h_off = c * n_embd
        for tid in range(256):
            sse = 0.0
            ssh = 0.0
            for d in range(tid, n_embd, 256):
                ev = f32(e_row[d])
                hv = f32(h_slot[h_off + d])
                sse = f32_fma(ev, ev, sse)
                ssh = f32_fma(hv, hv, ssh)
            sse_t[tid] = sse
            ssh_t[tid] = ssh
        sum_e = _block_sum_256_f32(sse_t)
        sum_h = _block_sum_256_f32(ssh_t)
        inv_e = f32_rsqrt(f32(f32(sum_e / f_embd) + f_eps))
        inv_h = f32_rsqrt(f32(f32(sum_h / f_embd) + f_eps))
        dst_off = c * 2 * n_embd
        for d in range(n_embd):
            out[dst_off + d] = f32(f32(f32(e_row[d]) * inv_e) * f32(w_enorm[d]))
            out[dst_off + n_embd + d] = f32(f32(f32(h_slot[h_off + d]) * inv_h) * f32(w_hnorm[h_off + d]))
    return out


def model_sym_mtp_eh_concat_ptrs(
    e_batch: Sequence[float],
    h_pool: Dict[int, Sequence[float]],
    h_ptrs: Sequence[int],
    w_enorm: Sequence[float],
    w_hnorm: Sequence[float],
    n_embd: int,
    hc: int,
    m: int,
    eps: float,
    *,
    bug_contiguous_h: bool = False,
    bug_missing_war_sync: bool = False,
) -> List[float]:
    """
    Bit-accurate behavioral model of sym_mtp_eh_concat_ptrs_kernel (grid=m*hc, block=256),
    with optional adversarial fault injection (contiguous h shortcut, missing WAR barrier).
    """
    out = [0.0] * (m * hc * 2 * n_embd)
    f_embd = f32(float(n_embd))
    f_eps = f32(eps)
    for b in range(m * hc):
        t = b // hc
        c = b - t * hc
        e_base = t * n_embd
        if bug_contiguous_h:
            # Lazy shortcut bug: ignores h_ptrs[t], walks linearly from h_ptrs[0] + t
            slot_key = h_ptrs[0] + t
        else:
            slot_key = h_ptrs[t]
        h_slot = h_pool[slot_key]
        h_off = c * n_embd
        sse_t = [0.0] * 256
        ssh_t = [0.0] * 256
        for tid in range(256):
            sse = 0.0
            ssh = 0.0
            for d in range(tid, n_embd, 256):
                ev = f32(e_batch[e_base + d])
                hv = f32(h_slot[h_off + d])
                sse = f32_fma(ev, ev, sse)
                ssh = f32_fma(hv, hv, ssh)
            sse_t[tid] = sse
            ssh_t[tid] = ssh

        if bug_missing_war_sync:
            # Simulate realistic warp skew: warps 1..7 finish sse write, proceed immediately to
            # ssh write into the SAME part[1..7] before warp 0 reads part[1..7] for sse!
            part_e = [0.0] * 8
            part_h = [0.0] * 8
            for wid in range(8):
                le = [f32(sse_t[wid * 32 + i]) for i in range(32)]
                lh = [f32(ssh_t[wid * 32 + i]) for i in range(32)]
                for off in (16, 8, 4, 2, 1):
                    le = [f32(le[i] + le[i + off]) if i + off < 32 else le[i] for i in range(32)]
                    lh = [f32(lh[i] + lh[i + off]) if i + off < 32 else lh[i] for i in range(32)]
                part_e[wid] = le[0]
                part_h[wid] = lh[0]
            # Clobbered part seen by delayed warp 0: lane 0 keeps own part_e[0], lanes 1..7 see part_h[1..7]!
            clobbered = [part_e[0]] + part_h[1:]
            w0 = [f32(clobbered[i]) if i < 8 else 0.0 for i in range(32)]
            for off in (4, 2, 1):
                w0 = [f32(w0[i] + w0[i + off]) if i + off < 32 else w0[i] for i in range(32)]
            sum_e = w0[0]
            sum_h = _block_sum_256_f32(ssh_t)
        else:
            sum_e = _block_sum_256_f32(sse_t)
            sum_h = _block_sum_256_f32(ssh_t)

        inv_e = f32_rsqrt(f32(f32(sum_e / f_embd) + f_eps))
        inv_h = f32_rsqrt(f32(f32(sum_h / f_embd) + f_eps))
        dst_off = (t * hc + c) * 2 * n_embd
        for d in range(n_embd):
            out[dst_off + d] = f32(f32(f32(e_batch[e_base + d]) * inv_e) * f32(w_enorm[d]))
            out[dst_off + n_embd + d] = f32(f32(f32(h_slot[h_off + d]) * inv_h) * f32(w_hnorm[h_off + d]))
    return out


# =============================================================================
# Section 4: Algorithm-G CCT State-Machine Simulator (packed_tiktok + Lifecycle)
# =============================================================================


@dataclass
class CCTCase:
    name: str
    batch_B: int               # 4 (m=2) or 8 (m=4)
    sub_m: int                 # draftable active subset in group [0..m]
    env_batched: bool          # HERD_MUSA_BATCHED_DRAFT
    buf_rows: int              # gr_xn_ capacity (need m <= buf_rows//2)
    rows_cap: int              # e->rows_ (need m*hc <= rows_cap)
    picks_mode: str            # "dedicated_8" | "shared_disjoint" | "shared_overlap"
    window: int                # 2 or 4
    do_nxt: bool               # True in steady beat, False in prime
    pos_within_room: bool      # True -> Graph eligible, False -> eager (no Graph)
    seqs: Tuple[int, ...]      # non-contiguous sequence slot IDs
    # Expected contract outcome signature:
    exp_used_batch: bool
    exp_graph_ns: Optional[int]
    exp_stage1_before_sync: bool
    exp_own_copied: int
    exp_ahead_updated: int
    exp_fallback_singles: int


@dataclass
class SimResult:
    used_batch: bool
    graph_ns: Optional[int]
    stage1_before_sync: bool
    rows_of_cleared_before_moe: bool
    own_copied: int
    ahead_updated: int
    keep_first_eq_1_count: int
    fallback_singles: int
    picks_clobbered: bool
    split_lmhead_invoked: bool
    graph_key_collision: bool
    vram_leaked_objects: int
    draft_tokens: List[int]


def run_packed_tiktok_sim(
    case: CCTCase,
    *,
    bug_late_rows_of_clear: bool = False,
    bug_skip_ahead_update: bool = False,
    bug_eager_stage1_on_shared: bool = False,
    bug_enable_split_lmhead: bool = False,
    bug_leak_cleanup: bool = False,
    bug_omit_seqs_in_wkey: bool = False,
) -> SimResult:
    """
    Executable contract model of Wave M4-E1 `draft_group_and_maybe_launch_nxt` +
    `sym_pp_draft_batch_fused_argmax` + `keep_slot_gpu1` + `sym_cleanup_all`.
    """
    hc = 4
    m_grp = case.batch_B // 2
    assert len(case.seqs) == m_grp
    assert 0 <= case.sub_m <= m_grp

    # GPU1 runtime allocator lifecycle
    allocs: Set[str] = set()
    if case.picks_mode == "dedicated_8":
        allocs.add("dr_picks_d")
        allocs.add("dr_picks_h")
        picks_disjoint = True
    elif case.picks_mode == "shared_disjoint":
        picks_disjoint = True
    else:
        picks_disjoint = False

    # Per-sequence engine state
    pos_of = {s: 10 + i * 7 for i, s in enumerate(case.seqs)}
    next_tok = {s: 100 + s for s in case.seqs}
    ahead_pos = {s: -1 for s in case.seqs}
    ahead_tok = {s: -1 for s in case.seqs}
    draftable = list(case.seqs[: case.sub_m])

    # Shared e1->h_picks_ buffer vs dedicated dr_picks (length 8)
    e1_h_picks = [0] * (m_grp * 2 + (case.sub_m if case.picks_mode == "shared_disjoint" else 0))
    ded_h_picks = [0] * 8

    used_batch = False
    graph_ns: Optional[int] = None
    stage1_before_sync = False
    rows_of_cleared_before_moe = True
    own_copied = 0
    fallback_singles = 0
    picks_clobbered = False
    split_lmhead_invoked = False
    graph_key_collision = False
    collected: List[int] = []

    # Check if batched draft preconditions pass
    batch_ok = (
        case.env_batched
        and case.sub_m >= 2
        and case.sub_m <= 4
        and (case.sub_m * hc <= case.rows_cap)
        and (case.sub_m <= max(1, case.buf_rows // 2))
        and (case.sub_m <= case.rows_cap)
    )

    if case.sub_m == 0:
        if case.do_nxt:
            stage1_before_sync = False  # No ev_dr recorded
    elif batch_ok:
        used_batch = True
        if case.pos_within_room:
            graph_ns = 0x44524254
            # Check Graph key collision against a different seq permutation
            k1 = (graph_ns, case.sub_m, () if bug_omit_seqs_in_wkey else tuple(draftable), case.window > 2)
            alt_seqs = tuple(reversed(draftable))
            k2 = (graph_ns, case.sub_m, () if bug_omit_seqs_in_wkey else alt_seqs, case.window > 2)
            if draftable != list(alt_seqs) and k1 == k2:
                graph_key_collision = True

        # In-Graph execution invariants
        rows_of_active = True  # Set before block_attend(0, sub_m)
        if not bug_late_rows_of_clear:
            rows_of_active = False  # Cleared BEFORE gr_read_after_write / moe_card
        if rows_of_active:
            rows_of_cleared_before_moe = False
        if case.window > 2:
            own_copied = case.sub_m
        if bug_enable_split_lmhead:
            split_lmhead_invoked = True

        # Write draft results into target host buffer
        target_buf = ded_h_picks if case.picks_mode == "dedicated_8" else e1_h_picks
        dr_off = 0 if case.picks_mode == "dedicated_8" else (m_grp * 2 if picks_disjoint else 0)
        expected_toks = [5000 + s for s in draftable]
        for k, tok in enumerate(expected_toks):
            target_buf[dr_off + k] = tok

        # Overlap decision: enqueue stage1(nxt) before ev_dr sync?
        enqueue_pre_sync = case.do_nxt and (picks_disjoint or bug_eager_stage1_on_shared)
        if enqueue_pre_sync:
            stage1_before_sync = True
            # GPU1 stage1 writes verify picks into e1_h_picks[0..m_grp*2-1] concurrently before host reads!
            for j in range(m_grp * 2):
                e1_h_picks[j] = 99999

        # Host reads draft picks after ev_dr sync
        collected = [target_buf[dr_off + k] for k in range(case.sub_m)]
        if collected != expected_toks:
            picks_clobbered = True

        # Per-slot ahead_pos_ / ahead_tok_ update
        if not bug_skip_ahead_update:
            for s in draftable:
                ahead_pos[s] = pos_of[s]
                ahead_tok[s] = next_tok[s]
    else:
        # Fallback to per-slot launch_draft_one
        fallback_singles = case.sub_m
        for s in draftable:
            collected.append(5000 + s)
            ahead_pos[s] = pos_of[s]
            ahead_tok[s] = next_tok[s]
        if case.do_nxt and picks_disjoint:
            stage1_before_sync = True

    # Simulate next beat keep_slot_gpu1 check: first == 1 iff ahead matches!
    keep_first_1 = 0
    for s in draftable:
        if ahead_pos[s] == pos_of[s] and next_tok[s] == ahead_tok[s]:
            keep_first_1 += 1

    # Simulate sym_cleanup_all()
    if not bug_leak_cleanup:
        allocs.clear()
    else:
        allocs.discard("dr_picks_d")  # forgot to free dr_picks_h!

    return SimResult(
        used_batch=used_batch,
        graph_ns=graph_ns,
        stage1_before_sync=stage1_before_sync,
        rows_of_cleared_before_moe=rows_of_cleared_before_moe,
        own_copied=own_copied,
        ahead_updated=sum(1 for s in draftable if ahead_pos[s] == pos_of[s]),
        keep_first_eq_1_count=keep_first_1,
        fallback_singles=fallback_singles,
        picks_clobbered=picks_clobbered,
        split_lmhead_invoked=split_lmhead_invoked,
        graph_key_collision=graph_key_collision,
        vram_leaked_objects=len(allocs),
        draft_tokens=collected,
    )


# =============================================================================
# Section 5: Meta-QA Golden Styles (2 Distinct Styles) & 18 Single-Fault Mutants
# =============================================================================

GOLDEN_A_HPP = r"""
#pragma once
#include <cstddef>
#include <cstdint>
namespace herd::grouped_moe {
struct SymMtpHPtrs {
    const float* p[4];
};
#if defined(__MUSA_BUILD__)
bool sym_mtp_eh_concat_ptrs(const float* e, SymMtpHPtrs h_ptrs,
                            const float* w_enorm, const float* w_hnorm,
                            float* eh_in, int n_embd, int hc, int m, float eps,
                            void* stream) noexcept;
bool sym_pp_draft_picks_buf(void** out_d, void** out_h, int* out_cap) noexcept;
#else
inline bool sym_pp_draft_picks_buf(void**, void**, int*) noexcept { return false; }
#endif
}
"""

GOLDEN_A_HIP = r"""
#if defined(__MUSA_BUILD__)
struct SymPpRuntime {
    void* dr_picks_d = nullptr;
    void* dr_picks_h = nullptr;
    int dr_picks_cap = 0;
};
static SymPpRuntime g_sym_rt;

__device__ __forceinline__ float sym_block_sum_256(float v, float* part) {
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) part[wid] = v;
    __syncthreads();
    float tot = (tid < 8) ? part[tid] : 0.0f;
    if (wid == 0) {
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
        if (lane == 0) part[0] = tot;
    }
    __syncthreads();
    return part[0];
}

__global__ void __launch_bounds__(256)
sym_mtp_eh_concat_ptrs_kernel(const float* __restrict__ e, SymMtpHPtrs h_ptrs,
                              const float* __restrict__ w_enorm, const float* __restrict__ w_hnorm,
                              float* __restrict__ eh_in, int n_embd, int hc, float eps) {
    const int b = int(blockIdx.x);
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = int(threadIdx.x);
    const float* er = e + size_t(t) * size_t(n_embd);
    const float* hr = h_ptrs.p[t] + size_t(c) * size_t(n_embd);
    const float* wh = w_hnorm + size_t(c) * size_t(n_embd);
    float* dst = eh_in + size_t(t * hc + c) * size_t(2 * n_embd);

    __shared__ float part[8];
    float sse = 0.0f;
    float ssh = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float ev = er[d];
        const float hv = hr[d];
        sse = fmaf(ev, ev, sse);
        ssh = fmaf(hv, hv, ssh);
    }
    const float sum_e = sym_block_sum_256(sse, part);
    __syncthreads();
    const float sum_h = sym_block_sum_256(ssh, part);
    const float inv_e = rsqrtf(sum_e / float(n_embd) + eps);
    const float inv_h = rsqrtf(sum_h / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) {
        dst[d] = er[d] * inv_e * w_enorm[d];
        dst[n_embd + d] = hr[d] * inv_h * wh[d];
    }
}

bool sym_mtp_eh_concat_ptrs(const float* e, SymMtpHPtrs h_ptrs,
                            const float* w_enorm, const float* w_hnorm,
                            float* eh_in, int n_embd, int hc, int m, float eps,
                            void* stream) noexcept {
    if (!e || !w_enorm || !w_hnorm || !eh_in || n_embd <= 0 || hc <= 0 || m < 1 || m > 4) return false;
    for (int t = 0; t < m; ++t) {
        if (!h_ptrs.p[t]) return false;
    }
    sym_mtp_eh_concat_ptrs_kernel<<<m * hc, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        e, h_ptrs, w_enorm, w_hnorm, eh_in, n_embd, hc, eps);
    return cudaGetLastError() == cudaSuccess;
}

bool sym_pp_init_runtime(bool with_ep2) noexcept {
    int prev = 0;
    (void)cudaGetDevice(&prev);
    (void)cudaSetDevice(1);
    (void)cudaMalloc(&g_sym_rt.dr_picks_d, 8u * 16u);
    (void)cudaHostAlloc(&g_sym_rt.dr_picks_h, 8u * 16u, cudaHostAllocDefault);
    g_sym_rt.dr_picks_cap = 8;
    (void)cudaSetDevice(prev);
    return true;
}

bool sym_pp_draft_picks_buf(void** out_d, void** out_h, int* out_cap) noexcept {
    if (!out_d || !out_h || !out_cap) return false;
    if (!g_sym_rt.dr_picks_d || !g_sym_rt.dr_picks_h) return false;
    *out_d = g_sym_rt.dr_picks_d;
    *out_h = g_sym_rt.dr_picks_h;
    *out_cap = 8;
    return true;
}

void sym_cleanup_all() noexcept {
    if (g_sym_rt.dr_picks_d) { cudaFree(g_sym_rt.dr_picks_d); g_sym_rt.dr_picks_d = nullptr; }
    if (g_sym_rt.dr_picks_h) { cudaFreeHost(g_sym_rt.dr_picks_h); g_sym_rt.dr_picks_h = nullptr; }
    g_sym_rt.dr_picks_cap = 0;
}
#endif
"""

GOLDEN_A_SEAMS = r"""
bool sym_pp_draft_batch_fused_argmax(Qwen4* e, const int* seqs, const int32_t* tokens, int m,
                                     Likeliest* d_dst, Likeliest* h_dst, int host_slot) {
    static const bool batched_draft_on = [] {
        const char* v = std::getenv("HERD_MUSA_BATCHED_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!batched_draft_on || !e || !seqs || !tokens || !d_dst || !h_dst ||
        m < 2 || m > 4 || m > e->rows_ || m * e->hc_ > e->rows_ || m > std::max(1, e->buf_rows_ / 2)) {
        return false;
    }
    const int il = e->n_layer_;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    const size_t e_row = size_t(e->n_embd_);
    cudaStream_t st = static_cast<cudaStream_t>(e->st_);

    struct RestoreBound {
        Qwen4* q;
        int prev;
        ~RestoreBound() { if (q && prev >= 0) q->hold(prev); }
    } rb{e, e->bound_};

    int64_t pos_arr[4] = {};
    int head_keys[4] = {};
    gm::SymMtpHPtrs h_ptrs = {};
    bool all_in_room = true;
    for (int k = 0; k < m; ++k) {
        if (seqs[k] < 0) return false;
        e->hold(seqs[k]);
        pos_arr[k] = e->pos_;
        if (e->image_at(pos_arr[k])) return false;
        if (pos_arr[k] >= e->room(1)) all_in_room = false;
        head_keys[k] = e->head_key(il, 1);
        h_ptrs.p[k] = e->seq_state(seqs[k], e->hn_);
        if (!h_ptrs.p[k]) return false;
    }

    if (e->ev_hr_) (void)cudaEventSynchronize(static_cast<cudaEvent_t>(e->ev_hr_));
    for (int k = 0; k < m; ++k) {
        e->input(tokens[k], pos_arr[k], e->h_r_ + size_t(k) * e_row);
    }
    if (cudaMemcpyAsync(e->cur_, e->h_r_, size_t(m) * e_row * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return false;
    }
    if (e->ev_hr_) (void)cudaEventRecord(static_cast<cudaEvent_t>(e->ev_hr_), st);

    const int dev_idx = (e->device_ != 0) ? 1 : 0;
    const int at_slot = (host_slot >= 0) ? (host_slot & 1) : 0;
    long long* h_at = gm::sym_pp_host_at(dev_idx, at_slot, size_t(m) * 2u);
    if (h_at) {
        gm::sym_pp_wait_h2d_done(dev_idx, at_slot);
        for (int k = 0; k < m; ++k) {
            h_at[k * 2 + 0] = pos_arr[k];
            h_at[k * 2 + 1] = e->turn(pos_arr[k]);
        }
        (void)cudaMemcpyAsync(e->at_, h_at, size_t(m) * 2u * sizeof(long long), cudaMemcpyHostToDevice, st);
        gm::sym_pp_mark_h2d_done(dev_idx, at_slot, e->st_);
    }

    const bool allow_graph = e->opt_.graphs && all_in_room && (h_at != nullptr);
    std::vector<int> wkey;
    if (allow_graph) {
        wkey.push_back(0x44524254);
        wkey.push_back(m);
        for (int k = 0; k < m; ++k) {
            wkey.push_back(seqs[k]);
            wkey.push_back(head_keys[k]);
        }
        wkey.push_back(dr);
        wkey.push_back((e->prompt_lent_ || e->work_lent_) ? 1 : 0);
        wkey.push_back((e->opt_.window > 2) ? 1 : 0);
        const uintptr_t dst_key = reinterpret_cast<uintptr_t>(d_dst) ^ (reinterpret_cast<uintptr_t>(h_dst) << 1);
        wkey.push_back(int(dst_key & 0xffffffffu));
        wkey.push_back(int((dst_key >> 32) & 0xffffffffu));
    }

    std::vector<int> rows(seqs, seqs + m);
    sym_pp_exec_graph(e, wkey, allow_graph, [&] {
        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_allow_defer_moe_combine = false;
        struct RowsOfResetGuard {
            Qwen4* q;
            ~RowsOfResetGuard() { q->rows_of_ = nullptr; q->n_rows_of_ = 0; }
        } rorg{e};

        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];

        gm::sym_mtp_eh_concat_ptrs(e->cur_, h_ptrs, static_cast<const float*>(e->d_enorm_.p),
                                   static_cast<const float*>(e->d_hnorm_.p), e->gr_xn_,
                                   e->n_embd_, e->hc_, m, e->rms_eps_, e->st_);
        const int total_s = m * e->hc_;
        e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, m);
        e->rows_of_ = rows.data();
        e->n_rows_of_ = m;
        e->block_attend(0, m);
        e->rows_of_ = nullptr;
        e->n_rows_of_ = 0;
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, m);
        e->moe_router(L, m);
        e->moe_shared(L, il, m);
        if (!e->moe_card(L, il, m, false, -1, 0, false)) {
            if (e->moe(L, il, m)) e->moe_add(m);
        }
        e->layer_tail(L, il, m);
        flush_pending_moe_combine();
        if (e->opt_.window > 2) {
            for (int k = 0; k < m; ++k) {
                float* own_k = e->seq_state(seqs[k], e->hn_) + e->hc_dim_;
                (void)cudaMemcpyAsync(own_k, e->r_ + size_t(k) * size_t(e->hc_dim_),
                                      size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
            }
        }
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, m);
        (void)gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, m, d_dst, lds, lds_b, e->st_, e->output_.scale, dr);
        (void)cudaMemcpyAsync(h_dst, d_dst, size_t(m) * sizeof(*h_dst), cudaMemcpyDeviceToHost, st);
    });
    return true;
}

bool musa_sym_pp_bgen_mtp_packed_tiktok() {
    void* raw_dr_d = nullptr;
    void* raw_dr_h = nullptr;
    int dr_cap = 0;
    const bool has_ded_dr_picks = gm::sym_pp_draft_picks_buf(&raw_dr_d, &raw_dr_h, &dr_cap) && (dr_cap >= 4);
    Likeliest* ded_d_picks = static_cast<Likeliest*>(raw_dr_d);
    Likeliest* ded_h_picks = static_cast<Likeliest*>(raw_dr_h);

    auto draft_group_and_maybe_launch_nxt = [&](int g_dr, int g_nxt, int mb_nxt, bool do_draft,
                                                bool do_nxt, bool& nxt_ok) {
        const auto& idxs = grp[g_dr];
        const int m = int(idxs.size());
        nxt_ok = true;
        if (!do_draft) {
            if (do_nxt) nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);
            return;
        }
        int sub_seqs[4] = {};
        int32_t sub_toks[4] = {};
        int sub_idxs[4] = {};
        int sub_m = 0;
        for (int k = 0; k < m; ++k) {
            const int idx = idxs[size_t(k)];
            e1->hold(S[size_t(idx)].seq);
            if (can_guess_next(slots[S[size_t(idx)].b], e1->pos_)) {
                e1->cover(e1->pos_ + 1);
                sub_seqs[sub_m] = S[size_t(idx)].seq;
                sub_toks[sub_m] = slots[S[size_t(idx)].b].next;
                sub_idxs[sub_m] = idx;
                ++sub_m;
            }
        }
        const bool dr_disjoint = has_ded_dr_picks || (e1->wlogits_rows_ >= max_rows + sub_m);
        Likeliest* use_d = has_ded_dr_picks ? ded_d_picks : (e1->d_picks_ + (dr_disjoint ? max_rows : 0));
        Likeliest* use_h = has_ded_dr_picks ? ded_h_picks : (e1->h_picks_ + (dr_disjoint ? max_rows : 0));
        if (sub_m >= 2 && sym_pp_draft_batch_fused_argmax(q4_1, sub_seqs, sub_toks, sub_m, use_d, use_h, 0)) {
            cudaSetDevice(1);
            (void)cudaEventRecord(ev_dr, st1);
            if (do_nxt && dr_disjoint) {
                nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);
            }
            cudaSetDevice(1);
            (void)cudaEventSynchronize(ev_dr);
            for (int k = 0; k < sub_m; ++k) {
                const int idx = sub_idxs[k];
                e1->hold(S[size_t(idx)].seq);
                e1->ahead_pos_ = e1->pos_;
                e1->ahead_tok_ = sub_toks[k];
                S[size_t(idx)].toks[0] = sub_toks[k];
                S[size_t(idx)].toks[1] = use_h[k].token;
                S[size_t(idx)].wlen = 2;
            }
            if (do_nxt && !dr_disjoint) {
                nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);
            }
            return;
        }
        for (int k = 0; k < m; ++k) {
            (void)launch_draft_one(idxs[size_t(k)], k, k & 1);
        }
        if (do_nxt) nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);
    };
    return true;
}
"""

# Style B: distinct naming (`d_dr_picks`/`h_dr_picks`), lazy capture-guarded alloc,
# two independent __shared__ buffers (`part_e[8]`, `part_h[8]`), `2 * m > e->buf_rows_` guard
GOLDEN_B_HPP = r"""
#pragma once
namespace herd::grouped_moe {
#if defined(__MUSA_BUILD__)
struct SymMtpHPtrs {
    const float* p[4];
};
bool sym_mtp_eh_concat_ptrs(const float* e, SymMtpHPtrs h_ptrs,
                            const float* w_enorm, const float* w_hnorm,
                            float* eh_in, int n_embd, int hc, int m, float eps,
                            void* stream) noexcept;
bool sym_pp_draft_picks_buf(void** out_d, void** out_h, int* out_cap) noexcept;
#else
struct SymMtpHPtrs { const float* p[4]; };
#endif
}
"""

GOLDEN_B_HIP = r"""
#if defined(__MUSA_BUILD__)
struct SymRuntimeB {
    void* d_dr_picks = nullptr;
    void* h_dr_picks = nullptr;
};
static SymRuntimeB rt;

__device__ __forceinline__ float bsum256(float v, float* sm) {
    const int tid = int(threadIdx.x);
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if ((tid & 31) == 0) sm[tid >> 5] = v;
    __syncthreads();
    float s = (tid < 8) ? sm[tid] : 0.0f;
    if ((tid >> 5) == 0) {
        for (int o = 4; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
        if ((tid & 31) == 0) sm[0] = s;
    }
    __syncthreads();
    return sm[0];
}

__global__ void __launch_bounds__(256, 4)
sym_mtp_eh_concat_ptrs_kernel(const float* __restrict__ e, SymMtpHPtrs h_ptrs,
                              const float* __restrict__ w_enorm, const float* __restrict__ w_hnorm,
                              float* __restrict__ eh_in, int n_embd, int hc, float eps) {
    const int t = int(blockIdx.x) / hc;
    const int c = int(blockIdx.x) % hc;
    const int tid = int(threadIdx.x);
    const float* er = e + size_t(t) * n_embd;
    const float* hr = h_ptrs.p[t] + size_t(c) * n_embd;
    const float* wh = w_hnorm + size_t(c) * n_embd;
    float* dst = eh_in + size_t(t * hc + c) * (2 * n_embd);

    __shared__ float part_e[8];
    __shared__ float part_h[8];
    float sse = 0.0f, ssh = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        sse = fmaf(er[d], er[d], sse);
        ssh = fmaf(hr[d], hr[d], ssh);
    }
    const float inv_e = rsqrtf(bsum256(sse, part_e) / float(n_embd) + eps);
    const float inv_h = rsqrtf(bsum256(ssh, part_h) / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) {
        dst[d] = er[d] * inv_e * w_enorm[d];
        dst[n_embd + d] = hr[d] * inv_h * wh[d];
    }
}

bool sym_mtp_eh_concat_ptrs(const float* e, SymMtpHPtrs h_ptrs,
                            const float* w_enorm, const float* w_hnorm,
                            float* eh_in, int n_embd, int hc, int m, float eps,
                            void* stream) noexcept {
    if (!e || !w_enorm || !w_hnorm || !eh_in || n_embd <= 0 || hc <= 0 || m <= 0 || m > 4) return false;
    const int grid = m * hc;
    sym_mtp_eh_concat_ptrs_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        e, h_ptrs, w_enorm, w_hnorm, eh_in, n_embd, hc, eps);
    return true;
}

bool sym_pp_draft_picks_buf(void** out_d, void** out_h, int* out_cap) noexcept {
    if (!out_d || !out_h || !out_cap) return false;
    if (!rt.d_dr_picks || !rt.h_dr_picks) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(nullptr, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) return false;
        int prev = 0;
        (void)cudaGetDevice(&prev);
        (void)cudaSetDevice(1);
        if (!rt.d_dr_picks) (void)cudaMalloc(&rt.d_dr_picks, 8u * 16u);
        if (!rt.h_dr_picks) (void)cudaMallocHost(&rt.h_dr_picks, 8u * 16u);
        (void)cudaSetDevice(prev);
        if (!rt.d_dr_picks || !rt.h_dr_picks) return false;
    }
    *out_d = rt.d_dr_picks;
    *out_h = rt.h_dr_picks;
    *out_cap = 8;
    return true;
}

void sym_cleanup_all() noexcept {
    if (rt.d_dr_picks) { cudaFree(rt.d_dr_picks); rt.d_dr_picks = nullptr; }
    if (rt.h_dr_picks) { cudaFreeHost(rt.h_dr_picks); rt.h_dr_picks = nullptr; }
}
#endif
"""

GOLDEN_B_SEAMS = (
    GOLDEN_A_SEAMS.replace("m > std::max(1, e->buf_rows_ / 2)", "2 * m > e->buf_rows_")
    .replace("const bool has_ded_dr_picks", "const bool use_ded_dr_picks")
    .replace("has_ded_dr_picks", "use_ded_dr_picks")
)


def build_18_single_fault_mutants() -> List[Tuple[str, str, str, str, str]]:
    """Return list of (mutant_name, expected_failed_rule, hpp, hip, seams)."""
    mutants: List[Tuple[str, str, str, str, str]] = []

    def add(name: str, rule: str, hpp: str = GOLDEN_A_HPP, hip: str = GOLDEN_A_HIP, seams: str = GOLDEN_A_SEAMS) -> None:
        mutants.append((name, rule, hpp, hip, seams))

    # M01: Missing WAR __syncthreads() between 2 block_sum calls reusing part[8]
    add(
        "M01_missing_war_sync",
        "R1.2",
        hip=GOLDEN_A_HIP.replace("const float sum_e = sym_block_sum_256(sse, part);\n    __syncthreads();",
                                 "const float sum_e = sym_block_sum_256(sse, part);"),
    )
    # M02: Global atomic inside eh_concat kernel (even in dead branch!)
    add(
        "M02_global_atomic_in_eh_concat",
        "R1.2",
        hip=GOLDEN_A_HIP.replace("const float inv_h =", "if (tid == -1) atomicAdd((int*)eh_in, 1);\n    const float inv_h ="),
    )
    # M03: Non-__shared__ local array (LMEM spill hazard)
    add(
        "M03_lmem_local_array_in_eh_concat",
        "R1.2",
        hip=GOLDEN_A_HIP.replace("__shared__ float part[8];", "__shared__ float part[8];\n    float local_tmp[16];"),
    )
    # M04: Contiguous h_ptrs.p[0] shortcut in kernel
    add(
        "M04_contiguous_h_in_eh_concat",
        "R1.2",
        hip=GOLDEN_A_HIP.replace("h_ptrs.p[t] + size_t(c) * size_t(n_embd)", "h_ptrs.p[0] + size_t(t * hc + c) * size_t(n_embd)"),
    )
    # M05: Missing cudaFree(dr_picks_d) in sym_cleanup_all (Mystery 2 VRAM leak)
    add(
        "M05_missing_cudaFree_dr_picks_d",
        "R1.3",
        hip=GOLDEN_A_HIP.replace("if (g_sym_rt.dr_picks_d) { cudaFree(g_sym_rt.dr_picks_d); g_sym_rt.dr_picks_d = nullptr; }", ""),
    )
    # M06: Wrong cudaFree instead of cudaFreeHost on pinned host buffer
    add(
        "M06_wrong_cudaFree_on_pinned_host",
        "R1.3",
        hip=GOLDEN_A_HIP.replace("cudaFreeHost(g_sym_rt.dr_picks_h)", "cudaFree(g_sym_rt.dr_picks_h)"),
    )
    # M07: Lazy malloc in sym_pp_draft_picks_buf without cudaStreamIsCapturing guard
    add(
        "M07_unguarded_lazy_malloc_in_capture",
        "R1.3",
        hip=GOLDEN_B_HIP.replace(
            "if (cudaStreamIsCapturing(nullptr, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) return false;",
            "",
        ),
        hpp=GOLDEN_B_HPP,
    )
    # M08: Missing HERD_MUSA_BATCHED_DRAFT env gate
    add(
        "M08_missing_env_gate",
        "R2.1",
        seams=GOLDEN_A_SEAMS.replace('std::getenv("HERD_MUSA_BATCHED_DRAFT")', "nullptr"),
    )
    # M09: Missing buf_rows_ / 2 gr_xn_ capacity guard
    add(
        "M09_missing_buf_rows_half_guard",
        "R2.2",
        seams=GOLDEN_A_SEAMS.replace(" || m > std::max(1, e->buf_rows_ / 2)", ""),
    )
    # M10: Missing m * e->hc_ > e->rows_ guard
    add(
        "M10_missing_m_hc_rows_guard",
        "R2.2",
        seams=GOLDEN_A_SEAMS.replace(" || m * e->hc_ > e->rows_", ""),
    )
    # M11: Wrong Whole-Draft Graph namespace colliding with single-slot 0x44524654
    add(
        "M11_graph_namespace_collision",
        "R2.4",
        seams=GOLDEN_A_SEAMS.replace("0x44524254", "0x44524654"),
    )
    # M12: wkey omits per-slot head_key(il, 1)
    add(
        "M12_wkey_missing_per_slot_head_key",
        "R2.4",
        seams=GOLDEN_A_SEAMS.replace("head_keys[k] = e->head_key(il, 1);", "head_keys[k] = 0;"),
    )
    # M13: Contiguous hn_ shortcut in seams.cpp (skips seq_state(seqs[k], e->hn_))
    add(
        "M13_contiguous_hn_shortcut_seams",
        "R2.5",
        seams=GOLDEN_A_SEAMS.replace("e->seq_state(seqs[k], e->hn_)", "e->hn_ + size_t(k) * e->hc_dim_"),
    )
    # M14: Late rows_of_ reset (after moe_card instead of right after block_attend)
    add(
        "M14_late_rows_of_reset",
        "R2.5",
        seams=GOLDEN_A_SEAMS.replace(
            "e->block_attend(0, m);\n        e->rows_of_ = nullptr;\n        e->n_rows_of_ = 0;",
            "e->block_attend(0, m);",
        ).replace(
            "e->layer_tail(L, il, m);",
            "e->rows_of_ = nullptr;\n        e->n_rows_of_ = 0;\n        e->layer_tail(L, il, m);",
        ),
    )
    # M15: Unconditional `own` D2D copy without `if (e->opt_.window > 2)`
    add(
        "M15_unconditional_own_copy",
        "R2.5",
        seams=GOLDEN_A_SEAMS.replace("if (e->opt_.window > 2) {", "if (true) {"),
    )
    # M16: Invoking dual-GPU split lm_head inside batched draft (deadlocks GPU0 stage0!)
    add(
        "M16_split_lmhead_in_batch_draft",
        "R2.5",
        seams=GOLDEN_A_SEAMS.replace(
            "gm::imma_u3_lmhead_argmax",
            "gm::sym_lmhead_run_gpu1(); (void)gm::imma_u3_lmhead_argmax",
        ),
    )
    # M17: Missing ahead_pos_ / ahead_tok_ update in packed_tiktok batched draft
    add(
        "M17_missing_ahead_update",
        "R3.2",
        seams=GOLDEN_A_SEAMS.replace("e1->ahead_pos_ = e1->pos_;\n                e1->ahead_tok_ = sub_toks[k];", ""),
    )
    # M18: Launching stage1(g_nxt) before ev_dr sync WITHOUT disjoint guard (clobbers shared picks!)
    add(
        "M18_unguarded_stage1_before_sync",
        "R3.1",
        seams=GOLDEN_A_SEAMS.replace("if (do_nxt && dr_disjoint) {", "if (do_nxt) {"),
    )
    # M19: wkey omits d_dst/h_dst output target identity despite baking raw pointers into Graph!
    add(
        "M19_wkey_missing_dst_identity",
        "R2.4",
        seams=GOLDEN_A_SEAMS.replace(
            "        const uintptr_t dst_key = reinterpret_cast<uintptr_t>(d_dst) ^ (reinterpret_cast<uintptr_t>(h_dst) << 1);\n"
            "        wkey.push_back(int(dst_key & 0xffffffffu));\n"
            "        wkey.push_back(int((dst_key >> 32) & 0xffffffffu));\n",
            "",
        ),
    )
    return mutants


# =============================================================================
# Section 6: Unit Tests (Oracle + CCT + Counterexamples + Meta-QA + Live Repo)
# =============================================================================


class TestWaveM4E1BatchedDraft(unittest.TestCase):
    def test_01_eh_concat_ptrs_f32_zero_ulp_oracle_and_war_skew(self) -> None:
        """Verify 0-ULP IEEE-754 float32 parity of sym_mtp_eh_concat_ptrs vs upstream q4_mtp_eh_concat."""
        eps = 1e-6
        configs = [
            # (m, hc, n_embd, h_ptrs_order, pattern)
            (2, 4, 256, [7, 2], "mixed_sign"),
            (3, 4, 512, [5, 0, 6], "large_mag"),
            (4, 4, 256, [6, 1, 7, 3], "zero_and_tiny"),
            (4, 2, 512, [3, 2, 1, 0], "reverse_slots"),
        ]
        for m, hc, n_embd, h_ptrs, pat in configs:
            # Build non-contiguous pool of 8 sequence hidden states with distinct distributions
            h_pool: Dict[int, List[float]] = {}
            for s in range(8):
                arr: List[float] = []
                for idx in range(hc * n_embd):
                    if pat == "zero_and_tiny" and s == h_ptrs[0]:
                        v = 0.0
                    elif pat == "zero_and_tiny" and s == h_ptrs[1]:
                        v = f32(1e-6 * ((idx % 7) - 3))
                    elif pat == "large_mag":
                        v = f32(1e3 * math.sin(0.13 * idx + 1.7 * (s + 1)))
                    else:
                        v = f32(math.cos(0.07 * idx + 0.9 * (s + 1)) * (1.0 + 0.3 * s))
                    arr.append(v)
                h_pool[s] = arr

            e_batch: List[float] = []
            for t in range(m):
                for d in range(n_embd):
                    if pat == "zero_and_tiny" and t == 2:
                        e_batch.append(0.0)
                    else:
                        e_batch.append(f32(math.sin(0.11 * d + 2.3 * (t + 1))))
            w_enorm = [f32(0.8 + 0.001 * (d % 97)) for d in range(n_embd)]
            w_hnorm = [f32(1.1 - 0.002 * (d % 89)) for d in range(hc * n_embd)]

            got = model_sym_mtp_eh_concat_ptrs(e_batch, h_pool, h_ptrs, w_enorm, w_hnorm, n_embd, hc, m, eps)
            ref: List[float] = []
            for t in range(m):
                ref.extend(
                    oracle_upstream_q4_mtp_eh_concat_single(
                        e_batch[t * n_embd : (t + 1) * n_embd],
                        h_pool[h_ptrs[t]],
                        w_enorm,
                        w_hnorm,
                        n_embd,
                        hc,
                        eps,
                    )
                )
            self.assertEqual(len(got), len(ref))
            for i, (g, r) in enumerate(zip(got, ref)):
                self.assertEqual(
                    f32_bits(g),
                    f32_bits(r),
                    f"0-ULP mismatch at config=({m},{hc},{n_embd},{pat}) idx={i}: got={g} ref={r}",
                )

    def test_02_cct_packed_tiktok_batched_draft_matrix(self) -> None:
        """Algorithm-G Constrained Combinatorial Testing (18 feasible high-interaction rows)."""
        cases = [
            # B=4 (m=2), steady, dedicated 8-slot dr_picks, window=2 -> batch + overlap + no own copy
            CCTCase("B4_m2_ded_win2_steady", 4, 2, True, 8, 16, "dedicated_8", 2, True, True, (2, 0),
                    True, 0x44524254, True, 0, 2, 0),
            # B=4 (m=2), prime (do_nxt=False), dedicated, window=4 -> batch + own copy x2 + no stage1
            CCTCase("B4_m2_ded_win4_prime", 4, 2, True, 8, 16, "dedicated_8", 4, False, True, (3, 1),
                    True, 0x44524254, False, 2, 2, 0),
            # B=8 (m=4), steady, dedicated 8-slot dr_picks, window=2 -> 1 Graph launch for all 4 slots!
            CCTCase("B8_m4_ded_win2_steady", 8, 4, True, 8, 16, "dedicated_8", 2, True, True, (6, 2, 7, 1),
                    True, 0x44524254, True, 0, 4, 0),
            # B=8 (m=4), steady, window=4 -> per-slot own copy x4
            CCTCase("B8_m4_ded_win4_steady", 8, 4, True, 8, 16, "dedicated_8", 4, True, True, (4, 0, 5, 3),
                    True, 0x44524254, True, 4, 4, 0),
            # B=8 partial EOS: sub_m=3 (1 slot finished) -> batched 3-row Graph!
            CCTCase("B8_partial_sub3_ded", 8, 3, True, 8, 16, "dedicated_8", 2, True, True, (7, 5, 2, 0),
                    True, 0x44524254, True, 0, 3, 0),
            # B=8 partial EOS: sub_m=2 -> batched 2-row Graph!
            CCTCase("B8_partial_sub2_ded", 8, 2, True, 8, 16, "dedicated_8", 2, True, True, (7, 5, 2, 0),
                    True, 0x44524254, True, 0, 2, 0),
            # B=8 partial EOS: sub_m=1 -> fallback single launch_draft_one (1 call)
            CCTCase("B8_partial_sub1_fallback", 8, 1, True, 8, 16, "dedicated_8", 2, True, True, (7, 5, 2, 0),
                    False, None, True, 0, 1, 1),
            # B=8 all finished: sub_m=0 -> no draft launched
            CCTCase("B8_sub0_none", 8, 0, True, 8, 16, "dedicated_8", 2, True, True, (7, 5, 2, 0),
                    False, None, False, 0, 0, 0),
            # Env kill-switch: HERD_MUSA_BATCHED_DRAFT=0 -> fallback 4x launch_draft_one
            CCTCase("B8_env_off_fallback", 8, 4, False, 8, 16, "dedicated_8", 2, True, True, (6, 2, 7, 1),
                    False, None, True, 0, 4, 4),
            # Tight gr_xn_ capacity: buf_rows=6 -> max_m=3 -> sub_m=4 MUST fallback (no OOB!)
            CCTCase("B8_m4_tight_buf_rows_fallback", 8, 4, True, 6, 16, "dedicated_8", 2, True, True, (6, 2, 7, 1),
                    False, None, True, 0, 4, 4),
            # Tight gr_xn_ capacity: buf_rows=6 -> max_m=3 -> sub_m=3 SUCCEEDS!
            CCTCase("B8_m3_exact_buf_rows_pass", 8, 3, True, 6, 16, "dedicated_8", 2, True, True, (6, 2, 7, 1),
                    True, 0x44524254, True, 0, 3, 0),
            # Tight rows_cap: rows_cap=12 < m*hc=16 -> sub_m=4 MUST fallback!
            CCTCase("B8_m4_tight_rows_cap_fallback", 8, 4, True, 8, 12, "dedicated_8", 2, True, True, (6, 2, 7, 1),
                    False, None, True, 0, 4, 4),
            # Shared e1->h_picks_ with disjoint offset (wlogits_rows >= max_rows+sub_m) -> safe overlap
            CCTCase("B4_shared_disjoint_overlap", 4, 2, True, 8, 16, "shared_disjoint", 2, True, True, (1, 3),
                    True, 0x44524254, True, 0, 2, 0),
            # Shared e1->h_picks_ OVERLAPPING (no dedicated buf, small wlogits_rows) -> MUST NOT enqueue stage1 before sync!
            CCTCase("B8_shared_overlap_no_presync", 8, 4, True, 8, 16, "shared_overlap", 2, True, True, (0, 2, 4, 6),
                    True, 0x44524254, False, 0, 4, 0),
            # Shared overlap + B=4 + window=4 -> no presync + own copy x2
            CCTCase("B4_shared_overlap_win4", 4, 2, True, 8, 16, "shared_overlap", 4, True, True, (2, 3),
                    True, 0x44524254, False, 2, 2, 0),
            # pos >= room(1) -> eager batched draft (no Graph capture, graph_ns=None)
            CCTCase("B8_pos_exceeds_room_eager", 8, 4, True, 8, 16, "dedicated_8", 2, True, False, (5, 4, 3, 2),
                    True, None, True, 0, 4, 0),
            # B=4 sub_m=1 with shared_overlap -> fallback single, no presync overlap
            CCTCase("B4_sub1_shared_overlap", 4, 1, True, 8, 16, "shared_overlap", 2, True, True, (3, 0),
                    False, None, False, 0, 1, 1),
            # B=8 buf_rows=4 -> max_m=2 -> sub_m=2 succeeds while sub_m=3/4 fallback
            CCTCase("B8_buf_rows4_sub2_pass", 8, 2, True, 4, 16, "dedicated_8", 2, True, True, (7, 1, 5, 3),
                    True, 0x44524254, True, 0, 2, 0),
        ]

        for c in cases:
            with self.subTest(case=c.name):
                res = run_packed_tiktok_sim(c)
                self.assertEqual(res.used_batch, c.exp_used_batch)
                self.assertEqual(res.graph_ns, c.exp_graph_ns)
                self.assertEqual(res.stage1_before_sync, c.exp_stage1_before_sync)
                self.assertTrue(res.rows_of_cleared_before_moe)
                self.assertEqual(res.own_copied, c.exp_own_copied)
                self.assertEqual(res.ahead_updated, c.exp_ahead_updated)
                self.assertEqual(res.keep_first_eq_1_count, c.sub_m)
                self.assertEqual(res.fallback_singles, c.exp_fallback_singles)
                self.assertFalse(res.picks_clobbered)
                self.assertFalse(res.split_lmhead_invoked)
                self.assertFalse(res.graph_key_collision)
                self.assertEqual(res.vram_leaked_objects, 0)

    def test_03_adversarial_counterexamples(self) -> None:
        """8 constructive behavioral counterexamples proving each contract rule prevents a real failure."""
        base_b8 = CCTCase("B8_base", 8, 4, True, 8, 16, "dedicated_8", 2, True, True, (6, 2, 7, 1),
                          True, 0x44524254, True, 0, 4, 0)

        # CE1: Contiguous hn_ + k*dh shortcut reads wrong sequence hidden state when seqs are non-contiguous
        n_embd, hc, m = 256, 4, 4
        h_pool = {s: [f32(float(s + 1) * (1.0 + 0.01 * (i % 31))) for i in range(hc * n_embd)] for s in range(8)}
        e_batch = [f32(0.5 + 0.01 * (i % 17)) for i in range(m * n_embd)]
        w_enorm = [f32(1.0)] * n_embd
        w_hnorm = [f32(1.0)] * (hc * n_embd)
        seqs = [2, 6, 0, 4]  # non-contiguous!
        ref = model_sym_mtp_eh_concat_ptrs(e_batch, h_pool, seqs, w_enorm, w_hnorm, n_embd, hc, m, 1e-6)
        bad = model_sym_mtp_eh_concat_ptrs(
            e_batch, h_pool, seqs, w_enorm, w_hnorm, n_embd, hc, m, 1e-6, bug_contiguous_h=True
        )
        # Note: h_pool[s] scales uniformly by (s+1) which RMSNorm would cancel; break scale symmetry!
        h_pool[6][0] = f32(50.0)
        h_pool[3][0] = f32(-50.0)
        ref = model_sym_mtp_eh_concat_ptrs(e_batch, h_pool, seqs, w_enorm, w_hnorm, n_embd, hc, m, 1e-6)
        bad = model_sym_mtp_eh_concat_ptrs(
            e_batch, h_pool, seqs, w_enorm, w_hnorm, n_embd, hc, m, 1e-6, bug_contiguous_h=True
        )
        max_diff_ce1 = max(abs(a - b) for a, b in zip(ref, bad))
        self.assertGreater(max_diff_ce1, 0.5, "CE1 failed to witness contiguous hn_ corruption")

        # CE2: Forgetting to clear rows_of_ right after block_attend breaks MoE SharedAppend/Dedup
        res_ce2 = run_packed_tiktok_sim(base_b8, bug_late_rows_of_clear=True)
        self.assertFalse(res_ce2.rows_of_cleared_before_moe, "CE2 must catch late rows_of_ reset")

        # CE3: Forgetting per-slot ahead_pos_/ahead_tok_ update forces redundant draft_rows (first=0)
        res_ce3 = run_packed_tiktok_sim(base_b8, bug_skip_ahead_update=True)
        self.assertEqual(res_ce3.keep_first_eq_1_count, 0, "CE3 must witness 0/4 keep_slot_gpu1 fast-path hits")

        # CE4: Missing WAR __syncthreads() between sse & ssh reductions corrupts inv_e under warp skew
        e_skew = [f32(0.01 * ((i % 13) + 1)) for i in range(2 * n_embd)]
        h_skew_pool = {
            0: [f32(100.0 * ((i % 7) + 1)) for i in range(hc * n_embd)],
            1: [f32(200.0 * ((i % 5) + 1)) for i in range(hc * n_embd)],
        }
        clean_ce4 = model_sym_mtp_eh_concat_ptrs(e_skew, h_skew_pool, [0, 1], w_enorm, w_hnorm, n_embd, hc, 2, 1e-6)
        raced_ce4 = model_sym_mtp_eh_concat_ptrs(
            e_skew, h_skew_pool, [0, 1], w_enorm, w_hnorm, n_embd, hc, 2, 1e-6, bug_missing_war_sync=True
        )
        max_diff_ce4 = max(abs(a - b) for a, b in zip(clean_ce4, raced_ce4))
        self.assertGreater(max_diff_ce4, 0.5, "CE4 must witness part[8] WAR corruption under warp skew")

        # CE5: Omitting dr_picks_h free in sym_cleanup_all() triggers Mystery 2 pinned leak
        res_ce5 = run_packed_tiktok_sim(base_b8, bug_leak_cleanup=True)
        self.assertGreater(res_ce5.vram_leaked_objects, 0, "CE5 must witness Mystery 2 cleanup leak")

        # CE6: Enqueuing stage1(nxt) before ev_dr sync while sharing e1->h_picks_[0..3] clobbers draft tokens
        overlap_case = CCTCase("B8_overlap", 8, 4, True, 8, 16, "shared_overlap", 2, True, True, (0, 2, 4, 6),
                               True, 0x44524254, False, 0, 4, 0)
        res_ce6 = run_packed_tiktok_sim(overlap_case, bug_eager_stage1_on_shared=True)
        self.assertTrue(res_ce6.picks_clobbered, "CE6 must witness shared h_picks_ clobber race")

        # CE7: Enabling dual-GPU split lm_head in multi-stream batched draft contends/deadlocks GPU0 stage0
        res_ce7 = run_packed_tiktok_sim(base_b8, bug_enable_split_lmhead=True)
        self.assertTrue(res_ce7.split_lmhead_invoked, "CE7 must witness forbidden split lm_head invocation")

        # CE8: Omitting per-slot seqs from wkey causes silent Graph key collision across distinct slot permutations
        res_ce8 = run_packed_tiktok_sim(base_b8, bug_omit_seqs_in_wkey=True)
        self.assertTrue(res_ce8.graph_key_collision, "CE8 must witness wkey collision when seqs are omitted")

    def test_04_meta_qa_golden_styles_and_18_mutants(self) -> None:
        """Closed-loop Meta-QA: 2 distinct Golden C++ styles -> 0 FP; 18 single-fault mutants -> 18/18 killed."""
        for style_name, (hpp, hip, seams) in [
            ("Golden_Style_A", (GOLDEN_A_HPP, GOLDEN_A_HIP, GOLDEN_A_SEAMS)),
            ("Golden_Style_B", (GOLDEN_B_HPP, GOLDEN_B_HIP, GOLDEN_B_SEAMS)),
        ]:
            res = audit_all_sources(hpp, hip, seams)
            failed = [f"{f.rule}: {f.detail}" for f in res if not f.passed]
            self.assertEqual(failed, [], f"Meta-QA FALSE POSITIVE on {style_name}: {failed}")

        mutants = build_18_single_fault_mutants()
        self.assertGreaterEqual(len(mutants), 18)
        for m_name, exp_rule, hpp, hip, seams in mutants:
            with self.subTest(mutant=m_name):
                res = audit_all_sources(hpp, hip, seams)
                failed_rules = {f.rule: f.detail for f in res if not f.passed}
                self.assertIn(
                    exp_rule,
                    failed_rules,
                    f"Meta-QA ESCAPED MUTANT {m_name}: expected rule {exp_rule} to FAIL, got failed={failed_rules}",
                )

    def test_05_live_repo_contract_audit(self) -> None:
        """Audit the real working tree files against ordered contract R1.1..R3.3."""
        hpp_raw = SYM_HPP_PATH.read_text(encoding="utf-8")
        hip_raw = SYM_HIP_PATH.read_text(encoding="utf-8")
        seams_raw = SEAMS_CPP_PATH.read_text(encoding="utf-8")

        findings = audit_all_sources(hpp_raw, hip_raw, seams_raw)
        lines = ["\n=== Wave M4-E1 Live Repo Contract Audit (R1.1..R3.3) ==="]
        failed: List[str] = []
        for f in findings:
            status = "PASS" if f.passed else "FAIL"
            lines.append(f"  [{status}] {f.rule}: {f.detail}")
            if not f.passed:
                failed.append(f"{f.rule}: {f.detail}")
        print("\n".join(lines), flush=True)
        self.assertEqual(failed, [], f"Wave M4-E1 live repo audit RED ({len(failed)}/{len(findings)} rules failing)")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestWaveM4E1BatchedDraft)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
