#!/usr/bin/env python3
"""Adversarial CCT + C++ host subprocess + mathematical oracle + Meta-QA mutant suite
for Wave CDM-10B (`2x MTT S80` Symmetric Zero-Host BAR2 Spin-Wait TP+EP=2, grouped-moe side).

Ordered requirements (Algorithm G axes):
  R1_ENV_FAILCLOSED        : HERD_MUSA_SYM_TP2 strictly fail-closed: unset/""/"0" -> false (rc=0),
                             "1" -> true (rc=0), any other value -> stderr naming env + SIGABRT.
                             Compiled and executed directly from live musa_sym_tp2.hip via g++.
  R2_SENTINEL_AND_NO_NAN   : (a) Every __global__ kernel in imma_u4_experts.hip that loads an
                                 expert index from d_ids[...] and indexes d_slots_layer[idx]
                                 MUST guard idx < 0 before indexing (covers all 10 unguarded
                                 r=1/single-slot & s_eid kernels, not just 7).
                             (b) Global-exact Top-8 parity filter: both ranks normalize over all
                                 256 experts, set non-local (eid & 1) != rank to (eid=-1, wt=0.0f),
                                 preserving 0-ULP global weights (including 0-local-hit degenerate
                                 rows).
                             (c) 0*NaN immunity: sym_tp2_moe_combine_allreduce_gr_write and
                                 sym_tp2_moe_sum_allreduce_f32 MUST branch-skip ids[k] < 0 BEFORE
                                 reading d[k]/dx[k] so NaN/Inf garbage in non-local slots never
                                 poisons results via 0.0f * NaN.
  R3_WEIGHT_SLICING_LMHEAD : Mathematical oracle + live contract audit for all 7 tensor classes:
                             4-segment attn_qkv_gate ([Q,K,V,Z]), 3-segment ssm_conv1d ([Q,K,V]),
                             2-segment ssm_beta_alpha ([beta,alpha] pad64), row-split dense/F32,
                             col-split (dequant-then-half) ssm_out/attn_output/ffn_down_shexp,
                             segmented balanced output.weight (Rank 0: [0..65535]U[131072..189695],
                             Rank 1: [65536..131071]U[189696..248319]) with 50/50 draft split
                             and deterministic global-smaller-id tie-break on val0 == val1.
  R4_BAR2_PROTOCOL_CLEANUP : musa_sym_tp2.{hpp,hip} + decode.cu inclusion: __threadfence_system()
                             publish semantics, GPU-resident monotonic seq counters (MUSA Graph
                             replayable), clock64() backoff spin-wait with bounded timeout,
                             __launch_bounds__ on every __global__ kernel, 0 atomicAdd global
                             barriers, large-chunk prefill support, and Mystery-2 zero-leak
                             teardown wired to herd_musa_pre_engine_destroy + atexit/set_terminate.
  R5_SEAMS_ORCHESTRATION   : seams.cpp wiring for Plan X dual full-layer symmetric Qwen4 instances:
                             Engine::open (preserve original draft) & Engine::load (lo_=0, end_=-1),
                             herd_musa_sym_tp2_on_q4_geometry export (even-div check + half-width
                             dims while keeping n_vocab_ intact), musa_fill_expert_cache 128+128
                             even/odd reusing 256 slots with outside_bytes_==0, ao_ AllReduce in
                             q4_gr_read_after_write_musa, fused combine+AR+write in
                             q4_moe_combine_gr_write_seam (no defer), q4_moe_sum_later allowing
                             n_ff_shexp_==256, q4_route_card parity filter, prefill moe_rows /
                             musa_moe_host sum+AR, SymTp2PeerWorker (deadlock-free prefill) +
                             symmetric dual-GPU MUSA Graph capture/launch, and default-OFF gating.
  R6_META_QA_MUTANTS       : 12 single-fault adversarial mutants injected in-memory against clean
                             synthetic sources; 12/12 deterministically killed with 0 false positives.
"""

from __future__ import annotations

import math
import os
import pathlib
import re
import signal
import struct
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"

HDR_SYM_TP2 = SRC_DIR / "musa_sym_tp2.hpp"
SRC_SYM_TP2 = SRC_DIR / "musa_sym_tp2.hip"
SRC_DECODE_CU = SRC_DIR / "decode.cu"
SRC_U4_EXPERTS = SRC_DIR / "imma_u4_experts.hip"
SRC_SEAMS = SRC_DIR / "seams.cpp"

ENV_SYM_TP2 = "HERD_MUSA_SYM_TP2"

ORDERED_REQS = (
    "R1_ENV_FAILCLOSED",
    "R2_SENTINEL_AND_NO_NAN",
    "R3_WEIGHT_SLICING_LMHEAD",
    "R4_BAR2_PROTOCOL_CLEANUP",
    "R5_SEAMS_ORCHESTRATION",
    "R6_META_QA_MUTANTS",
)

# =============================================================================
# Shared C/C++ lexical & brace-balanced parsing helpers (anti-brittle regexes)
# =============================================================================


def strip_cpp_comments(src: str) -> str:
    """Strip // and /* */ comments while preserving string literals and newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == '"' or ch == "'":
            q = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif c == q:
                    break
        elif ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def extract_brace_block(src: str, open_brace_idx: int) -> str:
    """Return balanced `{ ... }` substring starting at open_brace_idx."""
    assert src[open_brace_idx] == "{"
    depth = 0
    i = open_brace_idx
    n = len(src)
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
            q = c
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                elif src[i] == q:
                    i += 1
                    break
                else:
                    i += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return src[open_brace_idx : i + 1]
        i += 1
    raise ValueError(f"Unbalanced brace at offset {open_brace_idx}")


def extract_function_def(src: str, func_name: str) -> Optional[str]:
    """Extract full function definition (signature + balanced body) by name from comment-stripped src."""
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(src):
        # Scan backwards to line start to reject call sites inside statements.
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix = src[line_start : m.start()].strip()
        if not prefix:
            # Could be return type on previous line (common for __global__ / long return types).
            prev_nl = src.rfind("\n", 0, max(0, line_start - 1))
            prev_line = src[prev_nl + 1 : max(0, line_start - 1)].strip()
            if not prev_line or prev_line.endswith(";") or prev_line.endswith("{") or prev_line.endswith("}"):
                continue
        else:
            prefix_clean = re.sub(r"__attribute__\s*\(\([^)]*\)\)", "", prefix)
            if any(tok in prefix_clean for tok in ("return ", "=", "(", "->", ".", "?", ":", ",")):
                continue
        # Match balanced parameter list `(...)`
        p = m.end() - 1
        depth = 0
        n = len(src)
        while p < n:
            if src[p] == "(":
                depth += 1
            elif src[p] == ")":
                depth -= 1
                if depth == 0:
                    p += 1
                    break
            p += 1
        # Skip trailing qualifiers (const, noexcept, override, attributes) to `{` or `;`
        q = p
        while q < n and src[q] not in "{;":
            q += 1
        if q < n and src[q] == "{":
            body = extract_brace_block(src, q)
            return src[line_start : q] + body
    return None


def iter_global_kernels(src: str) -> List[Tuple[str, str, int]]:
    """Return list of (kernel_name, full_kernel_text, 1-based line_no) for all __global__ functions."""
    clean = strip_cpp_comments(src)
    results: List[Tuple[str, str, int]] = []
    n = len(clean)
    for m in re.finditer(r"\b__global__\b", clean):
        line_no = clean.count("\n", 0, m.start()) + 1
        scan = m.end()
        # Skip arbitrary order of qualifiers (`void`, `static`, `inline`, `__launch_bounds__(...)`, `__attribute__((...))`)
        while scan < n:
            ws = re.match(r"\s+", clean[scan:])
            if ws:
                scan += ws.end()
                continue
            qual = re.match(r"\b(?:void|static|inline|__restrict__|extern)\b", clean[scan:])
            if qual:
                scan += qual.end()
                continue
            attr = re.match(r"(?:__launch_bounds__|__attribute__)\s*\(", clean[scan:])
            if attr:
                p = scan + attr.end() - 1
                d = 0
                while p < n:
                    if clean[p] == "(":
                        d += 1
                    elif clean[p] == ")":
                        d -= 1
                        if d == 0:
                            scan = p + 1
                            break
                    p += 1
                continue
            break
        fn_m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", clean[scan : scan + 200])
        if not fn_m:
            continue
        name = fn_m.group(1)
        paren_start = scan + fn_m.end() - 1
        d = 0
        p = paren_start
        while p < n:
            if clean[p] == "(":
                d += 1
            elif clean[p] == ")":
                d -= 1
                if d == 0:
                    p += 1
                    break
            p += 1
        while p < n and clean[p] not in "{;":
            p += 1
        if p < n and clean[p] == "{":
            body = extract_brace_block(clean, p)
            results.append((name, clean[m.start() : p] + body, line_no))
    return results


# =============================================================================
# Independent Mathematical Oracles (Algorithm G coordinates, zero-shortcut truth)
# =============================================================================


def ref_softmax_top8_parity_filter(
    logits: Sequence[float], rank: int, n_used: int = 8
) -> Tuple[List[int], List[float]]:
    """Exact global Top-8 softmax normalization + parity sentinel masking for rank in {0, 1}."""
    assert rank in (0, 1)
    assert len(logits) >= n_used
    mx = max(logits)
    exps = [math.exp(v - mx) for v in logits]
    # Deterministic tie-break: higher value first, smaller expert index on tie.
    order = sorted(range(len(logits)), key=lambda i: (-logits[i], i))
    top_ids = order[:n_used]
    top_e = [exps[i] for i in top_ids]
    denom = max(sum(top_e), 6.103515625e-5)  # kMinWeightSum = 2^-14
    top_w = [e / denom for e in top_e]
    out_ids: List[int] = []
    out_wts: List[float] = []
    for eid, wt in zip(top_ids, top_w):
        if (eid & 1) == rank:
            out_ids.append(eid)
            out_wts.append(wt)
        else:
            out_ids.append(-1)
            out_wts.append(0.0)
    return out_ids, out_wts


def ref_combine_allreduce_gr_write(
    r_in: Sequence[Sequence[float]],
    fo0: Sequence[float],
    fo1: Sequence[float],
    sg: float,
    d0: Sequence[Sequence[float]],
    d1: Sequence[Sequence[float]],
    ids0: Sequence[int],
    ids1: Sequence[int],
    wts0: Sequence[float],
    wts1: Sequence[float],
    inject: Sequence[float],
) -> List[List[float]]:
    """Exact 2-rank Combine + SharedGate + BAR2 AllReduce + GR residual write with 0*NaN skip."""
    n_embd = len(fo0)
    hc = len(inject)
    sig = 1.0 / (1.0 + math.exp(-sg))

    def local_partial(fo, d_slots, ids, wts):
        part = [fo[j] * sig for j in range(n_embd)]
        for k, (eid, wt) in enumerate(zip(ids, wts)):
            if eid < 0:
                # MUST NOT touch d_slots[k][j]! Even if NaN/Inf garbage resides there.
                continue
            dk = d_slots[k]
            for j in range(n_embd):
                part[j] += wt * dk[j]
        return part

    p0 = local_partial(fo0, d0, ids0, wts0)
    p1 = local_partial(fo1, d1, ids1, wts1)
    total = [p0[j] + p1[j] for j in range(n_embd)]
    return [[r_in[h][j] + inject[h] * total[j] for j in range(n_embd)] for h in range(hc)]


def ref_qkv_gate_row_indices(rank: int) -> List[int]:
    """4-segment split of attn_qkv_gate [Q(2048), K(2048), V(4096), Z(4096)] -> 6144 rows/rank."""
    assert rank in (0, 1)
    q = list(range(rank * 1024, (rank + 1) * 1024))
    k = list(range(2048 + rank * 1024, 2048 + (rank + 1) * 1024))
    v = list(range(4096 + rank * 2048, 4096 + (rank + 1) * 2048))
    z = list(range(8192 + rank * 2048, 8192 + (rank + 1) * 2048))
    return q + k + v + z


def ref_conv1d_col_indices(rank: int) -> List[int]:
    """3-segment split of ssm_conv1d [Q(2048), K(2048), V(4096)] -> 4096 channels/rank."""
    assert rank in (0, 1)
    q = list(range(rank * 1024, (rank + 1) * 1024))
    k = list(range(2048 + rank * 1024, 2048 + (rank + 1) * 1024))
    v = list(range(4096 + rank * 2048, 4096 + (rank + 1) * 2048))
    return q + k + v


def ref_beta_alpha_row_indices(rank: int) -> List[int]:
    """2-segment split of ssm_beta_alpha [beta(32), alpha(32)] -> 32 rows/rank (padded to 64)."""
    assert rank in (0, 1)
    b = list(range(rank * 16, (rank + 1) * 16))
    a = list(range(32 + rank * 16, 32 + (rank + 1) * 16))
    return b + a


def ref_lmhead_segmented_global_ids(
    rank: int, n_vocab: int = 248320, draft_vocab: int = 131072
) -> List[int]:
    """Segmented balanced split of output.weight so both full (248,320) & draft (131,072) are 50/50.

    Rank 0: [0 .. draft_half) U [draft_vocab .. draft_vocab + tail_half)
    Rank 1: [draft_half .. draft_vocab) U [draft_vocab + tail_half .. n_vocab)
    For (248320, 131072):
      Rank 0 = [0..65535] U [131072..189695]   (65,536 + 58,624 = 124,160)
      Rank 1 = [65536..131071] U [189696..248319] (65,536 + 58,624 = 124,160)
    """
    assert rank in (0, 1)
    assert draft_vocab % 128 == 0
    assert (n_vocab - draft_vocab) % 128 == 0
    dh = draft_vocab // 2
    th = (n_vocab - draft_vocab) // 2
    if rank == 0:
        return list(range(0, dh)) + list(range(draft_vocab, draft_vocab + th))
    return list(range(dh, draft_vocab)) + list(range(draft_vocab + th, n_vocab))


def ref_lmhead_local_to_global(
    rank: int, local_idx: int, n_vocab: int = 248320, draft_vocab: int = 131072
) -> int:
    dh = draft_vocab // 2
    th = (n_vocab - draft_vocab) // 2
    if local_idx < dh:
        return local_idx if rank == 0 else (dh + local_idx)
    off = local_idx - dh
    return (draft_vocab + off) if rank == 0 else (draft_vocab + th + off)


def ref_merge_argmax_pair(v0: float, id0: int, v1: float, id1: int) -> Tuple[float, int]:
    """Deterministic global argmax merge: higher value wins; on exact tie, SMALLER global id wins."""
    if v1 > v0 or (v1 == v0 and id1 < id0):
        return (v1, id1)
    return (v0, id0)


# =============================================================================
# Source-Contract Auditors (reused by both Live Repo tests AND R6 Meta-QA Mutants!)
# =============================================================================


def audit_r1_env_source(hpp_src: str, hip_src: str) -> List[str]:
    errs: List[str] = []
    if not hpp_src:
        return ["R1_MISSING_HPP: musa_sym_tp2.hpp does not exist"]
    if not hip_src:
        return ["R1_MISSING_HIP: musa_sym_tp2.hip does not exist"]
    clean_hpp = strip_cpp_comments(hpp_src)
    clean_hip = strip_cpp_comments(hip_src)

    if not re.search(r"\bbool\s+sym_tp2_enabled_by_env\s*\(\s*\)\s*noexcept\s*;", clean_hpp):
        errs.append("R1_HPP_DECL_MISSING: missing `bool sym_tp2_enabled_by_env() noexcept;` in musa_sym_tp2.hpp")
    # Non-MUSA fallback must return false
    if not re.search(r"inline\s+bool\s+sym_tp2_enabled_by_env\s*\(\s*\)\s*noexcept\s*\{\s*return\s+false\s*;\s*\}", clean_hpp):
        errs.append("R1_HPP_FALLBACK_MISSING: missing non-MUSA `inline bool sym_tp2_enabled_by_env() noexcept { return false; }`")

    fn = extract_function_def(clean_hip, "sym_tp2_enabled_by_env")
    if not fn:
        errs.append("R1_HIP_DEF_MISSING: missing `sym_tp2_enabled_by_env()` definition in musa_sym_tp2.hip")
        return errs
    if ENV_SYM_TP2 not in fn:
        errs.append(f"R1_ENV_NAME_MISSING: `sym_tp2_enabled_by_env()` does not read `{ENV_SYM_TP2}`")
    if "abort" not in fn:
        errs.append("R1_NOT_FAILCLOSED: `sym_tp2_enabled_by_env()` missing `std::abort()` / `abort()` on invalid values")
    if "stderr" not in fn:
        errs.append("R1_NO_STDERR_DIAG: `sym_tp2_enabled_by_env()` missing stderr diagnostic on invalid values")
    # Reject loose truthy parsing like "true" / "yes" / atoi
    if re.search(r'"true"|"yes"|atoi\s*\(|strtol\s*\(', fn, re.IGNORECASE):
        errs.append("R1_LOOSE_ENV_PARSE: `sym_tp2_enabled_by_env()` must reject loose values (no true/yes/atoi)")
    return errs


def audit_r2_u4_experts_sentinel_guards(u4_src: str) -> List[str]:
    """Every __global__ kernel in imma_u4_experts.hip that loads an expert id from `d_ids[...]`
    and indexes `d_slots_layer[idx]` MUST guard `idx < 0` before the lookup!
    """
    errs: List[str] = []
    for kname, ktext, line_no in iter_global_kernels(u4_src):
        if "d_slots_layer[" not in ktext:
            continue
        if "d_ids[" not in ktext:
            # Prefill kernels indexed by sorted expert table (`e = blockIdx.x`, `eid = ...` from offsets)
            continue
        for m in re.finditer(r"d_slots_layer\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]", ktext):
            idx_var = m.group(1)
            prefix = ktext[: m.start()]
            # Check if idx_var (or an alias initialized directly from d_ids / s_ti / s_eid)
            # is guarded by `< 0` or `>= 0` before this lookup.
            guard_vars = {idx_var}
            # Allow transitive alias e.g. `const int k_eid = ...` or `eid = s_eid;`
            for am in re.finditer(
                rf"\b{re.escape(idx_var)}\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\b", prefix
            ):
                guard_vars.add(am.group(1))
            # Allow epilogue reuse of `ep_eid` / `k_eid` whose source `eid` was already guarded
            if idx_var in ("ep_eid", "k_eid"):
                guard_vars.add("eid")
            # Also check inline-router-only kernels that NEVER assign s_eid/eid from d_ids[]
            # (e.g. an inline-only kernel where d_ids[] is ONLY written `d_ids[...] = ...`).
            reads_d_ids = any(
                not re.match(r"\s*=(?!=)", ktext[dm.end() : dm.end() + 4])
                for dm in re.finditer(r"d_ids\s*\[[^\]]+\]", ktext)
            )
            if not reads_d_ids:
                continue

            guarded = False
            for gv in guard_vars:
                v = re.escape(gv)
                if re.search(
                    rf"(\b{v}\s*<\s*0\b|\b0\s*>\s*{v}\b|\b{v}\s*>=\s*0\b|\b0\s*<=\s*{v}\b|\buint32_t\s*\(\s*{v}\s*\)\s*>=)",
                    prefix,
                ):
                    guarded = True
                    break
            if not guarded:
                local_ln = line_no + ktext[: m.start()].count("\n")
                errs.append(
                    f"R2_UNGUARDED_SLOT_LOOKUP: {kname} (~L{local_ln}) indexes "
                    f"`d_slots_layer[{idx_var}]` without prior `{idx_var} < 0` sentinel guard"
                )
    return errs


def audit_r2_sym_tp2_sentinel_and_nan_safety(hip_src: str) -> List[str]:
    errs: List[str] = []
    if not hip_src:
        return ["R2_MISSING_HIP: musa_sym_tp2.hip does not exist"]
    clean = strip_cpp_comments(hip_src)

    # 1. Parity filter function/kernel must exist and emit -1 & 0.0f for (eid & 1) != rank
    has_parity_fn = bool(
        re.search(r"\bsym_tp2_filter_parity_ids\b|\bmusa_route_top8_parity\b|\bparity_filter\b", clean)
    )
    if not has_parity_fn:
        errs.append("R2_PARITY_FILTER_MISSING: no parity filter entry (`sym_tp2_filter_parity_ids`) in musa_sym_tp2.hip")
    if not re.search(r"&\s*1\b", clean) or not re.search(r"=\s*-\s*1\b", clean):
        errs.append("R2_PARITY_SENTINEL_LOGIC_MISSING: missing `(eid & 1) != rank` -> `-1` sentinel assignment")

    # 2. Both fused combine+AR+write AND prefill moe_sum+AR MUST guard `ids < 0` BEFORE reading `d`/`dx`!
    for label, fn_pat in (
        ("COMBINE_AR_WRITE", r"sym_tp2_moe_combine_allreduce_gr_write"),
        ("PREFILL_SUM_AR", r"sym_tp2_moe_sum_allreduce_f32"),
    ):
        if not re.search(rf"\b{fn_pat}\b", clean):
            errs.append(f"R2_{label}_MISSING: `{fn_pat}` not found in musa_sym_tp2.hip")
            continue
        # Inspect corresponding __global__ kernel(s)
        matched_kernels = [
            (kn, kt)
            for kn, kt, _ in iter_global_kernels(hip_src)
            if (
                ("combine" in kn.lower() and label == "COMBINE_AR_WRITE")
                or ("sum" in kn.lower() and "moe" in kn.lower() and label == "PREFILL_SUM_AR")
            )
        ]
        if not matched_kernels:
            errs.append(f"R2_{label}_KERNEL_MISSING: no __global__ kernel for `{fn_pat}` in musa_sym_tp2.hip")
            continue
        for kn, kt in matched_kernels:
            # Must read ids[...] and check `< 0` / `>= 0` BEFORE indexing `d[` / `dx[` / `d_row`!
            guard_m = re.search(
                r"(if\s*\([^)]*(?:<\s*0|>=\s*0)[^)]*\))", kt
            )
            # Look for expert slot loop (`for (` over k / n_used)
            loop_m = re.search(r"\bfor\s*\([^;]*;[^;]*<\s*(?:n_used|8)\b[^)]*\)\s*\{", kt)
            if not loop_m:
                errs.append(f"R2_{label}_LOOP_MISSING: kernel `{kn}` missing expert slot loop over `n_used`")
                continue
            loop_body = extract_brace_block(kt, loop_m.end() - 1)
            # Inside the expert loop, check `ids` sentinel guard precedes any `d[` / `dx[` / `d_ptr[` load.
            neg_m = re.search(r"<\s*0\b|>=\s*0\b", loop_body)
            d_load_m = re.search(r"\b(?:d|dx|d_buf|d_row|d_ptr)\s*\[", loop_body)
            if not neg_m:
                errs.append(
                    f"R2_{label}_NAN_UNSAFE: kernel `{kn}` expert loop has NO `eid < 0` skip guard (0*NaN hazard!)"
                )
            elif d_load_m and neg_m.start() > d_load_m.start():
                errs.append(
                    f"R2_{label}_NAN_ORDER_BUG: kernel `{kn}` loads `d[...]` BEFORE checking `eid < 0` (0*NaN hazard!)"
                )
            elif not guard_m:
                errs.append(f"R2_{label}_GUARD_MISSING: kernel `{kn}` lacks explicit sentinel branch")
    return errs


def audit_r3_slicing_and_lmhead(seams_src: str, hpp_src: str, hip_src: str) -> List[str]:
    errs: List[str] = []
    if not hpp_src or not hip_src:
        return ["R3_MISSING_SYM_TP2_SRC: musa_sym_tp2.{hpp,hip} missing"]
    clean_seams = strip_cpp_comments(seams_src)
    clean_hip = strip_cpp_comments(hip_src)
    clean_hpp = strip_cpp_comments(hpp_src)

    upload_fn = extract_function_def(clean_seams, "musa_upload_as")
    if not upload_fn:
        return ["R3_UPLOAD_AS_MISSING: cannot locate `musa_upload_as` in seams.cpp"]
    upload_helper = extract_function_def(clean_seams, "musa_upload_as_sym_tp2")
    if upload_helper and "musa_upload_as_sym_tp2" in upload_fn:
        upload_fn = upload_fn + "\n" + upload_helper

    # Must gate slicing on sym_tp2 active engine
    if not re.search(r"sym_tp2", upload_fn):
        errs.append("R3_UPLOAD_NO_SYM_TP2: `musa_upload_as` has no sym_tp2 slicing path")
        return errs

    # 1. 4-segment attn_qkv_gate ([Q, K, V, Z]) — reject naive contiguous half-slice
    if "attn_qkv_gate" not in upload_fn or not re.search(
        r"(attn_qkv_gate[\s\S]{0,1200}?(?:4096|8192|2048|q_half|seg|k_heads|conv_dim))",
        upload_fn,
    ):
        errs.append("R3_QKV_GATE_4SEG_MISSING: `musa_upload_as` missing 4-segment [Q,K,V,Z] split for attn_qkv_gate")

    # Verify helper or inline 4-segment mapping actually computes non-contiguous segments
    # Check both seams.cpp and musa_sym_tp2.{hpp,hip} for segment mapping helpers
    combined = clean_seams + "\n" + clean_hpp + "\n" + clean_hip
    if not re.search(r"ssm_conv1d", upload_fn):
        errs.append("R3_CONV1D_3SEG_MISSING: `musa_upload_as` missing 3-segment [Q,K,V] F32 split for ssm_conv1d")
    if not re.search(r"ssm_beta_alpha|is_beta_alpha", upload_fn):
        errs.append("R3_BETA_ALPHA_2SEG_MISSING: `musa_upload_as` missing 2-segment [beta,alpha] split for ssm_beta_alpha")
    if not re.search(r"ssm_dt|ssm_a", upload_fn):
        errs.append("R3_DT_A_SPLIT_MISSING: `musa_upload_as` missing F32 half-split for ssm_dt / ssm_a")
    if not re.search(r"ssm_out|attn_output|ffn_down_shexp", upload_fn):
        errs.append("R3_COL_SPLIT_MISSING: `musa_upload_as` missing column-split (n_in half) for ssm_out / attn_output / ffn_down_shexp")
    if not re.search(r"col_off|n_in_full|in_full|src_n_in|full_n_in", upload_fn):
        errs.append("R3_COL_DEQUANT_SLICE_MISSING: `musa_upload_as` must dequant full n_in row then slice rank half-columns")

    # 2. Segmented balanced output.weight (65536 + 58624 per rank, NOT contiguous half!)
    # Look for explicit two-segment handling using draft_vocab / draft_half (e.g. 65536 / 131072 / seg0 / dh)
    has_seg_lmhead_upload = bool(
        re.search(r"draft_vocab|draft_half|131072|65536|seg_row|sym_tp2_lmhead_row|lmhead_global_row", combined)
    )
    if not has_seg_lmhead_upload:
        errs.append(
            "R3_LMHEAD_SEGMENTED_UPLOAD_MISSING: missing segmented balanced output.weight mapping "
            "([0..65535]U[131072..189695] vs [65536..131071]U[189696..248319])"
        )

    # 3. Segmented lm_head argmax function & deterministic global-smaller-id tie-break!
    if not re.search(r"\bsym_tp2_lmhead_argmax_segmented\b", clean_hpp) or not re.search(
        r"\bsym_tp2_lmhead_argmax_segmented\b", clean_hip
    ):
        errs.append("R3_LMHEAD_ARGMAX_API_MISSING: `sym_tp2_lmhead_argmax_segmented` missing from musa_sym_tp2.{hpp,hip}")
    else:
        # Check deterministic tie-break: must compare global token ids on `==` tie, never blind `v0 >= v1`!
        lm_region_m = re.search(r"sym_tp2_lmhead_argmax_segmented[\s\S]*", clean_hip)
        lm_region = clean_hip  # search all lmhead merge kernels in musa_sym_tp2.hip
        has_id_tiebreak = bool(
            re.search(
                r"==\s*[A-Za-z0-9_.\->]+\s*&&\s*[A-Za-z0-9_.\->]+\s*<\s*[A-Za-z0-9_.\->]+",
                lm_region,
            )
            or re.search(
                r"\(\s*[A-Za-z0-9_.\->]+\s*==\s*[A-Za-z0-9_.\->]+\s*&&\s*[A-Za-z0-9_.\->]+\s*>\s*[A-Za-z0-9_.\->]+\s*\)",
                lm_region,
            )
        )
        if not has_id_tiebreak:
            errs.append(
                "R3_LMHEAD_TIEBREAK_NON_DETERMINISTIC: `musa_sym_tp2.hip` argmax merge missing "
                "explicit `val == peer_val && global_id < peer_id` tie-break (cross-segment ties break under rank-0 bias!)"
            )
        if not lm_region_m:
            errs.append("R3_LMHEAD_IMPL_EMPTY")
    return errs


def audit_r4_bar2_protocol_and_cleanup(hpp_src: str, hip_src: str, decode_cu_src: str, seams_src: str) -> List[str]:
    errs: List[str] = []
    if not hpp_src or not hip_src:
        return ["R4_MISSING_SYM_TP2_FILES: musa_sym_tp2.{hpp,hip} missing"]
    clean_hpp = strip_cpp_comments(hpp_src)
    clean_hip = strip_cpp_comments(hip_src)
    clean_dec = strip_cpp_comments(decode_cu_src)
    clean_seams = strip_cpp_comments(seams_src)

    # 1. decode.cu inclusion
    if not re.search(r'#\s*include\s*"musa_sym_tp2\.hip"', clean_dec):
        errs.append('R4_DECODE_CU_MISSING_INCLUDE: `features/grouped-moe/src/decode.cu` missing `#include "musa_sym_tp2.hip"`')

    # 2. Required public API symbols in musa_sym_tp2.hpp
    for sym in (
        "sym_tp2_enabled_by_env",
        "sym_tp2_init_runtime",
        "sym_tp2_is_ready",
        "sym_tp2_allreduce_f32_inplace",
        "sym_tp2_moe_combine_allreduce_gr_write",
        "sym_tp2_moe_sum_allreduce_f32",
        "sym_tp2_filter_parity_ids",
        "sym_tp2_lmhead_argmax_segmented",
    ):
        if sym not in clean_hpp:
            errs.append(f"R4_HPP_SYMBOL_MISSING: `{sym}` not declared in musa_sym_tp2.hpp")

    # 3. BAR2 publish/acquire protocol: __threadfence_system(), GPU monotonic seq, clock64() backoff + timeout
    if "__threadfence_system()" not in clean_hip:
        errs.append("R4_NO_THREADFENCE_SYSTEM: musa_sym_tp2.hip missing `__threadfence_system()` for BAR2 posted-write ordering")
    if "clock64()" not in clean_hip:
        errs.append("R4_NO_CLOCK64_BACKOFF: musa_sym_tp2.hip missing `clock64()` backoff spin-wait")
    # GPU-resident monotonic sequence counter (incremented on GPU inside kernel, not host literal round)
    seq_inc_pat = (
        r"(\+\+\s*\(?\s*\*\s*\w*seq\w*\s*\)?"
        r"|\(?\s*\*\s*\w*seq\w*\s*\)?\s*\+=\s*1"
        r"|\b\w*seq\w*\s*\[[^\]]*\]\s*\+=\s*1"
        r"|\+\+\s*\w*seq\w*\s*\["
        r"|\*\s*\w*seq\w*\s*=\s*[^;]*\+\s*1u?"
        r"|\b\w*seq\w*\s*\[[^\]]*\]\s*=\s*[^;]*\+\s*1u?"
        r"|=\s*\(?\s*\*?\s*\w*seq\w*(?:\[[^\]]*\])?\s*\)?\s*\+\s*1u?[\s\S]{0,120}?seq\w*(?:\[[^\]]*\])?\s*=)"
    )
    if not re.search(seq_inc_pat, clean_hip):
        errs.append(
            "R4_NO_GPU_MONOTONIC_SEQ: musa_sym_tp2.hip missing GPU-resident monotonic sequence counter increment "
            "(required for MUSA Graph replayability)"
        )
    # Bounded spin-wait timeout protection (prevents hard GPU hang on fault)
    if not re.search(r"clock64\(\)\s*-\s*[A-Za-z_][A-Za-z0-9_]*\s*\)?\s*(?:>|>=)", clean_hip):
        errs.append("R4_NO_SPIN_TIMEOUT: musa_sym_tp2.hip spin-wait missing bounded `clock64() - t0 > ...` timeout guard")

    # 4. Every __global__ kernel must carry explicit __launch_bounds__ and ZERO atomicAdd/atomicCAS barriers
    kernels = iter_global_kernels(hip_src)
    if len(kernels) < 4:
        errs.append(f"R4_TOO_FEW_KERNELS: expected >= 4 __global__ kernels in musa_sym_tp2.hip, found {len(kernels)}")
    for kname, ktext, line_no in kernels:
        sig = ktext.split("{", 1)[0]
        if "__launch_bounds__" not in sig:
            errs.append(f"R4_MISSING_LAUNCH_BOUNDS: kernel `{kname}` (~L{line_no}) missing explicit `__launch_bounds__`")
        if re.search(r"\b(atomicAdd|atomicCAS|atomicExch|atomicInc|atomicDec)\s*\(", ktext):
            errs.append(f"R4_FORBIDDEN_ATOMIC: kernel `{kname}` (~L{line_no}) uses global atomic (must be atom==0)")

    # 5. Prefill large-chunk support (either >= 512 rows mailbox or chunk loop)
    ar_fn = extract_function_def(clean_hip, "sym_tp2_allreduce_f32_inplace")
    if not ar_fn:
        errs.append("R4_ALLREDUCE_HOST_MISSING: `sym_tp2_allreduce_f32_inplace` definition missing in musa_sym_tp2.hip")
    else:
        if not re.search(r"\bfor\s*\(|\bwhile\s*\(", ar_fn):
            errs.append(
                "R4_ALLREDUCE_NO_PREFILL_CHUNKING: `sym_tp2_allreduce_f32_inplace` should chunk large prefill "
                "rows so arbitrary `rows` never fail mailbox bounds"
            )

    # 6. Mystery-2 zero-leak teardown: atexit + set_terminate + DisablePeerAccess + herd_musa_pre_engine_destroy hook
    if "atexit" not in clean_hip:
        errs.append("R4_MISSING_ATEXIT: musa_sym_tp2.hip missing `std::atexit` cleanup registration")
    if "set_terminate" not in clean_hip:
        errs.append("R4_MISSING_SET_TERMINATE: musa_sym_tp2.hip missing `std::set_terminate` cleanup registration")
    if "cudaDeviceDisablePeerAccess" not in clean_hip and "musaDeviceDisablePeerAccess" not in clean_hip:
        errs.append("R4_MISSING_DISABLE_PEER_ACCESS: musa_sym_tp2.hip cleanup missing DisablePeerAccess")

    destroy_fn = extract_function_def(clean_seams, "herd_musa_pre_engine_destroy")
    if not destroy_fn or not re.search(r"sym_tp2", destroy_fn):
        errs.append(
            "R4_PRE_ENGINE_DESTROY_MISSING_CLEANUP: `seams.cpp::herd_musa_pre_engine_destroy` must release "
            "sym_tp2 engine/runtime resources (Mystery-2 zero VRAM leak)"
        )
    return errs


def audit_r5_seams_orchestration(seams_src: str, hip_src: str = "") -> List[str]:
    errs: List[str] = []
    clean = strip_cpp_comments(seams_src)
    clean_hip = strip_cpp_comments(hip_src) if hip_src else ""

    if not re.search(r'#\s*include\s*"musa_sym_tp2\.hpp"', clean):
        errs.append('R5_SEAMS_MISSING_INCLUDE: seams.cpp missing `#include "musa_sym_tp2.hpp"`')

    # 1. Engine::open + Engine::load hooks (preserve draft + force lo_=0, end_=-1)
    if "_ZN6strata4poly6Engine4openERKNS0_7OptionsE" not in clean:
        errs.append("R5_ENGINE_OPEN_SEAM_MISSING: seams.cpp missing `Engine::open` seam to preserve user `o.draft`")
    if "_ZN6strata4poly6Engine4loadERKNS0_7OptionsE" not in clean:
        errs.append("R5_ENGINE_LOAD_SEAM_MISSING: seams.cpp missing `Engine::load` seam to set `lo_=0; end_=-1;`")
    if not re.search(r"lo_\s*=\s*0\b", clean) or not re.search(r"end_\s*=\s*-\s*1\b", clean):
        errs.append("R5_FULL_LAYER_OVERRIDE_MISSING: seams.cpp must override `e->lo_ = 0` and `e->end_ = -1` under sym_tp2")

    # 2. Exported weak callback `herd_musa_sym_tp2_on_q4_geometry`
    geom_fn = extract_function_def(clean, "herd_musa_sym_tp2_on_q4_geometry")
    if not geom_fn:
        errs.append("R5_Q4_GEOMETRY_CALLBACK_MISSING: missing exported `herd_musa_sym_tp2_on_q4_geometry` in seams.cpp")
    else:
        for field in ("k_heads_", "v_heads_", "d_inner_", "conv_dim_", "n_head_", "n_kv_", "n_ff_shexp_"):
            if field not in geom_fn:
                errs.append(f"R5_GEOMETRY_FIELD_MISSING: `herd_musa_sym_tp2_on_q4_geometry` must halve `{field}`")
        if re.search(r"n_vocab_\s*[/=]", geom_fn):
            errs.append("R5_GEOMETRY_MUST_NOT_HALVE_NVOCAB: `n_vocab_` must stay 248,320 for token_embd validation!")

    # 3. musa_fill_expert_cache 128+128 even/odd reusing 256 slots with outside_bytes_==0
    fill_fn = extract_function_def(clean, "musa_fill_expert_cache")
    if not fill_fn or "sym_tp2" not in fill_fn:
        errs.append("R5_FILL_EXPERTS_NO_SYM_TP2: `musa_fill_expert_cache` missing symmetric even/odd 128+128 path")
    else:
        if not re.search(r"2\s*\*\s*[A-Za-z0-9_]+|&\s*1|%\s*2", fill_fn):
            errs.append("R5_FILL_EXPERTS_NOT_PARITY_INTERLEAVED: `musa_fill_expert_cache` must load even/odd experts per rank")

    # 4. q4_gr_read_after_write_musa: ao_ AllReduce entry
    graw_fn = extract_function_def(clean, "q4_gr_read_after_write_musa")
    if not graw_fn or "sym_tp2_allreduce_f32_inplace" not in graw_fn:
        errs.append("R5_GRAW_NO_ALLREDUCE: `q4_gr_read_after_write_musa` missing `sym_tp2_allreduce_f32_inplace` on `block_out` (`ao_`)")

    # 5. q4_moe_combine_gr_write_seam: fused combine+AR+write & skip defer
    comb_fn = extract_function_def(clean, "q4_moe_combine_gr_write_seam")
    if not comb_fn or "sym_tp2_moe_combine_allreduce_gr_write" not in comb_fn:
        errs.append("R5_COMBINE_NO_FUSED_AR: `q4_moe_combine_gr_write_seam` missing `sym_tp2_moe_combine_allreduce_gr_write`")
    else:
        # Must intercept BEFORE `if (g_allow_defer_moe_combine` so single-GPU defer cannot hijack sym_tp2!
        ar_pos = comb_fn.find("sym_tp2_moe_combine_allreduce_gr_write")
        def_pos = comb_fn.find("g_allow_defer_moe_combine")
        if def_pos != -1 and ar_pos > def_pos:
            errs.append(
                "R5_COMBINE_DEFER_HIJACK: `sym_tp2_moe_combine_allreduce_gr_write` MUST run BEFORE "
                "`g_allow_defer_moe_combine` check!"
            )

    # 6. q4_moe_sum_later allows n_ff_shexp_ == 256 under sym_tp2
    msl_fn = extract_function_def(clean, "q4_moe_sum_later")
    if not msl_fn or "sym_tp2" not in msl_fn or "256" not in msl_fn:
        errs.append("R5_MOE_SUM_LATER_NO_256: `q4_moe_sum_later` must permit `n_ff_shexp_ == 256` when sym_tp2 is active")

    # 7. q4_route_card parity filtering
    rc_fn = extract_function_def(clean, "q4_route_card")
    if not rc_fn or "sym_tp2" not in rc_fn:
        errs.append("R5_ROUTE_CARD_NO_PARITY: `q4_route_card` missing sym_tp2 parity filtering")

    # 8. Prefill moe_rows & musa_moe_host use sym_tp2_moe_sum_allreduce_f32
    mr_fn = extract_function_def(clean, "moe_rows")
    mh_fn = extract_function_def(clean, "musa_moe_host")
    if not mr_fn or "sym_tp2_moe_sum_allreduce_f32" not in mr_fn:
        errs.append("R5_MOE_ROWS_NO_SUM_AR: `moe_rows` missing `sym_tp2_moe_sum_allreduce_f32` for prefill")
    if not mh_fn or "sym_tp2_moe_sum_allreduce_f32" not in mh_fn:
        errs.append("R5_MOE_HOST_NO_SUM_AR: `musa_moe_host` missing `sym_tp2_moe_sum_allreduce_f32`")

    # 9. Concurrent dual-GPU peer worker (deadlock-free prefill) + symmetric dual-graph dispatch
    has_peer_worker_seams = bool(re.search(r"\bSymTp2PeerWorker\b|\bsym_tp2_peer_worker\b", clean))
    has_peer_worker_modular = bool(
        re.search(r"\bsym_tp2_run_parallel_with_gpu1\b", clean)
        and re.search(r"\bSymTp2PeerWorker\b", clean_hip)
    )
    if not (has_peer_worker_seams or has_peer_worker_modular):
        errs.append("R5_PEER_WORKER_MISSING: missing persistent GPU1 `SymTp2PeerWorker` for deadlock-free prefill/cold paths")
    for entry_fn_name in ("musa_sym_pp_eval", "musa_sym_pp_step3", "musa_sym_pp_bgen_step"):
        efn = extract_function_def(clean, entry_fn_name)
        if not efn or "sym_tp2" not in efn:
            errs.append(f"R5_ENTRY_NO_SYM_TP2: `{entry_fn_name}` missing sym_tp2 symmetric dispatch branch")

    return errs


# =============================================================================
# C++ Live Subprocess Witness for R1_ENV_FAILCLOSED
# =============================================================================


def compile_and_probe_env_failclosed(hip_src: str) -> List[str]:
    """Extract `sym_tp2_enabled_by_env()` from live musa_sym_tp2.hip, compile a real host C++17
    binary, and test the full CCT matrix of valid/invalid env strings in fresh child processes.
    """
    clean = strip_cpp_comments(hip_src)
    fn_code = extract_function_def(clean, "sym_tp2_enabled_by_env")
    if not fn_code:
        return ["R1_SUBPROC_EXTRACT_FAIL: could not extract `sym_tp2_enabled_by_env()` from musa_sym_tp2.hip"]

    # Remove any `namespace` qualifiers if defined as `bool sym_tp2_enabled_by_env()`
    harness_cpp = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>

{fn_code}

int main() {{
    const bool on = sym_tp2_enabled_by_env();
    std::printf("%d\\n", on ? 1 : 0);
    return 0;
}}
"""
    errs: List[str] = []
    with tempfile.TemporaryDirectory(prefix="cdm10b_env_") as td:
        src_p = pathlib.Path(td) / "env_probe.cpp"
        exe_p = pathlib.Path(td) / "env_probe"
        src_p.write_text(harness_cpp, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++17", "-O2", str(src_p), "-o", str(exe_p)],
            text=True,
            capture_output=True,
            timeout=30,
        )
        if comp.returncode != 0:
            return [f"R1_SUBPROC_COMPILE_FAIL: g++ failed: {comp.stderr.strip()[:500]}"]

        # Compact table-driven CCT outcome signature: (label, env_val_or_None, expected_kind, expected_out)
        cct_rows = [
            ("unset", None, "ok", "0"),
            ("empty", "", "ok", "0"),
            ("zero", "0", "ok", "0"),
            ("one", "1", "ok", "1"),
            ("bad_two", "2", "abort", ""),
            ("bad_true", "true", "abort", ""),
            ("bad_yes", "yes", "abort", ""),
            ("bad_ten", "10", "abort", ""),
            ("bad_lead_space", " 1", "abort", ""),
            ("bad_trail_space", "0 ", "abort", ""),
            ("bad_leading_zero", "01", "abort", ""),
            ("bad_neg", "-1", "abort", ""),
            ("bad_off", "off", "abort", ""),
        ]
        base_env = {k: v for k, v in os.environ.items() if k != ENV_SYM_TP2}
        for label, val, expect_kind, expect_out in cct_rows:
            run_env = dict(base_env)
            if val is not None:
                run_env[ENV_SYM_TP2] = val
            ran = subprocess.run(
                [str(exe_p)], env=run_env, text=True, capture_output=True, timeout=10
            )
            if expect_kind == "ok":
                if ran.returncode != 0 or ran.stdout.strip() != expect_out:
                    errs.append(
                        f"R1_ENV_VALID_FAIL[{label}={val!r}]: rc={ran.returncode} stdout={ran.stdout!r} "
                        f"stderr={ran.stderr!r} (expected rc=0, stdout={expect_out!r})"
                    )
            else:
                aborted = (ran.returncode == -signal.SIGABRT) or (ran.returncode == 128 + signal.SIGABRT)
                if not aborted:
                    errs.append(
                        f"R1_ENV_INVALID_NO_ABORT[{label}={val!r}]: rc={ran.returncode} stdout={ran.stdout!r} "
                        f"(expected SIGABRT!)"
                    )
                elif ENV_SYM_TP2 not in ran.stderr:
                    errs.append(
                        f"R1_ENV_INVALID_BAD_STDERR[{label}={val!r}]: aborted but stderr={ran.stderr!r} "
                        f"does not name {ENV_SYM_TP2}"
                    )
    return errs


# =============================================================================
# Synthetic Reference Corpus for R6 Meta-QA Single-Fault Mutant Verification
# =============================================================================

SYNTH_HPP = """
#pragma once
#include <cstddef>
#include <cstdint>
namespace herd::grouped_moe {
#if defined(__MUSA_BUILD__)
bool sym_tp2_enabled_by_env() noexcept;
bool sym_tp2_init_runtime() noexcept;
bool sym_tp2_is_ready() noexcept;
void sym_tp2_cleanup_all() noexcept;
bool sym_tp2_allreduce_f32_inplace(int rank, float* buf, int rows, int dim, void* stream) noexcept;
bool sym_tp2_moe_combine_allreduce_gr_write(int rank, float* r, const float* fo, const float* sg,
    const float* d, const float* w, const float* down_scale, const int32_t* ids,
    const float* inject, float* tap_out, int64_t tap_stride,
    int n_embd, int n_used, int hc, int rows, void* stream) noexcept;
bool sym_tp2_moe_sum_allreduce_f32(int rank, const float* dx, const float* wts, const int32_t* ids,
    float* fo, int n_embd, int n_used, int rows, void* stream) noexcept;
bool sym_tp2_filter_parity_ids(int32_t* ids, float* wts, int n_items, int rank, void* stream) noexcept;
bool sym_tp2_lmhead_argmax_segmented(int rank, const void* w_u3, const float* x, int rows,
    int logical_vocab, int draft_vocab, float scale, void* out_likeliest, void* scratch,
    size_t scratch_bytes, void* stream) noexcept;
#else
inline bool sym_tp2_enabled_by_env() noexcept { return false; }
inline bool sym_tp2_is_ready() noexcept { return false; }
#endif
}
"""

SYNTH_HIP = """
#include "musa_sym_tp2.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
namespace herd::grouped_moe {

bool sym_tp2_enabled_by_env() noexcept {
    static const bool on = []() -> bool {
        const char* v = std::getenv("HERD_MUSA_SYM_TP2");
        if (!v || v[0] == '\\0' || (v[0] == '0' && v[1] == '\\0')) return false;
        if (v[0] == '1' && v[1] == '\\0') return true;
        std::fprintf(stderr, "[herd-sym-tp2] invalid HERD_MUSA_SYM_TP2='%s' (expected 0 or 1)\\n", v);
        std::abort();
    }();
    return on;
}

__global__ void __launch_bounds__(256, 4)
sym_tp2_allreduce_f32_kernel(float* buf, float* peer_box, const float* local_box,
                             volatile uint32_t* peer_flag, volatile uint32_t* local_flag,
                             uint32_t* seq_dev, int n_floats) {
    const int tid = threadIdx.x;
    for (int i = tid; i < n_floats; i += blockDim.x) peer_box[i] = buf[i];
    __syncthreads();
    if (tid == 0) {
        const uint32_t s = ++(*seq_dev);
        __threadfence_system();
        *peer_flag = s;
        __threadfence_system();
        const unsigned long long t0 = clock64();
        while (*local_flag < s) {
            if (clock64() - t0 > 500000000ULL) break;
        }
        __threadfence_system();
    }
    __syncthreads();
    for (int i = tid; i < n_floats; i += blockDim.x) buf[i] += local_box[i];
}

__global__ void __launch_bounds__(256, 4)
sym_tp2_filter_parity_ids_kernel(int32_t* ids, float* wts, int n_items, int rank) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_items) {
        const int eid = ids[i];
        if (eid < 0 || (eid & 1) != rank) {
            ids[i] = -1;
            wts[i] = 0.0f;
        }
    }
}

__global__ void __launch_bounds__(256, 4)
sym_tp2_moe_combine_allreduce_gr_write_kernel(float* r, const float* fo, const float* sg,
    const float* d, const float* w, const int32_t* ids, const float* inject,
    float* peer_box, const float* local_box, volatile uint32_t* peer_flag,
    volatile uint32_t* local_flag, uint32_t* seq_dev, int n_embd, int n_used, int hc, int rows) {
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    const float sig = 1.0f / (1.0f + expf(-sg[row]));
    float acc = fo[row * n_embd + tid] * sig;
    for (int k = 0; k < n_used; ++k) {
        const int eid = ids[row * n_used + k];
        if (eid < 0) continue;
        acc += w[row * n_used + k] * d[(row * n_used + k) * n_embd + tid];
    }
    peer_box[row * n_embd + tid] = acc;
    __syncthreads();
    if (tid == 0) {
        const uint32_t s = ++(*seq_dev);
        __threadfence_system();
        *peer_flag = s;
        __threadfence_system();
        const unsigned long long t0 = clock64();
        while (*local_flag < s) { if (clock64() - t0 > 500000000ULL) break; }
        __threadfence_system();
    }
    __syncthreads();
    const float tot = acc + local_box[row * n_embd + tid];
    for (int h = 0; h < hc; ++h) r[(row * hc + h) * n_embd + tid] += inject[row * hc + h] * tot;
}

__global__ void __launch_bounds__(256, 4)
sym_tp2_moe_sum_allreduce_kernel(const float* dx, const float* wts, const int32_t* ids,
    float* fo, float* peer_box, const float* local_box,
    volatile uint32_t* peer_flag, volatile uint32_t* local_flag, uint32_t* seq_dev,
    int n_embd, int n_used, int rows) {
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    float acc = fo[row * n_embd + tid];
    for (int k = 0; k < n_used; ++k) {
        const int eid = ids[row * n_used + k];
        if (eid < 0) continue;
        acc += wts[row * n_used + k] * dx[(row * n_used + k) * n_embd + tid];
    }
    peer_box[row * n_embd + tid] = acc;
    __syncthreads();
    if (tid == 0) {
        const uint32_t s = ++(*seq_dev);
        __threadfence_system();
        *peer_flag = s;
        __threadfence_system();
        const unsigned long long t0 = clock64();
        while (*local_flag < s) { if (clock64() - t0 > 500000000ULL) break; }
        __threadfence_system();
    }
    __syncthreads();
    fo[row * n_embd + tid] = acc + local_box[row * n_embd + tid];
}

__global__ void __launch_bounds__(128, 4)
sym_tp2_lmhead_merge_kernel(const float* local_val, const int32_t* local_gid,
                            const float* peer_val, const int32_t* peer_gid,
                            float* out_val, int32_t* out_gid, int rows) {
    const int r = threadIdx.x;
    if (r < rows) {
        const float v0 = local_val[r], v1 = peer_val[r];
        const int32_t id0 = local_gid[r], id1 = peer_gid[r];
        const bool peer_wins = (v1 > v0) || (v1 == v0 && id1 < id0);
        out_val[r] = peer_wins ? v1 : v0;
        out_gid[r] = peer_wins ? id1 : id0;
    }
}

bool sym_tp2_init_runtime() noexcept {
    std::atexit([]() noexcept { cudaDeviceDisablePeerAccess(1); });
    std::set_terminate([]() noexcept { std::abort(); });
    return true;
}

bool sym_tp2_allreduce_f32_inplace(int rank, float* buf, int rows, int dim, void* stream) noexcept {
    constexpr int kMaxRows = 512;
    for (int off = 0; off < rows; off += kMaxRows) {
        const int m = (rows - off < kMaxRows) ? (rows - off) : kMaxRows;
        (void)rank; (void)buf; (void)dim; (void)stream; (void)m;
    }
    return true;
}

bool sym_tp2_moe_combine_allreduce_gr_write(int rank, float* r, const float* fo, const float* sg,
    const float* d, const float* w, const float* down_scale, const int32_t* ids,
    const float* inject, float* tap_out, int64_t tap_stride,
    int n_embd, int n_used, int hc, int rows, void* stream) noexcept {
    return true;
}

bool sym_tp2_moe_sum_allreduce_f32(int rank, const float* dx, const float* wts, const int32_t* ids,
    float* fo, int n_embd, int n_used, int rows, void* stream) noexcept {
    return true;
}

bool sym_tp2_filter_parity_ids(int32_t* ids, float* wts, int n_items, int rank, void* stream) noexcept {
    return true;
}

bool sym_tp2_lmhead_argmax_segmented(int rank, const void* w_u3, const float* x, int rows,
    int logical_vocab, int draft_vocab, float scale, void* out_likeliest, void* scratch,
    size_t scratch_bytes, void* stream) noexcept {
    const int draft_half = draft_vocab / 2;
    (void)rank; (void)draft_half;
    return true;
}

}
"""

SYNTH_DECODE_CU = """
#include "decode.hip"
#if defined(__MUSA_BUILD__)
#include "imma_repack.hip"
#include "imma_u4_experts.hip"
#include "musa_tp2.hip"
#include "musa_sym_pp.hip"
#include "musa_sym_tp2.hip"
#endif
"""

SYNTH_U4_EXPERTS = """
__global__ void __launch_bounds__(128, 8)
synth_u4_r1_gu(const void* const* d_slots_layer, const int32_t* d_ids) {
    const int a = blockIdx.y;
    const int eid = d_ids[a];
    if (eid < 0) return;
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;
}
__global__ void __launch_bounds__(128, 8)
synth_u4_seid(const void* const* d_slots_layer, const int32_t* d_ids) {
    __shared__ int s_eid;
    if (threadIdx.x == 0) s_eid = d_ids[blockIdx.y];
    __syncthreads();
    if (s_eid < 0) return;
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[s_eid]);
    if (!exp_base) return;
}
"""

SYNTH_SEAMS = """
#include "musa_sym_tp2.hpp"
struct SymTp2PeerWorker { int dev = 1; };

extern "C" void herd_musa_sym_tp2_on_q4_geometry(void* ptr) noexcept {
    auto* e = static_cast<Qwen4*>(ptr);
    if (!e || !gm::sym_tp2_enabled_by_env() || !e->split_) return;
    e->k_heads_ = 8; e->v_heads_ = 16; e->d_inner_ = 2048; e->conv_dim_ = 4096;
    e->n_head_ = 8; e->n_kv_ = 1; e->n_ff_shexp_ = 256;
}

Dev musa_upload_as(Engine* e, const strata::TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out,
                   Engine::Want want, float (*fix)(float)) {
    if (gm::sym_tp2_is_ready()) {
        const int draft_vocab = 131072;
        const int draft_half = 65536;
        const int64_t src_n_in = t->shape[0];
        if (name.find("attn_qkv_gate") != std::string::npos) {
            // 4-segment [Q(2048), K(2048), V(4096), Z(4096)]
            int seg = 4096 + 8192; (void)seg;
        } else if (name.find("ssm_conv1d") != std::string::npos) {
            // 3-segment [Q, K, V]
        } else if (name.find("ssm_beta_alpha") != std::string::npos) {
            // 2-segment [beta, alpha]
        } else if (name.find("ssm_dt") != std::string::npos || name.find("ssm_a") != std::string::npos) {
            // half F32
        } else if (name.find("ssm_out") != std::string::npos || name.find("attn_output") != std::string::npos ||
                   name.find("ffn_down_shexp") != std::string::npos) {
            const int64_t col_off = e->device_ * n_in; (void)col_off; (void)src_n_in;
        } else if (name == "output.weight") {
            (void)draft_vocab; (void)draft_half;
        }
    }
    return {};
}

void musa_fill_expert_cache(Engine* e) {
    if (gm::sym_tp2_is_ready()) {
        const int ei = 2 * 0 + e->device_; (void)ei;
    }
}

void q4_gr_read_after_write_musa(Qwen4* e, const Qwen4::GrWeights& w, float* r_io,
                                 const float* block_out, const float* prev_inj,
                                 float* out_mixed, void* out_xq, float* out_inj, int n) {
    if (gm::sym_tp2_is_ready()) {
        gm::sym_tp2_allreduce_f32_inplace(e->device_, const_cast<float*>(block_out), n, e->n_embd_, e->st_);
    }
}

void q4_moe_combine_gr_write_seam(float* r, const float* fo, const float* sg, const float* d,
                                  const float* w, const float* down_scale, const int32_t* ids,
                                  const float* inject, float* tap_out, int64_t tap_stride,
                                  int n_embd, int n_used, int hc, int rows, void* stream) {
    if (gm::sym_tp2_is_ready()) {
        gm::sym_tp2_moe_combine_allreduce_gr_write(0, r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride, n_embd, n_used, hc, rows, stream);
        return;
    }
    if (g_allow_defer_moe_combine) return;
}

bool q4_moe_sum_later(const Qwen4* e, int n) {
    if (gm::sym_tp2_is_ready() && e->n_ff_shexp_ == 256) return true;
    return false;
}

bool q4_route_card(Qwen4* e, int il, int rows, int32_t* ids, float* weights) {
    if (gm::sym_tp2_is_ready()) {
        gm::sym_tp2_filter_parity_ids(ids, weights, rows * e->n_used_, e->device_, e->st_);
    }
    return true;
}

void moe_rows(Engine* e, Layer& layer, int index, int rows) {
    if (gm::sym_tp2_is_ready()) {
        gm::sym_tp2_moe_sum_allreduce_f32(e->device_, e->dx_, e->d_wts_, e->d_ids_, e->fo_, e->n_embd_, e->n_used_, rows, e->st_);
    }
}

bool musa_moe_host(Engine* e, Layer& layer, int index, int rows, const std::function<void()>* first) {
    if (gm::sym_tp2_is_ready()) {
        gm::sym_tp2_moe_sum_allreduce_f32(e->device_, e->d_, e->d_wts_, e->d_ids_, e->fo_, e->n_embd_, e->n_used_, rows, e->st_);
    }
    return false;
}

void musa_sym_tp2_engine_load(Engine* e, const Options& o) {
    if (gm::sym_tp2_enabled_by_env() && e->split_) {
        e->lo_ = 0;
        e->end_ = -1;
    }
}

void musa_sym_pp_eval(Engine* e0, const int32_t* tokens, int n, bool want_logits) {
    if (gm::sym_tp2_is_ready()) return;
}

void musa_sym_pp_step3(Engine* e0, const int* seqs, const int32_t* tokens, int n) {
    if (gm::sym_tp2_is_ready()) return;
}

bool musa_sym_pp_bgen_step(strata::poly::Engine& e0, void* session,
                           const void* slots_vec, int slot_count,
                           bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    if (gm::sym_tp2_is_ready()) return true;
    return false;
}

extern "C" void herd_musa_pre_engine_destroy(void* engine_ptr) noexcept {
    gm::sym_tp2_cleanup_all();
}

int register_seams() {
    const char* s1 = "_ZN6strata4poly6Engine4openERKNS0_7OptionsE";
    const char* s2 = "_ZN6strata4poly6Engine4loadERKNS0_7OptionsE";
    (void)s1; (void)s2;
    return 0;
}
"""


# =============================================================================
# Unit Test Suite (CCT Table-Driven + Subprocess + Oracle + Meta-QA Mutants)
# =============================================================================


class TestWaveCdm10bSymTp2(unittest.TestCase):
    """Adversarial TDD suite for Wave CDM-10B Symmetric Zero-Host BAR2 TP+EP=2."""

    @staticmethod
    def _read_optional(path: pathlib.Path) -> str:
        return path.read_text(encoding="utf-8") if path.exists() else ""

    # ------------------------------------------------------------------
    # R1: Fail-Closed Env Switch (Source Contract + Live C++ Subprocess)
    # ------------------------------------------------------------------
    def test_r1_live_env_failclosed_source_and_subprocess(self) -> None:
        hpp = self._read_optional(HDR_SYM_TP2)
        hip = self._read_optional(SRC_SYM_TP2)
        errs = audit_r1_env_source(hpp, hip)
        if not errs:
            errs.extend(compile_and_probe_env_failclosed(hip))
        self.assertEqual(errs, [], "R1_ENV_FAILCLOSED failures:\n" + "\n".join(errs))

    # ------------------------------------------------------------------
    # R2: Parity EP=2 Sentinel + 10-Kernel Guard Audit + 0*NaN Immunity
    # ------------------------------------------------------------------
    def test_r2_math_oracle_parity_routing_and_zero_times_nan_cct(self) -> None:
        """Compact CCT table over (distribution x rank x NaN-poisoned non-local slots)."""
        n_exp = 256
        n_embd = 16
        hc = 4

        # Construct adversarial logit distributions
        base_logits = [-5.0 + 0.01 * i for i in range(n_exp)]
        all_even = list(base_logits)
        for k in range(8):
            all_even[2 * k] = 10.0 - 0.1 * k
        all_odd = list(base_logits)
        for k in range(8):
            all_odd[2 * k + 1] = 10.0 - 0.1 * k
        balanced = list(base_logits)
        for k in range(4):
            balanced[2 * k] = 9.5 - 0.2 * k
            balanced[2 * k + 1] = 9.4 - 0.2 * k
        tied = [-10.0] * n_exp
        for idx in (3, 4, 10, 11, 20, 21, 30, 31, 40, 41):
            tied[idx] = 1.25  # exact ties across even & odd!
        extreme_neg = [-1000.0 - float(i) for i in range(n_exp)]
        extreme_neg[0] = -1000.0
        extreme_neg[1] = -1000.0

        cases = [
            ("balanced_4_4", balanced, (4, 4)),
            ("all_even_8_0_deg", all_even, (8, 0)),
            ("all_odd_0_8_deg", all_odd, (0, 8)),
            ("exact_ties", tied, (4, 4)),
            ("extreme_neg_underflow", extreme_neg, (4, 4)),
        ]
        for label, logits, expected_counts in cases:
            ids0, wts0 = ref_softmax_top8_parity_filter(logits, rank=0)
            ids1, wts1 = ref_softmax_top8_parity_filter(logits, rank=1)
            c0 = sum(1 for x in ids0 if x >= 0)
            c1 = sum(1 for x in ids1 if x >= 0)
            self.assertEqual((c0, c1), expected_counts, f"{label}: local count mismatch")
            self.assertEqual(c0 + c1, 8, f"{label}: partition must cover all 8 slots")

            # Strict disjoint partition + weight sum == 1.0 (0-ULP global normalization)
            total_w = 0.0
            for k in range(8):
                self.assertNotEqual(ids0[k] >= 0, ids1[k] >= 0, f"{label} slot {k}: overlap/drop")
                if ids0[k] < 0:
                    self.assertEqual(ids0[k], -1)
                    self.assertEqual(wts0[k], 0.0)
                else:
                    self.assertEqual(ids0[k] & 1, 0)
                    total_w += wts0[k]
                if ids1[k] < 0:
                    self.assertEqual(ids1[k], -1)
                    self.assertEqual(wts1[k], 0.0)
                else:
                    self.assertEqual(ids1[k] & 1, 1)
                    total_w += wts1[k]
            self.assertAlmostEqual(total_w, 1.0, places=6, msg=f"{label}: global weight sum drifted")

            # 0*NaN adversarial poison: fill EVERY non-local slot's d[k] with NaN/+Inf/-Inf!
            nan = float("nan")
            inf = float("inf")
            d0 = []
            d1 = []
            d_single = []
            for k in range(8):
                real_vec = [0.125 * (k + 1) - 0.03 * j for j in range(n_embd)]
                d_single.append(real_vec)
                poison = [nan if (j % 3 == 0) else (inf if j % 3 == 1 else -inf) for j in range(n_embd)]
                d0.append(real_vec if ids0[k] >= 0 else poison)
                d1.append(real_vec if ids1[k] >= 0 else poison)

            fo0 = [0.2 * (j + 1) for j in range(n_embd)]
            fo1 = [-0.05 * (j + 2) for j in range(n_embd)]
            sg = 0.37
            inject = [0.5, -0.25, 0.75, 0.125]
            r_in = [[float(h * 10 + j) * 0.01 for j in range(n_embd)] for h in range(hc)]

            got = ref_combine_allreduce_gr_write(r_in, fo0, fo1, sg, d0, d1, ids0, ids1, wts0, wts1, inject)
            # Single-GPU exact reference (fo = fo0 + fo1, all 8 slots active)
            sig = 1.0 / (1.0 + math.exp(-sg))
            for h in range(hc):
                for j in range(n_embd):
                    self.assertTrue(math.isfinite(got[h][j]), f"{label}: NaN/Inf leaked into r[{h}][{j}]!")
                    ref_tot = (fo0[j] + fo1[j]) * sig
                    for k in range(8):
                        wk = wts0[k] if ids0[k] >= 0 else wts1[k]
                        ref_tot += wk * d_single[k][j]
                    expected = r_in[h][j] + inject[h] * ref_tot
                    self.assertAlmostEqual(got[h][j], expected, places=10, msg=f"{label}: parity mismatch")

    def test_r2_live_u4_experts_all_sentinel_guards_and_nan_safety(self) -> None:
        u4_src = self._read_optional(SRC_U4_EXPERTS)
        hip_src = self._read_optional(SRC_SYM_TP2)
        errs = audit_r2_u4_experts_sentinel_guards(u4_src)
        errs.extend(audit_r2_sym_tp2_sentinel_and_nan_safety(hip_src))
        self.assertEqual(errs, [], "R2_SENTINEL_AND_NO_NAN failures:\n" + "\n".join(errs))

    # ------------------------------------------------------------------
    # R3: Weight Slicing Mathematical Oracle + Segmented Balanced lm_head
    # ------------------------------------------------------------------
    def test_r3_math_oracle_slicing_and_segmented_lmhead_tiebreak(self) -> None:
        # 1. 4-segment attn_qkv_gate [2048, 12288]
        r0_qkv = ref_qkv_gate_row_indices(0)
        r1_qkv = ref_qkv_gate_row_indices(1)
        self.assertEqual((len(r0_qkv), len(r1_qkv)), (6144, 6144))
        self.assertEqual(set(r0_qkv) | set(r1_qkv), set(range(12288)))
        self.assertEqual(set(r0_qkv) & set(r1_qkv), set())
        # Must NOT equal naive contiguous half-split!
        self.assertNotEqual(r0_qkv, list(range(0, 6144)))
        # Exact segment boundaries inside rank 0: Q0=[0..1023], K0=[2048..3071], V0=[4096..6143], Z0=[8192..10239]
        self.assertEqual((r0_qkv[0], r0_qkv[1023], r0_qkv[1024], r0_qkv[2047]), (0, 1023, 2048, 3071))
        self.assertEqual((r0_qkv[2048], r0_qkv[4095], r0_qkv[4096], r0_qkv[6143]), (4096, 6143, 8192, 10239))

        # 2. 3-segment ssm_conv1d [4, 8192]
        r0_c = ref_conv1d_col_indices(0)
        r1_c = ref_conv1d_col_indices(1)
        self.assertEqual((len(r0_c), len(r1_c)), (4096, 4096))
        self.assertEqual(set(r0_c) | set(r1_c), set(range(8192)))
        self.assertEqual(set(r0_c) & set(r1_c), set())
        self.assertEqual(r0_c, r0_qkv[:4096])  # Exact alignment with Q/K/V of attn_qkv_gate!

        # 3. 2-segment ssm_beta_alpha [2048, 64]
        r0_ba = ref_beta_alpha_row_indices(0)
        r1_ba = ref_beta_alpha_row_indices(1)
        self.assertEqual(r0_ba, list(range(0, 16)) + list(range(32, 48)))
        self.assertEqual(r1_ba, list(range(16, 32)) + list(range(48, 64)))

        # 4. Column-parallel linearity identity for ssm_out/attn_output/ffn_down_shexp
        for n_in_full in (4096, 512):
            half = n_in_full // 2
            x = [((i * 17) % 23 - 11) * 0.05 for i in range(n_in_full)]
            w = [((i * 13) % 19 - 9) * 0.04 for i in range(n_in_full)]
            full_dot = sum(a * b for a, b in zip(w, x))
            p0 = sum(a * b for a, b in zip(w[:half], x[:half]))
            p1 = sum(a * b for a, b in zip(w[half:], x[half:]))
            self.assertAlmostEqual(p0 + p1, full_dot, places=10)

        # 5. Segmented balanced output.weight (248,320 vocab, 131,072 draft)
        g0 = ref_lmhead_segmented_global_ids(0, 248320, 131072)
        g1 = ref_lmhead_segmented_global_ids(1, 248320, 131072)
        self.assertEqual((len(g0), len(g1)), (124160, 124160))
        self.assertEqual(len(g0) % 64, 0)
        self.assertEqual(len(g1) % 64, 0)
        self.assertEqual(set(g0) | set(g1), set(range(248320)))
        self.assertEqual(set(g0) & set(g1), set())
        # Draft 131,072 balance MUST be exact 50/50 (65,536 on each GPU)
        draft_r0 = [t for t in g0 if t < 131072]
        draft_r1 = [t for t in g1 if t < 131072]
        self.assertEqual((len(draft_r0), len(draft_r1)), (65536, 65536))
        self.assertEqual(draft_r0, list(range(0, 65536)))
        self.assertEqual(draft_r1, list(range(65536, 131072)))
        # Inverse local->global mapping bijective across every boundary
        for idx in (0, 1, 65535, 65536, 124159):
            self.assertEqual(ref_lmhead_local_to_global(0, idx), g0[idx])
            self.assertEqual(ref_lmhead_local_to_global(1, idx), g1[idx])

        # 6. Adversarial cross-segment tie-break CCT table!
        # Counterexample to naive `v0 >= v1 ? r0 : r1`: Rank 0 upper segment id=131072 ties
        # Rank 1 draft segment id=65541 -> global smaller id 65541 MUST win!
        tie_table = [
            ("r0_strictly_higher", 3.5, 131072, 3.4, 65541, (3.5, 131072)),
            ("r1_strictly_higher", 3.4, 10, 3.5, 200000, (3.5, 200000)),
            ("tie_r0_draft_beats_r1_draft", 2.0, 42, 2.0, 65536, (2.0, 42)),
            ("tie_r1_draft_beats_r0_tail", 2.0, 131072, 2.0, 65541, (2.0, 65541)),
            ("tie_r0_tail_beats_r1_tail", -1.5, 131072, -1.5, 189696, (-1.5, 131072)),
            ("tie_neg_zero", -0.0, 189695, 0.0, 65537, (0.0, 65537)),
        ]
        for label, v0, id0, v1, id1, want in tie_table:
            got = ref_merge_argmax_pair(v0, id0, v1, id1)
            self.assertEqual(got, want, f"tie_table[{label}] mismatch")

    def test_r3_live_slicing_and_lmhead_contract(self) -> None:
        seams = self._read_optional(SRC_SEAMS)
        hpp = self._read_optional(HDR_SYM_TP2)
        hip = self._read_optional(SRC_SYM_TP2)
        errs = audit_r3_slicing_and_lmhead(seams, hpp, hip)
        self.assertEqual(errs, [], "R3_WEIGHT_SLICING_LMHEAD failures:\n" + "\n".join(errs))

    # ------------------------------------------------------------------
    # R4: BAR2 P2P Protocol, Monotonic Seq, Kernel Hygiene, Zero-Leak
    # ------------------------------------------------------------------
    def test_r4_live_bar2_protocol_and_cleanup(self) -> None:
        hpp = self._read_optional(HDR_SYM_TP2)
        hip = self._read_optional(SRC_SYM_TP2)
        dec = self._read_optional(SRC_DECODE_CU)
        seams = self._read_optional(SRC_SEAMS)
        errs = audit_r4_bar2_protocol_and_cleanup(hpp, hip, dec, seams)
        self.assertEqual(errs, [], "R4_BAR2_PROTOCOL_CLEANUP failures:\n" + "\n".join(errs))

    # ------------------------------------------------------------------
    # R5: Dual-GPU Orchestration & Default-OFF Zero Regression
    # ------------------------------------------------------------------
    def test_r5_live_seams_orchestration(self) -> None:
        seams = self._read_optional(SRC_SEAMS)
        hip = self._read_optional(SRC_SYM_TP2)
        errs = audit_r5_seams_orchestration(seams, hip)
        self.assertEqual(errs, [], "R5_SEAMS_ORCHESTRATION failures:\n" + "\n".join(errs))

    # ------------------------------------------------------------------
    # R6: Meta-QA Self-Audit — 12 Single-Fault Adversarial Mutants
    # ------------------------------------------------------------------
    def test_r6_meta_qa_12_single_fault_mutants(self) -> None:
        """Prove clean synthetic reference passes ALL auditors (0 FP) and all 12 single-fault
        mutants are deterministically KILLED by their exact target auditor.
        """
        # 0. Clean synthetic baseline MUST have 0 errors across every auditor + subprocess check!
        self.assertEqual(audit_r1_env_source(SYNTH_HPP, SYNTH_HIP), [])
        self.assertEqual(compile_and_probe_env_failclosed(SYNTH_HIP), [])
        self.assertEqual(audit_r2_u4_experts_sentinel_guards(SYNTH_U4_EXPERTS), [])
        self.assertEqual(audit_r2_sym_tp2_sentinel_and_nan_safety(SYNTH_HIP), [])
        self.assertEqual(audit_r3_slicing_and_lmhead(SYNTH_SEAMS, SYNTH_HPP, SYNTH_HIP), [])
        self.assertEqual(
            audit_r4_bar2_protocol_and_cleanup(SYNTH_HPP, SYNTH_HIP, SYNTH_DECODE_CU, SYNTH_SEAMS), []
        )
        self.assertEqual(audit_r5_seams_orchestration(SYNTH_SEAMS), [])

        @dataclass(frozen=True)
        class Mutant:
            name: str
            req: str
            run: Callable[[], List[str]]
            expect_substr: str

        def m01_env_loose() -> List[str]:
            bad = SYNTH_HIP.replace(
                "if (v[0] == '1' && v[1] == '\\0') return true;",
                "if (v[0] == '1' || std::strcmp(v, \"true\") == 0) return true;",
            )
            return audit_r1_env_source(SYNTH_HPP, bad) + compile_and_probe_env_failclosed(bad)

        def m02_env_default_on() -> List[str]:
            bad = SYNTH_HIP.replace(
                "if (!v || v[0] == '\\0' || (v[0] == '0' && v[1] == '\\0')) return false;",
                "if (!v || v[0] == '\\0') return true;\n        if (v[0] == '0' && v[1] == '\\0') return false;",
            )
            return compile_and_probe_env_failclosed(bad)

        def m03_drop_eid_guard() -> List[str]:
            bad = SYNTH_U4_EXPERTS.replace("if (s_eid < 0) return;", "")
            return audit_r2_u4_experts_sentinel_guards(bad)

        def m04_combine_nan_unsafe() -> List[str]:
            bad = SYNTH_HIP.replace("if (eid < 0) continue;", "/* skipped guard: 0*NaN bug */", 1)
            return audit_r2_sym_tp2_sentinel_and_nan_safety(bad)

        def m05_contiguous_qkv_slice() -> List[str]:
            bad = SYNTH_SEAMS.replace(
                'if (name.find("attn_qkv_gate") != std::string::npos) {\n'
                '            // 4-segment [Q(2048), K(2048), V(4096), Z(4096)]\n'
                '            int seg = 4096 + 8192; (void)seg;\n'
                '        }',
                "if (false) {}",
            )
            return audit_r3_slicing_and_lmhead(bad, SYNTH_HPP, SYNTH_HIP)

        def m06_unbalanced_lmhead() -> List[str]:
            bad_s = SYNTH_SEAMS.replace("draft_vocab", "vocab_only").replace("draft_half", "half_only").replace("131072", "0").replace("65536", "0")
            bad_h = SYNTH_HIP.replace("draft_vocab", "vocab_only").replace("draft_half", "half_only")
            bad_p = SYNTH_HPP.replace("draft_vocab", "vocab_only")
            return audit_r3_slicing_and_lmhead(bad_s, bad_p, bad_h)

        def m07_tiebreak_rank0_bias() -> List[str]:
            bad = SYNTH_HIP.replace(
                "const bool peer_wins = (v1 > v0) || (v1 == v0 && id1 < id0);",
                "const bool peer_wins = (v1 > v0);",
            )
            return audit_r3_slicing_and_lmhead(SYNTH_SEAMS, SYNTH_HPP, bad)

        def m08_drop_threadfence_sys() -> List[str]:
            bad = SYNTH_HIP.replace("__threadfence_system();", "__threadfence();")
            return audit_r4_bar2_protocol_and_cleanup(SYNTH_HPP, bad, SYNTH_DECODE_CU, SYNTH_SEAMS)

        def m09_drop_gpu_monotonic_seq() -> List[str]:
            bad = SYNTH_HIP.replace("const uint32_t s = ++(*seq_dev);", "const uint32_t s = 1u;")
            return audit_r4_bar2_protocol_and_cleanup(SYNTH_HPP, bad, SYNTH_DECODE_CU, SYNTH_SEAMS)

        def m10_drop_pre_destroy_cleanup() -> List[str]:
            bad = SYNTH_SEAMS.replace("gm::sym_tp2_cleanup_all();", "")
            return audit_r4_bar2_protocol_and_cleanup(SYNTH_HPP, SYNTH_HIP, SYNTH_DECODE_CU, bad)

        def m11_drop_launch_bounds() -> List[str]:
            bad = SYNTH_HIP.replace("__launch_bounds__(128, 4)", "", 1)
            return audit_r4_bar2_protocol_and_cleanup(SYNTH_HPP, bad, SYNTH_DECODE_CU, SYNTH_SEAMS)

        def m12_combine_defer_hijack() -> List[str]:
            bad = SYNTH_SEAMS.replace(
                "    if (gm::sym_tp2_is_ready()) {\n"
                "        gm::sym_tp2_moe_combine_allreduce_gr_write(0, r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride, n_embd, n_used, hc, rows, stream);\n"
                "        return;\n"
                "    }\n"
                "    if (g_allow_defer_moe_combine) return;",
                "    if (g_allow_defer_moe_combine) return;\n"
                "    if (gm::sym_tp2_is_ready()) {\n"
                "        gm::sym_tp2_moe_combine_allreduce_gr_write(0, r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride, n_embd, n_used, hc, rows, stream);\n"
                "        return;\n"
                "    }",
            )
            return audit_r5_seams_orchestration(bad)

        mutants = (
            Mutant("M01_ENV_LOOSE_ACCEPT", "R1", m01_env_loose, "R1_"),
            Mutant("M02_ENV_DEFAULT_ON", "R1", m02_env_default_on, "R1_ENV_VALID_FAIL[unset=None]"),
            Mutant("M03_DROP_EID_NEG_GUARD", "R2", m03_drop_eid_guard, "R2_UNGUARDED_SLOT_LOOKUP"),
            Mutant("M04_COMBINE_NAN_UNSAFE", "R2", m04_combine_nan_unsafe, "R2_COMBINE_AR_WRITE_NAN_UNSAFE"),
            Mutant("M05_CONTIGUOUS_QKV_SLICE", "R3", m05_contiguous_qkv_slice, "R3_QKV_GATE_4SEG_MISSING"),
            Mutant("M06_UNBALANCED_LMHEAD_SPLIT", "R3", m06_unbalanced_lmhead, "R3_LMHEAD_SEGMENTED_UPLOAD_MISSING"),
            Mutant("M07_TIEBREAK_RANK0_BIAS", "R3", m07_tiebreak_rank0_bias, "R3_LMHEAD_TIEBREAK_NON_DETERMINISTIC"),
            Mutant("M08_MISSING_THREADFENCE_SYS", "R4", m08_drop_threadfence_sys, "R4_NO_THREADFENCE_SYSTEM"),
            Mutant("M09_HOST_LITERAL_SEQ", "R4", m09_drop_gpu_monotonic_seq, "R4_NO_GPU_MONOTONIC_SEQ"),
            Mutant("M10_MISSING_PRE_DESTROY_CLEANUP", "R4", m10_drop_pre_destroy_cleanup, "R4_PRE_ENGINE_DESTROY_MISSING_CLEANUP"),
            Mutant("M11_KERNEL_MISSING_LAUNCH_BOUNDS", "R4", m11_drop_launch_bounds, "R4_MISSING_LAUNCH_BOUNDS"),
            Mutant("M12_COMBINE_DEFER_HIJACK", "R5", m12_combine_defer_hijack, "R5_COMBINE_DEFER_HIJACK"),
        )
        for m in mutants:
            got = m.run()
            self.assertTrue(
                any(m.expect_substr in e for e in got),
                f"Mutant {m.name} ({m.req}) ESCAPED! expected {m.expect_substr!r}, got={got!r}",
            )



    def test_r7_live_gdn_modulo_gr_sigmoid_and_n256_quant_regressions(self) -> None:
        """Permanent regression locks for the 3 silent numerical bugs caught on S80 hardware:
        (A) GDN V->K modulo pairing hk = h % k_heads (map_gdn_v_head, NOT contiguous rank*vh+lh);
        (B) GR residual write gate gw = 2.0f * sigmoid(inj[h] / hc) (NOT raw inj[h]);
        (C) quantize_x_u4_perrow_tiled_kernel supporting n_in=256 (total_v4 = n_in >> 2, NOT v4_cnt = per >> 2 == 0).
        """
        seams = strip_cpp_comments(self._read_optional(SRC_SEAMS))
        hip = strip_cpp_comments(self._read_optional(SRC_SYM_TP2))
        u4 = strip_cpp_comments(self._read_optional(SRC_U4_EXPERTS))

        def audit_gdn_modulo(src: str) -> List[str]:
            errs: List[str] = []
            # Require map_gdn_v_head using (lh / kh) * orig_k + rank * kh + (lh % kh) in BOTH non-IMMA and IMMA slicing paths
            hits = re.findall(
                r"auto\s+map_gdn_v_head\s*=.*?\(lh\s*/\s*kh\)\s*\*\s*orig_k\s*\+\s*int64_t\(rank\)\s*\*\s*kh\s*\+\s*\(lh\s*%\s*kh\)",
                src,
                re.S,
            )
            if len(hits) < 2:
                errs.append(f"R7A_GDN_MODULO_MISSING: expected >=2 map_gdn_v_head modulo slicers, found {len(hits)}")
            # Verify mathematical bijection for Qwen4 (orig_k=16, orig_v=32, kh=8, vh=16)
            orig_k, orig_v, kh, vh = 16, 32, 8, 16
            seen_v = set()
            for rank in (0, 1):
                for lh in range(vh):
                    gv = (lh // kh) * orig_k + rank * kh + (lh % kh)
                    gk = rank * kh + (lh % kh)
                    if gv % orig_k != gk:
                        errs.append(f"R7A_GDN_MODULO_MATH: rank={rank} lh={lh} gv={gv} mod {orig_k} != gk={gk}")
                    seen_v.add(gv)
            if seen_v != set(range(orig_v)):
                errs.append(f"R7A_GDN_MODULO_NON_BIJECTION: covered {len(seen_v)}/{orig_v}")
            return errs

        def audit_gr_sigmoid_gate(src: str) -> List[str]:
            errs: List[str] = []
            # Every kernel that applies inject to r_io must use 2.0f / (1.0f + [__]expf(-inj[h] * inv_hc))
            for fn in (
                "sym_tp2_ar_gr_write_vec4_kernel",
                "sym_tp2_moe_combine_ar_gr_write_1cta_kernel",
                "sym_tp2_gr_write_from_buf_kernel",
            ):
                m = re.search(rf"__global__\s+void\b[\s\S]{{0,120}}\b{fn}\s*\(", src)
                if not m:
                    errs.append(f"R7B_MISSING_FN: {fn}")
                    continue
                brace = src.find("{", m.end())
                if brace < 0:
                    errs.append(f"R7B_MISSING_BODY: {fn}")
                    continue
                depth, pos = 0, brace
                while pos < len(src):
                    ch = src[pos]
                    if ch == "{": depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            pos += 1
                            break
                    pos += 1
                body = src[brace:pos]
                if not re.search(r"2\.0f\s*/\s*\(\s*1\.0f\s*\+\s*(?:__)?expf\s*\(\s*-\s*inj\[h\]\s*\*\s*inv_hc\s*\)\s*\)", body):
                    errs.append(f"R7B_RAW_INJECT_BUG: {fn} missing exact 2.0f * sigmoid(inj[h] / hc) gate")
            return errs

        def audit_n256_quant_safe(src: str) -> List[str]:
            errs: List[str] = []
            m = re.search(r"quantize_x_u4_perrow_tiled_kernel\s*\(", src)
            if not m:
                return ["R7C_MISSING_QUANT_KERNEL"]
            body = src[m.start():m.start() + 2600]
            if re.search(r"\bv4_cnt\s*=\s*per\s*>>\s*2\b", body):
                errs.append("R7C_N256_ZERO_LOOP_BUG: v4_cnt = per >> 2 yields 0 iterations when n_in=256")
            if not re.search(r"const\s+int\s+total_v4\s*=\s*n_in\s*>>\s*2\s*;\s*[\s\S]*?for\s*\(\s*int\s+v\s*=\s*tid\s*;\s*v\s*<\s*total_v4\s*;\s*v\s*\+=\s*128\s*\)", body):
                errs.append("R7C_N256_STRIDED_V4_MISSING: quantize_x_u4_perrow_tiled_kernel must loop v = tid; v < (n_in >> 2); v += 128")
            return errs

        # 1) Live repo MUST pass all 3 locks cleanly
        self.assertEqual(audit_gdn_modulo(seams), [])
        self.assertEqual(audit_gr_sigmoid_gate(hip), [])
        self.assertEqual(audit_n256_quant_safe(u4), [])

        # 2) Single-fault mutants replicating the exact 3 S80 hardware bugs MUST be killed
        m13_bad_seams = re.sub(
            r"\(lh\s*/\s*kh\)\s*\*\s*orig_k\s*\+\s*int64_t\(rank\)\s*\*\s*kh\s*\+\s*\(lh\s*%\s*kh\)",
            "int64_t(rank) * vh + lh",
            seams,
        )
        self.assertTrue(any("R7A_" in e for e in audit_gdn_modulo(m13_bad_seams)), "M13 GDN contiguous mutant escaped!")

        m14_bad_hip = re.sub(
            r"2\.0f\s*/\s*\(\s*1\.0f\s*\+\s*(?:__)?expf\s*\(\s*-\s*inj\[h\]\s*\*\s*inv_hc\s*\)\s*\)",
            "inj[h]",
            hip,
            count=1,
        )
        self.assertTrue(any("R7B_" in e for e in audit_gr_sigmoid_gate(m14_bad_hip)), "M14 raw inject mutant escaped!")

        m15_bad_u4 = u4.replace(
            "const int total_v4 = n_in >> 2;",
            "const int v4_cnt = per >> 2; const int total_v4 = v4_cnt;",
            1,
        )
        self.assertTrue(any("R7C_" in e for e in audit_n256_quant_safe(m15_bad_u4)), "M15 n_in=256 zero-loop mutant escaped!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
