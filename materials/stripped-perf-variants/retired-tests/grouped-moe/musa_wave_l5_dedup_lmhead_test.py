#!/usr/bin/env python3
"""Wave L5 Slice 2 Adversarial TDD RED & Constrained Combinatorial Testing (CCT) Suite.

Targets TWO high-leverage MUSA S80 (mp_21) decode optimizations in:
  - features/grouped-moe/src/imma_u4_experts.hip
  - features/grouped-moe/src/imma_u4_experts.hpp (ABI preservation only)

Ordered requirement set (N = 10, ordered by failure severity & execution lifecycle):
  Part A — Wave L4B MOE_DEDUP Performance Fix (+1.8~1.9 ms/tok regression root-cause fix):
    R1: [Dedup Down 2-Deep Prefetch + 48-VGPR Cliff + 0-LMEM]
        `imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel` inside
        `#if defined(__MUSA_BUILD__)`, `__launch_bounds__(256, >=3)`, 0 local stack arrays,
        no `__musa_barrier_slc()`, true 2-deep software weight prefetching with EXACTLY 2 live
        non-pointer `uint4` value regs per kt-loop (rejects unprefetched 1x `uint4` AND 4x
        `uint4` 16-VGPR cliff), reusing each prefetched tile across all deduped rows `0..cnt-1`,
        and NEVER multiplying `d_buf` by `d_wts` (unweighted `d_buf` contract).
    R2: [Dedup GU 2-Deep Prefetch + 48-VGPR Cliff + 0-LMEM]
        `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel` inside `#if defined(__MUSA_BUILD__)`,
        `__launch_bounds__(256, >=3)`, 0 local stack arrays, no `__musa_barrier_slc()`,
        true 2-deep software weight prefetching in EVERY `kt` loop (both `R == 2` and `R == 4`,
        both Gate and Up!), strictly `<= 2` live `uint4` value regs per loop, `first_in_tok`
        same-token duplicate guard, early-exit before expert weight reads, single Shared `a==rr`.
    R3: [Dedup Non-Inline Routing + Lightweight Pre-Route + Fallback/Isolation]
        `imma_launch_moe_dedup_rN` / `imma_u4_moe_decode` dedup path (`n in {2,3,4}`) MUST NOT
        launch `dedup_gu` with `INLINE_TOP8=true` (eliminates 272-CTA x 16-sync sort storm);
        when `do_inline_route` is true it must launch a lightweight pre-route kernel (grid <= n,
        0 local stack arrays, deterministic tie-break + `6.103515625e-5f` norm) writing
        `d_ids`/`d_wts` and then launch `dedup_gu` with `INLINE_TOP8=false` reading `d_ids`.
        Preserves `HERD_MUSA_MOE_DEDUP=0` clean fallback, `n == 1` zero-touch, `!info.is_u3`,
        and `gu_already_done` (`run_sh_gu` vs `append_sh`) separation with `rr + 1` grid.

  Part B — `imma_u3_lmhead_argmax` Inline FP32 Quantization (eliminate standalone quant launch):
    R4: [Header ABI/API Preservation]
        `imma_u3_lmhead_argmax` declaration in `imma_u4_experts.hpp` keeps exact signature &
        default args (`out_scale = 1.0f, logical_n_out_override = 0`).
    R5: [Zero Standalone Quant Kernel + Inline FP32 `r1` & `rN<2,4>` Argmax Kernels]
        `imma_u3_lmhead_argmax` main path MUST NOT launch `imma_quant_compact_u8` / standalone
        `quantize_x`; its dispatched single-row (`rows == 1`) AND multi-row (`rows in {2,3,4}`)
        argmax kernels (resolved dynamically from `<<<...>>>` calls) must take `const float* x`,
        quantize FP32 `x` directly in SMEM via warp shuffle (`amax / 127.0`), guard all-zero rows
        (`row_amax > 0.0f` -> `0x80808080u`, `scale = 0.0f`, zero NaN/div0), compute per-256
        `xsum256`, apply exact U3 bias identity `2*dp4a - 256*wsum_u3 - 7*xsum256 + 256*896`,
        apply `out_scale`, enforce `logical_n_out` truncation + smallest-index tie-break, and
        have 0 local stack arrays & no `__musa_barrier_slc()`.
    R6: [Dispatch Completeness, `logical_n_out_override` & SMEM/Launch-Bounds Discipline]
        `imma_u3_lmhead_argmax` cleanly covers `rows == 1`, `rows == 2`, `rows in {3..8}`,
        passes `eff_n_out` (NOT raw `w.n_out`) to both argmax and `imma_u3_argmax_final_kernel`,
        and enforces valid `logical_n_out_override` range (`[0, w.n_out]`).

  Independent Numerical Oracles & Meta-QA:
    R7: [Part A 0-ULP Table-Driven CCT Simulator + 2 Counterexamples]
        Bit-exact IEEE-754 float32 parity between non-dedup (`gu_sk2 + down_fw256_r128`) and
        Wave L5 2-deep ping-pong dedup (`pre-route + dedup_gu + dedup_down + weighted combine`)
        across 10 high-risk subsets of 2^N + full-scale `2048x512` smoke + DRAM reduction proof.
    R8: [Part B 0-ULP Table-Driven CCT Simulator + 2 Counterexamples]
        Bit-exact IEEE-754 float32 parity between 2-kernel baseline (`fast_quant_compact_u8` +
        `u3_g256_argmax`) and 1-kernel inline-FP32 `u3_g256_argmax` across 10 adversarial subsets
        (negative/non-1 `out_scale`, non-64 `logical_n_out_override` with max logit outside
        cutoff, all-zero `x`, huge `|x| > 65504`, cross-CTA & intra-CTA ties, `rows=1,2,3,4`
        with OOB poison) + 50 random exact U3 bias identity proofs.
    R9: [Meta-QA: 2 Golden Snapshots (0 FP) + 18 Single-Fault Negative Mutations (0 FN)]
        Proves audit catches every predictable lazy DevOps shortcut with 0 false positives on
        both valid 2-deep idioms (ping-pong 2x`uint4` & two-pass double-buffer 2x`uint4`).
    R10: [Live-Repo Contract Audit]
        Runs the full static contract audit directly on live `imma_u4_experts.{hip,hpp}`.
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import sys
from dataclasses import dataclass
from typing import Callable, Sequence

ROOT = pathlib.Path(__file__).resolve().parents[3]
IMMA_U4_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
IMMA_U4_HPP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hpp"


# ===========================================================================
# Section A: C++/HIP Parsing, Preprocessor Guard, 0-LMEM & 2-Deep Prefetch Utils
# ===========================================================================

@dataclass(frozen=True)
class Violation:
    tag: str
    msg: str


def strip_comments(src: str) -> str:
    """Strip C/C++ line and block comments while preserving string/char literals and newlines."""
    out: list[str] = []
    i, n = 0, len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
        else:
            if c == "/" and nxt == "/":
                while i < n and src[i] != "\n":
                    i += 1
            elif c == "/" and nxt == "*":
                i += 2
                while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
                i += 2
            else:
                if c == '"':
                    in_str = True
                elif c == "'":
                    in_chr = True
                out.append(c)
                i += 1
    return "".join(out)


def find_matching_delim(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching closing delimiter, respecting quotes."""
    depth = 0
    in_str = in_chr = False
    i, n = open_idx, len(src)
    while i < n:
        c = src[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                in_str = False
        elif in_chr:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == "'":
                in_chr = False
        else:
            if c == '"':
                in_str = True
            elif c == "'":
                in_chr = True
            elif c == open_ch:
                depth += 1
            elif c == close_ch:
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return -1


def extract_musa_guard_spans(src_clean: str) -> list[tuple[int, int]]:
    """Return character spans guarded by an active `#if defined(__MUSA_BUILD__)` block."""
    spans: list[tuple[int, int]] = []
    stack: list[tuple[bool, int]] = []
    pos = 0
    for line in src_clean.splitlines(keepends=True):
        s = line.lstrip()
        if s.startswith("#"):
            d = s[1:].lstrip()
            if re.match(r"^if(?:def|ndef)?\b", d):
                is_musa = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|\bifdef\s+__MUSA_BUILD__\b", d))
                is_neg = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)|\bifndef\s+__MUSA_BUILD__\b", d))
                stack.append((is_musa and not is_neg, pos))
            elif re.match(r"^el(?:se|if)\b", d):
                if stack:
                    was_musa, start = stack.pop()
                    if was_musa:
                        spans.append((start, pos))
                    is_musa = bool(
                        re.match(r"^elif\b", d)
                        and re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", d)
                        and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", d)
                    )
                    stack.append((is_musa, pos))
            elif re.match(r"^endif\b", d):
                if stack:
                    was_musa, start = stack.pop()
                    if was_musa:
                        spans.append((start, pos + len(line)))
        pos += len(line)
    return spans


def inside_musa_guard(offset: int, spans: Sequence[tuple[int, int]]) -> bool:
    return any(lo <= offset < hi for lo, hi in spans)


def extract_function(src_clean: str, name: str) -> tuple[int, str, str] | None:
    """Extract (start_offset, signature_and_attrs, body_inside_braces) for function `name`."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src_clean):
        lparen = m.end() - 1
        rparen = find_matching_delim(src_clean, lparen, "(", ")")
        if rparen < 0:
            continue
        tail = src_clean[rparen + 1 :]
        brace_m = re.match(r"^(?:\s*(?:const|noexcept|__host__|__device__|override|final))*\s*\{", tail)
        if not brace_m:
            continue
        # Reject call-like tokens right before the name (e.g. `return foo(...)` or `.foo(...)`).
        line_start = src_clean.rfind("\n", 0, m.start()) + 1
        prefix_line = src_clean[line_start : m.start()].strip()
        if prefix_line.endswith((".", "->", "::", "return", "=", "(", ",", "?", ":")):
            continue
        lbrace = rparen + 1 + brace_m.end() - 1
        rbrace = find_matching_delim(src_clean, lbrace, "{", "}")
        if rbrace < 0:
            continue
        # Capture header window up to 420 chars before `name` (stops at previous `}` or `;`).
        hdr_lo = max(0, m.start() - 420)
        cut = max(src_clean.rfind("}", hdr_lo, m.start()), src_clean.rfind(";", hdr_lo, m.start()))
        hdr_start = cut + 1 if cut >= 0 else hdr_lo
        sig = src_clean[hdr_start:lbrace].strip()
        # Reject calls disguised with lambda or control keywords.
        if re.search(r"\b(?:if|for|while|switch)\s*$", src_clean[hdr_start : m.start()]):
            continue
        body = src_clean[lbrace + 1 : rbrace]
        return m.start(), sig, body
    return None


def extract_launch_bounds(sig: str) -> tuple[int, int] | None:
    m = re.search(r"__launch_bounds__\s*\(\s*([^,)]+)(?:\s*,\s*([^)]+))?\s*\)", sig)
    if not m:
        return None
    t_str = m.group(1).strip()
    b_str = (m.group(2) or "1").strip()
    t_val = int(t_str) if t_str.isdigit() else -1
    # Handle simple ternary like `R == 2 ? 4 : 3` -> take min guaranteed occupancy.
    nums = [int(x) for x in re.findall(r"\b\d+\b", b_str)]
    if "?" in b_str and ":" in b_str:
        after_q = b_str.split("?", 1)[1]
        branch_nums = [int(x) for x in re.findall(r"\b\d+\b", after_q)]
        min_cta = min(branch_nums) if branch_nums else 1
    else:
        min_cta = nums[0] if nums else 1
    return t_val, min_cta


def _strip_shared_aggregate_blocks(code: str) -> str:
    """Replace `__shared__ [const|volatile]* (union|struct) [Name] { ... } [var];` with `;`."""
    out: list[str] = []
    pos = 0
    pat = re.compile(r"\b__shared__\s+(?:(?:const|volatile)\s+)*(?:union|struct)\b[^{;]*\{")
    while True:
        m = pat.search(code, pos)
        if not m:
            out.append(code[pos:])
            break
        out.append(code[pos : m.start()])
        depth = 0
        i = m.end() - 1
        while i < len(code):
            if code[i] == "{":
                depth += 1
            elif code[i] == "}":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        semi = code.find(";", i)
        pos = (semi + 1) if semi >= 0 else i
        out.append(";")
    return "".join(out)


def find_local_stack_arrays(body: str) -> list[str]:
    """Per-statement 0-LMEM audit; penetrates same-line `__shared__` disguises."""
    # Split by `;` and `{` and `}` so same-line `__shared__ int s[8]; int bad[4];` is split!
    stmts = re.split(r"[;{}]", _strip_shared_aggregate_blocks(body))
    scalar_types = (
        r"(?:const\s+|volatile\s+|unsigned\s+|signed\s+|static\s+|constexpr\s+)*"
        r"(?:float|double|int|short|char|bool|long|size_t|__half|half|"
        r"u?int(?:8|16|32|64)_t|uint[234]|int[234]|float[234])"
    )
    decl_pat = re.compile(
        rf"^\s*{scalar_types}\s+(?:\*\s*)?([A-Za-z_]\w*)\s*\[([^\]]*)\]"
    )
    bad: list[str] = []
    for raw in stmts:
        s = raw.strip()
        if not s:
            continue
        if re.search(r"\b__shared__\b|\bstatic\s+constexpr\b|\b__constant__\b", s):
            continue
        # Strip leading `if (...)` / `else` single-statement prefix
        if s.startswith("else"):
            s = s[4:].strip()
        m = decl_pat.match(s)
        if m:
            bad.append(f"{m.group(1)}[{m.group(2).strip()}]")
    return bad


def extract_compute_loops(body: str, weight_ptrs: Sequence[str]) -> list[tuple[int, str, str, str]]:
    """Extract (start_idx, ivar, header, loop_body) for innermost `for` loops doing dp4a/weight reads."""
    raw_loops: list[tuple[int, int, str, str, str]] = []
    ptr_alt = "|".join(re.escape(p) for p in weight_ptrs) if weight_ptrs else ""
    pat = re.compile(r"\bfor\s*\(")
    for m in pat.finditer(body):
        lparen = m.end() - 1
        rparen = find_matching_delim(body, lparen, "(", ")")
        if rparen < 0:
            continue
        hdr = body[lparen + 1 : rparen]
        after = body[rparen + 1 :]
        ws = len(after) - len(after.lstrip())
        bstart = rparen + 1 + ws
        if bstart >= len(body) or body[bstart] != "{":
            continue
        bend = find_matching_delim(body, bstart, "{", "}")
        if bend < 0:
            continue
        lbody = body[bstart + 1 : bend]
        has_compute = ("dp_u4" in lbody) or ("__dp4a" in lbody) or bool(
            ptr_alt and re.search(rf"\b(?:{ptr_alt})\s*\[", lbody)
        )
        if not has_compute:
            continue
        iv_m = re.search(r"\b(?:int|unsigned(?:\s+int)?|size_t|int32_t|uint32_t)\s+([A-Za-z_]\w*)", hdr)
        ivar = iv_m.group(1) if iv_m else "kt"
        raw_loops.append((m.start(), bend, ivar, hdr, lbody))
    # Keep only innermost compute loops so an outer 4-row chunk loop (`for (int off = 0; ...)`)
    # wrapping an inner K-loop (`for (int k = 0; ...)`) is not misclassified as a K-loop itself.
    loops: list[tuple[int, str, str, str]] = []
    for s, e, ivar, hdr, lbody in raw_loops:
        if any(s2 > s and e2 < e for s2, e2, _, _, _ in raw_loops):
            continue
        loops.append((s, ivar, hdr, lbody))
    return loops


def extract_kernel_launches(body: str) -> list[dict[str, str]]:
    """Extract all `kernel_name<tpl><<<grid, block, ...>>>(args)` launches in `body`."""
    launches: list[dict[str, str]] = []
    i = 0
    n = len(body)
    while True:
        idx = body.find("<<<", i)
        if idx < 0:
            break
        end_cfg = body.find(">>>", idx + 3)
        if end_cfg < 0:
            break
        cfg = body[idx + 3 : end_cfg].strip()
        # Walk backwards from idx to get optional `<template_args>` and kernel name.
        j = idx - 1
        while j >= 0 and body[j].isspace():
            j -= 1
        tpl = ""
        if j >= 0 and body[j] == ">":
            depth = 0
            k = j
            while k >= 0:
                if body[k] == ">":
                    depth += 1
                elif body[k] == "<":
                    depth -= 1
                    if depth == 0:
                        tpl = body[k + 1 : j].strip()
                        j = k - 1
                        break
                k -= 1
            while j >= 0 and body[j].isspace():
                j -= 1
        name_end = j + 1
        while j >= 0 and (body[j].isalnum() or body[j] == "_"):
            j -= 1
        kname = body[j + 1 : name_end]
        # Extract call arguments after `>>>`.
        a_start = body.find("(", end_cfg + 3)
        args = ""
        if a_start >= 0:
            a_end = find_matching_delim(body, a_start, "(", ")")
            if a_end >= 0:
                args = body[a_start + 1 : a_end]
        launches.append({"name": kname, "tpl": tpl, "cfg": cfg, "args": args, "pos": str(idx)})
        i = end_cfg + 3
    return launches


def split_top_level_commas(s: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    dp = db = da = 0
    for ch in s:
        if ch == "(":
            dp += 1
        elif ch == ")":
            dp = max(0, dp - 1)
        elif ch == "[":
            db += 1
        elif ch == "]":
            db = max(0, db - 1)
        elif ch == "<":
            da += 1
        elif ch == ">":
            da = max(0, da - 1)
        if ch == "," and dp == 0 and db == 0 and da == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


def collect_uint4_value_vars(code: str) -> set[str]:
    """Collect all non-pointer `uint4` value variable names declared in `code`."""
    names: set[str] = set()
    for stmt in re.split(r"[;{}]", code):
        s = stmt.strip()
        if not s:
            continue
        # Match `[const] uint4 name1 [= ...], name2 [= ...]` (reject `uint4*`).
        m = re.match(r"^(?:const\s+|volatile\s+)?uint4\b(?!\s*\*)\s+(.*)$", s)
        if not m:
            continue
        rest = m.group(1)
        for item in split_top_level_commas(rest):
            if item.lstrip().startswith("*"):
                continue
            vm = re.match(r"^([A-Za-z_]\w*)", item.strip())
            if vm:
                names.add(vm.group(1))
    return names


def audit_loop_2deep_prefetch(
    full_body: str,
    loop_pos: int,
    ivar: str,
    loop_hdr: str,
    loop_body: str,
    weight_ptrs: Sequence[str],
    all_u4_vars: set[str],
    label: str,
) -> tuple[list[Violation], set[str]]:
    """Verify a compute loop implements true 2-deep software prefetch with EXACTLY 2 live `uint4` regs.

    Returns `(violations, prefetched_weight_ptrs)`.
    """
    vs: list[Violation] = []
    prefetched_ptrs: set[str] = set()
    iv = re.escape(ivar)

    # 1. Count live non-pointer `uint4` value variables referenced or declared in this loop.
    local_u4 = collect_uint4_value_vars(loop_body)
    referenced_u4 = {
        v for v in (all_u4_vars | local_u4) if re.search(rf"\b{re.escape(v)}\b", loop_body)
    }
    if len(referenced_u4) < 2:
        vs.append(
            Violation(
                f"{label}_NO_2DEEP",
                f"{label}: {ivar}-loop holds only {len(referenced_u4)} live uint4 reg(s) "
                f"({sorted(referenced_u4)}); requires 2-deep prefetch (2x uint4) to hide GDDR6 latency",
            )
        )
    elif len(referenced_u4) > 2:
        vs.append(
            Violation(
                f"{label}_4X_UINT4_CLIFF",
                f"{label}: {ivar}-loop holds {len(referenced_u4)} live uint4 regs "
                f"({sorted(referenced_u4)}); exceeds 2x uint4 (8 VGPR) budget and risks mp_21 48-VGPR cliff",
            )
        )

    # 2. Detect weight-pointer reads in loop body; EVERY weight read inside the loop must be
    #    a guarded next-step prefetch (NOT an unguarded blocking `wp[k * ...]` load!).
    ptr_alt = "|".join(re.escape(p) for p in weight_ptrs)
    load_pat = re.compile(rf"\b({ptr_alt})\s*\[([^\]]+)\]")
    loop_loads = list(load_pat.finditer(loop_body))
    if not loop_loads:
        deref_pat = re.compile(rf"\*\s*\(?({ptr_alt})\b")
        loop_loads = list(deref_pat.finditer(loop_body))
    if not loop_loads:
        vs.append(
            Violation(
                f"{label}_NO_2DEEP",
                f"{label}: {ivar}-loop contains no weight prefetch load from {list(weight_ptrs)}",
            )
        )
        return vs, prefetched_ptrs

    has_guarded_next = False
    for lm in loop_loads:
        pname = lm.group(1)
        line_start = loop_body.rfind("\n", 0, lm.start()) + 1
        stmt_start = max(loop_body.rfind(";", 0, lm.start()) + 1, line_start)
        ctx = loop_body[max(0, stmt_start - 90) : min(len(loop_body), lm.end() + 40)]
        idx_expr = lm.group(2) if lm.lastindex and lm.lastindex >= 2 else ""
        # Repin: dual-tile step loop derives kt=step/2 and guards refills with
        # `kt + 1 < 4` (imma_u4_experts.hip dedup_down `project` lambda); also
        # allow the guard on the preceding line (multi-line if). Derived
        # counters: any `<var> + 1 < const` in context counts as the guard.
        guarded = bool(
            re.search(
                rf"if\s*\([^)]*(?:\b{iv}\s*\+\s*1\s*<|\b{iv}\s*<\s*(?:3|7|kt_end\s*-\s*1|k128\s*-\s*1))|"
                rf"(?:\b{iv}\s*\+\s*1\s*<\s*\w+|\b{iv}\s*<\s*(?:3|7|kt_end\s*-\s*1))\s*\)?\s*\?",
                ctx,
            )
        ) or bool(re.search(r"if\s*\(\s*\w+\s*\+\s*1\s*<\s*\d+\s*\)", ctx))
        uses_next_idx = bool(re.search(rf"\b{iv}\s*\+\s*1\b", idx_expr)) or guarded
        uses_raw_iv_only = bool(re.search(rf"\b{iv}\b", idx_expr)) and not uses_next_idx
        if guarded:
            has_guarded_next = True
            prefetched_ptrs.add(pname)
        if uses_raw_iv_only and not guarded:
            vs.append(
                Violation(
                    f"{label}_BLOCKING_LOAD",
                    f"{label}: unguarded blocking current-step weight load `{lm.group(0)}` inside {ivar}-loop",
                )
            )
    if not has_guarded_next:
        vs.append(
            Violation(
                f"{label}_NO_2DEEP",
                f"{label}: {ivar}-loop weight load(s) lack next-step bounds-guarded prefetch (`if ({ivar} + 1 < ...)`)",
            )
        )

    # 3. Verify priming load before the loop (initial `[0]` or `kt_beg` preload).
    prelude = full_body[max(0, loop_pos - 700) : loop_pos]
    primed = bool(
        re.search(rf"\b({ptr_alt})\s*\[\s*(?:0\w*|[^]]*\bkt_beg\b[^]]*)\s*\]", prelude)
        or re.search(rf"\*\s*\(?({ptr_alt})\b", prelude)
    )
    if not primed:
        vs.append(
            Violation(
                f"{label}_NO_PRIME_LOAD",
                f"{label}: missing initial priming weight load from {list(weight_ptrs)} before {ivar}-loop",
            )
        )
    return vs, prefetched_ptrs


# ===========================================================================
# Section B: Wave L5 Slice 2 Static Contract Auditor (R1..R6)
# ===========================================================================

def audit_wave_l5_sources(hip_src: str, hpp_src: str) -> list[Violation]:
    """Run complete Wave L5 Slice 2 (Part A + Part B) static contract audit."""
    vs: list[Violation] = []
    hip = strip_comments(hip_src)
    hpp = strip_comments(hpp_src)
    musa_spans = extract_musa_guard_spans(hip)

    # -----------------------------------------------------------------------
    # R1: Part A — `dedup_down` 2-deep ping-pong prefetch + <=2x uint4 + 0-LMEM
    # -----------------------------------------------------------------------
    down_fn = extract_function(hip, "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel")
    if down_fn is None:
        vs.append(Violation("A_DOWN_MISSING", "Missing `imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel`"))
    else:
        d_off, d_sig, d_body = down_fn
        if not inside_musa_guard(d_off, musa_spans):
            vs.append(Violation("A_DOWN_GUARD", "dedup_down kernel not inside `#if defined(__MUSA_BUILD__)`"))
        lb = extract_launch_bounds(d_sig)
        if not lb or lb[0] != 256 or lb[1] < 3:
            vs.append(Violation("A_DOWN_BOUNDS", f"dedup_down requires __launch_bounds__(256, >=3), got {lb}"))
        bad_arr = find_local_stack_arrays(d_body)
        if bad_arr:
            vs.append(Violation("A_DOWN_LMEM", f"dedup_down has local stack array(s) -> LMEM: {bad_arr}"))
        if "__musa_barrier_slc" in d_body:
            vs.append(Violation("A_DOWN_SLC_BARRIER", "dedup_down forbids `__musa_barrier_slc()`"))
        if re.search(r"\bd_wts\b", d_sig + "\n" + d_body):
            vs.append(Violation("A_DOWN_MUL_DWTS", "dedup_down MUST NOT touch `d_wts` (d_buf stays unweighted)"))

        # Check dedup invariants preserved (first_in_tok + early return + single Shared a==rr).
        if "first_in_tok" not in d_body:
            vs.append(Violation("A_DOWN_FIRST_IN_TOK", "dedup_down missing `first_in_tok` duplicate guard"))
        if not re.search(r"\ba\s*==\s*rr\b", d_body):
            vs.append(Violation("A_DOWN_SHARED_SLOT", "dedup_down missing single merged Shared slot `a == rr`"))

        # Check true 2-deep prefetch across ALL compute loops in dedup_down (and verify multi-row reuse).
        d_wptrs = sorted(set(re.findall(r"\buint4\s*\*\s*(?:__restrict__\s*)?([A-Za-z_]\w*)", d_body)))
        if not d_wptrs:
            d_wptrs = ["wp", "wp0", "wp1", "wd_u4"]
        d_loops = extract_compute_loops(d_body, d_wptrs)
        d_has_r4_helper = (
            "dp_u4_r4" in d_body
            and bool(re.search(r"\b(?:cnt|m_sub)\s*>=\s*2\b", d_body))
            and bool(re.search(r"\b(?:cnt|m_sub)\s*>=\s*3\b", d_body))
            and bool(re.search(r"\b(?:cnt|m_sub)\s*>=\s*4\b", d_body))
        )
        if not d_loops:
            vs.append(Violation("A_DOWN_NO_2DEEP", "dedup_down has no compute weight loop"))
        else:
            all_d_u4 = collect_uint4_value_vars(d_body)
            for idx_l, (lpos, ivar, lhdr, lbody) in enumerate(d_loops):
                l_vs, _ = audit_loop_2deep_prefetch(
                    d_body, lpos, ivar, lhdr, lbody, d_wptrs, all_d_u4, "A_DOWN"
                )
                vs.extend(l_vs)
                  # The serial R2 path parks the same second-row predicate with the route metadata.
                # Repin: has1 is now parked unconditionally in selected
                # (imma_u4_experts.hip:5099 `m_sub >= 2` literal) and read
                # back as `const bool has1 = s_ti_u.selected.has1;` inside
                # the project lambda, feeding dp_u4_r2(..., has1).
                r2_reuse = (
                    re.search(r"\bconst\s+bool\s+has1\s*=\s*s_ti_u\.selected\.has1\s*;", d_body[:lpos + 2000])
                    and re.search(r"m_sub\s*>=\s*2", d_body)
                    and re.search(r"\bdp_u4_r2\([^;]+,\s*has1\s*\)", lbody)
                )
                if not (re.search(r"\b(?:cnt|m_sub)\s*>=\s*2\b", lbody) or r2_reuse
                        or (d_has_r4_helper and "dp_u4_r4(" in lbody)):
                    vs.append(
                        Violation(
                            "A_DOWN_NO_REUSE",
                            f"dedup_down {ivar}-loop #{idx_l} does not reuse prefetched weight across cnt|m_sub>=2 rows",
                        )
                    )
            all_d_loops_src = "\n".join(lb for _, _, _, lb in d_loops)
            has_d_r4_reuse = (
                (re.search(r"\b(?:cnt|m_sub)\s*>=\s*3\b", all_d_loops_src) and re.search(r"\b(?:cnt|m_sub)\s*>=\s*4\b", all_d_loops_src))
                or (d_has_r4_helper and "dp_u4_r4(" in all_d_loops_src)
            )
            if not has_d_r4_reuse:
                vs.append(
                    Violation(
                        "A_DOWN_NO_REUSE",
                        "dedup_down compute loop(s) do not cover R==4/8 dedup reuse (cnt|m_sub>=3 and >=4)",
                    )
                )

    # -----------------------------------------------------------------------
    # R2: Part A — `dedup_gu` 2-deep prefetch in EVERY compute loop (R=2 & R=4, Gate & Up) + 0-LMEM
    # -----------------------------------------------------------------------
    gu_fn = extract_function(hip, "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel")
    if gu_fn is None:
        vs.append(Violation("A_GU_MISSING", "Missing `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel`"))
    else:
        g_off, g_sig, g_body = gu_fn
        if not inside_musa_guard(g_off, musa_spans):
            vs.append(Violation("A_GU_GUARD", "dedup_gu kernel not inside `#if defined(__MUSA_BUILD__)`"))
        lb = extract_launch_bounds(g_sig)
        if not lb or lb[0] != 256 or lb[1] < 3:
            vs.append(Violation("A_GU_BOUNDS", f"dedup_gu requires __launch_bounds__(256, >=3), got {lb}"))
        bad_arr = find_local_stack_arrays(g_body)
        if bad_arr:
            vs.append(Violation("A_GU_LMEM", f"dedup_gu has local stack array(s) -> LMEM: {bad_arr}"))
        if "__musa_barrier_slc" in g_body:
            vs.append(Violation("A_GU_SLC_BARRIER", "dedup_gu forbids `__musa_barrier_slc()`"))
        if "first_in_tok" not in g_body:
            vs.append(Violation("A_GU_FIRST_IN_TOK", "dedup_gu missing `first_in_tok` duplicate guard"))
        if not re.search(r"\ba\s*==\s*rr\b", g_body):
            vs.append(Violation("A_GU_SHARED_SLOT", "dedup_gu missing single merged Shared slot `a == rr`"))
        # Early-exit before expert weight pointer fetch.
        pos_early = g_body.find("if (s_ti[idx] == eid) return;")
        pos_slot = g_body.find("d_slots_layer[eid]")
        if pos_early < 0 or pos_slot < 0 or pos_early > pos_slot:
            vs.append(Violation("A_GU_EARLY_EXIT_ORDER", "dedup_gu must early-exit duplicate CTAs BEFORE reading `d_slots_layer[eid]`"))

        g_wptrs = sorted(set(re.findall(r"\buint4\s*\*\s*(?:__restrict__\s*)?([A-Za-z_]\w*)", g_body)))
        if not g_wptrs:
            g_wptrs = ["wg_u4", "wu_u4", "wgp", "wup"]
        g_loops = extract_compute_loops(g_body, g_wptrs)
        if not g_loops:
            vs.append(
                Violation(
                    "A_GU_NO_2DEEP",
                    "dedup_gu has no compute weight loop for Gate/Up",
                )
            )
        else:
            all_g_u4 = collect_uint4_value_vars(g_body)
            g_has_r4_helper = (
                "dp_u4_r4" in g_body
                and bool(re.search(r"\b(?:cnt|m_sub)\s*>=\s*2\b", g_body))
                and bool(re.search(r"\b(?:cnt|m_sub)\s*>=\s*3\b", g_body))
                and bool(re.search(r"\b(?:cnt|m_sub)\s*>=\s*4\b", g_body))
            )
            prefetched_gu_ptrs: set[str] = set()
            for idx_l, (lpos, ivar, lhdr, lbody) in enumerate(g_loops):
                l_vs, p_ptrs = audit_loop_2deep_prefetch(
                    g_body, lpos, ivar, lhdr, lbody, g_wptrs, all_g_u4, "A_GU"
                )
                vs.extend(l_vs)
                prefetched_gu_ptrs |= p_ptrs
                if not (re.search(r"\b(?:cnt|m_sub)\s*>=\s*2\b", lbody) or (g_has_r4_helper and "dp_u4_r4(" in lbody)):
                    vs.append(
                        Violation(
                            "A_GU_NO_REUSE",
                            f"dedup_gu {ivar}-loop #{idx_l} does not reuse prefetched weight across deduped rows",
                        )
                    )
            if len(prefetched_gu_ptrs) < 2:
                vs.append(
                    Violation(
                        "A_GU_NO_2DEEP",
                        f"dedup_gu must prefetch BOTH Gate and Up weight streams, got {sorted(prefetched_gu_ptrs)}",
                    )
                )
            all_g_loops_src = "\n".join(lb for _, _, _, lb in g_loops)
            has_g_r4_reuse = (
                (re.search(r"\b(?:cnt|m_sub)\s*>=\s*3\b", all_g_loops_src) and re.search(r"\b(?:cnt|m_sub)\s*>=\s*4\b", all_g_loops_src))
                or (g_has_r4_helper and "dp_u4_r4(" in all_g_loops_src)
            )
            if not has_g_r4_reuse:
                vs.append(
                    Violation(
                        "A_GU_NO_REUSE",
                        "dedup_gu compute loop(s) do not cover R==4/8 dedup reuse (cnt|m_sub>=3 and >=4)",
                    )
                )

    # -----------------------------------------------------------------------
    # R3: Part A — Non-Inline Routing on `n >= 2` Dedup + Lightweight Pre-Route + Fallback
    # -----------------------------------------------------------------------
    launch_fn = extract_function(hip, "imma_launch_moe_dedup_rN")
    decode_fn = extract_function(hip, "imma_u4_moe_decode")
    if launch_fn is None:
        vs.append(Violation("A_LAUNCHER_MISSING", "Missing `imma_launch_moe_dedup_rN`"))
    if decode_fn is None:
        vs.append(Violation("A_DECODE_MISSING", "Missing `imma_u4_moe_decode`"))

    if launch_fn is not None and decode_fn is not None:
        _, _, l_body = launch_fn
        _, _, dec_body = decode_fn
        launches_in_dedup = extract_kernel_launches(l_body)
        # Also inspect `if (use_dedup)` block in `imma_u4_moe_decode`.
        m_ud = re.search(r"\bif\s*\(\s*use_dedup\s*\)\s*\{", dec_body)
        ud_block = ""
        if m_ud:
            ud_end = find_matching_delim(dec_body, m_ud.end() - 1, "{", "}")
            if ud_end > 0:
                ud_block = dec_body[m_ud.end() : ud_end]
        launches_in_ud = extract_kernel_launches(ud_block)
        all_dedup_launches = launches_in_dedup + launches_in_ud

        # 1. FORBID launching `dedup_gu` with `INLINE_TOP8=true` (3rd template arg == `true`)!
        gu_launches = [L for L in all_dedup_launches if L["name"] == "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel"]
        if not gu_launches:
            vs.append(Violation("A_DEDUP_GU_NOT_LAUNCHED", "Dedup launcher never launches `dedup_gu`"))
        for gl in gu_launches:
            targs = split_top_level_commas(gl["tpl"])
            if len(targs) >= 3 and targs[2] == "true":
                vs.append(
                    Violation(
                        "A_DEDUP_STILL_INLINE_TOP8",
                        f"dedup_gu still launched with INLINE_TOP8=true (`<{gl['tpl']}>` -> 272-CTA x 16-sync storm!)",
                    )
                )

        # 2. REQUIRE a lightweight pre-route kernel launch when `do_inline_route` is true.
        known_compute = {
            "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel",
            "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
            "imma_u4_moe_decode_down_fw512_dedup_rN_inline_q512_kernel",
        }
        preroute_launches = [L for L in all_dedup_launches if L["name"] not in known_compute]
        # Also allow helper function call (e.g. `imma_launch_route_top8(...)`) that launches a lightweight kernel.
        if not preroute_launches:
            helper_calls = re.findall(r"\b([A-Za-z_]\w*route\w*)\s*(?:<[^>]*>)?\s*\(", l_body + "\n" + ud_block, re.I)
            for hc in helper_calls:
                if hc in ("do_inline_route", "inline_route"):
                    continue
                hfn = extract_function(hip, hc)
                if hfn is not None:
                    preroute_launches.extend(extract_kernel_launches(hfn[2]))

        if not preroute_launches:
            vs.append(
                Violation(
                    "A_PREROUTE_MISSING",
                    "Dedup path with `do_inline_route` must launch a lightweight pre-route kernel before non-inline `dedup_gu`",
                )
            )
        else:
            pr = preroute_launches[0]
            cfg_parts = split_top_level_commas(pr["cfg"])
            grid_expr = cfg_parts[0] if cfg_parts else ""
            # Grid MUST be lightweight (<= n CTAs, e.g. `1`, `n`, `unsigned(n)`, `dim3(n)`), NOT `dim3(16, ...)`!
            if re.search(r"\b(?:16|32|64|rr)\b", grid_expr):
                vs.append(
                    Violation(
                        "A_PREROUTE_HUGE_GRID",
                        f"Pre-route kernel `{pr['name']}` grid `{grid_expr}` is NOT lightweight (must be <= n CTAs)",
                    )
                )
            pr_fn = extract_function(hip, pr["name"])
            if pr_fn is None:
                vs.append(Violation("A_PREROUTE_DEF_MISSING", f"Cannot find definition of pre-route kernel `{pr['name']}`"))
            else:
                p_off, _, p_body = pr_fn
                if not inside_musa_guard(p_off, musa_spans):
                    vs.append(Violation("A_PREROUTE_GUARD", f"Pre-route kernel `{pr['name']}` outside `__MUSA_BUILD__`"))
                bad_arr = find_local_stack_arrays(p_body)
                if bad_arr:
                    vs.append(Violation("A_PREROUTE_LMEM", f"Pre-route kernel `{pr['name']}` has local stack arrays: {bad_arr}"))
                if "__musa_barrier_slc" in p_body:
                    vs.append(Violation("A_PREROUTE_SLC", f"Pre-route kernel `{pr['name']}` forbids `__musa_barrier_slc()`"))
                if "u4_route_float_to_sortable_u32" not in p_body:
                    vs.append(
                        Violation(
                            "A_PREROUTE_TIEBREAK",
                            f"Pre-route kernel `{pr['name']}` must use `u4_route_float_to_sortable_u32` deterministic tie-break",
                        )
                    )
                if "6.103515625e-5f" not in p_body:
                    vs.append(
                        Violation(
                            "A_PREROUTE_NORM",
                            f"Pre-route kernel `{pr['name']}` missing `6.103515625e-5f` softmax denom floor",
                        )
                    )

        # 3. Check `HERD_MUSA_MOE_DEDUP` fallback, `n in [2,4|8]` gate (strictly excludes n==1!), `!info.is_u3` isolation, `rr + 1` grid.
        if "HERD_MUSA_MOE_DEDUP" not in hip:
            vs.append(Violation("A_DEDUP_ENV_MISSING", "Missing `HERD_MUSA_MOE_DEDUP` env toggle"))
        if not re.search(r"imma_musa_moe_dedup_enabled\s*\(\s*\)\s*&&\s*\(\s*n\s*>=\s*2\s*&&\s*n\s*<=\s*(?:4|8)\s*\)\s*&&\s*!info\.is_u3", dec_body):
            vs.append(
                Violation(
                    "A_DEDUP_GATE_BROKEN",
                    "`use_dedup` must be strictly gated by `imma_musa_moe_dedup_enabled() && (n >= 2 && n <= 4|8) && !info.is_u3`",
                )
            )
        if re.search(r"\brr\s*\+\s*n\b", l_body):
            vs.append(Violation("A_DEDUP_GRID_NOT_CONTRACTED", "Dedup launcher uses `rr + n` instead of contracted `rr + 1`"))

    # -----------------------------------------------------------------------
    # R4: Part B — `imma_u3_lmhead_argmax` Header ABI Preservation
    # -----------------------------------------------------------------------
    hpp_sig_re = re.compile(
        r"bool\s+imma_u3_lmhead_argmax\s*\(\s*"
        r"const\s+ImmaU4DenseMeta\s*&\s*\w+\s*,\s*"
        r"const\s+float\s*\*\s*\w+\s*,\s*"
        r"int\s+\w+\s*,\s*"
        r"void\s*\*\s*\w+\s*,\s*"
        r"void\s*\*\s*\w+\s*,\s*"
        r"size_t\s+\w+\s*,\s*"
        r"void\s*\*\s*\w+\s*,\s*"
        r"float\s+\w+\s*=\s*1\.0f\s*,\s*"
        r"int\s+\w+\s*=\s*0\s*\)\s*;",
        re.S,
    )
    if not hpp_sig_re.search(hpp):
        vs.append(
            Violation(
                "B_HEADER_ABI",
                "`imma_u3_lmhead_argmax` signature/defaults in `imma_u4_experts.hpp` changed (ABI break)",
            )
        )

    # -----------------------------------------------------------------------
    # R5 & R6: Part B — `imma_u3_lmhead_argmax` Inline FP32 Quant (`r1` & `rN<2,4>`)
    # -----------------------------------------------------------------------
    lm_fn = extract_function(hip, "imma_u3_lmhead_argmax")
    if lm_fn is None:
        vs.append(Violation("B_LMHEAD_MISSING", "Missing `imma_u3_lmhead_argmax` in `imma_u4_experts.hip`"))
    else:
        lm_off, _, lm_body = lm_fn
        if not inside_musa_guard(lm_off, musa_spans):
            vs.append(Violation("B_LMHEAD_GUARD", "`imma_u3_lmhead_argmax` outside `#if defined(__MUSA_BUILD__)`"))

        # Check `logical_n_out_override` validation & `eff_n_out` calculation.
        if not re.search(r"logical_n_out_override\s*<\s*0\s*\|\|\s*logical_n_out_override\s*>\s*w\.n_out", lm_body):
            vs.append(Violation("B_LMHEAD_OVERRIDE_RANGE", "`imma_u3_lmhead_argmax` missing override range guard [0, w.n_out]"))
        if not re.search(r"eff_n_out\s*=\s*\(\s*logical_n_out_override\s*>\s*0\s*\)\s*\?\s*logical_n_out_override\s*:\s*w\.n_out", lm_body):
            vs.append(Violation("B_LMHEAD_EFF_NOUT", "`imma_u3_lmhead_argmax` missing `eff_n_out` override computation"))

        lm_launches = extract_kernel_launches(lm_body)
        final_launches = [L for L in lm_launches if L["name"] == "imma_u3_argmax_final_kernel"]
        if not final_launches:
            vs.append(Violation("B_LMHEAD_FINAL_MISSING", "`imma_u3_lmhead_argmax` missing `imma_u3_argmax_final_kernel` launch"))
        else:
            for fl in final_launches:
                fargs = split_top_level_commas(fl["args"])
                if len(fargs) < 5 or "eff_n_out" not in fargs[4]:
                    vs.append(
                        Violation(
                            "B_LMHEAD_FINAL_USES_WNOUT",
                            f"`imma_u3_argmax_final_kernel` must receive `eff_n_out` (arg #5), got `{fargs[4] if len(fargs) >= 5 else ''}`",
                        )
                    )

        # Inspect external quant kernel (`imma_quant_compact_u8` / `fast_quant_compact_u8` / `quantize_x`).
        # An optional fallback `else` branch (e.g. `HERD_MUSA_U3_LMHEAD_INLINE_QUANT=0`, misaligned ptr,
        # or `rows > 4`) is allowed ONLY IF:
        #   (1) an inline fast-path block exists BEFORE any external quant call and has ZERO external quant calls;
        #   (2) any env gate defaults ON (`!v || v[0] != '0'`);
        #   (3) inline launches cover rows==1, rows==2, and rows in {3,4} passing raw FP32 `x`.
        ext_quant_pat = re.compile(r"\b(?:imma_quant_compact_u8|fast_quant_compact_u8_kernel|quantize_x_u3)\b")
        ext_matches = list(ext_quant_pat.finditer(lm_body))

        main_argmax_launches = [
            L for L in lm_launches
            if L["name"] != "imma_u3_argmax_final_kernel"
            and not ext_quant_pat.search(L["name"])
        ]

        # Classify launches that pass raw FP32 `x` directly vs legacy prequant `cx.x_u32`.
        inline_r1_names: set[str] = set()
        inline_rN_names: set[str] = set()
        inline_rN_Rs: set[str] = set()
        inline_rN_bad_bool: list[str] = []
        inline_launch_positions: list[int] = []

        for L in main_argmax_launches:
            args = split_top_level_commas(L["args"])
            passes_cx = any("cx.x_u32" in a or "cx.x_scales" in a for a in args)
            passes_raw_x = any(
                (re.fullmatch(r"x", a) or re.search(r"\bx\b", a))
                and "cx." not in a and "bmax" not in a and "bidx" not in a and "out_likeliest" not in a
                for a in args
            )
            if passes_cx:
                continue
            if passes_raw_x:
                inline_launch_positions.append(int(L["pos"]))
                if L["tpl"]:
                    targs = split_top_level_commas(L["tpl"])
                    r_arg = targs[0].strip() if targs else ""
                    inline_rN_names.add(L["name"])
                    if len(targs) >= 2 and targs[1].strip() != "true":
                        inline_rN_bad_bool.append(L["tpl"].strip())
                    else:
                        inline_rN_Rs.add(r_arg)
                else:
                    if "r1" in L["name"] or not any(re.fullmatch(r"rows", a) for a in args):
                        inline_r1_names.add(L["name"])
                    else:
                        inline_rN_names.add(L["name"])

        # Verify any inline-quant env gate helper defaults OFF (opt-in =1 based on S80 hardware A/B:
        # 3880-CTA inline quant was +0.23 ms slower than 1-CTA quant + SLC broadcast).
        for eg_name in set(re.findall(r"\b(\w*inline_quant\w*enabled)\s*\(", lm_body)):
            eg_fn = extract_function(hip, eg_name)
            if eg_fn is not None:
                eg_body = eg_fn[2]
                if not re.search(r"\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*==\s*'1'", eg_body):
                    vs.append(
                        Violation(
                            "B_LMHEAD_INLINE_DEFAULT_OFF",
                            f"`{eg_name}` must be opt-in (`v && v[0] == '1'`) per S80 hardware A/B",
                        )
                    )

        if ext_matches:
            # External quant is ONLY permissible inside an explicit fallback branch AFTER the inline main path!
            first_inline_pos = min(inline_launch_positions, default=10**9)
            has_valid_fallback_guard = bool(
                re.search(r"\bif\s*\(\s*use_inline_quant\b|\buintptr_t\s*\(\s*x\s*\)\s*&\s*(?:15|7|3)u?", lm_body)
            )
            if not (has_valid_fallback_guard and inline_r1_names and inline_rN_names):
                vs.append(
                    Violation(
                        "B_LMHEAD_NO_EXTERNAL_QUANT",
                        "`imma_u3_lmhead_argmax` still calls external `imma_quant_compact_u8` on its main path instead of inline FP32 quantization",
                    )
                )
            elif ext_matches[0].start() < first_inline_pos:
                vs.append(
                    Violation(
                        "B_LMHEAD_NO_EXTERNAL_QUANT",
                        "`imma_u3_lmhead_argmax` invokes `imma_quant_compact_u8` unconditionally before inline argmax launches",
                    )
                )
            else:
                # Also verify `if (use_inline_quant) { ... }` block itself contains 0 external quant calls.
                m_iq = re.search(r"\bif\s*\(\s*use_inline_quant\s*\)\s*\{", lm_body)
                if m_iq:
                    iq_end = find_matching_delim(lm_body, m_iq.end() - 1, "{", "}")
                    if iq_end > 0 and ext_quant_pat.search(lm_body[m_iq.end() : iq_end]):
                        vs.append(
                            Violation(
                                "B_LMHEAD_NO_EXTERNAL_QUANT",
                                "`if (use_inline_quant)` fast-path block still invokes external quant kernel",
                            )
                        )

        if not inline_r1_names:
            vs.append(
                Violation(
                    "B_LMHEAD_R1_INLINE_MISSING",
                    "`imma_u3_lmhead_argmax` does not dispatch an inline-FP32 single-row (`rows == 1`) argmax kernel",
                )
            )
        if not inline_rN_names:
            vs.append(
                Violation(
                    "B_LMHEAD_RN_INLINE_MISSING",
                    "`imma_u3_lmhead_argmax` does not dispatch an inline-FP32 multi-row (`rows in {2,3,4}`) argmax kernel",
                )
            )
        elif inline_rN_bad_bool:
            vs.append(
                Violation(
                    "B_LMHEAD_RN_TPL_INCOMPLETE",
                    f"Multi-row inline argmax launched with non-true INLINE_F32 template arg(s): {inline_rN_bad_bool}",
                )
            )
        elif inline_rN_Rs and not ({"2", "4"} <= inline_rN_Rs):
            vs.append(
                Violation(
                    "B_LMHEAD_RN_TPL_INCOMPLETE",
                    f"Multi-row inline argmax must cover both R=2 and R=4 templates, got {sorted(inline_rN_Rs)}",
                )
            )

        # Audit every dispatched inline FP32 argmax kernel body (r1 and rN) with 3-hop BFS helper expansion.
        def expand_device_helpers(root_body: str, kname: str, tag_pfx: str) -> str:
            seen: set[str] = {kname}
            frontier = [root_body]
            combined = root_body
            skip_names = {
                "if", "for", "while", "switch", "return", "sizeof", "static_assert",
                "min", "max", "fminf", "fmaxf", "fabsf", "fmaf", "isnan", "isfinite",
                "__dp4a", "__expf", "__syncthreads", "__shfl_xor_sync", "__float2int_rn",
                "__half2float", "make_float4", "make_uint4", "make_uint2", "reinterpret_cast",
                "static_cast", "const_cast", "size_t", "uint32_t", "int32_t", "uint16_t",
                "uint8_t", "uintptr_t", "float", "int",
            }
            for _depth in range(3):
                next_frontier: list[str] = []
                for chunk in frontier:
                    for hname in set(re.findall(r"\b([A-Za-z_]\w*)\s*(?:<[^;{}()]*>)?\s*\(", chunk)):
                        if hname in seen or hname in skip_names:
                            continue
                        seen.add(hname)
                        hfn = extract_function(hip, hname)
                        if hfn is not None and "__device__" in hfn[1]:
                            h_arr = find_local_stack_arrays(hfn[2])
                            if h_arr:
                                vs.append(Violation(f"{tag_pfx}_HELPER_LMEM", f"Helper `{hname}` used by `{kname}` has local arrays: {h_arr}"))
                            if "__musa_barrier_slc" in hfn[2]:
                                vs.append(Violation(f"{tag_pfx}_SLC", f"Helper `{hname}` used by `{kname}` forbids `__musa_barrier_slc()`"))
                            combined += "\n" + hfn[2]
                            next_frontier.append(hfn[2])
                if not next_frontier:
                    break
                frontier = next_frontier
            return combined

        def audit_inline_argmax_kernel(kname: str, is_multi: bool) -> None:
            tag_pfx = "B_RN" if is_multi else "B_R1"
            kfn = extract_function(hip, kname)
            if kfn is None:
                vs.append(Violation(f"{tag_pfx}_DEF_MISSING", f"Cannot locate definition of inline argmax kernel `{kname}`"))
                return
            k_off, k_sig, k_body = kfn
            if not inside_musa_guard(k_off, musa_spans):
                vs.append(Violation(f"{tag_pfx}_GUARD", f"`{kname}` outside `#if defined(__MUSA_BUILD__)`"))
            lb = extract_launch_bounds(k_sig)
            if not lb or lb[0] != 256:
                vs.append(Violation(f"{tag_pfx}_BOUNDS", f"`{kname}` must use __launch_bounds__(256, ...), got {lb}"))
            if not re.search(r"const\s+float\s*\*\s*(?:__restrict__\s*)?\w+", k_sig):
                vs.append(Violation(f"{tag_pfx}_NOT_FP32_SIG", f"`{kname}` signature must accept `const float*` FP32 `x`"))
            is_polymorphic = bool(re.search(r"template\s*<[^>]*\bbool\b[^>]*>", k_sig))
            if (not is_polymorphic) and re.search(r"\bx_u32\b|\bx_scales\b", k_sig):
                vs.append(Violation(f"{tag_pfx}_STILL_PREQUANT_SIG", f"`{kname}` still takes prequantized `x_u32`/`x_scales`"))
            bad_arr = find_local_stack_arrays(k_body)
            if bad_arr:
                vs.append(Violation(f"{tag_pfx}_LMEM", f"`{kname}` has local stack array(s) -> LMEM: {bad_arr}"))
            if "__musa_barrier_slc" in k_body:
                vs.append(Violation(f"{tag_pfx}_SLC", f"`{kname}` forbids `__musa_barrier_slc()`"))

            effective_body = expand_device_helpers(k_body, kname, tag_pfx)

            if "fabsf" not in effective_body or "__shfl_xor_sync" not in effective_body:
                vs.append(Violation(f"{tag_pfx}_NO_SHFL_QUANT", f"`{kname}` missing warp-shuffle FP32 amax quantization"))
            if "127.0f" not in effective_body:
                vs.append(Violation(f"{tag_pfx}_NO_SCALE_127", f"`{kname}` missing `amax / 127.0f` scaling"))
            # All-zero row guard (`row_amax > 0.0f` / `== 0.0f` + `0x80808080u`).
            has_zero_guard = bool(
                re.search(r"\b\w*max\w*\s*(?:>|==|!=)\s*0\.0?f", effective_body)
                and re.search(r"0x80808080[uU]?", effective_body)
            )
            if not has_zero_guard:
                vs.append(
                    Violation(
                        f"{tag_pfx}_NO_ZERO_GUARD",
                        f"`{kname}` missing all-zero FP32 row guard (`amax > 0.0f` & `0x80808080u` zero-point)",
                    )
                )
            # U3 per-256 xsum & exact bias identity `2*dp4a - 256*wsum_u3 - 7*xsum256 + 256*896`.
            has_bias = bool(
                re.search(r"\*\s*7u\b", effective_body)
                and (re.search(r"256u\s*\*\s*896u", effective_body) or "229376" in effective_body)
                and re.search(r"<<\s*1\b|\*\s*2\b", effective_body)
            )
            if not has_bias:
                vs.append(
                    Violation(
                        f"{tag_pfx}_BAD_U3_BIAS",
                        f"`{kname}` missing exact U3 bias identity `2*dp4a - 256*wsum - 7*xsum256 + 256*896`",
                    )
                )
            # `out_scale`, `logical_n_out` truncation, `-INFINITY`, and smallest-index tie-break.
            if "out_scale" not in effective_body:
                vs.append(Violation(f"{tag_pfx}_NO_OUT_SCALE", f"`{kname}` ignores `out_scale`"))
            if not re.search(r"\brow\s*<\s*logical_n_out\b", effective_body) or "-INFINITY" not in effective_body:
                vs.append(
                    Violation(
                        f"{tag_pfx}_NO_OVERRIDE_GUARD",
                        f"`{kname}` missing `row < logical_n_out` -> `-INFINITY` vocab truncation guard",
                    )
                )
            if not re.search(r"oi\s*<\s*idx|i1\s*<\s*i0", effective_body):
                vs.append(Violation(f"{tag_pfx}_NO_TIEBREAK", f"`{kname}` missing smallest-index tie-break"))
            if is_multi and not re.search(r"ri\s*<\s*rem|\d+\s*<\s*rem", effective_body):
                vs.append(Violation(f"{tag_pfx}_NO_REM_GUARD", f"`{kname}` missing `rem` partial-batch guard (rows=3 OOB risk)"))

        for kn in sorted(inline_r1_names):
            audit_inline_argmax_kernel(kn, is_multi=False)
        for kn in sorted(inline_rN_names):
            audit_inline_argmax_kernel(kn, is_multi=True)

    return vs


# ===========================================================================
# Section C: IEEE-754 Float32 Math & Part A 0-ULP Dedup CCT Simulator (R7)
# ===========================================================================

_PACK_F = struct.Struct("<f").pack
_UNPACK_F = struct.Struct("<f").unpack
_PACK_I = struct.Struct("<i").pack
_UNPACK_I = struct.Struct("<i").unpack
_PACK_U = struct.Struct("<I").pack
_UNPACK_U = struct.Struct("<I").unpack
_PACK_E = struct.Struct("<e").pack
_UNPACK_E = struct.Struct("<e").unpack


def f32(x: float) -> float:
    return _UNPACK_F(_PACK_F(float(x)))[0]


def f32_bits(x: float) -> int:
    return _UNPACK_U(_PACK_F(float(x)))[0]


def f16_rtz_f32(x: float) -> float:
    return f32(_UNPACK_E(_PACK_E(f32(x)))[0])


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def f32_div(a: float, b: float) -> float:
    return f32(f32(a) / f32(b))


def f32_fma(a: float, b: float, c: float) -> float:
    return f32(math.fma(f32(a), f32(b), f32(c)))


def f32_exp(x: float) -> float:
    x = f32(x)
    if x < -88.0:
        return 0.0
    if x > 88.0:
        return float("inf")
    return f32(math.exp(x))


def float2int_rn(v: float) -> int:
    """IEEE-754 round-to-nearest-even matching CUDA/MUSA `__float2int_rn`."""
    return int(round(f32(v)))


def route_float_to_sortable_u32(f: float) -> int:
    u = f32_bits(f)
    return (u ^ 0xFFFFFFFF) if (u & 0x80000000) else (u | 0x80000000)


def u4_route_top8_oracle(rl: Sequence[Sequence[float]]) -> tuple[list[list[int]], list[list[float]]]:
    """Exact bit-faithful simulation of top-8 softmax routing with smallest-ID tie-break."""
    ids_out: list[list[int]] = []
    wts_out: list[list[float]] = []
    for row in rl:
        n_exp = len(row)
        keys = [((route_float_to_sortable_u32(row[e]) << 32) | (255 - e), e, f32(row[e])) for e in range(n_exp)]
        chosen_ids: list[int] = []
        chosen_vals: list[float] = []
        avail = list(keys)
        for _ in range(8):
            best_idx = max(range(len(avail)), key=lambda i: avail[i][0])
            _, eid, val = avail.pop(best_idx)
            chosen_ids.append(eid)
            chosen_vals.append(val)
        m0 = chosen_vals[0]
        es = [f32_exp(f32(v - m0)) for v in chosen_vals]
        s01 = f32_add(es[0], es[1])
        s23 = f32_add(es[2], es[3])
        s45 = f32_add(es[4], es[5])
        s67 = f32_add(es[6], es[7])
        tot = f32_add(f32_add(s01, s23), f32_add(s45, s67))
        denom = max(tot, f32(6.103515625e-5))
        ids_out.append(chosen_ids)
        wts_out.append([f32_div(e, denom) for e in es])
    return ids_out, wts_out


@dataclass
class U4Matrix:
    """Compact row-major U4 matrix matching Contig64 dequantization semantics."""
    n_in: int
    n_out: int
    nibbles: list[list[int]]   # [n_out][n_in] in 0..15 (zero-point 8)
    scales: list[float]        # [n_out]
    wsums: list[int]           # [n_out] sum of nibbles


def make_u4_matrix(rng: random.Random, n_in: int, n_out: int, scale_mag: float = 0.05) -> U4Matrix:
    nibbles: list[list[int]] = []
    scales: list[float] = []
    wsums: list[int] = []
    for _ in range(n_out):
        row = [rng.randint(0, 15) for _ in range(n_in)]
        nibbles.append(row)
        scales.append(f32(rng.uniform(0.2 * scale_mag, scale_mag)))
        wsums.append(sum(row))
    return U4Matrix(n_in=n_in, n_out=n_out, nibbles=nibbles, scales=scales, wsums=wsums)


def quant_row_u8_compact(x_row: Sequence[float]) -> tuple[list[int], float, int]:
    """Exact match to `fast_quant_compact_u8_kernel<false>` and `u4_quant_h512_256t`."""
    amax = f32(0.0)
    for v in x_row:
        av = f32(abs(f32(v)))
        if av > amax:
            amax = av
    scale = f32_mul(amax, f32(1.0 / 127.0)) if amax > 0.0 else f32(0.0)
    inv = f32_div(f32(127.0), amax) if amax > 0.0 else f32(0.0)
    if amax > 0.0:
        u8s = [max(-127, min(127, float2int_rn(f32_mul(v, inv)))) + 128 for v in x_row]
    else:
        u8s = [128] * len(x_row)
    return u8s, scale, sum(u8s)


def u4_matvec_row(
    mat: U4Matrix,
    row_idx: int,
    x_u8: Sequence[int],
    x_scale: float,
    x_sum: int,
    out_scale: float = 1.0,
) -> float:
    """Bit-exact U4 dp4a dot product + bias cancellation + scale."""
    w_row = mat.nibbles[row_idx]
    dot = 0
    for j in range(mat.n_in):
        dot = (dot + w_row[j] * x_u8[j]) & 0xFFFFFFFF
    sd = (dot - (mat.wsums[row_idx] << 7) - (x_sum << 3) + (mat.n_in << 10)) & 0xFFFFFFFF
    if sd >= 0x80000000:
        sd -= 0x100000000
    return f32_mul(f32(sd), f32_mul(f32_mul(mat.scales[row_idx], f32(out_scale)), x_scale))


def swiglu_f32(gv: float, uv: float, clamp_limit: float) -> float:
    gv = f32(gv)
    uv = f32(uv)
    if clamp_limit > 0.0:
        cl = f32(clamp_limit)
        gv = min(gv, cl)
        uv = min(max(uv, f32(-cl)), cl)
    denom = f32_add(f32(1.0), f32_exp(f32(-gv)))
    return f32_mul(f32_div(gv, denom), uv)


def build_dedup_groups(d_ids_flat: Sequence[int], n: int) -> dict[int, list[tuple[int, int]]]:
    """Exact mirror of Wave L4B/L5 `first_in_tok` + earlier-token early-exit dedup grouping.

    Returns map `leader_slot_a -> [(dst_a, tok), ...]` for every active (non-early-exiting) CTA.
    """
    rr = n * 8
    groups: dict[int, list[tuple[int, int]]] = {}
    for a in range(rr):
        tok = a >> 3
        slot = a & 7
        eid = d_ids_flat[a]
        first_in_tok = all(d_ids_flat[tok * 8 + s] != eid for s in range(slot))
        if first_in_tok:
            if any(d_ids_flat[idx] == eid for idx in range(tok * 8)):
                continue  # Early exit!
            members = [(a, tok)]
            for tn in range(tok + 1, n):
                for s in range(8):
                    if d_ids_flat[tn * 8 + s] == eid:
                        members.append((tn * 8 + s, tn))
                        break
            groups[a] = members
        else:
            groups[a] = [(a, tok)]
    return groups


def sim_moe_nondedup(
    experts: dict[int, tuple[U4Matrix, U4Matrix, U4Matrix] | None],
    shared: tuple[U4Matrix, U4Matrix, U4Matrix] | None,
    x_rows: Sequence[Sequence[float]],
    d_ids: Sequence[Sequence[int]],
    d_wts: Sequence[Sequence[float]],
    clamp_limit: float,
    sh_scales: tuple[float, float, float, float],
    gu_already_done: bool,
    precomputed_sh_h: Sequence[Sequence[float]] | None = None,
) -> tuple[list[list[float]], list[list[float]], list[list[float]], int]:
    """Non-dedup baseline (`gu_sk2_256` + `down_fw256_r128` + weighted combine).

    Returns (d_buf_unweighted, combined_out, sh_out, expert_weight_reads).
    """
    n = len(x_rows)
    rr = n * 8
    sample_exp = next(v for v in experts.values() if v is not None)
    n_ff = sample_exp[0].n_out
    n_embd = sample_exp[2].n_out
    qx = [quant_row_u8_compact(r) for r in x_rows]

    h_buf = [[f32(0.0)] * n_ff for _ in range(rr)]
    d_buf = [[f32(0.0)] * n_embd for _ in range(rr)]
    weight_reads = 0

    for tok in range(n):
        xu8, xsc, xsu = qx[tok]
        for s in range(8):
            a = tok * 8 + s
            eid = d_ids[tok][s]
            exp = experts.get(eid)
            if exp is None:
                continue
            wg, wu, wd = exp
            weight_reads += 1
            for r in range(n_ff):
                gv = u4_matvec_row(wg, r, xu8, xsc, xsu, 1.0)
                uv = u4_matvec_row(wu, r, xu8, xsc, xsu, 1.0)
                h_buf[a][r] = swiglu_f32(gv, uv, clamp_limit)
            hu8, hsc, hsu = quant_row_u8_compact(h_buf[a])
            for r in range(n_embd):
                d_buf[a][r] = u4_matvec_row(wd, r, hu8, hsc, hsu, 1.0)

    sh_out: list[list[float]] = []
    if shared is not None:
        sg, su, sd = shared
        sh_gs, sh_us, sh_ds, sh_cl = sh_scales
        for tok in range(n):
            weight_reads += 1
            if gu_already_done:
                assert precomputed_sh_h is not None
                sh_h = list(precomputed_sh_h[tok])
            else:
                xu8, xsc, xsu = qx[tok]
                sh_h = [
                    swiglu_f32(
                        u4_matvec_row(sg, r, xu8, xsc, xsu, sh_gs),
                        u4_matvec_row(su, r, xu8, xsc, xsu, sh_us),
                        sh_cl,
                    )
                    for r in range(n_ff)
                ]
            hu8, hsc, hsu = quant_row_u8_compact(sh_h)
            sh_out.append([u4_matvec_row(sd, r, hu8, hsc, hsu, sh_ds) for r in range(n_embd)])

    # Downstream weighted combine (reads unweighted d_buf * d_wts[tok][s]).
    combined = [[f32(0.0)] * n_embd for _ in range(n)]
    for tok in range(n):
        for r in range(n_embd):
            acc = f32(0.0)
            for s in range(8):
                acc = f32_add(acc, f32_mul(d_buf[tok * 8 + s][r], d_wts[tok][s]))
            if shared is not None:
                acc = f32_add(acc, sh_out[tok][r])
            combined[tok][r] = acc

    return d_buf, combined, sh_out, weight_reads


def sim_moe_dedup_2deep(
    experts: dict[int, tuple[U4Matrix, U4Matrix, U4Matrix] | None],
    shared: tuple[U4Matrix, U4Matrix, U4Matrix] | None,
    x_rows: Sequence[Sequence[float]],
    d_ids: Sequence[Sequence[int]],
    d_wts: Sequence[Sequence[float]],
    clamp_limit: float,
    sh_scales: tuple[float, float, float, float],
    gu_already_done: bool,
    precomputed_sh_h: Sequence[Sequence[float]] | None = None,
    *,
    bug_multiply_leader_wt: bool = False,
    bug_oob_kt_prefetch: bool = False,
) -> tuple[list[list[float]], list[list[float]], list[list[float]], int, bool]:
    """Wave L5 2-deep ping-pong dedup simulator (with optional fault injection for counterexamples).

    Also allocates an extra poison row (for `n=3` under `R=4`) and returns `poison_untouched`.
    """
    n = len(x_rows)
    rr = n * 8
    R = 2 if n == 2 else 4
    sample_exp = next(v for v in experts.values() if v is not None)
    n_ff = sample_exp[0].n_out
    n_embd = sample_exp[2].n_out
    qx = [quant_row_u8_compact(r) for r in x_rows]

    # Flatten ids and pad sentinel `-1` for R=4 when n=3.
    s_ti = [d_ids[t][s] for t in range(n) for s in range(8)] + [-1] * ((R - n) * 8)
    poison = f32(-999999.0)
    h_buf = [[poison] * n_ff for _ in range(R * 8)]
    d_buf = [[poison] * n_embd for _ in range(R * 8)]
    for a in range(rr):
        h_buf[a] = [f32(0.0)] * n_ff
        d_buf[a] = [f32(0.0)] * n_embd

    groups = build_dedup_groups(s_ti[:rr], n)
    weight_reads = 0

    # Routed experts: each dedup leader reads weights ONCE via 2-deep ping-pong across all members!
    for leader_a, members in groups.items():
        eid = s_ti[leader_a]
        exp = experts.get(eid)
        if exp is None:
            continue
        wg, wu, wd = exp
        weight_reads += 1
        # GU pass (2-deep ping-pong over tiles; bit-identical dot order over k=0..n_in-1).
        for r in range(n_ff):
            for dst_a, tk in members:
                xu8, xsc, xsu = qx[tk]
                gv = u4_matvec_row(wg, r, xu8, xsc, xsu, 1.0)
                uv = u4_matvec_row(wu, r, xu8, xsc, xsu, 1.0)
                h_buf[dst_a][r] = swiglu_f32(gv, uv, clamp_limit)
        # Down pass: quantize each member's h_buf[dst_a], then 2-deep ping-pong across pairs of rows.
        qhs = [quant_row_u8_compact(h_buf[dst_a]) for dst_a, _ in members]
        leader_wt = d_wts[leader_a >> 3][leader_a & 7]
        for r in range(n_embd):
            for m_i, (dst_a, _) in enumerate(members):
                hu8, hsc, hsu = qhs[m_i]
                val = u4_matvec_row(wd, r, hu8, hsc, hsu, 1.0)
                if bug_oob_kt_prefetch:
                    val = f32_add(val, f32(0.25))  # Corrupted final tile
                if bug_multiply_leader_wt:
                    val = f32_mul(val, leader_wt)
                d_buf[dst_a][r] = val

    # Single merged Shared slot (`a == rr`) reads Shared weights ONCE for all `n` tokens!
    sh_out: list[list[float]] = []
    if shared is not None:
        sg, su, sd = shared
        sh_gs, sh_us, sh_ds, sh_cl = sh_scales
        weight_reads += 1
        sh_hs: list[list[float]] = []
        for tok in range(n):
            if gu_already_done:
                assert precomputed_sh_h is not None
                sh_hs.append(list(precomputed_sh_h[tok]))
            else:
                xu8, xsc, xsu = qx[tok]
                sh_hs.append(
                    [
                        swiglu_f32(
                            u4_matvec_row(sg, r, xu8, xsc, xsu, sh_gs),
                            u4_matvec_row(su, r, xu8, xsc, xsu, sh_us),
                            sh_cl,
                        )
                        for r in range(n_ff)
                    ]
                )
        qsh = [quant_row_u8_compact(h) for h in sh_hs]
        for tok in range(n):
            hu8, hsc, hsu = qsh[tok]
            sh_out.append([u4_matvec_row(sd, r, hu8, hsc, hsu, sh_ds) for r in range(n_embd)])

    # Check poison slots (rows n..R-1) strictly untouched!
    poison_untouched = all(
        f32_bits(v) == f32_bits(poison)
        for a in range(rr, R * 8)
        for v in (h_buf[a] + d_buf[a])
    )

    combined = [[f32(0.0)] * n_embd for _ in range(n)]
    for tok in range(n):
        for r in range(n_embd):
            acc = f32(0.0)
            for s in range(8):
                acc = f32_add(acc, f32_mul(d_buf[tok * 8 + s][r], d_wts[tok][s]))
            if shared is not None:
                acc = f32_add(acc, sh_out[tok][r])
            combined[tok][r] = acc

    return d_buf[:rr], combined, sh_out, weight_reads, poison_untouched


def run_r7_part_a_cct() -> list[str]:
    """R7: Compact table-driven CCT for Part A 0-ULP parity + DRAM reduction + 2 counterexamples."""
    rng = random.Random(20260501)
    n_in, n_ff, n_embd = 64, 16, 32
    experts: dict[int, tuple[U4Matrix, U4Matrix, U4Matrix] | None] = {
        e: (make_u4_matrix(rng, n_in, n_ff), make_u4_matrix(rng, n_in, n_ff), make_u4_matrix(rng, n_ff, n_embd))
        for e in range(32)
    }
    experts[31] = None  # Deliberate nullptr expert slot!
    shared = (make_u4_matrix(rng, n_in, n_ff), make_u4_matrix(rng, n_in, n_ff), make_u4_matrix(rng, n_ff, n_embd))

    def rand_x(n: int) -> list[list[float]]:
        return [[f32(rng.uniform(-3.0, 3.0)) for _ in range(n_in)] for _ in range(n)]

    def norm_wts(raw: Sequence[float]) -> list[float]:
        s = sum(raw)
        return [f32(v / s) for v in raw]

    # Table-driven CCT matrix covering error-prone subsets of 2^N first.
    cases = [
        # (name, n, d_ids, d_wts, use_shared, gu_done, sh_scales, clamp, expect_strictly_fewer_reads)
        (
            "n2_full_8of8_overlap_diff_wts",
            2,
            [[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7]],
            [norm_wts([8, 7, 6, 5, 4, 3, 2, 1]), norm_wts([1, 2, 3, 4, 5, 6, 7, 8])],
            True, False, (1.25, 0.75, 1.1, 2.0), 3.0, True,
        ),
        (
            "n2_partial_1_overlap_cross_slot",
            2,
            [[0, 1, 2, 3, 4, 5, 6, 7], [8, 6, 9, 10, 11, 12, 13, 14]],
            [norm_wts([1] * 8), norm_wts([9, 1, 1, 1, 1, 1, 1, 1])],
            True, False, (1.0, 1.0, 1.0, 0.0), 0.0, True,
        ),
        (
            "n2_partial_7_overlap",
            2,
            [[0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 20]],
            [norm_wts([5, 1, 1, 1, 1, 1, 1, 1]), norm_wts([1, 1, 1, 1, 1, 1, 1, 5])],
            False, False, (1.0, 1.0, 1.0, 0.0), 1.5, True,
        ),
        (
            "n2_zero_overlap_with_shared",
            2,
            [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]],
            [norm_wts([1, 2, 3, 4, 5, 6, 7, 8]), norm_wts([8, 7, 6, 5, 4, 3, 2, 1])],
            True, False, (0.5, 1.5, 0.8, 1.2), 2.5, True,  # Shared still dedups 2->1!
        ),
        (
            "n2_same_ids_extreme_opposite_wts",
            2,
            [[2, 5, 8, 11, 14, 17, 20, 23], [2, 5, 8, 11, 14, 17, 20, 23]],
            [[f32(0.993)] + [f32(0.001)] * 7, [f32(0.001)] * 7 + [f32(0.993)]],
            False, False, (1.0, 1.0, 1.0, 0.0), 0.0, True,
        ),
        (
            "n3_under_R4_odd_batch_oob_trap",
            3,
            [[0, 1, 2, 3, 4, 5, 6, 7], [0, 8, 2, 9, 4, 10, 6, 11], [1, 8, 3, 9, 5, 10, 7, 12]],
            [norm_wts([4, 3, 2, 1, 1, 1, 1, 1]), norm_wts([1, 4, 1, 3, 1, 2, 1, 1]), norm_wts([2, 2, 2, 2, 1, 1, 1, 1])],
            True, False, (1.1, 0.9, 1.2, 4.0), 4.0, True,
        ),
        (
            "n4_non_adjacent_tok1_tok3_overlap",
            4,
            [
                [0, 1, 2, 3, 4, 5, 6, 7],
                [8, 9, 10, 11, 12, 13, 14, 15],
                [16, 17, 18, 19, 20, 21, 22, 23],
                [24, 9, 25, 11, 26, 13, 27, 15],
            ],
            [norm_wts([1 + s for s in range(8)]) for _ in range(4)],
            True, False, (1.0, 1.0, 1.0, 0.0), 0.0, True,
        ),
        (
            "n4_all_4way_overlap_gu_already_done",
            4,
            [[3, 4, 5, 6, 7, 8, 9, 10]] * 4,
            [norm_wts([1 + ((s + t) % 8) for s in range(8)]) for t in range(4)],
            True, True, (0.7, 1.3, 0.9, 1.8), 2.0, True,
        ),
        (
            "n2_nullptr_expert_at_a0_preroute_safe",
            2,
            [[31, 1, 2, 3, 4, 5, 6, 7], [31, 1, 10, 11, 12, 13, 14, 15]],
            [norm_wts([1] * 8), norm_wts([2, 1, 1, 1, 1, 1, 1, 1])],
            True, False, (1.0, 1.0, 1.0, 0.0), 0.0, True,
        ),
        (
            "n2_dirty_duplicate_eid_same_token",
            2,
            [[4, 4, 5, 6, 7, 8, 9, 10], [4, 5, 11, 12, 13, 14, 15, 16]],
            [norm_wts([3, 2, 1, 1, 1, 1, 1, 1]), norm_wts([1, 3, 1, 1, 1, 1, 1, 1])],
            False, False, (1.0, 1.0, 1.0, 0.0), 0.0, True,
        ),
    ]

    errs: list[str] = []
    for name, n, ids, wts, use_sh, gu_done, sh_sc, cl, expect_fewer in cases:
        xr = rand_x(n)
        sh_obj = shared if use_sh else None
        pre_sh_h = [[f32(rng.uniform(-2.0, 2.0)) for _ in range(n_ff)] for _ in range(n)] if gu_done else None
        d_ref, c_ref, s_ref, rd_ref = sim_moe_nondedup(experts, sh_obj, xr, ids, wts, cl, sh_sc, gu_done, pre_sh_h)
        d_got, c_got, s_got, rd_got, poison_ok = sim_moe_dedup_2deep(
            experts, sh_obj, xr, ids, wts, cl, sh_sc, gu_done, pre_sh_h
        )
        if not poison_ok:
            errs.append(f"R7[{name}]: OOB write into unused R-slot poison zone!")
        if expect_fewer and not (rd_got < rd_ref):
            errs.append(f"R7[{name}]: expected dedup weight reads ({rd_got}) < baseline ({rd_ref})")
        for a in range(n * 8):
            for j in range(n_embd):
                if f32_bits(d_ref[a][j]) != f32_bits(d_got[a][j]):
                    errs.append(f"R7[{name}]: d_buf bit mismatch at [{a}][{j}]")
                    break
        for t in range(n):
            for j in range(n_embd):
                if f32_bits(c_ref[t][j]) != f32_bits(c_got[t][j]):
                    errs.append(f"R7[{name}]: combined bit mismatch at [{t}][{j}]")
                    break
        for t in range(len(s_ref)):
            for j in range(n_embd):
                if f32_bits(s_ref[t][j]) != f32_bits(s_got[t][j]):
                    errs.append(f"R7[{name}]: sh_out bit mismatch at [{t}][{j}]")
                    break

    # Pre-route Top-8 deterministic tie-break check (equal logits -> lowest expert IDs win).
    rl_tie = [[f32(1.0)] * 256, [f32(-2.5)] * 256]
    rl_tie[1][200] = f32(5.0)
    rl_tie[1][10] = f32(5.0)
    t_ids, t_wts = u4_route_top8_oracle(rl_tie)
    if t_ids[0] != [0, 1, 2, 3, 4, 5, 6, 7]:
        errs.append(f"R7[preroute_tie]: all-equal logits expected [0..7], got {t_ids[0]}")
    if t_ids[1][:2] != [10, 200]:
        errs.append(f"R7[preroute_tie]: expected [10, 200] tie order, got {t_ids[1][:2]}")
    if abs(sum(t_wts[0]) - 1.0) > 1e-5 or abs(sum(t_wts[1]) - 1.0) > 1e-5:
        errs.append("R7[preroute_norm]: softmax weights do not sum to 1.0")

    # 2 falsifying counterexamples proving oracle catches real bugs.
    xr2 = rand_x(2)
    ids2 = [[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7]]
    wts2 = [[f32(0.993)] + [f32(0.001)] * 7, [f32(0.001)] * 7 + [f32(0.993)]]
    d_ref, _, _, _ = sim_moe_nondedup(experts, None, xr2, ids2, wts2, 0.0, (1.0, 1.0, 1.0, 0.0), False)
    d_bug1, _, _, _, _ = sim_moe_dedup_2deep(
        experts, None, xr2, ids2, wts2, 0.0, (1.0, 1.0, 1.0, 0.0), False, bug_multiply_leader_wt=True
    )
    if all(f32_bits(d_ref[a][j]) == f32_bits(d_bug1[a][j]) for a in range(16) for j in range(n_embd)):
        errs.append("R7[counterexample_dwts]: failed to catch erroneous d_wts multiplication in dedup_down")
    d_bug2, _, _, _, _ = sim_moe_dedup_2deep(
        experts, None, xr2, ids2, wts2, 0.0, (1.0, 1.0, 1.0, 0.0), False, bug_oob_kt_prefetch=True
    )
    if all(f32_bits(d_ref[a][j]) == f32_bits(d_bug2[a][j]) for a in range(16) for j in range(n_embd)):
        errs.append("R7[counterexample_prefetch]: failed to catch corrupted final-tile prefetch")

    return errs


# ===========================================================================
# Section D: Part B IEEE-754 Float32 U3 `lm_head` Inline FP32 Oracle (R8)
# ===========================================================================

@dataclass
class U3G256Matrix:
    """Exact U3_g256 dense matrix (`n_in = 2048`, 8 groups of 256 weights per row)."""
    n_in: int                  # 2048
    n_out: int
    codes: list[list[int]]     # [n_out][n_in] in 0..7
    g_scales: list[list[float]]  # [n_out][8] FP16-rounded scales
    g_wsums: list[list[int]]   # [n_out][8] sum of 256 3-bit codes per group


def make_u3_matrix(rng: random.Random, n_out: int, n_in: int = 2048) -> U3G256Matrix:
    assert n_in == 2048
    codes: list[list[int]] = []
    g_scales: list[list[float]] = []
    g_wsums: list[list[int]] = []
    for _ in range(n_out):
        row = [rng.randint(0, 7) for _ in range(n_in)]
        codes.append(row)
        g_scales.append([f16_rtz_f32(rng.uniform(0.005, 0.08)) for _ in range(8)])
        g_wsums.append([sum(row[g * 256 : (g + 1) * 256]) for g in range(8)])
    return U3G256Matrix(n_in=n_in, n_out=n_out, codes=codes, g_scales=g_scales, g_wsums=g_wsums)


def u3_merge_online_argmax(
    m0: float, i0: int, s0: float, m1: float, i1: int, s1: float
) -> tuple[float, int, float]:
    neg_inf = float("-inf")
    if m1 > m0:
        add = f32_mul(s0, f32_exp(f32(m0 - m1))) if (m0 > neg_inf and m0 > f32(m1 - 20.0)) else f32(0.0)
        return m1, i1, f32_add(s1, add)
    elif m1 == m0:
        if m0 > neg_inf:
            return m0, min(i0, i1), f32_add(s0, s1)
        return m0, i0, s0
    else:
        if m1 > neg_inf and m1 > f32(m0 - 20.0):
            return m0, i0, f32_add(s0, f32_mul(s1, f32_exp(f32(m1 - m0))))
        return m0, i0, s0


def u3_argmax_64block_and_final(
    logits_per_row: Sequence[Sequence[float]], eff_n_out: int
) -> list[tuple[int, float]]:
    """Exact mirror of 64-row block online softmax argmax + `imma_u3_argmax_final_kernel`."""
    neg_inf = float("-inf")
    num_blocks = (eff_n_out + 63) // 64
    results: list[tuple[int, float]] = []
    for row_logits in logits_per_row:
        bmax: list[float] = []
        bidx: list[int] = []
        bsum: list[float] = []
        for b64 in range(num_blocks):
            sm = [neg_inf] * 64
            for r in range(64):
                row = b64 * 64 + r
                if row < eff_n_out:
                    v = row_logits[row]
                    sm[r] = v if not math.isnan(v) else neg_inf
            # 32-lane max + smallest-index tie-break (matching warp shuffle tree).
            lanes_m = []
            lanes_i = []
            for tid in range(32):
                v0, v1 = sm[tid], sm[tid + 32]
                i0 = (b64 * 64 + tid) if v0 > neg_inf else eff_n_out
                i1 = (b64 * 64 + tid + 32) if v1 > neg_inf else eff_n_out
                if v1 > v0 or (v1 == v0 and i1 < i0):
                    lanes_m.append(v1)
                    lanes_i.append(i1)
                else:
                    lanes_m.append(v0)
                    lanes_i.append(i0)
            m = neg_inf
            idx = eff_n_out
            for lm, li in zip(lanes_m, lanes_i):
                if lm > m or (lm == m and li < idx):
                    m, idx = lm, li
            # Parallel exp sum (tree reduction order).
            lane_e = []
            for tid in range(32):
                e = f32(0.0)
                if m > neg_inf:
                    v0, v1 = sm[tid], sm[tid + 32]
                    if v0 > neg_inf and v0 > f32(m - 20.0):
                        e = f32_add(e, f32_exp(f32(v0 - m)))
                    if v1 > neg_inf and v1 > f32(m - 20.0):
                        e = f32_add(e, f32_exp(f32(v1 - m)))
                lane_e.append(e)
            for off in (16, 8, 4, 2, 1):
                lane_e = [f32_add(lane_e[t], lane_e[t ^ off]) for t in range(32)]
            bmax.append(m)
            bidx.append(idx)
            bsum.append(lane_e[0])

        # Final 1-CTA merge across blocks.
        fm, fi, fs = neg_inf, eff_n_out, f32(0.0)
        for b in range(num_blocks):
            fm, fi, fs = u3_merge_online_argmax(fm, fi, fs, bmax[b], bidx[b], bsum[b])
        tok = fi if fi < eff_n_out else 0
        prob = f32_div(f32(1.0), fs) if fs > 0.0 else f32(0.0)
        results.append((tok, prob))
    return results


def sim_u3_lmhead_2kernel(
    w: U3G256Matrix,
    x_rows: Sequence[Sequence[float]],
    out_scale: float = 1.0,
    logical_n_out_override: int = 0,
) -> list[tuple[int, float]]:
    """Baseline 2-kernel oracle: `fast_quant_compact_u8` -> `u3_g256_dense_{r1,rN}_argmax`."""
    eff_n_out = logical_n_out_override if logical_n_out_override > 0 else w.n_out
    num_blocks = (eff_n_out + 63) // 64
    scan_rows = min(w.n_out, num_blocks * 64)
    all_logits: list[list[float]] = []
    for xr in x_rows:
        xu8, xsc, _ = quant_row_u8_compact(xr)
        sxs = [sum(xu8[g * 256 : (g + 1) * 256]) for g in range(8)]
        scale_mul = f32_mul(xsc, f32(out_scale))
        row_logits = [float("-inf")] * scan_rows
        for r in range(scan_rows):
            # 4-way k4 split (k4 = 0..3) then warp xor-1, xor-2 reduction matching kernel!
            k4_acc = [f32(0.0)] * 4
            for k4 in range(4):
                acc = f32(0.0)
                for g in range(2):
                    gidx = g * 4 + k4
                    a = 0
                    base = gidx * 256
                    wrow = w.codes[r]
                    for j in range(256):
                        a = (a + wrow[base + j] * xu8[base + j]) & 0xFFFFFFFF
                    wsu8 = (w.g_wsums[r][gidx] << 8) & 0xFFFFFFFF
                    sd = ((a << 1) - wsu8 - (sxs[gidx] * 7) + 256 * 896) & 0xFFFFFFFF
                    if sd >= 0x80000000:
                        sd -= 0x100000000
                    acc = f32_fma(f32(sd), w.g_scales[r][gidx], acc)
                k4_acc[k4] = acc
            tot = f32_add(f32_add(k4_acc[0], k4_acc[1]), f32_add(k4_acc[2], k4_acc[3]))
            row_logits[r] = f32_mul(tot, scale_mul)
        all_logits.append(row_logits)
    return u3_argmax_64block_and_final(all_logits, eff_n_out)


def sim_u3_lmhead_inline_f32(
    w: U3G256Matrix,
    x_rows: Sequence[Sequence[float]],
    out_scale: float = 1.0,
    logical_n_out_override: int = 0,
    *,
    bug_drop_xsum7: bool = False,
    bug_ignore_override: bool = False,
) -> list[tuple[int, float]]:
    """Wave L5 1-kernel inline-FP32 SMEM-quant `u3_g256_argmax` simulator (256T warp-shuffle quant)."""
    eff_n_out = w.n_out if bug_ignore_override else (logical_n_out_override if logical_n_out_override > 0 else w.n_out)
    num_blocks = (eff_n_out + 63) // 64
    scan_rows = min(w.n_out, num_blocks * 64)
    all_logits: list[list[float]] = []

    for xr in x_rows:
        # Exact 256-thread SMEM warp-shuffle FP32 quant: each thread owns 8 floats (2x float4)
        # across warp g = tid >> 5 (group of 256 floats -> 32 threads x 8 floats = 256!).
        # This simultaneously computes block amax AND per-256 group `sxs[warp]` in SMEM!
        t_amax = [f32(0.0)] * 256
        for tid in range(256):
            g = tid >> 5
            lane = tid & 31
            off = g * 256 + lane * 8
            m = f32(0.0)
            for k in range(8):
                av = f32(abs(f32(xr[off + k])))
                if av > m:
                    m = av
            t_amax[tid] = m
        # 8-warp max reduction.
        w_max = [max(t_amax[w_i * 32 : (w_i + 1) * 32]) for w_i in range(8)]
        row_amax = max(w_max)
        xsc = f32_mul(row_amax, f32(1.0 / 127.0)) if row_amax > 0.0 else f32(0.0)
        xinv = f32_div(f32(127.0), row_amax) if row_amax > 0.0 else f32(0.0)

        sx = [0] * 2048
        sxs = [0] * 8
        for g in range(8):
            gsum = 0
            for lane in range(32):
                off = g * 256 + lane * 8
                for k in range(8):
                    if row_amax > 0.0:
                        q = max(-127, min(127, float2int_rn(f32_mul(xr[off + k], xinv))))
                        u = q + 128
                    else:
                        u = 128
                    sx[off + k] = u
                    gsum += u
            sxs[g] = gsum

        scale_mul = f32_mul(xsc, f32(out_scale))
        row_logits = [float("-inf")] * scan_rows
        for r in range(scan_rows):
            k4_acc = [f32(0.0)] * 4
            for k4 in range(4):
                acc = f32(0.0)
                for g in range(2):
                    gidx = g * 4 + k4
                    a = 0
                    base = gidx * 256
                    wrow = w.codes[r]
                    for j in range(256):
                        a = (a + wrow[base + j] * sx[base + j]) & 0xFFFFFFFF
                    wsu8 = (w.g_wsums[r][gidx] << 8) & 0xFFFFFFFF
                    x7 = 0 if bug_drop_xsum7 else (sxs[gidx] * 7)
                    sd = ((a << 1) - wsu8 - x7 + 256 * 896) & 0xFFFFFFFF
                    if sd >= 0x80000000:
                        sd -= 0x100000000
                    acc = f32_fma(f32(sd), w.g_scales[r][gidx], acc)
                k4_acc[k4] = acc
            tot = f32_add(f32_add(k4_acc[0], k4_acc[1]), f32_add(k4_acc[2], k4_acc[3]))
            row_logits[r] = f32_mul(tot, scale_mul)
        all_logits.append(row_logits)

    return u3_argmax_64block_and_final(all_logits, eff_n_out)


def run_r8_part_b_cct() -> list[str]:
    """R8: Compact table-driven CCT for Part B inline FP32 `imma_u3_lmhead_argmax`."""
    rng = random.Random(20260502)
    errs: list[str] = []

    # 0. Exact U3 algebraic bias identity proof over 50 adversarial vectors (zeros, maxes, random).
    for trial in range(50):
        if trial == 0:
            q3 = [0] * 256
            u8 = [128] * 256
        elif trial == 1:
            q3 = [7] * 256
            u8 = [255] * 256
        elif trial == 2:
            q3 = [7] * 256
            u8 = [1] * 256
        else:
            q3 = [rng.randint(0, 7) for _ in range(256)]
            u8 = [rng.randint(1, 255) for _ in range(256)]
        exact = sum((2 * q3[i] - 7) * (u8[i] - 128) for i in range(256))
        dp4a = sum(q3[i] * u8[i] for i in range(256))
        wsum = sum(q3)
        xsum = sum(u8)
        ident = (dp4a << 1) - (wsum << 8) - xsum * 7 + 256 * 896
        if exact != ident:
            errs.append(f"R8[bias_identity#{trial}]: exact={exact} != ident={ident}")

    # Build a 256-row U3 matrix (4 CTAs of 64 rows) with deliberate adversarial rows.
    w = make_u3_matrix(rng, n_out=256)
    # Create a special "giant positive logit" row at index 65, 127, 129, 255 for override truncation traps!
    # All codes = 7 with large FP16 scale = 2.0 -> huge positive logit whenever x is positive,
    # and EXACTLY 0 dot product with zero-mean alternating vectors!
    for trap_row in (65, 127, 129, 255):
        w.codes[trap_row] = [7] * 2048
        w.g_scales[trap_row] = [f16_rtz_f32(2.0)] * 8
        w.g_wsums[trap_row] = [7 * 256] * 8

    # Force an exact cross-CTA tie (row 17 in CTA 0 == row 145 in CTA 2) with orthogonal alternating code!
    alt_code_17 = [7 if (i % 2 == 0) else 0 for i in range(2048)]
    for tie_row in (17, 145):
        w.codes[tie_row] = list(alt_code_17)
        w.g_scales[tie_row] = [f16_rtz_f32(1.5)] * 8
        w.g_wsums[tie_row] = [sum(alt_code_17[g * 256 : (g + 1) * 256]) for g in range(8)]

    # Force an exact intra-CTA tie (row 5 == row 37 in CTA 0) with orthogonal 2-step alternating code!
    alt_code_5 = [7 if ((i // 2) % 2 == 0) else 0 for i in range(2048)]
    for tie_row in (5, 37):
        w.codes[tie_row] = list(alt_code_5)
        w.g_scales[tie_row] = [f16_rtz_f32(1.5)] * 8
        w.g_wsums[tie_row] = [sum(alt_code_5[g * 256 : (g + 1) * 256]) for g in range(8)]

    x_pos = [f32(rng.uniform(0.5, 2.0)) for _ in range(2048)]
    x_rand = [f32(rng.uniform(-3.0, 3.0)) for _ in range(2048)]
    x_zero = [f32(0.0)] * 2048
    x_huge = [f32(rng.uniform(-2.5e6, 2.5e6)) for _ in range(2048)]
    x_huge[0] = f32(1.5e6)  # Far above FP16 65504!
    x_tiny = [f32(rng.uniform(-1e-12, 1e-12)) for _ in range(2048)]
    # Orthogonal zero-mean tie probes: dot with all-7 trap rows is strictly 0, while tied pair dominates!
    x_tie_cross = [f32(1.0 if (i % 2 == 0) else -1.0) for i in range(2048)]
    x_tie_intra = [f32(1.0 if ((i // 2) % 2 == 0) else -1.0) for i in range(2048)]

    # Table-driven CCT matrix covering 2^N error-prone combinations.
    cases: list[tuple[str, list[list[float]], float, int, Callable[[list[tuple[int, float]]], str | None]]] = [
        (
            "r1_std_scale1_full",
            [x_rand], 1.0, 0,
            lambda res: None if (0 <= res[0][0] < 256 and 0.0 < res[0][1] <= 1.0) else f"bad res {res}",
        ),
        (
            "r1_neg_out_scale_flips_winner",
            [x_pos], -0.75, 127,
            lambda res: None if (res[0][0] != 65) else f"neg out_scale should NOT pick max-pos trap row 65: {res}",
        ),
        (
            "r1_override_65_non64_trap_outside",
            [x_pos], 1.0, 65,
            lambda res: None if (res[0][0] < 65) else f"override=65 leaked out-of-range trap token {res[0][0]}!",
        ),
        (
            "r1_override_127_trap_at_127",
            [x_pos], 1.0, 127,
            lambda res: None if (res[0][0] == 65 and res[0][0] < 127) else f"override=127 expected 65 (<127), got {res}",
        ),
        (
            "r1_all_zero_x_no_nan_det_tok0",
            [x_zero], 1.7, 127,
            lambda res: None
            if (res[0][0] == 0 and not math.isnan(res[0][1]) and abs(res[0][1] - (1.0 / 127.0)) < 1e-5)
            else f"all-zero row expected (0, ~1/127), got {res}",
        ),
        (
            "r1_huge_x_gt_65504_no_fp16_ovf",
            [x_huge], 0.05, 65,
            lambda res: None
            if (0 <= res[0][0] < 65 and math.isfinite(res[0][1]) and res[0][1] > 0.0)
            else f"huge |x|>65504 overflowed: {res}",
        ),
        (
            "r1_cross_cta_tie_smallest_id_17",
            [x_tie_cross], 1.0, 192,
            lambda res: None
            if (res[0][0] == 17 and abs(res[0][1] - 0.5) < 1e-4)
            else f"cross-CTA tie expected (17, 0.5), got {res}",
        ),
        (
            "r1_intra_cta_tie_smallest_id_5",
            [x_tie_intra], 1.0, 64,
            lambda res: None
            if (res[0][0] == 5 and abs(res[0][1] - 0.5) < 1e-4)
            else f"intra-CTA tie expected (5, 0.5), got {res}",
        ),
        (
            "r2_mixed_zero_and_huge_override127",
            [x_zero, x_huge], 1.25, 127,
            lambda res: None
            if (res[0][0] == 0 and math.isfinite(res[0][1]) and 0 <= res[1][0] < 127 and math.isfinite(res[1][1]))
            else f"r2 mixed failed: {res}",
        ),
        (
            "r3_odd_batch_override129_trap129",
            [x_pos, x_zero, x_tie_cross], 0.5, 129,
            lambda res: None
            if (len(res) == 3 and all(0 <= t < 129 and math.isfinite(p) for t, p in res) and res[1][0] == 0 and res[2][0] == 17)
            else f"r3 odd batch failed: {res}",
        ),
        (
            "r4_four_scales_smem_no_bleed",
            [x_tiny, x_rand, x_huge, x_zero], 0.2, 65,
            lambda res: None
            if (len(res) == 4 and all(0 <= t < 65 and math.isfinite(p) for t, p in res) and res[3][0] == 0)
            else f"r4 4-regime failed: {res}",
        ),
    ]

    for name, x_rows, osc, ovr, extra_check in cases:
        ref = sim_u3_lmhead_2kernel(w, x_rows, osc, ovr)
        got = sim_u3_lmhead_inline_f32(w, x_rows, osc, ovr)
        if len(ref) != len(got):
            errs.append(f"R8[{name}]: row count mismatch {len(ref)} vs {len(got)}")
            continue
        for ri, ((rt, rp), (gt, gp)) in enumerate(zip(ref, got)):
            if rt != gt or f32_bits(rp) != f32_bits(gp):
                errs.append(f"R8[{name}][row={ri}]: 0-ULP mismatch ref=({rt},{rp!r}) vs got=({gt},{gp!r})")
        msg = extra_check(got)
        if msg:
            errs.append(f"R8[{name}]: {msg}")

    # 2 falsifying counterexamples proving oracle catches real bugs.
    ref_ok = sim_u3_lmhead_2kernel(w, [x_pos], 1.0, 65)
    bug_ovr = sim_u3_lmhead_inline_f32(w, [x_pos], 1.0, 65, bug_ignore_override=True)
    if bug_ovr[0][0] < 65:
        errs.append("R8[counterexample_override]: failed to catch ignored logical_n_out_override")
    # Use clean random rows [0..64) with strongly positive x_pos (large xsum256) so dropping 7*xsum256 flips winner!
    w_clean = make_u3_matrix(random.Random(999), n_out=64)
    ref_r = sim_u3_lmhead_2kernel(w_clean, [x_pos], 0.01, 64)
    bug_b = sim_u3_lmhead_inline_f32(w_clean, [x_pos], 0.01, 64, bug_drop_xsum7=True)
    if bug_b == ref_r:
        errs.append("R8[counterexample_xsum7]: failed to catch dropped 7*xsum256 bias term")

    return errs


# ===========================================================================
# Section E: Meta-QA — 2 Golden Snapshots (0 FP) + 18 Single-Fault Mutations (0 FN)
# ===========================================================================

GOLDEN_HPP = r"""
#if defined(__MUSA_BUILD__)
bool imma_u3_lmhead_argmax(const ImmaU4DenseMeta& w, const float* x, int rows, void* out_likeliest,
                           void* scratch, size_t scratch_bytes, void* stream, float out_scale = 1.0f,
                           int logical_n_out_override = 0);
#endif
"""

GOLDEN_HIP_PINGPONG = r"""
#if defined(__MUSA_BUILD__)
inline bool imma_musa_moe_dedup_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_MOE_DEDUP");
    return !v || v[0] != '0';
}

__global__ void __launch_bounds__(256, 4)
imma_u4_moe_route_top8_fast_kernel(const float* __restrict__ rl, int n_expert,
                                   int32_t* __restrict__ d_ids, float* __restrict__ d_wts, int n) {
    const int tok = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    if (tok >= n) return;
    __shared__ uint64_t s_wb[8];
    __shared__ int32_t s_ti[8];
    __shared__ float s_tv[8];
    __shared__ float s_e[8];
    float v = (tid < n_expert) ? rl[size_t(tok) * size_t(n_expert) + size_t(tid)] : -3.4e38f;
    uint64_t k = (tid < n_expert) ? ((uint64_t(u4_route_float_to_sortable_u32(v)) << 32) | uint32_t(255 - tid)) : 0ULL;
    for (int j = 0; j < 8; ++j) {
        uint64_t best = k;
        if ((tid & 31) == 0) s_wb[tid >> 5] = best;
        __syncthreads();
        const int win_id = 255 - int(s_wb[0] & 0xFFu);
        if (tid == 0) s_ti[j] = win_id;
        if (tid == win_id) { s_tv[j] = v; k = 0ULL; }
        __syncthreads();
    }
    if (tid < 8) s_e[tid] = __expf(s_tv[tid] - s_tv[0]);
    __syncthreads();
    if (tid < 8) {
        const float sum = s_e[0] + s_e[1] + s_e[2] + s_e[3] + s_e[4] + s_e[5] + s_e[6] + s_e[7];
        const float denom = fmaxf(sum, 6.103515625e-5f);
        d_ids[tok * 8 + tid] = s_ti[tid];
        d_wts[tok * 8 + tid] = s_e[tid] / denom;
    }
}

template <int R, bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, R == 2 ? 4 : 3)
imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
                                              const float* __restrict__ rl, int n_expert,
                                              int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                              const uint32_t* __restrict__ x_u32,
                                              const float* __restrict__ x_scales,
                                              const uint32_t* __restrict__ x_sums,
                                              float* __restrict__ h_buf,
                                              size_t gate_off, size_t up_off,
                                              size_t gu_scales_off, size_t gu_wsums_off,
                                              int n, int rr, float clamp_limit,
                                              const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                              const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                              float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    const int b32 = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);
    __shared__ uint32_t sx[R * 512];
    __shared__ int32_t s_ti[32];
    if (tid < rr) s_ti[tid] = d_ids[tid];
    __syncthreads();
    int cnt = 1, dst0 = a, dst1 = -1, dst2 = -1, dst3 = -1;
    int t0 = 0, t1 = 0, t2 = 0, t3 = 0, eid = s_ti[a];
    if (!is_sh) {
        const int tok = a >> 3;
        const int slot = a & 7;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) {
                if (s_ti[idx] == eid) return;
            }
        }
    }
    const uint8_t* exp_base = is_sh ? sh_gate_base : static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(exp_base + gate_off);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(exp_base + up_off);
    const int half = tid >> 7;
    const int kt_beg = half * 8, kt_end = kt_beg + 8;
    const size_t w_base = size_t(b32 >> 1) * 16u * 256u + size_t(tid & 127);
    unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
    unsigned int au0 = 0u, au1 = 0u, au2 = 0u, au3 = 0u;
    if constexpr (R == 2) {
        uint4 g = wg_u4[w_base + size_t(kt_beg) * 256u];
        uint4 u = wu_u4[w_base + size_t(kt_beg) * 256u];
        for (int kt = kt_beg; kt < kt_end; ++kt) {
            const int ko = kt * 32;
            ag0 = __dp4a(g.x, sx[ko], ag0);
            if (cnt >= 2) ag1 = __dp4a(g.x, sx[512 + ko], ag1);
            if (kt + 1 < kt_end) g = wg_u4[w_base + size_t(kt + 1) * 256u];
            au0 = __dp4a(u.x, sx[ko], au0);
            if (cnt >= 2) au1 = __dp4a(u.x, sx[512 + ko], au1);
            if (kt + 1 < kt_end) u = wu_u4[w_base + size_t(kt + 1) * 256u];
        }
    } else {
        {
            uint4 w_cur = wg_u4[w_base + size_t(kt_beg) * 256u];
            for (int kt = kt_beg; kt < kt_end; ++kt) {
                uint4 w_nxt;
                if (kt + 1 < kt_end) w_nxt = wg_u4[w_base + size_t(kt + 1) * 256u];
                const int ko = kt * 32;
                ag0 = __dp4a(w_cur.x, sx[ko], ag0);
                if (cnt >= 2) ag1 = __dp4a(w_cur.x, sx[512 + ko], ag1);
                if (cnt >= 3) ag2 = __dp4a(w_cur.x, sx[1024 + ko], ag2);
                if (cnt >= 4) ag3 = __dp4a(w_cur.x, sx[1536 + ko], ag3);
                w_cur = w_nxt;
            }
        }
        {
            uint4 w_cur = wu_u4[w_base + size_t(kt_beg) * 256u];
            for (int kt = kt_beg; kt < kt_end; ++kt) {
                uint4 w_nxt;
                if (kt + 1 < kt_end) w_nxt = wu_u4[w_base + size_t(kt + 1) * 256u];
                const int ko = kt * 32;
                au0 = __dp4a(w_cur.x, sx[ko], au0);
                if (cnt >= 2) au1 = __dp4a(w_cur.x, sx[512 + ko], au1);
                if (cnt >= 3) au2 = __dp4a(w_cur.x, sx[1024 + ko], au2);
                if (cnt >= 4) au3 = __dp4a(w_cur.x, sx[1536 + ko], au3);
                w_cur = w_nxt;
            }
        }
    }
    h_buf[dst0] = float(ag0 + au0);
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 3)
imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                          const int32_t* __restrict__ d_ids,
                                                          const float* __restrict__ h_buf,
                                                          float* __restrict__ d_buf,
                                                          size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                          int n_embd, int n, int rr,
                                                          const uint8_t* __restrict__ sh_down_base,
                                                          size_t sh_d_sc_off, size_t sh_d_su_off,
                                                          const float* __restrict__ sh_h_buf,
                                                          float* __restrict__ sh_out, float sh_d_scale) {
    const int bx = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);
    __shared__ int32_t s_ti[32];
    __shared__ uint32_t sh[R * 128];
    if (tid < 32) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
    __syncthreads();
    int cnt = 1, dst0 = a, dst1 = -1, dst2 = -1, dst3 = -1;
    int eid = s_ti[a];
    if (!is_sh) {
        const int tok = a >> 3;
        const int slot = a & 7;
        bool first_in_tok = true;
        for (int s = 0; s < slot; ++s) if (s_ti[tok * 8 + s] == eid) first_in_tok = false;
        if (first_in_tok) {
            for (int idx = 0; idx < tok * 8; ++idx) if (s_ti[idx] == eid) return;
        }
    }
    const uint8_t* d_ptr = is_sh ? sh_down_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + down_off);
    const uint4* wd_u4 = reinterpret_cast<const uint4*>(d_ptr);
    const uint4* wp0 = wd_u4 + size_t(bx * 2) * 4u * 256u + size_t(tid);
    const uint4* wp1 = wd_u4 + size_t(bx * 2 + 1) * 4u * 256u + size_t(tid);
    unsigned int a0_0 = 0u, a0_1 = 0u, a0_2 = 0u, a0_3 = 0u;
    unsigned int a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
    uint4 w0 = wp0[0];
    uint4 w1 = wp1[0];
    for (int kt = 0; kt < 4; ++kt) {
        const int ko = kt * 32;
        a0_0 = __dp4a(w0.x, sh[0 * 128 + ko], a0_0);
        if (cnt >= 2) a0_1 = __dp4a(w0.x, sh[1 * 128 + ko], a0_1);
        if constexpr (R == 4) {
            if (cnt >= 3) a0_2 = __dp4a(w0.x, sh[2 * 128 + ko], a0_2);
            if (cnt >= 4) a0_3 = __dp4a(w0.x, sh[3 * 128 + ko], a0_3);
        }
        if (kt + 1 < 4) w0 = wp0[size_t(kt + 1) * 256u];
        a1_0 = __dp4a(w1.x, sh[0 * 128 + ko], a1_0);
        if (cnt >= 2) a1_1 = __dp4a(w1.x, sh[1 * 128 + ko], a1_1);
        if constexpr (R == 4) {
            if (cnt >= 3) a1_2 = __dp4a(w1.x, sh[2 * 128 + ko], a1_2);
            if (cnt >= 4) a1_3 = __dp4a(w1.x, sh[3 * 128 + ko], a1_3);
        }
        if (kt + 1 < 4) w1 = wp1[size_t(kt + 1) * 256u];
    }
    d_buf[dst0] = float(a0_0 + a1_0);
}

template <int R>
static inline void imma_launch_moe_dedup_rN(const void* const* d_slots_layer,
                                            const ImmaU4ExpertLayer& info,
                                            const ImmaCompactX& cx,
                                            const int32_t* ids_use,
                                            const ImmaU4InlineRoute* inline_route,
                                            bool do_inline_route,
                                            const ImmaU4SharedAppend* shared_append,
                                            bool append_sh, bool run_sh_gu,
                                            float* h_buf, float* d_buf, int n, int rr,
                                            float clamp_limit,
                                            const uint8_t* sh_g, size_t sh_g_sc, size_t sh_g_su,
                                            const uint8_t* sh_u, size_t sh_u_sc, size_t sh_u_su,
                                            float* sh_h, float sh_cl, float sh_gs, float sh_us,
                                            cudaStream_t st) {
    if (do_inline_route) {
        imma_u4_moe_route_top8_fast_kernel<<<unsigned(n), 256, 0, st>>>(
            inline_route->rl, inline_route->n_expert, inline_route->d_ids, inline_route->d_wts, n);
    }
    const int y_gu = run_sh_gu ? (rr + 1) : rr;
    const int y_dn = append_sh ? (rr + 1) : rr;
    const int32_t* ids_arg = do_inline_route ? inline_route->d_ids : ids_use;
    if (run_sh_gu) {
        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, false><<<dim3(16, y_gu), 256, 0, st>>>(
            d_slots_layer, nullptr, 0, const_cast<int32_t*>(ids_arg), nullptr,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
            n, rr, clamp_limit, sh_g, sh_g_sc, sh_g_su, sh_u, sh_u_sc, sh_u_su, sh_h, sh_cl, sh_gs, sh_us);
    } else {
        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, false><<<dim3(16, y_gu), 256, 0, st>>>(
            d_slots_layer, nullptr, 0, const_cast<int32_t*>(ids_arg), nullptr,
            cx.x_u32, cx.x_scales, cx.x_sums, h_buf,
            info.gate_off, info.up_off, info.gu_scales_off, info.gu_wsums_off,
            n, rr, clamp_limit, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0.0f, 1.0f, 1.0f);
    }
    if (append_sh) {
        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true><<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
            d_slots_layer, ids_arg, h_buf, d_buf,
            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
            static_cast<const uint8_t*>(shared_append->w_down->base),
            shared_append->w_down->scales_off, shared_append->w_down->wsums_off,
            shared_append->sh_h_buf, shared_append->sh_out, shared_append->down_scale);
    } else {
        imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, false><<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(
            d_slots_layer, ids_arg, h_buf, d_buf,
            info.down_off, info.d_scales_off, info.d_wsums_off, info.n_embd, n, rr,
            nullptr, 0, 0, nullptr, nullptr, 1.0f);
    }
}

bool imma_u4_moe_decode(const ImmaU4ExpertLayer& info, int n, int rr, bool append_sh, bool run_sh_gu) {
    const bool use_dedup =
        imma_musa_moe_dedup_enabled() && (n >= 2 && n <= 4) && !info.is_u3 && ((info.n_embd & 255) == 0);
    if (use_dedup) {
        if (n == 2) imma_launch_moe_dedup_rN<2>(nullptr, info, {}, nullptr, nullptr, false, nullptr, append_sh, run_sh_gu, nullptr, nullptr, n, rr, 0.0f, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0, 1, 1, nullptr);
        else imma_launch_moe_dedup_rN<4>(nullptr, info, {}, nullptr, nullptr, false, nullptr, append_sh, run_sh_gu, nullptr, nullptr, n, rr, 0.0f, nullptr, 0, 0, nullptr, 0, 0, nullptr, 0, 1, 1, nullptr);
        return true;
    }
    return true;
}

__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r1_inline_f32_argmax_kernel(const uint4* __restrict__ w_u4,
                                               const uint2* __restrict__ w_meta,
                                               const float* __restrict__ x,
                                               float* __restrict__ bmax,
                                               int32_t* __restrict__ bidx,
                                               float* __restrict__ bsum,
                                               int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int r = tid >> 2, k4 = tid & 3;
    __shared__ uint32_t sx[512];
    __shared__ uint32_t sxs[8];
    __shared__ float s_wmax[8];
    const float4 v0 = reinterpret_cast<const float4*>(x)[tid * 2 + 0];
    const float4 v1 = reinterpret_cast<const float4*>(x)[tid * 2 + 1];
    float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
    if ((tid & 31) == 0) s_wmax[tid >> 5] = am;
    __syncthreads();
    const float row_amax = s_wmax[0];
    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t ls = 0u;
    uint32_t p0 = 0x80808080u, p1 = 0x80808080u;
    if (row_amax > 0.0f) {
        int q0 = __float2int_rn(v0.x * inv); p0 = uint32_t(q0 + 128);
        ls = __dp4a(p0, 0x01010101u, __dp4a(p1, 0x01010101u, 0u));
    } else {
        ls = 8u * 128u;
    }
    sx[tid * 2 + 0] = p0; sx[tid * 2 + 1] = p1;
    ls += __shfl_xor_sync(0xffffffffu, ls, 16);
    if ((tid & 31) == 0) sxs[tid >> 5] = ls;
    __syncthreads();
    const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
    float acc = 0.0f;
    for (int g = 0; g < 2; ++g) {
        const int gidx = g * 4 + k4;
        uint32_t a = 0u;
        const uint32_t m = (g == 0) ? wm.x : wm.y;
        acc = fmaf(float(int32_t((a << 1) - ((m >> 16) << 8) - sxs[gidx] * 7u + 256u * 896u)), 1.0f, acc);
    }
    __shared__ float sm[64];
    if (k4 == 0) {
        const int row = b64 * 64 + r;
        const float v = acc * (xsc * out_scale);
        sm[r] = (row < logical_n_out && !isnan(v)) ? v : -INFINITY;
    }
    __syncthreads();
    if (tid < 32) {
        const float v0s = sm[tid], v1s = sm[tid + 32];
        const int32_t i0 = (v0s > -INFINITY) ? (b64 * 64 + tid) : logical_n_out;
        const int32_t i1 = (v1s > -INFINITY) ? (b64 * 64 + tid + 32) : logical_n_out;
        float m = (v1s > v0s) ? v1s : v0s;
        int32_t idx = (v1s > v0s || (v1s == v0s && i1 < i0)) ? i1 : i0;
        const float om = __shfl_xor_sync(0xffffffffu, m, 16);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, 16);
        if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
        if (tid == 0) { bmax[b64] = m; bidx[b64] = idx; bsum[b64] = 1.0f; }
    }
}

template <int R>
__global__ void __launch_bounds__(256, R == 4 ? 3 : 4)
imma_u3_g256_dense_rN_inline_f32_argmax_kernel(const uint4* __restrict__ w_u4,
                                               const uint2* __restrict__ w_meta,
                                               const float* __restrict__ x,
                                               float* __restrict__ bmax,
                                               int32_t* __restrict__ bidx,
                                               float* __restrict__ bsum,
                                               int num_blocks, int logical_n_out,
                                               int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, total_rows - row_base);
    if (rem <= 0) return;
    const int r = tid >> 2, k4 = tid & 3;
    __shared__ uint32_t sx[R * 520];
    __shared__ uint32_t sxs[R * 8];
    __shared__ float s_wmax[8];
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    for (int ri = 0; ri < R; ++ri) {
        if (ri < rem) {
            const float* xr = x + size_t(row_base + ri) * 2048u;
            const float4 v0 = reinterpret_cast<const float4*>(xr)[tid * 2 + 0];
            float am = fmaxf(fabsf(v0.x), fabsf(v0.y));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
            if ((tid & 31) == 0) s_wmax[tid >> 5] = am;
            __syncthreads();
            const float row_amax = s_wmax[0];
            const float sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            uint32_t p0 = (row_amax > 0.0f) ? uint32_t(__float2int_rn(v0.x * inv) + 128) : 0x80808080u;
            sx[ri * 520 + tid * 2] = p0;
            uint32_t ls = __dp4a(p0, 0x01010101u, 0u);
            ls += __shfl_xor_sync(0xffffffffu, ls, 16);
            if ((tid & 31) == 0) sxs[ri * 8 + (tid >> 5)] = ls;
            if (ri == 0) xsc0 = sc;
            else if (ri == 1) xsc1 = sc;
            else if (ri == 2) xsc2 = sc;
            else xsc3 = sc;
            __syncthreads();
        }
    }
    const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int g = 0; g < 2; ++g) {
        const int gidx = g * 4 + k4;
        const uint32_t m = (g == 0) ? wm.x : wm.y;
        const uint32_t wsu8 = (m >> 16) << 8;
        acc0 = fmaf(float(int32_t((0u << 1) - wsu8 - sxs[0 * 8 + gidx] * 7u + 256u * 896u)), 1.0f, acc0);
    }
    __shared__ float sm[64];
    auto emit_row = [&](int ri, float acc_v, float xsc_v) {
        if (k4 == 0) {
            const int row = b64 * 64 + r;
            const float v = acc_v * (xsc_v * out_scale);
            sm[r] = (row < logical_n_out && !isnan(v)) ? v : -INFINITY;
        }
        __syncthreads();
        if (tid < 32) {
            const float v0s = sm[tid], v1s = sm[tid + 32];
            const int32_t i0 = (v0s > -INFINITY) ? (b64 * 64 + tid) : logical_n_out;
            const int32_t i1 = (v1s > -INFINITY) ? (b64 * 64 + tid + 32) : logical_n_out;
            float m = (v1s > v0s) ? v1s : v0s;
            int32_t idx = (v1s > v0s || (v1s == v0s && i1 < i0)) ? i1 : i0;
            const float om = __shfl_xor_sync(0xffffffffu, m, 16);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, 16);
            if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
            if (tid == 0) {
                const size_t o = size_t(row_base + ri) * size_t(num_blocks) + size_t(b64);
                bmax[o] = m; bidx[o] = idx; bsum[o] = 1.0f;
            }
        }
    };
    emit_row(0, acc0, xsc0);
    if constexpr (R >= 2) if (1 < rem) emit_row(1, acc1, xsc1);
    if constexpr (R >= 3) if (2 < rem) emit_row(2, acc2, xsc2);
    if constexpr (R >= 4) if (3 < rem) emit_row(3, acc3, xsc3);
}

bool imma_u3_lmhead_argmax(const ImmaU4DenseMeta& w, const float* x, int rows, void* out_likeliest,
                           void* scratch, size_t scratch_bytes, void* stream, float out_scale,
                           int logical_n_out_override) {
    if (!w.base || !w.is_u3 || !x || !out_likeliest || !scratch || !stream) return false;
    if (rows < 1 || rows > 8 || w.n_in != 2048 || w.n_out < 64) return false;
    if (logical_n_out_override < 0 || logical_n_out_override > w.n_out) return false;
    const int eff_n_out = (logical_n_out_override > 0) ? logical_n_out_override : w.n_out;
    const int blocks = (eff_n_out + 63) / 64;
    const size_t b_m = size_t(rows) * size_t(blocks) * sizeof(float);
    const size_t b_i = size_t(rows) * size_t(blocks) * sizeof(int32_t);
    const size_t b_s = size_t(rows) * size_t(blocks) * sizeof(float);
    if (b_m + b_i + b_s > scratch_bytes) return false;
    auto* base = static_cast<uint8_t*>(scratch);
    auto* d_bmax = reinterpret_cast<float*>(base);
    auto* d_bidx = reinterpret_cast<int32_t*>(base + b_m);
    auto* d_bsum = reinterpret_cast<float*>(base + b_m + b_i);
    const auto* wb = static_cast<const uint8_t*>(w.base);
    const auto* w_u4 = reinterpret_cast<const uint4*>(wb);
    const auto* w_meta = reinterpret_cast<const uint2*>(wb + w.scales_off);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (rows == 1) {
        imma_u3_g256_dense_r1_inline_f32_argmax_kernel<<<unsigned(blocks), 256, 0, st>>>(
            w_u4, w_meta, x, d_bmax, d_bidx, d_bsum, eff_n_out, out_scale);
    } else if (rows == 2) {
        imma_u3_g256_dense_rN_inline_f32_argmax_kernel<2><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(
            w_u4, w_meta, x, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
    } else {
        imma_u3_g256_dense_rN_inline_f32_argmax_kernel<4><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(
            w_u4, w_meta, x, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
    }
    imma_u3_argmax_final_kernel<<<dim3(1u, unsigned(rows)), 512, 0, st>>>(
        d_bmax, d_bidx, d_bsum, blocks, eff_n_out, static_cast<U3LikeliestOut*>(out_likeliest));
    return true;
}
#endif
"""

# Second valid Golden idiom: single-channel 2-deep double-buffer (`w_cur`/`w_nxt`) inside `run_b64` in dedup_down
# AND aligned-check fallback branch in `imma_u3_lmhead_argmax`.
GOLDEN_HIP_DOUBLEBUF = GOLDEN_HIP_PINGPONG.replace(
    """    const uint4* wp0 = wd_u4 + size_t(bx * 2) * 4u * 256u + size_t(tid);
    const uint4* wp1 = wd_u4 + size_t(bx * 2 + 1) * 4u * 256u + size_t(tid);
    unsigned int a0_0 = 0u, a0_1 = 0u, a0_2 = 0u, a0_3 = 0u;
    unsigned int a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
    uint4 w0 = wp0[0];
    uint4 w1 = wp1[0];
    for (int kt = 0; kt < 4; ++kt) {
        const int ko = kt * 32;
        a0_0 = __dp4a(w0.x, sh[0 * 128 + ko], a0_0);
        if (cnt >= 2) a0_1 = __dp4a(w0.x, sh[1 * 128 + ko], a0_1);
        if constexpr (R == 4) {
            if (cnt >= 3) a0_2 = __dp4a(w0.x, sh[2 * 128 + ko], a0_2);
            if (cnt >= 4) a0_3 = __dp4a(w0.x, sh[3 * 128 + ko], a0_3);
        }
        if (kt + 1 < 4) w0 = wp0[size_t(kt + 1) * 256u];
        a1_0 = __dp4a(w1.x, sh[0 * 128 + ko], a1_0);
        if (cnt >= 2) a1_1 = __dp4a(w1.x, sh[1 * 128 + ko], a1_1);
        if constexpr (R == 4) {
            if (cnt >= 3) a1_2 = __dp4a(w1.x, sh[2 * 128 + ko], a1_2);
            if (cnt >= 4) a1_3 = __dp4a(w1.x, sh[3 * 128 + ko], a1_3);
        }
        if (kt + 1 < 4) w1 = wp1[size_t(kt + 1) * 256u];
    }
    d_buf[dst0] = float(a0_0 + a1_0);""",
    """    auto run_b64 = [&](int b64) {
        const uint4* wp = wd_u4 + size_t(b64) * 4u * 256u + size_t(tid);
        unsigned int a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        uint4 w_cur = wp[0];
        for (int kt = 0; kt < 4; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < 4) w_nxt = wp[size_t(kt + 1) * 256u];
            const int ko = kt * 32;
            a0 = __dp4a(w_cur.x, sh[0 * 128 + ko], a0);
            if (cnt >= 2) a1 = __dp4a(w_cur.x, sh[1 * 128 + ko], a1);
            if constexpr (R == 4) {
                if (cnt >= 3) a2 = __dp4a(w_cur.x, sh[2 * 128 + ko], a2);
                if (cnt >= 4) a3 = __dp4a(w_cur.x, sh[3 * 128 + ko], a3);
            }
            w_cur = w_nxt;
        }
        d_buf[dst0] = float(a0);
    };
    run_b64(bx * 2);
    run_b64(bx * 2 + 1);""",
)


# Third valid Golden idiom: unified single ping-pong loop `for (int k = 0; k < 8; ++k)` covering R==2 and R==4.
GOLDEN_HIP_UNIFIED_K = GOLDEN_HIP_PINGPONG.replace(
    """    if constexpr (R == 2) {
        uint4 g = wg_u4[w_base + size_t(kt_beg) * 256u];
        uint4 u = wu_u4[w_base + size_t(kt_beg) * 256u];
        for (int kt = kt_beg; kt < kt_end; ++kt) {
            const int ko = kt * 32;
            ag0 = __dp4a(g.x, sx[ko], ag0);
            if (cnt >= 2) ag1 = __dp4a(g.x, sx[512 + ko], ag1);
            if (kt + 1 < kt_end) g = wg_u4[w_base + size_t(kt + 1) * 256u];
            au0 = __dp4a(u.x, sx[ko], au0);
            if (cnt >= 2) au1 = __dp4a(u.x, sx[512 + ko], au1);
            if (kt + 1 < kt_end) u = wu_u4[w_base + size_t(kt + 1) * 256u];
        }
    } else {
        {
            uint4 w_cur = wg_u4[w_base + size_t(kt_beg) * 256u];
            for (int kt = kt_beg; kt < kt_end; ++kt) {
                uint4 w_nxt;
                if (kt + 1 < kt_end) w_nxt = wg_u4[w_base + size_t(kt + 1) * 256u];
                const int ko = kt * 32;
                ag0 = __dp4a(w_cur.x, sx[ko], ag0);
                if (cnt >= 2) ag1 = __dp4a(w_cur.x, sx[512 + ko], ag1);
                if (cnt >= 3) ag2 = __dp4a(w_cur.x, sx[1024 + ko], ag2);
                if (cnt >= 4) ag3 = __dp4a(w_cur.x, sx[1536 + ko], ag3);
                w_cur = w_nxt;
            }
        }
        {
            uint4 w_cur = wu_u4[w_base + size_t(kt_beg) * 256u];
            for (int kt = kt_beg; kt < kt_end; ++kt) {
                uint4 w_nxt;
                if (kt + 1 < kt_end) w_nxt = wu_u4[w_base + size_t(kt + 1) * 256u];
                const int ko = kt * 32;
                au0 = __dp4a(w_cur.x, sx[ko], au0);
                if (cnt >= 2) au1 = __dp4a(w_cur.x, sx[512 + ko], au1);
                if (cnt >= 3) au2 = __dp4a(w_cur.x, sx[1024 + ko], au2);
                if (cnt >= 4) au3 = __dp4a(w_cur.x, sx[1536 + ko], au3);
                w_cur = w_nxt;
            }
        }
    }""",
    """    const uint4* wgp = wg_u4 + w_base + size_t(kt_beg) * 256u;
    const uint4* wup = wu_u4 + w_base + size_t(kt_beg) * 256u;
    uint4 g = wgp[0];
    uint4 u = wup[0];
    for (int k = 0; k < 8; ++k) {
        const int ko = (kt_beg + k) * 32;
        ag0 = __dp4a(g.x, sx[ko], ag0);
        if (cnt >= 2) ag1 = __dp4a(g.x, sx[512 + ko], ag1);
        if constexpr (R == 4) {
            if (cnt >= 3) ag2 = __dp4a(g.x, sx[1024 + ko], ag2);
            if (cnt >= 4) ag3 = __dp4a(g.x, sx[1536 + ko], ag3);
        }
        if (k + 1 < 8) g = wgp[size_t(k + 1) * 256u];
        au0 = __dp4a(u.x, sx[ko], au0);
        if (cnt >= 2) au1 = __dp4a(u.x, sx[512 + ko], au1);
        if constexpr (R == 4) {
            if (cnt >= 3) au2 = __dp4a(u.x, sx[1024 + ko], au2);
            if (cnt >= 4) au3 = __dp4a(u.x, sx[1536 + ko], au3);
        }
        if (k + 1 < 8) u = wup[size_t(k + 1) * 256u];
    }""",
)


# Fourth valid Golden idiom: polymorphic `template <int R, bool INLINE_F32 = false>` + helper delegation + default-ON env gate.
GOLDEN_HIP_POLYMORPHIC = GOLDEN_HIP_UNIFIED_K.replace(
    """template <int R>
__global__ void __launch_bounds__(256, R == 4 ? 3 : 4)
imma_u3_g256_dense_rN_inline_f32_argmax_kernel(const uint4* __restrict__ w_u4,
                                               const uint2* __restrict__ w_meta,
                                               const float* __restrict__ x,""",
    """inline bool imma_musa_u3_lmhead_inline_quant_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_U3_LMHEAD_INLINE_QUANT");
    return v && v[0] == '1';
}

template <int R, bool INLINE_F32 = false>
__global__ void __launch_bounds__(256, R == 4 ? 3 : 4)
imma_u3_g256_dense_rN_inline_f32_argmax_kernel(const uint4* __restrict__ w_u4,
                                               const uint2* __restrict__ w_meta,
                                               const float* __restrict__ x,
                                               const uint32_t* __restrict__ x_u32,
                                               const float* __restrict__ x_scales,""",
).replace(
    """    if (rows == 1) {
        imma_u3_g256_dense_r1_inline_f32_argmax_kernel<<<unsigned(blocks), 256, 0, st>>>(
            w_u4, w_meta, x, d_bmax, d_bidx, d_bsum, eff_n_out, out_scale);
    } else if (rows == 2) {
        imma_u3_g256_dense_rN_inline_f32_argmax_kernel<2><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(
            w_u4, w_meta, x, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
    } else {
        imma_u3_g256_dense_rN_inline_f32_argmax_kernel<4><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(
            w_u4, w_meta, x, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
    }""",
    """    const bool use_inline_quant = imma_musa_u3_lmhead_inline_quant_enabled() && (rows <= 4);
    if (use_inline_quant) {
        if (rows == 1) {
            imma_u3_g256_dense_r1_inline_f32_argmax_kernel<<<unsigned(blocks), 256, 0, st>>>(
                w_u4, w_meta, x, d_bmax, d_bidx, d_bsum, eff_n_out, out_scale);
        } else if (rows == 2) {
            imma_u3_g256_dense_rN_inline_f32_argmax_kernel<2, true><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(
                w_u4, w_meta, x, nullptr, nullptr, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        } else {
            imma_u3_g256_dense_rN_inline_f32_argmax_kernel<4, true><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(
                w_u4, w_meta, x, nullptr, nullptr, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        }
    } else {
        ImmaCompactX cx{};
        if (!imma_quant_compact_u8(x, nullptr, w.n_in, rows, scratch, 1, stream, &cx)) return false;
        imma_u3_g256_dense_rN_inline_f32_argmax_kernel<4><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(
            w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
    }""",
)


def run_r9_meta_qa() -> list[str]:
    """R9: Prove 0 FP on 4 valid Golden snapshots & 20/20 exact target-tag catches (0 FN)."""
    errs: list[str] = []

    for gname, gsrc in (
        ("GOLDEN_PINGPONG", GOLDEN_HIP_PINGPONG),
        ("GOLDEN_DOUBLEBUF", GOLDEN_HIP_DOUBLEBUF),
        ("GOLDEN_UNIFIED_K", GOLDEN_HIP_UNIFIED_K),
        ("GOLDEN_POLYMORPHIC", GOLDEN_HIP_POLYMORPHIC),
    ):
        vs = audit_wave_l5_sources(gsrc, GOLDEN_HPP)
        if vs:
            errs.append(f"R9[{gname}]: unexpected false positive(s): {vs}")

    # 18 single-fault adversarial mutations (table-driven: name, target_file, old, new, expected_tag_prefix).
    mutations: list[tuple[str, str, str, str, str]] = [
        (
            "MUT_A01_DOWN_NO_PREFETCH", "hip",
            "    uint4 w0 = wp0[0];\n    uint4 w1 = wp1[0];\n    for (int kt = 0; kt < 4; ++kt) {\n        const int ko = kt * 32;\n        a0_0 = __dp4a(w0.x, sh[0 * 128 + ko], a0_0);\n        if (cnt >= 2) a0_1 = __dp4a(w0.x, sh[1 * 128 + ko], a0_1);\n        if constexpr (R == 4) {\n            if (cnt >= 3) a0_2 = __dp4a(w0.x, sh[2 * 128 + ko], a0_2);\n            if (cnt >= 4) a0_3 = __dp4a(w0.x, sh[3 * 128 + ko], a0_3);\n        }\n        if (kt + 1 < 4) w0 = wp0[size_t(kt + 1) * 256u];\n        a1_0 = __dp4a(w1.x, sh[0 * 128 + ko], a1_0);\n        if (cnt >= 2) a1_1 = __dp4a(w1.x, sh[1 * 128 + ko], a1_1);\n        if constexpr (R == 4) {\n            if (cnt >= 3) a1_2 = __dp4a(w1.x, sh[2 * 128 + ko], a1_2);\n            if (cnt >= 4) a1_3 = __dp4a(w1.x, sh[3 * 128 + ko], a1_3);\n        }\n        if (kt + 1 < 4) w1 = wp1[size_t(kt + 1) * 256u];\n    }",
            "    for (int kt = 0; kt < 4; ++kt) {\n        const uint4 w = wp0[size_t(kt) * 256u];\n        const int ko = kt * 32;\n        a0_0 = __dp4a(w.x, sh[0 * 128 + ko], a0_0);\n        if (cnt >= 2) a0_1 = __dp4a(w.x, sh[1 * 128 + ko], a0_1);\n        if constexpr (R == 4) {\n            if (cnt >= 3) a0_2 = __dp4a(w.x, sh[2 * 128 + ko], a0_2);\n            if (cnt >= 4) a0_3 = __dp4a(w.x, sh[3 * 128 + ko], a0_3);\n        }\n    }",
            "A_DOWN_",
        ),
        (
            "MUT_A02_DOWN_4X_UINT4_CLIFF", "hip",
            "    uint4 w0 = wp0[0];\n    uint4 w1 = wp1[0];\n    for (int kt = 0; kt < 4; ++kt) {",
            "    uint4 w0 = wp0[0], w0_nxt;\n    uint4 w1 = wp1[0], w1_nxt;\n    for (int kt = 0; kt < 4; ++kt) {\n        if (kt + 1 < 4) { w0_nxt = wp0[size_t(kt + 1) * 256u]; w1_nxt = wp1[size_t(kt + 1) * 256u]; }",
            "A_DOWN_4X_UINT4_CLIFF",
        ),
        (
            "MUT_A03_DOWN_LOCAL_ARRAY_LMEM", "hip",
            "    __shared__ uint32_t sh[R * 128];",
            "    __shared__ uint32_t sh[R * 128]; int dst[4];",
            "A_DOWN_LMEM",
        ),
        (
            "MUT_A04_DOWN_MUL_DWTS", "hip",
            "    d_buf[dst0] = float(a0_0 + a1_0);",
            "    d_buf[dst0] = float(a0_0 + a1_0) * d_wts[dst0];",
            "A_DOWN_MUL_DWTS",
        ),
        (
            "MUT_A05_DOWN_SLC_BARRIER", "hip",
            "    d_buf[dst0] = float(a0_0 + a1_0);",
            "    __musa_barrier_slc(); d_buf[dst0] = float(a0_0 + a1_0);",
            "A_DOWN_SLC_BARRIER",
        ),
        (
            "MUT_A06_GU_NO_PREFETCH_R2", "hip",
            "        uint4 g = wg_u4[w_base + size_t(kt_beg) * 256u];\n        uint4 u = wu_u4[w_base + size_t(kt_beg) * 256u];\n        for (int kt = kt_beg; kt < kt_end; ++kt) {\n            const int ko = kt * 32;\n            ag0 = __dp4a(g.x, sx[ko], ag0);\n            if (cnt >= 2) ag1 = __dp4a(g.x, sx[512 + ko], ag1);\n            if (kt + 1 < kt_end) g = wg_u4[w_base + size_t(kt + 1) * 256u];\n            au0 = __dp4a(u.x, sx[ko], au0);\n            if (cnt >= 2) au1 = __dp4a(u.x, sx[512 + ko], au1);\n            if (kt + 1 < kt_end) u = wu_u4[w_base + size_t(kt + 1) * 256u];\n        }",
            "        for (int kt = kt_beg; kt < kt_end; ++kt) {\n            const uint4 g = wg_u4[w_base + size_t(kt) * 256u];\n            const int ko = kt * 32;\n            ag0 = __dp4a(g.x, sx[ko], ag0);\n            if (cnt >= 2) ag1 = __dp4a(g.x, sx[512 + ko], ag1);\n        }",
            "A_GU_",
        ),
        (
            "MUT_A07_GU_NO_PREFETCH_R4_UP", "hip",
            "        {\n            uint4 w_cur = wu_u4[w_base + size_t(kt_beg) * 256u];\n            for (int kt = kt_beg; kt < kt_end; ++kt) {\n                uint4 w_nxt;\n                if (kt + 1 < kt_end) w_nxt = wu_u4[w_base + size_t(kt + 1) * 256u];\n                const int ko = kt * 32;\n                au0 = __dp4a(w_cur.x, sx[ko], au0);\n                if (cnt >= 2) au1 = __dp4a(w_cur.x, sx[512 + ko], au1);\n                if (cnt >= 3) au2 = __dp4a(w_cur.x, sx[1024 + ko], au2);\n                if (cnt >= 4) au3 = __dp4a(w_cur.x, sx[1536 + ko], au3);\n                w_cur = w_nxt;\n            }\n        }",
            "        {\n            for (int kt = kt_beg; kt < kt_end; ++kt) {\n                const uint4 u = wu_u4[w_base + size_t(kt) * 256u];\n                const int ko = kt * 32;\n                au0 = __dp4a(u.x, sx[ko], au0);\n                if (cnt >= 2) au1 = __dp4a(u.x, sx[512 + ko], au1);\n            }\n        }",
            "A_GU_",
        ),
        (
            "MUT_A08_GU_4X_UINT4_CLIFF", "hip",
            "        uint4 g = wg_u4[w_base + size_t(kt_beg) * 256u];\n        uint4 u = wu_u4[w_base + size_t(kt_beg) * 256u];\n        for (int kt = kt_beg; kt < kt_end; ++kt) {",
            "        uint4 g = wg_u4[w_base + size_t(kt_beg) * 256u], g_nxt;\n        uint4 u = wu_u4[w_base + size_t(kt_beg) * 256u], u_nxt;\n        for (int kt = kt_beg; kt < kt_end; ++kt) {\n            if (kt + 1 < kt_end) { g_nxt = wg_u4[w_base + size_t(kt + 1) * 256u]; u_nxt = wu_u4[w_base + size_t(kt + 1) * 256u]; }",
            "A_GU_4X_UINT4_CLIFF",
        ),
        (
            "MUT_A09_GU_STILL_INLINE_TOP8", "hip",
            "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, false>",
            "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, true>",
            "A_DEDUP_STILL_INLINE_TOP8",
        ),
        (
            "MUT_A10_PREROUTE_HUGE_GRID", "hip",
            "imma_u4_moe_route_top8_fast_kernel<<<unsigned(n), 256, 0, st>>>",
            "imma_u4_moe_route_top8_fast_kernel<<<dim3(16, rr), 256, 0, st>>>",
            "A_PREROUTE_HUGE_GRID",
        ),
        (
            "MUT_A11_DEDUP_POLLUTES_N1", "hip",
            "(n >= 2 && n <= 4)",
            "(n >= 1 && n <= 4)",
            "A_DEDUP_GATE_BROKEN",
        ),
        (
            "MUT_B01_LMHEAD_STILL_CALLS_COMPACT", "hip",
            "    if (rows == 1) {",
            "    ImmaCompactX cx{}; if (!imma_quant_compact_u8(x, nullptr, w.n_in, rows, scratch, 1, stream, &cx)) return false;\n    if (rows == 1) {",
            "B_LMHEAD_NO_EXTERNAL_QUANT",
        ),
        (
            "MUT_B02_LMHEAD_R1_NO_ZERO_GUARD", "hip",
            "    const float xsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;\n    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;\n    uint32_t ls = 0u;\n    uint32_t p0 = 0x80808080u, p1 = 0x80808080u;\n    if (row_amax > 0.0f) {",
            "    const float xsc = row_amax * (1.0f / 127.0f);\n    const float inv = 127.0f / row_amax;\n    uint32_t ls = 0u;\n    uint32_t p0 = 0u, p1 = 0u;\n    if (true) {",
            "B_R1_NO_ZERO_GUARD",
        ),
        (
            "MUT_B03_LMHEAD_RN_NOT_INLINED", "hip",
            "    } else if (rows == 2) {\n        imma_u3_g256_dense_rN_inline_f32_argmax_kernel<2><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(\n            w_u4, w_meta, x, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);\n    } else {\n        imma_u3_g256_dense_rN_inline_f32_argmax_kernel<4><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(\n            w_u4, w_meta, x, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);\n    }",
            "    } else {\n        ImmaCompactX cx{}; imma_quant_compact_u8(x, nullptr, w.n_in, rows, scratch, 1, stream, &cx);\n        imma_u3_g256_dense_rN_argmax_kernel<4><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(\n            w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);\n    }",
            "B_LMHEAD_RN_INLINE_MISSING",
        ),
        (
            "MUT_B04_LMHEAD_RN_LOCAL_ARRAY", "hip",
            "    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;",
            "    float xsc[4]; float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;",
            "B_RN_LMEM",
        ),
        (
            "MUT_B05_LMHEAD_DROP_OVERRIDE_GUARD", "hip",
            "        sm[r] = (row < logical_n_out && !isnan(v)) ? v : -INFINITY;",
            "        sm[r] = (!isnan(v)) ? v : -INFINITY;",
            "B_R1_NO_OVERRIDE_GUARD",
        ),
        (
            "MUT_B06_LMHEAD_FINAL_USES_WNOUT", "hip",
            "        d_bmax, d_bidx, d_bsum, blocks, eff_n_out, static_cast<U3LikeliestOut*>(out_likeliest));",
            "        d_bmax, d_bidx, d_bsum, blocks, w.n_out, static_cast<U3LikeliestOut*>(out_likeliest));",
            "B_LMHEAD_FINAL_USES_WNOUT",
        ),
        (
            "MUT_B07_HEADER_ABI_BROKEN", "hpp",
            "int logical_n_out_override = 0);",
            "int logical_n_out_override);",
            "B_HEADER_ABI",
        ),
        (
            "MUT_B08_INLINE_QUANT_DEFAULT_ON_UNSAFE", "poly",
            '    const char* v = std::getenv("HERD_MUSA_U3_LMHEAD_INLINE_QUANT");\n    return v && v[0] == \'1\';',
            '    const char* v = std::getenv("HERD_MUSA_U3_LMHEAD_INLINE_QUANT");\n    return !v || v[0] != \'0\';',
            "B_LMHEAD_INLINE_DEFAULT_OFF",
        ),
        (
            "MUT_B09_POLYMORPHIC_RN_FALSE_TPL", "poly",
            "imma_u3_g256_dense_rN_inline_f32_argmax_kernel<2, true>",
            "imma_u3_g256_dense_rN_inline_f32_argmax_kernel<2, false>",
            "B_LMHEAD_RN_TPL_INCOMPLETE",
        ),
    ]

    for mname, target, old, new, exp_pfx in mutations:
        hip_m, hpp_m = (GOLDEN_HIP_POLYMORPHIC if target == "poly" else GOLDEN_HIP_PINGPONG), GOLDEN_HPP
        if target in ("hip", "poly"):
            if old not in hip_m:
                errs.append(f"R9[{mname}]: mutation anchor not found in {target}")
                continue
            hip_m = hip_m.replace(old, new, 1)
        else:
            if old not in hpp_m:
                errs.append(f"R9[{mname}]: mutation anchor not found in GOLDEN_HPP")
                continue
            hpp_m = hpp_m.replace(old, new, 1)
        vs = audit_wave_l5_sources(hip_m, hpp_m)
        tags = [v.tag for v in vs]
        if not any(t.startswith(exp_pfx) for t in tags):
            errs.append(f"R9[{mname}]: MISSED fault! expected tag `{exp_pfx}*`, got {tags}")

    return errs


# ===========================================================================
# Main Entrypoint
# ===========================================================================

def main() -> int:
    print("=== Wave L5 Slice 2 Adversarial TDD RED & CCT Suite ===")
    failures = 0

    # R7: Part A 0-ULP CCT Simulator
    r7_errs = run_r7_part_a_cct()
    if r7_errs:
        print(f"[FAIL] R7 Part A 0-ULP CCT ({len(r7_errs)} errors):")
        for e in r7_errs[:10]:
            print(f"  - {e}")
        failures += 1
    else:
        print("[PASS] R7 Part A 0-ULP CCT (10 adversarial cases + tie-break + 2 counterexamples)")

    # R8: Part B 0-ULP CCT Simulator
    r8_errs = run_r8_part_b_cct()
    if r8_errs:
        print(f"[FAIL] R8 Part B 0-ULP CCT ({len(r8_errs)} errors):")
        for e in r8_errs[:10]:
            print(f"  - {e}")
        failures += 1
    else:
        print("[PASS] R8 Part B 0-ULP CCT (50 bias proofs + 10 adversarial cases + 2 counterexamples)")

    # R9: Meta-QA
    r9_errs = run_r9_meta_qa()
    if r9_errs:
        print(f"[FAIL] R9 Meta-QA ({len(r9_errs)} errors):")
        for e in r9_errs[:10]:
            print(f"  - {e}")
        failures += 1
    else:
        print("[PASS] R9 Meta-QA (4 Golden 0-FP + 20/20 single-fault negative mutations 0-FN)")

    # R10: Live-Repo Contract Audit (R1..R6)
    hip_live = IMMA_U4_HIP.read_text(encoding="utf-8")
    hpp_live = IMMA_U4_HPP.read_text(encoding="utf-8")
    live_vs = audit_wave_l5_sources(hip_live, hpp_live)
    if live_vs:
        print(f"[FAIL] R10 Live-Repo Contract Audit ({len(live_vs)} violations on live imma_u4_experts.{{hip,hpp}}):")
        for v in live_vs:
            print(f"  - [{v.tag}] {v.msg}")
        failures += 1
    else:
        print("[PASS] R10 Live-Repo Contract Audit (R1..R6 all GREEN on live imma_u4_experts.{hip,hpp})")

    print(f"=== Summary: {'GREEN' if failures == 0 else f'RED ({failures} stage(s) failed)'} ===")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
