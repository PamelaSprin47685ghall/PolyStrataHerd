#!/usr/bin/env python3
"""Wave M1B (O-22): Dual-GPU Split U3_g256 lm_head Adversarial TDD RED & 2^N CCT Suite.

Single-stream (eval W1 & window W2..W4) splits the 199 MiB Zero-LUT U3_g256 lm_head
across GPU0 ([0, half_blocks)) and GPU1 ([half_blocks, total_blocks)), merging via
16-byte U3SplitPartial over BAR2 P2P with strict mathematical equivalence to the
single-GPU full lm_head argmax.

Contract Coverage (ordered list R1..R4):
  R1: 16B alignas(16) U3SplitPartial + range/partial/single-CTA merge_peer kernels
      (under #if defined(__MUSA_BUILD__), block_start global idx, grid=1 anti-race,
       clock64 backoff + timeout + __threadfence_system, 0B LMEM).
  R2: Dual-GPU lazy GPU0 mirror + P2P BAR2 helpers + HERD_MUSA_SPLIT_LMHEAD default ON
      + Mystery-2 zero-leak auto-audit in sym_cleanup_all() & forbidden destroy APIs.
  R3: Single-stream-only gating in seams.cpp (eval & window only, !ep2_on && eff_picks),
      wkey[0] split_lmhead bit isolation without colliding with bits {1,2,4}, strict
      multi-stream exclusion (step3/step4/bgen_step/bgen_mtp_tiktok), and mandatory
      sym_lmhead_abort_gpu0_wait on stage1 failure rollback.
  R4: IEEE-754 float32 exact simulation + compact table-driven 2^N CCT matrix +
      5 falsifying behavioral counterexamples + 14 single-point Meta-QA mutations
      (0 FP on golden snapshot, 0 FN across all 14 negative mutations).
"""

from __future__ import annotations

import math
import pathlib
import re
import struct
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
TARGET_FILES = {
    "imma_hpp": REPO_ROOT / "features/grouped-moe/src/imma_u4_experts.hpp",
    "imma_hip": REPO_ROOT / "features/grouped-moe/src/imma_u4_experts.hip",
    "sym_hpp": REPO_ROOT / "features/grouped-moe/src/musa_sym_pp.hpp",
    "sym_hip": REPO_ROOT / "features/grouped-moe/src/musa_sym_pp.hip",
    "seams_cpp": REPO_ROOT / "features/grouped-moe/src/seams.cpp",
}


# ============================================================================
# Section 1: C++ / HIP Lexical & Structural Helpers
# ============================================================================

def strip_comments(src: str) -> str:
    """Remove C/C++ comments while preserving string/char literals and newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == '"' or c == "'":
            quote = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == quote:
                    break
        elif c == "/" and nxt == "/":
            i += 2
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
            out.append(c)
            i += 1
    return "".join(out)


def extract_brace_block(src: str, open_brace_idx: int) -> Tuple[str, int]:
    """Return substring from '{' to matching '}' inclusive and end index."""
    assert open_brace_idx < len(src) and src[open_brace_idx] == "{"
    depth = 0
    i = open_brace_idx
    n = len(src)
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
            quote = c
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return src[open_brace_idx : i + 1], i + 1
        i += 1
    raise ValueError("Unbalanced braces while parsing C++/HIP source")


def extract_paren_group(src: str, open_paren_idx: int) -> Tuple[str, int]:
    """Return substring from '(' to matching ')' inclusive and end index."""
    assert open_paren_idx < len(src) and src[open_paren_idx] == "("
    depth = 0
    i = open_paren_idx
    n = len(src)
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
            quote = c
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return src[open_paren_idx : i + 1], i + 1
        i += 1
    raise ValueError("Unbalanced parentheses while parsing C++/HIP source")


def find_function_definitions(src_clean: str, func_name: str) -> List[Tuple[str, str, int]]:
    """Find all definitions of `func_name` -> list of (params_str, body_str, start_pos)."""
    results: List[Tuple[str, str, int]] = []
    # Match function name followed by '(' (not preceded by '.' or '->' or identifier char)
    pattern = re.compile(rf"(?<![\w.>:-])\b{re.escape(func_name)}\s*\(")
    for m in pattern.finditer(src_clean):
        # Reject call sites where token before func_name is 'return', '=', ',', '(', '!', etc.
        prefix_start = max(0, m.start() - 120)
        prefix = src_clean[prefix_start : m.start()].rstrip()
        if prefix.endswith(("return", "=", ",", "(", "!", "&&", "||", "?", ":", ";", "+")):
            # If preceded by ';' that could be the previous statement before return type;
            # check whether a return type or qualifier appears right before func_name.
            pass
        # A real definition has a return type/qualifier right before func_name (identifier, '*', '&', '>', ')')
        if not re.search(r"([A-Za-z_]\w*|\*|\&|>|\))\s*$", prefix):
            continue
        # Reject obvious control-flow or return call statements
        if re.search(r"\b(return|if|while|for|switch|else)\s*$", prefix):
            continue
        open_paren = m.end() - 1
        try:
            params, after_paren = extract_paren_group(src_clean, open_paren)
        except ValueError:
            continue
        tail = src_clean[after_paren:]
        # Skip optional qualifiers: const, noexcept, override, final, __attribute__, etc.
        q = re.match(r"^(?:\s*(?:const|noexcept(?:\([^)]*\))?|override|final|\b__host__\b|\b__device__\b))*", tail)
        idx = after_paren + (q.end() if q else 0)
        while idx < len(src_clean) and src_clean[idx].isspace():
            idx += 1
        if idx < len(src_clean) and src_clean[idx] == "{":
            try:
                body, _ = extract_brace_block(src_clean, idx)
            except ValueError:
                continue
            results.append((params, body, m.start()))
    return results


def is_inside_musa_build_guard(src_clean: str, pos: int) -> bool:
    """Track #if/#ifdef/#elif/#else/#endif stack to verify `pos` is under positive __MUSA_BUILD__."""
    # Each stack item: (is_musa_guard, currently_active_positive)
    stack: List[Tuple[bool, bool]] = []
    pos_re = re.compile(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__")
    neg_re = re.compile(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)|!\s*defined\s+__MUSA_BUILD__")

    offset = 0
    for line in src_clean.splitlines(keepends=True):
        if offset > pos:
            break
        s = line.lstrip()
        if s.startswith("#"):
            d = s[1:].lstrip()
            if re.match(r"^ifdef\s+__MUSA_BUILD__\b", d):
                stack.append((True, True))
            elif re.match(r"^ifndef\s+__MUSA_BUILD__\b", d):
                stack.append((True, False))
            elif re.match(r"^(?:ifdef|ifndef)\b", d):
                stack.append((False, False))
            elif re.match(r"^if\b", d):
                expr = d[2:]
                if pos_re.search(expr) and not neg_re.search(expr):
                    stack.append((True, True))
                elif neg_re.search(expr):
                    stack.append((True, False))
                else:
                    stack.append((False, False))
            elif re.match(r"^elif\b", d):
                expr = d[4:]
                if stack:
                    if pos_re.search(expr) and not neg_re.search(expr):
                        stack[-1] = (True, True)
                    elif neg_re.search(expr):
                        stack[-1] = (True, False)
                    else:
                        stack[-1] = (False, False)
            elif re.match(r"^else\b", d):
                if stack:
                    is_m, active = stack[-1]
                    stack[-1] = (is_m, (not active) if is_m else False)
            elif re.match(r"^endif\b", d):
                if stack:
                    stack.pop()
        offset += len(line)

    return any(is_m and active for is_m, active in stack)


def scan_local_stack_arrays(body: str) -> List[str]:
    """Detect non-__shared__ local stack array declarations (violates 0 B/thread LMEM)."""
    findings: List[str] = []
    # Strip `__shared__ union/struct { ... }` aggregate bodies so member arrays inside SMEM unions aren't misread as LMEM.
    cleaned = body
    while True:
        m_sh = re.search(r"__shared__\s+(?:union|struct)\b[^{;]*\{", cleaned)
        if not m_sh:
            break
        depth = 0
        end_i = m_sh.end() - 1
        for i in range(m_sh.end() - 1, len(cleaned)):
            if cleaned[i] == "{":
                depth += 1
            elif cleaned[i] == "}":
                depth -= 1
                if depth == 0:
                    end_i = i + 1
                    break
        cleaned = cleaned[: m_sh.start()] + " __shared__ int _smem_agg_; " + cleaned[end_i:]
    # Match statements like `float buf[32];` or `U3SplitPartial arr[4] = {};`
    # Exclude __shared__, static, constexpr, extern, typedef, using, return, template args.
    stmt_re = re.compile(
        r"(?:^|[;{}])\s*"
        r"(?P<quals>(?:(?:__shared__|__constant__|static|constexpr|const|volatile|unsigned|signed|struct)\s+)*)"
        r"(?P<type>[A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)\s+"
        r"(?P<name>[A-Za-z_]\w*)\s*\[\s*(?P<size>[^\]\n;]+)\s*\]\s*(?:=|;)",
        re.MULTILINE,
    )
    skip_types = {"return", "delete", "new", "sizeof", "alignof", "case", "else", "typedef", "using"}
    for m in stmt_re.finditer(cleaned):
        quals = m.group("quals")
        ty = m.group("type")
        name = m.group("name")
        size = m.group("size").strip()
        if ty in skip_types:
            continue
        if "__shared__" in quals or "__constant__" in quals or "static" in quals or "constexpr" in quals:
            continue
        findings.append(f"{ty} {name}[{size}]")
    return findings


def split_top_level_args(arg_str: str) -> List[str]:
    """Split comma-separated call arguments respecting nested (), {}, <>."""
    args: List[str] = []
    cur: List[str] = []
    p_depth = b_depth = a_depth = 0
    i = 0
    n = len(arg_str)
    while i < n:
        c = arg_str[i]
        if c == '"' or c == "'":
            q = c
            cur.append(c)
            i += 1
            while i < n:
                ch = arg_str[i]
                cur.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    cur.append(arg_str[i])
                    i += 1
                elif ch == q:
                    break
            continue
        if c == "(":
            p_depth += 1
        elif c == ")":
            p_depth = max(0, p_depth - 1)
        elif c == "{":
            b_depth += 1
        elif c == "}":
            b_depth = max(0, b_depth - 1)
        elif c == "<" and p_depth == 0 and b_depth == 0:
            a_depth += 1
        elif c == ">" and p_depth == 0 and b_depth == 0 and a_depth > 0:
            a_depth -= 1
        elif c == "," and p_depth == 0 and b_depth == 0 and a_depth == 0:
            args.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(c)
        i += 1
    if cur or args:
        tail = "".join(cur).strip()
        if tail:
            args.append(tail)
    return args


def extract_calls(body: str, callee_name: str) -> List[Tuple[str, List[str], int]]:
    """Find all call sites of `callee_name(...)` in `body` -> (full_args, arg_list, pos)."""
    calls: List[Tuple[str, List[str], int]] = []
    pat = re.compile(rf"(?<![\w.>:-])\b{re.escape(callee_name)}\s*\(")
    for m in pat.finditer(body):
        try:
            grp, _ = extract_paren_group(body, m.end() - 1)
        except ValueError:
            continue
        inner = grp[1:-1].strip()
        calls.append((inner, split_top_level_args(inner), m.start()))
    return calls


# ============================================================================
# Section 2: Contract Auditors (R1, R2, R3)
# ============================================================================

def audit_r1_u3_split_kernels(files: Dict[str, str]) -> List[str]:
    """R1: 16B U3SplitPartial + range/partial/single-CTA merge_peer kernels."""
    errs: List[str] = []
    hpp = strip_comments(files["imma_hpp"])
    hip = strip_comments(files["imma_hip"])

    # 1.1 U3SplitPartial struct with 16-byte alignment & 4 fields
    m_struct = re.search(
        r"\bstruct\s+(?:alignas\s*\(\s*16\s*\)|__align__\s*\(\s*16\s*\))\s+U3SplitPartial\s*\{",
        hpp,
    )
    if not m_struct:
        errs.append("R1.1: imma_u4_experts.hpp missing `struct alignas(16) U3SplitPartial`")
    else:
        sbody, _ = extract_brace_block(hpp, m_struct.end() - 1)
        for field_pat, label in [
            (r"\bfloat\s+max_val\b", "float max_val"),
            (r"\b(?:int32_t|int|uint32_t)\s+idx\b", "int32_t idx"),
            (r"\bfloat\s+sum_exp\b", "float sum_exp"),
            (r"\b(?:int32_t|int|uint32_t|float)\s+pad\w*\b", "4B pad field"),
        ]:
            if not re.search(field_pat, sbody):
                errs.append(f"R1.1: U3SplitPartial missing required field `{label}`")

    # 1.2 Header declarations
    for sym in (
        "imma_u3_lmhead_argmax_half_prequant",
        "imma_u3_lmhead_argmax_half_merge_peer",
    ):
        if not re.search(rf"\b{sym}\s*\(", hpp):
            errs.append(f"R1.2: imma_u4_experts.hpp missing declaration `{sym}`")

    # 1.3 Four required kernels + __MUSA_BUILD__ guard + 0 LMEM
    req_kernels = [
        "imma_u3_g256_dense_r1_argmax_range_kernel",
        "imma_u3_g256_dense_rN_argmax_range_kernel",
        "imma_u3_argmax_partial_kernel",
        "imma_u3_argmax_final_merge_peer_kernel",
    ]
    kmap: Dict[str, Tuple[str, str, int]] = {}
    for kname in req_kernels:
        defs = find_function_definitions(hip, kname)
        if not defs:
            errs.append(f"R1.3: imma_u4_experts.hip missing kernel definition `{kname}`")
            continue
        params, body, pos = defs[0]
        kmap[kname] = (params, body, pos)
        if not is_inside_musa_build_guard(hip, pos):
            errs.append(f"R1.3: `{kname}` is NOT guarded inside `#if defined(__MUSA_BUILD__)`")
        lmem_arrs = scan_local_stack_arrays(body)
        if lmem_arrs:
            errs.append(f"R1.3: `{kname}` has local stack array(s) violating 0B LMEM: {lmem_arrs}")

    # 1.4 Range kernels must add block_start to global block/row index & mask logical_n_out
    for rk in (
        "imma_u3_g256_dense_r1_argmax_range_kernel",
        "imma_u3_g256_dense_rN_argmax_range_kernel",
    ):
        if rk not in kmap:
            continue
        params, body, _ = kmap[rk]
        # Find block_start parameter name (e.g., block_start, blk_start, start_block, b64_start)
        m_bs = re.search(r"\bint\s+(\w*(?:start|offset|base)\w*)\b", params)
        if not m_bs:
            errs.append(f"R1.4: `{rk}` signature missing block_start parameter")
        else:
            bs_var = m_bs.group(1)
            # Find any local variable alias bound to blockIdx.x (e.g., local_b, b64_local, b64)
            local_aliases = set(
                re.findall(
                    r"\b([A-Za-z_]\w*)\s*=\s*(?:int\s*\(\s*)?blockIdx\.x\b",
                    body,
                )
            )
            local_pat = "|".join(re.escape(a) for a in sorted(local_aliases))
            blk_atom = (
                rf"(?:int\s*\(\s*blockIdx\.x\s*\)|blockIdx\.x|b64\w*(?:|{local_pat}))"
                if local_pat
                else r"(?:int\s*\(\s*blockIdx\.x\s*\)|blockIdx\.x|b64\w*)"
            )
            if local_pat:
                blk_atom = rf"(?:int\s*\(\s*blockIdx\.x\s*\)|blockIdx\.x|{local_pat}|b64\w*)"
            uses_bs = (
                re.search(rf"\b{re.escape(bs_var)}\s*\+\s*{blk_atom}\b", body)
                or re.search(rf"\b{blk_atom}\s*\+\s*{re.escape(bs_var)}\b", body)
                or re.search(rf"\b{re.escape(bs_var)}\s*\*\s*64\b", body)
                or re.search(rf"\b{re.escape(bs_var)}\s*<<\s*6\b", body)
            )
            if not uses_bs:
                errs.append(
                    f"R1.4: `{rk}` declares `{bs_var}` but never adds it to global block/token id (off-by-half_blocks bug)"
                )
        # repinned: r1 range kernel now aliases logical_n_out via s_ep[2]->e_n_out (imma_u4_experts.hip)
        if not re.search(r"\blogical_n_out\b", params) or not re.search(r"<\s*(?:logical_n_out|e_n_out)\b", body):
            errs.append(f"R1.4: `{rk}` missing `row < logical_n_out` out-of-bounds tail masking")
        if "isnan" not in body:
            errs.append(f"R1.4: `{rk}` missing NaN guard (`!isnan(...)`) before block reduction")

    # 1.5 Partial kernel must write U3SplitPartial (max_val, idx, sum_exp) using online merge
    if "imma_u3_argmax_partial_kernel" in kmap:
        params, body, _ = kmap["imma_u3_argmax_partial_kernel"]
        if "U3SplitPartial" not in params:
            errs.append("R1.5: `imma_u3_argmax_partial_kernel` must output `U3SplitPartial*`")
        has_agg_init = bool(re.search(r"U3SplitPartial\s*\{[^}]*,[^}]*,[^}]*\}", body))
        if not has_agg_init:
            for f in ("max_val", "idx", "sum_exp"):
                if not re.search(rf"\.{f}\s*=|->{f}\s*=", body):
                    errs.append(f"R1.5: `imma_u3_argmax_partial_kernel` does not populate `.{f}`")
        if "u3_merge_online_argmax" not in body:
            errs.append("R1.5: `imma_u3_argmax_partial_kernel` should reuse `u3_merge_online_argmax`")

    # 1.6 Merge-peer kernel: single-CTA loop over rows, clock64 backoff, timeout, __threadfence_system
    if "imma_u3_argmax_final_merge_peer_kernel" in kmap:
        params, body, _ = kmap["imma_u3_argmax_final_merge_peer_kernel"]
        if "U3SplitPartial" not in params:
            errs.append("R1.6: `imma_u3_argmax_final_merge_peer_kernel` must accept `U3SplitPartial*`")
        if "clock64()" not in body:
            errs.append("R1.6: `imma_u3_argmax_final_merge_peer_kernel` missing `clock64()` backoff in peer wait loop")
        if "__threadfence_system()" not in body:
            errs.append(
                "R1.6: `imma_u3_argmax_final_merge_peer_kernel` missing `__threadfence_system()` "
                "(same-GPU __threadfence() is broken across BAR2 P2P)"
            )
        # Must have a timeout guard in the wait loop (cycle deadline OR bounded poll counter + break)
        has_timeout = bool(
            re.search(r"\b(timeout|deadline|max_spin|max_wait|max_cycle|t_end|limit|1ull\s*<<|1ULL\s*<<)\b", body, re.I)
            or re.search(r"clock64\s*\(\s*\)\s*-\s*\w+\s*[><=]", body)
            or re.search(r"\bif\s*\([^)]*(?:\+\+\s*\w+|\w+\s*\+\+)[^)]*[><=]\s*(?:0x[0-9a-fA-F]+|\d+)[uUlL]*\s*\)\s*break\b", body)
        )
        if not has_timeout:
            errs.append("R1.6: `imma_u3_argmax_final_merge_peer_kernel` peer wait loop missing timeout fail-safe")
        # Must loop over rows inside single CTA rather than indexing blockIdx.y
        if re.search(r"\bblockIdx\.[xyz]\b", body):
            errs.append(
                "R1.6: `imma_u3_argmax_final_merge_peer_kernel` references `blockIdx.*`; "
                "must run as single CTA looping over all rows to prevent seq race deadlock"
            )
        if not re.search(r"\bfor\s*\([^)]*<\s*(?:rows|total_rows|n_rows)\b", body):
            errs.append(
                "R1.6: `imma_u3_argmax_final_merge_peer_kernel` missing inner loop `for (... < rows)` across rows"
            )
        if "u3_merge_online_argmax" not in body:
            errs.append("R1.6: `imma_u3_argmax_final_merge_peer_kernel` missing `u3_merge_online_argmax` peer merge")

    # 1.7 Launch wrappers: guarded & merge_peer strictly launched with single CTA (grid == 1)
    for wname in (
        "imma_u3_lmhead_argmax_half_prequant",
        "imma_u3_lmhead_argmax_half_merge_peer",
    ):
        wdefs = find_function_definitions(hip, wname)
        if not wdefs:
            errs.append(f"R1.7: imma_u4_experts.hip missing wrapper definition `{wname}`")
            continue
        _, wbody, wpos = wdefs[0]
        if not is_inside_musa_build_guard(hip, wpos):
            errs.append(f"R1.7: wrapper `{wname}` is NOT guarded inside `#if defined(__MUSA_BUILD__)`")
        if wname == "imma_u3_lmhead_argmax_half_merge_peer":
            launch_m = re.search(
                r"imma_u3_argmax_final_merge_peer_kernel\s*<<<\s*(?P<cfg>[^>]+?)\s*>>>",
                wbody,
                re.S,
            )
            if not launch_m:
                errs.append("R1.7: `imma_u3_lmhead_argmax_half_merge_peer` does not launch `imma_u3_argmax_final_merge_peer_kernel`")
            else:
                cfg_args = split_top_level_args(launch_m.group("cfg"))
                if len(cfg_args) < 2:
                    errs.append(f"R1.7: invalid kernel launch config: `{launch_m.group('cfg')}`")
                else:
                    grid_expr = re.sub(r"\s+", "", cfg_args[0])
                    single_cta_ok = grid_expr in {
                        "1", "1u", "1U",
                        "dim3(1)", "dim3(1,1)", "dim3(1,1,1)",
                        "dim3(1u)", "dim3(1u,1u)", "dim3(1u,1u,1u)",
                    }
                    if not single_cta_ok:
                        errs.append(
                            f"R1.7: `imma_u3_argmax_final_merge_peer_kernel` MUST launch with single CTA grid=1 "
                            f"(anti seq-race deadlock), got grid=`{cfg_args[0]}`"
                        )
        elif wname == "imma_u3_lmhead_argmax_half_prequant":
            if "imma_u3_g256_dense_r1_argmax_range_kernel" not in wbody:
                errs.append("R1.7: `imma_u3_lmhead_argmax_half_prequant` missing r1 range kernel dispatch")
            if "imma_u3_g256_dense_rN_argmax_range_kernel" not in wbody:
                errs.append("R1.7: `imma_u3_lmhead_argmax_half_prequant` missing rN range kernel dispatch")
            if "imma_u3_argmax_partial_kernel" not in wbody:
                errs.append("R1.7: `imma_u3_lmhead_argmax_half_prequant` missing partial reduction kernel dispatch")

    return errs


def _eval_env_default_on_semantics(body: str) -> Optional[str]:
    """Verify env helper is default ON and disables ONLY on v[0] == '0'."""
    if '"HERD_MUSA_SPLIT_LMHEAD"' not in body:
        return 'R2.2: `sym_split_lmhead_enabled_by_env` does not read `"HERD_MUSA_SPLIT_LMHEAD"`'
    # Catch obvious inverted default-OFF bugs
    if re.search(r"\breturn\s+(?:\w+\s*&&\s*)?\w+\s*\[\s*0\s*\]\s*==\s*'1'", body):
        return "R2.2: `HERD_MUSA_SPLIT_LMHEAD` is inverted to default OFF (`v[0] == '1'`); must default ON"
    if re.search(r"\bif\s*\(\s*!\s*\w+\s*\)\s*return\s+false\b", body):
        return "R2.2: `HERD_MUSA_SPLIT_LMHEAD` returns false when unset; must default ON"
    # Confirm there is a `'0'` check for disabling
    has_zero_disable = bool(
        re.search(r"\[\s*0\s*\]\s*!=\s*'0'", body)
        or re.search(r"!\s*\(\s*\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*==\s*'0'\s*\)", body)
        or re.search(r"\[\s*0\s*\]\s*==\s*'0'\s*\)\s*return\s+false\b", body)
        or re.search(r"\[\s*0\s*\]\s*==\s*'0'\s*\?\s*false\s*:\s*true", body)
    )
    if not has_zero_disable:
        return "R2.2: `sym_split_lmhead_enabled_by_env` does not disable via `v[0] == '0'` with default ON"
    return None


def _normalize_mem_target(raw: str) -> str:
    """Normalize `&rt.lm_foo[0]` / `reinterpret_cast<void**>(&rt.lm_foo)` -> `lm_foo`."""
    s = raw.strip()
    # Unwrap casts and leading '&'
    m = re.search(r"&\s*(?:[A-Za-z_]\w*(?:\.|->))?(?P<field>[A-Za-z_]\w*)\s*(?:\[[^\]]*\])?", s)
    if m:
        return m.group("field")
    m2 = re.search(r"(?:[A-Za-z_]\w*(?:\.|->))?(?P<field>[A-Za-z_]\w*)\s*(?:\[[^\]]*\])?$", s)
    return m2.group("field") if m2 else s


def audit_r2_sym_pp_p2p_and_cleanup(files: Dict[str, str]) -> List[str]:
    """R2: P2P GPU0 half-mirror + BAR2 sync helpers + Mystery-2 zero-leak cleanup."""
    errs: List[str] = []
    sym_hpp = strip_comments(files["sym_hpp"])
    sym_hip = strip_comments(files["sym_hip"])

    req_syms = [
        "sym_split_lmhead_enabled_by_env",
        "sym_lmhead_split_ensure",
        "sym_lmhead_launch_gpu0",
        "sym_lmhead_run_gpu1",
        "sym_lmhead_abort_gpu0_wait",
    ]
    for sym in req_syms:
        if not re.search(rf"\b{sym}\s*\(", sym_hpp):
            errs.append(f"R2.1: musa_sym_pp.hpp missing declaration `{sym}`")

    fmap: Dict[str, Tuple[str, str, int]] = {}
    for sym in req_syms:
        defs = find_function_definitions(sym_hip, sym)
        if not defs:
            errs.append(f"R2.1: musa_sym_pp.hip missing definition `{sym}`")
        else:
            fmap[sym] = defs[0]

    # 2.2 Env var default ON semantics
    if "sym_split_lmhead_enabled_by_env" in fmap:
        env_err = _eval_env_default_on_semantics(fmap["sym_split_lmhead_enabled_by_env"][1])
        if env_err:
            errs.append(env_err)

    # 2.3 Lazy GPU0 mirror of half_blocks (must NOT touch/destroy GPU1 full weight buffer)
    if "sym_lmhead_split_ensure" in fmap:
        _, ensure_body, _ = fmap["sym_lmhead_split_ensure"]
        if not re.search(r"cudaSetDevice\s*\(\s*0\s*\)", ensure_body):
            errs.append("R2.3: `sym_lmhead_split_ensure` must allocate & mirror half lm_head on GPU0 (`cudaSetDevice(0)`)")
        has_half_split = bool(
            re.search(r"/\s*2\b|>>\s*1\b|\bhalf_blocks\b|\bhalf_blks\b", ensure_body)
        )
        if not has_half_split:
            errs.append("R2.3: `sym_lmhead_split_ensure` does not compute half-block split (`blocks / 2`)")
        # Ensure it does not free GPU1's incoming source weight pointers
        if re.search(r"cudaFree\s*\(\s*(?:w_u4|w_meta|d_w_u4|d_w_meta)\s*\)", ensure_body):
            errs.append("R2.3: `sym_lmhead_split_ensure` must NOT free GPU1 full weights (needed by multi-stream/draft)")

    # 2.4 Abort helper must actually wake/unblock GPU0 (not an empty stub)
    if "sym_lmhead_abort_gpu0_wait" in fmap:
        _, abort_body, _ = fmap["sym_lmhead_abort_gpu0_wait"]
        inner = abort_body[1:-1].strip()
        if not inner or not re.search(r"(?:<<<|cudaMemcpy|cudaMemset|atomic|flag|seq|wake|abort|write)", inner, re.I):
            errs.append("R2.4: `sym_lmhead_abort_gpu0_wait` appears to be an empty/no-op stub")

    # 2.5 Cross-GPU BAR2 publish fence in musa_sym_pp.hip lmhead path
    # Check that lmhead publish/signal kernels in musa_sym_pp.hip use __threadfence_system()
    if "sym_lmhead_launch_gpu0" in fmap and "sym_lmhead_run_gpu1" in fmap:
        if "__threadfence_system()" not in sym_hip:
            errs.append("R2.5: musa_sym_pp.hip missing `__threadfence_system()` for cross-GPU BAR2 flag visibility")

    # 2.7 Poka-Yoke: sym_lmhead_launch_gpu0 must NOT leave an orphan wait_flag kernel on GPU0
    # if half_prequant subsequently returns false (e.g. logical_n_out < 1 or missing scratch0)!
    if "sym_lmhead_launch_gpu0" in fmap:
        l0_params, l0_body, _ = fmap["sym_lmhead_launch_gpu0"]
        if "sym_wait_flag_backoff_kernel" in l0_body:
            before_wait = l0_body.split("sym_wait_flag_backoff_kernel", 1)[0]
            after_wait = l0_body.split("sym_wait_flag_backoff_kernel", 1)[1]
            checks_logical = bool(
                re.search(r"\blogical_n_out\s*<\s*1\b|\blogical_n_out\s*<=\s*0\b", before_wait)
                or "logical_n_out" not in l0_params
            )
            handles_fail_after_wait = bool(
                re.search(r"\belse\b[^}]*sym_bar2_push_u3_partial_kernel", after_wait, re.S)
            )
            if not checks_logical and not handles_fail_after_wait:
                errs.append(
                    "R2.7: `sym_lmhead_launch_gpu0` emits `sym_wait_flag_backoff_kernel` BEFORE validating "
                    "`logical_n_out >= 1` (and does not publish/abort if `half_prequant` fails -> orphan GPU0 wait deadlock!)"
                )

    # 2.6 Mystery-2 zero-leak auto-audit & forbidden destroy APIs in sym_cleanup_all()
    cleanup_defs = find_function_definitions(sym_hip, "sym_cleanup_all")
    if not cleanup_defs:
        errs.append("R2.6: musa_sym_pp.hip missing `sym_cleanup_all()`")
        return errs
    _, cleanup_body, _ = cleanup_defs[0]

    # Forbidden mtgpu 5.2.0 SIGABRT destroy APIs in sym_cleanup_all()
    for bad_api in ("cudaEventDestroy", "cudaStreamDestroy", "cudaDeviceDisablePeerAccess"):
        if re.search(rf"\b{bad_api}\s*\(", cleanup_body):
            errs.append(
                f"R2.6: Mystery-2 SIGABRT regression! `sym_cleanup_all()` MUST NOT call `{bad_api}`"
            )

    # Scan every cudaMalloc / cudaMallocHost target in sym_lmhead_* functions + lm_* in sym_pp_init_runtime
    alloc_targets: Set[str] = set()
    alloc_re = re.compile(r"\bcudaMalloc(?:Host|Managed)?\s*\(\s*([^,]+),")
    scan_bodies: List[str] = []
    for sym in ("sym_lmhead_split_ensure", "sym_lmhead_launch_gpu0", "sym_lmhead_run_gpu1"):
        if sym in fmap:
            scan_bodies.append(fmap[sym][1])
    for body in scan_bodies:
        for m in alloc_re.finditer(body):
            fld = _normalize_mem_target(m.group(1))
            if fld:
                alloc_targets.add(fld)

    # Also capture any new lm_* allocations inside sym_pp_init_runtime
    init_defs = find_function_definitions(sym_hip, "sym_pp_init_runtime")
    if init_defs:
        for m in alloc_re.finditer(init_defs[0][1]):
            fld = _normalize_mem_target(m.group(1))
            if fld and re.search(r"lm|split|partial", fld, re.I):
                alloc_targets.add(fld)

    if not alloc_targets:
        errs.append(
            "R2.6: Found zero `cudaMalloc` allocations in `sym_lmhead_*` / `lm*` runtime setup "
            "(expected GPU0 half-weight + P2P mailbox/flag/scratch buffers)"
        )
    else:
        for fld in sorted(alloc_targets):
            # Must be freed inside sym_cleanup_all() via cudaFree / cudaFreeHost / helper taking fld
            freed = bool(
                re.search(
                    rf"\b(?:cudaFree(?:Host)?|free_\w+|sym_free\w*)\s*\([^;]*\b{re.escape(fld)}\b",
                    cleanup_body,
                )
            )
            if not freed:
                errs.append(
                    f"R2.6: Mystery-2 VRAM leak! Allocated member `{fld}` is NOT freed in `sym_cleanup_all()`"
                )

    return errs


def _extract_wkey0_expr(body: str) -> Optional[str]:
    """Extract the first wkey element expression from `wkey[0] = ...;` or `wkey.push_back(...);`."""
    m = re.search(r"\bwkey\s*\[\s*0\s*\]\s*=\s*([^;]+);", body, re.S)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"\bwkey\s*\.\s*push_back\s*\(", body)
    if m2:
        try:
            grp, _ = extract_paren_group(body, m2.end() - 1)
            return grp[1:-1].strip()
        except ValueError:
            return None
    return None


def _eval_wkey0_collision(expr: str, split_param: str) -> Tuple[bool, str]:
    """Evaluate C-like bitwise wkey[0] expression over all 16 combinations of (picks, eval_logits_dst, draft, split)."""
    # Replace ternary / boolean vars with Python expressions to test 16 bit combinations
    py = expr
    # Convert C hex/uint suffixes (e.g., 0x53594D10u, 8u)
    py = re.sub(r"\b(0x[0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", py)
    # Replace known state predicates with canonical boolean variable names
    py = re.sub(r"\be1\s*->\s*draft_\b", "DRAFT", py)
    py = re.sub(r"\beval_logits_dst\b", "LOGITS", py)
    py = re.sub(r"\bpicks\b", "PICKS", py)
    py = re.sub(rf"\b{re.escape(split_param)}\b", "SPLIT", py)
    # Normalize `X ? A : B` -> `(A if X else B)` iteratively (handles nested ternaries inside parens)
    ternary_re = re.compile(r"\(\s*([^()?:]+?)\s*\?\s*([^()?:]+?)\s*:\s*([^()?:]+?)\s*\)")
    for _ in range(8):
        nxt = ternary_re.sub(r"((\2) if (\1) else (\3))", py)
        if nxt == py:
            break
        py = nxt
    # Also handle bare `VAR ? A : B` without outer parens
    bare_t = re.compile(r"\b(SPLIT|PICKS|LOGITS|DRAFT)\s*\?\s*([^|:;]+?)\s*:\s*([^|:;]+)")
    py = bare_t.sub(r"((\2) if (\1) else (\3))", py)
    # C casts like uint64_t(...) or int(...)
    py = re.sub(r"\b(?:uint64_t|uint32_t|int64_t|int32_t|int|size_t)\s*\(", "int(", py)

    if "SPLIT" not in py:
        return False, f"wkey[0] expression `{expr}` does not reference `{split_param}`"

    seen: Dict[int, Tuple[int, int, int, int]] = {}
    has_logits = "LOGITS" in py
    logits_vals = (0, 1) if has_logits else (0,)
    for p in (0, 1):
        for l in logits_vals:
            for d in (0, 1):
                for s in (0, 1):
                    try:
                        val = int(eval(py, {"__builtins__": {"int": int}}, {
                            "PICKS": p, "LOGITS": l, "DRAFT": d, "SPLIT": s,
                        }))
                    except Exception:
                        # Fallback conservative bit check if expression uses helper vars
                        return _fallback_wkey0_check(expr, split_param)
                    if val in seen:
                        prev = seen[val]
                        return False, (
                            f"wkey[0] bit collision! combo (picks={p},logits={l},draft={d},split={s}) "
                            f"and {prev} produce identical key {hex(val)} from `{expr}`"
                        )
                    seen[val] = (p, l, d, s)
    return True, ""


def _fallback_wkey0_check(expr: str, split_param: str) -> Tuple[bool, str]:
    if not re.search(rf"\b{re.escape(split_param)}\b", expr):
        return False, f"wkey[0] missing `{split_param}`"
    # Check that split_param does not map to bits 1, 2, or 4
    m = re.search(rf"\b{re.escape(split_param)}\s*\?\s*(0x[0-9a-fA-F]+|\d+)", expr)
    if m:
        val = int(m.group(1), 0)
        if val & 0x7:
            return False, f"wkey[0] split bit {hex(val)} collides with reserved bits 0x7 (picks=1,logits=2,draft=4)"
    return True, ""


def audit_r3_seams_gating_graphkey_abort(files: Dict[str, str]) -> List[str]:
    """R3: Single-stream gating, Graph key isolation, multi-stream exclusion, abort rollback."""
    errs: List[str] = []
    seams = strip_comments(files["seams_cpp"])

    # 3.1 sym_pp_launch_stage1 and sym_pp_window_stage1: bool split_lmhead = false + wkey[0]
    stage1_param_idx: Dict[str, int] = {}
    for fn in ("sym_pp_launch_stage1", "sym_pp_window_stage1"):
        defs = find_function_definitions(seams, fn)
        if not defs:
            errs.append(f"R3.1: seams.cpp missing definition `{fn}`")
            continue
        params, body, _ = defs[0]
        plist = split_top_level_args(params[1:-1])
        split_param: Optional[str] = None
        for idx, p in enumerate(plist):
            m = re.search(r"\bbool\s+(\w*split\w*)\s*=\s*false\b", p)
            if m:
                split_param = m.group(1)
                stage1_param_idx[fn] = idx
                break
        if not split_param:
            errs.append(f"R3.1: `{fn}` signature missing `bool split_lmhead = false` parameter")
            continue

        wkey_expr = _extract_wkey0_expr(body)
        if not wkey_expr:
            errs.append(f"R3.1: `{fn}` missing `wkey[0] = ...` assignment")
        else:
            ok, msg = _eval_wkey0_collision(wkey_expr, split_param)
            if not ok:
                errs.append(f"R3.1: `{fn}` {msg}")

        # Must pass split_lmhead down to tail logits or call sym_lmhead_run_gpu1 directly
        if not re.search(rf"\b(?:sym_lmhead_run_gpu1|sym_pp_gpu1_tail_logits)\b", body):
            errs.append(f"R3.1: `{fn}` never routes `{split_param}` to tail logits / `sym_lmhead_run_gpu1`")

    # Verify sym_pp_gpu1_tail_logits (or stage1) invokes sym_lmhead_run_gpu1
    if "sym_lmhead_run_gpu1" not in seams:
        errs.append("R3.1: seams.cpp never invokes `sym_lmhead_run_gpu1`")

    # 3.5 Anti-deadlock in sym_pp_launch_stage1 profiling bypass (`if (do_prof1)`):
    # If `do_prof1` bypasses `sym_pp_exec_graph`, it MUST either execute `sym_pp_gpu1_tail_logits(..., split_lmhead)`
    # / `sym_lmhead_run_gpu1` OR call `sym_lmhead_abort_gpu0_wait` when `split_lmhead` is true!
    s1_defs = find_function_definitions(seams, "sym_pp_launch_stage1")
    if s1_defs:
        _, s1_body, _ = s1_defs[0]
        m_prof = re.search(r"\bif\s*\(\s*do_prof1\s*\)\s*\{", s1_body)
        if m_prof:
            prof_blk, _ = extract_brace_block(s1_body, m_prof.end() - 1)
            handles_split_in_prof = bool(
                re.search(r"\bsym_lmhead_(?:run_gpu1|abort_gpu0_wait)\b", prof_blk)
                or re.search(r"\bsym_pp_gpu1_tail_logits\b[^;]*\bsplit_lmhead\b", prof_blk)
            )
            if not handles_split_in_prof:
                errs.append(
                    "R3.5: DEADLOCK in `sym_pp_launch_stage1`: `if (do_prof1)` bypasses `sym_pp_gpu1_tail_logits` "
                    "without running `sym_lmhead_run_gpu1` OR calling `sym_lmhead_abort_gpu0_wait` "
                    "(HERD_MUSA_PROFILE_STAGE=1 leaves GPU0 permanently stuck waiting on lm_flag0!)"
                )

    # 3.6 Anti-deadlock on silent fallback in sym_pp_gpu1_tail_logits:
    # If `split_lmhead == true` was passed (GPU0 ALREADY armed on lm_flag0!) and the split branch fails or
    # is skipped (e.g. h_picks_==nullptr, lds==nullptr, or sym_lmhead_run_gpu1 returns false),
    # `sym_pp_gpu1_tail_logits` MUST wake GPU0 via `sym_lmhead_abort_gpu0_wait` before falling back,
    # otherwise stage1 still returns true and GPU0 stalls until timeout with permanent seq desync!
    tail_defs = find_function_definitions(seams, "sym_pp_gpu1_tail_logits")
    if tail_defs:
        t_params, t_body, _ = tail_defs[0]
        if re.search(r"\bbool\s+\w*split\w*", t_params):
            if "sym_lmhead_abort_gpu0_wait" not in t_body:
                errs.append(
                    "R3.6: DEADLOCK on silent fallback in `sym_pp_gpu1_tail_logits`: when `split_lmhead==true` "
                    "(GPU0 already waiting on lm_flag0) and `sym_lmhead_run_gpu1` is skipped or returns false, "
                    "falling through to single-GPU lm_head without calling `sym_lmhead_abort_gpu0_wait` "
                    "leaves GPU0 stalled until timeout and permanently desyncs seq counters!"
                )

    # 3.2 Single-stream functions: eval & window gating + launch_gpu0 + abort on stage1 failure
    for fn, stage1_fn in (
        ("musa_sym_pp_eval", "sym_pp_launch_stage1"),
        ("musa_sym_pp_window", "sym_pp_window_stage1"),
    ):
        defs = find_function_definitions(seams, fn)
        if not defs:
            errs.append(f"R3.2: seams.cpp missing `{fn}`")
            continue
        _, body, _ = defs[0]
        if "sym_lmhead_launch_gpu0" not in body:
            errs.append(f"R3.2: `{fn}` missing `sym_lmhead_launch_gpu0` single-stream launch")
        if "sym_lmhead_split_ensure" not in body and "sym_split_lmhead_enabled_by_env" not in body:
            errs.append(f"R3.2: `{fn}` missing split enablement check (`sym_split_lmhead_enabled_by_env`/`sym_lmhead_split_ensure`)")
        # Must gate by !ep2_on and eff_picks / picks
        if not re.search(r"!\s*ep2_on\b|ep2_on\s*==\s*false", body):
            errs.append(f"R3.2: `{fn}` does not gate split_lmhead by `!ep2_on`")
        if not re.search(r"\b(?:eff_picks|picks)\b", body):
            errs.append(f"R3.2: `{fn}` does not gate split_lmhead by `eff_picks`/`picks`")

        # Must pass split flag into stage1_fn
        calls = extract_calls(body, stage1_fn)
        if not calls:
            errs.append(f"R3.2: `{fn}` does not call `{stage1_fn}`")
        elif stage1_fn in stage1_param_idx:
            pidx = stage1_param_idx[stage1_fn]
            if not any(len(args) > pidx and args[pidx] not in ("false", "0") for _, args, _ in calls):
                errs.append(f"R3.2: `{fn}` never passes split_lmhead argument to `{stage1_fn}`")

        # 3.4 Mandatory abort rollback on stage1 failure
        if "sym_lmhead_abort_gpu0_wait" not in body:
            errs.append(
                f"R3.4: `{fn}` missing `sym_lmhead_abort_gpu0_wait` when `{stage1_fn}` fails "
                "(GPU0 would stall until timeout on rollback!)"
            )
        else:
            # Verify abort appears AFTER launch_gpu0 and in proximity to stage1 failure handling
            pos_launch = body.find("sym_lmhead_launch_gpu0")
            pos_abort = body.find("sym_lmhead_abort_gpu0_wait")
            if pos_abort < pos_launch:
                errs.append(f"R3.4: `{fn}` calls `sym_lmhead_abort_gpu0_wait` before `sym_lmhead_launch_gpu0`")

    # 3.3 Multi-stream functions MUST NEVER enable split_lmhead
    multi_stream_fns = (
        "musa_sym_pp_step3",
        "musa_sym_pp_step4",
        "musa_sym_pp_bgen_step",
        "musa_sym_pp_bgen_mtp_tiktok",
    )
    for fn in multi_stream_fns:
        defs = find_function_definitions(seams, fn)
        if not defs:
            errs.append(f"R3.3: seams.cpp missing multi-stream function `{fn}`")
            continue
        _, body, _ = defs[0]
        # Wave M4-C permits opt-in B=2 cooperative draft split_lmhead strictly inside `if (N == 2)`
        # guarded by HERD_MUSA_B2_SPLIT_DRAFT + sym_lmhead_abort_gpu0_wait; stage1 & N>=3 remain strictly forbidden!
        if fn == "musa_sym_pp_bgen_mtp_tiktok" and (
            "HERD_MUSA_B2_SPLIT_DRAFT" in body and "sym_lmhead_abort_gpu0_wait" in body
        ):
            n2_blocks = []
            for n2_m in re.finditer(r"\bif\s*\(\s*N\s*==\s*2\b", body):
                # Balance condition parentheses first (handles calls like sym_split_lmhead_enabled_by_env())
                p_depth = 0
                cond_end = -1
                for i in range(n2_m.start() + body[n2_m.start():].find("("), len(body)):
                    if body[i] == "(":
                        p_depth += 1
                    elif body[i] == ")":
                        p_depth -= 1
                        if p_depth == 0:
                            cond_end = i + 1
                            break
                if cond_end < 0:
                    continue
                ws_m = re.match(r"\s*\{", body[cond_end:])
                if not ws_m:
                    continue
                brace_open = cond_end + ws_m.end() - 1
                depth = 0
                end_n2 = brace_open
                for i in range(brace_open, len(body)):
                    if body[i] == "{":
                        depth += 1
                    elif body[i] == "}":
                        depth -= 1
                        if depth == 0:
                            end_n2 = i + 1
                            break
                n2_blocks.append((n2_m.start(), end_n2))
            outside_parts = []
            prev_end = 0
            for s_pos, e_pos in n2_blocks:
                if s_pos >= prev_end:
                    outside_parts.append(body[prev_end:s_pos])
                    prev_end = e_pos
            outside_parts.append(body[prev_end:])
            outside_body = "".join(outside_parts)
            for forbidden in ("sym_lmhead_launch_gpu0", "sym_lmhead_run_gpu1", "sym_lmhead_split_ensure"):
                if forbidden in outside_body:
                    errs.append(
                        f"R3.3: Multi-stream `{fn}` MUST NOT call `{forbidden}` outside N == 2 "
                        "(GPU0 is busy on stream B; split_lmhead would deadlock/contend!)"
                    )
        else:
            for forbidden in ("sym_lmhead_launch_gpu0", "sym_lmhead_run_gpu1", "sym_lmhead_split_ensure"):
                if forbidden in body:
                    errs.append(
                        f"R3.3: Multi-stream `{fn}` MUST NOT call `{forbidden}` "
                        "(GPU0 is busy on stream B; split_lmhead would deadlock/contend!)"
                    )
        for stage1_fn in ("sym_pp_launch_stage1", "sym_pp_window_stage1"):
            if stage1_fn not in stage1_param_idx:
                continue
            pidx = stage1_param_idx[stage1_fn]
            for _, args, _ in extract_calls(body, stage1_fn):
                if len(args) > pidx and args[pidx] not in ("false", "0"):
                    errs.append(
                        f"R3.3: Multi-stream `{fn}` passes non-false split_lmhead=`{args[pidx]}` to `{stage1_fn}`"
                    )

    return errs


# ============================================================================
# Section 3: R4 IEEE-754 Float32 Simulation, 2^N CCT Matrix & Counterexamples
# ============================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_sub(a: float, b: float) -> float:
    return f32(f32(a) - f32(b))


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def f32_div(a: float, b: float) -> float:
    return f32(f32(a) / f32(b))


def f32_exp(x: float) -> float:
    fx = f32(x)
    if fx < -88.0:
        return 0.0
    if fx > 88.0:
        return float("inf")
    return f32(math.exp(fx))


NEG_INF = float("-inf")
NAN = float("nan")


@dataclass(frozen=True)
class U3SplitPartialSim:
    max_val: float
    idx: int
    sum_exp: float
    pad: int = 0

    def pack_16b(self) -> bytes:
        return struct.pack("<fifI", f32(self.max_val), int(self.idx), f32(self.sum_exp), int(self.pad) & 0xFFFFFFFF)

    @classmethod
    def unpack_16b(cls, raw: bytes) -> "U3SplitPartialSim":
        assert len(raw) == 16, f"U3SplitPartial wire size must be 16B, got {len(raw)}"
        m, i, s, p = struct.unpack("<fifI", raw)
        return cls(max_val=m, idx=i, sum_exp=s, pad=p)


def u3_merge_online_argmax_sim(
    m0: float, i0: int, s0: float,
    m1: float, i1: int, s1: float,
    *, buggy_tie_ge: bool = False,
) -> Tuple[float, int, float]:
    """Bit-accurate Python model of `u3_merge_online_argmax` in imma_u4_experts.hip."""
    m0, s0, m1, s1 = f32(m0), f32(s0), f32(m1), f32(s1)
    if buggy_tie_ge:
        # Adversary bug: uses >= instead of strict > on m1 vs m0, choosing larger GPU1 id on tie!
        if m1 >= m0:
            add = f32_mul(s0, f32_exp(f32_sub(m0, m1))) if (m0 > NEG_INF and m0 > f32_sub(m1, 20.0)) else 0.0
            return m1, i1, f32_add(s1, add)
        if m1 > NEG_INF and m1 > f32_sub(m0, 20.0):
            s0 = f32_add(s0, f32_mul(s1, f32_exp(f32_sub(m1, m0))))
        return m0, i0, s0

    if m1 > m0:
        add = f32_mul(s0, f32_exp(f32_sub(m0, m1))) if (m0 > NEG_INF and m0 > f32_sub(m1, 20.0)) else 0.0
        return m1, i1, f32_add(s1, add)
    elif m1 == m0:
        if m0 > NEG_INF:
            return m0, min(i0, i1), f32_add(s0, s1)
        return m0, i0, s0
    else:
        if m1 > NEG_INF and m1 > f32_sub(m0, 20.0):
            s0 = f32_add(s0, f32_mul(s1, f32_exp(f32_sub(m1, m0))))
        return m0, i0, s0


def reduce_block_64(
    block_vals: Sequence[float],
    b64_global: int,
    logical_n_out: int,
    *,
    scale: float = 1.0,
) -> Tuple[float, int, float]:
    """Exact model of 64-row block reduction in `imma_u3_g256_dense_r{1,N}_argmax`."""
    assert len(block_vals) == 64
    sc = f32(scale)
    sm: List[float] = []
    for r in range(64):
        row = b64_global * 64 + r
        v = f32_mul(block_vals[r], sc)
        sm.append(v if (row < logical_n_out and not math.isnan(v)) else NEG_INF)

    # 32-lane warp max over 2 elements per lane, strict lowest-idx tie-break
    m = NEG_INF
    idx = 0x7FFFFFFF
    for r in range(64):
        v = sm[r]
        gid = b64_global * 64 + r
        if v > m or (v == m and gid < idx):
            m = v
            idx = gid

    s = 0.0
    if m > NEG_INF:
        cutoff = f32_sub(m, 20.0)
        for r in range(64):
            v = sm[r]
            if v > NEG_INF and v > cutoff:
                s = f32_add(s, f32_exp(f32_sub(v, m)))
    return m, idx, s


def reduce_blocks_512t(
    block_partials: Sequence[Tuple[float, int, float]],
) -> U3SplitPartialSim:
    """Exact model of 512-thread strided accumulation + 16-warp tree reduction."""
    t_m = [NEG_INF] * 512
    t_i = [0x7FFFFFFF] * 512
    t_s = [0.0] * 512

    nblk = len(block_partials)
    for tid in range(512):
        m, i, s = NEG_INF, 0x7FFFFFFF, 0.0
        for b in range(tid, nblk, 512):
            bm, bi, bs = block_partials[b]
            m, i, s = u3_merge_online_argmax_sim(m, i, s, bm, bi, bs)
        t_m[tid], t_i[tid], t_s[tid] = m, i, s

    # 16 warps of 32 lanes (shfl_xor 16,8,4,2,1 -> deterministic binary tree)
    w_m = [NEG_INF] * 16
    w_i = [0x7FFFFFFF] * 16
    w_s = [0.0] * 16
    for w in range(16):
        lanes = [(t_m[w * 32 + l], t_i[w * 32 + l], t_s[w * 32 + l]) for l in range(32)]
        step = 16
        while step >= 1:
            nxt = []
            for l in range(step):
                m, i, s = u3_merge_online_argmax_sim(*lanes[l], *lanes[l + step])
                nxt.append((m, i, s))
            lanes = nxt
            step //= 2
        w_m[w], w_i[w], w_s[w] = lanes[0]

    # Warp 0 merges 16 warp summaries
    lanes16 = [(w_m[l], w_i[l], w_s[l]) for l in range(16)]
    step = 8
    while step >= 1:
        nxt = []
        for l in range(step):
            m, i, s = u3_merge_online_argmax_sim(*lanes16[l], *lanes16[l + step])
            nxt.append((m, i, s))
        lanes16 = nxt
        step //= 2
    fm, fi, fs = lanes16[0]
    return U3SplitPartialSim(max_val=fm, idx=fi, sum_exp=fs, pad=0)


def finalize_partial(p: U3SplitPartialSim, logical_n_out: int) -> Tuple[int, float]:
    tok = p.idx if p.idx < logical_n_out else 0
    prob = f32_div(1.0, p.sum_exp) if p.sum_exp > 0.0 else 0.0
    return tok, prob


def simulate_single_vs_split(
    block_logits_by_row: List[Dict[int, List[float]]],
    num_blocks: int,
    logical_n_out: int,
    *,
    default_val: float = -30.0,
    scale_by_row: Optional[List[float]] = None,
    buggy_tie_ge: bool = False,
    buggy_gpu1_no_block_start: bool = False,
) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
    """Run full single-GPU reduction vs split [0, half) + [half, num_blocks) via 16B wire."""
    half = num_blocks // 2
    rows = len(block_logits_by_row)
    scales = scale_by_row if scale_by_row is not None else [1.0] * rows
    default_blk = [f32(default_val)] * 64

    ref_out: List[Tuple[int, float]] = []
    split_out: List[Tuple[int, float]] = []

    for r in range(rows):
        overrides = block_logits_by_row[r]
        sc = scales[r]
        # Fast-path cache for default interior blocks so 3880-block Qwen4 tests run in <10 ms
        def_res_full: Dict[bool, Tuple[float, int, float]] = {}

        def eval_blk(b_global: int, id_blk: int) -> Tuple[float, int, float]:
            vals = overrides.get(b_global)
            is_tail = (b_global + 1) * 64 > logical_n_out
            if vals is None and not is_tail and default_val == NEG_INF:
                return (NEG_INF, 0x7FFFFFFF, 0.0)
            if vals is None and not is_tail:
                # Default block has constant value; its min idx is id_blk*64
                if sc == 0.0:
                    return (0.0, id_blk * 64, f32(64.0))
                if not math.isnan(default_val):
                    v = f32_mul(default_val, sc)
                    return (v, id_blk * 64, f32(64.0))
            return reduce_block_64(vals if vals is not None else default_blk, id_blk, logical_n_out, scale=sc)

        full_partials = [eval_blk(b, b) for b in range(num_blocks)]
        ref_p = reduce_blocks_512t(full_partials)
        ref_out.append(finalize_partial(ref_p, logical_n_out))

        # GPU0: [0, half) -> 16B BAR2 wire packet
        gpu0_partials = [eval_blk(b, b) for b in range(half)]
        p0 = U3SplitPartialSim.unpack_16b(reduce_blocks_512t(gpu0_partials).pack_16b())

        # GPU1: [half, num_blocks) -> merge with p0
        gpu1_partials = [
            eval_blk(b, (b - half) if buggy_gpu1_no_block_start else b)
            for b in range(half, num_blocks)
        ]
        p1 = reduce_blocks_512t(gpu1_partials)

        fm, fi, fs = u3_merge_online_argmax_sim(
            p1.max_val, p1.idx, p1.sum_exp,
            p0.max_val, p0.idx, p0.sum_exp,
            buggy_tie_ge=buggy_tie_ge,
        )
        split_out.append(finalize_partial(U3SplitPartialSim(fm, fi, fs), logical_n_out))

    return ref_out, split_out


@dataclass(frozen=True)
class CCTCase:
    name: str
    rows: int
    num_blocks: int
    logical_n_out: int
    default_val: float
    scale_by_row: Tuple[float, ...]
    overrides_fn: Callable[[int, int, int], List[Dict[int, List[float]]]]
    expect_tokens: Optional[Tuple[int, ...]] = None
    expect_zero_prob: bool = False


def _blk_with(base: float, **slots: float) -> List[float]:
    arr = [f32(base)] * 64
    for k, v in slots.items():
        arr[int(k[1:])] = f32(v)
    return arr


def build_cct_cases() -> List[CCTCase]:
    """Compact table-driven 2^N CCT matrix (error-prone boundary subsets first)."""
    # Real Qwen4-35B vocab: 248320 = 3880 * 64 (half = 1940, id split = 124160)
    Q_BLKS = 3880
    Q_VOCAB = 248320

    return [
        # 1. Cross-half EXACT tie (W1, full 3880 blocks) -> MUST pick smaller GPU0 id!
        CCTCase(
            "cct01_w1_cross_half_exact_tie_3880",
            1, Q_BLKS, Q_VOCAB, -40.0, (1.0,),
            lambda r, nb, lv: [{17: _blk_with(-40.0, s5=12.5), nb // 2 + 17: _blk_with(-40.0, s5=12.5)}],
            expect_tokens=(17 * 64 + 5,),
        ),
        # 2. Cross-half EXACT tie at boundary blocks (half-1,63) vs (half,0) (W4 multi-row)
        CCTCase(
            "cct02_w4_boundary_blocks_exact_tie",
            4, 64, 4096, -40.0, (1.0, 1.0, 1.0, 1.0),
            lambda r, nb, lv: [
                {nb // 2 - 1: _blk_with(-40.0, s63=8.0), nb // 2: _blk_with(-40.0, s0=8.0)},
                {0: _blk_with(-40.0, s0=9.0), nb - 1: _blk_with(-40.0, s63=9.0)},
                {nb // 2: _blk_with(-40.0, s10=7.5, s20=7.5)},  # GPU1 intra-block tie
                {3: _blk_with(-40.0, s1=5.0), nb // 2 + 3: _blk_with(-40.0, s1=5.0001)},  # GPU1 barely wins
            ],
            expect_tokens=(31 * 64 + 63, 0, 32 * 64 + 10, 35 * 64 + 1),
        ),
        # 3. Unaligned logical_n_out with huge poison logits (+1e9) in OOB tail lanes!
        CCTCase(
            "cct03_w2_unaligned_tail_poison_masked",
            2, 16, 16 * 64 - 19, -20.0, (1.0, 1.0),
            lambda r, nb, lv: [
                {
                    3: _blk_with(-20.0, s4=6.0),
                    nb - 1: [f32(1e9) if i >= (64 - 19) else f32(-20.0) for i in range(64)],
                },
                {
                    nb - 1: [f32(1e9) if i >= (64 - 19) else (f32(9.25) if i == 44 else f32(-20.0)) for i in range(64)],
                },
            ],
            expect_tokens=(3 * 64 + 4, 15 * 64 + 44),
        ),
        # 4. Real Qwen4-scale unaligned vocab (248291) with GPU1 winner near tail
        CCTCase(
            "cct04_w1_qwen4_unaligned_tail_poison",
            1, Q_BLKS, Q_VOCAB - 29, -50.0, (1.0,),
            lambda r, nb, lv: [{
                nb - 1: [f32(1e12) if i >= 35 else (f32(11.0) if i == 34 else f32(-50.0)) for i in range(64)],
            }],
            expect_tokens=(3879 * 64 + 34,),
        ),
        # 5. GPU0 all -inf, GPU1 finite
        CCTCase(
            "cct05_w1_gpu0_all_ninf_gpu1_valid",
            1, 16, 1024, NEG_INF, (1.0,),
            lambda r, nb, lv: [{11: _blk_with(NEG_INF, s7=3.0, s8=2.0)}],
            expect_tokens=(11 * 64 + 7,),
        ),
        # 6. GPU1 all -inf, GPU0 finite
        CCTCase(
            "cct06_w2_gpu1_all_ninf_gpu0_valid",
            2, 16, 1024, NEG_INF, (1.0, 1.0),
            lambda r, nb, lv: [
                {2: _blk_with(NEG_INF, s19=4.5, s20=3.5)},
                {7: _blk_with(NEG_INF, s63=-120.0)},  # deeply negative finite logit still valid
            ],
            expect_tokens=(2 * 64 + 19, 7 * 64 + 63),
        ),
        # 7. Both halves ALL -inf -> fallback token=0, prob=0.0
        CCTCase(
            "cct07_w4_both_halves_all_ninf_fallback",
            4, 16, 1024, NEG_INF, (1.0, 1.0, 1.0, 1.0),
            lambda r, nb, lv: [{}, {}, {}, {}],
            expect_tokens=(0, 0, 0, 0),
            expect_zero_prob=True,
        ),
        # 8. Scattered NaNs on both halves + valid winner (NaN must NOT poison max or sum_exp)
        CCTCase(
            "cct08_w2_scattered_nan_immunity",
            2, 16, 1024, -15.0, (1.0, 1.0),
            lambda r, nb, lv: [
                {0: _blk_with(NAN, s3=7.0), 9: _blk_with(NAN, s1=6.5)},
                {4: _blk_with(NAN), 14: _blk_with(NAN, s62=-2.0)},
            ],
            expect_tokens=(3, 14 * 64 + 62),
        ),
        # 9. All NaN across entire vocab -> treated as all -inf -> token=0, prob=0.0
        CCTCase(
            "cct09_w1_all_nan_fallback",
            1, 8, 512, NAN, (1.0,),
            lambda r, nb, lv: [{}],
            expect_tokens=(0,),
            expect_zero_prob=True,
        ),
        # 10. Cutoff boundary: m0 == m1 - 20.0f EXACT (strict `>` must exclude m0!)
        CCTCase(
            "cct10_w1_cutoff_exact_20_gpu0_excluded",
            1, 16, 1024, NEG_INF, (1.0,),
            lambda r, nb, lv: [{1: _blk_with(NEG_INF, s0=10.0), 10: _blk_with(NEG_INF, s2=30.0)}],
            expect_tokens=(10 * 64 + 2,),
        ),
        # 11. Cutoff boundary: m1 == m0 - 20.0f EXACT (strict `>` must exclude m1!)
        CCTCase(
            "cct11_w1_cutoff_exact_20_gpu1_excluded",
            1, 16, 1024, NEG_INF, (1.0,),
            lambda r, nb, lv: [{1: _blk_with(NEG_INF, s0=30.0), 10: _blk_with(NEG_INF, s2=10.0)}],
            expect_tokens=(1 * 64 + 0,),
        ),
        # 12. Cutoff boundary: |m0 - m1| == 19.999f (JUST inside -> MUST include!)
        CCTCase(
            "cct12_w2_cutoff_19p999_included_both_dirs",
            2, 16, 1024, NEG_INF, (1.0, 1.0),
            lambda r, nb, lv: [
                {2: _blk_with(NEG_INF, s0=10.001), 12: _blk_with(NEG_INF, s1=30.0)},
                {2: _blk_with(NEG_INF, s0=30.0), 12: _blk_with(NEG_INF, s1=10.001)},
            ],
            expect_tokens=(12 * 64 + 1, 2 * 64 + 0),
        ),
        # 13. Cutoff far gap: |m0 - m1| == 25.0f (well outside 20.0 window)
        CCTCase(
            "cct13_w2_cutoff_far_25_both_dirs",
            2, 16, 1024, -100.0, (1.0, 1.0),
            lambda r, nb, lv: [
                {0: _blk_with(-100.0, s5=5.0), 15: _blk_with(-100.0, s6=30.0)},
                {0: _blk_with(-100.0, s5=30.0), 15: _blk_with(-100.0, s6=5.0)},
            ],
            expect_tokens=(15 * 64 + 6, 5),
        ),
        # 14. Close probability mass split across halves (0.5 diff, dense competition)
        CCTCase(
            "cct14_w4_dense_mass_split_across_halves",
            4, 32, 2048, 0.0, (1.0, 1.0, 1.0, 1.0),
            lambda r, nb, lv: [
                {b: [f32(math.sin(b * 64 + i + 0.3 * row) * 4.0) for i in range(64)] for b in range(nb)}
                for row in range(4)
            ],
        ),
        # 15. Tiny out_scale = 1e-6 (nearly uniform softmax across 1024 tokens)
        CCTCase(
            "cct15_w2_tiny_scale_1e-6",
            2, 16, 1024, 1.0, (1e-6, 1e-6),
            lambda r, nb, lv: [
                {3: _blk_with(1.0, s11=500.0), 12: _blk_with(1.0, s11=499.0)},
                {3: _blk_with(1.0, s11=500.0), 12: _blk_with(1.0, s11=500.0)},  # tie at 1e-6
            ],
            expect_tokens=(3 * 64 + 11, 3 * 64 + 11),
        ),
        # 16. Huge out_scale = 1e3 (sharp argmax, extreme exp underflow tests)
        CCTCase(
            "cct16_w2_huge_scale_1e3",
            2, 16, 1024, -1.0, (1e3, 1e3),
            lambda r, nb, lv: [
                {0: _blk_with(-1.0, s2=0.5), 10: _blk_with(-1.0, s9=0.51)},
                {7: _blk_with(-1.0, s63=0.9), 8: _blk_with(-1.0, s0=0.89)},
            ],
            expect_tokens=(10 * 64 + 9, 7 * 64 + 63),
        ),
        # 17. Negative out_scale flips argmax from positive peak to most-negative lane!
        CCTCase(
            "cct17_w2_negative_out_scale_flips_winner",
            2, 16, 1024, 0.0, (-2.0, -2.0),
            lambda r, nb, lv: [
                {2: _blk_with(0.0, s1=10.0), 11: _blk_with(0.0, s7=-8.0)},
                {2: _blk_with(0.0, s1=-8.0), 11: _blk_with(0.0, s7=-8.0)},  # tie after sign flip
            ],
            expect_tokens=(11 * 64 + 7, 2 * 64 + 1),
        ),
        # 18. Zero x_scale == 0.0 -> all logits collapse to 0.0 -> MUST select token 0 with prob = 1/N
        CCTCase(
            "cct18_w2_zero_xscale_uniform_tie_token0",
            2, 16, 1000, 3.0, (0.0, 0.0),
            lambda r, nb, lv: [
                {15: _blk_with(3.0, s60=999.0)},
                {10: _blk_with(3.0, s5=100.0)},
            ],
            expect_tokens=(0, 0),
        ),
        # 19. Minimum split: 2 blocks (half=1, 1 block per GPU) + unaligned tail
        CCTCase(
            "cct19_w4_min_2blocks_unaligned_100",
            4, 2, 100, -10.0, (1.0, 1.0, 1.0, 1.0),
            lambda r, nb, lv: [
                {0: _blk_with(-10.0, s63=2.0), 1: _blk_with(-10.0, s35=2.0, s40=999.0)},
                {0: _blk_with(-10.0, s0=1.0), 1: _blk_with(-10.0, s35=3.0, s36=999.0)},
                {0: _blk_with(NEG_INF), 1: _blk_with(NEG_INF, s35=-5.0, s36=999.0)},
                {0: _blk_with(NEG_INF), 1: [f32(999.0) if i >= 36 else NEG_INF for i in range(64)]},
            ],
            expect_tokens=(63, 64 + 35, 64 + 35, 0),
        ),
        # 20. Full Qwen4 3880 blocks W4 mixed winners (GPU0, GPU1, cross-tie, GPU1-last-token)
        CCTCase(
            "cct20_w4_qwen4_3880_mixed_regimes",
            4, Q_BLKS, Q_VOCAB, -35.0, (1.0, 0.5, 2.0, 1.0),
            lambda r, nb, lv: [
                {500: _blk_with(-35.0, s12=14.0, s13=13.5), 2500: _blk_with(-35.0, s0=13.8)},
                {500: _blk_with(-35.0, s12=10.0), 3879: _blk_with(-35.0, s63=15.0)},
                {1939: _blk_with(-35.0, s63=6.0), 1940: _blk_with(-35.0, s0=6.0)},
                {1940: _blk_with(-35.0, s0=9.0), 1941: _blk_with(-35.0, s1=9.0)},
            ],
            expect_tokens=(500 * 64 + 12, 3879 * 64 + 63, 1939 * 64 + 63, 1940 * 64 + 0),
        ),
    ]


def run_r4_cct_matrix() -> List[str]:
    """Run all 2^N CCT cases verifying exact token & float32 prob match."""
    errs: List[str] = []
    for case in build_cct_cases():
        overrides = case.overrides_fn(case.rows, case.num_blocks, case.logical_n_out)
        ref, split = simulate_single_vs_split(
            overrides,
            case.num_blocks,
            case.logical_n_out,
            default_val=case.default_val,
            scale_by_row=list(case.scale_by_row),
        )
        for r in range(case.rows):
            rtok, rprob = ref[r]
            stok, sprob = split[r]
            if rtok != stok:
                errs.append(f"R4-CCT[{case.name}][row={r}]: token mismatch ref={rtok} vs split={stok}")
            if case.expect_tokens is not None and stok != case.expect_tokens[r]:
                errs.append(
                    f"R4-CCT[{case.name}][row={r}]: expected token={case.expect_tokens[r]}, got {stok}"
                )
            if case.expect_zero_prob and sprob != 0.0:
                errs.append(f"R4-CCT[{case.name}][row={r}]: expected prob=0.0, got {sprob}")
            if math.isnan(sprob) or math.isnan(rprob):
                errs.append(f"R4-CCT[{case.name}][row={r}]: NaN leaked into prob ref={rprob} split={sprob}")
            else:
                tol = max(1e-6, 1e-5 * abs(rprob))
                if abs(sprob - rprob) > tol:
                    errs.append(
                        f"R4-CCT[{case.name}][row={r}]: prob mismatch ref={rprob:.8g} vs split={sprob:.8g}"
                    )
        # Extra spot-check for cct18 zero_xscale exact uniform probability 1/1000
        if case.name == "cct18_w2_zero_xscale_uniform_tie_token0":
            for r in range(case.rows):
                if abs(split[r][1] - 0.001) > 1e-6:
                    errs.append(f"R4-CCT[{case.name}][row={r}]: expected uniform prob=0.001, got {split[r][1]}")
    return errs


def run_r4_counterexamples() -> List[str]:
    """5 explicit falsifying behavioral counterexamples proving bugs fail visibly."""
    errs: List[str] = []

    # CE1: Cross-half tie with buggy >= picks wrong GPU1 id instead of smaller GPU0 id,
    # AND verify valid merge is strictly commutative: merge(p0, p1) == merge(p1, p0)!
    p0_tie = U3SplitPartialSim(max_val=10.0, idx=10 * 64 + 3, sum_exp=1.0)
    p1_tie = U3SplitPartialSim(max_val=10.0, idx=(1940 + 10) * 64 + 3, sum_exp=1.0)
    good_01 = u3_merge_online_argmax_sim(p0_tie.max_val, p0_tie.idx, p0_tie.sum_exp, p1_tie.max_val, p1_tie.idx, p1_tie.sum_exp)
    good_10 = u3_merge_online_argmax_sim(p1_tie.max_val, p1_tie.idx, p1_tie.sum_exp, p0_tie.max_val, p0_tie.idx, p0_tie.sum_exp)
    bad_01 = u3_merge_online_argmax_sim(
        p0_tie.max_val, p0_tie.idx, p0_tie.sum_exp, p1_tie.max_val, p1_tie.idx, p1_tie.sum_exp, buggy_tie_ge=True
    )
    if good_01 != good_10 or good_01[1] != p0_tie.idx or bad_01[1] != p1_tie.idx:
        errs.append(f"CE1 tie-break/commutativity counterexample failed: good01={good_01} good10={good_10} bad={bad_01}")

    # CE2: GPU1 range kernel forgetting block_start shifts winner token id by -124160
    ref2, bad2 = simulate_single_vs_split(
        [{2500: _blk_with(-40.0, s17=15.0)}],
        3880, 248320, default_val=-40.0, buggy_gpu1_no_block_start=True,
    )
    if ref2[0][0] - bad2[0][0] != 1940 * 64:
        errs.append(f"CE2 failed to expose missing block_start shift (124160): ref={ref2[0]} bad={bad2[0]}")

    # CE3: Multi-CTA dim3(1, rows=4) merge_peer seq race deadlock vs single-CTA grid=1
    def sim_merge_peer_sync(grid_y: int, rows: int) -> Tuple[int, int]:
        """Return (completed_rows, timed_out_ctas) when GPU0 writes peer_flag=1 once."""
        peer_flag = 1  # GPU0 writes seq=1 once after reducing all `rows` partials
        local_seq_rx = 0
        completed = 0
        timed_out = 0
        if grid_y == 1:
            # Single CTA increments local_seq_rx ONCE, waits peer_flag >= 1, loops all rows
            local_seq_rx += 1
            want = local_seq_rx
            if peer_flag >= want:
                completed = rows
            else:
                timed_out = 1
        else:
            # Multi-CTA bug: each CTA(0..grid_y-1) increments local_seq_rx -> want = 1,2,3,4!
            for _cta in range(grid_y):
                local_seq_rx += 1
                want = local_seq_rx
                if peer_flag >= want:
                    completed += 1
                else:
                    timed_out += 1
        return completed, timed_out

    ok_comp, ok_to = sim_merge_peer_sync(grid_y=1, rows=4)
    bad_comp, bad_to = sim_merge_peer_sync(grid_y=4, rows=4)
    if (ok_comp, ok_to) != (4, 0) or (bad_comp, bad_to) != (1, 3):
        errs.append(
            f"CE3 multi-CTA seq race model unexpected: single={(ok_comp, ok_to)}, multi={(bad_comp, bad_to)}"
        )

    # CE4: stage1 rollback WITHOUT abort_gpu0_wait stalls GPU0 & desyncs next step; WITH abort recovers cleanly
    def sim_stage1_rollback(call_abort: bool) -> Tuple[bool, bool]:
        """Return (gpu0_stalled_on_fail, next_step_healthy)."""
        g0_flag = 0
        g0_seq_expected = 0
        g1_seq_sent = 0
        # Step 1: launch_gpu0 arms GPU0 to wait for g0_flag >= 1
        g0_seq_expected += 1
        # stage1 fails before GPU1 sends x_act
        if call_abort:
            g1_seq_sent += 1
            g0_flag = g1_seq_sent  # abort wakes GPU0 cleanly (abort marker skips compute)
        gpu0_stalled = g0_flag < g0_seq_expected
        if gpu0_stalled:
            # GPU0 timed out without advancing g1_seq_sent -> next step seq mismatch!
            return True, False
        # Step 2: normal step succeeds with synchronized sequence numbers
        g0_seq_expected += 1
        g1_seq_sent += 1
        g0_flag = g1_seq_sent
        return False, (g0_flag == g0_seq_expected)

    stalled_no_abort, healthy_no_abort = sim_stage1_rollback(call_abort=False)
    stalled_abort, healthy_abort = sim_stage1_rollback(call_abort=True)
    if not (stalled_no_abort and not healthy_no_abort and not stalled_abort and healthy_abort):
        errs.append("CE4 stage1 rollback abort counterexample invariant failed")

    # CE5: Impossibility proof that 8B {token, prob} CANNOT reconstruct global prob (proving 16B necessity)
    # Two GPU0 distributions with identical (token=0, prob=0.5) but different max_val -> different global prob!
    # Case A: GPU0 logits [10.0, 10.0] -> (tok=0, prob0=0.5, max0=10.0, sum0=2.0); GPU1 logit [10.0] -> global prob = 1/3
    # Case B: GPU0 logits [0.0, 0.0]   -> (tok=0, prob0=0.5, max0=0.0,  sum0=2.0); GPU1 logit [10.0] -> global prob ~ 1.0
    _, out_a = simulate_single_vs_split(
        [{0: _blk_with(NEG_INF, s0=10.0, s1=10.0), 1: _blk_with(NEG_INF, s0=10.0)}],
        2, 128, default_val=NEG_INF,
    )
    _, out_b = simulate_single_vs_split(
        [{0: _blk_with(NEG_INF, s0=0.0, s1=0.0), 1: _blk_with(NEG_INF, s0=10.0)}],
        2, 128, default_val=NEG_INF,
    )
    if not (abs(out_a[0][1] - 1.0 / 3.0) < 1e-5 and abs(out_b[0][1] - 1.0) < 1e-4 and out_a[0][0] == 0 and out_b[0][0] == 64):
        errs.append(f"CE5 8B impossibility proof failed: out_a={out_a[0]} out_b={out_b[0]}")

    # CE6: Silent GPU1 fallback (do_prof1 bypass OR tail_logits fallback returning true without abort)
    # stalls GPU0 and permanently desynchronizes subsequent normal split steps!
    def sim_silent_gpu1_fallback(abort_on_fallback: bool) -> Tuple[bool, bool]:
        g0_flag = 0
        g0_rx = 0
        g1_tx = 0
        g1_flag = 0
        g0_tx = 0
        g1_rx = 0
        # Step 1: GPU0 armed by launch_gpu0 (waits g0_flag >= 1, then pushes g1_flag = 1)
        g0_rx += 1
        # GPU1 enters stage1, takes do_prof1 or tail_logits fallback, returns stage1=true!
        if abort_on_fallback:
            g1_tx += 1
            g0_flag = g1_tx          # abort wakes GPU0
            g0_tx += 1
            g1_flag = g0_tx          # GPU0 finishes and pushes partial
            g1_rx += 1               # abort drains g1_flag -> both sides synchronized!
        gpu0_timed_out = g0_flag < g0_rx
        if gpu0_timed_out:
            # GPU0 timed out -> g0_rx=1, g1_tx=0 -> next step sends g0_flag=1 while g0 waits >=2!
            g0_rx += 1               # Step 2 GPU0 waits >= 2
            g1_tx += 1               # Step 2 GPU1 sends 1
            g0_flag = g1_tx
            return True, (g0_flag >= g0_rx)
        # Step 2 normal split
        g0_rx += 1
        g1_tx += 1
        g0_flag = g1_tx
        return False, (g0_flag >= g0_rx)

    to_bad, step2_bad = sim_silent_gpu1_fallback(abort_on_fallback=False)
    to_ok, step2_ok = sim_silent_gpu1_fallback(abort_on_fallback=True)
    if not (to_bad and not step2_bad and not to_ok and step2_ok):
        errs.append(f"CE6 silent GPU1 fallback desync counterexample failed: bad={(to_bad, step2_bad)} ok={(to_ok, step2_ok)}")

    return errs


# ============================================================================
# Section 4: Meta-QA Self-Test (Golden 0-FP + 14 Single-Point Mutations 0-FN)
# ============================================================================

def build_golden_snapshot() -> Dict[str, str]:
    """Minimal faithful golden snapshot satisfying R1, R2, and R3 (must yield 0 FP)."""
    imma_hpp = """
#pragma once
#include <cstdint>
namespace herd::grouped_moe {
struct alignas(16) U3SplitPartial {
    float   max_val;
    int32_t idx;
    float   sum_exp;
    int32_t pad;
};
bool imma_u3_lmhead_argmax_half_prequant(
    const void* w_u4, const void* w_meta, const uint32_t* x_u32, const float* x_scales,
    float* bmax, int32_t* bidx, float* bsum, U3SplitPartial* out_partial,
    int block_start, int block_count, int logical_n_out, int rows, float out_scale, void* stream);
bool imma_u3_lmhead_argmax_half_merge_peer(
    const void* w_u4, const void* w_meta, const uint32_t* x_u32, const float* x_scales,
    float* bmax, int32_t* bidx, float* bsum, const U3SplitPartial* peer_partial,
    const volatile uint32_t* peer_flag, uint32_t* local_seq_rx, void* out_likeliest,
    int block_start, int block_count, int logical_n_out, int rows, float out_scale, void* stream);
}
"""
    imma_hip = """
#if defined(__MUSA_BUILD__)
namespace herd::grouped_moe {
__global__ void imma_u3_g256_dense_r1_argmax_range_kernel(
    const uint4* w_u4, const uint2* w_meta, const uint32_t* x_u32, const float* x_scales,
    float* bmax, int32_t* bidx, float* bsum, int block_start, int num_blocks, int logical_n_out, float out_scale) {
    __shared__ float sm[64];
    const int b64_local = int(blockIdx.x);
    const int b64_global = block_start + b64_local;
    const int r = int(threadIdx.x) & 63;
    const int row = b64_global * 64 + r;
    float v = 0.0f;
    sm[r] = (row < logical_n_out && !isnan(v)) ? v : -INFINITY;
}
template <int R>
__global__ void imma_u3_g256_dense_rN_argmax_range_kernel(
    const uint4* w_u4, const uint2* w_meta, const uint32_t* x_u32, const float* x_scales,
    float* bmax, int32_t* bidx, float* bsum, int block_start, int num_blocks, int logical_n_out,
    int total_rows, float out_scale) {
    __shared__ float sm[64];
    const int b64_local = int(blockIdx.x);
    const int b64_global = block_start + b64_local;
    const int r = int(threadIdx.x) & 63;
    const int row = b64_global * 64 + r;
    float v = 0.0f;
    sm[r] = (row < logical_n_out && !isnan(v)) ? v : -INFINITY;
}
__global__ void imma_u3_argmax_partial_kernel(
    const float* bmax, const int32_t* bidx, const float* bsum, U3SplitPartial* out_partial,
    int num_blocks, int rows) {
    __shared__ float sm_m[16];
    float m0 = -INFINITY, s0 = 0.0f; int32_t i0 = 0x7fffffff;
    u3_merge_online_argmax(m0, i0, s0, bmax[0], bidx[0], bsum[0]);
    out_partial[0].max_val = m0;
    out_partial[0].idx = i0;
    out_partial[0].sum_exp = s0;
    out_partial[0].pad = 0;
}
__global__ void imma_u3_argmax_final_merge_peer_kernel(
    const float* bmax, const int32_t* bidx, const float* bsum,
    const U3SplitPartial* peer_partial, const volatile uint32_t* peer_flag,
    uint32_t* local_seq_rx, U3LikeliestOut* out, int num_blocks, int n_vocab, int rows) {
    __shared__ float sm_m[16];
    if (threadIdx.x == 0) {
        const uint32_t want = ++local_seq_rx[0];
        const unsigned long long t0 = clock64();
        const unsigned long long max_cycles = 1ULL << 34;
        while (*peer_flag < want) {
            if (clock64() - t0 > max_cycles) break;
            unsigned long long spin = clock64();
            while (clock64() - spin < 64ULL) {}
        }
        __threadfence_system();
    }
    __syncthreads();
    for (int row = 0; row < rows; ++row) {
        float m0 = -INFINITY, s0 = 0.0f; int32_t i0 = 0x7fffffff;
        u3_merge_online_argmax(m0, i0, s0, peer_partial[row].max_val, peer_partial[row].idx, peer_partial[row].sum_exp);
        out[row].token = (i0 < n_vocab) ? i0 : 0;
        out[row].prob = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
    }
}
bool imma_u3_lmhead_argmax_half_prequant(
    const void* w_u4, const void* w_meta, const uint32_t* x_u32, const float* x_scales,
    float* bmax, int32_t* bidx, float* bsum, U3SplitPartial* out_partial,
    int block_start, int block_count, int logical_n_out, int rows, float out_scale, void* stream) {
    if (rows == 1) {
        imma_u3_g256_dense_r1_argmax_range_kernel<<<block_count, 256, 0, stream>>>(
            w_u4, w_meta, x_u32, x_scales, bmax, bidx, bsum, block_start, block_count, logical_n_out, out_scale);
    } else {
        imma_u3_g256_dense_rN_argmax_range_kernel<4><<<dim3(block_count, 1), 256, 0, stream>>>(
            w_u4, w_meta, x_u32, x_scales, bmax, bidx, bsum, block_start, block_count, logical_n_out, rows, out_scale);
    }
    imma_u3_argmax_partial_kernel<<<rows, 512, 0, stream>>>(bmax, bidx, bsum, out_partial, block_count, rows);
    return true;
}
bool imma_u3_lmhead_argmax_half_merge_peer(
    const void* w_u4, const void* w_meta, const uint32_t* x_u32, const float* x_scales,
    float* bmax, int32_t* bidx, float* bsum, const U3SplitPartial* peer_partial,
    const volatile uint32_t* peer_flag, uint32_t* local_seq_rx, void* out_likeliest,
    int block_start, int block_count, int logical_n_out, int rows, float out_scale, void* stream) {
    imma_u3_g256_dense_r1_argmax_range_kernel<<<block_count, 256, 0, stream>>>(
        w_u4, w_meta, x_u32, x_scales, bmax, bidx, bsum, block_start, block_count, logical_n_out, out_scale);
    imma_u3_argmax_final_merge_peer_kernel<<<1, 512, 0, stream>>>(
        bmax, bidx, bsum, peer_partial, peer_flag, local_seq_rx, out_likeliest, block_count, logical_n_out, rows);
    return true;
}
}
#endif
"""
    sym_hpp = """
#pragma once
namespace herd::grouped_moe {
bool sym_split_lmhead_enabled_by_env() noexcept;
bool sym_lmhead_split_ensure(const void* w_u4_gpu1, const void* w_meta_gpu1, int blocks, int logical_n_out);
bool sym_lmhead_launch_gpu0(int rows, float out_scale);
bool sym_lmhead_run_gpu1(const float* x_f32, int rows, float out_scale, void* picks_out);
void sym_lmhead_abort_gpu0_wait();
}
"""
    sym_hip = """
namespace herd::grouped_moe {
__global__ void sym_lmhead_publish_partial_kernel(uint32_t* dst_flag, uint32_t* seq) {
    __threadfence_system();
    *dst_flag = ++(*seq);
}
bool sym_split_lmhead_enabled_by_env() noexcept {
    const char* v = std::getenv("HERD_MUSA_SPLIT_LMHEAD");
    return !(v && v[0] == '0');
}
bool sym_lmhead_split_ensure(const void* w_u4_gpu1, const void* w_meta_gpu1, int blocks, int logical_n_out) {
    int half_blocks = blocks / 2;
    cudaSetDevice(0);
    cudaMalloc(&rt.lm_w_u4_0, half_blocks * 1024);
    cudaMalloc(&rt.lm_w_meta_0, half_blocks * 64);
    cudaMalloc(&rt.lm_x_u32_0, 4 * 4096);
    cudaMalloc(&rt.lm_flag_0, 4);
    cudaSetDevice(1);
    cudaMalloc(&rt.lm_partial_1, 4 * 16);
    cudaMalloc(&rt.lm_flag_1, 4);
    return true;
}
bool sym_lmhead_launch_gpu0(int rows, int logical_n_out, float out_scale, void* st0) {
    if (rows < 1 || rows > 8 || logical_n_out < 1) return false;
    sym_wait_flag_backoff_kernel<<<1, 32>>>(rt.lm_flag_0, rt.lm_seq_rx0, 0);
    return true;
}
bool sym_lmhead_run_gpu1(const float* x_f32, int rows, float out_scale, void* picks_out) {
    return true;
}
void sym_lmhead_abort_gpu0_wait() {
    sym_lmhead_publish_partial_kernel<<<1, 1>>>(rt.lm_flag_0, rt.lm_seq_1);
}
void sym_cleanup_all() {
    cudaSetDevice(0);
    cudaFree(rt.lm_w_u4_0);
    cudaFree(rt.lm_w_meta_0);
    cudaFree(rt.lm_x_u32_0);
    cudaFree(rt.lm_flag_0);
    cudaSetDevice(1);
    cudaFree(rt.lm_partial_1);
    cudaFree(rt.lm_flag_1);
}
}
"""
    seams_cpp = """
namespace herd::grouped_moe {
static bool sym_pp_gpu1_tail_logits(void* e1, int rows, bool split_lmhead) {
    if (split_lmhead) {
        if (sym_lmhead_run_gpu1(nullptr, rows, 1.0f, nullptr)) return true;
        sym_lmhead_abort_gpu0_wait();
    }
    return true;
}
static bool sym_pp_launch_stage1(void* e1, void* dst, void* eval_logits_dst, void* picks, bool split_lmhead = false) {
    std::vector<int> wkey;
    wkey.push_back(0x53594D10u | (eval_logits_dst ? 2u : 0u) | (picks ? 1u : 0u) | (e1->draft_ ? 4u : 0u) | (split_lmhead ? 8u : 0u));
    if (do_prof1) {
        if (split_lmhead) sym_lmhead_abort_gpu0_wait();
        return true;
    }
    return sym_pp_gpu1_tail_logits(e1, 1, split_lmhead);
}
static bool sym_pp_window_stage1(void* e1, int t, void* picks, bool split_lmhead = false) {
    std::vector<int> wkey;
    wkey.push_back(0x53594D30u | (picks ? 1u : 0u) | (e1->draft_ ? 4u : 0u) | (split_lmhead ? 8u : 0u));
    return sym_pp_gpu1_tail_logits(e1, t, split_lmhead);
}
static bool musa_sym_pp_eval(void* e0, void* e1, void* picks) {
    bool ep2_on = false;
    void* eff_picks = picks;
    bool use_split = !ep2_on && eff_picks && sym_split_lmhead_enabled_by_env() && sym_lmhead_split_ensure(nullptr, nullptr, 3880, 248320);
    if (use_split) sym_lmhead_launch_gpu0(1, 1.0f);
    if (!sym_pp_launch_stage1(e1, nullptr, nullptr, eff_picks, use_split)) {
        if (use_split) sym_lmhead_abort_gpu0_wait();
        return false;
    }
    return true;
}
static bool musa_sym_pp_window(void* e0, void* e1, int t, void* picks) {
    bool ep2_on = false;
    void* eff_picks = picks;
    bool use_split = !ep2_on && eff_picks && sym_split_lmhead_enabled_by_env() && sym_lmhead_split_ensure(nullptr, nullptr, 3880, 248320);
    if (use_split) sym_lmhead_launch_gpu0(t, 1.0f);
    if (!sym_pp_window_stage1(e1, t, eff_picks, use_split)) {
        if (use_split) sym_lmhead_abort_gpu0_wait();
        return false;
    }
    return true;
}
static bool musa_sym_pp_step3(void* e1, void* picks) {
    return sym_pp_launch_stage1(e1, nullptr, nullptr, picks);
}
static bool musa_sym_pp_step4(void* e1, void* picks) {
    return sym_pp_launch_stage1(e1, nullptr, nullptr, picks, false);
}
static bool musa_sym_pp_bgen_step(void* e1, void* picks) {
    return sym_pp_launch_stage1(e1, nullptr, nullptr, picks);
}
static bool musa_sym_pp_bgen_mtp_tiktok(void* e1, int t, void* picks) {
    return sym_pp_window_stage1(e1, t, picks, false);
}
}
"""
    return {
        "imma_hpp": imma_hpp,
        "imma_hip": imma_hip,
        "sym_hpp": sym_hpp,
        "sym_hip": sym_hip,
        "seams_cpp": seams_cpp,
    }


def run_all_audits(files: Dict[str, str]) -> List[str]:
    return (
        audit_r1_u3_split_kernels(files)
        + audit_r2_sym_pp_p2p_and_cleanup(files)
        + audit_r3_seams_gating_graphkey_abort(files)
    )


def run_meta_qa_mutations() -> List[str]:
    """Verify 0 FP on golden snapshot and 0 FN across 14 single-point negative mutations."""
    errs: List[str] = []
    golden = build_golden_snapshot()
    fp = run_all_audits(golden)
    if fp:
        errs.append(f"Meta-QA FALSE POSITIVE on golden snapshot: {fp}")
        return errs

    # Compact table of 17 single-point negative mutations: (id, target_key, old, new, expected_prefix)
    mutations: List[Tuple[str, str, str, str, str]] = [
        ("M01_missing_alignas16", "imma_hpp", "struct alignas(16) U3SplitPartial", "struct U3SplitPartial", "R1.1"),
        ("M02_multi_cta_merge_peer", "imma_hip", "imma_u3_argmax_final_merge_peer_kernel<<<1, 512", "imma_u3_argmax_final_merge_peer_kernel<<<dim3(1, rows), 512", "R1.7"),
        ("M03_non_system_threadfence", "imma_hip", "__threadfence_system();", "__threadfence();", "R1.6"),
        ("M04_missing_backoff_timeout", "imma_hip", "if (clock64() - t0 > max_cycles) break;\n            unsigned long long spin = clock64();\n            while (clock64() - spin < 64ULL) {}", "", "R1.6"),
        ("M05_range_missing_block_start", "imma_hip", "const int b64_global = block_start + b64_local;", "const int b64_global = b64_local;", "R1.4"),
        ("M06_env_default_off", "sym_hip", "return !(v && v[0] == '0');", "return v && v[0] == '1';", "R2.2"),
        ("M07_cleanup_leak_lm_buf", "sym_hip", "cudaFree(rt.lm_w_u4_0);", "", "R2.6"),
        ("M08_cleanup_event_destroy_sigabrt", "sym_hip", "cudaFree(rt.lm_flag_1);", "cudaFree(rt.lm_flag_1);\n    cudaEventDestroy(rt.ev);", "R2.6"),
        ("M09_wkey_missing_split_bit", "seams_cpp", "wkey.push_back(0x53594D30u | (picks ? 1u : 0u) | (e1->draft_ ? 4u : 0u) | (split_lmhead ? 8u : 0u));", "wkey.push_back(0x53594D30u | (picks ? 1u : 0u) | (e1->draft_ ? 4u : 0u));", "R3.1"),
        ("M10_wkey_bit_collision", "seams_cpp", "| (split_lmhead ? 8u : 0u));", "| (split_lmhead ? 4u : 0u));", "R3.1"),
        ("M11_multistream_enables_split", "seams_cpp", "return sym_pp_window_stage1(e1, t, picks, false);", "return sym_pp_window_stage1(e1, t, picks, true);", "R3.3"),
        ("M12_stage1_fail_missing_abort", "seams_cpp", "if (use_split) sym_lmhead_abort_gpu0_wait();", "", "R3.4"),
        ("M13_merge_peer_local_array_lmem", "imma_hip", "__shared__ float sm_m[16];\n    if (threadIdx.x == 0)", "__shared__ float sm_m[16];\n    float spill_buf[64];\n    if (threadIdx.x == 0)", "R1.3"),
        ("M14_missing_musa_build_guard", "imma_hip", "#if defined(__MUSA_BUILD__)", "#if 1", "R1.3"),
        ("M15_orphan_gpu0_wait_no_precheck", "sym_hip", "if (rows < 1 || rows > 8 || logical_n_out < 1) return false;", "if (rows < 1 || rows > 8) return false;", "R2.7"),
        ("M16_do_prof1_ignores_split_deadlock", "seams_cpp", "if (split_lmhead) sym_lmhead_abort_gpu0_wait();\n        return true;", "return true;", "R3.5"),
        ("M17_tail_silent_fallback_no_abort", "seams_cpp", "if (sym_lmhead_run_gpu1(nullptr, rows, 1.0f, nullptr)) return true;\n        sym_lmhead_abort_gpu0_wait();", "if (sym_lmhead_run_gpu1(nullptr, rows, 1.0f, nullptr)) return true;", "R3.6"),
    ]

    for mid, key, old, new, exp_prefix in mutations:
        mut = dict(golden)
        if old not in mut[key]:
            errs.append(f"Meta-QA setup bug in {mid}: anchor not found in golden[{key}]")
            continue
        mut[key] = mut[key].replace(old, new, 1)
        caught = run_all_audits(mut)
        if not any(c.startswith(exp_prefix) for c in caught):
            errs.append(f"Meta-QA FALSE NEGATIVE on {mid}: expected `{exp_prefix}`, got {caught}")

    return errs


# ============================================================================
# Section 5: Entry Point
# ============================================================================

def load_repo_files() -> Dict[str, str]:
    return {k: p.read_text(encoding="utf-8") for k, p in TARGET_FILES.items()}


def main(argv: Sequence[str]) -> int:
    self_test_only = "--self-test-only" in argv

    print("=== Wave M1B (O-22) Dual-GPU Split U3 lm_head Adversarial QA Suite ===")

    # R4: Always run math CCT, counterexamples, and Meta-QA first
    r4_cct_errs = run_r4_cct_matrix()
    r4_ce_errs = run_r4_counterexamples()
    r4_meta_errs = run_meta_qa_mutations()

    print(f"[R4-CCT]   20 2^N boundary cases : {'PASS' if not r4_cct_errs else f'FAIL ({len(r4_cct_errs)})'}")
    print(f"[R4-CE]    6 falsifying counterex: {'PASS' if not r4_ce_errs else f'FAIL ({len(r4_ce_errs)})'}")
    print(f"[R4-META]  Golden + 17 mutations : {'PASS' if not r4_meta_errs else f'FAIL ({len(r4_meta_errs)})'}")

    for e in r4_cct_errs + r4_ce_errs + r4_meta_errs:
        print(f"  ! {e}")

    if self_test_only:
        return 1 if (r4_cct_errs or r4_ce_errs or r4_meta_errs) else 0

    # R1..R3 against live repo workspace
    repo_files = load_repo_files()
    r1_errs = audit_r1_u3_split_kernels(repo_files)
    r2_errs = audit_r2_sym_pp_p2p_and_cleanup(repo_files)
    r3_errs = audit_r3_seams_gating_graphkey_abort(repo_files)

    print(f"[R1-KERN]  U3SplitPartial/kernels: {'PASS' if not r1_errs else f'RED ({len(r1_errs)} findings)'}")
    print(f"[R2-P2P]   P2P/env/0-leak cleanup: {'PASS' if not r2_errs else f'RED ({len(r2_errs)} findings)'}")
    print(f"[R3-SEAMS] gating/wkey/abort     : {'PASS' if not r3_errs else f'RED ({len(r3_errs)} findings)'}")

    for e in r1_errs + r2_errs + r3_errs:
        print(f"  - {e}")

    total_errs = len(r4_cct_errs) + len(r4_ce_errs) + len(r4_meta_errs) + len(r1_errs) + len(r2_errs) + len(r3_errs)
    print(f"=== Summary: {'ALL GREEN' if total_errs == 0 else f'FAIL/RED ({total_errs} total issues)'} ===")
    return 0 if total_errs == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
