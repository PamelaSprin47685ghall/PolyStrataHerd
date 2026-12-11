#!/usr/bin/env python3
"""Wave M3 Slice 3 (O-22b + O-22c): Dual-GPU Split blk.40 Draft lm_head &
Auxiliary BAR2 Kernel 2->1 Fusion — Adversarial TDD RED, 2^N CCT & Meta-QA Suite.

Scope (exact targets, zero upstream edits):
  - O-22b: Reuse GPU0's already-resident lm_w0_buf[0..1940) (0 extra VRAM, 0 extra copy)
           to split blk.40 draft lm_head (dr=131072 -> 2048 blocks = 1024 GPU0 + 1024 GPU1)
           on single-stream musa_sym_pp_draft ONLY, plus skip unused 32 KiB `own` copy
           when e->opt_.window <= 2 (single-step MTP never reads `own`).
  - O-22c: Eliminate 2 auxiliary kernel launches + 2 cross-kernel CsFence barriers on O-22:
           (1) GPU1 fuses imma_quant_compact_u8 + sym_bar2_push_compact_x_kernel into
               sym_quant_and_bar2_push_compact_x_kernel (rows==1 strictly 0 atomicAdd per
               S80 Static Global-Atomic Degrade Law: .global_atomic_count > 0 => 3.65x slower!).
           (2) GPU0 fuses imma_u3_argmax_partial_kernel + sym_bar2_push_u3_partial_kernel into
               single-CTA 512T zero-atomic imma_u3_argmax_partial_and_bar2_push_kernel.

Ordered Requirements (error-prone first):
  R1: split_blocks_override=0 ABI, strict bounds (1 <= use_half <= rt.lm_half_blocks,
      total_use = ceil(logical_n_out / 64) > use_half, hi_blocks = total_use - use_half),
      scratch sizing with use_half, and 0 extra GPU0 weight VRAM allocation.
  R2: Top-level single-stream musa_sym_pp_draft split gating, Whole-Draft Graph wkey
      isolation of split_blocks (prevents single/multi-stream graph cross-replay deadlock),
      strict multi-stream exclusion (draft_many & bgen_mtp_tiktok), and mandatory
      sym_lmhead_abort_gpu0_wait on every failure/fallback/exception path (zero orphan waits).
  R3: Skip 32 KiB `own` D2D memcpy in sym_pp_draft_step_fused_argmax when window <= 2
      while preserving it for chained MTP (window > 2 / >= 3).
  R4: GPU1 fused quant+BAR2 kernel (writes local cx AND peer BAR2, __syncthreads() ->
      __threadfence_system() -> monotonic seq/flag, zero-input 0x80808080u guard,
      rows==1 strictly 0 atomicAdd even in dead branches), invoked by sym_lmhead_run_gpu1
      without dual-launch (imma_quant_compact_u8 + sym_bar2_push_compact_x_kernel).
  R5: GPU0 fused single-CTA 512T partial+BAR2 kernel (0 atomicAdd, grid=1 multi-row loop,
      u3_merge_online_argmax, __threadfence_system() -> monotonic seq/flag, #if __MUSA_BUILD__),
      used by sym_lmhead_launch_gpu0 without trailing sym_bar2_push_u3_partial_kernel.
  R6: Zero local stack arrays (0 B LMEM) across all new __global__ kernels and zero
      cudaMemcpyPeer / cudaMemcpyPeerAsync across all target files.
"""

from __future__ import annotations

import math
import pathlib
import re
import struct
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
TARGET_FILES = {
    "imma_hpp": REPO_ROOT / "features/grouped-moe/src/imma_u4_experts.hpp",
    "imma_hip": REPO_ROOT / "features/grouped-moe/src/imma_u4_experts.hip",
    "sym_hpp": REPO_ROOT / "features/grouped-moe/src/musa_sym_pp.hpp",
    "sym_hip": REPO_ROOT / "features/grouped-moe/src/musa_sym_pp.hip",
    "seams_cpp": REPO_ROOT / "features/grouped-moe/src/seams.cpp",
}

ATOMIC_RE = re.compile(
    r"\batomic(?:Add|Sub|Exch|CAS|Min|Max|Inc|Dec|And|Or|Xor)(?:_system|_block)?\s*\("
)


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
            q = c
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == q:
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
            q = c
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == q:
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


def find_function_definitions(src: str, func_name: str) -> List[Tuple[str, str, int, str]]:
    """Find definitions of `func_name(...) { ... }` -> [(params, body, pos, prefix)]."""
    results: List[Tuple[str, str, int, str]] = []
    pat = re.compile(rf"(?<![\w~:])\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(src):
        # Reject call expressions like `obj.foo(` or `foo::bar(` where preceding token is `.` or `->`
        pre_idx = m.start() - 1
        while pre_idx >= 0 and src[pre_idx].isspace():
            pre_idx -= 1
        if pre_idx >= 0 and src[pre_idx] in (".", "=", "(", ",", "?", "!", "+", "-", "*", "/", "&", "|"):
            continue
        if pre_idx >= 1 and src[pre_idx - 1 : pre_idx + 1] == "->":
            continue
        try:
            paren_grp, after_paren = extract_paren_group(src, m.end() - 1)
        except ValueError:
            continue
        # Skip trailing qualifiers (const, noexcept, override, attributes)
        j = after_paren
        n = len(src)
        while j < n:
            while j < n and src[j].isspace():
                j += 1
            m_q = re.match(r"(?:const|noexcept(?:\([^)]*\))?|override|final)\b", src[j:])
            if m_q:
                j += m_q.end()
                continue
            break
        if j < n and src[j] == "{":
            try:
                body, _ = extract_brace_block(src, j)
            except ValueError:
                continue
            prefix_start = max(0, m.start() - 260)
            prefix = src[prefix_start : m.start()]
            results.append((paren_grp[1:-1], body, m.start(), prefix))
    return results


def find_declarations(src: str, func_name: str) -> List[str]:
    """Find prototypes `func_name(...) ...;` -> [params]."""
    results: List[str] = []
    pat = re.compile(rf"(?<![\w~.:])\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(src):
        try:
            paren_grp, after_paren = extract_paren_group(src, m.end() - 1)
        except ValueError:
            continue
        tail = src[after_paren : after_paren + 80]
        if re.match(r"\s*(?:const|noexcept(?:\([^)]*\))?|\s)*;", tail):
            results.append(paren_grp[1:-1])
    return results


def split_top_level_args(arg_str: str) -> List[str]:
    """Split comma-separated arguments respecting nested (), {}, <>."""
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


def extract_calls(body: str, callee_name: str) -> List[Tuple[str, List[str], int, str]]:
    """Find call/launch sites of `callee_name[<...>][<<<...>>>](...)`."""
    calls: List[Tuple[str, List[str], int, str]] = []
    pat = re.compile(rf"(?<![\w.])\b{re.escape(callee_name)}\b")
    n = len(body)
    for m in pat.finditer(body):
        j = m.end()
        while j < n and body[j].isspace():
            j += 1
        # Optional template args <...>
        if j < n and body[j] == "<" and (j + 1 >= n or body[j + 1] != "<"):
            depth = 0
            while j < n:
                if body[j] == "<":
                    depth += 1
                elif body[j] == ">":
                    depth -= 1
                    if depth == 0:
                        j += 1
                        break
                j += 1
            while j < n and body[j].isspace():
                j += 1
        # Optional CUDA/HIP launch config <<<...>>>
        launch_cfg = ""
        if body[j : j + 3] == "<<<":
            end_cfg = body.find(">>>", j + 3)
            if end_cfg < 0:
                continue
            launch_cfg = body[j + 3 : end_cfg].strip()
            j = end_cfg + 3
            while j < n and body[j].isspace():
                j += 1
        if j >= n or body[j] != "(":
            continue
        try:
            grp, _ = extract_paren_group(body, j)
        except ValueError:
            continue
        inner = grp[1:-1].strip()
        calls.append((inner, split_top_level_args(inner), m.start(), launch_cfg))
    return calls


def is_inside_musa_build_guard(src: str, pos: int) -> bool:
    """Return True if `pos` lies inside an active `#if defined(__MUSA_BUILD__)` block."""
    stack: List[Tuple[str, bool]] = []
    line_start = 0
    for m in re.finditer(r"[^\n]*\n?", src[:pos]):
        line = m.group(0).strip()
        line_start = m.end()
        if not line.startswith("#"):
            continue
        if re.match(r"#\s*if(?:def|ndef)?\b", line):
            is_musa = bool(
                re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|ifdef\s+__MUSA_BUILD__", line)
                and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)|ifndef\s+__MUSA_BUILD__", line)
            )
            stack.append((line, is_musa))
        elif re.match(r"#\s*elif\b", line):
            if stack:
                is_musa = bool(
                    re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", line)
                    and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", line)
                )
                stack[-1] = (line, is_musa)
        elif re.match(r"#\s*else\b", line):
            if stack:
                orig, was_musa = stack[-1]
                neg_musa = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)|ifndef\s+__MUSA_BUILD__", orig))
                stack[-1] = (line, neg_musa and not was_musa)
        elif re.match(r"#\s*endif\b", line):
            if stack:
                stack.pop()
    _ = line_start
    return any(flag for _, flag in stack)


def scan_local_stack_arrays(body: str) -> List[str]:
    """Detect non-__shared__, non-static, non-constexpr local arrays inside kernel bodies."""
    findings: List[str] = []
    stmt_re = re.compile(
        r"(?:^|[;{}])\s*"
        r"(?P<quals>(?:(?:__shared__|__constant__|static|constexpr|const|volatile|unsigned|signed|struct)\s+)*)"
        r"(?P<type>[A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)\s+"
        r"(?P<name>[A-Za-z_]\w*)\s*\[\s*(?P<size>[^\]\n;]+)\s*\]\s*(?:=|;)",
        re.MULTILINE,
    )
    skip_types = {"return", "delete", "new", "sizeof", "alignof", "case", "else", "typedef", "using"}
    for m in stmt_re.finditer(body):
        quals = m.group("quals")
        ty = m.group("type")
        name = m.group("name")
        size = m.group("size").strip()
        if ty in skip_types:
            continue
        if any(q in quals for q in ("__shared__", "__constant__", "static", "constexpr")):
            continue
        findings.append(f"{ty} {name}[{size}]")
    return findings


def strip_if_constexpr_branch(body: str, tparam: str, remove_when_true: bool = True) -> str:
    """Strip compile-time-eliminated `if constexpr (<tparam>)` branch for static atomic audit.

    When `remove_when_true=True`, simulates instantiating the kernel with `<tparam> = false`
    (e.g., `MULTI_ROW = false` for rows == 1): removes the `then` branch of `if constexpr (tparam)`
    and removes the `else` branch of `if constexpr (!tparam)`. Runtime `if (...)` branches are
    NEVER stripped because on MTT S80 (mp_21), even a dead runtime atomicAdd pollutes ELF
    `.global_atomic_count` and degrades the entire kernel by ~3.65x!
    """
    out: List[str] = []
    i = 0
    n = len(body)
    pat = re.compile(r"\bif\s+constexpr\s*\(")
    while i < n:
        m = pat.search(body, i)
        if not m:
            out.append(body[i:])
            break
        out.append(body[i : m.start()])
        try:
            cond_grp, after_cond = extract_paren_group(body, m.end() - 1)
        except ValueError:
            out.append(body[m.start() :])
            break
        cond = re.sub(r"\s+", "", cond_grp[1:-1])
        is_pos = cond in (tparam, f"({tparam})", f"{tparam}==true", f"true=={tparam}")
        is_neg = cond in (f"!{tparam}", f"(!{tparam})", f"{tparam}==false", f"false=={tparam}")
        if not (is_pos or is_neg):
            out.append(body[m.start() : after_cond])
            i = after_cond
            continue

        # Parse then-statement (brace block or single semicolon statement)
        j = after_cond
        while j < n and body[j].isspace():
            j += 1
        if j < n and body[j] == "{":
            then_blk, after_then = extract_brace_block(body, j)
        else:
            semi = body.find(";", j)
            if semi < 0:
                out.append(body[m.start() :])
                break
            then_blk, after_then = body[j : semi + 1], semi + 1

        # Optional else-statement
        k = after_then
        while k < n and body[k].isspace():
            k += 1
        else_blk = ""
        after_else = after_then
        if body[k : k + 4] == "else" and (k + 4 >= n or not (body[k + 4].isalnum() or body[k + 4] == "_")):
            e = k + 4
            while e < n and body[e].isspace():
                e += 1
            if e < n and body[e] == "{":
                else_blk, after_else = extract_brace_block(body, e)
            else:
                semi = body.find(";", e)
                if semi >= 0:
                    else_blk, after_else = body[e : semi + 1], semi + 1

        # Keep only the active branch for <tparam> == (not remove_when_true)
        keep_then = (is_neg if remove_when_true else is_pos)
        out.append(then_blk if keep_then else else_blk)
        i = after_else
    return "".join(out)


def extract_bool_template_param(prefix: str) -> Optional[str]:
    """Return bool template parameter name from `template <..., bool PARAM, ...>` if present."""
    m_tpl = re.search(r"\btemplate\s*<([^>]*)>", prefix)
    if not m_tpl:
        return None
    m_b = re.search(r"\bbool\s+([A-Za-z_]\w*)\b", m_tpl.group(1))
    return m_b.group(1) if m_b else None


def has_split_override_param(params: str) -> Optional[str]:
    """Return parameter name if `int <name>` with default `= 0` (split override) is present."""
    args = split_top_level_args(params)
    if not args:
        return None
    # Wave M10-I allows an optional trailing `bool need_own = ...` after `int split_blocks = 0`.
    candidates = [args[-1]]
    if len(args) >= 2 and re.search(r"\bbool\s+\w+\s*=\s*(?:true|false)\s*$", args[-1]):
        candidates.append(args[-2])
    for cand in candidates:
        m = re.search(r"\bint\s+([A-Za-z_]\w*)\s*(?:=\s*0)?\s*$", cand)
        if m and re.search(r"(?:split|override|half|block)", m.group(1), re.IGNORECASE):
            return m.group(1)
    return None


# ============================================================================
# Section 2: Ordered Contract Auditors (R1..R6)
# ============================================================================

def audit_r1_split_override_and_zero_vram(files: Dict[str, str]) -> List[str]:
    """R1 (O-22b): split_blocks_override=0 ABI, strict bounds, logical_n_out hi_blocks, 0 extra VRAM."""
    errs: List[str] = []
    sym_hpp = strip_comments(files["sym_hpp"])
    sym_hip = strip_comments(files["sym_hip"])

    # R1.1 Header prototypes must expose `int <split_blocks_override> = 0`
    for fn, min_args in (("sym_lmhead_launch_gpu0", 5), ("sym_lmhead_run_gpu1", 10)):
        decls = find_declarations(sym_hpp, fn)
        if not decls:
            errs.append(f"R1.1: musa_sym_pp.hpp missing declaration `{fn}`")
            continue
        p = decls[0]
        p_list = split_top_level_args(p)
        if len(p_list) < min_args or not re.search(r"\bint\s+\w*(?:split|override|half|block)\w*\s*=\s*0\s*$", p_list[-1], re.I):
            errs.append(
                f"R1.1: musa_sym_pp.hpp `{fn}` must add default `int split_blocks_override = 0` "
                f"(got {len(p_list)} params: `{p_list[-1] if p_list else ''}`)"
            )

    # R1.2 sym_lmhead_launch_gpu0 definition: override bounds & scratch sizing BEFORE wait kernel
    l0_defs = find_function_definitions(sym_hip, "sym_lmhead_launch_gpu0")
    if not l0_defs:
        errs.append("R1.2: musa_sym_pp.hip missing definition `sym_lmhead_launch_gpu0`")
    else:
        params0, body0, _, _ = l0_defs[0]
        ov0 = has_split_override_param(params0)
        if not ov0:
            errs.append("R1.2: `sym_lmhead_launch_gpu0` definition missing `int split_blocks_override` param")
        else:
            # Find effective half-blocks local variable derived from ov0 (or fallback to ov0 itself)
            m_uh = re.search(
                rf"\bconst\s+int\s+([A-Za-z_]\w*)\s*=\s*[^;]*\b{re.escape(ov0)}\b[^;]*;",
                body0,
            )
            if not m_uh:
                m_uh = re.search(rf"\bint\s+([A-Za-z_]\w*)\s*=\s*[^;]*\b{re.escape(ov0)}\b[^;]*;", body0)
            uh = m_uh.group(1) if m_uh else ov0

            # Must validate BEFORE launching sym_wait_flag_backoff_kernel!
            wait_pos = body0.find("sym_wait_flag_backoff_kernel")
            pre_wait = body0[:wait_pos] if wait_pos >= 0 else body0

            # Upper bound: uh <= rt.lm_half_blocks (prevents GPU0 lm_w0_buf OOB read!)
            has_upper = bool(
                re.search(rf"\b{re.escape(uh)}\s*>\s*rt\.lm_half_blocks\b", pre_wait)
                or re.search(rf"\brt\.lm_half_blocks\s*<\s*{re.escape(uh)}\b", pre_wait)
                or re.search(rf"\b{re.escape(ov0)}\s*>\s*rt\.lm_half_blocks\b", pre_wait)
                or re.search(rf"!\s*\([^)]*\b{re.escape(uh)}\s*<=\s*rt\.lm_half_blocks\b", pre_wait)
            )
            if not has_upper:
                errs.append(
                    f"R1.2: `sym_lmhead_launch_gpu0` must guard `{uh} <= rt.lm_half_blocks` BEFORE "
                    "launching `sym_wait_flag_backoff_kernel` (prevents GPU0 lm_w0_buf OOB read)"
                )

            # Negative override guard: MUST reject split_blocks_override < 0 explicitly (no silent fallback!)
            if not re.search(rf"\b{re.escape(ov0)}\s*<\s*0\b", pre_wait):
                errs.append(
                    f"R1.2: `sym_lmhead_launch_gpu0` must explicitly reject `{ov0} < 0` before wait kernel "
                    "(do not silently treat negative override as full-vocab `rt.lm_half_blocks`)"
                )
            # Lower guard: uh >= 1
            if not re.search(rf"\b{re.escape(uh)}\s*(?:<\s*1|<=\s*0)\b", pre_wait):
                errs.append(f"R1.2: `sym_lmhead_launch_gpu0` must guard `{uh} >= 1` before wait kernel")

            # logical_n_out total_use > uh guard (prevents GPU1 hi_blocks <= 0 deadlock!)
            has_total_guard = bool(
                re.search(r"logical_n_out\s*\+\s*63", pre_wait)
                and (
                    re.search(rf"\b{re.escape(uh)}\s*>=\s*\w+", pre_wait)
                    or re.search(rf"\w+\s*<=\s*{re.escape(uh)}\b", pre_wait)
                    or re.search(rf"\w+\s*-\s*{re.escape(uh)}\s*(?:<\s*1|<=\s*0)", pre_wait)
                )
            )
            if not has_total_guard:
                errs.append(
                    f"R1.2: `sym_lmhead_launch_gpu0` must verify `ceil(logical_n_out/64) > {uh}` "
                    "before launching wait kernel (prevents GPU1 hi_blocks<=0 orphan deadlock)"
                )

            # GPU0 kernel launch must pass `uh` (not hardcoded `rt.lm_half_blocks`) as num_blocks
            post_wait = body0[wait_pos:] if wait_pos >= 0 else body0
            if not re.search(rf"\b{re.escape(uh)}\b", post_wait):
                errs.append(
                    f"R1.2: `sym_lmhead_launch_gpu0` computes `{uh}` but never passes it to GPU0 argmax call"
                )
            # Scratch check should use `uh` (or conservative rt.lm_half_blocks >= uh, both safe, check uh*64<=n_pad0)
            if not re.search(rf"\b(?:{re.escape(uh)}|rt\.lm_half_blocks)\s*\*\s*64\s*>\s*n_pad0\b", pre_wait):
                errs.append("R1.2: `sym_lmhead_launch_gpu0` missing `blocks * 64 <= n_pad0` guard before wait kernel")

    # R1.3 sym_lmhead_run_gpu1 definition: override bounds + logical_n_out truncation for hi_blocks!
    r1_defs = find_function_definitions(sym_hip, "sym_lmhead_run_gpu1")
    if not r1_defs:
        errs.append("R1.3: musa_sym_pp.hip missing definition `sym_lmhead_run_gpu1`")
    else:
        params1, body1, _, _ = r1_defs[0]
        ov1 = has_split_override_param(params1)
        if not ov1:
            errs.append("R1.3: `sym_lmhead_run_gpu1` definition missing `int split_blocks_override` param")
        else:
            m_uh1 = re.search(
                rf"\b(?:const\s+)?int\s+([A-Za-z_]\w*)\s*=\s*[^;]*\b{re.escape(ov1)}\b[^;]*;",
                body1,
            )
            uh1 = m_uh1.group(1) if m_uh1 else ov1

            if not re.search(rf"\b{re.escape(ov1)}\s*<\s*0\b", body1):
                errs.append(
                    f"R1.3: `sym_lmhead_run_gpu1` must explicitly reject `{ov1} < 0` "
                    "(do not silently treat negative override as full-vocab `rt.lm_half_blocks`)"
                )
            has_upper1 = bool(
                re.search(rf"\b{re.escape(uh1)}\s*>\s*rt\.lm_half_blocks\b", body1)
                or re.search(rf"\brt\.lm_half_blocks\s*<\s*{re.escape(uh1)}\b", body1)
                or re.search(rf"\b{re.escape(ov1)}\s*>\s*rt\.lm_half_blocks\b", body1)
            )
            if not has_upper1:
                errs.append(f"R1.3: `sym_lmhead_run_gpu1` must guard `{uh1} <= rt.lm_half_blocks`")

            # CRITICAL O-22b check: hi_blocks MUST cap by logical_n_out (e.g. (logical_n_out + 63) / 64),
            # NOT raw `n_pad / 64 - use_half`, otherwise blk.40 (dr=131072) scans 2856 blocks instead of 1024!
            has_logical_cap = bool(
                re.search(r"logical_n_out\s*\+\s*63", body1)
                and re.search(rf"\bhi_blocks\s*=\s*[^;]*-\s*{re.escape(uh1)}\b", body1)
            )
            # Also accept direct expression `hi_blocks = std::min(total_blocks, (logical_n_out + 63) / 64) - uh1`
            if not has_logical_cap:
                errs.append(
                    f"R1.3: `sym_lmhead_run_gpu1` MUST compute `hi_blocks` from `ceil(logical_n_out / 64)` "
                    f"(capped by `total_blocks`) minus `{uh1}`, so blk.40 (dr=131072) scans 1024 blocks not 2856!"
                )

            # merge_peer call must receive block_start == uh1 (not hardcoded rt.lm_half_blocks)
            mp_calls = extract_calls(body1, "imma_u3_lmhead_argmax_half_merge_peer")
            if not mp_calls:
                errs.append("R1.3: `sym_lmhead_run_gpu1` missing call to `imma_u3_lmhead_argmax_half_merge_peer`")
            else:
                _, mp_args, _, _ = mp_calls[0]
                if len(mp_args) < 6 or not re.search(rf"\b{re.escape(uh1)}\b", mp_args[3]):
                    errs.append(
                        f"R1.3: `imma_u3_lmhead_argmax_half_merge_peer` arg[3] (block_start) must use `{uh1}`, "
                        f"got `{mp_args[3] if len(mp_args) > 3 else ''}`"
                    )

    # R1.4 Zero extra GPU0 weight buffer VRAM (reuse rt.lm_w0_buf only!)
    extra_w0_alloc = re.findall(
        r"cudaMalloc\s*\(\s*&\s*rt\.(?:lm_draft_w0|draft_lm_w0|lm_w0_draft|lm_w0_buf2)\w*",
        sym_hip,
    )
    if extra_w0_alloc:
        errs.append(f"R1.4: O-22b forbids allocating a second GPU0 weight buffer (0 extra VRAM): {extra_w0_alloc}")

    return errs


def audit_r2_draft_routing_wkey_and_no_orphan(files: Dict[str, str]) -> List[str]:
    """R2 (O-22b): Single-stream musa_sym_pp_draft split, wkey isolation, multi-stream ban, zero orphan waits."""
    errs: List[str] = []
    seams = strip_comments(files["seams_cpp"])

    # R2.1 sym_pp_draft_step_fused_argmax must accept `int split_blocks = 0` and include it in wkey
    step_defs = find_function_definitions(seams, "sym_pp_draft_step_fused_argmax")
    if not step_defs:
        errs.append("R2.1: seams.cpp missing `sym_pp_draft_step_fused_argmax`")
    else:
        s_params, s_body, _, _ = step_defs[0]
        sb_param = has_split_override_param(s_params)
        if not sb_param:
            errs.append(
                "R2.1: `sym_pp_draft_step_fused_argmax` must accept trailing `int split_blocks = 0` parameter"
            )
        else:
            # Must isolate Whole-Draft Graph cache key `wkey` with `split_blocks`!
            has_wkey_sb = bool(
                re.search(rf"\bwkey\.push_back\s*\([^;]*\b{re.escape(sb_param)}\b[^;]*\)", s_body)
            )
            if not has_wkey_sb:
                errs.append(
                    f"R2.1: `sym_pp_draft_step_fused_argmax` MUST push `{sb_param}` into `wkey` "
                    "(without wkey isolation, draft_many replays a split Graph and deadlocks GPU1!)"
                )

            # Must dispatch to sym_lmhead_run_gpu1 when split_blocks > 0
            rg1_calls = extract_calls(s_body, "sym_lmhead_run_gpu1")
            if not rg1_calls:
                errs.append(
                    "R2.1: `sym_pp_draft_step_fused_argmax` missing `sym_lmhead_run_gpu1` dispatch when split_blocks > 0"
                )
            else:
                _, rg1_args, _, _ = rg1_calls[0]
                if len(rg1_args) < 10 or not re.search(rf"\b{re.escape(sb_param)}\b", rg1_args[-1]):
                    errs.append(
                        f"R2.1: `sym_lmhead_run_gpu1` call in `sym_pp_draft_step_fused_argmax` must pass `{sb_param}` "
                        f"as split_blocks_override (got {len(rg1_args)} args)"
                    )

            # Must abort GPU0 wait if sym_lmhead_run_gpu1 fails inside fallback path (zero orphan wait!)
            if "sym_lmhead_abort_gpu0_wait" not in s_body:
                errs.append(
                    "R2.1: `sym_pp_draft_step_fused_argmax` must call `sym_lmhead_abort_gpu0_wait` "
                    "if split `sym_lmhead_run_gpu1` fails before falling back to single-GPU argmax"
                )

    # R2.2 musa_sym_pp_draft top-level e->next_ single-stream split launch + abort on failure/exception
    dr_defs = find_function_definitions(seams, "musa_sym_pp_draft")
    if not dr_defs:
        errs.append("R2.2: seams.cpp missing `musa_sym_pp_draft`")
    else:
        _, dr_body, _, _ = dr_defs[0]
        for sym, desc in (
            ("sym_split_lmhead_enabled_by_env", "env gate"),
            ("sym_lmhead_split_ensure", "lazy GPU0 half-weight ensure"),
            ("sym_lmhead_launch_gpu0", "GPU0 half-lm_head launch"),
            ("sym_lmhead_abort_gpu0_wait", "mandatory GPU0 abort guard on failure/exception"),
        ):
            if sym not in dr_body:
                errs.append(f"R2.2: `musa_sym_pp_draft` missing `{sym}` ({desc})")

        # launch_gpu0 must pass 5th arg (split_blocks_override) for blk.40 half-split
        lg0_calls = extract_calls(dr_body, "sym_lmhead_launch_gpu0")
        if lg0_calls:
            _, lg0_args, _, _ = lg0_calls[0]
            if len(lg0_args) < 5:
                errs.append(
                    f"R2.2: `musa_sym_pp_draft` calls `sym_lmhead_launch_gpu0` with {len(lg0_args)} args; "
                    "must pass 5th `split_blocks_override` arg for blk.40!"
                )

        # Must guard against EP=2 (GPU0 busy in EP=2 mode -> AB-BA deadlock hazard!)
        if "sym_ep2_is_ready" not in dr_body:
            errs.append(
                "R2.2: `musa_sym_pp_draft` must gate blk.40 split on `!sym_ep2_is_ready()` "
                "(otherwise GPU0 waits on lm_flag0 while GPU1 blk.40 MoE waits on EP=2 GPU0 -> AB-BA deadlock!)"
            )

        # Abort guard must be exception-safe (either inside `catch (...)` or an RAII destructor `~Guard()`)
        has_exc_safe_abort = bool(
            re.search(r"\bcatch\s*\([^)]*\)\s*\{[^}]*sym_lmhead_abort_gpu0_wait", dr_body, re.S)
            or re.search(r"~[A-Za-z_]\w*\s*\(\s*\)[^{]*\{[^}]*sym_lmhead_abort_gpu0_wait", dr_body, re.S)
        )
        if not has_exc_safe_abort:
            errs.append(
                "R2.2: `musa_sym_pp_draft` must protect `sym_lmhead_abort_gpu0_wait` with RAII destructor "
                "or `try { ... } catch (...)` so an exception in `sym_pp_draft_step_fused_argmax` never leaks an orphan GPU0 wait!"
            )

        # Must invoke sym_pp_draft_step_fused_argmax with split_blocks argument on e->next_ path
        f_calls = extract_calls(dr_body, "sym_pp_draft_step_fused_argmax")
        has_split_arg_call = any(len(args) >= 8 for _, args, _, _ in f_calls)
        if not has_split_arg_call:
            errs.append(
                "R2.2: `musa_sym_pp_draft` must call `sym_pp_draft_step_fused_argmax(..., split_blocks)` "
                "on top-level single-stream `e->next_` path"
            )

    # R2.3 Multi-stream callers MUST NOT enable blk.40 split when GPU0 is concurrently busy!
    # Wave M4-C permits split blk.40 ONLY in `musa_sym_pp_bgen_mtp_tiktok` strictly inside `if (N == 2)`
    # gated by `HERD_MUSA_B2_SPLIT_DRAFT` + `sym_lmhead_abort_gpu0_wait` RAII guard; `draft_many` and N >= 3 MUST NEVER split!
    for mfn in ("musa_sym_pp_draft_many", "musa_sym_pp_bgen_mtp_tiktok"):
        mdefs = find_function_definitions(seams, mfn)
        if not mdefs:
            errs.append(f"R2.3: seams.cpp missing multi-stream function `{mfn}`")
            continue
        _, mbody, _, _ = mdefs[0]
        if mfn == "musa_sym_pp_bgen_mtp_tiktok" and (
            "sym_lmhead_launch_gpu0" in mbody or "HERD_MUSA_B2_SPLIT_DRAFT" in mbody
        ):
            n2_blocks = []
            for n2_m in re.finditer(r"\bif\s*\(\s*N\s*==\s*2\s*\)\s*\{", mbody):
                depth = 0
                end_n2 = n2_m.end() - 1
                for i in range(n2_m.end() - 1, len(mbody)):
                    if mbody[i] == "{":
                        depth += 1
                    elif mbody[i] == "}":
                        depth -= 1
                        if depth == 0:
                            end_n2 = i + 1
                            break
                n2_blocks.append((n2_m.start(), end_n2))
            if not n2_blocks or "HERD_MUSA_B2_SPLIT_DRAFT" not in mbody or "sym_lmhead_abort_gpu0_wait" not in mbody:
                errs.append(f"R2.3: multi-stream `{mfn}` MUST NOT launch split lm_head (GPU0 is busy!)")
            else:
                # Strip all `if (N == 2) { ... }` blocks; everything outside (including `else` N >= 3) must remain split-free!
                outside_parts = []
                prev_end = 0
                for s_pos, e_pos in n2_blocks:
                    if s_pos >= prev_end:
                        outside_parts.append(mbody[prev_end:s_pos])
                        prev_end = e_pos
                outside_parts.append(mbody[prev_end:])
                outside_n2 = "".join(outside_parts)
                if "sym_lmhead_launch_gpu0" in outside_n2 or "sym_lmhead_run_gpu1" in outside_n2:
                    errs.append(f"R2.3: multi-stream `{mfn}` MUST NOT launch split lm_head outside N == 2 (GPU0 is busy!)")
                for _, args, _, _ in extract_calls(outside_n2, "sym_pp_draft_step_fused_argmax"):
                    if len(args) >= 8:
                        arg8 = re.sub(r"\s+", "", args[7])
                        if arg8 not in ("0", "/*split_blocks=*/0", "split_blocks"):
                            errs.append(
                                f"R2.3: multi-stream `{mfn}` passes non-zero split_blocks `{args[7]}` outside N == 2!"
                            )
            continue
        if "sym_lmhead_launch_gpu0" in mbody or "sym_lmhead_run_gpu1" in mbody:
            errs.append(f"R2.3: multi-stream `{mfn}` MUST NOT launch split lm_head (GPU0 is busy!)")
        for _, args, _, _ in extract_calls(mbody, "sym_pp_draft_step_fused_argmax"):
            if len(args) >= 8:
                arg8 = re.sub(r"\s+", "", args[7])
                if arg8 not in ("0", "/*split_blocks=*/0"):
                    errs.append(
                        f"R2.3: multi-stream `{mfn}` passes non-zero split_blocks `{args[7]}` to "
                        "`sym_pp_draft_step_fused_argmax` (must be 0 or omitted)!"
                    )

    return errs


def audit_r3_skip_own_copy_single_step_mtp(files: Dict[str, str]) -> List[str]:
    """R3 (O-22b): Skip 32 KiB `own` copy when window <= 2; preserve for window > 2."""
    errs: List[str] = []
    seams = strip_comments(files["seams_cpp"])
    step_defs = find_function_definitions(seams, "sym_pp_draft_step_fused_argmax")
    if not step_defs:
        errs.append("R3.1: seams.cpp missing `sym_pp_draft_step_fused_argmax`")
        return errs
    _, s_body, _, _ = step_defs[0]

    # Locate the cudaMemcpyAsync(own, e->r_, ...) statement
    m_cp = re.search(r"cudaMemcpyAsync\s*\(\s*own\s*,\s*e->r_", s_body)
    if not m_cp:
        errs.append(
            "R3.1: `sym_pp_draft_step_fused_argmax` removed `cudaMemcpyAsync(own, e->r_, ...)` completely "
            "(breaks chained MTP when `window > 2`!)"
        )
        return errs

    # Inspect immediate preceding context (same statement / enclosing `if`) for `window > 2` or `window >= 3`
    # or Wave M10-I `save_own = need_own && (e->opt_.window > 2)` boolean guard.
    ctx_start = max(0, m_cp.start() - 180)
    pre_ctx = s_body[ctx_start : m_cp.start()]
    save_own_m = re.search(
        r"\b(?:const\s+)?bool\s+([A-Za-z_]\w*)\s*=\s*[^;]*\bwindow\s*(?:>\s*2|>=\s*3)\b[^;]*;",
        s_body[: m_cp.start()],
    )
    save_own_bad = bool(
        re.search(
            r"\b(?:const\s+)?bool\s+[A-Za-z_]\w*\s*=\s*[^;]*\bwindow\s*(?:>=\s*2|>\s*1)\b[^;]*;",
            s_body[: m_cp.start()],
        )
    )
    # Reject buggy `window >= 2` or `window > 1` which fails to skip single-step MTP (window == 2)!
    if re.search(r"\bwindow\s*(?:>=\s*2|>\s*1)\b", pre_ctx) or save_own_bad:
        errs.append(
            "R3.1: `own` copy uses `window >= 2` / `window > 1`, which FAILS to skip copy for "
            "single-step MTP (`window == 2`)! Must be `e->opt_.window > 2` (or `>= 3`)."
        )
    elif not (
        re.search(r"\bif\s*\([^)]*\bwindow\s*(?:>\s*2|>=\s*3)\b[^)]*\)\s*(?:\{[^{}]*|\s*)$", pre_ctx)
        or (
            save_own_m
            and re.search(
                rf"\bif\s*\([^)]*\b{re.escape(save_own_m.group(1))}\b[^)]*\)\s*(?:\{{[^{{}}]*|\s*)$",
                pre_ctx,
            )
        )
    ):
        errs.append(
            "R3.1: `cudaMemcpyAsync(own, e->r_, ...)` in `sym_pp_draft_step_fused_argmax` is NOT gated by "
            "`if (e->opt_.window > 2)` (or `>= 3` / `save_own`) to skip 32 KiB D2D copy on single-step MTP"
        )
    return errs


def audit_r4_gpu1_fused_quant_bar2_zero_atomic(files: Dict[str, str]) -> List[str]:
    """R4 (O-22c): GPU1 fused quant+BAR2 kernel (0 atomicAdd on rows==1, local+peer writes, fence, seq)."""
    errs: List[str] = []
    sym_hip = strip_comments(files["sym_hip"])

    # R4.1 Locate fused GPU1 quant + BAR2 push kernel(s)
    kdefs = find_function_definitions(sym_hip, "sym_quant_and_bar2_push_compact_x_kernel")
    if not kdefs:
        # Also allow dedicated r1 variant naming if clearly matching
        kdefs = find_function_definitions(sym_hip, "sym_quant_and_bar2_push_compact_x_r1_kernel")
    if not kdefs:
        errs.append(
            "R4.1: musa_sym_pp.hip missing fused GPU1 kernel `sym_quant_and_bar2_push_compact_x_kernel`"
        )
        return errs

    k_params, k_body, k_pos, k_prefix = kdefs[0]
    if "__global__" not in k_prefix:
        errs.append("R4.1: `sym_quant_and_bar2_push_compact_x_kernel` must be `__global__`")
    if not is_inside_musa_build_guard(sym_hip, k_pos):
        errs.append("R4.1: `sym_quant_and_bar2_push_compact_x_kernel` must be inside `#if defined(__MUSA_BUILD__)`")

    # R4.2 S80 Static Global-Atomic Degrade Law: rows==1 instantiation MUST have ZERO atomic ops!
    tparam = extract_bool_template_param(k_prefix)
    if tparam:
        r1_effective_body = strip_if_constexpr_branch(k_body, tparam, remove_when_true=True)
    else:
        # Non-templated single kernel: rows==1 executes this exact ELF kernel, so ANY atomicAdd
        # anywhere (even inside runtime `if (rows > 1)`) degrades rows==1 by 3.65x!
        r1_effective_body = k_body

    r1_atomics = ATOMIC_RE.findall(r1_effective_body)
    if r1_atomics:
        errs.append(
            f"R4.2: S80 Static Global-Atomic Degrade Law VIOLATION — `rows == 1` path of "
            f"`sym_quant_and_bar2_push_compact_x_kernel` contains global atomic(s) {r1_atomics}! "
            "On mp_21, even a dead-branch atomicAdd sets .global_atomic_count>0 and slows kernel 3.65x. "
            "Use single-CTA loop (0 atomics) or `template <bool MULTI_ROW>` with `if constexpr (MULTI_ROW)`."
        )

    # R4.3 Dual-write completeness: must write BOTH local CompactX (u32 + scales) AND peer BAR2 (u32 + scales)
    p_names = [re.findall(r"([A-Za-z_]\w*)\s*$", a)[-1] for a in split_top_level_args(k_params) if re.findall(r"([A-Za-z_]\w*)\s*$", a)]
    has_local_u32_write = bool(re.search(r"\b(?:dst|local|out|cx)_u32\w*\s*\[|\b(?:l4|d4_loc|loc4)\s*\[", k_body))
    has_peer_u32_write = bool(re.search(r"\bpeer_u32\w*\s*\[|\b(?:p4|d4_peer|peer4)\s*\[", k_body))
    has_local_sc_write = bool(re.search(r"\b(?:dst|local|out|cx)_scale\w*\s*\[", k_body))
    has_peer_sc_write = bool(re.search(r"\bpeer_scale\w*\s*\[", k_body))
    if not (has_local_u32_write and has_peer_u32_write and has_local_sc_write and has_peer_sc_write):
        # Fallback: verify at least 4 distinct non-const pointer params are written with `[...] =`
        written_ptrs = set(re.findall(r"\b([A-Za-z_]\w*)\s*\[[^\]]+\]\s*=", k_body))
        u32_sc_targets = [
            p for p in p_names
            if p in written_ptrs and any(tok in p.lower() for tok in ("u32", "scale", "sc", "dst", "peer", "cx", "loc"))
        ]
        if len(u32_sc_targets) < 4:
            errs.append(
                "R4.3: `sym_quant_and_bar2_push_compact_x_kernel` must write ALL 4 outputs: "
                "local (dst_u32, dst_scales) AND BAR2 peer (peer_u32, peer_scales)"
            )

    # R4.4 Zero-input guard (amax == 0 -> 0x80808080u / neutral 128 bias, zero scale, no 0/0 NaN)
    if not re.search(r"0x80808080u?|amax\s*>\s*0\.0f", k_body):
        errs.append("R4.4: `sym_quant_and_bar2_push_compact_x_kernel` missing zero-input (`amax > 0.0f`) guard")

    # R4.5 BAR2 memory ordering: __syncthreads() -> __threadfence_system() -> monotonic seq -> peer_flag
    pos_sync = k_body.rfind("__syncthreads()")
    pos_fence = k_body.find("__threadfence_system()")
    m_flag_wr = re.search(r"\bpeer_flag\s*\[\s*0\s*\]\s*=", k_body)
    m_seq_inc = re.search(r"\blocal_seq_tx\s*\[\s*0\s*\]\s*\+\s*1u?", k_body)
    if pos_sync < 0 or pos_fence < 0 or not m_flag_wr or not m_seq_inc:
        errs.append(
            "R4.5: `sym_quant_and_bar2_push_compact_x_kernel` must perform "
            "`__syncthreads()` -> `__threadfence_system()` -> `local_seq_tx[0] + 1u` -> `peer_flag[0] = nxt`"
        )
    else:
        if not (pos_sync < pos_fence < m_flag_wr.start()):
            errs.append(
                "R4.5: BAR2 ordering violation in GPU1 fused kernel: require "
                "`__syncthreads()` BEFORE `__threadfence_system()` BEFORE `peer_flag[0] = nxt`!"
            )

    # R4.6 sym_lmhead_run_gpu1 must call the fused kernel and NOT dual-launch old quant + bar2_push!
    r1_defs = find_function_definitions(sym_hip, "sym_lmhead_run_gpu1")
    if r1_defs:
        _, r1_body, _, _ = r1_defs[0]
        if "sym_quant_and_bar2_push_compact_x" not in r1_body:
            errs.append("R4.6: `sym_lmhead_run_gpu1` does NOT launch `sym_quant_and_bar2_push_compact_x_kernel`")
        if "sym_bar2_push_compact_x_kernel" in r1_body:
            errs.append(
                "R4.6: `sym_lmhead_run_gpu1` still launches standalone `sym_bar2_push_compact_x_kernel` "
                "(2->1 fusion incomplete!)"
            )
        if "imma_quant_compact_u8" in r1_body:
            errs.append(
                "R4.6: `sym_lmhead_run_gpu1` still calls standalone `imma_quant_compact_u8` "
                "(2->1 fusion incomplete!)"
            )
        # If templated, verify rows == 1 instantiates `<false>`
        if tparam:
            fused_calls = extract_calls(r1_body, "sym_quant_and_bar2_push_compact_x_kernel")
            has_false_inst = bool(re.search(r"sym_quant_and_bar2_push_compact_x_kernel\s*<\s*false\s*>", r1_body))
            if not fused_calls or not has_false_inst:
                errs.append(
                    "R4.6: templated `sym_quant_and_bar2_push_compact_x_kernel` must instantiate `<false>` for rows == 1"
                )

    return errs


def audit_r5_gpu0_fused_partial_bar2_zero_atomic(files: Dict[str, str]) -> List[str]:
    """R5 (O-22c): GPU0 fused 1-CTA 512T partial+BAR2 kernel (0 atomicAdd, grid=1) & 1-launch GPU0 path."""
    errs: List[str] = []
    imma_hip = strip_comments(files["imma_hip"])
    sym_hip = strip_comments(files["sym_hip"])

    # R5.1 Locate fused GPU0 partial+BAR2 kernel in imma_u4_experts.hip (or musa_sym_pp.hip)
    kname = "imma_u3_argmax_partial_and_bar2_push_kernel"
    k_src_label = "imma_u4_experts.hip"
    k_src = imma_hip
    kdefs = find_function_definitions(imma_hip, kname)
    if not kdefs:
        kdefs = find_function_definitions(sym_hip, kname)
        k_src_label = "musa_sym_pp.hip"
        k_src = sym_hip
    if not kdefs:
        errs.append(
            f"R5.1: missing fused GPU0 1-CTA kernel `{kname}` in imma_u4_experts.hip (or musa_sym_pp.hip)"
        )
        return errs

    _, k_body, k_pos, k_prefix = kdefs[0]
    if "__global__" not in k_prefix:
        errs.append(f"R5.1: `{kname}` must be `__global__`")
    if not is_inside_musa_build_guard(k_src, k_pos):
        errs.append(f"R5.1: `{kname}` in {k_src_label} must be inside `#if defined(__MUSA_BUILD__)`")

    # R5.2 Strictly ZERO global atomics anywhere in GPU0 fused partial+BAR2 kernel!
    k_atomics = ATOMIC_RE.findall(k_body)
    if k_atomics:
        errs.append(
            f"R5.2: `{kname}` MUST have 0 global atomics (found {k_atomics}; mp_21 3.65x degrade law!)"
        )

    # R5.3 Single-CTA multi-row sequential loop (no blockIdx.y/blockIdx.x row dispatch -> zero seq_tx race!)
    if re.search(r"\bblockIdx\.[xy]\b", k_body):
        errs.append(
            f"R5.3: `{kname}` uses `blockIdx.x/y`; MUST be single-CTA (`grid=1`) looping over `row = 0..rows-1` "
            "to guarantee single monotonic `local_seq_tx` increment without multi-CTA race!"
        )
    if not re.search(r"\bfor\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*rows\b", k_body):
        errs.append(f"R5.3: `{kname}` must loop `for (int row = 0; row < rows; ++row)` sequentially in 1 CTA")
    if "u3_merge_online_argmax" not in k_body:
        errs.append(f"R5.3: `{kname}` must use `u3_merge_online_argmax` for exact online softmax tie-break parity")

    # R5.4 BAR2 push ordering: write peer_partial -> __threadfence_system() -> monotonic local_seq_tx -> peer_flag
    m_pp = re.search(r"\bpeer_partial\s*\[[^\]]+\]\s*=", k_body)
    pos_fence = k_body.find("__threadfence_system()")
    m_seq = re.search(r"\blocal_seq_tx\s*\[\s*0\s*\]\s*\+\s*1u?", k_body)
    m_flag = re.search(r"\bpeer_flag\s*\[\s*0\s*\]\s*=", k_body)
    if not (m_pp and pos_fence >= 0 and m_seq and m_flag):
        errs.append(
            f"R5.4: `{kname}` must write `peer_partial[row]`, then `__threadfence_system()`, "
            "then monotonic `local_seq_tx[0] + 1u` -> `peer_flag[0]`"
        )
    elif not (m_pp.start() < pos_fence < m_flag.start()):
        errs.append(
            f"R5.4: BAR2 ordering violation in `{kname}`: require `peer_partial` write BEFORE "
            "`__threadfence_system()` BEFORE `peer_flag[0] = nxt`!"
        )

    # R5.5 Verify kernel launch site uses grid=1 and 512 threads (filter to actual `<<<...>>>` launches)
    launches = [c for c in extract_calls(k_src, kname) if c[3]]
    if not launches:
        errs.append(f"R5.5: `{kname}` is defined but never launched with `<<<...>>>` in {k_src_label}")
    else:
        for _, _, _, cfg in launches:
            cfg_args = split_top_level_args(cfg)
            if len(cfg_args) < 2:
                errs.append(f"R5.5: `{kname}` malformed launch config `<<<{cfg}>>>`")
                continue
            g0 = re.sub(r"\s+", "", cfg_args[0])
            b0 = re.sub(r"\s+", "", cfg_args[1])
            if g0 not in ("1", "1u", "dim3(1)", "dim3(1,1)", "dim3(1u,1u)"):
                errs.append(f"R5.5: `{kname}` MUST launch with grid=1 (got `{cfg_args[0]}`)")
            if b0 not in ("512", "512u", "dim3(512)", "dim3(512u)"):
                errs.append(f"R5.5: `{kname}` MUST launch with 512 threads (got `{cfg_args[1]}`)")

    # R5.6 sym_lmhead_launch_gpu0 must NOT launch trailing sym_bar2_push_u3_partial_kernel!
    l0_defs = find_function_definitions(sym_hip, "sym_lmhead_launch_gpu0")
    if l0_defs:
        _, l0_body, _, _ = l0_defs[0]
        if "sym_bar2_push_u3_partial_kernel" in l0_body:
            errs.append(
                "R5.6: `sym_lmhead_launch_gpu0` still launches separate `sym_bar2_push_u3_partial_kernel` "
                "(GPU0 2->1 fusion incomplete — must fuse partial reduction + BAR2 push into 1 kernel!)"
            )
        # Verify BAR2 push destination (rt.lm_partial1, rt.lm_seq_tx0, rt.lm_flag1) is passed from launch_gpu0
        for sym in ("rt.lm_partial1", "rt.lm_seq_tx0", "rt.lm_flag1"):
            if sym not in l0_body:
                errs.append(f"R5.6: `sym_lmhead_launch_gpu0` missing BAR2 target `{sym}` in fused GPU0 dispatch")

    return errs


def audit_r6_zero_lmem_and_no_memcpy_peer(files: Dict[str, str]) -> List[str]:
    """R6: 0 B LMEM (zero local stack arrays) in all new fused kernels + zero cudaMemcpyPeer*."""
    errs: List[str] = []
    for key in ("imma_hip", "sym_hip", "seams_cpp"):
        cleaned = strip_comments(files[key])
        bad_peer = re.findall(r"\bcudaMemcpyPeer(?:Async)?\s*\(", cleaned)
        if bad_peer:
            errs.append(
                f"R6.1: {key} calls forbidden MUSA-4.3-broken API {bad_peer} "
                "(must use cudaMemcpyDeviceToDevice or BAR2 posted writes!)"
            )

    # Scan new O-22c kernels for local stack arrays (0 B LMEM invariant)
    for key, kname in (
        ("sym_hip", "sym_quant_and_bar2_push_compact_x_kernel"),
        ("sym_hip", "sym_quant_and_bar2_push_compact_x_r1_kernel"),
        ("imma_hip", "imma_u3_argmax_partial_and_bar2_push_kernel"),
        ("sym_hip", "imma_u3_argmax_partial_and_bar2_push_kernel"),
    ):
        cleaned = strip_comments(files[key])
        for _, body, _, _ in find_function_definitions(cleaned, kname):
            lmem = scan_local_stack_arrays(body)
            if lmem:
                errs.append(f"R6.2: `{kname}` in {key} has local stack array(s) violating 0 B LMEM: {lmem}")

    return errs


def audit_all_contracts(files: Dict[str, str]) -> Dict[str, List[str]]:
    return {
        "R1": audit_r1_split_override_and_zero_vram(files),
        "R2": audit_r2_draft_routing_wkey_and_no_orphan(files),
        "R3": audit_r3_skip_own_copy_single_step_mtp(files),
        "R4": audit_r4_gpu1_fused_quant_bar2_zero_atomic(files),
        "R5": audit_r5_gpu0_fused_partial_bar2_zero_atomic(files),
        "R6": audit_r6_zero_lmem_and_no_memcpy_peer(files),
    }


# ============================================================================
# Section 3: IEEE-754 float32 Oracle + Dual-GPU Protocol State Machine + 2^N CCT
# ============================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_exp(x: float) -> float:
    try:
        return f32(math.exp(float(x)))
    except OverflowError:
        return float("inf")


def u3_merge_online_argmax_f32(
    m_a: float, i_a: int, s_a: float,
    m_b: float, i_b: int, s_b: float,
) -> Tuple[float, int, float]:
    """Exact bit-faithful Python mirror of device `u3_merge_online_argmax`."""
    if not (s_b > 0.0):
        return (m_a, i_a, s_a)
    if not (s_a > 0.0):
        return (m_b, i_b, s_b)
    if m_b > m_a or (m_b == m_a and i_b < i_a):
        return (m_b, i_b, f32(s_b + f32(s_a * f32_exp(f32(m_a - m_b)))))
    return (m_a, i_a, f32(s_a + f32(s_b * f32_exp(f32(m_b - m_a)))))


def quant_compact_u8_oracle(x_f32: Sequence[float]) -> Tuple[List[int], float]:
    """Exact bit-faithful mirror of 2048-dim per-row symmetric INT8+128 quantization."""
    amax = 0.0
    for v in x_f32:
        av = abs(f32(v))
        if av > amax:
            amax = av
    if not (amax > 0.0):
        return ([128] * len(x_f32), 0.0)
    sc = f32(amax * f32(1.0 / 127.0))
    inv = f32(127.0 / amax)
    qs: List[int] = []
    for v in x_f32:
        q = int(round(f32(f32(v) * inv)))
        q = max(-127, min(127, q)) + 128
        qs.append(q)
    return (qs, sc)


def single_gpu_argmax_oracle(logits: Sequence[float], logical_n_out: int) -> Tuple[int, float]:
    """Single-GPU reference online softmax argmax over blocks [0, ceil(logical_n_out/64))."""
    total_blocks = (logical_n_out + 63) // 64
    m = float("-inf")
    at = logical_n_out
    s = 0.0
    for b in range(total_blocks):
        bm = float("-inf")
        bi = logical_n_out
        bs = 0.0
        for r in range(64):
            gid = b * 64 + r
            if gid < logical_n_out:
                val = f32(logits[gid])
                bm, bi, bs = u3_merge_online_argmax_f32(bm, bi, bs, val, gid, 1.0)
        m, at, s = u3_merge_online_argmax_f32(m, at, s, bm, bi, bs)
    tok = at if at < logical_n_out else 0
    prob = f32(1.0 / s) if s > 0.0 else 0.0
    return (tok, prob)


@dataclass
class DualGpuDraftSim:
    """Faithful discrete state-machine model of O-22b + O-22c dual-GPU draft & BAR2 protocol."""
    total_vocab: int = 248320
    lm_half_blocks: int = 1940
    env_split_on: bool = True
    ep2_ready: bool = False
    # Optional fault-injection knobs for falsifying counterexamples
    bug_omit_wkey_split: bool = False
    bug_omit_abort_gpu0: bool = False
    bug_use_npad_hi_blocks: bool = False
    bug_omit_upper_bound: bool = False
    bug_window_ge_2_copy: bool = False
    bug_drop_own_copy_always: bool = False
    bug_r1_dead_atomic: bool = False

    # Dynamic state
    lm_seq_tx0: int = 0
    lm_seq_rx0: int = 0
    lm_flag0: int = 0
    lm_seq_tx1: int = 0
    lm_seq_rx1: int = 0
    lm_flag1: int = 0
    gpu0_pending_waits: int = 0
    gpu1_deadlocked: bool = False
    gpu0_oob_read: bool = False
    own_copy_count: int = 0
    own_valid_for_chain: bool = False
    extra_bar2_launches: int = 0
    graph_cache: Dict[Tuple[int, ...], str] = field(default_factory=dict)
    graph_misses: int = 0
    r1_elf_atomic_count: int = 0

    def _compute_split_blocks(self, dr: int, override: int) -> int:
        if override > 0:
            return override
        if override < 0:
            return override
        # Default top-level blk.40 split formula: min(lm_half_blocks, ceil(dr/64) // 2)
        total_use = (dr + 63) // 64
        return min(self.lm_half_blocks, total_use // 2)

    def launch_gpu0(self, rows: int, dr: int, split_override: int) -> Tuple[bool, int]:
        if rows < 1 or rows > 8 or dr < 1:
            return (False, 0)
        use_half = split_override if split_override > 0 else self.lm_half_blocks
        if split_override < 0:
            return (False, 0)
        if use_half < 1:
            return (False, 0)
        if not self.bug_omit_upper_bound and use_half > self.lm_half_blocks:
            return (False, 0)
        total_use = (dr + 63) // 64
        if total_use <= use_half:
            return (False, 0)
        if use_half > self.lm_half_blocks:
            self.gpu0_oob_read = True
        self.gpu0_pending_waits += 1
        return (True, use_half)

    def abort_gpu0_wait(self) -> None:
        if self.gpu0_pending_waits <= 0:
            return
        self.lm_seq_tx1 += 1
        self.lm_flag0 = self.lm_seq_tx1
        self.lm_seq_rx0 += 1
        assert self.lm_flag0 >= self.lm_seq_rx0
        self.lm_seq_tx0 += 1
        self.lm_flag1 = self.lm_seq_tx0
        self.lm_seq_rx1 += 1
        assert self.lm_flag1 >= self.lm_seq_rx1
        self.gpu0_pending_waits -= 1

    def run_step(
        self,
        caller: str,
        dr: int,
        window: int,
        rows: int,
        logits: Sequence[float],
        split_override: int = 0,
        gpu1_fault: str = "none",
        bound: int = 0,
        step_i: int = 0,
    ) -> Tuple[bool, int, int, int, float]:
        """Execute one draft/eval step and return (used_split, g0_blocks, g1_blocks, tok, prob)."""
        want_split = (
            caller in ("top_draft", "eval_full")
            and self.env_split_on
            and not self.ep2_ready
            and dr > 64
        )
        split_b = 0
        g0_blocks = 0
        gpu0_armed = False
        if want_split:
            req_override = (
                split_override
                if (caller == "eval_full" or split_override != 0)
                else self._compute_split_blocks(dr, 0)
            )
            ok0, use_half = self.launch_gpu0(rows, dr, req_override)
            if ok0:
                gpu0_armed = True
                split_b = use_half
                g0_blocks = use_half

        # Whole-Draft Graph key lookup (for draft callers)
        mode_to_run = "split" if split_b > 0 else "single"
        if caller != "eval_full":
            if self.bug_omit_wkey_split:
                wkey = (0x44524654, bound, 0 if step_i == 0 else 1, dr)
            else:
                wkey = (0x44524654, bound, 0 if step_i == 0 else 1, dr, split_b)
            if wkey in self.graph_cache:
                mode_to_run = self.graph_cache[wkey]
            else:
                self.graph_cache[wkey] = mode_to_run
                self.graph_misses += 1

        # Simulate own D2D copy rule (R3)
        if caller != "eval_full":
            if self.bug_drop_own_copy_always:
                do_own = False
            elif self.bug_window_ge_2_copy:
                do_own = window >= 2
            else:
                do_own = window > 2
            if do_own:
                self.own_copy_count += 1
                self.own_valid_for_chain = True
            else:
                self.own_valid_for_chain = False

        # Fault injection on GPU1
        if gpu1_fault in ("precheck_fail", "run_gpu1_false", "cpp_exception"):
            if gpu0_armed and not self.bug_omit_abort_gpu0:
                self.abort_gpu0_wait()
            if gpu1_fault == "cpp_exception":
                return (False, 0, 0, -1, 0.0)
            tok, prob = single_gpu_argmax_oracle(logits, dr)
            return (False, 0, (dr + 63) // 64, tok, prob)

        if mode_to_run == "split":
            if not gpu0_armed:
                # Replayed a cached split Graph when GPU0 never launched -> GPU1 deadlocks on lm_flag1!
                self.gpu1_deadlocked = True
                return (True, 0, 0, -1, 0.0)
            if rows == 1 and self.bug_r1_dead_atomic:
                self.r1_elf_atomic_count = 1
            # O-22c fused GPU1 quant+BAR2 push (0 extra BAR2 launches!)
            self.lm_seq_tx1 += 1
            self.lm_flag0 = self.lm_seq_tx1
            # GPU0 wakes, runs [0, split_b), fused 1-CTA partial+BAR2 push (0 extra BAR2 launches!)
            self.lm_seq_rx0 += 1
            assert self.lm_flag0 >= self.lm_seq_rx0
            self.gpu0_pending_waits -= 1
            m0, i0, s0 = float("-inf"), dr, 0.0
            for b in range(0, split_b):
                bm, bi, bs = float("-inf"), dr, 0.0
                for r in range(64):
                    gid = b * 64 + r
                    if gid < dr:
                        bm, bi, bs = u3_merge_online_argmax_f32(bm, bi, bs, f32(logits[gid]), gid, 1.0)
                m0, i0, s0 = u3_merge_online_argmax_f32(m0, i0, s0, bm, bi, bs)
            self.lm_seq_tx0 += 1
            self.lm_flag1 = self.lm_seq_tx0

            # GPU1 computes [split_b, total_use)
            total_blocks = self.total_vocab // 64
            total_use = total_blocks if self.bug_use_npad_hi_blocks else min(total_blocks, (dr + 63) // 64)
            g1_blocks = total_use - split_b
            m1, i1, s1 = float("-inf"), dr, 0.0
            for b in range(split_b, total_use):
                bm, bi, bs = float("-inf"), dr, 0.0
                for r in range(64):
                    gid = b * 64 + r
                    if self.bug_use_npad_hi_blocks:
                        # Worst-case companion bug: unmasked poison beyond dr
                        if gid < len(logits):
                            bm, bi, bs = u3_merge_online_argmax_f32(bm, bi, bs, f32(logits[gid]), gid, 1.0)
                    else:
                        if gid < dr:
                            bm, bi, bs = u3_merge_online_argmax_f32(bm, bi, bs, f32(logits[gid]), gid, 1.0)
                m1, i1, s1 = u3_merge_online_argmax_f32(m1, i1, s1, bm, bi, bs)

            self.lm_seq_rx1 += 1
            assert self.lm_flag1 >= self.lm_seq_rx1
            mf, atf, sf = u3_merge_online_argmax_f32(m1, i1, s1, m0, i0, s0)
            tok = atf if atf < dr else 0
            prob = f32(1.0 / sf) if sf > 0.0 else 0.0
            return (True, g0_blocks, g1_blocks, tok, prob)

        # Single-GPU path executed; if GPU0 was armed (e.g., stale single-GPU graph replay), orphan wait!
        tok, prob = single_gpu_argmax_oracle(logits, dr)
        return (False, 0, (dr + 63) // 64, tok, prob)


def make_synthetic_logits(
    length: int,
    dr: int,
    pattern: str,
    split_boundary_idx: int = 65536,
) -> List[float]:
    """Generate compact deterministic adversarial logit vectors."""
    # Base mildly negative deterministic wave
    vals = [f32(-4.0 + ((i * 37) % 101) * 0.03) for i in range(length)]
    # Plant massive +1e20 poison in padded tail [dr, length) to catch OOB reads!
    for i in range(dr, length):
        vals[i] = f32(1.0e20)

    if pattern == "boundary_tie":
        # Exact tie right across GPU0/GPU1 split boundary -> MUST pick smaller id (GPU0)!
        if split_boundary_idx - 1 < dr and split_boundary_idx < dr:
            vals[split_boundary_idx - 1] = f32(9.25)
            vals[split_boundary_idx] = f32(9.25)
    elif pattern == "gpu1_1ulp_win":
        if split_boundary_idx - 1 < dr and split_boundary_idx < dr:
            base = f32(9.25)
            bits = struct.unpack("<I", struct.pack("<f", base))[0]
            nxt_ulp = struct.unpack("<f", struct.pack("<I", bits + 1))[0]
            assert nxt_ulp > base
            vals[split_boundary_idx - 1] = base
            vals[split_boundary_idx] = nxt_ulp
    elif pattern == "tail_last_valid":
        if dr >= 1:
            vals[dr - 1] = f32(12.5)
    elif pattern == "all_negative":
        for i in range(min(dr, length)):
            vals[i] = f32(-80.0 - (i % 7) * 0.5)
        if dr > 10:
            vals[min(split_boundary_idx + 3, dr - 1)] = f32(-75.0)
    elif pattern == "first_zero":
        if dr >= 1:
            vals[0] = f32(14.0)
    return vals


def run_cct_and_counterexamples() -> None:
    """Compact table-driven 2^N CCT matrix (28 cases) + 6 falsifying counterexamples."""
    # Pre-build small/full logit pools (131200 covers dr=131072 + padded poison; 248320 covers full vocab)
    # Use scaled block counts for fast full-vocab tests + exact 131072 blk.40 checks
    logits_blk40_tie = make_synthetic_logits(131200, 131072, "boundary_tie", 1024 * 64)
    logits_blk40_ulp = make_synthetic_logits(131200, 131072, "gpu1_1ulp_win", 1024 * 64)
    logits_blk40_tail = make_synthetic_logits(131200, 131072, "tail_last_valid", 1024 * 64)
    logits_blk40_neg = make_synthetic_logits(131200, 131072, "all_negative", 1024 * 64)
    logits_full_tie = make_synthetic_logits(248320, 248320, "boundary_tie", 1940 * 64)
    logits_small_64 = make_synthetic_logits(128, 64, "tail_last_valid", 64)
    logits_small_65 = make_synthetic_logits(128, 65, "tail_last_valid", 64)
    logits_small_129 = make_synthetic_logits(192, 129, "boundary_tie", 64)

    # Compact table:
    # (name, caller, dr, split_ov, window, rows, fault, env_on, ep2, logits,
    #  exp_split, exp_g0_blk, exp_g1_blk, exp_orphans, exp_own_cp)
    cct_table = [
        # --- Core O-22b blk.40 (131072 = 1024 + 1024) single-stream cases ---
        ("C01_blk40_top_w2_tie",       "top_draft",   131072,    0, 2, 1, "none",          True,  False, logits_blk40_tie,  True,  1024, 1024, 0, 0),
        ("C02_blk40_top_w2_1ulp_g1",   "top_draft",   131072,    0, 2, 1, "none",          True,  False, logits_blk40_ulp,  True,  1024, 1024, 0, 0),
        ("C03_blk40_top_w2_tail_last", "top_draft",   131072,    0, 2, 1, "none",          True,  False, logits_blk40_tail, True,  1024, 1024, 0, 0),
        ("C04_blk40_top_w2_all_neg",   "top_draft",   131072,    0, 2, 1, "none",          True,  False, logits_blk40_neg,  True,  1024, 1024, 0, 0),
        ("C05_blk40_top_w1_skip_own",  "top_draft",   131072,    0, 1, 1, "none",          True,  False, logits_blk40_tie,  True,  1024, 1024, 0, 0),
        ("C06_blk40_top_w3_keep_own",  "top_draft",   131072,    0, 3, 1, "none",          True,  False, logits_blk40_tie,  True,  1024, 1024, 0, 1),
        ("C07_blk40_top_w8_keep_own",  "top_draft",   131072,    0, 8, 1, "none",          True,  False, logits_blk40_ulp,  True,  1024, 1024, 0, 1),
        # --- Full-vocab O-22 backward compatibility (248320 = 1940 + 1940, rows=1..8) ---
        ("C08_eval_full_r1_tie",       "eval_full",   248320,    0, 2, 1, "none",          True,  False, logits_full_tie,   True,  1940, 1940, 0, 0),
        ("C09_eval_full_r4_tie",       "eval_full",   248320,    0, 4, 4, "none",          True,  False, logits_full_tie,   True,  1940, 1940, 0, 0),
        ("C10_eval_full_r8_tie",       "eval_full",   248320,    0, 8, 8, "none",          True,  False, logits_full_tie,   True,  1940, 1940, 0, 0),
        # --- Split override edge & OOB rejection matrix ---
        ("C11_ov_exact_1024",          "top_draft",   131072, 1024, 2, 1, "none",          True,  False, logits_blk40_tie,  True,  1024, 1024, 0, 0),
        ("C12_ov_exact_1940_full",     "eval_full",   248320, 1940, 2, 1, "none",          True,  False, logits_full_tie,   True,  1940, 1940, 0, 0),
        ("C13_ov_oob_1941_reject",     "eval_full",   248320, 1941, 2, 1, "none",          True,  False, logits_full_tie,   False,    0, 3880, 0, 0),
        ("C14_ov_oob_2048_reject",     "top_draft",   131072, 2048, 2, 1, "none",          True,  False, logits_blk40_tie,  False,    0, 2048, 0, 0),
        ("C15_ov_neg1_reject",         "top_draft",   131072,   -1, 2, 1, "none",          True,  False, logits_blk40_tie,  False,    0, 2048, 0, 0),
        ("C16_ov_ge_total_use_reject", "top_draft",      129,    3, 2, 1, "none",          True,  False, logits_small_129,  False,    0,    3, 0, 0),
        ("C17_dr_64_no_split",         "top_draft",       64,    0, 2, 1, "none",          True,  False, logits_small_64,   False,    0,    1, 0, 0),
        ("C18_dr_65_split_1_plus_1",   "top_draft",       65,    0, 2, 1, "none",          True,  False, logits_small_65,   True,     1,    1, 0, 0),
        ("C19_dr_129_split_1_plus_2",  "top_draft",      129,    0, 2, 1, "none",          True,  False, logits_small_129,  True,     1,    2, 0, 0),
        # --- Multi-stream & EP=2 & Env-OFF strict exclusion ---
        ("C20_draft_many_w2_nosplit",  "draft_many",  131072,    0, 2, 1, "none",          True,  False, logits_blk40_tie,  False,    0, 2048, 0, 0),
        ("C21_draft_many_w4_nosplit",  "draft_many",  131072,    0, 4, 1, "none",          True,  False, logits_blk40_ulp,  False,    0, 2048, 0, 1),
        ("C22_bgen_tiktok_nosplit",    "bgen_tiktok", 131072,    0, 2, 1, "none",          True,  False, logits_blk40_tail, False,    0, 2048, 0, 0),
        ("C23_top_env_off_nosplit",    "top_draft",   131072,    0, 2, 1, "none",          False, False, logits_blk40_tie,  False,    0, 2048, 0, 0),
        ("C24_top_ep2_on_nosplit",     "top_draft",   131072,    0, 2, 1, "none",          True,  True,  logits_blk40_tie,  False,    0, 2048, 0, 0),
        # --- Failure / Fallback / Exception zero-orphan abort guarantee ---
        ("C25_gpu1_precheck_fail",     "top_draft",   131072,    0, 2, 1, "precheck_fail", True,  False, logits_blk40_tie,  False,    0, 2048, 0, 0),
        ("C26_gpu1_run_false_abort",   "top_draft",   131072,    0, 2, 1, "run_gpu1_false",True,  False, logits_blk40_ulp,  False,    0, 2048, 0, 0),
        ("C27_gpu1_exception_abort",   "top_draft",   131072,    0, 2, 1, "cpp_exception", True,  False, logits_blk40_tie,  False,    0,    0, 0, 0),
        ("C28_rows_9_oob_reject",      "eval_full",   248320,    0, 2, 9, "none",          True,  False, logits_full_tie,   False,    0, 3880, 0, 0),
    ]

    for (
        name, caller, dr, split_ov, window, rows, fault, env_on, ep2, logits,
        exp_split, exp_g0, exp_g1, exp_orphans, exp_own_cp,
    ) in cct_table:
        sim = DualGpuDraftSim(env_split_on=env_on, ep2_ready=ep2)
        used_split, g0, g1, tok, prob = sim.run_step(
            caller=caller, dr=dr, window=window, rows=rows,
            logits=logits, split_override=split_ov, gpu1_fault=fault,
        )
        assert (used_split, g0, g1, sim.gpu0_pending_waits, sim.own_copy_count, sim.extra_bar2_launches) == (
            exp_split, exp_g0, exp_g1, exp_orphans, exp_own_cp, 0
        ), (
            f"CCT {name} signature mismatch: got "
            f"{(used_split, g0, g1, sim.gpu0_pending_waits, sim.own_copy_count, sim.extra_bar2_launches)} "
            f"!= expected {(exp_split, exp_g0, exp_g1, exp_orphans, exp_own_cp, 0)}"
        )
        assert not sim.gpu1_deadlocked and not sim.gpu0_oob_read, f"CCT {name} hit deadlock/OOB!"
        if fault != "cpp_exception":
            ref_tok, ref_prob = single_gpu_argmax_oracle(logits, dr)
            assert tok == ref_tok, f"CCT {name} token mismatch: {tok} != {ref_tok}"
            assert abs(prob - ref_prob) <= 1e-6, f"CCT {name} prob mismatch: {prob} != {ref_prob}"

    # Multi-replay & mixed single/multi-stream sequence check (proves wkey isolation + monotonic flags)
    sim_seq = DualGpuDraftSim()
    for _ in range(3):
        u, g0, g1, tok, _ = sim_seq.run_step("top_draft", 131072, 2, 1, logits_blk40_tie)
        assert (u, g0, g1, tok) == (True, 1024, 1024, 65535)
    # Immediately switch to draft_many with same (bound=0, i=0, dr=131072) -> MUST NOT deadlock!
    u, g0, g1, tok, _ = sim_seq.run_step("draft_many", 131072, 2, 1, logits_blk40_ulp)
    assert (u, g0, g1, tok) == (False, 0, 2048, 65536)
    assert not sim_seq.gpu1_deadlocked and sim_seq.gpu0_pending_waits == 0
    assert sim_seq.graph_misses == 2  # 1 split graph + 1 single-GPU graph cleanly isolated
    assert sim_seq.lm_flag0 == 3 and sim_seq.lm_flag1 == 3

    # Zero-input quantization parity (no 0/0 NaN, neutral 128 bias)
    q_zero, sc_zero = quant_compact_u8_oracle([0.0] * 2048)
    assert sc_zero == 0.0 and all(v == 128 for v in q_zero), "Zero-input quant must emit neutral 128 + scale=0"
    q_nz, sc_nz = quant_compact_u8_oracle([1.0 if i == 0 else (-0.5 if i == 1 else 0.0) for i in range(2048)])
    assert sc_nz > 0.0 and q_nz[0] == 255 and q_nz[1] == 64 and q_nz[2] == 128

    # ---- 6 Falsifying Behavioral Counterexamples (proving every invariant catches a real catastrophe) ----
    # CE1: Omitting split_blocks from wkey causes draft_many to replay split Graph -> GPU1 deadlock!
    ce1 = DualGpuDraftSim(bug_omit_wkey_split=True)
    ce1.run_step("top_draft", 131072, 2, 1, logits_blk40_tie)
    ce1.run_step("draft_many", 131072, 2, 1, logits_blk40_tie)
    assert ce1.gpu1_deadlocked, "CE1 failed to reproduce split/multi-stream Graph cross-replay deadlock"

    # CE2: Omitting sym_lmhead_abort_gpu0_wait leaves GPU0 permanently wedged with orphan wait!
    ce2 = DualGpuDraftSim(bug_omit_abort_gpu0=True)
    ce2.run_step("top_draft", 131072, 2, 1, logits_blk40_tie, gpu1_fault="run_gpu1_false")
    assert ce2.gpu0_pending_waits == 1, "CE2 failed to reproduce GPU0 orphan wait deadlock"

    # CE3: Using n_out_padded instead of logical_n_out for hi_blocks scans 2856 blocks (+1832 wasted)
    # and an unmasked poison beyond dr corrupts argmax (clamped to wrong token 0 instead of 65535)!
    ce3 = DualGpuDraftSim(bug_use_npad_hi_blocks=True)
    _, _, g1_ce3, tok_ce3, _ = ce3.run_step("top_draft", 131072, 2, 1, logits_blk40_tie)
    assert g1_ce3 == 2856 and tok_ce3 != 65535, f"CE3 failed to reproduce n_pad over-scan + tail poison (g1={g1_ce3}, tok={tok_ce3})"

    # CE4: Omitting use_half <= lm_half_blocks check causes GPU0 lm_w0_buf OOB read!
    ce4 = DualGpuDraftSim(bug_omit_upper_bound=True)
    ce4.run_step("eval_full", 248320, 2, 1, logits_full_tie, split_override=2048)
    assert ce4.gpu0_oob_read, "CE4 failed to reproduce GPU0 lm_w0_buf OOB read"

    # CE5: Mis-gating own copy (window >= 2 wastes copy on W2; always-drop breaks W4 chain!)
    ce5a = DualGpuDraftSim(bug_window_ge_2_copy=True)
    ce5a.run_step("top_draft", 131072, 2, 1, logits_blk40_tie)
    assert ce5a.own_copy_count == 1, "CE5a failed to catch redundant own copy on window==2"
    ce5b = DualGpuDraftSim(bug_drop_own_copy_always=True)
    ce5b.run_step("top_draft", 131072, 4, 1, logits_blk40_tie)
    assert not ce5b.own_valid_for_chain, "CE5b failed to catch broken chained MTP on window==4"

    # CE6: Dead-branch atomicAdd in rows==1 kernel pollutes ELF .global_atomic_count (3.65x S80 slowdown)!
    ce6 = DualGpuDraftSim(bug_r1_dead_atomic=True)
    ce6.run_step("top_draft", 131072, 2, 1, logits_blk40_tie)
    assert ce6.r1_elf_atomic_count == 1, "CE6 failed to model S80 static atomic degrade hazard"

    print("PASS: 28/28 table-driven CCT cases + multi-replay isolation + 6/6 falsifying counterexamples")


# ============================================================================
# Section 4: Meta-QA Self-Check (2 Golden Styles 0 FP + 18 Single-Fault Mutations)
# ============================================================================

def build_golden_style_a() -> Dict[str, str]:
    """Golden Style A: `template <bool MULTI_ROW>` GPU1 kernel + optional BAR2 args in half_prequant."""
    return {
        "imma_hpp": """
#pragma once
struct alignas(16) U3SplitPartial { float max_val; int32_t idx; float sum_exp; uint32_t pad; };
bool imma_u3_lmhead_argmax_half_prequant(const ImmaU4DenseMeta& w_half, const ImmaCompactX& cx, int rows,
                                         int block_start, int num_blocks, int logical_n_out,
                                         U3SplitPartial* out_partial, void* scratch, size_t scratch_bytes,
                                         void* stream, float out_scale = 1.0f,
                                         U3SplitPartial* peer_partial = nullptr,
                                         uint32_t* local_seq_tx = nullptr,
                                         volatile uint32_t* peer_flag = nullptr);
""",
        "imma_hip": """
#if defined(__MUSA_BUILD__)
__global__ void __launch_bounds__(512)
imma_u3_argmax_partial_and_bar2_push_kernel(const float* __restrict__ bmax,
                                            const int32_t* __restrict__ bidx,
                                            const float* __restrict__ bsum,
                                            int num_blocks, int n_vocab, int rows,
                                            U3SplitPartial* __restrict__ peer_partial,
                                            uint32_t* __restrict__ local_seq_tx,
                                            volatile uint32_t* __restrict__ peer_flag) {
    const int tid = int(threadIdx.x);
    __shared__ float sm[16];
    __shared__ int32_t si[16];
    __shared__ float ss[16];
    for (int row = 0; row < rows; ++row) {
        const size_t base = size_t(row) * size_t(num_blocks);
        float m = -INFINITY; int32_t at = n_vocab; float s = 0.0f;
        for (int b = tid; b < num_blocks; b += 512) {
            u3_merge_online_argmax(m, at, s, bmax[base + b], bidx[base + b], bsum[base + b]);
        }
        if ((tid & 31) == 0) { sm[tid >> 5] = m; si[tid >> 5] = at; ss[tid >> 5] = s; }
        __syncthreads();
        if (tid == 0) {
            float m0 = sm[0], s0 = ss[0]; int32_t i0 = si[0];
            for (int w = 1; w < 16; ++w) u3_merge_online_argmax(m0, i0, s0, sm[w], si[w], ss[w]);
            peer_partial[row] = U3SplitPartial{m0, i0, s0, 0u};
        }
        __syncthreads();
    }
    if (tid == 0) {
        __threadfence_system();
        const uint32_t nxt = local_seq_tx[0] + 1u;
        local_seq_tx[0] = nxt;
        peer_flag[0] = nxt;
    }
}

bool imma_u3_lmhead_argmax_half_prequant(const ImmaU4DenseMeta& w_half, const ImmaCompactX& cx, int rows,
                                         int block_start, int num_blocks, int logical_n_out,
                                         U3SplitPartial* out_partial, void* scratch, size_t scratch_bytes,
                                         void* stream, float out_scale,
                                         U3SplitPartial* peer_partial,
                                         uint32_t* local_seq_tx,
                                         volatile uint32_t* peer_flag) {
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (peer_partial && local_seq_tx && peer_flag) {
        imma_u3_argmax_partial_and_bar2_push_kernel<<<1u, 512u, 0, st>>>(
            nullptr, nullptr, nullptr, num_blocks, logical_n_out, rows,
            peer_partial, local_seq_tx, peer_flag);
    }
    return true;
}
#endif
""",
        "sym_hpp": """
#if defined(__MUSA_BUILD__)
bool sym_lmhead_split_ensure(const ImmaU4DenseMeta& w_gpu1) noexcept;
bool sym_lmhead_launch_gpu0(int rows, int logical_n_out, float out_scale, void* st0,
                            int split_blocks_override = 0) noexcept;
bool sym_lmhead_run_gpu1(const ImmaU4DenseMeta& w_gpu1, const float* x_gpu1, int rows,
                         int logical_n_out, float out_scale, void* out_likeliest,
                         void* scratch, size_t scratch_bytes, void* st1,
                         int split_blocks_override = 0) noexcept;
void sym_lmhead_abort_gpu0_wait(void* st1) noexcept;
#endif
""",
        "sym_hip": """
#if defined(__MUSA_BUILD__)
template <bool MULTI_ROW>
__global__ void __launch_bounds__(256)
sym_quant_and_bar2_push_compact_x_kernel(const float* __restrict__ x_f32,
                                         uint32_t* __restrict__ dst_u32,
                                         float* __restrict__ dst_scales,
                                         uint32_t* __restrict__ peer_u32,
                                         float* __restrict__ peer_scales,
                                         uint32_t* __restrict__ done_cnt,
                                         uint32_t* __restrict__ local_seq_tx,
                                         volatile uint32_t* __restrict__ peer_flag,
                                         int rows) {
    const int r = MULTI_ROW ? int(blockIdx.x) : 0;
    const int tid = int(threadIdx.x);
    __shared__ float s_wmax[8];
    float amax = s_wmax[0];
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const uint32_t packed = (amax > 0.0f) ? 1u : 0x80808080u;
    dst_u32[r * 512 + tid] = packed;
    peer_u32[r * 512 + tid] = packed;
    if (tid == 0) {
        dst_scales[r] = sc;
        peer_scales[r] = sc;
    }
    __syncthreads();
    if constexpr (MULTI_ROW) {
        if (tid == 0) {
            __threadfence_system();
            if (atomicAdd(done_cnt, 1u) + 1u == uint32_t(rows)) {
                done_cnt[0] = 0u;
                const uint32_t nxt = local_seq_tx[0] + 1u;
                local_seq_tx[0] = nxt;
                peer_flag[0] = nxt;
            }
        }
    } else {
        if (tid == 0) {
            __threadfence_system();
            const uint32_t nxt = local_seq_tx[0] + 1u;
            local_seq_tx[0] = nxt;
            peer_flag[0] = nxt;
        }
    }
}

bool sym_lmhead_split_ensure(const ImmaU4DenseMeta& w_gpu1) noexcept {
    cudaMalloc(&rt.lm_w0_buf, 1024);
    return true;
}

bool sym_lmhead_launch_gpu0(int rows, int logical_n_out, float out_scale, void* st0,
                            int split_blocks_override) noexcept {
    auto& rt = sym_rt();
    if (!rt.lm_ready || !st0 || rows < 1 || rows > 8 || rt.lm_half_blocks < 1 || logical_n_out < 1) return false;
    if (split_blocks_override < 0) return false;
    const int use_half = (split_blocks_override > 0) ? split_blocks_override : rt.lm_half_blocks;
    const int total_use = (logical_n_out + 63) / 64;
    if (use_half < 1 || use_half > rt.lm_half_blocks || total_use <= use_half) return false;
    const int n_pad0 = (rt.lm_w0_meta.n_out_padded > 0) ? rt.lm_w0_meta.n_out_padded : rt.lm_w0_meta.n_out;
    if (use_half * 64 > n_pad0) return false;
    sym_wait_flag_backoff_kernel<<<1u, 32u, 0, s0>>>(rt.lm_flag0, rt.lm_seq_rx0, 0);
    return imma_u3_lmhead_argmax_half_prequant(
        rt.lm_w0_meta, cx0, rows, 0, use_half, logical_n_out,
        rt.lm_partial0, rt.lm_scratch0, rt.lm_scratch0_bytes, st0, out_scale,
        rt.lm_partial1, rt.lm_seq_tx0, rt.lm_flag1);
}

bool sym_lmhead_run_gpu1(const ImmaU4DenseMeta& w_gpu1, const float* x_gpu1, int rows,
                         int logical_n_out, float out_scale, void* out_likeliest,
                         void* scratch, size_t scratch_bytes, void* st1,
                         int split_blocks_override) noexcept {
    auto& rt = sym_rt();
    if (!rt.lm_ready || rows < 1 || rows > 8 || split_blocks_override < 0) return false;
    const int use_half = (split_blocks_override > 0) ? split_blocks_override : rt.lm_half_blocks;
    if (use_half < 1 || use_half > rt.lm_half_blocks) return false;
    const int n_pad = (w_gpu1.n_out_padded > 0) ? w_gpu1.n_out_padded : w_gpu1.n_out;
    const int total_blocks = n_pad / 64;
    const int total_use = std::min(total_blocks, (logical_n_out + 63) / 64);
    const int hi_blocks = total_use - use_half;
    if (hi_blocks < 1) return false;
    if (rows == 1) {
        sym_quant_and_bar2_push_compact_x_kernel<false><<<1u, 256u, 0, s1>>>(
            x_gpu1, cx.x_u32, cx.x_scales, rt.lm_cx_u32_0, rt.lm_cx_scales_0,
            nullptr, rt.lm_seq_tx1, rt.lm_flag0, 1);
    } else {
        sym_quant_and_bar2_push_compact_x_kernel<true><<<unsigned(rows), 256u, 0, s1>>>(
            x_gpu1, cx.x_u32, cx.x_scales, rt.lm_cx_u32_0, rt.lm_cx_scales_0,
            rt.lm_done_cnt1, rt.lm_seq_tx1, rt.lm_flag0, rows);
    }
    return imma_u3_lmhead_argmax_half_merge_peer(
        w_gpu1, cx, rows, use_half, hi_blocks, logical_n_out,
        rt.lm_flag1, rt.lm_seq_rx1, rt.lm_partial1, out_likeliest,
        rem_scratch, rem_bytes, st1, out_scale);
}
#endif
""",
        "seams_cpp": """
bool sym_pp_draft_step_fused_argmax(Qwen4* e, int32_t token, int i,
                                    Qwen4::Pick* d_dst, Qwen4::Pick* h_dst,
                                    int dst_slot, int host_slot = 0,
                                    int split_blocks = 0) {
    std::vector<int> wkey;
    if (allow_graph) {
        wkey.push_back(0x44524654);
        wkey.push_back(e->bound_);
        wkey.push_back(dr);
        wkey.push_back(split_blocks);
    }
    sym_pp_exec_graph(e, wkey, allow_graph, [&] {
        float* own = e->hn_ + e->hc_dim_;
        if (e->opt_.window > 2) {
            (void)cudaMemcpyAsync(own, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        bool ok_head = false;
        if (split_blocks > 0) {
            ok_head = gm::sym_lmhead_run_gpu1(*out_u4, e->xn_, 1, dr, e->output_.scale, d_dst,
                                              lds, lds_b, e->st_, split_blocks);
            if (!ok_head) {
                gm::sym_lmhead_abort_gpu0_wait(e->st_);
            }
        }
        if (!ok_head) {
            gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, 1, d_dst, lds, lds_b, e->st_, e->output_.scale, dr);
        }
    });
    return true;
}

int32_t musa_sym_pp_draft(Engine* e, int32_t token, int i, float* prob) {
    if (e->next_) {
        Engine* e1 = e->next_.get();
        int split_b = 0;
        if (!gm::sym_ep2_is_ready() && gm::sym_split_lmhead_enabled_by_env() && dr > 64) {
            if (gm::sym_lmhead_split_ensure(*out_u4)) {
                const int cand = std::min(half_blocks, ((dr + 63) / 64) / 2);
                if (cand >= 1 && gm::sym_lmhead_launch_gpu0(1, dr, e1->output_.scale, e->st_, cand)) {
                    split_b = cand;
                }
            }
        }
        try {
            if (!sym_pp_draft_step_fused_argmax(q4_1, token, i, e1->d_picks_, e1->h_picks_, 0, 0, split_b)) {
                if (split_b > 0) gm::sym_lmhead_abort_gpu0_wait(e1->st_);
                return original_sym_draft(e1, token, i, prob);
            }
        } catch (...) {
            if (split_b > 0) gm::sym_lmhead_abort_gpu0_wait(e1->st_);
            throw;
        }
        return e1->h_picks_[0].token;
    }
    return original_sym_draft(e, token, i, prob);
}

void musa_sym_pp_draft_many(Engine* e0, const int* seqs, const int32_t* tokens, int n, int32_t* guesses) {
    sym_pp_draft_step_fused_argmax(q4_1, tokens[0], 0, e1->d_picks_, e1->h_picks_, 0, 0);
}

bool musa_sym_pp_bgen_mtp_tiktok(Engine& e0, void* session) {
    sym_pp_draft_step_fused_argmax(q4_1, tok, 0, e1->d_picks_, e1->h_picks_, 0, 0, 0);
    return true;
}
""",
    }


def build_golden_style_b() -> Dict[str, str]:
    """Golden Style B: Single-CTA loop 0-atomic GPU1 kernel + window >= 3 + standalone GPU0 push API."""
    g = build_golden_style_a()
    g["sym_hip"] = """
#if defined(__MUSA_BUILD__)
__global__ void __launch_bounds__(256)
sym_quant_and_bar2_push_compact_x_kernel(const float* __restrict__ x_f32,
                                         uint32_t* __restrict__ dst_u32,
                                         float* __restrict__ dst_scales,
                                         uint32_t* __restrict__ peer_u32,
                                         float* __restrict__ peer_scales,
                                         uint32_t* __restrict__ local_seq_tx,
                                         volatile uint32_t* __restrict__ peer_flag,
                                         int rows) {
    const int tid = int(threadIdx.x);
    __shared__ float s_wmax[8];
    for (int r = 0; r < rows; ++r) {
        float amax = s_wmax[0];
        const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const uint32_t v = (amax > 0.0f) ? 1u : 0x80808080u;
        dst_u32[r * 512 + tid] = v;
        peer_u32[r * 512 + tid] = v;
        if (tid == 0) { dst_scales[r] = sc; peer_scales[r] = sc; }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const uint32_t nxt = local_seq_tx[0] + 1u;
        local_seq_tx[0] = nxt;
        peer_flag[0] = nxt;
    }
}

bool sym_lmhead_split_ensure(const ImmaU4DenseMeta& w_gpu1) noexcept {
    cudaMalloc(&rt.lm_w0_buf, 1024);
    return true;
}

bool sym_lmhead_launch_gpu0(int rows, int logical_n_out, float out_scale, void* st0,
                            int split_blocks_override) noexcept {
    auto& rt = sym_rt();
    if (!rt.lm_ready || !st0 || rows < 1 || rows > 8 || logical_n_out < 1 || split_blocks_override < 0) return false;
    const int half_use = (split_blocks_override > 0) ? split_blocks_override : rt.lm_half_blocks;
    if (half_use < 1 || half_use > rt.lm_half_blocks) return false;
    const int total_use = (logical_n_out + 63) / 64;
    if (total_use - half_use < 1) return false;
    const int n_pad0 = (rt.lm_w0_meta.n_out_padded > 0) ? rt.lm_w0_meta.n_out_padded : rt.lm_w0_meta.n_out;
    if (half_use * 64 > n_pad0) return false;
    sym_wait_flag_backoff_kernel<<<1u, 32u, 0, s0>>>(rt.lm_flag0, rt.lm_seq_rx0, 0);
    return imma_u3_lmhead_argmax_half_prequant_push(
        rt.lm_w0_meta, cx0, rows, 0, half_use, logical_n_out,
        rt.lm_partial1, rt.lm_seq_tx0, rt.lm_flag1, rt.lm_scratch0, rt.lm_scratch0_bytes, st0, out_scale);
}

bool sym_lmhead_run_gpu1(const ImmaU4DenseMeta& w_gpu1, const float* x_gpu1, int rows,
                         int logical_n_out, float out_scale, void* out_likeliest,
                         void* scratch, size_t scratch_bytes, void* st1,
                         int split_blocks_override) noexcept {
    auto& rt = sym_rt();
    if (!rt.lm_ready || rows < 1 || rows > 8 || split_blocks_override < 0) return false;
    const int half_use = (split_blocks_override > 0) ? split_blocks_override : rt.lm_half_blocks;
    if (half_use < 1 || half_use > rt.lm_half_blocks) return false;
    const int total_blocks = w_gpu1.n_out_padded / 64;
    const int total_use = std::min(total_blocks, (logical_n_out + 63) / 64);
    const int hi_blocks = total_use - half_use;
    if (hi_blocks < 1) return false;
    sym_quant_and_bar2_push_compact_x_kernel<<<1u, 256u, 0, s1>>>(
        x_gpu1, cx.x_u32, cx.x_scales, rt.lm_cx_u32_0, rt.lm_cx_scales_0,
        rt.lm_seq_tx1, rt.lm_flag0, rows);
    return imma_u3_lmhead_argmax_half_merge_peer(
        w_gpu1, cx, rows, half_use, hi_blocks, logical_n_out,
        rt.lm_flag1, rt.lm_seq_rx1, rt.lm_partial1, out_likeliest,
        rem_scratch, rem_bytes, st1, out_scale);
}
#endif
"""
    g["seams_cpp"] = g["seams_cpp"].replace("if (e->opt_.window > 2)", "if (e->opt_.window >= 3)")
    return g


def run_meta_qa_mutations() -> None:
    """Verify 0 FP across 2 distinct golden styles + 18/18 single-fault negative mutations killed."""
    for label, golden in (("Golden_A_templated", build_golden_style_a()), ("Golden_B_single_cta", build_golden_style_b())):
        res = audit_all_contracts(golden)
        flat = [e for errs in res.values() for e in errs]
        assert not flat, f"META-QA FALSE POSITIVE on {label}: {flat}"

    def mut(base: Dict[str, str], file_key: str, old: str, new: str) -> Dict[str, str]:
        out = dict(base)
        assert old in out[file_key], f"Mutation anchor missing in {file_key}: {old!r}"
        out[file_key] = out[file_key].replace(old, new, 1)
        return out

    ga = build_golden_style_a()
    gb = build_golden_style_b()

    mutations: List[Tuple[str, str, Dict[str, str]]] = [
        # --- R1 mutations ---
        ("M01_drop_override_default_hdr", "R1",
         mut(ga, "sym_hpp", "int split_blocks_override = 0) noexcept;\nbool sym_lmhead_run_gpu1",
             ") noexcept;\nbool sym_lmhead_run_gpu1")),
        ("M02_drop_gpu0_upper_bound", "R1",
         mut(ga, "sym_hip", "use_half < 1 || use_half > rt.lm_half_blocks || total_use <= use_half",
             "use_half < 1 || total_use <= use_half")),
        ("M03_drop_gpu0_total_use_guard", "R1",
         mut(ga, "sym_hip", "const int total_use = (logical_n_out + 63) / 64;\n    if (use_half < 1 || use_half > rt.lm_half_blocks || total_use <= use_half) return false;",
             "if (use_half < 1 || use_half > rt.lm_half_blocks) return false;")),
        ("M04_gpu1_hi_blocks_uses_npad", "R1",
         mut(ga, "sym_hip", "const int total_use = std::min(total_blocks, (logical_n_out + 63) / 64);\n    const int hi_blocks = total_use - use_half;",
             "const int hi_blocks = total_blocks - use_half;")),
        ("M05_extra_gpu0_draft_vram_alloc", "R1",
         mut(ga, "sym_hip", "cudaMalloc(&rt.lm_w0_buf, 1024);",
             "cudaMalloc(&rt.lm_w0_buf, 1024);\n    cudaMalloc(&rt.lm_draft_w0_buf, 512);")),
        # --- R2 mutations ---
        ("M06_omit_wkey_split_blocks", "R2",
         mut(ga, "seams_cpp", "wkey.push_back(split_blocks);", "")),
        ("M07_omit_abort_in_draft_step", "R2",
         mut(ga, "seams_cpp", "if (!ok_head) {\n                gm::sym_lmhead_abort_gpu0_wait(e->st_);\n            }", "")),
        ("M08_omit_abort_in_top_draft", "R2",
         mut(ga, "seams_cpp",
             "if (split_b > 0) gm::sym_lmhead_abort_gpu0_wait(e1->st_);\n                return original_sym_draft(e1, token, i, prob);\n            }\n        } catch (...) {\n            if (split_b > 0) gm::sym_lmhead_abort_gpu0_wait(e1->st_);",
             "return original_sym_draft(e1, token, i, prob);\n            }\n        } catch (...) {")),
        ("M09_draft_many_enables_split", "R2",
         mut(ga, "seams_cpp",
             "sym_pp_draft_step_fused_argmax(q4_1, tokens[0], 0, e1->d_picks_, e1->h_picks_, 0, 0);",
             "sym_pp_draft_step_fused_argmax(q4_1, tokens[0], 0, e1->d_picks_, e1->h_picks_, 0, 0, 1024);")),
        # --- R3 mutations ---
        ("M10_own_copy_unconditional", "R3",
         mut(ga, "seams_cpp",
             "if (e->opt_.window > 2) {\n            (void)cudaMemcpyAsync(own, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);\n        }",
             "(void)cudaMemcpyAsync(own, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);")),
        ("M11_own_copy_wrong_ge2", "R3",
         mut(ga, "seams_cpp", "if (e->opt_.window > 2)", "if (e->opt_.window >= 2)")),
        # --- R4 mutations ---
        ("M12_r1_dead_branch_atomicAdd", "R4",
         mut(gb, "sym_hip",
             "if (tid == 0) {\n        __threadfence_system();",
             "if (tid == 0) {\n        if (rows > 1) atomicAdd(local_seq_tx, 1u);\n        __threadfence_system();")),
        ("M13_gpu1_fused_wrong_fence_order", "R4",
         mut(gb, "sym_hip",
             "__threadfence_system();\n        const uint32_t nxt = local_seq_tx[0] + 1u;\n        local_seq_tx[0] = nxt;\n        peer_flag[0] = nxt;",
             "const uint32_t nxt = local_seq_tx[0] + 1u;\n        local_seq_tx[0] = nxt;\n        peer_flag[0] = nxt;\n        __threadfence_system();")),
        ("M14_gpu1_still_dual_launches", "R4",
         mut(gb, "sym_hip",
             "return imma_u3_lmhead_argmax_half_merge_peer(",
             "sym_bar2_push_compact_x_kernel<<<1u, 256u, 0, s1>>>();\n    return imma_u3_lmhead_argmax_half_merge_peer(")),
        # --- R5 mutations ---
        ("M15_gpu0_fused_has_atomicAdd", "R5",
         mut(ga, "imma_hip",
             "peer_partial[row] = U3SplitPartial{m0, i0, s0, 0u};",
             "atomicAdd(local_seq_tx, 0u);\n            peer_partial[row] = U3SplitPartial{m0, i0, s0, 0u};")),
        ("M16_gpu0_still_launches_bar2_push", "R5",
         mut(ga, "sym_hip",
             "return imma_u3_lmhead_argmax_half_prequant(",
             "sym_bar2_push_u3_partial_kernel<<<1u, 32u, 0, s0>>>();\n    return imma_u3_lmhead_argmax_half_prequant(")),
        # --- R6 mutations ---
        ("M17_fused_kernel_local_lmem_array", "R6",
         mut(ga, "imma_hip",
             "const int tid = int(threadIdx.x);",
             "const int tid = int(threadIdx.x);\n    float spill_arr[8];")),
        ("M18_forbidden_cudaMemcpyPeerAsync", "R6",
         mut(ga, "sym_hip",
             "cudaMalloc(&rt.lm_w0_buf, 1024);",
             "cudaMalloc(&rt.lm_w0_buf, 1024);\n    cudaMemcpyPeerAsync(nullptr, 0, nullptr, 1, 64, nullptr);")),
        # --- Additional real-world blind-spot mutations (M19..M20) ---
        ("M19_negative_override_falls_through", "R1",
         mut(ga, "sym_hip",
             "if (split_blocks_override < 0) return false;\n    const int use_half",
             "const int use_half")),
        ("M20_draft_abort_not_exception_safe", "R2",
         mut(ga, "seams_cpp",
             "try {\n            if (!sym_pp_draft_step_fused_argmax(q4_1, token, i, e1->d_picks_, e1->h_picks_, 0, 0, split_b)) {\n                if (split_b > 0) gm::sym_lmhead_abort_gpu0_wait(e1->st_);\n                return original_sym_draft(e1, token, i, prob);\n            }\n        } catch (...) {\n            if (split_b > 0) gm::sym_lmhead_abort_gpu0_wait(e1->st_);\n            throw;\n        }",
             "if (!sym_pp_draft_step_fused_argmax(q4_1, token, i, e1->d_picks_, e1->h_picks_, 0, 0, split_b)) {\n            if (split_b > 0) gm::sym_lmhead_abort_gpu0_wait(e1->st_);\n            return original_sym_draft(e1, token, i, prob);\n        }")),
    ]

    for mname, exp_rule, mutated in mutations:
        res = audit_all_contracts(mutated)
        assert res[exp_rule], (
            f"META-QA ESCAPE: negative mutation `{mname}` was NOT caught by `{exp_rule}`! "
            f"(all errs: {res})"
        )

    print(f"PASS: Meta-QA self-check (2 golden styles 0 FP, {len(mutations)}/{len(mutations)} mutations killed)")


# ============================================================================
# Section 5: Live Repository Source Audit (R1..R6)
# ============================================================================

def main() -> int:
    run_cct_and_counterexamples()
    run_meta_qa_mutations()

    live_files = {k: p.read_text(encoding="utf-8") for k, p in TARGET_FILES.items()}
    res = audit_all_contracts(live_files)

    failed_rules = 0
    print("\n=== Wave M3 Slice 3 (O-22b + O-22c) Live Repo Contract Audit ===")
    for rule, errs in res.items():
        if errs:
            failed_rules += 1
            print(f"[RED ] {rule} ({len(errs)} violation(s)):")
            for e in errs:
                print(f"       - {e}")
        else:
            print(f"[PASS] {rule}")

    if failed_rules:
        print(f"\nSUMMARY: RED ({6 - failed_rules}/6 rules passing, {failed_rules}/6 failing — TDD RED active)")
        return 1
    print("\nSUMMARY: GREEN (6/6 rules passing)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
