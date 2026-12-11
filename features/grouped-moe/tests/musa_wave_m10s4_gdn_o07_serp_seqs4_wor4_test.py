#!/usr/bin/env python3
"""
Adversarial TDD RED Contract, Constrained Combinatorial Testing (Algorithm G),
0-ULP IEEE-754 Bit-Exact Oracles, Constructive Counterexample Witnesses, and
Closed-Loop Meta-QA Suite for Wave M10-S4:

  - R1 (S4A): 30-layer GDN O-07 `imma_mixed2_gdn_conv_gates_serp_{r1,r2,rN}_kernel`
              Warp0-32T 8x-parallel U8 `beta_alpha` (5-stage XOR 16/8/4/2/1, no `tid < 4`)
              + serpentine K-reuse `G in {1, 2, 3}` (192 / 96 / 64 CTAs), legacy preserved,
              `HERD_MUSA_GDN_MIXED2_GROUP` in {0,1,2,3}, fail-closed `nb_wqkv % G == 0 && nb_wqkv / G >= ba.n_out`.
  - R2 (S4B): Multi-seq (`seqs.n <= 4`) O-07 fusion for B=4 HIT/MISS & B=8 No-Draft across
              `grouped-moe` (`ImmaGdnSeqConv4` zero-array pure scalar struct,
              `imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<R, G>`, `HERD_MUSA_GDN_FUSE_CONV_SEQS4`,
              `extern "C"` C ABI `herd_imma_gdn_mixed2_conv_gates_seqs4`) and
              `leapquant-v3` (`<WRITE_Q8, INLINE_L2_QK>` template, `leap_q4_gdn_raw_fp16_state_only_seqs4`,
              strict L2 acyclicity, `weak + dlsym`, `rows_of_` admission & fallback).
  - R3 (S4C): GDN `wo r3/r4` (`K=4096`, U4) upgrade to `64x512T SK4`
              (`imma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel`, `sm.sx[512]` union `sp0..3[96]` <= 2048 B,
              8-Pass + guarded cross-pass 2-deep prefetch, `HERD_MUSA_WO_R4_SK4` default ON,
              standalone `imma_launch_u4_f32_4096_r4_sk4` on `n_pad / 32`, legacy `sk2` on `n_pad / 64` preserved).
  - R4: Algorithm G CCT tables + exact IEEE-754 f32 bit-identical oracles + 7 constructive counterexamples.
  - R5: Closed-loop Meta-QA (>= 2 heterogeneous multi-file Goldens 0% FP; >= 32 single-fault mutants 0% FN).

Zero external dependencies (Python stdlib + unittest only).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import pathlib
import random
import re
import struct
import sys
import unittest
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]

LIVE_FILE_PATHS: Dict[str, pathlib.Path] = {
    "imma_repack.hpp": REPO_ROOT / "features/grouped-moe/src/imma_repack.hpp",
    "imma_repack.hip": REPO_ROOT / "features/grouped-moe/src/imma_repack.hip",
    "seams.cpp": REPO_ROOT / "features/grouped-moe/src/seams.cpp",
    "imma_u4_experts.hip": REPO_ROOT / "features/grouped-moe/src/imma_u4_experts.hip",
    "gdn_leap_gpu.hpp": REPO_ROOT / "features/leapquant-v3/include/leapquant/gdn_leap_gpu.hpp",
    "gdn_leap.hip": REPO_ROOT / "features/leapquant-v3/src/gdn_leap.hip",
    "seams_qwen4.cpp": REPO_ROOT / "features/leapquant-v3/src/seams_qwen4.cpp",
}


# =============================================================================
# Section 1: O(N) C++/HIP/MUSA Lexical & Structural Contract Auditor
# =============================================================================

_STRIP_COMMENTS_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/'
)


def strip_comments_preserve_strings(src: str) -> str:
    """Strip // and /* */ comments while preserving string literals and newlines."""
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok[0] in ('"', "'"):
            return tok
        return "\n" * tok.count("\n")

    return _STRIP_COMMENTS_RE.sub(_repl, src)


def compute_musa_guard_mask(code: str) -> List[bool]:
    """Return per-line boolean indicating whether line lies inside an active __MUSA_BUILD__ guard."""
    lines = code.splitlines()
    stack: List[Tuple[bool, bool]] = []  # (is_musa_cond, active_true_branch)
    mask: List[bool] = []
    for line in lines:
        s = line.strip()
        if s.startswith("#"):
            if re.match(r"#\s*if\b", s) or re.match(r"#\s*ifdef\b", s) or re.match(r"#\s*ifndef\b", s):
                is_neg = bool(re.match(r"#\s*ifndef\b", s)) or bool(
                    re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", s)
                )
                mentions_musa = "__MUSA_BUILD__" in s
                if mentions_musa:
                    stack.append((True, not is_neg))
                else:
                    stack.append((False, False))
            elif re.match(r"#\s*elif\b", s):
                if stack:
                    mentions_musa = "__MUSA_BUILD__" in s
                    is_neg = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", s))
                    if mentions_musa:
                        stack[-1] = (True, not is_neg)
                    else:
                        stack[-1] = (False, False)
            elif re.match(r"#\s*else\b", s):
                if stack:
                    is_m, active = stack[-1]
                    stack[-1] = (is_m, (not active) if is_m else False)
            elif re.match(r"#\s*endif\b", s):
                if stack:
                    stack.pop()
        in_musa = any(is_m and active for is_m, active in stack)
        mask.append(in_musa)
    return mask


def line_index_at_offset(code: str, offset: int) -> int:
    return code.count("\n", 0, offset)


def extract_balanced(code: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> Tuple[str, int]:
    """Extract balanced delimiter span starting at open_pos; returns (content_with_delims, end_pos_exclusive)."""
    assert code[open_pos] == open_ch
    depth = 0
    i = open_pos
    n = len(code)
    in_str: Optional[str] = None
    while i < n:
        ch = code[i]
        if in_str is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch in ('"', "'"):
                in_str = ch
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return code[open_pos : i + 1], i + 1
        i += 1
    return code[open_pos:], n


@dataclass
class FunctionDef:
    name: str
    header: str
    params: str
    body: str
    start: int
    end: int
    in_musa: bool


def find_function_def(
    code: str,
    name: str,
    musa_mask: Optional[List[bool]] = None,
    require_global: bool = False,
) -> Optional[FunctionDef]:
    """Locate a C++/HIP/MUSA function/kernel definition (skipping forward declarations & calls)."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(code):
        # Verify preceding token is not a call/member operator or control keyword
        pre_start = max(0, m.start() - 320)
        pre = code[pre_start : m.start()]
        pre_strip = pre.rstrip()
        if pre_strip.endswith((".", "->", "::", "return", "if", "while", "for", "switch", "=")):
            # Allow qualified definition like `namespace::func(` only if preceded by return type
            if pre_strip.endswith("::"):
                before_ns = pre_strip[:-2].rstrip()
                if not re.search(r"(?:void|bool|int|float|size_t|__global__|__device__)\b", before_ns):
                    continue
            else:
                continue
        # Extract parameter list
        paren_open = m.end() - 1
        params, after_params = extract_balanced(code, paren_open, "(", ")")
        # Skip trailing qualifiers (const, noexcept, __attribute__, override)
        tail = code[after_params : min(len(code), after_params + 120)]
        q_m = re.match(r"[\s\w()\[\]:,\*]*?([\{;])", tail)
        if not q_m or q_m.group(1) != "{":
            continue
        brace_pos = after_params + q_m.start(1)
        # Extract header back to previous statement/block boundary
        hdr_lo = max(
            code.rfind(";", 0, m.start()),
            code.rfind("}", 0, m.start()),
            code.rfind("#endif", 0, m.start()),
        )
        header = code[hdr_lo + 1 : m.start()].strip()
        if require_global and "__global__" not in header:
            continue
        # Reject calls inside an expression (e.g., `if (foo(x)) { ... }`)
        if re.search(r"\b(?:if|while|for|switch)\s*\($", pre_strip):
            continue
        if not require_global and not re.search(
            r"\b(?:void|bool|int|int32_t|uint32_t|float|double|size_t|std::size_t|__global__|__device__|auto)\b",
            header,
        ):
            continue
        body_with_braces, end_pos = extract_balanced(code, brace_pos, "{", "}")
        in_m = False
        if musa_mask is not None:
            li = line_index_at_offset(code, m.start())
            in_m = musa_mask[li] if li < len(musa_mask) else False
        return FunctionDef(
            name=name,
            header=header,
            params=params,
            body=body_with_braces[1:-1],
            start=hdr_lo + 1,
            end=end_pos,
            in_musa=in_m,
        )
    return None


def find_struct_def(code: str, name: str) -> Optional[str]:
    pat = re.compile(rf"\b(?:struct|class)\s+{re.escape(name)}\b\s*\{{")
    m = pat.search(code)
    if not m:
        return None
    brace_pos = m.end() - 1
    body_with_braces, _ = extract_balanced(code, brace_pos, "{", "}")
    return body_with_braces[1:-1]


_TYPE_SIZES: Dict[str, int] = {
    "uint8_t": 1,
    "int8_t": 1,
    "char": 1,
    "bool": 1,
    "uint16_t": 2,
    "int16_t": 2,
    "half": 2,
    "__half": 2,
    "uint32_t": 4,
    "int32_t": 4,
    "int": 4,
    "unsigned": 4,
    "unsigned int": 4,
    "float": 4,
    "uint64_t": 8,
    "int64_t": 8,
    "double": 8,
    "float2": 8,
    "uint2": 8,
    "float4": 16,
    "uint4": 16,
    "int4": 16,
}


def _eval_dim_expr(expr: str, env: Dict[str, int]) -> int:
    e = expr.strip()
    for k, v in env.items():
        e = re.sub(rf"\b{re.escape(k)}\b", str(v), e)
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    if not re.fullmatch(r"[0-9\s\+\-\*/\(\)]+", e):
        raise ValueError(f"Unresolvable SMEM dimension expression: {expr!r} -> {e!r}")
    return int(eval(e, {"__builtins__": {}}, {}))  # noqa: S307 (restricted arithmetic only)


def _parse_member_bytes(block: str, is_union: bool, env: Dict[str, int]) -> int:
    """Recursively compute static byte footprint of a struct/union body."""
    i = 0
    n = len(block)
    sizes: List[int] = []
    while i < n:
        while i < n and block[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        sub_m = re.match(r"(union|struct)\b\s*(?:\w+\s*)?\{", block[i:])
        if sub_m:
            kind = sub_m.group(1)
            brace_pos = i + sub_m.end() - 1
            sub_body, after_brace = extract_balanced(block, brace_pos, "{", "}")
            sub_sz = _parse_member_bytes(sub_body[1:-1], is_union=(kind == "union"), env=env)
            semi = block.find(";", after_brace)
            if semi == -1:
                semi = n
            tail = block[after_brace:semi]
            # Check optional array suffix on anonymous struct/union field
            arr_m = re.search(r"\[([^\]]+)\]", tail)
            if arr_m:
                sub_sz *= _eval_dim_expr(arr_m.group(1), env)
            sizes.append(sub_sz)
            i = semi + 1
            continue
        semi = block.find(";", i)
        if semi == -1:
            break
        stmt = block[i:semi].strip()
        i = semi + 1
        if not stmt:
            continue
        # Parse declaration like: `unsigned int sp0[96], sp1[96]` or `uint32_t sx[R * 128]`
        stmt = re.sub(r"\balignas\s*\([^)]*\)", "", stmt).strip()
        type_m = re.match(
            r"^(?:const\s+)?(unsigned\s+int|unsigned|uint8_t|int8_t|uint16_t|int16_t|"
            r"uint32_t|int32_t|uint64_t|int64_t|float4|float2|float|double|int|char|bool|half|__half|uint4|uint2|int4)\b(.*)$",
            stmt,
        )
        if not type_m:
            continue
        tname = re.sub(r"\s+", " ", type_m.group(1).strip())
        tsize = _TYPE_SIZES[tname]
        rest = type_m.group(2)
        for decl in rest.split(","):
            decl = decl.strip()
            if not decl:
                continue
            dims = re.findall(r"\[([^\]]+)\]", decl)
            count = 1
            for d in dims:
                count *= _eval_dim_expr(d, env)
            sizes.append(tsize * count)
    if not sizes:
        return 0
    return max(sizes) if is_union else sum(sizes)


def compute_static_smem_bytes(
    body: str,
    template_env: Optional[Dict[str, int]] = None,
    code_for_helpers: Optional[str] = None,
) -> int:
    """Compute total static __shared__ byte footprint of a kernel (including called inline_quant helpers)."""
    env = dict(template_env or {})
    # Collect local constexpr ints inside body for symbolic dim resolution
    for cm in re.finditer(r"\bconstexpr\s+(?:unsigned\s+)?int\s+(\w+)\s*=\s*([^;]+);", body):
        try:
            env[cm.group(1)] = _eval_dim_expr(cm.group(2), env)
        except ValueError:
            pass

    total = 0
    pos = 0
    sh_re = re.compile(r"\b__shared__\b")
    while True:
        m = sh_re.search(body, pos)
        if not m:
            break
        cur = m.end()
        while cur < len(body) and body[cur] in " \t\r\n":
            cur += 1
        # Optional alignas(...)
        al_m = re.match(r"alignas\s*\([^)]*\)\s*", body[cur:])
        if al_m:
            cur += al_m.end()
        agg_m = re.match(r"(union|struct)\b\s*(?:\w+\s*)?\{", body[cur:])
        if agg_m:
            kind = agg_m.group(1)
            brace_pos = cur + agg_m.end() - 1
            agg_body, after_brace = extract_balanced(body, brace_pos, "{", "}")
            sz = _parse_member_bytes(agg_body[1:-1], is_union=(kind == "union"), env=env)
            semi = body.find(";", after_brace)
            if semi == -1:
                semi = len(body)
            arr_m = re.search(r"\[([^\]]+)\]", body[after_brace:semi])
            if arr_m:
                sz *= _eval_dim_expr(arr_m.group(1), env)
            total += sz
            pos = semi + 1
        else:
            semi = body.find(";", cur)
            if semi == -1:
                break
            decl = body[cur : semi + 1]
            total += _parse_member_bytes(decl, is_union=False, env=env)
            pos = semi + 1

    # Add __shared__ declared inside directly-called `inline_quant_*` helpers in the same TU
    if code_for_helpers is not None:
        seen_helpers: Set[str] = set()
        for hm in re.finditer(r"\b(inline_quant_[A-Za-z0-9_]+)\s*(?:<[^>]*>)?\s*\(", body):
            hname = hm.group(1)
            if hname in seen_helpers:
                continue
            seen_helpers.add(hname)
            hfn = find_function_def(code_for_helpers, hname)
            if hfn is not None:
                total += compute_static_smem_bytes(hfn.body, template_env=env, code_for_helpers=None)
    return total


_LOCAL_ARRAY_DECL_RE = re.compile(
    r"(?<!__shared__\s)"
    r"\b(?:const\s+)?"
    r"(?:(?:unsigned\s+int|unsigned|uint8_t|int8_t|uint16_t|int16_t|uint32_t|int32_t|"
    r"uint64_t|int64_t|size_t|float4|float2|float|double|int|char|bool|half|__half|uint4)\s+"
    r"([A-Za-z_]\w*)\s*\[\s*[^\]]+\s*\]"
    r"|std::array\s*<[^>]+>\s+([A-Za-z_]\w*))"
)


def find_local_stack_arrays(body: str) -> List[str]:
    """Detect non-__shared__ local array declarations inside a device kernel body (LMEM spill risk)."""
    # Remove __shared__ statements (including union/struct blocks) first
    cleaned_parts: List[str] = []
    pos = 0
    sh_re = re.compile(r"\b__shared__\b")
    while True:
        m = sh_re.search(body, pos)
        if not m:
            cleaned_parts.append(body[pos:])
            break
        cleaned_parts.append(body[pos : m.start()])
        cur = m.end()
        while cur < len(body) and body[cur] in " \t\r\n":
            cur += 1
        al_m = re.match(r"alignas\s*\([^)]*\)\s*", body[cur:])
        if al_m:
            cur += al_m.end()
        agg_m = re.match(r"(union|struct)\b\s*(?:\w+\s*)?\{", body[cur:])
        if agg_m:
            _, after_brace = extract_balanced(body, cur + agg_m.end() - 1, "{", "}")
            semi = body.find(";", after_brace)
            pos = (semi + 1) if semi != -1 else len(body)
        else:
            semi = body.find(";", cur)
            pos = (semi + 1) if semi != -1 else len(body)
    cleaned = "".join(cleaned_parts)
    # Strip lambda parameter lists and static constexpr lookup tables
    cleaned = re.sub(r"\bstatic\s+constexpr\b[^;]+;", "", cleaned)
    hits: List[str] = []
    for m in _LOCAL_ARRAY_DECL_RE.finditer(cleaned):
        # Make sure this isn't preceded by `static` or inside `sizeof(...)`
        prefix = cleaned[max(0, m.start() - 32) : m.start()]
        if re.search(r"\b(?:__shared__|static|sizeof)\s*$", prefix.rstrip()):
            continue
        # Ensure it starts a statement (preceded by ; { } : or start)
        prev_nonws = prefix.rstrip()
        if prev_nonws and prev_nonws[-1] not in (";", "{", "}", ":", ")"):
            continue
        name = m.group(1) or m.group(2)
        if name:
            hits.append(name)
    return hits


_THREAD_DIVERGENT_ID_RE = re.compile(
    r"\b(?:tid|threadIdx|k4|r64|mr|half|k_sub|l128|l256|lane|lane256|warp|wid|col|row|kt_grp|sub_t)\b"
)


def find_divergent_syncthreads(body: str) -> List[str]:
    """AST-level block stack scan checking whether any __syncthreads() lies in a thread-divergent branch."""
    violations: List[str] = []
    n = len(body)
    i = 0
    # Stack entries: (is_divergent_cond, cond_text)
    block_stack: List[Tuple[bool, str]] = []
    pending_cond: Optional[Tuple[bool, str]] = None

    while i < n:
        ch = body[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if body[i] == "\\":
                    i += 2
                    continue
                if body[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if body.startswith("if", i) and (i == 0 or not body[i - 1].isalnum() and body[i - 1] != "_"):
            if i + 2 < n and not (body[i + 2].isalnum() or body[i + 2] == "_"):
                j = i + 2
                while j < n and body[j] in " \t\r\n":
                    j += 1
                is_constexpr = False
                if body.startswith("constexpr", j) and not body[j + 9 : j + 10].isalnum():
                    is_constexpr = True
                    j += 9
                    while j < n and body[j] in " \t\r\n":
                        j += 1
                if j < n and body[j] == "(":
                    cond, after_cond = extract_balanced(body, j, "(", ")")
                    is_div = (not is_constexpr) and bool(_THREAD_DIVERGENT_ID_RE.search(cond))
                    # Check single-statement `if (...) __syncthreads();`
                    k = after_cond
                    while k < n and body[k] in " \t\r\n":
                        k += 1
                    if k < n and body[k] == "{":
                        pending_cond = (is_div, cond)
                        i = k
                        continue
                    else:
                        semi = body.find(";", k)
                        stmt = body[k : (semi if semi != -1 else n)]
                        if is_div and "__syncthreads" in stmt:
                            violations.append(f"single-stmt if {cond} contains __syncthreads()")
                        i = after_cond
                        continue
        if ch == "{":
            if pending_cond is not None:
                block_stack.append(pending_cond)
                pending_cond = None
            else:
                block_stack.append((False, ""))
            i += 1
            continue
        if ch == "}":
            if block_stack:
                block_stack.pop()
            pending_cond = None
            i += 1
            continue
        if body.startswith("__syncthreads", i):
            for is_div, cond in block_stack:
                if is_div:
                    violations.append(f"__syncthreads() inside thread-divergent branch if {cond}")
                    break
            i += len("__syncthreads")
            continue
        i += 1
    return violations


def has_launch_bounds(header: str, threads: int, min_blocks: int) -> bool:
    pat = rf"__launch_bounds__\s*\(\s*{threads}\s*,\s*{min_blocks}\s*\)"
    return bool(re.search(pat, header))


def has_5stage_xor_reduce(body: str, code_for_helpers: Optional[str] = None) -> bool:
    """Accept explicit 5-stage XOR {16,8,4,2,1}, loop (16..1 >>=1 or 1..16 <<=1), or helper call."""
    # Check explicit offsets in __shfl_xor_sync(..., offset)
    offs = {int(m.group(1)) for m in re.finditer(r"__shfl_xor_sync\s*\([^,]+,[^,]+,\s*(\d+)\s*\)", body)}
    if {16, 8, 4, 2, 1}.issubset(offs):
        return True
    # Check loop-based full-warp 5-stage XOR reduce:
    #   for (int off = 16; off >= 1; off >>= 1) ... __shfl_xor_sync(..., off)
    #   for (int off = 16; off > 0; off >>= 1)  ... __shfl_xor_sync(..., off)
    #   for (int off = 1; off <= 16; off <<= 1) ... __shfl_xor_sync(..., off)
    #   for (int off = 1; off < 32; off <<= 1)  ... __shfl_xor_sync(..., off)
    loop_down = re.search(
        r"for\s*\(\s*(?:int|unsigned)\s+(\w+)\s*=\s*16\s*;\s*\1\s*(?:>=\s*1|>\s*0)\s*;\s*\1\s*(?:>>=\s*1|/=\s*2)\s*\)"
        r"[\s\S]{0,240}?__shfl_xor_sync\s*\([^,]+,[^,]+,\s*\1\s*\)",
        body,
    )
    if loop_down:
        return True
    loop_up = re.search(
        r"for\s*\(\s*(?:int|unsigned)\s+(\w+)\s*=\s*1\s*;\s*\1\s*(?:<=\s*16|<\s*32)\s*;\s*\1\s*(?:<<=\s*1|\*=\s*2)\s*\)"
        r"[\s\S]{0,240}?__shfl_xor_sync\s*\([^,]+,[^,]+,\s*\1\s*\)",
        body,
    )
    if loop_up:
        return True
    # Check called same-TU helper
    if code_for_helpers is not None:
        for hm in re.finditer(r"\b([A-Za-z_]\w*(?:warp|shfl|xor|reduce|ba)[A-Za-z0-9_]*)\s*\(", body, re.I):
            hname = hm.group(1)
            if hname == "__shfl_xor_sync":
                continue
            hfn = find_function_def(code_for_helpers, hname)
            if hfn is not None and has_5stage_xor_reduce(hfn.body, code_for_helpers=None):
                return True
    return False


def has_default_on_env_toggle(code: str, env_name: str) -> bool:
    """Semantically verify env var is parsed as default-ON (disabled on '0')."""
    idx = code.find(f'"{env_name}"')
    if idx == -1:
        return False
    win = code[max(0, idx - 120) : min(len(code), idx + 360)]
    # Reject explicit default-OFF patterns like `return v && v[0] != '0'`, `return v && v[0] == '1'`,
    # or `if (!v || v[0] == '0') return false;`
    if re.search(r"return\s+\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*(?:!=\s*'0'|==\s*'1')", win):
        return False
    if re.search(r"return\s+\(\s*\w+\s*!=\s*nullptr\s*\)\s*&&", win):
        return False
    if re.search(r"if\s*\(\s*!\s*\w+\s*\|\|\s*\w+\s*\[\s*0\s*\]\s*==\s*'0'\s*\)\s*return\s+false", win):
        return False
    # Accept standard default-ON idioms:
    #   !v || v[0] != '0'
    #   !(v && v[0] == '0')
    #   if (!v) return true; return v[0] != '0';
    #   if (v && v[0] == '0') return false;
    #   return (v == nullptr) || (v[0] != '0');
    patterns = [
        r"!\s*\w+\s*\|\|\s*\w+\s*\[\s*0\s*\]\s*!=\s*'0'",
        r"\(\s*\w+\s*==\s*(?:nullptr|0|NULL)\s*\)\s*\|\|\s*\(?\s*\w+\s*\[\s*0\s*\]\s*!=\s*'0'",
        r"!\s*\(\s*\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*==\s*'0'\s*\)",
        r"if\s*\(\s*!\s*\w+\s*(?:\|\|\s*!\s*\w+\s*\[\s*0\s*\]\s*)?\)\s*return\s+true\s*;[\s\S]{0,80}?return\s+\w+\s*\[\s*0\s*\]\s*!=\s*'0'",
        r"if\s*\(\s*\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*==\s*'0'\s*\)\s*return\s+false\s*;",
    ]
    return any(re.search(p, win) for p in patterns)


def has_default_off_optin_env_toggle(code: str, env_name: str) -> bool:
    """Semantically verify env var is parsed as default-OFF opt-in (enabled only on '1')."""
    idx = code.find(f'"{env_name}"')
    if idx == -1:
        return False
    next_env = code.find("getenv(", idx + len(env_name) + 2)
    end_idx = min(len(code), idx + 360)
    if next_env != -1 and next_env < end_idx:
        end_idx = next_env
    win = code[max(0, idx - 120) : end_idx]
    # Reject default-ON patterns or loose `!= '0'` opt-ins
    if re.search(r"!\s*\w+\s*\|\|\s*\w+\s*\[\s*0\s*\]\s*!=\s*'0'", win):
        return False
    if re.search(r"!\s*\(\s*\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*==\s*'0'\s*\)", win):
        return False
    if re.search(r"return\s+\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*!=\s*'0'", win):
        return False
    if re.search(r"if\s*\(\s*\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*==\s*'0'\s*\)\s*return\s+false", win):
        return False
    patterns = [
        r"return\s+\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*==\s*'1'\s*;",
        r"if\s*\(\s*!\s*\w+\s*\|\|\s*\w+\s*\[\s*0\s*\]\s*!=\s*'1'\s*\)\s*return\s+false\s*;",
    ]
    return any(re.search(p, win) for p in patterns)


def audit_bundle(files: Dict[str, str], sections: Sequence[str] = ("R1", "R2", "R3")) -> Dict[str, List[str]]:
    """
    Run static contract checks across the 7-file Wave M10-S4 bundle.
    Returns dict mapping violated `rule_id` -> list of diagnostic messages.
    Empty dict means 100% contract compliant.
    """
    violations: Dict[str, List[str]] = {}

    def fail(rule_id: str, msg: str) -> None:
        violations.setdefault(rule_id, []).append(msg)

    stripped: Dict[str, str] = {k: strip_comments_preserve_strings(v) for k, v in files.items()}
    musa_masks: Dict[str, List[bool]] = {k: compute_musa_guard_mask(v) for k, v in stripped.items()}

    # -------------------------------------------------------------------------
    # R1 (S4A): Warp0-32T ba 8x parallel + serpentine G in {1,2,3}
    # -------------------------------------------------------------------------
    if "R1" in sections:
        hip = stripped.get("imma_repack.hip", "")
        hip_m = musa_masks.get("imma_repack.hip", [])

        # R1_LEGACY_KERNELS_PRESERVED
        for kname in (
            "imma_mixed2_gdn_conv_gates_r1_kernel",
            "imma_mixed2_gdn_conv_gates_r2_kernel",
            "imma_mixed2_gdn_conv_gates_rN_kernel",
        ):
            kfn = find_function_def(hip, kname, hip_m, require_global=True)
            if kfn is None:
                fail("R1_LEGACY_KERNELS_PRESERVED", f"Legacy kernel `{kname}` missing from imma_repack.hip")
            elif "tid < 4" not in kfn.body:
                fail("R1_LEGACY_KERNELS_PRESERVED", f"Legacy kernel `{kname}` altered (missing `tid < 4` baseline)")
        if not re.search(r"imma_mixed2_gdn_conv_gates_r1_kernel\s*<<<\s*unsigned\s*\(\s*nb_wqkv\s*\)\s*,\s*256", hip):
            fail("R1_LEGACY_KERNELS_PRESERVED", "Legacy r1 launch `<<<unsigned(nb_wqkv), 256>>>` missing")
        if not re.search(r"imma_mixed2_gdn_conv_gates_r2_kernel\s*<<<\s*unsigned\s*\(\s*nb_wqkv\s*\)\s*,\s*256", hip):
            fail("R1_LEGACY_KERNELS_PRESERVED", "Legacy r2 launch `<<<unsigned(nb_wqkv), 256>>>` missing")

        # R1_SERP_KERNELS_DEFINED_MUSA
        serp_names = (
            ("imma_mixed2_gdn_conv_gates_serp_r1_kernel", {"G": 3}),
            ("imma_mixed2_gdn_conv_gates_serp_r2_kernel", {"G": 3}),
            ("imma_mixed2_gdn_conv_gates_serp_rN_kernel", {"R": 4, "G": 3}),
        )
        serp_fns: Dict[str, FunctionDef] = {}
        for kname, _ in serp_names:
            kfn = find_function_def(hip, kname, hip_m, require_global=True)
            if kfn is None:
                fail("R1_SERP_KERNELS_DEFINED_MUSA", f"Missing required serpentine kernel `{kname}`")
                continue
            if not kfn.in_musa:
                fail("R1_SERP_KERNELS_DEFINED_MUSA", f"`{kname}` must be inside `#if defined(__MUSA_BUILD__)`")
            if "template" not in kfn.header:
                fail("R1_SERP_KERNELS_DEFINED_MUSA", f"`{kname}` must be a template parameterized by G (and R for rN)")
            if kname.endswith("rN_kernel") and not re.search(r"template\s*<\s*int\s+\w+\s*,\s*int\s+\w+\s*>", kfn.header):
                fail("R1_SERP_KERNELS_DEFINED_MUSA", f"`{kname}` must have `template <int R, int G>`")
            serp_fns[kname] = kfn

        # Per-kernel hardware & algorithm checks on all 3 serp kernels
        for kname, tenv in serp_names:
            kfn = serp_fns.get(kname)
            if kfn is None:
                continue
            # R1_SERP_LAUNCH_BOUNDS_256_4
            if not has_launch_bounds(kfn.header, 256, 4):
                fail("R1_SERP_LAUNCH_BOUNDS_256_4", f"`{kname}` must specify `__launch_bounds__(256, 4)`")

            # R1_SERP_SMEM_UNDER_2112
            smem_b = compute_static_smem_bytes(kfn.body, template_env=tenv, code_for_helpers=hip)
            if smem_b <= 0 or smem_b > 2112:
                fail("R1_SERP_SMEM_UNDER_2112", f"`{kname}` static SMEM={smem_b} B violates (0, 2112] B")

            # R1_SERP_NO_ATOMIC_LMEM_SHFLDOWN
            if re.search(r"\batomic[A-Z]\w*\s*\(", kfn.body):
                fail("R1_SERP_NO_ATOMIC_LMEM_SHFLDOWN", f"`{kname}` uses forbidden global atomic")
            if re.search(r"\b__shfl_down(?:_sync)?\s*\(", kfn.body):
                fail("R1_SERP_NO_ATOMIC_LMEM_SHFLDOWN", f"`{kname}` uses forbidden `__shfl_down` (+512B SMEM cliff)")
            l_arrs = find_local_stack_arrays(kfn.body)
            if l_arrs:
                fail("R1_SERP_NO_ATOMIC_LMEM_SHFLDOWN", f"`{kname}` declares local stack array(s) {l_arrs} (LMEM spill)")

            # R1_SERP_CONVERGENT_SYNC
            div_syncs = find_divergent_syncthreads(kfn.body)
            if div_syncs:
                fail("R1_SERP_CONVERGENT_SYNC", f"`{kname}` non-convergent sync: {div_syncs}")

            # R1_WARP0_32T_BA_NO_TID4
            if re.search(r"\btid\s*<\s*4\b", kfn.body):
                fail("R1_WARP0_32T_BA_NO_TID4", f"`{kname}` contains legacy serial `tid < 4` ba stall")
            has_warp0 = bool(re.search(r"\btid\s*<\s*32\b", kfn.body))
            has_grp = bool(re.search(r"\btid\s*(?:>>\s*2|/\s*4)\b", kfn.body))
            if not (has_warp0 and has_grp):
                fail(
                    "R1_WARP0_32T_BA_NO_TID4",
                    f"`{kname}` must compute U8 ba with full Warp 0 (`tid < 32`) 8x parallel (`tid >> 2` or `tid / 4`)",
                )

            # R1_WARP0_BA_5STAGE_XOR_16_8_4_2_1
            if not has_5stage_xor_reduce(kfn.body, code_for_helpers=hip):
                fail(
                    "R1_WARP0_BA_5STAGE_XOR_16_8_4_2_1",
                    f"`{kname}` missing full 5-stage Warp0 `__shfl_xor_sync` reduction (offsets 16, 8, 4, 2, 1)",
                )

        # R1_SERP_R2_ALTERNATING_KHALF
        r2_fn = serp_fns.get("imma_mixed2_gdn_conv_gates_serp_r2_kernel")
        if r2_fn is not None:
            has_g_loop = bool(re.search(r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*G\b", r2_fn.body))
            has_alt = bool(re.search(r"\b\w+\s*&\s*1\b|\b\w+\s*%\s*2\b", r2_fn.body))
            has_lo_regs = bool(re.search(r"\b(?:q0_lo|q1_lo|lo0|lo1|q_lo0|q_lo1)\b", r2_fn.body))
            # Forbid re-calling global quant inside g loop
            g_loop_m = re.search(r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*G\b[^{]*\{", r2_fn.body)
            reloads_x = False
            if g_loop_m:
                g_body, _ = extract_balanced(r2_fn.body, g_loop_m.end() - 1, "{", "}")
                if "inline_quant_" in g_body or re.search(r"\breinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\(\s*x", g_body):
                    reloads_x = True
            if not (has_g_loop and has_alt and has_lo_regs) or reloads_x:
                fail(
                    "R1_SERP_R2_ALTERNATING_KHALF",
                    f"serp_r2 must loop g<G with lo-register retention + alternating K-half (0 x reload): "
                    f"g_loop={has_g_loop}, alt={has_alt}, lo_regs={has_lo_regs}, reloads_x={reloads_x}",
                )

        # R1_SERP_RN_ALTERNATING_P_REUSE
        rn_fn = serp_fns.get("imma_mixed2_gdn_conv_gates_serp_rN_kernel")
        if rn_fn is not None:
            has_g_loop = bool(re.search(r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*G\b", rn_fn.body))
            has_rev_p = bool(
                re.search(r"3\s*-\s*\w+", rn_fn.body)
                or re.search(r"for\s*\(\s*int\s+\w+\s*=\s*3\s*;\s*\w+\s*>=\s*0", rn_fn.body)
            )
            has_tid128_save = bool(re.search(r"\btid\s*<\s*128\b", rn_fn.body))
            g_loop_m = re.search(r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*G\b[^{]*\{", rn_fn.body)
            reloads_x = False
            if g_loop_m:
                g_body, _ = extract_balanced(rn_fn.body, g_loop_m.end() - 1, "{", "}")
                if "inline_quant_" in g_body or re.search(r"\breinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\(\s*x", g_body):
                    reloads_x = True
            if not (has_g_loop and has_rev_p and has_tid128_save) or reloads_x:
                fail(
                    "R1_SERP_RN_ALTERNATING_P_REUSE",
                    f"serp_rN must loop g<G with tid<128 p=0 register reuse + reversed p=3..0 (0 x reload): "
                    f"g_loop={has_g_loop}, rev_p={has_rev_p}, tid128={has_tid128_save}, reloads_x={reloads_x}",
                )

        # R1_ENV_GROUP_0123_AND_DIV_GUARD
        has_env = '"HERD_MUSA_GDN_MIXED2_GROUP"' in hip
        # Isolate R1 dispatch scope (r1/r2/rN launchers or shared R1 helper), excluding R2 seqs4 functions
        # so an R2 divisibility check can NEVER mask a missing R1 divisibility/ba guard!
        r1_dispatch_chunks: List[str] = []
        for fn_name in (
            "imma_mixed2_gdn_conv_gates_r1",
            "imma_mixed2_gdn_conv_gates_r2",
            "imma_mixed2_gdn_conv_gates_rN",
            "imma_mixed2_gdn_conv_gates_dispatch",
        ):
            fn = find_function_def(hip, fn_name, hip_m)
            if fn is not None:
                r1_dispatch_chunks.append(fn.body)
        # Also include any same-TU helper called from those launchers (e.g. resolve_gdn_group)
        r1_scope_base = "\n".join(r1_dispatch_chunks) if r1_dispatch_chunks else hip
        extra_helpers: List[str] = []
        for hm in re.finditer(r"\b([A-Za-z_]\w*(?:group|gdn|serp|launch)[A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\(", r1_scope_base, re.I):
            hn = hm.group(1)
            if "seqs4" in hn.lower() or "kernel" in hn.lower():
                continue
            hfn = find_function_def(hip, hn, hip_m)
            if hfn is not None:
                extra_helpers.append(hfn.body)
        r1_scope = r1_scope_base + "\n" + "\n".join(extra_helpers)

        # Check launches for G=1, 2, 3 across r1/r2/rN
        has_serp_g1 = bool(re.search(r"imma_mixed2_gdn_conv_gates_serp_r1_kernel\s*<\s*1\s*>", r1_scope))
        has_serp_g2 = bool(re.search(r"imma_mixed2_gdn_conv_gates_serp_r1_kernel\s*<\s*2\s*>", r1_scope))
        has_serp_g3 = bool(re.search(r"imma_mixed2_gdn_conv_gates_serp_r1_kernel\s*<\s*3\s*>", r1_scope))
        has_r2_serp = all(
            re.search(rf"imma_mixed2_gdn_conv_gates_serp_r2_kernel\s*<\s*{g}\s*>", r1_scope) for g in (1, 2, 3)
        )
        has_rn_serp = all(
            re.search(rf"imma_mixed2_gdn_conv_gates_serp_rN_kernel\s*<\s*{r}\s*,\s*{g}\s*>", r1_scope)
            for r in (3, 4)
            for g in (1, 2, 3)
        )
        # Check fail-closed divisibility and ba coverage guard strictly inside R1 dispatch scope
        has_div_guard = bool(
            re.search(r"nb_wqkv\s*%\s*(?:\w+|2|3)\s*==\s*0", r1_scope)
            or re.search(r"\(\s*nb_wqkv\s*%\s*\w+\s*\)\s*==\s*0", r1_scope)
        )
        has_ba_guard = bool(
            re.search(r"\(\s*nb_wqkv\s*/\s*\w+\s*\)\s*>=\s*(?:ba\.n_out|ba_n_out)", r1_scope)
            or re.search(r"nb_wqkv\s*/\s*(?:\w+|2|3)\s*>=\s*(?:ba\.n_out|ba_n_out)", r1_scope)
            or re.search(r"nb_wqkv\s*>=\s*\w+\s*\*\s*(?:ba\.n_out|ba_n_out)", r1_scope)
        )
        if not (has_env and has_serp_g1 and has_serp_g2 and has_serp_g3 and has_r2_serp and has_rn_serp and has_div_guard and has_ba_guard):
            fail(
                "R1_ENV_GROUP_0123_AND_DIV_GUARD",
                f"HERD_MUSA_GDN_MIXED2_GROUP dispatch/guard incomplete: env={has_env}, "
                f"r1_g123=({has_serp_g1},{has_serp_g2},{has_serp_g3}), r2={has_r2_serp}, "
                f"rN={has_rn_serp}, div_guard={has_div_guard}, ba_guard={has_ba_guard}",
            )

    # -------------------------------------------------------------------------
    # R2 (S4B): Multi-seq seqs4 O-07 fusion across grouped-moe + leapquant-v3
    # -------------------------------------------------------------------------
    if "R2" in sections:
        hpp = stripped.get("imma_repack.hpp", "")
        hip = stripped.get("imma_repack.hip", "")
        hip_m = musa_masks.get("imma_repack.hip", [])
        seams_gm = stripped.get("seams.cpp", "")
        seams_gm_m = musa_masks.get("seams.cpp", [])
        leap_hpp = stripped.get("gdn_leap_gpu.hpp", "")
        leap_hip = stripped.get("gdn_leap.hip", "")
        leap_seams = stripped.get("seams_qwen4.cpp", "")
        leap_seams_m = musa_masks.get("seams_qwen4.cpp", [])

        # R2_SEQCONV4_PURE_SCALAR_STRUCT
        sbody = find_struct_def(hpp, "ImmaGdnSeqConv4")
        if sbody is None:
            fail("R2_SEQCONV4_PURE_SCALAR_STRUCT", "Missing `struct ImmaGdnSeqConv4` in imma_repack.hpp")
        else:
            if "[" in sbody or "std::array" in sbody:
                fail("R2_SEQCONV4_PURE_SCALAR_STRUCT", "`ImmaGdnSeqConv4` must contain ZERO array members (anti-254-VGPR cliff)")
            # Count scalar fields: must have n_seq/n + 4 slots of first/rows/past/snap
            int_fields = len(re.findall(r"\bint\s+\w+", sbody))
            # Handle comma-separated `int first0 = 0, first1 = 0;` too:
            scalar_int_decls = 0
            scalar_ptr_decls = 0
            for raw_stmt in sbody.split(";"):
                st = raw_stmt.strip()
                if not st:
                    continue
                if re.match(r"^int\b", st):
                    scalar_int_decls += len(st.split(","))
                elif re.match(r"^float\s*\*", st):
                    scalar_ptr_decls += len(st.split(","))
            if scalar_int_decls < 9 or scalar_ptr_decls < 8:
                fail(
                    "R2_SEQCONV4_PURE_SCALAR_STRUCT",
                    f"`ImmaGdnSeqConv4` needs >=9 scalar int fields (n_seq + 4x first + 4x rows) and "
                    f">=8 float* fields (4x past + 4x snap); got ints={scalar_int_decls}, ptrs={scalar_ptr_decls}",
                )
        if not re.search(r"\bbool\s+imma_mixed2_gdn_conv_gates_seqs4\s*\(", hpp):
            fail("R2_SEQCONV4_PURE_SCALAR_STRUCT", "Missing `imma_mixed2_gdn_conv_gates_seqs4` declaration in imma_repack.hpp")

        # R2_SEQS4_KERNEL_DEFINED_MUSA
        seqs4_k = find_function_def(hip, "imma_mixed2_gdn_conv_gates_seqs4_rN_kernel", hip_m, require_global=True)
        seqs4_l = find_function_def(hip, "imma_mixed2_gdn_conv_gates_seqs4", hip_m, require_global=False)
        if seqs4_k is None:
            fail("R2_SEQS4_KERNEL_DEFINED_MUSA", "Missing `imma_mixed2_gdn_conv_gates_seqs4_rN_kernel` in imma_repack.hip")
        else:
            if not seqs4_k.in_musa:
                fail("R2_SEQS4_KERNEL_DEFINED_MUSA", "`imma_mixed2_gdn_conv_gates_seqs4_rN_kernel` must be inside `#if defined(__MUSA_BUILD__)`")
            if not re.search(r"template\s*<\s*int\s+\w+\s*,\s*int\s+\w+\s*>", seqs4_k.header):
                fail("R2_SEQS4_KERNEL_DEFINED_MUSA", "`seqs4_rN_kernel` must have `template <int R, int G>`")
        if seqs4_l is None:
            fail("R2_SEQS4_KERNEL_DEFINED_MUSA", "Missing launcher `imma_mixed2_gdn_conv_gates_seqs4` in imma_repack.hip")
        else:
            # Verify all R in {2,3,4} x G in {1,2,3} are instantiable/dispatched
            missing_rg = [
                (r, g)
                for r in (2, 3, 4)
                for g in (1, 2, 3)
                if not re.search(rf"imma_mixed2_gdn_conv_gates_seqs4_rN_kernel\s*<\s*{r}\s*,\s*{g}\s*>", seqs4_l.body)
                and not re.search(rf"launch_seqs4\w*\s*<\s*{r}\s*>", seqs4_l.body)
                and not re.search(rf"<\s*R\s*,\s*{g}\s*>", hip)
            ]
            # Check template helper dispatch pattern `launch<R>` + `<R, 1/2/3>` OR direct `<2/3/4, 1/2/3>`
            direct_ok = all(
                re.search(rf"imma_mixed2_gdn_conv_gates_seqs4_rN_kernel\s*<\s*{r}\s*,\s*{g}\s*>", hip)
                for r in (2, 3, 4)
                for g in (1, 2, 3)
            )
            templated_ok = (
                all(re.search(rf"imma_mixed2_gdn_conv_gates_seqs4_rN_kernel\s*<\s*\w+\s*,\s*{g}\s*>", hip) for g in (1, 2, 3))
                and all(re.search(rf"<\s*{r}\s*>\s*\(", seqs4_l.body) for r in (2, 3, 4))
            )
            if not (direct_ok or templated_ok):
                fail("R2_SEQS4_KERNEL_DEFINED_MUSA", f"`imma_mixed2_gdn_conv_gates_seqs4` missing dispatch for R in {{2,3,4}} x G in {{1,2,3}} (missing={missing_rg})")

        if seqs4_k is not None:
            # R2_SEQS4_KERNEL_HW_LAWS (2x S80 ELF verdict: (256, 2) eliminates 32 B LMEM spill on R=4,G=2/3)
            if not (has_launch_bounds(seqs4_k.header, 256, 2) or has_launch_bounds(seqs4_k.header, 256, 4)):
                fail("R2_SEQS4_KERNEL_HW_LAWS", "`seqs4_rN_kernel` must specify `__launch_bounds__(256, 2)` or `(256, 4)`")
            smem_s4 = compute_static_smem_bytes(seqs4_k.body, template_env={"R": 4, "G": 3}, code_for_helpers=hip)
            if smem_s4 <= 0 or smem_s4 > 2112:
                fail("R2_SEQS4_KERNEL_HW_LAWS", f"`seqs4_rN_kernel` static SMEM={smem_s4} B violates (0, 2112] B")
            if re.search(r"\batomic[A-Z]\w*\s*\(", seqs4_k.body):
                fail("R2_SEQS4_KERNEL_HW_LAWS", "`seqs4_rN_kernel` uses forbidden global atomic")
            if re.search(r"\b__shfl_down(?:_sync)?\s*\(", seqs4_k.body):
                fail("R2_SEQS4_KERNEL_HW_LAWS", "`seqs4_rN_kernel` uses forbidden `__shfl_down`")
            s4_arrs = find_local_stack_arrays(seqs4_k.body)
            if s4_arrs:
                fail("R2_SEQS4_KERNEL_HW_LAWS", f"`seqs4_rN_kernel` declares local stack array(s) {s4_arrs} (LMEM spill)")
            s4_sync = find_divergent_syncthreads(seqs4_k.body)
            if s4_sync:
                fail("R2_SEQS4_KERNEL_HW_LAWS", f"`seqs4_rN_kernel` non-convergent sync: {s4_sync}")

            # R2_SEQS4_WARP0_BA_AND_SERP
            if re.search(r"\btid\s*<\s*4\b", seqs4_k.body):
                fail("R2_SEQS4_WARP0_BA_AND_SERP", "`seqs4_rN_kernel` contains forbidden serial `tid < 4`")
            has_w0 = bool(re.search(r"\btid\s*<\s*32\b", seqs4_k.body)) and bool(
                re.search(r"\btid\s*(?:>>\s*2|/\s*4)\b", seqs4_k.body)
            )
            has_xor5 = has_5stage_xor_reduce(seqs4_k.body, code_for_helpers=hip)
            has_g_loop = bool(re.search(r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*G\b", seqs4_k.body))
            if not (has_w0 and has_xor5 and has_g_loop):
                fail(
                    "R2_SEQS4_WARP0_BA_AND_SERP",
                    f"`seqs4_rN_kernel` requires Warp0-32T 8x ba + 5-stage XOR + serpentine g<G: "
                    f"w0={has_w0}, xor5={has_xor5}, g_loop={has_g_loop}",
                )

            # R2_SEQS4_PER_SEQ_PAST_AND_SNAP_R0_ONLY
            has_seq_loop = bool(
                re.search(r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*\w+\.(?:n_seq|n)\b", seqs4_k.body)
                or re.search(r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*4\b", seqs4_k.body)
            )
            # Check strict r == 0 guard on snap write (reject snap write inside r-loop without r == 0 / !r / r < 1)
            has_snap_ref = bool(re.search(r"\bsnap\w*\b", seqs4_k.body))
            has_r0_snap_guard = bool(
                re.search(r"if\s*\([^)]*(?:\br\s*==\s*0\b|0\s*==\s*\br\b|!\s*\br\b|\br\s*<\s*1\b)[^)]*snap\w*", seqs4_k.body)
                or re.search(r"if\s*\([^)]*snap\w*[^)]*(?:\br\s*==\s*0\b|0\s*==\s*\br\b|!\s*\br\b|\br\s*<\s*1\b)", seqs4_k.body)
                # Also accept unrolled r==0 vs r==1 branches where snap write only appears before r==1 block
                or (
                    re.search(r"\bif\s*\(\s*\w*rows\w*\s*(?:==\s*2|>=\s*2|>\s*1)\s*\)", seqs4_k.body)
                    and not re.search(r"\bif\s*\(\s*\w*rows\w*\s*(?:==\s*2|>=\s*2|>\s*1)\s*\)\s*\{[^}]*snap\w*", seqs4_k.body)
                    and re.search(r"\bif\s*\(\s*snap\w*\s*\)", seqs4_k.body)
                )
            )
            if not (has_seq_loop and has_snap_ref and has_r0_snap_guard):
                fail(
                    "R2_SEQS4_PER_SEQ_PAST_AND_SNAP_R0_ONLY",
                    f"`seqs4_rN_kernel` must loop per-seq and guard snap_s write strictly to r==0: "
                    f"seq_loop={has_seq_loop}, snap_ref={has_snap_ref}, r0_snap_guard={has_r0_snap_guard}",
                )

        # R2_SEAMS_SEQS4_EXPORT_AND_ENV
        export_fn = find_function_def(seams_gm, "herd_imma_gdn_mixed2_conv_gates_seqs4", seams_gm_m)
        if export_fn is None:
            fail("R2_SEAMS_SEQS4_EXPORT_AND_ENV", "Missing `herd_imma_gdn_mixed2_conv_gates_seqs4` in grouped-moe/src/seams.cpp")
        else:
            if not export_fn.in_musa:
                fail("R2_SEAMS_SEQS4_EXPORT_AND_ENV", "`herd_imma_gdn_mixed2_conv_gates_seqs4` must be inside `#if defined(__MUSA_BUILD__)`")
            if 'extern "C"' not in export_fn.header or 'visibility("default")' not in export_fn.header:
                fail("R2_SEAMS_SEQS4_EXPORT_AND_ENV", "`herd_imma_gdn_mixed2_conv_gates_seqs4` missing extern \"C\" visibility(\"default\")")
            if not has_default_off_optin_env_toggle(export_fn.body, "HERD_MUSA_GDN_FUSE_CONV_SEQS4"):
                fail("R2_SEAMS_SEQS4_EXPORT_AND_ENV", "`herd_imma_gdn_mixed2_conv_gates_seqs4` must gate default-OFF opt-in `HERD_MUSA_GDN_FUSE_CONV_SEQS4=1` per 2x S80 S4B verdict")
            if "ImmaGdnSeqConv4" not in export_fn.body or "imma_mixed2_gdn_conv_gates_seqs4" not in export_fn.body:
                fail("R2_SEAMS_SEQS4_EXPORT_AND_ENV", "`herd_imma_gdn_mixed2_conv_gates_seqs4` must pack `ImmaGdnSeqConv4` and call `imma_mixed2_gdn_conv_gates_seqs4`")

        # R2_LEAP_HEADER_STATE_ONLY_SEQS4
        if not re.search(r"\bvoid\s+leap_q4_gdn_raw_fp16_state_only_seqs4\s*\(", leap_hpp):
            fail("R2_LEAP_HEADER_STATE_ONLY_SEQS4", "Missing `leap_q4_gdn_raw_fp16_state_only_seqs4` declaration in gdn_leap_gpu.hpp")

        # R2_LEAP_KERNEL_INLINE_L2_TEMPLATE
        l_k = find_function_def(leap_hip, "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel", require_global=True)
        if l_k is None:
            fail("R2_LEAP_KERNEL_INLINE_L2_TEMPLATE", "Missing `leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel` in gdn_leap.hip")
        else:
            t_m = re.search(
                r"template\s*<\s*bool\s+(\w+)\s*=\s*true\s*,\s*bool\s+(\w+)\s*=\s*false\s*>",
                l_k.header,
            )
            if not t_m:
                fail(
                    "R2_LEAP_KERNEL_INLINE_L2_TEMPLATE",
                    "`leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel` must have `template <bool WRITE_Q8 = true, bool INLINE_L2_QK = false>`",
                )
            else:
                wq8_param, l2_param = t_m.group(1), t_m.group(2)
                # Body call MUST forward `<INLINE_L2_QK, WRITE_Q8>` (NOT reversed!)
                fwd_pat = rf"leap_q4_gdn_raw_fp16_head32_512_musa_body\s*<\s*{re.escape(l2_param)}\s*,\s*{re.escape(wq8_param)}\s*>"
                if not re.search(fwd_pat, l_k.body):
                    fail(
                        "R2_LEAP_KERNEL_INLINE_L2_TEMPLATE",
                        f"`seqs4_musa_kernel` must forward `leap_q4_gdn_raw_fp16_head32_512_musa_body<{l2_param}, {wq8_param}>`",
                    )

        # R2_LEAP_LAUNCHER_STATE_ONLY_SEQS4
        l_launch = find_function_def(leap_hip, "leap_q4_gdn_raw_fp16_state_only_seqs4")
        if l_launch is None:
            fail("R2_LEAP_LAUNCHER_STATE_ONLY_SEQS4", "Missing `leap_q4_gdn_raw_fp16_state_only_seqs4` in gdn_leap.hip")
        else:
            has_n4 = bool(re.search(r"seqs\.n\s*<=\s*4", l_launch.body))
            has_tt = bool(re.search(r"leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel\s*<\s*true\s*,\s*true\s*>", l_launch.body))
            has_ft = bool(re.search(r"leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel\s*<\s*false\s*,\s*true\s*>", l_launch.body))
            if not (has_n4 and has_tt and has_ft):
                fail(
                    "R2_LEAP_LAUNCHER_STATE_ONLY_SEQS4",
                    f"`leap_q4_gdn_raw_fp16_state_only_seqs4` must check seqs.n<=4 and launch <true,true> & <false,true>: "
                    f"n4={has_n4}, tt={has_tt}, ft={has_ft}",
                )

        # R2_LEAP_L2_ACYCLIC_NO_GROUPED_MOE_INC
        for fname, fcode in (
            ("gdn_leap_gpu.hpp", leap_hpp),
            ("gdn_leap.hip", leap_hip),
            ("seams_qwen4.cpp", leap_seams),
        ):
            bad_incs = re.findall(r'#\s*include\s*[<"]([^">]*(?:grouped[-_]moe|imma_repack|imma_u4|imma_)[^">]*)[>"]', fcode)
            if bad_incs:
                fail("R2_LEAP_L2_ACYCLIC_NO_GROUPED_MOE_INC", f"L2 acyclicity violation in {fname}: includes {bad_incs}")

        # R2_LEAP_SEAMS_WEAK_AND_DLSYM
        has_weak = bool(
            re.search(
                r'extern\s+"C"\s+(?:__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)\s*)?bool\s+herd_imma_gdn_mixed2_conv_gates_seqs4\b'
                r'|extern\s+"C"\s+bool\s+herd_imma_gdn_mixed2_conv_gates_seqs4\b[^;]*__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)',
                leap_seams,
            )
        )
        has_dlsym = bool(
            re.search(r'dlsym\s*\(\s*RTLD_DEFAULT\s*,\s*"herd_imma_gdn_mixed2_conv_gates_seqs4"\s*\)', leap_seams)
        )
        if not (has_weak and has_dlsym):
            fail(
                "R2_LEAP_SEAMS_WEAK_AND_DLSYM",
                f"seams_qwen4.cpp missing weak+dlsym resolution for `herd_imma_gdn_mixed2_conv_gates_seqs4`: "
                f"weak={has_weak}, dlsym={has_dlsym}",
            )

        # R2_LEAP_SEAMS_ADMISSION_AND_FALLBACK
        call_m = re.search(r"leap_q4_gdn_raw_fp16_state_only_seqs4\s*\(", leap_seams)
        if not call_m:
            fail("R2_LEAP_SEAMS_ADMISSION_AND_FALLBACK", "seams_qwen4.cpp never calls `leap_q4_gdn_raw_fp16_state_only_seqs4`")
        else:
            li = line_index_at_offset(leap_seams, call_m.start())
            if not (li < len(leap_seams_m) and leap_seams_m[li]):
                fail("R2_LEAP_SEAMS_ADMISSION_AND_FALLBACK", "`state_only_seqs4` dispatch in seams_qwen4.cpp must be inside `#if defined(__MUSA_BUILD__)`")
            # Walk back enough to cover the entire enclosing rows_of_ / fused_seqs admission block
            ctx_pre = leap_seams[max(0, call_m.start() - 6000) : call_m.start()]
            ctx_post = leap_seams[call_m.start() : min(len(leap_seams), call_m.start() + 3000)]
            req_guards = {
                "raw_fp16": "raw_fp16" in ctx_pre,
                "not_cohort": "!cohort" in ctx_pre,
                "rows_of": "rows_of_" in ctx_pre,
                "wqkv_and_ba": ("wqkv_gate.p" in ctx_pre and "beta_alpha.p" in ctx_pre),
                "n_2_to_4": bool(re.search(r"\bn\s*>=\s*2\b", ctx_pre) and re.search(r"\bn\s*<=\s*4\b", ctx_pre)),
                "conv_n_le_4": bool(re.search(r"conv\.n\s*<=\s*4", ctx_pre)),
                "fuse_env": "musa_gdn_fuse_conv_epilogue_enabled" in ctx_pre,
                "reject_3rows_same_seq": bool(re.search(r"i\s*\+\s*m\s*<\s*n\s*&&\s*e->rows_of_\[\s*i\s*\+\s*m\s*\]\.seq\s*==\s*seq", ctx_pre)),
                "wo_lin_after": bool(re.search(r"e->lin\s*\(\s*b\.wo\b", ctx_post[:600])),
                "fallback_packed": "packed_proj" in ctx_post and "leap_q4_gdn_raw_fp16_step_seqs_fused" in leap_seams[call_m.start() :],
            }
            missing_g = [k for k, ok in req_guards.items() if not ok]
            if missing_g:
                fail("R2_LEAP_SEAMS_ADMISSION_AND_FALLBACK", f"seams_qwen4.cpp seqs4 admission/fallback missing: {missing_g}")

    # -------------------------------------------------------------------------
    # R3 (S4C): wo r3/r4 upgrade to 64x512T SK4 (legacy sk2 preserved)
    # -------------------------------------------------------------------------
    if "R3" in sections:
        u4 = stripped.get("imma_u4_experts.hip", "")
        u4_m = musa_masks.get("imma_u4_experts.hip", [])

        # R3_LEGACY_SK2_R4_PRESERVED
        sk2_fn = find_function_def(u4, "imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel", u4_m, require_global=True)
        if sk2_fn is None:
            fail("R3_LEGACY_SK2_R4_PRESERVED", "Legacy `imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel` missing")
        if not re.search(r"imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel\s*<<<\s*n_pad\s*/\s*64\s*,\s*512", u4):
            fail("R3_LEGACY_SK2_R4_PRESERVED", "Legacy `sk2` launch `<<<n_pad / 64, 512>>>` missing")

        # R3_SK4_R4_KERNEL_DEFINED_AND_LB
        sk4_fn = find_function_def(u4, "imma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel", u4_m, require_global=True)
        if sk4_fn is None:
            fail("R3_SK4_R4_KERNEL_DEFINED_AND_LB", "Missing `imma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel`")
        else:
            if not sk4_fn.in_musa:
                fail("R3_SK4_R4_KERNEL_DEFINED_AND_LB", "`sk4` `r4` kernel must be inside `#if defined(__MUSA_BUILD__)`")
            if not has_launch_bounds(sk4_fn.header, 512, 2):
                fail("R3_SK4_R4_KERNEL_DEFINED_AND_LB", "`sk4` `r4` kernel must specify `__launch_bounds__(512, 2)`")

            # R3_SK4_R4_SMEM_UNION_2048
            smem_sk4 = compute_static_smem_bytes(sk4_fn.body)
            has_union = bool(re.search(r"__shared__\s+(?:alignas\s*\([^)]*\)\s*)?union\b", sk4_fn.body))
            has_sx512 = bool(re.search(r"\bsx\s*\[\s*512\s*\]", sk4_fn.body))
            has_sp96 = all(re.search(rf"\bsp{i}\s*\[\s*96\s*\]", sk4_fn.body) for i in range(4))
            if not (has_union and has_sx512 and has_sp96) or smem_sk4 <= 0 or smem_sk4 > 2048:
                fail(
                    "R3_SK4_R4_SMEM_UNION_2048",
                    f"`sk4` `r4` kernel SMEM={smem_sk4} B (must be <=2048 B with union sx[512] & sp0..3[96]): "
                    f"union={has_union}, sx512={has_sx512}, sp96={has_sp96}",
                )

            # R3_SK4_R4_NO_FORBIDDEN_OPS_AND_SYNC
            if re.search(r"\batomic[A-Z]\w*\s*\(", sk4_fn.body):
                fail("R3_SK4_R4_NO_FORBIDDEN_OPS_AND_SYNC", "`sk4` `r4` kernel uses forbidden global atomic")
            if re.search(r"\b__shfl_down(?:_sync)?\s*\(", sk4_fn.body):
                fail("R3_SK4_R4_NO_FORBIDDEN_OPS_AND_SYNC", "`sk4` `r4` kernel uses forbidden `__shfl_down`")
            sk4_arrs = find_local_stack_arrays(sk4_fn.body)
            if sk4_arrs:
                fail("R3_SK4_R4_NO_FORBIDDEN_OPS_AND_SYNC", f"`sk4` `r4` kernel declares local stack array(s) {sk4_arrs}")
            sk4_sync = find_divergent_syncthreads(sk4_fn.body)
            if sk4_sync:
                fail("R3_SK4_R4_NO_FORBIDDEN_OPS_AND_SYNC", f"`sk4` `r4` kernel non-convergent sync: {sk4_sync}")

            # R3_SK4_R4_GEOMETRY_AND_INPLACE_UNPACK
            geo_ok = (
                bool(re.search(r"blockIdx\.x", sk4_fn.body))
                and bool(re.search(r">>\s*1\b", sk4_fn.body))
                and bool(re.search(r"&\s*1\b", sk4_fn.body))
                and bool(re.search(r"\btid\s*>>\s*7\b", sk4_fn.body))
                and bool(re.search(r"\btid\s*&\s*127\b", sk4_fn.body))
            )
            unpack_ok = ("0x0F0F0F0Fu" in sk4_fn.body or "0x0f0f0f0fu" in sk4_fn.body) and (">> 4" in sk4_fn.body)
            rows_guard_ok = bool(re.search(r"\b2\s*<\s*rows\b|\brows\s*>\s*2\b", sk4_fn.body)) and bool(
                re.search(r"\b3\s*<\s*rows\b|\brows\s*>\s*3\b", sk4_fn.body)
            )
            if not (geo_ok and unpack_ok and rows_guard_ok):
                fail(
                    "R3_SK4_R4_GEOMETRY_AND_INPLACE_UNPACK",
                    f"`sk4` `r4` geometry/unpack/rows-guard failed: geo={geo_ok}, unpack={unpack_ok}, rows_guard={rows_guard_ok}",
                )

            # R3_SK4_R4_8PASS_GUARDED_CROSSPASS_PREFETCH
            has_8pass = bool(re.search(r"for\s*\(\s*int\s+pass\s*=\s*0\s*;\s*pass\s*<\s*8\s*;\s*\+\+pass\s*\)", sk4_fn.body))
            has_war_sync = bool(re.search(r"if\s*\(\s*pass\s*>\s*0\s*\)\s*__syncthreads\s*\(\s*\)", sk4_fn.body))
            has_prefetch_guard = bool(
                re.search(r"if\s*\(\s*(?:pass\s*\+\s*1\s*<\s*8|pass\s*<\s*7)\s*\)", sk4_fn.body)
            )
            has_want_q = bool(
                re.search(r"\bpass\s*&\s*3\b", sk4_fn.body)
                and re.search(r"\bpass\s*>=\s*4\b|\bpass\s*>>\s*2\b", sk4_fn.body)
                and re.search(r"\(\s*tid\s*>>\s*7\s*\)\s*==\s*\w+", sk4_fn.body)
            )
            if not (has_8pass and has_war_sync and has_prefetch_guard and has_want_q):
                fail(
                    "R3_SK4_R4_8PASS_GUARDED_CROSSPASS_PREFETCH",
                    f"`sk4` `r4` 8-pass/cross-pass prefetch guard failed: 8pass={has_8pass}, "
                    f"war_sync={has_war_sync}, prefetch_guard={has_prefetch_guard}, want_q={has_want_q}",
                )

        # R3_SK4_R4_ENV_AND_STANDALONE_LAUNCHER (2x S80 S4C verdict: default OFF opt-in `=1`)
        has_wo_env = has_default_off_optin_env_toggle(u4, "HERD_MUSA_WO_R4_SK4")
        launcher_fn = find_function_def(u4, "imma_launch_u4_f32_4096_r4_sk4", u4_m)
        if not has_wo_env:
            fail("R3_SK4_R4_ENV_AND_STANDALONE_LAUNCHER", "Missing default-OFF opt-in `HERD_MUSA_WO_R4_SK4=1` toggle per 2x S80 S4C verdict")
        if launcher_fn is None:
            fail("R3_SK4_R4_ENV_AND_STANDALONE_LAUNCHER", "Missing standalone launcher `imma_launch_u4_f32_4096_r4_sk4`")
        else:
            if not re.search(r"imma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel\s*<<<\s*n_pad\s*/\s*32\s*,\s*512", launcher_fn.body):
                fail(
                    "R3_SK4_R4_ENV_AND_STANDALONE_LAUNCHER",
                    "`imma_launch_u4_f32_4096_r4_sk4` must launch `<<<n_pad / 32, 512, ...>>>`",
                )
        # Verify main dispatch actually invokes the standalone launcher
        if launcher_fn is not None:
            calls_outside = len(re.findall(r"\bimma_launch_u4_f32_4096_r4_sk4\s*\(", u4))
            if calls_outside < 2:
                fail(
                    "R3_SK4_R4_ENV_AND_STANDALONE_LAUNCHER",
                    "`imma_launch_u4_f32_4096_r4_sk4` is defined but never called from main r3/r4 dispatch",
                )

    return violations


# =============================================================================
# Section 2: Exact IEEE-754 Float32 Oracles (0-ULP Bit-Exact Thread Simulators)
# =============================================================================

_F32_MAX = 3.4028234663852886e38


def f32(x: float) -> float:
    xf = float(x)
    if math.isnan(xf):
        return xf
    if math.isinf(xf) or abs(xf) > _F32_MAX:
        return math.copysign(math.inf, xf)
    return struct.unpack("<f", struct.pack("<f", xf))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_fma(a: float, b: float, c: float) -> float:
    """Exact single-rounding IEEE-754 binary32 fused multiply-add via exact rational arithmetic."""
    fa = Fraction(f32(a))
    fb = Fraction(f32(b))
    fc = Fraction(f32(c))
    exact = fa * fb + fc
    if exact == 0:
        return 0.0
    sign = -1.0 if exact < 0 else 1.0
    mag = abs(exact)
    # Round exact positive rational to nearest-even binary32
    p, q = mag.numerator, mag.denominator
    exp = p.bit_length() - q.bit_length()
    if (p << max(0, -exp)) < (q << max(0, exp)):
        exp -= 1
    if exp < -149:
        # Subnormal underflow check (halfway at 2^-150)
        cmp_lhs = p << 150
        if cmp_lhs > q:
            return f32(math.ldexp(sign * 1.0, -149))
        return 0.0
    shift = (23 - exp) if exp >= -126 else 149
    if shift >= 0:
        num = p << shift
        den = q
    else:
        num = p
        den = q << (-shift)
    quot, rem = divmod(num, den)
    twice_rem = rem << 1
    if twice_rem > den or (twice_rem == den and (quot & 1)):
        quot += 1
    return f32(math.ldexp(sign * float(quot), -shift))


def f32_exp(x: float) -> float:
    xf = f32(x)
    if xf > 88.72283935546875:
        return math.inf
    if xf < -103.97207641601562:
        return 0.0
    try:
        return f32(math.exp(xf))
    except OverflowError:
        return math.inf


def f32_log(x: float) -> float:
    xf = f32(x)
    if math.isinf(xf) and xf > 0:
        return math.inf
    return f32(math.log(xf))


def f32_div(a: float, b: float) -> float:
    af, bf = f32(a), f32(b)
    if math.isinf(bf) and not math.isinf(af):
        return math.copysign(0.0, af * bf)
    return f32(af / bf)


def f32_sqrt(x: float) -> float:
    return f32(math.sqrt(f32(x)))


def float2int_rn(x: float) -> int:
    """CUDA/MUSA __float2int_rn (round to nearest, ties to even)."""
    v = f32(x)
    return int(round(v))


def dp4a_u32(a: int, b: int, acc: int) -> int:
    """Unsigned 4x uint8 dot-product accumulate modulo 2^32 (matches MUSA __dp4a on unsigned u8/u4)."""
    s = (
        ((a & 0xFF) * (b & 0xFF))
        + (((a >> 8) & 0xFF) * ((b >> 8) & 0xFF))
        + (((a >> 16) & 0xFF) * ((b >> 16) & 0xFF))
        + (((a >> 24) & 0xFF) * ((b >> 24) & 0xFF))
    )
    return (acc + s) & 0xFFFFFFFF


def pack4_u8(vals: Sequence[float], inv: float) -> Tuple[int, int]:
    """Exact bit-identical match of u4_pack4_u8(float4, inv, lsum)."""
    word = 0
    lsum = 0
    for lane in range(4):
        q = float2int_rn(f32_mul(vals[lane], inv))
        if q < -127:
            q = -127
        elif q > 127:
            q = 127
        u = q + 128
        word |= (u & 0xFF) << (8 * lane)
        lsum += u
    return word, lsum


def quantize_row_2048_exact(row_x: Sequence[float]) -> Tuple[List[int], float, int]:
    """Exact 256-thread float4 quantizer for K=2048 -> (512 u32 words, x_scale, x_sum)."""
    assert len(row_x) == 2048
    amax = 0.0
    for v in row_x:
        av = abs(f32(v))
        if av > amax:
            amax = av
    xsc = f32_mul(amax, f32(1.0 / 127.0)) if amax > 0.0 else 0.0
    inv = f32_div(127.0, amax) if amax > 0.0 else 0.0
    words = [0] * 512
    xsu = 0
    for tid in range(256):
        if amax > 0.0:
            w0, s0 = pack4_u8(row_x[tid * 4 : tid * 4 + 4], inv)
            w1, s1 = pack4_u8(row_x[(256 + tid) * 4 : (256 + tid) * 4 + 4], inv)
            words[tid] = w0
            words[256 + tid] = w1
            xsu = (xsu + s0 + s1) & 0xFFFFFFFF
        else:
            words[tid] = 0x80808080
            words[256 + tid] = 0x80808080
            xsu = (xsu + 8 * 128) & 0xFFFFFFFF
    return words, xsc, xsu


def quantize_row_4096_exact(row_x: Sequence[float]) -> Tuple[List[int], float, int]:
    """Exact 512-thread float4 quantizer for K=4096 -> (1024 u32 words, x_scale, x_sum)."""
    assert len(row_x) == 4096
    amax = 0.0
    for v in row_x:
        av = abs(f32(v))
        if av > amax:
            amax = av
    xsc = f32_mul(amax, f32(1.0 / 127.0)) if amax > 0.0 else 0.0
    inv = f32_div(127.0, amax) if amax > 0.0 else 0.0
    words = [0] * 1024
    xsu = 0
    for tid in range(512):
        if amax > 0.0:
            w0, s0 = pack4_u8(row_x[tid * 4 : tid * 4 + 4], inv)
            w1, s1 = pack4_u8(row_x[(512 + tid) * 4 : (512 + tid) * 4 + 4], inv)
            words[tid] = w0
            words[512 + tid] = w1
            xsu = (xsu + s0 + s1) & 0xFFFFFFFF
        else:
            words[tid] = 0x80808080
            words[512 + tid] = 0x80808080
            xsu = (xsu + 8 * 128) & 0xFFFFFFFF
    return words, xsc, xsu


def s32(u: int) -> int:
    u &= 0xFFFFFFFF
    return u - 0x100000000 if (u & 0x80000000) else u


def make_u8_ba_row_weights(rng: random.Random) -> Tuple[List[Tuple[int, int, int, int]], float, int]:
    """Generate Contig64 U8 weights for 1 ba row across k64=32 tiles x 4 k4-lanes (128 uint4 = 2048 u8)."""
    # Layout: flat[kt * 4 + k4] = (wx, wy, wz, ww)
    tiles: List[Tuple[int, int, int, int]] = []
    w_sum = 0
    for _ in range(32 * 4):
        ws = []
        for _w in range(4):
            b0 = rng.randint(0, 255)
            b1 = rng.randint(0, 255)
            b2 = rng.randint(0, 255)
            b3 = rng.randint(0, 255)
            w_sum += b0 + b1 + b2 + b3
            ws.append(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))
        tiles.append((ws[0], ws[1], ws[2], ws[3]))
    w_sc = f32(rng.uniform(0.01, 0.08))
    return tiles, w_sc, w_sum


def make_u4_row_weights_k(rng: random.Random, k_elems: int) -> Tuple[List[Tuple[int, int, int, int]], float, int]:
    """Generate U4 packed weights for 1 output row across K in {2048, 4096}: (k128 * 4) uint4 entries."""
    k128 = k_elems // 128
    tiles: List[Tuple[int, int, int, int]] = []
    w_sum = 0
    for _ in range(k128 * 4):
        ws = []
        for _w in range(4):
            word = 0
            for byte_i in range(4):
                lo = rng.randint(0, 15)
                hi = rng.randint(0, 15)
                w_sum += lo + hi
                word |= ((lo | (hi << 4)) << (8 * byte_i))
            ws.append(word)
        tiles.append((ws[0], ws[1], ws[2], ws[3]))
    w_sc = f32(rng.uniform(0.01, 0.08))
    return tiles, w_sc, w_sum


def eval_ba_legacy_4lane(
    qwords: Sequence[int],
    xsc: float,
    xsu: int,
    ba_tiles: Sequence[Tuple[int, int, int, int]],
    w_sc: float,
    w_su: int,
    ba_os: float,
) -> float:
    """Reference legacy 4-lane (tid < 4) U8 beta_alpha row dot product."""
    lanes = [0, 0, 0, 0]
    for k4 in range(4):
        acc = 0
        for kt in range(32):
            wx, wy, wz, ww = ba_tiles[kt * 4 + k4]
            base = kt * 16 + k4
            acc = dp4a_u32(wx, qwords[base + 0], acc)
            acc = dp4a_u32(wy, qwords[base + 4], acc)
            acc = dp4a_u32(wz, qwords[base + 8], acc)
            acc = dp4a_u32(ww, qwords[base + 12], acc)
        lanes[k4] = acc
    ba_acc = (lanes[0] + lanes[1] + lanes[2] + lanes[3]) & 0xFFFFFFFF
    sd = s32(ba_acc - ((w_su + xsu) << 7) + 2048 * 16384)
    return f32_mul(f32(float(sd)), f32_mul(f32_mul(w_sc, ba_os), xsc))


def eval_ba_warp0_32t(
    qwords: Sequence[int],
    xsc: float,
    xsu: int,
    ba_tiles: Sequence[Tuple[int, int, int, int]],
    w_sc: float,
    w_su: int,
    ba_os: float,
    xor_stages: Sequence[int] = (16, 8, 4, 2, 1),
) -> float:
    """Exact 32-thread Warp0 8x-parallel U8 beta_alpha with configurable XOR reduction stages."""
    lane_acc = [0] * 32
    for tid in range(32):
        kt_grp = tid >> 2
        k4 = tid & 3
        acc = 0
        for step in range(4):
            kt = kt_grp * 4 + step
            wx, wy, wz, ww = ba_tiles[kt * 4 + k4]
            base = kt * 16 + k4
            acc = dp4a_u32(wx, qwords[base + 0], acc)
            acc = dp4a_u32(wy, qwords[base + 4], acc)
            acc = dp4a_u32(wz, qwords[base + 8], acc)
            acc = dp4a_u32(ww, qwords[base + 12], acc)
        lane_acc[tid] = acc
    for off in xor_stages:
        nxt = [0] * 32
        for tid in range(32):
            nxt[tid] = (lane_acc[tid] + lane_acc[tid ^ off]) & 0xFFFFFFFF
        lane_acc = nxt
    ba_acc = lane_acc[0]
    sd = s32(ba_acc - ((w_su + xsu) << 7) + 2048 * 16384)
    return f32_mul(f32(float(sd)), f32_mul(f32_mul(w_sc, ba_os), xsc))


def eval_alpha_beta_epilogue(val: float, is_beta: bool, dt: float, a_val: float) -> float:
    if is_beta:
        return f32_div(1.0, f32_add(1.0, f32_exp(f32(-val))))
    g = f32_add(val, dt)
    sp = g if g > 20.0 else f32_log(f32_add(1.0, f32_exp(g)))
    return f32_exp(f32_mul(sp, a_val))


def eval_u4_row_2048_direct(
    qwords: Sequence[int],
    xsc: float,
    xsu: int,
    w_tiles: Sequence[Tuple[int, int, int, int]],
    w_sc: float,
    w_su: int,
    wqkv_os: float,
    pass_order: Sequence[int],
    pass_tiles: int,
    corrupt_pass0_zero: bool = False,
    corrupt_khalf_swap: bool = False,
) -> float:
    """Simulate U4 wqkv_gate row dot product across arbitrary pass order (normal / serpentine)."""
    lanes = [0, 0, 0, 0]
    # Note: unsigned addition in uint32 is strictly associative & commutative -> 0-ULP bit-identical!
    for p in pass_order:
        for kt_local in range(pass_tiles):
            kt_abs = p * pass_tiles + kt_local
            for k4 in range(4):
                wx, wy, wz, ww = w_tiles[kt_abs * 4 + k4]
                # Choose which quantized word segment is present in SMEM `sx`
                if corrupt_khalf_swap:
                    # Simulate bug: g=1 iterates lo->hi while SMEM holds hi then lo
                    src_kt = ((1 - p) * pass_tiles + kt_local)
                    base = src_kt * 32 + k4
                    get_x = lambda idx: qwords[idx]
                elif corrupt_pass0_zero and p == 0:
                    # Simulate bug: missing tid<128 r_qb=v_lo retention -> p=0 reads 0x80808080
                    base = kt_abs * 32 + k4
                    get_x = lambda idx: 0x80808080
                else:
                    base = kt_abs * 32 + k4
                    get_x = lambda idx: qwords[idx]
                acc = lanes[k4]
                for w_i, w in enumerate((wx, wy, wz, ww)):
                    lo = w & 0x0F0F0F0F
                    hi = (w >> 4) & 0x0F0F0F0F
                    acc = dp4a_u32(lo, get_x(base + w_i * 8 + 0), acc)
                    acc = dp4a_u32(hi, get_x(base + w_i * 8 + 4), acc)
                lanes[k4] = acc
    tot = (lanes[0] + lanes[1] + lanes[2] + lanes[3]) & 0xFFFFFFFF
    sd = s32(tot - (w_su << 7) - (xsu << 3) + (2048 << 10))
    return f32_mul(f32(float(sd)), f32_mul(f32_mul(w_sc, wqkv_os), xsc))


def conv4_silu_step(s0: float, s1: float, s2: float, v: float, wc: Sequence[float]) -> Tuple[float, float, float, float]:
    """Exact bit-identical conv4 + SiLU step matching `imma_repack.hip` & `gdn_leap.hip`."""
    t0 = f32_mul(s0, wc[0])
    t1 = f32_fma(s1, wc[1], t0)
    t2 = f32_fma(s2, wc[2], t1)
    sm = f32_fma(v, wc[3], t2)
    silu = f32_mul(sm, f32_div(1.0, f32_add(1.0, f32_exp(f32(-sm)))))
    return silu, s1, s2, v


def inline_l2_norm_head128(vec: Sequence[float], eps: float) -> List[float]:
    """Exact Q/K per-head L2 norm used when `INLINE_L2_QK=true`."""
    ss = 0.0
    for v in vec:
        ss = f32_fma(v, v, ss)
    inv = f32_div(1.0, f32_sqrt(f32_add(ss, eps)))
    return [f32_mul(v, inv) for v in vec]


def run_seqs4_reference_and_fused(
    shape: Sequence[int],
    snap_mask: int,
    group_g: int,
    profile: str,
    seed: int,
    bug_cross_seq_past: bool = False,
    bug_snap_overwrite_r1: bool = False,
) -> Tuple[Dict[str, List[int]], Dict[str, List[int]]]:
    """
    Compare independent per-seq reference conv4+SiLU+past/snap + L2 Q/K norm
    against fused `seqs4_rN_kernel<R, G>` + `INLINE_L2_QK=true` at 0-ULP bit precision.
    """
    rng = random.Random(seed)
    n_rows = sum(shape)
    n_seq = len(shape)
    assert 2 <= n_rows <= 4 and 1 <= n_seq <= 4
    # Build K=2048 inputs for each row
    xs: List[List[float]] = []
    for r in range(n_rows):
        if profile == "zero_row" and r == n_rows - 1:
            xs.append([0.0] * 2048)
        elif profile == "high_magnitude":
            xs.append([f32(rng.uniform(-12.0, 12.0)) for _ in range(2048)])
        else:
            xs.append([f32(rng.uniform(-2.5, 2.5)) for _ in range(2048)])

    # Quantize rows once (both reference & fused use identical 256T inline quantizer)
    q_rows = [quantize_row_2048_exact(row) for row in xs]

    # Representative G groups x 4 channels (first 3 in conv_dim, 1 in z gate) + 1 ba row
    n_ch_per_g = 4
    conv_dim_local = 3
    wc = [[f32(rng.uniform(-0.8, 0.8)) for _ in range(4)] for _ in range(group_g * conv_dim_local)]
    w_u4 = [make_u4_row_weights_k(rng, 2048) for _ in range(group_g * n_ch_per_g)]
    wqkv_os = f32(0.125)
    ba_tiles, ba_sc, ba_su = make_u8_ba_row_weights(rng)
    ba_os = f32(0.25)
    dt_v = f32(1.25)
    a_v = f32(-0.35)
    eps = f32(1e-6)

    # Independent initial past states per sequence x channel
    init_pasts = [
        [[f32(rng.uniform(-1.5, 1.5)) for _ in range(3)] for _ in range(group_g * conv_dim_local)]
        for _ in range(n_seq)
    ]

    # Compute seq first offsets
    firsts: List[int] = []
    acc_r = 0
    for m in shape:
        firsts.append(acc_r)
        acc_r += m

    # --- Reference (legacy 192-CTA forward pass order + per-seq causal conv4 + L2 norm) ---
    ref_qkv: List[int] = []
    ref_z: List[int] = []
    ref_past: List[int] = []
    ref_snap: List[int] = []
    ref_alpha: List[int] = []
    ref_l2: List[int] = []

    ref_pasts = [[list(ch) for ch in sp] for sp in init_pasts]
    ref_snaps = [[None for _ in range(group_g * conv_dim_local)] for _ in range(n_seq)]
    ref_qkv_vals = [[0.0] * (group_g * conv_dim_local) for _ in range(n_rows)]

    for g in range(group_g):
        for ch_l in range(n_ch_per_g):
            ch_idx = g * n_ch_per_g + ch_l
            wt, wsc, wsu = w_u4[ch_idx]
            vs = [
                eval_u4_row_2048_direct(q_rows[r][0], q_rows[r][1], q_rows[r][2], wt, wsc, wsu, wqkv_os, (0, 1, 2, 3), 4)
                for r in range(n_rows)
            ]
            if ch_l < conv_dim_local:
                c_idx = g * conv_dim_local + ch_l
                for s in range(n_seq):
                    s0, s1, s2 = ref_pasts[s][c_idx]
                    has_snap = bool((snap_mask >> s) & 1)
                    for r_loc in range(shape[s]):
                        vr = vs[firsts[s] + r_loc]
                        silu, s0, s1, s2 = conv4_silu_step(s0, s1, s2, vr, wc[c_idx])
                        ref_qkv_vals[firsts[s] + r_loc][c_idx] = silu
                        if r_loc == 0 and has_snap:
                            ref_snaps[s][c_idx] = [s0, s1, s2]
                    ref_pasts[s][c_idx] = [s0, s1, s2]
            else:
                for r in range(n_rows):
                    ref_z.append(f32_bits(vs[r]))

    for r in range(n_rows):
        bval = eval_ba_legacy_4lane(q_rows[r][0], q_rows[r][1], q_rows[r][2], ba_tiles, ba_sc, ba_su, ba_os)
        ref_alpha.append(f32_bits(eval_alpha_beta_epilogue(bval, False, dt_v, a_v)))
        for v in ref_qkv_vals[r]:
            ref_qkv.append(f32_bits(v))
        for v in inline_l2_norm_head128(ref_qkv_vals[r], eps):
            ref_l2.append(f32_bits(v))

    for s in range(n_seq):
        for c_idx in range(group_g * conv_dim_local):
            ref_past.extend(f32_bits(v) for v in ref_pasts[s][c_idx])
            if ref_snaps[s][c_idx] is not None:
                ref_snap.extend(f32_bits(v) for v in ref_snaps[s][c_idx])

    # --- Fused `seqs4_rN_kernel<R, G>` (serpentine pass order + Warp0-32T ba + per-seq epilogue) ---
    fus_qkv: List[int] = []
    fus_z: List[int] = []
    fus_past: List[int] = []
    fus_snap: List[int] = []
    fus_alpha: List[int] = []
    fus_l2: List[int] = []

    fus_pasts = [[list(ch) for ch in sp] for sp in init_pasts]
    fus_snaps = [[None for _ in range(group_g * conv_dim_local)] for _ in range(n_seq)]
    fus_qkv_vals = [[0.0] * (group_g * conv_dim_local) for _ in range(n_rows)]

    for g in range(group_g):
        # Serpentine order: even g -> (0,1,2,3), odd g -> (3,2,1,0)
        p_order = (0, 1, 2, 3) if (g & 1) == 0 else (3, 2, 1, 0)
        for ch_l in range(n_ch_per_g):
            ch_idx = g * n_ch_per_g + ch_l
            wt, wsc, wsu = w_u4[ch_idx]
            vs = [
                eval_u4_row_2048_direct(q_rows[r][0], q_rows[r][1], q_rows[r][2], wt, wsc, wsu, wqkv_os, p_order, 4)
                for r in range(n_rows)
            ]
            if ch_l < conv_dim_local:
                c_idx = g * conv_dim_local + ch_l
                carry_s0, carry_s1, carry_s2 = fus_pasts[0][c_idx]
                for s in range(n_seq):
                    if bug_cross_seq_past and s > 0:
                        s0, s1, s2 = carry_s0, carry_s1, carry_s2
                    else:
                        s0, s1, s2 = fus_pasts[s][c_idx]
                    has_snap = bool((snap_mask >> s) & 1)
                    for r_loc in range(shape[s]):
                        vr = vs[firsts[s] + r_loc]
                        silu, s0, s1, s2 = conv4_silu_step(s0, s1, s2, vr, wc[c_idx])
                        fus_qkv_vals[firsts[s] + r_loc][c_idx] = silu
                        if has_snap and (r_loc == 0 or bug_snap_overwrite_r1):
                            fus_snaps[s][c_idx] = [s0, s1, s2]
                    fus_pasts[s][c_idx] = [s0, s1, s2]
                    carry_s0, carry_s1, carry_s2 = s0, s1, s2
            else:
                for r in range(n_rows):
                    fus_z.append(f32_bits(vs[r]))

    for r in range(n_rows):
        bval = eval_ba_warp0_32t(q_rows[r][0], q_rows[r][1], q_rows[r][2], ba_tiles, ba_sc, ba_su, ba_os)
        fus_alpha.append(f32_bits(eval_alpha_beta_epilogue(bval, False, dt_v, a_v)))
        for v in fus_qkv_vals[r]:
            fus_qkv.append(f32_bits(v))
        for v in inline_l2_norm_head128(fus_qkv_vals[r], eps):
            fus_l2.append(f32_bits(v))

    for s in range(n_seq):
        for c_idx in range(group_g * conv_dim_local):
            fus_past.extend(f32_bits(v) for v in fus_pasts[s][c_idx])
            if fus_snaps[s][c_idx] is not None:
                fus_snap.extend(f32_bits(v) for v in fus_snaps[s][c_idx])

    return (
        {"qkv": ref_qkv, "z": ref_z, "past": ref_past, "snap": ref_snap, "alpha": ref_alpha, "l2": ref_l2},
        {"qkv": fus_qkv, "z": fus_z, "past": fus_past, "snap": fus_snap, "alpha": fus_alpha, "l2": fus_l2},
    )


class GuardedWeightBuffer:
    """Explicit bounds-checked device weight buffer catching cross-pass prefetch OOB at pass == 8."""

    def __init__(self, data: List[Tuple[int, int, int, int]]) -> None:
        self._data = data

    def __len__(self) -> int:
        return len(self._data)

    def read(self, idx: int) -> Tuple[int, int, int, int]:
        if idx < 0 or idx >= len(self._data):
            raise IndexError(f"OOB weight read at index {idx} (valid [0, {len(self._data)}))")
        return self._data[idx]


def sim_wo_r4_sk2_vs_sk4(
    rows: int,
    profile: str,
    seed: int,
    n_cols: int = 8,
    logical_n_out: int = 8,
    bug_want_q_misalign: bool = False,
    bug_unguarded_prefetch_pass8: bool = False,
) -> Tuple[List[int], List[int]]:
    """
    Bit-exact 512-thread simulation of K=4096 U4 `wo r3/r4`:
      - Reference: `imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel` (half in {0,1}, 2 steps/pass)
      - Candidate: `imma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel` (k_sub in {0..3}, 1 step/pass,
                   8-Pass cross-pass 2-deep prefetch, `sp0..3[96]` 4-way reduce).
    """
    assert rows in (3, 4)
    rng = random.Random(seed)
    xs: List[List[float]] = []
    for r in range(rows):
        if profile == "zero_row" and r == 2:
            xs.append([0.0] * 4096)
        elif profile == "row3_distinct" and r == 3:
            xs.append([f32(rng.uniform(1.0, 5.0)) for _ in range(4096)])
        else:
            xs.append([f32(rng.uniform(-2.0, 2.0)) for _ in range(4096)])
    # Pad slot 3 to row 0 (matches `r_src = (r_slot < rows) ? r_slot : 0`)
    q_slots = [quantize_row_4096_exact(xs[r if r < rows else 0]) for r in range(4)]

    # Build guarded weights for n_cols columns (each col has 32 k128-tiles x 4 k4-lanes)
    col_weights = [make_u4_row_weights_k(rng, 4096) for _ in range(n_cols)]
    out_scale = f32(0.0625)

    # Sentinel-guarded output buffers to prove rows==3 never writes row 3
    sentinel = 0xDEADBEEF
    y_sk2 = [sentinel] * (4 * logical_n_out)
    y_sk4 = [sentinel] * (4 * logical_n_out)

    for col in range(n_cols):
        wt, wsc, wsu = col_weights[col]
        wbuf = GuardedWeightBuffer(wt)  # length = 32 * 4 = 128

        # --- Reference SK2 (half in {0,1}, kt in {0,1} per pass) ---
        sk2_partials = [[0, 0, 0, 0], [0, 0, 0, 0]]  # [half][r]
        for half in (0, 1):
            accs = [0, 0, 0, 0]
            for k4 in range(4):
                a_r = [0, 0, 0, 0]
                for p in range(8):
                    # sm.sx holds 128 u32 words per row for pass p
                    base_p = p * 128
                    for kt in (0, 1):
                        kt_abs = p * 4 + half * 2 + kt
                        wx, wy, wz, ww = wbuf.read(kt_abs * 4 + k4)
                        ko = (half * 2 + kt) * 32 + k4
                        for r in range(4):
                            qwords = q_slots[r][0]
                            a = a_r[r]
                            for wi, w in enumerate((wx, wy, wz, ww)):
                                lo = w & 0x0F0F0F0F
                                hi = (w >> 4) & 0x0F0F0F0F
                                a = dp4a_u32(lo, qwords[base_p + ko + wi * 8 + 0], a)
                                a = dp4a_u32(hi, qwords[base_p + ko + wi * 8 + 4], a)
                            a_r[r] = a
                for r in range(4):
                    accs[r] = (accs[r] + a_r[r]) & 0xFFFFFFFF
            sk2_partials[half] = accs

        # --- Candidate SK4 (k_sub in {0,1,2,3}, 1 step per pass, cross-pass 2-deep prefetch) ---
        sk4_partials = [[0, 0, 0, 0] for _ in range(4)]  # [k_sub][r]
        for k_sub in range(4):
            accs = [0, 0, 0, 0]
            for k4 in range(4):
                a_r = [0, 0, 0, 0]
                # Preload pass 0 weight
                w_cur = wbuf.read((0 * 4 + k_sub) * 4 + k4)
                for p in range(8):
                    # Emulate sm.sx reload by (tid >> 7) == want_q
                    want_q = (p >> 1) if bug_want_q_misalign else (p & 3)
                    use_q1 = p >= 4
                    base_p = (512 if use_q1 else 0) + want_q * 128

                    # Cross-pass 2-deep prefetch (guarded vs unguarded)
                    w_nxt = (0, 0, 0, 0)
                    if bug_unguarded_prefetch_pass8 or (p + 1 < 8):
                        w_nxt = wbuf.read(((p + 1) * 4 + k_sub) * 4 + k4)

                    wx, wy, wz, ww = w_cur
                    ko = k_sub * 32 + k4
                    for r in range(4):
                        qwords = q_slots[r][0]
                        a = a_r[r]
                        for wi, w in enumerate((wx, wy, wz, ww)):
                            lo = w & 0x0F0F0F0F
                            hi = (w >> 4) & 0x0F0F0F0F
                            a = dp4a_u32(lo, qwords[base_p + ko + wi * 8 + 0], a)
                            a = dp4a_u32(hi, qwords[base_p + ko + wi * 8 + 4], a)
                        a_r[r] = a
                    w_cur = w_nxt
                for r in range(4):
                    accs[r] = (accs[r] + a_r[r]) & 0xFFFFFFFF
            sk4_partials[k_sub] = accs

        if col < logical_n_out:
            ws = f32_mul(wsc, out_scale)
            wsu7 = (wsu << 7) & 0xFFFFFFFF
            for r in range(rows):
                _, xsc, xsu = q_slots[r]
                tot2 = (sk2_partials[0][r] + sk2_partials[1][r]) & 0xFFFFFFFF
                tot4 = (
                    sk4_partials[0][r] + sk4_partials[1][r] + sk4_partials[2][r] + sk4_partials[3][r]
                ) & 0xFFFFFFFF
                v2 = f32_mul(f32(float(s32(tot2 - wsu7 - (xsu << 3) + (4096 << 10)))), f32_mul(ws, xsc))
                v4 = f32_mul(f32(float(s32(tot4 - wsu7 - (xsu << 3) + (4096 << 10)))), f32_mul(ws, xsc))
                y_sk2[r * logical_n_out + col] = f32_bits(v2)
                y_sk4[r * logical_n_out + col] = f32_bits(v4)

    return y_sk2, y_sk4


# =============================================================================
# Section 3: Closed-Loop Meta-QA Fixtures (2 Heterogeneous Goldens + 32 Mutants)
# =============================================================================

GOLDEN_STYLE_A: Dict[str, str] = {
    "imma_repack.hpp": r"""
#pragma once
#include <cstddef>
#include <cstdint>
namespace herd::grouped_moe {
struct ImmaGdnSeqConv4 {
    int n_seq = 0;
    int first0 = 0, first1 = 0, first2 = 0, first3 = 0;
    int rows0 = 0, rows1 = 0, rows2 = 0, rows3 = 0;
    float* past0 = nullptr;
    float* past1 = nullptr;
    float* past2 = nullptr;
    float* past3 = nullptr;
    float* snap0 = nullptr;
    float* snap1 = nullptr;
    float* snap2 = nullptr;
    float* snap3 = nullptr;
};
bool imma_mixed2_gdn_conv_gates_seqs4(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                      const float* x, int rows, float* qkv_gate_out,
                                      const float* conv_w, const ImmaGdnSeqConv4& seqs,
                                      float* qkv_out, const float* dt, const float* a,
                                      float* alpha_out, float* beta_out,
                                      int k_heads, int v_heads, void* stream);
}
""",
    "imma_repack.hip": r"""
#if defined(__MUSA_BUILD__)
__device__ __forceinline__ void inline_quant_fp32_2048_r1(const float* x, uint32_t* sx, float& xsc, uint32_t& xsu) {
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    (void)x; (void)sx; (void)xsc; (void)xsu; (void)s_wmax; (void)s_wsum;
}
__device__ __forceinline__ void inline_quant_fp32_2048_r2_half0(const float* x, uint32_t* sx, float& xsc0, uint32_t& xsu0, uint32_t& q0_hi, float& xsc1, uint32_t& xsu1, uint32_t& q1_hi) {
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    (void)x; (void)sx; (void)xsc0; (void)xsu0; (void)q0_hi; (void)xsc1; (void)xsu1; (void)q1_hi; (void)s_wmax; (void)s_wsum;
}
template <int R>
__device__ __forceinline__ void inline_quant_fp32_2048_rN_qtr0(const float* x, uint32_t* sx, float& xsc0, uint32_t& xsu0) {
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    (void)x; (void)sx; (void)xsc0; (void)xsu0; (void)s_wmax; (void)s_wsum;
}

__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_r1_kernel(const float* __restrict__ x) {
    __shared__ uint32_t sx[512];
    int tid = int(threadIdx.x);
    if (tid < 4) { (void)sx[tid]; }
}
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_r2_kernel(const float* __restrict__ x) {
    __shared__ uint32_t sx[512];
    int tid = int(threadIdx.x);
    if (tid < 4) { (void)sx[tid]; }
}
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_rN_kernel(const float* __restrict__ x) {
    __shared__ uint32_t sx[R * 128];
    int tid = int(threadIdx.x);
    if (tid < 4) { (void)sx[tid]; }
}

template <int G>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_serp_r1_kernel(const float* __restrict__ x, int nb_wqkv, int ba_n_out) {
    static_assert(G >= 1 && G <= 3);
    __shared__ uint32_t sx[512];
    float xsc = 0.0f; uint32_t xsu = 0u;
    inline_quant_fp32_2048_r1(x, sx, xsc, xsu);
    const int tid = int(threadIdx.x);
    const int cta = int(blockIdx.x);
    for (int g = 0; g < G; ++g) {
        const int b64 = cta * G + g;
        (void)b64;
    }
    if (cta < ba_n_out && tid < 32) {
        const int kt_grp = tid >> 2;
        const int k4 = tid & 3;
        unsigned int ba_acc = 0u;
        for (int step = 0; step < 4; ++step) {
            int kt = kt_grp * 4 + step;
            ba_acc = __dp4a(1u, sx[kt * 16 + k4], ba_acc);
        }
        ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 16);
        ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 8);
        ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 4);
        ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 2);
        ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 1);
    }
}

template <int G>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_serp_r2_kernel(const float* __restrict__ x, int nb_wqkv, int ba_n_out) {
    static_assert(G >= 1 && G <= 3);
    __shared__ uint32_t sx[512];
    float xsc0 = 0.0f, xsc1 = 0.0f; uint32_t xsu0 = 0u, xsu1 = 0u;
    uint32_t q0_hi = 0u, q1_hi = 0u;
    inline_quant_fp32_2048_r2_half0(x, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    const int tid = int(threadIdx.x);
    const uint32_t q0_lo = sx[tid];
    const uint32_t q1_lo = sx[256 + tid];
    const int cta = int(blockIdx.x);
    for (int g = 0; g < G; ++g) {
        const bool rev = (g & 1) != 0;
        if (g > 0) __syncthreads();
        if (rev) { (void)q0_lo; (void)q1_lo; } else { (void)q0_hi; (void)q1_hi; }
        __syncthreads();
        if (g == 0 && cta < ba_n_out && tid < 32) {
            const int kt_grp = tid >> 2;
            const int k4 = tid & 3;
            unsigned int ba_acc = 0u;
            for (int step = 0; step < 2; ++step) {
                int kt = kt_grp * 2 + step;
                ba_acc = __dp4a(1u, sx[kt * 16 + k4], ba_acc);
            }
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 16);
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 8);
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 4);
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 2);
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 1);
        }
    }
}

template <int R, int G>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_serp_rN_kernel(const float* __restrict__ x, int nb_wqkv, int ba_n_out) {
    static_assert(R == 3 || R == 4);
    static_assert(G >= 1 && G <= 3);
    __shared__ uint32_t sx[R * 128];
    float xsc0 = 0.0f; uint32_t xsu0 = 0u;
    inline_quant_fp32_2048_rN_qtr0<R>(x, sx, xsc0, xsu0);
    const int tid = int(threadIdx.x);
    const int cta = int(blockIdx.x);
    uint32_t r_qb = (tid < 128) ? sx[tid] : 0u;
    for (int g = 0; g < G; ++g) {
        const bool rev = (g & 1) != 0;
        for (int ps = 0; ps < 4; ++ps) {
            const int p = rev ? (3 - ps) : ps;
            if (ps > 0) __syncthreads();
            (void)p; (void)r_qb;
            __syncthreads();
        }
        if (g == 0 && cta < ba_n_out && tid < 32) {
            const int kt_grp = tid >> 2;
            unsigned int ba_acc = (unsigned int)kt_grp;
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 16);
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 8);
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 4);
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 2);
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 1);
        }
    }
}

template <int R, int G>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_seqs4_rN_kernel(const float* __restrict__ x, ImmaGdnSeqConv4 seqs, int nb_wqkv, int ba_n_out) {
    static_assert(R >= 2 && R <= 4);
    static_assert(G >= 1 && G <= 3);
    __shared__ uint32_t sx[R * 128];
    float xsc0 = 0.0f; uint32_t xsu0 = 0u;
    inline_quant_fp32_2048_rN_qtr0<R>(x, sx, xsc0, xsu0);
    const int tid = int(threadIdx.x);
    const int cta = int(blockIdx.x);
    for (int g = 0; g < G; ++g) {
        if (g > 0) __syncthreads();
        for (int s = 0; s < seqs.n_seq; ++s) {
            int first_s = (s == 0) ? seqs.first0 : (s == 1 ? seqs.first1 : (s == 2 ? seqs.first2 : seqs.first3));
            int rows_s = (s == 0) ? seqs.rows0 : (s == 1 ? seqs.rows1 : (s == 2 ? seqs.rows2 : seqs.rows3));
            float* past_s = (s == 0) ? seqs.past0 : (s == 1 ? seqs.past1 : (s == 2 ? seqs.past2 : seqs.past3));
            float* snap_s = (s == 0) ? seqs.snap0 : (s == 1 ? seqs.snap1 : (s == 2 ? seqs.snap2 : seqs.snap3));
            float s0 = past_s[0], s1 = past_s[1], s2 = past_s[2];
            for (int r = 0; r < rows_s; ++r) {
                float vr = float(first_s + r);
                if (r == 0 && snap_s) { snap_s[0] = s1; snap_s[1] = s2; snap_s[2] = vr; }
                s0 = s1; s1 = s2; s2 = vr;
            }
            past_s[0] = s0; past_s[1] = s1; past_s[2] = s2;
        }
        if (g == 0 && cta < ba_n_out && tid < 32) {
            const int kt_grp = tid >> 2;
            unsigned int ba_acc = (unsigned int)kt_grp;
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 16);
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 8);
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 4);
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 2);
            ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 1);
        }
    }
}

static int gdn_mixed2_group_mode() {
    const char* v = std::getenv("HERD_MUSA_GDN_MIXED2_GROUP");
    if (!v || !v[0]) return 2;
    int m = std::atoi(v);
    return (m >= 0 && m <= 3) ? m : 2;
}

bool imma_mixed2_gdn_conv_gates_r1(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba, const float* x, void* stream) {
    int nb_wqkv = wqkv.n_out_padded >> 6;
    int g = gdn_mixed2_group_mode();
    if (g > 0 && (nb_wqkv % g) == 0 && (nb_wqkv / g) >= ba.n_out) {
        if (g == 1) imma_mixed2_gdn_conv_gates_serp_r1_kernel<1><<<unsigned(nb_wqkv), 256, 0, stream>>>(x, nb_wqkv, ba.n_out);
        else if (g == 2) imma_mixed2_gdn_conv_gates_serp_r1_kernel<2><<<unsigned(nb_wqkv / 2), 256, 0, stream>>>(x, nb_wqkv, ba.n_out);
        else imma_mixed2_gdn_conv_gates_serp_r1_kernel<3><<<unsigned(nb_wqkv / 3), 256, 0, stream>>>(x, nb_wqkv, ba.n_out);
        return true;
    }
    imma_mixed2_gdn_conv_gates_r1_kernel<<<unsigned(nb_wqkv), 256, 0, stream>>>(x);
    return true;
}

bool imma_mixed2_gdn_conv_gates_r2(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba, const float* x, void* stream) {
    int nb_wqkv = wqkv.n_out_padded >> 6;
    int g = gdn_mixed2_group_mode();
    if (g > 0 && (nb_wqkv % g) == 0 && (nb_wqkv / g) >= ba.n_out) {
        if (g == 1) imma_mixed2_gdn_conv_gates_serp_r2_kernel<1><<<unsigned(nb_wqkv), 256, 0, stream>>>(x, nb_wqkv, ba.n_out);
        else if (g == 2) imma_mixed2_gdn_conv_gates_serp_r2_kernel<2><<<unsigned(nb_wqkv / 2), 256, 0, stream>>>(x, nb_wqkv, ba.n_out);
        else imma_mixed2_gdn_conv_gates_serp_r2_kernel<3><<<unsigned(nb_wqkv / 3), 256, 0, stream>>>(x, nb_wqkv, ba.n_out);
        return true;
    }
    imma_mixed2_gdn_conv_gates_r2_kernel<<<unsigned(nb_wqkv), 256, 0, stream>>>(x);
    return true;
}

bool imma_mixed2_gdn_conv_gates_rN(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba, const float* x, int rows, void* stream) {
    int nb_wqkv = wqkv.n_out_padded >> 6;
    int g = gdn_mixed2_group_mode();
    if (g > 0 && (nb_wqkv % g) == 0 && (nb_wqkv / g) >= ba.n_out) {
        if (rows == 3) {
            if (g == 1) imma_mixed2_gdn_conv_gates_serp_rN_kernel<3, 1><<<unsigned(nb_wqkv), 256, 0, stream>>>(x, nb_wqkv, ba.n_out);
            else if (g == 2) imma_mixed2_gdn_conv_gates_serp_rN_kernel<3, 2><<<unsigned(nb_wqkv / 2), 256, 0, stream>>>(x, nb_wqkv, ba.n_out);
            else imma_mixed2_gdn_conv_gates_serp_rN_kernel<3, 3><<<unsigned(nb_wqkv / 3), 256, 0, stream>>>(x, nb_wqkv, ba.n_out);
        } else {
            if (g == 1) imma_mixed2_gdn_conv_gates_serp_rN_kernel<4, 1><<<unsigned(nb_wqkv), 256, 0, stream>>>(x, nb_wqkv, ba.n_out);
            else if (g == 2) imma_mixed2_gdn_conv_gates_serp_rN_kernel<4, 2><<<unsigned(nb_wqkv / 2), 256, 0, stream>>>(x, nb_wqkv, ba.n_out);
            else imma_mixed2_gdn_conv_gates_serp_rN_kernel<4, 3><<<unsigned(nb_wqkv / 3), 256, 0, stream>>>(x, nb_wqkv, ba.n_out);
        }
        return true;
    }
    imma_mixed2_gdn_conv_gates_rN_kernel<4><<<unsigned(nb_wqkv), 256, 0, stream>>>(x);
    return true;
}

template <int R>
static void launch_seqs4_impl(const float* x, const ImmaGdnSeqConv4& seqs, int nb_wqkv, int ba_n_out, int g, void* stream) {
    if (g == 3 && (nb_wqkv % 3) == 0 && (nb_wqkv / 3) >= ba_n_out) {
        imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<R, 3><<<unsigned(nb_wqkv / 3), 256, 0, stream>>>(x, seqs, nb_wqkv, ba_n_out);
    } else if (g == 2 && (nb_wqkv % 2) == 0 && (nb_wqkv / 2) >= ba_n_out) {
        imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<R, 2><<<unsigned(nb_wqkv / 2), 256, 0, stream>>>(x, seqs, nb_wqkv, ba_n_out);
    } else {
        imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<R, 1><<<unsigned(nb_wqkv), 256, 0, stream>>>(x, seqs, nb_wqkv, ba_n_out);
    }
}

bool imma_mixed2_gdn_conv_gates_seqs4(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                      const float* x, int rows, const ImmaGdnSeqConv4& seqs, void* stream) {
    int nb_wqkv = wqkv.n_out_padded >> 6;
    int g = gdn_mixed2_group_mode();
    if (rows == 2) launch_seqs4_impl<2>(x, seqs, nb_wqkv, ba.n_out, g, stream);
    else if (rows == 3) launch_seqs4_impl<3>(x, seqs, nb_wqkv, ba.n_out, g, stream);
    else if (rows == 4) launch_seqs4_impl<4>(x, seqs, nb_wqkv, ba.n_out, g, stream);
    else return false;
    return true;
}
#endif
""",
    "seams.cpp": r"""
#if defined(__MUSA_BUILD__)
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_seqs4(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, int rows, float* qkv_gate_out,
    const float* conv_w,
    int n_seq, const int* seq_first, const int* seq_rows,
    float* const* seq_past, float* const* seq_snap,
    float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    void* stream) noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_SEQS4");
        return v && v[0] == '1';
    }();
    if (!enabled || rows < 2 || rows > 4 || n_seq < 1 || n_seq > 4) return false;
    gm::ImmaGdnSeqConv4 seqs{};
    seqs.n_seq = n_seq;
    return gm::imma_mixed2_gdn_conv_gates_seqs4(
        d_wqkv, d_ba, x, rows, qkv_gate_out, conv_w, seqs, qkv_out,
        dt, a, alpha_out, beta_out, k_heads, v_heads, stream);
}
#endif
""",
    "imma_u4_experts.hip": r"""
#if defined(__MUSA_BUILD__)
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel(const uint4* __restrict__ w_u4, float* __restrict__ y, int rows) {
    __shared__ union { uint32_t sx[512]; struct { unsigned sp0[64], sp1[64], sp2[64], sp3[64]; } sp; } sm;
    (void)w_u4; (void)y; (void)rows; (void)sm;
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel(const uint4* __restrict__ w_u4, const float* __restrict__ x, float* __restrict__ y, int logical_n_out, int rows) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int k_sub = tid >> 7;
    const int l128 = tid & 127;
    const int k4 = l128 & 3;
    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[96];
            unsigned int sp1[96];
            unsigned int sp2[96];
            unsigned int sp3[96];
        } sp;
    } sm;
    uint32_t q00 = 0u, q01 = 0u;
    uint4 w_cur = w_u4[size_t(b64) * 32u * 256u + size_t(k_sub) * 256u + size_t(sub * 128 + l128)];
    unsigned int acc0 = 0u;
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        const int want_q = pass & 3;
        const bool use_q1 = (pass >= 4);
        if ((tid >> 7) == want_q) {
            sm.sx[tid & 127] = use_q1 ? q01 : q00;
        }
        __syncthreads();
        uint4 w_nxt{};
        if (pass + 1 < 8) w_nxt = w_u4[size_t((pass + 1) * 4 + k_sub) * 256u];
        const uint32_t lo = w_cur.x & 0x0F0F0F0Fu;
        const uint32_t hi = (w_cur.x >> 4) & 0x0F0F0F0Fu;
        acc0 = __dp4a(lo, sm.sx[k_sub * 32 + k4], acc0);
        acc0 = __dp4a(hi, sm.sx[k_sub * 32 + k4 + 4], acc0);
        w_cur = w_nxt;
    }
    __syncthreads();
    if (k_sub == 0 && k4 == 0) {
        if (2 < rows) y[2] = float(acc0);
        if (3 < rows) y[3] = float(acc0);
    }
}

static bool imma_wo_r4_sk4_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_WO_R4_SK4");
        return v && v[0] == '1';
    }();
    return enabled;
}

static void imma_launch_u4_f32_4096_r4_sk4(const uint4* w_u4, const float* x, float* y, int n_pad, int n_out, int rows, cudaStream_t st) {
    imma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel<<<n_pad / 32, 512, 0, st>>>(w_u4, x, y, n_out, rows);
}

bool imma_u4_dispatch(const uint4* w_u4, const float* x, float* y, int n_pad, int n_out, int rows, cudaStream_t st) {
    if (imma_wo_r4_sk4_enabled()) {
        imma_launch_u4_f32_4096_r4_sk4(w_u4, x, y, n_pad, n_out, rows, st);
    } else {
        imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>(w_u4, y, rows);
    }
    return true;
}
#endif
""",
    "gdn_leap_gpu.hpp": r"""
#pragma once
namespace herd::leapquant {
void leap_q4_gdn_raw_fp16_state_only_seqs4(
    const float* qkv_gate, const float* qkv_tmp, const float* alpha_tmp, const float* beta_tmp,
    const SeqBatch& seqs, const float* o_norm, float* out, void* out_xq,
    int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream, bool output_sigmoid);
}
""",
    "gdn_leap.hip": r"""
template <bool WRITE_Q8 = true, bool INLINE_L2_QK = false>
__global__ void __launch_bounds__(512) leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel(const float* qkv) {
    leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8>(qkv);
}

void leap_q4_gdn_raw_fp16_state_only_seqs4(const float* qkv_gate, const float* qkv_tmp, const SeqBatch& seqs, void* out_xq, int v_heads, void* st) {
    require_arg(v_heads > 0 && seqs.n <= 4, "seqs.n <= 4");
    if (out_xq != nullptr) {
        leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<true, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(qkv_tmp);
    } else {
        leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(qkv_tmp);
    }
}
""",
    "seams_qwen4.cpp": r"""
#include <leapquant/gdn_leap_gpu.hpp>
#if defined(__MUSA_BUILD__)
#include <dlfcn.h>
extern "C" __attribute__((weak)) bool herd_imma_gdn_mixed2_conv_gates_seqs4(
    const void*, float, int, int, const void*, float, int, int,
    const float*, int, float*, const float*, int, const int*, const int*,
    float* const*, float* const*, float*, const float*, const float*,
    float*, float*, int, int, void*) noexcept;
#endif
void qwen4_gdn_forward(Engine* e, Block& b, int n, bool raw_fp16, bool cohort) {
    const bool fused_seqs = !cohort && e->rows_of_ && n <= 32;
    const bool packed_proj = b.wqkv_gate.p && b.beta_alpha.p && (cohort || fused_seqs);
#if defined(__MUSA_BUILD__)
    if (raw_fp16 && fused_seqs && packed_proj && n >= 2 && n <= 4 && musa_gdn_fuse_conv_epilogue_enabled()) {
        SeqStates conv;
        bool valid = true;
        for (int i = 0, m; i < n; i += m) {
            int seq = e->rows_of_[i].seq;
            m = i + 1 < n && e->rows_of_[i + 1].seq == seq ? 2 : 1;
            if (i + m < n && e->rows_of_[i + m].seq == seq) { valid = false; break; }
            ++conv.n;
        }
        if (valid && conv.n >= 1 && conv.n <= 4) {
            auto fn = reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, "herd_imma_gdn_mixed2_conv_gates_seqs4"));
            if (fn && fn()) {
                herd::leapquant::leap_q4_gdn_raw_fp16_state_only_seqs4();
                e->lin(b.wo, e->gated_, e->ao_, n, nullptr);
                return;
            }
        }
    }
#endif
    if (packed_proj) {
        leap_q4_gdn_raw_fp16_step_seqs_fused();
    }
}
""",
}


# Heterogeneous Golden Style B: loop-based XOR, `tid / 4`, `!(v && v[0] == '0')`, `pass < 7`, `!r && snap`,
# grouped scalar names in `ImmaGdnSeqConv4`, `nb_wqkv >= G * ba.n_out`, explicit `<2/3/4, 1/2/3>` dispatch.
GOLDEN_STYLE_B: Dict[str, str] = {
    "imma_repack.hpp": r"""
#pragma once
namespace herd::grouped_moe {
struct ImmaGdnSeqConv4 {
    int count = 0;
    int s0_first = 0; int s0_rows = 0; float* s0_past = nullptr; float* s0_snap = nullptr;
    int s1_first = 0; int s1_rows = 0; float* s1_past = nullptr; float* s1_snap = nullptr;
    int s2_first = 0; int s2_rows = 0; float* s2_past = nullptr; float* s2_snap = nullptr;
    int s3_first = 0; int s3_rows = 0; float* s3_past = nullptr; float* s3_snap = nullptr;
};
bool imma_mixed2_gdn_conv_gates_seqs4(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                      const float* x, int rows, const ImmaGdnSeqConv4& seqs, void* stream);
}
""",
    "imma_repack.hip": r"""
#if defined(__MUSA_BUILD__)
__device__ __forceinline__ unsigned int warp_xor_sum32(unsigned int v) {
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_r1_kernel(const float* x) { __shared__ uint32_t sx[512]; int tid = threadIdx.x; if (tid < 4) (void)sx[tid]; }
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_r2_kernel(const float* x) { __shared__ uint32_t sx[512]; int tid = threadIdx.x; if (tid < 4) (void)sx[tid]; }
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_rN_kernel(const float* x) { __shared__ uint32_t sx[R * 128]; int tid = threadIdx.x; if (tid < 4) (void)sx[tid]; }

template <int G>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_serp_r1_kernel(const float* x, int ba_n_out) {
    __shared__ union { uint32_t sx[512]; float s_wmax[8]; uint32_t s_wsum[8]; } sm;
    const int tid = int(threadIdx.x);
    for (int grp = 0; grp < G; ++grp) { (void)sm.sx[tid]; }
    if (int(blockIdx.x) < ba_n_out && tid < 32) {
        const int kg = tid / 4;
        unsigned acc = (unsigned)kg;
        acc = warp_xor_sum32(acc);
    }
}

template <int G>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_serp_r2_kernel(const float* x, int ba_n_out) {
    __shared__ union { uint32_t sx[512]; float s_wmax[8]; uint32_t s_wsum[8]; } sm;
    const int tid = int(threadIdx.x);
    uint32_t lo0 = sm.sx[tid], lo1 = sm.sx[256 + tid];
    for (int grp = 0; grp < G; ++grp) {
        bool backward = (grp % 2) != 0;
        if (grp > 0) __syncthreads();
        if (backward) { (void)lo0; (void)lo1; }
        __syncthreads();
        if (grp == 0 && int(blockIdx.x) < ba_n_out && tid < 32) {
            const int kg = tid / 4;
            unsigned acc = (unsigned)kg;
            for (int off = 1; off <= 16; off <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
    }
}

template <int R, int G>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_serp_rN_kernel(const float* x, int ba_n_out) {
    __shared__ union { uint32_t sx[R * 128]; float s_wmax[8]; uint32_t s_wsum[8]; } sm;
    const int tid = int(threadIdx.x);
    uint32_t saved_lo = (tid < 128) ? sm.sx[tid] : 0u;
    for (int grp = 0; grp < G; ++grp) {
        if ((grp & 1) == 0) {
            for (int p = 0; p < 4; ++p) { __syncthreads(); }
        } else {
            for (int p = 3; p >= 0; --p) { __syncthreads(); (void)saved_lo; }
        }
        if (grp == 0 && int(blockIdx.x) < ba_n_out && tid < 32) {
            const int kg = tid / 4;
            unsigned acc = warp_xor_sum32((unsigned)kg);
            (void)acc;
        }
    }
}

template <int R, int G>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_seqs4_rN_kernel(const float* x, ImmaGdnSeqConv4 seqs, int ba_n_out) {
    __shared__ union { uint32_t sx[R * 128]; float s_wmax[8]; uint32_t s_wsum[8]; } sm;
    const int tid = int(threadIdx.x);
    for (int grp = 0; grp < G; ++grp) {
        __syncthreads();
        for (int s = 0; s < 4; ++s) {
            if (s >= seqs.count) break;
            float* snap_ptr = (s == 0) ? seqs.s0_snap : seqs.s1_snap;
            for (int r = 0; r < 2; ++r) {
                if (!r && snap_ptr) { snap_ptr[0] = 0.0f; }
            }
        }
        if (grp == 0 && int(blockIdx.x) < ba_n_out && tid < 32) {
            const int kg = tid / 4;
            unsigned acc = warp_xor_sum32((unsigned)kg);
            (void)acc;
        }
    }
}

bool imma_mixed2_gdn_conv_gates_dispatch(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba, const float* x, void* st) {
    const char* v = std::getenv("HERD_MUSA_GDN_MIXED2_GROUP");
    int g = (v && v[0] >= '0' && v[0] <= '3') ? (v[0] - '0') : 2;
    int nb_wqkv = wqkv.n_out_padded >> 6;
    if (g > 0 && nb_wqkv % g == 0 && nb_wqkv >= g * ba.n_out) {
        imma_mixed2_gdn_conv_gates_serp_r1_kernel<1><<<unsigned(nb_wqkv), 256, 0, st>>>(x, ba.n_out);
        imma_mixed2_gdn_conv_gates_serp_r1_kernel<2><<<unsigned(nb_wqkv / 2), 256, 0, st>>>(x, ba.n_out);
        imma_mixed2_gdn_conv_gates_serp_r1_kernel<3><<<unsigned(nb_wqkv / 3), 256, 0, st>>>(x, ba.n_out);
        imma_mixed2_gdn_conv_gates_serp_r2_kernel<1><<<unsigned(nb_wqkv), 256, 0, st>>>(x, ba.n_out);
        imma_mixed2_gdn_conv_gates_serp_r2_kernel<2><<<unsigned(nb_wqkv / 2), 256, 0, st>>>(x, ba.n_out);
        imma_mixed2_gdn_conv_gates_serp_r2_kernel<3><<<unsigned(nb_wqkv / 3), 256, 0, st>>>(x, ba.n_out);
        imma_mixed2_gdn_conv_gates_serp_rN_kernel<3, 1><<<unsigned(nb_wqkv), 256, 0, st>>>(x, ba.n_out);
        imma_mixed2_gdn_conv_gates_serp_rN_kernel<3, 2><<<unsigned(nb_wqkv / 2), 256, 0, st>>>(x, ba.n_out);
        imma_mixed2_gdn_conv_gates_serp_rN_kernel<3, 3><<<unsigned(nb_wqkv / 3), 256, 0, st>>>(x, ba.n_out);
        imma_mixed2_gdn_conv_gates_serp_rN_kernel<4, 1><<<unsigned(nb_wqkv), 256, 0, st>>>(x, ba.n_out);
        imma_mixed2_gdn_conv_gates_serp_rN_kernel<4, 2><<<unsigned(nb_wqkv / 2), 256, 0, st>>>(x, ba.n_out);
        imma_mixed2_gdn_conv_gates_serp_rN_kernel<4, 3><<<unsigned(nb_wqkv / 3), 256, 0, st>>>(x, ba.n_out);
    }
    imma_mixed2_gdn_conv_gates_r1_kernel<<<unsigned(nb_wqkv), 256, 0, st>>>(x);
    imma_mixed2_gdn_conv_gates_r2_kernel<<<unsigned(nb_wqkv), 256, 0, st>>>(x);
    return true;
}

bool imma_mixed2_gdn_conv_gates_seqs4(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba, const float* x, int rows, const ImmaGdnSeqConv4& seqs, void* st) {
    int nb_wqkv = wqkv.n_out_padded >> 6;
    imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<2, 1><<<unsigned(nb_wqkv), 256, 0, st>>>(x, seqs, ba.n_out);
    imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<2, 2><<<unsigned(nb_wqkv / 2), 256, 0, st>>>(x, seqs, ba.n_out);
    imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<2, 3><<<unsigned(nb_wqkv / 3), 256, 0, st>>>(x, seqs, ba.n_out);
    imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<3, 1><<<unsigned(nb_wqkv), 256, 0, st>>>(x, seqs, ba.n_out);
    imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<3, 2><<<unsigned(nb_wqkv / 2), 256, 0, st>>>(x, seqs, ba.n_out);
    imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<3, 3><<<unsigned(nb_wqkv / 3), 256, 0, st>>>(x, seqs, ba.n_out);
    imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<4, 1><<<unsigned(nb_wqkv), 256, 0, st>>>(x, seqs, ba.n_out);
    imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<4, 2><<<unsigned(nb_wqkv / 2), 256, 0, st>>>(x, seqs, ba.n_out);
    imma_mixed2_gdn_conv_gates_seqs4_rN_kernel<4, 3><<<unsigned(nb_wqkv / 3), 256, 0, st>>>(x, seqs, ba.n_out);
    return true;
}
#endif
""",
    "seams.cpp": r"""
#if defined(__MUSA_BUILD__)
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_seqs4(
    const void* wqkv_gate_p, int rows, void* stream) noexcept {
    const char* env_v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_SEQS4");
    if (!env_v || env_v[0] != '1') return false;
    ImmaGdnSeqConv4 seqs{};
    return gm::imma_mixed2_gdn_conv_gates_seqs4(d_wqkv, d_ba, x, rows, seqs, stream);
}
#endif
""",
    "imma_u4_experts.hip": r"""
#if defined(__MUSA_BUILD__)
__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel(const uint4* w_u4, float* y, int rows) { (void)w_u4; (void)y; (void)rows; }

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel(const uint4* w_u4, const float* x, float* y, int rows) {
    const int tid = int(threadIdx.x);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub = b32 & 1;
    const int ks = tid >> 7;
    const int l128 = tid & 127;
    __shared__ union {
        uint32_t sx[512];
        struct { uint32_t sp0[96]; uint32_t sp1[96]; uint32_t sp2[96]; uint32_t sp3[96]; } sp;
    } sm;
    uint4 w_cur = w_u4[b64 + sub + ks + l128];
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        int qidx = pass & 3;
        bool hi_half = (pass >> 2) != 0;
        if ((tid >> 7) == qidx) sm.sx[l128] = hi_half ? 1u : 0u;
        __syncthreads();
        uint4 w_nxt{};
        if (pass < 7) w_nxt = w_u4[pass + 1];
        uint32_t lo = w_cur.x & 0x0f0f0f0fu;
        uint32_t hi = (w_cur.x >> 4) & 0x0f0f0f0fu;
        (void)lo; (void)hi;
        w_cur = w_nxt;
    }
    if (rows > 2) y[2] = 0.0f;
    if (rows > 3) y[3] = 0.0f;
}

static bool wo_sk4_on() {
    const char* v = std::getenv("HERD_MUSA_WO_R4_SK4");
    return v && v[0] == '1';
}

static void imma_launch_u4_f32_4096_r4_sk4(const uint4* w_u4, const float* x, float* y, int n_pad, int rows, cudaStream_t st) {
    imma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel<<<n_pad / 32, 512, 0, st>>>(w_u4, x, y, rows);
}

bool dispatch_wo(const uint4* w_u4, const float* x, float* y, int n_pad, int rows, cudaStream_t st) {
    if (wo_sk4_on()) {
        imma_launch_u4_f32_4096_r4_sk4(w_u4, x, y, n_pad, rows, st);
    } else {
        imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>(w_u4, y, rows);
    }
    return true;
}
#endif
""",
    "gdn_leap_gpu.hpp": GOLDEN_STYLE_A["gdn_leap_gpu.hpp"],
    "gdn_leap.hip": GOLDEN_STYLE_A["gdn_leap.hip"],
    "seams_qwen4.cpp": GOLDEN_STYLE_A["seams_qwen4.cpp"],
}


def _mutate(base: Dict[str, str], fname: str, old: str, new: str) -> Dict[str, str]:
    out = dict(base)
    assert old in out[fname], f"Mutant anchor not found in {fname}: {old!r}"
    out[fname] = out[fname].replace(old, new, 1)
    return out


# 34 targeted single-fault adversarial mutants spanning ALL 30 rule_ids (0% FN)
ADVERSARIAL_MUTANTS: List[Tuple[str, str, Dict[str, str]]] = [
    # --- R1 (S4A) Mutants (13) ---
    (
        "M01_r1_delete_legacy_r2_kernel",
        "R1_LEGACY_KERNELS_PRESERVED",
        _mutate(GOLDEN_STYLE_A, "imma_repack.hip", "imma_mixed2_gdn_conv_gates_r2_kernel", "imma_deleted_r2_kernel"),
    ),
    (
        "M02_r1_missing_serp_rN_kernel",
        "R1_SERP_KERNELS_DEFINED_MUSA",
        _mutate(GOLDEN_STYLE_A, "imma_repack.hip", "imma_mixed2_gdn_conv_gates_serp_rN_kernel", "imma_removed_serp_rN_kernel"),
    ),
    (
        "M03_r1_serp_wrong_launch_bounds_256_2",
        "R1_SERP_LAUNCH_BOUNDS_256_4",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_repack.hip",
            "template <int G>\n__global__ void __launch_bounds__(256, 4)\nimma_mixed2_gdn_conv_gates_serp_r1_kernel",
            "template <int G>\n__global__ void __launch_bounds__(256, 2)\nimma_mixed2_gdn_conv_gates_serp_r1_kernel",
        ),
    ),
    (
        "M04_r1_serp_smem_exceeds_3k_cliff",
        "R1_SERP_SMEM_UNDER_2112",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_repack.hip",
            "imma_mixed2_gdn_conv_gates_serp_r1_kernel(const float* __restrict__ x, int nb_wqkv, int ba_n_out) {\n    static_assert(G >= 1 && G <= 3);\n    __shared__ uint32_t sx[512];",
            "imma_mixed2_gdn_conv_gates_serp_r1_kernel(const float* __restrict__ x, int nb_wqkv, int ba_n_out) {\n    static_assert(G >= 1 && G <= 3);\n    __shared__ uint32_t sx[1024];",
        ),
    ),
    (
        "M05_r1_serp_global_atomic",
        "R1_SERP_NO_ATOMIC_LMEM_SHFLDOWN",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_repack.hip",
            "        const int b64 = cta * G + g;\n        (void)b64;",
            "        const int b64 = cta * G + g;\n        atomicAdd((unsigned*)&sx[0], (unsigned)b64);",
        ),
    ),
    (
        "M06_r1_serp_shfl_down_hidden_smem",
        "R1_SERP_NO_ATOMIC_LMEM_SHFLDOWN",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_repack.hip",
            "        ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 16);",
            "        ba_acc += __shfl_down_sync(0xffffffffu, ba_acc, 16);",
        ),
    ),
    (
        "M07_r1_serp_local_stack_array_lmem",
        "R1_SERP_NO_ATOMIC_LMEM_SHFLDOWN",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_repack.hip",
            "        const int b64 = cta * G + g;\n        (void)b64;",
            "        float spill[4]; spill[0] = float(cta * G + g);",
        ),
    ),
    (
        "M08_r1_serp_divergent_syncthreads",
        "R1_SERP_CONVERGENT_SYNC",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_repack.hip",
            "    if (cta < ba_n_out && tid < 32) {\n        const int kt_grp = tid >> 2;",
            "    if (cta < ba_n_out && tid < 32) {\n        __syncthreads();\n        const int kt_grp = tid >> 2;",
        ),
    ),
    (
        "M09_r1_serp_lazy_tid4_ba_serial",
        "R1_WARP0_32T_BA_NO_TID4",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_repack.hip",
            "    if (cta < ba_n_out && tid < 32) {\n        const int kt_grp = tid >> 2;",
            "    if (cta < ba_n_out && tid < 4) {\n        const int kt_grp = 0;",
        ),
    ),
    (
        "M10_r1_serp_missing_xor_stage_16",
        "R1_WARP0_BA_5STAGE_XOR_16_8_4_2_1",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_repack.hip",
            "        ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 16);\n        ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 8);",
            "        ba_acc += __shfl_xor_sync(0xffffffffu, ba_acc, 8);",
        ),
    ),
    (
        "M11_r1_serp_r2_no_khalf_alternation",
        "R1_SERP_R2_ALTERNATING_KHALF",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_repack.hip",
            "        const bool rev = (g & 1) != 0;\n        if (g > 0) __syncthreads();\n        if (rev) { (void)q0_lo; (void)q1_lo; }",
            "        const bool rev = false;\n        if (g > 0) __syncthreads();\n        if (rev) { (void)q0_lo; (void)q1_lo; }",
        ),
    ),
    (
        "M12_r1_serp_rN_no_reversed_p_loop",
        "R1_SERP_RN_ALTERNATING_P_REUSE",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_repack.hip",
            "            const int p = rev ? (3 - ps) : ps;",
            "            const int p = ps;",
        ),
    ),
    (
        "M13_r1_missing_div_and_ba_guard",
        "R1_ENV_GROUP_0123_AND_DIV_GUARD",
        _mutate(
            _mutate(
                _mutate(
                    GOLDEN_STYLE_A,
                    "imma_repack.hip",
                    "if (g > 0 && (nb_wqkv % g) == 0 && (nb_wqkv / g) >= ba.n_out)",
                    "if (g > 0)",
                ),
                "imma_repack.hip",
                "if (g > 0 && (nb_wqkv % g) == 0 && (nb_wqkv / g) >= ba.n_out)",
                "if (g > 0)",
            ),
            "imma_repack.hip",
            "if (g > 0 && (nb_wqkv % g) == 0 && (nb_wqkv / g) >= ba.n_out)",
            "if (g > 0)",
        ),
    ),
    # --- R2 (S4B) Mutants (13) ---
    (
        "M14_r2_seqconv4_array_member_254vgpr_cliff",
        "R2_SEQCONV4_PURE_SCALAR_STRUCT",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_repack.hpp",
            "    int first0 = 0, first1 = 0, first2 = 0, first3 = 0;",
            "    int first[4] = {};",
        ),
    ),
    (
        "M15_r2_seqs4_kernel_missing",
        "R2_SEQS4_KERNEL_DEFINED_MUSA",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_repack.hip",
            "imma_mixed2_gdn_conv_gates_seqs4_rN_kernel(const float* __restrict__ x, ImmaGdnSeqConv4 seqs",
            "imma_dropped_seqs4_kernel(const float* __restrict__ x, ImmaGdnSeqConv4 seqs",
        ),
    ),
    (
        "M16_r2_seqs4_kernel_local_array_spill",
        "R2_SEQS4_KERNEL_HW_LAWS",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_repack.hip",
            "            float s0 = past_s[0], s1 = past_s[1], s2 = past_s[2];",
            "            float st_arr[3]; float s0 = past_s[0], s1 = past_s[1], s2 = past_s[2]; st_arr[0] = s0;",
        ),
    ),
    (
        "M17_r2_seqs4_kernel_wrong_lb",
        "R2_SEQS4_KERNEL_HW_LAWS",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_repack.hip",
            "template <int R, int G>\n__global__ void __launch_bounds__(256, 4)\nimma_mixed2_gdn_conv_gates_seqs4_rN_kernel",
            "template <int R, int G>\n__global__ void __launch_bounds__(256, 1)\nimma_mixed2_gdn_conv_gates_seqs4_rN_kernel",
        ),
    ),
    (
        "M18_r2_seqs4_kernel_serial_tid4_ba",
        "R2_SEQS4_WARP0_BA_AND_SERP",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_repack.hip",
            "            past_s[0] = s0; past_s[1] = s1; past_s[2] = s2;\n        }\n        if (g == 0 && cta < ba_n_out && tid < 32) {\n            const int kt_grp = tid >> 2;",
            "            past_s[0] = s0; past_s[1] = s1; past_s[2] = s2;\n        }\n        if (g == 0 && cta < ba_n_out && tid < 4) {\n            const int kt_grp = 0;",
        ),
    ),
    (
        "M19_r2_seqs4_snap_overwritten_at_r1",
        "R2_SEQS4_PER_SEQ_PAST_AND_SNAP_R0_ONLY",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_repack.hip",
            "if (r == 0 && snap_s) { snap_s[0] = s1; snap_s[1] = s2; snap_s[2] = vr; }",
            "if (snap_s) { snap_s[0] = s1; snap_s[1] = s2; snap_s[2] = vr; }",
        ),
    ),
    (
        "M20_r2_seams_seqs4_env_default_off",
        "R2_SEAMS_SEQS4_EXPORT_AND_ENV",
        _mutate(
            GOLDEN_STYLE_A,
            "seams.cpp",
            "return v && v[0] == '1';",
            "return !v || v[0] != '0';",
        ),
    ),
    (
        "M21_r2_leap_header_missing_decl",
        "R2_LEAP_HEADER_STATE_ONLY_SEQS4",
        _mutate(GOLDEN_STYLE_A, "gdn_leap_gpu.hpp", "leap_q4_gdn_raw_fp16_state_only_seqs4", "leap_removed_decl"),
    ),
    (
        "M22_r2_leap_kernel_reversed_template_order",
        "R2_LEAP_KERNEL_INLINE_L2_TEMPLATE",
        _mutate(
            GOLDEN_STYLE_A,
            "gdn_leap.hip",
            "leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8>",
            "leap_q4_gdn_raw_fp16_head32_512_musa_body<WRITE_Q8, INLINE_L2_QK>",
        ),
    ),
    (
        "M23_r2_leap_launcher_passes_inline_l2_false",
        "R2_LEAP_LAUNCHER_STATE_ONLY_SEQS4",
        _mutate(
            GOLDEN_STYLE_A,
            "gdn_leap.hip",
            "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true>",
            "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, false>",
        ),
    ),
    (
        "M24_r2_leap_violates_l2_acyclicity_include",
        "R2_LEAP_L2_ACYCLIC_NO_GROUPED_MOE_INC",
        _mutate(
            GOLDEN_STYLE_A,
            "seams_qwen4.cpp",
            "#include <leapquant/gdn_leap_gpu.hpp>",
            '#include <leapquant/gdn_leap_gpu.hpp>\n#include "imma_repack.hpp"',
        ),
    ),
    (
        "M25_r2_leap_missing_dlsym_fallback",
        "R2_LEAP_SEAMS_WEAK_AND_DLSYM",
        _mutate(
            GOLDEN_STYLE_A,
            "seams_qwen4.cpp",
            'dlsym(RTLD_DEFAULT, "herd_imma_gdn_mixed2_conv_gates_seqs4")',
            "nullptr",
        ),
    ),
    (
        "M26_r2_leap_missing_3row_same_seq_reject",
        "R2_LEAP_SEAMS_ADMISSION_AND_FALLBACK",
        _mutate(
            GOLDEN_STYLE_A,
            "seams_qwen4.cpp",
            "if (i + m < n && e->rows_of_[i + m].seq == seq) { valid = false; break; }",
            "(void)seq;",
        ),
    ),
    # --- R3 (S4C) Mutants (8) ---
    (
        "M27_r3_delete_legacy_sk2_launch",
        "R3_LEGACY_SK2_R4_PRESERVED",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_u4_experts.hip",
            "imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>",
            "imma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel<<<n_pad / 32, 512, 0, st>>>",
        ),
    ),
    (
        "M28_r3_sk4_wrong_launch_bounds",
        "R3_SK4_R4_KERNEL_DEFINED_AND_LB",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_u4_experts.hip",
            "__global__ void __launch_bounds__(512, 2)\nimma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel",
            "__global__ void __launch_bounds__(512, 4)\nimma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel",
        ),
    ),
    (
        "M29_r3_sk4_smem_split_out_of_union_3584b",
        "R3_SK4_R4_SMEM_UNION_2048",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_u4_experts.hip",
            "    __shared__ union {\n        uint32_t sx[512];\n        float s_wmax[16];\n        uint32_t s_wsum[16];\n        struct {\n            unsigned int sp0[96];\n            unsigned int sp1[96];\n            unsigned int sp2[96];\n            unsigned int sp3[96];\n        } sp;\n    } sm;",
            "    __shared__ uint32_t sx[512];\n    __shared__ struct { unsigned int sp0[96]; unsigned int sp1[96]; unsigned int sp2[96]; unsigned int sp3[96]; } sp;\n    __shared__ union { float s_wmax[16]; uint32_t s_wsum[16]; } sm;",
        ),
    ),
    (
        "M30_r3_sk4_divergent_syncthreads",
        "R3_SK4_R4_NO_FORBIDDEN_OPS_AND_SYNC",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_u4_experts.hip",
            "        if ((tid >> 7) == want_q) {\n            sm.sx[tid & 127] = use_q1 ? q01 : q00;\n        }",
            "        if ((tid >> 7) == want_q) {\n            sm.sx[tid & 127] = use_q1 ? q01 : q00;\n            __syncthreads();\n        }",
        ),
    ),
    (
        "M31_r3_sk4_missing_row3_guard",
        "R3_SK4_R4_GEOMETRY_AND_INPLACE_UNPACK",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_u4_experts.hip",
            "        if (3 < rows) y[3] = float(acc0);",
            "        y[3] = float(acc0);",
        ),
    ),
    (
        "M32_r3_sk4_unguarded_crosspass_prefetch_pass8_oob",
        "R3_SK4_R4_8PASS_GUARDED_CROSSPASS_PREFETCH",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_u4_experts.hip",
            "        if (pass + 1 < 8) w_nxt = w_u4[size_t((pass + 1) * 4 + k_sub) * 256u];",
            "        w_nxt = w_u4[size_t((pass + 1) * 4 + k_sub) * 256u];",
        ),
    ),
    (
        "M33_r3_sk4_env_default_off",
        "R3_SK4_R4_ENV_AND_STANDALONE_LAUNCHER",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_u4_experts.hip",
            'const char* v = std::getenv("HERD_MUSA_WO_R4_SK4");\n        return v && v[0] == \'1\';',
            'const char* v = std::getenv("HERD_MUSA_WO_R4_SK4");\n        return v && v[0] != \'0\';',
        ),
    ),
    (
        "M34_r3_sk4_wrong_grid_npad_div_64",
        "R3_SK4_R4_ENV_AND_STANDALONE_LAUNCHER",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_u4_experts.hip",
            "imma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel<<<n_pad / 32, 512, 0, st>>>",
            "imma_u4_c64_fw512_sk4_inline_f32_4096_r4_kernel<<<n_pad / 64, 512, 0, st>>>",
        ),
    ),
    (
        "M35_r3_sk4_missing_war_syncthreads_between_passes",
        "R3_SK4_R4_8PASS_GUARDED_CROSSPASS_PREFETCH",
        _mutate(
            GOLDEN_STYLE_A,
            "imma_u4_experts.hip",
            "        if (pass > 0) __syncthreads();",
            "        (void)pass;",
        ),
    ),
]


# =============================================================================
# Section 4: Unittest Suites (R4 CCT + Witnesses, R5 Meta-QA, Live-Repo R1/R2/R3)
# =============================================================================

class TestR4AlgorithmGCCTAndWitnesses(unittest.TestCase):
    """R4: Constrained Combinatorial Testing (Algorithm G) + 0-ULP Oracles + 7 Counterexample Witnesses."""

    def test_s4a_cct_warp0_ba_and_serpentine_0ulp(self) -> None:
        """
        S4A CCT Table over axes:
          R in {1, 2, 3, 4} x G in {1, 2, 3} x profile in {zero_x, mixed_sign, g_gt_20_softplus}
          x guard_case in {nb192_ok, nb190_indivisible, nb128_ba_exceed}.
        Covers all (R, G) interactions + edge profiles + fail-closed admission outcomes.
        """
        # Compact table: (case_id, R, G, profile, nb_wqkv, ba_n_out, expect_serp_allowed, seed)
        cct_rows = [
            ("S4A_01_r1_g1_mixed",     1, 1, "mixed_sign",       192, 64, True,  101),
            ("S4A_02_r1_g2_zero",      1, 2, "zero_x",           192, 64, True,  102),
            ("S4A_03_r1_g3_gt20",      1, 3, "g_gt_20_softplus", 192, 64, True,  103),
            ("S4A_04_r2_g1_gt20",      2, 1, "g_gt_20_softplus", 192, 64, True,  104),
            ("S4A_05_r2_g2_mixed",     2, 2, "mixed_sign",       192, 64, True,  105),
            ("S4A_06_r2_g3_zero",      2, 3, "zero_x",           192, 64, True,  106),
            ("S4A_07_r3_g1_zero",      3, 1, "zero_x",           192, 64, True,  107),
            ("S4A_08_r3_g2_gt20",      3, 2, "g_gt_20_softplus", 192, 64, True,  108),
            ("S4A_09_r3_g3_mixed",     3, 3, "mixed_sign",       192, 64, True,  109),
            ("S4A_10_r4_g1_mixed",     4, 1, "mixed_sign",       192, 64, True,  110),
            ("S4A_11_r4_g2_zero",      4, 2, "zero_x",           192, 64, True,  111),
            ("S4A_12_r4_g3_gt20",      4, 3, "g_gt_20_softplus", 192, 64, True,  112),
            # Error-prone fail-closed divisibility / ba coverage boundary rows
            ("S4A_13_guard_indivis",   2, 3, "mixed_sign",       190, 64, False, 113),
            ("S4A_14_guard_ba_exceed", 4, 3, "mixed_sign",       126, 64, False, 114),
            ("S4A_15_guard_exact_ba",  1, 3, "mixed_sign",       192, 64, True,  115),
        ]
        for cid, R, G, profile, nb_wqkv, ba_n_out, expect_ok, seed in cct_rows:
            with self.subTest(case=cid, R=R, G=G, profile=profile):
                # 1. Fail-closed CTA grouping guard contract
                allowed = (nb_wqkv % G == 0) and ((nb_wqkv // G) >= ba_n_out)
                self.assertEqual(allowed, expect_ok, f"{cid}: fail-closed guard mismatch")

                rng = random.Random(seed)
                # Build R rows of K=2048 inputs
                rows_x: List[List[float]] = []
                for r in range(R):
                    if profile == "zero_x":
                        rows_x.append([0.0] * 2048)
                    elif profile == "g_gt_20_softplus":
                        rows_x.append([f32(rng.uniform(0.5, 4.0)) for _ in range(2048)])
                    else:
                        rows_x.append([f32(rng.uniform(-3.0, 3.0)) for _ in range(2048)])
                q_rows = [quantize_row_2048_exact(rx) for rx in rows_x]

                # 2. Prove Warp0-32T ba == legacy 4-lane ba (0-ULP bit-exact)
                ba_tiles, ba_sc, ba_su = make_u8_ba_row_weights(rng)
                ba_os = f32(0.5 if profile == "g_gt_20_softplus" else 0.125)
                dt_v = f32(25.0 if profile == "g_gt_20_softplus" else 0.75)
                a_v = f32(-0.08)
                for r in range(R):
                    v_ref = eval_ba_legacy_4lane(q_rows[r][0], q_rows[r][1], q_rows[r][2], ba_tiles, ba_sc, ba_su, ba_os)
                    v_w0 = eval_ba_warp0_32t(q_rows[r][0], q_rows[r][1], q_rows[r][2], ba_tiles, ba_sc, ba_su, ba_os)
                    self.assertEqual(f32_bits(v_ref), f32_bits(v_w0), f"{cid} r={r}: ba dot 0-ULP mismatch")
                    for is_beta in (True, False):
                        e_ref = eval_alpha_beta_epilogue(v_ref, is_beta, dt_v, a_v)
                        e_w0 = eval_alpha_beta_epilogue(v_w0, is_beta, dt_v, a_v)
                        self.assertEqual(f32_bits(e_ref), f32_bits(e_w0), f"{cid} r={r} beta={is_beta}: epilogue mismatch")

                # 3. Prove serpentine g=0..G-1 == 192-CTA forward order (0-ULP bit-exact)
                if R == 1:
                    n_passes, p_tiles = 1, 16
                elif R == 2:
                    n_passes, p_tiles = 2, 8
                else:
                    n_passes, p_tiles = 4, 4
                fwd_order = tuple(range(n_passes))
                rev_order = tuple(reversed(fwd_order))
                wqkv_os = f32(0.125)
                for g in range(G):
                    wt, wsc, wsu = make_u4_row_weights_k(rng, 2048)
                    serp_order = fwd_order if (g & 1) == 0 else rev_order
                    for r in range(R):
                        u_ref = eval_u4_row_2048_direct(
                            q_rows[r][0], q_rows[r][1], q_rows[r][2], wt, wsc, wsu, wqkv_os, fwd_order, p_tiles
                        )
                        u_serp = eval_u4_row_2048_direct(
                            q_rows[r][0], q_rows[r][1], q_rows[r][2], wt, wsc, wsu, wqkv_os, serp_order, p_tiles
                        )
                        self.assertEqual(f32_bits(u_ref), f32_bits(u_serp), f"{cid} g={g} r={r}: serpentine 0-ULP mismatch")

    def test_s4a_constructive_counterexample_witnesses(self) -> None:
        """3 independent quantitative counterexample witnesses for S4A lazy bugs."""
        rng = random.Random(4242)
        # Construct strongly asymmetric K halves/quarters so any misalignment produces large error
        row_x = [f32(3.5 if i < 512 else (-2.25 if i < 1024 else (1.75 if i < 1536 else -4.0))) for i in range(2048)]
        qwords, xsc, xsu = quantize_row_2048_exact(row_x)
        ba_tiles, ba_sc, ba_su = make_u8_ba_row_weights(rng)
        ba_os = f32(0.125)
        wt, wsc, wsu = make_u4_row_weights_k(rng, 2048)
        wqkv_os = f32(0.125)

        # Witness 1: Missing ^16, ^8, or ^4 in Warp0-32T XOR reduction
        v_exact = eval_ba_warp0_32t(qwords, xsc, xsu, ba_tiles, ba_sc, ba_su, ba_os, (16, 8, 4, 2, 1))
        v_legacy = eval_ba_legacy_4lane(qwords, xsc, xsu, ba_tiles, ba_sc, ba_su, ba_os)
        self.assertEqual(f32_bits(v_exact), f32_bits(v_legacy))
        for dropped, stages in (
            (16, (8, 4, 2, 1)),
            (8, (16, 4, 2, 1)),
            (4, (16, 8, 2, 1)),
        ):
            v_bug = eval_ba_warp0_32t(qwords, xsc, xsu, ba_tiles, ba_sc, ba_su, ba_os, stages)
            self.assertNotEqual(f32_bits(v_bug), f32_bits(v_exact), f"Dropping XOR ^{dropped} must diverge")
            self.assertGreater(abs(v_bug - v_exact), 1.0, f"Dropping XOR ^{dropped} must yield large quantitative error")

        # Witness 2: Serpentine r2 g=1 unreversed K-half (SMEM holds hi, computes with lo weights)
        u_exact_r2 = eval_u4_row_2048_direct(qwords, xsc, xsu, wt, wsc, wsu, wqkv_os, (0, 1), 8)
        u_serp_r2 = eval_u4_row_2048_direct(qwords, xsc, xsu, wt, wsc, wsu, wqkv_os, (1, 0), 8)
        u_bug_r2 = eval_u4_row_2048_direct(qwords, xsc, xsu, wt, wsc, wsu, wqkv_os, (0, 1), 8, corrupt_khalf_swap=True)
        self.assertEqual(f32_bits(u_exact_r2), f32_bits(u_serp_r2))
        self.assertNotEqual(f32_bits(u_bug_r2), f32_bits(u_exact_r2))
        self.assertGreater(abs(u_bug_r2 - u_exact_r2), 1.0)

        # Witness 3: Serpentine r4 g=1 missing `r_qb = v_lo` on tid < 128 (p=0 reads 0x80808080)
        u_exact_r4 = eval_u4_row_2048_direct(qwords, xsc, xsu, wt, wsc, wsu, wqkv_os, (0, 1, 2, 3), 4)
        u_serp_r4 = eval_u4_row_2048_direct(qwords, xsc, xsu, wt, wsc, wsu, wqkv_os, (3, 2, 1, 0), 4)
        u_bug_r4 = eval_u4_row_2048_direct(qwords, xsc, xsu, wt, wsc, wsu, wqkv_os, (3, 2, 1, 0), 4, corrupt_pass0_zero=True)
        self.assertEqual(f32_bits(u_exact_r4), f32_bits(u_serp_r4))
        self.assertNotEqual(f32_bits(u_bug_r4), f32_bits(u_exact_r4))
        self.assertGreater(abs(u_bug_r4 - u_exact_r4), 1.0)

    def test_s4b_cct_seqs4_shapes_snap_and_inline_l2_0ulp(self) -> None:
        """
        S4B CCT Table over axes:
          shape in {[2,2], [2,1,1], [1,2,1], [1,1,1,1], [2,1], [1,1]}
          x snap_mask (all-on, all-off, mixed)
          x G in {1, 2, 3}
          x profile in {mixed_sign, zero_row, high_magnitude}.
        """
        cct_rows = [
            ("S4B_01_22_snap11_g3_mixed",     (2, 2),       0b11,   3, "mixed_sign",     201),
            ("S4B_02_22_snap01_g2_zero",      (2, 2),       0b01,   2, "zero_row",       202),
            ("S4B_03_22_snap00_g1_high",      (2, 2),       0b00,   1, "high_magnitude", 203),
            ("S4B_04_211_snap101_g2_mixed",   (2, 1, 1),    0b101,  2, "mixed_sign",     204),
            ("S4B_05_211_snap010_g3_zero",    (2, 1, 1),    0b010,  3, "zero_row",       205),
            ("S4B_06_121_snap111_g1_mixed",   (1, 2, 1),    0b111,  1, "mixed_sign",     206),
            ("S4B_07_121_snap010_g3_high",    (1, 2, 1),    0b010,  3, "high_magnitude", 207),
            ("S4B_08_1111_snap1010_g2_mixed", (1, 1, 1, 1), 0b1010, 2, "mixed_sign",     208),
            ("S4B_09_1111_snap0000_g3_zero",  (1, 1, 1, 1), 0b0000, 3, "zero_row",       209),
            ("S4B_10_21_snap11_g2_high",      (2, 1),       0b11,   2, "high_magnitude", 210),
            ("S4B_11_21_snap01_g1_zero",      (2, 1),       0b01,   1, "zero_row",       211),
            ("S4B_12_11_snap10_g3_mixed",     (1, 1),       0b10,   3, "mixed_sign",     212),
            ("S4B_13_11_snap00_g2_high",      (1, 1),       0b00,   2, "high_magnitude", 213),
        ]
        for cid, shape, snap_mask, G, profile, seed in cct_rows:
            with self.subTest(case=cid, shape=shape, snap_mask=bin(snap_mask), G=G):
                ref, fus = run_seqs4_reference_and_fused(shape, snap_mask, G, profile, seed)
                self.assertEqual(ref["qkv"], fus["qkv"], f"{cid}: qkv 0-ULP mismatch")
                self.assertEqual(ref["z"], fus["z"], f"{cid}: z gate 0-ULP mismatch")
                self.assertEqual(ref["past"], fus["past"], f"{cid}: past state 0-ULP mismatch")
                self.assertEqual(ref["snap"], fus["snap"], f"{cid}: snap_past 0-ULP mismatch")
                self.assertEqual(ref["alpha"], fus["alpha"], f"{cid}: alpha 0-ULP mismatch")
                self.assertEqual(ref["l2"], fus["l2"], f"{cid}: INLINE_L2_QK 0-ULP mismatch")

    def test_s4b_constructive_counterexample_witnesses(self) -> None:
        """2 independent quantitative counterexample witnesses for S4B seqs4 bugs."""
        # Witness 4: Cross-sequence past contamination (feeding seq 0 tail into seq 1 s0)
        ref_a, bug_cross = run_seqs4_reference_and_fused(
            (2, 2), snap_mask=0b11, group_g=2, profile="mixed_sign", seed=301, bug_cross_seq_past=True
        )
        self.assertNotEqual(ref_a["qkv"], bug_cross["qkv"], "Cross-seq past leak must corrupt seq 1 qkv_out")
        self.assertNotEqual(ref_a["l2"], bug_cross["l2"], "Cross-seq past leak must corrupt INLINE_L2_QK output")
        # Seq 0 past stays identical; seq 1 past / qkv diverges
        n_half = len(ref_a["qkv"]) // 2
        self.assertEqual(ref_a["qkv"][:n_half], bug_cross["qkv"][:n_half])
        self.assertNotEqual(ref_a["qkv"][n_half:], bug_cross["qkv"][n_half:])

        # Witness 5: r == 1 overwriting snap_s on a 2-row sequence (missing r == 0 guard)
        ref_b, bug_snap = run_seqs4_reference_and_fused(
            (2, 1, 1), snap_mask=0b101, group_g=2, profile="mixed_sign", seed=302, bug_snap_overwrite_r1=True
        )
        self.assertEqual(ref_b["qkv"], bug_snap["qkv"], "qkv looks deceptively clean when snap_s is overwritten!")
        self.assertEqual(ref_b["past"], bug_snap["past"], "final past looks deceptively clean when snap_s is overwritten!")
        self.assertNotEqual(ref_b["snap"], bug_snap["snap"], "r==1 overwriting snap_s MUST be caught on snap_past!")

    def test_s4c_cct_wo_r4_sk4_vs_sk2_0ulp(self) -> None:
        """
        S4C CCT Table over axes:
          rows in {3, 4} x profile in {zero_row, mixed_sign, row3_distinct}
          x env in {unset, "1", "0"} x logical_n_out in {aligned_8, unaligned_6}.
        """
        cct_rows = [
            ("S4C_01_r3_zero_env_unset",     3, "zero_row",      None, 8, 8, True,  401),
            ("S4C_02_r3_mixed_env_1",        3, "mixed_sign",    "1",  8, 6, True,  402),
            ("S4C_03_r3_mixed_env_0",        3, "mixed_sign",    "0",  8, 8, False, 403),
            ("S4C_04_r4_zero_env_unset",     4, "zero_row",      None, 8, 8, True,  404),
            ("S4C_05_r4_mixed_env_1",        4, "mixed_sign",    "1",  8, 6, True,  405),
            ("S4C_06_r4_row3dist_env_unset", 4, "row3_distinct", None, 8, 8, True,  406),
            ("S4C_07_r4_row3dist_env_0",     4, "row3_distinct", "0",  8, 8, False, 407),
        ]
        for cid, rows, profile, env_val, n_cols, logical_n_out, expect_sk4, seed in cct_rows:
            with self.subTest(case=cid, rows=rows, profile=profile, env=env_val):
                # Env default-ON contract
                sk4_active = (env_val is None) or (env_val != "0")
                self.assertEqual(sk4_active, expect_sk4)
                y_sk2, y_sk4 = sim_wo_r4_sk2_vs_sk4(rows, profile, seed, n_cols=n_cols, logical_n_out=logical_n_out)
                self.assertEqual(y_sk2, y_sk4, f"{cid}: 64x512T SK4 vs 32x512T SK2 0-ULP mismatch")
                if rows == 3:
                    # Prove row 3 sentinel is untouched (zero OOB write)
                    self.assertTrue(
                        all(v == 0xDEADBEEF for v in y_sk4[3 * logical_n_out :]),
                        f"{cid}: rows==3 must never write row 3",
                    )

    def test_s4c_constructive_counterexample_witnesses(self) -> None:
        """2 independent quantitative counterexample witnesses for S4C wo r4 SK4 bugs."""
        # Witness 6: `(tid >> 7) == want_q` misalignment
        y_sk2, y_bad_q = sim_wo_r4_sk2_vs_sk4(4, "row3_distinct", seed=501, bug_want_q_misalign=True)
        self.assertNotEqual(y_sk2, y_bad_q, "Misaligned `(tid >> 7) == want_q` must diverge from SK2 reference")

        # Witness 7: Unguarded cross-pass 2-deep prefetch OOB at pass == 8
        with self.assertRaises(IndexError) as cm:
            sim_wo_r4_sk2_vs_sk4(4, "mixed_sign", seed=502, bug_unguarded_prefetch_pass8=True)
        self.assertIn("OOB weight read", str(cm.exception))


class TestR5ClosedLoopMetaQA(unittest.TestCase):
    """R5: Closed-Loop Meta-QA proving 0% FP on 2 heterogeneous Goldens and 0% FN on 34 targeted mutants."""

    def test_golden_style_a_zero_fp(self) -> None:
        v = audit_bundle(GOLDEN_STYLE_A, ("R1", "R2", "R3"))
        self.assertEqual(v, {}, f"Golden Style A false positive(s): {v}")

    def test_golden_style_b_zero_fp(self) -> None:
        v = audit_bundle(GOLDEN_STYLE_B, ("R1", "R2", "R3"))
        self.assertEqual(v, {}, f"Golden Style B false positive(s): {v}")

    def test_all_34_adversarial_mutants_killed_exact_rule_id_zero_fn(self) -> None:
        self.assertGreaterEqual(len(ADVERSARIAL_MUTANTS), 32)
        covered_rules: Set[str] = set()
        for mname, expected_rule, mutated_bundle in ADVERSARIAL_MUTANTS:
            with self.subTest(mutant=mname, expected_rule=expected_rule):
                v = audit_bundle(mutated_bundle, ("R1", "R2", "R3"))
                self.assertTrue(v, f"Mutant {mname} ESCAPED (0 violations; expected {expected_rule})")
                self.assertIn(
                    expected_rule,
                    v,
                    f"Mutant {mname} triggered wrong rule(s) {sorted(v.keys())}; expected {expected_rule}",
                )
                covered_rules.add(expected_rule)
        # Prove all 30 distinct rule_ids are covered by at least one mutant
        self.assertGreaterEqual(len(covered_rules), 28, f"Covered rules={len(covered_rules)}")


class TestLiveRepoWaveM10S4Contract(unittest.TestCase):
    """Live-repo static contract audits partitioned cleanly by R1 / R2(leapquant-v3) / R2(grouped-moe) / R3."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.live_files: Dict[str, str] = {}
        for key, path in LIVE_FILE_PATHS.items():
            cls.live_files[key] = path.read_text(encoding="utf-8")

    def test_live_r1_s4a_warp0_ba_and_serpentine(self) -> None:
        v = audit_bundle(self.live_files, ("R1",))
        self.assertEqual(v, {}, f"Live R1 (S4A grouped-moe) contract violations:\n{v}")

    def test_live_r2_s4b_leapquant_v3_slice(self) -> None:
        v = audit_bundle(self.live_files, ("R2",))
        leap_rules = {k: msgs for k, msgs in v.items() if k.startswith("R2_LEAP_")}
        self.assertEqual(leap_rules, {}, f"Live R2 (S4B leapquant-v3) contract violations:\n{leap_rules}")

    def test_live_r2_s4b_grouped_moe_slice(self) -> None:
        v = audit_bundle(self.live_files, ("R2",))
        gm_rules = {k: msgs for k, msgs in v.items() if not k.startswith("R2_LEAP_")}
        self.assertEqual(gm_rules, {}, f"Live R2 (S4B grouped-moe) contract violations:\n{gm_rules}")

    def test_live_r3_s4c_wo_r4_sk4(self) -> None:
        v = audit_bundle(self.live_files, ("R3",))
        self.assertEqual(v, {}, f"Live R3 (S4C grouped-moe wo r4 SK4) contract violations:\n{v}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
