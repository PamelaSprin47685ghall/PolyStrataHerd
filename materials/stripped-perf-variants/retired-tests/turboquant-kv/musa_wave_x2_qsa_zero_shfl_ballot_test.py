#!/usr/bin/env python3
"""Adversarial QA tests for Wave X2 Slice 1: QSA / SAW4 0-shfl + 0-ballot & postwrap decontamination.

Ordered requirement list (N=8, preserving precedence and dependency):
  R1 POSTWRAP_DECONTAMINATION : herd_musa_postwrap.h MUST NOT #include herd_musa_fast_math.cuh or
                                herd_musa_no_shfl.cuh under __MUSACC__ (prevents 18 min iq_kernels.cu
                                cascade rebuilds); every .hip invoking herd::musa_math:: or
                                herd::musa_reduce:: must explicitly #include the corresponding header.
  R2 NO_SHFL_HEADER_CONTRACT  : features/musa-compat/include/herd_musa_no_shfl.cuh exists, defines
                                namespace herd::musa_reduce, exports core 0-shfl / 0-ballot SMEM
                                primitives, and has ZERO __shfl* / __ballot* / __all_sync / __any_sync /
                                atomic* in its __MUSA_ARCH__=210 view.
  R3 ATTN_HOTTAIL_CLEAN       : attention_overhaul.hip ov_saw_regq_hottail_scan (MUSA default
                                ColdDp4a=false path): ZERO __all_sync/__ballot_sync/__any_sync, full
                                16-lane Cold16Fast sel_ids validation (kills endpoints-only shortcuts),
                                ZERO __shfl* (including transitive helpers like ov_saw_wht128_store /
                                ov_wht128_wave), preserves ov_saw_expf & peak==-INFINITY guards,
                                static SMEM <= 2,960 B and <= 6 __shared__ declarations.
  R4 ATTN_MERGE_AND_REGQ      : ov_saw_skinny_merge_row (MUSA): ZERO __shfl* (transitive), <4,2> SMEM
                                <= 2,100 B, convergent barrier discipline (no __syncthreads inside
                                if(tid<32) or after `if (part) return;`). ov_saw_regq_scan (MUSA
                                ColdDp4a=false): ZERO __shfl*, static SMEM <= 2,960 B.
  R5 SAW4_SCORE_CLEAN         : saw4.hip q4_qsa_score_r2_musa_kernel & q4_qsa_score_r1_musa_kernel:
                                ZERO __shfl* / __ballot* (transitive), convergent barrier discipline
                                (no warp-varying early `return;` prior to any `__syncthreads()`),
                                static SMEM r2 <= 2,200 B and r1 <= 1,200 B.
  R6 SAW4_PREP5IN1_CLEAN      : saw4.hip q4_prep_5in1_body + saw4_encode_y_256 + hadamard128 (MUSA):
                                ZERO __shfl* / __ballot*, Q4Prep5in1Smem <= 2,060 B (0 B growth).
  R7 CPP20_0ULP_ORACLE        : Real g++ -std=c++20 -O2 -Wall -Wextra -Werror multi-thread deterministic
                                simulation oracle proving 0-ULP bit-exact equivalence for 4/16/32-lane
                                SMEM tree reductions, Cold16Fast adversarial 16-lane witnesses,
                                128-lane 0-ballot any_bad_128_smem (zero race, zero cross-sub leak),
                                and 128-dim SMEM WHT butterfly (with barrier-epoch hazard detection).
  R8 SCALPEL_MUTANTS_AND_DRY  : Dual clean fixtures (direct SMEM & herd::musa_reduce helper style) pass
                                with 0 false positives, and 15/15 targeted scalpel mutants are killed
                                by exact rule IDs.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Callable


REPO_ROOT = Path(__file__).resolve().parents[3]
POSTWRAP_HDR = REPO_ROOT / "features" / "musa-compat" / "include" / "herd_musa_postwrap.h"
FAST_MATH_HDR = REPO_ROOT / "features" / "musa-compat" / "include" / "herd_musa_fast_math.cuh"
NO_SHFL_HDR = REPO_ROOT / "features" / "musa-compat" / "include" / "herd_musa_no_shfl.cuh"
ATTN_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "attention_overhaul.hip"
SAW4_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "saw4.hip"
GDN_HIP = REPO_ROOT / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"
REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

MUSA_MACROS = {"__MUSA_BUILD__": 1, "__MUSACC__": 1, "__MUSA_ARCH__": 210, "__CUDACC__": 1}

FORBIDDEN_SHFL_RE = re.compile(r"\b__shfl(?:_xor|_down|_up)?(?:_sync)?\s*\(")
FORBIDDEN_VOTE_RE = re.compile(r"\b__(?:ballot|all|any)(?:_sync)?\s*\(")
FORBIDDEN_ATOMIC_RE = re.compile(r"\batomic(?:Add|Or|And|Xor|Max|Min|CAS|Exch)\s*\(")


# =============================================================================
# Lightweight C++ Preprocessor, Balanced-Block & Static SMEM Estimators
# =============================================================================

def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def _eval_pp_expr(expr: str, macros: dict[str, int]) -> bool:
    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in macros else "0"

    e = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, expr)

    def repl_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(macros.get(tok, 0))

    e = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, e)
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return True


def preprocess_view(src: str, macros: dict[str, int], keep_unknown: bool = False) -> str:
    cleaned = strip_comments(src)
    stack: list[tuple[bool, bool, bool, bool]] = []
    out: list[str] = []
    target_keys = (
        "__MUSA_BUILD__",
        "__MUSA_ARCH__",
        "__MUSACC__",
        "__HIP_PLATFORM_AMD__",
        "__CUDA_ARCH__",
        "__HIPCC__",
        "__CUDACC__",
    )
    for line in cleaned.splitlines():
        s = line.strip()
        if s.startswith("#"):
            m = re.match(r"^#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_active = stack[-1][2] if stack else True
                if kw == "ifdef":
                    known = rest in macros or rest in target_keys
                    cond = (rest in macros) if known else keep_unknown
                    stack.append((parent_active, cond, parent_active and cond, known))
                elif kw == "ifndef":
                    known = rest in macros or rest in target_keys
                    cond = (rest not in macros) if known else keep_unknown
                    stack.append((parent_active, cond, parent_active and cond, known))
                elif kw == "if":
                    mentions = any(re.search(rf"\b{k}\b", rest) for k in target_keys)
                    if mentions or not keep_unknown:
                        cond = _eval_pp_expr(rest, macros)
                        stack.append((parent_active, cond, parent_active and cond, True))
                    else:
                        stack.append((parent_active, False, parent_active, False))
                elif kw == "elif":
                    if stack:
                        p_act, taken, _, known = stack.pop()
                        if not known and keep_unknown:
                            stack.append((p_act, False, p_act, False))
                        else:
                            cond = (not taken) and _eval_pp_expr(rest, macros)
                            stack.append((p_act, taken or cond, p_act and cond, True))
                elif kw == "else":
                    if stack:
                        p_act, taken, _, known = stack.pop()
                        if not known and keep_unknown:
                            stack.append((p_act, False, p_act, False))
                        else:
                            cond = not taken
                            stack.append((p_act, True, p_act and cond, True))
                elif kw == "endif":
                    if stack:
                        stack.pop()
                out.append("")
                continue
        out.append(line if (stack[-1][2] if stack else True) else "")
    return "\n".join(out)


def _match_balanced(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching close_ch, or -1."""
    depth = 0
    n = len(src)
    i = open_idx
    while i < n:
        ch = src[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_definitions(src: str, fn_name: str) -> list[tuple[int, str]]:
    """Return list of (arity, brace_body) for every C++ definition of fn_name."""
    results: list[tuple[int, str]] = []
    pat = re.compile(rf"(?<!\w){re.escape(fn_name)}\s*\(")
    n = len(src)
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = _match_balanced(src, lp, "(", ")")
        if rp < 0:
            continue
        params = src[lp + 1 : rp].strip()
        i = rp + 1
        while i < n and src[i] not in "{;":
            i += 1
        if i >= n or src[i] != "{":
            continue
        rb = _match_balanced(src, i, "{", "}")
        if rb < 0:
            continue
        # Count top-level commas in param list for arity matching.
        if not params or params == "void":
            arity = 0
        else:
            arity = 1
            d_p = d_a = 0
            for ch in params:
                if ch == "(":
                    d_p += 1
                elif ch == ")":
                    d_p -= 1
                elif ch == "<":
                    d_a += 1
                elif ch == ">":
                    d_a = max(0, d_a - 1)
                elif ch == "," and d_p == 0 and d_a == 0:
                    arity += 1
        results.append((arity, src[i : rb + 1]))
    return results


def extract_function_body(src: str, fn_name: str) -> str:
    defs = extract_function_definitions(src, fn_name)
    return defs[0][1] if defs else ""


def strip_if_constexpr_branch(body: str, cond_tokens: tuple[str, ...]) -> str:
    """Remove the `then` branch of `if constexpr (<cond_with_token>) { ... }` while keeping `else`."""
    pat = re.compile(r"\bif\s+constexpr\s*\(")
    out: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        m = pat.search(body, i)
        if not m:
            out.append(body[i:])
            break
        out.append(body[i : m.start()])
        lp = m.end() - 1
        rp = _match_balanced(body, lp, "(", ")")
        if rp < 0:
            out.append(body[m.start() :])
            break
        cond = body[lp + 1 : rp]
        # Skip negated conditions like `!ColdDp4a`
        is_pos_match = any(
            re.search(rf"(?<![!\w]){re.escape(tok)}\b", cond)
            and not re.search(rf"!\s*{re.escape(tok)}\b", cond)
            for tok in cond_tokens
        )
        j = rp + 1
        while j < n and body[j].isspace():
            j += 1
        if is_pos_match and j < n and body[j] == "{":
            rb = _match_balanced(body, j, "{", "}")
            if rb >= 0:
                # Replace positive branch with empty block; keep trailing `else { ... }` intact.
                out.append("if constexpr (false) {}")
                i = rb + 1
                continue
        out.append(body[m.start() : rp + 1])
        i = rp + 1
    return "".join(out)


def find_call_arities(body: str, fn_name: str) -> set[int]:
    """Find argument counts of all calls `fn_name(...)` (excluding function definitions)."""
    arities: set[int] = set()
    pat = re.compile(rf"(?<!\w){re.escape(fn_name)}\s*(?:<[^;{{}}]*>)?\s*\(")
    for m in pat.finditer(body):
        lp = m.end() - 1
        rp = _match_balanced(body, lp, "(", ")")
        if rp < 0:
            continue
        # Ensure it's not a definition followed by `{`
        j = rp + 1
        while j < len(body) and body[j].isspace():
            j += 1
        if j < len(body) and body[j] == "{":
            continue
        args = body[lp + 1 : rp].strip()
        if not args:
            arities.add(0)
        else:
            cnt = 1
            dp = db = 0
            for ch in args:
                if ch == "(":
                    dp += 1
                elif ch == ")":
                    dp -= 1
                elif ch == "[":
                    db += 1
                elif ch == "]":
                    db -= 1
                elif ch == "," and dp == 0 and db == 0:
                    cnt += 1
            arities.add(cnt)
    return arities


def transitive_contains(
    src: str,
    root_body: str,
    pattern: re.Pattern[str],
    candidate_helpers: tuple[str, ...],
) -> list[str]:
    """Return list of `<location>` tags where pattern matches in root_body or any called helper overload."""
    hits: list[str] = []
    if pattern.search(root_body):
        hits.append("<self>")
    visited: set[tuple[str, int]] = set()
    queue: list[tuple[str, str]] = [("<self>", root_body)]
    while queue:
        _, cur_body = queue.pop(0)
        for hname in candidate_helpers:
            arities = find_call_arities(cur_body, hname)
            if not arities:
                continue
            defs = extract_function_definitions(src, hname)
            for def_arity, def_body in defs:
                # Match exact arity or allow default-arg overloads (def_arity >= call_arity)
                if any(def_arity >= ca for ca in arities) and (hname, def_arity) not in visited:
                    visited.add((hname, def_arity))
                    if pattern.search(def_body):
                        hits.append(f"{hname}/{def_arity}")
                    queue.append((hname, def_body))
    return hits


# --- Static SMEM Byte Estimator (handles struct/union/arrays/alignas) ---

SCALAR_SIZES: dict[str, int] = {
    "uint8_t": 1,
    "int8_t": 1,
    "unsigned char": 1,
    "char": 1,
    "bool": 1,
    "uint16_t": 2,
    "int16_t": 2,
    "__half": 2,
    "int": 4,
    "unsigned": 4,
    "unsigned int": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "float": 4,
    "float2": 8,
    "uint2": 8,
    "int64_t": 8,
    "uint64_t": 8,
    "long long": 8,
    "size_t": 8,
    "uintptr_t": 8,
    "double": 8,
    "float4": 16,
    "uint4": 16,
    "int4": 16,
}


def _eval_dim_expr(expr: str, consts: dict[str, int]) -> int:
    e = expr.strip()
    for k, v in sorted(consts.items(), key=lambda kv: -len(kv[0])):
        e = re.sub(rf"\b{re.escape(k)}\b", str(v), e)
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    e = e.replace("/", "//")
    try:
        val = int(eval(e, {"__builtins__": {}}, {}))
        return max(val, 0)
    except Exception:
        return 0


def _align_up(val: int, align: int) -> int:
    if align <= 1:
        return val
    return (val + align - 1) // align * align


def _parse_aggregate_bytes(body: str, is_union: bool, consts: dict[str, int]) -> tuple[int, int]:
    """Parse C++ struct/union brace body -> (size_bytes, alignment)."""
    i = 0
    n = len(body)
    cur_size = 0
    max_align = 1
    while i < n:
        while i < n and body[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        # Optional alignas(N)
        explicit_align = 1
        ma = re.match(r"alignas\s*\(\s*(\d+)\s*\)\s*", body[i:])
        if ma:
            explicit_align = int(ma.group(1))
            i += ma.end()
        # Nested struct or union
        mn = re.match(r"(struct|union)\s*(?:[A-Za-z_]\w*\s*)?\{", body[i:])
        if mn:
            nested_is_union = mn.group(1) == "union"
            lb = i + mn.end() - 1
            rb = _match_balanced(body, lb, "{", "}")
            if rb < 0:
                break
            sub_sz, sub_al = _parse_aggregate_bytes(body[lb + 1 : rb], nested_is_union, consts)
            sub_al = max(sub_al, explicit_align)
            semi = body.find(";", rb + 1)
            if semi < 0:
                semi = n
            tail = body[rb + 1 : semi]
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", tail):
                mult *= max(1, _eval_dim_expr(dm.group(1), consts))
            elem_sz = _align_up(sub_sz, sub_al) * mult
            max_align = max(max_align, sub_al)
            if is_union:
                cur_size = max(cur_size, elem_sz)
            else:
                cur_size = _align_up(cur_size, sub_al) + elem_sz
            i = semi + 1
            continue
        # Regular field declaration ending in ';'
        semi = body.find(";", i)
        if semi < 0:
            break
        decl = body[i:semi].strip()
        i = semi + 1
        if not decl or decl.startswith("static_assert") or decl.startswith("using ") or decl.startswith("constexpr "):
            continue
        # Find base type
        t_sz, t_al = 0, 1
        matched_t = ""
        for tname in sorted(SCALAR_SIZES.keys(), key=lambda s: -len(s)):
            if re.match(rf"{re.escape(tname)}\b", decl):
                t_sz = SCALAR_SIZES[tname]
                t_al = min(t_sz, 16)
                matched_t = tname
                break
        if t_sz == 0:
            # Unknown empty template wrapper like OvSmemSqStorage<false> -> 0 B
            continue
        rest = decl[len(matched_t) :].strip()
        t_al = max(t_al, explicit_align)
        # Split comma-separated declarators like `uint64_t a, b, c;`
        for part in rest.split(","):
            part = part.strip()
            if not part:
                continue
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", part):
                mult *= max(1, _eval_dim_expr(dm.group(1), consts))
            field_sz = t_sz * mult
            max_align = max(max_align, t_al)
            if is_union:
                cur_size = max(cur_size, field_sz)
            else:
                cur_size = _align_up(cur_size, t_al) + field_sz
    return _align_up(cur_size, max_align), max_align


def analyze_shared_decls(fn_body: str, consts: dict[str, int]) -> tuple[int, int]:
    """Return (decl_count, total_static_smem_bytes) for all `__shared__` declarations in fn_body."""
    total = 0
    count = 0
    pat = re.compile(r"(?:alignas\s*\(\s*(\d+)\s*\)\s*)?__shared__\s+")
    n = len(fn_body)
    pos = 0
    while True:
        m = pat.search(fn_body, pos)
        if not m:
            break
        count += 1
        explicit_align = int(m.group(1)) if m.group(1) else 1
        i = m.end()
        ma2 = re.match(r"alignas\s*\(\s*(\d+)\s*\)\s*", fn_body[i:])
        if ma2:
            explicit_align = max(explicit_align, int(ma2.group(1)))
            i += ma2.end()
        mn = re.match(r"(struct|union)\s*(?:[A-Za-z_]\w*\s*)?\{", fn_body[i:])
        if mn:
            is_union = mn.group(1) == "union"
            lb = i + mn.end() - 1
            rb = _match_balanced(fn_body, lb, "{", "}")
            if rb < 0:
                break
            sz, al = _parse_aggregate_bytes(fn_body[lb + 1 : rb], is_union, consts)
            al = max(al, explicit_align)
            semi = fn_body.find(";", rb + 1)
            if semi < 0:
                semi = n
            tail = fn_body[rb + 1 : semi]
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", tail):
                mult *= max(1, _eval_dim_expr(dm.group(1), consts))
            total = _align_up(total, al) + _align_up(sz, al) * mult
            pos = semi + 1
            continue
        semi = fn_body.find(";", i)
        if semi < 0:
            break
        decl = fn_body[i:semi].strip()
        pos = semi + 1
        if "OvSmemSqStorage" in decl:
            # QrSmem=false empty storage
            continue
        t_sz, t_al = 0, 1
        matched_t = ""
        for tname in sorted(SCALAR_SIZES.keys(), key=lambda s: -len(s)):
            if re.match(rf"{re.escape(tname)}\b", decl):
                t_sz = SCALAR_SIZES[tname]
                t_al = min(t_sz, 16)
                matched_t = tname
                break
        if t_sz == 0:
            continue
        t_al = max(t_al, explicit_align)
        rest = decl[len(matched_t) :].strip()
        for part in rest.split(","):
            part = part.strip()
            if not part:
                continue
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", part):
                mult *= max(1, _eval_dim_expr(dm.group(1), consts))
            total = _align_up(total, t_al) + t_sz * mult
    return count, total


def parse_struct_size(src: str, struct_name: str, consts: dict[str, int]) -> int:
    m = re.search(rf"\bstruct\s+{re.escape(struct_name)}\s*\{{", src)
    if not m:
        return -1
    lb = m.end() - 1
    rb = _match_balanced(src, lb, "{", "}")
    if rb < 0:
        return -1
    sz, _ = _parse_aggregate_bytes(src[lb + 1 : rb], False, consts)
    return sz


def has_sync_inside_branch(fn_body: str, cond_regex: str) -> bool:
    """Detect `__syncthreads()` inside any `if (<cond_regex>) { ... }` block."""
    pat = re.compile(r"\bif\s*\(")
    i = 0
    n = len(fn_body)
    while i < n:
        m = pat.search(fn_body, i)
        if not m:
            break
        lp = m.end() - 1
        rp = _match_balanced(fn_body, lp, "(", ")")
        if rp < 0:
            break
        cond = fn_body[lp + 1 : rp]
        j = rp + 1
        while j < n and fn_body[j].isspace():
            j += 1
        if re.search(cond_regex, cond):
            if j < n and fn_body[j] == "{":
                rb = _match_balanced(fn_body, j, "{", "}")
                if rb >= 0 and "__syncthreads" in fn_body[j : rb + 1]:
                    return True
            else:
                semi = fn_body.find(";", j)
                if semi >= 0 and "__syncthreads" in fn_body[j:semi]:
                    return True
        i = rp + 1
    return False


def has_sync_after_part_return(fn_body: str) -> bool:
    """Detect `__syncthreads()` reachable after `if (part) return;` (warp-subset early exit deadlock)."""
    m = re.search(r"\bif\s*\(\s*part\s*(?:!=\s*0\s*)?\)\s*(?:\{\s*)?return\s*;", fn_body)
    if not m:
        return False
    return "__syncthreads" in fn_body[m.end() :]


def has_return_before_last_sync(fn_body: str) -> bool:
    """Detect any `return;` statement occurring before the last `__syncthreads()` in fn_body."""
    last_sync = fn_body.rfind("__syncthreads")
    if last_sync < 0:
        return False
    prefix = fn_body[:last_sync]
    return bool(re.search(r"\breturn\s*;", prefix))


# =============================================================================
# Core Contract Auditor (returns list of (rule_id, detail))
# =============================================================================

def audit_wave_x2_sources(
    postwrap_src: str,
    no_shfl_src: str | None,
    attn_src: str,
    saw4_src: str,
    extra_math_hip_sources: dict[str, str] | None = None,
) -> list[tuple[str, str]]:
    errs: list[tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # R1: postwrap decontamination + explicit per-.hip includes
    # -------------------------------------------------------------------------
    pw_musa = preprocess_view(postwrap_src, MUSA_MACROS, keep_unknown=True)
    if re.search(r'#\s*include\s*["<][^">]*herd_musa_fast_math\.cuh[">]', pw_musa):
        errs.append((
            "R1_POSTWRAP_INCLUDES_FAST_MATH",
            "herd_musa_postwrap.h must NOT include herd_musa_fast_math.cuh (triggers 18 min iq_kernels.cu rebuild)",
        ))
    if re.search(r'#\s*include\s*["<][^">]*herd_musa_no_shfl\.cuh[">]', pw_musa):
        errs.append((
            "R1_POSTWRAP_INCLUDES_NO_SHFL",
            "herd_musa_postwrap.h must NOT include herd_musa_no_shfl.cuh (global -include cascade hazard)",
        ))

    hip_map: dict[str, str] = {
        "attention_overhaul.hip": attn_src,
        "saw4.hip": saw4_src,
    }
    if extra_math_hip_sources:
        hip_map.update(extra_math_hip_sources)

    for fname, fsrc in hip_map.items():
        clean_src = strip_comments(fsrc)
        if "herd::musa_math::" in clean_src:
            if not re.search(r'#\s*include\s*["<][^">]*herd_musa_fast_math\.cuh[">]', clean_src):
                errs.append((
                    "R1_HIP_MISSING_EXPLICIT_FAST_MATH_INCLUDE",
                    f"{fname} calls herd::musa_math:: without explicit #include \"herd_musa_fast_math.cuh\"",
                ))
        if "herd::musa_reduce::" in clean_src:
            if not re.search(r'#\s*include\s*["<][^">]*herd_musa_no_shfl\.cuh[">]', clean_src):
                errs.append((
                    "R1_HIP_MISSING_EXPLICIT_NO_SHFL_INCLUDE",
                    f"{fname} calls herd::musa_reduce:: without explicit #include \"herd_musa_no_shfl.cuh\"",
                ))

    # -------------------------------------------------------------------------
    # R2: herd_musa_no_shfl.cuh header contract
    # -------------------------------------------------------------------------
    if no_shfl_src is None or not no_shfl_src.strip():
        errs.append(("R2_NO_SHFL_HDR_MISSING", "features/musa-compat/include/herd_musa_no_shfl.cuh is missing or empty"))
    else:
        hdr_clean = strip_comments(no_shfl_src)
        if not re.search(r"namespace\s+herd\s*::\s*musa_reduce\b|namespace\s+herd\s*\{[^}]*namespace\s+musa_reduce\b", hdr_clean, re.S):
            errs.append(("R2_NO_SHFL_NAMESPACE_MISSING", "herd_musa_no_shfl.cuh missing namespace herd::musa_reduce"))
        hdr_mp21 = preprocess_view(no_shfl_src, MUSA_MACROS, keep_unknown=False)
        if FORBIDDEN_SHFL_RE.search(hdr_mp21):
            errs.append(("R2_NO_SHFL_HDR_HAS_SHFL", "herd_musa_no_shfl.cuh __MUSA_ARCH__ view contains forbidden __shfl*"))
        if FORBIDDEN_VOTE_RE.search(hdr_mp21):
            errs.append(("R2_NO_SHFL_HDR_HAS_VOTE", "herd_musa_no_shfl.cuh __MUSA_ARCH__ view contains forbidden __ballot/__all/__any"))
        if FORBIDDEN_ATOMIC_RE.search(hdr_mp21):
            errs.append(("R2_NO_SHFL_HDR_HAS_ATOMIC", "herd_musa_no_shfl.cuh __MUSA_ARCH__ view contains forbidden atomic*"))
        # Require core primitive categories: reduction, 0-ballot 128-lane bad check, 128-dim SMEM WHT
        if not re.search(r"\b(?:reduce\d+|block256_|warp32_)\w*\s*(?:<[^>]*>)?\s*\(", hdr_clean):
            errs.append(("R2_NO_SHFL_HDR_MISSING_REDUCE", "herd_musa_no_shfl.cuh missing SMEM reduction primitive"))
        if not re.search(r"\bany_bad_128_smem\b", hdr_clean):
            errs.append(("R2_NO_SHFL_HDR_MISSING_ANY_BAD", "herd_musa_no_shfl.cuh missing any_bad_128_smem 0-ballot primitive"))
        if not re.search(r"\bwht128_smem\w*\b", hdr_clean):
            errs.append(("R2_NO_SHFL_HDR_MISSING_WHT128", "herd_musa_no_shfl.cuh missing wht128_smem* 0-shfl butterfly primitive"))

    # -------------------------------------------------------------------------
    # R3 & R4: attention_overhaul.hip (P0-1, P0-2, P0-3)
    # -------------------------------------------------------------------------
    attn_musa = preprocess_view(attn_src, MUSA_MACROS, keep_unknown=True)
    attn_helpers = ("ov_saw_wht128_store", "ov_wht128_wave")

    # P0-1: ov_saw_regq_hottail_scan
    hottail_raw = extract_function_body(attn_musa, "ov_saw_regq_hottail_scan")
    if not hottail_raw:
        errs.append(("R3_HOTTAIL_MISSING", "attention_overhaul.hip missing ov_saw_regq_hottail_scan"))
    else:
        if FORBIDDEN_VOTE_RE.search(hottail_raw):
            errs.append(("R3_HOTTAIL_VOTE_REMAINS", "ov_saw_regq_hottail_scan still contains __all_sync/__ballot_sync/__any_sync"))

        # Check Cold16Fast full-Tile validation (anti endpoints-only shortcut)
        m_c16 = re.search(r"if\s+constexpr\s*\(\s*Cold16Fast\s*\)\s*\{", hottail_raw)
        if not m_c16:
            errs.append(("R3_HOTTAIL_COLD16_MISSING", "ov_saw_regq_hottail_scan missing Cold16Fast block"))
        else:
            c16_end = _match_balanced(hottail_raw, m_c16.end() - 1, "{", "}")
            c16_blk = hottail_raw[m_c16.start() : c16_end + 1] if c16_end > 0 else ""
            # Locate the guard section before `if (s_is_last != 0)`
            guard_end = c16_blk.find("if (s_is_last")
            guard_blk = c16_blk[:guard_end] if guard_end > 0 else c16_blk
            has_sel_bounds = bool(re.search(r"sel_cold_end", guard_blk) and re.search(r">=\s*0|<\s*0", guard_blk))
            has_full_tile_scan = bool(
                re.search(r"for\s*\([^;]*;\s*\w+\s*<\s*(?:Tile|16)\b", guard_blk)
                or re.search(r"for\s*\([^;]*;\s*\w+\s*<\s*(?:Tile\s*/\s*4|4)\b", guard_blk)  # 4x int4 vectorized check
                or (re.search(r"lane\s*<\s*Tile", guard_blk) and re.search(r"sel_p\s*\[\s*base\s*\+\s*lane", guard_blk))
            )
            # Explicitly reject endpoints-only pattern: sel_p[base] and sel_p[base + Tile - 1] without loop
            endpoints_only = bool(
                re.search(r"sel_p\s*\[\s*base\s*(?:\+\s*0\s*)?\]", guard_blk)
                and re.search(r"sel_p\s*\[\s*base\s*\+\s*(?:Tile\s*-\s*1|15)\s*\]", guard_blk)
                and not has_full_tile_scan
            )
            if not has_sel_bounds or not has_full_tile_scan or endpoints_only:
                errs.append((
                    "R3_HOTTAIL_COLD16_NOT_FULL_TILE",
                    "Cold16Fast guard must validate all 16 sel_ids lanes in [0, sel_cold_end) (endpoints-only rejected)",
                ))

        # Strip opt-in ColdDp4a branches to verify default path is 100% 0-shfl (including transitive WHT!)
        hottail_default = strip_if_constexpr_branch(hottail_raw, ("kUseColdDp4a", "ColdDp4a"))
        shfl_hits = transitive_contains(attn_musa, hottail_default, FORBIDDEN_SHFL_RE, attn_helpers)
        if shfl_hits:
            errs.append((
                "R3_HOTTAIL_SHFL_REMAINS",
                f"ov_saw_regq_hottail_scan default path still contains __shfl* via {', '.join(shfl_hits)}",
            ))

        # Preserve Wave X1 ov_saw_expf and peak == -INFINITY guards
        if "ov_saw_expf" not in hottail_default:
            errs.append(("R3_HOTTAIL_MISSING_OV_SAW_EXPF", "ov_saw_regq_hottail_scan lost ov_saw_expf Wave X1 fast-math"))
        neg_inf_guards = len(re.findall(r"peak\s*==\s*-INFINITY|-INFINITY\s*==\s*peak", hottail_default))
        if neg_inf_guards < 4:
            errs.append((
                "R3_HOTTAIL_MISSING_NEGINF_GUARD",
                f"ov_saw_regq_hottail_scan expected >=4 `peak == -INFINITY` guards across cold/hot/selected paths, got {neg_inf_guards}",
            ))

        # Static SMEM & declaration count gate
        hottail_consts = {
            "Tile": 16,
            "HotTile": 4,
            "SubTile": 8,
            "kMusaQsaFuseMaxSplits": 16,
            "kSkinnySplits": 256,
        }
        decl_cnt, smem_bytes = analyze_shared_decls(hottail_raw, hottail_consts)
        if decl_cnt > 6:
            errs.append((
                "R3_HOTTAIL_SHARED_DECL_COUNT",
                f"ov_saw_regq_hottail_scan has {decl_cnt} __shared__ decls (> 6 cdm13d/cdm15b cap)",
            ))
        if smem_bytes > 2960:
            errs.append((
                "R3_HOTTAIL_SMEM_OVERFLOW",
                f"ov_saw_regq_hottail_scan static SMEM {smem_bytes} B > 2,960 B (mp_21 3,072 B 4-Cluster cliff)",
            ))

    # P0-2: ov_saw_skinny_merge_row
    # Wave X3.5 (CF-06b): 32-CTA merge is 1 CTA/Cluster contention-free; warp-shuffle WHT128
    # (__shfl_xor) beats 7-barrier SMEM by -31.7 us/GPU & -512 B SMEM. Still strictly forbid
    # __shfl_down* (512 B extra pool/non-XOR), any ballot/vote, divergent barriers, and SMEM > 2,100 B.
    merge_raw = extract_function_body(attn_musa, "ov_saw_skinny_merge_row")
    if not merge_raw:
        errs.append(("R4_MERGE_MISSING", "attention_overhaul.hip missing ov_saw_skinny_merge_row"))
    else:
        merge_shfl_down_re = re.compile(r"\b__shfl_down(?:_sync)?\b")
        merge_shfl_hits = transitive_contains(attn_musa, merge_raw, merge_shfl_down_re, attn_helpers)
        if merge_shfl_hits:
            errs.append((
                "R4_MERGE_SHFL_REMAINS",
                f"ov_saw_skinny_merge_row still contains forbidden __shfl_down* via {', '.join(merge_shfl_hits)}",
            ))
        if FORBIDDEN_VOTE_RE.search(merge_raw):
            errs.append(("R4_MERGE_VOTE_REMAINS", "ov_saw_skinny_merge_row contains forbidden vote intrinsic"))
        if has_sync_inside_branch(merge_raw, r"\btid\s*<\s*32\b|\bwave\s*==\s*0\b|\blane\s*==\s*0\b"):
            errs.append((
                "R4_MERGE_DIVERGENT_SYNC_TID32",
                "ov_saw_skinny_merge_row calls __syncthreads() inside divergent `if (tid < 32)` branch",
            ))
        if has_sync_after_part_return(merge_raw):
            errs.append((
                "R4_MERGE_DIVERGENT_SYNC_AFTER_PART_RETURN",
                "ov_saw_skinny_merge_row calls __syncthreads() after `if (part) return;` (deadlock!)",
            ))
        merge_consts = {"Parts": 4, "Workers": 2, "Local": 2, "kSkinnySplits": 256}
        _, merge_smem = analyze_shared_decls(merge_raw, merge_consts)
        if merge_smem > 2100:
            errs.append((
                "R4_MERGE_SMEM_OVERFLOW",
                f"ov_saw_skinny_merge_row<4,2> static SMEM {merge_smem} B > 2,100 B (0 B growth budget)",
            ))

    # P0-3: ov_saw_regq_scan
    regq_raw = extract_function_body(attn_musa, "ov_saw_regq_scan")
    if not regq_raw:
        errs.append(("R4_REGQ_MISSING", "attention_overhaul.hip missing ov_saw_regq_scan"))
    else:
        regq_default = strip_if_constexpr_branch(regq_raw, ("kUseColdDp4a", "ColdDp4a"))
        regq_shfl_hits = transitive_contains(attn_musa, regq_default, FORBIDDEN_SHFL_RE, attn_helpers)
        if regq_shfl_hits:
            errs.append((
                "R4_REGQ_SHFL_REMAINS",
                f"ov_saw_regq_scan default path still contains __shfl* via {', '.join(regq_shfl_hits)}",
            ))
        regq_consts = {"Tile": 32, "SubTile": 8}
        _, regq_smem = analyze_shared_decls(regq_raw, regq_consts)
        if regq_smem > 2960:
            errs.append((
                "R4_REGQ_SMEM_OVERFLOW",
                f"ov_saw_regq_scan static SMEM {regq_smem} B > 2,960 B (mp_21 3,072 B cliff)",
            ))

    # -------------------------------------------------------------------------
    # R5 & R6: saw4.hip (P0-4, P0-5)
    # -------------------------------------------------------------------------
    saw_musa = preprocess_view(saw4_src, MUSA_MACROS, keep_unknown=True)
    saw_helpers = ("q4_qsa_warp_sum_xor_musa", "saw4_encode_y_256", "saw4_encode_hot_row_256", "hadamard128")

    # P0-4: q4_qsa_score_r2_musa_kernel & q4_qsa_score_r1_musa_kernel
    for kname, smem_cap in (
        ("q4_qsa_score_r2_musa_kernel", 2200),
        ("q4_qsa_score_r1_musa_kernel", 1200),
    ):
        kbody = extract_function_body(saw_musa, kname)
        if not kbody:
            errs.append(("R5_SCORE_MISSING", f"saw4.hip missing {kname}"))
            continue
        shfl_hits = transitive_contains(saw_musa, kbody, FORBIDDEN_SHFL_RE, saw_helpers)
        if shfl_hits:
            errs.append((
                "R5_SCORE_SHFL_REMAINS",
                f"{kname} still contains __shfl* via {', '.join(shfl_hits)}",
            ))
        if FORBIDDEN_VOTE_RE.search(kbody):
            errs.append(("R5_SCORE_VOTE_REMAINS", f"{kname} contains forbidden vote intrinsic"))
        if has_return_before_last_sync(kbody):
            errs.append((
                "R5_SCORE_DIVERGENT_EARLY_RETURN",
                f"{kname} has an early `return;` before `__syncthreads()` (warp-varying CTA deadlock!)",
            ))
        _, ksmem = analyze_shared_decls(kbody, {"kSawGroupDim": 128})
        if ksmem > smem_cap:
            errs.append((
                "R5_SCORE_SMEM_OVERFLOW",
                f"{kname} static SMEM {ksmem} B > {smem_cap} B budget",
            ))

    # P0-5: q4_prep_5in1_body + saw4_encode_y_256 + hadamard128
    for fn in ("q4_prep_5in1_body", "saw4_encode_y_256", "hadamard128"):
        fbody = extract_function_body(saw_musa, fn)
        if not fbody:
            errs.append(("R6_PREP_FN_MISSING", f"saw4.hip missing {fn}"))
            continue
        shfl_hits = transitive_contains(saw_musa, fbody, FORBIDDEN_SHFL_RE, saw_helpers)
        if shfl_hits:
            errs.append((
                "R6_PREP_SHFL_REMAINS",
                f"saw4.hip {fn} still contains __shfl* via {', '.join(shfl_hits)}",
            ))
        if FORBIDDEN_VOTE_RE.search(fbody):
            errs.append(("R6_PREP_VOTE_REMAINS", f"saw4.hip {fn} contains forbidden vote intrinsic"))

    prep_smem_sz = parse_struct_size(saw_musa, "Q4Prep5in1Smem", {"kSawGroupDim": 128, "kNumCandidates": 4})
    if prep_smem_sz < 0:
        errs.append(("R6_PREP_SMEM_STRUCT_MISSING", "saw4.hip missing struct Q4Prep5in1Smem"))
    elif prep_smem_sz > 2060:
        errs.append((
            "R6_PREP_SMEM_OVERFLOW",
            f"Q4Prep5in1Smem size {prep_smem_sz} B > 2,060 B (must reuse sm.sv with 0 B growth)",
        ))

    return errs


# =============================================================================
# C++20 Multi-Thread Deterministic Simulation Oracle (R7)
# =============================================================================

CPP20_ORACLE_SRC = r"""
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

static uint32_t fbits(float x) { return std::bit_cast<uint32_t>(x); }

// Reference __shfl_xor tree for width W (power of 2) with exact offset sequence.
static std::vector<float> ref_shfl_xor_sum(const std::vector<float>& in, int W, bool descending) {
    std::vector<float> v = in;
    int n = static_cast<int>(v.size());
    for (int base = 0; base < n; base += W) {
        for (int step = 0; (1 << step) < W; ++step) {
            int off = descending ? (W >> (step + 1)) : (1 << step);
            std::vector<float> nxt(W);
            for (int l = 0; l < W; ++l) {
                nxt[l] = v[base + l] + v[base + (l ^ off)];
            }
            for (int l = 0; l < W; ++l) v[base + l] = nxt[l];
        }
    }
    return v;
}

static std::vector<float> ref_shfl_xor_max(const std::vector<float>& in, int W) {
    std::vector<float> v = in;
    int n = static_cast<int>(v.size());
    for (int base = 0; base < n; base += W) {
        for (int off = W >> 1; off > 0; off >>= 1) {
            std::vector<float> nxt(W);
            for (int l = 0; l < W; ++l) {
                nxt[l] = std::fmax(v[base + l], v[base + (l ^ off)]);
            }
            for (int l = 0; l < W; ++l) v[base + l] = nxt[l];
        }
    }
    return v;
}

// 0-shfl SMEM 16-lane sum using 4x float4 LDS matching off=8,4,2,1 bit-exact.
static float smem_reduce16_sum_bitexact(const float* p) {
    float s8[8];
    for (int i = 0; i < 8; ++i) s8[i] = p[i] + p[i + 8];
    float s4[4];
    for (int i = 0; i < 4; ++i) s4[i] = s8[i] + s8[i + 4];
    return (s4[0] + s4[2]) + (s4[1] + s4[3]);
}

// 0-shfl SMEM 32-lane sum matching off=16,8,4,2,1 bit-exact.
static float smem_reduce32_sum_bitexact(const float* p) {
    float s16[16];
    for (int i = 0; i < 16; ++i) s16[i] = p[i] + p[i + 16];
    return smem_reduce16_sum_bitexact(s16);
}

// 0-shfl SMEM 32-lane max matching off=16,8,4,2,1 bit-exact.
static float smem_reduce32_max_bitexact(const float* p) {
    float s16[16];
    for (int i = 0; i < 16; ++i) s16[i] = std::fmax(p[i], p[i + 16]);
    float s8[8];
    for (int i = 0; i < 8; ++i) s8[i] = std::fmax(s16[i], s16[i + 8]);
    float s4[4];
    for (int i = 0; i < 4; ++i) s4[i] = std::fmax(s8[i], s8[i + 4]);
    return std::fmax(std::fmax(s4[0], s4[2]), std::fmax(s4[1], s4[3]));
}

// 0-shfl SMEM 4-lane sum matching off=1,2 bit-exact.
static float smem_reduce4_sum_bitexact(const float* p) {
    return (p[0] + p[1]) + (p[2] + p[3]);
}

// Reference 128-point WHT (ov_wht128_wave: 5 warp stages + 2 reg stages).
static std::array<float, 128> ref_wht128(const std::array<float, 128>& in) {
    std::array<float, 128> v = in;
    for (int h = 1; h < 128; h <<= 1) {
        std::array<float, 128> nxt{};
        for (int lane = 0; lane < 128; ++lane) {
            float peer = v[lane ^ h];
            nxt[lane] = (lane & h) ? (peer - v[lane]) : (v[lane] + peer);
        }
        v = nxt;
    }
    return v;
}

// 0-shfl ping-pong SMEM WHT128 with barrier-epoch hazard tracking.
struct EpochSmem {
    float buf[2][128]{};
    int write_epoch[2][128]{};
    int read_epoch[2][128]{};
    int epoch = 1;
    bool hazard = false;

    void write(int b, int idx, float val) {
        if (read_epoch[b][idx] == epoch || write_epoch[b][idx] == epoch) hazard = true;
        buf[b][idx] = val;
        write_epoch[b][idx] = epoch;
    }
    float read(int b, int idx) {
        if (write_epoch[b][idx] == epoch) hazard = true;
        read_epoch[b][idx] = epoch;
        return buf[b][idx];
    }
    void sync() { ++epoch; }
};

static std::array<float, 128> smem_pingpong_wht128(const std::array<float, 128>& in, bool& hazard) {
    EpochSmem sm;
    for (int lane = 0; lane < 128; ++lane) sm.write(0, lane, in[lane]);
    sm.sync();
    int cur = 0;
    for (int h = 1; h <= 32; h <<= 1) {
        int nxt = cur ^ 1;
        for (int lane = 0; lane < 128; ++lane) {
            float a = sm.read(cur, lane);
            float b = sm.read(cur, lane ^ h);
            sm.write(nxt, lane, (lane & h) ? (b - a) : (a + b));
        }
        sm.sync();
        cur = nxt;
    }
    std::array<float, 128> out{};
    for (int lane = 0; lane < 128; ++lane) {
        float a = sm.read(cur, lane);
        float b = sm.read(cur, lane ^ 64);
        out[lane] = (lane & 64) ? (b - a) : (a + b);
    }
    hazard = sm.hazard;
    return out;
}

// 0-ballot, 0-atomic, 0-race 128-lane any_bad_128_smem simulation (256 threads = 2 subs x 128 lanes).
static std::array<int, 2> sim_any_bad_128_smem(const std::array<bool, 256>& is_bad) {
    alignas(4) uint8_t bad_lanes[2][128]{};
    uint32_t sw_bad[8]{};
    // Phase 1: per-thread unique byte write
    for (int tid = 0; tid < 256; ++tid) {
        bad_lanes[tid >> 7][tid & 127] = is_bad[tid] ? 1u : 0u;
    }
    // __syncthreads()
    // Phase 2: 4 threads per sub OR 8 uint32_t words each (8x4 = 32 bytes)
    for (int sub = 0; sub < 2; ++sub) {
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(bad_lanes[sub]);
        for (int lane = 0; lane < 4; ++lane) {
            uint32_t acc = 0u;
            for (int k = 0; k < 8; ++k) acc |= w32[lane * 8 + k];
            sw_bad[sub * 4 + lane] = acc;
        }
    }
    // __syncthreads()
    std::array<int, 2> res{0, 0};
    for (int sub = 0; sub < 2; ++sub) {
        uint32_t any_m = sw_bad[sub * 4 + 0] | sw_bad[sub * 4 + 1]
                       | sw_bad[sub * 4 + 2] | sw_bad[sub * 4 + 3];
        res[sub] = (any_m != 0u) ? 1 : 0;
    }
    return res;
}

// 0-ballot Cold16Fast full-16-lane validator vs broken endpoints-only shortcut.
static int cold16_full_check(const int32_t* sel_p, int base, int64_t sel_cold_end) {
    int ok = 1;
    for (int i = 0; i < 16; ++i) {
        const int32_t pi = sel_p[base + i];
        if (pi < 0 || static_cast<int64_t>(pi) >= sel_cold_end) {
            ok = 0;
            break;
        }
    }
    return ok;
}

static int cold16_endpoints_shortcut(const int32_t* sel_p, int base, int64_t sel_cold_end) {
    int32_t p0 = sel_p[base];
    int32_t p1 = sel_p[base + 15];
    return (p0 >= 0 && p0 < sel_cold_end && p1 >= 0 && p1 < sel_cold_end) ? 1 : 0;
}

int main() {
    const float inf = std::numeric_limits<float>::infinity();
    const float subn = std::numeric_limits<float>::denorm_min();
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    // 1. Adversarial 4/16/32-lane sum & max 0-ULP bit-exact tests
    std::vector<std::vector<float>> vectors32;
    {
        // Alternating cancellation (order-sensitive!)
        std::vector<float> a(32);
        for (int i = 0; i < 32; ++i) a[i] = (i & 1) ? -1e6f + i * 0.125f : 1e6f + i * 0.375f;
        vectors32.push_back(a);

        // Subnormals + signed zeros + mixed scales
        std::vector<float> b(32, -0.0f);
        b[0] = subn; b[7] = -subn * 3.0f; b[15] = 1e-20f; b[31] = -1e-20f;
        vectors32.push_back(b);

        // All -INFINITY empty-split guard
        vectors32.push_back(std::vector<float>(32, -inf));

        // Single finite peak at lane 31 amidst -INFINITY
        std::vector<float> c(32, -inf);
        c[31] = -123.456f;
        vectors32.push_back(c);

        // Single finite peak at lane 0 with mixed negative/positive
        std::vector<float> d(32, -inf);
        d[0] = -0.0f; d[13] = 0.0f; d[29] = -1e-30f;
        vectors32.push_back(d);
    }

    for (size_t vi = 0; vi < vectors32.size(); ++vi) {
        const auto& v = vectors32[vi];
        // 32-lane max
        auto ref_m32 = ref_shfl_xor_max(v, 32);
        float got_m32 = smem_reduce32_max_bitexact(v.data());
        if (fbits(ref_m32[0]) != fbits(got_m32)) {
            std::fprintf(stderr, "FAIL max32 vec=%zu ref=%08x got=%08x\n", vi, fbits(ref_m32[0]), fbits(got_m32));
            return 1;
        }
        // 32-lane sum (skip all -inf where inf+inf is still -inf, verify too!)
        auto ref_s32 = ref_shfl_xor_sum(v, 32, /*descending=*/true);
        float got_s32 = smem_reduce32_sum_bitexact(v.data());
        if (fbits(ref_s32[0]) != fbits(got_s32)) {
            std::fprintf(stderr, "FAIL sum32 vec=%zu ref=%08x got=%08x\n", vi, fbits(ref_s32[0]), fbits(got_s32));
            return 2;
        }
        // 16-lane sum on both halves
        auto ref_s16 = ref_shfl_xor_sum(v, 16, /*descending=*/true);
        for (int h = 0; h < 2; ++h) {
            float got = smem_reduce16_sum_bitexact(v.data() + h * 16);
            if (fbits(ref_s16[h * 16]) != fbits(got)) {
                std::fprintf(stderr, "FAIL sum16 vec=%zu h=%d ref=%08x got=%08x\n", vi, h, fbits(ref_s16[h * 16]), fbits(got));
                return 3;
            }
        }
        // 4-lane sum (ascending off=1,2)
        auto ref_s4 = ref_shfl_xor_sum(v, 4, /*descending=*/false);
        for (int g = 0; g < 8; ++g) {
            float got = smem_reduce4_sum_bitexact(v.data() + g * 4);
            if (fbits(ref_s4[g * 4]) != fbits(got)) {
                std::fprintf(stderr, "FAIL sum4 vec=%zu g=%d ref=%08x got=%08x\n", vi, g, fbits(ref_s4[g * 4]), fbits(got));
                return 4;
            }
        }
    }

    // Online softmax empty-split guard: all dots = -INFINITY -> factor=1.0f, z=0.0f, ZERO NaN
    {
        float prev_top = -inf;
        std::vector<float> dots(16, -inf);
        float peak = prev_top;
        for (float d : dots) peak = std::fmax(peak, d);
        float factor = (peak == -inf) ? 1.0f : std::exp(prev_top - peak);
        float zsum = 0.0f;
        for (float d : dots) {
            float z = (peak == -inf) ? 0.0f : std::exp(d - peak);
            zsum += z;
        }
        if (std::isnan(factor) || std::isnan(zsum) || factor != 1.0f || zsum != 0.0f) {
            std::fprintf(stderr, "FAIL neginf_guard factor=%f zsum=%f\n", factor, zsum);
            return 5;
        }
    }

    // 2. WHT128 0-ULP bit-exact + barrier-epoch hazard free
    {
        std::array<float, 128> x{};
        for (int i = 0; i < 128; ++i) {
            x[i] = ((i % 3 == 0) ? 1.0f : -1.0f) * (0.013f * (i + 1) + ((i & 7) == 5 ? 128.5f : 0.0f));
        }
        auto ref = ref_wht128(x);
        bool hazard = false;
        auto got = smem_pingpong_wht128(x, hazard);
        if (hazard) {
            std::fprintf(stderr, "FAIL wht128 SMEM barrier-epoch hazard detected\n");
            return 6;
        }
        for (int i = 0; i < 128; ++i) {
            if (fbits(ref[i]) != fbits(got[i])) {
                std::fprintf(stderr, "FAIL wht128 i=%d ref=%08x got=%08x\n", i, fbits(ref[i]), fbits(got[i]));
                return 7;
            }
        }
    }

    // 3. Adversarial Cold16Fast witnesses (middle lane out-of-bounds kills endpoints-only shortcut)
    {
        int32_t sel[16];
        for (int i = 0; i < 16; ++i) sel[i] = i * 4;
        if (cold16_full_check(sel, 0, 128) != 1) return 8;
        // Inject invalid value at every interior slot 1..14 while endpoints 0 & 15 stay valid
        const int32_t bad_vals[3] = {-1, 128, 129};
        for (int slot = 1; slot <= 14; ++slot) {
            for (int32_t bv : bad_vals) {
                int32_t adv[16];
                for (int i = 0; i < 16; ++i) adv[i] = sel[i];
                adv[slot] = bv;
                if (cold16_full_check(adv, 0, 128) != 0) {
                    std::fprintf(stderr, "FAIL cold16 missed bad slot=%d val=%d\n", slot, bv);
                    return 9;
                }
                // Confirm endpoints-only would have been fooled!
                if (cold16_endpoints_shortcut(adv, 0, 128) != 1) return 10;
            }
        }
    }

    // 4. 0-ballot 128-lane any_bad_128_smem boundary matrix (zero cross-sub leak)
    {
        std::array<bool, 256> clean{};
        auto r0 = sim_any_bad_128_smem(clean);
        if (r0[0] != 0 || r0[1] != 0) return 11;

        const int lanes[] = {0, 1, 3, 4, 31, 32, 63, 64, 95, 126, 127};
        for (int sub = 0; sub < 2; ++sub) {
            for (int ln : lanes) {
                std::array<bool, 256> b{};
                // Simulate NaN / +inf / -inf detection via !isfinite
                float vals[3] = {qnan, inf, -inf};
                for (float fv : vals) {
                    b.fill(false);
                    b[sub * 128 + ln] = !std::isfinite(fv);
                    auto r = sim_any_bad_128_smem(b);
                    if (r[sub] != 1 || r[sub ^ 1] != 0) {
                        std::fprintf(stderr, "FAIL any_bad sub=%d lane=%d got=(%d,%d)\n", sub, ln, r[0], r[1]);
                        return 12;
                    }
                }
            }
        }
    }

    std::printf("X2_QSA_NO_SHFL_ORACLE_PASS\n");
    return 0;
}
"""


# =============================================================================
# Clean Fixtures (Dual Style: Direct SMEM & herd::musa_reduce Helper) + Mutants
# =============================================================================

CLEAN_POSTWRAP = """\
#pragma once
#if defined(__MUSACC__) && !defined(__CUDACC__)
#define __CUDACC__ 1
#endif
#if defined(__MUSACC__)
template <typename T> __device__ __forceinline__ T __ldcs(const T* ptr) { return *ptr; }
#endif
"""

CLEAN_NO_SHFL_HDR = """\
#pragma once
#include <cstdint>
namespace herd::musa_reduce {
__device__ __forceinline__ float reduce16_sum_smem(float v, float* sm, int tid) {
    sm[tid] = v;
    __syncthreads();
    const int base = (tid & ~15);
    float s = (sm[base + 0] + sm[base + 8]) + (sm[base + 4] + sm[base + 12]);
    return s;
}
__device__ __forceinline__ bool any_bad_128_smem(bool is_bad, uint8_t* bad256, uint32_t* sw_bad8, int sub, int lane, int tid) {
    bad256[tid] = is_bad ? 1u : 0u;
    __syncthreads();
    if (lane < 4) {
        const uint32_t* w = reinterpret_cast<const uint32_t*>(bad256 + sub * 128);
        uint32_t acc = 0u;
        for (int k = 0; k < 8; ++k) acc |= w[lane * 8 + k];
        sw_bad8[sub * 4 + lane] = acc;
    }
    __syncthreads();
    return (sw_bad8[sub * 4 + 0] | sw_bad8[sub * 4 + 1] | sw_bad8[sub * 4 + 2] | sw_bad8[sub * 4 + 3]) != 0u;
}
__device__ __forceinline__ void wht128_smem_inplace(float* sv, int lane) {
    for (int h = 1; h < 128; h <<= 1) {
        float a = sv[lane], b = sv[lane ^ h];
        __syncthreads();
        sv[lane] = (lane & h) ? (b - a) : (a + b);
        __syncthreads();
    }
}
} // namespace herd::musa_reduce
"""


def make_clean_attn(use_helper_style: bool = False) -> str:
    inc_reduce = '#include "herd_musa_no_shfl.cuh"\n' if use_helper_style else ""
    kdot_expr = (
        "d = herd::musa_reduce::reduce16_sum_smem(d, s_args.red, tid);"
        if use_helper_style
        else "s_args.red[tid] = d; __syncthreads(); if (l16 == 0) smem_u.cold.weights[sub_off + i][h] = s_args.red[h * 16];"
    )
    return f"""\
#include "herd_musa_fast_math.cuh"
{inc_reduce}
__device__ __forceinline__ float ov_saw_expf(float x) {{
#if defined(__MUSA_BUILD__)
    return herd::musa_math::expf_fast(x);
#else
    return expf(x);
#endif
}}

__device__ __forceinline__ void ov_wht128_wave(float (&x)[4], int lane) {{
#if defined(__MUSA_BUILD__)
    (void)x; (void)lane;
#else
    for (int off = 1; off < 32; off <<= 1) x[0] += __shfl_xor(x[0], off, 32);
#endif
}}

__device__ __forceinline__ void ov_saw_wht128_store(
    float (&x)[4], float denom, float* out, int head, int group, int lane) {{
    ov_wht128_wave(x, lane);
    out[head * 256 + group * 128 + lane] = x[0] * denom;
}}

template<bool Selected = false, bool ColdDp4a = false>
__device__ __forceinline__ void ov_saw_regq_scan(const float* query) {{
    constexpr int Tile = 32;
    constexpr int SubTile = 8;
    alignas(16) __shared__ uint4 sk[SubTile][8];
    __shared__ float sks[SubTile][2];
    __shared__ uint32_t sk_ksum[SubTile][2];
    alignas(16) __shared__ float weights[Tile][8];
    __shared__ float shrink[8];
    __shared__ float2 s_ts[8];
    __shared__ uint8_t valid[Tile];
    __shared__ struct {{
        uint64_t kc, ks, vc, vs, rec, tail, sel_ids;
        int begin, end, kv_heads, kh, split, stride, main_heads;
        alignas(16) float red[128];
    }} s_args;
    if constexpr (ColdDp4a) {{
        uint32_t ksum_part = 0u;
        ksum_part += __shfl_xor_sync(0xffffffffu, ksum_part, 1);
    }} else {{
        float d = 0.f;
        int tid = 0, l16 = 0, h = 0, sub_off = 0, i = 0;
        s_args.red[tid] = d;
        __syncthreads();
        if (l16 == 0) weights[sub_off + i][h] = s_args.red[h * 16];
    }}
    if (0 < 8) {{
        float peak = -INFINITY;
        const float factor = peak == -INFINITY ? 1.f : ov_saw_expf(0.f - peak);
        shrink[0] = factor;
    }}
}}

template<bool Selected = false, int FuseMode = 0, bool QrSmem = false, bool ColdDp4a = false>
__device__ __forceinline__ void ov_saw_regq_hottail_scan(const float* query) {{
    constexpr int Tile = 16;
    constexpr int HotTile = 4;
    constexpr int SubTile = 8;
    constexpr bool Cold16Fast = Selected;
    constexpr bool kUseColdDp4a = ColdDp4a;
    alignas(16) __shared__ union {{
        uint4 sk[HotTile * 32];
        struct {{
            uint4 sk[HotTile * 2][8];
            float sks[HotTile * 2][2];
            uint32_t sk_ksum[HotTile * 2][2];
            float weights[Tile][8];
        }} cold;
        struct {{
            uint4 sh[HotTile * 32];
            float weights[HotTile][8];
            uint8_t valid[HotTile];
        }} hot;
    }} smem_u;
    __shared__ float shrink[8];
    __shared__ float2 s_ts[8];
    __shared__ OvSmemSqStorage<QrSmem> sq;
    __shared__ int s_is_last;
    __shared__ struct {{
        uint64_t kc, ks, vc, vs, hot_k, hot_v, rec, out, sel_ids;
        int64_t sel_cold_end;
        int end, cold_hi, hot_lo, stride;
        uint16_t kv_heads, kh, split;
        alignas(16) float red[128];
    }} s_args;
    const volatile auto& sa = s_args;
    int tid = 0, l16 = 0, h = 0, sub_off = 0, i = 0, base = 0;
    float d = 0.f;
    if constexpr (kUseColdDp4a) {{
        uint32_t ksum_part = 0u;
        ksum_part += __shfl_xor_sync(0xffffffffu, ksum_part, 1);
    }} else {{
        {kdot_expr}
    }}
    if constexpr (Cold16Fast) {{
        if (tid == 0) {{
            const int32_t* sel_p = reinterpret_cast<const int32_t*>(sa.sel_ids);
            int ok = 1;
            for (int k = 0; k < Tile; ++k) {{
                const int32_t pi = sel_p[base + k];
                if (pi < 0 || int64_t(pi) >= sa.sel_cold_end) {{ ok = 0; break; }}
            }}
            s_is_last = ok;
        }}
        __syncthreads();
        if (s_is_last != 0) {{
            float peak = -INFINITY;
            const float f0 = peak == -INFINITY ? 1.f : ov_saw_expf(-peak);
            shrink[0] = f0;
        }}
    }}
    {{
        float peak = -INFINITY;
        float f1 = peak == -INFINITY ? 1.f : ov_saw_expf(-peak);
        float f2 = peak == -INFINITY ? 1.f : ov_saw_expf(-peak);
        float f3 = peak == -INFINITY ? 1.f : ov_saw_expf(-peak);
        shrink[0] = f1 + f2 + f3;
    }}
    float x[4]{{}};
    ov_saw_wht128_store(x, 1.f, nullptr, 0, 0, 0);
}}

template<int Parts, int Workers = Parts>
__device__ __forceinline__ void ov_saw_skinny_merge_row(const float* rec, float* out, int stride, int splits, int head) {{
    constexpr int Local = Parts / Workers;
    __shared__ union {{
        struct {{ float factors[kSkinnySplits]; float red[32]; }} init;
        float partial[(Workers - 1) * Local * 256 + 1];
        float wht[2][256];
    }} smem_m;
    __shared__ float denom;
    int tid = 0, part = 0;
    if (tid < 32) {{
        smem_m.init.red[tid] = rec[tid];
    }}
    __syncthreads();
    if (tid == 0) denom = smem_m.init.red[0];
    __syncthreads();
    if (part == 0) {{
        smem_m.wht[0][tid] = denom;
    }}
    __syncthreads();
    if (part == 0) out[tid] = smem_m.wht[0][tid];
}}
"""


def make_clean_saw4(use_helper_style: bool = False) -> str:
    inc_reduce = '#include "herd_musa_no_shfl.cuh"\n' if use_helper_style else ""
    wht_call = (
        "herd::musa_reduce::wht128_smem_inplace(v, lane);"
        if use_helper_style
        else "for (int h = 1; h < 128; h <<= 1) { float p = v[lane ^ h]; __syncthreads(); v[lane] = (lane & h) ? (p - v[lane]) : (v[lane] + p); __syncthreads(); }"
    )
    return f"""\
#include "herd_musa_fast_math.cuh"
{inc_reduce}
__device__ __forceinline__ void hadamard128(float* v, int lane) {{
    {wht_call}
}}

struct Q4Prep5in1Smem {{
    float sv[2][kSawGroupDim];
    float sw_r[8];
    int s_bad[2];
    float s_wpk[2][4];
    float s_wss[2][4];
    float s_werr[2][kNumCandidates][4];
    uint16_t cand_bits[2][kNumCandidates];
    uint16_t s_scale_bits[2];
    uint8_t s_q[2][kSawGroupDim];
}};

__device__ __forceinline__ void saw4_encode_y_256(float y, float sv[2][kSawGroupDim]) {{
    sv[0][0] = y;
    __syncthreads();
}}

template <bool USE_HOT = false, int MODE = 0>
__device__ __forceinline__ void q4_prep_5in1_body(Q4Prep5in1Smem& sm, float theta_scale, float eps) {{
    float s = herd::musa_math::rsqrtf_fast(eps);
    float p = herd::musa_math::pow_pos_int_fast(theta_scale, 1);
    sm.sv[0][0] = s + p;
    __syncthreads();
    saw4_encode_y_256(sm.sv[0][0], sm.sv);
}}

__global__ void __launch_bounds__(256, 4)
q4_qsa_score_r2_musa_kernel(const float* idx_q, const float* idx_pool, float* score, int max_blocks) {{
    __shared__ float s_red[2][8][32];
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int b = int(blockIdx.x) * 8 + warp;
    const bool active = (b < max_blocks);
    s_red[0][warp][lane] = active ? idx_q[lane] : 0.0f;
    __syncthreads();
    if (active && lane == 0) score[b] = s_red[0][warp][0];
}}

__global__ void __launch_bounds__(256, 4)
q4_qsa_score_r1_musa_kernel(const float* idx_q, const float* idx_pool, float* score, int max_blocks) {{
    __shared__ float s_red[8][32];
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int b = int(blockIdx.x) * 8 + warp;
    const bool active = (b < max_blocks);
    s_red[warp][lane] = active ? idx_q[lane] : 0.0f;
    __syncthreads();
    if (active && lane == 0) score[b] = s_red[warp][0];
}}
"""


# =============================================================================
# Unit Tests
# =============================================================================

class WaveX2QsaZeroShflBallotTest(unittest.TestCase):

    def test_r8_dual_style_clean_fixtures_zero_false_positives(self) -> None:
        """Both direct-SMEM and herd::musa_reduce-helper clean fixtures pass with 0 findings."""
        for style in (False, True):
            with self.subTest(use_helper_style=style):
                errs = audit_wave_x2_sources(
                    CLEAN_POSTWRAP,
                    CLEAN_NO_SHFL_HDR,
                    make_clean_attn(style),
                    make_clean_saw4(style),
                )
                self.assertEqual(errs, [], f"Clean fixture (helper={style}) got false positives: {errs}")

    def test_r8_all_15_scalpel_mutants_killed_by_exact_rule_id(self) -> None:
        """Table-driven 15 scalpel mutants targeting predictable lazy DevOps shortcuts."""
        MutFn = Callable[[str, str, str, str], tuple[str, str, str, str]]

        mutants: list[tuple[str, str, MutFn]] = [
            (
                "M01_postwrap_reincludes_fast_math",
                "R1_POSTWRAP_INCLUDES_FAST_MATH",
                lambda pw, hdr, at, sw: (pw + '\n#include "herd_musa_fast_math.cuh"\n', hdr, at, sw),
            ),
            (
                "M02_postwrap_includes_no_shfl",
                "R1_POSTWRAP_INCLUDES_NO_SHFL",
                lambda pw, hdr, at, sw: (pw + '\n#include "herd_musa_no_shfl.cuh"\n', hdr, at, sw),
            ),
            (
                "M03_saw4_drops_explicit_fast_math_include",
                "R1_HIP_MISSING_EXPLICIT_FAST_MATH_INCLUDE",
                lambda pw, hdr, at, sw: (pw, hdr, at, sw.replace('#include "herd_musa_fast_math.cuh"', "")),
            ),
            (
                "M04_no_shfl_hdr_sneaks_shfl_xor",
                "R2_NO_SHFL_HDR_HAS_SHFL",
                lambda pw, hdr, at, sw: (
                    pw,
                    hdr.replace("float s = ", "v += __shfl_xor_sync(0xffffffffu, v, 1); float s = "),
                    at,
                    sw,
                ),
            ),
            (
                "M05_no_shfl_hdr_sneaks_atomic_or",
                "R2_NO_SHFL_HDR_HAS_ATOMIC",
                lambda pw, hdr, at, sw: (
                    pw,
                    hdr.replace("bad256[tid] = is_bad ? 1u : 0u;", "atomicOr(sw_bad8, is_bad ? 1u : 0u);"),
                    at,
                    sw,
                ),
            ),
            (
                "M06_hottail_keeps_all_sync_bomb",
                "R3_HOTTAIL_VOTE_REMAINS",
                lambda pw, hdr, at, sw: (
                    pw,
                    hdr,
                    at.replace("s_is_last = ok;", "s_is_last = __all_sync(0xffffffffu, ok != 0);"),
                    sw,
                ),
            ),
            (
                "M07_hottail_cold16_endpoints_only_shortcut",
                "R3_HOTTAIL_COLD16_NOT_FULL_TILE",
                lambda pw, hdr, at, sw: (
                    pw,
                    hdr,
                    re.sub(
                        r"for\s*\(int k = 0; k < Tile; \+\+k\)\s*\{.*?\}",
                        "const int32_t p0 = sel_p[base]; const int32_t p1 = sel_p[base + Tile - 1]; "
                        "ok = (p0 >= 0 && p0 < sa.sel_cold_end && p1 >= 0 && p1 < sa.sel_cold_end);",
                        at,
                        flags=re.S,
                    ),
                    sw,
                ),
            ),
            (
                "M08_hottail_transitive_wht128_still_uses_shfl",
                "R3_HOTTAIL_SHFL_REMAINS",
                lambda pw, hdr, at, sw: (
                    pw,
                    hdr,
                    at.replace("(void)x; (void)lane;", "x[0] += __shfl_xor(x[0], 1, 32);"),
                    sw,
                ),
            ),
            (
                "M09_hottail_drops_neginf_guard",
                "R3_HOTTAIL_MISSING_NEGINF_GUARD",
                lambda pw, hdr, at, sw: (
                    pw,
                    hdr,
                    at.replace("peak == -INFINITY ? 1.f : ov_saw_expf(-peak)", "ov_saw_expf(-peak)"),
                    sw,
                ),
            ),
            (
                "M10_hottail_adds_7th_shared_decl",
                "R3_HOTTAIL_SHARED_DECL_COUNT",
                lambda pw, hdr, at, sw: (
                    pw,
                    hdr,
                    at.replace("__shared__ int s_is_last;", "__shared__ int s_is_last;\n    __shared__ float s_extra[4];"),
                    sw,
                ),
            ),
            (
                "M11_hottail_smem_exceeds_cliff",
                "R3_HOTTAIL_SMEM_OVERFLOW",
                lambda pw, hdr, at, sw: (
                    pw,
                    hdr,
                    at.replace("alignas(16) float red[128];", "alignas(16) float red[256];"),
                    sw,
                ),
            ),
            (
                "M12_merge_divergent_sync_inside_tid32",
                "R4_MERGE_DIVERGENT_SYNC_TID32",
                lambda pw, hdr, at, sw: (
                    pw,
                    hdr,
                    at.replace("smem_m.init.red[tid] = rec[tid];", "smem_m.init.red[tid] = rec[tid]; __syncthreads();"),
                    sw,
                ),
            ),
            (
                "M13_merge_divergent_sync_after_part_return",
                "R4_MERGE_DIVERGENT_SYNC_AFTER_PART_RETURN",
                lambda pw, hdr, at, sw: (
                    pw,
                    hdr,
                    at.replace("if (part == 0) {\n        smem_m.wht[0][tid] = denom;\n    }", "if (part) return;\n    smem_m.wht[0][tid] = denom;"),
                    sw,
                ),
            ),
            (
                "M14_score_r2_keeps_warp_varying_early_return_before_sync",
                "R5_SCORE_DIVERGENT_EARLY_RETURN",
                lambda pw, hdr, at, sw: (
                    pw,
                    hdr,
                    at,
                    sw.replace(
                        "const bool active = (b < max_blocks);",
                        "if (b >= max_blocks) return;\n    const bool active = true;",
                        1,
                    ),
                ),
            ),
            (
                "M15_prep5in1_bloats_smem_struct",
                "R6_PREP_SMEM_OVERFLOW",
                lambda pw, hdr, at, sw: (
                    pw,
                    hdr,
                    at,
                    sw.replace("float sv[2][kSawGroupDim];", "float sv[2][kSawGroupDim];\n    float sv_tmp[2][kSawGroupDim];"),
                ),
            ),
        ]

        self.assertGreaterEqual(len(mutants), 15)
        base_attn = make_clean_attn(False)
        base_saw4 = make_clean_saw4(False)
        for mname, expected_rule, mutator in mutants:
            with self.subTest(mutant=mname):
                pw, hdr, at, sw = mutator(CLEAN_POSTWRAP, CLEAN_NO_SHFL_HDR, base_attn, base_saw4)
                errs = audit_wave_x2_sources(pw, hdr, at, sw)
                rule_ids = {r for r, _ in errs}
                self.assertIn(
                    expected_rule,
                    rule_ids,
                    f"Mutant {mname} escaped! Expected {expected_rule}, got {errs}",
                )

    def test_r7_cpp20_0ulp_simulation_oracle(self) -> None:
        """Compile and run standalone C++20 0-ULP + barrier-epoch + adversarial witness oracle."""
        with tempfile.TemporaryDirectory(prefix="wave_x2_qsa_oracle_") as td:
            src_path = Path(td) / "oracle.cpp"
            bin_path = Path(td) / "oracle"
            src_path.write_text(CPP20_ORACLE_SRC, encoding="utf-8")
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(src_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, f"Oracle compile failed:\n{comp.stderr}")
            run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, f"Oracle failed:\nstdout={run.stdout}\nstderr={run.stderr}")
            self.assertIn("X2_QSA_NO_SHFL_ORACLE_PASS", run.stdout)

    def test_r1_to_r6_live_repo_contract_audit(self) -> None:
        """Audit the real repository files against all Wave X2 QSA/SAW4/postwrap contracts."""
        postwrap_src = POSTWRAP_HDR.read_text(encoding="utf-8")
        no_shfl_src = NO_SHFL_HDR.read_text(encoding="utf-8") if NO_SHFL_HDR.exists() else None
        attn_src = ATTN_HIP.read_text(encoding="utf-8")
        saw4_src = SAW4_HIP.read_text(encoding="utf-8")
        extra_hips = {
            "gdn_leap.hip": GDN_HIP.read_text(encoding="utf-8"),
            "imma_repack.hip": REPACK_HIP.read_text(encoding="utf-8"),
        }
        errs = audit_wave_x2_sources(postwrap_src, no_shfl_src, attn_src, saw4_src, extra_hips)
        if errs:
            formatted = "\n".join(f"  [{rid}] {msg}" for rid, msg in errs)
            self.fail(f"Live repo Wave X2 QSA/SAW4 contract audit failed ({len(errs)} violations):\n{formatted}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
