#!/usr/bin/env python3
"""Adversarial QA TDD RED Suite for Wave X2: Routed MoE + GR + Linear Hot Kernels
(0-shfl + 0-ballot + missed SFU SiLU/expf/rsqrtf + SMEM cliff + NoAlias + 256T C++20 Oracle).

Target files (audited read-only):
  - features/grouped-moe/src/imma_u4_experts.hip
  - features/grouped-moe/src/imma_repack.hip
  - features/musa-compat/include/herd_musa_no_shfl.cuh (if referenced)

Ordered Contract Requirements (R1..R4):
  R1 (`imma_u4_experts.hip` Tier-1 default hot kernels under `__MUSA_BUILD__=1, __MUSA_ARCH__=210`):
      - Explicit `#include "herd_musa_fast_math.cuh"` (and `"herd_musa_no_shfl.cuh"` if `herd::musa_reduce` is used).
      - ZERO `__shfl*` (direct OR transitive via local helpers) and ZERO `__ballot*` / `__all_sync` / `__any_sync` in:
          1. `imma_u4_route_top8_batch_kernel`                  (+ SFU `expf_fast`, no slow `__expf`/`expf`)
          2. `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel`    (+ SFU `sigmoidf_fast` / `expf_fast`, no slow `__expf`/`expf`)
          3. `imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel` (+ SFU `sigmoidf_fast`, no slow `__expf`/`expf`)
          4. `imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel`
          5. `imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel`
          6. `imma_u4_quant_h512_batch_kernel`
          7. `imma_quant_compact_mulsig_4096_kernel`            (+ SFU `sigmoidf_fast` / `expf_fast`, no slow `__expf`)
          8. `imma_quant_compact_mulsig_2048_kernel`            (+ SFU `sigmoidf_fast` / `expf_fast`, no slow `__expf`)
          9. `imma_quant_compact_gdn_scale_4096_kernel`         (+ SFU `rsqrtf_fast` + `sigmoidf_fast`/`expf_fast`, no slow `rsqrtf`/`expf`)
         10. `imma_u4_c64_prequant_256cta_rN_kernel`
         11. `imma_u4_c64_prequant_128cta_rN_kernel`
      - Static raw SMEM `<= 2,900 B` across all instantiated template parameters `R in {2, 4, 8}` (`<= 2,400 B` for
        `sm.sx`-union-reusing kernels: `gu_dedup`, `gu_subr2`, `prequant_256cta`, `prequant_128cta`).
      - Preserve `static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kMaxSlots` (and `sizeof(route)` on `down_dedup`).
      - ZERO signed `__dp4a(int, ...)` and ZERO global `atomic*` in target kernels.
      - NoAlias C99 §6.7.3.1 guard: never pass members of the same `union` to a helper taking `__restrict__` pointers.

  R2 (`imma_repack.hip` GR 4 kernels + `fast_quant` + `router_shgate` + `prequant_gdn_conv` + `mixed_preq` + `u8_prequant_128cta`):
      - ZERO `__shfl*` (direct OR transitive via local helpers such as `inline_quant_fp32_2048_r2_half0`/`r4_qtr0` or
        `imma_block_*`) and ZERO `__ballot*` / `__all_sync` / `__any_sync` in:
          1. `imma_gr_prep_norm_quant_kernel`
          2. `imma_gr_down_prequant_rN_kernel`
          3. `imma_gr_finish_lo_quant_kernel`                   (+ SFU `sigmoidf_fast`/`expf_fast`, no slow `__expf`)
          4. `imma_gr_up_gate_mean_128cta_rN_kernel`
          5. `fast_quant_compact_u8_kernel`
          6. `imma_u8_router_shgate_inline_rN_kernel`
          7. `imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel`
          8. `imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel`
          9. `imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel`
         10. `exec_c64_fw256_tile_2048_prequant_rN`
         11. `imma_u8_c64_prequant_128cta_rN_kernel`
      - Static raw SMEM `<= 2,900 B` for all target kernels, and strictly `<= 2,400 B` for `sm.sx`/`buf`-union-reusing
        kernels (`gr_down`, `gr_up`, `router_shgate`, `prequant_gdn_conv_{r2,rN,seqs4}`, `u8_prequant_128cta`, and
        `<= 352 B` own SMEM in helper `exec_c64_fw256_tile_2048_prequant_rN`).
      - Preserve `s_wmax`/`s_wsum` NoAlias safety (no same-union members passed to `__restrict__` parameters).

  R3 (Real host C++20 256-thread concurrent simulation oracle with GuardedSmem epoch barrier-race detector):
      - Compiled with `g++ -std=c++20 -O2 -Wall -Wextra -Werror`.
      - Table-driven Constrained Combinatorial Testing (CCT) verifying bit-exact parity against warp-shuffle references:
          (a) 0-shfl `route_top8` (tie-break lowest expert id, -0/+0, equal scores, huge negatives, floor, n_expert<256, NaN masking).
          (b) 0-shfl `u4_quant_h512` (pair16 pack + amax + sum, zero row, impulse corners, ties-to-even, back-to-back WAR).
          (c) 0-shfl `reduce4_u32` + `block256_max`/`sum_u`/`sum_f` + `gr_finish_lo` 4B byte-pack (hc_lr=256/128, zero, saturation).

  R4 (Meta-QA self-audit):
      - 2 heterogeneous legal C++ clean fixtures -> 0 false positives.
      - 17 single-fault adversarial Scalpel Mutants -> 100% killed by exact expected rule ID.
      - Live repository contract audit.

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x2_moe_gr_zero_shfl_sfu_test.py -v
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
U4_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
NO_SHFL_HDR = REPO_ROOT / "features" / "musa-compat" / "include" / "herd_musa_no_shfl.cuh"

SMEM_HARD_MAX_B = 2900
SMEM_UNION_REUSE_MAX_B = 2400
EXEC_HELPER_OWN_SMEM_MAX_B = 352


# =============================================================================
# Section 1: C++ Comment Stripper, Preprocessor Branch Slicer & AST Helpers
# =============================================================================

def strip_comments(src: str) -> str:
    """Strip // and /* */ comments while preserving string literals and newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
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


def _eval_pp_expr(expr: str, macros: Dict[str, Optional[int]]) -> Optional[bool]:
    """Evaluate simple `#if` / `#elif` expressions over known MUSA/CUDA/HIP macros."""
    s = expr.strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        if name not in macros:
            return f"__UNK_{name}__"
        return "1" if macros[name] is not None else "0"

    s = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)", repl_defined, s)
    if "__UNK_" in s:
        return None
    for k, v in macros.items():
        s = re.sub(rf"\b{re.escape(k)}\b", str(0 if v is None else v), s)
    if re.search(r"\b[A-Za-z_]\w*\b", s):
        return None
    py_expr = s.replace("&&", " and ").replace("||", " or ")
    py_expr = re.sub(r"!(?!=)", " not ", py_expr)
    try:
        return bool(eval(py_expr, {"__builtins__": {}}, {}))
    except Exception:
        return None


def preprocess_view(src: str, macros: Dict[str, Optional[int]]) -> str:
    """Keep active lines for the given macro environment; keep unknown guards conservatively."""
    out: List[str] = []
    # Stack frame: [known_cond, currently_active, any_branch_taken]
    stack: List[List[bool]] = []
    for line in src.splitlines(keepends=True):
        s = line.strip()
        if s.startswith("#ifdef "):
            name = s[7:].strip().split()[0]
            if name in macros:
                act = macros[name] is not None
                stack.append([True, act, act])
            else:
                stack.append([False, True, True])
            out.append("\n")
            continue
        if s.startswith("#ifndef "):
            name = s[8:].strip().split()[0]
            if name in macros:
                act = macros[name] is None
                stack.append([True, act, act])
            else:
                stack.append([False, True, True])
            out.append("\n")
            continue
        if re.match(r"^#if\b", s):
            val = _eval_pp_expr(s[3:], macros)
            if val is not None:
                stack.append([True, val, val])
            else:
                stack.append([False, True, True])
            out.append("\n")
            continue
        if re.match(r"^#elif\b", s):
            if stack and stack[-1][0]:
                if stack[-1][2]:
                    stack[-1][1] = False
                else:
                    val = _eval_pp_expr(s[5:], macros)
                    if val is None:
                        stack[-1] = [False, True, True]
                    else:
                        stack[-1][1] = val
                        if val:
                            stack[-1][2] = True
            out.append("\n")
            continue
        if re.match(r"^#else\b", s):
            if stack and stack[-1][0]:
                stack[-1][1] = not stack[-1][2]
                stack[-1][2] = True
            out.append("\n")
            continue
        if re.match(r"^#endif\b", s):
            if stack:
                stack.pop()
            out.append("\n")
            continue
        if all(f[1] for f in stack):
            out.append(line)
        else:
            out.append("\n")
    return "".join(out)


def find_matching_brace(s: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    for i in range(open_idx, len(s)):
        ch = s[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_all_function_defs(src: str, name: str) -> List[Tuple[str, str]]:
    """Return all (params_text, body_text_with_braces) definitions named `name` (handles overloads)."""
    out: List[Tuple[str, str]] = []
    pat = re.compile(rf"(?<![\w:]){re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix = src[line_start : m.start()].strip()
        if prefix.startswith(("return", "if", "for", "while", "else", "switch")):
            continue
        if re.search(r"[=;,+*\-/&|?:(\[]\s*$", prefix):
            continue
        paren_open = m.end() - 1
        paren_close = find_matching_brace(src, paren_open, "(", ")")
        if paren_close < 0:
            continue
        j = paren_close + 1
        tail = src[j : min(len(src), j + 160)]
        m_brace = re.match(r"\s*(?:noexcept\s*|const\s*|->\s*[^{;]+)?\{", tail)
        if not m_brace:
            continue
        brace_open = j + m_brace.end() - 1
        brace_close = find_matching_brace(src, brace_open, "{", "}")
        if brace_close < 0:
            continue
        out.append((src[paren_open + 1 : paren_close], src[brace_open : brace_close + 1]))
    return out


def index_all_functions(src: str) -> Dict[str, List[Tuple[str, str]]]:
    """Index all top-level/namespace function definitions (including overloads & __launch_bounds__) for call-graph audits."""
    funcs: Dict[str, List[Tuple[str, str]]] = {}
    pat = re.compile(
        r"(?:__global__|__device__|__forceinline__|static\s+inline|inline)\b"
        r"(?:[^;{()]*?__launch_bounds__\s*\([^)]*\))?"
        r"[^;{()]*?\b([A-Za-z_]\w*)\s*\("
    )
    for m in pat.finditer(src):
        name = m.group(1)
        if name in ("if", "for", "while", "switch", "static_assert", "__launch_bounds__", "alignas"):
            continue
        paren_open = m.end() - 1
        paren_close = find_matching_brace(src, paren_open, "(", ")")
        if paren_close < 0:
            continue
        j = paren_close + 1
        tail = src[j : min(len(src), j + 120)]
        m_brace = re.match(r"\s*(?:noexcept\s*|const\s*|->\s*[^{;]+)?\{", tail)
        if not m_brace:
            continue
        brace_open = j + m_brace.end() - 1
        brace_close = find_matching_brace(src, brace_open, "{", "}")
        if brace_close < 0:
            continue
        entry = (src[paren_open + 1 : paren_close], src[brace_open : brace_close + 1])
        funcs.setdefault(name, []).append(entry)
    return funcs


def collect_transitive_callees(
    root_name: str,
    root_body: str,
    funcs: Dict[str, List[Tuple[str, str]]],
    extra_funcs: Optional[Dict[str, List[Tuple[str, str]]]] = None,
) -> List[Tuple[str, str]]:
    """Return list of (callee_name, body) reachable from `root_body` inside local + header helpers."""
    merged: Dict[str, List[Tuple[str, str]]] = {k: list(v) for k, v in funcs.items()}
    if extra_funcs:
        for k, v in extra_funcs.items():
            merged.setdefault(k, []).extend(v)
    visited: Set[str] = {root_name}
    queue: List[str] = [root_body]
    callees: List[Tuple[str, str]] = []
    call_re = re.compile(r"(?:[A-Za-z_]\w*::)*([A-Za-z_]\w*)\s*(?:<[^;{}()]*>)?\s*\(")
    while queue:
        body = queue.pop(0)
        for cm in call_re.finditer(body):
            cname = cm.group(1)
            if cname in merged and cname not in visited:
                visited.add(cname)
                for _, cbody in merged[cname]:
                    queue.append(cbody)
                    callees.append((cname, cbody))
    return callees


# =============================================================================
# Section 2: Recursive Static __shared__ Memory Size Estimator
# =============================================================================

PRIMITIVE_SIZES: Dict[str, int] = {
    "bool": 1,
    "char": 1,
    "signed char": 1,
    "unsigned char": 1,
    "int8_t": 1,
    "uint8_t": 1,
    "short": 2,
    "unsigned short": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "__half": 2,
    "half": 2,
    "int": 4,
    "unsigned": 4,
    "unsigned int": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "float": 4,
    "long long": 8,
    "unsigned long long": 8,
    "int64_t": 8,
    "uint64_t": 8,
    "double": 8,
    "size_t": 8,
    "uintptr_t": 8,
    "float2": 8,
    "int2": 8,
    "uint2": 8,
    "float4": 16,
    "int4": 16,
    "uint4": 16,
}


def _align_up(v: int, align: int) -> int:
    return ((v + align - 1) // align) * align


def _eval_int_expr(expr: str, env: Dict[str, int]) -> int:
    s = expr.strip()
    s = re.sub(r"sizeof\s*\(\s*([^)]+)\s*\)", lambda m: str(_type_size(m.group(1), env)), s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    # Handle C++ ternary `cond ? a : b` recursively
    if "?" in s and ":" in s:
        q = s.find("?")
        c = s.rfind(":")
        cond_v = _eval_int_expr(s[:q], env)
        return _eval_int_expr(s[q + 1 : c], env) if cond_v else _eval_int_expr(s[c + 1 :], env)
    for k, v in sorted(env.items(), key=lambda kv: -len(kv[0])):
        s = re.sub(rf"\b{re.escape(k)}\b", str(v), s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    s = s.replace("/", "//")
    return int(eval(s, {"__builtins__": {}}, {}))


def _type_size(type_str: str, env: Dict[str, int]) -> int:
    t = re.sub(r"\b(?:const|volatile|__restrict__|restrict)\b", "", type_str).strip()
    t = re.sub(r"\s+", " ", t)
    if "*" in t:
        return 8
    if t in PRIMITIVE_SIZES:
        return PRIMITIVE_SIZES[t]
    return 4


def _measure_block_bytes(block: str, is_union: bool, env: Dict[str, int]) -> Tuple[int, int]:
    """Return (size_bytes, align_bytes) for a struct/union body inside `{ ... }`."""
    inner = block[1:-1]
    i = 0
    n = len(inner)
    total = 0
    max_align = 1

    while i < n:
        while i < n and inner[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        # Handle nested `alignas(N)? (struct|union) ... { ... } var[dims];`
        m_comp = re.match(
            r"(?:alignas\s*\(\s*([^)]+)\s*\)\s*)?(struct|union)\s*(?:[A-Za-z_]\w*\s*)?\{",
            inner[i:],
        )
        if m_comp:
            explicit_align = _eval_int_expr(m_comp.group(1), env) if m_comp.group(1) else 1
            sub_union = m_comp.group(2) == "union"
            open_b = i + m_comp.end() - 1
            close_b = find_matching_brace(inner, open_b, "{", "}")
            if close_b < 0:
                break
            sub_sz, sub_al = _measure_block_bytes(inner[open_b : close_b + 1], sub_union, env)
            sub_al = max(sub_al, explicit_align)
            semi = inner.find(";", close_b + 1)
            if semi < 0:
                semi = n
            decl_tail = inner[close_b + 1 : semi]
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", decl_tail):
                mult *= max(1, _eval_int_expr(dm.group(1), env))
            field_sz = _align_up(sub_sz, sub_al) * mult
            max_align = max(max_align, sub_al)
            if is_union:
                total = max(total, field_sz)
            else:
                total = _align_up(total, sub_al) + field_sz
            i = semi + 1
            continue

        semi = inner.find(";", i)
        if semi < 0:
            break
        stmt = inner[i:semi].strip()
        i = semi + 1
        if not stmt or stmt.startswith(("static_assert", "constexpr", "using", "typedef")):
            continue
        m_al = re.match(r"alignas\s*\(\s*([^)]+)\s*\)\s*(.*)", stmt, re.S)
        explicit_align = 1
        if m_al:
            explicit_align = _eval_int_expr(m_al.group(1), env)
            stmt = m_al.group(2).strip()
        # Split comma-separated declarators like `float a[8], b[8]`
        # Find base type up to first identifier before `[` or `,` or end
        m_base = re.match(
            r"^((?:const\s+|volatile\s+|unsigned\s+|signed\s+|long\s+)*[A-Za-z_]\w*(?:\s*\*)*)\s+(.*)$",
            stmt,
        )
        if not m_base:
            continue
        base_t = m_base.group(1).strip()
        rest = m_base.group(2).strip()
        for part in rest.split(","):
            part = part.strip()
            if not part:
                continue
            decl_head = part.split("[", 1)[0]
            ptr_count = decl_head.count("*")
            elem_sz = 8 if ptr_count > 0 else _type_size(base_t, env)
            elem_al = max(explicit_align, min(16, elem_sz))
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", part):
                mult *= max(1, _eval_int_expr(dm.group(1), env))
            field_sz = elem_sz * mult
            max_align = max(max_align, elem_al)
            if is_union:
                total = max(total, field_sz)
            else:
                total = _align_up(total, elem_al) + field_sz
    return _align_up(total, max_align), max_align


def estimate_kernel_smem_bytes(body: str, template_env: Dict[str, int]) -> int:
    """Recursively sum all `__shared__` declarations inside a kernel body for a template instantiation."""
    env = dict(template_env)
    # Extract local `constexpr int name = expr;` bindings in order
    for cm in re.finditer(r"\bconstexpr\s+(?:int|unsigned|size_t)\s+(\w+)\s*=\s*([^;]+);", body):
        k, expr = cm.group(1), cm.group(2)
        try:
            env[k] = _eval_int_expr(expr, env)
        except Exception:
            pass

    total = 0
    pos = 0
    sh_re = re.compile(r"(?:alignas\s*\(\s*([^)]+)\s*\)\s*)?__shared__\b")
    while True:
        m = sh_re.search(body, pos)
        if not m:
            break
        start = m.end()
        explicit_align = _eval_int_expr(m.group(1), env) if m.group(1) else 1
        rest = body[start:]
        m_comp = re.match(r"\s*(?:alignas\s*\(\s*([^)]+)\s*\)\s*)?(struct|union)\s*(?:[A-Za-z_]\w*\s*)?\{", rest)
        if m_comp:
            if m_comp.group(1):
                explicit_align = max(explicit_align, _eval_int_expr(m_comp.group(1), env))
            is_u = m_comp.group(2) == "union"
            open_b = start + m_comp.end() - 1
            close_b = find_matching_brace(body, open_b, "{", "}")
            if close_b < 0:
                break
            sz, al = _measure_block_bytes(body[open_b : close_b + 1], is_u, env)
            al = max(al, explicit_align)
            semi = body.find(";", close_b + 1)
            if semi < 0:
                semi = len(body)
            tail = body[close_b + 1 : semi]
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", tail):
                mult *= max(1, _eval_int_expr(dm.group(1), env))
            total = _align_up(total, al) + _align_up(sz, al) * mult
            pos = semi + 1
            continue

        semi = body.find(";", start)
        if semi < 0:
            break
        stmt = body[start:semi].strip()
        sz, al = _measure_block_bytes("{" + stmt + ";}", False, env)
        al = max(al, explicit_align)
        total = _align_up(total, al) + sz
        pos = semi + 1
    return total


# =============================================================================
# Section 3: NoAlias (__restrict__ + Same-Union Member) Static Detector
# =============================================================================

def detect_restrict_union_noalias_ub(
    src_clean: str,
    funcs: Dict[str, List[Tuple[str, str]]],
    target_kernels: Sequence[str],
) -> List[str]:
    """Detect C99 §6.7.3.1 NoAlias UB: passing two members of the same `__shared__ union`
    into a helper whose corresponding pointer parameters carry `__restrict__` / `restrict`."""
    # Map helper_name -> list of sets of parameter indices carrying __restrict__ across overloads
    restrict_params: Dict[str, List[Set[int]]] = {}
    for fname, overloads in funcs.items():
        for params_txt, _ in overloads:
            idxs: Set[int] = set()
            for pi, p in enumerate(params_txt.split(",")):
                if re.search(r"\b(?:__restrict__|__restrict|restrict)\b", p):
                    idxs.add(pi)
            if len(idxs) >= 2:
                restrict_params.setdefault(fname, []).append(idxs)

    issues: List[str] = []
    for kname in target_kernels:
        if kname not in funcs:
            continue
        for _, body in funcs[kname]:
            union_vars: Set[str] = set()
            for um in re.finditer(r"__shared__\s+union\s*(?:[A-Za-z_]\w*\s*)?\{", body):
                ob = um.end() - 1
                cb = find_matching_brace(body, ob, "{", "}")
                if cb < 0:
                    continue
                semi = body.find(";", cb + 1)
                if semi < 0:
                    continue
                m_var = re.match(r"\s*([A-Za-z_]\w*)", body[cb + 1 : semi])
                if m_var:
                    union_vars.add(m_var.group(1))
            if not union_vars:
                continue
            for fname, r_idxs_list in restrict_params.items():
                for cm in re.finditer(rf"(?<![\w:]){re.escape(fname)}\s*(?:<[^;{{}}()]*>)?\s*\(", body):
                    po = cm.end() - 1
                    pc = find_matching_brace(body, po, "(", ")")
                    if pc < 0:
                        continue
                    args = _split_top_level_args(body[po + 1 : pc])
                    for r_idxs in r_idxs_list:
                        seen_union_bases: Dict[str, List[str]] = {}
                        for ai in r_idxs:
                            if ai >= len(args):
                                continue
                            a = args[ai].strip()
                            m_mem = re.match(r"^(?:&\s*)?([A-Za-z_]\w*)\s*\.\s*([A-Za-z_]\w*)", a)
                            if m_mem and m_mem.group(1) in union_vars:
                                seen_union_bases.setdefault(m_mem.group(1), []).append(a)
                        for uvar, members in seen_union_bases.items():
                            if len(members) >= 2:
                                issues.append(
                                    f"{kname} passes aliased union `{uvar}` members ({', '.join(members)}) "
                                    f"to `__restrict__` parameters of `{fname}`"
                                )
    return issues


def _split_top_level_args(arg_text: str) -> List[str]:
    args: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in arg_text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    if cur or args:
        args.append("".join(cur).strip())
    return args


# =============================================================================
# Section 4: Contract Spec Tables & Unified Auditor (R1 + R2)
# =============================================================================

@dataclass(frozen=True)
class KernelContract:
    name: str
    r_values: Tuple[int, ...]
    smem_limit: int
    union_reuse: bool = False
    forbid_slow_exp: bool = False
    require_sfu_exp: bool = False
    forbid_slow_rsqrt: bool = False
    require_sfu_rsqrt: bool = False
    require_sti_assert: Optional[str] = None  # "s_ti_u" or "route"
    forbid_signed_dp4a: bool = True
    forbid_global_atomic: bool = True
    is_helper: bool = False
    # Wave X3.5 (CF-06b): <=32 CTA kernels (1 CTA/Cluster, contention-free on MTT S80)
    # may use __shfl_xor_sync while still strictly forbidding __shfl_down*/__shfl_up*/ballot.
    allow_low_cta_shfl_xor: bool = False


U4_KERNEL_CONTRACTS: Tuple[KernelContract, ...] = (
    KernelContract(
        "imma_u4_route_top8_batch_kernel",
        r_values=(1,),
        smem_limit=SMEM_HARD_MAX_B,
        forbid_slow_exp=True,
        require_sfu_exp=True,
    ),
    KernelContract(
        "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel",
        r_values=(2, 4, 8),
        smem_limit=SMEM_UNION_REUSE_MAX_B,
        union_reuse=True,
        forbid_slow_exp=True,
        require_sfu_exp=True,
        require_sti_assert="s_ti_u",
    ),
    KernelContract(
        "imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel",
        r_values=(4, 8),
        smem_limit=SMEM_UNION_REUSE_MAX_B,
        union_reuse=True,
        forbid_slow_exp=True,
        require_sfu_exp=True,
        require_sti_assert="s_ti_u",
    ),
    KernelContract(
        "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel",
        r_values=(2, 4, 8),
        smem_limit=SMEM_HARD_MAX_B,
        require_sti_assert="route",
    ),
    KernelContract(
        "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel",
        r_values=(4, 8),
        smem_limit=SMEM_HARD_MAX_B,
        require_sti_assert="s_ti_u",
    ),
    KernelContract(
        "imma_u4_quant_h512_batch_kernel",
        r_values=(1,),
        smem_limit=SMEM_HARD_MAX_B,
    ),
    KernelContract(
        "imma_quant_compact_mulsig_4096_kernel",
        r_values=(1,),
        smem_limit=SMEM_HARD_MAX_B,
        forbid_slow_exp=True,
        require_sfu_exp=True,
    ),
    KernelContract(
        "imma_quant_compact_mulsig_2048_kernel",
        r_values=(1,),
        smem_limit=SMEM_HARD_MAX_B,
        forbid_slow_exp=True,
        require_sfu_exp=True,
    ),
    KernelContract(
        "imma_quant_compact_gdn_scale_4096_kernel",
        r_values=(1,),
        smem_limit=SMEM_HARD_MAX_B,
        forbid_slow_exp=True,
        require_sfu_exp=True,
        forbid_slow_rsqrt=True,
        require_sfu_rsqrt=True,
    ),
    KernelContract(
        "imma_u4_c64_prequant_256cta_rN_kernel",
        r_values=(2, 4, 8),
        smem_limit=SMEM_UNION_REUSE_MAX_B,
        union_reuse=True,
    ),
    KernelContract(
        "imma_u4_c64_prequant_128cta_rN_kernel",
        r_values=(2, 4, 8),
        smem_limit=SMEM_UNION_REUSE_MAX_B,
        union_reuse=True,
    ),
)

REPACK_KERNEL_CONTRACTS: Tuple[KernelContract, ...] = (
    KernelContract(
        "imma_gr_prep_norm_quant_kernel",
        r_values=(1,),
        smem_limit=SMEM_HARD_MAX_B,
        allow_low_cta_shfl_xor=True,  # CF-06b: 8-CTA (1 CTA/Cluster contention-free)
    ),
    KernelContract(
        "imma_gr_down_prequant_rN_kernel",
        r_values=(2, 4, 8),
        smem_limit=SMEM_UNION_REUSE_MAX_B,
        union_reuse=True,
    ),
    KernelContract(
        "imma_gr_finish_lo_quant_kernel",
        r_values=(1,),
        smem_limit=SMEM_HARD_MAX_B,
        forbid_slow_exp=True,
        require_sfu_exp=True,
        allow_low_cta_shfl_xor=True,  # CF-06b: 2-CTA (1 CTA/Cluster contention-free)
    ),
    KernelContract(
        "imma_gr_up_gate_mean_128cta_rN_kernel",
        r_values=(2, 4, 8),
        smem_limit=SMEM_UNION_REUSE_MAX_B,
        union_reuse=True,
    ),
    KernelContract(
        "fast_quant_compact_u8_kernel",
        r_values=(1,),
        smem_limit=SMEM_HARD_MAX_B,
        allow_low_cta_shfl_xor=True,  # CF-06b: 2-CTA (1 CTA/Cluster contention-free)
    ),
    KernelContract(
        "imma_u8_router_shgate_inline_rN_kernel",
        r_values=(2, 4),
        smem_limit=SMEM_UNION_REUSE_MAX_B,
        union_reuse=True,
        allow_low_cta_shfl_xor=True,  # CF-06b: 32-CTA (1 CTA/Cluster contention-free)
    ),
    KernelContract(
        "imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel",
        r_values=(2,),
        smem_limit=SMEM_UNION_REUSE_MAX_B,
        union_reuse=True,
    ),
    KernelContract(
        "imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel",
        r_values=(3, 4),
        smem_limit=SMEM_UNION_REUSE_MAX_B,
        union_reuse=True,
    ),
    KernelContract(
        "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel",
        r_values=(4, 8),
        smem_limit=SMEM_UNION_REUSE_MAX_B,
        union_reuse=True,
    ),
    KernelContract(
        "exec_c64_fw256_tile_2048_prequant_rN",
        r_values=(2, 4, 8),
        smem_limit=EXEC_HELPER_OWN_SMEM_MAX_B,
        union_reuse=True,
        is_helper=True,
    ),
    KernelContract(
        "imma_u8_c64_prequant_128cta_rN_kernel",
        r_values=(2, 4, 8),
        smem_limit=SMEM_UNION_REUSE_MAX_B,
        union_reuse=True,
    ),
)

SHFL_RE = re.compile(r"\b__shfl(?:_xor|_down|_up)?(?:_sync)?\b")
SHFL_NON_XOR_RE = re.compile(r"\b__shfl(?!_xor(?:_sync)?\b)\w*\b")
BALLOT_RE = re.compile(r"\b(?:__ballot_sync|__ballot|__all_sync|__any_sync)\b")
ATOMIC_RE = re.compile(r"\batomic(?:Add|Or|And|Xor|Min|Max|CAS|Exch|Inc|Dec)\s*\(")
SIGNED_DP4A_RE = re.compile(
    r"\b__dp4a\s*\(\s*(?:static_cast\s*<\s*(?:int|int32_t)\s*>|\(\s*(?:int|int32_t)\s*\)|int32_t\s*\(|int\s*\()"
)
SLOW_EXP_RE = re.compile(r"(?<![\w:])(?:__expf|expf)\s*\(")
SLOW_RSQRT_RE = re.compile(r"(?<![\w:])rsqrtf\s*\(")
SFU_EXP_RE = re.compile(r"\bherd::musa_math::(?:sigmoidf_fast|expf_fast|exp2f_fast)\s*\(")
SFU_RSQRT_RE = re.compile(r"\bherd::musa_math::rsqrtf_fast\s*\(")


def audit_wave_x2_moe_gr(
    u4_src: str,
    repack_src: str,
    no_shfl_hdr_src: Optional[str] = None,
) -> List[Tuple[str, str]]:
    """Return list of (rule_id, detail) violations across R1 and R2."""
    errs: List[Tuple[str, str]] = []
    musa_macros: Dict[str, Optional[int]] = {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
        "__MUSACC__": 1,
        "__CUDACC__": 1,
        "__HIPCC__": None,
        "__CUDA_ARCH__": 610,
    }

    u4_pp = strip_comments(preprocess_view(u4_src, musa_macros))
    rp_pp = strip_comments(preprocess_view(repack_src, musa_macros))
    hdr_funcs: Dict[str, List[Tuple[str, str]]] = {}
    if no_shfl_hdr_src:
        hdr_pp = strip_comments(preprocess_view(no_shfl_hdr_src, musa_macros))
        hdr_funcs = index_all_functions(hdr_pp)

    # --- R1 header includes for imma_u4_experts.hip ---
    if not re.search(r'#\s*include\s*["<][^">]*herd_musa_fast_math\.cuh[">]', u4_pp):
        errs.append(("R1_U4_MISSING_FAST_MATH_INCLUDE", "imma_u4_experts.hip missing explicit #include \"herd_musa_fast_math.cuh\""))
    if "herd::musa_reduce" in u4_pp and not re.search(r'#\s*include\s*["<][^">]*herd_musa_no_shfl\.cuh[">]', u4_pp):
        errs.append(("R1_U4_MISSING_NO_SHFL_INCLUDE", "imma_u4_experts.hip uses herd::musa_reduce without #include \"herd_musa_no_shfl.cuh\""))
    if "herd::musa_reduce" in rp_pp and not re.search(r'#\s*include\s*["<][^">]*herd_musa_no_shfl\.cuh[">]', rp_pp):
        errs.append(("R2_REPACK_MISSING_NO_SHFL_INCLUDE", "imma_repack.hip uses herd::musa_reduce without #include \"herd_musa_no_shfl.cuh\""))

    u4_funcs = index_all_functions(u4_pp)
    rp_funcs = index_all_functions(rp_pp)

    def _audit_suite(
        prefix: str,
        src_pp: str,
        funcs: Dict[str, List[Tuple[str, str]]],
        contracts: Sequence[KernelContract],
    ) -> None:
        for kc in contracts:
            defns = extract_all_function_defs(src_pp, kc.name)
            if defns:
                funcs[kc.name] = defns
            else:
                defns = funcs.get(kc.name)
            if not defns:
                errs.append((f"{prefix}_KERNEL_MISSING", f"{kc.name} definition missing in MUSA view"))
                continue

            shfl_pat = SHFL_NON_XOR_RE if kc.allow_low_cta_shfl_xor else SHFL_RE
            for ov_idx, (_, body) in enumerate(defns):
                tag = kc.name if len(defns) == 1 else f"{kc.name}[overload#{ov_idx}]"

                # Direct shfl / ballot checks (CF-06b: <=32 CTA kernels may use __shfl_xor_sync only)
                if shfl_pat.search(body):
                    errs.append((f"{prefix}_KERNEL_SHFL_REMAINS", f"{tag} directly calls forbidden __shfl* under MUSA"))
                if BALLOT_RE.search(body):
                    errs.append((f"{prefix}_BALLOT_FORBIDDEN", f"{tag} directly calls __ballot/__all/__any_sync under MUSA"))

                # Transitive shfl / ballot checks across local & header helpers
                for callee_name, callee_body in collect_transitive_callees(kc.name, body, funcs, hdr_funcs):
                    if shfl_pat.search(callee_body):
                        errs.append((
                            f"{prefix}_TRANSITIVE_SHFL_REMAINS",
                            f"{tag} transitively calls forbidden __shfl* via `{callee_name}`",
                        ))
                    if BALLOT_RE.search(callee_body):
                        errs.append((
                            f"{prefix}_BALLOT_FORBIDDEN",
                            f"{tag} transitively calls ballot/vote via `{callee_name}`",
                        ))

                # Slow math / SFU checks
                if kc.forbid_slow_exp and SLOW_EXP_RE.search(body):
                    errs.append((f"{prefix}_SLOW_MATH_REMAINS", f"{tag} still calls slow __expf()/expf() under MUSA"))
                if kc.require_sfu_exp and not SFU_EXP_RE.search(body):
                    errs.append((f"{prefix}_SFU_MATH_MISSING", f"{tag} missing herd::musa_math::sigmoidf_fast/expf_fast"))
                if kc.forbid_slow_rsqrt and SLOW_RSQRT_RE.search(body):
                    errs.append((f"{prefix}_SLOW_MATH_REMAINS", f"{tag} still calls slow rsqrtf() under MUSA"))
                if kc.require_sfu_rsqrt and not SFU_RSQRT_RE.search(body):
                    errs.append((f"{prefix}_SFU_MATH_MISSING", f"{tag} missing herd::musa_math::rsqrtf_fast"))

                # Signed __dp4a & global atomics
                if kc.forbid_signed_dp4a and SIGNED_DP4A_RE.search(body):
                    errs.append((f"{prefix}_SIGNED_DP4A_FORBIDDEN", f"{tag} contains signed __dp4a cast"))
                if kc.forbid_global_atomic and ATOMIC_RE.search(body):
                    errs.append((f"{prefix}_GLOBAL_ATOMIC_FORBIDDEN", f"{tag} contains forbidden atomic*()"))

                # static_assert(sizeof(s_ti_u|route) == sizeof(int32_t) * kMaxSlots)
                if kc.require_sti_assert:
                    pat_sa = rf"static_assert\s*\(\s*sizeof\s*\(\s*{re.escape(kc.require_sti_assert)}\s*\)\s*==\s*sizeof\s*\(\s*int32_t\s*\)\s*\*\s*kMaxSlots"
                    if not re.search(pat_sa, body):
                        errs.append((
                            f"{prefix}_STI_ASSERT_MISSING",
                            f"{tag} missing static_assert(sizeof({kc.require_sti_assert}) == sizeof(int32_t) * kMaxSlots)",
                        ))

                # Recursive static SMEM budget across all R instantiations
                for r_val in kc.r_values:
                    env = {
                        "R": r_val,
                        "V_HEADS": 32,
                        "kSubR": 2 if ("subr2" in kc.name or r_val == 2) else 4,
                        "kMaxSlots": r_val * 8,
                        "kSxWords": 512,
                        "kStride": 256 if r_val == 2 else (128 if r_val == 4 else 64),
                        "k_p": 8 if r_val == 2 else (4 if r_val == 4 else 2),
                        "SPLIT_SP": 0,
                        "FULL_SMEM": 0,
                        "IS_U4": 0,
                        "SPLIT_SM": 0,
                        "U2": 0,
                        "PF_META": 0,
                        "EPI64": 0,
                        "SPLIT_PROJ": 0,
                        "LPT_2TILE": 0,
                        "LOW_VGPR": 0,
                    }
                    est = estimate_kernel_smem_bytes(body, env)
                    if est > kc.smem_limit:
                        rule = (
                            f"{prefix}_UNION_SMEM_EXCEEDED"
                            if (prefix == "R2_REPACK" and kc.union_reuse)
                            else f"{prefix}_SMEM_BUDGET_EXCEEDED"
                        )
                        errs.append((
                            rule,
                            f"{tag}<R={r_val}> static raw SMEM {est} B > {kc.smem_limit} B",
                        ))

    _audit_suite("R1_U4", u4_pp, u4_funcs, U4_KERNEL_CONTRACTS)
    _audit_suite("R2_REPACK", rp_pp, rp_funcs, REPACK_KERNEL_CONTRACTS)

    # NoAlias (__restrict__ + same-union member) audit on both files
    for msg in detect_restrict_union_noalias_ub(u4_pp, u4_funcs, [k.name for k in U4_KERNEL_CONTRACTS]):
        errs.append(("R1_NOALIAS_RESTRICT_UNION_UB", msg))
    for msg in detect_restrict_union_noalias_ub(rp_pp, rp_funcs, [k.name for k in REPACK_KERNEL_CONTRACTS]):
        errs.append(("R2_NOALIAS_RESTRICT_UNION_UB", msg))

    return errs


# =============================================================================
# Section 5: Clean Heterogeneous Fixtures (Style A & Style B) + 17 Scalpel Mutants
# =============================================================================

CLEAN_U4_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"
#include "herd_musa_no_shfl.cuh"

__device__ __forceinline__ float u4_block_max_256_smem(float v, float* s256) {
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s256[tid] = fmaxf(s256[tid], s256[tid + off]);
        __syncthreads();
    }
    return s256[0];
}

__device__ __forceinline__ uint32_t u4_block_sum_256_smem(uint32_t v, uint32_t* s256) {
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s256[tid] += s256[tid + off];
        __syncthreads();
    }
    return s256[0];
}

__device__ __forceinline__ void u4_quant_h512_256t(
    const float* __restrict__ h_row_ptr, uint32_t* __restrict__ sh,
    float* s_red_f, uint32_t* s_red_u, int tid, float& out_hsc, uint32_t& out_hsu) {
    out_hsc = u4_block_max_256_smem(h_row_ptr[tid], s_red_f);
    __syncthreads();
    out_hsu = u4_block_sum_256_smem(uint32_t(tid), s_red_u);
    if ((tid & 1) == 0) sh[tid >> 1] = 0x80808080u;
}

__global__ void __launch_bounds__(256, 4)
imma_u4_route_top8_batch_kernel(const float* __restrict__ rl, int n_expert,
                                int32_t* __restrict__ d_ids, float* __restrict__ d_wts) {
    __shared__ uint64_t s_k[256];
    __shared__ int32_t s_ti[8];
    __shared__ float s_tv[8];
    __shared__ float s_e[8];
    const int tid = int(threadIdx.x);
    s_k[tid] = 0ULL;
    __syncthreads();
    if (tid < 8) s_e[tid] = herd::musa_math::expf_fast(s_tv[tid] - s_tv[0]);
    d_ids[tid & 7] = s_ti[tid & 7];
    d_wts[tid & 7] = s_e[tid & 7];
}

template <int R, bool HAS_SHARED, bool INLINE_TOP8, bool SPLIT_PROJ = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel(float* out_base) {
    constexpr int kSubR = (R == 2) ? 2 : 4;
    constexpr int kSxWords = 512;
    constexpr int kMaxSlots = R * 8;
    __shared__ union {
        uint32_t sx[kSxWords];
        uint32_t red[256];
        struct { unsigned int sp_g[kSubR * 32]; unsigned int sp_u[kSubR * 32]; } sp;
    } sm;
    alignas(8) __shared__ union { int32_t ids[kMaxSlots]; } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kMaxSlots, "GU routing scratch must not grow");
    unsigned int ag0 = __dp4a(sm.sx[0], sm.sx[1], 0u);
    sm.red[0] = ag0;
    float gv = float(sm.red[0]), uv = 1.0f;
    out_base[0] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
}

template <int R, bool HAS_SHARED, bool SPLIT_PROJ = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel(float* out_base) {
    constexpr int kSubR = 2;
    constexpr int kSxWords = 512;
    constexpr int kMaxSlots = R * 8;
    __shared__ union {
        uint32_t sx[kSxWords];
        uint32_t red[256];
        struct { unsigned int sp_g[kSubR * 32]; unsigned int sp_u[kSubR * 32]; } sp;
    } sm;
    alignas(8) __shared__ union { int32_t ids[kMaxSlots]; } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kMaxSlots, "GU routing scratch must not grow");
    float gv = float(sm.red[0]), uv = 1.0f;
    out_base[0] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
}

template <int R, bool HAS_SHARED, bool SERIAL_TILE = false, bool PREQUANT_H = false>
__global__ void __launch_bounds__(256, R == 2 ? 4 : 3)
imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(const float* h_buf) {
    constexpr int kSubR = (R == 2) ? 2 : 4;
    constexpr int kMaxSlots = R * 8;
    alignas(8) __shared__ union { int32_t ids[kMaxSlots]; } route;
    static_assert(sizeof(route) == sizeof(int32_t) * kMaxSlots, "DOWN routing scratch must not grow");
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_red_f[64];
    __shared__ uint32_t s_red_u[64];
    float hsc = 0.0f; uint32_t hsu = 0u;
    u4_quant_h512_256t(h_buf, sh, s_red_f, s_red_u, 0, hsc, hsu);
}

template <int R, bool HAS_SHARED, bool SERIAL_TILE = false, bool PREQUANT_H = false>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel(const float* h_buf) {
    constexpr int kSubR = 2;
    constexpr int kMaxSlots = R * 8;
    alignas(8) __shared__ union { int32_t ids[kMaxSlots]; } s_ti_u;
    static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kMaxSlots, "DOWN routing scratch must not grow");
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_red_f[128];
    __shared__ uint32_t s_red_u[128];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];
    float hsc = 0.0f; uint32_t hsu = 0u;
    u4_quant_h512_256t(h_buf, sh, s_red_f, s_red_u, 0, hsc, hsu);
}

__global__ void __launch_bounds__(256, 4)
imma_u4_quant_h512_batch_kernel(const float* h_buf) {
    __shared__ uint32_t sh_tmp[128];
    __shared__ float s_red_f[256];
    __shared__ uint32_t s_red_u[256];
    float hsc = 0.0f; uint32_t hsu = 0u;
    u4_quant_h512_256t(h_buf, sh_tmp, s_red_f, s_red_u, 0, hsc, hsu);
}

__global__ void __launch_bounds__(512, 2)
imma_quant_compact_mulsig_4096_kernel(float* out, float v) {
    __shared__ union { float f[256]; uint32_t u[256]; } red;
    red.f[0] = herd::musa_math::sigmoidf_fast(v);
    out[0] = red.f[0];
}

__global__ void __launch_bounds__(256, 4)
imma_quant_compact_mulsig_2048_kernel(float* out, float v) {
    __shared__ union { float f[256]; uint32_t u[256]; } red;
    red.f[0] = herd::musa_math::sigmoidf_fast(v);
    out[0] = red.f[0];
}

template <bool APPLY_GATE = false, int V_HEADS = 32>
__global__ void __launch_bounds__(256, 4)
imma_quant_compact_gdn_scale_4096_kernel(float* out, float x, float z) {
    __shared__ union { float f[256]; uint32_t u[256]; } red;
    const float inv = herd::musa_math::rsqrtf_fast(x);
    const float sg = herd::musa_math::sigmoidf_fast(z);
    red.f[0] = inv * sg;
    out[0] = red.f[0];
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_256cta_rN_kernel(float* out) {
    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    constexpr int k_p = kStride >> 5;
    __shared__ union { uint32_t sx[512]; uint32_t red[256]; unsigned int sr_a[R][k_p * 8]; } sm;
    out[0] = float(sm.red[0]);
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_prequant_128cta_rN_kernel(float* out) {
    __shared__ union { uint32_t sx[512]; uint32_t red[256]; unsigned int sr_a[R][64]; } sm;
    out[0] = float(sm.red[0]);
}
#endif
"""

CLEAN_REPACK_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"
#include "herd_musa_no_shfl.cuh"

__device__ __forceinline__ float imma_block_max_256_smem(float v, float* s256) {
    s256[0] = v; __syncthreads(); return s256[0];
}
__device__ __forceinline__ uint32_t imma_block_sum_u_256_smem(uint32_t v, uint32_t* s256) {
    s256[0] = v; __syncthreads(); return s256[0];
}
__device__ __forceinline__ float imma_block_sum_f_256_smem(float v, float* s256) {
    s256[0] = v; __syncthreads(); return s256[0];
}

__device__ __forceinline__ void inline_quant_fp32_2048_r2_half0(
    const float* x, int rows, uint32_t* sx) {
    sx[0] = uint32_t(rows) + uint32_t(x[0]);
}
__device__ __forceinline__ void inline_quant_fp32_2048_r4_qtr0(
    const float* x, int rows, uint32_t* sx) {
    sx[0] = uint32_t(rows) + uint32_t(x[0]);
}

template <bool FROM_Q81>
__global__ void __launch_bounds__(256, 4)
fast_quant_compact_u8_kernel(float* out) {
    __shared__ union { float f[256]; uint32_t u[256]; } red;
    out[0] = imma_block_max_256_smem(1.0f, red.f);
    __syncthreads();
    out[1] = float(imma_block_sum_u_256_smem(1u, red.u));
}

template <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_prep_norm_quant_kernel(float* out) {
    __shared__ union { float f[256]; uint32_t u[256]; } red;
    __shared__ float s_wm[16];
    out[0] = imma_block_max_256_smem(s_wm[0], red.f);
    __syncthreads();
    out[1] = float(imma_block_sum_u_256_smem(1u, red.u));
}

template <int R, bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_prequant_rN_kernel(float* out) {
    __shared__ union { uint32_t sx[512]; unsigned int sr_a[R][64]; } sm;
    __shared__ unsigned int sr_w[64];
    out[0] = float(sm.sx[0] + sr_w[0]);
}

__global__ void __launch_bounds__(256, 4)
imma_gr_finish_lo_quant_kernel(float* out, float v) {
    __shared__ union { float f[256]; uint32_t u[256]; uint8_t b[256]; } red;
    const float y = v * herd::musa_math::sigmoidf_fast(v);
    out[0] = imma_block_max_256_smem(y, red.f);
    __syncthreads();
    red.b[0] = 128u;
    out[1] = float(imma_block_sum_u_256_smem(128u, red.u));
}

template <int R, bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_rN_kernel(float* out) {
    __shared__ union { uint32_t s_lo[R * 64]; uint32_t red[256]; float s_mix[R * 64]; } buf;
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];
    out[0] = float(buf.red[0]) + s_lo_sc[0] + float(s_lo_su[0]);
}

template <int R>
__device__ __forceinline__ void
exec_c64_fw256_tile_2048_prequant_rN(uint32_t* sx, float* y) {
    sx[0] += sx[1];
    y[0] = float(sx[0]);
}

__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel(float* out) {
    __shared__ union { uint32_t sx[512]; uint32_t red[256]; float sv[2][64]; } sm;
    out[0] = float(sm.red[0]);
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_rN_kernel(float* out) {
    __shared__ union { uint32_t sx[512]; uint32_t red[256]; float sv[4][64]; } sm;
    out[0] = float(sm.red[0]);
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel(float* out) {
    __shared__ union { uint32_t sx[512]; uint32_t red[256]; float sv[R][64]; } sm;
    out[0] = float(sm.red[0]);
}

template <bool SHGATE_BF16, int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_inline_rN_kernel(const float* xn, float* out) {
    __shared__ union { float sf[256]; uint32_t sx[512]; unsigned int sr[R * 64]; } sm;
    out[0] = imma_block_sum_f_256_smem(xn[0], sm.sf);
    inline_quant_fp32_2048_r2_half0(xn, R, sm.sx);
    inline_quant_fp32_2048_r4_qtr0(xn, R, sm.sx);
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_c64_prequant_128cta_rN_kernel(float* out) {
    __shared__ union { uint32_t sx[512]; uint32_t red[256]; unsigned int sr_a[R][64]; } sm;
    out[0] = float(sm.red[0]);
}
#endif
"""

# Heterogeneous Style B: uses explicit expf_fast / rcpf_fast, half-fold 128-slot SMEM, and separate arrays
CLEAN_U4_STYLE_B = CLEAN_U4_STYLE_A.replace(
    '#include "herd_musa_no_shfl.cuh"\n', ""
).replace(
    "herd::musa_math::sigmoidf_fast(v)",
    "herd::musa_math::rcpf_fast(1.0f + herd::musa_math::expf_fast(-v))",
).replace(
    "herd::musa_math::sigmoidf_fast(z)",
    "herd::musa_math::rcpf_fast(1.0f + herd::musa_math::expf_fast(-z))",
)

CLEAN_REPACK_STYLE_B = CLEAN_REPACK_STYLE_A.replace(
    '#include "herd_musa_no_shfl.cuh"\n', ""
).replace(
    "v * herd::musa_math::sigmoidf_fast(v)",
    "v * herd::musa_math::rcpf_fast(1.0f + herd::musa_math::expf_fast(-v))",
)


def build_scalpel_mutants() -> List[Tuple[str, str, str, str]]:
    """Return list of (mutant_id, expected_rule_id, mutated_u4, mutated_repack)."""
    u4 = CLEAN_U4_STYLE_A
    rp = CLEAN_REPACK_STYLE_A
    muts: List[Tuple[str, str, str, str]] = [
        (
            "M01_u4_missing_fast_math_include",
            "R1_U4_MISSING_FAST_MATH_INCLUDE",
            u4.replace('#include "herd_musa_fast_math.cuh"\n', ""),
            rp,
        ),
        (
            "M02_route_top8_direct_shfl",
            "R1_U4_KERNEL_SHFL_REMAINS",
            u4.replace("s_k[tid] = 0ULL;", "s_k[tid] = __shfl_xor_sync(0xffffffffu, 1u, 1);"),
            rp,
        ),
        (
            "M03_route_top8_slow_expf",
            "R1_U4_SLOW_MATH_REMAINS",
            u4.replace(
                "s_e[tid] = herd::musa_math::expf_fast(s_tv[tid] - s_tv[0]);",
                "s_e[tid] = __expf(s_tv[tid] - s_tv[0]);",
            ),
            rp,
        ),
        (
            "M04_gu_dedup_slow_silu_expf",
            "R1_U4_SLOW_MATH_REMAINS",
            u4.replace(
                "out_base[0] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;",
                "out_base[0] = (gv / (1.0f + __expf(-gv))) * uv;",
                1,
            ),
            rp,
        ),
        (
            "M05_gu_subr2_hidden_shfl",
            "R1_U4_KERNEL_SHFL_REMAINS",
            u4.replace(
                "float gv = float(sm.red[0]), uv = 1.0f;\n    out_base[0] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;\n}\n\ntemplate <int R, bool HAS_SHARED, bool SERIAL_TILE",
                "float gv = __shfl_xor_sync(0xffffffffu, float(sm.red[0]), 1), uv = 1.0f;\n    out_base[0] = (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;\n}\n\ntemplate <int R, bool HAS_SHARED, bool SERIAL_TILE",
            ),
            rp,
        ),
        (
            "M06_down_dedup_transitive_shfl_via_helper",
            "R1_U4_TRANSITIVE_SHFL_REMAINS",
            u4.replace(
                "if ((tid & 1) == 0) sh[tid >> 1] = 0x80808080u;",
                "const uint32_t m = __shfl_xor_sync(0xffffffffu, 0x8080u, 1); if ((tid & 1) == 0) sh[tid >> 1] = m;",
            ),
            rp,
        ),
        (
            "M07_down_subr2_drop_sti_static_assert",
            "R1_U4_STI_ASSERT_MISSING",
            u4.replace(
                'static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kMaxSlots, "DOWN routing scratch must not grow");',
                "// removed static_assert",
            ),
            rp,
        ),
        (
            "M08_gdn_scale_slow_rsqrtf",
            "R1_U4_SLOW_MATH_REMAINS",
            u4.replace(
                "const float inv = herd::musa_math::rsqrtf_fast(x);",
                "const float inv = rsqrtf(x);",
            ),
            rp,
        ),
        (
            "M09_u4_prequant_256cta_smem_blowup",
            "R1_U4_SMEM_BUDGET_EXCEEDED",
            u4.replace(
                "__shared__ union { uint32_t sx[512]; uint32_t red[256]; unsigned int sr_a[R][k_p * 8]; } sm;",
                "__shared__ union { uint32_t sx[512]; unsigned int sr_a[R][k_p * 8]; } sm;\n    __shared__ uint32_t extra_red[256];",
            ),
            rp,
        ),
        (
            "M10_u4_gu_signed_dp4a",
            "R1_U4_SIGNED_DP4A_FORBIDDEN",
            u4.replace(
                "unsigned int ag0 = __dp4a(sm.sx[0], sm.sx[1], 0u);",
                "unsigned int ag0 = __dp4a(static_cast<int>(sm.sx[0]), static_cast<int>(sm.sx[1]), 0);",
            ),
            rp,
        ),
        (
            "M11_u4_down_global_atomic",
            "R1_U4_GLOBAL_ATOMIC_FORBIDDEN",
            u4.replace(
                "u4_quant_h512_256t(h_buf, sh, s_red_f, s_red_u, 0, hsc, hsu);",
                "atomicAdd(s_red_u, 1u); u4_quant_h512_256t(h_buf, sh, s_red_f, s_red_u, 0, hsc, hsu);",
                1,
            ),
            rp,
        ),
        (
            "M12_u4_noalias_restrict_union_ub",
            "R1_NOALIAS_RESTRICT_UNION_UB",
            u4.replace(
                "float* s_red_f, uint32_t* s_red_u, int tid,",
                "float* __restrict__ s_red_f, uint32_t* __restrict__ s_red_u, int tid,",
            ).replace(
                "__shared__ float s_red_f[256];\n    __shared__ uint32_t s_red_u[256];\n    float hsc = 0.0f; uint32_t hsu = 0u;\n    u4_quant_h512_256t(h_buf, sh_tmp, s_red_f, s_red_u, 0, hsc, hsu);",
                "__shared__ union { float wmax[256]; uint32_t wsum[256]; } rw;\n    float hsc = 0.0f; uint32_t hsu = 0u;\n    u4_quant_h512_256t(h_buf, sh_tmp, rw.wmax, rw.wsum, 0, hsc, hsu);",
            ),
            rp,
        ),
        (
            "M13_repack_gr_finish_lo_slow_expf",
            "R2_REPACK_SLOW_MATH_REMAINS",
            u4,
            rp.replace(
                "const float y = v * herd::musa_math::sigmoidf_fast(v);",
                "const float y = v / (1.0f + __expf(-v));",
            ),
        ),
        (
            "M14_repack_router_transitive_shfl",
            "R2_REPACK_TRANSITIVE_SHFL_REMAINS",
            u4,
            rp.replace(
                "sx[0] = uint32_t(rows) + uint32_t(x[0]);",
                "sx[0] = __shfl_down_sync(0xffffffffu, uint32_t(rows), 1) + uint32_t(x[0]);",
                1,
            ),
        ),
        (
            "M15_repack_gr_down_union_smem_exceeded",
            "R2_REPACK_UNION_SMEM_EXCEEDED",
            u4,
            rp.replace(
                "__shared__ unsigned int sr_w[64];",
                "__shared__ unsigned int sr_w[64];\n    __shared__ uint32_t extra_red[256];",
            ),
        ),
        (
            "M16_repack_gdn_conv_ballot",
            "R2_REPACK_BALLOT_FORBIDDEN",
            u4,
            rp.replace(
                "imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel(float* out) {\n    __shared__ union { uint32_t sx[512]; uint32_t red[256]; float sv[2][64]; } sm;\n    out[0] = float(sm.red[0]);",
                "imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel(float* out) {\n    __shared__ union { uint32_t sx[512]; uint32_t red[256]; float sv[2][64]; } sm;\n    out[0] = float(__ballot_sync(0xffffffffu, sm.red[0] != 0u));",
            ),
        ),
        (
            "M17_repack_noalias_restrict_union_ub",
            "R2_NOALIAS_RESTRICT_UNION_UB",
            u4,
            rp.replace(
                "__device__ __forceinline__ float imma_block_max_256_smem(float v, float* s256)",
                "__device__ __forceinline__ float imma_pair_bad(float* __restrict__ a, uint32_t* __restrict__ b) { return a[0] + float(b[0]); }\n"
                "__device__ __forceinline__ float imma_block_max_256_smem(float v, float* s256)",
            ).replace(
                "out[0] = imma_block_max_256_smem(s_wm[0], red.f);",
                "out[0] = imma_pair_bad(red.f, red.u) + imma_block_max_256_smem(s_wm[0], red.f);",
            ),
        ),
    ]
    return muts


# =============================================================================
# Section 6: Real Host C++20 256-Thread Concurrent Oracle with GuardedSmem
# =============================================================================

CPP20_ORACLE_SRC = r"""
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

static inline uint32_t f2u(float x) { return std::bit_cast<uint32_t>(x); }
static inline float u2f(uint32_t u) { return std::bit_cast<float>(u); }

static inline int float2int_rn(float x) {
    // IEEE-754 round-to-nearest-even matching CUDA/MUSA __float2int_rn.
    return static_cast<int>(std::nearbyintf(x));
}

// Epoch-tracked GuardedSmem: fails loudly on any same-epoch RAW or WAR hazard
// across distinct threads (proves no omitted __syncthreads() in 0-shfl algorithms).
template <typename T, size_t N>
struct GuardedSmem {
    std::array<T, N> data{};
    std::array<int, N> write_epoch{};
    std::array<int, N> write_tid{};
    std::array<int, N> read_epoch{};
    std::array<int, N> read_tid{};
    int epoch = 1;

    void reset() {
        data.fill(T{});
        write_epoch.fill(0);
        write_tid.fill(-1);
        read_epoch.fill(0);
        read_tid.fill(-1);
        epoch = 1;
    }

    void barrier() { ++epoch; }

    void write(size_t idx, T val, int tid) {
        if (idx >= N) { std::fprintf(stderr, "SMEM OOB write %zu\n", idx); std::abort(); }
        if (write_epoch[idx] == epoch && write_tid[idx] != tid) {
            std::fprintf(stderr, "SMEM WAW race idx=%zu t1=%d t2=%d ep=%d\n", idx, write_tid[idx], tid, epoch);
            std::abort();
        }
        if (read_epoch[idx] == epoch && read_tid[idx] != tid) {
            std::fprintf(stderr, "SMEM WAR race idx=%zu r_tid=%d w_tid=%d ep=%d\n", idx, read_tid[idx], tid, epoch);
            std::abort();
        }
        data[idx] = val;
        write_epoch[idx] = epoch;
        write_tid[idx] = tid;
    }

    T read(size_t idx, int tid) {
        if (idx >= N) { std::fprintf(stderr, "SMEM OOB read %zu\n", idx); std::abort(); }
        if (write_epoch[idx] == epoch && write_tid[idx] != tid) {
            std::fprintf(stderr, "SMEM RAW race idx=%zu w_tid=%d r_tid=%d ep=%d\n", idx, write_tid[idx], tid, epoch);
            std::abort();
        }
        read_epoch[idx] = epoch;
        read_tid[idx] = tid;
        return data[idx];
    }
};

// --- Reference warp-shuffle primitives (bit-exact mp_21 model) ---
template <typename T, typename Op>
void ref_warp_xor_reduce(std::array<T, 256>& v, int width, Op op) {
    for (int off = width >> 1; off > 0; off >>= 1) {
        auto snap = v;
        for (int t = 0; t < 256; ++t) v[t] = op(snap[t], snap[t ^ off]);
    }
}

static inline uint32_t sortable_u32(float v) {
    // NaN guard: map NaN to lowest key (0u) so NaN can never hijack Top-8.
    if (std::isnan(v)) return 0u;
    const uint32_t u = f2u(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// ============================================================================
// Oracle 1: 0-shfl route_top8 vs shuffle reference
// ============================================================================
struct RouteOut {
    std::array<int32_t, 8> ids{};
    std::array<float, 8> wts{};
};

RouteOut ref_route_top8(const std::vector<float>& logits, int n_expert) {
    std::array<float, 256> v0; v0.fill(-3.4e38f);
    std::array<uint64_t, 256> k0; k0.fill(0ULL);
    for (int tid = 0; tid < 256; ++tid) {
        if (tid < n_expert && !std::isnan(logits[tid])) {
            v0[tid] = logits[tid];
            k0[tid] = (uint64_t(sortable_u32(v0[tid])) << 32) | uint32_t(255 - tid);
        }
    }
    auto mx2 = [](uint64_t a, uint64_t b) { return a > b ? a : b; };
    std::array<int32_t, 8> s_ti{};
    std::array<float, 8> s_tv{};
    for (int j = 0; j < 8; ++j) {
        auto best = k0;
        ref_warp_xor_reduce(best, 32, mx2);
        std::array<uint64_t, 8> wb{};
        for (int w = 0; w < 8; ++w) wb[w] = best[w * 32];
        const uint64_t win = mx2(mx2(mx2(wb[0], wb[1]), mx2(wb[2], wb[3])),
                                 mx2(mx2(wb[4], wb[5]), mx2(wb[6], wb[7])));
        const int win_id = 255 - int(win & 0xFFu);
        s_ti[j] = win_id;
        s_tv[j] = v0[win_id];
        k0[win_id] = 0ULL;
    }
    std::array<float, 8> e{};
    for (int i = 0; i < 8; ++i) e[i] = std::exp(s_tv[i] - s_tv[0]);
    const float sum = ((e[0] + e[1]) + (e[2] + e[3])) + ((e[4] + e[5]) + (e[6] + e[7]));
    const float denom = std::fmax(sum, 6.103515625e-5f);
    RouteOut out;
    out.ids = s_ti;
    for (int i = 0; i < 8; ++i) out.wts[i] = e[i] / denom;
    return out;
}

RouteOut smem_route_top8(const std::vector<float>& logits, int n_expert) {
    GuardedSmem<uint64_t, 256> s_k; s_k.reset();
    std::array<float, 256> v0; v0.fill(-3.4e38f);
    std::array<uint64_t, 256> k0; k0.fill(0ULL);
    for (int tid = 0; tid < 256; ++tid) {
        if (tid < n_expert && !std::isnan(logits[tid])) {
            v0[tid] = logits[tid];
            k0[tid] = (uint64_t(sortable_u32(v0[tid])) << 32) | uint32_t(255 - tid);
        }
    }
    auto mx2 = [](uint64_t a, uint64_t b) { return a > b ? a : b; };
    std::array<int32_t, 8> s_ti{};
    std::array<float, 8> s_tv{};
    for (int j = 0; j < 8; ++j) {
        for (int tid = 0; tid < 256; ++tid) s_k.write(tid, k0[tid], tid);
        s_k.barrier();
        for (int off = 128; off > 0; off >>= 1) {
            std::array<uint64_t, 128> tmp{};
            for (int tid = 0; tid < off; ++tid) {
                tmp[tid] = mx2(s_k.read(tid, tid), s_k.read(tid + off, tid));
            }
            s_k.barrier();
            for (int tid = 0; tid < off; ++tid) s_k.write(tid, tmp[tid], tid);
            s_k.barrier();
        }
        const uint64_t win = s_k.read(0, 0);
        const int win_id = 255 - int(win & 0xFFu);
        s_ti[j] = win_id;
        s_tv[j] = v0[win_id];
        k0[win_id] = 0ULL;
        s_k.barrier();
    }
    std::array<float, 8> e{};
    for (int i = 0; i < 8; ++i) e[i] = std::exp(s_tv[i] - s_tv[0]);
    const float sum = ((e[0] + e[1]) + (e[2] + e[3])) + ((e[4] + e[5]) + (e[6] + e[7]));
    const float denom = std::fmax(sum, 6.103515625e-5f);
    RouteOut out;
    out.ids = s_ti;
    for (int i = 0; i < 8; ++i) out.wts[i] = e[i] / denom;
    return out;
}

// ============================================================================
// Oracle 2: 0-shfl u4_quant_h512 vs shuffle reference (with GuardedSmem WAR check)
// ============================================================================
struct Quant512Out {
    std::array<uint32_t, 128> sh{};
    float hsc = 0.0f;
    uint32_t hsu = 0u;
};

Quant512Out ref_quant_h512(const std::array<float, 512>& row) {
    std::array<float, 256> am{};
    for (int t = 0; t < 256; ++t) am[t] = std::fmax(std::fabs(row[2 * t]), std::fabs(row[2 * t + 1]));
    auto am_r = am;
    ref_warp_xor_reduce(am_r, 32, [](float a, float b) { return std::fmax(a, b); });
    float row_amax = std::fmax(
        std::fmax(std::fmax(am_r[0], am_r[32]), std::fmax(am_r[64], am_r[96])),
        std::fmax(std::fmax(am_r[128], am_r[160]), std::fmax(am_r[192], am_r[224])));
    Quant512Out out;
    out.hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    std::array<uint32_t, 256> pair16{}, lsum{};
    for (int t = 0; t < 256; ++t) {
        if (row_amax > 0.0f) {
            int q0 = std::max(-127, std::min(127, float2int_rn(row[2 * t] * hinv)));
            int q1 = std::max(-127, std::min(127, float2int_rn(row[2 * t + 1] * hinv)));
            uint32_t u0 = uint32_t(q0 + 128), u1 = uint32_t(q1 + 128);
            pair16[t] = u0 | (u1 << 8);
            lsum[t] = u0 + u1;
        } else {
            pair16[t] = 0x8080u;
            lsum[t] = 256u;
        }
    }
    for (int t = 0; t < 256; t += 2) out.sh[t >> 1] = pair16[t] | (pair16[t + 1] << 16);
    ref_warp_xor_reduce(lsum, 32, [](uint32_t a, uint32_t b) { return a + b; });
    out.hsu = ((lsum[0] + lsum[32]) + (lsum[64] + lsum[96])) +
              ((lsum[128] + lsum[160]) + (lsum[192] + lsum[224]));
    return out;
}

Quant512Out smem_quant_h512(const std::array<float, 512>& row,
                            GuardedSmem<float, 256>& s_f,
                            GuardedSmem<uint32_t, 256>& s_u) {
    // Stage 1: block256 max (exact parity tree: 32-lane subtrees then 8-warp tree)
    for (int t = 0; t < 256; ++t) {
        s_f.write(t, std::fmax(std::fabs(row[2 * t]), std::fabs(row[2 * t + 1])), t);
    }
    s_f.barrier();
    std::array<float, 8> wmax{};
    for (int w = 0; w < 8; ++w) {
        std::array<float, 32> lv{};
        for (int i = 0; i < 32; ++i) lv[i] = s_f.read(w * 32 + i, w);
        for (int off = 16; off > 0; off >>= 1) {
            for (int i = 0; i < off; ++i) lv[i] = std::fmax(lv[i], lv[i + off]);
        }
        wmax[w] = lv[0];
    }
    s_f.barrier();
    float row_amax = std::fmax(
        std::fmax(std::fmax(wmax[0], wmax[1]), std::fmax(wmax[2], wmax[3])),
        std::fmax(std::fmax(wmax[4], wmax[5]), std::fmax(wmax[6], wmax[7])));

    Quant512Out out;
    out.hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    std::array<uint32_t, 256> lsum{};
    for (int t = 0; t < 256; ++t) {
        uint32_t p16 = 0x8080u;
        uint32_t ls = 256u;
        if (row_amax > 0.0f) {
            int q0 = std::max(-127, std::min(127, float2int_rn(row[2 * t] * hinv)));
            int q1 = std::max(-127, std::min(127, float2int_rn(row[2 * t + 1] * hinv)));
            uint32_t u0 = uint32_t(q0 + 128), u1 = uint32_t(q1 + 128);
            p16 = u0 | (u1 << 8);
            ls = u0 + u1;
        }
        s_u.write(t, p16, t);
        lsum[t] = ls;
    }
    s_u.barrier();
    for (int t = 0; t < 256; t += 2) {
        out.sh[t >> 1] = s_u.read(t, t) | (s_u.read(t + 1, t) << 16);
    }
    s_u.barrier();
    for (int t = 0; t < 256; ++t) s_u.write(t, lsum[t], t);
    s_u.barrier();
    std::array<uint32_t, 8> wsum{};
    for (int w = 0; w < 8; ++w) {
        uint32_t acc = 0u;
        for (int i = 0; i < 32; ++i) acc += s_u.read(w * 32 + i, w);
        wsum[w] = acc;
    }
    s_u.barrier();
    out.hsu = ((wsum[0] + wsum[1]) + (wsum[2] + wsum[3])) +
              ((wsum[4] + wsum[5]) + (wsum[6] + wsum[7]));
    return out;
}

// ============================================================================
// Oracle 3: reduce4_u32 + block256_sum_f + gr_finish_lo 4B byte-pack
// ============================================================================
bool check_reduce4_and_block256_and_bytepack() {
    GuardedSmem<uint32_t, 256> s_u;
    GuardedSmem<float, 256> s_f;
    GuardedSmem<uint8_t, 256> s_b;

    // (a) reduce4_u32: 64 groups x 4 lanes
    std::array<uint32_t, 256> vals{};
    for (int t = 0; t < 256; ++t) vals[t] = uint32_t((t * 2654435761u) >> 12) + ((t & 3) == 3 ? 0x100000u : 0u);
    auto ref4 = vals;
    ref_warp_xor_reduce(ref4, 4, [](uint32_t a, uint32_t b) { return a + b; });
    s_u.reset();
    for (int t = 0; t < 256; ++t) s_u.write(t, vals[t], t);
    s_u.barrier();
    for (int g = 0; g < 64; ++g) {
        const int b = g * 4;
        uint32_t got = (s_u.read(b, b) + s_u.read(b + 1, b)) + (s_u.read(b + 2, b) + s_u.read(b + 3, b));
        if (got != ref4[b]) {
            std::fprintf(stderr, "reduce4 mismatch grp=%d got=%u ref=%u\n", g, got, ref4[b]);
            return false;
        }
    }

    // (b) block256_sum_f: 0-ULP bit-exact parity across positive/negative cancellation + subnormals
    const std::array<int, 4> modes = {0, 1, 2, 3};
    for (int mode : modes) {
        std::array<float, 256> fv{};
        for (int t = 0; t < 256; ++t) {
            if (mode == 0) fv[t] = float((t % 17) - 8) * 0.125f + float(t) * 1e-4f;
            else if (mode == 1) fv[t] = (t == 127) ? 1e-38f : ((t == 255) ? -1e-38f : 0.0f);
            else if (mode == 2) fv[t] = (t & 1) ? 16777216.0f : -16777215.0f;
            else fv[t] = (t == 31 || t == 32 || t == 128) ? 3.1415926f : 0.0f;
        }
        auto rv = fv;
        ref_warp_xor_reduce(rv, 32, [](float a, float b) { return a + b; });
        float ref_s = ((rv[0] + rv[32]) + (rv[64] + rv[96])) + ((rv[128] + rv[160]) + (rv[192] + rv[224]));
        s_f.reset();
        for (int t = 0; t < 256; ++t) s_f.write(t, fv[t], t);
        s_f.barrier();
        std::array<float, 8> ws{};
        for (int w = 0; w < 8; ++w) {
            std::array<float, 32> lv{};
            for (int i = 0; i < 32; ++i) lv[i] = s_f.read(w * 32 + i, w);
            for (int off = 16; off > 0; off >>= 1) {
                for (int i = 0; i < off; ++i) lv[i] = lv[i] + lv[i + off];
            }
            ws[w] = lv[0];
        }
        float got_s = ((ws[0] + ws[1]) + (ws[2] + ws[3])) + ((ws[4] + ws[5]) + (ws[6] + ws[7]));
        if (f2u(got_s) != f2u(ref_s)) {
            std::fprintf(stderr, "block256_sum_f mode=%d bit mismatch got=0x%08x ref=0x%08x\n",
                         mode, f2u(got_s), f2u(ref_s));
            return false;
        }
    }

    // (c) gr_finish_lo 4B byte-pack (hc_lr in {256, 128}, zero & saturated SiLU)
    for (int hc_lr : {256, 128}) {
        for (int pat : {0, 1, 2}) {
            std::array<float, 256> ys{};
            float row_amax = 0.0f;
            for (int t = 0; t < 256; ++t) {
                if (t < hc_lr) {
                    float v = (pat == 0) ? 0.0f : (pat == 1 ? ((t & 1) ? 50.0f : -50.0f) : std::sin(float(t) * 0.37f) * 3.5f);
                    ys[t] = v / (1.0f + std::exp(-v));
                }
                row_amax = std::fmax(row_amax, std::fabs(ys[t]));
            }
            const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            std::array<uint32_t, 256> u{};
            for (int t = 0; t < 256; ++t) {
                if (t < hc_lr) {
                    u[t] = (row_amax > 0.0f) ? uint32_t(std::max(-127, std::min(127, float2int_rn(ys[t] * lo_inv))) + 128) : 128u;
                }
            }
            std::array<uint32_t, 64> ref_pack{}, got_pack{};
            for (int t = 0; t < hc_lr; t += 4) {
                ref_pack[t >> 2] = (u[t] & 0xFFu) | ((u[t + 1] & 0xFFu) << 8) |
                                   ((u[t + 2] & 0xFFu) << 16) | ((u[t + 3] & 0xFFu) << 24);
            }
            s_b.reset();
            for (int t = 0; t < 256; ++t) s_b.write(t, uint8_t(u[t] & 0xFFu), t);
            s_b.barrier();
            for (int t = 0; t < hc_lr; t += 4) {
                got_pack[t >> 2] = uint32_t(s_b.read(t, t)) |
                                   (uint32_t(s_b.read(t + 1, t)) << 8) |
                                   (uint32_t(s_b.read(t + 2, t)) << 16) |
                                   (uint32_t(s_b.read(t + 3, t)) << 24);
            }
            for (int i = 0; i < (hc_lr >> 2); ++i) {
                if (got_pack[i] != ref_pack[i]) {
                    std::fprintf(stderr, "bytepack mismatch hc_lr=%d pat=%d i=%d got=0x%08x ref=0x%08x\n",
                                 hc_lr, pat, i, got_pack[i], ref_pack[i]);
                    return false;
                }
            }
        }
    }
    return true;
}

} // namespace

int main() {
    // CCT Table for Oracle 1: route_top8 across adversarial axes
    struct RouteCase {
        const char* name;
        int n_expert;
        std::vector<float> logits;
        bool check_exact_prefix_ids;
        std::array<int32_t, 8> expected_ids;
    };

    auto make_const = [](int n, float v) { return std::vector<float>(n, v); };
    std::vector<RouteCase> rcases;
    rcases.push_back({"all_zero_tie_lowest", 256, make_const(256, 0.0f), true, {0,1,2,3,4,5,6,7}});
    rcases.push_back({"all_neg_huge_floor", 256, make_const(256, -1e9f), true, {0,1,2,3,4,5,6,7}});
    {
        auto v = make_const(256, -10.0f);
        // -0.0f vs +0.0f: +0.0f has sortable key 0x80000000 > -0.0f (0x7fffffff)
        for (int i = 0; i < 8; ++i) v[i] = -0.0f;
        for (int i = 248; i < 256; ++i) v[i] = +0.0f;
        rcases.push_back({"signed_zero_ordering", 256, v, true, {248,249,250,251,252,253,254,255}});
    }
    {
        auto v = make_const(256, -5.0f);
        for (int idx : {0, 31, 32, 63, 64, 127, 128, 255}) v[idx] = 7.25f;
        rcases.push_back({"cross_warp_boundary_tie", 256, v, true, {0,31,32,63,64,127,128,255}});
    }
    {
        auto v = make_const(256, -100.0f);
        v[0] = std::numeric_limits<float>::quiet_NaN();
        v[1] = -std::numeric_limits<float>::quiet_NaN();
        v[128] = u2f(0x7fc01234u);
        for (int i = 0; i < 8; ++i) v[20 + i] = 1.0f + float(i) * 0.1f;
        rcases.push_back({"nan_masked_out", 256, v, true, {27,26,25,24,23,22,21,20}});
    }
    {
        auto v = make_const(16, -2.0f);
        v[15] = 5.0f; v[14] = 4.0f; v[13] = 3.0f; v[0] = 5.0f;
        rcases.push_back({"n_expert_16_oob_safe", 16, v, false, {}});
    }
    {
        std::vector<float> v(256);
        for (int i = 0; i < 256; ++i) v[i] = std::cos(float(i) * 1.13f) * 40.0f - 80.0f;
        rcases.push_back({"dynamic_range_neg_cos", 256, v, false, {}});
    }

    for (const auto& tc : rcases) {
        auto r = ref_route_top8(tc.logits, tc.n_expert);
        auto g = smem_route_top8(tc.logits, tc.n_expert);
        for (int i = 0; i < 8; ++i) {
            if (g.ids[i] != r.ids[i] || f2u(g.wts[i]) != f2u(r.wts[i])) {
                std::fprintf(stderr, "route_top8 `%s` mismatch at %d: got=(%d,0x%08x) ref=(%d,0x%08x)\n",
                             tc.name, i, g.ids[i], f2u(g.wts[i]), r.ids[i], f2u(r.wts[i]));
                return 1;
            }
            if (tc.check_exact_prefix_ids && g.ids[i] != tc.expected_ids[i]) {
                std::fprintf(stderr, "route_top8 `%s` expected id[%d]=%d got=%d\n",
                             tc.name, i, tc.expected_ids[i], g.ids[i]);
                return 2;
            }
            if (g.ids[i] < 0 || g.ids[i] >= tc.n_expert) {
                std::fprintf(stderr, "route_top8 `%s` OOB id=%d\n", tc.name, g.ids[i]);
                return 3;
            }
        }
    }

    // CCT Table for Oracle 2: u4_quant_h512 (including back-to-back WAR reuse)
    GuardedSmem<float, 256> s_f; s_f.reset();
    GuardedSmem<uint32_t, 256> s_u; s_u.reset();
    for (int pat = 0; pat < 6; ++pat) {
        std::array<float, 512> row{};
        if (pat == 0) row.fill(0.0f);
        else if (pat == 1) { row.fill(0.0f); row[0] = 1.0f; row[511] = -1.0f; }
        else if (pat == 2) { row.fill(0.0f); row[255] = 127.0f; row[256] = 0.5f; row[257] = 1.5f; row[258] = -2.5f; }
        else if (pat == 3) { for (int i = 0; i < 512; ++i) row[i] = float((i & 1) ? 1 : -1) * 1e-38f; }
        else if (pat == 4) { for (int i = 0; i < 512; ++i) row[i] = std::sin(float(i) * 0.29f + 0.1f) * 19.75f; }
        else { for (int i = 0; i < 512; ++i) row[i] = float(i - 256) * 0.03125f; }

        auto r = ref_quant_h512(row);
        auto g = smem_quant_h512(row, s_f, s_u);
        if (f2u(g.hsc) != f2u(r.hsc) || g.hsu != r.hsu || g.sh != r.sh) {
            std::fprintf(stderr, "quant_h512 pat=%d mismatch hsc=0x%08x/0x%08x hsu=%u/%u\n",
                         pat, f2u(g.hsc), f2u(r.hsc), g.hsu, r.hsu);
            return 4;
        }
        if (pat == 0 && (g.hsc != 0.0f || g.hsu != 65536u || g.sh[0] != 0x80808080u)) {
            std::fprintf(stderr, "quant_h512 zero row invariant failed\n");
            return 5;
        }
    }

    if (!check_reduce4_and_block256_and_bytepack()) return 6;

    std::puts("X2_MOE_GR_ORACLE_PASS");
    return 0;
}
"""


# =============================================================================
# Section 7: Unittest Suite (Meta-QA + C++20 Oracle + Live Repo Audit)
# =============================================================================

class TestWaveX2MoeGrZeroShflSfu(unittest.TestCase):
    def test_r4_heterogeneous_clean_fixtures_zero_false_positives(self) -> None:
        for style, u4_s, rp_s in (
            ("StyleA_musa_reduce_sigmoidf", CLEAN_U4_STYLE_A, CLEAN_REPACK_STYLE_A),
            ("StyleB_inline_expf_rcpf", CLEAN_U4_STYLE_B, CLEAN_REPACK_STYLE_B),
        ):
            with self.subTest(style=style):
                errs = audit_wave_x2_moe_gr(u4_s, rp_s)
                self.assertEqual(errs, [], f"{style} triggered false positives: {errs}")

    def test_r4_all_17_scalpel_mutants_killed_by_exact_rule_id(self) -> None:
        mutants = build_scalpel_mutants()
        self.assertGreaterEqual(len(mutants), 14)
        for mid, expected_rule, m_u4, m_rp in mutants:
            with self.subTest(mutant=mid, expected=expected_rule):
                errs = audit_wave_x2_moe_gr(m_u4, m_rp)
                hit_rules = {r for r, _ in errs}
                self.assertIn(
                    expected_rule,
                    hit_rules,
                    f"Mutant `{mid}` escaped! Expected `{expected_rule}`, got {errs}",
                )

    def test_r3_host_cpp20_256t_guarded_smem_oracle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src_p = Path(td) / "x2_moe_gr_oracle.cpp"
            bin_p = Path(td) / "x2_moe_gr_oracle"
            src_p.write_text(CPP20_ORACLE_SRC, encoding="utf-8")
            cp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(src_p), "-o", str(bin_p)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cp.returncode, 0, f"g++ compile failed:\n{cp.stderr}")
            rp = subprocess.run([str(bin_p)], capture_output=True, text=True, check=False)
            self.assertEqual(rp.returncode, 0, f"Oracle failed:\nstdout={rp.stdout}\nstderr={rp.stderr}")
            self.assertIn("X2_MOE_GR_ORACLE_PASS", rp.stdout)

    def test_r1_r2_live_repo_contract_audit(self) -> None:
        u4_src = U4_HIP.read_text(encoding="utf-8")
        rp_src = REPACK_HIP.read_text(encoding="utf-8")
        hdr_src = NO_SHFL_HDR.read_text(encoding="utf-8") if NO_SHFL_HDR.exists() else None
        errs = audit_wave_x2_moe_gr(u4_src, rp_src, hdr_src)
        if errs:
            formatted = "\n".join(f"  - [{r}] {m}" for r, m in errs)
            self.fail(f"Live repo Wave X2 MoE+GR audit failed with {len(errs)} violation(s):\n{formatted}")


if __name__ == "__main__":
    unittest.main()
