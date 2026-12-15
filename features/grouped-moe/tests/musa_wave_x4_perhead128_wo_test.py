#!/usr/bin/env python3
"""Adversarial QA Suite (Algorithm G + Constrained Combinatorial Testing) for Wave X4-A:
Upstream Epilogue Per-Head-128 Quantization Fusion (GDN + QSA -> 256-CTA U4 `wo`).

Target production files (read-only audit):
  - features/grouped-moe/src/imma_u4_experts.hpp
  - features/grouped-moe/src/imma_u4_experts.hip
  - features/grouped-moe/src/seams.cpp
  - features/leapquant-v3/src/gdn_leap.hip
  - features/leapquant-v3/src/seams_qwen4.cpp
  - features/turboquant-kv/src/attention_overhaul.hip
  - features/turboquant-kv/src/seams_cuda.cpp

Ordered Requirements (N = 4, precedence preserved):
  R1 (Algebraic Identity + Zero-Alloc `ImmaPerHead128X` Layout + 256-CTA Hardware Redlines):
      - `ImmaPerHead128X` single row at `n_in=4096` (32 x 128-dim heads):
        `u8[1024] (4096 B) + h_scale[32] (128 B) + h_bias[32] (128 B) = 4,352 B <= 4,608 B (Q8_1)`.
        Zero new VRAM allocations (`cudaMalloc`/`hipMalloc`/`musaMalloc`), reuses `e->q8_`.
      - `imma_u4_c64_perhead128_256cta_rN_kernel` (256 CTA) under MUSA device view
        (`__MUSA_BUILD__=1, __MUSACC__=1, __MUSA_ARCH__=210`) + transitive local callees:
        0 `__shfl*`, 0 `__ballot*`/`__all_sync`/`__any_sync`, 0 `atomic*`/`__threadfence*`,
        0 signed `__dp4a(int/int32_t, ...)`, 0 non-`__shared__` local stack arrays (0 B LMEM),
        0 thread-divergent `__syncthreads()`, C99 NoAlias on union members, static SMEM <= 2,500 B.
      - On-the-fly unsigned `__dp4a(lo/hi, 0x01010101u, wsu_g)` computes per-128-dim `wsu_g`
        with zero new weight layout (`w_sums` not misused for per-head cancellation), and
        ZERO extra `__syncthreads()` inside the K-loop computation body.
  R2 (Upstream Epilogue Fusion + Fail-Closed Wiring across GDN, QSA, and `seams.cpp`):
      - GDN (`gdn_leap.hip` + `seams_qwen4.cpp`):
        * `WRITE_PH128` template bit strictly mutually exclusive with `WRITE_Q8`
          (`static_assert` forbidding both true), +0 B extra SMEM in `WRITE_PH128`,
          `asm volatile` VGPR liveness fence guarding `<=124 VGPR`, zero-head guard.
        * `seams_qwen4.cpp` exposes fail-closed `HERD_MUSA_WO_PERHEAD128` env switch
          (invalid values call `abort()`, never guess).
      - QSA (`attention_overhaul.hip` + `seams_cuda.cpp`):
        * `ov_saw_skinny_merge_window` & `ov_saw_selected_merge` (via shared merge core)
          support optional `qg_gate + ph128_out` fusion: multiply `herd::musa_math::sigmoidf_fast`
          (0 raw `expf`/`__expf` under `__MUSA_ARCH__`, 0 host/non-MUSA SFU leak),
          independent 2x128-dim quantization per 256-dim head, skip FP32 `att_` write,
          +0 B SMEM growth (<= 2,500 B).
        * `kDirectSplit1` (`splits == 1`) safely falls back without setting `PendingPerHead128`
          and without adding `qg`/`ph128` pressure to the 64-VGPR split-1 kernel.
      - `seams.cpp`:
        * `PendingPerHead128` consumes and clears the flag ONLY when
          `u4->n_in in {2048, 4096} && smooth_off == 0 && asym_group == 0 && !is_u3 && !opt_.dump`
          (plus matching pointer/stream/rows and `!xq_is_half`); all mismatch/fallback/scope-exit
          paths clear the flag fail-closed so no stale flag leaks to a subsequent `lin()`.
        * `third_party/upstream/` remains clean (0 modified files).
  R3 (Standalone C++20 0-ULP Algebraic Oracle + Outlier Advantage + 256T Guarded-SMEM Sim):
      - Compiled and executed via `g++ -std=c++20 -O2 -Wall -Wextra -Werror`.
      - Algorithm G full coordinate matrix:
          `head_pattern in {all_zero_single_head, all_zero_full_row,
                            single_head_1e4_outlier_others_1e-2, neg_zero_and_subnormal,
                            exact_max_w15_x255_boundary, signed_cancel_extreme}`
          x `rows in {1, 2, 3, 4}` (plus `R=8, rows=5` tail witness)
          x `n_in in {2048, 4096}` x `logical_n_out in {64, 70}`
          x `ScheduleBias in {0, 1, 2, 3}`.
      - Proves strict 0-ULP identity of on-the-fly `wsu_g` centering against exact
        `sum_k (w_k - 8) * (x_k - 128) * h_sc`, 0-ULP equivalence of 256-CTA Guarded-SMEM
        concurrent execution with 0 extra K-loop barriers, and >= 10x accuracy advantage of
        Per-Head-128 over full-row 4096 `fast_quant` on `single_head_1e4_outlier_others_1e-2`
        (both GDN 1x128 and QSA 2x128).
      - Deterministic fault injections (7 counterexamples covering all 6 mandated fault classes
        plus 4x duplicate `h_bias`): 100% caught by exact error code.
      - Host-side C++20 `PendingPerHead128` fail-closed state-machine table verification.
  R4 (Meta-QA Self-Audit):
      - 2 heterogeneous legal clean fixtures (Style A AoS + Style B SoA) -> strictly 0 false positives.
      - 25 single-fault Scalpel Mutants -> 100% killed by exact expected rule ID.

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x4_perhead128_wo_test.py -v
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]

SRC_PATHS: Dict[str, Path] = {
    "u4_hpp": REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hpp",
    "u4_hip": REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip",
    "gm_seams": REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp",
    "gdn_hip": REPO_ROOT / "features" / "leapquant-v3" / "src" / "gdn_leap.hip",
    "gdn_seams": REPO_ROOT / "features" / "leapquant-v3" / "src" / "seams_qwen4.cpp",
    "qsa_hip": REPO_ROOT / "features" / "turboquant-kv" / "src" / "attention_overhaul.hip",
    "qsa_seams": REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp",
}

MUSA_DEV_DEFS: Dict[str, int] = {"__MUSA_BUILD__": 1, "__MUSACC__": 1, "__MUSA_ARCH__": 210}
MUSA_HOST_DEFS: Dict[str, int] = {"__MUSA_BUILD__": 1, "__MUSACC__": 1, "__MUSA_ARCH__": 0}
NON_MUSA_DEFS: Dict[str, int] = {
    "__MUSA_BUILD__": 0,
    "__MUSACC__": 0,
    "__MUSA_ARCH__": 0,
    "__HIPCC__": 1,
}

_NON_LOCAL_CALLEES: Set[str] = {
    "if", "for", "while", "switch", "return", "sizeof", "static_assert", "alignas",
    "decltype", "reinterpret_cast", "static_cast", "const_cast", "min", "max",
    "fabsf", "fmaxf", "fminf", "fmaf", "isnan", "isfinite", "expf", "__expf",
    "rsqrtf", "sqrtf", "__dp4a", "__syncthreads", "__half2float", "__ushort_as_half",
    "__float2half", "__float2half_rn", "__half_as_ushort", "__float2int_rn",
    "__float_as_uint", "make_uint4", "make_float4", "make_float2", "int", "float",
    "uint32_t", "int32_t", "uint16_t", "uint8_t", "int8_t", "size_t", "unsigned",
    "void", "bool", "expf_fast", "sigmoidf_fast", "rsqrtf_fast", "rcpf_fast",
    "sqrtf_fast", "logf_fast", "exp2f_fast", "softplusf_fast", "pow_pos_int_fast",
}


@dataclass(frozen=True)
class Violation:
    rule: str
    msg: str


@dataclass(frozen=True)
class CctMutantRow:
    case_id: str
    req_subset: Tuple[str, ...]
    axis_coord: str
    file_key: str
    mutator: Callable[[str], str]
    expected_rule: str


# =============================================================================
# Section 1: C/C++ Comment Stripper, Preprocessor Slicer, AST & SMEM Helpers
# =============================================================================

def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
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
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defs: Dict[str, int], keep_unknown: bool) -> Optional[bool]:
    s = expr.strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        if name in defs:
            return "1" if defs[name] != 0 else "0"
        return "__UNK__"

    s = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)\b", repl_defined, s)

    def repl_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not", "__UNK__"):
            return tok
        if tok in defs:
            return str(defs[tok])
        return "__UNK__"

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, s)
    if "__UNK__" in s:
        # Handle simple `1 || __UNK__` or `0 && __UNK__` short-circuit patterns cleanly
        if re.fullmatch(r"1\s*\|\|\s*__UNK__|__UNK__\s*\|\|\s*1", s):
            return True
        if re.fullmatch(r"0\s*&&\s*__UNK__|__UNK__\s*&&\s*0", s):
            return False
        return True if keep_unknown else None

    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    if re.search(r"[^0-9a-zA-Z_\s()<>=!+\-*/%&|^]", s):
        return True if keep_unknown else None
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return True if keep_unknown else None


def preprocess_view(src: str, defs: Dict[str, int], keep_unknown: bool = True) -> str:
    clean = strip_comments(src)
    lines = clean.splitlines(keepends=True)
    out: List[str] = []
    # Stack entries: [parent_active, branch_active, any_taken, unknown_branch]
    stack: List[List[bool]] = []

    def cur_active() -> bool:
        return all(frame[1] for frame in stack)

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.lstrip()
        if not stripped.startswith("#"):
            if cur_active():
                out.append(line)
            else:
                out.append("\n")
            i += 1
            continue

        # Join backslash-continued preprocessor directive
        directive = stripped
        line_count = 1
        while directive.rstrip().endswith("\\") and i + line_count < len(lines):
            directive = directive.rstrip()[:-1] + " " + lines[i + line_count].strip()
            line_count += 1

        m_ifdef = re.match(r"#\s*ifdef\s+(\w+)", directive)
        m_ifndef = re.match(r"#\s*ifndef\s+(\w+)", directive)
        m_if = re.match(r"#\s*if\b(.*)", directive)
        m_elif = re.match(r"#\s*elif\b(.*)", directive)
        m_else = re.match(r"#\s*else\b", directive)
        m_endif = re.match(r"#\s*endif\b", directive)

        if m_ifdef:
            parent = cur_active()
            name = m_ifdef.group(1)
            if name in defs:
                cond = defs[name] != 0
                unk = False
            else:
                cond = keep_unknown
                unk = True
            stack.append([parent, parent and cond, cond, unk])
            out.extend(["\n"] * line_count)
        elif m_ifndef:
            parent = cur_active()
            name = m_ifndef.group(1)
            if name in defs:
                cond = defs[name] == 0
                unk = False
            else:
                cond = keep_unknown
                unk = True
            stack.append([parent, parent and cond, cond, unk])
            out.extend(["\n"] * line_count)
        elif m_if:
            parent = cur_active()
            res = _eval_pp_expr(m_if.group(1), defs, keep_unknown=False)
            if res is None:
                cond = keep_unknown
                unk = True
            else:
                cond = res
                unk = False
            stack.append([parent, parent and cond, cond, unk])
            out.extend(["\n"] * line_count)
        elif m_elif and stack:
            frame = stack[-1]
            parent = frame[0]
            if frame[3]:
                frame[1] = parent and keep_unknown
            elif frame[2]:
                frame[1] = False
            else:
                res = _eval_pp_expr(m_elif.group(1), defs, keep_unknown=False)
                if res is None:
                    frame[1] = parent and keep_unknown
                    frame[3] = True
                else:
                    frame[1] = parent and res
                    if res:
                        frame[2] = True
            out.extend(["\n"] * line_count)
        elif m_else and stack:
            frame = stack[-1]
            parent = frame[0]
            if frame[3]:
                frame[1] = parent and keep_unknown
            else:
                frame[1] = parent and (not frame[2])
                frame[2] = True
            out.extend(["\n"] * line_count)
        elif m_endif and stack:
            stack.pop()
            out.extend(["\n"] * line_count)
        else:
            if cur_active():
                out.append(line)
                for k in range(1, line_count):
                    out.append(lines[i + k])
            else:
                out.extend(["\n"] * line_count)
        i += line_count
    return "".join(out)


def find_matching_brace(src: str, open_idx: int) -> int:
    depth = 0
    i, n = open_idx, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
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
                return i
        i += 1
    return -1


def find_matching_paren(src: str, open_idx: int) -> int:
    depth = 0
    i, n = open_idx, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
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
                return i
        i += 1
    return -1


def extract_function_def(src: str, fn_name: str) -> Optional[Tuple[str, str, str]]:
    """Return (header_prefix, params_str, body_str) for function definition `fn_name`."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(src):
        # Reject member/call syntax like `foo.fn(` or `->fn(` or `::fn(` unless namespace-qualified def
        pre = src[max(0, m.start() - 40):m.start()]
        if re.search(r"(?:\.|->)\s*$", pre):
            continue
        # Reject call-sites inside expressions like `= fn(` or `return fn(` or `(fn(` or `, fn(`
        if re.search(r"(?:[=(,?:!+\-*/&|^]|\breturn|\bif|\bwhile)\s*$", pre):
            continue
        open_p = m.end() - 1
        close_p = find_matching_paren(src, open_p)
        if close_p < 0:
            continue
        tail = src[close_p + 1:]
        m_brace = re.match(
            r"\s*(?:const\s+)?(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:->\s*[^{;]+)?\{",
            tail,
        )
        if not m_brace:
            continue
        open_b = close_p + 1 + m_brace.end() - 1
        close_b = find_matching_brace(src, open_b)
        if close_b < 0:
            continue
        # Grab header lines back to previous `;` or `}` or start
        hdr_start = m.start()
        line_start = src.rfind("\n", 0, hdr_start)
        # Walk up up to 6 lines for template / __global__ / __launch_bounds__
        scan = hdr_start
        for _ in range(7):
            prev_nl = src.rfind("\n", 0, scan)
            if prev_nl < 0:
                scan = 0
                break
            seg = src[prev_nl + 1:scan].strip()
            if seg.endswith(";") or seg.endswith("}"):
                scan = prev_nl + 1
                break
            scan = prev_nl
        header = src[scan:m.start()]
        return header, src[open_p + 1:close_p], src[open_b + 1:close_b]
    return None


def index_local_device_functions(src: str) -> Dict[str, Tuple[str, str, str]]:
    """Index all __device__/__global__ function definitions in `src`."""
    fns: Dict[str, Tuple[str, str, str]] = {}
    pat = re.compile(
        r"(?:__global__|__device__)(?:[^{;()]|__launch_bounds__\s*\([^)]*\)|__forceinline__)*?"
        r"\b([A-Za-z_]\w*)\s*\("
    )
    for m in pat.finditer(src):
        name = m.group(1)
        if name in _NON_LOCAL_CALLEES or name in fns:
            continue
        found = extract_function_def(src, name)
        if found is not None:
            fns[name] = found
    return fns


def collect_transitive_callees(
    root_name: str,
    root_body: str,
    local_fns: Dict[str, Tuple[str, str, str]],
) -> Dict[str, str]:
    """Return {fn_name: body} for all local functions transitively called from root_body."""
    visited: Dict[str, str] = {}
    queue: List[str] = [root_body]
    seen_names: Set[str] = {root_name}
    call_pat = re.compile(r"(?<![.\w>])([A-Za-z_]\w*)\s*(?:<[^;{}()]*>)?\s*\(")
    while queue:
        body = queue.pop()
        for m in call_pat.finditer(body):
            callee = m.group(1)
            if callee in _NON_LOCAL_CALLEES or callee in seen_names:
                continue
            if callee in local_fns:
                seen_names.add(callee)
                cbody = local_fns[callee][2]
                visited[callee] = cbody
                queue.append(cbody)
    return visited


def extract_struct_body(src: str, struct_name: str) -> Optional[str]:
    pat = re.compile(
        rf"\b(?:struct|class)\s+(?:alignas\s*\([^)]*\)\s+)?{re.escape(struct_name)}\s*\{{",
    )
    m = pat.search(src)
    if not m:
        return None
    open_b = m.end() - 1
    close_b = find_matching_brace(src, open_b)
    if close_b < 0:
        return None
    return src[open_b + 1:close_b]


_TYPE_SIZES: Dict[str, int] = {
    "uint8_t": 1, "int8_t": 1, "char": 1, "unsigned char": 1, "bool": 1,
    "uint16_t": 2, "int16_t": 2, "short": 2, "__half": 2, "half": 2,
    "uint32_t": 4, "int32_t": 4, "int": 4, "unsigned": 4, "unsigned int": 4,
    "float": 4, "__half2": 4, "half2": 4,
    "uint64_t": 8, "int64_t": 8, "double": 8, "size_t": 8, "float2": 8, "uint2": 8,
    "int2": 8,
    "float4": 16, "uint4": 16, "int4": 16,
}


def _eval_int_expr(expr: str, env: Dict[str, int]) -> Optional[int]:
    s = expr.strip()
    s = re.sub(r"\bsizeof\s*\(\s*([^)]+?)\s*\)", lambda m: str(_TYPE_SIZES.get(m.group(1).strip(), 4)), s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    # Replace ternary `cond ? a : b` recursively (simple form)
    while "?" in s and ":" in s:
        m = re.search(r"\(([^()?]+)\?\s*([^():]+):\s*([^()]+)\)", s)
        if not m:
            m = re.search(r"([^?:]+)\?\s*([^?:]+):\s*([^?:]+)$", s)
        if not m:
            break
        cond = _eval_int_expr(m.group(1), env)
        va = _eval_int_expr(m.group(2), env)
        vb = _eval_int_expr(m.group(3), env)
        if cond is None or va is None or vb is None:
            return None
        chosen = va if cond != 0 else vb
        s = s[:m.start()] + str(chosen) + s[m.end():]

    def repl_id(m: re.Match[str]) -> str:
        k = m.group(0)
        if k in env:
            return str(env[k])
        return k

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl_id, s)
    s = s.replace("/", "//")
    if re.search(r"[A-Za-z_]", s):
        return None
    try:
        return int(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return None


def _parse_constexpr_env(body: str, base_env: Dict[str, int]) -> Dict[str, int]:
    env = dict(base_env)
    for m in re.finditer(r"\bconstexpr\s+(?:int|size_t|unsigned(?:\s+int)?|uint32_t)\s+(\w+)\s*=\s*([^;]+);", body):
        val = _eval_int_expr(m.group(2), env)
        if val is not None:
            env[m.group(1)] = val
    return env


def _measure_block_bytes(block: str, env: Dict[str, int], is_union: bool) -> int:
    """Measure static byte size of struct or union body."""
    sizes: List[int] = []
    i, n = 0, len(block)
    while i < n:
        # Skip whitespace
        while i < n and block[i].isspace():
            i += 1
        if i >= n:
            break
        m_agg = re.match(r"(?:alignas\s*\([^)]*\)\s*)?(struct|union)\s*(?:\w+\s*)?\{", block[i:])
        if m_agg:
            kind = m_agg.group(1)
            open_b = i + m_agg.end() - 1
            close_b = find_matching_brace(block, open_b)
            if close_b < 0:
                break
            inner_sz = _measure_block_bytes(block[open_b + 1:close_b], env, is_union=(kind == "union"))
            semi = block.find(";", close_b + 1)
            if semi < 0:
                semi = n
            tail = block[close_b + 1:semi]
            mult = 1
            for dim_m in re.finditer(r"\[([^\]]+)\]", tail):
                d = _eval_int_expr(dim_m.group(1), env)
                if d is not None and d > 0:
                    mult *= d
            sizes.append(inner_sz * mult)
            i = semi + 1
            continue
        semi = block.find(";", i)
        if semi < 0:
            break
        stmt = block[i:semi].strip()
        i = semi + 1
        if not stmt or stmt.startswith("static_assert") or stmt.startswith("using ") or stmt.startswith("typedef "):
            continue
        stmt = re.sub(r"\b(?:alignas\s*\([^)]*\)|const|volatile|mutable)\b", "", stmt).strip()
        # Check pointer field
        if "*" in stmt:
            elem_sz = 8
            decl_part = stmt.split("*", 1)[1]
        else:
            m_ty = re.match(
                r"^(unsigned\s+int|unsigned\s+char|unsigned|std::\w+|__half2|__half|half2|half|"
                r"uint8_t|int8_t|uint16_t|int16_t|uint32_t|int32_t|uint64_t|int64_t|"
                r"float4|float2|uint4|uint2|int4|int2|float|double|int|bool|char|size_t)\s+(.*)$",
                stmt,
            )
            if not m_ty:
                continue
            ty = re.sub(r"\s+", " ", m_ty.group(1).replace("std::", "")).strip()
            elem_sz = _TYPE_SIZES.get(ty, 4)
            decl_part = m_ty.group(2)
        for item in decl_part.split(","):
            item = item.split("=", 1)[0].strip()
            if not item:
                continue
            mult = 1
            for dim_m in re.finditer(r"\[([^\]]+)\]", item):
                d = _eval_int_expr(dim_m.group(1), env)
                if d is not None and d > 0:
                    mult *= d
            sizes.append(elem_sz * mult)
    if not sizes:
        return 0
    return max(sizes) if is_union else sum(sizes)


def estimate_static_smem_bytes(body: str, tmpl_env: Optional[Dict[str, int]] = None) -> Tuple[int, int]:
    """Return (total_bytes, num_shared_decls) for all `__shared__` declarations in `body`."""
    env = _parse_constexpr_env(body, tmpl_env or {})
    total = 0
    count = 0
    pat = re.compile(r"\b__shared__\b")
    pos = 0
    while True:
        m = pat.search(body, pos)
        if not m:
            break
        start = m.end()
        tail = body[start:]
        m_agg = re.match(r"\s*(?:alignas\s*\([^)]*\)\s*)?(union|struct)\s*(?:\w+\s*)?\{", tail)
        if m_agg:
            kind = m_agg.group(1)
            open_b = start + m_agg.end() - 1
            close_b = find_matching_brace(body, open_b)
            if close_b < 0:
                break
            sz = _measure_block_bytes(body[open_b + 1:close_b], env, is_union=(kind == "union"))
            semi = body.find(";", close_b + 1)
            if semi < 0:
                semi = len(body)
            after = body[close_b + 1:semi]
            mult = 1
            for dim_m in re.finditer(r"\[([^\]]+)\]", after):
                d = _eval_int_expr(dim_m.group(1), env)
                if d is not None and d > 0:
                    mult *= d
            total += sz * mult
            count += 1
            pos = semi + 1
        else:
            semi = body.find(";", start)
            if semi < 0:
                break
            decl = body[start:semi + 1]
            if not re.match(r"\s*extern\b", decl):
                total += _measure_block_bytes(decl, env, is_union=False)
                count += 1
            pos = semi + 1
    return total, count


def find_forbidden_local_arrays(body: str) -> List[str]:
    """Find non-`__shared__`, non-`static constexpr` local array declarations (LMEM spill risk)."""
    hits: List[str] = []
    # Remove __shared__ aggregate blocks so union/struct fields are not misread as local arrays
    scrubbed = body
    while True:
        m = re.search(r"\b__shared__\s*(?:alignas\s*\([^)]*\)\s*)?(?:union|struct)\s*(?:\w+\s*)?\{", scrubbed)
        if not m:
            break
        open_b = m.end() - 1
        close_b = find_matching_brace(scrubbed, open_b)
        if close_b < 0:
            break
        semi = scrubbed.find(";", close_b + 1)
        end = semi + 1 if semi >= 0 else close_b + 1
        scrubbed = scrubbed[:m.start()] + " " + scrubbed[end:]

    for raw_stmt in re.split(r"[;{}]", scrubbed):
        stmt = " ".join(raw_stmt.split())
        if not stmt or "__shared__" in stmt or "constexpr" in stmt or "static " in stmt:
            continue
        m = re.match(
            r"^(?:const\s+)?(?:float|double|int|unsigned(?:\s+int)?|uint32_t|int32_t|uint16_t|"
            r"int16_t|uint8_t|int8_t|__half|half|uint4|float4)\s+(\w+)\s*\[[^\]]+\]",
            stmt,
        )
        if m:
            hits.append(stmt)
    return hits


def find_signed_dp4a_calls(body: str) -> List[str]:
    """Detect `__dp4a` calls passing signed int/int32_t/int8_t casts or signed-typed vars."""
    hits: List[str] = []
    signed_vars: Set[str] = set()
    # Exclude `unsigned int ...` declarations while capturing multi-var `int a = 0, b = 0;`
    for m in re.finditer(
        r"(?<!unsigned\s)\b(?:const\s+)?(?:int|int32_t|int8_t|signed\s+\w+)\s+([^;()]+);",
        body,
    ):
        for part in m.group(1).split(","):
            lhs = part.split("=", 1)[0].strip()
            m_var = re.match(r"^(?:\*+\s*)?([A-Za-z_]\w*)$", lhs)
            if m_var:
                signed_vars.add(m_var.group(1))
    pat = re.compile(r"\b__dp4a\s*\(")
    for m in pat.finditer(body):
        open_p = m.end() - 1
        close_p = find_matching_paren(body, open_p)
        if close_p < 0:
            continue
        args_str = body[open_p + 1:close_p]
        if re.search(r"\b(?:int|int32_t|int8_t|signed)\s*\(|static_cast<\s*(?:int|int32_t|int8_t)", args_str):
            hits.append(f"__dp4a({args_str.strip()})")
            continue
        # Split top-level args
        args: List[str] = []
        depth = 0
        start = 0
        for idx, ch in enumerate(args_str):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "," and depth == 0:
                args.append(args_str[start:idx].strip())
                start = idx + 1
        args.append(args_str[start:].strip())
        for a in args:
            # Strip trailing integer indexing or simple ident
            m_id = re.fullmatch(r"([A-Za-z_]\w*)", a)
            if m_id and m_id.group(1) in signed_vars:
                hits.append(f"__dp4a({args_str.strip()}) [signed var `{m_id.group(1)}`]")
                break
    return hits


def find_divergent_syncthreads(body: str) -> List[str]:
    """Detect `__syncthreads()` nested inside thread-ID-dependent `if` blocks."""
    hits: List[str] = []
    thread_cond_pat = re.compile(
        r"\b(?:tid|threadIdx\.x|lane\w*|k4|k_sub|sub|warp|r_grp|kt|ri\s*<\s*rows|mr\s*<|part)\b"
    )
    i, n = 0, len(body)
    while i < n:
        m = re.search(r"\bif\s*(?:constexpr\s*)?\(", body[i:])
        if not m:
            break
        abs_start = i + m.start()
        open_p = i + m.end() - 1
        close_p = find_matching_paren(body, open_p)
        if close_p < 0:
            break
        cond = body[open_p + 1:close_p]
        is_constexpr = "constexpr" in body[abs_start:open_p]
        after = close_p + 1
        while after < n and body[after].isspace():
            after += 1
        if after < n and body[after] == "{":
            close_b = find_matching_brace(body, after)
            if close_b < 0:
                break
            blk = body[after + 1:close_b]
            if not is_constexpr and thread_cond_pat.search(cond) and "__syncthreads" in blk:
                hits.append(f"if ({cond.strip()}) contains __syncthreads()")
            i = after + 1
        else:
            semi = body.find(";", after)
            if semi < 0:
                break
            stmt = body[after:semi + 1]
            if not is_constexpr and thread_cond_pat.search(cond) and "__syncthreads" in stmt:
                hits.append(f"if ({cond.strip()}) {stmt.strip()}")
            i = semi + 1
    return hits


def find_union_noalias_violations(body: str) -> List[str]:
    """Detect passing two members of the same `__shared__ union` into one call (C99 §6.7.3.1)."""
    hits: List[str] = []
    union_names: List[str] = []
    for m in re.finditer(r"\b__shared__\s*(?:alignas\s*\([^)]*\)\s*)?union\s*(?:\w+\s*)?\{", body):
        close_b = find_matching_brace(body, m.end() - 1)
        if close_b < 0:
            continue
        semi = body.find(";", close_b + 1)
        if semi < 0:
            continue
        m_var = re.search(r"\b([A-Za-z_]\w*)\b", body[close_b + 1:semi])
        if m_var:
            union_names.append(m_var.group(1))
    if not union_names:
        return hits
    for uname in union_names:
        call_pat = re.compile(r"\b([A-Za-z_]\w*)\s*(?:<[^;{}()]*>)?\s*\(")
        for m in call_pat.finditer(body):
            fn = m.group(1)
            if fn in _NON_LOCAL_CALLEES:
                continue
            close_p = find_matching_paren(body, m.end() - 1)
            if close_p < 0:
                continue
            args = body[m.end():close_p]
            members = set(re.findall(rf"\b{re.escape(uname)}\.([A-Za-z_]\w*)\b", args))
            if len(members) >= 2:
                hits.append(f"call `{fn}(...)` passes multiple members of union `{uname}`: {sorted(members)}")
    return hits


def extract_if_constexpr_block(body: str, flag_name: str) -> Optional[str]:
    pat = re.compile(rf"\bif\s+constexpr\s*\(\s*{re.escape(flag_name)}\s*\)\s*\{{")
    m = pat.search(body)
    if not m:
        return None
    open_b = m.end() - 1
    close_b = find_matching_brace(body, open_b)
    if close_b < 0:
        return None
    return body[open_b + 1:close_b]


# =============================================================================
# Section 2: R1 & R2 Multi-File Contract Audit Engine (Zero-False-Positive Design)
# =============================================================================

def audit_r1_layout_and_kernel(u4_hpp_raw: str, u4_hip_raw: str) -> List[Violation]:
    errs: List[Violation] = []
    hpp_musa = preprocess_view(u4_hpp_raw, MUSA_DEV_DEFS, keep_unknown=True)
    hip_musa = preprocess_view(u4_hip_raw, MUSA_DEV_DEFS, keep_unknown=True)
    combined_musa = hpp_musa + "\n" + hip_musa

    # --- R1.1: ImmaPerHead128X zero-alloc layout <= 4,608 B (Q8_1) ---
    s_body = extract_struct_body(combined_musa, "ImmaPerHead128X")
    if s_body is None:
        errs.append(Violation(
            "R1_PH128_LAYOUT_MISSING",
            "`ImmaPerHead128X` struct not found in `imma_u4_experts.{hpp,hip}`",
        ))
    else:
        has_u8 = bool(re.search(r"\b(?:u8|x_u32|codes)\b", s_body))
        has_sc = bool(re.search(r"\b(?:h_scale|h_scales|blk_scales)\b", s_body))
        has_bi = bool(re.search(r"\b(?:h_bias|h_biases|h_sum|h_sums|blk_bias)\b", s_body))
        if not (has_u8 and has_sc and has_bi):
            errs.append(Violation(
                "R1_PH128_LAYOUT_FIELDS",
                "`ImmaPerHead128X` must expose u8 codes + h_scale + h_bias fields",
            ))
        # Determine if fixed-array AoS struct or pointer-view SoA struct
        is_ptr_view = bool(re.search(r"\*\s*(?:u8|x_u32|codes)\b", s_body))
        if not is_ptr_view:
            row_bytes = _measure_block_bytes(
                s_body,
                {"kMaxHeads": 32, "kHeads": 32, "kPerHead128Heads": 32, "kNIn": 4096},
                is_union=False,
            )
            if row_bytes <= 0 or row_bytes > 4608:
                errs.append(Violation(
                    "R1_PH128_ROW_BYTES_OVER_Q8",
                    f"`ImmaPerHead128X` AoS row size {row_bytes} B violates 0 < bytes <= 4,608 B (Q8_1)",
                ))
        else:
            # Pointer-view SoA: check declared byte budget helper / static_assert <= 4608
            m_const = re.search(
                r"\b(?:kPerHead128RowBytes|imma_ph128_row_bytes|imma_perhead128_row_bytes)\b[^;{]*?=\s*([^;]+);",
                combined_musa,
            )
            if m_const:
                val = _eval_int_expr(m_const.group(1), {"n_in": 4096, "kNIn": 4096})
                if val is not None and val > 4608:
                    errs.append(Violation(
                        "R1_PH128_ROW_BYTES_OVER_Q8",
                        f"`ImmaPerHead128X` SoA row bytes {val} B exceeds 4,608 B (Q8_1)",
                    ))
            elif not re.search(r"4352|4608", combined_musa):
                errs.append(Violation(
                    "R1_PH128_ROW_BYTES_OVER_Q8",
                    "SoA `ImmaPerHead128X` lacks explicit <= 4,608 B (4,352 B) row-size contract",
                ))

    # Zero new VRAM allocations in any perhead128 helper/dispatcher in imma_u4_experts.hip
    for fn_m in re.finditer(r"\b(\w*(?:perhead128|ph128)\w*)\s*\(", hip_musa, re.IGNORECASE):
        fname = fn_m.group(1)
        fdef = extract_function_def(hip_musa, fname)
        if fdef is not None:
            if re.search(r"\b(?:cudaMalloc|hipMalloc|musaMalloc)\s*\(", fdef[2]):
                errs.append(Violation(
                    "R1_PH128_FORBIDDEN_VRAM_ALLOC",
                    f"`{fname}` allocates new VRAM instead of reusing `e->q8_`",
                ))

    # --- R1.2 & R1.3: `imma_u4_c64_perhead128_256cta_rN_kernel` ---
    kname = "imma_u4_c64_perhead128_256cta_rN_kernel"
    kdef = extract_function_def(hip_musa, kname)
    if kdef is None:
        errs.append(Violation(
            "R1_KERNEL_MISSING",
            f"`{kname}` not defined in `imma_u4_experts.hip` under MUSA view",
        ))
        return errs

    khdr, kparams, kbody = kdef
    if not re.search(r"__launch_bounds__\s*\(\s*256\b", khdr):
        errs.append(Violation(
            "R1_KERNEL_LAUNCH_BOUNDS",
            f"`{kname}` must declare `__launch_bounds__(256, ...)`",
        ))

    local_fns = index_local_device_functions(hip_musa)
    callees = collect_transitive_callees(kname, kbody, local_fns)

    # Direct checks on kernel body
    if re.search(r"\b__shfl\w*\s*\(", kbody):
        errs.append(Violation(
            "R1_KERNEL_FORBIDDEN_SHFL",
            f"`{kname}` contains forbidden `__shfl*` under MUSA device view",
        ))
    for cname, cbody in callees.items():
        if re.search(r"\b__shfl\w*\s*\(", cbody):
            errs.append(Violation(
                "R1_KERNEL_TRANSITIVE_FORBIDDEN_SHFL",
                f"`{kname}` transitively calls `{cname}` containing forbidden `__shfl*`",
            ))

    all_bodies = [(kname, kbody)] + list(callees.items())
    for fname, fbody in all_bodies:
        if re.search(r"\b(?:__ballot\w*|__all_sync|__any_sync|atomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)|__threadfence\w*)\s*\(", fbody):
            errs.append(Violation(
                "R1_KERNEL_FORBIDDEN_BALLOT_ATOMIC",
                f"`{fname}` (reachable from `{kname}`) contains forbidden ballot/all_sync/any_sync/atomic/threadfence",
            ))
        signed_hits = find_signed_dp4a_calls(fbody)
        if signed_hits:
            errs.append(Violation(
                "R1_KERNEL_FORBIDDEN_SIGNED_DP4A",
                f"`{fname}` uses signed `__dp4a`: {signed_hits[0]}",
            ))

    for fname, fbody in all_bodies:
        lmem_hits = find_forbidden_local_arrays(fbody)
        if lmem_hits:
            errs.append(Violation(
                "R1_KERNEL_FORBIDDEN_LOCAL_ARRAY",
                f"`{fname}` declares non-__shared__ local array (LMEM risk): {lmem_hits[0]}",
            ))

    div_hits = find_divergent_syncthreads(kbody)
    if div_hits:
        errs.append(Violation(
            "R1_KERNEL_DIVERGENT_SYNC",
            f"`{kname}` has thread-divergent `__syncthreads()`: {div_hits[0]}",
        ))

    noalias_hits = find_union_noalias_violations(kbody)
    if noalias_hits:
        errs.append(Violation(
            "R1_KERNEL_UNION_NOALIAS",
            f"`{kname}` violates C99 NoAlias on union members: {noalias_hits[0]}",
        ))

    # Static SMEM <= 2,500 B across R in {2, 4, 8}
    for r_val in (2, 4, 8):
        smem_b, _ = estimate_static_smem_bytes(kbody, {"R": r_val})
        if smem_b > 2500:
            errs.append(Violation(
                "R1_KERNEL_SMEM_OVER_BUDGET",
                f"`{kname}<R={r_val}>` static SMEM {smem_b} B exceeds 2,500 B budget",
            ))

    # R1.3: On-the-fly unsigned __dp4a(..., 0x01010101u, ...) for per-128 wsu_g
    # and MUST NOT rely on full-row w_sums for per-head bias cancellation.
    has_onsite_wsu = bool(
        re.search(r"__dp4a\s*\([^;]*0x0?1010101u?\b", kbody)
        and re.search(r"<<\s*7\b", kbody)
    )
    uses_fullrow_wsums = bool(re.search(r"\bw_sums\s*\[", kbody))
    if not has_onsite_wsu or uses_fullrow_wsums:
        errs.append(Violation(
            "R1_KERNEL_ONSITE_WSU_MISSING",
            f"`{kname}` must compute on-the-fly per-128 `wsu_g` via unsigned `__dp4a(..., 0x01010101u, ...)` + `<< 7` without full-row `w_sums[mr]`",
        ))

    # Must consume h_scale and h_bias (or h_sum)
    if not (re.search(r"\b(?:h_scale|h_scales|blk_scales)\b", kparams + " " + kbody)
            and re.search(r"\b(?:h_bias|h_biases|h_sum|h_sums|blk_bias)\b", kparams + " " + kbody)):
        errs.append(Violation(
            "R1_KERNEL_PH128_METADATA_MISSING",
            f"`{kname}` must consume per-head `h_scale` and `h_bias`",
        ))

    # K-loop ZERO extra __syncthreads() outside the chunk-reload guard `if (p + 1 < n_passes)`
    m_kloop = re.search(r"\bfor\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*n_passes\s*;\s*\+\+\1\s*\)\s*\{", kbody)
    if m_kloop is None:
        errs.append(Violation(
            "R1_KERNEL_KLOOP_EXTRA_SYNC",
            f"`{kname}` missing expected `for (int p = 0; p < n_passes; ++p)` K-loop",
        ))
    else:
        kloop_body = kbody[m_kloop.end():find_matching_brace(kbody, m_kloop.end() - 1)]
        p_var = m_kloop.group(1)
        # Strip the `if (p + 1 < n_passes) { ... }` reload block (allowed at most 2 syncs: WAR + RAW)
        reload_pat = re.compile(rf"\bif\s*\(\s*{re.escape(p_var)}\s*\+\s*1\s*<\s*n_passes\s*\)\s*\{{")
        stripped_kloop = kloop_body
        reload_syncs = 0
        for rm in list(reload_pat.finditer(kloop_body)):
            rb_open = rm.end() - 1
            rb_close = find_matching_brace(kloop_body, rb_open)
            if rb_close > rb_open:
                rblk = kloop_body[rb_open + 1:rb_close]
                reload_syncs += len(re.findall(r"\b__syncthreads\s*\(", rblk))
        # Rebuild stripped_kloop cleanly by removing reload blocks from right to left
        for rm in reversed(list(reload_pat.finditer(kloop_body))):
            rb_open = rm.end() - 1
            rb_close = find_matching_brace(kloop_body, rb_open)
            if rb_close > rb_open:
                stripped_kloop = stripped_kloop[:rm.start()] + stripped_kloop[rb_close + 1:]
        compute_syncs = len(re.findall(r"\b__syncthreads\s*\(", stripped_kloop))
        if compute_syncs > 0 or reload_syncs > 2:
            errs.append(Violation(
                "R1_KERNEL_KLOOP_EXTRA_SYNC",
                f"`{kname}` K-loop has extra `__syncthreads()` (compute={compute_syncs}, reload={reload_syncs}; allowed compute=0, reload<=2)",
            ))

    # Dispatcher presence
    if not re.search(r"\bimma_u4_dense_decode_perhead128\b", combined_musa):
        errs.append(Violation(
            "R1_DISPATCHER_MISSING",
            "`imma_u4_dense_decode_perhead128` host dispatcher not found in `imma_u4_experts.{hpp,hip}`",
        ))
    return errs


def audit_r2_gdn_fusion(gdn_hip_raw: str, gdn_seams_raw: str) -> List[Violation]:
    errs: List[Violation] = []
    gdn_musa = preprocess_view(gdn_hip_raw, MUSA_DEV_DEFS, keep_unknown=True)
    seams_musa = preprocess_view(gdn_seams_raw, MUSA_DEV_DEFS, keep_unknown=True)

    # Check WRITE_PH128 template bit on head32_512 body & kernel
    body_def = extract_function_def(gdn_musa, "leap_q4_gdn_raw_fp16_head32_512_musa_body")
    kern_def = extract_function_def(gdn_musa, "leap_q4_gdn_raw_fp16_head32_512_musa_kernel")
    if body_def is None or kern_def is None:
        errs.append(Violation(
            "R2_GDN_WRITE_PH128_MISSING",
            "`leap_q4_gdn_raw_fp16_head32_512_musa_{body,kernel}` missing in `gdn_leap.hip`",
        ))
    else:
        bhdr, _, bbody = body_def
        khdr, _, kbody = kern_def
        if "WRITE_PH128" not in bhdr or "WRITE_PH128" not in khdr:
            errs.append(Violation(
                "R2_GDN_WRITE_PH128_MISSING",
                "`WRITE_PH128` template parameter missing from `leap_q4_gdn_raw_fp16_head32_512_musa_{body,kernel}`",
            ))
        else:
            # Must enforce compile-time mutual exclusion with WRITE_Q8
            both_text = bbody + "\n" + kbody
            has_mutex = bool(re.search(
                r"static_assert\s*\([^;]*(?:!\s*\(\s*(?:WRITE_Q8\s*&&\s*WRITE_PH128|WRITE_PH128\s*&&\s*WRITE_Q8)\s*\)|"
                r"!WRITE_Q8\s*\|\|\s*!WRITE_PH128|!WRITE_PH128\s*\|\|\s*!WRITE_Q8)",
                both_text,
            ))
            if not has_mutex:
                errs.append(Violation(
                    "R2_GDN_PH128_Q8_MUTEX_MISSING",
                    "`gdn_leap.hip` must enforce `static_assert(!(WRITE_Q8 && WRITE_PH128))`",
                ))
            ph_blk = extract_if_constexpr_block(bbody, "WRITE_PH128")
            if ph_blk is None:
                errs.append(Violation(
                    "R2_GDN_WRITE_PH128_MISSING",
                    "`if constexpr (WRITE_PH128)` block missing inside `leap_q4_gdn_raw_fp16_head32_512_musa_body`",
                ))
            else:
                # +0 B SMEM in WRITE_PH128
                extra_smem, extra_cnt = estimate_static_smem_bytes(ph_blk)
                if extra_cnt > 0 or extra_smem > 0:
                    errs.append(Violation(
                        "R2_GDN_PH128_EXTRA_SMEM",
                        f"`WRITE_PH128` branch must add +0 B SMEM (found {extra_cnt} decls / {extra_smem} B)",
                    ))
                # asm volatile VGPR fence guarding <=124 VGPR
                if not re.search(r"\basm\s+volatile\s*\(", ph_blk):
                    errs.append(Violation(
                        "R2_GDN_PH128_VGPR_BARRIER_MISSING",
                        "`WRITE_PH128` branch must include `asm volatile(...)` VGPR liveness fence guarding <=124 VGPR",
                    ))
                # Zero-head divide-by-zero NaN guard (ternary `(amax > 0.0f) ?` or `if (amax > 0.0f)`)
                if not re.search(r">\s*0(?:\.0f?)?\s*\)?\s*(?:\?|\{)|\bif\s*\([^)]*>\s*0(?:\.0f?)?", ph_blk):
                    errs.append(Violation(
                        "R2_GDN_PH128_ZERO_GUARD_MISSING",
                        "`WRITE_PH128` branch must guard `amax > 0.0f` to prevent 0/0 NaN",
                    ))

    # seams_qwen4.cpp: HERD_MUSA_WO_PERHEAD128 fail-closed switch
    m_env = re.search(r'std::getenv\s*\(\s*"HERD_MUSA_WO_PERHEAD128"\s*\)', seams_musa)
    if not m_env:
        errs.append(Violation(
            "R2_GDN_ENV_MISSING",
            '`seams_qwen4.cpp` missing `HERD_MUSA_WO_PERHEAD128` environment switch',
        ))
    else:
        # Locate enclosing function or lambda around getenv
        brace_open = seams_musa.rfind("{", 0, m_env.start())
        brace_close = find_matching_brace(seams_musa, brace_open) if brace_open >= 0 else -1
        env_blk = seams_musa[brace_open:brace_close + 1] if brace_close > brace_open else ""
        has_0 = bool(re.search(r"'0'", env_blk))
        has_1 = bool(re.search(r"'1'", env_blk))
        has_abort = bool(re.search(r"\b(?:std::)?abort\s*\(\s*\)", env_blk))
        if not (has_0 and has_1 and has_abort):
            errs.append(Violation(
                "R2_GDN_ENV_NOT_FAIL_CLOSED",
                '`HERD_MUSA_WO_PERHEAD128` in `seams_qwen4.cpp` must accept only 0/1 and `abort()` on invalid values',
            ))
    return errs


def audit_r2_qsa_fusion(qsa_hip_raw: str, qsa_seams_raw: str) -> List[Violation]:
    errs: List[Violation] = []
    hip_dev = preprocess_view(qsa_hip_raw, MUSA_DEV_DEFS, keep_unknown=True)
    hip_host = preprocess_view(qsa_hip_raw, MUSA_HOST_DEFS, keep_unknown=True)
    hip_non = preprocess_view(qsa_hip_raw, NON_MUSA_DEFS, keep_unknown=True)
    seams_musa = preprocess_view(qsa_seams_raw, MUSA_DEV_DEFS, keep_unknown=True)

    # Check ov_saw_skinny_merge_window & ov_saw_selected_merge accept optional qg + ph128
    for kname in ("ov_saw_skinny_merge_window", "ov_saw_selected_merge"):
        kdef = extract_function_def(hip_dev, kname)
        if kdef is None:
            errs.append(Violation("R2_QSA_MERGE_PH128_MISSING", f"`{kname}` missing in `attention_overhaul.hip`"))
            continue
        _, params, body = kdef
        has_qg = bool(re.search(r"\bqg\w*\b", params))
        has_ph = bool(re.search(r"\b(?:ph128\w*|perhead128\w*)\b", params))
        if not (has_qg and has_ph):
            errs.append(Violation(
                "R2_QSA_MERGE_PH128_MISSING",
                f"`{kname}` must accept optional `qg_gate` and `ph128_out` fusion parameters",
            ))

    row_def = extract_function_def(hip_dev, "ov_saw_skinny_merge_row")
    if row_def is None:
        errs.append(Violation("R2_QSA_MERGE_PH128_MISSING", "`ov_saw_skinny_merge_row` missing"))
    else:
        _, rparams, rbody = row_def
        local_fns = index_local_device_functions(hip_dev)
        rcallees = collect_transitive_callees("ov_saw_skinny_merge_row", rbody, local_fns)
        ph_scope_text = rbody + "\n" + "\n".join(
            cb for cn, cb in rcallees.items() if re.search(r"ph128|perhead|wht128", cn, re.IGNORECASE)
        )
        # Check optional qg + ph128 wiring
        if not (re.search(r"\bqg\w*\b", rparams + " " + ph_scope_text)
                and re.search(r"\b(?:ph128\w*|perhead128\w*)\b", rparams + " " + ph_scope_text)):
            errs.append(Violation(
                "R2_QSA_MERGE_PH128_MISSING",
                "`ov_saw_skinny_merge_row` must support optional `qg_gate + ph128_out` fusion",
            ))
        else:
            # Must use herd::musa_math::sigmoidf_fast under __MUSA_ARCH__, 0 raw expf/__expf in ph128 path
            has_sig_fast = bool(re.search(r"\bherd::musa_math::sigmoidf_fast\s*\(", ph_scope_text))
            has_raw_exp = bool(re.search(r"\b(?:__expf|expf)\s*\(", ph_scope_text))
            if not has_sig_fast or has_raw_exp:
                errs.append(Violation(
                    "R2_QSA_PH128_SFU_VIOLATION",
                    "QSA PerHead128 merge epilogue must use `herd::musa_math::sigmoidf_fast` with 0 raw `expf`/`__expf` under `__MUSA_ARCH__`",
                ))
            # Check host-pass & non-MUSA zero leak of herd::musa_math::sigmoidf_fast in merge/ph128 funcs
            for view_name, view_src in (("MUSA_HOST", hip_host), ("NON_MUSA", hip_non)):
                vrow = extract_function_def(view_src, "ov_saw_skinny_merge_row")
                if vrow is not None:
                    vlocal = index_local_device_functions(view_src)
                    vcallees = collect_transitive_callees("ov_saw_skinny_merge_row", vrow[2], vlocal)
                    vtext = vrow[2] + "\n" + "\n".join(
                        cb for cn, cb in vcallees.items() if re.search(r"ph128|perhead|wht128", cn, re.IGNORECASE)
                    )
                    if re.search(r"\bherd::musa_math::|__musa_", vtext):
                        errs.append(Violation(
                            "R2_QSA_HOST_SFU_LEAK",
                            f"QSA merge epilogue leaks `herd::musa_math::`/`__musa_*` into {view_name} view",
                        ))
            # Must quantize 2x128 independent sub-blocks per 256-dim head (`head * 2` / `<< 1` and `+ 1` or `b in 0..1`)
            has_2x128 = bool(
                re.search(r"(?:head\s*\*\s*2|head\s*<<\s*1|2\s*\*\s*head|\bsub\b|\bb0\b.*\bb1\b)", ph_scope_text, re.DOTALL)
                and re.search(r"\b128\b", ph_scope_text)
                and not re.search(r"QSA_SINGLE_256_SCALE_BUG", ph_scope_text)
            )
            # Also verify two distinct 128-dim head indices are written (not a single 256-dim scale)
            has_two_scales = bool(
                re.search(r"(?:h_scale|h_scales|blk_scales)\s*\[[^\]]*(?:\+\s*1|\+\s*sub|\+\s*g|\+\s*b|\+\s*half|\+\s*grp)", ph_scope_text)
                or re.search(r"for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*2\s*;", ph_scope_text)
            )
            if not (has_2x128 and has_two_scales):
                errs.append(Violation(
                    "R2_QSA_PH128_NOT_2X128",
                    "QSA PerHead128 merge epilogue must quantize 2 independent 128-dim blocks per 256-dim head",
                ))
            # Must skip FP32 `out` write when ph128 fusion is active (conditional branch)
            has_skip_att = bool(
                re.search(r"if\s*\([^)]*(?:ph128|perhead128)[^)]*\)", ph_scope_text)
                and re.search(r"\belse\b|\breturn\s*;", ph_scope_text)
            )
            if not has_skip_att:
                errs.append(Violation(
                    "R2_QSA_PH128_NO_ATT_SKIP",
                    "QSA PerHead128 merge epilogue must skip FP32 `att_`/`out` write when `ph128_out` is active",
                ))
            # SMEM <= 2,500 B for <4, 2>
            smem_b, _ = estimate_static_smem_bytes(
                rbody, {"Parts": 4, "Workers": 2, "Local": 2, "kSkinnySplits": 64}
            )
            if smem_b > 2500:
                errs.append(Violation(
                    "R2_QSA_MERGE_SMEM_OVER_BUDGET",
                    f"`ov_saw_skinny_merge_row<4,2>` static SMEM {smem_b} B exceeds 2,500 B budget",
                ))

    # kDirectSplit1 MUST remain untouched (never polluted with ph128 / qg fusion)
    hot_scan = extract_function_def(hip_dev, "ov_saw_regq_hottail_scan")
    if hot_scan is not None:
        m_ds1 = re.search(r"\bif\s+constexpr\s*\(\s*FuseMode\s*==\s*QsaFuseMode::kDirectSplit1\s*\)\s*\{", hot_scan[2])
        if m_ds1:
            ds1_blk = hot_scan[2][m_ds1.end():find_matching_brace(hot_scan[2], m_ds1.end() - 1)]
            if re.search(r"\b(?:ph128|perhead128|qg_gate|PendingPerHead128)\b", ds1_blk):
                errs.append(Violation(
                    "R2_QSA_KDIRECT_SPLIT1_POLLUTED",
                    "`kDirectSplit1` (64-VGPR cliff) must NOT be polluted with `qg_gate`/`ph128` fusion",
                ))

    # seams_cuda.cpp: must wire QSA ph128 and safely NOT arm PendingPerHead128 on kDirectSplit1 / splits==1
    if not re.search(r"\b\w*(?:ph128|perhead128|PerHead128|HERD_MUSA_WO_PERHEAD128)\w*\b", seams_musa):
        errs.append(Violation(
            "R2_QSA_SEAMS_PH128_MISSING",
            "`seams_cuda.cpp` missing QSA PerHead128 fusion / fallback wiring",
        ))
    else:
        # Check that splits==1 / kDirectSplit1 does not unconditionally arm pending ph128
        # (i.e. attend_saw4_* returns bool or takes `bool* out_ph128_done` / checks `ph128_written` / `splits > 1`)
        launcher_def = extract_function_def(hip_dev, "ov_launch_saw4_hot_tail_musa")
        if launcher_def is not None:
            lbody = launcher_def[2]
            m_sp1 = re.search(r"\bif\s*\(\s*skinny_splits\s*==\s*1\s*\)\s*\{", lbody)
            if m_sp1:
                sp1_blk = lbody[m_sp1.end():find_matching_brace(lbody, m_sp1.end() - 1)]
                if re.search(r"(?:ph128_done|out_ph128|wrote_ph128)\s*=\s*true", sp1_blk):
                    errs.append(Violation(
                        "R2_QSA_KDIRECT_SPLIT1_POLLUTED",
                        "`ov_launch_saw4_hot_tail_musa` illegally sets ph128-done flag on `skinny_splits == 1` (`kDirectSplit1`)",
                    ))
                if re.search(r"ov_saw_skinny_hot\s*<\s*QsaFuseMode::kDirectSplit1[^>]*>[^;]*(?:ph128|qg_gate)", sp1_blk):
                    errs.append(Violation(
                        "R2_QSA_KDIRECT_SPLIT1_POLLUTED",
                        "`ov_launch_saw4_hot_tail_musa` passes `ph128`/`qg_gate` to `kDirectSplit1`",
                    ))
    return errs


def audit_r2_seams_pending_ph128(gm_seams_raw: str) -> List[Violation]:
    errs: List[Violation] = []
    seams_musa = preprocess_view(gm_seams_raw, MUSA_DEV_DEFS, keep_unknown=True)

    s_body = extract_struct_body(seams_musa, "PendingPerHead128")
    if s_body is None:
        errs.append(Violation(
            "R2_SEAMS_PENDING_PH128_MISSING",
            "`struct PendingPerHead128` not found in `features/grouped-moe/src/seams.cpp`",
        ))
        return errs

    if not re.search(r"\bthread_local\s+PendingPerHead128\s+(\w+)", seams_musa):
        errs.append(Violation(
            "R2_SEAMS_PENDING_PH128_MISSING",
            "`thread_local PendingPerHead128` global instance not found in `seams.cpp`",
        ))
        return errs

    m_inst = re.search(r"\bthread_local\s+PendingPerHead128\s+(\w+)", seams_musa)
    assert m_inst is not None
    inst_name = m_inst.group(1)

    # Find consumption block `if (g_pending_ph128.valid) { ... }`
    consume_pat = re.compile(rf"\bif\s*\(\s*{re.escape(inst_name)}\.valid\s*\)\s*\{{")
    consume_blocks: List[str] = []
    for m in consume_pat.finditer(seams_musa):
        cblk = seams_musa[m.end():find_matching_brace(seams_musa, m.end() - 1)]
        if re.search(r"imma_lookup_u4_dense|imma_u4_dense_decode_perhead128", cblk):
            consume_blocks.append(cblk)

    if not consume_blocks:
        errs.append(Violation(
            "R2_SEAMS_PENDING_PH128_CONSUME_MISSING",
            f"No `if ({inst_name}.valid)` consumption block calling `imma_u4_dense_decode_perhead128` in `seams.cpp`",
        ))
        return errs

    cblk = consume_blocks[0]
    # Required fail-closed guards:
    #   n_in in {2048, 4096}, smooth_off == 0, asym_group == 0, !is_u3, !opt_.dump
    has_nin = bool(
        re.search(r"\bn_in\s*==\s*2048\b", cblk) and re.search(r"\bn_in\s*==\s*4096\b", cblk)
    )
    has_smooth = bool(re.search(r"smooth_off\s*==\s*0u?", cblk))
    has_asym = bool(re.search(r"asym_group\s*==\s*0\b", cblk))
    has_not_u3 = bool(re.search(r"!\s*[\w\->.]*is_u3\b|is_u3\s*==\s*false", cblk))
    has_not_dump = bool(re.search(r"!\s*[\w\->.]*opt_\.dump\b|opt_\.dump\s*==\s*false", cblk))
    if not (has_nin and has_smooth and has_asym and has_not_u3 and has_not_dump):
        missing = [
            k for k, ok in (
                ("n_in in {2048,4096}", has_nin),
                ("smooth_off == 0", has_smooth),
                ("asym_group == 0", has_asym),
                ("!is_u3", has_not_u3),
                ("!opt_.dump", has_not_dump),
            )
            if not ok
        ]
        errs.append(Violation(
            "R2_SEAMS_PH128_GUARD_INCOMPLETE",
            f"`PendingPerHead128` consumption missing required fail-closed guard(s): {', '.join(missing)}",
        ))

    # Must clear the pending flag unconditionally (both on consume AND on mismatch/fallback!)
    # Check: either cleared right at top of `if (inst.valid)` BEFORE branch, OR cleared at bottom
    # after inner `if` (e.g. `inst = {};` / `inst.valid = false;` / `clear_pending_ph128();`).
    clear_pat = re.compile(
        rf"(?:\b{re.escape(inst_name)}\s*=\s*(?:PendingPerHead128\s*)?\{{\s*\}}\s*;|"
        rf"\b{re.escape(inst_name)}\.valid\s*=\s*false\s*;|"
        r"\b(?:clear|reset|flush)_pending_(?:ph128|perhead128)\s*\(\s*\)\s*;)"
    )
    # Strip inner nested `{ ... }` blocks while preserving empty aggregate init `{}` at depth 0
    top_level_chars: List[str] = []
    depth = 0
    ci, cn = 0, len(cblk)
    while ci < cn:
        ch = cblk[ci]
        if ch == "{":
            if depth == 0:
                m_empty = re.match(r"\{\s*\}", cblk[ci:])
                if m_empty:
                    top_level_chars.append(m_empty.group(0))
                    ci += m_empty.end()
                    continue
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif depth == 0:
            top_level_chars.append(ch)
        ci += 1
    top_level = "".join(top_level_chars)
    # Also ensure we do NOT re-arm `inst = p;` after failure without clearing!
    rearms_after_fail = bool(re.search(rf"\b{re.escape(inst_name)}\s*=\s*p\s*;", cblk))
    top_clears = bool(clear_pat.search(top_level))
    if not top_clears or rearms_after_fail:
        errs.append(Violation(
            "R2_SEAMS_PH128_STALE_FLAG_LEAK",
            f"`if ({inst_name}.valid)` must unconditionally clear flag at top-level (even on mismatch/failure) and never re-arm stale flag",
        ))

    # Check DeferMoeCombineGuard destructor also clears pending ph128 on scope exit
    guard_body = extract_struct_body(seams_musa, "DeferMoeCombineGuard")
    if guard_body is not None:
        if not clear_pat.search(guard_body):
            errs.append(Violation(
                "R2_SEAMS_PH128_GUARD_DTOR_LEAK",
                "`DeferMoeCombineGuard` destructor must clear pending `PendingPerHead128` on scope exit",
            ))
    return errs


def audit_all_sources(sources: Dict[str, str]) -> List[Violation]:
    errs: List[Violation] = []
    errs.extend(audit_r1_layout_and_kernel(sources["u4_hpp"], sources["u4_hip"]))
    errs.extend(audit_r2_gdn_fusion(sources["gdn_hip"], sources["gdn_seams"]))
    errs.extend(audit_r2_qsa_fusion(sources["qsa_hip"], sources["qsa_seams"]))
    errs.extend(audit_r2_seams_pending_ph128(sources["gm_seams"]))
    return errs


# =============================================================================
# Section 3: Standalone C++20 Oracle (0-ULP + Outlier + 256T Guarded-SMEM + 7 FIs)
# =============================================================================

CPP20_ORACLE_SRC = r'''
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// ============================================================================
// 1. Exact ImmaPerHead128X Layout Contract (Zero-Alloc, fits in e->q8_ Q8_1!)
// ============================================================================
struct alignas(16) ImmaPerHead128X {
    uint32_t u8[1024];    // 4,096 B (4096 uint8 codes, +128 centered)
    float    h_scale[32]; //   128 B (32 x 128-dim head scales)
    int32_t  h_bias[32];  //   128 B (32 x int32_t(131072 - (h_sum << 3)))
};
static_assert(sizeof(ImmaPerHead128X) == 4352u, "ImmaPerHead128X must be exactly 4,352 B");
static_assert(sizeof(ImmaPerHead128X) <= 4608u, "ImmaPerHead128X must fit inside Q8_1 4,608 B/row");
static_assert(alignof(ImmaPerHead128X) == 16u, "ImmaPerHead128X must be 16-byte aligned");

static inline uint32_t f2u(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

static inline uint32_t dp4a_u32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t sum = c;
    for (int i = 0; i < 4; ++i) {
        uint32_t aa = (a >> (i * 8)) & 0xFFu;
        uint32_t bb = (b >> (i * 8)) & 0xFFu;
        sum += aa * bb;
    }
    return sum;
}

// Faulty signed dp4a (simulates classic DevOps bug: treating u8 0..255 as int8 -128..127!)
static inline int32_t dp4a_signed_bug(uint32_t a, uint32_t b, int32_t c) {
    int32_t sum = c;
    for (int i = 0; i < 4; ++i) {
        int8_t aa = static_cast<int8_t>((a >> (i * 8)) & 0xFFu);
        int8_t bb = static_cast<int8_t>((b >> (i * 8)) & 0xFFu);
        sum += int32_t(aa) * int32_t(bb);
    }
    return sum;
}

// ============================================================================
// 2. Exact Contig64 U4 Weight Packer (bit-exact mirror of imma_pack_u4_rows_grid)
// ============================================================================
struct PackedU4Matrix {
    int n_in = 0;
    int n_out = 0;
    int n_pad = 0;
    std::vector<uint32_t> w_u32;   // 4 uint32 per uint4
    std::vector<float> w_scales;
    std::vector<uint32_t> w_sums;
    std::vector<uint8_t> raw_q;    // [n_pad][n_in] in [0..15]
};

static PackedU4Matrix pack_u4_matrix(int n_in, int n_out, const std::vector<uint8_t>& q_rows,
                                     const std::vector<float>& scales) {
    PackedU4Matrix m;
    m.n_in = n_in;
    m.n_out = n_out;
    m.n_pad = ((n_out + 63) / 64) * 64;
    const int k128 = n_in / 128;
    const size_t total_u4 = size_t(m.n_pad / 64) * size_t(k128) * 256u;
    m.w_u32.assign(total_u4 * 4u, 0u);
    m.w_scales.assign(m.n_pad, 0.0f);
    m.w_sums.assign(m.n_pad, 0u);
    m.raw_q.assign(size_t(m.n_pad) * size_t(n_in), 8u);

    for (int r = 0; r < n_out; ++r) {
        m.w_scales[r] = scales[r];
        uint32_t ws = 0u;
        for (int k = 0; k < n_in; ++k) {
            uint8_t qv = q_rows[size_t(r) * size_t(n_in) + size_t(k)] & 0xFu;
            m.raw_q[size_t(r) * size_t(n_in) + size_t(k)] = qv;
            ws += qv;
        }
        m.w_sums[r] = ws;
    }

    for (int r = 0; r < m.n_pad; ++r) {
        const int b64 = r >> 6;
        const int r64 = r & 63;
        const int sub = r64 >> 4;
        const int r16 = r64 & 15;
        const uint8_t* qp = &m.raw_q[size_t(r) * size_t(n_in)];
        for (int kt = 0; kt < k128; ++kt) {
            const int kbase = kt * 128;
            const size_t tile_u4_base = ((size_t(b64) * size_t(k128) + size_t(kt)) * 4u + size_t(sub)) * 64u;
            for (int k4 = 0; k4 < 4; ++k4) {
                const int lane = (r16 << 2) | k4;
                uint32_t* out_p = &m.w_u32[(tile_u4_base + size_t(lane)) * 4u];
                for (int p = 0; p < 4; ++p) {
                    const int off_e = kbase + (2 * p + 0) * 16 + k4 * 4;
                    const int off_o = kbase + (2 * p + 1) * 16 + k4 * 4;
                    const uint32_t b0 = (uint32_t(qp[off_e + 0]) & 0xFu) | ((uint32_t(qp[off_o + 0]) & 0xFu) << 4);
                    const uint32_t b1 = (uint32_t(qp[off_e + 1]) & 0xFu) | ((uint32_t(qp[off_o + 1]) & 0xFu) << 4);
                    const uint32_t b2 = (uint32_t(qp[off_e + 2]) & 0xFu) | ((uint32_t(qp[off_o + 2]) & 0xFu) << 4);
                    const uint32_t b3 = (uint32_t(qp[off_e + 3]) & 0xFu) | ((uint32_t(qp[off_o + 3]) & 0xFu) << 4);
                    out_p[p] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            }
        }
    }
    return m;
}

// ============================================================================
// 3. Upstream Per-Head-128 Quantizers (GDN 1x128 & QSA 2x128 with sigmoid)
// ============================================================================
static inline uint8_t quant_u8_elem(float v, float inv) {
    float qf = std::nearbyint(v * inv);
    int qi = int(qf);
    if (qi < -127) qi = -127;
    if (qi > 127) qi = 127;
    return uint8_t(qi + 128);
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static void quantize_perhead128_row(const float* x, int n_in, ImmaPerHead128X& out,
                                    bool fault_zero_div_nan = false) {
    std::memset(&out, 0, sizeof(out));
    const int n_heads = n_in / 128;
    for (int h = 0; h < n_heads; ++h) {
        const float* xp = x + h * 128;
        float amax = 0.0f;
        for (int i = 0; i < 128; ++i) {
            float a = std::fabs(xp[i]);
            if (a > amax) amax = a;
        }
        float sc = 0.0f;
        float inv = 0.0f;
        if (fault_zero_div_nan) {
            sc = amax * (1.0f / 127.0f);
            inv = 127.0f / amax; // BUG: div by 0 when amax == 0 -> Inf -> 0*Inf = NaN!
        } else if (amax > 0.0f) {
            sc = amax * (1.0f / 127.0f);
            inv = 127.0f / amax;
        }
        out.h_scale[h] = sc;
        uint32_t h_sum = 0u;
        for (int w = 0; w < 32; ++w) {
            uint32_t packed = 0u;
            for (int b = 0; b < 4; ++b) {
                uint8_t u = 128u;
                if (fault_zero_div_nan) {
                    float prod = xp[w * 4 + b] * inv;
                    if (std::isnan(prod)) {
                        out.h_scale[h] = std::numeric_limits<float>::quiet_NaN();
                    }
                    u = quant_u8_elem(xp[w * 4 + b], inv);
                } else if (amax > 0.0f) {
                    u = quant_u8_elem(xp[w * 4 + b], inv);
                }
                h_sum += u;
                packed |= (uint32_t(u) << (b * 8));
            }
            out.u8[h * 32 + w] = packed;
        }
        out.h_bias[h] = int32_t(131072u) - int32_t(h_sum << 3);
    }
}

// QSA merge epilogue: 256-dim head * sigmoid(qg_gate) -> TWO independent 128-dim blocks!
static void quantize_qsa_mulsig_perhead128_row(const float* att, const float* qg_full,
                                               int n_qsa_heads, ImmaPerHead128X& out) {
    std::vector<float> gated(size_t(n_qsa_heads) * 256u, 0.0f);
    for (int h = 0; h < n_qsa_heads; ++h) {
        const float* a_h = att + size_t(h) * 256u;
        const float* g_h = qg_full + size_t(h) * 512u + 256u;
        for (int i = 0; i < 256; ++i) {
            gated[size_t(h) * 256u + size_t(i)] = a_h[i] * sigmoid_f32(g_h[i]);
        }
    }
    quantize_perhead128_row(gated.data(), n_qsa_heads * 256, out, false);
}

// Full-row 4096 baseline quantizer (legacy `fast_quant_compact_u8`)
struct FullRowCompactX {
    std::vector<uint32_t> u8;
    float scale = 0.0f;
    uint32_t xsum = 0u;
};

static FullRowCompactX quantize_fullrow_u8(const float* x, int n_in) {
    FullRowCompactX cx;
    cx.u8.assign(n_in / 4, 0x80808080u);
    float amax = 0.0f;
    for (int i = 0; i < n_in; ++i) amax = std::fmax(amax, std::fabs(x[i]));
    cx.scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t xs = 0u;
    for (int w = 0; w < n_in / 4; ++w) {
        uint32_t pk = 0u;
        for (int b = 0; b < 4; ++b) {
            uint8_t u = (amax > 0.0f) ? quant_u8_elem(x[w * 4 + b], inv) : 128u;
            xs += u;
            pk |= (uint32_t(u) << (b * 8));
        }
        cx.u8[w] = pk;
    }
    cx.xsum = xs;
    return cx;
}

// ============================================================================
// 4. Guarded-SMEM + 256-Thread Cooperative CTA Simulator (OOB/Uninit/RAW/WAR/WAW)
// ============================================================================
struct RaceError : public std::runtime_error {
    std::string code;
    RaceError(const std::string& c, const std::string& m) : std::runtime_error(c + ": " + m), code(c) {}
};

struct GuardedSmem {
    int cap_words = 0;
    int epoch = 1;
    std::vector<uint32_t> data;
    std::vector<int> init_mark;
    std::vector<int> write_epoch;
    std::vector<int> write_tid;
    std::vector<int> read_epoch;
    std::vector<int> read_tid;

    explicit GuardedSmem(int words)
        : cap_words(words),
          data(words, 0u),
          init_mark(words, 0),
          write_epoch(words, 0),
          write_tid(words, -1),
          read_epoch(words, 0),
          read_tid(words, -1) {}

    void check_bounds(int idx) const {
        if (idx < 0 || idx >= cap_words) {
            throw RaceError("SMEM_OOB", "index=" + std::to_string(idx) + " cap=" + std::to_string(cap_words));
        }
    }

    void write_u32(int idx, uint32_t v, int tid) {
        check_bounds(idx);
        if (read_epoch[idx] == epoch && read_tid[idx] != tid) {
            throw RaceError("SMEM_WAR_RACE", "idx=" + std::to_string(idx) + " tid=" + std::to_string(tid));
        }
        if (write_epoch[idx] == epoch && write_tid[idx] != tid) {
            throw RaceError("SMEM_WAW_RACE", "idx=" + std::to_string(idx) + " tid=" + std::to_string(tid));
        }
        data[idx] = v;
        init_mark[idx] = 1;
        write_epoch[idx] = epoch;
        write_tid[idx] = tid;
    }

    uint32_t read_u32(int idx, int tid) {
        check_bounds(idx);
        if (!init_mark[idx]) {
            throw RaceError("SMEM_UNINIT", "idx=" + std::to_string(idx) + " tid=" + std::to_string(tid));
        }
        if (write_epoch[idx] == epoch && write_tid[idx] != tid) {
            throw RaceError("SMEM_RAW_RACE", "idx=" + std::to_string(idx) + " tid=" + std::to_string(tid));
        }
        read_epoch[idx] = epoch;
        read_tid[idx] = tid;
        return data[idx];
    }

    void write_f32(int idx, float f, int tid) { write_u32(idx, f2u(f), tid); }
    float read_f32(int idx, int tid) {
        uint32_t u = read_u32(idx, tid);
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        return f;
    }

    void barrier() { ++epoch; }
};

static std::vector<int> make_schedule(int n_threads, int bias, int epoch) {
    std::vector<int> order(n_threads);
    if (bias == 0) {
        for (int i = 0; i < n_threads; ++i) order[i] = i;
    } else if (bias == 1) {
        if (epoch & 1) {
            for (int i = 0; i < n_threads; ++i) order[i] = n_threads - 1 - i;
        } else {
            for (int i = 0; i < n_threads; ++i) order[i] = i;
        }
    } else if (bias == 2) {
        int idx = 0;
        for (int lane = 0; lane < 32; ++lane) {
            for (int w = 0; w < n_threads / 32; ++w) {
                order[idx++] = w * 32 + lane;
            }
        }
    } else {
        for (int i = 0; i < n_threads; ++i) order[i] = n_threads - 1 - i;
    }
    return order;
}

// ============================================================================
// 5. 256-CTA Per-Head-128 Consumer Kernel Simulation + Fault Injection Hooks
// ============================================================================
enum class FaultMode {
    None = 0,
    SignedDp4a,
    MissWsuShift7,
    MissHBias,
    DupHBias4x,
    MissWarBarrier,
    WrongU8Offset,
};

template <int R>
static void run_256cta_perhead128_sim(const PackedU4Matrix& mat,
                                      const std::vector<ImmaPerHead128X>& xs,
                                      int rows, float out_scale,
                                      int sched_bias, FaultMode fault,
                                      std::vector<float>& y_out,
                                      int* out_kloop_barriers) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    constexpr int k_p = kStride >> 5; // 8, 4, 2
    const int n_in = mat.n_in;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int n_passes = k_u32 / kStride;
    const int blocks8 = mat.n_pad >> 3;

    int observed_kloop_barriers = -1;

    for (int b8 = 0; b8 < blocks8; ++b8) {
        const int b64 = b8 >> 3;
        const int sub8 = b8 & 7;
        // Union SMEM: 512 uint32 words = 2,048 B (<= 2,500 B budget!)
        GuardedSmem sm(512);
        std::array<float, 256> facc0{};
        std::array<float, 256> facc1{};
        int kloop_bars = 0;

        auto run_phase = [&](const std::function<void(int)>& fn) {
            auto ord = make_schedule(256, sched_bias, sm.epoch);
            for (int tid : ord) fn(tid);
        };

        auto load_chunk = [&](int p, int tid) {
            if constexpr (R == 2) {
                const int off = p * 256 + tid;
                const int off_use = (fault == FaultMode::WrongU8Offset) ? ((off + 32) % k_u32) : off;
                sm.write_u32(tid, xs[0].u8[off_use], tid);
                sm.write_u32(256 + tid, (1 < rows) ? xs[1].u8[off_use] : 0x80808080u, tid);
            } else if constexpr (R == 4) {
                const int ri = tid >> 7;
                const int wi = tid & 127;
                const int off = p * 128 + wi;
                const int off_use = (fault == FaultMode::WrongU8Offset) ? ((off + 32) % k_u32) : off;
                sm.write_u32(ri * 128 + wi, (ri < rows) ? xs[ri].u8[off_use] : 0x80808080u, tid);
                sm.write_u32((ri + 2) * 128 + wi, (ri + 2 < rows) ? xs[ri + 2].u8[off_use] : 0x80808080u, tid);
            } else {
                const int ri = tid >> 6;
                const int wi = tid & 63;
                const int off = p * 64 + wi;
                const int off_use = (fault == FaultMode::WrongU8Offset) ? ((off + 32) % k_u32) : off;
                sm.write_u32(ri * 64 + wi, (ri < rows) ? xs[ri].u8[off_use] : 0x80808080u, tid);
                sm.write_u32((ri + 4) * 64 + wi, (ri + 4 < rows) ? xs[ri + 4].u8[off_use] : 0x80808080u, tid);
            }
        };

        // Initial chunk load + RAW barrier
        run_phase([&](int tid) { load_chunk(0, tid); });
        sm.barrier();

        for (int p = 0; p < n_passes; ++p) {
            // Compute pass: ZERO __syncthreads() inside compute body!
            run_phase([&](int tid) {
                const int lane32 = tid & 31;
                const int k_sub = tid >> 5;
                const int k4 = tid & 3;
                const int r_grp = k_sub / k_p;
                const int kt = k_sub & (k_p - 1);
                const int r_base = r_grp * 2;
                const int head_g = p * k_p + kt;

                const size_t w_u4_idx = size_t(b64) * size_t(k128) * 256u
                                      + size_t(sub8 * 32 + lane32)
                                      + size_t(head_g) * 256u;
                const uint32_t* wv = &mat.w_u32[w_u4_idx * 4u];
                const int xp0_base = r_base * kStride + kt * 32 + k4;
                const int xp1_base = xp0_base + kStride;

                uint32_t d0 = 0u, d1 = 0u, wsu_g = 0u;
                int32_t sd0_bug = 0, sd1_bug = 0;

                for (int word_i = 0; word_i < 4; ++word_i) {
                    const uint32_t ww = wv[word_i];
                    const uint32_t lo = ww & 0x0F0F0F0Fu;
                    const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
                    const int off = word_i * 8;
                    const uint32_t x0_lo = sm.read_u32(xp0_base + off, tid);
                    const uint32_t x0_hi = sm.read_u32(xp0_base + off + 4, tid);
                    const uint32_t x1_lo = sm.read_u32(xp1_base + off, tid);
                    const uint32_t x1_hi = sm.read_u32(xp1_base + off + 4, tid);

                    // On-the-fly unsigned __dp4a for per-128 wsu_g (shared across r_base and r_base+1!)
                    wsu_g = dp4a_u32(lo, 0x01010101u, wsu_g);
                    wsu_g = dp4a_u32(hi, 0x01010101u, wsu_g);

                    if (fault == FaultMode::SignedDp4a) {
                        sd0_bug = dp4a_signed_bug(lo, x0_lo, sd0_bug);
                        sd0_bug = dp4a_signed_bug(hi, x0_hi, sd0_bug);
                        sd1_bug = dp4a_signed_bug(lo, x1_lo, sd1_bug);
                        sd1_bug = dp4a_signed_bug(hi, x1_hi, sd1_bug);
                    } else {
                        d0 = dp4a_u32(lo, x0_lo, d0);
                        d0 = dp4a_u32(hi, x0_hi, d0);
                        d1 = dp4a_u32(lo, x1_lo, d1);
                        d1 = dp4a_u32(hi, x1_hi, d1);
                    }
                }

                const uint32_t w_bias = (fault == FaultMode::MissWsuShift7) ? 0u : (wsu_g << 7);
                int32_t c0 = (fault == FaultMode::SignedDp4a)
                    ? (sd0_bug - int32_t(w_bias))
                    : int32_t(d0 - w_bias);
                int32_t c1 = (fault == FaultMode::SignedDp4a)
                    ? (sd1_bug - int32_t(w_bias))
                    : int32_t(d1 - w_bias);

                const bool add_bias = (fault == FaultMode::MissHBias) ? false
                                    : (fault == FaultMode::DupHBias4x) ? true
                                    : (k4 == 0);
                if (add_bias) {
                    if (r_base + 0 < rows) c0 += xs[r_base + 0].h_bias[head_g];
                    if (r_base + 1 < rows) c1 += xs[r_base + 1].h_bias[head_g];
                }
                if (r_base + 0 < rows) {
                    facc0[tid] = std::fmaf(float(c0), xs[r_base + 0].h_scale[head_g], facc0[tid]);
                }
                if (r_base + 1 < rows) {
                    facc1[tid] = std::fmaf(float(c1), xs[r_base + 1].h_scale[head_g], facc1[tid]);
                }
            });

            if (p + 1 < n_passes) {
                if (fault != FaultMode::MissWarBarrier) {
                    sm.barrier();
                    ++kloop_bars;
                }
                run_phase([&](int tid) { load_chunk(p + 1, tid); });
                sm.barrier();
                ++kloop_bars;
            }
        }

        if (observed_kloop_barriers < 0) observed_kloop_barriers = kloop_bars;

        // Retire K-loop sm.sx reads before reusing sm[0..511] for 0-shfl 4-lane FP32 reduction!
        sm.barrier();
        run_phase([&](int tid) {
            sm.write_f32(tid, facc0[tid], tid);
            sm.write_f32(256 + tid, facc1[tid], tid);
        });
        sm.barrier();
        run_phase([&](int tid) {
            if ((tid & 3) == 0) {
                facc0[tid] = (sm.read_f32(tid, tid) + sm.read_f32(tid + 1, tid))
                           + (sm.read_f32(tid + 2, tid) + sm.read_f32(tid + 3, tid));
                facc1[tid] = (sm.read_f32(256 + tid, tid) + sm.read_f32(256 + tid + 1, tid))
                           + (sm.read_f32(256 + tid + 2, tid) + sm.read_f32(256 + tid + 3, tid));
            }
        });
        sm.barrier();
        run_phase([&](int tid) {
            const int k4 = tid & 3;
            if (k4 == 0) {
                const int lane32 = tid & 31;
                const int k_sub = tid >> 5;
                const int r_grp = k_sub / k_p;
                const int kt = k_sub & (k_p - 1);
                const int r_base = r_grp * 2;
                const int rslot = kt * 8 + (lane32 >> 2);
                sm.write_f32((r_base + 0) * (k_p * 8) + rslot, facc0[tid], tid);
                sm.write_f32((r_base + 1) * (k_p * 8) + rslot, facc1[tid], tid);
            }
        });
        sm.barrier();
        run_phase([&](int tid) {
            if (tid < 8) {
                const int mr = b8 * 8 + tid;
                if (mr < mat.n_out) {
                    const float ws = mat.w_scales[mr] * out_scale;
                    for (int ri = 0; ri < R; ++ri) {
                        if (ri < rows) {
                            float tot = 0.0f;
                            for (int k = 0; k < k_p; ++k) {
                                tot += sm.read_f32(ri * (k_p * 8) + k * 8 + tid, tid);
                            }
                            y_out[size_t(ri) * size_t(mat.n_out) + size_t(mr)] = tot * ws;
                        }
                    }
                }
            }
        });
    }
    if (out_kloop_barriers) *out_kloop_barriers = observed_kloop_barriers;
}

// Scalar 4-lane reference matching the exact accumulation tree of 256-CTA consumer
template <int R>
static std::vector<float> ref_256cta_perhead128(const PackedU4Matrix& mat,
                                                const std::vector<ImmaPerHead128X>& xs,
                                                int rows, float out_scale) {
    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    constexpr int k_p = kStride >> 5;
    const int n_in = mat.n_in;
    const int n_passes = (n_in >> 2) / kStride;
    std::vector<float> y(size_t(rows) * size_t(mat.n_out), 0.0f);

    for (int ri = 0; ri < rows; ++ri) {
        for (int mr = 0; mr < mat.n_out; ++mr) {
            float tot = 0.0f;
            for (int kt = 0; kt < k_p; ++kt) {
                float lane_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int p = 0; p < n_passes; ++p) {
                    const int g = p * k_p + kt;
                    const float h_sc = xs[ri].h_scale[g];
                    for (int k4 = 0; k4 < 4; ++k4) {
                        uint32_t dot = 0u, wsu = 0u;
                        for (int wp = 0; wp < 4; ++wp) {
                            for (int half = 0; half < 2; ++half) {
                                const int k0 = g * 128 + (2 * wp + half) * 16 + k4 * 4;
                                for (int b = 0; b < 4; ++b) {
                                    uint32_t wv = mat.raw_q[size_t(mr) * size_t(n_in) + size_t(k0 + b)];
                                    uint32_t xw = xs[ri].u8[(k0 + b) >> 2];
                                    uint32_t xv = (xw >> (((k0 + b) & 3) * 8)) & 0xFFu;
                                    dot += wv * xv;
                                    wsu += wv;
                                }
                            }
                        }
                        int32_t c = int32_t(dot - (wsu << 7));
                        if (k4 == 0) c += xs[ri].h_bias[g];
                        lane_acc[k4] = std::fmaf(float(c), h_sc, lane_acc[k4]);
                    }
                }
                tot += (lane_acc[0] + lane_acc[1]) + (lane_acc[2] + lane_acc[3]);
            }
            y[size_t(ri) * size_t(mat.n_out) + size_t(mr)] = tot * (mat.w_scales[mr] * out_scale);
        }
    }
    return y;
}

// ============================================================================
// 6. Test Generators & Algorithm G Coordinate Matrix
// ============================================================================
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * float(double(next() >> 11) * (1.0 / double(1ULL << 53)));
    }
};

enum class HeadPattern {
    AllZeroSingleHead = 0,
    AllZeroFullRow,
    SingleHead1e4OutlierOthers1e_2,
    NegZeroAndSubnormal,
    ExactMaxW15X255Boundary,
    SignedCancelExtreme,
};

static const char* pattern_name(HeadPattern p) {
    switch (p) {
        case HeadPattern::AllZeroSingleHead: return "all_zero_single_head";
        case HeadPattern::AllZeroFullRow: return "all_zero_full_row";
        case HeadPattern::SingleHead1e4OutlierOthers1e_2: return "single_head_1e4_outlier_others_1e-2";
        case HeadPattern::NegZeroAndSubnormal: return "neg_zero_and_subnormal";
        case HeadPattern::ExactMaxW15X255Boundary: return "exact_max_w15_x255_boundary";
        case HeadPattern::SignedCancelExtreme: return "signed_cancel_extreme";
    }
    return "unknown";
}

static void fill_pattern_row(HeadPattern pat, int n_in, int row_idx, SplitMix64& rng,
                             std::vector<float>& x_row) {
    x_row.assign(n_in, 0.0f);
    const int n_heads = n_in / 128;
    switch (pat) {
        case HeadPattern::AllZeroSingleHead:
            for (int h = 0; h < n_heads; ++h) {
                if (h == (row_idx % n_heads)) continue; // exactly one all-zero head
                for (int i = 0; i < 128; ++i) x_row[h * 128 + i] = rng.uniform(-3.0f, 3.0f);
            }
            break;
        case HeadPattern::AllZeroFullRow:
            // Entire row is zero (+0.0f and -0.0f)
            for (int i = 0; i < n_in; ++i) x_row[i] = (i & 1) ? -0.0f : 0.0f;
            break;
        case HeadPattern::SingleHead1e4OutlierOthers1e_2:
            for (int i = 0; i < 128; ++i) {
                x_row[i] = (i == 7) ? 10000.0f : rng.uniform(-5000.0f, 5000.0f);
            }
            for (int h = 1; h < n_heads; ++h) {
                for (int i = 0; i < 128; ++i) x_row[h * 128 + i] = rng.uniform(-0.01f, 0.01f);
            }
            break;
        case HeadPattern::NegZeroAndSubnormal:
            for (int h = 0; h < n_heads; ++h) {
                for (int i = 0; i < 128; ++i) {
                    if (h == 0) x_row[i] = (i & 1) ? -0.0f : 1.0e-40f;
                    else if (h == 1) x_row[128 + i] = -0.0f;
                    else x_row[h * 128 + i] = ((i & 3) == 0) ? -1.4e-42f : rng.uniform(-1e-6f, 1e-6f);
                }
            }
            break;
        case HeadPattern::ExactMaxW15X255Boundary:
            for (int h = 0; h < n_heads; ++h) {
                for (int i = 0; i < 128; ++i) {
                    x_row[h * 128 + i] = (h & 1) ? -127.0f : 127.0f;
                }
            }
            break;
        case HeadPattern::SignedCancelExtreme:
            for (int h = 0; h < n_heads; ++h) {
                for (int i = 0; i < 128; ++i) {
                    x_row[h * 128 + i] = ((i & 1) == 0) ? 64.0f : -64.0f;
                }
            }
            break;
    }
}

// ============================================================================
// 7. PendingPerHead128 Fail-Closed State Machine Contract Table
// ============================================================================
struct PendingPh128State {
    const void* q8 = nullptr;
    int n_in = 0;
    int rows = 0;
    void* stream = nullptr;
    bool valid = false;
};

struct U4MetaView {
    int n_in = 4096;
    size_t smooth_off = 0;
    int asym_group = 0;
    bool is_u3 = false;
};

static bool try_consume_pending_ph128(PendingPh128State& st, const U4MetaView* u4,
                                      bool opt_dump, bool xq_is_half,
                                      const void* xq, int rows, void* stream,
                                      int rows_per_x, int w_n_out) {
    if (!st.valid) return false;
    const PendingPh128State p = st;
    st = {}; // ALWAYS clear unconditionally (prevents stale-flag leak on any mismatch!)
    if (opt_dump || xq_is_half || !u4) return false;
    if (rows_per_x != 0 && rows_per_x != w_n_out) return false;
    if (p.q8 != xq || p.rows != rows || p.stream != stream) return false;
    if (u4->n_in != 2048 && u4->n_in != 4096) return false;
    if (u4->n_in != p.n_in) return false;
    if (u4->smooth_off != 0u || u4->asym_group != 0 || u4->is_u3) return false;
    return true;
}

// ============================================================================
// Main Test Driver
// ============================================================================
int main() {
    SplitMix64 rng(0x5834A11CE2026ULL);

    // ------------------------------------------------------------------------
    // Part A: Exact Single-Head Algebraic 0-ULP Identity Verification
    //   int32(dot - (wsu_g<<7)) * h_sc + int32(131072 - (h_sum<<3)) * h_sc
    //   and merged-int int32(dot - (wsu_g<<7) + 131072 - (h_sum<<3)) * h_sc
    //   vs exact sum_{k=0..127} (w_k - 8) * (x_k - 128) * h_sc
    // ------------------------------------------------------------------------
    {
        std::vector<float> test_scales = {0.0f, 1.0f, 0.25f, 0.0078125f, 1.0f / 127.0f, 10000.0f / 127.0f, 1e-4f / 127.0f};
        for (int trial = 0; trial < 256; ++trial) {
            uint8_t w[128], x[128];
            for (int k = 0; k < 128; ++k) {
                if (trial == 0) { w[k] = 15u; x[k] = 255u; }
                else if (trial == 1) { w[k] = 0u; x[k] = 0u; }
                else if (trial == 2) { w[k] = 15u; x[k] = 0u; }
                else if (trial == 3) { w[k] = 0u; x[k] = 255u; }
                else if (trial == 4) { w[k] = 8u; x[k] = 128u; }
                else {
                    w[k] = uint8_t(rng.next() & 15u);
                    x[k] = uint8_t(rng.next() & 255u);
                }
            }
            uint32_t dot = 0u, wsu = 0u, hsum = 0u;
            int64_t exact_int = 0;
            for (int k = 0; k < 128; ++k) {
                dot += uint32_t(w[k]) * uint32_t(x[k]);
                wsu += uint32_t(w[k]);
                hsum += uint32_t(x[k]);
                exact_int += int64_t(int(w[k]) - 8) * int64_t(int(x[k]) - 128);
            }
            const int32_t term_w = int32_t(dot - (wsu << 7));
            const int32_t term_b = int32_t(131072u - (hsum << 3));
            const int32_t merged_int = term_w + term_b;
            if (int64_t(merged_int) != exact_int) {
                std::fprintf(stderr, "FAIL_ALGEBRA_INT trial=%d got=%d want=%lld\n",
                             trial, merged_int, (long long)exact_int);
                return 1;
            }
            // Exact 0-ULP float equality across all scales for merged-int centering
            for (float h_sc : test_scales) {
                const float got_merged = float(merged_int) * h_sc;
                const float want_exact = float(exact_int) * h_sc;
                if (f2u(got_merged) != f2u(want_exact)) {
                    std::fprintf(stderr, "FAIL_ALGEBRA_0ULP_MERGED trial=%d sc=%g got=%08x want=%08x\n",
                                 trial, h_sc, f2u(got_merged), f2u(want_exact));
                    return 2;
                }
                // For exact power-of-2 scales (1, 0.25, 2^-7), split form `term_w*h_sc + term_b*h_sc` is strictly 0-ULP!
                // At h_sc == 0.0f, IEEE-754 (-0.0f) + (+0.0f) == +0.0f, so check exact numeric zero without NaN/Inf.
                if (h_sc == 0.0f) {
                    const float got_split = float(term_w) * h_sc + float(term_b) * h_sc;
                    if (!(got_split == 0.0f && want_exact == 0.0f)) {
                        std::fprintf(stderr, "FAIL_ALGEBRA_ZERO_SPLIT trial=%d got=%g want=%g\n",
                                     trial, got_split, want_exact);
                        return 3;
                    }
                } else if (h_sc == 1.0f || h_sc == 0.25f || h_sc == 0.0078125f) {
                    const float got_split = float(term_w) * h_sc + float(term_b) * h_sc;
                    if (f2u(got_split) != f2u(want_exact)) {
                        std::fprintf(stderr, "FAIL_ALGEBRA_0ULP_SPLIT trial=%d sc=%g got=%08x want=%08x\n",
                                     trial, h_sc, f2u(got_split), f2u(want_exact));
                        return 3;
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Part B: Algorithm G Full Matrix (head_pattern x rows x n_in x logical_n_out x schedule)
    // ------------------------------------------------------------------------
    const HeadPattern patterns[] = {
        HeadPattern::AllZeroSingleHead,
        HeadPattern::AllZeroFullRow,
        HeadPattern::SingleHead1e4OutlierOthers1e_2,
        HeadPattern::NegZeroAndSubnormal,
        HeadPattern::ExactMaxW15X255Boundary,
        HeadPattern::SignedCancelExtreme,
    };
    const int n_ins[] = {2048, 4096};
    const int row_counts[] = {1, 2, 3, 4};

    for (int n_in : n_ins) {
        const int logical_outs[] = {64, 70}; // 70 tests non-multiple-of-8/64 OOB canary guard
        for (int n_out : logical_outs) {
            for (HeadPattern pat : patterns) {
                // Build weights tailored for exact boundary or random
                std::vector<uint8_t> q_rows(size_t(n_out) * size_t(n_in), 8u);
                std::vector<float> w_scales(n_out, 0.01f);
                for (int r = 0; r < n_out; ++r) {
                    w_scales[r] = (pat == HeadPattern::ExactMaxW15X255Boundary) ? 0.5f : rng.uniform(0.005f, 0.05f);
                    for (int k = 0; k < n_in; ++k) {
                        if (pat == HeadPattern::ExactMaxW15X255Boundary) {
                            q_rows[size_t(r) * size_t(n_in) + size_t(k)] = ((r + k) & 1) ? 15u : 0u;
                        } else {
                            q_rows[size_t(r) * size_t(n_in) + size_t(k)] = uint8_t(rng.next() & 15u);
                        }
                    }
                }
                const PackedU4Matrix mat = pack_u4_matrix(n_in, n_out, q_rows, w_scales);

                for (int rows : row_counts) {
                    std::vector<ImmaPerHead128X> xs(rows);
                    for (int ri = 0; ri < rows; ++ri) {
                        std::vector<float> xr;
                        fill_pattern_row(pat, n_in, ri, rng, xr);
                        quantize_perhead128_row(xr.data(), n_in, xs[ri], false);
                        // Verify no NaN/Inf in metadata
                        for (int h = 0; h < n_in / 128; ++h) {
                            if (!std::isfinite(xs[ri].h_scale[h])) {
                                std::fprintf(stderr, "FAIL_NONFINITE_SCALE pat=%s\n", pattern_name(pat));
                                return 4;
                            }
                        }
                    }

                    const int sched = (int(pat) + rows + (n_in == 4096 ? 1 : 0)) & 3;
                    const float out_scale = 0.75f;
                    // Allocate output with trailing canary sentinel to catch OOB writes when n_out=70
                    const float kCanary = -123456.75f;
                    std::vector<float> y_sim(size_t(rows) * size_t(n_out) + 16u, kCanary);
                    int kloop_bars = -1;
                    std::vector<float> y_ref;

                    if (rows <= 2) {
                        run_256cta_perhead128_sim<2>(mat, xs, rows, out_scale, sched, FaultMode::None, y_sim, &kloop_bars);
                        y_ref = ref_256cta_perhead128<2>(mat, xs, rows, out_scale);
                        const int exp_passes = (n_in >> 2) / 256;
                        if (kloop_bars != 2 * (exp_passes - 1)) {
                            std::fprintf(stderr, "FAIL_KLOOP_BARRIERS_R2 got=%d want=%d\n", kloop_bars, 2 * (exp_passes - 1));
                            return 5;
                        }
                    } else {
                        run_256cta_perhead128_sim<4>(mat, xs, rows, out_scale, sched, FaultMode::None, y_sim, &kloop_bars);
                        y_ref = ref_256cta_perhead128<4>(mat, xs, rows, out_scale);
                        const int exp_passes = (n_in >> 2) / 128;
                        if (kloop_bars != 2 * (exp_passes - 1)) {
                            std::fprintf(stderr, "FAIL_KLOOP_BARRIERS_R4 got=%d want=%d\n", kloop_bars, 2 * (exp_passes - 1));
                            return 6;
                        }
                    }

                    // Strict 0-ULP bit-exact match + finite check
                    for (size_t idx = 0; idx < y_ref.size(); ++idx) {
                        if (!std::isfinite(y_sim[idx])) {
                            std::fprintf(stderr, "FAIL_NONFINITE_OUT pat=%s n_in=%d rows=%d idx=%zu\n",
                                         pattern_name(pat), n_in, rows, idx);
                            return 7;
                        }
                        if (f2u(y_sim[idx]) != f2u(y_ref[idx])) {
                            std::fprintf(stderr, "FAIL_256CTA_0ULP pat=%s n_in=%d n_out=%d rows=%d idx=%zu got=%08x want=%08x\n",
                                         pattern_name(pat), n_in, n_out, rows, idx, f2u(y_sim[idx]), f2u(y_ref[idx]));
                            return 8;
                        }
                        if (pat == HeadPattern::AllZeroFullRow && y_sim[idx] != 0.0f) {
                            std::fprintf(stderr, "FAIL_ALL_ZERO_NONZERO got=%g\n", y_sim[idx]);
                            return 9;
                        }
                    }
                    // Verify trailing canary untouched (0 OOB writes)
                    for (size_t c = 0; c < 16u; ++c) {
                        if (f2u(y_sim[y_ref.size() + c]) != f2u(kCanary)) {
                            std::fprintf(stderr, "FAIL_OOB_CANARY_CLOBBER n_out=%d\n", n_out);
                            return 10;
                        }
                    }
                }
            }
        }
    }

    // Extra R=8 with rows=5 (tests R=8 template & rows < R masking across all 4 schedules)
    {
        const int n_in = 4096, n_out = 64, rows = 5;
        std::vector<uint8_t> q_rows(size_t(n_out) * size_t(n_in));
        std::vector<float> w_scales(n_out, 0.02f);
        for (size_t i = 0; i < q_rows.size(); ++i) q_rows[i] = uint8_t(rng.next() & 15u);
        const PackedU4Matrix mat = pack_u4_matrix(n_in, n_out, q_rows, w_scales);
        std::vector<ImmaPerHead128X> xs(rows);
        for (int ri = 0; ri < rows; ++ri) {
            std::vector<float> xr;
            fill_pattern_row(HeadPattern::AllZeroSingleHead, n_in, ri, rng, xr);
            quantize_perhead128_row(xr.data(), n_in, xs[ri], false);
        }
        const auto y_ref = ref_256cta_perhead128<8>(mat, xs, rows, 1.0f);
        for (int sb = 0; sb < 4; ++sb) {
            std::vector<float> y_sim(y_ref.size(), 0.0f);
            int kbars = -1;
            run_256cta_perhead128_sim<8>(mat, xs, rows, 1.0f, sb, FaultMode::None, y_sim, &kbars);
            for (size_t i = 0; i < y_ref.size(); ++i) {
                if (f2u(y_sim[i]) != f2u(y_ref[i])) {
                    std::fprintf(stderr, "FAIL_R8_0ULP sched=%d idx=%zu\n", sb, i);
                    return 11;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Part C: Outlier Precision Superiority (>= 10x better than full-row 4096!)
    //   Both GDN (1x128) and QSA (2x128 per 256-dim head)
    // ------------------------------------------------------------------------
    {
        const int n_in = 4096, n_out = 64;
        std::vector<uint8_t> q_rows(size_t(n_out) * size_t(n_in), 8u);
        std::vector<float> w_scales(n_out, 0.05f);
        // Output rows focus on non-outlier heads 1..31 (head 0 weights neutral = 8 -> 0)
        // so full-row 4096 scale (1e4 / 127 = 78.74) obliterates 1e-2 signal to zero!
        for (int r = 0; r < n_out; ++r) {
            for (int k = 128; k < n_in; ++k) {
                q_rows[size_t(r) * size_t(n_in) + size_t(k)] = uint8_t(rng.next() & 15u);
            }
        }
        const PackedU4Matrix mat = pack_u4_matrix(n_in, n_out, q_rows, w_scales);

        std::vector<float> x_f32;
        fill_pattern_row(HeadPattern::SingleHead1e4OutlierOthers1e_2, n_in, 0, rng, x_f32);

        // FP64 exact reference GEMV against quantized weights
        std::vector<double> y_fp64(n_out, 0.0);
        for (int r = 0; r < n_out; ++r) {
            double acc = 0.0;
            for (int k = 0; k < n_in; ++k) {
                double wv = double(int(mat.raw_q[size_t(r) * size_t(n_in) + size_t(k)]) - 8) * double(mat.w_scales[r]);
                acc += wv * double(x_f32[k]);
            }
            y_fp64[r] = acc;
        }

        // Per-Head-128 result
        std::vector<ImmaPerHead128X> ph(1);
        quantize_perhead128_row(x_f32.data(), n_in, ph[0], false);
        std::vector<float> y_ph(n_out, 0.0f);
        run_256cta_perhead128_sim<2>(mat, ph, 1, 1.0f, 0, FaultMode::None, y_ph, nullptr);

        // Full-row 4096 legacy result
        const FullRowCompactX cx = quantize_fullrow_u8(x_f32.data(), n_in);
        std::vector<float> y_full(n_out, 0.0f);
        for (int r = 0; r < n_out; ++r) {
            uint32_t dot = 0u;
            for (int k = 0; k < n_in; ++k) {
                uint32_t xv = (cx.u8[k >> 2] >> ((k & 3) * 8)) & 0xFFu;
                dot += uint32_t(mat.raw_q[size_t(r) * size_t(n_in) + size_t(k)]) * xv;
            }
            int32_t sd = int32_t(dot - (mat.w_sums[r] << 7) - (cx.xsum << 3) + (uint32_t(n_in) << 10));
            y_full[r] = float(sd) * (mat.w_scales[r] * cx.scale);
        }

        double l2_ref = 0.0, l2_ph = 0.0, l2_full = 0.0;
        for (int r = 0; r < n_out; ++r) {
            l2_ref += y_fp64[r] * y_fp64[r];
            double dp = double(y_ph[r]) - y_fp64[r];
            double df = double(y_full[r]) - y_fp64[r];
            l2_ph += dp * dp;
            l2_full += df * df;
        }
        const double rel_ph = std::sqrt(l2_ph) / std::sqrt(l2_ref);
        const double rel_full = std::sqrt(l2_full) / std::sqrt(l2_ref);
        if (!(rel_ph < 0.02 && rel_full > 10.0 * rel_ph)) {
            std::fprintf(stderr, "FAIL_OUTLIER_ADVANTAGE rel_ph=%.6g rel_full=%.6g ratio=%.2f\n",
                         rel_ph, rel_full, rel_full / std::max(rel_ph, 1e-12));
            return 12;
        }

        // QSA 2x128 test: within 256-dim QSA head 0, dims [0..127] have 1e4 outlier, dims [128..255] have 1e-2!
        std::vector<float> qsa_att(4096, 0.0f);
        std::vector<float> qsa_qg(8192, 0.0f);
        for (int h = 0; h < 16; ++h) {
            for (int i = 0; i < 256; ++i) {
                qsa_qg[h * 512 + 256 + i] = 2.0f; // sigmoid(2.0) ~ 0.8808
                qsa_att[h * 256 + i] = (h == 0 && i < 128) ? 10000.0f : rng.uniform(-0.01f, 0.01f);
            }
        }
        ImmaPerHead128X qsa_ph{};
        quantize_qsa_mulsig_perhead128_row(qsa_att.data(), qsa_qg.data(), 16, qsa_ph);
        // Sub-block 0 ([0..127]) has large scale (~69.3), sub-block 1 ([128..255]) stays tiny (~7e-5)!
        if (!(qsa_ph.h_scale[0] > 50.0f && qsa_ph.h_scale[1] > 0.0f && qsa_ph.h_scale[1] < 1e-3f)) {
            std::fprintf(stderr, "FAIL_QSA_2X128_INDEPENDENCE sc0=%g sc1=%g\n",
                         qsa_ph.h_scale[0], qsa_ph.h_scale[1]);
            return 13;
        }
    }

    // ------------------------------------------------------------------------
    // Part D: 7 Deterministic Fault-Injection Counterexamples (100% Caught!)
    // ------------------------------------------------------------------------
    {
        const int n_in = 4096, n_out = 64, rows = 2;
        std::vector<uint8_t> q_rows(size_t(n_out) * size_t(n_in));
        std::vector<float> w_scales(n_out, 0.03f);
        for (size_t i = 0; i < q_rows.size(); ++i) q_rows[i] = uint8_t(rng.next() & 15u);
        const PackedU4Matrix mat = pack_u4_matrix(n_in, n_out, q_rows, w_scales);

        std::vector<ImmaPerHead128X> xs(rows);
        for (int ri = 0; ri < rows; ++ri) {
            std::vector<float> xr;
            fill_pattern_row(HeadPattern::AllZeroSingleHead, n_in, ri, rng, xr);
            // Bias slightly positive so h_bias != 0 and x_u8 crosses 128 boundary heavily
            for (int k = 128; k < n_in; ++k) xr[k] += 1.5f;
            quantize_perhead128_row(xr.data(), n_in, xs[ri], false);
        }
        const auto y_ref = ref_256cta_perhead128<2>(mat, xs, rows, 1.0f);

        auto expect_output_mismatch = [&](const char* name, FaultMode fm) -> bool {
            std::vector<float> y_bad(y_ref.size(), 0.0f);
            run_256cta_perhead128_sim<2>(mat, xs, rows, 1.0f, 0, fm, y_bad, nullptr);
            double max_diff = 0.0;
            for (size_t i = 0; i < y_ref.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(double(y_bad[i]) - double(y_ref[i])));
            }
            if (!(max_diff > 1.0)) {
                std::fprintf(stderr, "FAIL_FI_ESCAPED %s max_diff=%g\n", name, max_diff);
                return false;
            }
            return true;
        };

        if (!expect_output_mismatch("FI1_SIGNED_DP4A", FaultMode::SignedDp4a)) return 21;
        if (!expect_output_mismatch("FI2_MISS_WSU_SHIFT7", FaultMode::MissWsuShift7)) return 22;
        if (!expect_output_mismatch("FI3_MISS_H_BIAS", FaultMode::MissHBias)) return 23;
        if (!expect_output_mismatch("FI3B_DUP_H_BIAS_4X", FaultMode::DupHBias4x)) return 24;
        if (!expect_output_mismatch("FI6_WRONG_U8_OFFSET", FaultMode::WrongU8Offset)) return 25;

        // FI4: All-zero head divide-by-zero NaN
        {
            std::vector<float> xr;
            fill_pattern_row(HeadPattern::AllZeroSingleHead, n_in, 0, rng, xr);
            ImmaPerHead128X bad_x{};
            quantize_perhead128_row(xr.data(), n_in, bad_x, /*fault_zero_div_nan=*/true);
            if (!std::isnan(bad_x.h_scale[0])) {
                std::fprintf(stderr, "FAIL_FI4_ZERO_DIV_NAN_NOT_DETECTED\n");
                return 26;
            }
        }

        // FI5: Missing WAR barrier in K-loop MUST be caught by GuardedSmem!
        {
            bool caught_war = false;
            for (int sb = 0; sb < 4; ++sb) {
                try {
                    std::vector<float> y_bad(y_ref.size(), 0.0f);
                    run_256cta_perhead128_sim<2>(mat, xs, rows, 1.0f, sb, FaultMode::MissWarBarrier, y_bad, nullptr);
                } catch (const RaceError& re) {
                    if (re.code == "SMEM_WAR_RACE" || re.code == "SMEM_RAW_RACE") {
                        caught_war = true;
                        break;
                    }
                }
            }
            if (!caught_war) {
                std::fprintf(stderr, "FAIL_FI5_MISS_WAR_BARRIER_ESCAPED\n");
                return 27;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Part E: PendingPerHead128 Fail-Closed Consumption & Stale-Flag Cleanup Table
    // ------------------------------------------------------------------------
    {
        int dummy_q8 = 0, other_q8 = 0;
        int dummy_st = 0, other_st = 0;
        struct PendingCase {
            const char* id;
            U4MetaView meta;
            bool opt_dump;
            bool xq_is_half;
            const void* xq;
            int rows;
            void* st;
            int rows_per_x;
            int w_n_out;
            bool expect_ok;
        };
        const PendingCase cases[] = {
            {"ok_4096",        {4096, 0, 0, false},  false, false, &dummy_q8, 2, &dummy_st, 0, 2048, true},
            {"ok_2048_tp2",    {2048, 0, 0, false},  false, false, &dummy_q8, 2, &dummy_st, 2048, 2048, true},
            {"rej_n_in_512",   {512,  0, 0, false},  false, false, &dummy_q8, 2, &dummy_st, 0, 2048, false},
            {"rej_smooth",     {4096, 64, 0, false}, false, false, &dummy_q8, 2, &dummy_st, 0, 2048, false},
            {"rej_asym",       {4096, 0, 64, false}, false, false, &dummy_q8, 2, &dummy_st, 0, 2048, false},
            {"rej_u3",         {4096, 0, 0, true},   false, false, &dummy_q8, 2, &dummy_st, 0, 2048, false},
            {"rej_dump",       {4096, 0, 0, false},  true,  false, &dummy_q8, 2, &dummy_st, 0, 2048, false},
            {"rej_half",       {4096, 0, 0, false},  false, true,  &dummy_q8, 2, &dummy_st, 0, 2048, false},
            {"rej_ptr",        {4096, 0, 0, false},  false, false, &other_q8, 2, &dummy_st, 0, 2048, false},
            {"rej_stream",     {4096, 0, 0, false},  false, false, &dummy_q8, 2, &other_st, 0, 2048, false},
            {"rej_rows",       {4096, 0, 0, false},  false, false, &dummy_q8, 1, &dummy_st, 0, 2048, false},
            {"rej_rows_per_x", {4096, 0, 0, false},  false, false, &dummy_q8, 2, &dummy_st, 512, 2048, false},
        };
        for (const auto& tc : cases) {
            PendingPh128State pst{&dummy_q8, tc.meta.n_in == 2048 ? 2048 : 4096, 2, &dummy_st, true};
            bool got = try_consume_pending_ph128(pst, &tc.meta, tc.opt_dump, tc.xq_is_half,
                                                 tc.xq, tc.rows, tc.st, tc.rows_per_x, tc.w_n_out);
            if (got != tc.expect_ok || pst.valid != false) {
                std::fprintf(stderr, "FAIL_PENDING_TABLE %s got=%d want=%d stale=%d\n",
                             tc.id, int(got), int(tc.expect_ok), int(pst.valid));
                return 31;
            }
        }
    }

    std::printf("X4_PERHEAD128_WO_ORACLE_PASS\n");
    return 0;
}
'''


# =============================================================================
# Section 4: R4 Meta-QA Clean Fixtures (Style A & Style B) & 22 Scalpel Mutants
# =============================================================================

def make_clean_fixture_style_a() -> Dict[str, str]:
    """Style A: AoS ImmaPerHead128X struct + shared merge row + inline SMEM 4-lane."""
    return {
        "u4_hpp": r'''
#pragma once
#include <cstdint>
#include <cstddef>
namespace herd::grouped_moe {
struct alignas(16) ImmaPerHead128X {
    uint32_t u8[1024];
    float h_scale[32];
    int32_t h_bias[32];
};
static_assert(sizeof(ImmaPerHead128X) == 4352u && sizeof(ImmaPerHead128X) <= 4608u,
              "ImmaPerHead128X must fit inside Q8_1 4,608 B/row");
bool imma_u4_dense_decode_perhead128(const ImmaU4DenseMeta& w, const ImmaPerHead128X* ph_x,
                                     float* y, int rows, void* stream, float out_scale = 1.0f);
}
''',
        "u4_hip": r'''
#include "imma_u4_experts.hpp"
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"
#endif

__device__ __forceinline__ void ph128_reduce4_f32_pair_smem(float& a, float& b, float* s512) {
    const int tid = int(threadIdx.x);
    s512[tid] = a;
    s512[256 + tid] = b;
    __syncthreads();
    if ((tid & 3) == 0) {
        a = (s512[tid] + s512[tid + 1]) + (s512[tid + 2] + s512[tid + 3]);
        b = (s512[256 + tid] + s512[256 + tid + 1]) + (s512[256 + tid + 2] + s512[256 + tid + 3]);
    }
    __syncthreads();
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_perhead128_256cta_rN_kernel(const uint4* __restrict__ w_u4,
                                        const float* __restrict__ w_scales,
                                        const ImmaPerHead128X* __restrict__ ph_x,
                                        float* __restrict__ y,
                                        int n_in, int logical_n_out, int rows, float out_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int b8 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int b64 = b8 >> 3;
    const int sub8 = b8 & 7;
    const int lane32 = tid & 31;
    const int k_sub = tid >> 5;
    const int k4 = tid & 3;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    constexpr int k_p = kStride >> 5;
    const int n_passes = k_u32 / kStride;
    const int r_grp = k_sub / k_p;
    const int kt = k_sub & (k_p - 1);
    const int r_base = r_grp * 2;

    __shared__ union {
        uint32_t sx[512];
        float sf[512];
        float sr_a[R][k_p * 8];
    } sm;

    auto load_chunk = [&](int p) {
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid] = ph_x[0].u8[off];
            sm.sx[256 + tid] = (1 < rows) ? ph_x[1].u8[off] : 0x80808080u;
        } else {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi] = (ri < rows) ? ph_x[ri].u8[off] : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? ph_x[ri + 2].u8[off] : 0x80808080u;
        }
    };

    load_chunk(0);
    __syncthreads();

    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    float facc0 = 0.0f, facc1 = 0.0f;
    const uint32_t* const xp0 = sm.sx + r_base * kStride + kt * 32 + k4;
    const uint32_t* const xp1 = xp0 + kStride;

    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < n_passes) {
            wp += size_t(k_p) * 256u;
            wv_nxt = wp[0];
        }
        unsigned int d0 = 0u, d1 = 0u, wsu_g = 0u;
        auto step_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            wsu_g = __dp4a(lo, 0x01010101u, wsu_g);
            wsu_g = __dp4a(hi, 0x01010101u, wsu_g);
            d0 = __dp4a(lo, xp0[off], d0); d0 = __dp4a(hi, xp0[off + 4], d0);
            d1 = __dp4a(lo, xp1[off], d1); d1 = __dp4a(hi, xp1[off + 4], d1);
        };
        step_w(wv.x, 0); step_w(wv.y, 8); step_w(wv.z, 16); step_w(wv.w, 24);
        const int g = p * k_p + kt;
        const uint32_t wb = wsu_g << 7;
        int32_t c0 = int32_t(d0 - wb) + (k4 == 0 && r_base < rows ? ph_x[r_base].h_bias[g] : 0);
        int32_t c1 = int32_t(d1 - wb) + (k4 == 0 && r_base + 1 < rows ? ph_x[r_base + 1].h_bias[g] : 0);
        if (r_base < rows) facc0 = fmaf(float(c0), ph_x[r_base].h_scale[g], facc0);
        if (r_base + 1 < rows) facc1 = fmaf(float(c1), ph_x[r_base + 1].h_scale[g], facc1);
        wv = wv_nxt;
        if (p + 1 < n_passes) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }
    __syncthreads();
    ph128_reduce4_f32_pair_smem(facc0, facc1, sm.sf);
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sm.sr_a[r_base + 0][rslot] = facc0;
        sm.sr_a[r_base + 1][rslot] = facc1;
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = b8 * 8 + tid;
        if (mr < logical_n_out) {
            const float ws = w_scales[mr] * out_scale;
            for (int ri = 0; ri < R; ++ri) {
                if (ri < rows) {
                    float tot = 0.0f;
                    for (int k = 0; k < k_p; ++k) tot += sm.sr_a[ri][k * 8 + tid];
                    y[size_t(ri) * size_t(logical_n_out) + size_t(mr)] = tot * ws;
                }
            }
        }
    }
}

bool imma_u4_dense_decode_perhead128(const ImmaU4DenseMeta& w, const ImmaPerHead128X* ph_x,
                                     float* y, int rows, void* stream, float out_scale) {
    if (!w.base || !ph_x || !y || !stream || rows < 1 || rows > 8) return false;
    return true;
}
''',
        "gdn_hip": r'''
template <bool INLINE_L2_QK, bool WRITE_Q8, bool USE_ST_ARG, int FIXED_ROWS = 0, bool WRITE_PH128 = false>
__device__ __forceinline__ void leap_q4_gdn_raw_fp16_head32_512_musa_body(
    float* out_p, void* q8_p, int h, int v_heads, int t, float val) {
    static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    if constexpr (WRITE_PH128) {
        if (q8_p) {
            const int tid = int(threadIdx.x);
            if (tid < 128) s_q[tid] = val;
            __syncthreads();
            asm volatile("" ::: "memory");
            const float amax = s_k[0];
            const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            (void)sc; (void)inv;
        }
    }
}

template <bool USE_SEQS = false, bool INLINE_L2_QK = false, bool WRITE_Q8 = true,
          int FIXED_ROWS = 0, bool WRITE_PH128 = false>
__global__ void __launch_bounds__(512, 2) leap_q4_gdn_raw_fp16_head32_512_musa_kernel(
    float* out, void* out_q8) {
    static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");
    leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, false, FIXED_ROWS, WRITE_PH128>(
        out, out_q8, 0, 32, 0, 0.0f);
}
''',
        "gdn_seams": r'''
#if defined(__MUSA_BUILD__)
bool musa_gdn_wo_perhead128_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_WO_PERHEAD128");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "[herd-musa] invalid HERD_MUSA_WO_PERHEAD128='%s'\n", v);
        std::abort();
    }();
    return enabled;
}
#endif
''',
        "qsa_hip": r'''
template<int Parts, int Workers = Parts>
__device__ __forceinline__ void ov_saw_skinny_merge_row(
    const float* rec, float* out, int stride, int splits, int head,
    const float* qg_gate = nullptr, void* ph128_out = nullptr) {
    constexpr int Local = Parts / Workers;
    __shared__ union {
        struct { float factors[kSkinnySplits]; float red[32]; float mx; } init;
        float wht[2][256];
        float partial[(Workers - 1) * Local * 256 + 1];
    } smem_m;
    const int tid = int(threadIdx.x);
    if (ph128_out && qg_gate) {
        const float g0 = qg_gate[head * 512 + 256 + tid];
        const float g1 = qg_gate[head * 512 + 256 + 128 + tid];
#if defined(__MUSA_ARCH__)
        const float s0 = herd::musa_math::sigmoidf_fast(g0);
        const float s1 = herd::musa_math::sigmoidf_fast(g1);
#else
        const float s0 = 1.0f / (1.0f + expf(-g0));
        const float s1 = 1.0f / (1.0f + expf(-g1));
#endif
        smem_m.wht[0][tid] *= s0;
        smem_m.wht[0][128 + tid] *= s1;
        __syncthreads();
        auto* ph = reinterpret_cast<float*>(ph128_out);
        for (int b = 0; b < 2; ++b) {
            ph[head * 2 + b] = smem_m.wht[0][b * 128];
        }
        return;
    } else {
        out[head * 256 + tid] = smem_m.wht[0][tid];
    }
}

template<int Parts, int Workers = Parts>
__global__ void ov_saw_skinny_merge_window(const float* rec, float* out, int heads, int first,
                                           int stride, int splits,
                                           const float* qg_gate = nullptr, void* ph128_out = nullptr) {
    ov_saw_skinny_merge_row<Parts, Workers>(rec, out, stride, splits, int(blockIdx.x), qg_gate, ph128_out);
}

template<int Parts, int Workers = Parts>
__global__ void ov_saw_selected_merge(const float* rec, float* out, int heads, int stride,
                                      int first_tok, int splits,
                                      const float* qg_gate = nullptr, void* ph128_out = nullptr) {
    ov_saw_skinny_merge_row<Parts, Workers>(rec, out, stride, splits, int(blockIdx.x), qg_gate, ph128_out);
}

template<QsaFuseMode FuseMode>
__device__ void ov_saw_regq_hottail_scan(float* out) {
    if constexpr (FuseMode == QsaFuseMode::kDirectSplit1) {
        out[0] = 0.0f;
        return;
    }
}

static void ov_launch_saw4_hot_tail_musa(int skinny_splits, bool* out_ph128_done) {
    if (skinny_splits == 1) {
        if (out_ph128_done) *out_ph128_done = false;
        ov_saw_skinny_hot<QsaFuseMode::kDirectSplit1, false><<<1, 128>>>();
    }
}
''',
        "qsa_seams": r'''
#if defined(__MUSA_BUILD__)
void q4project_out_ph128_hook(bool ph128_done) {
    if (ph128_done) {
        herd_imma_set_pending_ph128();
    }
}
#endif
''',
        "gm_seams": r'''
struct PendingPerHead128 {
    void* q8 = nullptr;
    int n_in = 0;
    int rows = 0;
    void* stream = nullptr;
    bool valid = false;
};
thread_local PendingPerHead128 g_pending_ph128{};

inline void clear_pending_ph128() { g_pending_ph128 = {}; }

struct DeferMoeCombineGuard {
    ~DeferMoeCombineGuard() {
        clear_pending_ph128();
    }
};

void lin_seam(Engine* e, Dev w, const float* x, float* y, int rows, void* xq, int rows_per_x, bool xq_is_half) {
    if (g_pending_ph128.valid) {
        const auto p = g_pending_ph128;
        g_pending_ph128 = {};
        if (!xq_is_half && !e->opt_.dump && (rows_per_x == 0 || rows_per_x == w.n_out) &&
            p.q8 == xq && p.rows == rows && p.stream == e->st_) {
            if (const auto* u4 = gm::imma_lookup_u4_dense(w.p)) {
                if ((u4->n_in == 2048 || u4->n_in == 4096) &&
                    u4->smooth_off == 0u && u4->asym_group == 0 && !u4->is_u3) {
                    if (gm::imma_u4_dense_decode_perhead128(*u4, static_cast<const gm::ImmaPerHead128X*>(p.q8),
                                                            y, rows, e->st_, w.scale)) {
                        return;
                    }
                }
            }
        }
    }
}
''',
    }


def make_clean_fixture_style_b() -> Dict[str, str]:
    """Style B: SoA view ImmaPerHead128X + float h_bias + separate QSA helper + trailing clear."""
    fix = make_clean_fixture_style_a()
    fix["u4_hpp"] = r'''
#pragma once
#include <cstdint>
#include <cstddef>
namespace herd::grouped_moe {
constexpr size_t kPerHead128RowBytes = 4352u;
static_assert(kPerHead128RowBytes <= 4608u, "fits in Q8_1");
struct ImmaPerHead128X {
    uint32_t* u8 = nullptr;
    float* h_scale = nullptr;
    float* h_bias = nullptr;
    int n_in = 0;
    int rows = 0;
};
bool imma_u4_dense_decode_perhead128(const ImmaU4DenseMeta& w, const ImmaPerHead128X& ph_x,
                                     float* y, int rows, void* stream, float out_scale = 1.0f);
}
'''
    fix["qsa_hip"] = r'''
__device__ __forceinline__ void ov_saw_wht128_mulsig_ph128_store(
    float (*wht)[256], const float* qg_gate, void* ph128_out, int head, int tid) {
    const float g0 = qg_gate[head * 512 + 256 + tid];
    const float g1 = qg_gate[head * 512 + 256 + 128 + tid];
#if defined(__MUSA_ARCH__)
    wht[0][tid] *= herd::musa_math::sigmoidf_fast(g0);
    wht[0][128 + tid] *= herd::musa_math::sigmoidf_fast(g1);
#else
    wht[0][tid] *= 1.0f / (1.0f + expf(-g0));
    wht[0][128 + tid] *= 1.0f / (1.0f + expf(-g1));
#endif
    __syncthreads();
    auto* h_scales = reinterpret_cast<float*>(ph128_out);
    h_scales[head * 2 + 0] = wht[0][0];
    h_scales[head * 2 + 1] = wht[0][128];
}

template<int Parts, int Workers = Parts>
__device__ __forceinline__ void ov_saw_skinny_merge_row(
    const float* rec, float* out, int stride, int splits, int head,
    const float* qg = nullptr, void* perhead128 = nullptr) {
    constexpr int Local = Parts / Workers;
    __shared__ union {
        struct { float factors[kSkinnySplits]; float red[32]; float mx; } init;
        float wht[2][256];
        float partial[(Workers - 1) * Local * 256 + 1];
    } smem_m;
    const int tid = int(threadIdx.x);
    if (perhead128 && qg) {
        ov_saw_wht128_mulsig_ph128_store(smem_m.wht, qg, perhead128, head, tid);
        return;
    }
    out[head * 256 + tid] = smem_m.wht[0][tid];
}

template<int Parts, int Workers = Parts>
__global__ void ov_saw_skinny_merge_window(const float* rec, float* out, int heads, int first,
                                           int stride, int splits,
                                           const float* qg = nullptr, void* perhead128 = nullptr) {
    ov_saw_skinny_merge_row<Parts, Workers>(rec, out, stride, splits, int(blockIdx.x), qg, perhead128);
}

template<int Parts, int Workers = Parts>
__global__ void ov_saw_selected_merge(const float* rec, float* out, int heads, int stride,
                                      int first_tok, int splits,
                                      const float* qg = nullptr, void* perhead128 = nullptr) {
    ov_saw_skinny_merge_row<Parts, Workers>(rec, out, stride, splits, int(blockIdx.x), qg, perhead128);
}

template<QsaFuseMode FuseMode>
__device__ void ov_saw_regq_hottail_scan(float* out) {
    if constexpr (FuseMode == QsaFuseMode::kDirectSplit1) {
        out[0] = 0.0f;
        return;
    }
}
'''
    fix["gm_seams"] = r'''
struct PendingPerHead128 {
    void* q8 = nullptr;
    int n_in = 0;
    int rows = 0;
    void* stream = nullptr;
    bool valid = false;
};
thread_local PendingPerHead128 g_pending_perhead128{};

struct DeferMoeCombineGuard {
    ~DeferMoeCombineGuard() {
        g_pending_perhead128.valid = false;
    }
};

void lin_seam(Engine* e, Dev w, const float* x, float* y, int rows, void* xq, int rows_per_x, bool xq_is_half) {
    if (g_pending_perhead128.valid) {
        if (!xq_is_half && e->opt_.dump == false && (rows_per_x == 0 || rows_per_x == w.n_out)) {
            if (const auto* u4 = gm::imma_lookup_u4_dense(w.p)) {
                if ((u4->n_in == 4096 || u4->n_in == 2048) &&
                    u4->smooth_off == 0 && u4->asym_group == 0 && u4->is_u3 == false) {
                    g_pending_perhead128.valid = false;
                    if (gm::imma_u4_dense_decode_perhead128(*u4, {}, y, rows, e->st_, w.scale)) return;
                }
            }
        }
        g_pending_perhead128.valid = false;
    }
}
'''
    return fix


def _sub_once(src: str, old: str, new: str) -> str:
    assert old in src, f"Mutator anchor not found: {old!r}"
    return src.replace(old, new, 1)


CCT_SCALPEL_TABLE: Tuple[CctMutantRow, ...] = (
    # --- R1 Layout & Zero-Alloc ---
    CctMutantRow(
        "M01_MISSING_LAYOUT_STRUCT", ("R1", "R4"), "u4_hpp:no_struct", "u4_hpp",
        lambda s: _sub_once(s, "ImmaPerHead128X", "ImmaWrongLayout"),
        "R1_PH128_LAYOUT_MISSING",
    ),
    CctMutantRow(
        "M02_LAYOUT_EXCEEDS_Q8_1", ("R1", "R4"), "u4_hpp:row_bytes>4608", "u4_hpp",
        lambda s: _sub_once(s, "int32_t h_bias[32];", "int32_t h_bias[128];"),
        "R1_PH128_ROW_BYTES_OVER_Q8",
    ),
    CctMutantRow(
        "M03_FORBIDDEN_VRAM_ALLOC", ("R1", "R4"), "u4_hip:cudaMalloc_in_ph128", "u4_hip",
        lambda s: _sub_once(s, "if (!w.base || !ph_x", "void* p = nullptr; cudaMalloc(&p, 4096); if (!w.base || !ph_x"),
        "R1_PH128_FORBIDDEN_VRAM_ALLOC",
    ),
    # --- R1 256-CTA Hardware Redlines & Algebraic Identity ---
    CctMutantRow(
        "M04_KERNEL_SHFL_DIRECT", ("R1", "R4"), "u4_hip:direct_shfl", "u4_hip",
        lambda s: _sub_once(s, "ph128_reduce4_f32_pair_smem(facc0, facc1, sm.sf);",
                            "facc0 += __shfl_xor_sync(0xffffffffu, facc0, 1);"),
        "R1_KERNEL_FORBIDDEN_SHFL",
    ),
    CctMutantRow(
        "M05_KERNEL_SHFL_TRANSITIVE", ("R1", "R4"), "u4_hip:transitive_callee_shfl", "u4_hip",
        lambda s: _sub_once(s, "a = (s512[tid] + s512[tid + 1]) + (s512[tid + 2] + s512[tid + 3]);",
                            "a += __shfl_xor_sync(0xffffffffu, a, 1);"),
        "R1_KERNEL_TRANSITIVE_FORBIDDEN_SHFL",
    ),
    CctMutantRow(
        "M06_KERNEL_BALLOT_ATOMIC", ("R1", "R4"), "u4_hip:all_sync_or_atomic", "u4_hip",
        lambda s: _sub_once(s, "const uint32_t wb = wsu_g << 7;",
                            "if (__all_sync(0xffffffffu, rows > 0)) {} const uint32_t wb = wsu_g << 7;"),
        "R1_KERNEL_FORBIDDEN_BALLOT_ATOMIC",
    ),
    CctMutantRow(
        "M07_KERNEL_SIGNED_DP4A", ("R1", "R4"), "u4_hip:signed_dp4a_cast", "u4_hip",
        lambda s: _sub_once(s, "d0 = __dp4a(lo, xp0[off], d0);",
                            "d0 = __dp4a(int32_t(lo), int32_t(xp0[off]), int32_t(d0));"),
        "R1_KERNEL_FORBIDDEN_SIGNED_DP4A",
    ),
    CctMutantRow(
        "M08_KERNEL_LMEM_STACK_ARRAY", ("R1", "R4"), "u4_hip:local_stack_array", "u4_hip",
        lambda s: _sub_once(s, "float facc0 = 0.0f, facc1 = 0.0f;",
                            "float facc0 = 0.0f, facc1 = 0.0f; float tmp_lmem[32];"),
        "R1_KERNEL_FORBIDDEN_LOCAL_ARRAY",
    ),
    CctMutantRow(
        "M09_KERNEL_SMEM_OVER_2500", ("R1", "R4"), "u4_hip:smem_2816B>2500B", "u4_hip",
        lambda s: _sub_once(s, "uint32_t sx[512];", "uint32_t sx[704];"),
        "R1_KERNEL_SMEM_OVER_BUDGET",
    ),
    CctMutantRow(
        "M10_KERNEL_NO_ONSITE_WSU", ("R1", "R4"), "u4_hip:fullrow_wsums_shortcut", "u4_hip",
        lambda s: _sub_once(
            s,
            "wsu_g = __dp4a(lo, 0x01010101u, wsu_g);\n            wsu_g = __dp4a(hi, 0x01010101u, wsu_g);",
            "wsu_g = w_sums[b8 * 8];",
        ),
        "R1_KERNEL_ONSITE_WSU_MISSING",
    ),
    CctMutantRow(
        "M11_KERNEL_KLOOP_EXTRA_SYNC", ("R1", "R4"), "u4_hip:kloop_compute_sync", "u4_hip",
        lambda s: _sub_once(s, "const int g = p * k_p + kt;",
                            "__syncthreads(); const int g = p * k_p + kt;"),
        "R1_KERNEL_KLOOP_EXTRA_SYNC",
    ),
    CctMutantRow(
        "M12_KERNEL_DIVERGENT_SYNC", ("R1", "R4"), "u4_hip:divergent_k4_sync", "u4_hip",
        lambda s: _sub_once(s, "const int rslot = kt * 8 + (lane32 >> 2);",
                            "__syncthreads(); const int rslot = kt * 8 + (lane32 >> 2);"),
        "R1_KERNEL_DIVERGENT_SYNC",
    ),
    CctMutantRow(
        "M13_KERNEL_UNION_NOALIAS", ("R1", "R4"), "u4_hip:union_restrict_alias", "u4_hip",
        lambda s: _sub_once(s, "ph128_reduce4_f32_pair_smem(facc0, facc1, sm.sf);",
                            "ph128_reduce4_f32_pair_smem(facc0, sm.sr_a[0][0], sm.sf);"),
        "R1_KERNEL_UNION_NOALIAS",
    ),
    # --- R2 GDN Epilogue Fusion & Fail-Closed Env ---
    CctMutantRow(
        "M14_GDN_MISSING_MUTEX", ("R2", "R4"), "gdn_hip:no_q8_ph128_mutex", "gdn_hip",
        lambda s: s.replace('static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");', ""),
        "R2_GDN_PH128_Q8_MUTEX_MISSING",
    ),
    CctMutantRow(
        "M15_GDN_PH128_EXTRA_SMEM", ("R2", "R4"), "gdn_hip:extra_smem_in_ph128", "gdn_hip",
        lambda s: _sub_once(s, "const int tid = int(threadIdx.x);",
                            "__shared__ float s_ph_extra[128]; const int tid = int(threadIdx.x);"),
        "R2_GDN_PH128_EXTRA_SMEM",
    ),
    CctMutantRow(
        "M16_GDN_MISSING_VGPR_FENCE", ("R2", "R4"), "gdn_hip:no_asm_volatile", "gdn_hip",
        lambda s: _sub_once(s, 'asm volatile("" ::: "memory");', ""),
        "R2_GDN_PH128_VGPR_BARRIER_MISSING",
    ),
    CctMutantRow(
        "M17_GDN_ENV_NOT_FAIL_CLOSED", ("R2", "R4"), "gdn_seams:silent_bad_env", "gdn_seams",
        lambda s: _sub_once(s, "std::abort();", "return false;"),
        "R2_GDN_ENV_NOT_FAIL_CLOSED",
    ),
    # --- R2 QSA Epilogue Fusion & kDirectSplit1 Safety ---
    CctMutantRow(
        "M18_QSA_MERGE_RAW_EXPF", ("R2", "R4"), "qsa_hip:raw_expf_in_musa", "qsa_hip",
        lambda s: _sub_once(s, "herd::musa_math::sigmoidf_fast(g0)", "1.0f / (1.0f + expf(-g0))"),
        "R2_QSA_PH128_SFU_VIOLATION",
    ),
    CctMutantRow(
        "M19_QSA_HOST_SFU_LEAK", ("R2", "R4"), "qsa_hip:wrong_musa_build_guard", "qsa_hip",
        lambda s: _sub_once(s, "#if defined(__MUSA_ARCH__)", "#if defined(__MUSA_BUILD__)"),
        "R2_QSA_HOST_SFU_LEAK",
    ),
    CctMutantRow(
        "M20_QSA_KDIRECT_SPLIT1_POLLUTED", ("R2", "R4"), "qsa_hip:split1_arms_ph128", "qsa_hip",
        lambda s: _sub_once(s, "if (out_ph128_done) *out_ph128_done = false;",
                            "if (out_ph128_done) *out_ph128_done = true;"),
        "R2_QSA_KDIRECT_SPLIT1_POLLUTED",
    ),
    # --- R2 seams.cpp PendingPerHead128 Fail-Closed & Cleanup ---
    CctMutantRow(
        "M21_SEAMS_MISSING_DUMP_GUARD", ("R2", "R4"), "gm_seams:drop_not_dump", "gm_seams",
        lambda s: _sub_once(s, "!e->opt_.dump && ", ""),
        "R2_SEAMS_PH128_GUARD_INCOMPLETE",
    ),
    CctMutantRow(
        "M22_SEAMS_STALE_FLAG_LEAK", ("R2", "R4"), "gm_seams:no_clear_on_mismatch", "gm_seams",
        lambda s: _sub_once(s, "g_pending_ph128 = {};\n        if (!xq_is_half",
                            "if (!xq_is_half"),
        "R2_SEAMS_PH128_STALE_FLAG_LEAK",
    ),
    CctMutantRow(
        "M23_GDN_ZERO_GUARD_MISSING", ("R2", "R4"), "gdn_hip:no_amax_gt0_guard", "gdn_hip",
        lambda s: _sub_once(
            s,
            "const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;\n"
            "            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;",
            "const float sc = amax * (1.0f / 127.0f);\n            const float inv = 127.0f / amax;",
        ),
        "R2_GDN_PH128_ZERO_GUARD_MISSING",
    ),
    CctMutantRow(
        "M24_QSA_SINGLE_256_SCALE_NOT_2X128", ("R2", "R4"), "qsa_hip:single_256_scale", "qsa_hip",
        lambda s: _sub_once(
            s,
            "for (int b = 0; b < 2; ++b) {\n            ph[head * 2 + b] = smem_m.wht[0][b * 128];\n        }",
            "ph[head] = smem_m.wht[0][0];",
        ),
        "R2_QSA_PH128_NOT_2X128",
    ),
    CctMutantRow(
        "M25_QSA_NO_ATT_SKIP", ("R2", "R4"), "qsa_hip:always_write_att_fp32", "qsa_hip",
        lambda s: _sub_once(
            s,
            "        return;\n    } else {\n        out[head * 256 + tid] = smem_m.wht[0][tid];\n    }",
            "    }\n    out[head * 256 + tid] = smem_m.wht[0][tid];",
        ),
        "R2_QSA_PH128_NO_ATT_SKIP",
    ),
)


# =============================================================================
# Section 5: CCT Unit Test Suite
# =============================================================================

class MusaWaveX4PerHead128WoTest(unittest.TestCase):
    """Constrained Combinatorial Testing for Wave X4-A Per-Head-128 -> `wo` Fusion."""

    @classmethod
    def _load_live_sources(cls) -> Dict[str, str]:
        return {k: p.read_text(encoding="utf-8") for k, p in SRC_PATHS.items()}

    def test_cct_r1_r2_live_repo_contract_audit(self) -> None:
        """CCT Subset {R1, R2}: Audit live 7 production files against all R1 + R2 invariants."""
        sources = self._load_live_sources()
        errs = audit_all_sources(sources)
        if errs:
            summary = "\n".join(f"  - [{e.rule}] {e.msg}" for e in errs)
            self.fail(f"Live repo violates Wave X4-A Per-Head-128 -> wo contract ({len(errs)} violations):\n{summary}")

        # Verify third_party/upstream has zero dirty files
        up_dir = REPO_ROOT / "third_party" / "upstream"
        if up_dir.exists():
            res = subprocess.run(
                ["git", "-C", str(up_dir), "status", "--porcelain"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res.stdout.strip(), "", "third_party/upstream must remain strictly clean (0 dirty files)")

    def test_cct_r3_cpp20_0ulp_outlier_and_256t_guarded_smem_oracle(self) -> None:
        """CCT Subset {R1, R3}: Compile & run standalone C++20 0-ULP + Outlier + 256T Guarded-SMEM + 7 FIs."""
        with tempfile.TemporaryDirectory(prefix="herd_x4_ph128_") as td:
            src_path = Path(td) / "x4_perhead128_oracle.cpp"
            exe_path = Path(td) / "x4_perhead128_oracle"
            src_path.write_text(CPP20_ORACLE_SRC, encoding="utf-8")
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(src_path), "-o", str(exe_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(
                comp.returncode, 0,
                f"C++20 oracle compilation failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
            )
            run = subprocess.run([str(exe_path)], capture_output=True, text=True, check=False, timeout=60)
            self.assertEqual(
                run.returncode, 0,
                f"C++20 oracle execution failed (rc={run.returncode}):\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
            )
            self.assertIn("X4_PERHEAD128_WO_ORACLE_PASS", run.stdout)

    def test_cct_r4_dual_style_clean_fixtures_zero_false_positives(self) -> None:
        """CCT Subset {R1, R2, R4}: Both Style A (AoS) and Style B (SoA) clean fixtures yield 0 violations."""
        for label, fixture in (
            ("StyleA_AoS", make_clean_fixture_style_a()),
            ("StyleB_SoA", make_clean_fixture_style_b()),
        ):
            errs = audit_all_sources(fixture)
            self.assertEqual(
                errs, [],
                f"False positive on clean fixture {label}: " + "; ".join(f"{e.rule}: {e.msg}" for e in errs),
            )

    def test_cct_r4_25_scalpel_mutants_exact_rule_kill(self) -> None:
        """CCT Subset {R1, R2, R4}: All 25 single-fault scalpel mutants are killed by exact expected rule ID."""
        self.assertGreaterEqual(len(CCT_SCALPEL_TABLE), 15, "Contract requires at least 15 scalpel mutants")
        base = make_clean_fixture_style_a()
        self.assertEqual(audit_all_sources(base), [], "Baseline fixture for scalpel table must be clean")

        for row in CCT_SCALPEL_TABLE:
            with self.subTest(case=row.case_id, subset=row.req_subset, axis=row.axis_coord):
                mutated = dict(base)
                mutated[row.file_key] = row.mutator(base[row.file_key])
                self.assertNotEqual(mutated[row.file_key], base[row.file_key], f"{row.case_id}: no-op mutator")
                errs = audit_all_sources(mutated)
                got_rules = {e.rule for e in errs}
                self.assertIn(
                    row.expected_rule, got_rules,
                    f"{row.case_id} ({row.axis_coord}) expected `{row.expected_rule}`, got {sorted(got_rules)}",
                )


if __name__ == "__main__":
    unittest.main()
