#!/usr/bin/env python3
"""Adversarial QA TDD RED Suite for Wave X3-A:
  Contract A: Decouple `inplace_r_in_prep` from `gr_fuse_finish` / `use_fast_up`
              in `features/grouped-moe/src/imma_repack.hip` (+ zero-regression
              FUSED2 guard in `features/grouped-moe/src/imma_gr_u4_asym.hip`).
  Contract B: Low-barrier (<= 6 dynamic __syncthreads()) 0-shfl parallel Top-8
              rewrite of `imma_u4_route_top8_batch_kernel` in
              `features/grouped-moe/src/imma_u4_experts.hip`.

Ordered Contract Requirements (N = 5):
  R1_INPLACE_DISPATCH_AND_ASYM    : Contract A static + env fail-closed + asym FUSED2 guard
  R2_ROUTE_STATIC_CONSTRAINTS     : Contract B 0-shfl/0-ballot/0-atomic/SFU/<=2500B SMEM/0-LMEM/low-barrier
  R3_INPLACE_CPP20_MATRIX_AND_MMU : Live C++20 Algorithm-G dispatch matrix + 256T pipeline 0-ULP & MMU guards
  R4_ROUTE_256T_GUARDED_SMEM_0ULP : Live C++20 256-fiber Guarded-SMEM + dynamic barrier<=6 + 0-ULP oracle
  R5_META_QA_FIXTURES_AND_MUTANTS : 2 heterogeneous clean fixtures (0 FP) + 20 scalpel mutants (100% killed)

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x3_inplace_r_and_route_test.py -v
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
REPACK_HPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hpp"
U4_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
ASYM_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_gr_u4_asym.hip"
NO_SHFL_HDR = REPO_ROOT / "features" / "musa-compat" / "include" / "herd_musa_no_shfl.cuh"
FAST_MATH_HDR = REPO_ROOT / "features" / "musa-compat" / "include" / "herd_musa_fast_math.cuh"

DISPATCH_FN = "imma_gr_fused_norm_down_and_up_gate_mean"
PREP_KERNEL = "imma_gr_prep_norm_quant_kernel"
LO_KERNEL = "imma_gr_finish_lo_quant_kernel"
UP_128_KERNEL = "imma_gr_up_gate_mean_128cta_rN_kernel"
FUSE_UP_KERNEL = "imma_gr_finish_up_128cta_rN_kernel"
UP_32_RN_KERNEL = "imma_gr_finish_up_gate_mean_32x256_rN_kernel"
UP_32_R1_KERNEL = "imma_gr_finish_up_gate_mean_32x256_kernel"
DOWN_PREQ_KERNEL = "imma_gr_down_prequant_rN_kernel"
ROUTE_KERNEL = "imma_u4_route_top8_batch_kernel"
ENV_INPLACE = "HERD_MUSA_GR_INPLACE_R"
ENV_FUSE = "HERD_MUSA_GR_FUSE_FINISH"

ROUTE_SMEM_MAX_B = 2500
ROUTE_BARRIER_MAX = 6

ORDERED_REQS = (
    "R1_INPLACE_DISPATCH_AND_ASYM",
    "R2_ROUTE_STATIC_CONSTRAINTS",
    "R3_INPLACE_CPP20_MATRIX_AND_MMU",
    "R4_ROUTE_256T_GUARDED_SMEM_0ULP",
    "R5_META_QA_FIXTURES_AND_MUTANTS",
)

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x3_inplace_route_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Section 1: Comment Stripping, Preprocessor Slicing, AST & Build Helpers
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
    """Slice #if/#ifdef/#ifndef/#elif/#else/#endif blocks for the given macro view."""
    out: List[str] = []
    # [known, active, any_taken]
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
                if stack[-1][2]:
                    stack[-1][1] = False
                else:
                    stack[-1][1] = True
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


def _find_matching(text: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    depth = 1
    i = open_pos + 1
    n = len(text)
    while i < n and depth > 0:
        c = text[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
        i += 1
    return i - 1 if depth == 0 else -1


def extract_definition(text: str, name: str, required: bool = True) -> Optional[str]:
    """Extract a function/kernel/struct definition (including leading template<...>)."""
    # Search occurrences of `name` followed by `(` or `{` (struct)
    pat = re.compile(rf"\b{re.escape(name)}\b\s*(?=\(|\{{)")
    for m in pat.finditer(text):
        # Skip calls or member accesses (preceded by '.', '->', '::' unless namespace decl)
        pre_idx = m.start() - 1
        while pre_idx >= 0 and text[pre_idx] in " \t\r\n":
            pre_idx -= 1
        if pre_idx >= 0 and text[pre_idx] in ".":
            continue
        if pre_idx >= 1 and text[pre_idx - 1:pre_idx + 1] == "->":
            continue

        # Locate opening brace
        pos = m.end()
        while pos < len(text) and text[pos] in " \t\r\n":
            pos += 1
        if pos >= len(text):
            continue
        is_struct = False
        if text[pos] == "{":
            # Confirm preceded by `struct`
            line_start = text.rfind("\n", 0, m.start()) + 1
            prefix = text[line_start:m.start()].strip()
            if not re.search(r"\bstruct\b$", prefix):
                continue
            is_struct = True
            brace_open = pos
        elif text[pos] == "(":
            close_p = _find_matching(text, pos, "(", ")")
            if close_p < 0:
                continue
            # Scan qualifiers (`noexcept`, `const`, attributes) until `{` or `;`
            scan = close_p + 1
            brace_open = -1
            while scan < len(text):
                ch = text[scan]
                if ch == "{":
                    brace_open = scan
                    break
                if ch in ";=)":
                    break
                scan += 1
            if brace_open < 0:
                continue
            # Must have a return type / qualifier before `name` (avoid `if (foo(...))` or `foo(...) {` false match)
            line_start = text.rfind("\n", 0, m.start()) + 1
            # Walk back up to 4 lines for multi-line signatures / template<>
            hdr_start = line_start
            for _ in range(5):
                prev_nl = text.rfind("\n", 0, max(0, hdr_start - 1))
                cand_line = text[prev_nl + 1:hdr_start].strip()
                if (
                    cand_line.startswith("template")
                    or cand_line.startswith("__global__")
                    or cand_line.startswith("__device__")
                    or cand_line.startswith("__host__")
                    or cand_line.startswith("static")
                    or cand_line.startswith("inline")
                    or cand_line.startswith("HERD_")
                ):
                    hdr_start = prev_nl + 1
                else:
                    break
            sig_prefix = text[hdr_start:m.start()].strip()
            if not sig_prefix or sig_prefix.endswith(("(", ",", "=", "return", "&&", "||", "?", ":")):
                continue
            if re.search(r"\b(?:if|while|for|switch|catch|return)\b$", sig_prefix):
                continue
        else:
            continue

        brace_close = _find_matching(text, brace_open, "{", "}")
        if brace_close < 0:
            continue
        # Compute start line including preceding template / qualifiers
        start_idx = text.rfind("\n", 0, m.start()) + 1
        while start_idx > 0:
            prev_nl = text.rfind("\n", 0, start_idx - 1)
            prev_line = text[prev_nl + 1:start_idx].strip()
            if (
                prev_line.startswith("template")
                or prev_line.startswith("__global__")
                or prev_line.startswith("__device__")
                or prev_line.startswith("__host__")
                or prev_line.startswith("__launch_bounds__")
                or prev_line.startswith("static")
                or prev_line.startswith("inline")
                or prev_line.startswith("HERD_")
            ):
                start_idx = prev_nl + 1
            else:
                break
        raw = text[start_idx:brace_close + 1]
        if is_struct:
            raw += ";"
        return raw
    if required:
        raise AssertionError(f"Missing definition: {name}")
    return None


def index_local_functions(src_pp: str) -> Dict[str, str]:
    """Index top-level/namespace function definitions by name for transitive callee audits."""
    funcs: Dict[str, str] = {}
    pat = re.compile(
        r"(?m)^[ \t]*(?:template\s*<[^>\n]+>\s*\n)?"
        r"(?:(?:__device__|__host__|__global__|__forceinline__|__launch_bounds__\s*\([^)]*\)|"
        r"static|inline|constexpr|HERD_MUSA_[A-Z_]+)\s+)+"
        r"(?:const\s+)?(?:unsigned\s+)?[A-Za-z_][\w:<>]*\s*\*?\s*&?\s*\b([A-Za-z_]\w*)\s*\("
    )
    for m in pat.finditer(src_pp):
        fname = m.group(1)
        if fname in ("if", "for", "while", "switch", "return", "sizeof", "static_assert"):
            continue
        if fname in funcs:
            continue
        defn = extract_definition(src_pp, fname, required=False)
        if defn is not None:
            funcs[fname] = defn
    return funcs


def collect_transitive_callees(
    root_name: str,
    root_body: str,
    local_funcs: Dict[str, str],
    extra_funcs: Optional[Dict[str, str]] = None,
) -> List[Tuple[str, str]]:
    """Breadth-first collect all local/header helpers transitively invoked by root_body."""
    extra = extra_funcs or {}
    seen: Set[str] = {root_name}
    out: List[Tuple[str, str]] = []
    queue: List[str] = [root_body]
    call_re = re.compile(r"\b([A-Za-z_]\w*)\s*(?:<[^;{}()]*>)?\s*\(")
    while queue:
        cur = queue.pop(0)
        for m in call_re.finditer(cur):
            cname = m.group(1)
            if cname in seen:
                continue
            body = local_funcs.get(cname) or extra.get(cname)
            if body is not None:
                seen.add(cname)
                out.append((cname, body))
                queue.append(body)
    return out


def extract_shared_decls(kernel_src: str) -> List[str]:
    """Extract all `__shared__ ...;` declarations (supporting nested struct/union braces)."""
    decls: List[str] = []
    pos = 0
    for m in re.finditer(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+", kernel_src):
        if m.start() < pos:
            continue
        i = m.end()
        brace = 0
        while i < len(kernel_src):
            ch = kernel_src[i]
            if ch == "{":
                brace += 1
            elif ch == "}":
                brace -= 1
            elif ch == ";" and brace == 0:
                decls.append(kernel_src[m.end():i + 1].strip())
                pos = i + 1
                break
            i += 1
    return decls


def extract_constexpr_decls(kernel_src: str) -> List[str]:
    """Extract simple scalar `constexpr` definitions inside a kernel for g++ sizeof probes."""
    return re.findall(r"(?m)^\s*(?:static\s+)?constexpr\s+(?:int|unsigned|size_t|uint32_t)\s+\w+\s*=\s*[^;]+;", kernel_src)


def compile_cached_cpp(cpp_src: str, tag: str, std: str = "c++20") -> pathlib.Path:
    digest = hashlib.sha256(cpp_src.encode("utf-8")).hexdigest()[:16]
    exe = BUILD_CACHE / f"{tag}_{digest}"
    if exe.exists():
        return exe
    cpp_path = BUILD_CACHE / f"{tag}_{digest}.cpp"
    tmp_exe = BUILD_CACHE / f".tmp_{tag}_{digest}_{os.getpid()}"
    cpp_path.write_text(cpp_src, encoding="utf-8")
    res = subprocess.run(
        [
            "g++",
            "-O2",
            f"-std={std}",
            "-fno-strict-aliasing",
            "-Wall",
            "-Wextra",
            "-Werror=return-type",
            "-Wno-unused-function",
            "-Wno-unused-parameter",
            f"-I{REPO_ROOT / 'features' / 'musa-compat' / 'include'}",
            str(cpp_path),
            "-o",
            str(tmp_exe),
        ],
        text=True,
        capture_output=True,
    )
    if res.returncode != 0:
        raise AssertionError(f"g++ compile failed for {tag} ({cpp_path}):\n{res.stderr}")
    tmp_exe.replace(exe)
    return exe


def measure_kernel_smem_bytes_gpp(kernel_src: str, tag: str = "route_smem") -> int:
    """Measure exact static SMEM size via g++ sizeof(struct { ... }) over extracted __shared__ decls."""
    decls = extract_shared_decls(kernel_src)
    if not decls:
        return 0
    consts = extract_constexpr_decls(kernel_src)
    body_lines = []
    for c in consts:
        c_clean = re.sub(r"^\s*static\s+", "", c.strip())
        body_lines.append("    static " + c_clean)
    for d in decls:
        body_lines.append("    " + d)
    cpp = (
        "#include <cstddef>\n#include <cstdint>\n#include <cstdio>\n"
        "struct SmemProbe {\n"
        + "\n".join(body_lines)
        + "\n};\n"
        'int main() { std::printf("%zu\\n", sizeof(SmemProbe)); return 0; }\n'
    )
    exe = compile_cached_cpp(cpp, tag)
    out = subprocess.check_output([str(exe)], text=True).strip()
    return int(out)


def find_local_stack_arrays(kernel_src: str) -> List[str]:
    """Detect any non-__shared__, non-`static constexpr` local array declarations (LMEM spill hazard)."""
    brace = kernel_src.find("{")
    if brace < 0:
        return []
    body = kernel_src[brace:]
    # Remove __shared__ declarations (including nested struct/union blocks)
    cleaned = []
    i = 0
    n = len(body)
    while i < n:
        m = re.search(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+", body[i:])
        if not m:
            cleaned.append(body[i:])
            break
        cleaned.append(body[i:i + m.start()])
        j = i + m.end()
        depth = 0
        while j < n:
            if body[j] == "{":
                depth += 1
            elif body[j] == "}":
                depth -= 1
            elif body[j] == ";" and depth == 0:
                j += 1
                break
            j += 1
        i = j
    no_shared = "".join(cleaned)
    # Remove `static constexpr` LUT arrays (constant memory, not local stack)
    no_shared = re.sub(r"\bstatic\s+constexpr\b[^;]+;", "", no_shared)
    # Match local array declarations: `T name[N]...;` or `T name[N] = ...;`
    arr_pat = re.compile(
        r"(?m)^\s*(?:const\s+|volatile\s+)?(?:unsigned\s+|signed\s+)?"
        r"(?:float|double|int|int8_t|int16_t|int32_t|int64_t|uint8_t|uint16_t|uint32_t|uint64_t|size_t|bool|char|short|long|float2|float4|uint2|uint4)\s+"
        r"([A-Za-z_]\w*\s*\[[^\]]+\](?:\s*\[[^\]]+\])?)\s*(?:=|;|\{)"
    )
    return arr_pat.findall(no_shared)


def static_barrier_lower_bound(kernel_src: str) -> int:
    """Compute a sound lower bound on dynamic __syncthreads() executed along unconditional loops.
    Handles top-level unconditional barriers + `for (int j = A; j < B; ++j)` constant-trip loops.
    Returns exact lower bound (e.g., 26 for the old 1 + 8*3 + 1 route_top8 loop).
    """
    brace = kernel_src.find("{")
    if brace < 0:
        return 0
    body = kernel_src[brace + 1:-1]
    # Walk constant-trip for-loops of the form `for (int i = A; i < B; ++i / i += S)`
    loop_pat = re.compile(
        r"\bfor\s*\(\s*(?:int|unsigned|size_t)\s+(\w+)\s*=\s*(\d+)\s*;\s*"
        r"\1\s*<\s*(\d+)\s*;\s*(?:\+\+\1|\1\+\+|\1\s*\+=\s*(\d+))\s*\)\s*\{"
    )
    total = 0
    covered: List[Tuple[int, int]] = []
    for m in loop_pat.finditer(body):
        start_val = int(m.group(2))
        end_val = int(m.group(3))
        step = int(m.group(4)) if m.group(4) else 1
        lbrace = m.end() - 1
        rbrace = _find_matching(body, lbrace, "{", "}")
        if rbrace < 0 or step <= 0 or end_val <= start_val:
            continue
        trips = (end_val - start_val + step - 1) // step
        inner = body[lbrace + 1:rbrace]
        inner_syncs = len(re.findall(r"\b__syncthreads\s*\(\s*\)", inner))
        if inner_syncs > 0:
            total += trips * inner_syncs
            covered.append((m.start(), rbrace + 1))

    # Add top-level __syncthreads() outside covered loops
    for sm in re.finditer(r"\b__syncthreads\s*\(\s*\)", body):
        pos = sm.start()
        if any(a <= pos < b for a, b in covered):
            continue
        total += 1
    return total


def mutate_once(text: str, pattern: str, repl: str, desc: str) -> str:
    out, cnt = re.subn(pattern, repl, text, count=1, flags=re.MULTILINE | re.DOTALL)
    if cnt != 1:
        raise AssertionError(f"Mutant anchor '{desc}' matched {cnt} times (expected 1)")
    return out


# =============================================================================
# Section 2: Contract A & Contract B Static Auditors (Exact Rule IDs)
# =============================================================================

MUSA_DEV_MACROS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": 1,
    "__MUSACC__": 1,
    "__MUSA_ARCH__": 210,
    "__CUDACC__": 1,
    "__HIPCC__": None,
    "__CUDA_ARCH__": 610,
}

HOST_FALLBACK_MACROS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": 1,
    "__MUSACC__": None,
    "__MUSA_ARCH__": None,
    "__CUDACC__": None,
    "__HIPCC__": None,
    "__CUDA_ARCH__": None,
}

SHFL_RE = re.compile(r"\b__shfl(?:_xor|_down|_up)?(?:_sync)?\b")
BALLOT_RE = re.compile(r"\b(?:__ballot_sync|__ballot|__all_sync|__any_sync)\b")
ATOMIC_RE = re.compile(r"\batomic(?:Add|Or|And|Xor|Min|Max|CAS|Exch|Inc|Dec)\s*\(")
SLOW_EXP_RE = re.compile(r"(?<![\w:])(?:__expf|expf)\s*\(")
SFU_EXPF_RE = re.compile(r"\bherd::musa_math::expf_fast\s*\(")
MUSA_INTRINSIC_RE = re.compile(r"\b__musa_[a-z0-9_]+\s*\(")


def audit_contract_a_static(repack_src: str, asym_src: str) -> List[Tuple[str, str]]:
    """Static audit for Contract A (`imma_repack.hip` inplace_r decoupling + `imma_gr_u4_asym.hip` FUSED2)."""
    errs: List[Tuple[str, str]] = []
    rp_pp = strip_comments(preprocess_view(repack_src, MUSA_DEV_MACROS))
    asym_pp = strip_comments(preprocess_view(asym_src, MUSA_DEV_MACROS))

    disp = extract_definition(rp_pp, DISPATCH_FN, required=False)
    if disp is None:
        errs.append(("R1_DISPATCH_FN_MISSING", f"{DISPATCH_FN} missing in imma_repack.hip"))
        return errs

    rp_funcs = index_local_functions(rp_pp)
    callees = collect_transitive_callees(DISPATCH_FN, disp, rp_funcs)
    disp_blob = disp + "\n" + "\n".join(b for _, b in callees)

    # 1. Must expose HERD_MUSA_GR_INPLACE_R env switch
    if f'"{ENV_INPLACE}"' not in disp_blob:
        errs.append(("R1_INPLACE_ENV_MISSING", f'{DISPATCH_FN} (or helper) missing std::getenv("{ENV_INPLACE}")'))

    # 2. `inplace_r_in_prep` must NOT be conjunctively bound to `gr_fuse_finish` or `use_fast_up`
    def _split_top_level(expr: str, op: str) -> List[str]:
        parts: List[str] = []
        cur: List[str] = []
        depth = 0
        i = 0
        while i < len(expr):
            ch = expr[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            if depth == 0 and expr[i:i + len(op)] == op:
                parts.append("".join(cur).strip())
                cur = []
                i += len(op)
                continue
            cur.append(ch)
            i += 1
        if cur:
            parts.append("".join(cur).strip())
        return parts

    def _is_conjunctively_bound(expr: str, ident: str) -> bool:
        for factor in _split_top_level(expr, "&&"):
            f = factor.strip()
            while f.startswith("(") and f.endswith(")") and _find_matching(f, 0, "(", ")") == len(f) - 1:
                f = f[1:-1].strip()
            if not re.search(rf"\b{re.escape(ident)}\b", f):
                continue
            # If the factor has a top-level `||` where another alternative does not require `ident`, it's disjunctive.
            or_terms = _split_top_level(f, "||")
            if len(or_terms) == 1:
                return True
            if all(_is_conjunctively_bound(t, ident) for t in or_terms):
                return True
        return False

    m_ip = re.search(r"\bconst\s+bool\s+inplace_r_in_prep\s*=\s*([^;]+);", disp)
    if m_ip is None:
        errs.append(("R1_INPLACE_VAR_MISSING", "Missing `const bool inplace_r_in_prep = ...;` in dispatch"))
    else:
        rhs = m_ip.group(1)
        if _is_conjunctively_bound(rhs, "gr_fuse_finish"):
            errs.append(("R1_INPLACE_BOUND_TO_FUSE_FINISH", f"inplace_r_in_prep conjunctively bound to gr_fuse_finish: {rhs.strip()}"))
        if _is_conjunctively_bound(rhs, "use_fast_up"):
            errs.append(("R1_INPLACE_BOUND_TO_FAST_UP", f"inplace_r_in_prep still coupled to use_fast_up: {rhs.strip()}"))
        if not re.search(r"\buse_fast_down\b", rhs):
            errs.append(("R1_INPLACE_MISSING_FAST_DOWN_GUARD", f"inplace_r_in_prep missing use_fast_down guard: {rhs.strip()}"))
        if not (re.search(r"\bdo_moe\b", rhs) and re.search(r"\bwrite_prev\b", rhs)):
            errs.append(("R1_INPLACE_MISSING_MODE_GUARD", f"inplace_r_in_prep must require (do_moe || write_prev): {rhs.strip()}"))

    # 3. Entry poka-yoke guard for prev_inj == out_inj (both DO_MOE and WRITE_PREV)
    has_moe_alias = bool(re.search(r"fused_inj\s*&&\s*out_inj\s*&&\s*moe_combine->inject\s*==\s*out_inj", disp))
    has_prev_alias = bool(re.search(r"fused_inj\s*&&\s*out_inj\s*&&\s*prev_inj\s*==\s*out_inj", disp))
    if not (has_moe_alias and has_prev_alias):
        errs.append(("R1_INJ_ALIAS_GUARD_MISSING", "Entry poka-yoke guard for fused_inj && out_inj && (prev_inj|moe_combine->inject) == out_inj missing"))

    # 4. Inplace branches in `use_fast_down`:
    #    - DO_MOE inplace must pass nullptr for comb_out and set `update_r = false;`
    #    - WRITE_PREV inplace must set `update_r = false;`
    #    - READ_ONLY must launch `<false, false, false>` (never WRITE_R_INPLACE=true)
    for m_call in re.finditer(rf"\b{PREP_KERNEL}\s*<\s*([^>]+)\s*>\s*<<<[^>]+>>>\s*\(", disp):
        targs = re.sub(r"\s+", "", m_call.group(1))
        arg_close = _find_matching(disp, m_call.end() - 1, "(", ")")
        call_args = disp[m_call.end():arg_close] if arg_close > 0 else ""
        # Extract the containing branch up to next `}`
        tail = disp[arg_close + 1:arg_close + 160]
        next_close = tail.find("}")
        branch_after = tail[:next_close] if next_close >= 0 else tail
        if targs == "true,false,true":
            # Arg #10 (0-based) is comb_out
            args_list = [a.strip() for a in call_args.split(",")]
            if len(args_list) < 11 or args_list[10] != "nullptr":
                errs.append(("R1_INPLACE_WRITES_COMB_BUF", f"DO_MOE inplace prep must pass comb_out=nullptr, got {args_list[10] if len(args_list) >= 11 else '<short>'}"))
            if not re.search(r"\bupdate_r\s*=\s*false\s*;", branch_after):
                errs.append(("R1_DOUBLE_UPDATE_R", "DO_MOE inplace prep branch must set `update_r = false;`"))
        elif targs == "false,true,true":
            if not re.search(r"\bupdate_r\s*=\s*false\s*;", branch_after):
                errs.append(("R1_DOUBLE_UPDATE_R", "WRITE_PREV inplace prep branch must set `update_r = false;`"))
        elif targs == "false,false,true":
            errs.append(("R1_READONLY_WRITES_R_IO", "READ_ONLY branch launched prep kernel with WRITE_R_INPLACE=true"))

    # Also verify prep kernel's READ_ONLY `else` never writes r_io
    prep_def = extract_definition(rp_pp, PREP_KERNEL, required=False)
    if prep_def is not None:
        m_ro = re.search(r"\}\s*else\s*\{([^{}]*r_io[^{}]*)\}", prep_def)
        if m_ro is not None:
            ro_blk = m_ro.group(1)
            if re.search(r"\br_io\s*(?:\[|\+\s*stream_off\)\s*\[)[^;]*=(?!=)", ro_blk) or re.search(r"\br4\s*\[[^\]]+\]\s*=(?!=)", ro_blk):
                errs.append(("R1_READONLY_WRITES_R_IO", "imma_gr_prep_norm_quant_kernel READ_ONLY branch writes r_io"))

    # 5. Contract A zero-regression guard: `imma_gr_u4_asym.hip` FUSED2 MUST NOT write r_io!
    for kname in (
        "imma_gr_fused_norm_down_u4_asym_r2_kernel",
        "imma_gr_fused_norm_down_u4_asym_r1_kernel",
        "imma_gr_prep_norm_quant_s8_kernel",
    ):
        kdef = extract_definition(asym_pp, kname, required=False)
        if kdef is None:
            errs.append(("R1_ASYM_FUSED2_WRITES_R_IO", f"Missing {kname} in imma_gr_u4_asym.hip"))
            continue
        sig_end = kdef.find("{")
        sig = kdef[:sig_end]
        kbody = kdef[sig_end:]
        if not re.search(r"\bconst\s+float\s*\*\s*(?:__restrict__\s*)?r_io\b", sig):
            errs.append(("R1_ASYM_FUSED2_WRITES_R_IO", f"{kname} r_io parameter must remain `const float* __restrict__ r_io`"))
        if re.search(r"const_cast\s*<[^>]*>\s*\(\s*r_io|\(\s*float\s*\*\s*\)\s*r_io|reinterpret_cast\s*<\s*float4?\s*\*\s*>\s*\(\s*r_io", kbody):
            errs.append(("R1_ASYM_FUSED2_WRITES_R_IO", f"{kname} casts away const on r_io"))
        if re.search(r"\br_io\s*\[[^\]]+\]\s*=(?!=)|\br4\s*\[[^\]]+\]\s*=(?!=)", kbody):
            errs.append(("R1_ASYM_FUSED2_WRITES_R_IO", f"{kname} writes to r_io / r4"))

    asym_disp = extract_definition(asym_pp, "dispatch_gr_fused_g", required=False)
    if asym_disp is None:
        errs.append(("R1_ASYM_FUSED2_WRITES_R_IO", "Missing dispatch_gr_fused_g in imma_gr_u4_asym.hip"))
    else:
        m_f2 = re.search(r"if\s*\(\s*fused2_on\s*&&[^{]*\{", asym_disp)
        if m_f2 is None:
            errs.append(("R1_ASYM_FUSED2_WRITES_R_IO", "Missing fused2_on dispatch branch in dispatch_gr_fused_g"))
        else:
            f2_end = _find_matching(asym_disp, m_f2.end() - 1, "{", "}")
            f2_blk = asym_disp[m_f2.start():f2_end + 1]
            # Must set update_r = true for all 4 (r2/r1 x do_moe/write_prev) branches
            cnt_true = len(re.findall(r"\bupdate_r\s*=\s*true\s*;", f2_blk))
            if cnt_true < 4:
                errs.append(("R1_ASYM_FUSED2_WRITES_R_IO", f"dispatch_gr_fused_g fused2_on branch must defer r_io update (found {cnt_true} `update_r = true;`, expected >=4)"))

    return errs


def audit_contract_b_static(
    u4_src: str,
    no_shfl_hdr_src: Optional[str] = None,
    smem_tag: str = "route_smem",
) -> List[Tuple[str, str]]:
    """Static audit for Contract B (`imma_u4_route_top8_batch_kernel` in `imma_u4_experts.hip`)."""
    errs: List[Tuple[str, str]] = []
    u4_musa = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    u4_host = strip_comments(preprocess_view(u4_src, HOST_FALLBACK_MACROS))

    if not re.search(r'#\s*include\s*["<][^">]*herd_musa_fast_math\.cuh[">]', u4_musa):
        errs.append(("R2_ROUTE_MISSING_FAST_MATH_INCLUDE", 'imma_u4_experts.hip missing explicit #include "herd_musa_fast_math.cuh"'))

    kdef_musa = extract_definition(u4_musa, ROUTE_KERNEL, required=False)
    if kdef_musa is None:
        errs.append(("R2_ROUTE_KERNEL_MISSING", f"{ROUTE_KERNEL} missing in MUSA view"))
        return errs

    if "__launch_bounds__(256, 4)" not in kdef_musa:
        errs.append(("R2_ROUTE_LAUNCH_BOUNDS_MISSING", f"{ROUTE_KERNEL} must keep __launch_bounds__(256, 4)"))

    # Transitive callees in MUSA view
    u4_funcs = index_local_functions(u4_musa)
    hdr_funcs = index_local_functions(strip_comments(preprocess_view(no_shfl_hdr_src, MUSA_DEV_MACROS))) if no_shfl_hdr_src else {}
    callees = collect_transitive_callees(ROUTE_KERNEL, kdef_musa, u4_funcs, hdr_funcs)

    all_musa_bodies = [(ROUTE_KERNEL, kdef_musa)] + callees
    for fn, body in all_musa_bodies:
        if SHFL_RE.search(body):
            errs.append(("R2_ROUTE_SHFL_FORBIDDEN", f"{fn} contains forbidden __shfl* in MUSA view"))
        if BALLOT_RE.search(body):
            errs.append(("R2_ROUTE_BALLOT_FORBIDDEN", f"{fn} contains forbidden __ballot/__all/__any_sync in MUSA view"))
        if ATOMIC_RE.search(body):
            errs.append(("R2_ROUTE_ATOMIC_FORBIDDEN", f"{fn} contains forbidden atomic*() in MUSA view"))

    # Native SFU check under __MUSA_ARCH__=210
    if SLOW_EXP_RE.search(kdef_musa):
        errs.append(("R2_ROUTE_SLOW_MATH_FORBIDDEN", f"{ROUTE_KERNEL} still calls bare expf()/__expf() under __MUSA_ARCH__"))
    if not SFU_EXPF_RE.search(kdef_musa):
        errs.append(("R2_ROUTE_SFU_EXPF_MISSING", f"{ROUTE_KERNEL} must use herd::musa_math::expf_fast under __MUSA_ARCH__"))

    # Host fallback safety: no raw __musa_* intrinsics in host view
    kdef_host = extract_definition(u4_host, ROUTE_KERNEL, required=False)
    if kdef_host is not None and MUSA_INTRINSIC_RE.search(kdef_host):
        errs.append(("R2_ROUTE_HOST_MUSA_LEAK", f"{ROUTE_KERNEL} leaks raw __musa_* intrinsic into non-__MUSA_ARCH__ host view"))

    # Local stack array check (0 B LMEM)
    local_arrs = find_local_stack_arrays(kdef_musa)
    if local_arrs:
        errs.append(("R2_ROUTE_LOCAL_STACK_ARRAY", f"{ROUTE_KERNEL} declares local stack array(s) risking LMEM spill: {local_arrs}"))

    # Exact SMEM measurement via g++ sizeof
    try:
        smem_b = measure_kernel_smem_bytes_gpp(kdef_musa, tag=smem_tag)
    except AssertionError as exc:
        errs.append(("R2_ROUTE_SMEM_PROBE_FAILED", str(exc)))
        smem_b = 0
    if smem_b > ROUTE_SMEM_MAX_B:
        errs.append(("R2_ROUTE_SMEM_EXCEEDED", f"{ROUTE_KERNEL} static SMEM {smem_b} B > {ROUTE_SMEM_MAX_B} B limit"))

    # Static lower bound on dynamic __syncthreads() count (catches 24-barrier loop statically)
    bar_lb = static_barrier_lower_bound(kdef_musa)
    if bar_lb > ROUTE_BARRIER_MAX:
        errs.append((
            "R2_ROUTE_BARRIER_BUDGET_EXCEEDED",
            f"{ROUTE_KERNEL} static lower bound of {bar_lb} dynamic __syncthreads() exceeds <= {ROUTE_BARRIER_MAX}",
        ))

    return errs


# =============================================================================
# Section 3: Contract A Live C++20 Dispatch Matrix + 256T Pipeline & MMU Harness
# =============================================================================

COMMON_CPP_PRELUDE = r'''
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#include <vector>

#include "herd_musa_fast_math.cuh"

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict

using std::expf;
using std::fabsf;
using std::fmaf;
using std::fmaxf;
using std::fminf;
using std::max;
using std::min;

#define __expf(x) (std::exp(x))
#define rsqrtf(x) (1.0f / std::sqrt(x))
static inline int __float2int_rn(float x) { return int(std::nearbyint(x)); }
static inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
static inline float4 make_float4(float a, float b, float c, float d) { return {a, b, c, d}; }
static inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return {a, b, c, d}; }

using __half = uint16_t;
static inline float __half2float(__half v) {
    const uint32_t s = (uint32_t(v) & 0x8000u) << 16;
    const uint32_t e = (uint32_t(v) >> 10) & 0x1fu;
    const uint32_t m = uint32_t(v) & 0x03ffu;
    uint32_t out = 0;
    if (e == 0u) {
        if (m == 0u) out = s;
        else {
            uint32_t mm = m, ee = 127u - 14u;
            while ((mm & 0x0400u) == 0u) { mm <<= 1; --ee; }
            out = s | (ee << 23) | ((mm & 0x03ffu) << 13);
        }
    } else if (e == 31u) {
        out = s | 0x7f800000u | (m << 13);
    } else {
        out = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    return __uint_as_float(out);
}

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    for (int i = 0; i < 4; ++i) {
        c += ((a >> (i * 8)) & 0xFFu) * ((b >> (i * 8)) & 0xFFu);
    }
    return c;
}
'''


def rewrite_gr_host_dispatch(dispatch_src: str) -> str:
    """Rewrite CUDA <<<...>>> launches inside `imma_gr_fused_norm_down_and_up_gate_mean` into tracked calls."""
    out: List[str] = []
    i = 0
    pat = re.compile(r"\b(imma_gr_[A-Za-z0-9_]+)(?:\s*<([^>]+)>)?\s*<<<")
    while i < len(dispatch_src):
        m = pat.search(dispatch_src, i)
        if not m:
            out.append(dispatch_src[i:])
            break
        out.append(dispatch_src[i:m.start()])
        kname = m.group(1)
        targs = (m.group(2) or "").strip()
        j = m.end()
        paren = 0
        chevron_end = -1
        while j < len(dispatch_src) - 2:
            c = dispatch_src[j]
            if c == "(":
                paren += 1
            elif c == ")":
                paren -= 1
            elif paren == 0 and dispatch_src[j:j + 3] == ">>>":
                chevron_end = j
                break
            j += 1
        if chevron_end < 0:
            raise AssertionError(f"Unclosed <<< for {kname}")
        cfg = dispatch_src[m.end():chevron_end]
        parts, cur, dp = [], [], 0
        for c in cfg:
            if c == "(":
                dp += 1
            elif c == ")":
                dp -= 1
            if c == "," and dp == 0:
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(c)
        if cur:
            parts.append("".join(cur).strip())
        grid_expr, blk_expr = parts[0], parts[1]
        rest = dispatch_src[chevron_end + 3:].lstrip()
        ws = len(dispatch_src[chevron_end + 3:]) - len(rest)
        assert dispatch_src[chevron_end + 3 + ws] == "(", f"Expected ( after >>> for {kname}"
        full_name = f"{kname}<{targs}>" if targs else kname
        targs_esc = targs.replace('"', '\\"')
        out.append(f'(set_launch_meta("{kname}", "{targs_esc}", dim3({grid_expr}), unsigned({blk_expr})), &{full_name})(')
        i = chevron_end + 3 + ws + 1
    return "".join(out)


def build_inplace_dispatch_harness_cpp(repack_src: str, repack_hdr: str) -> str:
    """Compile real `imma_gr_fused_norm_down_and_up_gate_mean` + transitive non-kernel helpers."""
    rp_pp = strip_comments(preprocess_view(repack_src, MUSA_DEV_MACROS))
    hdr_sub = (
        extract_definition(repack_hdr, "imma_align16")
        + "\n"
        + extract_definition(repack_hdr, "ImmaGrMatDesc")
        + "\n"
        + extract_definition(repack_hdr, "ImmaGrFusedMoeCombine")
    )
    raw_fn = extract_definition(rp_pp, DISPATCH_FN)
    # Collect any local non-kernel helper functions invoked by DISPATCH_FN (e.g. env helpers)
    rp_funcs = index_local_functions(rp_pp)
    helper_defs = []
    for cname, cbody in collect_transitive_callees(DISPATCH_FN, raw_fn, rp_funcs):
        if "__global__" in cbody or cname == "imma_align16" or cname.startswith("imma_gr_prep_") or cname.endswith("_kernel"):
            continue
        helper_defs.append(cbody)

    rewritten_fn = rewrite_gr_host_dispatch(raw_fn)
    return COMMON_CPP_PRELUDE + r'''
struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
using cudaStream_t = void*;
using cudaEvent_t = void*;
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0 };
constexpr int cudaSuccess = 0;
static inline int cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* st) { *st = cudaStreamCaptureStatusNone; return 0; }
static inline void cudaEventCreate(cudaEvent_t*) {}
static inline void cudaEventRecord(cudaEvent_t, cudaStream_t) {}
static inline void cudaEventSynchronize(cudaEvent_t) {}
static inline void cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 0.0f; }
static inline void cudaEventDestroy(cudaEvent_t) {}
''' + hdr_sub + "\n" + "\n".join(helper_defs) + r'''
struct LaunchEvent {
    std::string kernel;
    std::string targs;
    unsigned gx, gy, gz, blk;
    int comb_nn = -1; // prep comb_out != nullptr
    int upd_ao_nn = -1;
    int upd_inj_nn = -1;
};
static std::vector<LaunchEvent> g_launches;
static struct { const char* kname; const char* targs; dim3 grid; unsigned blk; } g_next_meta;
static inline void set_launch_meta(const char* k, const char* t, dim3 g, unsigned b) { g_next_meta = {k, t, g, b}; }

template <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false>
static void imma_gr_prep_norm_quant_kernel(float*, const float*, const float*, const float*,
                                           const float*, const float*, const float*, const float*,
                                           const uint16_t*, float*, float* comb_out, uint32_t*,
                                           float*, uint32_t*, int, float) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk,
                          comb_out != nullptr ? 1 : 0, -1, -1});
}

template <int R, bool IS_U4_DN>
static void imma_gr_down_prequant_rN_kernel(const uint4*, const uint32_t*, const float*,
                                            const uint32_t*, float*, int, int, int) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1, -1});
}

static void imma_gr_finish_lo_quant_kernel(const float*, const float*, float, int, float*,
                                           float*, bool, uint32_t*, float*, uint32_t*, float, int) {
    g_launches.push_back({g_next_meta.kname, "", g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1, -1});
}

template <int R, bool IS_U4_UP, bool UPDATE_R>
static void imma_gr_up_gate_mean_128cta_rN_kernel(const uint32_t*, const float*, const uint32_t*,
                                                 const uint4*, const float*, const uint32_t*,
                                                 const float*, float*, float*,
                                                 const float* upd_ao, const float* upd_inj, int, int) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1,
                          upd_ao != nullptr ? 1 : 0, upd_inj != nullptr ? 1 : 0});
}

template <int R, bool IS_U4_UP, bool UPDATE_R>
static void imma_gr_finish_up_128cta_rN_kernel(const float*, const float*, float, int,
                                               float*, float*, bool, const uint4*, const float*,
                                               const uint32_t*, const float*, float*, float*,
                                               const float* upd_ao, const float* upd_inj,
                                               float, int, int) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1,
                          upd_ao != nullptr ? 1 : 0, upd_inj != nullptr ? 1 : 0});
}

template <int R, bool IS_U4_UP, bool UPDATE_R>
static void imma_gr_finish_up_gate_mean_32x256_rN_kernel(const float*, const float*, float, int, float*, float*, bool,
                                                         const uint4*, const float*, const uint32_t*, const float*,
                                                         float*, float*, const float* upd_ao, const float* upd_inj,
                                                         float, int, int) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1,
                          upd_ao != nullptr ? 1 : 0, upd_inj != nullptr ? 1 : 0});
}

template <bool IS_U4_UP, bool UPDATE_R>
static void imma_gr_finish_up_gate_mean_32x256_kernel(const float*, const float*, float, int, float*, float*, bool,
                                                      const uint4*, const float*, const uint32_t*, const float*,
                                                      float*, float*, const float* upd_ao, const float* upd_inj,
                                                      float, int) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1,
                          upd_ao != nullptr ? 1 : 0, upd_inj != nullptr ? 1 : 0});
}

template <int NT>
static void imma_gr_moe_combine_only_kernel(const float*, const float*, const float*, const float*, float*, int) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1, -1});
}
template <bool A, bool B>
static void imma_gr_fused_norm_down_20x4x256_r4_kernel(const uint4*, const float*, const float*, const float*,
                                                       const float*, const uint16_t*, float*, float*, int, int, int, float) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1, -1});
}
template <bool A, bool B>
static void imma_gr_fused_norm_down_20x4x256_r2_kernel(const uint4*, const float*, const float*, const float*,
                                                       const float*, const uint16_t*, float*, float*, int, float) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1, -1});
}
template <bool A>
static void imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel(const uint4*, const float*, const float*, const float*,
                                                                   const float*, const float*, const float*, const float*,
                                                                   const uint16_t*, float*, float*, float*, int, int, int, int, float) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1, -1});
}
template <bool A>
static void imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel(const uint4*, const float*, const float*, const float*,
                                                                   const float*, const float*, const float*, const float*,
                                                                   const uint16_t*, float*, float*, float*, int, int, float) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1, -1});
}
template <bool A>
static void imma_gr_fused_moe_combine_norm_down_10x4x512_kernel(const uint4*, const float*, const float*, const float*,
                                                                const float*, const float*, const float*, const float*,
                                                                const uint16_t*, float*, float*, float*, int, int, int, float) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1, -1});
}
template <bool A, bool B>
static void imma_gr_fused_norm_down_20x4x256_kernel(const uint4*, const float*, const float*, const float*,
                                                    const float*, const uint16_t*, float*, float*, int, int, float) {
    g_launches.push_back({g_next_meta.kname, g_next_meta.targs, g_next_meta.grid.x,
                          g_next_meta.grid.y, g_next_meta.grid.z, g_next_meta.blk, -1, -1, -1});
}

''' + rewritten_fn + r'''

int main(int argc, char** argv) {
    // Args: rows u4_dn u4_up mode fused_inj hc_lr work_mode alias_inj
    if (argc != 9) return 2;
    const int rows = std::atoi(argv[1]);
    const bool u4_dn = std::atoi(argv[2]) != 0;
    const bool u4_up = std::atoi(argv[3]) != 0;
    const int mode = std::atoi(argv[4]); // 0=READ_ONLY, 1=WRITE_PREV, 2=DO_MOE
    const bool fused_inj = std::atoi(argv[5]) != 0;
    const int hc_lr = std::atoi(argv[6]);
    const int work_mode = std::atoi(argv[7]); // 0=full, 1=tight_4096_no_fast_down, 2=too_small
    const bool alias_inj = std::atoi(argv[8]) != 0;

    const int n_pad = 320;
    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(n_pad) * sizeof(float));
    const size_t comb_b = (mode == 2) ? imma_align16(size_t(rows) * 2048u * sizeof(float)) : 0u;
    size_t work_bytes = part_b + comb_b + (256u << 10);
    if (work_mode == 1) work_bytes = part_b + comb_b + 4096u;
    else if (work_mode == 2) work_bytes = (part_b + comb_b > 16u) ? (part_b + comb_b - 16u) : 0u;

    alignas(16) static uint8_t d_dummy[16][64] = {};
    float* r_io = reinterpret_cast<float*>(d_dummy[0]);
    float* block_out = reinterpret_cast<float*>(d_dummy[1]);
    float* prev_inj = reinterpret_cast<float*>(d_dummy[2]);
    float* w_norm = reinterpret_cast<float*>(d_dummy[3]);
    float* gr_xn = reinterpret_cast<float*>(d_dummy[4]);
    float* gr_lo = reinterpret_cast<float*>(d_dummy[5]);
    float* out_inj = reinterpret_cast<float*>(d_dummy[6]);
    float* out_mixed = reinterpret_cast<float*>(d_dummy[7]);
    float* fo = reinterpret_cast<float*>(d_dummy[8]);
    float* sg = reinterpret_cast<float*>(d_dummy[9]);
    float* d_exp = reinterpret_cast<float*>(d_dummy[10]);
    float* w_moe = reinterpret_cast<float*>(d_dummy[11]);
    void* wd_base = d_dummy[12];
    void* wu_base = d_dummy[13];
    void* scratch = d_dummy[14];
    void* stream = d_dummy[15];

    ImmaGrMatDesc w_down{wd_base, 64u, 128u, 8192, fused_inj ? hc_lr + 4 : hc_lr, n_pad, u4_dn, 1.0f, false, 0u};
    ImmaGrMatDesc w_up{wu_base, 64u, 128u, hc_lr, 8192, 8192, u4_up, 1.0f, false, 0u};
    ImmaGrFusedMoeCombine moe{fo, sg, d_exp, w_moe, alias_inj ? out_inj : prev_inj, 8};

    g_launches.clear();
    const bool ok = imma_gr_fused_norm_down_and_up_gate_mean(
        w_down, w_up, r_io,
        mode == 1 ? block_out : nullptr,
        mode == 1 ? (alias_inj ? out_inj : prev_inj) : nullptr,
        w_norm, gr_xn, gr_lo, out_inj, out_mixed,
        hc_lr, 2048, 4, rows, 1e-5f,
        mode == 1, fused_inj,
        mode == 2 ? &moe : nullptr,
        scratch, work_bytes, stream);

    std::printf("{\"ret\":%d,\"launches\":[", ok ? 1 : 0);
    for (size_t k = 0; k < g_launches.size(); ++k) {
        const auto& e = g_launches[k];
        if (k) std::printf(",");
        std::printf("{\"k\":\"%s\",\"t\":\"%s\",\"g\":[%u,%u,%u],\"c\":%d,\"ao\":%d,\"inj\":%d}",
                    e.kernel.c_str(), e.targs.c_str(), e.gx, e.gy, e.gz,
                    e.comb_nn, e.upd_ao_nn, e.upd_inj_nn);
    }
    std::printf("]}\n");
    return 0;
}
'''


def run_dispatch_exe(
    exe: pathlib.Path,
    env_over: Dict[str, Optional[str]],
    args: Sequence[int],
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    for k in (
        "HERD_MUSA_GR_FAST",
        "HERD_MUSA_GR_SHARE_WEIGHTS",
        "HERD_MUSA_GR_FAST_MIN_ROWS",
        "HERD_MUSA_DECOUPLE_MOE_COMBINE",
        "HERD_MUSA_GR_UP_R4_FOR_R8",
        ENV_FUSE,
        ENV_INPLACE,
    ):
        env.pop(k, None)
    for k, v in env_over.items():
        if v is not None:
            env[k] = v
    return subprocess.run(
        [str(exe)] + [str(x) for x in args],
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
    )


# Algorithm G Dispatch CCT Table:
# Axes: mode in {0=READ_ONLY, 1=WRITE_PREV, 2=DO_MOE}
#     x prev_inj_alias in {0, 1} x fused_inj in {0, 1}
#     x rows in {1, 2, 3, 4, 8}
#     x use_fast_up in {true(GR_FAST=1), false(GR_FAST=3)} + use_fast_down=false (GR_FAST=2, GR_FAST=0, rows=1, tight)
#     x HERD_MUSA_GR_INPLACE_R in {unset, "0", "1"} x HERD_MUSA_GR_FUSE_FINISH in {unset, "1"}
# Signature per step: (kernel, targs_no_space, comb_nn, upd_ao_nn, upd_inj_nn)
INPLACE_DISPATCH_CCT_TABLE = [
    # --- Default (HERD_MUSA_GR_INPLACE_R unset, GR_FUSE_FINISH unset): 4-launch inplace_r_in_prep=true! ---
    ("g01_default_moe_r2_fast_up", {}, [2, 0, 0, 2, 1, 256, 0, 0], (1, [
        (PREP_KERNEL, "true,false,true", 0, None, None),
        (DOWN_PREQ_KERNEL, "2,false", None, None, None),
        (LO_KERNEL, "", None, None, None),
        (UP_128_KERNEL, "2,false,false", None, 0, 0),
    ])),
    ("g02_default_prev_r3_fast_up", {}, [3, 1, 0, 1, 1, 256, 0, 0], (1, [
        (PREP_KERNEL, "false,true,true", 0, None, None),
        (DOWN_PREQ_KERNEL, "4,true", None, None, None),
        (LO_KERNEL, "", None, None, None),
        (UP_128_KERNEL, "4,false,false", None, 0, 0),
    ])),
    ("g03_default_moe_r4_fast_up", {}, [4, 1, 1, 2, 1, 256, 0, 0], (1, [
        (PREP_KERNEL, "true,false,true", 0, None, None),
        (DOWN_PREQ_KERNEL, "4,true", None, None, None),
        (LO_KERNEL, "", None, None, None),
        (UP_128_KERNEL, "4,true,false", None, 0, 0),
    ])),
    ("g04_default_prev_r8_fast_up", {}, [8, 0, 1, 1, 0, 128, 0, 0], (1, [
        (PREP_KERNEL, "false,true,true", 0, None, None),
        (DOWN_PREQ_KERNEL, "8,false", None, None, None),
        (LO_KERNEL, "", None, None, None),
        (UP_128_KERNEL, "8,true,false", None, 0, 0),
    ])),
    ("g05_default_rows1_minrows1_inplace", {"HERD_MUSA_GR_FAST_MIN_ROWS": "1"}, [1, 0, 0, 2, 1, 128, 0, 0], (1, [
        (PREP_KERNEL, "true,false,true", 0, None, None),
        (DOWN_PREQ_KERNEL, "2,false", None, None, None),
        (LO_KERNEL, "", None, None, None),
        (UP_128_KERNEL, "2,false,false", None, 0, 0),
    ])),
    # --- Explicit HERD_MUSA_GR_INPLACE_R="1" ---
    ("g06_env1_moe_r4_fast_up", {ENV_INPLACE: "1"}, [4, 0, 0, 2, 1, 256, 0, 0], (1, [
        (PREP_KERNEL, "true,false,true", 0, None, None),
        (DOWN_PREQ_KERNEL, "4,false", None, None, None),
        (LO_KERNEL, "", None, None, None),
        (UP_128_KERNEL, "4,false,false", None, 0, 0),
    ])),
    # --- Explicit HERD_MUSA_GR_INPLACE_R="0" fallback: prep does NOT write r_io, writes comb_buf, up updates r_io! ---
    ("g07_env0_moe_r4_fallback", {ENV_INPLACE: "0"}, [4, 1, 1, 2, 1, 256, 0, 0], (1, [
        (PREP_KERNEL, "true,false,false", 1, None, None),
        (DOWN_PREQ_KERNEL, "4,true", None, None, None),
        (LO_KERNEL, "", None, None, None),
        (UP_128_KERNEL, "4,true,true", None, 1, 1),
    ])),
    ("g08_env0_prev_r2_fallback", {ENV_INPLACE: "0"}, [2, 0, 0, 1, 1, 256, 0, 0], (1, [
        (PREP_KERNEL, "false,true,false", 0, None, None),
        (DOWN_PREQ_KERNEL, "2,false", None, None, None),
        (LO_KERNEL, "", None, None, None),
        (UP_128_KERNEL, "2,false,true", None, 1, 1),
    ])),
    # --- use_fast_up == false (GR_FAST=3): decoupled from use_fast_up! finish_up_32x256 takes UPDATE_R=false! ---
    ("g09_fast3_default_moe_r4_32x256_noupdate", {"HERD_MUSA_GR_FAST": "3"}, [4, 1, 1, 2, 1, 256, 0, 0], (1, [
        (PREP_KERNEL, "true,false,true", 0, None, None),
        (DOWN_PREQ_KERNEL, "4,true", None, None, None),
        (UP_32_RN_KERNEL, "4,true,false", None, 0, 0),
    ])),
    ("g10_fast3_env1_prev_r8_32x256_noupdate", {"HERD_MUSA_GR_FAST": "3", ENV_INPLACE: "1"}, [8, 0, 0, 1, 0, 128, 0, 0], (1, [
        (PREP_KERNEL, "false,true,true", 0, None, None),
        (DOWN_PREQ_KERNEL, "8,false", None, None, None),
        (UP_32_RN_KERNEL, "8,false,false", None, 0, 0),
    ])),
    ("g11_fast3_env1_rows1_minrows1_32x256_r1", {"HERD_MUSA_GR_FAST": "3", "HERD_MUSA_GR_FAST_MIN_ROWS": "1", ENV_INPLACE: "1"}, [1, 0, 0, 1, 1, 256, 0, 0], (1, [
        (PREP_KERNEL, "false,true,true", 0, None, None),
        (DOWN_PREQ_KERNEL, "2,false", None, None, None),
        (UP_32_R1_KERNEL, "false,false", None, 0, 0),
    ])),
    ("g12_fast3_env0_moe_r4_32x256_fallback_update", {"HERD_MUSA_GR_FAST": "3", ENV_INPLACE: "0"}, [4, 1, 1, 2, 1, 256, 0, 0], (1, [
        (PREP_KERNEL, "true,false,false", 1, None, None),
        (DOWN_PREQ_KERNEL, "4,true", None, None, None),
        (UP_32_RN_KERNEL, "4,true,true", None, 1, 1),
    ])),
    # --- READ_ONLY: NEVER writes r_io across env in {unset, "0", "1"} and use_fast_up in {true, false} ---
    ("g13_readonly_default_r2_fast_up", {}, [2, 0, 0, 0, 1, 256, 0, 0], (1, [
        (PREP_KERNEL, "false,false,false", 0, None, None),
        (DOWN_PREQ_KERNEL, "2,false", None, None, None),
        (LO_KERNEL, "", None, None, None),
        (UP_128_KERNEL, "2,false,false", None, 0, 0),
    ])),
    ("g14_readonly_env1_r8_fast3", {"HERD_MUSA_GR_FAST": "3", ENV_INPLACE: "1"}, [8, 1, 0, 0, 0, 128, 0, 0], (1, [
        (PREP_KERNEL, "false,false,false", 0, None, None),
        (DOWN_PREQ_KERNEL, "8,true", None, None, None),
        (UP_32_RN_KERNEL, "8,false,false", None, 0, 0),
    ])),
    ("g15_readonly_env0_r4_fast_up", {ENV_INPLACE: "0"}, [4, 0, 1, 0, 1, 256, 0, 0], (1, [
        (PREP_KERNEL, "false,false,false", 0, None, None),
        (DOWN_PREQ_KERNEL, "4,false", None, None, None),
        (LO_KERNEL, "", None, None, None),
        (UP_128_KERNEL, "4,true,false", None, 0, 0),
    ])),
    # --- use_fast_down == false: MUST NOT take inplace_r_in_prep; MUST keep UPDATE_R=true! ---
    ("g16_rows1_default_minrows2_no_fast_down_moe", {}, [1, 0, 0, 2, 1, 256, 0, 0], (1, [
        ("imma_gr_fused_moe_combine_norm_down_10x4x512_kernel", "false", None, None, None),
        (UP_32_R1_KERNEL, "false,true", None, 1, 1),
    ])),
    ("g17_grfast2_no_fast_down_moe_r4_must_update_r", {"HERD_MUSA_GR_FAST": "2", ENV_INPLACE: "1"}, [4, 1, 1, 2, 1, 256, 0, 0], (1, [
        ("imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel", "true", None, None, None),
        (LO_KERNEL, "", None, None, None),
        (UP_128_KERNEL, "4,true,true", None, 1, 1),
    ])),
    ("g18_grfast0_no_fast_down_prev_r2_must_update_r", {"HERD_MUSA_GR_FAST": "0", ENV_INPLACE: "1"}, [2, 0, 0, 1, 1, 256, 0, 0], (1, [
        ("imma_gr_fused_norm_down_20x4x256_r2_kernel", "false,true", None, None, None),
        (UP_32_RN_KERNEL, "2,false,true", None, 1, 1),
    ])),
    ("g19_tight_4096_no_fast_down_moe_r8_must_update_r", {ENV_INPLACE: "1"}, [8, 0, 1, 2, 0, 128, 1, 0], (1, [
        ("imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel", "false", None, None, None),
        (LO_KERNEL, "", None, None, None),
        (UP_128_KERNEL, "8,true,true", None, 1, 1),
    ])),
    # --- prev_inj == out_inj alias axis ---
    ("g20_alias_fused_inj1_moe_pokayoke_reject", {}, [4, 0, 0, 2, 1, 256, 0, 1], (0, [])),
    ("g21_alias_fused_inj1_prev_pokayoke_reject", {ENV_INPLACE: "1"}, [2, 0, 0, 1, 1, 256, 0, 1], (0, [])),
    ("g22_alias_fused_inj0_moe_allowed_inplace", {}, [4, 0, 0, 2, 0, 256, 0, 1], (1, [
        (PREP_KERNEL, "true,false,true", 0, None, None),
        (DOWN_PREQ_KERNEL, "4,false", None, None, None),
        (LO_KERNEL, "", None, None, None),
        (UP_128_KERNEL, "4,false,false", None, 0, 0),
    ])),
    ("g23_alias_fused_inj0_prev_allowed_inplace", {ENV_INPLACE: "1"}, [2, 1, 0, 1, 0, 128, 0, 1], (1, [
        (PREP_KERNEL, "false,true,true", 0, None, None),
        (DOWN_PREQ_KERNEL, "2,true", None, None, None),
        (LO_KERNEL, "", None, None, None),
        (UP_128_KERNEL, "2,false,false", None, 0, 0),
    ])),
    # --- Coexistence with opt-in HERD_MUSA_GR_FUSE_FINISH=1 ---
    ("g24_fuse_finish1_default_inplace_3launch", {ENV_FUSE: "1"}, [4, 1, 1, 2, 1, 256, 0, 0], (1, [
        (PREP_KERNEL, "true,false,true", 0, None, None),
        (DOWN_PREQ_KERNEL, "4,true", None, None, None),
        (FUSE_UP_KERNEL, "4,true,false", None, 0, 0),
    ])),
]

INPLACE_ENV_FAIL_CLOSED_TABLE = [
    (None, "INPLACE_1"),
    ("1", "INPLACE_1"),
    ("0", "INPLACE_0"),
    ("", "ABORT"),
    ("2", "ABORT"),
    ("yes", "ABORT"),
    ("true", "ABORT"),
    ("false", "ABORT"),
    ("10", "ABORT"),
    ("01", "ABORT"),
    (" 1", "ABORT"),
]


def evaluate_dispatch_contract(repack_src: str, repack_hdr: str, tag: str = "x3_disp") -> List[Tuple[str, str]]:
    """Compile and execute the full C++20 env fail-closed & Algorithm-G dispatch matrix."""
    errs: List[Tuple[str, str]] = []
    exe = compile_cached_cpp(build_inplace_dispatch_harness_cpp(repack_src, repack_hdr), tag)

    # 1. Fail-closed env probe on default rows=4, DO_MOE, GR_FAST=1
    for val, expected in INPLACE_ENV_FAIL_CLOSED_TABLE:
        p = run_dispatch_exe(exe, {ENV_INPLACE: val} if val is not None else {}, [4, 0, 0, 2, 1, 256, 0, 0])
        if expected == "ABORT":
            if p.returncode == 0 or ENV_INPLACE not in p.stderr:
                errs.append((
                    "R1_INPLACE_ENV_NOT_FAIL_CLOSED",
                    f"{ENV_INPLACE}={val!r} returned rc={p.returncode}, stderr={p.stderr!r} (expected abort mentioning {ENV_INPLACE})",
                ))
        else:
            if p.returncode != 0:
                errs.append(("R1_INPLACE_ENV_CRASHED", f"{ENV_INPLACE}={val!r} failed rc={p.returncode}: {p.stderr!r}"))
                continue
            data = json.loads(p.stdout.strip())
            prep_ev = data["launches"][0] if data["launches"] else {}
            up_ev = data["launches"][-1] if data["launches"] else {}
            want_inplace = expected == "INPLACE_1"
            got_prep_t = prep_ev.get("t", "").replace(" ", "")
            got_up_t = up_ev.get("t", "").replace(" ", "")
            if want_inplace and got_prep_t != "true,false,true":
                rule = "R1_INPLACE_DEFAULT_NOT_ON" if val is None else "R1_INPLACE_ENV1_NOT_ON"
                errs.append((rule, f"{ENV_INPLACE}={val!r} prep targs={got_prep_t!r}, expected 'true,false,true'"))
            if want_inplace and got_prep_t == "true,false,true" and not got_up_t.endswith(",false"):
                errs.append(("R1_DOUBLE_UPDATE_R", f"{ENV_INPLACE}={val!r} up targs={got_up_t!r} kept UPDATE_R=true"))
            if want_inplace and prep_ev.get("c") != 0:
                errs.append(("R1_INPLACE_WRITES_COMB_BUF", f"{ENV_INPLACE}={val!r} passed non-null comb_out"))
            if (not want_inplace) and got_prep_t != "true,false,false":
                errs.append(("R1_INPLACE_ENV0_NOT_OFF", f"{ENV_INPLACE}='0' did not disable inplace prep: {got_prep_t!r}"))
            if (not want_inplace) and not got_up_t.endswith(",true"):
                errs.append(("R1_INPLACE_ENV0_DROPPED_UPDATE_R", f"{ENV_INPLACE}='0' dropped UPDATE_R=true: {got_up_t!r}"))

    # 2. Full 24-row Algorithm-G CCT matrix
    for cid, env_over, args, (exp_ret, exp_steps) in INPLACE_DISPATCH_CCT_TABLE:
        p = run_dispatch_exe(exe, env_over, args)
        if p.returncode != 0:
            errs.append(("R3_DISPATCH_CRASH", f"[{cid}] rc={p.returncode}, stderr={p.stderr!r}"))
            continue
        res = json.loads(p.stdout.strip())
        if res["ret"] != exp_ret:
            rule = "R1_INJ_ALIAS_GUARD_MISSING" if "alias_fused_inj1" in cid else "R3_DISPATCH_RET_MISMATCH"
            errs.append((rule, f"[{cid}] ret={res['ret']} != expected {exp_ret}"))
            continue
        launches = res["launches"]
        if len(launches) != len(exp_steps):
            errs.append(("R3_DISPATCH_LAUNCH_COUNT", f"[{cid}] got {len(launches)} launches != {len(exp_steps)}: {launches}"))
            continue
        for idx, (ev, (ek, et, ec, eao, einj)) in enumerate(zip(launches, exp_steps)):
            got_t = ev["t"].replace(" ", "")
            if ev["k"] != ek or got_t != et:
                rule = "R3_DISPATCH_STEP_MISMATCH"
                if cid.startswith("g09_") or cid.startswith("g10_") or cid.startswith("g11_"):
                    rule = "R1_INPLACE_BOUND_TO_FAST_UP"
                elif cid.startswith("g01_") or cid.startswith("g02_") or cid.startswith("g03_") or cid.startswith("g04_"):
                    rule = "R1_INPLACE_DEFAULT_NOT_ON"
                elif cid.startswith("g13_") or cid.startswith("g14_") or cid.startswith("g15_"):
                    rule = "R1_READONLY_WRITES_R_IO"
                errs.append((rule, f"[{cid}] step {idx}: got ({ev['k']}<{got_t}>) != expected ({ek}<{et}>)"))
            if ec is not None and ev["c"] != ec:
                errs.append(("R1_INPLACE_WRITES_COMB_BUF", f"[{cid}] step {idx}: comb_out nonnull={ev['c']} != expected {ec}"))
            if eao is not None and ev["ao"] != eao:
                errs.append(("R1_DOUBLE_UPDATE_R" if eao == 0 else "R3_DISPATCH_UPD_AO_MISMATCH", f"[{cid}] step {idx}: upd_ao nonnull={ev['ao']} != {eao}"))
            if einj is not None and ev["inj"] != einj:
                errs.append(("R1_DOUBLE_UPDATE_R" if einj == 0 else "R3_DISPATCH_UPD_INJ_MISMATCH", f"[{cid}] step {idx}: upd_inj nonnull={ev['inj']} != {einj}"))

    return errs


# =============================================================================
# Section 4: Generic 256-Fiber Byte-Level Guarded-SMEM Runtime + Two Oracles
# =============================================================================

FIBER_GUARDED_SMEM_CPP = COMMON_CPP_PRELUDE + r'''
struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
static dim3 blockIdx{0, 0, 0}, threadIdx{0, 0, 0};

static void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

constexpr int kThreads = 256;
constexpr int kWarpSize = 32;
constexpr int kWarps = kThreads / kWarpSize;

enum class Phase { ready, barrier, shuffle, done };
struct Lane {
    ucontext_t ctx{};
    alignas(std::max_align_t) char stack[32768];
    Phase phase = Phase::ready;
    uint32_t sent = 0, recv = 0;
    int key = 0;
};

// Byte-granular race-checked SMEM arena (supports uint8_t, uint16_t, float, int32_t, uint32_t, uint64_t & unions).
struct ByteArena {
    std::string label;
    int cap_bytes = 0;
    std::vector<uint8_t> data;
    std::vector<uint8_t> init;
    std::vector<int> w_epoch;
    std::vector<int16_t> w_tid;
    std::vector<int> r_epoch;
    std::vector<std::array<uint64_t, 4>> r_mask;

    void reset(const char* lbl, int nbytes) {
        label = lbl;
        cap_bytes = nbytes;
        data.assign(size_t(nbytes), 0xA5u);
        init.assign(size_t(nbytes), 0u);
        w_epoch.assign(size_t(nbytes), -1);
        w_tid.assign(size_t(nbytes), -1);
        r_epoch.assign(size_t(nbytes), -1);
        r_mask.assign(size_t(nbytes), {0, 0, 0, 0});
    }

    static bool has_other_reader(const std::array<uint64_t, 4>& mask, int tid) {
        const int word = tid >> 6;
        const uint64_t bit = uint64_t(1) << (tid & 63);
        for (int i = 0; i < 4; ++i) {
            const uint64_t m = (i == word) ? (mask[i] & ~bit) : mask[i];
            if (m != 0u) return true;
        }
        return false;
    }

    template <typename T>
    T read_at(int byte_off, int tid, int epoch) {
        constexpr int sz = int(sizeof(T));
        if (byte_off < 0 || byte_off + sz > cap_bytes) {
            std::ostringstream os;
            os << "SMEM_OOB_READ(" << label << "+0x" << std::hex << byte_off << ", sz=" << std::dec << sz << ", cap=" << cap_bytes << ")";
            throw std::runtime_error(os.str());
        }
        for (int k = 0; k < sz; ++k) {
            const int b = byte_off + k;
            if (!init[b]) {
                std::ostringstream os;
                os << "SMEM_UNINIT_READ(" << label << "[" << b << "] epoch=" << epoch << " tid=" << tid << ")";
                throw std::runtime_error(os.str());
            }
            if (w_epoch[b] == epoch && w_tid[b] != tid) {
                std::ostringstream os;
                os << "SMEM_RAW_RACE(" << label << "[" << b << "] epoch=" << epoch
                   << " writer=" << w_tid[b] << " reader=" << tid << ")";
                throw std::runtime_error(os.str());
            }
            if (r_epoch[b] != epoch) {
                r_epoch[b] = epoch;
                r_mask[b] = {0, 0, 0, 0};
            }
            r_mask[b][tid >> 6] |= (uint64_t(1) << (tid & 63));
        }
        T val{};
        std::memcpy(&val, &data[byte_off], sz);
        return val;
    }

    template <typename T>
    void write_at(int byte_off, T val, int tid, int epoch) {
        constexpr int sz = int(sizeof(T));
        if (byte_off < 0 || byte_off + sz > cap_bytes) {
            std::ostringstream os;
            os << "SMEM_OOB_WRITE(" << label << "+0x" << std::hex << byte_off << ", sz=" << std::dec << sz << ", cap=" << cap_bytes << ")";
            throw std::runtime_error(os.str());
        }
        uint8_t tmp[sizeof(T)];
        std::memcpy(tmp, &val, sz);
        for (int k = 0; k < sz; ++k) {
            const int b = byte_off + k;
            if (w_epoch[b] == epoch && w_tid[b] != tid) {
                std::ostringstream os;
                os << "SMEM_WAW_RACE(" << label << "[" << b << "] epoch=" << epoch
                   << " prev_writer=" << w_tid[b] << " writer=" << tid << ")";
                throw std::runtime_error(os.str());
            }
            if (r_epoch[b] == epoch && has_other_reader(r_mask[b], tid)) {
                std::ostringstream os;
                os << "SMEM_WAR_RACE(" << label << "[" << b << "] epoch=" << epoch
                   << " writer=" << tid << " after same-epoch cross-thread read)";
                throw std::runtime_error(os.str());
            }
            data[b] = tmp[k];
            init[b] = 1u;
            w_epoch[b] = epoch;
            w_tid[b] = int16_t(tid);
        }
    }
};

struct CtaRuntime {
    std::array<Lane, kThreads> lanes;
    ucontext_t host{};
    std::function<void()> step;
    std::exception_ptr error;
    int epoch = 0;
    int barrier_count = 0;
    std::array<ByteArena, 32> arenas;
    std::array<bool, 32> arena_ready{};

    void reset_all() {
        epoch = 0;
        barrier_count = 0;
        arena_ready.fill(false);
    }

    ByteArena* slot(int id, const char* lbl, int nbytes) {
        require(id >= 0 && id < 32, "too many __shared__ arenas");
        if (!arena_ready[id]) {
            arenas[id].reset(lbl, nbytes);
            arena_ready[id] = true;
        }
        return &arenas[id];
    }
};
static CtaRuntime* cta = nullptr;

template <typename T>
struct BPtr;

template <typename T>
struct BRef {
    ByteArena* arena;
    int byte_off;
    int logical_end_bytes;
    operator T() const {
        if (byte_off < 0 || byte_off + int(sizeof(T)) > logical_end_bytes) {
            throw std::runtime_error("SMEM_LOGICAL_OOB_READ(" + arena->label + ")");
        }
        return arena->read_at<T>(byte_off, int(threadIdx.x), cta->epoch);
    }
    BRef& operator=(T v) {
        if (byte_off < 0 || byte_off + int(sizeof(T)) > logical_end_bytes) {
            throw std::runtime_error("SMEM_LOGICAL_OOB_WRITE(" + arena->label + ")");
        }
        arena->write_at<T>(byte_off, v, int(threadIdx.x), cta->epoch);
        return *this;
    }
    BRef& operator=(const BRef& rhs) { return (*this = T(rhs)); }
    BRef& operator+=(T v) { return (*this = T(*this) + v); }
    BRef& operator|=(T v) { return (*this = T(*this) | v); }
    BPtr<T> operator&() const;
};

template <typename T>
struct BPtr {
    ByteArena* arena;
    int byte_off;
    int logical_end_bytes;
    BPtr operator+(int d) const { return {arena, byte_off + d * int(sizeof(T)), logical_end_bytes}; }
    BPtr operator+(size_t d) const { return {arena, byte_off + int(d) * int(sizeof(T)), logical_end_bytes}; }
    BRef<T> operator[](int d) const { return {arena, byte_off + d * int(sizeof(T)), logical_end_bytes}; }
    BRef<T> operator[](size_t d) const { return {arena, byte_off + int(d) * int(sizeof(T)), logical_end_bytes}; }
    BRef<T> operator*() const { return {arena, byte_off, logical_end_bytes}; }
};

template <typename T>
BPtr<T> BRef<T>::operator&() const { return {arena, byte_off, logical_end_bytes}; }

template <typename T, int N>
struct TrackedSmem1D {
    ByteArena* arena;
    int base_bytes;
    TrackedSmem1D(ByteArena* a, int b = 0) : arena(a), base_bytes(b) {}
    BRef<T> operator[](int i) const { return {arena, base_bytes + i * int(sizeof(T)), base_bytes + N * int(sizeof(T))}; }
    BRef<T> operator[](size_t i) const { return {arena, base_bytes + int(i) * int(sizeof(T)), base_bytes + N * int(sizeof(T))}; }
    operator BPtr<T>() const { return {arena, base_bytes, base_bytes + N * int(sizeof(T))}; }
    BPtr<T> operator+(int d) const { return {arena, base_bytes + d * int(sizeof(T)), base_bytes + N * int(sizeof(T))}; }
};

template <typename T, int M, int N>
struct TrackedSmem2D {
    ByteArena* arena;
    int base_bytes;
    TrackedSmem2D(ByteArena* a, int b = 0) : arena(a), base_bytes(b) {}
    TrackedSmem1D<T, N> operator[](int r) const {
        if (r < 0 || r >= M) throw std::runtime_error("SMEM_2D_ROW_OOB(" + arena->label + ")");
        return TrackedSmem1D<T, N>(arena, base_bytes + r * N * int(sizeof(T)));
    }
};

template <typename T>
struct TrackedSmemScalar {
    ByteArena* arena;
    int base_bytes;
    TrackedSmemScalar(ByteArena* a, int b = 0) : arena(a), base_bytes(b) {}
    operator T() const { return arena->read_at<T>(base_bytes, int(threadIdx.x), cta->epoch); }
    TrackedSmemScalar& operator=(T v) { arena->write_at<T>(base_bytes, v, int(threadIdx.x), cta->epoch); return *this; }
};

static void suspend(Phase p, int key) {
    auto& l = cta->lanes[threadIdx.x];
    l.phase = p;
    l.key = key;
    require(swapcontext(&l.ctx, &cta->host) == 0, "swapcontext failed");
}
#define __syncthreads() suspend(Phase::barrier, __LINE__)

template <class T>
static T __shfl_xor_sync(uint32_t mask, T value, int off) {
    static_assert(sizeof(T) == 4);
    require(mask == 0xffffffffu && off > 0 && off < kWarpSize, "invalid __shfl_xor_sync");
    auto& l = cta->lanes[threadIdx.x];
    std::memcpy(&l.sent, &value, 4);
    suspend(Phase::shuffle, off);
    std::memcpy(&value, &l.recv, 4);
    return value;
}

static void lane_entry() {
    try { cta->step(); } catch (...) { cta->error = std::current_exception(); }
    cta->lanes[threadIdx.x].phase = Phase::done;
}

static int execute_cta(dim3 bx, std::function<void()> fn) {
    blockIdx = bx;
    cta->reset_all();
    cta->error = {};
    cta->step = std::move(fn);
    for (int i = 0; i < kThreads; ++i) {
        auto& l = cta->lanes[i];
        require(getcontext(&l.ctx) == 0, "getcontext failed");
        l.phase = Phase::ready;
        l.ctx.uc_stack.ss_sp = l.stack;
        l.ctx.uc_stack.ss_size = sizeof(l.stack);
        l.ctx.uc_link = &cta->host;
        makecontext(&l.ctx, lane_entry, 0);
    }
    static constexpr int kOrders[4][kWarps] = {
        {7, 6, 5, 4, 3, 2, 1, 0},
        {1, 3, 5, 7, 0, 2, 4, 6},
        {0, 7, 1, 6, 2, 5, 3, 4},
        {3, 4, 2, 5, 1, 6, 0, 7},
    };
    for (;;) {
        bool progressed = false;
        const int* order = kOrders[cta->epoch & 3];
        for (int wi = 0; wi < kWarps; ++wi) {
            const int w = order[wi];
            auto* lanes = cta->lanes.data() + w * kWarpSize;
            bool warp_ran = false;
            for (;;) {
                bool stepped = false;
                for (int l = 0; l < kWarpSize; ++l) {
                    if (lanes[l].phase != Phase::ready) continue;
                    threadIdx.x = unsigned(w * kWarpSize + l);
                    require(swapcontext(&cta->host, &lanes[l].ctx) == 0, "swapcontext resume failed");
                    if (cta->error) std::rethrow_exception(cta->error);
                    stepped = true;
                    warp_ran = true;
                }
                if (lanes[0].phase == Phase::shuffle) {
                    const int off = lanes[0].key;
                    for (int l = 0; l < kWarpSize; ++l) {
                        require(lanes[l].phase == Phase::shuffle && lanes[l].key == off, "divergent warp shuffle");
                        lanes[l].recv = lanes[l ^ off].sent;
                        lanes[l].phase = Phase::ready;
                    }
                    warp_ran = true;
                    continue;
                }
                if (!stepped) break;
            }
            if (warp_ran) progressed = true;
        }
        if (progressed) continue;
        bool all_done = true;
        for (const auto& l : cta->lanes) {
            if (l.phase != Phase::done) { all_done = false; break; }
        }
        if (all_done) return cta->barrier_count;
        const int key = cta->lanes[0].key;
        for (auto& l : cta->lanes) {
            require(l.phase == Phase::barrier && l.key == key, "DIVERGENT_BARRIER");
            l.phase = Phase::ready;
        }
        ++cta->epoch;
        ++cta->barrier_count;
    }
}

template <typename T>
struct GuardedBuf {
    void* base = nullptr;
    size_t map_bytes = 0;
    size_t data_pages = 0;
    T* ptr = nullptr;
    size_t count = 0;

    GuardedBuf() = default;
    GuardedBuf(size_t n, bool tail_guard) { alloc(n, tail_guard); }
    ~GuardedBuf() { release(); }
    GuardedBuf(const GuardedBuf&) = delete;
    GuardedBuf& operator=(const GuardedBuf&) = delete;

    void release() {
        if (base) { munmap(base, map_bytes); base = nullptr; ptr = nullptr; map_bytes = 0; }
    }
    void alloc(size_t n, bool tail_guard) {
        release();
        count = n;
        const size_t pg = size_t(sysconf(_SC_PAGESIZE));
        const size_t data_bytes = std::max<size_t>(sizeof(T), n * sizeof(T));
        data_pages = std::max(pg, ((data_bytes + pg - 1) / pg) * pg);
        map_bytes = data_pages + (tail_guard ? pg : 0u);
        base = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        require(base != MAP_FAILED, "mmap failed");
        if (tail_guard) {
            void* guard_page = static_cast<uint8_t*>(base) + data_pages;
            require(mprotect(guard_page, pg, PROT_NONE) == 0, "mprotect PROT_NONE tail failed");
            ptr = reinterpret_cast<T*>(static_cast<uint8_t*>(guard_page) - n * sizeof(T));
        } else {
            ptr = static_cast<T*>(base);
        }
    }
    void lock_readonly() { require(mprotect(base, data_pages, PROT_READ) == 0, "mprotect PROT_READ failed"); }
    void lock_none() { require(mprotect(base, data_pages, PROT_NONE) == 0, "mprotect PROT_NONE failed"); }
    void unlock_rw() { require(mprotect(base, data_pages, PROT_READ | PROT_WRITE) == 0, "mprotect RW failed"); }
};

@DEVICE@
'''


def instrument_generic_shared_decls(kernel_src: str) -> str:
    """Generically rewrite ANY `__shared__` declarations (1D, 2D, scalar, union) into ByteArena trackers."""
    s = re.sub(r"(?m)^\s*#pragma\s+unroll[^\n]*\n", "", kernel_src)
    slot_id = 0
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        m = re.search(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+", s[i:])
        if not m:
            out.append(s[i:])
            break
        out.append(s[i:i + m.start()])
        j = i + m.end()
        brace = 0
        end_semi = -1
        while j < n:
            if s[j] == "{":
                brace += 1
            elif s[j] == "}":
                brace -= 1
            elif s[j] == ";" and brace == 0:
                end_semi = j
                break
            j += 1
        assert end_semi > 0, "Unclosed __shared__ declaration"
        decl = s[i + m.end():end_semi].strip()
        i = end_semi + 1

        # Case 1: union { ... } uname;
        m_u = re.match(r"^union\s*\{(.*)\}\s*(\w+)$", decl, flags=re.DOTALL)
        if m_u:
            body_u, uname = m_u.group(1), m_u.group(2)
            members = [x.strip() for x in body_u.split(";") if x.strip()]
            sizes = []
            fields = []
            inits = []
            for mem in members:
                mem = re.sub(r"^alignas\s*\([^)]*\)\s*", "", mem)
                m2 = re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)\s*\[\s*([^\]]+)\s*\]\s*\[\s*([^\]]+)\s*\]$", mem)
                m1 = re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)\s*\[\s*([^\]]+)\s*\]$", mem)
                if m2:
                    ty, fn, d1, d2 = m2.group(1).strip(), m2.group(2), m2.group(3), m2.group(4)
                    sizes.append(f"int(sizeof({ty}) * ({d1}) * ({d2}))")
                    fields.append(f"TrackedSmem2D<{ty}, ({d1}), ({d2})> {fn};")
                    inits.append(f"{fn}(a)")
                elif m1:
                    ty, fn, d1 = m1.group(1).strip(), m1.group(2), m1.group(3)
                    sizes.append(f"int(sizeof({ty}) * ({d1}))")
                    fields.append(f"TrackedSmem1D<{ty}, ({d1})> {fn};")
                    inits.append(f"{fn}(a)")
                else:
                    raise AssertionError(f"Unsupported __shared__ union member: {mem!r}")
            max_sz = sizes[0]
            for sz in sizes[1:]:
                max_sz = f"std::max({max_sz}, {sz})"
            sname = f"_TrackedUnion_{slot_id}"
            out.append(
                f"struct {sname} {{ {' '.join(fields)} explicit {sname}(ByteArena* a) : {', '.join(inits)} {{}} }} "
                f"{uname}(cta->slot({slot_id}, \"{uname}\", {max_sz}));"
            )
            slot_id += 1
            continue

        # Case 2: 2D array `T name[M][N]`
        m2 = re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)\s*\[\s*([^\]]+)\s*\]\s*\[\s*([^\]]+)\s*\]$", decl)
        if m2:
            ty, vname, d1, d2 = m2.group(1).strip(), m2.group(2), m2.group(3), m2.group(4)
            out.append(
                f'TrackedSmem2D<{ty}, ({d1}), ({d2})> {vname}(cta->slot({slot_id}, "{vname}", int(sizeof({ty}) * ({d1}) * ({d2}))));'
            )
            slot_id += 1
            continue

        # Case 3: 1D array `T name[N]`
        m1 = re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)\s*\[\s*([^\]]+)\s*\]$", decl)
        if m1:
            ty, vname, d1 = m1.group(1).strip(), m1.group(2), m1.group(3)
            out.append(
                f'TrackedSmem1D<{ty}, ({d1})> {vname}(cta->slot({slot_id}, "{vname}", int(sizeof({ty}) * ({d1}))));'
            )
            slot_id += 1
            continue

        # Case 4: scalar `T name`
        ms = re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)$", decl)
        if ms:
            ty, vname = ms.group(1).strip(), ms.group(2)
            out.append(
                f'TrackedSmemScalar<{ty}> {vname}(cta->slot({slot_id}, "{vname}", int(sizeof({ty}))));'
            )
            slot_id += 1
            continue

        raise AssertionError(f"Unsupported __shared__ declaration: {decl!r}")
    return "".join(out)


def build_inplace_pipeline_cta_cpp(repack_src: str) -> str:
    """Build live 256-fiber Guarded-SMEM + MMU 0-ULP witness for 4-launch inplace_r_in_prep."""
    rp_pp = strip_comments(preprocess_view(repack_src, HOST_FALLBACK_MACROS))
    helper_names = [
        "imma_block_max_256_shfl",
        "imma_block_sum_u_256_shfl",
        "imma_tree32_max_f",
        "imma_tree32_sum_f",
        "imma_tree32_sum_u",
        "imma_block_max_256_smem",
        "imma_block_sum_u_256_smem",
        "imma_reduce4_u32_smem",
        "imma_reduce4_u32_pair_smem",
        "pack4_u8_from_f4",
        "imma_apply_smooth_f4",
    ]
    parts = [extract_definition(rp_pp, h) for h in helper_names]
    parts.append(extract_definition(rp_pp, PREP_KERNEL))
    parts.append(extract_definition(rp_pp, LO_KERNEL))
    parts.append(extract_definition(rp_pp, UP_128_KERNEL))
    blob = "\n".join(parts)

    # Template pointer helpers so ByteArena BPtr/TrackedSmem1D pass cleanly without losing tracking
    for sig, repl in (
        (r"__device__\s+__forceinline__\s+float\s+imma_block_max_256_shfl\s*\(\s*float\s+v\s*,\s*float\*\s*sw\s*\)",
         "template <typename Ptr>\n__device__ __forceinline__ float imma_block_max_256_shfl(float v, Ptr sw)"),
        (r"__device__\s+__forceinline__\s+uint32_t\s+imma_block_sum_u_256_shfl\s*\(\s*uint32_t\s+v\s*,\s*uint32_t\*\s*sw\s*\)",
         "template <typename Ptr>\n__device__ __forceinline__ uint32_t imma_block_sum_u_256_shfl(uint32_t v, Ptr sw)"),
        (r"__device__\s+__forceinline__\s+float\s+imma_tree32_max_f\s*\(\s*const\s+float\*\s*p\s*\)",
         "template <typename Ptr>\n__device__ __forceinline__ float imma_tree32_max_f(Ptr p)"),
        (r"__device__\s+__forceinline__\s+float\s+imma_tree32_sum_f\s*\(\s*const\s+float\*\s*p\s*\)",
         "template <typename Ptr>\n__device__ __forceinline__ float imma_tree32_sum_f(Ptr p)"),
        (r"__device__\s+__forceinline__\s+uint32_t\s+imma_tree32_sum_u\s*\(\s*const\s+uint32_t\*\s*p\s*\)",
         "template <typename Ptr>\n__device__ __forceinline__ uint32_t imma_tree32_sum_u(Ptr p)"),
        (r"__device__\s+__forceinline__\s+float\s+imma_block_max_256_smem\s*\(\s*float\s+v\s*,\s*float\*\s*s256\s*,\s*float\*\s*sw8\s*\)",
         "template <typename P1, typename P2>\n__device__ __forceinline__ float imma_block_max_256_smem(float v, P1 s256, P2 sw8)"),
        (r"__device__\s+__forceinline__\s+uint32_t\s+imma_block_sum_u_256_smem\s*\(\s*uint32_t\s+v\s*,\s*uint32_t\*\s*s256\s*,\s*uint32_t\*\s*sw8\s*\)",
         "template <typename P1, typename P2>\n__device__ __forceinline__ uint32_t imma_block_sum_u_256_smem(uint32_t v, P1 s256, P2 sw8)"),
        (r"__device__\s+__forceinline__\s+void\s+imma_reduce4_u32_smem\s*\(\s*unsigned\s+int&\s*v\s*,\s*uint32_t\*\s*s256\s*\)",
         "template <typename Ptr>\n__device__ __forceinline__ void imma_reduce4_u32_smem(unsigned int& v, Ptr s256)"),
        (r"__device__\s+__forceinline__\s+void\s+imma_reduce4_u32_pair_smem\s*\(\s*unsigned\s+int&\s*a\s*,\s*unsigned\s+int&\s*b\s*,\s*uint32_t\*\s*s512\s*\)",
         "template <typename Ptr>\n__device__ __forceinline__ void imma_reduce4_u32_pair_smem(unsigned int& a, unsigned int& b, Ptr s512)"),
    ):
        blob = re.sub(sig, repl, blob)
    blob = blob.replace("const uint32_t* xp, unsigned int& a", "auto xp, unsigned int& a")
    blob = blob.replace("const float* m4 = &buf.s_mix[", "auto m4 = &buf.s_mix[")
    blob = re.sub(
        r"reinterpret_cast<const uint32_t\*>\(s_red\.b\)\[tid >> 2\]",
        "(uint32_t(uint8_t(s_red.b[tid])) | (uint32_t(uint8_t(s_red.b[tid + 1])) << 8) | "
        "(uint32_t(uint8_t(s_red.b[tid + 2])) << 16) | (uint32_t(uint8_t(s_red.b[tid + 3])) << 24))",
        blob,
    )
    dev_code = instrument_generic_shared_decls(blob)

    driver = r'''
struct PipeRow {
    const char* name;
    int R;
    int rows;
    int hc_lr;
    bool u4_up;
    int mode; // 0=READ_ONLY, 1=WRITE_PREV, 2=DO_MOE
    bool alias_inj_test;
    int b16;
};

static uint32_t h32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;
}
static float df(uint32_t s, float amp) { return float(int(h32(s) % 2001u) - 1000) * (amp * 0.001f); }

static bool eq_f(const float* a, const float* b, size_t n, std::string& err, const char* tag) {
    for (size_t i = 0; i < n; ++i) {
        if (__float_as_uint(a[i]) != __float_as_uint(b[i])) {
            std::ostringstream os;
            os << tag << " mismatch[" << i << "]: ref=" << a[i] << " got=" << b[i];
            err = os.str();
            return false;
        }
    }
    return true;
}

template <int R, bool U4, bool UPD>
static void run_up128(const uint32_t* lu, const float* lsc, const uint32_t* lsu,
                      const uint4* wu, const float* wsc, const uint32_t* wsu,
                      const float* xn, float* om, float* r_io,
                      const float* ao, const float* inj, int hc_lr, int rows, int b16) {
    execute_cta(dim3(unsigned(b16), 1, 1), [&]() {
        imma_gr_up_gate_mean_128cta_rN_kernel<R, U4, UPD>(
            lu, lsc, lsu, wu, wsc, wsu, xn, om, r_io, ao, inj, hc_lr, rows);
    });
}

static bool test_pipe_row(const PipeRow& c, std::string& err) {
    constexpr int W = 2048, HC = 4, N_PAD = 320, n_used = 8;
    const float eps = 1e-5f;
    std::vector<float> r_init(size_t(c.rows) * HC * W), block_out(size_t(c.rows) * W),
        fo(size_t(c.rows) * W), sg(c.rows), d_exp(size_t(c.rows) * n_used * W),
        w_moe(size_t(c.rows) * n_used), prev_inj_init(size_t(c.rows) * HC), w_norm(HC * W);
    for (size_t i = 0; i < r_init.size(); ++i) r_init[i] = df(uint32_t(i + 13), 1.5f);
    for (size_t i = 0; i < block_out.size(); ++i) block_out[i] = df(uint32_t(i + 71), 1.2f);
    for (size_t i = 0; i < fo.size(); ++i) fo[i] = df(uint32_t(i + 131), 0.9f);
    for (size_t i = 0; i < sg.size(); ++i) sg[i] = df(uint32_t(i + 5), 2.0f);
    for (size_t i = 0; i < d_exp.size(); ++i) d_exp[i] = df(uint32_t(i + 509), 0.7f);
    for (size_t i = 0; i < w_moe.size(); ++i) w_moe[i] = df(uint32_t(i + 17), 1.1f);
    for (size_t i = 0; i < prev_inj_init.size(); ++i) prev_inj_init[i] = df(uint32_t(i + 97), 2.5f);
    for (size_t i = 0; i < w_norm.size(); ++i) w_norm[i] = 0.8f + df(uint32_t(i + 333), 0.4f);

    GuardedBuf<float> r_ref(r_init.size(), false), r_tst(r_init.size(), false);
    std::memcpy(r_ref.ptr, r_init.data(), r_init.size() * sizeof(float));
    std::memcpy(r_tst.ptr, r_init.data(), r_init.size() * sizeof(float));
    if (c.mode == 0) r_tst.lock_readonly(); // Hardware MMU guard: READ_ONLY MUST NOT write r_io!

    // For alias_inj_test: shared inj_buf written by finish_lo, then locked PROT_NONE before up_128cta<UPDATE_R=false>!
    GuardedBuf<float> inj_shared(size_t(c.rows) * HC, false);
    std::memcpy(inj_shared.ptr, prev_inj_init.data(), prev_inj_init.size() * sizeof(float));
    std::vector<float> out_inj_ref(size_t(c.rows) * HC, -55.0f);

    std::vector<float> comb_ref(size_t(c.rows) * W, -999.0f);
    std::vector<float> xn_ref(size_t(c.rows) * HC * W), xn_tst(size_t(c.rows) * HC * W);
    std::vector<uint32_t> su32_ref(32 * 512), su32_tst(32 * 512);
    std::vector<float> ssc_ref(32), ssc_tst(32);
    std::vector<uint32_t> ssu_ref(32), ssu_tst(32);

    // Stage 1: Prep (Ref: WRITE_R_INPLACE=false vs Test: WRITE_R_INPLACE=(mode!=0), comb_out=nullptr)
    for (int r = 0; r < c.rows; ++r) {
        for (int ks = 0; ks < HC; ++ks) {
            execute_cta(dim3(unsigned(ks), unsigned(r), 1), [&]() {
                if (c.mode == 2) imma_gr_prep_norm_quant_kernel<true, false, false>(
                    r_ref.ptr, nullptr, fo.data(), sg.data(), d_exp.data(), w_moe.data(),
                    prev_inj_init.data(), w_norm.data(), nullptr, xn_ref.data(), comb_ref.data(),
                    su32_ref.data(), ssc_ref.data(), ssu_ref.data(), n_used, eps);
                else if (c.mode == 1) imma_gr_prep_norm_quant_kernel<false, true, false>(
                    r_ref.ptr, block_out.data(), nullptr, nullptr, nullptr, nullptr,
                    prev_inj_init.data(), w_norm.data(), nullptr, xn_ref.data(), nullptr,
                    su32_ref.data(), ssc_ref.data(), ssu_ref.data(), 0, eps);
                else imma_gr_prep_norm_quant_kernel<false, false, false>(
                    r_ref.ptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, w_norm.data(), nullptr, xn_ref.data(), nullptr,
                    su32_ref.data(), ssc_ref.data(), ssu_ref.data(), 0, eps);
            });
            execute_cta(dim3(unsigned(ks), unsigned(r), 1), [&]() {
                if (c.mode == 2) imma_gr_prep_norm_quant_kernel<true, false, true>(
                    r_tst.ptr, nullptr, fo.data(), sg.data(), d_exp.data(), w_moe.data(),
                    inj_shared.ptr, w_norm.data(), nullptr, xn_tst.data(), nullptr,
                    su32_tst.data(), ssc_tst.data(), ssu_tst.data(), n_used, eps);
                else if (c.mode == 1) imma_gr_prep_norm_quant_kernel<false, true, true>(
                    r_tst.ptr, block_out.data(), nullptr, nullptr, nullptr, nullptr,
                    inj_shared.ptr, w_norm.data(), nullptr, xn_tst.data(), nullptr,
                    su32_tst.data(), ssc_tst.data(), ssu_tst.data(), 0, eps);
                else imma_gr_prep_norm_quant_kernel<false, false, false>(
                    r_tst.ptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, w_norm.data(), nullptr, xn_tst.data(), nullptr,
                    su32_tst.data(), ssc_tst.data(), ssu_tst.data(), 0, eps);
            });
        }
    }
    if (!eq_f(xn_ref.data(), xn_tst.data(), xn_ref.size(), err, "prep.gr_xn")) return false;

    // Stage 3: finish_lo_quant (overwrites inj_shared when alias_inj_test == true!)
    std::vector<float> partials(size_t(c.rows) * HC * N_PAD, 0.0f);
    for (size_t i = 0; i < partials.size(); ++i) partials[i] = df(uint32_t(i + 777), 1.9f);
    std::vector<float> wd_sc(size_t(c.hc_lr + 4), 0.35f);
    std::vector<float> gr_lo_ref(size_t(c.rows) * c.hc_lr), gr_lo_tst(size_t(c.rows) * c.hc_lr);
    std::vector<uint32_t> lo_u32_r(size_t(c.rows) * 64u), lo_u32_t(size_t(c.rows) * 64u);
    std::vector<float> lo_sc_r(c.rows), lo_sc_t(c.rows);
    std::vector<uint32_t> lo_su_r(c.rows), lo_su_t(c.rows);

    for (int r = 0; r < c.rows; ++r) {
        execute_cta(dim3(unsigned(r), 1, 1), [&]() {
            imma_gr_finish_lo_quant_kernel(partials.data(), wd_sc.data(), 0.5f, N_PAD,
                gr_lo_ref.data(), out_inj_ref.data(), true, lo_u32_r.data(), lo_sc_r.data(), lo_su_r.data(), 0.75f, c.hc_lr);
        });
        execute_cta(dim3(unsigned(r), 1, 1), [&]() {
            imma_gr_finish_lo_quant_kernel(partials.data(), wd_sc.data(), 0.5f, N_PAD,
                gr_lo_tst.data(), inj_shared.ptr, true, lo_u32_t.data(), lo_sc_t.data(), lo_su_t.data(), 0.75f, c.hc_lr);
        });
    }
    if (!eq_f(out_inj_ref.data(), inj_shared.ptr, out_inj_ref.size(), err, "finish_lo.out_inj")) return false;
    // Lock inj_shared PROT_NONE before Stage 4! Stage 4 (UPDATE_R=false) MUST NOT touch prev_inj!
    if (c.alias_inj_test) inj_shared.lock_none();

    const int ktiles = c.u4_up ? (c.hc_lr >> 7) : (c.hc_lr >> 6);
    std::vector<uint4> wu(128u * size_t(ktiles) * 256u);
    for (size_t i = 0; i < wu.size(); ++i) wu[i] = {h32(uint32_t(i*4+1)), h32(uint32_t(i*4+2)), h32(uint32_t(i*4+3)), h32(uint32_t(i*4+4))};
    std::vector<float> wu_sc(HC * W, 0.02f);
    std::vector<uint32_t> wu_su(HC * W, uint32_t(c.hc_lr) * (c.u4_up ? 7u : 128u));
    std::vector<float> om_ref(size_t(c.rows) * W, -1.0f), om_tst(size_t(c.rows) * W, -2.0f);

    const float* ao_ref = (c.mode == 2) ? comb_ref.data() : ((c.mode == 1) ? block_out.data() : nullptr);
    const float* inj_ref = (c.mode != 0) ? prev_inj_init.data() : nullptr;

    auto dispatch = [&](bool is_ref) {
        const bool upd = is_ref ? (c.mode != 0) : false;
        const uint32_t* lu = is_ref ? lo_u32_r.data() : lo_u32_t.data();
        const float* lsc = is_ref ? lo_sc_r.data() : lo_sc_t.data();
        const uint32_t* lsu = is_ref ? lo_su_r.data() : lo_su_t.data();
        const float* xn = is_ref ? xn_ref.data() : xn_tst.data();
        float* om = is_ref ? om_ref.data() : om_tst.data();
        float* rio = is_ref ? r_ref.ptr : r_tst.ptr;
        const float* ao = is_ref ? ao_ref : nullptr;
        const float* inj = is_ref ? inj_ref : nullptr;
        if (c.R == 2 && c.u4_up && upd) run_up128<2, true, true>(lu, lsc, lsu, wu.data(), wu_sc.data(), wu_su.data(), xn, om, rio, ao, inj, c.hc_lr, c.rows, c.b16);
        else if (c.R == 2 && c.u4_up && !upd) run_up128<2, true, false>(lu, lsc, lsu, wu.data(), wu_sc.data(), wu_su.data(), xn, om, rio, ao, inj, c.hc_lr, c.rows, c.b16);
        else if (c.R == 2 && !c.u4_up && upd) run_up128<2, false, true>(lu, lsc, lsu, wu.data(), wu_sc.data(), wu_su.data(), xn, om, rio, ao, inj, c.hc_lr, c.rows, c.b16);
        else if (c.R == 2 && !c.u4_up && !upd) run_up128<2, false, false>(lu, lsc, lsu, wu.data(), wu_sc.data(), wu_su.data(), xn, om, rio, ao, inj, c.hc_lr, c.rows, c.b16);
        else if (c.R == 4 && c.u4_up && upd) run_up128<4, true, true>(lu, lsc, lsu, wu.data(), wu_sc.data(), wu_su.data(), xn, om, rio, ao, inj, c.hc_lr, c.rows, c.b16);
        else if (c.R == 4 && c.u4_up && !upd) run_up128<4, true, false>(lu, lsc, lsu, wu.data(), wu_sc.data(), wu_su.data(), xn, om, rio, ao, inj, c.hc_lr, c.rows, c.b16);
        else if (c.R == 4 && !c.u4_up && upd) run_up128<4, false, true>(lu, lsc, lsu, wu.data(), wu_sc.data(), wu_su.data(), xn, om, rio, ao, inj, c.hc_lr, c.rows, c.b16);
        else if (c.R == 4 && !c.u4_up && !upd) run_up128<4, false, false>(lu, lsc, lsu, wu.data(), wu_sc.data(), wu_su.data(), xn, om, rio, ao, inj, c.hc_lr, c.rows, c.b16);
        else if (c.R == 8 && c.u4_up && upd) run_up128<8, true, true>(lu, lsc, lsu, wu.data(), wu_sc.data(), wu_su.data(), xn, om, rio, ao, inj, c.hc_lr, c.rows, c.b16);
        else if (c.R == 8 && c.u4_up && !upd) run_up128<8, true, false>(lu, lsc, lsu, wu.data(), wu_sc.data(), wu_su.data(), xn, om, rio, ao, inj, c.hc_lr, c.rows, c.b16);
        else if (c.R == 8 && !c.u4_up && upd) run_up128<8, false, true>(lu, lsc, lsu, wu.data(), wu_sc.data(), wu_su.data(), xn, om, rio, ao, inj, c.hc_lr, c.rows, c.b16);
        else run_up128<8, false, false>(lu, lsc, lsu, wu.data(), wu_sc.data(), wu_su.data(), xn, om, rio, ao, inj, c.hc_lr, c.rows, c.b16);
    };
    dispatch(true);
    dispatch(false);

    for (int r = 0; r < c.rows; ++r) {
        const size_t off = size_t(r) * W + size_t(c.b16) * 16u;
        if (!eq_f(&om_ref[off], &om_tst[off], 16u, err, "up128.out_mixed")) return false;
        for (int s = 0; s < HC; ++s) {
            const size_t roff = (size_t(r) * HC + size_t(s)) * W + size_t(c.b16) * 16u;
            if (!eq_f(&r_ref.ptr[roff], &r_tst.ptr[roff], 16u, err, "up128.r_io")) return false;
        }
    }

    // Negative self-check: if alias_inj_test had mistakenly run UPDATE_R=true with overwritten inj_shared, r_io diverges!
    if (c.alias_inj_test && c.mode != 0) {
        inj_shared.unlock_rw();
        std::vector<float> r_bad(r_init.begin(), r_init.end());
        std::vector<float> om_bad(size_t(c.rows) * W, 0.0f);
        if (c.R == 4 && !c.u4_up) {
            run_up128<4, false, true>(lo_u32_t.data(), lo_sc_t.data(), lo_su_t.data(),
                wu.data(), wu_sc.data(), wu_su.data(), xn_tst.data(), om_bad.data(), r_bad.data(),
                ao_ref, inj_shared.ptr, c.hc_lr, c.rows, c.b16);
            std::string tmp_err;
            const size_t roff = (size_t(0) * HC + 0u) * W + size_t(c.b16) * 16u;
            if (eq_f(&r_ref.ptr[roff], &r_bad[roff], 16u, tmp_err, "selfcheck")) {
                err = "ORACLE_WEAK: aliased deferred UPDATE_R=true unexpectedly matched r_ref";
                return false;
            }
        }
    }
    return true;
}

static constexpr PipeRow kPipeRows[] = {
    {"p01_r2_rows1_moe_u8_alias",      2, 1, 256, false, 2, true,  0},
    {"p02_r2_rows2_prev_u4_alias",     2, 2, 128, true,  1, true,  1},
    {"p03_r4_rows3_readonly_mmu",      4, 3, 256, false, 0, false, 63},
    {"p04_r4_rows4_moe_u8_alias",      4, 4, 256, false, 2, true,  0},
    {"p05_r8_rows8_prev_u4_alias",     8, 8, 128, true,  1, true,  127},
    {"p06_r8_rows5_readonly_mmu",      8, 5, 128, true,  0, false, 127},
};

int main() {
    auto rt = std::make_unique<CtaRuntime>();
    cta = rt.get();
    for (const auto& row : kPipeRows) {
        std::string err;
        try {
            if (!test_pipe_row(row, err)) {
                std::fprintf(stderr, "PIPE_FAIL %s: %s\n", row.name, err.c_str());
                return 1;
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "PIPE_EXC %s: %s\n", row.name, ex.what());
            return 1;
        }
    }
    std::printf("INPLACE_PIPELINE_0ULP_MMU_PASS\n");
    return 0;
}
'''
    return FIBER_GUARDED_SMEM_CPP.replace("@DEVICE@", dev_code) + driver


def build_route_256t_oracle_cpp(u4_src: str, no_shfl_hdr_src: Optional[str] = None) -> str:
    """Compile real `imma_u4_route_top8_batch_kernel` (+ transitive helpers) inside 256-fiber Guarded-SMEM."""
    u4_host = strip_comments(preprocess_view(u4_src, HOST_FALLBACK_MACROS))
    kdef = extract_definition(u4_host, ROUTE_KERNEL)
    u4_funcs = index_local_functions(u4_host)
    hdr_funcs = (
        index_local_functions(strip_comments(preprocess_view(no_shfl_hdr_src, HOST_FALLBACK_MACROS)))
        if no_shfl_hdr_src else {}
    )
    callees = collect_transitive_callees(ROUTE_KERNEL, kdef, u4_funcs, hdr_funcs)
    # Include u4_route_float_to_sortable_u32 + all transitive local helpers (skipping std/herd::musa_math)
    helper_chunks: List[str] = []
    seen_h: Set[str] = set()
    sort_def = extract_definition(u4_host, "u4_route_float_to_sortable_u32", required=False)
    if sort_def:
        helper_chunks.append(sort_def)
        seen_h.add("u4_route_float_to_sortable_u32")
    for cname, cbody in reversed(callees):
        if cname in seen_h or cname in hdr_funcs:
            continue
        seen_h.add(cname)
        helper_chunks.append(cbody)

    # Generically template single-pointer params in local helpers so BPtr/TrackedSmem1D works seamlessly
    inst_helpers = "\n".join(helper_chunks)
    inst_kernel = instrument_generic_shared_decls(kdef)

    # Also keep optional herd_musa_no_shfl.cuh include if referenced
    hdr_inc = '#include "herd_musa_no_shfl.cuh"\n' if "herd::musa_reduce" in kdef else ""
    dev_code = hdr_inc + inst_helpers + "\n" + inst_kernel

    driver = r'''
// Exact reference oracle matching original Wave L5 contract (bit-identical tie-break & softmax).
static uint32_t ref_sortable_u32(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static void ref_route_top8_row(const float* lg, int n_expert, int32_t* out_ids, float* out_wts) {
    std::array<uint64_t, 256> keys{};
    std::array<float, 256> vals{};
    for (int i = 0; i < 256; ++i) {
        if (i < n_expert) {
            vals[i] = lg[i];
            keys[i] = (uint64_t(ref_sortable_u32(vals[i])) << 32) | uint32_t(255 - i);
        } else {
            vals[i] = -3.4e38f;
            keys[i] = 0ULL;
        }
    }
    int32_t ti[8]{};
    float tv[8]{};
    for (int j = 0; j < 8; ++j) {
        uint64_t best = keys[0];
        for (int i = 1; i < 256; ++i) {
            if (keys[i] > best) best = keys[i];
        }
        const int wid = 255 - int(best & 0xFFu);
        ti[j] = wid;
        tv[j] = vals[wid];
        keys[wid] = 0ULL;
    }
    float se[8]{};
    for (int j = 0; j < 8; ++j) se[j] = herd::musa_math::expf_fast(tv[j] - tv[0]);
    const float sum = ((se[0] + se[1]) + (se[2] + se[3])) + ((se[4] + se[5]) + (se[6] + se[7]));
    const float denom = fmaxf(sum, 6.103515625e-5f);
    for (int j = 0; j < 8; ++j) {
        out_ids[j] = ti[j];
        out_wts[j] = se[j] / denom;
    }
}

static bool float_bit_eq(float a, float b) {
    return __float_as_uint(a) == __float_as_uint(b);
}

static uint32_t h32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;
}

enum class DistKind {
    AllEqualPos,
    AllEqualNegZero,
    NegZeroVsPosZero,
    MixedZeroInterleaved,
    AllNegInf,
    ExtremeNeg1e30Equal,
    ExtremeNegGapUnderflow,
    PosInfAndFloor,
    ClusterBlock32_39,
    ClusterBlock0_7Asc,
    ClusterBlock248_255Tail,
    Cluster32ElemScattered,
    TwoClusters4Plus4Tie,
    NanPosNegPoison,
    AllNegFltMaxSmallN,
    RandomMixed,
};

static void fill_row(std::vector<float>& row, int n_expert, DistKind kind, uint32_t seed) {
    row.assign(size_t(n_expert), -10.0f);
    const float pos_qnan = __uint_as_float(0x7fc00000u);
    const float neg_qnan = __uint_as_float(0xffc00000u);
    const float neg_zero = __uint_as_float(0x80000000u);
    const float pos_zero = 0.0f;
    switch (kind) {
        case DistKind::AllEqualPos:
            std::fill(row.begin(), row.end(), 1.25f);
            break;
        case DistKind::AllEqualNegZero:
            std::fill(row.begin(), row.end(), neg_zero);
            break;
        case DistKind::NegZeroVsPosZero:
            std::fill(row.begin(), row.end(), -1.0f);
            for (int i = 0; i < 16 && i < n_expert; ++i) row[i] = neg_zero;
            for (int i = n_expert - 8; i < n_expert; ++i) if (i >= 0) row[i] = pos_zero;
            break;
        case DistKind::MixedZeroInterleaved:
            std::fill(row.begin(), row.end(), -2.0f);
            for (int i = 0; i < 16 && i < n_expert; ++i) row[i] = (i & 1) ? pos_zero : neg_zero;
            break;
        case DistKind::AllNegInf:
            std::fill(row.begin(), row.end(), -INFINITY);
            break;
        case DistKind::ExtremeNeg1e30Equal:
            std::fill(row.begin(), row.end(), -1e30f);
            break;
        case DistKind::ExtremeNegGapUnderflow:
            std::fill(row.begin(), row.end(), -1e30f);
            row[17 % n_expert] = -1e20f;
            row[199 % n_expert] = -1e25f;
            break;
        case DistKind::PosInfAndFloor:
            std::fill(row.begin(), row.end(), -1000.0f);
            row[3] = INFINITY;
            row[100 % n_expert] = 1.0f;
            break;
        case DistKind::ClusterBlock32_39:
            for (int i = 0; i < n_expert; ++i) row[i] = -5.0f + float(i % 7) * 0.1f;
            for (int k = 0; k < 8; ++k) row[32 + k] = 10.8f - float(k) * 0.1f;
            break;
        case DistKind::ClusterBlock0_7Asc:
            for (int i = 0; i < n_expert; ++i) row[i] = -3.0f;
            for (int k = 0; k < 8; ++k) row[k] = 5.0f + float(k) * 0.25f;
            break;
        case DistKind::ClusterBlock248_255Tail:
            for (int i = 0; i < n_expert; ++i) row[i] = -1.0f + float(i) * 0.001f;
            for (int k = 0; k < 8; ++k) row[n_expert - 8 + k] = 20.0f + float((k * 3) & 7);
            break;
        case DistKind::Cluster32ElemScattered:
            for (int i = 0; i < n_expert; ++i) row[i] = -4.0f + float(i & 15) * 0.05f;
            for (int k = 0; k < 8; ++k) row[96 + k * 4 + 1] = 15.0f + float(7 - k) * 0.3f;
            break;
        case DistKind::TwoClusters4Plus4Tie:
            for (int i = 0; i < n_expert; ++i) row[i] = -2.0f;
            for (int k = 0; k < 4; ++k) {
                row[16 + k] = 9.0f - float(k) * 0.5f;
                row[144 + k] = 9.0f - float(k) * 0.5f;
            }
            // Equal 9th/10th border challengers in different blocks
            row[80] = 7.5f;
            row[200] = 7.5f;
            break;
        case DistKind::NanPosNegPoison:
            for (int i = 0; i < n_expert; ++i) row[i] = float(int(h32(seed + uint32_t(i)) % 401u) - 200) * 0.05f;
            row[5 % n_expert] = pos_qnan;
            row[42 % n_expert] = neg_qnan;
            row[130 % n_expert] = pos_qnan;
            break;
        case DistKind::AllNegFltMaxSmallN:
            std::fill(row.begin(), row.end(), -std::numeric_limits<float>::max());
            break;
        case DistKind::RandomMixed:
            for (int i = 0; i < n_expert; ++i) {
                row[i] = float(int(h32(seed + uint32_t(i) * 131u) % 20001u) - 10000) * 0.002f;
            }
            break;
    }
}

struct RouteCase {
    const char* name;
    int rows;
    int n_expert;
    DistKind kinds[8];
};

static constexpr RouteCase kRouteCases[] = {
    {"r01_all_equal_pos_256",          1, 256, {DistKind::AllEqualPos}},
    {"r02_all_equal_neg_zero_256",     1, 256, {DistKind::AllEqualNegZero}},
    {"r03_neg_zero_vs_pos_zero_256",   1, 256, {DistKind::NegZeroVsPosZero}},
    {"r04_mixed_zero_interleaved_256", 1, 256, {DistKind::MixedZeroInterleaved}},
    {"r05_all_neg_inf_256",            1, 256, {DistKind::AllNegInf}},
    {"r06_extreme_neg_1e30_eq_256",    1, 256, {DistKind::ExtremeNeg1e30Equal}},
    {"r07_extreme_neg_gap_256",        1, 256, {DistKind::ExtremeNegGapUnderflow}},
    {"r08_pos_inf_and_floor_256",      1, 256, {DistKind::PosInfAndFloor}},
    {"r09_cluster_block_32_39",        1, 256, {DistKind::ClusterBlock32_39}},
    {"r10_cluster_block_0_7_asc",      1, 256, {DistKind::ClusterBlock0_7Asc}},
    {"r11_cluster_block_248_255_tail", 1, 256, {DistKind::ClusterBlock248_255Tail}},
    {"r12_cluster_32elem_scattered",   1, 256, {DistKind::Cluster32ElemScattered}},
    {"r13_two_clusters_4p4_tie",       1, 256, {DistKind::TwoClusters4Plus4Tie}},
    {"r14_nan_pos_neg_poison",         1, 256, {DistKind::NanPosNegPoison}},
    {"r15_n_expert_8_neg_fltmax",      1,   8, {DistKind::AllNegFltMaxSmallN}},
    {"r16_n_expert_16_neg_pos_zero",   2,  16, {DistKind::NegZeroVsPosZero, DistKind::RandomMixed}},
    {"r17_n_expert_64_cluster_32_39",  3,  64, {DistKind::ClusterBlock32_39, DistKind::AllEqualPos, DistKind::RandomMixed}},
    {"r18_n_expert_128_rows4_mixed",   4, 128, {DistKind::ClusterBlock0_7Asc, DistKind::NegZeroVsPosZero, DistKind::NanPosNegPoison, DistKind::RandomMixed}},
    {"r19_n_expert_255_tail_guard",    2, 255, {DistKind::ClusterBlock248_255Tail, DistKind::RandomMixed}},
    {"r20_rows8_independence_256",     8, 256, {
        DistKind::ClusterBlock32_39, DistKind::NegZeroVsPosZero, DistKind::AllEqualPos,
        DistKind::ExtremeNeg1e30Equal, DistKind::Cluster32ElemScattered, DistKind::TwoClusters4Plus4Tie,
        DistKind::NanPosNegPoison, DistKind::RandomMixed}},
};

// Built-in adversarial fault-injection self-tests proving our Guarded-SMEM & 0-ULP Oracle has sharp teeth!
static void self_test_oracle_teeth() {
    // Fault 1a: Missing RAW barrier -> MUST throw SMEM_RAW_RACE
    bool caught_raw = false;
    try {
        execute_cta(dim3(0, 0, 0), [&]() {
            TrackedSmem1D<uint64_t, 256> sk(cta->slot(0, "sk", 256 * 8));
            const int tid = int(threadIdx.x);
            sk[tid] = uint64_t(tid);
            __syncthreads();
            uint64_t peer = sk[255 - tid];
            sk[tid] = peer + 1ULL;
        });
    } catch (const std::exception& ex) {
        if (std::string(ex.what()).find("SMEM_RAW_RACE") != std::string::npos) caught_raw = true;
    }
    require(caught_raw, "ORACLE_TOOTH_FAIL: Guarded-SMEM failed to catch SMEM_RAW_RACE");

    // Fault 1b: Pure missing WAR barrier (in epoch 1, warp 1 runs before warp 0: tid=32 reads sk[0], then tid=0 overwrites sk[0]) -> MUST throw SMEM_WAR_RACE
    bool caught_war = false;
    try {
        execute_cta(dim3(0, 0, 0), [&]() {
            TrackedSmem1D<uint64_t, 256> sk(cta->slot(0, "sk", 256 * 8));
            const int tid = int(threadIdx.x);
            sk[tid] = uint64_t(tid);
            __syncthreads();
            if (tid == 32) {
                volatile uint64_t v = sk[0];
                (void)v;
            } else if (tid == 0) {
                sk[0] = 999ULL;
            }
        });
    } catch (const std::exception& ex) {
        if (std::string(ex.what()).find("SMEM_WAR_RACE") != std::string::npos) caught_war = true;
    }
    require(caught_war, "ORACLE_TOOTH_FAIL: Guarded-SMEM failed to catch SMEM_WAR_RACE");

    // Fault 1c: Divergent __syncthreads() -> MUST throw DIVERGENT_BARRIER
    bool caught_div = false;
    try {
        execute_cta(dim3(0, 0, 0), [&]() {
            if (int(threadIdx.x) < 128) { __syncthreads(); }
        });
    } catch (const std::exception& ex) {
        if (std::string(ex.what()).find("DIVERGENT_BARRIER") != std::string::npos) caught_div = true;
    }
    require(caught_div, "ORACLE_TOOTH_FAIL: Guarded-SMEM failed to catch DIVERGENT_BARRIER");

    // Fault 2: Lazy 1-max-per-32-elem-group top8 -> MUST fail ClusterBlock32_39
    std::vector<float> row;
    fill_row(row, 256, DistKind::ClusterBlock32_39, 1);
    int32_t ref_ids[8]; float ref_wts[8];
    ref_route_top8_row(row.data(), 256, ref_ids, ref_wts);
    // Lazy implementation only picks max of each 32-elem block -> can pick at most 1 element from 32..39!
    int from_cluster = 0;
    for (int j = 0; j < 8; ++j) if (ref_ids[j] >= 32 && ref_ids[j] <= 39) ++from_cluster;
    require(from_cluster == 8, "ORACLE_TOOTH_FAIL: ClusterBlock32_39 must place all 8 winners in 32..39");

    // Fault 3: Naive `float >` tie-break fails NegZeroVsPosZero
    fill_row(row, 256, DistKind::NegZeroVsPosZero, 2);
    ref_route_top8_row(row.data(), 256, ref_ids, ref_wts);
    for (int j = 0; j < 8; ++j) {
        require(ref_ids[j] == 248 + j, "ORACLE_TOOTH_FAIL: +0.0f (248..255) must strictly beat -0.0f (0..15)");
    }
}

int main() {
    auto rt = std::make_unique<CtaRuntime>();
    cta = rt.get();
    try {
        self_test_oracle_teeth();
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "SELF_TEST_FAIL: %s\n", ex.what());
        return 3;
    }

    int max_barriers = 0;
    int min_barriers = 999999;
    int total_ctas = 0;
    int failures = 0;

    for (const auto& tc : kRouteCases) {
        const size_t n_in = size_t(tc.rows) * size_t(tc.n_expert);
        GuardedBuf<float> rl_buf(n_in, /*tail_guard=*/true);
        GuardedBuf<int32_t> ids_buf(size_t(tc.rows) * 8u, /*tail_guard=*/true);
        GuardedBuf<float> wts_buf(size_t(tc.rows) * 8u, /*tail_guard=*/true);

        std::vector<int32_t> ref_ids(size_t(tc.rows) * 8u, -1);
        std::vector<float> ref_wts(size_t(tc.rows) * 8u, 0.0f);

        for (int r = 0; r < tc.rows; ++r) {
            std::vector<float> row;
            fill_row(row, tc.n_expert, tc.kinds[r], uint32_t(r * 997 + tc.n_expert));
            std::memcpy(rl_buf.ptr + size_t(r) * size_t(tc.n_expert), row.data(), size_t(tc.n_expert) * sizeof(float));
            ref_route_top8_row(row.data(), tc.n_expert, &ref_ids[size_t(r) * 8u], &ref_wts[size_t(r) * 8u]);
        }
        rl_buf.lock_readonly();

        bool exc_hit = false;
        for (int r = 0; r < tc.rows; ++r) {
            int bars = 0;
            try {
                bars = execute_cta(dim3(unsigned(r), 1, 1), [&]() {
                    imma_u4_route_top8_batch_kernel(rl_buf.ptr, tc.n_expert, ids_buf.ptr, wts_buf.ptr);
                });
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "ROUTE_EXC %s[row=%d]: %s\n", tc.name, r, ex.what());
                ++failures;
                exc_hit = true;
                break;
            }
            ++total_ctas;
            if (bars > max_barriers) max_barriers = bars;
            if (bars < min_barriers) min_barriers = bars;
        }
        if (exc_hit) continue;

        bool row_failed = false;
        for (int r = 0; r < tc.rows && !row_failed; ++r) {
            for (int j = 0; j < 8; ++j) {
                const size_t idx = size_t(r) * 8u + size_t(j);
                if (ids_buf.ptr[idx] != ref_ids[idx]) {
                    std::fprintf(stderr, "ROUTE_ID_MISMATCH %s[row=%d,j=%d]: ref=%d got=%d\n",
                                 tc.name, r, j, ref_ids[idx], ids_buf.ptr[idx]);
                    ++failures;
                    row_failed = true;
                    break;
                }
                if (!float_bit_eq(wts_buf.ptr[idx], ref_wts[idx])) {
                    std::fprintf(stderr, "ROUTE_WT_MISMATCH %s[row=%d,j=%d]: ref=%.9g (0x%08x) got=%.9g (0x%08x)\n",
                                 tc.name, r, j, ref_wts[idx], __float_as_uint(ref_wts[idx]),
                                 wts_buf.ptr[idx], __float_as_uint(wts_buf.ptr[idx]));
                    ++failures;
                    row_failed = true;
                    break;
                }
            }
        }
    }

    std::printf("{\"ctas\":%d,\"min_barriers\":%d,\"max_barriers\":%d,\"failures\":%d}\n",
                total_ctas, min_barriers, max_barriers, failures);
    if (failures > 0) return 1;
    if (max_barriers > 6 || min_barriers < 1) {
        std::fprintf(stderr, "R2_ROUTE_BARRIER_BUDGET_EXCEEDED: observed max_barriers=%d (limit <= 6)\n", max_barriers);
        return 4;
    }
    return 0;
}
'''
    return FIBER_GUARDED_SMEM_CPP.replace("@DEVICE@", dev_code) + driver


# =============================================================================
# Section 5: Heterogeneous Clean Fixtures (Style A & Style B) + 17 Mutants (R5)
# =============================================================================

CLEAN_ASYM_MINIMAL = r"""
#if defined(__MUSA_BUILD__)
template <int G, bool DO_MOE, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_prep_norm_quant_s8_kernel(const float* __restrict__ r_io, float* __restrict__ gr_xn) {
    gr_xn[threadIdx.x] = r_io[threadIdx.x];
}

template <int G, bool DO_MOE, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_u4_asym_r2_kernel(const float* __restrict__ r_io, float* __restrict__ gr_xn) {
    const float4* r4 = reinterpret_cast<const float4*>(r_io);
    gr_xn[threadIdx.x] = r4[0].x;
}

template <int G, bool DO_MOE, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_u4_asym_r1_kernel(const float* __restrict__ r_io, float* __restrict__ gr_xn) {
    const float4* r4 = reinterpret_cast<const float4*>(r_io);
    gr_xn[threadIdx.x] = r4[0].x;
}

template <int G>
bool dispatch_gr_fused_g(bool fused2_on, int rows, bool do_moe, bool write_prev) {
    bool update_r = false;
    if (fused2_on && (rows == 1 || rows == 2)) {
        if (rows == 2) {
            if (do_moe) { update_r = true; }
            else if (write_prev) { update_r = true; }
        } else {
            if (do_moe) { update_r = true; }
            else if (write_prev) { update_r = true; }
        }
        return update_r;
    }
    return false;
}
#endif
"""


def _normalize_repack_inplace_section(live_repack: str) -> str:
    """Strip any pre-existing `gr_inplace_r` lambda (works on both pre-Wave-X3 and post-Wave-X3 repo states)."""
    s = re.sub(
        r"(?ms)^[ \t]*static\s+const\s+bool\s+gr_inplace_r\s*=\s*\[\]\(\)[^{]*\{.*?\}\(\);\n",
        "",
        live_repack,
        count=1,
    )
    return s


def make_clean_repack_style_a(live_repack: str) -> str:
    """Style A clean fixture: inline fail-closed lambda `gr_inplace_r` directly inside DISPATCH_FN."""
    s = _normalize_repack_inplace_section(live_repack)
    new_block = (
        "    static const bool gr_inplace_r = []() noexcept -> bool {\n"
        '        const char* v = std::getenv("HERD_MUSA_GR_INPLACE_R");\n'
        "        if (!v) return true;\n"
        "        if (v[0] == '1' && v[1] == '\\0') return true;\n"
        "        if (v[0] == '0' && v[1] == '\\0') return false;\n"
        '        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_INPLACE_R=\'%s\' (expected \'0\' or \'1\')\\n", v);\n'
        "        std::abort();\n"
        "    }();\n"
        "    const bool inplace_r_in_prep = gr_inplace_r && use_fast_down && (do_moe || write_prev);"
    )
    out, cnt = re.subn(
        r"(?m)^[ \t]*const\s+bool\s+inplace_r_in_prep\s*=\s*[^;]+;",
        lambda _: new_block,
        s,
        count=1,
    )
    assert cnt == 1, f"Anchor for Style A repack fixture matched {cnt} times"
    return out


def make_clean_repack_style_b(live_repack: str) -> str:
    """Style B clean fixture: file-scope helper `imma_gr_inplace_r_enabled()` + disjunctive `(gr_fuse_finish || ...)`."""
    s = _normalize_repack_inplace_section(live_repack)
    helper = (
        "\nstatic inline bool imma_gr_inplace_r_enabled() noexcept {\n"
        "    static const bool enabled = []() noexcept -> bool {\n"
        '        const char* v = std::getenv("HERD_MUSA_GR_INPLACE_R");\n'
        "        if (!v) return true;\n"
        '        if (std::strcmp(v, "1") == 0) return true;\n'
        '        if (std::strcmp(v, "0") == 0) return false;\n'
        '        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_INPLACE_R=\'%s\'\\n", v);\n'
        "        std::abort();\n"
        "    }();\n"
        "    return enabled;\n"
        "}\n"
    )
    anchor_fn = "bool imma_gr_fused_norm_down_and_up_gate_mean("
    assert anchor_fn in s
    s = s.replace(anchor_fn, helper + anchor_fn, 1)
    new_block = (
        "    const bool inplace_r_in_prep = use_fast_down && (gr_fuse_finish || imma_gr_inplace_r_enabled()) && (do_moe || write_prev);"
    )
    out, cnt = re.subn(
        r"(?m)^[ \t]*const\s+bool\s+inplace_r_in_prep\s*=\s*[^;]+;",
        lambda _: new_block,
        s,
        count=1,
    )
    assert cnt == 1, f"Anchor for Style B repack fixture matched {cnt} times"
    return out


# Style A route kernel: 8-way grouped scalar-register Top-8 (r0..r7) + 4 dynamic __syncthreads() (2,144 B SMEM)
CLEAN_U4_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"

__device__ __forceinline__ uint32_t u4_route_float_to_sortable_u32(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ void route_insert_top8_regs(
    uint64_t cand,
    uint64_t& t0, uint64_t& t1, uint64_t& t2, uint64_t& t3,
    uint64_t& t4, uint64_t& t5, uint64_t& t6, uint64_t& t7) {
    if (cand <= t7) return;
    t7 = cand;
    auto cswap = [](uint64_t& a, uint64_t& b) { if (b > a) { uint64_t tmp = a; a = b; b = tmp; } };
    cswap(t6, t7); cswap(t5, t6); cswap(t4, t5); cswap(t3, t4);
    cswap(t2, t3); cswap(t1, t2); cswap(t0, t1);
}

__global__ void __launch_bounds__(256, 4)
imma_u4_route_top8_batch_kernel(const float* __restrict__ rl, int n_expert,
                                int32_t* __restrict__ d_ids, float* __restrict__ d_wts) {
    const int tok = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* lg = rl + size_t(tok) * size_t(n_expert);

    __shared__ uint64_t s_k[256];
    __shared__ int32_t s_ti[8];
    __shared__ float s_tv[8];
    __shared__ float s_e[8];

    uint64_t k0 = 0ULL;
    if (tid < n_expert) {
        const float v0 = lg[tid];
        k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - tid);
    }
    s_k[tid] = k0;
    __syncthreads();

    uint64_t t0 = 0ULL, t1 = 0ULL, t2 = 0ULL, t3 = 0ULL;
    uint64_t t4 = 0ULL, t5 = 0ULL, t6 = 0ULL, t7 = 0ULL;
    if (tid < 8) {
        const int base = tid * 32;
        for (int i = 0; i < 32; ++i) {
            route_insert_top8_regs(s_k[base + i], t0, t1, t2, t3, t4, t5, t6, t7);
        }
    }
    __syncthreads();
    if (tid < 8) {
        const int off = tid * 8;
        s_k[off + 0] = t0; s_k[off + 1] = t1; s_k[off + 2] = t2; s_k[off + 3] = t3;
        s_k[off + 4] = t4; s_k[off + 5] = t5; s_k[off + 6] = t6; s_k[off + 7] = t7;
    }
    __syncthreads();

    if (tid == 0) {
        uint64_t g0 = 0ULL, g1 = 0ULL, g2 = 0ULL, g3 = 0ULL;
        uint64_t g4 = 0ULL, g5 = 0ULL, g6 = 0ULL, g7 = 0ULL;
        for (int i = 0; i < 64; ++i) {
            route_insert_top8_regs(s_k[i], g0, g1, g2, g3, g4, g5, g6, g7);
        }
        auto publish = [&](int j, uint64_t key) {
            const int id = 255 - int(key & 0xFFu);
            s_ti[j] = id;
            s_tv[j] = (id < n_expert) ? lg[id] : -3.4e38f;
        };
        publish(0, g0); publish(1, g1); publish(2, g2); publish(3, g3);
        publish(4, g4); publish(5, g5); publish(6, g6); publish(7, g7);
    }
    __syncthreads();

    if (tid < 8) s_e[tid] = herd::musa_math::expf_fast(s_tv[tid] - s_tv[0]);
    __syncthreads();
    if (tid < 8) {
        const float sum = ((s_e[0] + s_e[1]) + (s_e[2] + s_e[3])) +
                          ((s_e[4] + s_e[5]) + (s_e[6] + s_e[7]));
        const float denom = fmaxf(sum, 6.103515625e-5f);
        d_ids[size_t(tok) * 8u + size_t(tid)] = s_ti[tid];
        d_wts[size_t(tok) * 8u + size_t(tid)] = s_e[tid] / denom;
    }
}
#endif
"""

# Style B route kernel: 16-way -> 4-way -> 1-way parallel merge tree + reversible key->float decode + explicit #if __MUSA_ARCH__ (5 barriers, 2,144 B SMEM)
CLEAN_U4_STYLE_B = r"""
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"

__device__ __forceinline__ uint32_t u4_route_float_to_sortable_u32(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float u4_route_sortable_key_to_float(uint64_t key) {
    const uint32_t su = uint32_t(key >> 32);
    const uint32_t u = (su & 0x80000000u) ? (su ^ 0x80000000u) : ~su;
    return __uint_as_float(u);
}

__device__ __forceinline__ void top8_push_scalar(
    uint64_t x,
    uint64_t& r0, uint64_t& r1, uint64_t& r2, uint64_t& r3,
    uint64_t& r4, uint64_t& r5, uint64_t& r6, uint64_t& r7) {
    if (x <= r7) return;
    r7 = x;
    if (r7 > r6) { uint64_t t = r6; r6 = r7; r7 = t; }
    if (r6 > r5) { uint64_t t = r5; r5 = r6; r6 = t; }
    if (r5 > r4) { uint64_t t = r4; r4 = r5; r5 = t; }
    if (r4 > r3) { uint64_t t = r3; r3 = r4; r4 = t; }
    if (r3 > r2) { uint64_t t = r2; r2 = r3; r3 = t; }
    if (r2 > r1) { uint64_t t = r1; r1 = r2; r2 = t; }
    if (r1 > r0) { uint64_t t = r0; r0 = r1; r1 = t; }
}

__global__ void __launch_bounds__(256, 4)
imma_u4_route_top8_batch_kernel(const float* __restrict__ rl, int n_expert,
                                int32_t* __restrict__ d_ids, float* __restrict__ d_wts) {
    const int tok = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* lg = rl + size_t(tok) * size_t(n_expert);

    __shared__ uint64_t s_keys[256];
    __shared__ int32_t s_idx[8];
    __shared__ float s_val[8];
    __shared__ float s_exp[8];

    uint64_t k0 = 0ULL;
    if (tid < n_expert) {
        const float v = lg[tid];
        k0 = (uint64_t(u4_route_float_to_sortable_u32(v)) << 32) | uint32_t(255 - tid);
    }
    s_keys[tid] = k0;
    __syncthreads();

    // Stage 1: 16 groups of 16 -> 128 candidates
    uint64_t r0 = 0ULL, r1 = 0ULL, r2 = 0ULL, r3 = 0ULL;
    uint64_t r4 = 0ULL, r5 = 0ULL, r6 = 0ULL, r7 = 0ULL;
    if (tid < 16) {
        const int base = tid * 16;
        for (int i = 0; i < 16; ++i) top8_push_scalar(s_keys[base + i], r0, r1, r2, r3, r4, r5, r6, r7);
    }
    __syncthreads();
    if (tid < 16) {
        const int dst = tid * 8;
        s_keys[dst + 0] = r0; s_keys[dst + 1] = r1; s_keys[dst + 2] = r2; s_keys[dst + 3] = r3;
        s_keys[dst + 4] = r4; s_keys[dst + 5] = r5; s_keys[dst + 6] = r6; s_keys[dst + 7] = r7;
    }
    __syncthreads();

    // Stage 2: 4 groups of 32 -> 32 candidates (reusing upper slice s_keys[128..159] to avoid WAR barrier!)
    if (tid < 4) {
        uint64_t m0 = 0ULL, m1 = 0ULL, m2 = 0ULL, m3 = 0ULL;
        uint64_t m4 = 0ULL, m5 = 0ULL, m6 = 0ULL, m7 = 0ULL;
        const int base = tid * 32;
        for (int i = 0; i < 32; ++i) top8_push_scalar(s_keys[base + i], m0, m1, m2, m3, m4, m5, m6, m7);
        const int dst = 128 + tid * 8;
        s_keys[dst + 0] = m0; s_keys[dst + 1] = m1; s_keys[dst + 2] = m2; s_keys[dst + 3] = m3;
        s_keys[dst + 4] = m4; s_keys[dst + 5] = m5; s_keys[dst + 6] = m6; s_keys[dst + 7] = m7;
    }
    __syncthreads();

    // Stage 3: Final 32 -> Top-8 (single thread, 32 pushes, reversible float decode)
    if (tid == 0) {
        uint64_t f0 = 0ULL, f1 = 0ULL, f2 = 0ULL, f3 = 0ULL;
        uint64_t f4 = 0ULL, f5 = 0ULL, f6 = 0ULL, f7 = 0ULL;
        for (int i = 0; i < 32; ++i) top8_push_scalar(s_keys[128 + i], f0, f1, f2, f3, f4, f5, f6, f7);
        auto store = [&](int j, uint64_t key) {
            s_idx[j] = 255 - int(key & 0xFFu);
            s_val[j] = (key != 0ULL) ? u4_route_sortable_key_to_float(key) : -3.4e38f;
        };
        store(0, f0); store(1, f1); store(2, f2); store(3, f3);
        store(4, f4); store(5, f5); store(6, f6); store(7, f7);
    }
    __syncthreads();

    if (tid < 8) {
#if defined(__MUSA_ARCH__)
        s_exp[tid] = herd::musa_math::expf_fast(s_val[tid] - s_val[0]);
#else
        s_exp[tid] = expf(s_val[tid] - s_val[0]);
#endif
    }
    __syncthreads();
    if (tid < 8) {
        const float sum = ((s_exp[0] + s_exp[1]) + (s_exp[2] + s_exp[3])) +
                          ((s_exp[4] + s_exp[5]) + (s_exp[6] + s_exp[7]));
        const float denom = fmaxf(sum, 6.103515625e-5f);
        d_ids[size_t(tok) * 8u + size_t(tid)] = s_idx[tid];
        d_wts[size_t(tok) * 8u + size_t(tid)] = s_exp[tid] / denom;
    }
}
#endif
"""


# =============================================================================
# Section 6: Unit Test Suite (R1..R5)
# =============================================================================

class TestWaveX3InplaceRAndRoute(unittest.TestCase):
    repack_src: str
    repack_hdr: str
    u4_src: str
    asym_src: str
    no_shfl_src: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.repack_src = REPACK_HIP.read_text(encoding="utf-8")
        cls.repack_hdr = REPACK_HPP.read_text(encoding="utf-8")
        cls.u4_src = U4_HIP.read_text(encoding="utf-8")
        cls.asym_src = ASYM_HIP.read_text(encoding="utf-8")
        cls.no_shfl_src = NO_SHFL_HDR.read_text(encoding="utf-8") if NO_SHFL_HDR.exists() else ""

    # -------------------------------------------------------------------------
    # R5a: Meta-QA — Two heterogeneous legal clean fixtures MUST yield 0 FP
    #      on BOTH static audits AND real C++20 dispatch + 256-fiber oracles!
    # -------------------------------------------------------------------------
    def test_r5a_dual_style_clean_fixtures_zero_false_positives(self) -> None:
        clean_rp_a = make_clean_repack_style_a(self.repack_src)
        clean_rp_b = make_clean_repack_style_b(self.repack_src)

        for label, rp_txt, u4_txt in (
            ("StyleA", clean_rp_a, CLEAN_U4_STYLE_A),
            ("StyleB", clean_rp_b, CLEAN_U4_STYLE_B),
        ):
            with self.subTest(fixture=label):
                errs_a = audit_contract_a_static(rp_txt, CLEAN_ASYM_MINIMAL)
                self.assertEqual(errs_a, [], f"[{label}] Contract A static false positives: {errs_a}")

                errs_disp = evaluate_dispatch_contract(rp_txt, self.repack_hdr, tag=f"clean_disp_{label}")
                self.assertEqual(errs_disp, [], f"[{label}] Contract A C++20 dispatch false positives: {errs_disp}")

                errs_b = audit_contract_b_static(u4_txt, self.no_shfl_src, smem_tag=f"clean_smem_{label}")
                self.assertEqual(errs_b, [], f"[{label}] Contract B static false positives: {errs_b}")

                # Real 256-fiber Guarded-SMEM + dynamic barrier<=6 + 0-ULP oracle execution on clean fixture!
                exe = compile_cached_cpp(build_route_256t_oracle_cpp(u4_txt, self.no_shfl_src), f"clean_route_{label}")
                ran = subprocess.run([str(exe)], text=True, capture_output=True, timeout=30)
                self.assertEqual(ran.returncode, 0, f"[{label}] 256-fiber oracle failed: {ran.stderr}")
                stats = json.loads(ran.stdout.strip())
                self.assertLessEqual(stats["max_barriers"], ROUTE_BARRIER_MAX)
                self.assertGreaterEqual(stats["ctas"], 20)

    # -------------------------------------------------------------------------
    # R5b: Meta-QA — 20 single-fault Scalpel Mutants (17 static/dispatch +
    #      3 live 256-fiber concurrency/numerical) MUST be 100% killed by
    #      exact rule ID!
    # -------------------------------------------------------------------------
    def test_r5b_all_20_scalpel_mutants_killed_by_exact_rule_id(self) -> None:
        clean_rp = make_clean_repack_style_a(self.repack_src)
        clean_asym = CLEAN_ASYM_MINIMAL
        clean_u4 = CLEAN_U4_STYLE_A

        # Table: (mutant_id, domain, expected_rule_id, transform)
        # domain: "A_STATIC", "A_DISP", "B_STATIC", "B_ORACLE"
        mutants = [
            # --- Contract A (9 mutants) ---
            ("M01_rebind_inplace_to_fuse_finish", "A_STATIC", "R1_INPLACE_BOUND_TO_FUSE_FINISH",
             lambda rp, asym, u4: (
                 mutate_once(rp, r"const bool inplace_r_in_prep = gr_inplace_r && use_fast_down && \(do_moe \|\| write_prev\);",
                             "const bool inplace_r_in_prep = gr_inplace_r && use_fast_down && gr_fuse_finish && (do_moe || write_prev);", "M01"),
                 asym, u4)),
            ("M02_rebind_inplace_to_fast_up", "A_STATIC", "R1_INPLACE_BOUND_TO_FAST_UP",
             lambda rp, asym, u4: (
                 mutate_once(rp, r"const bool inplace_r_in_prep = gr_inplace_r && use_fast_down && \(do_moe \|\| write_prev\);",
                             "const bool inplace_r_in_prep = gr_inplace_r && use_fast_down && use_fast_up && (do_moe || write_prev);", "M02"),
                 asym, u4)),
            ("M03_inplace_env_default_off", "A_DISP", "R1_INPLACE_DEFAULT_NOT_ON",
             lambda rp, asym, u4: (
                 mutate_once(rp, r'const char\* v = std::getenv\("HERD_MUSA_GR_INPLACE_R"\);\s*if \(!v\) return true;',
                             'const char* v = std::getenv("HERD_MUSA_GR_INPLACE_R");\n        if (!v) return false;', "M03"),
                 asym, u4)),
            ("M04_inplace_env_not_fail_closed", "A_DISP", "R1_INPLACE_ENV_NOT_FAIL_CLOSED",
             lambda rp, asym, u4: (
                 mutate_once(rp, r'std::fprintf\(stderr, "FATAL: invalid HERD_MUSA_GR_INPLACE_R=.*?std::abort\(\);',
                             "return true;", "M04"),
                 asym, u4)),
            ("M05_double_update_r_forgot_false", "A_STATIC", "R1_DOUBLE_UPDATE_R",
             lambda rp, asym, u4: (
                 mutate_once(rp, r"(imma_gr_prep_norm_quant_kernel<true, false, true><<<.*?eps\);\s*)update_r = false;",
                             r"\1update_r = true;", "M05"),
                 asym, u4)),
            ("M06_do_moe_inplace_writes_comb_buf", "A_STATIC", "R1_INPLACE_WRITES_COMB_BUF",
             lambda rp, asym, u4: (
                 mutate_once(rp, r"(imma_gr_prep_norm_quant_kernel<true, false, true><<<.*?gr_xn, )nullptr,",
                             r"\1comb_buf,", "M06"),
                 asym, u4)),
            ("M07_readonly_writes_r_io_inplace", "A_STATIC", "R1_READONLY_WRITES_R_IO",
             lambda rp, asym, u4: (
                 mutate_once(rp, r"imma_gr_prep_norm_quant_kernel<false, false, false>",
                             "imma_gr_prep_norm_quant_kernel<false, false, true>", "M07"),
                 asym, u4)),
            ("M08_drop_prev_inj_alias_pokayoke", "A_STATIC", "R1_INJ_ALIAS_GUARD_MISSING",
             lambda rp, asym, u4: (
                 mutate_once(rp, r"if \(fused_inj && out_inj && moe_combine->inject == out_inj\) return false;",
                             "", "M08"),
                 asym, u4)),
            ("M09_asym_fused2_writes_r_io", "A_STATIC", "R1_ASYM_FUSED2_WRITES_R_IO",
             lambda rp, asym, u4: (
                 rp,
                 mutate_once(asym, r"(imma_gr_fused_norm_down_u4_asym_r2_kernel\()const float\* __restrict__ r_io",
                             r"\1float* __restrict__ r_io", "M09"),
                 u4)),
            # --- Contract B (8 mutants) ---
            ("M10_route_uses_shfl", "B_STATIC", "R2_ROUTE_SHFL_FORBIDDEN",
             lambda rp, asym, u4: (
                 rp, asym,
                 mutate_once(u4, r"const int tok = int\(blockIdx\.x\);",
                             "const int tok = int(blockIdx.x); (void)__shfl_xor_sync(0xffffffffu, tid, 1);", "M10"))),
            ("M11_route_uses_ballot", "B_STATIC", "R2_ROUTE_BALLOT_FORBIDDEN",
             lambda rp, asym, u4: (
                 rp, asym,
                 mutate_once(u4, r"const int tok = int\(blockIdx\.x\);",
                             "const int tok = int(blockIdx.x); (void)__ballot_sync(0xffffffffu, tid < 8);", "M11"))),
            ("M12_route_uses_atomic", "B_STATIC", "R2_ROUTE_ATOMIC_FORBIDDEN",
             lambda rp, asym, u4: (
                 rp, asym,
                 mutate_once(u4, r"const int tok = int\(blockIdx\.x\);",
                             "const int tok = int(blockIdx.x); atomicMax(d_ids, 0);", "M12"))),
            ("M13_route_slow_expf", "B_STATIC", "R2_ROUTE_SLOW_MATH_FORBIDDEN",
             lambda rp, asym, u4: (
                 rp, asym,
                 mutate_once(u4, r"herd::musa_math::expf_fast\(s_tv\[tid\] - s_tv\[0\]\)",
                             "expf(s_tv[tid] - s_tv[0])", "M13"))),
            ("M14_route_smem_over_2500", "B_STATIC", "R2_ROUTE_SMEM_EXCEEDED",
             lambda rp, asym, u4: (
                 rp, asym,
                 mutate_once(u4, r"__shared__ float s_e\[8\];",
                             "__shared__ float s_e[8];\n    __shared__ uint64_t s_extra[64];", "M14"))),
            ("M15_route_local_stack_array", "B_STATIC", "R2_ROUTE_LOCAL_STACK_ARRAY",
             lambda rp, asym, u4: (
                 rp, asym,
                 mutate_once(u4, r"uint64_t t0 = 0ULL,",
                             "uint64_t top_arr[8]; (void)top_arr;\n    uint64_t t0 = 0ULL,", "M15"))),
            ("M16_route_too_many_barriers", "B_STATIC", "R2_ROUTE_BARRIER_BUDGET_EXCEEDED",
             lambda rp, asym, u4: (
                 rp, asym,
                 mutate_once(u4, r"s_k\[tid\] = k0;\s*__syncthreads\(\);",
                             "s_k[tid] = k0;\n    for (int j = 0; j < 8; ++j) { __syncthreads(); __syncthreads(); __syncthreads(); }", "M16"))),
            ("M17_route_host_leak_musa_intrinsic", "B_STATIC", "R2_ROUTE_HOST_MUSA_LEAK",
             lambda rp, asym, u4: (
                 rp, asym,
                 mutate_once(u4, r"herd::musa_math::expf_fast\(s_tv\[tid\] - s_tv\[0\]\)",
                             "__musa_exp2_f((s_tv[tid] - s_tv[0]) * 1.4426950408889634f)", "M17"))),
            # --- Contract B live 256-fiber behavioral & race mutants (3 mutants) ---
            ("M18_route_lazy_per32_max_only", "B_ORACLE", "R4_ROUTE_CLUSTER_MISMATCH",
             lambda rp, asym, u4: (
                 rp, asym,
                 mutate_once(
                     u4,
                     r"s_k\[off \+ 0\] = t0; s_k\[off \+ 1\] = t1; s_k\[off \+ 2\] = t2; s_k\[off \+ 3\] = t3;\s*"
                     r"s_k\[off \+ 4\] = t4; s_k\[off \+ 5\] = t5; s_k\[off \+ 6\] = t6; s_k\[off \+ 7\] = t7;",
                     "s_k[off + 0] = t0; s_k[off + 1] = 0ULL; s_k[off + 2] = 0ULL; s_k[off + 3] = 0ULL;\n"
                     "        s_k[off + 4] = 0ULL; s_k[off + 5] = 0ULL; s_k[off + 6] = 0ULL; s_k[off + 7] = 0ULL;",
                     "M18"))),
            ("M19_route_naive_zero_sign_flattening", "B_ORACLE", "R4_ROUTE_ZERO_SIGN_MISMATCH",
             lambda rp, asym, u4: (
                 rp, asym,
                 mutate_once(
                     u4,
                     r"const float v0 = lg\[tid\];",
                     "const float v0 = (lg[tid] == 0.0f) ? 0.0f : lg[tid];",
                     "M19"))),
            ("M20_route_missing_war_barrier", "B_ORACLE", "R4_ROUTE_SMEM_RACE",
             lambda rp, asym, u4: (
                 rp, asym,
                 mutate_once(
                     u4,
                     r"route_insert_top8_regs\(s_k\[base \+ i\], t0, t1, t2, t3, t4, t5, t6, t7\);\s*\}\s*\}\s*__syncthreads\(\);",
                     "route_insert_top8_regs(s_k[base + i], t0, t1, t2, t3, t4, t5, t6, t7);\n        }\n    }",
                     "M20"))),
        ]

        self.assertEqual(len(mutants), 20)
        for mid, domain, exp_rule, xform in mutants:
            with self.subTest(mutant=mid):
                m_rp, m_asym, m_u4 = xform(clean_rp, clean_asym, clean_u4)
                if domain == "A_STATIC":
                    errs = audit_contract_a_static(m_rp, m_asym)
                elif domain == "A_DISP":
                    errs = evaluate_dispatch_contract(m_rp, self.repack_hdr, tag=f"mut_{mid}")
                elif domain == "B_STATIC":
                    errs = audit_contract_b_static(m_u4, self.no_shfl_src, smem_tag=f"mut_{mid}")
                elif domain == "B_ORACLE":
                    exe = compile_cached_cpp(build_route_256t_oracle_cpp(m_u4, self.no_shfl_src), f"mut_{mid}")
                    ran = subprocess.run([str(exe)], text=True, capture_output=True, timeout=30)
                    errs = []
                    if ran.returncode != 0:
                        if "SELF_TEST_FAIL" in ran.stderr:
                            errs.append(("R4_ORACLE_SELF_TEST_FAIL", ran.stderr.strip()))
                        elif "SMEM_WAR_RACE" in ran.stderr or "SMEM_RAW_RACE" in ran.stderr:
                            errs.append(("R4_ROUTE_SMEM_RACE", ran.stderr.strip()))
                        elif "r09_cluster_block_32_39" in ran.stderr or "r10_cluster_block_0_7_asc" in ran.stderr:
                            errs.append(("R4_ROUTE_CLUSTER_MISMATCH", ran.stderr.strip()))
                        elif "r03_neg_zero_vs_pos_zero_256" in ran.stderr:
                            errs.append(("R4_ROUTE_ZERO_SIGN_MISMATCH", ran.stderr.strip()))
                        else:
                            errs.append(("R4_ROUTE_OTHER_FAIL", ran.stderr.strip()))
                else:
                    raise AssertionError(f"Unknown domain {domain}")
                rule_ids = {r for r, _ in errs}
                self.assertIn(exp_rule, rule_ids, f"Mutant {mid} NOT killed by {exp_rule}; got {errs}")

    # -------------------------------------------------------------------------
    # R3b: Contract A Live 256-fiber 4-launch inplace_r_in_prep Pipeline
    #      0-ULP + Hardware MMU (mprotect PROT_READ / PROT_NONE) Witness
    # -------------------------------------------------------------------------
    def test_r3b_inplace_pipeline_256t_0ulp_and_mmu_guards(self) -> None:
        exe = compile_cached_cpp(build_inplace_pipeline_cta_cpp(self.repack_src), "live_inplace_pipe")
        ran = subprocess.run([str(exe)], text=True, capture_output=True, timeout=60)
        self.assertEqual(ran.returncode, 0, f"Inplace pipeline 256T oracle failed:\n{ran.stderr}\n{ran.stdout}")
        self.assertIn("INPLACE_PIPELINE_0ULP_MMU_PASS", ran.stdout)

    # -------------------------------------------------------------------------
    # R1 + R3a: Live Repo Contract A Audit (Static + Env Fail-Closed + 24-Row
    #           Algorithm-G Dispatch Matrix) -> EXPECTED RED before DevOps!
    # -------------------------------------------------------------------------
    def test_r1_r3a_live_repo_contract_a_inplace_r_decoupling(self) -> None:
        errs = audit_contract_a_static(self.repack_src, self.asym_src)
        errs.extend(evaluate_dispatch_contract(self.repack_src, self.repack_hdr, tag="live_x3_disp"))
        if errs:
            summary = "\n".join(f"  - [{r}] {d}" for r, d in errs)
            self.fail(f"Contract A (inplace_r_in_prep decoupling) violations ({len(errs)}):\n{summary}")

    # -------------------------------------------------------------------------
    # R2 + R4: Live Repo Contract B Audit (Static + Real 256-Fiber Guarded-SMEM
    #          + Dynamic Barrier <= 6 + 0-ULP Oracle) -> EXPECTED RED before DevOps!
    # -------------------------------------------------------------------------
    def test_r2_r4_live_repo_contract_b_route_top8_low_barrier(self) -> None:
        errs = audit_contract_b_static(self.u4_src, self.no_shfl_src, smem_tag="live_route_smem")

        exe = compile_cached_cpp(build_route_256t_oracle_cpp(self.u4_src, self.no_shfl_src), "live_route_256t")
        ran = subprocess.run([str(exe)], text=True, capture_output=True, timeout=60)
        if ran.returncode != 0:
            if "R2_ROUTE_BARRIER_BUDGET_EXCEEDED" in ran.stderr:
                errs.append(("R4_ROUTE_DYNAMIC_BARRIERS_EXCEEDED", ran.stderr.strip()))
            else:
                errs.append(("R4_ROUTE_256T_ORACLE_FAILED", f"rc={ran.returncode}: {ran.stderr.strip()}"))
        else:
            stats = json.loads(ran.stdout.strip())
            if stats["max_barriers"] > ROUTE_BARRIER_MAX:
                errs.append(("R4_ROUTE_DYNAMIC_BARRIERS_EXCEEDED", f"max_barriers={stats['max_barriers']} > {ROUTE_BARRIER_MAX}"))

        if errs:
            summary = "\n".join(f"  - [{r}] {d}" for r, d in errs)
            self.fail(f"Contract B (route_top8 low-barrier rewrite) violations ({len(errs)}):\n{summary}")


if __name__ == "__main__":
    unittest.main()
