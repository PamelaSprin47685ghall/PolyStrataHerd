#!/usr/bin/env python3
"""Adversarial QA TDD RED Suite for Wave X7-A Contract A:
  256-Thread Parallel 32-bit Rank-Count + 8-Thread Parallel SFU Softmax rewrite
  of `imma_u4_route_top8_batch_kernel` in `features/grouped-moe/src/imma_u4_experts.hip`.

Ordered Contract Requirements (N = 5):
  R1_STATIC_NO64_NO_RELOAD_SMEM_BAR : 0-shfl/0-ballot/0-atomic/0-LMEM/SFU expf_fast/no-u64/<=1536B SMEM/
                                      no Stage-3 lg[] reload/static barriers<=3/8T parallel softmax/no extra helper
  R2_LIVE_256FIBER_0ULP_CCT         : Live C++20 256-fiber Byte-Level Guarded-SMEM + MMU tail-guard 0-ULP oracle
                                      across n_expert in {1,4,8,16,31,32,33,64,128,255,256} x 18 adversarial dists
                                      x rows in {1..8} + dynamic max_barriers<=3 + dynamic 8T softmax tid_mask==0xFF
  R3_CDM10A_STANDALONE_EXTRACT      : Standalone compile witness mirroring cdm10a (only u4_route_float_to_sortable_u32
                                      + imma_u4_route_top8_batch_kernel extracted)
  R4_HETEROGENEOUS_CLEAN_FIXTURES   : 2 distinct clean implementations (0 false positives)
  R5_ADVERSARIAL_SCALPEL_MUTANTS    : 12 single-fault scalpel mutants (100% killed with exact rule/runtime signature)

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x7a_route_top8_test.py -v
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
U4_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
NO_SHFL_HDR = REPO_ROOT / "features" / "musa-compat" / "include" / "herd_musa_no_shfl.cuh"
FAST_MATH_INC = REPO_ROOT / "features" / "musa-compat" / "include"

ROUTE_KERNEL = "imma_u4_route_top8_batch_kernel"
SORT_HELPER = "u4_route_float_to_sortable_u32"

ROUTE_SMEM_MAX_B = 1536
ROUTE_SMEM_MIN_B = 1024
ROUTE_BARRIER_MAX = 3

ORDERED_REQS = (
    "R1_STATIC_NO64_NO_RELOAD_SMEM_BAR",
    "R2_LIVE_256FIBER_0ULP_CCT",
    "R3_CDM10A_STANDALONE_EXTRACT",
    "R4_HETEROGENEOUS_CLEAN_FIXTURES",
    "R5_ADVERSARIAL_SCALPEL_MUTANTS",
)

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x7a_route_top8_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Section 1: Comment Stripping, Preprocessor Slicing, AST & Compile Helpers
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
                if ch == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if ch == q:
                    break
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, Optional[int]]) -> Optional[bool]:
    e = expr.strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        if name not in macros:
            return f"__UNK_{name}__"
        return "1" if macros[name] is not None else "0"

    e = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)", repl_defined, e)
    for name, val in macros.items():
        if val is not None:
            e = re.sub(rf"\b{re.escape(name)}\b", str(val), e)
        else:
            e = re.sub(rf"\b{re.escape(name)}\b", "0", e)
    if "__UNK_" in e:
        return None
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    if not re.fullmatch(r"[\d\s()+\-*/<>!=andornot]+", e):
        return None
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return None


def preprocess_view(src: str, macros: Dict[str, Optional[int]]) -> str:
    """Line-preserving conditional preprocessor slicer."""
    out: List[str] = []
    stack: List[List[bool]] = []  # [known, active, branch_taken]
    for line in src.splitlines(keepends=True):
        s = line.lstrip()
        if re.match(r"^#ifdef\s+(\w+)", s):
            name = re.match(r"^#ifdef\s+(\w+)", s).group(1)
            if name in macros:
                act = macros[name] is not None
                stack.append([True, act, act])
            else:
                stack.append([False, True, True])
            out.append("\n")
            continue
        if re.match(r"^#ifndef\s+(\w+)", s):
            name = re.match(r"^#ifndef\s+(\w+)", s).group(1)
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
        out.append(line if all(f[1] for f in stack) else "\n")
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
    """Extract a function/kernel definition (with leading template/qualifiers)."""
    pat = re.compile(rf"\b{re.escape(name)}\b\s*(?=\()")
    for m in pat.finditer(text):
        pre_idx = m.start() - 1
        while pre_idx >= 0 and text[pre_idx] in " \t\r\n":
            pre_idx -= 1
        if pre_idx >= 0 and text[pre_idx] == ".":
            continue
        if pre_idx >= 1 and text[pre_idx - 1:pre_idx + 1] == "->":
            continue
        pos = m.end()
        while pos < len(text) and text[pos] in " \t\r\n":
            pos += 1
        if pos >= len(text) or text[pos] != "(":
            continue
        close_p = _find_matching(text, pos, "(", ")")
        if close_p < 0:
            continue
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
        line_start = text.rfind("\n", 0, m.start()) + 1
        hdr_start = line_start
        for _ in range(5):
            prev_nl = text.rfind("\n", 0, max(0, hdr_start - 1))
            cand = text[prev_nl + 1:hdr_start].strip()
            if cand.startswith(("template", "__global__", "__device__", "__host__", "__launch_bounds__", "static", "inline", "HERD_")):
                hdr_start = prev_nl + 1
            else:
                break
        sig_prefix = text[hdr_start:m.start()].strip()
        if not sig_prefix or sig_prefix.endswith(("(", ",", "=", "return", "&&", "||", "?", ":")):
            continue
        if re.search(r"\b(?:if|while|for|switch|catch|return)\b$", sig_prefix):
            continue
        brace_close = _find_matching(text, brace_open, "{", "}")
        if brace_close < 0:
            continue
        start_idx = text.rfind("\n", 0, m.start()) + 1
        while start_idx > 0:
            prev_nl = text.rfind("\n", 0, start_idx - 1)
            prev_line = text[prev_nl + 1:start_idx].strip()
            if prev_line.startswith(("template", "__global__", "__device__", "__host__", "__launch_bounds__", "static", "inline", "HERD_")):
                start_idx = prev_nl + 1
            else:
                break
        return text[start_idx:brace_close + 1]
    if required:
        raise AssertionError(f"Missing definition: {name}")
    return None


def index_local_functions(src_pp: str) -> Dict[str, str]:
    funcs: Dict[str, str] = {}
    pat = re.compile(
        r"(?m)^[ \t]*(?:template\s*<[^>\n]+>\s*\n)?"
        r"(?:(?:__device__|__host__|__global__|__forceinline__|__launch_bounds__\s*\([^)]*\)|"
        r"static|inline|constexpr|HERD_MUSA_[A-Z_]+)\s+)+"
        r"(?:const\s+)?(?:unsigned\s+)?[A-Za-z_][\w:<>]*\s*\*?\s*&?\s*\b([A-Za-z_]\w*)\s*\("
    )
    for m in pat.finditer(src_pp):
        fname = m.group(1)
        if fname in ("if", "for", "while", "switch", "return", "sizeof", "static_assert") or fname in funcs:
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
            f"-I{FAST_MATH_INC}",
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


def measure_kernel_smem_bytes_gpp(kernel_src: str, tag: str = "x7a_route_smem") -> int:
    decls = extract_shared_decls(kernel_src)
    if not decls:
        return 0
    consts = re.findall(
        r"(?m)^\s*(?:static\s+)?constexpr\s+(?:int|unsigned|size_t|uint32_t)\s+\w+\s*=\s*[^;]+;",
        kernel_src,
    )
    body_lines = ["    static " + re.sub(r"^\s*static\s+", "", c.strip()) for c in consts]
    body_lines.extend("    " + d for d in decls)
    cpp = (
        "#include <cstddef>\n#include <cstdint>\n#include <cstdio>\n"
        "struct SmemProbe {\n"
        + "\n".join(body_lines)
        + "\n};\n"
        'int main() { std::printf("%zu\\n", sizeof(SmemProbe)); return 0; }\n'
    )
    exe = compile_cached_cpp(cpp, tag)
    return int(subprocess.check_output([str(exe)], text=True).strip())


def find_local_stack_arrays(kernel_src: str) -> List[str]:
    brace = kernel_src.find("{")
    if brace < 0:
        return []
    body = kernel_src[brace:]
    cleaned: List[str] = []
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
    no_shared = re.sub(r"\bstatic\s+constexpr\b[^;]+;", "", "".join(cleaned))
    arr_pat = re.compile(
        r"(?m)^\s*(?:const\s+|volatile\s+)?(?:unsigned\s+|signed\s+)?"
        r"(?:float|double|int|int8_t|int16_t|int32_t|int64_t|uint8_t|uint16_t|uint32_t|uint64_t|size_t|bool|char|short|long|float2|float4|uint2|uint4)\s+"
        r"([A-Za-z_]\w*\s*\[[^\]]+\](?:\s*\[[^\]]+\])?)\s*(?:=|;|\{)"
    )
    return arr_pat.findall(no_shared)


def static_barrier_lower_bound(kernel_src: str) -> int:
    brace = kernel_src.find("{")
    if brace < 0:
        return 0
    body = kernel_src[brace + 1:-1]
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
    for sm in re.finditer(r"\b__syncthreads\s*\(\s*\)", body):
        pos = sm.start()
        if any(a <= pos < b for a, b in covered):
            continue
        total += 1
    return total


def extract_if_blocks(code: str, cond_regex: str) -> List[Tuple[str, int, int]]:
    out: List[Tuple[str, int, int]] = []
    for m in re.finditer(rf"\bif\s*\(\s*{cond_regex}\s*\)\s*\{{", code):
        lbrace = m.end() - 1
        rbrace = _find_matching(code, lbrace, "{", "}")
        if rbrace > lbrace:
            out.append((code[lbrace:rbrace + 1], m.start(), rbrace + 1))
    return out


def mutate_once(text: str, pattern: str, repl: str, desc: str) -> str:
    out, cnt = re.subn(pattern, repl, text, count=1, flags=re.MULTILINE | re.DOTALL)
    if cnt != 1:
        raise AssertionError(f"Mutant anchor '{desc}' matched {cnt} times (expected 1)")
    return out


# =============================================================================
# Section 2: R1 Static Auditor (MUSA + Host Views) & R3 cdm10a Extract Witness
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
U64_TYPE_RE = re.compile(r"\buint64_t\b|\bunsigned\s+long\s+long\b|\b0ULL\b")


def audit_r1_static(
    u4_src: str,
    no_shfl_hdr_src: Optional[str] = None,
    smem_tag: str = "x7a_route_smem",
) -> List[Tuple[str, str]]:
    """Static audit for Wave X7-A Contract A (`imma_u4_route_top8_batch_kernel`)."""
    errs: List[Tuple[str, str]] = []
    u4_musa = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    u4_host = strip_comments(preprocess_view(u4_src, HOST_FALLBACK_MACROS))

    if not re.search(r'#\s*include\s*["<][^">]*herd_musa_fast_math\.cuh[">]', u4_musa):
        errs.append(("R1_ROUTE_MISSING_FAST_MATH_INCLUDE", 'missing explicit #include "herd_musa_fast_math.cuh"'))

    kdef_musa = extract_definition(u4_musa, ROUTE_KERNEL, required=False)
    if kdef_musa is None:
        return errs + [("R1_ROUTE_KERNEL_MISSING", f"{ROUTE_KERNEL} missing in MUSA view")]

    if "__launch_bounds__(256, 4)" not in kdef_musa:
        errs.append(("R1_ROUTE_LAUNCH_BOUNDS_MISSING", f"{ROUTE_KERNEL} must keep __launch_bounds__(256, 4)"))

    # Transitive callees check: zero shfl/ballot/atomic AND no extra local helpers breaking cdm10a!
    u4_funcs = index_local_functions(u4_musa)
    hdr_funcs = (
        index_local_functions(strip_comments(preprocess_view(no_shfl_hdr_src, MUSA_DEV_MACROS)))
        if no_shfl_hdr_src else {}
    )
    callees = collect_transitive_callees(ROUTE_KERNEL, kdef_musa, u4_funcs, hdr_funcs)

    extra_local = [fn for fn, _ in callees if fn != SORT_HELPER and fn in u4_funcs]
    if extra_local:
        errs.append((
            "R1_ROUTE_EXTRA_HELPER_BREAKS_CDM10A",
            f"{ROUTE_KERNEL} calls extra local helper(s) {extra_local} beyond `{SORT_HELPER}` (breaks cdm10a extraction!)",
        ))

    for fn, body in [(ROUTE_KERNEL, kdef_musa)] + callees:
        if SHFL_RE.search(body):
            errs.append(("R1_ROUTE_SHFL_FORBIDDEN", f"{fn} contains forbidden __shfl* in MUSA view"))
        if BALLOT_RE.search(body):
            errs.append(("R1_ROUTE_BALLOT_FORBIDDEN", f"{fn} contains forbidden __ballot/__all/__any_sync in MUSA view"))
        if ATOMIC_RE.search(body):
            errs.append(("R1_ROUTE_ATOMIC_FORBIDDEN", f"{fn} contains forbidden atomic*() in MUSA view"))

    # Native SFU check + host fallback check
    if SLOW_EXP_RE.search(kdef_musa):
        errs.append(("R1_ROUTE_SLOW_MATH_FORBIDDEN", f"{ROUTE_KERNEL} calls bare expf()/__expf() under __MUSA_ARCH__"))
    if not SFU_EXPF_RE.search(kdef_musa):
        errs.append(("R1_ROUTE_SFU_EXPF_MISSING", f"{ROUTE_KERNEL} must use herd::musa_math::expf_fast under __MUSA_ARCH__"))

    kdef_host = extract_definition(u4_host, ROUTE_KERNEL, required=False)
    if kdef_host is not None and MUSA_INTRINSIC_RE.search(kdef_host):
        errs.append(("R1_ROUTE_HOST_MUSA_LEAK", f"{ROUTE_KERNEL} leaks raw __musa_* intrinsic into host view"))

    # Local stack array check (0 B LMEM)
    local_arrs = find_local_stack_arrays(kdef_musa)
    if local_arrs:
        errs.append(("R1_ROUTE_LOCAL_STACK_ARRAY", f"{ROUTE_KERNEL} declares local stack array(s): {local_arrs}"))

    # 32-bit only: NO uint64_t / 64-bit sort keys or comparisons
    kbody_open = kdef_musa.find("{")
    kbody = kdef_musa[kbody_open:] if kbody_open >= 0 else kdef_musa
    if U64_TYPE_RE.search(kbody):
        errs.append((
            "R1_ROUTE_U64_FORBIDDEN",
            f"{ROUTE_KERNEL} still uses 64-bit uint64_t/0ULL (must use 32-bit uint32_t sortable key table!)",
        ))

    shared_decls = extract_shared_decls(kdef_musa)
    has_u32_256 = any(
        re.search(r"\b(?:uint32_t|unsigned\s+int|unsigned)\s+\w+\s*\[\s*256\s*\]", d)
        for d in shared_decls
    )
    if not has_u32_256:
        errs.append((
            "R1_ROUTE_U32_KEY_TABLE_MISSING",
            f"{ROUTE_KERNEL} must declare a 32-bit 256-entry __shared__ key table (uint32_t ...[256])",
        ))

    # Exact static SMEM via g++ sizeof: must be <= 1,536 B (down from 2,048 B)
    try:
        smem_b = measure_kernel_smem_bytes_gpp(kdef_musa, tag=smem_tag)
    except AssertionError as exc:
        errs.append(("R1_ROUTE_SMEM_PROBE_FAILED", str(exc)))
        smem_b = 0
    if smem_b > ROUTE_SMEM_MAX_B:
        errs.append((
            "R1_ROUTE_SMEM_EXCEEDED",
            f"{ROUTE_KERNEL} static SMEM {smem_b} B > {ROUTE_SMEM_MAX_B} B budget",
        ))
    elif smem_b < ROUTE_SMEM_MIN_B:
        errs.append((
            "R1_ROUTE_SMEM_TOO_SMALL",
            f"{ROUTE_KERNEL} static SMEM {smem_b} B < {ROUTE_SMEM_MIN_B} B (missing 256-entry u32 table?)",
        ))

    # Static barrier budget <= 3 (down from 4)
    bar_lb = static_barrier_lower_bound(kdef_musa)
    if bar_lb > ROUTE_BARRIER_MAX:
        errs.append((
            "R1_ROUTE_BARRIER_BUDGET_EXCEEDED",
            f"{ROUTE_KERNEL} static lower bound {bar_lb} __syncthreads() exceeds <= {ROUTE_BARRIER_MAX}",
        ))
    elif bar_lb < 2:
        errs.append((
            "R1_ROUTE_BARRIER_UNDERCOUNT",
            f"{ROUTE_KERNEL} static lower bound {bar_lb} __syncthreads() < 2 (cannot synchronize 256T rank + 8T softmax)",
        ))

    # Zero Stage-3 global memory reload of input logits (`rl` or row-offset alias such as `lg`)
    hdr = kdef_musa[:kbody_open] if kbody_open >= 0 else ""
    m_rl = re.search(r"const\s+float\s*\*\s*(?:__restrict__\s*)?(\w+)\s*,", hdr)
    rl_names: Set[str] = {m_rl.group(1)} if m_rl else {"rl"}
    for m_alias in re.finditer(
        r"const\s+float\s*\*\s*(\w+)\s*=\s*(" + "|".join(re.escape(x) for x in rl_names) + r")\b",
        kbody,
    ):
        rl_names.add(m_alias.group(1))
    load_pat = re.compile(r"\b(?:" + "|".join(re.escape(x) for x in sorted(rl_names)) + r")\s*\[")
    load_hits = list(load_pat.finditer(kbody))
    first_sync = re.search(r"\b__syncthreads\s*\(\s*\)", kbody)
    if len(load_hits) == 0:
        errs.append(("R1_ROUTE_MISSING_LOGIT_LOAD", f"{ROUTE_KERNEL} never reads input logits {sorted(rl_names)}"))
    else:
        if len(load_hits) > 1:
            errs.append((
                "R1_ROUTE_STAGE3_GLOBAL_RELOAD",
                f"{ROUTE_KERNEL} reads input logits {len(load_hits)} times (must load ONCE in Phase 1, 0 Stage-3 global reloads!)",
            ))
        if first_sync is not None and any(h.start() > first_sync.start() for h in load_hits):
            errs.append((
                "R1_ROUTE_STAGE3_GLOBAL_RELOAD",
                f"{ROUTE_KERNEL} reloads input logits after first __syncthreads() (Stage-3 DRAM reload forbidden!)",
            ))

    # 8-Thread parallel softmax (MUST NOT serialize inside `tid == 0` with 8 scalar stores)
    tid0_blocks = extract_if_blocks(kbody, r"(?:tid|threadIdx\.x)\s*==\s*0u?")
    for blk_txt, _, _ in tid0_blocks:
        if SFU_EXPF_RE.search(blk_txt) or "d_ids[" in blk_txt or "d_wts[" in blk_txt:
            errs.append((
                "R1_ROUTE_SERIAL_SOFTMAX",
                f"{ROUTE_KERNEL} still serializes softmax or d_ids/d_wts writes inside `tid == 0` (must parallelize across tid < 8!)",
            ))
    tid8_blocks = extract_if_blocks(kbody, r"(?:tid|threadIdx\.x)\s*<\s*8u?")
    if not tid8_blocks:
        errs.append((
            "R1_ROUTE_PARALLEL_SOFTMAX_MISSING",
            f"{ROUTE_KERNEL} missing `if (tid < 8)` parallel softmax/store block",
        ))
    else:
        tid8_all = "\n".join(b for b, _, _ in tid8_blocks)
        if not ("d_ids[" in tid8_all and "d_wts[" in tid8_all):
            errs.append((
                "R1_ROUTE_PARALLEL_STORE_MISSING",
                f"{ROUTE_KERNEL} `if (tid < 8)` block(s) must perform parallel coalesced d_ids/d_wts stores",
            ))

    return errs


def verify_r3_cdm10a_standalone_extract(u4_src: str, tag: str = "x7a_cdm10a_probe") -> List[Tuple[str, str]]:
    """Mirror `musa_wave_cdm10a_wo_mulsig_moe_test.py`: extract ONLY `u4_route_float_to_sortable_u32`
    and `imma_u4_route_top8_batch_kernel`, and verify standalone C++20 compilation succeeds.
    """
    u4_host = strip_comments(preprocess_view(u4_src, HOST_FALLBACK_MACROS))
    sort_def = extract_definition(u4_host, SORT_HELPER, required=False)
    kdef = extract_definition(u4_host, ROUTE_KERNEL, required=False)
    if sort_def is None or kdef is None:
        return [("R3_CDM10A_EXTRACT_MISSING", f"missing {SORT_HELPER} or {ROUTE_KERNEL}")]
    probe_cpp = (
        "#include <algorithm>\n#include <cmath>\n#include <cstddef>\n#include <cstdint>\n#include <cstring>\n"
        '#include "herd_musa_fast_math.cuh"\n'
        "#define __global__\n#define __device__\n#define __host__\n#define __forceinline__ inline\n"
        "#define __launch_bounds__(...)\n#define __restrict__ __restrict\n#define __shared__ static\n"
        "using std::expf; using std::fmaxf;\n"
        "static inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }\n"
        "static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }\n"
        "struct dim3 { unsigned x, y, z; };\n"
        "static dim3 blockIdx{0,0,0}, threadIdx{0,0,0};\n"
        "static inline void __syncthreads() {}\n"
        + sort_def + "\n" + kdef + "\n"
        "int main() { return 0; }\n"
    )
    try:
        compile_cached_cpp(probe_cpp, tag)
    except AssertionError as exc:
        return [("R3_CDM10A_STANDALONE_COMPILE_FAIL", str(exc))]
    return []


# =============================================================================
# Section 3: R2 Live 256-Fiber Byte-Level Guarded-SMEM + MMU + 0-ULP Witness
# =============================================================================

FIBER_GUARDED_SMEM_CPP = r'''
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
using std::min;
using std::max;

static inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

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

enum class Phase { ready, barrier, done };
struct Lane {
    ucontext_t ctx{};
    alignas(std::max_align_t) char stack[32768];
    Phase phase = Phase::ready;
    int key = 0;
};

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
            os << "SMEM_OOB_READ(" << label << "+0x" << std::hex << byte_off
               << ", sz=" << std::dec << sz << ", cap=" << cap_bytes << ")";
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
            os << "SMEM_OOB_WRITE(" << label << "+0x" << std::hex << byte_off
               << ", sz=" << std::dec << sz << ", cap=" << cap_bytes << ")";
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
    uint64_t exp_tid_mask = 0ULL;
    bool exp_hi_tid_hit = false;
    int exp_calls = 0;
    std::array<ByteArena, 32> arenas;
    std::array<bool, 32> arena_ready{};

    void reset_all() {
        epoch = 0;
        barrier_count = 0;
        exp_tid_mask = 0ULL;
        exp_hi_tid_hit = false;
        exp_calls = 0;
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

static inline float _qa_traced_expf(float x) {
    if (threadIdx.x < 64u) cta->exp_tid_mask |= (uint64_t(1) << threadIdx.x);
    else cta->exp_hi_tid_hit = true;
    ++cta->exp_calls;
    return herd::musa_math::expf_fast(x);
}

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
    template <typename Idx>
    BPtr operator+(Idx d) const { return {arena, byte_off + int(d) * int(sizeof(T)), logical_end_bytes}; }
    template <typename Idx>
    BRef<T> operator[](Idx d) const { return {arena, byte_off + int(d) * int(sizeof(T)), logical_end_bytes}; }
    BRef<T> operator*() const { return {arena, byte_off, logical_end_bytes}; }
};

template <typename T>
BPtr<T> BRef<T>::operator&() const { return {arena, byte_off, logical_end_bytes}; }

template <typename T, int N>
struct TrackedSmem1D {
    ByteArena* arena;
    int base_bytes;
    TrackedSmem1D(ByteArena* a, int b = 0) : arena(a), base_bytes(b) {}
    template <typename Idx>
    BRef<T> operator[](Idx i) const { return {arena, base_bytes + int(i) * int(sizeof(T)), base_bytes + N * int(sizeof(T))}; }
    operator BPtr<T>() const { return {arena, base_bytes, base_bytes + N * int(sizeof(T))}; }
    template <typename Idx>
    BPtr<T> operator+(Idx d) const { return {arena, base_bytes + int(d) * int(sizeof(T)), base_bytes + N * int(sizeof(T))}; }
};

template <typename T, int M, int N>
struct TrackedSmem2D {
    ByteArena* arena;
    int base_bytes;
    TrackedSmem2D(ByteArena* a, int b = 0) : arena(a), base_bytes(b) {}
    template <typename Idx>
    TrackedSmem1D<T, N> operator[](Idx r) const {
        const int ri = int(r);
        if (ri < 0 || ri >= M) throw std::runtime_error("SMEM_2D_ROW_OOB(" + arena->label + ")");
        return TrackedSmem1D<T, N>(arena, base_bytes + ri * N * int(sizeof(T)));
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

static void lane_entry() {
    try { cta->step(); } catch (...) { cta->error = std::current_exception(); }
    cta->lanes[threadIdx.x].phase = Phase::done;
}

struct CtaObs {
    int barriers = 0;
    uint64_t exp_tid_mask = 0ULL;
    bool exp_hi_tid_hit = false;
    int exp_calls = 0;
};

static CtaObs execute_cta(dim3 bx, std::function<void()> fn, int sched_seed = 0) {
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
    // Adversarial warp & intra-warp execution orders to surface any missing RAW/WAR/WAW barrier!
    static constexpr int kOrders[4][kWarps] = {
        {7, 6, 5, 4, 3, 2, 1, 0},
        {1, 3, 5, 7, 0, 2, 4, 6},
        {0, 7, 1, 6, 2, 5, 3, 4},
        {3, 4, 2, 5, 1, 6, 0, 7},
    };
    for (;;) {
        bool progressed = false;
        const int* order = kOrders[(cta->epoch + sched_seed) & 3];
        const bool rev_lane = (((cta->epoch + sched_seed) & 1) != 0);
        for (int wi = 0; wi < kWarps; ++wi) {
            const int w = order[wi];
            auto* lanes = cta->lanes.data() + w * kWarpSize;
            for (int li = 0; li < kWarpSize; ++li) {
                const int l = rev_lane ? (kWarpSize - 1 - li) : li;
                if (lanes[l].phase != Phase::ready) continue;
                threadIdx.x = unsigned(w * kWarpSize + l);
                require(swapcontext(&cta->host, &lanes[l].ctx) == 0, "swapcontext resume failed");
                if (cta->error) std::rethrow_exception(cta->error);
                progressed = true;
            }
        }
        if (progressed) continue;
        bool all_done = true;
        for (const auto& l : cta->lanes) {
            if (l.phase != Phase::done) { all_done = false; break; }
        }
        if (all_done) {
            return {cta->barrier_count, cta->exp_tid_mask, cta->exp_hi_tid_hit, cta->exp_calls};
        }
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
};

@DEVICE@
'''


def instrument_generic_shared_decls(kernel_src: str) -> str:
    """Rewrite `__shared__` declarations (1D, 2D, scalar, union) into ByteArena trackers."""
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

        m_u = re.match(r"^union\s*\{(.*)\}\s*(\w+)$", decl, flags=re.DOTALL)
        if m_u:
            body_u, uname = m_u.group(1), m_u.group(2)
            members = [x.strip() for x in body_u.split(";") if x.strip()]
            sizes, fields, inits = [], [], []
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

        m2 = re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)\s*\[\s*([^\]]+)\s*\]\s*\[\s*([^\]]+)\s*\]$", decl)
        if m2:
            ty, vname, d1, d2 = m2.group(1).strip(), m2.group(2), m2.group(3), m2.group(4)
            out.append(
                f'TrackedSmem2D<{ty}, ({d1}), ({d2})> {vname}(cta->slot({slot_id}, "{vname}", int(sizeof({ty}) * ({d1}) * ({d2}))));'
            )
            slot_id += 1
            continue

        m1 = re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)\s*\[\s*([^\]]+)\s*\]$", decl)
        if m1:
            ty, vname, d1 = m1.group(1).strip(), m1.group(2), m1.group(3)
            out.append(
                f'TrackedSmem1D<{ty}, ({d1})> {vname}(cta->slot({slot_id}, "{vname}", int(sizeof({ty}) * ({d1}))));'
            )
            slot_id += 1
            continue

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


def build_route_256t_oracle_cpp(u4_src: str) -> str:
    """Compile real `imma_u4_route_top8_batch_kernel` inside 256-fiber Guarded-SMEM + MMU harness."""
    u4_host = strip_comments(preprocess_view(u4_src, HOST_FALLBACK_MACROS))
    sort_def = extract_definition(u4_host, SORT_HELPER)
    kdef = extract_definition(u4_host, ROUTE_KERNEL)

    # Trace every softmax exp call dynamically (proves 8-thread parallel softmax: tid_mask==0xFF, calls==8)
    traced_kdef = re.sub(r"\bherd::musa_math::expf_fast\s*\(", "_qa_traced_expf(", kdef)
    traced_kdef = re.sub(r"(?<![\w:])expf\s*\(", "_qa_traced_expf(", traced_kdef)
    inst_kernel = instrument_generic_shared_decls(traced_kdef)

    dev_code = sort_def + "\n" + inst_kernel

    driver = r'''
// Exact 0-ULP Reference Oracle (matches original Wave L5 / Wave X3 contract bit-for-bit).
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
    AllNegMaxU32ZeroKey,
    NanPosNegPoison,
    ClusterBlock0_7Asc,
    ClusterBlock32_39,
    ClusterBlock248_255Tail,
    CrossWarpTie_31_32_63_64,
    EarlyExitTrap_LastBlockWins,
    EarlyExitTrap_LastBlockTiesFirst,
    DivVsRecipMulTrap,
    SubnormalAndExtremeBoundary,
    RandomMixed,
};

static void fill_row(std::vector<float>& row, int n_expert, DistKind kind, uint32_t seed) {
    row.assign(size_t(n_expert), -10.0f);
    const float pos_qnan = __uint_as_float(0x7fc00000u);
    const float neg_qnan = __uint_as_float(0xffc00000u);
    const float neg_allones_nan = __uint_as_float(0xffffffffu); // sortable u32 == 0u!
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
            for (int i = std::max(0, n_expert - 8); i < n_expert; ++i) row[i] = pos_zero;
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
            row[3 % n_expert] = INFINITY;
            row[100 % n_expert] = 1.0f;
            break;
        case DistKind::AllNegMaxU32ZeroKey:
            std::fill(row.begin(), row.end(), neg_allones_nan);
            break;
        case DistKind::NanPosNegPoison:
            for (int i = 0; i < n_expert; ++i) row[i] = float(int(h32(seed + uint32_t(i)) % 401u) - 200) * 0.05f;
            row[5 % n_expert] = pos_qnan;
            row[42 % n_expert] = neg_qnan;
            if (n_expert > 130) row[130] = pos_qnan;
            if (n_expert > 0) row[n_expert - 1] = neg_allones_nan;
            break;
        case DistKind::ClusterBlock0_7Asc:
            for (int i = 0; i < n_expert; ++i) row[i] = -3.0f;
            for (int k = 0; k < 8 && k < n_expert; ++k) row[k] = 5.0f + float(k) * 0.25f;
            break;
        case DistKind::ClusterBlock32_39:
            for (int i = 0; i < n_expert; ++i) row[i] = -5.0f + float(i % 7) * 0.1f;
            for (int k = 0; k < 8 && (32 + k) < n_expert; ++k) row[32 + k] = 10.8f - float(k) * 0.1f;
            break;
        case DistKind::ClusterBlock248_255Tail:
            for (int i = 0; i < n_expert; ++i) row[i] = -1.0f + float(i) * 0.001f;
            for (int k = 0; k < 8 && (n_expert - 8 + k) >= 0; ++k)
                row[n_expert - 8 + k] = 20.0f + float((k * 3) & 7);
            break;
        case DistKind::CrossWarpTie_31_32_63_64: {
            std::fill(row.begin(), row.end(), -10.0f);
            static constexpr int kTieIdx[] = {
                30, 31, 32, 33, 63, 64, 95, 96, 127, 128, 159, 160, 191, 192, 223, 224
            };
            for (int idx : kTieIdx) {
                if (idx < n_expert) row[idx] = 5.0f;
            }
            break;
        }
        case DistKind::EarlyExitTrap_LastBlockWins:
            for (int i = 0; i < n_expert; ++i) row[i] = -1.0f - float(i) * 0.01f;
            for (int k = 0; k < 8 && (n_expert - 8 + k) >= 0; ++k)
                row[n_expert - 8 + k] = 10.0f + float(k);
            break;
        case DistKind::EarlyExitTrap_LastBlockTiesFirst:
            for (int i = 0; i < n_expert; ++i) row[i] = 9.0f;
            for (int k = 0; k < 4 && k < n_expert; ++k) row[k] = 10.0f;
            for (int k = 0; k < 4 && (n_expert - 4 + k) >= 0; ++k) row[n_expert - 4 + k] = 10.0f;
            break;
        case DistKind::DivVsRecipMulTrap: {
            std::fill(row.begin(), row.end(), -50.0f);
            static constexpr float kVals[8] = {0.0f, -0.3f, -0.7f, -1.1f, -1.5f, -1.9f, -2.3f, -2.7f};
            for (int k = 0; k < 8 && k < n_expert; ++k) row[(k * 29 + 7) % n_expert] = kVals[k];
            break;
        }
        case DistKind::SubnormalAndExtremeBoundary: {
            std::fill(row.begin(), row.end(), -std::numeric_limits<float>::max());
            static constexpr uint32_t kBits[10] = {
                0x80000001u, // -subnormal min
                0x80000000u, // -0.0f
                0x00000000u, // +0.0f
                0x00000001u, // +subnormal min
                0x00000002u, // +2*subnormal min
                0x00800000u, // +FLT_MIN
                0x80800000u, // -FLT_MIN
                0x7f7fffffu, // +FLT_MAX
                0xff7fffffu, // -FLT_MAX
                0x00000003u, // +3*subnormal min
            };
            for (int k = 0; k < 10 && k < n_expert; ++k) row[(k * 23 + 3) % n_expert] = __uint_as_float(kBits[k]);
            break;
        }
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

// Algorithm G CCT Matrix: n_expert in {1,4,8,16,31,32,33,64,128,255,256} x 18 adversarial distributions x rows {1..8}
static constexpr RouteCase kRouteCases[] = {
    {"c01_n1_single_expert_fallback",     1,   1, {DistKind::AllEqualPos}},
    {"c02_n1_all_negmax_u32_zero_key",    1,   1, {DistKind::AllNegMaxU32ZeroKey}},
    {"c03_n4_partial_fallback_mixed",     2,   4, {DistKind::RandomMixed, DistKind::AllNegMaxU32ZeroKey}},
    {"c04_n8_all_negmax_u32_zero_key",    1,   8, {DistKind::AllNegMaxU32ZeroKey}},
    {"c05_n8_div_vs_recip_mul_trap",      1,   8, {DistKind::DivVsRecipMulTrap}},
    {"c06_n16_neg_pos_zero_pair",         2,  16, {DistKind::NegZeroVsPosZero, DistKind::MixedZeroInterleaved}},
    {"c07_n31_subwarp_tail_boundary",     2,  31, {DistKind::ClusterBlock248_255Tail, DistKind::AllNegMaxU32ZeroKey}},
    {"c08_n32_exact_warp_tie",            2,  32, {DistKind::AllEqualPos, DistKind::DivVsRecipMulTrap}},
    {"c09_n33_cross_warp_31_32_boundary", 2,  33, {DistKind::CrossWarpTie_31_32_63_64, DistKind::EarlyExitTrap_LastBlockWins}},
    {"c10_n64_cluster_and_ties",          3,  64, {DistKind::ClusterBlock32_39, DistKind::CrossWarpTie_31_32_63_64, DistKind::EarlyExitTrap_LastBlockTiesFirst}},
    {"c11_n128_rows4_mixed_extremes",     4, 128, {DistKind::ClusterBlock0_7Asc, DistKind::NegZeroVsPosZero, DistKind::NanPosNegPoison, DistKind::SubnormalAndExtremeBoundary}},
    {"c12_n255_tail_mmu_and_zerokey",     3, 255, {DistKind::ClusterBlock248_255Tail, DistKind::AllNegMaxU32ZeroKey, DistKind::CrossWarpTie_31_32_63_64}},
    {"c13_n256_all_equal_pos",            1, 256, {DistKind::AllEqualPos}},
    {"c14_n256_all_equal_neg_zero",       1, 256, {DistKind::AllEqualNegZero}},
    {"c15_n256_neg_zero_vs_pos_zero",     1, 256, {DistKind::NegZeroVsPosZero}},
    {"c16_n256_mixed_zero_interleaved",   1, 256, {DistKind::MixedZeroInterleaved}},
    {"c17_n256_all_neg_inf",              1, 256, {DistKind::AllNegInf}},
    {"c18_n256_extreme_neg_1e30_eq",      1, 256, {DistKind::ExtremeNeg1e30Equal}},
    {"c19_n256_extreme_neg_gap",          1, 256, {DistKind::ExtremeNegGapUnderflow}},
    {"c20_n256_pos_inf_and_floor",        1, 256, {DistKind::PosInfAndFloor}},
    {"c21_n256_all_negmax_u32_zero_key",  1, 256, {DistKind::AllNegMaxU32ZeroKey}},
    {"c22_n256_nan_pos_neg_poison",       1, 256, {DistKind::NanPosNegPoison}},
    {"c23_n256_cross_warp_tie_31_32",     1, 256, {DistKind::CrossWarpTie_31_32_63_64}},
    {"c24_n256_early_exit_last_wins",     1, 256, {DistKind::EarlyExitTrap_LastBlockWins}},
    {"c25_n256_early_exit_ties_first",    1, 256, {DistKind::EarlyExitTrap_LastBlockTiesFirst}},
    {"c26_n256_div_vs_recip_mul_trap",    1, 256, {DistKind::DivVsRecipMulTrap}},
    {"c27_n256_subnormal_extreme",        1, 256, {DistKind::SubnormalAndExtremeBoundary}},
    {"c28_n256_rows8_full_independence",  8, 256, {
        DistKind::ClusterBlock32_39, DistKind::CrossWarpTie_31_32_63_64, DistKind::NegZeroVsPosZero,
        DistKind::EarlyExitTrap_LastBlockWins, DistKind::DivVsRecipMulTrap, DistKind::AllNegMaxU32ZeroKey,
        DistKind::NanPosNegPoison, DistKind::RandomMixed}},
};

static void self_test_oracle_teeth() {
    // 1. Prove DivVsRecipMulTrap genuinely distinguishes `e / denom` from `e * (1.0f / denom)` at 0-ULP!
    std::vector<float> row;
    fill_row(row, 256, DistKind::DivVsRecipMulTrap, 1);
    int32_t ids[8]; float wts_div[8];
    ref_route_top8_row(row.data(), 256, ids, wts_div);
    float se[8];
    for (int j = 0; j < 8; ++j) se[j] = herd::musa_math::expf_fast(row[ids[j]] - row[ids[0]]);
    const float sum = ((se[0] + se[1]) + (se[2] + se[3])) + ((se[4] + se[5]) + (se[6] + se[7]));
    const float denom = fmaxf(sum, 6.103515625e-5f);
    const float inv = 1.0f / denom;
    int diffs = 0;
    for (int j = 0; j < 8; ++j) {
        if (!float_bit_eq(wts_div[j], se[j] * inv)) ++diffs;
    }
    require(diffs > 0, "ORACLE_TOOTH_FAIL: DivVsRecipMulTrap failed to separate e/denom from e*(1/denom)");

    // 2. Prove AllNegMaxU32ZeroKey actually hits sortable u32 == 0u!
    require(ref_sortable_u32(__uint_as_float(0xffffffffu)) == 0u,
            "ORACLE_TOOTH_FAIL: 0xffffffff must map to sortable key 0u");

    // 3. Prove CrossWarpTie_31_32_63_64 selects exact lowest 8 indices across warp boundaries!
    fill_row(row, 256, DistKind::CrossWarpTie_31_32_63_64, 2);
    ref_route_top8_row(row.data(), 256, ids, wts_div);
    static constexpr int32_t kExpCross[8] = {30, 31, 32, 33, 63, 64, 95, 96};
    for (int j = 0; j < 8; ++j) {
        require(ids[j] == kExpCross[j], "ORACLE_TOOTH_FAIL: CrossWarpTie_31_32_63_64 mismatch");
    }

    // 4. Prove Guarded-SMEM catches RAW, WAR, WAW, UNINIT, and DIVERGENT_BARRIER!
    auto expect_throw = [](const char* needle, std::function<void()> body, const char* label) {
        bool caught = false;
        try { execute_cta(dim3(0, 0, 0), std::move(body), 0); }
        catch (const std::exception& ex) {
            if (std::string(ex.what()).find(needle) != std::string::npos) caught = true;
        }
        require(caught, label);
    };
    expect_throw("SMEM_RAW_RACE", []() {
        TrackedSmem1D<uint32_t, 256> s(cta->slot(0, "s", 256 * 4));
        const int tid = int(threadIdx.x);
        s[tid] = uint32_t(tid);
        __syncthreads();
        if (tid == 32) {
            s[0] = 777u;
        } else if (tid == 0) {
            uint32_t v = s[0];
            (void)v;
        }
    }, "ORACLE_TOOTH_FAIL: missed SMEM_RAW_RACE");
    expect_throw("SMEM_WAR_RACE", []() {
        TrackedSmem1D<uint32_t, 256> s(cta->slot(0, "s", 256 * 4));
        const int tid = int(threadIdx.x);
        s[tid] = uint32_t(tid);
        __syncthreads();
        if (tid == 224) {
            uint32_t v = s[0];
            (void)v;
        } else if (tid == 0) {
            s[0] = 999u;
        }
    }, "ORACLE_TOOTH_FAIL: missed SMEM_WAR_RACE");
    expect_throw("SMEM_WAW_RACE", []() {
        TrackedSmem1D<uint32_t, 8> s(cta->slot(0, "s", 8 * 4));
        if (threadIdx.x < 2u) s[0] = threadIdx.x;
    }, "ORACLE_TOOTH_FAIL: missed SMEM_WAW_RACE");
    expect_throw("SMEM_UNINIT_READ", []() {
        TrackedSmem1D<uint32_t, 8> s(cta->slot(0, "s", 8 * 4));
        if (threadIdx.x == 0u) { uint32_t v = s[7]; (void)v; }
    }, "ORACLE_TOOTH_FAIL: missed SMEM_UNINIT_READ");
    expect_throw("DIVERGENT_BARRIER", []() {
        if (threadIdx.x < 128u) { __syncthreads(); }
    }, "ORACLE_TOOTH_FAIL: missed DIVERGENT_BARRIER");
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
    bool parallel_softmax_ok = true;
    uint64_t bad_exp_mask = 0ULL;
    int bad_exp_calls = 0;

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
            CtaObs obs{};
            try {
                obs = execute_cta(dim3(unsigned(r), 1, 1), [&]() {
                    imma_u4_route_top8_batch_kernel(rl_buf.ptr, tc.n_expert, ids_buf.ptr, wts_buf.ptr);
                }, /*sched_seed=*/total_ctas & 3);
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "ROUTE_EXC %s[row=%d]: %s\n", tc.name, r, ex.what());
                ++failures;
                exc_hit = true;
                break;
            }
            ++total_ctas;
            if (obs.barriers > max_barriers) max_barriers = obs.barriers;
            if (obs.barriers < min_barriers) min_barriers = obs.barriers;
            if (obs.exp_tid_mask != 0xFFULL || obs.exp_hi_tid_hit || obs.exp_calls != 8) {
                parallel_softmax_ok = false;
                bad_exp_mask = obs.exp_tid_mask;
                bad_exp_calls = obs.exp_calls;
            }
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

    std::printf("{\"ctas\":%d,\"min_barriers\":%d,\"max_barriers\":%d,\"failures\":%d,\"parallel_softmax\":%d}\n",
                total_ctas, min_barriers, max_barriers, failures, parallel_softmax_ok ? 1 : 0);
    if (failures > 0) return 1;
    if (max_barriers > 3 || min_barriers < 2) {
        std::fprintf(stderr, "R2_ROUTE_BARRIER_BUDGET_EXCEEDED: observed max_barriers=%d min=%d (expected 2..3)\n",
                     max_barriers, min_barriers);
        return 4;
    }
    if (!parallel_softmax_ok) {
        std::fprintf(stderr, "R2_ROUTE_SERIAL_SOFTMAX_DYNAMIC: exp_tid_mask=0x%llx calls=%d (expected mask=0xff, calls=8)\n",
                     static_cast<unsigned long long>(bad_exp_mask), bad_exp_calls);
        return 5;
    }
    return 0;
}
'''
    return FIBER_GUARDED_SMEM_CPP.replace("@DEVICE@", dev_code) + driver


def run_r2_live_oracle(u4_src: str, tag: str = "x7a_route_256t") -> Tuple[int, str, str]:
    exe = compile_cached_cpp(build_route_256t_oracle_cpp(u4_src), tag)
    p = subprocess.run([str(exe)], text=True, capture_output=True, timeout=60)
    return p.returncode, p.stdout, p.stderr


# =============================================================================
# Section 4: R4 Heterogeneous Clean Fixtures (Style A & Style B) + R5 Mutants
# =============================================================================

# Style A: Warp-uniform 3-branch (b < warp_base / b > warp_base / b == warp_base) + 4-way unroll + early exit (1,120 B SMEM, 3 barriers)
CLEAN_U4_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"

__device__ __forceinline__ uint32_t u4_route_float_to_sortable_u32(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__global__ void __launch_bounds__(256, 4)
imma_u4_route_top8_batch_kernel(const float* __restrict__ rl, int n_expert,
                                int32_t* __restrict__ d_ids, float* __restrict__ d_wts) {
    const int tok = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* lg = rl + size_t(tok) * size_t(n_expert);

    __shared__ uint32_t s_u[256];
    __shared__ int32_t s_top_id[8];
    __shared__ float s_top_val[8];
    __shared__ float s_e[8];

    float v0 = -3.4e38f;
    uint32_t u0 = 0u;
    if (tid < n_expert) {
        v0 = lg[tid];
        u0 = u4_route_float_to_sortable_u32(v0);
    }
    s_u[tid] = u0;
    __syncthreads();

    uint32_t rank = 0u;
    if (tid < n_expert) {
        const int warp_base = tid & ~31;
        for (int b = 0; b < 256; b += 32) {
            if (rank >= 8u) break;
            if (b < warp_base) {
                for (int k = 0; k < 32; k += 4) {
                    rank += uint32_t(s_u[b + k + 0] >= u0)
                          + uint32_t(s_u[b + k + 1] >= u0)
                          + uint32_t(s_u[b + k + 2] >= u0)
                          + uint32_t(s_u[b + k + 3] >= u0);
                }
            } else if (b > warp_base) {
                for (int k = 0; k < 32; k += 4) {
                    rank += uint32_t(s_u[b + k + 0] > u0)
                          + uint32_t(s_u[b + k + 1] > u0)
                          + uint32_t(s_u[b + k + 2] > u0)
                          + uint32_t(s_u[b + k + 3] > u0);
                }
            } else {
                for (int k = 0; k < 32; ++k) {
                    const uint32_t sj = s_u[b + k];
                    rank += uint32_t((sj > u0) || (sj == u0 && (b + k) < tid));
                }
            }
        }
        if (rank < 8u) {
            s_top_id[rank] = tid;
            s_top_val[rank] = v0;
        }
    }
    if (tid >= n_expert && tid < 8) {
        s_top_id[tid] = 255;
        s_top_val[tid] = -3.4e38f;
    }
    __syncthreads();

    if (tid < 8) {
#if defined(__MUSA_ARCH__)
        s_e[tid] = herd::musa_math::expf_fast(s_top_val[tid] - s_top_val[0]);
#else
        s_e[tid] = expf(s_top_val[tid] - s_top_val[0]);
#endif
    }
    __syncthreads();

    if (tid < 8) {
        const float sum = ((s_e[0] + s_e[1]) + (s_e[2] + s_e[3]))
                        + ((s_e[4] + s_e[5]) + (s_e[6] + s_e[7]));
        const float denom = fmaxf(sum, 6.103515625e-5f);
        const size_t base_out = size_t(tok) * 8u;
        d_ids[base_out + size_t(tid)] = s_top_id[tid];
        d_wts[base_out + size_t(tid)] = s_e[tid] / denom;
    }
}
#endif
"""

# Style B: Unified branchless rank loop + union-reused SMEM (`s_e` aliases retired `s_u`, 1,088 B SMEM, 3 barriers)
CLEAN_U4_STYLE_B = r"""
#if defined(__MUSA_BUILD__)
#include "herd_musa_fast_math.cuh"

__device__ __forceinline__ uint32_t u4_route_float_to_sortable_u32(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__global__ void __launch_bounds__(256, 4)
imma_u4_route_top8_batch_kernel(const float* __restrict__ rl, int n_expert,
                                int32_t* __restrict__ d_ids, float* __restrict__ d_wts) {
    const int tok = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const size_t row_off = size_t(tok) * size_t(n_expert);

    __shared__ union {
        uint32_t keys[256];
        float exps[8];
    } sm;
    __shared__ int32_t top_i[8];
    __shared__ float top_v[8];

    float val = -3.4e38f;
    uint32_t key = 0u;
    if (tid < n_expert) {
        val = rl[row_off + size_t(tid)];
        key = u4_route_float_to_sortable_u32(val);
    }
    sm.keys[tid] = key;
    __syncthreads();

    if (tid < n_expert) {
        uint32_t r = 0u;
        for (int j = 0; j < 256; ++j) {
            const uint32_t kj = sm.keys[j];
            r += uint32_t((kj > key) || (kj == key && j < tid));
            if (r >= 8u) break;
        }
        if (r < 8u) {
            top_i[r] = tid;
            top_v[r] = val;
        }
    } else if (tid < 8) {
        top_i[tid] = 255;
        top_v[tid] = -3.4e38f;
    }
    __syncthreads();

    if (tid < 8) {
#if defined(__MUSA_ARCH__)
        sm.exps[tid] = herd::musa_math::expf_fast(top_v[tid] - top_v[0]);
#else
        sm.exps[tid] = expf(top_v[tid] - top_v[0]);
#endif
    }
    __syncthreads();

    if (tid < 8) {
        const float s = ((sm.exps[0] + sm.exps[1]) + (sm.exps[2] + sm.exps[3]))
                      + ((sm.exps[4] + sm.exps[5]) + (sm.exps[6] + sm.exps[7]));
        const float denom = fmaxf(s, 6.103515625e-5f);
        const size_t out_off = size_t(tok) * 8u + size_t(tid);
        d_ids[out_off] = top_i[tid];
        d_wts[out_off] = sm.exps[tid] / denom;
    }
}
#endif
"""


# Table-driven scalpel mutants: (id, kind, transform, expected_signature)
#   kind == "static"  -> audit_r1_static must report expected rule ID
#   kind == "runtime" -> run_r2_live_oracle must fail with expected rc/stderr substring
#   kind == "extract" -> verify_r3_cdm10a_standalone_extract must report expected rule ID
SCALPEL_MUTANTS = (
    (
        "M01_left_warp_gt_not_ge",
        "runtime",
        lambda s: mutate_once(
            s,
            r"s_u\[b \+ k \+ 0\] >= u0",
            "s_u[b + k + 0] > u0",
            "M01_left_warp_gt_not_ge",
        ),
        ("nonzero", ("SMEM_WAW_RACE", "ROUTE_ID_MISMATCH")),
    ),
    (
        "M02_recip_mul_breaks_0ulp",
        "runtime",
        lambda s: mutate_once(
            s,
            r"d_wts\[base_out \+ size_t\(tid\)\] = s_e\[tid\] / denom;",
            "d_wts[base_out + size_t(tid)] = s_e[tid] * (1.0f / denom);",
            "M02_recip_mul_breaks_0ulp",
        ),
        ("nonzero", ("ROUTE_WT_MISMATCH",)),
    ),
    (
        "M03_drop_barrier2_after_top8",
        "runtime",
        lambda s: mutate_once(
            s,
            r"(s_top_val\[tid\] = -3\.4e38f;\s*\}\s*)__syncthreads\(\);",
            r"\1/* dropped barrier 2 */",
            "M03_drop_barrier2_after_top8",
        ),
        ("nonzero", ("SMEM_RAW_RACE", "SMEM_UNINIT_READ")),
    ),
    (
        "M04_drop_barrier3_after_exp",
        "runtime",
        lambda s: mutate_once(
            s,
            r"(#endif\s*\}\s*)__syncthreads\(\);",
            r"\1/* dropped barrier 3 */",
            "M04_drop_barrier3_after_exp",
        ),
        ("nonzero", ("SMEM_RAW_RACE", "SMEM_UNINIT_READ")),
    ),
    (
        "M05_drop_small_nexpert_fallback",
        "runtime",
        lambda s: mutate_once(
            s,
            r"if \(tid >= n_expert && tid < 8\) \{[^}]+\}",
            "/* dropped n_expert < 8 fallback */",
            "M05_drop_small_nexpert_fallback",
        ),
        ("nonzero", ("SMEM_UNINIT_READ", "ROUTE_ID_MISMATCH")),
    ),
    (
        "M06_reintroduce_shfl_xor",
        "static",
        lambda s: mutate_once(
            s,
            r"uint32_t rank = 0u;",
            "uint32_t rank = __shfl_xor_sync(0xffffffffu, 0u, 1);",
            "M06_reintroduce_shfl_xor",
        ),
        "R1_ROUTE_SHFL_FORBIDDEN",
    ),
    (
        "M07_reintroduce_u64_smem",
        "static",
        lambda s: mutate_once(
            s,
            r"__shared__ uint32_t s_u\[256\];",
            "__shared__ uint64_t s_u[256];",
            "M07_reintroduce_u64_smem",
        ),
        "R1_ROUTE_U64_FORBIDDEN",
    ),
    (
        "M08_oob_lg255_tail_mmu_sigsegv",
        "runtime",
        lambda s: mutate_once(
            s,
            r"if \(tid < n_expert\) \{\s*v0 = lg\[tid\];",
            "if (tid <= n_expert) {\n        v0 = lg[tid];",
            "M08_oob_lg255_tail_mmu_sigsegv",
        ),
        ("sigsegv", ()),
    ),
    (
        "M09_stage3_global_reload_lg",
        "static",
        lambda s: mutate_once(
            s,
            r"s_top_val\[tid\] - s_top_val\[0\]",
            "lg[s_top_id[tid]] - lg[s_top_id[0]]",
            "M09_stage3_global_reload_lg",
        ),
        "R1_ROUTE_STAGE3_GLOBAL_RELOAD",
    ),
    (
        "M10_serial_tid0_softmax_dynamic",
        "runtime",
        lambda s: mutate_once(
            s,
            r"if \(tid < 8\) \{\s*#if defined\(__MUSA_ARCH__\)\s*s_e\[tid\] = herd::musa_math::expf_fast\([^;]+;\s*#else\s*s_e\[tid\] = expf\([^;]+;\s*#endif\s*\}",
            "if (tid == 0) { for (int j = 0; j < 8; ++j) s_e[j] = expf(s_top_val[j] - s_top_val[0]); }",
            "M10_serial_tid0_softmax_dynamic",
        ),
        ("nonzero", ("R2_ROUTE_SERIAL_SOFTMAX_DYNAMIC",)),
    ),
    (
        "M11_extra_helper_breaks_cdm10a",
        "extract",
        lambda s: mutate_once(
            s,
            r"__device__ __forceinline__ uint32_t u4_route_float_to_sortable_u32",
            "__device__ __forceinline__ float _extra_x7a_helper(float x) {\n    return x;\n}\n\n"
            "__device__ __forceinline__ uint32_t u4_route_float_to_sortable_u32",
            "M11_add_helper",
        ).replace("v0 = lg[tid];", "v0 = _extra_x7a_helper(lg[tid]);", 1),
        "R3_CDM10A_STANDALONE_COMPILE_FAIL",
    ),
    (
        "M12_oob_write_dids_tail_mmu_sigsegv",
        "runtime",
        lambda s: mutate_once(
            s,
            r"d_ids\[base_out \+ size_t\(tid\)\] = s_top_id\[tid\];",
            "d_ids[base_out + size_t(tid)] = s_top_id[tid];\n"
            "        if (tid == 7) d_ids[base_out + 8u] = 0;",
            "M12_oob_write_dids_tail_mmu_sigsegv",
        ),
        ("sigsegv", ()),
    ),
)


# =============================================================================
# Section 5: Unittest Entry Points
# =============================================================================

class WaveX7ARouteTop8Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.u4_src = U4_HIP.read_text(encoding="utf-8")
        cls.no_shfl_src = NO_SHFL_HDR.read_text(encoding="utf-8") if NO_SHFL_HDR.exists() else None

    def test_01_r1_static_no64_no_reload_smem_barriers(self) -> None:
        """R1: Live imma_u4_experts.hip meets 32-bit rank-count, <=1536B SMEM, <=3 barriers, 0 reload, 8T softmax."""
        errs = audit_r1_static(self.u4_src, self.no_shfl_src, smem_tag="x7a_live_smem")
        self.assertEqual(
            errs,
            [],
            f"R1 static audit failed on live {U4_HIP.name}:\n"
            + "\n".join(f"  - [{r}] {m}" for r, m in errs),
        )

    def test_02_r2_live_256fiber_guarded_smem_0ulp_cct(self) -> None:
        """R2: Live 256-fiber Guarded-SMEM + MMU tail-guard 0-ULP CCT matrix + dynamic barriers<=3 + 8T softmax."""
        rc, out, err = run_r2_live_oracle(self.u4_src, tag="x7a_live_256t")
        self.assertEqual(
            rc,
            0,
            f"R2 live 256-fiber 0-ULP oracle failed (rc={rc}):\nSTDOUT: {out}\nSTDERR: {err}",
        )
        summary = json.loads(out.strip().splitlines()[-1])
        self.assertEqual(summary["failures"], 0)
        self.assertLessEqual(summary["max_barriers"], ROUTE_BARRIER_MAX)
        self.assertEqual(summary["parallel_softmax"], 1)
        self.assertGreaterEqual(summary["ctas"], 45)

    def test_03_r3_cdm10a_standalone_extract_compat(self) -> None:
        """R3: Standalone cdm10a extraction (only u4_route_float_to_sortable_u32 + kernel) compiles cleanly."""
        errs = verify_r3_cdm10a_standalone_extract(self.u4_src, tag="x7a_live_cdm10a")
        self.assertEqual(
            errs,
            [],
            "R3 cdm10a standalone extraction failed:\n" + "\n".join(f"  - [{r}] {m}" for r, m in errs),
        )

    def test_04_r4_heterogeneous_clean_fixtures_zero_fp(self) -> None:
        """R4: Two heterogeneous clean implementations pass R1 + R2 + R3 with 0 false positives."""
        for label, src in (("style_a", CLEAN_U4_STYLE_A), ("style_b", CLEAN_U4_STYLE_B)):
            with self.subTest(fixture=label):
                errs = audit_r1_static(src, self.no_shfl_src, smem_tag=f"x7a_clean_{label}_smem")
                self.assertEqual(errs, [], f"False positive in R1 for {label}: {errs}")
                rc, out, err = run_r2_live_oracle(src, tag=f"x7a_clean_{label}_256t")
                self.assertEqual(rc, 0, f"False positive in R2 for {label} (rc={rc}):\n{out}\n{err}")
                ext_errs = verify_r3_cdm10a_standalone_extract(src, tag=f"x7a_clean_{label}_cdm10a")
                self.assertEqual(ext_errs, [], f"False positive in R3 for {label}: {ext_errs}")

    def test_05_r5_adversarial_scalpel_mutants(self) -> None:
        """R5: All 12 single-fault scalpel mutants are killed with exact expected rule/runtime signature."""
        for mid, kind, fn, expected in SCALPEL_MUTANTS:
            with self.subTest(mutant=mid):
                mut_src = fn(CLEAN_U4_STYLE_A)
                if kind == "static":
                    errs = audit_r1_static(mut_src, self.no_shfl_src, smem_tag=f"x7a_mut_{mid}_smem")
                    rules = {r for r, _ in errs}
                    self.assertIn(
                        expected,
                        rules,
                        f"Mutant {mid} survived static audit or wrong rule! got={errs}, expected={expected}",
                    )
                elif kind == "extract":
                    errs = verify_r3_cdm10a_standalone_extract(mut_src, tag=f"x7a_mut_{mid}_cdm10a")
                    rules = {r for r, _ in errs}
                    self.assertIn(
                        expected,
                        rules,
                        f"Mutant {mid} survived cdm10a extract probe! got={errs}, expected={expected}",
                    )
                elif kind == "runtime":
                    mode, needles = expected
                    rc, out, err = run_r2_live_oracle(mut_src, tag=f"x7a_mut_{mid}_256t")
                    if mode == "sigsegv":
                        self.assertNotEqual(rc, 0, f"Mutant {mid} did NOT fault under MMU tail guard! out={out}")
                        self.assertIn(
                            rc,
                            (-11, 139, -7, 135, -6, 134),
                            f"Mutant {mid} expected hardware MMU signal, got rc={rc}, stderr={err}",
                        )
                    else:
                        self.assertNotEqual(rc, 0, f"Mutant {mid} survived R2 runtime oracle! out={out}")
                        combined = out + "\n" + err
                        self.assertTrue(
                            any(nd in combined for nd in needles),
                            f"Mutant {mid} failed for wrong reason (rc={rc}): expected one of {needles}, got:\n{combined}",
                        )
                else:
                    self.fail(f"Unknown mutant kind: {kind}")


if __name__ == "__main__":
    unittest.main()
