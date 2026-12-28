#!/usr/bin/env python3
"""
Wave X8-D Independent Adversarial TDD Suite:
  1. R1_WO_PERHEAD128_DEFAULT_ON_FAIL_CLOSED
     - Real C++20 subprocess matrix against `musa_wo_perhead128_enabled`
       (`features/leapquant-v3/src/seams_qwen4.cpp`) and `q4_wo_perhead128_enabled`
       (`features/turboquant-kv/src/seams_cuda.cpp`):
         unset / "" / "1" -> true; "0" -> false; invalid -> SIGABRT (fail-closed).
  2. R2_OV_FP16_SCAN_DEFERRED_QG_OFFSET_0ULP
     - Static audit (`__MUSA_ARCH__=210` & host views):
       * `Fp16ScanSmem` <= 2,960 B, ZERO `uint64_t`/pointer stash in SMEM (mcc 4.3.0 addrspace(1) law).
       * `ov_fp16_seqs4_scan_kernel<true>` forwards raw kernel args `qg_gate` & `ph128_out`
         directly without pre-deriving `qg_gate + ...` or ternary `do_ph128 ? ph128_out : nullptr`.
       * `ov_fp16_seqs4_scan_kernel<false>` preserves `nullptr, nullptr, 0, 0`.
       * `ov_fp16_dense_window_kernel` & `ov_fp16_selected_kernel` also forward raw `qg_gate`
         (ZERO double-offset bug when `row_idx > 0`!).
       * `ov_fp16_scan_core` defers `qg_gate` row offset (`sm.s_args.ph128_row_idx * heads * 512`)
         and `ph128_total_rows > 0` guard to the post-loop epilogue.
     - Live 128-fiber C++20 ucontext execution with hardware MMU `PROT_NONE` guard pages on
       `qg_gate` and `ph128_out` across `seqs4<true>`, `dense_window<true>`, and `selected<true>`
       (CCT matrix over `row_idx > 0`, `first_tok > 0`, `heads in {8, 16}`, `ph128_total_rows == 0`,
       `ph128_out == nullptr`, and all-zero `am == 0` inputs), asserting 0-ULP bit-exactness.
  3. R3_PREP_WINDOW_IDX_K_SMEM_STASH_0ULP
     - Static audit:
       * `Q4PrepFp16Smem` strictly 1,056 B (+0 B SMEM), ZERO pointer/inttoptr stash in SMEM.
       * `q4_prep_fp16_body<3>` guards `sm.sv[itid] = m * m` with `itid < kIdxDim` so
         `tid = 128..255` cannot clobber `sm.sv[128..255]`.
       * `q4_prep_fp16_window_musa_kernel` stashes integer loop scalars in `sm.sv[128..]`
         with convergent sync and preserves `q4_prep_fp16_body<1/2/3/4>` & loop barrier.
     - Live 256-fiber C++20 ucontext execution of real `q4_prep_fp16_body` +
       `q4_prep_fp16_window_musa_kernel<16, 2>` with SMEM tail-sentinel clobber detection,
       convergent barrier enforcement, and 0-ULP bit-exact check across `rows in {1, 2, 4, 8}`,
       `idx_block = 4` boundary crossings, ring wrap-around, `at != nullptr / nullptr`,
       `idx_k_norm == nullptr`, plus smoke checks on `MODE 1/2/4`.
  4. R4_ADVERSARIAL_SINGLE_FAULT_MUTANTS
     - Closed-loop Meta-QA: verifies an independent golden reference patch passes R1+R2+R3 with
       ZERO false positives, then verifies 9 scalpel single-fault mutants are 100% killed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import pathlib
import re
import signal
import subprocess
import sys
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Tuple


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_QWEN4_PATH = REPO_ROOT / "features" / "leapquant-v3" / "src" / "seams_qwen4.cpp"
SEAMS_CUDA_PATH = REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp"
QSA_FP16_HIP_PATH = REPO_ROOT / "features" / "turboquant-kv" / "src" / "qsa_fp16_musa.hip"

ORDERED_REQS = (
    "R1_WO_PERHEAD128_DEFAULT_ON_FAIL_CLOSED",
    "R2_OV_FP16_SCAN_DEFERRED_QG_OFFSET_0ULP",
    "R3_PREP_WINDOW_IDX_K_SMEM_STASH_0ULP",
    "R4_ADVERSARIAL_SINGLE_FAULT_MUTANTS",
)

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x8d_qsa_vgpr64_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)

SCAN_SMEM_MAX_B = 2960
PREP_SMEM_EXACT_B = 1056


# =============================================================================
# Section 1: C++ Preprocessor Slicer, Comment Stripper & Extraction Helpers
# =============================================================================

def strip_comments(src: str) -> str:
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


def _eval_pp_expr(expr: str, defs: Dict[str, Optional[int]]) -> Optional[bool]:
    s = strip_comments(expr).strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        if name not in defs:
            return " None "
        return " 1 " if defs[name] is not None else " 0 "

    s = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)", repl_defined, s)
    for name, val in defs.items():
        if val is not None:
            s = re.sub(rf"\b{re.escape(name)}\b", str(val), s)
    s = re.sub(r"\b&&\b|&&", " and ", s)
    s = re.sub(r"\b\|\|\b|\|\|", " or ", s)
    s = re.sub(r"!(?!=)", " not ", s)
    if "None" in s:
        return None
    if re.search(r"\b[A-Za-z_]\w*\b", re.sub(r"\b(and|or|not|True|False)\b", "", s)):
        return None
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return None


def preprocess_view(src: str, defs: Dict[str, Optional[int]]) -> str:
    """Resolve #if/#ifdef/#elif/#else/#endif for known macros; keep unknown branches."""
    out: List[str] = []
    # stack entries: (parent_active, branch_taken, cur_active, known)
    stack: List[Tuple[bool, bool, bool, bool]] = []
    for raw_line in src.splitlines(keepends=True):
        s = raw_line.lstrip()
        parent_active = stack[-1][2] if stack else True
        if s.startswith("#"):
            m_ifdef = re.match(r"#\s*if(n)?def\s+(\w+)", s)
            m_if = re.match(r"#\s*if\b(.*)", s)
            m_elif = re.match(r"#\s*elif\b(.*)", s)
            m_else = re.match(r"#\s*else\b", s)
            m_endif = re.match(r"#\s*endif\b", s)
            if m_ifdef:
                neg = bool(m_ifdef.group(1))
                mac = m_ifdef.group(2)
                if mac in defs:
                    cond = (defs[mac] is not None) ^ neg
                    act = parent_active and cond
                    stack.append((parent_active, cond, act, True))
                else:
                    stack.append((parent_active, False, parent_active, False))
                    if parent_active:
                        out.append(raw_line)
                continue
            if m_if:
                val = _eval_pp_expr(m_if.group(1), defs)
                if val is not None:
                    act = parent_active and val
                    stack.append((parent_active, val, act, True))
                else:
                    stack.append((parent_active, False, parent_active, False))
                    if parent_active:
                        out.append(raw_line)
                continue
            if m_elif and stack:
                p_act, taken, _, known = stack.pop()
                if known:
                    if taken:
                        stack.append((p_act, True, False, True))
                    else:
                        val = _eval_pp_expr(m_elif.group(1), defs)
                        if val is None:
                            stack.append((p_act, False, p_act, False))
                            if p_act:
                                out.append(raw_line)
                        else:
                            stack.append((p_act, val, p_act and val, True))
                else:
                    stack.append((p_act, False, p_act, False))
                    if p_act:
                        out.append(raw_line)
                continue
            if m_else and stack:
                p_act, taken, _, known = stack.pop()
                if known:
                    stack.append((p_act, True, p_act and (not taken), True))
                else:
                    stack.append((p_act, False, p_act, False))
                    if p_act:
                        out.append(raw_line)
                continue
            if m_endif and stack:
                p_act, _, _, known = stack.pop()
                if not known and p_act:
                    out.append(raw_line)
                continue
        if parent_active:
            out.append(raw_line)
    return "".join(out)


MUSA_DEV_DEFS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": 1,
    "__MUSA_ARCH__": 210,
    "__CUDA_ARCH__": None,
}
HOST_CPU_DEFS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": None,
    "__MUSA_ARCH__": None,
    "__CUDA_ARCH__": None,
}
MUSA_HOST_DEFS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": 1,
    "__MUSA_ARCH__": None,
    "__CUDA_ARCH__": None,
}


def find_matching(text: str, pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = pos
    n = len(text)
    while i < n:
        c = text[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if text[i] == "\\":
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
            if depth == 0:
                return i
        i += 1
    return -1


@dataclasses.dataclass
class FuncSpan:
    name: str
    full: str
    header: str
    params: str
    body: str
    start: int
    end: int


def extract_function(src: str, name: str, required: bool = True) -> Optional[FuncSpan]:
    """Extract a C++/HIP function or template function definition by name."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lparen = m.end() - 1
        rparen = find_matching(src, lparen, "(", ")")
        if rparen < 0:
            continue
        # Scan qualifiers (const/noexcept/attributes) between ')' and '{' or ';'
        j = rparen + 1
        n = len(src)
        while j < n and src[j] not in "{;":
            j += 1
        if j >= n or src[j] != "{":
            continue
        # Verify preceding token looks like a declaration/return type (not a call/if/while)
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix_line = src[line_start : m.start()].strip()
        if prefix_line.endswith((".", "->", "=", "+", "-", ",", "(", ":", "return")):
            continue
        # Walk backwards to capture template<...> and __global__/__device__ qualifiers
        decl_start = line_start
        while decl_start > 0:
            prev_nl = src.rfind("\n", 0, decl_start - 1)
            prev_line = src[prev_nl + 1 : decl_start].strip()
            if (
                prev_line == ""
                or prev_line.startswith("//")
                or prev_line.startswith("#")
                or prev_line.endswith(";")
                or prev_line.endswith("}")
                or prev_line.endswith("{")
            ):
                break
            decl_start = prev_nl + 1
        rbrace = find_matching(src, j, "{", "}")
        if rbrace < 0:
            continue
        full = src[decl_start : rbrace + 1]
        header = src[decl_start : j].strip()
        params = src[lparen + 1 : rparen]
        body = src[j + 1 : rbrace]
        return FuncSpan(name=name, full=full, header=header, params=params, body=body, start=decl_start, end=rbrace + 1)
    if required:
        raise AssertionError(f"Function definition `{name}` not found")
    return None


def extract_struct(src: str, name: str, required: bool = True) -> Optional[str]:
    m = re.search(rf"\bstruct\s+{re.escape(name)}\s*\{{", src)
    if not m:
        if required:
            raise AssertionError(f"struct `{name}` not found")
        return None
    lbrace = m.end() - 1
    rbrace = find_matching(src, lbrace, "{", "}")
    if rbrace < 0:
        raise AssertionError(f"Unclosed struct `{name}`")
    semi = src.find(";", rbrace)
    return src[m.start() : semi + 1]


def split_top_args(arg_str: str) -> List[str]:
    args: List[str] = []
    cur: List[str] = []
    p = b = a = 0
    i = 0
    n = len(arg_str)
    while i < n:
        c = arg_str[i]
        if c in ('"', "'"):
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
            p += 1
        elif c == ")":
            p -= 1
        elif c == "{":
            b += 1
        elif c == "}":
            b -= 1
        elif c == "<":
            a += 1
        elif c == ">" and a > 0:
            a -= 1
        elif c == "," and p == 0 and b == 0 and a == 0:
            args.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(c)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


def extract_call_args(body: str, fn_pattern: str) -> List[Tuple[str, List[str], int]]:
    hits: List[Tuple[str, List[str], int]] = []
    for m in re.finditer(fn_pattern, body):
        lparen = body.find("(", m.end() - 1)
        if lparen < 0:
            continue
        rparen = find_matching(body, lparen, "(", ")")
        if rparen < 0:
            continue
        raw = body[lparen + 1 : rparen]
        hits.append((m.group(0), split_top_args(raw), m.start()))
    return hits


def extract_balanced_if(body: str, cond_re: str) -> Optional[Tuple[str, str, int, int]]:
    for m in re.finditer(r"\bif\s*(?:constexpr\s*)?\(", body):
        lp = m.end() - 1
        rp = find_matching(body, lp, "(", ")")
        if rp < 0:
            continue
        cond = body[lp + 1 : rp]
        if not re.search(cond_re, cond):
            continue
        lb = body.find("{", rp + 1)
        if lb < 0:
            continue
        rb = find_matching(body, lb, "{", "}")
        if rb < 0:
            continue
        return cond, body[lb + 1 : rb], m.start(), rb + 1
    return None


def compile_cached_cpp(cpp_code: str, tag: str, std: str = "c++20") -> pathlib.Path:
    h = hashlib.sha256(cpp_code.encode("utf-8")).hexdigest()[:16]
    bin_path = BUILD_CACHE / f"{tag}_{h}"
    if bin_path.exists():
        return bin_path
    src_path = BUILD_CACHE / f"{tag}_{h}.cpp"
    tmp_bin = BUILD_CACHE / f"{tag}_{h}.{os.getpid()}.tmp"
    src_path.write_text(cpp_code, encoding="utf-8")
    cmd = [
        "g++", f"-std={std}", "-O2", "-Wno-unused-function", "-Wno-unused-variable",
        str(src_path), "-o", str(tmp_bin), "-lm",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(
            f"g++ compile failed for `{tag}` (rc={res.returncode}):\n{res.stderr}\n--- SOURCE ({src_path}) ---"
        )
    os.replace(tmp_bin, bin_path)
    return bin_path


# =============================================================================
# Section 2: Static Contract Auditors (R1, R2, R3)
# =============================================================================

SHFL_RE = re.compile(r"\b__shfl\w*\s*\(")
BALLOT_RE = re.compile(r"\b__(?:ballot|all|any)(?:_sync)?\s*\(")
ATOMIC_RE = re.compile(r"\batomic[A-Z]\w*\s*\(")


def has_forbidden_inttoptr(body: str) -> bool:
    """Detect mcc 4.3.0 addrspace(1) violations: pointer->int64 stash or int64/SMEM-scalar->pointer cast."""
    # 1. Casting any pointer into uintptr_t/uint64_t/int64_t (ptrtoint)
    if re.search(r"reinterpret_cast\s*<\s*(?:uintptr_t|uint64_t|int64_t|unsigned\s+long\s+long|long\s+long)\s*>\s*\(", body):
        return True
    # 2. Casting an integer/SMEM-scalar value directly into a pointer (inttoptr), while allowing
    #    ordinary pointer casts such as `reinterpret_cast<const float4*>(qg_base + offset)` or `&sm.sv[128]`.
    for m in re.finditer(r"reinterpret_cast\s*<\s*[^<>]*\*\s*>\s*\(", body):
        lp = m.end() - 1
        rp = find_matching(body, lp, "(", ")")
        if rp < 0:
            continue
        expr = body[lp + 1 : rp].strip()
        # Ordinary pointer arithmetic (`ptr + ...`, `&sm.sv[...]`) is not inttoptr
        if expr.startswith("&") or re.search(r"\b(?:base_u8|qg_ptr|qg_gate\w*|ph_ptr|ph128_out|out_row|out_h|q_row|kc|vc|rec)\s*[+-]", expr):
            continue
        if re.search(r"\b(?:uint64_t|int64_t|uintptr_t|ld_i64|s_u64|u64|s_args\.\w+ptr\w*)\b", expr):
            return True
    return False


def find_loop_tail_sync_span(k_body: str) -> Optional[Tuple[int, int]]:
    """Locate `if (<cond containing t + 1 < ...>) {? __syncthreads(); }?` with balanced parens."""
    for m in re.finditer(r"\bif\s*\(", k_body):
        lp = m.end() - 1
        rp = find_matching(k_body, lp, "(", ")")
        if rp < 0:
            continue
        cond = k_body[lp + 1 : rp]
        if not re.search(r"\bt\s*\+\s*1\s*<", cond):
            continue
        tail = k_body[rp + 1 :]
        ms = re.match(r"\s*(?:\{\s*__syncthreads\s*\(\s*\)\s*;\s*\}|__syncthreads\s*\(\s*\)\s*;)", tail)
        if ms:
            return m.start(), rp + 1 + ms.end()
    return None


def audit_r1_env_static(seams_qwen4_src: str, seams_cuda_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    for label, src, fn_name in (
        ("seams_qwen4.cpp", seams_qwen4_src, "musa_wo_perhead128_enabled"),
        ("seams_cuda.cpp", seams_cuda_src, "q4_wo_perhead128_enabled"),
    ):
        musa_view = strip_comments(preprocess_view(src, MUSA_HOST_DEFS))
        fn = extract_function(musa_view, fn_name, required=False)
        if fn is None:
            errs.append((f"R1_ENV_FN_MISSING_{fn_name}", f"{label}: `{fn_name}` missing in __MUSA_BUILD__ view"))
            continue
        if '"HERD_MUSA_WO_PERHEAD128"' not in fn.body:
            errs.append((f"R1_ENV_NAME_MISSING_{fn_name}", f"{label}: `{fn_name}` does not read HERD_MUSA_WO_PERHEAD128"))
        if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", fn.body):
            errs.append((f"R1_ENV_NO_ABORT_{fn_name}", f"{label}: `{fn_name}` missing fail-closed std::abort()"))
    return errs


def measure_structs_sizeof(hip_src: str) -> Tuple[int, int]:
    """Compile a tiny C++20 probe to measure exact sizeof(Fp16ScanSmem) and sizeof(Q4PrepFp16Smem)."""
    clean = strip_comments(preprocess_view(hip_src, HOST_CPU_DEFS))
    s_prep = extract_struct(clean, "Q4PrepFp16Smem")
    s_scan = extract_struct(clean, "Fp16ScanSmem")
    probe = f"""
#include <cstdint>
#include <cstdio>
struct float2 {{ float x, y; }};
struct uint4 {{ uint32_t x, y, z, w; }};
constexpr int kHeadDim = 256;
constexpr int kTileKeys = 16;
{s_prep}
{s_scan}
int main() {{
    std::printf("%zu %zu\\n", sizeof(Q4PrepFp16Smem), sizeof(Fp16ScanSmem));
    return 0;
}}
"""
    exe = compile_cached_cpp(probe, "x8d_sizeof_probe")
    out = subprocess.check_output([str(exe)], text=True).strip().split()
    return int(out[0]), int(out[1])


def audit_r2_ov_fp16_scan_static(hip_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    musa_view = strip_comments(preprocess_view(hip_src, MUSA_DEV_DEFS))

    # 1. Exact sizeof(Fp16ScanSmem) <= 2,960 B & ZERO uint64_t / pointer stash in SMEM (mcc 4.3.0 law)
    try:
        _, scan_smem_b = measure_structs_sizeof(hip_src)
    except AssertionError as exc:
        return [("R2_SCAN_SIZEOF_PROBE_FAILED", str(exc))]
    if scan_smem_b > SCAN_SMEM_MAX_B:
        errs.append(("R2_SCAN_SMEM_EXCEEDED", f"sizeof(Fp16ScanSmem)={scan_smem_b} B > {SCAN_SMEM_MAX_B} B"))

    s_scan = extract_struct(musa_view, "Fp16ScanSmem", required=False)
    if s_scan is None:
        errs.append(("R2_SCAN_SMEM_MISSING", "struct Fp16ScanSmem missing"))
    else:
        if re.search(r"\b(?:uint64_t|int64_t|uintptr_t|intptr_t|size_t)\b", s_scan) or "*" in s_scan:
            errs.append((
                "R2_SCAN_SMEM_PTR_STASH_FORBIDDEN",
                "Fp16ScanSmem must NOT store pointers or 64-bit pointer integers (mcc 4.3.0 addrspace(1) law!)",
            ))

    # 2. Extract scan_core + all 3 wrapper kernels
    scan_core = extract_function(musa_view, "ov_fp16_scan_core", required=False)
    seqs4_scan = extract_function(musa_view, "ov_fp16_seqs4_scan_kernel", required=False)
    dense_win = extract_function(musa_view, "ov_fp16_dense_window_kernel", required=False)
    selected_k = extract_function(musa_view, "ov_fp16_selected_kernel", required=False)

    for label, fn in (
        ("ov_fp16_scan_core", scan_core),
        ("ov_fp16_seqs4_scan_kernel", seqs4_scan),
        ("ov_fp16_dense_window_kernel", dense_win),
        ("ov_fp16_selected_kernel", selected_k),
    ):
        if fn is None:
            errs.append(("R2_KERNEL_MISSING", f"{label} missing in __MUSA_ARCH__ view"))
            continue
        if SHFL_RE.search(fn.body):
            errs.append(("R2_SHFL_FORBIDDEN", f"{label} contains forbidden __shfl*"))
        if BALLOT_RE.search(fn.body):
            errs.append(("R2_BALLOT_FORBIDDEN", f"{label} contains forbidden __ballot/__all/__any"))
        if ATOMIC_RE.search(fn.body):
            errs.append(("R2_ATOMIC_FORBIDDEN", f"{label} contains forbidden atomic*()"))
        if has_forbidden_inttoptr(fn.body):
            errs.append(("R2_INTTOPTR_FORBIDDEN", f"{label} reconstructs global pointer from SMEM/int64"))

    if not (scan_core and seqs4_scan and dense_win and selected_k):
        return errs

    # 3. `ov_fp16_seqs4_scan_kernel`: <true> MUST forward raw `qg_gate` & `ph128_out` without pre-offset/ternary
    if_direct = extract_balanced_if(seqs4_scan.body, r"\bDirectSplit1\b")
    if if_direct is None:
        errs.append(("R2_SEQS4_MISSING_DIRECTSPLIT1_IF", "ov_fp16_seqs4_scan_kernel missing `if constexpr (DirectSplit1)`"))
    else:
        _, then_blk, _, then_end = if_direct
        else_tail = seqs4_scan.body[then_end:]
        # <true> branch must NOT pre-offset qg_gate or ternary-mask ph128_out before calling scan_core
        if re.search(r"\bqg_gate\s*\+", then_blk):
            errs.append((
                "R2_SEQS4_PREOFFSET_QG_FORBIDDEN",
                "ov_fp16_seqs4_scan_kernel<true> still derives `qg_gate + ...` before K/V loop (VGPR>64 bloat / double-offset!)",
            ))
        if re.search(r"\?\s*ph128_out\s*:\s*nullptr", then_blk):
            errs.append((
                "R2_SEQS4_TERNARY_PH128_FORBIDDEN",
                "ov_fp16_seqs4_scan_kernel<true> still ternary-selects `do_ph128 ? ph128_out : nullptr` before loop!",
            ))
        t_calls = extract_call_args(then_blk, r"\bov_fp16_scan_core\s*<\s*false\s*,\s*true\s*>")
        if len(t_calls) != 1 or len(t_calls[0][1]) < 19:
            errs.append(("R2_SEQS4_TRUE_CALL_BAD", "ov_fp16_seqs4_scan_kernel<true> missing 19-arg ov_fp16_scan_core<false, true> call"))
        else:
            args = t_calls[0][1]
            # Args [15]=qg_gate_base, [16]=ph128_out, [17]=ph128_total_rows, [18]=row_idx
            if args[15].strip() != "qg_gate":
                errs.append((
                    "R2_SEQS4_QG_ARG_NOT_RAW",
                    f"ov_fp16_seqs4_scan_kernel<true> arg[15] must pass raw `qg_gate`, got `{args[15]}`",
                ))
            if args[16].strip() != "ph128_out":
                errs.append((
                    "R2_SEQS4_PH128_ARG_NOT_RAW",
                    f"ov_fp16_seqs4_scan_kernel<true> arg[16] must pass raw `ph128_out`, got `{args[16]}`",
                ))
            if args[17].strip() != "ph128_total_rows":
                errs.append((
                    "R2_SEQS4_TOTAL_ROWS_NOT_RAW",
                    f"ov_fp16_seqs4_scan_kernel<true> arg[17] must pass raw `ph128_total_rows`, got `{args[17]}`",
                ))

        # <false> branch must keep nullptr, nullptr, 0, 0
        f_calls = extract_call_args(else_tail, r"\bov_fp16_scan_core\s*<\s*false\s*,\s*false\s*>")
        if len(f_calls) != 1 or len(f_calls[0][1]) < 19:
            errs.append(("R2_SEQS4_FALSE_CALL_BAD", "ov_fp16_seqs4_scan_kernel<false> missing 19-arg call"))
        else:
            fargs = [a.strip() for a in f_calls[0][1][15:19]]
            if fargs != ["nullptr", "nullptr", "0", "0"]:
                errs.append((
                    "R2_SEQS4_FALSE_LEAKS_PH128",
                    f"ov_fp16_seqs4_scan_kernel<false> must keep `nullptr, nullptr, 0, 0`, got {fargs}",
                ))

    # 4. `dense_window` & `selected` MUST also pass raw `qg_gate` (NO double-offset with scan_core!)
    for kname, kfn, tpat in (
        ("ov_fp16_dense_window_kernel", dense_win, r"\bov_fp16_scan_core\s*<\s*false\s*,\s*DirectSplit1\s*>"),
        ("ov_fp16_selected_kernel", selected_k, r"\bov_fp16_scan_core\s*<\s*true\s*,\s*DirectSplit1\s*>"),
    ):
        calls = extract_call_args(kfn.body, tpat)
        if len(calls) != 1 or len(calls[0][1]) < 19:
            errs.append(("R2_WRAPPER_CALL_BAD", f"{kname} missing 19-arg ov_fp16_scan_core call"))
        else:
            qg_arg = calls[0][1][15].strip()
            if "+" in qg_arg or qg_arg != "qg_gate":
                errs.append((
                    "R2_WRAPPER_DOUBLE_OFFSET_QG",
                    f"{kname} pre-offsets qg_gate (`{qg_arg}`), risking double-offset with ov_fp16_scan_core!",
                ))

    # 5. `ov_fp16_scan_core` epilogue MUST defer `row_idx * heads * 512` offset & check `ph128_total_rows > 0`
    # Locate the PerHead128 epilogue branch after `mul_sig4` or `ph128_out` check
    ph_if = extract_balanced_if(scan_core.body, r"ph_ptr\s*!=\s*nullptr|ph128_out\s*!=\s*nullptr")
    if ph_if is None:
        errs.append(("R2_SCAN_CORE_PH128_IF_MISSING", "ov_fp16_scan_core missing PerHead128 epilogue guard"))
    else:
        ph_cond, ph_body, _, _ = ph_if
        if "ph128_total_rows" not in ph_cond:
            errs.append((
                "R2_SCAN_CORE_MISSING_TOTAL_ROWS_GUARD",
                f"ov_fp16_scan_core PerHead128 guard `{ph_cond.strip()}` must also check `sm.s_args.ph128_total_rows > 0`",
            ))
        # Must index qg_gate using sm.s_args.ph128_row_idx and sm.s_args.heads
        if not (
            re.search(r"sm\.s_args\.ph128_row_idx", ph_body)
            and re.search(r"sm\.s_args\.heads", ph_body)
            and re.search(
                r"(?:size_t\s*\(\s*sm\.s_args\.ph128_row_idx\s*\)|sm\.s_args\.ph128_row_idx)\s*\*\s*(?:size_t\s*\(\s*sm\.s_args\.heads\s*\)|sm\.s_args\.heads)",
                ph_body,
            )
        ):
            errs.append((
                "R2_SCAN_CORE_MISSING_DEFERRED_QG_ROW_OFFSET",
                "ov_fp16_scan_core PerHead128 epilogue must compute deferred `sm.s_args.ph128_row_idx * sm.s_args.heads * 512u` qg offset",
            ))

    return errs


def audit_r3_prep_window_static(hip_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    musa_view = strip_comments(preprocess_view(hip_src, MUSA_DEV_DEFS))

    # 1. Exact sizeof(Q4PrepFp16Smem) == 1,056 B (+0 B SMEM!)
    try:
        prep_smem_b, _ = measure_structs_sizeof(hip_src)
    except AssertionError as exc:
        return [("R3_PREP_SIZEOF_PROBE_FAILED", str(exc))]
    if prep_smem_b != PREP_SMEM_EXACT_B:
        errs.append(("R3_PREP_SMEM_GREW", f"sizeof(Q4PrepFp16Smem)={prep_smem_b} B != {PREP_SMEM_EXACT_B} B (+0 B SMEM required)"))

    body_fn = extract_function(musa_view, "q4_prep_fp16_body", required=False)
    win_fn = extract_function(musa_view, "q4_prep_fp16_window_musa_kernel", required=False)
    if not body_fn or not win_fn:
        errs.append(("R3_PREP_FN_MISSING", "q4_prep_fp16_body or q4_prep_fp16_window_musa_kernel missing"))
        return errs

    for label, fn in (("q4_prep_fp16_body", body_fn), ("q4_prep_fp16_window_musa_kernel", win_fn)):
        if SHFL_RE.search(fn.body):
            errs.append(("R3_SHFL_FORBIDDEN", f"{label} contains forbidden __shfl*"))
        if BALLOT_RE.search(fn.body):
            errs.append(("R3_BALLOT_FORBIDDEN", f"{label} contains forbidden __ballot/__all/__any"))
        if ATOMIC_RE.search(fn.body):
            errs.append(("R3_ATOMIC_FORBIDDEN", f"{label} contains forbidden atomic*()"))
        if has_forbidden_inttoptr(fn.body):
            errs.append(("R3_INTTOPTR_FORBIDDEN", f"{label} stashes/restores pointers via SMEM (mcc 4.3.0 law!)"))

    # 2. `q4_prep_fp16_body<3>` MUST guard `sm.sv[itid] = m * m;` with `itid < kIdxDim`
    m3_if = extract_balanced_if(body_fn.body, r"MODE\s*==\s*3")
    if m3_if is None:
        errs.append(("R3_PREP_MODE3_MISSING", "q4_prep_fp16_body missing MODE == 3 block"))
    else:
        _, m3_body, _, _ = m3_if
        m_sq = re.search(r"sm\.sv\s*\[\s*itid\s*\]\s*=\s*m\s*\*\s*m\s*;", m3_body)
        if not m_sq:
            errs.append(("R3_PREP_MODE3_SQ_MISSING", "MODE==3 missing `sm.sv[itid] = m * m;`"))
        else:
            # Check that the statement is enclosed by an `itid < kIdxDim` guard on the same or enclosing `if`
            pre_ctx = m3_body[max(0, m_sq.start() - 120) : m_sq.start()]
            # Must NOT be an unguarded statement right after `}` of the first `if (itid < kIdxDim)`!
            guarded_inline = bool(re.search(r"if\s*\(\s*itid\s*<\s*kIdxDim\s*\)\s*(?:\{\s*)?$", pre_ctx))
            # Or inside an `if (itid < kIdxDim)` block whose brace isn't closed before m_sq
            guarded_enclosing = False
            for im in re.finditer(r"\bif\s*\(\s*itid\s*<\s*kIdxDim\s*\)\s*\{", m3_body[: m_sq.start()]):
                rb = find_matching(m3_body, im.end() - 1, "{", "}")
                if rb > m_sq.start():
                    guarded_enclosing = True
                    break
            if not (guarded_inline or guarded_enclosing):
                errs.append((
                    "R3_PREP_MODE3_SV_UNGUARDED",
                    "MODE==3 writes `sm.sv[itid] = m * m` without `if (itid < kIdxDim)` guard (clobbers sm.sv[128..255]!)",
                ))

    # 3. `q4_prep_fp16_window_musa_kernel` checks:
    #    - ZERO MODE==0; keeps MODE 1, 2, 3, 4
    if re.search(r"\bq4_prep_fp16_body\s*<\s*0\b", win_fn.body):
        errs.append(("R3_PREP_MODE0_FORBIDDEN", "q4_prep_fp16_window_musa_kernel calls MODE==0"))
    for mid in (1, 2, 3, 4):
        if not re.search(rf"\bq4_prep_fp16_body\s*<\s*{mid}\s*,", win_fn.body):
            errs.append(("R3_PREP_MODE_MISSING", f"q4_prep_fp16_window_musa_kernel missing q4_prep_fp16_body<{mid}, ...>"))

    #    - `blk == kKvEnd` block MUST stash integer scalars into `sm.sv[128..]` + sync + keep `if (t + 1 < rows) __syncthreads()`
    k_if = extract_balanced_if(win_fn.body, r"\bblk\s*==\s*kKvEnd\b")
    if k_if is None:
        errs.append(("R3_PREP_WINDOW_IDXK_IF_MISSING", "q4_prep_fp16_window_musa_kernel missing `blk == kKvEnd` block"))
    else:
        _, k_body, _, _ = k_if
        if not re.search(r"sm\.sv\s*(?:\[\s*128\b|\+\s*128\b)", k_body):
            errs.append((
                "R3_PREP_WINDOW_NO_SMEM_STASH",
                "q4_prep_fp16_window_musa_kernel `blk == kKvEnd` does not stash integer scalars into `sm.sv[128..]`",
            ))
        # Forbid stashing pointers via reinterpret_cast<uintptr_t/uint64_t>(ptr) in `blk == kKvEnd`
        if re.search(r"reinterpret_cast\s*<\s*(?:uintptr_t|uint64_t|int64_t)\s*>\s*\(\s*(?:idx_|at\b)", k_body):
            errs.append((
                "R3_PREP_WINDOW_PTR_STASH_FORBIDDEN",
                "q4_prep_fp16_window_musa_kernel must NOT stash global pointers into sm.sv (integers only!)",
            ))
        # Must preserve loop-end convergent barrier `if (t + 1 < ...) __syncthreads();`
        if find_loop_tail_sync_span(k_body) is None:
            errs.append((
                "R3_PREP_WINDOW_LOOP_SYNC_MISSING",
                "q4_prep_fp16_window_musa_kernel `blk == kKvEnd` missing `if (t + 1 < ...) __syncthreads()`",
            ))

    return errs


# =============================================================================
# Section 3: Live C++20 Subprocess Env Matrix Harness (R1)
# =============================================================================

ENV_TEST_MATRIX: Tuple[Tuple[Optional[str], str, Optional[int]], ...] = (
    # (env_value, expected_mode: "bool" | "abort", expected_bool_int)
    (None, "bool", 1),
    ("", "bool", 1),
    ("1", "bool", 1),
    ("0", "bool", 0),
    ("2", "abort", None),
    ("true", "abort", None),
    ("on", "abort", None),
    ("01", "abort", None),
    ("10", "abort", None),
    (" 1", "abort", None),
    ("-1", "abort", None),
)


def run_r1_env_live_matrix(seams_qwen4_src: str, seams_cuda_src: str, tag: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    for label, src, fn_name in (
        ("seams_qwen4", seams_qwen4_src, "musa_wo_perhead128_enabled"),
        ("seams_cuda", seams_cuda_src, "q4_wo_perhead128_enabled"),
    ):
        musa_view = strip_comments(preprocess_view(src, MUSA_HOST_DEFS))
        fn = extract_function(musa_view, fn_name, required=False)
        if fn is None:
            errs.append((f"R1_LIVE_MISSING_{label}", f"Cannot extract `{fn_name}` from {label}"))
            continue
        cpp = f"""
#include <cstdio>
#include <cstdlib>
{fn.full}
int main() {{
    const bool en = {fn_name}();
    std::printf("%d\\n", en ? 1 : 0);
    return 0;
}}
"""
        exe = compile_cached_cpp(cpp, f"{tag}_{label}")
        for val, mode, exp_b in ENV_TEST_MATRIX:
            env = dict(os.environ)
            if val is None:
                env.pop("HERD_MUSA_WO_PERHEAD128", None)
            else:
                env["HERD_MUSA_WO_PERHEAD128"] = val
            p = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=10)
            if mode == "bool":
                if p.returncode != 0 or p.stdout.strip() != str(exp_b):
                    errs.append((
                        f"R1_ENV_MISMATCH_{label}",
                        f"{fn_name}(HERD_MUSA_WO_PERHEAD128={val!r}): expected rc=0 out={exp_b}, "
                        f"got rc={p.returncode} out={p.stdout.strip()!r} err={p.stderr.strip()!r}",
                    ))
            else:
                aborted = (p.returncode == -signal.SIGABRT) or (p.returncode == 128 + signal.SIGABRT)
                if not aborted:
                    errs.append((
                        f"R1_ENV_NOT_ABORTED_{label}",
                        f"{fn_name}(HERD_MUSA_WO_PERHEAD128={val!r}): expected SIGABRT, "
                        f"got rc={p.returncode} out={p.stdout.strip()!r}",
                    ))
    return errs


# =============================================================================
# Section 4: Real 128-Fiber / 256-Fiber ucontext + Guarded-MMU Runtime (R2 & R3)
# =============================================================================

FIBER_COMMON_PRELUDE = r'''
#include <algorithm>
#include <array>
#include <climits>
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

using std::min;
using std::max;
using std::isfinite;
using std::expf;
using std::fabsf;
using std::fmaf;
using std::fmaxf;
using std::fminf;
using std::powf;
using std::rintf;
using std::sqrtf;
using std::cosf;
using std::sinf;

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict
#define __shared__
#define HERD_GPU_TRAP() throw std::runtime_error("HERD_GPU_TRAP_TRIGGERED")

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct uint4  { uint32_t x, y, z, w; };
static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline uint4  make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

struct __half { uint16_t raw; };
struct __half2 { uint16_t lo, hi; };
static inline uint16_t __half_as_ushort(__half h) { return h.raw; }

static inline __half __float2half_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint16_t sign = uint16_t((u >> 16) & 0x8000u);
    const int exp = int((u >> 23) & 0xFFu) - 127;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp == 128) return {uint16_t(sign | (mant == 0 ? 0x7C00u : (0x7E00u | uint16_t(mant >> 13))))};
    if (exp > 15) return {uint16_t(sign | 0x7C00u)};
    if (exp < -24) return {sign};
    if (exp < -14) {
        const uint32_t m = mant | 0x800000u;
        const int shift = -14 - exp + 13;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t h = m >> shift;
        if (rem > half_bit || (rem == half_bit && (h & 1u))) ++h;
        return {uint16_t(sign | h)};
    }
    uint32_t h_exp = uint32_t(exp + 15);
    uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        ++h_mant;
        if (h_mant == 0x400u) {
            h_mant = 0;
            if (++h_exp >= 31u) return {uint16_t(sign | 0x7C00u)};
        }
    }
    return {uint16_t(sign | (h_exp << 10) | h_mant)};
}

static inline float __half2float_u16(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            u = sign | (uint32_t(e + 127) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

static inline float2 __half22float2(__half2 p) {
    return {__half2float_u16(p.lo), __half2float_u16(p.hi)};
}

static inline float rsqrtf_sim(float x) { return 1.0f / std::sqrt(x); }
#define rsqrtf rsqrtf_sim
static inline int __float2int_rn(float x) { return int(std::rintf(x)); }

static dim3 blockIdx{0, 0, 0}, threadIdx{0, 0, 0}, gridDim{1, 1, 1}, blockDim{256, 1, 1};

static void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

// Hardware MMU Guarded Buffer: tail is pressed right up against a PROT_NONE page!
template <typename T>
struct GuardedBuf {
    void* map_base = nullptr;
    size_t map_len = 0;
    size_t count = 0;
    size_t data_pages_len = 0;
    T* ptr = nullptr;

    explicit GuardedBuf(size_t n, bool tail_guard = true) : count(n) {
        const size_t pg = size_t(sysconf(_SC_PAGESIZE));
        const size_t bytes = std::max<size_t>(1, n * sizeof(T));
        data_pages_len = ((bytes + pg - 1) / pg) * pg;
        map_len = data_pages_len + (tail_guard ? pg : 0);
        map_base = mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        require(map_base != MAP_FAILED, "mmap failed");
        if (tail_guard) {
            require(mprotect(static_cast<char*>(map_base) + data_pages_len, pg, PROT_NONE) == 0, "mprotect tail failed");
            const size_t exact_off = data_pages_len - bytes;
            const size_t aligned_off = (exact_off & ~size_t(15));
            ptr = reinterpret_cast<T*>(static_cast<char*>(map_base) + aligned_off);
        } else {
            ptr = reinterpret_cast<T*>(map_base);
        }
    }

    void lock_noaccess() {
        require(mprotect(map_base, data_pages_len, PROT_NONE) == 0, "mprotect PROT_NONE failed");
    }

    ~GuardedBuf() {
        if (map_base && map_base != MAP_FAILED) munmap(map_base, map_len);
    }
    GuardedBuf(const GuardedBuf&) = delete;
    GuardedBuf& operator=(const GuardedBuf&) = delete;
};

struct FiberCTA {
    int n_threads = 0;
    int cur_tid = 0;
    int arrived = 0;
    int finished = 0;
    int barriers = 0;
    ucontext_t sched_ctx{};
    std::vector<ucontext_t> fiber_ctx;
    std::vector<std::vector<char>> stacks;
    std::vector<uint8_t> done;
    std::function<void()> body;
    std::exception_ptr exc;

    static FiberCTA* g_active;

    static void entry(int tid) {
        FiberCTA* self = g_active;
        try {
            self->body();
        } catch (...) {
            if (!self->exc) self->exc = std::current_exception();
        }
        self->done[size_t(tid)] = 1;
        self->finished++;
        swapcontext(&self->fiber_ctx[size_t(tid)], &self->sched_ctx);
    }

    void sync() {
        arrived++;
        swapcontext(&fiber_ctx[size_t(cur_tid)], &sched_ctx);
    }

    void run(int nt, dim3 bidx, dim3 gdim, std::function<void()> fn) {
        n_threads = nt;
        blockIdx = bidx;
        gridDim = gdim;
        blockDim = dim3(unsigned(nt), 1, 1);
        arrived = 0;
        finished = 0;
        barriers = 0;
        exc = nullptr;
        body = std::move(fn);
        fiber_ctx.resize(size_t(nt));
        stacks.resize(size_t(nt));
        done.assign(size_t(nt), 0);
        constexpr size_t kStack = 64 * 1024;
        for (int t = 0; t < nt; ++t) {
            if (stacks[size_t(t)].size() != kStack) stacks[size_t(t)].resize(kStack);
            getcontext(&fiber_ctx[size_t(t)]);
            fiber_ctx[size_t(t)].uc_stack.ss_sp = stacks[size_t(t)].data();
            fiber_ctx[size_t(t)].uc_stack.ss_size = kStack;
            fiber_ctx[size_t(t)].uc_link = nullptr;
            makecontext(&fiber_ctx[size_t(t)], reinterpret_cast<void (*)()>(entry), 1, t);
        }
        g_active = this;
        int phase = 0;
        while (finished < nt) {
            arrived = 0;
            // Alternate fiber execution order across barrier phases to expose hidden races!
            for (int i = 0; i < nt; ++i) {
                int t = (phase & 1) ? (nt - 1 - i) : i;
                if (done[size_t(t)]) continue;
                cur_tid = t;
                threadIdx = dim3(unsigned(t), 0, 0);
                swapcontext(&sched_ctx, &fiber_ctx[size_t(t)]);
                if (exc) {
                    g_active = nullptr;
                    std::rethrow_exception(exc);
                }
            }
            if (finished == nt) break;
            if (arrived != nt) {
                g_active = nullptr;
                std::ostringstream os;
                os << "DIVERGENT_SYNCTHREADS(arrived=" << arrived << ", finished=" << finished << ", nt=" << nt << ")";
                throw std::runtime_error(os.str());
            }
            barriers++;
            phase++;
        }
        g_active = nullptr;
    }
};

FiberCTA* FiberCTA::g_active = nullptr;
static inline void __syncthreads() { FiberCTA::g_active->sync(); }
'''


def _extract_qsa_fp16_common_defs(hip_src: str) -> str:
    """Extract real constants, structs, and device helpers from qsa_fp16_musa.hip (host-CPU view)."""
    clean = strip_comments(preprocess_view(hip_src, HOST_CPU_DEFS))
    pieces: List[str] = [
        "constexpr int kHeadDim = 256;",
        "constexpr int kTileKeys = 16;",
        "constexpr int kIdxDim = 128;",
        "constexpr int kIdxRing = 32;",
        "constexpr int kFp16RecordFloats = 258;",
        "constexpr int kFp16MaxSplits = 64;",
    ]
    for fn_name in (
        "fp16_expf",
        "fp16_rsqrtf",
        "fp16_rcpf",
        "fp16_sigmoidf",
        "fp16_pow_pos_int",
        "fp16_float2int_rn",
        "fp16_reduce32_sum",
        "fp16_reduce32_max",
        "fp16_reduce32_sum_u32",
        "fp16_fresh_tid",
        "fp16_reduce16_sum_f4",
        "fp16_reduce16_max_strided",
        "fp16_reduce16_sum_strided",
        "fp16_unpack_h2",
        "fp16_dot16_ptr",
        "fp16_fma16_ptr",
        "fp16_pack4_u8",
        "fp16_decode_split_outer_cta",
    ):
        f = extract_function(clean, fn_name, required=False)
        if f is not None:
            pieces.append(f.full)
    return "\n\n".join(pieces)


def _rewrite_local_smem_to_cta_global(fn_full: str, smem_type: str, global_name: str) -> str:
    """Redirect `Fp16ScanSmem sm;` / `Q4PrepFp16Smem sm;` inside a kernel to CTA-shared global."""
    pat = re.compile(rf"\b(?:__shared__\s+)?{re.escape(smem_type)}\s+sm\s*;")
    out, n = pat.subn(f"{smem_type}& sm = {global_name};", fn_full)
    if n != 1:
        raise AssertionError(f"Expected 1 `{smem_type} sm;` declaration, found {n}")
    return out


def build_and_run_r2_scan_live(hip_src: str, tag: str) -> Tuple[int, str, str]:
    clean = strip_comments(preprocess_view(hip_src, HOST_CPU_DEFS))
    common = _extract_qsa_fp16_common_defs(hip_src)
    s_scan = extract_struct(clean, "Fp16ScanSmem")
    scan_core = extract_function(clean, "ov_fp16_scan_core").full
    dense_win = _rewrite_local_smem_to_cta_global(
        extract_function(clean, "ov_fp16_dense_window_kernel").full, "Fp16ScanSmem", "g_scan_sm"
    )
    selected_k = _rewrite_local_smem_to_cta_global(
        extract_function(clean, "ov_fp16_selected_kernel").full, "Fp16ScanSmem", "g_scan_sm"
    )
    seqs4_scan = _rewrite_local_smem_to_cta_global(
        extract_function(clean, "ov_fp16_seqs4_scan_kernel").full, "Fp16ScanSmem", "g_scan_sm"
    )

    driver = r'''
static float det_val(uint32_t seed) {
    uint32_t x = seed * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return (float(int32_t(x & 0xFFFFu) - 32768) / 32768.0f) * 0.65f;
}

static void ref_row_scan(
    const float* q_row, const uint16_t* kc, const uint16_t* vc,
    const int32_t* sel_ids, int heads, int kv_heads, int n_keys, float scale,
    const float* qg_row, bool do_ph128,
    float* out_fp32, uint8_t* out_u8, float* out_hsc, int32_t* out_hbi) {
    const int group = heads / kv_heads;
    for (int h = 0; h < heads; ++h) {
        const int kh = h / group;
        const float* qh = q_row + size_t(h) * 256u;
        std::vector<float> logits(size_t(n_keys), -INFINITY);
        std::vector<int32_t> kids(size_t(n_keys), -1);
        float top = -INFINITY;
        for (int ki = 0; ki < n_keys; ++ki) {
            int32_t kid = sel_ids ? sel_ids[ki] : ki;
            kids[size_t(ki)] = kid;
            if (kid < 0) continue;
            const uint16_t* kp = kc + (size_t(kid) * size_t(kv_heads) + size_t(kh)) * 256u;
            // Match exact 16-lane x 16-elem dot + fp16_reduce16_sum_f4 tree order
            float lane_s[16]{};
            for (int l = 0; l < 16; ++l) {
                float s = 0.0f;
                for (int d = 0; d < 16; ++d) {
                    s = fmaf(qh[l * 16 + d], __half2float_u16(kp[l * 16 + d]), s);
                }
                lane_s[l] = s;
            }
            float dot = ((lane_s[0] + lane_s[1]) + (lane_s[2] + lane_s[3]))
                      + ((lane_s[4] + lane_s[5]) + (lane_s[6] + lane_s[7]))
                      + ((lane_s[8] + lane_s[9]) + (lane_s[10] + lane_s[11]))
                      + ((lane_s[12] + lane_s[13]) + (lane_s[14] + lane_s[15]));
            logits[size_t(ki)] = dot * scale;
        }
        // Online tile-16 softmax matching exact kernel tile order
        float m = -INFINITY;
        float sum = 0.0f;
        std::array<float, 256> acc{};
        for (int t0 = 0; t0 < n_keys; t0 += 16) {
            int n_tile = min(16, n_keys - t0);
            float t_max = -INFINITY;
            for (int i = 0; i < n_tile; ++i) {
                if (kids[size_t(t0 + i)] >= 0) t_max = fmaxf(t_max, logits[size_t(t0 + i)]);
            }
            float new_m = fmaxf(m, t_max);
            float sh = isfinite(m) ? expf(m - new_m) : 0.0f;
            float w_tile[16]{};
            float wsum = 0.0f;
            for (int i = 0; i < n_tile; ++i) {
                if (kids[size_t(t0 + i)] >= 0 && isfinite(new_m)) {
                    w_tile[i] = expf(logits[size_t(t0 + i)] - new_m);
                    wsum += w_tile[i];
                }
            }
            for (int d = 0; d < 256; ++d) acc[size_t(d)] *= sh;
            for (int i = 0; i < n_tile; ++i) {
                int32_t kid = kids[size_t(t0 + i)];
                if (kid < 0) continue;
                const uint16_t* vp = vc + (size_t(kid) * size_t(kv_heads) + size_t(kh)) * 256u;
                for (int d = 0; d < 256; ++d) {
                    acc[size_t(d)] = fmaf(w_tile[i], __half2float_u16(vp[d]), acc[size_t(d)]);
                }
            }
            m = new_m;
            sum = sum * sh + wsum;
        }
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int d = 0; d < 256; ++d) acc[size_t(d)] *= inv;
        if (!do_ph128) {
            std::memcpy(out_fp32 + size_t(h) * 256u, acc.data(), 256u * sizeof(float));
        } else {
            const float* gp = qg_row + size_t(h) * 512u + 256u;
            for (int d = 0; d < 256; ++d) {
                acc[size_t(d)] *= (1.0f / (1.0f + expf(-gp[d])));
            }
            for (int grp = 0; grp < 2; ++grp) {
                float am = 0.0f;
                for (int d = 0; d < 128; ++d) am = fmaxf(am, fabsf(acc[size_t(grp * 128 + d)]));
                const bool nz = (am > 0.0f);
                const float q_inv = nz ? (127.0f / am) : 0.0f;
                const float hsc = nz ? (am * (1.0f / 127.0f)) : 0.0f;
                uint32_t tot_u = 0u;
                for (int d = 0; d < 128; ++d) {
                    uint32_t u = 128u;
                    if (nz) {
                        int q = __float2int_rn(acc[size_t(grp * 128 + d)] * q_inv);
                        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                        u = uint32_t(q + 128);
                    }
                    out_u8[size_t(h) * 256u + size_t(grp * 128 + d)] = uint8_t(u);
                    tot_u += u;
                }
                out_hsc[size_t(h * 2 + grp)] = hsc;
                out_hbi[size_t(h * 2 + grp)] = int32_t(131072u - (tot_u << 3));
            }
        }
    }
}

static void check_ph128_bit_exact(
    const char* label, const uint8_t* got_base, const std::vector<uint8_t>& ref_u8,
    const std::vector<float>& ref_hsc, const std::vector<int32_t>& ref_hbi,
    int total_rows, int heads, int row_beg, int row_end) {
    const size_t n_in = size_t(heads) * 256u;
    const size_t n_h = size_t(heads) * 2u;
    const float* got_hsc = reinterpret_cast<const float*>(got_base + size_t(total_rows) * n_in);
    const int32_t* got_hbi = reinterpret_cast<const int32_t*>(
        got_base + size_t(total_rows) * (n_in + n_h * sizeof(float)));
    for (int r = row_beg; r < row_end; ++r) {
        if (std::memcmp(got_base + size_t(r) * n_in, ref_u8.data() + size_t(r) * n_in, n_in) != 0) {
            std::ostringstream os;
            os << label << ": ph128 u8 MISMATCH at row=" << r;
            throw std::runtime_error(os.str());
        }
        if (std::memcmp(got_hsc + size_t(r) * n_h, ref_hsc.data() + size_t(r) * n_h, n_h * sizeof(float)) != 0) {
            std::ostringstream os;
            os << label << ": ph128 h_scale MISMATCH at row=" << r;
            throw std::runtime_error(os.str());
        }
        if (std::memcmp(got_hbi + size_t(r) * n_h, ref_hbi.data() + size_t(r) * n_h, n_h * sizeof(int32_t)) != 0) {
            std::ostringstream os;
            os << label << ": ph128 h_bias MISMATCH at row=" << r;
            throw std::runtime_error(os.str());
        }
    }
}

struct SeqsCase {
    const char* name;
    int chunk;
    int max_tok;
    int heads;
    int kv_heads;
    std::array<int, 4> toks;
    std::array<int, 4> keys;
    std::array<int, 4> rbs;
    int total_rows;
    bool pass_ph_ptr;
    bool zero_data;
};

static void run_seqs4_case(FiberCTA& cta, const SeqsCase& tc) {
    const float scale = 0.0625f;
    const size_t q_slot_elems = size_t(tc.max_tok) * size_t(tc.heads) * 256u;
    std::array<std::vector<float>, 4> qs, outs;
    std::array<std::vector<uint16_t>, 4> ks, vs;
    for (int s = 0; s < 4; ++s) {
        qs[size_t(s)].assign(q_slot_elems, 0.0f);
        outs[size_t(s)].assign(q_slot_elems, -77.0f);
        const int nk = std::max(1, tc.keys[size_t(s)]);
        ks[size_t(s)].assign(size_t(nk) * size_t(tc.kv_heads) * 256u, 0u);
        vs[size_t(s)].assign(size_t(nk) * size_t(tc.kv_heads) * 256u, 0u);
        if (!tc.zero_data && s < tc.chunk) {
            for (size_t i = 0; i < qs[size_t(s)].size(); ++i)
                qs[size_t(s)][i] = det_val(uint32_t(s * 100000 + i + 17));
            for (size_t i = 0; i < ks[size_t(s)].size(); ++i)
                ks[size_t(s)][i] = __half_as_ushort(__float2half_rn(det_val(uint32_t(s * 200000 + i + 31))));
            for (size_t i = 0; i < vs[size_t(s)].size(); ++i)
                vs[size_t(s)][i] = __half_as_ushort(__float2half_rn(det_val(uint32_t(s * 300000 + i + 47))));
        }
    }
    // Total logical rows for qg_gate: strictly tight against PROT_NONE tail page!
    int max_row_excl = 1;
    for (int s = 0; s < tc.chunk; ++s) max_row_excl = std::max(max_row_excl, tc.rbs[size_t(s)] + tc.toks[size_t(s)]);
    const int alloc_rows = std::max(tc.total_rows, max_row_excl);
    GuardedBuf<float> qg_buf(size_t(alloc_rows) * size_t(tc.heads) * 512u, true);
    for (int r = 0; r < alloc_rows; ++r) {
        for (int i = 0; i < tc.heads * 512; ++i) {
            // Make every row's gate uniquely distinguishable so wrong row_idx ALWAYS fails 0-ULP!
            qg_buf.ptr[size_t(r) * size_t(tc.heads) * 512u + size_t(i)] =
                tc.zero_data ? 0.0f : (det_val(uint32_t(r * 99991 + i + 7)) + 0.17f * float(r + 1));
        }
    }
    const size_t n_in = size_t(tc.heads) * 256u;
    const size_t n_h = size_t(tc.heads) * 2u;
    const size_t ph_bytes = size_t(alloc_rows) * (n_in + n_h * (sizeof(float) + sizeof(int32_t)));
    GuardedBuf<uint8_t> ph_buf(ph_bytes, true);
    std::memset(ph_buf.ptr, 0xCC, ph_bytes);
    const bool expect_ph128 = tc.pass_ph_ptr && tc.total_rows > 0;
    if (!expect_ph128) {
        // Lock ph_buf PROT_NONE when ph128_total_rows == 0 to prove kernel NEVER touches ph128_out!
        ph_buf.lock_noaccess();
    }

    const int z_dim = tc.chunk * tc.max_tok;
    for (int z = 0; z < z_dim; ++z) {
        for (int kh = 0; kh < tc.kv_heads; ++kh) {
            std::memset(&g_scan_sm, 0xA5, sizeof(g_scan_sm));
            cta.run(128, dim3(unsigned(kh), 0u, unsigned(z)), dim3(unsigned(tc.kv_heads), 1u, unsigned(z_dim)), [&]() {
                ov_fp16_seqs4_scan_kernel<true>(
                    tc.chunk, tc.max_tok, tc.heads, tc.kv_heads, scale,
                    qs[0].data(), outs[0].data(), ks[0].data(), vs[0].data(), nullptr,
                    nullptr, tc.keys[0], 0, 0, tc.toks[0], 0, 1,
                    qs[1].data(), outs[1].data(), ks[1].data(), vs[1].data(), nullptr,
                    nullptr, tc.keys[1], 0, 0, tc.toks[1], 0, 1,
                    qs[2].data(), outs[2].data(), ks[2].data(), vs[2].data(), nullptr,
                    nullptr, tc.keys[2], 0, 0, tc.toks[2], 0, 1,
                    qs[3].data(), outs[3].data(), ks[3].data(), vs[3].data(), nullptr,
                    nullptr, tc.keys[3], 0, 0, tc.toks[3], 0, 1,
                    qg_buf.ptr, tc.pass_ph_ptr ? static_cast<void*>(ph_buf.ptr) : nullptr,
                    tc.total_rows, tc.rbs[0], tc.rbs[1], tc.rbs[2], tc.rbs[3]);
            });
        }
    }

    // Verify every slot & token 0-ULP against reference
    std::vector<uint8_t> ref_u8(size_t(alloc_rows) * n_in, 0u);
    std::vector<float> ref_hsc(size_t(alloc_rows) * n_h, 0.0f);
    std::vector<int32_t> ref_hbi(size_t(alloc_rows) * n_h, 0);
    for (int s = 0; s < tc.chunk; ++s) {
        for (int t = 0; t < tc.toks[size_t(s)]; ++t) {
            const int n_keys = tc.keys[size_t(s)] - tc.toks[size_t(s)] + t + 1;
            const int row_idx = tc.rbs[size_t(s)] + t;
            std::vector<float> ref_fp32(n_in, 0.0f);
            ref_row_scan(
                qs[size_t(s)].data() + size_t(t) * n_in,
                ks[size_t(s)].data(), vs[size_t(s)].data(), nullptr,
                tc.heads, tc.kv_heads, n_keys, scale,
                qg_buf.ptr + size_t(row_idx) * size_t(tc.heads) * 512u, expect_ph128,
                ref_fp32.data(),
                ref_u8.data() + size_t(row_idx) * n_in,
                ref_hsc.data() + size_t(row_idx) * n_h,
                ref_hbi.data() + size_t(row_idx) * n_h);
            if (!expect_ph128) {
                const float* got = outs[size_t(s)].data() + size_t(t) * n_in;
                if (std::memcmp(got, ref_fp32.data(), n_in * sizeof(float)) != 0) {
                    std::ostringstream os;
                    os << tc.name << ": FP32 out MISMATCH slot=" << s << " t=" << t;
                    throw std::runtime_error(os.str());
                }
            } else {
                check_ph128_bit_exact(tc.name, ph_buf.ptr, ref_u8, ref_hsc, ref_hbi,
                                      tc.total_rows, tc.heads, row_idx, row_idx + 1);
            }
        }
    }
}

static void run_dense_window_double_offset_witness(FiberCTA& cta) {
    // first_tok=2, tokens=5 -> row_idx in {2, 3, 4}; qg_buf strictly 5 rows next to PROT_NONE!
    // If dense_window pre-offsets qg_gate AND scan_core also adds row_idx -> row 3 accesses row 6 >= 5 (SIGSEGV/MISMATCH)!
    const int heads = 16, kv_heads = 2, first_tok = 2, tokens = 5, n_run = tokens - first_tok;
    const long long pos = 18;
    const float scale = 0.0625f;
    const int max_keys = int(pos) + tokens;
    std::vector<float> q(size_t(tokens) * size_t(heads) * 256u);
    std::vector<float> out(q.size(), -99.0f);
    std::vector<uint16_t> kc(size_t(max_keys) * size_t(kv_heads) * 256u);
    std::vector<uint16_t> vc(kc.size());
    for (size_t i = 0; i < q.size(); ++i) q[i] = det_val(uint32_t(i + 501));
    for (size_t i = 0; i < kc.size(); ++i) {
        kc[i] = __half_as_ushort(__float2half_rn(det_val(uint32_t(i + 901))));
        vc[i] = __half_as_ushort(__float2half_rn(det_val(uint32_t(i + 1301))));
    }
    GuardedBuf<float> qg_buf(size_t(tokens) * size_t(heads) * 512u, true);
    for (int r = 0; r < tokens; ++r)
        for (int i = 0; i < heads * 512; ++i)
            qg_buf.ptr[size_t(r) * size_t(heads) * 512u + size_t(i)] = det_val(uint32_t(r * 77711 + i + 3)) + 0.25f * float(r + 1);

    const size_t n_in = size_t(heads) * 256u;
    const size_t n_h = size_t(heads) * 2u;
    const size_t ph_bytes = size_t(tokens) * (n_in + n_h * (sizeof(float) + sizeof(int32_t)));
    GuardedBuf<uint8_t> ph_buf(ph_bytes, true);
    std::memset(ph_buf.ptr, 0xCC, ph_bytes);

    for (int t = 0; t < n_run; ++t) {
        for (int kh = 0; kh < kv_heads; ++kh) {
            std::memset(&g_scan_sm, 0xA5, sizeof(g_scan_sm));
            cta.run(128, dim3(unsigned(kh), 0u, unsigned(t)), dim3(unsigned(kv_heads), 1u, unsigned(n_run)), [&]() {
                ov_fp16_dense_window_kernel<true>(
                    q.data(), kc.data(), vc.data(), nullptr, out.data(),
                    heads, kv_heads, pos, nullptr, 0, first_tok, tokens, false,
                    scale, 1, 0, qg_buf.ptr, ph_buf.ptr);
            });
        }
    }
    std::vector<uint8_t> ref_u8(size_t(tokens) * n_in, 0u);
    std::vector<float> ref_hsc(size_t(tokens) * n_h, 0.0f);
    std::vector<int32_t> ref_hbi(size_t(tokens) * n_h, 0);
    for (int r = first_tok; r < tokens; ++r) {
        std::vector<float> dummy(n_in);
        ref_row_scan(q.data() + size_t(r) * n_in, kc.data(), vc.data(), nullptr,
                     heads, kv_heads, int(pos) + r + 1, scale,
                     qg_buf.ptr + size_t(r) * size_t(heads) * 512u, true,
                     dummy.data(),
                     ref_u8.data() + size_t(r) * n_in,
                     ref_hsc.data() + size_t(r) * n_h,
                     ref_hbi.data() + size_t(r) * n_h);
    }
    check_ph128_bit_exact("dense_window_row_idx_gt0", ph_buf.ptr, ref_u8, ref_hsc, ref_hbi,
                          tokens, heads, first_tok, tokens);
}

static void run_selected_double_offset_witness(FiberCTA& cta) {
    // first_tok=1, total_rows=4 -> row_idx in {1, 2, 3}; qg_buf strictly 4 rows next to PROT_NONE!
    const int heads = 16, kv_heads = 2, first_tok = 1, total_rows = 4, n_run = total_rows - first_tok;
    const int capacity = 24, n_pool = 40;
    const float scale = 0.0625f;
    std::vector<float> q(size_t(total_rows) * size_t(heads) * 256u);
    std::vector<float> out(q.size(), -99.0f);
    std::vector<uint16_t> kc(size_t(n_pool) * size_t(kv_heads) * 256u);
    std::vector<uint16_t> vc(kc.size());
    std::vector<int32_t> ids(size_t(total_rows) * size_t(capacity), -1);
    std::vector<int32_t> counts{12, 19, 17, 21};
    for (size_t i = 0; i < q.size(); ++i) q[i] = det_val(uint32_t(i + 2101));
    for (size_t i = 0; i < kc.size(); ++i) {
        kc[i] = __half_as_ushort(__float2half_rn(det_val(uint32_t(i + 2501))));
        vc[i] = __half_as_ushort(__float2half_rn(det_val(uint32_t(i + 2901))));
    }
    for (int r = 0; r < total_rows; ++r)
        for (int j = 0; j < counts[size_t(r)]; ++j)
            ids[size_t(r) * size_t(capacity) + size_t(j)] = (r * 7 + j * 3) % n_pool;

    GuardedBuf<float> qg_buf(size_t(total_rows) * size_t(heads) * 512u, true);
    for (int r = 0; r < total_rows; ++r)
        for (int i = 0; i < heads * 512; ++i)
            qg_buf.ptr[size_t(r) * size_t(heads) * 512u + size_t(i)] = det_val(uint32_t(r * 55511 + i + 11)) - 0.2f * float(r + 1);

    const size_t n_in = size_t(heads) * 256u;
    const size_t n_h = size_t(heads) * 2u;
    const size_t ph_bytes = size_t(total_rows) * (n_in + n_h * (sizeof(float) + sizeof(int32_t)));
    GuardedBuf<uint8_t> ph_buf(ph_bytes, true);
    std::memset(ph_buf.ptr, 0xCC, ph_bytes);

    for (int r = 0; r < n_run; ++r) {
        for (int kh = 0; kh < kv_heads; ++kh) {
            std::memset(&g_scan_sm, 0xA5, sizeof(g_scan_sm));
            cta.run(128, dim3(unsigned(kh), 0u, unsigned(r)), dim3(unsigned(kv_heads), 1u, unsigned(n_run)), [&]() {
                ov_fp16_selected_kernel<true>(
                    q.data(), kc.data(), vc.data(), ids.data(), counts.data(), capacity,
                    nullptr, out.data(), heads, kv_heads, first_tok, total_rows,
                    scale, 1, 0, qg_buf.ptr, ph_buf.ptr);
            });
        }
    }
    std::vector<uint8_t> ref_u8(size_t(total_rows) * n_in, 0u);
    std::vector<float> ref_hsc(size_t(total_rows) * n_h, 0.0f);
    std::vector<int32_t> ref_hbi(size_t(total_rows) * n_h, 0);
    for (int r = first_tok; r < total_rows; ++r) {
        std::vector<float> dummy(n_in);
        ref_row_scan(q.data() + size_t(r) * n_in, kc.data(), vc.data(),
                     ids.data() + size_t(r) * size_t(capacity),
                     heads, kv_heads, counts[size_t(r)], scale,
                     qg_buf.ptr + size_t(r) * size_t(heads) * 512u, true,
                     dummy.data(),
                     ref_u8.data() + size_t(r) * n_in,
                     ref_hsc.data() + size_t(r) * n_h,
                     ref_hbi.data() + size_t(r) * n_h);
    }
    check_ph128_bit_exact("selected_row_idx_gt0", ph_buf.ptr, ref_u8, ref_hsc, ref_hbi,
                          total_rows, heads, first_tok, total_rows);
}

int main() {
    try {
        FiberCTA cta;
        const SeqsCase cases[] = {
            {"seqs4_c4_t2_h16_ph_on",   4, 2, 16, 2, {2,2,2,2}, {21,19,17,23}, {0,2,4,6}, 8, true,  false},
            {"seqs4_c2_t1_h8_rb_nz",    2, 1,  8, 1, {1,1,0,0}, {18,22, 0, 0}, {3,5,0,0}, 6, true,  false},
            {"seqs4_ph_total_rows_0",   2, 2, 16, 2, {2,1,0,0}, {14,16, 0, 0}, {0,2,0,0}, 0, true,  false},
            {"seqs4_ph_ptr_null",       2, 1, 16, 2, {1,1,0,0}, {12,15, 0, 0}, {0,1,0,0}, 2, false, false},
            {"seqs4_all_zero_no_nan",   2, 1, 16, 2, {1,1,0,0}, { 8, 8, 0, 0}, {0,1,0,0}, 2, true,  true},
        };
        for (const auto& tc : cases) run_seqs4_case(cta, tc);
        run_dense_window_double_offset_witness(cta);
        run_selected_double_offset_witness(cta);
        std::printf("R2_LIVE_128T_PASS\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "R2_LIVE_128T_FAIL: %s\n", e.what());
        return 1;
    }
}
'''

    cpp = "\n".join([
        FIBER_COMMON_PRELUDE, common, s_scan, "static Fp16ScanSmem g_scan_sm;",
        scan_core, dense_win, selected_k, seqs4_scan, driver,
    ])
    exe = compile_cached_cpp(cpp, f"{tag}_r2_128t")
    p = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def build_and_run_r3_prep_live(hip_src: str, tag: str) -> Tuple[int, str, str]:
    clean = strip_comments(preprocess_view(hip_src, HOST_CPU_DEFS))
    common = _extract_qsa_fp16_common_defs(hip_src)
    s_prep = extract_struct(clean, "Q4PrepFp16Smem")
    body_fn = extract_function(clean, "q4_prep_fp16_body").full
    win_fn = _rewrite_local_smem_to_cta_global(
        extract_function(clean, "q4_prep_fp16_window_musa_kernel").full, "Q4PrepFp16Smem", "g_prep_sm"
    )

    driver = r'''
static float det_f(uint32_t seed) {
    uint32_t x = seed * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return (float(int32_t(x & 0xFFFFu) - 32768) / 32768.0f) * 1.25f;
}

struct PrepIdxKCase {
    const char* name;
    int rows;
    long long pos;
    long long turn0;
    int idx_block;
    int n_rot;
    bool use_at;
    bool null_norm;
};

static void ref_prep_idx_k(
    const PrepIdxKCase& tc,
    const float* idx_kraw, const float* idx_k_norm, const long long* at,
    float theta_scale, float eps,
    std::vector<float>& ring, std::vector<float>& pool) {
    const long long p0_idx = at ? at[0] : tc.pos;
    for (int t = 0; t < tc.rows; ++t) {
        const long long p = at ? at[2 * t] : (tc.pos + t);
        const long long trn = at ? at[2 * t + 1] : (tc.turn0 + t);
        if (p % tc.idx_block == tc.idx_block - 1) {
            std::array<float, 128> m{};
            for (int d = 0; d < 128; ++d) {
                float sum = 0.0f;
                for (int k = 0; k < tc.idx_block; ++k) {
                    const long long pk = p - (tc.idx_block - 1 - k);
                    const float* src = (pk >= p0_idx)
                        ? (idx_kraw + size_t(pk - p0_idx) * 128u)
                        : (ring.data() + size_t(pk & 31) * 128u);
                    sum += src[d];
                }
                m[size_t(d)] = sum * (1.0f / float(tc.idx_block));
            }
            float wsum[4]{};
            for (int w = 0; w < 4; ++w) {
                float sq[32]{};
                for (int i = 0; i < 32; ++i) sq[i] = m[size_t(w * 32 + i)] * m[size_t(w * 32 + i)];
                wsum[w] = fp16_reduce32_sum(sq);
            }
            const float tot_ss = (wsum[0] + wsum[1]) + (wsum[2] + wsum[3]);
            const float inv = fp16_rsqrtf(tot_ss * (1.0f / 128.0f) + eps);
            std::array<float, 128> normed{};
            for (int d = 0; d < 128; ++d) {
                const float kn = idx_k_norm ? idx_k_norm[d] : 1.0f;
                normed[size_t(d)] = m[size_t(d)] * inv * kn;
            }
            const long long b = p / tc.idx_block;
            float* dst = pool.data() + size_t(b) * 128u;
            const int half = tc.n_rot >> 1;
            const long long turn_first = trn - (tc.idx_block - 1);
            for (int d = 0; d < half; ++d) {
                const float theta = float(turn_first) * fp16_pow_pos_int(theta_scale, d);
                float s = 0.0f, c = 0.0f;
                sincosf(theta, &s, &c);
                const float x0 = normed[size_t(d)], x1 = normed[size_t(d + half)];
                dst[d] = x0 * c - x1 * s;
                dst[d + half] = x0 * s + x1 * c;
            }
            for (int d = tc.n_rot; d < 128; ++d) dst[d] = normed[size_t(d)];
        }
        std::memcpy(ring.data() + size_t(p & 31) * 128u, idx_kraw + size_t(t) * 128u, 128u * sizeof(float));
    }
}

static void run_idx_k_case(FiberCTA& cta, const PrepIdxKCase& tc) {
    const float theta_scale = 0.85f;
    const float eps = 1e-6f;
    std::vector<float> idx_kraw(size_t(tc.rows) * 128u);
    std::vector<float> idx_k_norm(128u);
    for (size_t i = 0; i < idx_kraw.size(); ++i) idx_kraw[i] = det_f(uint32_t(i + tc.rows * 97 + tc.pos * 13));
    for (size_t i = 0; i < idx_k_norm.size(); ++i) idx_k_norm[i] = 0.5f + fabsf(det_f(uint32_t(i + 409)));

    std::vector<long long> at_vec;
    if (tc.use_at) {
        at_vec.resize(size_t(tc.rows) * 2u);
        for (int t = 0; t < tc.rows; ++t) {
            at_vec[size_t(2 * t)] = tc.pos + t;
            at_vec[size_t(2 * t + 1)] = tc.turn0 + t * 3 + 1;
        }
    }
    const long long max_p = tc.pos + tc.rows;
    const size_t pool_blocks = size_t(max_p / tc.idx_block + 4);
    std::vector<float> ring_got(32u * 128u), ring_ref(32u * 128u);
    std::vector<float> pool_got(pool_blocks * 128u, -55.0f), pool_ref(pool_blocks * 128u, -55.0f);
    for (size_t i = 0; i < ring_got.size(); ++i) {
        const float v = det_f(uint32_t(i + 8887));
        ring_got[i] = v;
        ring_ref[i] = v;
    }

    // Plant non-zero tail sentinel in sm.sv[240..255]: if MODE==3 forgets `if (itid < kIdxDim)` on
    // `sm.sv[itid] = m * m`, tid=240..255 will clobber these sentinels to 0.0f on any pooling step!
    constexpr uint32_t kSentinel = 0x3F812345u;
    std::memset(&g_prep_sm, 0xA5, sizeof(g_prep_sm));
    for (int i = 240; i < 256; ++i) std::memcpy(&g_prep_sm.sv[i], &kSentinel, 4);

    cta.run(256, dim3(20u, 0u, 0u), dim3(25u, unsigned(tc.rows), 1u), [&]() {
        q4_prep_fp16_window_musa_kernel<16, 2>(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            idx_kraw.data(), tc.null_norm ? nullptr : idx_k_norm.data(),
            ring_got.data(), pool_got.data(),
            tc.idx_block, tc.n_rot, theta_scale, tc.pos, tc.turn0, tc.rows, eps,
            tc.use_at ? at_vec.data() : nullptr,
            nullptr, nullptr, nullptr, 0, 0);
    });

    for (int i = 240; i < 256; ++i) {
        uint32_t bits = 0u;
        std::memcpy(&bits, &g_prep_sm.sv[i], 4);
        if (bits != kSentinel) {
            std::ostringstream os;
            os << tc.name << ": SMEM_STASH_CLOBBER at sm.sv[" << i << "] got=0x" << std::hex << bits
               << " expected=0x" << kSentinel << " (MODE==3 missing `if (itid < kIdxDim)` guard!)";
            throw std::runtime_error(os.str());
        }
    }

    ref_prep_idx_k(tc, idx_kraw.data(), tc.null_norm ? nullptr : idx_k_norm.data(),
                   tc.use_at ? at_vec.data() : nullptr, theta_scale, eps, ring_ref, pool_ref);
    if (std::memcmp(ring_got.data(), ring_ref.data(), ring_got.size() * sizeof(float)) != 0) {
        std::ostringstream os;
        os << tc.name << ": idx_raw_ring 0-ULP MISMATCH";
        throw std::runtime_error(os.str());
    }
    if (std::memcmp(pool_got.data(), pool_ref.data(), pool_got.size() * sizeof(float)) != 0) {
        std::ostringstream os;
        os << tc.name << ": idx_pool 0-ULP MISMATCH";
        throw std::runtime_error(os.str());
    }
}

static void run_mode124_smoke(FiberCTA& cta) {
    // Verify blk=0 (MODE 1 Q), blk=16 (MODE 2 K), blk=18 (MODE 2 V), blk=21 (MODE 4 idx_q) remain intact
    const int rows = 2, n_head = 16, n_kv = 2, idx_heads = 4, n_rot = 64;
    const float theta_scale = 0.9f, eps = 1e-6f;
    std::vector<float> qg(size_t(rows) * size_t(n_head) * 512u, 0.25f);
    std::vector<float> kraw(size_t(rows) * size_t(n_kv) * 256u, -0.3f);
    std::vector<float> vraw(size_t(rows) * size_t(n_kv) * 256u, 0.75f);
    std::vector<float> q_out(size_t(rows) * size_t(n_head) * 256u, 0.0f);
    std::vector<uint16_t> k_fp16(16u * size_t(n_kv) * 256u, 0u);
    std::vector<uint16_t> v_fp16(16u * size_t(n_kv) * 256u, 0u);
    std::vector<float> iq_raw(size_t(rows) * size_t(idx_heads) * 128u, 0.5f);
    std::vector<float> iq_out(size_t(rows) * size_t(idx_heads) * 128u, 0.0f);
    std::vector<float> ik_raw(size_t(rows) * 128u, 0.1f);
    std::vector<float> ring(32u * 128u, 0.0f), pool(8u * 128u, 0.0f);

    for (unsigned blk : {0u, 16u, 18u, 21u}) {
        std::memset(&g_prep_sm, 0xA5, sizeof(g_prep_sm));
        cta.run(256, dim3(blk, 1u, 0u), dim3(25u, 2u, 1u), [&]() {
            q4_prep_fp16_window_musa_kernel<16, 2>(
                qg.data(), kraw.data(), vraw.data(), nullptr, nullptr,
                q_out.data(), k_fp16.data(), v_fp16.data(),
                ik_raw.data(), nullptr, ring.data(), pool.data(),
                4, n_rot, theta_scale, 2, 10, rows, eps, nullptr,
                iq_raw.data(), nullptr, iq_out.data(), idx_heads, 0);
        });
    }
    require(v_fp16[(size_t(3) * size_t(n_kv) + 0u) * 256u + 0u] == __half_as_ushort(__float2half_rn(0.75f)),
            "MODE 2 V store mismatch");
    require(isfinite(q_out[size_t(n_head) * 256u + 0u]) && q_out[size_t(n_head) * 256u + 0u] != 0.0f,
            "MODE 1 Q output zero/nonfinite");
    require(isfinite(iq_out[size_t(idx_heads) * 128u + 0u]) && iq_out[size_t(idx_heads) * 128u + 0u] != 0.0f,
            "MODE 4 idx_q output zero/nonfinite");
}

int main() {
    try {
        FiberCTA cta;
        const PrepIdxKCase cases[] = {
            {"r1_pos3_pool_exact",       1,  3, 10, 4, 64, false, false},
            {"r4_pos2_cross_block4",     4,  2, 20, 4, 64, false, false},
            {"r8_pos0_double_pool",      8,  0, 30, 4, 64, false, false},
            {"r4_pos30_ring_wrap_at",    4, 30, 50, 4, 64, true,  false},
            {"r2_pos3_null_norm",        2,  3, 15, 4, 64, false, true},
        };
        for (const auto& tc : cases) run_idx_k_case(cta, tc);
        run_mode124_smoke(cta);
        std::printf("R3_LIVE_256T_PASS\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "R3_LIVE_256T_FAIL: %s\n", e.what());
        return 1;
    }
}
'''

    cpp = "\n".join([
        FIBER_COMMON_PRELUDE, common, s_prep, "static Q4PrepFp16Smem g_prep_sm;",
        body_fn, win_fn, driver,
    ])
    exe = compile_cached_cpp(cpp, f"{tag}_r3_256t")
    p = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


# =============================================================================
# Section 5: Closed-Loop Golden Fixture & 9 Scalpel Single-Fault Mutants (R4)
# =============================================================================

def build_golden_sources(qwen4_raw: str, cuda_raw: str, hip_raw: str) -> Tuple[str, str, str]:
    """Synthesize an independent Wave X8-D compliant golden reference from current repo files."""
    # 1. Default-ON HERD_MUSA_WO_PERHEAD128 in both seams files
    old_env = """        const char* v = std::getenv("HERD_MUSA_WO_PERHEAD128");
        if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;
        if (v[0] == '1' && v[1] == '\\0') return true;"""
    new_env = """        const char* v = std::getenv("HERD_MUSA_WO_PERHEAD128");
        if (!v || !*v || (v[0] == '1' && v[1] == '\\0')) return true;
        if (v[0] == '0' && v[1] == '\\0') return false;"""

    g_qwen4 = qwen4_raw.replace(old_env, new_env, 1) if old_env in qwen4_raw else qwen4_raw
    g_cuda = cuda_raw.replace(old_env, new_env, 1) if old_env in cuda_raw else cuda_raw
    g_hip = hip_raw

    # 2. Golden R2: defer qg_gate row offset into ov_fp16_scan_core epilogue & pass raw args
    old_core_if = """        void* ph_ptr = ph128_out;
        const float* qg_ptr = qg_gate_row;
        if (ph_ptr != nullptr && qg_ptr != nullptr) {
            const int ptid = fp16_fresh_tid();
            const int phh = ptid >> 4;
            const int pl16 = ptid & 15;
            const int phead = sm.s_args.kh * 8 + phh;
            // 0-shfl +0 B SMEM PerHead128 fused sigmoid + 2x128 compact U8 quantization.
            const float4* gp = reinterpret_cast<const float4*>(
                qg_ptr + size_t(phead) * 512u + 256u + size_t(pl16 * 16));"""
    new_core_if = """        void* ph_ptr = ph128_out;
        const float* qg_ptr = qg_gate_row;
        if (ph_ptr != nullptr && qg_ptr != nullptr && sm.s_args.ph128_total_rows > 0) {
            const int ptid = fp16_fresh_tid();
            const int phh = ptid >> 4;
            const int pl16 = ptid & 15;
            const int phead = sm.s_args.kh * 8 + phh;
            // 0-shfl +0 B SMEM PerHead128 fused sigmoid + 2x128 compact U8 quantization.
            const float4* gp = reinterpret_cast<const float4*>(
                qg_ptr + (size_t(sm.s_args.ph128_row_idx) * size_t(sm.s_args.heads) + size_t(phead)) * 512u +
                256u + size_t(pl16 * 16));"""
    if old_core_if in g_hip:
        g_hip = g_hip.replace(old_core_if, new_core_if, 1)

    g_hip = g_hip.replace(
        "qg_gate ? (qg_gate + size_t(row_idx) * size_t(heads) * 512u) : nullptr,",
        "qg_gate,",
    )
    old_seqs4_true = """    if constexpr (DirectSplit1) {
        const bool do_ph128 = (qg_gate != nullptr && ph128_out != nullptr && ph128_total_rows > 0);
        const int row_idx = rb + t;
        const float* qg_row = do_ph128 ? (qg_gate + size_t(row_idx) * size_t(heads) * 512u) : nullptr;
        ov_fp16_scan_core<false, true>(
            sm,
            q + q_off, kc, vc,
            sc ? (sc + rec_off) : nullptr,
            out + q_off,
            heads, kv_heads, kh, split, splits, stride, n_keys, scale,
            nullptr, qg_row, do_ph128 ? ph128_out : nullptr,
            do_ph128 ? ph128_total_rows : 0, row_idx);"""
    new_seqs4_true = """    if constexpr (DirectSplit1) {
        const int row_idx = rb + t;
        ov_fp16_scan_core<false, true>(
            sm,
            q + q_off, kc, vc,
            sc ? (sc + rec_off) : nullptr,
            out + q_off,
            heads, kv_heads, kh, split, splits, stride, n_keys, scale,
            nullptr, qg_gate, ph128_out, ph128_total_rows, row_idx);"""
    if old_seqs4_true in g_hip:
        g_hip = g_hip.replace(old_seqs4_true, new_seqs4_true, 1)

    # 3. Golden R3: guard sm.sv[itid] = m * m with `if (itid < kIdxDim)` & stash integer scalars in sm.sv[128..]
    old_m3_sq = """                    m = sum * (1.0f / float(idx_block));
                }
                sm.sv[itid] = m * m;"""
    new_m3_sq = """                    m = sum * (1.0f / float(idx_block));
                    sm.sv[itid] = m * m;
                }"""
    if old_m3_sq in g_hip:
        g_hip = g_hip.replace(old_m3_sq, new_m3_sq, 1)

    old_win_idxk = """    if (has_idx_k && blk == kKvEnd) {
        if (r != 0) return;
        const long long p0_idx = at ? at[0] : pos;
#pragma unroll 1
        for (int t = 0; t < rows; ++t) {
            const long long p = at ? at[2 * t] : (pos + t);
            const long long trn = at ? at[2 * t + 1] : (turn0 + t);
            q4_prep_fp16_body<3, N_HEAD, N_KV>(
                sm,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr,
                idx_kraw + size_t(t) * kIdxDim, idx_kraw,
                idx_k_norm, idx_raw_ring, idx_pool, idx_block,
                n_rot, theta_scale, p, p0_idx, trn, eps);
            if (t + 1 < rows) __syncthreads();
        }
        return;
    }"""
    new_win_idxk = """    if (has_idx_k && blk == kKvEnd) {
        if (r != 0) return;
        long long* s_ll = reinterpret_cast<long long*>(&sm.sv[128]);
        int* s_i = reinterpret_cast<int*>(&sm.sv[136]);
        if (threadIdx.x == 0) {
            s_ll[0] = at ? at[0] : pos;
            s_ll[1] = pos;
            s_ll[2] = turn0;
            s_i[0] = rows;
            s_i[1] = idx_block;
            s_i[2] = n_rot;
        }
        __syncthreads();
#pragma unroll 1
        for (int t = 0; t < s_i[0]; ++t) {
            const long long p0_idx = s_ll[0];
            const long long p = at ? at[2 * t] : (s_ll[1] + t);
            const long long trn = at ? at[2 * t + 1] : (s_ll[2] + t);
            q4_prep_fp16_body<3, N_HEAD, N_KV>(
                sm,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr,
                idx_kraw + size_t(t) * kIdxDim, idx_kraw,
                idx_k_norm, idx_raw_ring, idx_pool, s_i[1],
                s_i[2], theta_scale, p, p0_idx, trn, eps);
            if (t + 1 < s_i[0]) __syncthreads();
        }
        return;
    }"""
    if old_win_idxk in g_hip:
        g_hip = g_hip.replace(old_win_idxk, new_win_idxk, 1)

    return g_qwen4, g_cuda, g_hip


# =============================================================================
# Section 6: Unit Tests (R1, R2, R3 on Live Repo + R4 Closed-Loop Meta-QA)
# =============================================================================

class TestWaveX8dQsaVgpr64AndPh128Default(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.qwen4_src = SEAMS_QWEN4_PATH.read_text(encoding="utf-8")
        cls.cuda_src = SEAMS_CUDA_PATH.read_text(encoding="utf-8")
        cls.hip_src = QSA_FP16_HIP_PATH.read_text(encoding="utf-8")

    def test_r1_wo_perhead128_default_on_fail_closed(self) -> None:
        static_errs = audit_r1_env_static(self.qwen4_src, self.cuda_src)
        live_errs = run_r1_env_live_matrix(self.qwen4_src, self.cuda_src, tag="live_r1")
        all_errs = static_errs + live_errs
        self.assertEqual(
            all_errs, [],
            "R1_WO_PERHEAD128_DEFAULT_ON_FAIL_CLOSED violations:\n"
            + "\n".join(f"  [{c}] {m}" for c, m in all_errs),
        )

    def test_r2_ov_fp16_scan_deferred_qg_offset_0ulp(self) -> None:
        static_errs = audit_r2_ov_fp16_scan_static(self.hip_src)
        self.assertEqual(
            static_errs, [],
            "R2_OV_FP16_SCAN_DEFERRED_QG_OFFSET_0ULP static violations:\n"
            + "\n".join(f"  [{c}] {m}" for c, m in static_errs),
        )
        rc, out, err = build_and_run_r2_scan_live(self.hip_src, tag="live_r2")
        self.assertEqual(rc, 0, f"R2 live 128T simulation failed (rc={rc}): out={out!r} err={err!r}")
        self.assertIn("R2_LIVE_128T_PASS", out)

    def test_r3_prep_window_idx_k_smem_stash_0ulp(self) -> None:
        static_errs = audit_r3_prep_window_static(self.hip_src)
        self.assertEqual(
            static_errs, [],
            "R3_PREP_WINDOW_IDX_K_SMEM_STASH_0ULP static violations:\n"
            + "\n".join(f"  [{c}] {m}" for c, m in static_errs),
        )
        rc, out, err = build_and_run_r3_prep_live(self.hip_src, tag="live_r3")
        self.assertEqual(rc, 0, f"R3 live 256T simulation failed (rc={rc}): out={out!r} err={err!r}")
        self.assertIn("R3_LIVE_256T_PASS", out)

    def test_r4_adversarial_single_fault_mutants_and_golden_zero_fp(self) -> None:
        g_qwen4, g_cuda, g_hip = build_golden_sources(self.qwen4_src, self.cuda_src, self.hip_src)

        # 1. Golden Zero-False-Positive gate across R1, R2, R3 (static + live!)
        self.assertEqual(audit_r1_env_static(g_qwen4, g_cuda), [], "Golden failed R1 static")
        self.assertEqual(run_r1_env_live_matrix(g_qwen4, g_cuda, tag="golden_r1"), [], "Golden failed R1 live")
        self.assertEqual(audit_r2_ov_fp16_scan_static(g_hip), [], "Golden failed R2 static")
        rc2, out2, err2 = build_and_run_r2_scan_live(g_hip, tag="golden_r2")
        self.assertEqual(rc2, 0, f"Golden failed R2 live: rc={rc2} out={out2!r} err={err2!r}")
        self.assertEqual(audit_r3_prep_window_static(g_hip), [], "Golden failed R3 static")
        rc3, out3, err3 = build_and_run_r3_prep_live(g_hip, tag="golden_r3")
        self.assertEqual(rc3, 0, f"Golden failed R3 live: rc={rc3} out={out3!r} err={err3!r}")

        # 2. 10 Scalpel single-fault mutants MUST ALL BE KILLED!
        def flip_default_on_to_off(src: str, fn_sig: str) -> str:
            pos = src.find(fn_sig)
            self.assertGreater(pos, 0, f"Cannot find `{fn_sig}` for mutant")
            old_s = "if (!v || !*v || (v[0] == '1' && v[1] == '\\0')) return true;\n        if (v[0] == '0' && v[1] == '\\0') return false;"
            new_s = "if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;\n        if (v[0] == '1' && v[1] == '\\0') return true;"
            idx = src.find(old_s, pos)
            self.assertGreater(idx, pos, f"Cannot find default-ON clause inside `{fn_sig}`")
            return src[:idx] + new_s + src[idx + len(old_s) :]

        # M1: seams_qwen4 default OFF
        m1_qwen4 = flip_default_on_to_off(g_qwen4, "bool musa_wo_perhead128_enabled()")
        self.assertNotEqual(m1_qwen4, g_qwen4)
        self.assertTrue(run_r1_env_live_matrix(m1_qwen4, g_cuda, tag="m1"), "M1_seams_qwen4_default_off SURVIVED!")

        # M2: seams_cuda default OFF
        m2_cuda = flip_default_on_to_off(g_cuda, "bool q4_wo_perhead128_enabled()")
        self.assertNotEqual(m2_cuda, g_cuda)
        self.assertTrue(run_r1_env_live_matrix(g_qwen4, m2_cuda, tag="m2"), "M2_seams_cuda_default_off SURVIVED!")

        # M3: seams_cuda invalid env does not abort
        fn_pos = g_cuda.find("bool q4_wo_perhead128_enabled()")
        ab_pos = g_cuda.find("std::abort();", fn_pos)
        self.assertGreater(ab_pos, fn_pos)
        m3_cuda = g_cuda[:ab_pos] + "return false;" + g_cuda[ab_pos + len("std::abort();") :]
        self.assertTrue(audit_r1_env_static(g_qwen4, m3_cuda), "M3 static check missed missing abort!")
        self.assertTrue(run_r1_env_live_matrix(g_qwen4, m3_cuda, tag="m3"), "M3 live check missed missing abort!")

        # M4: seqs4<true> pre-offsets qg_gate -> Double-Offset Bug (both static AND live 128T kill!)
        s4_pos = g_hip.find("ov_fp16_seqs4_scan_kernel(")
        s4_call = g_hip.find("ov_fp16_scan_core<false, true>", s4_pos)
        s4_qg = g_hip.find("qg_gate,", s4_call)
        self.assertGreater(s4_qg, s4_call)
        m4_hip = (
            g_hip[:s4_qg]
            + "qg_gate ? (qg_gate + size_t(rb + t) * size_t(heads) * 512u) : nullptr,"
            + g_hip[s4_qg + len("qg_gate,") :]
        )
        self.assertNotEqual(m4_hip, g_hip)
        self.assertTrue(audit_r2_ov_fp16_scan_static(m4_hip), "M4 static missed seqs4 pre-offset!")
        rc_m4, _, _ = build_and_run_r2_scan_live(m4_hip, tag="m4")
        self.assertNotEqual(rc_m4, 0, "M4_seqs4_preoffset_double_offset SURVIVED live 128T!")

        # M5: dense_window forgets to remove pre-offset -> Double-Offset Bug (both static AND live 128T kill!)
        dw_pos = g_hip.find("ov_fp16_dense_window_kernel(")
        dw_call = g_hip.find("ov_fp16_scan_core<false, DirectSplit1>", dw_pos)
        qg_pos = g_hip.find("qg_gate,", dw_call)
        self.assertGreater(qg_pos, dw_call)
        m5_hip = (
            g_hip[:qg_pos]
            + "qg_gate ? (qg_gate + size_t(row_idx) * size_t(heads) * 512u) : nullptr,"
            + g_hip[qg_pos + len("qg_gate,") :]
        )
        self.assertTrue(audit_r2_ov_fp16_scan_static(m5_hip), "M5 static missed dense_window pre-offset!")
        rc_m5, _, _ = build_and_run_r2_scan_live(m5_hip, tag="m5")
        self.assertNotEqual(rc_m5, 0, "M5_dense_window_double_offset SURVIVED live 128T!")

        # M6: scan_core drops row_idx offset in epilogue (both static AND live 128T kill!)
        m6_hip, m6_n = re.subn(
            r"\(\s*size_t\s*\(\s*sm\.s_args\.ph128_row_idx\s*\)\s*\*\s*size_t\s*\(\s*sm\.s_args\.heads\s*\)\s*\+\s*size_t\s*\(\s*phead\s*\)\s*\)\s*\*\s*512u",
            "size_t(phead) * 512u",
            g_hip,
            count=1,
        )
        self.assertEqual(m6_n, 1, "M6 failed to locate deferred row_idx offset in scan_core")
        self.assertTrue(audit_r2_ov_fp16_scan_static(m6_hip), "M6 static missed dropped row_idx offset!")
        rc_m6, _, _ = build_and_run_r2_scan_live(m6_hip, tag="m6")
        self.assertNotEqual(rc_m6, 0, "M6_scan_core_drop_row_idx_offset SURVIVED live 128T!")

        # M7: prep MODE==3 removes `if (itid < kIdxDim)` guard -> clobbers sm.sv[128..255] (static + live 256T kill!)
        m7_hip, m7_n = re.subn(
            r"if\s*\(\s*itid\s*<\s*kIdxDim\s*\)\s*sm\.sv\s*\[\s*itid\s*\]\s*=\s*m\s*\*\s*m\s*;",
            "sm.sv[itid] = m * m;",
            g_hip,
            count=1,
        )
        if m7_n == 0:
            m7_hip, m7_n = re.subn(
                r"(m\s*=\s*sum\s*\*\s*\(\s*1\.0f\s*/\s*float\s*\(\s*idx_block\s*\)\s*\)\s*;\s*)\n\s*sm\.sv\s*\[\s*itid\s*\]\s*=\s*m\s*\*\s*m\s*;\s*\n(\s*\})",
                r"\1\n\2\n                sm.sv[itid] = m * m;",
                g_hip,
                count=1,
            )
        self.assertEqual(m7_n, 1, "M7 failed to locate guarded sm.sv[itid] = m * m in MODE==3")
        self.assertTrue(audit_r3_prep_window_static(m7_hip), "M7 static missed unguarded sm.sv[itid]=m*m!")
        rc_m7, _, err_m7 = build_and_run_r3_prep_live(m7_hip, tag="m7")
        self.assertNotEqual(rc_m7, 0, "M7_prep_mode3_drop_kidxdim_guard SURVIVED live 256T!")
        self.assertTrue(
            "SMEM_STASH_CLOBBER" in err_m7 or "DIVERGENT_SYNCTHREADS" in err_m7,
            f"M7 failed for unexpected reason: {err_m7!r}",
        )

        # M8: prep window drops `if (t + 1 < ...) __syncthreads();`
        win_pos = g_hip.find("q4_prep_fp16_window_musa_kernel(")
        self.assertGreater(win_pos, 0)
        span_m8 = find_loop_tail_sync_span(g_hip[win_pos:])
        self.assertIsNotNone(span_m8, "M8 failed to locate loop tail sync in window kernel")
        s8_a, s8_b = win_pos + span_m8[0], win_pos + span_m8[1]
        m8_hip = g_hip[:s8_a] + "// MUTANT M8: dropped loop barrier" + g_hip[s8_b:]
        self.assertNotEqual(m8_hip, g_hip)
        self.assertTrue(audit_r3_prep_window_static(m8_hip), "M8_prep_window_drop_loop_sync SURVIVED static!")

        # M9: Fp16ScanSmem stashes uint64_t pointer (mcc 4.3.0 addrspace(1) violation!)
        m9_hip = g_hip.replace(
            "        float scale;\n    } s_args;",
            "        float scale;\n        uint64_t qg_ptr_u64;\n    } s_args;",
            1,
        )
        self.assertNotEqual(m9_hip, g_hip)
        m9_errs = audit_r2_ov_fp16_scan_static(m9_hip)
        self.assertTrue(any(c == "R2_SCAN_SMEM_PTR_STASH_FORBIDDEN" for c, _ in m9_errs),
                        f"M9_scan_smem_inttoptr_ptr_stash SURVIVED: {m9_errs}")

        # M10: selected_kernel forgets to remove pre-offset -> Double-Offset Bug (static + live 128T kill!)
        sel_pos = g_hip.find("ov_fp16_selected_kernel(")
        sel_call = g_hip.find("ov_fp16_scan_core<true, DirectSplit1>", sel_pos)
        sel_qg = g_hip.find("qg_gate,", sel_call)
        self.assertGreater(sel_qg, sel_call)
        m10_hip = (
            g_hip[:sel_qg]
            + "qg_gate ? (qg_gate + size_t(row_idx) * size_t(heads) * 512u) : nullptr,"
            + g_hip[sel_qg + len("qg_gate,") :]
        )
        self.assertTrue(audit_r2_ov_fp16_scan_static(m10_hip), "M10 static missed selected pre-offset!")
        rc_m10, _, _ = build_and_run_r2_scan_live(m10_hip, tag="m10")
        self.assertNotEqual(rc_m10, 0, "M10_selected_double_offset SURVIVED live 128T!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
