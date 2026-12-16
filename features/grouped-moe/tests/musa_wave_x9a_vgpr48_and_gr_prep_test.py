#!/usr/bin/env python3
"""Wave X9-A Independent Adversarial TDD RED/GREEN Verification Suite.

Covers the 4 high-frequency kernels pushed below the <= 48 VGPR (3-Wave) cliff:
  1. `imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel`   (`imma_u4_experts.hip`)
     - Deferred high-half `x_u32[256+tid]` reload in `SPLIT_PROJ` (zero pre-Pass-0 hi loads)
  2. `imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel` (`imma_u4_experts.hip`)
     - Mid-block `asm volatile("" ::: "memory")` between `w.y` and `w.z` in `dp_u4_r2`
     - Early `sh` retirement in `SERIAL_TILE && tile == 1` (reduce `a0_0` before `if (has1)` `s_red`)
  3. `imma_u4_c64_perhead128_256cta_rN_kernel`              (`imma_u4_experts.hip`)
     - >= 3 mid-block `asm volatile("" ::: "memory")` fences separating all 4 `dp_u4_w` beats
     - Zero loop `"+R"(p)` and zero multi-operand `"+R"` (blocks mcc 4.3.0 register blowup)
     - Epilogue scalar recomputation & `s_ep[2..3]` reuse in `load_chunk`
  4. `imma_gr_prep_norm_quant_kernel`                       (`imma_repack.hip`)
     - Staggered half-step prefetch (4 concurrent `float4`, `d4_cur += 512u`, no `d0_nxt`/`d1_nxt`)
     - Strict serial `k = 0..n_used-1` FMA order (0-ULP non-associative exactness) + `rbuf` union

Ordered Requirement List (N = 5):
  R1_GU_SUBR2_DEFERRED_HI_AND_STATIC
  R2_DOWN_SUBR2_EARLY_SH_RETIRE_AND_MID_ASM
  R3_PERHEAD128_3ASM_AND_NO_MULTI_OP_PLUS_R
  R4_GR_PREP_STAGGERED_HALFSTEP_0ULP
  R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS

Pure CPU (g++ -std=c++20 256-fiber ucontext + Byte-Granular Guarded SMEM + PROT_NONE mmap guards).
Never touches remote GPU.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import signal
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
U4_SRC_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
REPACK_SRC_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
FAST_MATH_HDR_DIR = REPO_ROOT / "features" / "musa-compat" / "include"

K_GU_SUBR2 = "imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel"
K_DOWN_SUBR2 = "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel"
K_PH128 = "imma_u4_c64_perhead128_256cta_rN_kernel"
K_GR_PREP = "imma_gr_prep_norm_quant_kernel"

ORDERED_REQS = (
    "R1_GU_SUBR2_DEFERRED_HI_AND_STATIC",
    "R2_DOWN_SUBR2_EARLY_SH_RETIRE_AND_MID_ASM",
    "R3_PERHEAD128_3ASM_AND_NO_MULTI_OP_PLUS_R",
    "R4_GR_PREP_STAGGERED_HALFSTEP_0ULP",
    "R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS",
)

MUSA_DEV_MACROS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": 1,
    "__MUSA_ARCH__": 210,
    "__MUSACC__": 1,
    "__CUDA_ARCH__": None,
    "__HIP_DEVICE_COMPILE__": None,
}
MUSA_HOST_MACROS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": 1,
    "__MUSA_ARCH__": None,
    "__MUSACC__": None,
    "__CUDA_ARCH__": None,
    "__HIP_DEVICE_COMPILE__": None,
}
NON_MUSA_MACROS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": None,
    "__MUSA_ARCH__": None,
    "__MUSACC__": None,
    "__CUDA_ARCH__": None,
    "__HIP_DEVICE_COMPILE__": None,
}

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x9a_vgpr48_gr_prep_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)

SHFL_RE = re.compile(r"\b__shfl(?:_sync|_up_sync|_down_sync|_xor_sync|_up|_down|_xor)?\s*\(")
BALLOT_RE = re.compile(r"\b__(?:ballot|all|any)(?:_sync)?\s*\(")
ATOMIC_RE = re.compile(r"\batomic(?:Add|Sub|Max|Min|Exch|CAS|And|Or|Xor|Inc|Dec)\s*\(")
MUSA_INTRINSIC_RE = re.compile(r"\b__musa_[A-Za-z0-9_]+\b")
PLUS_R_RE = re.compile(r'"\+R"')
MULTI_OP_PLUS_R_RE = re.compile(
    r'asm\s+volatile\s*\([^;]*:[^{;]*\"\+R\"[^;]*\"\+R\"',
    re.DOTALL,
)
LOOP_PLUS_R_P_RE = re.compile(r'asm\s+volatile\s*\([^;]*\"\+R\"\s*\(\s*p\s*\)', re.DOTALL)
MID_MEM_ASM_RE = re.compile(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)')
RBUF_UNION_RE = re.compile(
    r"__shared__\s+union\s*\{\s*float\s+wmax\s*\[\s*8\s*\]\s*;\s*uint32_t\s+wsum\s*\[\s*8\s*\]\s*;\s*\}\s*rbuf\s*;",
    re.DOTALL,
)
RAW_EXP_RE = re.compile(r"(?<![A-Za-z0-9_:.])(?:__)?expf\s*\(")
RAW_RSQRT_RE = re.compile(r"(?<![A-Za-z0-9_:.])rsqrtf\s*\(")


# =============================================================================
# Section 1: Comment Stripping, Preprocessor Slicing, AST Extraction & Build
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


def _eval_pp_expr(expr: str, macros: Dict[str, Optional[int]]) -> bool:
    s = expr.strip()

    def repl_def(m: re.Match) -> str:
        name = m.group(1) or m.group(2)
        return "1" if macros.get(name) is not None else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_def, s)
    s = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(macros[m.group(1)]) if macros.get(m.group(1)) is not None else "0", s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_view(src: str, macros: Dict[str, Optional[int]]) -> str:
    """Line-preserving conditional preprocessor evaluation."""
    out: List[str] = []
    stack: List[Tuple[bool, bool, bool]] = []  # (parent_active, branch_taken, cur_active)
    for line in src.splitlines(keepends=True):
        s = line.lstrip()
        if s.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", s)
            if m:
                kw, rest = m.group(1), m.group(2)
                parent_act = stack[-1][2] if stack else True
                if kw == "ifdef":
                    cond = macros.get(rest.strip().split()[0]) is not None
                    cur = parent_act and cond
                    stack.append((parent_act, cond, cur))
                elif kw == "ifndef":
                    cond = macros.get(rest.strip().split()[0]) is None
                    cur = parent_act and cond
                    stack.append((parent_act, cond, cur))
                elif kw == "if":
                    cond = _eval_pp_expr(rest, macros)
                    cur = parent_act and cond
                    stack.append((parent_act, cond, cur))
                elif kw == "elif" and stack:
                    pa, taken, _ = stack.pop()
                    cond = (not taken) and _eval_pp_expr(rest, macros)
                    stack.append((pa, taken or cond, pa and cond))
                elif kw == "else" and stack:
                    pa, taken, _ = stack.pop()
                    cur = pa and (not taken)
                    stack.append((pa, True, cur))
                elif kw == "endif" and stack:
                    stack.pop()
                out.append("\n")
                continue
        active = stack[-1][2] if stack else True
        out.append(line if active else "\n")
    return "".join(out)


def find_matching_delim(src: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_pos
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
                i += 1
            i += 2
            continue
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                elif src[i] == q:
                    i += 1
                    break
                else:
                    i += 1
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unmatched {open_ch} at {open_pos}")


def find_matching_brace(src: str, open_pos: int) -> int:
    return find_matching_delim(src, open_pos, "{", "}")


def extract_definition(src: str, name: str, required: bool = True) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        pos = m.start()
        # Reject call sites / pointer calls
        ls = src.rfind("\n", 0, pos) + 1
        prefix_line = src[ls:pos].strip()
        if prefix_line.endswith((".", "->", "::", "=", "(", ",", "return", "!", "+", "-", "*", "/")):
            continue
        p_open = m.end() - 1
        try:
            p_close = find_matching_delim(src, p_open, "(", ")")
        except ValueError:
            continue
        j = p_close + 1
        while j < len(src) and src[j] in " \t\r\n":
            j += 1
        # Allow trailing qualifiers (noexcept, const)
        while True:
            qm = re.match(r"(?:const|noexcept)\b", src[j:])
            if not qm:
                break
            j += qm.end()
            while j < len(src) and src[j] in " \t\r\n":
                j += 1
        if j >= len(src) or src[j] != "{":
            continue
        b_close = find_matching_brace(src, j)
        # Walk back up to include template<...> / __global__ / __device__ lines
        start = ls
        lines_before = src[:ls].splitlines(keepends=True)
        k = len(lines_before) - 1
        while k >= 0:
            s = lines_before[k].strip()
            if not s:
                break
            if (
                s.startswith(("template", "__global__", "__device__", "__host__", "__forceinline__", "static", "inline"))
                or "__launch_bounds__" in s
            ):
                start -= len(lines_before[k])
                k -= 1
            else:
                break
        return src[start : b_close + 1]
    if required:
        raise AssertionError(f"Missing definition for `{name}`")
    return None


def extract_brace_after(src: str, pattern: str) -> Optional[Tuple[str, int, int]]:
    m = re.search(pattern, src)
    if not m:
        return None
    ob = src.find("{", m.end())
    if ob < 0:
        return None
    cb = find_matching_brace(src, ob)
    return src[m.start() : cb + 1], m.start(), cb + 1


def find_local_stack_arrays(body: str) -> List[str]:
    """Detect non-__shared__ non-constexpr local arrays risking LMEM spill."""
    hits: List[str] = []
    # Strip __shared__ declarations (including struct/union blocks)
    cleaned = body
    while True:
        m = re.search(r"\b__shared__\b", cleaned)
        if not m:
            break
        rest = cleaned[m.end() :]
        sm = re.search(r"[{;]", rest)
        if not sm:
            break
        if sm.group(0) == ";":
            end = m.end() + sm.end()
        else:
            cb = find_matching_brace(cleaned, m.end() + sm.start())
            semi = cleaned.find(";", cb)
            end = (semi + 1) if semi >= 0 else (cb + 1)
        cleaned = cleaned[: m.start()] + " " + cleaned[end:]

    arr_re = re.compile(
        r"(?<!\w)(?:const\s+)?(?:float|double|int|unsigned|int32_t|uint32_t|int64_t|uint64_t|"
        r"int16_t|uint16_t|int8_t|uint8_t|half|__half|float2|float4|uint2|uint4|char|bool)\s+"
        r"([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*(?:=|;|\{)"
    )
    for m in arr_re.finditer(cleaned):
        ls = cleaned.rfind("\n", 0, m.start()) + 1
        line_pre = cleaned[ls : m.start()]
        if any(kw in line_pre for kw in ("static", "constexpr", "typedef", "using", "struct", "union")):
            continue
        hits.append(f"{m.group(1)}[{m.group(2).strip()}]")
    return hits


def strip_inline_asm(src: str) -> str:
    s = re.sub(r"asm\s+volatile\s*\([^;]*\)\s*;", "", src)
    s = re.sub(r"static_assert\s*\([^;]*\bsizeof\b[^;]*\)\s*;", "", s)
    return s


def compile_cached_cpp(cpp_code: str, tag: str) -> pathlib.Path:
    h = hashlib.sha256(cpp_code.encode("utf-8")).hexdigest()[:16]
    src_p = BUILD_CACHE / f"{tag}_{h}.cpp"
    exe_p = BUILD_CACHE / f"{tag}_{h}.bin"
    if exe_p.exists():
        return exe_p
    src_p.write_text(cpp_code, encoding="utf-8")
    tmp_exe = BUILD_CACHE / f"{tag}_{h}_{os.getpid()}.tmp"
    cmd = [
        "g++",
        "-std=c++20",
        "-O2",
        f"-I{FAST_MATH_HDR_DIR}",
        str(src_p),
        "-o",
        str(tmp_exe),
    ]
    res = subprocess.run(cmd, text=True, capture_output=True)
    if res.returncode != 0:
        raise AssertionError(
            f"g++ compile failed for {tag} ({src_p}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    os.replace(tmp_exe, exe_p)
    return exe_p


def measure_ph128_smem_gpp(kdef_musa: str) -> Dict[int, int]:
    """Measure exact static raw SMEM bytes of perhead128_256cta via g++ sizeof for R in {2, 4, 8}."""
    # Extract all __shared__ declarations inside kernel body
    b0 = kdef_musa.find("{")
    body = kdef_musa[b0 + 1 : -1]
    decls: List[str] = []
    pos = 0
    while True:
        m = re.search(r"\b__shared__\b", body[pos:])
        if not m:
            break
        start = pos + m.start()
        rest = body[pos + m.end() :]
        sm = re.search(r"[{;]", rest)
        if not sm:
            break
        if sm.group(0) == ";":
            end = pos + m.end() + sm.end()
        else:
            cb = find_matching_brace(body, pos + m.end() + sm.start())
            semi = body.find(";", cb)
            end = (semi + 1) if semi >= 0 else (cb + 1)
        d = body[start:end].replace("__shared__", "").strip()
        decls.append(d)
        pos = end

    if not decls:
        raise AssertionError("No __shared__ declarations found in perhead128")

    # Build a struct per R to get exact sum of sizeof each __shared__ symbol
    var_names: List[str] = []
    for d in decls:
        nm = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\])*\s*;$", d)
        if not nm:
            raise AssertionError(f"Cannot parse __shared__ var name from: {d}")
        var_names.append(nm.group(1))

    sum_expr = " + ".join(f"sizeof({v})" for v in var_names)
    cpp = (
        "#include <cstdint>\n#include <cstdio>\n"
        "template <int R> size_t measure() {\n"
        "    constexpr int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);\n"
        "    constexpr int k_p = kStride >> 5;\n"
        + "\n".join("    " + d for d in decls)
        + f"\n    return {sum_expr};\n}}\n"
        'int main() { std::printf("%zu %zu %zu\\n", measure<2>(), measure<4>(), measure<8>()); return 0; }\n'
    )
    exe = compile_cached_cpp(cpp, "ph128_smem_probe")
    res = subprocess.run([str(exe)], text=True, capture_output=True, check=True)
    vals = [int(x) for x in res.stdout.strip().split()]
    return {2: vals[0], 4: vals[1], 8: vals[2]}


# =============================================================================
# Section 2: Static Dual-View Auditors (R1..R4)
# =============================================================================

def audit_r1_gu_subr2(u4_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    dev_src = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    host_src = strip_comments(preprocess_view(u4_src, MUSA_HOST_MACROS))
    non_musa_src = strip_comments(preprocess_view(u4_src, NON_MUSA_MACROS))

    k_dev = extract_definition(dev_src, K_GU_SUBR2, required=False)
    if k_dev is None:
        return [("R1_GU_MISSING", f"{K_GU_SUBR2} missing in MUSA device view")]

    if "__launch_bounds__(256, 4)" not in k_dev:
        errs.append(("R1_GU_LAUNCH_BOUNDS", "missing __launch_bounds__(256, 4)"))
    if SHFL_RE.search(k_dev):
        errs.append(("R1_GU_SHFL_FORBIDDEN", "forbidden __shfl* in gu_subr2"))
    if BALLOT_RE.search(k_dev):
        errs.append(("R1_GU_BALLOT_FORBIDDEN", "forbidden __ballot/__all/__any in gu_subr2"))
    if ATOMIC_RE.search(k_dev):
        errs.append(("R1_GU_ATOMIC_FORBIDDEN", "forbidden atomic* in gu_subr2"))
    if "herd::musa_math::sigmoidf_fast" not in k_dev:
        errs.append(("R1_GU_SFU_MISSING", "must use herd::musa_math::sigmoidf_fast"))
    if "(9u - kTiles) * 256u" not in k_dev:
        errs.append(("R1_GU_KTILES_STRIDE", "missing `(9u - kTiles) * 256u` weight stride anchor"))
    if "static_assert(sizeof(s_ti_u) == sizeof(int32_t) * kMaxSlots" not in k_dev:
        errs.append(("R1_GU_STI_ASSERT", "missing s_ti_u static_assert"))

    n_shared = len(re.findall(r"\b__shared__\b", k_dev))
    if n_shared != 2:
        errs.append(("R1_GU_EXTRA_SMEM", f"expected strictly 2 __shared__ unions (sm, s_ti_u), got {n_shared}"))

    larr = find_local_stack_arrays(k_dev)
    if larr:
        errs.append(("R1_GU_LOCAL_ARRAY_LMEM", f"local stack arrays risk LMEM: {larr}"))

    # Check host & non-MUSA view safety
    for vtag, vsrc in (("musa_host", host_src), ("non_musa", non_musa_src)):
        kv = extract_definition(vsrc, K_GU_SUBR2, required=False)
        if kv is not None:
            if MUSA_INTRINSIC_RE.search(kv):
                errs.append(("R1_GU_HOST_MUSA_LEAK", f"{vtag} view leaks raw __musa_* intrinsic"))
            if PLUS_R_RE.search(kv) and vtag == "non_musa":
                errs.append(("R1_GU_NON_MUSA_PLUS_R", "non-MUSA view leaks +R inline asm"))

    # Core Wave X9-A contract: SPLIT_PROJ must NOT preload x0[256+tid]/x1[256+tid] before Pass 0,
    # and MUST reload high-half inside `if (pass == 0)` swap block with 2 convergent barriers.
    m_pass_loop = re.search(r"for\s*\(\s*int\s+pass\s*=\s*0\s*;\s*pass\s*<\s*2\s*;\s*\+\+pass\s*\)", k_dev)
    if not m_pass_loop:
        errs.append(("R1_GU_PASS_LOOP_MISSING", "missing `for (int pass = 0; pass < 2; ++pass)`"))
        return errs

    m_off_loop = re.search(r"for\s*\(\s*int\s+off\s*=\s*0\s*;\s*off\s*<\s*cnt\s*;\s*off\s*\+=\s*kSubR\s*\)", k_dev)
    if not m_off_loop:
        errs.append(("R1_GU_OFF_LOOP_MISSING", "missing `for (int off = 0; off < cnt; off += kSubR)`"))
        return errs

    pre_pass = k_dev[m_off_loop.start() : m_pass_loop.start()]
    # Detect any unguarded pre-Pass-0 read of [256 + tid] inside SPLIT_PROJ path
    hi_reads_pre = list(re.finditer(r"\[\s*256\s*\+\s*tid\s*\]", pre_pass))
    for hm in hi_reads_pre:
        # Exclude `sm.sx[256 + tid] = x1[tid]` (LHS store to sm.sx, NOT reading x0/x1[256+tid])
        lhs_ctx = pre_pass[max(0, hm.start() - 20) : hm.start()]
        if re.search(r"sm\.sx\s*$", lhs_ctx):
            continue
        # Must be inside `if constexpr (!SPLIT_PROJ)`
        # Find enclosing `if constexpr (!SPLIT_PROJ)` block covering hm.start()
        guarded = False
        for gm in re.finditer(r"if\s+constexpr\s*\(\s*!\s*SPLIT_PROJ\s*\)\s*\{", pre_pass):
            try:
                g_end = find_matching_brace(pre_pass, gm.end() - 1)
            except ValueError:
                continue
            if gm.start() < hm.start() < g_end:
                guarded = True
                break
        if not guarded:
            # Also check single-statement `if constexpr (!SPLIT_PROJ) q0_hi = ...;`
            line_s = pre_pass.rfind("\n", 0, hm.start()) + 1
            if not re.search(r"if\s+constexpr\s*\(\s*!\s*SPLIT_PROJ\s*\)", pre_pass[line_s : hm.start()]):
                errs.append((
                    "R1_GU_SPLIT_PRELOADS_HI_BEFORE_PASS0",
                    "SPLIT_PROJ still reads x0/x1[256 + tid] before Pass 0 K-loop!",
                ))
                break

    # Extract outer `if (pass == 0) { ... }` swap block AFTER inner `for (int k = 0; k < kTiles; ++k)` loop
    pass_body_open = k_dev.find("{", m_pass_loop.end())
    pass_body_close = find_matching_brace(k_dev, pass_body_open)
    pass_body = k_dev[pass_body_open : pass_body_close + 1]
    inner_k_blk = extract_brace_after(pass_body, r"for\s*\(\s*int\s+k\s*=\s*0\s*;\s*k\s*<\s*kTiles\s*;\s*\+\+k\s*\)")
    if not inner_k_blk:
        errs.append(("R1_GU_INNER_K_LOOP_MISSING", "missing inner `for (int k = 0; k < kTiles; ++k)` loop"))
        return errs
    post_k_pass = pass_body[inner_k_blk[2] :]
    swap_blk = extract_brace_after(post_k_pass, r"if\s*\(\s*pass\s*==\s*0\s*\)")
    if not swap_blk:
        errs.append(("R1_GU_SWAP_BLK_MISSING", "missing outer `if (pass == 0) { ... }` swap block after K-loop"))
    else:
        stxt, _, _ = swap_blk
        # Must have >= 2 __syncthreads() (leading WAR + trailing RAW)
        syncs = [m.start() for m in re.finditer(r"\b__syncthreads\s*\(\s*\)", stxt)]
        if len(syncs) < 2:
            errs.append(("R1_GU_SWAP_MISSING_WAR_OR_RAW_SYNC", f"pass==0 swap needs >=2 __syncthreads(), got {len(syncs)}"))
        # Must have `if constexpr (SPLIT_PROJ)` reloading `[256 + tid]` from `sel.x_u32` (or `x_cur`)
        sp_blk = extract_brace_after(stxt, r"if\s+constexpr\s*\(\s*SPLIT_PROJ\s*\)")
        if not sp_blk:
            errs.append(("R1_GU_SWAP_NO_SPLIT_RELOAD", "pass==0 swap missing `if constexpr (SPLIT_PROJ)` deferred hi reload"))
        else:
            sptxt, _, _ = sp_blk
            if "sel.x_u32" not in sptxt:
                errs.append(("R1_GU_SWAP_NO_SEL_XU32", "SPLIT_PROJ deferred reload must read `sel.x_u32`"))
            if not re.search(r"sm\.sx\s*\[\s*tid\s*\].*\[\s*256\s*\+\s*tid\s*\]", sptxt):
                errs.append(("R1_GU_SWAP_NO_X0_HI", "SPLIT_PROJ deferred reload missing `sm.sx[tid] = x0[256 + tid]`"))
            if not re.search(r"if\s*\(\s*has1\s*\)[^{;]*(?:\{[^}]*)?sm\.sx\s*\[\s*256\s*\+\s*tid\s*\].*\[\s*256\s*\+\s*tid\s*\]", sptxt, re.DOTALL):
                errs.append(("R1_GU_SWAP_NO_HAS1_X1_HI", "SPLIT_PROJ deferred reload missing `if (has1)` guarded `x1[256 + tid]`"))

    return errs


def audit_r2_down_subr2(u4_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    dev_src = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    host_src = strip_comments(preprocess_view(u4_src, MUSA_HOST_MACROS))

    k_dev = extract_definition(dev_src, K_DOWN_SUBR2, required=False)
    if k_dev is None:
        return [("R2_DOWN_MISSING", f"{K_DOWN_SUBR2} missing in MUSA device view")]

    if "__launch_bounds__(256, 4)" not in k_dev:
        errs.append(("R2_DOWN_LAUNCH_BOUNDS", "missing __launch_bounds__(256, 4)"))
    if SHFL_RE.search(k_dev):
        errs.append(("R2_DOWN_SHFL_FORBIDDEN", "forbidden __shfl* in down_subr2"))
    if BALLOT_RE.search(k_dev):
        errs.append(("R2_DOWN_BALLOT_FORBIDDEN", "forbidden __ballot in down_subr2"))
    if ATOMIC_RE.search(k_dev):
        errs.append(("R2_DOWN_ATOMIC_FORBIDDEN", "forbidden atomic* in down_subr2"))

    n_shared = len(re.findall(r"\b__shared__\b", k_dev))
    if n_shared != 7:
        errs.append(("R2_DOWN_EXTRA_SMEM", f"expected strictly 7 __shared__ decls, got {n_shared}"))

    larr = find_local_stack_arrays(k_dev)
    if larr:
        errs.append(("R2_DOWN_LOCAL_ARRAY_LMEM", f"local stack arrays risk LMEM: {larr}"))

    k_host = extract_definition(host_src, K_DOWN_SUBR2, required=False)
    if k_host is not None and MUSA_INTRINSIC_RE.search(k_host):
        errs.append(("R2_DOWN_HOST_MUSA_LEAK", "MUSA host view leaks raw __musa_*"))

    # Core Wave X9-A contract 1: dp_u4_r2 must have mid-block asm volatile("" ::: "memory")
    # strictly between step_w(w.y, 8) and step_w(w.z, 16)
    dp_blk = extract_brace_after(k_dev, r"auto\s+dp_u4_r2\s*=")
    if not dp_blk:
        errs.append(("R2_DOWN_DP_MISSING", "missing dp_u4_r2 lambda"))
    else:
        dptxt, _, _ = dp_blk
        my = re.search(r"step_w\s*\(\s*w\.y\s*,\s*8\s*\)\s*;", dptxt)
        mz = re.search(r"step_w\s*\(\s*w\.z\s*,\s*16\s*\)\s*;", dptxt)
        if not (my and mz and my.end() < mz.start()):
            errs.append(("R2_DOWN_DP_BEATS_BROKEN", "dp_u4_r2 missing ordered step_w(w.y, 8) -> step_w(w.z, 16)"))
        else:
            between = dptxt[my.end() : mz.start()]
            if not MID_MEM_ASM_RE.search(between):
                errs.append((
                    "R2_DOWN_MID_ASM_MISSING",
                    'dp_u4_r2 missing `asm volatile("" ::: "memory")` between step_w(w.y, 8) and step_w(w.z, 16)',
                ))

    # Core Wave X9-A contract 2: In SERIAL_TILE && tile == 1, retire sh[tid..tid+3] into a0_0
    # immediately after the 2nd __syncthreads(), BEFORE entering `if (has1)` s_red.u reduction!
    t1_blk = extract_brace_after(k_dev, r"if\s*\(\s*tile\s*==\s*1\s*\)")
    if not t1_blk:
        errs.append(("R2_DOWN_TILE1_MISSING", "missing `if (tile == 1)` block inside SERIAL_TILE"))
    else:
        t1txt, _, _ = t1_blk
        m_sh_w = re.search(r"\bsh\s*\[\s*tid\s*\]\s*=\s*a0_0\s*;", t1txt)
        m_sh_r = re.search(r"\ba0_0\s*=\s*\(\s*sh\s*\[\s*tid\s*\]\s*\+\s*sh\s*\[\s*tid\s*\+\s*1\s*\]\s*\)\s*\+\s*\(\s*sh\s*\[\s*tid\s*\+\s*2\s*\]\s*\+\s*sh\s*\[\s*tid\s*\+\s*3\s*\]\s*\)\s*;", t1txt)
        m_has1_red = re.search(r"if\s*\(\s*has1\s*\)\s*\{", t1txt)
        if not m_sh_w:
            errs.append(("R2_DOWN_TILE1_SH_WRITE_MISSING", "tile==1 missing `sh[tid] = a0_0;`"))
        else:
            if "__syncthreads()" not in t1txt[: m_sh_w.start()]:
                errs.append(("R2_DOWN_TILE1_WAR_SYNC_MISSING", "tile==1 missing convergent WAR __syncthreads() before `sh[tid] = a0_0;`"))
        if not m_sh_r:
            errs.append(("R2_DOWN_TILE1_SH_REDUCE_MISSING", "tile==1 missing a0_0 4-lane reduction from sh[tid..tid+3]"))
        if m_sh_w and m_sh_r:
            if "__syncthreads()" not in t1txt[m_sh_w.end() : m_sh_r.start()]:
                errs.append(("R2_DOWN_TILE1_RAW_SYNC_MISSING", "tile==1 missing RAW __syncthreads() between sh write and a0_0 read"))
        if m_sh_r and m_has1_red:
            if m_sh_r.start() > m_has1_red.start():
                errs.append((
                    "R2_DOWN_TILE1_SH_RETIRE_ORDER",
                    "tile==1 must reduce a0_0 from retired sh[tid..tid+3] BEFORE `if (has1) { ... s_red.u ... }` to shorten live ranges!",
                ))

    return errs


def audit_r3_perhead128(u4_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    dev_src = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    host_src = strip_comments(preprocess_view(u4_src, MUSA_HOST_MACROS))
    non_musa_src = strip_comments(preprocess_view(u4_src, NON_MUSA_MACROS))

    k_dev = extract_definition(dev_src, K_PH128, required=False)
    if k_dev is None:
        return [("R3_PH128_MISSING", f"{K_PH128} missing in MUSA device view")]

    if "__launch_bounds__(256, 4)" not in k_dev:
        errs.append(("R3_PH128_LAUNCH_BOUNDS", "missing __launch_bounds__(256, 4)"))
    if SHFL_RE.search(k_dev):
        errs.append(("R3_PH128_SHFL_FORBIDDEN", "forbidden __shfl* in perhead128"))
    if BALLOT_RE.search(k_dev):
        errs.append(("R3_PH128_BALLOT_FORBIDDEN", "forbidden __ballot in perhead128"))
    if ATOMIC_RE.search(k_dev):
        errs.append(("R3_PH128_ATOMIC_FORBIDDEN", "forbidden atomic* in perhead128"))
    if "w_sums[" in k_dev:
        errs.append(("R3_PH128_WSUMS_FORBIDDEN", "perhead128 must compute on-the-fly wsu_g, never read w_sums["))
    if not re.search(r"__dp4a\s*\([^,]+,\s*0x01010101u", k_dev) or "<< 7" not in k_dev:
        errs.append(("R3_PH128_ONTHEFLY_WSU_MISSING", "missing on-the-fly __dp4a(..., 0x01010101u, ...) + << 7"))

    larr = find_local_stack_arrays(k_dev)
    if larr:
        errs.append(("R3_PH128_LOCAL_ARRAY_LMEM", f"local stack arrays risk LMEM: {larr}"))

    # Forbidden multi-operand +R (mcc 4.3.0 bug) and forbidden loop +R(p)
    if MULTI_OP_PLUS_R_RE.search(k_dev):
        errs.append((
            "R3_PH128_MULTI_OP_PLUS_R_FORBIDDEN",
            'perhead128 still contains multi-operand `"+R"` asm (triggers mcc 4.3.0 VGPR blowup)!',
        ))
    if LOOP_PLUS_R_P_RE.search(k_dev):
        errs.append((
            "R3_PH128_LOOP_PLUS_R_P_FORBIDDEN",
            'perhead128 still pins loop counter `p` via `"+R"(p)` inside K-loop!',
        ))

    # Host / non-MUSA view safety (0 raw __musa_* and 0 "+R" leaks)
    for vtag, vsrc in (("musa_host", host_src), ("non_musa", non_musa_src)):
        kv = extract_definition(vsrc, K_PH128, required=False)
        if kv is not None:
            if MUSA_INTRINSIC_RE.search(kv):
                errs.append(("R3_PH128_HOST_MUSA_LEAK", f"{vtag} leaks raw __musa_* intrinsic"))
            if PLUS_R_RE.search(kv):
                errs.append(("R3_PH128_HOST_PLUS_R_LEAK", f"{vtag} leaks `\"+R\"` constraint"))

    # Exact g++ sizeof SMEM == 2,192 B (<= 2,500 B)
    try:
        smem_map = measure_ph128_smem_gpp(k_dev)
        for r_val, sz in smem_map.items():
            if sz != 2192 or sz > 2500:
                errs.append(("R3_PH128_SMEM_BUDGET", f"R={r_val} raw SMEM={sz} B (expected 2192 B, limit <=2500 B)"))
    except Exception as exc:
        errs.append(("R3_PH128_SMEM_PROBE_FAIL", str(exc)))

    # K-loop audit: >=3 mid-block memory asm fences, 0 compute syncs, <=2 swap syncs
    p_blk = extract_brace_after(k_dev, r"for\s*\(\s*int\s+p\s*=\s*0\s*;\s*p\s*<\s*n_passes\s*;\s*\+\+p\s*\)")
    if not p_blk:
        errs.append(("R3_PH128_PLOOP_MISSING", "missing `for (int p = 0; p < n_passes; ++p)`"))
    else:
        ptxt, _, pend = p_blk
        # Locate the 4 dp_u4_w beats and count memory asm fences strictly between wv.x and wv.w
        mx = re.search(r"dp_u4_w\s*\(\s*wv\.x\s*,\s*0\s*\)\s*;", ptxt)
        mw = re.search(r"dp_u4_w\s*\(\s*wv\.w\s*,\s*24\s*\)\s*;", ptxt)
        if not (mx and mw and mx.end() < mw.start()):
            errs.append(("R3_PH128_DP_BEATS_BROKEN", "missing ordered dp_u4_w(wv.x, 0) .. dp_u4_w(wv.w, 24)"))
        else:
            mid_asms = MID_MEM_ASM_RE.findall(ptxt[mx.end() : mw.start()])
            if len(mid_asms) < 3:
                errs.append((
                    "R3_PH128_MID_ASM_LT3",
                    f'expected >= 3 `asm volatile("" ::: "memory")` fences between wv.x/y/z/w beats, got {len(mid_asms)}',
                ))

        swap_blk = extract_brace_after(ptxt, r"if\s*\(\s*p\s*\+\s*1\s*<\s*n_passes\s*\)")
        if not swap_blk:
            errs.append(("R3_PH128_SWAP_MISSING", "missing `if (p + 1 < n_passes)` swap block"))
        else:
            stxt, s0, s1 = swap_blk
            compute_txt = ptxt[:s0] + ptxt[s1:]
            if "__syncthreads()" in compute_txt:
                errs.append(("R3_PH128_COMPUTE_SYNC_FORBIDDEN", "K-loop compute body must have 0 __syncthreads()"))
            n_swap_sync = len(re.findall(r"\b__syncthreads\s*\(\s*\)", stxt))
            if n_swap_sync > 2:
                errs.append(("R3_PH128_SWAP_SYNC_GT2", f"if (p + 1 < n_passes) has {n_swap_sync} > 2 __syncthreads()"))

        # Check s_ep[2] and s_ep[3] are actively read in load_chunk / loop (not dead writes)
        pre_and_loop = k_dev[:pend]
        if not re.search(r"s_ep\s*\[\s*2\s*\](?!\s*=)", pre_and_loop):
            errs.append(("R3_PH128_SEP2_NOT_READ_IN_LOOP", "load_chunk/loop must read s_ep[2] (rows) to release VGPR"))
        if not re.search(r"s_ep\s*\[\s*3\s*\](?!\s*=)", pre_and_loop):
            errs.append(("R3_PH128_SEP3_NOT_READ_IN_LOOP", "load_chunk/loop must read s_ep[3] (n_in) to release VGPR"))

        # Epilogue recomputes threadIdx.x-derived geometry instead of keeping k4/lane32/kt/r_base live across K-loop
        epilogue = k_dev[pend:]
        if "threadIdx.x" not in epilogue:
            errs.append((
                "R3_PH128_EPILOGUE_NO_RECOMPUTE",
                "epilogue must recompute threadIdx.x-derived e_k4/e_lane32/e_kt/e_rbase to sever K-loop live ranges",
            ))

    return errs


def audit_r4_gr_prep(repack_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    dev_src = strip_comments(preprocess_view(repack_src, MUSA_DEV_MACROS))
    host_src = strip_comments(preprocess_view(repack_src, MUSA_HOST_MACROS))

    k_dev = extract_definition(dev_src, K_GR_PREP, required=False)
    if k_dev is None:
        return [("R4_GR_PREP_MISSING", f"{K_GR_PREP} missing in MUSA device view")]

    if "__launch_bounds__(256, 4)" not in k_dev:
        errs.append(("R4_GR_PREP_LAUNCH_BOUNDS", "missing __launch_bounds__(256, 4)"))
    if ATOMIC_RE.search(k_dev):
        errs.append(("R4_GR_PREP_ATOMIC_FORBIDDEN", "forbidden atomic* in gr_prep"))
    if RAW_EXP_RE.search(k_dev):
        errs.append(("R4_GR_PREP_RAW_EXPF", "MUSA view must use herd::musa_math::sigmoidf_fast, not raw expf"))
    if RAW_RSQRT_RE.search(k_dev):
        errs.append(("R4_GR_PREP_RAW_RSQRTF", "MUSA view must use herd::musa_math::rsqrtf_fast, not raw rsqrtf"))
    if "herd::musa_math::sigmoidf_fast" not in k_dev or "herd::musa_math::rsqrtf_fast" not in k_dev:
        errs.append(("R4_GR_PREP_SFU_MISSING", "missing herd::musa_math::{sigmoidf_fast, rsqrtf_fast}"))

    larr = find_local_stack_arrays(k_dev)
    if larr:
        errs.append(("R4_GR_PREP_LOCAL_ARRAY_LMEM", f"local stack arrays risk LMEM: {larr}"))

    k_host = extract_definition(host_src, K_GR_PREP, required=False)
    if k_host is not None and MUSA_INTRINSIC_RE.search(k_host):
        errs.append(("R4_GR_PREP_HOST_MUSA_LEAK", "host view leaks raw __musa_* intrinsic"))

    # cdm9g hard regex compatibility: rbuf union MUST stay exact
    if not RBUF_UNION_RE.search(k_dev):
        errs.append(("R4_GR_PREP_RBUF_UNION_MISSING", "must preserve exact `rbuf` union declaration for cdm9g compatibility"))

    # Staggered half-step prefetch contract inside DO_MOE
    doe_blk = extract_brace_after(k_dev, r"if\s+constexpr\s*\(\s*DO_MOE\s*\)")
    if not doe_blk:
        errs.append(("R4_GR_PREP_DOMOE_MISSING", "missing `if constexpr (DO_MOE)` block"))
        return errs
    doetxt, _, _ = doe_blk

    # Forbid 6-float4 dual prefetch (`d0_nxt` and `d1_nxt`)
    if re.search(r"\bd0_nxt\b", doetxt) and re.search(r"\bd1_nxt\b", doetxt):
        errs.append((
            "R4_GR_PREP_DUAL_NXT_FORBIDDEN",
            "DO_MOE still keeps 6 concurrent float4 (d0_nxt + d1_nxt); must use staggered half-step prefetch (4 float4)!",
        ))

    nused_blk = extract_brace_after(doetxt, r"if\s*\(\s*n_used\s*>\s*0\s*\)")
    if not nused_blk:
        errs.append(("R4_GR_PREP_NUSED_GUARD_MISSING", "missing `if (n_used > 0)` guard"))
        return errs
    nutxt, _, _ = nused_blk

    kloop_blk = extract_brace_after(nutxt, r"for\s*\(\s*int\s+k\s*=\s*0\s*;\s*k\s*<\s*n_used\s*;\s*\+\+k\s*\)")
    if not kloop_blk:
        errs.append(("R4_GR_PREP_KLOOP_MISSING", "missing `for (int k = 0; k < n_used; ++k)`"))
        return errs
    kltxt, kstart, _ = kloop_blk

    pre_kloop = nutxt[:kstart]
    if not re.search(r"\bd0\s*=\s*d4_cur\s*\[\s*tid\s*\]", pre_kloop):
        errs.append(("R4_GR_PREP_PRELOAD_D0_MISSING", "must preload only `d0 = d4_cur[tid]` before k-loop"))
    if re.search(r"\bd1\s*=\s*d4_cur\s*\[\s*256\s*\+\s*tid\s*\]", pre_kloop):
        errs.append(("R4_GR_PREP_PRELOAD_D1_FORBIDDEN", "must NOT preload d1 before k-loop (breaks staggered half-step)!"))

    # Inside k-loop: d1 load -> f0 fmaf -> if (k+1 < n_used) { d4_cur += 512u; d0 = d4_cur[tid]; } -> f1 fmaf
    m_d1 = re.search(r"\bd1\s*=\s*d4_cur\s*\[\s*256\s*\+\s*tid\s*\]\s*;", kltxt)
    m_f0 = re.search(r"f0\.x\s*=\s*fmaf\s*\(\s*wk\s*,\s*d0\.x\s*,\s*f0\.x\s*\)", kltxt)
    m_nxt = extract_brace_after(kltxt, r"if\s*\(\s*k\s*\+\s*1\s*<\s*n_used\s*\)")
    m_f1 = re.search(r"f1\.x\s*=\s*fmaf\s*\(\s*wk\s*,\s*d1\.x\s*,\s*f1\.x\s*\)", kltxt)

    if not m_d1:
        errs.append(("R4_GR_PREP_KLOOP_D1_MISSING", "k-loop missing `d1 = d4_cur[256 + tid];`"))
    if not m_f0 or not m_f1:
        errs.append(("R4_GR_PREP_KLOOP_FMAF_MISSING", "k-loop missing strict f0/f1 fmaf(wk, d0/d1, f0/f1)"))
    if not m_nxt:
        errs.append(("R4_GR_PREP_NEXT_GUARD_MISSING", "k-loop missing `if (k + 1 < n_used)` guard for next-step d0 prefetch"))
    else:
        nxttxt, nxt_s, nxt_e = m_nxt
        if not re.search(r"d4_cur\s*\+=\s*512u?\s*;", nxttxt):
            errs.append(("R4_GR_PREP_PTR_INC_MISSING", "next-step prefetch must advance `d4_cur += 512u;`"))
        if not re.search(r"\bd0\s*=\s*d4_cur\s*\[\s*tid\s*\]\s*;", nxttxt):
            errs.append(("R4_GR_PREP_NEXT_D0_MISSING", "next-step prefetch must reload `d0 = d4_cur[tid];`"))
        if m_d1 and m_f0 and m_f1:
            if not (m_d1.start() < m_f0.start() < nxt_s < nxt_e < m_f1.start()):
                errs.append((
                    "R4_GR_PREP_STAGGER_ORDER",
                    "staggered order must be: load d1 -> f0 fmaf -> if (k+1<n_used) { d4_cur+=512u; d0=d4_cur[tid]; } -> f1 fmaf",
                ))

    return errs


# =============================================================================
# Section 3: Shared 256-Fiber ucontext + Byte-Granular Guarded SMEM + MMU Engine
# =============================================================================

FIBER_ENGINE_PRELUDE = r'''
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
using std::sqrtf;

// Note: glibc >= 2.40 / C23 already declares extern __expf/rsqrtf in <bits/mathcalls.h>.
// All MUSA device views use herd::musa_math::{sigmoidf_fast, rsqrtf_fast}.

struct dim3 { unsigned x, y, z; constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

struct __half { uint16_t raw; };
static inline float __half2float(__half h) {
    const uint16_t x = h.raw;
    const uint32_t s = uint32_t(x & 0x8000u) << 16;
    const uint32_t e = (x >> 10) & 0x1Fu;
    const uint32_t m = x & 0x3FFu;
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) { bits = s; }
        else {
            float v = std::ldexp(float(m), -24);
            std::memcpy(&bits, &v, 4);
            bits |= s;
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

static inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline int __float2int_rn(float x) {
    if (!std::isfinite(x)) throw std::runtime_error("NON_FINITE_FLOAT2INT_RN");
    return int(std::nearbyint(double(x)));
}

static inline unsigned int __dp4a(unsigned int a, unsigned int b, unsigned int c) {
    unsigned int acc = c;
    for (int i = 0; i < 4; ++i) {
        const unsigned int ba = (a >> (i * 8)) & 0xFFu;
        const unsigned int bb = (b >> (i * 8)) & 0xFFu;
        acc += ba * bb;
    }
    return acc;
}
static inline int __dp4a(int a, int b, int c) {
    throw std::runtime_error("SIGNED_DP4A_FORBIDDEN");
}

static inline void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}
static inline void require_s(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}
static inline bool eq_f32_bits(float a, float b) {
    return __float_as_uint(a) == __float_as_uint(b);
}

// Tail-guarded mmap allocator: places [0..bytes) directly abutting a PROT_NONE page.
struct GuardedBuf {
    void* base = nullptr;
    size_t map_bytes = 0;
    uint8_t* ptr = nullptr;
    size_t elem_bytes = 0;

    void alloc(size_t nbytes) {
        free_buf();
        const size_t pg = size_t(sysconf(_SC_PAGESIZE));
        const size_t data_pages = (nbytes == 0) ? 0 : ((nbytes + pg - 1) / pg);
        // 64 guard pages (256 KiB on 4 KiB pages, 0 RSS) catch large-stride OOB jumps (e.g. +=2048u = 32 KiB)!
        const size_t guard_pages = 64u;
        map_bytes = (data_pages + guard_pages) * pg;
        void* p = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        require(p != MAP_FAILED, "mmap failed");
        uint8_t* guard = static_cast<uint8_t*>(p) + data_pages * pg;
        require(mprotect(guard, guard_pages * pg, PROT_NONE) == 0, "mprotect PROT_NONE failed");
        base = p;
        elem_bytes = nbytes;
        ptr = (nbytes == 0) ? guard : (guard - nbytes);
    }
    void free_buf() {
        if (base) {
            munmap(base, map_bytes);
            base = nullptr;
            ptr = nullptr;
            map_bytes = 0;
            elem_bytes = 0;
        }
    }
    template <typename T> T* as() const { return reinterpret_cast<T*>(ptr); }
    ~GuardedBuf() { free_buf(); }
    GuardedBuf() = default;
    GuardedBuf(const GuardedBuf&) = delete;
    GuardedBuf& operator=(const GuardedBuf&) = delete;
};

static constexpr int kThreads = 256;
static constexpr int kWarpSize = 32;
static constexpr int kWarps = kThreads / kWarpSize;

static dim3 blockIdx{0, 0, 0};
static dim3 gridDim{1, 1, 1};
static dim3 threadIdx{0, 0, 0};
static constexpr dim3 blockDim{kThreads, 1, 1};

enum class Phase { ready, barrier, shuffle, done };

struct Lane {
    ucontext_t ctx{};
    alignas(16) char stack[65536];
    Phase phase = Phase::done;
    int key = 0;
    uint32_t sent = 0;
    uint32_t recv = 0;
};

struct ByteArena {
    std::string label;
    int size = 0;
    std::vector<uint8_t> data;
    std::vector<uint8_t> init;
    std::vector<int> w_epoch;
    std::vector<int16_t> w_tid;
    std::vector<int> r_epoch;
    std::vector<std::array<uint64_t, 4>> r_mask;

    void reset(const char* lbl, int nbytes) {
        label = lbl;
        size = nbytes;
        data.assign(size_t(nbytes), 0xCDu);
        init.assign(size_t(nbytes), 0u);
        w_epoch.assign(size_t(nbytes), -1);
        w_tid.assign(size_t(nbytes), -1);
        r_epoch.assign(size_t(nbytes), -1);
        r_mask.assign(size_t(nbytes), {0, 0, 0, 0});
    }

    static bool has_other_reader(const std::array<uint64_t, 4>& m, int tid) {
        const int w = tid >> 6;
        const uint64_t bit = 1ULL << (tid & 63);
        for (int i = 0; i < 4; ++i) {
            const uint64_t v = (i == w) ? (m[i] & ~bit) : m[i];
            if (v != 0ULL) return true;
        }
        return false;
    }

    void check_read_bytes(int byte_off, int nbytes, int tid, int epoch) {
        if (byte_off < 0 || byte_off + nbytes > size) {
            std::ostringstream os;
            os << "SMEM_OOB_READ(" << label << " off=" << byte_off << " sz=" << nbytes << " cap=" << size << ")";
            throw std::runtime_error(os.str());
        }
        for (int k = 0; k < nbytes; ++k) {
            const int b = byte_off + k;
            if (!init[b]) {
                std::ostringstream os;
                os << "SMEM_UNINIT_READ(" << label << "[" << b << "] tid=" << tid << " epoch=" << epoch << ")";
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
            r_mask[b][tid >> 6] |= (1ULL << (tid & 63));
        }
    }

    void check_write_bytes(int byte_off, int nbytes, int tid, int epoch) {
        if (byte_off < 0 || byte_off + nbytes > size) {
            std::ostringstream os;
            os << "SMEM_OOB_WRITE(" << label << " off=" << byte_off << " sz=" << nbytes << " cap=" << size << ")";
            throw std::runtime_error(os.str());
        }
        for (int k = 0; k < nbytes; ++k) {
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
            init[b] = 1u;
            w_epoch[b] = epoch;
            w_tid[b] = int16_t(tid);
        }
    }

    template <typename T>
    T read_at(int byte_off, int tid, int epoch) {
        check_read_bytes(byte_off, int(sizeof(T)), tid, epoch);
        T val{};
        std::memcpy(&val, data.data() + byte_off, sizeof(T));
        return val;
    }

    template <typename T>
    void write_at(int byte_off, T val, int tid, int epoch) {
        check_write_bytes(byte_off, int(sizeof(T)), tid, epoch);
        std::memcpy(data.data() + byte_off, &val, sizeof(T));
    }
};

struct CtaRuntime {
    std::array<Lane, kThreads> lanes;
    ucontext_t host{};
    std::function<void()> step;
    std::exception_ptr error;
    int epoch = 0;
    int barrier_count = 0;
    std::array<ByteArena, 64> arenas;
    std::array<bool, 64> arena_ready{};

    // Shared scratch backing for s_ti_u.selected (per-CTA, cleared every launch)
    alignas(64) std::array<uint8_t, 512> sel_raw{};

    // Per-lane x_u32 lo/hi epoch tracker for GU SPLIT_PROJ deferred-hi verification
    bool track_x_hi_defer = false;
    std::array<int, kThreads> last_x_lo_epoch{};
    int x_hi_reads_total = 0;

    void reset_all() {
        epoch = 0;
        barrier_count = 0;
        arena_ready.fill(false);
        sel_raw.fill(0);
        track_x_hi_defer = false;
        last_x_lo_epoch.fill(-999);
        x_hi_reads_total = 0;
    }

    ByteArena* slot(int id, const char* lbl, int nbytes) {
        require(id >= 0 && id < 64, "too many __shared__ arenas");
        if (!arena_ready[id]) {
            arenas[id].reset(lbl, nbytes);
            arena_ready[id] = true;
        }
        return &arenas[id];
    }
};
static CtaRuntime* cta = nullptr;

template <typename T> struct BPtr;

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

template <typename Dst, typename Src>
static inline BPtr<Dst> bptr_cast(BPtr<Src> p) {
    return {p.arena, p.byte_off, p.logical_end_bytes};
}

template <typename T, int N>
struct TrackedSmem1D {
    ByteArena* arena;
    int base_bytes;
    TrackedSmem1D(ByteArena* a, int b = 0) : arena(a), base_bytes(b) {}
    BRef<T> operator[](int i) const { return {arena, base_bytes + i * int(sizeof(T)), base_bytes + N * int(sizeof(T))}; }
    BRef<T> operator[](size_t i) const { return {arena, base_bytes + int(i) * int(sizeof(T)), base_bytes + N * int(sizeof(T))}; }
    operator BPtr<T>() const { return {arena, base_bytes, base_bytes + N * int(sizeof(T))}; }
    BPtr<T> operator+(int d) const { return {arena, base_bytes + d * int(sizeof(T)), base_bytes + N * int(sizeof(T))}; }
    BPtr<T> operator+(size_t d) const { return {arena, base_bytes + int(d) * int(sizeof(T)), base_bytes + N * int(sizeof(T))}; }
};

template <typename Dst, typename Src, int N>
static inline BPtr<Dst> bptr_cast(TrackedSmem1D<Src, N> p) {
    return {p.arena, p.base_bytes, p.base_bytes + N * int(sizeof(Src))};
}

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

struct U4Red128Smem {
    TrackedSmem1D<float, 128> f;
    TrackedSmem1D<uint32_t, 128> u;
    TrackedSmem1D<uint16_t, 256> u16;
    explicit U4Red128Smem(ByteArena* a) : f(a, 0), u(a, 0), u16(a, 0) {}
};

// Tracked x_u32 pointer that checks bounds AND enforces deferred high-half read epoch (>= lo_epoch + 2)
struct TrackedXPtr {
    const uint32_t* p = nullptr;
    const uint32_t* base = nullptr;
    size_t total_words = 0;

    TrackedXPtr() = default;
    TrackedXPtr(const uint32_t* ptr, const uint32_t* b, size_t n) : p(ptr), base(b), total_words(n) {}
    TrackedXPtr operator+(size_t d) const { return {p + d, base, total_words}; }
    TrackedXPtr operator+(int d) const { return {p + d, base, total_words}; }
    uint32_t operator[](size_t i) const {
        const uint32_t* addr = p + i;
        if (!base || addr < base || size_t(addr - base) >= total_words) {
            throw std::runtime_error("X_U32_OOB_READ");
        }
        const size_t abs_w = size_t(addr - base);
        const size_t in_row = abs_w & 511u;
        const int tid = int(threadIdx.x);
        if (in_row < 256u) {
            cta->last_x_lo_epoch[tid] = cta->epoch;
        } else {
            ++cta->x_hi_reads_total;
            if (cta->track_x_hi_defer) {
                const int d_ep = cta->epoch - cta->last_x_lo_epoch[tid];
                if (d_ep < 2) {
                    std::ostringstream os;
                    os << "GU_SPLIT_EARLY_HI_X_LOAD(tid=" << tid << " lo_ep=" << cta->last_x_lo_epoch[tid]
                       << " hi_ep=" << cta->epoch << " abs_w=" << abs_w << ")";
                    throw std::runtime_error(os.str());
                }
            }
        }
        return *addr;
    }
    uint32_t operator[](int i) const { return (*this)[size_t(i)]; }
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

static int execute_cta(dim3 bx, dim3 gd, std::function<void()> fn, bool track_x_hi = false) {
    blockIdx = bx;
    gridDim = gd;
    cta->reset_all();
    cta->track_x_hi_defer = track_x_hi;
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
            for (int t = 0; t < kWarpSize; ++t) {
                if (lanes[t].phase != Phase::ready) continue;
                progressed = true;
                threadIdx = {unsigned(w * kWarpSize + t), 0, 0};
                require(swapcontext(&cta->host, &lanes[t].ctx) == 0, "swapcontext to lane failed");
                if (cta->error) std::rethrow_exception(cta->error);
            }
            int n_shfl = 0, shfl_off = 0;
            for (int t = 0; t < kWarpSize; ++t) {
                if (lanes[t].phase == Phase::shuffle) {
                    if (n_shfl == 0) shfl_off = lanes[t].key;
                    else require(lanes[t].key == shfl_off, "DIVERGENT_SHUFFLE_OFFSET");
                    ++n_shfl;
                }
            }
            if (n_shfl > 0) {
                require(n_shfl == kWarpSize, "DIVERGENT_SHUFFLE_PARTIAL_WARP");
                for (int t = 0; t < kWarpSize; ++t) lanes[t].recv = lanes[t ^ shfl_off].sent;
                for (int t = 0; t < kWarpSize; ++t) lanes[t].phase = Phase::ready;
                progressed = true;
            }
        }
        int n_bar = 0, n_done = 0, n_ready = 0;
        for (int i = 0; i < kThreads; ++i) {
            if (cta->lanes[i].phase == Phase::barrier) ++n_bar;
            else if (cta->lanes[i].phase == Phase::done) ++n_done;
            else if (cta->lanes[i].phase == Phase::ready) ++n_ready;
        }
        if (n_done == kThreads) return cta->barrier_count;
        if (n_ready > 0) continue;
        if (n_bar == kThreads) {
            ++cta->barrier_count;
            ++cta->epoch;
            for (int i = 0; i < kThreads; ++i) cta->lanes[i].phase = Phase::ready;
            continue;
        }
        throw std::runtime_error("DIVERGENT_BARRIER_DEADLOCK");
    }
}
'''


def rewrite_reinterpret_to_bptr(src: str) -> str:
    return re.sub(
        r"reinterpret_cast\s*<\s*(const\s+)?(float|uint32_t|int32_t)\s*\*\s*>\s*\(",
        r"bptr_cast<\2>(",
        src,
    )


# =============================================================================
# Section 4: R1 Live 256-Fiber GU subr2 Harness (Deferred-Hi Epoch + 0-ULP)
# =============================================================================

def _instrument_gu_subr2(u4_src: str) -> str:
    pp = strip_inline_asm(strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS)))
    red_fn = extract_definition(pp, "u4_reduce4_u32_pair_smem")
    k = extract_definition(pp, K_GU_SUBR2)
    assert red_fn and k

    red_fn = red_fn.replace("uint32_t* s512", "BPtr<uint32_t> s512")

    # Parameterize x_u32 with TrackedXPtr
    k = k.replace("const uint32_t* __restrict__ x_u32,", "TrackedXPtr x_u32,")
    k = re.sub(r"\bconst\s+uint32_t\s*\*\s*(x_cur|x0|x1)\b", r"TrackedXPtr \1", k)
    k = re.sub(r"\bconst\s+uint32_t\s*\*\s*x_u32\s*;", "TrackedXPtr x_u32;", k)

    # Replace `sm` union with byte-tracked proxy
    m_sm = re.search(r"__shared__\s+union\s*\{", k)
    assert m_sm
    cb_sm = find_matching_brace(k, m_sm.end() - 1)
    semi_sm = k.find(";", cb_sm)
    sm_proxy = (
        '    ByteArena* _sma = cta->slot(0, "sm", 2048);\n'
        '    struct _SmProxy {\n'
        '        TrackedSmem1D<uint32_t, kSxWords> sx;\n'
        '        struct _Sp {\n'
        '            TrackedSmem1D<unsigned int, kSubR * 32> sp_g;\n'
        '            TrackedSmem1D<unsigned int, kSubR * 32> sp_u;\n'
        '            explicit _Sp(ByteArena* a) : sp_g(a, 0), sp_u(a, kSubR * 32 * 4) {}\n'
        '        } sp;\n'
        '        explicit _SmProxy(ByteArena* a) : sx(a, 0), sp(a) {}\n'
        '    } sm(_sma);'
    )
    k = k[: m_sm.start()] + sm_proxy + k[semi_sm + 1 :]

    # Replace `s_ti_u` union with byte-tracked proxy (tracks ids[] vs selected WAR/RAW/WAW!)
    m_sti = re.search(r"(?:alignas\s*\(\s*8\s*\)\s*)?__shared__\s+union\s*\{", k)
    assert m_sti
    cb_sti = find_matching_brace(k, m_sti.end() - 1)
    semi_sti = k.find(";", cb_sti)
    sti_orig = k[m_sti.start() : semi_sti + 1]
    # Extract inner `struct { ... } selected;` fields cleanly
    ms = re.search(r"struct\s*\{(.*?)\}\s*selected\s*;", sti_orig, re.DOTALL)
    assert ms, "Missing selected struct in s_ti_u"
    sel_fields = ms.group(1)
    sti_proxy = (
        '    ByteArena* _stia = cta->slot(1, "s_ti_u", kMaxSlots * 4);\n'
        '    struct _GuSelected {\n' + sel_fields + '\n    };\n'
        '    static_assert(sizeof(_GuSelected) <= 512u, "_GuSelected exceeds sel_raw");\n'
        '    struct _StiProxy {\n'
        '        TrackedSmem1D<int32_t, kMaxSlots> ids;\n'
        '        ByteArena* arena;\n'
        '        struct _SelSlot {\n'
        '            ByteArena* a;\n'
        '            _SelSlot& operator=(const _GuSelected& v) {\n'
        '                a->check_write_bytes(0, int(kMaxSlots * 4), int(threadIdx.x), cta->epoch);\n'
        '                std::memcpy(cta->sel_raw.data(), &v, sizeof(v));\n'
        '                return *this;\n'
        '            }\n'
        '            operator _GuSelected() const {\n'
        '                a->check_read_bytes(0, int(kMaxSlots * 4), int(threadIdx.x), cta->epoch);\n'
        '                _GuSelected out{};\n'
        '                std::memcpy(&out, cta->sel_raw.data(), sizeof(out));\n'
        '                return out;\n'
        '            }\n'
        '        } selected;\n'
        '        explicit _StiProxy(ByteArena* a) : ids(a, 0), arena(a), selected{a} {}\n'
        '    } s_ti_u(_stia);'
    )
    k = k[: m_sti.start()] + sti_proxy + k[semi_sti + 1 :]
    k = re.sub(r"const\s+volatile\s+auto\s*&\s*sel\s*=\s*s_ti_u\.selected\s*;", "_GuSelected sel = s_ti_u.selected;", k)
    # Parameterize dp_u4_r2 xp argument to BPtr<uint32_t>
    k = k.replace("const uint32_t* xp,", "BPtr<uint32_t> xp,")
    return red_fn + "\n" + k


GU_HARNESS_MAIN = r'''
static uint32_t g_gu_rng = 0x9E3779B9u;
static uint32_t gu_next() { g_gu_rng = g_gu_rng * 1664525u + 1013904223u; return g_gu_rng; }
static float gu_rf() { return float(int32_t(gu_next() >> 8) - (1 << 23)) * (1.0f / float(1 << 23)); }

// Independent 0-ULP scalar reference matching Contig64 U4 layout (512 x 2048)
static void pack_contig64_u4(const std::vector<uint8_t>& q4_mat, int n_out, int n_in,
                             std::vector<uint4>& w_packed, std::vector<uint32_t>& w_sums) {
    // Contig64 U4 layout: 64 rows x 128 K per tile, 256 threads x uint4 (4 words = 32 bytes = 64 nibbles)
    // tid -> r64 = tid >> 2, k4 = tid & 3; word idx w in 0..3 -> 8 nibbles: lo at ko+w*8+0..3, hi at ko+w*8+4..7
    const int nb64 = n_out / 64;
    const int k128 = n_in / 128;
    w_packed.assign(size_t(nb64) * size_t(k128) * 256u, make_uint4(0, 0, 0, 0));
    w_sums.assign(size_t(n_out), 0u);
    for (int b64 = 0; b64 < nb64; ++b64) {
        for (int kt = 0; kt < k128; ++kt) {
            for (int tid = 0; tid < 256; ++tid) {
                const int r64 = tid >> 2;
                const int k4 = tid & 3;
                const int row = b64 * 64 + r64;
                uint32_t words[4] = {0, 0, 0, 0};
                for (int wi = 0; wi < 4; ++wi) {
                    uint32_t w = 0u;
                    const int k_word_lo = kt * 32 + wi * 8 + k4;
                    const int k_word_hi = k_word_lo + 4;
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t lo = q4_mat[size_t(row) * size_t(n_in) + size_t(k_word_lo * 4 + b)] & 0xFu;
                        const uint8_t hi = q4_mat[size_t(row) * size_t(n_in) + size_t(k_word_hi * 4 + b)] & 0xFu;
                        w |= uint32_t(lo | (hi << 4)) << (b * 8);
                        w_sums[row] += uint32_t(lo) + uint32_t(hi);
                    }
                    words[wi] = w;
                }
                w_packed[(size_t(b64) * size_t(k128) + size_t(kt)) * 256u + size_t(tid)] =
                    make_uint4(words[0], words[1], words[2], words[3]);
            }
        }
    }
}

static float ref_gu_elem(const std::vector<uint8_t>& g_q4, const std::vector<uint8_t>& u_q4,
                         const std::vector<float>& g_sc, const std::vector<float>& u_sc,
                         const std::vector<uint32_t>& x_u32_row, float xs, uint32_t xsu,
                         int row, float g_os, float u_os, float cl) {
    int32_t dg = 0, du = 0;
    for (int k = 0; k < 2048; ++k) {
        const int xv = int((x_u32_row[k >> 2] >> ((k & 3) * 8)) & 0xFFu) - 128;
        const int gv_q = int(g_q4[size_t(row) * 2048u + size_t(k)]) - 8;
        const int uv_q = int(u_q4[size_t(row) * 2048u + size_t(k)]) - 8;
        dg += gv_q * xv;
        du += uv_q * xv;
    }
    (void)xsu;
    float gv = float(dg) * (g_sc[row] * g_os * xs);
    float uv = float(du) * (u_sc[row] * u_os * xs);
    if (cl > 0.0f) {
        gv = fminf(gv, cl);
        uv = fminf(fmaxf(uv, -cl), cl);
    }
    return (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
}

template <int R, bool HAS_SHARED, bool SPLIT_PROJ>
static void run_gu_case(const char* name, int n, int bx, bool test_shared_slot,
                        const std::vector<int>& route_toks, float cl) {
    constexpr int kNOut = 512;
    constexpr int kNIn = 2048;
    const int rr = n * 8;
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;

    // Build expert memory blob (gate + up + scales + wsums)
    std::vector<uint8_t> g_q4(size_t(kNOut) * kNIn), u_q4(size_t(kNOut) * kNIn);
    for (auto& v : g_q4) v = uint8_t(gu_next() & 15u);
    for (auto& v : u_q4) v = uint8_t(gu_next() & 15u);
    std::vector<uint4> g_w, u_w;
    std::vector<uint32_t> g_su, u_su;
    pack_contig64_u4(g_q4, kNOut, kNIn, g_w, g_su);
    pack_contig64_u4(u_q4, kNOut, kNIn, u_w, u_su);
    std::vector<float> g_sc(kNOut), u_sc(kNOut);
    for (int i = 0; i < kNOut; ++i) {
        g_sc[i] = 0.01f + 0.02f * fabsf(gu_rf());
        u_sc[i] = 0.01f + 0.02f * fabsf(gu_rf());
    }

    const size_t w_bytes = g_w.size() * sizeof(uint4);
    const size_t sc_bytes = size_t(kNOut) * sizeof(float);
    const size_t su_bytes = size_t(kNOut) * sizeof(uint32_t);
    const size_t gate_off = 0u;
    const size_t up_off = w_bytes + sc_bytes + su_bytes;
    const size_t gu_sc_off = w_bytes;
    const size_t gu_su_off = w_bytes + sc_bytes;
    std::vector<uint8_t> exp_blob(2u * up_off, 0u);
    std::memcpy(exp_blob.data() + gate_off, g_w.data(), w_bytes);
    std::memcpy(exp_blob.data() + gate_off + gu_sc_off, g_sc.data(), sc_bytes);
    std::memcpy(exp_blob.data() + gate_off + gu_su_off, g_su.data(), su_bytes);
    std::memcpy(exp_blob.data() + up_off, u_w.data(), w_bytes);
    std::memcpy(exp_blob.data() + up_off + gu_sc_off, u_sc.data(), sc_bytes);
    std::memcpy(exp_blob.data() + up_off + gu_su_off, u_su.data(), su_bytes);

    std::vector<const void*> slots_layer(16, nullptr);
    slots_layer[3] = exp_blob.data();

    // Place x_u32 directly abutting a PROT_NONE tail page!
    GuardedBuf x_guard;
    x_guard.alloc(size_t(n) * 512u * sizeof(uint32_t));
    uint32_t* x_raw = x_guard.as<uint32_t>();
    std::vector<float> x_scales(size_t(n), 0.0f);
    std::vector<uint32_t> x_sums(size_t(n), 0u);
    for (int t = 0; t < n; ++t) {
        x_scales[t] = 0.02f + 0.03f * fabsf(gu_rf());
        uint32_t s = 0u;
        for (int w = 0; w < 512; ++w) {
            uint32_t v = 0u;
            for (int b = 0; b < 4; ++b) {
                uint32_t byte_v = 1u + (gu_next() % 255u);
                v |= byte_v << (b * 8);
                s += byte_v;
            }
            x_raw[size_t(t) * 512u + size_t(w)] = v;
        }
        x_sums[t] = s;
    }
    TrackedXPtr x_tracked(x_raw, x_raw, size_t(n) * 512u);

    // Build d_ids: eid=3 appears at route_toks (slot = (tok % 7)), others = 7
    std::vector<int32_t> d_ids(size_t(rr), 7);
    int first_a = -1;
    std::vector<std::pair<int, int>> expected_pairs; // (dst_slot, tok)
    for (int tk : route_toks) {
        const int sl = tk % 7;
        const int a = tk * 8 + sl;
        d_ids[size_t(a)] = 3;
        if (first_a < 0) first_a = a;
        expected_pairs.push_back({a, tk});
    }

    const uint32_t kCanaryBits = 0x7FC0BEEFu;
    float kCanary;
    std::memcpy(&kCanary, &kCanaryBits, 4);
    std::vector<float> h_buf(size_t(rr + 2) * 512u, kCanary);
    std::vector<float> sh_h_buf(size_t(n + 2) * 512u, kCanary);

    const int by = test_shared_slot ? (sh_slots - 1) : (sh_slots + first_a);
    const float sh_gs = 0.75f, sh_us = 1.15f;

    execute_cta(
        dim3(unsigned(bx), unsigned(by), 0),
        dim3(16, unsigned(sh_slots + rr), 1),
        [&]() {
            imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<R, HAS_SHARED, SPLIT_PROJ>(
                slots_layer.data(), d_ids.data(), x_tracked, x_scales.data(), x_sums.data(),
                h_buf.data(), gate_off, up_off, gu_sc_off, gu_su_off,
                n, rr, cl,
                exp_blob.data() + gate_off, gu_sc_off, gu_su_off,
                exp_blob.data() + up_off, gu_sc_off, gu_su_off,
                sh_h_buf.data(), cl, sh_gs, sh_us);
        },
        /*track_x_hi=*/SPLIT_PROJ);

    require_s(cta->x_hi_reads_total > 0, std::string(name) + ": expected x_hi reads > 0");

    // Verify 0-ULP outputs and untouched canaries
    std::vector<std::pair<int, int>> check_pairs;
    const float* out_ptr = test_shared_slot ? sh_h_buf.data() : h_buf.data();
    const float gos = test_shared_slot ? sh_gs : 1.0f;
    const float uos = test_shared_slot ? sh_us : 1.0f;
    if (test_shared_slot) {
        const int r0 = by * 2;
        const int cnt = std::min(2, n - r0);
        for (int i = 0; i < cnt; ++i) check_pairs.push_back({r0 + i, r0 + i});
    } else {
        check_pairs = expected_pairs;
    }

    for (auto [dst_slot, tk] : check_pairs) {
        std::vector<uint32_t> xrow(x_raw + size_t(tk) * 512u, x_raw + size_t(tk + 1) * 512u);
        for (int col = 0; col < 32; ++col) {
            const int row = bx * 32 + col;
            const float want = ref_gu_elem(g_q4, u_q4, g_sc, u_sc, xrow, x_scales[tk], x_sums[tk], row, gos, uos, cl);
            const float got = out_ptr[size_t(dst_slot) * 512u + size_t(row)];
            if (!eq_f32_bits(got, want)) {
                std::ostringstream os;
                os << name << " GU_0ULP_MISMATCH(slot=" << dst_slot << " row=" << row
                   << " got=" << got << " want=" << want << ")";
                throw std::runtime_error(os.str());
            }
        }
    }
    // Check tail canary slots were never written
    const int tail_start = test_shared_slot ? n : rr;
    for (int i = 0; i < 2 * 512; ++i) {
        const uint32_t bits = __float_as_uint(out_ptr[size_t(tail_start) * 512u + size_t(i)]);
        require_s(bits == kCanaryBits, std::string(name) + ": TAIL_CANARY_CORRUPTED");
    }
}

static void run_gu_early_exit_cases() {
    constexpr int n = 4, rr = n * 8;
    const int sh_slots = (n + 1) >> 1;
    std::vector<const void*> slots_layer(16, nullptr);
    std::vector<int32_t> d_ids(size_t(rr), 7);
    d_ids[0] = -1;     // negative eid -> early exit
    d_ids[1] = 3;      // first occurrence of eid=3
    d_ids[9] = 3;      // duplicate occurrence in tok=1 -> dedup early exit
    GuardedBuf x_guard;
    x_guard.alloc(size_t(n) * 512u * sizeof(uint32_t));
    TrackedXPtr x_tracked(x_guard.as<uint32_t>(), x_guard.as<uint32_t>(), size_t(n) * 512u);
    std::vector<float> x_sc(n, 1.0f);
    std::vector<uint32_t> x_su(n, 0u);
    const uint32_t kCanaryBits = 0x7FC0BEEFu;
    float kCanary;
    std::memcpy(&kCanary, &kCanaryBits, 4);
    std::vector<float> h_buf(size_t(rr) * 512u, kCanary);
    std::vector<float> sh_h(size_t(n) * 512u, kCanary);

    for (int a_idx : {0, 9}) {
        execute_cta(
            dim3(0, unsigned(sh_slots + a_idx), 0),
            dim3(16, unsigned(sh_slots + rr), 1),
            [&]() {
                imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel<4, true, true>(
                    slots_layer.data(), d_ids.data(), x_tracked, x_sc.data(), x_su.data(),
                    h_buf.data(), 0, 0, 0, 0, n, rr, 0.0f,
                    nullptr, 0, 0, nullptr, 0, 0, sh_h.data(), 0.0f, 1.0f, 1.0f);
            },
            true);
    }
    for (float v : h_buf) require(__float_as_uint(v) == kCanaryBits, "GU_EARLY_EXIT_DIRTIED_HBUF");
}

int main() {
    static CtaRuntime rt;
    cta = &rt;
    // Algorithm G matrix: R={4,8} x HAS_SHARED={T,F} x SPLIT_PROJ={T,F} x odd/even cnt={1,2,3,4} x bx={0,1,15} x clamp={0,3.5} + early exits
    run_gu_case<4, true,  true> ("c01_r4_sp_routed_cnt1", 4, 0,  false, {2},          0.0f);
    run_gu_case<4, true,  true> ("c02_r4_sp_routed_cnt2", 4, 1,  false, {0, 3},       3.5f);
    run_gu_case<4, false, true> ("c03_r4_sp_routed_cnt3", 4, 15, false, {0, 1, 3},    2.25f);
    run_gu_case<4, true,  true> ("c04_r4_sp_routed_cnt4", 4, 7,  false, {0, 1, 2, 3}, 0.0f);
    run_gu_case<4, true,  true> ("c05_r4_sp_shared_odd",  3, 3,  true,  {0},          4.0f);
    run_gu_case<4, true,  true> ("c06_r4_sp_shared_even", 4, 14, true,  {0},          0.0f);
    run_gu_case<8, true,  true> ("c07_r8_sp_routed_cnt3", 7, 11, false, {1, 4, 6},    3.0f);
    run_gu_case<8, true,  true> ("c08_r8_sp_shared_odd",  7, 5,  true,  {0},          0.0f);
    run_gu_case<4, true,  false>("c09_r4_nosp_cnt3",      4, 2,  false, {0, 2, 3},    3.5f);
    run_gu_case<8, false, false>("c10_r8_nosp_cnt2",      6, 9,  false, {1, 5},       0.0f);
    run_gu_case<4, true,  true> ("c11_r4_sp_last_tok",    4, 12, false, {3},          0.0f);
    run_gu_early_exit_cases();
    std::printf("GU_SUBR2_ALL_OK count=13\n");
    return 0;
}
'''


# =============================================================================
# Section 5: R2 Live 256-Fiber DOWN subr2 Harness (Barrier Budget + 0-ULP)
# =============================================================================

def _instrument_down_subr2(u4_src: str) -> str:
    pp = strip_inline_asm(strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS)))
    h_bmax = extract_definition(pp, "u4_block_max_256_smem128")
    h_bsum = extract_definition(pp, "u4_block_sum_256_smem128")
    h_red4 = extract_definition(pp, "u4_reduce4_u32_smem128")
    h_qh = extract_definition(pp, "u4_quant_h512_256t_smem128")
    k = extract_definition(pp, K_DOWN_SUBR2)
    assert h_bmax and h_bsum and h_red4 and h_qh and k

    h_bmax = h_bmax.replace("float* sw8", "BPtr<float> sw8").replace("const float* p =", "auto p =")
    h_bsum = h_bsum.replace("uint32_t* sw8", "BPtr<uint32_t> sw8").replace("const uint32_t* p =", "auto p =")
    h_qh = (
        h_qh.replace("uint32_t* __restrict__ sh,", "BPtr<uint32_t> sh,")
        .replace("float* s_wmax,", "BPtr<float> s_wmax,")
        .replace("uint32_t* s_wsum,", "BPtr<uint32_t> s_wsum,")
    )

    # Replace `s_ti_u` union
    m_sti = re.search(r"(?:alignas\s*\(\s*8\s*\)\s*)?__shared__\s+union\s*\{", k)
    assert m_sti
    cb_sti = find_matching_brace(k, m_sti.end() - 1)
    semi_sti = k.find(";", cb_sti)
    sti_orig = k[m_sti.start() : semi_sti + 1]
    ms = re.search(r"struct\s*\{(.*?)\}\s*selected\s*;", sti_orig, re.DOTALL)
    assert ms
    sel_fields = ms.group(1)
    sti_proxy = (
        '    ByteArena* _stia = cta->slot(0, "s_ti_u", kMaxSlots * 4);\n'
        '    struct _DownSelected {\n' + sel_fields + '\n    };\n'
        '    static_assert(sizeof(_DownSelected) <= 512u, "_DownSelected exceeds sel_raw");\n'
        '    struct _StiProxy {\n'
        '        TrackedSmem1D<int32_t, kMaxSlots> ids;\n'
        '        ByteArena* arena;\n'
        '        struct _SelSlot {\n'
        '            ByteArena* a;\n'
        '            _SelSlot& operator=(const _DownSelected& v) {\n'
        '                a->check_write_bytes(0, int(kMaxSlots * 4), int(threadIdx.x), cta->epoch);\n'
        '                std::memcpy(cta->sel_raw.data(), &v, sizeof(v));\n'
        '                return *this;\n'
        '            }\n'
        '            operator _DownSelected() const {\n'
        '                a->check_read_bytes(0, int(kMaxSlots * 4), int(threadIdx.x), cta->epoch);\n'
        '                _DownSelected out{};\n'
        '                std::memcpy(&out, cta->sel_raw.data(), sizeof(out));\n'
        '                return out;\n'
        '            }\n'
        '        } selected;\n'
        '        explicit _StiProxy(ByteArena* a) : ids(a, 0), arena(a), selected{a} {}\n'
        '    } s_ti_u(_stia);'
    )
    k = k[: m_sti.start()] + sti_proxy + k[semi_sti + 1 :]
    k = re.sub(r"const\s+volatile\s+auto\s*&\s*sel\s*=\s*s_ti_u\.selected\s*;", "_DownSelected sel = s_ti_u.selected;", k)

    k = re.sub(r"__shared__\s+uint32_t\s+sh\s*\[\s*kSubR\s*\*\s*128\s*\]\s*;",
               'TrackedSmem1D<uint32_t, kSubR * 128> sh(cta->slot(1, "sh", kSubR * 128 * 4), 0);', k)
    k = re.sub(r"__shared__\s+float\s+s_wmax\s*\[\s*8\s*\]\s*;",
               'TrackedSmem1D<float, 8> s_wmax(cta->slot(2, "s_wmax", 32), 0);', k)
    k = re.sub(r"__shared__\s+uint32_t\s+s_wsum\s*\[\s*8\s*\]\s*;",
               'TrackedSmem1D<uint32_t, 8> s_wsum(cta->slot(3, "s_wsum", 32), 0);', k)
    k = re.sub(r"__shared__\s+float\s+s_hsc\s*\[\s*kSubR\s*\]\s*;",
               'TrackedSmem1D<float, kSubR> s_hsc(cta->slot(4, "s_hsc", kSubR * 4), 0);', k)
    k = re.sub(r"__shared__\s+uint32_t\s+s_hsu\s*\[\s*kSubR\s*\]\s*;",
               'TrackedSmem1D<uint32_t, kSubR> s_hsu(cta->slot(5, "s_hsu", kSubR * 4), 0);', k)
    k = re.sub(r"__shared__\s+U4Red128Smem\s+s_red\s*;",
               'U4Red128Smem s_red(cta->slot(6, "s_red", 512));', k)
    k = k.replace("const uint32_t* xp,", "BPtr<uint32_t> xp,")
    return "\n".join([h_bmax, h_bsum, h_red4, h_qh, k])


DOWN_HARNESS_MAIN = r'''
static uint32_t g_dn_rng = 0xD1B54A32u;
static uint32_t dn_next() { g_dn_rng = g_dn_rng * 1664525u + 1013904223u; return g_dn_rng; }
static float dn_rf() { return float(int32_t(dn_next() >> 8) - (1 << 23)) * (1.0f / float(1 << 23)); }

static void pack_down_u4(const std::vector<uint8_t>& q4, int n_out, int n_in,
                         std::vector<uint4>& wp, std::vector<uint32_t>& wsu) {
    const int nb64 = n_out / 64;
    const int k128 = n_in / 128;
    wp.assign(size_t(nb64) * size_t(k128) * 256u, make_uint4(0, 0, 0, 0));
    wsu.assign(size_t(n_out), 0u);
    for (int b64 = 0; b64 < nb64; ++b64) {
        for (int kt = 0; kt < k128; ++kt) {
            for (int tid = 0; tid < 256; ++tid) {
                const int r64 = tid >> 2;
                const int k4 = tid & 3;
                const int row = b64 * 64 + r64;
                uint32_t words[4] = {0, 0, 0, 0};
                for (int wi = 0; wi < 4; ++wi) {
                    uint32_t w = 0u;
                    const int k_lo = kt * 32 + wi * 8 + k4;
                    const int k_hi = k_lo + 4;
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t lo = q4[size_t(row) * size_t(n_in) + size_t(k_lo * 4 + b)] & 0xFu;
                        const uint8_t hi = q4[size_t(row) * size_t(n_in) + size_t(k_hi * 4 + b)] & 0xFu;
                        w |= uint32_t(lo | (hi << 4)) << (b * 8);
                        wsu[row] += uint32_t(lo) + uint32_t(hi);
                    }
                    words[wi] = w;
                }
                wp[(size_t(b64) * size_t(k128) + size_t(kt)) * 256u + size_t(tid)] =
                    make_uint4(words[0], words[1], words[2], words[3]);
            }
        }
    }
}

static void ref_quant_h512(const float* h, uint32_t* u32_out, float& sc_out, uint32_t& su_out) {
    float am = 0.0f;
    for (int i = 0; i < 512; ++i) am = fmaxf(am, fabsf(h[i]));
    sc_out = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    const float hinv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    uint32_t su = 0u;
    for (int w = 0; w < 128; ++w) {
        uint32_t pack = 0u;
        for (int b = 0; b < 4; ++b) {
            uint32_t u = 128u;
            if (am > 0.0f) {
                int q = __float2int_rn(h[w * 4 + b] * hinv);
                q = max(-127, min(127, q));
                u = uint32_t(q + 128);
            }
            pack |= u << (b * 8);
            su += u;
        }
        u32_out[w] = pack;
    }
    su_out = su;
}

template <int R, bool HAS_SHARED, bool SERIAL_TILE, bool PREQUANT_H>
static void run_down_case(const char* name, int n, int bx, bool test_shared,
                          const std::vector<int>& route_toks, bool zero_h, int max_bars) {
    constexpr int kNOut = 2048;
    constexpr int kNIn = 512;
    const int rr = n * 8;
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;

    std::vector<uint8_t> d_q4(size_t(kNOut) * kNIn);
    for (auto& v : d_q4) v = uint8_t(dn_next() & 15u);
    std::vector<uint4> d_w;
    std::vector<uint32_t> d_su;
    pack_down_u4(d_q4, kNOut, kNIn, d_w, d_su);
    std::vector<float> d_sc(kNOut);
    for (int i = 0; i < kNOut; ++i) d_sc[i] = 0.01f + 0.02f * fabsf(dn_rf());

    const size_t w_b = d_w.size() * sizeof(uint4);
    const size_t sc_b = size_t(kNOut) * sizeof(float);
    const size_t su_b = size_t(kNOut) * sizeof(uint32_t);
    std::vector<uint8_t> blob(w_b + sc_b + su_b, 0u);
    std::memcpy(blob.data(), d_w.data(), w_b);
    std::memcpy(blob.data() + w_b, d_sc.data(), sc_b);
    std::memcpy(blob.data() + w_b + sc_b, d_su.data(), su_b);

    std::vector<const void*> slots_layer(16, nullptr);
    slots_layer[5] = blob.data();

    std::vector<int32_t> d_ids(size_t(rr), 2);
    int first_a = -1;
    std::vector<int> dst_slots;
    for (int tk : route_toks) {
        const int a = tk * 8 + (tk % 7);
        d_ids[size_t(a)] = 5;
        if (first_a < 0) first_a = a;
        dst_slots.push_back(a);
    }

    std::vector<float> h_buf(size_t(rr) * 512u, 0.0f);
    std::vector<float> sh_h_buf(size_t(n) * 512u, 0.0f);
    if (!zero_h) {
        for (auto& v : h_buf) v = 2.0f * dn_rf();
        for (auto& v : sh_h_buf) v = 2.0f * dn_rf();
    }

    // Build prequant buffers [0..rr-1] routed, [rr..rr+n-1] shared
    const int tot_preq = rr + n;
    std::vector<uint32_t> preq_u32(size_t(tot_preq) * 128u, 0x80808080u);
    std::vector<float> preq_sc(size_t(tot_preq), 0.0f);
    std::vector<uint32_t> preq_su(size_t(tot_preq), 0u);
    for (int i = 0; i < rr; ++i) {
        ref_quant_h512(h_buf.data() + size_t(i) * 512u,
                       preq_u32.data() + size_t(i) * 128u, preq_sc[i], preq_su[i]);
    }
    for (int i = 0; i < n; ++i) {
        ref_quant_h512(sh_h_buf.data() + size_t(i) * 512u,
                       preq_u32.data() + size_t(rr + i) * 128u, preq_sc[rr + i], preq_su[rr + i]);
    }

    const uint32_t kCanaryBits = 0x7FC0A11Cu;
    float kCanary;
    std::memcpy(&kCanary, &kCanaryBits, 4);
    std::vector<float> d_buf(size_t(rr + 2) * kNOut, kCanary);
    std::vector<float> sh_out(size_t(n + 2) * kNOut, kCanary);

    const int by = test_shared ? (sh_slots - 1) : (sh_slots + first_a);
    const float sh_os = 0.85f;

    const int bars = execute_cta(
        dim3(unsigned(bx), unsigned(by), 0),
        dim3(16, unsigned(sh_slots + rr), 1),
        [&]() {
            imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<R, HAS_SHARED, SERIAL_TILE, PREQUANT_H>(
                slots_layer.data(), d_ids.data(), h_buf.data(), d_buf.data(),
                0u, w_b, w_b + sc_b, kNOut, n, rr,
                blob.data(), w_b, w_b + sc_b, sh_h_buf.data(), sh_out.data(), sh_os,
                PREQUANT_H ? preq_u32.data() : nullptr,
                PREQUANT_H ? preq_sc.data() : nullptr,
                PREQUANT_H ? preq_su.data() : nullptr);
        });

    if (max_bars > 0 && bars > max_bars) {
        std::ostringstream os;
        os << name << " DOWN_BARRIER_EXCEEDED(got=" << bars << " max=" << max_bars << ")";
        throw std::runtime_error(os.str());
    }

    const float* out_ptr = test_shared ? sh_out.data() : d_buf.data();
    const float os_v = test_shared ? sh_os : 1.0f;
    std::vector<int> check_dst;
    if (test_shared) {
        const int r0 = by * 2;
        const int cnt = std::min(2, n - r0);
        for (int i = 0; i < cnt; ++i) check_dst.push_back(r0 + i);
    } else {
        check_dst = dst_slots;
    }

    for (int dst_i : check_dst) {
        const int pq_idx = test_shared ? (rr + dst_i) : dst_i;
        const uint32_t* hu = preq_u32.data() + size_t(pq_idx) * 128u;
        const float hsc = preq_sc[pq_idx];
        for (int r = bx * 128; r < (bx + 1) * 128; ++r) {
            int32_t acc = 0;
            for (int k = 0; k < 512; ++k) {
                const int hv = int((hu[k >> 2] >> ((k & 3) * 8)) & 0xFFu) - 128;
                const int dv = int(d_q4[size_t(r) * 512u + size_t(k)]) - 8;
                acc += hv * dv;
            }
            const float want = float(acc) * (d_sc[r] * os_v * hsc);
            const float got = out_ptr[size_t(dst_i) * kNOut + size_t(r)];
            if (!eq_f32_bits(got, want)) {
                std::ostringstream os;
                os << name << " DOWN_0ULP_MISMATCH(dst=" << dst_i << " r=" << r
                   << " got=" << got << " want=" << want << ")";
                throw std::runtime_error(os.str());
            }
        }
    }
    const int tail_start = test_shared ? n : rr;
    for (int i = 0; i < 2 * kNOut; ++i) {
        require_s(__float_as_uint(out_ptr[size_t(tail_start) * kNOut + size_t(i)]) == kCanaryBits,
                  std::string(name) + ": DOWN_TAIL_CANARY_CORRUPTED");
    }
}

int main() {
    static CtaRuntime rt;
    cta = &rt;
    // Exact barrier budgets for SERIAL_TILE=true, PREQUANT_H=true:
    // routed cnt=1 <= 9, cnt=2 <= 14, cnt=3 <= 24; shared cnt=1 <= 8, cnt=2 <= 13
    run_down_case<4, true,  true,  true> ("d01_r4_st_pq_routed_cnt1", 4, 0,  false, {2},       false, 9);
    run_down_case<4, true,  true,  true> ("d02_r4_st_pq_routed_cnt2", 4, 5,  false, {0, 3},    false, 14);
    run_down_case<4, false, true,  true> ("d03_r4_st_pq_routed_cnt3", 4, 15, false, {0, 1, 3}, false, 24);
    run_down_case<4, true,  true,  true> ("d04_r4_st_pq_shared_odd",  3, 7,  true,  {0},       false, 8);
    run_down_case<4, true,  true,  true> ("d05_r4_st_pq_shared_even", 4, 14, true,  {0},       false, 13);
    run_down_case<8, true,  true,  true> ("d06_r8_st_pq_routed_cnt3", 7, 11, false, {1, 4, 6}, false, 24);
    run_down_case<4, true,  true,  false>("d07_r4_st_inline_cnt2",    4, 2,  false, {1, 2},    false, 0);
    run_down_case<4, true,  true,  false>("d08_r4_st_inline_zero_h",  4, 3,  false, {0, 3},    true,  0);
    run_down_case<4, true,  false, true> ("d09_r4_nost_pq_cnt2",      4, 4,  false, {0, 2},    false, 0);
    run_down_case<8, false, false, false>("d10_r8_nost_inline_cnt1",  6, 9,  false, {5},       false, 0);
    // Early-exit CTA witnesses: negative eid (a=0) and dedup-skipped duplicate (a=9)
    {
        constexpr int n = 4, rr = 32, sh_slots = 2;
        std::vector<const void*> slots_layer(16, nullptr);
        std::vector<int32_t> d_ids(rr, 2);
        d_ids[0] = -1;
        d_ids[1] = 5;
        d_ids[9] = 5;
        const uint32_t kCanaryBits = 0x7FC0A11Cu;
        float kCanary;
        std::memcpy(&kCanary, &kCanaryBits, 4);
        std::vector<float> d_buf(size_t(rr) * 2048u, kCanary);
        for (int a_idx : {0, 9}) {
            execute_cta(
                dim3(0, unsigned(sh_slots + a_idx), 0),
                dim3(16, unsigned(sh_slots + rr), 1),
                [&]() {
                    imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<4, true, true, true>(
                        slots_layer.data(), d_ids.data(), nullptr, d_buf.data(),
                        0, 0, 0, 2048, n, rr, nullptr, 0, 0, nullptr, nullptr, 1.0f,
                        nullptr, nullptr, nullptr);
                });
        }
        for (float v : d_buf) require(__float_as_uint(v) == kCanaryBits, "DOWN_EARLY_EXIT_DIRTIED_DBUF");
    }
    std::printf("DOWN_SUBR2_ALL_OK count=12\n");
    return 0;
}
'''


# =============================================================================
# Section 6: R3 Live 256-Fiber PerHead128 Harness (PROT_NONE + 0-ULP)
# =============================================================================

def _instrument_ph128(u4_src: str) -> str:
    pp = strip_inline_asm(strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS)))
    k = extract_definition(pp, K_PH128)
    assert k is not None

    m = re.search(r"__shared__\s+union\s*\{", k)
    assert m
    cb = find_matching_brace(k, m.end() - 1)
    semi = k.find(";", cb)
    sm_proxy = (
        '    ByteArena* _sma = cta->slot(0, "sm", 2048);\n'
        '    struct _SmProxy {\n'
        '        TrackedSmem1D<uint32_t, 512> sx;\n'
        '        TrackedSmem2D<float, R, k_p * 8> sr_f;\n'
        '        explicit _SmProxy(ByteArena* a) : sx(a, 0), sr_f(a, 0) {}\n'
        '    } sm(_sma);'
    )
    k = k[: m.start()] + sm_proxy + k[semi + 1 :]
    k = re.sub(
        r"__shared__\s+float\s+s_hsc\s*\[\s*(\d+)\s*\]\s*;",
        r'TrackedSmem1D<float, \1> s_hsc(cta->slot(1, "s_hsc", \1 * 4), 0);',
        k,
    )
    k = re.sub(
        r"__shared__\s+int32_t\s+s_hbi\s*\[\s*(\d+)\s*\]\s*;",
        r'TrackedSmem1D<int32_t, \1> s_hbi(cta->slot(2, "s_hbi", \1 * 4), 0);',
        k,
    )
    k = re.sub(
        r"__shared__\s+int32_t\s+s_ep\s*\[\s*(\d+)\s*\]\s*;",
        r'TrackedSmem1D<int32_t, \1> s_ep(cta->slot(3, "s_ep", \1 * 4), 0);',
        k,
    )
    k = re.sub(r"\bfloat\s*\*\s*sf\s*=", "auto sf =", k)
    k = rewrite_reinterpret_to_bptr(k)
    return k


PH128_HARNESS_MAIN = r'''
static uint32_t g_ph_rng = 0x517CC1B7u;
static uint32_t ph_next() { g_ph_rng = g_ph_rng * 1664525u + 1013904223u; return g_ph_rng; }
static float ph_rf() { return float(int32_t(ph_next() >> 8) - (1 << 23)) * (1.0f / float(1 << 23)); }

static void ref_ph128(const uint4* w_u4, const float* w_scales,
                      const uint32_t* x_u32, const float* h_scale, const int32_t* h_bias,
                      float* y_out, int n_in, int logical_n_out, int rows, float out_scale, int R) {
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int kStride = (R == 2) ? 256 : ((R == 4) ? 128 : 64);
    const int k_p = kStride >> 5;
    const int n_passes = k_u32 / kStride;
    const int n_b8 = (logical_n_out + 7) >> 3;

    for (int b8 = 0; b8 < n_b8; ++b8) {
        const int b64 = b8 >> 3;
        const int sub8 = b8 & 7;
        for (int row8 = 0; row8 < 8; ++row8) {
            const int mr = b8 * 8 + row8;
            if (mr >= logical_n_out) continue;
            const float ws = w_scales[mr] * out_scale;
            for (int ri = 0; ri < rows; ++ri) {
                float slot_sums[8]{};
                for (int kt = 0; kt < k_p; ++kt) {
                    float lane_f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int p = 0; p < n_passes; ++p) {
                        const int h_idx = ri * k128 + p * k_p + kt;
                        const float hsc = h_scale[h_idx];
                        const int32_t hbi = h_bias[h_idx];
                        for (int k4 = 0; k4 < 4; ++k4) {
                            const int lane32 = row8 * 4 + k4;
                            const uint4 wv = w_u4[size_t(b64) * size_t(k_u32 >> 5) * 256u +
                                                  size_t(sub8 * 32 + lane32) +
                                                  size_t(p * k_p + kt) * 256u];
                            const uint32_t* xp = x_u32 + size_t(ri) * size_t(k_u32) +
                                                 size_t(p * kStride + kt * 32 + k4);
                            unsigned int dot = 0u, wsu = 0u;
                            uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
                            for (int wi = 0; wi < 4; ++wi) {
                                const uint32_t lo = ww[wi] & 0x0F0F0F0Fu;
                                const uint32_t hi = (ww[wi] >> 4) & 0x0F0F0F0Fu;
                                wsu = __dp4a(lo, 0x01010101u, wsu);
                                wsu = __dp4a(hi, 0x01010101u, wsu);
                                dot = __dp4a(lo, xp[wi * 8 + 0], dot);
                                dot = __dp4a(hi, xp[wi * 8 + 4], dot);
                            }
                            const int32_t c = int32_t(dot - (wsu << 7)) + ((k4 == 0) ? hbi : 0);
                            lane_f[k4] = fmaf(float(c), hsc, lane_f[k4]);
                        }
                    }
                    slot_sums[kt] = (lane_f[0] + lane_f[1]) + (lane_f[2] + lane_f[3]);
                }
                float tot = 0.0f;
                for (int k = 0; k < k_p; ++k) tot += slot_sums[k];
                y_out[size_t(ri) * size_t(logical_n_out) + size_t(mr)] = tot * ws;
            }
        }
    }
}

template <int R>
static void run_ph128_case(const char* name, int n_in, int logical_n_out, int rows,
                           const std::vector<int>& b8_list, float out_scale) {
    const int n_out_pad = (logical_n_out + 63) & ~63;
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const size_t w_words = size_t(n_out_pad / 64) * size_t(k_u32 >> 5) * 256u;

    std::vector<uint4> w_u4(w_words);
    for (auto& w : w_u4) w = make_uint4(ph_next(), ph_next(), ph_next(), ph_next());

    // PROT_NONE tail-guarded x_u32, h_scale, h_bias, w_scales
    GuardedBuf g_x, g_hsc, g_hbi, g_wsc;
    g_x.alloc(size_t(rows) * size_t(k_u32) * sizeof(uint32_t));
    g_hsc.alloc(size_t(rows) * size_t(k128) * sizeof(float));
    g_hbi.alloc(size_t(rows) * size_t(k128) * sizeof(int32_t));
    g_wsc.alloc(size_t(logical_n_out) * sizeof(float));

    uint32_t* x_u32 = g_x.as<uint32_t>();
    float* h_scale = g_hsc.as<float>();
    int32_t* h_bias = g_hbi.as<int32_t>();
    float* w_scales = g_wsc.as<float>();

    for (size_t i = 0; i < size_t(rows) * size_t(k_u32); ++i) x_u32[i] = ph_next();
    for (size_t i = 0; i < size_t(rows) * size_t(k128); ++i) {
        h_scale[i] = 0.01f + 0.05f * fabsf(ph_rf());
        h_bias[i] = int32_t(int(ph_next() % 2001u) - 1000);
    }
    for (int i = 0; i < logical_n_out; ++i) w_scales[i] = 0.02f + 0.03f * fabsf(ph_rf());

    std::vector<float> ref_y(size_t(rows) * size_t(logical_n_out), 0.0f);
    ref_ph128(w_u4.data(), w_scales, x_u32, h_scale, h_bias, ref_y.data(),
              n_in, logical_n_out, rows, out_scale, R);

    const uint32_t kCanaryBits = 0x7FC0D00Du;
    float kCanary;
    std::memcpy(&kCanary, &kCanaryBits, 4);
    const size_t y_valid = size_t(rows) * size_t(logical_n_out);
    std::vector<float> got_y(y_valid + size_t(logical_n_out) * 2u, kCanary);

    const int n_b8 = (logical_n_out + 7) >> 3;
    for (int b8 : b8_list) {
        execute_cta(
            dim3(unsigned(b8), 0, 0),
            dim3(unsigned(n_b8), 1, 1),
            [&]() {
                imma_u4_c64_perhead128_256cta_rN_kernel<R>(
                    w_u4.data(), w_scales, x_u32, h_scale, h_bias,
                    got_y.data(), n_in, logical_n_out, rows, out_scale);
            });
        for (int t = 0; t < 8; ++t) {
            const int mr = b8 * 8 + t;
            if (mr >= logical_n_out) continue;
            for (int ri = 0; ri < rows; ++ri) {
                const size_t idx = size_t(ri) * size_t(logical_n_out) + size_t(mr);
                if (!eq_f32_bits(got_y[idx], ref_y[idx])) {
                    std::ostringstream os;
                    os << name << " PH128_0ULP_MISMATCH(b8=" << b8 << " ri=" << ri << " mr=" << mr
                       << " got=" << got_y[idx] << " want=" << ref_y[idx] << ")";
                    throw std::runtime_error(os.str());
                }
            }
        }
    }
    // Verify tail canaries beyond rows * logical_n_out were untouched
    for (size_t i = y_valid; i < got_y.size(); ++i) {
        require_s(__float_as_uint(got_y[i]) == kCanaryBits, std::string(name) + ": PH128_TAIL_CANARY_CORRUPTED");
    }
}

int main() {
    static CtaRuntime rt;
    cta = &rt;
    // Algorithm G: R={2,4,8} x rows={1..R} x n_in={2048,4096} x unaligned logical_n_out tail block
    run_ph128_case<2>("p01_r2_rows1_2048_unaligned", 2048, 515,  1, {0, 1, 64},     1.0f);
    run_ph128_case<2>("p02_r2_rows2_4096_prod",      4096, 2048, 2, {0, 127, 255},  0.5f);
    run_ph128_case<4>("p03_r4_rows3_4096_unaligned", 4096, 2045, 3, {0, 63, 255},   1.25f);
    run_ph128_case<4>("p04_r4_rows4_2048_prod",      2048, 2048, 4, {0, 128, 255},  1.0f);
    run_ph128_case<8>("p05_r8_rows5_4096_unaligned", 4096, 517,  5, {0, 32, 64},    0.75f);
    run_ph128_case<8>("p06_r8_rows8_4096_prod",      4096, 2048, 8, {0, 100, 255},  1.0f);
    run_ph128_case<8>("p07_r8_rows1_2048_min",       2048, 513,  1, {0, 64},        2.0f);
    run_ph128_case<2>("p08_r2_rows2_1024_1pass",     1024, 519,  2, {0, 64},        1.0f);
    run_ph128_case<4>("p09_r4_rows2_1024_2pass",     1024, 519,  2, {0, 64},        0.5f);
    std::printf("PH128_ALL_OK count=9\n");
    return 0;
}
'''


# =============================================================================
# Section 7: R4 Live 256-Fiber GR Prep Staggered Half-Step Harness (0-ULP + PROT_NONE)
# =============================================================================

def _instrument_gr_prep(repack_src: str) -> str:
    pp = strip_inline_asm(strip_comments(preprocess_view(repack_src, MUSA_DEV_MACROS)))
    pack4 = extract_definition(pp, "pack4_u8_from_f4")
    smooth = extract_definition(pp, "imma_apply_smooth_f4")
    bmax = extract_definition(pp, "imma_block_max_256_shfl")
    bsum = extract_definition(pp, "imma_block_sum_u_256_shfl")
    k = extract_definition(pp, K_GR_PREP)
    assert pack4 and smooth and bmax and bsum and k

    bmax = bmax.replace("float* sw", "BPtr<float> sw")
    bsum = bsum.replace("uint32_t* sw", "BPtr<uint32_t> sw")
    k = re.sub(
        r"__shared__\s+float\s+s_wrms\s*\[\s*16\s*\]\s*;",
        'TrackedSmem1D<float, 16> s_wrms(cta->slot(0, "s_wrms", 64), 0);',
        k,
    )
    k = re.sub(
        RBUF_UNION_RE,
        'ByteArena* _rba = cta->slot(1, "rbuf", 32); '
        'struct _Rbuf { TrackedSmem1D<float, 8> wmax; TrackedSmem1D<uint32_t, 8> wsum; '
        'explicit _Rbuf(ByteArena* a) : wmax(a, 0), wsum(a, 0) {} } rbuf(_rba);',
        k,
    )
    return "\n".join([pack4, smooth, bmax, bsum, k])


GR_PREP_HARNESS_MAIN = r'''
static uint32_t g_gp_rng = 0x243F6A88u;
static uint32_t gp_next() { g_gp_rng = g_gp_rng * 1664525u + 1013904223u; return g_gp_rng; }
static float gp_rf() { return float(int32_t(gp_next() >> 8) - (1 << 23)) * (1.0f / float(1 << 23)); }

// Independent strict serial k=0..n_used-1 reference for imma_gr_prep_norm_quant_kernel<true, false, WRITE_R_INPLACE>
static void ref_gr_prep(int ks, int r_idx, bool write_r_inplace,
                        const float* r_in, const float* fo, const float* sg,
                        const float* d_exp, const float* w_moe, const float* prev_inj,
                        const float* w_norm, const uint16_t* w_smooth,
                        int n_used, float eps,
                        std::vector<float>& out_r, std::vector<float>& out_comb,
                        std::vector<float>& out_xn, std::vector<uint32_t>& out_u32,
                        float& out_sc, uint32_t& out_su) {
    const size_t first = size_t(r_idx) * size_t(n_used);
    const float sgv = herd::musa_math::sigmoidf_fast(sg[r_idx]);
    std::vector<float> f(2048);
    for (int i = 0; i < 2048; ++i) f[i] = fo[size_t(r_idx) * 2048u + size_t(i)] * sgv;
    for (int k = 0; k < n_used; ++k) {
        const float wk = w_moe[first + size_t(k)];
        const float* dk = d_exp + (first + size_t(k)) * 2048u;
        for (int i = 0; i < 2048; ++i) f[i] = fmaf(wk, dk[i], f[i]);
    }
    out_comb = f;
    const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[size_t(r_idx) * 4u + size_t(ks)] * 0.25f);
    const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
    out_r.resize(2048);
    for (int i = 0; i < 2048; ++i) {
        f[i] = fmaf(f[i], gw, r_in[stream_off + size_t(i)]);
        out_r[i] = write_r_inplace ? f[i] : r_in[stream_off + size_t(i)];
    }

    // Exact warp xor reduction order matching s_wrms[0..15]
    float wrms[16]{};
    for (int w = 0; w < 8; ++w) {
        float s0[32], s1[32];
        for (int l = 0; l < 32; ++l) {
            const int tid = w * 32 + l;
            const int b0 = tid * 4;
            const int b1 = (256 + tid) * 4;
            s0[l] = f[b0] * f[b0] + f[b0 + 1] * f[b0 + 1] + f[b0 + 2] * f[b0 + 2] + f[b0 + 3] * f[b0 + 3];
            s1[l] = f[b1] * f[b1] + f[b1 + 1] * f[b1 + 1] + f[b1 + 2] * f[b1 + 2] + f[b1 + 3] * f[b1 + 3];
        }
        for (int off : {16, 8, 4, 2, 1}) {
            float n0[32], n1[32];
            for (int l = 0; l < 32; ++l) {
                n0[l] = s0[l] + s0[l ^ off];
                n1[l] = s1[l] + s1[l ^ off];
            }
            std::memcpy(s0, n0, sizeof(s0));
            std::memcpy(s1, n1, sizeof(s1));
        }
        wrms[w] = s0[0];
        wrms[8 + w] = s1[0];
    }
    float ss_tot = wrms[0];
    for (int i = 1; i < 16; ++i) ss_tot += wrms[i];
    const float inv = herd::musa_math::rsqrtf_fast(ss_tot * (1.0f / 2048.0f) + eps);
    out_xn.resize(2048);
    for (int i = 0; i < 2048; ++i) {
        f[i] = (f[i] * inv) * w_norm[size_t(ks) * 2048u + size_t(i)];
        out_xn[i] = f[i];
    }
    if (w_smooth) {
        for (int i = 0; i < 2048; ++i) {
            __half hh{w_smooth[size_t(ks) * 2048u + size_t(i)]};
            f[i] *= __half2float(hh);
        }
    }
    float amax = 0.0f;
    for (int i = 0; i < 2048; ++i) amax = fmaxf(amax, fabsf(f[i]));
    out_sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    out_u32.assign(512, 0x80808080u);
    uint32_t su = 0u;
    if (amax > 0.0f) {
        for (int tid = 0; tid < 256; ++tid) {
            uint32_t lsum = 0u;
            const int b0 = tid * 4, b1 = (256 + tid) * 4;
            out_u32[tid] = pack4_u8_from_f4({f[b0], f[b0+1], f[b0+2], f[b0+3]}, qinv, lsum);
            out_u32[256 + tid] = pack4_u8_from_f4({f[b1], f[b1+1], f[b1+2], f[b1+3]}, qinv, lsum);
            su += lsum;
        }
    } else {
        su = 2048u * 128u;
    }
    out_su = su;
}

template <bool WRITE_R_INPLACE>
static void run_gr_prep_case(const char* name, int ks, int r_idx, int rows, int n_used,
                             bool with_comb, bool with_smooth, int mode) {
    // mode: 0=random, 1=all_zero (amax==0), 2=non_assoc_cancel (kills dual-accum chain!)
    const size_t total_streams = size_t(rows) * 4u;
    std::vector<float> r_orig(total_streams * 2048u, 0.0f);
    std::vector<float> fo(size_t(rows) * 2048u, 0.0f);
    std::vector<float> sg(size_t(rows), 0.3f);
    std::vector<float> prev_inj(size_t(rows) * 4u, 0.5f);
    std::vector<float> w_norm(4u * 2048u, 1.0f);
    std::vector<uint16_t> w_smooth(4u * 2048u, 0x3C00u); // 1.0 in fp16

    // Exact PROT_NONE tail guard directly after the last valid d_exp row (and w_moe)!
    const size_t n_d_rows = size_t(r_idx + 1) * size_t(n_used);
    GuardedBuf g_dexp, g_wmoe;
    g_dexp.alloc(n_d_rows * 2048u * sizeof(float));
    g_wmoe.alloc(n_d_rows * sizeof(float));
    float* d_exp = g_dexp.as<float>();
    float* w_moe = g_wmoe.as<float>();

    if (mode == 0) {
        for (auto& v : r_orig) v = gp_rf();
        for (auto& v : fo) v = gp_rf();
        for (auto& v : sg) v = 2.0f * gp_rf();
        for (auto& v : prev_inj) v = 3.0f * gp_rf();
        for (auto& v : w_norm) v = 0.5f + fabsf(gp_rf());
        for (size_t i = 0; i < w_smooth.size(); ++i) w_smooth[i] = uint16_t(0x3800u + (gp_next() & 0x07FFu));
        for (size_t i = 0; i < n_d_rows * 2048u; ++i) d_exp[i] = gp_rf();
        for (size_t i = 0; i < n_d_rows; ++i) w_moe[i] = 0.1f + 0.5f * gp_rf();
    } else if (mode == 2) {
        // Non-associative catastrophic cancellation probe:
        // k=0: +16777216.0f, k=1: +1.0f (swallowed by serial k=0->1!), k=2: -16777216.0f, k=3: +0.5f
        // Serial order gives 0.5f; split even/odd chains give (16777216 - 16777216) + (1.0 + 0.5) = 1.5f!
        for (auto& v : r_orig) v = 0.0f;
        for (auto& v : fo) v = 0.0f;
        for (auto& v : w_norm) v = 1.0f;
        for (size_t k = 0; k < size_t(n_used); ++k) {
            const size_t idx = size_t(r_idx) * size_t(n_used) + k;
            w_moe[idx] = 1.0f;
            float val = 0.0f;
            if ((k & 3u) == 0u) val = 16777216.0f;
            else if ((k & 3u) == 1u) val = 1.0f;
            else if ((k & 3u) == 2u) val = -16777216.0f;
            else val = 0.5f + 0.125f * float(k >> 2);
            for (int d = 0; d < 2048; ++d) {
                d_exp[idx * 2048u + size_t(d)] = (d & 1) ? val : -val;
            }
        }
    }

    std::vector<float> r_io = r_orig;
    const uint32_t kCanaryBits = 0x7FC0CAFEu;
    float kCanary;
    std::memcpy(&kCanary, &kCanaryBits, 4);
    std::vector<float> gr_xn(total_streams * 2048u, kCanary);
    std::vector<float> comb_out(size_t(rows) * 2048u, kCanary);
    std::vector<uint32_t> seg_u32(32u * 512u, 0xDEADBEEFu);
    std::vector<float> seg_sc(32u, kCanary);
    std::vector<uint32_t> seg_su(32u, 0xDEADBEEFu);
    const float eps = 1e-6f;

    execute_cta(
        dim3(unsigned(ks), unsigned(r_idx), 0),
        dim3(4, unsigned(rows), 1),
        [&]() {
            imma_gr_prep_norm_quant_kernel<true, false, WRITE_R_INPLACE>(
                r_io.data(), nullptr, fo.data(), sg.data(), d_exp, w_moe, prev_inj.data(),
                w_norm.data(), with_smooth ? w_smooth.data() : nullptr,
                gr_xn.data(), with_comb ? comb_out.data() : nullptr,
                seg_u32.data(), seg_sc.data(), seg_su.data(), n_used, eps);
        });

    std::vector<float> ref_r, ref_comb, ref_xn;
    std::vector<uint32_t> ref_u32;
    float ref_sc = 0.0f;
    uint32_t ref_su = 0u;
    ref_gr_prep(ks, r_idx, WRITE_R_INPLACE, r_orig.data(), fo.data(), sg.data(),
                d_exp, w_moe, prev_inj.data(), w_norm.data(),
                with_smooth ? w_smooth.data() : nullptr, n_used, eps,
                ref_r, ref_comb, ref_xn, ref_u32, ref_sc, ref_su);

    const size_t stream_off = (size_t(r_idx) * 4u + size_t(ks)) * 2048u;
    const size_t seg_idx = size_t(ks) * 8u + size_t(r_idx);
    for (int i = 0; i < 2048; ++i) {
        if (!eq_f32_bits(r_io[stream_off + size_t(i)], ref_r[size_t(i)])) {
            std::ostringstream os;
            os << name << " GR_PREP_R_IO_MISMATCH(i=" << i << " got=" << r_io[stream_off + size_t(i)]
               << " want=" << ref_r[size_t(i)] << ")";
            throw std::runtime_error(os.str());
        }
        if (!eq_f32_bits(gr_xn[stream_off + size_t(i)], ref_xn[size_t(i)])) {
            std::ostringstream os;
            os << name << " GR_PREP_XN_MISMATCH(i=" << i << " got=" << gr_xn[stream_off + size_t(i)]
               << " want=" << ref_xn[size_t(i)] << ")";
            throw std::runtime_error(os.str());
        }
        if (with_comb && ks == 0) {
            if (!eq_f32_bits(comb_out[size_t(r_idx) * 2048u + size_t(i)], ref_comb[size_t(i)])) {
                std::ostringstream os;
                os << name << " GR_PREP_COMB_MISMATCH(i=" << i << " got="
                   << comb_out[size_t(r_idx) * 2048u + size_t(i)] << " want=" << ref_comb[size_t(i)] << ")";
                throw std::runtime_error(os.str());
            }
        } else if (with_comb && ks != 0) {
            require_s(__float_as_uint(comb_out[size_t(r_idx) * 2048u + size_t(i)]) == kCanaryBits,
                      std::string(name) + ": GR_PREP_COMB_NONZERO_KS_DIRTIED");
        }
    }
    for (int w = 0; w < 512; ++w) {
        if (seg_u32[seg_idx * 512u + size_t(w)] != ref_u32[size_t(w)]) {
            std::ostringstream os;
            os << name << " GR_PREP_SEG_U32_MISMATCH(w=" << w << ")";
            throw std::runtime_error(os.str());
        }
    }
    require_s(eq_f32_bits(seg_sc[seg_idx], ref_sc), std::string(name) + ": GR_PREP_SEG_SC_MISMATCH");
    require_s(seg_su[seg_idx] == ref_su, std::string(name) + ": GR_PREP_SEG_SU_MISMATCH");
}

int main() {
    static CtaRuntime rt;
    cta = &rt;
    // Algorithm G: n_used={0,1,2,4,8,16} x WRITE_R_INPLACE={F,T} x ks={0..3} x comb x smooth x {rand, zero, non_assoc}
    run_gr_prep_case<true> ("g01_nused0_prot_none",   0, 0, 1, 0,  true,  false, 0);
    run_gr_prep_case<false>("g02_nused1_ks1_smooth",  1, 0, 2, 1,  true,  true,  0);
    run_gr_prep_case<true> ("g03_nused2_ks2_comb0",   2, 1, 2, 2,  false, false, 0);
    run_gr_prep_case<true> ("g04_nused4_ks0_smooth",  0, 1, 2, 4,  true,  true,  0);
    run_gr_prep_case<true> ("g05_nused8_ks3_rand",    3, 2, 3, 8,  true,  false, 0);
    run_gr_prep_case<false>("g06_nused16_ks0_max",    0, 0, 1, 16, true,  true,  0);
    run_gr_prep_case<true> ("g07_nused8_all_zero",    0, 0, 1, 8,  true,  false, 1);
    run_gr_prep_case<true> ("g08_nused8_non_assoc",   0, 1, 2, 8,  true,  false, 2);
    run_gr_prep_case<false>("g09_nused4_non_assoc",   2, 0, 1, 4,  false, true,  2);
    run_gr_prep_case<true> ("g10_nused3_odd_ks1",     1, 1, 2, 3,  true,  false, 0);
    run_gr_prep_case<true> ("g11_nused7_odd_nonassoc",0, 0, 1, 7,  true,  false, 2);
    // Also exercise non-MoE template branches: <DO_MOE=false, WRITE_PREV=true/false>
    {
        std::vector<float> r_io(4u * 2048u), blk(2048u), prev_inj(4u, 0.7f), wn(4u * 2048u, 1.0f);
        for (auto& v : r_io) v = gp_rf();
        for (auto& v : blk) v = gp_rf();
        std::vector<float> gr_xn(4u * 2048u, 0.0f);
        std::vector<uint32_t> seg_u32(32u * 512u, 0u), seg_su(32u, 0u);
        std::vector<float> seg_sc(32u, 0.0f);
        // g12: WRITE_PREV=true, WRITE_R_INPLACE=true
        std::vector<float> r_orig = r_io;
        execute_cta(dim3(2, 0, 0), dim3(4, 1, 1), [&]() {
            imma_gr_prep_norm_quant_kernel<false, true, true>(
                r_io.data(), blk.data(), nullptr, nullptr, nullptr, nullptr, prev_inj.data(),
                wn.data(), nullptr, gr_xn.data(), nullptr,
                seg_u32.data(), seg_sc.data(), seg_su.data(), 0, 1e-6f);
        });
        const float gw = 2.0f * herd::musa_math::sigmoidf_fast(prev_inj[2] * 0.25f);
        for (int i = 0; i < 2048; ++i) {
            const float want = fmaf(blk[i], gw, r_orig[2u * 2048u + size_t(i)]);
            require(eq_f32_bits(r_io[2u * 2048u + size_t(i)], want), "GR_PREP_WRITE_PREV_MISMATCH");
        }
        // g13: DO_MOE=false, WRITE_PREV=false, WRITE_R_INPLACE=false (r_io must stay untouched)
        std::vector<float> r_snap = r_io;
        execute_cta(dim3(1, 0, 0), dim3(4, 1, 1), [&]() {
            imma_gr_prep_norm_quant_kernel<false, false, false>(
                r_io.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                wn.data(), nullptr, gr_xn.data(), nullptr,
                seg_u32.data(), seg_sc.data(), seg_su.data(), 0, 1e-6f);
        });
        for (size_t i = 0; i < r_io.size(); ++i) {
            require(eq_f32_bits(r_io[i], r_snap[i]), "GR_PREP_PASSTHROUGH_DIRTIED_RIO");
        }
    }
    std::printf("GR_PREP_ALL_OK count=13\n");
    return 0;
}
'''


def run_gu_live(u4_src: str, tag: str = "live") -> subprocess.CompletedProcess:
    cpp = FIBER_ENGINE_PRELUDE + _instrument_gu_subr2(u4_src) + GU_HARNESS_MAIN
    exe = compile_cached_cpp(cpp, f"x9a_gu_{tag}")
    return subprocess.run([str(exe)], text=True, capture_output=True, timeout=60)


def run_down_live(u4_src: str, tag: str = "live") -> subprocess.CompletedProcess:
    cpp = FIBER_ENGINE_PRELUDE + _instrument_down_subr2(u4_src) + DOWN_HARNESS_MAIN
    exe = compile_cached_cpp(cpp, f"x9a_down_{tag}")
    return subprocess.run([str(exe)], text=True, capture_output=True, timeout=60)


def run_ph128_live(u4_src: str, tag: str = "live") -> subprocess.CompletedProcess:
    cpp = FIBER_ENGINE_PRELUDE + _instrument_ph128(u4_src) + PH128_HARNESS_MAIN
    exe = compile_cached_cpp(cpp, f"x9a_ph128_{tag}")
    return subprocess.run([str(exe)], text=True, capture_output=True, timeout=60)


def run_gr_prep_live(repack_src: str, tag: str = "live") -> subprocess.CompletedProcess:
    cpp = FIBER_ENGINE_PRELUDE + _instrument_gr_prep(repack_src) + GR_PREP_HARNESS_MAIN
    exe = compile_cached_cpp(cpp, f"x9a_gr_prep_{tag}")
    return subprocess.run([str(exe)], text=True, capture_output=True, timeout=60)


# =============================================================================
# Section 8: Reference Compliant Baseline Synthesis (ONLY for R5 Mutant Control
#            if live source is still pre-GREEN during parallel RED authoring)
# =============================================================================

def _make_mutant_control_sources(u4_src: str, repack_src: str) -> Tuple[str, str]:
    """Use live sources directly if already Wave X9-A compliant; otherwise synthesize
    in-memory compliant controls solely for R5 mutant kill self-verification.
    R1..R4 ALWAYS test raw live workspace files without modification!"""
    u4 = u4_src
    rp = repack_src

    if audit_r1_gu_subr2(u4):
        # Apply in-memory compliant X9-A R1 patch to gu_subr2
        old_pre = (
            "            const uint32_t* x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;\n"
            "            sm.sx[tid] = x0[tid];\n"
            "            q0_hi = x0[256 + tid];\n"
            "            if (has1) {\n"
            "                const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;\n"
            "                sm.sx[256 + tid] = x1[tid];\n"
            "                q1_hi = x1[256 + tid];\n"
            "            }"
        )
        new_pre = (
            "            const uint32_t* x0 = x_cur + size_t(t_sub & 0xFFu) * 512u;\n"
            "            sm.sx[tid] = x0[tid];\n"
            "            if constexpr (!SPLIT_PROJ) { q0_hi = x0[256 + tid]; }\n"
            "            if (has1) {\n"
            "                const uint32_t* x1 = x_cur + size_t((t_sub >> 8) & 0xFFu) * 512u;\n"
            "                sm.sx[256 + tid] = x1[tid];\n"
            "                if constexpr (!SPLIT_PROJ) { q1_hi = x1[256 + tid]; }\n"
            "            }"
        )
        old_swap = (
            "            if (pass == 0) {\n"
            "                __syncthreads();\n"
            "                sm.sx[tid] = q0_hi;\n"
            "                if (has1) sm.sx[256 + tid] = q1_hi;\n"
            "                __syncthreads();\n"
            "            }"
        )
        new_swap = (
            "            if (pass == 0) {\n"
            "                __syncthreads();\n"
            "                if constexpr (SPLIT_PROJ) {\n"
            "                    const volatile auto& sel = s_ti_u.selected;\n"
            "                    const uint32_t t_hi = uint32_t((sel.tok_pack >> (off * 8)) & 0xFFFFu);\n"
            "                    const uint32_t* x0 = sel.x_u32 + size_t(t_hi & 0xFFu) * 512u;\n"
            "                    sm.sx[tid] = x0[256 + tid];\n"
            "                    if (has1) {\n"
            "                        const uint32_t* x1 = sel.x_u32 + size_t((t_hi >> 8) & 0xFFu) * 512u;\n"
            "                        sm.sx[256 + tid] = x1[256 + tid];\n"
            "                    }\n"
            "                } else {\n"
            "                    sm.sx[tid] = q0_hi;\n"
            "                    if (has1) sm.sx[256 + tid] = q1_hi;\n"
            "                }\n"
            "                __syncthreads();\n"
            "            }"
        )
        if old_pre in u4 and old_swap in u4:
            u4 = u4.replace(old_pre, new_pre, 1).replace(old_swap, new_swap, 1)

    if audit_r2_down_subr2(u4):
        k_dn = extract_definition(u4, K_DOWN_SUBR2)
        if k_dn:
            k_dn2 = k_dn.replace(
                "        step_w(w.y, 8);\n        step_w(w.z, 16);",
                '        step_w(w.y, 8);\n        asm volatile("" ::: "memory");\n        step_w(w.z, 16);',
                1,
            )
            old_t1 = (
                "                    __syncthreads();\n"
                "                    if (has1) {\n"
                "                        if ((tid & 1) == 1) s_red.u[tid >> 1] += a0_1;\n"
                "                        __syncthreads();\n"
                "                        if ((tid & 3) == 0) a0_1 = s_red.u[tid >> 1] + s_red.u[(tid >> 1) + 1];\n"
                "                    }\n"
                "                    if ((tid & 3) == 0) a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);"
            )
            new_t1 = (
                "                    __syncthreads();\n"
                "                    if ((tid & 3) == 0) a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);\n"
                "                    if (has1) {\n"
                "                        if ((tid & 1) == 1) s_red.u[tid >> 1] += a0_1;\n"
                "                        __syncthreads();\n"
                "                        if ((tid & 3) == 0) a0_1 = s_red.u[tid >> 1] + s_red.u[(tid >> 1) + 1];\n"
                "                    }"
            )
            k_dn2 = k_dn2.replace(old_t1, new_t1, 1)
            u4 = u4.replace(k_dn, k_dn2, 1)

    if audit_r3_perhead128(u4):
        k_ph = extract_definition(u4, K_PH128)
        if k_ph:
            k_ph2 = re.sub(r'#if defined\(__MUSA_ARCH__\)\s*asm volatile\("" : "\+R"\(p\) :: "memory"\);\s*#endif\s*', "", k_ph)
            k_ph2 = re.sub(
                r'#if defined\(__MUSA_ARCH__\)\s*asm volatile\("" : "\+R"\(e_b8\), "\+R"\(e_nout\), "\+R"\(e_rows\) :: "memory"\);\s*#endif\s*',
                "",
                k_ph2,
            )
            k_ph2 = k_ph2.replace(
                "        dp_u4_w(wv.x, 0);\n        dp_u4_w(wv.y, 8);\n        asm volatile(\"\" ::: \"memory\");\n        dp_u4_w(wv.z, 16);\n        dp_u4_w(wv.w, 24);",
                "        dp_u4_w(wv.x, 0);\n        asm volatile(\"\" ::: \"memory\");\n        dp_u4_w(wv.y, 8);\n        asm volatile(\"\" ::: \"memory\");\n        dp_u4_w(wv.z, 16);\n        asm volatile(\"\" ::: \"memory\");\n        dp_u4_w(wv.w, 24);",
                1,
            )
            k_ph2 = k_ph2.replace(
                "    auto load_chunk = [&](int p) {",
                "    auto load_chunk = [&](int p) {\n        const int lc_rows = (p == 0) ? rows : s_ep[2];\n        const int lc_nin = (p == 0) ? n_in : s_ep[3];\n        const int lc_ku32 = lc_nin >> 2;\n        const int lc_k128 = lc_nin >> 7;",
                1,
            )
            k_ph2 = k_ph2.replace("1 < rows", "1 < lc_rows").replace("ri < rows", "ri < lc_rows").replace("ri + 2 < rows", "ri + 2 < lc_rows").replace("ri + 4 < rows", "ri + 4 < lc_rows")
            k_ph2 = k_ph2.replace("size_t(k_u32) + size_t(off)", "size_t(lc_ku32) + size_t(off)").replace("size_t(k128)", "size_t(lc_k128)")
            k_ph2 = k_ph2.replace(
                "    if (k4 == 0) {\n        const int rslot = kt * 8 + (lane32 >> 2);\n        sm.sr_f[r_base + 0][rslot] = facc0;\n        sm.sr_f[r_base + 1][rslot] = facc1;\n    }",
                "    {\n        const int etid = int(threadIdx.x);\n        const int ek4 = etid & 3;\n        if (ek4 == 0) {\n            const int el32 = etid & 31;\n            const int eksub = etid >> 5;\n            const int ekt = eksub & (k_p - 1);\n            const int erbase = (eksub / k_p) * 2;\n            const int rslot = ekt * 8 + (el32 >> 2);\n            sm.sr_f[erbase + 0][rslot] = facc0;\n            sm.sr_f[erbase + 1][rslot] = facc1;\n        }\n    }",
                1,
            )
            u4 = u4.replace(k_ph, k_ph2, 1)

    if audit_r4_gr_prep(rp):
        old_gp = (
            "        if (n_used > 0) {\n"
            "            const uint32_t first_u = uint32_t(first);\n"
            "            const float4* d4_cur = reinterpret_cast<const float4*>(d_exp + size_t(first_u) * 2048u);\n"
            "            float4 d0 = d4_cur[tid];\n"
            "            float4 d1 = d4_cur[256 + tid];\n"
            "#pragma unroll 1\n"
            "            for (int k = 0; k < n_used; ++k) {\n"
            "                const float wk = w_moe[first + size_t(k)];\n"
            "                float4 d0_nxt{}, d1_nxt{};\n"
            "                if (k + 1 < n_used) {\n"
            "                    const float4* d4_nxt = reinterpret_cast<const float4*>(d_exp + size_t(first_u + uint32_t(k + 1)) * 2048u);\n"
            "                    d0_nxt = d4_nxt[tid];\n"
            "                    d1_nxt = d4_nxt[256 + tid];\n"
            "                }\n"
            "                f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);\n"
            "                f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);\n"
            "                f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);\n"
            "                f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);\n"
            "                d0 = d0_nxt;\n"
            "                d1 = d1_nxt;\n"
            "            }\n"
            "        }"
        )
        new_gp = (
            "        if (n_used > 0) {\n"
            "            const float4* d4_cur = reinterpret_cast<const float4*>(d_exp + first * 2048u);\n"
            "            float4 d0 = d4_cur[tid];\n"
            "#pragma unroll 1\n"
            "            for (int k = 0; k < n_used; ++k) {\n"
            "                const float wk = w_moe[first + size_t(k)];\n"
            "                const float4 d1 = d4_cur[256 + tid];\n"
            "                f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);\n"
            "                f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);\n"
            "                if (k + 1 < n_used) {\n"
            "                    d4_cur += 512u;\n"
            "                    d0 = d4_cur[tid];\n"
            "                }\n"
            "                f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);\n"
            "                f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);\n"
            "            }\n"
            "        }"
        )
        if old_gp in rp:
            rp = rp.replace(old_gp, new_gp, 1)

    return u4, rp


# =============================================================================
# Section 9: Table-Driven Adversarial Mutants (R5: 15 Single-Fault Mutants)
# =============================================================================

@dataclass(frozen=True)
class MutantCase:
    name: str
    target: str  # "u4" or "repack"
    mutate: Callable[[str], str]
    check_kind: str  # "static_r1", "live_r1", "static_r2", "live_r2", "static_r3", "live_r3", "static_r4", "live_r4"
    expect_token: str


def _mut_gu_preload_hi(src: str) -> str:
    k = extract_definition(src, K_GU_SUBR2)
    assert k
    # Remove `if constexpr (!SPLIT_PROJ)` guard on q0_hi/q1_hi preload without eating outer braces
    k2 = re.sub(
        r"if\s+constexpr\s*\(\s*!\s*SPLIT_PROJ\s*\)\s*(?:\{\s*(q0_hi\s*=\s*x0\s*\[\s*256\s*\+\s*tid\s*\]\s*;)\s*\}|(q0_hi\s*=\s*x0\s*\[\s*256\s*\+\s*tid\s*\]\s*;))",
        lambda m: m.group(1) or m.group(2),
        k,
    )
    k2 = re.sub(
        r"if\s+constexpr\s*\(\s*!\s*SPLIT_PROJ\s*\)\s*(?:\{\s*(q1_hi\s*=\s*x1\s*\[\s*256\s*\+\s*tid\s*\]\s*;)\s*\}|(q1_hi\s*=\s*x1\s*\[\s*256\s*\+\s*tid\s*\]\s*;))",
        lambda m: m.group(1) or m.group(2),
        k2,
    )
    assert k2 != k, "M01 mutation did not match"
    return src.replace(k, k2, 1)


def _find_gu_outer_swap_span(k: str) -> Tuple[int, int]:
    mp = re.search(r"for\s*\(\s*int\s+pass\s*=\s*0\s*;\s*pass\s*<\s*2\s*;\s*\+\+pass\s*\)", k)
    assert mp
    po = k.find("{", mp.end())
    pc = find_matching_brace(k, po)
    pbody = k[po : pc + 1]
    ik = extract_brace_after(pbody, r"for\s*\(\s*int\s+k\s*=\s*0\s*;\s*k\s*<\s*kTiles\s*;\s*\+\+k\s*\)")
    assert ik
    tail_off = po + ik[2]
    sw = extract_brace_after(k[tail_off : pc + 1], r"if\s*\(\s*pass\s*==\s*0\s*\)")
    assert sw
    return tail_off + sw[1], tail_off + sw[2]


def _mut_gu_drop_has1_swap(src: str) -> str:
    k = extract_definition(src, K_GU_SUBR2)
    assert k
    s0, s1 = _find_gu_outer_swap_span(k)
    blk = k[s0:s1]
    # Remove `if (has1)` guard inside SPLIT_PROJ reload -> forces OOB read on odd shared n!
    blk2 = re.sub(r"if\s*\(\s*has1\s*\)\s*\{", "{", blk, count=1)
    if blk2 == blk:
        blk2 = re.sub(r"if\s*\(\s*has1\s*\)\s*(sm\.sx\s*\[\s*256\s*\+\s*tid\s*\])", r"\1", blk, count=1)
    assert blk2 != blk, "M02 mutation did not match"
    return src.replace(k, k[:s0] + blk2 + k[s1:], 1)


def _mut_gu_drop_swap_war(src: str) -> str:
    k = extract_definition(src, K_GU_SUBR2)
    assert k
    s0, s1 = _find_gu_outer_swap_span(k)
    blk = k[s0:s1]
    blk2 = blk.replace("__syncthreads();", "", 1)
    assert blk2 != blk, "M03 mutation did not match"
    return src.replace(k, k[:s0] + blk2 + k[s1:], 1)


def _mut_gu_drop_swap_raw(src: str) -> str:
    k = extract_definition(src, K_GU_SUBR2)
    assert k
    s0, s1 = _find_gu_outer_swap_span(k)
    blk = k[s0:s1]
    idx = blk.rfind("__syncthreads();")
    assert idx >= 0, "M18 mutation did not find trailing RAW __syncthreads()"
    blk2 = blk[:idx] + blk[idx + len("__syncthreads();") :]
    return src.replace(k, k[:s0] + blk2 + k[s1:], 1)


def _mut_down_drop_mid_asm(src: str) -> str:
    k = extract_definition(src, K_DOWN_SUBR2)
    assert k
    dp = extract_brace_after(k, r"auto\s+dp_u4_r2\s*=")
    assert dp
    dptxt, ds, de = dp
    dptxt2 = MID_MEM_ASM_RE.sub("", dptxt, count=1)
    assert dptxt2 != dptxt, "M04 mutation did not match"
    return src.replace(k, k[:ds] + dptxt2 + k[de:], 1)


def _mut_down_late_sh_reduce(src: str) -> str:
    k = extract_definition(src, K_DOWN_SUBR2)
    assert k
    t1 = extract_brace_after(k, r"if\s*\(\s*tile\s*==\s*1\s*\)")
    assert t1
    t1txt, s0, s1 = t1
    m_line = re.search(r"[ \t]*if\s*\(\s*\(\s*tid\s*&\s*3\s*\)\s*==\s*0\s*\)\s*a0_0\s*=\s*\(\s*sh\s*\[\s*tid\s*\][^;]*;\n?", t1txt)
    assert m_line, "M05 missing a0_0 sh line"
    line_s = m_line.group(0)
    rest = t1txt[: m_line.start()] + t1txt[m_line.end() :]
    # Put it at the end of tile==1 (after `if (has1) { ... }`)
    last_cb = rest.rfind("}")
    t1txt2 = rest[:last_cb] + line_s + rest[last_cb:]
    return src.replace(k, k[:s0] + t1txt2 + k[s1:], 1)


def _mut_down_drop_tile1_war(src: str) -> str:
    k = extract_definition(src, K_DOWN_SUBR2)
    assert k
    t1 = extract_brace_after(k, r"if\s*\(\s*tile\s*==\s*1\s*\)")
    assert t1
    t1txt, s0, s1 = t1
    t1txt2 = t1txt.replace("__syncthreads();", "", 1)
    assert t1txt2 != t1txt, "M06 mutation did not match"
    return src.replace(k, k[:s0] + t1txt2 + k[s1:], 1)


def _mut_ph128_inject_3op_plus_r(src: str) -> str:
    k = extract_definition(src, K_PH128)
    assert k
    anchor = "const int mr ="
    assert anchor in k
    k2 = k.replace(
        anchor,
        '#if defined(__MUSA_ARCH__)\n        asm volatile("" : "+R"(e_b8), "+R"(e_nout), "+R"(e_rows) :: "memory");\n#endif\n        ' + anchor,
        1,
    )
    return src.replace(k, k2, 1)


def _mut_ph128_inject_loop_plus_r_p(src: str) -> str:
    k = extract_definition(src, K_PH128)
    assert k
    m = re.search(r"for\s*\(\s*int\s+p\s*=\s*0\s*;\s*p\s*<\s*n_passes\s*;\s*\+\+p\s*\)\s*\{", k)
    assert m
    inj = '\n#if defined(__MUSA_ARCH__)\n        asm volatile("" : "+R"(p) :: "memory");\n#endif\n'
    k2 = k[: m.end()] + inj + k[m.end() :]
    return src.replace(k, k2, 1)


def _mut_ph128_drop_two_mid_asm(src: str) -> str:
    k = extract_definition(src, K_PH128)
    assert k
    k2 = MID_MEM_ASM_RE.sub("", k, count=2)
    assert k2 != k, "M09 mutation did not match"
    return src.replace(k, k2, 1)


def _mut_ph128_bad_epilogue_rslot(src: str) -> str:
    k = extract_definition(src, K_PH128)
    assert k
    m = re.search(r"const int rslot = ([^;]+);", k)
    assert m, "M10 missing rslot"
    k2 = k[: m.start()] + "const int rslot = (" + m.group(1) + ") ^ 1;" + k[m.end() :]
    return src.replace(k, k2, 1)


def _mut_gr_prep_6float4(src: str) -> str:
    k = extract_definition(src, K_GR_PREP)
    assert k
    m = re.search(r"if\s*\(\s*k\s*\+\s*1\s*<\s*n_used\s*\)\s*\{", k)
    assert m
    inj = "\n                float4 d0_nxt{}, d1_nxt{};\n                (void)d0_nxt; (void)d1_nxt;\n"
    k2 = k[: m.start()] + inj + k[m.start() :]
    return src.replace(k, k2, 1)


def _mut_gr_prep_drop_next_guard(src: str) -> str:
    k = extract_definition(src, K_GR_PREP)
    assert k
    k2 = re.sub(r"if\s*\(\s*k\s*\+\s*1\s*<\s*n_used\s*\)\s*\{", "{", k, count=1)
    assert k2 != k, "M12 mutation did not match"
    return src.replace(k, k2, 1)


def _mut_gr_prep_split_dual_accum(src: str) -> str:
    k = extract_definition(src, K_GR_PREP)
    assert k
    m = extract_brace_after(k, r"if\s*\(\s*n_used\s*>\s*0\s*\)")
    assert m
    _, s0, s1 = m
    # Replace strict serial k-loop with split even/odd accumulators (violates non-associative 0-ULP!)
    dual_loop = (
        "if (n_used > 0) {\n"
        "            float4 fe0 = {0,0,0,0}, fo0 = {0,0,0,0}, fe1 = {0,0,0,0}, fo1 = {0,0,0,0};\n"
        "            for (int k = 0; k < n_used; ++k) {\n"
        "                const float wk = w_moe[first + size_t(k)];\n"
        "                const float4* d4 = reinterpret_cast<const float4*>(d_exp + (first + size_t(k)) * 2048u);\n"
        "                const float4 d0 = d4[tid], d1 = d4[256 + tid];\n"
        "                if ((k & 1) == 0) {\n"
        "                    fe0.x = fmaf(wk, d0.x, fe0.x); fe0.y = fmaf(wk, d0.y, fe0.y);\n"
        "                    fe0.z = fmaf(wk, d0.z, fe0.z); fe0.w = fmaf(wk, d0.w, fe0.w);\n"
        "                    fe1.x = fmaf(wk, d1.x, fe1.x); fe1.y = fmaf(wk, d1.y, fe1.y);\n"
        "                    fe1.z = fmaf(wk, d1.z, fe1.z); fe1.w = fmaf(wk, d1.w, fe1.w);\n"
        "                } else {\n"
        "                    fo0.x = fmaf(wk, d0.x, fo0.x); fo0.y = fmaf(wk, d0.y, fo0.y);\n"
        "                    fo0.z = fmaf(wk, d0.z, fo0.z); fo0.w = fmaf(wk, d0.w, fo0.w);\n"
        "                    fo1.x = fmaf(wk, d1.x, fo1.x); fo1.y = fmaf(wk, d1.y, fo1.y);\n"
        "                    fo1.z = fmaf(wk, d1.z, fo1.z); fo1.w = fmaf(wk, d1.w, fo1.w);\n"
        "                }\n"
        "            }\n"
        "            f0.x += fe0.x + fo0.x; f0.y += fe0.y + fo0.y; f0.z += fe0.z + fo0.z; f0.w += fe0.w + fo0.w;\n"
        "            f1.x += fe1.x + fo1.x; f1.y += fe1.y + fo1.y; f1.z += fe1.z + fo1.z; f1.w += fe1.w + fo1.w;\n"
        "        }"
    )
    return src.replace(k, k[:s0] + dual_loop + k[s1:], 1)


def _mut_gr_prep_break_rbuf(src: str) -> str:
    k = extract_definition(src, K_GR_PREP)
    assert k
    k2 = RBUF_UNION_RE.sub("__shared__ float wmax[8]; __shared__ uint32_t wsum[8];", k, count=1)
    assert k2 != k, "M14 mutation did not match"
    return src.replace(k, k2, 1)


def _mut_ph128_host_plus_r_leak(src: str) -> str:
    k = extract_definition(src, K_PH128)
    assert k
    m = re.search(r"for\s*\(\s*int\s+p\s*=\s*0\s*;\s*p\s*<\s*n_passes\s*;\s*\+\+p\s*\)\s*\{", k)
    assert m
    k2 = k[: m.end()] + '\n        asm volatile("" : "+R"(p) :: "memory");\n' + k[m.end() :]
    return src.replace(k, k2, 1)


def _mut_ph128_load_chunk0_sep_race(src: str) -> str:
    k = extract_definition(src, K_PH128)
    assert k
    # Remove `(p == 0) ? rows :` guard or replace `cur_rows = rows` in load_chunk_0 -> reads s_ep[2] before __syncthreads()!
    k2 = re.sub(r"\(\s*p\s*==\s*0\s*\)\s*\?\s*rows\s*:\s*(?:int\s*\(\s*)?s_ep\s*\[\s*2\s*\](?:\s*\))?", "s_ep[2]", k, count=1)
    if k2 == k:
        k2 = re.sub(r"(auto\s+load_chunk_0\s*=\s*\[&\]\s*\(\s*\)\s*\{\s*const\s+int\s+cur_rows\s*=\s*)rows(\s*;)", r"\1s_ep[2]\2", k, count=1)
    assert k2 != k, "M16 mutation did not match"
    return src.replace(k, k2, 1)


def _mut_gr_prep_wrong_stride_2048(src: str) -> str:
    k = extract_definition(src, K_GR_PREP)
    assert k
    # Classic float vs float4 stride confusion: d4_cur += 2048u instead of 512u -> PROT_NONE SIGSEGV!
    k2 = re.sub(r"d4_cur\s*\+=\s*512u?\s*;", "d4_cur += 2048u;", k, count=1)
    assert k2 != k, "M17 mutation did not match"
    return src.replace(k, k2, 1)


MUTANT_TABLE: Tuple[MutantCase, ...] = (
    MutantCase("M01_GU_PRELOAD_HI_BEFORE_PASS0",  "u4",     _mut_gu_preload_hi,             "live_r1",   "GU_SPLIT_EARLY_HI_X_LOAD"),
    MutantCase("M02_GU_DEFERRED_HI_DROP_HAS1",    "u4",     _mut_gu_drop_has1_swap,         "live_r1",   "X_U32_OOB_READ"),
    MutantCase("M03_GU_SWAP_DROP_WAR_SYNC",       "u4",     _mut_gu_drop_swap_war,          "live_r1",   "GU_SPLIT_EARLY_HI_X_LOAD"),
    MutantCase("M04_DOWN_DROP_MID_ASM",           "u4",     _mut_down_drop_mid_asm,         "static_r2", "R2_DOWN_MID_ASM_MISSING"),
    MutantCase("M05_DOWN_TILE1_LATE_SH_REDUCE",   "u4",     _mut_down_late_sh_reduce,       "static_r2", "R2_DOWN_TILE1_SH_RETIRE_ORDER"),
    MutantCase("M06_DOWN_TILE1_DROP_WAR_SYNC",    "u4",     _mut_down_drop_tile1_war,       "live_r2",   "SMEM_RAW_RACE"),
    MutantCase("M07_PH128_INJECT_3OP_PLUS_R",     "u4",     _mut_ph128_inject_3op_plus_r,   "static_r3", "R3_PH128_MULTI_OP_PLUS_R_FORBIDDEN"),
    MutantCase("M08_PH128_INJECT_LOOP_PLUS_R_P",  "u4",     _mut_ph128_inject_loop_plus_r_p,"static_r3", "R3_PH128_LOOP_PLUS_R_P_FORBIDDEN"),
    MutantCase("M09_PH128_DROP_TWO_MID_ASM",      "u4",     _mut_ph128_drop_two_mid_asm,    "static_r3", "R3_PH128_MID_ASM_LT3"),
    MutantCase("M10_PH128_BAD_EPILOGUE_RSLOT",    "u4",     _mut_ph128_bad_epilogue_rslot,  "live_r3",   "PH128_0ULP_MISMATCH"),
    MutantCase("M11_GR_PREP_6FLOAT4_D0NXT_D1NXT", "repack", _mut_gr_prep_6float4,           "static_r4", "R4_GR_PREP_DUAL_NXT_FORBIDDEN"),
    MutantCase("M12_GR_PREP_DROP_NEXT_GUARD",     "repack", _mut_gr_prep_drop_next_guard,   "live_r4",   "SIGSEGV"),
    MutantCase("M13_GR_PREP_SPLIT_DUAL_ACCUM",    "repack", _mut_gr_prep_split_dual_accum,  "live_r4",   "GR_PREP_XN_MISMATCH"),
    MutantCase("M14_GR_PREP_BREAK_RBUF_UNION",    "repack", _mut_gr_prep_break_rbuf,        "static_r4", "R4_GR_PREP_RBUF_UNION_MISSING"),
    MutantCase("M15_PH128_HOST_PLUS_R_LEAK",      "u4",     _mut_ph128_host_plus_r_leak,    "static_r3", "R3_PH128_HOST_PLUS_R_LEAK"),
    MutantCase("M16_PH128_LOAD_CHUNK0_SEP_RACE",  "u4",     _mut_ph128_load_chunk0_sep_race,"live_r3",   "SMEM_"),
    MutantCase("M17_GR_PREP_WRONG_STRIDE_2048",   "repack", _mut_gr_prep_wrong_stride_2048, "live_r4",   "SIGSEGV"),
    MutantCase("M18_GU_SWAP_DROP_RAW_SYNC",       "u4",     _mut_gu_drop_swap_raw,          "live_r1",   "SMEM_WAR_RACE"),
)


# =============================================================================
# Section 10: unittest Entry Points (R1..R5)
# =============================================================================

class TestWaveX9aVgpr48AndGrPrep(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.u4_src = U4_SRC_PATH.read_text(encoding="utf-8")
        cls.repack_src = REPACK_SRC_PATH.read_text(encoding="utf-8")

    def _assert_no_errs(self, errs: List[Tuple[str, str]], label: str) -> None:
        if errs:
            detail = "\n".join(f"  - [{code}] {msg}" for code, msg in errs)
            self.fail(f"{label} failed ({len(errs)} violation(s)):\n{detail}")

    def test_r1_gu_subr2_deferred_hi_and_live_256t_0ulp(self) -> None:
        """Subset (R1,): GU subr2 static dual-view + 256T deferred-hi epoch + PROT_NONE + 0-ULP."""
        self._assert_no_errs(audit_r1_gu_subr2(self.u4_src), "R1 static audit")
        res = run_gu_live(self.u4_src, "live")
        self.assertEqual(
            res.returncode, 0,
            f"R1 live 256T failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )
        self.assertIn("GU_SUBR2_ALL_OK count=13", res.stdout)

    def test_r2_down_subr2_early_sh_retire_mid_asm_and_live_256t(self) -> None:
        """Subset (R2,): DOWN subr2 mid-asm + tile==1 early sh retire + barrier budget + 0-ULP."""
        self._assert_no_errs(audit_r2_down_subr2(self.u4_src), "R2 static audit")
        res = run_down_live(self.u4_src, "live")
        self.assertEqual(
            res.returncode, 0,
            f"R2 live 256T failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )
        self.assertIn("DOWN_SUBR2_ALL_OK count=12", res.stdout)

    def test_r3_perhead128_3asm_no_multi_plus_r_and_live_256t(self) -> None:
        """Subset (R3,): PerHead128 3x mid-asm, 0 multi-op +R, 0 +R(p), s_ep reuse, PROT_NONE, 0-ULP."""
        self._assert_no_errs(audit_r3_perhead128(self.u4_src), "R3 static audit")
        res = run_ph128_live(self.u4_src, "live")
        self.assertEqual(
            res.returncode, 0,
            f"R3 live 256T failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )
        self.assertIn("PH128_ALL_OK count=9", res.stdout)

    def test_r4_gr_prep_staggered_halfstep_prot_none_and_non_assoc_0ulp(self) -> None:
        """Subset (R4,): GR prep staggered half-step prefetch, PROT_NONE tail, non-assoc 0-ULP, rbuf."""
        self._assert_no_errs(audit_r4_gr_prep(self.repack_src), "R4 static audit")
        res = run_gr_prep_live(self.repack_src, "live")
        self.assertEqual(
            res.returncode, 0,
            f"R4 live 256T failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
        )
        self.assertIn("GR_PREP_ALL_OK count=13", res.stdout)

    def test_r5_adversarial_single_fault_mutants(self) -> None:
        """Subset (R1, R2, R3, R4, R5): Kill 18/18 single-fault surgical mutants."""
        ctrl_u4, ctrl_rp = _make_mutant_control_sources(self.u4_src, self.repack_src)
        # Sanity-check control baseline passes all static audits first
        self._assert_no_errs(audit_r1_gu_subr2(ctrl_u4), "R5 control R1")
        self._assert_no_errs(audit_r2_down_subr2(ctrl_u4), "R5 control R2")
        self._assert_no_errs(audit_r3_perhead128(ctrl_u4), "R5 control R3")
        self._assert_no_errs(audit_r4_gr_prep(ctrl_rp), "R5 control R4")

        survived: List[str] = []
        wrong_reason: List[str] = []

        for mc in MUTANT_TABLE:
            base = ctrl_u4 if mc.target == "u4" else ctrl_rp
            mutated = mc.mutate(base)
            if mc.check_kind == "static_r1":
                codes = [c for c, _ in audit_r1_gu_subr2(mutated)]
                if not codes:
                    survived.append(mc.name)
                elif mc.expect_token not in codes:
                    wrong_reason.append(f"{mc.name}: expected {mc.expect_token}, got {codes}")
            elif mc.check_kind == "static_r2":
                codes = [c for c, _ in audit_r2_down_subr2(mutated)]
                if not codes:
                    survived.append(mc.name)
                elif mc.expect_token not in codes:
                    wrong_reason.append(f"{mc.name}: expected {mc.expect_token}, got {codes}")
            elif mc.check_kind == "static_r3":
                codes = [c for c, _ in audit_r3_perhead128(mutated)]
                if not codes:
                    survived.append(mc.name)
                elif mc.expect_token not in codes:
                    wrong_reason.append(f"{mc.name}: expected {mc.expect_token}, got {codes}")
            elif mc.check_kind == "static_r4":
                codes = [c for c, _ in audit_r4_gr_prep(mutated)]
                if not codes:
                    survived.append(mc.name)
                elif mc.expect_token not in codes:
                    wrong_reason.append(f"{mc.name}: expected {mc.expect_token}, got {codes}")
            elif mc.check_kind == "live_r1":
                res = run_gu_live(mutated, mc.name.lower())
                if res.returncode == 0:
                    survived.append(mc.name)
                elif mc.expect_token not in (res.stdout + res.stderr):
                    wrong_reason.append(f"{mc.name}: rc={res.returncode} missing {mc.expect_token} in {(res.stdout + res.stderr)[:300]}")
            elif mc.check_kind == "live_r2":
                res = run_down_live(mutated, mc.name.lower())
                if res.returncode == 0:
                    survived.append(mc.name)
                elif mc.expect_token not in (res.stdout + res.stderr):
                    wrong_reason.append(f"{mc.name}: rc={res.returncode} missing {mc.expect_token} in {(res.stdout + res.stderr)[:300]}")
            elif mc.check_kind == "live_r3":
                res = run_ph128_live(mutated, mc.name.lower())
                if res.returncode == 0:
                    survived.append(mc.name)
                elif mc.expect_token not in (res.stdout + res.stderr):
                    wrong_reason.append(f"{mc.name}: rc={res.returncode} missing {mc.expect_token} in {(res.stdout + res.stderr)[:300]}")
            elif mc.check_kind == "live_r4":
                res = run_gr_prep_live(mutated, mc.name.lower())
                if res.returncode == 0:
                    survived.append(mc.name)
                elif mc.expect_token == "SIGSEGV":
                    if res.returncode != -signal.SIGSEGV:
                        wrong_reason.append(f"{mc.name}: expected SIGSEGV (-11), got rc={res.returncode} err={res.stderr[:200]}")
                elif mc.expect_token not in (res.stdout + res.stderr):
                    wrong_reason.append(f"{mc.name}: rc={res.returncode} missing {mc.expect_token} in {(res.stdout + res.stderr)[:300]}")
            else:
                self.fail(f"Unknown mutant check_kind {mc.check_kind}")

        if survived or wrong_reason:
            self.fail(f"Mutant kill check failed: survived={survived}, wrong_reason={wrong_reason}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
