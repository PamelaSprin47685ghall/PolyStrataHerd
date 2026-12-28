#!/usr/bin/env python3
"""Wave X10-B1 Independent Adversarial TDD RED/GREEN Verification Suite.

Target: `PerGroup32` MoE `gu -> down` fusion in `features/grouped-moe/src/imma_u4_experts.hip`:
  - Fail-closed env gate `imma_musa_moe_per32_h_enabled()` (`HERD_MUSA_MOE_PER32_H`, default OFF)
  - 0-shfl helper `u4_reduce4_f32_smem128(float v, U4Red128Smem& red)`
  - Unified `Per-32` GU kernel `imma_u4_moe_decode_gu_sk2_dedup_per32_rN_256_kernel<R, HAS_SHARED, SPLIT_PROJ>`
    (R in {2, 4, 8}, +0 B SMEM via `sm.p32` union reuse, emits 32-elem `(h_u32[8], h_sc, h_bi)`)
  - Unified `Per-32` DOWN kernel `imma_u4_moe_decode_down_fw256_dedup_per32_rN_kernel<R, HAS_SHARED, SERIAL_TILE>`
    (R in {2, 4, 8}, zero `wd_sum` reads, 3x mid-block `asm`, on-the-fly `wsu_g << 7` + `(k4==0)?s_hbi:0`)
  - Dispatcher `imma_try_launch_moe_dedup_per32<R>` wired into `imma_launch_moe_dedup_rN` right after
    `imma_u4_route_top8_batch_kernel`, reusing 64 KiB `imma_moe_h_preq_scratch` (0 extra VRAM) and
    eliminating 40x/beat `imma_u4_quant_h512_batch_kernel` with zero legacy kernel signature changes.

Ordered Requirement List (N = 5):
  R1_PER32_STATIC_SMEM_ZERO_SHFL_AND_SWITCH
  R2_GU_PER32_256T_EXACT_QUANT_AND_GUARDED_SMEM
  R3_DOWN_PER32_256T_EXACT_DOT_AND_END2END
  R4_DISPATCH_AND_ENV_CCT_MATRIX
  R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS

Pure local CPU (g++ -std=c++20 256-fiber ucontext + Byte-Granular Guarded SMEM + PROT_NONE mmap guards).
Never modifies source files; never touches remote GPU.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
U4_SRC_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
FAST_MATH_HDR_DIR = REPO_ROOT / "features" / "musa-compat" / "include"

K_ENV_FN = "imma_musa_moe_per32_h_enabled"
K_RED_F32 = "u4_reduce4_f32_smem128"
K_GU_PER32 = "imma_u4_moe_decode_gu_sk2_dedup_per32_rN_256_kernel"
K_DOWN_PER32 = "imma_u4_moe_decode_down_fw256_dedup_per32_rN_kernel"
K_TRY_LAUNCH = "imma_try_launch_moe_dedup_per32"
K_DEDUP_LAUNCH = "imma_launch_moe_dedup_rN"

LEGACY_GU_SUBR2 = "imma_u4_moe_decode_gu_sk2_dedup_subr2_rN_256_kernel"
LEGACY_DOWN_SUBR2 = "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel"
LEGACY_QUANT_H512 = "imma_u4_quant_h512_batch_kernel"

ORDERED_REQS = (
    "R1_PER32_STATIC_SMEM_ZERO_SHFL_AND_SWITCH",
    "R2_GU_PER32_256T_EXACT_QUANT_AND_GUARDED_SMEM",
    "R3_DOWN_PER32_256T_EXACT_DOT_AND_END2END",
    "R4_DISPATCH_AND_ENV_CCT_MATRIX",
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

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x10b1_moe_per32_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)

SHFL_RE = re.compile(r"\b__shfl(?:_sync|_up_sync|_down_sync|_xor_sync|_up|_down|_xor)?\s*\(")
BALLOT_RE = re.compile(r"\b__(?:ballot|all|any)(?:_sync)?\s*\(")
ATOMIC_RE = re.compile(r"\batomic(?:Add|Sub|Max|Min|Exch|CAS|And|Or|Xor|Inc|Dec)\s*\(")
MUSA_INTRINSIC_RE = re.compile(r"\b__musa_[A-Za-z0-9_]+\b")
PLUS_R_RE = re.compile(r'"\+R"')
MID_MEM_ASM_RE = re.compile(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)')
RAW_EXP_RE = re.compile(r"(?<![A-Za-z0-9_:.])(?:__)?expf\s*\(")
RAW_RSQRT_RE = re.compile(r"(?<![A-Za-z0-9_:.])rsqrtf\s*\(")


# =============================================================================
# Section 1: Comment Stripping, Preprocessor View Slicing & AST Helpers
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
    s = strip_comments(expr).strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if macros.get(name) is not None else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)\b", repl_defined, s)

    def repl_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        val = macros.get(tok)
        return str(val if val is not None else 0)

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return True


def preprocess_view(src: str, macros: Dict[str, Optional[int]]) -> str:
    out: List[str] = []
    # Stack entries: [parent_active, branch_taken, cur_active]
    stack: List[List[bool]] = []
    for line in src.splitlines(keepends=True):
        st = line.lstrip()
        if st.startswith("#"):
            m_if = re.match(r"#\s*if\b(.*)$", st)
            m_ifdef = re.match(r"#\s*ifdef\s+([A-Za-z_]\w*)", st)
            m_ifndef = re.match(r"#\s*ifndef\s+([A-Za-z_]\w*)", st)
            m_elif = re.match(r"#\s*elif\b(.*)$", st)
            m_else = re.match(r"#\s*else\b", st)
            m_endif = re.match(r"#\s*endif\b", st)
            parent = stack[-1][2] if stack else True
            if m_ifdef:
                cond = macros.get(m_ifdef.group(1)) is not None
                stack.append([parent, parent and cond, parent and cond])
                out.append("\n")
                continue
            if m_ifndef:
                cond = macros.get(m_ifndef.group(1)) is None
                stack.append([parent, parent and cond, parent and cond])
                out.append("\n")
                continue
            if m_if:
                cond = _eval_pp_expr(m_if.group(1), macros)
                stack.append([parent, parent and cond, parent and cond])
                out.append("\n")
                continue
            if m_elif and stack:
                p, taken, _ = stack[-1]
                cond = (not taken) and _eval_pp_expr(m_elif.group(1), macros)
                stack[-1] = [p, taken or (p and cond), p and cond]
                out.append("\n")
                continue
            if m_else and stack:
                p, taken, _ = stack[-1]
                stack[-1] = [p, True, p and (not taken)]
                out.append("\n")
                continue
            if m_endif and stack:
                stack.pop()
                out.append("\n")
                continue
        active = stack[-1][2] if stack else True
        out.append(line if active else "\n")
    return "".join(out)


def find_matching_brace(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i = open_idx
    n = len(src)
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
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unmatched {open_ch!r} at index {open_idx}")


def extract_definition(src: str, name: str, required: bool = True) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        pos = m.start()
        # Reject call sites where token before name is `.` or `->` or `return` or `=` or `(`
        prefix_line_start = src.rfind("\n", 0, pos) + 1
        prefix_same_line = src[prefix_line_start:pos]
        if re.search(r"(?:->|\.|return\b|==|!=|\(|\+|-|\*|&|\||!|,|\?|:)\s*$", prefix_same_line):
            continue
        lp = m.end() - 1
        try:
            rp = find_matching_brace(src, lp, "(", ")")
        except ValueError:
            continue
        # Skip trailing qualifiers (noexcept, const, __attribute__, etc.) before `{` or `;`
        rest = src[rp + 1 :]
        m_end = re.match(r"\s*(?:const\b\s*)?(?:noexcept\b\s*)?(?:->\s*[^{;]+)?([{;])", rest)
        if not m_end or m_end.group(1) != "{":
            continue
        open_b = rp + 1 + m_end.start(1)
        close_b = find_matching_brace(src, open_b, "{", "}")
        # Walk backward to grab `template<...>` / `__global__` / `static inline` header
        hdr_start = prefix_line_start
        while hdr_start > 0:
            prev_end = hdr_start - 1
            prev_start = src.rfind("\n", 0, prev_end) + 1
            prev_line = src[prev_start:prev_end].strip()
            if not prev_line:
                break
            if (
                prev_line.startswith("template")
                or prev_line.startswith("__global__")
                or prev_line.startswith("__device__")
                or prev_line.startswith("__host__")
                or prev_line.startswith("static")
                or prev_line.startswith("inline")
                or prev_line.startswith("extern")
                or prev_line.startswith("__launch_bounds__")
                or prev_line.startswith("bool")
                or prev_line.startswith("void")
                or prev_line.startswith("float")
                or prev_line.startswith("unsigned")
                or prev_line.startswith("uint32_t")
                or prev_line.endswith(">")
            ):
                hdr_start = prev_start
                continue
            break
        return src[hdr_start : close_b + 1]
    if required:
        raise AssertionError(f"Definition not found: {name}")
    return None


def extract_param_list(func_def: str, name: str) -> List[Tuple[str, str]]:
    """Return [(full_type, param_name), ...] for function definition `name`."""
    m = re.search(rf"\b{re.escape(name)}\s*\(", func_def)
    if not m:
        raise AssertionError(f"Cannot locate parameter list for {name}")
    lp = m.end() - 1
    rp = find_matching_brace(func_def, lp, "(", ")")
    raw = func_def[lp + 1 : rp].strip()
    if not raw or raw == "void":
        return []
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in raw:
        if ch in "(<[{":
            depth += 1
        elif ch in ")>]}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    out: List[Tuple[str, str]] = []
    for p in parts:
        p_no_def = p.split("=", 1)[0].strip()
        pm = re.search(r"([A-Za-z_]\w*)\s*$", p_no_def)
        if not pm:
            raise AssertionError(f"Cannot parse param name from {p!r}")
        pname = pm.group(1)
        ptype = p_no_def[: pm.start(1)].strip()
        out.append((ptype, pname))
    return out


def find_local_stack_arrays(k_src: str) -> List[str]:
    """Detect non-__shared__, non-constexpr local stack arrays (LMEM spill risk on mp_21)."""
    b0 = k_src.find("{")
    if b0 < 0:
        return []
    body = k_src[b0 + 1 : -1]
    # Remove __shared__ union/struct/array declarations
    cleaned = body
    out_chunks: List[str] = []
    pos = 0
    while True:
        m = re.search(r"(?:alignas\s*\([^)]*\)\s*)?\b__shared__\b", cleaned[pos:])
        if not m:
            out_chunks.append(cleaned[pos:])
            break
        out_chunks.append(cleaned[pos : pos + m.start()])
        rest = cleaned[pos + m.end() :]
        sm = re.search(r"[{;]", rest)
        if not sm:
            break
        if sm.group(0) == ";":
            pos = pos + m.end() + sm.end()
        else:
            cb = find_matching_brace(cleaned, pos + m.end() + sm.start())
            semi = cleaned.find(";", cb)
            pos = (semi + 1) if semi >= 0 else (cb + 1)
    body_no_smem = "".join(out_chunks)
    hits: List[str] = []
    arr_re = re.compile(
        r"\b(?:const\s+)?(?:float|double|int|int32_t|int64_t|uint32_t|uint64_t|uint16_t|uint8_t|unsigned\s+int|uint4|float4)\s+"
        r"([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*(?:=|;|\{)"
    )
    for m in arr_re.finditer(body_no_smem):
        line_s = body_no_smem.rfind("\n", 0, m.start()) + 1
        line_prefix = body_no_smem[line_s : m.start()]
        if "constexpr" in line_prefix or "static" in line_prefix:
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


def measure_kernel_smem_gpp(kdef_musa: str, tag: str) -> Tuple[Dict[int, int], Dict[int, Dict[str, int]]]:
    """Compile and execute exact `sizeof` probe for every `__shared__` symbol at R in {2, 4, 8}."""
    b0 = kdef_musa.find("{")
    body = kdef_musa[b0 + 1 : -1]
    # Collect leading constexpr declarations (kSubR, kSxWords, kMaxSlots, kTiWords, etc.)
    constexpr_lines: List[str] = []
    for cm in re.finditer(r"\bconstexpr\s+[^;]+;", body):
        stmt = cm.group(0).strip()
        # Exclude `if constexpr` fragments or declarations depending on runtime vars/SPLIT_PROJ/SERIAL_TILE
        if "SPLIT_PROJ" in stmt or "SERIAL_TILE" in stmt or "HAS_SHARED" in stmt:
            continue
        constexpr_lines.append(stmt)

    decls: List[str] = []
    var_names: List[str] = []
    pos = 0
    while True:
        m = re.search(r"(?:alignas\s*\([^)]*\)\s*)?\b__shared__\b", body[pos:])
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
        nm = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\])*\s*;$", d)
        if not nm:
            raise AssertionError(f"Cannot parse __shared__ var name from: {d}")
        decls.append(d)
        var_names.append(nm.group(1))
        pos = end

    if not decls:
        raise AssertionError(f"No __shared__ declarations found in {tag}")

    # Include any static_assert(sizeof(...)) directly following __shared__ declarations
    sa_lines = [m.group(0).strip() for m in re.finditer(r"static_assert\s*\([^;]*\bsizeof\b[^;]*\)\s*;", body)]

    sum_expr = " + ".join(f"sizeof({v})" for v in var_names)
    per_var_prints = "\n".join(f'    std::printf(" %s=%zu", "{v}", sizeof({v}));' for v in var_names)
    cpp = (
        "#include <cstdint>\n#include <cstddef>\n#include <cstdio>\n"
        "union U4Red128Smem { float f[128]; uint32_t u[128]; uint16_t u16[256]; };\n"
        "template <int R> void probe() {\n"
        + "\n".join("    " + c for c in constexpr_lines)
        + "\n"
        + "\n".join("    " + d for d in decls)
        + "\n"
        + "\n".join("    " + s for s in sa_lines)
        + f'\n    std::printf("%d %zu", R, size_t({sum_expr}));\n'
        + per_var_prints
        + '\n    std::printf("\\n");\n}\n'
        "int main() { probe<2>(); probe<4>(); probe<8>(); return 0; }\n"
    )
    exe = compile_cached_cpp(cpp, f"{tag}_smem_probe")
    res = subprocess.run([str(exe)], text=True, capture_output=True, check=True)
    totals: Dict[int, int] = {}
    details: Dict[int, Dict[str, int]] = {}
    for line in res.stdout.strip().splitlines():
        toks = line.split()
        r = int(toks[0])
        totals[r] = int(toks[1])
        dmap: Dict[str, int] = {}
        for kv in toks[2:]:
            k_s, v_s = kv.split("=")
            dmap[k_s] = int(v_s)
        details[r] = dmap
    return totals, details


# =============================================================================
# Section 2: R1 Static Tri-View Auditor & SMEM Probe
# =============================================================================

def audit_r1_per32_static(u4_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    dev_src = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    host_src = strip_comments(preprocess_view(u4_src, MUSA_HOST_MACROS))
    non_musa_src = strip_comments(preprocess_view(u4_src, NON_MUSA_MACROS))

    # 1. Fail-closed env switch
    env_fn = extract_definition(dev_src, K_ENV_FN, required=False)
    if env_fn is None:
        errs.append(("R1_ENV_FN_MISSING", f"{K_ENV_FN}() missing"))
    else:
        if "HERD_MUSA_MOE_PER32_H" not in env_fn:
            errs.append(("R1_ENV_NAME_MISSING", f"{K_ENV_FN} must read HERD_MUSA_MOE_PER32_H"))
        if "abort()" not in env_fn:
            errs.append(("R1_ENV_NOT_FAIL_CLOSED", f"{K_ENV_FN} must abort() on invalid env values"))

    # 2. Helper u4_reduce4_f32_smem128
    red_f32 = extract_definition(dev_src, K_RED_F32, required=False)
    if red_f32 is None:
        errs.append(("R1_RED_F32_MISSING", f"{K_RED_F32}() missing"))
    else:
        if SHFL_RE.search(red_f32) or BALLOT_RE.search(red_f32) or ATOMIC_RE.search(red_f32):
            errs.append(("R1_RED_F32_FORBIDDEN_PRIM", f"{K_RED_F32} contains shfl/ballot/atomic"))
        if len(re.findall(r"\b__syncthreads\s*\(\s*\)", red_f32)) < 2:
            errs.append(("R1_RED_F32_SYNC_LT2", f"{K_RED_F32} must have >= 2 convergent __syncthreads()"))

    # 3. Legacy kernel signatures untouched
    for leg_name, must_sub in (
        (LEGACY_GU_SUBR2, "static_assert(R == 4 || R == 8)"),
        (LEGACY_DOWN_SUBR2, "static_assert(R == 4 || R == 8)"),
        (LEGACY_QUANT_H512, "__launch_bounds__(128, 8)"),
    ):
        ldef = extract_definition(dev_src, leg_name, required=False)
        if ldef is None:
            errs.append(("R1_LEGACY_MISSING", f"Legacy kernel {leg_name} missing"))
        elif must_sub not in ldef:
            errs.append(("R1_LEGACY_MUTATED", f"Legacy kernel {leg_name} lost anchor `{must_sub}`"))

    # 4. Per-32 GU & DOWN kernels
    k_gu = extract_definition(dev_src, K_GU_PER32, required=False)
    k_dn = extract_definition(dev_src, K_DOWN_PER32, required=False)
    if k_gu is None:
        errs.append(("R1_GU_PER32_MISSING", f"{K_GU_PER32} missing in MUSA device view"))
    if k_dn is None:
        errs.append(("R1_DOWN_PER32_MISSING", f"{K_DOWN_PER32} missing in MUSA device view"))

    if k_gu is not None:
        if "__launch_bounds__(256, 4)" not in k_gu:
            errs.append(("R1_GU_LAUNCH_BOUNDS", "gu_per32 missing __launch_bounds__(256, 4)"))
        if SHFL_RE.search(k_gu):
            errs.append(("R1_GU_SHFL_FORBIDDEN", "gu_per32 uses forbidden __shfl*"))
        if BALLOT_RE.search(k_gu):
            errs.append(("R1_GU_BALLOT_FORBIDDEN", "gu_per32 uses forbidden __ballot/__all/__any"))
        if ATOMIC_RE.search(k_gu):
            errs.append(("R1_GU_ATOMIC_FORBIDDEN", "gu_per32 uses forbidden atomic*"))
        if RAW_EXP_RE.search(k_gu) or RAW_RSQRT_RE.search(k_gu):
            errs.append(("R1_GU_RAW_MATH_FORBIDDEN", "gu_per32 must not call raw expf/rsqrtf"))
        if "herd::musa_math::sigmoidf_fast" not in k_gu:
            errs.append(("R1_GU_SFU_MISSING", "gu_per32 must use herd::musa_math::sigmoidf_fast"))
        larr = find_local_stack_arrays(k_gu)
        if larr:
            errs.append(("R1_GU_LOCAL_ARRAY_LMEM", f"gu_per32 local stack arrays risk LMEM: {larr}"))
        for vtag, vsrc in (("musa_host", host_src), ("non_musa", non_musa_src)):
            kv = extract_definition(vsrc, K_GU_PER32, required=False)
            if kv is not None:
                if MUSA_INTRINSIC_RE.search(kv):
                    errs.append(("R1_GU_HOST_MUSA_LEAK", f"gu_per32 {vtag} view leaks __musa_*"))
                if PLUS_R_RE.search(kv):
                    errs.append(("R1_GU_HOST_PLUS_R_LEAK", f"gu_per32 {vtag} view leaks +R inline asm"))
        try:
            gu_tot, gu_det = measure_kernel_smem_gpp(k_gu, "gu_per32")
            for r in (2, 4, 8):
                if gu_det[r].get("sm") != 2048:
                    errs.append(("R1_GU_SM_UNION_GREW", f"gu_per32 R={r} sizeof(sm)={gu_det[r].get('sm')} != 2048"))
                if gu_tot[r] > 2400:
                    errs.append(("R1_GU_SMEM_OVER_2400", f"gu_per32 R={r} SMEM={gu_tot[r]} > 2400 B"))
        except Exception as exc:
            errs.append(("R1_GU_SMEM_PROBE_FAIL", f"gu_per32 sizeof/static_assert failed: {exc}"))

    if k_dn is not None:
        if "__launch_bounds__(256, 4)" not in k_dn:
            errs.append(("R1_DOWN_LAUNCH_BOUNDS", "down_per32 missing __launch_bounds__(256, 4)"))
        if SHFL_RE.search(k_dn):
            errs.append(("R1_DOWN_SHFL_FORBIDDEN", "down_per32 uses forbidden __shfl*"))
        if BALLOT_RE.search(k_dn):
            errs.append(("R1_DOWN_BALLOT_FORBIDDEN", "down_per32 uses forbidden __ballot/__all/__any"))
        if ATOMIC_RE.search(k_dn):
            errs.append(("R1_DOWN_ATOMIC_FORBIDDEN", "down_per32 uses forbidden atomic*"))
        if RAW_EXP_RE.search(k_dn) or RAW_RSQRT_RE.search(k_dn):
            errs.append(("R1_DOWN_RAW_MATH_FORBIDDEN", "down_per32 must not call raw expf/rsqrtf"))
        if re.search(r"\bwd_sum\s*\[", k_dn) or re.search(r"\bd_wsums_off\b", k_dn.split("{", 1)[-1]):
            errs.append(("R1_DOWN_READS_WD_SUM", "down_per32 must NOT read wd_sum (uses on-the-fly wsu_g << 7)"))
        if "0x01010101u" not in k_dn:
            errs.append(("R1_DOWN_NO_ONTHEFLY_WSU", "down_per32 must compute wsu_g via __dp4a(..., 0x01010101u, ...)"))
        if len(MID_MEM_ASM_RE.findall(k_dn)) < 3:
            errs.append(("R1_DOWN_MID_ASM_LT3", "down_per32 must have >= 3 mid-block `asm volatile(\"\" ::: \"memory\")` fences"))
        larr = find_local_stack_arrays(k_dn)
        if larr:
            errs.append(("R1_DOWN_LOCAL_ARRAY_LMEM", f"down_per32 local stack arrays risk LMEM: {larr}"))
        for vtag, vsrc in (("musa_host", host_src), ("non_musa", non_musa_src)):
            kv = extract_definition(vsrc, K_DOWN_PER32, required=False)
            if kv is not None:
                if MUSA_INTRINSIC_RE.search(kv):
                    errs.append(("R1_DOWN_HOST_MUSA_LEAK", f"down_per32 {vtag} view leaks __musa_*"))
                if PLUS_R_RE.search(kv):
                    errs.append(("R1_DOWN_HOST_PLUS_R_LEAK", f"down_per32 {vtag} view leaks +R inline asm"))
        try:
            dn_tot, _ = measure_kernel_smem_gpp(k_dn, "down_per32")
            for r in (2, 4, 8):
                if dn_tot[r] > 2200:
                    errs.append(("R1_DOWN_SMEM_OVER_2200", f"down_per32 R={r} SMEM={dn_tot[r]} > 2200 B"))
        except Exception as exc:
            errs.append(("R1_DOWN_SMEM_PROBE_FAIL", f"down_per32 sizeof/static_assert failed: {exc}"))

    # 5. Dispatcher wiring & 64 KiB scratch reuse
    try_fn = extract_definition(dev_src, K_TRY_LAUNCH, required=False)
    if try_fn is None:
        errs.append(("R1_TRY_LAUNCH_MISSING", f"{K_TRY_LAUNCH}() missing"))
    else:
        if "imma_moe_h_preq_scratch" not in try_fn:
            errs.append(("R1_TRY_NO_PREQ_SCRATCH", "must reuse imma_moe_h_preq_scratch (0 extra VRAM)"))
        if "imma_musa_moe_per32_h_enabled" not in try_fn:
            errs.append(("R1_TRY_NO_ENV_GUARD", "must guard on imma_musa_moe_per32_h_enabled()"))
        if "gu_only" not in try_fn:
            errs.append(("R1_TRY_NO_GU_ONLY_GUARD", "must reject gu_only == true"))
        if "512" not in try_fn or "n_ff" not in try_fn:
            errs.append(("R1_TRY_NO_NFF512_GUARD", "must require info.n_ff == 512"))
        if "imma_musa_moe_dedup_down_r64_enabled" not in try_fn:
            errs.append(("R1_TRY_NO_R64_GUARD", "must fall back when imma_musa_moe_dedup_down_r64_enabled()"))
        if not re.search(r"(?:size_t\s*\(\s*64u?\s*\)|64u?)\s*<<\s*10|65536", try_fn):
            errs.append(("R1_TRY_NO_64K_BOUND", "must verify scratch bytes <= 64 KiB"))
        if LEGACY_QUANT_H512 in try_fn:
            errs.append(("R1_TRY_CALLS_QUANT_H512", "Per-32 path must NEVER launch imma_u4_quant_h512_batch_kernel"))

    dedup_fn = extract_definition(dev_src, K_DEDUP_LAUNCH, required=False)
    if dedup_fn is None:
        errs.append(("R1_DEDUP_LAUNCH_MISSING", f"{K_DEDUP_LAUNCH}() missing"))
    else:
        p_rt = dedup_fn.find("imma_u4_route_top8_batch_kernel")
        p_try = dedup_fn.find(K_TRY_LAUNCH)
        p_sub = dedup_fn.find("imma_launch_moe_dedup_subr2_compute")
        if p_try < 0:
            errs.append(("R1_DEDUP_MISSING_TRY_PER32", f"{K_DEDUP_LAUNCH} does not call {K_TRY_LAUNCH}"))
        elif p_rt >= 0 and p_try < p_rt:
            errs.append(("R1_DEDUP_TRY_BEFORE_ROUTE_TOP8", f"{K_TRY_LAUNCH} called before imma_u4_route_top8_batch_kernel"))
        elif p_sub >= 0 and p_try > p_sub:
            errs.append(("R1_DEDUP_TRY_AFTER_SUBR2", f"{K_TRY_LAUNCH} must run before subr2 fallback"))

    return errs


# =============================================================================
# Section 3: 256-Fiber ucontext + Byte-Granular Guarded SMEM + PROT_NONE Engine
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

using std::fabsf;
using std::fmaf;
using std::fmaxf;
using std::fminf;
using std::max;
using std::min;
using std::sqrtf;

struct dim3 { unsigned x, y, z; constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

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
static inline int __dp4a(int, int, int) {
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

struct GuardedBuf {
    void* base = nullptr;
    size_t map_bytes = 0;
    uint8_t* ptr = nullptr;
    size_t elem_bytes = 0;

    void alloc(size_t nbytes) {
        free_buf();
        const size_t pg = size_t(sysconf(_SC_PAGESIZE));
        const size_t data_pages = (nbytes == 0) ? 0 : ((nbytes + pg - 1) / pg);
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

enum class Phase { ready, barrier, done };

struct Lane {
    ucontext_t ctx{};
    alignas(16) char stack[65536];
    Phase phase = Phase::done;
    int key = 0;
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
    alignas(64) std::array<uint8_t, 512> sel_raw{};

    void reset_all() {
        epoch = 0;
        barrier_count = 0;
        arena_ready.fill(false);
        sel_raw.fill(0);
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

static int execute_cta(dim3 bx, dim3 gd, std::function<void()> fn, int sched_seed = 0) {
    blockIdx = bx;
    gridDim = gd;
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
        const int* order = kOrders[(cta->epoch + sched_seed) & 3];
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


# =============================================================================
# Section 4: Dynamic Source Instrumentation for Live Per-32 GU & DOWN Kernels
# =============================================================================

def _replace_sti_union(k: str, arena_id: int, proxy_struct_name: str, default_words_expr: str) -> str:
    """Replace `__shared__ union { int32_t ids[N]; struct { ... } selected; } s_ti_u;` with ByteArena proxy."""
    m_sti = re.search(r"(?:alignas\s*\(\s*\d+\s*\)\s*)?__shared__\s+union\s*\{", k)
    assert m_sti, f"Missing s_ti_u union in {proxy_struct_name}"
    cb = find_matching_brace(k, m_sti.end() - 1)
    semi = k.find(";", cb)
    orig = k[m_sti.start() : semi + 1]
    m_ids = re.search(r"int32_t\s+ids\s*\[\s*([^\]]+)\s*\]\s*;", orig)
    words_expr = m_ids.group(1).strip() if m_ids else default_words_expr
    ms = re.search(r"struct\s*\{(.*?)\}\s*selected\s*;", orig, re.DOTALL)
    assert ms, f"Missing `selected` struct inside s_ti_u in {proxy_struct_name}"
    sel_fields = ms.group(1)
    proxy = (
        f'    ByteArena* _stia = cta->slot({arena_id}, "s_ti_u", int({words_expr}) * 4);\n'
        f'    struct {proxy_struct_name} {{\n{sel_fields}\n    }};\n'
        f'    static_assert(sizeof({proxy_struct_name}) <= 512u, "selected exceeds sel_raw");\n'
        f'    struct _StiProxy_{arena_id} {{\n'
        f'        TrackedSmem1D<int32_t, {words_expr}> ids;\n'
        f'        ByteArena* arena;\n'
        f'        struct _SelSlot {{\n'
        f'            ByteArena* a;\n'
        f'            _SelSlot& operator=(const {proxy_struct_name}& v) {{\n'
        f'                a->check_write_bytes(0, int({words_expr}) * 4, int(threadIdx.x), cta->epoch);\n'
        f'                std::memcpy(cta->sel_raw.data(), &v, sizeof(v));\n'
        f'                return *this;\n'
        f'            }}\n'
        f'            operator {proxy_struct_name}() const {{\n'
        f'                a->check_read_bytes(0, int({words_expr}) * 4, int(threadIdx.x), cta->epoch);\n'
        f'                {proxy_struct_name} out{{}};\n'
        f'                std::memcpy(&out, cta->sel_raw.data(), sizeof(out));\n'
        f'                return out;\n'
        f'            }}\n'
        f'        }} selected;\n'
        f'        explicit _StiProxy_{arena_id}(ByteArena* a) : ids(a, 0), arena(a), selected{{a}} {{}}\n'
        f'    }} s_ti_u(_stia);'
    )
    k = k[: m_sti.start()] + proxy + k[semi + 1 :]
    k = re.sub(
        r"const\s+volatile\s+auto\s*&\s*sel\s*=\s*s_ti_u\.selected\s*;",
        f"{proxy_struct_name} sel = s_ti_u.selected;",
        k,
    )
    return k


def _instrument_sm_union_gu_per32(k: str) -> str:
    """Replace `sm` union (sx + sp + p32) with single shared 2048-B ByteArena proxy."""
    m_sm = re.search(r"__shared__\s+union\s*\{", k)
    assert m_sm, "Missing `sm` union in gu_per32"
    cb_sm = find_matching_brace(k, m_sm.end() - 1)
    semi_sm = k.find(";", cb_sm)
    orig = k[m_sm.start() : semi_sm + 1]

    # Parse `struct { ... } <p32_name>;` inside `sm` union (other than `sp`)
    p32_member = "p32"
    p32_fields_spec: List[Tuple[str, str, str, Optional[str]]] = []
    # Find all inner structs inside sm
    inner_pos = orig.find("{") + 1
    while True:
        ms = re.search(r"\bstruct\s*\{", orig[inner_pos:])
        if not ms:
            break
        s_open = inner_pos + ms.end() - 1
        s_close = find_matching_brace(orig, s_open)
        m_nm = re.match(r"\s*([A-Za-z_]\w*)\s*;", orig[s_close + 1 :])
        if not m_nm:
            inner_pos = s_close + 1
            continue
        sname = m_nm.group(1)
        sbody = orig[s_open + 1 : s_close]
        if sname != "sp":
            p32_member = sname
            for fm in re.finditer(
                r"\b(float|uint32_t|int32_t|unsigned\s+int)\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\](?:\s*\[\s*([^\]]+)\s*\])?\s*;",
                sbody,
            ):
                p32_fields_spec.append((fm.group(1), fm.group(2), fm.group(3).strip(), fm.group(4).strip() if fm.group(4) else None))
        inner_pos = s_close + 1 + m_nm.end()

    # Build byte offsets sequentially inside p32 sub-struct (all 4-byte aligned types)
    p32_decls: List[str] = []
    p32_inits: List[str] = []
    off_expr = "0"
    for ftype, fname, d1, d2 in p32_fields_spec:
        if d2 is not None:
            p32_decls.append(f"            TrackedSmem2D<{ftype}, {d1}, {d2}> {fname};")
            p32_inits.append(f"{fname}(a, {off_expr})")
            off_expr = f"({off_expr}) + ({d1}) * ({d2}) * 4"
        else:
            p32_decls.append(f"            TrackedSmem1D<{ftype}, {d1}> {fname};")
            p32_inits.append(f"{fname}(a, {off_expr})")
            off_expr = f"({off_expr}) + ({d1}) * 4"

    p32_ctor = ", ".join(p32_inits)
    p32_block = (
        f"        struct _P32 {{\n"
        + "\n".join(p32_decls)
        + f"\n            explicit _P32(ByteArena* a) : {p32_ctor} {{}}\n"
        f"        }} {p32_member};\n"
    ) if p32_fields_spec else ""

    sm_proxy = (
        '    ByteArena* _sma = cta->slot(0, "sm", 2048);\n'
        '    struct _SmProxy {\n'
        '        TrackedSmem1D<uint32_t, kSxWords> sx;\n'
        '        struct _Sp {\n'
        '            TrackedSmem1D<unsigned int, kSubR * 32> sp_g;\n'
        '            TrackedSmem1D<unsigned int, kSubR * 32> sp_u;\n'
        '            explicit _Sp(ByteArena* a) : sp_g(a, 0), sp_u(a, kSubR * 32 * 4) {}\n'
        '        } sp;\n'
        + p32_block
        + (f'        explicit _SmProxy(ByteArena* a) : sx(a, 0), sp(a), {p32_member}(a) {{}}\n' if p32_fields_spec else '        explicit _SmProxy(ByteArena* a) : sx(a, 0), sp(a) {}\n')
        + '    } sm(_sma);'
    )
    k = k[: m_sm.start()] + sm_proxy + k[semi_sm + 1 :]
    return k


def _rewrite_smem_ptr_locals(k: str) -> str:
    """Allow `const float* p = &sm...` / `float* sh_f = reinterpret_cast<float*>(sh)` to bind BPtr."""
    k = re.sub(
        r"reinterpret_cast\s*<\s*(?:const\s+)?(float|uint32_t|int32_t)\s*\*\s*>\s*\(\s*(sh|sm\.sx)\s*\)",
        r"bptr_cast<\1>(\2)",
        k,
    )
    k = re.sub(
        r"\b(?:const\s+)?(?:float|uint32_t|int32_t)\s*\*\s*(?:const\s+)?([A-Za-z_]\w*)\s*=\s*(?=(?:&?\s*(?:sm\.|sh\b|s_hsc\b|s_hbi\b|s_red\b)|bptr_cast<))",
        r"auto \1 = ",
        k,
    )
    k = k.replace("const uint32_t* xp,", "BPtr<uint32_t> xp,")
    return k


def _instrument_per32_pair(u4_src: str) -> Tuple[str, List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Extract and byte-track-instrument live `gu_per32` + `down_per32` + helpers from `imma_u4_experts.hip`."""
    pp = strip_inline_asm(strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS)))
    pack4_fn = extract_definition(pp, "u4_pack4_u8")
    red_pair_fn = extract_definition(pp, "u4_reduce4_u32_pair_smem")
    red_f32_fn = extract_definition(pp, K_RED_F32)
    k_gu = extract_definition(pp, K_GU_PER32)
    k_dn = extract_definition(pp, K_DOWN_PER32)
    assert pack4_fn and red_pair_fn and red_f32_fn and k_gu and k_dn

    gu_params = extract_param_list(k_gu, K_GU_PER32)
    dn_params = extract_param_list(k_dn, K_DOWN_PER32)

    red_pair_fn = red_pair_fn.replace("uint32_t* s512", "BPtr<uint32_t> s512")

    # Instrument GU Per-32
    k_gu = _instrument_sm_union_gu_per32(k_gu)
    k_gu = _replace_sti_union(k_gu, 1, "_GuP32Selected", "kTiWords")
    k_gu = _rewrite_smem_ptr_locals(k_gu)

    # Instrument DOWN Per-32
    k_dn = _replace_sti_union(k_dn, 10, "_DnP32Selected", "kTiWords")
    # Replace remaining __shared__ arrays & U4Red128Smem in down_per32
    next_aid = [11]

    def _repl_smem_decl(m: re.Match[str]) -> str:
        aid = next_aid[0]
        next_aid[0] += 1
        full = m.group(0)
        if "U4Red128Smem" in full:
            vn = re.search(r"U4Red128Smem\s+([A-Za-z_]\w*)\s*;", full).group(1)
            return f'ByteArena* _a{aid} = cta->slot({aid}, "{vn}", 512); U4Red128Smem {vn}(_a{aid});'
        m2d = re.search(
            r"__shared__\s+(float|uint32_t|int32_t|unsigned\s+int)\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*\[\s*([^\]]+)\s*\]\s*;",
            full,
        )
        if m2d:
            ty, vn, d1, d2 = m2d.group(1), m2d.group(2), m2d.group(3).strip(), m2d.group(4).strip()
            return (
                f'ByteArena* _a{aid} = cta->slot({aid}, "{vn}", int(({d1}) * ({d2}) * sizeof({ty}))); '
                f'TrackedSmem2D<{ty}, {d1}, {d2}> {vn}(_a{aid});'
            )
        m1d = re.search(
            r"__shared__\s+(float|uint32_t|int32_t|unsigned\s+int)\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*;",
            full,
        )
        if m1d:
            ty, vn, d1 = m1d.group(1), m1d.group(2), m1d.group(3).strip()
            return (
                f'ByteArena* _a{aid} = cta->slot({aid}, "{vn}", int(({d1}) * sizeof({ty}))); '
                f'TrackedSmem1D<{ty}, {d1}> {vn}(_a{aid});'
            )
        raise AssertionError(f"Unsupported __shared__ declaration in down_per32: {full!r}")

    k_dn = re.sub(r"__shared__\s+[^;{}]+;", _repl_smem_decl, k_dn)
    k_dn = _rewrite_smem_ptr_locals(k_dn)

    code = "\n".join([pack4_fn, red_pair_fn, red_f32_fn, k_gu, k_dn])
    return code, gu_params, dn_params


def _bind_gu_call_args(params: List[Tuple[str, str]]) -> str:
    """Bind actual `gu_per32` formal parameters by semantic role so parameter ordering/optionality never causes FP."""
    args: List[str] = []
    for ptype, pname in params:
        pl = pname.lower()
        tl = ptype.lower()
        if "slots_layer" in pl:
            args.append("slots_layer.data()")
        elif "d_ids" in pl or pl == "ids":
            args.append("d_ids.data()")
        elif "x_u32" in pl:
            args.append("x_raw")
        elif "x_scale" in pl:
            args.append("x_scales.data()")
        elif "x_sum" in pl:
            args.append("x_sums.data()")
        elif ("h_u32" in pl) or ("u32_out" in pl) or ("u32_preq" in pl):
            args.append("h_u32.data()")
        elif ("h_sc" in pl) or ("sc_out" in pl) or ("sc_preq" in pl):
            args.append("h_sc.data()")
        elif ("h_bi" in pl) or ("bi_out" in pl) or ("bi_preq" in pl):
            args.append("h_bi.data()")
        elif "sh_h_buf" in pl:
            args.append("nullptr")
        elif "h_buf" in pl:
            args.append("nullptr")
        elif "gate_off" in pl:
            args.append("gate_off")
        elif "up_off" in pl:
            args.append("up_off")
        elif "gu_scales_off" in pl:
            args.append("gu_sc_off")
        elif "gu_wsums_off" in pl:
            args.append("gu_su_off")
        elif pl == "n":
            args.append("n")
        elif pl == "rr":
            args.append("rr")
        elif "sh_clamp" in pl:
            args.append("cl")
        elif "clamp" in pl:
            args.append("cl")
        elif "sh_g_scale" in pl:
            args.append("sh_gs")
        elif "sh_u_scale" in pl:
            args.append("sh_us")
        elif "sh_gate" in pl:
            args.append("sh_gate_ptr")
        elif "sh_g_sc" in pl:
            args.append("gu_sc_off")
        elif "sh_g_su" in pl:
            args.append("gu_su_off")
        elif "sh_up" in pl:
            args.append("sh_up_ptr")
        elif "sh_u_sc" in pl:
            args.append("gu_sc_off")
        elif "sh_u_su" in pl:
            args.append("gu_su_off")
        else:
            raise AssertionError(f"Unrecognized gu_per32 parameter: ({ptype!r}, {pname!r})")
    return ", ".join(args)


def _bind_down_call_args(params: List[Tuple[str, str]]) -> str:
    """Bind actual `down_per32` formal parameters by semantic role."""
    args: List[str] = []
    for ptype, pname in params:
        pl = pname.lower()
        if "slots_layer" in pl:
            args.append("slots_layer.data()")
        elif "d_ids" in pl or pl == "ids":
            args.append("d_ids.data()")
        elif ("h_u32" in pl) or ("u32_preq" in pl):
            args.append("h_u32_in")
        elif ("h_sc" in pl) or ("sc_preq" in pl):
            args.append("h_sc_in")
        elif ("h_bi" in pl) or ("bi_preq" in pl):
            args.append("h_bi_in")
        elif "sh_h_buf" in pl or "h_buf" in pl:
            args.append("nullptr")
        elif "d_buf" in pl:
            args.append("d_buf.data()")
        elif "down_off" in pl:
            args.append("down_off")
        elif "d_scales_off" in pl:
            args.append("d_sc_off")
        elif "d_wsums_off" in pl:
            args.append("size_t(0)")
        elif "n_embd" in pl:
            args.append("kNEmbd")
        elif pl == "n":
            args.append("n")
        elif pl == "rr":
            args.append("rr")
        elif "sh_d_scale" in pl:
            args.append("sh_ds")
        elif "sh_down" in pl:
            args.append("sh_down_ptr")
        elif "sh_d_sc" in pl:
            args.append("d_sc_off")
        elif "sh_d_su" in pl:
            args.append("size_t(0)")
        elif "sh_out" in pl:
            args.append("sh_out.data()")
        else:
            raise AssertionError(f"Unrecognized down_per32 parameter: ({ptype!r}, {pname!r})")
    return ", ".join(args)


PER32_LIVE_HARNESS_BODY = r'''
static uint32_t g_rng = 0xD1B54A35u;
static uint32_t next_u32() { g_rng = g_rng * 1664525u + 1013904223u; return g_rng; }
static float rand_f() { return float(int32_t(next_u32() >> 8) - (1 << 23)) * (1.0f / float(1 << 23)); }

// Independent Contig64 U4 packer (exact hardware layout for both GU [512 x 2048] and DOWN [n_embd x 512]).
static void pack_contig64_u4(const std::vector<uint8_t>& q4_mat, int n_out, int n_in,
                             std::vector<uint4>& w_packed, std::vector<uint32_t>& w_sums) {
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

struct RefPer32Group {
    uint32_t u32[8];
    float h_sc;
    int32_t h_bi;
};

static RefPer32Group ref_quant_per32(const float v[32]) {
    RefPer32Group out{};
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
    if (!(amax > 0.0f)) {
        for (int w = 0; w < 8; ++w) out.u32[w] = 0x80808080u;
        out.h_sc = 0.0f;
        out.h_bi = 0;
        return out;
    }
    const float inv = 127.0f / amax;
    uint32_t hsu = 0u;
    for (int w = 0; w < 8; ++w) {
        uint32_t word = 0u;
        for (int b = 0; b < 4; ++b) {
            int q = __float2int_rn(v[w * 4 + b] * inv);
            q = std::max(-127, std::min(127, q));
            const uint32_t u = uint32_t(q + 128);
            hsu += u;
            word |= (u << (b * 8));
        }
        out.u32[w] = word;
    }
    out.h_sc = amax * (1.0f / 127.0f);
    out.h_bi = int32_t(32768u - (hsu << 3));
    return out;
}

static float ref_gu_elem(const std::vector<uint8_t>& g_q4, const std::vector<uint8_t>& u_q4,
                         const std::vector<float>& g_sc, const std::vector<float>& u_sc,
                         const uint32_t* x_row, float xs, int row,
                         float g_os, float u_os, float cl) {
    int32_t dg = 0, du = 0;
    for (int k = 0; k < 2048; ++k) {
        const int xv = int((x_row[k >> 2] >> ((k & 3) * 8)) & 0xFFu) - 128;
        const int gv_q = int(g_q4[size_t(row) * 2048u + size_t(k)]) - 8;
        const int uv_q = int(u_q4[size_t(row) * 2048u + size_t(k)]) - 8;
        dg += gv_q * xv;
        du += uv_q * xv;
    }
    float gv = float(dg) * (g_sc[row] * g_os * xs);
    float uv = float(du) * (u_sc[row] * u_os * xs);
    if (cl > 0.0f) {
        gv = fminf(gv, cl);
        uv = fminf(fmaxf(uv, -cl), cl);
    }
    return (gv * herd::musa_math::sigmoidf_fast(gv)) * uv;
}

// Independent mathematical golden reference for PerGroup32 DOWN dot product:
//   sum_{g=0..15} h_sc[g] * (sum_{k in G_g} (w_k - 8) * (q_k - 128)) * (wd_sc[row] * d_oscale)
// Also provides lane-accurate FP32 4-lane reduction order for tight numerical checks.
static double ref_down_per32_double(const std::vector<uint8_t>& d_q4, int row,
                                    const uint32_t* h_u32_slot, const float* h_sc_slot,
                                    float wd_sc, float d_oscale) {
    double total = 0.0;
    for (int g = 0; g < 16; ++g) {
        int64_t gdot = 0;
        for (int j = 0; j < 32; ++j) {
            const int k = g * 32 + j;
            const int w = int(d_q4[size_t(row) * 512u + size_t(k)]) - 8;
            const int q = int((h_u32_slot[k >> 2] >> ((k & 3) * 8)) & 0xFFu) - 128;
            gdot += int64_t(w) * int64_t(q);
        }
        total += double(gdot) * double(h_sc_slot[g]);
    }
    return total * double(wd_sc * d_oscale);
}

enum class GuValPattern { Random, AllZeroGroup, OutlierAndTinyNeighbor };

template <int R, bool HAS_SHARED, bool SPLIT_PROJ>
static void run_gu_per32_witness(const char* name, int n, int bx, bool test_shared_slot,
                                 const std::vector<int>& route_toks, float cl,
                                 GuValPattern pat, int sched_seed = 0) {
    constexpr int kNOut = 512;
    constexpr int kNIn = 2048;
    const int rr = n * 8;
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const int tot_h = rr + (HAS_SHARED ? n : 0);

    std::vector<uint8_t> g_q4(size_t(kNOut) * kNIn), u_q4(size_t(kNOut) * kNIn);
    for (auto& v : g_q4) v = uint8_t(next_u32() & 15u);
    for (auto& v : u_q4) v = uint8_t(next_u32() & 15u);

    std::vector<float> g_sc(kNOut), u_sc(kNOut);
    for (int i = 0; i < kNOut; ++i) {
        g_sc[i] = 0.01f + 0.02f * fabsf(rand_f());
        u_sc[i] = 0.01f + 0.02f * fabsf(rand_f());
    }

    if (pat == GuValPattern::AllZeroGroup) {
        // Force all 32 rows of block `bx` to exact 0.0f by setting u_q4=8 (signed 0) and g_q4=8!
        for (int col = 0; col < 32; ++col) {
            const int row = bx * 32 + col;
            for (int k = 0; k < kNIn; ++k) {
                g_q4[size_t(row) * kNIn + size_t(k)] = 8u;
                u_q4[size_t(row) * kNIn + size_t(k)] = 8u;
            }
        }
    } else if (pat == GuValPattern::OutlierAndTinyNeighbor) {
        // Force row 0 of `bx` huge (x100) while row 1..31 tiny (1e-4) to stress dynamic range & clamp
        g_sc[bx * 32 + 0] = 2.5f;
        u_sc[bx * 32 + 0] = 2.5f;
        for (int col = 1; col < 32; ++col) {
            g_sc[bx * 32 + col] = 1e-4f;
            u_sc[bx * 32 + col] = 1e-4f;
        }
    }

    std::vector<uint4> g_w, u_w;
    std::vector<uint32_t> g_su, u_su;
    pack_contig64_u4(g_q4, kNOut, kNIn, g_w, g_su);
    pack_contig64_u4(u_q4, kNOut, kNIn, u_w, u_su);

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

    GuardedBuf x_guard;
    x_guard.alloc(size_t(n) * 512u * sizeof(uint32_t));
    uint32_t* x_raw = x_guard.as<uint32_t>();
    std::vector<float> x_scales(size_t(n), 0.0f);
    std::vector<uint32_t> x_sums(size_t(n), 0u);
    for (int t = 0; t < n; ++t) {
        x_scales[t] = 0.02f + 0.03f * fabsf(rand_f());
        uint32_t s = 0u;
        for (int w = 0; w < 512; ++w) {
            uint32_t v = 0u;
            for (int b = 0; b < 4; ++b) {
                uint32_t bv = 1u + (next_u32() % 255u);
                v |= bv << (b * 8);
                s += bv;
            }
            x_raw[size_t(t) * 512u + size_t(w)] = v;
        }
        x_sums[t] = s;
    }

    std::vector<int32_t> d_ids(size_t(rr), 7);
    int first_a = -1;
    std::vector<std::pair<int, int>> expected_pairs;
    for (int tk : route_toks) {
        const int sl = tk % 7;
        const int a = tk * 8 + sl;
        d_ids[size_t(a)] = 3;
        if (first_a < 0) first_a = a;
        expected_pairs.push_back({a, tk});
    }

    const uint32_t kU32Canary = 0xDEADBEEFu;
    const uint32_t kF32CanaryBits = 0x7FC0CAFEu;
    float kF32Canary;
    std::memcpy(&kF32Canary, &kF32CanaryBits, 4);
    const int32_t kBiCanary = 0x5A5A5A5A;

    std::vector<uint32_t> h_u32(size_t(tot_h + 2) * 128u, kU32Canary);
    std::vector<float> h_sc(size_t(tot_h + 2) * 16u, kF32Canary);
    std::vector<int32_t> h_bi(size_t(tot_h + 2) * 16u, kBiCanary);

    const uint8_t* sh_gate_ptr = HAS_SHARED ? (exp_blob.data() + gate_off) : nullptr;
    const uint8_t* sh_up_ptr = HAS_SHARED ? (exp_blob.data() + up_off) : nullptr;
    const float sh_gs = 0.75f, sh_us = 1.15f;
    const int by = test_shared_slot ? (sh_slots - 1) : (sh_slots + first_a);

    execute_cta(
        dim3(unsigned(bx), unsigned(by), 0),
        dim3(16, unsigned(sh_slots + rr), 1),
        [&]() {
            imma_u4_moe_decode_gu_sk2_dedup_per32_rN_256_kernel<R, HAS_SHARED, SPLIT_PROJ>(@GU_CALL_ARGS@);
        },
        sched_seed);

    std::vector<std::pair<int, int>> check_slots; // (global_slot_idx, tok_idx)
    const float gos = test_shared_slot ? sh_gs : 1.0f;
    const float uos = test_shared_slot ? sh_us : 1.0f;
    if (test_shared_slot) {
        const int r0 = by * 2;
        const int cnt = std::min(2, n - r0);
        for (int i = 0; i < cnt; ++i) check_slots.push_back({rr + r0 + i, r0 + i});
    } else {
        check_slots = expected_pairs;
    }

    for (auto [slot, tk] : check_slots) {
        float vals[32];
        for (int col = 0; col < 32; ++col) {
            vals[col] = ref_gu_elem(g_q4, u_q4, g_sc, u_sc,
                                    x_raw + size_t(tk) * 512u, x_scales[tk],
                                    bx * 32 + col, gos, uos, cl);
        }
        const RefPer32Group ref = ref_quant_per32(vals);
        for (int w = 0; w < 8; ++w) {
            const uint32_t got = h_u32[size_t(slot) * 128u + size_t(bx) * 8u + size_t(w)];
            if (got != ref.u32[w]) {
                std::ostringstream os;
                os << name << (pat == GuValPattern::AllZeroGroup ? " GU_PER32_ZERO_GROUP_MISMATCH" : " GU_PER32_U32_MISMATCH")
                   << "(slot=" << slot << " bx=" << bx << " w=" << w
                   << " got=0x" << std::hex << got << " want=0x" << ref.u32[w] << ")";
                throw std::runtime_error(os.str());
            }
        }
        const float got_sc = h_sc[size_t(slot) * 16u + size_t(bx)];
        if (!eq_f32_bits(got_sc, ref.h_sc)) {
            std::ostringstream os;
            os << name << " GU_PER32_HSC_MISMATCH(slot=" << slot << " bx=" << bx
               << " got=" << got_sc << " want=" << ref.h_sc << ")";
            throw std::runtime_error(os.str());
        }
        const int32_t got_bi = h_bi[size_t(slot) * 16u + size_t(bx)];
        if (got_bi != ref.h_bi) {
            std::ostringstream os;
            os << name << " GU_PER32_HBI_MISMATCH(slot=" << slot << " bx=" << bx
               << " got=" << got_bi << " want=" << ref.h_bi << ")";
            throw std::runtime_error(os.str());
        }
        // Adjacent groups in same slot must remain untouched canary!
        for (int og = 0; og < 16; ++og) {
            if (og == bx) continue;
            require_s(h_bi[size_t(slot) * 16u + size_t(og)] == kBiCanary,
                      std::string(name) + ": NEIGHBOR_GROUP_CORRUPTED");
        }
    }
    // Tail sentinel slots untouched
    for (int i = 0; i < 2 * 16; ++i) {
        require_s(h_bi[size_t(tot_h) * 16u + size_t(i)] == kBiCanary,
                  std::string(name) + ": GU_TAIL_CANARY_CORRUPTED");
    }
}

static void run_gu_per32_early_exit() {
    constexpr int n = 4, rr = n * 8;
    const int sh_slots = (n + 1) >> 1;
    const int tot_h = rr + n;
    std::vector<const void*> slots_layer(16, nullptr);
    std::vector<int32_t> d_ids(size_t(rr), 7);
    d_ids[0] = -1;
    d_ids[1] = 3;
    d_ids[9] = 3; // duplicate of eid=3 in tok=1 -> early exit
    GuardedBuf x_guard;
    x_guard.alloc(size_t(n) * 512u * sizeof(uint32_t));
    uint32_t* x_raw = x_guard.as<uint32_t>();
    std::vector<float> x_scales(n, 1.0f);
    std::vector<uint32_t> x_sums(n, 0u);
    std::vector<uint32_t> h_u32(size_t(tot_h) * 128u, 0xCAFEBABEu);
    std::vector<float> h_sc(size_t(tot_h) * 16u, -999.0f);
    std::vector<int32_t> h_bi(size_t(tot_h) * 16u, 0x13572468);
    const size_t gate_off = 0, up_off = 0, gu_sc_off = 0, gu_su_off = 0;
    const uint8_t* sh_gate_ptr = nullptr;
    const uint8_t* sh_up_ptr = nullptr;
    const float cl = 0.0f, sh_gs = 1.0f, sh_us = 1.0f;

    for (int a_idx : {0, 9}) {
        execute_cta(
            dim3(0, unsigned(sh_slots + a_idx), 0),
            dim3(16, unsigned(sh_slots + rr), 1),
            [&]() {
                imma_u4_moe_decode_gu_sk2_dedup_per32_rN_256_kernel<4, true, true>(@GU_CALL_ARGS@);
            });
    }
    for (int32_t v : h_bi) require(v == 0x13572468, "GU_EARLY_EXIT_POLLUTED_HBI");
}

enum class DownValPattern { MixedGroups, UniformScalePer512Equiv, ExtremeSatAndZeros };

template <int R, bool HAS_SHARED, bool SERIAL_TILE>
static void run_down_per32_witness(const char* name, int n, int bx, bool test_shared_slot,
                                   const std::vector<int>& route_toks, DownValPattern pat,
                                   int sched_seed = 0) {
    constexpr int kNEmbd = 2048;
    constexpr int kNIn = 512;
    const int rr = n * 8;
    const int sh_slots = HAS_SHARED ? ((n + 1) >> 1) : 0;
    const int tot_h = rr + (HAS_SHARED ? n : 0);

    std::vector<uint8_t> d_q4(size_t(kNEmbd) * kNIn);
    for (size_t i = 0; i < d_q4.size(); ++i) {
        if (pat == DownValPattern::ExtremeSatAndZeros) {
            d_q4[i] = ((i & 1u) == 0u) ? 0u : 15u;
        } else {
            d_q4[i] = uint8_t(next_u32() & 15u);
        }
    }
    std::vector<uint4> d_w;
    std::vector<uint32_t> d_su;
    pack_contig64_u4(d_q4, kNEmbd, kNIn, d_w, d_su);
    std::vector<float> d_sc(kNEmbd);
    for (int i = 0; i < kNEmbd; ++i) d_sc[i] = 0.01f + 0.04f * fabsf(rand_f());

    const size_t w_bytes = d_w.size() * sizeof(uint4);
    const size_t sc_bytes = size_t(kNEmbd) * sizeof(float);
    const size_t down_off = 0u;
    const size_t d_sc_off = w_bytes;
    // Notice: deliberately do NOT allocate w_sums after d_sc to prove down_per32 NEVER reads wd_sum!
    GuardedBuf exp_guard;
    exp_guard.alloc(w_bytes + sc_bytes);
    std::memcpy(exp_guard.ptr, d_w.data(), w_bytes);
    std::memcpy(exp_guard.ptr + d_sc_off, d_sc.data(), sc_bytes);

    std::vector<const void*> slots_layer(16, nullptr);
    slots_layer[5] = exp_guard.ptr;

    GuardedBuf hu_guard, hs_guard, hb_guard;
    hu_guard.alloc(size_t(tot_h) * 128u * sizeof(uint32_t));
    hs_guard.alloc(size_t(tot_h) * 16u * sizeof(float));
    hb_guard.alloc(size_t(tot_h) * 16u * sizeof(int32_t));
    uint32_t* h_u32_in = hu_guard.as<uint32_t>();
    float* h_sc_in = hs_guard.as<float>();
    int32_t* h_bi_in = hb_guard.as<int32_t>();

    for (int s = 0; s < tot_h; ++s) {
        const float unif_sc = 0.03125f; // exact power of 2 for exact Per-512 equivalence test
        for (int g = 0; g < 16; ++g) {
            if (pat == DownValPattern::ExtremeSatAndZeros && (g % 3 == 0)) {
                for (int w = 0; w < 8; ++w) h_u32_in[size_t(s) * 128u + size_t(g) * 8u + size_t(w)] = 0x80808080u;
                h_sc_in[size_t(s) * 16u + size_t(g)] = 0.0f;
                h_bi_in[size_t(s) * 16u + size_t(g)] = 0;
                continue;
            }
            uint32_t hsu = 0u;
            for (int w = 0; w < 8; ++w) {
                uint32_t word = 0u;
                for (int b = 0; b < 4; ++b) {
                    uint32_t u = (pat == DownValPattern::ExtremeSatAndZeros)
                                     ? (((w + b + g) & 1) ? 255u : 1u)
                                     : (1u + (next_u32() % 255u));
                    hsu += u;
                    word |= (u << (b * 8));
                }
                h_u32_in[size_t(s) * 128u + size_t(g) * 8u + size_t(w)] = word;
            }
            // Deliberately give each group g a wildly distinct scale (10^-3 .. 10^+1) so any group-index bug explodes!
            h_sc_in[size_t(s) * 16u + size_t(g)] =
                (pat == DownValPattern::UniformScalePer512Equiv)
                    ? unif_sc
                    : (0.005f * float((g + 1) * (g + 1)) * (1.0f + 0.3f * fabsf(rand_f())));
            h_bi_in[size_t(s) * 16u + size_t(g)] = int32_t(32768u - (hsu << 3));
        }
    }

    std::vector<int32_t> d_ids(size_t(rr), 7);
    int first_a = -1;
    std::vector<int> expected_slots;
    for (int tk : route_toks) {
        const int a = tk * 8 + (tk % 7);
        d_ids[size_t(a)] = 5;
        if (first_a < 0) first_a = a;
        expected_slots.push_back(a);
    }

    const uint32_t kCanaryBits = 0x7FC0DEADu;
    float kCanary;
    std::memcpy(&kCanary, &kCanaryBits, 4);
    std::vector<float> d_buf(size_t(rr + 2) * kNEmbd, kCanary);
    std::vector<float> sh_out(size_t(n + 2) * kNEmbd, kCanary);

    const uint8_t* sh_down_ptr = HAS_SHARED ? exp_guard.ptr : nullptr;
    const float sh_ds = 0.85f;
    const int by = test_shared_slot ? (sh_slots - 1) : (sh_slots + first_a);

    execute_cta(
        dim3(unsigned(bx), unsigned(by), 0),
        dim3(kNEmbd / 128, unsigned(sh_slots + rr), 1),
        [&]() {
            imma_u4_moe_decode_down_fw256_dedup_per32_rN_kernel<R, HAS_SHARED, SERIAL_TILE>(@DOWN_CALL_ARGS@);
        },
        sched_seed);

    std::vector<std::pair<int, int>> checks; // (out_row_idx, h_slot_idx)
    const float* out_ptr = test_shared_slot ? sh_out.data() : d_buf.data();
    const float dos = test_shared_slot ? sh_ds : 1.0f;
    if (test_shared_slot) {
        const int r0 = by * 2;
        const int cnt = std::min(2, n - r0);
        for (int i = 0; i < cnt; ++i) checks.push_back({r0 + i, rr + r0 + i});
    } else {
        for (int a : expected_slots) checks.push_back({a, a});
    }

    for (auto [out_idx, h_slot] : checks) {
        const uint32_t* hu_s = h_u32_in + size_t(h_slot) * 128u;
        const float* hs_s = h_sc_in + size_t(h_slot) * 16u;
        // Also compute total hsu across all 512 elements for UniformScalePer512Equiv cross-check!
        uint32_t hsu_512 = 0u;
        for (int k = 0; k < 512; ++k) hsu_512 += (hu_s[k >> 2] >> ((k & 3) * 8)) & 0xFFu;

        for (int off_r = 0; off_r < 128; ++off_r) {
            const int row = bx * 128 + off_r;
            const double ref_d = ref_down_per32_double(d_q4, row, hu_s, hs_s, d_sc[row], dos);
            const float got = out_ptr[size_t(out_idx) * kNEmbd + size_t(row)];
            const double tol = std::max(1e-4, 2e-5 * std::fabs(ref_d));
            if (!std::isfinite(got) || std::fabs(double(got) - ref_d) > tol) {
                std::ostringstream os;
                os << name << " DOWN_PER32_MISMATCH(out=" << out_idx << " row=" << row
                   << " got=" << got << " want=" << ref_d << " err=" << std::fabs(double(got) - ref_d) << ")";
                throw std::runtime_error(os.str());
            }
            if (pat == DownValPattern::UniformScalePer512Equiv) {
                // Exact Per-512 algebraic identity: acc - (wd_sum<<7) - (hsu<<3) + (512<<10)
                uint32_t u_acc = 0u;
                for (int k = 0; k < 512; ++k) {
                    const uint32_t w = uint32_t(d_q4[size_t(row) * 512u + size_t(k)]);
                    const uint32_t q = (hu_s[k >> 2] >> ((k & 3) * 8)) & 0xFFu;
                    u_acc += w * q;
                }
                const int32_t sd_512 = int32_t(u_acc - (d_su[row] << 7) - (hsu_512 << 3) + (512u << 10));
                const float ref_512 = float(sd_512) * (d_sc[row] * dos * hs_s[0]);
                const float tol512 = std::max(1e-4f, 1e-5f * fabsf(ref_512));
                if (fabsf(got - ref_512) > tol512) {
                    std::ostringstream os;
                    os << name << " PER512_IDENTITY_MISMATCH(row=" << row
                       << " got=" << got << " ref512=" << ref_512 << ")";
                    throw std::runtime_error(os.str());
                }
            }
        }
    }
    const int tail_start = test_shared_slot ? n : rr;
    for (int i = 0; i < 2 * kNEmbd; ++i) {
        require_s(__float_as_uint(out_ptr[size_t(tail_start) * kNEmbd + size_t(i)]) == kCanaryBits,
                  std::string(name) + ": DOWN_TAIL_CANARY_CORRUPTED");
    }
}

// End-to-End chain: run ALL 16 CTAs of gu_per32 -> feed output directly to down_per32 (both SERIAL_TILE=true & false!)
template <int R>
static void run_end2end_gu_to_down(const char* name, int n, const std::vector<int>& route_toks, bool test_shared) {
    constexpr int kNFF = 512;
    constexpr int kNEmbd = 2048;
    const int rr = n * 8;
    const int sh_slots = (n + 1) >> 1;
    const int tot_h = rr + n;

    std::vector<uint8_t> g_q4(size_t(kNFF) * kNEmbd), u_q4(size_t(kNFF) * kNEmbd), d_q4(size_t(kNEmbd) * kNFF);
    for (auto& v : g_q4) v = uint8_t(next_u32() & 15u);
    for (auto& v : u_q4) v = uint8_t(next_u32() & 15u);
    for (auto& v : d_q4) v = uint8_t(next_u32() & 15u);
    // Make group 5 exact zero in GU output to exercise mixed zero+active groups end-to-end!
    for (int col = 0; col < 32; ++col) {
        const int r = 5 * 32 + col;
        for (int k = 0; k < kNEmbd; ++k) g_q4[size_t(r) * kNEmbd + size_t(k)] = 8u;
    }

    std::vector<uint4> g_w, u_w, d_w;
    std::vector<uint32_t> g_su, u_su, d_su;
    pack_contig64_u4(g_q4, kNFF, kNEmbd, g_w, g_su);
    pack_contig64_u4(u_q4, kNFF, kNEmbd, u_w, u_su);
    pack_contig64_u4(d_q4, kNEmbd, kNFF, d_w, d_su);
    std::vector<float> g_sc(kNFF), u_sc(kNFF), d_sc(kNEmbd);
    for (int i = 0; i < kNFF; ++i) {
        g_sc[i] = 0.01f + 0.02f * fabsf(rand_f());
        u_sc[i] = 0.01f + 0.02f * fabsf(rand_f());
    }
    for (int i = 0; i < kNEmbd; ++i) d_sc[i] = 0.01f + 0.03f * fabsf(rand_f());

    const size_t gu_wb = g_w.size() * sizeof(uint4);
    const size_t gu_scb = size_t(kNFF) * sizeof(float);
    const size_t gu_sub = size_t(kNFF) * sizeof(uint32_t);
    const size_t dn_wb = d_w.size() * sizeof(uint4);
    const size_t dn_scb = size_t(kNEmbd) * sizeof(float);
    const size_t gate_off = 0u;
    const size_t up_off = gu_wb + gu_scb + gu_sub;
    const size_t down_off = 2u * up_off;
    const size_t gu_sc_off = gu_wb;
    const size_t gu_su_off = gu_wb + gu_scb;
    const size_t d_sc_off = dn_wb;
    std::vector<uint8_t> exp_blob(down_off + dn_wb + dn_scb, 0u);
    std::memcpy(exp_blob.data() + gate_off, g_w.data(), gu_wb);
    std::memcpy(exp_blob.data() + gate_off + gu_sc_off, g_sc.data(), gu_scb);
    std::memcpy(exp_blob.data() + gate_off + gu_su_off, g_su.data(), gu_sub);
    std::memcpy(exp_blob.data() + up_off, u_w.data(), gu_wb);
    std::memcpy(exp_blob.data() + up_off + gu_sc_off, u_sc.data(), gu_scb);
    std::memcpy(exp_blob.data() + up_off + gu_su_off, u_su.data(), gu_sub);
    std::memcpy(exp_blob.data() + down_off, d_w.data(), dn_wb);
    std::memcpy(exp_blob.data() + down_off + d_sc_off, d_sc.data(), dn_scb);

    std::vector<const void*> slots_layer(16, nullptr);
    slots_layer[2] = exp_blob.data();

    GuardedBuf x_guard;
    x_guard.alloc(size_t(n) * 512u * sizeof(uint32_t));
    uint32_t* x_raw = x_guard.as<uint32_t>();
    std::vector<float> x_scales(n), x_sums_f(n);
    std::vector<uint32_t> x_sums(n, 0u);
    for (int t = 0; t < n; ++t) {
        x_scales[t] = 0.03f + 0.02f * fabsf(rand_f());
        uint32_t s = 0u;
        for (int w = 0; w < 512; ++w) {
            uint32_t v = 0u;
            for (int b = 0; b < 4; ++b) { uint32_t bv = 1u + (next_u32() % 255u); v |= bv << (b * 8); s += bv; }
            x_raw[size_t(t) * 512u + size_t(w)] = v;
        }
        x_sums[t] = s;
    }

    std::vector<int32_t> d_ids(size_t(rr), 7);
    int first_a = -1;
    for (int tk : route_toks) {
        const int a = tk * 8 + (tk % 7);
        d_ids[size_t(a)] = 2;
        if (first_a < 0) first_a = a;
    }

    std::vector<uint32_t> h_u32(size_t(tot_h) * 128u, 0u);
    std::vector<float> h_sc(size_t(tot_h) * 16u, 0.0f);
    std::vector<int32_t> h_bi(size_t(tot_h) * 16u, 0);
    const uint8_t* sh_gate_ptr = exp_blob.data() + gate_off;
    const uint8_t* sh_up_ptr = exp_blob.data() + up_off;
    const uint8_t* sh_down_ptr = exp_blob.data() + down_off;
    const float cl = 3.5f, sh_gs = 0.9f, sh_us = 1.1f, sh_ds = 0.8f;
    const int by = test_shared ? 0 : (sh_slots + first_a);

    // Run all 16 bx CTAs of GU_PER32
    for (int bx = 0; bx < 16; ++bx) {
        execute_cta(
            dim3(unsigned(bx), unsigned(by), 0),
            dim3(16, unsigned(sh_slots + rr), 1),
            [&]() {
                imma_u4_moe_decode_gu_sk2_dedup_per32_rN_256_kernel<R, true, true>(@GU_CALL_ARGS@);
            },
            bx & 3);
    }

    // Run DOWN_PER32 in BOTH SERIAL_TILE=true and SERIAL_TILE=false on bx=3 and assert 0-ULP mutual equality + golden!
    const uint32_t* h_u32_in = h_u32.data();
    const float* h_sc_in = h_sc.data();
    const int32_t* h_bi_in = h_bi.data();
    std::vector<float> d_buf_ser(size_t(rr) * kNEmbd, 0.0f), sh_out_ser(size_t(n) * kNEmbd, 0.0f);
    std::vector<float> d_buf_par(size_t(rr) * kNEmbd, 0.0f), sh_out_par(size_t(n) * kNEmbd, 0.0f);
    const int bx_dn = 3;
    {
        auto& d_buf = d_buf_ser;
        auto& sh_out = sh_out_ser;
        execute_cta(dim3(unsigned(bx_dn), unsigned(by), 0), dim3(16, unsigned(sh_slots + rr), 1), [&]() {
            imma_u4_moe_decode_down_fw256_dedup_per32_rN_kernel<R, true, true>(@DOWN_CALL_ARGS@);
        }, 1);
    }
    {
        auto& d_buf = d_buf_par;
        auto& sh_out = sh_out_par;
        execute_cta(dim3(unsigned(bx_dn), unsigned(by), 0), dim3(16, unsigned(sh_slots + rr), 1), [&]() {
            imma_u4_moe_decode_down_fw256_dedup_per32_rN_kernel<R, true, false>(@DOWN_CALL_ARGS@);
        }, 2);
    }

    const int out_idx = test_shared ? 0 : first_a;
    const int h_slot = test_shared ? rr : first_a;
    const float* p_ser = test_shared ? sh_out_ser.data() : d_buf_ser.data();
    const float* p_par = test_shared ? sh_out_par.data() : d_buf_par.data();
    const float dos = test_shared ? sh_ds : 1.0f;
    for (int off_r = 0; off_r < 128; ++off_r) {
        const int row = bx_dn * 128 + off_r;
        const float vs = p_ser[size_t(out_idx) * kNEmbd + size_t(row)];
        const float vp = p_par[size_t(out_idx) * kNEmbd + size_t(row)];
        if (!eq_f32_bits(vs, vp)) {
            std::ostringstream os;
            os << name << " E2E_SERIAL_VS_PAR_0ULP_MISMATCH(row=" << row << " ser=" << vs << " par=" << vp << ")";
            throw std::runtime_error(os.str());
        }
        const double ref_d = ref_down_per32_double(d_q4, row,
                                                   h_u32.data() + size_t(h_slot) * 128u,
                                                   h_sc.data() + size_t(h_slot) * 16u,
                                                   d_sc[row], dos);
        const double tol = std::max(1e-4, 2e-5 * std::fabs(ref_d));
        if (std::fabs(double(vs) - ref_d) > tol) {
            std::ostringstream os;
            os << name << " E2E_GOLDEN_MISMATCH(row=" << row << " got=" << vs << " want=" << ref_d << ")";
            throw std::runtime_error(os.str());
        }
    }
}
'''


def _run_per32_live_suite(u4_src: str, mode: str, tag: str) -> subprocess.CompletedProcess[str]:
    inst_code, gu_params, dn_params = _instrument_per32_pair(u4_src)
    body = (
        PER32_LIVE_HARNESS_BODY
        .replace("@GU_CALL_ARGS@", _bind_gu_call_args(gu_params))
        .replace("@DOWN_CALL_ARGS@", _bind_down_call_args(dn_params))
    )
    if mode == "r2_gu":
        main_cpp = r'''
int main() {
    auto rt = std::make_unique<CtaRuntime>(); cta = rt.get();
    // 16 distinct Algorithm G witnesses for GU_PER32 across R in {2,4,8}, HAS_SHARED, SPLIT_PROJ, cnt, zero/outlier/clamp
    run_gu_per32_witness<2, true,  true> ("g01_r2_sh_split_routed",    2,  0, false, {0, 1},       0.0f, GuValPattern::Random, 0);
    run_gu_per32_witness<2, true,  true> ("g02_r2_sh_split_shared",    2,  7, true,  {0},          2.5f, GuValPattern::Random, 1);
    run_gu_per32_witness<2, false, false>("g03_r2_nosh_interl",        2, 15, false, {1},          0.0f, GuValPattern::Random, 2);
    run_gu_per32_witness<2, true,  true> ("g04_r2_odd_n1_shared",      1,  3, true,  {0},          0.0f, GuValPattern::AllZeroGroup, 3);
    run_gu_per32_witness<4, true,  true> ("g05_r4_sh_split_cnt1",      4,  0, false, {3},          0.0f, GuValPattern::Random, 0);
    run_gu_per32_witness<4, true,  true> ("g06_r4_sh_split_cnt2",      4,  8, false, {0, 2},       2.5f, GuValPattern::OutlierAndTinyNeighbor, 1);
    run_gu_per32_witness<4, true,  true> ("g07_r4_sh_split_cnt3_war",  4, 15, false, {0, 1, 3},    0.0f, GuValPattern::Random, 2);
    run_gu_per32_witness<4, true,  false>("g08_r4_sh_interl_cnt4_war", 4,  4, false, {0, 1, 2, 3}, 2.5f, GuValPattern::Random, 3);
    run_gu_per32_witness<4, true,  true> ("g09_r4_odd_n3_shared",      3, 11, true,  {0},          0.0f, GuValPattern::Random, 1);
    run_gu_per32_witness<4, false, true> ("g10_r4_zero_group_cnt2",    4,  5, false, {1, 2},       0.0f, GuValPattern::AllZeroGroup, 2);
    run_gu_per32_witness<8, true,  true> ("g11_r8_sh_split_cnt4_war",  8,  0, false, {0, 2, 5, 7}, 0.0f, GuValPattern::Random, 0);
    run_gu_per32_witness<8, true,  true> ("g12_r8_sh_split_shared_b8", 8, 15, true,  {0},          2.5f, GuValPattern::OutlierAndTinyNeighbor, 1);
    run_gu_per32_witness<8, true,  true> ("g13_r8_odd_n5_shared",      5,  9, true,  {0},          0.0f, GuValPattern::Random, 2);
    run_gu_per32_witness<8, false, false>("g14_r8_nosh_interl_cnt3",   8,  6, false, {1, 4, 7},    0.0f, GuValPattern::Random, 3);
    run_gu_per32_witness<8, true,  true> ("g15_r8_zero_group_shared",  8, 12, true,  {0},          2.5f, GuValPattern::AllZeroGroup, 0);
    run_gu_per32_early_exit();
    std::printf("GU_PER32_ALL_OK count=16\n");
    return 0;
}
'''
    elif mode == "r3_down_e2e":
        main_cpp = r'''
int main() {
    auto rt = std::make_unique<CtaRuntime>(); cta = rt.get();
    // 14 distinct Algorithm G witnesses for DOWN_PER32 & full GU->DOWN end-to-end chain
    run_down_per32_witness<2, true,  true> ("d01_r2_ser_routed_cnt2",    2,  0, false, {0, 1},       DownValPattern::MixedGroups, 0);
    run_down_per32_witness<2, true,  false>("d02_r2_par_shared",         2,  7, true,  {0},          DownValPattern::MixedGroups, 1);
    run_down_per32_witness<2, false, true> ("d03_r2_per512_identity",    2, 15, false, {0, 1},       DownValPattern::UniformScalePer512Equiv, 2);
    run_down_per32_witness<4, true,  true> ("d04_r4_ser_cnt1",           4,  0, false, {2},          DownValPattern::MixedGroups, 0);
    run_down_per32_witness<4, true,  true> ("d05_r4_ser_cnt3_chunk_war", 4,  8, false, {0, 1, 3},    DownValPattern::MixedGroups, 1);
    run_down_per32_witness<4, true,  false>("d06_r4_par_cnt4_chunk_war", 4, 15, false, {0, 1, 2, 3}, DownValPattern::ExtremeSatAndZeros, 2);
    run_down_per32_witness<4, true,  true> ("d07_r4_odd_n3_shared",      3,  4, true,  {0},          DownValPattern::MixedGroups, 3);
    run_down_per32_witness<4, false, true> ("d08_r4_per512_identity",    4,  9, false, {1, 3},       DownValPattern::UniformScalePer512Equiv, 0);
    run_down_per32_witness<8, true,  true> ("d09_r8_ser_cnt4_chunk_war", 8,  0, false, {0, 3, 5, 7}, DownValPattern::ExtremeSatAndZeros, 1);
    run_down_per32_witness<8, true,  false>("d10_r8_par_shared_b8",      8, 15, true,  {0},          DownValPattern::MixedGroups, 2);
    run_down_per32_witness<8, true,  true> ("d11_r8_odd_n5_shared",      5, 11, true,  {0},          DownValPattern::MixedGroups, 3);
    run_end2end_gu_to_down<2>("e12_e2e_r2_routed", 2, {0, 1}, false);
    run_end2end_gu_to_down<4>("e13_e2e_r4_cnt3_routed", 4, {0, 2, 3}, false);
    run_end2end_gu_to_down<8>("e14_e2e_r8_shared", 8, {0}, true);
    std::printf("DOWN_PER32_E2E_ALL_OK count=14\n");
    return 0;
}
'''
    elif mode == "mut_gu_fast":
        main_cpp = r'''
int main() {
    auto rt = std::make_unique<CtaRuntime>(); cta = rt.get();
    run_gu_per32_witness<4, true, true>("mg1_cnt3", 4, 3, false, {0, 1, 3}, 2.5f, GuValPattern::Random, 0);
    run_gu_per32_witness<4, true, true>("mg2_zero", 4, 5, false, {1, 2},    0.0f, GuValPattern::AllZeroGroup, 1);
    std::printf("MUT_GU_OK\n");
    return 0;
}
'''
    elif mode == "mut_down_fast":
        main_cpp = r'''
int main() {
    auto rt = std::make_unique<CtaRuntime>(); cta = rt.get();
    run_down_per32_witness<4, true, true>("md1_ser_cnt3", 4, 2, false, {0, 1, 3}, DownValPattern::MixedGroups, 0);
    run_down_per32_witness<4, true, false>("md2_par_cnt2", 4, 5, false, {1, 2}, DownValPattern::MixedGroups, 1);
    std::printf("MUT_DOWN_OK\n");
    return 0;
}
'''
    else:
        raise ValueError(f"Unknown mode {mode}")

    cpp = FIBER_ENGINE_PRELUDE + "\n" + inst_code + "\n" + body + "\n" + main_cpp
    exe = compile_cached_cpp(cpp, tag)
    return subprocess.run([str(exe)], text=True, capture_output=True)


# =============================================================================
# Section 5: R4 Live Env Gate & Dispatcher CCT Matrix Harness
# =============================================================================

def _build_r4_env_probe(u4_src: str, tag: str) -> pathlib.Path:
    pp = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    env_fn = extract_definition(pp, K_ENV_FN)
    assert env_fn
    cpp = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
        + env_fn
        + '\nint main() { std::printf("VAL=%d\\n", imma_musa_moe_per32_h_enabled() ? 1 : 0); return 0; }\n'
    )
    return compile_cached_cpp(cpp, tag)


def _rewrite_cuda_launches(src: str) -> str:
    """Rewrite `kernel<T1, T2, ...><<<grid, block, smem, st>>>(args)` into mock tracer calls."""
    out: List[str] = []
    pos = 0
    pat = re.compile(r"([A-Za-z_]\w*)\s*(<[^;{}<>]+>)?\s*<<<")
    while True:
        m = pat.search(src, pos)
        if not m:
            out.append(src[pos:])
            break
        out.append(src[pos : m.start()])
        kname = m.group(1)
        targs = m.group(2) or ""
        end_cfg = src.find(">>>", m.end())
        assert end_cfg >= 0, f"Unclosed <<< for {kname}"
        cfg = src[m.end() : end_cfg]
        lp = src.find("(", end_cfg + 3)
        assert lp >= 0
        rp = find_matching_brace(src, lp, "(", ")")
        call_args = src[lp + 1 : rp]
        out.append(f'trace_launch("{kname}", "{targs}", dim3_cfg({cfg}), {call_args})')
        pos = rp + 1
    return "".join(out)


def _run_r4_dispatch_matrix(u4_src: str, tag: str) -> subprocess.CompletedProcess[str]:
    pp = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    try_fn = extract_definition(pp, K_TRY_LAUNCH)
    dedup_fn = extract_definition(pp, K_DEDUP_LAUNCH)
    assert try_fn and dedup_fn

    # Mock env helper by replacing direct call with controllable global in the dispatch harness
    try_rw = _rewrite_cuda_launches(try_fn).replace("imma_musa_moe_per32_h_enabled()", "g_per32_on")
    dedup_rw = _rewrite_cuda_launches(dedup_fn)

    # Check if `try_fn` uses `imma_align16`; provide exact definition
    cpp = r'''
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using cudaStream_t = void*;
enum cudaError_t { cudaSuccess = 0 };
struct dim3 { unsigned x, y, z; explicit constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };

static inline size_t imma_align16(size_t n) noexcept { return (n + 15u) & ~size_t(15u); }

struct ImmaU4ExpertLayer {
    size_t gate_off = 0, up_off = 0, gu_scales_off = 0, gu_wsums_off = 0;
    size_t down_off = 0, d_scales_off = 0, d_wsums_off = 0;
    int n_embd = 2048;
    int n_ff = 512;
};
struct ImmaCompactX { const uint32_t* x_u32 = nullptr; const float* x_scales = nullptr; const uint32_t* x_sums = nullptr; };
struct ImmaU4InlineRoute { const float* rl = nullptr; int n_expert = 256; int32_t* d_ids = nullptr; float* d_wts = nullptr; };
struct ImmaU4DenseMeta { const void* base = nullptr; size_t scales_off = 0, wsums_off = 0; };
struct ImmaU4SharedAppend {
    const ImmaU4DenseMeta* w_down = nullptr;
    float* sh_h_buf = nullptr;
    float* sh_out = nullptr;
    float down_scale = 1.0f;
};

static bool g_per32_on = false;
static bool g_r64_on = false;
static bool g_subr2_on = true;
static bool g_inline_route_on = false;
static bool g_scratch_ok = true;
static unsigned g_r2_layout = 1u;
static unsigned g_subr2_layout = 3u;
alignas(64) static uint8_t g_fake_scratch[65536];

struct LaunchRec {
    std::string kernel;
    std::string targs;
    unsigned gx, gy;
    unsigned bx;
    uintptr_t u32_ptr = 0, sc_ptr = 0, bi_ptr = 0;
};
static std::vector<LaunchRec> g_log;

struct GridCfg { unsigned gx, gy, bx; };
static GridCfg dim3_cfg(dim3 g, int b, size_t, cudaStream_t) { return {g.x, g.y, unsigned(b)}; }
static GridCfg dim3_cfg(unsigned gx, int b, size_t, cudaStream_t) { return {gx, 1u, unsigned(b)}; }

template <typename T>
static void record_if_scratch(LaunchRec& rec, const T& v) {
    if constexpr (std::is_pointer_v<std::decay_t<T>>) {
        using Elem = std::remove_cv_t<std::remove_pointer_t<std::decay_t<T>>>;
        const uintptr_t p = reinterpret_cast<uintptr_t>(v);
        const uintptr_t base = reinterpret_cast<uintptr_t>(g_fake_scratch);
        if (p >= base && p < base + sizeof(g_fake_scratch)) {
            if constexpr (std::is_same_v<Elem, uint32_t>) { if (!rec.u32_ptr) rec.u32_ptr = p; }
            else if constexpr (std::is_same_v<Elem, float>) { if (!rec.sc_ptr) rec.sc_ptr = p; }
            else if constexpr (std::is_same_v<Elem, int32_t>) { if (!rec.bi_ptr) rec.bi_ptr = p; }
        }
    }
}

template <typename... Args>
static void trace_launch(const char* name, const char* targs, GridCfg cfg, Args&&... args) {
    LaunchRec rec{name, targs, cfg.gx, cfg.gy, cfg.bx, 0, 0, 0};
    (record_if_scratch(rec, args), ...);
    g_log.push_back(std::move(rec));
}

static cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
static uint8_t* imma_moe_h_preq_scratch(int, cudaStream_t) noexcept { return g_scratch_ok ? g_fake_scratch : nullptr; }
static bool imma_musa_moe_dedup_down_r64_enabled() noexcept { return g_r64_on; }
static bool imma_musa_moe_per32_down_r64_enabled() noexcept { return false; }
static bool imma_musa_moe_dedup_subr2_enabled() noexcept { return g_subr2_on; }
static bool imma_musa_moe_dedup_inline_route_enabled() noexcept { return g_inline_route_on; }
static unsigned imma_musa_moe_r2_layout() noexcept { return g_r2_layout; }
static unsigned imma_musa_moe_subr2_layout() noexcept { return g_subr2_layout; }

template <int R>
static bool imma_launch_moe_dedup_down_r64(const void* const*, const ImmaU4ExpertLayer&, const int32_t*,
                                           const ImmaU4SharedAppend*, bool, float*, float*, int, int, cudaStream_t) {
    g_log.push_back({"down_r64", "", 1, 1, 256});
    return true;
}
template <int R>
static void imma_launch_moe_dedup_subr2_compute(const void* const*, const ImmaU4ExpertLayer&, const ImmaCompactX&,
                                                const int32_t*, const ImmaU4SharedAppend*, bool, bool,
                                                float*, float*, int, int, int, int, float,
                                                const uint8_t*, size_t, size_t, const uint8_t*, size_t, size_t,
                                                float*, float, float, float, cudaStream_t) {
    g_log.push_back({"legacy_subr2_compute", "", 1, 1, 256});
}
static void imma_launch_moe_dedup_gu_inline_r2(const void* const*, const ImmaU4ExpertLayer&, const ImmaCompactX&,
                                               const ImmaU4InlineRoute*, bool, float*, int, int, int, float,
                                               const uint8_t*, size_t, size_t, const uint8_t*, size_t, size_t,
                                               float*, float, float, float, cudaStream_t, bool = false) {
    g_log.push_back({"legacy_gu_inline_r2", "", 1, 1, 256});
}
static bool imma_maybe_prequant_h512_r2(const float*, const ImmaU4SharedAppend*, bool, int, int, cudaStream_t,
                                        uint32_t** u, float** s, uint32_t** su) noexcept {
    *u = reinterpret_cast<uint32_t*>(g_fake_scratch);
    *s = reinterpret_cast<float*>(g_fake_scratch + 16384);
    *su = reinterpret_cast<uint32_t*>(g_fake_scratch + 20480);
    g_log.push_back({"imma_u4_quant_h512_batch_kernel", "", 1, 1, 128});
    return true;
}

''' + try_rw + "\n" + dedup_rw + r'''

struct CctCase {
    const char* name;
    int R;
    int n;
    bool per32_on;
    bool gu_only;
    int n_ff;
    bool r64_on;
    bool scratch_ok;
    bool append_sh;
    bool run_sh_gu;
    bool do_inline_route;
    bool inline_route_env;
    bool exp_per32;
};

static void check_case(const CctCase& c) {
    g_log.clear();
    g_per32_on = c.per32_on;
    g_r64_on = c.r64_on;
    g_scratch_ok = c.scratch_ok;
    g_inline_route_on = c.inline_route_env;

    ImmaU4ExpertLayer info{};
    info.n_ff = c.n_ff;
    info.n_embd = 2048;
    ImmaCompactX cx{};
    ImmaU4InlineRoute ir{};
    ImmaU4DenseMeta sh_dn{};
    float dummy_f = 0.0f;
    uint8_t dummy_u8 = 0u;
    int32_t dummy_ids[64]{};
    const void* slots[16]{};
    ImmaU4SharedAppend sha{&sh_dn, &dummy_f, &dummy_f, 1.0f};
    const int rr = c.n * 8;

    auto dispatch = [&](auto tag) {
        constexpr int RV = decltype(tag)::value;
        imma_launch_moe_dedup_rN<RV>(
            slots, info, cx, dummy_ids, &ir, c.do_inline_route,
            c.append_sh ? &sha : nullptr, c.append_sh, c.run_sh_gu,
            &dummy_f, &dummy_f, c.n, rr, 0.0f,
            &dummy_u8, 0, 0, &dummy_u8, 0, 0,
            &dummy_f, 0.0f, 1.0f, 1.0f, nullptr, c.gu_only);
    };
    if (c.R == 2) dispatch(std::integral_constant<int, 2>{});
    else if (c.R == 4) dispatch(std::integral_constant<int, 4>{});
    else dispatch(std::integral_constant<int, 8>{});

    bool saw_gu_p32 = false, saw_dn_p32 = false, saw_q512 = false, saw_rt = false;
    unsigned gu_gy = 0, dn_gy = 0;
    int idx_rt = -1, idx_gu = -1, idx_dn = -1;
    LaunchRec gu_rec{}, dn_rec{};
    for (int i = 0; i < int(g_log.size()); ++i) {
        const auto& r = g_log[size_t(i)];
        if (r.kernel == "imma_u4_route_top8_batch_kernel") { saw_rt = true; idx_rt = i; }
        if (r.kernel == "imma_u4_moe_decode_gu_sk2_dedup_per32_rN_256_kernel") { saw_gu_p32 = true; idx_gu = i; gu_gy = r.gy; gu_rec = r; }
        if (r.kernel == "imma_u4_moe_decode_down_fw256_dedup_per32_rN_kernel") { saw_dn_p32 = true; idx_dn = i; dn_gy = r.gy; dn_rec = r; }
        if (r.kernel == "imma_u4_quant_h512_batch_kernel") saw_q512 = true;
    }

    auto fail = [&](const std::string& msg) {
        std::ostringstream os;
        os << "R4_DISPATCH_MISMATCH [" << c.name << "]: " << msg << " (log=";
        for (const auto& r : g_log) os << r.kernel << ",";
        os << ")";
        throw std::runtime_error(os.str());
    };

    if (c.exp_per32) {
        if (!saw_gu_p32 || !saw_dn_p32) fail("expected BOTH gu_per32 and down_per32");
        if (saw_q512) fail("Per-32 path must NEVER launch quant_h512_batch");
        if (idx_gu >= idx_dn) fail("gu_per32 must precede down_per32");
        if (c.do_inline_route && !(saw_rt && idx_rt < idx_gu)) fail("route_top8 must precede gu_per32");
        const unsigned sh_slots = unsigned((c.n + 1) >> 1);
        const unsigned exp_gu_y = unsigned(rr) + (c.run_sh_gu ? sh_slots : 0u);
        const unsigned exp_dn_y = unsigned(rr) + (c.append_sh ? sh_slots : 0u);
        if (gu_gy != exp_gu_y) fail("gu_per32 grid.y mismatch");
        if (dn_gy != exp_dn_y) fail("down_per32 grid.y mismatch");
        // Verify disjoint 64 KiB scratch partitioning for exact tot_h (catches missing shared rows in tot_h!)
        const size_t exp_tot_h = size_t(rr + ((c.run_sh_gu || c.append_sh) ? c.n : 0));
        const size_t need_u32 = exp_tot_h * 128u * sizeof(uint32_t);
        const size_t need_sc  = exp_tot_h * 16u * sizeof(float);
        const size_t need_bi  = exp_tot_h * 16u * sizeof(int32_t);
        const uintptr_t sbase = reinterpret_cast<uintptr_t>(g_fake_scratch);
        if (gu_rec.u32_ptr != dn_rec.u32_ptr || gu_rec.sc_ptr != dn_rec.sc_ptr || gu_rec.bi_ptr != dn_rec.bi_ptr) {
            fail("gu_per32 and down_per32 received mismatched scratch pointers");
        }
        if (gu_rec.u32_ptr != sbase ||
            gu_rec.sc_ptr < gu_rec.u32_ptr + need_u32 ||
            gu_rec.bi_ptr < gu_rec.sc_ptr + need_sc ||
            gu_rec.bi_ptr + need_bi > sbase + sizeof(g_fake_scratch)) {
            fail("scratch partition overlaps or overflows 64 KiB for tot_h");
        }
    } else {
        if (saw_gu_p32 || saw_dn_p32) fail("must NOT launch Per-32 when guard fails");
    }
}

int main() {
    // Verify exact 64 KiB boundary math for B=8 (tot_h = 64 + 8 = 72)
    const size_t tot_h_b8 = 72u;
    const size_t bytes_b8 = imma_align16(tot_h_b8 * 128u * 4u)
                          + imma_align16(tot_h_b8 * 16u * 4u)
                          + imma_align16(tot_h_b8 * 16u * 4u);
    if (bytes_b8 != 46080u || bytes_b8 > (64u << 10)) {
        throw std::runtime_error("R4_B8_SCRATCH_MATH_ERROR");
    }

    const CctCase cases[] = {
        // Positive witnesses across R in {2, 4, 8}, shared/routed, with/without route_top8
        {"c01_r2_on_sh_route",      2, 2, true,  false, 512, false, true,  true,  true,  true,  false, true},
        {"c02_r2_on_nosh_noroute",  2, 2, true,  false, 512, false, true,  false, false, false, false, true},
        {"c03_r4_on_sh_route",      4, 4, true,  false, 512, false, true,  true,  true,  true,  false, true},
        {"c04a_r4_run_sh_gu_only",  4, 3, true,  false, 512, false, true,  false, true,  false, false, true},
        {"c04b_r4_append_noshgu",   4, 3, true,  false, 512, false, true,  true,  false, false, false, false},
        {"c05_r8_on_sh_b8_max72",   8, 8, true,  false, 512, false, true,  true,  true,  true,  false, true},
        {"c06_r8_on_nosh_b8",       8, 8, true,  false, 512, false, true,  false, false, false, false, true},
        // Single-gate fail-closed negative witnesses (each isolates exactly one rejection condition)
        {"c07_off_r4",              4, 4, false, false, 512, false, true,  true,  true,  true,  false, false},
        {"c08_off_r2",              2, 2, false, false, 512, false, true,  true,  true,  true,  false, false},
        {"c09_gu_only_r2",          2, 2, true,  true,  512, false, true,  true,  true,  false, false, false},
        {"c10_gu_only_r4",          4, 4, true,  true,  512, false, true,  true,  true,  false, false, false},
        {"c11_nff_256_mismatch",    4, 4, true,  false, 256, false, true,  true,  true,  true,  false, false},
        {"c12_r64_overrides_per32", 4, 4, true,  false, 512, true,  true,  true,  true,  true,  false, false},
        {"c13_null_scratch_r4",     4, 4, true,  false, 512, false, false, true,  true,  true,  false, false},
        {"c14_null_scratch_r2",     2, 2, true,  false, 512, false, false, true,  true,  false, false, false},
        {"c15_r2_inline_route_env", 2, 2, true,  false, 512, false, true,  true,  true,  true,  true,  false},
        {"c16_r8_nff_1024_reject",  8, 8, true,  false, 1024,false, true,  true,  true,  false, false, false},
    };
    for (const auto& c : cases) check_case(c);
    std::printf("R4_DISPATCH_CCT_ALL_OK count=17\n");
    return 0;
}
'''
    exe = compile_cached_cpp(cpp, tag)
    return subprocess.run([str(exe)], text=True, capture_output=True)


# =============================================================================
# Section 6: R5 Adversarial Single-Fault Mutants (16 Surgical Mutants)
# =============================================================================

def _mutate_once(src: str, pattern: str, repl: str, label: str, regex: bool = False) -> str:
    if regex:
        out, n = re.subn(pattern, repl, src, count=1, flags=re.DOTALL)
        if n != 1:
            raise AssertionError(f"Mutant {label} regex matched {n} times (expected 1): {pattern}")
        return out
    cnt = src.count(pattern)
    if cnt != 1:
        raise AssertionError(f"Mutant {label} literal matched {cnt} times (expected 1): {pattern!r}")
    return src.replace(pattern, repl, 1)


def _mutate_inside(src: str, fn_name: str, mut_fn: Callable[[str], str], label: str) -> str:
    fn = extract_definition(src, fn_name, required=True)
    assert fn is not None
    mutated_fn = mut_fn(fn)
    if mutated_fn == fn:
        raise AssertionError(f"Mutant {label} produced no change inside {fn_name}")
    idx = src.find(fn)
    assert idx >= 0
    return src[:idx] + mutated_fn + src[idx + len(fn) :]


# =============================================================================
# Section 7: unittest Suite
# =============================================================================

class TestWaveX10B1MoePer32(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.u4_src = U4_SRC_PATH.read_text(encoding="utf-8")

    def test_r1_per32_static_smem_zero_shfl_and_switch(self) -> None:
        errs = audit_r1_per32_static(self.u4_src)
        self.assertEqual(errs, [], f"R1 static/SMEM/switch violations:\n" + "\n".join(f"  [{c}] {m}" for c, m in errs))

    def test_r2_gu_per32_256t_exact_quant_and_guarded_smem(self) -> None:
        res = _run_per32_live_suite(self.u4_src, "r2_gu", "x10b1_r2_gu_live")
        self.assertEqual(res.returncode, 0, f"R2 GU_PER32 live failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        self.assertIn("GU_PER32_ALL_OK count=16", res.stdout)

    def test_r3_down_per32_256t_exact_dot_and_end2end(self) -> None:
        res = _run_per32_live_suite(self.u4_src, "r3_down_e2e", "x10b1_r3_down_e2e_live")
        self.assertEqual(res.returncode, 0, f"R3 DOWN_PER32/E2E live failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        self.assertIn("DOWN_PER32_E2E_ALL_OK count=14", res.stdout)

    def test_r4_dispatch_and_env_cct_matrix(self) -> None:
        # Part A: Subprocess test of HERD_MUSA_MOE_PER32_H across all 8 valid/invalid inputs
        env_exe = _build_r4_env_probe(self.u4_src, "x10b1_r4_env_probe")
        env_cases: Sequence[Tuple[str, Optional[str], Optional[int]]] = (
            ("unset", None, 0),
            ("empty", "", 0),
            ("zero", "0", 0),
            ("one", "1", 1),
            ("invalid_2", "2", None),
            ("invalid_yes", "yes", None),
            ("invalid_01", "01", None),
            ("invalid_true", "true", None),
        )
        for label, val, exp in env_cases:
            with self.subTest(env_case=label):
                env = os.environ.copy()
                if val is None:
                    env.pop("HERD_MUSA_MOE_PER32_H", None)
                else:
                    env["HERD_MUSA_MOE_PER32_H"] = val
                r = subprocess.run([str(env_exe)], env=env, text=True, capture_output=True)
                if exp is not None:
                    self.assertEqual(r.returncode, 0, f"[{label}] unexpected crash: {r.stderr}")
                    self.assertIn(f"VAL={exp}", r.stdout, f"[{label}] wrong bool: {r.stdout}")
                else:
                    self.assertNotEqual(r.returncode, 0, f"[{label}] invalid env did NOT abort (stdout={r.stdout!r})")
                    self.assertTrue(len(r.stderr.strip()) > 0, f"[{label}] invalid env aborted without stderr diagnostic")

        # Part B: 17-case CCT dispatch & 64 KiB boundary matrix
        res = _run_r4_dispatch_matrix(self.u4_src, "x10b1_r4_dispatch_cct")
        self.assertEqual(res.returncode, 0, f"R4 dispatch matrix failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        self.assertIn("R4_DISPATCH_CCT_ALL_OK count=17", res.stdout)

    def test_r5_adversarial_single_fault_mutants(self) -> None:
        # First confirm clean baseline is green so mutant kills are never masked by pre-existing RED
        base_errs = audit_r1_per32_static(self.u4_src)
        self.assertEqual(base_errs, [], f"Baseline R1 failed before R5 mutant checks: {base_errs}")

        killed: List[str] = []

        def expect_r1_kill(mid: str, mut_src: str, exp_code_sub: str) -> None:
            errs = audit_r1_per32_static(mut_src)
            codes = [c for c, _ in errs]
            self.assertTrue(
                any(exp_code_sub in c for c in codes),
                f"Mutant {mid} SURVIVED R1 (expected {exp_code_sub}, got {errs})",
            )
            killed.append(f"{mid}->R1:{codes[0]}")

        def expect_live_kill(mid: str, mut_src: str, mode: str, exp_msg_sub: str) -> None:
            res = _run_per32_live_suite(mut_src, mode, f"x10b1_mut_{mid.lower()}")
            self.assertNotEqual(res.returncode, 0, f"Mutant {mid} SURVIVED live {mode} (stdout={res.stdout!r})")
            comb = res.stdout + "\n" + res.stderr
            self.assertIn(exp_msg_sub, comb, f"Mutant {mid} failed with wrong reason:\n{comb}")
            killed.append(f"{mid}->LIVE:{exp_msg_sub}")

        # M01: Drop sm.p32.hf write -> tid<n_q amax-read RAW __syncthreads() in gu_per32!
        m01 = _mutate_inside(
            self.u4_src,
            K_GU_PER32,
            lambda fn: _mutate_once(
                fn,
                r"(if\s*\(\s*half\s*==\s*0\s*&&\s*k4\s*==\s*0\s*\)\s*\{[^}]*\bhf\b[^}]*\}\s*)__syncthreads\s*\(\s*\)\s*;",
                r"\1/*M01_DROP_HF_RAW_SYNC*/",
                "M01_gu_hf_raw_sync",
                regex=True,
            ),
            "M01_gu_hf_raw_sync",
        )
        expect_live_kill("M01", m01, "mut_gu_fast", "SMEM_")

        # M02: Drop inter-chunk WAR __syncthreads() at bottom of gu_per32 off loop
        m02 = _mutate_inside(
            self.u4_src,
            K_GU_PER32,
            lambda fn: _mutate_once(
                fn,
                r"if\s*\(\s*off\s*\+\s*kSubR\s*<\s*cnt\s*\)\s*__syncthreads\s*\(\s*\)\s*;",
                "/*M02_DROP_CHUNK_WAR*/",
                "M02",
                regex=True,
            ),
            "M02_gu_chunk_war_sync",
        )
        expect_live_kill("M02", m02, "mut_gu_fast", "SMEM_")

        # M03: Zero-group shortcut writes 0u instead of 0x80808080u
        m03 = _mutate_inside(
            self.u4_src,
            K_GU_PER32,
            lambda fn: _mutate_once(fn, "0x80808080u", "0u", "M03"),
            "M03_gu_zero_group_0u",
        )
        expect_live_kill("M03", m03, "mut_gu_fast", "GU_PER32_ZERO_GROUP_MISMATCH")

        # M04: Sign-flip h_bi formula: (hsu << 3) - 32768u instead of 32768u - (hsu << 3)
        m04 = _mutate_inside(
            self.u4_src,
            K_GU_PER32,
            lambda fn: _mutate_once(
                fn,
                r"32768u?\s*-\s*\(\s*(\w+)\s*<<\s*3\s*\)",
                r"(\1 << 3) - 32768u",
                "M04",
                regex=True,
            ),
            "M04_gu_hbi_sign_flip",
        )
        expect_live_kill("M04", m04, "mut_gu_fast", "GU_PER32_HBI_MISMATCH")

        # M05: Shrink kTiWords in gu_per32 to R * 8 -> R=2 s_ti_u static_assert explodes!
        m05 = _mutate_inside(
            self.u4_src,
            K_GU_PER32,
            lambda fn: _mutate_once(
                fn,
                r"constexpr\s+int\s+kTiWords\s*=\s*[^;]+;",
                "constexpr int kTiWords = R * 8;",
                "M05",
                regex=True,
            ),
            "M05_gu_ktiwords_r2_overflow",
        )
        expect_r1_kill("M05", m05, "R1_GU_SMEM_PROBE_FAIL")

        # M06: Drop (lane_k4 == 0) guard in down_per32 so s_hbi is added 4x across k4 lanes!
        m06 = _mutate_inside(
            self.u4_src,
            K_DOWN_PER32,
            lambda fn: _mutate_once(
                fn,
                r"\(\s*(?:lane_)?k4\s*==\s*0\s*\)\s*\?\s*(s_hbi\[[^\]]+\]\[[^\]]+\])\s*:\s*0",
                r"\1",
                "M06",
                regex=True,
            ),
            "M06_down_hbi_4x_no_k4_guard",
        )
        expect_live_kill("M06", m06, "mut_down_fast", "DOWN_PER32_MISMATCH")

        # M07: Wrong weight-sum shift wsu_g << 6 instead of << 7 in down_per32
        m07 = _mutate_inside(
            self.u4_src,
            K_DOWN_PER32,
            lambda fn: _mutate_once(fn, "wsu_g << 7", "wsu_g << 6", "M07"),
            "M07_down_wsu_shift6",
        )
        expect_live_kill("M07", m07, "mut_down_fast", "DOWN_PER32_MISMATCH")

        # M08: Corrupt Per-32 group mapping in down_per32 (`+ 1` -> `+ 0` on w.y beat)
        m08 = _mutate_inside(
            self.u4_src,
            K_DOWN_PER32,
            lambda fn: _mutate_once(
                fn,
                r"(step_w\s*\(\s*\w+\.y\s*,\s*8\s*,\s*[^)]*?\+\s*)1(\s*\))",
                r"\g<1>0\2",
                "M08",
                regex=True,
            ),
            "M08_down_wrong_group_idx",
        )
        expect_live_kill("M08", m08, "mut_down_fast", "DOWN_PER32_MISMATCH")

        # M09: Drop tile==1 leading WAR __syncthreads() before overwriting sh[] in down_per32
        m09 = _mutate_inside(
            self.u4_src,
            K_DOWN_PER32,
            lambda fn: _mutate_once(
                fn,
                r"(if\s*\(\s*tile\s*==\s*1\s*\)\s*\{\s*(?://[^\n]*\n\s*)*)__syncthreads\s*\(\s*\)\s*;",
                r"\1/*M09_DROP_TILE1_WAR*/",
                "M09",
                regex=True,
            ),
            "M09_down_tile1_war_sync",
        )
        expect_live_kill("M09", m09, "mut_down_fast", "SMEM_")

        # M10: Drop post-load RAW __syncthreads() after filling sh/s_hsc/s_hbi in down_per32!
        m10 = _mutate_inside(
            self.u4_src,
            K_DOWN_PER32,
            lambda fn: _mutate_once(
                fn,
                r"(s_hbi\s*\[\s*1\s*\]\s*\[\s*g\s*\][^}]*\}\s*\}\s*)__syncthreads\s*\(\s*\)\s*;",
                r"\1/*M10_DROP_LOAD_RAW_SYNC*/",
                "M10_down_load_raw_sync",
                regex=True,
            ),
            "M10_down_load_raw_sync",
        )
        expect_live_kill("M10", m10, "mut_down_fast", "SMEM_")

        # M11: Strip 2 mid-block asm fences from down_per32
        def _strip_2_asm(fn: str) -> str:
            out, n = MID_MEM_ASM_RE.subn("/*M11_STRIP_ASM*/", fn, count=2)
            assert n == 2, f"Expected >=2 mid-block asm in down_per32, stripped {n}"
            return out

        m11 = _mutate_inside(self.u4_src, K_DOWN_PER32, _strip_2_asm, "M11_down_strip_mid_asm")
        expect_r1_kill("M11", m11, "R1_DOWN_MID_ASM_LT3")

        # M12: Inject forbidden __shfl_xor_sync into down_per32
        m12 = _mutate_inside(
            self.u4_src,
            K_DOWN_PER32,
            lambda fn: _mutate_once(
                fn,
                "const int tid = int(threadIdx.x);",
                "const int tid = int(threadIdx.x); (void)__shfl_xor_sync(0xffffffffu, tid, 1);",
                "M12",
            ),
            "M12_down_inject_shfl",
        )
        expect_r1_kill("M12", m12, "R1_DOWN_SHFL_FORBIDDEN")

        # M13: Replace std::abort() in env gate with silent `return false;`
        m13 = _mutate_inside(
            self.u4_src,
            K_ENV_FN,
            lambda fn: _mutate_once(fn, r"std::abort\s*\(\s*\)\s*;", "return false;", "M13", regex=True),
            "M13_env_no_abort",
        )
        expect_r1_kill("M13", m13, "R1_ENV_NOT_FAIL_CLOSED")
        env_m13 = _build_r4_env_probe(m13, "x10b1_mut_m13_env")
        env = os.environ.copy()
        env["HERD_MUSA_MOE_PER32_H"] = "2"
        r13 = subprocess.run([str(env_m13)], env=env, text=True, capture_output=True)
        self.assertEqual(r13.returncode, 0, "Sanity: M13 mutant should fail to abort")

        # M14: Remove `gu_only` guard inside imma_try_launch_moe_dedup_per32 body
        m14 = _mutate_inside(
            self.u4_src,
            K_TRY_LAUNCH,
            lambda fn: _mutate_once(fn, r"if\s*\(\s*gu_only\s*\|\|", "if (false || /*M14_NO_GU_ONLY*/", "M14", regex=True),
            "M14_try_drop_gu_only",
        )
        r14 = _run_r4_dispatch_matrix(m14, "x10b1_mut_m14_dispatch")
        self.assertNotEqual(r14.returncode, 0, "Mutant M14 SURVIVED R4 dispatch matrix!")
        self.assertIn("R4_DISPATCH_MISMATCH", r14.stderr + r14.stdout)
        killed.append("M14->R4:gu_only")

        # M15: Drop shared rows from `tot_h` in imma_try_launch_moe_dedup_per32 (bypasses 64 KiB guard!)
        m15 = _mutate_inside(
            self.u4_src,
            K_TRY_LAUNCH,
            lambda fn: _mutate_once(
                fn,
                r"const\s+int\s+tot_h\s*=\s*rr\s*\+\s*[^;]+;",
                "const int tot_h = rr; /*M15_DROP_SH_TOTH*/",
                "M15",
                regex=True,
            ),
            "M15_try_drop_shared_toth",
        )
        r15 = _run_r4_dispatch_matrix(m15, "x10b1_mut_m15_dispatch")
        self.assertNotEqual(r15.returncode, 0, "Mutant M15 SURVIVED R4 64 KiB boundary check!")
        self.assertIn("R4_DISPATCH_MISMATCH", r15.stderr + r15.stdout)
        killed.append("M15->R4:tot_h_64k")

        # M16: Drop first __syncthreads() in u4_reduce4_f32_smem128 (RAW race!)
        m16 = _mutate_inside(
            self.u4_src,
            K_RED_F32,
            lambda fn: _mutate_once(
                fn,
                r"(red\.f\s*\[\s*tid\s*>>\s*1\s*\]\s*=\s*v\s*;\s*)__syncthreads\s*\(\s*\)\s*;",
                r"\1/*M16_DROP_RED_SYNC*/",
                "M16",
                regex=True,
            ),
            "M16_red_f32_drop_sync",
        )
        expect_live_kill("M16", m16, "mut_down_fast", "SMEM_")

        self.assertEqual(len(killed), 16, f"Expected 16 killed mutants, got {len(killed)}: {killed}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
