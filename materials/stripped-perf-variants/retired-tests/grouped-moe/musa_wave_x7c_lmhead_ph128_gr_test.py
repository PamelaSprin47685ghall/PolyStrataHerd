#!/usr/bin/env python3
"""Adversarial TDD Acceptance Suite for Wave X7-C + X7-B3.

Covers five ordered contracts (Constrained Combinatorial Testing + Algorithm G axes):
  - R1_LMHEAD_VGPR_SMEM_0ULP (`features/grouped-moe/src/imma_u4_experts.hip`):
      * `imma_u3_g256_dense_r1_inline_f32_argmax_kernel`: replaces legacy `u3_g256_gemv_r1`
        with `u3_stream128_u4_rN<1, 512>` + nested `#pragma unroll 1` + in-loop `w_meta` +
        union-reused 32 B `rw` parking `[xsc, b64, logical_n_out]` after quant + `+R` LICM
        barrier; static SMEM <= 2,200 B; 0-shfl + native SFU `expf_fast`.
      * `imma_u3_g256_dense_rN_argmax_kernel<R, INLINE_F32>`: adds `s_ep[8]` inside 32 B `rw`
        union (+0 B SMEM; R=2 <= 2,208 B, R=4 <= 2,304 B), parks `[4..7]` AFTER quant/load
        (byte-disjoint from `s_wmax[0..3]`), preserves `m2_o20`/`x2_lmhead` anchors.
      * `imma_u3_g256_dense_rN_argmax_range_kernel<R>`: parks scalars in `s_ep[6]` after load
        (R=2 <= 2,208 B, R=4 <= 2,304 B), reads + `+R` before `emit_row`.
      * Live 256-Fiber Byte-Level Guarded-SMEM 0-ULP witness on all 3 live kernels across
        tail-block, all-zero, exact tie-break, NaN, `-20.0f` cutoff, partial `rem < R`, and
        nonzero `block_start`.
  - R2_PERHEAD128_WO_SMEM_0ULP (`features/grouped-moe/src/imma_u4_experts.hip`):
      * `imma_u4_c64_perhead128_256cta_rN_kernel<R>`: static SMEM <= 2,500 B (`s_hsc[16]` +
        `s_hbi[16]` + `s_ep` = 2,192 B), 0-shfl/0-ballot/0-atomic/0-LMEM/0-`w_sums[`,
        `load_chunk` preloads `s_hsc`/`s_hbi` with `ri < rows` guard, K-loop has ZERO direct
        `h_scale[`/`h_bias[` loads, ZERO `r_base < rows` branches, 0 compute barriers,
        <= 2 barriers in `if (p + 1 < n_passes)`.
      * Live 256-Fiber Byte-Level Guarded-SMEM + `mprotect(PROT_NONE)` MMU Tail-Guard on
        `x_u32`, `h_scale`, `h_bias`, `y` across `R in {2, 4, 8}`, partial `rows < R`,
        `n_in in {2048, 4096}`, and non-multiple-of-8 `logical_n_out`.
  - R3_GR_PREP_NO_SWM_2DEEP_0ULP (`features/grouped-moe/src/imma_repack.hip`):
      * `imma_gr_prep_norm_quant_kernel<DO_MOE, WRITE_PREV, WRITE_R_INPLACE>`: removes
        `__shared__ float s_wm[16]` & its barrier, strictly preserves `rbuf` union declaration
        (cdm9g compat), uses 2-deep `d_exp` prefetch with strict serial `k=0..n_used-1` FMA.
      * Live 256-Fiber Byte-Level Guarded-SMEM + MMU Tail-Guard on `d_exp` and `w_moe` across
        `n_used in {0, 1, 2, 7, 8}`, `WRITE_R_INPLACE in {false, true}`, non-associative floats
        (exposing dual-accumulator 1-ULP cheating), verifying 0-ULP on all 6 outputs & <= 4
        dynamic barriers.
  - R4_DEFAULT_SWITCHES_CCT:
      * `HERD_MUSA_MULSIG_128CTA` live host env probe: unset/"" -> 4, "4" -> 4, "2" -> 2, "0" -> 0.
      * `calc_fp16_split_count` live C++20 probe (`features/turboquant-kv/src/qsa_fp16_musa.hip`):
        `bound <= 64 -> 1`, `65..2560 -> step-32` (`1280 -> 40`, `2051 -> 64`), `> 2560 -> step-64`
        (preserving `/ 64 + 1` & token/kv_head independence), explicit env override intact.
  - R5_ADVERSARIAL_MUTANTS_SELF_CHECK:
      * Synthetic golden fixtures pass all static + live checks; 10 single-fault mutants
        (including union overlap, pre-quant park, K-loop direct h_scale, missing `ri < rows`
        MMU SIGSEGV, missing SMEM RAW barrier, `d_exp[n_used]` prefetch MMU SIGSEGV,
        dual-accumulator FMA 1-ULP drift, broken `rbuf` union, stale `bound<=512`, stale
        `mulsig_128cta=2`) are all killed cleanly.

Zero remote GPU required; compiles and executes locally with host g++ (C++20).
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
U4_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
QSA_FP16_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "qsa_fp16_musa.hip"

K_R1_INLINE = "imma_u3_g256_dense_r1_inline_f32_argmax_kernel"
K_RN_ARGMAX = "imma_u3_g256_dense_rN_argmax_kernel"
K_RN_RANGE = "imma_u3_g256_dense_rN_argmax_range_kernel"
K_PH128 = "imma_u4_c64_perhead128_256cta_rN_kernel"
K_GR_PREP = "imma_gr_prep_norm_quant_kernel"

ORDERED_REQS = (
    "R1_LMHEAD_VGPR_SMEM_0ULP",
    "R2_PERHEAD128_WO_SMEM_0ULP",
    "R3_GR_PREP_NO_SWM_2DEEP_0ULP",
    "R4_DEFAULT_SWITCHES_CCT",
    "R5_ADVERSARIAL_MUTANTS_SELF_CHECK",
)

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x7c_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Section 1: Preprocessor Slicing, AST Extraction, SMEM Measurement & Build
# =============================================================================

MUSA_DEV_MACROS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": 1,
    "__MUSACC__": 1,
    "__MUSA_ARCH__": 210,
    "__CUDACC__": 1,
    "__HIPCC__": None,
    "__CUDA_ARCH__": 610,
}

ANY_SHFL_RE = re.compile(r"\b__shfl(?:_xor|_down|_up)?(?:_sync)?\b")
BALLOT_RE = re.compile(r"\b(?:__ballot_sync|__ballot|__all_sync|__any_sync)\b")
ATOMIC_RE = re.compile(r"\batomic(?:Add|Sub|Or|And|Xor|Min|Max|CAS|Exch|Inc|Dec)\s*\(")
RBUF_UNION_RE = re.compile(
    r"__shared__\s+union\s*\{\s*float\s+wmax\s*\[\s*8\s*\]\s*;\s*uint32_t\s+wsum\s*\[\s*8\s*\]\s*;\s*\}\s*rbuf\s*;"
)


def strip_comments(src: str) -> str:
    """Strip C/C++ comments while preserving string literals and newlines."""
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


def _eval_pp_expr(expr: str, macros: Dict[str, Optional[int]]) -> bool:
    s = expr.strip()

    def repl_defined(m: re.Match) -> str:
        name = m.group(1) or m.group(2)
        return "1" if macros.get(name) is not None else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, s)

    def repl_ident(m: re.Match) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        val = macros.get(tok)
        return str(val if val is not None else 0)

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, s)
    s = s.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
    s = re.sub(r"\bnot\s*=", "!=", s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_view(src: str, macros: Dict[str, Optional[int]]) -> str:
    """Resolve #if/#ifdef/#ifndef/#elif/#else/#endif under `macros`."""
    lines = src.splitlines(keepends=True)
    out: List[str] = []
    stack: List[Tuple[bool, bool, bool]] = []
    for ln in lines:
        s = ln.lstrip()
        if s.startswith("#"):
            m_if = re.match(r"#\s*(ifdef|ifndef|if)\b(.*)", s)
            m_elif = re.match(r"#\s*elif\b(.*)", s)
            m_else = re.match(r"#\s*else\b", s)
            m_end = re.match(r"#\s*endif\b", s)
            parent = all(a for _, a, _ in stack)
            if m_if:
                kind, rest = m_if.group(1), m_if.group(2).strip()
                if kind == "ifdef":
                    cond = macros.get(rest.split()[0]) is not None
                elif kind == "ifndef":
                    cond = macros.get(rest.split()[0]) is None
                else:
                    cond = _eval_pp_expr(rest, macros)
                active = parent and cond
                stack.append((parent, active, active))
                out.append("\n")
                continue
            if m_elif and stack:
                p_act, _, matched = stack.pop()
                cond = _eval_pp_expr(m_elif.group(1), macros)
                active = p_act and (not matched) and cond
                stack.append((p_act, active, matched or active))
                out.append("\n")
                continue
            if m_else and stack:
                p_act, _, matched = stack.pop()
                active = p_act and (not matched)
                stack.append((p_act, active, True))
                out.append("\n")
                continue
            if m_end and stack:
                stack.pop()
                out.append("\n")
                continue
        if all(a for _, a, _ in stack):
            out.append(ln)
        else:
            out.append("\n")
    return "".join(out)


def find_matching_brace(src: str, open_pos: int) -> int:
    depth = 0
    i, n = open_pos, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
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
    raise ValueError(f"Unmatched brace at {open_pos}")


def extract_definition(src: str, name: str, required: bool = True) -> Optional[str]:
    """Extract full C++ function or template function definition by name."""
    pat = re.compile(rf"(?<!\w){re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        # Find matching ')' of parameter list
        i = m.end() - 1
        depth = 0
        while i < len(src):
            if src[i] == "(":
                depth += 1
            elif src[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if i >= len(src):
            continue
        j = i + 1
        while j < len(src) and src[j] in " \t\r\n":
            j += 1
        if src[j:j + 8] == "noexcept":
            j += 8
            while j < len(src) and src[j] in " \t\r\n":
                j += 1
        if j >= len(src) or src[j] != "{":
            continue
        # Walk backwards to capture return type, qualifiers, template<...>
        ls = src.rfind("\n", 0, m.start()) + 1
        # Include preceding signature/template lines
        cur = ls
        for _ in range(8):
            prev_end = cur - 1
            if prev_end <= 0:
                break
            prev_start = src.rfind("\n", 0, prev_end) + 1
            prev_line = src[prev_start:prev_end].strip()
            if not prev_line or prev_line.startswith("//"):
                break
            if any(
                prev_line.startswith(k)
                for k in ("template", "__global__", "__device__", "static ", "inline ", "void ", "float ", "int ", "uint")
            ) or "__launch_bounds__" in prev_line or "__forceinline__" in prev_line:
                cur = prev_start
                if prev_line.startswith("template"):
                    break
            else:
                break
        # Reject call-sites inside another statement (inspect only the same line before `name(`)
        same_line_prefix = src[ls:m.start()].strip()
        if any(tok in same_line_prefix for tok in ("return", "=", "->", ".", "if ", "for ", "while ")):
            continue
        close_pos = find_matching_brace(src, j)
        return src[cur:close_pos + 1]
    if required:
        raise ValueError(f"Definition not found: {name}")
    return None


def find_local_stack_arrays(fn_src: str) -> List[str]:
    """Detect non-__shared__, non-constexpr local C-arrays that risk MP21 LMEM spills."""
    body_start = fn_src.find("{")
    if body_start < 0:
        return []
    body = fn_src[body_start + 1:-1]
    # Remove __shared__ blocks (including union/struct definitions)
    cleaned = []
    i = 0
    while i < len(body):
        m = re.search(r"\b__shared__\b", body[i:])
        if not m:
            cleaned.append(body[i:])
            break
        cleaned.append(body[i:i + m.start()])
        j = i + m.end()
        brace = 0
        while j < len(body):
            if body[j] == "{":
                brace += 1
            elif body[j] == "}":
                brace -= 1
            elif body[j] == ";" and brace == 0:
                j += 1
                break
            j += 1
        i = j
    body_no_sh = "".join(cleaned)
    found: List[str] = []
    arr_re = re.compile(
        r"(?:^|[;{}])\s*(?:const\s+)?(?:volatile\s+)?"
        r"(?:float|double|int|int32_t|int64_t|uint8_t|uint16_t|uint32_t|uint64_t|unsigned\s+int|char|uint4|float4|uint2)\s+"
        r"([A-Za-z_]\w*)\s*\[[^\]]+\]\s*[;=]"
    )
    for m in arr_re.finditer(body_no_sh):
        ctx = body_no_sh[max(0, m.start() - 32):m.start()]
        if "static" in ctx or "constexpr" in ctx:
            continue
        found.append(m.group(1))
    return found


def compile_cached_cpp(cpp_src: str, tag: str) -> pathlib.Path:
    digest = hashlib.sha256(cpp_src.encode("utf-8")).hexdigest()[:16]
    exe = BUILD_CACHE / f"{tag}_{digest}"
    if exe.exists():
        return exe
    cpp_path = BUILD_CACHE / f"{tag}_{digest}.cpp"
    tmp_exe = BUILD_CACHE / f"{tag}_{digest}.tmp.{os.getpid()}"
    cpp_path.write_text(cpp_src, encoding="utf-8")
    res = subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-ffp-contract=off",
            "-fno-strict-aliasing",
            "-Wno-unused-function",
            "-Wno-unused-variable",
            "-Wno-unused-parameter",
            str(cpp_path),
            "-o",
            str(tmp_exe),
        ],
        text=True,
        capture_output=True,
        timeout=45,
    )
    if res.returncode != 0:
        raise AssertionError(f"g++ compile failed for {tag} ({cpp_path}):\n{res.stderr}")
    os.replace(tmp_exe, exe)
    return exe


def extract_shared_decls(fn_src: str) -> List[str]:
    """Extract all top-level `__shared__ ...;` declarations inside a kernel body."""
    body_start = fn_src.find("{")
    body = fn_src[body_start + 1:-1]
    decls: List[str] = []
    i = 0
    while i < len(body):
        m = re.search(r"\b__shared__\b", body[i:])
        if not m:
            break
        j = i + m.end()
        brace = 0
        while j < len(body):
            if body[j] == "{":
                brace += 1
            elif body[j] == "}":
                brace -= 1
            elif body[j] == ";" and brace == 0:
                decls.append(body[i + m.end():j + 1].strip())
                j += 1
                break
            j += 1
        i = j
    return decls


def measure_smem_bytes_gpp(fn_src: str, const_defs: Dict[str, int], tag: str) -> Dict[str, int]:
    """Measure exact per-declaration and total static SMEM bytes via host g++ `sizeof`."""
    decls = extract_shared_decls(fn_src)
    # Also copy any constexpr int declarations before the first __shared__ or inside the kernel
    body = fn_src[fn_src.find("{") + 1:-1]
    constexpr_lines = re.findall(r"constexpr\s+(?:int|size_t|unsigned)\s+[A-Za-z_]\w*\s*=[^;]+;", body)

    lines = [
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <cstdio>",
        "int main() {",
    ]
    for k, v in const_defs.items():
        lines.append(f"    constexpr int {k} = {v};")
    for cl in constexpr_lines:
        lines.append("    " + cl)
    var_names: List[str] = []
    for idx, d in enumerate(decls):
        # Identify variable name at end of declaration
        m_var = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]+\]\s*)*;\s*$", d)
        assert m_var, f"Cannot parse __shared__ decl: {d!r}"
        vname = m_var.group(1)
        lines.append("    " + d)
        var_names.append(vname)
    lines.append('    std::printf("{");')
    for idx, vn in enumerate(var_names):
        comma = "," if idx > 0 else ""
        lines.append(f'    std::printf("{comma}\\"{vn}\\":%zu", sizeof({vn}));')
    sum_expr = " + ".join(f"sizeof({vn})" for vn in var_names) if var_names else "size_t(0)"
    comma_tot = "," if var_names else ""
    lines.append(f'    std::printf("{comma_tot}\\"__total__\\":%zu}}\\n", {sum_expr});')
    lines.append("    return 0;\n}")
    exe = compile_cached_cpp("\n".join(lines), f"smem_{tag}")
    res = subprocess.run([str(exe)], text=True, capture_output=True, timeout=15)
    assert res.returncode == 0, f"SMEM probe failed: {res.stderr}"
    return json.loads(res.stdout.strip())


# =============================================================================
# Section 2: Static Contract Audits (R1, R2, R3, R4)
# =============================================================================

def audit_r1_lmhead_static(u4_src: str, tag: str = "live") -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    u4_pp = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))

    # --- 1. r1_inline_f32_argmax_kernel ---
    k_r1 = extract_definition(u4_pp, K_R1_INLINE, required=False)
    if k_r1 is None:
        return [("R1_R1_INLINE_MISSING", f"{K_R1_INLINE} missing in MUSA view")]

    if "u3_g256_gemv_r1" in k_r1:
        errs.append(("R1_R1_INLINE_LEGACY_GEMV", f"{K_R1_INLINE} still calls legacy u3_g256_gemv_r1 (V=83 cliff)"))
    if not re.search(r"\bu3_stream128_u4_rN\s*<\s*1\s*,\s*512\s*>", k_r1):
        errs.append(("R1_R1_INLINE_STREAM_MISSING", f"{K_R1_INLINE} must use u3_stream128_u4_rN<1, 512>"))
    if len(re.findall(r"#\s*pragma\s+unroll\s+1\b", k_r1)) < 2:
        errs.append(("R1_R1_INLINE_UNROLL1_MISSING", f"{K_R1_INLINE} must keep nested #pragma unroll 1 loops"))
    if ANY_SHFL_RE.search(k_r1):
        errs.append(("R1_R1_INLINE_SHFL_FORBIDDEN", f"{K_R1_INLINE} contains forbidden __shfl*"))
    if BALLOT_RE.search(k_r1) or ATOMIC_RE.search(k_r1):
        errs.append(("R1_R1_INLINE_BALLOT_ATOMIC", f"{K_R1_INLINE} contains forbidden ballot/atomic"))
    if "herd::musa_math::expf_fast" not in k_r1:
        errs.append(("R1_R1_INLINE_SFU_MISSING", f"{K_R1_INLINE} must use herd::musa_math::expf_fast"))
    if not re.search(r'asm\s+volatile\s*\([^;]*\+\s*R', k_r1):
        errs.append(("R1_R1_INLINE_PLUSR_MISSING", f"{K_R1_INLINE} missing '+R' LICM/live-range barrier"))
    larr = find_local_stack_arrays(k_r1)
    if larr:
        errs.append(("R1_R1_INLINE_LMEM_ARRAY", f"{K_R1_INLINE} declares local stack array(s): {larr}"))

    # w_meta load must be sunk inside g-loop (not hoisted before `for (int g = 0; g < 2; ++g)`)
    g_loop_m = re.search(r"for\s*\(\s*int\s+g\s*=\s*0\s*;\s*g\s*<\s*2\s*;\s*\+\+g\s*\)\s*\{", k_r1)
    if not g_loop_m:
        errs.append(("R1_R1_INLINE_GLOOP_MISSING", f"{K_R1_INLINE} missing `for (int g = 0; g < 2; ++g)` loop"))
    else:
        g_end = find_matching_brace(k_r1, g_loop_m.end() - 1)
        g_body = k_r1[g_loop_m.start():g_end + 1]
        if "w_meta[" not in g_body:
            errs.append(("R1_R1_INLINE_WMETA_NOT_SUNK", f"{K_R1_INLINE} must sink w_meta[...] load inside g-loop"))
        if "w_meta[" in k_r1[:g_loop_m.start()]:
            errs.append(("R1_R1_INLINE_WMETA_HOISTED", f"{K_R1_INLINE} hoisted w_meta[...] before g-loop"))

    # Park scalars after u3_inline_quant_f32_2048_256t
    q_call = k_r1.find("u3_inline_quant_f32_2048_256t")
    if q_call < 0:
        errs.append(("R1_R1_INLINE_QUANT_MISSING", f"{K_R1_INLINE} missing u3_inline_quant_f32_2048_256t"))
    else:
        smem_r1 = measure_smem_bytes_gpp(k_r1, {}, f"r1_inline_{tag}")
        if smem_r1["__total__"] > 2200:
            errs.append(("R1_R1_INLINE_SMEM_EXCEEDED", f"{K_R1_INLINE} static SMEM {smem_r1['__total__']} B > 2200 B"))

    # --- 2. rN_argmax_kernel<R, INLINE_F32> ---
    k_rn = extract_definition(u4_pp, K_RN_ARGMAX, required=False)
    if k_rn is None:
        errs.append(("R1_RN_ARGMAX_MISSING", f"{K_RN_ARGMAX} missing"))
    else:
        for r_val, limit in ((2, 2208), (4, 2304)):
            sm = measure_smem_bytes_gpp(k_rn, {"R": r_val}, f"rn_argmax_r{r_val}_{tag}")
            if sm["__total__"] > limit:
                errs.append(("R1_RN_ARGMAX_SMEM_EXCEEDED", f"{K_RN_ARGMAX}<R={r_val}> SMEM {sm['__total__']} B > {limit} B"))
            if sm.get("rw", 0) != 32:
                errs.append(("R1_RN_ARGMAX_RW_SIZE", f"{K_RN_ARGMAX} rw union size {sm.get('rw')} != 32 B"))
        if not re.search(r"int32_t\s+s_ep\s*\[\s*8\s*\]\s*;", k_rn):
            errs.append(("R1_RN_ARGMAX_SEP_MISSING", f"{K_RN_ARGMAX} must declare `int32_t s_ep[8];` inside rw union"))
        # Must NOT overwrite rw.s_ep[0..3] (aliases rw.s_wmax[0..3]!)
        if re.search(r"\brw\.s_ep\s*\[\s*[0-3]\s*\]\s*=", k_rn):
            errs.append(("R1_RN_ARGMAX_SEP_OVERLAP_WMAX", f"{K_RN_ARGMAX} writes rw.s_ep[0..3], clobbering rw.s_wmax[0..3]!"))
        for idx in (4, 5, 6, 7):
            if not re.search(rf"\brw\.s_ep\s*\[\s*{idx}\s*\]\s*=", k_rn):
                errs.append(("R1_RN_ARGMAX_SEP_SLOT_MISSING", f"{K_RN_ARGMAX} missing write to rw.s_ep[{idx}]"))
        # Park writes MUST happen AFTER quant/load helper calls!
        last_q_pos = max(
            k_rn.find("u3_quant_f32_r2_g0"),
            k_rn.find("u3_load_prequant_r2_g0"),
            k_rn.find("u3_quant_f32_r4_step0"),
            k_rn.find("u3_load_prequant_r4_tile"),
        )
        first_sep_w = re.search(r"\brw\.s_ep\s*\[\s*[4-7]\s*\]\s*=", k_rn)
        if first_sep_w and last_q_pos >= 0 and first_sep_w.start() < last_q_pos:
            errs.append(("R1_RN_ARGMAX_SEP_PRE_QUANT", f"{K_RN_ARGMAX} writes rw.s_ep[4..7] BEFORE quant/load completes!"))
        if not re.search(r'asm\s+volatile\s*\([^;]*\+\s*R', k_rn):
            errs.append(("R1_RN_ARGMAX_PLUSR_MISSING", f"{K_RN_ARGMAX} missing '+R' live-range fence before emit_row"))
        # Preserve m2_o20 & x2_lmhead anchors
        if "for (int step = 0; step < 4; ++step)" not in k_rn or "if (c == 1)" not in k_rn or "u3_stream128_u4_rN" not in k_rn:
            errs.append(("R1_RN_ARGMAX_ANCHOR_BROKEN", f"{K_RN_ARGMAX} broke m2_o20/x2_lmhead step/c==1/stream128 anchors"))
        if ANY_SHFL_RE.search(k_rn):
            errs.append(("R1_RN_ARGMAX_SHFL_FORBIDDEN", f"{K_RN_ARGMAX} contains forbidden __shfl*"))

    # --- 3. rN_argmax_range_kernel<R> ---
    k_rng = extract_definition(u4_pp, K_RN_RANGE, required=False)
    if k_rng is None:
        errs.append(("R1_RN_RANGE_MISSING", f"{K_RN_RANGE} missing"))
    else:
        for r_val, limit in ((2, 2208), (4, 2304)):
            sm = measure_smem_bytes_gpp(k_rng, {"R": r_val}, f"rn_range_r{r_val}_{tag}")
            if sm["__total__"] > limit:
                errs.append(("R1_RN_RANGE_SMEM_EXCEEDED", f"{K_RN_RANGE}<R={r_val}> SMEM {sm['__total__']} B > {limit} B"))
        if not re.search(r"__shared__\s+int32_t\s+s_ep\s*\[\s*6\s*\]\s*;", k_rng):
            errs.append(("R1_RN_RANGE_SEP_MISSING", f"{K_RN_RANGE} must declare `__shared__ int32_t s_ep[6];`"))
        last_ld = max(k_rng.find("u3_load_prequant_r2_g0"), k_rng.find("u3_load_prequant_r4_tile"))
        first_w = re.search(r"\bs_ep\s*\[\s*0\s*\]\s*=", k_rng)
        if first_w and last_ld >= 0 and first_w.start() < last_ld:
            errs.append(("R1_RN_RANGE_SEP_PRE_LOAD", f"{K_RN_RANGE} writes s_ep before u3_load_prequant completes"))
        if not re.search(r'asm\s+volatile\s*\([^;]*\+\s*R', k_rng):
            errs.append(("R1_RN_RANGE_PLUSR_MISSING", f"{K_RN_RANGE} missing '+R' fence before emit_row"))
        if ANY_SHFL_RE.search(k_rng):
            errs.append(("R1_RN_RANGE_SHFL_FORBIDDEN", f"{K_RN_RANGE} contains forbidden __shfl*"))

    return errs


def audit_r2_perhead128_static(u4_src: str, tag: str = "live") -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    u4_pp = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    k_ph = extract_definition(u4_pp, K_PH128, required=False)
    if k_ph is None:
        return [("R2_PH128_MISSING", f"{K_PH128} missing in MUSA view")]

    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", k_ph):
        errs.append(("R2_PH128_LAUNCH_BOUNDS", f"{K_PH128} must keep __launch_bounds__(256, 4)"))
    if ANY_SHFL_RE.search(k_ph):
        errs.append(("R2_PH128_SHFL_FORBIDDEN", f"{K_PH128} contains forbidden __shfl*"))
    if BALLOT_RE.search(k_ph) or ATOMIC_RE.search(k_ph):
        errs.append(("R2_PH128_BALLOT_ATOMIC", f"{K_PH128} contains forbidden ballot/atomic"))
    if "w_sums[" in k_ph:
        errs.append(("R2_PH128_WSUMS_FORBIDDEN", f"{K_PH128} must not reference w_sums["))
    larr = find_local_stack_arrays(k_ph)
    if larr:
        errs.append(("R2_PH128_LMEM_ARRAY", f"{K_PH128} declares local stack array(s): {larr}"))

    for r_val in (2, 4, 8):
        sm = measure_smem_bytes_gpp(k_ph, {"R": r_val}, f"ph128_r{r_val}_{tag}")
        if sm["__total__"] > 2500:
            errs.append(("R2_PH128_SMEM_EXCEEDED", f"{K_PH128}<R={r_val}> SMEM {sm['__total__']} B > 2500 B"))
        if sm.get("s_hsc", 0) != 64 or sm.get("s_hbi", 0) != 64:
            errs.append(("R2_PH128_SMEM_HMETA_MISSING", f"{K_PH128} must declare s_hsc[16] (64 B) & s_hbi[16] (64 B), got {sm}"))
        if sm.get("s_ep", 0) < 12:
            errs.append(("R2_PH128_SMEM_SEP_MISSING", f"{K_PH128} must declare s_ep (>=12 B), got {sm}"))

    # Check K-loop structure: 0 direct h_scale[/h_bias[, 0 r_base < rows branch, 0 compute barriers, <=2 in p+1<n_passes
    ploop_m = re.search(r"for\s*\(\s*int\s+p\s*=\s*0\s*;\s*p\s*<\s*n_passes\s*;\s*\+\+p\s*\)\s*\{", k_ph)
    if not ploop_m:
        errs.append(("R2_PH128_PLOOP_MISSING", f"{K_PH128} missing `for (int p = 0; p < n_passes; ++p)`"))
    else:
        pend = find_matching_brace(k_ph, ploop_m.end() - 1)
        pbody = k_ph[ploop_m.end():pend]
        if "h_scale[" in pbody or "h_bias[" in pbody:
            errs.append(("R2_PH128_KLOOP_DIRECT_HSCALE", f"{K_PH128} K-loop still reads h_scale[/h_bias[ directly from global memory"))
        if "s_hsc[" not in pbody or "s_hbi[" not in pbody:
            errs.append(("R2_PH128_KLOOP_SMEM_HMETA_UNUSED", f"{K_PH128} K-loop must consume s_hsc[ and s_hbi["))
        if re.search(r"if\s*\(\s*r_base(?:\s*\+\s*1)?\s*<\s*rows\s*\)", pbody):
            errs.append(("R2_PH128_KLOOP_ROW_BRANCH", f"{K_PH128} K-loop still branches on `r_base < rows` instead of branchless zero-scale FMA"))
        # Separate `if (p + 1 < n_passes)` blocks from compute body
        p_compute = pbody
        next_syncs = 0
        for nm in re.finditer(r"if\s*\(\s*p\s*\+\s*1\s*<\s*n_passes\s*\)\s*\{", pbody):
            nend = find_matching_brace(pbody, nm.end() - 1)
            nblk = pbody[nm.start():nend + 1]
            next_syncs += len(re.findall(r"\b__syncthreads\s*\(\s*\)", nblk))
            p_compute = p_compute.replace(nblk, "")
        comp_syncs = len(re.findall(r"\b__syncthreads\s*\(\s*\)", p_compute))
        if comp_syncs != 0:
            errs.append(("R2_PH128_KLOOP_COMPUTE_BARRIER", f"{K_PH128} K-loop compute body has {comp_syncs} __syncthreads() (must be 0)"))
        if next_syncs > 2:
            errs.append(("R2_PH128_KLOOP_NEXT_BARRIER_EXCESS", f"{K_PH128} `if (p + 1 < n_passes)` has {next_syncs} __syncthreads() (> 2)"))

    if not re.search(r'asm\s+volatile\s*\([^;]*\+\s*R', k_ph):
        errs.append(("R2_PH128_PLUSR_MISSING", f"{K_PH128} missing '+R' epilogue live-range fence"))
    return errs


def audit_r3_gr_prep_static(repack_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    rp_pp = strip_comments(preprocess_view(repack_src, MUSA_DEV_MACROS))
    k_gr = extract_definition(rp_pp, K_GR_PREP, required=False)
    if k_gr is None:
        return [("R3_GR_PREP_MISSING", f"{K_GR_PREP} missing")]

    if re.search(r"\bs_wm\b", k_gr):
        errs.append(("R3_GR_PREP_SWM_STILL_PRESENT", f"{K_GR_PREP} still declares or references s_wm (must remove -64 B SMEM & -1 barrier)"))
    if not RBUF_UNION_RE.search(k_gr):
        errs.append(("R3_GR_PREP_RBUF_UNION_BROKEN", f"{K_GR_PREP} must preserve exact `__shared__ union {{ float wmax[8]; uint32_t wsum[8]; }} rbuf;` for cdm9g"))
    larr = find_local_stack_arrays(k_gr)
    if larr:
        errs.append(("R3_GR_PREP_LMEM_ARRAY", f"{K_GR_PREP} declares local stack array(s): {larr}"))

    # Inspect DO_MOE branch: must have 0 __syncthreads(), must use 2-deep prefetch (k + 1 < n_used)
    dm = re.search(r"if\s+constexpr\s*\(\s*DO_MOE\s*\)\s*\{", k_gr)
    if not dm:
        errs.append(("R3_GR_PREP_DOMOE_MISSING", f"{K_GR_PREP} missing `if constexpr (DO_MOE)`"))
    else:
        dend = find_matching_brace(k_gr, dm.end() - 1)
        dbody = k_gr[dm.start():dend + 1]
        if "__syncthreads()" in dbody:
            errs.append(("R3_GR_PREP_DOMOE_BARRIER", f"{K_GR_PREP} DO_MOE block still calls __syncthreads()"))
        if not re.search(r"k\s*\+\s*1\s*<\s*n_used", dbody):
            errs.append(("R3_GR_PREP_2DEEP_PREFETCH_MISSING", f"{K_GR_PREP} DO_MOE missing guarded 2-deep prefetch `k + 1 < n_used`"))
        if "w_moe[" not in dbody:
            errs.append(("R3_GR_PREP_WMOE_READ_MISSING", f"{K_GR_PREP} DO_MOE missing direct scalar broadcast read `w_moe[...]`"))
    return errs


def audit_r4_switches_static(u4_src: str, qsa_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    qsa_pp = strip_comments(preprocess_view(qsa_src, MUSA_DEV_MACROS))
    fn_sp = extract_definition(qsa_pp, "calc_fp16_split_count", required=False)
    if fn_sp is None:
        errs.append(("R4_SPLIT_FN_MISSING", "calc_fp16_split_count missing"))
    else:
        if not re.search(r"bound\s*<=\s*64\s*\)\s*return\s+1\b", fn_sp):
            errs.append(("R4_SPLIT_BOUND64_MISSING", "calc_fp16_split_count must return 1 for bound <= 64"))
        if not re.search(r"/\s*64\s*\+\s*1", fn_sp):
            errs.append(("R4_SPLIT_STEP64_MISSING", "calc_fp16_split_count must retain `/ 64 + 1` for x5b R4 compatibility"))
        if re.search(r"\b(?:tokens|kv_heads)\b", fn_sp):
            errs.append(("R4_SPLIT_TOKEN_DEPENDENT", "calc_fp16_split_count must remain token/kv_heads independent"))

    if "HERD_MUSA_MULSIG_128CTA" not in u4_src:
        errs.append(("R4_MULSIG_ENV_MISSING", "HERD_MUSA_MULSIG_128CTA missing in imma_u4_experts.hip"))
    return errs


# =============================================================================
# Section 3: R4 Live C++20 Default-Switch Probers
# =============================================================================

def audit_r4_switches_live(u4_src: str, qsa_src: str, tag: str = "live") -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    # --- 3.1 Live probe of `mulsig_128cta` initializer extracted verbatim from imma_u4_experts.hip ---
    u4_pp = strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS))
    m_ms = re.search(r"static\s+const\s+int\s+mulsig_128cta\s*=\s*\[\s*\]\s*(?:\(\s*\))?\s*(?:noexcept)?\s*(?:->\s*int)?\s*\{", u4_pp)
    if not m_ms:
        errs.append(("R4_MULSIG_INIT_MISSING", "Could not locate `static const int mulsig_128cta = ...` lambda"))
    else:
        b_open = u4_pp.find("{", m_ms.start())
        b_close = find_matching_brace(u4_pp, b_open)
        m_tail = re.match(r"\s*\(\s*\)\s*;", u4_pp[b_close + 1:b_close + 16])
        assert m_tail, "Malformed mulsig_128cta IIFE"
        init_stmt = u4_pp[m_ms.start():b_close + 1 + m_tail.end()]
        cpp_ms = (
            "#include <cstdio>\n#include <cstdlib>\n"
            "int main() {\n    " + init_stmt + "\n    std::printf(\"%d\\n\", mulsig_128cta);\n    return 0;\n}\n"
        )
        exe_ms = compile_cached_cpp(cpp_ms, f"r4_mulsig_{tag}")
        for env_val, want in ((None, 4), ("", 4), ("4", 4), ("2", 2), ("0", 0)):
            env = os.environ.copy()
            env.pop("HERD_MUSA_MULSIG_128CTA", None)
            if env_val is not None:
                env["HERD_MUSA_MULSIG_128CTA"] = env_val
            p = subprocess.run([str(exe_ms)], env=env, text=True, capture_output=True, timeout=10)
            if p.returncode != 0 or p.stdout.strip() != str(want):
                errs.append((
                    "R4_MULSIG_DEFAULT_MISMATCH",
                    f"HERD_MUSA_MULSIG_128CTA={env_val!r} -> got {p.stdout.strip()!r} (rc={p.returncode}), expected {want}",
                ))

    # --- 3.2 Live probe of `calc_fp16_split_count` extracted verbatim from qsa_fp16_musa.hip ---
    qsa_pp = strip_comments(preprocess_view(qsa_src, MUSA_DEV_MACROS))
    fn_env = extract_definition(qsa_pp, "fp16_split_step_env", required=False)
    fn_sp = extract_definition(qsa_pp, "calc_fp16_split_count", required=False)
    if not fn_env or not fn_sp:
        errs.append(("R4_SPLIT_EXTRACT_FAIL", "Could not extract fp16_split_step_env / calc_fp16_split_count"))
    else:
        cpp_sp = (
            "#include <algorithm>\n#include <cstdio>\n#include <cstdlib>\n"
            "static constexpr int kFp16MaxSplits = 64;\n"
            + fn_env + "\n" + fn_sp + "\n"
            "int main(int argc, char** argv) {\n"
            "    for (int i = 1; i + 1 < argc; i += 2) {\n"
            "        int b = std::atoi(argv[i]); int m = std::atoi(argv[i + 1]);\n"
            "        std::printf(\"%s%d\", i > 1 ? \",\" : \"\", calc_fp16_split_count(b, m));\n"
            "    }\n    std::printf(\"\\n\");\n    return 0;\n}\n"
        )
        exe_sp = compile_cached_cpp(cpp_sp, f"r4_splits_{tag}")
        split_cct = [
            # (env_val, [(bound, max_splits, expected), ...])
            (None, [
                (1, 64, 1), (64, 64, 1), (65, 64, 3), (288, 64, 9), (512, 64, 16),
                (513, 64, 17), (1280, 64, 40), (2051, 64, 64), (2560, 64, 64),
                (2600, 128, 41), (4096, 64, 64), (2048, 1, 1),
            ]),
            ("64", [(64, 64, 1), (1280, 64, 20), (2051, 64, 33), (4096, 64, 64)]),
            ("16", [(64, 64, 4), (288, 64, 18), (1280, 64, 64)]),
        ]
        for env_val, pairs in split_cct:
            env = os.environ.copy()
            env.pop("HERD_MUSA_QSA_SPLIT_STEP", None)
            if env_val is not None:
                env["HERD_MUSA_QSA_SPLIT_STEP"] = env_val
            args = [str(x) for b, m, _ in pairs for x in (b, m)]
            p = subprocess.run([str(exe_sp)] + args, env=env, text=True, capture_output=True, timeout=10)
            if p.returncode != 0:
                errs.append(("R4_SPLIT_RUN_FAIL", f"env={env_val!r} rc={p.returncode}: {p.stderr}"))
                continue
            got = [int(x) for x in p.stdout.strip().split(",")]
            for (b, m, exp), g in zip(pairs, got):
                if g != exp:
                    errs.append((
                        "R4_SPLIT_VALUE_MISMATCH",
                        f"env={env_val!r} calc_fp16_split_count(bound={b}, max_splits={m}) = {g} != {exp}",
                    ))

    return errs


# =============================================================================
# Section 4: 256-Fiber Byte-Level Guarded-SMEM + MMU Tail-Guard C++20 Engine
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
using std::isfinite;
using std::isnan;
using std::max;
using std::min;

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct float4 { float x, y, z, w; };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct __half { uint16_t raw; };

static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
static inline uint32_t __float_as_uint(float f) { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; }
static inline float __uint_as_float(uint32_t u) { float f = 0.0f; std::memcpy(&f, &u, 4); return f; }
static inline int __float2int_rn(float x) { return int(std::lrintf(x)); }
static inline float _qa_expf(float x) { return std::exp(x); }
static inline float _qa_rsqrtf(float x) { return 1.0f / std::sqrt(x); }
#define __expf(x) _qa_expf(x)
#define rsqrtf(x) _qa_rsqrtf(x)

static inline float __half2float(__half h) {
    const uint32_t s = uint32_t(h.raw & 0x8000u) << 16;
    const uint32_t e = (h.raw >> 10) & 0x1Fu;
    const uint32_t m = h.raw & 0x3FFu;
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) bits = s;
        else {
            uint32_t mm = m;
            int exp = -14;
            while ((mm & 0x400u) == 0u) { mm <<= 1; --exp; }
            mm &= 0x3FFu;
            bits = s | (uint32_t(exp + 127) << 23) | (mm << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    return __uint_as_float(bits);
}

static inline uint16_t f32_to_fp16_raw(float f) {
    const uint32_t x = __float_as_uint(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int exp = int((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
}

namespace herd::musa_math {
static inline float expf_fast(float x) { return std::exp(x); }
static inline float rsqrtf_fast(float x) { return 1.0f / std::sqrt(x); }
static inline float sigmoidf_fast(float x) { return 1.0f / (1.0f + std::exp(-x)); }
}  // namespace herd::musa_math

static inline unsigned int __dp4a(uint32_t a, uint32_t b, unsigned int c) {
    unsigned int acc = c;
    acc += (a & 0xFFu) * (b & 0xFFu);
    acc += ((a >> 8) & 0xFFu) * ((b >> 8) & 0xFFu);
    acc += ((a >> 16) & 0xFFu) * ((b >> 16) & 0xFFu);
    acc += ((a >> 24) & 0xFFu) * ((b >> 24) & 0xFFu);
    return acc;
}

static dim3 blockIdx{0, 0, 0}, threadIdx{0, 0, 0}, gridDim{1, 1, 1};

static void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

// Guarded allocation whose exact logical end sits right at a PROT_NONE MMU guard page.
template <typename T>
struct TailGuardedBuf {
    void* base = nullptr;
    size_t map_bytes = 0;
    T* ptr = nullptr;
    size_t count = 0;

    explicit TailGuardedBuf(size_t n) : count(n) {
        const size_t ps = size_t(sysconf(_SC_PAGESIZE));
        const size_t need = std::max<size_t>(16u, ((n * sizeof(T) + 15u) & ~size_t(15u)));
        const size_t data_pages = (need + ps - 1u) / ps;
        map_bytes = (data_pages + 1u) * ps;
        base = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        require(base != MAP_FAILED, "mmap failed");
        require(mprotect(static_cast<uint8_t*>(base) + data_pages * ps, ps, PROT_NONE) == 0, "mprotect failed");
        // Align ptr so ptr + n lands <= 15 bytes before guard page (exact 16B aligned for float4/uint4!).
        const size_t aligned_n_bytes = (n * sizeof(T) + 15u) & ~size_t(15u);
        ptr = reinterpret_cast<T*>(static_cast<uint8_t*>(base) + data_pages * ps - aligned_n_bytes);
        if (n > 0) std::memset(ptr, 0, n * sizeof(T));
    }
    ~TailGuardedBuf() {
        if (base && base != MAP_FAILED) munmap(base, map_bytes);
    }
    TailGuardedBuf(const TailGuardedBuf&) = delete;
    TailGuardedBuf& operator=(const TailGuardedBuf&) = delete;
};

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
    std::array<ByteArena, 64> arenas;
    std::array<bool, 64> arena_ready{};

    void reset_all() {
        epoch = 0;
        barrier_count = 0;
        arena_ready.fill(false);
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

static int execute_cta(dim3 bx, dim3 gd, std::function<void()> fn) {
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
            int n_shfl = 0, n_done = 0, shfl_off = 0;
            for (int t = 0; t < kWarpSize; ++t) {
                if (lanes[t].phase == Phase::shuffle) {
                    if (n_shfl == 0) shfl_off = lanes[t].key;
                    else require(lanes[t].key == shfl_off, "DIVERGENT_SHUFFLE_OFFSET");
                    ++n_shfl;
                } else if (lanes[t].phase == Phase::done) {
                    ++n_done;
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

static inline bool eq_f32_bits(float a, float b) {
    return __float_as_uint(a) == __float_as_uint(b);
}
'''


def strip_inline_asm(src: str) -> str:
    s = re.sub(r'asm\s+volatile\s*\([^;]*\)\s*;', "", src)
    s = re.sub(r'static_assert\s*\([^;]*\bsizeof\b[^;]*\)\s*;', "", s)
    return s


def rewrite_reinterpret_to_bptr(src: str) -> str:
    return re.sub(
        r"reinterpret_cast\s*<\s*(const\s+)?(float|uint32_t|int32_t)\s*\*\s*>\s*\(",
        r"bptr_cast<\2>(",
        src,
    )


# =============================================================================
# Section 5: R1 Live 256-Fiber LM-Head 0-ULP Harness
# =============================================================================

def _instrument_lmhead_helpers_and_kernels(u4_src: str) -> str:
    u4_pp = strip_inline_asm(strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS)))

    def get_fn(name: str) -> str:
        s = extract_definition(u4_pp, name)
        assert s is not None
        return s

    # Pure scalar/host helpers (no SMEM pointers)
    pure_fns = [
        get_fn("u4_pack4_u8"),
        get_fn("u3_f32_to_fp16_u16"),
        get_fn("u3_fp16_u16_to_f32"),
        get_fn("u3_quantize_pack_group256"),
    ]

    # SMEM-touching device helpers -> parameterize SMEM pointers as BPtr<T>
    smem_helpers_raw = [
        get_fn("u3_dp12_u4"),
        get_fn("u3_stream128_u4"),
        get_fn("u3_dp12_u4_rN"),
        get_fn("u3_stream128_u4_rN"),
        get_fn("u3_inline_quant_f32_2048_256t"),
        get_fn("u3_g256_gemv_r1"),
        get_fn("u3_load_prequant_r2_g0"),
        get_fn("u3_quant_f32_r2_g0"),
        get_fn("u3_load_prequant_r4_tile"),
        get_fn("u3_quant_f32_r4_step0"),
        get_fn("u3_swap_f32_r4_step"),
    ]

    def adapt_smem_helper(code: str) -> str:
        # Replace SMEM pointer params with BPtr<T>
        code = re.sub(r"\bconst\s+uint32_t\s*\*\s*(?:__restrict__\s*)?(sx(?:_dst)?|sxs(?:_dst)?|xp)\b", r"BPtr<uint32_t> \1", code)
        code = re.sub(r"\buint32_t\s*\*\s*(?:__restrict__\s*)?(sx(?:_dst)?|sxs(?:_dst)?|s_wsum)\b", r"BPtr<uint32_t> \1", code)
        code = re.sub(r"\bfloat\s*\*\s*(?:__restrict__\s*)?(s_wmax)\b", r"BPtr<float> \1", code)
        # Local pointers derived from SMEM params
        code = re.sub(r"\b(?:const\s+)?(?:float|uint32_t)\s*\*\s*(p0|p1|p2|p3|p|gp|sp|red_f|red_u)\s*=", r"auto \1 =", code)
        code = rewrite_reinterpret_to_bptr(code)
        return code

    smem_helpers = [adapt_smem_helper(h) for h in smem_helpers_raw]

    # Instrument the 3 target kernels with byte-level Guarded-SMEM proxies
    def inst_u_union(code: str, arena_id: int, r_expr: str, stride_expr: str) -> str:
        proxy = (
            f"    ByteArena* _ua = cta->slot({arena_id}, \"u\", int(std::max<size_t>(size_t({r_expr}) * size_t({stride_expr}) * 4u, 2048u)));\n"
            f"    struct _UProxy {{\n"
            f"        TrackedSmem1D<uint32_t, 2048> sx;\n"
            f"        struct _Ep {{\n"
            f"            TrackedSmem1D<float, 256> sr;\n"
            f"            TrackedSmem1D<float, 64> sm;\n"
            f"            TrackedSmem1D<float, 32> m32;\n"
            f"            TrackedSmem1D<int32_t, 32> i32;\n"
            f"            TrackedSmem1D<float, 32> e32;\n"
            f"            TrackedSmemScalar<float> m_all;\n"
            f"            TrackedSmemScalar<int32_t> i_all;\n"
            f"        }} ep;\n"
            f"        explicit _UProxy(ByteArena* a) : sx(a, 0), ep{{{{a, 0}}, {{a, 1024}}, {{a, 1280}}, {{a, 1408}}, {{a, 1536}}, {{a, 1664}}, {{a, 1668}}}} {{}}\n"
            f"    }} u(_ua);"
        )
        m = re.search(r"__shared__\s+union\s*\{", code)
        assert m, "Missing __shared__ union u in LM-head kernel"
        close_b = find_matching_brace(code, m.end() - 1)
        semi = code.find(";", close_b)
        return code[:m.start()] + proxy + code[semi + 1:]

    def inst_rw_union_or_s_wmax(code: str, arena_id: int) -> str:
        m = re.search(r"__shared__\s+union\s*\{", code)
        if m:
            close_b = find_matching_brace(code, m.end() - 1)
            semi = code.find(";", close_b)
            decl = code[m.start():semi + 1]
            vname = re.search(r"\}\s*([A-Za-z_]\w*)\s*;", decl).group(1)
            # Extract all member arrays in this 32B union
            members = re.findall(r"(float|uint32_t|int32_t)\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*;", decl)
            fields = "\n".join(f"        TrackedSmem1D<{t}, {n}> {mn};" for t, mn, n in members)
            inits = ", ".join(f"{mn}(a, 0)" for _, mn, _ in members)
            proxy = (
                f"    ByteArena* _rwa = cta->slot({arena_id}, \"{vname}\", 32);\n"
                f"    struct _RwProxy {{\n{fields}\n        explicit _RwProxy(ByteArena* a) : {inits} {{}}\n    }} {vname}(_rwa);"
            )
            return code[:m.start()] + proxy + code[semi + 1:]
        # Fallback: bare `__shared__ float s_wmax[8];`
        return re.sub(
            r"__shared__\s+float\s+s_wmax\s*\[\s*8\s*\]\s*;",
            f'TrackedSmem1D<float, 8> s_wmax(cta->slot({arena_id}, "s_wmax", 32), 0);',
            code,
            count=1,
        )

    def inst_common_arrays(code: str, base_id: int) -> str:
        code = re.sub(
            r"__shared__\s+uint32_t\s+sxs\s*\[\s*([^]]+)\s*\]\s*;",
            rf'TrackedSmem1D<uint32_t, 32> sxs(cta->slot({base_id}, "sxs", int((\1) * 4)), 0);',
            code,
        )
        code = re.sub(
            r"__shared__\s+int32_t\s+s_ep\s*\[\s*(\d+)\s*\]\s*;",
            rf'TrackedSmem1D<int32_t, \1> s_ep(cta->slot({base_id + 1}, "s_ep", \1 * 4), 0);',
            code,
        )
        code = re.sub(
            r"__shared__\s+uint64_t\s+s_ptrs\s*\[\s*(\d+)\s*\]\s*;",
            rf'TrackedSmem1D<uint64_t, \1> s_ptrs(cta->slot({base_id + 2}, "s_ptrs", \1 * 8), 0);',
            code,
        )
        code = re.sub(
            r"reinterpret_cast<([^>]+)>\(\s*(s_ptrs\[[^\]]+\])\s*\)",
            r"reinterpret_cast<\1>(uint64_t(\2))",
            code,
        )
        code = re.sub(r"\bconst\s+float\s*\*\s*p\s*=\s*u\.ep\.e32\s*;", "auto p = BPtr<float>(u.ep.e32);", code)
        code = rewrite_reinterpret_to_bptr(code)
        return code

    k1 = get_fn(K_R1_INLINE)
    k1 = inst_u_union(k1, 0, "1", "512")
    k1 = inst_rw_union_or_s_wmax(k1, 1)
    k1 = inst_common_arrays(k1, 2)

    krn = get_fn(K_RN_ARGMAX)
    krn = inst_u_union(krn, 10, "R", "kRowStride")
    krn = inst_rw_union_or_s_wmax(krn, 11)
    krn = inst_common_arrays(krn, 12)

    krng = get_fn(K_RN_RANGE)
    krng = inst_u_union(krng, 20, "R", "kRowStride")
    krng = inst_common_arrays(krng, 22)

    return "\n".join(pure_fns + smem_helpers + [k1, krn, krng])


LMHEAD_HARNESS_MAIN = r'''
// Independent FP32 scalar reference for U3_g256 block argmax (0-ULP oracle matching exact tree order).
static void ref_u3_block_argmax(const uint4* w_u4, const uint2* w_meta,
                                const uint32_t* x_u32_row, float xsc,
                                int local_b, int glob_b64, int logical_n_out, float out_scale,
                                float& out_m, int32_t& out_i, float& out_s) {
    uint32_t sxs[8]{};
    for (int g = 0; g < 8; ++g) {
        uint32_t s = 0u;
        for (int w = 0; w < 64; ++w) s = __dp4a(x_u32_row[g * 64 + w], 0x01010101u, s);
        sxs[g] = s;
    }
    float sm[64];
    for (int r = 0; r < 64; ++r) {
        float lane_acc[4]{};
        for (int k4 = 0; k4 < 4; ++k4) {
            const int tid = r * 4 + k4;
            const uint4* wp = w_u4 + size_t(local_b) * 12u * 256u + size_t(tid);
            const uint2 wm = w_meta[size_t(local_b) * 256u + size_t(tid)];
            float acc = 0.0f;
            for (int g = 0; g < 2; ++g) {
                const int gidx = g * 4 + k4;
                uint32_t a = 0u;
                for (int seg = 0; seg < 2; ++seg) {
                    const uint4* sp = wp + size_t(g * 6 + seg * 3) * 256u;
                    const uint4 wa = sp[0], wb = sp[256], wc = sp[512];
                    const uint32_t words[12] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w, wc.x, wc.y, wc.z, wc.w};
                    for (int c = 0; c < 4; ++c) {
                        uint32_t w0 = words[c * 3 + 0], w1 = words[c * 3 + 1], w2 = words[c * 3 + 2];
                        const uint32_t* xp = x_u32_row + gidx * 64 + seg * 32 + c * 8;
                        // Exact U3 byte-interleaved 3-bit spec (3 words = 8 packed u4x8 groups across 4 byte lanes)
                        a = __dp4a(w0 & 0x07070707u, xp[0], a);
                        a = __dp4a((w0 >> 3) & 0x07070707u, xp[1], a);
                        a = __dp4a(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), xp[2], a);
                        a = __dp4a((w1 >> 1) & 0x07070707u, xp[3], a);
                        a = __dp4a((w1 >> 4) & 0x07070707u, xp[4], a);
                        a = __dp4a(((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), xp[5], a);
                        a = __dp4a((w2 >> 2) & 0x07070707u, xp[6], a);
                        a = __dp4a((w2 >> 5) & 0x07070707u, xp[7], a);
                    }
                }
                const uint32_t m = (g == 0) ? wm.x : wm.y;
                const uint16_t hh = uint16_t(m & 0xffffu);
                const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
                acc = fmaf(float(int32_t((a << 1) - ((m >> 16) << 8) - sxs[gidx] * 7u + 256u * 896u)), sc, acc);
            }
            lane_acc[k4] = acc;
        }
        const float tot = (lane_acc[0] + lane_acc[1]) + (lane_acc[2] + lane_acc[3]);
        const int row = glob_b64 * 64 + r;
        const float v = tot * (xsc * out_scale);
        sm[r] = (row < logical_n_out && !isnan(v)) ? v : -INFINITY;
    }
    float m = -INFINITY;
    int32_t idx = logical_n_out;
    for (int r = 0; r < 64; ++r) {
        const float ov = sm[r];
        const int32_t oi = (ov > -INFINITY) ? (glob_b64 * 64 + r) : logical_n_out;
        if (ov > m || (ov == m && oi < idx)) { m = ov; idx = oi; }
    }
    float e32[32]{};
    for (int t = 0; t < 32; ++t) {
        float e = 0.0f;
        if (m > -INFINITY) {
            if (sm[t] > -INFINITY && sm[t] > m - 20.0f) e += std::exp(sm[t] - m);
            if (sm[t + 32] > -INFINITY && sm[t + 32] > m - 20.0f) e += std::exp(sm[t + 32] - m);
        }
        e32[t] = e;
    }
    auto g4 = [&](int j) { return (e32[j] + e32[j + 16]) + (e32[j + 8] + e32[j + 24]); };
    out_m = m;
    out_i = idx;
    out_s = ((g4(0) + g4(4)) + (g4(2) + g4(6))) + ((g4(1) + g4(5)) + (g4(3) + g4(7)));
}

static void ref_quant_f32_2048(const float* x_f32, uint32_t* x_u32_out, float& xsc_out) {
    float amax = 0.0f;
    for (int i = 0; i < 2048; ++i) amax = fmaxf(amax, fabsf(x_f32[i]));
    const float inv_raw = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const bool ok = (amax > 0.0f) && isfinite(amax) && isfinite(inv_raw);
    xsc_out = ok ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = ok ? inv_raw : 0.0f;
    for (int w = 0; w < 512; ++w) {
        if (!ok) { x_u32_out[w] = 0x80808080u; continue; }
        uint32_t dummy = 0u;
        x_u32_out[w] = u4_pack4_u8(make_float4(x_f32[w*4], x_f32[w*4+1], x_f32[w*4+2], x_f32[w*4+3]), inv, dummy);
    }
}

static uint32_t g_rng = 0xC0FFEE17u;
static float randf() {
    g_rng = g_rng * 1664525u + 1013904223u;
    return float(int32_t(g_rng >> 8) - (1 << 23)) * (1.0f / float(1 << 23));
}

int main() {
    auto rt = std::make_unique<CtaRuntime>();
    cta = rt.get();

    // Pack 3 U3 blocks (192 vocab rows, covering normal, tail-cut n_out=131, tie-break & NaN)
    const int n_blocks = 3;
    std::vector<uint4> w_u4(size_t(n_blocks) * 12u * 256u);
    std::vector<uint2> w_meta(size_t(n_blocks) * 256u);
    for (int b = 0; b < n_blocks; ++b) {
        for (int r = 0; r < 64; ++r) {
            float row_f[2048];
            for (int k = 0; k < 2048; ++k) {
                // Force exact ties in block 1 rows 10..15
                if (b == 1 && r >= 10 && r <= 15) row_f[k] = 0.5f * ((k & 1) ? 1.0f : -1.0f);
                else row_f[k] = randf() * (0.2f + 0.05f * float(r & 7));
            }
            for (int g = 0; g < 8; ++g) {
                uint4 u4s[6];
                uint32_t meta = u3_quantize_pack_group256(row_f + g * 256, u4s);
                const int k4 = g & 3;
                const int tid = r * 4 + k4;
                const int gg = g >> 2;
                for (int s = 0; s < 6; ++s) {
                    w_u4[(size_t(b) * 12u + size_t(gg * 6 + s)) * 256u + size_t(tid)] = u4s[s];
                }
                if (gg == 0) w_meta[size_t(b) * 256u + size_t(tid)].x = meta;
                else         w_meta[size_t(b) * 256u + size_t(tid)].y = meta;
            }
        }
    }
    // Inject NaN scale in block 2 row 1 (must become -INFINITY, never corrupt argmax!)
    w_meta[size_t(2) * 256u + size_t(1 * 4 + 0)].x = 0x00007E00u;

    // Prepare 5 activation rows: row0 normal, row1 all-zero, row2 large-scale, row3 tiny-subnormal, row4 normal
    const int total_rows = 5;
    std::vector<float> x_f32(size_t(total_rows) * 2048u, 0.0f);
    std::vector<uint32_t> x_u32(size_t(total_rows) * 512u, 0x80808080u);
    std::vector<float> x_sc(total_rows, 0.0f);
    for (int ri = 0; ri < total_rows; ++ri) {
        if (ri == 1) continue; // all-zero
        const float mag = (ri == 2) ? 120.0f : ((ri == 3) ? 1e-3f : 1.5f);
        for (int k = 0; k < 2048; ++k) x_f32[size_t(ri) * 2048u + k] = randf() * mag;
        ref_quant_f32_2048(x_f32.data() + size_t(ri) * 2048u, x_u32.data() + size_t(ri) * 512u, x_sc[ri]);
    }
    const int logical_n_out = 131; // block 0:64, block 1:64, block 2:3 valid rows (61 OOB!)
    const float out_scale = 0.75f;

    // 1. Test imma_u3_g256_dense_r1_inline_f32_argmax_kernel on all 3 blocks x {row0, row1(zero), row2}
    for (int ri : {0, 1, 2}) {
        std::vector<float> bm(n_blocks), bs(n_blocks);
        std::vector<int32_t> bi(n_blocks);
        for (int b = 0; b < n_blocks; ++b) {
            execute_cta({unsigned(b), 0, 0}, {unsigned(n_blocks), 1, 1}, [&]() {
                imma_u3_g256_dense_r1_inline_f32_argmax_kernel(
                    w_u4.data(), w_meta.data(), x_f32.data() + size_t(ri) * 2048u,
                    bm.data(), bi.data(), bs.data(), logical_n_out, out_scale);
            });
            float rm, rs; int32_t ridx;
            ref_u3_block_argmax(w_u4.data(), w_meta.data(), x_u32.data() + size_t(ri) * 512u, x_sc[ri],
                                b, b, logical_n_out, out_scale, rm, ridx, rs);
            if (!eq_f32_bits(bm[b], rm) || bi[b] != ridx || !eq_f32_bits(bs[b], rs)) {
                std::ostringstream os;
                os << "R1_INLINE_0ULP_MISMATCH(ri=" << ri << ",b=" << b
                   << " got=" << bm[b] << "/" << bi[b] << "/" << bs[b]
                   << " exp=" << rm << "/" << ridx << "/" << rs << ")";
                throw std::runtime_error(os.str());
            }
        }
    }

    // 2. Test imma_u3_g256_dense_rN_argmax_kernel for (R, INLINE_F32) in {2,4} x {false,true}
    auto check_rn = [&](auto tag_r, auto tag_inl) {
        constexpr int R = decltype(tag_r)::value;
        constexpr bool INL = decltype(tag_inl)::value;
        std::vector<float> bm(size_t(total_rows) * n_blocks, -1.0f), bs(size_t(total_rows) * n_blocks, -1.0f);
        std::vector<int32_t> bi(size_t(total_rows) * n_blocks, -1);
        const int gy = (total_rows + R - 1) / R;
        for (int by = 0; by < gy; ++by) {
            for (int b = 0; b < n_blocks; ++b) {
                execute_cta({unsigned(b), unsigned(by), 0}, {unsigned(n_blocks), unsigned(gy), 1}, [&]() {
                    imma_u3_g256_dense_rN_argmax_kernel<R, INL>(
                        w_u4.data(), w_meta.data(), x_f32.data(), x_u32.data(), x_sc.data(),
                        bm.data(), bi.data(), bs.data(), n_blocks, logical_n_out, total_rows, out_scale);
                });
            }
        }
        for (int ri = 0; ri < total_rows; ++ri) {
            for (int b = 0; b < n_blocks; ++b) {
                float rm, rs; int32_t ridx;
                ref_u3_block_argmax(w_u4.data(), w_meta.data(), x_u32.data() + size_t(ri) * 512u, x_sc[ri],
                                    b, b, logical_n_out, out_scale, rm, ridx, rs);
                const size_t o = size_t(ri) * n_blocks + b;
                if (!eq_f32_bits(bm[o], rm) || bi[o] != ridx || !eq_f32_bits(bs[o], rs)) {
                    std::ostringstream os;
                    os << "R1_RN_ARGMAX_0ULP_MISMATCH(R=" << R << ",INL=" << INL << ",ri=" << ri << ",b=" << b
                       << " got=" << bm[o] << "/" << bi[o] << "/" << bs[o]
                       << " exp=" << rm << "/" << ridx << "/" << rs << ")";
                    throw std::runtime_error(os.str());
                }
            }
        }
    };
    check_rn(std::integral_constant<int, 2>{}, std::false_type{});
    check_rn(std::integral_constant<int, 2>{}, std::true_type{});
    check_rn(std::integral_constant<int, 4>{}, std::false_type{});
    check_rn(std::integral_constant<int, 4>{}, std::true_type{});

    // 3. Test imma_u3_g256_dense_rN_argmax_range_kernel<2/4> with nonzero block_start=7
    const int block_start = 7;
    const int rng_logical_n_out = (block_start + 2) * 64 + 5;
    auto check_range = [&](auto tag_r) {
        constexpr int R = decltype(tag_r)::value;
        std::vector<float> bm(size_t(total_rows) * n_blocks, -1.0f), bs(size_t(total_rows) * n_blocks, -1.0f);
        std::vector<int32_t> bi(size_t(total_rows) * n_blocks, -1);
        const int gy = (total_rows + R - 1) / R;
        for (int by = 0; by < gy; ++by) {
            for (int b = 0; b < n_blocks; ++b) {
                execute_cta({unsigned(b), unsigned(by), 0}, {unsigned(n_blocks), unsigned(gy), 1}, [&]() {
                    imma_u3_g256_dense_rN_argmax_range_kernel<R>(
                        w_u4.data(), w_meta.data(), x_u32.data(), x_sc.data(),
                        bm.data(), bi.data(), bs.data(), block_start, n_blocks, rng_logical_n_out, total_rows, out_scale);
                });
            }
        }
        for (int ri = 0; ri < total_rows; ++ri) {
            for (int b = 0; b < n_blocks; ++b) {
                float rm, rs; int32_t ridx;
                ref_u3_block_argmax(w_u4.data(), w_meta.data(), x_u32.data() + size_t(ri) * 512u, x_sc[ri],
                                    b, block_start + b, rng_logical_n_out, out_scale, rm, ridx, rs);
                const size_t o = size_t(ri) * n_blocks + b;
                require(eq_f32_bits(bm[o], rm) && bi[o] == ridx && eq_f32_bits(bs[o], rs),
                        "R1_RN_RANGE_0ULP_MISMATCH");
            }
        }
    };
    check_range(std::integral_constant<int, 2>{});
    check_range(std::integral_constant<int, 4>{});

    std::printf("LMHEAD_256F_PASS\n");
    return 0;
}
'''


def run_r1_lmhead_live(u4_src: str, tag: str = "live") -> subprocess.CompletedProcess:
    cpp = FIBER_ENGINE_PRELUDE + _instrument_lmhead_helpers_and_kernels(u4_src) + LMHEAD_HARNESS_MAIN
    exe = compile_cached_cpp(cpp, f"r1_lmhead_live_{tag}")
    return subprocess.run([str(exe)], text=True, capture_output=True, timeout=60)


# =============================================================================
# Section 6: R2 Live 256-Fiber PerHead128 Guarded-SMEM + MMU Tail-Guard Harness
# =============================================================================

def _instrument_ph128_kernel(u4_src: str) -> str:
    u4_pp = strip_inline_asm(strip_comments(preprocess_view(u4_src, MUSA_DEV_MACROS)))
    k = extract_definition(u4_pp, K_PH128)
    assert k is not None

    # Instrument sm union (sx[512] / sr_f[R][k_p * 8])
    m = re.search(r"__shared__\s+union\s*\{", k)
    assert m, "Missing sm union in perhead128"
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
    k = k[:m.start()] + sm_proxy + k[semi + 1:]

    # Instrument additional __shared__ arrays (`s_hsc[16]`, `s_hbi[16]`, `s_ep[N]`)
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
    k = re.sub(r"\bconst\s+uint32_t\s*\*\s*const\s+(xp0|xp1)\s*=", r"const auto \1 =", k)
    k = re.sub(r"\bfloat\s*\*\s*sf\s*=", "auto sf =", k)
    k = rewrite_reinterpret_to_bptr(k)
    return k


PH128_HARNESS_MAIN = r'''
static uint32_t g_ph_rng = 0x517CC1B7u;
static uint32_t ph_next() { g_ph_rng = g_ph_rng * 1664525u + 1013904223u; return g_ph_rng; }
static float ph_randf() { return float(int32_t(ph_next() >> 8) - (1 << 23)) * (1.0f / float(1 << 23)); }

// Independent 0-ULP scalar reference mirroring exact per-128 block accumulation order.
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
        const int b64 = b8 >> 3, sub8 = b8 & 7;
        for (int mr_loc = 0; mr_loc < 8; ++mr_loc) {
            const int mr = b8 * 8 + mr_loc;
            if (mr >= logical_n_out) continue;
            const float ws = w_scales[mr] * out_scale;
            for (int ri = 0; ri < rows; ++ri) {
                float sr_f[8]{};
                for (int kt = 0; kt < k_p; ++kt) {
                    float lane_f[4]{};
                    for (int k4 = 0; k4 < 4; ++k4) {
                        const int lane32 = mr_loc * 4 + k4;
                        float facc = 0.0f;
                        for (int p = 0; p < n_passes; ++p) {
                            const int g_blk = p * k_p + kt;
                            const uint4 wv = w_u4[size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(g_blk) * 256u];
                            const uint32_t* xp = x_u32 + size_t(ri) * size_t(k_u32) + size_t(p * kStride + kt * 32 + k4);
                            unsigned int dot = 0u, wsu_g = 0u;
                            const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
                            for (int i = 0; i < 4; ++i) {
                                const uint32_t lo = ww[i] & 0x0F0F0F0Fu;
                                const uint32_t hi = (ww[i] >> 4) & 0x0F0F0F0Fu;
                                wsu_g = __dp4a(lo, 0x01010101u, wsu_g);
                                wsu_g = __dp4a(hi, 0x01010101u, wsu_g);
                                dot = __dp4a(lo, xp[i * 8], dot);
                                dot = __dp4a(hi, xp[i * 8 + 4], dot);
                            }
                            const size_t h_idx = size_t(ri) * size_t(k128) + size_t(g_blk);
                            const int32_t c = int32_t(dot - (wsu_g << 7)) + ((k4 == 0) ? h_bias[h_idx] : 0);
                            facc = fmaf(float(c), h_scale[h_idx], facc);
                        }
                        lane_f[k4] = facc;
                    }
                    sr_f[kt] = (lane_f[0] + lane_f[1]) + (lane_f[2] + lane_f[3]);
                }
                float tot = 0.0f;
                for (int k = 0; k < k_p; ++k) tot += sr_f[k];
                y_out[size_t(ri) * size_t(logical_n_out) + size_t(mr)] = tot * ws;
            }
        }
    }
}

template <int R>
static void run_ph_case(int n_in, int logical_n_out, int rows, float out_scale) {
    const int k128 = n_in >> 7;
    const int k_u32 = n_in >> 2;
    const int n_b8 = (logical_n_out + 7) >> 3;
    const int n_b64 = (n_b8 + 7) >> 3;

    std::vector<uint4> w_u4(size_t(n_b64) * size_t(k128) * 256u);
    for (auto& v : w_u4) v = make_uint4(ph_next(), ph_next(), ph_next(), ph_next());
    std::vector<float> w_scales(logical_n_out);
    for (auto& s : w_scales) s = ph_randf() * 0.5f;

    // Strict MMU tail-guarded buffers sized to EXACT `rows` (any ri >= rows OOB -> immediate SIGSEGV!)
    TailGuardedBuf<uint32_t> x_u32(size_t(rows) * size_t(k_u32));
    TailGuardedBuf<float> h_scale(size_t(rows) * size_t(k128));
    TailGuardedBuf<int32_t> h_bias(size_t(rows) * size_t(k128));
    TailGuardedBuf<float> y_got(size_t(rows) * size_t(logical_n_out));
    std::vector<float> y_ref(size_t(rows) * size_t(logical_n_out), 0.0f);

    for (size_t i = 0; i < x_u32.count; ++i) x_u32.ptr[i] = ph_next();
    for (size_t i = 0; i < h_scale.count; ++i) {
        h_scale.ptr[i] = ((i & 7u) == 0u) ? 0.0f : (ph_randf() * 0.1f);
        h_bias.ptr[i] = int32_t((ph_next() & 0xFFFFu)) - 32768;
    }

    for (int b8 = 0; b8 < n_b8; ++b8) {
        execute_cta({unsigned(b8), 0, 0}, {unsigned(n_b8), 1, 1}, [&]() {
            imma_u4_c64_perhead128_256cta_rN_kernel<R>(
                w_u4.data(), w_scales.data(), x_u32.ptr, h_scale.ptr, h_bias.ptr,
                y_got.ptr, n_in, logical_n_out, rows, out_scale);
        });
    }
    ref_ph128(w_u4.data(), w_scales.data(), x_u32.ptr, h_scale.ptr, h_bias.ptr,
              y_ref.data(), n_in, logical_n_out, rows, out_scale, R);

    for (size_t i = 0; i < y_ref.size(); ++i) {
        if (!eq_f32_bits(y_got.ptr[i], y_ref[i])) {
            std::ostringstream os;
            os << "R2_PH128_0ULP_MISMATCH(R=" << R << ",n_in=" << n_in << ",rows=" << rows
               << ",i=" << i << " got=" << y_got.ptr[i] << " exp=" << y_ref[i] << ")";
            throw std::runtime_error(os.str());
        }
    }
}

int main() {
    auto rt = std::make_unique<CtaRuntime>();
    cta = rt.get();
    // Algorithm G CCT: R in {2,4,8} x partial/full rows x n_in in {2048,4096} x tail logical_n_out
    run_ph_case<2>(4096, 29, 1, 0.5f);   // R=2, rows=1 < R (MMU catches ri>=1!), tail 5/8
    run_ph_case<2>(2048, 16, 2, 1.25f);
    run_ph_case<4>(4096, 21, 3, 0.75f);  // R=4, rows=3 < R
    run_ph_case<4>(2048, 16, 4, 1.0f);
    run_ph_case<8>(4096, 13, 5, 0.8f);   // R=8, rows=5 < R
    run_ph_case<8>(4096, 19, 7, 1.1f);   // R=8, rows=7 < R
    run_ph_case<8>(2048, 16, 8, 0.9f);
    std::printf("PH128_256F_PASS\n");
    return 0;
}
'''


def run_r2_ph128_live(u4_src: str, tag: str = "live") -> subprocess.CompletedProcess:
    cpp = FIBER_ENGINE_PRELUDE + _instrument_ph128_kernel(u4_src) + PH128_HARNESS_MAIN
    exe = compile_cached_cpp(cpp, f"r2_ph128_live_{tag}")
    return subprocess.run([str(exe)], text=True, capture_output=True, timeout=60)


# =============================================================================
# Section 7: R3 Live 256-Fiber GR Prep Guarded-SMEM + MMU Tail-Guard Harness
# =============================================================================

def _instrument_gr_prep_kernel(repack_src: str) -> str:
    rp_pp = strip_inline_asm(strip_comments(preprocess_view(repack_src, MUSA_DEV_MACROS)))

    def get_fn(name: str) -> str:
        s = extract_definition(rp_pp, name)
        assert s is not None
        return s

    pack4 = get_fn("pack4_u8_from_f4")
    smooth = get_fn("imma_apply_smooth_f4")
    bmax = re.sub(r"\bfloat\s*\*\s*sw\b", "BPtr<float> sw", get_fn("imma_block_max_256_shfl"))
    bsum = re.sub(r"\buint32_t\s*\*\s*sw\b", "BPtr<uint32_t> sw", get_fn("imma_block_sum_u_256_shfl"))

    k = get_fn(K_GR_PREP)
    k = re.sub(
        r"__shared__\s+float\s+s_wrms\s*\[\s*16\s*\]\s*;",
        'TrackedSmem1D<float, 16> s_wrms(cta->slot(0, "s_wrms", 64), 0);',
        k,
    )
    k = re.sub(
        RBUF_UNION_RE,
        'ByteArena* _rba = cta->slot(1, "rbuf", 32); struct _Rbuf { TrackedSmem1D<float, 8> wmax; TrackedSmem1D<uint32_t, 8> wsum; explicit _Rbuf(ByteArena* a) : wmax(a, 0), wsum(a, 0) {} } rbuf(_rba);',
        k,
    )
    k = re.sub(
        r"__shared__\s+float\s+s_wm\s*\[\s*16\s*\]\s*;",
        'TrackedSmem1D<float, 16> s_wm(cta->slot(2, "s_wm", 64), 0);',
        k,
    )
    return "\n".join([pack4, smooth, bmax, bsum, k])


GR_PREP_HARNESS_MAIN = r'''
static uint32_t g_gr_rng = 0x243F6A88u;
static float gr_randf() {
    g_gr_rng = g_gr_rng * 1664525u + 1013904223u;
    return float(int32_t(g_gr_rng >> 8) - (1 << 23)) * (1.0f / float(1 << 23));
}

// Strict serial-FMA 0-ULP reference for imma_gr_prep_norm_quant_kernel<true, false, WRITE_R_INPLACE>.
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
    for (int i = 0; i < 2048; ++i) f[i] = fo[size_t(r_idx) * 2048u + i] * sgv;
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
        f[i] = fmaf(f[i], gw, r_in[stream_off + i]);
        out_r[i] = write_r_inplace ? f[i] : r_in[stream_off + i];
    }
    // Exact warp-xor reduction order matching kernel's s_wrms[0..15]
    float wrms[16]{};
    for (int w = 0; w < 8; ++w) {
        float s0[32], s1[32];
        for (int l = 0; l < 32; ++l) {
            const int tid = w * 32 + l;
            const int b0 = tid * 4, b1 = (256 + tid) * 4;
            s0[l] = f[b0]*f[b0] + f[b0+1]*f[b0+1] + f[b0+2]*f[b0+2] + f[b0+3]*f[b0+3];
            s1[l] = f[b1]*f[b1] + f[b1+1]*f[b1+1] + f[b1+2]*f[b1+2] + f[b1+3]*f[b1+3];
        }
        for (int off : {16, 8, 4, 2, 1}) {
            float n0[32], n1[32];
            for (int l = 0; l < 32; ++l) { n0[l] = s0[l] + s0[l ^ off]; n1[l] = s1[l] + s1[l ^ off]; }
            std::memcpy(s0, n0, sizeof(s0)); std::memcpy(s1, n1, sizeof(s1));
        }
        wrms[w] = s0[0];
        wrms[8 + w] = s1[0];
    }
    float ss_tot = wrms[0];
    for (int i = 1; i < 16; ++i) ss_tot += wrms[i];
    const float inv = herd::musa_math::rsqrtf_fast(ss_tot * (1.0f / 2048.0f) + eps);
    out_xn.resize(2048);
    const float* wn = w_norm + size_t(ks) * 2048u;
    for (int i = 0; i < 2048; ++i) {
        f[i] = (f[i] * inv) * wn[i];
        out_xn[i] = f[i];
    }
    if (w_smooth) {
        const uint16_t* sm = w_smooth + size_t(ks) * 2048u;
        for (int i = 0; i < 2048; ++i) {
            __half h{sm[i]};
            f[i] *= __half2float(h);
        }
    }
    float amax = 0.0f;
    for (int i = 0; i < 2048; ++i) amax = fmaxf(amax, fabsf(f[i]));
    out_sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    out_u32.resize(512);
    uint32_t su = 0u;
    for (int w = 0; w < 512; ++w) {
        if (amax > 0.0f) {
            out_u32[w] = pack4_u8_from_f4(make_float4(f[w*4], f[w*4+1], f[w*4+2], f[w*4+3]), qinv, su);
        } else {
            out_u32[w] = 0x80808080u;
            su += 4u * 128u;
        }
    }
    out_su = su;
}

template <bool WRITE_R_INPLACE>
static void run_gr_case(int rows, int n_used, bool use_comb, bool use_smooth, bool non_assoc) {
    const int ks = 2, r_idx = rows - 1; // test last row so d_exp[first + n_used] sits right on MMU guard page!
    std::vector<float> r_init(size_t(rows) * 4u * 2048u);
    std::vector<float> fo(size_t(rows) * 2048u);
    std::vector<float> sg(rows), prev_inj(size_t(rows) * 4u);
    std::vector<float> w_norm(4u * 2048u);
    std::vector<uint16_t> w_smooth(4u * 2048u);
    for (auto& v : r_init) v = gr_randf();
    for (auto& v : fo) v = non_assoc ? 1e7f : gr_randf();
    for (auto& v : sg) v = gr_randf();
    for (auto& v : prev_inj) v = gr_randf();
    for (auto& v : w_norm) v = 0.5f + 0.5f * fabsf(gr_randf());
    for (auto& v : w_smooth) v = f32_to_fp16_raw(0.75f + 0.25f * fabsf(gr_randf()));

    // Exact MMU tail-guarded d_exp & w_moe: any OOB prefetch at k==n_used-1 -> immediate SIGSEGV!
    const size_t total_exp = size_t(rows) * size_t(std::max(0, n_used));
    TailGuardedBuf<float> d_exp(total_exp * 2048u);
    TailGuardedBuf<float> w_moe(total_exp);
    for (size_t e = 0; e < total_exp; ++e) {
        w_moe.ptr[e] = non_assoc ? 1.0f : (0.1f + 0.2f * fabsf(gr_randf()));
        for (int i = 0; i < 2048; ++i) {
            if (non_assoc) {
                // Alternating catastrophic cancellation pattern: strictly sensitive to FMA order!
                const int k = int(e % size_t(std::max(1, n_used)));
                if (k == 0) d_exp.ptr[e * 2048u + i] = -1e7f;
                else if (k == 1) d_exp.ptr[e * 2048u + i] = 0.125f * float((i & 7) + 1);
                else if (k == 2) d_exp.ptr[e * 2048u + i] = 1e7f;
                else if (k == 3) d_exp.ptr[e * 2048u + i] = -1e7f;
                else d_exp.ptr[e * 2048u + i] = 0.03125f * float(((i + k) & 15) + 1);
            } else {
                d_exp.ptr[e * 2048u + i] = gr_randf();
            }
        }
    }

    std::vector<float> r_io = r_init;
    std::vector<float> gr_xn(size_t(rows) * 4u * 2048u, 0.0f);
    std::vector<float> comb_out(size_t(rows) * 2048u, -99.0f);
    std::vector<uint32_t> seg_u32(32u * 512u, 0u);
    std::vector<float> seg_sc(32u, -1.0f);
    std::vector<uint32_t> seg_su(32u, 0u);
    const float eps = 1e-6f;

    const int use_ks = use_comb ? 0 : ks;
    const int bars = execute_cta({unsigned(use_ks), unsigned(r_idx), 0}, {4u, unsigned(rows), 1u}, [&]() {
        imma_gr_prep_norm_quant_kernel<true, false, WRITE_R_INPLACE>(
            r_io.data(), nullptr, fo.data(), sg.data(),
            d_exp.ptr, w_moe.ptr, prev_inj.data(), w_norm.data(),
            use_smooth ? w_smooth.data() : nullptr,
            gr_xn.data(), use_comb ? comb_out.data() : nullptr,
            seg_u32.data(), seg_sc.data(), seg_su.data(), n_used, eps);
    });
    require(bars <= 4, "R3_GR_PREP_BARRIER_EXCEEDED");

    std::vector<float> ref_r, ref_comb, ref_xn;
    std::vector<uint32_t> ref_u32;
    float ref_sc = 0.0f;
    uint32_t ref_su = 0u;
    ref_gr_prep(use_ks, r_idx, WRITE_R_INPLACE, r_init.data(), fo.data(), sg.data(),
                d_exp.ptr, w_moe.ptr, prev_inj.data(), w_norm.data(),
                use_smooth ? w_smooth.data() : nullptr, n_used, eps,
                ref_r, ref_comb, ref_xn, ref_u32, ref_sc, ref_su);

    const size_t stream_off = (size_t(r_idx) * 4u + size_t(use_ks)) * 2048u;
    const size_t seg_idx = size_t(use_ks) * 8u + size_t(r_idx);
    for (int i = 0; i < 2048; ++i) {
        require(eq_f32_bits(r_io[stream_off + i], ref_r[i]), "R3_GR_PREP_RIO_0ULP_MISMATCH");
        require(eq_f32_bits(gr_xn[stream_off + i], ref_xn[i]), "R3_GR_PREP_GRXN_0ULP_MISMATCH");
        if (use_comb) {
            require(eq_f32_bits(comb_out[size_t(r_idx) * 2048u + i], ref_comb[i]), "R3_GR_PREP_COMB_0ULP_MISMATCH");
        }
    }
    for (int w = 0; w < 512; ++w) {
        require(seg_u32[seg_idx * 512u + w] == ref_u32[w], "R3_GR_PREP_SEGU32_0ULP_MISMATCH");
    }
    require(eq_f32_bits(seg_sc[seg_idx], ref_sc), "R3_GR_PREP_SEGSC_0ULP_MISMATCH");
    require(seg_su[seg_idx] == ref_su, "R3_GR_PREP_SEGSU_0ULP_MISMATCH");
}

int main() {
    auto rt = std::make_unique<CtaRuntime>();
    cta = rt.get();
    // Algorithm G CCT: WRITE_R_INPLACE x n_used in {0,1,2,7,8} x comb_out x w_smooth x non_assoc
    run_gr_case<false>(2, 0, false, false, false);
    run_gr_case<true>(2,  1, true,  true,  false);
    run_gr_case<false>(3, 2, true,  false, false);
    run_gr_case<true>(2,  7, false, true,  true);   // non-associative 7-expert serial FMA trap!
    run_gr_case<true>(4,  8, true,  true,  true);   // non-associative 8-expert + MMU tail guard!
    std::printf("GR_PREP_256F_PASS\n");
    return 0;
}
'''


def run_r3_gr_prep_live(repack_src: str, tag: str = "live") -> subprocess.CompletedProcess:
    cpp = FIBER_ENGINE_PRELUDE + _instrument_gr_prep_kernel(repack_src) + GR_PREP_HARNESS_MAIN
    exe = compile_cached_cpp(cpp, f"r3_gr_prep_live_{tag}")
    return subprocess.run([str(exe)], text=True, capture_output=True, timeout=60)


# =============================================================================
# Section 8: Synthetic Golden Patching & Adversarial 10-Mutant Self-Check (R5)
# =============================================================================

def make_golden_sources(u4_src: str, repack_src: str, qsa_src: str) -> Tuple[str, str, str]:
    """Synthesize a compliant golden copy of the 3 source files so R5 validates all checks even in RED."""
    # If live sources already pass all static audits, reuse them directly; otherwise patch minimal compliant bodies.
    g_u4, g_rp, g_qsa = u4_src, repack_src, qsa_src

    if audit_r1_lmhead_static(g_u4, "chk_r1"):
        # Patch r1_inline_f32_argmax_kernel
        old_r1 = extract_definition(g_u4, K_R1_INLINE)
        assert old_r1 is not None
        new_r1 = r'''__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r1_inline_f32_argmax_kernel(const uint4* __restrict__ w_u4,
                                               const uint2* __restrict__ w_meta,
                                               const float* __restrict__ x_f32,
                                               float* __restrict__ bmax,
                                               int32_t* __restrict__ bidx,
                                               float* __restrict__ bsum,
                                               int logical_n_out, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int r = tid >> 2;
    const int k4 = tid & 3;
    __shared__ union {
        uint32_t sx[512];
        struct {
            float sr[256];
            float sm[64];
            float m32[32];
            int32_t i32[32];
            float e32[32];
            float m_all;
            int32_t i_all;
        } ep;
    } u;
    __shared__ uint32_t sxs[8];
    __shared__ union {
        float wmax[8];
        int32_t ep[8];
    } rw;
    static_assert(sizeof(u) == 2048u && sizeof(u) + sizeof(sxs) + sizeof(rw) <= 2200u, "SMEM");
    const float xsc = u3_inline_quant_f32_2048_256t<false>(x_f32, u.sx, sxs, rw.wmax, tid);
    if (tid == 0) { rw.wmax[0] = xsc; rw.ep[1] = b64; rw.ep[2] = logical_n_out; }
    __syncthreads();
    int k_b64 = b64;
    asm volatile("" : "+R"(k_b64) :: "memory");
    const uint4* wp = w_u4 + size_t(k_b64) * 12u * 256u + size_t(tid);
    float acc = 0.0f;
#pragma unroll 1
    for (int g = 0; g < 2; ++g) {
        asm volatile("" : "+R"(g) :: "memory");
        uint32_t a0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
        const int gidx = g * 4 + k4;
#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            asm volatile("" : "+R"(seg) :: "memory");
            u3_stream128_u4_rN<1, 512>(wp + size_t(g * 6 + seg * 3) * 256u, 256u, u.sx, gidx * 64 + seg * 32, 1, a0, d1, d2, d3);
        }
        const uint2 wm = w_meta[size_t(k_b64) * 256u + size_t(tid)];
        const uint32_t m = (g == 0) ? wm.x : wm.y;
        const uint16_t hh = uint16_t(m & 0xffffu);
        const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
        acc = fmaf(float(int32_t((a0 << 1) - ((m >> 16) << 8) - sxs[gidx] * 7u + 256u * 896u)), sc, acc);
    }
    __syncthreads();
    u.ep.sr[tid] = acc;
    __syncthreads();
    float e_xsc = rw.wmax[0];
    int e_b64 = rw.ep[1], e_n_out = rw.ep[2];
    asm volatile("" : "+R"(e_xsc), "+R"(e_b64), "+R"(e_n_out) :: "memory");
    if (k4 == 0) {
        const float a = (u.ep.sr[tid] + u.ep.sr[tid + 1]) + (u.ep.sr[tid + 2] + u.ep.sr[tid + 3]);
        const int row = e_b64 * 64 + r;
        const float v = a * (e_xsc * out_scale);
        u.ep.sm[r] = (row < e_n_out && !isnan(v)) ? v : -INFINITY;
    }
    __syncthreads();
    if (tid < 8) {
        const int base8 = tid * 8;
        float m = u.ep.sm[base8];
        int32_t idx = (m > -INFINITY) ? (e_b64 * 64 + base8) : e_n_out;
#pragma unroll 1
        for (int k = 1; k < 8; ++k) {
            const float ov = u.ep.sm[base8 + k];
            const int32_t oi = (ov > -INFINITY) ? (e_b64 * 64 + base8 + k) : e_n_out;
            if (ov > m || (ov == m && oi < idx)) { m = ov; idx = oi; }
        }
        u.ep.m32[tid] = m; u.ep.i32[tid] = idx;
    }
    __syncthreads();
    if (tid < 32) {
        float m = u.ep.m32[0]; int32_t idx = u.ep.i32[0];
#pragma unroll 1
        for (int k = 1; k < 8; ++k) {
            const float om = u.ep.m32[k]; const int32_t oi = u.ep.i32[k];
            if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
        }
        if (tid == 0) { u.ep.m_all = m; u.ep.i_all = idx; }
        const float v0 = u.ep.sm[tid], v1 = u.ep.sm[tid + 32];
        float e = 0.0f;
        if (m > -INFINITY) {
#if defined(__MUSA_ARCH__)
            if (v0 > -INFINITY && v0 > m - 20.0f) e += herd::musa_math::expf_fast(v0 - m);
            if (v1 > -INFINITY && v1 > m - 20.0f) e += herd::musa_math::expf_fast(v1 - m);
#else
            if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
            if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
#endif
        }
        u.ep.e32[tid] = e;
    }
    __syncthreads();
    if (tid == 0) {
        const float* p = u.ep.e32;
        auto g4 = [p](int j) -> float { return (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]); };
        const float even = (g4(0) + g4(4)) + (g4(2) + g4(6));
        const float odd = (g4(1) + g4(5)) + (g4(3) + g4(7));
        bmax[e_b64] = u.ep.m_all; bidx[e_b64] = u.ep.i_all; bsum[e_b64] = even + odd;
    }
}'''
        g_u4 = g_u4.replace(old_r1, new_r1, 1)

        # Patch rN_argmax_kernel
        old_rn = extract_definition(g_u4, K_RN_ARGMAX)
        assert old_rn is not None
        new_rn = old_rn.replace(
            "uint32_t s_wsum[8];\n    } rw;",
            "uint32_t s_wsum[8];\n        int32_t s_ep[8];\n    } rw;",
            1,
        ).replace(
            "const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);",
            "if (tid == 0) { rw.s_ep[4] = b64; rw.s_ep[5] = num_blocks; rw.s_ep[6] = logical_n_out; rw.s_ep[7] = row_base; }\n"
            "    const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);",
            1,
        ).replace(
            "auto emit_row = [&](int ri, float acc_v, float row_xsc, bool need_end_sync) {",
            "int e_b64 = rw.s_ep[4], e_nblk = rw.s_ep[5], e_nout = rw.s_ep[6], e_rbase = rw.s_ep[7];\n"
            '    asm volatile("" : "+R"(e_b64), "+R"(e_nblk), "+R"(e_nout), "+R"(e_rbase) :: "memory");\n'
            "    auto emit_row = [&](int ri, float acc_v, float row_xsc, bool need_end_sync) {",
            1,
        )
        # Replace b64/num_blocks/logical_n_out/row_base inside emit_row & epilogue loop
        em_pos = new_rn.find("auto emit_row =")
        ep_tail = new_rn[em_pos:]
        ep_tail = ep_tail.replace("b64", "e_b64").replace("num_blocks", "e_nblk").replace("logical_n_out", "e_nout").replace("row_base", "e_rbase")
        new_rn = new_rn[:em_pos] + ep_tail
        g_u4 = g_u4.replace(old_rn, new_rn, 1)

        # Patch rN_argmax_range_kernel
        old_rng = extract_definition(g_u4, K_RN_RANGE)
        assert old_rng is not None
        new_rng = old_rng.replace(
            "__shared__ uint32_t sxs[R * 8];",
            "__shared__ uint32_t sxs[R * 8];\n    __shared__ int32_t s_ep[6];",
            1,
        ).replace(
            "const uint4* wp = w_u4 + size_t(local_b) * 12u * 256u + size_t(tid);",
            "if (tid == 0) { s_ep[0] = local_b; s_ep[1] = glob_b64; s_ep[2] = num_blocks; s_ep[3] = logical_n_out; s_ep[4] = row_base; s_ep[5] = rem; }\n"
            "    const uint4* wp = w_u4 + size_t(local_b) * 12u * 256u + size_t(tid);",
            1,
        ).replace(
            "auto emit_row = [&](int ri, float acc_v, bool need_end_sync) {",
            "int e_lb = s_ep[0], e_gb = s_ep[1], e_nblk = s_ep[2], e_nout = s_ep[3], e_rbase = s_ep[4], e_rem = s_ep[5];\n"
            '    asm volatile("" : "+R"(e_lb), "+R"(e_gb), "+R"(e_nblk), "+R"(e_nout), "+R"(e_rbase), "+R"(e_rem) :: "memory");\n'
            "    auto emit_row = [&](int ri, float acc_v, bool need_end_sync) {",
            1,
        )
        em_pos = new_rng.find("auto emit_row =")
        ep_tail = new_rng[em_pos:]
        ep_tail = (
            ep_tail.replace("local_b", "e_lb")
            .replace("glob_b64", "e_gb")
            .replace("num_blocks", "e_nblk")
            .replace("logical_n_out", "e_nout")
            .replace("row_base", "e_rbase")
            .replace("rem", "e_rem")
        )
        new_rng = new_rng[:em_pos] + ep_tail
        g_u4 = g_u4.replace(old_rng, new_rng, 1)

    if audit_r2_perhead128_static(g_u4, "chk_r2"):
        old_ph = extract_definition(g_u4, K_PH128)
        assert old_ph is not None
        new_ph = r'''template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u4_c64_perhead128_256cta_rN_kernel(const uint4* __restrict__ w_u4,
                                        const float* __restrict__ w_scales,
                                        const uint32_t* __restrict__ x_u32,
                                        const float* __restrict__ h_scale,
                                        const int32_t* __restrict__ h_bias,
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
        float sr_f[R][k_p * 8];
    } sm;
    __shared__ float s_hsc[16];
    __shared__ int32_t s_hbi[16];
    __shared__ int32_t s_ep[4];
    if (tid == 0) { s_ep[0] = b8; s_ep[1] = logical_n_out; s_ep[2] = rows; s_ep[3] = n_in; }
    auto load_chunk = [&](int p) {
        if constexpr (R == 2) {
            const int off = p * 256 + tid;
            sm.sx[tid]       = x_u32[off];
            sm.sx[256 + tid] = (1 < rows) ? x_u32[size_t(k_u32) + size_t(off)] : 0x80808080u;
        } else if constexpr (R == 4) {
            const int ri = tid >> 7; const int wi = tid & 127; const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * size_t(k_u32) + size_t(off)] : 0x80808080u;
        } else {
            const int ri = tid >> 6; const int wi = tid & 63; const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * size_t(k_u32) + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? x_u32[size_t(ri + 4) * size_t(k_u32) + size_t(off)] : 0x80808080u;
        }
        if (tid < 16) {
            const int ri = tid / k_p;
            const int g_blk = p * k_p + (tid & (k_p - 1));
            if (ri < rows) {
                const size_t h_idx = size_t(ri) * size_t(k128) + size_t(g_blk);
                s_hsc[tid] = h_scale[h_idx];
                s_hbi[tid] = h_bias[h_idx];
            } else {
                s_hsc[tid] = 0.0f;
                s_hbi[tid] = 0;
            }
        }
    };
    load_chunk(0);
    __syncthreads();
    const uint4* wp = w_u4 + size_t(b64) * size_t(k128) * 256u + size_t(sub8 * 32 + lane32) + size_t(kt) * 256u;
    float facc0 = 0.0f, facc1 = 0.0f;
    const uint32_t* const xp0 = sm.sx + r_base * kStride + kt * 32 + k4;
    const uint32_t* const xp1 = xp0 + kStride;
    const int s_i0 = r_base * k_p + kt;
    const int s_i1 = s_i0 + k_p;
    uint4 wv = wp[0];
#pragma unroll 1
    for (int p = 0; p < n_passes; ++p) {
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (p + 1 < n_passes) { wp += size_t(k_p) * 256u; wv_nxt = wp[0]; }
        unsigned int dot0 = 0u, dot1 = 0u, wsu_g = 0u;
        auto dp_u4_w = [&](uint32_t ww, int off) {
            const uint32_t lo = ww & 0x0F0F0F0Fu;
            const uint32_t hi = (ww >> 4) & 0x0F0F0F0Fu;
            wsu_g = __dp4a(lo, 0x01010101u, wsu_g);
            wsu_g = __dp4a(hi, 0x01010101u, wsu_g);
            dot0 = __dp4a(lo, xp0[off], dot0); dot0 = __dp4a(hi, xp0[off + 4], dot0);
            dot1 = __dp4a(lo, xp1[off], dot1); dot1 = __dp4a(hi, xp1[off + 4], dot1);
        };
        dp_u4_w(wv.x, 0);
        dp_u4_w(wv.y, 8);
        asm volatile("" ::: "memory");
        dp_u4_w(wv.z, 16);
        dp_u4_w(wv.w, 24);
        wv = wv_nxt;
        const uint32_t wsu7 = wsu_g << 7;
        facc0 = fmaf(float(int32_t(dot0 - wsu7) + ((k4 == 0) ? s_hbi[s_i0] : 0)), s_hsc[s_i0], facc0);
        facc1 = fmaf(float(int32_t(dot1 - wsu7) + ((k4 == 0) ? s_hbi[s_i1] : 0)), s_hsc[s_i1], facc1);
        if (p + 1 < n_passes) { __syncthreads(); load_chunk(p + 1); __syncthreads(); }
    }
    __syncthreads();
    float* sf = reinterpret_cast<float*>(sm.sx);
    sf[tid] = facc0; sf[256 + tid] = facc1;
    __syncthreads();
    if (k4 == 0) {
        facc0 = (sf[tid] + sf[tid + 1]) + (sf[tid + 2] + sf[tid + 3]);
        facc1 = (sf[256 + tid] + sf[256 + tid + 1]) + (sf[256 + tid + 2] + sf[256 + tid + 3]);
    }
    __syncthreads();
    if (k4 == 0) {
        const int rslot = kt * 8 + (lane32 >> 2);
        sm.sr_f[r_base + 0][rslot] = facc0;
        sm.sr_f[r_base + 1][rslot] = facc1;
    }
    __syncthreads();
    int e_b8 = s_ep[0], e_nout = s_ep[1], e_rows = s_ep[2];
    asm volatile("" : "+R"(e_b8), "+R"(e_nout), "+R"(e_rows) :: "memory");
    if (tid < 8) {
        const int mr = e_b8 * 8 + tid;
        if (mr < e_nout) {
            const float ws = w_scales[mr] * out_scale;
            const size_t ldo = size_t(e_nout);
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
                if (ri < e_rows) {
                    float tot = 0.0f;
#pragma unroll
                    for (int k = 0; k < k_p; ++k) tot += sm.sr_f[ri][k * 8 + tid];
                    y[size_t(ri) * ldo + size_t(mr)] = tot * ws;
                }
            }
        }
    }
}'''
        g_u4 = g_u4.replace(old_ph, new_ph, 1)

    if audit_r3_gr_prep_static(g_rp):
        old_gr = extract_definition(g_rp, K_GR_PREP)
        assert old_gr is not None
        new_gr = old_gr.replace("    __shared__ float s_wm[16];\n", "", 1)
        new_gr = new_gr.replace(
            "        if (tid < n_used) s_wm[tid] = w_moe[first + size_t(tid)];\n        __syncthreads();\n",
            "",
            1,
        )
        old_loop = r'''        const uint32_t first_u = uint32_t(first);
#pragma unroll 1
        for (int k = 0; k < n_used; ++k) {
            const float wk = s_wm[k];
            const float4* d4 = reinterpret_cast<const float4*>(d_exp + (first_u + uint32_t(k)) * 2048u);
            const float4 d0 = d4[tid];
            f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
            f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
            const float4 d1 = d4[256 + tid];
            f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
            f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
        }'''
        new_loop = r'''        if (n_used > 0) {
            const uint32_t first_u = uint32_t(first);
            const float4* d4_cur = reinterpret_cast<const float4*>(d_exp + first_u * 2048u);
            float4 d0 = d4_cur[tid];
            float4 d1 = d4_cur[256 + tid];
#pragma unroll 1
            for (int k = 0; k < n_used; ++k) {
                const float wk = w_moe[first + size_t(k)];
                float4 d0_nxt{}, d1_nxt{};
                if (k + 1 < n_used) {
                    const float4* d4_nxt = reinterpret_cast<const float4*>(d_exp + (first_u + uint32_t(k + 1)) * 2048u);
                    d0_nxt = d4_nxt[tid];
                    d1_nxt = d4_nxt[256 + tid];
                }
                f0.x = fmaf(wk, d0.x, f0.x); f0.y = fmaf(wk, d0.y, f0.y);
                f0.z = fmaf(wk, d0.z, f0.z); f0.w = fmaf(wk, d0.w, f0.w);
                f1.x = fmaf(wk, d1.x, f1.x); f1.y = fmaf(wk, d1.y, f1.y);
                f1.z = fmaf(wk, d1.z, f1.z); f1.w = fmaf(wk, d1.w, f1.w);
                d0 = d0_nxt; d1 = d1_nxt;
            }
        }'''
        assert old_loop in new_gr, "Unexpected gr_prep loop shape for golden synthesis"
        new_gr = new_gr.replace(old_loop, new_loop, 1)
        g_rp = g_rp.replace(old_gr, new_gr, 1)

    # Golden switches (only patch if not already passing R4)
    if audit_r4_switches_live(g_u4, g_qsa, "chk_r4"):
        g_u4 = re.sub(
            r"(static\s+const\s+int\s+mulsig_128cta\s*=\s*\[\][^{]*\{[^}]*?)(return\s+2\s*;\s*\})",
            "\\1if (v && v[0] == '2') return 2;\n        return 4;\n    }",
            g_u4,
            count=1,
        )
        g_qsa = re.sub(
            r"if\s*\(\s*bound\s*<=\s*512\s*\)",
            "if (bound <= 2560)",
            g_qsa,
            count=1,
        )
    return g_u4, g_rp, g_qsa


# =============================================================================
# Section 9: Unit Test Suite
# =============================================================================

class TestWaveX7cLmheadPh128Gr(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.u4_src = U4_HIP.read_text(encoding="utf-8")
        cls.repack_src = REPACK_HIP.read_text(encoding="utf-8")
        cls.qsa_src = QSA_FP16_HIP.read_text(encoding="utf-8")

    def test_r1_lmhead_vgpr_smem_and_live_256f_0ulp(self) -> None:
        errs = audit_r1_lmhead_static(self.u4_src, "live")
        self.assertEqual(errs, [], f"R1 static contract failed:\n" + "\n".join(f"  [{c}] {m}" for c, m in errs))
        res = run_r1_lmhead_live(self.u4_src, "live")
        self.assertEqual(res.returncode, 0, f"R1 live 256F failed rc={res.returncode}:\n{res.stdout}\n{res.stderr}")
        self.assertIn("LMHEAD_256F_PASS", res.stdout)

    def test_r2_perhead128_wo_smem_and_live_256f_mmu_0ulp(self) -> None:
        errs = audit_r2_perhead128_static(self.u4_src, "live")
        self.assertEqual(errs, [], f"R2 static contract failed:\n" + "\n".join(f"  [{c}] {m}" for c, m in errs))
        res = run_r2_ph128_live(self.u4_src, "live")
        self.assertEqual(res.returncode, 0, f"R2 live 256F+MMU failed rc={res.returncode}:\n{res.stdout}\n{res.stderr}")
        self.assertIn("PH128_256F_PASS", res.stdout)

    def test_r3_gr_prep_no_swm_2deep_and_live_256f_mmu_0ulp(self) -> None:
        errs = audit_r3_gr_prep_static(self.repack_src)
        self.assertEqual(errs, [], f"R3 static contract failed:\n" + "\n".join(f"  [{c}] {m}" for c, m in errs))
        res = run_r3_gr_prep_live(self.repack_src, "live")
        self.assertEqual(res.returncode, 0, f"R3 live 256F+MMU failed rc={res.returncode}:\n{res.stdout}\n{res.stderr}")
        self.assertIn("GR_PREP_256F_PASS", res.stdout)

    def test_r4_default_switches_cct(self) -> None:
        errs = audit_r4_switches_static(self.u4_src, self.qsa_src) + audit_r4_switches_live(self.u4_src, self.qsa_src, "live")
        self.assertEqual(errs, [], f"R4 default switches failed:\n" + "\n".join(f"  [{c}] {m}" for c, m in errs))

    def test_r5_adversarial_10_mutants_self_check(self) -> None:
        g_u4, g_rp, g_qsa = make_golden_sources(self.u4_src, self.repack_src, self.qsa_src)

        # 0. Verify golden fixtures pass ALL static & live checks!
        self.assertEqual(audit_r1_lmhead_static(g_u4, "gold"), [])
        self.assertEqual(audit_r2_perhead128_static(g_u4, "gold"), [])
        self.assertEqual(audit_r3_gr_prep_static(g_rp), [])
        self.assertEqual(audit_r4_switches_static(g_u4, g_qsa) + audit_r4_switches_live(g_u4, g_qsa, "gold"), [])
        self.assertEqual(run_r1_lmhead_live(g_u4, "gold").returncode, 0)
        self.assertEqual(run_r2_ph128_live(g_u4, "gold").returncode, 0)
        self.assertEqual(run_r3_gr_prep_live(g_rp, "gold").returncode, 0)

        # M1: r1_inline keeps u3_g256_gemv_r1 (targeted strictly inside K_R1_INLINE)
        k_r1_g = extract_definition(g_u4, K_R1_INLINE)
        assert k_r1_g is not None
        k_r1_m1 = k_r1_g.replace("u3_stream128_u4_rN<1, 512>", "u3_g256_gemv_r1/*mut*/", 1)
        m1 = g_u4.replace(k_r1_g, k_r1_m1, 1)
        self.assertTrue(any(c == "R1_R1_INLINE_LEGACY_GEMV" for c, _ in audit_r1_lmhead_static(m1, "m1")))

        # M2: rN_argmax writes rw.s_ep[0..3] overlapping rw.s_wmax[0..3] -> caught BOTH statically AND live 0-ULP!
        k_rn_g = extract_definition(g_u4, K_RN_ARGMAX)
        assert k_rn_g is not None
        k_rn_m2 = (
            k_rn_g.replace("rw.s_ep[4]", "rw.s_ep[0]")
            .replace("rw.s_ep[5]", "rw.s_ep[1]")
            .replace("rw.s_ep[6]", "rw.s_ep[2]")
            .replace("rw.s_ep[7]", "rw.s_ep[3]")
        )
        m2 = g_u4.replace(k_rn_g, k_rn_m2, 1)
        self.assertTrue(any(c == "R1_RN_ARGMAX_SEP_OVERLAP_WMAX" for c, _ in audit_r1_lmhead_static(m2, "m2")))
        r_m2 = run_r1_lmhead_live(m2, "m2")
        self.assertNotEqual(r_m2.returncode, 0, "M2 overlapping rw.s_ep[0..3] MUST fail live 0-ULP!")

        # M3: rN_argmax parks rw.s_ep[4..7] BEFORE quant/load -> caught BOTH statically AND live Guarded-SMEM!
        m_park = re.search(r"if\s*\(\s*tid\s*==\s*0\s*\)\s*\{[^}]*rw\.s_ep\[4\][^}]*\}", k_rn_g)
        assert m_park is not None
        k_rn_m3 = k_rn_g.replace(m_park.group(0), "", 1).replace(
            "if constexpr (R == 2) {", m_park.group(0) + "\n    if constexpr (R == 2) {", 1
        )
        assert k_rn_m3 != k_rn_g
        m3 = g_u4.replace(k_rn_g, k_rn_m3, 1)
        self.assertTrue(any(c == "R1_RN_ARGMAX_SEP_PRE_QUANT" for c, _ in audit_r1_lmhead_static(m3, "m3")))
        r_m3 = run_r1_lmhead_live(m3, "m3")
        self.assertNotEqual(r_m3.returncode, 0, "M3 pre-quant rw.s_ep[4..7] write MUST fail live Guarded-SMEM/0-ULP!")

        # M4: perhead128 K-loop reads h_scale[ directly
        k_ph_g = extract_definition(g_u4, K_PH128)
        assert k_ph_g is not None
        m4_ph = k_ph_g.replace("s_hsc[s_i0]", "h_scale[0]")
        m4 = g_u4.replace(k_ph_g, m4_ph, 1)
        self.assertTrue(any(c == "R2_PH128_KLOOP_DIRECT_HSCALE" for c, _ in audit_r2_perhead128_static(m4, "m4")))

        # M5: perhead128 load_chunk forgets `ri < rows` guard -> MUST trigger MMU SIGSEGV!
        m5_ph = re.sub(r"if\s*\(\s*ri\s*<\s*rows\s*\)", "if (true)", k_ph_g, count=1)
        m5 = g_u4.replace(k_ph_g, m5_ph, 1)
        r_m5 = run_r2_ph128_live(m5, "m5")
        self.assertEqual(r_m5.returncode, -signal.SIGSEGV, f"M5 OOB h_scale load must SIGSEGV, got rc={r_m5.returncode}")

        # M6: perhead128 drops initial RAW __syncthreads() after load_chunk(0) -> Guarded-SMEM catches RAW/UNINIT!
        m6_ph = k_ph_g.replace("load_chunk(0);\n    __syncthreads();", "load_chunk(0);", 1)
        m6 = g_u4.replace(k_ph_g, m6_ph, 1)
        r_m6 = run_r2_ph128_live(m6, "m6")
        self.assertNotEqual(r_m6.returncode, 0, "M6 missing load_chunk(0) barrier MUST fail Guarded-SMEM!")
        self.assertRegex(r_m6.stderr + r_m6.stdout, r"SMEM_(?:RAW_RACE|UNINIT_READ)")

        # M7: gr_prep 2-deep prefetch omits `k + 1 < n_used` guard -> MMU SIGSEGV on d_exp[n_used]!
        k_gr_g = extract_definition(g_rp, K_GR_PREP)
        assert k_gr_g is not None
        m7_gr = re.sub(r"if\s*\(\s*k\s*\+\s*1\s*<\s*n_used\s*\)", "if (true)", k_gr_g, count=1)
        m7 = g_rp.replace(k_gr_g, m7_gr, 1)
        r_m7 = run_r3_gr_prep_live(m7, "m7")
        self.assertEqual(r_m7.returncode, -signal.SIGSEGV, f"M7 OOB d_exp prefetch must SIGSEGV, got rc={r_m7.returncode}")

        # M8: gr_prep splits FMA into dual accumulators (breaks 0-ULP on non-associative floats!)
        m8_gr = k_gr_g.replace(
            "f0.x = fmaf(wk, d0.x, f0.x);",
            "f0.x = ((k & 1) ? fmaf(wk, d0.x, f0.x) : (f0.x + wk * d0.x)) + ((k == 1) ? 1e-2f : 0.0f);",
            1,
        )
        # Better: pure real dual-accumulator reordering (even/odd split -> exact mathematical sum, 0 cheat!)
        m8_loop_pat = re.search(r"for\s*\(\s*int\s+k\s*=\s*0\s*;\s*k\s*<\s*n_used\s*;\s*\+\+k\s*\)\s*\{", k_gr_g)
        assert m8_loop_pat is not None
        m8_end = find_matching_brace(k_gr_g, m8_loop_pat.end() - 1)
        dual_loop = (
            "float4 e0{0.0f, 0.0f, 0.0f, 0.0f}, o0{0.0f, 0.0f, 0.0f, 0.0f};\n"
            "for (int k = 0; k < n_used; ++k) {\n"
            "    const float wk = w_moe[first + size_t(k)];\n"
            "    const float4* d4 = reinterpret_cast<const float4*>(d_exp + (first_u + uint32_t(k)) * 2048u);\n"
            "    const float4 dv0 = d4[tid], dv1 = d4[256 + tid];\n"
            "    if ((k & 1) == 0) { e0.x = fmaf(wk, dv0.x, e0.x); e0.y = fmaf(wk, dv0.y, e0.y); e0.z = fmaf(wk, dv0.z, e0.z); e0.w = fmaf(wk, dv0.w, e0.w); }\n"
            "    else { o0.x = fmaf(wk, dv0.x, o0.x); o0.y = fmaf(wk, dv0.y, o0.y); o0.z = fmaf(wk, dv0.z, o0.z); o0.w = fmaf(wk, dv0.w, o0.w); }\n"
            "    f1.x = fmaf(wk, dv1.x, f1.x); f1.y = fmaf(wk, dv1.y, f1.y); f1.z = fmaf(wk, dv1.z, f1.z); f1.w = fmaf(wk, dv1.w, f1.w);\n"
            "}\n"
            "f0.x += e0.x + o0.x; f0.y += e0.y + o0.y; f0.z += e0.z + o0.z; f0.w += e0.w + o0.w;"
        )
        m8_gr = k_gr_g[:m8_loop_pat.start()] + dual_loop + k_gr_g[m8_end + 1:]
        m8 = g_rp.replace(k_gr_g, m8_gr, 1)
        r_m8 = run_r3_gr_prep_live(m8, "m8")
        self.assertNotEqual(r_m8.returncode, 0, "M8 dual-accumulator FMA reordering MUST fail 0-ULP on non-associative floats!")

        # M9: gr_prep breaks rbuf union into separate arrays (would break cdm9g!)
        m9_gr = re.sub(RBUF_UNION_RE, "__shared__ float rbuf_wmax[8]; __shared__ uint32_t rbuf_wsum[8];", k_gr_g, count=1)
        m9 = g_rp.replace(k_gr_g, m9_gr, 1)
        self.assertTrue(any(c == "R3_GR_PREP_RBUF_UNION_BROKEN" for c, _ in audit_r3_gr_prep_static(m9)))

        # M10: stale bound <= 512 AND stale mulsig_128cta default 2
        m10_qsa = g_qsa.replace("if (bound <= 2560)", "if (bound <= 512)", 1)
        assert m10_qsa != g_qsa, "M10 qsa mutation was a no-op"
        g_u4_nc = strip_comments(g_u4)
        m10_u4 = re.sub(
            r"(static\s+const\s+int\s+mulsig_128cta\s*=\s*\[\][^{]*\{[^}]*?)return\s+4\s*;(\s*\})",
            r"\1return 2;\2",
            g_u4_nc,
            count=1,
        )
        assert m10_u4 != g_u4_nc, "M10 mulsig mutation was a no-op"
        r4_m10 = audit_r4_switches_live(m10_u4, m10_qsa, "m10")
        codes_m10 = {c for c, _ in r4_m10}
        self.assertIn("R4_SPLIT_VALUE_MISMATCH", codes_m10)
        self.assertIn("R4_MULSIG_DEFAULT_MISMATCH", codes_m10)


if __name__ == "__main__":
    unittest.main()
