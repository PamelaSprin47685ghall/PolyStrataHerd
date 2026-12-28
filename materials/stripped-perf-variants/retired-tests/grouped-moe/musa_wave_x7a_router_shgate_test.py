#!/usr/bin/env python3
"""Adversarial TDD Acceptance Suite for Wave X7-A Contract B (`features/grouped-moe/src/imma_repack.hip`).

Covers:
  - Layer 1 in-place barrier/sync reduction on:
      * `inline_quant_fp32_2048_r2_half0` (double-buffered `s_wsum[16]`, <= 128 B SMEM, <= 4 barriers)
      * `inline_quant_fp32_2048_r4_qtr0` (exact 19-arg non-template signature, CF-06b shfl_xor + `s_wsum[16]`,
        zero `half_smem`, <= 128 B SMEM, <= 8 barriers @ rows=4, zero divergent barrier / WAR across rows 1..4)
      * `imma_u8_router_shgate_inline_rN_kernel` (`sm.sf[R*8]` inside 2,048 B union, merged <= 2-barrier
        `blk == 0` `sh_gate`, preserving legacy `m2_o20`/`m5a3`/`m10a3` anchors)
  - Layer 2 new 1-pass zero-swap fast kernel:
      * `imma_u8_router_shgate_fast_rN_kernel<SHGATE_BF16, R>` (`R in {2, 4}`, `__launch_bounds__(256, 4)`,
        0 LMEM, 0 atomics, 0 `__shfl_down|up|ballot`, SMEM <= 5,120 B @ R=2 / <= 9,600 B @ R=4,
        0 barriers inside SK8 K-loop, distributed `sh_gate` on `blk < rows` + disjoint `xn_u32_out`
        writeback with small-`grid_x` fallback, dynamic `max_barriers <= 5`)
  - Fail-closed host dispatch:
      * `imma_u8_router_and_shgate` (`HERD_MUSA_ROUTER_FAST` in {unset, "", "1", "0", invalid})
  - Live 256-Fiber Byte-Level Guarded-SMEM + MMU Tail-Guard C++20 0-ULP Bit-Identical Witness
    executing full multi-CTA grids (`blk = 0..grid_x-1`, `by = 0..grid_y-1`) against exact oracle.
  - Adversarial single-fault mutant self-checks proving every static, runtime, and dispatch guard bites.

Zero remote GPU required; compiles and runs locally via host g++ (C++20).
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
REPACK_HPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hpp"

R2_QUANT_HELPER = "inline_quant_fp32_2048_r2_half0"
R4_QUANT_HELPER = "inline_quant_fp32_2048_r4_qtr0"
INLINE_RN_KERNEL = "imma_u8_router_shgate_inline_rN_kernel"
FAST_RN_KERNEL = "imma_u8_router_shgate_fast_rN_kernel"
DISPATCH_FN = "imma_u8_router_and_shgate"
ENV_ROUTER_FAST = "HERD_MUSA_ROUTER_FAST"

ORDERED_REQS = (
    "R1_LAYER1_INPLACE_OPT",
    "R2_LAYER2_FAST_KERNEL_STATIC",
    "R3_DISPATCH_FAIL_CLOSED_CCT",
    "R4_LIVE_256T_GUARDED_SMEM_0ULP",
    "R5_ADVERSARIAL_MUTANTS_SELF_CHECK",
)

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x7a_router_shgate_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Section 1: C++ Preprocessor Slicing, AST Extraction, SMEM & Compile Helpers
# =============================================================================

MUSA_DEV_MACROS: Dict[str, Optional[int]] = {
    "__MUSA_BUILD__": 1,
    "__MUSACC__": 1,
    "__MUSA_ARCH__": 210,
    "__CUDACC__": 1,
    "__HIPCC__": None,
    "__CUDA_ARCH__": 610,
}

SHFL_NON_XOR_RE = re.compile(r"\b__shfl(?:_down|_up)?(?:_sync)?\b")
BALLOT_RE = re.compile(r"\b(?:__ballot_sync|__ballot|__all_sync|__any_sync)\b")
ATOMIC_RE = re.compile(r"\batomic(?:Add|Sub|Or|And|Xor|Min|Max|CAS|Exch|Inc|Dec)\s*\(")
HALF_SMEM_RE = re.compile(r"\bimma_block_(?:max|sum_u)_256_half_smem\b")


def strip_comments(src: str) -> str:
    """Strip // and /* */ comments while preserving strings and line structure."""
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
    e = expr.strip()

    def repl_defined(m: re.Match) -> str:
        name = m.group(1) or m.group(2)
        return "1" if macros.get(name) is not None else "0"

    e = re.sub(r"defined\s*\(\s*(\w+)\s*\)|defined\s+(\w+)", repl_defined, e)

    def repl_id(m: re.Match) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        val = macros.get(tok)
        return str(val if val is not None else 0)

    e = re.sub(r"\b[A-Za-z_]\w*\b", repl_id, e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_view(src: str, macros: Dict[str, Optional[int]]) -> str:
    """Slice #if/#ifdef/#ifndef/#elif/#else/#endif branches for a given macro map."""
    out: List[str] = []
    stack: List[Tuple[bool, bool]] = []

    def active() -> bool:
        return all(cur for cur, _ in stack)

    for line in src.splitlines(keepends=True):
        s = line.lstrip()
        if s.startswith("#"):
            m_if = re.match(r"#\s*(ifdef|ifndef|if)\b(.*)", s)
            m_elif = re.match(r"#\s*elif\b(.*)", s)
            m_else = re.match(r"#\s*else\b", s)
            m_endif = re.match(r"#\s*endif\b", s)
            if m_if:
                kind, rest = m_if.group(1), m_if.group(2).strip()
                if not active():
                    stack.append((False, True))
                else:
                    if kind == "ifdef":
                        cond = macros.get(rest.split()[0]) is not None
                    elif kind == "ifndef":
                        cond = macros.get(rest.split()[0]) is None
                    else:
                        cond = _eval_pp_expr(rest, macros)
                    stack.append((cond, cond))
                out.append("\n")
                continue
            if m_elif and stack:
                _, taken = stack.pop()
                if taken or not active():
                    stack.append((False, True))
                else:
                    cond = _eval_pp_expr(m_elif.group(1), macros)
                    stack.append((cond, cond))
                out.append("\n")
                continue
            if m_else and stack:
                _, taken = stack.pop()
                if taken or not active():
                    stack.append((False, True))
                else:
                    stack.append((True, True))
                out.append("\n")
                continue
            if m_endif and stack:
                stack.pop()
                out.append("\n")
                continue
        out.append(line if active() else "\n")
    return "".join(out)


def _find_matching(src: str, start: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i, n = start, len(src)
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
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_definition(src: str, name: str, required: bool = True) -> Optional[str]:
    """Extract full C++/HIP function or struct definition (including template/attributes)."""
    pat = re.compile(rf"\b{re.escape(name)}\s*(?:\(|\{{)")
    for m in pat.finditer(src):
        if m.group(0).endswith("("):
            close_p = _find_matching(src, m.end() - 1, "(", ")")
            if close_p < 0:
                continue
            j = close_p + 1
            while j < len(src) and src[j] in " \t\r\n":
                j += 1
            for kw in ("noexcept", "const"):
                if src[j:].startswith(kw):
                    j += len(kw)
                    while j < len(src) and src[j] in " \t\r\n":
                        j += 1
            if j >= len(src) or src[j] != "{":
                continue
            close_b = _find_matching(src, j, "{", "}")
            if close_b < 0:
                continue
        else:
            close_b = _find_matching(src, m.end() - 1, "{", "}")
            if close_b < 0:
                continue
            if close_b + 1 < len(src) and src[close_b + 1] == ";":
                close_b += 1

        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix = src[line_start:m.start()].strip()
        if prefix.endswith("return") or prefix.endswith("=") or prefix.endswith("::"):
            continue
        # Walk backwards over qualifiers / template header
        cur = line_start
        for _ in range(8):
            prev_end = cur - 1
            if prev_end <= 0:
                break
            prev_start = src.rfind("\n", 0, prev_end) + 1
            pline = src[prev_start:prev_end].strip()
            if not pline:
                break
            if any(
                pline.startswith(tok)
                for tok in (
                    "template", "__global__", "__device__", "__host__", "__forceinline__",
                    "static ", "inline ", "struct ", "void ", "bool ", "float ", "float4 ",
                    "uint32_t ", "int ", "size_t ",
                )
            ) or "__launch_bounds__" in pline:
                cur = prev_start
                if pline.startswith("template"):
                    break
            else:
                break
        return src[cur:close_b + 1]
    if required:
        raise AssertionError(f"Definition not found: {name}")
    return None


def index_local_functions(src: str) -> Dict[str, str]:
    funcs: Dict[str, str] = {}
    pat = re.compile(
        r"(?m)^(?:template\s*<[^>{;]+>\s*\n)?(?:static\s+|inline\s+|__device__\s+|__host__\s+|__global__\s+|__forceinline__\s+)*"
        r"(?:void|bool|int|int32_t|uint32_t|uint64_t|size_t|float|float4|uint4|__half)\s+"
        r"(?:__launch_bounds__\s*\([^)]*\)\s*)?([A-Za-z_]\w*)\s*\("
    )
    for m in pat.finditer(src):
        nm = m.group(1)
        if nm in ("if", "for", "while", "switch", "return"):
            continue
        if nm not in funcs:
            d = extract_definition(src[m.start():], nm, required=False)
            if d:
                funcs[nm] = d
    return funcs


def collect_transitive_callees(
    root_name: str,
    root_body: str,
    funcs: Dict[str, str],
    *,
    skip_device: bool = False,
) -> List[Tuple[str, str]]:
    visited: Set[str] = {root_name}
    queue: List[str] = [root_body]
    found: List[Tuple[str, str]] = []
    call_pat = re.compile(r"\b([A-Za-z_]\w*)\s*(?:<[^;{}()]*>)?\s*\(")
    while queue:
        cur = queue.pop(0)
        for m in call_pat.finditer(cur):
            callee = m.group(1)
            if callee in visited:
                continue
            if callee in funcs:
                cbody = funcs[callee]
                if skip_device and ("__global__" in cbody or "__device__" in cbody):
                    continue
                visited.add(callee)
                found.append((callee, cbody))
                queue.append(cbody)
    return found


def extract_if_block(src: str, cond_regex: str) -> Optional[Tuple[str, int, int]]:
    m = re.search(cond_regex, src)
    if not m:
        return None
    j = m.end()
    while j < len(src) and src[j] in " \t\r\n":
        j += 1
    if j >= len(src) or src[j] != "{":
        return None
    end = _find_matching(src, j, "{", "}")
    if end < 0:
        return None
    return src[j:end + 1], m.start(), end + 1


def extract_shared_decls(kernel_src: str) -> List[str]:
    decls: List[str] = []
    i, n = 0, len(kernel_src)
    while i < n:
        m = re.search(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+", kernel_src[i:])
        if not m:
            break
        j = i + m.end()
        depth = 0
        end_semi = -1
        while j < n:
            if kernel_src[j] == "{":
                depth += 1
            elif kernel_src[j] == "}":
                depth -= 1
            elif kernel_src[j] == ";" and depth == 0:
                end_semi = j
                break
            j += 1
        if end_semi < 0:
            break
        decls.append(kernel_src[i + m.end():end_semi + 1].strip())
        i = end_semi + 1
    return decls


def find_local_stack_arrays(kernel_src: str) -> List[str]:
    brace = kernel_src.find("{")
    if brace < 0:
        return []
    body = kernel_src[brace:]
    cleaned: List[str] = []
    i, n = 0, len(body)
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


def compile_cached_cpp(source: str, tag: str, std: str = "c++20") -> pathlib.Path:
    digest = hashlib.sha256((std + "\n" + source).encode("utf-8")).hexdigest()[:16]
    exe = BUILD_CACHE / f"{tag}_{digest}"
    if exe.exists():
        return exe
    cpp_path = BUILD_CACHE / f"{tag}_{digest}.cpp"
    cpp_path.write_text(source, encoding="utf-8")
    tmp_exe = BUILD_CACHE / f"{tag}_{digest}.{os.getpid()}.tmp"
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
            "-Wno-unused-variable",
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


def measure_smem_bytes_gpp(src_blocks: Sequence[str], r_val: Optional[int], tag: str) -> int:
    """Measure exact static SMEM via host g++ sizeof(struct { ... }) across kernel + helpers."""
    decls: List[str] = []
    consts: List[str] = []
    for blk in src_blocks:
        decls.extend(extract_shared_decls(blk))
        for m in re.finditer(r"(?m)^\s*(?:static\s+)?constexpr\s+[^;]+;", blk):
            c = m.group(0).strip()
            if "R" in c and r_val is None:
                continue
            consts.append(re.sub(r"^\s*static\s+", "", c))
    if not decls:
        return 0
    lines = []
    if r_val is not None:
        lines.append(f"    static constexpr int R = {r_val};")
    seen_c: Set[str] = set()
    for c in consts:
        if c not in seen_c:
            seen_c.add(c)
            lines.append("    static " + c)
    for idx, d in enumerate(decls):
        # Disambiguate duplicate variable names across kernel + helpers
        d_renamed = re.sub(r"(\w+)\s*(\[[^\]]+\](?:\s*\[[^\]]+\])?)?\s*;$", rf"_sm_{idx}_\1\2;", d)
        lines.append("    " + d_renamed)
    cpp = (
        "#include <cstddef>\n#include <cstdint>\n#include <cstdio>\n"
        "struct SmemProbe {\n"
        + "\n".join(lines)
        + "\n};\n"
        'int main() { std::printf("%zu\\n", sizeof(SmemProbe)); return 0; }\n'
    )
    exe = compile_cached_cpp(cpp, tag)
    return int(subprocess.check_output([str(exe)], text=True).strip())


def mutate_once(text: str, pattern: str, repl: str, desc: str) -> str:
    out, cnt = re.subn(pattern, repl, text, count=1, flags=re.MULTILINE | re.DOTALL)
    if cnt != 1:
        raise AssertionError(f"Mutant anchor '{desc}' matched {cnt} times (expected 1)")
    return out


# =============================================================================
# Section 2: R1 & R2 Static Auditors (Layer 1 In-Place + Layer 2 Fast Kernel)
# =============================================================================

def audit_r1_layer1_static(repack_src: str, tag_prefix: str = "r1") -> List[Tuple[str, str]]:
    """Static audit for R1 (Layer 1 in-place optimization of r2_half0, r4_qtr0, inline_rN)."""
    errs: List[Tuple[str, str]] = []
    rp = strip_comments(preprocess_view(repack_src, MUSA_DEV_MACROS))

    # --- 1. inline_quant_fp32_2048_r2_half0 ---
    r2h = extract_definition(rp, R2_QUANT_HELPER, required=False)
    if r2h is None:
        errs.append(("R1_R2HALF_MISSING", f"{R2_QUANT_HELPER} missing in __MUSA_BUILD__ view"))
    else:
        if not re.search(r"\b__shared__\s+uint32_t\s+\w+\s*\[\s*16\s*\]", r2h):
            errs.append(("R1_R2HALF_NO_DOUBLE_BUF_WSUM", f"{R2_QUANT_HELPER} must double-buffer uint32_t s_wsum[16]"))
        smem_r2h = measure_smem_bytes_gpp([r2h], None, f"{tag_prefix}_r2h_smem")
        if smem_r2h > 128:
            errs.append(("R1_R2HALF_SMEM_EXCEEDED", f"{R2_QUANT_HELPER} SMEM {smem_r2h} B > 128 B"))
        if "__syncthreads()" in r2h:
            errs.append(("R1_R2HALF_EXTRA_BARRIER", f"{R2_QUANT_HELPER} still has redundant explicit __syncthreads() (must rely on shfl helper barriers only -> <=4 total)"))
        if HALF_SMEM_RE.search(r2h):
            errs.append(("R1_R2HALF_HALF_SMEM_FORBIDDEN", f"{R2_QUANT_HELPER} must not call half_smem"))
        if SHFL_NON_XOR_RE.search(r2h) or BALLOT_RE.search(r2h) or ATOMIC_RE.search(r2h):
            errs.append(("R1_R2HALF_FORBIDDEN_OP", f"{R2_QUANT_HELPER} contains forbidden shfl_down/up/ballot/atomic"))

    # --- 2. inline_quant_fp32_2048_r4_qtr0 ---
    r4q = extract_definition(rp, R4_QUANT_HELPER, required=False)
    if r4q is None:
        errs.append(("R1_R4QTR_MISSING", f"{R4_QUANT_HELPER} missing in __MUSA_BUILD__ view"))
    else:
        hdr_line = r4q[:r4q.find("{")]
        if re.search(r"\btemplate\s*<", hdr_line):
            errs.append(("R1_R4QTR_NON_TEMPLATE_BROKEN", f"{R4_QUANT_HELPER} must remain non-template (19 args, m10a3 compatibility)"))
        m_sig = re.search(rf"{R4_QUANT_HELPER}\s*\(([^)]*)\)", hdr_line, flags=re.DOTALL)
        if not m_sig or len([a for a in m_sig.group(1).split(",") if a.strip()]) != 19:
            errs.append(("R1_R4QTR_SIG_NOT_19_ARGS", f"{R4_QUANT_HELPER} must keep exact 19-parameter signature"))
        if HALF_SMEM_RE.search(r4q):
            errs.append(("R1_R4QTR_STILL_HALF_SMEM", f"{R4_QUANT_HELPER} still calls slow half_smem reduction (36 barriers!)"))
        if "imma_block_max_256_shfl" not in r4q or "imma_block_sum_u_256_shfl" not in r4q:
            errs.append(("R1_R4QTR_MISSING_SHFL_HELPERS", f"{R4_QUANT_HELPER} must use imma_block_max_256_shfl + imma_block_sum_u_256_shfl"))
        if not re.search(r"\b__shared__\s+uint32_t\s+\w+\s*\[\s*16\s*\]", r4q):
            errs.append(("R1_R4QTR_NO_DOUBLE_BUF_WSUM", f"{R4_QUANT_HELPER} must double-buffer uint32_t s_wsum[16]"))
        smem_r4q = measure_smem_bytes_gpp([r4q], None, f"{tag_prefix}_r4q_smem")
        if smem_r4q > 128:
            errs.append(("R1_R4QTR_SMEM_EXCEEDED", f"{R4_QUANT_HELPER} SMEM {smem_r4q} B > 128 B"))
        if find_local_stack_arrays(r4q):
            errs.append(("R1_R4QTR_LOCAL_ARRAY", f"{R4_QUANT_HELPER} declares local stack array"))
        if SHFL_NON_XOR_RE.search(r4q) or BALLOT_RE.search(r4q) or ATOMIC_RE.search(r4q):
            errs.append(("R1_R4QTR_FORBIDDEN_OP", f"{R4_QUANT_HELPER} contains forbidden shfl_down/up/ballot/atomic"))

    # --- 3. imma_u8_router_shgate_inline_rN_kernel ---
    inl = extract_definition(rp, INLINE_RN_KERNEL, required=False)
    if inl is None:
        errs.append(("R1_INLINE_RN_MISSING", f"{INLINE_RN_KERNEL} missing in __MUSA_BUILD__ view"))
    else:
        for r_val in (2, 4):
            smem_u = measure_smem_bytes_gpp([inl], r_val, f"{tag_prefix}_inl_r{r_val}_smem")
            if smem_u != 2048:
                errs.append(("R1_INLINE_RN_UNION_GREW", f"{INLINE_RN_KERNEL}<R={r_val}> union SMEM = {smem_u} B != 2048 B"))
        if not re.search(r"\bfloat\s+sf\s*\[\s*(?:R\s*\*\s*8|8\s*\*\s*R|32)\s*\]", inl):
            errs.append(("R1_INLINE_RN_SF_NOT_EXPANDED", f"{INLINE_RN_KERNEL} must expand sm.sf to R * 8 (or 32) inside sm union"))
        sg_blk = extract_if_block(inl, r"\bif\s*\(\s*blk\s*==\s*0\s*\)")
        if sg_blk is None:
            errs.append(("R1_INLINE_RN_SHGATE_BLK0_MISSING", f"{INLINE_RN_KERNEL} missing `if (blk == 0)` sh_gate block"))
        else:
            sg_body, _, _ = sg_blk
            # Count barriers in blk==0: explicit __syncthreads() + each call to imma_block_sum_f_256_shfl (1 barrier each)
            n_sync = len(re.findall(r"\b__syncthreads\s*\(\s*\)", sg_body))
            n_bsum = len(re.findall(r"\bimma_block_sum_f_256_shfl\s*\(", sg_body))
            if n_sync + n_bsum > 2:
                errs.append((
                    "R1_INLINE_RN_SHGATE_SERIAL_BARRIERS",
                    f"{INLINE_RN_KERNEL} blk==0 sh_gate still performs {n_sync}+{n_bsum} = {n_sync + n_bsum} barriers (> 2 merged limit!)",
                ))
            for ri in (1, 2, 3):
                if not re.search(rf"{ri}\s*<\s*rows[^;]*sg_out\s*\[\s*{ri}\s*\]", sg_body, flags=re.DOTALL):
                    errs.append((f"R1_INLINE_RN_LEGACY_ANCHOR_SG{ri}", f"{INLINE_RN_KERNEL} lost legacy `{ri} < rows ... sg_out[{ri}]` anchor"))
        if not re.search(rf"\b{R4_QUANT_HELPER}\s*\(", inl):
            errs.append(("R1_INLINE_RN_LEGACY_ANCHOR_R4QTR", f"{INLINE_RN_KERNEL} must still call non-template `{R4_QUANT_HELPER}(...)`"))
        if R2_QUANT_HELPER not in inl:
            errs.append(("R1_INLINE_RN_LEGACY_ANCHOR_R2HALF", f"{INLINE_RN_KERNEL} must still call `{R2_QUANT_HELPER}`"))

    return errs


def audit_r2_layer2_fast_static(repack_src: str, tag_prefix: str = "r2") -> List[Tuple[str, str]]:
    """Static audit for R2 (`imma_u8_router_shgate_fast_rN_kernel<SHGATE_BF16, R>`)."""
    errs: List[Tuple[str, str]] = []
    rp = strip_comments(preprocess_view(repack_src, MUSA_DEV_MACROS))
    fk = extract_definition(rp, FAST_RN_KERNEL, required=False)
    if fk is None:
        return [("R2_FAST_KERNEL_MISSING", f"{FAST_RN_KERNEL} not found inside #if defined(__MUSA_BUILD__)")]

    hdr = fk[:fk.find("{")]
    body = fk[fk.find("{"):]

    if "__launch_bounds__(256, 4)" not in hdr:
        errs.append(("R2_FAST_LAUNCH_BOUNDS", f"{FAST_RN_KERNEL} must declare __launch_bounds__(256, 4)"))
    if not re.search(r"template\s*<\s*bool\s+\w+\s*,\s*int\s+R\s*>", hdr):
        errs.append(("R2_FAST_TEMPLATE_SIG", f"{FAST_RN_KERNEL} must be template <bool SHGATE_BF16, int R>"))
    if not re.search(r"static_assert\s*\(\s*R\s*==\s*2\s*\|\|\s*R\s*==\s*4\s*\)", body):
        errs.append(("R2_FAST_STATIC_ASSERT_R", f"{FAST_RN_KERNEL} must static_assert(R == 2 || R == 4)"))

    lmem = find_local_stack_arrays(fk)
    if lmem:
        errs.append(("R2_FAST_LOCAL_STACK_ARRAY", f"{FAST_RN_KERNEL} declares local stack array(s) risking LMEM: {lmem}"))
    if ATOMIC_RE.search(body):
        errs.append(("R2_FAST_ATOMIC_FORBIDDEN", f"{FAST_RN_KERNEL} contains forbidden atomic*()"))
    if SHFL_NON_XOR_RE.search(body):
        errs.append(("R2_FAST_NON_XOR_SHFL_FORBIDDEN", f"{FAST_RN_KERNEL} contains forbidden non-xor __shfl*"))
    if BALLOT_RE.search(body):
        errs.append(("R2_FAST_BALLOT_FORBIDDEN", f"{FAST_RN_KERNEL} contains forbidden __ballot/__all/__any_sync"))

    # SMEM bounds for R==2 (<= 5,120 B) and R==4 (<= 9,600 B)
    smem_r2 = measure_smem_bytes_gpp([fk], 2, f"{tag_prefix}_fast_r2_smem")
    smem_r4 = measure_smem_bytes_gpp([fk], 4, f"{tag_prefix}_fast_r4_smem")
    if smem_r2 > 5120:
        errs.append(("R2_FAST_SMEM_R2_EXCEEDED", f"{FAST_RN_KERNEL}<R=2> SMEM {smem_r2} B > 5,120 B"))
    if smem_r4 > 9600:
        errs.append(("R2_FAST_SMEM_R4_EXCEEDED", f"{FAST_RN_KERNEL}<R=4> SMEM {smem_r4} B > 9,600 B"))
    if smem_r2 < 4096 or smem_r4 < 8192:
        errs.append(("R2_FAST_NOT_1PASS_SX", f"{FAST_RN_KERNEL} SMEM ({smem_r2} B / {smem_r4} B) too small for 1-pass sx[R*512]"))

    # SK8 K-loop MUST have ZERO __syncthreads() (true 1-pass, zero swap barriers!)
    m_kloop = re.search(r"\bfor\s*\(\s*int\s+kt\s*=\s*k_sub\s*;\s*kt\s*<\s*32\s*;\s*kt\s*\+=\s*8\s*\)\s*\{", body)
    if not m_kloop:
        errs.append(("R2_FAST_SK8_KLOOP_MISSING", f"{FAST_RN_KERNEL} missing canonical SK8 K-loop `for (int kt = k_sub; kt < 32; kt += 8)`"))
    else:
        end_k = _find_matching(body, m_kloop.end() - 1, "{", "}")
        kloop_body = body[m_kloop.end() - 1:end_k + 1]
        if "__syncthreads" in kloop_body:
            errs.append(("R2_FAST_KLOOP_HAS_BARRIER", f"{FAST_RN_KERNEL} SK8 K-loop must have 0 __syncthreads() (1-pass zero-swap!)"))
        if "__dp4a" not in kloop_body:
            errs.append(("R2_FAST_KLOOP_NO_DP4A", f"{FAST_RN_KERNEL} SK8 K-loop missing __dp4a"))

    # Distributed sh_gate across `blk < rows` (NOT serialized on `blk == 0`!)
    if not re.search(r"\bif\s*\(\s*blk\s*<\s*rows\s*\)", body):
        errs.append(("R2_FAST_SHGATE_NOT_DISTRIBUTED", f"{FAST_RN_KERNEL} must distribute sh_gate across `if (blk < rows)` (1 row/CTA)"))

    # Disjoint xn_u32_out writeback (must NOT pile all rows onto `blk == 0` when grid_x >= 2*rows)
    if "xn_u32_out" not in body or "xn_sc_out" not in body or "xn_su_out" not in body:
        errs.append(("R2_FAST_XNOUT_MISSING", f"{FAST_RN_KERNEL} missing xn_u32_out/xn_sc_out/xn_su_out writeback"))
    if re.search(r"\bif\s*\(\s*blk\s*==\s*0\s*&&\s*xn_u32_out\s*\)", body):
        errs.append(("R2_FAST_XNOUT_STILL_ON_BLK0", f"{FAST_RN_KERNEL} still piles all xn_u32_out writes onto straggler blk == 0"))

    return errs


# =============================================================================
# Section 3: R3 Live C++20 Host Dispatch CCT Harness (`imma_u8_router_and_shgate`)
# =============================================================================

COMMON_CPP_PRELUDE = r'''
#include <algorithm>
#include <array>
#include <cfenv>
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

using std::fabsf;
using std::fmaf;
using std::fmaxf;
using std::fminf;
using std::max;
using std::min;

struct float4 { float x, y, z, w; };
struct uint4 { uint32_t x, y, z, w; };
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

static inline uint32_t __float_as_uint(float f) {
    uint32_t u = 0; std::memcpy(&u, &f, 4); return u;
}
static inline float __uint_as_float(uint32_t u) {
    float f = 0.0f; std::memcpy(&f, &u, 4); return f;
}
static inline int __float2int_rn(float x) {
    return int(std::lrintf(x));
}
static inline unsigned int __dp4a(uint32_t a, uint32_t b, unsigned int c) {
    unsigned int acc = c;
    acc += (a & 0xFFu) * (b & 0xFFu);
    acc += ((a >> 8) & 0xFFu) * ((b >> 8) & 0xFFu);
    acc += ((a >> 16) & 0xFFu) * ((b >> 16) & 0xFFu);
    acc += ((a >> 24) & 0xFFu) * ((b >> 24) & 0xFFu);
    return acc;
}
'''


def rewrite_router_host_dispatch(dispatch_src: str) -> str:
    """Rewrite CUDA <<<...>>> launches inside `imma_u8_router_and_shgate` into tracked stub calls."""
    out: List[str] = []
    i = 0
    pat = re.compile(r"\b(imma_u8_router_[A-Za-z0-9_]+)(?:\s*<([^>]+)>)?\s*<<<")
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
        chev_end = -1
        while j < len(dispatch_src) - 2:
            c = dispatch_src[j]
            if c == "(":
                paren += 1
            elif c == ")":
                paren -= 1
            elif paren == 0 and dispatch_src[j:j + 3] == ">>>":
                chev_end = j
                break
            j += 1
        if chev_end < 0:
            raise AssertionError(f"Unclosed <<< for {kname}")
        cfg = dispatch_src[m.end():chev_end]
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
        rest = dispatch_src[chev_end + 3:].lstrip()
        ws = len(dispatch_src[chev_end + 3:]) - len(rest)
        assert dispatch_src[chev_end + 3 + ws] == "(", f"Expected '(' after >>> for {kname}"
        full_name = f"{kname}<{targs}>" if targs else kname
        targs_esc = targs.replace('"', '\\"')
        out.append(f'(set_launch_meta("{kname}", "{targs_esc}", dim3({grid_expr}), unsigned({blk_expr})), &{full_name})(')
        i = chev_end + 3 + ws + 1
    return "".join(out)


def build_dispatch_harness_cpp(repack_src: str, repack_hdr: str) -> str:
    rp_pp = strip_comments(preprocess_view(repack_src, MUSA_DEV_MACROS))
    hdr_sub = (
        (extract_definition(repack_hdr, "imma_align16") or "")
        + "\n"
        + (extract_definition(repack_hdr, "ImmaU8Meta") or "")
        + "\n"
        + (extract_definition(repack_hdr, "ImmaCompactX") or "")
    )
    raw_fn = extract_definition(rp_pp, DISPATCH_FN)
    assert raw_fn is not None
    rp_funcs = index_local_functions(rp_pp)
    helpers: List[str] = []
    for cname, cbody in reversed(collect_transitive_callees(DISPATCH_FN, raw_fn, rp_funcs, skip_device=True)):
        if cname.endswith("_kernel") or cname in ("imma_align16", "imma_quant_compact_u8"):
            continue
        helpers.append(cbody)

    rewritten_fn = rewrite_router_host_dispatch(raw_fn)
    return COMMON_CPP_PRELUDE + r'''
struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
using cudaStream_t = void*;
''' + hdr_sub + "\n" + "\n".join(helpers) + r'''
struct LaunchEvent {
    std::string kernel;
    std::string targs;
    unsigned gx = 0, gy = 0, gz = 0, blk = 0;
    int rows_arg = -1;
    int n_expert = -1;
};
static std::vector<LaunchEvent> g_launches;
static struct { const char* kname; const char* targs; dim3 grid; unsigned blk; } g_meta;
static inline void set_launch_meta(const char* k, const char* t, dim3 g, unsigned b) { g_meta = {k, t, g, b}; }

static bool imma_quant_compact_u8(const float*, const void*, int n_in, int rows,
                                  void* scratch, size_t, void*, ImmaCompactX* out,
                                  const uint16_t* = nullptr) {
    g_launches.push_back({"imma_quant_compact_u8", "", unsigned(rows), 1, 1, 256, rows, n_in});
    if (out) {
        out->x_u32 = static_cast<const uint32_t*>(scratch);
        out->x_scales = reinterpret_cast<const float*>(static_cast<uint8_t*>(scratch) + 64);
        out->x_sums = reinterpret_cast<const uint32_t*>(static_cast<uint8_t*>(scratch) + 128);
        out->n_in = n_in;
        out->rows = rows;
    }
    return true;
}

template <bool BF16>
static void imma_u8_router_shgate_inline_r1_kernel(const uint4*, const float*, const uint32_t*,
                                                   const void*, const float*, uint32_t*, float*,
                                                   uint32_t*, float*, float*, float, int n_expert) {
    g_launches.push_back({g_meta.kname, g_meta.targs, g_meta.grid.x, g_meta.grid.y, g_meta.grid.z, g_meta.blk, 1, n_expert});
}

template <bool BF16, int R>
static void imma_u8_router_shgate_inline_rN_kernel(const uint4*, const float*, const uint32_t*,
                                                   const void*, const float*, uint32_t*, float*,
                                                   uint32_t*, float*, float*, float, int n_expert, int rows) {
    g_launches.push_back({g_meta.kname, g_meta.targs, g_meta.grid.x, g_meta.grid.y, g_meta.grid.z, g_meta.blk, rows, n_expert});
}

template <bool BF16>
static void imma_u8_router_shgate_preq_r4_kernel(const uint4*, const float*, const uint32_t*,
                                                 const void*, const float*, const uint32_t*,
                                                 const float*, const uint32_t*, float*, float*,
                                                 float, int n_expert, int rows) {
    g_launches.push_back({g_meta.kname, g_meta.targs, g_meta.grid.x, g_meta.grid.y, g_meta.grid.z, g_meta.blk, rows, n_expert});
}

template <bool BF16, int R>
static void imma_u8_router_shgate_fast_rN_kernel(const uint4*, const float*, const uint32_t*,
                                                 const void*, const float*, uint32_t*, float*,
                                                 uint32_t*, float*, float*, float, int n_expert, int rows) {
    g_launches.push_back({g_meta.kname, g_meta.targs, g_meta.grid.x, g_meta.grid.y, g_meta.grid.z, g_meta.blk, rows, n_expert});
}

template <bool BF16>
static void imma_u8_router_shgate_kernel(const uint4*, const float*, const uint32_t*,
                                         const uint32_t*, const float*, const uint32_t*,
                                         const void*, const float*, float*, float*,
                                         float, int n_expert, int) {
    g_launches.push_back({g_meta.kname, g_meta.targs, g_meta.grid.x, g_meta.grid.y, g_meta.grid.z, g_meta.blk, -1, n_expert});
}

''' + rewritten_fn + r'''

int main(int argc, char** argv) {
    // argv: rows shgate_bf16 n_out scratch_bytes want_out_cx
    if (argc < 6) return 2;
    const int rows = std::atoi(argv[1]);
    const bool bf16 = std::atoi(argv[2]) != 0;
    const int n_out = std::atoi(argv[3]);
    const size_t scratch_bytes = size_t(std::strtoull(argv[4], nullptr, 10));
    const bool want_cx = std::atoi(argv[5]) != 0;

    alignas(64) static uint8_t dummy_w[256];
    alignas(64) static uint8_t dummy_sg[256];
    alignas(64) static float dummy_xn[64];
    alignas(64) static float dummy_rl[64];
    alignas(64) static float dummy_sgo[64];
    alignas(64) static uint8_t dummy_scr[65536];
    int stream_tok = 1;

    ImmaU8Meta meta{};
    meta.base = dummy_w;
    meta.n_in = 2048;
    meta.n_out = n_out;
    meta.scales_off = 64;
    meta.wsums_off = 128;

    ImmaCompactX cx{};
    const bool ok = imma_u8_router_and_shgate(
        meta, dummy_sg, bf16, dummy_xn, dummy_rl, dummy_sgo,
        rows, dummy_scr, scratch_bytes, &stream_tok, 1.0f, want_cx ? &cx : nullptr);

    std::printf("{\"ret\":%d,\"cx_rows\":%d,\"cx_nin\":%d,\"cx_u32_off\":%td,\"launches\":[",
                ok ? 1 : 0, cx.rows, cx.n_in,
                cx.x_u32 ? (reinterpret_cast<const uint8_t*>(cx.x_u32) - dummy_scr) : -1);
    for (size_t i = 0; i < g_launches.size(); ++i) {
        const auto& e = g_launches[i];
        std::printf("%s{\"k\":\"%s\",\"t\":\"%s\",\"gx\":%u,\"gy\":%u,\"blk\":%u,\"r\":%d,\"ne\":%d}",
                    i ? "," : "", e.kernel.c_str(), e.targs.c_str(), e.gx, e.gy, e.blk, e.rows_arg, e.n_expert);
    }
    std::printf("]}\n");
    return 0;
}
'''


# Algorithm G Dispatch CCT Table:
# Axes: env(HERD_MUSA_ROUTER_FAST) x rows x shgate_bf16 x n_out x scratch_bytes x want_cx
ENV_FAIL_CLOSED_TABLE = [
    (None, "FAST"),
    ("", "FAST"),
    ("1", "FAST"),
    ("0", "INLINE"),
    ("2", "ABORT"),
    ("true", "ABORT"),
    ("yes", "ABORT"),
    ("-1", "ABORT"),
    ("abc", "ABORT"),
]

# Each row: (case_id, env_over, [rows, bf16, n_out, scratch_b, want_cx], (ret, exp_k, exp_t, exp_gx, exp_gy))
DISPATCH_CCT_TABLE = [
    # Default (unset) -> rows=1 stays inline_r1; rows=2..8 route to fast_rN!
    ("d01_def_r1_bf16_256",   {}, [1, 1, 256, 32768, 1], (1, "imma_u8_router_shgate_inline_r1_kernel", "true",     32, 1)),
    ("d02_def_r1_f32_128",    {}, [1, 0, 128, 32768, 1], (1, "imma_u8_router_shgate_inline_r1_kernel", "false",    16, 1)),
    ("d03_def_r2_bf16_256",   {}, [2, 1, 256, 32768, 1], (1, FAST_RN_KERNEL,                           "true,2",   32, 1)),
    ("d04_def_r2_f32_64",     {}, [2, 0,  64, 32768, 0], (1, FAST_RN_KERNEL,                           "false,2",   8, 1)),
    ("d05_def_r3_bf16_256",   {}, [3, 1, 256, 32768, 1], (1, FAST_RN_KERNEL,                           "true,4",   32, 1)),
    ("d06_def_r4_f32_128",    {}, [4, 0, 128, 32768, 1], (1, FAST_RN_KERNEL,                           "false,4",  16, 1)),
    ("d07_def_r5_bf16_256",   {}, [5, 1, 256, 32768, 1], (1, FAST_RN_KERNEL,                           "true,4",   32, 2)),
    ("d08_def_r7_f32_256",    {}, [7, 0, 256, 32768, 1], (1, FAST_RN_KERNEL,                           "false,4",  32, 2)),
    ("d09_def_r8_bf16_256",   {}, [8, 1, 256, 32768, 1], (1, FAST_RN_KERNEL,                           "true,4",   32, 2)),
    # Explicit "1"
    ("d10_env1_r2_bf16_256",  {ENV_ROUTER_FAST: "1"}, [2, 1, 256, 32768, 1], (1, FAST_RN_KERNEL, "true,2",  32, 1)),
    ("d11_env1_r8_f32_64",    {ENV_ROUTER_FAST: "1"}, [8, 0,  64, 32768, 1], (1, FAST_RN_KERNEL, "false,4",  8, 2)),
    # Explicit "" -> same as default (FAST)
    ("d12_empty_r4_bf16_256", {ENV_ROUTER_FAST: ""},  [4, 1, 256, 32768, 1], (1, FAST_RN_KERNEL, "true,4",  32, 1)),
    # Explicit "0" -> Layer 1 in-place optimized inline_rN
    ("d13_env0_r1_bf16_256",  {ENV_ROUTER_FAST: "0"}, [1, 1, 256, 32768, 1], (1, "imma_u8_router_shgate_inline_r1_kernel", "true",    32, 1)),
    ("d14_env0_r2_bf16_256",  {ENV_ROUTER_FAST: "0"}, [2, 1, 256, 32768, 1], (1, INLINE_RN_KERNEL,                         "true,2",  32, 1)),
    ("d15_env0_r2_f32_128",   {ENV_ROUTER_FAST: "0"}, [2, 0, 128, 32768, 1], (1, INLINE_RN_KERNEL,                         "false,2", 16, 1)),
    ("d16_env0_r3_bf16_256",  {ENV_ROUTER_FAST: "0"}, [3, 1, 256, 32768, 1], (1, INLINE_RN_KERNEL,                         "true,4",  32, 1)),
    ("d17_env0_r8_f32_256",   {ENV_ROUTER_FAST: "0"}, [8, 0, 256, 32768, 1], (1, INLINE_RN_KERNEL,                         "false,4", 32, 2)),
    # Tight scratch fallback -> falls back cleanly to imma_quant_compact_u8 + router_shgate_kernel
    ("d18_tight_scratch_fb",  {ENV_ROUTER_FAST: "1"}, [4, 1, 256,   512, 1], (1, "imma_u8_router_shgate_kernel",           "true",     9, 4)),
]


def run_dispatch_exe(exe: pathlib.Path, env_over: Dict[str, Optional[str]], args: Sequence[int]) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.pop(ENV_ROUTER_FAST, None)
    # Wave X32-B flipped HERD_MUSA_ROUTER_PREQ_4C default ON; pin to "0" when auditing legacy FAST/INLINE paths.
    env["HERD_MUSA_ROUTER_PREQ_4C"] = "0"
    for k, v in env_over.items():
        if v is not None:
            env[k] = v
    return subprocess.run(
        [str(exe)] + [str(a) for a in args],
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
    )


def audit_r3_dispatch_cct(repack_src: str, repack_hdr: str, tag: str = "r3_dispatch") -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    exe = compile_cached_cpp(build_dispatch_harness_cpp(repack_src, repack_hdr), tag)

    # 1. Fail-closed env probe on rows=4, bf16=1, n_out=256
    for val, expected in ENV_FAIL_CLOSED_TABLE:
        p = run_dispatch_exe(exe, {ENV_ROUTER_FAST: val} if val is not None else {}, [4, 1, 256, 32768, 1])
        if expected == "ABORT":
            if p.returncode == 0 or ENV_ROUTER_FAST not in p.stderr:
                errs.append((
                    "R3_ENV_NOT_FAIL_CLOSED",
                    f"{ENV_ROUTER_FAST}={val!r} rc={p.returncode}, stderr={p.stderr!r} (expected abort mentioning {ENV_ROUTER_FAST})",
                ))
        else:
            if p.returncode != 0:
                errs.append(("R3_ENV_CRASHED", f"{ENV_ROUTER_FAST}={val!r} failed rc={p.returncode}: {p.stderr!r}"))
                continue
            data = json.loads(p.stdout.strip())
            ev = data["launches"][-1] if data["launches"] else {}
            want_k = FAST_RN_KERNEL if expected == "FAST" else INLINE_RN_KERNEL
            if ev.get("k") != want_k:
                rule = "R3_DEFAULT_NOT_FAST" if val in (None, "") else ("R3_ENV1_NOT_FAST" if val == "1" else "R3_ENV0_NOT_INLINE")
                errs.append((rule, f"{ENV_ROUTER_FAST}={val!r} launched {ev.get('k')!r}, expected {want_k!r}"))

    # 2. Full 18-row Algorithm-G CCT matrix
    for cid, env_over, args, (exp_ret, exp_k, exp_t, exp_gx, exp_gy) in DISPATCH_CCT_TABLE:
        p = run_dispatch_exe(exe, env_over, args)
        if p.returncode != 0:
            errs.append(("R3_CCT_CRASH", f"[{cid}] rc={p.returncode}, stderr={p.stderr!r}"))
            continue
        data = json.loads(p.stdout.strip())
        if data["ret"] != exp_ret:
            errs.append(("R3_CCT_RET", f"[{cid}] ret={data['ret']} != {exp_ret}"))
            continue
        ev = data["launches"][-1] if data["launches"] else {}
        got_t = ev.get("t", "").replace(" ", "")
        if (ev.get("k"), got_t, ev.get("gx"), ev.get("gy")) != (exp_k, exp_t, exp_gx, exp_gy):
            errs.append((
                "R3_CCT_LAUNCH_MISMATCH",
                f"[{cid}] got ({ev.get('k')}<{got_t}>, {ev.get('gx')}x{ev.get('gy')}) != expected ({exp_k}<{exp_t}>, {exp_gx}x{exp_gy})",
            ))
        if args[4] == 1 and exp_k != "imma_u8_router_shgate_kernel":
            if data["cx_rows"] != args[0] or data["cx_nin"] != 2048 or data["cx_u32_off"] != 0:
                errs.append(("R3_CCT_CX_BAD", f"[{cid}] bad out_cx metadata: {data}"))

    return errs


# =============================================================================
# Section 4: R4 Live 256-Fiber Byte-Level Guarded-SMEM + MMU 0-ULP Runtime
# =============================================================================

FIBER_GUARDED_SMEM_CPP = COMMON_CPP_PRELUDE + r'''
struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
static dim3 blockIdx{0, 0, 0}, threadIdx{0, 0, 0}, gridDim{1, 1, 1};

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
    BPtr<T> operator+(size_t d) const { return {arena, base_bytes + int(d) * int(sizeof(T)), base_bytes + N * int(sizeof(T))}; }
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
};

@DEVICE@
'''


def _parse_struct_members_for_arena(body: str, base_off_expr: str) -> Tuple[List[str], List[str], str]:
    """Parse sequential struct members inside a ByteArena starting at `base_off_expr`."""
    members = [x.strip() for x in body.split(";") if x.strip()]
    fields: List[str] = []
    inits: List[str] = []
    cur_off = base_off_expr
    for mem in members:
        mem = re.sub(r"^alignas\s*\([^)]*\)\s*", "", mem)
        m2 = re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)\s*\[\s*([^\]]+)\s*\]\s*\[\s*([^\]]+)\s*\]$", mem)
        m1 = re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)\s*\[\s*([^\]]+)\s*\]$", mem)
        ms = re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)$", mem)
        if m2:
            ty, fn, d1, d2 = m2.group(1).strip(), m2.group(2), m2.group(3), m2.group(4)
            fields.append(f"TrackedSmem2D<{ty}, ({d1}), ({d2})> {fn};")
            inits.append(f"{fn}(a, {cur_off})")
            cur_off = f"(({cur_off}) + int(sizeof({ty}) * ({d1}) * ({d2})))"
        elif m1:
            ty, fn, d1 = m1.group(1).strip(), m1.group(2), m1.group(3)
            fields.append(f"TrackedSmem1D<{ty}, ({d1})> {fn};")
            inits.append(f"{fn}(a, {cur_off})")
            cur_off = f"(({cur_off}) + int(sizeof({ty}) * ({d1})))"
        elif ms:
            ty, fn = ms.group(1).strip(), ms.group(2)
            fields.append(f"TrackedSmemScalar<{ty}> {fn};")
            inits.append(f"{fn}(a, {cur_off})")
            cur_off = f"(({cur_off}) + int(sizeof({ty})))"
        else:
            raise AssertionError(f"Unsupported __shared__ struct member: {mem!r}")
    return fields, inits, cur_off


def _split_top_level_semis(body: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in body:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if ch == ";" and depth == 0:
            s = "".join(cur).strip()
            if s:
                parts.append(s)
            cur = []
        else:
            cur.append(ch)
    s = "".join(cur).strip()
    if s:
        parts.append(s)
    return parts


def instrument_generic_shared_decls(kernel_src: str) -> str:
    """Rewrite __shared__ declarations (1D/2D/scalar/struct/union incl. nested structs) into ByteArena trackers."""
    s = re.sub(r"(?m)^\s*#pragma\s+unroll[^\n]*\n", "", kernel_src)
    slot_id = 0
    out: List[str] = []
    i, n = 0, len(s)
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

        # Case 1: union { ... } uname; (supports flat arrays & nested struct { ... } sub;)
        m_u = re.match(r"^union\s*\{(.*)\}\s*(\w+)$", decl, flags=re.DOTALL)
        if m_u:
            body_u, uname = m_u.group(1), m_u.group(2)
            members = _split_top_level_semis(body_u)
            sizes: List[str] = []
            fields: List[str] = []
            inits: List[str] = []
            nested_defs: List[str] = []
            for k_idx, mem in enumerate(members):
                mem = re.sub(r"^alignas\s*\([^)]*\)\s*", "", mem)
                m_st = re.match(r"^struct\s*\{(.*)\}\s*(\w+)$", mem, flags=re.DOTALL)
                m2 = re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)\s*\[\s*([^\]]+)\s*\]\s*\[\s*([^\]]+)\s*\]$", mem)
                m1 = re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)\s*\[\s*([^\]]+)\s*\]$", mem)
                if m_st:
                    s_fields, s_inits, end_off = _parse_struct_members_for_arena(m_st.group(1), "0")
                    sub_ty = f"_SubStruct_{slot_id}_{k_idx}"
                    sub_nm = m_st.group(2)
                    nested_defs.append(
                        f"struct {sub_ty} {{ {' '.join(s_fields)} explicit {sub_ty}(ByteArena* a) : {', '.join(s_inits)} {{}} }};"
                    )
                    fields.append(f"{sub_ty} {sub_nm};")
                    inits.append(f"{sub_nm}(a)")
                    sizes.append(end_off)
                elif m2:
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
                f"struct {sname} {{ {' '.join(nested_defs)} {' '.join(fields)} "
                f"explicit {sname}(ByteArena* a) : {', '.join(inits)} {{}} }} "
                f'{uname}(cta->slot({slot_id}, "{uname}", {max_sz}));'
            )
            slot_id += 1
            continue

        # Case 2: struct { ... } sname;
        m_s = re.match(r"^struct\s*\{(.*)\}\s*(\w+)$", decl, flags=re.DOTALL)
        if m_s:
            s_fields, s_inits, end_off = _parse_struct_members_for_arena(m_s.group(1), "0")
            sname = f"_TrackedStruct_{slot_id}"
            vname = m_s.group(2)
            out.append(
                f"struct {sname} {{ {' '.join(s_fields)} explicit {sname}(ByteArena* a) : {', '.join(s_inits)} {{}} }} "
                f'{vname}(cta->slot({slot_id}, "{vname}", {end_off}));'
            )
            slot_id += 1
            continue

        # Case 3: 2D array
        m2 = re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)\s*\[\s*([^\]]+)\s*\]\s*\[\s*([^\]]+)\s*\]$", decl)
        if m2:
            ty, vname, d1, d2 = m2.group(1).strip(), m2.group(2), m2.group(3), m2.group(4)
            out.append(
                f'TrackedSmem2D<{ty}, ({d1}), ({d2})> {vname}(cta->slot({slot_id}, "{vname}", int(sizeof({ty}) * ({d1}) * ({d2}))));'
            )
            slot_id += 1
            continue

        # Case 4: 1D array
        m1 = re.match(r"^([A-Za-z_][\w\s]*?)\s+(\w+)\s*\[\s*([^\]]+)\s*\]$", decl)
        if m1:
            ty, vname, d1 = m1.group(1).strip(), m1.group(2), m1.group(3)
            out.append(
                f'TrackedSmem1D<{ty}, ({d1})> {vname}(cta->slot({slot_id}, "{vname}", int(sizeof({ty}) * ({d1}))));'
            )
            slot_id += 1
            continue

        # Case 5: scalar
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


def _adapt_smem_ptr_types(code: str) -> str:
    """Template SMEM pointer params on helper functions and turn local SMEM pointers into `auto`."""
    sig_repls = (
        (r"__device__\s+__forceinline__\s+float\s+imma_block_max_256_shfl\s*\(\s*float\s+v\s*,\s*float\*\s*sw\s*\)",
         "template <typename Ptr>\n__device__ __forceinline__ float imma_block_max_256_shfl(float v, Ptr sw)"),
        (r"__device__\s+__forceinline__\s+uint32_t\s+imma_block_sum_u_256_shfl\s*\(\s*uint32_t\s+v\s*,\s*uint32_t\*\s*sw\s*\)",
         "template <typename Ptr>\n__device__ __forceinline__ uint32_t imma_block_sum_u_256_shfl(uint32_t v, Ptr sw)"),
        (r"__device__\s+__forceinline__\s+float\s+imma_block_sum_f_256_shfl\s*\(\s*float\s+v\s*,\s*float\*\s*sw\s*\)",
         "template <typename Ptr>\n__device__ __forceinline__ float imma_block_sum_f_256_shfl(float v, Ptr sw)"),
        (r"__device__\s+__forceinline__\s+float\s+imma_tree32_max_f\s*\(\s*const\s+float\*\s*p\s*\)",
         "template <typename Ptr>\n__device__ __forceinline__ float imma_tree32_max_f(Ptr p)"),
        (r"__device__\s+__forceinline__\s+uint32_t\s+imma_tree32_sum_u\s*\(\s*const\s+uint32_t\*\s*p\s*\)",
         "template <typename Ptr>\n__device__ __forceinline__ uint32_t imma_tree32_sum_u(Ptr p)"),
        (r"__device__\s+__forceinline__\s+float\s+imma_block_max_256_half_smem\s*\(\s*float\s+v\s*,\s*float\*\s*s128\s*,\s*float\*\s*sw4\s*\)",
         "template <typename P1, typename P2>\n__device__ __forceinline__ float imma_block_max_256_half_smem(float v, P1 s128, P2 sw4)"),
        (r"__device__\s+__forceinline__\s+uint32_t\s+imma_block_sum_u_256_half_smem\s*\(\s*uint32_t\s+v\s*,\s*uint32_t\*\s*s128\s*,\s*uint32_t\*\s*sw4\s*\)",
         "template <typename P1, typename P2>\n__device__ __forceinline__ uint32_t imma_block_sum_u_256_half_smem(uint32_t v, P1 s128, P2 sw4)"),
        (r"__device__\s+__forceinline__\s+void\s*\n?\s*inline_quant_fp32_2048_r2_half0\s*\(\s*const\s+float\*\s*__restrict__\s*x\s*,\s*int\s+rows\s*,\s*uint32_t\*\s*sx\s*,",
         "template <typename SxPtr>\n__device__ __forceinline__ void inline_quant_fp32_2048_r2_half0(const float* __restrict__ x, int rows, SxPtr sx,"),
        (r"__device__\s+__forceinline__\s+void\s*\n?\s*inline_quant_fp32_2048_r4_qtr0\s*\(\s*const\s+float\*\s*__restrict__\s*x\s*,\s*int\s+rows\s*,\s*uint32_t\*\s*sx\s*,",
         "template <typename SxPtr>\n__device__ __forceinline__ void inline_quant_fp32_2048_r4_qtr0(const float* __restrict__ x, int rows, SxPtr sx,"),
    )
    out = code
    for pat, repl in sig_repls:
        out = re.sub(pat, repl, out)

    # Genericize all SMEM/pointer params in lambdas until fixed point (handles 3+ pointer args cleanly)
    lam_pat = re.compile(r"(\[\s*&\s*\]\s*\([^)]*?)\b(?:const\s+)?(?:uint32_t|unsigned\s+int|float)\s*\*\s*(\w+)")
    while True:
        nxt = lam_pat.sub(r"\1auto \2", out)
        if nxt == out:
            break
        out = nxt

    # Local pointer aliases pointing into tracked SMEM arrays (`sx`, `sf`, `sr`, `s_wsum`, `s_wmax`, `sm.`)
    out = re.sub(
        r"\b(?:const\s+)?(?:uint32_t|unsigned\s+int|float)\s*\*\s*(\w+)\s*=\s*([^;]*(?:\bsm\.|\bsx\b|\bs_wsum\b|\bs_wmax\b|\bs_sf\b|\bs_sg\b|\bsr\b)[^;]*;)",
        r"auto \1 = \2",
        out,
    )
    # Handle `reinterpret_cast<float*>(sx + 384)` if legacy half_smem is still present in current RED code
    out = re.sub(
        r"reinterpret_cast\s*<\s*float\s*\*\s*>\s*\(\s*(sx\s*\+\s*384)\s*\)",
        r"BPtr<float>{(\1).arena, (\1).byte_off, (\1).logical_end_bytes}",
        out,
    )
    return out


def build_router_256t_witness_cpp(repack_src: str, include_fast: bool = True) -> str:
    """Compile real quant helpers + inline_rN + fast_rN into 256-Fiber Guarded-SMEM + MMU 0-ULP witness."""
    rp = strip_comments(preprocess_view(repack_src, MUSA_DEV_MACROS))
    rp_funcs = index_local_functions(rp)

    wanted_roots = [R2_QUANT_HELPER, R4_QUANT_HELPER, INLINE_RN_KERNEL]
    if include_fast:
        wanted_roots.append(FAST_RN_KERNEL)

    base_helpers = [
        "imma_block_max_256_shfl",
        "imma_block_sum_u_256_shfl",
        "imma_block_sum_f_256_shfl",
        "imma_tree32_max_f",
        "imma_tree32_sum_u",
        "imma_block_max_256_half_smem",
        "imma_block_sum_u_256_half_smem",
        "pack4_u8_from_f4",
    ]
    seen: Set[str] = set()
    chunks: List[str] = []

    def add_def(name: str, required: bool = True) -> None:
        if name in seen:
            return
        d = extract_definition(rp, name, required=required)
        if d is None:
            return
        seen.add(name)
        # First add any transitive local helpers referenced by `d`
        for cname, cbody in reversed(collect_transitive_callees(name, d, rp_funcs)):
            if cname not in seen and "__global__" not in cbody:
                seen.add(cname)
                chunks.append(cbody)
        chunks.append(d)

    for h in base_helpers:
        add_def(h, required=False)
    for r in wanted_roots:
        add_def(r, required=True)

    blob = _adapt_smem_ptr_types("\n\n".join(chunks))
    dev_code = instrument_generic_shared_decls(blob)

    fast_flag = "1" if include_fast else "0"
    driver = r'''
static uint32_t h32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;
}

static bool bit_eq_f(float a, float b) {
    return __float_as_uint(a) == __float_as_uint(b);
}

// =========================================================================
// Exact Reference Oracles (0-ULP bit-identical to contract specification)
// =========================================================================
static void ref_quant_row_2048(const float* row, uint32_t* out_u32, float& out_sc, uint32_t& out_su) {
    float amax = 0.0f;
    for (int i = 0; i < 2048; ++i) amax = fmaxf(amax, fabsf(row[i]));
    out_sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t su = 0u;
    if (amax > 0.0f) {
        for (int u = 0; u < 512; ++u) {
            const float4 v{row[u * 4 + 0], row[u * 4 + 1], row[u * 4 + 2], row[u * 4 + 3]};
            const uint32_t a = uint32_t(max(-127, min(127, __float2int_rn(v.x * inv))) + 128);
            const uint32_t b = uint32_t(max(-127, min(127, __float2int_rn(v.y * inv))) + 128);
            const uint32_t c = uint32_t(max(-127, min(127, __float2int_rn(v.z * inv))) + 128);
            const uint32_t d = uint32_t(max(-127, min(127, __float2int_rn(v.w * inv))) + 128);
            su += a + b + c + d;
            out_u32[u] = a | (b << 8) | (c << 16) | (d << 24);
        }
    } else {
        for (int u = 0; u < 512; ++u) out_u32[u] = 0x80808080u;
        su = 2048u * 128u;
    }
    out_su = su;
}

// Exact 256-thread 8-warp tree reduction matching imma_block_sum_f_256_shfl bit-for-bit!
static float ref_block_sum_f_256(const float a[256]) {
    float wsum[8]{};
    for (int w = 0; w < 8; ++w) {
        float lane[32];
        for (int l = 0; l < 32; ++l) lane[l] = a[w * 32 + l];
        for (int off : {16, 8, 4, 2, 1}) {
            float nxt[32];
            for (int l = 0; l < 32; ++l) nxt[l] = lane[l] + lane[l ^ off];
            for (int l = 0; l < 32; ++l) lane[l] = nxt[l];
        }
        wsum[w] = lane[0];
    }
    return ((wsum[0] + wsum[1]) + (wsum[2] + wsum[3]))
         + ((wsum[4] + wsum[5]) + (wsum[6] + wsum[7]));
}

static float ref_shgate_row(const void* w_shgate, bool bf16, const float* row) {
    float partials[256]{};
    const float4* x4 = reinterpret_cast<const float4*>(row);
    for (int tid = 0; tid < 256; ++tid) {
        if (bf16) {
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float w0 = __uint_as_float((p.x & 0xffffu) << 16);
            const float w1 = __uint_as_float(p.x & 0xffff0000u);
            const float w2 = __uint_as_float((p.y & 0xffffu) << 16);
            const float w3 = __uint_as_float(p.y & 0xffff0000u);
            const float w4 = __uint_as_float((p.z & 0xffffu) << 16);
            const float w5 = __uint_as_float(p.z & 0xffff0000u);
            const float w6 = __uint_as_float((p.w & 0xffffu) << 16);
            const float w7 = __uint_as_float(p.w & 0xffff0000u);
            const float4 xa = x4[tid * 2];
            const float4 xb = x4[tid * 2 + 1];
            float acc = fmaf(w0, xa.x, 0.0f);
            acc = fmaf(w1, xa.y, acc); acc = fmaf(w2, xa.z, acc); acc = fmaf(w3, xa.w, acc);
            acc = fmaf(w4, xb.x, acc); acc = fmaf(w5, xb.y, acc); acc = fmaf(w6, xb.z, acc);
            partials[tid] = fmaf(w7, xb.w, acc);
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            const float4 wa = w4[tid], wb = w4[256 + tid];
            const float4 xa = x4[tid], xb = x4[256 + tid];
            float acc = fmaf(wa.x, xa.x, 0.0f);
            acc = fmaf(wa.y, xa.y, acc); acc = fmaf(wa.z, xa.z, acc); acc = fmaf(wa.w, xa.w, acc);
            acc = fmaf(wb.x, xb.x, acc); acc = fmaf(wb.y, xb.y, acc); acc = fmaf(wb.z, xb.z, acc);
            partials[tid] = fmaf(wb.w, xb.w, acc);
        }
    }
    return ref_block_sum_f_256(partials);
}

// Pack plain U8 matrix [n_expert][2048] into Contig64 layout consumed by router SK8
static void pack_contig64_u8(const std::vector<uint8_t>& plain, int n_expert,
                             std::vector<uint4>& w64, std::vector<uint32_t>& wsums) {
    const int n_pad = ((n_expert + 63) / 64) * 64;
    w64.assign(size_t(n_pad / 64) * 32u * 4u * 64u, make_uint4(0u, 0u, 0u, 0u));
    wsums.assign(size_t(n_pad), 0u);
    auto* u32_out = reinterpret_cast<uint32_t*>(w64.data());
    for (int r = 0; r < n_expert; ++r) {
        uint32_t ws = 0u;
        const int b64 = r >> 6;
        const int sub = (r >> 4) & 3;
        const int r16 = r & 15;
        for (int c = 0; c < 2048; ++c) {
            const uint8_t bval = plain[size_t(r) * 2048u + size_t(c)];
            ws += bval;
            const int kt = c >> 6;
            const int ks = (c >> 4) & 3;
            const int k4 = (c >> 2) & 3;
            const int lane = (r16 << 2) | k4;
            const size_t u4_idx = ((size_t(b64) * 32u + size_t(kt)) * 4u + size_t(sub)) * 64u + size_t(lane);
            u32_out[u4_idx * 4u + size_t(ks)] |= (uint32_t(bval) << ((c & 3) * 8));
        }
        wsums[size_t(r)] = ws;
    }
}

static void ref_router_logits(const std::vector<uint8_t>& plain_w, const std::vector<float>& w_sc,
                              const std::vector<uint32_t>& w_su, const std::vector<uint32_t>& x_u32,
                              const std::vector<float>& x_sc, const std::vector<uint32_t>& x_su,
                              float router_scale, int n_expert, int rows, std::vector<float>& rl_out) {
    rl_out.assign(size_t(rows) * size_t(n_expert), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* xb = reinterpret_cast<const uint8_t*>(x_u32.data() + size_t(r) * 512u);
        for (int mr = 0; mr < n_expert; ++mr) {
            uint32_t dot = 0u;
            const uint8_t* wb = plain_w.data() + size_t(mr) * 2048u;
            for (int c = 0; c < 2048; ++c) dot += uint32_t(wb[c]) * uint32_t(xb[c]);
            const int32_t sd = static_cast<int32_t>(dot - ((w_su[size_t(mr)] + x_su[size_t(r)]) << 7) + 2048u * 16384u);
            rl_out[size_t(r) * size_t(n_expert) + size_t(mr)] = float(sd) * ((w_sc[size_t(mr)] * router_scale) * x_sc[size_t(r)]);
        }
    }
}

enum class DataPattern { MixedScale1000x, AllZeroRows, NegZeroSubnormal, RandomDense };

static void fill_xn(std::vector<float>& xn, int rows, DataPattern pat, uint32_t seed) {
    xn.assign(size_t(rows) * 2048u, 0.0f);
    for (int r = 0; r < rows; ++r) {
        float* dst = xn.data() + size_t(r) * 2048u;
        if (pat == DataPattern::AllZeroRows) {
            if ((r & 1) == 0) {
                std::fill(dst, dst + 2048, 0.0f);
            } else {
                for (int i = 0; i < 2048; ++i) dst[i] = float(int(h32(seed + r * 4099u + i) % 2001u) - 1000) * 0.003f;
            }
        } else if (pat == DataPattern::MixedScale1000x) {
            if (r % 4 == 2) {
                std::fill(dst, dst + 2048, 0.0f);
            } else {
                const float amp = (r % 4 == 0) ? 1e-3f : ((r % 4 == 1) ? 10.0f : 0.75f);
                for (int i = 0; i < 2048; ++i) {
                    dst[i] = float(int(h32(seed + r * 7919u + i * 17u) % 2001u) - 1000) * (amp * 0.001f);
                }
            }
        } else if (pat == DataPattern::NegZeroSubnormal) {
            const float neg0 = __uint_as_float(0x80000000u);
            for (int i = 0; i < 2048; ++i) {
                if (i % 5 == 0) dst[i] = neg0;
                else if (i % 5 == 1) dst[i] = 1e-30f;
                else dst[i] = float(int(h32(seed + r * 3571u + i) % 401u) - 200) * 0.01f;
            }
            if (r == 0) std::fill(dst, dst + 2048, neg0); // pure -0.0f row -> amax == 0!
        } else {
            for (int i = 0; i < 2048; ++i) {
                dst[i] = float(int(h32(seed + r * 10007u + i * 31u) % 4001u) - 2000) * 0.0015f;
            }
        }
    }
}

// =========================================================================
// Direct unit barrier + 0-ULP tests on r2_half0 and r4_qtr0
// =========================================================================
static void test_quant_helpers(int& max_bar_r2, int& max_bar_r4) {
    max_bar_r2 = 0;
    max_bar_r4 = 0;
    for (int rows : {1, 2}) {
        std::vector<float> xn;
        fill_xn(xn, rows, DataPattern::MixedScale1000x, 101u + uint32_t(rows));
        GuardedBuf<float> xn_g(xn.size(), true);
        std::memcpy(xn_g.ptr, xn.data(), xn.size() * sizeof(float));
        xn_g.lock_readonly();

        std::vector<uint32_t> got_u32(size_t(rows) * 512u, 0u);
        std::vector<float> got_sc(size_t(rows), -1.0f);
        std::vector<uint32_t> got_su(size_t(rows), 0u);

        const int bars = execute_cta(dim3(0, 0, 0), dim3(1, 1, 1), [&]() {
            TrackedSmem1D<uint32_t, 512> sx(cta->slot(60, "test_sx_r2", 512 * 4));
            float xsc0 = 0.0f, xsc1 = 0.0f;
            uint32_t xsu0 = 0u, xsu1 = 0u, q0_hi = 0u, q1_hi = 0u;
            inline_quant_fp32_2048_r2_half0(xn_g.ptr, rows, sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
            const int tid = int(threadIdx.x);
            got_u32[tid] = sx[tid];
            got_u32[256 + tid] = q0_hi;
            if (rows > 1) {
                got_u32[512 + tid] = sx[256 + tid];
                got_u32[768 + tid] = q1_hi;
            }
            if (tid == 0) {
                got_sc[0] = xsc0; got_su[0] = xsu0;
                if (rows > 1) { got_sc[1] = xsc1; got_su[1] = xsu1; }
            }
        });
        max_bar_r2 = std::max(max_bar_r2, bars);
        for (int r = 0; r < rows; ++r) {
            uint32_t ref_u[512]; float ref_s = 0.0f; uint32_t ref_su = 0u;
            ref_quant_row_2048(xn.data() + size_t(r) * 2048u, ref_u, ref_s, ref_su);
            require(bit_eq_f(got_sc[r], ref_s), "r2_half0 xsc mismatch");
            require(got_su[r] == ref_su, "r2_half0 xsu mismatch");
            for (int u = 0; u < 512; ++u) require(got_u32[size_t(r) * 512u + u] == ref_u[u], "r2_half0 u32 mismatch");
        }
    }

    for (int rows : {1, 2, 3, 4}) {
        std::vector<float> xn;
        fill_xn(xn, rows, (rows == 4) ? DataPattern::NegZeroSubnormal : DataPattern::MixedScale1000x, 202u + uint32_t(rows));
        GuardedBuf<float> xn_g(xn.size(), true);
        std::memcpy(xn_g.ptr, xn.data(), xn.size() * sizeof(float));
        xn_g.lock_readonly();

        std::vector<uint32_t> got_u32(size_t(rows) * 512u, 0u);
        std::vector<float> got_sc(size_t(rows), -1.0f);
        std::vector<uint32_t> got_su(size_t(rows), 0u);

        const int bars = execute_cta(dim3(0, 0, 0), dim3(1, 1, 1), [&]() {
            TrackedSmem1D<uint32_t, 512> sx(cta->slot(61, "test_sx_r4", 512 * 4));
            float sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0;
            uint32_t su0 = 0, su1 = 0, su2 = 0, su3 = 0;
            uint32_t qa0 = 0, qb0 = 0, qa1 = 0, qb1 = 0, qa2 = 0, qb2 = 0, qa3 = 0, qb3 = 0;
            inline_quant_fp32_2048_r4_qtr0(xn_g.ptr, rows, sx,
                                           sc0, su0, qa0, qb0,
                                           sc1, su1, qa1, qb1,
                                           sc2, su2, qa2, qb2,
                                           sc3, su3, qa3, qb3);
            const int tid = int(threadIdx.x);
            auto dump_r = [&](int ri, uint32_t qa, uint32_t qb) {
                if (ri >= rows) return;
                uint32_t* dst = got_u32.data() + size_t(ri) * 512u;
                if (tid < 128) { dst[tid] = sx[ri * 128 + tid]; dst[256 + tid] = qa; }
                else           { dst[tid] = qa;                 dst[256 + tid] = qb; }
            };
            dump_r(0, qa0, qb0); dump_r(1, qa1, qb1); dump_r(2, qa2, qb2); dump_r(3, qa3, qb3);
            if (tid == 0) {
                if (0 < rows) { got_sc[0] = sc0; got_su[0] = su0; }
                if (1 < rows) { got_sc[1] = sc1; got_su[1] = su1; }
                if (2 < rows) { got_sc[2] = sc2; got_su[2] = su2; }
                if (3 < rows) { got_sc[3] = sc3; got_su[3] = su3; }
            }
        });
        max_bar_r4 = std::max(max_bar_r4, bars);
        for (int r = 0; r < rows; ++r) {
            uint32_t ref_u[512]; float ref_s = 0.0f; uint32_t ref_su = 0u;
            ref_quant_row_2048(xn.data() + size_t(r) * 2048u, ref_u, ref_s, ref_su);
            require(bit_eq_f(got_sc[r], ref_s), "r4_qtr0 xsc mismatch");
            require(got_su[r] == ref_su, "r4_qtr0 xsu mismatch");
            for (int u = 0; u < 512; ++u) require(got_u32[size_t(r) * 512u + u] == ref_u[u], "r4_qtr0 u32 mismatch");
        }
    }
}

struct GridCase {
    const char* name;
    int R;
    int rows;
    bool bf16;
    int n_expert;
    bool write_xn;
    DataPattern pat;
};

static constexpr GridCase kGridCases[] = {
    {"c01_r2_rows1_bf16_n64_xn1",    2, 1, true,   64, true,  DataPattern::MixedScale1000x},
    {"c02_r2_rows2_bf16_n256_xn1",   2, 2, true,  256, true,  DataPattern::MixedScale1000x},
    {"c03_r2_rows2_f32_n128_xn0",    2, 2, false, 128, false, DataPattern::AllZeroRows},
    {"c04_r2_rows2_bf16_n64_neg0",   2, 2, true,   64, true,  DataPattern::NegZeroSubnormal},
    {"c05_r4_rows3_bf16_n256_xn1",   4, 3, true,  256, true,  DataPattern::MixedScale1000x},
    {"c06_r4_rows3_f32_n64_xn1",     4, 3, false,  64, true,  DataPattern::AllZeroRows},
    {"c07_r4_rows4_bf16_n256_xn1",   4, 4, true,  256, true,  DataPattern::RandomDense},
    {"c08_r4_rows4_f32_n128_xn0",    4, 4, false, 128, false, DataPattern::NegZeroSubnormal},
    {"c09_r4_rows4_bf16_n64_edge",   4, 4, true,   64, true,  DataPattern::MixedScale1000x},
    {"c10_r4_rows5_bf16_n64_by2",    4, 5, true,   64, true,  DataPattern::MixedScale1000x},
    {"c11_r4_rows7_f32_n128_by2",    4, 7, false, 128, true,  DataPattern::AllZeroRows},
    {"c12_r4_rows8_bf16_n256_by2",   4, 8, true,  256, true,  DataPattern::RandomDense},
    // Small n_expert (< 64 -> grid_x = 4 < 2 * rows = 8) testing small-grid fallback in fast_rN!
    {"c13_r4_rows4_bf16_n32_smallg", 4, 4, true,   32, true,  DataPattern::MixedScale1000x},
};

template <bool USE_FAST>
static void run_grid_case(const GridCase& tc, int& max_bars_r2, int& max_bars_r4) {
    const uint32_t seed = uint32_t(tc.rows * 131 + tc.n_expert * 17 + (tc.bf16 ? 7 : 3) + (USE_FAST ? 999 : 0));
    std::vector<float> xn;
    fill_xn(xn, tc.rows, tc.pat, seed);

    std::vector<uint8_t> plain_w(size_t(tc.n_expert) * 2048u);
    for (size_t i = 0; i < plain_w.size(); ++i) plain_w[i] = uint8_t(h32(seed + uint32_t(i)) & 0xFFu);
    std::vector<uint4> w64;
    std::vector<uint32_t> w_su;
    pack_contig64_u8(plain_w, tc.n_expert, w64, w_su);

    std::vector<float> w_sc(size_t(((tc.n_expert + 63) / 64) * 64), 0.0f);
    for (int i = 0; i < tc.n_expert; ++i) w_sc[size_t(i)] = 0.01f + float(h32(seed + 500u + uint32_t(i)) % 100u) * 0.001f;

    std::vector<uint16_t> w_sg_bf16(2048);
    std::vector<float> w_sg_f32(2048);
    for (int i = 0; i < 2048; ++i) {
        const float f = float(int(h32(seed + 8888u + uint32_t(i)) % 201u) - 100) * 0.02f;
        w_sg_f32[size_t(i)] = f;
        w_sg_bf16[size_t(i)] = uint16_t(__float_as_uint(f) >> 16);
    }
    const float router_scale = 0.75f;

    // Reference Oracle outputs
    std::vector<uint32_t> ref_xu(size_t(tc.rows) * 512u);
    std::vector<float> ref_xsc(size_t(tc.rows)), ref_sg(size_t(tc.rows));
    std::vector<uint32_t> ref_xsu(size_t(tc.rows));
    for (int r = 0; r < tc.rows; ++r) {
        ref_quant_row_2048(xn.data() + size_t(r) * 2048u, ref_xu.data() + size_t(r) * 512u, ref_xsc[size_t(r)], ref_xsu[size_t(r)]);
        ref_sg[size_t(r)] = ref_shgate_row(tc.bf16 ? static_cast<const void*>(w_sg_bf16.data()) : static_cast<const void*>(w_sg_f32.data()),
                                           tc.bf16, xn.data() + size_t(r) * 2048u);
    }
    std::vector<float> ref_rl;
    ref_router_logits(plain_w, w_sc, w_su, ref_xu, ref_xsc, ref_xsu, router_scale, tc.n_expert, tc.rows, ref_rl);

    // Hardware MMU tail-guarded input & output buffers!
    GuardedBuf<float> xn_g(xn.size(), true);
    std::memcpy(xn_g.ptr, xn.data(), xn.size() * sizeof(float));
    xn_g.lock_readonly();

    GuardedBuf<uint4> w64_g(w64.size(), true);
    std::memcpy(w64_g.ptr, w64.data(), w64.size() * sizeof(uint4));
    w64_g.lock_readonly();

    GuardedBuf<float> wsc_g(size_t(tc.n_expert), true);
    std::memcpy(wsc_g.ptr, w_sc.data(), size_t(tc.n_expert) * sizeof(float));
    wsc_g.lock_readonly();

    GuardedBuf<uint32_t> wsu_g(size_t(tc.n_expert), true);
    std::memcpy(wsu_g.ptr, w_su.data(), size_t(tc.n_expert) * sizeof(uint32_t));
    wsu_g.lock_readonly();

    GuardedBuf<uint16_t> wsg16_g(2048, true);
    std::memcpy(wsg16_g.ptr, w_sg_bf16.data(), 2048 * sizeof(uint16_t));
    wsg16_g.lock_readonly();

    GuardedBuf<float> wsg32_g(2048, true);
    std::memcpy(wsg32_g.ptr, w_sg_f32.data(), 2048 * sizeof(float));
    wsg32_g.lock_readonly();

    GuardedBuf<float> rl_g(size_t(tc.rows) * size_t(tc.n_expert), true);
    GuardedBuf<float> sg_g(size_t(tc.rows), true);
    GuardedBuf<uint32_t> xu_g(size_t(tc.rows) * 512u, true);
    GuardedBuf<float> xsc_g(size_t(tc.rows), true);
    GuardedBuf<uint32_t> xsu_g(size_t(tc.rows), true);
    std::fill_n(rl_g.ptr, rl_g.count, __uint_as_float(0x7fc01234u));
    std::fill_n(sg_g.ptr, sg_g.count, __uint_as_float(0x7fc01234u));
    if (tc.write_xn) {
        std::fill_n(xu_g.ptr, xu_g.count, 0xDEADBEEFu);
        std::fill_n(xsc_g.ptr, xsc_g.count, __uint_as_float(0x7fc01234u));
        std::fill_n(xsu_g.ptr, xsu_g.count, 0xDEADBEEFu);
    } else {
        // Lock PROT_NONE so any stray dereference when xn_u32_out==nullptr faults!
        xu_g.lock_none();
        xsc_g.lock_none();
        xsu_g.lock_none();
    }

    const unsigned gx = unsigned((tc.n_expert + 7) >> 3);
    const unsigned gy = unsigned((tc.rows + tc.R - 1) / tc.R);
    const void* wsg_ptr = tc.bf16 ? static_cast<const void*>(wsg16_g.ptr) : static_cast<const void*>(wsg32_g.ptr);
    uint32_t* xu_p = tc.write_xn ? xu_g.ptr : nullptr;
    float* xsc_p = tc.write_xn ? xsc_g.ptr : nullptr;
    uint32_t* xsu_p = tc.write_xn ? xsu_g.ptr : nullptr;

    for (unsigned by = 0; by < gy; ++by) {
        for (unsigned bx = 0; bx < gx; ++bx) {
            const int bars = execute_cta(dim3(bx, by, 0), dim3(gx, gy, 1), [&]() {
                if constexpr (!USE_FAST) {
                    if (tc.R == 2 && tc.bf16)       imma_u8_router_shgate_inline_rN_kernel<true, 2>(w64_g.ptr, wsc_g.ptr, wsu_g.ptr, wsg_ptr, xn_g.ptr, xu_p, xsc_p, xsu_p, rl_g.ptr, sg_g.ptr, router_scale, tc.n_expert, tc.rows);
                    else if (tc.R == 2 && !tc.bf16) imma_u8_router_shgate_inline_rN_kernel<false, 2>(w64_g.ptr, wsc_g.ptr, wsu_g.ptr, wsg_ptr, xn_g.ptr, xu_p, xsc_p, xsu_p, rl_g.ptr, sg_g.ptr, router_scale, tc.n_expert, tc.rows);
                    else if (tc.R == 4 && tc.bf16)  imma_u8_router_shgate_inline_rN_kernel<true, 4>(w64_g.ptr, wsc_g.ptr, wsu_g.ptr, wsg_ptr, xn_g.ptr, xu_p, xsc_p, xsu_p, rl_g.ptr, sg_g.ptr, router_scale, tc.n_expert, tc.rows);
                    else                            imma_u8_router_shgate_inline_rN_kernel<false, 4>(w64_g.ptr, wsc_g.ptr, wsu_g.ptr, wsg_ptr, xn_g.ptr, xu_p, xsc_p, xsu_p, rl_g.ptr, sg_g.ptr, router_scale, tc.n_expert, tc.rows);
                } else {
#if INCLUDE_FAST_KERNEL
                    if (tc.R == 2 && tc.bf16)       imma_u8_router_shgate_fast_rN_kernel<true, 2>(w64_g.ptr, wsc_g.ptr, wsu_g.ptr, wsg_ptr, xn_g.ptr, xu_p, xsc_p, xsu_p, rl_g.ptr, sg_g.ptr, router_scale, tc.n_expert, tc.rows);
                    else if (tc.R == 2 && !tc.bf16) imma_u8_router_shgate_fast_rN_kernel<false, 2>(w64_g.ptr, wsc_g.ptr, wsu_g.ptr, wsg_ptr, xn_g.ptr, xu_p, xsc_p, xsu_p, rl_g.ptr, sg_g.ptr, router_scale, tc.n_expert, tc.rows);
                    else if (tc.R == 4 && tc.bf16)  imma_u8_router_shgate_fast_rN_kernel<true, 4>(w64_g.ptr, wsc_g.ptr, wsu_g.ptr, wsg_ptr, xn_g.ptr, xu_p, xsc_p, xsu_p, rl_g.ptr, sg_g.ptr, router_scale, tc.n_expert, tc.rows);
                    else                            imma_u8_router_shgate_fast_rN_kernel<false, 4>(w64_g.ptr, wsc_g.ptr, wsu_g.ptr, wsg_ptr, xn_g.ptr, xu_p, xsc_p, xsu_p, rl_g.ptr, sg_g.ptr, router_scale, tc.n_expert, tc.rows);
#endif
                }
            });
            if (tc.R == 2) max_bars_r2 = std::max(max_bars_r2, bars);
            else           max_bars_r4 = std::max(max_bars_r4, bars);
        }
    }

    // 0-ULP bit-exact check across ALL 5 outputs!
    for (int r = 0; r < tc.rows; ++r) {
        if (!bit_eq_f(sg_g.ptr[r], ref_sg[size_t(r)])) {
            std::ostringstream os;
            os << tc.name << " sg_out[" << r << "] 0-ULP mismatch: ref=" << ref_sg[size_t(r)]
               << " (0x" << std::hex << __float_as_uint(ref_sg[size_t(r)]) << ") got=" << sg_g.ptr[r]
               << " (0x" << __float_as_uint(sg_g.ptr[r]) << ")";
            throw std::runtime_error(os.str());
        }
        if (tc.write_xn) {
            if (!bit_eq_f(xsc_g.ptr[r], ref_xsc[size_t(r)])) {
                std::ostringstream os;
                os << tc.name << " xn_sc_out[" << r << "] mismatch";
                throw std::runtime_error(os.str());
            }
            if (xsu_g.ptr[r] != ref_xsu[size_t(r)]) {
                std::ostringstream os;
                os << tc.name << " xn_su_out[" << r << "] mismatch: ref=" << ref_xsu[size_t(r)] << " got=" << xsu_g.ptr[r];
                throw std::runtime_error(os.str());
            }
            for (int u = 0; u < 512; ++u) {
                const size_t idx = size_t(r) * 512u + size_t(u);
                if (xu_g.ptr[idx] != ref_xu[idx]) {
                    std::ostringstream os;
                    os << tc.name << " xn_u32_out[" << r << "," << u << "] mismatch: ref=0x"
                       << std::hex << ref_xu[idx] << " got=0x" << xu_g.ptr[idx];
                    throw std::runtime_error(os.str());
                }
            }
        }
        for (int mr = 0; mr < tc.n_expert; ++mr) {
            const size_t idx = size_t(r) * size_t(tc.n_expert) + size_t(mr);
            if (!bit_eq_f(rl_g.ptr[idx], ref_rl[idx])) {
                std::ostringstream os;
                os << tc.name << " rl_out[" << r << "," << mr << "] 0-ULP mismatch: ref="
                   << ref_rl[idx] << " got=" << rl_g.ptr[idx];
                throw std::runtime_error(os.str());
            }
        }
    }
}

int main() {
    std::fesetround(FE_TONEAREST);
    auto rt = std::make_unique<CtaRuntime>();
    cta = rt.get();

    int q_bar_r2 = 0, q_bar_r4 = 0;
    int inl_bar_r2 = 0, inl_bar_r4 = 0;
    int fast_bar_r2 = 0, fast_bar_r4 = 0;

    try {
        test_quant_helpers(q_bar_r2, q_bar_r4);
        for (const auto& tc : kGridCases) {
            run_grid_case<false>(tc, inl_bar_r2, inl_bar_r4);
#if INCLUDE_FAST_KERNEL
            run_grid_case<true>(tc, fast_bar_r2, fast_bar_r4);
#endif
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "WITNESS_FAIL: %s\n", ex.what());
        return 1;
    }

    std::printf("{\"q_r2\":%d,\"q_r4\":%d,\"inl_r2\":%d,\"inl_r4\":%d,\"fast_r2\":%d,\"fast_r4\":%d,\"cases\":%zu}\n",
                q_bar_r2, q_bar_r4, inl_bar_r2, inl_bar_r4, fast_bar_r2, fast_bar_r4, sizeof(kGridCases) / sizeof(kGridCases[0]));
    return 0;
}
'''
    return (
        f"#define INCLUDE_FAST_KERNEL {fast_flag}\n"
        + FIBER_GUARDED_SMEM_CPP.replace("@DEVICE@", dev_code)
        + driver
    )


def audit_r4_live_256t_witness(repack_src: str, tag: str = "r4_live256t") -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    rp = strip_comments(preprocess_view(repack_src, MUSA_DEV_MACROS))
    has_fast = extract_definition(rp, FAST_RN_KERNEL, required=False) is not None
    if not has_fast:
        errs.append(("R4_FAST_KERNEL_ABSENT", f"{FAST_RN_KERNEL} missing; cannot run Layer 2 256T witness"))

    cpp = build_router_256t_witness_cpp(repack_src, include_fast=has_fast)
    exe = compile_cached_cpp(cpp, tag)
    p = subprocess.run([str(exe)], text=True, capture_output=True, timeout=60)
    if p.returncode != 0:
        errs.append(("R4_256T_WITNESS_FAILED", f"rc={p.returncode} stderr={p.stderr.strip()!r}"))
        return errs

    res = json.loads(p.stdout.strip())
    if res["q_r2"] > 4:
        errs.append(("R4_R2HALF_BARRIERS_EXCEEDED", f"{R2_QUANT_HELPER} dynamic barriers = {res['q_r2']} > 4"))
    if res["q_r4"] > 8:
        errs.append(("R4_R4QTR_BARRIERS_EXCEEDED", f"{R4_QUANT_HELPER} dynamic barriers = {res['q_r4']} > 8"))
    if res["inl_r2"] > 10:
        errs.append(("R4_INLINE_R2_BARRIERS_EXCEEDED", f"{INLINE_RN_KERNEL}<R=2> dynamic barriers = {res['inl_r2']} > 10"))
    if res["inl_r4"] > 18:
        errs.append(("R4_INLINE_R4_BARRIERS_EXCEEDED", f"{INLINE_RN_KERNEL}<R=4> dynamic barriers = {res['inl_r4']} > 18"))
    if has_fast:
        if res["fast_r2"] > 5:
            errs.append(("R4_FAST_R2_BARRIERS_EXCEEDED", f"{FAST_RN_KERNEL}<R=2> dynamic barriers = {res['fast_r2']} > 5"))
        if res["fast_r4"] > 5:
            errs.append(("R4_FAST_R4_BARRIERS_EXCEEDED", f"{FAST_RN_KERNEL}<R=4> dynamic barriers = {res['fast_r4']} > 5"))
    return errs


# =============================================================================
# Section 5: R5 Adversarial Mutant Self-Checks (Synthetic Golden Fixture + 7 Mutants)
# =============================================================================

SYNTHETIC_GOLDEN_HIP = r'''
#if defined(__MUSA_BUILD__)
__device__ __forceinline__ float imma_block_max_256_shfl(float v, float* sw) {
    const int tid = int(threadIdx.x);
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return fmaxf(fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3])),
                 fmaxf(fmaxf(sw[4], sw[5]), fmaxf(sw[6], sw[7])));
}

__device__ __forceinline__ uint32_t imma_block_sum_u_256_shfl(uint32_t v, uint32_t* sw) {
    const int tid = int(threadIdx.x);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
}

__device__ __forceinline__ float imma_block_sum_f_256_shfl(float v, float* sw) {
    const int tid = int(threadIdx.x);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((tid & 31) == 0) sw[tid >> 5] = v;
    __syncthreads();
    return ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
}

__device__ __forceinline__ uint32_t pack4_u8_from_f4(float4 v, float inv, uint32_t& lsum) {
    int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
    const uint32_t u0 = uint32_t(q0 + 128), u1 = uint32_t(q1 + 128), u2 = uint32_t(q2 + 128), u3 = uint32_t(q3 + 128);
    lsum += u0 + u1 + u2 + u3;
    return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
}

__device__ __forceinline__ void
inline_quant_fp32_2048_r2_half0(const float* __restrict__ x, int rows, uint32_t* sx,
                                float& xsc0, uint32_t& xsu0, uint32_t& q0_hi,
                                float& xsc1, uint32_t& xsu1, uint32_t& q1_hi) {
    const int tid = int(threadIdx.x);
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[16];
    auto quant_row = [&](const float* rx, uint32_t* dst_lo, uint32_t* sw_sum, float& out_sc, uint32_t& out_su, uint32_t& out_hi) {
        const float4* x4 = reinterpret_cast<const float4*>(rx);
        const float4 v0 = x4[tid];
        const float4 v1 = x4[256 + tid];
        float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float row_amax = imma_block_max_256_shfl(am, s_wmax);
        out_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        uint32_t lsum = 0u;
        if (row_amax > 0.0f) {
            dst_lo[tid] = pack4_u8_from_f4(v0, inv, lsum);
            out_hi = pack4_u8_from_f4(v1, inv, lsum);
        } else {
            dst_lo[tid] = 0x80808080u;
            out_hi = 0x80808080u;
            lsum = 8u * 128u;
        }
        out_su = imma_block_sum_u_256_shfl(lsum, sw_sum);
    };
    quant_row(x, sx, s_wsum, xsc0, xsu0, q0_hi);
    const int r1 = (1 < rows) ? 1 : 0;
    quant_row(x + size_t(r1) * 2048u, sx + 256, s_wsum + 8, xsc1, xsu1, q1_hi);
}

__device__ __forceinline__ void
inline_quant_fp32_2048_r4_qtr0(const float* __restrict__ x, int rows, uint32_t* sx,
                               float& xsc0, uint32_t& xsu0, uint32_t& q_a0, uint32_t& q_b0,
                               float& xsc1, uint32_t& xsu1, uint32_t& q_a1, uint32_t& q_b1,
                               float& xsc2, uint32_t& xsu2, uint32_t& q_a2, uint32_t& q_b2,
                               float& xsc3, uint32_t& xsu3, uint32_t& q_a3, uint32_t& q_b3) {
    const int tid = int(threadIdx.x);
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[16];
    for (int ri = 0; ri < 4; ++ri) {
        float r_sc = 0.0f;
        uint32_t r_su = 0u, r_qa = 0x80808080u, r_qb = 0x80808080u;
        if (ri < rows) {
            const float4* x4 = reinterpret_cast<const float4*>(x + size_t(ri) * 2048u);
            const float4 v0 = x4[tid];
            const float4 v1 = x4[256 + tid];
            float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            const float row_amax = imma_block_max_256_shfl(am, s_wmax);
            r_sc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
            const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            uint32_t lsum = 0u;
            uint32_t v_lo = 0x80808080u, v_hi = 0x80808080u;
            if (row_amax > 0.0f) {
                v_lo = pack4_u8_from_f4(v0, inv, lsum);
                v_hi = pack4_u8_from_f4(v1, inv, lsum);
            } else {
                lsum = 8u * 128u;
            }
            if (tid < 128) { sx[ri * 128 + tid] = v_lo; r_qa = v_hi; }
            else           { r_qa = v_lo;               r_qb = v_hi; }
            r_su = imma_block_sum_u_256_shfl(lsum, s_wsum + ((ri & 1) << 3));
        } else if (tid < 128) {
            sx[ri * 128 + tid] = 0x80808080u;
        }
        if (ri == 0)      { xsc0 = r_sc; xsu0 = r_su; q_a0 = r_qa; q_b0 = r_qb; }
        else if (ri == 1) { xsc1 = r_sc; xsu1 = r_su; q_a1 = r_qa; q_b1 = r_qb; }
        else if (ri == 2) { xsc2 = r_sc; xsu2 = r_su; q_a2 = r_qa; q_b2 = r_qb; }
        else              { xsc3 = r_sc; xsu3 = r_su; q_a3 = r_qa; q_b3 = r_qb; }
    }
    if (rows < 4) __syncthreads();
}

template <bool SHGATE_BF16, int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_inline_rN_kernel(const uint4* __restrict__ w64,
                                       const float* __restrict__ w_scales,
                                       const uint32_t* __restrict__ w_sums,
                                       const void* __restrict__ w_shgate,
                                       const float* __restrict__ xn_f32,
                                       uint32_t* __restrict__ xn_u32_out,
                                       float* __restrict__ xn_sc_out,
                                       uint32_t* __restrict__ xn_su_out,
                                       float* __restrict__ rl_out,
                                       float* __restrict__ sg_out,
                                       float router_scale, int n_expert, int rows) {
    static_assert(R == 2 || R == 4);
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, rows - row_base);
    if (rem <= 0) return;
    xn_f32 += size_t(row_base) * 2048u;
    if (xn_u32_out) xn_u32_out += size_t(row_base) * 512u;
    if (xn_sc_out) xn_sc_out += row_base;
    if (xn_su_out) xn_su_out += row_base;
    rl_out += size_t(row_base) * size_t(n_expert);
    sg_out += row_base;
    rows = rem;
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    __shared__ union {
        float sf[R * 8];
        uint32_t sx[512];
        unsigned int sr[R * 64];
    } sm;

    if (blk == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32);
        const int r1 = (1 < rows) ? 1 : 0;
        const int r2 = (2 < rows) ? 2 : 0;
        const int r3 = (3 < rows) ? 3 : 0;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if constexpr (SHGATE_BF16) {
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float w0 = __uint_as_float((p.x & 0xffffu) << 16);
            const float w1 = __uint_as_float(p.x & 0xffff0000u);
            const float w2 = __uint_as_float((p.y & 0xffffu) << 16);
            const float w3 = __uint_as_float(p.y & 0xffff0000u);
            const float w4 = __uint_as_float((p.z & 0xffffu) << 16);
            const float w5 = __uint_as_float(p.z & 0xffff0000u);
            const float w6 = __uint_as_float((p.w & 0xffffu) << 16);
            const float w7 = __uint_as_float(p.w & 0xffff0000u);
            auto dot8 = [&](int ri) -> float {
                const float4 xa = x4[size_t(ri) * 512u + size_t(tid * 2)];
                const float4 xb = x4[size_t(ri) * 512u + size_t(tid * 2 + 1)];
                float acc = fmaf(w0, xa.x, 0.0f);
                acc = fmaf(w1, xa.y, acc); acc = fmaf(w2, xa.z, acc); acc = fmaf(w3, xa.w, acc);
                acc = fmaf(w4, xb.x, acc); acc = fmaf(w5, xb.y, acc); acc = fmaf(w6, xb.z, acc);
                return fmaf(w7, xb.w, acc);
            };
            a0 = dot8(0); a1 = dot8(r1);
            if constexpr (R == 4) { a2 = dot8(r2); a3 = dot8(r3); }
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            const float4 wa = w4[tid], wb = w4[256 + tid];
            auto dot8 = [&](int ri) -> float {
                const float4 xa = x4[size_t(ri) * 512u + size_t(tid)];
                const float4 xb = x4[size_t(ri) * 512u + 256u + size_t(tid)];
                float acc = fmaf(wa.x, xa.x, 0.0f);
                acc = fmaf(wa.y, xa.y, acc); acc = fmaf(wa.z, xa.z, acc); acc = fmaf(wa.w, xa.w, acc);
                acc = fmaf(wb.x, xb.x, acc); acc = fmaf(wb.y, xb.y, acc); acc = fmaf(wb.z, xb.z, acc);
                return fmaf(wb.w, xb.w, acc);
            };
            a0 = dot8(0); a1 = dot8(r1);
            if constexpr (R == 4) { a2 = dot8(r2); a3 = dot8(r3); }
        }
        auto wred = [](float v) {
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            return v;
        };
        a0 = wred(a0); a1 = wred(a1);
        if constexpr (R == 4) { a2 = wred(a2); a3 = wred(a3); }
        if ((tid & 31) == 0) {
            const int w = tid >> 5;
            sm.sf[w] = a0; sm.sf[8 + w] = a1;
            if constexpr (R == 4) { sm.sf[16 + w] = a2; sm.sf[24 + w] = a3; }
        }
        __syncthreads();
        if (tid == 0) {
            auto s8 = [&](int o) {
                return ((sm.sf[o + 0] + sm.sf[o + 1]) + (sm.sf[o + 2] + sm.sf[o + 3]))
                     + ((sm.sf[o + 4] + sm.sf[o + 5]) + (sm.sf[o + 6] + sm.sf[o + 7]));
            };
            if (0 < rows) sg_out[0] = s8(0);
            if (1 < rows) sg_out[1] = s8(8);
            if constexpr (R == 4) {
                if (2 < rows) sg_out[2] = s8(16);
                if (3 < rows) sg_out[3] = s8(24);
            }
        }
        __syncthreads();
    }

    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q0_hi = 0x80808080u, q_b0 = 0x80808080u, q1_hi = 0x80808080u, q_b1 = 0x80808080u;
    uint32_t q_a2 = 0x80808080u, q_b2 = 0x80808080u, q_a3 = 0x80808080u, q_b3 = 0x80808080u;
    if constexpr (R == 2) {
        inline_quant_fp32_2048_r2_half0(xn_f32, rows, sm.sx, xsc0, xsu0, q0_hi, xsc1, xsu1, q1_hi);
    } else {
        inline_quant_fp32_2048_r4_qtr0(xn_f32, rows, sm.sx,
                                       xsc0, xsu0, q0_hi, q_b0, xsc1, xsu1, q1_hi, q_b1,
                                       xsc2, xsu2, q_a2, q_b2, xsc3, xsu3, q_a3, q_b3);
    }
    if (blk == 0 && xn_u32_out) {
        if constexpr (R == 2) {
            xn_u32_out[tid] = sm.sx[tid]; xn_u32_out[256 + tid] = q0_hi;
            if (1 < rows) { xn_u32_out[512 + tid] = sm.sx[256 + tid]; xn_u32_out[768 + tid] = q1_hi; }
        } else {
            auto store_q = [&](int ri, uint32_t qa, uint32_t qb) {
                uint32_t* dst = xn_u32_out + size_t(ri) * 512u;
                if (tid < 128) { dst[tid] = sm.sx[ri * 128 + tid]; dst[256 + tid] = qa; }
                else           { dst[tid] = qa;                    dst[256 + tid] = qb; }
            };
            store_q(0, q0_hi, q_b0);
            if (1 < rows) store_q(1, q1_hi, q_b1);
            if (2 < rows) store_q(2, q_a2, q_b2);
            if (3 < rows) store_q(3, q_a3, q_b3);
        }
        if (tid == 0) {
            xn_sc_out[0] = xsc0; xn_su_out[0] = xsu0;
            if (1 < rows) { xn_sc_out[1] = xsc1; xn_su_out[1] = xsu1; }
            if constexpr (R == 4) {
                if (2 < rows) { xn_sc_out[2] = xsc2; xn_su_out[2] = xsu2; }
                if (3 < rows) { xn_sc_out[3] = xsc3; xn_su_out[3] = xsu3; }
            }
        }
    }

    const int b64 = blk >> 3, sub16 = (blk >> 1) & 3, sub8 = blk & 1;
    const int lane32 = tid & 31, k_sub = tid >> 5, k4 = tid & 3;
    const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u + size_t(sub8) * 32u + size_t(lane32));
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 wv = wp[size_t(k_sub) * 256u];
    for (int kt = k_sub; kt < 32; kt += 8) {
        const uint4 wv_nxt = (kt + 8 < 32) ? wp[size_t(kt + 8) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        const int ko = ((R == 2) ? (kt & 15) : (kt & 7)) * 16 + k4;
        const uint32_t* xp0 = sm.sx + ko;
        acc0 = __dp4a(wv.x, xp0[0], acc0); acc0 = __dp4a(wv.y, xp0[4], acc0);
        acc0 = __dp4a(wv.z, xp0[8], acc0); acc0 = __dp4a(wv.w, xp0[12], acc0);
        const uint32_t* xp1 = sm.sx + ((R == 2) ? 256 : 128) + ko;
        acc1 = __dp4a(wv.x, xp1[0], acc1); acc1 = __dp4a(wv.y, xp1[4], acc1);
        acc1 = __dp4a(wv.z, xp1[8], acc1); acc1 = __dp4a(wv.w, xp1[12], acc1);
        if constexpr (R == 4) {
            const uint32_t* xp2 = sm.sx + 256 + ko;
            acc2 = __dp4a(wv.x, xp2[0], acc2); acc2 = __dp4a(wv.y, xp2[4], acc2);
            acc2 = __dp4a(wv.z, xp2[8], acc2); acc2 = __dp4a(wv.w, xp2[12], acc2);
            const uint32_t* xp3 = sm.sx + 384 + ko;
            acc3 = __dp4a(wv.x, xp3[0], acc3); acc3 = __dp4a(wv.y, xp3[4], acc3);
            acc3 = __dp4a(wv.z, xp3[8], acc3); acc3 = __dp4a(wv.w, xp3[12], acc3);
        }
        if constexpr (R == 2) {
            if (kt == k_sub + 8) {
                __syncthreads();
                sm.sx[tid] = q0_hi;
                if (1 < rows) sm.sx[256 + tid] = q1_hi;
                __syncthreads();
            }
        } else {
            const int p = kt >> 3;
            if (p < 3) {
                __syncthreads();
                if (p == 0 && tid >= 128) {
                    const int lt = tid - 128;
                    sm.sx[0 * 128 + lt] = q0_hi; sm.sx[1 * 128 + lt] = q1_hi;
                    sm.sx[2 * 128 + lt] = q_a2;  sm.sx[3 * 128 + lt] = q_a3;
                } else if (p == 1 && tid < 128) {
                    sm.sx[0 * 128 + tid] = q0_hi; sm.sx[1 * 128 + tid] = q1_hi;
                    sm.sx[2 * 128 + tid] = q_a2;  sm.sx[3 * 128 + tid] = q_a3;
                } else if (p == 2 && tid >= 128) {
                    const int lt = tid - 128;
                    sm.sx[0 * 128 + lt] = q_b0; sm.sx[1 * 128 + lt] = q_b1;
                    sm.sx[2 * 128 + lt] = q_b2; sm.sx[3 * 128 + lt] = q_b3;
                }
                __syncthreads();
            }
        }
        wv = wv_nxt;
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if constexpr (R == 4) {
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }
    __syncthreads();
    if (k4 == 0) {
        const int idx = k_sub * 8 + (lane32 >> 2);
        sm.sr[idx] = acc0; sm.sr[64 + idx] = acc1;
        if constexpr (R == 4) { sm.sr[128 + idx] = acc2; sm.sr[192 + idx] = acc3; }
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = blk * 8 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            const size_t ldo = size_t(n_expert);
            const uint32_t d0 = sm.sr[tid] + sm.sr[8 + tid] + sm.sr[16 + tid] + sm.sr[24 + tid]
                              + sm.sr[32 + tid] + sm.sr[40 + tid] + sm.sr[48 + tid] + sm.sr[56 + tid];
            rl_out[mr] = float(static_cast<int32_t>(d0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t d1 = sm.sr[64 + tid] + sm.sr[72 + tid] + sm.sr[80 + tid] + sm.sr[88 + tid]
                                  + sm.sr[96 + tid] + sm.sr[104 + tid] + sm.sr[112 + tid] + sm.sr[120 + tid];
                rl_out[ldo + size_t(mr)] = float(static_cast<int32_t>(d1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            }
            if constexpr (R == 4) {
                if (2 < rows) {
                    const uint32_t d2 = sm.sr[128 + tid] + sm.sr[136 + tid] + sm.sr[144 + tid] + sm.sr[152 + tid]
                                      + sm.sr[160 + tid] + sm.sr[168 + tid] + sm.sr[176 + tid] + sm.sr[184 + tid];
                    rl_out[ldo * 2u + size_t(mr)] = float(static_cast<int32_t>(d2 - ((wsu + xsu2) << 7) + 2048u * 16384u)) * (ws * xsc2);
                }
                if (3 < rows) {
                    const uint32_t d3 = sm.sr[192 + tid] + sm.sr[200 + tid] + sm.sr[208 + tid] + sm.sr[216 + tid]
                                      + sm.sr[224 + tid] + sm.sr[232 + tid] + sm.sr[240 + tid] + sm.sr[248 + tid];
                    rl_out[ldo * 3u + size_t(mr)] = float(static_cast<int32_t>(d3 - ((wsu + xsu3) << 7) + 2048u * 16384u)) * (ws * xsc3);
                }
            }
        }
    }
}

template <bool SHGATE_BF16, int R>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_fast_rN_kernel(const uint4* __restrict__ w64,
                                     const float* __restrict__ w_scales,
                                     const uint32_t* __restrict__ w_sums,
                                     const void* __restrict__ w_shgate,
                                     const float* __restrict__ xn_f32,
                                     uint32_t* __restrict__ xn_u32_out,
                                     float* __restrict__ xn_sc_out,
                                     uint32_t* __restrict__ xn_su_out,
                                     float* __restrict__ rl_out,
                                     float* __restrict__ sg_out,
                                     float router_scale, int n_expert, int rows) {
    static_assert(R == 2 || R == 4);
    const int row_base = int(blockIdx.y) * R;
    const int rem = min(R, rows - row_base);
    if (rem <= 0) return;
    xn_f32 += size_t(row_base) * 2048u;
    if (xn_u32_out) xn_u32_out += size_t(row_base) * 512u;
    if (xn_sc_out) xn_sc_out += row_base;
    if (xn_su_out) xn_su_out += row_base;
    rl_out += size_t(row_base) * size_t(n_expert);
    sg_out += row_base;
    rows = rem;

    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    __shared__ uint32_t sx[R * 512];
    __shared__ unsigned int sr[R * 64];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_sf[8];

    // 1. Distributed 0-ULP sh_gate: CTA `blk < rows` computes row `blk` in 1 barrier!
    if (blk < rows) {
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(blk) * 2048u);
        float a = 0.0f;
        if constexpr (SHGATE_BF16) {
            const uint4 p = reinterpret_cast<const uint4*>(w_shgate)[tid];
            const float4 xa = x4[tid * 2];
            const float4 xb = x4[tid * 2 + 1];
            a = fmaf(__uint_as_float((p.x & 0xffffu) << 16), xa.x, 0.0f);
            a = fmaf(__uint_as_float(p.x & 0xffff0000u),     xa.y, a);
            a = fmaf(__uint_as_float((p.y & 0xffffu) << 16), xa.z, a);
            a = fmaf(__uint_as_float(p.y & 0xffff0000u),     xa.w, a);
            a = fmaf(__uint_as_float((p.z & 0xffffu) << 16), xb.x, a);
            a = fmaf(__uint_as_float(p.z & 0xffff0000u),     xb.y, a);
            a = fmaf(__uint_as_float((p.w & 0xffffu) << 16), xb.z, a);
            a = fmaf(__uint_as_float(p.w & 0xffff0000u),     xb.w, a);
        } else {
            const float4* w4 = reinterpret_cast<const float4*>(w_shgate);
            const float4 wa = w4[tid], wb = w4[256 + tid];
            const float4 xa = x4[tid], xb = x4[256 + tid];
            a = fmaf(wa.x, xa.x, 0.0f);
            a = fmaf(wa.y, xa.y, a); a = fmaf(wa.z, xa.z, a); a = fmaf(wa.w, xa.w, a);
            a = fmaf(wb.x, xb.x, a); a = fmaf(wb.y, xb.y, a); a = fmaf(wb.z, xb.z, a);
            a = fmaf(wb.w, xb.w, a);
        }
        const float tot = imma_block_sum_f_256_shfl(a, s_sf);
        if (tid == 0) sg_out[blk] = tot;
    }

    // 2. 2-Barrier Sub-CTA Parallel 1-Pass Quant into sx[R * 512]
    constexpr int kWarpsPerRow = 8 / R;
    constexpr int kTpr = 256 / R;
    const int my_r = tid / kTpr;
    const int lt = tid % kTpr;
    const int warp = tid >> 5;
    float am = 0.0f;
    if (my_r < rows) {
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(my_r) * 2048u);
        for (int s = 0; s < 512; s += kTpr) {
            const float4 v = x4[s + lt];
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    if ((tid & 31) == 0) s_wmax[warp] = am;
    __syncthreads();

    auto row_amax_fn = [&](int ri) -> float {
        const int wb = ri * kWarpsPerRow;
        if constexpr (R == 2) return fmaxf(fmaxf(s_wmax[wb], s_wmax[wb + 1]), fmaxf(s_wmax[wb + 2], s_wmax[wb + 3]));
        else                  return fmaxf(s_wmax[wb], s_wmax[wb + 1]);
    };
    const float my_amax = (my_r < rows) ? row_amax_fn(my_r) : 0.0f;
    const float my_inv = (my_amax > 0.0f) ? (127.0f / my_amax) : 0.0f;
    uint32_t lsum = 0u;
    if (my_r < rows) {
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + size_t(my_r) * 2048u);
        for (int s = 0; s < 512; s += kTpr) {
            if (my_amax > 0.0f) {
                sx[my_r * 512 + s + lt] = pack4_u8_from_f4(x4[s + lt], my_inv, lsum);
            } else {
                sx[my_r * 512 + s + lt] = 0x80808080u;
                lsum += 4u * 128u;
            }
        }
    } else {
        for (int s = 0; s < 512; s += kTpr) sx[my_r * 512 + s + lt] = 0x80808080u;
    }
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
    if ((tid & 31) == 0) s_wsum[warp] = lsum;
    __syncthreads();

    auto row_sc = [&](int ri) -> float {
        const float a = (ri < rows) ? row_amax_fn(ri) : 0.0f;
        return (a > 0.0f) ? (a * (1.0f / 127.0f)) : 0.0f;
    };
    auto row_su = [&](int ri) -> uint32_t {
        if (ri >= rows) return 0u;
        const int wb = ri * kWarpsPerRow;
        if constexpr (R == 2) return (s_wsum[wb] + s_wsum[wb + 1]) + (s_wsum[wb + 2] + s_wsum[wb + 3]);
        else                  return s_wsum[wb] + s_wsum[wb + 1];
    };
    const float xsc0 = row_sc(0), xsc1 = row_sc(1);
    const uint32_t xsu0 = row_su(0), xsu1 = row_su(1);
    float xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu2 = 0u, xsu3 = 0u;
    if constexpr (R == 4) { xsc2 = row_sc(2); xsc3 = row_sc(3); xsu2 = row_su(2); xsu3 = row_su(3); }

    // 3. Disjoint xn_u32_out writeback with small-grid fallback
    if (xn_u32_out) {
        const int gx = int(gridDim.x);
        if (gx >= 2 * rows) {
            if (blk >= rows && blk < 2 * rows) {
                const int ri = blk - rows;
                xn_u32_out[size_t(ri) * 512u + size_t(tid)] = sx[ri * 512 + tid];
                xn_u32_out[size_t(ri) * 512u + 256u + size_t(tid)] = sx[ri * 512 + 256 + tid];
                if (tid == 0) {
                    xn_sc_out[ri] = row_sc(ri);
                    xn_su_out[ri] = row_su(ri);
                }
            }
        } else if (blk == 0) {
            for (int ri = 0; ri < rows; ++ri) {
                xn_u32_out[size_t(ri) * 512u + size_t(tid)] = sx[ri * 512 + tid];
                xn_u32_out[size_t(ri) * 512u + 256u + size_t(tid)] = sx[ri * 512 + 256 + tid];
                if (tid == 0) {
                    xn_sc_out[ri] = row_sc(ri);
                    xn_su_out[ri] = row_su(ri);
                }
            }
        }
    }

    // 4. 1-Pass SK8 K-loop (0 barriers inside K-loop!)
    const int b64 = blk >> 3, sub16 = (blk >> 1) & 3, sub8 = blk & 1;
    const int lane32 = tid & 31, k_sub = tid >> 5, k4 = tid & 3;
    const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u + size_t(sub8) * 32u + size_t(lane32));
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint4 wv = wp[size_t(k_sub) * 256u];
    for (int kt = k_sub; kt < 32; kt += 8) {
        const uint4 wv_nxt = (kt + 8 < 32) ? wp[size_t(kt + 8) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        const int ko = kt * 16 + k4;
        const uint32_t* xp0 = sx + ko;
        acc0 = __dp4a(wv.x, xp0[0], acc0); acc0 = __dp4a(wv.y, xp0[4], acc0);
        acc0 = __dp4a(wv.z, xp0[8], acc0); acc0 = __dp4a(wv.w, xp0[12], acc0);
        const uint32_t* xp1 = sx + 512 + ko;
        acc1 = __dp4a(wv.x, xp1[0], acc1); acc1 = __dp4a(wv.y, xp1[4], acc1);
        acc1 = __dp4a(wv.z, xp1[8], acc1); acc1 = __dp4a(wv.w, xp1[12], acc1);
        if constexpr (R == 4) {
            const uint32_t* xp2 = sx + 1024 + ko;
            acc2 = __dp4a(wv.x, xp2[0], acc2); acc2 = __dp4a(wv.y, xp2[4], acc2);
            acc2 = __dp4a(wv.z, xp2[8], acc2); acc2 = __dp4a(wv.w, xp2[12], acc2);
            const uint32_t* xp3 = sx + 1536 + ko;
            acc3 = __dp4a(wv.x, xp3[0], acc3); acc3 = __dp4a(wv.y, xp3[4], acc3);
            acc3 = __dp4a(wv.z, xp3[8], acc3); acc3 = __dp4a(wv.w, xp3[12], acc3);
        }
        wv = wv_nxt;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if constexpr (R == 4) {
        acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }
    if (k4 == 0) {
        const int idx = k_sub * 8 + (lane32 >> 2);
        sr[idx] = acc0; sr[64 + idx] = acc1;
        if constexpr (R == 4) { sr[128 + idx] = acc2; sr[192 + idx] = acc3; }
    }
    __syncthreads();
    if (tid < 8) {
        const int mr = blk * 8 + tid;
        if (mr < n_expert) {
            const float ws = w_scales[mr] * router_scale;
            const uint32_t wsu = w_sums[mr];
            const size_t ldo = size_t(n_expert);
            const uint32_t d0 = sr[tid] + sr[8 + tid] + sr[16 + tid] + sr[24 + tid]
                              + sr[32 + tid] + sr[40 + tid] + sr[48 + tid] + sr[56 + tid];
            rl_out[mr] = float(static_cast<int32_t>(d0 - ((wsu + xsu0) << 7) + 2048u * 16384u)) * (ws * xsc0);
            if (1 < rows) {
                const uint32_t d1 = sr[64 + tid] + sr[72 + tid] + sr[80 + tid] + sr[88 + tid]
                                  + sr[96 + tid] + sr[104 + tid] + sr[112 + tid] + sr[120 + tid];
                rl_out[ldo + size_t(mr)] = float(static_cast<int32_t>(d1 - ((wsu + xsu1) << 7) + 2048u * 16384u)) * (ws * xsc1);
            }
            if constexpr (R == 4) {
                if (2 < rows) {
                    const uint32_t d2 = sr[128 + tid] + sr[136 + tid] + sr[144 + tid] + sr[152 + tid]
                                      + sr[160 + tid] + sr[168 + tid] + sr[176 + tid] + sr[184 + tid];
                    rl_out[ldo * 2u + size_t(mr)] = float(static_cast<int32_t>(d2 - ((wsu + xsu2) << 7) + 2048u * 16384u)) * (ws * xsc2);
                }
                if (3 < rows) {
                    const uint32_t d3 = sr[192 + tid] + sr[200 + tid] + sr[208 + tid] + sr[216 + tid]
                                      + sr[224 + tid] + sr[232 + tid] + sr[240 + tid] + sr[248 + tid];
                    rl_out[ldo * 3u + size_t(mr)] = float(static_cast<int32_t>(d3 - ((wsu + xsu3) << 7) + 2048u * 16384u)) * (ws * xsc3);
                }
            }
        }
    }
}

static bool imma_router_fast_enabled() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("HERD_MUSA_ROUTER_FAST");
        if (!v || v[0] == '\0') return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "[herd] invalid HERD_MUSA_ROUTER_FAST=%s (expected 0 or 1)\n", v);
        std::abort();
    }();
    return enabled;
}

bool imma_u8_router_and_shgate(const ImmaU8Meta& w_router, const void* w_shgate, bool shgate_bf16,
                               const float* xn, float* rl_out, float* sg_out,
                               int rows, void* x_scratch, size_t x_scratch_bytes,
                               void* stream, float router_scale, ImmaCompactX* out_cx) {
    if (!w_router.base || !w_shgate || !xn || !rl_out || !sg_out || !x_scratch || !stream) return false;
    if (rows < 1 || rows > 32 || (w_router.n_out & 31) != 0 || (w_router.n_in & 15) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(w_shgate) | reinterpret_cast<uintptr_t>(xn)) & 15u) != 0u) return false;
    const auto* wb = static_cast<const uint8_t*>(w_router.base);
    const auto* w64 = reinterpret_cast<const uint4*>(wb);
    const auto* w_scales = reinterpret_cast<const float*>(wb + w_router.scales_off);
    const auto* w_sums = reinterpret_cast<const uint32_t*>(wb + w_router.wsums_off);
    auto s = static_cast<cudaStream_t>(stream);
    if (rows >= 1 && rows <= 8 && w_router.n_in == 2048 && w_router.n_out > 0 && (w_router.n_out & 63) == 0) {
        const size_t codes_b = imma_align16(size_t(rows) * 2048u);
        const size_t sc_b = imma_align16(size_t(rows) * sizeof(float));
        const size_t su_b = imma_align16(size_t(rows) * sizeof(uint32_t));
        if (codes_b + sc_b + su_b <= x_scratch_bytes) {
            auto* sb = static_cast<uint8_t*>(x_scratch);
            auto* xu = reinterpret_cast<uint32_t*>(sb);
            auto* xsc = reinterpret_cast<float*>(sb + codes_b);
            auto* xsu = reinterpret_cast<uint32_t*>(sb + codes_b + sc_b);
            const unsigned grid_x = unsigned((w_router.n_out + 7) >> 3);
            const bool use_fast = imma_router_fast_enabled();
            if (rows == 1) {
                if (shgate_bf16) imma_u8_router_shgate_inline_r1_kernel<true><<<grid_x, 256, 0, s>>>(w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out, router_scale, w_router.n_out);
                else             imma_u8_router_shgate_inline_r1_kernel<false><<<grid_x, 256, 0, s>>>(w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out, router_scale, w_router.n_out);
            } else if (rows == 2) {
                if (use_fast) {
                    if (shgate_bf16) imma_u8_router_shgate_fast_rN_kernel<true, 2><<<grid_x, 256, 0, s>>>(w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out, router_scale, w_router.n_out, rows);
                    else             imma_u8_router_shgate_fast_rN_kernel<false, 2><<<grid_x, 256, 0, s>>>(w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out, router_scale, w_router.n_out, rows);
                } else {
                    if (shgate_bf16) imma_u8_router_shgate_inline_rN_kernel<true, 2><<<grid_x, 256, 0, s>>>(w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out, router_scale, w_router.n_out, rows);
                    else             imma_u8_router_shgate_inline_rN_kernel<false, 2><<<grid_x, 256, 0, s>>>(w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out, router_scale, w_router.n_out, rows);
                }
            } else {
                const dim3 rgrid(grid_x, unsigned((rows + 3) / 4));
                if (use_fast) {
                    if (shgate_bf16) imma_u8_router_shgate_fast_rN_kernel<true, 4><<<rgrid, 256, 0, s>>>(w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out, router_scale, w_router.n_out, rows);
                    else             imma_u8_router_shgate_fast_rN_kernel<false, 4><<<rgrid, 256, 0, s>>>(w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out, router_scale, w_router.n_out, rows);
                } else {
                    if (shgate_bf16) imma_u8_router_shgate_inline_rN_kernel<true, 4><<<rgrid, 256, 0, s>>>(w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out, router_scale, w_router.n_out, rows);
                    else             imma_u8_router_shgate_inline_rN_kernel<false, 4><<<rgrid, 256, 0, s>>>(w64, w_scales, w_sums, w_shgate, xn, xu, xsc, xsu, rl_out, sg_out, router_scale, w_router.n_out, rows);
                }
            }
            if (out_cx) { out_cx->x_u32 = xu; out_cx->x_scales = xsc; out_cx->x_sums = xsu; out_cx->n_in = 2048; out_cx->rows = rows; }
            return true;
        }
    }
    ImmaCompactX cx{};
    if (!imma_quant_compact_u8(xn, nullptr, w_router.n_in, rows, x_scratch, x_scratch_bytes, stream, &cx)) return false;
    const dim3 grid(unsigned((w_router.n_out >> 5) + 1), unsigned(rows));
    if (shgate_bf16) imma_u8_router_shgate_kernel<true><<<grid, 128, 0, s>>>(w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, w_shgate, xn, rl_out, sg_out, router_scale, w_router.n_out, w_router.n_in);
    else             imma_u8_router_shgate_kernel<false><<<grid, 128, 0, s>>>(w64, w_scales, w_sums, cx.x_u32, cx.x_scales, cx.x_sums, w_shgate, xn, rl_out, sg_out, router_scale, w_router.n_out, w_router.n_in);
    if (out_cx) *out_cx = cx;
    return true;
}
#endif
'''


# =============================================================================
# Section 6: Unit Test Cases (R1 -> R5)
# =============================================================================

class WaveX7aRouterShgateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repack_src = REPACK_HIP.read_text(encoding="utf-8")
        cls.repack_hdr = REPACK_HPP.read_text(encoding="utf-8")

    def test_r1_layer1_inplace_static_contracts(self) -> None:
        errs = audit_r1_layer1_static(self.repack_src, tag_prefix="live_r1")
        self.assertEqual(errs, [], f"R1 Layer-1 static contract failures:\n" + "\n".join(f"  {r}: {m}" for r, m in errs))

    def test_r2_layer2_fast_kernel_static_contracts(self) -> None:
        errs = audit_r2_layer2_fast_static(self.repack_src, tag_prefix="live_r2")
        self.assertEqual(errs, [], f"R2 Layer-2 static contract failures:\n" + "\n".join(f"  {r}: {m}" for r, m in errs))

    def test_r3_dispatch_fail_closed_cct_matrix(self) -> None:
        errs = audit_r3_dispatch_cct(self.repack_src, self.repack_hdr, tag="live_r3_dispatch")
        self.assertEqual(errs, [], f"R3 Host Dispatch CCT failures:\n" + "\n".join(f"  {r}: {m}" for r, m in errs))

    def test_r4_live_256t_guarded_smem_0ulp_full_grid(self) -> None:
        errs = audit_r4_live_256t_witness(self.repack_src, tag="live_r4_256t")
        self.assertEqual(errs, [], f"R4 256-Fiber Guarded-SMEM 0-ULP failures:\n" + "\n".join(f"  {r}: {m}" for r, m in errs))

    def test_r5_adversarial_mutant_self_checks(self) -> None:
        # 0. Sanity: Synthetic golden fixture MUST pass all R1..R4 checks cleanly!
        self.assertEqual(audit_r1_layer1_static(SYNTHETIC_GOLDEN_HIP, "gold_r1"), [])
        self.assertEqual(audit_r2_layer2_fast_static(SYNTHETIC_GOLDEN_HIP, "gold_r2"), [])
        self.assertEqual(audit_r3_dispatch_cct(SYNTHETIC_GOLDEN_HIP, self.repack_hdr, "gold_r3"), [])
        self.assertEqual(audit_r4_live_256t_witness(SYNTHETIC_GOLDEN_HIP, "gold_r4"), [])

        # Table of 11 single-fault adversarial mutants (each MUST trigger its exact expected guard(s)!)
        mutants = [
            (
                "M1_r4_qtr0_half_smem_and_barriers",
                lambda s: mutate_once(
                    s,
                    r"(inline_quant_fp32_2048_r4_qtr0[\s\S]*?)const float row_amax = imma_block_max_256_shfl\(am, s_wmax\);",
                    r"\1const float row_amax = imma_block_max_256_half_smem(am, nullptr, s_wmax);",
                    "M1",
                ),
                lambda s: audit_r1_layer1_static(s, "mut_m1"),
                ("R1_R4QTR_STILL_HALF_SMEM",),
            ),
            (
                "M2_r2_half0_union_alias_war_race",
                lambda s: mutate_once(
                    s,
                    r"(inline_quant_fp32_2048_r2_half0[\s\S]*?)__shared__ float s_wmax\[8\];\s*__shared__ uint32_t s_wsum\[16\];([\s\S]*?)imma_block_max_256_shfl\(am, s_wmax\);([\s\S]*?)quant_row\(x, sx, s_wsum, xsc0, xsu0, q0_hi\);\s*const int r1 = \(1 < rows\) \? 1 : 0;\s*quant_row\(x \+ size_t\(r1\) \* 2048u, sx \+ 256, s_wsum \+ 8, xsc1, xsu1, q1_hi\);",
                    r"\1__shared__ union { float wmax[8]; uint32_t wsum[8]; } rbu;\2imma_block_max_256_shfl(am, rbu.wmax);\3quant_row(x, sx, rbu.wsum, xsc0, xsu0, q0_hi);\n    const int r1 = (1 < rows) ? 1 : 0;\n    quant_row(x + size_t(r1) * 2048u, sx + 256, rbu.wsum, xsc1, xsu1, q1_hi);",
                    "M2",
                ),
                lambda s: audit_r4_live_256t_witness(s, "mut_m2"),
                ("SMEM_WAR_RACE",),
            ),
            (
                "M3_fast_rN_drop_tail_row_guard_oob",
                lambda s: mutate_once(
                    s,
                    r"if \(blk >= rows && blk < 2 \* rows\)",
                    "if (blk >= R && blk < 2 * R)",
                    "M3",
                ),
                lambda s: audit_r4_live_256t_witness(s, "mut_m3"),
                ("R4_256T_WITNESS_FAILED",),
            ),
            (
                "M4_fast_rN_drop_blky_sg_offset",
                lambda s: mutate_once(
                    s,
                    r"(imma_u8_router_shgate_fast_rN_kernel[\s\S]*?)sg_out \+= row_base;",
                    r"\1/* MUTANT M4: dropped sg_out += row_base */",
                    "M4",
                ),
                lambda s: audit_r4_live_256t_witness(s, "mut_m4"),
                ("sg_out",),
            ),
            (
                "M5_dispatch_env_not_fail_closed",
                lambda s: mutate_once(
                    s,
                    r"std::abort\(\);",
                    "return true;",
                    "M5",
                ),
                lambda s: audit_r3_dispatch_cct(s, self.repack_hdr, "mut_m5"),
                ("R3_ENV_NOT_FAIL_CLOSED",),
            ),
            (
                "M6_fast_rN_kloop_barrier_and_lmem",
                lambda s: mutate_once(
                    s,
                    r"(imma_u8_router_shgate_fast_rN_kernel[\s\S]*?for \(int kt = k_sub; kt < 32; kt \+= 8\) \{)",
                    r"\1\n        uint32_t bad_lmem[4]; (void)bad_lmem;\n        __syncthreads();",
                    "M6",
                ),
                lambda s: audit_r2_layer2_fast_static(s, "mut_m6"),
                ("R2_FAST_KLOOP_HAS_BARRIER", "R2_FAST_LOCAL_STACK_ARRAY"),
            ),
            (
                "M7_fast_rN_drop_epilogue_barrier_raw_race",
                lambda s: mutate_once(
                    s,
                    r"(if \(k4 == 0\) \{\s*const int idx = k_sub \* 8 \+ \(lane32 >> 2\);\s*sr\[idx\] = acc0;[\s\S]*?\}\s*)__syncthreads\(\);",
                    r"\1/* MUTANT M7: dropped epilogue barrier */",
                    "M7",
                ),
                lambda s: audit_r4_live_256t_witness(s, "mut_m7"),
                ("SMEM_RAW_RACE",),
            ),
            (
                "M8_r4_qtr0_exceeds_8_barriers",
                lambda s: mutate_once(
                    s,
                    r"(inline_quant_fp32_2048_r4_qtr0[\s\S]*?r_su = imma_block_sum_u_256_shfl\(lsum, s_wsum \+ \(\(ri & 1\) << 3\)\);)",
                    r"\1\n            __syncthreads();",
                    "M8",
                ),
                lambda s: audit_r4_live_256t_witness(s, "mut_m8"),
                ("R4_R4QTR_BARRIERS_EXCEEDED",),
            ),
            (
                "M9_fast_rN_small_grid_missing_fallback",
                lambda s: mutate_once(
                    s,
                    r"\} else if \(blk == 0\) \{",
                    "} else if (false && blk == 0) {",
                    "M9",
                ),
                lambda s: audit_r4_live_256t_witness(s, "mut_m9"),
                ("c13_r4_rows4_bf16_n32_smallg",),
            ),
            (
                "M10_r4_qtr0_drop_tail_rows_lt4_barrier",
                lambda s: mutate_once(
                    s,
                    r"if \(rows < 4\) __syncthreads\(\);",
                    "/* MUTANT M10: dropped rows < 4 tail RAW barrier */",
                    "M10",
                ),
                lambda s: audit_r4_live_256t_witness(s, "mut_m10"),
                ("SMEM_UNINIT_READ",),
            ),
            (
                "M11_inline_rN_drop_sx_sr_war_barrier",
                lambda s: mutate_once(
                    s,
                    r"(__syncthreads\(\);\s*if \(k4 == 0\) \{\s*const int idx = k_sub \* 8 \+ \(lane32 >> 2\);\s*sm\.sr\[idx\] = acc0;)",
                    lambda m: m.group(1).replace("__syncthreads();", "/* MUTANT M11: dropped sx->sr WAR barrier */", 1),
                    "M11",
                ),
                lambda s: audit_r4_live_256t_witness(s, "mut_m11"),
                ("SMEM_WAR_RACE",),
            ),
        ]

        for mname, mut_fn, check_fn, expected_needles in mutants:
            mutated = mut_fn(SYNTHETIC_GOLDEN_HIP)
            errs = check_fn(mutated)
            joined = " | ".join(f"{r}:{msg}" for r, msg in errs)
            for needle in expected_needles:
                self.assertTrue(
                    errs and needle in joined,
                    f"Mutant {mname} escaped! Expected {needle!r} in errors, got: {joined!r}",
                )


if __name__ == "__main__":
    unittest.main()
