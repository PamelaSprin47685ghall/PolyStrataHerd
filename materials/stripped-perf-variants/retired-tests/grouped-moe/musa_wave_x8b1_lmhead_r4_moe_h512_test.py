#!/usr/bin/env python3
"""Adversarial QA Suite (Algorithm G + Constrained Combinatorial Testing) for Wave X8-B1:
  1) LM-head R=4 (`imma_u3_g256_dense_rN_argmax_kernel` & `imma_u3_g256_dense_rN_argmax_range_kernel`)
     <=60 VGPR pointer/scalar parking + branchless R=4 loop + `u3_load_prequant_r4_tile` OOB zero-pad;
  2) `imma_u4_quant_h512_batch_kernel` (rr, n_sh overload) 128T float4 0-shfl refactor + launcher 128T sync;
  3) `imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel` `SERIAL_TILE && tile==1`
     retired `sh[256]` 4-lane reduction reuse (+0 B SMEM, reduced barriers, 0 WAR race).

Audited target (read-only):
  - features/grouped-moe/src/imma_u4_experts.hip

Ordered Requirements (N = 5, precedence preserved):
  R1_LMHEAD_R4_STATIC_AND_SMEM_BUDGET:
      - Under MUSA device view (`__MUSA_ARCH__=210`), `u3_dp12_u4_rN`, `u3_stream128_u4_rN`,
        `u3_load_prequant_r4_tile`, `imma_u3_g256_dense_rN_argmax_kernel`, and
        `imma_u3_g256_dense_rN_argmax_range_kernel` contain ZERO `__shfl*`, `__ballot*`,
        `atomic*`, divergent `__syncthreads()`, and local stack arrays (0 B LMEM).
      - Host view (`__MUSA_ARCH__` undefined) leaks ZERO raw `__musa_*` or bare `"+R"` asm.
      - Exact `g++ sizeof` + static SMEM ceilings:
          `rN_argmax_kernel`: R=2 <= 2,208 B, R=4 <= 2,304 B
          `rN_argmax_range_kernel`: R=2 <= 2,208 B, R=4 <= 2,304 B
      - `u3_load_prequant_r4_tile` explicitly pads `ri >= rem` slots with `0x80808080u`.
      - `rN_argmax_kernel` and `rN_argmax_range_kernel` park `x_u32`/`w_meta` pointers in SMEM
        and pass branchless mode (`CHECK_REM=false` / constant `R`) for R==4 main loop while
        preserving legacy test anchors (`for (int step = 0; step < 4; ++step)`,
        `u3_stream128_u4_rN`, `if (c == 1)`, WAR sync before `u3_load_prequant_r4_tile(..., step + 1, ...)`,
        and `const uint32_t* __restrict__ x_u32`).
  R2_LMHEAD_R4_256T_0ULP_PARTIAL_ROWS:
      - Live 256-fiber C++20 ucontext execution of extracted real source
        (`u4_pack4_u8` + `u3_dp12_u4_rN` + `u3_stream128_u4_rN` + `u3_load_prequant_r2_g0` +
        `u3_load_prequant_r4_tile` + `u3_quant_f32_r2_g0` + `u3_quant_f32_r4_step0` +
        `u3_swap_f32_r4_step` + `imma_u3_g256_dense_rN_argmax_kernel<{2,4}, {false,true}>` +
        `imma_u3_g256_dense_rN_argmax_range_kernel<{2,4}>`)
        with poisoned SMEM (`0xA5`), MMU `PROT_NONE` guard page behind `x_u32` and `x_f32`,
        and output tail canaries: total_rows in {1, 2, 3, 4, 5, 7, 8} x logical_n_out in {37, 64, 117, 128}
        x distributions (mixed, all-ties low-idx, NaN/-INF, all-zero/-0.0, cutoff-20, zero-scale) ->
        0-ULP bit-exact match, 100% barrier convergence, 0 OOB read/write.
  R3_QUANT_H512_128T_0SHFL_0ULP:
      - Target overload `imma_u4_quant_h512_batch_kernel(h_buf, sh_h_buf, rr, n_sh, ...)` uses
        `__launch_bounds__(128, 8)`, float4 vectorized loads, 0 `__shfl*`, 0 `atomic*`,
        0 `sh_tmp`, 0 local stack arrays, SMEM <= 544 B, and `u4_block_max_128_smem`/`u4_block_sum_128_smem`.
      - Both launchers (`imma_launch_moe_dedup_subr2_compute`, `imma_maybe_prequant_h512_r2`) launch it
        with blockDim == 128 (never stale 256!).
      - Live 128-fiber C++20 execution of extracted kernel across (rr, n_sh) including rr=0/n_sh=0 edge
        x distributions (all-zero/-0.0, subnormal 1e-30, huge 1e20, exact +-0.5 ties-to-even,
        single impulse at 0/1/2/3/255/511, h_buf/sh_h_buf boundary with MMU guard) ->
        0-ULP bit-exact match vs 256T reference, exact dynamic barriers <= 4 (vs legacy 9).
  R4_DOWN_SUBR2_EPILOGUE_REDUCED_BARRIERS_0ULP:
      - `imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel` keeps 0-shfl/0-ballot/0-atomic/0-LMEM,
        adds ZERO new `__shared__` declarations (total exact SMEM R=4 <= 1,744 B, R=8 <= 1,872 B),
        and reuses retired `sh[256]` for 4-lane reduction strictly in `SERIAL_TILE && tile == 1` with a
        preceding convergent WAR `__syncthreads()`.
      - Live 256-fiber C++20 execution with Epoch-Tracked Guarded `sh[256]` (deterministic WAR/RAW/WAW detector!)
        across R={4, 8} x HAS_SHARED={true, false} x SERIAL_TILE={true, false} x PREQUANT_H={true, false}
        x cnt={1, 2, 3, 4} x is_sh={false, true} (including odd n=3 shared tail cnt=1):
        0-ULP bit-exact match, 0 WAR/RAW races, and strict dynamic barrier reduction
        (PREQUANT_H=true, SERIAL_TILE=true: routed cnt=1 <= 9 vs legacy 10; cnt=2 <= 14 vs legacy 16;
        cnt=3 <= 21 vs legacy 24; shared cnt=2 <= 13 vs legacy 15; shared cnt=1 <= 8 vs legacy 9;
        R=8 no-shared cnt=4 <= 26 vs legacy 30).
  R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS:
      - 16 single-fault scalpel mutants (covering every failure mode across R1..R4, including tile==1
        legacy barrier regression, dropped inter-chunk WAR barrier, INLINE_F32 rw.s_wmax clobber,
        and quant_h512 extra barrier) -> 100% killed by expected rule IDs.

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x8b1_lmhead_r4_moe_h512_test.py -v
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
U4_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
BUILD_CACHE = Path(tempfile.gettempdir()) / "herd_qa_wave_x8b1_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)

ORDERED_REQS: Tuple[str, ...] = (
    "R1_LMHEAD_R4_STATIC_AND_SMEM_BUDGET",
    "R2_LMHEAD_R4_256T_0ULP_PARTIAL_ROWS",
    "R3_QUANT_H512_128T_0SHFL_0ULP",
    "R4_DOWN_SUBR2_EPILOGUE_REDUCED_BARRIERS_0ULP",
    "R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS",
)

MUSA_DEV_MACROS: Dict[str, int] = {"__MUSA_BUILD__": 1, "__MUSACC__": 1, "__MUSA_ARCH__": 210}
MUSA_HOST_MACROS: Dict[str, int] = {"__MUSA_BUILD__": 1, "__MUSACC__": 1}

SHFL_RE = re.compile(r"\b__shfl(?:_sync|_up_sync|_down_sync|_xor_sync|_up|_down|_xor)?\s*\(")
BALLOT_RE = re.compile(r"\b__(?:ballot|all|any)(?:_sync)?\s*\(")
ATOMIC_RE = re.compile(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(")
MUSA_INTRINSIC_RE = re.compile(r"\b__musa_[A-Za-z0-9_]+\b")
PLUS_R_ASM_RE = re.compile(r'asm\s+volatile\s*\([^;]*["\']\+R["\']')

_DIVERGENT_COND_RE = re.compile(
    r"\b(?:tid|threadIdx\.x|lane|k4|kt|writer|row_half|warp|ri|rr|my_step|my_c)\b"
)


@dataclass(frozen=True)
class Violation:
    rule: str
    detail: str


# =============================================================================
# Section 1: Comment Stripping, Preprocessor Slicing, AST & SMEM Helpers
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


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> Optional[bool]:
    s = expr.strip()
    def repl_def(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in macros else "0"
    s = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)", repl_def, s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    def repl_id(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not", "True", "False"):
            return tok
        return str(macros.get(tok, 0))
    s = re.sub(r"\b[A-Za-z_]\w*\b", repl_id, s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return None


def preprocess_view(src: str, macros: Dict[str, int]) -> str:
    """Evaluate #if/#ifdef/#ifndef/#elif/#else/#endif under `macros`."""
    lines = src.splitlines(keepends=True)
    out: List[str] = []
    # stack entries: [parent_active, branch_taken, current_active]
    stack: List[List[bool]] = []
    for ln in lines:
        s = ln.lstrip()
        if s.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent = stack[-1][2] if stack else True
                if kw == "ifdef":
                    tok = rest.split()[0] if rest.split() else ""
                    cond = tok in macros
                    act = parent and cond
                    stack.append([parent, cond, act])
                    out.append("\n")
                    continue
                if kw == "ifndef":
                    tok = rest.split()[0] if rest.split() else ""
                    cond = tok not in macros
                    act = parent and cond
                    stack.append([parent, cond, act])
                    out.append("\n")
                    continue
                if kw == "if":
                    ev = _eval_pp_expr(rest, macros)
                    cond = True if ev is None else ev
                    act = parent and cond
                    stack.append([parent, cond, act])
                    out.append("\n")
                    continue
                if kw == "elif" and stack:
                    par, taken, _ = stack[-1]
                    if taken:
                        stack[-1][2] = False
                    else:
                        ev = _eval_pp_expr(rest, macros)
                        cond = True if ev is None else ev
                        stack[-1][1] = cond
                        stack[-1][2] = par and cond
                    out.append("\n")
                    continue
                if kw == "else" and stack:
                    par, taken, _ = stack[-1]
                    stack[-1][2] = par and (not taken)
                    stack[-1][1] = True
                    out.append("\n")
                    continue
                if kw == "endif" and stack:
                    stack.pop()
                    out.append("\n")
                    continue
        if not stack or stack[-1][2]:
            out.append(ln)
        else:
            out.append("\n")
    return "".join(out)


def find_matching(text: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i, n = open_idx, len(text)
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            nl = text.find("\n", i + 2)
            i = n if nl < 0 else nl + 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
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


def extract_all_definitions(src: str, name: str) -> List[Tuple[str, str, str]]:
    """Return list of (full_def, params, body) for all definitions of `name`."""
    results: List[Tuple[str, str, str]] = []
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        # Ensure this is a function definition, not a call: check preceding token & trailing '{'
        open_p = m.end() - 1
        close_p = find_matching(src, open_p, "(", ")")
        if close_p < 0:
            continue
        j = close_p + 1
        while j < len(src) and src[j] in " \t\r\n":
            j += 1
        # Allow noexcept / const qualifiers before '{'
        q_m = re.match(r"(?:(?:const|noexcept)\s*)*\{", src[j:])
        if not q_m:
            continue
        open_b = j + q_m.end() - 1
        close_b = find_matching(src, open_b, "{", "}")
        if close_b < 0:
            continue
        # Walk backward to capture template<...> / __global__ / __device__ / return type
        line_start = src.rfind("\n", 0, m.start()) + 1
        hdr_start = line_start
        # Pull up to 4 preceding lines belonging to template/attributes/return type
        for _ in range(4):
            prev_nl = src.rfind("\n", 0, max(0, hdr_start - 1))
            prev_line = src[prev_nl + 1 : hdr_start].strip()
            if not prev_line:
                break
            if re.match(r"^(?:template\s*<|__global__|__device__|__host__|__forceinline__|static\b|inline\b|void\b|bool\b|int\b|float\b|uint\d+_t\b|unsigned\b)", prev_line):
                hdr_start = prev_nl + 1
            else:
                break
        # Reject call-like lambda or control flow
        prefix_chunk = src[hdr_start : m.start()]
        if re.search(r"[;=]\s*$", prefix_chunk.rstrip()):
            continue
        full_def = src[hdr_start : close_b + 1]
        params = src[open_p + 1 : close_p]
        body = src[open_b + 1 : close_b]
        results.append((full_def, params, body))
    return results


def extract_definition(src: str, name: str, param_substr: Optional[str] = None) -> Optional[Tuple[str, str, str]]:
    defs = extract_all_definitions(src, name)
    if param_substr is not None:
        defs = [d for d in defs if param_substr in d[1]]
    return defs[0] if defs else None


def find_divergent_barriers(body: str) -> List[str]:
    issues: List[str] = []
    stack: List[Tuple[bool, str]] = []
    i, n = 0, len(body)
    while i < n:
        if body.startswith("__syncthreads", i) and re.match(r"__syncthreads\s*\(\s*\)", body[i:]):
            div_frames = [lbl for is_div, lbl in stack if is_div]
            if div_frames:
                issues.append(f"__syncthreads() inside thread-divergent branch `{div_frames[-1]}`")
            i += len("__syncthreads")
            continue
        m_if = re.match(r"\bif\s*(?:constexpr\s*)?\(", body[i:])
        if m_if:
            cond_start = i + m_if.end() - 1
            cond_end = find_matching(body, cond_start, "(", ")")
            if cond_end > cond_start:
                cond = body[cond_start + 1 : cond_end]
                j = cond_end + 1
                while j < n and body[j] in " \t\r\n":
                    j += 1
                is_constexpr = "constexpr" in body[i : cond_start]
                is_div = (not is_constexpr) and bool(_DIVERGENT_COND_RE.search(cond))
                if j < n and body[j] == "{":
                    stack.append((is_div, f"if ({cond.strip()[:60]})"))
                    i = j + 1
                    continue
                semi = body.find(";", j)
                if semi > j and is_div and "__syncthreads" in body[j:semi]:
                    issues.append(f"__syncthreads() in single-stmt divergent `if ({cond.strip()[:60]})`")
                i = cond_end + 1
                continue
        if body[i] == "{":
            stack.append((False, "{"))
        elif body[i] == "}" and stack:
            stack.pop()
        i += 1
    return issues


def find_local_stack_arrays(body: str) -> List[str]:
    cleaned = body
    while True:
        m = re.search(r"\b__shared__\s+", cleaned)
        if not m:
            break
        start = m.end()
        mc = re.match(r"(?:alignas\s*\([^)]*\)\s*)?(?:struct|union)\b[^{]*\{", cleaned[start:])
        if mc:
            close_b = find_matching(cleaned, start + mc.end() - 1, "{", "}")
            semi = cleaned.find(";", close_b) if close_b >= 0 else -1
            end = (semi + 1) if semi >= 0 else len(cleaned)
        else:
            semi = cleaned.find(";", start)
            end = (semi + 1) if semi >= 0 else len(cleaned)
        cleaned = cleaned[: m.start()] + cleaned[end:]
    # Strip alignas(...) __shared__ where alignas precedes __shared__
    cleaned = re.sub(r"\balignas\s*\([^)]*\)\s*", "", cleaned)
    return re.findall(
        r"\b(?:float|double|int|unsigned|int32_t|uint32_t|int16_t|uint16_t|int8_t|uint8_t|int64_t|uint64_t|size_t)\s+\w+\s*\[[^\]]+\]\s*[;=]",
        cleaned,
    )


def extract_shared_decls(body: str) -> List[Tuple[str, str, int, int]]:
    """Extract all `__shared__` declarations from `body`.

    Returns list of (decl_without_shared_kw, var_name, span_start, span_end).
    """
    decls: List[Tuple[str, str, int, int]] = []
    pos = 0
    while True:
        m = re.search(r"(?:alignas\s*\([^)]*\)\s*)?\b__shared__\s+", body[pos:])
        if not m:
            break
        span_start = pos + m.start()
        after_sh = pos + m.end()
        align_prefix = ""
        m_al = re.match(r"(alignas\s*\([^)]*\)\s*)", body[span_start:])
        if m_al:
            align_prefix = m_al.group(1)
        m_comp = re.match(r"(?:alignas\s*\([^)]*\)\s*)?(struct|union)\b(?:\s+\w+)?\s*\{", body[after_sh:])
        if m_comp:
            open_b = after_sh + m_comp.end() - 1
            close_b = find_matching(body, open_b, "{", "}")
            if close_b < 0:
                break
            semi = body.find(";", close_b)
            if semi < 0:
                break
            tail = body[close_b + 1 : semi].strip()
            var_m = re.match(r"([A-Za-z_]\w*)", tail)
            var_name = var_m.group(1) if var_m else f"_anon_{len(decls)}"
            decl_text = align_prefix + body[after_sh : semi + 1]
            decls.append((decl_text, var_name, span_start, semi + 1))
            pos = semi + 1
        else:
            semi = body.find(";", after_sh)
            if semi < 0:
                break
            raw = body[after_sh : semi].strip()
            # e.g. `uint32_t sxs[R * 8]` or `U4Red128Smem s_red`
            no_dims = re.sub(r"\[[^\]]*\]", "", raw).strip()
            var_name = no_dims.split()[-1].lstrip("*&")
            decl_text = align_prefix + raw + ";"
            decls.append((decl_text, var_name, span_start, semi + 1))
            pos = semi + 1
    return decls


def measure_smem_bytes_gpp(body: str, constexpr_defs: str, tag: str) -> int:
    """Measure exact sum of sizeof() of all `__shared__` declarations via `g++ -std=c++20`."""
    decls = extract_shared_decls(body)
    if not decls:
        return 0
    lines = [
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <cstdio>",
        "union U4Red128Smem { float f[128]; uint32_t u[128]; uint16_t u16[256]; };",
        "union U4Red256Smem { float f[256]; uint32_t u[256]; };",
        constexpr_defs,
        "int main() {",
        "    size_t total = 0;",
    ]
    for idx, (dtext, vname, _, _) in enumerate(decls):
        # Put each decl in its own scope to avoid name clashes and compute exact sizeof
        lines.append(f"    {{ {dtext} total += sizeof({vname}); }}")
    lines.append('    std::printf("%zu\\n", total);')
    lines.append("    return 0;")
    lines.append("}")
    code = "\n".join(lines) + "\n"
    h = hashlib.sha256(code.encode()).hexdigest()[:16]
    src_p = BUILD_CACHE / f"smem_{tag}_{h}.cpp"
    bin_p = BUILD_CACHE / f"smem_{tag}_{h}.bin"
    if not bin_p.exists():
        src_p.write_text(code)
        cp = subprocess.run(["g++", "-O2", "-std=c++20", str(src_p), "-o", str(bin_p)], capture_output=True, text=True)
        if cp.returncode != 0:
            raise AssertionError(f"SMEM sizeof probe failed for {tag}:\n{cp.stderr}\n--- CODE ---\n{code}")
    rp = subprocess.run([str(bin_p)], capture_output=True, text=True, check=True)
    return int(rp.stdout.strip())


def compile_and_run_cpp(code: str, tag: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    h = hashlib.sha256(code.encode()).hexdigest()[:16]
    src_p = BUILD_CACHE / f"sim_{tag}_{h}.cpp"
    bin_p = BUILD_CACHE / f"sim_{tag}_{h}.bin"
    if not bin_p.exists():
        src_p.write_text(code)
        cp = subprocess.run(
            ["g++", "-O2", "-std=c++20", "-Wall", "-Wno-unused-function", "-Wno-unused-variable",
             "-Wno-unused-but-set-variable", "-Wno-sign-compare", str(src_p), "-o", str(bin_p)],
            capture_output=True,
            text=True,
        )
        if cp.returncode != 0:
            raise AssertionError(f"g++ build failed for {tag}:\n{cp.stderr}")
    return subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=timeout)


def rewrite_kernel_for_fiber_sim(
    full_def: str, ctx_struct_name: str, guarded_names: Sequence[str] = ()
) -> Tuple[str, str]:
    """Lift all `__shared__` decls in `full_def` into a `ctx` struct and add `ctx_struct_name* __smem_ctx` param.

    For any variable in `guarded_names`, wraps `<T> <name>[N];` with `GuardedSmemArray<T, (N)> <name>;`.
    """
    # Find function parameter list and body brace
    m_fn = re.search(r"\b(?:imma_|u3_|u4_)[A-Za-z0-9_]*\s*\(", full_def)
    if not m_fn:
        raise AssertionError("Cannot locate function header in extracted definition")
    open_p = m_fn.end() - 1
    close_p = find_matching(full_def, open_p, "(", ")")
    open_b = full_def.find("{", close_p)
    close_b = find_matching(full_def, open_b, "{", "}")
    header_pre = full_def[:close_p]
    params = full_def[open_p + 1 : close_p]
    body = full_def[open_b + 1 : close_b]

    decls = extract_shared_decls(body)
    # Capture constexpr local constants that appear in array bounds (e.g. kRowStride, kSubR, kMaxSlots)
    c_lines = re.findall(r"\bconstexpr\s+int\s+[A-Za-z_]\w*\s*=[^;]+;", body)

    guarded_set = set(guarded_names)
    struct_fields: List[str] = []
    # Replace spans from back to front
    new_body = body
    for dtext, vname, s0, s1 in reversed(decls):
        field_decl = dtext
        if vname in guarded_set:
            m_arr = re.match(r"(uint32_t|float|int32_t)\s+" + re.escape(vname) + r"\s*\[([^\]]+)\]\s*;", dtext.strip())
            if m_arr:
                field_decl = f"GuardedSmemArray<{m_arr.group(1)}, ({m_arr.group(2)})> {vname};"
        struct_fields.insert(0, "    " + field_decl)
        new_body = new_body[:s0] + f"auto& {vname} = __smem_ctx->{vname};" + new_body[s1:]

    # Build template-parameterized context struct if function is templated
    tmpl_m = re.match(r"\s*(template\s*<[^>]+>)", full_def)
    tmpl_hdr = tmpl_m.group(1) + "\n" if tmpl_m else ""
    # Strip default template arguments in ctx struct declaration
    tmpl_hdr_no_def = re.sub(r"\s*=\s*[^,>]+", "", tmpl_hdr)
    t_args_str = ""
    if tmpl_m:
        raw_t = tmpl_m.group(1)
        inner = raw_t[raw_t.find("<") + 1 : raw_t.rfind(">")]
        names = [p.split("=")[0].strip().split()[-1] for p in inner.split(",")]
        t_args_str = "<" + ", ".join(names) + ">"

    ctx_def = (
        f"{tmpl_hdr_no_def}struct {ctx_struct_name} {{\n"
        + "".join(f"    static {cl}\n" for cl in c_lines)
        + "\n".join(struct_fields)
        + "\n};\n"
    )
    # Strip default argument initializers on existing parameters so appending __smem_ctx is valid C++
    params_no_def = re.sub(r"\s*=\s*[^,)]+", "", params)
    sep = ", " if params_no_def.strip() else ""
    rewritten_fn = (
        full_def[: open_p + 1]
        + params_no_def
        + f"{sep}{ctx_struct_name}{t_args_str}* __smem_ctx"
        + full_def[close_p : open_b + 1]
        + new_body
        + "}"
    )
    return ctx_def, rewritten_fn


# =============================================================================
# Section 2: Static Contract Audits (R1, R3-static, R4-static)
# =============================================================================

def audit_r1_lmhead_r4(raw_src: str, tag: str = "live") -> List[Violation]:
    errs: List[Violation] = []
    dev_src = strip_comments(preprocess_view(raw_src, MUSA_DEV_MACROS))
    host_src = strip_comments(preprocess_view(raw_src, MUSA_HOST_MACROS))

    target_fns = (
        "u3_dp12_u4_rN",
        "u3_stream128_u4_rN",
        "u3_load_prequant_r4_tile",
        "u3_quant_f32_r4_step0",
        "u3_swap_f32_r4_step",
        "imma_u3_g256_dense_rN_argmax_kernel",
        "imma_u3_g256_dense_rN_argmax_range_kernel",
    )
    dev_defs: Dict[str, Tuple[str, str, str]] = {}
    for fn in target_fns:
        d = extract_definition(dev_src, fn)
        if d is None:
            errs.append(Violation("R1_FN_MISSING", f"`{fn}` missing in MUSA device view"))
        else:
            dev_defs[fn] = d
            full_d, _, body = d
            if SHFL_RE.search(body):
                errs.append(Violation("R1_SHFL_FORBIDDEN", f"`{fn}` contains forbidden __shfl*"))
            if BALLOT_RE.search(body):
                errs.append(Violation("R1_BALLOT_FORBIDDEN", f"`{fn}` contains forbidden __ballot/__all/__any"))
            if ATOMIC_RE.search(body):
                errs.append(Violation("R1_ATOMIC_FORBIDDEN", f"`{fn}` contains forbidden atomic*()"))
            loc_arr = find_local_stack_arrays(body)
            if loc_arr:
                errs.append(Violation("R1_LOCAL_STACK_ARRAY", f"`{fn}` local stack arrays risk LMEM: {loc_arr}"))
            div_b = find_divergent_barriers(body)
            for issue in div_b:
                errs.append(Violation("R1_DIVERGENT_BARRIER", f"`{fn}`: {issue}"))

        hd = extract_definition(host_src, fn)
        if hd is not None:
            if MUSA_INTRINSIC_RE.search(hd[2]):
                errs.append(Violation("R1_HOST_MUSA_LEAK", f"`{fn}` leaks raw __musa_* in host view"))
            if fn in ("imma_u3_g256_dense_rN_argmax_kernel", "imma_u3_g256_dense_rN_argmax_range_kernel"):
                if PLUS_R_ASM_RE.search(hd[2]):
                    errs.append(Violation("R1_HOST_PLUS_R_ASM_LEAK", f"`{fn}` leaks unguarded `\"+R\"` asm in host view"))

    # 1.2 `u3_load_prequant_r4_tile` must zero-pad (`0x80808080u`) `ri >= rem` slots so branchless R=4 never reads garbage SMEM
    if "u3_load_prequant_r4_tile" in dev_defs:
        tb = dev_defs["u3_load_prequant_r4_tile"][2]
        has_pad0 = bool(re.search(r"sx\s*\[\s*dst\s*\]\s*=\s*0x80808080u?\s*;", tb))
        has_pad1 = bool(re.search(r"sx\s*\[\s*dst\s*\+\s*1\s*\]\s*=\s*0x80808080u?\s*;", tb))
        if not (has_pad0 and has_pad1):
            errs.append(
                Violation(
                    "R1_R4_TILE_MISSING_ZERO_PAD",
                    "`u3_load_prequant_r4_tile` must explicitly pad both `sx[dst]` and `sx[dst + 1]` with `0x80808080u` for `ri >= rem`",
                )
            )
    if "u3_quant_f32_r4_step0" in dev_defs:
        qb = dev_defs["u3_quant_f32_r4_step0"][2]
        if "0x80808080" not in qb or not re.search(r"sxs\s*\[\s*tid\s*\]\s*=\s*0u", qb):
            errs.append(
                Violation(
                    "R1_R4_INLINE_MISSING_ZERO_PAD",
                    "`u3_quant_f32_r4_step0` must zero-pad inactive rows (`0x80808080u`) and zero `sxs` for branchless R==4",
                )
            )

    # 1.3 `u3_dp12_u4_rN` & `u3_stream128_u4_rN` must support branchless mode (CHECK_REM=false or equivalent)
    if "u3_dp12_u4_rN" in dev_defs and "u3_stream128_u4_rN" in dev_defs:
        dp_full, _, dp_body = dev_defs["u3_dp12_u4_rN"]
        st_full, _, _ = dev_defs["u3_stream128_u4_rN"]
        has_check_rem = ("CHECK_REM" in dp_full and "CHECK_REM" in st_full) or (
            not re.search(r"if\s*\(\s*[123]\s*<\s*rem\s*\)", dp_body)
        )
        if not has_check_rem:
            errs.append(
                Violation(
                    "R1_MISSING_BRANCHLESS_DP12",
                    "`u3_dp12_u4_rN` / `u3_stream128_u4_rN` must support branchless R=4 mode (`bool CHECK_REM = true`)",
                )
            )

    # 1.4 Exact `g++ sizeof` SMEM budgets & pointer parking & legacy anchors on both R=4 argmax kernels
    smem_limits = (
        ("imma_u3_g256_dense_rN_argmax_kernel", 2, 2208),
        ("imma_u3_g256_dense_rN_argmax_kernel", 4, 2304),
        ("imma_u3_g256_dense_rN_argmax_range_kernel", 2, 2208),
        ("imma_u3_g256_dense_rN_argmax_range_kernel", 4, 2304),
    )
    for kname, r_val, max_b in smem_limits:
        if kname not in dev_defs:
            continue
        kb = dev_defs[kname][2]
        cdefs = f"constexpr int R = {r_val}; constexpr int kRowStride = (R == 2) ? 260 : 132;"
        try:
            sm_b = measure_smem_bytes_gpp(kb, cdefs, f"{tag}_{kname}_r{r_val}")
        except AssertionError as exc:
            errs.append(Violation("R1_SMEM_PROBE_FAILED", str(exc)))
            sm_b = 0
        if sm_b > max_b:
            errs.append(Violation("R1_SMEM_OVER_BUDGET", f"`{kname}` (R={r_val}) SMEM = {sm_b} B > {max_b} B limit"))

    for kname in ("imma_u3_g256_dense_rN_argmax_kernel", "imma_u3_g256_dense_rN_argmax_range_kernel"):
        if kname not in dev_defs:
            continue
        full_d, params, kb = dev_defs[kname]
        # Legacy test anchors (n3 / m2_o20 / x2_lmhead)
        if not re.search(r"const\s+uint32_t\s*\*\s*__restrict__\s+x_u32\b", params):
            errs.append(Violation("R1_BROKEN_XU32_SIGNATURE", f"`{kname}` broke `const uint32_t* __restrict__ x_u32` anchor"))
        m_step = re.search(r"for\s*\(\s*int\s+step\s*=\s*0\s*;\s*step\s*<\s*4\s*;\s*\+\+step\s*\)", kb)
        if not m_step:
            errs.append(Violation("R1_MISSING_STEP_LOOP_ANCHOR", f"`{kname}` missing `for (int step = 0; step < 4; ++step)` anchor"))
            continue
        loop_open = kb.find("{", m_step.end())
        loop_close = find_matching(kb, loop_open, "{", "}") if loop_open >= 0 else -1
        loop_body = kb[loop_open + 1 : loop_close] if loop_close > loop_open else ""
        if "u3_stream128_u4_rN" not in loop_body:
            errs.append(Violation("R1_MISSING_STREAM128_ANCHOR", f"`{kname}` loop missing `u3_stream128_u4_rN` anchor"))
        if not re.search(r"if\s*\(\s*c\s*==\s*1\s*\)", loop_body):
            errs.append(Violation("R1_MISSING_C_EQ_1_ANCHOR", f"`{kname}` loop missing `if (c == 1)` anchor"))
        m_tile = re.search(r"u3_load_prequant_r4_tile\s*\([^;]*step\s*\+\s*1", loop_body)
        if not m_tile or "__syncthreads()" not in loop_body[max(0, m_tile.start() - 120) : m_tile.start()]:
            errs.append(Violation("R1_MISSING_TILE_WAR_SYNC", f"`{kname}` missing __syncthreads() within 120 chars before `u3_load_prequant_r4_tile(..., step + 1, ...)`"))

        # Pointer parking: must park x_u32 & w_meta in __shared__ and reload from SMEM inside step loop
        sh_decls = extract_shared_decls(kb)
        ptr_sh_names = [
            vn for dt, vn, _, _ in sh_decls
            if re.search(r"\b(?:uint64_t|uintptr_t|uint32_t\s*\*|uint2\s*\*|void\s*\*)\b", dt)
        ]
        if not ptr_sh_names:
            errs.append(
                Violation(
                    "R1_MISSING_SMEM_PTR_PARKING",
                    f"`{kname}` missing `__shared__` pointer parking (`uint64_t s_ptrs[2]` or pointer array) for `x_u32`/`w_meta`",
                )
            )
        else:
            reloads_in_loop = any(re.search(rf"\b{re.escape(pn)}\b", loop_body) for pn in ptr_sh_names)
            if not reloads_in_loop:
                errs.append(
                    Violation(
                        "R1_PTR_PARK_UNUSED_IN_LOOP",
                        f"`{kname}` declares {ptr_sh_names} but never reloads parked `x_u32`/`w_meta` inside step loop",
                    )
                )
            # Check raw parameter w_meta is not indexed directly inside loop_body
            if re.search(r"\bw_meta\s*\[", loop_body):
                errs.append(
                    Violation(
                        "R1_RAW_WMETA_LIVE_IN_LOOP",
                        f"`{kname}` still indexes raw `w_meta[...]` directly in step loop instead of parked SMEM pointer",
                    )
                )
            if m_tile and re.search(r"u3_load_prequant_r4_tile\s*\(\s*x_u32\s*,", m_tile.group(0)):
                errs.append(
                    Violation(
                        "R1_RAW_XU32_LIVE_IN_LOOP",
                        f"`{kname}` still passes raw `x_u32` into `u3_load_prequant_r4_tile(..., step+1, ...)` instead of parked SMEM pointer",
                    )
                )

        # Branchless R==4 call site check: u3_stream128_u4_rN in loop must pass 3rd template arg or branchless rem
        m_st_call = re.search(r"u3_stream128_u4_rN\s*<([^>]+)>\s*\(", loop_body)
        if not m_st_call or len(m_st_call.group(1).split(",")) < 3:
            errs.append(
                Violation(
                    "R1_LOOP_NOT_BRANCHLESS_R4",
                    f"`{kname}` `u3_stream128_u4_rN` call must supply 3rd template arg for branchless R==4 execution",
                )
            )

        # Ensure rem is parked in SMEM and reloaded for epilogue
        post_loop = kb[loop_close + 1 :] if loop_close > 0 else ""
        if not re.search(r"\b(?:s_ep|e_rem)\b", post_loop):
            errs.append(Violation("R1_EPILOGUE_REM_NOT_PARKED", f"`{kname}` must park and reload `rem` for epilogue"))

    return errs


def audit_r3_quant_h512_static(raw_src: str) -> List[Violation]:
    errs: List[Violation] = []
    dev_src = strip_comments(preprocess_view(raw_src, MUSA_DEV_MACROS))
    host_src = strip_comments(preprocess_view(raw_src, MUSA_HOST_MACROS))

    d = extract_definition(dev_src, "imma_u4_quant_h512_batch_kernel", param_substr="int rr")
    if d is None:
        return [Violation("R3_QUANT_KERNEL_MISSING", "Target overload `imma_u4_quant_h512_batch_kernel(..., int rr, int n_sh, ...)` missing")]
    full_d, _, body = d

    if not re.search(r"__launch_bounds__\s*\(\s*128\s*,\s*8\s*\)", full_d):
        errs.append(Violation("R3_LAUNCH_BOUNDS_NOT_128_8", "`imma_u4_quant_h512_batch_kernel` (rr, n_sh) must use `__launch_bounds__(128, 8)`"))
    if SHFL_RE.search(body):
        errs.append(Violation("R3_SHFL_FORBIDDEN", "`imma_u4_quant_h512_batch_kernel` contains forbidden __shfl*"))
    if BALLOT_RE.search(body):
        errs.append(Violation("R3_BALLOT_FORBIDDEN", "`imma_u4_quant_h512_batch_kernel` contains forbidden __ballot*"))
    if ATOMIC_RE.search(body):
        errs.append(Violation("R3_ATOMIC_FORBIDDEN", "`imma_u4_quant_h512_batch_kernel` contains forbidden atomic*()"))
    if re.search(r"\bsh_tmp\b", body):
        errs.append(Violation("R3_SH_TMP_NOT_REMOVED", "`imma_u4_quant_h512_batch_kernel` still allocates legacy `sh_tmp[128]`"))
    loc_arr = find_local_stack_arrays(body)
    if loc_arr:
        errs.append(Violation("R3_LOCAL_STACK_ARRAY", f"`imma_u4_quant_h512_batch_kernel` local stack array: {loc_arr}"))
    for issue in find_divergent_barriers(body):
        errs.append(Violation("R3_DIVERGENT_BARRIER", issue))
    if "float4" not in body:
        errs.append(Violation("R3_NOT_FLOAT4_VECTORIZED", "`imma_u4_quant_h512_batch_kernel` must use 128-bit `float4` loads"))
    if "u4_block_max_128_smem" not in body or "u4_block_sum_128_smem" not in body:
        errs.append(
            Violation(
                "R3_MISSING_128T_SMEM_REDUCERS",
                "`imma_u4_quant_h512_batch_kernel` must use 0-shfl `u4_block_max_128_smem` and `u4_block_sum_128_smem`",
            )
        )
    if "u4_quant_h512_256t_smem128" in body:
        errs.append(Violation("R3_STILL_CALLS_256T_HELPER", "`imma_u4_quant_h512_batch_kernel` still calls legacy 256T `u4_quant_h512_256t_smem128`"))
    try:
        q_sm_b = measure_smem_bytes_gpp(body, "", "r3_quant_h512")
        if q_sm_b > 544:
            errs.append(Violation("R3_SMEM_OVER_BUDGET", f"`imma_u4_quant_h512_batch_kernel` SMEM = {q_sm_b} B > 544 B"))
    except AssertionError as exc:
        errs.append(Violation("R3_SMEM_PROBE_FAILED", str(exc)))

    # Host launchers MUST pass blockDim == 128 (never stale 256!)
    for lname in ("imma_launch_moe_dedup_subr2_compute", "imma_maybe_prequant_h512_r2"):
        ld = extract_definition(dev_src, lname)
        if ld is None:
            errs.append(Violation("R3_LAUNCHER_MISSING", f"Host launcher `{lname}` missing"))
            continue
        launches = list(re.finditer(r"imma_u4_quant_h512_batch_kernel\s*<<<\s*([^>]+?)\s*>>>", ld[2]))
        if not launches:
            errs.append(Violation("R3_LAUNCHER_CALL_MISSING", f"`{lname}` missing `imma_u4_quant_h512_batch_kernel<<<...>>>` launch"))
            continue
        for lm in launches:
            cfg_args = [a.strip() for a in lm.group(1).split(",")]
            if len(cfg_args) < 2 or not re.fullmatch(r"128u?", cfg_args[1]):
                errs.append(
                    Violation(
                        "R3_LAUNCHER_BLOCKDIM_MISMATCH",
                        f"`{lname}` launches `imma_u4_quant_h512_batch_kernel` with blockDim=`{cfg_args[1] if len(cfg_args) >= 2 else '?'}`, expected `128`!",
                    )
                )

    hd = extract_definition(host_src, "imma_u4_quant_h512_batch_kernel", param_substr="int rr")
    if hd is not None and MUSA_INTRINSIC_RE.search(hd[2]):
        errs.append(Violation("R3_HOST_MUSA_LEAK", "`imma_u4_quant_h512_batch_kernel` leaks raw `__musa_*` in host view"))
    return errs


def audit_r4_down_subr2_static(raw_src: str, tag: str = "live") -> List[Violation]:
    errs: List[Violation] = []
    dev_src = strip_comments(preprocess_view(raw_src, MUSA_DEV_MACROS))
    kname = "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel"
    d = extract_definition(dev_src, kname)
    if d is None:
        return [Violation("R4_DOWN_SUBR2_MISSING", f"`{kname}` missing in MUSA device view")]
    full_d, _, body = d

    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", full_d):
        errs.append(Violation("R4_LAUNCH_BOUNDS_MISSING", f"`{kname}` must keep `__launch_bounds__(256, 4)`"))
    if SHFL_RE.search(body):
        errs.append(Violation("R4_SHFL_FORBIDDEN", f"`{kname}` contains forbidden __shfl*"))
    if BALLOT_RE.search(body):
        errs.append(Violation("R4_BALLOT_FORBIDDEN", f"`{kname}` contains forbidden __ballot*"))
    if ATOMIC_RE.search(body):
        errs.append(Violation("R4_ATOMIC_FORBIDDEN", f"`{kname}` contains forbidden atomic*()"))
    loc_arr = find_local_stack_arrays(body)
    if loc_arr:
        errs.append(Violation("R4_LOCAL_STACK_ARRAY", f"`{kname}` local stack array: {loc_arr}"))
    for issue in find_divergent_barriers(body):
        errs.append(Violation("R4_DIVERGENT_BARRIER", issue))

    # Strict m10o R4 SMEM budget: R=4 <= 1,232 B, R=8 <= 1,360 B (measuring total static SMEM)
    # Note: s_ti_u (128/256) + sh (1024) + s_wmax (32) + s_wsum (32) + s_hsc (8) + s_hsu (8) + s_red (512)
    # m10o counts base-type arrays (s_ti_u + sh + s_wmax + s_wsum + s_hsc + s_hsu = 1,232 / 1,360 B, excluding U4Red128Smem 512 B)
    # Verify BOTH: (a) total exact g++ sizeof <= 1,744 (R=4) / 1,872 (R=8), and (b) NO new __shared__ decls beyond the 7 canonical ones!
    sh_decls = extract_shared_decls(body)
    sh_names = {vn for _, vn, _, _ in sh_decls}
    allowed_names = {"s_ti_u", "sh", "s_wmax", "s_wsum", "s_hsc", "s_hsu", "s_red"}
    extra_sh = sh_names - allowed_names
    if extra_sh:
        errs.append(Violation("R4_EXTRA_SHARED_DECL", f"`{kname}` adds forbidden extra __shared__ decl(s): {sorted(extra_sh)}"))
    for r_val, max_total in ((4, 1744), (8, 1872)):
        cdefs = f"constexpr int R = {r_val}; constexpr int kSubR = 2; constexpr int kMaxSlots = R * 8;"
        try:
            sm_b = measure_smem_bytes_gpp(body, cdefs, f"{tag}_down_subr2_r{r_val}")
        except AssertionError as exc:
            errs.append(Violation("R4_SMEM_PROBE_FAILED", str(exc)))
            sm_b = 0
        if sm_b > max_total:
            errs.append(Violation("R4_SMEM_OVER_BUDGET", f"`{kname}` (R={r_val}) total SMEM = {sm_b} B > {max_total} B"))

    # Inspect `project` lambda for `SERIAL_TILE && tile == 1` retired `sh` reuse + preceding WAR sync
    m_proj = re.search(r"\bauto\s+project\s*=\s*\[[^\]]*\]\s*\(\s*int\s+tile\s*\)\s*\{", body)
    if not m_proj:
        errs.append(Violation("R4_PROJECT_LAMBDA_MISSING", f"`{kname}` missing `project(int tile)` lambda"))
        return errs
    proj_end = find_matching(body, m_proj.end() - 1, "{", "}")
    proj_body = body[m_proj.end() : proj_end] if proj_end > m_proj.end() else ""

    m_sh_wr = re.search(r"\bsh\s*\[\s*tid\s*\]\s*=\s*a0_0\s*;", proj_body)
    if not m_sh_wr:
        errs.append(
            Violation(
                "R4_MISSING_TILE1_SH_REUSE",
                "`down_subr2` `project(tile)` must reuse retired `sh[tid] = a0_0;` in `SERIAL_TILE && tile == 1`",
            )
        )
    else:
        pre = proj_body[: m_sh_wr.start()]
        # Must be gated by tile == 1 (never overwrite sh on tile == 0!)
        if not re.search(r"\btile\s*==\s*1\b", pre):
            errs.append(
                Violation(
                    "R4_SH_REUSE_NOT_GATED_BY_TILE1",
                    "`down_subr2` `sh[tid]` reuse must be gated strictly by `tile == 1` (tile 0 still needs `sh`!)",
                )
            )
        # Must have a convergent WAR __syncthreads() between K-loop and `sh[tid] = a0_0`
        kloop_end = pre.rfind("dp_u4_r2")
        between = pre[kloop_end:] if kloop_end >= 0 else pre
        if "__syncthreads()" not in between:
            errs.append(
                Violation(
                    "R4_MISSING_TILE1_WAR_SYNC",
                    "`down_subr2` missing convergent WAR `__syncthreads()` before writing retired `sh[tid]` in `tile == 1`",
                )
            )
    return errs


# =============================================================================
# Section 3: C++20 Cooperative Fiber Simulator Prelude (128T / 256T + Guarded SMEM)
# =============================================================================

FIBER_SIM_PRELUDE = r'''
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
using std::isnan;
using std::isfinite;
using std::min;
using std::max;

struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct dim3 { unsigned x, y, z; };
struct __half { uint16_t raw; };

static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return uint4{x, y, z, w}; }
static inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }

#define __expf(x) std::expf(x)

static inline int __float2int_rn(float x) {
    // IEEE-754 round-to-nearest-even matching GPU __float2int_rn
    return static_cast<int>(std::nearbyintf(x));
}

static inline float __half2float(__half h) {
    uint32_t bits = h.raw;
    uint32_t sign = (bits & 0x8000u) << 16;
    uint32_t exp = (bits >> 10) & 0x1Fu;
    uint32_t frac = bits & 0x3FFu;
    uint32_t out = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            out = sign;
        } else {
            // subnormal
            int e = -14;
            while ((frac & 0x400u) == 0u) { frac <<= 1; --e; }
            frac &= 0x3FFu;
            out = sign | (uint32_t(e + 127) << 23) | (frac << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (frac << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(float));
    return f;
}

static inline __half float_to_half_exact(float f) {
    uint32_t x = 0u;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = int((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return __half{uint16_t(sign)};
    if (exp >= 31) return __half{uint16_t(sign | 0x7C00u)};
    return __half{uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13))};
}

static inline unsigned int __dp4a(unsigned int a, unsigned int b, unsigned int c) {
    unsigned int acc = c;
    acc += (a & 0xFFu) * (b & 0xFFu);
    acc += ((a >> 8) & 0xFFu) * ((b >> 8) & 0xFFu);
    acc += ((a >> 16) & 0xFFu) * ((b >> 16) & 0xFFu);
    acc += ((a >> 24) & 0xFFu) * ((b >> 24) & 0xFFu);
    return acc;
}

struct FiberRuntime {
    static constexpr int kMaxThreads = 256;
    static constexpr size_t kStackBytes = 65536;
    int n_threads = 256;
    int cur_tid = 0;
    dim3 cur_bid{0, 0, 0};
    int cur_epoch = 1;
    int barrier_count = 0;
    int arrived = 0;
    int finished = 0;
    bool race_error = false;
    std::string error_msg;
    ucontext_t sched_ctx{};
    std::vector<ucontext_t> fiber_ctx;
    std::vector<std::vector<char>> stacks;
    std::vector<bool> done;
    std::function<void()> body;

    void init(int nt) {
        n_threads = nt;
        fiber_ctx.resize(nt);
        stacks.resize(nt);
        done.assign(nt, false);
        for (int t = 0; t < nt; ++t) {
            if (stacks[t].size() != kStackBytes) stacks[t].resize(kStackBytes);
        }
    }

    static void entry(int tid);

    void run_cta(dim3 bid, int nt, int sched_mode, std::function<void()> fn) {
        init(nt);
        cur_bid = bid;
        cur_epoch = 1;
        barrier_count = 0;
        arrived = 0;
        finished = 0;
        race_error = false;
        error_msg.clear();
        body = std::move(fn);
        for (int t = 0; t < nt; ++t) {
            done[t] = false;
            getcontext(&fiber_ctx[t]);
            fiber_ctx[t].uc_stack.ss_sp = stacks[t].data();
            fiber_ctx[t].uc_stack.ss_size = kStackBytes;
            fiber_ctx[t].uc_link = &sched_ctx;
            makecontext(&fiber_ctx[t], reinterpret_cast<void (*)()>(entry), 1, t);
        }
        std::vector<int> order(nt);
        for (int t = 0; t < nt; ++t) order[t] = t;
        if (sched_mode == 1) {
            std::reverse(order.begin(), order.end());
        } else if (sched_mode == 2) {
            // Warp-interleaved: run high warps first, odd lanes before even lanes
            std::sort(order.begin(), order.end(), [](int a, int b) {
                int wa = a >> 5, wb = b >> 5;
                if (wa != wb) return wa > wb;
                return (a & 1) != (b & 1) ? ((a & 1) > (b & 1)) : (a < b);
            });
        }
        while (finished < nt && !race_error) {
            arrived = 0;
            for (int idx = 0; idx < nt && !race_error; ++idx) {
                int t = order[idx];
                if (done[t]) continue;
                cur_tid = t;
                swapcontext(&sched_ctx, &fiber_ctx[t]);
            }
            if (race_error) throw std::runtime_error(error_msg);
            if (arrived > 0 && arrived != nt) {
                throw std::runtime_error(
                    "DIVERGENT_BARRIER: arrived=" + std::to_string(arrived) +
                    " finished=" + std::to_string(finished) +
                    " n_threads=" + std::to_string(nt));
            }
            if (arrived == nt) {
                ++barrier_count;
                ++cur_epoch;
            }
        }
        if (race_error) throw std::runtime_error(error_msg);
    }
};

static FiberRuntime g_rt;

void FiberRuntime::entry(int tid) {
    try {
        g_rt.body();
    } catch (const std::exception& e) {
        g_rt.race_error = true;
        g_rt.error_msg = e.what();
    }
    g_rt.done[tid] = true;
    ++g_rt.finished;
}

static inline void __syncthreads() {
    ++g_rt.arrived;
    swapcontext(&g_rt.fiber_ctx[g_rt.cur_tid], &g_rt.sched_ctx);
}

struct ThreadIdxProxy {
    struct X { operator int() const { return g_rt.cur_tid; } operator unsigned() const { return unsigned(g_rt.cur_tid); } } x;
};
struct BlockIdxProxy {
    struct X { operator int() const { return int(g_rt.cur_bid.x); } operator unsigned() const { return g_rt.cur_bid.x; } } x;
    struct Y { operator int() const { return int(g_rt.cur_bid.y); } operator unsigned() const { return g_rt.cur_bid.y; } } y;
};
static ThreadIdxProxy threadIdx;
static BlockIdxProxy blockIdx;

// Deterministic Epoch-Tracked Guarded SMEM array (catches WAR, RAW, WAW & OOB races on every access!)
template <typename T, size_t N>
struct GuardedSmemArray {
    T data[N];
    int wr_epoch[N];
    int wr_tid[N];
    int rd_epoch[N];
    int rd_tid[N];
    bool tracking = true;

    void reset_poison(uint8_t byte_val = 0xA5) {
        std::memset(data, byte_val, sizeof(data));
        for (size_t i = 0; i < N; ++i) {
            wr_epoch[i] = 0; wr_tid[i] = -1;
            rd_epoch[i] = 0; rd_tid[i] = -1;
        }
    }

    void check_read(size_t i) const {
        if (i >= N) throw std::runtime_error("SMEM_OOB_READ idx=" + std::to_string(i) + " N=" + std::to_string(N));
        if (!tracking) return;
        const int ep = g_rt.cur_epoch;
        const int tid = g_rt.cur_tid;
        if (wr_epoch[i] == ep && wr_tid[i] != tid) {
            throw std::runtime_error(
                "SMEM_RAW_RACE at sh[" + std::to_string(i) + "] epoch=" + std::to_string(ep) +
                " writer=" + std::to_string(wr_tid[i]) + " reader=" + std::to_string(tid));
        }
        auto* self = const_cast<GuardedSmemArray*>(this);
        if (rd_epoch[i] != ep) {
            self->rd_epoch[i] = ep;
            self->rd_tid[i] = tid;
        } else if (rd_tid[i] != tid) {
            self->rd_tid[i] = -2; // multiple readers in this epoch
        }
    }

    void check_write(size_t i) {
        if (i >= N) throw std::runtime_error("SMEM_OOB_WRITE idx=" + std::to_string(i) + " N=" + std::to_string(N));
        if (!tracking) return;
        const int ep = g_rt.cur_epoch;
        const int tid = g_rt.cur_tid;
        if (rd_epoch[i] == ep && rd_tid[i] != tid) {
            throw std::runtime_error(
                "SMEM_WAR_RACE at sh[" + std::to_string(i) + "] epoch=" + std::to_string(ep) +
                " reader=" + std::to_string(rd_tid[i]) + " writer=" + std::to_string(tid));
        }
        if (wr_epoch[i] == ep && wr_tid[i] != tid) {
            throw std::runtime_error(
                "SMEM_WAW_RACE at sh[" + std::to_string(i) + "] epoch=" + std::to_string(ep) +
                " prev_writer=" + std::to_string(wr_tid[i]) + " writer=" + std::to_string(tid));
        }
        wr_epoch[i] = ep;
        wr_tid[i] = tid;
    }

    struct Ref {
        GuardedSmemArray* arr;
        size_t idx;
        operator T() const { arr->check_read(idx); return arr->data[idx]; }
        Ref& operator=(const T& v) { arr->check_write(idx); arr->data[idx] = v; return *this; }
        Ref& operator=(const Ref& o) { T v = static_cast<T>(o); return (*this = v); }
    };

    struct Ptr {
        GuardedSmemArray* arr;
        size_t base;
        Ref operator[](size_t off) const { return Ref{arr, base + off}; }
        Ptr operator+(size_t off) const { return Ptr{arr, base + off}; }
    };

    Ref operator[](size_t i) { return Ref{this, i}; }
    T operator[](size_t i) const { check_read(i); return data[i]; }
    Ptr operator+(size_t off) { return Ptr{this, off}; }
};

// Allocate a buffer backed right up against a PROT_NONE guard page so ANY 1-byte OOB read/write traps via SIGSEGV!
struct GuardedBuf {
    void* base = nullptr;
    size_t map_bytes = 0;
    size_t page_sz = 0;
    uint8_t* ptr = nullptr;

    void alloc(size_t payload_bytes, size_t align_bytes = 16) {
        page_sz = size_t(sysconf(_SC_PAGESIZE));
        size_t data_pages = (payload_bytes + page_sz - 1) / page_sz;
        if (data_pages == 0) data_pages = 1;
        map_bytes = (data_pages + 1) * page_sz;
        base = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) throw std::runtime_error("mmap failed");
        if (mprotect(static_cast<uint8_t*>(base) + data_pages * page_sz, page_sz, PROT_NONE) != 0) {
            throw std::runtime_error("mprotect PROT_NONE failed");
        }
        // Align payload end flush against guard page (downward aligned to align_bytes)
        size_t end_off = data_pages * page_sz;
        size_t start_off = (end_off - payload_bytes) & ~(align_bytes - 1);
        ptr = static_cast<uint8_t*>(base) + start_off;
    }

    ~GuardedBuf() {
        if (base && base != MAP_FAILED) munmap(base, map_bytes);
    }
};
'''


# =============================================================================
# Section 4: Live C++20 Fiber Harnesses (R2, R3, R4)
# =============================================================================

def build_and_run_r2_lmhead_harness(raw_src: str, tag: str = "live") -> str:
    dev_src = strip_comments(preprocess_view(raw_src, MUSA_HOST_MACROS))
    # Use MUSA_HOST_MACROS so __MUSA_ARCH__ is undefined (host-compilable __expf, no "+R" asm),
    # while keeping full MUSA kernel bodies!
    need_fns = (
        "u4_pack4_u8",
        "u3_dp12_u4_rN",
        "u3_stream128_u4_rN",
        "u3_load_prequant_r2_g0",
        "u3_quant_f32_r2_g0",
        "u3_quant_f32_r4_step0",
        "u3_swap_f32_r4_step",
        "u3_load_prequant_r4_tile",
        "imma_u3_g256_dense_rN_argmax_kernel",
        "imma_u3_g256_dense_rN_argmax_range_kernel",
    )
    extracted: Dict[str, str] = {}
    for fn in need_fns:
        d = extract_definition(dev_src, fn)
        if d is None:
            raise AssertionError(f"R2 harness failed to extract `{fn}`")
        extracted[fn] = d[0]

    # Neutralize mp_21-only `"+R"` constraint inside extracted helpers for host x86-64 g++ simulation
    for k in extracted:
        extracted[k] = re.sub(
            r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"[^;]*\)\s*;',
            'asm volatile("" ::: "memory");',
            extracted[k],
        )

    ctx1_def, fn1_def = rewrite_kernel_for_fiber_sim(extracted["imma_u3_g256_dense_rN_argmax_kernel"], "RnArgmaxCtx")
    ctx2_def, fn2_def = rewrite_kernel_for_fiber_sim(extracted["imma_u3_g256_dense_rN_argmax_range_kernel"], "RnArgmaxRangeCtx")
    stubs = ""

    driver = r'''
static inline uint32_t lcg_u32(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

// Independent Golden Reference matching U3_g256 + g4 softmax tree + tiebreak to 0-ULP
static void ref_u3_argmax_block(
    const uint4* w_u4, const uint2* w_meta,
    const uint32_t* x_u32, const float* x_scales,
    int local_b, int glob_b64, int num_blocks, int logical_n_out,
    int total_rows, float out_scale,
    std::vector<float>& bmax, std::vector<int32_t>& bidx, std::vector<float>& bsum)
{
    for (int ri = 0; ri < total_rows; ++ri) {
        const uint32_t* xr = x_u32 + size_t(ri) * 512u;
        uint32_t sxs[8] = {};
        for (int g = 0; g < 8; ++g) {
            uint32_t sum = 0u;
            for (int k = 0; k < 64; ++k) sum = __dp4a(xr[g * 64 + k], 0x01010101u, sum);
            sxs[g] = sum;
        }
        float lane_acc[256] = {};
        for (int tid = 0; tid < 256; ++tid) {
            int k4 = tid & 3;
            const uint4* wp = w_u4 + size_t(local_b) * 12u * 256u + size_t(tid);
            float acc = 0.0f;
            for (int g = 0; g < 2; ++g) {
                uint32_t a = 0u;
                for (int c = 0; c < 2; ++c) {
                    const uint4* wseg = wp + size_t((g * 2 + c) * 3) * 256u;
                    uint4 wa = wseg[0], wb = wseg[256], wc = wseg[512];
                    uint32_t trips[4][3] = {
                        {wa.x, wa.y, wa.z}, {wa.w, wb.x, wb.y},
                        {wb.z, wb.w, wc.x}, {wc.y, wc.z, wc.w},
                    };
                    int base_x = (g * 4 + k4) * 64 + c * 32;
                    for (int t = 0; t < 4; ++t) {
                        uint32_t w0 = trips[t][0], w1 = trips[t][1], w2 = trips[t][2];
                        uint32_t ks[8] = {
                            w0 & 0x07070707u,
                            (w0 >> 3) & 0x07070707u,
                            ((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u),
                            (w1 >> 1) & 0x07070707u,
                            (w1 >> 4) & 0x07070707u,
                            ((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u),
                            (w2 >> 2) & 0x07070707u,
                            (w2 >> 5) & 0x07070707u,
                        };
                        for (int j = 0; j < 8; ++j) a = __dp4a(ks[j], xr[base_x + t * 8 + j], a);
                    }
                }
                uint2 wm = w_meta[size_t(local_b) * 256u + size_t(tid)];
                uint32_t m = (g == 0) ? wm.x : wm.y;
                __half hh{uint16_t(m & 0xFFFFu)};
                float sc = __half2float(hh);
                uint32_t wsu8 = (m >> 16) << 8;
                int gidx = g * 4 + k4;
                acc = fmaf(float(int32_t((a << 1) - wsu8 - sxs[gidx] * 7u + 256u * 896u)), sc, acc);
            }
            lane_acc[tid] = acc;
        }
        float sm[64];
        for (int r = 0; r < 64; ++r) {
            float a = (lane_acc[r * 4 + 0] + lane_acc[r * 4 + 1]) + (lane_acc[r * 4 + 2] + lane_acc[r * 4 + 3]);
            int row = glob_b64 * 64 + r;
            float v = a * (x_scales[ri] * out_scale);
            sm[r] = (row < logical_n_out && !isnan(v)) ? v : -INFINITY;
        }
        float m = sm[0];
        int32_t idx = (m > -INFINITY) ? (glob_b64 * 64 + 0) : logical_n_out;
        for (int r = 1; r < 64; ++r) {
            float ov = sm[r];
            int32_t oi = (ov > -INFINITY) ? (glob_b64 * 64 + r) : logical_n_out;
            if (ov > m || (ov == m && oi < idx)) { m = ov; idx = oi; }
        }
        float e32[32];
        for (int t = 0; t < 32; ++t) {
            float e = 0.0f;
            if (m > -INFINITY) {
                if (sm[t] > -INFINITY && sm[t] > m - 20.0f) e += __expf(sm[t] - m);
                if (sm[t + 32] > -INFINITY && sm[t + 32] > m - 20.0f) e += __expf(sm[t + 32] - m);
            }
            e32[t] = e;
        }
        auto g4 = [&](int j) -> float { return (e32[j] + e32[j + 16]) + (e32[j + 8] + e32[j + 24]); };
        float s_tot = ((g4(0) + g4(4)) + (g4(2) + g4(6))) + ((g4(1) + g4(5)) + (g4(3) + g4(7)));
        size_t o = size_t(ri) * size_t(num_blocks) + size_t(local_b);
        bmax[o] = m;
        bidx[o] = idx;
        bsum[o] = s_tot;
    }
}

static void ref_quant_x2048_row(const float* src, uint32_t* dst_u32, float& out_sc) {
    float amax = 0.0f;
    for (int i = 0; i < 2048; ++i) amax = fmaxf(amax, fabsf(src[i]));
    out_sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (int w = 0; w < 512; ++w) {
        if (amax > 0.0f) {
            uint32_t pk = 0u;
            for (int k = 0; k < 4; ++k) {
                int q = __float2int_rn(src[w * 4 + k] * inv);
                q = max(-127, min(127, q));
                pk |= (uint32_t(q + 128) << (k * 8));
            }
            dst_u32[w] = pk;
        } else {
            dst_u32[w] = 0x80808080u;
        }
    }
}

struct CaseSpec {
    const char* name;
    int mode; // 0=rN<4,false>, 1=rng<4>, 2=rN<4,true> (INLINE_F32), 3=rN<2,false>, 4=rng<2>, 5=rN<2,true>
    int total_rows;
    int block_start;
    int num_blocks;
    int logical_n_out;
    int dist_mode; // 0=random, 1=all_ties, 2=nan_neginf_scale, 3=zero_scale_or_zero_row, 4=cutoff20
    int sched_mode;
};

int main() {
    std::fesetround(FE_TONEAREST);
    const CaseSpec cases[] = {
        // R=4 prequant (CHECK_REM=false) partial rows & multi-y + MMU guard behind x_u32
        {"r4_preq_rem1_tail37",    0, 1, 0, 2,  37, 0, 1},
        {"r4_preq_rem2_ties",      0, 2, 0, 1,  64, 1, 2},
        {"r4_preq_rem3_nan_inf",   0, 3, 0, 2, 117, 2, 1},
        {"r4_preq_rem4_cutoff20",  0, 4, 0, 2, 128, 4, 0},
        {"r4_preq_rows5_rem1_y1",  0, 5, 0, 2, 125, 0, 2},
        {"r4_preq_rows7_rem3_z",   0, 7, 0, 2, 128, 3, 1},
        {"r4_preq_rows8_full",     0, 8, 0, 2, 128, 0, 2},
        // R=4 range prequant (CHECK_REM=false) + nonzero block_start
        {"rng4_rem1_bstart7",      1, 1, 7, 2, 500, 0, 2},
        {"rng4_rem2_ties",         1, 2, 3, 2, 260, 1, 1},
        {"rng4_rem3_tail",         1, 3, 4, 2, 300, 2, 2},
        {"rng4_rows5_rem1",        1, 5, 5, 2, 410, 0, 1},
        {"rng4_rows7_rem3",        1, 7, 2, 2, 220, 4, 2},
        // R=4 INLINE_F32=true (CHECK_REM=false, rw.s_wmax[0..3] + rw.s_ep[4..7] union disjointness, PROT_NONE behind x_f32!)
        {"r4_f32_rem1_tail37",     2, 1, 0, 2,  37, 0, 1},
        {"r4_f32_rem3_zero_row",   2, 3, 0, 2, 117, 3, 2},
        {"r4_f32_rows5_rem1_cut",  2, 5, 0, 2, 125, 4, 2},
        // R=2 prequant/range/inline (CHECK_REM=true regression witness with s_ptrs parking!)
        {"r2_preq_rem1_tail37",    3, 1, 0, 2,  37, 0, 2},
        {"rng2_rem1_bstart5",      4, 1, 5, 2, 390, 0, 1},
        {"r2_f32_rem1_ties",       5, 1, 0, 1,  64, 1, 2},
    };

    uint32_t seed = 0xC0FFEE17u;
    for (const auto& tc : cases) {
        const int nb = tc.num_blocks;
        const bool is_inline = (tc.mode == 2 || tc.mode == 5);
        const int R_val = (tc.mode <= 2) ? 4 : 2;
        std::vector<uint4> w_u4(size_t(nb) * 12u * 256u);
        std::vector<uint2> w_meta(size_t(nb) * 256u);
        for (auto& w : w_u4) {
            if (tc.dist_mode == 1) {
                w = make_uint4(0x24924924u, 0x49249249u, 0x92492492u, 0x24924924u);
            } else {
                w = make_uint4(lcg_u32(seed), lcg_u32(seed), lcg_u32(seed), lcg_u32(seed));
            }
        }
        for (int b = 0; b < nb; ++b) {
            for (int t = 0; t < 256; ++t) {
                float sc0 = (tc.dist_mode == 1) ? 0.005f : ((int(lcg_u32(seed) % 200) - 100) * 1e-4f);
                float sc1 = (tc.dist_mode == 1) ? 0.005f : ((int(lcg_u32(seed) % 200) - 100) * 1e-4f);
                if (tc.dist_mode == 4 && (t >> 2) < 8) { sc0 *= 8.0f; sc1 *= 8.0f; }
                uint16_t h0 = float_to_half_exact(sc0).raw;
                uint16_t h1 = float_to_half_exact(sc1).raw;
                uint16_t su0 = (tc.dist_mode == 1) ? 512u : uint16_t(lcg_u32(seed) & 0x3FFu);
                uint16_t su1 = (tc.dist_mode == 1) ? 512u : uint16_t(lcg_u32(seed) & 0x3FFu);
                w_meta[size_t(b) * 256u + size_t(t)] = uint2{
                    uint32_t(h0) | (uint32_t(su0) << 16),
                    uint32_t(h1) | (uint32_t(su1) << 16),
                };
            }
        }

        // Put x_u32 and x_f32 flush against PROT_NONE guard pages so ANY OOB read for ri>=rem SIGSEGVs!
        GuardedBuf x_guard, f32_guard;
        x_guard.alloc(size_t(tc.total_rows) * 512u * sizeof(uint32_t), 16);
        uint32_t* x_u32 = reinterpret_cast<uint32_t*>(x_guard.ptr);
        float* x_f32 = nullptr;
        std::vector<float> x_scales(tc.total_rows, 0.01f);
        if (is_inline) {
            f32_guard.alloc(size_t(tc.total_rows) * 2048u * sizeof(float), 16);
            x_f32 = reinterpret_cast<float*>(f32_guard.ptr);
            for (int r = 0; r < tc.total_rows; ++r) {
                float* row = x_f32 + size_t(r) * 2048u;
                for (int k = 0; k < 2048; ++k) {
                    if (tc.dist_mode == 1) row[k] = 0.25f;
                    else if (tc.dist_mode == 3 && (r & 1)) row[k] = (k & 1) ? -0.0f : 0.0f;
                    else row[k] = (float(int(lcg_u32(seed) % 2001) - 1000)) * 0.003f;
                }
                ref_quant_x2048_row(row, x_u32 + size_t(r) * 512u, x_scales[r]);
            }
        } else {
            for (int r = 0; r < tc.total_rows; ++r) {
                for (int k = 0; k < 512; ++k) {
                    if (tc.dist_mode == 1) x_u32[r * 512 + k] = 0x85858585u;
                    else x_u32[r * 512 + k] = lcg_u32(seed);
                }
            }
            for (int r = 0; r < tc.total_rows; ++r) {
                if (tc.dist_mode == 2 && r == tc.total_rows - 1) x_scales[r] = std::numeric_limits<float>::quiet_NaN();
                else if (tc.dist_mode == 3 && (r & 1)) x_scales[r] = 0.0f;
                else x_scales[r] = 0.005f * float(r + 1);
            }
        }

        const size_t out_n = size_t(tc.total_rows) * size_t(nb);
        const size_t canary_n = 16u;
        constexpr uint32_t kCanaryBits = 0x5A5A5A5Au;
        float kCanaryF = 0.0f; std::memcpy(&kCanaryF, &kCanaryBits, 4);
        std::vector<float> bmax(out_n + canary_n, kCanaryF);
        std::vector<int32_t> bidx(out_n + canary_n, int32_t(kCanaryBits));
        std::vector<float> bsum(out_n + canary_n, kCanaryF);

        std::vector<float> ref_bmax(out_n, 0.0f);
        std::vector<int32_t> ref_bidx(out_n, 0);
        std::vector<float> ref_bsum(out_n, 0.0f);

        const float out_scale = 0.25f;
        const int grid_y = (tc.total_rows + R_val - 1) / R_val;
        for (int lb = 0; lb < nb; ++lb) {
            ref_u3_argmax_block(w_u4.data(), w_meta.data(), x_u32, x_scales.data(),
                                lb, tc.block_start + lb, nb, tc.logical_n_out,
                                tc.total_rows, out_scale, ref_bmax, ref_bidx, ref_bsum);
            for (int by = 0; by < grid_y; ++by) {
                if (tc.mode == 0) {
                    RnArgmaxCtx<4, false> ctx;
                    std::memset(&ctx, 0xA5, sizeof(ctx));
                    g_rt.run_cta(dim3{unsigned(lb), unsigned(by), 0u}, 256, tc.sched_mode, [&]() {
                        imma_u3_g256_dense_rN_argmax_kernel<4, false>(
                            w_u4.data(), w_meta.data(), nullptr, x_u32, x_scales.data(),
                            bmax.data(), bidx.data(), bsum.data(),
                            nb, tc.logical_n_out, tc.total_rows, out_scale, &ctx);
                    });
                } else if (tc.mode == 1) {
                    RnArgmaxRangeCtx<4> ctx;
                    std::memset(&ctx, 0xA5, sizeof(ctx));
                    g_rt.run_cta(dim3{unsigned(lb), unsigned(by), 0u}, 256, tc.sched_mode, [&]() {
                        imma_u3_g256_dense_rN_argmax_range_kernel<4>(
                            w_u4.data(), w_meta.data(), x_u32, x_scales.data(),
                            bmax.data(), bidx.data(), bsum.data(),
                            tc.block_start, nb, tc.logical_n_out, tc.total_rows, out_scale, &ctx);
                    });
                } else if (tc.mode == 2) {
                    RnArgmaxCtx<4, true> ctx;
                    std::memset(&ctx, 0xA5, sizeof(ctx));
                    g_rt.run_cta(dim3{unsigned(lb), unsigned(by), 0u}, 256, tc.sched_mode, [&]() {
                        imma_u3_g256_dense_rN_argmax_kernel<4, true>(
                            w_u4.data(), w_meta.data(), x_f32, nullptr, nullptr,
                            bmax.data(), bidx.data(), bsum.data(),
                            nb, tc.logical_n_out, tc.total_rows, out_scale, &ctx);
                    });
                } else if (tc.mode == 3) {
                    RnArgmaxCtx<2, false> ctx;
                    std::memset(&ctx, 0xA5, sizeof(ctx));
                    g_rt.run_cta(dim3{unsigned(lb), unsigned(by), 0u}, 256, tc.sched_mode, [&]() {
                        imma_u3_g256_dense_rN_argmax_kernel<2, false>(
                            w_u4.data(), w_meta.data(), nullptr, x_u32, x_scales.data(),
                            bmax.data(), bidx.data(), bsum.data(),
                            nb, tc.logical_n_out, tc.total_rows, out_scale, &ctx);
                    });
                } else if (tc.mode == 4) {
                    RnArgmaxRangeCtx<2> ctx;
                    std::memset(&ctx, 0xA5, sizeof(ctx));
                    g_rt.run_cta(dim3{unsigned(lb), unsigned(by), 0u}, 256, tc.sched_mode, [&]() {
                        imma_u3_g256_dense_rN_argmax_range_kernel<2>(
                            w_u4.data(), w_meta.data(), x_u32, x_scales.data(),
                            bmax.data(), bidx.data(), bsum.data(),
                            tc.block_start, nb, tc.logical_n_out, tc.total_rows, out_scale, &ctx);
                    });
                } else {
                    RnArgmaxCtx<2, true> ctx;
                    std::memset(&ctx, 0xA5, sizeof(ctx));
                    g_rt.run_cta(dim3{unsigned(lb), unsigned(by), 0u}, 256, tc.sched_mode, [&]() {
                        imma_u3_g256_dense_rN_argmax_kernel<2, true>(
                            w_u4.data(), w_meta.data(), x_f32, nullptr, nullptr,
                            bmax.data(), bidx.data(), bsum.data(),
                            nb, tc.logical_n_out, tc.total_rows, out_scale, &ctx);
                    });
                }
            }
        }

        // Verify 0-ULP bit-exact match + tail canaries untouched
        for (size_t i = 0; i < out_n; ++i) {
            uint32_t g_m, r_m, g_s, r_s;
            std::memcpy(&g_m, &bmax[i], 4); std::memcpy(&r_m, &ref_bmax[i], 4);
            std::memcpy(&g_s, &bsum[i], 4); std::memcpy(&r_s, &ref_bsum[i], 4);
            if (g_m != r_m || bidx[i] != ref_bidx[i] || g_s != r_s) {
                std::fprintf(stderr, "R2 MISMATCH [%s] idx=%zu: got(m=%08x i=%d s=%08x) ref(m=%08x i=%d s=%08x)\n",
                             tc.name, i, g_m, bidx[i], g_s, r_m, ref_bidx[i], r_s);
                return 2;
            }
        }
        for (size_t c = 0; c < canary_n; ++c) {
            uint32_t cm, cs;
            std::memcpy(&cm, &bmax[out_n + c], 4);
            std::memcpy(&cs, &bsum[out_n + c], 4);
            if (cm != kCanaryBits || bidx[out_n + c] != int32_t(kCanaryBits) || cs != kCanaryBits) {
                std::fprintf(stderr, "R2 CANARY OOB WRITE [%s] tail=%zu\n", tc.name, c);
                return 3;
            }
        }
    }
    std::printf("R2_OK cases=18\n");
    return 0;
}
'''

    code = (
        FIBER_SIM_PRELUDE
        + "\n"
        + stubs
        + "\n"
        + extracted["u4_pack4_u8"]
        + "\n"
        + extracted["u3_dp12_u4_rN"]
        + "\n"
        + extracted["u3_stream128_u4_rN"]
        + "\n"
        + extracted["u3_load_prequant_r2_g0"]
        + "\n"
        + extracted["u3_quant_f32_r2_g0"]
        + "\n"
        + extracted["u3_quant_f32_r4_step0"]
        + "\n"
        + extracted["u3_swap_f32_r4_step"]
        + "\n"
        + extracted["u3_load_prequant_r4_tile"]
        + "\n"
        + ctx1_def
        + "\n"
        + fn1_def
        + "\n"
        + ctx2_def
        + "\n"
        + fn2_def
        + "\n"
        + driver
    )
    rp = compile_and_run_cpp(code, f"r2_lmhead_{tag}")
    if rp.returncode != 0:
        raise AssertionError(f"R2 256-fiber harness failed (rc={rp.returncode}):\n{rp.stderr}\n{rp.stdout}")
    return rp.stdout.strip()


def build_and_run_r3_quant_h512_harness(raw_src: str, tag: str = "live") -> str:
    dev_src = strip_comments(preprocess_view(raw_src, MUSA_HOST_MACROS))
    # Extract U4Red128Smem + helpers + target overload
    m_red = re.search(r"union\s+U4Red128Smem\s*\{[^}]+\}\s*;", dev_src)
    if not m_red:
        raise AssertionError("R3 harness cannot locate `union U4Red128Smem`")
    need_fns = (
        ("u4_block_max_128_smem", None),
        ("u4_block_sum_128_smem", None),
        ("u4_pack4_u8", None),
        ("imma_u4_quant_h512_batch_kernel", "int rr"),
    )
    extracted: Dict[str, str] = {}
    for fn, psub in need_fns:
        d = extract_definition(dev_src, fn, param_substr=psub)
        if d is None:
            raise AssertionError(f"R3 harness failed to extract `{fn}`")
        extracted[fn] = d[0]

    # Also include 256T helpers if source still references them (so RED phase fails cleanly on assertion/barrier, not build error)
    extra_helpers = ""
    if "u4_quant_h512_256t_smem128" in extracted["imma_u4_quant_h512_batch_kernel"]:
        for fn in ("u4_block_max_256_smem128", "u4_block_sum_256_smem128", "u4_quant_h512_256t_smem128"):
            d = extract_definition(dev_src, fn)
            if d:
                extra_helpers += d[0] + "\n"

    ctx_def, fn_def = rewrite_kernel_for_fiber_sim(extracted["imma_u4_quant_h512_batch_kernel"], "QuantH512Ctx")

    driver = r'''
static inline uint32_t lcg_u32(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

// Golden reference exactly matching original 256T `u4_quant_h512_256t_smem128` formula (0-ULP)
static void ref_quant_h512(const float* src, uint32_t* out_u32, float& out_sc, uint32_t& out_su) {
    float amax = 0.0f;
    for (int i = 0; i < 512; ++i) amax = fmaxf(amax, fabsf(src[i]));
    out_sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float hinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t total = 0u;
    for (int w = 0; w < 128; ++w) {
        if (amax > 0.0f) {
            uint32_t pk = 0u;
            for (int k = 0; k < 4; ++k) {
                int q = __float2int_rn(src[w * 4 + k] * hinv);
                q = max(-127, min(127, q));
                uint32_t u = uint32_t(q + 128);
                pk |= (u << (k * 8));
                total += u;
            }
            out_u32[w] = pk;
        } else {
            out_u32[w] = 0x80808080u;
            total += 4u * 128u;
        }
    }
    out_su = total;
}

struct QCase {
    const char* name;
    int rr;
    int n_sh;
    int sched_mode;
};

int main() {
    std::fesetround(FE_TONEAREST);
    const QCase cases[] = {
        {"sh_only",  0, 2, 2},
        {"b1_edge",  1, 1, 0},
        {"b2_only",  8, 0, 1},
        {"b2_sh",   16, 2, 2},
        {"b4_sh",   32, 4, 1},
        {"b8_sh",   64, 8, 2},
    };
    uint32_t seed = 0xDECAFBADu;
    int max_barriers = 0;

    for (const auto& tc : cases) {
        const int tot = tc.rr + tc.n_sh;
        GuardedBuf h_guard, sh_guard;
        h_guard.alloc(size_t(std::max(1, tc.rr)) * 512u * sizeof(float), 16);
        sh_guard.alloc(size_t(std::max(1, tc.n_sh)) * 512u * sizeof(float), 16);
        float* h_buf = reinterpret_cast<float*>(h_guard.ptr);
        float* sh_buf = reinterpret_cast<float*>(sh_guard.ptr);

        auto fill_row = [&](float* dst, int ridx) {
            int kind = ridx % 8;
            if (kind == 0) {
                // All zeros & negative zero -> must NOT divide by zero / emit NaN!
                for (int i = 0; i < 512; ++i) dst[i] = (i & 1) ? -0.0f : 0.0f;
            } else if (kind == 1) {
                // Subnormal / tiny values (~1e-30)
                for (int i = 0; i < 512; ++i) dst[i] = ((i & 3) == 0 ? -1.0f : 1.0f) * (1e-30f * float((i % 7) + 1));
            } else if (kind == 2) {
                // Huge values (~1e20)
                for (int i = 0; i < 512; ++i) dst[i] = (float(int(lcg_u32(seed) % 255) - 127)) * 1e18f;
            } else if (kind == 3) {
                // Exact +-0.5 ties-to-even boundaries: amax=127 -> inv=1.0 -> exact half-integers!
                dst[0] = 127.0f;
                for (int i = 1; i < 512; ++i) {
                    int k = (i % 15) - 7;
                    dst[i] = float(k) + ((i & 1) ? 0.5f : -0.5f);
                }
            } else if (kind == 4) {
                // Single non-zero impulse at adversarial positions (0, 1, 2, 3, 255, 511)
                for (int i = 0; i < 512; ++i) dst[i] = 0.0f;
                const int pos_tbl[6] = {0, 1, 2, 3, 255, 511};
                dst[pos_tbl[(ridx / 8) % 6]] = -3.75f;
            } else {
                for (int i = 0; i < 512; ++i) {
                    dst[i] = (float(int(lcg_u32(seed) % 20001) - 10000)) * 0.0013f;
                }
            }
        };
        for (int r = 0; r < tc.rr; ++r) fill_row(h_buf + size_t(r) * 512u, r);
        for (int r = 0; r < tc.n_sh; ++r) fill_row(sh_buf + size_t(r) * 512u, tc.rr + r + 3);

        constexpr uint32_t kCanary = 0x5A5A5A5Au;
        float kCanaryF = 0.0f; std::memcpy(&kCanaryF, &kCanary, 4);
        const size_t canary_n = 16u;
        std::vector<uint32_t> out_u32(size_t(tot) * 128u + canary_n, kCanary);
        std::vector<float> out_sc(size_t(tot) + canary_n, kCanaryF);
        std::vector<uint32_t> out_su(size_t(tot) + canary_n, kCanary);

        for (int b = 0; b < tot; ++b) {
            QuantH512Ctx ctx;
            std::memset(&ctx, 0xA5, sizeof(ctx));
            g_rt.run_cta(dim3{unsigned(b), 0u, 0u}, 128, tc.sched_mode, [&]() {
                imma_u4_quant_h512_batch_kernel(
                    tc.rr > 0 ? h_buf : nullptr, tc.n_sh > 0 ? sh_buf : nullptr, tc.rr, tc.n_sh,
                    out_u32.data(), out_sc.data(), out_su.data(), &ctx);
            });
            if (g_rt.barrier_count > max_barriers) max_barriers = g_rt.barrier_count;
            if (g_rt.barrier_count > 4) {
                std::fprintf(stderr, "R3 BARRIER BUDGET EXCEEDED [%s] b=%d barriers=%d > 4\n",
                             tc.name, b, g_rt.barrier_count);
                return 4;
            }
            const float* src = (b >= tc.rr) ? (sh_buf + size_t(b - tc.rr) * 512u) : (h_buf + size_t(b) * 512u);
            uint32_t ref_u32[128];
            float ref_sc = 0.0f;
            uint32_t ref_su = 0u;
            ref_quant_h512(src, ref_u32, ref_sc, ref_su);
            uint32_t got_sc_b = 0u, ref_sc_b = 0u;
            std::memcpy(&got_sc_b, &out_sc[b], 4);
            std::memcpy(&ref_sc_b, &ref_sc, 4);
            if (got_sc_b != ref_sc_b || out_su[b] != ref_su ||
                std::memcmp(out_u32.data() + size_t(b) * 128u, ref_u32, 128u * sizeof(uint32_t)) != 0) {
                std::fprintf(stderr, "R3 0-ULP MISMATCH [%s] b=%d: sc(%08x vs %08x) su(%u vs %u)\n",
                             tc.name, b, got_sc_b, ref_sc_b, out_su[b], ref_su);
                return 2;
            }
        }
        for (size_t c = 0; c < canary_n; ++c) {
            uint32_t sc_c = 0u; std::memcpy(&sc_c, &out_sc[size_t(tot) + c], 4);
            if (out_u32[size_t(tot) * 128u + c] != kCanary || sc_c != kCanary || out_su[size_t(tot) + c] != kCanary) {
                std::fprintf(stderr, "R3 CANARY OOB WRITE [%s] c=%zu\n", tc.name, c);
                return 3;
            }
        }
    }
    std::printf("R3_OK max_barriers=%d\n", max_barriers);
    return 0;
}
'''

    code = (
        FIBER_SIM_PRELUDE
        + "\n"
        + m_red.group(0)
        + "\n"
        + extracted["u4_block_max_128_smem"]
        + "\n"
        + extracted["u4_block_sum_128_smem"]
        + "\n"
        + extracted["u4_pack4_u8"]
        + "\n"
        + extra_helpers
        + "\n"
        + ctx_def
        + "\n"
        + fn_def
        + "\n"
        + driver
    )
    rp = compile_and_run_cpp(code, f"r3_quant_h512_{tag}")
    if rp.returncode != 0:
        raise AssertionError(f"R3 128-fiber harness failed (rc={rp.returncode}):\n{rp.stderr}\n{rp.stdout}")
    return rp.stdout.strip()


def build_and_run_r4_down_subr2_harness(raw_src: str, tag: str = "live") -> str:
    dev_src = strip_comments(preprocess_view(raw_src, MUSA_HOST_MACROS))
    m_red = re.search(r"union\s+U4Red128Smem\s*\{[^}]+\}\s*;", dev_src)
    if not m_red:
        raise AssertionError("R4 harness cannot locate `union U4Red128Smem`")
    need_fns = (
        "u4_block_max_256_smem128",
        "u4_block_sum_256_smem128",
        "u4_reduce4_u32_smem128",
        "u4_quant_h512_256t_smem128",
        "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel",
    )
    extracted: Dict[str, str] = {}
    for fn in need_fns:
        d = extract_definition(dev_src, fn)
        if d is None:
            raise AssertionError(f"R4 harness failed to extract `{fn}`")
        extracted[fn] = d[0]

    # Make `u4_quant_h512_256t_smem128` accept generic ShPtr so GuardedSmemArray<uint32_t, 256>::Ptr works seamlessly!
    q_fn = re.sub(
        r"__device__\s+__forceinline__\s+void\s+u4_quant_h512_256t_smem128\s*\(\s*const\s+float\s*\*\s*__restrict__\s+h_row_ptr\s*,\s*uint32_t\s*\*\s*__restrict__\s+sh",
        "template <typename ShPtr>\n__device__ __forceinline__ void u4_quant_h512_256t_smem128(const float* __restrict__ h_row_ptr, ShPtr sh",
        extracted["u4_quant_h512_256t_smem128"],
        count=1,
    )
    # Also make `dp_u4_r2` inside `down_subr2` accept generic `auto xp` so `sh + ko` stays guarded!
    down_src = re.sub(
        r"auto\s+dp_u4_r2\s*=\s*\[\s*\]\s*\(\s*const\s+uint4&\s+w\s*,\s*const\s+uint32_t\*\s+xp",
        "auto dp_u4_r2 = [](const uint4& w, auto xp",
        extracted["imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel"],
        count=1,
    )
    # Neutralize `asm volatile("" : "+R"(tile) :: "memory")` on host x86-64
    down_src = re.sub(r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\([^)]*\)\s*::\s*"memory"\s*\)\s*;', 'asm volatile("" ::: "memory");', down_src)
    down_src = re.sub(r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\([^)]*\)\s*,\s*"\+R"\s*\([^)]*\)\s*::\s*"memory"\s*\)\s*;', 'asm volatile("" ::: "memory");', down_src)

    ctx_def, fn_def = rewrite_kernel_for_fiber_sim(down_src, "DownSubr2Ctx", guarded_names=("sh", "s_hsc", "s_hsu"))

    driver = r'''
static inline uint32_t lcg_u32(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

static void ref_quant_h512_vec(const float* src, uint32_t* out_u32, float& out_sc, uint32_t& out_su) {
    float amax = 0.0f;
    for (int i = 0; i < 512; ++i) amax = fmaxf(amax, fabsf(src[i]));
    out_sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float hinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t total = 0u;
    for (int w = 0; w < 128; ++w) {
        if (amax > 0.0f) {
            uint32_t pk = 0u;
            for (int k = 0; k < 4; ++k) {
                int q = __float2int_rn(src[w * 4 + k] * hinv);
                q = max(-127, min(127, q));
                uint32_t u = uint32_t(q + 128);
                pk |= (u << (k * 8));
                total += u;
            }
            out_u32[w] = pk;
        } else {
            out_u32[w] = 0x80808080u;
            total += 4u * 128u;
        }
    }
    out_su = total;
}

static void ref_down_128rows(
    const uint4* w_base, const float* wd_sc, const uint32_t* wd_sum, float d_oscale,
    int b64_0, const uint32_t* h_u32, float hsc, uint32_t hsu,
    float* out_row)
{
    for (int tile = 0; tile < 2; ++tile) {
        const uint4* wp = w_base + size_t(b64_0 + tile) * 4u * 256u;
        for (int r64 = 0; r64 < 64; ++r64) {
            uint32_t acc = 0u;
            for (int k4 = 0; k4 < 4; ++k4) {
                int tid = r64 * 4 + k4;
                uint32_t a = 0u;
                for (int kt = 0; kt < 4; ++kt) {
                    uint4 w = wp[size_t(kt) * 256u + size_t(tid)];
                    int ko = kt * 32 + k4;
                    uint32_t ws[4] = {w.x, w.y, w.z, w.w};
                    for (int j = 0; j < 4; ++j) {
                        uint32_t lo = ws[j] & 0x0F0F0F0Fu;
                        uint32_t hi = (ws[j] >> 4) & 0x0F0F0F0Fu;
                        a = __dp4a(lo, h_u32[ko + j * 8], a);
                        a = __dp4a(hi, h_u32[ko + j * 8 + 4], a);
                    }
                }
                acc += a;
            }
            int row = (b64_0 + tile) * 64 + r64;
            int32_t sd = int32_t(acc - (wd_sum[row] << 7) - (hsu << 3) + (512u << 10));
            out_row[row] = float(sd) * ((wd_sc[row] * d_oscale) * hsc);
        }
    }
}

struct DCase {
    const char* name;
    int R_val;       // 4 or 8
    bool has_shared;
    bool serial_tile;
    bool prequant_h;
    bool is_sh;
    int n_tok;       // e.g. 4 (even) or 3 (odd shared tail cnt=1!) or 8 (R=8)
    int by_override; // >=0 for explicit shared slot (e.g. by=1 on n=3 -> r0=2, cnt=1)
    int cnt_target;  // 1 (has1=false), 2 (has1=true), 3 (2 chunks), 4 (R=8 2 full chunks)
    int sched_mode;
    int max_barriers;
};

int main() {
    std::fesetround(FE_TONEAREST);
    constexpr int kMaxN = 8;
    constexpr int kMaxRR = 64;
    constexpr int n_embd = 256; // 2 blocks of 128 rows (bx=0,1)
    constexpr int n_exp = 8;
    const size_t w_bytes = size_t(n_embd / 64) * 4u * 256u * sizeof(uint4);
    const size_t sc_off = w_bytes;
    const size_t su_off = w_bytes + size_t(n_embd) * sizeof(float);
    const size_t exp_bytes = su_off + size_t(n_embd) * sizeof(uint32_t);

    uint32_t seed = 0x517CC1B7u;
    std::vector<std::vector<uint8_t>> exp_mem(n_exp, std::vector<uint8_t>(exp_bytes));
    std::vector<const void*> d_slots(n_exp);
    auto init_mat = [&](std::vector<uint8_t>& buf) {
        auto* wu = reinterpret_cast<uint4*>(buf.data());
        for (size_t i = 0; i < w_bytes / sizeof(uint4); ++i) {
            wu[i] = make_uint4(lcg_u32(seed), lcg_u32(seed), lcg_u32(seed), lcg_u32(seed));
        }
        auto* sc = reinterpret_cast<float*>(buf.data() + sc_off);
        auto* su = reinterpret_cast<uint32_t*>(buf.data() + su_off);
        for (int i = 0; i < n_embd; ++i) {
            sc[i] = (float(int(lcg_u32(seed) % 200) - 100)) * 1e-4f;
            su[i] = lcg_u32(seed) & 0x3FFu;
        }
    };
    for (int e = 0; e < n_exp; ++e) { init_mat(exp_mem[e]); d_slots[e] = exp_mem[e].data(); }
    std::vector<uint8_t> sh_mat(exp_bytes);
    init_mat(sh_mat);

    std::vector<float> h_buf(size_t(kMaxRR) * 512u);
    std::vector<float> sh_h_buf(size_t(kMaxN) * 512u);
    for (auto& v : h_buf) v = (float(int(lcg_u32(seed) % 2001) - 1000)) * 0.002f;
    for (auto& v : sh_h_buf) v = (float(int(lcg_u32(seed) % 2001) - 1000)) * 0.002f;

    // Exact PREQUANT_H=true, SERIAL_TILE=true dynamic barrier counts (verified against source):
    //   routed cnt=1 (has1=false): 1(ids) + 2(dedup) + 1(load) + 3(tile0) + 2(tile1) = 9  (legacy 10)
    //   routed cnt=2 (has1=true):  1(ids) + 2(dedup) + 1(load) + 6(tile0) + 4(tile1) = 14 (legacy 16)
    //   routed cnt=3 (2 chunks):   1(ids) + 2(dedup) + (1+6+4) + 1(war) + (1+3+2)    = 21 (legacy 24)
    //   shared cnt=2 (has1=true):  0(ids) + 2(dedup) + 1(load) + 6(tile0) + 4(tile1) = 13 (legacy 15)
    //   shared cnt=1 (odd n=3):    0(ids) + 2(dedup) + 1(load) + 3(tile0) + 2(tile1) = 8  (legacy 9)
    //   R=8 no-sh cnt=4 (2 chks):  1(ids) + 2(dedup) + (1+6+4) + 1(war) + (1+6+4)    = 26 (legacy 30)
    const DCase cases[] = {
        {"preq_routed_cnt1_rev",    4, true,  true,  true,  false, 4, -1, 1, 1,  9},
        {"preq_routed_cnt2_inter",  4, true,  true,  true,  false, 4, -1, 2, 2, 14},
        {"preq_routed_cnt3_2chk",   4, true,  true,  true,  false, 4, -1, 3, 2, 21},
        {"preq_shared_cnt2_rev",    4, true,  true,  true,  true,  4,  0, 2, 1, 13},
        {"preq_shared_cnt1_odd_n3", 4, true,  true,  true,  true,  3,  1, 1, 2,  8},
        {"preq_serial_false_cnt2",  4, true,  false, true,  false, 4, -1, 2, 2, 20},
        {"preq_r8_nosh_cnt4_2chk",  8, false, true,  true,  false, 8, -1, 4, 2, 26},
        {"inline_routed_cnt2_rev",  4, true,  true,  false, false, 4, -1, 2, 1, 40},
        {"inline_routed_cnt3_int",  4, true,  true,  false, false, 4, -1, 3, 2, 60},
    };

    const float sh_d_scale = 0.375f;
    constexpr uint32_t kCanary = 0x5A5A5A5Au;
    float kCanaryF = 0.0f; std::memcpy(&kCanaryF, &kCanary, 4);

    for (const auto& tc : cases) {
        const int n = tc.n_tok;
        const int rr = n * 8;
        const int tot_h = rr + (tc.has_shared ? n : 0);
        std::vector<uint32_t> h_u32_preq(size_t(tot_h) * 128u);
        std::vector<float> h_sc_preq(tot_h);
        std::vector<uint32_t> h_su_preq(tot_h);
        for (int b = 0; b < tot_h; ++b) {
            const float* src = (b >= rr) ? (sh_h_buf.data() + size_t(b - rr) * 512u) : (h_buf.data() + size_t(b) * 512u);
            ref_quant_h512_vec(src, h_u32_preq.data() + size_t(b) * 128u, h_sc_preq[b], h_su_preq[b]);
        }

        // Build d_ids:
        //   slot 0 -> eid=0 appears in tok 0 only (cnt=1)
        //   slot 1 -> eid=1 appears in tok 0,1 (cnt=2)
        //   slot 2 -> eid=2 appears in tok 0,1,2 (cnt=3)
        //   slot 3 -> eid=3 appears in tok 0,1,2,3 (cnt=4, for R=8)
        std::vector<int32_t> d_ids(rr, -1);
        d_ids[0] = 0;
        if (n >= 2) { d_ids[1] = 1; d_ids[8 + 3] = 1; }
        if (n >= 3) { d_ids[2] = 2; d_ids[8 + 5] = 2; d_ids[16 + 1] = 2; }
        if (n >= 4) { d_ids[3] = 3; d_ids[8 + 4] = 3; d_ids[16 + 6] = 3; d_ids[24 + 2] = 3; }

        std::vector<float> d_buf(size_t(rr) * n_embd + 16u, kCanaryF);
        std::vector<float> sh_out(size_t(n) * n_embd + 16u, kCanaryF);
        const int sh_slots = tc.has_shared ? ((n + 1) >> 1) : 0;
        const int by = tc.is_sh ? tc.by_override : (sh_slots + (tc.cnt_target - 1));

        auto init_ctx = [](auto& ctx) {
            std::memset(static_cast<void*>(&ctx), 0xA5, sizeof(ctx));
            ctx.sh.reset_poison(0xA5);
            ctx.s_hsc.reset_poison(0xA5);
            ctx.s_hsu.reset_poison(0xA5);
        };
        auto invoke_one = [&](int bx) {
            if (tc.R_val == 4 && tc.has_shared && tc.serial_tile && tc.prequant_h) {
                DownSubr2Ctx<4, true, true, true> ctx;
                init_ctx(ctx);
                g_rt.run_cta(dim3{unsigned(bx), unsigned(by), 0u}, 256, tc.sched_mode, [&]() {
                    imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<4, true, true, true>(
                        d_slots.data(), d_ids.data(), nullptr, d_buf.data(),
                        0u, sc_off, su_off, n_embd, n, rr,
                        sh_mat.data(), sc_off, su_off, nullptr, sh_out.data(), sh_d_scale,
                        h_u32_preq.data(), h_sc_preq.data(), h_su_preq.data(), &ctx);
                });
            } else if (tc.R_val == 4 && tc.has_shared && !tc.serial_tile && tc.prequant_h) {
                DownSubr2Ctx<4, true, false, true> ctx;
                init_ctx(ctx);
                g_rt.run_cta(dim3{unsigned(bx), unsigned(by), 0u}, 256, tc.sched_mode, [&]() {
                    imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<4, true, false, true>(
                        d_slots.data(), d_ids.data(), nullptr, d_buf.data(),
                        0u, sc_off, su_off, n_embd, n, rr,
                        sh_mat.data(), sc_off, su_off, nullptr, sh_out.data(), sh_d_scale,
                        h_u32_preq.data(), h_sc_preq.data(), h_su_preq.data(), &ctx);
                });
            } else if (tc.R_val == 8 && !tc.has_shared && tc.serial_tile && tc.prequant_h) {
                DownSubr2Ctx<8, false, true, true> ctx;
                init_ctx(ctx);
                g_rt.run_cta(dim3{unsigned(bx), unsigned(by), 0u}, 256, tc.sched_mode, [&]() {
                    imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<8, false, true, true>(
                        d_slots.data(), d_ids.data(), nullptr, d_buf.data(),
                        0u, sc_off, su_off, n_embd, n, rr,
                        nullptr, 0u, 0u, nullptr, nullptr, 1.0f,
                        h_u32_preq.data(), h_sc_preq.data(), h_su_preq.data(), &ctx);
                });
            } else {
                DownSubr2Ctx<4, true, true, false> ctx;
                init_ctx(ctx);
                g_rt.run_cta(dim3{unsigned(bx), unsigned(by), 0u}, 256, tc.sched_mode, [&]() {
                    imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel<4, true, true, false>(
                        d_slots.data(), d_ids.data(), h_buf.data(), d_buf.data(),
                        0u, sc_off, su_off, n_embd, n, rr,
                        sh_mat.data(), sc_off, su_off, sh_h_buf.data(), sh_out.data(), sh_d_scale,
                        nullptr, nullptr, nullptr, &ctx);
                });
            }
        };

        for (int bx = 0; bx < n_embd / 128; ++bx) {
            invoke_one(bx);
            if (g_rt.barrier_count > tc.max_barriers) {
                std::fprintf(stderr, "R4 BARRIER BUDGET EXCEEDED [%s] bx=%d barriers=%d > %d\n",
                             tc.name, bx, g_rt.barrier_count, tc.max_barriers);
                return 4;
            }
        }

        // Verify 0-ULP output for every destination row written by this CTA
        std::vector<int> dsts;
        int eid_used = -1;
        if (tc.is_sh) {
            int r0 = tc.by_override * 2;
            dsts.push_back(r0);
            if (r0 + 1 < n) dsts.push_back(r0 + 1);
        } else if (tc.cnt_target == 1) { dsts = {0}; eid_used = 0; }
        else if (tc.cnt_target == 2) { dsts = {1, 11}; eid_used = 1; }
        else if (tc.cnt_target == 3) { dsts = {2, 13, 17}; eid_used = 2; }
        else { dsts = {3, 12, 22, 26}; eid_used = 3; }

        const uint8_t* mbase = tc.is_sh ? sh_mat.data() : exp_mem[eid_used].data();
        const float d_os = tc.is_sh ? sh_d_scale : 1.0f;
        for (int dst : dsts) {
            std::vector<float> ref_row(n_embd, 0.0f);
            int h_idx = (tc.is_sh ? rr : 0) + dst;
            for (int bx = 0; bx < n_embd / 128; ++bx) {
                ref_down_128rows(
                    reinterpret_cast<const uint4*>(mbase),
                    reinterpret_cast<const float*>(mbase + sc_off),
                    reinterpret_cast<const uint32_t*>(mbase + su_off),
                    d_os, bx * 2,
                    h_u32_preq.data() + size_t(h_idx) * 128u, h_sc_preq[h_idx], h_su_preq[h_idx],
                    ref_row.data());
            }
            const float* got_row = (tc.is_sh ? sh_out.data() : d_buf.data()) + size_t(dst) * n_embd;
            for (int j = 0; j < n_embd; ++j) {
                uint32_t gb = 0u, rb = 0u;
                std::memcpy(&gb, &got_row[j], 4);
                std::memcpy(&rb, &ref_row[j], 4);
                if (gb != rb) {
                    std::fprintf(stderr, "R4 0-ULP MISMATCH [%s] dst=%d col=%d got=%08x ref=%08x\n",
                                 tc.name, dst, j, gb, rb);
                    return 2;
                }
            }
        }
        for (size_t c = 0; c < 16u; ++c) {
            uint32_t dc = 0u, sc = 0u;
            std::memcpy(&dc, &d_buf[size_t(rr) * n_embd + c], 4);
            std::memcpy(&sc, &sh_out[size_t(n) * n_embd + c], 4);
            if (dc != kCanary || sc != kCanary) {
                std::fprintf(stderr, "R4 CANARY OOB WRITE [%s] c=%zu\n", tc.name, c);
                return 3;
            }
        }
    }
    std::printf("R4_OK cases=9\n");
    return 0;
}
'''

    code = (
        FIBER_SIM_PRELUDE
        + "\n"
        + m_red.group(0)
        + "\n"
        + extracted["u4_block_max_256_smem128"]
        + "\n"
        + extracted["u4_block_sum_256_smem128"]
        + "\n"
        + extracted["u4_reduce4_u32_smem128"]
        + "\n"
        + q_fn
        + "\n"
        + ctx_def
        + "\n"
        + fn_def
        + "\n"
        + driver
    )
    rp = compile_and_run_cpp(code, f"r4_down_subr2_{tag}")
    if rp.returncode != 0:
        raise AssertionError(f"R4 256-fiber guarded-SMEM harness failed (rc={rp.returncode}):\n{rp.stderr}\n{rp.stdout}")
    return rp.stdout.strip()


# =============================================================================
# Section 5: R5 Adversarial Single-Fault Scalpel Mutants (12 Mutants)
# =============================================================================

@dataclass(frozen=True)
class MutantCase:
    name: str
    target_req: str
    expected_token: str
    mutate: object  # Callable[[str], str]


def _replace_once(src: str, pattern: str, repl: str, flags: int = 0) -> str:
    out, cnt = re.subn(pattern, repl, src, count=1, flags=flags)
    if cnt != 1:
        raise RuntimeError(f"Mutant regex failed to match uniquely (cnt={cnt}): {pattern[:80]}")
    return out


def _replace_in_fn(src: str, fn_name: str, pattern: str, repl: str, param_substr: Optional[str] = None) -> str:
    d = extract_definition(src, fn_name, param_substr=param_substr)
    if d is None:
        raise RuntimeError(f"Mutant could not find `{fn_name}`")
    full_d = d[0]
    mut_d, cnt = re.subn(pattern, repl, full_d, count=1)
    if cnt != 1:
        raise RuntimeError(f"Mutant pattern `{pattern[:60]}` matched {cnt} times inside `{fn_name}`")
    idx = src.find(full_d)
    assert idx >= 0
    return src[:idx] + mut_d + src[idx + len(full_d) :]


def build_clean_synthetic_source(raw_src: str) -> str:
    """Create a minimal synthetic GREEN copy of `raw_src` (in-memory only!) for R5 self-audit
    when live source is still RED during parallel QA/DevOps execution."""
    s = raw_src
    # 1. Patch u3_dp12_u4_rN & u3_stream128_u4_rN for CHECK_REM
    if "CHECK_REM" not in (extract_definition(s, "u3_dp12_u4_rN") or ("",))[0]:
        s = _replace_in_fn(
            s, "u3_dp12_u4_rN",
            r"template\s*<\s*int\s+R\s*,\s*int\s+RowStride\s*=\s*520\s*>",
            "template <int R, int RowStride = 520, bool CHECK_REM = true>",
        )
        s = _replace_in_fn(
            s, "u3_dp12_u4_rN",
            r"if\s*\(\s*1\s*<\s*rem\s*\)",
            "if (!CHECK_REM || 1 < rem)",
        )
        s = _replace_in_fn(
            s, "u3_dp12_u4_rN",
            r"if\s*\(\s*2\s*<\s*rem\s*\)",
            "if (!CHECK_REM || 2 < rem)",
        )
        s = _replace_in_fn(
            s, "u3_dp12_u4_rN",
            r"if\s*\(\s*3\s*<\s*rem\s*\)",
            "if (!CHECK_REM || 3 < rem)",
        )
        s = _replace_in_fn(
            s, "u3_stream128_u4_rN",
            r"template\s*<\s*int\s+R\s*,\s*int\s+RowStride\s*>",
            "template <int R, int RowStride, bool CHECK_REM = true>",
        )
        s = _replace_in_fn(
            s, "u3_stream128_u4_rN",
            r"u3_dp12_u4_rN<R,\s*RowStride>",
            "u3_dp12_u4_rN<R, RowStride, CHECK_REM>",
        )
    # 2. Patch u3_load_prequant_r4_tile to zero-pad ri >= rem
    if "0x80808080" not in (extract_definition(s, "u3_load_prequant_r4_tile") or ("",))[0]:
        s = _replace_in_fn(
            s, "u3_load_prequant_r4_tile",
            r"if\s*\(\s*ri\s*<\s*rem\s*\)\s*\{([^}]+)\}",
            r"const int group = ((step >> 1) * 4) + ((tid >> 4) & 3);\n"
            r"    const int pair = (tid & 15) * 2;\n"
            r"    const int dst = ri * 132 + (group & 3) * 33 + pair;\n"
            r"    if (ri < rem) {\n"
            r"        const int src = group * 64 + (step & 1) * 32 + pair;\n"
            r"        const uint32_t* row = x_u32 + size_t(row_base + ri) * 512u;\n"
            r"        sx[dst] = row[src];\n"
            r"        sx[dst + 1] = row[src + 1];\n"
            r"    } else {\n"
            r"        sx[dst] = 0x80808080u;\n"
            r"        sx[dst + 1] = 0x80808080u;\n"
            r"    }",
        )
    # 3. Patch rN_argmax_kernel & rN_argmax_range_kernel for s_ptrs + branchless R==4 + packed rem
    for kname in ("imma_u3_g256_dense_rN_argmax_kernel", "imma_u3_g256_dense_rN_argmax_range_kernel"):
        kd = extract_definition(s, kname)
        if kd and "s_ptrs" not in kd[0]:
            s = _replace_in_fn(
                s, kname,
                r"(__shared__\s+uint32_t\s+sxs\s*\[\s*R\s*\*\s*8\s*\]\s*;)",
                r"\1\n    __shared__ uint64_t s_ptrs[2];",
            )
            if kname == "imma_u3_g256_dense_rN_argmax_kernel":
                s = _replace_in_fn(
                    s, kname,
                    r"rw\.s_ep\[7\]\s*=\s*row_base\s*;",
                    "rw.s_ep[7] = (row_base << 4) | rem;\n        s_ptrs[0] = reinterpret_cast<uint64_t>(x_u32);\n        s_ptrs[1] = reinterpret_cast<uint64_t>(w_meta);",
                )
                s = _replace_in_fn(
                    s, kname,
                    r"int\s+e_rbase\s*=\s*rw\.s_ep\[7\]\s*;",
                    "const int e_rb_rem = rw.s_ep[7];\n    int e_rbase = e_rb_rem >> 4;\n    int e_rem = e_rb_rem & 15;",
                )
                s = _replace_in_fn(
                    s, kname,
                    r"for\s*\(\s*int\s+ri\s*=\s*0\s*;\s*ri\s*<\s*rem\s*;\s*\+\+ri\s*\)",
                    "for (int ri = 0; ri < e_rem; ++ri)",
                )
                s = _replace_in_fn(
                    s, kname,
                    r"ri\s*\+\s*1\s*<\s*rem",
                    "ri + 1 < e_rem",
                )
                s = _replace_in_fn(
                    s, kname,
                    r"u3_stream128_u4_rN<R,\s*kRowStride>\s*\(",
                    "u3_stream128_u4_rN<R, kRowStride, !(R == 4 && !INLINE_F32)>(",
                )
            else:
                s = _replace_in_fn(
                    s, kname,
                    r"s_ep\[5\]\s*=\s*rem\s*;",
                    "s_ep[5] = rem;\n        s_ptrs[0] = reinterpret_cast<uint64_t>(x_u32);\n        s_ptrs[1] = reinterpret_cast<uint64_t>(w_meta);",
                )
                s = _replace_in_fn(
                    s, kname,
                    r"u3_stream128_u4_rN<R,\s*kRowStride>\s*\(",
                    "u3_stream128_u4_rN<R, kRowStride, (R != 4)>(",
                )
            s = _replace_in_fn(
                s, kname,
                r"const\s+uint2\s+wm\s*=\s*w_meta\s*\[",
                "const uint2* wm_p = reinterpret_cast<const uint2*>(s_ptrs[1]);\n            const uint2 wm = wm_p[",
            )
            s = _replace_in_fn(
                s, kname,
                r"u3_load_prequant_r4_tile\s*\(\s*x_u32\s*,\s*row_base\s*,\s*rem\s*,\s*step\s*\+\s*1",
                "u3_load_prequant_r4_tile(reinterpret_cast<const uint32_t*>(s_ptrs[0]), row_base, rem, step + 1",
            )
    # 4. Patch quant_h512_batch_kernel (rr, n_sh) + launchers to 128T
    qd = extract_definition(s, "imma_u4_quant_h512_batch_kernel", param_substr="int rr")
    if qd and "__launch_bounds__(128, 8)" not in qd[0]:
        new_q = """__global__ void __launch_bounds__(128, 8)
imma_u4_quant_h512_batch_kernel(const float* __restrict__ h_buf,
                                const float* __restrict__ sh_h_buf,
                                int rr, int n_sh,
                                uint32_t* __restrict__ h_u32_out,
                                float* __restrict__ h_sc_out,
                                uint32_t* __restrict__ h_su_out) {
    const int b = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const bool is_sh = (b >= rr);
    const float* src = is_sh ? (sh_h_buf + size_t(b - rr) * 512u) : (h_buf + size_t(b) * 512u);
    __shared__ float s_wmax[4];
    __shared__ uint32_t s_wsum[4];
    __shared__ U4Red128Smem s_red;
    const float4 v = reinterpret_cast<const float4*>(src)[tid];
    const float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    const float row_amax = u4_block_max_128_smem(am, s_red, s_wmax);
    uint32_t lsum = 0u;
    uint32_t packed = 0x80808080u;
    if (row_amax > 0.0f) {
        const float hinv = 127.0f / row_amax;
        packed = u4_pack4_u8(v, hinv, lsum);
    } else {
        lsum = 4u * 128u;
    }
    h_u32_out[size_t(b) * 128u + size_t(tid)] = packed;
    const uint32_t hsu = u4_block_sum_128_smem(lsum, s_red, s_wsum);
    if (tid == 0) {
        h_sc_out[b] = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
        h_su_out[b] = hsu;
    }
}"""
        idx = s.find(qd[0])
        s = s[:idx] + new_q + s[idx + len(qd[0]) :]
        for lname in ("imma_launch_moe_dedup_subr2_compute", "imma_maybe_prequant_h512_r2"):
            s = _replace_in_fn(
                s, lname,
                r"imma_u4_quant_h512_batch_kernel\s*<<<\s*unsigned\(tot_h\)\s*,\s*256\s*,",
                "imma_u4_quant_h512_batch_kernel<<<unsigned(tot_h), 128,",
            )
    # 5. Patch down_subr2 tile==1 retired sh reuse
    dd = extract_definition(s, "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel")
    if dd and "sh[tid] = a0_0" not in dd[0]:
        s = _replace_in_fn(
            s, "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel",
            r"a0_0\s*=\s*u4_reduce4_u32_smem128\s*\(\s*a0_0\s*,\s*s_red\s*\)\s*;\s*\n\s*if\s*\(\s*has1\s*\)\s*a0_1\s*=\s*u4_reduce4_u32_smem128\s*\(\s*a0_1\s*,\s*s_red\s*\)\s*;",
            "if constexpr (SERIAL_TILE) {\n"
            "                if (tile == 1) {\n"
            "                    __syncthreads();\n"
            "                    sh[tid] = a0_0;\n"
            "                    __syncthreads();\n"
            "                    if ((tid & 3) == 0) a0_0 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);\n"
            "                    if (has1) {\n"
            "                        __syncthreads();\n"
            "                        sh[tid] = a0_1;\n"
            "                        __syncthreads();\n"
            "                        if ((tid & 3) == 0) a0_1 = (sh[tid] + sh[tid + 1]) + (sh[tid + 2] + sh[tid + 3]);\n"
            "                    }\n"
            "                } else {\n"
            "                    a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);\n"
            "                    if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);\n"
            "                }\n"
            "            } else {\n"
            "                a0_0 = u4_reduce4_u32_smem128(a0_0, s_red);\n"
            "                if (has1) a0_1 = u4_reduce4_u32_smem128(a0_1, s_red);\n"
            "            }",
        )
    return s


def make_mutants() -> List[MutantCase]:
    return [
        MutantCase(
            "M01_R4_TILE_NO_ZERO_PAD",
            "R1",
            "R1_R4_TILE_MISSING_ZERO_PAD",
            lambda s: _replace_in_fn(s, "u3_load_prequant_r4_tile", r"0x80808080u", "0u"),
        ),
        MutantCase(
            "M02_RN_ARGMAX_NO_PTR_PARK",
            "R1",
            "R1_MISSING_SMEM_PTR_PARKING",
            lambda s: _replace_in_fn(
                s, "imma_u3_g256_dense_rN_argmax_kernel",
                r"__shared__\s+uint64_t\s+\w+\s*\[[^\]]+\]\s*;",
                "// ptr parking stripped",
            ),
        ),
        MutantCase(
            "M03_RN_ARGMAX_SMEM_BLOAT",
            "R1",
            "R1_SMEM_OVER_BUDGET",
            lambda s: _replace_in_fn(
                s, "imma_u3_g256_dense_rN_argmax_kernel",
                r"(__shared__\s+uint32_t\s+sxs\s*\[[^\]]+\]\s*;)",
                r"\1 __shared__ uint32_t bloat[16];",
            ),
        ),
        MutantCase(
            "M04_RN_ARGMAX_EPILOGUE_OOB_REM",
            "R2",
            "CANARY OOB WRITE",
            lambda s: _replace_in_fn(
                s, "imma_u3_g256_dense_rN_argmax_kernel",
                r"for\s*\(\s*int\s+ri\s*=\s*0\s*;\s*ri\s*<\s*(?:e_rem|rem)\s*;\s*\+\+ri\s*\)",
                "for (int ri = 0; ri < R; ++ri)",
            ),
        ),
        MutantCase(
            "M05_QUANT_H512_LAUNCHER_STILL_256",
            "R3_STATIC",
            "R3_LAUNCHER_BLOCKDIM_MISMATCH",
            lambda s: _replace_in_fn(
                s, "imma_launch_moe_dedup_subr2_compute",
                r"(imma_u4_quant_h512_batch_kernel\s*<<<\s*[^,]+,\s*)128",
                r"\g<1>256",
            ),
        ),
        MutantCase(
            "M06_QUANT_H512_SHFL_INJECT",
            "R3_STATIC",
            "R3_SHFL_FORBIDDEN",
            lambda s: _replace_in_fn(
                s, "imma_u4_quant_h512_batch_kernel",
                r"const\s+int\s+tid\s*=\s*int\s*\(\s*threadIdx\.x\s*\)\s*;",
                "const int tid = int(threadIdx.x); (void)__shfl_xor_sync(0xffffffffu, tid, 1);",
                param_substr="int rr",
            ),
        ),
        MutantCase(
            "M07_QUANT_H512_NO_ZERO_GUARD",
            "R3_LIVE",
            "0-ULP MISMATCH",
            lambda s: _replace_in_fn(
                s, "imma_u4_quant_h512_batch_kernel",
                r"if\s*\(\s*(?:row_amax|amax)\s*>\s*0\.0?f\s*\)",
                "if (true)",
                param_substr="int rr",
            ),
        ),
        MutantCase(
            "M08_QUANT_H512_WRONG_SH_OFFSET",
            "R3_LIVE",
            "0-ULP MISMATCH",
            lambda s: _replace_in_fn(
                s, "imma_u4_quant_h512_batch_kernel",
                r"sh_h_buf\s*\+\s*size_t\s*\(\s*b\s*-\s*rr\s*\)\s*\*\s*512u",
                "sh_h_buf + size_t(0) * 512u",
                param_substr="int rr",
            ),
        ),
        MutantCase(
            "M09_DOWN_SUBR2_TILE1_NO_WAR_SYNC",
            "R4_LIVE",
            "SMEM_WAR_RACE",
            lambda s: _replace_in_fn(
                s, "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel",
                r"__syncthreads\s*\(\s*\)\s*;\s*\n(\s*sh\s*\[\s*tid\s*\]\s*=\s*a0_0\s*;)",
                r"// dropped WAR sync!\n\1",
            ),
        ),
        MutantCase(
            "M10_DOWN_SUBR2_CLOBBER_TILE0_SH",
            "R4_LIVE",
            "0-ULP MISMATCH",
            lambda s: _replace_in_fn(
                s, "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel",
                r"if\s*\(\s*tile\s*==\s*1\s*\)",
                "if (tile >= 0)",
            ),
        ),
        MutantCase(
            "M11_DOWN_SUBR2_ATOMIC_INJECT",
            "R4_STATIC",
            "R4_ATOMIC_FORBIDDEN",
            lambda s: _replace_in_fn(
                s, "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel",
                r"const\s+int\s+tid\s*=\s*int\s*\(\s*threadIdx\.x\s*\)\s*;",
                "const int tid = int(threadIdx.x); atomicAdd(d_buf, 0.0f);",
            ),
        ),
        MutantCase(
            "M12_DOWN_SUBR2_EXTRA_SMEM_ARRAY",
            "R4_STATIC",
            "R4_EXTRA_SHARED_DECL",
            lambda s: _replace_in_fn(
                s, "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel",
                r"(__shared__\s+U4Red128Smem\s+s_red\s*;)",
                r"\1 __shared__ uint32_t extra_red[256];",
            ),
        ),
        MutantCase(
            "M13_DOWN_SUBR2_REVERT_TILE1_REDUCE4",
            "R4_LIVE",
            "R4 BARRIER BUDGET EXCEEDED",
            lambda s: _replace_in_fn(
                s, "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel",
                r"if\s*\(\s*tile\s*==\s*1\s*\)",
                "if (tile == 99)",
            ),
        ),
        MutantCase(
            "M14_DOWN_SUBR2_DROP_INTERCHUNK_WAR",
            "R4_LIVE",
            "SMEM_",
            lambda s: _replace_in_fn(
                s, "imma_u4_moe_decode_down_fw256_dedup_subr2_rN_inline_q512_kernel",
                r"if\s*\(\s*off\s*\+\s*kSubR\s*<\s*cnt\s*\)\s*__syncthreads\s*\(\s*\)\s*;",
                "// dropped inter-chunk WAR barrier!",
            ),
        ),
        MutantCase(
            "M15_RN_ARGMAX_INLINE_CLOBBER_SWMAX",
            "R2",
            "R2 MISMATCH",
            lambda s: _replace_in_fn(
                s, "imma_u3_g256_dense_rN_argmax_kernel",
                r"(if\s+constexpr\s*\(\s*INLINE_F32\s*\)\s*\{[^}]*if\s*\(\s*tid\s*==\s*0\s*\)\s*\{[^}]*?)rw\.s_ep\[4\]\s*=\s*b64;",
                r"\1rw.s_ep[0] = b64; rw.s_ep[4] = b64;",
            ),
        ),
        MutantCase(
            "M16_QUANT_H512_EXTRA_BARRIER",
            "R3_LIVE",
            "R3 BARRIER BUDGET EXCEEDED",
            lambda s: _replace_in_fn(
                s, "imma_u4_quant_h512_batch_kernel",
                r"(h_u32_out\s*\[[^\]]+\]\s*=\s*packed\s*;)",
                r"\1 __syncthreads();",
                param_substr="int rr",
            ),
        ),
    ]


# =============================================================================
# Section 6: unittest TestCase (Table-Driven Verification)
# =============================================================================

class TestWaveX8b1LmheadR4MoeH512(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = U4_HIP.read_text(encoding="utf-8")

    def _assert_clean(self, viols: Sequence[Violation], label: str) -> None:
        if viols:
            msg = "\n".join(f"  - [{v.rule}] {v.detail}" for v in viols)
            self.fail(f"{label} failed with {len(viols)} violation(s):\n{msg}")

    def test_r1_lmhead_r4_static_and_smem_budget(self) -> None:
        self._assert_clean(audit_r1_lmhead_r4(self.raw_src, tag="live"), ORDERED_REQS[0])

    def test_r2_lmhead_r4_256t_0ulp_partial_rows(self) -> None:
        out = build_and_run_r2_lmhead_harness(self.raw_src, tag="live")
        self.assertIn("R2_OK", out)

    def test_r3_quant_h512_128t_0shfl_0ulp(self) -> None:
        self._assert_clean(audit_r3_quant_h512_static(self.raw_src), f"{ORDERED_REQS[2]} (static)")
        out = build_and_run_r3_quant_h512_harness(self.raw_src, tag="live")
        self.assertIn("R3_OK", out)

    def test_r4_down_subr2_epilogue_reduced_barriers_0ulp(self) -> None:
        self._assert_clean(audit_r4_down_subr2_static(self.raw_src, tag="live"), f"{ORDERED_REQS[3]} (static)")
        out = build_and_run_r4_down_subr2_harness(self.raw_src, tag="live")
        self.assertIn("R4_OK", out)

    def test_r5_adversarial_single_fault_mutants(self) -> None:
        # Prefer mutating real live source once R1..R4 are green; otherwise verify full mutant kill
        # matrix against clean synthetic fixture so QA harness validity is proven even during RED phase.
        live_green = (
            not audit_r1_lmhead_r4(self.raw_src, tag="chk")
            and not audit_r3_quant_h512_static(self.raw_src)
            and not audit_r4_down_subr2_static(self.raw_src, tag="chk")
        )
        base_src = self.raw_src if live_green else build_clean_synthetic_source(self.raw_src)
        base_tag = "live_m" if live_green else "syn_m"

        # Sanity: baseline MUST pass all 4 contracts with 0 false positives!
        self._assert_clean(audit_r1_lmhead_r4(base_src, tag=f"{base_tag}_base"), "R5 baseline R1")
        self.assertIn("R2_OK", build_and_run_r2_lmhead_harness(base_src, tag=f"{base_tag}_base"))
        self._assert_clean(audit_r3_quant_h512_static(base_src), "R5 baseline R3 static")
        self.assertIn("R3_OK", build_and_run_r3_quant_h512_harness(base_src, tag=f"{base_tag}_base"))
        self._assert_clean(audit_r4_down_subr2_static(base_src, tag=f"{base_tag}_base"), "R5 baseline R4 static")
        self.assertIn("R4_OK", build_and_run_r4_down_subr2_harness(base_src, tag=f"{base_tag}_base"))

        for m in make_mutants():
            with self.subTest(mutant=m.name, mode="live" if live_green else "synthetic"):
                msrc = m.mutate(base_src)
                killed_diag = ""
                if m.target_req == "R1":
                    viols = audit_r1_lmhead_r4(msrc, tag=f"{base_tag}_{m.name}")
                    killed_diag = "\n".join(f"[{v.rule}] {v.detail}" for v in viols)
                elif m.target_req == "R2":
                    try:
                        build_and_run_r2_lmhead_harness(msrc, tag=f"{base_tag}_{m.name}")
                    except AssertionError as exc:
                        killed_diag = str(exc)
                elif m.target_req == "R3_STATIC":
                    viols = audit_r3_quant_h512_static(msrc)
                    killed_diag = "\n".join(f"[{v.rule}] {v.detail}" for v in viols)
                elif m.target_req == "R3_LIVE":
                    try:
                        build_and_run_r3_quant_h512_harness(msrc, tag=f"{base_tag}_{m.name}")
                    except AssertionError as exc:
                        killed_diag = str(exc)
                elif m.target_req == "R4_STATIC":
                    viols = audit_r4_down_subr2_static(msrc, tag=f"{base_tag}_{m.name}")
                    killed_diag = "\n".join(f"[{v.rule}] {v.detail}" for v in viols)
                elif m.target_req == "R4_LIVE":
                    try:
                        build_and_run_r4_down_subr2_harness(msrc, tag=f"{base_tag}_{m.name}")
                    except AssertionError as exc:
                        killed_diag = str(exc)
                else:
                    self.fail(f"Unknown target_req {m.target_req}")

                self.assertTrue(
                    killed_diag,
                    f"SURVIVED MUTANT {m.name} (expected `{m.expected_token}`)!",
                )
                self.assertIn(
                    m.expected_token,
                    killed_diag,
                    f"Mutant {m.name} killed by wrong diagnostic:\n{killed_diag}",
                )


if __name__ == "__main__":
    unittest.main()
