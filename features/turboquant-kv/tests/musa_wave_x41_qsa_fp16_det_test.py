#!/usr/bin/env python3
"""Adversarial QA TDD Suite (Algorithm G + Constrained Combinatorial Testing) for Wave X41-A:
QSA FP16 MUSA Graph Determinism Root-Cause Fix + ScratchPool Capture Fail-Closed Hardening.

Target production files (read-only audit; QA never modifies production sources):
  - features/turboquant-kv/src/qsa_fp16_musa.hip
  - cmake/musa/musa_gemm_fallback.cu

Ordered Requirements (N = 5, preserving precedence and dependency):
  R1  R1_IN_KERNEL_LOOP_FREE_AND_BARRIER
      - `fp16_reduce16_sum_strided<int Stride>(const float* base, int count)` MUST be loop-free
        (zero `for`/`while`/`do`/`goto` loops in both MUSA and non-MUSA views) to avoid the mp_21
        divergent-loop `BR_ANYP0T` erratum, and MUST produce bit-exact 0-ULP sequential left-fold
        accumulation (`s = 0.0f; for i=0..count-1: s += base[i*Stride]`) for every `count in [0..16]`
        with zero out-of-bounds reads (including `count == 0` with `base == nullptr`).
      - `ov_fp16_scan_core` MUST place an explicit `__syncthreads();` immediately after the
        `if (tid < 8)` block updating `sm.s_ts[tid].y` and strictly before the V-phase `vbuf` load,
        eliminating Warp 0 vs Warps 1..3 concurrent SMEM execution on mp_21.
      - Hardware redlines preserved: zero `__shfl*`, zero `atomic*`, `sizeof(Fp16ScanSmem) <= 2960`.
  R2  R2_SPLIT_OUTER_CTA_BIJECTION_AND_HOST_GRID_PRESERVED
      - Host kernel launches in `attend_fp16_dense_musa`, `attend_fp16_selected_musa`, and
        `attend_fp16_seqs_musa` MUST preserve their existing `dim3(kv_heads, splits/max_sp, n/chunk*max_tok)`
        grid dimensions (100% compatible with Wave X11-B / X35-A dispatch locks).
      - Device helper `fp16_decode_split_outer_cta(int& kh, int& split, int& z)` MUST bijectively
        decode linear `cta = bx + gx * (by + gy * bz)` into:
          `z = cta % gz; rem = cta / gz; kh = rem % gx; split = rem / gx;`
        so for `dim3(2, 32, 4)` (256 CTAs), Wave 0 (`cta in [0..127]`) is strictly `split in [0..15]`
        and Wave 1 (`cta in [128..255]`) is strictly `split in [16..31]` (short tail `sp29/sp30`
        never enters Wave 0 and never triggers same-MP Wave-1 dynamic replacement).
      - All 5 scan kernels (`ov_fp16_dense_window_kernel`, `ov_fp16_selected_kernel`,
        `ov_fp16_seqs4_scan_kernel`, `ov_fp16_seqs8_scan_kernel`, `ov_fp16_seqs4_scan_2cta_kernel`)
        MUST decode `(kh, split, t/r/z)` via `fp16_decode_split_outer_cta`.
  R3  R3_FAIL_CLOSED_2CTA_ENV_AND_DISPATCH
      - `qsa_fp16_scan_2cta_enabled()` reads `HERD_MUSA_QSA_FP16_SCAN_2CTA`:
        unset / "" / "0" -> `false`; "1" -> `true`; any invalid string logs variable name to
        `stderr` and calls `std::abort()`.
      - Alias kernel `ov_fp16_seqs4_scan_2cta_kernel<bool DirectSplit1>` with `__launch_bounds__(128, 2)`
        and identical 0-ULP behavior + split-outer CTA decode.
      - `attend_fp16_seqs_musa` dispatches `ov_fp16_seqs4_scan_2cta_kernel<true/false>` when
        `qsa_fp16_scan_2cta_enabled()` is true (preserving grid dimensions and leaving direct1/seqs8 intact).
  R4  R4_SCRATCH_POOL_CAPTURE_FAIL_CLOSED
      - In `herd_musa_gemm_strided_f16_fallback` (`cmake/musa/musa_gemm_fallback.cu`), as soon as
        the ScratchPool section is entered under `capturing == true` (cold OR hot pool, same OR
        cross stream, Active OR Invalidated), it MUST immediately release the lock and return
        `MUBLAS_STATUS_NOT_IMPLEMENTED` with 0 `musaStreamSynchronize`, 0 `musaMalloc`/`musaFree`,
        0 event ops, 0 kernel launches, 0 GEMM calls, 0 pool state mutation, and 0 lock leaks;
        zero-scratch `small-N` path and non-capturing paths remain fully operational.
  R5  R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS
      - 17 single-fault mutants (7 static + 10 live-compiled dynamic, including real 128-fiber
        missing-barrier and swapped-arg executions and ScratchPool hot-pool/lock-leak executions) 100% killed.

Run:
  python3 -m unittest -v features/turboquant-kv/tests/musa_wave_x41_qsa_fp16_det_test.py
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
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP_PATH = ROOT / "features/turboquant-kv/src/qsa_fp16_musa.hip"
HPP_PATH = ROOT / "features/turboquant-kv/include/qsa_fp16_musa.hpp"
FALLBACK_PATH = ROOT / "cmake/musa/musa_gemm_fallback.cu"
CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x41_qsa_fp16_det_cache"

ENV_2CTA = "HERD_MUSA_QSA_FP16_SCAN_2CTA"
ENV_DIRECT1 = "HERD_MUSA_QSA_FP16_DIRECT1_MAX"
ENV_SEQS8 = "HERD_MUSA_QSA_FP16_SEQS8"
ENV_STEP64 = "HERD_MUSA_QSA_SEQS_STEP64"
ENV_SPLIT_STEP = "HERD_MUSA_QSA_SPLIT_STEP"

SCAN_KERNELS: Tuple[str, ...] = (
    "ov_fp16_dense_window_kernel",
    "ov_fp16_selected_kernel",
    "ov_fp16_seqs4_scan_kernel",
    "ov_fp16_seqs8_scan_kernel",
    "ov_fp16_seqs4_scan_2cta_kernel",
)


# ===========================================================================
# 1. Lexical Comment Stripper, Preprocessor Evaluator & Function Extractor
# ===========================================================================

def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        elif c in ('"', "'"):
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
        else:
            out.append(c)
            i += 1
    return "".join(out)


def eval_preprocessor(src: str, defined: Dict[str, int]) -> str:
    """Evaluate simple #if / #ifdef / #ifndef / #elif / #else / #endif blocks."""
    def eval_expr(expr: str) -> bool:
        e = expr.strip()
        e = re.sub(
            r"defined\s*\(\s*(\w+)\s*\)|defined\s+(\w+)",
            lambda m: "1" if (m.group(1) or m.group(2)) in defined else "0",
            e,
        )
        e = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(defined.get(m.group(1), 0)), e)
        e = e.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
        try:
            return bool(eval(e, {"__builtins__": {}}, {}))
        except Exception:
            return False

    out: List[str] = []
    # Stack entries: [parent_active, branch_taken, current_active]
    stack: List[List[bool]] = []
    for ln in src.splitlines(keepends=True):
        s = ln.lstrip()
        if s.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent = all(f[2] for f in stack)
                if kw == "ifdef":
                    cond = rest.split()[0] in defined if rest else False
                    stack.append([parent, cond, parent and cond])
                elif kw == "ifndef":
                    cond = (rest.split()[0] not in defined) if rest else True
                    stack.append([parent, cond, parent and cond])
                elif kw == "if":
                    cond = eval_expr(rest)
                    stack.append([parent, cond, parent and cond])
                elif kw == "elif" and stack:
                    top = stack[-1]
                    if top[0] and not top[1]:
                        cond = eval_expr(rest)
                        top[1] = cond
                        top[2] = cond
                    else:
                        top[2] = False
                elif kw == "else" and stack:
                    top = stack[-1]
                    top[2] = top[0] and not top[1]
                    top[1] = True
                elif kw == "endif" and stack:
                    stack.pop()
                out.append("\n")
                continue
        if all(f[2] for f in stack):
            out.append(ln)
        else:
            out.append("\n")
    return "".join(out)


def _match_delim(code: str, open_pos: int, op: str, cl: str) -> int:
    depth = 0
    in_str: Optional[str] = None
    i = open_pos
    n = len(code)
    while i < n:
        c = code[i]
        if in_str:
            if c == "\\":
                i += 2
                continue
            if c == in_str:
                in_str = None
            i += 1
            continue
        if c in ('"', "'"):
            in_str = c
        elif c == op:
            depth += 1
        elif c == cl:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_span(clean_src: str, name: str) -> Optional[Tuple[int, int, int]]:
    """Return (start, open_brace, end_exclusive) for function definition `name`."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean_src):
        # Skip calls or member access (`.` / `->` / `::` before name unless `namespace::name` def).
        pre = clean_src[max(0, m.start() - 3) : m.start()]
        if pre.endswith(".") or pre.endswith("->"):
            continue
        lp = m.end() - 1
        rp = _match_delim(clean_src, lp, "(", ")")
        if rp < 0:
            continue
        # Scan qualifiers (`noexcept`, `const`, trailing return) until `{` or `;`.
        j = rp + 1
        while j < len(clean_src) and clean_src[j] in " \t\r\n":
            j += 1
        # Allow `noexcept`, `const`, `-> ret_type`
        while j < len(clean_src):
            rem = clean_src[j:]
            qm = re.match(r"(?:noexcept(?:\s*\([^)]*\))?|const|override|final|->\s*[A-Za-z0-9_:*&<>\s]+?)\s*(?=[{;])", rem)
            if qm:
                j += qm.end()
                continue
            break
        if j >= len(clean_src) or clean_src[j] != "{":
            continue
        # Ensure it's a function definition (preceded by return type/decl, not `if`/`else`/`return`).
        # Walk backwards to start of declaration (previous `;`, `}`, `#` directive line, or start of file).
        line_start = m.start()
        depth_angle = 0
        k = m.start() - 1
        while k >= 0:
            ch = clean_src[k]
            if ch == ">":
                depth_angle += 1
            elif ch == "<" and depth_angle > 0:
                depth_angle -= 1
            elif depth_angle == 0 and ch in ";{}":
                line_start = k + 1
                break
            k -= 1
        else:
            line_start = 0
        header = clean_src[line_start : m.start()].strip()
        if not header or re.search(r"\b(?:return|if|else|switch|while|for|case|sizeof)\b", header):
            continue
        # Include preceding `#`? No, strip leading blank lines/preprocessor leftovers.
        # Walk forward past leading whitespace to real declaration start.
        start = line_start
        while start < m.start() and clean_src[start] in " \t\r\n":
            start += 1
        # If there's a preprocessor line inside [start, m.start()], advance past the last `#...` line.
        hdr_slice = clean_src[start : m.start()]
        last_pp = hdr_slice.rfind("\n#")
        if last_pp >= 0:
            nl = hdr_slice.find("\n", last_pp + 1)
            if nl >= 0:
                start += nl + 1
                while start < m.start() and clean_src[start] in " \t\r\n":
                    start += 1
        elif hdr_slice.startswith("#"):
            nl = hdr_slice.find("\n")
            if nl >= 0:
                start += nl + 1
                while start < m.start() and clean_src[start] in " \t\r\n":
                    start += 1
        rb = _match_delim(clean_src, j, "{", "}")
        if rb < 0:
            continue
        return (start, j, rb + 1)
    return None


def extract_function(clean_src: str, name: str) -> Optional[str]:
    sp = extract_function_span(clean_src, name)
    return clean_src[sp[0] : sp[2]] if sp else None


def extract_function_body(clean_src: str, name: str) -> Optional[str]:
    sp = extract_function_span(clean_src, name)
    return clean_src[sp[1] + 1 : sp[2] - 1] if sp else None


def extract_struct(clean_src: str, name: str, include_static_assert: bool = True) -> Optional[str]:
    m = re.search(rf"\bstruct\s+{re.escape(name)}\s*\{{", clean_src)
    if not m:
        return None
    lb = clean_src.find("{", m.start())
    rb = _match_delim(clean_src, lb, "{", "}")
    if rb < 0:
        return None
    semi = clean_src.find(";", rb)
    if semi < 0:
        return None
    end = semi + 1
    if include_static_assert:
        tail = clean_src[end:]
        sm = re.match(r"\s*(static_assert\s*\([^;]+\)\s*;)", tail)
        if sm:
            end += sm.end()
    return clean_src[m.start() : end]


def rewrite_triple_chevron(code: str, rewriter) -> str:
    """Replace `callee<tmpl><<<grid, block, shmem, st>>>(args)` using `rewriter(callee, tmpl, cfg, args)`."""
    out: List[str] = []
    pos = 0
    n = len(code)
    while True:
        idx = code.find("<<<", pos)
        if idx < 0:
            out.append(code[pos:])
            break
        # Find closing `>>>`
        end_cfg = code.find(">>>", idx + 3)
        if end_cfg < 0:
            out.append(code[pos:])
            break
        cfg = code[idx + 3 : end_cfg].strip()
        # Find call `(...)` after `>>>`
        lp = end_cfg + 3
        while lp < n and code[lp] in " \t\r\n":
            lp += 1
        if lp >= n or code[lp] != "(":
            out.append(code[pos : end_cfg + 3])
            pos = end_cfg + 3
            continue
        rp = _match_delim(code, lp, "(", ")")
        if rp < 0:
            out.append(code[pos : end_cfg + 3])
            pos = end_cfg + 3
            continue
        args = code[lp + 1 : rp]
        # Walk backwards from `idx` for optional `<tmpl>` and identifier
        k = idx - 1
        while k >= pos and code[k] in " \t\r\n":
            k -= 1
        tmpl = ""
        if k >= pos and code[k] == ">":
            depth = 0
            t_end = k
            while k >= pos:
                if code[k] == ">":
                    depth += 1
                elif code[k] == "<":
                    depth -= 1
                    if depth == 0:
                        tmpl = code[k + 1 : t_end].strip()
                        k -= 1
                        break
                k -= 1
        while k >= pos and code[k] in " \t\r\n":
            k -= 1
        id_end = k + 1
        while k >= pos and (code[k].isalnum() or code[k] in "_:"):
            k -= 1
        id_start = k + 1
        callee = code[id_start:id_end]
        out.append(code[pos:id_start])
        out.append(rewriter(callee, tmpl, cfg, args))
        pos = rp + 1
    return "".join(out)


def compile_cpp20(code: str, tag: str) -> pathlib.Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    src_p = CACHE_DIR / f"{tag}_{digest}.cpp"
    exe_p = CACHE_DIR / f"{tag}_{digest}.bin"
    if not exe_p.exists():
        src_p.write_text(code, encoding="utf-8")
        cmd = [
            "g++",
            "-std=c++20",
            "-O2",
            "-fno-strict-aliasing",
            "-fno-omit-frame-pointer",
            "-Wall",
            "-Wextra",
            "-Wno-unused-function",
            "-Wno-unused-parameter",
            "-Wno-deprecated-declarations",
            "-Wno-unknown-pragmas",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            str(src_p),
            "-o",
            str(exe_p),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise AssertionError(
                f"C++20 UBSan compilation failed ({tag}):\n"
                f"STDOUT:\n{res.stdout[-1500:]}\nSTDERR:\n{res.stderr[-2500:]}"
            )
    return exe_p


# ===========================================================================
# 2. Static Contract Auditor (R1 + R2 + R3 + R4, Rule-ID-tagged)
# ===========================================================================

def _has_direct_blockidx_decode(body: str) -> bool:
    """Detect raw `kh = int(blockIdx.x)` / `split = int(blockIdx.y)` bypassing split-outer CTA decode."""
    if re.search(r"\bkh\s*=\s*(?:int\s*\(\s*)?blockIdx\.x\b", body):
        return True
    if re.search(r"\bsplit\s*=\s*(?:int\s*\(\s*)?blockIdx\.y\b", body):
        return True
    return False


def _kernel_calls_decode_cta(clean_hip: str, kernel_name: str) -> Tuple[bool, bool]:
    """Return (calls_fp16_decode_split_outer_cta, has_direct_blockidx_bypass), following 1-hop local helpers."""
    body = extract_function_body(clean_hip, kernel_name)
    if body is None:
        return (False, False)
    if _has_direct_blockidx_decode(body):
        return ("fp16_decode_split_outer_cta" in body, True)
    if "fp16_decode_split_outer_cta" in body:
        return (True, False)
    # Allow DRY delegation to a local `__device__` helper (`ov_fp16_*` / `fp16_*`)
    for hm in re.finditer(r"\b((?:ov_)?fp16_[A-Za-z0-9_]+)\s*(?:<[^>]*>)?\s*\(", body):
        hname = hm.group(1)
        if hname == "ov_fp16_scan_core":
            continue
        hbody = extract_function_body(clean_hip, hname)
        if hbody is not None:
            if _has_direct_blockidx_decode(hbody):
                return (False, True)
            if "fp16_decode_split_outer_cta" in hbody:
                return (True, False)
    return (False, False)


def audit_static(hip_src: str, fallback_src: str) -> List[str]:
    errs: List[str] = []
    clean_hip = strip_comments(hip_src)
    clean_fb = strip_comments(fallback_src)

    musa_hip = eval_preprocessor(
        clean_hip, {"__MUSA_BUILD__": 1, "__MUSACC__": 1, "__MUSA_ARCH__": 210}
    )
    host_hip = eval_preprocessor(clean_hip, {})

    # ---- R1: Loop-free fp16_reduce16_sum_strided + explicit post-sum __syncthreads + redlines ----
    for view_name, view in (("musa", musa_hip), ("non_musa", host_hip)):
        r16_body = extract_function_body(view, "fp16_reduce16_sum_strided")
        if r16_body is None:
            errs.append(f"R1_REDUCE16_MISSING: fp16_reduce16_sum_strided missing in {view_name} view")
        else:
            if re.search(r"\b(?:for|while|do|goto)\b", r16_body):
                errs.append(
                    f"R1_REDUCE16_NO_LOOP: fp16_reduce16_sum_strided contains loop/goto in {view_name} view"
                )

    scan_core = extract_function_body(musa_hip, "ov_fp16_scan_core")
    if scan_core is None:
        errs.append("R1_SCAN_CORE_MISSING: ov_fp16_scan_core not found")
    else:
        m_sum = re.search(r"fp16_reduce16_sum_strided\s*<\s*8\s*>", scan_core)
        m_vphase = re.search(r"sm\.stage\.v_phase\.vbuf\b", scan_core)
        if not m_sum or not m_vphase or m_sum.start() >= m_vphase.start():
            errs.append("R1_SCAN_CORE_POST_SUM_SYNC: cannot locate softmax sum before V-phase vbuf")
        else:
            # Find end of the `if (tid < 8) { ... }` block that encloses m_sum.
            if_pos = scan_core.rfind("if", 0, m_sum.start())
            lb = scan_core.find("{", if_pos) if if_pos >= 0 else -1
            rb = _match_delim(scan_core, lb, "{", "}") if lb >= 0 else -1
            if rb < 0 or rb >= m_vphase.start():
                errs.append("R1_SCAN_CORE_POST_SUM_SYNC: malformed if (tid < 8) block around softmax sum")
            else:
                between = scan_core[rb + 1 : m_vphase.start()]
                # Must have an explicit convergent __syncthreads() BEFORE entering V-phase loop `for (int q`.
                m_vloop = re.search(r"\bfor\s*\(", between)
                pre_vloop = between[: m_vloop.start()] if m_vloop else between
                if not re.search(r"\b__syncthreads\s*\(\s*\)\s*;", pre_vloop):
                    errs.append(
                        "R1_SCAN_CORE_POST_SUM_SYNC: missing convergent __syncthreads() between "
                        "if (tid < 8) softmax sum update and V-phase loop"
                    )

    if re.search(r"\b__shfl(?:_xor|_down|_up)?(?:_sync)?\s*\(", musa_hip):
        errs.append("R1_NO_SHFL_ATOMIC_SMEM: forbidden __shfl* found in MUSA view")
    if re.search(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(", musa_hip):
        errs.append("R1_NO_SHFL_ATOMIC_SMEM: forbidden atomic* found in MUSA view")
    if not re.search(r"static_assert\s*\(\s*sizeof\s*\(\s*Fp16ScanSmem\s*\)\s*<=\s*2960u?", musa_hip):
        errs.append("R1_NO_SHFL_ATOMIC_SMEM: Fp16ScanSmem <= 2960u static_assert missing")

    # ---- R2: fp16_decode_split_outer_cta + all 5 scan kernels + host grid preserved ----
    dec_body = extract_function_body(clean_hip, "fp16_decode_split_outer_cta")
    if dec_body is None:
        errs.append("R2_DECODE_HELPER_MISSING: fp16_decode_split_outer_cta not defined")
    else:
        for req_tok in ("gridDim.x", "gridDim.y", "gridDim.z", "blockIdx.x", "blockIdx.y", "blockIdx.z"):
            if req_tok not in dec_body:
                errs.append(f"R2_DECODE_HELPER_FORMULA: fp16_decode_split_outer_cta missing {req_tok}")

    for kname in SCAN_KERNELS:
        if extract_function(clean_hip, kname) is None:
            errs.append(f"R2_KERNEL_MISSING: scan kernel {kname} not defined")
            continue
        calls_dec, bypass = _kernel_calls_decode_cta(clean_hip, kname)
        if not calls_dec or bypass:
            errs.append(
                f"R2_KERNEL_DECODE_CALL: {kname} must decode CTA via fp16_decode_split_outer_cta "
                f"(calls_dec={calls_dec}, direct_blockIdx_bypass={bypass})"
            )

    def _split_top_commas(expr: str) -> List[str]:
        parts: List[str] = []
        depth = 0
        start = 0
        for idx, ch in enumerate(expr):
            if ch in "([{<":
                depth += 1
            elif ch in ")]}>":
                depth -= 1
            elif ch == "," and depth == 0:
                parts.append(expr[start:idx].strip())
                start = idx + 1
        parts.append(expr[start:].strip())
        return parts

    # Check host launch grids remain strictly dim3(kv_heads, splits/max_sp/1, n/chunk*max_tok)
    for host_fn in ("attend_fp16_dense_musa", "attend_fp16_selected_musa", "attend_fp16_seqs_musa"):
        hbody = extract_function_body(clean_hip, host_fn)
        if hbody is None:
            errs.append(f"R2_HOST_GRID_PRESERVED: missing host launcher {host_fn}")
            continue
        found_scan_launch = False
        for kname in SCAN_KERNELS:
            for lm in re.finditer(rf"\b{re.escape(kname)}\s*<[^>]+>\s*<<<", hbody):
                end_cfg = hbody.find(">>>", lm.end())
                if end_cfg < 0:
                    continue
                found_scan_launch = True
                cfg = hbody[lm.end() : end_cfg]
                dm = re.search(r"\bdim3\s*\(", cfg)
                if not dm:
                    # Also allow local `const dim3 grid(unsigned(kv_heads), ...)` passed as first arg
                    first_arg = _split_top_commas(cfg)[0]
                    vm = re.search(rf"\bdim3\s+{re.escape(first_arg)}\s*(?:\(|=\s*dim3\s*\()", hbody[: lm.start()])
                    if vm:
                        lp = hbody.find("(", vm.start())
                        rp = _match_delim(hbody, lp, "(", ")")
                        inner = hbody[lp + 1 : rp] if rp > lp else ""
                    else:
                        errs.append(f"R2_HOST_GRID_PRESERVED: {host_fn}->{kname} missing dim3 grid")
                        continue
                else:
                    lp = dm.end() - 1
                    rp = _match_delim(cfg, lp, "(", ")")
                    if rp < 0:
                        errs.append(f"R2_HOST_GRID_PRESERVED: {host_fn}->{kname} unmatched dim3(")
                        continue
                    inner = cfg[lp + 1 : rp]
                dims = _split_top_commas(inner)
                if len(dims) != 3:
                    errs.append(
                        f"R2_HOST_GRID_PRESERVED: {host_fn}->{kname} expected 3D grid, got {dims!r}"
                    )
                    continue
                if "kv_heads" not in dims[0]:
                    errs.append(
                        f"R2_HOST_GRID_PRESERVED: {host_fn}->{kname} mutated grid x-axis: {dims!r}"
                    )
                if "kv_heads" in dims[1] or "kv_heads" in dims[2]:
                    errs.append(
                        f"R2_HOST_GRID_PRESERVED: {host_fn}->{kname} moved kv_heads out of x-axis: {dims!r}"
                    )
                if "splits" in dims[2] or "max_sp" in dims[2]:
                    errs.append(
                        f"R2_HOST_GRID_PRESERVED: {host_fn}->{kname} moved splits/max_sp into z-axis: {dims!r}"
                    )
        if not found_scan_launch:
            errs.append(f"R2_HOST_GRID_PRESERVED: no scan kernel launch found in {host_fn}")

    # ---- R3: qsa_fp16_scan_2cta_enabled + 2CTA kernel __launch_bounds__(128, 2) + host wiring ----
    env_fn = extract_function(clean_hip, "qsa_fp16_scan_2cta_enabled")
    if env_fn is None:
        errs.append("R3_ENV_2CTA_MISSING: qsa_fp16_scan_2cta_enabled() not defined")
    else:
        if f'"{ENV_2CTA}"' not in env_fn:
            errs.append(f"R3_ENV_2CTA_STDERR_ABORT: qsa_fp16_scan_2cta_enabled missing {ENV_2CTA}")
        if "stderr" not in env_fn or "abort" not in env_fn:
            errs.append("R3_ENV_2CTA_STDERR_ABORT: qsa_fp16_scan_2cta_enabled must log stderr and abort()")
        if env_fn.count(ENV_2CTA) < 2:
            errs.append(
                f"R3_ENV_2CTA_STDERR_ABORT: stderr diagnostic must name {ENV_2CTA} (found <2 occurrences)"
            )

    k2cta = extract_function(clean_hip, "ov_fp16_seqs4_scan_2cta_kernel")
    if k2cta is None:
        errs.append("R3_2CTA_KERNEL_MISSING: ov_fp16_seqs4_scan_2cta_kernel not defined")
    else:
        if not re.search(r"__launch_bounds__\s*\(\s*128\s*,\s*2\s*\)", k2cta):
            errs.append("R3_2CTA_LAUNCH_BOUNDS: ov_fp16_seqs4_scan_2cta_kernel must use __launch_bounds__(128, 2)")

    seqs_body = extract_function_body(clean_hip, "attend_fp16_seqs_musa")
    if seqs_body is None:
        errs.append("R3_2CTA_HOST_DISPATCH: attend_fp16_seqs_musa not found")
    else:
        if "qsa_fp16_scan_2cta_enabled" not in seqs_body:
            errs.append("R3_2CTA_HOST_DISPATCH: attend_fp16_seqs_musa does not consult qsa_fp16_scan_2cta_enabled()")
        if "ov_fp16_seqs4_scan_2cta_kernel<true>" not in seqs_body:
            errs.append("R3_2CTA_HOST_DISPATCH: attend_fp16_seqs_musa missing ov_fp16_seqs4_scan_2cta_kernel<true>")
        if "ov_fp16_seqs4_scan_2cta_kernel<false>" not in seqs_body:
            errs.append("R3_2CTA_HOST_DISPATCH: attend_fp16_seqs_musa missing ov_fp16_seqs4_scan_2cta_kernel<false>")

    # ---- R4: musa_gemm_fallback.cu ScratchPool capture fail-closed ----
    fb_body = extract_function_body(clean_fb, "herd_musa_gemm_strided_f16_fallback")
    if fb_body is None:
        errs.append("R4_FALLBACK_CAPTURE_GUARD: herd_musa_gemm_strided_f16_fallback not found")
    else:
        m_acq = re.search(r"\bpool\.acquire\s*\(\s*\)\s*;", fb_body)
        m_cap_decl = re.search(r"\bconst\s+bool\s+capturing\b", fb_body)
        m_bytes = re.search(r"\bif\s*\(\s*pool\.bytes\s*<\s*need_bytes\s*\)", fb_body)
        m_ev = re.search(r"\bmusaEventCreateWithFlags\b", fb_body)
        m_sync = re.search(r"\bmusaStreamSynchronize\b", fb_body)
        if not (m_acq and m_cap_decl and m_bytes):
            errs.append("R4_FALLBACK_CAPTURE_GUARD: missing pool.acquire / capturing / pool.bytes check")
        else:
            # Find earliest forbidden side effect after capturing is computed
            earliest_op = min(
                p for p in (m_bytes.start(), m_ev.start() if m_ev else len(fb_body), m_sync.start() if m_sync else len(fb_body))
            )
            window = fb_body[m_cap_decl.end() : earliest_op]
            # Look for unconditional `if (capturing)` guard returning MUBLAS_STATUS_NOT_IMPLEMENTED
            m_guard = re.search(r"\bif\s*\(\s*capturing\s*\)", window)
            if not m_guard:
                errs.append(
                    "R4_FALLBACK_CAPTURE_GUARD: missing early `if (capturing)` fail-closed guard "
                    "before pool.bytes / musaEventCreateWithFlags / musaStreamSynchronize"
                )
            else:
                after_cond = window[m_guard.end() :]
                lb = after_cond.find("{")
                if lb >= 0 and lb < 8:
                    rb = _match_delim(after_cond, lb, "{", "}")
                    g_body = after_cond[lb + 1 : rb] if rb >= 0 else ""
                else:
                    semi = after_cond.find(";")
                    g_body = after_cond[: semi + 1] if semi >= 0 else ""
                if "MUBLAS_STATUS_NOT_IMPLEMENTED" not in g_body:
                    errs.append(
                        "R4_FALLBACK_CAPTURE_GUARD: early `if (capturing)` guard must return MUBLAS_STATUS_NOT_IMPLEMENTED"
                    )
                guard_abs = m_cap_decl.end() + m_guard.start()
                if guard_abs > m_acq.start() and "pool.release()" not in g_body:
                    errs.append(
                        "R4_FALLBACK_CAPTURE_GUARD: early `if (capturing)` after pool.acquire() must call pool.release()"
                    )

    return errs


# ===========================================================================
# 3. C++20 UBSan Test Harness Builders (100% live-extracted source)
# ===========================================================================

CPP_COMMON_FP16_PRELUDE = r"""
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define __shared__
#define __launch_bounds__(...)

using std::min;
using std::max;
using std::isfinite;
using std::fmaxf;
using std::fabsf;
using std::fmaf;
using std::expf;

struct dim3 {
    unsigned int x = 1, y = 1, z = 1;
    constexpr dim3() = default;
    constexpr dim3(unsigned int ax, unsigned int ay = 1, unsigned int az = 1) : x(ax), y(ay), z(az) {}
};

struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct __half { uint16_t raw; };
struct alignas(4) __half2 { uint16_t x, y; };

static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

static inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t s = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            out = s | ((e + 127 - 15) << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline uint16_t f32_to_fp16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint16_t s = uint16_t((u >> 16) & 0x8000u);
    int e = int((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x007FFFFFu;
    if (((u >> 23) & 0xFFu) == 0xFFu) {
        if (m == 0) return uint16_t(s | 0x7C00u);
        return uint16_t(s | 0x7E00u | uint16_t(m >> 13));
    }
    if (e <= 0) {
        if (e < -10) return s;
        m |= 0x00800000u;
        uint32_t shift = uint32_t(14 - e);
        uint32_t half_ulp = 1u << (shift - 1);
        uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t q = m >> shift;
        if (rem > half_ulp || (rem == half_ulp && (q & 1u))) ++q;
        return uint16_t(s | q);
    }
    if (e >= 31) return uint16_t(s | 0x7C00u);
    uint32_t rem = m & 0x1FFFu;
    uint32_t q = m >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        ++q;
        if (q == 0x0400u) { q = 0; ++e; if (e >= 31) return uint16_t(s | 0x7C00u); }
    }
    return uint16_t(s | (uint32_t(e) << 10) | q);
}

static inline float2 __half22float2(__half2 v) {
    return {fp16_bits_to_f32(v.x), fp16_bits_to_f32(v.y)};
}

static inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

static inline float fp16_expf(float x) { return std::exp(x); }
static inline float fp16_rcpf(float x) { return 1.0f / x; }
static inline float fp16_sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline int fp16_float2int_rn(float x) { return int(std::rintf(x)); }

struct GuardedBuf {
    void* base = nullptr;
    size_t map_len = 0;
    size_t page_sz = 0;
    uint8_t* user_lo = nullptr;
    uint8_t* user_hi = nullptr;

    void alloc(size_t bytes, size_t align_hi = 16) {
        page_sz = size_t(::sysconf(_SC_PAGESIZE));
        const size_t data_pages = (bytes + page_sz - 1) / page_sz;
        const size_t n_pages = (data_pages > 0 ? data_pages : 1) + 2;
        map_len = n_pages * page_sz;
        base = ::mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) { std::perror("mmap"); std::abort(); }
        if (::mprotect(base, page_sz, PROT_NONE) != 0) { std::perror("mprotect lo"); std::abort(); }
        uint8_t* hi_guard = static_cast<uint8_t*>(base) + (n_pages - 1) * page_sz;
        if (::mprotect(hi_guard, page_sz, PROT_NONE) != 0) { std::perror("mprotect hi"); std::abort(); }
        user_lo = static_cast<uint8_t*>(base) + page_sz;
        size_t padded = (bytes + align_hi - 1) & ~(align_hi - 1);
        user_hi = hi_guard - padded;
    }

    ~GuardedBuf() {
        if (base && base != MAP_FAILED) ::munmap(base, map_len);
    }
};
"""


def build_reduce16_test_cpp(hip_src: str) -> str:
    clean = strip_comments(hip_src)
    host_view = eval_preprocessor(clean, {})
    fn_code = extract_function(host_view, "fp16_reduce16_sum_strided")
    if fn_code is None:
        raise AssertionError("R1_REDUCE16_MISSING: cannot extract fp16_reduce16_sum_strided")
    return CPP_COMMON_FP16_PRELUDE + "\n" + fn_code + r"""

template <int Stride>
static float ref_seq_sum(const float* base, int count) {
    float s = 0.0f;
    for (int i = 0; i < count; ++i) s += base[i * Stride];
    return s;
}

static void fill_pattern(std::vector<float>& vals, int pat) {
    vals.assign(16, 0.0f);
    switch (pat) {
        case 0: // Non-associative catastrophic cancellation: sequential != tree!
            vals = {16777216.0f, 1.0f, -16777216.0f, 0.5f, 8388608.0f, 0.25f, -8388608.0f, 0.125f,
                    16777216.0f, 0.75f, -16777216.0f, 0.0625f, 33554432.0f, 2.0f, -33554432.0f, 0.03125f};
            break;
        case 1: // Non-associative epsilon absorption: ((1.0 + eps) + eps) ... != (1.0 + 15*eps)
            vals[0] = 1.0f;
            for (int i = 1; i < 16; ++i) vals[i] = 5.9604645e-8f; // 0.5 ULP of 1.0f
            break;
        case 2: // All -0.0f: tests sign-bit preservation (0.0f + -0.0f == +0.0f)
            for (int i = 0; i < 16; ++i) vals[i] = -0.0f;
            break;
        case 3: // Subnormal FLT_TRUE_MIN + mixed signs
            for (int i = 0; i < 16; ++i) {
                float sub = std::numeric_limits<float>::denorm_min() * float(i + 1);
                vals[i] = (i & 1) ? -sub : sub;
            }
            break;
        case 4: // Alternating large/tiny + exact rounding boundary
            for (int i = 0; i < 16; ++i) {
                vals[i] = (i % 3 == 0) ? 1024.0f : ((i % 3 == 1) ? -1024.0f + 1e-4f * float(i) : 3.1415927e-5f * float(i + 1));
            }
            break;
        default: // Realistic softmax weights in (0, 1] with sharp decay
            for (int i = 0; i < 16; ++i) vals[i] = std::exp(-0.37f * float(i)) * ((i == 8) ? 0.99999994f : 1.0f);
            break;
    }
}

template <int Stride>
static void run_stride_suite() {
    // count == 0 MUST NOT dereference base (nullptr AND PROT_NONE pointer!)
    {
        float z0 = fp16_reduce16_sum_strided<Stride>(nullptr, 0);
        if (f32_bits(z0) != f32_bits(0.0f)) {
            std::fprintf(stderr, "FAIL stride=%d count=0 nullptr got bits=0x%08x\n", Stride, f32_bits(z0));
            std::exit(11);
        }
        GuardedBuf gb;
        gb.alloc(16, 4);
        const float* prot_ptr = reinterpret_cast<const float*>(static_cast<const uint8_t*>(gb.base));
        float z1 = fp16_reduce16_sum_strided<Stride>(prot_ptr, 0);
        if (f32_bits(z1) != f32_bits(0.0f)) {
            std::fprintf(stderr, "FAIL stride=%d count=0 prot_ptr got bits=0x%08x\n", Stride, f32_bits(z1));
            std::exit(12);
        }
    }

    // Verify our non-associative pattern genuinely distinguishes tree-sum from sequential sum!
    {
        std::vector<float> p0;
        fill_pattern(p0, 0);
        float seq = 0.0f;
        for (float v : p0) seq += v;
        float tree = (((p0[0] + p0[1]) + (p0[2] + p0[3])) + ((p0[4] + p0[5]) + (p0[6] + p0[7]))) +
                     (((p0[8] + p0[9]) + (p0[10] + p0[11])) + ((p0[12] + p0[13]) + (p0[14] + p0[15])));
        assert(f32_bits(seq) != f32_bits(tree));
    }

    for (int pat = 0; pat < 6; ++pat) {
        std::vector<float> vals;
        fill_pattern(vals, pat);
        for (int count = 1; count <= 16; ++count) {
            const size_t n_floats = size_t(count - 1) * size_t(Stride) + 1u;
            const size_t n_bytes = n_floats * sizeof(float);
            GuardedBuf gb;
            gb.alloc(n_bytes, 4);
            // Right-aligned strictly against PROT_NONE high guard page (catches any OOB read >= count!)
            // Poison inter-stride padding slots with sNaN/qNaN so wrong stride fails loudly!
            float* hi_base = reinterpret_cast<float*>(gb.user_hi);
            for (size_t k = 0; k < n_floats; ++k) hi_base[k] = std::numeric_limits<float>::quiet_NaN();
            for (int i = 0; i < count; ++i) hi_base[i * Stride] = vals[size_t(i)];
            float got_hi = fp16_reduce16_sum_strided<Stride>(hi_base, count);
            float ref = ref_seq_sum<Stride>(hi_base, count);
            if (f32_bits(got_hi) != f32_bits(ref)) {
                std::fprintf(stderr,
                    "FAIL 0-ULP stride=%d pat=%d count=%d got=%.9g(0x%08x) ref=%.9g(0x%08x)\n",
                    Stride, pat, count, got_hi, f32_bits(got_hi), ref, f32_bits(ref));
                std::exit(13);
            }
            // Left-aligned against PROT_NONE low guard page
            float* lo_base = reinterpret_cast<float*>(gb.user_lo);
            for (size_t k = 0; k < n_floats; ++k) lo_base[k] = std::numeric_limits<float>::quiet_NaN();
            for (int i = 0; i < count; ++i) lo_base[i * Stride] = vals[size_t(i)];
            float got_lo = fp16_reduce16_sum_strided<Stride>(lo_base, count);
            if (f32_bits(got_lo) != f32_bits(ref)) {
                std::fprintf(stderr, "FAIL 0-ULP lo stride=%d pat=%d count=%d\n", Stride, pat, count);
                std::exit(14);
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "sigsegv_witness") == 0) {
        GuardedBuf gb;
        gb.alloc(16, 4);
        volatile float* bad = reinterpret_cast<volatile float*>(gb.user_hi + 16);
        return int(*bad); // MUST SIGSEGV
    }
    run_stride_suite<1>();
    run_stride_suite<8>();
    std::printf("REDUCE16_OK\n");
    return 0;
}
"""


def build_decode_cta_test_cpp(hip_src: str) -> str:
    clean = strip_comments(hip_src)
    fn_code = extract_function(clean, "fp16_decode_split_outer_cta")
    if fn_code is None:
        raise AssertionError("R2_DECODE_HELPER_MISSING: cannot extract fp16_decode_split_outer_cta")
    return CPP_COMMON_FP16_PRELUDE + r"""
static dim3 blockIdx{0, 0, 0};
static dim3 gridDim{1, 1, 1};
""" + "\n" + fn_code + r"""

struct GridCase { unsigned gx, gy, gz; };

static int check_decoder(bool use_real, int bad_mode) {
    const GridCase cases[] = {
        {2, 32, 4},   // Probe 6 / B=16 exact failing shape (256 CTA = 2 waves of 128)
        {2, 1, 4},    // DirectSplit1=true
        {2, 19, 4},   // Odd splits
        {2, 32, 8},   // seqs8 (512 CTA = 4 waves)
        {1, 17, 1},   // half-heads single row
        {2, 32, 1},   // B=1 dense
        {1, 1, 1},    // Degenerate 1x1x1
        {2, 3, 5},    // All-prime dims
        {2, 32, 16},  // Large z
    };
    for (const auto& gc : cases) {
        gridDim = dim3(gc.gx, gc.gy, gc.gz);
        const size_t total = size_t(gc.gx) * size_t(gc.gy) * size_t(gc.gz);
        std::vector<uint8_t> seen(total, 0);
        for (unsigned bz = 0; bz < gc.gz; ++bz) {
            for (unsigned by = 0; by < gc.gy; ++by) {
                for (unsigned bx = 0; bx < gc.gx; ++bx) {
                    blockIdx = dim3(bx, by, bz);
                    const int cta = int(bx) + int(gc.gx) * (int(by) + int(gc.gy) * int(bz));
                    int kh = -1, sp = -1, z = -1;
                    if (use_real) {
                        fp16_decode_split_outer_cta(kh, sp, z);
                    } else if (bad_mode == 1) {
                        // Legacy split-inner layout (triggers sp14/sp30 co-residency!)
                        kh = int(bx); sp = int(by); z = int(bz);
                    } else if (bad_mode == 2) {
                        // Wrong inner axis order (kh innermost instead of z)
                        kh = cta % int(gc.gx);
                        z = (cta / int(gc.gx)) % int(gc.gz);
                        sp = cta / int(gc.gx * gc.gz);
                    } else {
                        // Broken alias (drops gy in linear index -> duplicates!)
                        int bad_cta = int(bx) + int(gc.gx) * (int(by) + int(bz));
                        z = bad_cta % int(gc.gz);
                        kh = (bad_cta / int(gc.gz)) % int(gc.gx);
                        sp = (bad_cta / int(gc.gz)) / int(gc.gx);
                    }
                    if (kh < 0 || kh >= int(gc.gx) || sp < 0 || sp >= int(gc.gy) || z < 0 || z >= int(gc.gz)) {
                        std::fprintf(stderr, "OOB decode (%u,%u,%u) cta=%d -> (%d,%d,%d)\n",
                                     gc.gx, gc.gy, gc.gz, cta, kh, sp, z);
                        return 21;
                    }
                    const size_t flat = (size_t(sp) * size_t(gc.gx) + size_t(kh)) * size_t(gc.gz) + size_t(z);
                    if (seen[flat]) {
                        std::fprintf(stderr, "ALIAS decode (%u,%u,%u) flat=%zu\n", gc.gx, gc.gy, gc.gz, flat);
                        return 22;
                    }
                    seen[flat] = 1;

                    // Exact contract formula
                    const int exp_z = cta % int(gc.gz);
                    const int exp_rem = cta / int(gc.gz);
                    const int exp_kh = exp_rem % int(gc.gx);
                    const int exp_sp = exp_rem / int(gc.gx);
                    if (kh != exp_kh || sp != exp_sp || z != exp_z) {
                        std::fprintf(stderr, "FORMULA_MISMATCH (%u,%u,%u) cta=%d got=(%d,%d,%d) exp=(%d,%d,%d)\n",
                                     gc.gx, gc.gy, gc.gz, cta, kh, sp, z, exp_kh, exp_sp, exp_z);
                        return 23;
                    }
                    // Wave-0 zero-short-tail invariant on (2, 32, 4):
                    if (gc.gx == 2 && gc.gy == 32 && gc.gz == 4) {
                        if (cta < 128 && (sp < 0 || sp > 15)) {
                            std::fprintf(stderr, "WAVE0_TAIL_VIOLATION cta=%d sp=%d\n", cta, sp);
                            return 24;
                        }
                        if (cta >= 128 && (sp < 16 || sp > 31)) {
                            std::fprintf(stderr, "WAVE1_RANGE_VIOLATION cta=%d sp=%d\n", cta, sp);
                            return 25;
                        }
                    }
                }
            }
        }
        for (size_t i = 0; i < total; ++i) {
            if (!seen[i]) {
                std::fprintf(stderr, "MISSING_COVER (%u,%u,%u) flat=%zu\n", gc.gx, gc.gy, gc.gz, i);
                return 26;
            }
        }
    }
    return 0;
}

int main() {
    int rc = check_decoder(true, 0);
    if (rc != 0) return rc;
    // Counterexamples MUST be rejected!
    for (int bad = 1; bad <= 3; ++bad) {
        if (check_decoder(false, bad) == 0) {
            std::fprintf(stderr, "COUNTEREXAMPLE_%d_NOT_REJECTED\n", bad);
            return 30 + bad;
        }
    }
    std::printf("DECODE_CTA_OK\n");
    return 0;
}
"""


def build_fiber128_scan_test_cpp(hip_src: str) -> str:
    clean = strip_comments(hip_src)
    host_view = eval_preprocessor(clean, {})

    smem_code = extract_struct(host_view, "Fp16ScanSmem", include_static_assert=True)
    if smem_code is None:
        raise AssertionError("Cannot extract Fp16ScanSmem")
    s8_args_code = extract_struct(host_view, "Fp16Seqs8ScanArgs", include_static_assert=False)
    if s8_args_code is None:
        raise AssertionError("Cannot extract Fp16Seqs8ScanArgs")

    needed_fns = [
        "fp16_fresh_tid",
        "fp16_reduce16_sum_f4",
        "fp16_reduce16_max_strided",
        "fp16_reduce16_sum_strided",
        "fp16_unpack_h2",
        "fp16_dot16_ptr",
        "fp16_fma16_ptr",
        "fp16_pack4_u8",
        "ov_fp16_scan_core",
        "fp16_decode_split_outer_cta",
    ]
    extracted: List[str] = [s8_args_code]
    seen_names = set()
    for fn in needed_fns:
        code = extract_function(host_view, fn)
        if code is None:
            raise AssertionError(f"Cannot extract required function `{fn}` from qsa_fp16_musa.hip")
        extracted.append(code)
        seen_names.add(fn)

    # Also auto-extract any DRY local helper called by all 5 scan kernels
    target_kernels = [
        "ov_fp16_dense_window_kernel",
        "ov_fp16_selected_kernel",
        "ov_fp16_seqs4_scan_kernel",
        "ov_fp16_seqs4_scan_2cta_kernel",
        "ov_fp16_seqs8_scan_kernel",
    ]
    kernel_codes: List[str] = []
    for kn in target_kernels:
        kc = extract_function(host_view, kn)
        if kc is None:
            raise AssertionError(f"Cannot extract required kernel `{kn}` from qsa_fp16_musa.hip")
        for hm in re.finditer(r"\b((?:ov_)?fp16_[A-Za-z0-9_]+)\s*(?:<[^>]*>)?\s*\(", kc):
            hname = hm.group(1)
            if hname not in seen_names and hname != kn and hname not in target_kernels:
                hc = extract_function(host_view, hname)
                if hc is not None:
                    extracted.append(hc)
                    seen_names.add(hname)
        kernel_codes.append(kc)

    combined = smem_code + "\n" + "\n".join(extracted) + "\n" + "\n".join(kernel_codes)

    # Instrument zero-semantic-change probes on the extracted device code:
    # 1. Replace `__shared__ Fp16ScanSmem sm;` with reference to poisonable shared buffer
    combined, n_sm = re.subn(
        r"__shared__\s+Fp16ScanSmem\s+sm\s*;",
        "Fp16ScanSmem& sm = g_shared_scan_smem;",
        combined,
    )
    if n_sm < len(target_kernels):
        # Also allow DRY helper owning `__shared__ Fp16ScanSmem sm;` (at least 1)
        if n_sm < 1:
            raise AssertionError("No `__shared__ Fp16ScanSmem sm;` found in extracted kernels")

    # 2. Insert barrier-epoch probe at start of fp16_dot16_ptr (new tile K-phase reset)
    combined, n_dot = re.subn(
        r"(fp16_dot16_ptr\s*\([^{]*\)\s*\{)",
        r"\1 qa_on_kphase_dot(int(threadIdx.x), g_barrier_epoch);",
        combined,
        count=1,
    )
    assert n_dot == 1

    # 3. Insert barrier-epoch probe at start of fp16_reduce16_sum_strided (inside if (tid < 8))
    combined, n_sum = re.subn(
        r"(fp16_reduce16_sum_strided\s*\([^{]*\)\s*\{)",
        r"\1 qa_on_softmax_sum(int(threadIdx.x), g_barrier_epoch);",
        combined,
        count=1,
    )
    assert n_sum == 1

    # 4. Insert barrier-epoch probe immediately before V-phase vbuf load branch in ov_fp16_scan_core
    m_vp = re.search(r"sm\.stage\.v_phase\.vbuf\s*\[", combined)
    if m_vp is None:
        raise AssertionError("Cannot find sm.stage.v_phase.vbuf in ov_fp16_scan_core")
    blk_start = combined.rfind("{", 0, m_vp.start())
    if_kid = combined.rfind("if", 0, blk_start)
    if if_kid >= 0 and "kid" in combined[if_kid:blk_start]:
        combined = (
            combined[:if_kid]
            + "qa_on_vphase_load(int(threadIdx.x), g_barrier_epoch);\n"
            + combined[if_kid:]
        )
    else:
        combined = (
            combined[: blk_start + 1]
            + "\nqa_on_vphase_load(int(threadIdx.x), g_barrier_epoch);\n"
            + combined[blk_start + 1 :]
        )

    # 5. Insert barrier-epoch probe at start of fp16_fma16_ptr
    combined, n_fma = re.subn(
        r"(fp16_fma16_ptr\s*\([^{]*\)\s*\{)",
        r"\1 qa_on_vphase_fma(int(threadIdx.x), g_barrier_epoch);",
        combined,
        count=1,
    )
    assert n_fma == 1

    prelude = CPP_COMMON_FP16_PRELUDE + r"""
static constexpr int kHeadDim = 256;
static constexpr int kTileKeys = 16;
static constexpr int kFp16RecordFloats = 258;
static constexpr int kFp16MaxSplits = 64;

static dim3 threadIdx{0, 0, 0};
static dim3 blockIdx{0, 0, 0};
static dim3 blockDim{128, 1, 1};
static dim3 gridDim{1, 1, 1};

// ---- 128-Fiber ucontext Cooperative Runtime + Barrier-Epoch Detector ----
static constexpr int kNumFibers = 128;
static constexpr size_t kFiberStack = 65536;

static ucontext_t g_sched_ctx;
static ucontext_t g_fiber_ctx[kNumFibers];
static std::vector<uint8_t> g_fiber_stacks[kNumFibers];
static bool g_fiber_done[kNumFibers];
static bool g_fiber_at_bar[kNumFibers];
static int g_cur_tid = 0;
static int g_barrier_epoch = 0;

// Per-tile barrier-epoch tracking across K-phase -> Softmax sum -> V-phase load -> V-phase FMA
static int g_tile_sum_epoch = -1;
static int g_tile_sum_seen_in_epoch = -1;
static int g_tile_vload_seen_in_epoch = -1;
static int g_tile_vload_first_epoch = -1;
static int g_tile_fma_first_epoch = -1;
static int g_total_tiles_checked = 0;
static std::string g_hazard_error;

static void qa_record_hazard(const char* msg) {
    if (g_hazard_error.empty()) g_hazard_error = msg;
}

static void qa_finish_tile_if_active() {
    if (g_tile_sum_epoch >= 0) {
        if (g_tile_vload_first_epoch != g_tile_sum_epoch + 1) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                "VLOAD_EPOCH_MISMATCH: sum_epoch=%d vload_first_epoch=%d (expected sum+1)",
                g_tile_sum_epoch, g_tile_vload_first_epoch);
            qa_record_hazard(buf);
        }
        if (g_tile_fma_first_epoch != g_tile_sum_epoch + 2) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                "FMA_EPOCH_MISMATCH: sum_epoch=%d fma_first_epoch=%d (expected sum+2; missing post-sum __syncthreads!)",
                g_tile_sum_epoch, g_tile_fma_first_epoch);
            qa_record_hazard(buf);
        }
        ++g_total_tiles_checked;
        g_tile_sum_epoch = -1;
        g_tile_sum_seen_in_epoch = -1;
        g_tile_vload_seen_in_epoch = -1;
        g_tile_vload_first_epoch = -1;
        g_tile_fma_first_epoch = -1;
    }
}

static void qa_on_kphase_dot(int /*tid*/, int /*epoch*/) {
    if (g_tile_fma_first_epoch >= 0) {
        qa_finish_tile_if_active();
    }
}

static void qa_on_softmax_sum(int tid, int epoch) {
    if (g_tile_sum_epoch < 0) g_tile_sum_epoch = epoch;
    if (g_tile_vload_seen_in_epoch == epoch) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "CONCURRENT_VPHASE_LOAD_BEFORE_SOFTMAX_SUM: tid=%d epoch=%d (Warps 1..3 entered V-phase before Warp 0 finished softmax sum!)",
            tid, epoch);
        qa_record_hazard(buf);
    }
    g_tile_sum_seen_in_epoch = epoch;
}

static void qa_on_vphase_load(int tid, int epoch) {
    if (g_tile_sum_seen_in_epoch == epoch) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "VPHASE_LOAD_SAME_EPOCH_AS_SOFTMAX_SUM: tid=%d epoch=%d (missing __syncthreads after if (tid < 8)!)",
            tid, epoch);
        qa_record_hazard(buf);
    }
    g_tile_vload_seen_in_epoch = epoch;
    if (g_tile_vload_first_epoch < 0) g_tile_vload_first_epoch = epoch;
}

static void qa_on_vphase_fma(int /*tid*/, int epoch) {
    if (g_tile_fma_first_epoch < 0) g_tile_fma_first_epoch = epoch;
}

static void __syncthreads() {
    g_fiber_at_bar[g_cur_tid] = true;
    ::swapcontext(&g_fiber_ctx[g_cur_tid], &g_sched_ctx);
}

static void (*g_cta_thunk)() = nullptr;

static void fiber_trampoline(int tid) {
    g_cur_tid = tid;
    threadIdx = dim3(unsigned(tid), 0, 0);
    g_cta_thunk();
    g_fiber_done[tid] = true;
    ::setcontext(&g_sched_ctx);
}

struct Fp16ScanSmem;
"""
    # Place `g_shared_scan_smem` right after `Fp16ScanSmem` definition!
    smem_def_end = combined.find("static_assert")
    if smem_def_end >= 0:
        semi = combined.find(";", smem_def_end)
        combined = (
            combined[: semi + 1]
            + "\nalignas(64) static Fp16ScanSmem g_shared_scan_smem;\n"
            + combined[semi + 1 :]
        )
    else:
        raise AssertionError("Could not place g_shared_scan_smem after Fp16ScanSmem")

    driver = r"""

static void run_cta_128(int sched_mode, void (*thunk)()) {
    g_cta_thunk = thunk;
    std::memset(&g_shared_scan_smem, 0x5A, sizeof(g_shared_scan_smem)); // Tri-state lethal 0x5A poison!
    g_barrier_epoch = 0;
    g_tile_sum_epoch = -1;
    g_tile_sum_seen_in_epoch = -1;
    g_tile_vload_seen_in_epoch = -1;
    g_tile_vload_first_epoch = -1;
    g_tile_fma_first_epoch = -1;
    g_hazard_error.clear();

    int order[kNumFibers];
    if (sched_mode == 0) {
        for (int i = 0; i < kNumFibers; ++i) order[i] = i; // Forward
    } else if (sched_mode == 1) {
        for (int i = 0; i < kNumFibers; ++i) order[i] = kNumFibers - 1 - i; // Reverse
    } else if (sched_mode == 2) {
        for (int i = 0; i < kNumFibers; ++i) order[i] = (i * 37 + 13) & 127; // Prime permutation
    } else {
        // Warp1First: tid 8..127 run BEFORE tid 0..7 -> catches Warp 1..3 racing into V-phase!
        int k = 0;
        for (int i = 8; i < kNumFibers; ++i) order[k++] = i;
        for (int i = 0; i < 8; ++i) order[k++] = i;
    }

    for (int i = 0; i < kNumFibers; ++i) {
        if (g_fiber_stacks[i].size() != kFiberStack) g_fiber_stacks[i].resize(kFiberStack);
        g_fiber_done[i] = false;
        g_fiber_at_bar[i] = false;
        ::getcontext(&g_fiber_ctx[i]);
        g_fiber_ctx[i].uc_stack.ss_sp = g_fiber_stacks[i].data();
        g_fiber_ctx[i].uc_stack.ss_size = kFiberStack;
        g_fiber_ctx[i].uc_link = &g_sched_ctx;
        ::makecontext(&g_fiber_ctx[i], reinterpret_cast<void (*)()>(fiber_trampoline), 1, i);
    }

    while (true) {
        int n_done = 0, n_bar = 0;
        for (int idx = 0; idx < kNumFibers; ++idx) {
            const int tid = order[idx];
            if (g_fiber_done[tid]) { ++n_done; continue; }
            if (g_fiber_at_bar[tid]) { ++n_bar; continue; }
            g_cur_tid = tid;
            threadIdx = dim3(unsigned(tid), 0, 0);
            ::swapcontext(&g_sched_ctx, &g_fiber_ctx[tid]);
            if (g_fiber_done[tid]) ++n_done;
            else if (g_fiber_at_bar[tid]) ++n_bar;
        }
        if (n_done == kNumFibers) break;
        if (n_done > 0 && n_bar > 0) {
            std::fprintf(stderr, "DIVERGENT_BARRIER: done=%d bar=%d epoch=%d\n", n_done, n_bar, g_barrier_epoch);
            std::exit(41);
        }
        if (n_bar == kNumFibers) {
            ++g_barrier_epoch;
            for (int i = 0; i < kNumFibers; ++i) g_fiber_at_bar[i] = false;
        } else {
            std::fprintf(stderr, "SCHED_STALL: done=%d bar=%d\n", n_done, n_bar);
            std::exit(42);
        }
    }
    qa_finish_tile_if_active();
    if (!g_hazard_error.empty()) {
        std::fprintf(stderr, "HAZARD_DETECTED (sched=%d): %s\n", sched_mode, g_hazard_error.c_str());
        std::exit(43);
    }
}

// ---- Exact Scalar Reference matching ov_fp16_scan_core arithmetic order ----
static void ref_scan_split(const float* q_row, const uint16_t* kc, const uint16_t* vc,
                           int heads, int kv_heads, int kh, int split, int splits,
                           int n_keys, float scale, const int32_t* sel_ids,
                           float* out_rec_8x258) {
    const int clamped_keys = (n_keys > 0) ? n_keys : 0;
    const int chunk = (clamped_keys > 0) ? ((clamped_keys + splits - 1) / splits) : 0;
    const int beg = split * chunk;
    const int end = (beg < clamped_keys) ? std::min(clamped_keys, beg + chunk) : beg;

    for (int hh = 0; hh < 8; ++hh) {
        const int hidx = kh * 8 + hh;
        const float* qh = q_row + size_t(hidx) * 256u;
        float top = -INFINITY;
        float sum = 0.0f;
        float acc[256];
        std::memset(acc, 0, sizeof(acc));

        for (int t0 = beg; t0 < end; t0 += kTileKeys) {
            const int n_tile = std::min(kTileKeys, end - t0);
            int32_t ids[16];
            float scores[16];
            for (int k = 0; k < 16; ++k) {
                ids[k] = (k < n_tile) ? (sel_ids ? (sel_ids[t0 + k] >= 0 ? sel_ids[t0 + k] : -1) : (t0 + k)) : -1;
                scores[k] = -INFINITY;
            }
            // K phase exact fmaf order: 16 groups of 16 elems, summed by fp16_reduce16_sum_f4 order
            for (int k = 0; k < n_tile; ++k) {
                if (ids[k] < 0) { scores[k] = -INFINITY; continue; }
                const uint16_t* kr = kc + (size_t(ids[k]) * size_t(kv_heads) + size_t(kh)) * 256u;
                float part[16];
                for (int l16 = 0; l16 < 16; ++l16) {
                    float s = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        s = std::fmaf(qh[l16 * 16 + j], fp16_bits_to_f32(kr[l16 * 16 + j]), s);
                    }
                    part[l16] = s;
                }
                float dot = 0.0f;
                dot = (part[0] + part[1]) + (part[2] + part[3]);
                dot += (part[4] + part[5]) + (part[6] + part[7]);
                dot += (part[8] + part[9]) + (part[10] + part[11]);
                dot += (part[12] + part[13]) + (part[14] + part[15]);
                scores[k] = dot * scale;
            }
            float tmax = -INFINITY;
            for (int k = 0; k < n_tile; ++k) tmax = std::fmaxf(tmax, scores[k]);
            float new_top = std::fmaxf(top, tmax);
            float sh = (sum > 0.0f && std::isfinite(new_top)) ? std::exp(top - new_top) : 0.0f;
            top = new_top;
            float w[16];
            for (int k = 0; k < 16; ++k) {
                w[k] = 0.0f;
                if (k < n_tile && ids[k] >= 0 && std::isfinite(top) && std::isfinite(scores[k])) {
                    w[k] = std::exp(scores[k] - top);
                }
            }
            for (int d = 0; d < 256; ++d) acc[d] *= sh;
            float tsum = 0.0f;
            for (int k = 0; k < n_tile; ++k) tsum += w[k];
            sum = sum * sh + tsum;

            const int n_quads = (n_tile + 3) >> 2;
            for (int q = 0; q < n_quads; ++q) {
                for (int u = 0; u < 4; ++u) {
                    const int vk = 4 * q + u;
                    const int32_t kid = (vk < n_tile) ? ids[vk] : -1;
                    const uint16_t* vr = (kid >= 0)
                        ? (vc + (size_t(kid) * size_t(kv_heads) + size_t(kh)) * 256u)
                        : nullptr;
                    const float wu = w[vk];
                    for (int d = 0; d < 256; ++d) {
                        const float vv = vr ? fp16_bits_to_f32(vr[d]) : 0.0f;
                        acc[d] = std::fmaf(wu, vv, acc[d]);
                    }
                }
            }
        }
        float* dst = out_rec_8x258 + size_t(hh) * kFp16RecordFloats;
        dst[0] = top;
        dst[1] = sum;
        for (int d = 0; d < 256; ++d) dst[2 + d] = acc[d];
    }
}

static uint32_t lcg_next(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

static float rand_f(uint32_t& s, float amp) {
    return (float(int32_t(lcg_next(s) >> 8)) / 8388608.0f - 1.0f) * amp;
}

struct Seqs4Ctx {
    int chunk, max_tok, heads, kv_heads;
    float scale;
    const float* q[4];
    float* o[4];
    const uint16_t* k[4];
    const uint16_t* v[4];
    const long long* at[4];
    float* sc[4];
    int keys[4], sr[4], rc[4], tok[4], str[4], sp[4], rb[4];
    const float* qg_gate;
    void* ph128_out;
    int ph128_total_rows;
    bool direct1;
    bool use_2cta;
};

static Seqs4Ctx g_s4;
static void thunk_seqs4() {
    if (g_s4.use_2cta) {
        if (g_s4.direct1) {
            ov_fp16_seqs4_scan_2cta_kernel<true>(
                g_s4.chunk, g_s4.max_tok, g_s4.heads, g_s4.kv_heads, g_s4.scale,
                g_s4.q[0], g_s4.o[0], g_s4.k[0], g_s4.v[0], g_s4.at[0], g_s4.sc[0], g_s4.keys[0], g_s4.sr[0], g_s4.rc[0], g_s4.tok[0], g_s4.str[0], g_s4.sp[0],
                g_s4.q[1], g_s4.o[1], g_s4.k[1], g_s4.v[1], g_s4.at[1], g_s4.sc[1], g_s4.keys[1], g_s4.sr[1], g_s4.rc[1], g_s4.tok[1], g_s4.str[1], g_s4.sp[1],
                g_s4.q[2], g_s4.o[2], g_s4.k[2], g_s4.v[2], g_s4.at[2], g_s4.sc[2], g_s4.keys[2], g_s4.sr[2], g_s4.rc[2], g_s4.tok[2], g_s4.str[2], g_s4.sp[2],
                g_s4.q[3], g_s4.o[3], g_s4.k[3], g_s4.v[3], g_s4.at[3], g_s4.sc[3], g_s4.keys[3], g_s4.sr[3], g_s4.rc[3], g_s4.tok[3], g_s4.str[3], g_s4.sp[3],
                g_s4.qg_gate, g_s4.ph128_out, g_s4.ph128_total_rows, g_s4.rb[0], g_s4.rb[1], g_s4.rb[2], g_s4.rb[3]);
        } else {
            ov_fp16_seqs4_scan_2cta_kernel<false>(
                g_s4.chunk, g_s4.max_tok, g_s4.heads, g_s4.kv_heads, g_s4.scale,
                g_s4.q[0], g_s4.o[0], g_s4.k[0], g_s4.v[0], g_s4.at[0], g_s4.sc[0], g_s4.keys[0], g_s4.sr[0], g_s4.rc[0], g_s4.tok[0], g_s4.str[0], g_s4.sp[0],
                g_s4.q[1], g_s4.o[1], g_s4.k[1], g_s4.v[1], g_s4.at[1], g_s4.sc[1], g_s4.keys[1], g_s4.sr[1], g_s4.rc[1], g_s4.tok[1], g_s4.str[1], g_s4.sp[1],
                g_s4.q[2], g_s4.o[2], g_s4.k[2], g_s4.v[2], g_s4.at[2], g_s4.sc[2], g_s4.keys[2], g_s4.sr[2], g_s4.rc[2], g_s4.tok[2], g_s4.str[2], g_s4.sp[2],
                g_s4.q[3], g_s4.o[3], g_s4.k[3], g_s4.v[3], g_s4.at[3], g_s4.sc[3], g_s4.keys[3], g_s4.sr[3], g_s4.rc[3], g_s4.tok[3], g_s4.str[3], g_s4.sp[3],
                nullptr, nullptr, 0, 0, 0, 0, 0);
        }
    } else {
        if (g_s4.direct1) {
            ov_fp16_seqs4_scan_kernel<true>(
                g_s4.chunk, g_s4.max_tok, g_s4.heads, g_s4.kv_heads, g_s4.scale,
                g_s4.q[0], g_s4.o[0], g_s4.k[0], g_s4.v[0], g_s4.at[0], g_s4.sc[0], g_s4.keys[0], g_s4.sr[0], g_s4.rc[0], g_s4.tok[0], g_s4.str[0], g_s4.sp[0],
                g_s4.q[1], g_s4.o[1], g_s4.k[1], g_s4.v[1], g_s4.at[1], g_s4.sc[1], g_s4.keys[1], g_s4.sr[1], g_s4.rc[1], g_s4.tok[1], g_s4.str[1], g_s4.sp[1],
                g_s4.q[2], g_s4.o[2], g_s4.k[2], g_s4.v[2], g_s4.at[2], g_s4.sc[2], g_s4.keys[2], g_s4.sr[2], g_s4.rc[2], g_s4.tok[2], g_s4.str[2], g_s4.sp[2],
                g_s4.q[3], g_s4.o[3], g_s4.k[3], g_s4.v[3], g_s4.at[3], g_s4.sc[3], g_s4.keys[3], g_s4.sr[3], g_s4.rc[3], g_s4.tok[3], g_s4.str[3], g_s4.sp[3],
                g_s4.qg_gate, g_s4.ph128_out, g_s4.ph128_total_rows, g_s4.rb[0], g_s4.rb[1], g_s4.rb[2], g_s4.rb[3]);
        } else {
            ov_fp16_seqs4_scan_kernel<false>(
                g_s4.chunk, g_s4.max_tok, g_s4.heads, g_s4.kv_heads, g_s4.scale,
                g_s4.q[0], g_s4.o[0], g_s4.k[0], g_s4.v[0], g_s4.at[0], g_s4.sc[0], g_s4.keys[0], g_s4.sr[0], g_s4.rc[0], g_s4.tok[0], g_s4.str[0], g_s4.sp[0],
                g_s4.q[1], g_s4.o[1], g_s4.k[1], g_s4.v[1], g_s4.at[1], g_s4.sc[1], g_s4.keys[1], g_s4.sr[1], g_s4.rc[1], g_s4.tok[1], g_s4.str[1], g_s4.sp[1],
                g_s4.q[2], g_s4.o[2], g_s4.k[2], g_s4.v[2], g_s4.at[2], g_s4.sc[2], g_s4.keys[2], g_s4.sr[2], g_s4.rc[2], g_s4.tok[2], g_s4.str[2], g_s4.sp[2],
                g_s4.q[3], g_s4.o[3], g_s4.k[3], g_s4.v[3], g_s4.at[3], g_s4.sc[3], g_s4.keys[3], g_s4.sr[3], g_s4.rc[3], g_s4.tok[3], g_s4.str[3], g_s4.sp[3],
                nullptr, nullptr, 0, 0, 0, 0, 0);
        }
    }
}

static void run_seqs4_case(const char* name, const int pos_arr[4], int splits,
                           bool use_2cta, bool full_grid, int sched_filter) {
    uint32_t rng = 0x13579BDFu ^ (use_2cta ? 0xA5A5u : 0u) ^ uint32_t(pos_arr[0] * 17);
    const int heads = 16, kv_heads = 2;
    const float scale = 0.0625f;
    const int stride = splits * kFp16RecordFloats;

    GuardedBuf qb[4], kb[4], vb[4], scb[4];
    long long at_arr[4][2];
    float dummy_out[4] = {};

    for (int s = 0; s < 4; ++s) {
        const int nk = pos_arr[s] + 1;
        at_arr[s][0] = pos_arr[s];
        at_arr[s][1] = 0;
        qb[s].alloc(size_t(heads) * 256u * sizeof(float), 16);
        kb[s].alloc(size_t(std::max(1, nk)) * size_t(kv_heads) * 256u * sizeof(uint16_t), 16);
        vb[s].alloc(size_t(std::max(1, nk)) * size_t(kv_heads) * 256u * sizeof(uint16_t), 16);
        scb[s].alloc(size_t(heads) * size_t(stride) * sizeof(float), 16);

        float* qp = reinterpret_cast<float*>(qb[s].user_hi);
        for (size_t i = 0; i < size_t(heads) * 256u; ++i) qp[i] = rand_f(rng, 0.8f);
        uint16_t* kp = reinterpret_cast<uint16_t*>(kb[s].user_hi);
        uint16_t* vp = reinterpret_cast<uint16_t*>(vb[s].user_hi);
        for (size_t i = 0; i < size_t(std::max(1, nk)) * size_t(kv_heads) * 256u; ++i) {
            kp[i] = f32_to_fp16_bits(rand_f(rng, 1.2f));
            vp[i] = f32_to_fp16_bits(rand_f(rng, 1.5f));
        }
        float* sp = reinterpret_cast<float*>(scb[s].user_hi);
        std::memset(sp, 0x5A, size_t(heads) * size_t(stride) * sizeof(float));

        g_s4.q[s] = qp;
        g_s4.o[s] = dummy_out;
        g_s4.k[s] = kp;
        g_s4.v[s] = vp;
        g_s4.at[s] = at_arr[s];
        g_s4.sc[s] = sp;
        g_s4.keys[s] = nk;
        g_s4.sr[s] = 0;
        g_s4.rc[s] = 1;
        g_s4.tok[s] = 1;
        g_s4.str[s] = stride;
        g_s4.sp[s] = splits;
        g_s4.rb[s] = s;
    }
    g_s4.chunk = 4; g_s4.max_tok = 1; g_s4.heads = heads; g_s4.kv_heads = kv_heads;
    g_s4.scale = scale; g_s4.qg_gate = nullptr; g_s4.ph128_out = nullptr;
    g_s4.ph128_total_rows = 0; g_s4.direct1 = false; g_s4.use_2cta = use_2cta;

    gridDim = dim3(unsigned(kv_heads), unsigned(splits), 4u);
    const int total_cta = kv_heads * splits * 4;
    std::vector<float> ref_rec(8 * kFp16RecordFloats);

    for (int cta = 0; cta < total_cta; ++cta) {
        const int bx = cta % kv_heads;
        const int by = (cta / kv_heads) % splits;
        const int bz = cta / (kv_heads * splits);
        // Decode expected logical (kh, split, slot) under split-outer CTA mapping
        const int exp_slot = cta % 4;
        const int exp_kh = (cta / 4) % kv_heads;
        const int exp_sp = (cta / 4) / kv_heads;
        // If not full_grid, still run all critical splits (0, 13, 14, 15, 28, 29, 30, 31) across all 4 schedules!
        const bool hot_sp = (exp_sp == 0 || exp_sp == 13 || exp_sp == 14 || exp_sp == 15 ||
                             exp_sp == 28 || exp_sp == 29 || exp_sp == 30 || exp_sp == 31);
        if (!full_grid && !hot_sp) continue;

        blockIdx = dim3(unsigned(bx), unsigned(by), unsigned(bz));
        const int sched = (sched_filter >= 0) ? sched_filter : (cta & 3);
        run_cta_128(sched, thunk_seqs4);

        const int nk = pos_arr[exp_slot] + 1;
        ref_scan_split(g_s4.q[exp_slot], g_s4.k[exp_slot], g_s4.v[exp_slot],
                       heads, kv_heads, exp_kh, exp_sp, splits, nk, scale, nullptr, ref_rec.data());

        for (int hh = 0; hh < 8; ++hh) {
            const int hidx = exp_kh * 8 + hh;
            const float* got = g_s4.sc[exp_slot] + size_t(hidx) * size_t(stride) + size_t(exp_sp) * size_t(kFp16RecordFloats);
            const float* ref = ref_rec.data() + size_t(hh) * size_t(kFp16RecordFloats);
            for (int el = 0; el < kFp16RecordFloats; ++el) {
                if (f32_bits(got[el]) != f32_bits(ref[el])) {
                    std::fprintf(stderr,
                        "FAIL_0ULP case=%s 2cta=%d sched=%d cta=%d (slot=%d kh=%d sp=%d hh=%d el=%d) "
                        "got=%.9g(0x%08x) ref=%.9g(0x%08x)\n",
                        name, int(use_2cta), sched, cta, exp_slot, exp_kh, exp_sp, hh, el,
                        got[el], f32_bits(got[el]), ref[el], f32_bits(ref[el]));
                    std::exit(50);
                }
            }
        }
    }
}

static void run_dense_and_selected_cases() {
    uint32_t rng = 0xCAFEBABEu;
    const int heads = 16, kv_heads = 2, splits = 10, tokens = 2;
    const int stride = splits * kFp16RecordFloats;
    const int pos = 292; // 293 keys, 10 splits -> chunk=30, sp9 has 23 keys
    const float scale = 0.0625f;

    std::vector<float> q(size_t(tokens) * size_t(heads) * 256u);
    for (auto& x : q) x = rand_f(rng, 0.7f);
    std::vector<uint16_t> kc(size_t(pos + tokens) * size_t(kv_heads) * 256u);
    std::vector<uint16_t> vc(size_t(pos + tokens) * size_t(kv_heads) * 256u);
    for (size_t i = 0; i < kc.size(); ++i) {
        kc[i] = f32_to_fp16_bits(rand_f(rng, 1.0f));
        vc[i] = f32_to_fp16_bits(rand_f(rng, 1.0f));
    }
    std::vector<float> sc(size_t(tokens) * size_t(heads) * size_t(stride), 0.0f);
    std::memset(sc.data(), 0x5A, sc.size() * sizeof(float));

    struct DenseCtx {
        const float* q; const uint16_t* kc; const uint16_t* vc; float* sc;
        int heads, kv_heads, pos, room, tokens, splits, stride; float scale;
    };
    static DenseCtx dc;
    dc = {q.data(), kc.data(), vc.data(), sc.data(), heads, kv_heads, pos, pos + tokens, tokens, splits, stride, scale};
    auto thunk_dense = []() {
        ov_fp16_dense_window_kernel<false>(
            dc.q, dc.kc, dc.vc, dc.sc, nullptr,
            dc.heads, dc.kv_heads, dc.pos, nullptr, dc.room, 0, dc.tokens, false, dc.scale,
            dc.splits, dc.stride, nullptr, nullptr);
    };
    gridDim = dim3(unsigned(kv_heads), unsigned(splits), unsigned(tokens));
    std::vector<float> ref_rec(8 * kFp16RecordFloats);
    for (int cta = 0; cta < kv_heads * splits * tokens; ++cta) {
        blockIdx = dim3(unsigned(cta % kv_heads), unsigned((cta / kv_heads) % splits), unsigned(cta / (kv_heads * splits)));
        run_cta_128(cta & 3, thunk_dense);
    }
    for (int t = 0; t < tokens; ++t) {
        for (int kh = 0; kh < kv_heads; ++kh) {
            for (int sp = 0; sp < splits; ++sp) {
                ref_scan_split(q.data() + size_t(t) * size_t(heads) * 256u, kc.data(), vc.data(),
                               heads, kv_heads, kh, sp, splits, pos + t + 1, scale, nullptr, ref_rec.data());
                for (int hh = 0; hh < 8; ++hh) {
                    const float* got = sc.data() + (size_t(t) * size_t(heads) + size_t(kh * 8 + hh)) * size_t(stride)
                                       + size_t(sp) * size_t(kFp16RecordFloats);
                    const float* ref = ref_rec.data() + size_t(hh) * size_t(kFp16RecordFloats);
                    for (int el = 0; el < kFp16RecordFloats; ++el) {
                        if (f32_bits(got[el]) != f32_bits(ref[el])) {
                            std::fprintf(stderr, "DENSE_0ULP_FAIL t=%d kh=%d sp=%d hh=%d el=%d\n", t, kh, sp, hh, el);
                            std::exit(51);
                        }
                    }
                }
            }
        }
    }

    // Selected kernel with counts = {0, 37} and -1 holes
    const int cap = 64, sel_sp = 4, sel_stride = sel_sp * kFp16RecordFloats;
    std::vector<int32_t> ids(size_t(tokens) * size_t(cap), -1);
    int32_t counts[2] = {0, 37};
    for (int i = 0; i < 37; ++i) ids[size_t(cap) + size_t(i)] = (i % 7 == 3) ? -1 : ((i * 5) % (pos + 1));
    std::vector<float> sel_sc(size_t(tokens) * size_t(heads) * size_t(sel_stride));
    std::memset(sel_sc.data(), 0x5A, sel_sc.size() * sizeof(float));

    struct SelCtx {
        const float* q; const uint16_t* kc; const uint16_t* vc;
        const int32_t* ids; const int32_t* counts; float* sc;
        int cap, heads, kv_heads, tokens, splits, stride; float scale;
    };
    static SelCtx slc;
    slc = {q.data(), kc.data(), vc.data(), ids.data(), counts, sel_sc.data(), cap, heads, kv_heads, tokens, sel_sp, sel_stride, scale};
    auto thunk_sel = []() {
        ov_fp16_selected_kernel<false>(
            slc.q, slc.kc, slc.vc, slc.ids, slc.counts, slc.cap, slc.sc, nullptr,
            slc.heads, slc.kv_heads, 0, slc.tokens, slc.scale, slc.splits, slc.stride, nullptr, nullptr);
    };
    gridDim = dim3(unsigned(kv_heads), unsigned(sel_sp), unsigned(tokens));
    for (int cta = 0; cta < kv_heads * sel_sp * tokens; ++cta) {
        blockIdx = dim3(unsigned(cta % kv_heads), unsigned((cta / kv_heads) % sel_sp), unsigned(cta / (kv_heads * sel_sp)));
        run_cta_128(3 - (cta & 3), thunk_sel);
    }
    for (int t = 0; t < tokens; ++t) {
        for (int kh = 0; kh < kv_heads; ++kh) {
            for (int sp = 0; sp < sel_sp; ++sp) {
                ref_scan_split(q.data() + size_t(t) * size_t(heads) * 256u, kc.data(), vc.data(),
                               heads, kv_heads, kh, sp, sel_sp, counts[t], scale,
                               ids.data() + size_t(t) * size_t(cap), ref_rec.data());
                for (int hh = 0; hh < 8; ++hh) {
                    const float* got = sel_sc.data() + (size_t(t) * size_t(heads) + size_t(kh * 8 + hh)) * size_t(sel_stride)
                                       + size_t(sp) * size_t(kFp16RecordFloats);
                    const float* ref = ref_rec.data() + size_t(hh) * size_t(kFp16RecordFloats);
                    for (int el = 0; el < kFp16RecordFloats; ++el) {
                        if (f32_bits(got[el]) != f32_bits(ref[el])) {
                            std::fprintf(stderr, "SELECTED_0ULP_FAIL t=%d kh=%d sp=%d hh=%d el=%d\n", t, kh, sp, hh, el);
                            std::exit(52);
                        }
                    }
                }
            }
        }
    }
}

static void run_direct1_ph128_parity() {
    // Compare ov_fp16_seqs4_scan_kernel<true> vs ov_fp16_seqs4_scan_2cta_kernel<true> with PerHead128
    uint32_t rng = 0x99887766u;
    const int heads = 16, kv_heads = 2;
    const int pos_arr[4] = {0, 1, 15, 63};
    std::vector<float> q[4], out_a[4], out_b[4];
    std::vector<uint16_t> kc[4], vc[4];
    long long at_arr[4][2];
    for (int s = 0; s < 4; ++s) {
        const int nk = pos_arr[s] + 1;
        at_arr[s][0] = pos_arr[s]; at_arr[s][1] = 0;
        q[s].resize(size_t(heads) * 256u);
        for (size_t i = 0; i < q[s].size(); ++i) q[s][i] = (s == 0 && i < 256) ? 0.0f : rand_f(rng, 0.9f);
        kc[s].resize(size_t(nk) * size_t(kv_heads) * 256u);
        vc[s].resize(size_t(nk) * size_t(kv_heads) * 256u);
        for (size_t i = 0; i < kc[s].size(); ++i) {
            kc[s][i] = f32_to_fp16_bits(rand_f(rng, 1.0f));
            vc[s][i] = f32_to_fp16_bits((s == 0) ? 0.0f : rand_f(rng, 1.0f));
        }
        out_a[s].assign(size_t(heads) * 256u, 0.0f);
        out_b[s].assign(size_t(heads) * 256u, 0.0f);
    }
    std::vector<float> qg(4u * size_t(heads) * 512u);
    for (auto& x : qg) x = rand_f(rng, 6.0f);
    const size_t n_in = size_t(heads) * 256u;
    const size_t n_h = size_t(heads) * 2u;
    const size_t ph_bytes = 4u * (n_in + n_h * sizeof(float) + n_h * sizeof(int32_t));
    std::vector<uint8_t> ph_a(ph_bytes, 0x5A), ph_b(ph_bytes, 0x5A);

    for (int variant = 0; variant < 2; ++variant) {
        for (int s = 0; s < 4; ++s) {
            g_s4.q[s] = q[s].data();
            g_s4.o[s] = (variant == 0) ? out_a[s].data() : out_b[s].data();
            g_s4.k[s] = kc[s].data();
            g_s4.v[s] = vc[s].data();
            g_s4.at[s] = at_arr[s];
            g_s4.sc[s] = nullptr;
            g_s4.keys[s] = pos_arr[s] + 1; g_s4.sr[s] = 0; g_s4.rc[s] = 1;
            g_s4.tok[s] = 1; g_s4.str[s] = kFp16RecordFloats; g_s4.sp[s] = 1; g_s4.rb[s] = s;
        }
        g_s4.chunk = 4; g_s4.max_tok = 1; g_s4.heads = heads; g_s4.kv_heads = kv_heads;
        g_s4.scale = 0.0625f; g_s4.qg_gate = qg.data();
        g_s4.ph128_out = (variant == 0) ? ph_a.data() : ph_b.data();
        g_s4.ph128_total_rows = 4; g_s4.direct1 = true; g_s4.use_2cta = (variant == 1);
        gridDim = dim3(unsigned(kv_heads), 1u, 4u);
        for (int cta = 0; cta < kv_heads * 4; ++cta) {
            blockIdx = dim3(unsigned(cta % kv_heads), 0u, unsigned(cta / kv_heads));
            run_cta_128(3, thunk_seqs4);
        }
    }
    if (ph_a != ph_b) {
        std::fprintf(stderr, "DIRECT1_2CTA_PH128_MISMATCH\n");
        std::exit(53);
    }
    // Check zero head (slot 0, head 0) -> code=128, h_scale=0.0f, h_bias=0
    for (size_t i = 0; i < 256; ++i) {
        if (ph_a[i] != 128u) { std::fprintf(stderr, "ZERO_HEAD_CODE_BAD %u\n", ph_a[i]); std::exit(54); }
    }
    const float* hsc = reinterpret_cast<const float*>(ph_a.data() + 4u * n_in);
    const int32_t* hbi = reinterpret_cast<const int32_t*>(ph_a.data() + 4u * (n_in + n_h * sizeof(float)));
    if (f32_bits(hsc[0]) != 0u || hbi[0] != 0) {
        std::fprintf(stderr, "ZERO_HEAD_META_BAD sc=0x%08x bias=%d\n", f32_bits(hsc[0]), hbi[0]);
        std::exit(55);
    }
}

static void run_seqs4_asymmetric_multitok_guard() {
    // Adversarial Algorithm G interaction: split-outer CTA decode x (slot=z/max_tok, t=z%max_tok)
    // x chunk=3 (<4) x heterogeneous toks={2,1,2} x heterogeneous splits={4,2,3} x PROT_NONE slot 3!
    uint32_t rng = 0x55AA33CCu;
    const int heads = 16, kv_heads = 2, max_tok = 2, max_sp = 4, chunk = 3;
    const float scale = 0.0625f;
    const int toks[3] = {2, 1, 2};
    const int sps[3] = {4, 2, 3};
    const int base_pos[3] = {70, 25, 45};
    const int sr_arr[3] = {72, 0, 46}; // slot 2 token 1 clamped by second_room=46 (pos=46 -> nk=47 clamped to 46!)

    GuardedBuf qb[3], kb[3], vb[3], scb[3], prot_dead;
    prot_dead.alloc(64, 16);
    const uint8_t* dead_ptr = static_cast<const uint8_t*>(prot_dead.base); // PROT_NONE page!
    long long at_arr[3][4];
    float dummy_out[4] = {};

    for (int s = 0; s < 3; ++s) {
        const int nk_max = base_pos[s] + toks[s] + 2;
        for (int t = 0; t < toks[s]; ++t) {
            at_arr[s][2 * t] = base_pos[s] + t;
            at_arr[s][2 * t + 1] = t;
        }
        const int stride = sps[s] * kFp16RecordFloats;
        qb[s].alloc(size_t(toks[s]) * size_t(heads) * 256u * sizeof(float), 16);
        kb[s].alloc(size_t(nk_max) * size_t(kv_heads) * 256u * sizeof(uint16_t), 16);
        vb[s].alloc(size_t(nk_max) * size_t(kv_heads) * 256u * sizeof(uint16_t), 16);
        scb[s].alloc(size_t(toks[s]) * size_t(heads) * size_t(stride) * sizeof(float), 16);

        float* qp = reinterpret_cast<float*>(qb[s].user_hi);
        for (size_t i = 0; i < size_t(toks[s]) * size_t(heads) * 256u; ++i) qp[i] = rand_f(rng, 0.8f);
        uint16_t* kp = reinterpret_cast<uint16_t*>(kb[s].user_hi);
        uint16_t* vp = reinterpret_cast<uint16_t*>(vb[s].user_hi);
        for (size_t i = 0; i < size_t(nk_max) * size_t(kv_heads) * 256u; ++i) {
            kp[i] = f32_to_fp16_bits(rand_f(rng, 1.1f));
            vp[i] = f32_to_fp16_bits(rand_f(rng, 1.2f));
        }
        float* sp = reinterpret_cast<float*>(scb[s].user_hi);
        std::memset(sp, 0x5A, size_t(toks[s]) * size_t(heads) * size_t(stride) * sizeof(float));

        g_s4.q[s] = qp; g_s4.o[s] = dummy_out; g_s4.k[s] = kp; g_s4.v[s] = vp;
        g_s4.at[s] = at_arr[s]; g_s4.sc[s] = sp;
        g_s4.keys[s] = nk_max; g_s4.sr[s] = sr_arr[s]; g_s4.rc[s] = 1;
        g_s4.tok[s] = toks[s]; g_s4.str[s] = stride; g_s4.sp[s] = sps[s]; g_s4.rb[s] = s * 2;
    }
    // Slot 3 is inactive (slot >= chunk): point EVERY pointer at PROT_NONE so any wrong z-decode SIGSEGVs!
    g_s4.q[3] = reinterpret_cast<const float*>(dead_ptr);
    g_s4.o[3] = reinterpret_cast<float*>(const_cast<uint8_t*>(dead_ptr));
    g_s4.k[3] = reinterpret_cast<const uint16_t*>(dead_ptr);
    g_s4.v[3] = reinterpret_cast<const uint16_t*>(dead_ptr);
    g_s4.at[3] = reinterpret_cast<const long long*>(dead_ptr);
    g_s4.sc[3] = reinterpret_cast<float*>(const_cast<uint8_t*>(dead_ptr));
    g_s4.keys[3] = 999; g_s4.sr[3] = 0; g_s4.rc[3] = 1; g_s4.tok[3] = 2; g_s4.str[3] = 258; g_s4.sp[3] = 4; g_s4.rb[3] = 6;

    g_s4.chunk = chunk; g_s4.max_tok = max_tok; g_s4.heads = heads; g_s4.kv_heads = kv_heads;
    g_s4.scale = scale; g_s4.qg_gate = nullptr; g_s4.ph128_out = nullptr;
    g_s4.ph128_total_rows = 0; g_s4.direct1 = false; g_s4.use_2cta = false;

    const int gz = chunk * max_tok; // 6
    gridDim = dim3(unsigned(kv_heads), unsigned(max_sp), unsigned(gz));
    for (int cta = 0; cta < kv_heads * max_sp * gz; ++cta) {
        blockIdx = dim3(unsigned(cta % kv_heads), unsigned((cta / kv_heads) % max_sp), unsigned(cta / (kv_heads * max_sp)));
        run_cta_128(cta & 3, thunk_seqs4);
    }
    std::vector<float> ref_rec(8 * kFp16RecordFloats);
    for (int s = 0; s < chunk; ++s) {
        for (int t = 0; t < toks[s]; ++t) {
            const int room = (sr_arr[s] > 0 && t >= 1) ? sr_arr[s] : (base_pos[s] + toks[s] + 2);
            int nk = int(at_arr[s][2 * t]) + 1;
            if (room > 0 && nk > room) nk = room;
            for (int kh = 0; kh < kv_heads; ++kh) {
                for (int sp = 0; sp < sps[s]; ++sp) {
                    ref_scan_split(g_s4.q[s] + size_t(t) * size_t(heads) * 256u, g_s4.k[s], g_s4.v[s],
                                   heads, kv_heads, kh, sp, sps[s], nk, scale, nullptr, ref_rec.data());
                    for (int hh = 0; hh < 8; ++hh) {
                        const float* got = g_s4.sc[s]
                            + (size_t(t) * size_t(heads) + size_t(kh * 8 + hh)) * size_t(g_s4.str[s])
                            + size_t(sp) * size_t(kFp16RecordFloats);
                        const float* ref = ref_rec.data() + size_t(hh) * size_t(kFp16RecordFloats);
                        for (int el = 0; el < kFp16RecordFloats; ++el) {
                            if (f32_bits(got[el]) != f32_bits(ref[el])) {
                                std::fprintf(stderr, "ASYM_MULTITOK_0ULP_FAIL s=%d t=%d kh=%d sp=%d hh=%d el=%d\n",
                                             s, t, kh, sp, hh, el);
                                std::exit(56);
                            }
                        }
                    }
                }
            }
        }
    }
}

static void run_seqs8_case() {
    // 5th scan kernel: ov_fp16_seqs8_scan_kernel<false> across 8 heterogeneous slots!
    uint32_t rng = 0x77119933u;
    const int heads = 16, kv_heads = 2, splits = 32;
    const int stride = splits * kFp16RecordFloats;
    const float scale = 0.0625f;
    const int pos_arr[8] = {900, 100, 303, 292, 63, 1, 0, 303};

    std::vector<float> q[8], sc[8];
    std::vector<uint16_t> kc[8], vc[8];
    long long at_arr[8][2];
    float dummy_out[8] = {};
    static Fp16Seqs8ScanArgs s8a;
    s8a = {};
    for (int s = 0; s < 8; ++s) {
        const int nk = pos_arr[s] + 1;
        at_arr[s][0] = pos_arr[s]; at_arr[s][1] = 0;
        q[s].resize(size_t(heads) * 256u);
        for (auto& x : q[s]) x = rand_f(rng, 0.7f);
        kc[s].resize(size_t(nk) * size_t(kv_heads) * 256u);
        vc[s].resize(size_t(nk) * size_t(kv_heads) * 256u);
        for (size_t i = 0; i < kc[s].size(); ++i) {
            kc[s][i] = f32_to_fp16_bits(rand_f(rng, 1.0f));
            vc[s][i] = f32_to_fp16_bits(rand_f(rng, 1.0f));
        }
        sc[s].resize(size_t(heads) * size_t(stride));
        std::memset(sc[s].data(), 0x5A, sc[s].size() * sizeof(float));
        s8a.q[s] = q[s].data(); s8a.out[s] = dummy_out;
        s8a.kc[s] = kc[s].data(); s8a.vc[s] = vc[s].data();
        s8a.at[s] = at_arr[s]; s8a.sc[s] = sc[s].data();
        s8a.keys[s] = nk; s8a.sr[s] = 0; s8a.rc[s] = 1;
        s8a.toks[s] = 1; s8a.stride[s] = stride; s8a.splits[s] = splits; s8a.rb[s] = s;
    }
    auto thunk_s8 = []() {
        ov_fp16_seqs8_scan_kernel<false>(8, 1, 16, 2, 0.0625f, s8a, nullptr, nullptr, 0);
    };
    gridDim = dim3(unsigned(kv_heads), unsigned(splits), 8u);
    std::vector<float> ref_rec(8 * kFp16RecordFloats);
    const int hot_sps[] = {0, 13, 14, 29, 30, 31};
    for (int sp : hot_sps) {
        for (int kh = 0; kh < kv_heads; ++kh) {
            for (int slot = 0; slot < 8; ++slot) {
                // Reverse-map logical (kh, sp, slot) -> linear cta -> physical (bx, by, bz)
                const int cta = slot + 8 * (kh + kv_heads * sp);
                blockIdx = dim3(unsigned(cta % kv_heads), unsigned((cta / kv_heads) % splits), unsigned(cta / (kv_heads * splits)));
                run_cta_128((slot + sp) & 3, thunk_s8);
                ref_scan_split(q[slot].data(), kc[slot].data(), vc[slot].data(),
                               heads, kv_heads, kh, sp, splits, pos_arr[slot] + 1, scale, nullptr, ref_rec.data());
                for (int hh = 0; hh < 8; ++hh) {
                    const float* got = sc[slot].data() + size_t(kh * 8 + hh) * size_t(stride) + size_t(sp) * size_t(kFp16RecordFloats);
                    const float* ref = ref_rec.data() + size_t(hh) * size_t(kFp16RecordFloats);
                    for (int el = 0; el < kFp16RecordFloats; ++el) {
                        if (f32_bits(got[el]) != f32_bits(ref[el])) {
                            std::fprintf(stderr, "SEQS8_0ULP_FAIL slot=%d kh=%d sp=%d hh=%d el=%d\n", slot, kh, sp, hh, el);
                            std::exit(57);
                        }
                    }
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    const bool fast_mutant = (argc > 1 && std::strcmp(argv[1], "fast_mutant") == 0);
    const int p_probe6[4] = {303, 303, 303, 303};
    const int p_hetero[4] = {900, 100, 303, 292};
    if (fast_mutant) {
        // Test Warp1First AND Forward schedules on Probe 6 hot splits
        run_seqs4_case("probe6_w1f", p_probe6, 32, false, false, 3);
        run_seqs4_case("probe6_fwd", p_probe6, 32, false, false, 0);
        std::printf("FIBER128_FAST_OK tiles=%d\n", g_total_tiles_checked);
        return 0;
    }
    // Full 256-CTA Probe 6 (pos=303) on both 4CTA and 2CTA kernels across all 4 schedules
    run_seqs4_case("probe6_4cta_full", p_probe6, 32, false, true, -1);
    run_seqs4_case("probe6_2cta_hot",  p_probe6, 32, true,  false, 3);
    // Heterogeneous batch {900, 100, 303, 292} (covers multi-tile + sp13/29 + sp14/30 + empty splits)
    run_seqs4_case("hetero_4cta_full", p_hetero, 32, false, true, -1);
    run_seqs4_case("hetero_2cta_hot",  p_hetero, 32, true,  false, 1);
    // Asymmetric multi-token + PROT_NONE inactive slot guard
    run_seqs4_asymmetric_multitok_guard();
    // DirectSplit1=true + PerHead128 parity
    run_direct1_ph128_parity();
    // Dense window + Selected with -1 holes
    run_dense_and_selected_cases();
    // 5th scan kernel: seqs8 heterogeneous 8-slot 0-ULP parity
    run_seqs8_case();
    if (g_total_tiles_checked < 150) {
        std::fprintf(stderr, "TOO_FEW_TILES_CHECKED=%d\n", g_total_tiles_checked);
        return 59;
    }
    std::printf("FIBER128_OK tiles=%d\n", g_total_tiles_checked);
    return 0;
}
"""
    return prelude + "\n" + combined + "\n" + driver


def build_env_2cta_test_cpp(hip_src: str) -> str:
    clean = strip_comments(hip_src)
    fn_code = extract_function(clean, "qsa_fp16_scan_2cta_enabled")
    if fn_code is None:
        raise AssertionError("R3_ENV_2CTA_MISSING: cannot extract qsa_fp16_scan_2cta_enabled")
    return (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n\n"
        + fn_code
        + "\nint main() { std::printf(\"%d\\n\", qsa_fp16_scan_2cta_enabled() ? 1 : 0); return 0; }\n"
    )


def build_host_dispatch_test_cpp(hip_src: str) -> str:
    clean = strip_comments(hip_src)
    needed_structs = ["Fp16Seqs8ScanArgs", "Fp16Seqs8MergeArgs"]
    needed_fns = [
        "fp16_split_step_env",
        "fp16_seqs_step64_enabled",
        "fp16_seqs8_enabled",
        "fp16_direct1_max_env",
        "qsa_fp16_scan_2cta_enabled",
        "calc_fp16_split_count",
        "calc_fp16_seqs_split_count",
        "attend_fp16_seqs_musa",
    ]
    parts: List[str] = []
    for st in needed_structs:
        sc = extract_struct(clean, st, include_static_assert=False)
        if sc is None:
            raise AssertionError(f"Missing struct {st}")
        parts.append(sc)
    for fn in needed_fns:
        fc = extract_function(clean, fn)
        if fc is None:
            raise AssertionError(f"Missing function {fn} for host dispatch CCT")
        parts.append(fc)

    body = "\n".join(parts)

    def _rew(callee: str, tmpl: str, cfg: str, args: str) -> str:
        full_name = f"{callee}<{tmpl}>" if tmpl else callee
        return f'record_launch("{full_name}", {cfg})'

    body = rewrite_triple_chevron(body, _rew)

    hpp_src = HPP_PATH.read_text(encoding="utf-8")
    hpp_clean = strip_comments(hpp_src)
    row_struct = extract_struct(hpp_clean, "Fp16SeqsRow", include_static_assert=False)
    seqs_struct = extract_struct(hpp_clean, "Fp16Seqs", include_static_assert=False)
    assert row_struct and seqs_struct

    return (
        r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct dim3 {
    unsigned int x = 1, y = 1, z = 1;
    constexpr dim3() = default;
    constexpr dim3(unsigned int ax, unsigned int ay = 1, unsigned int az = 1) : x(ax), y(ay), z(az) {}
};
using hipStream_t = void*;
static inline hipStream_t fp16_stream(void* s) noexcept { return s; }
static inline void fp16_check(const char*) noexcept {}

static constexpr int kFp16RecordFloats = 258;
static constexpr int kFp16MaxSplits = 64;

"""
        + row_struct
        + "\n"
        + seqs_struct
        + r"""

struct LaunchRec {
    std::string name;
    unsigned gx, gy, gz, bx, by, bz;
};
static std::vector<LaunchRec> g_launches;

static inline void record_launch(const char* name, dim3 g, dim3 b, size_t /*smem*/, hipStream_t /*st*/) {
    g_launches.push_back({name, g.x, g.y, g.z, b.x, b.y, b.z});
}

"""
        + body
        + r"""

static void run_case(const char* tag, int count, int room, bool with_score, bool with_ph128) {
    static float dummy_q[16], dummy_o[16], dummy_sc[16], dummy_qg[16];
    static uint16_t dummy_k[16], dummy_v[16];
    static uint8_t dummy_ph[16];

    Fp16Seqs seqs{};
    seqs.n = count;
    for (int i = 0; i < count; ++i) {
        auto& r = seqs.row[i];
        r.q = dummy_q; r.out = dummy_o; r.k_fp16 = dummy_k; r.v_fp16 = dummy_v;
        r.keys = room; r.second_room = 0; r.room_change = 1; r.tokens = 1;
        r.score = with_score ? dummy_sc : nullptr;
        r.score_stride = with_score ? (kFp16MaxSplits * kFp16RecordFloats) : 0;
        r.row_base = i;
    }
    g_launches.clear();
    bool ph_done = false;
    attend_fp16_seqs_musa(seqs, 16, 2, 0.0625f, nullptr,
                          with_ph128 ? dummy_qg : nullptr,
                          with_ph128 ? dummy_ph : nullptr,
                          with_ph128 ? count : 0,
                          &ph_done);
    std::printf("CASE %s ph_done=%d n=%zu", tag, ph_done ? 1 : 0, g_launches.size());
    for (const auto& l : g_launches) {
        std::printf(" | %s(%u,%u,%u;%u)", l.name.c_str(), l.gx, l.gy, l.gz, l.bx);
    }
    std::printf("\n");
}

int main() {
    run_case("c1_r64_sc",    1,   64, true,  true);
    run_case("c4_r288_sc",   4,  288, true,  true);
    run_case("c4_r1024_sc",  4, 1024, true,  true);
    run_case("c4_r1024_nsc", 4, 1024, false, true);
    run_case("c8_r1024_sc",  8, 1024, true,  true);
    return 0;
}
"""
    )


def build_fallback_capture_test_cpp(fallback_src: str) -> str:
    clean = strip_comments(fallback_src)
    sp_struct = extract_struct(clean, "ScratchPool", include_static_assert=False)
    sp_fn = extract_function(clean, "scratch_pool")
    fb_fn = extract_function(clean, "herd_musa_gemm_strided_f16_fallback")
    if not (sp_struct and sp_fn and fb_fn):
        raise AssertionError("R4_FALLBACK_CAPTURE_GUARD: cannot extract ScratchPool / fallback function")

    def _rew(callee: str, tmpl: str, cfg: str, args: str) -> str:
        return f'stub_kernel("{callee}")'

    fb_fn = rewrite_triple_chevron(fb_fn, _rew)

    return (
        r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct dim3 {
    unsigned int x = 1, y = 1, z = 1;
    constexpr dim3() = default;
    constexpr dim3(unsigned int ax, unsigned int ay = 1, unsigned int az = 1) : x(ax), y(ay), z(az) {}
};
struct __half { uint16_t raw = 0; };
struct __mt_bfloat16 { uint16_t raw = 0; };
static inline float __half2float(__half) { return 1.0f; }
static inline __half __float2half(float) { return {0}; }

using mublasHandle_t = void*;
using musaStream_t = void*;
using MUstream = void*;
using musaEvent_t = void*;

enum mublasStatus_t {
    MUBLAS_STATUS_SUCCESS = 0,
    MUBLAS_STATUS_NOT_IMPLEMENTED = 1,
    MUBLAS_STATUS_MEMORY_ERROR = 2,
    MUBLAS_STATUS_INTERNAL_ERROR = 3,
};
enum mublasOperation_t { MUBLAS_OP_N = 0, MUBLAS_OP_T = 1 };
enum musaDataType_t { MUSA_R_16F = 0, MUSA_R_16BF = 1, MUSA_R_32F = 2 };
enum mublasComputeType_t {
    MUBLAS_COMPUTE_16F = 0,
    MUBLAS_COMPUTE_16F_PEDANTIC = 1,
    MUBLAS_COMPUTE_32F = 2,
};
enum mublasGemmAlgo_t { MUBLAS_GEMM_DEFAULT = 0 };
enum musaError_t { musaSuccess = 0, musaErrorMemoryAllocation = 2 };
enum musaStreamCaptureStatus {
    musaStreamCaptureStatusNone = 0,
    musaStreamCaptureStatusActive = 1,
    musaStreamCaptureStatusInvalidated = 2,
};
static constexpr unsigned musaEventDisableTiming = 2u;

struct MockOps {
    musaStream_t cur_stream = nullptr;
    musaStreamCaptureStatus cap_status = musaStreamCaptureStatusNone;
    int cur_dev = 0;
    int cnt_sync = 0;
    int cnt_malloc = 0;
    int cnt_free = 0;
    int cnt_ev_create = 0;
    int cnt_ev_record = 0;
    int cnt_wait_ev = 0;
    int cnt_blas = 0;
    int cnt_smalln_kernel = 0;
    int cnt_pack_kernel = 0;

    void reset_counts() {
        cnt_sync = cnt_malloc = cnt_free = cnt_ev_create = cnt_ev_record =
            cnt_wait_ev = cnt_blas = cnt_smalln_kernel = cnt_pack_kernel = 0;
    }
};
static MockOps g_mock;

static inline mublasStatus_t mublasGetStream(mublasHandle_t, MUstream* out) {
    *out = g_mock.cur_stream;
    return MUBLAS_STATUS_SUCCESS;
}
static inline musaError_t musaGetLastError() { return musaSuccess; }
static inline musaError_t musaGetDevice(int* d) { *d = g_mock.cur_dev; return musaSuccess; }
static inline musaError_t musaStreamIsCapturing(musaStream_t, musaStreamCaptureStatus* s) {
    *s = g_mock.cap_status;
    return musaSuccess;
}
static inline musaError_t musaEventCreateWithFlags(musaEvent_t* ev, unsigned) {
    ++g_mock.cnt_ev_create;
    *ev = reinterpret_cast<musaEvent_t>(0x1234ULL);
    return musaSuccess;
}
static inline musaError_t musaStreamSynchronize(musaStream_t) {
    ++g_mock.cnt_sync;
    return musaSuccess;
}
static inline musaError_t musaMalloc(float** p, size_t bytes) {
    ++g_mock.cnt_malloc;
    *p = static_cast<float*>(std::malloc(bytes > 0 ? bytes : 64));
    return (*p) ? musaSuccess : musaErrorMemoryAllocation;
}
static inline musaError_t musaFree(float* p) {
    ++g_mock.cnt_free;
    std::free(p);
    return musaSuccess;
}
static inline musaError_t musaStreamWaitEvent(musaStream_t, musaEvent_t, unsigned) {
    ++g_mock.cnt_wait_ev;
    return musaSuccess;
}
static inline musaError_t musaEventRecord(musaEvent_t, musaStream_t) {
    ++g_mock.cnt_ev_record;
    return musaSuccess;
}
static inline void stub_kernel(const char* name) {
    if (std::strcmp(name, "gemm_tn_f16_f32_small_n_kernel") == 0) ++g_mock.cnt_smalln_kernel;
    else ++g_mock.cnt_pack_kernel;
}
static inline mublasStatus_t mublasHgemm(
    mublasHandle_t, mublasOperation_t, mublasOperation_t, int, int, int,
    const __half*, const __half*, int, const __half*, int, const __half*, __half*, int) {
    ++g_mock.cnt_blas; return MUBLAS_STATUS_SUCCESS;
}
static inline mublasStatus_t mublasHgemmStridedBatched(
    mublasHandle_t, mublasOperation_t, mublasOperation_t, int, int, int,
    const __half*, const __half*, int, long long, const __half*, int, long long,
    const __half*, __half*, int, long long, int) {
    ++g_mock.cnt_blas; return MUBLAS_STATUS_SUCCESS;
}
static inline mublasStatus_t mublasGemmEx(
    mublasHandle_t, mublasOperation_t, mublasOperation_t, int, int, int,
    const void*, const void*, musaDataType_t, int, const void*, musaDataType_t, int,
    const void*, void*, musaDataType_t, int, mublasComputeType_t, mublasGemmAlgo_t) {
    ++g_mock.cnt_blas; return MUBLAS_STATUS_SUCCESS;
}
static inline mublasStatus_t mublasGemmStridedBatchedEx(
    mublasHandle_t, mublasOperation_t, mublasOperation_t, int, int, int,
    const void*, const void*, musaDataType_t, int, long long,
    const void*, musaDataType_t, int, long long,
    const void*, void*, musaDataType_t, int, long long, int,
    mublasComputeType_t, mublasGemmAlgo_t) {
    ++g_mock.cnt_blas; return MUBLAS_STATUS_SUCCESS;
}

"""
        + sp_struct
        + "\n"
        + sp_fn
        + "\n"
        + fb_fn
        + r"""

static void check_lock_released(int dev, const char* tag) {
    if (__atomic_load_n(&scratch_pool(dev).lock, __ATOMIC_ACQUIRE)) {
        std::fprintf(stderr, "LOCK_LEAK on %s (dev=%d): pool.lock still held after return!\n", tag, dev);
        std::exit(61);
    }
}

int main() {
    float alpha = 1.0f, beta = 0.0f;
    uint16_t bufA[64] = {}, bufB[64] = {};
    float bufC[64] = {};
    musaStream_t stA = reinterpret_cast<musaStream_t>(0x1001ULL);
    musaStream_t stB = reinterpret_cast<musaStream_t>(0x2002ULL);

    // Row 1: Cold pool (dev=0) + Active capture -> MUST return NOT_IMPLEMENTED, 0 ops, lock released!
    g_mock.cur_dev = 0; g_mock.cur_stream = stA; g_mock.cap_status = musaStreamCaptureStatusActive;
    g_mock.reset_counts();
    mublasStatus_t r1 = herd_musa_gemm_strided_f16_fallback(
        nullptr, MUBLAS_OP_N, MUBLAS_OP_N, 64, 64, 32, &alpha,
        bufA, MUSA_R_16F, 64, 64*32, bufB, MUSA_R_16F, 32, 32*64,
        &beta, bufC, MUSA_R_32F, 64, 64*64, 2, MUBLAS_COMPUTE_32F);
    check_lock_released(0, "row1_cold_capture");
    if (r1 != MUBLAS_STATUS_NOT_IMPLEMENTED || g_mock.cnt_sync || g_mock.cnt_malloc ||
        g_mock.cnt_ev_create || g_mock.cnt_pack_kernel || g_mock.cnt_blas ||
        scratch_pool(0).ptr != nullptr || scratch_pool(0).has_last) {
        std::fprintf(stderr, "ROW1_FAIL r=%d sync=%d mal=%d ev=%d pk=%d blas=%d\n",
                     int(r1), g_mock.cnt_sync, g_mock.cnt_malloc, g_mock.cnt_ev_create, g_mock.cnt_pack_kernel, g_mock.cnt_blas);
        return 62;
    }

    // Row 2: Non-capture warm-up on dev=0, stA -> succeeds, allocates pool, records done_ev, releases lock
    g_mock.cur_dev = 0; g_mock.cur_stream = stA; g_mock.cap_status = musaStreamCaptureStatusNone;
    g_mock.reset_counts();
    mublasStatus_t r2 = herd_musa_gemm_strided_f16_fallback(
        nullptr, MUBLAS_OP_N, MUBLAS_OP_N, 64, 64, 32, &alpha,
        bufA, MUSA_R_16F, 64, 64*32, bufB, MUSA_R_16F, 32, 32*64,
        &beta, bufC, MUSA_R_32F, 64, 64*64, 2, MUBLAS_COMPUTE_32F);
    check_lock_released(0, "row2_noncap_warmup");
    if (r2 != MUBLAS_STATUS_SUCCESS || g_mock.cnt_malloc != 1 || g_mock.cnt_ev_create != 1 ||
        g_mock.cnt_ev_record != 1 || g_mock.cnt_blas != 1 || g_mock.cnt_pack_kernel != 2 ||
        !scratch_pool(0).has_last || scratch_pool(0).last_stream != stA) {
        std::fprintf(stderr, "ROW2_FAIL r=%d mal=%d evc=%d evr=%d blas=%d pk=%d\n",
                     int(r2), g_mock.cnt_malloc, g_mock.cnt_ev_create, g_mock.cnt_ev_record, g_mock.cnt_blas, g_mock.cnt_pack_kernel);
        return 63;
    }
    float* saved_ptr = scratch_pool(0).ptr;
    size_t saved_bytes = scratch_pool(0).bytes;

    // Row 3: HOT pool (bytes >= need_bytes), SAME stream stA, Active capture -> MUST NOT bake pool.ptr!
    g_mock.cur_dev = 0; g_mock.cur_stream = stA; g_mock.cap_status = musaStreamCaptureStatusActive;
    g_mock.reset_counts();
    mublasStatus_t r3 = herd_musa_gemm_strided_f16_fallback(
        nullptr, MUBLAS_OP_N, MUBLAS_OP_N, 32, 32, 16, &alpha,
        bufA, MUSA_R_16F, 32, 32*16, bufB, MUSA_R_16F, 16, 16*32,
        &beta, bufC, MUSA_R_32F, 32, 32*32, 2, MUBLAS_COMPUTE_32F);
    check_lock_released(0, "row3_hot_same_stream_capture");
    if (r3 != MUBLAS_STATUS_NOT_IMPLEMENTED || g_mock.cnt_sync || g_mock.cnt_malloc ||
        g_mock.cnt_wait_ev || g_mock.cnt_ev_record || g_mock.cnt_pack_kernel || g_mock.cnt_blas ||
        scratch_pool(0).ptr != saved_ptr || scratch_pool(0).bytes != saved_bytes) {
        std::fprintf(stderr, "ROW3_FAIL hot-same-stream capture leaked! r=%d sync=%d pk=%d blas=%d\n",
                     int(r3), g_mock.cnt_sync, g_mock.cnt_pack_kernel, g_mock.cnt_blas);
        return 64;
    }

    // Row 4: HOT pool, CROSS stream stB != stA (old code called illegal musaStreamSynchronize(stA)!), Active capture
    g_mock.cur_dev = 0; g_mock.cur_stream = stB; g_mock.cap_status = musaStreamCaptureStatusActive;
    g_mock.reset_counts();
    mublasStatus_t r4 = herd_musa_gemm_strided_f16_fallback(
        nullptr, MUBLAS_OP_N, MUBLAS_OP_N, 32, 32, 16, &alpha,
        bufA, MUSA_R_16F, 32, 32*16, bufB, MUSA_R_16F, 16, 16*32,
        &beta, bufC, MUSA_R_32F, 32, 32*32, 2, MUBLAS_COMPUTE_32F);
    check_lock_released(0, "row4_hot_cross_stream_capture");
    if (r4 != MUBLAS_STATUS_NOT_IMPLEMENTED || g_mock.cnt_sync || g_mock.cnt_wait_ev ||
        g_mock.cnt_pack_kernel || g_mock.cnt_blas || scratch_pool(0).last_stream != stA) {
        std::fprintf(stderr, "ROW4_FAIL hot-cross-stream capture! r=%d sync=%d wait=%d pk=%d blas=%d\n",
                     int(r4), g_mock.cnt_sync, g_mock.cnt_wait_ev, g_mock.cnt_pack_kernel, g_mock.cnt_blas);
        return 65;
    }

    // Row 5: HOT pool + musaStreamCaptureStatusInvalidated (!= None) -> MUST also fail-closed!
    g_mock.cur_dev = 0; g_mock.cur_stream = stB; g_mock.cap_status = musaStreamCaptureStatusInvalidated;
    g_mock.reset_counts();
    mublasStatus_t r5 = herd_musa_gemm_strided_f16_fallback(
        nullptr, MUBLAS_OP_N, MUBLAS_OP_N, 32, 32, 16, &alpha,
        bufA, MUSA_R_16F, 32, 32*16, bufB, MUSA_R_16F, 16, 16*32,
        &beta, bufC, MUSA_R_32F, 32, 32*32, 2, MUBLAS_COMPUTE_32F);
    check_lock_released(0, "row5_invalidated_capture");
    if (r5 != MUBLAS_STATUS_NOT_IMPLEMENTED || g_mock.cnt_sync || g_mock.cnt_pack_kernel || g_mock.cnt_blas) {
        std::fprintf(stderr, "ROW5_FAIL invalidated capture r=%d sync=%d\n", int(r5), g_mock.cnt_sync);
        return 66;
    }

    // Row 6: Zero-scratch small-N fast path under Active capture MUST still succeed without touching ScratchPool!
    g_mock.cur_dev = 0; g_mock.cur_stream = stB; g_mock.cap_status = musaStreamCaptureStatusActive;
    g_mock.reset_counts();
    mublasStatus_t r6 = herd_musa_gemm_strided_f16_fallback(
        nullptr, MUBLAS_OP_T, MUBLAS_OP_N, 64, 16, 32, &alpha,
        bufA, MUSA_R_16F, 32, 32*64, bufB, MUSA_R_16F, 32, 32*16,
        &beta, bufC, MUSA_R_32F, 64, 64*16, 2, MUBLAS_COMPUTE_32F);
    check_lock_released(0, "row6_smalln_capture");
    if (r6 != MUBLAS_STATUS_SUCCESS || g_mock.cnt_smalln_kernel != 1 || g_mock.cnt_sync || g_mock.cnt_pack_kernel) {
        std::fprintf(stderr, "ROW6_FAIL small-N zero-scratch path broken under capture! r=%d sm=%d\n",
                     int(r6), g_mock.cnt_smalln_kernel);
        return 67;
    }

    // Row 7: Re-entry immediately after failed captures on non-capture cross-stream stB -> WaitEvent, 0 sync, SUCCESS!
    g_mock.cur_dev = 0; g_mock.cur_stream = stB; g_mock.cap_status = musaStreamCaptureStatusNone;
    g_mock.reset_counts();
    mublasStatus_t r7 = herd_musa_gemm_strided_f16_fallback(
        nullptr, MUBLAS_OP_N, MUBLAS_OP_N, 32, 32, 16, &alpha,
        bufA, MUSA_R_16F, 32, 32*16, bufB, MUSA_R_16F, 16, 16*32,
        &beta, bufC, MUSA_R_32F, 32, 32*32, 2, MUBLAS_COMPUTE_32F);
    check_lock_released(0, "row7_noncap_cross_stream");
    if (r7 != MUBLAS_STATUS_SUCCESS || g_mock.cnt_sync != 0 || g_mock.cnt_wait_ev != 1 ||
        g_mock.cnt_ev_record != 1 || g_mock.cnt_blas != 1 || scratch_pool(0).last_stream != stB) {
        std::fprintf(stderr, "ROW7_FAIL noncap cross-stream r=%d sync=%d wait=%d evr=%d blas=%d\n",
                     int(r7), g_mock.cnt_sync, g_mock.cnt_wait_ev, g_mock.cnt_ev_record, g_mock.cnt_blas);
        return 68;
    }

    std::free(scratch_pool(0).ptr);
    scratch_pool(0).ptr = nullptr;
    std::printf("FALLBACK_CAPTURE_OK\n");
    return 0;
}
"""
    )


# ===========================================================================
# 4. Unittest Suite (Compact Table-Driven CCT across R1..R5)
# ===========================================================================

class TestWaveX41QsaFp16Determinism(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hip_src = HIP_PATH.read_text(encoding="utf-8")
        cls.fb_src = FALLBACK_PATH.read_text(encoding="utf-8")

    # ---- Test 1: Static Contract Audit ({R1, R2, R3, R4}) ----
    def test_r1_r4_static_contract_audit(self) -> None:
        errs = audit_static(self.hip_src, self.fb_src)
        self.assertEqual(errs, [], f"Static contract audit failed:\n" + "\n".join(errs))

    # ---- Test 2: Loop-Free Reduce16 0-ULP + mprotect + SIGSEGV Witness ({R1}) ----
    def test_r1_reduce16_loop_free_0ulp_and_mprotect(self) -> None:
        exe = compile_cpp20(build_reduce16_test_cpp(self.hip_src), "x41_reduce16")
        res = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"reduce16 oracle failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("REDUCE16_OK", res.stdout)

        # Positive SIGSEGV witness proving PROT_NONE guard pages actively trap OOB reads
        wit = subprocess.run([str(exe), "sigsegv_witness"], capture_output=True, text=True, check=False)
        self.assertEqual(
            wit.returncode,
            -signal.SIGSEGV,
            f"Positive SIGSEGV witness failed to trap with SIGSEGV: rc={wit.returncode}",
        )

    # ---- Test 3: Split-Outer CTA Bijection & Wave-0 Invariants ({R2}) ----
    def test_r2_split_outer_cta_bijection_and_wave0_invariants(self) -> None:
        exe = compile_cpp20(build_decode_cta_test_cpp(self.hip_src), "x41_decode_cta")
        res = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"decode_cta bijection failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("DECODE_CTA_OK", res.stdout)

    # ---- Test 4: 128-Fiber ucontext Scan Oracle + Barrier-Epoch + 0x5A Poison + mprotect ({R1, R2, R3}) ----
    def test_r1_r2_r3_fiber128_scan_oracle_barrier_epoch_and_mprotect(self) -> None:
        exe = compile_cpp20(build_fiber128_scan_test_cpp(self.hip_src), "x41_fiber128_scan")
        res = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"128-fiber scan oracle failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("FIBER128_OK", res.stdout)

    def _run_env_2cta_cct(self, hip_src: str, tag: str) -> None:
        env_exe = compile_cpp20(build_env_2cta_test_cpp(hip_src), tag)
        env_table: Sequence[Tuple[Optional[str], bool, Optional[str]]] = (
            (None, True, "0"),
            ("", True, "0"),
            ("0", True, "0"),
            ("1", True, "1"),
            ("2", False, None),
            ("-1", False, None),
            ("01", False, None),
            ("10", False, None),
            ("1 ", False, None),
            (" 1", False, None),
            ("true", False, None),
            ("false", False, None),
            ("yes", False, None),
        )
        for val, ok, exp_out in env_table:
            env = os.environ.copy()
            if val is None:
                env.pop(ENV_2CTA, None)
            else:
                env[ENV_2CTA] = val
            r = subprocess.run([str(env_exe)], env=env, capture_output=True, text=True, check=False)
            if ok:
                self.assertEqual(r.returncode, 0, f"{ENV_2CTA}={val!r} failed: stderr={r.stderr!r}")
                self.assertEqual(r.stdout.strip(), exp_out, f"{ENV_2CTA}={val!r} mismatch")
            else:
                self.assertLess(
                    r.returncode,
                    0,
                    f"{ENV_2CTA}={val!r} must SIGABRT (got rc={r.returncode}, out={r.stdout!r})",
                )
                self.assertIn(
                    ENV_2CTA,
                    r.stderr,
                    f"{ENV_2CTA}={val!r} stderr must name {ENV_2CTA}: {r.stderr!r}",
                )

    # ---- Test 5: Fail-Closed HERD_MUSA_QSA_FP16_SCAN_2CTA Env CCT + Host Dispatch CCT ({R2, R3}) ----
    def test_r3_env_2cta_and_host_dispatch_cct(self) -> None:
        # Part A: 13-point Env CCT table
        self._run_env_2cta_cct(self.hip_src, "x41_env_2cta")

        # Part B: 6-env-config x 5-shape = 30-point Host Dispatch CCT table
        disp_exe = compile_cpp20(build_host_dispatch_test_cpp(self.hip_src), "x41_host_disp")
        # Table: (scan_2cta, direct1_max, seqs8, expected_substrings_by_case)
        disp_table = (
            (
                None, "0", "0",
                {
                    "c1_r64_sc":    "ov_fp16_seqs4_scan_kernel<true>(2,1,1;128)",
                    "c4_r288_sc":   "ov_fp16_seqs4_scan_kernel<false>(2,9,4;128) | ov_fp16_seqs4_merge_kernel(16,4,1;256)",
                    "c4_r1024_sc":  "ov_fp16_seqs4_scan_kernel<false>(2,32,4;128) | ov_fp16_seqs4_merge_kernel(16,4,1;256)",
                    "c4_r1024_nsc": "ov_fp16_seqs4_scan_kernel<true>(2,1,4;128)",
                    "c8_r1024_sc":  "ov_fp16_seqs4_scan_kernel<false>(2,32,4;128) | ov_fp16_seqs4_merge_kernel(16,4,1;256) | ov_fp16_seqs4_scan_kernel<false>(2,32,4;128)",
                },
            ),
            (
                "0", "0", "0",
                {
                    "c1_r64_sc":    "ov_fp16_seqs4_scan_kernel<true>(2,1,1;128)",
                    "c4_r1024_sc":  "ov_fp16_seqs4_scan_kernel<false>(2,32,4;128) | ov_fp16_seqs4_merge_kernel(16,4,1;256)",
                    "c4_r1024_nsc": "ov_fp16_seqs4_scan_kernel<true>(2,1,4;128)",
                },
            ),
            (
                "1", "0", "0",
                {
                    "c1_r64_sc":    "ov_fp16_seqs4_scan_2cta_kernel<true>(2,1,1;128)",
                    "c4_r288_sc":   "ov_fp16_seqs4_scan_2cta_kernel<false>(2,9,4;128) | ov_fp16_seqs4_merge_kernel(16,4,1;256)",
                    "c4_r1024_sc":  "ov_fp16_seqs4_scan_2cta_kernel<false>(2,32,4;128) | ov_fp16_seqs4_merge_kernel(16,4,1;256)",
                    "c4_r1024_nsc": "ov_fp16_seqs4_scan_2cta_kernel<true>(2,1,4;128)",
                    "c8_r1024_sc":  "ov_fp16_seqs4_scan_2cta_kernel<false>(2,32,4;128) | ov_fp16_seqs4_merge_kernel(16,4,1;256) | ov_fp16_seqs4_scan_2cta_kernel<false>(2,32,4;128)",
                },
            ),
            (
                # Interaction: SCAN_2CTA=1 + DIRECT1_MAX=512 -> <=512 stays direct1_qhead, >512 uses 2cta!
                "1", "512", "0",
                {
                    "c1_r64_sc":    "ov_fp16_seqs4_direct1_qhead_kernel(16,1,1;128)",
                    "c4_r288_sc":   "ov_fp16_seqs4_direct1_qhead_kernel(16,4,1;128)",
                    "c4_r1024_sc":  "ov_fp16_seqs4_scan_2cta_kernel<false>(2,32,4;128) | ov_fp16_seqs4_merge_kernel(16,4,1;256)",
                    "c4_r1024_nsc": "ov_fp16_seqs4_scan_2cta_kernel<true>(2,1,4;128)",
                },
            ),
            (
                # Interaction: SCAN_2CTA=1 + SEQS8=1 -> count=8 stays seqs8, count=4 uses 2cta!
                "1", "0", "1",
                {
                    "c4_r1024_sc":  "ov_fp16_seqs4_scan_2cta_kernel<false>(2,32,4;128)",
                    "c8_r1024_sc":  "ov_fp16_seqs8_scan_kernel<false>(2,32,8;128) | ov_fp16_seqs8_merge_kernel(16,8,1;256)",
                },
            ),
        )
        for v_2cta, v_d1, v_s8, expectations in disp_table:
            env = os.environ.copy()
            for k in (ENV_2CTA, ENV_DIRECT1, ENV_SEQS8, ENV_STEP64, ENV_SPLIT_STEP):
                env.pop(k, None)
            if v_2cta is not None:
                env[ENV_2CTA] = v_2cta
            env[ENV_DIRECT1] = v_d1
            env[ENV_SEQS8] = v_s8
            r = subprocess.run([str(disp_exe)], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(r.returncode, 0, f"dispatch CCT failed ({v_2cta},{v_d1},{v_s8}): {r.stderr}")
            lines = {ln.split()[1]: ln for ln in r.stdout.splitlines() if ln.startswith("CASE ")}
            for cname, exp_sub in expectations.items():
                self.assertIn(cname, lines)
                self.assertIn(
                    exp_sub,
                    lines[cname],
                    f"Dispatch mismatch env=({v_2cta},{v_d1},{v_s8}) case={cname}:\n"
                    f"  got: {lines[cname]}\n  exp: {exp_sub}",
                )

    # ---- Test 6: ScratchPool Capture Fail-Closed CCT ({R4}) ----
    def test_r4_scratch_pool_capture_fail_closed_cct(self) -> None:
        exe = compile_cpp20(build_fallback_capture_test_cpp(self.fb_src), "x41_fallback_cap")
        res = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"ScratchPool capture CCT failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("FALLBACK_CAPTURE_OK", res.stdout)

    # ---- Test 7: 16-Mutant Single-Fault Adversarial Kill Matrix ({R1..R5}) ----
    def test_r5_adversarial_single_fault_mutant_kill_matrix(self) -> None:
        # First confirm clean baseline passes static audit so mutants are genuine differential kills.
        base_errs = audit_static(self.hip_src, self.fb_src)
        self.assertEqual(base_errs, [], f"Baseline must pass static audit before mutation testing:\n{base_errs}")

        def mutate_fn(src: str, fn_name: str, transform) -> str:
            clean = strip_comments(src)
            sp = extract_function_span(clean, fn_name)
            self.assertIsNotNone(sp, f"Mutant anchor function `{fn_name}` missing")
            s, b, e = sp
            return clean[:s] + transform(clean[s:e]) + clean[e:]

        # === Part A: 7 Static Single-Fault Mutants (killed by exact rule ID) ===
        static_mutants: List[Tuple[str, str, str, str]] = [
            (
                "SM1_REDUCE16_HAS_LOOP",
                mutate_fn(
                    self.hip_src,
                    "fp16_reduce16_sum_strided",
                    lambda f: re.sub(r"\{.*\}", "{ float s = 0.0f; for (int i = 0; i < count; ++i) s += base[i * Stride]; return s; }", f, flags=re.S),
                ),
                self.fb_src,
                "R1_REDUCE16_NO_LOOP",
            ),
            (
                "SM2_SCAN_CORE_MISSING_POST_SUM_SYNC",
                mutate_fn(
                    self.hip_src,
                    "ov_fp16_scan_core",
                    lambda f: re.sub(
                        r"(fp16_reduce16_sum_strided\s*<\s*8\s*>.*?sm\.s_ts\s*\[\s*tid\s*\]\.y\s*=[^;]+;\s*\}(?:\s*\})?)\s*__syncthreads\s*\(\s*\)\s*;",
                        r"\1",
                        f,
                        count=1,
                        flags=re.S,
                    ),
                ),
                self.fb_src,
                "R1_SCAN_CORE_POST_SUM_SYNC",
            ),
            (
                "SM3_SEQS4_DROP_DECODE_CTA",
                mutate_fn(
                    self.hip_src,
                    "ov_fp16_seqs4_scan_kernel",
                    lambda f: re.sub(
                        r"fp16_decode_split_outer_cta\s*\([^;]+\)\s*;",
                        "kh = int(blockIdx.x); split = int(blockIdx.y); z = int(blockIdx.z);",
                        f,
                    ),
                ),
                self.fb_src,
                "R2_KERNEL_DECODE_CALL",
            ),
            (
                "SM4_SELECTED_DROP_DECODE_CTA",
                mutate_fn(
                    self.hip_src,
                    "ov_fp16_selected_kernel",
                    lambda f: re.sub(
                        r"fp16_decode_split_outer_cta\s*\([^;]+\)\s*;",
                        "kh = int(blockIdx.x); split = int(blockIdx.y); r = int(blockIdx.z);",
                        f,
                    ),
                ),
                self.fb_src,
                "R2_KERNEL_DECODE_CALL",
            ),
            (
                "SM5_HOST_GRID_AXES_MUTATED",
                mutate_fn(
                    self.hip_src,
                    "attend_fp16_seqs_musa",
                    lambda f: re.sub(
                        r"dim3\s*\(\s*unsigned\s*\(\s*kv_heads\s*\)\s*,\s*unsigned\s*\(\s*max_sp\s*\)\s*,\s*unsigned\s*\(\s*chunk\s*\*\s*max_tok\s*\)\s*\)",
                        "dim3(unsigned(chunk * max_tok), unsigned(kv_heads), unsigned(max_sp))",
                        f,
                        count=1,
                    ),
                ),
                self.fb_src,
                "R2_HOST_GRID_PRESERVED",
            ),
            (
                "SM6_2CTA_WRONG_LAUNCH_BOUNDS",
                mutate_fn(
                    self.hip_src,
                    "ov_fp16_seqs4_scan_2cta_kernel",
                    lambda f: re.sub(r"__launch_bounds__\s*\(\s*128\s*,\s*2\s*\)", "__launch_bounds__(128, 4)", f, count=1),
                ),
                self.fb_src,
                "R3_2CTA_LAUNCH_BOUNDS",
            ),
            (
                "SM7_FALLBACK_CAPTURE_GUARD_REMOVED",
                self.hip_src,
                mutate_fn(
                    self.fb_src,
                    "herd_musa_gemm_strided_f16_fallback",
                    lambda f: re.sub(
                        r"if\s*\(\s*capturing\s*\)\s*\{\s*(?:pool\.release\s*\(\s*\)\s*;\s*)?return\s+MUBLAS_STATUS_NOT_IMPLEMENTED\s*;\s*\}",
                        "",
                        f,
                        count=1,
                        flags=re.S,
                    ),
                ),
                "R4_FALLBACK_CAPTURE_GUARD",
            ),
        ]
        for mname, m_hip, m_fb, exp_rule in static_mutants:
            errs = audit_static(m_hip, m_fb)
            self.assertTrue(
                any(exp_rule in e for e in errs),
                f"Static mutant {mname} NOT killed by expected rule {exp_rule}! errs={errs}",
            )

        # === Part B: 9 Live-Compiled Dynamic Single-Fault Mutants ===
        # DM1: Tree re-association in fp16_reduce16_sum_strided (loop-free, still violates 0-ULP order!)
        dm1_hip = mutate_fn(
            self.hip_src,
            "fp16_reduce16_sum_strided",
            lambda f: re.sub(
                r"\{.*\}",
                "{ auto g = [&](int i){ return (i < count) ? base[i * Stride] : 0.0f; }; "
                "return (((g(0)+g(1))+(g(2)+g(3)))+((g(4)+g(5))+(g(6)+g(7)))) + "
                "(((g(8)+g(9))+(g(10)+g(11)))+((g(12)+g(13))+(g(14)+g(15)))); }",
                f,
                flags=re.S,
            ),
        )
        r_dm1 = subprocess.run([str(compile_cpp20(build_reduce16_test_cpp(dm1_hip), "x41_dm1"))], capture_output=True, text=True)
        self.assertNotEqual(r_dm1.returncode, 0, "DM1 tree-reassociation mutant escaped!")

        # DM2: Branchless masked OOB read (`base[1*Stride] * float(count>1)`) -> real hardware SIGSEGV on PROT_NONE!
        dm2_hip = mutate_fn(
            self.hip_src,
            "fp16_reduce16_sum_strided",
            lambda f: re.sub(
                r"\{.*\}",
                "{ if (count <= 0) return 0.0f; float s = base[0 * Stride]; "
                "s += base[1 * Stride] * ((count > 1) ? 1.0f : 0.0f); return s; }",
                f,
                flags=re.S,
            ),
        )
        r_dm2 = subprocess.run([str(compile_cpp20(build_reduce16_test_cpp(dm2_hip), "x41_dm2"))], capture_output=True, text=True)
        self.assertEqual(
            r_dm2.returncode,
            -signal.SIGSEGV,
            f"DM2 OOB read mutant did not SIGSEGV: rc={r_dm2.returncode}, stderr={r_dm2.stderr!r}",
        )

        # DM3: Decode CTA split-inner (reverts Fix-1!)
        dm3_hip = mutate_fn(
            self.hip_src,
            "fp16_decode_split_outer_cta",
            lambda f: re.sub(r"\{.*\}", "{ kh = int(blockIdx.x); split = int(blockIdx.y); z = int(blockIdx.z); }", f, flags=re.S),
        )
        r_dm3 = subprocess.run([str(compile_cpp20(build_decode_cta_test_cpp(dm3_hip), "x41_dm3"))], capture_output=True, text=True)
        self.assertNotEqual(r_dm3.returncode, 0, "DM3 split-inner CTA mutant escaped!")

        # DM4: Decode CTA swapped inner axes (kh innermost instead of z)
        dm4_hip = mutate_fn(
            self.hip_src,
            "fp16_decode_split_outer_cta",
            lambda f: re.sub(
                r"\{.*\}",
                "{ const int gx = int(gridDim.x), gy = int(gridDim.y), gz = int(gridDim.z); "
                "const int cta = int(blockIdx.x) + gx * (int(blockIdx.y) + gy * int(blockIdx.z)); "
                "kh = cta % gx; const int rem = cta / gx; z = rem % gz; split = rem / gz; }",
                f,
                flags=re.S,
            ),
        )
        r_dm4 = subprocess.run([str(compile_cpp20(build_decode_cta_test_cpp(dm4_hip), "x41_dm4"))], capture_output=True, text=True)
        self.assertNotEqual(r_dm4.returncode, 0, "DM4 swapped-axes CTA mutant escaped!")

        # DM5: Live-compiled 128-fiber ucontext kill of missing post-sum __syncthreads() in ov_fp16_scan_core!
        dm5_hip = mutate_fn(
            self.hip_src,
            "ov_fp16_scan_core",
            lambda f: re.sub(
                r"(fp16_reduce16_sum_strided\s*<\s*8\s*>.*?sm\.s_ts\s*\[\s*tid\s*\]\.y\s*=[^;]+;\s*\}(?:\s*\})?)\s*__syncthreads\s*\(\s*\)\s*;",
                r"\1",
                f,
                count=1,
                flags=re.S,
            ),
        )
        self.assertNotEqual(dm5_hip, strip_comments(self.hip_src), "DM5 failed to remove post-sum __syncthreads()")
        r_dm5 = subprocess.run(
            [str(compile_cpp20(build_fiber128_scan_test_cpp(dm5_hip), "x41_dm5")), "fast_mutant"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(r_dm5.returncode, 0, "DM5 missing post-sum __syncthreads() escaped 128-fiber simulator!")
        self.assertIn("HAZARD_DETECTED", r_dm5.stderr, f"DM5 expected HAZARD_DETECTED, got:\n{r_dm5.stderr}")

        # DM6: qsa_fp16_scan_2cta_enabled defaults ON instead of OFF -> killed by real Env CCT!
        dm6_hip = mutate_fn(
            self.hip_src,
            "qsa_fp16_scan_2cta_enabled",
            lambda f: re.sub(r"return\s+false\s*;", "return true;", f, count=1),
        )
        self.assertNotEqual(dm6_hip, strip_comments(self.hip_src), "DM6 failed to mutate default return")
        with self.assertRaises(AssertionError, msg="DM6 default-ON mutant escaped Env CCT!"):
            self._run_env_2cta_cct(dm6_hip, "x41_dm6")

        # DM7: qsa_fp16_scan_2cta_enabled fails open (returns false instead of abort on invalid) -> killed by real Env CCT!
        dm7_hip = mutate_fn(
            self.hip_src,
            "qsa_fp16_scan_2cta_enabled",
            lambda f: re.sub(r"(?:std::)?abort\s*\(\s*\)\s*;", "return false;", f, count=1),
        )
        self.assertNotEqual(dm7_hip, strip_comments(self.hip_src), "DM7 failed to mutate abort()")
        with self.assertRaises(AssertionError, msg="DM7 fail-open mutant escaped Env CCT!"):
            self._run_env_2cta_cct(dm7_hip, "x41_dm7")

        # DM8: ScratchPool hot-pool capture leak (removes early `if (capturing)` guard, leaves only `pool.bytes < need_bytes` check)
        dm8_fb = mutate_fn(
            self.fb_src,
            "herd_musa_gemm_strided_f16_fallback",
            lambda f: re.sub(
                r"if\s*\(\s*capturing\s*\)\s*\{\s*(?:pool\.release\s*\(\s*\)\s*;\s*)?return\s+MUBLAS_STATUS_NOT_IMPLEMENTED\s*;\s*\}",
                "",
                f,
                count=1,
                flags=re.S,
            ),
        )
        r_dm8 = subprocess.run([str(compile_cpp20(build_fallback_capture_test_cpp(dm8_fb), "x41_dm8"))], capture_output=True, text=True)
        self.assertNotEqual(r_dm8.returncode, 0, "DM8 hot-pool capture leak mutant escaped!")
        self.assertIn("ROW3_FAIL", r_dm8.stderr, f"DM8 expected ROW3_FAIL, got: {r_dm8.stderr}")

        # DM9: ScratchPool capture forgot `pool.release()` -> lock leak caught without deadlock!
        dm9_fb = mutate_fn(
            self.fb_src,
            "herd_musa_gemm_strided_f16_fallback",
            lambda f: re.sub(
                r"(if\s*\(\s*capturing\s*\)\s*\{)\s*pool\.release\s*\(\s*\)\s*;",
                r"\1",
                f,
                count=1,
                flags=re.S,
            ),
        )
        self.assertNotEqual(dm9_fb, strip_comments(self.fb_src), "DM9 failed to remove pool.release() in capturing guard")
        r_dm9 = subprocess.run([str(compile_cpp20(build_fallback_capture_test_cpp(dm9_fb), "x41_dm9"))], capture_output=True, text=True)
        self.assertNotEqual(r_dm9.returncode, 0, "DM9 forgot-pool-release mutant escaped!")
        self.assertIn("LOCK_LEAK", r_dm9.stderr, f"DM9 expected LOCK_LEAK, got: {r_dm9.stderr}")

        # DM10: Swapped argument order `fp16_decode_split_outer_cta(split, kh, z)` in seqs4 -> killed by 128-fiber oracle!
        dm10_hip = mutate_fn(
            self.hip_src,
            "ov_fp16_seqs4_scan_kernel",
            lambda f: re.sub(
                r"fp16_decode_split_outer_cta\s*\(\s*kh\s*,\s*split\s*,\s*z\s*\)",
                "fp16_decode_split_outer_cta(split, kh, z)",
                f,
                count=1,
            ),
        )
        self.assertNotEqual(dm10_hip, strip_comments(self.hip_src), "DM10 failed to swap kh/split args")
        r_dm10 = subprocess.run(
            [str(compile_cpp20(build_fiber128_scan_test_cpp(dm10_hip), "x41_dm10")), "fast_mutant"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(r_dm10.returncode, 0, "DM10 swapped-args CTA decode mutant escaped 128-fiber oracle!")


if __name__ == "__main__":
    unittest.main()
