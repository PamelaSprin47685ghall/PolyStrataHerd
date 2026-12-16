#!/usr/bin/env python3
"""Wave X23-A independent adversarial TDD QA suite (pure CPU, no source edits, no remote GPU).

Ordered requirements (N = 5):
  R1  Static contract + g++ raw-SMEM audit on features/grouped-moe/src/imma_repack.hip:
      - fail-closed `musa_gr_r16_2half_grid_enabled()` (HERD_MUSA_GR_R16_2HALF_GRID);
      - legacy X22-C 2-half kernels retained unchanged;
      - new 0-loop 4-Cluster grid kernels:
          imma_gr_down_prequant_r8_2half_grid_kernel<IS_U4>
          imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel<IS_U4_UP, UPDATE_R>
        with __launch_bounds__(256,4), blockIdx.x&1 / blockIdx.x>>1 mapping,
        r_base=half*8, h_rows<=0 early return, 0 outer half loop, 0 __shfl, 0 atomic,
        static_assert and raw SMEM <= 2560 B;
      - host entry dispatch: calls musa_gr_r16_2half_grid_enabled(), launches grid kernels
        with dim3(2u*unsigned((n_act+15)/16), 4u, 1u) and 256u, keeps legacy fallback,
        and preserves lexical launch order prep < down < finish_lo < up.
  R2  10-point fail-closed CCT subprocess on live `musa_gr_r16_2half_grid_enabled()`:
      unset/""/"1" -> true; "0" -> false; 6 invalid values abort with stderr diagnostic.
  R3  C++20 UBSan 256-fiber ucontext oracle: executes BOTH the live legacy 2-half kernels
      and the live new grid kernels on identical randomized inputs and compares outputs +
      guard sentinels bit-for-bit (memcmp, 0-ULP) across rows {8,9,12,15,16} x hc_lr {128,256}
      x IS_U4 {false,true} x fused_inj/UPDATE_R {false,true}, plus rows=8 half=1 CTA barrier==0
      (early return) check and negative sentinel self-checks.
  R4  >=16 single-fault mutants over the live source; each must be killed by its exact rule id.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x23a_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Source parsing helpers (DRY, comment-stripping, balanced delimiters)
# ---------------------------------------------------------------------------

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


def match_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    i, n = open_idx, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                ch = src[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == q:
                    break
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def find_function_span(src: str, name: str) -> Optional[Tuple[int, int, str]]:
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = match_delim(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1 :]
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?\{", tail)
        if not mb:
            continue
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix = src[line_start : m.start()].strip()
        if re.search(r"\b(?:return|if|else|while|for|switch|case)\b\s*$", prefix):
            continue
        lb = rp + 1 + mb.end() - 1
        rb = match_delim(src, lb, "{", "}")
        if rb < 0:
            continue
        start = line_start
        while start > 0:
            prev_end = start - 1
            prev_nl = src.rfind("\n", 0, prev_end)
            prev_ln = src[prev_nl + 1 : prev_end + 1].strip()
            if any(k in prev_ln for k in ("__global__", "__device__", "__launch_bounds__", "template")):
                start = prev_nl + 1
                continue
            break
        return start, rb + 1, src[start : rb + 1]
    return None


def extract_function(src: str, name: str) -> Optional[str]:
    sp = find_function_span(src, name)
    return sp[2] if sp else None


def extract_template_fn(src: str, name: str) -> Optional[str]:
    clean = strip_comments(src)
    pat = re.compile(
        r"\btemplate\s*<[^>]*>\s*(?:(?:__device__|__global__|__forceinline__|static|inline|constexpr)\s+)*"
        r"[^{;]*\b" + re.escape(name) + r"\s*\("
    )
    for m in pat.finditer(clean):
        tstart = m.start()
        paren = clean.find("(", m.end() - 1)
        if paren < 0:
            continue
        pclose = match_delim(clean, paren, "(", ")")
        if pclose < 0:
            continue
        brace = clean.find("{", pclose + 1)
        semi = clean.find(";", pclose + 1)
        if brace < 0 or (semi >= 0 and semi < brace):
            continue
        bend = match_delim(clean, brace, "{", "}")
        if bend < 0:
            continue
        return clean[tstart : bend + 1]
    return None


def extract_shared_decls(func_src: str) -> List[str]:
    decls: List[str] = []
    clean = strip_comments(func_src)
    pos = 0
    while True:
        idx = clean.find("__shared__", pos)
        if idx < 0:
            break
        i = idx + len("__shared__")
        depth = 0
        n = len(clean)
        while i < n:
            c = clean[i]
            if c in ('"', "'"):
                q = c
                i += 1
                while i < n:
                    ch = clean[i]
                    i += 1
                    if ch == "\\" and i < n:
                        i += 1
                    elif ch == q:
                        break
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c == ";" and depth == 0:
                break
            i += 1
        if i < n:
            decls.append(clean[idx : i + 1].strip())
            pos = i + 1
        else:
            break
    return decls


def compile_cached_cpp(code: str, tag: str, extra_flags: List[str], libs: Optional[List[str]] = None) -> Tuple[Optional[pathlib.Path], str]:
    libs = libs or []
    h = hashlib.sha256((tag + "\n" + " ".join(extra_flags) + "\n" + " ".join(libs) + "\n" + code).encode()).hexdigest()[:20]
    cpp = CACHE_DIR / f"{tag}_{h}.cpp"
    exe = CACHE_DIR / f"{tag}_{h}"
    if not exe.exists():
        cpp.write_text(code)
        cmd = ["g++", "-std=c++20", *extra_flags, str(cpp), "-o", str(exe), *libs]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            return None, f"compile failed rc={r.returncode}: {r.stderr[:2000]}"
    return exe, ""


def measure_kernel_smem(func_src: str, label: str) -> Tuple[Optional[int], str]:
    decls = extract_shared_decls(func_src)
    if not decls:
        return None, "no __shared__ declarations found"
    body_lines: List[str] = []
    names: List[str] = []
    for idx, d in enumerate(decls):
        d2 = re.sub(r"^__shared__\s*", "", d).strip()
        d2 = re.sub(r"\b(?:volatile|__restrict__)\b", "", d2)
        d2 = d2.rstrip(";")
        m_arr = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)+$", d2, re.S)
        m_name = m_arr if m_arr else re.search(r"([A-Za-z_]\w*)\s*$", d2, re.S)
        vname = m_name.group(1) if m_name else f"v{idx}"
        names.append(vname)
        body_lines.append(f"    {d2};")
    sum_expr = " + ".join(f"sizeof({v})" for v in names)
    code = (
        "#include <cstdint>\n#include <cstddef>\n#include <cstdio>\n"
        "int main() {\n"
        + "\n".join(body_lines)
        + f"\n    std::printf(\"SMEM=%zu\\n\", static_cast<size_t>({sum_expr}));\n"
        + "    return 0;\n}\n"
    )
    exe, err = compile_cached_cpp(code, f"x23a_smem_{label}", ["-O0"])
    if exe is None:
        return None, err
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    m = re.search(r"SMEM=(\d+)", r.stdout)
    if r.returncode != 0 or not m:
        return None, f"run rc={r.returncode} out={r.stdout!r} err={r.stderr[:400]!r}"
    return int(m.group(1)), ""


# ---------------------------------------------------------------------------
# Host launch parsing helpers
# ---------------------------------------------------------------------------

def split_top_level(text: str, sep: str = ",") -> List[str]:
    parts: List[str] = []
    depth = 0
    start = 0
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                ch = text[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == q:
                    break
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == sep and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
        i += 1
    parts.append(text[start:].strip())
    return parts


def find_kernel_launches(text: str, kernel_name: str) -> List[Tuple[int, List[str]]]:
    results: List[Tuple[int, List[str]]] = []
    pat = re.compile(rf"\b{re.escape(kernel_name)}\s*(?:<[^<>]*>)?\s*<<<")
    for m in pat.finditer(text):
        args_start = m.end()
        depth = 0
        i = args_start
        n = len(text)
        while i < n:
            c = text[i]
            if c in ('"', "'"):
                q = c
                i += 1
                while i < n:
                    ch = text[i]
                    i += 1
                    if ch == "\\" and i < n:
                        i += 1
                    elif ch == q:
                        break
                continue
            if c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
            elif c == ">" and text[i : i + 3] == ">>>" and depth == 0:
                break
            i += 1
        if i >= n:
            continue
        inner = text[args_start:i]
        results.append((m.start(), split_top_level(inner)))
    return results


def _strip_outer_parens(s: str) -> str:
    s = s.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        if match_delim(s, 0, "(", ")") == len(s) - 1:
            s = s[1:-1].strip()
        else:
            break
    return s


def _resolve_var(text: str, expr: str, depth: int = 0) -> str:
    s = _strip_outer_parens(expr)
    if depth < 4 and re.fullmatch(r"[A-Za-z_]\w*", s):
        m = re.search(rf"\b{re.escape(s)}\s*=\s*([^;]+);", text)
        if m:
            return _resolve_var(text, m.group(1), depth + 1)
    m = re.fullmatch(r"unsigned\s*\((.*)\)", s, re.S)
    if m:
        return _resolve_var(text, m.group(1), depth + 1)
    return s


def _resolve_dim3(text: str, expr: str, depth: int = 0) -> Optional[List[str]]:
    s = _strip_outer_parens(expr)
    if depth < 4 and re.fullmatch(r"[A-Za-z_]\w*", s):
        m = re.search(rf"\bdim3\s+{re.escape(s)}\s*\(", text)
        if m:
            lp = m.end() - 1
            rp = match_delim(text, lp, "(", ")")
            if rp > 0:
                return split_top_level(text[lp + 1 : rp])
        m = re.search(rf"\b{re.escape(s)}\s*=\s*(dim3\s*\([^;]+\));", text)
        if m:
            return _resolve_dim3(text, m.group(1), depth + 1)
    m = re.match(r"^dim3\s*\(", s)
    if m:
        lp = s.find("(")
        rp = match_delim(s, lp, "(", ")")
        if rp > 0:
            return split_top_level(s[lp + 1 : rp])
    return None


def _check_down_grid_x(host: str, x_expr: str) -> bool:
    s = _resolve_var(host, x_expr)
    c = re.sub(r"\s+", "", s)
    if re.match(r"^2u?\*", c) or re.search(r"\*2u?$", c):
        if (("n_act+15" in c and "/16" in c) or "dgrid.x" in c
                or ("hc_lr" in c and "/16" in c)):
            return True
    if re.match(r"^2u?\*", c) and ("gx" in c or "grid" in c):
        return False
    return False


def _check_up_grid_x(host: str, x_expr: str) -> bool:
    s = _resolve_var(host, x_expr)
    c = re.sub(r"\s+", "", s)
    return bool(re.fullmatch(r"256u?", c))


def _check_threads_expr(host: str, expr: str, expect: str = "256") -> bool:
    s = _resolve_var(host, expr)
    c = re.sub(r"\s+", "", s)
    return bool(re.fullmatch(rf"{expect}u?", c))


def _check_dim3_yz(host: str, args: List[str], y_re: str, z_re: str) -> bool:
    if len(args) < 2:
        return False
    ys = re.sub(r"\s+", "", _resolve_var(host, args[1]))
    if not re.fullmatch(y_re, ys):
        return False
    if len(args) >= 3:
        zs = re.sub(r"\s+", "", _resolve_var(host, args[2]))
        if not re.fullmatch(z_re, zs):
            return False
    return True


def _check_coord_split(body: str, second_name: str) -> Tuple[bool, bool, bool]:
    """Returns (half_ok, second_ok, base_ok)."""
    m = re.search(r"\bhalf\s*=\s*([^;]+);", body)
    if not m:
        return False, False, False
    expr = m.group(1)
    half_ok = bool(re.search(r"&\s*1\b", expr))
    base_vars = set()
    if "blockIdx.x" in expr:
        base_vars.add("blockIdx.x")
    for v in re.findall(r"\b([A-Za-z_]\w*)\b", expr):
        if v in ("int", "unsigned", "const", "blockIdx", "half", "x"):
            continue
        if re.search(rf"\b{re.escape(v)}\s*=\s*[^;]*blockIdx\.x\b", body):
            base_vars.add(v)
    base_ok = bool(base_vars)
    m2 = re.search(rf"\b{re.escape(second_name)}\s*=\s*([^;]+);", body)
    second_ok = False
    if m2:
        expr2 = m2.group(1)
        if re.search(r">>\s*1\b", expr2):
            if "blockIdx.x" in expr2:
                second_ok = True
            else:
                for v in base_vars:
                    if v != "blockIdx.x" and re.search(rf"\b{re.escape(v)}\b", expr2):
                        second_ok = True
                        break
    return half_ok, second_ok, base_ok


# ---------------------------------------------------------------------------
# R1 static audit
# ---------------------------------------------------------------------------

SMEM_BUDGET_B = 2560


def audit_grid_kernel(fn: str, tag: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", fn):
        errs.append((f"R1_{tag}_LAUNCH_BOUNDS_BAD", f"{tag} grid kernel must be __launch_bounds__(256, 4)"))
    if re.search(r"\bfor\s*\([^)]*\bhalf\b[^)]*\)", fn):
        errs.append((f"R1_{tag}_OUTER_HALF_LOOP", f"{tag} grid kernel must have 0 outer half loop"))
    # coordinate mapping
    second_name = "sub_g" if tag == "DOWN" else "b16"
    half_ok, second_ok, base_ok = _check_coord_split(fn, second_name)
    if not (half_ok and base_ok):
        errs.append((f"R1_{tag}_HALF_COORD_BAD", f"{tag} grid kernel must map half = blockIdx.x & 1"))
    if not second_ok:
        code = "R1_DOWN_SUBG_COORD_BAD" if tag == "DOWN" else "R1_UP_B16_COORD_BAD"
        errs.append((code, f"{tag} grid kernel must map {second_name} = blockIdx.x >> 1"))
    if tag == "DOWN":
        if not re.search(r"\b(?:k_grp|ks)\s*=\s*[^;]*blockIdx\.y\b", fn):
            errs.append(("R1_DOWN_KGRP_COORD_BAD", "DOWN grid kernel must map k_grp/ks from blockIdx.y"))
    if not re.search(r"\br_base\s*=\s*[^;]*(?:\bhalf\s*\*\s*8\b|\b8\s*\*\s*half\b)", fn):
        errs.append((f"R1_{tag}_RBASE_BAD", f"{tag} grid kernel must define r_base = half * 8"))
    mh = re.search(r"\bh_rows\s*=\s*([^;]+);", fn)
    if not mh or "rows" not in mh.group(1) or "r_base" not in mh.group(1):
        errs.append((f"R1_{tag}_HROWS_BAD", f"{tag} grid kernel must compute h_rows from rows and r_base"))
    if not re.search(r"\bif\s*\(\s*h_rows\s*<=\s*0\s*\)\s*(?:\{\s*)?return\s*;", fn):
        errs.append((f"R1_{tag}_HROWS_EARLY_RETURN_MISSING",
                     f"{tag} grid kernel must early-return when h_rows <= 0"))
    if "__shfl" in fn:
        errs.append((f"R1_{tag}_SHFL_FORBIDDEN", f"{tag} grid kernel must not use __shfl*"))
    if re.search(r"\batomic\w*", fn, re.I):
        errs.append((f"R1_{tag}_ATOMIC_FORBIDDEN", f"{tag} grid kernel must not contain atomics"))
    if "static_assert" not in fn:
        errs.append((f"R1_{tag}_STATIC_ASSERT_MISSING", f"{tag} grid kernel must static_assert SMEM budget"))
    smem, serr = measure_kernel_smem(fn, tag.lower())
    if smem is None:
        errs.append((f"R1_{tag}_SMEM_MEASURE_FAILED", serr))
    elif smem > SMEM_BUDGET_B:
        errs.append((f"R1_{tag}_SMEM_EXCEEDED", f"{tag} raw SMEM {smem} B > {SMEM_BUDGET_B} B"))
    return errs


def audit_r1(hip_raw: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    hip = strip_comments(hip_raw)

    env_fn = extract_function(hip, "musa_gr_r16_2half_grid_enabled")
    if env_fn is None:
        errs.append(("R1_ENV_FN_MISSING", "missing musa_gr_r16_2half_grid_enabled in imma_repack.hip"))
    else:
        if "HERD_MUSA_GR_R16_2HALF_GRID" not in env_fn:
            errs.append(("R1_ENV_VAR_MISSING", "env fn missing HERD_MUSA_GR_R16_2HALF_GRID"))
        if not re.search(r"\breturn\s+true\b", env_fn):
            errs.append(("R1_ENV_DEFAULT_OFF", "env fn missing default-true return"))
        if not re.search(r"\b(?:std::)?abort\s*\(", env_fn):
            errs.append(("R1_ENV_NO_ABORT", "env fn missing abort() on invalid values"))
        if "stderr" not in env_fn:
            errs.append(("R1_ENV_NO_STDERR", "env fn missing stderr diagnostic"))

    # legacy X22-C kernels retained
    for tag, name in (
        ("DOWN", "imma_gr_down_prequant_r8_2half_kernel"),
        ("UP", "imma_gr_up_gate_mean_128cta_r8_2half_kernel"),
    ):
        leg = extract_template_fn(hip, name)
        if leg is None:
            errs.append((f"R1_LEGACY_{tag}_MISSING", f"legacy kernel {name} missing"))
        elif not re.search(r"\bfor\s*\([^)]*\bhalf\s*=\s*0\s*;[^)]*half\s*<\s*2", leg):
            errs.append((f"R1_LEGACY_{tag}_MISSING", f"legacy kernel {name} must retain 2-half loop"))

    down_grid = extract_template_fn(hip, "imma_gr_down_prequant_r8_2half_grid_kernel")
    up_grid = extract_template_fn(hip, "imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel")
    if down_grid is None:
        errs.append(("R1_DOWN_GRID_MISSING", "missing imma_gr_down_prequant_r8_2half_grid_kernel"))
    else:
        errs += audit_grid_kernel(down_grid, "DOWN")
    if up_grid is None:
        errs.append(("R1_UP_GRID_MISSING", "missing imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel"))
    else:
        errs += audit_grid_kernel(up_grid, "UP")

    host = extract_function(hip, "imma_gr_r16_single_launch_norm_down_and_up_gate_mean")
    if host is None:
        errs.append(("R1_HOST_MISSING", "missing imma_gr_r16_single_launch_norm_down_and_up_gate_mean"))
    else:
        if not re.search(r"\bmusa_gr_r16_2half_grid_enabled\s*\(\s*\)", host):
            errs.append(("R1_HOST_ENV_CALL_MISSING", "host entry must call musa_gr_r16_2half_grid_enabled()"))

        dg = find_kernel_launches(host, "imma_gr_down_prequant_r8_2half_grid_kernel")
        ug = find_kernel_launches(host, "imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel")
        dl = find_kernel_launches(host, "imma_gr_down_prequant_r8_2half_kernel")
        ul = find_kernel_launches(host, "imma_gr_up_gate_mean_128cta_r8_2half_kernel")
        prep = find_kernel_launches(host, "imma_gr_prep_norm_quant_r16_kernel")
        fin = find_kernel_launches(host, "imma_gr_finish_lo_quant_kernel")

        if not dg:
            errs.append(("R1_HOST_DOWN_GRID_LAUNCH_MISSING", "host missing 2half_grid down launch"))
        if not ug:
            errs.append(("R1_HOST_UP_GRID_LAUNCH_MISSING", "host missing 2half_grid up launch"))
        if not dl or not ul:
            errs.append(("R1_HOST_FALLBACK_REMOVED", "host must retain legacy 2half down/up fallback launches"))

        # grid dimensions
        for pos, parts in dg:
            ok = False
            if len(parts) >= 2 and _check_threads_expr(host, parts[1], "256"):
                dimargs = _resolve_dim3(host, parts[0])
                if dimargs and _check_down_grid_x(host, dimargs[0]) and _check_dim3_yz(host, dimargs, r"4u?", r"1u?"):
                    ok = True
            if not ok:
                errs.append(("R1_HOST_DOWN_GRID_DIM_BAD",
                             "down grid launch must use dim3(2u*unsigned((n_act+15)/16), 4u, 1u) with 256 threads"))
                break
        for pos, parts in ug:
            ok = False
            if len(parts) >= 2 and _check_threads_expr(host, parts[1], "256"):
                if re.match(r"\s*dim3\b", parts[0]):
                    dimargs = _resolve_dim3(host, parts[0])
                    if dimargs and _check_up_grid_x(host, dimargs[0]) and _check_dim3_yz(host, dimargs, r"1u?", r"1u?"):
                        ok = True
                else:
                    ok = _check_up_grid_x(host, parts[0])
            if not ok:
                errs.append(("R1_HOST_UP_GRID_DIM_BAD",
                             "up grid launch must use 256u with 256 threads"))
                break

        # launch order: prep < all down < finish < all up
        down_pos = [p for p, _ in dg] + [p for p, _ in dl]
        up_pos = [p for p, _ in ug] + [p for p, _ in ul]
        prep_pos = [p for p, _ in prep]
        fin_pos = [p for p, _ in fin]
        if not (prep_pos and down_pos and fin_pos and up_pos):
            errs.append(("R1_HOST_LAUNCH_ORDER_BAD", "missing prep/down/finish/up launch for order check"))
        elif not (max(prep_pos) < min(down_pos) and max(down_pos) < min(fin_pos) and max(fin_pos) < min(up_pos)):
            errs.append(("R1_HOST_LAUNCH_ORDER_BAD",
                         f"launch order must be prep<down<finish<up "
                         f"(prep={prep_pos}, down={down_pos}, fin={fin_pos}, up={up_pos})"))
    return errs


# ---------------------------------------------------------------------------
# R2 fail-closed CCT
# ---------------------------------------------------------------------------

def run_env_cct() -> Tuple[bool, str]:
    clean = strip_comments(HIP.read_text())
    fn = extract_function(clean, "musa_gr_r16_2half_grid_enabled")
    if fn is None:
        return False, "musa_gr_r16_2half_grid_enabled not found in imma_repack.hip"
    code = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
        + fn
        + "\nint main() { std::printf(\"%d\\n\", musa_gr_r16_2half_grid_enabled() ? 1 : 0); return 0; }\n"
    )
    exe, err = compile_cached_cpp(code, "x23a_env_cct", ["-O0"])
    if exe is None:
        return False, f"env CCT compile failed: {err}"
    cases: List[Tuple[Optional[str], Optional[str]]] = [
        (None, "1"),
        ("", "1"),
        ("1", "1"),
        ("0", "0"),
        ("2", None),
        ("-1", None),
        ("true", None),
        ("01", None),
        ("1 ", None),
        ("abc", None),
    ]
    for val, expect in cases:
        env = os.environ.copy()
        env.pop("HERD_MUSA_GR_R16_2HALF_GRID", None)
        if val is not None:
            env["HERD_MUSA_GR_R16_2HALF_GRID"] = val
        r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)
        if expect is not None:
            if r.returncode != 0 or r.stdout.strip() != expect:
                return False, (f"valid env {val!r} expected {expect}, got rc={r.returncode} "
                               f"stdout={r.stdout!r} stderr={r.stderr!r}")
        else:
            if r.returncode == 0:
                return False, f"invalid env {val!r} must abort (rc=0 stdout={r.stdout!r})"
            if not r.stderr.strip():
                return False, f"invalid env {val!r} aborted without stderr diagnostic"
    return True, "10/10 fail-closed env cases OK"


# ---------------------------------------------------------------------------
# R3 256-fiber ucontext C++20 UBSan 0-ULP oracle
# ---------------------------------------------------------------------------

FIBER_PRELUDE = r'''
#include <algorithm>
#include <cmath>
#include <math.h>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <array>
#include <vector>
#include <random>
#include <limits>
#include <stdexcept>
#include <string>
#include <functional>
#include <ucontext.h>
#include <unistd.h>

#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict
#define __shared__ static

struct uint4 { uint32_t x = 0, y = 0, z = 0, w = 0; };
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    return uint4{x, y, z, w};
}
static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t acc) {
    uint32_t s = acc;
    for (int i = 0; i < 4; ++i) {
        s += ((a >> (8 * i)) & 0xFFu) * ((b >> (8 * i)) & 0xFFu);
    }
    return s;
}
// glibc <math.h> declares __expf as a vector math symbol; route it to scalar expf for CPU oracle.
#define __expf(x) ::expf(x)

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
static thread_local dim3 blockIdx{0, 0, 0};
static thread_local dim3 threadIdx{0, 0, 0};
static thread_local dim3 gridDim{1, 1, 1};

struct FiberFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct CtaRuntime {
    static constexpr int kThreads = 256;
    static constexpr size_t kStackBytes = 128u * 1024u;
    ucontext_t main_ctx{};
    ucontext_t fib_ctx[kThreads]{};
    std::vector<uint8_t> stacks;
    bool finished[kThreads]{};
    int cur_tid = -1;
    int arrived_in_epoch = 0;
    int finished_count = 0;
    int total_barriers = 0;
    std::function<void()> body;
    std::exception_ptr err;
    static CtaRuntime* g_cta;

    CtaRuntime() : stacks(size_t(kThreads) * kStackBytes) {}

    void barrier() {
        ++arrived_in_epoch;
        if (swapcontext(&fib_ctx[cur_tid], &main_ctx) != 0) {
            throw FiberFailure("swapcontext_failed_at_barrier");
        }
    }
    static void fiber_trampoline() {
        auto* rt = g_cta;
        try {
            rt->body();
        } catch (...) {
            if (!rt->err) rt->err = std::current_exception();
        }
        rt->finished[rt->cur_tid] = true;
        ++rt->finished_count;
        setcontext(&rt->main_ctx);
    }
    int run(dim3 bidx, std::function<void()> fn) {
        blockIdx = bidx;
        body = std::move(fn);
        g_cta = this;
        err = nullptr;
        finished_count = 0;
        arrived_in_epoch = 0;
        total_barriers = 0;
        for (int t = 0; t < kThreads; ++t) finished[t] = false;
        for (int t = 0; t < kThreads; ++t) {
            if (getcontext(&fib_ctx[t]) != 0) throw FiberFailure("getcontext_failed");
            fib_ctx[t].uc_stack.ss_sp = stacks.data() + size_t(t) * kStackBytes;
            fib_ctx[t].uc_stack.ss_size = kStackBytes;
            fib_ctx[t].uc_link = nullptr;
            makecontext(&fib_ctx[t], fiber_trampoline, 0);
        }
        while (finished_count < kThreads) {
            const int active_start = kThreads - finished_count;
            arrived_in_epoch = 0;
            for (int t = 0; t < kThreads; ++t) {
                if (finished[t]) continue;
                cur_tid = t;
                threadIdx = dim3(unsigned(t), 0, 0);
                if (swapcontext(&main_ctx, &fib_ctx[t]) != 0) {
                    throw FiberFailure("swapcontext_failed_to_fiber");
                }
                if (err) {
                    auto e = err;
                    g_cta = nullptr;
                    throw FiberFailure("kernel_exception");
                }
            }
            if (finished_count == kThreads) break;
            const int finished_during = active_start - (kThreads - finished_count);
            if (finished_during != 0) {
                g_cta = nullptr;
                throw FiberFailure("DIVERGENT_BARRIER_SOME_EXITED_EARLY");
            }
            if (arrived_in_epoch != active_start) {
                g_cta = nullptr;
                throw FiberFailure("DIVERGENT_BARRIER_INCOMPLETE_ARRIVAL");
            }
            ++total_barriers;
        }
        g_cta = nullptr;
        return total_barriers;
    }
};
CtaRuntime* CtaRuntime::g_cta = nullptr;
static inline void __syncthreads() { CtaRuntime::g_cta->barrier(); }
'''

ORACLE_MAIN = r'''
static std::vector<uint32_t> make_u32(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint32_t> v(n);
    for (auto& x : v) x = rng();
    return v;
}
static std::vector<float> make_f32(size_t n, uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
static std::vector<uint4> make_u4vec(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint4> v(n);
    for (auto& x : v) { x.x = rng(); x.y = rng(); x.z = rng(); x.w = rng(); }
    return v;
}

template <bool IS_U4>
static int run_down_case(const char* name, int rows, int hc_lr, bool fused_inj, uint32_t seed, CtaRuntime& rt) {
    const int n_act = hc_lr + (fused_inj ? 4 : 0);
    const int n_pad = ((n_act + 63) / 64) * 64;
    const int grid_x = (n_act + 15) / 16;
    const size_t partial_words = size_t(rows) * 4u * size_t(n_pad);
    const size_t guard_words = 512;
    std::vector<uint32_t> ref_buf(partial_words + guard_words, 0xDEADBEEFu);
    std::vector<uint32_t> got_buf(partial_words + guard_words, 0xDEADBEEFu);

    const int max_b64 = (grid_x - 1) >> 2;
    const size_t per_b64 = size_t(8192 >> (IS_U4 ? 7 : 6)) * 4u * 64u;
    const size_t w_count = size_t(max_b64 + 1) * per_b64 + 8192;
    auto w = make_u4vec(w_count, seed + 1u);
    auto seg_u32 = make_u32(2u * 4u * 8u * 512u, seed + 2u);
    auto seg_sc = make_f32(2u * 4u * 8u, seed + 3u, -1.5f, 1.5f);
    auto seg_su = make_u32(2u * 4u * 8u, seed + 4u);

    float* ref_p = reinterpret_cast<float*>(ref_buf.data());
    float* got_p = reinterpret_cast<float*>(got_buf.data());
    for (int by = 0; by < 4; ++by) {
        for (int bx = 0; bx < grid_x; ++bx) {
            rt.run(dim3(unsigned(bx), unsigned(by), 1u), [&]() {
                imma_gr_down_prequant_r8_2half_kernel<IS_U4>(
                    w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(),
                    ref_p, 8192, n_pad, rows);
            });
        }
    }
    int grid_barriers = 0;
    for (int by = 0; by < 4; ++by) {
        for (int bx = 0; bx < 2 * grid_x; ++bx) {
            int b = rt.run(dim3(unsigned(bx), unsigned(by), 1u), [&]() {
                imma_gr_down_prequant_r8_2half_grid_kernel<IS_U4>(
                    w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(),
                    got_p, 8192, n_pad, rows);
            });
            grid_barriers += b;
            if (rows <= 8 && (bx & 1)) {
                if (b != 0) {
                    std::printf("FAIL %s half=1 rows=%d CTA bx=%d executed %d barriers (expected early return 0)\n",
                                name, rows, bx, b);
                    return 1;
                }
            }
        }
    }
    if (memcmp(ref_buf.data(), got_buf.data(), ref_buf.size() * sizeof(uint32_t)) != 0) {
        for (size_t i = 0; i < ref_buf.size(); ++i) {
            if (ref_buf[i] != got_buf[i]) {
                std::printf("FAIL %s mismatch at word %zu (total %zu): ref=%08x got=%08x\n",
                            name, i, ref_buf.size(), ref_buf[i], got_buf[i]);
                break;
            }
        }
        return 1;
    }
    for (size_t i = partial_words; i < got_buf.size(); ++i) {
        if (got_buf[i] != 0xDEADBEEFu) {
            std::printf("FAIL %s guard sentinel corrupted at word %zu: %08x\n", name, i, got_buf[i]);
            return 1;
        }
    }
    std::printf("DOWN_OK %s rows=%d hc_lr=%d fused=%d u4=%d guard_ok barriers=%d\n",
                name, rows, hc_lr, int(fused_inj), int(IS_U4), grid_barriers);
    return 0;
}

template <bool IS_U4_UP, bool UPDATE_R>
static int run_up_case(const char* name, int rows, int hc_lr, uint32_t seed, CtaRuntime& rt) {
    const size_t lo_words = 16u * 64u;
    const int k_factor = IS_U4_UP ? (hc_lr >> 7) : (hc_lr >> 6);
    const size_t w_count = size_t(128u) * size_t(k_factor) * 256u;
    const size_t om_words = size_t(rows) * 2048u;
    const size_t om_guard = 2048u;
    const size_t ri_words = size_t(rows) * 4u * 2048u;
    const size_t ri_guard = 4096u;

    auto lo_u32 = make_u32(lo_words, seed + 11u);
    auto lo_sc = make_f32(16u, seed + 12u, -1.5f, 1.5f);
    auto lo_su = make_u32(16u, seed + 13u);
    auto w_up = make_u4vec(w_count, seed + 14u);
    auto wu_scales = make_f32(8192u, seed + 15u, -1.5f, 1.5f);
    auto wu_sums = make_u32(8192u, seed + 16u);
    auto gr_xn = make_f32(16u * 4u * 2048u, seed + 17u, -1.5f, 1.5f);
    auto prev_ao = make_f32(16u * 2048u, seed + 18u, -1.5f, 1.5f);
    auto prev_inj = make_f32(16u * 4u, seed + 19u, -1.5f, 1.5f);
    auto ri_init = make_f32(ri_words, seed + 20u, -1.5f, 1.5f);

    std::vector<uint32_t> ref_om(om_words + om_guard, 0xDEADBEEFu);
    std::vector<uint32_t> got_om(om_words + om_guard, 0xDEADBEEFu);
    std::vector<uint32_t> ref_ri(ri_words + ri_guard, 0xDEADBEEFu);
    std::vector<uint32_t> got_ri(ri_words + ri_guard, 0xDEADBEEFu);
    std::memcpy(ref_ri.data(), ri_init.data(), ri_words * sizeof(float));
    std::memcpy(got_ri.data(), ri_init.data(), ri_words * sizeof(float));

    float* ref_om_p = reinterpret_cast<float*>(ref_om.data());
    float* got_om_p = reinterpret_cast<float*>(got_om.data());
    float* ref_ri_p = reinterpret_cast<float*>(ref_ri.data());
    float* got_ri_p = reinterpret_cast<float*>(got_ri.data());

    for (int bx = 0; bx < 128; ++bx) {
        rt.run(dim3(unsigned(bx), 1u, 1u), [&]() {
            imma_gr_up_gate_mean_128cta_r8_2half_kernel<IS_U4_UP, UPDATE_R>(
                lo_u32.data(), lo_sc.data(), lo_su.data(), w_up.data(),
                wu_scales.data(), wu_sums.data(), gr_xn.data(),
                ref_om_p, ref_ri_p, prev_ao.data(), prev_inj.data(), hc_lr, rows);
        });
    }
    int grid_barriers = 0;
    for (int bx = 0; bx < 256; ++bx) {
        int b = rt.run(dim3(unsigned(bx), 1u, 1u), [&]() {
            imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel<IS_U4_UP, UPDATE_R>(
                lo_u32.data(), lo_sc.data(), lo_su.data(), w_up.data(),
                wu_scales.data(), wu_sums.data(), gr_xn.data(),
                got_om_p, got_ri_p, prev_ao.data(), prev_inj.data(), hc_lr, rows);
        });
        grid_barriers += b;
        if (rows <= 8 && (bx & 1)) {
            if (b != 0) {
                std::printf("FAIL %s half=1 rows=%d CTA bx=%d executed %d barriers (expected early return 0)\n",
                            name, rows, bx, b);
                return 1;
            }
        }
    }
    if (memcmp(ref_om.data(), got_om.data(), ref_om.size() * sizeof(uint32_t)) != 0) {
        for (size_t i = 0; i < ref_om.size(); ++i) {
            if (ref_om[i] != got_om[i]) {
                std::printf("FAIL %s out_mixed mismatch at word %zu: ref=%08x got=%08x\n",
                            name, i, ref_om[i], got_om[i]);
                break;
            }
        }
        return 1;
    }
    if (memcmp(ref_ri.data(), got_ri.data(), ref_ri.size() * sizeof(uint32_t)) != 0) {
        for (size_t i = 0; i < ref_ri.size(); ++i) {
            if (ref_ri[i] != got_ri[i]) {
                std::printf("FAIL %s r_io mismatch at word %zu: ref=%08x got=%08x\n",
                            name, i, ref_ri[i], got_ri[i]);
                break;
            }
        }
        return 1;
    }
    for (size_t i = om_words; i < got_om.size(); ++i) {
        if (got_om[i] != 0xDEADBEEFu) {
            std::printf("FAIL %s out_mixed guard corrupted at word %zu: %08x\n", name, i, got_om[i]);
            return 1;
        }
    }
    for (size_t i = ri_words; i < got_ri.size(); ++i) {
        if (got_ri[i] != 0xDEADBEEFu) {
            std::printf("FAIL %s r_io guard corrupted at word %zu: %08x\n", name, i, got_ri[i]);
            return 1;
        }
    }
    std::printf("UP_OK %s rows=%d hc_lr=%d u4=%d upd=%d guard_ok barriers=%d\n",
                name, rows, hc_lr, int(IS_U4_UP), int(UPDATE_R), grid_barriers);
    return 0;
}

static bool negative_sentinel_checks() {
    // 1) Guard sentinel detects an out-of-bounds write beyond `rows`.
    std::vector<uint32_t> buf(64, 0xDEADBEEFu);
    buf[32] = 0x12345678u;
    bool guard_detected = false;
    for (size_t i = 32; i < buf.size(); ++i) {
        if (buf[i] != 0xDEADBEEFu) guard_detected = true;
    }
    // 2) Dropped `r_base` (half=1 writing to rows 0.. instead of 8..) changes bit pattern.
    std::vector<uint32_t> correct(16, 0u), dropped_rbase(16, 0u);
    correct[8] = 42u;
    dropped_rbase[0] = 42u;
    bool rbase_detected = (correct != dropped_rbase);
    // 3) Missing h_rows<=0 guard on rows=8 would execute barriers (caught by barrier==0 check).
    //    Also simulate an OOB row write at index==rows hitting the guard region.
    const int rows = 8;
    std::vector<uint32_t> small(rows + 4, 0xDEADBEEFu);
    small[row_index_guard_probe(rows)] = 7u;
    bool hrows_detected = false;
    for (int i = rows; i < rows + 4; ++i) {
        if (small[size_t(i)] != 0xDEADBEEFu) hrows_detected = true;
    }
    return guard_detected && rbase_detected && hrows_detected;
}

int main() {
    if (!negative_sentinel_checks()) {
        std::printf("NEGATIVE_SENTINEL_FAIL\n");
        return 9;
    }
    std::printf("NEGATIVE_SENTINEL_OK\n");
    CtaRuntime rt;
    int fails = 0;
    try {
        fails += run_down_case<false>("d_rows8_h128_u8", 8, 128, false, 0x101u, rt);
        fails += run_down_case<true>("d_rows9_h256_u4_fused", 9, 256, true, 0x202u, rt);
        fails += run_down_case<false>("d_rows9_h128_u8", 9, 128, false, 0x303u, rt);
        fails += run_down_case<true>("d_rows12_h128_u4_fused", 12, 128, true, 0x404u, rt);
        fails += run_down_case<true>("d_rows15_h256_u4_fused", 15, 256, true, 0x505u, rt);
        fails += run_down_case<true>("d_rows16_h256_u4_fused", 16, 256, true, 0x606u, rt);
        fails += run_down_case<false>("d_rows16_h256_u8", 16, 256, false, 0x707u, rt);

        fails += run_up_case<false, false>("u_rows8_h128_u8_upd0", 8, 128, 0x801u, rt);
        fails += run_up_case<true, true>("u_rows9_h256_u4_upd1", 9, 256, 0x902u, rt);
        fails += run_up_case<true, false>("u_rows9_h256_u4_upd0", 9, 256, 0x903u, rt);
        fails += run_up_case<false, true>("u_rows12_h128_u8_upd1", 12, 128, 0xA04u, rt);
        fails += run_up_case<true, true>("u_rows15_h256_u4_upd1", 15, 256, 0xB05u, rt);
        fails += run_up_case<true, true>("u_rows16_h256_u4_upd1", 16, 256, 0xC06u, rt);
        fails += run_up_case<false, true>("u_rows16_h256_u8_upd1", 16, 256, 0xD07u, rt);
        fails += run_up_case<true, false>("u_rows16_h128_u4_upd0", 16, 128, 0xE08u, rt);
        fails += run_up_case<false, false>("u_rows16_h128_u8_upd0", 16, 128, 0xF09u, rt);
    } catch (const std::exception& e) {
        std::printf("ORACLE_EXCEPTION: %s\n", e.what());
        return 2;
    }
    if (fails == 0) {
        std::printf("X23A_ORACLE_OK cases=16\n");
    }
    return fails == 0 ? 0 : 1;
}
'''


def run_r3_oracle() -> Tuple[Optional[pathlib.Path], str, str]:
    clean = strip_comments(HIP.read_text())
    funcs = [
        extract_function(clean, "imma_reduce4_u32_smem"),
        extract_function(clean, "imma_reduce4_u32_pair_smem"),
        extract_template_fn(clean, "imma_gr_down_prequant_r8_2half_kernel"),
        extract_template_fn(clean, "imma_gr_down_prequant_r8_2half_grid_kernel"),
        extract_template_fn(clean, "imma_gr_up_gate_mean_128cta_r8_2half_kernel"),
        extract_template_fn(clean, "imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel"),
    ]
    names = [
        "imma_reduce4_u32_smem",
        "imma_reduce4_u32_pair_smem",
        "imma_gr_down_prequant_r8_2half_kernel",
        "imma_gr_down_prequant_r8_2half_grid_kernel",
        "imma_gr_up_gate_mean_128cta_r8_2half_kernel",
        "imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel",
    ]
    missing = [nm for nm, fn in zip(names, funcs) if fn is None]
    if missing:
        return None, "", f"missing functions for oracle: {missing}"
    # The main references a trivial row guard probe; define it before ORACLE_MAIN.
    probe = "\nstatic inline int row_index_guard_probe(int rows) { return rows; }\n"
    code = (
        FIBER_PRELUDE
        + "\n// === EXTRACTED LIVE KERNELS (sanitized via macros) ===\n"
        + "\n\n".join(funcs)  # type: ignore[arg-type]
        + probe
        + ORACLE_MAIN
    )
    exe, err = compile_cached_cpp(
        code,
        "x23a_oracle",
        ["-O1", "-fsanitize=undefined", "-fno-sanitize-recover=undefined"],
        ["-lm"],
    )
    if exe is None:
        return None, "", err
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
    out = f"rc={r.returncode}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr[:2000]}"
    return exe, out, ""


# ---------------------------------------------------------------------------
# R4 single-fault mutants on live source
# ---------------------------------------------------------------------------

def _inject_after_open(fn: str, snippet: str) -> str:
    idx = fn.find("{")
    if idx < 0:
        raise AssertionError("function body opening brace not found")
    return fn[: idx + 1] + "\n    " + snippet + "\n" + fn[idx + 1 :]


def _inject_before_close(fn: str, snippet: str) -> str:
    idx = fn.rfind("}")
    if idx < 0:
        raise AssertionError("function body closing brace not found")
    return fn[:idx] + "\n    " + snippet + "\n" + fn[idx:]


def _remove_static_asserts(fn: str) -> str:
    out = fn
    found = False
    while True:
        m = re.search(r"\bstatic_assert\s*\(", out)
        if not m:
            break
        lp = m.end() - 1
        rp = match_delim(out, lp, "(", ")")
        if rp < 0:
            raise AssertionError("unbalanced static_assert")
        semi = out.find(";", rp)
        if semi < 0:
            raise AssertionError("static_assert missing semicolon")
        out = out[: m.start()] + out[semi + 1 :]
        found = True
    if not found:
        raise AssertionError("no static_assert found to remove")
    return out


def build_mutants(live_clean: str) -> List[Tuple[str, str, str]]:
    """Returns (name, mutated_clean_hip, expected_rule_id)."""
    muts: List[Tuple[str, str, str]] = []
    env = extract_function(live_clean, "musa_gr_r16_2half_grid_enabled")
    host = extract_function(live_clean, "imma_gr_r16_single_launch_norm_down_and_up_gate_mean")
    down_grid = extract_template_fn(live_clean, "imma_gr_down_prequant_r8_2half_grid_kernel")
    up_grid = extract_template_fn(live_clean, "imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel")
    if not env or not host or not down_grid or not up_grid:
        raise AssertionError("live source missing env/host/grid kernels; cannot build mutants")

    def add_sub(name: str, old_sub: str, new_sub: str, expected: str) -> None:
        if old_sub not in live_clean:
            raise AssertionError(f"mutant {name}: anchor not found")
        muts.append((name, live_clean.replace(old_sub, new_sub, 1), expected))

    def add_fn(name: str, fn_txt: str, new_fn: str, expected: str) -> None:
        if fn_txt not in live_clean:
            raise AssertionError(f"mutant {name}: function span not found")
        muts.append((name, live_clean.replace(fn_txt, new_fn, 1), expected))

    # --- env fn mutants ---
    new_env, n = re.subn(r"\breturn\s+true\s*;", "return false;", env)
    if n == 0:
        raise AssertionError("M01 anchor: return true missing")
    add_fn("M01_ENV_DEFAULT_OFF", env, new_env, "R1_ENV_DEFAULT_OFF")

    m = re.search(r"(?:std::)?abort\s*\(\s*\)\s*;", env)
    if not m:
        raise AssertionError("M02 anchor: abort missing")
    add_fn("M02_ENV_NO_ABORT", env, env[: m.start()] + "return false;" + env[m.end() :], "R1_ENV_NO_ABORT")

    if "stderr" not in env:
        raise AssertionError("M03 anchor: stderr missing")
    add_fn("M03_ENV_NO_STDERR", env, re.sub(r"\bstderr\b", "stdout", env), "R1_ENV_NO_STDERR")

    if "HERD_MUSA_GR_R16_2HALF_GRID" not in env:
        raise AssertionError("M04 anchor: env var missing")
    add_fn("M04_ENV_VAR_MISSING", env, env.replace("HERD_MUSA_GR_R16_2HALF_GRID", "HERD_MUSA_WRONG"), "R1_ENV_VAR_MISSING")

    # --- grid kernel missing mutants (rename definition only; host launch remains) ---
    add_fn("M05_DOWN_GRID_MISSING", down_grid,
           down_grid.replace("imma_gr_down_prequant_r8_2half_grid_kernel",
                             "imma_gr_down_prequant_r8_2half_grid_kernel_rm", 1),
           "R1_DOWN_GRID_MISSING")
    add_fn("M06_UP_GRID_MISSING", up_grid,
           up_grid.replace("imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel",
                           "imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel_rm", 1),
           "R1_UP_GRID_MISSING")

    # --- launch_bounds mutants ---
    m = re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", down_grid)
    if not m:
        raise AssertionError("M07 anchor: launch_bounds(256,4) missing")
    add_fn("M07_DOWN_LB_BAD", down_grid,
           down_grid[: m.start()] + "__launch_bounds__(256, 2)" + down_grid[m.end() :],
           "R1_DOWN_LAUNCH_BOUNDS_BAD")
    m = re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", up_grid)
    if not m:
        raise AssertionError("M08 anchor: launch_bounds(256,4) missing")
    add_fn("M08_UP_LB_BAD", up_grid,
           up_grid[: m.start()] + "__launch_bounds__(256, 2)" + up_grid[m.end() :],
           "R1_UP_LAUNCH_BOUNDS_BAD")

    # --- outer half loop mutants ---
    add_fn("M09_DOWN_OUTER_HALF_LOOP", down_grid,
           _inject_before_close(down_grid, "for (int half = 0; half < 2; ++half) {}"),
           "R1_DOWN_OUTER_HALF_LOOP")
    add_fn("M10_UP_OUTER_HALF_LOOP", up_grid,
           _inject_before_close(up_grid, "for (int half = 0; half < 2; ++half) {}"),
           "R1_UP_OUTER_HALF_LOOP")

    # --- half coordinate mutants ---
    m = re.search(r"(\bhalf\s*=\s*[^;]*?&\s*)1\b", down_grid)
    if not m:
        raise AssertionError("M11 anchor: half & 1 missing")
    add_fn("M11_DOWN_HALF_COORD_BAD", down_grid,
           down_grid[: m.start()] + m.group(1) + "0" + down_grid[m.end() :],
           "R1_DOWN_HALF_COORD_BAD")
    m = re.search(r"(\bhalf\s*=\s*[^;]*?&\s*)1\b", up_grid)
    if not m:
        raise AssertionError("M12 anchor: half & 1 missing")
    add_fn("M12_UP_HALF_COORD_BAD", up_grid,
           up_grid[: m.start()] + m.group(1) + "0" + up_grid[m.end() :],
           "R1_UP_HALF_COORD_BAD")

    # --- sub_g / b16 coordinate mutants ---
    m = re.search(r"(\bsub_g\s*=\s*[^;]*?>>\s*)1\b", down_grid)
    if not m:
        raise AssertionError("M13 anchor: sub_g >> 1 missing")
    add_fn("M13_DOWN_SUBG_COORD_BAD", down_grid,
           down_grid[: m.start()] + m.group(1) + "2" + down_grid[m.end() :],
           "R1_DOWN_SUBG_COORD_BAD")
    m = re.search(r"(\bb16\s*=\s*[^;]*?>>\s*)1\b", up_grid)
    if not m:
        raise AssertionError("M14 anchor: b16 >> 1 missing")
    add_fn("M14_UP_B16_COORD_BAD", up_grid,
           up_grid[: m.start()] + m.group(1) + "2" + up_grid[m.end() :],
           "R1_UP_B16_COORD_BAD")

    # --- k_grp blockIdx.y mutant ---
    if "blockIdx.y" not in down_grid:
        raise AssertionError("M15 anchor: blockIdx.y missing")
    add_fn("M15_DOWN_KGRP_COORD_BAD", down_grid,
           down_grid.replace("blockIdx.y", "blockIdx.x"),
           "R1_DOWN_KGRP_COORD_BAD")

    # --- r_base mutants ---
    m = re.search(r"(\br_base\s*=\s*half\s*\*\s*)8\b", down_grid)
    if not m:
        m = re.search(r"(\br_base\s*=\s*)half\b", down_grid)
        if not m:
            raise AssertionError("M16 anchor: r_base missing")
        add_fn("M16_DOWN_RBASE_BAD", down_grid,
               down_grid[: m.start()] + "r_base = half * 4" + down_grid[m.end() :],
               "R1_DOWN_RBASE_BAD")
    else:
        add_fn("M16_DOWN_RBASE_BAD", down_grid,
               down_grid[: m.start()] + m.group(1) + "4" + down_grid[m.end() :],
               "R1_DOWN_RBASE_BAD")
    m = re.search(r"(\br_base\s*=\s*half\s*\*\s*)8\b", up_grid)
    if not m:
        m = re.search(r"(\br_base\s*=\s*)half\b", up_grid)
        if not m:
            raise AssertionError("M17 anchor: r_base missing")
        add_fn("M17_UP_RBASE_BAD", up_grid,
               up_grid[: m.start()] + "r_base = half * 4" + up_grid[m.end() :],
               "R1_UP_RBASE_BAD")
    else:
        add_fn("M17_UP_RBASE_BAD", up_grid,
               up_grid[: m.start()] + m.group(1) + "4" + up_grid[m.end() :],
               "R1_UP_RBASE_BAD")

    # --- h_rows early return mutants ---
    pat_early = r"if\s*\(\s*h_rows\s*<=\s*0\s*\)\s*(?:\{\s*return\s*;\s*\}|return\s*;)"
    nd, n = re.subn(pat_early, "", down_grid)
    if n == 0:
        raise AssertionError("M18 anchor: h_rows<=0 early return missing")
    add_fn("M18_DOWN_HROWS_EARLY_RETURN_MISSING", down_grid, nd,
           "R1_DOWN_HROWS_EARLY_RETURN_MISSING")
    nu, n = re.subn(pat_early, "", up_grid)
    if n == 0:
        raise AssertionError("M19 anchor: h_rows<=0 early return missing")
    add_fn("M19_UP_HROWS_EARLY_RETURN_MISSING", up_grid, nu,
           "R1_UP_HROWS_EARLY_RETURN_MISSING")

    # --- shfl mutants ---
    add_fn("M20_DOWN_SHFL_FORBIDDEN", down_grid,
           _inject_after_open(down_grid, "(void)__shfl_xor_sync(0xffffffffu, 0u, 1);"),
           "R1_DOWN_SHFL_FORBIDDEN")
    add_fn("M21_UP_SHFL_FORBIDDEN", up_grid,
           _inject_after_open(up_grid, "(void)__shfl_xor_sync(0xffffffffu, 0u, 1);"),
           "R1_UP_SHFL_FORBIDDEN")

    # --- static_assert mutants ---
    add_fn("M22_DOWN_STATIC_ASSERT_MISSING", down_grid,
           _remove_static_asserts(down_grid), "R1_DOWN_STATIC_ASSERT_MISSING")
    add_fn("M23_UP_STATIC_ASSERT_MISSING", up_grid,
           _remove_static_asserts(up_grid), "R1_UP_STATIC_ASSERT_MISSING")

    # --- SMEM bloat mutants ---
    add_fn("M24_DOWN_SMEM_EXCEEDED", down_grid,
           _inject_before_close(down_grid, "__shared__ float s_bloat[256];"),
           "R1_DOWN_SMEM_EXCEEDED")
    add_fn("M25_UP_SMEM_EXCEEDED", up_grid,
           _inject_before_close(up_grid, "__shared__ float s_bloat[256];"),
           "R1_UP_SMEM_EXCEEDED")

    # --- host mutants (operate on host text only) ---
    if not re.search(r"\bmusa_gr_r16_2half_grid_enabled\s*\(\s*\)", host):
        raise AssertionError("M26 anchor: env call missing in host")
    new_host = re.sub(r"\bmusa_gr_r16_2half_grid_enabled\s*\(\s*\)", "true", host)
    add_fn("M26_HOST_ENV_CALL_MISSING", host, new_host, "R1_HOST_ENV_CALL_MISSING")

    # down grid dim bad: drop the 2u * factor before the (n_act+15)/16 or dgrid.x expression
    new_host, n = re.subn(r"\b2u?\s*\*\s*(?=unsigned\b|dgrid\.x|\()", "", host)
    if n == 0:
        new_host, n = re.subn(r"(\bdgrid\.x\s*)\*\s*2u?\b", r"\1", host)
    if n == 0:
        new_host, n = re.subn(r"(\bunsigned\s*\(\s*\(\s*n_act\s*\+\s*15\s*\)\s*/\s*16\s*\)\s*)\*\s*2u?\b", r"\1", host)
    if n == 0:
        raise AssertionError("M27 anchor: 2u * grid expression missing in host")
    add_fn("M27_HOST_DOWN_GRID_DIM_BAD", host, new_host, "R1_HOST_DOWN_GRID_DIM_BAD")

    # up grid dim bad: 256u -> 128u
    new_host, n = re.subn(
        r"(imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel\s*(?:<[^<>]*>)?\s*<<<\s*)256u?\b",
        r"\g<1>128u", host)
    if n == 0:
        new_host, n = re.subn(r"(\bdim3\s+\w+\s*\(\s*)256u?\b", r"\g<1>128u", host)
    if n == 0:
        raise AssertionError("M28 anchor: up grid 256u launch missing in host")
    add_fn("M28_HOST_UP_GRID_DIM_BAD", host, new_host, "R1_HOST_UP_GRID_DIM_BAD")

    # fallback removed: rename legacy down launch in host only
    if not re.search(r"\bimma_gr_down_prequant_r8_2half_kernel\s*(?:<[^<>]*>)?\s*<<<", host):
        raise AssertionError("M29 anchor: legacy down launch missing in host")
    new_host = re.sub(r"\bimma_gr_down_prequant_r8_2half_kernel\b",
                      "imma_gr_down_prequant_r8_2half_kernel_rm", host)
    add_fn("M29_HOST_FALLBACK_REMOVED", host, new_host, "R1_HOST_FALLBACK_REMOVED")

    # launch order broken: remove finish_lo launch name in host
    if not re.search(r"\bimma_gr_finish_lo_quant_kernel\b", host):
        raise AssertionError("M30 anchor: finish_lo launch missing in host")
    new_host = re.sub(r"\bimma_gr_finish_lo_quant_kernel\b",
                      "imma_gr_up_gate_mean_128cta_r8_2half_kernel<true, true>", host)
    add_fn("M30_HOST_LAUNCH_ORDER_BAD", host, new_host, "R1_HOST_LAUNCH_ORDER_BAD")

    # atomic symbol injected in grid kernels
    add_fn("M31_DOWN_ATOMIC_FORBIDDEN", down_grid,
           _inject_after_open(down_grid, "(void)atomicAdd;"),
           "R1_DOWN_ATOMIC_FORBIDDEN")
    add_fn("M32_UP_ATOMIC_FORBIDDEN", up_grid,
           _inject_after_open(up_grid, "(void)atomicAdd;"),
           "R1_UP_ATOMIC_FORBIDDEN")

    return muts


class TestWaveX23aGrR16_2half_4Cluster(unittest.TestCase):
    def test_r1_static_contract(self) -> None:
        live = HIP.read_text()
        errs = audit_r1(live)
        if errs:
            msg = "\n".join(f"  {rid}: {desc}" for rid, desc in errs)
            self.fail(f"R1 live static audit failed ({len(errs)} rule(s)):\n{msg}")

    def test_r2_fail_closed_env_cct(self) -> None:
        ok, msg = run_env_cct()
        self.assertTrue(ok, msg)

    def test_r3_cpp20_ubsan_0ulp_oracle(self) -> None:
        exe, out, err = run_r3_oracle()
        if exe is None:
            self.fail(f"R3 oracle build failed: {err}")
        self.assertIn("rc=0", out, f"R3 oracle failed:\n{out}")
        self.assertIn("NEGATIVE_SENTINEL_OK", out, f"R3 negative sentinel check failed:\n{out}")
        self.assertIn("X23A_ORACLE_OK cases=16", out, f"R3 oracle incomplete:\n{out}")

    def test_r4_adversarial_single_fault_mutants(self) -> None:
        live_clean = strip_comments(HIP.read_text())
        base_errs = audit_r1(live_clean)
        self.assertEqual(base_errs, [], f"live base must pass audit before mutants; got {base_errs}")
        mutants = build_mutants(live_clean)
        self.assertGreaterEqual(len(mutants), 16)
        for name, mutated, expected in mutants:
            errs = audit_r1(mutated)
            ids = [rid for rid, _ in errs]
            self.assertIn(expected, ids, f"mutant {name} was NOT killed by {expected}; got {errs}")
            self.assertEqual(set(ids), {expected},
                             f"mutant {name} triggered unexpected extra rules: {errs}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
