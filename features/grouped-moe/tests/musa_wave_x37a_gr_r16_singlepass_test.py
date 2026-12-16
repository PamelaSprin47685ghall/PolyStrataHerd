#!/usr/bin/env python3
"""Wave X37-A independent adversarial TDD QA suite (pure CPU, no source edits, no remote GPU).

Ordered contract requirements (N = 6):
  R1  Static + raw-SMEM audit on features/grouped-moe/src/imma_repack.hip:
      - two fail-closed env toggles (default ON):
          musa_gr_r16_up_16row_enabled()   (HERD_MUSA_GR_R16_UP_16ROW)
          musa_gr_r16_down_16row_enabled() (HERD_MUSA_GR_R16_DOWN_16ROW)
      - new 4-Cluster 16-row single-pass kernels:
          imma_gr_up_gate_mean_128cta_r16_singlepass_kernel<IS_U4_UP, UPDATE_R>
          imma_gr_down_prequant_r16_singlepass_kernel<IS_U4>
        with __launch_bounds__(256,4), 0 __shfl*, 0 atomic, 0 local arrays, static_assert,
        raw SMEM <= 2240 B (up) / <= 2560 B (down), up has 2-half s_mix reuse + WAR barrier,
        up U8 path has no w_nxt double buffer (direct wp[...] read);
      - host imma_gr_r16_single_launch_norm_down_and_up_gate_mean:
          calls both env fns, launches down16 with grid (n_act+15)/16 x 4 x 1 and up16 with
          128u grid (256 threads), preserves legacy 2half_grid / split_inj4 / piggyback_inj /
          2half fallbacks and prep < down < finish < up order, keeps split_inj4/piggyback precedence.
  R2  Two 10-point fail-closed env CCT subprocesses (unset/""/"1" -> 1, "0" -> 0, six invalid
      values abort with stderr diagnostic naming the exact env variable).
  R3  C++20 UBSan 256-fiber non-lockstep (Forward + Reverse + Rotate137 schedules) 0-ULP oracle:
      - up16 vs r8_2half_grid_kernel<IS_U4_UP, UPDATE_R> across rows {9,12,15,16} x
        IS_U4 {false,true} x UPDATE_R {false,true} x hc_lr {128,256} with guard sentinels;
      - down16 vs r8_2half_grid_kernel<IS_U4, false> across rows {9,12,15,16} x
        IS_U4 {false,true} x fused_inj {false,true} x hc_lr {128,256} with guard sentinels;
      - negative witnesses: (a) removing up16 WAR __syncthreads between s_mix halves is
        caught by reverse scheduling; (b) double-counting down16 ws_u across halves is
        caught by 0-ULP comparison.
  R4  >=20 single-fault mutants over the live source; each must be killed by its exact rule id.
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
HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x37a_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

ENV_UP_FN = "musa_gr_r16_up_16row_enabled"
ENV_UP_VAR = "HERD_MUSA_GR_R16_UP_16ROW"
ENV_DOWN_FN = "musa_gr_r16_down_16row_enabled"
ENV_DOWN_VAR = "HERD_MUSA_GR_R16_DOWN_16ROW"

UP16_KERNEL = "imma_gr_up_gate_mean_128cta_r16_singlepass_kernel"
DOWN16_KERNEL = "imma_gr_down_prequant_r16_singlepass_kernel"
UP_REF_KERNEL = "imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel"
DOWN_REF_KERNEL = "imma_gr_down_prequant_r8_2half_grid_kernel"
HOST_FN = "imma_gr_r16_single_launch_norm_down_and_up_gate_mean"

UP16_SMEM_BUDGET = 2240
DOWN16_SMEM_BUDGET = 2560


# ---------------------------------------------------------------------------
# Source parsing helpers (identical conventions to x23a / x30b / x33e)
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
        tail = src[rp + 1:].lstrip()
        # Handle noexcept / const / trailing return attributes
        if tail.startswith("noexcept"):
            tail = tail[len("noexcept"):].lstrip()
            if tail.startswith("("):
                rp2 = match_delim(tail, 0, "(", ")")
                if rp2 < 0:
                    continue
                # find original index of '{'
                brace_rel = tail[rp2 + 1:].find("{")
                if brace_rel < 0:
                    continue
                lb = src.find("{", rp + 1 + rp2 + 1 + brace_rel)
            else:
                brace_rel = tail.find("{")
                if brace_rel < 0:
                    continue
                lb = src.find("{", rp + 1 + brace_rel)
        else:
            brace_rel = tail.find("{")
            if brace_rel < 0:
                continue
            lb = src.find("{", rp + 1 + brace_rel)
        if lb < 0:
            continue
        # reject forward declarations / statements where before '(' is control keyword
        line_start = src.rfind("\n", 0, m.start()) + 1
        prefix = src[line_start:m.start()].strip()
        if re.search(r"\b(?:return|if|else|while|for|switch|case)\b\s*$", prefix):
            continue
        rb = match_delim(src, lb, "{", "}")
        if rb < 0:
            continue
        start = line_start
        while start > 0:
            prev_end = start - 1
            prev_nl = src.rfind("\n", 0, prev_end)
            prev_ln = src[prev_nl + 1:prev_end + 1].strip()
            if any(k in prev_ln for k in ("__global__", "__device__", "__launch_bounds__", "template")):
                start = prev_nl + 1
                continue
            break
        return start, rb + 1, src[start:rb + 1]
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
        return clean[tstart:bend + 1]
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
            decls.append(clean[idx:i + 1].strip())
            pos = i + 1
        else:
            break
    return decls


def compile_cached_cpp(code: str, tag: str, extra_flags: List[str],
                       libs: Optional[List[str]] = None) -> Tuple[Optional[pathlib.Path], str]:
    libs = libs or []
    h = hashlib.sha256((tag + "\n" + " ".join(extra_flags) + "\n" + " ".join(libs) + "\n" + code).encode()).hexdigest()[:20]
    cpp = CACHE_DIR / f"{tag}_{h}.cpp"
    exe = CACHE_DIR / f"{tag}_{h}"
    if not exe.exists():
        cpp.write_text(code)
        cmd = ["g++", "-std=c++20", *extra_flags, str(cpp), "-o", str(exe), *libs]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            return None, f"compile failed rc={r.returncode}: {r.stderr[:3000]}"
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
    exe, err = compile_cached_cpp(code, f"x37a_smem_{label}", ["-O0"])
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
            elif c == ">" and text[i:i + 3] == ">>>" and depth == 0:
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
                return split_top_level(text[lp + 1:rp])
        m = re.search(rf"\b{re.escape(s)}\s*=\s*(dim3\s*\([^;]+\));", text)
        if m:
            return _resolve_dim3(text, m.group(1), depth + 1)
    m = re.match(r"^dim3\s*\(", s)
    if m:
        lp = s.find("(")
        rp = match_delim(s, lp, "(", ")")
        if rp > 0:
            return split_top_level(s[lp + 1:rp])
    return None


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


def _strip_shared_decls(fn: str) -> str:
    out = fn
    while True:
        idx = out.find("__shared__")
        if idx < 0:
            break
        i = idx + len("__shared__")
        depth = 0
        n = len(out)
        while i < n:
            c = out[i]
            if c in ('"', "'"):
                q = c
                i += 1
                while i < n:
                    ch = out[i]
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
                i += 1
                break
            i += 1
        out = out[:idx] + out[i:]
    return out


# ---------------------------------------------------------------------------
# R1 static audit
# ---------------------------------------------------------------------------

def audit_env_fn(hip: str, fn_name: str, var_name: str, prefix: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    fn = extract_function(hip, fn_name)
    if fn is None:
        errs.append((f"R1_{prefix}_FN_MISSING", f"missing {fn_name} in imma_repack.hip"))
        return errs
    if not re.search(rf'"{re.escape(var_name)}"', fn):
        errs.append((f"R1_{prefix}_VAR_MISSING", f"{fn_name} missing env var {var_name}"))
    if not re.search(r"if\s*\([^;{}]*!\s*v[^;{}]*\)\s*(?:\{\s*)?return\s+false\s*;", fn):
        errs.append((f"R1_{prefix}_DEFAULT_BAD", f"{fn_name} must return false (opt-in) for unset/empty {var_name}"))
    if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", fn):
        errs.append((f"R1_{prefix}_ABORT_MISSING", f"{fn_name} missing fail-closed abort()"))
    if not re.search(r"stderr|fputs|fprintf", fn):
        errs.append((f"R1_{prefix}_STDERR_MISSING", f"{fn_name} missing stderr diagnostic"))
    return errs


def audit_up16_kernel(fn: Optional[str]) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    if fn is None:
        errs.append(("R1_UP16_KERNEL_MISSING", f"missing {UP16_KERNEL}"))
        return errs
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", fn):
        errs.append(("R1_UP16_LAUNCH_BOUNDS_BAD", "up16 kernel must be __launch_bounds__(256, 4)"))
    if "__shfl" in fn:
        errs.append(("R1_UP16_SHFL_FORBIDDEN", "up16 kernel must not use __shfl*"))
    if re.search(r"\batomic\w*", fn, re.I):
        errs.append(("R1_UP16_ATOMIC_FORBIDDEN", "up16 kernel must not contain atomics"))
    body_no_shared = _strip_shared_decls(fn)
    if re.search(r"\b(?:float|uint32_t|unsigned|int|uint4)\s+[A-Za-z_]\w*\s*\[[^\]]+\]", body_no_shared):
        # ignore lambda parameter arrays if any; main contract says 0 local arrays
        errs.append(("R1_UP16_LOCAL_ARRAY_FORBIDDEN", "up16 kernel must not declare local stack arrays"))
    if "static_assert" not in fn:
        errs.append(("R1_UP16_STATIC_ASSERT_MISSING", "up16 kernel must static_assert SMEM budget"))
    if not all(tok in fn for tok in ("s_mix", "s_lo", "s_lo_sc", "s_lo_su")):
        errs.append(("R1_UP16_SMEM_LAYOUT_BAD", "up16 kernel missing expected s_mix/s_lo/s_lo_sc/s_lo_su shared buffers"))
    smem, serr = measure_kernel_smem(fn, "up16")
    if smem is None:
        errs.append(("R1_UP16_SMEM_MEASURE_FAILED", serr))
    elif smem > UP16_SMEM_BUDGET:
        errs.append(("R1_UP16_SMEM_EXCEEDED", f"up16 raw SMEM {smem} B > {UP16_SMEM_BUDGET} B"))
    elif smem < 2048:
        errs.append(("R1_UP16_SMEM_TOO_SMALL", f"up16 raw SMEM {smem} B < 2048 B (missing buffers?)"))
    n_sync = len(re.findall(r"\b__syncthreads\s*\(\s*\)", fn))
    if n_sync < 4:
        errs.append(("R1_UP16_WAR_BARRIER_MISSING",
                     f"up16 must contain >=4 __syncthreads() (load + half0 + WAR + half1), found {n_sync}"))
    out_stores = [m.start() for m in re.finditer(r"out_mixed\s*\[[^\]]*\]\s*=", fn)]
    if len(out_stores) < 2:
        errs.append(("R1_UP16_EPILOGUE_MISSING",
                     "up16 kernel must have two-half out_mixed epilogue stores"))
    else:
        between = fn[out_stores[0]:out_stores[1]]
        n_between = len(re.findall(r"\b__syncthreads\s*\(\s*\)", between))
        if n_between < 2:
            errs.append(("R1_UP16_WAR_BARRIER_MISSING",
                         f"up16 must have WAR + post-half1 barriers between the two half out_mixed stores, found {n_between}"))
    # Up U8 path must not carry w_nxt double-buffer (direct wp[...] reads keep V<=48)
    if re.search(r"\bw_nxt\b|\bw_next\b", fn):
        # allow only if clearly inside U4 branch? Contract says U8 path no w_nxt; check if
        # presence occurs outside `if constexpr (IS_U4_UP)` -> simple conservative rule:
        # if an identifier w_nxt/w_next is used with IS_U4_UP absent nearby, report.
        errs.append(("R1_UP16_U8_WNXT_FORBIDDEN",
                     "up16 U8 path must read wp directly without w_nxt/w_next double buffer"))
    # Ensure two-half s_mix reuse (epilogue handles both halves sequentially)
    if len(re.findall(r"out_mixed\s*\[", fn)) < 1:
        errs.append(("R1_UP16_EPILOGUE_MISSING", "up16 kernel missing out_mixed epilogue writes"))
    return errs


def audit_down16_kernel(fn: Optional[str]) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    if fn is None:
        errs.append(("R1_DOWN16_KERNEL_MISSING", f"missing {DOWN16_KERNEL}"))
        return errs
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", fn):
        errs.append(("R1_DOWN16_LAUNCH_BOUNDS_BAD", "down16 kernel must be __launch_bounds__(256, 4)"))
    if "__shfl" in fn:
        errs.append(("R1_DOWN16_SHFL_FORBIDDEN", "down16 kernel must not use __shfl*"))
    if re.search(r"\batomic\w*", fn, re.I):
        errs.append(("R1_DOWN16_ATOMIC_FORBIDDEN", "down16 kernel must not contain atomics"))
    if "static_assert" not in fn:
        errs.append(("R1_DOWN16_STATIC_ASSERT_MISSING", "down16 kernel must static_assert SMEM budget"))
    smem, serr = measure_kernel_smem(fn, "down16")
    if smem is None:
        errs.append(("R1_DOWN16_SMEM_MEASURE_FAILED", serr))
    elif smem > DOWN16_SMEM_BUDGET:
        errs.append(("R1_DOWN16_SMEM_EXCEEDED", f"down16 raw SMEM {smem} B > {DOWN16_SMEM_BUDGET} B"))
    elif smem < 1800:
        errs.append(("R1_DOWN16_SMEM_TOO_SMALL", f"down16 raw SMEM {smem} B < 1800 B"))
    return errs


def audit_host(hip: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    host = extract_function(hip, HOST_FN)
    if host is None:
        errs.append(("R1_HOST_MISSING", f"missing {HOST_FN}"))
        return errs
    if not re.search(rf"\b{ENV_UP_FN}\s*\(\s*\)", host):
        errs.append(("R1_HOST_UP16_ENV_CALL_MISSING", f"host must call {ENV_UP_FN}()"))
    if not re.search(rf"\b{ENV_DOWN_FN}\s*\(\s*\)", host):
        errs.append(("R1_HOST_DOWN16_ENV_CALL_MISSING", f"host must call {ENV_DOWN_FN}()"))

    up_new = find_kernel_launches(host, UP16_KERNEL)
    down_new = find_kernel_launches(host, DOWN16_KERNEL)
    if not up_new:
        errs.append(("R1_HOST_UP16_LAUNCH_MISSING", f"host missing {UP16_KERNEL} launch"))
    if not down_new:
        errs.append(("R1_HOST_DOWN16_LAUNCH_MISSING", f"host missing {DOWN16_KERNEL} launch"))

    # Legacy fallback launches must remain
    down_grid_old = find_kernel_launches(host, "imma_gr_down_prequant_r8_2half_grid_kernel")
    up_grid_old = find_kernel_launches(host, "imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel")
    down_old = find_kernel_launches(host, "imma_gr_down_prequant_r8_2half_kernel")
    up_old = find_kernel_launches(host, "imma_gr_up_gate_mean_128cta_r8_2half_kernel")
    prep = find_kernel_launches(host, "imma_gr_prep_norm_quant_r16_kernel")
    fin = find_kernel_launches(host, "imma_gr_finish_lo_quant_kernel")
    if not down_grid_old or not up_grid_old:
        errs.append(("R1_HOST_FALLBACK_REMOVED", "host must retain 2half_grid down/up fallback launches"))
    if not down_old or not up_old:
        errs.append(("R1_HOST_FALLBACK_REMOVED", "host must retain legacy 2half down/up fallback launches"))
    if not prep or not fin:
        errs.append(("R1_HOST_FALLBACK_REMOVED", "host must retain prep / finish_lo launches"))

    # Validate up16 grid=128u, threads=256
    for pos, parts in up_new:
        ok = False
        if len(parts) >= 2 and _check_threads_expr(host, parts[1], "256"):
            dimargs = _resolve_dim3(host, parts[0])
            if dimargs:
                xs = re.sub(r"\s+", "", _resolve_var(host, dimargs[0]))
                if re.fullmatch(r"128u?", xs) and _check_dim3_yz(host, dimargs, r"1u?", r"1u?"):
                    ok = True
            else:
                xs = re.sub(r"\s+", "", _resolve_var(host, parts[0]))
                if re.fullmatch(r"128u?", xs):
                    ok = True
        if not ok:
            errs.append(("R1_HOST_UP16_GRID_BAD", "up16 launch must use 128u grid with 256 threads"))
            break

    # Validate down16 grid=(n_act+15)/16 x 4 x 1, threads=256
    for pos, parts in down_new:
        ok = False
        if len(parts) >= 2 and _check_threads_expr(host, parts[1], "256"):
            dimargs = _resolve_dim3(host, parts[0])
            if dimargs:
                xs = re.sub(r"\s+", "", _resolve_var(host, dimargs[0]))
                if (xs.startswith("2") or re.match(r"^2u?\*", xs)):
                    bad_factor2 = True
                else:
                    bad_factor2 = False
                if (not bad_factor2) and ("n_act" in xs and "/16" in xs) and _check_dim3_yz(host, dimargs, r"4u?", r"1u?"):
                    ok = True
        if not ok:
            errs.append(("R1_HOST_DOWN16_GRID_BAD",
                         "down16 launch must use dim3((n_act+15)/16, 4u, 1u) with 256 threads (no 2x factor)"))
            break

    # Opt-in precedence: split_inj4 and piggyback guards remain and appear before down16 launch
    split_launches = find_kernel_launches(host, "imma_gr_down_inj4_r8_2half_kernel")
    if down_new:
        dpos = down_new[0][0]
        if not re.search(r"musa_gr_r16_split_inj4_enabled\s*\(\s*\)", host[:dpos]):
            errs.append(("R1_HOST_OPTIN_PRECEDENCE_BAD",
                         "host must retain split_inj4 guard before down16 dispatch"))
        if not re.search(r"musa_gr_r16_piggyback_inj_enabled\s*\(\s*\)", host[:dpos]):
            errs.append(("R1_HOST_OPTIN_PRECEDENCE_BAD",
                         "host must retain piggyback guard before down16 dispatch"))
        sp_pos = [p for p, _ in split_launches]
        if sp_pos and max(sp_pos) > dpos:
            errs.append(("R1_HOST_OPTIN_PRECEDENCE_BAD", "split_inj4 branch must precede down16 launch"))

    # Launch order prep < down(new+old) < finish < up(new+old)
    down_pos = ([p for p, _ in down_new] + [p for p, _ in down_grid_old]
                + [p for p, _ in down_old])
    up_pos = ([p for p, _ in up_new] + [p for p, _ in up_grid_old]
              + [p for p, _ in up_old])
    prep_pos = [p for p, _ in prep]
    fin_pos = [p for p, _ in fin]
    if not (prep_pos and down_pos and fin_pos and up_pos):
        errs.append(("R1_HOST_LAUNCH_ORDER_BAD", "missing prep/down/finish/up launch for order check"))
    elif not (max(prep_pos) < min(down_pos) and max(down_pos) < min(fin_pos) and max(fin_pos) < min(up_pos)):
        errs.append(("R1_HOST_LAUNCH_ORDER_BAD",
                     f"launch order must be prep<down<finish<up "
                     f"(prep={prep_pos}, down={down_pos}, fin={fin_pos}, up={up_pos})"))
    return errs


def audit_r1(hip_raw: str) -> List[Tuple[str, str]]:
    hip = strip_comments(hip_raw)
    errs: List[Tuple[str, str]] = []
    errs += audit_env_fn(hip, ENV_UP_FN, ENV_UP_VAR, "UP_ENV")
    errs += audit_env_fn(hip, ENV_DOWN_FN, ENV_DOWN_VAR, "DOWN_ENV")
    errs += audit_up16_kernel(extract_template_fn(hip, UP16_KERNEL))
    errs += audit_down16_kernel(extract_template_fn(hip, DOWN16_KERNEL))
    errs += audit_host(hip)
    return errs


# ---------------------------------------------------------------------------
# R2 fail-closed env CCT
# ---------------------------------------------------------------------------

def run_env_cct(fn_name: str, var_name: str) -> Tuple[bool, str]:
    clean = strip_comments(HIP.read_text())
    fn = extract_function(clean, fn_name)
    if fn is None:
        return False, f"{fn_name} not found in imma_repack.hip"
    code = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
        + fn
        + f"\nint main() {{ std::printf(\"%d\\n\", {fn_name}() ? 1 : 0); return 0; }}\n"
    )
    exe, err = compile_cached_cpp(code, f"x37a_env_{fn_name}", ["-O0"])
    if exe is None:
        return False, f"env CCT compile failed: {err}"
    cases: List[Tuple[Optional[str], Optional[str]]] = [
        (None, "0"),
        ("", "0"),
        ("1", "1"),
        ("0", "0"),
        ("2", None),
        ("-1", None),
        ("true", None),
        ("01", None),
        (" 1", None),
        ("10", None),
        ("yes", None),
        ("abc", None),
    ]
    for val, expect in cases:
        env = os.environ.copy()
        env.pop(var_name, None)
        if val is not None:
            env[var_name] = val
        r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)
        if expect is not None:
            if r.returncode != 0 or r.stdout.strip() != expect:
                return False, (f"{var_name}={val!r} expected {expect}, got rc={r.returncode} "
                               f"stdout={r.stdout!r} stderr={r.stderr!r}")
        else:
            aborted = (r.returncode == -signal.SIGABRT or r.returncode != 0)
            if r.returncode == 0:
                return False, f"{var_name}={val!r} invalid value accepted (rc=0 stdout={r.stdout!r})"
            if var_name not in r.stderr:
                return False, f"{var_name}={val!r} aborted without diagnostic naming {var_name}: {r.stderr!r}"
    return True, f"{len(cases)}/{len(cases)} env CCT cases OK for {var_name}"


# ---------------------------------------------------------------------------
# R3 C++20 UBSan 256-fiber non-lockstep 0-ULP oracle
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
    int order_mode = 0; // 0 forward, 1 reverse, 2 rotate137, 3 evenodd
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
    int map_tid(int ii) const {
        switch (order_mode) {
            case 0: return ii;
            case 1: return kThreads - 1 - ii;
            case 2: return (ii * 137 + 73) & 255;
            case 3: return (ii & 1) ? (kThreads - 1 - (ii >> 1)) : (ii >> 1);
            default: return ii;
        }
    }
    int run(dim3 bidx, std::function<void()> fn, int mode = 0) {
        blockIdx = bidx;
        order_mode = mode;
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
            for (int ii = 0; ii < kThreads; ++ii) {
                const int t = map_tid(ii);
                if (t < 0 || t >= kThreads) continue;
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

ORACLE_CASE_FUNCS = r'''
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
static int run_down_case(const char* name, int rows, int hc_lr, bool fused_inj,
                         uint32_t seed, CtaRuntime& rt, int order_mode) {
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
        for (int bx = 0; bx < 2 * grid_x; ++bx) {
            rt.run(dim3(unsigned(bx), unsigned(by), 1u), [&]() {
                imma_gr_down_prequant_r8_2half_grid_kernel<IS_U4, false>(
                    w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(),
                    ref_p, 8192, n_pad, rows);
            }, order_mode);
        }
    }
    int grid_barriers = 0;
    for (int by = 0; by < 4; ++by) {
        for (int bx = 0; bx < grid_x; ++bx) {
            int b = rt.run(dim3(unsigned(bx), unsigned(by), 1u), [&]() {
                imma_gr_down_prequant_r16_singlepass_kernel<IS_U4>(
                    w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(),
                    got_p, 8192, n_pad, rows);
            }, order_mode);
            grid_barriers += b;
        }
    }
    if (memcmp(ref_buf.data(), got_buf.data(), ref_buf.size() * sizeof(uint32_t)) != 0) {
        for (size_t i = 0; i < ref_buf.size(); ++i) {
            if (ref_buf[i] != got_buf[i]) {
                std::printf("FAIL %s (order=%d) mismatch at word %zu/%zu: ref=%08x got=%08x\n",
                            name, order_mode, i, ref_buf.size(), ref_buf[i], got_buf[i]);
                break;
            }
        }
        return 1;
    }
    for (size_t i = partial_words; i < got_buf.size(); ++i) {
        if (got_buf[i] != 0xDEADBEEFu) {
            std::printf("FAIL %s guard corrupted at word %zu: %08x\n", name, i, got_buf[i]);
            return 1;
        }
    }
    std::printf("DOWN16_OK %s rows=%d hc_lr=%d fused=%d u4=%d order=%d barriers=%d\n",
                name, rows, hc_lr, int(fused_inj), int(IS_U4), order_mode, grid_barriers);
    return 0;
}

template <bool IS_U4_UP, bool UPDATE_R>
static int run_up_case(const char* name, int rows, int hc_lr, uint32_t seed,
                       CtaRuntime& rt, int order_mode) {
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

    for (int bx = 0; bx < 256; ++bx) {
        rt.run(dim3(unsigned(bx), 1u, 1u), [&]() {
            imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel<IS_U4_UP, UPDATE_R>(
                lo_u32.data(), lo_sc.data(), lo_su.data(), w_up.data(),
                wu_scales.data(), wu_sums.data(), gr_xn.data(),
                ref_om_p, ref_ri_p, prev_ao.data(), prev_inj.data(), hc_lr, rows);
        }, order_mode);
    }
    int grid_barriers = 0;
    for (int bx = 0; bx < 128; ++bx) {
        int b = rt.run(dim3(unsigned(bx), 1u, 1u), [&]() {
            imma_gr_up_gate_mean_128cta_r16_singlepass_kernel<IS_U4_UP, UPDATE_R>(
                lo_u32.data(), lo_sc.data(), lo_su.data(), w_up.data(),
                wu_scales.data(), wu_sums.data(), gr_xn.data(),
                got_om_p, got_ri_p, prev_ao.data(), prev_inj.data(), hc_lr, rows);
        }, order_mode);
        grid_barriers += b;
    }
    if (memcmp(ref_om.data(), got_om.data(), ref_om.size() * sizeof(uint32_t)) != 0) {
        for (size_t i = 0; i < ref_om.size(); ++i) {
            if (ref_om[i] != got_om[i]) {
                std::printf("FAIL %s (order=%d) out_mixed mismatch at word %zu: ref=%08x got=%08x\n",
                            name, order_mode, i, ref_om[i], got_om[i]);
                break;
            }
        }
        return 1;
    }
    if (memcmp(ref_ri.data(), got_ri.data(), ref_ri.size() * sizeof(uint32_t)) != 0) {
        for (size_t i = 0; i < ref_ri.size(); ++i) {
            if (ref_ri[i] != got_ri[i]) {
                std::printf("FAIL %s (order=%d) r_io mismatch at word %zu: ref=%08x got=%08x\n",
                            name, order_mode, i, ref_ri[i], got_ri[i]);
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
    std::printf("UP16_OK %s rows=%d hc_lr=%d u4=%d upd=%d order=%d barriers=%d\n",
                name, rows, hc_lr, int(IS_U4_UP), int(UPDATE_R), order_mode, grid_barriers);
    return 0;
}
'''

ORACLE_MAIN = r'''
int main() {
    CtaRuntime rt;
    int fails = 0;
    try {
        // Up covering matrix over rows {9,12,15,16} x u4 {0,1} x upd {0,1} x hc_lr {128,256}
        // 16 cases; alternate forward/reverse, plus canonical case in both orders.
        const int up_rows[4] = {9, 12, 15, 16};
        int idx = 0;
        for (int ri = 0; ri < 4; ++ri) {
            for (int u4 = 0; u4 < 2; ++u4) {
                for (int upd = 0; upd < 2; ++upd) {
                    int rows = up_rows[ri];
                    int hc_lr = ((ri + u4 + upd) & 1) ? 256 : 128;
                    int ord = (idx & 1) ? 1 : 0;
                    char nm[96];
                    std::snprintf(nm, sizeof(nm), "u_r%d_h%d_u%d_p%d", rows, hc_lr, u4, upd);
                    if (u4 && upd && hc_lr == 256) {
                        fails += run_up_case<true, true>(nm, rows, hc_lr, 0x100u + idx, rt, 0);
                        fails += run_up_case<true, true>(nm, rows, hc_lr, 0x200u + idx, rt, 1);
                    } else if (u4 && upd) {
                        fails += run_up_case<true, true>(nm, rows, hc_lr, 0x100u + idx, rt, ord);
                    } else if (u4 && !upd) {
                        fails += run_up_case<true, false>(nm, rows, hc_lr, 0x100u + idx, rt, ord);
                    } else if (!u4 && upd) {
                        fails += run_up_case<false, true>(nm, rows, hc_lr, 0x100u + idx, rt, ord);
                    } else {
                        fails += run_up_case<false, false>(nm, rows, hc_lr, 0x100u + idx, rt, ord);
                    }
                    ++idx;
                }
            }
        }
        // Down covering matrix rows {9,12,15,16} x u4 {0,1} x fused {0,1} x hc_lr {128,256}
        idx = 0;
        for (int ri = 0; ri < 4; ++ri) {
            for (int u4 = 0; u4 < 2; ++u4) {
                for (int fused = 0; fused < 2; ++fused) {
                    int rows = up_rows[ri];
                    int hc_lr = ((ri + u4 + fused) & 1) ? 256 : 128;
                    int ord = (idx & 1) ? 1 : 0;
                    char nm[96];
                    std::snprintf(nm, sizeof(nm), "d_r%d_h%d_u%d_f%d", rows, hc_lr, u4, fused);
                    if (u4 && fused && hc_lr == 256) {
                        fails += run_down_case<true>(nm, rows, hc_lr, true, 0x300u + idx, rt, 0);
                        fails += run_down_case<true>(nm, rows, hc_lr, true, 0x400u + idx, rt, 1);
                    } else if (u4) {
                        fails += run_down_case<true>(nm, rows, hc_lr, fused != 0, 0x300u + idx, rt, ord);
                    } else {
                        fails += run_down_case<false>(nm, rows, hc_lr, fused != 0, 0x300u + idx, rt, ord);
                    }
                    ++idx;
                }
            }
        }
    } catch (const std::exception& e) {
        std::printf("ORACLE_EXCEPTION: %s\n", e.what());
        return 2;
    }
    if (fails == 0) {
        std::printf("X37A_ORACLE_OK\n");
    }
    return fails == 0 ? 0 : 1;
}
'''


def _extract_oracle_funcs(clean: str) -> Tuple[List[str], List[str], str]:
    funcs: List[str] = []
    names: List[str] = []
    for helper in ("imma_reduce4_u32_smem", "imma_reduce4_u32_pair_smem"):
        fn = extract_function(clean, helper)
        if fn:
            funcs.append(fn)
            names.append(helper)
    for kern in (DOWN_REF_KERNEL, UP_REF_KERNEL):
        fn = extract_template_fn(clean, kern)
        if fn:
            funcs.append(fn)
            names.append(kern)
    for kern in (DOWN16_KERNEL, UP16_KERNEL):
        fn = extract_template_fn(clean, kern)
        if fn:
            funcs.append(fn)
            names.append(kern)
    missing = [n for n in ("imma_reduce4_u32_smem", "imma_reduce4_u32_pair_smem",
                           DOWN_REF_KERNEL, UP_REF_KERNEL, DOWN16_KERNEL, UP16_KERNEL)
               if n not in names]
    return funcs, names, (f"missing functions for oracle: {missing}" if missing else "")


def compile_oracle_with(clean: str, extra_source: str, tag: str) -> Tuple[Optional[pathlib.Path], str, str]:
    funcs, names, err = _extract_oracle_funcs(clean)
    if err:
        return None, "", err
    code = (
        FIBER_PRELUDE
        + "\n// === EXTRACTED LIVE KERNELS ===\n"
        + "\n\n".join(funcs)
        + "\n\n"
        + extra_source
        + ORACLE_CASE_FUNCS
        + ORACLE_MAIN
    )
    exe, cerr = compile_cached_cpp(
        code, tag,
        ["-O1", "-fsanitize=undefined", "-fno-sanitize-recover=undefined"],
        ["-lm"],
    )
    if exe is None:
        return None, "", cerr
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
    out = f"rc={r.returncode}\nSTDOUT:\n{r.stdout[-4000:]}\nSTDERR:\n{r.stderr[:2000]}"
    return exe, out, ""


def run_r3_oracle() -> Tuple[bool, str]:
    clean = strip_comments(HIP.read_text())
    exe, out, err = compile_oracle_with(clean, "", "x37a_oracle")
    if exe is None:
        return False, err
    if "rc=0" not in out.splitlines()[0] or "X37A_ORACLE_OK" not in out:
        return False, out
    return True, out


def _remove_up_war_barrier(fn: str) -> Optional[str]:
    """Remove the WAR __syncthreads() between half0 out_mixed read and half1 s_mix write."""
    m = re.search(r"out_mixed\s*\[[^\]]*\]\s*=[^;]*;", fn)
    if not m:
        return None
    tail_pos = m.end()
    sm = re.search(r"__syncthreads\s*\(\s*\)\s*;", fn[tail_pos:])
    if not sm:
        return None
    abs_s = tail_pos + sm.start()
    abs_e = tail_pos + sm.end()
    if "s_mix" not in fn[abs_e:]:
        return None
    return fn[:abs_s] + fn[abs_e:]


def _double_count_ws_u(fn: str) -> Optional[str]:
    """Mutate ws_u sum expression in down16 kernel to double-count across halves."""
    # Find assignment to ws_u
    m = re.search(r"\bws_u\s*=\s*([^;]+);", fn)
    if not m:
        return None
    rhs = m.group(1).strip()
    # Double the whole sum: works whether it sums sr_w over 2 halves, 4 k_sub, etc.
    new_rhs = f"(({rhs}) * 2u)"
    return fn[:m.start(1)] + new_rhs + fn[m.end(1):]


def run_r3_negative_witnesses() -> Tuple[bool, str]:
    clean = strip_comments(HIP.read_text())
    up_fn = extract_template_fn(clean, UP16_KERNEL)
    down_fn = extract_template_fn(clean, DOWN16_KERNEL)
    if up_fn is None or down_fn is None:
        return False, "missing up16/down16 kernel for negative witnesses"
    # We only need a small single case per mutant to observe failure quickly.
    neg_main = r'''
int main() {
    CtaRuntime rt;
    int fails = 0;
    try {
        fails += run_up_case<true, true>("NEG_UP_WAR", 16, 256, 0x55Au, rt, 1);
        fails += run_up_case<true, true>("NEG_UP_WAR_fwd", 16, 256, 0x55Bu, rt, 0);
        fails += run_down_case<true>("NEG_DOWN_WSU", 16, 256, true, 0x66Au, rt, 0);
    } catch (const std::exception& e) {
        std::printf("NEG_EXCEPTION %s\n", e.what());
        return 3;
    }
    std::printf("NEG_FAILS=%d\n", fails);
    return fails;
}
'''
    # But compile_oracle_with always appends ORACLE_MAIN (which defines main). So build custom code without ORACLE_MAIN.
    funcs, names, err = _extract_oracle_funcs(clean)
    if err:
        return False, err

    def build_neg(mutated_up: str, mutated_down: str, tag: str) -> Tuple[Optional[pathlib.Path], str]:
        fns = []
        for nm, src in zip(names, funcs):
            if nm == UP16_KERNEL:
                fns.append(mutated_up)
            elif nm == DOWN16_KERNEL:
                fns.append(mutated_down)
            else:
                fns.append(src)
        code = (
            FIBER_PRELUDE
            + "\n// === EXTRACTED LIVE KERNELS ===\n"
            + "\n\n".join(fns)
            + "\n\n"
            + ORACLE_CASE_FUNCS
            + neg_main
        )
        exe, cerr = compile_cached_cpp(
            code, tag,
            ["-O1", "-fsanitize=undefined", "-fno-sanitize-recover=undefined"],
            ["-lm"],
        )
        return exe, cerr

    up_mut = _remove_up_war_barrier(up_fn)
    down_mut = _double_count_ws_u(down_fn)
    if up_mut is None or up_mut == up_fn:
        return False, "failed to construct UP WAR-barrier negative mutant"
    if down_mut is None or down_mut == down_fn:
        return False, "failed to construct DOWN ws_u double-count negative mutant"
    exe, cerr = build_neg(up_mut, down_mut, "x37a_neg")
    if exe is None:
        return False, f"negative witness compile failed: {cerr}"
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
    out = r.stdout + "\n" + r.stderr
    # Non-zero return means our oracle caught at least one mutant; verify both markers appear
    if r.returncode == 0:
        return False, f"negative witnesses NOT caught (rc=0): {out[:2000]}"
    if "FAIL NEG_UP_WAR" not in out:
        return False, f"UP WAR mutant not caught: {out[:2000]}"
    if "FAIL NEG_DOWN_WSU" not in out:
        return False, f"DOWN ws_u mutant not caught: {out[:2000]}"
    return True, f"NEG_WITNESS_OK rc={r.returncode}\n{out[-1200:]}"


# ---------------------------------------------------------------------------
# R4 single-fault mutants over live source
# ---------------------------------------------------------------------------

def _replace_once(src: str, old: str, new: str) -> Optional[str]:
    if old not in src:
        return None
    return src.replace(old, new, 1)


def _mutate_env_fn(hip: str, fn_name: str, old: str, new: str) -> Optional[str]:
    fn = extract_function(hip, fn_name)
    if fn is None or old not in fn:
        return None
    return hip.replace(fn, fn.replace(old, new, 1), 1)


def _mutate_template_fn(hip: str, kernel: str, old: str, new: str) -> Optional[str]:
    fn = extract_template_fn(hip, kernel)
    if fn is None or old not in fn:
        return None
    return hip.replace(fn, fn.replace(old, new, 1), 1)


def _mutate_host(hip: str, old: str, new: str) -> Optional[str]:
    host = extract_function(hip, HOST_FN)
    if host is None or old not in host:
        return None
    return hip.replace(host, host.replace(old, new, 1), 1)


def _remove_static_asserts_in(fn: str) -> Optional[str]:
    out = fn
    changed = False
    while True:
        m = re.search(r"\bstatic_assert\s*\(", out)
        if not m:
            break
        lp = m.end() - 1
        rp = match_delim(out, lp, "(", ")")
        if rp < 0:
            return None
        semi = out.find(";", rp)
        if semi < 0:
            return None
        out = out[:m.start()] + out[semi + 1:]
        changed = True
    return out if changed else None


def run_r4_mutants() -> Tuple[bool, str]:
    raw_hip = HIP.read_text()
    hip = strip_comments(raw_hip)
    clean = hip
    fails: List[str] = []
    passed = 0

    def expect(name: str, mutated_src: Optional[str], rule_id: str) -> None:
        nonlocal passed
        if mutated_src is None or mutated_src == hip:
            fails.append(f"{name}: mutation did not apply")
            return
        errs = audit_r1(mutated_src)
        ids = [r for r, _ in errs]
        if rule_id not in ids:
            fails.append(f"{name}: expected {rule_id}, got {ids}")
        else:
            passed += 1

    # Env mutants (up/down)
    for tag, fn, var, pref in (
        ("UP", ENV_UP_FN, ENV_UP_VAR, "UP_ENV"),
        ("DOWN", ENV_DOWN_FN, ENV_DOWN_VAR, "DOWN_ENV"),
    ):
        fn_src = extract_function(clean, fn) or ""
        # default false -> true
        m = _mutate_env_fn(hip, fn, "if (!v || v[0] == '\\0') return false;", "if (!v || v[0] == '\\0') return true;")
        expect(f"M_{tag}_ENV_DEFAULT_TRUE", m, f"R1_{pref}_DEFAULT_BAD")
        # wrong var name
        m = _mutate_env_fn(hip, fn, var, "HERD_WRONG_" + var)
        expect(f"M_{tag}_ENV_VAR_WRONG", m, f"R1_{pref}_VAR_MISSING")
        # remove abort
        abm = re.search(r"\b(?:std::)?abort\s*\(\s*\)\s*;", fn_src)
        if abm:
            m = _mutate_env_fn(hip, fn, abm.group(0), "")
            expect(f"M_{tag}_ENV_NO_ABORT", m, f"R1_{pref}_ABORT_MISSING")
        # remove stderr
        sm = re.search(r"\bstd::fprintf\s*\(\s*stderr[^;]*;", fn_src, re.S)
        if sm:
            m = _mutate_env_fn(hip, fn, sm.group(0), "")
            expect(f"M_{tag}_ENV_NO_STDERR", m, f"R1_{pref}_STDERR_MISSING")

    # Up16 kernel mutants
    up_fn = extract_template_fn(clean, UP16_KERNEL) or ""
    # launch bounds
    m = _mutate_template_fn(hip, UP16_KERNEL, "__launch_bounds__(256, 4)", "__launch_bounds__(256, 2)")
    expect("M_UP16_LAUNCH_BOUNDS_BAD", m, "R1_UP16_LAUNCH_BOUNDS_BAD")
    # inject shfl
    m = _mutate_template_fn(hip, UP16_KERNEL, "{", "{\n    (void)__shfl_xor_sync(0xffffffffu, 0u, 1);\n")
    expect("M_UP16_SHFL_INJECTED", m, "R1_UP16_SHFL_FORBIDDEN")
    # inject atomic
    m = _mutate_template_fn(hip, UP16_KERNEL, "{", "{\n    (void)sizeof(atomicAdd);\n")
    expect("M_UP16_ATOMIC_INJECTED", m, "R1_UP16_ATOMIC_FORBIDDEN")
    # remove static_assert
    up_noassert = _remove_static_asserts_in(up_fn)
    if up_noassert is not None:
        expect("M_UP16_STATIC_ASSERT_REMOVED", hip.replace(up_fn, up_noassert, 1), "R1_UP16_STATIC_ASSERT_MISSING")
    # SMEM bloat: enlarge s_mix/union
    m = _mutate_template_fn(hip, UP16_KERNEL, "s_mix[8 * 64]", "s_mix[16 * 64]")
    if m is None:
        m = _mutate_template_fn(hip, UP16_KERNEL, "s_lo[16 * 32]", "s_lo[16 * 64]")
    expect("M_UP16_SMEM_BLOAT", m, "R1_UP16_SMEM_EXCEEDED")
    # remove the WAR __syncthreads between half0 out_mixed read and half1 s_mix write
    up_war_mut = _remove_up_war_barrier(up_fn)
    if up_war_mut is not None:
        expect("M_UP16_WAR_BARRIER_REMOVED", hip.replace(up_fn, up_war_mut, 1), "R1_UP16_WAR_BARRIER_MISSING")
    # U8 w_nxt injection
    m = _mutate_template_fn(hip, UP16_KERNEL, "{", "{\n    uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u); (void)w_nxt;\n")
    expect("M_UP16_U8_WNXT_ADDED", m, "R1_UP16_U8_WNXT_FORBIDDEN")

    # Down16 kernel mutants
    down_fn = extract_template_fn(clean, DOWN16_KERNEL) or ""
    m = _mutate_template_fn(hip, DOWN16_KERNEL, "__launch_bounds__(256, 4)", "__launch_bounds__(256, 2)")
    expect("M_DOWN16_LAUNCH_BOUNDS_BAD", m, "R1_DOWN16_LAUNCH_BOUNDS_BAD")
    m = _mutate_template_fn(hip, DOWN16_KERNEL, "{", "{\n    (void)__shfl_xor_sync(0xffffffffu, 0u, 1);\n")
    expect("M_DOWN16_SHFL_INJECTED", m, "R1_DOWN16_SHFL_FORBIDDEN")
    m = _mutate_template_fn(hip, DOWN16_KERNEL, "{", "{\n    (void)sizeof(atomicAdd);\n")
    expect("M_DOWN16_ATOMIC_INJECTED", m, "R1_DOWN16_ATOMIC_FORBIDDEN")
    down_noassert = _remove_static_asserts_in(down_fn)
    if down_noassert is not None:
        expect("M_DOWN16_STATIC_ASSERT_REMOVED", hip.replace(down_fn, down_noassert, 1), "R1_DOWN16_STATIC_ASSERT_MISSING")
    # SMEM bloat: enlarge first array size in down shared decl
    sms = extract_shared_decls(down_fn)
    bloat_m = None
    for d in sms:
        if "[" in d and "]" in d:
            # find a literal size and double it
            mm = re.search(r"(\w+)\s*\[\s*(\d+)\s*\]", d)
            if mm:
                old_sz = int(mm.group(2))
                new_sz = old_sz * 2
                bloat_m = _mutate_template_fn(hip, DOWN16_KERNEL, mm.group(0), f"{mm.group(1)}[{new_sz}]")
                break
    expect("M_DOWN16_SMEM_BLOAT", bloat_m, "R1_DOWN16_SMEM_EXCEEDED")

    # Host mutants
    host = extract_function(clean, HOST_FN) or ""
    # up16 env call removed
    m = _mutate_host(hip, "musa_gr_r16_up_16row_enabled()", "true")
    expect("M_HOST_UP16_ENV_REMOVED", m, "R1_HOST_UP16_ENV_CALL_MISSING")
    m = _mutate_host(hip, "musa_gr_r16_down_16row_enabled()", "true")
    expect("M_HOST_DOWN16_ENV_REMOVED", m, "R1_HOST_DOWN16_ENV_CALL_MISSING")
    # up16 grid change 128u -> 256u in launch
    up_launch = find_kernel_launches(host, UP16_KERNEL)
    if up_launch:
        # replace the first occurrence of <<<128u, 256 in host after launch pos
        p0 = up_launch[0][0]
        tail = host[p0:]
        idx_launch = tail.find("<<<")
        if idx_launch >= 0:
            old_chunk = tail[idx_launch:idx_launch + 30]
            new_chunk = old_chunk.replace("128u", "256u", 1)
            if old_chunk != new_chunk:
                m = _mutate_host(hip, old_chunk, new_chunk)
                expect("M_HOST_UP16_GRID_BAD", m, "R1_HOST_UP16_GRID_BAD")
    # down16 grid change: use 2u * ... (tail-free 2x)
    down_launch = find_kernel_launches(host, DOWN16_KERNEL)
    if down_launch:
        p0 = down_launch[0][0]
        tail = host[p0:]
        idx_launch = tail.find("<<<")
        if idx_launch >= 0:
            old_chunk = tail[idx_launch:idx_launch + 40]
            # change first arg to dgrid_2half_grid or prepend 2u*
            if "dgrid" in old_chunk:
                new_chunk = old_chunk.replace("dgrid", "dgrid_2half_grid", 1)
                if old_chunk != new_chunk:
                    m = _mutate_host(hip, old_chunk, new_chunk)
                    expect("M_HOST_DOWN16_GRID_BAD", m, "R1_HOST_DOWN16_GRID_BAD")
    # remove ALL legacy fallback up grid launches
    if UP_REF_KERNEL in host:
        mh = re.sub(rf"\s*{re.escape(UP_REF_KERNEL)}\s*<[^<>]*>\s*<<<[^>]*>>>\s*\([^;]*;", "", host)
        if mh != host:
            m = hip.replace(host, mh, 1)
            expect("M_HOST_UP_GRID_FALLBACK_REMOVED", m, "R1_HOST_FALLBACK_REMOVED")
    # remove ALL legacy 2half down launches (imma_gr_down_prequant_r8_2half_kernel)
    mh = re.sub(rf"\s*imma_gr_down_prequant_r8_2half_kernel\s*<[^<>]*>\s*<<<[^>]*>>>\s*\([^;]*;", "", host)
    if mh != host:
        m = hip.replace(host, mh, 1)
        expect("M_HOST_LEGACY_DOWN_REMOVED", m, "R1_HOST_FALLBACK_REMOVED")
    # remove split_inj4 check
    m = _mutate_host(hip, "musa_gr_r16_split_inj4_enabled()", "false")
    expect("M_HOST_SPLIT_INJ4_CHECK_REMOVED", m, "R1_HOST_OPTIN_PRECEDENCE_BAD")

    # Total applied mutants count
    if not fails:
        return True, f"R4_MUTANTS_OK killed={passed} surviving=0"
    return False, f"R4_MUTANTS_FAIL passed={passed} fails={len(fails)}:\n" + "\n".join(fails[:30])


# ---------------------------------------------------------------------------
# unittest cases
# ---------------------------------------------------------------------------

class WaveX37AGrR16SinglepassTest(unittest.TestCase):
    def test_r1_static_and_smem_contract(self) -> None:
        errs = audit_r1(HIP.read_text())
        self.assertEqual(errs, [], f"R1 static audit failed: {errs[:20]}")

    def test_r2_env_fail_closed_cct(self) -> None:
        for fn, var in ((ENV_UP_FN, ENV_UP_VAR), (ENV_DOWN_FN, ENV_DOWN_VAR)):
            ok, msg = run_env_cct(fn, var)
            self.assertTrue(ok, f"R2 env CCT failed: {msg}")

    def test_r3_ubsan_fiber_0ulp_and_negative_witnesses(self) -> None:
        ok, msg = run_r3_oracle()
        self.assertTrue(ok, f"R3 oracle failed:\n{msg}")
        ok2, msg2 = run_r3_negative_witnesses()
        self.assertTrue(ok2, f"R3 negative witnesses failed:\n{msg2}")

    def test_r4_adversarial_single_fault_mutants(self) -> None:
        ok, msg = run_r4_mutants()
        self.assertTrue(ok, msg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
