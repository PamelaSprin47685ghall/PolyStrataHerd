#!/usr/bin/env python3
"""Wave X25-A independent adversarial TDD QA suite (pure CPU, no source edits, no remote GPU).

Ordered requirements (N = 4):
  R1  Static contract + g++ raw-SMEM audit on features/grouped-moe/src/imma_repack.hip:
      - fail-closed `musa_gr_r16_split_inj4_enabled()` (HERD_MUSA_GR_R16_SPLIT_INJ4);
      - `imma_gr_down_prequant_r8_2half_grid_kernel<IS_U4>` slimmed with
        `__shared__ volatile int s_ep[4]` (16 B), static_assert with s_ep <= 2560 B,
        tid==0 writes s_ep[0..3], reads after init, 0 outer half loop, 0 shfl/atomic;
      - new 16-way L1-direct 2-barrier zero-tail kernel
        `imma_gr_down_inj4_r8_2half_kernel<IS_U4>`:
          __launch_bounds__(256,4), 9-arg signature, half=blockIdx.x&1, ks=blockIdx.y,
          r_base=half*8, h_rows<=0 early return, k_sub=tid>>4, lane16=tid&15,
          col4=lane16>>2, k4=lane16&3, b64=hc_lr>>6, sub=(hc_lr>>4)&3, 0 shfl/atomic,
          static_assert SMEM <= 2560 B, partials write with n_out_padded and hc_lr+tid;
      - host entry `imma_gr_r16_single_launch_norm_down_and_up_gate_mean`:
          calls both grid & split_inj4 env toggles, launches tail-free down_grid with
          `2u * unsigned(hc_lr / 16)`, launches inj4 with `dim3(2u, 4u, 1u)` @ 256 threads,
          retains legacy fallback and 136-CTA fallback dim, keeps order prep < down < finish < up.
  R2  10-point fail-closed CCT subprocess on live `musa_gr_r16_split_inj4_enabled()`:
      unset/""/"1" -> true; "0" -> false; 6 invalid values abort with stderr diagnostic.
  R3  C++20 UBSan 256-fiber ucontext oracle executing live legacy `r8_2half`, live slimmed
      `down_grid` (only hc_lr cols), and live `inj4` (8 CTA, 16-way k_sub) across full product
      rows {8,9,12,15,16} x hc_lr {128,256} x IS_U4 {false,true} x fused_inj {false,true} = 40
      cases: used columns 0..(hc_lr + fused*4 - 1) must match reference bit-for-bit (memcmp),
      guard sentinels untouched, candidate padding untouched, rows=8 half=1 barrier==0,
      plus negative self-witnesses (missing inj4 / missing high k_sub / wrong b64-sub).
  R4  40+ single-fault mutants over the live source; each must be killed by its exact rule id.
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

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x25a_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Source parsing helpers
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


def get_params(fn: str, name: str) -> Optional[str]:
    m = re.search(rf"\b{re.escape(name)}\s*\(", fn)
    if not m:
        return None
    lp = m.end() - 1
    rp = match_delim(fn, lp, "(", ")")
    if rp < 0:
        return None
    return fn[lp + 1 : rp]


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


def extract_static_asserts(fn: str) -> List[str]:
    out: List[str] = []
    pos = 0
    while True:
        m = re.search(r"\bstatic_assert\s*\(", fn[pos:])
        if not m:
            break
        lp = pos + m.end() - 1
        rp = match_delim(fn, lp, "(", ")")
        if rp < 0:
            break
        out.append(fn[lp + 1 : rp])
        pos = rp + 1
    return out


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
    exe, err = compile_cached_cpp(code, f"x25a_smem_{label}", ["-O0"])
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
        m = re.search(rf"\b{re.escape(s)}\s*=\s*(dim3\s*\([^;]+\))\s*;", text)
        if m:
            return _resolve_dim3(text, m.group(1), depth + 1)
    m = re.match(r"^dim3\s*\(", s)
    if m:
        lp = s.find("(")
        rp = match_delim(s, lp, "(", ")")
        if rp > 0:
            return split_top_level(s[lp + 1 : rp])
    return None


def _norm_expr(host: str, expr: str) -> str:
    s = _resolve_var(host, expr)
    c = re.sub(r"\s+", "", s)
    c = c.replace("unsigned", "")
    c = re.sub(r"(\d)u\b", r"\1", c)
    return c


def _check_threads_expr(host: str, expr: str, expect: str = "256") -> bool:
    c = _norm_expr(host, expr)
    return bool(re.fullmatch(rf"{expect}", c))


def _check_dim3_yz(host: str, args: List[str], y_re: str, z_re: str) -> bool:
    if len(args) < 2:
        return False
    ys = re.sub(r"\s+", "", _resolve_var(host, args[1]))
    ys = re.sub(r"(\d)u\b", r"\1", ys)
    if not re.fullmatch(y_re, ys):
        return False
    if len(args) >= 3:
        zs = re.sub(r"\s+", "", _resolve_var(host, args[2]))
        zs = re.sub(r"(\d)u\b", r"\1", zs)
        if not re.fullmatch(z_re, zs):
            return False
    return True


def _is_tailfree_x(host: str, x_expr: str) -> bool:
    c = _norm_expr(host, x_expr)
    if not (c.startswith("2*") or c.endswith("*2")):
        return False
    return bool(re.search(r"hc_lr", c) and re.search(r"(?:/\s*16|>>\s*4)", c))


def _is_fallback_x(host: str, x_expr: str) -> bool:
    c = _norm_expr(host, x_expr)
    if not (c.startswith("2*") or c.endswith("*2")):
        return False
    return bool(("n_act+15" in c) and re.search(r"(?:/\s*16|>>\s*4)", c))


def _launch_x_is_2(host: str, x_expr: str) -> bool:
    c = _norm_expr(host, x_expr)
    return c in ("2", "2u")


# ---------------------------------------------------------------------------
# R1 static audit
# ---------------------------------------------------------------------------

SMEM_BUDGET_B = 2560

SMEM_VOLATILE_RE = re.compile(r"__shared__\s+volatile\s+(?:int|uint32_t)\s+s_ep\s*\[\s*4\s*\]\s*;")


def _coord_split_ok(fn: str, second_name: str) -> Tuple[bool, bool]:
    m = re.search(r"\bhalf\s*=\s*([^;]+);", fn)
    half_ok = bool(m and "blockIdx.x" in m.group(1) and re.search(r"&\s*1u?\b", m.group(1)))
    m2 = re.search(rf"\b{re.escape(second_name)}\s*=\s*([^;]+);", fn)
    second_ok = bool(m2 and "blockIdx.x" in m2.group(1) and re.search(r">>\s*1u?\b", m2.group(1)))
    return half_ok, second_ok


def _common_coord_rules(fn: str, tag: str, second_name: str, kgrp_code: str,
                        errs: List[Tuple[str, str]]) -> None:
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", fn):
        errs.append((f"R1_{tag}_LAUNCH_BOUNDS_BAD", f"{tag} kernel must be __launch_bounds__(256, 4)"))
    if re.search(r"\bfor\s*\([^)]*\bhalf\b[^)]*\)", fn):
        errs.append((f"R1_{tag}_OUTER_HALF_LOOP", f"{tag} kernel must have 0 outer half loop"))
    half_ok, second_ok = _coord_split_ok(fn, second_name)
    if not half_ok:
        errs.append((f"R1_{tag}_HALF_COORD_BAD", f"{tag} kernel must map half = blockIdx.x & 1"))
    if not second_ok:
        sec_tag = "SUBG" if second_name == "sub_g" else second_name.upper()
        errs.append((f"R1_{tag}_{sec_tag}_COORD_BAD",
                     f"{tag} kernel must map {second_name} = blockIdx.x >> 1"))
    if not re.search(r"\b(?:ks|k_grp)\s*=\s*[^;]*blockIdx\.y\b", fn):
        errs.append((kgrp_code, f"{tag} kernel must map ks from blockIdx.y"))
    if not re.search(r"\br_base\s*=\s*[^;]*(?:\bhalf\s*\*\s*8u?\b|\b8u?\s*\*\s*half\b)", fn):
        errs.append((f"R1_{tag}_RBASE_BAD", f"{tag} kernel must define r_base = half * 8"))
    mh = re.search(r"\bh_rows\s*=\s*([^;]+);", fn)
    if not mh or "rows" not in mh.group(1) or "r_base" not in mh.group(1):
        errs.append((f"R1_{tag}_HROWS_BAD", f"{tag} kernel must compute h_rows from rows and r_base"))
    if not re.search(r"\bif\s*\(\s*h_rows\s*<=\s*0u?\s*\)\s*(?:\{\s*)?return\s*;", fn):
        errs.append((f"R1_{tag}_HROWS_EARLY_RETURN_MISSING",
                     f"{tag} kernel must early-return when h_rows <= 0"))
    if "__shfl" in fn:
        errs.append((f"R1_{tag}_SHFL_FORBIDDEN", f"{tag} kernel must not use __shfl*"))
    if re.search(r"\batomic\w*", fn, re.I):
        errs.append((f"R1_{tag}_ATOMIC_FORBIDDEN", f"{tag} kernel must not contain atomics"))


def audit_down_grid(fn: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    _common_coord_rules(fn, "DOWN_GRID", "sub_g", "R1_DOWN_GRID_KGRP_COORD_BAD", errs)

    decls = extract_shared_decls(fn)
    sep_decls = [d for d in decls if re.search(r"\bs_ep\b", d)]
    if not sep_decls:
        errs.append(("R1_DOWN_GRID_SEP_MISSING", "down_grid must declare __shared__ volatile int s_ep[4]"))
    else:
        d = sep_decls[0]
        if "volatile" not in d or not re.search(r"\[\s*4\s*\]", d):
            errs.append(("R1_DOWN_GRID_SEP_NOT_VOLATILE",
                         "down_grid s_ep must be volatile int[4]"))
        # init: require if (tid == 0) block containing all four writes
        init_pos = -1
        for mm in re.finditer(r"\bif\s*\(\s*tid\s*==\s*0u?\s*\)", fn):
            brace = fn.find("{", mm.end())
            semi = fn.find(";", mm.end())
            if brace >= 0 and (semi < 0 or brace < semi):
                rb = match_delim(fn, brace, "{", "}")
                block = fn[brace : rb + 1] if rb > brace else ""
            else:
                nl = fn.find(";", mm.end())
                block = fn[mm.end() : nl + 1] if nl > mm.end() else ""
            if all(re.search(rf"\bs_ep\s*\[\s*{i}\s*\]\s*=", block) for i in range(4)):
                init_pos = mm.start()
                break
        if init_pos < 0:
            errs.append(("R1_DOWN_GRID_SEP_INIT_MISSING",
                         "down_grid must write s_ep[0..3] under if (tid == 0)"))
        else:
            # reads after the init writes
            tail = fn[init_pos:]
            # remove the four assignment occurrences; require at least one further s_ep reference
            reads = len(re.findall(r"\bs_ep\b", tail)) - 4
            if reads < 1:
                errs.append(("R1_DOWN_GRID_SEP_READ_MISSING",
                             "down_grid must read s_ep after initialization"))

    sas = extract_static_asserts(fn)
    if not sas:
        errs.append(("R1_DOWN_GRID_STATIC_ASSERT_MISSING",
                     "down_grid must static_assert SMEM budget"))
    elif not any("s_ep" in a for a in sas):
        errs.append(("R1_DOWN_GRID_STATIC_ASSERT_NO_SEP",
                     "down_grid static_assert must account for sizeof(s_ep)"))
    elif not any("2560" in a for a in sas):
        errs.append(("R1_DOWN_GRID_STATIC_ASSERT_BUDGET_BAD",
                     "down_grid static_assert must use 2560u budget"))
    smem, serr = measure_kernel_smem(fn, "down_grid")
    if smem is None:
        errs.append(("R1_DOWN_GRID_SMEM_MEASURE_FAILED", serr))
    elif smem > SMEM_BUDGET_B:
        errs.append(("R1_DOWN_GRID_SMEM_EXCEEDED", f"down_grid raw SMEM {smem} B > {SMEM_BUDGET_B} B"))
    return errs


def audit_inj4(fn: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", fn):
        errs.append(("R1_INJ4_LAUNCH_BOUNDS_BAD", "INJ4 kernel must be __launch_bounds__(256, 4)"))
    if re.search(r"\bfor\s*\([^)]*\bhalf\b[^)]*\)", fn):
        errs.append(("R1_INJ4_OUTER_HALF_LOOP", "INJ4 kernel must have 0 outer half loop"))
    # coordinate checks
    m = re.search(r"\bhalf\s*=\s*([^;]+);", fn)
    if not (m and "blockIdx.x" in m.group(1) and re.search(r"&\s*1u?\b", m.group(1))):
        errs.append(("R1_INJ4_HALF_COORD_BAD", "INJ4 kernel must map half = blockIdx.x & 1"))
    if not re.search(r"\b(?:ks|k_grp)\s*=\s*[^;]*blockIdx\.y\b", fn):
        errs.append(("R1_INJ4_KGRP_COORD_BAD", "INJ4 kernel must map ks from blockIdx.y"))
    if not re.search(r"\br_base\s*=\s*[^;]*(?:\bhalf\s*\*\s*8u?\b|\b8u?\s*\*\s*half\b)", fn):
        errs.append(("R1_INJ4_RBASE_BAD", "INJ4 kernel must define r_base = half * 8"))
    mh = re.search(r"\bh_rows\s*=\s*([^;]+);", fn)
    if not mh or "rows" not in mh.group(1) or "r_base" not in mh.group(1):
        errs.append(("R1_INJ4_HROWS_BAD", "INJ4 kernel must compute h_rows from rows and r_base"))
    if not re.search(r"\bif\s*\(\s*h_rows\s*<=\s*0u?\s*\)\s*(?:\{\s*)?return\s*;", fn):
        errs.append(("R1_INJ4_HROWS_EARLY_RETURN_MISSING",
                     "INJ4 kernel must early-return when h_rows <= 0"))
    if "__shfl" in fn:
        errs.append(("R1_INJ4_SHFL_FORBIDDEN", "INJ4 kernel must not use __shfl*"))
    if re.search(r"\batomic\w*", fn, re.I):
        errs.append(("R1_INJ4_ATOMIC_FORBIDDEN", "INJ4 kernel must not contain atomics"))
    # params check
    params = get_params(fn, "imma_gr_down_inj4_r8_2half_kernel")
    if params is None or not all(re.search(rf"\bint\s+{p}\b", params) for p in ("n_in", "n_out_padded", "hc_lr", "rows")):
        errs.append(("R1_INJ4_SIGNATURE_BAD",
                     "inj4 signature must take (w, seg_u32, seg_sc, seg_su, partials, int n_in, int n_out_padded, int hc_lr, int rows)"))
    # thread mapping: k_sub = tid >> 4; lane16 = tid & 15
    if not (re.search(r"\bk_sub\s*=\s*[^;]*?>>\s*4u?\b", fn) and
            re.search(r"\blane16\s*=\s*[^;]*?&\s*15u?\b", fn)):
        errs.append(("R1_INJ4_TID16_BAD",
                     "INJ4 kernel must map k_sub = tid >> 4 and lane16 = tid & 15"))
    if not (re.search(r"\bcol4\s*=\s*[^;]*?>>\s*2u?\b", fn) and
            re.search(r"\bk4\s*=\s*[^;]*?&\s*3u?\b", fn)):
        errs.append(("R1_INJ4_KMAP_BAD",
                     "INJ4 kernel must map col4 = lane16 >> 2 and k4 = lane16 & 3"))
    m_b64 = re.search(r"\bb64\s*=\s*([^;]+);", fn)
    m_sub = re.search(r"\bsub\s*=\s*([^;]+);", fn)
    if not (m_b64 and "hc_lr" in m_b64.group(1) and re.search(r">>\s*6u?\b", m_b64.group(1)) and
            m_sub and "hc_lr" in m_sub.group(1) and re.search(r">>\s*4u?\b", m_sub.group(1)) and
            re.search(r"&\s*3u?\b", m_sub.group(1))):
        errs.append(("R1_INJ4_WEIGHT_BLOCK_BAD",
                     "INJ4 kernel must map b64 = hc_lr >> 6 and sub = (hc_lr >> 4) & 3"))
    # partials write index must include n_out_padded, hc_lr and tid
    pw_ok = False
    pos = 0
    while True:
        idx = fn.find("partials", pos)
        if idx < 0:
            break
        lb = fn.find("[", idx)
        if lb >= 0:
            rb = match_delim(fn, lb, "[", "]")
            if rb > lb:
                expr = fn[lb + 1 : rb]
                if ("n_out_padded" in expr) and ("hc_lr" in expr) and re.search(r"\btid\b", expr):
                    pw_ok = True
                    break
        pos = idx + 1
    if not pw_ok:
        errs.append(("R1_INJ4_PARTIALS_WRITE_BAD",
                     "INJ4 partials write must index n_out_padded + (hc_lr + tid)"))
    sas = extract_static_asserts(fn)
    if not sas:
        errs.append(("R1_INJ4_STATIC_ASSERT_MISSING",
                     "INJ4 kernel must static_assert SMEM budget"))
    elif not any("2560" in a for a in sas):
        errs.append(("R1_INJ4_STATIC_ASSERT_BUDGET_BAD",
                     "INJ4 static_assert must use 2560u budget"))
    smem, serr = measure_kernel_smem(fn, "inj4")
    if smem is None:
        errs.append(("R1_INJ4_SMEM_MEASURE_FAILED", serr))
    elif smem > SMEM_BUDGET_B:
        errs.append(("R1_INJ4_SMEM_EXCEEDED", f"INJ4 raw SMEM {smem} B > {SMEM_BUDGET_B} B"))
    return errs


def _audit_host(host: str, errs: List[Tuple[str, str]]) -> None:
    if not re.search(r"\bmusa_gr_r16_2half_grid_enabled\s*\(\s*\)", host):
        errs.append(("R1_HOST_ENV_CALL_MISSING", "host must call musa_gr_r16_2half_grid_enabled()"))
    if not re.search(r"\bmusa_gr_r16_split_inj4_enabled\s*\(\s*\)", host):
        errs.append(("R1_HOST_SPLIT_INJ4_ENV_CALL_MISSING",
                     "host must call musa_gr_r16_split_inj4_enabled()"))

    inj4_launches = find_kernel_launches(host, "imma_gr_down_inj4_r8_2half_kernel")
    if not inj4_launches:
        errs.append(("R1_HOST_INJ4_LAUNCH_MISSING", "host missing imma_gr_down_inj4_r8_2half_kernel launch"))
    else:
        for pos, parts in inj4_launches:
            ok = False
            if len(parts) >= 2 and _check_threads_expr(host, parts[1], "256"):
                dimargs = _resolve_dim3(host, parts[0])
                if dimargs and len(dimargs) >= 1 and _launch_x_is_2(host, dimargs[0]) and \
                        _check_dim3_yz(host, dimargs, r"4u?", r"1u?"):
                    ok = True
            if not ok:
                errs.append(("R1_HOST_INJ4_DIM_BAD",
                             "inj4 launch must use dim3(2u, 4u, 1u) with 256 threads"))
                break

    dg_launches = find_kernel_launches(host, "imma_gr_down_prequant_r8_2half_grid_kernel")
    tail_ok = False
    fallback_ok = False
    for pos, parts in dg_launches:
        if len(parts) < 2 or not _check_threads_expr(host, parts[1], "256"):
            continue
        dimargs = _resolve_dim3(host, parts[0])
        if not dimargs or len(dimargs) < 2:
            continue
        if not _check_dim3_yz(host, dimargs, r"4u?", r"1u?"):
            continue
        if _is_tailfree_x(host, dimargs[0]):
            tail_ok = True
        if _is_fallback_x(host, dimargs[0]):
            fallback_ok = True
    if not tail_ok:
        errs.append(("R1_HOST_DOWN_GRID_TAIL_FREE_DIM_BAD",
                     "host must launch down_grid with dim3(2u * unsigned(hc_lr / 16), 4u, 1u) @ 256T"))
    if not fallback_ok:
        errs.append(("R1_HOST_DOWN_GRID_FALLBACK_DIM_BAD",
                     "host must retain down_grid dim3(2u * unsigned((n_act + 15) / 16), 4u, 1u) @ 256T"))

    legacy_d = find_kernel_launches(host, "imma_gr_down_prequant_r8_2half_kernel")
    legacy_u = find_kernel_launches(host, "imma_gr_up_gate_mean_128cta_r8_2half_kernel")
    if not legacy_d or not legacy_u:
        errs.append(("R1_HOST_FALLBACK_REMOVED", "host must retain legacy 2half down/up fallback launches"))

    prep = find_kernel_launches(host, "imma_gr_prep_norm_quant_r16_kernel")
    fin = find_kernel_launches(host, "imma_gr_finish_lo_quant_kernel")
    ug = find_kernel_launches(host, "imma_gr_up_gate_mean_128cta_r8_2half_grid_kernel")
    ul = find_kernel_launches(host, "imma_gr_up_gate_mean_128cta_r8_2half_kernel")
    down_pos = [p for p, _ in dg_launches] + [p for p, _ in inj4_launches] + [p for p, _ in legacy_d]
    up_pos = [p for p, _ in ug] + [p for p, _ in ul]
    prep_pos = [p for p, _ in prep]
    fin_pos = [p for p, _ in fin]
    if not (prep_pos and down_pos and fin_pos and up_pos):
        errs.append(("R1_HOST_LAUNCH_ORDER_BAD", "missing prep/down/finish/up launch for order check"))
    elif not (max(prep_pos) < min(down_pos) and max(down_pos) < min(fin_pos) and
              max(fin_pos) < min(up_pos)):
        errs.append(("R1_HOST_LAUNCH_ORDER_BAD",
                     "launch order must be prep < all down (grid/inj4/legacy) < finish < all up"))


def audit_r1(hip_raw: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    hip = strip_comments(hip_raw)

    env_fn = extract_function(hip, "musa_gr_r16_split_inj4_enabled")
    if env_fn is None:
        errs.append(("R1_ENV_FN_MISSING", "missing musa_gr_r16_split_inj4_enabled in imma_repack.hip"))
    else:
        if "HERD_MUSA_GR_R16_SPLIT_INJ4" not in env_fn:
            errs.append(("R1_ENV_VAR_MISSING", "env fn missing HERD_MUSA_GR_R16_SPLIT_INJ4"))
        if not re.search(r"if\s*\(\s*!v\s*\|\|\s*v\s*\[\s*0\s*\]\s*==\s*'\\0'\s*\)\s*return\s+false\s*;", env_fn):
            errs.append(("R1_ENV_DEFAULT_ON", "env fn must default to OFF (return false when unset/empty)"))
        if not re.search(r"\breturn\s+true\b", env_fn):
            errs.append(("R1_ENV_OPTIN_TRUE_MISSING", "env fn missing opt-in return true for '1'"))
        if not re.search(r"\b(?:std::)?abort\s*\(", env_fn):
            errs.append(("R1_ENV_NO_ABORT", "env fn missing abort() on invalid values"))
        if "stderr" not in env_fn:
            errs.append(("R1_ENV_NO_STDERR", "env fn missing stderr diagnostic"))

    down_grid = extract_template_fn(hip, "imma_gr_down_prequant_r8_2half_grid_kernel")
    if down_grid is None:
        errs.append(("R1_DOWN_GRID_MISSING", "missing imma_gr_down_prequant_r8_2half_grid_kernel"))
    else:
        errs += audit_down_grid(down_grid)

    inj4 = extract_template_fn(hip, "imma_gr_down_inj4_r8_2half_kernel")
    if inj4 is None:
        errs.append(("R1_INJ4_MISSING", "missing imma_gr_down_inj4_r8_2half_kernel"))
    else:
        errs += audit_inj4(inj4)

    host = extract_function(hip, "imma_gr_r16_single_launch_norm_down_and_up_gate_mean")
    if host is None:
        errs.append(("R1_HOST_MISSING", "missing imma_gr_r16_single_launch_norm_down_and_up_gate_mean"))
    else:
        _audit_host(host, errs)
    return errs


# ---------------------------------------------------------------------------
# R2 fail-closed CCT
# ---------------------------------------------------------------------------

def run_env_cct() -> Tuple[bool, str]:
    clean = strip_comments(HIP.read_text())
    fn = extract_function(clean, "musa_gr_r16_split_inj4_enabled")
    if fn is None:
        return False, "musa_gr_r16_split_inj4_enabled not found in imma_repack.hip"
    code = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
        + fn
        + "\nint main() { std::printf(\"%d\\n\", musa_gr_r16_split_inj4_enabled() ? 1 : 0); return 0; }\n"
    )
    exe, err = compile_cached_cpp(code, "x25a_env_cct", ["-O0"])
    if exe is None:
        return False, f"env CCT compile failed: {err}"
    cases: List[Tuple[Optional[str], Optional[str]]] = [
        (None, "0"), ("", "0"), ("0", "0"), ("1", "1"),
        ("2", None), ("-1", None), ("true", None), ("01", None), ("1 ", None), ("abc", None),
    ]
    for val, expect in cases:
        env = os.environ.copy()
        env.pop("HERD_MUSA_GR_R16_SPLIT_INJ4", None)
        if val is not None:
            env["HERD_MUSA_GR_R16_SPLIT_INJ4"] = val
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
#define __expf(x) ::expf(x)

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

static bool compare_used_cols(const std::vector<uint32_t>& ref,
                              const std::vector<uint32_t>& got,
                              int rows, int n_pad, int n_used_cols,
                              const char* tag, bool verbose) {
    for (int r = 0; r < rows; ++r) {
        for (int ks = 0; ks < 4; ++ks) {
            for (int col = 0; col < n_used_cols; ++col) {
                const size_t idx = (size_t(r) * 4u + size_t(ks)) * size_t(n_pad) + size_t(col);
                if (ref[idx] != got[idx]) {
                    if (verbose) {
                        std::printf("FAIL %s used mismatch row=%d ks=%d col=%d ref=%08x got=%08x\n",
                                    tag, r, ks, col, ref[idx], got[idx]);
                    }
                    return false;
                }
            }
        }
    }
    return true;
}

static bool guard_intact(const std::vector<uint32_t>& buf, size_t begin) {
    for (size_t i = begin; i < buf.size(); ++i) {
        if (buf[i] != 0xDEADBEEFu) return false;
    }
    return true;
}

static bool padding_intact(const std::vector<uint32_t>& buf, int rows, int n_pad, int n_used_cols) {
    for (int r = 0; r < rows; ++r) {
        for (int ks = 0; ks < 4; ++ks) {
            for (int col = n_used_cols; col < n_pad; ++col) {
                const size_t idx = (size_t(r) * 4u + size_t(ks)) * size_t(n_pad) + size_t(col);
                if (buf[idx] != 0xDEADBEEFu) return false;
            }
        }
    }
    return true;
}

template <bool IS_U4>
static int run_case(const char* name, int rows, int hc_lr, bool fused_inj, uint32_t seed, CtaRuntime& rt) {
    const int n_act_ref = hc_lr + (fused_inj ? 4 : 0);
    const int n_pad = ((n_act_ref + 63) / 64) * 64;
    const int grid_x_ref = (n_act_ref + 15) / 16;
    const int n_used_cols = n_act_ref;
    const int grid_x_cand = hc_lr / 16;
    const size_t partial_words = size_t(rows) * 4u * size_t(n_pad);
    const size_t guard_words = 512;
    std::vector<uint32_t> ref_buf(partial_words + guard_words, 0xDEADBEEFu);
    std::vector<uint32_t> got_buf(partial_words + guard_words, 0xDEADBEEFu);

    const int max_b64 = (grid_x_ref - 1) >> 2;
    const size_t per_b64 = size_t(8192 >> (IS_U4 ? 7 : 6)) * 4u * 64u;
    const size_t w_count = size_t(max_b64 + 1) * per_b64 + 8192u;
    auto w = make_u4vec(w_count, seed + 1u);
    auto seg_u32 = make_u32(2u * 4u * 8u * 512u, seed + 2u);
    auto seg_sc = make_f32(2u * 4u * 8u, seed + 3u, -1.5f, 1.5f);
    auto seg_su = make_u32(2u * 4u * 8u, seed + 4u);
    float* ref_p = reinterpret_cast<float*>(ref_buf.data());
    float* got_p = reinterpret_cast<float*>(got_buf.data());

    // Reference: legacy 2-half kernel over full n_act_ref columns.
    for (int by = 0; by < 4; ++by) {
        for (int bx = 0; bx < grid_x_ref; ++bx) {
            rt.run(dim3(unsigned(bx), unsigned(by), 1u), [&]() {
                imma_gr_down_prequant_r8_2half_kernel<IS_U4>(
                    w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(),
                    ref_p, 8192, n_pad, rows);
            });
        }
    }

    // Candidate: slimmed grid kernel over hc_lr columns (2 halves x grid_x_cand x 4 ks).
    int grid_barriers = 0;
    for (int by = 0; by < 4; ++by) {
        for (int bx = 0; bx < 2 * grid_x_cand; ++bx) {
            int b = rt.run(dim3(unsigned(bx), unsigned(by), 1u), [&]() {
                imma_gr_down_prequant_r8_2half_grid_kernel<IS_U4>(
                    w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(),
                    got_p, 8192, n_pad, rows);
            });
            grid_barriers += b;
            if (rows <= 8 && (bx & 1)) {
                if (b != 0) {
                    std::printf("FAIL %s down_grid half=1 rows=%d bx=%d barriers=%d (expected 0)\n",
                                name, rows, bx, b);
                    return 1;
                }
            }
        }
    }

    // Candidate: 8-CTA 16-way L1-direct inj4 kernel for columns [hc_lr..hc_lr+3].
    int inj_barriers = 0;
    if (fused_inj) {
        for (int by = 0; by < 4; ++by) {
            for (int bx = 0; bx < 2; ++bx) {
                int b = rt.run(dim3(unsigned(bx), unsigned(by), 1u), [&]() {
                    imma_gr_down_inj4_r8_2half_kernel<IS_U4>(
                        w.data(), seg_u32.data(), seg_sc.data(), seg_su.data(),
                        got_p, 8192, n_pad, hc_lr, rows);
                });
                inj_barriers += b;
                if (rows <= 8 && (bx & 1)) {
                    if (b != 0) {
                        std::printf("FAIL %s inj4 half=1 rows=%d bx=%d barriers=%d (expected 0)\n",
                                    name, rows, bx, b);
                        return 1;
                    }
                }
            }
        }
    }

    if (!compare_used_cols(ref_buf, got_buf, rows, n_pad, n_used_cols, name, true)) return 1;
    if (!guard_intact(got_buf, partial_words)) {
        std::printf("FAIL %s candidate guard sentinel corrupted\n", name);
        return 1;
    }
    if (!guard_intact(ref_buf, partial_words)) {
        std::printf("FAIL %s reference guard sentinel corrupted\n", name);
        return 1;
    }
    if (!padding_intact(got_buf, rows, n_pad, n_used_cols)) {
        std::printf("FAIL %s candidate wrote beyond used columns\n", name);
        return 1;
    }
    std::printf("CASE_OK %s rows=%d hc_lr=%d fused=%d u4=%d barriers=%d+%d\n",
                name, rows, hc_lr, int(fused_inj), int(IS_U4), grid_barriers, inj_barriers);
    return 0;
}

static bool negative_witnesses() {
    const int rows = 3, n_pad = 128, n_used = 68;
    std::vector<uint32_t> ref(size_t(rows) * 4u * size_t(n_pad), 0x12345678u);
    std::vector<uint32_t> got = ref;
    // 1) Missing inj4: perturb column hc_lr (=64) in the synthetic 68-column window
    got[size_t(64)] ^= 1u;
    if (compare_used_cols(ref, got, rows, n_pad, n_used, "neg_missing_inj4", false)) return false;
    // 2) Missing high 8 k_sub contributions: perturb a used column from grid part
    got = ref;
    got[(size_t(1) * 4u + 2u) * size_t(n_pad) + 5u] += 7u;
    if (compare_used_cols(ref, got, rows, n_pad, n_used, "neg_missing_hi_ksub", false)) return false;
    // 3) b64/sub misalignment: perturb a boundary column
    got = ref;
    got[(size_t(2) * 4u + 3u) * size_t(n_pad) + 63u] ^= 0x80000000u;
    if (compare_used_cols(ref, got, rows, n_pad, n_used, "neg_b64_sub_bad", false)) return false;
    return true;
}

int main() {
    if (!negative_witnesses()) {
        std::printf("NEGATIVE_WITNESS_FAIL\n");
        return 9;
    }
    std::printf("NEGATIVE_WITNESS_OK\n");
    CtaRuntime rt;
    int fails = 0;
    int count = 0;
    const int row_vals[5] = {8, 9, 12, 15, 16};
    const int hcs[2] = {128, 256};
    try {
        for (int ri = 0; ri < 5; ++ri) {
            for (int hi = 0; hi < 2; ++hi) {
                for (int u4i = 0; u4i < 2; ++u4i) {
                    for (int fi = 0; fi < 2; ++fi) {
                        const int rows = row_vals[ri];
                        const int hc = hcs[hi];
                        const bool u4 = (u4i == 1);
                        const bool fused = (fi == 1);
                        char nm[128];
                        std::snprintf(nm, sizeof(nm), "r%d_h%d_u%d_f%d", rows, hc, int(u4), int(fused));
                        const uint32_t seed = 0x2500u + uint32_t(count) * 17u;
                        if (u4) fails += run_case<true>(nm, rows, hc, fused, seed, rt);
                        else fails += run_case<false>(nm, rows, hc, fused, seed, rt);
                        ++count;
                    }
                }
            }
        }
    } catch (const std::exception& e) {
        std::printf("ORACLE_EXCEPTION: %s\n", e.what());
        return 2;
    }
    if (fails == 0) {
        std::printf("X25A_ORACLE_OK cases=%d\n", count);
    }
    return fails == 0 ? 0 : 1;
}
'''


def run_r3_oracle() -> Tuple[Optional[pathlib.Path], str, str]:
    clean = strip_comments(HIP.read_text())
    specs = [
        ("imma_reduce4_u32_smem", extract_function(clean, "imma_reduce4_u32_smem")),
        ("imma_reduce4_u32_pair_smem", extract_function(clean, "imma_reduce4_u32_pair_smem")),
        ("imma_gr_down_prequant_r8_2half_kernel", extract_template_fn(clean, "imma_gr_down_prequant_r8_2half_kernel")),
        ("imma_gr_down_prequant_r8_2half_grid_kernel", extract_template_fn(clean, "imma_gr_down_prequant_r8_2half_grid_kernel")),
        ("imma_gr_down_inj4_r8_2half_kernel", extract_template_fn(clean, "imma_gr_down_inj4_r8_2half_kernel")),
    ]
    missing = [nm for nm, fn in specs if fn is None]
    if missing:
        return None, "", f"missing functions for oracle: {missing}"
    code = (
        FIBER_PRELUDE
        + "\n// === EXTRACTED LIVE KERNELS ===\n"
        + "\n\n".join(fn for _, fn in specs if fn is not None)
        + ORACLE_MAIN
    )
    exe, err = compile_cached_cpp(
        code, "x25a_oracle",
        ["-O1", "-fsanitize=undefined", "-fno-sanitize-recover=undefined"], ["-lm"],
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


def _mutate_first_launch_dim_x(host: str, kernel_name: str, new_x: str = "3u") -> str:
    spans = find_kernel_launches(host, kernel_name)
    if not spans:
        raise AssertionError(f"no launch for {kernel_name}")
    pos, _parts = spans[0]
    angle = host.find("<<<", pos)
    end = host.find(">>>", angle)
    if angle < 0 or end < 0:
        raise AssertionError(f"bad launch syntax for {kernel_name}")
    inner = host[angle + 3 : end]
    first = split_top_level(inner)[0]
    if "dim3" in first:
        lp = first.find("(")
        rp = match_delim(first, lp, "(", ")")
        dparts = split_top_level(first[lp + 1 : rp])
        dparts[0] = new_x
        new_first = first[: lp + 1] + ", ".join(dparts) + first[rp:]
        new_inner = inner.replace(first, new_first, 1)
        return host[: angle + 3] + new_inner + host[end:]
    # variable form: mutate definition dim3 <var>(x, y, z)
    m = re.search(rf"\bdim3\s+{re.escape(first)}\s*\(", host)
    if not m:
        raise AssertionError(f"cannot resolve launch dim variable {first!r}")
    lp = m.end() - 1
    rp = match_delim(host, lp, "(", ")")
    dparts = split_top_level(host[lp + 1 : rp])
    dparts[0] = new_x
    return host[: lp + 1] + ", ".join(dparts) + host[rp:]


def _mutate_dim_x_by_pred(host: str, want_pred, repl_fn) -> str:
    """Find a dim3 definition/call whose x arg matches want_pred and replace only its x arg."""
    # 1) dim3 variable definitions: dim3 NAME(args...)
    for m in re.finditer(r"\bdim3\s+([A-Za-z_]\w*)\s*\(", host):
        lp = m.end() - 1
        rp = match_delim(host, lp, "(", ")")
        if rp < 0:
            continue
        args = split_top_level(host[lp + 1 : rp])
        if args and want_pred(host, args[0]):
            new_args = [repl_fn(args[0])] + args[1:]
            new_def = "dim3 " + m.group(1) + "(" + ", ".join(new_args) + ")"
            return host[: m.start()] + new_def + host[rp + 1 :]
    # 2) inline dim3(...) calls (e.g. <<<dim3(2u, 4u, 1u), ...>>>)
    pos = 0
    while True:
        m = re.search(r"\bdim3\s*\(", host[pos:])
        if not m:
            break
        start = pos + m.start()
        lp = pos + m.end() - 1
        rp = match_delim(host, lp, "(", ")")
        if rp < 0:
            break
        args = split_top_level(host[lp + 1 : rp])
        if args and want_pred(host, args[0]):
            new_args = [repl_fn(args[0])] + args[1:]
            return host[:lp + 1] + ", ".join(new_args) + host[rp:]
        pos = rp + 1
    raise AssertionError("no dim3 definition/call matched predicate")


def _remove_tid_from_partials_index(fn: str) -> str:
    for m in re.finditer(r"\bpartials\s*\[", fn):
        lb = m.end() - 1
        rb = match_delim(fn, lb, "[", "]")
        if rb < 0:
            raise AssertionError("partials index unbalanced")
        expr = fn[lb + 1 : rb]
        if re.search(r"\btid\b", expr):
            new_expr = re.sub(r"\bhc_lr\s*\+\s*tid\b", "hc_lr", expr)
            if new_expr == expr:
                new_expr = re.sub(r"\btid\b", "0", expr)
            return fn[: lb + 1] + new_expr + fn[rb:]
    raise AssertionError("no partials[...] write index with tid anchor found")


def build_mutants(live_clean: str) -> List[Tuple[str, str, str]]:
    """Returns (name, mutated_clean_hip, expected_rule_id)."""
    muts: List[Tuple[str, str, str]] = []
    env = extract_function(live_clean, "musa_gr_r16_split_inj4_enabled")
    host = extract_function(live_clean, "imma_gr_r16_single_launch_norm_down_and_up_gate_mean")
    down_grid = extract_template_fn(live_clean, "imma_gr_down_prequant_r8_2half_grid_kernel")
    inj4 = extract_template_fn(live_clean, "imma_gr_down_inj4_r8_2half_kernel")
    if not env or not host or not down_grid or not inj4:
        raise AssertionError("live source missing env/host/down_grid/inj4; cannot build mutants")

    def add_fn(name: str, fn_txt: str, new_fn: str, expected: str) -> None:
        if fn_txt not in live_clean:
            raise AssertionError(f"mutant {name}: function span not found")
        muts.append((name, live_clean.replace(fn_txt, new_fn, 1), expected))

    # --- env mutants ---
    new_env, n = re.subn(
        r"(if\s*\(\s*!v\s*\|\|\s*v\s*\[\s*0\s*\]\s*==\s*'\\0'\s*\)\s*return\s+)false(\s*;)",
        r"\1true\2",
        env,
        count=1,
    )
    if n == 0:
        raise AssertionError("ENV_DEFAULT_ON anchor missing")
    add_fn("M01_ENV_DEFAULT_ON", env, new_env, "R1_ENV_DEFAULT_ON")
    m = re.search(r"(?:std::)?abort\s*\(\s*\)\s*;", env)
    if not m:
        raise AssertionError("ENV_NO_ABORT anchor missing")
    add_fn("M02_ENV_NO_ABORT", env, env[: m.start()] + "return false;" + env[m.end() :], "R1_ENV_NO_ABORT")
    if "stderr" not in env:
        raise AssertionError("ENV_NO_STDERR anchor missing")
    add_fn("M03_ENV_NO_STDERR", env, re.sub(r"\bstderr\b", "stdout", env), "R1_ENV_NO_STDERR")
    if "HERD_MUSA_GR_R16_SPLIT_INJ4" not in env:
        raise AssertionError("ENV_VAR_MISSING anchor missing")
    add_fn("M04_ENV_VAR_MISSING", env,
           env.replace("HERD_MUSA_GR_R16_SPLIT_INJ4", "HERD_MUSA_WRONG"), "R1_ENV_VAR_MISSING")

    # --- down_grid mutants ---
    add_fn("M05_DOWN_GRID_MISSING", down_grid,
           down_grid.replace("imma_gr_down_prequant_r8_2half_grid_kernel",
                             "imma_gr_down_prequant_r8_2half_grid_kernel_rm", 1),
           "R1_DOWN_GRID_MISSING")
    m = re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", down_grid)
    if not m:
        raise AssertionError("DOWN_GRID_LAUNCH_BOUNDS anchor missing")
    add_fn("M06_DOWN_GRID_LAUNCH_BOUNDS_BAD", down_grid,
           down_grid[: m.start()] + "__launch_bounds__(256, 2)" + down_grid[m.end() :],
           "R1_DOWN_GRID_LAUNCH_BOUNDS_BAD")
    add_fn("M07_DOWN_GRID_OUTER_HALF_LOOP", down_grid,
           _inject_before_close(down_grid, "for (int half = 0; half < 2; ++half) {}"),
           "R1_DOWN_GRID_OUTER_HALF_LOOP")
    m = re.search(r"(\bhalf\s*=\s*[^;]*?&\s*)1u?\b", down_grid)
    if not m:
        raise AssertionError("DOWN_GRID_HALF_COORD anchor missing")
    add_fn("M08_DOWN_GRID_HALF_COORD_BAD", down_grid,
           down_grid[: m.start()] + m.group(1) + "0" + down_grid[m.end() :],
           "R1_DOWN_GRID_HALF_COORD_BAD")
    m = re.search(r"(\bsub_g\s*=\s*[^;]*?>>\s*)1u?\b", down_grid)
    if not m:
        raise AssertionError("DOWN_GRID_SUBG_COORD anchor missing")
    add_fn("M09_DOWN_GRID_SUBG_COORD_BAD", down_grid,
           down_grid[: m.start()] + m.group(1) + "2" + down_grid[m.end() :],
           "R1_DOWN_GRID_SUBG_COORD_BAD")
    if "blockIdx.y" not in down_grid:
        raise AssertionError("DOWN_GRID_KGRP anchor missing")
    add_fn("M10_DOWN_GRID_KGRP_COORD_BAD", down_grid,
           down_grid.replace("blockIdx.y", "blockIdx.x"), "R1_DOWN_GRID_KGRP_COORD_BAD")
    m = re.search(r"(\br_base\s*=\s*half\s*\*\s*)8u?\b", down_grid)
    if not m:
        m = re.search(r"(\br_base\s*=\s*)half\b", down_grid)
        if not m:
            raise AssertionError("DOWN_GRID_RBASE anchor missing")
        new_dg = down_grid[: m.start()] + "r_base = half * 4" + down_grid[m.end() :]
    else:
        new_dg = down_grid[: m.start()] + m.group(1) + "4" + down_grid[m.end() :]
    add_fn("M11_DOWN_GRID_RBASE_BAD", down_grid, new_dg, "R1_DOWN_GRID_RBASE_BAD")
    m = re.search(r"\bh_rows\s*=\s*([^;]+);", down_grid)
    if not m:
        raise AssertionError("DOWN_GRID_HROWS anchor missing")
    new_dg = down_grid[: m.start()] + "h_rows = 8;" + down_grid[m.end() :]
    add_fn("M12_DOWN_GRID_HROWS_BAD", down_grid, new_dg, "R1_DOWN_GRID_HROWS_BAD")
    pat_early = r"if\s*\(\s*h_rows\s*<=\s*0u?\s*\)\s*(?:\{\s*return\s*;\s*\}|return\s*;)"
    new_dg, n = re.subn(pat_early, "", down_grid)
    if n == 0:
        raise AssertionError("DOWN_GRID_HROWS_EARLY anchor missing")
    add_fn("M13_DOWN_GRID_HROWS_EARLY_RETURN_MISSING", down_grid, new_dg,
           "R1_DOWN_GRID_HROWS_EARLY_RETURN_MISSING")
    m = re.search(r"__shared__\s+volatile\s+(?:int|uint32_t)\s+s_ep\s*\[\s*4\s*\]\s*;", down_grid)
    if not m:
        raise AssertionError("DOWN_GRID_SEP decl anchor missing")
    add_fn("M14_DOWN_GRID_SEP_MISSING", down_grid,
           down_grid[: m.start()] + down_grid[m.end() :], "R1_DOWN_GRID_SEP_MISSING")
    add_fn("M15_DOWN_GRID_SEP_NOT_VOLATILE", down_grid,
           down_grid[: m.start()] + "__shared__ int s_ep[4];" + down_grid[m.end() :],
           "R1_DOWN_GRID_SEP_NOT_VOLATILE")
    new_dg, n = re.subn(r"\btid\s*==\s*0u?\b", "tid == 1", down_grid)
    if n == 0:
        raise AssertionError("DOWN_GRID_SEP_INIT anchor missing")
    add_fn("M16_DOWN_GRID_SEP_INIT_MISSING", down_grid, new_dg, "R1_DOWN_GRID_SEP_INIT_MISSING")
    add_fn("M17_DOWN_GRID_STATIC_ASSERT_MISSING", down_grid,
           _remove_static_asserts(down_grid), "R1_DOWN_GRID_STATIC_ASSERT_MISSING")
    add_fn("M18_DOWN_GRID_SHFL_FORBIDDEN", down_grid,
           _inject_after_open(down_grid, "(void)__shfl_xor_sync(0xffffffffu, 0u, 1);"),
           "R1_DOWN_GRID_SHFL_FORBIDDEN")
    add_fn("M19_DOWN_GRID_ATOMIC_FORBIDDEN", down_grid,
           _inject_after_open(down_grid, "(void)atomicAdd;"), "R1_DOWN_GRID_ATOMIC_FORBIDDEN")
    add_fn("M20_DOWN_GRID_SMEM_EXCEEDED", down_grid,
           _inject_before_close(down_grid, "__shared__ float s_bloat[256];"),
           "R1_DOWN_GRID_SMEM_EXCEEDED")

    # --- inj4 mutants ---
    add_fn("M21_INJ4_MISSING", inj4,
           inj4.replace("imma_gr_down_inj4_r8_2half_kernel",
                        "imma_gr_down_inj4_r8_2half_kernel_rm", 1),
           "R1_INJ4_MISSING")
    m = re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", inj4)
    if not m:
        raise AssertionError("INJ4_LAUNCH_BOUNDS anchor missing")
    add_fn("M22_INJ4_LAUNCH_BOUNDS_BAD", inj4,
           inj4[: m.start()] + "__launch_bounds__(256, 2)" + inj4[m.end() :],
           "R1_INJ4_LAUNCH_BOUNDS_BAD")
    # signature: rename int hc_lr in parameter list only
    params = get_params(inj4, "imma_gr_down_inj4_r8_2half_kernel")
    if params is None or "int hc_lr" not in params:
        # tolerate spacing
        m = re.search(r"\bint\s+hc_lr\b", params or "")
        if not m:
            raise AssertionError("INJ4_SIGNATURE anchor missing")
        old_p = params
        new_p = params[: m.start()] + "int hc_lr_bad" + params[m.end() :]
    else:
        old_p = params
        new_p = params.replace("int hc_lr", "int hc_lr_bad", 1)
    add_fn("M23_INJ4_SIGNATURE_BAD", inj4, inj4.replace(old_p, new_p, 1), "R1_INJ4_SIGNATURE_BAD")
    m = re.search(r"(\bhalf\s*=\s*[^;]*?&\s*)1u?\b", inj4)
    if not m:
        raise AssertionError("INJ4_HALF_COORD anchor missing")
    add_fn("M24_INJ4_HALF_COORD_BAD", inj4,
           inj4[: m.start()] + m.group(1) + "0" + inj4[m.end() :],
           "R1_INJ4_HALF_COORD_BAD")
    if "blockIdx.y" not in inj4:
        raise AssertionError("INJ4_KGRP anchor missing")
    add_fn("M25_INJ4_KGRP_COORD_BAD", inj4,
           inj4.replace("blockIdx.y", "blockIdx.x"), "R1_INJ4_KGRP_COORD_BAD")
    m = re.search(r"(\br_base\s*=\s*half\s*\*\s*)8u?\b", inj4)
    if not m:
        m = re.search(r"(\br_base\s*=\s*)half\b", inj4)
        if not m:
            raise AssertionError("INJ4_RBASE anchor missing")
        new_i = inj4[: m.start()] + "r_base = half * 4" + inj4[m.end() :]
    else:
        new_i = inj4[: m.start()] + m.group(1) + "4" + inj4[m.end() :]
    add_fn("M26_INJ4_RBASE_BAD", inj4, new_i, "R1_INJ4_RBASE_BAD")
    m = re.search(r"\bh_rows\s*=\s*([^;]+);", inj4)
    if not m:
        raise AssertionError("INJ4_HROWS anchor missing")
    new_i = inj4[: m.start()] + "h_rows = 8;" + inj4[m.end() :]
    add_fn("M27_INJ4_HROWS_BAD", inj4, new_i, "R1_INJ4_HROWS_BAD")
    new_i, n = re.subn(pat_early, "", inj4)
    if n == 0:
        raise AssertionError("INJ4_HROWS_EARLY anchor missing")
    add_fn("M28_INJ4_HROWS_EARLY_RETURN_MISSING", inj4, new_i,
           "R1_INJ4_HROWS_EARLY_RETURN_MISSING")
    m = re.search(r"(\bk_sub\s*=\s*[^;]*?>>\s*)4u?\b", inj4)
    if not m:
        raise AssertionError("INJ4_TID16 anchor missing")
    add_fn("M29_INJ4_TID16_BAD", inj4,
           inj4[: m.start()] + m.group(1) + "6" + inj4[m.end() :], "R1_INJ4_TID16_BAD")
    m = re.search(r"(\bcol4\s*=\s*[^;]*?>>\s*)2u?\b", inj4)
    if not m:
        raise AssertionError("INJ4_KMAP anchor missing")
    add_fn("M30_INJ4_KMAP_BAD", inj4,
           inj4[: m.start()] + m.group(1) + "1" + inj4[m.end() :], "R1_INJ4_KMAP_BAD")
    m = re.search(r"(\bb64\s*=\s*[^;]*?>>\s*)6u?\b", inj4)
    if not m:
        raise AssertionError("INJ4_WEIGHT_BLOCK anchor missing")
    add_fn("M31_INJ4_WEIGHT_BLOCK_BAD", inj4,
           inj4[: m.start()] + m.group(1) + "5" + inj4[m.end() :], "R1_INJ4_WEIGHT_BLOCK_BAD")
    add_fn("M32_INJ4_SHFL_FORBIDDEN", inj4,
           _inject_after_open(inj4, "(void)__shfl_xor_sync(0xffffffffu, 0u, 1);"),
           "R1_INJ4_SHFL_FORBIDDEN")
    add_fn("M33_INJ4_ATOMIC_FORBIDDEN", inj4,
           _inject_after_open(inj4, "(void)atomicAdd;"), "R1_INJ4_ATOMIC_FORBIDDEN")
    add_fn("M34_INJ4_STATIC_ASSERT_MISSING", inj4,
           _remove_static_asserts(inj4), "R1_INJ4_STATIC_ASSERT_MISSING")
    add_fn("M35_INJ4_SMEM_EXCEEDED", inj4,
           _inject_before_close(inj4, "__shared__ float s_bloat[256];"),
           "R1_INJ4_SMEM_EXCEEDED")
    new_i = _remove_tid_from_partials_index(inj4)
    add_fn("M36_INJ4_PARTIALS_WRITE_BAD", inj4, new_i, "R1_INJ4_PARTIALS_WRITE_BAD")

    # --- host mutants ---
    new_h = re.sub(r"\bmusa_gr_r16_split_inj4_enabled\s*\(\s*\)", "true", host)
    if new_h == host:
        raise AssertionError("HOST_SPLIT_INJ4_ENV anchor missing")
    add_fn("M37_HOST_SPLIT_INJ4_ENV_CALL_MISSING", host, new_h, "R1_HOST_SPLIT_INJ4_ENV_CALL_MISSING")
    if "imma_gr_down_inj4_r8_2half_kernel" not in host:
        raise AssertionError("HOST_INJ4_LAUNCH anchor missing")
    new_h = host.replace("imma_gr_down_inj4_r8_2half_kernel", "imma_gr_down_inj4_r8_2half_kernel_rm")
    add_fn("M38_HOST_INJ4_LAUNCH_MISSING", host, new_h, "R1_HOST_INJ4_LAUNCH_MISSING")
    new_h = _mutate_first_launch_dim_x(host, "imma_gr_down_inj4_r8_2half_kernel", "3u")
    add_fn("M39_HOST_INJ4_DIM_BAD", host, new_h, "R1_HOST_INJ4_DIM_BAD")
    # tail-free dim: mutate the down_grid launch dim whose x resolves to hc_lr/16
    def _tail_repl(expr: str) -> str:
        out, n = re.subn(r"\bhc_lr\s*/\s*16\b", "hc_lr / 8", expr)
        if n == 0:
            out, n = re.subn(r"\bhc_lr\s*>>\s*4\b", "hc_lr >> 3", expr)
        if n == 0:
            raise AssertionError("tail-free x expr has no hc_lr/16 anchor")
        return out

    def _fallback_repl(expr: str) -> str:
        out, n = re.subn(r"\(\s*n_act\s*\+\s*15\s*\)\s*/\s*16", "(n_act + 15) / 8", expr)
        if n == 0:
            out, n = re.subn(r"\bn_act\s*/\s*16\b", "n_act / 8", expr)
        if n == 0:
            raise AssertionError("fallback x expr has no (n_act+15)/16 anchor")
        return out

    new_h = _mutate_dim_x_by_pred(host, _is_tailfree_x, _tail_repl)
    add_fn("M40_HOST_DOWN_GRID_TAIL_FREE_DIM_BAD", host, new_h, "R1_HOST_DOWN_GRID_TAIL_FREE_DIM_BAD")
    new_h = _mutate_dim_x_by_pred(host, _is_fallback_x, _fallback_repl)
    add_fn("M41_HOST_DOWN_GRID_FALLBACK_DIM_BAD", host, new_h, "R1_HOST_DOWN_GRID_FALLBACK_DIM_BAD")
    if "imma_gr_finish_lo_quant_kernel" not in host:
        raise AssertionError("HOST_LAUNCH_ORDER anchor missing")
    new_h = host.replace("imma_gr_finish_lo_quant_kernel", "imma_gr_up_gate_mean_128cta_r8_2half_kernel<true, true>")
    add_fn("M42_HOST_LAUNCH_ORDER_BAD", host, new_h, "R1_HOST_LAUNCH_ORDER_BAD")
    new_h, n = re.subn(r"\bmusa_gr_r16_2half_grid_enabled\s*\(\s*\)", "true", host)
    if n == 0:
        raise AssertionError("HOST_ENV_CALL anchor missing")
    add_fn("M43_HOST_ENV_CALL_MISSING", host, new_h, "R1_HOST_ENV_CALL_MISSING")
    return muts


class TestWaveX25aGrDown4ClusterAndInj4(unittest.TestCase):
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
        self.assertIn("NEGATIVE_WITNESS_OK", out, f"R3 negative witness failed:\n{out}")
        self.assertIn("X25A_ORACLE_OK cases=40", out, f"R3 oracle incomplete:\n{out}")

    def test_r4_adversarial_single_fault_mutants(self) -> None:
        live_clean = strip_comments(HIP.read_text())
        base_errs = audit_r1(live_clean)
        self.assertEqual(base_errs, [], f"live base must pass audit before mutants; got {base_errs}")
        mutants = build_mutants(live_clean)
        self.assertGreaterEqual(len(mutants), 20)
        for name, mutated, expected in mutants:
            errs = audit_r1(mutated)
            ids = [rid for rid, _ in errs]
            self.assertIn(expected, ids, f"mutant {name} was NOT killed by {expected}; got {errs}")
            self.assertEqual(set(ids), {expected},
                             f"mutant {name} triggered unexpected extra rules: {errs}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
