#!/usr/bin/env python3
"""Wave X22-C Independent Adversarial TDD Suite (pure CPU, no source edits, no remote GPU).

Covered contract slices:
  R1: Cross-file static contract audit (imma_repack.hpp, imma_repack.hip, seams.cpp)
      + g++ exact SMEM measurement for the two new 2-half kernels.
  R2: 10-point fail-closed CCT on live `musa_gr_r16_single_launch_enabled()`.
  R3: C++20 UBSan end-to-end 0-ULP Oracle over
      rows in {9,10,12,15,16} x IS_U4 in {false,true} x {DO_MOE,WRITE_PREV,READ_ONLY}
      x INPLACE_R in {true,false} x fused_inj in {false,true},
      comparing the single-launch 2-half layout (2 x 64 KiB seg slots, 4096 B lo_u32,
      64 B lo_sc + 64 B lo_su) against the sequential 2-chunk reference bit-for-bit
      on r_io / gr_xn / gr_lo / out_inj / out_mixed, plus negative self-checks
      (2048 B lo_sc offset overflow, missing half=1 r_base offsets).
  R4: 29 single-fault mutants over canonical clean fixtures killed by exact rule IDs.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
GM = ROOT / "features/grouped-moe/src"
HPP = GM / "imma_repack.hpp"
HIP = GM / "imma_repack.hip"
SEAMS = GM / "seams.cpp"

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x22c_cache"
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


def replace_once(src: str, old: str, new: str) -> str:
    if old not in src:
        raise AssertionError(f"mutant anchor not found: {old[:100]!r}")
    return src.replace(old, new, 1)


def replace_all(src: str, old: str, new: str) -> str:
    if old not in src:
        raise AssertionError(f"mutant anchor not found: {old[:100]!r}")
    return src.replace(old, new)


def extract_decl_params(src: str, name: str) -> Optional[List[str]]:
    m = re.search(rf"\bbool\s+{re.escape(name)}\s*\(([^;]*?)\)\s*;", src, re.S)
    if not m:
        return None
    body = m.group(1)
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in body:
        if ch in "([<{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur or body.strip():
        parts.append("".join(cur))
    norm = [re.sub(r"\s+", " ", p.strip()) for p in parts if p.strip()]
    return norm


def extract_shared_decls(func_src: str) -> List[str]:
    decls: List[str] = []
    i = 0
    while True:
        m = re.search(r"__shared__\b", func_src[i:])
        if not m:
            break
        start = i + m.start()
        j = i + m.end()
        depth = 0
        while j < len(func_src):
            ch = func_src[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            elif ch == ";" and depth == 0:
                break
            j += 1
        if j >= len(func_src):
            break
        decls.append(func_src[start : j + 1])
        i = j + 1
    return decls


def compile_cached_cpp(code: str, tag: str, extra_flags: List[str]) -> Tuple[Optional[pathlib.Path], str]:
    h = hashlib.sha256((tag + "\n" + " ".join(extra_flags) + "\n" + code).encode()).hexdigest()[:20]
    cpp = CACHE_DIR / f"{tag}_{h}.cpp"
    exe = CACHE_DIR / f"{tag}_{h}"
    if not exe.exists():
        cpp.write_text(code)
        cmd = ["g++", "-std=c++20", *extra_flags, str(cpp), "-o", str(exe)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            return None, f"compile failed rc={r.returncode}: {r.stderr[:1200]}"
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
    exe, err = compile_cached_cpp(code, f"x22c_smem_{label}", ["-O0"])
    if exe is None:
        return None, err
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    m = re.search(r"SMEM=(\d+)", r.stdout)
    if r.returncode != 0 or not m:
        return None, f"run rc={r.returncode} out={r.stdout!r} err={r.stderr[:400]!r}"
    return int(m.group(1)), ""


# ---------------------------------------------------------------------------
# R1 static audit (HPP + HIP + SEAMS)
# ---------------------------------------------------------------------------

def _half_loop_body(func_src: str, pragma_required: bool = True) -> Tuple[Optional[str], Optional[re.Match]]:
    m = re.search(
        r"(?:#pragma\s+unroll\s+1\s*\n\s*)?for\s*\(\s*int\s+half\s*=\s*0\s*;\s*half\s*<\s*2\s*;\s*\+\+\s*half\s*\)\s*\{",
        func_src,
    )
    if not m:
        return None, None
    lb = m.end() - 1
    rb = match_delim(func_src, lb, "{", "}")
    if rb < 0:
        return None, m
    return func_src[lb + 1 : rb], m


def _collect_if_return_false_conds(func_src: str) -> List[str]:
    conds: List[str] = []
    for m in re.finditer(r"\bif\s*\(", func_src):
        lp = m.end() - 1
        rp = match_delim(func_src, lp, "(", ")")
        if rp < 0:
            continue
        after = func_src[rp + 1 :]
        if re.match(r"\s*(?:\{\s*)?return\s+false\s*;", after):
            conds.append(func_src[lp + 1 : rp])
    return conds


def audit_r1(hpp_raw: str, hip_raw: str, seams_raw: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    def add(rule: str, msg: str) -> None:
        errs.append((rule, msg))

    hpp = strip_comments(hpp_raw)
    hip = strip_comments(hip_raw)
    seams = strip_comments(seams_raw)

    # ---- HPP declarations ----
    leg_decl = extract_decl_params(hpp, "imma_gr_fused_norm_down_and_up_gate_mean")
    if leg_decl is None:
        add("R1_LEGACY_DECL_REMOVED", "imma_repack.hpp missing legacy imma_gr_fused_norm_down_and_up_gate_mean declaration")
    r16_decl = extract_decl_params(hpp, "imma_gr_r16_single_launch_norm_down_and_up_gate_mean")
    if r16_decl is None:
        add("R1_HPP_DECL_MISSING", "imma_repack.hpp missing imma_gr_r16_single_launch_norm_down_and_up_gate_mean declaration")
    else:
        if len(r16_decl) != 21 or (leg_decl is not None and r16_decl != leg_decl):
            add("R1_HPP_SIG_MISMATCH",
                f"r16 declaration must have 21 params identical to legacy (got {len(r16_decl)}, legacy {len(leg_decl) if leg_decl else 'missing'})")

    # ---- HIP legacy preservation ----
    legacy_names = (
        "imma_gr_prep_norm_quant_kernel",
        "imma_gr_down_prequant_rN_kernel",
        "imma_gr_up_gate_mean_128cta_rN_kernel",
        "imma_gr_fused_norm_down_and_up_gate_mean",
    )
    legacy_missing = [nm for nm in legacy_names if extract_function(hip, nm) is None]
    if legacy_missing:
        add("R1_LEGACY_KERNEL_MISSING", f"legacy GR functions removed/changed: {legacy_missing}")
    leg_fused = extract_function(hip, "imma_gr_fused_norm_down_and_up_gate_mean")
    if leg_fused is not None:
        if not re.search(r"\brows\s*>\s*8\b", leg_fused):
            add("R1_LEGACY_ENTRY_CHANGED", "legacy imma_gr_fused_norm_down_and_up_gate_mean must still reject rows > 8")
        if not (re.search(r"\bhc\s*!=\s*4\b", leg_fused) and re.search(r"\bn_embd\s*!=\s*2048\b", leg_fused)):
            add("R1_LEGACY_ENTRY_CHANGED", "legacy imma_gr_fused_norm_down_and_up_gate_mean hc/n_embd guards changed")

    # ---- HIP prep_r16 kernel ----
    prep = extract_function(hip, "imma_gr_prep_norm_quant_r16_kernel")
    if prep is None:
        add("R1_PREP_R16_MISSING", "imma_repack.hip missing imma_gr_prep_norm_quant_r16_kernel")
    else:
        if not re.search(r"template\s*<\s*bool\s+DO_MOE\s*,\s*bool\s+WRITE_PREV\s*,\s*bool\s+WRITE_R_INPLACE\s*=\s*false(?:\s*,\s*bool\s+ZERO_SHFL\s*=\s*false)?\s*>", prep):
            add("R1_PREP_R16_TEMPLATE_BAD", "prep_r16 template must be <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false[, bool ZERO_SHFL = false]>")
        segidx_ok = (
            "seg_idx" in prep
            and re.search(r"r_idx\s*>>\s*3", prep) is not None
            and re.search(r"\*\s*32u?\b", prep) is not None
            and re.search(r"\bks\b", prep) is not None
            and re.search(r"r_idx\s*&\s*7", prep) is not None
        )
        if not segidx_ok:
            add("R1_PREP_R16_SEGIDX_BAD", "prep_r16 seg_idx must be (r_idx >> 3) * 32 + ks * 8 + (r_idx & 7)")
        if not (
            re.search(r"seg_u32\s*\+\s*seg_idx\s*\*\s*512u?", prep)
            and re.search(r"seg_sc\s*\[\s*seg_idx\s*\]", prep)
            and re.search(r"seg_su\s*\[\s*seg_idx\s*\]", prep)
        ):
            add("R1_PREP_R16_WRITE_BAD", "prep_r16 must write seg_u32 + seg_idx*512, seg_sc[seg_idx], seg_su[seg_idx]")

    # ---- HIP down_r8_2half kernel ----
    down = extract_function(hip, "imma_gr_down_prequant_r8_2half_kernel")
    if down is None:
        add("R1_DOWN_R8_2HALF_MISSING", "imma_repack.hip missing imma_gr_down_prequant_r8_2half_kernel")
    else:
        if not re.search(r"template\s*<\s*bool\s+IS_U4\s*>", down):
            add("R1_DOWN_TEMPLATE_BAD", "down_r8_2half template must be <bool IS_U4>")
        loop_m = re.search(
            r"#pragma\s+unroll\s+1\s*\n\s*for\s*\(\s*int\s+half\s*=\s*0\s*;\s*half\s*<\s*2\s*;\s*\+\+\s*half\s*\)\s*\{",
            down,
        )
        if not loop_m:
            add("R1_DOWN_UNROLL_HALF_BAD", "down_r8_2half missing `#pragma unroll 1` directly before `for (int half = 0; half < 2; ++half)`")
        hb: Optional[str] = None
        if loop_m:
            lb = loop_m.end() - 1
            rb = match_delim(down, lb, "{", "}")
            if rb >= 0:
                hb = down[lb + 1 : rb]
        if not re.search(r"const\s+int\s+r_base\s*=\s*half\s*\*\s*8\s*;", down):
            add("R1_DOWN_RBASE_BAD", "down_r8_2half missing `const int r_base = half * 8;`")
        hrows_ok = (
            re.search(r"const\s+int\s+h_rows\s*=", down)
            and re.search(r"rows\s*-\s*r_base", down)
            and (
                re.search(r"(?:std::)?min\s*\(\s*8\s*,\s*rows\s*-\s*r_base\s*\)", down)
                or re.search(r"\(\s*rows\s*-\s*r_base\s*<\s*8\s*\)\s*\?\s*\(\s*rows\s*-\s*r_base\s*\)\s*:\s*8", down)
            )
        )
        if not hrows_ok:
            add("R1_DOWN_HROWS_BAD", "down_r8_2half h_rows must clamp rows - r_base to 8")
        seg_stmt = re.search(r"seg_base\s*=[^;]+;", down)
        seg_ok = False
        if seg_stmt:
            sg = seg_stmt.group(0)
            has_512 = re.search(r"\b512u?\b", sg) is not None
            via_sc = "sc_base" in sg
            direct = all(re.search(p, sg) for p in (r"\bhalf\b", r"\b32u?\b", r"\bks\b", r"\b8u?\b"))
            seg_ok = has_512 and (via_sc or direct)
        if not seg_ok:
            add("R1_DOWN_SEGBASE_BAD", "down_r8_2half seg_base must include (half*32 + ks*8)*512")
        sc_stmt = re.search(r"sc_base\s*=[^;]+;", down)
        if not sc_stmt or not all(re.search(p, sc_stmt.group(0)) for p in (r"\bhalf\b", r"\b32u?\b", r"\bks\b", r"\b8u?\b")):
            add("R1_DOWN_SCBASE_BAD", "down_r8_2half sc_base must include half*32 + ks*8")
        if hb is not None:
            if not all(re.search(rf"\bacc{i}\s*=\s*0u?\b", hb) for i in range(8)) or not re.search(r"\bwsum\s*=\s*0u?\b", hb):
                add("R1_DOWN_ACC_RESET_MISSING", "down_r8_2half must reset acc0..acc7 and wsum inside half loop")
            barrier_ok = re.search(
                r"if\s*\(\s*half\s*(?:>\s*0|>=\s*1|==\s*0|==\s*1)\s*\)\s*(?:\{\s*)?__syncthreads\s*\(\s*\)",
                hb,
            ) is not None or re.match(r"\s*__syncthreads\s*\(\s*\)\s*;", hb) is not None
            if not barrier_ok:
                add("R1_DOWN_WAR_BARRIER_MISSING", "down_r8_2half missing cross-half `if (half > 0) __syncthreads();` WAR barrier")
            sx_pos = hb.find("sm.sx")
            base_pos = sx_pos if sx_pos >= 0 else 0
            load_end = hb.find("__syncthreads", base_pos)
            load_part = hb[max(0, base_pos - 250) : load_end if load_end >= 0 else base_pos + 800]
            if "h_rows" not in load_part or re.search(r"[<(]\s*(?:0|1|ri|r|tid)\s*<\s*rows\b", load_part):
                add("R1_DOWN_HROWS_UNUSED", "down_r8_2half load path must guard with h_rows (not rows)")
        else:
            if re.search(r"[<(]\s*(?:0|1|ri|r|tid)\s*<\s*rows\b", down):
                add("R1_DOWN_HROWS_UNUSED", "down_r8_2half load path must guard with h_rows")
        if not re.search(r"partials\s*\[[^;]*r_base\s*\+\s*ri", down):
            add("R1_DOWN_PARTIAL_RBASE_MISSING", "down_r8_2half partials write must index row r_base + ri")
        if re.search(r"__shfl|shfl_", down):
            add("R1_DOWN_SHFL_FORBIDDEN", "down_r8_2half must not use __shfl")
        sz, err = measure_kernel_smem(down, "down_r8_2half")
        if sz is None:
            add("R1_DOWN_SMEM_COMPILE_ERROR", f"down_r8_2half SMEM probe failed: {err}")
        elif sz > 2560:
            add("R1_DOWN_SMEM_EXCEEDED", f"down_r8_2half static SMEM {sz} B > 2560 B")

    # ---- HIP up_r8_2half kernel ----
    up = extract_function(hip, "imma_gr_up_gate_mean_128cta_r8_2half_kernel")
    if up is None:
        add("R1_UP_R8_2HALF_MISSING", "imma_repack.hip missing imma_gr_up_gate_mean_128cta_r8_2half_kernel")
    else:
        if not re.search(r"template\s*<\s*bool\s+IS_U4_UP\s*,\s*bool\s+UPDATE_R\s*>", up):
            add("R1_UP_TEMPLATE_BAD", "up_r8_2half template must be <bool IS_U4_UP, bool UPDATE_R>")
        loop_m = re.search(
            r"#pragma\s+unroll\s+1\s*\n\s*for\s*\(\s*int\s+half\s*=\s*0\s*;\s*half\s*<\s*2\s*;\s*\+\+\s*half\s*\)\s*\{",
            up,
        )
        if not loop_m:
            add("R1_UP_UNROLL_HALF_BAD", "up_r8_2half missing `#pragma unroll 1` directly before `for (int half = 0; half < 2; ++half)`")
        hb = None
        if loop_m:
            lb = loop_m.end() - 1
            rb = match_delim(up, lb, "{", "}")
            if rb >= 0:
                hb = up[lb + 1 : rb]
        if not re.search(r"const\s+int\s+r_base\s*=\s*half\s*\*\s*8\s*;", up):
            add("R1_UP_RBASE_BAD", "up_r8_2half missing `const int r_base = half * 8;`")
        if hb is not None:
            barrier_ok = re.search(
                r"if\s*\(\s*half\s*(?:>\s*0|>=\s*1|==\s*0|==\s*1)\s*\)\s*(?:\{\s*)?__syncthreads\s*\(\s*\)",
                hb,
            ) is not None or re.match(r"\s*__syncthreads\s*\(\s*\)\s*;", hb) is not None
            if not barrier_ok:
                add("R1_UP_WAR_BARRIER_MISSING", "up_r8_2half missing cross-half `if (half > 0) __syncthreads();` WAR barrier")
        off_decl = re.search(r"lo_u32\s*\+[^;]*r_base[^;]*64u", up)
        direct_lo = list(re.finditer(r"\blo_u32\s*\[[^\]]*\]", up))
        bad_direct = [mm.group(0) for mm in direct_lo if not ("r_base" in mm.group(0) and "64u" in mm.group(0))]
        lo_ok = False
        if off_decl:
            vm = re.search(r"const\s+uint32_t\s*\*\s*(\w+)\s*=\s*lo_u32\s*\+", up)
            if vm and not bad_direct:
                var = vm.group(1)
                idx = up.find("buf.s_lo")
                lo_ok = idx >= 0 and var in up[idx:]
        elif direct_lo and not bad_direct:
            lo_ok = True
        if not lo_ok:
            add("R1_UP_LO_RBASE_MISSING", "up_r8_2half lo_u32 reads must include r_base * 64u")
        sc_ok = re.search(r"lo_sc_in\s*\[\s*(?:size_t\s*\(\s*)?r_base(?:\s*\))?\s*\+\s*tid\s*\]", up)
        su_ok = re.search(r"lo_su_in\s*\[\s*(?:size_t\s*\(\s*)?r_base(?:\s*\))?\s*\+\s*tid\s*\]", up)
        if not (sc_ok and su_ok):
            add("R1_UP_SCSU_RBASE_MISSING", "up_r8_2half lo_sc_in/lo_su_in must be indexed by r_base + tid")
        has_first = re.search(r"r_base\s*\+\s*k4\b", up) is not None
        has_second = (
            re.search(r"r_base\s*\+\s*4u?\s*\+\s*k4\b", up) is not None
            or (
                re.search(r"(?:r2|r)\s*=\s*4u?\s*\+\s*k4\b", up) is not None
                and re.search(r"r_base\s*\+\s*r2\b", up) is not None
            )
        )
        has_guard = (
            re.search(r"\br2\s*<\s*(?:rows|h_rows)\b", up) is not None
            or re.search(r"r_base\s*\+\s*4u?\s*\+\s*k4\s*<\s*rows", up) is not None
        ) and re.search(r"k4\s*<\s*h_rows\b", up) is not None
        if not (has_first and has_second and has_guard):
            add("R1_UP_R_IO_RBASE_MISSING", "up_r8_2half UPDATE_R must update rows r_base + k4 and r_base + 4 + k4")
        rg_decl = re.search(r"\brg\s*=\s*r_base\s*\+\s*r\s*;", up)
        out_direct = (
            re.search(r"out_mixed\s*\[\s*size_t\s*\(\s*r_base\s*\+\s*r\s*\)\s*\*\s*2048u", up) is not None
            and re.search(r"gr_xn\s*\[\s*\(\s*size_t\s*\(\s*r_base\s*\+\s*r\s*\)\s*\*\s*4u", up) is not None
        )
        out_via_rg = (
            rg_decl is not None
            and re.search(r"out_mixed\s*\[\s*size_t\s*\(\s*rg\s*\)\s*\*\s*2048u", up) is not None
            and re.search(r"gr_xn\s*\[\s*\(\s*size_t\s*\(\s*rg\s*\)\s*\*\s*4u", up) is not None
        )
        if not (out_direct or out_via_rg):
            add("R1_UP_OUT_RBASE_MISSING", "up_r8_2half out_mixed/gr_xn must index row r_base + r")
        if re.search(r"__shfl|shfl_", up):
            add("R1_UP_SHFL_FORBIDDEN", "up_r8_2half must not use __shfl")
        sz, err = measure_kernel_smem(up, "up_r8_2half")
        if sz is None:
            add("R1_UP_SMEM_COMPILE_ERROR", f"up_r8_2half SMEM probe failed: {err}")
        elif sz > 2560:
            add("R1_UP_SMEM_EXCEEDED", f"up_r8_2half static SMEM {sz} B > 2560 B")

    # ---- HIP host entry ----
    host = extract_function(hip, "imma_gr_r16_single_launch_norm_down_and_up_gate_mean")
    if host is None:
        add("R1_HOST_ENTRY_MISSING", "imma_repack.hip missing imma_gr_r16_single_launch_norm_down_and_up_gate_mean")
    else:
        conds = _collect_if_return_false_conds(host)
        joined = " ".join(conds)
        if not (re.search(r"\brows\s*<\s*9\b", joined) and re.search(r"\brows\s*>\s*16\b", joined)):
            add("R1_HOST_ROWS_GUARD_BAD", "host entry must reject rows < 9 and rows > 16 with return false")
        if not (re.search(r"\bhc\s*!=\s*4\b", joined) and re.search(r"\bn_embd\s*!=\s*2048\b", joined)):
            add("R1_HOST_HC_NEMBD_GUARD_BAD", "host entry must reject hc != 4 or n_embd != 2048")
        if not (
            "share_weights" in joined
            and re.search(r"gr_fast_mode\s*(?:==|!=)\s*1", joined)
            and "gr_fuse_finish" in joined
        ):
            add("R1_HOST_FAST_GATE_MISSING", "host entry must gate on share_weights, gr_fast_mode == 1, and !gr_fuse_finish")
        seg_def = re.search(r"seg_u32_b\s*=[^;]+;", host)
        seg2x_in_def = bool(
            seg_def and re.search(r"\b2u?\s*\*\s*4u?\s*\*\s*8u?\s*\*\s*512u?\b", seg_def.group(0))
        )
        seg2x_in_cond = bool(
            re.search(r"2u?\s*\*\s*seg_u32_b", joined)
            or re.search(r"seg_u32_b\s*\*\s*2u?", joined)
        )
        seg_used_in_budget = re.search(r"part_b\s*\+\s*comb_b[^;]*(?:seg_u32_b|tail_b)[^;]*>", host) is not None
        if not ((seg2x_in_def or seg2x_in_cond) and seg_used_in_budget):
            add("R1_HOST_SCRATCH_SEG2X_MISSING", "host entry scratch check must reserve 2 halves * 64 KiB seg + 2 * seg_meta_b")
        lbuf = re.search(r"lo_buf_b\s*=[^;]+;", host)
        if not lbuf or not (re.search(r"4096u?", lbuf.group(0)) and re.search(r"128u?|64u?\s*\+\s*64u?", lbuf.group(0))):
            add("R1_HOST_LO_OFFSET_BAD", "host entry lo_buf_b must reserve >= 4224 B (4096 + 64 + 64)")
        sc_ptr = re.search(r"lo_sc_buf\s*=[^;]+;", host)
        su_ptr = re.search(r"lo_su_buf\s*=[^;]+;", host)
        if not sc_ptr or not re.search(r"4096u?", sc_ptr.group(0)):
            add("R1_HOST_LO_OFFSET_BAD", "host entry lo_sc_buf must start at byte offset 4096u")
        if not su_ptr or not (re.search(r"4096u?", su_ptr.group(0)) and re.search(r"64u?|32u?\s*\*\s*sizeof\s*\(\s*float\s*\)", su_ptr.group(0))):
            add("R1_HOST_LO_OFFSET_BAD", "host entry lo_su_buf must start at byte offset 4096u + 64u")
        if not re.search(r"(?:dim3|prep_grid)\s*\(\s*4u?\s*,\s*unsigned\s*\(\s*rows\s*\)\s*\)", host):
            add("R1_HOST_PREP_GRID_BAD", "host entry prep_r16 grid must be dim3(4u, unsigned(rows))")
        if not re.search(r"\(\s*n_act\s*\+\s*15\s*\)\s*/\s*16", host) or not re.search(r"dim3[^;]*4u?", host):
            add("R1_HOST_DOWN_GRID_BAD", "host entry down grid must be ((n_act + 15) / 16, 4u, 1u)")
        order_names = [
            "imma_gr_prep_norm_quant_r16_kernel",
            "imma_gr_down_prequant_r8_2half_kernel",
            "imma_gr_finish_lo_quant_kernel",
            "imma_gr_up_gate_mean_128cta_r8_2half_kernel",
        ]
        launch_groups: List[List[int]] = []
        for nm in order_names:
            launch_groups.append([mm.start() for mm in re.finditer(rf"\b{nm}\s*(?:<[^>]*>)?\s*<<<", host)])
        all_launch_pos = [m.start() for m in re.finditer(r"<<<", host)]
        if any(len(g) == 0 for g in launch_groups) or len(all_launch_pos) < 4:
            add("R1_HOST_LAUNCH_COUNT_BAD", "host entry must launch prep_r16, down_r8_2half, finish_lo_quant and up_128cta_r8_2half on every path")
        elif not (
            max(launch_groups[0]) < min(launch_groups[1])
            and max(launch_groups[1]) < min(launch_groups[2])
            and max(launch_groups[2]) < min(launch_groups[3])
        ):
            add("R1_HOST_LAUNCH_ORDER_BAD", "host entry kernel launch order must be prep_r16 -> down_r8_2half -> finish_lo_quant -> up_128cta_r8_2half")
        if not re.search(r"imma_gr_up_gate_mean_128cta_r8_2half_kernel\s*(?:<[^>]*>)?\s*<<<\s*128u?\s*,", host):
            add("R1_HOST_UP_GRID_BAD", "host entry up_128cta_r8_2half grid must be 128u")

    # ---- SEAMS wiring ----
    env_fn = extract_function(seams, "musa_gr_r16_single_launch_enabled")
    if env_fn is None:
        add("R1_SEAMS_ENV_FN_MISSING", "seams.cpp missing musa_gr_r16_single_launch_enabled")
    else:
        if "HERD_MUSA_GR_R16_SINGLE_LAUNCH" not in env_fn:
            add("R1_SEAMS_ENV_VAR_MISSING", "musa_gr_r16_single_launch_enabled missing HERD_MUSA_GR_R16_SINGLE_LAUNCH")
        if not re.search(r"\b(?:std::)?abort\s*\(\s*\)", env_fn):
            add("R1_SEAMS_ENV_NO_ABORT", "musa_gr_r16_single_launch_enabled must abort fail-closed on invalid env")
        if not (
            re.search(r"v\[0\]\s*==\s*'1'", env_fn)
            and re.search(r"v\[0\]\s*==\s*'0'", env_fn)
            and re.search(r"return\s+true", env_fn)
            and re.search(r"return\s+false", env_fn)
        ):
            add("R1_SEAMS_ENV_BAD", "musa_gr_r16_single_launch_enabled must map unset/''/'1' -> true and '0' -> false")

    gr_fn = extract_function(seams, "q4_gr_try_seg_fused")
    if gr_fn is None:
        add("R1_SEAMS_GR_FN_MISSING", "seams.cpp missing q4_gr_try_seg_fused")
    else:
        u8_gate_m = re.search(
            r"if\s*\([^)]*\bds\b[^)]*\bn\s*>=\s*1[^)]*\bn\s*<=\s*16[^)]*n_embd_[^)]*\)",
            gr_fn,
        )
        if not u8_gate_m:
            u8_gate_m = re.search(r"\bn\s*>=\s*1\s*&&\s*n\s*<=\s*16\b|\bn\s*<=\s*16\s*&&\s*n\s*>=\s*1\b", gr_fn)
        if not u8_gate_m:
            add("R1_SEAMS_U8_GATE_BAD", "q4_gr_try_seg_fused U8 fast branch gate must allow n in 1..16")
            u8_sec = gr_fn
        else:
            u8_sec = gr_fn[u8_gate_m.start() :]
        loop_m = re.search(r"for\s*\(\s*int\s+r0\s*=\s*0\s*;\s*r0\s*<\s*n\s*;\s*r0\s*\+=\s*8\s*\)", u8_sec)
        min_found = re.search(r"(?:std::)?min\s*\(\s*8\s*,\s*n\s*-\s*r0\s*\)", u8_sec) is not None
        if not loop_m or not min_found:
            add("R1_SEAMS_FALLBACK_REMOVED", "q4_gr_try_seg_fused must retain 2-chunk fallback loop and min(8, n - r0)")
        call_m = re.search(r"\bimma_gr_r16_single_launch_norm_down_and_up_gate_mean\s*\(", u8_sec)
        if call_m is None:
            add("R1_SEAMS_SINGLE_LAUNCH_ORDER_BAD", "q4_gr_try_seg_fused missing single-launch call")
        else:
            call_pos = u8_gate_m.start() + call_m.start() if u8_gate_m else call_m.start()
            if loop_m is not None and call_pos > (u8_gate_m.start() + loop_m.start() if u8_gate_m else loop_m.start()):
                add("R1_SEAMS_SINGLE_LAUNCH_ORDER_BAD", "single-launch call must appear before 2-chunk fallback loop")
            window = gr_fn[max(0, call_pos - 900) : call_pos]
            guard_ok = (
                re.search(r"\bn\s*>=\s*9\b", window) is not None
                and "musa_gr_r16_single_launch_enabled()" in window
                and re.search(r"!\s*gr_singlepass_on\b", window) is not None
                and re.search(r"!\s*gr_64cta_fuse_on\b", window) is not None
            )
            if not guard_ok:
                add("R1_SEAMS_SINGLE_LAUNCH_GUARD_BAD",
                    "single-launch call must be gated by n >= 9 && !gr_singlepass_on && !gr_64cta_fuse_on && musa_gr_r16_single_launch_enabled()")
            if u8_gate_m:
                abs_call = gr_fn.find("imma_gr_r16_single_launch_norm_down_and_up_gate_mean", call_pos)
            else:
                abs_call = call_m.start()
            lp = gr_fn.find("(", abs_call)
            rp = match_delim(gr_fn, lp, "(", ")")
            args = gr_fn[lp + 1 : rp] if rp > lp else ""
            args_ok = (
                re.search(r"\br_io\b", args) is not None
                and "e->gr_xn_" in args
                and "e->gr_lo_" in args
                and re.search(r"\bout_mixed\b", args) is not None
                and re.search(r"(?:^|,)\s*n\s*(?:,|$)", args) is not None
                and not re.search(r"\br_io_c\b|\bout_mixed_c\b|\bgr_xn_c\b|\brn\b", args)
            )
            if not args_ok:
                add("R1_SEAMS_SINGLE_LAUNCH_ARGS_BAD",
                    "single-launch call must pass full-range r_io/gr_xn_/gr_lo_/out_mixed/n (not chunked r_*_c/rn)")

    return errs


# ---------------------------------------------------------------------------
# R2 fail-closed env CCT on live source
# ---------------------------------------------------------------------------

def run_env_cct() -> Tuple[bool, str]:
    seams = strip_comments(SEAMS.read_text())
    fn = extract_function(seams, "musa_gr_r16_single_launch_enabled")
    if fn is None:
        return False, "live seams.cpp missing musa_gr_r16_single_launch_enabled (RED: not implemented yet)"
    code = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstdint>\n"
        + fn
        + "\nint main() { std::printf(\"%d\\n\", musa_gr_r16_single_launch_enabled() ? 1 : 0); return 0; }\n"
    )
    exe, err = compile_cached_cpp(code, "x22c_env", ["-O0"])
    if exe is None:
        return False, f"env CCT compile failed: {err}"
    import os
    valid = [(None, "1"), ("", "1"), ("1", "1"), ("0", "0")]
    for val, want in valid:
        env = os.environ.copy()
        env.pop("HERD_MUSA_GR_R16_SINGLE_LAUNCH", None)
        if val is not None:
            env["HERD_MUSA_GR_R16_SINGLE_LAUNCH"] = val
        r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=10)
        if r.returncode != 0:
            return False, f"valid env {val!r} aborted rc={r.returncode} stderr={r.stderr[:300]!r}"
        if r.stdout.strip() != want:
            return False, f"env {val!r}: expected {want}, got {r.stdout.strip()!r}"
    for val in ("2", "-1", "true", "01", "1 ", "abc"):
        env = os.environ.copy()
        env["HERD_MUSA_GR_R16_SINGLE_LAUNCH"] = val
        r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            return False, f"illegal env {val!r} did not fail-closed (rc=0)"
        if not (r.stderr or "").strip():
            return False, f"illegal env {val!r} produced empty stderr diagnostic"
    return True, "10/10 env points passed"


# ---------------------------------------------------------------------------
# R3 C++20 UBSan end-to-end 0-ULP oracle
# ---------------------------------------------------------------------------

ORACLE_CPP = r'''
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr int kHC = 4;
static constexpr int kNEmbd = 2048;
static constexpr int kNUsed = 4;
static constexpr int kMaxRows = 16;
static constexpr int kWordPerRow = 512;      // 2048 U8 bytes per (row, ks)
static constexpr int kChunkSlots = 32;       // 4 ks * 8 rows
static constexpr int kLoWordsPerRow = 64;    // 64 uint32 = 256 B per row
static constexpr int kScOffGood = 4096;      // 16 rows * 64 words * 4 B
static constexpr int kScOffBug = 2048;
static constexpr int kLoBufBytes = 4096 + 128;

static inline float sigmoidf_sim(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline uint32_t det_u32(uint32_t seed, int idx) {
    uint32_t h = seed * 2654435761u + uint32_t(idx) * 2246822519u;
    h ^= h >> 13;
    h *= 1274126177u;
    h ^= h >> 16;
    return h;
}

static inline float det_f(uint32_t seed, int idx) {
    return (float(int32_t(det_u32(seed, idx) & 0xFFFFu)) / 32768.0f) - 1.0f;
}

static inline uint32_t down_w_code(int ks, int m, int j, bool is_u4) {
    if (is_u4) return uint32_t((ks * 3 + m * 5 + j * 7 + 1) & 0x0F);
    return uint32_t((ks * 11 + m * 13 + j * 3 + 1) & 0xFF);
}

static inline uint32_t up_w_code(int c, int d, int j, bool is_u4) {
    if (is_u4) return uint32_t((c * 7 + d * 3 + j * 5 + 2) & 0x0F);
    return uint32_t((c * 17 + d * 19 + j * 7 + 3) & 0xFF);
}

struct Problem {
    int rows = 0;
    int hc_lr = 128;
    int n_pad = 128;
    int n_act = 128;
    bool is_u4 = false;
    bool fused_inj = false;
    int mode = 0; // 0 = DO_MOE, 1 = WRITE_PREV, 2 = READ_ONLY
    bool inplace = false;
    float eps = 1e-5f;
    float down_out_scale = 1e-5f;
    float up_out_scale = 1.0f;
    std::vector<float> r_io_init;
    std::vector<float> block_out;
    std::vector<float> prev_inj;
    std::vector<float> w_norm;
    std::vector<float> fo;
    std::vector<float> sg;
    std::vector<float> d_exp;
    std::vector<float> w_moe;
    std::vector<float> moe_inj;
    std::vector<float> wd_scales;
    std::vector<float> wu_scales;
    std::vector<uint32_t> wu_sums;
};

static Problem make_problem(int rows, int hc_lr, bool is_u4, bool fused_inj, int mode, bool inplace) {
    Problem p;
    p.rows = rows;
    p.hc_lr = hc_lr;
    p.is_u4 = is_u4;
    p.fused_inj = fused_inj;
    p.mode = mode;
    p.inplace = inplace;
    p.n_act = hc_lr + (fused_inj ? 4 : 0);
    p.n_pad = ((p.n_act + 63) / 64) * 64;
    p.r_io_init.resize(size_t(rows) * kHC * kNEmbd);
    p.block_out.resize(size_t(rows) * kNEmbd);
    p.prev_inj.resize(size_t(rows) * kHC);
    p.w_norm.resize(size_t(kHC) * kNEmbd);
    p.fo.resize(size_t(rows) * kNEmbd);
    p.sg.resize(size_t(rows));
    p.d_exp.resize(size_t(rows) * kNUsed * kNEmbd);
    p.w_moe.resize(size_t(rows) * kNUsed);
    p.moe_inj.resize(size_t(rows) * kHC);
    p.wd_scales.resize(size_t(p.n_pad));
    p.wu_scales.resize(size_t(kHC) * kNEmbd);
    p.wu_sums.resize(size_t(kHC) * kNEmbd);
    for (size_t i = 0; i < p.r_io_init.size(); ++i) p.r_io_init[i] = det_f(1, int(i));
    for (size_t i = 0; i < p.block_out.size(); ++i) p.block_out[i] = det_f(2, int(i));
    for (size_t i = 0; i < p.prev_inj.size(); ++i) p.prev_inj[i] = det_f(3, int(i)) * 0.5f;
    for (size_t i = 0; i < p.w_norm.size(); ++i) p.w_norm[i] = 0.5f + 0.5f * std::fabs(det_f(4, int(i)));
    for (size_t i = 0; i < p.fo.size(); ++i) p.fo[i] = det_f(5, int(i)) * 0.5f;
    for (size_t i = 0; i < p.sg.size(); ++i) p.sg[i] = det_f(6, int(i)) * 0.5f;
    for (size_t i = 0; i < p.d_exp.size(); ++i) p.d_exp[i] = det_f(7, int(i)) * 0.5f;
    for (size_t i = 0; i < p.w_moe.size(); ++i) p.w_moe[i] = det_f(8, int(i)) * 0.2f;
    for (size_t i = 0; i < p.moe_inj.size(); ++i) p.moe_inj[i] = det_f(9, int(i)) * 0.5f;
    for (int m = 0; m < p.n_pad; ++m) p.wd_scales[m] = 1.0f + float(m % 3);
    for (int c = 0; c < kHC; ++c) {
        for (int d = 0; d < kNEmbd; ++d) {
            const int mr = c * kNEmbd + d;
            p.wu_scales[mr] = (1.0f + float(d % 5)) * 1e-4f;
            p.wu_sums[mr] = uint32_t((c * 31 + d * 7) & 0xFF);
        }
    }
    return p;
}

struct Outputs {
    std::vector<float> r_io;
    std::vector<float> gr_xn;
    std::vector<float> gr_lo;
    std::vector<float> out_mixed;
    std::vector<float> out_inj;
};

struct Buffers {
    std::vector<float> r_io;
    std::vector<float> gr_xn;
    std::vector<float> gr_lo;
    std::vector<float> out_mixed;
    std::vector<float> out_inj;
    std::vector<float> comb_buf;
    std::vector<uint32_t> seg_u32;
    std::vector<float> seg_sc;
    std::vector<uint32_t> seg_su;
    std::vector<float> partials;
    std::vector<unsigned char> lo_buf;
    bool single = true;
};

static const float* gate_inj_for(const Problem& p) {
    return (p.mode == 0) ? p.moe_inj.data() : p.prev_inj.data();
}

static void prep_one(const Problem& p, Buffers& b, int global_r, int local_r, bool chunked, int bug) {
    for (int ks = 0; ks < kHC; ++ks) {
        std::vector<float> f(kNEmbd);
        float gw = 1.0f;
        if (p.mode == 0) {
            const float sgv = sigmoidf_sim(p.sg[global_r]);
            for (int j = 0; j < kNEmbd; ++j) {
                f[j] = p.fo[size_t(global_r) * kNEmbd + size_t(j)] * sgv;
            }
            for (int k = 0; k < kNUsed; ++k) {
                const float wk = p.w_moe[size_t(global_r) * kNUsed + size_t(k)];
                const size_t doff = (size_t(global_r) * kNUsed + size_t(k)) * kNEmbd;
                for (int j = 0; j < kNEmbd; ++j) {
                    f[j] = std::fmaf(wk, p.d_exp[doff + size_t(j)], f[j]);
                }
            }
            if (ks == 0) {
                for (int j = 0; j < kNEmbd; ++j) {
                    b.comb_buf[size_t(global_r) * kNEmbd + size_t(j)] = f[j];
                }
            }
            gw = 2.0f * sigmoidf_sim(p.moe_inj[size_t(global_r) * kHC + size_t(ks)] * 0.25f);
            for (int j = 0; j < kNEmbd; ++j) {
                const size_t idx = (size_t(global_r) * kHC + size_t(ks)) * kNEmbd + size_t(j);
                f[j] = std::fmaf(f[j], gw, p.r_io_init[idx]);
                if (p.inplace) b.r_io[idx] = f[j];
            }
        } else if (p.mode == 1) {
            gw = 2.0f * sigmoidf_sim(p.prev_inj[size_t(global_r) * kHC + size_t(ks)] * 0.25f);
            for (int j = 0; j < kNEmbd; ++j) {
                const size_t idx = (size_t(global_r) * kHC + size_t(ks)) * kNEmbd + size_t(j);
                const float rv = std::fmaf(p.block_out[size_t(global_r) * kNEmbd + size_t(j)], gw, p.r_io_init[idx]);
                f[j] = rv;
                if (p.inplace) b.r_io[idx] = rv;
            }
        } else {
            const size_t base = (size_t(global_r) * kHC + size_t(ks)) * kNEmbd;
            for (int j = 0; j < kNEmbd; ++j) f[j] = p.r_io_init[base + size_t(j)];
        }

        double ss = 0.0;
        for (int j = 0; j < kNEmbd; ++j) ss += double(f[j]) * double(f[j]);
        const float inv = float(1.0 / std::sqrt(ss / double(kNEmbd) + double(p.eps)));
        std::vector<float> xn(kNEmbd);
        float amax = 0.0f;
        for (int j = 0; j < kNEmbd; ++j) {
            const size_t idx = (size_t(global_r) * kHC + size_t(ks)) * kNEmbd + size_t(j);
            const float v = (f[j] * inv) * p.w_norm[size_t(ks) * kNEmbd + size_t(j)];
            xn[size_t(j)] = v;
            b.gr_xn[idx] = v;
            amax = std::max(amax, std::fabs(v));
        }
        const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t su = 0u;
        for (int w = 0; w < kWordPerRow; ++w) {
            uint32_t pack = 0u;
            for (int bb = 0; bb < 4; ++bb) {
                const int j = w * 4 + bb;
                uint32_t u = 128u;
                if (amax > 0.0f) {
                    int q = int(std::lrint(xn[size_t(j)] * qinv));
                    q = std::max(-127, std::min(127, q));
                    u = uint32_t(q + 128);
                }
                pack |= (u & 0xFFu) << (8 * bb);
                su += u;
            }
            if (chunked) {
                const size_t slot = size_t(ks) * 8u + size_t(local_r);
                b.seg_u32[slot * kWordPerRow + size_t(w)] = pack;
            } else {
                size_t slot;
                if (bug == 5) {
                    slot = size_t(ks) * 8u + size_t(local_r);
                } else {
                    slot = size_t(global_r >> 3) * 32u + size_t(ks) * 8u + size_t(global_r & 7);
                }
                b.seg_u32[slot * kWordPerRow + size_t(w)] = pack;
            }
        }
        if (chunked) {
            const size_t slot = size_t(ks) * 8u + size_t(local_r);
            b.seg_sc[slot] = sc;
            b.seg_su[slot] = su;
        } else {
            size_t slot;
            if (bug == 5) {
                slot = size_t(ks) * 8u + size_t(local_r);
            } else {
                slot = size_t(global_r >> 3) * 32u + size_t(ks) * 8u + size_t(global_r & 7);
            }
            b.seg_sc[slot] = sc;
            b.seg_su[slot] = su;
        }
    }
}

static void down_row(const Problem& p, Buffers& b, int global_r, int slot_base, int bug) {
    (void)bug;
    for (int ks = 0; ks < kHC; ++ks) {
        const size_t real_slot = size_t(slot_base) + size_t(ks) * 8u;
        const uint32_t xsu_r = b.seg_su[real_slot];
        const float sc = b.seg_sc[real_slot];
        const uint32_t* base = b.seg_u32.data() + real_slot * kWordPerRow;
        for (int m = 0; m < p.n_act; ++m) {
            uint32_t dot_u = 0u;
            uint32_t ws_u = 0u;
            for (int s = 0; s < 8; ++s) {
                const int widx = (m * 97 + s * 53 + ks * 29) & 511;
                const uint32_t xw = base[widx];
                for (int bb = 0; bb < 4; ++bb) {
                    const int j = widx * 4 + bb;
                    const uint32_t xb = (xw >> (8 * bb)) & 0xFFu;
                    const uint32_t wb = down_w_code(ks, m, j, p.is_u4);
                    dot_u += wb * xb;
                    ws_u += wb;
                }
            }
            int64_t raw;
            if (p.is_u4) {
                raw = int64_t(dot_u) - (int64_t(ws_u) << 7) - (int64_t(xsu_r) << 3) + (2048LL << 10);
            } else {
                raw = int64_t(dot_u) - ((int64_t(ws_u) + int64_t(xsu_r)) << 7) + 2048LL * 16384LL;
            }
            const int32_t sd = static_cast<int32_t>(raw);
            b.partials[(size_t(global_r) * 4u + size_t(ks)) * size_t(p.n_pad) + size_t(m)] =
                float(sd) * sc;
        }
    }
}

static void finish_lo_row(const Problem& p, Buffers& b, int global_r, int local_r, bool chunked, int bug) {
    const size_t row_idx = chunked ? size_t(local_r) : size_t(global_r);
    const float* pbase = b.partials.data() + row_idx * 4u * size_t(p.n_pad);
    auto finish_dot = [&](int m) -> float {
        const float sum4 = pbase[0 * size_t(p.n_pad) + size_t(m)]
                         + pbase[1 * size_t(p.n_pad) + size_t(m)]
                         + pbase[2 * size_t(p.n_pad) + size_t(m)]
                         + pbase[3 * size_t(p.n_pad) + size_t(m)];
        return sum4 * (p.wd_scales[size_t(m)] * p.down_out_scale);
    };
    if (p.fused_inj) {
        for (int t = 0; t < 4; ++t) {
            b.out_inj[size_t(global_r) * 4u + size_t(t)] = finish_dot(p.hc_lr + t);
        }
    }
    std::vector<float> y(p.hc_lr);
    float row_amax = 0.0f;
    for (int m = 0; m < p.hc_lr; ++m) {
        const float v = finish_dot(m) * 0.25f;
        const float yy = v * sigmoidf_sim(v);
        y[size_t(m)] = yy;
        b.gr_lo[size_t(global_r) * size_t(p.hc_lr) + size_t(m)] = yy;
        row_amax = std::max(row_amax, std::fabs(yy));
    }
    const int sc_off = (bug == 1) ? kScOffBug : kScOffGood;
    const int su_off = sc_off + 64;
    float* lo_sc = reinterpret_cast<float*>(b.lo_buf.data() + size_t(sc_off));
    uint32_t* lo_su = reinterpret_cast<uint32_t*>(b.lo_buf.data() + size_t(su_off));
    uint32_t* lo_u32 = reinterpret_cast<uint32_t*>(b.lo_buf.data());
    const float lo_sc_val = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * p.up_out_scale;
    const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    lo_sc[row_idx] = lo_sc_val;
    uint32_t su = 0u;
    for (int m = 0; m < 256; ++m) {
        uint32_t u = 0u;
        if (m < p.hc_lr) {
            if (row_amax > 0.0f) {
                int q = int(std::lrint(y[size_t(m)] * lo_inv));
                q = std::max(-127, std::min(127, q));
                u = uint32_t(q + 128);
            } else {
                u = 128u;
            }
        }
        su += u;
        if (m < p.hc_lr && (m & 3) == 0) {
            uint32_t pack = 0u;
            for (int bb = 0; bb < 4; ++bb) {
                const int mm = m + bb;
                uint32_t uu = 0u;
                if (mm < p.hc_lr) {
                    if (row_amax > 0.0f) {
                        int q = int(std::lrint(y[size_t(mm)] * lo_inv));
                        q = std::max(-127, std::min(127, q));
                        uu = uint32_t(q + 128);
                    } else {
                        uu = 128u;
                    }
                }
                pack |= (uu & 0xFFu) << (8 * bb);
            }
            lo_u32[row_idx * kLoWordsPerRow + size_t(m >> 2)] = pack;
        }
    }
    lo_su[row_idx] = su;
}

static void up_row(const Problem& p, Buffers& b, int global_r, int local_r, int lo_row_idx,
                   int rb_write, bool do_update_r, int bug) {
    const uint32_t* lo_u32 = reinterpret_cast<const uint32_t*>(b.lo_buf.data());
    const int sc_off = (bug == 1) ? kScOffBug : kScOffGood;
    const int su_off = sc_off + 64;
    const float* lo_sc = reinterpret_cast<const float*>(b.lo_buf.data() + size_t(sc_off));
    const uint32_t* lo_su = reinterpret_cast<const uint32_t*>(b.lo_buf.data() + size_t(su_off));
    const float* gate_inj = gate_inj_for(p);
    const float* upd_ao = (p.mode == 0) ? b.comb_buf.data() : p.block_out.data();

    if (do_update_r) {
        for (int c = 0; c < kHC; ++c) {
            const int gr = (bug == 4) ? local_r : global_r;
            const float gw = 2.0f * sigmoidf_sim(gate_inj[size_t(gr) * kHC + size_t(c)] * 0.25f);
            for (int d = 0; d < kNEmbd; ++d) {
                const float ao = upd_ao[size_t(gr) * kNEmbd + size_t(d)];
                const size_t r_off = (size_t(gr) * kHC + size_t(c)) * kNEmbd + size_t(d);
                b.r_io[r_off] = std::fmaf(ao, gw, b.r_io[r_off]);
            }
        }
    }
    const int src_row = (bug == 3) ? (lo_row_idx & 7) : lo_row_idx;
    const uint32_t* lo_row = lo_u32 + size_t(src_row) * kLoWordsPerRow;
    const float lo_sc_val = lo_sc[size_t(src_row)];
    const uint32_t lo_su_val = lo_su[size_t(src_row)];
    const float* xn_row = b.gr_xn.data() + size_t(global_r) * kHC * kNEmbd;
    const int words_used = p.hc_lr / 4; // 32 for 128, 64 for 256
    for (int d = 0; d < kNEmbd; ++d) {
        float m4[4];
        for (int c = 0; c < kHC; ++c) {
            uint32_t dot_up = 0u;
            uint32_t ws_up = 0u;
            for (int s = 0; s < 8; ++s) {
                const int widx = (d * 7 + s * 11 + c * 3) & (words_used - 1);
                const uint32_t xw = lo_row[widx];
                for (int bb = 0; bb < 4; ++bb) {
                    const int j = widx * 4 + bb;
                    const uint32_t xb = (xw >> (8 * bb)) & 0xFFu;
                    const uint32_t wb = up_w_code(c, d, j, p.is_u4);
                    dot_up += wb * xb;
                    ws_up += wb;
                }
            }
            const int mr = c * kNEmbd + d;
            const int64_t ws_tot = int64_t(ws_up) + int64_t(p.wu_sums[size_t(mr)] & 0xFFu);
            int64_t raw_up;
            if (p.is_u4) {
                raw_up = int64_t(dot_up) - (ws_tot << 7) - (int64_t(lo_su_val) << 3) + (int64_t(p.hc_lr) << 10);
            } else {
                raw_up = int64_t(dot_up) - ((ws_tot + int64_t(lo_su_val)) << 7) + int64_t(p.hc_lr) * 16384LL;
            }
            const int32_t sd_up = static_cast<int32_t>(raw_up);
            const float gate = float(sd_up) * (p.wu_scales[size_t(mr)] * lo_sc_val);
            const float sig = sigmoidf_sim(gate);
            if ((c & 1) == 0) {
                const float xv = xn_row[size_t(c) * kNEmbd + size_t(d)];
                m4[c] = std::fmaf(xv, sig, 0.0f);
            } else {
                m4[c] = sig;
            }
        }
        const float xv1 = xn_row[1u * kNEmbd + size_t(d)];
        const float xv3 = xn_row[3u * kNEmbd + size_t(d)];
        const float mh01 = std::fmaf(xv1, m4[1], m4[0]);
        const float mh23 = std::fmaf(xv3, m4[3], m4[2]);
        b.out_mixed[size_t(global_r) * kNEmbd + size_t(d)] = (mh01 + mh23) * 0.25f;
    }
}

static void init_buffers(const Problem& p, Buffers& b) {
    b.r_io = p.r_io_init;
    b.gr_xn.assign(size_t(p.rows) * kHC * kNEmbd, -999.0f);
    b.gr_lo.assign(size_t(p.rows) * size_t(p.hc_lr), -999.0f);
    b.out_mixed.assign(size_t(p.rows) * kNEmbd, -999.0f);
    b.out_inj.assign(size_t(p.rows) * kHC, -999.0f);
    b.comb_buf.assign(size_t(p.rows) * kNEmbd, 0.0f);
    b.seg_u32.assign(64u * kWordPerRow, 0u);
    b.seg_sc.assign(64u, 0.0f);
    b.seg_su.assign(64u, 0u);
    b.partials.assign(size_t(p.rows) * 4u * size_t(p.n_pad), 0.0f);
    b.lo_buf.assign(kLoBufBytes, 0xA5);
}

static bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

static bool diff_bits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return true;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0;
}

static bool run_single(const Problem& p, int bug, Buffers& out) {
    Buffers b;
    b.single = true;
    init_buffers(p, b);
    for (int r = 0; r < p.rows; ++r) {
        prep_one(p, b, r, r, false, bug);
    }
    for (int half = 0; half < 2; ++half) {
        const int r_base = half * 8;
        const int h_rows = std::min(8, p.rows - r_base);
        if (h_rows <= 0) continue;
        for (int ri = 0; ri < h_rows; ++ri) {
            const int gr = r_base + ri;
            const int slot_base = (bug == 2) ? ri : (half * 32 + ri);
            down_row(p, b, gr, slot_base, bug);
        }
    }
    for (int r = 0; r < p.rows; ++r) {
        finish_lo_row(p, b, r, r, false, bug);
    }
    const bool do_update_r = (p.mode != 2) && !p.inplace;
    for (int half = 0; half < 2; ++half) {
        const int r_base = half * 8;
        const int h_rows = std::min(8, p.rows - r_base);
        if (h_rows <= 0) continue;
        for (int ri = 0; ri < h_rows; ++ri) {
            const int gr = r_base + ri;
            const int lo_idx = (bug == 3) ? ri : gr;
            up_row(p, b, gr, ri, lo_idx, r_base, do_update_r, bug);
        }
    }
    out = std::move(b);
    return true;
}

static bool run_chunked(const Problem& p, Buffers& out) {
    Buffers b;
    b.single = false;
    init_buffers(p, b);
    for (int chunk = 0; chunk < 2; ++chunk) {
        const int r0 = chunk * 8;
        const int rn = std::min(8, p.rows - r0);
        if (rn <= 0) continue;
        b.seg_u32.assign(32u * kWordPerRow, 0u);
        b.seg_sc.assign(32u, 0.0f);
        b.seg_su.assign(32u, 0u);
        b.partials.assign(size_t(rn) * 4u * size_t(p.n_pad), 0.0f);
        b.comb_buf.assign(size_t(rn) * kNEmbd, 0.0f);
        b.lo_buf.assign(kLoBufBytes, 0xA5);
        for (int lr = 0; lr < rn; ++lr) {
            prep_one(p, b, r0 + lr, lr, true, 0);
        }
        for (int lr = 0; lr < rn; ++lr) {
            down_row(p, b, lr, lr, 0);
        }
        for (int lr = 0; lr < rn; ++lr) {
            finish_lo_row(p, b, r0 + lr, lr, true, 0);
        }
        const bool do_update_r = (p.mode != 2) && !p.inplace;
        for (int lr = 0; lr < rn; ++lr) {
            up_row(p, b, r0 + lr, lr, lr, 0, do_update_r, 0);
        }
    }
    out = std::move(b);
    return true;
}

static bool check_case(int rows, int hc_lr, bool is_u4, bool fused_inj, int mode, bool inplace, int bug) {
    Problem p = make_problem(rows, hc_lr, is_u4, fused_inj, mode, inplace);
    Buffers ref, got;
    run_chunked(p, ref);
    if (bug == 0) {
        run_single(p, 0, got);
        return same_bits(ref.r_io, got.r_io) && same_bits(ref.gr_xn, got.gr_xn)
            && same_bits(ref.gr_lo, got.gr_lo) && same_bits(ref.out_mixed, got.out_mixed)
            && same_bits(ref.out_inj, got.out_inj);
    }
    run_single(p, bug, got);
    return diff_bits(ref.r_io, got.r_io) || diff_bits(ref.gr_xn, got.gr_xn)
        || diff_bits(ref.gr_lo, got.gr_lo) || diff_bits(ref.out_mixed, got.out_mixed)
        || diff_bits(ref.out_inj, got.out_inj);
}

int main() {
    const int rows_list[] = {9, 10, 12, 15, 16};
    int cases = 0;
    int negative_cases = 0;
    for (int rows : rows_list) {
        for (int is_u4 = 0; is_u4 < 2; ++is_u4) {
            for (int mode = 0; mode < 3; ++mode) {
                for (int inplace = 0; inplace < 2; ++inplace) {
                    for (int fused_inj = 0; fused_inj < 2; ++fused_inj) {
                        const int hc_lr = 128;
                        if (!check_case(rows, hc_lr, is_u4 != 0, fused_inj != 0, mode, inplace != 0, 0)) {
                            std::printf("FAIL_0ULP rows=%d hc_lr=%d u4=%d mode=%d inplace=%d fused=%d\n",
                                        rows, hc_lr, is_u4, mode, inplace, fused_inj);
                            return 1;
                        }
                        ++cases;
                        for (int bug = 1; bug <= 5; ++bug) {
                            if (bug == 4 && (mode == 2 || inplace != 0)) continue; // UPDATE_R inactive
                            if (!check_case(rows, hc_lr, is_u4 != 0, fused_inj != 0, mode, inplace != 0, bug)) {
                                std::printf("FAIL_BUG_NOT_CAUGHT bug=%d rows=%d hc_lr=%d u4=%d mode=%d inplace=%d fused=%d\n",
                                            bug, rows, hc_lr, is_u4, mode, inplace, fused_inj);
                                return 1;
                            }
                            ++negative_cases;
                        }
                    }
                }
            }
        }
    }
    // Extra hc_lr=256 verification row on the largest batch.
    if (!check_case(16, 256, false, true, 0, false, 0)) {
        std::printf("FAIL_0ULP hc_lr=256\n");
        return 1;
    }
    ++cases;
    std::printf("X22C_ORACLE_OK cases=%d negative_bugs=%d\n", cases, negative_cases);
    return 0;
}
'''


# ---------------------------------------------------------------------------
# Canonical clean fixtures for R4 meta-QA + single-fault mutants
# ---------------------------------------------------------------------------

CLEAN_HPP = r'''
bool imma_gr_fused_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                              float* r_io, const float* block_out, const float* prev_inj,
                                              const float* w_norm, float* gr_xn, float* gr_lo,
                                              float* out_inj, float* out_mixed,
                                              int hc_lr, int n_embd, int hc, int rows, float eps,
                                              bool write_prev, bool fused_inj,
                                              const ImmaGrFusedMoeCombine* moe_combine,
                                              void* work_scratch, size_t work_bytes, void* stream);

bool imma_gr_r16_single_launch_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                                          float* r_io, const float* block_out, const float* prev_inj,
                                                          const float* w_norm, float* gr_xn, float* gr_lo,
                                                          float* out_inj, float* out_mixed,
                                                          int hc_lr, int n_embd, int hc, int rows, float eps,
                                                          bool write_prev, bool fused_inj,
                                                          const ImmaGrFusedMoeCombine* moe_combine,
                                                          void* work_scratch, size_t work_bytes, void* stream);
'''

CLEAN_HIP = r'''
template <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_prep_norm_quant_kernel(float* __restrict__ r_io,
                               const float* __restrict__ block_out,
                               const float* __restrict__ fo,
                               const float* __restrict__ sg,
                               const float* __restrict__ d_exp,
                               const float* __restrict__ w_moe,
                               const float* __restrict__ prev_inj,
                               const float* __restrict__ w_norm,
                               const uint16_t* __restrict__ w_smooth,
                               float* __restrict__ gr_xn,
                               float* __restrict__ comb_out,
                               uint32_t* __restrict__ seg_u32,
                               float* __restrict__ seg_sc,
                               uint32_t* __restrict__ seg_su,
                               int n_used, float eps) {
    const int ks = int(blockIdx.x);
    const int r_idx = int(blockIdx.y);
    const size_t seg_idx = size_t(ks) * 8u + size_t(r_idx);
    seg_u32[seg_idx * 512u] = 0u;
    seg_sc[seg_idx] = 0.0f;
    seg_su[seg_idx] = 0u;
}

template <int R, bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_prequant_rN_kernel(const uint4* __restrict__ w,
                                const uint32_t* __restrict__ seg_u32,
                                const float* __restrict__ seg_sc,
                                const uint32_t* __restrict__ seg_su,
                                float* __restrict__ partials,
                                int n_in, int n_out_padded, int rows) {
    static_assert(R == 2 || R == 4 || R == 8);
    partials[0] = seg_sc[0];
}

template <int R, bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_rN_kernel(const uint32_t* __restrict__ lo_u32,
                                      const float* __restrict__ lo_sc_in,
                                      const uint32_t* __restrict__ lo_su_in,
                                      const uint4* __restrict__ w_up,
                                      const float* __restrict__ wu_scales,
                                      const uint32_t* __restrict__ wu_sums,
                                      const float* __restrict__ gr_xn,
                                      float* __restrict__ out_mixed,
                                      float* __restrict__ r_io,
                                      const float* __restrict__ prev_ao,
                                      const float* __restrict__ prev_inj,
                                      int hc_lr, int rows) {
    static_assert(R == 2 || R == 4 || R == 8);
    out_mixed[0] = gr_xn[0];
}

template <bool DO_MOE, bool WRITE_PREV, bool WRITE_R_INPLACE = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_prep_norm_quant_r16_kernel(float* __restrict__ r_io,
                                   const float* __restrict__ block_out,
                                   const float* __restrict__ fo,
                                   const float* __restrict__ sg,
                                   const float* __restrict__ d_exp,
                                   const float* __restrict__ w_moe,
                                   const float* __restrict__ prev_inj,
                                   const float* __restrict__ w_norm,
                                   const uint16_t* __restrict__ w_smooth,
                                   float* __restrict__ gr_xn,
                                   float* __restrict__ comb_out,
                                   uint32_t* __restrict__ seg_u32,
                                   float* __restrict__ seg_sc,
                                   uint32_t* __restrict__ seg_su,
                                   int n_used, float eps) {
    const int ks = int(blockIdx.x);
    const int r_idx = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    __shared__ float s_wrms[16];
    const size_t seg_idx = size_t(r_idx >> 3) * 32u + size_t(ks) * 8u + size_t(r_idx & 7);
    uint32_t* dst = seg_u32 + seg_idx * 512u;
    dst[tid] = 0u;
    seg_sc[seg_idx] = 0.0f;
    seg_su[seg_idx] = 0u;
    s_wrms[tid & 15] = 0.0f;
}

template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_prequant_r8_2half_kernel(const uint4* __restrict__ w,
                                      const uint32_t* __restrict__ seg_u32,
                                      const float* __restrict__ seg_sc,
                                      const uint32_t* __restrict__ seg_su,
                                      float* __restrict__ partials,
                                      int n_in, int n_out_padded, int rows) {
    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    __shared__ union {
        uint32_t sx[512];
        unsigned int sr_a[8][64];
    } sm;
    __shared__ unsigned int sr_w[64];
    static_assert(sizeof(sm) + sizeof(sr_w) <= 2560u, "down r8 2half SMEM <= 2560 B");
#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        const int r_base = half * 8;
        const int h_rows = (rows - r_base < 8) ? (rows - r_base) : 8;
        if (half > 0) __syncthreads();
        unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
        unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
        unsigned int wsum = 0u;
        const uint32_t* seg_base = seg_u32 + (size_t(half) * 32u + size_t(ks) * 8u) * 512u;
        const size_t sc_base = size_t(half) * 32u + size_t(ks) * 8u;
        sm.sx[tid] = (0 < h_rows) ? seg_base[tid] : 0x80808080u;
        __syncthreads();
        if (tid < 16) {
            const int ri = tid & 7;
            if (ri < h_rows) {
                partials[(size_t(r_base + ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =
                    float(int32_t(acc0 + acc7 + wsum)) * seg_sc[sc_base + size_t(ri)];
                (void)seg_su[sc_base + size_t(ri)];
            }
        }
        (void)sm.sr_a[0][0];
        (void)sr_w[0];
    }
}

template <bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_up_gate_mean_128cta_r8_2half_kernel(const uint32_t* __restrict__ lo_u32,
                                            const float* __restrict__ lo_sc_in,
                                            const uint32_t* __restrict__ lo_su_in,
                                            const uint4* __restrict__ w_up,
                                            const float* __restrict__ wu_scales,
                                            const uint32_t* __restrict__ wu_sums,
                                            const float* __restrict__ gr_xn,
                                            float* __restrict__ out_mixed,
                                            float* __restrict__ r_io,
                                            const float* __restrict__ prev_ao,
                                            const float* __restrict__ prev_inj,
                                            int hc_lr, int rows) {
    const int b16 = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    __shared__ union {
        uint32_t s_lo[8 * 64];
        float s_mix[8 * 64];
        uint32_t s_red[512];
    } buf;
    __shared__ float s_lo_sc[8];
    __shared__ uint32_t s_lo_su[8];
    static_assert(sizeof(buf) + sizeof(s_lo_sc) + sizeof(s_lo_su) <= 2560u, "up r8 2half SMEM <= 2560 B");
#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        const int r_base = half * 8;
        const int h_rows = (rows - r_base < 8) ? (rows - r_base) : 8;
        if (half > 0) __syncthreads();
        const int r0 = tid >> 6;
        const int r1 = r0 + 4;
        buf.s_lo[tid] = (r0 < h_rows) ? lo_u32[size_t(r_base) * 64u + size_t(tid)] : 0x80808080u;
        buf.s_lo[256 + tid] = (r1 < h_rows) ? lo_u32[size_t(r_base) * 64u + size_t(256 + tid)] : 0x80808080u;
        if (tid < 8) {
            s_lo_sc[tid] = (tid < h_rows) ? lo_sc_in[r_base + tid] : 0.0f;
            s_lo_su[tid] = (tid < h_rows) ? lo_su_in[r_base + tid] : 0u;
        }
        if constexpr (UPDATE_R) {
            const int k4 = tid & 3;
            const int c = tid >> 6;
            if (k4 < h_rows) {
                const int gr = r_base + k4;
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(gr) * 4u + size_t(c)] * 0.25f)));
                for (int d = 0; d < 2048; ++d) {
                    const float ao = prev_ao[size_t(gr) * 2048u + size_t(d)];
                    const size_t r_off = (size_t(gr) * 4u + size_t(c)) * 2048u + size_t(d);
                    r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
                }
            }
            const int r2 = r_base + 4 + k4;
            if (r2 < rows) {
                const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(r2) * 4u + size_t(c)] * 0.25f)));
                for (int d = 0; d < 2048; ++d) {
                    const float ao = prev_ao[size_t(r2) * 2048u + size_t(d)];
                    const size_t r_off = (size_t(r2) * 4u + size_t(c)) * 2048u + size_t(d);
                    r_io[r_off] = fmaf(ao, gw, r_io[r_off]);
                }
            }
        }
        __syncthreads();
        for (int r = 0; r < h_rows; ++r) {
            for (int d = 0; d < 2048; ++d) {
                const float xv1 = gr_xn[(size_t(r_base + r) * 4u + 1u) * 2048u + size_t(d)];
                out_mixed[size_t(r_base + r) * 2048u + size_t(d)] = fmaf(xv1, 0.0f, 0.0f);
            }
        }
        (void)buf.s_lo[tid];
        (void)s_lo_sc[tid & 7];
        (void)s_lo_su[tid & 7];
        (void)wu_scales[b16];
        (void)wu_sums[b16];
        (void)w_up;
        (void)hc_lr;
    }
}

bool imma_gr_fused_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                              float* r_io, const float* block_out, const float* prev_inj,
                                              const float* w_norm, float* gr_xn, float* gr_lo,
                                              float* out_inj, float* out_mixed,
                                              int hc_lr, int n_embd, int hc, int rows, float eps,
                                              bool write_prev, bool fused_inj,
                                              const ImmaGrFusedMoeCombine* moe_combine,
                                              void* work_scratch, size_t work_bytes, void* stream) {
    if (hc != 4 || n_embd != 2048 || rows < 1 || rows > 8) return false;
    return true;
}

bool imma_gr_r16_single_launch_norm_down_and_up_gate_mean(const ImmaGrMatDesc& w_down, const ImmaGrMatDesc& w_up,
                                                          float* r_io, const float* block_out, const float* prev_inj,
                                                          const float* w_norm, float* gr_xn, float* gr_lo,
                                                          float* out_inj, float* out_mixed,
                                                          int hc_lr, int n_embd, int hc, int rows, float eps,
                                                          bool write_prev, bool fused_inj,
                                                          const ImmaGrFusedMoeCombine* moe_combine,
                                                          void* work_scratch, size_t work_bytes, void* stream) {
    if (!w_down.base || !w_up.base || !r_io || !w_norm || !gr_xn || !out_mixed || !work_scratch || !stream) return false;
    if (rows < 9 || rows > 16) return false;
    if (hc != 4 || n_embd != 2048) return false;
    if (w_down.n_in != 8192 || hc_lr < 128 || hc_lr > 256 || (hc_lr & 127) != 0) return false;
    if (w_up.n_in != hc_lr || w_up.n_out != 8192) return false;
    static const bool share_weights = true;
    static const int gr_fast_mode = 1;
    static const bool gr_fuse_finish = false;
    if (!(share_weights && gr_fast_mode == 1 && !gr_fuse_finish)) return false;
    const size_t part_b = imma_align16(size_t(rows) * 4u * size_t(256) * sizeof(float));
    const size_t comb_b = (moe_combine != nullptr) ? imma_align16(size_t(rows) * 2048u * sizeof(float)) : 0u;
    const size_t seg_u32_b = imma_align16(4u * 8u * 512u * sizeof(uint32_t));
    const size_t seg_meta_b = imma_align16(4u * 8u * (sizeof(float) + sizeof(uint32_t)));
    const size_t lo_buf_b = 4096u + 64u + 64u;
    if (part_b + comb_b + (2u * seg_u32_b + 2u * seg_meta_b) > work_bytes) return false;
    if (part_b + comb_b + lo_buf_b > work_bytes) return false;
    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* partials = reinterpret_cast<float*>(sb);
    auto* comb_buf = (moe_combine != nullptr) ? reinterpret_cast<float*>(sb + part_b) : nullptr;
    auto* fast_seg_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
    auto* fast_seg_sc = reinterpret_cast<float*>(sb + part_b + comb_b + 2u * seg_u32_b);
    auto* fast_seg_su = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + 2u * seg_u32_b + 2u * 32u * sizeof(float));
    auto* lo_u32 = reinterpret_cast<uint32_t*>(sb + part_b + comb_b);
    auto* lo_sc_buf = reinterpret_cast<float*>(sb + part_b + comb_b + 4096u);
    auto* lo_su_buf = reinterpret_cast<uint32_t*>(sb + part_b + comb_b + 4096u + 64u);
    auto s = static_cast<cudaStream_t>(stream);
    const dim3 prep_grid(4u, unsigned(rows));
    imma_gr_prep_norm_quant_r16_kernel<true, false, true><<<prep_grid, 256, 0, s>>>(
        r_io, block_out, nullptr, nullptr, nullptr, nullptr, prev_inj, w_norm, nullptr,
        gr_xn, comb_buf, fast_seg_u32, fast_seg_sc, fast_seg_su, 0, eps);
    const int n_act = fused_inj ? (hc_lr + 4) : hc_lr;
    const dim3 dgrid(unsigned((n_act + 15) / 16), 4u, 1u);
    imma_gr_down_prequant_r8_2half_kernel<true><<<dgrid, 256, 0, s>>>(
        reinterpret_cast<const uint4*>(w_down.base), fast_seg_u32, fast_seg_sc, fast_seg_su,
        partials, w_down.n_in, 256, rows);
    imma_gr_finish_lo_quant_kernel<<<unsigned(rows), 256, 0, s>>>(
        partials, nullptr, 1.0f, 256, gr_lo, out_inj, fused_inj,
        lo_u32, lo_sc_buf, lo_su_buf, 1.0f, hc_lr);
    imma_gr_up_gate_mean_128cta_r8_2half_kernel<true, true><<<128u, 256, 0, s>>>(
        lo_u32, lo_sc_buf, lo_su_buf, reinterpret_cast<const uint4*>(w_up.base), nullptr, nullptr,
        gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);
    return true;
}
'''

CLEAN_SEAMS = r'''
static inline bool musa_gr_r16_single_launch_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_R16_SINGLE_LAUNCH");
        if (!v || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "invalid HERD_MUSA_GR_R16_SINGLE_LAUNCH='%s'\n", v);
        std::abort();
    }();
    return enabled;
}

static bool q4_gr_try_seg_fused(Engine* e, int n) {
    if (ds && n >= 1 && n <= 16 && e->n_embd_ == 2048 && e->hc_ == 4) {
        bool ok_u8 = true;
        const bool r16_ok = (n >= 9 && !gr_singlepass_on && !gr_64cta_fuse_on &&
                             musa_gr_r16_single_launch_enabled() &&
                             gm::imma_gr_r16_single_launch_norm_down_and_up_gate_mean(
                                 wd, wu, r_io, block_out, prev_inj, static_cast<const float*>(w.norm.p),
                                 e->gr_xn_, e->gr_lo_, out_inj, out_mixed,
                                 hc_lr, n_embd, hc, n, e->rms_eps_, write_prev, fused_inj,
                                 fuse_pending_combine ? &mc : nullptr, ds, work_bytes, e->st_));
        if (r16_ok) {
            return true;
        }
        for (int r0 = 0; r0 < n; r0 += 8) {
            const int rn = std::min(8, n - r0);
            const bool chunk_ok = gm::imma_gr_fused_norm_down_and_up_gate_mean(
                wd, wu, r_io, block_out, prev_inj, static_cast<const float*>(w.norm.p),
                e->gr_xn_, e->gr_lo_, out_inj, out_mixed,
                hc_lr, n_embd, hc, rn, e->rms_eps_, write_prev, fused_inj,
                nullptr, ds, work_bytes, e->st_);
            if (!chunk_ok) {
                if (r0 > 0) std::abort();
                ok_u8 = false;
                break;
            }
        }
        return ok_u8;
    }
    return false;
}
'''


def build_mutants() -> List[Tuple[str, str, str, str]]:
    """Return (name, target_file, mutated_src, expected_rule_id)."""
    m: List[Tuple[str, str, str, str]] = []
    m.append(("M01_HPP_DECL_MISSING", "hpp",
              replace_once(CLEAN_HPP,
                           "bool imma_gr_r16_single_launch_norm_down_and_up_gate_mean(",
                           "bool imma_gr_r16_removed("),
              "R1_HPP_DECL_MISSING"))
    m.append(("M02_HPP_SIG_ARGC_MISMATCH", "hpp",
              replace_once(CLEAN_HPP,
                           "int hc_lr, int n_embd, int hc, int rows, float eps,\n                                                          bool write_prev, bool fused_inj,",
                           "int hc_lr, int n_embd, int rows, float eps,\n                                                          bool write_prev, bool fused_inj,"),
              "R1_HPP_SIG_MISMATCH"))
    m.append(("M03_LEGACY_KERNEL_REMOVED", "hip",
              replace_once(CLEAN_HIP,
                           "imma_gr_down_prequant_rN_kernel(",
                           "imma_gr_down_prequant_rN_removed("),
              "R1_LEGACY_KERNEL_MISSING"))
    m.append(("M04_PREP_R16_NO_HALF_SEGIDX", "hip",
              replace_once(CLEAN_HIP,
                           "const size_t seg_idx = size_t(r_idx >> 3) * 32u + size_t(ks) * 8u + size_t(r_idx & 7);",
                           "const size_t seg_idx = size_t(ks) * 8u + size_t(r_idx & 7);"),
              "R1_PREP_R16_SEGIDX_BAD"))
    m.append(("M05_DOWN_NO_UNROLL1", "hip",
              replace_once(CLEAN_HIP,
                           "#pragma unroll 1\n    for (int half = 0; half < 2; ++half) {\n        const int r_base = half * 8;\n        const int h_rows = (rows - r_base < 8) ? (rows - r_base) : 8;\n        if (half > 0) __syncthreads();\n        unsigned int acc0",
                           "for (int half = 0; half < 2; ++half) {\n        const int r_base = half * 8;\n        const int h_rows = (rows - r_base < 8) ? (rows - r_base) : 8;\n        if (half > 0) __syncthreads();\n        unsigned int acc0"),
              "R1_DOWN_UNROLL_HALF_BAD"))
    m.append(("M06_DOWN_NO_WAR_BARRIER", "hip",
              replace_once(CLEAN_HIP,
                           "        if (half > 0) __syncthreads();\n        unsigned int acc0",
                           "        unsigned int acc0"),
              "R1_DOWN_WAR_BARRIER_MISSING"))
    m.append(("M07_DOWN_PARTIAL_NO_RBASE", "hip",
              replace_once(CLEAN_HIP,
                           "partials[(size_t(r_base + ri) * 4u + size_t(ks))",
                           "partials[(size_t(ri) * 4u + size_t(ks))"),
              "R1_DOWN_PARTIAL_RBASE_MISSING"))
    m.append(("M08_DOWN_HROWS_UNUSED", "hip",
              replace_once(CLEAN_HIP,
                           "sm.sx[tid] = (0 < h_rows) ? seg_base[tid] : 0x80808080u;",
                           "sm.sx[tid] = (0 < rows) ? seg_base[tid] : 0x80808080u;"),
              "R1_DOWN_HROWS_UNUSED"))
    m.append(("M09_DOWN_NO_SEGBASE_HALF", "hip",
              replace_once(CLEAN_HIP,
                           "const uint32_t* seg_base = seg_u32 + (size_t(half) * 32u + size_t(ks) * 8u) * 512u;",
                           "const uint32_t* seg_base = seg_u32 + (size_t(ks) * 8u) * 512u;"),
              "R1_DOWN_SEGBASE_BAD"))
    m.append(("M10_DOWN_SHFL", "hip",
              replace_once(CLEAN_HIP,
                           "partials[(size_t(r_base + ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =",
                           "partials[(size_t(r_base + ri) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] =\n                    (0u + (void)__shfl_xor_sync(0xffffffffu, acc0, 1)) +"),
              "R1_DOWN_SHFL_FORBIDDEN"))
    m.append(("M11_DOWN_SMEM_BLOAT", "hip",
              replace_once(CLEAN_HIP,
                           "__shared__ unsigned int sr_w[64];",
                           "__shared__ unsigned int sr_w[64];\n    __shared__ float s_extra[128];"),
              "R1_DOWN_SMEM_EXCEEDED"))
    m.append(("M12_HOST_LO_OFFSET_2048", "hip",
              replace_once(CLEAN_HIP,
                           "auto* lo_sc_buf = reinterpret_cast<float*>(sb + part_b + comb_b + 4096u);",
                           "auto* lo_sc_buf = reinterpret_cast<float*>(sb + part_b + comb_b + 2048u);"),
              "R1_HOST_LO_OFFSET_BAD"))
    m.append(("M13_HOST_ROWS_GUARD_LOW", "hip",
              replace_once(CLEAN_HIP,
                           "if (rows < 9 || rows > 16) return false;",
                           "if (rows < 1 || rows > 16) return false;"),
              "R1_HOST_ROWS_GUARD_BAD"))
    m.append(("M14_HOST_FAST_GATE_REMOVED", "hip",
              replace_once(CLEAN_HIP,
                           "if (!(share_weights && gr_fast_mode == 1 && !gr_fuse_finish)) return false;",
                           "if (!(share_weights && gr_fast_mode == 1)) return false;"),
              "R1_HOST_FAST_GATE_MISSING"))
    m.append(("M15_HOST_SCRATCH_SEG1X", "hip",
              replace_once(CLEAN_HIP,
                           "if (part_b + comb_b + (2u * seg_u32_b + 2u * seg_meta_b) > work_bytes) return false;",
                           "if (part_b + comb_b + (seg_u32_b + seg_meta_b) > work_bytes) return false;"),
              "R1_HOST_SCRATCH_SEG2X_MISSING"))
    m.append(("M16_HOST_LAUNCH_ORDER_SWAPPED", "hip",
              replace_once(CLEAN_HIP,
                           "    imma_gr_finish_lo_quant_kernel<<<unsigned(rows), 256, 0, s>>>(\n"
                           "        partials, nullptr, 1.0f, 256, gr_lo, out_inj, fused_inj,\n"
                           "        lo_u32, lo_sc_buf, lo_su_buf, 1.0f, hc_lr);\n"
                           "    imma_gr_up_gate_mean_128cta_r8_2half_kernel<true, true><<<128u, 256, 0, s>>>(\n"
                           "        lo_u32, lo_sc_buf, lo_su_buf, reinterpret_cast<const uint4*>(w_up.base), nullptr, nullptr,\n"
                           "        gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);",
                           "    imma_gr_up_gate_mean_128cta_r8_2half_kernel<true, true><<<128u, 256, 0, s>>>(\n"
                           "        lo_u32, lo_sc_buf, lo_su_buf, reinterpret_cast<const uint4*>(w_up.base), nullptr, nullptr,\n"
                           "        gr_xn, out_mixed, r_io, nullptr, nullptr, hc_lr, rows);\n"
                           "    imma_gr_finish_lo_quant_kernel<<<unsigned(rows), 256, 0, s>>>(\n"
                           "        partials, nullptr, 1.0f, 256, gr_lo, out_inj, fused_inj,\n"
                           "        lo_u32, lo_sc_buf, lo_su_buf, 1.0f, hc_lr);"),
              "R1_HOST_LAUNCH_ORDER_BAD"))
    m.append(("M17_UP_NO_UNROLL1", "hip",
              replace_once(CLEAN_HIP,
                           "#pragma unroll 1\n    for (int half = 0; half < 2; ++half) {\n        const int r_base = half * 8;\n        const int h_rows = (rows - r_base < 8) ? (rows - r_base) : 8;\n        if (half > 0) __syncthreads();\n        const int r0 = tid >> 6;",
                           "for (int half = 0; half < 2; ++half) {\n        const int r_base = half * 8;\n        const int h_rows = (rows - r_base < 8) ? (rows - r_base) : 8;\n        if (half > 0) __syncthreads();\n        const int r0 = tid >> 6;"),
              "R1_UP_UNROLL_HALF_BAD"))
    m.append(("M18_UP_NO_WAR_BARRIER", "hip",
              replace_once(CLEAN_HIP,
                           "        if (half > 0) __syncthreads();\n        const int r0 = tid >> 6;",
                           "        const int r0 = tid >> 6;"),
              "R1_UP_WAR_BARRIER_MISSING"))
    m.append(("M19_UP_LO_NO_RBASE", "hip",
              replace_once(CLEAN_HIP,
                           "buf.s_lo[tid] = (r0 < h_rows) ? lo_u32[size_t(r_base) * 64u + size_t(tid)] : 0x80808080u;",
                           "buf.s_lo[tid] = (r0 < h_rows) ? lo_u32[size_t(tid)] : 0x80808080u;"),
              "R1_UP_LO_RBASE_MISSING"))
    m.append(("M20_UP_OUT_NO_RBASE", "hip",
              replace_once(CLEAN_HIP,
                           "out_mixed[size_t(r_base + r) * 2048u + size_t(d)] = fmaf(xv1, 0.0f, 0.0f);",
                           "out_mixed[size_t(r) * 2048u + size_t(d)] = fmaf(xv1, 0.0f, 0.0f);"),
              "R1_UP_OUT_RBASE_MISSING"))
    m.append(("M21_UP_UPDATE_R_NO_RBASE", "hip",
              replace_once(CLEAN_HIP,
                           "const int gr = r_base + k4;",
                           "const int gr = k4;"),
              "R1_UP_R_IO_RBASE_MISSING"))
    m.append(("M22_UP_SHFL", "hip",
              replace_once(CLEAN_HIP,
                           "out_mixed[size_t(r_base + r) * 2048u + size_t(d)] = fmaf(xv1, 0.0f, 0.0f);",
                           "out_mixed[size_t(r_base + r) * 2048u + size_t(d)] = fmaf(xv1, 0.0f, 0.0f) + (void)__shfl_xor_sync(0xffffffffu, tid, 1);"),
              "R1_UP_SHFL_FORBIDDEN"))
    m.append(("M23_UP_SMEM_BLOAT", "hip",
              replace_once(CLEAN_HIP,
                           "uint32_t s_red[512];",
                           "uint32_t s_red[1024];"),
              "R1_UP_SMEM_EXCEEDED"))
    m.append(("M24_SEAMS_ENV_NO_ABORT", "seams",
              replace_once(CLEAN_SEAMS,
                           "std::abort();",
                           "return false;"),
              "R1_SEAMS_ENV_NO_ABORT"))
    m.append(("M25_SEAMS_ENV_DEFAULT_OFF", "seams",
              replace_once(CLEAN_SEAMS,
                           "(v[0] == '1' && v[1] == '\\0')",
                           "(v[0] == '2' && v[1] == '\\0')"),
              "R1_SEAMS_ENV_BAD"))
    m.append(("M26_SEAMS_NOT_CALLED", "seams",
              replace_once(CLEAN_SEAMS,
                           "                             musa_gr_r16_single_launch_enabled() &&\n"
                           "                             gm::imma_gr_r16_single_launch_norm_down_and_up_gate_mean(",
                           "                             (false) &&\n"
                           "                             gm::imma_gr_r16_single_launch_removed("),
              "R1_SEAMS_SINGLE_LAUNCH_ORDER_BAD"))
    m.append(("M27_SEAMS_N9_GUARD_DROPPED", "seams",
              replace_once(CLEAN_SEAMS,
                           "(n >= 9 && !gr_singlepass_on && !gr_64cta_fuse_on &&",
                           "(n >= 1 && !gr_singlepass_on && !gr_64cta_fuse_on &&"),
              "R1_SEAMS_SINGLE_LAUNCH_GUARD_BAD"))
    m.append(("M28_SEAMS_FALLBACK_REMOVED", "seams",
              replace_once(CLEAN_SEAMS,
                           "for (int r0 = 0; r0 < n; r0 += 8) {",
                           "for (int r0 = 0; r0 < n; r0 += n) {"),
              "R1_SEAMS_FALLBACK_REMOVED"))
    m.append(("M29_SEAMS_ARGS_CHUNKED", "seams",
              replace_once(CLEAN_SEAMS,
                           "wd, wu, r_io, block_out, prev_inj, static_cast<const float*>(w.norm.p),",
                           "wd, wu, r_io_c, block_out, prev_inj, static_cast<const float*>(w.norm.p),"),
              "R1_SEAMS_SINGLE_LAUNCH_ARGS_BAD"))
    return m


class TestWaveX22cGrR16SingleLaunch(unittest.TestCase):
    def test_r1_cross_file_static_contract(self) -> None:
        errs = audit_r1(HPP.read_text(), HIP.read_text(), SEAMS.read_text())
        errs_clean = audit_r1(CLEAN_HPP, CLEAN_HIP, CLEAN_SEAMS)
        self.assertEqual(errs_clean, [], f"clean fixture audit must be empty; got {errs_clean}")
        if errs:
            msg = "\n".join(f"  {rid}: {desc}" for rid, desc in errs)
            self.fail(f"R1 live static audit failed with {len(errs)} rule(s):\n{msg}")

    def test_r2_fail_closed_env_cct(self) -> None:
        ok, msg = run_env_cct()
        self.assertTrue(ok, msg)

    def test_r3_cpp20_ubsan_0ulp_oracle(self) -> None:
        exe, err = compile_cached_cpp(
            ORACLE_CPP,
            "x22c_oracle",
            ["-O2", "-fsanitize=undefined", "-fno-sanitize-recover=undefined"],
        )
        self.assertIsNotNone(exe, f"oracle compile failed: {err}")
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=180)
        self.assertEqual(r.returncode, 0, f"oracle failed rc={r.returncode}\nstdout={r.stdout}\nstderr={r.stderr[:2000]}")
        self.assertIn("X22C_ORACLE_OK", r.stdout)
        self.assertIn("cases=121", r.stdout)

    def test_r4_adversarial_29_single_fault_mutants(self) -> None:
        base_errs = audit_r1(CLEAN_HPP, CLEAN_HIP, CLEAN_SEAMS)
        self.assertEqual(base_errs, [], f"clean base failed: {base_errs}")
        mutants = build_mutants()
        self.assertGreaterEqual(len(mutants), 18)
        for name, target, mutated, expected in mutants:
            if target == "hpp":
                errs = audit_r1(mutated, CLEAN_HIP, CLEAN_SEAMS)
            elif target == "hip":
                errs = audit_r1(CLEAN_HPP, mutated, CLEAN_SEAMS)
            else:
                errs = audit_r1(CLEAN_HPP, CLEAN_HIP, mutated)
            ids = [rid for rid, _ in errs]
            self.assertIn(expected, ids, f"Mutant {name} was NOT killed by {expected}; got {errs}")
            self.assertEqual(set(ids), {expected}, f"Mutant {name} triggered unexpected extra rules: {errs}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
