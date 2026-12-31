#!/usr/bin/env python3
"""
Wave R14-C Adversarial Acceptance & Regression Suite
====================================================
Target (strictly read-only here; exclusive test file):
  - features/grouped-moe/src/imma_gr_u4_asym.hip (`imma_gr_down_u4_asym_rN_kernel`)

Ordered Requirements (N = 5, precedence preserved):
  R1_4MODE_ISOLATION_AND_R8_2PASS_CONSTANTS:
    - 4-mode preprocessing (`HIP_DEVICE`, `HIP_CXX_HOST`, `MUSA_DEVICE`, `MUSA_CXX_HOST`)
      must be strictly balanced with zero `#if/#endif` errors.
    - Under `HIP_DEVICE`, `imma_gr_down_u4_asym_rN_kernel` for `R == 8` MUST evaluate to:
        `kPasses == 2`, `kStride == 256`, `kSxElems == 2048` (8 KiB `sm.sx`),
        `kPassGroups == (2048 / G) / 2`, `kGsumElems == 8 * kPassGroups`,
      preserving `row_base = (R == 8) ? (int(blockIdx.z) * 8) : 0`, coalesced 2-pass
      `load_chunk` with `0x80808080u` OOB fill, and 2-deep weight prefetch guarded against
      final-step OOB load (`p == 0 || step < 3` or equivalent).
    - Under `MUSA_DEVICE`, `R == 8` MUST remain strictly unchanged (`kPasses == 8`,
      `kStride == 64`, `kSxElems == 512`, `kGsumElems == kSegGroups`) — zero MUSA SMEM cliff leak.
    - Sibling HIP specializations `R in {1, 2, 4, 16}` MUST keep exact constexpr invariants.
  R2_CONVERGENT_WAR_AND_BRANCH_B_COMPAT:
    - HIP `R == 8` branch MUST synchronize convergently (`__syncthreads()`) on both sides of
      `load_chunk(1)` when `p == 0`, reduce 4 lanes via Wave32 `__shfl_xor_sync` (inline or
      via `gr_asym_reduce4_f_pair_smem`), and execute a convergent WAR `__syncthreads()`
      between retiring `sm.sx` and writing union-aliased `sm.sr_f`.
    - Epilogue MUST index `partials` and `sc_base` via `row_base + ri` with `g_ri < rows`.
    - Branch B (U8 inject tail) MUST preserve `row_base` row-group filtering for `R == 8` and
      512-word `sm.sx` loading without cross-z-slice corruption.
  R3_LIVE_CPP20_256T_ASAN_UBSAN_0ULP_PARITY:
    - Extracts verbatim `imma_gr_down_u4_asym_rN_kernel` from BOTH `HIP_DEVICE` and `MUSA_DEVICE`
      preprocessed views, compiles with `g++ -std=c++20 -O2 -ffp-contract=off -pthread
      -fsanitize=address,undefined` using real 256-thread barriers, Wave32 shuffle barriers (HIP)
      and real SMEM tree reducers (MUSA), tight zero-slack allocations (ASan catches any 1-elem
      OOB prefetch or row read), 0xA5 SMEM poisoning per CTA, and sentinel-guarded `partials`.
    - Runs compact table-driven Algorithm G CCT witnesses:
      * 16 HIP `<G, 8>` witnesses spanning `G in {64,128} x rows in {1,5,8,9,13,16} x bz in {0,1}
        x sub_g in {u4_first, u4_mid, u4_last=15, tail} x ks in {0..3}`, including extreme corner
        `(sub_g=last, ks=3)` (exact last weight element!), all-OOB degenerate CTA `(rows=8, bz=1)`,
        `tail_rows in {0, 1, 4}`, dynamic `u4_rows=128`, and padded `part_stride`.
      * 4 dual-CTA z-tiling (`R=8 bz=0 + bz=1`) vs `<G, 16>` 0-ULP cross-kernel equivalence tests
        (Branch A + Branch B, `G in {64, 128}`, `rows in {9, 13, 16}`).
      * 5 HIP sibling regression witnesses (`R in {1, 2, 4, 16}`).
      * 4 MUSA 8-pass `<G, 8>` 256T ASan+UBSan 0-ULP regression witnesses (real SMEM reduce!).
  R4_LIVE_GFX1030_ISA_HARD_GATES:
    - Compiles real `imma_gr_u4_asym.hip` with `/opt/rocm/bin/hipcc -O3 -std=c++20
      --offload-arch=gfx1030 -S --cuda-device-only` and checks a table of 6 instantiations:
      `<128,8>`, `<64,8>` (vgpr<=64, spill=0, priv=0, flat=0, 8192<=lds<=9216, bar<=10,
      ds_swizzle_b32>=8, v_dot4_u32_u8>=32) plus zero regression on `<128,16>`, `<64,16>`,
      `<128,4>`, `<64,4>`.
  R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX:
    - Zero false positives on a faithful clean fixture (static + live 256T ASan+UBSan),
      and 14/14 single-fault mutants killed (8 static + 6 compiling live 256T ASan+UBSan,
      including OOB final-step weight prefetch, wrong xp stride, wrong gsum index, dropped
      epilogue row_base, dropped Branch B row_base cross-z corruption, and stale `kGsumElems`
      SMEM out-of-bounds).

Algorithm G Coordinates:
  build_mode(4) x G(2) x R(5) x rows(6) x blockIdx.z(2) x sub_g_branch(4) x ks(4) x tail_rows(3) x u4_rows(2).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
GM_INC = REPO_ROOT / "features" / "grouped-moe" / "include"
UPSTREAM_INC = REPO_ROOT / "third_party" / "upstream" / "engine" / "include"
HIP_COMPAT = UPSTREAM_INC / "strata" / "hip_compat"
SRC_HIP = GM_SRC / "imma_gr_u4_asym.hip"

K_DOWN = "imma_gr_down_u4_asym_rN_kernel"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_4MODE_ISOLATION_AND_R8_2PASS_CONSTANTS",
    "R2_CONVERGENT_WAR_AND_BRANCH_B_COMPAT",
    "R3_LIVE_CPP20_256T_ASAN_UBSAN_0ULP_PARITY",
    "R4_LIVE_GFX1030_ISA_HARD_GATES",
    "R5_ADVERSARIAL_14_MUTANT_KILL_MATRIX",
)

MEANINGFUL_SUBSETS: Tuple[Tuple[str, ...], ...] = (
    ("R1_4MODE_ISOLATION_AND_R8_2PASS_CONSTANTS",),
    (
        "R1_4MODE_ISOLATION_AND_R8_2PASS_CONSTANTS",
        "R2_CONVERGENT_WAR_AND_BRANCH_B_COMPAT",
    ),
    (
        "R1_4MODE_ISOLATION_AND_R8_2PASS_CONSTANTS",
        "R2_CONVERGENT_WAR_AND_BRANCH_B_COMPAT",
        "R3_LIVE_CPP20_256T_ASAN_UBSAN_0ULP_PARITY",
    ),
    (
        "R1_4MODE_ISOLATION_AND_R8_2PASS_CONSTANTS",
        "R2_CONVERGENT_WAR_AND_BRANCH_B_COMPAT",
        "R4_LIVE_GFX1030_ISA_HARD_GATES",
    ),
    ORDERED_REQS,
)

MODES: Dict[str, Dict[str, int]] = {
    "HIP_DEVICE": {
        "STRATA_USE_HIP": 1,
        "__HIPCC__": 1,
        "__HIP_PLATFORM_AMD__": 1,
        "__HIP_DEVICE_COMPILE__": 1,
        "__AMDGCN__": 1,
    },
    "HIP_CXX_HOST": {
        "STRATA_USE_HIP": 1,
        "__HIP_PLATFORM_AMD__": 1,
    },
    "MUSA_DEVICE": {
        "__MUSA_BUILD__": 1,
        "__MUSA_ARCH__": 210,
        "STRATA_ENABLE_MUSA": 1,
    },
    "MUSA_CXX_HOST": {
        "__MUSA_BUILD__": 1,
        "STRATA_ENABLE_MUSA": 1,
    },
}


@dataclass(frozen=True)
class Finding:
    rule: str
    detail: str


# ============================================================================
# C/C++ Preprocessor, Comment Stripper & Balanced Block Parser
# ============================================================================

def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    e = strip_comments(expr).strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in macros else "0"

    e = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, e)

    def repl_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(macros.get(tok, 0))

    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    e = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, e)
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_mode(src: str, macros: Dict[str, int]) -> Tuple[str, List[str]]:
    lines = src.splitlines(keepends=True)
    out: List[str] = []
    errs: List[str] = []
    # Stack entries: [parent_active, branch_taken, cur_active, seen_else]
    stack: List[List[bool]] = []
    i, n = 0, len(lines)
    while i < n:
        ln = lines[i]
        m = re.match(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", ln)
        if m:
            directive = m.group(1)
            rest = m.group(2)
            while rest.rstrip().endswith("\\") and i + 1 < n:
                i += 1
                rest = rest.rstrip()[:-1] + " " + lines[i]
            parent_act = stack[-1][2] if stack else True
            if directive in ("if", "ifdef", "ifndef"):
                if directive == "ifdef":
                    mm = re.match(r"^\s*([A-Za-z_]\w*)", rest)
                    cond = bool(mm and mm.group(1) in macros)
                elif directive == "ifndef":
                    mm = re.match(r"^\s*([A-Za-z_]\w*)", rest)
                    cond = bool(mm and mm.group(1) not in macros)
                else:
                    cond = _eval_pp_expr(rest, macros)
                active = parent_act and cond
                stack.append([parent_act, cond, active, False])
            elif directive == "elif":
                if not stack:
                    errs.append(f"line {i + 1}: stray #elif")
                else:
                    top = stack[-1]
                    if top[3]:
                        errs.append(f"line {i + 1}: #elif after #else")
                    cond = (not top[1]) and _eval_pp_expr(rest, macros)
                    top[1] = top[1] or cond
                    top[2] = top[0] and cond
            elif directive == "else":
                if not stack:
                    errs.append(f"line {i + 1}: stray #else")
                else:
                    top = stack[-1]
                    if top[3]:
                        errs.append(f"line {i + 1}: duplicate #else")
                    top[3] = True
                    top[2] = top[0] and (not top[1])
                    top[1] = True
            elif directive == "endif":
                if not stack:
                    errs.append(f"line {i + 1}: stray #endif")
                else:
                    stack.pop()
            out.append("\n")
            i += 1
            continue
        out.append(ln if (not stack or stack[-1][2]) else "\n")
        i += 1
    if stack:
        errs.append(f"unclosed #if depth={len(stack)}")
    return "".join(out), errs


def find_balanced(s: str, open_idx: int, oc: str = "{", cc: str = "}") -> int:
    depth = 0
    i, n = open_idx, len(s)
    in_str: Optional[str] = None
    while i < n:
        ch = s[i]
        if in_str is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if ch == oc:
            depth += 1
        elif ch == cc:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function(src: str, name: str, include_header: bool = True) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = find_balanced(src, lp, "(", ")")
        if rp < 0:
            continue
        tail = src[rp + 1 : min(len(src), rp + 100)]
        mb = re.match(r"^(?:\s*(?:const|noexcept|__host__|__device__))*\s*\{", tail)
        if not mb:
            continue
        ob = rp + 1 + mb.end() - 1
        cb = find_balanced(src, ob, "{", "}")
        if cb < 0:
            continue
        if not include_header:
            return src[ob : cb + 1]
        line_start = src.rfind("\n", 0, m.start()) + 1
        hdr = line_start
        for _ in range(16):
            prev_end = hdr - 1
            if prev_end <= 0:
                break
            prev_start = src.rfind("\n", 0, prev_end) + 1
            prev_ln = src[prev_start:prev_end].strip()
            if not prev_ln or prev_ln.startswith(("template", "__global__", "__device__", "__host__", "static", "inline")):
                hdr = prev_start
                if prev_ln.startswith("template"):
                    break
            else:
                break
        return src[hdr : cb + 1]
    return None


def extract_if_constexpr_branch(src: str, cond_regex: str) -> Optional[str]:
    m = re.search(rf"\b(?:else\s+)?if\s+constexpr\s*\(\s*{cond_regex}\s*\)\s*\{{", src)
    if not m:
        return None
    ob = src.find("{", m.start())
    cb = find_balanced(src, ob, "{", "}")
    return src[ob : cb + 1] if cb > ob else None


def _eval_cpp_ternary_int(expr: str, env: Dict[str, int]) -> Optional[int]:
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", expr.strip())

    def convert_ternary(t: str) -> str:
        t = t.strip()
        while t.startswith("(") and find_balanced(t, 0, "(", ")") == len(t) - 1:
            t = t[1:-1].strip()
        depth, q_pos = 0, -1
        for idx, ch in enumerate(t):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "?" and depth == 0:
                q_pos = idx
                break
        if q_pos < 0:
            return t
        depth, tern, c_pos = 0, 0, -1
        for idx in range(q_pos + 1, len(t)):
            ch = t[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif depth == 0:
                if ch == "?":
                    tern += 1
                elif ch == ":":
                    if tern == 0:
                        c_pos = idx
                        break
                    tern -= 1
        if c_pos < 0:
            return t
        return f"(({convert_ternary(t[q_pos + 1 : c_pos])}) if ({convert_ternary(t[:q_pos])}) else ({convert_ternary(t[c_pos + 1 :])}))"

    py_expr = convert_ternary(s).replace("&&", " and ").replace("||", " or ").replace("/", "//")
    try:
        return int(eval(py_expr, {"__builtins__": {}}, dict(env)))
    except Exception:
        return None


def eval_down_constexprs(kbody: str, G: int, R: int) -> Optional[Dict[str, int]]:
    env: Dict[str, int] = {"G": G, "R": R}
    for name in ("kSegGroups", "kPasses", "kStride", "kSxElems", "kPassGroups", "kRedSlots", "kGsumElems"):
        m = re.search(rf"\bconstexpr\s+int\s+{name}\s*=\s*([^;]+);", kbody)
        if not m:
            return None
        val = _eval_cpp_ternary_int(m.group(1), env)
        if val is None:
            return None
        env[name] = val
    return env


# ============================================================================
# Static Contract Auditors (R1 & R2)
# ============================================================================

def audit_r1_and_r2(src: str) -> List[Finding]:
    findings: List[Finding] = []
    pp_views: Dict[str, str] = {}
    for mode_name, macros in MODES.items():
        text, errs = preprocess_mode(src, macros)
        if errs:
            findings.append(Finding(f"R1_PP_ERROR_{mode_name}", "; ".join(errs)))
        pp_views[mode_name] = strip_comments(text)

    hdev = pp_views["HIP_DEVICE"]
    mdev = pp_views["MUSA_DEVICE"]

    hk = extract_function(hdev, K_DOWN, include_header=False)
    mk = extract_function(mdev, K_DOWN, include_header=False)
    if not hk:
        return findings + [Finding("R1_HIP_KERNEL_MISSING", f"{K_DOWN} missing under HIP_DEVICE")]
    if not mk:
        return findings + [Finding("R1_MUSA_KERNEL_MISSING", f"{K_DOWN} missing under MUSA_DEVICE")]

    # --- R1.1: Table-driven constexpr evaluation across (mode x G x R) ---
    constexpr_table = [
        # (mode_tag, kbody, G, R, expected=(kPasses, kStride, kSxElems, kPassGroups, kGsumElems), rule_tag)
        ("HIP",  hk, 64,   1, (1, 512,  512, 32,  32), "R1_HIP_OTHER_R_REGRESSION"),
        # Wave R19-B2a1: HIP R in {2,4} upgraded to 1-pass (0 swap barriers, 4+ CTA/CU); MUSA unchanged.
        ("HIP",  hk, 64,   2, (1, 512, 1024, 32,  64), "R1_HIP_OTHER_R_REGRESSION"),
        ("HIP",  hk, 64,   4, (1, 512, 2048, 32, 128), "R1_HIP_OTHER_R_REGRESSION"),
        ("HIP",  hk, 64,   8, (2, 256, 2048, 16, 128), "R1_HIP_R8_CONSTEXPR_MISMATCH"),
        ("HIP",  hk, 64,  16, (2, 256, 4096, 16, 256), "R1_HIP_OTHER_R_REGRESSION"),
        ("HIP",  hk, 128,  1, (1, 512,  512, 16,  16), "R1_HIP_OTHER_R_REGRESSION"),
        ("HIP",  hk, 128,  2, (1, 512, 1024, 16,  32), "R1_HIP_OTHER_R_REGRESSION"),
        ("HIP",  hk, 128,  4, (1, 512, 2048, 16,  64), "R1_HIP_OTHER_R_REGRESSION"),
        ("HIP",  hk, 128,  8, (2, 256, 2048,  8,  64), "R1_HIP_R8_CONSTEXPR_MISMATCH"),
        ("HIP",  hk, 128, 16, (2, 256, 4096,  8, 128), "R1_HIP_OTHER_R_REGRESSION"),
        ("MUSA", mk, 64,   8, (8,  64,  512,  4,  32), "R1_MUSA_SMEM_LEAK"),
        ("MUSA", mk, 128,  8, (8,  64,  512,  2,  16), "R1_MUSA_SMEM_LEAK"),
        ("MUSA", mk, 128, 16, (8,  64, 1024,  2,  32), "R1_MUSA_SMEM_LEAK"),
    ]
    for mode_tag, kbody, G, R, expected, rule_tag in constexpr_table:
        vals = eval_down_constexprs(kbody, G, R)
        if vals is None:
            findings.append(Finding(f"R1_{mode_tag}_CONSTEXPR_PARSE", f"failed to eval constexprs for {mode_tag} G={G} R={R}"))
            continue
        got = (vals["kPasses"], vals["kStride"], vals["kSxElems"], vals["kPassGroups"], vals["kGsumElems"])
        if got != expected:
            findings.append(
                Finding(rule_tag, f"{mode_tag} G={G} R={R}: got={got}, expected={expected}")
            )

    # --- R1.2: row_base blockIdx.z support in HIP_DEVICE ---
    if not re.search(r"\brow_base\s*=\s*\(\s*R\s*==\s*8\s*\)\s*\?\s*\(\s*int\s*\(\s*blockIdx\.z\s*\)\s*\*\s*8\s*\)\s*:\s*0\s*;", hk):
        findings.append(Finding("R1_ROW_BASE_MISSING", "HIP_DEVICE missing `row_base = (R == 8) ? (int(blockIdx.z) * 8) : 0;`"))

    # --- R1.3: load_chunk R==8 coalesced 2-pass (HIP) & unchanged 8-pass (MUSA) ---
    m_lc = re.search(r"\bauto\s+load_chunk\s*=\s*\[&\]\s*\(\s*int\s+p\s*\)\s*\{", hk)
    if not m_lc:
        return findings + [Finding("R1_LOAD_CHUNK_MISSING", "load_chunk lambda not found")]
    lc_ob = hk.find("{", m_lc.start())
    lc_cb = find_balanced(hk, lc_ob, "{", "}")
    lc_r8 = extract_if_constexpr_branch(hk[lc_ob : lc_cb + 1], r"R\s*==\s*8")
    if not lc_r8:
        findings.append(Finding("R1_LOAD_CHUNK_R8_MISSING", "load_chunk missing `if constexpr (R == 8)` branch"))
    else:
        if not re.search(r"p\s*\*\s*256\s*\+\s*tid", lc_r8):
            findings.append(Finding("R1_LOAD_CHUNK_R8_NOT_2PASS", "HIP load_chunk R==8 must use 2-pass `p * 256 + tid` coalesced loads"))
        if "row_base" not in lc_r8:
            findings.append(Finding("R1_LOAD_CHUNK_R8_NO_ROW_BASE", "HIP load_chunk R==8 must offset rows by `row_base`"))
        if "0x80808080u" not in lc_r8:
            findings.append(Finding("R1_LOAD_CHUNK_R8_NO_NEUTRAL", "HIP load_chunk R==8 missing `0x80808080u` OOB neutral fill"))

    m_mlc = re.search(r"\bauto\s+load_chunk\s*=\s*\[&\]\s*\(\s*int\s+p\s*\)\s*\{", mk)
    if m_mlc:
        mob = mk.find("{", m_mlc.start())
        mcb = find_balanced(mk, mob, "{", "}")
        mlc_r8 = extract_if_constexpr_branch(mk[mob : mcb + 1], r"R\s*==\s*8") or ""
        if "p * 256" in mlc_r8:
            findings.append(Finding("R1_MUSA_LOAD_CHUNK_LEAK", "MUSA load_chunk R==8 leaked 2-pass `p * 256`"))

    # --- Isolate Branch A and Branch B in HIP_DEVICE ---
    m_ba = re.search(r"\bif\s*\(\s*sub_g\s*<\s*u4_sub_groups\s*\)\s*\{", hk[lc_cb:])
    if not m_ba:
        return findings + [Finding("R1_BRANCH_A_MISSING", "Branch A `if (sub_g < u4_sub_groups)` missing")]
    ba_ob = hk.find("{", lc_cb + m_ba.start())
    ba_cb = find_balanced(hk, ba_ob, "{", "}")
    ba_body = hk[ba_ob : ba_cb + 1]
    m_bb = re.match(r"\s*else\s*\{", hk[ba_cb + 1 :])
    bb_body = ""
    if m_bb:
        bb_ob = ba_cb + 1 + m_bb.end() - 1
        bb_cb = find_balanced(hk, bb_ob, "{", "}")
        bb_body = hk[bb_ob : bb_cb + 1] if bb_cb > bb_ob else ""

    r8_body = extract_if_constexpr_branch(ba_body, r"R\s*==\s*8")
    if not r8_body:
        return findings + [Finding("R1_R8_BRANCH_MISSING", "Branch A missing `else if constexpr (R == 8)`")]

    # --- R1.4: HIP R==8 2-pass loop + 4-step inner loop + guarded 2-deep weight prefetch ---
    if not re.search(r"for\s*\(\s*int\s+p\s*=\s*0\s*;\s*p\s*<\s*2\s*;\s*\+\+p\s*\)", r8_body):
        findings.append(Finding("R1_R8_NOT_2PASS_LOOP", "HIP R==8 Branch A must run 2-pass `for (int p = 0; p < 2; ++p)`"))
    if not re.search(r"for\s*\(\s*int\s+step\s*=\s*0\s*;\s*step\s*<\s*4\s*;\s*\+\+step\s*\)", r8_body):
        findings.append(Finding("R1_R8_NO_4STEP_LOOP", "HIP R==8 Branch A must run 4-step `for (int step = 0; step < 4; ++step)`"))
    if "wv_next" not in r8_body:
        findings.append(Finding("R1_PREFETCH_MISSING", "HIP R==8 missing 2-deep weight prefetch (`wv_next`)"))
    has_oob_guard = bool(
        re.search(r"\bp\s*==\s*0\s*\|\|\s*step\s*<\s*3\b", r8_body)
        or re.search(r"\bstep\s*<\s*3\s*\|\|\s*p\s*==\s*0\b", r8_body)
        or re.search(r"\bp\s*\*\s*4\s*\+\s*step\s*<\s*7\b", r8_body)
        or re.search(r"\(\s*p\s*\+\s*1\s*<\s*2\s*\)\s*\|\|\s*\(\s*step\s*\+\s*1\s*<\s*4\s*\)", r8_body)
    )
    if not has_oob_guard:
        findings.append(Finding("R1_PREFETCH_GUARD_MISSING", "HIP R==8 missing final-step OOB prefetch guard (`p == 0 || step < 3`)"))

    # --- R2.1: Convergent pass-switch barriers around load_chunk(1) ---
    m_p0 = re.search(r"if\s*\(\s*p\s*==\s*0\s*\)\s*\{", r8_body)
    if not m_p0:
        findings.append(Finding("R2_PASS_SWITCH_MISSING", "HIP R==8 missing `if (p == 0)` pass-1 load_chunk(1) block"))
    else:
        p0_ob = r8_body.find("{", m_p0.start())
        p0_cb = find_balanced(r8_body, p0_ob, "{", "}")
        p0_blk = r8_body[p0_ob : p0_cb + 1]
        idx_lc1 = p0_blk.find("load_chunk(1)")
        if idx_lc1 < 0:
            findings.append(Finding("R2_PASS_LOAD_CHUNK1_MISSING", "HIP R==8 `if (p == 0)` missing `load_chunk(1)`"))
        else:
            if "__syncthreads()" not in p0_blk[:idx_lc1]:
                findings.append(Finding("R2_PASS_BARRIER_BEFORE_LOAD1", "HIP R==8 missing `__syncthreads()` before `load_chunk(1)` (WAR on sm.sx)"))
            if "__syncthreads()" not in p0_blk[idx_lc1:]:
                findings.append(Finding("R2_PASS_BARRIER_AFTER_LOAD1", "HIP R==8 missing `__syncthreads()` after `load_chunk(1)` (RAW on sm.sx)"))

    # --- R2.2: Wave32 __shfl_xor_sync 4-lane reduction & convergent WAR barrier before sm.sr_f ---
    m_ploop = re.search(r"for\s*\(\s*int\s+p\s*=\s*0\s*;\s*p\s*<\s*2\s*;\s*\+\+p\s*\)\s*\{", r8_body)
    post_loop = r8_body
    if m_ploop:
        pl_ob = r8_body.find("{", m_ploop.start())
        pl_cb = find_balanced(r8_body, pl_ob, "{", "}")
        if pl_cb > pl_ob:
            post_loop = r8_body[pl_cb + 1 :]

    idx_srf = post_loop.find("sm.sr_f")
    pre_srf = post_loop[:idx_srf] if idx_srf >= 0 else post_loop
    has_shfl = ("__shfl_xor_sync" in pre_srf) or ("gr_asym_reduce4_f_pair_smem" in pre_srf) or ("gr_asym_reduce4_f_smem" in pre_srf)
    if not has_shfl:
        findings.append(Finding("R2_NO_WAVE32_REDUCE", "HIP R==8 missing Wave32 `__shfl_xor_sync` 4-lane reduction"))
    if idx_srf < 0 or "__syncthreads()" not in pre_srf:
        findings.append(Finding("R2_WAR_BARRIER_MISSING", "HIP R==8 missing convergent WAR `__syncthreads()` before writing union-aliased `sm.sr_f`"))
    if "row_base" not in post_loop:
        findings.append(Finding("R2_EPILOGUE_NO_ROW_BASE", "HIP R==8 epilogue must index `partials` & `sc_base` via `row_base + ri`"))

    # --- R2.3: Branch B (U8 inject tail) compatibility ---
    if not bb_body:
        findings.append(Finding("R2_BRANCH_B_MISSING", "Branch B (U8 inject tail) missing"))
    else:
        if not re.search(r"ri\s*<\s*row_base\s*\|\|\s*ri\s*>=\s*row_base\s*\+\s*8", bb_body):
            findings.append(Finding("R2_BRANCH_B_ROW_BASE_MISSING", "Branch B missing `ri < row_base || ri >= row_base + 8` row-group filter for R==8"))
        if "sm.sx[tid]" not in bb_body or "sm.sx[256 + tid]" not in bb_body:
            findings.append(Finding("R2_BRANCH_B_SM_SX_BROKEN", "Branch B 512-word `sm.sx` load broken"))

    return findings


# ============================================================================
# Live C++20 256-Thread ASan+UBSan 0-ULP Parity Harness (R3 & R5)
# ============================================================================

def _prepare_kernel_for_host_sim(preprocessed_src: str) -> Tuple[Optional[str], Optional[Finding]]:
    kdef = extract_function(strip_comments(preprocessed_src), K_DOWN, include_header=True)
    if not kdef:
        return None, Finding("R3_EXTRACT_MISSING", f"Could not extract {K_DOWN}")
    kcode = kdef
    kcode = re.sub(r"__global__\s+void\s+__launch_bounds__\s*\([^)]*\)", "static void", kcode)
    kcode = re.sub(r"__global__\s+void", "static void", kcode)
    kcode = kcode.replace("__restrict__", "")
    kcode = re.sub(r"asm\s+volatile\s*\([^;]*\)\s*;", "/* asm barrier */;", kcode)

    # Inject 0xA5 SMEM poisoning right after `s_gsum` declaration before every CTA launch
    m_gsum = re.search(r"(__shared__\s+float\s+s_gsum\s*\[[^\]]+\]\s*;)", kcode)
    if not m_gsum:
        return None, Finding("R3_SMEM_HOOK_FAIL", "Could not locate `s_gsum` declaration in extracted kernel")
    poison_hook = (
        m_gsum.group(1)
        + "\n    if (threadIdx.x == 0) { std::memset(&sm, 0xA5, sizeof(sm)); std::memset(s_gsum, 0xA5, sizeof(s_gsum)); }\n"
        + "    __syncthreads();\n"
    )
    return kcode[: m_gsum.start()] + poison_hook + kcode[m_gsum.end() :], None


def run_live_cpp20_256t_parity(
    preprocessed_src: str,
    profile: str = "full_hip",
) -> List[Finding]:
    """
    profile:
      - 'full_hip': 16 HIP R=8 CCT witnesses + 4 dual-CTA z-tiling==R16 cross-kernel
                    equivalence checks + 5 sibling R in {1,2,4,16} regression witnesses.
      - 'r8_mutant': fast focused HIP R=8 witness subset (includes exact-end (sub_g=15,ks=3),
                    z-tiling, Branch B z1, all-OOB z1) for R5 clean fixture & 6 live mutants.
      - 'musa_r8': real SMEM tree reducer (no __shfl_xor_sync!) verifying MUSA 8-pass R==8.
    """
    gxx = shutil.which("g++")
    if not gxx:
        return [Finding("R3_NO_GXX", "g++ not found")]

    kcode, err = _prepare_kernel_for_host_sim(preprocessed_src)
    if err is not None or kcode is None:
        return [err or Finding("R3_EXTRACT_MISSING", "kernel extraction failed")]

    is_musa = profile == "musa_r8"
    hip_macros = (
        ""
        if is_musa
        else "#define __HIP_DEVICE_COMPILE__ 1\n#define STRATA_USE_HIP 1\n#define __HIP_PLATFORM_AMD__ 1\n"
    )

    if profile == "full_hip":
        main_body = r"""
    bool ok = true;
    // 1. 16 Algorithm G CCT witnesses for HIP R==8 (exact tight buffers + sentinel check)
    //    (name, G, rows, u4_rows, tail_rows, part_stride, sub_g, ks, bz)
    ok = ok && run_single_cta<128, 8>("G128_R1_U4_Z0_KS0",       1, 256, 4, 272,  0, 0, 0);
    ok = ok && run_single_cta<128, 8>("G128_R5_U4_Z0_KS1",       5, 256, 4, 272,  7, 1, 0);
    ok = ok && run_single_cta<128, 8>("G128_R8_U4_Z0_KS2",       8, 256, 4, 272, 15, 2, 0);
    ok = ok && run_single_cta<128, 8>("G128_R9_U4_Z1_KS3",       9, 256, 4, 272,  3, 3, 1);
    ok = ok && run_single_cta<128, 8>("G128_R13_U4_Z1_KS0",     13, 256, 4, 272, 11, 0, 1);
    ok = ok && run_single_cta<128, 8>("G128_R16_U4_Z1_LAST_KS3",16, 256, 4, 272, 15, 3, 1); // exact end of w_u4/w_meta!
    ok = ok && run_single_cta<128, 8>("G128_R8_U4_Z1_ALLOOB",    8, 256, 4, 272,  0, 0, 1); // degenerate row_base >= rows!
    ok = ok && run_single_cta<128, 8>("G128_R11_U4_128_Z1_KS3", 11, 128, 4, 144,  7, 3, 1); // dynamic u4_rows=128 exact end!
    ok = ok && run_single_cta<64,  8>("G64_R1_U4_Z0_KS3",        1, 256, 4, 272,  2, 3, 0);
    ok = ok && run_single_cta<64,  8>("G64_R8_U4_Z0_KS1",        8, 256, 4, 272, 14, 1, 0);
    ok = ok && run_single_cta<64,  8>("G64_R9_U4_Z1_LAST_KS3",   9, 256, 4, 272, 15, 3, 1); // 4-way extreme corner!
    ok = ok && run_single_cta<64,  8>("G64_R16_U4_Z1_KS0",      16, 256, 4, 272, 15, 0, 1);
    ok = ok && run_single_cta<128, 8>("G128_R13_TAIL4_Z1",      13, 256, 4, 272, 16, 1, 1);
    ok = ok && run_single_cta<128, 8>("G128_R9_TAIL0_Z1",        9, 256, 0, 272, 16, 2, 1); // degenerate tail_rows=0!
    ok = ok && run_single_cta<64,  8>("G64_R13_TAIL1_U128_Z0",  13, 128, 1, 144,  8, 3, 0); // dynamic u4_rows=128 + tail=1!
    ok = ok && run_single_cta<64,  8>("G64_R16_TAIL4_Z1",       16, 256, 4, 272, 16, 3, 1);

    // 2. 4 dual-CTA z-tiling (R=8 bz=0 + bz=1) vs <G, 16> 0-ULP cross-kernel equivalence tests!
    ok = ok && run_ztile_vs_r16<128>("ZTILE_EQ_R16_G128_R9_U4",    9, 256, 4, 272, 15, 3);
    ok = ok && run_ztile_vs_r16<64> ("ZTILE_EQ_R16_G64_R13_U4",   13, 256, 4, 272, 15, 3);
    ok = ok && run_ztile_vs_r16<128>("ZTILE_EQ_R16_G128_R16_U4",  16, 256, 4, 272,  7, 2);
    ok = ok && run_ztile_vs_r16<64> ("ZTILE_EQ_R16_G64_R13_TAIL", 13, 256, 4, 272, 16, 1);

    // 3. 5 sibling HIP specialization regression witnesses (R in {1, 2, 4, 16})
    ok = ok && run_single_cta<128, 1> ("SIB_HIP_G128_R1_LAST_KS3", 1, 256, 4, 272, 15, 3, 0);
    ok = ok && run_single_cta<64,  2> ("SIB_HIP_G64_R2_LAST_KS3",  2, 256, 4, 272, 15, 3, 0);
    ok = ok && run_single_cta<128, 4> ("SIB_HIP_G128_R4_R3_KS3",   3, 256, 4, 272, 15, 3, 0);
    ok = ok && run_single_cta<128, 16>("SIB_HIP_G128_R16_LAST_KS3",13,256, 4, 272, 15, 3, 0);
    ok = ok && run_single_cta<64,  16>("SIB_HIP_G64_R16_LAST_KS3", 16,256, 4, 272, 15, 3, 0);

    if (!ok) return 1;
    std::printf("LIVE_R14C_FULL_HIP_0ULP_OK cases=25\n");
    return 0;
"""
    elif profile == "r8_mutant":
        main_body = r"""
    bool ok = true;
    ok = ok && run_single_cta<128, 8>("MUT_G128_R16_LAST_KS3", 16, 256, 4, 272, 15, 3, 1); // catches OOB prefetch + row_base + xp/gsum!
    ok = ok && run_single_cta<64,  8>("MUT_G64_R9_LAST_KS3",    9, 256, 4, 272, 15, 3, 1); // catches G=64 gsum/xp/OOB!
    ok = ok && run_single_cta<128, 8>("MUT_G128_R13_TAIL_Z1",  13, 256, 4, 272, 16, 1, 1); // catches Branch B row_base corruption!
    ok = ok && run_single_cta<128, 8>("MUT_G128_R8_Z1_ALLOOB",  8, 256, 4, 272,  0, 0, 1); // catches all-OOB read/write!
    if (!ok) return 1;
    std::printf("LIVE_R14C_MUTANT_CLEAN_OK cases=4\n");
    return 0;
"""
    else:  # musa_r8
        main_body = r"""
    bool ok = true;
    ok = ok && run_single_cta<128, 8>("MUSA_G128_R5_KS0",      5, 256, 4, 272,  0, 0, 0);
    ok = ok && run_single_cta<128, 8>("MUSA_G128_R8_LAST_KS3", 8, 256, 4, 272, 15, 3, 0);
    ok = ok && run_single_cta<64,  8>("MUSA_G64_R7_LAST_KS3",  7, 256, 4, 272, 15, 3, 0);
    ok = ok && run_single_cta<64,  8>("MUSA_G64_R8_TAIL",      8, 256, 4, 272, 16, 2, 0);
    if (!ok) return 1;
    std::printf("LIVE_R14C_MUSA_R8_0ULP_OK cases=4\n");
    return 0;
"""

    harness = f"""
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(a, b)
#define __restrict__
#define __shared__ static
{hip_macros}

struct float4 {{ float x, y, z, w; }};
struct uint2 {{ uint32_t x, y; }};
struct uint4 {{ uint32_t x, y, z, w; }};
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {{ return uint4{{x, y, z, w}}; }}
struct __half2 {{ uint16_t lo, hi; }};

static inline float half_bits_to_float(uint16_t h) {{
    uint32_t s = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (e == 0) {{
        if (m == 0) f = s;
        else {{
            e = 1;
            while ((m & 0x0400u) == 0) {{ m <<= 1; e--; }}
            m &= 0x03FFu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }}
    }} else if (e == 31) {{
        f = s | 0x7F800000u | (m << 13);
    }} else {{
        f = s | ((e + 112u) << 23) | (m << 13);
    }}
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}}

static inline uint16_t float_to_half_bits(float v) {{
    uint32_t x;
    std::memcpy(&x, &v, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    uint32_t hm = (mant + 0x00001000u) >> 13;
    if (hm >= 0x0400u) {{ hm = 0; exp += 1; }}
    return uint16_t(sign | (uint32_t(exp) << 10) | hm);
}}

static inline float __low2float(__half2 h) {{ return half_bits_to_float(h.lo); }}
static inline float __high2float(__half2 h) {{ return half_bits_to_float(h.hi); }}

using std::fmaf;
using std::fabsf;
using std::max;
using std::min;

static inline uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {{
    uint32_t s = c;
    for (int i = 0; i < 4; ++i) {{
        s += ((a >> (i * 8)) & 0xFFu) * ((b >> (i * 8)) & 0xFFu);
    }}
    return s;
}}

struct Dim3 {{ int x, y, z; }};
static thread_local Dim3 threadIdx{{0, 0, 0}};
static thread_local Dim3 blockIdx{{0, 0, 0}};

struct CtaSync {{
    std::barrier<> bar{{256}};
    float shfl_f32[256];
    uint32_t shfl_u32[256];
    std::barrier<> wbar[8] = {{
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32),
        std::barrier<>(32), std::barrier<>(32), std::barrier<>(32), std::barrier<>(32),
    }};
}};
static CtaSync* g_cta = nullptr;

static inline void __syncthreads() {{ g_cta->bar.arrive_and_wait(); }}

static inline float __shfl_xor_sync(uint32_t, float v, int mask) {{
    int t = threadIdx.x;
    int w = t >> 5;
    int lane = t & 31;
    g_cta->shfl_f32[t] = v;
    g_cta->wbar[w].arrive_and_wait();
    float r = g_cta->shfl_f32[(w << 5) | (lane ^ mask)];
    g_cta->wbar[w].arrive_and_wait();
    return r;
}}
static inline uint32_t __shfl_xor_sync(uint32_t, uint32_t v, int mask) {{
    int t = threadIdx.x;
    int w = t >> 5;
    int lane = t & 31;
    g_cta->shfl_u32[t] = v;
    g_cta->wbar[w].arrive_and_wait();
    uint32_t r = g_cta->shfl_u32[(w << 5) | (lane ^ mask)];
    g_cta->wbar[w].arrive_and_wait();
    return r;
}}

static inline void gr_asym_pin_f2(float&, float&) {{}}
static inline void gr_asym_pin_u4(uint32_t&, uint32_t&, uint32_t&, uint32_t&) {{}}
static inline void gr_asym_pin_f4(float&, float&, float&, float&) {{}}
static inline uint32_t gr_asym_dp4a_u8(uint32_t a, uint32_t b, uint32_t acc) {{ return __dp4a(a, b, acc); }}
static inline void gr_asym_dp_u8_u4(uint4 wv, const uint32_t* xp, uint32_t& acc) {{
    acc = gr_asym_dp4a_u8(wv.x, xp[0], acc);
    acc = gr_asym_dp4a_u8(wv.y, xp[4], acc);
    acc = gr_asym_dp4a_u8(wv.z, xp[8], acc);
    acc = gr_asym_dp4a_u8(wv.w, xp[12], acc);
}}
static inline void gr_asym_unpack_h2(uint32_t h2_bits, float& s_out, float& m_out) {{
    union {{ uint32_t u; __half2 h2; }} cvt;
    cvt.u = h2_bits;
    s_out = __low2float(cvt.h2);
    m_out = __high2float(cvt.h2);
}}
static inline void gr_asym_reduce4_f_smem(float& v, float* s256) {{
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s256;
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
#else
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    if ((tid & 3) == 0) v = (s256[tid] + s256[tid + 1]) + (s256[tid + 2] + s256[tid + 3]);
    __syncthreads();
#endif
}}
static inline void gr_asym_reduce4_f_pair_smem(float& a, float& b, float* s512) {{
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s512;
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    b += __shfl_xor_sync(0xffffffffu, b, 1);
    b += __shfl_xor_sync(0xffffffffu, b, 2);
#else
    const int tid = int(threadIdx.x);
    s512[tid] = a;
    s512[256 + tid] = b;
    __syncthreads();
    if ((tid & 3) == 0) {{
        a = (s512[tid] + s512[tid + 1]) + (s512[tid + 2] + s512[tid + 3]);
        b = (s512[256 + tid] + s512[256 + tid + 1]) + (s512[256 + tid + 2] + s512[256 + tid + 3]);
    }}
    __syncthreads();
#endif
}}
static inline void gr_asym_reduce4_u_smem(uint32_t& v, uint32_t* s256) {{
#if defined(__HIP_DEVICE_COMPILE__)
    (void)s256;
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
#else
    const int tid = int(threadIdx.x);
    s256[tid] = v;
    __syncthreads();
    if ((tid & 3) == 0) v = (s256[tid] + s256[tid + 1]) + (s256[tid + 2] + s256[tid + 3]);
    __syncthreads();
#endif
}}

{kcode}

static uint32_t xorshift(uint32_t& st) {{
    st ^= st << 13;
    st ^= st >> 17;
    st ^= st << 5;
    return st;
}}
static uint32_t pack_h2(float lo, float hi) {{
    return uint32_t(float_to_half_bits(lo)) | (uint32_t(float_to_half_bits(hi)) << 16);
}}
static uint32_t f2u(float f) {{
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}}

static constexpr float kSentinel = -98765.4321f;

template <int G>
struct DownFixture {{
    static constexpr int n_in = 8192;
    static constexpr int k128 = n_in >> 7;
    static constexpr int k128_seg = k128 >> 2;
    static constexpr int k64 = n_in >> 6;
    static constexpr int k64_seg = k64 >> 2;
    static constexpr int kSegGroups = 2048 / G;
    static constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

    int rows, u4_rows, tail_rows, part_stride;
    std::vector<uint4> w_u4;
    std::vector<uint2> w_meta64;
    std::vector<uint32_t> w_meta128;
    const void* w_meta_ptr = nullptr;
    std::vector<uint4> w_tail;
    std::vector<float> w_tail_scales;
    std::vector<float> w_u4_bias;
    std::vector<uint32_t> w_tail_bias;
    std::vector<uint32_t> seg_u32;
    std::vector<float> seg_sc;
    std::vector<float> seg_gsum;
    std::vector<int32_t> seg_xsum;

    DownFixture(int rows_, int u4_rows_, int tail_rows_, int part_stride_, uint32_t seed)
        : rows(rows_), u4_rows(u4_rows_), tail_rows(tail_rows_), part_stride(part_stride_) {{
        // Exact tight allocations (zero slack!) so ANY 1-element OOB prefetch/read trips ASan!
        const size_t n_b64 = size_t(u4_rows) / 64u;
        w_u4.resize(n_b64 * size_t(k128) * 4u * 64u);
        uint32_t rng = seed;
        for (auto& v : w_u4) {{
            v.x = xorshift(rng); v.y = xorshift(rng); v.z = xorshift(rng); v.w = xorshift(rng);
        }}
        const size_t meta_elems = n_b64 * size_t(k128) * 4u * 16u;
        auto rand_h2 = [&]() -> uint32_t {{
            float s = (float(int(xorshift(rng) & 0xFF) - 128)) * 0.004f + 0.01f;
            float z = (float(int(xorshift(rng) & 0xFF) - 128)) * 0.008f;
            return pack_h2(s, z);
        }};
        if constexpr (G == 64) {{
            w_meta64.resize(meta_elems);
            for (auto& m : w_meta64) {{ m.x = rand_h2(); m.y = rand_h2(); }}
            w_meta_ptr = w_meta64.data();
        }} else {{
            w_meta128.resize(meta_elems);
            for (auto& m : w_meta128) m = rand_h2();
            w_meta_ptr = w_meta128.data();
        }}
        w_tail.resize(std::max<size_t>(1u, size_t(k64) * size_t(tail_rows) * 4u));
        for (auto& v : w_tail) {{
            v.x = xorshift(rng); v.y = xorshift(rng); v.z = xorshift(rng); v.w = xorshift(rng);
        }}
        w_tail_scales.resize(std::max<size_t>(1u, size_t(tail_rows)));
        for (int t = 0; t < tail_rows; ++t) w_tail_scales[t] = 0.01f * float(t + 1);
        w_u4_bias.resize(4u * size_t(u4_rows));
        for (auto& b : w_u4_bias) b = float(int(xorshift(rng) & 0x3FF) - 512) * 0.125f;
        w_tail_bias.resize(std::max<size_t>(1u, 4u * size_t(tail_rows)));
        for (auto& b : w_tail_bias) b = 100000u + (xorshift(rng) & 0x3FFFu);

        seg_u32.resize(4u * size_t(rows) * 512u);
        seg_sc.resize(4u * size_t(rows));
        seg_gsum.resize(4u * size_t(rows) * size_t(kSegGroups));
        seg_xsum.resize(4u * size_t(rows));
        for (int s = 0; s < 4; ++s) {{
            for (int r = 0; r < rows; ++r) {{
                size_t idx = size_t(s) * size_t(rows) + size_t(r);
                seg_sc[idx] = 0.005f * float(1 + ((r * 7 + s * 3) % 19));
                int32_t xsum = 0;
                for (int g = 0; g < kSegGroups; ++g) {{
                    int32_t gsum = 0;
                    const int w_per_g = G / 4;
                    for (int w = 0; w < w_per_g; ++w) {{
                        uint32_t packed = 0u;
                        for (int b = 0; b < 4; ++b) {{
                            int q = int(xorshift(rng) % 255u) - 127;
                            gsum += q;
                            xsum += q;
                            packed |= uint32_t(q + 128) << (b * 8);
                        }}
                        seg_u32[idx * 512u + size_t(g * w_per_g + w)] = packed;
                    }}
                    seg_gsum[idx * size_t(kSegGroups) + size_t(g)] = float(gsum) * 0.25f;
                }}
                seg_xsum[idx] = xsum;
            }}
        }}
    }}

    template <int R>
    void launch_cta(std::vector<float>& partials, int sub_g, int ks, int bz) const {{
        CtaSync sync;
        g_cta = &sync;
        std::vector<std::thread> ths;
        ths.reserve(256);
        for (int t = 0; t < 256; ++t) {{
            ths.emplace_back([&, t]() {{
                threadIdx = {{t, 0, 0}};
                blockIdx = {{sub_g, ks, bz}};
                imma_gr_down_u4_asym_rN_kernel<G, R>(
                    w_u4.data(), w_meta_ptr, w_tail.data(), w_tail_scales.data(),
                    w_u4_bias.data(), w_tail_bias.data(),
                    seg_u32.data(), seg_sc.data(), seg_gsum.data(), seg_xsum.data(),
                    partials.data(), n_in, u4_rows, tail_rows, part_stride, rows);
            }});
        }}
        for (auto& th : ths) th.join();
        g_cta = nullptr;
    }}

    template <int R>
    void compute_ref_cta(std::vector<float>& ref, int sub_g, int ks, int bz) const {{
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        const int row_base = (R == 8) ? (bz * 8) : 0;
#else
        const int row_base = 0;
        (void)bz;
#endif
        const int u4_sub_groups = u4_rows >> 4;
        const size_t seg_row_base = size_t(ks) * size_t(rows);
        if (sub_g < u4_sub_groups) {{
            const int b64 = sub_g >> 2;
            const int sub = sub_g & 3;
            const int kt_beg = ks * k128_seg;
            for (int ri = 0; ri < R; ++ri) {{
                const int g_ri = row_base + ri;
                if (g_ri >= rows) continue;
                const uint32_t* xrow = seg_u32.data() + (seg_row_base + size_t(g_ri)) * 512u;
                const float* gr = seg_gsum.data() + (seg_row_base + size_t(g_ri)) * size_t(kSegGroups);
                for (int r16 = 0; r16 < 16; ++r16) {{
                    float dot_f = 0.0f;
                    if constexpr (R >= 8) {{
                        float slot_sum[2] = {{0.0f, 0.0f}};
                        for (int kt_loc = 0; kt_loc < 2; ++kt_loc) {{
                            float lane_acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
                            for (int k4 = 0; k4 < 4; ++k4) {{
                                const int lane64 = r16 * 4 + k4;
                                float acc = 0.0f;
                                for (int step_all = 0; step_all < 8; ++step_all) {{
                                    const int kt = kt_beg + step_all * 2 + kt_loc;
                                    const uint4 wv = w_u4[(size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u
                                                          + size_t(lane64) + size_t(kt) * 256u];
                                    const size_t m_idx = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u
                                                       + size_t(r16) + size_t(kt) * 64u;
                                    const uint32_t* xp = xrow + size_t(step_all * 64 + kt_loc * 32 + k4);
                                    if constexpr (G == 64) {{
                                        const uint2 m2 = w_meta64[m_idx];
                                        float s0, z0;
                                        gr_asym_unpack_h2(m2.x, s0, z0);
                                        uint32_t d = 0u;
                                        d = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0], d);
                                        d = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4], d);
                                        d = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8], d);
                                        d = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], d);
                                        int g0 = step_all * 4 + kt_loc * 2;
                                        acc = fmaf(s0, float(int32_t(d) - kCenter), fmaf(z0, gr[g0], acc));
                                        gr_asym_unpack_h2(m2.y, s0, z0);
                                        d = 0u;
                                        d = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], d);
                                        d = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], d);
                                        d = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], d);
                                        d = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], d);
                                        acc = fmaf(s0, float(int32_t(d) - kCenter), fmaf(z0, gr[g0 + 1], acc));
                                    }} else {{
                                        float s0, z0;
                                        gr_asym_unpack_h2(w_meta128[m_idx], s0, z0);
                                        uint32_t d = 0u;
                                        d = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0], d);
                                        d = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4], d);
                                        d = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8], d);
                                        d = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], d);
                                        d = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], d);
                                        d = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], d);
                                        d = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], d);
                                        d = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], d);
                                        int g0 = step_all * 2 + kt_loc;
                                        acc = fmaf(s0, float(int32_t(d) - kCenter), fmaf(z0, gr[g0], acc));
                                    }}
                                }}
                                lane_acc[k4] = acc;
                            }}
                            slot_sum[kt_loc] = (lane_acc[0] + lane_acc[1]) + (lane_acc[2] + lane_acc[3]);
                        }}
                        dot_f = slot_sum[0] + slot_sum[1];
                    }} else {{
                        float slot_sum[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
                        for (int k_sub = 0; k_sub < 4; ++k_sub) {{
                            float lane_acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
                            for (int k4 = 0; k4 < 4; ++k4) {{
                                const int lane64 = r16 * 4 + k4;
                                float acc = 0.0f;
                                for (int kt_off = k_sub; kt_off < 16; kt_off += 4) {{
                                    const int kt = kt_beg + kt_off;
                                    const uint4 wv = w_u4[(size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u
                                                          + size_t(lane64) + size_t(kt) * 256u];
                                    const size_t m_idx = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u
                                                       + size_t(r16) + size_t(kt) * 64u;
                                    const uint32_t* xp = xrow + size_t(kt_off * 32 + k4);
                                    if constexpr (G == 64) {{
                                        const uint2 m2 = w_meta64[m_idx];
                                        float s0, z0;
                                        gr_asym_unpack_h2(m2.x, s0, z0);
                                        uint32_t d = 0u;
                                        d = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0], d);
                                        d = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4], d);
                                        d = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8], d);
                                        d = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], d);
                                        acc = fmaf(s0, float(int32_t(d) - kCenter), fmaf(z0, gr[kt_off * 2], acc));
                                        gr_asym_unpack_h2(m2.y, s0, z0);
                                        d = 0u;
                                        d = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], d);
                                        d = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], d);
                                        d = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], d);
                                        d = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], d);
                                        acc = fmaf(s0, float(int32_t(d) - kCenter), fmaf(z0, gr[kt_off * 2 + 1], acc));
                                    }} else {{
                                        float s0, z0;
                                        gr_asym_unpack_h2(w_meta128[m_idx], s0, z0);
                                        uint32_t d = 0u;
                                        d = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0], d);
                                        d = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4], d);
                                        d = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8], d);
                                        d = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], d);
                                        d = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], d);
                                        d = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], d);
                                        d = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], d);
                                        d = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], d);
                                        acc = fmaf(s0, float(int32_t(d) - kCenter), fmaf(z0, gr[kt_off], acc));
                                    }}
                                }}
                                lane_acc[k4] = acc;
                            }}
                            slot_sum[k_sub] = (lane_acc[0] + lane_acc[1]) + (lane_acc[2] + lane_acc[3]);
                        }}
                        dot_f = slot_sum[0] + slot_sum[1] + slot_sum[2] + slot_sum[3];
                    }}
                    const int col = sub_g * 16 + r16;
                    const float b_u4 = w_u4_bias[size_t(ks) * size_t(u4_rows) + size_t(col)];
                    ref[(size_t(g_ri) * 4u + size_t(ks)) * size_t(part_stride) + size_t(col)] =
                        (dot_f - b_u4) * seg_sc[seg_row_base + size_t(g_ri)];
                }}
            }}
        }} else {{
            const int kt64_beg = ks * k64_seg;
            for (int ri = 0; ri < rows; ++ri) {{
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
                if constexpr (R == 8) {{
                    if (ri < row_base || ri >= row_base + 8) continue;
                }}
#endif
                const uint32_t* xrow = seg_u32.data() + (seg_row_base + size_t(ri)) * 512u;
                for (int tr = 0; tr < tail_rows; ++tr) {{
                    uint32_t udot = 0u;
                    for (int kt = 0; kt < k64_seg; ++kt) {{
                        for (int k4 = 0; k4 < 4; ++k4) {{
                            const uint4 wv = w_tail[(size_t(kt64_beg + kt) * size_t(tail_rows) + size_t(tr)) * 4u + size_t(k4)];
                            const uint32_t* xp = xrow + kt * 16 + k4;
                            udot = __dp4a(wv.x, xp[0], udot);
                            udot = __dp4a(wv.y, xp[4], udot);
                            udot = __dp4a(wv.z, xp[8], udot);
                            udot = __dp4a(wv.w, xp[12], udot);
                        }}
                    }}
                    const uint32_t t_sum = w_tail_bias[size_t(ks) * size_t(tail_rows) + size_t(tr)];
                    const int32_t sdot = int32_t(udot - (t_sum << 7) - (uint32_t(seg_xsum[seg_row_base + size_t(ri)]) << 7));
                    ref[(size_t(ri) * 4u + size_t(ks)) * size_t(part_stride) + size_t(u4_rows + tr)] =
                        float(sdot) * (w_tail_scales[tr] * seg_sc[seg_row_base + size_t(ri)]);
                }}
            }}
        }}
    }}
}};

static bool check_exact_0ulp(const char* name, const std::vector<float>& got, const std::vector<float>& exp) {{
    const uint32_t kSentBits = f2u(kSentinel);
    for (size_t i = 0; i < got.size(); ++i) {{
        if (f2u(got[i]) != f2u(exp[i])) {{
            const char* kind = (f2u(exp[i]) == kSentBits) ? "SENTINEL_CORRUPT" : "VALUE_MISMATCH";
            std::fprintf(stderr, "FAIL[%s] %s idx=%zu got=%.8g(0x%08x) exp=%.8g(0x%08x)\\n",
                         name, kind, i, got[i], f2u(got[i]), exp[i], f2u(exp[i]));
            return false;
        }}
    }}
    return true;
}}

template <int G, int R>
static bool run_single_cta(const char* name, int rows, int u4_rows, int tail_rows,
                           int part_stride, int sub_g, int ks, int bz) {{
    uint32_t seed = 0x13579BDFu ^ uint32_t(G * 17 + R * 29 + rows * 31 + sub_g * 7 + ks * 53 + bz * 101 + tail_rows * 13);
    DownFixture<G> fx(rows, u4_rows, tail_rows, part_stride, seed);
    std::vector<float> partials(size_t(rows) * 4u * size_t(part_stride), kSentinel);
    std::vector<float> ref(size_t(rows) * 4u * size_t(part_stride), kSentinel);
    fx.template launch_cta<R>(partials, sub_g, ks, bz);
    fx.template compute_ref_cta<R>(ref, sub_g, ks, bz);
    return check_exact_0ulp(name, partials, ref);
}}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
template <int G>
static bool run_ztile_vs_r16(const char* name, int rows, int u4_rows, int tail_rows,
                             int part_stride, int sub_g, int ks) {{
    uint32_t seed = 0x2468ACE1u ^ uint32_t(G * 19 + rows * 37 + sub_g * 11 + ks * 59);
    DownFixture<G> fx(rows, u4_rows, tail_rows, part_stride, seed);
    std::vector<float> out_z(size_t(rows) * 4u * size_t(part_stride), kSentinel);
    std::vector<float> out_r16(size_t(rows) * 4u * size_t(part_stride), kSentinel);
    std::vector<float> ref(size_t(rows) * 4u * size_t(part_stride), kSentinel);
    // Run bz=0 then bz=1 into the SAME partials buffer — verifies non-overlapping z-tiling!
    fx.template launch_cta<8>(out_z, sub_g, ks, 0);
    fx.template launch_cta<8>(out_z, sub_g, ks, 1);
    fx.template launch_cta<16>(out_r16, sub_g, ks, 0);
    fx.template compute_ref_cta<16>(ref, sub_g, ks, 0);
    return check_exact_0ulp(name, out_z, ref) && check_exact_0ulp(name, out_z, out_r16);
}}
#endif

int main() {{
{main_body}
}}
"""
    with tempfile.TemporaryDirectory(prefix=f"r14c_{profile}_") as td:
        cpp_p = Path(td) / "live_256t.cpp"
        bin_p = Path(td) / "live_256t"
        cpp_p.write_text(harness, encoding="utf-8")
        cproc = subprocess.run(
            [
                gxx, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                str(cpp_p), "-o", str(bin_p),
            ],
            capture_output=True, text=True, timeout=90,
        )
        if cproc.returncode != 0:
            return [Finding("R3_LIVE_COMPILE_FAIL", f"profile={profile} g++ failed:\n{cproc.stderr[:1600]}")]
        env = dict(os.environ)
        env.setdefault("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1")
        env.setdefault("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        rproc = subprocess.run([str(bin_p)], env=env, capture_output=True, text=True, timeout=90)
        if rproc.returncode != 0:
            return [Finding("R3_LIVE_EXEC_FAIL", f"profile={profile} rc={rproc.returncode} out={rproc.stdout!r} err={rproc.stderr[:1600]}")]
    return []


# ============================================================================
# Live gfx1030 ISA Hard Gates (R4) — Table-Driven Across 6 Instantiations
# ============================================================================

@dataclass(frozen=True)
class IsaGateSpec:
    label: str
    pattern: str
    max_vgpr: int
    min_lds: int
    max_lds: int
    max_bar: int
    min_swz: int
    min_dot4: int


ISA_GATE_TABLE: Tuple[IsaGateSpec, ...] = (
    IsaGateSpec("128_8",  r"imma_gr_down_u4_asym_rN_kernelILi128ELi8EE",  64,  8192,  9216, 10, 8, 32),
    IsaGateSpec("64_8",   r"imma_gr_down_u4_asym_rN_kernelILi64ELi8EE",   64,  8192,  9216, 10, 8, 32),
    IsaGateSpec("128_16", r"imma_gr_down_u4_asym_rN_kernelILi128ELi16EE", 64, 16384, 18432, 10, 16, 64),
    IsaGateSpec("64_16",  r"imma_gr_down_u4_asym_rN_kernelILi64ELi16EE",  64, 16384, 18432, 10, 16, 64),
    IsaGateSpec("128_4",  r"imma_gr_down_u4_asym_rN_kernelILi128ELi4EE",  64,  8192,  8704, 12,  4, 16),
    IsaGateSpec("64_4",   r"imma_gr_down_u4_asym_rN_kernelILi64ELi4EE",   64,  8192,  8704, 12,  4, 16),
)


def audit_r4_live_gfx1030_isa(src_path: Path) -> Tuple[List[Finding], Dict[str, Dict[str, int]]]:
    hipcc = Path("/opt/rocm/bin/hipcc")
    if not hipcc.exists():
        found = shutil.which("hipcc")
        if not found:
            return [Finding("R4_NO_HIPCC", "hipcc not found")], {}
        hipcc = Path(found)

    with tempfile.TemporaryDirectory(prefix="r14c_isa_") as td:
        asm_p = Path(td) / "imma_gr_u4_asym.s"
        cmd = [
            str(hipcc), "-O3", "-std=c++20", "--offload-arch=gfx1030",
            "-DSTRATA_USE_HIP", "-D__HIP_PLATFORM_AMD__",
            f"-I{HIP_COMPAT}", f"-I{GM_SRC}", f"-I{GM_INC}", f"-I{UPSTREAM_INC}",
            "-S", "--cuda-device-only", str(src_path), "-o", str(asm_p),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if p.returncode != 0:
            return [Finding("R4_HIPCC_COMPILE_FAIL", f"hipcc rc={p.returncode}:\n{p.stderr[:1200]}")], {}
        txt = asm_p.read_text(encoding="utf-8", errors="replace")

    meta: Dict[str, Dict[str, int]] = {}
    ym = re.search(r"amdhsa\.kernels:\s*\n(.*?)\namdhsa\.target:", txt, re.S)
    if ym:
        for blk in re.split(r"\n\s*-\s+\.", "\n" + ym.group(1))[1:]:
            blk = "." + blk
            nm = re.search(r"\.name:\s+(\S+)", blk)
            if not nm:
                continue
            def _g(k: str) -> int:
                mm = re.search(rf"\.{k}:\s+(\d+)", blk)
                return int(mm.group(1)) if mm else -1
            meta[nm.group(1)] = {
                "vgpr": _g("vgpr_count"),
                "sgpr": _g("sgpr_count"),
                "sp_v": _g("vgpr_spill_count"),
                "sp_s": _g("sgpr_spill_count"),
                "priv": _g("private_segment_fixed_size"),
                "lds": _g("group_segment_fixed_size"),
            }
    bodies: Dict[str, str] = {}
    for m in re.finditer(r"^(_Z\S+):\s*; @\1\n(.*?)(?=\n\.Lfunc_end\d+:)", txt, re.M | re.S):
        bodies[m.group(1)] = m.group(2)

    findings: List[Finding] = []
    observed: Dict[str, Dict[str, int]] = {}
    for spec in ISA_GATE_TABLE:
        pat = re.compile(spec.pattern)
        matched = [nm for nm in meta if pat.search(nm)]
        if not matched:
            findings.append(Finding("R4_ISA_INST_MISSING", f"missing gfx1030 instantiation for <{spec.label}>"))
            continue
        nm = matched[0]
        md = dict(meta[nm])
        body = bodies.get(nm, "")
        md["flat"] = len(re.findall(r"\bflat_(?:load|store)", body))
        md["bar"] = len(re.findall(r"\bs_barrier\b", body))
        md["swz"] = len(re.findall(r"\bds_swizzle_b32\b", body))
        md["dot4"] = len(re.findall(r"\bv_dot4_u32_u8\b", body))
        observed[spec.label] = md

        if md["vgpr"] > spec.max_vgpr:
            findings.append(Finding("R4_ISA_VGPR", f"<{spec.label}> vgpr={md['vgpr']} > {spec.max_vgpr}"))
        if md["sp_v"] != 0 or md["sp_s"] != 0:
            findings.append(Finding("R4_ISA_SPILL", f"<{spec.label}> spill={md['sp_v']}/{md['sp_s']} != 0"))
        if md["priv"] != 0:
            findings.append(Finding("R4_ISA_PRIV", f"<{spec.label}> priv={md['priv']} != 0"))
        if md["flat"] != 0:
            findings.append(Finding("R4_ISA_FLAT", f"<{spec.label}> flat={md['flat']} != 0"))
        if md["lds"] < spec.min_lds:
            findings.append(Finding("R4_ISA_LDS_TOO_LOW", f"<{spec.label}> lds={md['lds']} < {spec.min_lds}"))
        if md["lds"] > spec.max_lds:
            findings.append(Finding("R4_ISA_LDS_TOO_HIGH", f"<{spec.label}> lds={md['lds']} > {spec.max_lds}"))
        if md["bar"] > spec.max_bar:
            findings.append(Finding("R4_ISA_BAR_TOO_HIGH", f"<{spec.label}> s_barrier={md['bar']} > {spec.max_bar}"))
        if md["swz"] < spec.min_swz:
            findings.append(Finding("R4_ISA_NO_SWIZZLE", f"<{spec.label}> ds_swizzle_b32={md['swz']} < {spec.min_swz}"))
        if md["dot4"] < spec.min_dot4:
            findings.append(Finding("R4_ISA_NO_DOT4", f"<{spec.label}> v_dot4_u32_u8={md['dot4']} < {spec.min_dot4}"))
    return findings, observed


# ============================================================================
# Clean Synthetic Fixture for Zero-FP + 14-Mutant Adversarial Kill Matrix (R5)
# ============================================================================

CLEAN_FIXTURE = r"""
template <int G, int R>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_u4_asym_rN_kernel(const uint4* __restrict__ w_u4,
                               const void* __restrict__ w_meta,
                               const uint4* __restrict__ w_tail,
                               const float* __restrict__ w_tail_scales,
                               const float* __restrict__ w_u4_bias,
                               const uint32_t* __restrict__ w_tail_bias,
                               const uint32_t* __restrict__ seg_u32,
                               const float* __restrict__ seg_sc,
                               const float* __restrict__ seg_gsum,
                               const int32_t* __restrict__ seg_xsum,
                               float* __restrict__ partials,
                               int n_in, int u4_rows, int tail_rows,
                               int part_stride, int rows) {
    static_assert(G == 64 || G == 128);
    static_assert(R == 1 || R == 2 || R == 4 || R == 8 || R == 16);

    constexpr int kSegGroups = 2048 / G;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    constexpr int kPasses = (R >= 8) ? 2 : 1;
    constexpr int kStride = (R >= 8) ? 256 : 512;
    constexpr int kSxElems = (R == 16) ? 4096 : ((R == 8) ? 2048 : (R * 512));
    constexpr int kPassGroups = kSegGroups / kPasses;
    constexpr int kRedSlots = (R >= 8) ? 32 : 64;
    constexpr int kGsumElems = R * kPassGroups;
#else
    constexpr int kPasses = (R == 16) ? 8 : R;
    constexpr int kStride = (R == 16) ? 64 : (512 / R);
    constexpr int kSxElems = (R == 16) ? 1024 : 512;
    constexpr int kPassGroups = kSegGroups / kPasses;
    constexpr int kRedSlots = (R >= 8) ? 32 : 64;
    constexpr int kGsumElems = (R == 16) ? (16 * kPassGroups) : kSegGroups;
#endif
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;

    const int sub_g = int(blockIdx.x);
    const int ks = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int u4_sub_groups = u4_rows >> 4;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    const int row_base = (R == 8) ? (int(blockIdx.z) * 8) : 0;
#else
    const int row_base = 0;
#endif

    __shared__ union {
        uint32_t sx[kSxElems];
        float sf[512];
        uint32_t su[512];
        float sr_f[R][kRedSlots];
        uint32_t sr_tail[64];
    } sm;
    __shared__ float s_gsum[kGsumElems];

    const size_t seg_row_base = size_t(ks) * size_t(rows);
    const uint32_t* seg_base = seg_u32 + seg_row_base * 512u;
    const float* gsum_base = seg_gsum + seg_row_base * size_t(kSegGroups);
    const float* sc_base = seg_sc + seg_row_base;
    const int32_t* xsum_base = seg_xsum + seg_row_base;

    auto load_chunk = [&](int p) {
        if constexpr (R == 8) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            const int off = p * 256 + tid;
#pragma unroll 1
            for (int ri = 0; ri < 8; ++ri) {
                const int g_ri = row_base + ri;
                sm.sx[ri * 256 + tid] = (g_ri < rows) ? seg_base[size_t(g_ri) * 512u + size_t(off)] : 0x80808080u;
            }
#else
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            const int g_ri0 = row_base + ri;
            const int g_ri1 = row_base + ri + 4;
            sm.sx[ri * 64 + wi]       = (g_ri0 < rows) ? seg_base[size_t(g_ri0) * 512u + size_t(off)] : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (g_ri1 < rows) ? seg_base[size_t(g_ri1) * 512u + size_t(off)] : 0x80808080u;
#endif
        }
        if (tid < kGsumElems) {
            const int ri = tid / kPassGroups;
            const int gi = tid & (kPassGroups - 1);
            const int g_ri = row_base + ri;
            s_gsum[tid] = (g_ri < rows) ? gsum_base[size_t(g_ri) * size_t(kSegGroups) + size_t(p * kPassGroups + gi)]
                                        : 0.0f;
        }
    };

    if (sub_g < u4_sub_groups) {
        load_chunk(0);
        __syncthreads();

        const int b64 = sub_g >> 2;
        const int sub = sub_g & 3;
        const int lane64 = tid & 63;
        const int r16 = lane64 >> 2;
        const int k4 = lane64 & 3;
        const int k128 = n_in >> 7;
        const int k128_seg = k128 >> 2;
        const int kt_beg = ks * k128_seg;

        auto accum_2rows_g64 = [](uint32_t w0, uint32_t w1, const uint32_t* xpA, const uint32_t* xpB,
                                  float s0, float z0, float gsA, float gsB, float& fa, float& fb) {
            uint32_t da = 0u, db = 0u;
            uint32_t lo = w0 & 0x0F0F0F0Fu;
            da = gr_asym_dp4a_u8(lo, xpA[0], da);
            db = gr_asym_dp4a_u8(lo, xpB[0], db);
            uint32_t hi = (w0 >> 4) & 0x0F0F0F0Fu;
            da = gr_asym_dp4a_u8(hi, xpA[4], da);
            db = gr_asym_dp4a_u8(hi, xpB[4], db);
            lo = w1 & 0x0F0F0F0Fu;
            da = gr_asym_dp4a_u8(lo, xpA[8], da);
            db = gr_asym_dp4a_u8(lo, xpB[8], db);
            hi = (w1 >> 4) & 0x0F0F0F0Fu;
            da = gr_asym_dp4a_u8(hi, xpA[12], da);
            db = gr_asym_dp4a_u8(hi, xpB[12], db);
            fa = fmaf(s0, float(int32_t(da) - kCenter), fmaf(z0, gsA, fa));
            fb = fmaf(s0, float(int32_t(db) - kCenter), fmaf(z0, gsB, fb));
        };

        auto accum_2rows_g128 = [](uint4 wv, const uint32_t* xpA, const uint32_t* xpB,
                                   float s0, float z0, float gsA, float gsB, float& fa, float& fb) {
            uint32_t da = 0u, db = 0u;
            uint32_t lo = wv.x & 0x0F0F0F0Fu;        da = gr_asym_dp4a_u8(lo, xpA[0],  da); db = gr_asym_dp4a_u8(lo, xpB[0],  db);
            uint32_t hi = (wv.x >> 4) & 0x0F0F0F0Fu; da = gr_asym_dp4a_u8(hi, xpA[4],  da); db = gr_asym_dp4a_u8(hi, xpB[4],  db);
            lo = wv.y & 0x0F0F0F0Fu;                 da = gr_asym_dp4a_u8(lo, xpA[8],  da); db = gr_asym_dp4a_u8(lo, xpB[8],  db);
            hi = (wv.y >> 4) & 0x0F0F0F0Fu;          da = gr_asym_dp4a_u8(hi, xpA[12], da); db = gr_asym_dp4a_u8(hi, xpB[12], db);
            lo = wv.z & 0x0F0F0F0Fu;                 da = gr_asym_dp4a_u8(lo, xpA[16], da); db = gr_asym_dp4a_u8(lo, xpB[16], db);
            hi = (wv.z >> 4) & 0x0F0F0F0Fu;          da = gr_asym_dp4a_u8(hi, xpA[20], da); db = gr_asym_dp4a_u8(hi, xpB[20], db);
            lo = wv.w & 0x0F0F0F0Fu;                 da = gr_asym_dp4a_u8(lo, xpA[24], da); db = gr_asym_dp4a_u8(lo, xpB[24], db);
            hi = (wv.w >> 4) & 0x0F0F0F0Fu;          da = gr_asym_dp4a_u8(hi, xpA[28], da); db = gr_asym_dp4a_u8(hi, xpB[28], db);
            fa = fmaf(s0, float(int32_t(da) - kCenter), fmaf(z0, gsA, fa));
            fb = fmaf(s0, float(int32_t(db) - kCenter), fmaf(z0, gsB, fb));
        };

        if constexpr (R == 8) {
            const int r_half = tid >> 7;
            const int kt_loc = (tid >> 6) & 1;
            const int r_off = r_half * 4;
            const uint4* wp = w_u4 + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64)
                            + size_t(kt_beg + kt_loc) * 256u;
            const size_t m_off0 = (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 16u + size_t(r16)
                                + size_t(kt_beg + kt_loc) * 64u;
            const uint2* mp64 = reinterpret_cast<const uint2*>(w_meta) + m_off0;
            const uint32_t* mp128 = reinterpret_cast<const uint32_t*>(w_meta) + m_off0;
            float facc0 = 0.0f, facc1 = 0.0f, facc2 = 0.0f, facc3 = 0.0f;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            uint4 wv = wp[0];
            wp += 512u;
#pragma unroll 1
            for (int p = 0; p < 2; ++p) {
#pragma unroll 1
                for (int step = 0; step < 4; ++step) {
                    const uint32_t* const xp = sm.sx + r_off * 256 + step * 64 + kt_loc * 32 + k4;
                    const bool has_next = (p == 0 || step < 3);
                    uint4 wv_next;
                    if (has_next) {
                        wv_next = wp[0];
                        wp += 512u;
                    }
                    if constexpr (G == 64) {
                        const uint2 m2 = mp64[0];
                        mp64 += 128u;
                        float s0, z0;
                        gr_asym_unpack_h2(m2.x, s0, z0);
                        const int g0 = step * 4 + kt_loc * 2;
                        accum_2rows_g64(wv.x, wv.y, xp,       xp + 256, s0, z0,
                                        s_gsum[(r_off + 0) * 16 + g0], s_gsum[(r_off + 1) * 16 + g0], facc0, facc1);
                        gr_asym_pin_f2(facc0, facc1);
                        accum_2rows_g64(wv.x, wv.y, xp + 512, xp + 768, s0, z0,
                                        s_gsum[(r_off + 2) * 16 + g0], s_gsum[(r_off + 3) * 16 + g0], facc2, facc3);
                        gr_asym_pin_f2(facc2, facc3);
                        gr_asym_unpack_h2(m2.y, s0, z0);
                        const int g1 = g0 + 1;
                        accum_2rows_g64(wv.z, wv.w, xp + 16,       xp + 16 + 256, s0, z0,
                                        s_gsum[(r_off + 0) * 16 + g1], s_gsum[(r_off + 1) * 16 + g1], facc0, facc1);
                        gr_asym_pin_f2(facc0, facc1);
                        accum_2rows_g64(wv.z, wv.w, xp + 16 + 512, xp + 16 + 768, s0, z0,
                                        s_gsum[(r_off + 2) * 16 + g1], s_gsum[(r_off + 3) * 16 + g1], facc2, facc3);
                        gr_asym_pin_f2(facc2, facc3);
                    } else {
                        const uint32_t mb = mp128[0];
                        mp128 += 128u;
                        float s0, z0;
                        gr_asym_unpack_h2(mb, s0, z0);
                        const int g0 = step * 2 + kt_loc;
                        accum_2rows_g128(wv, xp,       xp + 256, s0, z0,
                                         s_gsum[(r_off + 0) * 8 + g0], s_gsum[(r_off + 1) * 8 + g0], facc0, facc1);
                        gr_asym_pin_f2(facc0, facc1);
                        accum_2rows_g128(wv, xp + 512, xp + 768, s0, z0,
                                         s_gsum[(r_off + 2) * 8 + g0], s_gsum[(r_off + 3) * 8 + g0], facc2, facc3);
                        gr_asym_pin_f2(facc2, facc3);
                    }
                    if (has_next) wv = wv_next;
                }
                if (p == 0) {
                    __syncthreads();
                    load_chunk(1);
                    __syncthreads();
                }
            }
            auto reduce4_f = [](float& v) {
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
            };
            reduce4_f(facc0); reduce4_f(facc1);
            reduce4_f(facc2); reduce4_f(facc3);
            __syncthreads();
#else
            const uint32_t* const xp0 = sm.sx + r_off * 64 + kt_loc * 32 + k4;
            for (int p = 0; p < 8; ++p) {
                const uint4 wv = wp[0]; wp += 512u;
                (void)wv; (void)xp0;
                if (p + 1 < 8) { __syncthreads(); load_chunk(p + 1); __syncthreads(); }
            }
            __syncthreads();
            gr_asym_reduce4_f_pair_smem(facc0, facc1, sm.sf);
            gr_asym_reduce4_f_pair_smem(facc2, facc3, sm.sf);
#endif
            if (k4 == 0) {
                const int rslot = kt_loc * 16 + r16;
                sm.sr_f[r_off + 0][rslot] = facc0;
                sm.sr_f[r_off + 1][rslot] = facc1;
                sm.sr_f[r_off + 2][rslot] = facc2;
                sm.sr_f[r_off + 3][rslot] = facc3;
            }
            __syncthreads();
            if (tid < 16) {
                const int col = sub_g * 16 + tid;
                const float b_u4 = w_u4_bias[size_t(ks) * size_t(u4_rows) + size_t(col)];
                for (int ri = 0; ri < 8; ++ri) {
                    const int g_ri = row_base + ri;
                    if (g_ri < rows) {
                        const float dot_f = sm.sr_f[ri][tid] + sm.sr_f[ri][16 + tid];
                        partials[(size_t(g_ri) * 4u + size_t(ks)) * size_t(part_stride) + size_t(col)] =
                            (dot_f - b_u4) * sc_base[g_ri];
                    }
                }
            }
        }
    } else {
        const int k64 = n_in >> 6;
        const int k64_seg = k64 >> 2;
        const int kt64_beg = ks * k64_seg;
        const int k_sub16 = tid >> 4;
        const int tr = (tid >> 2) & 3;
        const int k4 = tid & 3;
        for (int ri = 0; ri < rows; ++ri) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            if constexpr (R == 8) {
                if (ri < row_base || ri >= row_base + 8) continue;
            }
#endif
            const uint32_t* xrow = seg_base + size_t(ri) * 512u;
            sm.sx[tid] = xrow[tid];
            sm.sx[256 + tid] = xrow[256 + tid];
            __syncthreads();
            uint32_t acc = 0u;
            if (tr < tail_rows) {
                for (int kt = k_sub16; kt < k64_seg; kt += 16) {
                    const uint4 wv = w_tail[(size_t(kt64_beg + kt) * size_t(tail_rows) + size_t(tr)) * 4u + size_t(k4)];
                    const uint32_t* xp0 = sm.sx + kt * 16 + k4;
                    gr_asym_dp_u8_u4(wv, xp0, acc);
                }
            }
            __syncthreads();
            gr_asym_reduce4_u_smem(acc, sm.su);
            if (k4 == 0) sm.sr_tail[tr * 16 + k_sub16] = acc;
            __syncthreads();
            if (tid < tail_rows) {
                uint32_t udot = 0u;
                for (int s = 0; s < 16; ++s) udot += sm.sr_tail[tid * 16 + s];
                const uint32_t t_sum = w_tail_bias[size_t(ks) * size_t(tail_rows) + size_t(tid)];
                const int32_t sdot = int32_t(udot - (t_sum << 7) - (uint32_t(xsum_base[ri]) << 7));
                partials[(size_t(ri) * 4u + size_t(ks)) * size_t(part_stride) + size_t(u4_rows + tid)] =
                    float(sdot) * (w_tail_scales[tid] * sc_base[ri]);
            }
            __syncthreads();
        }
    }
}
"""


# ============================================================================
# UnitTest Suite (Covers all 5 Ordered Requirements & Meaningful Subsets)
# ============================================================================

class WaveR14CGrDownR8TwoPassTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = SRC_HIP.read_text(encoding="utf-8")

    def test_01_r1_4mode_isolation_and_r8_2pass_constants(self) -> None:
        """{R1}: 4-mode preprocess, HIP R==8 2-pass 8 KiB constants, row_base, prefetch guard & MUSA isolation."""
        findings = [f for f in audit_r1_and_r2(self.src) if f.rule.startswith("R1_")]
        self.assertEqual(findings, [], "R1 violations:\n" + "\n".join(f"  {x.rule}: {x.detail}" for x in findings))

    def test_02_r2_convergent_war_and_branch_b_compat(self) -> None:
        """{R1, R2}: Convergent pass-switch & WAR barriers, Wave32 shuffle reduce & Branch B row_base compat."""
        findings = [f for f in audit_r1_and_r2(self.src) if f.rule.startswith("R2_")]
        self.assertEqual(findings, [], "R2 violations:\n" + "\n".join(f"  {x.rule}: {x.detail}" for x in findings))

    def test_03_r3_live_cpp20_256t_asan_ubsan_0ulp_parity(self) -> None:
        """{R1, R2, R3}: Live 256T ASan+UBSan 0-ULP parity across 25 HIP CCT/z-tile/sibling + 4 MUSA R==8 witnesses."""
        hdev, herrs = preprocess_mode(self.src, MODES["HIP_DEVICE"])
        self.assertEqual(herrs, [], f"HIP_DEVICE preprocess errors: {herrs}")
        h_findings = run_live_cpp20_256t_parity(hdev, profile="full_hip")
        self.assertEqual(h_findings, [], "R3 HIP live 256T violations:\n" + "\n".join(f"  {x.rule}: {x.detail}" for x in h_findings))

        mdev, merrs = preprocess_mode(self.src, MODES["MUSA_DEVICE"])
        self.assertEqual(merrs, [], f"MUSA_DEVICE preprocess errors: {merrs}")
        m_findings = run_live_cpp20_256t_parity(mdev, profile="musa_r8")
        self.assertEqual(m_findings, [], "R3 MUSA live 256T violations:\n" + "\n".join(f"  {x.rule}: {x.detail}" for x in m_findings))

    def test_04_r4_live_gfx1030_isa_hard_gates(self) -> None:
        """{R1, R2, R4}: Live gfx1030 ISA gates across 6 instantiations (<128/64 x 8/16/4>)."""
        findings, obs = audit_r4_live_gfx1030_isa(SRC_HIP)
        self.assertEqual(
            findings,
            [],
            f"R4 ISA gate violations (observed={obs}):\n" + "\n".join(f"  {x.rule}: {x.detail}" for x in findings),
        )

    def test_05_r5_adversarial_14_mutant_kill_matrix(self) -> None:
        """{R1..R5}: Clean fixture 0 false positives + 14/14 single-fault static & live-256T mutant kills."""
        # 1. Zero false positives on faithful clean fixture (static + live 256T!)
        self.assertEqual(audit_r1_and_r2(CLEAN_FIXTURE), [], "Clean fixture triggered false positive in R1/R2!")
        clean_hdev, clean_errs = preprocess_mode(CLEAN_FIXTURE, MODES["HIP_DEVICE"])
        self.assertEqual(clean_errs, [])
        self.assertEqual(
            run_live_cpp20_256t_parity(clean_hdev, profile="r8_mutant"),
            [],
            "Clean fixture failed live 256T parity!",
        )

        # 2. 8 static single-fault mutants
        static_mutants: List[Tuple[str, Callable[[str], str], str]] = [
            ("M01_MUSA_SMEM_LEAK",
             lambda s: s.replace("constexpr int kPasses = (R == 16) ? 8 : R;",
                                 "constexpr int kPasses = (R >= 8) ? 2 : R;"),
             "R1_MUSA_SMEM_LEAK"),
            ("M02_R8_STILL_8PASS",
             lambda s: s.replace("constexpr int kPasses = (R >= 8) ? 2 : 1;",
                                 "constexpr int kPasses = (R == 16) ? 2 : ((R == 8) ? 8 : 1);"),
             "R1_HIP_R8_CONSTEXPR_MISMATCH"),
            ("M03_DROP_ROW_BASE_Z",
             lambda s: s.replace("const int row_base = (R == 8) ? (int(blockIdx.z) * 8) : 0;",
                                 "const int row_base = 0;"),
             "R1_ROW_BASE_MISSING"),
            ("M04_DROP_PREFETCH_GUARD",
             lambda s: s.replace("const bool has_next = (p == 0 || step < 3);",
                                 "const bool has_next = true;"),
             "R1_PREFETCH_GUARD_MISSING"),
            ("M05_DROP_PASS_SWITCH_BARRIER",
             lambda s: s.replace("if (p == 0) {\n                    __syncthreads();\n                    load_chunk(1);",
                                 "if (p == 0) {\n                    load_chunk(1);"),
             "R2_PASS_BARRIER_BEFORE_LOAD1"),
            ("M06_DROP_WAR_BARRIER",
             lambda s: s.replace("reduce4_f(facc2); reduce4_f(facc3);\n            __syncthreads();",
                                 "reduce4_f(facc2); reduce4_f(facc3);"),
             "R2_WAR_BARRIER_MISSING"),
            ("M07_DROP_WAVE32_SHFL",
             lambda s: s.replace("v += __shfl_xor_sync(0xffffffffu, v, 1);\n                v += __shfl_xor_sync(0xffffffffu, v, 2);",
                                 "(void)v;"),
             "R2_NO_WAVE32_REDUCE"),
            ("M08_DROP_BRANCH_B_ROW_BASE",
             lambda s: s.replace("if (ri < row_base || ri >= row_base + 8) continue;",
                                 "/* row_base filter dropped */"),
             "R2_BRANCH_B_ROW_BASE_MISSING"),
        ]
        for name, mutate, exp_prefix in static_mutants:
            mutated = mutate(CLEAN_FIXTURE)
            self.assertNotEqual(mutated, CLEAN_FIXTURE, f"Static mutant {name} was a no-op!")
            rules = [x.rule for x in audit_r1_and_r2(mutated)]
            self.assertTrue(
                any(r.startswith(exp_prefix) for r in rules),
                f"Static mutant {name} ESCAPED! expected {exp_prefix!r}, got {rules}",
            )

        # 3. 6 live 256T ASan+UBSan runtime single-fault mutants
        live_mutants: List[Tuple[str, Callable[[str], str], Tuple[str, ...]]] = [
            ("M09_LIVE_256T_OOB_WEIGHT_PREFETCH",
             lambda s: s.replace("const bool has_next = (p == 0 || step < 3);",
                                 "const bool has_next = true;"),
             ("AddressSanitizer", "heap-buffer-overflow")),
            ("M10_LIVE_256T_WRONG_XP_STRIDE_64",
             lambda s: s.replace("accum_2rows_g128(wv, xp,       xp + 256,",
                                 "accum_2rows_g128(wv, xp,       xp + 64,"),
             ("VALUE_MISMATCH",)),
            ("M11_LIVE_256T_WRONG_GSUM_IDX",
             lambda s: s.replace("const int g0 = step * 2 + kt_loc;",
                                 "const int g0 = kt_loc;"),
             ("VALUE_MISMATCH",)),
            ("M12_LIVE_256T_DROP_EPILOGUE_ROW_BASE",
             lambda s: s.replace("const int g_ri = row_base + ri;\n                    if (g_ri < rows)",
                                 "const int g_ri = ri;\n                    if (g_ri < rows)"),
             ("SENTINEL_CORRUPT",)),
            ("M13_LIVE_256T_DROP_BRANCH_B_ROW_BASE",
             lambda s: s.replace("if (ri < row_base || ri >= row_base + 8) continue;",
                                 "/* dropped */"),
             ("SENTINEL_CORRUPT",)),
            ("M14_LIVE_256T_STALE_KGSUM_ELEMS_SMEM_OOB",
             lambda s: s.replace("constexpr int kGsumElems = R * kPassGroups;",
                                 "constexpr int kGsumElems = (R == 16) ? (R * kPassGroups) : kSegGroups;"),
             ("AddressSanitizer", "runtime error", "VALUE_MISMATCH")),
        ]
        for name, mutate, exp_substrings in live_mutants:
            mutated = mutate(CLEAN_FIXTURE)
            self.assertNotEqual(mutated, CLEAN_FIXTURE, f"Live mutant {name} was a no-op!")
            mhdev, _ = preprocess_mode(mutated, MODES["HIP_DEVICE"])
            res = run_live_cpp20_256t_parity(mhdev, profile="r8_mutant")
            self.assertTrue(res, f"Live mutant {name} ESCAPED 256T ASan+UBSan oracle!")
            joined = "\n".join(f"{x.rule}: {x.detail}" for x in res)
            self.assertTrue(
                any(sub in joined for sub in exp_substrings),
                f"Live mutant {name} failed for unexpected reason (wanted one of {exp_substrings}):\n{joined}",
            )


if __name__ == "__main__":
    unittest.main()
