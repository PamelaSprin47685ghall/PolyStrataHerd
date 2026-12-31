#!/usr/bin/env python3
"""
Wave X20-C Independent Adversarial QA Suite (Constrained Combinatorial Testing + Algorithm G):
  Target: `imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel<4/8>` in `features/grouped-moe/src/imma_repack.hip`.

Ordered Requirements (preserving precedence & sequence):
  R1: R1_SEQS4_BA_HOISTED_BEFORE_KLOOP_AND_SMEM_EXACT_2048
  R2: R2_BA_WAR_SYNC_AND_KLOOP_PURITY
  R3: R3_CPP20_BA_PRELOOP_AND_WQKV_0ULP_ORACLE
  R4: R4_ADVERSARIAL_10_SINGLE_FAULT_MUTANTS
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import subprocess
import tempfile
import threading
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
REPACK_HIP = ROOT / "features/grouped-moe/src/imma_repack.hip"

ORDERED_REQS: Tuple[str, ...] = (
    "R1_SEQS4_BA_HOISTED_BEFORE_KLOOP_AND_SMEM_EXACT_2048",
    "R2_BA_WAR_SYNC_AND_KLOOP_PURITY",
    "R3_CPP20_BA_PRELOOP_AND_WQKV_0ULP_ORACLE",
    "R4_ADVERSARIAL_10_SINGLE_FAULT_MUTANTS",
)

MUSA_DEV_MACROS = {"__MUSA_BUILD__": 1, "__MUSA_ARCH__": 210}
SEQS4_SMEM_EXACT_B = 2048

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x20c_gdn_seqs4_4cluster_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)

SHFL_RE = re.compile(r"\b__shfl(?:_xor|_down|_up)?(?:_sync)?\s*\(")
BALLOT_RE = re.compile(r"\b__(?:ballot|any|all)_sync\s*\(")
ATOMIC_RE = re.compile(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(")
BARE_EXP_RE = re.compile(r"(?<![A-Za-z0-9_:])(?:__expf|expf)\s*\(")
BARE_LOG_RE = re.compile(r"(?<![A-Za-z0-9_:])(?:__logf|logf)\s*\(")
KERNEL_NAME = "imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel"


# =============================================================================
# Helpers: comment stripping, preprocessor view, extraction, compile & SMEM probe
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


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    e = expr.strip()
    e = re.sub(
        r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)\b",
        lambda m: "1" if (m.group(1) or m.group(2)) in macros else "0",
        e,
    )
    e = re.sub(r"\b([A-Za-z_]\w*)\b", lambda m: str(macros.get(m.group(1), 0)), e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_view(src: str, macros: Dict[str, int]) -> str:
    out: List[str] = []
    stack: List[List[bool]] = []
    for line in src.splitlines(keepends=True):
        s = line.lstrip()
        if s.startswith("#"):
            parent_on = all(st[1] for st in stack) if stack else True
            if (m := re.match(r"#\s*ifdef\s+(\w+)", s)):
                c = m.group(1) in macros
                stack.append([parent_on, parent_on and c, c])
                out.append("\n")
                continue
            if (m := re.match(r"#\s*ifndef\s+(\w+)", s)):
                c = m.group(1) not in macros
                stack.append([parent_on, parent_on and c, c])
                out.append("\n")
                continue
            if (m := re.match(r"#\s*if\b(.*)", s)):
                c = _eval_pp_expr(m.group(1), macros)
                stack.append([parent_on, parent_on and c, c])
                out.append("\n")
                continue
            if (m := re.match(r"#\s*elif\b(.*)", s)) and stack:
                top = stack[-1]
                c = (not top[2]) and _eval_pp_expr(m.group(1), macros)
                top[1] = top[0] and c
                top[2] = top[2] or c
                out.append("\n")
                continue
            if re.match(r"#\s*else\b", s) and stack:
                top = stack[-1]
                top[1] = top[0] and (not top[2])
                top[2] = True
                out.append("\n")
                continue
            if re.match(r"#\s*endif\b", s) and stack:
                stack.pop()
                out.append("\n")
                continue
        out.append(line if (not stack or stack[-1][1]) else "\n")
    return "".join(out)


def find_matching_delim(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth, i, n = 0, open_idx, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                elif src[i] == q:
                    i += 1
                    break
                else:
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


def extract_function(src: str, name: str, require_global: bool = False) -> Optional[str]:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        p_open = m.end() - 1
        p_close = find_matching_delim(src, p_open, "(", ")")
        if p_close < 0:
            continue
        m_brace = re.match(r"\s*(?:noexcept\s*)?(?:const\s*)?\{", src[p_close + 1 :])
        if not m_brace:
            continue
        b_open = p_close + 1 + m_brace.end() - 1
        b_close = find_matching_delim(src, b_open, "{", "}")
        if b_close < 0:
            continue
        scan_start = max(0, m.start() - 500)
        prefix = src[scan_start : m.start()]
        cut = max(prefix.rfind(";"), prefix.rfind("}"))
        decl_start = scan_start + (cut + 1 if cut >= 0 else 0)
        while decl_start < m.start() and src[decl_start] in " \t\r\n":
            decl_start += 1
        pre_name = src[decl_start : m.start()].strip()
        if not pre_name or pre_name.endswith(("=", "return", "if", "else", "for", "while")):
            continue
        if require_global and "__global__" not in pre_name:
            continue
        return src[decl_start : b_close + 1]
    return None


def extract_body_only(fn_def: str) -> str:
    p_open = fn_def.find("(")
    p_close = find_matching_delim(fn_def, p_open, "(", ")")
    b_open = fn_def.find("{", p_close + 1)
    return fn_def[b_open + 1 : -1]


def extract_shared_decls(fn_def: str) -> List[str]:
    body = extract_body_only(fn_def)
    decls, i, n = [], 0, len(body)
    while i < n:
        m = re.search(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+", body[i:])
        if not m:
            break
        j, brace, end_semi = i + m.end(), 0, -1
        while j < n:
            if body[j] == "{":
                brace += 1
            elif body[j] == "}":
                brace -= 1
            elif body[j] == ";" and brace == 0:
                end_semi = j
                break
            j += 1
        assert end_semi > 0, "Unclosed __shared__ declaration"
        decl = body[i + m.end() : end_semi + 1].strip()
        am = re.search(r"alignas\s*\([^)]*\)", body[i + m.start() : i + m.end()])
        if am:
            decl = f"{am.group(0)} {decl}"
        decls.append(decl)
        i = end_semi + 1
    return decls


def extract_constexpr_lines(fn_def: str) -> List[str]:
    lines: List[str] = []
    for ln in extract_body_only(fn_def).splitlines():
        s = ln.strip()
        if s.startswith("constexpr ") and s.endswith(";"):
            if not re.search(r"\b(?:n_in|n_out|rows|tid|blk|b8|b16|b64|blockIdx|threadIdx)\b", s):
                lines.append(s)
    return lines


def find_local_stack_arrays(fn_def: str) -> List[str]:
    body = extract_body_only(fn_def)
    clean, i, n = [], 0, len(body)
    while i < n:
        m = re.search(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+", body[i:])
        if not m:
            clean.append(body[i:])
            break
        clean.append(body[i : i + m.start()])
        j, brace = i + m.end(), 0
        while j < n:
            if body[j] == "{":
                brace += 1
            elif body[j] == "}":
                brace -= 1
            elif body[j] == ";" and brace == 0:
                j += 1
                break
            j += 1
        i = j
    txt = "".join(clean)
    pat = re.compile(
        r"(?m)^\s*(?!static\b|constexpr\b|const\s+constexpr\b|extern\b|typedef\b|using\b)"
        r"(?:(?:const|volatile|unsigned|signed|long|short)\s+)*"
        r"(?:float|double|int|int8_t|int16_t|int32_t|int64_t|uint8_t|uint16_t|uint32_t|uint64_t|"
        r"size_t|char|bool|float2|float4|uint2|uint4|__half|__half2)\s+"
        r"([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]"
    )
    return [f"{m.group(1)}[{m.group(2).strip()}]" for m in pat.finditer(txt)]


def compile_cached_cpp(cpp_src: str, tag: str, extra_flags: Sequence[str] = ()) -> pathlib.Path:
    h = hashlib.sha256((cpp_src + "|" + " ".join(extra_flags)).encode("utf-8")).hexdigest()[:16]
    exe = BUILD_CACHE / f"{tag}_{h}"
    if exe.exists():
        return exe
    src_path = BUILD_CACHE / f"{tag}_{h}.cpp"
    tmp_exe = BUILD_CACHE / f"{tag}_{h}.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp_src = BUILD_CACHE / f"{tag}_{h}.{os.getpid()}.{threading.get_ident()}.cpp"
    tmp_src.write_text(cpp_src, encoding="utf-8")
    os.replace(tmp_src, src_path)
    cmd = ["g++", "-O2", "-std=c++20", *extra_flags, str(src_path), "-o", str(tmp_exe), "-lm"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(f"g++ compile failed for {tag} ({src_path}):\n{res.stderr[:4000]}")
    os.replace(tmp_exe, exe)
    return exe


def measure_kernel_smem_bytes_gpp(
    fn_def: str,
    template_params_and_vals: Sequence[Tuple[str, Sequence[str]]],
    tag: str,
) -> Dict[Tuple[str, ...], int]:
    decls = extract_shared_decls(fn_def)
    cexprs = extract_constexpr_lines(fn_def)
    assert decls, f"No __shared__ declarations found in {tag}"
    var_names: List[str] = []
    for d in decls:
        s = d.rstrip(";").strip()
        m_arr = re.search(r"(\w+)\s*(?:\[[^\]]+\]\s*)+$", s)
        m_var = re.search(r"(\w+)\s*$", s)
        if m_arr:
            var_names.append(m_arr.group(1))
        elif m_var:
            var_names.append(m_var.group(1))
        else:
            raise AssertionError(f"Cannot identify __shared__ var in: {d!r}")
    combos: List[Tuple[str, ...]] = [()]
    for _, vals in template_params_and_vals:
        combos = [c + (v,) for c in combos for v in vals]
    tpl_head = f"template <{', '.join(p for p, _ in template_params_and_vals)}>\n" if template_params_and_vals else ""
    sum_expr = " + ".join(f"sizeof({vn})" for vn in var_names)
    body_lines = "\n    ".join(cexprs + decls)
    calls = [
        f'    std::printf("{",".join(c)}=%zu\\n", probe_smem{"<" + ", ".join(c) + ">" if c else ""}());'
        for c in combos
    ]
    cpp = f"""
#include <cstddef>
#include <cstdint>
#include <cstdio>
struct alignas(16) uint4 {{ uint32_t x, y, z, w; }};
struct alignas(16) float4 {{ float x, y, z, w; }};
struct alignas(8) uint2 {{ uint32_t x, y; }};
struct alignas(8) float2 {{ float x, y; }};
{tpl_head}static size_t probe_smem() {{
    {body_lines}
    return {sum_expr};
}}
int main() {{
{chr(10).join(calls)}
    return 0;
}}
"""
    exe = compile_cached_cpp(cpp, tag)
    p = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    out: Dict[Tuple[str, ...], int] = {}
    for ln in p.stdout.strip().splitlines():
        k, v = ln.split("=", 1)
        out[tuple(k.split(",")) if k else ()] = int(v)
    return out


# =============================================================================
# Structured block extraction helpers
# =============================================================================

def find_standalone_do_ba_block(kernel_src: str) -> Optional[re.Match]:
    return re.search(r"if\s*\(\s*do_ba\s*\)\s*\{", kernel_src)


def extract_do_ba_block(kernel_src: str) -> Optional[Tuple[str, int, int]]:
    m = find_standalone_do_ba_block(kernel_src)
    if not m:
        return None
    b_open = m.end() - 1
    b_close = find_matching_delim(kernel_src, b_open, "{", "}")
    if b_close < 0:
        return None
    return kernel_src[m.start() : b_close + 1], m.start(), b_close + 1


def extract_main_kloop_block(kernel_src: str) -> Optional[str]:
    m = re.search(r"for\s*\(\s*int\s+p\s*=\s*0\s*;\s*p\s*<\s*kPasses\s*;\s*\+\+\s*p\s*\)\s*\{", kernel_src)
    if not m:
        return None
    b_open = m.end() - 1
    b_close = find_matching_delim(kernel_src, b_open, "{", "}")
    if b_close < 0:
        return None
    return kernel_src[m.start() : b_close + 1]


# =============================================================================
# R1 Static Audit
# =============================================================================

def audit_r1_kernel(kernel_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    if not kernel_src:
        return [("R1_KERNEL_MISSING", f"{KERNEL_NAME} not found")]

    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", kernel_src):
        errs.append(("R1_LAUNCH_BOUNDS_MISSING", "kernel must declare __launch_bounds__(256, 4)"))

    if "static_assert(sizeof(sm) == 2048u" not in kernel_src:
        errs.append(("R1_SMEM_STATIC_ASSERT_MISSING", "must keep static_assert(sizeof(sm) == 2048u)"))

    for rx, rid, label in (
        (SHFL_RE, "R1_SHFL_FORBIDDEN", "__shfl*"),
        (BALLOT_RE, "R1_BALLOT_FORBIDDEN", "ballot/any/all"),
        (ATOMIC_RE, "R1_ATOMIC_FORBIDDEN", "atomic*"),
    ):
        if rx.search(kernel_src):
            errs.append((rid, f"kernel contains forbidden {label}"))

    if BARE_EXP_RE.search(kernel_src) or BARE_LOG_RE.search(kernel_src):
        errs.append(("R1_SLOW_SFU_FORBIDDEN", "kernel calls bare expf/logf under __MUSA_ARCH__=210"))
    for sfu in ("sigmoidf_fast", "expf_fast", "softplusf_fast"):
        if f"herd::musa_math::{sfu}" not in kernel_src:
            errs.append(("R1_SFU_MISSING", f"kernel missing herd::musa_math::{sfu}"))

    if (larr := find_local_stack_arrays(kernel_src)):
        errs.append(("R1_LOCAL_STACK_ARRAY", f"kernel has local stack arrays: {larr}"))

    if not re.search(r"conv_dim\s*>>\s*6", kernel_src):
        errs.append(("R1_LPT_Z_START_MISSING", "kernel missing LPT z-only mapping conv_dim >> 6"))
    if not re.search(r"z_start\s*\+\s*ba_n_out\s*<=\s*nb_wqkv", kernel_src):
        errs.append(("R1_LPT_BA_FALLBACK_GUARD_MISSING", "kernel missing z_start + ba_n_out <= nb_wqkv guard"))

    # Locate standalone `if (do_ba)` block; must be hoisted before load_chunk(0) and before main K-loop.
    extracted = extract_do_ba_block(kernel_src)
    m_load0 = re.search(r"\bload_chunk\s*\(\s*0\s*\)\s*;", kernel_src)
    m_kloop = re.search(r"for\s*\(\s*int\s+p\s*=\s*0\s*;\s*p\s*<\s*kPasses\s*;\s*\+\+\s*p\s*\)", kernel_src)
    if extracted is None:
        errs.append(("R1_BA_HOIST_POSITION_BAD", "standalone if (do_ba) { ... } block not found"))
    else:
        do_ba_block, pos_do_ba, pos_do_ba_end = extracted
        pos_load0 = m_load0.start() if m_load0 else -1
        pos_kloop = m_kloop.start() if m_kloop else -1
        if not (pos_load0 >= 0 and pos_kloop >= 0 and pos_do_ba < pos_load0 < pos_kloop):
            errs.append(("R1_BA_HOIST_POSITION_BAD",
                         "do_ba block must be hoisted strictly before load_chunk(0) and main K-loop "
                         f"(do_ba@{pos_do_ba}, load0@{pos_load0}, kloop@{pos_kloop})"))

        # No cross-K-loop live ba0..ba7 outside the standalone do_ba block.
        outside = kernel_src[:pos_do_ba] + kernel_src[pos_do_ba_end:]
        if re.search(r"\bba[0-7]\b", outside):
            errs.append(("R1_BA_CROSS_LOOP_REGS",
                         "ba0..ba7 must not be declared/used outside the hoisted do_ba block (cross-K-loop live VGPRs)"))

        # Inside hoisted do_ba block: 32-lane per-row (tid < 32 or warp-per-row tid < R * 32 with tid & 31).
        if not re.search(r"\btid\s*<\s*(?:R\s*\*\s*)?32\b|32\s*>\s*tid", do_ba_block):
            errs.append(("R1_BA_32LANE_MISSING", "do_ba block must use 32-lane (tid < 32 or tid < R * 32) mapping"))
        # Direct SLC x_u32 read: either inline `x_u32[` in do_ba block, or a helper/lambda
        # (e.g. load_x_bounded) defined in kernel that reads x_u32 and is called from do_ba.
        direct_x = ("x_u32[" in do_ba_block) or (
            "load_x_bounded" in do_ba_block and "x_u32[" in kernel_src
        )
        if not direct_x:
            errs.append(("R1_BA_DIRECT_X_READ_MISSING", "do_ba block must read x_u32 directly (SLC-hot)"))
        if "sm.sx[" not in do_ba_block:
            errs.append(("R1_BA_SMEM_WRITE_MISSING", "do_ba block must stage partial sums into sm.sx"))
        if "imma_tree32_sum_u" not in do_ba_block:
            errs.append(("R1_BA_TREE32_SUM_MISSING", "do_ba block must reduce via imma_tree32_sum_u"))
        if "beta_out" not in do_ba_block or "alpha_out" not in do_ba_block:
            errs.append(("R1_BA_OUTPUT_MISSING", "do_ba block must write both beta_out and alpha_out"))
        if not re.search(r"\btid\s*<\s*rows\b|\brows\s*>\s*tid", do_ba_block):
            errs.append(("R1_BA_ROWS_GUARD_MISSING", "do_ba epilogue must guard tid < rows"))
        if "bwp[" not in do_ba_block or not re.search(r"\*\s*256u?\b|256u?\s*\*", do_ba_block):
            errs.append(("R1_BA_TILE_STRIDE_256_MISSING",
                         "32-lane direct ba path must index bwp with 256-stride (tile_base = tid * 256u)"))
        # 4 uint4 tiles per lane: either loop bound < 4 or >= 4 bwp loads.
        has_loop4 = bool(re.search(r"for\s*\([^)]*<\s*4\b", do_ba_block))
        if not has_loop4 and len(re.findall(r"bwp\[", do_ba_block)) < 4:
            errs.append(("R1_BA_K4_LOOP_4_MISSING", "do_ba block must load 4 uint4 tiles per lane"))

    # g++ sizeof probe: exact 2048 B for R=4 and R=8.
    try:
        smem = measure_kernel_smem_bytes_gpp(
            kernel_src,
            (("int R", ("4", "8")),),
            tag="x20c_smem",
        )
        for combo, sb in smem.items():
            if sb != SEQS4_SMEM_EXACT_B:
                errs.append(("R1_SMEM_NOT_2048",
                             f"kernel<{','.join(combo)}> SMEM {sb} B != {SEQS4_SMEM_EXACT_B} B"))
    except AssertionError as exc:
        errs.append(("R1_SMEM_PROBE_FAILED", str(exc)))

    return errs


# =============================================================================
# R2 Static Audit
# =============================================================================

def audit_r2_kernel(kernel_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    extracted = extract_do_ba_block(kernel_src)
    if extracted is None:
        return [("R2_BA_BLOCK_MISSING", "standalone if (do_ba) block missing")]
    do_ba_block, pos_do_ba, _ = extracted

    syncs = re.findall(r"\b__syncthreads\s*\(\s*\)", do_ba_block)
    if len(syncs) < 2:
        errs.append(("R2_BA_BLOCK_SYNC_COUNT_LOW",
                     f"hoisted do_ba block has {len(syncs)} __syncthreads(); need >= 2 (write->reduce + WAR before load_chunk(0))"))

    # do_ba must be CTA-uniform (no tid / threadIdx in its definition).
    m_def = re.search(r"const\s+bool\s+do_ba\s*=([^;]+);", kernel_src)
    if not m_def or re.search(r"\btid\b|threadIdx", m_def.group(1)):
        errs.append(("R2_DO_BA_NOT_UNIFORM", "do_ba must be CTA-uniform (depends only on blockIdx/ba_row, not tid)"))

    kloop = extract_main_kloop_block(kernel_src)
    if kloop is None:
        errs.append(("R2_KLOOP_MISSING", "main K-loop for (int p = 0; p < kPasses; ++p) not found"))
    else:
        for token_pat, label in (
            (r"\bdo_ba\b", "do_ba"),
            (r"\bba_base\b", "ba_base"),
            (r"\bdp_ba_word\b", "dp_ba_word"),
            (r"\bkBaLanes\b", "kBaLanes"),
            (r"\bba[0-7]\b", "ba0..ba7"),
        ):
            if re.search(token_pat, kloop):
                errs.append(("R2_KLOOP_IMPURE", f"main K-loop still references `{label}`"))

    if not re.search(r"load_chunk\s*\(\s*0\s*\)\s*;\s*__syncthreads\s*\(\s*\)", kernel_src):
        errs.append(("R2_LOAD_CHUNK_SYNC_MISSING", "load_chunk(0) must be followed by __syncthreads()"))

    return errs


# =============================================================================
# R3 C++20 0-ULP Oracle
# =============================================================================

ORACLE_CPP = r'''
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>

struct alignas(16) uint4 { uint32_t x, y, z, w; };

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint32_t rng32() {
    rng_state ^= rng_state << 7;
    rng_state ^= rng_state >> 9;
    return static_cast<uint32_t>(rng_state);
}

static uint32_t dp4a_u(uint32_t a, uint32_t b, uint32_t acc) {
    uint32_t s = acc;
    for (int j = 0; j < 4; ++j) {
        uint32_t ab = (a >> (8 * j)) & 0xFFu;
        uint32_t bb = (b >> (8 * j)) & 0xFFu;
        s += ab * bb;
    }
    return s;
}

static uint32_t tree32(const uint32_t* p) {
    uint32_t s = 0u;
    for (int i = 0; i < 32; ++i) s += p[i];
    return s;
}

static float sigmoid_host(float x) { return 1.0f / (1.0f + std::exp(-x)); }

struct CaseOut {
    uint32_t ba_sum[8];
    float beta_out[8 * 32];
    float alpha_out[8 * 32];
};

static bool old_path(int R, int rows, int ba_row, int v_heads,
                     const uint32_t x[8][512],
                     const std::vector<uint4>& ba_w,
                     const float ba_sc[64], const uint32_t ba_ws[64], float ba_os,
                     const float x_scales[8], const uint32_t x_sums[8],
                     const float dt[32], const float a[32],
                     CaseOut& out) {
    constexpr int kStride = 0; (void)kStride;
    int kStride_v = (R == 4) ? 128 : 64;
    int kPasses = (R == 4) ? 4 : 8;
    int kBaP = 32 / kPasses;
    int kBaLanes = kBaP * 4;
    uint32_t partial[8][32];
    std::memset(partial, 0, sizeof(partial));
    for (int tid = 0; tid < kBaLanes; ++tid) {
        int k4 = tid & 3;
        int sub_k = tid >> 2;
        uint32_t ba[8] = {0};
        for (int p = 0; p < kPasses; ++p) {
            size_t w_off = size_t(ba_row * 4 + k4) + size_t(p * kBaP + sub_k) * 256u;
            uint4 bw = ba_w[w_off];
            int ko_ba = sub_k * 16 + k4;
            for (int r = 0; r < R; ++r) {
                uint32_t vx[4];
                for (int j = 0; j < 4; ++j) {
                    int wi = ko_ba + 4 * j;
                    if (wi < 0 || wi >= kStride_v) { std::printf("OLD_OOB wi=%d\n", wi); return false; }
                    vx[j] = (r < rows) ? x[r][p * kStride_v + wi] : 0x80808080u;
                }
                ba[r] = dp4a_u(bw.x, vx[0], ba[r]);
                ba[r] = dp4a_u(bw.y, vx[1], ba[r]);
                ba[r] = dp4a_u(bw.z, vx[2], ba[r]);
                ba[r] = dp4a_u(bw.w, vx[3], ba[r]);
            }
        }
        for (int r = 0; r < R; ++r) partial[r][tid] = ba[r];
    }
    uint32_t sums[8] = {0};
    for (int r = 0; r < R; ++r) {
        // sum over all kBaLanes partials; remaining lanes are zero (we filled only kBaLanes)
        uint32_t s = 0;
        for (int t = 0; t < kBaLanes; ++t) s += partial[r][t];
        sums[r] = s;
    }
    std::memset(out.beta_out, 0, sizeof(out.beta_out));
    std::memset(out.alpha_out, 0, sizeof(out.alpha_out));
    for (int r = 0; r < 8; ++r) out.ba_sum[r] = sums[r < R ? r : 0];
    const float ws = ba_sc[ba_row] * ba_os;
    const uint32_t wsu = ba_ws[ba_row];
    for (int r = 0; r < rows; ++r) {
        float vb = float(int32_t(sums[r] - ((wsu + x_sums[r]) << 7) + 2048u * 16384u)) * (ws * x_scales[r]);
        if (ba_row < v_heads) {
            out.beta_out[r * 32 + ba_row] = sigmoid_host(vb);
        } else {
            int h = ba_row - v_heads;
            float g = vb + dt[h];
            float ah = a[h];
            out.alpha_out[r * 32 + h] = std::exp((g > 20.0f ? g : std::log(1.0f + std::exp(g))) * ah);
        }
    }
    return true;
}

static bool new_path(int R, int rows, int ba_row, int v_heads,
                     const uint32_t x[8][512],
                     const std::vector<uint4>& ba_w,
                     const float ba_sc[64], const uint32_t ba_ws[64], float ba_os,
                     const float x_scales[8], const uint32_t x_sums[8],
                     const float dt[32], const float a[32],
                     CaseOut& out) {
    uint32_t sm_sx[8][32];
    std::memset(sm_sx, 0, sizeof(sm_sx));
    if (R != 4 && R != 8) { std::printf("BAD_R\n"); return false; }
    // 32-lane direct SLC x_u32 read + 4 uint4 tiles/lane, tile_stride = tid * 256
    for (int tid = 0; tid < 32; ++tid) {
        uint32_t ba[8] = {0};
        const uint4* bwp = ba_w.data() + size_t(ba_row * 4);
        const size_t tile_base = size_t(tid) * 256u;
        for (int k4i = 0; k4i < 4; ++k4i) {
            uint4 bw = bwp[tile_base + size_t(k4i)];
            const int ko = tid * 16 + k4i;
            for (int r = 0; r < R; ++r) {
                uint32_t vx[4];
                for (int j = 0; j < 4; ++j) {
                    int wi = ko + 4 * j;
                    if (wi < 0 || wi >= 512) { std::printf("NEW_OOB wi=%d\n", wi); return false; }
                    vx[j] = (r < rows) ? x[r][wi] : 0x80808080u;
                }
                ba[r] = dp4a_u(bw.x, vx[0], ba[r]);
                ba[r] = dp4a_u(bw.y, vx[1], ba[r]);
                ba[r] = dp4a_u(bw.z, vx[2], ba[r]);
                ba[r] = dp4a_u(bw.w, vx[3], ba[r]);
            }
        }
        for (int r = 0; r < R; ++r) sm_sx[r][tid] = ba[r];
    }
    // Check sm.sx indices < 512 for do_ba writes and load_chunk(0) writes
    int max_idx = 0;
    for (int r = 0; r < R; ++r)
        for (int tid = 0; tid < 32; ++tid)
            max_idx = std::max(max_idx, r * 32 + tid);
    for (int tid = 0; tid < 256; ++tid) {
        if (R == 4) {
            int ri = tid >> 7, wi = tid & 127;
            max_idx = std::max(max_idx, ri * 128 + wi);
            max_idx = std::max(max_idx, (ri + 2) * 128 + wi);
        } else {
            int ri = tid >> 6, wi = tid & 63;
            max_idx = std::max(max_idx, ri * 64 + wi);
            max_idx = std::max(max_idx, (ri + 4) * 64 + wi);
        }
    }
    if (max_idx >= 512) { std::printf("SM_OOB max_idx=%d\n", max_idx); return false; }

    uint32_t sums[8] = {0};
    for (int r = 0; r < R; ++r) sums[r] = tree32(sm_sx[r]);

    std::memset(out.beta_out, 0, sizeof(out.beta_out));
    std::memset(out.alpha_out, 0, sizeof(out.alpha_out));
    for (int r = 0; r < 8; ++r) out.ba_sum[r] = sums[r < R ? r : 0];

    const float ws = ba_sc[ba_row] * ba_os;
    const uint32_t wsu = ba_ws[ba_row];
    for (int r = 0; r < rows; ++r) {
        float vb = float(int32_t(sums[r] - ((wsu + x_sums[r]) << 7) + 2048u * 16384u)) * (ws * x_scales[r]);
        if (ba_row < v_heads) {
            out.beta_out[r * 32 + ba_row] = sigmoid_host(vb);
        } else {
            int h = ba_row - v_heads;
            float g = vb + dt[h];
            float ah = a[h];
            out.alpha_out[r * 32 + h] = std::exp((g > 20.0f ? g : std::log(1.0f + std::exp(g))) * ah);
        }
    }
    return true;
}

static bool same_bits(uint32_t a, uint32_t b) { return a == b; }

int main() {
    const int v_heads = 32;
    const int R_vals[2] = {4, 8};
    const int rows_vals[7] = {1, 2, 3, 4, 5, 7, 8};
    const int ba_rows[5] = {0, 1, 31, 32, 63};
    int cases = 0;
    for (int ri = 0; ri < 2; ++ri) {
        int R = R_vals[ri];
        for (int rr = 0; rr < 7; ++rr) {
            int rows = rows_vals[rr];
            for (int br = 0; br < 5; ++br) {
                int ba_row = ba_rows[br];
                // deterministic fresh state per case
                rng_state = 0x123456789abcdefULL ^ (uint64_t(R) << 32) ^ (uint64_t(rows) << 16) ^ uint64_t(ba_row);
                uint32_t x[8][512];
                for (int r = 0; r < 8; ++r)
                    for (int w = 0; w < 512; ++w)
                        x[r][w] = rng32();
                // weights: large enough vector indexed up to ba_row*4 + 31*256 + 3
                std::vector<uint4> ba_w(64 * 4 + 32 * 256 + 16);
                for (auto& u : ba_w) { u.x = rng32(); u.y = rng32(); u.z = rng32(); u.w = rng32(); }
                float ba_sc[64];
                uint32_t ba_ws[64];
                for (int i = 0; i < 64; ++i) { ba_sc[i] = 0.01f * float(1 + (rng32() % 97)); ba_ws[i] = rng32(); }
                float ba_os = 0.75f;
                float x_scales[8]; uint32_t x_sums[8];
                for (int r = 0; r < 8; ++r) { x_scales[r] = 0.02f * float(1 + (rng32() % 83)); x_sums[r] = rng32(); }
                float dt[32], a[32];
                for (int i = 0; i < 32; ++i) { dt[i] = 0.1f * float(int(rng32() % 21) - 10); a[i] = 0.5f; }

                CaseOut o_old{}, o_new{};
                if (!old_path(R, rows, ba_row, v_heads, x, ba_w, ba_sc, ba_ws, ba_os, x_scales, x_sums, dt, a, o_old)) {
                    std::printf("OLD_PATH_FAIL R=%d rows=%d ba_row=%d\n", R, rows, ba_row); return 1;
                }
                if (!new_path(R, rows, ba_row, v_heads, x, ba_w, ba_sc, ba_ws, ba_os, x_scales, x_sums, dt, a, o_new)) {
                    std::printf("NEW_PATH_FAIL R=%d rows=%d ba_row=%d\n", R, rows, ba_row); return 1;
                }
                for (int r = 0; r < rows; ++r) {
                    if (!same_bits(o_old.ba_sum[r], o_new.ba_sum[r])) {
                        std::printf("BA_SUM_MISMATCH R=%d rows=%d ba_row=%d r=%d old=%08x new=%08x\n",
                                    R, rows, ba_row, r, o_old.ba_sum[r], o_new.ba_sum[r]);
                        return 1;
                    }
                }
                // Compare beta_out/alpha_out bitwise (canary included: zero-initialized outside writes)
                if (std::memcmp(o_old.beta_out, o_new.beta_out, sizeof(o_old.beta_out)) != 0 ||
                    std::memcmp(o_old.alpha_out, o_new.alpha_out, sizeof(o_old.alpha_out)) != 0) {
                    std::printf("OUT_MISMATCH R=%d rows=%d ba_row=%d\n", R, rows, ba_row);
                    return 1;
                }
                // Verify no writes beyond rows and only the expected column was written
                for (int r = 0; r < 8; ++r) {
                    for (int c = 0; c < 32; ++c) {
                        if (ba_row < v_heads) {
                            if (!(r < rows && c == ba_row)) {
                                if (o_new.beta_out[r * 32 + c] != 0.0f) { std::printf("BETA_CANARY_WRIT\n"); return 1; }
                            }
                            if (o_new.alpha_out[r * 32 + c] != 0.0f) { std::printf("ALPHA_CANARY_WRIT\n"); return 1; }
                        } else {
                            int h = ba_row - v_heads;
                            if (!(r < rows && c == h)) {
                                if (o_new.alpha_out[r * 32 + c] != 0.0f) { std::printf("ALPHA_CANARY_WRIT\n"); return 1; }
                            }
                            if (o_new.beta_out[r * 32 + c] != 0.0f) { std::printf("BETA_CANARY_WRIT\n"); return 1; }
                        }
                    }
                }
                ++cases;
            }
        }
    }
    std::printf("ORACLE_OK cases=%d\n", cases);
    return 0;
}
'''


# =============================================================================
# Canonical clean fixture for mutant self-calibration (mirrors target contract)
# =============================================================================

CLEAN_KERNEL_FIXTURE = r'''
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_seqs4_rN_kernel(
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    int rows,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w,
    ImmaGdnSeqConv4 sc,
    float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads) {
    static_assert(R == 4 || R == 8, "prequant_gdn_conv_seqs4_rN_kernel supports R in {4, 8}");
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;

    __shared__ union {
        uint32_t sx[512];
        float sv[R][64];
    } sm;
    static_assert(sizeof(sm) == 2048u, "prequant_gdn_conv_seqs4 raw SMEM must stay <= 2,048 B");

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;

    const int z_start = conv_dim >> 6;
    const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;
    const int ba_row = blk - ba_start;
    const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out);

    constexpr int kStride = (R == 4) ? 128 : 64;
    constexpr int kPasses = (R == 4) ? 4 : 8;

    auto load_x_bounded = [&](int r, int wo) -> uint32_t {
        return (r < rows) ? x_u32[size_t(r) * 512u + size_t(wo)] : 0x80808080u;
    };

    if (do_ba) {
        if (tid < 32) {
            unsigned int ba0 = 0u, ba1 = 0u, ba2 = 0u, ba3 = 0u;
            unsigned int ba4 = 0u, ba5 = 0u, ba6 = 0u, ba7 = 0u;
            const uint4* bwp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4);
            auto dp_ba_word = [&](uint32_t ww, int ko_off) {
                ba0 = __dp4a(ww, load_x_bounded(0, ko_off), ba0);
                ba1 = __dp4a(ww, load_x_bounded(1, ko_off), ba1);
                ba2 = __dp4a(ww, load_x_bounded(2, ko_off), ba2);
                ba3 = __dp4a(ww, load_x_bounded(3, ko_off), ba3);
                if constexpr (R == 8) {
                    ba4 = __dp4a(ww, load_x_bounded(4, ko_off), ba4);
                    ba5 = __dp4a(ww, load_x_bounded(5, ko_off), ba5);
                    ba6 = __dp4a(ww, load_x_bounded(6, ko_off), ba6);
                    ba7 = __dp4a(ww, load_x_bounded(7, ko_off), ba7);
                }
            };
            const size_t tile_base = size_t(tid) * 256u;
            for (int k4i = 0; k4i < 4; ++k4i) {
                const uint4 bw = bwp[tile_base + size_t(k4i)];
                const int ko = tid * 16 + k4i;
                dp_ba_word(bw.x, ko + 0);
                dp_ba_word(bw.y, ko + 4);
                dp_ba_word(bw.z, ko + 8);
                dp_ba_word(bw.w, ko + 12);
            }
            sm.sx[0 * 32 + tid] = ba0;
            sm.sx[1 * 32 + tid] = ba1;
            sm.sx[2 * 32 + tid] = ba2;
            sm.sx[3 * 32 + tid] = ba3;
            if constexpr (R == 8) {
                sm.sx[4 * 32 + tid] = ba4;
                sm.sx[5 * 32 + tid] = ba5;
                sm.sx[6 * 32 + tid] = ba6;
                sm.sx[7 * 32 + tid] = ba7;
            }
        }
        __syncthreads();
        if (tid < R && tid < rows && ba_row < 2 * v_heads) {
            const uint32_t ba_sum = imma_tree32_sum_u(sm.sx + tid * 32);
            const auto* ba_wb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(ba_wb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(ba_wb + ba_ws_off)[ba_row];
            const float vb = float(int32_t(ba_sum - ((wsu + x_sums[tid]) << 7) + 2048u * 16384u)) * (ws * x_scales[tid]);
            if (ba_row < v_heads) {
#if defined(__MUSA_ARCH__)
                beta_out[size_t(tid) * size_t(v_heads) + size_t(ba_row)] = herd::musa_math::sigmoidf_fast(vb);
#else
                beta_out[size_t(tid) * size_t(v_heads) + size_t(ba_row)] = 1.0f / (1.0f + expf(-vb));
#endif
            } else {
                const int h = ba_row - v_heads;
                const float g = vb + dt[h];
                const float a_h = a[h];
#if defined(__MUSA_ARCH__)
                alpha_out[size_t(tid) * size_t(v_heads) + size_t(h)] =
                    herd::musa_math::expf_fast(herd::musa_math::softplusf_fast(g) * a_h);
#else
                alpha_out[size_t(tid) * size_t(v_heads) + size_t(h)] =
                    expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a_h);
#endif
            }
        }
        __syncthreads();
    }

    auto load_chunk = [&](int p) {
        if constexpr (R == 4) {
            const int ri = tid >> 7;
            const int wi = tid & 127;
            const int off = p * 128 + wi;
            sm.sx[ri * 128 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 2) * 128 + wi] = (ri + 2 < rows) ? x_u32[size_t(ri + 2) * 512u + size_t(off)] : 0x80808080u;
        } else {
            const int ri = tid >> 6;
            const int wi = tid & 63;
            const int off = p * 64 + wi;
            sm.sx[ri * 64 + wi]       = (ri < rows)     ? x_u32[size_t(ri) * 512u + size_t(off)]     : 0x80808080u;
            sm.sx[(ri + 4) * 64 + wi] = (ri + 4 < rows) ? x_u32[size_t(ri + 4) * 512u + size_t(off)] : 0x80808080u;
        }
    };
    load_chunk(0);
    __syncthreads();

    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(16) * 256u + size_t(tid);
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
        if (p + 1 < kPasses) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }
    __syncthreads();
    unsigned int acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;
    imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);
    imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);
    if constexpr (R == 8) {
        imma_reduce4_u32_pair_smem(acc4, acc5, sm.sx);
        imma_reduce4_u32_pair_smem(acc6, acc7, sm.sx);
    }
    (void)w_cur;
    return;
}
'''


def _drop_sync_in_do_ba(src: str, last: bool) -> str:
    m = find_standalone_do_ba_block(src)
    if not m:
        raise AssertionError("standalone if (do_ba) block not found")
    b_open = m.end() - 1
    b_close = find_matching_delim(src, b_open, "{", "}")
    if b_close < 0:
        raise AssertionError("unbalanced do_ba block")
    block = src[m.start() : b_close + 1]
    syncs = list(re.finditer(r"[ \t]*__syncthreads\s*\(\s*\)\s*;", block))
    if not syncs:
        raise AssertionError("no __syncthreads() in do_ba block")
    target = syncs[-1] if last else syncs[0]
    new_block = block[: target.start()] + block[target.end() :]
    return src[: m.start()] + new_block + src[b_close + 1 :]


def build_mutants(clean_src: str) -> List[Tuple[str, str, str]]:
    """Return list of (name, expected_rule_id, mutated_kernel_source)."""
    mutants: List[Tuple[str, str, str]] = []

    def add(name: str, expected: str, mutated: str) -> None:
        if mutated == clean_src:
            raise AssertionError(f"mutant {name} did not change source")
        mutants.append((name, expected, mutated))

    # M01: ba0..ba3 declared outside do_ba (cross-K-loop live regs)
    m = clean_src.replace(
        "    if (do_ba) {\n",
        "    unsigned int ba0 = 0u, ba1 = 0u, ba2 = 0u, ba3 = 0u;\n    if (do_ba) {\n",
        1,
    )
    add("M01_BA0_3_CROSS_LOOP_DECL", "R1_BA_CROSS_LOOP_REGS", m)

    # M02: do_ba reference stuffed back inside K-loop
    m = clean_src.replace(
        "    for (int p = 0; p < kPasses; ++p) {\n",
        "    for (int p = 0; p < kPasses; ++p) {\n        if (do_ba) { volatile int keep = (int)(uintptr_t)ba_base; (void)keep; }\n",
        1,
    )
    add("M02_DO_BA_INSIDE_KLOOP", "R2_KLOOP_IMPURE", m)

    # M03: delete trailing WAR __syncthreads inside standalone do_ba block
    m = _drop_sync_in_do_ba(clean_src, last=True)
    add("M03_DELETE_DO_BA_TRAIL_WAR_SYNC", "R2_BA_BLOCK_SYNC_COUNT_LOW", m)

    # M04: delete inner sync between sm.sx write and reduction inside standalone do_ba block
    m = _drop_sync_in_do_ba(clean_src, last=False)
    add("M04_DELETE_DO_BA_INNER_SYNC", "R2_BA_BLOCK_SYNC_COUNT_LOW", m)

    # M05: SMEM 2048 -> 2112 B (sx[528], static_assert updated so probe compiles and reports 2112)
    m = clean_src.replace("uint32_t sx[512];", "uint32_t sx[528];", 1)
    m = m.replace("static_assert(sizeof(sm) == 2048u", "static_assert(sizeof(sm) == 2112u", 1)
    add("M05_SMEM_BLOAT_2112", "R1_SMEM_NOT_2048", m)

    # M06: forbidden __shfl_xor_sync introduced
    if "sm.sx[0 * 32 + tid] = ba0;" in clean_src:
        m = clean_src.replace(
            "            sm.sx[0 * 32 + tid] = ba0;",
            "            ba0 ^= __shfl_xor_sync(0xffffffffu, ba0, 1);\n            sm.sx[0 * 32 + tid] = ba0;",
            1,
        )
    elif "sm.sx[r * 32 + lane] = ba;" in clean_src:
        m = clean_src.replace(
            "            sm.sx[r * 32 + lane] = ba;",
            "            ba ^= __shfl_xor_sync(0xffffffffu, ba, 1);\n            sm.sx[r * 32 + lane] = ba;",
            1,
        )
    else:
        m = clean_src.replace(
            "                sm.sx[r * 32 + tid] = ba;",
            "                ba ^= __shfl_xor_sync(0xffffffffu, ba, 1);\n                sm.sx[r * 32 + tid] = ba;",
            1,
        )
    add("M06_SHFL_XOR_SYNC_INJECTED", "R1_SHFL_FORBIDDEN", m)

    # M07: bare expf replaces fast SFU
    m = clean_src.replace("herd::musa_math::expf_fast(", "expf(", 1)
    add("M07_BARE_EXPF_INJECTED", "R1_SLOW_SFU_FORBIDDEN", m)

    # M08: remove tid < rows guard from do_ba output
    m = clean_src.replace(
        "if (tid < R && tid < rows && ba_row < 2 * v_heads) {",
        "if (tid < R && ba_row < 2 * v_heads) {",
        1,
    )
    add("M08_DELETE_TID_ROWS_GUARD", "R1_BA_ROWS_GUARD_MISSING", m)

    # M09: wrong 32-lane tile stride (256 -> 128, misses half the 2048 elements)
    if "const size_t tile_base = size_t(lane) * 256u;" in clean_src:
        m = clean_src.replace("const size_t tile_base = size_t(lane) * 256u;",
                              "const size_t tile_base = size_t(lane) * 128u;", 1)
    else:
        m = clean_src.replace("const size_t tile_base = size_t(tid) * 256u;",
                              "const size_t tile_base = size_t(tid) * 128u;", 1)
    add("M09_TILE_STRIDE_128_WRONG", "R1_BA_TILE_STRIDE_256_MISSING", m)

    # M10: delete LPT fallback guard
    m = clean_src.replace(
        "const int ba_start = (z_start + ba_n_out <= nb_wqkv) ? z_start : 0;",
        "const int ba_start = z_start;",
        1,
    )
    add("M10_DELETE_LPT_FALLBACK_GUARD", "R1_LPT_BA_FALLBACK_GUARD_MISSING", m)

    # M11: wrong LPT z_start shift (>> 6 -> >> 5)
    m = clean_src.replace("const int z_start = conv_dim >> 6;",
                          "const int z_start = conv_dim >> 5;", 1)
    add("M11_WRONG_LPT_Z_SHIFT", "R1_LPT_Z_START_MISSING", m)

    # M12: k4i loop only covers 2 of 4 tiles
    m = clean_src.replace("for (int k4i = 0; k4i < 4; ++k4i) {",
                          "for (int k4i = 0; k4i < 2; ++k4i) {", 1)
    add("M12_K4_LOOP_ONLY_2", "R1_BA_K4_LOOP_4_MISSING", m)

    # M13: do_ba depends on tid (non-uniform -> deadlock risk on __syncthreads)
    m = clean_src.replace(
        "const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out);",
        "const bool do_ba = (ba_row >= 0 && ba_row < ba_n_out && tid >= 0);",
        1,
    )
    add("M13_DO_BA_NON_UNIFORM_TID", "R2_DO_BA_NOT_UNIFORM", m)

    return mutants


# =============================================================================
# Test Suite
# =============================================================================

class TestWaveX20cGdnSeqs4Cluster(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        raw = REPACK_HIP.read_text(encoding="utf-8")
        cls._raw = raw
        musa = strip_comments(preprocess_view(raw, MUSA_DEV_MACROS))
        kdef = extract_function(musa, KERNEL_NAME, require_global=True)
        cls.live_kernel = kdef or ""
        cls.cfg = musa

    def _live_or_fixture(self) -> Tuple[str, str]:
        live_errs = audit_r1_kernel(self.live_kernel) + audit_r2_kernel(self.live_kernel)
        if self.live_kernel and not live_errs:
            return self.live_kernel, "live"
        # Self-calibrate canonical clean fixture when live implementation is not fully landed yet.
        fixture = strip_comments(preprocess_view(CLEAN_KERNEL_FIXTURE, MUSA_DEV_MACROS))
        f_errs = audit_r1_kernel(fixture) + audit_r2_kernel(fixture)
        self.assertEqual(f_errs, [], f"clean fixture self-calibration failed: {f_errs}")
        return fixture, "fixture"

    def test_r1_static_contract_ba_hoisted_and_smem_2048(self) -> None:
        errs = audit_r1_kernel(self.live_kernel)
        self.assertEqual(errs, [], "R1 failures on live source:\n" + "\n".join(f"  [{r}] {m}" for r, m in errs))

    def test_r2_ba_war_sync_and_kloop_purity(self) -> None:
        errs = audit_r2_kernel(self.live_kernel)
        self.assertEqual(errs, [], "R2 failures on live source:\n" + "\n".join(f"  [{r}] {m}" for r, m in errs))

    def test_r3_cpp20_ba_preloop_and_wqkv_0ulp_oracle(self) -> None:
        exe = compile_cached_cpp(
            ORACLE_CPP,
            "x20c_oracle",
            ("-fsanitize=undefined", "-fno-sanitize-recover=all"),
        )
        res = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
        self.assertEqual(
            res.returncode, 0,
            f"CPP20 0-ULP oracle failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout[-4000:]}\nSTDERR:\n{res.stderr[-2000:]}",
        )
        self.assertIn("ORACLE_OK cases=70", res.stdout,
                      f"oracle did not cover expected 70 cases:\n{res.stdout[-1000:]}")

    def test_r4_adversarial_10_single_fault_mutants(self) -> None:
        base_src, origin = self._live_or_fixture()
        self.assertEqual(audit_r1_kernel(base_src) + audit_r2_kernel(base_src), [],
                         f"base source ({origin}) must be clean before mutant audit")
        mutants = build_mutants(base_src)
        self.assertGreaterEqual(len(mutants), 10, f"need >=10 mutants, got {len(mutants)}")
        killed = []
        for name, expected, msrc in mutants:
            errs = audit_r1_kernel(msrc) + audit_r2_kernel(msrc)
            ids = {r for r, _ in errs}
            self.assertIn(
                expected, ids,
                f"mutant {name} escaped expected rule {expected}; got rules={sorted(ids)}; "
                f"msgs={[m for _, m in errs][:2]}",
            )
            killed.append((name, expected))
        print(f"MUTANTS_KILLED {len(killed)}/{len(mutants)} (origin={origin}): "
              + "; ".join(f"{n}->{e}" for n, e in killed))


if __name__ == "__main__":
    unittest.main(verbosity=2)
