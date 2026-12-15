#!/usr/bin/env python3
"""Adversarial TDD test suite for Wave CDM-15C:
  - R1: 30L GDN `imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel` 193 -> 192 CTA full-wave
        (eliminate 1-CTA tail wave by piggybacking 64-row U8 beta_alpha onto z-only CTAs
         with Warp-0 serial single-uint4 consumption & 5-step __shfl_xor_sync reduction).
  - R2: `imma_u8_eh_concat_compact_4096_body` 1-pass 16-explicit-scalar-register refactor
        (er/hr 3->1 global reads, w_enorm/wh 2->1 global reads; zero float4, zero local arrays,
         strict 0-ULP stride-256 fmaf order and left-associative `(v * inv) * w`).
  - R3: Meta-QA (2 heterogeneous Goldens, 16 single-fault mutants killed by exact rule_id)
        + `--elf-json <path>` MTGPU ELF `.note` verifier (<=48 VGPR, 0 priv, 0 atom, <=3072B SMEM).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

GDN_R2_KERNEL = "imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel"
GDN_R2_LAUNCHER = "imma_mixed2_u4u8_prequant_gdn_conv_r2"
EH_BODY = "imma_u8_eh_concat_compact_4096_body"
EH_WRAPPERS = (
    "imma_u8_eh_concat_compact_4096_kernel",
    "imma_u8_eh_concat_compact_4096_dptrs_kernel",
    "imma_u8_eh_concat_compact_4096_ptrs_kernel",
)
ELF_TARGET_KERNELS = (GDN_R2_KERNEL,) + EH_WRAPPERS

SMEM_UNKNOWN_SENTINEL = 999_999
ELF_MAX_VGPR = 48
ELF_MAX_SMEM = 3072


@dataclass(frozen=True)
class FuncSpan:
    name: str
    header: str
    params: str
    body: str
    start: int
    end: int


def strip_cpp_comments(src: str, blank_strings: bool = False) -> str:
    """Strip C/C++ comments (and optionally string/char literal interiors) preserving newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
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
                if ch == "\\" and i + 1 < n:
                    if not blank_strings:
                        out.append(src[i : i + 2])
                    elif src[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                    continue
                if ch == q:
                    out.append(ch)
                    i += 1
                    break
                if ch == "\n":
                    out.append("\n")
                elif not blank_strings:
                    out.append(ch)
                i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def find_matching_delim(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(src)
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


def extract_function(clean_src: str, func_name: str) -> Optional[FuncSpan]:
    """Extract exact function definition (header, params, body) for `func_name`."""
    pat = re.compile(rf"(?<![\w~]){re.escape(func_name)}\s*\(")
    for m in pat.finditer(clean_src):
        # Reject member calls like obj.func( or ptr->func(
        pre = clean_src[max(0, m.start() - 4) : m.start()]
        if re.search(r"(?:\.|->|::)\s*$", pre):
            continue
        open_p = clean_src.find("(", m.start())
        close_p = find_matching_delim(clean_src, open_p, "(", ")")
        if close_p < 0:
            continue
        tail = clean_src[close_p + 1 :]
        m_brace = re.match(r"^(?:\s*(?:const|noexcept|override|final))*\s*\{", tail)
        if not m_brace:
            continue
        open_b = close_p + 1 + m_brace.end() - 1
        close_b = find_matching_delim(clean_src, open_b, "{", "}")
        if close_b < 0:
            continue
        # Walk backwards up to 8 lines for return type / __global__ / __launch_bounds__
        line_start = clean_src.rfind("\n", 0, m.start())
        hdr_start = line_start + 1 if line_start >= 0 else 0
        for _ in range(6):
            prev_nl = clean_src.rfind("\n", 0, max(0, hdr_start - 1))
            cand_start = prev_nl + 1 if prev_nl >= 0 else 0
            line_txt = clean_src[cand_start:hdr_start].strip()
            if not line_txt or line_txt.endswith((";", "{", "}")) or line_txt.startswith("#"):
                break
            hdr_start = cand_start
        header = clean_src[hdr_start : open_p].strip()
        # Reject call-sites disguised before a brace (e.g. `if (func(x)) {`)
        if re.search(r"\b(?:if|while|for|switch|return|else)\b", header):
            continue
        return FuncSpan(
            name=func_name,
            header=header,
            params=clean_src[open_p + 1 : close_p],
            body=clean_src[open_b + 1 : close_b],
            start=hdr_start,
            end=close_b + 1,
        )
    return None


# ---------------------------------------------------------------------------
# Fail-closed LP64 static __shared__ memory analyzer
# ---------------------------------------------------------------------------

_LP64_TYPE_LAYOUT: Dict[str, Tuple[int, int]] = {
    "bool": (1, 1),
    "char": (1, 1),
    "signed char": (1, 1),
    "unsigned char": (1, 1),
    "int8_t": (1, 1),
    "uint8_t": (1, 1),
    "short": (2, 2),
    "unsigned short": (2, 2),
    "int16_t": (2, 2),
    "uint16_t": (2, 2),
    "__half": (2, 2),
    "half": (2, 2),
    "int": (4, 4),
    "signed": (4, 4),
    "signed int": (4, 4),
    "unsigned": (4, 4),
    "unsigned int": (4, 4),
    "int32_t": (4, 4),
    "uint32_t": (4, 4),
    "float": (4, 4),
    "__half2": (4, 4),
    "half2": (4, 4),
    "long": (8, 8),
    "unsigned long": (8, 8),
    "long long": (8, 8),
    "unsigned long long": (8, 8),
    "int64_t": (8, 8),
    "uint64_t": (8, 8),
    "size_t": (8, 8),
    "uintptr_t": (8, 8),
    "double": (8, 8),
    "float2": (8, 8),
    "uint2": (8, 8),
    "int2": (8, 8),
    "float4": (16, 16),
    "uint4": (16, 16),
    "int4": (16, 16),
}


def _align_up(val: int, align: int) -> int:
    if align <= 1:
        return val
    return (val + align - 1) // align * align


def _extract_int_consts(body: str) -> Dict[str, int]:
    consts: Dict[str, int] = {}
    for m in re.finditer(
        r"\b(?:static\s+)?(?:constexpr|const)\s+(?:unsigned\s+|signed\s+)?(?:int|size_t|uint32_t|int32_t)\s+(\w+)\s*=\s*([^;]+);",
        body,
    ):
        name = m.group(1)
        expr = m.group(2).strip()
        val = _eval_const_expr(expr, consts)
        if val is not None:
            consts[name] = val
    return consts


def _eval_const_expr(expr: str, consts: Dict[str, int]) -> Optional[int]:
    e = expr.strip()
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    e = re.sub(r"\b0x([0-9a-fA-F]+)[uUlL]+\b", r"0x\1", e)

    def repl_ident(m: re.Match[str]) -> str:
        ident = m.group(0)
        if ident in consts:
            return str(consts[ident])
        return ident

    e_sub = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, e)
    # Only allow integer arithmetic tokens
    if not re.fullmatch(r"[\d\s\+\-\*/\(\)<>xXa-fA-F&|]+", e_sub):
        return None
    # Convert C `/` to integer `//`
    e_py = re.sub(r"(?<!/)/(?!/)", "//", e_sub)
    try:
        v = eval(e_py, {"__builtins__": {}}, {})  # noqa: S307
        if isinstance(v, int) and v >= 0:
            return v
    except Exception:
        return None
    return None


def _type_size_align(type_str: str) -> Optional[Tuple[int, int]]:
    t = re.sub(r"\b(?:const|volatile|__restrict__|restrict|__shared__|static)\b", " ", type_str)
    t = " ".join(t.split()).strip()
    if "*" in t:
        return (8, 8)
    return _LP64_TYPE_LAYOUT.get(t)


def _parse_field_decl(decl: str, consts: Dict[str, int]) -> Tuple[int, int]:
    """Parse one member or standalone declaration -> (size_bytes, align_bytes). Fail-closed."""
    d = decl.strip().rstrip(";").strip()
    if not d:
        return (0, 1)
    # Strip initializer `= ...`
    eq_idx = d.find("=")
    if eq_idx >= 0:
        d = d[:eq_idx].strip()
    # Handle comma-separated declarators sharing base type (e.g. `float a[4], b[8]`)
    parts = [p.strip() for p in d.split(",") if p.strip()]
    if not parts:
        return (0, 1)
    first = parts[0]
    m = re.match(r"^(.*?)(\**\s*\w+(?:\s*\[[^\]]+\])*)$", first)
    if not m:
        return (SMEM_UNKNOWN_SENTINEL, 8)
    base_type = m.group(1).strip()
    decls = [m.group(2).strip()] + parts[1:]

    total = 0
    max_align = 1
    for item in decls:
        ptr_stars = "*" if "*" in item else ""
        sa = _type_size_align((base_type + " " + ptr_stars).strip())
        if sa is None:
            return (SMEM_UNKNOWN_SENTINEL, 8)
        elem_sz, elem_al = sa
        dims = re.findall(r"\[([^\]]+)\]", item)
        count = 1
        for dim_expr in dims:
            dv = _eval_const_expr(dim_expr, consts)
            if dv is None or dv <= 0:
                return (SMEM_UNKNOWN_SENTINEL, 8)
            count *= dv
        total = _align_up(total, elem_al) + elem_sz * count
        max_align = max(max_align, elem_al)
    return (total, max_align)


def _parse_aggregate(kind: str, inner: str, consts: Dict[str, int]) -> Tuple[int, int]:
    """Compute LP64 (size, align) of a struct or union body. Fail-closed."""
    offset = 0
    max_sz = 0
    max_al = 1
    for stmt in inner.split(";"):
        s = stmt.strip()
        if not s:
            continue
        if re.match(r"^(?:struct|union)\b", s):
            return (SMEM_UNKNOWN_SENTINEL, 8)
        sz, al = _parse_field_decl(s, consts)
        if sz >= SMEM_UNKNOWN_SENTINEL:
            return (SMEM_UNKNOWN_SENTINEL, 8)
        max_al = max(max_al, al)
        if kind == "union":
            max_sz = max(max_sz, sz)
        else:
            offset = _align_up(offset, al) + sz
    raw = max_sz if kind == "union" else offset
    return (_align_up(raw, max_al), max_al)


def analyze_static_smem(body: str) -> Tuple[int, List[Tuple[str, int]]]:
    """LP64 fail-closed static __shared__ memory parser. Expects comment-stripped body."""
    consts = _extract_int_consts(body)
    total = 0
    items: List[Tuple[str, int]] = []
    pos = 0
    pat = re.compile(r"\b__shared__\b")
    while True:
        m = pat.search(body, pos)
        if not m:
            break
        cur = m.end()
        while cur < len(body) and body[cur].isspace():
            cur += 1
        # Check for `union` or `struct`
        m_agg = re.match(r"(union|struct)\b(?:\s+\w+)?\s*\{", body[cur:])
        if m_agg:
            kind = m_agg.group(1)
            open_b = cur + m_agg.end() - 1
            close_b = find_matching_delim(body, open_b, "{", "}")
            if close_b < 0:
                return (SMEM_UNKNOWN_SENTINEL, [("unclosed_aggregate", SMEM_UNKNOWN_SENTINEL)])
            inner = body[open_b + 1 : close_b]
            semi = body.find(";", close_b + 1)
            if semi < 0:
                return (SMEM_UNKNOWN_SENTINEL, [("missing_semi", SMEM_UNKNOWN_SENTINEL)])
            tail = body[close_b + 1 : semi].strip()
            sz, al = _parse_aggregate(kind, inner, consts)
            if sz >= SMEM_UNKNOWN_SENTINEL:
                return (SMEM_UNKNOWN_SENTINEL, [(f"{kind} {tail}", SMEM_UNKNOWN_SENTINEL)])
            dims = re.findall(r"\[([^\]]+)\]", tail)
            cnt = 1
            for dim_expr in dims:
                dv = _eval_const_expr(dim_expr, consts)
                if dv is None or dv <= 0:
                    return (SMEM_UNKNOWN_SENTINEL, [(f"{kind} {tail}", SMEM_UNKNOWN_SENTINEL)])
                cnt *= dv
            var_sz = sz * cnt
            total = _align_up(total, al) + var_sz
            items.append((f"{kind} {tail}", var_sz))
            pos = semi + 1
            continue
        semi = body.find(";", cur)
        if semi < 0:
            return (SMEM_UNKNOWN_SENTINEL, [("missing_semi", SMEM_UNKNOWN_SENTINEL)])
        decl = body[cur:semi].strip()
        sz, al = _parse_field_decl(decl, consts)
        if sz >= SMEM_UNKNOWN_SENTINEL:
            return (SMEM_UNKNOWN_SENTINEL, [(decl, SMEM_UNKNOWN_SENTINEL)])
        total = _align_up(total, al) + sz
        items.append((decl, sz))
        pos = semi + 1
    return (total, items)


# ---------------------------------------------------------------------------
# Hardware hygiene helpers (MTGPU mp_21)
# ---------------------------------------------------------------------------

_RE_ATOMIC = re.compile(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(")
_RE_SHFL_DOWN = re.compile(r"\b__shfl_down(?:_sync)?\s*\(")


def find_signed_dp4a(body: str) -> List[str]:
    """Detect signed `__dp4a(int, int, int)` invocations (13.9x software expansion on mp_21)."""
    hits: List[str] = []
    # Collect names declared as signed int/int32_t (excluding unsigned/uint32_t)
    signed_vars = set()
    for m in re.finditer(r"(?<![A-Za-z0-9_])(?:int|int32_t)\s+(\w+)", body):
        prefix = body[max(0, m.start() - 12) : m.start()]
        if re.search(r"\bunsigned\s*$", prefix):
            continue
        signed_vars.add(m.group(1))
    for m in re.finditer(r"\b__dp4a\s*\(", body):
        open_p = m.end() - 1
        close_p = find_matching_delim(body, open_p, "(", ")")
        if close_p < 0:
            continue
        args = body[open_p + 1 : close_p]
        if re.search(r"\b(?:int|int32_t)\s*\(|static_cast\s*<\s*(?:int|int32_t)\s*>", args):
            hits.append(f"signed cast in __dp4a({args.strip()})")
            continue
        for tok in [a.strip() for a in args.split(",")]:
            if tok in signed_vars:
                hits.append(f"signed var `{tok}` in __dp4a({args.strip()})")
                break
    return hits


# ---------------------------------------------------------------------------
# R1 Auditor: 30L GDN proj_conv_r2 193 -> 192 CTA full wave
# ---------------------------------------------------------------------------

def _extract_balanced_if_blocks(body: str, cond_pat: str) -> List[str]:
    blocks: List[str] = []
    for m in re.finditer(r"\bif\s*\(", body):
        open_p = m.end() - 1
        close_p = find_matching_delim(body, open_p, "(", ")")
        if close_p < 0:
            continue
        cond = body[open_p + 1 : close_p]
        if not re.search(cond_pat, cond):
            continue
        rest = body[close_p + 1 :]
        m_b = re.match(r"\s*\{", rest)
        if not m_b:
            continue
        open_b = close_p + 1 + m_b.end() - 1
        close_b = find_matching_delim(body, open_b, "{", "}")
        if close_b > open_b:
            blocks.append(body[open_b + 1 : close_b])
    return blocks


def audit_r1_gdn_192cta(src: str) -> List[Tuple[str, str]]:
    """Audit Wave CDM-15C R1 (193 -> 192 CTA full-wave GDN proj_conv_r2)."""
    errs: List[Tuple[str, str]] = []
    clean = strip_cpp_comments(src, blank_strings=True)

    kfn = extract_function(clean, GDN_R2_KERNEL)
    lfn = extract_function(clean, GDN_R2_LAUNCHER)
    if kfn is None or lfn is None:
        errs.append(("R1_SYMBOLS_MISSING", f"Missing {GDN_R2_KERNEL} or {GDN_R2_LAUNCHER}"))
        return errs

    kb = kfn.body
    lb = lfn.body

    # 1) Launcher grid must be unsigned(nb_wqkv) (strictly NO +1 tail CTA)
    m_launch = re.search(
        rf"{re.escape(GDN_R2_KERNEL)}\s*<<<\s*([^,>]+),\s*([^,>]+)",
        lb,
    )
    if not m_launch:
        errs.append(("R1_LAUNCHER_GRID_NOT_NB_WQKV", f"{GDN_R2_LAUNCHER} does not launch {GDN_R2_KERNEL}"))
    else:
        grid_expr = m_launch.group(1).strip()
        if "nb_wqkv" not in grid_expr or re.search(r"\+\s*1\b", grid_expr):
            errs.append(
                (
                    "R1_LAUNCHER_GRID_NOT_NB_WQKV",
                    f"Launch grid `{grid_expr}` must be exact `nb_wqkv` (192 CTA full wave, no +1 tail)",
                )
            )
        block_expr = m_launch.group(2).strip()
        if not re.search(r"\b256\b", block_expr):
            errs.append(("R1_LAUNCHER_GRID_NOT_NB_WQKV", f"Block size `{block_expr}` must be 256"))

    # 2) Launcher guard: nb_wqkv >= ba.n_out
    has_ba_guard = bool(
        re.search(r"\bnb_wqkv\s*<\s*ba\.n_out\b", lb)
        or re.search(r"\bba\.n_out\s*>\s*nb_wqkv\b", lb)
        or re.search(r"\bnb_wqkv\s*>=\s*ba\.n_out\b", lb)
        or re.search(r"\bba\.n_out\s*<=\s*nb_wqkv\b", lb)
    )
    if not has_ba_guard:
        errs.append(
            (
                "R1_LAUNCHER_MISSING_BA_GUARD",
                f"{GDN_R2_LAUNCHER} must verify `nb_wqkv >= ba.n_out` before launching 192-CTA piggyback",
            )
        )

    # 3) Kernel must eliminate legacy 193-CTA `is_ba` isolated CTA branch
    if (
        re.search(r"\bis_ba\b", kb)
        or re.search(r"\b(?:raw_blk|blk|blockIdx\.x)\s*>\s*nb_wqkv\b", kb)
        or re.search(r"\bblk\s*==\s*nb_wqkv\b", kb)
        or re.search(r"raw_blk\s*==\s*0\s*\?\s*nb_wqkv\b", kb)
    ):
        errs.append(
            (
                "R1_KERNEL_STILL_193_IS_BA",
                "Kernel still contains 193-CTA isolated `is_ba` / `raw_blk > nb_wqkv` tail branch",
            )
        )

    # 4) Kernel z-only piggyback mapping + fallback when z-only < ba_n_out + >= nb_wqkv guard
    has_oob_ge = bool(
        re.search(r"\b(?:blk|raw_blk|b64|int\s*\(\s*blockIdx\.x\s*\)|blockIdx\.x)\s*>=\s*nb_wqkv\b", kb)
    )
    has_z_start = bool(re.search(r"\bconv_dim\s*>>\s*6\b|\bconv_dim\s*/\s*64\b", kb))
    has_z_cap_check = bool(
        re.search(r"(?:nb_wqkv\s*-\s*\w+|z_blocks|n_z_blocks|n_z)\s*>=\s*ba_n_out\b", kb)
        or re.search(r"\w+\s*\+\s*ba_n_out\s*<=\s*nb_wqkv\b", kb)
        or re.search(r"ba_n_out\s*<=\s*(?:nb_wqkv\s*-\s*\w+|z_blocks|n_z_blocks|n_z)\b", kb)
    )
    has_ba_row_var = bool(re.search(r"\bba_row\b|\bb_row\b|\bpiggy_row\b", kb))
    if not (has_oob_ge and has_z_start and has_z_cap_check and has_ba_row_var):
        missing = []
        if not has_oob_ge:
            missing.append("blk >= nb_wqkv early return")
        if not has_z_start:
            missing.append("z-only start `conv_dim >> 6` (or `/ 64`)")
        if not has_z_cap_check:
            missing.append("fallback capacity check `nb_wqkv - z_start >= ba_n_out`")
        if not has_ba_row_var:
            missing.append("piggyback `ba_row` mapping")
        errs.append(("R1_KERNEL_BA_PIGGYBACK_MAPPING", "Missing: " + ", ".join(missing)))

    # 5) Warp-0 serial single-uint4 consumption & 5-step __shfl_xor_sync reduction
    warp0_blocks = _extract_balanced_if_blocks(kb, r"\btid\s*<\s*32\b")
    ba_warp0_text = "\n".join(warp0_blocks)

    # 5a) Double-uint4 check inside Warp-0 ba path (prevents spilling past 48 VGPR 4-Cluster cliff)
    if ba_warp0_text:
        ba_uint4_val_decls = re.findall(r"\buint4(?!\s*\*)\s+(\w+)\b", ba_warp0_text)
        if len(ba_uint4_val_decls) >= 2:
            errs.append(
                (
                    "R1_KERNEL_BA_DOUBLE_UINT4_REG",
                    f"Warp-0 ba path declares {len(ba_uint4_val_decls)} live uint4 value regs "
                    f"({ba_uint4_val_decls}); keep <= 1 live uint4 to protect 48-VGPR 4-Cluster cliff",
                )
            )

    # 5b) Verify ba_base is consumed inside Warp-0 (tid < 32), with EITHER:
    #   (A) legacy 5-step __shfl_xor_sync [16, 8, 4, 2, 1] + tid == 0 write inside Warp-0, OR
    #   (B) Wave X2 0-shfl `if (do_ba)` block: tid < 32 writes sm.sx -> convergent __syncthreads()
    #       -> tid == 0 calls imma_tree32_sum_u(sm.sx) + U8 compensation (16384) + beta_out/alpha_out write.
    has_ba_in_warp0 = bool(ba_warp0_text and ("ba_base" in ba_warp0_text or "__dp4a" in ba_warp0_text))
    missing_shfl_steps = [
        d for d in (16, 8, 4, 2, 1)
        if not re.search(rf"__shfl_xor_sync\s*\([^,]+,[^,]+,\s*{d}\s*\)", ba_warp0_text)
    ]
    has_tid0_write_w0 = bool(
        re.search(r"\btid\s*==\s*0\b", ba_warp0_text)
        and "beta_out" in ba_warp0_text
        and "alpha_out" in ba_warp0_text
        and "16384" in ba_warp0_text
        and ("20.0f" in ba_warp0_text or "softplusf_fast" in ba_warp0_text)
    )
    do_ba_blocks = _extract_balanced_if_blocks(kb, r"\bdo_ba\b")
    do_ba_text = "\n".join(do_ba_blocks)
    has_zero_shfl_ba = bool(
        do_ba_text
        and "imma_tree32_sum_u" in do_ba_text
        and "__syncthreads()" in do_ba_text
        and re.search(r"\btid\s*==\s*0\b", do_ba_text)
        and "beta_out" in do_ba_text
        and "alpha_out" in do_ba_text
        and "16384" in do_ba_text
        and ("20.0f" in do_ba_text or "softplusf_fast" in do_ba_text)
    )
    ok_reduce_and_write = (not missing_shfl_steps and has_tid0_write_w0) or has_zero_shfl_ba
    if not has_ba_in_warp0 or not ok_reduce_and_write:
        why = []
        if not has_ba_in_warp0:
            why.append("ba U8 dot product must run inside Warp-0 (`tid < 32`) reusing `sm.sx`")
        if not ok_reduce_and_write:
            if missing_shfl_steps:
                why.append(f"missing 5-step __shfl_xor_sync distances {missing_shfl_steps} in Warp-0 (and no 0-shfl `imma_tree32_sum_u` in `if (do_ba)`)")
            if not has_tid0_write_w0:
                why.append("missing `tid == 0` U8 compensation (16384) + beta_out/alpha_out (20.0f/softplusf_fast) write")
        errs.append(("R1_KERNEL_BA_WARP0_SERIAL_AND_SHFL", "; ".join(why)))

    # 5c) Union aliasing safety: Warp-0 ba __dp4a over sm.sx MUST happen before first sm.sv write
    m_sv_write = re.search(r"\bsm\.sv\s*\[[^\]]+\]\s*\[[^\]]+\]\s*=", kb)
    if m_sv_write is not None and has_ba_in_warp0:
        before_sv = kb[: m_sv_write.start()]
        w0_before_sv = "\n".join(_extract_balanced_if_blocks(before_sv, r"\btid\s*<\s*32\b"))
        if not (w0_before_sv and "__dp4a" in w0_before_sv and "sm.sx" in w0_before_sv):
            errs.append(
                (
                    "R1_KERNEL_BA_AFTER_SV_CLOBBER",
                    "Warp-0 ba `__dp4a` reading `sm.sx` must execute BEFORE `sm.sv` union overwrite",
                )
            )

    # 6) Launch bounds, static SMEM <= 2048 B (+0 B), 0 atomic, 0 __shfl_down, 0 signed __dp4a
    hw_issues: List[str] = []
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", kfn.header):
        hw_issues.append("missing __launch_bounds__(256, 4)")
    smem_bytes, smem_items = analyze_static_smem(kb)
    if smem_bytes > 2048:
        hw_issues.append(f"static SMEM {smem_bytes} B > 2048 B budget ({smem_items})")
    if _RE_ATOMIC.search(kb):
        hw_issues.append("forbidden atomic* instruction")
    if _RE_SHFL_DOWN.search(kb):
        hw_issues.append("forbidden __shfl_down[_sync]")
    signed_hits = find_signed_dp4a(kb)
    if signed_hits:
        hw_issues.append("forbidden signed __dp4a: " + ", ".join(signed_hits))
    if hw_issues:
        errs.append(("R1_KERNEL_SMEM_OR_HW_HYGIENE", "; ".join(hw_issues)))

    return errs


# ---------------------------------------------------------------------------
# R2 Auditor: eh_concat_compact_4096_body 16-scalar 1-pass refactor
# ---------------------------------------------------------------------------

def _split_eh_phases(body: str) -> Optional[Tuple[str, str, str]]:
    """Split eh_concat body into Phase 1 (load+SSE), Phase 2 (norm+amax), Phase 3 (quant+pack)."""
    rsqrt_matches = list(re.finditer(r"\brsqrtf\s*\(", body))
    if len(rsqrt_matches) < 2:
        return None
    # End of second rsqrtf statement (`;`)
    semi1 = body.find(";", rsqrt_matches[-1].end())
    if semi1 < 0:
        return None
    m_amax = re.search(r"\bu8_block_max_256_shfl\s*\(", body[semi1 + 1 :])
    if not m_amax:
        return None
    amax_pos = semi1 + 1 + m_amax.end()
    semi2 = body.find(";", amax_pos)
    if semi2 < 0:
        return None
    return (body[: semi1 + 1], body[semi1 + 1 : semi2 + 1], body[semi2 + 1 :])


def audit_r2_eh_concat_1pass(src: str) -> List[Tuple[str, str]]:
    """Audit Wave CDM-15C R2 (`imma_u8_eh_concat_compact_4096_body` 16-scalar 1-pass)."""
    errs: List[Tuple[str, str]] = []
    clean = strip_cpp_comments(src, blank_strings=True)

    bfn = extract_function(clean, EH_BODY)
    wfns = {name: extract_function(clean, name) for name in EH_WRAPPERS}
    if bfn is None or any(v is None for v in wfns.values()):
        missing = [n for n, v in [(EH_BODY, bfn), *wfns.items()] if v is None]
        errs.append(("R2_SYMBOLS_MISSING", f"Missing definitions: {missing}"))
        return errs

    bb = bfn.body

    # 1) Strictly forbid float4 (preserves odd 4B-aligned gap = 137 + t * 53 contract)
    combined_for_f4 = bb + "\n" + "\n".join(w.body for w in wfns.values() if w is not None)
    if re.search(r"\bfloat4\b", combined_for_f4):
        errs.append(
            (
                "R2_FORBIDDEN_FLOAT4",
                "Forbidden `float4` vectorization detected; `hr` can be 4B-only aligned (odd gap = 137 + t*53)",
            )
        )

    # 2) Strictly forbid non-__shared__ local arrays (prevents MTGPU LMEM priv > 0)
    local_arr_hits: List[str] = []
    for line in bb.splitlines():
        if "__shared__" in line:
            continue
        if re.search(
            r"\b(?:float|double|int|unsigned|uint32_t|int32_t|uint8_t|__half)\s+\w+\s*\[[^\]]+\]",
            line,
        ):
            local_arr_hits.append(line.strip())
        if re.search(r"\bstd::array\s*<", line):
            local_arr_hits.append(line.strip())
    if local_arr_hits:
        errs.append(
            (
                "R2_FORBIDDEN_LOCAL_ARRAY",
                f"Forbidden local array (causes MTGPU LMEM priv > 0): {local_arr_hits[0]}",
            )
        )

    # 3) 1-pass global reads (er/hr read ONLY in Phase 1; w_enorm/wh read in <=1 phase, NEVER Phase 3)
    #    and >= 16 explicit scalar float registers holding the 8 e + 8 h elements.
    phases = _split_eh_phases(bb)
    if phases is None:
        errs.append(("R2_NOT_16_SCALARS_1PASS", "Cannot locate 2x rsqrtf and u8_block_max_256_shfl phase anchors"))
    else:
        p1, p2, p3 = phases
        onepass_issues: List[str] = []
        # Find any helper lambdas that read er/hr/w_enorm/wh so lambda-call rereads are also caught
        er_hr_lambdas = set()
        w_lambdas = set()
        for m in re.finditer(r"\bauto\s+(\w+)\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*\{", bb):
            open_b = m.end() - 1
            close_b = find_matching_delim(bb, open_b, "{", "}")
            if close_b > open_b:
                lbody = bb[open_b + 1 : close_b]
                if re.search(r"\b(?:er|hr)\s*\[", lbody):
                    er_hr_lambdas.add(m.group(1))
                if re.search(r"\b(?:w_enorm|wh)\s*\[", lbody):
                    w_lambdas.add(m.group(1))

        # er / hr must be read in Phase 1 and NEVER in Phase 2 or Phase 3
        if not (re.search(r"\ber\s*\[", p1) and re.search(r"\bhr\s*\[", p1)):
            onepass_issues.append("Phase 1 must load `er[...]` and `hr[...]`")
        if re.search(r"\b(?:er|hr)\s*\[", p2):
            onepass_issues.append("Phase 2 re-reads `er[...]` or `hr[...]` (violates 1-pass)")
        if re.search(r"\b(?:er|hr)\s*\[", p3):
            onepass_issues.append("Phase 3 re-reads `er[...]` or `hr[...]` (violates 1-pass)")
        for lname in er_hr_lambdas:
            if re.search(rf"\b{re.escape(lname)}\s*\(", p2) or re.search(rf"\b{re.escape(lname)}\s*\(", p3):
                onepass_issues.append(f"Lambda `{lname}` reading er/hr called in Phase 2/3")

        # w_enorm / wh must be read in exactly ONE of Phase 1 or Phase 2, and NEVER in Phase 3
        w_in_p1 = bool(re.search(r"\b(?:w_enorm|wh)\s*\[", p1))
        w_in_p2 = bool(re.search(r"\b(?:w_enorm|wh)\s*\[", p2))
        w_in_p3 = bool(re.search(r"\b(?:w_enorm|wh)\s*\[", p3))
        if not (w_in_p1 or w_in_p2):
            onepass_issues.append("Neither Phase 1 nor Phase 2 loads `w_enorm`/`wh`")
        if w_in_p1 and w_in_p2:
            onepass_issues.append("`w_enorm`/`wh` read in BOTH Phase 1 and Phase 2 (2-pass weights)")
        if w_in_p3:
            onepass_issues.append("Phase 3 re-reads `w_enorm[...]` or `wh[...]` (violates 1-pass weights)")
        for lname in w_lambdas:
            if re.search(rf"\b{re.escape(lname)}\s*\(", p3):
                onepass_issues.append(f"Lambda `{lname}` reading w_enorm/wh called in Phase 3")

        # Count explicit non-shared scalar float declarations (handles single-line & multi-line decls)
        scalar_floats: List[str] = []
        # Remove lambda bodies so lambda params/locals don't inflate payload scalar count
        bb_no_lambdas = re.sub(
            r"\bauto\s+\w+\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*\{[^{}]*\}",
            "",
            bb,
        )
        for m_fl in re.finditer(r"(?<![A-Za-z0-9_])(?:const\s+)?float\s+([^;{}]+);", bb_no_lambdas):
            pre_ctx = bb_no_lambdas[max(0, m_fl.start() - 24) : m_fl.start()]
            if "__shared__" in pre_ctx or re.search(r"for\s*\(\s*$", pre_ctx):
                continue
            decl_list = m_fl.group(1)
            if decl_list.lstrip().startswith("*"):
                continue
            depth = 0
            cur: List[str] = []
            parts: List[str] = []
            for ch in decl_list:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                if ch == "," and depth == 0:
                    parts.append("".join(cur))
                    cur = []
                else:
                    cur.append(ch)
            if cur:
                parts.append("".join(cur))
            for part in parts:
                lhs = part.split("=")[0].strip()
                if "*" in lhs or "[" in lhs:
                    continue
                m_name = re.match(r"^(\w+)$", lhs)
                if m_name:
                    scalar_floats.append(m_name.group(1))
        # Exclude obvious control scalars (sse, ssh, inv_e, inv_h, am, row_amax, scale, inv)
        control = {"sse", "ssh", "inv_e", "inv_h", "am", "row_amax", "scale", "inv"}
        payload_scalars = [n for n in scalar_floats if n not in control]
        if len(payload_scalars) < 16:
            onepass_issues.append(
                f"Expected >= 16 explicit scalar float registers (8 e + 8 h), found {len(payload_scalars)}"
            )
        # Also reject loops over `d < 2048` reading er/hr (cannot populate 16 distinct scalars without array)
        if re.search(r"for\s*\([^)]*2048[^)]*\)[^{]*\{[^}]*\b(?:er|hr)\s*\[", p1):
            onepass_issues.append("Phase 1 uses loop over 2048 to read er/hr instead of 16 explicit scalars")

        if onepass_issues:
            errs.append(("R2_NOT_16_SCALARS_1PASS", "; ".join(onepass_issues)))

    # 4) Stride-256 fmaf order (offsets 0..7 * 256) and left-associative `(v * inv) * w`
    order_issues: List[str] = []
    if "fmaf" not in bb:
        order_issues.append("missing `fmaf` for 0-ULP SSE accumulation")
    # Verify all 8 stride-256 offsets appear (either `tid + k * 256` or literal `tid + 256`..`tid + 1792`)
    expected_offs = [k * 256 for k in range(1, 8)]
    found_offs = 0
    for k, off in enumerate(expected_offs, start=1):
        if re.search(rf"\btid\s*\+\s*(?:{off}\b|{k}\s*\*\s*256\b|256\s*\*\s*{k}\b)", bb):
            found_offs += 1
    if found_offs < 7:
        order_issues.append(
            f"missing explicit stride-256 offsets (tid + 256 .. tid + 1792); found {found_offs}/7"
        )
    # Reject right-associative `x * (inv_e * w)` or `(inv_e * w) * x` which breaks 0-ULP rounding
    if (
        re.search(
            r"\(\s*(?:inv_[eh]\s*\*\s*(?:w_enorm|wh|we\d*|w_e\d*|w_h\d*)\b|(?:w_enorm|wh)\s*\[[^\]]+\]\s*\*\s*inv_[eh]|(?:we\d*|w_e\d*|w_h\d*)\s*\*\s*inv_[eh])\b",
            bb,
        )
        or re.search(r"=\s*inv_[eh]\s*\*\s*(?:w_enorm|wh)\s*\[", bb)
        or re.search(r"=\s*(?:w_enorm|wh)\s*\[[^\]]+\]\s*\*\s*inv_[eh]\b", bb)
    ):
        order_issues.append("right-associative `inv * w` breaks 0-ULP left-associative `(v * inv) * w`")
    if order_issues:
        errs.append(("R2_STRIDE256_ORDER_AND_ASSOC", "; ".join(order_issues)))

    # 5) Pack, zero-row, SMEM <= 64 B, 0 atomic, 0 __shfl_down, wrapper launch bounds
    hyg_issues: List[str] = []
    smem_b, smem_items = analyze_static_smem(bb)
    if smem_b > 64:
        hyg_issues.append(f"static SMEM {smem_b} B > 64 B budget ({smem_items})")
    if _RE_ATOMIC.search(bb):
        hyg_issues.append("forbidden atomic*")
    if _RE_SHFL_DOWN.search(bb):
        hyg_issues.append("forbidden __shfl_down[_sync]")
    if not re.search(r"__shfl_xor_sync\s*\([^,]+,[^,]+,\s*1\s*\)", bb):
        hyg_issues.append("missing __shfl_xor_sync(..., 1)")
    if not re.search(r"__shfl_xor_sync\s*\([^,]+,[^,]+,\s*2\s*\)", bb):
        hyg_issues.append("missing __shfl_xor_sync(..., 2)")
    if not (re.search(r"<<\s*8\b", bb) and re.search(r"<<\s*16\b", bb)):
        hyg_issues.append("missing little-endian <<8 / <<16 byte pack")
    if not (
        re.search(r"0x80808080[uU]?", bb)
        or (re.search(r"\b128[uU]?\b", bb) and re.search(r"row_amax\s*>\s*0\.0f", bb))
    ):
        hyg_issues.append("missing zero-row 128u / 0x80808080u contract")
    for wname, wfn in wfns.items():
        if wfn is None:
            continue
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", wfn.header):
            hyg_issues.append(f"{wname} missing __launch_bounds__(256, 4)")
        if EH_BODY not in wfn.body:
            hyg_issues.append(f"{wname} does not delegate to {EH_BODY}")
    if hyg_issues:
        errs.append(("R2_PACK_ZERO_AND_HW_HYGIENE", "; ".join(hyg_issues)))

    return errs


# ---------------------------------------------------------------------------
# R3 ELF `.note` JSON verifier (`--elf-json <path>`)
# ---------------------------------------------------------------------------

def _pick_metric(entry: Dict[str, Any], keys: Sequence[str]) -> Optional[int]:
    for k in keys:
        if k in entry and entry[k] is not None:
            try:
                return int(entry[k])
            except (TypeError, ValueError):
                return None
    return None


def _normalize_elf_records(data: Any) -> Dict[str, Dict[str, Any]]:
    records: Dict[str, Dict[str, Any]] = {}
    if isinstance(data, dict):
        if "kernels" in data and isinstance(data["kernels"], (dict, list)):
            return _normalize_elf_records(data["kernels"])
        for k, v in data.items():
            if isinstance(v, dict):
                records[str(k)] = v
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                name = item.get("name") or item.get(".name") or item.get("symbol")
                if name:
                    records[str(name)] = item
    return records


def audit_elf_json(data: Any) -> List[Tuple[str, str]]:
    """Verify MTGPU ELF `.note` metrics for all 4 CDM-15C target kernels (fail-closed)."""
    errs: List[Tuple[str, str]] = []
    recs = _normalize_elf_records(data)
    for target in ELF_TARGET_KERNELS:
        matched_key = None
        for k in recs:
            if target in k:
                matched_key = k
                break
        if matched_key is None:
            errs.append(("R3_ELF_KERNEL_MISSING", f"Target kernel `{target}` missing from ELF JSON"))
            continue
        entry = recs[matched_key]
        vgpr = _pick_metric(entry, (".temp_reg_count", "temp_reg_count", "vgpr", "v"))
        priv = _pick_metric(entry, (".private_memory_size", "private_memory_size", "priv", "pr"))
        atom = _pick_metric(entry, (".global_atomic_count", "global_atomic_count", "atom", "at"))
        smem = _pick_metric(entry, (".shared_memory_size", "shared_memory_size", "smem", "sm"))
        if vgpr is None or priv is None or atom is None or smem is None:
            errs.append(("R3_ELF_METRIC_MISSING", f"`{target}` missing required ELF fields: {entry}"))
            continue
        if vgpr > ELF_MAX_VGPR:
            errs.append(("R3_ELF_VGPR_OVER_48", f"`{target}` vgpr={vgpr} > {ELF_MAX_VGPR} (broke 4-Cluster cliff)"))
        if priv != 0:
            errs.append(("R3_ELF_PRIV_NONZERO", f"`{target}` priv={priv} != 0 (LMEM spill forbidden)"))
        if atom != 0:
            errs.append(("R3_ELF_ATOM_NONZERO", f"`{target}` atom={atom} != 0 (atomic forbidden)"))
        if smem > ELF_MAX_SMEM:
            errs.append(("R3_ELF_SMEM_OVER_3072", f"`{target}` smem={smem} > {ELF_MAX_SMEM} B"))
    return errs


# ---------------------------------------------------------------------------
# Compiled C++17 256-lane 0-ULP Oracles (R1 & R2) + Negative Controls
# ---------------------------------------------------------------------------

def _compile_and_run_cpp(src_code: str, tag: str) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory(prefix=f"cdm15c_{tag}_") as tmp:
        cpp_path = Path(tmp) / f"{tag}.cpp"
        bin_path = Path(tmp) / f"{tag}.bin"
        cpp_path.write_text(src_code, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-O2", "-std=c++17", "-fno-fast-math", "-ffp-contract=off", str(cpp_path), "-o", str(bin_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if comp.returncode != 0:
            raise RuntimeError(f"g++ failed for {tag}:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}")
        return subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)


CPP_R1_ORACLE_SRC = r"""
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct uint4_t { uint32_t x, y, z, w; };

static inline uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static inline uint32_t dp4a_u8(uint32_t a, uint32_t b, uint32_t acc) {
    for (int i = 0; i < 4; ++i) {
        acc += ((a >> (8 * i)) & 0xFFu) * ((b >> (8 * i)) & 0xFFu);
    }
    return acc;
}

static inline uint32_t popc_u32(uint32_t v) { return uint32_t(__builtin_popcount(v)); }

static inline uint32_t lcg(uint32_t& st) {
    st = st * 1664525u + 1013904223u;
    return st;
}

enum class R1Fault {
    None,
    BadBaShfl16,
    BadU8Comp,
    BadPass1Kt,
    DropLastBaRow,
};

struct R1Params {
    const uint32_t* x_u32;
    const float* x_scales;
    const uint32_t* x_sums;
    const uint4_t* wqkv_w;
    const float* wqkv_sc;
    const uint32_t* wqkv_ws;
    int wqkv_n_out, nb_wqkv;
    float wqkv_os;
    const uint4_t* ba_w;
    const float* ba_sc;
    const uint32_t* ba_ws;
    int ba_n_out;
    float ba_os;
    const float* conv_w;
    const float* dt;
    const float* a;
    int conv_dim, v_heads;
    size_t snap_stride;
    unsigned snaps;
    bool has_snap;
};

struct R1Outputs {
    std::vector<float> qkv_gate_out;
    std::vector<float> past;
    std::vector<float> qkv_out;
    std::vector<float> alpha_out;
    std::vector<float> beta_out;
    std::vector<float> snap_past;
};

static void shfl_xor_step(std::array<uint32_t, 256>& v, int mask, int n_active) {
    std::array<uint32_t, 256> nxt = v;
    for (int t = 0; t < n_active; ++t) {
        nxt[t] = v[t] + v[t ^ mask];
    }
    v = nxt;
}

// Reference: exact legacy 193-CTA (nb_wqkv + 1) imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel
static void run_ref_193(const R1Params& P, R1Outputs& O) {
    constexpr int kStride = 256, kPasses = 2;
    for (int raw_blk = 0; raw_blk < P.nb_wqkv + 1; ++raw_blk) {
        const int blk = (raw_blk == 0) ? P.nb_wqkv : (raw_blk - 1);
        const bool is_ba = (blk == P.nb_wqkv);
        union { uint32_t sx[512]; float sv[2][64]; } sm{};
        std::array<uint32_t, 256> acc0{}, acc1{};
        auto load_chunk = [&](int p) {
            for (int tid = 0; tid < 256; ++tid) {
                const int off = p * 256 + tid;
                sm.sx[tid] = P.x_u32[off];
                sm.sx[256 + tid] = P.x_u32[512 + off];
            }
        };
        load_chunk(0);
        if (!is_ba) {
            constexpr int k128 = 16, k_p = 8;
            const uint4_t* wp = P.wqkv_w + size_t(blk) * size_t(k128) * 256u;
            for (int p = 0; p < kPasses; ++p) {
                for (int tid = 0; tid < 256; ++tid) {
                    const int k4 = tid & 3;
                    for (int kt = 0; kt < k_p; ++kt) {
                        const uint4_t w = wp[size_t(p * k_p + kt) * 256u + size_t(tid)];
                        const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
                        const int ko = kt * 32 + k4;
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t lo = ws[j] & 0x0F0F0F0Fu;
                            const uint32_t hi = (ws[j] >> 4) & 0x0F0F0F0Fu;
                            const int off = ko + j * 8;
                            acc0[tid] = dp4a_u8(lo, sm.sx[0 * kStride + off], acc0[tid]);
                            acc0[tid] = dp4a_u8(hi, sm.sx[0 * kStride + off + 4], acc0[tid]);
                            acc1[tid] = dp4a_u8(lo, sm.sx[1 * kStride + off], acc1[tid]);
                            acc1[tid] = dp4a_u8(hi, sm.sx[1 * kStride + off + 4], acc1[tid]);
                        }
                    }
                }
                if (p + 1 < kPasses) load_chunk(p + 1);
            }
        } else {
            constexpr int k64 = 32, k_p = 16;
            for (int p = 0; p < kPasses; ++p) {
                for (int tid = 0; tid < 256; ++tid) {
                    const int k4 = tid & 3;
                    for (int kt = 0; kt < k_p; ++kt) {
                        const uint4_t w = P.ba_w[size_t(p * k_p + kt) * 256u + size_t(tid)];
                        const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
                        const int ko = kt * 16 + k4;
                        for (int j = 0; j < 4; ++j) {
                            acc0[tid] = dp4a_u8(ws[j], sm.sx[0 * kStride + ko + j * 4], acc0[tid]);
                            acc1[tid] = dp4a_u8(ws[j], sm.sx[1 * kStride + ko + j * 4], acc1[tid]);
                        }
                    }
                }
                if (p + 1 < kPasses) load_chunk(p + 1);
            }
        }
        shfl_xor_step(acc0, 1, 256); shfl_xor_step(acc0, 2, 256);
        shfl_xor_step(acc1, 1, 256); shfl_xor_step(acc1, 2, 256);
        for (int tid = 0; tid < 256; ++tid) {
            if ((tid & 3) != 0) continue;
            const int r64 = tid >> 2;
            if (!is_ba) {
                const int mr = blk * 64 + r64;
                if (mr < P.wqkv_n_out) {
                    const float ws = P.wqkv_sc[mr] * P.wqkv_os;
                    const uint32_t wsu = P.wqkv_ws[mr];
                    sm.sv[0][r64] = float(int32_t(acc0[tid] - (wsu << 7) - (P.x_sums[0] << 3) + (2048u << 10))) * (ws * P.x_scales[0]);
                    sm.sv[1][r64] = float(int32_t(acc1[tid] - (wsu << 7) - (P.x_sums[1] << 3) + (2048u << 10))) * (ws * P.x_scales[1]);
                }
            } else if (r64 < P.ba_n_out) {
                const float ws = P.ba_sc[r64] * P.ba_os;
                const uint32_t wsu = P.ba_ws[r64];
                sm.sv[0][r64] = float(int32_t(acc0[tid] - ((wsu + P.x_sums[0]) << 7) + 2048u * 16384u)) * (ws * P.x_scales[0]);
                sm.sv[1][r64] = float(int32_t(acc1[tid] - ((wsu + P.x_sums[1]) << 7) + 2048u * 16384u)) * (ws * P.x_scales[1]);
            }
        }
        for (int tid = 0; tid < 256; ++tid) {
            const int s = tid >> 6, col = tid & 63;
            if (!is_ba) {
                const int mr = blk * 64 + col;
                if (mr < P.conv_dim) {
                    if (s == 0) {
                        const float* wc = P.conv_w + size_t(mr) * 4u;
                        float* st = O.past.data() + size_t(mr) * 3u;
                        const float s0 = st[0], s1 = st[1], s2 = st[2];
                        const float v0 = sm.sv[0][col], v1 = sm.sv[1][col];
                        const float sum0 = std::fmaf(v0, wc[3], std::fmaf(s2, wc[2], std::fmaf(s1, wc[1], s0 * wc[0])));
                        const float sum1 = std::fmaf(v1, wc[3], std::fmaf(v0, wc[2], std::fmaf(s2, wc[1], s1 * wc[0])));
                        if (P.has_snap && (P.snaps & 1u)) {
                            float* d0 = O.snap_past.data() + size_t(mr) * 3u;
                            d0[0] = s1; d0[1] = s2; d0[2] = v0;
                        }
                        if (P.has_snap && (P.snaps & 2u)) {
                            const size_t slot1 = size_t(popc_u32(P.snaps & 1u)) * P.snap_stride;
                            float* d1 = O.snap_past.data() + slot1 + size_t(mr) * 3u;
                            d1[0] = s2; d1[1] = v0; d1[2] = v1;
                        }
                        st[0] = s2; st[1] = v0; st[2] = v1;
                        O.qkv_out[mr] = sum0 * (1.0f / (1.0f + std::exp(-sum0)));
                        O.qkv_out[size_t(P.conv_dim) + size_t(mr)] = sum1 * (1.0f / (1.0f + std::exp(-sum1)));
                    }
                } else if (mr < P.wqkv_n_out && s < 2) {
                    O.qkv_gate_out[size_t(s) * size_t(P.wqkv_n_out) + size_t(mr)] = sm.sv[s][col];
                }
            } else if (s < 2 && col < P.ba_n_out && col < 2 * P.v_heads) {
                if (col < P.v_heads) {
                    const float vb = sm.sv[s][col];
                    O.beta_out[size_t(s) * size_t(P.v_heads) + size_t(col)] = 1.0f / (1.0f + std::exp(-vb));
                } else {
                    const int h = col - P.v_heads;
                    const float g = sm.sv[s][col] + P.dt[h];
                    O.alpha_out[size_t(s) * size_t(P.v_heads) + size_t(h)] =
                        std::exp((g > 20.0f ? g : std::log(1.0f + std::exp(g))) * P.a[h]);
                }
            }
        }
    }
}

// Candidate: 192-CTA (exact nb_wqkv) full-wave piggyback onto z-only CTAs (supports direct or wave-0 bijection)
static void run_cand_192(const R1Params& P, R1Outputs& O, bool wave0_bijection, R1Fault fault) {
    constexpr int kStride = 256, kPasses = 2;
    const int z_start = P.conv_dim >> 6;
    const bool use_z = (P.nb_wqkv - z_start) >= P.ba_n_out;
    const int ba_blk0 = use_z ? z_start : 0;

    for (int raw_blk = 0; raw_blk < P.nb_wqkv; ++raw_blk) {
        int blk = raw_blk;
        if (wave0_bijection && use_z) {
            if (raw_blk < P.ba_n_out) blk = z_start + raw_blk;
            else if (raw_blk < z_start + P.ba_n_out) blk = raw_blk - P.ba_n_out;
        }
        const int ba_end = ba_blk0 + P.ba_n_out - ((fault == R1Fault::DropLastBaRow) ? 1 : 0);
        const int ba_row = (blk >= ba_blk0 && blk < ba_end) ? (blk - ba_blk0) : -1;

        union { uint32_t sx[512]; float sv[2][64]; } sm{};
        std::array<uint32_t, 256> acc0{}, acc1{};
        std::array<uint32_t, 256> ba_acc0{}, ba_acc1{};

        auto load_chunk = [&](int p) {
            for (int tid = 0; tid < 256; ++tid) {
                const int off = p * 256 + tid;
                sm.sx[tid] = P.x_u32[off];
                sm.sx[256 + tid] = P.x_u32[512 + off];
            }
        };
        load_chunk(0);

        constexpr int k128 = 16, k_p = 8;
        const uint4_t* wp = P.wqkv_w + size_t(blk) * size_t(k128) * 256u;
        for (int p = 0; p < kPasses; ++p) {
            // U4 wqkv pass p
            for (int tid = 0; tid < 256; ++tid) {
                const int k4 = tid & 3;
                for (int kt = 0; kt < k_p; ++kt) {
                    const uint4_t w = wp[size_t(p * k_p + kt) * 256u + size_t(tid)];
                    const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
                    const int ko = kt * 32 + k4;
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t lo = ws[j] & 0x0F0F0F0Fu;
                        const uint32_t hi = (ws[j] >> 4) & 0x0F0F0F0Fu;
                        const int off = ko + j * 8;
                        acc0[tid] = dp4a_u8(lo, sm.sx[0 * kStride + off], acc0[tid]);
                        acc0[tid] = dp4a_u8(hi, sm.sx[0 * kStride + off + 4], acc0[tid]);
                        acc1[tid] = dp4a_u8(lo, sm.sx[1 * kStride + off], acc1[tid]);
                        acc1[tid] = dp4a_u8(hi, sm.sx[1 * kStride + off + 4], acc1[tid]);
                    }
                }
            }
            // Piggyback U8 ba on Warp-0 (tid < 32), serial single-uint4 reuse of resident sm.sx!
            if (ba_row >= 0) {
                for (int tid = 0; tid < 32; ++tid) {
                    const int kt_grp = tid >> 2;
                    const int k4_w = tid & 3;
                    for (int half = 0; half < 2; ++half) {
                        const int kt_loc = kt_grp + half * 8;
                        const int kt_glob = ((fault == R1Fault::BadPass1Kt) ? 0 : p * 16) + kt_loc;
                        const uint4_t bw = P.ba_w[size_t(kt_glob) * 256u + size_t(ba_row * 4 + k4_w)];
                        const uint32_t bws[4] = {bw.x, bw.y, bw.z, bw.w};
                        const int ko = kt_loc * 16 + k4_w;
                        for (int j = 0; j < 4; ++j) {
                            ba_acc0[tid] = dp4a_u8(bws[j], sm.sx[0 * kStride + ko + j * 4], ba_acc0[tid]);
                            ba_acc1[tid] = dp4a_u8(bws[j], sm.sx[1 * kStride + ko + j * 4], ba_acc1[tid]);
                        }
                    }
                }
            }
            if (p + 1 < kPasses) load_chunk(p + 1);
        }

        shfl_xor_step(acc0, 1, 256); shfl_xor_step(acc0, 2, 256);
        shfl_xor_step(acc1, 1, 256); shfl_xor_step(acc1, 2, 256);
        if (ba_row >= 0) {
            if (fault != R1Fault::BadBaShfl16) {
                shfl_xor_step(ba_acc0, 16, 32);
                shfl_xor_step(ba_acc1, 16, 32);
            }
            for (int m : {8, 4, 2, 1}) {
                shfl_xor_step(ba_acc0, m, 32);
                shfl_xor_step(ba_acc1, m, 32);
            }
            const float ws = P.ba_sc[ba_row] * P.ba_os;
            const uint32_t wsu = P.ba_ws[ba_row];
            const uint32_t comp = (fault == R1Fault::BadU8Comp) ? (2048u << 10) : (2048u * 16384u);
            const float vals[2] = {
                float(int32_t(ba_acc0[0] - ((wsu + P.x_sums[0]) << 7) + comp)) * (ws * P.x_scales[0]),
                float(int32_t(ba_acc1[0] - ((wsu + P.x_sums[1]) << 7) + comp)) * (ws * P.x_scales[1]),
            };
            for (int s = 0; s < 2; ++s) {
                if (ba_row < P.v_heads) {
                    O.beta_out[size_t(s) * size_t(P.v_heads) + size_t(ba_row)] = 1.0f / (1.0f + std::exp(-vals[s]));
                } else {
                    const int h = ba_row - P.v_heads;
                    const float g = vals[s] + P.dt[h];
                    O.alpha_out[size_t(s) * size_t(P.v_heads) + size_t(h)] =
                        std::exp((g > 20.0f ? g : std::log(1.0f + std::exp(g))) * P.a[h]);
                }
            }
        }

        // Write union-aliased sm.sv AFTER sm.sx is completely dead
        for (int tid = 0; tid < 256; ++tid) {
            if ((tid & 3) != 0) continue;
            const int r64 = tid >> 2;
            const int mr = blk * 64 + r64;
            if (mr < P.wqkv_n_out) {
                const float ws = P.wqkv_sc[mr] * P.wqkv_os;
                const uint32_t wsu = P.wqkv_ws[mr];
                sm.sv[0][r64] = float(int32_t(acc0[tid] - (wsu << 7) - (P.x_sums[0] << 3) + (2048u << 10))) * (ws * P.x_scales[0]);
                sm.sv[1][r64] = float(int32_t(acc1[tid] - (wsu << 7) - (P.x_sums[1] << 3) + (2048u << 10))) * (ws * P.x_scales[1]);
            }
        }
        for (int tid = 0; tid < 256; ++tid) {
            const int s = tid >> 6, col = tid & 63;
            const int mr = blk * 64 + col;
            if (mr < P.conv_dim) {
                if (s == 0) {
                    const float* wc = P.conv_w + size_t(mr) * 4u;
                    float* st = O.past.data() + size_t(mr) * 3u;
                    const float s0 = st[0], s1 = st[1], s2 = st[2];
                    const float v0 = sm.sv[0][col], v1 = sm.sv[1][col];
                    const float sum0 = std::fmaf(v0, wc[3], std::fmaf(s2, wc[2], std::fmaf(s1, wc[1], s0 * wc[0])));
                    const float sum1 = std::fmaf(v1, wc[3], std::fmaf(v0, wc[2], std::fmaf(s2, wc[1], s1 * wc[0])));
                    if (P.has_snap && (P.snaps & 1u)) {
                        float* d0 = O.snap_past.data() + size_t(mr) * 3u;
                        d0[0] = s1; d0[1] = s2; d0[2] = v0;
                    }
                    if (P.has_snap && (P.snaps & 2u)) {
                        const size_t slot1 = size_t(popc_u32(P.snaps & 1u)) * P.snap_stride;
                        float* d1 = O.snap_past.data() + slot1 + size_t(mr) * 3u;
                        d1[0] = s2; d1[1] = v0; d1[2] = v1;
                    }
                    st[0] = s2; st[1] = v0; st[2] = v1;
                    O.qkv_out[mr] = sum0 * (1.0f / (1.0f + std::exp(-sum0)));
                    O.qkv_out[size_t(P.conv_dim) + size_t(mr)] = sum1 * (1.0f / (1.0f + std::exp(-sum1)));
                }
            } else if (mr < P.wqkv_n_out && s < 2) {
                O.qkv_gate_out[size_t(s) * size_t(P.wqkv_n_out) + size_t(mr)] = sm.sv[s][col];
            }
        }
    }
}

static bool vec_eq_0ulp(const std::vector<float>& a, const std::vector<float>& b, const char* tag, std::string& diff) {
    if (a.size() != b.size()) { diff = std::string(tag) + ":size"; return false; }
    for (size_t i = 0; i < a.size(); ++i) {
        if (fbits(a[i]) != fbits(b[i])) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "%s[%zu] 0x%08x != 0x%08x (%.7g vs %.7g)", tag, i, fbits(a[i]), fbits(b[i]), a[i], b[i]);
            diff = buf;
            return false;
        }
    }
    return true;
}

struct R1Case {
    const char* name;
    int nb_wqkv;
    int conv_dim;
    int v_heads;
    unsigned snaps;
    bool has_snap;
    bool zero_x;
    bool high_g;
    bool wave0_bijection;
};

static bool run_case(const R1Case& tc, R1Fault fault, std::string& diff) {
    const int wqkv_n_out = tc.nb_wqkv * 64;
    const int ba_n_out = 2 * tc.v_heads;
    uint32_t rng = 0x15C01234u ^ uint32_t(tc.nb_wqkv * 97 + tc.snaps * 31 + tc.conv_dim);

    std::vector<uint32_t> x_u32(1024, 0x80808080u);
    std::array<float, 2> x_scales{0.0f, 0.0f};
    std::array<uint32_t, 2> x_sums{2048u * 128u, 2048u * 128u};
    if (!tc.zero_x) {
        x_scales = {0.0173f, 0.0231f};
        x_sums = {0u, 0u};
        for (int r = 0; r < 2; ++r) {
            for (int w = 0; w < 512; ++w) {
                uint32_t p = 0u;
                for (int b = 0; b < 4; ++b) {
                    uint32_t byte = 1u + (lcg(rng) >> 24) % 254u;
                    x_sums[r] += byte;
                    p |= (byte << (8 * b));
                }
                x_u32[r * 512 + w] = p;
            }
        }
    }

    std::vector<uint4_t> wqkv_w(size_t(tc.nb_wqkv) * 16u * 256u);
    std::vector<float> wqkv_sc(wqkv_n_out);
    std::vector<uint32_t> wqkv_ws(wqkv_n_out, 0u);
    for (int b = 0; b < tc.nb_wqkv; ++b) {
        for (int kt = 0; kt < 16; ++kt) {
            for (int tid = 0; tid < 256; ++tid) {
                uint4_t v{lcg(rng), lcg(rng), lcg(rng), lcg(rng)};
                wqkv_w[(size_t(b) * 16u + kt) * 256u + tid] = v;
                const int mr = b * 64 + (tid >> 2);
                const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
                for (uint32_t u : ws) {
                    for (int n = 0; n < 8; ++n) wqkv_ws[mr] += (u >> (4 * n)) & 0xFu;
                }
            }
        }
    }
    for (int i = 0; i < wqkv_n_out; ++i) wqkv_sc[i] = 0.008f + float((i * 17) % 29) * 0.0007f;

    std::vector<uint4_t> ba_w(32u * 256u);
    std::vector<float> ba_sc(ba_n_out);
    std::vector<uint32_t> ba_ws(ba_n_out, 0u);
    for (int kt = 0; kt < 32; ++kt) {
        for (int tid = 0; tid < 256; ++tid) {
            uint4_t v{lcg(rng), lcg(rng), lcg(rng), lcg(rng)};
            ba_w[size_t(kt) * 256u + tid] = v;
            const int r = tid >> 2;
            if (r < ba_n_out) {
                const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
                for (uint32_t u : ws) {
                    for (int n = 0; n < 4; ++n) ba_ws[r] += (u >> (8 * n)) & 0xFFu;
                }
            }
        }
    }
    for (int i = 0; i < ba_n_out; ++i) ba_sc[i] = 0.004f + float((i * 13) % 19) * 0.0005f;

    std::vector<float> conv_w(size_t(tc.conv_dim) * 4u);
    for (size_t i = 0; i < conv_w.size(); ++i) conv_w[i] = -0.35f + float(int(lcg(rng) >> 22)) / 1500.0f;
    std::vector<float> dt(tc.v_heads), a(tc.v_heads);
    for (int h = 0; h < tc.v_heads; ++h) {
        dt[h] = tc.high_g ? 24.5f : ((h & 1) ? 22.0f : -1.25f + 0.15f * float(h));
        a[h] = -0.05f - 0.003f * float(h);
    }

    const size_t snap_stride = size_t(tc.conv_dim) * 3u + 19u;
    const R1Params P{
        x_u32.data(), x_scales.data(), x_sums.data(),
        wqkv_w.data(), wqkv_sc.data(), wqkv_ws.data(), wqkv_n_out, tc.nb_wqkv, 0.91f,
        ba_w.data(), ba_sc.data(), ba_ws.data(), ba_n_out, 0.87f,
        conv_w.data(), dt.data(), a.data(),
        tc.conv_dim, tc.v_heads, snap_stride, tc.snaps, tc.has_snap
    };

    auto init_out = [&]() {
        R1Outputs O;
        O.qkv_gate_out.assign(size_t(2) * size_t(wqkv_n_out) + 16u, -999.25f);
        O.past.assign(size_t(tc.conv_dim) * 3u + 16u, -777.5f);
        uint32_t pr = 0xCAFEBABEu ^ uint32_t(tc.conv_dim);
        for (size_t i = 0; i < size_t(tc.conv_dim) * 3u; ++i) O.past[i] = -1.0f + float(int(lcg(pr) >> 22)) / 512.0f;
        O.qkv_out.assign(size_t(2) * size_t(tc.conv_dim) + 16u, -555.125f);
        O.alpha_out.assign(size_t(2) * size_t(tc.v_heads) + 16u, -444.0f);
        O.beta_out.assign(size_t(2) * size_t(tc.v_heads) + 16u, -333.0f);
        O.snap_past.assign(snap_stride * 2u + 16u, -222.5f);
        return O;
    };

    R1Outputs ref_o = init_out();
    R1Outputs cand_o = init_out();
    run_ref_193(P, ref_o);
    run_cand_192(P, cand_o, tc.wave0_bijection, fault);

    return vec_eq_0ulp(ref_o.qkv_gate_out, cand_o.qkv_gate_out, "qkv_gate_out", diff)
        && vec_eq_0ulp(ref_o.past, cand_o.past, "past", diff)
        && vec_eq_0ulp(ref_o.qkv_out, cand_o.qkv_out, "qkv_out", diff)
        && vec_eq_0ulp(ref_o.alpha_out, cand_o.alpha_out, "alpha_out", diff)
        && vec_eq_0ulp(ref_o.beta_out, cand_o.beta_out, "beta_out", diff)
        && vec_eq_0ulp(ref_o.snap_past, cand_o.snap_past, "snap_past", diff);
}

int main() {
    std::fesetround(FE_TONEAREST);
    const R1Case cases[] = {
        {"qwen4_192_snaps3_direct",   192, 8192, 32, 3u, true,  false, false, false},
        {"qwen4_192_snaps1_wave0",    192, 8192, 32, 1u, true,  false, true,  true },
        {"qwen4_192_snaps2_zero_x",   192, 8192, 32, 2u, true,  true,  false, false},
        {"tp2_96_snaps0_null_snap",    96, 4096, 16, 0u, false, false, false, false},
        {"fallback_z_lt_ba_snaps3",    64, 3072, 16, 3u, true,  false, false, false},
        {"tp2_96_snaps3_wave0_hi_g",   96, 4096, 16, 3u, true,  false, true,  true },
    };
    for (const auto& tc : cases) {
        std::string diff;
        if (!run_case(tc, R1Fault::None, diff)) {
            std::fprintf(stderr, "FAIL positive case %s: %s\n", tc.name, diff.c_str());
            return 1;
        }
    }
    const std::pair<const char*, R1Fault> negs[] = {
        {"NC_R1_BAD_BA_SHFL16",    R1Fault::BadBaShfl16},
        {"NC_R1_BAD_U8_COMP",      R1Fault::BadU8Comp},
        {"NC_R1_BAD_PASS1_KT",     R1Fault::BadPass1Kt},
        {"NC_R1_DROP_LAST_BA_ROW", R1Fault::DropLastBaRow},
    };
    for (const auto& nc : negs) {
        std::string diff;
        if (run_case(cases[0], nc.second, diff)) {
            std::fprintf(stderr, "FAIL negative control %s unexpectedly passed!\n", nc.first);
            return 2;
        }
    }
    std::printf("PASS R1_ORACLE: 6 CCT cases 0-ULP exact + 4 negative controls caught\n");
    return 0;
}
"""


CPP_R2_ORACLE_SRC = r"""
#include <algorithm>
#include <array>
#include <tuple>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static inline uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float det_val(uint32_t seed, int i) {
    uint32_t x = seed * 0x9e3779b1u ^ uint32_t(i + 17) * 0x85ebca77u;
    x ^= x >> 15; x *= 0x7fd1e99du; x ^= x >> 13;
    return float(int32_t(x & 0xFFFFu) - 32768) / 16384.0f;
}

struct CountingBuf {
    const float* ptr;
    std::vector<int> reads;
    CountingBuf(const float* p, size_t n) : ptr(p), reads(n, 0) {}
    float load(int idx) {
        reads[size_t(idx)] += 1;
        return ptr[idx];
    }
};

static float block_fsum_256_shfl(const std::array<float, 256>& lane) {
    std::array<float, 8> ws{};
    for (int w = 0; w < 8; ++w) {
        std::array<float, 32> v{};
        for (int i = 0; i < 32; ++i) v[i] = lane[w * 32 + i];
        for (int off : {16, 8, 4, 2, 1}) {
            std::array<float, 32> nxt{};
            for (int i = 0; i < 32; ++i) nxt[i] = v[i] + v[i ^ off];
            v = nxt;
        }
        ws[w] = v[0];
    }
    std::array<float, 8> b = ws;
    for (int off : {4, 2, 1}) {
        std::array<float, 8> nxt{};
        for (int i = 0; i < 8; ++i) nxt[i] = b[i] + b[i ^ off];
        b = nxt;
    }
    return b[0];
}

static float block_max_256_shfl(const std::array<float, 256>& lane) {
    std::array<float, 8> wm{};
    for (int w = 0; w < 8; ++w) {
        std::array<float, 32> v{};
        for (int i = 0; i < 32; ++i) v[i] = lane[w * 32 + i];
        for (int off : {16, 8, 4, 2, 1}) {
            std::array<float, 32> nxt{};
            for (int i = 0; i < 32; ++i) nxt[i] = std::fmax(v[i], v[i ^ off]);
            v = nxt;
        }
        wm[w] = v[0];
    }
    std::array<float, 8> b = wm;
    for (int off : {4, 2, 1}) {
        std::array<float, 8> nxt{};
        for (int i = 0; i < 8; ++i) nxt[i] = std::fmax(b[i], b[i ^ off]);
        b = nxt;
    }
    return b[0];
}

static uint32_t block_usum_256_shfl(const std::array<uint32_t, 256>& lane) {
    uint32_t s = 0u;
    for (uint32_t u : lane) s += u;
    return s;
}

static void ref_eh_3pass(const float* er, const float* hr,
                         const float* w_enorm, const float* wh, float eps,
                         uint32_t* dst, float& out_scale, uint32_t& out_sum) {
    std::array<float, 256> sse_l{}, ssh_l{};
    for (int tid = 0; tid < 256; ++tid) {
        float sse = 0.0f, ssh = 0.0f;
        for (int d = tid; d < 2048; d += 256) {
            const float ev = er[d], hv = hr[d];
            sse = std::fmaf(ev, ev, sse);
            ssh = std::fmaf(hv, hv, ssh);
        }
        sse_l[tid] = sse;
        ssh_l[tid] = ssh;
    }
    const float inv_e = 1.0f / std::sqrt(block_fsum_256_shfl(sse_l) / 2048.0f + eps);
    const float inv_h = 1.0f / std::sqrt(block_fsum_256_shfl(ssh_l) / 2048.0f + eps);

    std::array<float, 256> am_l{};
    for (int tid = 0; tid < 256; ++tid) {
        float am = 0.0f;
        for (int d = tid; d < 2048; d += 256) {
            const float ve = (er[d] * inv_e) * w_enorm[d];
            const float vh = (hr[d] * inv_h) * wh[d];
            am = std::fmax(am, std::fmax(std::fabs(ve), std::fabs(vh)));
        }
        am_l[tid] = am;
    }
    const float row_amax = block_max_256_shfl(am_l);
    const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    std::array<uint32_t, 256> lsum{};
    auto emit_chunk = [&](int off, bool is_h) {
        std::array<uint32_t, 256> ub{};
        for (int tid = 0; tid < 256; ++tid) {
            const int d = tid + off;
            const float v = is_h ? ((hr[d] * inv_h) * wh[d]) : ((er[d] * inv_e) * w_enorm[d]);
            uint32_t u = 128u;
            if (row_amax > 0.0f) {
                int q = int(std::nearbyintf(v * inv));
                q = std::max(-127, std::min(127, q));
                u = uint32_t(q + 128);
            }
            lsum[tid] += u;
            ub[tid] = u;
        }
        for (int tid = 0; tid < 256; tid += 4) {
            const uint32_t p16_lo = ub[tid] | (ub[tid + 1] << 8);
            const uint32_t p16_hi = ub[tid + 2] | (ub[tid + 3] << 8);
            (is_h ? (dst + 512) : dst)[(tid + off) >> 2] = p16_lo | (p16_hi << 16);
        }
    };
    for (int k = 0; k < 8; ++k) {
        emit_chunk(k * 256, false);
        emit_chunk(k * 256, true);
    }
    out_scale = scale;
    out_sum = block_usum_256_shfl(lsum);
}

enum class R2Fault {
    None,
    RightAssocMul,
    ReversedFmaOrder,
    ZeroRowWrongSum,
    ExtraReadInP3,
};

struct LaneRegs {
    float e0, e1, e2, e3, e4, e5, e6, e7;
    float h0, h1, h2, h3, h4, h5, h6, h7;
};

static bool cand_eh_1pass(const float* er_p, const float* hr_p,
                          const float* we_p, const float* wh_p, float eps,
                          uint32_t* dst, float& out_scale, uint32_t& out_sum,
                          R2Fault fault, std::string& err) {
    CountingBuf er(er_p, 2048), hr(hr_p, 2048), we(we_p, 2048), wh(wh_p, 2048);
    std::array<LaneRegs, 256> R{};
    std::array<float, 256> sse_l{}, ssh_l{};

    // Phase 1: 1-pass load er & hr into 16 explicit scalar registers + stride-256 fmaf order
    for (int tid = 0; tid < 256; ++tid) {
        auto& r = R[tid];
        r.e0 = er.load(tid + 0);    r.e1 = er.load(tid + 256);
        r.e2 = er.load(tid + 512);  r.e3 = er.load(tid + 768);
        r.e4 = er.load(tid + 1024); r.e5 = er.load(tid + 1280);
        r.e6 = er.load(tid + 1536); r.e7 = er.load(tid + 1792);

        r.h0 = hr.load(tid + 0);    r.h1 = hr.load(tid + 256);
        r.h2 = hr.load(tid + 512);  r.h3 = hr.load(tid + 768);
        r.h4 = hr.load(tid + 1024); r.h5 = hr.load(tid + 1280);
        r.h6 = hr.load(tid + 1536); r.h7 = hr.load(tid + 1792);

        float sse = 0.0f, ssh = 0.0f;
        if (fault == R2Fault::ReversedFmaOrder) {
            sse = std::fmaf(r.e7, r.e7, sse); sse = std::fmaf(r.e6, r.e6, sse);
            sse = std::fmaf(r.e5, r.e5, sse); sse = std::fmaf(r.e4, r.e4, sse);
            sse = std::fmaf(r.e3, r.e3, sse); sse = std::fmaf(r.e2, r.e2, sse);
            sse = std::fmaf(r.e1, r.e1, sse); sse = std::fmaf(r.e0, r.e0, sse);
            ssh = std::fmaf(r.h7, r.h7, ssh); ssh = std::fmaf(r.h6, r.h6, ssh);
            ssh = std::fmaf(r.h5, r.h5, ssh); ssh = std::fmaf(r.h4, r.h4, ssh);
            ssh = std::fmaf(r.h3, r.h3, ssh); ssh = std::fmaf(r.h2, r.h2, ssh);
            ssh = std::fmaf(r.h1, r.h1, ssh); ssh = std::fmaf(r.h0, r.h0, ssh);
        } else {
            sse = std::fmaf(r.e0, r.e0, sse); sse = std::fmaf(r.e1, r.e1, sse);
            sse = std::fmaf(r.e2, r.e2, sse); sse = std::fmaf(r.e3, r.e3, sse);
            sse = std::fmaf(r.e4, r.e4, sse); sse = std::fmaf(r.e5, r.e5, sse);
            sse = std::fmaf(r.e6, r.e6, sse); sse = std::fmaf(r.e7, r.e7, sse);
            ssh = std::fmaf(r.h0, r.h0, ssh); ssh = std::fmaf(r.h1, r.h1, ssh);
            ssh = std::fmaf(r.h2, r.h2, ssh); ssh = std::fmaf(r.h3, r.h3, ssh);
            ssh = std::fmaf(r.h4, r.h4, ssh); ssh = std::fmaf(r.h5, r.h5, ssh);
            ssh = std::fmaf(r.h6, r.h6, ssh); ssh = std::fmaf(r.h7, r.h7, ssh);
        }
        sse_l[tid] = sse;
        ssh_l[tid] = ssh;
    }
    const float inv_e = 1.0f / std::sqrt(block_fsum_256_shfl(sse_l) / 2048.0f + eps);
    const float inv_h = 1.0f / std::sqrt(block_fsum_256_shfl(ssh_l) / 2048.0f + eps);

    // Phase 2: 1-pass load w_enorm & wh, left-associative (v * inv) * w in-place
    std::array<float, 256> am_l{};
    auto norm_mul = [&](float v, float inv_rms, float w) {
        return (fault == R2Fault::RightAssocMul) ? (v * (inv_rms * w)) : ((v * inv_rms) * w);
    };
    for (int tid = 0; tid < 256; ++tid) {
        auto& r = R[tid];
        r.e0 = norm_mul(r.e0, inv_e, we.load(tid + 0));    r.h0 = norm_mul(r.h0, inv_h, wh.load(tid + 0));
        r.e1 = norm_mul(r.e1, inv_e, we.load(tid + 256));  r.h1 = norm_mul(r.h1, inv_h, wh.load(tid + 256));
        r.e2 = norm_mul(r.e2, inv_e, we.load(tid + 512));  r.h2 = norm_mul(r.h2, inv_h, wh.load(tid + 512));
        r.e3 = norm_mul(r.e3, inv_e, we.load(tid + 768));  r.h3 = norm_mul(r.h3, inv_h, wh.load(tid + 768));
        r.e4 = norm_mul(r.e4, inv_e, we.load(tid + 1024)); r.h4 = norm_mul(r.h4, inv_h, wh.load(tid + 1024));
        r.e5 = norm_mul(r.e5, inv_e, we.load(tid + 1280)); r.h5 = norm_mul(r.h5, inv_h, wh.load(tid + 1280));
        r.e6 = norm_mul(r.e6, inv_e, we.load(tid + 1536)); r.h6 = norm_mul(r.h6, inv_h, wh.load(tid + 1536));
        r.e7 = norm_mul(r.e7, inv_e, we.load(tid + 1792)); r.h7 = norm_mul(r.h7, inv_h, wh.load(tid + 1792));

        float am = 0.0f;
        am = std::fmax(am, std::fmax(std::fabs(r.e0), std::fabs(r.h0)));
        am = std::fmax(am, std::fmax(std::fabs(r.e1), std::fabs(r.h1)));
        am = std::fmax(am, std::fmax(std::fabs(r.e2), std::fabs(r.h2)));
        am = std::fmax(am, std::fmax(std::fabs(r.e3), std::fabs(r.h3)));
        am = std::fmax(am, std::fmax(std::fabs(r.e4), std::fabs(r.h4)));
        am = std::fmax(am, std::fmax(std::fabs(r.e5), std::fabs(r.h5)));
        am = std::fmax(am, std::fmax(std::fabs(r.e6), std::fabs(r.h6)));
        am = std::fmax(am, std::fmax(std::fabs(r.e7), std::fabs(r.h7)));
        am_l[tid] = am;
    }
    const float row_amax = block_max_256_shfl(am_l);
    const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;

    // Phase 3: ZERO global reads! Quantize from 16 scalar regs + shfl_xor(1/2) LE pack
    if (fault == R2Fault::ExtraReadInP3) (void)er.load(0);
    std::array<uint32_t, 256> lsum{};
    auto emit_reg = [&](auto getter, uint32_t* out_base, int off) {
        std::array<uint32_t, 256> ub{};
        for (int tid = 0; tid < 256; ++tid) {
            uint32_t u = (fault == R2Fault::ZeroRowWrongSum) ? 0u : 128u;
            if (row_amax > 0.0f) {
                int q = int(std::nearbyintf(getter(R[tid]) * inv));
                q = std::max(-127, std::min(127, q));
                u = uint32_t(q + 128);
            }
            lsum[tid] += u;
            ub[tid] = u;
        }
        for (int tid = 0; tid < 256; tid += 4) {
            const uint32_t p16_lo = ub[tid] | (ub[tid + 1] << 8);
            const uint32_t p16_hi = ub[tid + 2] | (ub[tid + 3] << 8);
            out_base[(tid + off) >> 2] = p16_lo | (p16_hi << 16);
        }
    };
    emit_reg([](const LaneRegs& r) { return r.e0; }, dst, 0);
    emit_reg([](const LaneRegs& r) { return r.h0; }, dst + 512, 0);
    emit_reg([](const LaneRegs& r) { return r.e1; }, dst, 256);
    emit_reg([](const LaneRegs& r) { return r.h1; }, dst + 512, 256);
    emit_reg([](const LaneRegs& r) { return r.e2; }, dst, 512);
    emit_reg([](const LaneRegs& r) { return r.h2; }, dst + 512, 512);
    emit_reg([](const LaneRegs& r) { return r.e3; }, dst, 768);
    emit_reg([](const LaneRegs& r) { return r.h3; }, dst + 512, 768);
    emit_reg([](const LaneRegs& r) { return r.e4; }, dst, 1024);
    emit_reg([](const LaneRegs& r) { return r.h4; }, dst + 512, 1024);
    emit_reg([](const LaneRegs& r) { return r.e5; }, dst, 1280);
    emit_reg([](const LaneRegs& r) { return r.h5; }, dst + 512, 1280);
    emit_reg([](const LaneRegs& r) { return r.e6; }, dst, 1536);
    emit_reg([](const LaneRegs& r) { return r.h6; }, dst + 512, 1536);
    emit_reg([](const LaneRegs& r) { return r.e7; }, dst, 1792);
    emit_reg([](const LaneRegs& r) { return r.h7; }, dst + 512, 1792);

    out_scale = scale;
    out_sum = block_usum_256_shfl(lsum);

    for (int d = 0; d < 2048; ++d) {
        if (er.reads[d] != 1 || hr.reads[d] != 1 || we.reads[d] != 1 || wh.reads[d] != 1) {
            err = "read count != 1 at d=" + std::to_string(d);
            return false;
        }
    }
    return true;
}

enum class Edge { Ordinary, ZeroRow, TinySubnormal, OutlierTie, NegSym };

struct R2Case {
    const char* name;
    int rows;
    int hc;
    Edge edge;
};

static bool run_r2_case(const R2Case& tc, R2Fault fault, std::string& err) {
    constexpr float kEps = 1e-6f;
    std::vector<float> e(size_t(tc.rows) * 2048u), we(2048u), wh(size_t(tc.hc) * 2048u);
    for (int d = 0; d < 2048; ++d) {
        we[d] = 0.713f + 0.371f * det_val(11u, d);
        for (int c = 0; c < tc.hc; ++c) {
            wh[size_t(c) * 2048u + d] = (0.43f + 0.51f * float(c)) + 0.45f * det_val(uint32_t(31 + c * 19), d);
        }
    }
    // Non-16B-aligned odd gap = 137 + t * 53 (enforces zero-float4 historical lock!)
    std::vector<std::vector<float>> h_slabs(tc.rows);
    for (int t = 0; t < tc.rows; ++t) {
        const size_t gap = size_t(137 + t * 53);
        h_slabs[t].assign(gap + size_t(tc.hc) * 2048u + 32u, 9999.0f);
        float* hp = h_slabs[t].data() + gap;
        for (int d = 0; d < 2048; ++d) {
            float ev = det_val(uint32_t(101 + t * 23), d);
            if (tc.edge == Edge::ZeroRow && t == 0) ev = 0.0f;
            else if (tc.edge == Edge::TinySubnormal) ev *= 1e-18f;
            else if (tc.edge == Edge::OutlierTie && d == 17) ev = (t & 1) ? -12500.371f : 14000.137f;
            else if (tc.edge == Edge::NegSym) ev = (d & 1) ? -std::fabs(ev) : std::fabs(ev);
            e[size_t(t) * 2048u + d] = ev;
        }
        for (int c = 0; c < tc.hc; ++c) {
            for (int d = 0; d < 2048; ++d) {
                float hv = det_val(uint32_t(211 + t * 37 + c * 13), d);
                if (tc.edge == Edge::ZeroRow && t == 0) hv = 0.0f;
                else if (tc.edge == Edge::TinySubnormal) hv *= 1e-19f;
                else if (tc.edge == Edge::OutlierTie && (d % 11 == 0)) hv = float((d % 9) - 4) * 0.5f;
                else if (tc.edge == Edge::NegSym) hv = -e[size_t(t) * 2048u + d];
                hp[size_t(c) * 2048u + d] = hv;
            }
        }
        // gap = 137 + t*53 cycles through mod-4 phases {1, 2, 3, 0}, covering 4B/8B/12B/16B alignment
        if (t == 0 && (gap & 3u) == 0u) { err = "test bug: t=0 gap unexpectedly 16B aligned"; return false; }
    }

    for (int t = 0; t < tc.rows; ++t) {
        const size_t gap = size_t(137 + t * 53);
        const float* hp = h_slabs[t].data() + gap;
        for (int c = 0; c < tc.hc; ++c) {
            std::vector<uint32_t> ref_u(1024 + 8, 0xDEADC0DEu), cand_u(1024 + 8, 0xDEADC0DEu);
            float ref_sc = 0.0f, cand_sc = 0.0f;
            uint32_t ref_su = 0u, cand_su = 0u;
            const float* er = e.data() + size_t(t) * 2048u;
            const float* hr = hp + size_t(c) * 2048u;
            const float* wc = wh.data() + size_t(c) * 2048u;

            ref_eh_3pass(er, hr, we.data(), wc, kEps, ref_u.data(), ref_sc, ref_su);
            if (!cand_eh_1pass(er, hr, we.data(), wc, kEps, cand_u.data(), cand_sc, cand_su, fault, err)) {
                return false;
            }
            if (fbits(ref_sc) != fbits(cand_sc) || ref_su != cand_su) {
                char buf[160];
                std::snprintf(buf, sizeof(buf), "scale/sum mismatch: 0x%08x vs 0x%08x, sum %u vs %u",
                              fbits(ref_sc), fbits(cand_sc), ref_su, cand_su);
                err = buf;
                return false;
            }
            for (size_t i = 0; i < ref_u.size(); ++i) {
                if (ref_u[i] != cand_u[i]) {
                    char buf[128];
                    std::snprintf(buf, sizeof(buf), "u32[%zu] 0x%08x != 0x%08x", i, ref_u[i], cand_u[i]);
                    err = buf;
                    return false;
                }
            }
            if (tc.edge == Edge::ZeroRow && t == 0) {
                if (cand_sc != 0.0f || cand_su != 4096u * 128u || cand_u[0] != 0x80808080u) {
                    err = "zero-row contract violated";
                    return false;
                }
            }
        }
    }
    return true;
}

int main() {
    std::fesetround(FE_TONEAREST);
    const R2Case cases[] = {
        {"r1_hc1_odd_gap_ordinary", 1, 1, Edge::Ordinary},
        {"r2_hc4_zero_row",         2, 4, Edge::ZeroRow},
        {"r2_hc4_tiny_subnormal",   2, 4, Edge::TinySubnormal},
        {"r3_hc4_outlier_tie",      3, 4, Edge::OutlierTie},
        {"r4_hc4_neg_sym_odd_gap",  4, 4, Edge::NegSym},
    };
    for (const auto& tc : cases) {
        std::string err;
        if (!run_r2_case(tc, R2Fault::None, err)) {
            std::fprintf(stderr, "FAIL R2 positive %s: %s\n", tc.name, err.c_str());
            return 1;
        }
    }
    const std::pair<const char*, R2Fault> negs[] = {
        {"NC_R2_RIGHT_ASSOC",      R2Fault::RightAssocMul},
        {"NC_R2_REVERSED_FMA",     R2Fault::ReversedFmaOrder},
        {"NC_R2_ZERO_ROW_SUM",     R2Fault::ZeroRowWrongSum},
        {"NC_R2_EXTRA_READ_IN_P3", R2Fault::ExtraReadInP3},
    };
    for (const auto& [name, flt] : negs) {
        bool caught = false;
        for (const auto& tc : cases) {
            std::string err;
            if (!run_r2_case(tc, flt, err)) {
                caught = true;
                break;
            }
        }
        if (!caught) {
            std::fprintf(stderr, "FAIL R2 negative control %s unexpectedly passed all 5 CCT cases!\n", name);
            return 2;
        }
    }
    std::printf("PASS R2_ORACLE: 5 CCT cases 0-ULP + 1x-read exact + 4 negative controls caught\n");
    return 0;
}
"""


# ---------------------------------------------------------------------------
# R3 Meta-QA: 2 Heterogeneous Goldens (0% FP) + 17 Single-Fault Mutants (100% kill)
# ---------------------------------------------------------------------------

GOLDEN_A_SRC = r"""
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel(
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    const int blk = int(blockIdx.x);
    if (blk >= nb_wqkv) return;
    const int z_start = conv_dim >> 6;
    const int ba_blk0 = (nb_wqkv - z_start >= ba_n_out) ? z_start : 0;
    const int ba_row = (blk >= ba_blk0 && blk < ba_blk0 + ba_n_out) ? (blk - ba_blk0) : -1;

    __shared__ union {
        uint32_t sx[512];
        float sv[2][64];
    } sm;

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;
    constexpr int kStride = 256;
    constexpr int kPasses = 2;

    auto load_chunk = [&](int p) {
        const int off = p * 256 + tid;
        sm.sx[tid] = x_u32[size_t(off)];
        sm.sx[256 + tid] = x_u32[512u + size_t(off)];
    };
    load_chunk(0);
    __syncthreads();

    unsigned int acc0 = 0u, acc1 = 0u;
    unsigned int ba_acc0 = 0u, ba_acc1 = 0u;
    constexpr int k128 = 16;
    constexpr int k_p = k128 / kPasses;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(blk) * size_t(k128) * 256u + size_t(tid);
    uint4 w_cur = wp[0];
#pragma unroll 1
    for (int p = 0; p < kPasses; ++p) {
#pragma unroll 1
        for (int kt = 0; kt < k_p; ++kt) {
            const int kt_nxt = p * k_p + kt + 1;
            const uint4 w_nxt = (kt_nxt < k128) ? wp[size_t(kt_nxt) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const int ko = kt * 32 + k4;
            acc0 = __dp4a(w_cur.x & 0x0F0F0F0Fu, sm.sx[0 * kStride + ko], acc0);
            acc1 = __dp4a(w_cur.x & 0x0F0F0F0Fu, sm.sx[1 * kStride + ko], acc1);
            w_cur = w_nxt;
        }
        if (ba_row >= 0 && tid < 32) {
            const int kt_grp = tid >> 2;
            const int k4_w = tid & 3;
            const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4_w);
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const int kt_loc = kt_grp + half * 8;
                const int kt_glob = p * 16 + kt_loc;
                const uint4 bw = ba_wp[size_t(kt_glob) * 256u];
                const int ko = kt_loc * 16 + k4_w;
                ba_acc0 = __dp4a(bw.x, sm.sx[0 * kStride + ko + 0], ba_acc0);
                ba_acc1 = __dp4a(bw.x, sm.sx[1 * kStride + ko + 0], ba_acc1);
                ba_acc0 = __dp4a(bw.y, sm.sx[0 * kStride + ko + 4], ba_acc0);
                ba_acc1 = __dp4a(bw.y, sm.sx[1 * kStride + ko + 4], ba_acc1);
                ba_acc0 = __dp4a(bw.z, sm.sx[0 * kStride + ko + 8], ba_acc0);
                ba_acc1 = __dp4a(bw.z, sm.sx[1 * kStride + ko + 8], ba_acc1);
                ba_acc0 = __dp4a(bw.w, sm.sx[0 * kStride + ko + 12], ba_acc0);
                ba_acc1 = __dp4a(bw.w, sm.sx[1 * kStride + ko + 12], ba_acc1);
            }
        }
        if (p + 1 < kPasses) {
            __syncthreads();
            load_chunk(p + 1);
            __syncthreads();
        }
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (ba_row >= 0 && tid < 32) {
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 16);
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 8);
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 4);
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 2);
        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 1);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 16);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 8);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 4);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 2);
        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 1);
        if (tid == 0) {
            const auto* bwb = static_cast<const uint8_t*>(ba_base);
            const float ws = reinterpret_cast<const float*>(bwb + ba_sc_off)[ba_row] * ba_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(bwb + ba_ws_off)[ba_row];
            const float v0 = float(int32_t(ba_acc0 - ((wsu + x_sums[0]) << 7) + 2048u * 16384u)) * (ws * x_scales[0]);
            const float v1 = float(int32_t(ba_acc1 - ((wsu + x_sums[1]) << 7) + 2048u * 16384u)) * (ws * x_scales[1]);
            if (ba_row < v_heads) {
                beta_out[ba_row] = 1.0f / (1.0f + expf(-v0));
                beta_out[v_heads + ba_row] = 1.0f / (1.0f + expf(-v1));
            } else {
                const int h = ba_row - v_heads;
                const float g0 = v0 + dt[h];
                const float g1 = v1 + dt[h];
                alpha_out[h] = expf((g0 > 20.0f ? g0 : logf(1.0f + expf(g0))) * a[h]);
                alpha_out[v_heads + h] = expf((g1 > 20.0f ? g1 : logf(1.0f + expf(g1))) * a[h]);
            }
        }
    }
    __syncthreads();
    if (k4 == 0) {
        const int mr = blk * 64 + r64;
        if (mr < wqkv_n_out) {
            const float ws = reinterpret_cast<const float*>(wb + wqkv_sc_off)[mr] * wqkv_os;
            const uint32_t wsu = reinterpret_cast<const uint32_t*>(wb + wqkv_ws_off)[mr];
            sm.sv[0][r64] = float(int32_t(acc0 - (wsu << 7) - (x_sums[0] << 3) + (2048u << 10))) * (ws * x_scales[0]);
            sm.sv[1][r64] = float(int32_t(acc1 - (wsu << 7) - (x_sums[1] << 3) + (2048u << 10))) * (ws * x_scales[1]);
        }
    }
    __syncthreads();
    const int s = tid >> 6;
    const int col = tid & 63;
    const int mr = blk * 64 + col;
    if (mr < conv_dim) {
        if (s == 0) {
            qkv_out[mr] = sm.sv[0][col];
            qkv_out[size_t(conv_dim) + size_t(mr)] = sm.sv[1][col];
        }
    } else if (mr < wqkv_n_out && s < 2) {
        qkv_gate_out[size_t(s) * size_t(wqkv_n_out) + size_t(mr)] = sm.sv[s][col];
    }
}

bool imma_mixed2_u4u8_prequant_gdn_conv_r2(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                           const ImmaCompactX& cx, float* qkv_gate_out,
                                           const float* conv_w, float* past, float* qkv_out,
                                           const float* dt, const float* a,
                                           float* alpha_out, float* beta_out,
                                           int k_heads, int v_heads,
                                           float* snap_past, size_t snap_stride, unsigned snaps,
                                           void* stream) {
    const int nb_wqkv = wqkv.n_out_padded >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    auto s = static_cast<cudaStream_t>(stream);
    imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>(
        cx.x_u32, cx.x_scales, cx.x_sums,
        wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
        ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
        qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
        (2 * k_heads + v_heads) * 128, v_heads, snap_past, snap_stride, snaps);
    return true;
}

__device__ __forceinline__ void
imma_u8_eh_concat_compact_4096_body(const float* __restrict__ er,
                                    const float* __restrict__ hr,
                                    const float* __restrict__ w_enorm,
                                    const float* __restrict__ wh,
                                    uint32_t* __restrict__ dst,
                                    float* __restrict__ x_scales,
                                    uint32_t* __restrict__ x_sums,
                                    int b, float eps) {
    __shared__ float s_part[8];
    __shared__ uint32_t s_sum[8];
    const int tid = int(threadIdx.x);

    float e0 = er[tid + 0],    e1 = er[tid + 256],  e2 = er[tid + 512],  e3 = er[tid + 768];
    float e4 = er[tid + 1024], e5 = er[tid + 1280], e6 = er[tid + 1536], e7 = er[tid + 1792];
    float h0 = hr[tid + 0],    h1 = hr[tid + 256],  h2 = hr[tid + 512],  h3 = hr[tid + 768];
    float h4 = hr[tid + 1024], h5 = hr[tid + 1280], h6 = hr[tid + 1536], h7 = hr[tid + 1792];

    float sse = 0.0f, ssh = 0.0f;
    sse = fmaf(e0, e0, sse); sse = fmaf(e1, e1, sse); sse = fmaf(e2, e2, sse); sse = fmaf(e3, e3, sse);
    sse = fmaf(e4, e4, sse); sse = fmaf(e5, e5, sse); sse = fmaf(e6, e6, sse); sse = fmaf(e7, e7, sse);
    ssh = fmaf(h0, h0, ssh); ssh = fmaf(h1, h1, ssh); ssh = fmaf(h2, h2, ssh); ssh = fmaf(h3, h3, ssh);
    ssh = fmaf(h4, h4, ssh); ssh = fmaf(h5, h5, ssh); ssh = fmaf(h6, h6, ssh); ssh = fmaf(h7, h7, ssh);

    const float inv_e = rsqrtf(u8_block_fsum_256_shfl(sse, s_part) / 2048.0f + eps);
    const float inv_h = rsqrtf(u8_block_fsum_256_shfl(ssh, s_part) / 2048.0f + eps);

    e0 = (e0 * inv_e) * w_enorm[tid + 0];    h0 = (h0 * inv_h) * wh[tid + 0];
    e1 = (e1 * inv_e) * w_enorm[tid + 256];  h1 = (h1 * inv_h) * wh[tid + 256];
    e2 = (e2 * inv_e) * w_enorm[tid + 512];  h2 = (h2 * inv_h) * wh[tid + 512];
    e3 = (e3 * inv_e) * w_enorm[tid + 768];  h3 = (h3 * inv_h) * wh[tid + 768];
    e4 = (e4 * inv_e) * w_enorm[tid + 1024]; h4 = (h4 * inv_h) * wh[tid + 1024];
    e5 = (e5 * inv_e) * w_enorm[tid + 1280]; h5 = (h5 * inv_h) * wh[tid + 1280];
    e6 = (e6 * inv_e) * w_enorm[tid + 1536]; h6 = (h6 * inv_h) * wh[tid + 1536];
    e7 = (e7 * inv_e) * w_enorm[tid + 1792]; h7 = (h7 * inv_h) * wh[tid + 1792];

    float am = fmaxf(fabsf(e0), fabsf(h0));
    am = fmaxf(am, fmaxf(fabsf(e1), fabsf(h1)));
    am = fmaxf(am, fmaxf(fabsf(e2), fabsf(h2)));
    am = fmaxf(am, fmaxf(fabsf(e3), fabsf(h3)));
    am = fmaxf(am, fmaxf(fabsf(e4), fabsf(h4)));
    am = fmaxf(am, fmaxf(fabsf(e5), fabsf(h5)));
    am = fmaxf(am, fmaxf(fabsf(e6), fabsf(h6)));
    am = fmaxf(am, fmaxf(fabsf(e7), fabsf(h7)));
    const float row_amax = u8_block_max_256_shfl(am, s_part);

    const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    uint32_t lsum = 0u;

    auto emit_u8_lane = [&](float v, uint32_t* out_base, int d_idx) {
        uint32_t ub = 128u;
        if (row_amax > 0.0f) {
            int q = __float2int_rn(v * inv);
            q = max(-127, min(127, q));
            ub = uint32_t(q + 128);
        }
        lsum += ub;
        const uint32_t b1 = __shfl_xor_sync(0xffffffffu, ub, 1);
        const uint32_t p16 = ub | (b1 << 8);
        const uint32_t hi16 = __shfl_xor_sync(0xffffffffu, p16, 2);
        if ((tid & 3) == 0) out_base[d_idx >> 2] = p16 | (hi16 << 16);
    };

    emit_u8_lane(e0, dst, tid + 0);    emit_u8_lane(h0, dst + 512, tid + 0);
    emit_u8_lane(e1, dst, tid + 256);  emit_u8_lane(h1, dst + 512, tid + 256);
    emit_u8_lane(e2, dst, tid + 512);  emit_u8_lane(h2, dst + 512, tid + 512);
    emit_u8_lane(e3, dst, tid + 768);  emit_u8_lane(h3, dst + 512, tid + 768);
    emit_u8_lane(e4, dst, tid + 1024); emit_u8_lane(h4, dst + 512, tid + 1024);
    emit_u8_lane(e5, dst, tid + 1280); emit_u8_lane(h5, dst + 512, tid + 1280);
    emit_u8_lane(e6, dst, tid + 1536); emit_u8_lane(h6, dst + 512, tid + 1536);
    emit_u8_lane(e7, dst, tid + 1792); emit_u8_lane(h7, dst + 512, tid + 1792);

    const uint32_t xsu = u8_block_sum_256_shfl(lsum, s_sum);
    if (tid == 0) { x_scales[b] = scale; x_sums[b] = xsu; }
}

__global__ void __launch_bounds__(256, 4)
imma_u8_eh_concat_compact_4096_kernel(const float* e, const float* h, const float* we, const float* wh,
                                      uint32_t* x, float* sc, uint32_t* su, int hc, float eps) {
    imma_u8_eh_concat_compact_4096_body(e, h, we, wh, x, sc, su, int(blockIdx.x), eps);
}
__global__ void __launch_bounds__(256, 4)
imma_u8_eh_concat_compact_4096_dptrs_kernel(const float* e, const float* const* dh, const float* we, const float* wh,
                                            uint32_t* x, float* sc, uint32_t* su, int hc, float eps) {
    imma_u8_eh_concat_compact_4096_body(e, dh[0], we, wh, x, sc, su, int(blockIdx.x), eps);
}
__global__ void __launch_bounds__(256, 4)
imma_u8_eh_concat_compact_4096_ptrs_kernel(const float* e, ImmaEhHPtrs4 hp, const float* we, const float* wh,
                                           uint32_t* x, float* sc, uint32_t* su, int hc, float eps) {
    imma_u8_eh_concat_compact_4096_body(e, hp.p[0], we, wh, x, sc, su, int(blockIdx.x), eps);
}
"""

# Heterogeneous Golden B: Wave-0 bijection scheduling, `conv_dim / 64`, `z_start + ba_n_out <= nb_wqkv`,
# `b_row` naming, multi-line `ev0..ev7, hv0..hv7` explicit scalars, explicit 0x80808080u fast path.
GOLDEN_B_SRC = r"""
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel(
    const uint32_t* __restrict__ x_u32,
    const float* __restrict__ x_scales,
    const uint32_t* __restrict__ x_sums,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    const int raw_blk = int(blockIdx.x);
    if (raw_blk >= nb_wqkv) return;
    const int z_beg = conv_dim / 64;
    const bool fit_z = (z_beg + ba_n_out <= nb_wqkv);
    const int blk = fit_z
        ? ((raw_blk < ba_n_out) ? (z_beg + raw_blk) : ((raw_blk < z_beg + ba_n_out) ? (raw_blk - ba_n_out) : raw_blk))
        : raw_blk;
    const int b_row = (raw_blk < ba_n_out) ? raw_blk : -1;

    __shared__ union {
        uint32_t sx[512];
        float sv[2][64];
    } sm;

    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;
    sm.sx[tid] = x_u32[tid];
    sm.sx[256 + tid] = x_u32[512 + tid];
    __syncthreads();

    unsigned int acc0 = 0u, acc1 = 0u, ba0 = 0u, ba1 = 0u;
    const uint4* wp = reinterpret_cast<const uint4*>(wqkv_base) + size_t(blk) * 4096u + size_t(tid);
    for (int p = 0; p < 2; ++p) {
        for (int kt = 0; kt < 8; ++kt) {
            const uint4 w = wp[size_t(p * 8 + kt) * 256u];
            acc0 = __dp4a(w.x & 0x0F0F0F0Fu, sm.sx[kt * 32 + k4], acc0);
            acc1 = __dp4a(w.x & 0x0F0F0F0Fu, sm.sx[256 + kt * 32 + k4], acc1);
        }
        if (b_row >= 0) {
            if (tid < 32) {
                const uint4* bp = reinterpret_cast<const uint4*>(ba_base) + size_t(b_row * 4 + (tid & 3));
                for (int h = 0; h < 2; ++h) {
                    const int kl = (tid >> 2) + h * 8;
                    const uint4 wv = bp[size_t(p * 16 + kl) * 256u];
                    const int ko = kl * 16 + (tid & 3);
                    ba0 = __dp4a(wv.x, sm.sx[ko], ba0);
                    ba1 = __dp4a(wv.x, sm.sx[256 + ko], ba1);
                }
            }
        }
        if (p == 0) {
            __syncthreads();
            sm.sx[tid] = x_u32[256 + tid];
            sm.sx[256 + tid] = x_u32[768 + tid];
            __syncthreads();
        }
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if (b_row >= 0 && tid < 32) {
        for (int d = 16; d > 0; d >>= 1) { (void)d; }
        ba0 += __shfl_xor_sync(0xffffffffu, ba0, 16);
        ba0 += __shfl_xor_sync(0xffffffffu, ba0, 8);
        ba0 += __shfl_xor_sync(0xffffffffu, ba0, 4);
        ba0 += __shfl_xor_sync(0xffffffffu, ba0, 2);
        ba0 += __shfl_xor_sync(0xffffffffu, ba0, 1);
        ba1 += __shfl_xor_sync(0xffffffffu, ba1, 16);
        ba1 += __shfl_xor_sync(0xffffffffu, ba1, 8);
        ba1 += __shfl_xor_sync(0xffffffffu, ba1, 4);
        ba1 += __shfl_xor_sync(0xffffffffu, ba1, 2);
        ba1 += __shfl_xor_sync(0xffffffffu, ba1, 1);
        if (tid == 0) {
            const float v0 = float(int32_t(ba0 - (x_sums[0] << 7) + 2048u * 16384u)) * x_scales[0];
            if (b_row < v_heads) beta_out[b_row] = 1.0f / (1.0f + expf(-v0));
            else {
                const float g = v0 + dt[b_row - v_heads];
                alpha_out[b_row - v_heads] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[b_row - v_heads]);
            }
        }
    }
    __syncthreads();
    if (k4 == 0) {
        sm.sv[0][r64] = float(acc0);
        sm.sv[1][r64] = float(acc1);
    }
}

bool imma_mixed2_u4u8_prequant_gdn_conv_r2(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                           const ImmaCompactX& cx, float* qkv_gate_out,
                                           const float* conv_w, float* past, float* qkv_out,
                                           const float* dt, const float* a,
                                           float* alpha_out, float* beta_out,
                                           int k_heads, int v_heads,
                                           float* snap_past, size_t snap_stride, unsigned snaps,
                                           void* stream) {
    const int nb_wqkv = wqkv.n_out_padded >> 6;
    if (ba.n_out > nb_wqkv) return false;
    imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel<<<dim3(unsigned(nb_wqkv)), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        cx.x_u32, cx.x_scales, cx.x_sums,
        wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
        ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
        qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
        (2 * k_heads + v_heads) * 128, v_heads, snap_past, snap_stride, snaps);
    return true;
}

__device__ __forceinline__ void
imma_u8_eh_concat_compact_4096_body(const float* __restrict__ er,
                                    const float* __restrict__ hr,
                                    const float* __restrict__ w_enorm,
                                    const float* __restrict__ wh,
                                    uint32_t* __restrict__ dst,
                                    float* __restrict__ x_scales,
                                    uint32_t* __restrict__ x_sums,
                                    int b, float eps) {
    __shared__ float s_part[8];
    __shared__ uint32_t s_sum[8];
    const int tid = int(threadIdx.x);

    float ev0 = er[tid + 0 * 256],
          ev1 = er[tid + 1 * 256],
          ev2 = er[tid + 2 * 256],
          ev3 = er[tid + 3 * 256],
          ev4 = er[tid + 4 * 256],
          ev5 = er[tid + 5 * 256],
          ev6 = er[tid + 6 * 256],
          ev7 = er[tid + 7 * 256];
    float hv0 = hr[tid + 0 * 256],
          hv1 = hr[tid + 1 * 256],
          hv2 = hr[tid + 2 * 256],
          hv3 = hr[tid + 3 * 256],
          hv4 = hr[tid + 4 * 256],
          hv5 = hr[tid + 5 * 256],
          hv6 = hr[tid + 6 * 256],
          hv7 = hr[tid + 7 * 256];

    float sse = fmaf(ev0, ev0, 0.0f);
    sse = fmaf(ev1, ev1, sse); sse = fmaf(ev2, ev2, sse); sse = fmaf(ev3, ev3, sse);
    sse = fmaf(ev4, ev4, sse); sse = fmaf(ev5, ev5, sse); sse = fmaf(ev6, ev6, sse); sse = fmaf(ev7, ev7, sse);
    float ssh = fmaf(hv0, hv0, 0.0f);
    ssh = fmaf(hv1, hv1, ssh); ssh = fmaf(hv2, hv2, ssh); ssh = fmaf(hv3, hv3, ssh);
    ssh = fmaf(hv4, hv4, ssh); ssh = fmaf(hv5, hv5, ssh); ssh = fmaf(hv6, hv6, ssh); ssh = fmaf(hv7, hv7, ssh);

    const float inv_e = rsqrtf(u8_block_fsum_256_shfl(sse, s_part) / 2048.0f + eps);
    const float inv_h = rsqrtf(u8_block_fsum_256_shfl(ssh, s_part) / 2048.0f + eps);

    ev0 *= inv_e; ev0 *= w_enorm[tid + 0 * 256]; hv0 *= inv_h; hv0 *= wh[tid + 0 * 256];
    ev1 *= inv_e; ev1 *= w_enorm[tid + 1 * 256]; hv1 *= inv_h; hv1 *= wh[tid + 1 * 256];
    ev2 *= inv_e; ev2 *= w_enorm[tid + 2 * 256]; hv2 *= inv_h; hv2 *= wh[tid + 2 * 256];
    ev3 *= inv_e; ev3 *= w_enorm[tid + 3 * 256]; hv3 *= inv_h; hv3 *= wh[tid + 3 * 256];
    ev4 *= inv_e; ev4 *= w_enorm[tid + 4 * 256]; hv4 *= inv_h; hv4 *= wh[tid + 4 * 256];
    ev5 *= inv_e; ev5 *= w_enorm[tid + 5 * 256]; hv5 *= inv_h; hv5 *= wh[tid + 5 * 256];
    ev6 *= inv_e; ev6 *= w_enorm[tid + 6 * 256]; hv6 *= inv_h; hv6 *= wh[tid + 6 * 256];
    ev7 *= inv_e; ev7 *= w_enorm[tid + 7 * 256]; hv7 *= inv_h; hv7 *= wh[tid + 7 * 256];

    float am = fmaxf(fabsf(ev0), fabsf(hv0));
    am = fmaxf(am, fmaxf(fabsf(ev1), fabsf(hv1)));
    am = fmaxf(am, fmaxf(fabsf(ev2), fabsf(hv2)));
    am = fmaxf(am, fmaxf(fabsf(ev3), fabsf(hv3)));
    am = fmaxf(am, fmaxf(fabsf(ev4), fabsf(hv4)));
    am = fmaxf(am, fmaxf(fabsf(ev5), fabsf(hv5)));
    am = fmaxf(am, fmaxf(fabsf(ev6), fabsf(hv6)));
    am = fmaxf(am, fmaxf(fabsf(ev7), fabsf(hv7)));
    const float row_amax = u8_block_max_256_shfl(am, s_part);

    if (row_amax <= 0.0f) {
        if ((tid & 3) == 0) {
            for (int k = 0; k < 8; ++k) {
                dst[(tid + k * 256) >> 2] = 0x80808080u;
                dst[512 + ((tid + k * 256) >> 2)] = 0x80808080u;
            }
        }
        if (tid == 0) { x_scales[b] = 0.0f; x_sums[b] = 4096u * 128u; }
        return;
    }
    const float scale = row_amax * (1.0f / 127.0f);
    const float inv = 127.0f / row_amax;
    uint32_t lsum = 0u;
    auto pack4 = [&](float v, uint32_t* outp, int d_idx) {
        int q = max(-127, min(127, __float2int_rn(v * inv)));
        uint32_t ub = uint32_t(q + 128);
        lsum += ub;
        uint32_t p16 = ub | (__shfl_xor_sync(0xffffffffu, ub, 1) << 8);
        uint32_t hi16 = __shfl_xor_sync(0xffffffffu, p16, 2);
        if ((tid & 3) == 0) outp[d_idx >> 2] = p16 | (hi16 << 16);
    };
    pack4(ev0, dst, tid + 0 * 256); pack4(hv0, dst + 512, tid + 0 * 256);
    pack4(ev1, dst, tid + 1 * 256); pack4(hv1, dst + 512, tid + 1 * 256);
    pack4(ev2, dst, tid + 2 * 256); pack4(hv2, dst + 512, tid + 2 * 256);
    pack4(ev3, dst, tid + 3 * 256); pack4(hv3, dst + 512, tid + 3 * 256);
    pack4(ev4, dst, tid + 4 * 256); pack4(hv4, dst + 512, tid + 4 * 256);
    pack4(ev5, dst, tid + 5 * 256); pack4(hv5, dst + 512, tid + 5 * 256);
    pack4(ev6, dst, tid + 6 * 256); pack4(hv6, dst + 512, tid + 6 * 256);
    pack4(ev7, dst, tid + 7 * 256); pack4(hv7, dst + 512, tid + 7 * 256);
    const uint32_t xsu = u8_block_sum_256_shfl(lsum, s_sum);
    if (tid == 0) { x_scales[b] = scale; x_sums[b] = xsu; }
}

__global__ void __launch_bounds__(256, 4)
imma_u8_eh_concat_compact_4096_kernel(const float* e, const float* h, const float* we, const float* wh,
                                      uint32_t* x, float* sc, uint32_t* su, int hc, float eps) {
    imma_u8_eh_concat_compact_4096_body(e, h, we, wh, x, sc, su, int(blockIdx.x), eps);
}
__global__ void __launch_bounds__(256, 4)
imma_u8_eh_concat_compact_4096_dptrs_kernel(const float* e, const float* const* dh, const float* we, const float* wh,
                                            uint32_t* x, float* sc, uint32_t* su, int hc, float eps) {
    imma_u8_eh_concat_compact_4096_body(e, dh[0], we, wh, x, sc, su, int(blockIdx.x), eps);
}
__global__ void __launch_bounds__(256, 4)
imma_u8_eh_concat_compact_4096_ptrs_kernel(const float* e, ImmaEhHPtrs4 hp, const float* we, const float* wh,
                                           uint32_t* x, float* sc, uint32_t* su, int hc, float eps) {
    imma_u8_eh_concat_compact_4096_body(e, hp.p[0], we, wh, x, sc, su, int(blockIdx.x), eps);
}
"""


# Table-driven 17 single-fault mutants: (id, auditor, old_sub, new_sub, expected_rule)
SINGLE_FAULT_MUTANTS: Tuple[Tuple[str, str, str, str, str], ...] = (
    # R1 mutants (9)
    (
        "M01_R1_GRID_PLUS_1",
        "r1",
        "imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel<<<unsigned(nb_wqkv), 256, 0, s>>>",
        "imma_mixed2_u4u8_prequant_gdn_conv_r2_kernel<<<unsigned(nb_wqkv + 1), 256, 0, s>>>",
        "R1_LAUNCHER_GRID_NOT_NB_WQKV",
    ),
    (
        "M02_R1_DROP_BA_GUARD",
        "r1",
        "if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;",
        "if (nb_wqkv <= 0) return false;",
        "R1_LAUNCHER_MISSING_BA_GUARD",
    ),
    (
        "M03_R1_KEEP_IS_BA",
        "r1",
        "if (blk >= nb_wqkv) return;",
        "const bool is_ba = (blk == nb_wqkv); if (blk > nb_wqkv) return;",
        "R1_KERNEL_STILL_193_IS_BA",
    ),
    (
        "M04_R1_DROP_Z_FALLBACK",
        "r1",
        "const int ba_blk0 = (nb_wqkv - z_start >= ba_n_out) ? z_start : 0;",
        "const int ba_blk0 = z_start;",
        "R1_KERNEL_BA_PIGGYBACK_MAPPING",
    ),
    (
        "M05_R1_DOUBLE_UINT4_WARP0",
        "r1",
        "const uint4 bw = ba_wp[size_t(kt_glob) * 256u];",
        "const uint4 bw = ba_wp[size_t(kt_glob) * 256u]; const uint4 bw_nxt = ba_wp[size_t(kt_glob + 1) * 256u]; (void)bw_nxt;",
        "R1_KERNEL_BA_DOUBLE_UINT4_REG",
    ),
    (
        "M06_R1_DROP_SHFL16_WARP0",
        "r1",
        "ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 16);\n        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 8);\n        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 4);\n        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 2);\n        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 1);\n        ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 16);",
        "ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 8);\n        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 4);\n        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 2);\n        ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 1);",
        "R1_KERNEL_BA_WARP0_SERIAL_AND_SHFL",
    ),
    (
        "M07_R1_SMEM_OVER_2048",
        "r1",
        "    } sm;",
        "    } sm;\n    __shared__ float s_ba_extra[64];",
        "R1_KERNEL_SMEM_OR_HW_HYGIENE",
    ),
    (
        "M08_R1_SIGNED_DP4A",
        "r1",
        "ba_acc0 = __dp4a(bw.x, sm.sx[0 * kStride + ko + 0], ba_acc0);",
        "ba_acc0 = __dp4a(int(bw.x), int(sm.sx[0 * kStride + ko + 0]), int(ba_acc0));",
        "R1_KERNEL_SMEM_OR_HW_HYGIENE",
    ),
    (
        "M09_R1_BA_AFTER_SV_ALIAS",
        "r1",
        "        if (ba_row >= 0 && tid < 32) {\n"
        "            const int kt_grp = tid >> 2;\n"
        "            const int k4_w = tid & 3;\n"
        "            const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(ba_row * 4 + k4_w);\n"
        "#pragma unroll 1\n"
        "            for (int half = 0; half < 2; ++half) {\n"
        "                const int kt_loc = kt_grp + half * 8;\n"
        "                const int kt_glob = p * 16 + kt_loc;\n"
        "                const uint4 bw = ba_wp[size_t(kt_glob) * 256u];\n"
        "                const int ko = kt_loc * 16 + k4_w;\n"
        "                ba_acc0 = __dp4a(bw.x, sm.sx[0 * kStride + ko + 0], ba_acc0);\n"
        "                ba_acc1 = __dp4a(bw.x, sm.sx[1 * kStride + ko + 0], ba_acc1);\n"
        "                ba_acc0 = __dp4a(bw.y, sm.sx[0 * kStride + ko + 4], ba_acc0);\n"
        "                ba_acc1 = __dp4a(bw.y, sm.sx[1 * kStride + ko + 4], ba_acc1);\n"
        "                ba_acc0 = __dp4a(bw.z, sm.sx[0 * kStride + ko + 8], ba_acc0);\n"
        "                ba_acc1 = __dp4a(bw.z, sm.sx[1 * kStride + ko + 8], ba_acc1);\n"
        "                ba_acc0 = __dp4a(bw.w, sm.sx[0 * kStride + ko + 12], ba_acc0);\n"
        "                ba_acc1 = __dp4a(bw.w, sm.sx[1 * kStride + ko + 12], ba_acc1);\n"
        "            }\n"
        "        }",
        "        /* moved ba after sm.sv clobber */",
        "R1_KERNEL_BA_AFTER_SV_CLOBBER",
    ),
    # R2 mutants (8)
    (
        "M10_R2_FLOAT4_LOAD",
        "r2",
        "float e0 = er[tid + 0],",
        "float4 tmp_f4 = reinterpret_cast<const float4*>(er)[tid]; (void)tmp_f4; float e0 = er[tid + 0],",
        "R2_FORBIDDEN_FLOAT4",
    ),
    (
        "M11_R2_LOCAL_ARRAY",
        "r2",
        "float e0 = er[tid + 0],",
        "float e_arr[8]; e_arr[0] = er[tid + 0]; float e0 = e_arr[0],",
        "R2_FORBIDDEN_LOCAL_ARRAY",
    ),
    (
        "M12_R2_REREAD_ER_IN_P2",
        "r2",
        "e0 = (e0 * inv_e) * w_enorm[tid + 0];",
        "e0 = (er[tid + 0] * inv_e) * w_enorm[tid + 0];",
        "R2_NOT_16_SCALARS_1PASS",
    ),
    (
        "M13_R2_REREAD_W_IN_P3",
        "r2",
        "emit_u8_lane(e0, dst, tid + 0);",
        "emit_u8_lane(e0 * w_enorm[tid + 0], dst, tid + 0);",
        "R2_NOT_16_SCALARS_1PASS",
    ),
    (
        "M14_R2_RIGHT_ASSOC_MUL",
        "r2",
        "e0 = (e0 * inv_e) * w_enorm[tid + 0];",
        "e0 = e0 * (inv_e * w_enorm[tid + 0]);",
        "R2_STRIDE256_ORDER_AND_ASSOC",
    ),
    (
        "M15_R2_MISSING_STRIDE256",
        "r2",
        "    float e4 = er[tid + 1024], e5 = er[tid + 1280], e6 = er[tid + 1536], e7 = er[tid + 1792];\n"
        "    float h0 = hr[tid + 0],    h1 = hr[tid + 256],  h2 = hr[tid + 512],  h3 = hr[tid + 768];\n"
        "    float h4 = hr[tid + 1024], h5 = hr[tid + 1280], h6 = hr[tid + 1536], h7 = hr[tid + 1792];",
        "    float e4 = er[tid * 8 + 4], e5 = er[tid * 8 + 5], e6 = er[tid * 8 + 6], e7 = er[tid * 8 + 7];\n"
        "    float h0 = hr[tid * 8 + 0], h1 = hr[tid * 8 + 1], h2 = hr[tid * 8 + 2], h3 = hr[tid * 8 + 3];\n"
        "    float h4 = hr[tid * 8 + 4], h5 = hr[tid * 8 + 5], h6 = hr[tid * 8 + 6], h7 = hr[tid * 8 + 7];",
        "R2_STRIDE256_ORDER_AND_ASSOC",
    ),
    (
        "M16_R2_SHFL_DOWN",
        "r2",
        "const uint32_t b1 = __shfl_xor_sync(0xffffffffu, ub, 1);",
        "const uint32_t b1 = __shfl_down_sync(0xffffffffu, ub, 1);",
        "R2_PACK_ZERO_AND_HW_HYGIENE",
    ),
    (
        "M17_R2_SMEM_OVER_64",
        "r2",
        "__shared__ uint32_t s_sum[8];",
        "__shared__ uint32_t s_sum[8];\n    __shared__ float s_extra[64];",
        "R2_PACK_ZERO_AND_HW_HYGIENE",
    ),
)


# ---------------------------------------------------------------------------
# Unittest Suite
# ---------------------------------------------------------------------------

class TestWaveCdm15cGdn192ctaEh1pass(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.live_src = REPACK_HIP.read_text(encoding="utf-8")

    def test_r1_live_gdn_192cta_audit(self) -> None:
        """[R1] Live imma_repack.hip: GDN proj_conv_r2 must use 192 CTA full-wave + Warp-0 piggyback."""
        errs = audit_r1_gdn_192cta(self.live_src)
        self.assertEqual(
            errs,
            [],
            "R1 live GDN 192-CTA audit failures:\n  " + "\n  ".join(f"{r}: {m}" for r, m in errs),
        )

    def test_r2_live_eh_concat_1pass_audit(self) -> None:
        """[R2] Live imma_repack.hip: eh_concat_compact_4096_body must be 16-scalar 1-pass (0 float4, 0 array)."""
        errs = audit_r2_eh_concat_1pass(self.live_src)
        self.assertEqual(
            errs,
            [],
            "R2 live eh_concat 1-pass audit failures:\n  " + "\n  ".join(f"{r}: {m}" for r, m in errs),
        )

    def test_r1_cpp17_256lane_0ulp_oracle_and_neg_controls(self) -> None:
        """[R1] Compiled C++17 256-lane 0-ULP Oracle (6 CCT cases + 4 negative controls)."""
        res = _compile_and_run_cpp(CPP_R1_ORACLE_SRC, "r1_oracle")
        self.assertEqual(res.returncode, 0, f"R1 oracle failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}")
        self.assertIn("PASS R1_ORACLE", res.stdout)

    def test_r2_cpp17_256lane_0ulp_oracle_and_neg_controls(self) -> None:
        """[R2] Compiled C++17 256-lane 0-ULP + 1x-read Oracle (5 CCT odd-gap cases + 4 negative controls)."""
        res = _compile_and_run_cpp(CPP_R2_ORACLE_SRC, "r2_oracle")
        self.assertEqual(res.returncode, 0, f"R2 oracle failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}")
        self.assertIn("PASS R2_ORACLE", res.stdout)

    def test_r3_meta_qa_2_goldens_and_17_mutants(self) -> None:
        """[R3] Meta-QA: 2 heterogeneous Goldens (0% FP) + 17 single-fault mutants (100% exact kill)."""
        for gname, gsrc in (("GOLDEN_A", GOLDEN_A_SRC), ("GOLDEN_B", GOLDEN_B_SRC)):
            r1e = audit_r1_gdn_192cta(gsrc)
            r2e = audit_r2_eh_concat_1pass(gsrc)
            self.assertEqual(r1e, [], f"{gname} false positive in R1: {r1e}")
            self.assertEqual(r2e, [], f"{gname} false positive in R2: {r2e}")

        escaped: List[str] = []
        for mid, kind, old_sub, new_sub, expected_rule in SINGLE_FAULT_MUTANTS:
            if old_sub not in GOLDEN_A_SRC:
                self.fail(f"Mutant {mid} anchor not found in GOLDEN_A_SRC")
            mutated = GOLDEN_A_SRC.replace(old_sub, new_sub, 1)
            if mid == "M09_R1_BA_AFTER_SV_ALIAS":
                # Also re-insert a late Warp-0 sm.sx read AFTER sm.sv write to simulate real aliasing bug
                late_ba = (
                    "\n    if (ba_row >= 0 && tid < 32) {\n"
                    "        const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base);\n"
                    "        const uint4 bw = ba_wp[0];\n"
                    "        ba_acc0 = __dp4a(bw.x, sm.sx[0], ba_acc0);\n"
                    "    }\n"
                )
                mutated = mutated.replace("    __syncthreads();\n    const int s = tid >> 6;", late_ba + "    __syncthreads();\n    const int s = tid >> 6;", 1)
            elif mid == "M15_R2_MISSING_STRIDE256":
                # Also replace stride-256 offsets in Phase 2 & 3 so mutant genuinely drops stride-256
                for off, k in ((256, 1), (512, 2), (768, 3), (1024, 4), (1280, 5), (1536, 6), (1792, 7)):
                    mutated = mutated.replace(f"tid + {off}", f"tid * 8 + {k}")
            errs = audit_r1_gdn_192cta(mutated) if kind == "r1" else audit_r2_eh_concat_1pass(mutated)
            rules = [r for r, _ in errs]
            if expected_rule not in rules:
                escaped.append(f"{mid}: expected {expected_rule}, got {rules}")
        self.assertEqual(escaped, [], "Escaped mutants:\n  " + "\n  ".join(escaped))

    def test_r3_elf_json_verifier_and_cli(self) -> None:
        """[R3] ELF `.note` JSON verifier + `--elf-json <path>` CLI (PASS and fail-closed over-budget)."""
        # 1) Passing MTGPU `.note` format
        good_mtgpu = {
            f"_Z40{GDN_R2_KERNEL}Pv": {
                ".temp_reg_count": 46, ".private_memory_size": 0, ".global_atomic_count": 0, ".shared_memory_size": 2580
            },
            f"_Z35{EH_WRAPPERS[0]}Pv": {
                ".temp_reg_count": 42, ".private_memory_size": 0, ".global_atomic_count": 0, ".shared_memory_size": 596
            },
            f"_Z41{EH_WRAPPERS[1]}Pv": {
                ".temp_reg_count": 43, ".private_memory_size": 0, ".global_atomic_count": 0, ".shared_memory_size": 596
            },
            f"_Z40{EH_WRAPPERS[2]}Pv": {
                ".temp_reg_count": 44, ".private_memory_size": 0, ".global_atomic_count": 0, ".shared_memory_size": 596
            },
        }
        self.assertEqual(audit_elf_json(good_mtgpu), [])

        # 2) Passing list shorthand format
        good_list = {"kernels": [
            {"name": k, "vgpr": 48, "priv": 0, "atom": 0, "smem": 3072} for k in ELF_TARGET_KERNELS
        ]}
        self.assertEqual(audit_elf_json(good_list), [])

        # 3) Fail-closed table: over-VGPR, nonzero priv, nonzero atom, over-SMEM, missing kernel
        bad_cases = [
            ("vgpr_49", {"vgpr": 49, "priv": 0, "atom": 0, "smem": 2580}, "R3_ELF_VGPR_OVER_48"),
            ("priv_16", {"vgpr": 44, "priv": 16, "atom": 0, "smem": 596}, "R3_ELF_PRIV_NONZERO"),
            ("atom_1", {"vgpr": 44, "priv": 0, "atom": 1, "smem": 596}, "R3_ELF_ATOM_NONZERO"),
            ("smem_3100", {"vgpr": 44, "priv": 0, "atom": 0, "smem": 3100}, "R3_ELF_SMEM_OVER_3072"),
        ]
        for label, bad_entry, exp_rule in bad_cases:
            payload = {k: {"vgpr": 42, "priv": 0, "atom": 0, "smem": 600} for k in ELF_TARGET_KERNELS}
            payload[GDN_R2_KERNEL] = bad_entry
            rules = [r for r, _ in audit_elf_json(payload)]
            self.assertIn(exp_rule, rules, f"ELF bad case {label} expected {exp_rule}, got {rules}")

        missing_payload = {k: {"vgpr": 42, "priv": 0, "atom": 0, "smem": 600} for k in ELF_TARGET_KERNELS[:-1]}
        self.assertIn("R3_ELF_KERNEL_MISSING", [r for r, _ in audit_elf_json(missing_payload)])

        # 4) Subprocess CLI check for `--elf-json <path>`
        with tempfile.TemporaryDirectory(prefix="cdm15c_elf_cli_") as tmp:
            ok_p = Path(tmp) / "ok.json"
            bad_p = Path(tmp) / "bad.json"
            ok_p.write_text(json.dumps(good_mtgpu), encoding="utf-8")
            bad_d = dict(good_mtgpu)
            bad_d[f"_Z40{GDN_R2_KERNEL}Pv"] = {
                ".temp_reg_count": 50, ".private_memory_size": 0, ".global_atomic_count": 0, ".shared_memory_size": 2580
            }
            bad_p.write_text(json.dumps(bad_d), encoding="utf-8")

            r_ok = subprocess.run([sys.executable, __file__, "--elf-json", str(ok_p)], capture_output=True, text=True)
            self.assertEqual(r_ok.returncode, 0, f"CLI ok failed: {r_ok.stdout} {r_ok.stderr}")
            r_bad = subprocess.run([sys.executable, __file__, "--elf-json", str(bad_p)], capture_output=True, text=True)
            self.assertNotEqual(r_bad.returncode, 0, "CLI bad unexpectedly exited 0")
            self.assertIn("R3_ELF_VGPR_OVER_48", r_bad.stdout + r_bad.stderr)


def _run_elf_cli(elf_json_path: str) -> int:
    data = json.loads(Path(elf_json_path).read_text(encoding="utf-8"))
    errs = audit_elf_json(data)
    if errs:
        for rule, msg in errs:
            print(f"FAIL [{rule}] {msg}", file=sys.stderr)
        return 1
    print(f"PASS: all {len(ELF_TARGET_KERNELS)} CDM-15C kernels satisfy <=48 VGPR, 0 priv, 0 atom, <=3072B SMEM.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--elf-json", dest="elf_json", default=None)
    ns, rest = parser.parse_known_args(sys.argv[1:])
    if ns.elf_json is not None:
        sys.exit(_run_elf_cli(ns.elf_json))
    unittest.main(argv=[sys.argv[0]] + rest)
