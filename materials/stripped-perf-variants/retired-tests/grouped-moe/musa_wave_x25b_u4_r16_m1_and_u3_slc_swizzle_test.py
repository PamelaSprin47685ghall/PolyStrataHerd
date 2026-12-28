#!/usr/bin/env python3
"""Wave X25-B independent adversarial QA suite (pure CPU).

Contract under test (features/grouped-moe/src/imma_u4_experts.hip):
  1. Fail-closed toggles:
     - imma_musa_u4_dense_r16_m1_enabled() reads HERD_MUSA_U4_DENSE_R16_M1
     - imma_musa_u3_lmhead_slc_swizzle_enabled() reads HERD_MUSA_U3_LMHEAD_SLC_SWIZZLE
     Both: unset / "" / "1" -> true, "0" -> false, invalid -> stderr + abort.
  2. B1: in imma_u4_dense_decode_prequant, BEFORE `const bool use_m4 = ...;`,
     rows 9..16 & (n_pad & 15)==0 & toggle ON -> imma_u4_c64_direct_decode_kernel<1, false, 2>
     with grid (n_pad / 16), 128 threads, return true. Legacy use_m4/use_m2 fallbacks retained.
  3. B2: U3 dense rN kernels gain `bool SWIZZLE_XY = false`:
     - imma_u3_g256_dense_rN_prequant_kernel<R, SWIZZLE_XY = false>
     - imma_u3_g256_dense_rN_argmax_kernel<R, INLINE_F32 = false, SWIZZLE_XY = false>
     b64 = SWIZZLE_XY ? blockIdx.y : blockIdx.x
     row_base = (SWIZZLE_XY ? blockIdx.x : blockIdx.y) * R
     only 2 blockIdx mapping expressions (4 blockIdx tokens), 0 other blockIdx refs.
     Host dispatch uses dim3(n_rb, blocks) under toggle, preserves legacy dim3(blocks, n_rb) fallback.
"""

import hashlib
import os
import pathlib
import re
import subprocess
import sys
import unittest
from typing import Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP_PATH = REPO_ROOT / "features/grouped-moe/src/imma_u4_experts.hip"
CACHE_DIR = pathlib.Path("/tmp/herd_qa_x25b_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Source parsing helpers
# ---------------------------------------------------------------------------

def strip_comments(s: str) -> str:
    out: List[str] = []
    i, n = 0, len(s)
    state = "normal"
    while i < n:
        c = s[i]
        if state == "normal":
            if c == "/" and i + 1 < n and s[i + 1] == "/":
                state = "line"
                i += 2
                continue
            if c == "/" and i + 1 < n and s[i + 1] == "*":
                state = "block"
                i += 2
                continue
            if c == '"':
                state = "str"
                out.append(c)
                i += 1
                continue
            if c == "'":
                state = "chr"
                out.append(c)
                i += 1
                continue
            out.append(c)
            i += 1
        elif state == "line":
            if c == "\n":
                out.append("\n")
                state = "normal"
            i += 1
        elif state == "block":
            if c == "*" and i + 1 < n and s[i + 1] == "/":
                state = "normal"
                i += 2
            else:
                if c == "\n":
                    out.append("\n")
                i += 1
        elif state == "str":
            out.append(c)
            i += 1
            if c == "\\" and i < n:
                out.append(s[i])
                i += 1
            elif c == '"':
                state = "normal"
        elif state == "chr":
            out.append(c)
            i += 1
            if c == "\\" and i < n:
                out.append(s[i])
                i += 1
            elif c == "'":
                state = "normal"
    return "".join(out)


def find_matching(s: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    if open_pos < 0 or open_pos >= len(s) or s[open_pos] != open_ch:
        return -1
    depth = 0
    i = open_pos
    n = len(s)
    while i < n:
        c = s[i]
        if c == '"':
            i += 1
            while i < n:
                ch = s[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == '"':
                    break
            continue
        if c == "'":
            i += 1
            while i < n:
                ch = s[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == "'":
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


def extract_fn(src: str, name: str) -> Tuple[Optional[str], Optional[str], int, int]:
    """Locate a top-level function definition by name; return (header, body, start, end)."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = find_matching(src, lp, "(", ")")
        if rp < 0:
            continue
        j = rp + 1
        while j < len(src) and src[j].isspace():
            j += 1
        if src.startswith("noexcept", j):
            j += len("noexcept")
            while j < len(src) and src[j].isspace():
                j += 1
        if j >= len(src) or src[j] != "{":
            continue
        rb = find_matching(src, j, "{", "}")
        if rb < 0:
            continue
        line_start = src.rfind("\n", 0, m.start()) + 1
        cur = line_start
        while cur > 0:
            prev_end = cur - 1
            prev_start = src.rfind("\n", 0, prev_end) + 1
            prev_line = src[prev_start:prev_end].strip()
            if not prev_line:
                break
            if (prev_line.endswith(";") or prev_line.endswith("}")
                    or prev_line.endswith("{") or prev_line.startswith("#")):
                break
            if (prev_line.startswith("template") or "__global__" in prev_line
                    or "__launch_bounds__" in prev_line or prev_line.startswith("static ")
                    or prev_line.startswith("inline ")):
                cur = prev_start
            else:
                break
        header = src[cur:rb + 1].strip()
        body = src[j + 1:rb]
        return header, body, cur, rb + 1
    return None, None, -1, -1


def compact(s: str) -> str:
    return re.sub(r"\s+", "", s)


def iter_if_blocks(text: str):
    """Yield (if_pos, cond, then_start, then_end, then_block) for each `if (...) { ... }`."""
    for m in re.finditer(r"\bif\s*\(", text):
        lp = m.end() - 1
        rp = find_matching(text, lp, "(", ")")
        if rp < 0:
            continue
        cond = text[lp + 1:rp]
        j = rp + 1
        while j < len(text) and text[j].isspace():
            j += 1
        if j < len(text) and text[j] == "{":
            rb = find_matching(text, j, "{", "}")
            if rb < 0:
                continue
            yield (m.start(), cond, j + 1, rb, text[j + 1:rb])


def parse_if_stmt_at(text: str, if_pos: int) -> Optional[Tuple[str, str, int, int]]:
    """Parse `if (cond) { ... }` at if_pos; return (cond, then_block, then_start, then_end)."""
    m = re.match(r"\s*if\s*\(", text[if_pos:])
    if not m:
        return None
    lp = if_pos + m.end() - 1
    rp = find_matching(text, lp, "(", ")")
    if rp < 0:
        return None
    cond = text[lp + 1:rp]
    j = rp + 1
    while j < len(text) and text[j].isspace():
        j += 1
    if j < len(text) and text[j] == "{":
        rb = find_matching(text, j, "{", "}")
        if rb < 0:
            return None
        return cond, text[j + 1:rb], j + 1, rb
    semi = text.find(";", j)
    if semi < 0:
        return None
    return cond, text[j:semi], j, semi + 1


# ---------------------------------------------------------------------------
# Static contract audit
# ---------------------------------------------------------------------------

ENV_SPECS = [
    ("M1", "imma_musa_u4_dense_r16_m1_enabled", "HERD_MUSA_U4_DENSE_R16_M1"),
    ("SWIZ", "imma_musa_u3_lmhead_slc_swizzle_enabled", "HERD_MUSA_U3_LMHEAD_SLC_SWIZZLE"),
]


def audit_env_fn(src: str, prefix: str, fn_name: str, env_var: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    header, body, _, _ = extract_fn(src, fn_name)
    if header is None or body is None:
        errs.append((f"R1_{prefix}_ENV_FN_MISSING", f"missing {fn_name}"))
        return errs
    if not re.search(rf'getenv\s*\(\s*"{re.escape(env_var)}"\s*\)', body):
        errs.append((f"R1_{prefix}_ENV_VAR_MISSING", f"{fn_name} does not read {env_var} via getenv()"))
    if not re.search(r"\breturn\s+true\s*;", body):
        errs.append((f"R1_{prefix}_ENV_DEFAULT_OFF", f"{fn_name} has no return true;"))
    # Contract says unset / "" -> true. Accept idiomatic guard forms.
    default_true_pat = re.compile(
        r"if\s*\(\s*(?:!\s*v\b|v\s*==\s*(?:nullptr|NULL|0)|!\s*\*v\b)[^)]*\)\s*(?:\{\s*)?return\s+true\s*;"
    )
    if not default_true_pat.search(body):
        errs.append((f"R1_{prefix}_ENV_DEFAULT_OFF",
                     f"{fn_name} does not return true for unset/empty environment value"))
    if not re.search(r"\breturn\s+false\s*;", body):
        errs.append((f"R1_{prefix}_ENV_DISABLE_MISSING", f"{fn_name} has no return false;"))
    if not re.search(r"(?:std::)?abort\s*\(", body):
        errs.append((f"R1_{prefix}_ENV_NO_ABORT", f"{fn_name} missing abort()"))
    if "stderr" not in body:
        errs.append((f"R1_{prefix}_ENV_NO_STDERR", f"{fn_name} missing stderr diagnostic"))
    return errs


def audit_swizzle_kernel(
    src: str,
    kernel_name: str,
    template_pat: str,
    prefix: str,
    template_bad_code: str,
) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    header, body, _, _ = extract_fn(src, kernel_name)
    if header is None or body is None:
        errs.append((f"R1_{prefix}_KERNEL_MISSING", f"missing {kernel_name}"))
        return errs
    if not re.search(template_pat, header):
        errs.append((template_bad_code, f"{kernel_name} template header does not match contract"))
    m_b64 = re.search(r"\bconst\s+int\s+b64\s*=\s*([^;]+);", body)
    m_rb = re.search(r"\bconst\s+int\s+row_base\s*=\s*([^;]+);", body)
    b64_pat = re.compile(
        r"^\s*SWIZZLE_XY\s*\?\s*(?:int\s*\(\s*)?blockIdx\.y(?:\s*\))?\s*:\s*"
        r"(?:int\s*\(\s*)?blockIdx\.x(?:\s*\))?\s*$"
    )
    rb_pat = re.compile(
        r"^\s*\(?\s*SWIZZLE_XY\s*\?\s*(?:int\s*\(\s*)?blockIdx\.x(?:\s*\))?\s*:\s*"
        r"(?:int\s*\(\s*)?blockIdx\.y(?:\s*\))?\s*\)?\s*\*\s*R\s*$"
    )
    if m_b64 is None or not b64_pat.match(m_b64.group(1)):
        errs.append((f"R1_{prefix}_B64_MAP_BAD", f"{kernel_name} b64 swizzle mapping is wrong"))
    if m_rb is None or not rb_pat.match(m_rb.group(1)):
        errs.append((f"R1_{prefix}_ROWBASE_MAP_BAD", f"{kernel_name} row_base swizzle mapping is wrong"))
    n_blockidx = len(re.findall(r"\bblockIdx\b", body))
    if n_blockidx != 4:
        errs.append((f"R1_{prefix}_EXTRA_BLOCKIDX",
                     f"{kernel_name} must have exactly 4 blockIdx tokens (2 ternary mappings), got {n_blockidx}"))
    if not re.search(r"__shared__\s+uint32_t\s+sx\s*\[", body) and not re.search(r"__shared__\s+union", body):
        errs.append((f"R1_{prefix}_SMEM_CHANGED", f"{kernel_name} SMEM declaration changed unexpectedly"))
    if "SWIZZLE_XY" in body and "__shared__" in body:
        # Ensure swizzle flag does not participate in SMEM declarations (zero extra SMEM).
        for sm_line in re.findall(r"__shared__[^;]+;", body):
            if "SWIZZLE_XY" in sm_line:
                errs.append((f"R1_{prefix}_EXTRA_SMEM", f"{kernel_name} added swizzle-dependent SMEM"))
    return errs


def audit_b1(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    header, body, _, _ = extract_fn(src, "imma_u4_dense_decode_prequant")
    if header is None or body is None:
        errs.append(("R1_B1_HOST_MISSING", "missing imma_u4_dense_decode_prequant"))
        return errs
    m_use_m4 = re.search(r"\bconst\s+bool\s+use_m4\s*=", body)
    pos_use_m4 = m_use_m4.start() if m_use_m4 else -1
    b1_blocks = []
    for if_pos, cond, tstart, tend, then_block in iter_if_blocks(body):
        if ("imma_musa_u4_dense_r16_m1_enabled" in cond and "cx.rows" in cond):
            b1_blocks.append((if_pos, cond, then_block))
    if not b1_blocks:
        errs.append(("R1_B1_DISPATCH_MISSING", "B1 rows 9..16 early <1,false,2> dispatch block not found"))
    else:
        if_pos, cond, then_block = b1_blocks[0]
        c = compact(cond)
        cond_ok = (
            "cx.rows>=9" in c and "cx.rows<=16" in c
            and "(n_pad&15)==0" in c and "imma_musa_u4_dense_r16_m1_enabled()" in c
        )
        if not cond_ok:
            errs.append(("R1_B1_COND_BAD", f"B1 guard condition mismatch: `{cond.strip()}`"))
        if pos_use_m4 < 0:
            errs.append(("R1_B1_USE_M4_MISSING", "const bool use_m4 missing in imma_u4_dense_decode_prequant"))
        elif if_pos > pos_use_m4:
            errs.append(("R1_B1_AFTER_USE_M4", "B1 dispatch block must appear before `const bool use_m4 = ...;`"))
        if not re.search(r"\breturn\s+true\s*;", then_block):
            errs.append(("R1_B1_NO_RETURN", "B1 block must return true;"))
        m_launch = re.search(
            r"imma_u4_c64_direct_decode_kernel\s*<\s*1\s*,\s*false\s*,\s*2\s*>\s*"
            r"<<<([^>]+)>>>\s*\(",
            then_block,
        )
        if m_launch is None:
            if "imma_u4_c64_direct_decode_kernel" in then_block:
                errs.append(("R1_B1_TEMPLATE_BAD",
                             "B1 launch must use imma_u4_c64_direct_decode_kernel<1, false, 2>"))
            else:
                errs.append(("R1_B1_LAUNCH_MISSING", "B1 block missing <1, false, 2> launch"))
        else:
            args = [a.strip() for a in m_launch.group(1).split(",")]
            if len(args) < 2 or compact(args[1]) != "128":
                errs.append(("R1_B1_THREADS_BAD", f"B1 launch must use 128 threads, got `{m_launch.group(1)}`"))
            grid_expr = args[0].strip()
            g = compact(grid_expr)
            grid_ok = False
            if "n_pad/16" in g:
                grid_ok = True
            elif re.fullmatch(r"[A-Za-z_]\w*", g):
                # Resolve identifier defined inside the B1 block to n_pad / 16
                m_def = re.search(
                    rf"\b(?:const\s+)?(?:int|unsigned|size_t)\s+{re.escape(g)}\s*=\s*([^;]+);",
                    then_block,
                )
                if m_def is not None and "n_pad/16" in compact(m_def.group(1)):
                    grid_ok = True
            if not grid_ok:
                errs.append(("R1_B1_GRID_BAD", f"B1 launch grid must be n_pad / 16 (got `{grid_expr}`)"))
    # Fallback retention
    if pos_use_m4 < 0:
        errs.append(("R1_B1_FALLBACK_REMOVED", "use_m4 fallback declaration removed"))
    if not re.search(r"\bconst\s+bool\s+use_m2\s*=", body):
        errs.append(("R1_B1_FALLBACK_REMOVED", "use_m2 fallback declaration removed"))
    if not re.search(r"imma_u4_c64_direct_decode_kernel\s*<\s*4\s*,\s*false\s*,\s*2\s*>", body):
        errs.append(("R1_B1_FALLBACK_REMOVED", "legacy <4, false, 2> fallback removed"))
    if not re.search(r"imma_u4_c64_direct_decode_kernel\s*<\s*2\s*,\s*false\s*,\s*2\s*>", body):
        errs.append(("R1_B1_FALLBACK_REMOVED", "legacy <2, false, 2> fallback removed"))
    return errs


def audit_b2_hosts(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    # ---- U3 prequant host (imma_u4_dense_decode_prequant w.is_u3 block) ----
    header, body, _, _ = extract_fn(src, "imma_u4_dense_decode_prequant")
    if header is None or body is None:
        errs.append(("R1_U3_HOST_MISSING", "missing imma_u4_dense_decode_prequant"))
    else:
        u3_block = None
        for if_pos, cond, tstart, tend, then_block in iter_if_blocks(body):
            if compact(cond) == "w.is_u3":
                u3_block = then_block
                break
        if u3_block is None:
            errs.append(("R1_U3_HOST_BLOCK_MISSING", "missing if (w.is_u3) block"))
        else:
            swiz_if = None
            for if_pos, cond, tstart, tend, then_block in iter_if_blocks(u3_block):
                if "imma_musa_u3_lmhead_slc_swizzle_enabled" in cond:
                    swiz_if = (if_pos, cond, then_block)
                    break
            if swiz_if is None:
                errs.append(("R1_U3_HOST_SWIZZLE_MISSING",
                             "w.is_u3 block missing slc-swizzle dispatch"))
            else:
                sif_pos, scond, sthen = swiz_if
                sc = compact(scond)
                guard_ok = (("cx.rows>4" in sc or "cx.rows>=5" in sc)
                            and "imma_musa_u3_lmhead_slc_swizzle_enabled()" in sc)
                if not guard_ok:
                    errs.append(("R1_U3_HOST_SWIZZLE_GUARD_BAD",
                                 f"w.is_u3 swizzle guard must require cx.rows > 4 + toggle: `{scond.strip()}`"))
                m_swiz = re.search(
                    r"imma_u3_g256_dense_rN_prequant_kernel\s*<\s*4\s*,\s*true\s*>\s*"
                    r"<<<([^>]+)>>>\s*\(",
                    sthen,
                )
                if m_swiz is None:
                    errs.append(("R1_U3_HOST_SWIZZLE_TEMPLATE_BAD",
                                 "w.is_u3 swizzle branch must launch rN_prequant<4, true>"))
                else:
                    dargs = compact(m_swiz.group(1))
                    # expect dim3(unsigned((cx.rows + 3) / 4), unsigned(blocks)), 256
                    if "dim3(unsigned((cx.rows+3)/4),unsigned(blocks))" not in dargs:
                        errs.append(("R1_U3_HOST_SWIZZLE_GRID_BAD",
                                     f"w.is_u3 swizzle launch grid must be dim3((cx.rows+3)/4, blocks): `{m_swiz.group(1)}`"))
                m_legacy = re.search(
                    r"imma_u3_g256_dense_rN_prequant_kernel\s*<\s*4\s*>\s*<<<([^>]+)>>>\s*\(",
                    u3_block,
                )
                if m_legacy is None:
                    errs.append(("R1_U3_HOST_LEGACY_R4_MISSING",
                                 "w.is_u3 block lost legacy non-swizzled rN_prequant<4> fallback"))
                else:
                    ldargs = compact(m_legacy.group(1))
                    if "dim3(unsigned(blocks),unsigned((cx.rows+3)/4))" not in ldargs:
                        errs.append(("R1_U3_HOST_LEGACY_GRID_BAD",
                                     "legacy rN_prequant<4> grid must remain dim3(blocks, (cx.rows+3)/4)"))
                    m_logits = re.search(r"imma_u3_g256_dense_r8_16row_logits_kernel", u3_block)
                    if m_logits is not None and sif_pos < m_logits.start():
                        errs.append(("R1_U3_HOST_SWIZZLE_ORDER_BAD",
                                     "w.is_u3 swizzle dispatch must come after r8_16row_logits check"))
                    if sif_pos > m_legacy.start():
                        errs.append(("R1_U3_HOST_SWIZZLE_ORDER_BAD",
                                     "w.is_u3 swizzle dispatch must precede legacy rN_prequant<4> fallback"))

    # ---- LM-head argmax host (imma_u3_lmhead_argmax !launched_r8_fast block) ----
    lh_hdr, lh_body, _, _ = extract_fn(src, "imma_u3_lmhead_argmax")
    if lh_hdr is None or lh_body is None:
        errs.append(("R1_LMHEAD_HOST_MISSING", "missing imma_u3_lmhead_argmax"))
        return errs
    not_fast = None
    for if_pos, cond, tstart, tend, then_block in iter_if_blocks(lh_body):
        if compact(cond) == "!launched_r8_fast":
            not_fast = (tstart, tend, then_block)
            break
    if not_fast is None:
        errs.append(("R1_LMHEAD_NOT_FAST_BLOCK_MISSING", "missing if (!launched_r8_fast) block"))
        return errs
    nf_start, nf_end, nf_text = not_fast

    def _check_else_block(container: str, after_pos: int) -> Optional[str]:
        tail = container[after_pos:]
        m_el = re.match(r"\s*else\b", tail)
        if not m_el:
            return None
        p = after_pos + m_el.end()
        while p < len(container) and container[p].isspace():
            p += 1
        if p < len(container) and container[p] == "{":
            rb = find_matching(container, p, "{", "}")
            return container[p + 1:rb] if rb > p else None
        return None

    # Support both semantically equivalent dispatch layouts inside `if (!launched_r8_fast)`:
    #   Layout A (nested, DRY): `if (rows <= 4 || split4) { if (rows > 4 && swiz) <4,false,true> else <4> } else { r8 }`
    #   Layout B (flat):        `if (rows > 4 && split4 && swiz) <4,false,true> else if (rows <= 4 || split4) <4> else { r8 }`
    top_ifs = list(iter_if_blocks(nf_text))
    outer_split4 = None
    for if_pos, cond, tstart, tend, then_block in top_ifs:
        if "imma_musa_u3_lmhead_r8_split4_enabled" in cond and "imma_musa_u3_lmhead_slc_swizzle_enabled" not in cond:
            outer_split4 = (if_pos, cond, tstart, tend, then_block)
            break

    if outer_split4 is not None and "imma_musa_u3_lmhead_slc_swizzle_enabled" in outer_split4[4]:
        # Layout A: nested inside `if (rows <= 4 || split4)`
        _, ocond, _, oend, othen = outer_split4
        oc = compact(ocond)
        if not (("rows<=4" in oc) and ("imma_musa_u3_lmhead_r8_split4_enabled()" in oc)):
            errs.append(("R1_LMHEAD_LEGACY_GUARD_BAD",
                         f"outer split4 guard must be rows<=4 || split4: `{ocond.strip()}`"))
        inner_swiz = None
        for ipos, icond, istart, iend, ithen in iter_if_blocks(othen):
            if "imma_musa_u3_lmhead_slc_swizzle_enabled" in icond:
                inner_swiz = (ipos, icond, istart, iend, ithen)
                break
        if inner_swiz is None:
            errs.append(("R1_LMHEAD_SWIZZLE_MISSING",
                         "outer split4 block missing inner slc-swizzle rN<4,false,true> dispatch"))
        else:
            _, scond, _, stend, sthen = inner_swiz
            sc = compact(scond)
            if not (("rows>4" in sc or "rows>=5" in sc) and "imma_musa_u3_lmhead_slc_swizzle_enabled()" in sc):
                errs.append(("R1_LMHEAD_SWIZZLE_GUARD_BAD",
                             f"nested argmax swizzle guard must require rows>4 + swizzle: `{scond.strip()}`"))
            m_swiz = re.search(
                r"imma_u3_g256_dense_rN_argmax_kernel\s*<\s*4\s*,\s*false\s*,\s*true\s*>\s*"
                r"<<<([^>]+)>>>\s*\(",
                sthen,
            )
            if m_swiz is None:
                errs.append(("R1_LMHEAD_SWIZZLE_TEMPLATE_BAD",
                             "argmax swizzle branch must launch rN_argmax<4, false, true>"))
            elif "dim3(unsigned((rows+3)/4),unsigned(blocks))" not in compact(m_swiz.group(1)):
                errs.append(("R1_LMHEAD_SWIZZLE_GRID_BAD",
                             f"argmax swizzle launch grid must be dim3((rows+3)/4, blocks): `{m_swiz.group(1)}`"))
            ethen = _check_else_block(othen, stend + 1)
            if ethen is None:
                errs.append(("R1_LMHEAD_LEGACY_R4_MISSING", "nested swizzle if must be followed by else legacy <4>"))
            else:
                m_leg = re.search(
                    r"imma_u3_g256_dense_rN_argmax_kernel\s*<\s*4\s*>\s*<<<([^>]+)>>>\s*\(",
                    ethen,
                )
                if m_leg is None:
                    errs.append(("R1_LMHEAD_LEGACY_R4_MISSING",
                                 "nested legacy else must launch non-swizzled rN_argmax<4>"))
                elif "dim3(unsigned(blocks),unsigned((rows+3)/4))" not in compact(m_leg.group(1)):
                    errs.append(("R1_LMHEAD_LEGACY_GRID_BAD",
                                 "legacy rN_argmax<4> grid must remain dim3(blocks, (rows+3)/4)"))
        ethen2 = _check_else_block(nf_text, oend + 1)
        if ethen2 is None or not re.search(r"\bimma_u3_g256_dense_r8_argmax_kernel\b", ethen2):
            errs.append(("R1_LMHEAD_R8_FALLBACK_MISSING",
                         "outer split4 if must be followed by else r8_argmax fallback"))
        elif "dim3(unsigned(blocks),unsigned((rows+7)/8))" not in compact(ethen2):
            errs.append(("R1_LMHEAD_R8_FALLBACK_GRID_BAD",
                         "r8_argmax grid must remain dim3(blocks, (rows+7)/8)"))
    else:
        # Layout B: flat `if (rows > 4 && split4 && swiz) ... else if (rows <= 4 || split4) ... else ...`
        swiz_info = None
        for if_pos, cond, tstart, tend, then_block in top_ifs:
            if "imma_musa_u3_lmhead_slc_swizzle_enabled" in cond:
                swiz_info = (if_pos, cond, tstart, tend, then_block)
                break
        if swiz_info is None:
            errs.append(("R1_LMHEAD_SWIZZLE_MISSING",
                         "!launched_r8_fast block missing slc-swizzle rN<4,false,true> dispatch"))
        else:
            sif_pos, scond, ststart, stend, sthen = swiz_info
            sc = compact(scond)
            guard_ok = (("rows>4" in sc or "rows>=5" in sc)
                        and "imma_musa_u3_lmhead_r8_split4_enabled()" in sc
                        and "imma_musa_u3_lmhead_slc_swizzle_enabled()" in sc)
            if not guard_ok:
                errs.append(("R1_LMHEAD_SWIZZLE_GUARD_BAD",
                             f"argmax swizzle guard must require rows>4 + split4 + swizzle: `{scond.strip()}`"))
            m_swiz = re.search(
                r"imma_u3_g256_dense_rN_argmax_kernel\s*<\s*4\s*,\s*false\s*,\s*true\s*>\s*"
                r"<<<([^>]+)>>>\s*\(",
                sthen,
            )
            if m_swiz is None:
                errs.append(("R1_LMHEAD_SWIZZLE_TEMPLATE_BAD",
                             "argmax swizzle branch must launch rN_argmax<4, false, true>"))
            else:
                dargs = compact(m_swiz.group(1))
                if "dim3(unsigned((rows+3)/4),unsigned(blocks))" not in dargs:
                    errs.append(("R1_LMHEAD_SWIZZLE_GRID_BAD",
                                 f"argmax swizzle launch grid must be dim3((rows+3)/4, blocks): `{m_swiz.group(1)}`"))
            tail = nf_text[stend + 1:]
            m_else = re.match(r"\s*else\b", tail)
            if not m_else:
                errs.append(("R1_LMHEAD_LEGACY_R4_MISSING", "swizzle if must be followed by else-if legacy branch"))
            else:
                pos_after_else = stend + 1 + m_else.end()
                while pos_after_else < len(nf_text) and nf_text[pos_after_else].isspace():
                    pos_after_else += 1
                if nf_text.startswith("if", pos_after_else):
                    parsed = parse_if_stmt_at(nf_text, pos_after_else)
                    if parsed is None:
                        errs.append(("R1_LMHEAD_LEGACY_R4_MISSING", "failed to parse legacy else-if"))
                    else:
                        econd, ethen, etstart, etend = parsed
                        ec = compact(econd)
                        if not (("rows<=4" in ec) and ("imma_musa_u3_lmhead_r8_split4_enabled" in ec)):
                            errs.append(("R1_LMHEAD_LEGACY_GUARD_BAD",
                                         f"legacy else-if guard must be rows<=4 || split4: `{econd.strip()}`"))
                        m_leg = re.search(
                            r"imma_u3_g256_dense_rN_argmax_kernel\s*<\s*4\s*>\s*<<<([^>]+)>>>\s*\(",
                            ethen,
                        )
                        if m_leg is None:
                            errs.append(("R1_LMHEAD_LEGACY_R4_MISSING",
                                         "legacy else-if must launch non-swizzled rN_argmax<4>"))
                        elif "dim3(unsigned(blocks),unsigned((rows+3)/4))" not in compact(m_leg.group(1)):
                            errs.append(("R1_LMHEAD_LEGACY_GRID_BAD",
                                         "legacy rN_argmax<4> grid must remain dim3(blocks, (rows+3)/4)"))
                        ethen2 = _check_else_block(nf_text, etend + 1)
                        if ethen2 is None or not re.search(r"\bimma_u3_g256_dense_r8_argmax_kernel\b", ethen2):
                            errs.append(("R1_LMHEAD_R8_FALLBACK_MISSING",
                                         "legacy else-if must be followed by else r8_argmax fallback"))
                        elif "dim3(unsigned(blocks),unsigned((rows+7)/8))" not in compact(ethen2):
                            errs.append(("R1_LMHEAD_R8_FALLBACK_GRID_BAD",
                                         "r8_argmax grid must remain dim3(blocks, (rows+7)/8)"))
                else:
                    errs.append(("R1_LMHEAD_LEGACY_R4_MISSING", "expected else-if legacy branch after swizzle"))
    return errs


def audit_static(hip_raw: str) -> List[Tuple[str, str]]:
    src = strip_comments(hip_raw)
    errs: List[Tuple[str, str]] = []
    for prefix, fn_name, env_var in ENV_SPECS:
        errs += audit_env_fn(src, prefix, fn_name, env_var)
    errs += audit_swizzle_kernel(
        src,
        "imma_u3_g256_dense_rN_prequant_kernel",
        r"template\s*<\s*int\s+R\s*,\s*bool\s+SWIZZLE_XY\s*=\s*false\s*>",
        "PREQ",
        "R1_PREQ_TEMPLATE_BAD",
    )
    errs += audit_swizzle_kernel(
        src,
        "imma_u3_g256_dense_rN_argmax_kernel",
        r"template\s*<\s*int\s+R\s*,\s*bool\s+INLINE_F32\s*=\s*false\s*,\s*bool\s+SWIZZLE_XY\s*=\s*false\s*>",
        "ARGMAX",
        "R1_ARGMAX_TEMPLATE_BAD",
    )
    errs += audit_b1(src)
    errs += audit_b2_hosts(src)
    return errs


# ---------------------------------------------------------------------------
# C++ build/run helpers
# ---------------------------------------------------------------------------

def compile_cpp(code: str, tag: str, flags: Optional[List[str]] = None) -> pathlib.Path:
    flags = flags or []
    h = hashlib.sha256((tag + "\n" + " ".join(flags) + "\n" + code).encode()).hexdigest()[:20]
    cpp = CACHE_DIR / f"{tag}_{h}.cpp"
    exe = CACHE_DIR / f"{tag}_{h}"
    if not exe.exists():
        cpp.write_text(code)
        cmd = ["g++", "-std=c++20", "-O1", *flags, str(cpp), "-o", str(exe)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise RuntimeError(f"g++ failed for {tag} rc={r.returncode}:\n{r.stderr[:3000]}")
    return exe


# ---------------------------------------------------------------------------
# R1 live static contract
# ---------------------------------------------------------------------------

class TestWaveX25bU4R16M1AndU3SlcSwizzle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hip_raw = HIP_PATH.read_text()

    def test_r1_static_contract_audit_live(self):
        errs = audit_static(self.hip_raw)
        if errs:
            self.fail(f"R1 static contract violated ({len(errs)}):\n  - "
                      + "\n  - ".join(f"{c}: {m}" for c, m in errs))

    # -----------------------------------------------------------------------
    # R2 20-point fail-closed CCT (two toggles x 10 env values)
    # -----------------------------------------------------------------------
    def test_r2_fail_closed_env_cct_20_points(self):
        src = strip_comments(self.hip_raw)
        fn_srcs = []
        for _, fn_name, _ in ENV_SPECS:
            header, _body, _, _ = extract_fn(src, fn_name)
            if header is None:
                self.fail(f"R2 missing live env function {fn_name} (expected RED before GREEN)")
            fn_srcs.append(header)
        driver = r'''
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <algorithm>
''' + fn_srcs[0] + "\n" + fn_srcs[1] + r'''
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    std::string which = argv[1];
    std::string val = argv[2];
    const char* var = (which == "m1") ? "HERD_MUSA_U4_DENSE_R16_M1" : "HERD_MUSA_U3_LMHEAD_SLC_SWIZZLE";
    if (val == "__UNSET__") unsetenv(var);
    else setenv(var, val.c_str(), 1);
    bool r = (which == "m1") ? imma_musa_u4_dense_r16_m1_enabled()
                             : imma_musa_u3_lmhead_slc_swizzle_enabled();
    std::printf("%d\n", r ? 1 : 0);
    return 0;
}
'''
        exe = compile_cpp(driver, "x25b_env_cct", ["-fsanitize=undefined", "-fno-sanitize-recover=all"])
        points = [
            ("__UNSET__", "true"),
            ("", "true"),
            ("1", "true"),
            ("0", "false"),
        ]
        invalid_vals = ["2", "-1", "true", "01", "1 ", "abc"]
        failures = []
        for which in ("m1", "swiz"):
            for val, expect in points:
                r = subprocess.run([str(exe), which, val], capture_output=True, text=True, timeout=10)
                if r.returncode != 0:
                    failures.append(f"{which} val={val!r} rc={r.returncode} stderr={r.stderr[:200]!r}")
                else:
                    got = r.stdout.strip()
                    want = "1" if expect == "true" else "0"
                    if got != want:
                        failures.append(f"{which} val={val!r} got={got!r} want={want!r}")
            for val in invalid_vals:
                r = subprocess.run([str(exe), which, val], capture_output=True, text=True, timeout=10)
                # std::abort() terminates via SIGABRT (-6) or 134 under shell
                if r.returncode not in (-6, 134):
                    failures.append(f"{which} invalid val={val!r} expected abort(-6/134), rc={r.returncode}")
                if not r.stderr.strip():
                    failures.append(f"{which} invalid val={val!r} missing stderr diagnostic")
        if failures:
            self.fail(f"R2 fail-closed CCT failures ({len(failures)}):\n  - " + "\n  - ".join(failures))

    # -----------------------------------------------------------------------
    # R3 C++20 UBSan 0-ULP coordinate mapping & routing oracle
    # -----------------------------------------------------------------------
    def test_r3_cpp20_ubsan_0ulp_coords_and_routing(self):
        src = strip_comments(self.hip_raw)
        preq_hdr, preq_body, _, _ = extract_fn(src, "imma_u3_g256_dense_rN_prequant_kernel")
        arg_hdr, arg_body, _, _ = extract_fn(src, "imma_u3_g256_dense_rN_argmax_kernel")
        if preq_body is None or arg_body is None:
            self.fail("R3 missing U3 dense rN kernels in live source (expected RED before GREEN)")
        m_p_b64 = re.search(r"const\s+int\s+b64\s*=\s*[^;]+;", preq_body)
        m_p_rb = re.search(r"const\s+int\s+row_base\s*=\s*[^;]+;", preq_body)
        m_a_b64 = re.search(r"const\s+int\s+b64\s*=\s*[^;]+;", arg_body)
        m_a_rb = re.search(r"const\s+int\s+row_base\s*=\s*[^;]+;", arg_body)
        if not all([m_p_b64, m_p_rb, m_a_b64, m_a_rb]):
            self.fail("R3 could not extract b64/row_base statements from live kernels")
        # Extract live B1 condition from host
        hdr, host_body, _, _ = extract_fn(src, "imma_u4_dense_decode_prequant")
        b1_cond = None
        if host_body is not None:
            for if_pos, cond, tstart, tend, then_block in iter_if_blocks(host_body):
                if "imma_musa_u4_dense_r16_m1_enabled" in cond and "cx.rows" in cond:
                    b1_cond = cond
                    break
        if b1_cond is None:
            self.fail("R3 could not extract live B1 guard condition (expected RED before GREEN)")
        cond_cpp = re.sub(r"\bcx\.rows\b", "cx_rows", b1_cond)
        cond_cpp = re.sub(r"imma_musa_u4_dense_r16_m1_enabled\s*\(\s*\)", "env_on", cond_cpp)

        harness = r'''
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct Dim3 { int x, y, z; };

''' + f'''
template <bool SWIZZLE_XY, int R>
static inline void coords_prequant(Dim3 blockIdx, int total_rows, int& out_b64, int& out_rb) {{
    {m_p_b64.group(0)}
    {m_p_rb.group(0)}
    (void)total_rows;
    out_b64 = b64;
    out_rb = row_base;
}}

template <bool SWIZZLE_XY, int R>
static inline void coords_argmax(Dim3 blockIdx, int total_rows, int& out_b64, int& out_rb) {{
    {m_a_b64.group(0)}
    {m_a_rb.group(0)}
    (void)total_rows;
    out_b64 = b64;
    out_rb = row_base;
}}

static bool b1_cond(int cx_rows, int n_pad, bool env_on) {{
    return ({cond_cpp});
}}
''' + r'''
static uint32_t hash_val(int a, int b) {
    uint32_t h = uint32_t(a) * 0x9E3779B1u ^ uint32_t(b) * 0x85EBCA77u;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

struct RunOut {
    std::vector<uint32_t> y;
    std::vector<uint32_t> bmax, bidx, bsum;
    bool ok = true;
};

template <int R, bool IS_ARGMAX, bool SWIZ>
static void run_one(int rows, int logical_n_out, int blocks, int n_rb, RunOut& out, int& bad_detail) {
    const int x_size = SWIZ ? n_rb : blocks;
    const int y_size = SWIZ ? blocks : n_rb;
    const size_t y_words = size_t(rows) * size_t(logical_n_out);
    const size_t b_words = size_t(rows) * size_t(blocks);
    out.y.assign(y_words + 64, 0xDEADBEEFu);
    out.bmax.assign(b_words + 64, 0xDEADBEEFu);
    out.bidx.assign(b_words + 64, 0xDEADBEEFu);
    out.bsum.assign(b_words + 64, 0xDEADBEEFu);
    std::vector<int> cnt_y(y_words, 0), cnt_b(b_words, 0);
    std::vector<int> first_b(blocks, -1), prev_b(blocks, -1), last_b(blocks, -1);
    std::vector<bool> diff_ok(blocks, true);
    bool ok = true;
    const int total = x_size * y_size;
    for (int idx = 0; idx < total; ++idx) {
        Dim3 bidx3{idx % x_size, idx / x_size, 0};
        int b64 = -1, row_base = -1;
        if constexpr (IS_ARGMAX) coords_argmax<SWIZ, R>(bidx3, rows, b64, row_base);
        else coords_prequant<SWIZ, R>(bidx3, rows, b64, row_base);
        if (b64 < 0 || b64 >= blocks || row_base < 0 || row_base >= rows || (row_base % R) != 0) {
            ok = false; bad_detail |= 1; continue;
        }
        int rem = std::min(R, rows - row_base);
        if (rem <= 0) { ok = false; bad_detail |= 2; continue; }
        if (first_b[b64] < 0) first_b[b64] = idx;
        if (prev_b[b64] >= 0) {
            int d = idx - prev_b[b64];
            if constexpr (SWIZ) { if (d != 1) diff_ok[b64] = false; }
            else { if (d != blocks) diff_ok[b64] = false; }
        }
        prev_b[b64] = idx; last_b[b64] = idx;
        for (int ri = 0; ri < rem; ++ri) {
            int row = row_base + ri;
            size_t bo = size_t(row) * size_t(blocks) + size_t(b64);
            if (bo >= b_words || out.bmax[bo] != 0xDEADBEEFu) { ok = false; bad_detail |= 4; continue; }
            uint32_t v = hash_val(row, b64);
            out.bmax[bo] = v;
            out.bidx[bo] = uint32_t(b64);
            out.bsum[bo] = uint32_t(v ^ 0x55AA55AAu);
            cnt_b[bo]++;
            for (int c = 0; c < 64; ++c) {
                int col = b64 * 64 + c;
                if (col >= logical_n_out) continue;
                size_t yo = size_t(row) * size_t(logical_n_out) + size_t(col);
                if (yo >= y_words || out.y[yo] != 0xDEADBEEFu) { ok = false; bad_detail |= 8; continue; }
                out.y[yo] = hash_val(row, col);
                cnt_y[yo]++;
            }
        }
    }
    for (size_t i = 0; i < y_words; ++i) if (cnt_y[i] != 1) { ok = false; bad_detail |= 16; }
    for (size_t i = 0; i < b_words; ++i) if (cnt_b[i] != 1) { ok = false; bad_detail |= 32; }
    for (size_t i = y_words; i < out.y.size(); ++i) if (out.y[i] != 0xDEADBEEFu) { ok = false; bad_detail |= 64; }
    for (size_t i = b_words; i < out.bmax.size(); ++i) if (out.bmax[i] != 0xDEADBEEFu) { ok = false; bad_detail |= 128; }
    for (int b = 0; b < blocks; ++b) {
        if (first_b[b] < 0) { ok = false; bad_detail |= 256; continue; }
        int span = last_b[b] - first_b[b];
        if constexpr (SWIZ) {
            if (span != n_rb - 1 || !diff_ok[b]) { ok = false; bad_detail |= 512; }
        } else {
            if (n_rb > 1 && (!diff_ok[b] || span != (n_rb - 1) * blocks)) { ok = false; bad_detail |= 1024; }
        }
    }
    out.ok = ok;
}

template <int R, bool IS_ARGMAX>
static int check_case(int rows, int logical_n_out) {
    int n_pad = ((logical_n_out + 63) / 64) * 64;
    int blocks = n_pad / 64;
    int n_rb = (rows + R - 1) / R;
    RunOut f, t;
    int bd_f = 0, bd_t = 0;
    run_one<R, IS_ARGMAX, false>(rows, logical_n_out, blocks, n_rb, f, bd_f);
    run_one<R, IS_ARGMAX, true>(rows, logical_n_out, blocks, n_rb, t, bd_t);
    bool ok = f.ok && t.ok;
    if (f.y != t.y || f.bmax != t.bmax || f.bidx != t.bidx || f.bsum != t.bsum) ok = false;
    if (!ok) {
        std::printf("FAIL %s R=%d rows=%d nout=%d blocks=%d n_rb=%d bd_f=0x%x bd_t=0x%x\n",
                    IS_ARGMAX ? "argmax" : "prequant", R, rows, logical_n_out, blocks, n_rb, bd_f, bd_t);
        return 1;
    }
    return 0;
}

static bool validate_pattern(bool use_swiz_map, int x_size, int y_size, int R, int rows, int blocks, bool expect_swiz) {
    int n_rb = (rows + R - 1) / R;
    std::vector<int> cnt_b(blocks, 0);
    std::vector<bool> seen(size_t(rows) * blocks, false);
    int total = x_size * y_size;
    for (int idx = 0; idx < total; ++idx) {
        int bx = idx % x_size, by = idx / x_size;
        int b64, row_base;
        if (use_swiz_map) { b64 = by; row_base = bx * R; }
        else { b64 = bx; row_base = by * R; }
        if (b64 < 0 || b64 >= blocks || row_base < 0 || row_base >= rows || (row_base % R) != 0) return false;
        int rem = std::min(R, rows - row_base);
        for (int ri = 0; ri < rem; ++ri) {
            size_t bo = size_t(row_base + ri) * blocks + b64;
            if (bo >= seen.size() || seen[bo]) return false;
            seen[bo] = true;
        }
        cnt_b[b64]++;
    }
    for (int b = 0; b < blocks; ++b) if (cnt_b[b] != n_rb) return false;
    for (bool s : seen) if (!s) return false;
    // Adjacency: swizzle map with swizzled grid must have same-b64 CTAs contiguous;
    // non-swizzle map with non-swizzle grid must be spaced by blocks.
    std::vector<int> prev(blocks, -1);
    for (int idx = 0; idx < total; ++idx) {
        int bx = idx % x_size, by = idx / x_size;
        int b64 = use_swiz_map ? by : bx;
        if (prev[b64] >= 0) {
            int d = idx - prev[b64];
            if (expect_swiz) { if (d != 1) return false; }
            else { if (d != y_size && n_rb > 1) return false; }
        }
        prev[b64] = idx;
    }
    return true;
}

static int negative_witness() {
    const int R = 4, rows = 8, logical_n_out = 128, blocks = 2, n_rb = 2;
    // Correct patterns:
    if (!validate_pattern(true, n_rb, blocks, R, rows, blocks, true)) { std::printf("NEG_W_GOOD_SWIZ_FAIL\n"); return 1; }
    if (!validate_pattern(false, blocks, n_rb, R, rows, blocks, false)) { std::printf("NEG_W_GOOD_PLAIN_FAIL\n"); return 1; }
    // Broken 1: swizzled grid (n_rb, blocks) but non-swizzled mapping -> coverage/duplicate failure.
    if (validate_pattern(false, n_rb, blocks, R, rows, blocks, true)) { std::printf("NEG_W_BROKEN_MAP_NOT_DETECTED\n"); return 1; }
    // Broken 2: non-swizzled grid (blocks, n_rb) with swizzled mapping -> out-of-range / coverage failure.
    if (validate_pattern(true, blocks, n_rb, R, rows, blocks, false)) { std::printf("NEG_W_UNSWAPPED_GRID_NOT_DETECTED\n"); return 1; }
    return 0;
}

static int check_routing() {
    const int n_pads[] = {128, 512, 1024, 2048, 4096, 8192, 12288, 136, 1028, 2060};
    int bad = 0, tested = 0;
    for (int rows = 1; rows <= 32; ++rows) {
        for (int ni = 0; ni < int(sizeof(n_pads) / sizeof(n_pads[0])); ++ni) {
            int n_pad = n_pads[ni];
            for (int env = 0; env <= 1; ++env) {
                ++tested;
                bool expect = (rows >= 9 && rows <= 16 && ((n_pad & 15) == 0) && (env == 1));
                bool got = b1_cond(rows, n_pad, env == 1);
                if (got != expect) {
                    if (bad < 10) std::printf("FAIL routing rows=%d n_pad=%d env=%d got=%d expect=%d\n",
                                              rows, n_pad, env, int(got), int(expect));
                    ++bad;
                }
            }
        }
    }
    if (bad == 0) std::printf("ROUTING_OK tested=%d\n", tested);
    return bad;
}

int main() {
    const int rows_list[] = {1, 2, 4, 5, 7, 8, 9, 12, 15, 16};
    const int nouts[] = {64, 127, 192, 256, 317};
    int bad = 0, cases = 0;
    for (int ri = 0; ri < int(sizeof(rows_list) / sizeof(rows_list[0])); ++ri) {
        for (int n_i = 0; n_i < int(sizeof(nouts) / sizeof(nouts[0])); ++n_i) {
            int rows = rows_list[ri], nout = nouts[n_i];
            bad += check_case<2, false>(rows, nout); cases++;
            bad += check_case<4, false>(rows, nout); cases++;
            bad += check_case<2, true>(rows, nout); cases++;
            bad += check_case<4, true>(rows, nout); cases++;
        }
    }
    if (bad == 0) std::printf("COORD_CASES_OK cases=%d\n", cases);
    int neg = negative_witness();
    if (neg == 0) std::printf("NEGATIVE_WITNESS_OK\n");
    int rt = check_routing();
    return (bad || neg || rt) ? 1 : 0;
}
'''
        exe = compile_cpp(harness, "x25b_r3_oracle",
                          ["-fsanitize=undefined", "-fno-sanitize-recover=all"])
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        if r.returncode != 0 or "COORD_CASES_OK" not in r.stdout \
                or "NEGATIVE_WITNESS_OK" not in r.stdout or "ROUTING_OK" not in r.stdout:
            self.fail(f"R3 oracle failed rc={r.returncode}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr[:2000]}")

    # -----------------------------------------------------------------------
    # R4 >= 24 single-fault mutants all killed by exact expected rule ID
    # -----------------------------------------------------------------------
    def test_r4_adversarial_single_fault_mutants(self):
        clean = CLEAN_FIXTURE
        base_errs = audit_static(clean)
        self.assertEqual(base_errs, [], f"clean fixture self-check failed: {base_errs}")

        def mutate_in_fn(text, fn_name, old, new):
            hdr, _, start, end = extract_fn(text, fn_name)
            if hdr is None:
                raise RuntimeError(f"mutant fixture helper: missing fn {fn_name}")
            seg = text[start:end]
            if old not in seg:
                raise RuntimeError(f"mutant helper: `{old}` not found in {fn_name}")
            return text[:start] + seg.replace(old, new, 1) + text[end:]

        def mutate_all_in_fn(text, fn_name, old, new):
            hdr, _, start, end = extract_fn(text, fn_name)
            if hdr is None:
                raise RuntimeError(f"mutant fixture helper: missing fn {fn_name}")
            seg = text[start:end]
            if old not in seg:
                raise RuntimeError(f"mutant helper: `{old}` not found in {fn_name}")
            return text[:start] + seg.replace(old, new) + text[end:]

        def swap_b1_after_use_m4(text):
            hdr, body, start, end = extract_fn(text, "imma_u4_dense_decode_prequant")
            if hdr is None or body is None:
                raise RuntimeError("missing host fn")
            # Find B1 if block and use_m4 declaration within body
            b1_span = None
            for m in re.finditer(r"\bif\s*\(", body):
                if_pos = m.start()
                lp = body.find("(", if_pos)
                rp = find_matching(body, lp, "(", ")")
                if rp < 0:
                    continue
                cond = body[lp + 1:rp]
                if "imma_musa_u4_dense_r16_m1_enabled" not in cond or "cx.rows" not in cond:
                    continue
                j = rp + 1
                while j < len(body) and body[j].isspace():
                    j += 1
                if j < len(body) and body[j] == "{":
                    rb = find_matching(body, j, "{", "}")
                    if rb > j:
                        b1_span = (if_pos, rb + 1)
                        break
            if b1_span is None:
                raise RuntimeError("mutant helper: B1 block not found")
            m_um4 = re.search(r"const\s+bool\s+use_m4\s*=[^;]+;", body)
            if not m_um4:
                raise RuntimeError("mutant helper: use_m4 decl not found")
            um4 = m_um4.group(0)
            b1 = body[b1_span[0]:b1_span[1]]
            # Remove both, then reinsert use_m4 before B1 at the old B1 position.
            # Since use_m4 occurs after B1 in the clean fixture, removing it shifts
            # only text after b1_span[1]; removing B1 first keeps the offset valid.
            body2 = body[:b1_span[0]] + body[b1_span[1]:]
            body2 = body2.replace(um4, "", 1)
            pos = b1_span[0]
            body2 = body2[:pos] + um4 + "\n    " + b1 + body2[pos:]
            fn_text = text[start:end]
            brace_pos = fn_text.find("{")
            signature = fn_text[:brace_pos]
            return text[:start] + signature + "{" + body2 + "}" + text[end:]

        mutants = []
        # Env toggles
        mutants.append(("M01_M1_ENV_WRONG_NAME",
                        mutate_in_fn(clean, "imma_musa_u4_dense_r16_m1_enabled",
                                     "HERD_MUSA_U4_DENSE_R16_M1", "HERD_MUSA_U4_DENSE_R16_M1_X"),
                        "R1_M1_ENV_VAR_MISSING"))
        mutants.append(("M02_M1_ENV_DEFAULT_OFF",
                        mutate_in_fn(clean, "imma_musa_u4_dense_r16_m1_enabled",
                                     "if (!v || v[0] == '\\0') return true;",
                                     "if (!v || v[0] == '\\0') return false;"),
                        "R1_M1_ENV_DEFAULT_OFF"))
        mutants.append(("M03_M1_ENV_DROP_ABORT",
                        mutate_in_fn(clean, "imma_musa_u4_dense_r16_m1_enabled",
                                     "std::abort();", "return false;"),
                        "R1_M1_ENV_NO_ABORT"))
        mutants.append(("M04_M1_ENV_DROP_STDERR",
                        mutate_in_fn(clean, "imma_musa_u4_dense_r16_m1_enabled",
                                     "stderr", "stdout"),
                        "R1_M1_ENV_NO_STDERR"))
        mutants.append(("M05_SWIZ_ENV_WRONG_NAME",
                        mutate_in_fn(clean, "imma_musa_u3_lmhead_slc_swizzle_enabled",
                                     "HERD_MUSA_U3_LMHEAD_SLC_SWIZZLE", "HERD_MUSA_U3_LMHEAD_SLC_SWIZZLE_X"),
                        "R1_SWIZ_ENV_VAR_MISSING"))
        mutants.append(("M06_SWIZ_ENV_DEFAULT_OFF",
                        mutate_in_fn(clean, "imma_musa_u3_lmhead_slc_swizzle_enabled",
                                     "if (!v || v[0] == '\\0') return true;",
                                     "if (!v || v[0] == '\\0') return false;"),
                        "R1_SWIZ_ENV_DEFAULT_OFF"))
        mutants.append(("M07_SWIZ_ENV_DROP_ABORT",
                        mutate_in_fn(clean, "imma_musa_u3_lmhead_slc_swizzle_enabled",
                                     "std::abort();", "return false;"),
                        "R1_SWIZ_ENV_NO_ABORT"))
        mutants.append(("M08_SWIZ_ENV_DROP_STDERR",
                        mutate_in_fn(clean, "imma_musa_u3_lmhead_slc_swizzle_enabled",
                                     "stderr", "stdout"),
                        "R1_SWIZ_ENV_NO_STDERR"))
        # B1
        mutants.append(("M09_B1_ROWS_BOUND_10",
                        mutate_in_fn(clean, "imma_u4_dense_decode_prequant",
                                     "cx.rows >= 9", "cx.rows >= 10"),
                        "R1_B1_COND_BAD"))
        mutants.append(("M10_B1_ALIGN_DROP",
                        mutate_in_fn(clean, "imma_u4_dense_decode_prequant",
                                     "((n_pad & 15) == 0)", "true"),
                        "R1_B1_COND_BAD"))
        mutants.append(("M11_B1_GRID_DIV64",
                        mutate_in_fn(clean, "imma_u4_dense_decode_prequant",
                                     "n_pad / 16", "n_pad / 64"),
                        "R1_B1_GRID_BAD"))
        mutants.append(("M12_B1_WRONG_TEMPLATE",
                        mutate_in_fn(clean, "imma_u4_dense_decode_prequant",
                                     "imma_u4_c64_direct_decode_kernel<1, false, 2>",
                                     "imma_u4_c64_direct_decode_kernel<4, false, 2>"),
                        "R1_B1_TEMPLATE_BAD"))
        mutants.append(("M13_B1_AFTER_USE_M4",
                        swap_b1_after_use_m4(clean),
                        "R1_B1_AFTER_USE_M4"))
        mutants.append(("M14_B1_DROP_RETURN",
                        mutate_in_fn(clean, "imma_u4_dense_decode_prequant",
                                     "imma_u4_c64_direct_decode_kernel<1, false, 2><<<blocks, 128, 0, st>>>(w_u4, cx.x_u32, y, w.n_in, w.n_out, cx.rows, out_scale);\n        return true;",
                                     "imma_u4_c64_direct_decode_kernel<1, false, 2><<<blocks, 128, 0, st>>>(w_u4, cx.x_u32, y, w.n_in, w.n_out, cx.rows, out_scale);\n        /* no return */"),
                        "R1_B1_NO_RETURN"))
        mutants.append(("M15_B1_DROP_ENV_CALL",
                        mutate_in_fn(clean, "imma_u4_dense_decode_prequant",
                                     "&& imma_musa_u4_dense_r16_m1_enabled()", ""),
                        "R1_B1_DISPATCH_MISSING"))
        # B2 kernels
        mutants.append(("M16_PREQ_TEMPLATE_MISSING_DEFAULT",
                        mutate_in_fn(clean, "imma_u3_g256_dense_rN_prequant_kernel",
                                     "bool SWIZZLE_XY = false", "bool SWIZZLE_XY"),
                        "R1_PREQ_TEMPLATE_BAD"))
        mutants.append(("M17_PREQ_BAD_B64",
                        mutate_in_fn(clean, "imma_u3_g256_dense_rN_prequant_kernel",
                                     "const int b64 = SWIZZLE_XY ? int(blockIdx.y) : int(blockIdx.x);",
                                     "const int b64 = int(blockIdx.x);"),
                        "R1_PREQ_B64_MAP_BAD"))
        mutants.append(("M18_PREQ_BAD_ROW_BASE",
                        mutate_in_fn(clean, "imma_u3_g256_dense_rN_prequant_kernel",
                                     "const int row_base = (SWIZZLE_XY ? int(blockIdx.x) : int(blockIdx.y)) * R;",
                                     "const int row_base = int(blockIdx.y) * R;"),
                        "R1_PREQ_ROWBASE_MAP_BAD"))
        mutants.append(("M19_ARGMAX_TEMPLATE_MISSING_DEFAULT",
                        mutate_in_fn(clean, "imma_u3_g256_dense_rN_argmax_kernel",
                                     "bool SWIZZLE_XY = false", "bool SWIZZLE_XY"),
                        "R1_ARGMAX_TEMPLATE_BAD"))
        mutants.append(("M20_ARGMAX_BAD_B64",
                        mutate_in_fn(clean, "imma_u3_g256_dense_rN_argmax_kernel",
                                     "const int b64 = SWIZZLE_XY ? int(blockIdx.y) : int(blockIdx.x);",
                                     "const int b64 = int(blockIdx.x);"),
                        "R1_ARGMAX_B64_MAP_BAD"))
        mutants.append(("M21_ARGMAX_BAD_ROW_BASE",
                        mutate_in_fn(clean, "imma_u3_g256_dense_rN_argmax_kernel",
                                     "const int row_base = (SWIZZLE_XY ? int(blockIdx.x) : int(blockIdx.y)) * R;",
                                     "const int row_base = int(blockIdx.y) * R;"),
                        "R1_ARGMAX_ROWBASE_MAP_BAD"))
        # B2 hosts
        mutants.append(("M22_U3_HOST_SWIZ_GRID_UNSWAPPED",
                        mutate_in_fn(clean, "imma_u4_dense_decode_prequant",
                                     "dim3(unsigned((cx.rows + 3) / 4), unsigned(blocks))",
                                     "dim3(unsigned(blocks), unsigned((cx.rows + 3) / 4))"),
                        "R1_U3_HOST_SWIZZLE_GRID_BAD"))
        mutants.append(("M23_U3_HOST_SWIZ_GUARD_DROP_ROWS",
                        mutate_in_fn(clean, "imma_u4_dense_decode_prequant",
                                     "cx.rows > 4 && imma_musa_u3_lmhead_slc_swizzle_enabled()",
                                     "imma_musa_u3_lmhead_slc_swizzle_enabled()"),
                        "R1_U3_HOST_SWIZZLE_GUARD_BAD"))
        mutants.append(("M24_U3_HOST_SWIZ_WRONG_TEMPLATE",
                        mutate_in_fn(clean, "imma_u4_dense_decode_prequant",
                                     "imma_u3_g256_dense_rN_prequant_kernel<4, true>",
                                     "imma_u3_g256_dense_rN_prequant_kernel<4, false>"),
                        "R1_U3_HOST_SWIZZLE_TEMPLATE_BAD"))
        mutants.append(("M25_U3_HOST_LEGACY_R4_REMOVED",
                        mutate_in_fn(clean, "imma_u4_dense_decode_prequant",
                                     "imma_u3_g256_dense_rN_prequant_kernel<4><<<",
                                     "imma_u3_g256_dense_rN_prequant_kernel<8><<<"),
                        "R1_U3_HOST_LEGACY_R4_MISSING"))
        mutants.append(("M26_LMHEAD_SWIZ_GRID_UNSWAPPED",
                        mutate_in_fn(clean, "imma_u3_lmhead_argmax",
                                     "dim3(unsigned((rows + 3) / 4), unsigned(blocks))",
                                     "dim3(unsigned(blocks), unsigned((rows + 3) / 4))"),
                        "R1_LMHEAD_SWIZZLE_GRID_BAD"))
        mutants.append(("M27_LMHEAD_SWIZ_GUARD_DROP_SPLIT4",
                        mutate_in_fn(clean, "imma_u3_lmhead_argmax",
                                     "rows > 4 && imma_musa_u3_lmhead_r8_split4_enabled() && imma_musa_u3_lmhead_slc_swizzle_enabled()",
                                     "rows > 4 && imma_musa_u3_lmhead_slc_swizzle_enabled()"),
                        "R1_LMHEAD_SWIZZLE_GUARD_BAD"))
        mutants.append(("M28_LMHEAD_SWIZ_TEMPLATE_NOT_TRUE",
                        mutate_in_fn(clean, "imma_u3_lmhead_argmax",
                                     "imma_u3_g256_dense_rN_argmax_kernel<4, false, true>",
                                     "imma_u3_g256_dense_rN_argmax_kernel<4, false, false>"),
                        "R1_LMHEAD_SWIZZLE_TEMPLATE_BAD"))
        mutants.append(("M29_LMHEAD_LEGACY_R4_REMOVED",
                        mutate_in_fn(clean, "imma_u3_lmhead_argmax",
                                     "imma_u3_g256_dense_rN_argmax_kernel<4><<<",
                                     "imma_u3_g256_dense_rN_argmax_kernel<8><<<"),
                        "R1_LMHEAD_LEGACY_R4_MISSING"))
        mutants.append(("M30_LMHEAD_R8_FALLBACK_REMOVED",
                        mutate_in_fn(clean, "imma_u3_lmhead_argmax",
                                     "imma_u3_g256_dense_r8_argmax_kernel",
                                     "imma_u3_g256_dense_r8_argmax_kernel_XXX"),
                        "R1_LMHEAD_R8_FALLBACK_MISSING"))
        mutants.append(("M31_PREQ_EXTRA_BLOCKIDX",
                        mutate_in_fn(clean, "imma_u3_g256_dense_rN_prequant_kernel",
                                     "if (rem <= 0) return;",
                                     "if (rem <= 0) return; (void)blockIdx.z;"),
                        "R1_PREQ_EXTRA_BLOCKIDX"))
        mutants.append(("M32_ARGMAX_EXTRA_BLOCKIDX",
                        mutate_in_fn(clean, "imma_u3_g256_dense_rN_argmax_kernel",
                                     "if (rem <= 0) return;",
                                     "if (rem <= 0) return; (void)blockIdx.z;"),
                        "R1_ARGMAX_EXTRA_BLOCKIDX"))
        mutants.append(("M33_B1_FALLBACK_REMOVED",
                        mutate_in_fn(clean, "imma_u4_dense_decode_prequant",
                                     "imma_u4_c64_direct_decode_kernel<4, false, 2>",
                                     "imma_u4_c64_direct_decode_kernel<4, false, 3>"),
                        "R1_B1_FALLBACK_REMOVED"))
        # Nested Layout A adversarial mutants (applied against live nested layout)
        live_clean = HIP_PATH.read_text()
        mutants.append(("M34_NESTED_LMHEAD_DROP_ROWS4",
                        mutate_in_fn(live_clean, "imma_u3_lmhead_argmax",
                                     "rows > 4 && imma_musa_u3_lmhead_slc_swizzle_enabled()",
                                     "imma_musa_u3_lmhead_slc_swizzle_enabled()"),
                        "R1_LMHEAD_SWIZZLE_GUARD_BAD"))
        mutants.append(("M35_NESTED_LMHEAD_GRID_UNSWAPPED",
                        mutate_in_fn(live_clean, "imma_u3_lmhead_argmax",
                                     "dim3(unsigned((rows + 3) / 4), unsigned(blocks))",
                                     "dim3(unsigned(blocks), unsigned((rows + 3) / 4))"),
                        "R1_LMHEAD_SWIZZLE_GRID_BAD"))

        self.assertGreaterEqual(len(mutants), 24, "must have >= 24 single-fault mutants")
        missed = []
        for name, mutated_src, expected_code in mutants:
            errs = audit_static(mutated_src)
            codes = [c for c, _ in errs]
            if expected_code not in codes:
                missed.append(f"{name}: expected {expected_code}, got {codes}")
        if missed:
            self.fail(f"R4 undetected mutants ({len(missed)}):\n  - " + "\n  - ".join(missed))


# ---------------------------------------------------------------------------
# Minimal clean fixture used ONLY for R4 mutation-kill verification
# ---------------------------------------------------------------------------

CLEAN_FIXTURE = r'''
static inline bool imma_musa_u4_dense_r16_m1_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_U4_DENSE_R16_M1");
    if (!v || v[0] == '\0') return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr, "[herd-musa] invalid HERD_MUSA_U4_DENSE_R16_M1='%s'\n", v);
    std::abort();
}

static inline bool imma_musa_u3_lmhead_slc_swizzle_enabled() noexcept {
    const char* v = std::getenv("HERD_MUSA_U3_LMHEAD_SLC_SWIZZLE");
    if (!v || v[0] == '\0') return true;
    if (v[0] == '1' && v[1] == '\0') return true;
    if (v[0] == '0' && v[1] == '\0') return false;
    std::fprintf(stderr, "[herd-musa] invalid HERD_MUSA_U3_LMHEAD_SLC_SWIZZLE='%s'\n", v);
    std::abort();
}

template <int R, bool SWIZZLE_XY = false>
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_rN_prequant_kernel(const uint4* __restrict__ w_u4,
                                      const uint2* __restrict__ w_meta,
                                      const uint32_t* __restrict__ x_u32,
                                      const float* __restrict__ x_scales,
                                      float* __restrict__ y,
                                      int logical_n_out, int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = SWIZZLE_XY ? int(blockIdx.y) : int(blockIdx.x);
    const int row_base = (SWIZZLE_XY ? int(blockIdx.x) : int(blockIdx.y)) * R;
    const int rem = min(R, total_rows - row_base);
    if (rem <= 0) return;
    __shared__ uint32_t sx[R * 132];
    __shared__ uint32_t sxs[R * 8];
    (void)tid; (void)b64; (void)w_u4; (void)w_meta; (void)x_u32; (void)x_scales;
    (void)y; (void)logical_n_out; (void)out_scale; (void)sx; (void)sxs;
}

template <int R, bool INLINE_F32 = false, bool SWIZZLE_XY = false>
__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_rN_argmax_kernel(const uint4* __restrict__ w_u4,
                                    const uint2* __restrict__ w_meta,
                                    const float* __restrict__ x_f32,
                                    const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    float* __restrict__ bmax,
                                    int32_t* __restrict__ bidx,
                                    float* __restrict__ bsum,
                                    int num_blocks, int logical_n_out,
                                    int total_rows, float out_scale) {
    static_assert(R == 2 || R == 4);
    const int tid = int(threadIdx.x);
    const int b64 = SWIZZLE_XY ? int(blockIdx.y) : int(blockIdx.x);
    const int row_base = (SWIZZLE_XY ? int(blockIdx.x) : int(blockIdx.y)) * R;
    const int rem = min(R, total_rows - row_base);
    if (rem <= 0) return;
    __shared__ union { uint32_t sx[R * 132]; } u;
    (void)tid; (void)b64; (void)w_u4; (void)w_meta; (void)x_f32; (void)x_u32;
    (void)x_scales; (void)bmax; (void)bidx; (void)bsum; (void)num_blocks;
    (void)logical_n_out; (void)out_scale; (void)u;
}

bool imma_u4_dense_decode_prequant(const ImmaU4DenseMeta& w, const ImmaCompactX& cx, float* y,
                                   void* stream, float out_scale) {
    const int n_pad = (w.n_out_padded > 0) ? w.n_out_padded : w.n_out;
    const int blocks = n_pad / 64;
    const auto* w_u4 = reinterpret_cast<const uint4*>(w.base);
    if (w.is_u3) {
        const auto* w_meta = reinterpret_cast<const uint2*>(w.base);
        if (cx.rows == 1) {
            imma_u3_g256_dense_r1_prequant_kernel<<<unsigned(blocks), 256, 0, st>>>(w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, out_scale);
        } else if (cx.rows == 2) {
            imma_u3_g256_dense_rN_prequant_kernel<2><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
        } else if (cx.rows >= 5 && cx.rows <= 8 && imma_musa_u3_dense_r8_logits_enabled()) {
            imma_u3_g256_dense_r8_16row_logits_kernel<<<dim3(unsigned((n_pad + 15) / 16), unsigned((cx.rows + 7) / 8)), 256, 0, st>>>(w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
        } else if (cx.rows > 4 && imma_musa_u3_lmhead_slc_swizzle_enabled()) {
            imma_u3_g256_dense_rN_prequant_kernel<4, true><<<dim3(unsigned((cx.rows + 3) / 4), unsigned(blocks)), 256, 0, st>>>(w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
        } else {
            imma_u3_g256_dense_rN_prequant_kernel<4><<<dim3(unsigned(blocks), unsigned((cx.rows + 3) / 4)), 256, 0, st>>>(w_u4, w_meta, cx.x_u32, cx.x_scales, y, w.n_out, cx.rows, out_scale);
        }
        return true;
    }
    if (cx.rows >= 9 && cx.rows <= 16 && ((n_pad & 15) == 0) && imma_musa_u4_dense_r16_m1_enabled()) {
        const int blocks = n_pad / 16;
        imma_u4_c64_direct_decode_kernel<1, false, 2><<<blocks, 128, 0, st>>>(w_u4, cx.x_u32, y, w.n_in, w.n_out, cx.rows, out_scale);
        return true;
    }
    const bool use_m4 = (n_pad >= imma_musa_u4_direct_m4_min()) && ((n_pad & 63) == 0);
    const bool use_m2 = !use_m4 && (n_pad >= imma_musa_u4_direct_m2_min()) && ((n_pad & 31) == 0);
    const int n8 = (cx.rows + 7) / 8;
    if (use_m4) {
        if (n8 == 2) imma_u4_c64_direct_decode_kernel<4, false, 2><<<blocks, 128, 0, st>>>(w_u4, cx.x_u32, y, w.n_in, w.n_out, cx.rows, out_scale);
    } else if (use_m2) {
        if (n8 == 2) imma_u4_c64_direct_decode_kernel<2, false, 2><<<blocks, 128, 0, st>>>(w_u4, cx.x_u32, y, w.n_in, w.n_out, cx.rows, out_scale);
    }
    return true;
}

bool imma_u3_lmhead_argmax(const ImmaU4DenseMeta& w, const float* x, int rows, void* out_likeliest,
                           void* scratch, size_t scratch_bytes, void* stream, float out_scale,
                           int logical_n_out_override) {
    const int blocks = 1;
    bool launched_r8_fast = false;
    if (!launched_r8_fast) {
        if (rows > 4 && imma_musa_u3_lmhead_r8_split4_enabled() && imma_musa_u3_lmhead_slc_swizzle_enabled()) {
            imma_u3_g256_dense_rN_argmax_kernel<4, false, true><<<dim3(unsigned((rows + 3) / 4), unsigned(blocks)), 256, 0, st>>>(w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        } else if (rows <= 4 || imma_musa_u3_lmhead_r8_split4_enabled()) {
            imma_u3_g256_dense_rN_argmax_kernel<4><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        } else {
            imma_u3_g256_dense_r8_argmax_kernel<<<dim3(unsigned(blocks), unsigned((rows + 7) / 8)), 256, 0, st>>>(w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        }
    }
    return true;
}
'''


if __name__ == "__main__":
    unittest.main(verbosity=2)
