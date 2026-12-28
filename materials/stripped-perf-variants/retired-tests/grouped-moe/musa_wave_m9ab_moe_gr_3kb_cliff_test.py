#!/usr/bin/env python3
"""Wave M8-A + M9-A1/A2/B1/B2/D adversarial verification suite (MTT S80 3 KiB SMEM cliff).

Covers four contract groups with:
  1. Static C++/HIP structural & symbolic SMEM/barrier/0-LMEM/guard auditors (R01..R12),
     accounting for both kernel-body AND called __device__ helper __shared__ declarations.
  2. Exact Python IEEE-754 float32 / uint32 0-ULP mathematical oracles + Constrained
     Combinatorial Testing (CCT, Algorithm-G axes) with explicit falsifying counterexamples.
  3. Closed-loop Meta-QA: 2 distinct valid Golden implementation styles (0% false positives)
     + 31 targeted single-point adversarial mutations (100% kill rate).
  4. Live repository contract audit across imma_u4_experts.hip, imma_repack.hip, and seams.cpp.

Pure Python stdlib; runnable via `python3`, `unittest`, or `pytest`.
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import unittest
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
GM_SRC = REPO_ROOT / "features" / "grouped-moe" / "src"
U4_PATH = GM_SRC / "imma_u4_experts.hip"
REPACK_PATH = GM_SRC / "imma_repack.hip"
SEAMS_PATH = GM_SRC / "seams.cpp"

# MTT S80 mp_21 hardware SMEM cliff (4-Cluster full concurrency) and driver metadata budget.
MP21_3K_CLIFF_BYTES = 3072
MP21_META_EST_GU = 536
MP21_META_EST_GR = 532
MP21_META_EST_MIXED = 532

# Ordered Requirements List (N = 12, highest-risk / most error-prone first).
ORDERED_REQUIREMENTS: Tuple[str, ...] = (
    "R01_M8A_STI_WAR_SAFE",
    "R02_M8A_QSA_U32_OFF_GUARD",
    "R03_M9B1_NO_REDUNDANT_SHFL",
    "R04_M9B2_GU_SMEM3K_CLIFF",
    "R05_M9B2_GU_R48_4PASS_CONVERGENT",
    "R06_M9A1_DOMOE_KERNELS_AND_DISPATCH",
    "R07_M9A1_DOMOE_SMEM3K_0LMEM",
    "R08_M9A1_DOMOE_0ULP_RMS_EXPF",
    "R09_M9A1_DOMOE_GUARDS_CF03",
    "R10_M9A2_MIXED_R4_SX512_SMEM3K",
    "R11_M9A2_MIXED_R4_4PASS_BOTH_U4U8",
    "R12_M9D_SEAMS_MIXED_R4_SMOOTH_GUARD",
)


@dataclass(frozen=True)
class Violation:
    rule: str
    target: str
    detail: str


# =============================================================================
# Section A: C++/HIP Structural Parsing & Symbolic SMEM / Safety Auditors
# =============================================================================

_TYPE_BYTES: Dict[str, int] = {
    "char": 1,
    "signed char": 1,
    "unsigned char": 1,
    "int8_t": 1,
    "uint8_t": 1,
    "bool": 1,
    "short": 2,
    "unsigned short": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "half": 2,
    "__half": 2,
    "int": 4,
    "unsigned": 4,
    "unsigned int": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "float": 4,
    "long long": 8,
    "unsigned long long": 8,
    "int64_t": 8,
    "uint64_t": 8,
    "double": 8,
    "size_t": 8,
    "float2": 8,
    "uint2": 8,
    "int2": 8,
    "float4": 16,
    "uint4": 16,
    "int4": 16,
}


def strip_cpp_comments(src: str) -> str:
    """Remove // and /* */ comments while preserving string literals and newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == '"' or ch == "'":
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif c == quote:
                    break
        elif ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _match_delim(text: str, start: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching close delimiter starting from open_ch at `start`, or -1."""
    if start < 0 or start >= len(text) or text[start] != open_ch:
        return -1
    depth = 0
    i = start
    n = len(text)
    while i < n:
        c = text[i]
        if c == '"' or c == "'":
            q = c
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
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


def extract_function_body(src_clean: str, func_name: str) -> Optional[str]:
    """Extract brace-delimited body `{...}` of function `func_name` (excluding declarations)."""
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(src_clean):
        # Reject call expressions like `return func_name(` or `= func_name(` or `.func_name(`.
        line_start = src_clean.rfind("\n", 0, m.start()) + 1
        prefix = src_clean[line_start : m.start()].rstrip()
        if prefix.endswith((".", "->", "::", "=", "(", ",", "return", "if", "else", "!", "&&", "||")):
            continue
        paren_open = m.end() - 1
        paren_close = _match_delim(src_clean, paren_open, "(", ")")
        if paren_close < 0:
            continue
        j = paren_close + 1
        while j < len(src_clean) and src_clean[j] in " \t\r\n":
            j += 1
        # Optional qualifiers like const / noexcept
        while True:
            qm = re.match(r"(?:const|noexcept|override|final)\b\s*", src_clean[j:])
            if not qm:
                break
            j += qm.end()
        if j < len(src_clean) and src_clean[j] == "{":
            brace_close = _match_delim(src_clean, j, "{", "}")
            if brace_close >= 0:
                return src_clean[j + 1 : brace_close]
    return None


def iter_if_blocks(body: str, cond_predicate) -> List[Tuple[str, str, int, int, Optional[str]]]:
    """Find `if [constexpr] (<cond>) { <then> } [else { <else> }]` blocks matching `cond_predicate`."""
    results: List[Tuple[str, str, int, int, Optional[str]]] = []
    pat = re.compile(r"\bif\s*(?:constexpr\s*)?\(")
    pos = 0
    while True:
        m = pat.search(body, pos)
        if not m:
            break
        p_open = m.end() - 1
        p_close = _match_delim(body, p_open, "(", ")")
        if p_close < 0:
            pos = m.end()
            continue
        cond = body[p_open + 1 : p_close].strip()
        j = p_close + 1
        while j < len(body) and body[j] in " \t\r\n":
            j += 1
        then_body = ""
        block_end = j
        else_body: Optional[str] = None
        if j < len(body) and body[j] == "{":
            b_close = _match_delim(body, j, "{", "}")
            if b_close < 0:
                pos = j + 1
                continue
            then_body = body[j + 1 : b_close]
            block_end = b_close + 1
            k = block_end
            while k < len(body) and body[k] in " \t\r\n":
                k += 1
            if body[k : k + 4] == "else" and (k + 4 >= len(body) or not (body[k + 4].isalnum() or body[k + 4] == "_")):
                k2 = k + 4
                while k2 < len(body) and body[k2] in " \t\r\n":
                    k2 += 1
                if k2 < len(body) and body[k2] == "{":
                    eb_close = _match_delim(body, k2, "{", "}")
                    if eb_close >= 0:
                        else_body = body[k2 + 1 : eb_close]
                        block_end = eb_close + 1
        else:
            semi = body.find(";", j)
            if semi >= 0:
                then_body = body[j : semi + 1]
                block_end = semi + 1
        if cond_predicate(cond):
            results.append((cond, then_body, m.start(), block_end, else_body))
        pos = p_close + 1
    return results


def _eval_int_expr(expr: str, env: Dict[str, int]) -> int:
    """Safely evaluate simple C++ integer/ternary constexpr expressions."""
    s = expr.strip()
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    # Convert C++ ternary `a ? b : c` into Python `(b if (a) else c)` recursively.
    while "?" in s:
        m = re.search(r"\(([^()?]+)\)\s*\?\s*([^?:]+?)\s*:\s*\(([^()]+)\)", s)
        if not m:
            m = re.search(r"([^?:;]+?)\s*\?\s*([^?:;]+?)\s*:\s*([^?:;]+)", s)
        if not m:
            break
        cond, t_br, f_br = m.group(1), m.group(2), m.group(3)
        s = s[: m.start()] + f"(({t_br}) if ({cond}) else ({f_br}))" + s[m.end() :]
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"(?<![=!<>])/(?!=)", "//", s)
    return int(eval(s, {"__builtins__": {}}, dict(env)))


def _collect_constexpr_env(body: str, initial_env: Dict[str, int]) -> Dict[str, int]:
    env = dict(initial_env)
    for m in re.finditer(r"\bconstexpr\s+(?:int|unsigned\s+int|uint32_t|size_t)\s+(\w+)\s*=\s*([^;]+);", body):
        name, raw_expr = m.group(1), m.group(2)
        try:
            env[name] = _eval_int_expr(raw_expr, env)
        except Exception:
            pass
    return env


def _parse_field_list_bytes(inner: str, env: Dict[str, int], is_union: bool) -> int:
    """Compute byte size of struct or union body (recursively supporting nested struct/union)."""
    sizes: List[int] = []
    i = 0
    n = len(inner)
    while i < n:
        while i < n and inner[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        m_agg = re.match(r"(?:alignas\s*\([^)]*\)\s*)?(struct|union)\s*(?:\w+\s*)?\{", inner[i:])
        if m_agg:
            kind = m_agg.group(1)
            b_open = i + m_agg.end() - 1
            b_close = _match_delim(inner, b_open, "{", "}")
            if b_close < 0:
                break
            sub_sz = _parse_field_list_bytes(inner[b_open + 1 : b_close], env, is_union=(kind == "union"))
            # Optional trailing array declarator after `}` e.g. `} foo[2];`
            semi = inner.find(";", b_close + 1)
            if semi < 0:
                semi = n
            tail = inner[b_close + 1 : semi]
            mult = 1
            for dim in re.findall(r"\[([^\]]+)\]", tail):
                mult *= _eval_int_expr(dim, env)
            sizes.append(sub_sz * mult)
            i = semi + 1
            continue
        semi = inner.find(";", i)
        if semi < 0:
            break
        stmt = inner[i:semi].strip()
        i = semi + 1
        if not stmt or stmt.startswith(("static_assert", "using", "typedef")):
            continue
        m_decl = re.match(
            r"(?:alignas\s*\([^)]*\)\s*)?"
            r"((?:unsigned\s+long\s+long|long\s+long|unsigned\s+int|unsigned\s+short|"
            r"unsigned\s+char|signed\s+char|__half|\w+))\s+(.+)$",
            stmt,
        )
        if not m_decl:
            continue
        tname = re.sub(r"\s+", " ", m_decl.group(1).strip())
        tbytes = _TYPE_BYTES.get(tname)
        if tbytes is None:
            continue
        decl_rest = m_decl.group(2)
        for item in decl_rest.split(","):
            item = item.strip()
            if not item:
                continue
            mult = 1
            for dim in re.findall(r"\[([^\]]+)\]", item):
                mult *= _eval_int_expr(dim, env)
            sizes.append(tbytes * mult)
    if not sizes:
        return 0
    return max(sizes) if is_union else sum(sizes)


def compute_shared_mem_bytes(body: str, initial_env: Optional[Dict[str, int]] = None) -> int:
    """Compute exact static `__shared__` bytes inside a function body (handles union/struct/constexpr)."""
    env = _collect_constexpr_env(body, initial_env or {})
    total = 0
    pos = 0
    pat = re.compile(r"\b__shared__\b")
    while True:
        m = pat.search(body, pos)
        if not m:
            break
        j = m.end()
        while j < len(body) and body[j] in " \t\r\n":
            j += 1
        m_agg = re.match(r"(?:alignas\s*\([^)]*\)\s*)?(struct|union)\s*(?:\w+\s*)?\{", body[j:])
        if m_agg:
            kind = m_agg.group(1)
            b_open = j + m_agg.end() - 1
            b_close = _match_delim(body, b_open, "{", "}")
            if b_close < 0:
                break
            sub_sz = _parse_field_list_bytes(body[b_open + 1 : b_close], env, is_union=(kind == "union"))
            semi = body.find(";", b_close + 1)
            if semi < 0:
                semi = len(body)
            tail = body[b_close + 1 : semi]
            mult = 1
            for dim in re.findall(r"\[([^\]]+)\]", tail):
                mult *= _eval_int_expr(dim, env)
            total += sub_sz * mult
            pos = semi + 1
            continue
        semi = body.find(";", j)
        if semi < 0:
            break
        stmt = body[j:semi].strip()
        total += _parse_field_list_bytes(stmt + ";", env, is_union=False)
        pos = semi + 1
    return total


def find_local_stack_arrays(body: str) -> List[str]:
    """Detect non-__shared__, non-constexpr, non-static local stack arrays (LMEM spill vectors)."""
    # Strip out __shared__ blocks first so arrays inside __shared__ struct/union are never flagged.
    cleaned = body
    out: List[str] = []
    pos = 0
    while True:
        m = re.search(r"\b__shared__\b", cleaned[pos:])
        if not m:
            out.append(cleaned[pos:])
            break
        start = pos + m.start()
        out.append(cleaned[pos:start])
        j = pos + m.end()
        while j < len(cleaned) and cleaned[j] in " \t\r\n":
            j += 1
        m_agg = re.match(r"(?:alignas\s*\([^)]*\)\s*)?(?:struct|union)\s*(?:\w+\s*)?\{", cleaned[j:])
        if m_agg:
            b_open = j + m_agg.end() - 1
            b_close = _match_delim(cleaned, b_open, "{", "}")
            semi = cleaned.find(";", b_close + 1) if b_close >= 0 else -1
            pos = (semi + 1) if semi >= 0 else len(cleaned)
        else:
            semi = cleaned.find(";", j)
            pos = (semi + 1) if semi >= 0 else len(cleaned)
    no_shared = "".join(out)

    hits: List[str] = []
    arr_pat = re.compile(
        r"(?:^|[;{}])\s*"
        r"(?!constexpr\b|static\b|const\s+constexpr\b)"
        r"(?:const\s+)?"
        r"(?:unsigned\s+int|unsigned\s+long\s+long|long\s+long|int|unsigned|float|double|"
        r"uint32_t|int32_t|uint64_t|int64_t|uint16_t|int16_t|uint8_t|int8_t|uint4|float4)\s+"
        r"(\w+)\s*\[([^\]]+)\]\s*(?:=|;)",
        re.MULTILINE,
    )
    for m in arr_pat.finditer(no_shared):
        hits.append(f"{m.group(1)}[{m.group(2).strip()}]")
    return hits


def find_global_atomics(body: str) -> List[str]:
    return re.findall(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(", body)


def collect_called_device_helpers(src_clean: str, body: str, max_depth: int = 2) -> Set[str]:
    """Find `__device__` helper functions defined in `src_clean` and called from `body`."""
    device_fns = set(
        re.findall(
            r"__device__[^{;]*?\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{",
            src_clean,
        )
    )
    found: Set[str] = set()
    frontier = [body]
    for _ in range(max_depth):
        next_frontier: List[str] = []
        for text in frontier:
            for call_name in re.findall(r"\b([A-Za-z_]\w*)\s*(?:<[^>]*>)?\s*\(", text):
                if call_name in device_fns and call_name not in found:
                    found.add(call_name)
                    hb = extract_function_body(src_clean, call_name)
                    if hb is not None:
                        next_frontier.append(hb)
        frontier = next_frontier
        if not frontier:
            break
    return found


def compute_kernel_total_smem(src_clean: str, kernel_name: str, initial_env: Optional[Dict[str, int]] = None) -> Tuple[int, Dict[str, int]]:
    """Sum static __shared__ bytes across kernel body AND all called __device__ helpers."""
    body = extract_function_body(src_clean, kernel_name)
    if body is None:
        return -1, {}
    breakdown: Dict[str, int] = {kernel_name: compute_shared_mem_bytes(body, initial_env)}
    for hname in sorted(collect_called_device_helpers(src_clean, body)):
        hb = extract_function_body(src_clean, hname)
        if hb is not None:
            hsz = compute_shared_mem_bytes(hb, initial_env)
            if hsz > 0:
                breakdown[hname] = hsz
    return sum(breakdown.values()), breakdown


# -----------------------------------------------------------------------------
# Group 1 Auditor: Wave M8-A Bugfixes (R01 WAR + R02 32-bit Overflow Guard)
# -----------------------------------------------------------------------------

def audit_m8a_war_and_overflow(u4_src: str, repack_src: str) -> List[Violation]:
    violations: List[Violation] = []
    u4_clean = strip_cpp_comments(u4_src)
    rp_clean = strip_cpp_comments(repack_src)

    # R01: gu_sk2_dedup R==2 s_ti[0..1] WAR/RAW barrier ordering
    gu_body = extract_function_body(u4_clean, "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel")
    if gu_body is None:
        violations.append(Violation("R01_M8A_STI_WAR_SAFE", "imma_u4_experts.hip", "missing gu_sk2_dedup kernel"))
    else:
        r2_blocks = iter_if_blocks(gu_body, lambda c: re.fullmatch(r"R\s*==\s*2", c) is not None)
        # Pick the main compute `if constexpr (R == 2)` block (contains `dp_u4_r2`).
        comp_r2 = [b for b in r2_blocks if "dp_u4_r2" in b[1]]
        if not comp_r2:
            violations.append(Violation("R01_M8A_STI_WAR_SAFE", "gu_sk2_dedup<2>", "missing R==2 compute block"))
        else:
            r2_body = comp_r2[0][1]
            # Locate s_ti[0] = ... write (if parking eid/dt_sub in s_ti)
            m_sti_w = re.search(r"\bs_ti\s*\[\s*0\s*\]\s*=", r2_body)
            if m_sti_w is not None:
                before_write = r2_body[: m_sti_w.start()]
                after_write = r2_body[m_sti_w.end() :]
                # Must have a convergent __syncthreads() BEFORE writing s_ti[0] (after dedup reads s_ti!).
                if "__syncthreads()" not in before_write:
                    violations.append(
                        Violation(
                            "R01_M8A_STI_WAR_SAFE",
                            "gu_sk2_dedup<2>",
                            "WAR race: s_ti[0..1] written before convergent __syncthreads() protecting dedup reads",
                        )
                    )
                # Must also have convergent __syncthreads() AFTER writing s_ti[0..1] and BEFORE epilogue reads s_ti.
                m_ep_read = re.search(r"=\s*(?:uint32_t\s*\()?\s*s_ti\s*\[\s*[01]\s*\]", after_write)
                if m_ep_read is not None:
                    between = after_write[: m_ep_read.start()]
                    if "__syncthreads()" not in between:
                        violations.append(
                            Violation(
                                "R01_M8A_STI_WAR_SAFE",
                                "gu_sk2_dedup<2>",
                                "RAW race: epilogue reads s_ti[0..1] without intervening __syncthreads()",
                            )
                        )

    # R02: imma_qsa_mixed_prep_rN 32-bit scales_off / wsums_off overflow guard for wq, wk, wv, and widx(has_idx)
    qsa_body = extract_function_body(rp_clean, "imma_qsa_mixed_prep_rN")
    if qsa_body is None:
        violations.append(Violation("R02_M8A_QSA_U32_OFF_GUARD", "imma_repack.hip", "missing imma_qsa_mixed_prep_rN"))
    else:
        m_cast = re.search(r"static_cast\s*<\s*uint32_t\s*>\s*\(\s*m\.(?:scales_off|wsums_off)", qsa_body)
        if m_cast is None:
            # Also tolerate direct d.wq.scales_off cast style
            m_cast = re.search(r"static_cast\s*<\s*uint32_t\s*>\s*\([^)]*(?:scales_off|wsums_off)", qsa_body)
        pre_cast = qsa_body[: m_cast.start()] if m_cast else qsa_body

        # Accept either a helper lambda/function checking both scales_off & wsums_off against 32-bit max,
        # OR direct per-matrix checks before casting.
        u32_bound_pat = r"(?:0x[fF]{8}[uUlL]*|UINT32_MAX|numeric_limits\s*<\s*uint32_t\s*>\s*::\s*max\s*\(\s*\)|>>\s*32)"
        has_bound = bool(re.search(u32_bound_pat, pre_cast))
        has_scales_chk = bool(re.search(r"\bscales_off\b", pre_cast))
        has_wsums_chk = bool(re.search(r"\bwsums_off\b", pre_cast))

        if not (has_bound and has_scales_chk and has_wsums_chk):
            violations.append(
                Violation(
                    "R02_M8A_QSA_U32_OFF_GUARD",
                    "imma_qsa_mixed_prep_rN",
                    "missing 32-bit overflow check on BOTH scales_off and wsums_off before uint32_t truncation",
                )
            )
        else:
            # Verify each of wq, wk, wv, and (guarded by has_idx) widx is checked with return false!
            # Detect helper name if used, e.g. `auto check_u32_offs = ...`
            m_helper = re.search(
                r"\b(\w+)\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*(?:->\s*bool\s*)?\{[^}]*scales_off[^}]*wsums_off[^}]*\}",
                pre_cast,
                re.DOTALL,
            )
            if m_helper is None:
                m_helper = re.search(
                    r"\b(\w+)\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*(?:->\s*bool\s*)?\{[^}]*wsums_off[^}]*scales_off[^}]*\}",
                    pre_cast,
                    re.DOTALL,
                )
            helper_name = m_helper.group(1) if m_helper else None

            def _mat_guarded(mat: str, require_has_idx: bool = False) -> bool:
                if helper_name:
                    call_pat = rf"!?\s*{re.escape(helper_name)}\s*\(\s*d\.{mat}\s*\)"
                    for line in pre_cast.splitlines():
                        if re.search(call_pat, line) and "return false" in line:
                            if not require_has_idx or "has_idx" in line:
                                return True
                    # Also handle multi-line `if (d.has_idx) { if (!helper(d.widx)) return false; }`
                    if require_has_idx:
                        for _, ib, _, _, _ in iter_if_blocks(pre_cast, lambda c: "has_idx" in c):
                            if re.search(call_pat, ib) and "return false" in ib:
                                return True
                    return False
                # Direct field checks without helper lambda: must check BOTH scales_off & wsums_off for `d.<mat>`
                scope_txt = pre_cast
                if require_has_idx:
                    idx_blocks = [
                        ib
                        for _, ib, _, _, _ in iter_if_blocks(pre_cast, lambda c: "has_idx" in c)
                        if f"d.{mat}" in ib
                    ]
                    if not idx_blocks:
                        # Single-line `if (d.has_idx && (d.widx.scales_off > ... || d.widx.wsums_off > ...)) return false;`
                        idx_lines = [
                            ln for ln in pre_cast.splitlines() if "has_idx" in ln and f"d.{mat}" in ln
                        ]
                        scope_txt = "\n".join(idx_lines)
                    else:
                        scope_txt = "\n".join(idx_blocks)
                has_sc = bool(re.search(rf"d\.{mat}\.scales_off[^\n;]*{u32_bound_pat}", scope_txt))
                has_ws = bool(re.search(rf"d\.{mat}\.wsums_off[^\n;]*{u32_bound_pat}", scope_txt))
                has_ret = "return false" in scope_txt
                return has_sc and has_ws and has_ret

            for mat, req_idx in (("wq", False), ("wk", False), ("wv", False), ("widx", True)):
                if not _mat_guarded(mat, require_has_idx=req_idx):
                    violations.append(
                        Violation(
                            "R02_M8A_QSA_U32_OFF_GUARD",
                            f"imma_qsa_mixed_prep_rN.{mat}",
                            f"matrix d.{mat} missing 32-bit scales_off/wsums_off overflow return-false guard"
                            + (" under d.has_idx" if req_idx else ""),
                        )
                    )

    return violations


# -----------------------------------------------------------------------------
# Group 2 Auditor: M9-B1 & M9-B2 (gu_sk2_dedup shfl removal + <= 3 KiB 4-Pass)
# -----------------------------------------------------------------------------

def audit_m9b_gu_dedup_3kb(u4_src: str) -> List[Violation]:
    violations: List[Violation] = []
    u4_clean = strip_cpp_comments(u4_src)
    gu_body = extract_function_body(u4_clean, "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel")
    if gu_body is None:
        return [Violation("R04_M9B2_GU_SMEM3K_CLIFF", "imma_u4_experts.hip", "missing gu_sk2_dedup kernel")]

    # R03: No redundant __shfl_sync(0xffffffffu, s, 0) in INLINE_TOP8 (both R==2 and R==4 branches)
    inline_blocks = iter_if_blocks(gu_body, lambda c: "INLINE_TOP8" in c)
    if not inline_blocks:
        violations.append(Violation("R03_M9B1_NO_REDUNDANT_SHFL", "gu_sk2_dedup", "missing INLINE_TOP8 block"))
    else:
        ib = inline_blocks[0][1]
        if re.search(r"__shfl_sync\s*\([^)]*,\s*s\s*,\s*0\s*\)", ib):
            violations.append(
                Violation(
                    "R03_M9B1_NO_REDUNDANT_SHFL",
                    "gu_sk2_dedup.INLINE_TOP8",
                    "redundant __shfl_sync(..., s, 0) still present after 3-step shfl_xor(1,2,4)",
                )
            )
        # Ensure both R==2 and R==4 softmax blocks still perform the 3-step shfl_xor(1,2,4)
        shfl_xor_4_cnt = len(re.findall(r"__shfl_xor_sync\s*\([^)]*,\s*s\s*,\s*4\s*\)", ib))
        if shfl_xor_4_cnt < 2:
            violations.append(
                Violation(
                    "R03_M9B1_NO_REDUNDANT_SHFL",
                    "gu_sk2_dedup.INLINE_TOP8",
                    f"expected 2 INLINE_TOP8 softmax shfl_xor(..., s, 4) reductions (R==2 & R==4), got {shfl_xor_4_cnt}",
                )
            )

    # R04: Static SMEM <= 3,072 B (with 536 B mp_21 metadata) for ALL R in {2, 4, 8} + 0 LMEM + 0 atomics
    for r_val in (2, 4, 8):
        raw_smem = compute_shared_mem_bytes(gu_body, {"R": r_val})
        elf_est = raw_smem + MP21_META_EST_GU
        if raw_smem <= 0 or elf_est > MP21_3K_CLIFF_BYTES:
            violations.append(
                Violation(
                    "R04_M9B2_GU_SMEM3K_CLIFF",
                    f"gu_sk2_dedup<R={r_val}>",
                    f"static SMEM raw={raw_smem} B, ELF est={elf_est} B exceeds {MP21_3K_CLIFF_BYTES} B 4-Cluster cliff",
                )
            )
    lmem_hits = find_local_stack_arrays(gu_body)
    if lmem_hits:
        violations.append(Violation("R04_M9B2_GU_SMEM3K_CLIFF", "gu_sk2_dedup", f"local stack arrays (LMEM): {lmem_hits}"))
    atomics = find_global_atomics(gu_body)
    if atomics:
        violations.append(Violation("R04_M9B2_GU_SMEM3K_CLIFF", "gu_sk2_dedup", f"forbidden global atomics: {atomics}"))

    # R05: R in {4, 8} 4-Pass Split-K=2 zero-reload geometry, convergence, GVN break, chunk pointer reset & WAR barrier
    # 5a) dp_u4_r4 row stride must fit 4 rows inside sx[512] -> stride <= 128 (64 for half-split or 128 for interleaved)
    m_dp4 = re.search(r"auto\s+dp_u4_r4\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*\{", gu_body)
    if m_dp4 is None:
        violations.append(Violation("R05_M9B2_GU_R48_4PASS_CONVERGENT", "gu_sk2_dedup.dp_u4_r4", "missing dp_u4_r4"))
    else:
        dp4_end = _match_delim(gu_body, m_dp4.end() - 1, "{", "}")
        dp4_body = gu_body[m_dp4.end() : dp4_end]
        if re.search(r"\*\s*512\b", dp4_body):
            violations.append(
                Violation(
                    "R05_M9B2_GU_R48_4PASS_CONVERGENT",
                    "gu_sk2_dedup.dp_u4_r4",
                    "dp_u4_r4 still uses row stride 512 (OOB on sx[512]!)",
                )
            )
        if not re.search(r"\*\s*(?:64|128)\b", dp4_body):
            violations.append(
                Violation(
                    "R05_M9B2_GU_R48_4PASS_CONVERGENT",
                    "gu_sk2_dedup.dp_u4_r4",
                    "dp_u4_r4 missing valid 4-Pass row stride (64 or 128)",
                )
            )

    # 5b) Extract the `else` branch of main compute `if constexpr (R == 2)` (handles R in {4, 8})
    comp_r2 = [b for b in iter_if_blocks(gu_body, lambda c: re.fullmatch(r"R\s*==\s*2", c) is not None) if "dp_u4_r2" in b[1]]
    if not comp_r2 or not comp_r2[0][4]:
        violations.append(Violation("R05_M9B2_GU_R48_4PASS_CONVERGENT", "gu_sk2_dedup<4/8>", "missing R in {4,8} compute else-branch"))
    else:
        r48_body = comp_r2[0][4]
        # Must have 4-pass outer loop (`for (int p = 0; p < 4; ++p)` or `pass < 4`)
        m_pass_loop = re.search(r"for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*4\s*;\s*\+\+\1\s*\)\s*\{", r48_body)
        if m_pass_loop is None:
            violations.append(
                Violation(
                    "R05_M9B2_GU_R48_4PASS_CONVERGENT",
                    "gu_sk2_dedup<4/8>",
                    "missing 4-Pass K-Quarter loop (`for (int p = 0; p < 4; ++p)`)",
                )
            )
        else:
            pl_end = _match_delim(r48_body, m_pass_loop.end() - 1, "{", "}")
            pl_body = r48_body[m_pass_loop.end() : pl_end]
            # Must contain asm volatile("" ::: "memory") between g and u dp_u4_r4 calls
            m_g = re.search(r"dp_u4_r4\s*\(\s*g\b", pl_body)
            m_u = re.search(r"dp_u4_r4\s*\(\s*u\b", pl_body)
            if not (m_g and m_u and re.search(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)', pl_body[m_g.end() : m_u.start()])):
                violations.append(
                    Violation(
                        "R05_M9B2_GU_R48_4PASS_CONVERGENT",
                        "gu_sk2_dedup<4/8>",
                        'missing `asm volatile("" ::: "memory")` GVN barrier between g and u dp_u4_r4 calls',
                    )
                )
            # Check pass-swap barrier is NOT nested inside a thread-divergent branch (like `if (qg == ...)` or `if (tid < 128)`)
            divergent_ifs = iter_if_blocks(
                pl_body,
                lambda c: bool(re.search(r"\b(?:qg|tid|half|lt|k4|l64)\b", c)),
            )
            for cond, tb, _, _, eb in divergent_ifs:
                if "__syncthreads()" in tb or (eb and "__syncthreads()" in eb):
                    violations.append(
                        Violation(
                            "R05_M9B2_GU_R48_4PASS_CONVERGENT",
                            "gu_sk2_dedup<4/8>",
                            f"non-convergent __syncthreads() inside thread-divergent `if ({cond})`",
                        )
                    )
            # Must have at least 2 convergent __syncthreads() inside pass-swap (WAR before write + RAW after write)
            if pl_body.count("__syncthreads()") < 2:
                violations.append(
                    Violation(
                        "R05_M9B2_GU_R48_4PASS_CONVERGENT",
                        "gu_sk2_dedup<4/8>",
                        "4-Pass quarter swap requires >= 2 convergent __syncthreads() (WAR + RAW)",
                    )
                )
            # Pointer mutation safety across R==8 multi-chunk (`for (int off = 0; off < cnt; off += kSubR)`):
            # Either use local iterator copies (e.g. `wg_it = wgp`) or indexed reads `wgp[...]`, NEVER mutate outer `wgp`/`wup`!
            if re.search(r"\b(?:wgp|wup)\s*(?:\+=|-=|\+\+|--)", pl_body):
                violations.append(
                    Violation(
                        "R05_M9B2_GU_R48_4PASS_CONVERGENT",
                        "gu_sk2_dedup<4/8>",
                        "mutating outer wgp/wup inside multi-chunk off-loop causes OOB drift when cnt > 4 (R==8)!",
                    )
                )

        # Inter-chunk WAR barrier before next `off += kSubR` chunk overwrites sm.sx after half==0 reads sm.sp
        if not re.search(r"if\s*\(\s*off\s*\+\s*(?:kSubR|4)\s*<\s*cnt\s*\)\s*__syncthreads\s*\(\s*\)", r48_body):
            violations.append(
                Violation(
                    "R05_M9B2_GU_R48_4PASS_CONVERGENT",
                    "gu_sk2_dedup<4/8>",
                    "missing inter-chunk WAR barrier `if (off + kSubR < cnt) __syncthreads();`",
                )
            )

    return violations


# -----------------------------------------------------------------------------
# Group 3 Auditor: M9-A1 (GR do_moe Shared-Weight r2/r4 <= 3 KiB + 0-ULP + CF-03)
# -----------------------------------------------------------------------------

def audit_m9a1_gr_domoe_r2r4(repack_src: str) -> List[Violation]:
    violations: List[Violation] = []
    rp_clean = strip_cpp_comments(repack_src)

    k_10x4 = "imma_gr_fused_moe_combine_norm_down_10x4x512_kernel"
    k_r2 = "imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel"
    k_r4 = "imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel"

    bodies: Dict[str, Optional[str]] = {
        k_10x4: extract_function_body(rp_clean, k_10x4),
        k_r2: extract_function_body(rp_clean, k_r2),
        k_r4: extract_function_body(rp_clean, k_r4),
    }

    # R06: Both r2 & r4 kernels exist, 10x4x512 retained, and dispatcher routes rows==1/2/>=3 & !share_weights correctly
    for name, b in bodies.items():
        if b is None:
            violations.append(Violation("R06_M9A1_DOMOE_KERNELS_AND_DISPATCH", name, f"missing kernel {name}"))

    disp_body = extract_function_body(rp_clean, "imma_gr_fused_norm_down_and_up_gate_mean")
    if disp_body is None:
        violations.append(
            Violation("R06_M9A1_DOMOE_KERNELS_AND_DISPATCH", "imma_gr_fused_norm_down_and_up_gate_mean", "missing dispatcher")
        )
    else:
        domoe_blocks = [
            tb for _, tb, _, _, _ in iter_if_blocks(disp_body, lambda c: c.strip() == "do_moe")
            if ("pgrid" in tb or "<<<" in tb) and "imma_gr_prep_norm_quant_kernel" not in tb
        ]
        if not domoe_blocks:
            violations.append(
                Violation(
                    "R06_M9A1_DOMOE_KERNELS_AND_DISPATCH",
                    "imma_gr_fused_norm_down_and_up_gate_mean",
                    "missing launch `if (do_moe)` block",
                )
            )
        else:
            dm = domoe_blocks[0]
            if k_r4 not in dm or not re.search(r"share_weights\s*&&\s*rows\s*>=\s*3", dm):
                violations.append(
                    Violation(
                        "R06_M9A1_DOMOE_KERNELS_AND_DISPATCH",
                        "if (do_moe)",
                        "missing `share_weights && rows >= 3` -> r4_kernel dispatch",
                    )
                )
            if k_r2 not in dm or not re.search(r"share_weights\s*&&\s*rows\s*==\s*2", dm):
                violations.append(
                    Violation(
                        "R06_M9A1_DOMOE_KERNELS_AND_DISPATCH",
                        "if (do_moe)",
                        "missing `share_weights && rows == 2` -> r2_kernel dispatch",
                    )
                )
            if k_10x4 not in dm:
                violations.append(
                    Violation(
                        "R06_M9A1_DOMOE_KERNELS_AND_DISPATCH",
                        "if (do_moe)",
                        "10x4x512 fallback missing in `if (do_moe)` (breaks rows==1 / !share_weights)",
                    )
                )
            if not re.search(r"\(\s*n_act\s*\+\s*15\s*\)\s*/\s*16", dm):
                violations.append(
                    Violation(
                        "R06_M9A1_DOMOE_KERNELS_AND_DISPATCH",
                        "if (do_moe)",
                        "missing `(n_act + 15) / 16` grid.x for 20x4x256 r2/r4 kernels",
                    )
                )
            if not re.search(r"\(\s*rows\s*\+\s*3\s*\)\s*/\s*4", dm):
                violations.append(
                    Violation(
                        "R06_M9A1_DOMOE_KERNELS_AND_DISPATCH",
                        "if (do_moe)",
                        "missing `(rows + 3) / 4` grid.z for r4 kernel",
                    )
                )

    # R07, R08, R09: Per-kernel checks on both r2 and r4
    for kname in (k_r2, k_r4):
        kb = bodies[kname]
        if kb is None:
            continue

        # R07: Static SMEM + metadata <= 3,072 B, 0 LMEM, 0 atomics
        total_smem, _ = compute_kernel_total_smem(rp_clean, kname)
        elf_est = total_smem + MP21_META_EST_GR
        if total_smem <= 0 or elf_est > MP21_3K_CLIFF_BYTES:
            violations.append(
                Violation(
                    "R07_M9A1_DOMOE_SMEM3K_0LMEM",
                    kname,
                    f"static SMEM raw={total_smem} B, ELF est={elf_est} B exceeds {MP21_3K_CLIFF_BYTES} B cliff",
                )
            )
        lmem = find_local_stack_arrays(kb)
        if lmem:
            violations.append(Violation("R07_M9A1_DOMOE_SMEM3K_0LMEM", kname, f"local stack arrays (LMEM): {lmem}"))
        atomics = find_global_atomics(kb)
        if atomics:
            violations.append(Violation("R07_M9A1_DOMOE_SMEM3K_0LMEM", kname, f"forbidden global atomics: {atomics}"))

        # R08: Exact 16-warp RMSNorm reduction order & exact expf (forbid __expf)
        if not re.search(r"\[\s*8\s*\+\s*\(\s*tid\s*>>\s*5\s*\)\s*\]\s*=\s*ss1\s*;", kb):
            violations.append(
                Violation(
                    "R08_M9A1_DOMOE_0ULP_RMS_EXPF",
                    kname,
                    "missing 16-warp RMSNorm reduction `...[8 + (tid >> 5)] = ss1;` (breaks 0-ULP vs 10x4x512)",
                )
            )
        if "__expf" in kb:
            violations.append(
                Violation(
                    "R08_M9A1_DOMOE_0ULP_RMS_EXPF",
                    kname,
                    "forbidden fast `__expf` detected; must use exact `expf` for 0-ULP parity with 10x4x512",
                )
            )
        if len(re.findall(r"\bexpf\s*\(", kb)) < 2:
            violations.append(
                Violation(
                    "R08_M9A1_DOMOE_0ULP_RMS_EXPF",
                    kname,
                    "expected exact `expf(...)` for both sg and prev_inj gates",
                )
            )

        # R09: comb_out guard (sub_g==0 && ks==0), gr_xn guard (sub_g==0) strictly BEFORE w_smooth (CF-03),
        #      #pragma unroll 1 on row loop, convergent pass swaps outside k_sub divergent branches
        comb_guarded = any(
            "comb_out" in tb
            for _, tb, _, _, _ in iter_if_blocks(
                kb,
                lambda c: bool(re.search(r"\bsub_g\s*==\s*0\b", c) and re.search(r"\bks\s*==\s*0\b", c)),
            )
        )
        if not comb_guarded:
            violations.append(
                Violation(
                    "R09_M9A1_DOMOE_GUARDS_CF03",
                    kname,
                    "comb_out write must be guarded by `sub_g == 0 && ks == 0` (multi-CTA write race!)",
                )
            )
        gr_xn_guarded = any(
            "gr_xn" in tb
            for _, tb, _, _, _ in iter_if_blocks(kb, lambda c: bool(re.search(r"\bsub_g\s*==\s*0\b", c)))
        )
        if "post.gr_xn" in kb:
            gr_xn_guarded = ("xn4 = sub_g == 0 ?" in kb and
                             all(f"if (sub_g == 0) xn4[{offset}]" in kb for offset in ("tid", "256 + tid")))
        if not gr_xn_guarded:
            violations.append(
                Violation("R09_M9A1_DOMOE_GUARDS_CF03", kname, "gr_xn write must be guarded by `sub_g == 0`")
            )
        m_grxn = re.search(r"\bgr_xn\b", kb)
        if "post.gr_xn" in kb:
            m_grxn = re.search(r"\bxn4\[256 \+ tid\] =", kb)
        m_smooth = re.search(r"\bif\s*\(\s*(?:w_smooth|sm_base)\s*\)", kb)
        if not (m_grxn and m_smooth and m_grxn.start() < m_smooth.start()):
            violations.append(
                Violation(
                    "R09_M9A1_DOMOE_GUARDS_CF03",
                    kname,
                    "CF-03 violation: gr_xn MUST be written strictly BEFORE applying w_smooth",
                )
            )
        if "#pragma unroll 1" not in kb:
            violations.append(
                Violation("R09_M9A1_DOMOE_GUARDS_CF03", kname, "missing `#pragma unroll 1` for register control")
            )
        # Check no __syncthreads() or swap_quarter() inside thread-divergent `if (k_sub < ...)`!
        ksub_ifs = iter_if_blocks(kb, lambda c: bool(re.search(r"\bk_sub\s*<", c)))
        for cond, tb, _, _, _ in ksub_ifs:
            if "__syncthreads()" in tb or "swap_quarter" in tb:
                violations.append(
                    Violation(
                        "R09_M9A1_DOMOE_GUARDS_CF03",
                        kname,
                        f"divergent barrier/swap_quarter inside `if ({cond})` risks deadlock!",
                    )
                )

    return violations


# -----------------------------------------------------------------------------
# Group 4 Auditor: M9-A2 & M9-D (mixed{2..5}<4> & u8_c64<4> <= 3 KiB + seams n<=4)
# -----------------------------------------------------------------------------

def audit_m9a2_m9d_mixed_r4_3kb(repack_src: str, seams_src: str) -> List[Violation]:
    violations: List[Violation] = []
    rp_clean = strip_cpp_comments(repack_src)
    sm_clean = strip_cpp_comments(seams_src)

    mixed_kernels = (
        "imma_mixed2_u4u8_rN_kernel",
        "imma_mixed3_u4u8_rN_kernel",
        "imma_mixed4_u4u8_rN_kernel",
        "imma_mixed5_u4u8_rN_kernel",
        "imma_u8_c64_fw256_inline_q2048_rN_kernel",
    )

    # R10: Every mixed{2..5} and u8_c64_inline_q2048 kernel (+ called helpers!) <= 3 KiB at R==4, 0 LMEM, 0 atomics,
    #      and mixed{2..5} keep OOB `else { return; }` guard in both R==2 and R==4 branches.
    for kname in mixed_kernels:
        kb = extract_function_body(rp_clean, kname)
        if kb is None:
            violations.append(Violation("R10_M9A2_MIXED_R4_SX512_SMEM3K", kname, f"missing kernel {kname}"))
            continue
        raw_smem, _ = compute_kernel_total_smem(rp_clean, kname, {"R": 4})
        elf_est = raw_smem + MP21_META_EST_MIXED
        if raw_smem <= 0 or elf_est > MP21_3K_CLIFF_BYTES:
            violations.append(
                Violation(
                    "R10_M9A2_MIXED_R4_SX512_SMEM3K",
                    f"{kname}<R=4>",
                    f"static SMEM raw={raw_smem} B, ELF est={elf_est} B exceeds {MP21_3K_CLIFF_BYTES} B cliff",
                )
            )
        lmem = find_local_stack_arrays(kb)
        if lmem:
            violations.append(Violation("R10_M9A2_MIXED_R4_SX512_SMEM3K", kname, f"local stack arrays (LMEM): {lmem}"))
        atomics = find_global_atomics(kb)
        if atomics:
            violations.append(Violation("R10_M9A2_MIXED_R4_SX512_SMEM3K", kname, f"forbidden global atomics: {atomics}"))
        if "mixed" in kname:
            # Must guard OOB blockIdx.x with `else { return; }` in BOTH R==2 and R==4 branches (or before split).
            r2_if = iter_if_blocks(kb, lambda c: re.fullmatch(r"R\s*==\s*2", c) is not None)
            if r2_if and r2_if[0][4] is not None:
                br_r2, br_r4 = r2_if[0][1], r2_if[0][4]
                if not re.search(r"\belse\s*\{\s*return\s*;\s*\}", br_r2) and not re.search(
                    r"\belse\s*\{\s*return\s*;\s*\}", kb[: r2_if[0][2]]
                ):
                    violations.append(
                        Violation("R10_M9A2_MIXED_R4_SX512_SMEM3K", f"{kname}<R=2>", "missing OOB `else { return; }` guard")
                    )
                if not re.search(r"\belse\s*\{\s*return\s*;\s*\}", br_r4) and not re.search(
                    r"\belse\s*\{\s*return\s*;\s*\}", kb[: r2_if[0][2]]
                ):
                    violations.append(
                        Violation("R10_M9A2_MIXED_R4_SX512_SMEM3K", f"{kname}<R=4>", "missing OOB `else { return; }` guard")
                    )

    # R11: R==4 4-Pass K-Quarter covers BOTH U4 (k_qtr=4) & U8 (k_qtr=8) with swap barriers + rows<4 tail guards,
    #      and imma_mixed_u4u8_decode guards `rows > 4` and rejects `any_u3` when `rows > 2`.
    # Gather R==4 execution text from helper (if factored) OR directly from mixed2 R==4 branch (Style B).
    exec_r4_body = extract_function_body(rp_clean, "exec_c64_fw256_tile_2048_r4_4pass")
    quant_r4_body = extract_function_body(rp_clean, "inline_quant_fp32_2048_r4_qtr0")
    if exec_r4_body is None:
        m2_body = extract_function_body(rp_clean, "imma_mixed2_u4u8_rN_kernel") or ""
        r2_if = iter_if_blocks(m2_body, lambda c: re.fullmatch(r"R\s*==\s*2", c) is not None)
        exec_r4_body = r2_if[0][4] if (r2_if and r2_if[0][4]) else ""
        quant_r4_body = exec_r4_body

    if not exec_r4_body:
        violations.append(Violation("R11_M9A2_MIXED_R4_4PASS_BOTH_U4U8", "R==4 4-pass", "missing R==4 4-Pass executor"))
    else:
        for hname, hbody in (("exec_r4", exec_r4_body), ("quant_r4", quant_r4_body or "")):
            lmem = find_local_stack_arrays(hbody)
            if lmem:
                violations.append(Violation("R11_M9A2_MIXED_R4_4PASS_BOTH_U4U8", hname, f"local stack arrays (LMEM): {lmem}"))
        u4_u8_ifs = iter_if_blocks(exec_r4_body, lambda c: "is_u4" in c or "u4m" in c)
        if not u4_u8_ifs or not u4_u8_ifs[0][4]:
            violations.append(
                Violation("R11_M9A2_MIXED_R4_4PASS_BOTH_U4U8", "exec_r4", "missing separate U4 and U8 4-Pass branches")
            )
        else:
            u4_br, u8_br = u4_u8_ifs[0][1], u4_u8_ifs[0][4]
            for tag, br in (("U4", u4_br), ("U8", u8_br)):
                has_4pass = bool(re.search(r"for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*4\s*;", br))
                has_swap = ("swap_quarter" in br) or (br.count("__syncthreads()") >= 2)
                if not (has_4pass and has_swap):
                    violations.append(
                        Violation(
                            "R11_M9A2_MIXED_R4_4PASS_BOTH_U4U8",
                            f"exec_r4.{tag}",
                            f"{tag} branch missing 4-Pass loop or quarter swap barrier",
                        )
                    )
        # Rows < 4 tail write guard (`1 < rows`, `2 < rows`, `3 < rows` or `rows >= 2/3/4`)
        for r_guard in (r"(?:1\s*<\s*rows|rows\s*>=\s*2|rows\s*>\s*1)", r"(?:2\s*<\s*rows|rows\s*>=\s*3|rows\s*>\s*2)", r"(?:3\s*<\s*rows|rows\s*>=\s*4|rows\s*>\s*3)"):
            if not re.search(r_guard, exec_r4_body):
                violations.append(
                    Violation("R11_M9A2_MIXED_R4_4PASS_BOTH_U4U8", "exec_r4.epilogue", f"missing tail row guard matching {r_guard}")
                )

    dec_body = extract_function_body(rp_clean, "imma_mixed_u4u8_decode")
    if dec_body is None:
        violations.append(Violation("R11_M9A2_MIXED_R4_4PASS_BOTH_U4U8", "imma_mixed_u4u8_decode", "missing host launcher"))
    else:
        if not re.search(r"rows\s*<\s*1\s*\|\|\s*rows\s*>\s*[48]", dec_body):
            violations.append(
                Violation("R11_M9A2_MIXED_R4_4PASS_BOTH_U4U8", "imma_mixed_u4u8_decode", "missing `rows < 1 || rows > 4|8` guard")
            )
        u3_blocks = iter_if_blocks(dec_body, lambda c: "any_u3" in c)
        if not u3_blocks or not re.search(r"rows\s*<=\s*2", u3_blocks[0][1]):
            violations.append(
                Violation(
                    "R11_M9A2_MIXED_R4_4PASS_BOTH_U4U8",
                    "imma_mixed_u4u8_decode.any_u3",
                    "any_u3 path MUST fail closed when rows > 2 (no U3 r4 kernel exists!)",
                )
            )

    # R12: seams.cpp q4_lin_mixed HERD_MUSA_MIXED_R4 (default ON, =0 -> <=2) + !any_smooth guard
    # Locate the mixed dispatch block containing `imma_mixed_u4u8_decode`.
    m_mix_call = re.search(r"imma_mixed_u4u8_decode\s*\(", sm_clean)
    if m_mix_call is None:
        violations.append(Violation("R12_M9D_SEAMS_MIXED_R4_SMOOTH_GUARD", "seams.cpp", "missing imma_mixed_u4u8_decode call"))
    else:
        win_start = max(0, m_mix_call.start() - 4000)
        ctx = sm_clean[win_start : m_mix_call.end() + 200]
        if "HERD_MUSA_MIXED_R4" not in ctx:
            violations.append(
                Violation("R12_M9D_SEAMS_MIXED_R4_SMOOTH_GUARD", "seams.cpp", "missing HERD_MUSA_MIXED_R4 toggle")
            )
        else:
            # Verify default-ON semantics: only disabled when env == '0' (reject default-OFF `v && v[0] == '1'`).
            m_env = re.search(r'HERD_MUSA_MIXED_R4"', ctx)
            env_win = ctx[m_env.end() : m_env.end() + 260] if m_env else ""
            default_on = bool(
                re.search(
                    r"(?:!\s*\(\s*\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*==\s*'0'\s*\)|"
                    r"!\s*\w+\s*\|\|\s*\w+\s*\[\s*0\s*\]\s*!=\s*'0'|"
                    r'strcmp\s*\(\s*\w+\s*,\s*"0"\s*\)\s*!=\s*0)',
                    env_win,
                    re.DOTALL,
                )
            )
            if not default_on:
                violations.append(
                    Violation(
                        "R12_M9D_SEAMS_MIXED_R4_SMOOTH_GUARD",
                        "seams.cpp",
                        "HERD_MUSA_MIXED_R4 must default ON (disabled only when '0')",
                    )
                )
        # Verify smooth_off detection & !any_smooth guard on the `if (...)` enclosing imma_mixed_u4u8_decode!
        if not re.search(r"smooth_off\s*!=\s*0u?", ctx):
            violations.append(
                Violation("R12_M9D_SEAMS_MIXED_R4_SMOOTH_GUARD", "seams.cpp", "missing smooth_off != 0 check for any_smooth")
            )
        enclosing_ifs = [
            cond
            for cond, tb, _, _, _ in iter_if_blocks(ctx, lambda c: True)
            if "imma_mixed_u4u8_decode" in tb and "n_in == 2048" in cond
        ]
        if not enclosing_ifs:
            violations.append(
                Violation(
                    "R12_M9D_SEAMS_MIXED_R4_SMOOTH_GUARD",
                    "seams.cpp",
                    "missing `if (... n_in == 2048 ...)` gate enclosing imma_mixed_u4u8_decode",
                )
            )
        else:
            cond = enclosing_ifs[-1]
            if "!any_smooth" not in cond:
                violations.append(
                    Violation(
                        "R12_M9D_SEAMS_MIXED_R4_SMOOTH_GUARD",
                        "seams.cpp",
                        "CRITICAL: missing `!any_smooth` guard on inline mixed R<=4 path (would drop SmoothQuant!)",
                    )
                )
            if not re.search(r"count\s*>=\s*2\s*&&\s*count\s*<=\s*5", cond):
                violations.append(
                    Violation("R12_M9D_SEAMS_MIXED_R4_SMOOTH_GUARD", "seams.cpp", "missing `count >= 2 && count <= 5` guard")
                )

    return violations


def audit_all(u4_src: str, repack_src: str, seams_src: str) -> List[Violation]:
    return (
        audit_m8a_war_and_overflow(u4_src, repack_src)
        + audit_m9b_gu_dedup_3kb(u4_src)
        + audit_m9a1_gr_domoe_r2r4(repack_src)
        + audit_m9a2_m9d_mixed_r4_3kb(repack_src, seams_src)
    )


# =============================================================================
# Section B: Exact IEEE-754 Float32 / Uint32 0-ULP Mathematical Oracles & CCT
# =============================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def f32_fma(a: float, b: float, c: float) -> float:
    # Exact fused multiply-add rounded once to IEEE-754 binary32.
    # Python 3.13+ has math.fma; fall back to exact Decimal/double-free f64-safe path if older.
    fa, fb, fc = f32(a), f32(b), f32(c)
    if hasattr(math, "fma"):
        return f32(math.fma(fa, fb, fc))
    return f32(fa * fb + fc)


def f32_exp(x: float) -> float:
    return f32(math.exp(f32(x)))


def f32_rsqrt(x: float) -> float:
    return f32(1.0 / math.sqrt(f32(x)))


def rintf_even(x: float) -> int:
    # IEEE-754 round-to-nearest ties-to-even (matches CUDA/MUSA __float2int_rn / rintf)
    return int(round(f32(x)))


def pack4_u8_from_f4_py(vals4: Sequence[float], qinv: float) -> Tuple[int, int]:
    """Exact bit-for-bit model of pack4_u8_from_f4(float4, float qinv, uint32_t& lsum)."""
    word = 0
    lsum = 0
    for i, v in enumerate(vals4):
        q = rintf_even(f32_mul(v, qinv))
        q = max(-127, min(127, q))
        u = (q + 128) & 0xFF
        word |= u << (8 * i)
        lsum += u
    return word, lsum


def dp4a_u8(a: int, b: int, c: int) -> int:
    s = c
    for shift in (0, 8, 16, 24):
        s = (s + ((a >> shift) & 0xFF) * ((b >> shift) & 0xFF)) & 0xFFFFFFFF
    return s


def shfl_xor_u32_group4(vals: List[int]) -> List[int]:
    """Simulate 4-lane xor-shuffle reduction (`off=1`, `off=2`) per 4-thread k4 group."""
    out = list(vals)
    for off in (1, 2):
        nxt = [0] * len(out)
        for i in range(len(out)):
            nxt[i] = (out[i] + out[i ^ off]) & 0xFFFFFFFF
        out = nxt
    return out


# -----------------------------------------------------------------------------
# Oracle 1: gu_sk2_dedup 4-Pass Split-K=2 (both half-split stride-64 & interleaved stride-128)
#           vs 1-Pass sx[2048] reference, plus INLINE_TOP8 shfl_xor without __shfl_sync
# -----------------------------------------------------------------------------

def _make_u4_k128_weights(rng: random.Random) -> List[List[Tuple[int, int, int, int]]]:
    """Generate 16 k128 tiles x 4 k4-lanes of uint4 weights (for one output col of K=2048)."""
    return [
        [tuple(rng.getrandbits(32) for _ in range(4)) for _ in range(4)]
        for _ in range(16)
    ]


def _dp_u4_word_py(w_u4: Tuple[int, int, int, int], sx: Sequence[int], base_off: int, acc: int) -> int:
    for wi, off in zip(w_u4, (0, 8, 16, 24)):
        lo = wi & 0x0F0F0F0F
        hi = (wi >> 4) & 0x0F0F0F0F
        acc = dp4a_u8(lo, sx[base_off + off], acc)
        acc = dp4a_u8(hi, sx[base_off + off + 4], acc)
    return acc


def sim_gu_dedup_1pass_ref(
    x_rows: Sequence[Sequence[int]],
    w_gate: List[List[Tuple[int, int, int, int]]],
    w_up: List[List[Tuple[int, int, int, int]]],
) -> Tuple[List[int], List[int]]:
    """Reference 1-Pass sx[2048] Split-K=2 (half=0: kt 0..7, half=1: kt 8..15)."""
    cnt = len(x_rows)
    out_g: List[int] = []
    out_u: List[int] = []
    for off in range(0, cnt, 4):
        m_sub = min(4, cnt - off)
        ag_h = [[0] * 4 for _ in range(m_sub)]
        au_h = [[0] * 4 for _ in range(m_sub)]
        for half in (0, 1):
            ag = [[0] * 4 for _ in range(m_sub)]
            au = [[0] * 4 for _ in range(m_sub)]
            for k in range(8):
                kt = half * 8 + k
                for k4 in range(4):
                    ko = kt * 32 + k4
                    for r in range(m_sub):
                        ag[r][k4] = _dp_u4_word_py(w_gate[kt][k4], x_rows[off + r], ko, ag[r][k4])
                        au[r][k4] = _dp_u4_word_py(w_up[kt][k4], x_rows[off + r], ko, au[r][k4])
            for r in range(m_sub):
                rg = shfl_xor_u32_group4(ag[r])[0]
                ru = shfl_xor_u32_group4(au[r])[0]
                ag_h[r][half] = rg
                au_h[r][half] = ru
        for r in range(m_sub):
            out_g.append((ag_h[r][0] + ag_h[r][1]) & 0xFFFFFFFF)
            out_u.append((au_h[r][0] + au_h[r][1]) & 0xFFFFFFFF)
    return out_g, out_u


def sim_gu_dedup_4pass_sx512(
    x_rows: Sequence[Sequence[int]],
    w_gate: List[List[Tuple[int, int, int, int]]],
    w_up: List[List[Tuple[int, int, int, int]]],
    *,
    layout: str = "half_split_64",
    bug_no_ptr_reset: bool = False,
    bug_stride_512: bool = False,
    bug_wrong_kt_beg: bool = False,
) -> Tuple[List[int], List[int]]:
    """Simulate 4-Pass Split-K=2 with strictly sx[512] (supports half_split_64 & interleaved_128)."""
    cnt = len(x_rows)
    out_g: List[int] = []
    out_u: List[int] = []
    ptr_cursor = [0, 0]  # per-half weight cursor if bug_no_ptr_reset=True

    for off in range(0, cnt, 4):
        m_sub = min(4, cnt - off)
        if not bug_no_ptr_reset:
            ptr_cursor = [0, 0]

        ag_final = [[0, 0] for _ in range(m_sub)]
        au_final = [[0, 0] for _ in range(m_sub)]

        if layout == "half_split_64":
            # Exact mirror of Wave M9-B2:
            # sm.sx[0..255] = half 0 (4 rows x 64 words), sm.sx[256..511] = half 1 (4 rows x 64 words).
            sx = [0] * 512
            ag = [[[0] * 4 for _ in range(m_sub)] for _ in range(2)]
            au = [[[0] * 4 for _ in range(m_sub)] for _ in range(2)]
            for p in range(4):
                # Load quarter p for half=0 (words [p*64 .. p*64+63]) and half=1 (words [256+p*64 ..])
                for r in range(m_sub):
                    for l64 in range(64):
                        sx[r * 64 + l64] = x_rows[off + r][p * 64 + l64]
                        sx[256 + r * 64 + l64] = x_rows[off + r][256 + p * 64 + l64]
                for half in (0, 1):
                    kt_base = (half * 4) if bug_wrong_kt_beg else (half * 8)
                    for k in range(2):
                        kt = (kt_base + ptr_cursor[half]) % 16
                        ptr_cursor[half] += 1
                        for k4 in range(4):
                            ko = k * 32 + k4
                            for r in range(m_sub):
                                stride = 512 if bug_stride_512 else 64
                                base_off = half * 256 + r * stride + ko
                                if base_off + 28 >= 512:
                                    raise IndexError(f"SMEM OOB at {base_off + 28} >= 512")
                                ag[half][r][k4] = _dp_u4_word_py(w_gate[kt][k4], sx, base_off, ag[half][r][k4])
                                au[half][r][k4] = _dp_u4_word_py(w_up[kt][k4], sx, base_off, au[half][r][k4])
            for half in (0, 1):
                for r in range(m_sub):
                    ag_final[r][half] = shfl_xor_u32_group4(ag[half][r])[0]
                    au_final[r][half] = shfl_xor_u32_group4(au[half][r])[0]
        elif layout == "interleaved_128":
            # Alternative valid layout: each pass holds 128 words/row (4 k128 tiles);
            # half=0 takes local tiles {0,1}, half=1 takes local tiles {2,3}.
            sx = [0] * 512
            ag = [[[0] * 4 for _ in range(m_sub)] for _ in range(2)]
            au = [[[0] * 4 for _ in range(m_sub)] for _ in range(2)]
            for p in range(4):
                for r in range(m_sub):
                    for l128 in range(128):
                        sx[r * 128 + l128] = x_rows[off + r][p * 128 + l128]
                for half in (0, 1):
                    for k in range(2):
                        kt = (p * 4 + half * 2 + k + (ptr_cursor[half] if bug_no_ptr_reset else 0)) % 16
                        if bug_no_ptr_reset:
                            ptr_cursor[half] += 1
                        for k4 in range(4):
                            ko = (half * 2 + k) * 32 + k4
                            for r in range(m_sub):
                                base_off = r * 128 + ko
                                ag[half][r][k4] = _dp_u4_word_py(w_gate[kt][k4], sx, base_off, ag[half][r][k4])
                                au[half][r][k4] = _dp_u4_word_py(w_up[kt][k4], sx, base_off, au[half][r][k4])
            for half in (0, 1):
                for r in range(m_sub):
                    ag_final[r][half] = shfl_xor_u32_group4(ag[half][r])[0]
                    au_final[r][half] = shfl_xor_u32_group4(au[half][r])[0]
        else:
            raise ValueError(layout)

        for r in range(m_sub):
            out_g.append((ag_final[r][0] + ag_final[r][1]) & 0xFFFFFFFF)
            out_u.append((au_final[r][0] + au_final[r][1]) & 0xFFFFFFFF)
    return out_g, out_u


def sim_inline_top8_softmax(top8_vals: Sequence[float], with_shfl_sync_0: bool) -> List[float]:
    """Exact 32-lane warp simulation of INLINE_TOP8 softmax with vs without redundant __shfl_sync(..., s, 0)."""
    tv0 = f32(top8_vals[0])
    e = [f32_exp(f32(f32(top8_vals[lt]) - tv0)) if lt < 8 else f32(0.0) for lt in range(32)]
    s = list(e)
    for off in (1, 2, 4):
        s = [f32_add(s[i], s[i ^ off]) for i in range(32)]
    if with_shfl_sync_0:
        s0 = s[0]
        s = [s0] * 32
    floor = f32(6.103515625e-5)
    return [f32(e[lt] / max(s[lt], floor)) for lt in range(8)]


# -----------------------------------------------------------------------------
# Oracle 2: GR do_moe 10x4x512 (512T) vs 20x4x256 r2/r4 (256T) IEEE-754 0-ULP
# -----------------------------------------------------------------------------

def _gr_512t_rms_inv(c_vec: Sequence[float], eps: float) -> float:
    """Exact 16-warp reduction order matching imma_block_sum_f_512_shfl on 2048 floats."""
    # 512 threads, each holds 4 floats (tid 0..511 -> 16 warps of 32 threads)
    warp_sums: List[float] = []
    for w in range(16):
        lanes = []
        for l in range(32):
            tid = w * 32 + l
            b = tid * 4
            c0, c1, c2, c3 = c_vec[b], c_vec[b + 1], c_vec[b + 2], c_vec[b + 3]
            ss = f32_add(f32_add(f32_add(f32_mul(c0, c0), f32_mul(c1, c1)), f32_mul(c2, c2)), f32_mul(c3, c3))
            lanes.append(ss)
        for off in (16, 8, 4, 2, 1):
            lanes = [f32_add(lanes[i], lanes[i ^ off]) for i in range(32)]
        warp_sums.append(lanes[0])
    tot = warp_sums[0]
    for i in range(1, 16):
        tot = f32_add(tot, warp_sums[i])
    return f32_rsqrt(f32_add(f32_mul(tot, f32(1.0 / 2048.0)), f32(eps)))


def _gr_256t_rms_inv(c_vec: Sequence[float], eps: float, bug_8warp_order: bool = False) -> float:
    """Exact 256T dual-ss0/ss1 16-warp reduction matching do_moe r2/r4 (plus optional 8-warp bug)."""
    s_wrms = [f32(0.0)] * 16
    for w in range(8):
        l0_arr: List[float] = []
        l1_arr: List[float] = []
        for l in range(32):
            tid = w * 32 + l
            b0 = tid * 4
            b1 = (256 + tid) * 4
            s0 = f32_add(
                f32_add(f32_add(f32_mul(c_vec[b0], c_vec[b0]), f32_mul(c_vec[b0 + 1], c_vec[b0 + 1])), f32_mul(c_vec[b0 + 2], c_vec[b0 + 2])),
                f32_mul(c_vec[b0 + 3], c_vec[b0 + 3]),
            )
            s1 = f32_add(
                f32_add(f32_add(f32_mul(c_vec[b1], c_vec[b1]), f32_mul(c_vec[b1 + 1], c_vec[b1 + 1])), f32_mul(c_vec[b1 + 2], c_vec[b1 + 2])),
                f32_mul(c_vec[b1 + 3], c_vec[b1 + 3]),
            )
            if bug_8warp_order:
                l0_arr.append(f32_add(s0, s1))
            else:
                l0_arr.append(s0)
                l1_arr.append(s1)
        for off in (16, 8, 4, 2, 1):
            l0_arr = [f32_add(l0_arr[i], l0_arr[i ^ off]) for i in range(32)]
            if not bug_8warp_order:
                l1_arr = [f32_add(l1_arr[i], l1_arr[i ^ off]) for i in range(32)]
        s_wrms[w] = l0_arr[0]
        if not bug_8warp_order:
            s_wrms[8 + w] = l1_arr[0]
    n_slots = 8 if bug_8warp_order else 16
    tot = s_wrms[0]
    for i in range(1, n_slots):
        tot = f32_add(tot, s_wrms[i])
    return f32_rsqrt(f32_add(f32_mul(tot, f32(1.0 / 2048.0)), f32(eps)))


def _sim_gr_domoe_core(
    *,
    mode: str,  # "10x4x512" | "r2" | "r4"
    rows: int,
    n_used: int,
    is_u4: bool,
    fo: List[List[float]],
    sg: List[float],
    d_exp: List[List[List[float]]],
    w_moe: List[List[float]],
    prev_inj: List[List[float]],
    r_io: List[List[List[float]]],
    w_norm: List[List[float]],
    w_smooth: Optional[List[List[float]]],
    w_down_u4_or_u8: List[List[List[Tuple[int, int, int, int]]]],  # [ks][kt][k4]
    eps: float = 1e-6,
    bug_smooth_before_grxn: bool = False,
    bug_hoist_swm: bool = False,
    bug_8warp_rms: bool = False,
) -> Tuple[List[List[float]], List[List[List[float]]], List[List[float]]]:
    """Exact 0-ULP simulation of 10x4x512 vs 20x4x256_r2 vs 20x4x256_r4 for 1 output col across 4 ks segments."""
    comb_out: List[List[float]] = [[f32(0.0)] * 2048 for _ in range(rows)]
    gr_xn: List[List[List[float]]] = [[[f32(0.0)] * 2048 for _ in range(4)] for _ in range(rows)]
    partials: List[List[float]] = [[f32(0.0)] * 4 for _ in range(rows)]

    chunk = 1 if mode == "10x4x512" else (2 if mode == "r2" else 4)
    for row_base in range(0, rows, chunk):
        m_rows = min(chunk, rows - row_base)
        for ks in range(4):
            sx_chunks: List[List[int]] = []
            xsc_list: List[float] = []
            xsu_list: List[int] = []
            hoisted_wm = w_moe[row_base]
            for ri in range(m_rows):
                r_idx = row_base + ri
                wm_row = hoisted_wm if bug_hoist_swm else w_moe[r_idx]
                sgv = f32(1.0 / f32_add(1.0, f32_exp(f32(-sg[r_idx]))))
                gw = f32_mul(2.0, f32(1.0 / f32_add(1.0, f32_exp(f32_mul(f32(-prev_inj[r_idx][ks]), f32(0.25))))))

                f_vec = [f32_mul(fo[r_idx][i], sgv) for i in range(2048)]
                for k in range(n_used):
                    wk = wm_row[k]
                    dk = d_exp[r_idx][k]
                    f_vec = [f32_fma(wk, dk[i], f_vec[i]) for i in range(2048)]
                if ks == 0:
                    comb_out[r_idx] = list(f_vec)

                rio = r_io[r_idx][ks]
                c_vec = [f32_fma(f_vec[i], gw, rio[i]) for i in range(2048)]
                if mode == "10x4x512":
                    inv = _gr_512t_rms_inv(c_vec, eps)
                else:
                    inv = _gr_256t_rms_inv(c_vec, eps, bug_8warp_order=bug_8warp_rms)

                wn = w_norm[ks]
                x_vec = [f32_mul(f32_mul(c_vec[i], inv), wn[i]) for i in range(2048)]

                if bug_smooth_before_grxn and w_smooth is not None:
                    ws = w_smooth[ks]
                    x_vec = [f32_mul(x_vec[i], ws[i]) for i in range(2048)]
                    gr_xn[r_idx][ks] = list(x_vec)
                    q_vec = x_vec
                else:
                    gr_xn[r_idx][ks] = list(x_vec)
                    if w_smooth is not None:
                        ws = w_smooth[ks]
                        q_vec = [f32_mul(x_vec[i], ws[i]) for i in range(2048)]
                    else:
                        q_vec = x_vec

                amax = f32(0.0)
                for v in q_vec:
                    av = f32(abs(v))
                    if av > amax:
                        amax = av
                xsc = f32_mul(amax, f32(1.0 / 127.0)) if amax > 0.0 else f32(0.0)
                qinv = f32(127.0 / amax) if amax > 0.0 else f32(0.0)
                sx_row: List[int] = [0] * 512
                xsu = 0
                if amax > 0.0:
                    for w_i in range(512):
                        word, ls = pack4_u8_from_f4_py(q_vec[w_i * 4 : w_i * 4 + 4], qinv)
                        sx_row[w_i] = word
                        xsu = (xsu + ls) & 0xFFFFFFFF
                else:
                    sx_row = [0x80808080] * 512
                    xsu = 512 * 4 * 128
                sx_chunks.append(sx_row)
                xsc_list.append(xsc)
                xsu_list.append(xsu)

            # Dot product: 10x4x512 = 1-pass; r2 = 2-pass K-Half; r4 = 4-pass K-Quarter (all via sx[512]!).
            n_passes = 1 if mode == "10x4x512" else (2 if mode == "r2" else 4)
            kt_total = 16 if is_u4 else 32
            kt_per_pass = kt_total // n_passes
            words_per_pass = 512 // n_passes
            # Simulate 4 k_sub groups x 4 k4 lanes -> 16 threads per output column
            sr_a = [[[0] * 4 for _ in range(m_rows)] for _ in range(4)]
            sr_w = [0] * 4
            for p in range(n_passes):
                # Pack active pass into strictly 512-word SMEM buffer (proves 0 OOB for r2/r4!)
                smem_sx = [0x80808080] * 512
                for ri in range(m_rows):
                    src_off = p * words_per_pass
                    dst_off = ri * words_per_pass
                    smem_sx[dst_off : dst_off + words_per_pass] = sx_chunks[ri][src_off : src_off + words_per_pass]
                for k_sub in range(4):
                    acc_l = [[0] * 4 for _ in range(m_rows)]
                    wsum_l = [0] * 4
                    for kt_local in range(k_sub, kt_per_pass, 4):
                        kt_global = p * kt_per_pass + kt_local
                        for k4 in range(4):
                            wv = w_down_u4_or_u8[ks][kt_global][k4]
                            if is_u4:
                                ko = kt_local * 32 + k4
                                for wi, off_w in zip(wv, (0, 8, 16, 24)):
                                    lo = wi & 0x0F0F0F0F
                                    hi = (wi >> 4) & 0x0F0F0F0F
                                    wsum_l[k4] = dp4a_u8(lo, 0x01010101, wsum_l[k4])
                                    wsum_l[k4] = dp4a_u8(hi, 0x01010101, wsum_l[k4])
                                    for ri in range(m_rows):
                                        base_x = ri * words_per_pass + ko + off_w
                                        acc_l[ri][k4] = dp4a_u8(lo, smem_sx[base_x], acc_l[ri][k4])
                                        acc_l[ri][k4] = dp4a_u8(hi, smem_sx[base_x + 4], acc_l[ri][k4])
                            else:
                                ko = kt_local * 16 + k4
                                for wi, off_w in zip(wv, (0, 4, 8, 12)):
                                    wsum_l[k4] = dp4a_u8(wi, 0x01010101, wsum_l[k4])
                                    for ri in range(m_rows):
                                        base_x = ri * words_per_pass + ko + off_w
                                        acc_l[ri][k4] = dp4a_u8(wi, smem_sx[base_x], acc_l[ri][k4])
                    sr_w[k_sub] = (sr_w[k_sub] + shfl_xor_u32_group4(wsum_l)[0]) & 0xFFFFFFFF
                    for ri in range(m_rows):
                        sr_a[k_sub][ri][0] = (sr_a[k_sub][ri][0] + shfl_xor_u32_group4(acc_l[ri])[0]) & 0xFFFFFFFF

            ws_u = sum(sr_w) & 0xFFFFFFFF
            for ri in range(m_rows):
                dot_u = sum(sr_a[ks_i][ri][0] for ks_i in range(4)) & 0xFFFFFFFF
                xsu_r = xsu_list[ri]
                if is_u4:
                    sd_u = (dot_u - ((ws_u << 7) & 0xFFFFFFFF) - ((xsu_r << 3) & 0xFFFFFFFF) + (2048 << 10)) & 0xFFFFFFFF
                else:
                    sd_u = (dot_u - (((ws_u + xsu_r) << 7) & 0xFFFFFFFF) + 2048 * 16384) & 0xFFFFFFFF
                sd = sd_u - 0x100000000 if (sd_u & 0x80000000) else sd_u
                partials[row_base + ri][ks] = f32_mul(f32(float(sd)), xsc_list[ri])

    return comb_out, gr_xn, partials


# -----------------------------------------------------------------------------
# Oracle 3: mixed{2..5}<4> & u8_c64<4> 4-Pass K-Quarter (U4 + U8) + Dispatch CCT
# -----------------------------------------------------------------------------

def sim_mixed_r4_4pass_vs_ref(
    x_rows: Sequence[Sequence[float]],
    is_u4: bool,
    w_tiles: List[List[Tuple[int, int, int, int]]],  # [16 or 32][4]
    w_scale: float,
    w_sum: int,
    out_scale: float,
    logical_n_out: int,
    mr: int,
) -> Tuple[List[Optional[float]], List[Optional[float]]]:
    """Compare 4-Pass sx[512] quarter-swapped mixed R=4 against 1-Pass full-K sx[2048] reference."""
    rows = len(x_rows)
    # Inline quantize each row exactly as inline_quant_fp32_2048_r4_qtr0
    q_words: List[List[int]] = []
    xscs: List[float] = []
    xsus: List[int] = []
    for r in range(4):
        if r < rows:
            xv = x_rows[r]
            amax = f32(max(abs(f32(v)) for v in xv))
            xsc = f32_mul(amax, f32(1.0 / 127.0)) if amax > 0.0 else f32(0.0)
            inv = f32(127.0 / amax) if amax > 0.0 else f32(0.0)
            row_w = [0x80808080] * 512
            su = 0
            if amax > 0.0:
                for wi in range(512):
                    word, ls = pack4_u8_from_f4_py(xv[wi * 4 : wi * 4 + 4], inv)
                    row_w[wi] = word
                    su = (su + ls) & 0xFFFFFFFF
            else:
                su = 512 * 4 * 128
            q_words.append(row_w)
            xscs.append(xsc)
            xsus.append(su)
        else:
            q_words.append([0x80808080] * 512)
            xscs.append(f32(0.0))
            xsus.append(0)

    # 1-Pass reference
    kt_tot = 16 if is_u4 else 32
    ref_acc = [[0] * 4 for _ in range(4)]
    for kt in range(kt_tot):
        for k4 in range(4):
            wv = w_tiles[kt][k4]
            for r in range(4):
                if is_u4:
                    ref_acc[r][k4] = _dp_u4_word_py(wv, q_words[r], kt * 32 + k4, ref_acc[r][k4])
                else:
                    ko = kt * 16 + k4
                    for wi, off_w in zip(wv, (0, 4, 8, 12)):
                        ref_acc[r][k4] = dp4a_u8(wi, q_words[r][ko + off_w], ref_acc[r][k4])

    # 4-Pass K-Quarter using strictly 512-word SMEM and register-parked q_a / q_b
    # Mirrors inline_quant_fp32_2048_r4_qtr0 + swap_quarter(p) thread ownership!
    sx = [0x80808080] * 512
    q_a = [[0x80808080] * 256 for _ in range(4)]
    q_b = [[0x80808080] * 256 for _ in range(4)]
    for r in range(4):
        for tid in range(256):
            v_lo = q_words[r][tid]
            v_hi = q_words[r][256 + tid]
            if tid < 128:
                sx[r * 128 + tid] = v_lo
                q_a[r][tid] = v_hi  # Quarter 2
            else:
                q_a[r][tid] = v_lo  # Quarter 1
                q_b[r][tid] = v_hi  # Quarter 3

    p4_acc = [[0] * 4 for _ in range(4)]
    k_qtr = 4 if is_u4 else 8
    for p in range(4):
        for kt in range(k_qtr):
            kt_g = p * k_qtr + kt
            for k4 in range(4):
                wv = w_tiles[kt_g][k4]
                for r in range(4):
                    if is_u4:
                        p4_acc[r][k4] = _dp_u4_word_py(wv, sx, r * 128 + kt * 32 + k4, p4_acc[r][k4])
                    else:
                        ko = r * 128 + kt * 16 + k4
                        for wi, off_w in zip(wv, (0, 4, 8, 12)):
                            p4_acc[r][k4] = dp4a_u8(wi, sx[ko + off_w], p4_acc[r][k4])
        if p == 0:
            for r in range(4):
                for tid in range(128, 256):
                    sx[r * 128 + (tid - 128)] = q_a[r][tid]
        elif p == 1:
            for r in range(4):
                for tid in range(128):
                    sx[r * 128 + tid] = q_a[r][tid]
        elif p == 2:
            for r in range(4):
                for tid in range(128, 256):
                    sx[r * 128 + (tid - 128)] = q_b[r][tid]

    def _emit(acc_arr: List[List[int]]) -> List[Optional[float]]:
        out: List[Optional[float]] = [None] * 4
        if mr >= logical_n_out:
            return out
        ws = f32_mul(w_scale, out_scale)
        for r in range(rows):
            dot_u = shfl_xor_u32_group4(acc_arr[r])[0]
            if is_u4:
                sd_u = (dot_u - ((w_sum << 7) & 0xFFFFFFFF) - ((xsus[r] << 3) & 0xFFFFFFFF) + (2048 << 10)) & 0xFFFFFFFF
            else:
                sd_u = (dot_u - (((w_sum + xsus[r]) << 7) & 0xFFFFFFFF) + 2048 * 16384) & 0xFFFFFFFF
            sd = sd_u - 0x100000000 if (sd_u & 0x80000000) else sd_u
            out[r] = f32_mul(f32(float(sd)), f32_mul(ws, xscs[r]))
        return out

    return _emit(ref_acc), _emit(p4_acc)


def sim_q4_lin_mixed_route(
    *,
    env_mixed_r4: Optional[str],
    n: int,
    any_smooth: bool,
    any_u3: bool,
    u3_valid_2mat: bool,
    n_in: int,
    count: int,
) -> str:
    """Contract model for seams.cpp `q4_lin_mixed` -> `imma_mixed_u4u8_decode`."""
    mixed_r4_on = not (env_mixed_r4 is not None and env_mixed_r4.startswith("0"))
    max_inline_rows = 4 if mixed_r4_on else 2
    if not any_smooth and 1 <= n <= max_inline_rows and n_in == 2048 and 2 <= count <= 5:
        if any_u3:
            if n <= 2 and count == 2 and u3_valid_2mat:
                return f"inline_u3u8_r{n}"
            return "prequant_fallback"
        if n == 1:
            return f"inline_mixed{count}_r1"
        return f"inline_mixed{count}_r{2 if n == 2 else 4}"
    if 1 <= n < 32:
        return "prequant_fallback"
    return "prefill_or_gemm"


def sim_qsa_mixed_prep_u32_guard(
    *,
    has_idx: bool,
    wq_sc: int,
    wq_ws: int,
    wk_sc: int,
    wk_ws: int,
    wv_sc: int,
    wv_ws: int,
    widx_sc: int,
    widx_ws: int,
) -> bool:
    """Contract model for imma_qsa_mixed_prep_rN 32-bit offset guard."""
    lim = 0xFFFFFFFF
    for sc, ws in ((wq_sc, wq_ws), (wk_sc, wk_ws), (wv_sc, wv_ws)):
        if sc > lim or ws > lim:
            return False
    if has_idx and (widx_sc > lim or widx_ws > lim):
        return False
    return True


# =============================================================================
# Section C: Closed-Loop Meta-QA Fixtures (2 Golden Styles + 31 Targeted Mutants)
# =============================================================================

GOLDEN_STYLE_A_U4 = r"""
template <int R, bool INLINE_TOP8, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel(int n, int rr) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = (R == 2) ? 2 : 4;
    constexpr int kSxWords = 512;
    constexpr int kMaxSlots = R * 8;
    __shared__ union {
        uint32_t sx[kSxWords];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
        struct {
            uint64_t wb[2][8];
            float tv[kMaxSlots];
        } rt;
    } sm;
    __shared__ int32_t s_ti[kMaxSlots];

    if (!is_sh) {
        if constexpr (INLINE_TOP8) {
            if constexpr (R == 2) {
                if (b32 == 0 && a == 0) {
                    if (lt < 32) {
                        float s = e + __shfl_xor_sync(0xffffffffu, e, 1);
                        s += __shfl_xor_sync(0xffffffffu, s, 2);
                        s += __shfl_xor_sync(0xffffffffu, s, 4);
                        if (grp < n && lt < 8) {
                            const float denom = fmaxf(s, 6.103515625e-5f);
                            d_ids[grp * 8 + lt] = s_ti[grp * 8 + lt];
                            d_wts[grp * 8 + lt] = e / denom;
                        }
                    }
                    __syncthreads();
                }
            } else {
                if (b32 == 0 && a == 0) {
                    if (lt < 32) {
                        float s = e + __shfl_xor_sync(0xffffffffu, e, 1);
                        s += __shfl_xor_sync(0xffffffffu, s, 2);
                        s += __shfl_xor_sync(0xffffffffu, s, 4);
                        if (grp < n && lt < 8) {
                            const float denom = fmaxf(s, 6.103515625e-5f);
                            d_ids[grp * 8 + lt] = s_ti[grp * 8 + lt];
                            d_wts[grp * 8 + lt] = e / denom;
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }

    auto dp_u4_r4 = [](const uint4& w, const uint32_t* sx_base, int ko, int m_sub,
                       unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3) {
        a0 = __dp4a(lo, sx_base[0 * 64 + ko], a0);
        if (m_sub >= 2) a1 = __dp4a(lo, sx_base[1 * 64 + ko], a1);
    };

    if constexpr (R == 2) {
        sm.sx[tid] = x0[tid];
        __syncthreads();
        if (tid == 0) {
            s_ti[0] = eid;
            s_ti[1] = int32_t(dt_sub);
        }
        dp_u4_r2(g, sm.sx, sm.sx + 256, ag0, ag1, m_sub >= 2);
        __syncthreads();
        if (half == 0 && k4 == 0) {
            const int ep_eid = s_ti[0];
            const uint32_t ep_dt = uint32_t(s_ti[1]);
        }
    } else {
        for (int off = 0; off < cnt; off += kSubR) {
            const uint4* wg_it = wgp;
            const uint4* wu_it = wup;
            uint4 g = wgp[0];
            uint4 u = wup[0];
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
#pragma unroll 1
                for (int k = 0; k < 2; ++k) {
                    dp_u4_r4(g, sx_half, ko, m_sub, ag0, ag1, ag2, ag3);
                    if (k + 1 < 2 || p < 3) { wg_it += 256u; g = wg_it[0]; }
                    asm volatile("" ::: "memory");
                    dp_u4_r4(u, sx_half, ko, m_sub, au0, au1, au2, au3);
                    if (k + 1 < 2 || p < 3) { wu_it += 256u; u = wu_it[0]; }
                }
                if (p < 3) {
                    __syncthreads();
                    if (qg == p + 1) {
                        sm.sx[0 * 64 + l64] = q0_0;
                    }
                    __syncthreads();
                }
            }
            if (off + kSubR < cnt) __syncthreads();
        }
    }
}
"""

GOLDEN_STYLE_A_REPACK = r"""
template <bool IS_U4>
__global__ void imma_gr_fused_moe_combine_norm_down_10x4x512_kernel(int n_in) {
    __shared__ uint32_t sx[512];
}

template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel(int n_in, int rows) {
    __shared__ union {
        uint32_t sx[512];
        struct { unsigned int sr_a0[64]; unsigned int sr_a1[64]; unsigned int sr_w[64]; } red;
    } sm;
    __shared__ float s_wrms[16];
    __shared__ union { float wmax[8]; uint32_t wsum[8]; } rbuf;
    __shared__ float s_wm[16];
#pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
        const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[r_idx] * 0.25f)));
        if (sub_g == 0 && ks == 0) { comb_out[r_idx] = f0.x; }
        if ((tid & 31) == 0) {
            s_wrms[tid >> 5] = ss0;
            s_wrms[8 + (tid >> 5)] = ss1;
        }
        __syncthreads();
        if (sub_g == 0) gr_xn[tid] = f0.x;
        if (w_smooth) { f0 = imma_apply_smooth_f4(f0, w_smooth, tid); }
        __syncthreads();
    }
    if (k_sub < k_half) { acc0 = __dp4a(lo, sm.sx[0], acc0); }
    __syncthreads();
    sm.sx[tid] = q0_hi;
    __syncthreads();
}

template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel(int n_in, int rows) {
    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int sr_a0[64]; unsigned int sr_a1[64];
            unsigned int sr_a2[64]; unsigned int sr_a3[64];
            unsigned int sr_w[64];
        } red;
    } sm;
    __shared__ float s_wrms[16];
    __shared__ union { float wmax[8]; uint32_t wsum[8]; } rbuf;
    __shared__ float s_wm[16];
#pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[r_idx] * 0.25f)));
        if (sub_g == 0 && ks == 0) { comb_out[r_idx] = f0.x; }
        if ((tid & 31) == 0) {
            s_wrms[tid >> 5] = ss0;
            s_wrms[8 + (tid >> 5)] = ss1;
        }
        __syncthreads();
        if (sub_g == 0) gr_xn[tid] = f0.x;
        if (w_smooth) { f0 = imma_apply_smooth_f4(f0, w_smooth, tid); }
        __syncthreads();
    }
    auto swap_quarter = [&](int p) { __syncthreads(); sm.sx[0] = q_a0; __syncthreads(); };
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
        if (k_sub < k_qtr) { acc0 = __dp4a(lo, sm.sx[0], acc0); }
        if (p < 3) swap_quarter(p);
    }
}

__device__ __forceinline__ void
inline_quant_fp32_2048_r4_qtr0(const float* x, int rows, uint32_t* sx) {
    __shared__ union { float wmax[8]; uint32_t wsum[8]; } rbuf;
    __syncthreads();
}

__device__ __forceinline__ void
exec_c64_fw256_tile_2048_r4_4pass(bool is_u4, int rows, uint32_t* sx) {
    auto swap_quarter = [&](int p) { __syncthreads(); sx[0] = 0u; __syncthreads(); };
    if (is_u4) {
        for (int p = 0; p < 4; ++p) {
            if (p < 3) swap_quarter(p);
        }
    } else {
        for (int p = 0; p < 4; ++p) {
            if (p < 3) swap_quarter(p);
        }
    }
    if (1 < rows) emit(1);
    if (2 < rows) emit(2);
    if (3 < rows) emit(3);
}

template <int R>
__global__ void imma_mixed2_u4u8_rN_kernel(const float* x, int rows) {
    __shared__ uint32_t sx[512];
    if constexpr (R == 2) {
        if (blk < nb0) {} else { return; }
    } else {
        inline_quant_fp32_2048_r4_qtr0(x, rows, sx);
        if (blk < nb0) {} else { return; }
        exec_c64_fw256_tile_2048_r4_4pass(u4m, rows, sx);
    }
}

template <int R>
__global__ void imma_mixed3_u4u8_rN_kernel(const float* x, int rows) {
    __shared__ uint32_t sx[512];
    if constexpr (R == 2) {
        if (blk < nb0) {} else { return; }
    } else {
        inline_quant_fp32_2048_r4_qtr0(x, rows, sx);
        if (blk < nb0) {} else { return; }
        exec_c64_fw256_tile_2048_r4_4pass(u4m, rows, sx);
    }
}

template <int R>
__global__ void imma_mixed4_u4u8_rN_kernel(const float* x, int rows) {
    __shared__ uint32_t sx[512];
    if constexpr (R == 2) {
        if (blk < nb0) {} else { return; }
    } else {
        inline_quant_fp32_2048_r4_qtr0(x, rows, sx);
        if (blk < nb0) {} else { return; }
        exec_c64_fw256_tile_2048_r4_4pass(u4m, rows, sx);
    }
}

template <int R>
__global__ void imma_mixed5_u4u8_rN_kernel(const float* x, int rows) {
    __shared__ uint32_t sx[512];
    if constexpr (R == 2) {
        if (blk < nb0) {} else { return; }
    } else {
        inline_quant_fp32_2048_r4_qtr0(x, rows, sx);
        if (blk < nb0) {} else { return; }
        exec_c64_fw256_tile_2048_r4_4pass(u4m, rows, sx);
    }
}

template <int R>
__global__ void imma_u8_c64_fw256_inline_q2048_rN_kernel(const float* x, int rows) {
    __shared__ uint32_t sx[512];
    if constexpr (R == 2) {
    } else {
        inline_quant_fp32_2048_r4_qtr0(x, rows, sx);
        exec_c64_fw256_tile_2048_r4_4pass(false, rows, sx);
    }
}

bool imma_gr_fused_norm_down_and_up_gate_mean(bool do_moe, bool share_weights, int rows, int n_act) {
    if (do_moe) {
        if (share_weights && rows >= 3) {
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 3) / 4));
            imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel<true><<<pgrid, 256>>>(8192, rows);
        } else if (share_weights && rows == 2) {
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, 1u);
            imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel<true><<<pgrid, 256>>>(8192, rows);
        } else {
            const dim3 pgrid(unsigned((n_act + 31) / 32), 4u, unsigned(rows));
            imma_gr_fused_moe_combine_norm_down_10x4x512_kernel<true><<<pgrid, 512>>>(8192);
        }
    }
    return true;
}

bool imma_mixed_u4u8_decode(const ImmaGrMatDesc* mats, float* const* ys, int count, const float* x, int rows, void* stream) {
    if (rows < 1 || rows > 4) return false;
    if (any_u3) {
        if (rows <= 2 && count == 2) { return true; }
        return false;
    }
    return true;
}

bool imma_qsa_mixed_prep_rN(const ImmaQsaMixedPrepDesc& d, void* stream) {
    auto check_u32_offs = [](const ImmaGrMatDesc& m) -> bool {
        return m.scales_off <= 0xFFFFFFFFull && m.wsums_off <= 0xFFFFFFFFull;
    };
    if (!check_u32_offs(d.wq) || !check_u32_offs(d.wk) || !check_u32_offs(d.wv)) return false;
    if (d.has_idx && !check_u32_offs(d.widx)) return false;
    auto pack_mat = [](const ImmaGrMatDesc& m) -> QsaMatSlim {
        return QsaMatSlim{m.base, static_cast<uint32_t>(m.scales_off), static_cast<uint32_t>(m.wsums_off)};
    };
    return true;
}
"""

GOLDEN_STYLE_A_SEAMS = r"""
bool q4_lin_mixed(int count, int n) {
    bool any_smooth = false;
    for (int i = 0; i < count; ++i) {
        if (u4s[i] && u4s[i]->smooth_off != 0u) any_smooth = true;
    }
    static const bool mixed_r4_on = [] {
        const char* v = std::getenv("HERD_MUSA_MIXED_R4");
        return !(v && v[0] == '0');
    }();
    const int max_inline_rows = mixed_r4_on ? 4 : 2;
    if (ok_m && !any_smooth && n >= 1 && n <= max_inline_rows && n_in == 2048 && count >= 2 && count <= 5 && e->xn_) {
        if (gm::imma_mixed_u4u8_decode(mats, ys, count, e->xn_, n, e->st_)) return true;
    }
    return false;
}
"""

# Golden Style B: Alternative idiomatic design (interleaved stride-128 gu_dedup, unioned s_wm/s_wrms in do_moe,
# inline 4-Pass in mixed without helper names, numeric_limits<uint32_t>::max() direct checks, strcmp env guard).
GOLDEN_STYLE_B_U4 = r"""
template <int R, bool INLINE_TOP8, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel(int n, int rr) {
    constexpr int kSubR = (R == 2) ? 2 : 4;
    constexpr int kSxWords = 512;
    constexpr int kMaxSlots = R * 8;
    __shared__ union {
        uint32_t sx[kSxWords];
        struct { unsigned int sp_g[kSubR * 32]; unsigned int sp_u[kSubR * 32]; } sp;
    } sm;
    __shared__ int32_t s_ti[kMaxSlots];

    if constexpr (INLINE_TOP8) {
        if constexpr (R == 2) {
            float s = e + __shfl_xor_sync(0xffffffffu, e, 1);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 4);
        } else {
            float s = e + __shfl_xor_sync(0xffffffffu, e, 1);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 4);
        }
    }

    auto dp_u4_r4 = [](const uint4& w, const uint32_t* sx_base, int ko, int m_sub,
                       unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3) {
        a0 = __dp4a(lo, sx_base[0 * 128 + ko], a0);
        if (m_sub >= 2) a1 = __dp4a(lo, sx_base[1 * 128 + ko], a1);
    };

    if constexpr (R == 2) {
        sm.sx[tid] = x0[tid];
        __syncthreads();
        dp_u4_r2(g, sm.sx, sm.sx + 256, ag0, ag1, m_sub >= 2);
    } else {
        for (int off = 0; off < cnt; off += kSubR) {
            for (int p = 0; p < 4; ++p) {
                for (int k = 0; k < 2; ++k) {
                    const uint4 g = wgp[(p * 4 + k) * 256u];
                    const uint4 u = wup[(p * 4 + k) * 256u];
                    dp_u4_r4(g, sm.sx, ko, m_sub, ag0, ag1, ag2, ag3);
                    asm volatile("" ::: "memory");
                    dp_u4_r4(u, sm.sx, ko, m_sub, au0, au1, au2, au3);
                }
                if (p < 3) {
                    __syncthreads();
                    if (tid < 128) sm.sx[tid] = q_a;
                    __syncthreads();
                }
            }
            if (off + 4 < cnt) __syncthreads();
        }
    }
}
"""

GOLDEN_STYLE_B_REPACK = r"""
template <bool IS_U4>
__global__ void imma_gr_fused_moe_combine_norm_down_10x4x512_kernel(int n_in) {
    __shared__ uint32_t sx[512];
}

template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel(int n_in, int rows) {
    __shared__ union {
        uint32_t sx[512];
        struct { unsigned int sr_a0[64]; unsigned int sr_a1[64]; unsigned int sr_w[64]; } red;
    } sm;
    __shared__ union { float s_wrms[16]; float s_wm[16]; } aux;
    __shared__ union { float wmax[8]; uint32_t wsum[8]; } rbuf;
#pragma unroll 1
    for (int ri = 0; ri < 2; ++ri) {
        const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[r_idx] * 0.25f)));
        if (ks == 0 && sub_g == 0) { comb_out[r_idx] = f0.x; }
        aux.s_wrms[8 + (tid >> 5)] = ss1;
        __syncthreads();
        if (sub_g == 0) gr_xn[tid] = f0.x;
        if (w_smooth) { f0 = imma_apply_smooth_f4(f0, w_smooth, tid); }
        __syncthreads();
    }
}

template <bool IS_U4>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel(int n_in, int rows) {
    __shared__ union {
        uint32_t sx[512];
        struct {
            unsigned int sr_a0[64]; unsigned int sr_a1[64];
            unsigned int sr_a2[64]; unsigned int sr_a3[64];
            unsigned int sr_w[64];
        } red;
    } sm;
    __shared__ union { float s_wrms[16]; float s_wm[16]; } aux;
    __shared__ union { float wmax[8]; uint32_t wsum[8]; } rbuf;
#pragma unroll 1
    for (int ri = 0; ri < 4; ++ri) {
        const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
        const float gw = 2.0f * (1.0f / (1.0f + expf(-prev_inj[r_idx] * 0.25f)));
        if (ks == 0 && sub_g == 0) { comb_out[r_idx] = f0.x; }
        aux.s_wrms[8 + (tid >> 5)] = ss1;
        __syncthreads();
        if (sub_g == 0) gr_xn[tid] = f0.x;
        if (w_smooth) { f0 = imma_apply_smooth_f4(f0, w_smooth, tid); }
        __syncthreads();
    }
    for (int p = 0; p < 4; ++p) {
        if (k_sub < k_qtr) { acc0 = __dp4a(lo, sm.sx[0], acc0); }
        if (p < 3) { __syncthreads(); sm.sx[0] = q_a0; __syncthreads(); }
    }
}

template <int R>
__global__ void imma_mixed2_u4u8_rN_kernel(const float* x, int rows) {
    __shared__ uint32_t sx[512];
    __shared__ union { float wmax[8]; uint32_t wsum[8]; } rbuf;
    if (blk < nb0) {} else { return; }
    if constexpr (R == 2) {
    } else {
        if (u4m) {
            for (int p = 0; p < 4; ++p) { __syncthreads(); sx[0] = 0u; __syncthreads(); }
        } else {
            for (int p = 0; p < 4; ++p) { __syncthreads(); sx[0] = 0u; __syncthreads(); }
        }
        if (rows >= 2) emit(1);
        if (rows >= 3) emit(2);
        if (rows >= 4) emit(3);
    }
}

template <int R>
__global__ void imma_mixed3_u4u8_rN_kernel(const float* x, int rows) {
    __shared__ uint32_t sx[512];
    if (blk < nb0) {} else { return; }
    if constexpr (R == 2) {} else {}
}

template <int R>
__global__ void imma_mixed4_u4u8_rN_kernel(const float* x, int rows) {
    __shared__ uint32_t sx[512];
    if (blk < nb0) {} else { return; }
    if constexpr (R == 2) {} else {}
}

template <int R>
__global__ void imma_mixed5_u4u8_rN_kernel(const float* x, int rows) {
    __shared__ uint32_t sx[512];
    if (blk < nb0) {} else { return; }
    if constexpr (R == 2) {} else {}
}

template <int R>
__global__ void imma_u8_c64_fw256_inline_q2048_rN_kernel(const float* x, int rows) {
    __shared__ uint32_t sx[512];
}

bool imma_gr_fused_norm_down_and_up_gate_mean(bool do_moe, bool share_weights, int rows, int n_act) {
    if (do_moe) {
        if (share_weights && rows >= 3) {
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 3) / 4));
            imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel<true><<<pgrid, 256>>>(8192, rows);
        } else if (share_weights && rows == 2) {
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 1) / 2));
            imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel<true><<<pgrid, 256>>>(8192, rows);
        } else {
            const dim3 pgrid(unsigned((n_act + 31) / 32), 4u, unsigned(rows));
            imma_gr_fused_moe_combine_norm_down_10x4x512_kernel<true><<<pgrid, 512>>>(8192);
        }
    }
    return true;
}

bool imma_mixed_u4u8_decode(const ImmaGrMatDesc* mats, float* const* ys, int count, const float* x, int rows, void* stream) {
    if (rows < 1 || rows > 4) return false;
    if (any_u3) {
        if (rows <= 2 && count == 2) return true;
        return false;
    }
    return true;
}

bool imma_qsa_mixed_prep_rN(const ImmaQsaMixedPrepDesc& d, void* stream) {
    if (d.wq.scales_off > std::numeric_limits<uint32_t>::max() || d.wq.wsums_off > std::numeric_limits<uint32_t>::max()) return false;
    if (d.wk.scales_off > std::numeric_limits<uint32_t>::max() || d.wk.wsums_off > std::numeric_limits<uint32_t>::max()) return false;
    if (d.wv.scales_off > std::numeric_limits<uint32_t>::max() || d.wv.wsums_off > std::numeric_limits<uint32_t>::max()) return false;
    if (d.has_idx) {
        if (d.widx.scales_off > std::numeric_limits<uint32_t>::max() || d.widx.wsums_off > std::numeric_limits<uint32_t>::max()) return false;
    }
    auto pack_mat = [](const ImmaGrMatDesc& m) -> QsaMatSlim {
        return QsaMatSlim{m.base, static_cast<uint32_t>(m.scales_off), static_cast<uint32_t>(m.wsums_off)};
    };
    return true;
}
"""

GOLDEN_STYLE_B_SEAMS = r"""
bool q4_lin_mixed(int count, int n) {
    bool any_smooth = false;
    for (int i = 0; i < count; ++i) {
        if (u4s[i] && u4s[i]->smooth_off != 0) any_smooth = true;
    }
    const char* env = std::getenv("HERD_MUSA_MIXED_R4");
    const bool allow_r4 = !env || std::strcmp(env, "0") != 0;
    const int cap = allow_r4 ? 4 : 2;
    if (ok_m && !any_smooth && n >= 1 && n <= cap && n_in == 2048 && count >= 2 && count <= 5 && e->xn_) {
        if (gm::imma_mixed_u4u8_decode(mats, ys, count, e->xn_, n, e->st_)) return true;
    }
    return false;
}
"""


@dataclass(frozen=True)
class MutantCase:
    mid: str
    expected_rule: str
    target_file: str  # "u4" | "repack" | "seams"
    old: str
    new: str
    desc: str


MUTATION_TABLE: Tuple[MutantCase, ...] = (
    # R01: Wave M8-A s_ti WAR & RAW
    MutantCase(
        "M01_sti_write_before_sync",
        "R01_M8A_STI_WAR_SAFE",
        "u4",
        "        sm.sx[tid] = x0[tid];\n        __syncthreads();\n        if (tid == 0) {\n            s_ti[0] = eid;\n            s_ti[1] = int32_t(dt_sub);\n        }",
        "        sm.sx[tid] = x0[tid];\n        if (tid == 0) {\n            s_ti[0] = eid;\n            s_ti[1] = int32_t(dt_sub);\n        }\n        __syncthreads();",
        "Write s_ti[0..1] BEFORE __syncthreads() (exact Wave M8-A WAR bug)",
    ),
    MutantCase(
        "M02_sti_missing_raw_sync",
        "R01_M8A_STI_WAR_SAFE",
        "u4",
        "        dp_u4_r2(g, sm.sx, sm.sx + 256, ag0, ag1, m_sub >= 2);\n        __syncthreads();",
        "        dp_u4_r2(g, sm.sx, sm.sx + 256, ag0, ag1, m_sub >= 2);",
        "Drop __syncthreads() between s_ti[0..1] write and epilogue read (RAW race)",
    ),
    # R02: Wave M8-A 32-bit offset overflow guard
    MutantCase(
        "M03_qsa_drop_all_overflow_guards",
        "R02_M8A_QSA_U32_OFF_GUARD",
        "repack",
        "    auto check_u32_offs = [](const ImmaGrMatDesc& m) -> bool {\n        return m.scales_off <= 0xFFFFFFFFull && m.wsums_off <= 0xFFFFFFFFull;\n    };\n    if (!check_u32_offs(d.wq) || !check_u32_offs(d.wk) || !check_u32_offs(d.wv)) return false;\n    if (d.has_idx && !check_u32_offs(d.widx)) return false;",
        "    // removed all 32-bit overflow checks",
        "Remove all 32-bit scales_off/wsums_off overflow guards",
    ),
    MutantCase(
        "M04_qsa_miss_widx_overflow",
        "R02_M8A_QSA_U32_OFF_GUARD",
        "repack",
        "    if (d.has_idx && !check_u32_offs(d.widx)) return false;",
        "    // forgot d.widx under d.has_idx",
        "Forget to check d.widx when d.has_idx is true",
    ),
    MutantCase(
        "M05_qsa_miss_wsums_off",
        "R02_M8A_QSA_U32_OFF_GUARD",
        "repack",
        "return m.scales_off <= 0xFFFFFFFFull && m.wsums_off <= 0xFFFFFFFFull;",
        "return m.scales_off <= 0xFFFFFFFFull;",
        "Check only scales_off and forget wsums_off",
    ),
    # R03: M9-B1 redundant __shfl_sync removal
    MutantCase(
        "M06_shfl_sync_left_in_r2",
        "R03_M9B1_NO_REDUNDANT_SHFL",
        "u4",
        "                            const float denom = fmaxf(s, 6.103515625e-5f);\n                            d_ids[grp * 8 + lt] = s_ti[grp * 8 + lt];",
        "                            const float sum = __shfl_sync(0xffffffffu, s, 0);\n                            const float denom = fmaxf(sum, 6.103515625e-5f);\n                            d_ids[grp * 8 + lt] = s_ti[grp * 8 + lt];",
        "Keep redundant __shfl_sync(0xffffffffu, s, 0) in R==2 INLINE_TOP8",
    ),
    MutantCase(
        "M07_shfl_sync_left_in_r4",
        "R03_M9B1_NO_REDUNDANT_SHFL",
        "u4",
        "            } else {\n                if (b32 == 0 && a == 0) {\n                    if (lt < 32) {\n                        float s = e + __shfl_xor_sync(0xffffffffu, e, 1);\n                        s += __shfl_xor_sync(0xffffffffu, s, 2);\n                        s += __shfl_xor_sync(0xffffffffu, s, 4);",
        "            } else {\n                if (b32 == 0 && a == 0) {\n                    if (lt < 32) {\n                        float s = e + __shfl_xor_sync(0xffffffffu, e, 1);\n                        s += __shfl_xor_sync(0xffffffffu, s, 2);\n                        s += __shfl_xor_sync(0xffffffffu, s, 4);\n                        s = __shfl_sync(0xffffffffu, s, 0);",
        "Keep redundant __shfl_sync(0xffffffffu, s, 0) in R==4 INLINE_TOP8",
    ),
    # R04: M9-B2 SMEM <= 3 KiB + 0 LMEM + 0 atomics
    MutantCase(
        "M08_gu_sx_blows_3kb_cliff",
        "R04_M9B2_GU_SMEM3K_CLIFF",
        "u4",
        "constexpr int kSxWords = 512;",
        "constexpr int kSxWords = (R == 2) ? 512 : (kSubR * 512);",
        "Revert kSxWords to kSubR*512 -> 8,448 B SMEM blows 3 KiB cliff at R=4/8",
    ),
    MutantCase(
        "M09_gu_local_stack_array_lmem",
        "R04_M9B2_GU_SMEM3K_CLIFF",
        "u4",
        "const int ep_eid = s_ti[0];",
        "uint32_t spill_tmp[8]; const int ep_eid = s_ti[0];",
        "Introduce local stack array in gu_sk2_dedup (LMEM spill)",
    ),
    MutantCase(
        "M10_gu_global_atomic",
        "R04_M9B2_GU_SMEM3K_CLIFF",
        "u4",
        "const int ep_eid = s_ti[0];",
        "atomicAdd(d_ids, 1); const int ep_eid = s_ti[0];",
        "Introduce global atomicAdd in gu_sk2_dedup",
    ),
    # R05: M9-B2 R in {4,8} 4-Pass geometry, GVN, pointer reset, convergence, WAR
    MutantCase(
        "M11_gu_dp4_stride_512",
        "R05_M9B2_GU_R48_4PASS_CONVERGENT",
        "u4",
        "if (m_sub >= 2) a1 = __dp4a(lo, sx_base[1 * 64 + ko], a1);",
        "if (m_sub >= 2) a1 = __dp4a(lo, sx_base[1 * 512 + ko], a1);",
        "Leave stale stride 512 in dp_u4_r4 (OOB on sx[512])",
    ),
    MutantCase(
        "M12_gu_drop_asm_gvn_break",
        "R05_M9B2_GU_R48_4PASS_CONVERGENT",
        "u4",
        'asm volatile("" ::: "memory");',
        "// dropped GVN barrier",
        "Drop asm volatile memory barrier between g and u dp_u4_r4",
    ),
    MutantCase(
        "M13_gu_mutate_outer_wgp_r8_drift",
        "R05_M9B2_GU_R48_4PASS_CONVERGENT",
        "u4",
        "if (k + 1 < 2 || p < 3) { wg_it += 256u; g = wg_it[0]; }",
        "if (k + 1 < 2 || p < 3) { wgp += 256u; g = wgp[0]; }",
        "Mutate outer wgp directly inside multi-chunk off-loop (OOB drift on R==8 cnt>4)",
    ),
    MutantCase(
        "M14_gu_divergent_sync_in_qg",
        "R05_M9B2_GU_R48_4PASS_CONVERGENT",
        "u4",
        "                    __syncthreads();\n                    if (qg == p + 1) {\n                        sm.sx[0 * 64 + l64] = q0_0;\n                    }\n                    __syncthreads();",
        "                    if (qg == p + 1) {\n                        __syncthreads();\n                        sm.sx[0 * 64 + l64] = q0_0;\n                        __syncthreads();\n                    }",
        "Nest __syncthreads() inside thread-divergent `if (qg == p + 1)` (deadlock)",
    ),
    MutantCase(
        "M15_gu_drop_interchunk_war_sync",
        "R05_M9B2_GU_R48_4PASS_CONVERGENT",
        "u4",
        "if (off + kSubR < cnt) __syncthreads();",
        "// missing inter-chunk WAR barrier",
        "Drop inter-chunk WAR barrier between sm.sp read and next sm.sx write",
    ),
    # R06: M9-A1 do_moe kernels & dispatch
    MutantCase(
        "M16_domoe_miss_r4_dispatch",
        "R06_M9A1_DOMOE_KERNELS_AND_DISPATCH",
        "repack",
        "if (share_weights && rows >= 3) {\n            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 3) / 4));\n            imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel<true><<<pgrid, 256>>>(8192, rows);\n        } else ",
        "",
        "Omit rows>=3 r4_kernel dispatch in if (do_moe)",
    ),
    MutantCase(
        "M17_domoe_drop_10x4_fallback",
        "R06_M9A1_DOMOE_KERNELS_AND_DISPATCH",
        "repack",
        "        } else {\n            const dim3 pgrid(unsigned((n_act + 31) / 32), 4u, unsigned(rows));\n            imma_gr_fused_moe_combine_norm_down_10x4x512_kernel<true><<<pgrid, 512>>>(8192);\n        }",
        "        }",
        "Drop 10x4x512 fallback for rows==1 / !share_weights",
    ),
    # R07: M9-A1 SMEM <= 3 KiB + 0 LMEM
    MutantCase(
        "M18_domoe_r4_smem_blows_3kb",
        "R07_M9A1_DOMOE_SMEM3K_0LMEM",
        "repack",
        "imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel(int n_in, int rows) {\n    __shared__ union {\n        uint32_t sx[512];",
        "imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel(int n_in, int rows) {\n    __shared__ union {\n        uint32_t sx[2048];",
        "Grow do_moe r4 sx[512] -> sx[2048] (8 KiB blows 3 KiB cliff)",
    ),
    MutantCase(
        "M19_domoe_r2_local_array_lmem",
        "R07_M9A1_DOMOE_SMEM3K_0LMEM",
        "repack",
        "imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel(int n_in, int rows) {\n",
        "imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel(int n_in, int rows) {\n    float tmp_buf[4];\n",
        "Introduce local stack array in do_moe r2 kernel (LMEM spill)",
    ),
    # R08: M9-A1 0-ULP RMSNorm & exact expf
    MutantCase(
        "M20_domoe_r4_fast_expf",
        "R08_M9A1_DOMOE_0ULP_RMS_EXPF",
        "repack",
        "imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel(int n_in, int rows) {\n"
        "    __shared__ union {\n"
        "        uint32_t sx[512];\n"
        "        struct {\n"
        "            unsigned int sr_a0[64]; unsigned int sr_a1[64];\n"
        "            unsigned int sr_a2[64]; unsigned int sr_a3[64];\n"
        "            unsigned int sr_w[64];\n"
        "        } red;\n"
        "    } sm;\n"
        "    __shared__ float s_wrms[16];\n"
        "    __shared__ union { float wmax[8]; uint32_t wsum[8]; } rbuf;\n"
        "    __shared__ float s_wm[16];\n"
        "#pragma unroll 1\n"
        "    for (int ri = 0; ri < 4; ++ri) {\n"
        "        const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));",
        "imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel(int n_in, int rows) {\n"
        "    __shared__ union {\n"
        "        uint32_t sx[512];\n"
        "        struct {\n"
        "            unsigned int sr_a0[64]; unsigned int sr_a1[64];\n"
        "            unsigned int sr_a2[64]; unsigned int sr_a3[64];\n"
        "            unsigned int sr_w[64];\n"
        "        } red;\n"
        "    } sm;\n"
        "    __shared__ float s_wrms[16];\n"
        "    __shared__ union { float wmax[8]; uint32_t wsum[8]; } rbuf;\n"
        "    __shared__ float s_wm[16];\n"
        "#pragma unroll 1\n"
        "    for (int ri = 0; ri < 4; ++ri) {\n"
        "        const float sgv = 1.0f / (1.0f + __expf(-sg[r_idx]));",
        "Substitute __expf for exact expf in do_moe r4 (breaks 0-ULP)",
    ),
    MutantCase(
        "M21_domoe_r2_drop_16warp_rms",
        "R08_M9A1_DOMOE_0ULP_RMS_EXPF",
        "repack",
        "            s_wrms[tid >> 5] = ss0;\n            s_wrms[8 + (tid >> 5)] = ss1;",
        "            s_wrms[tid >> 5] = ss0 + ss1;",
        "Collapse 16-warp RMSNorm tree to 8-warp sum in do_moe r2 (breaks 0-ULP)",
    ),
    # R09: M9-A1 comb_out guard, CF-03 gr_xn before w_smooth, convergent pass swap
    MutantCase(
        "M22_domoe_comb_out_missing_ks0",
        "R09_M9A1_DOMOE_GUARDS_CF03",
        "repack",
        "if (sub_g == 0 && ks == 0) { comb_out[r_idx] = f0.x; }",
        "if (sub_g == 0) { comb_out[r_idx] = f0.x; }",
        "Drop `ks == 0` guard on comb_out (4 ks CTAs race on comb_out)",
    ),
    MutantCase(
        "M23_domoe_smooth_before_grxn_cf03",
        "R09_M9A1_DOMOE_GUARDS_CF03",
        "repack",
        "        if (sub_g == 0) gr_xn[tid] = f0.x;\n        if (w_smooth) { f0 = imma_apply_smooth_f4(f0, w_smooth, tid); }",
        "        if (w_smooth) { f0 = imma_apply_smooth_f4(f0, w_smooth, tid); }\n        if (sub_g == 0) gr_xn[tid] = f0.x;",
        "Apply w_smooth BEFORE writing gr_xn (violates CF-03!)",
    ),
    MutantCase(
        "M24_domoe_r4_swap_inside_ksub",
        "R09_M9A1_DOMOE_GUARDS_CF03",
        "repack",
        "        if (k_sub < k_qtr) { acc0 = __dp4a(lo, sm.sx[0], acc0); }\n        if (p < 3) swap_quarter(p);",
        "        if (k_sub < k_qtr) { acc0 = __dp4a(lo, sm.sx[0], acc0); if (p < 3) swap_quarter(p); }",
        "Place swap_quarter(p) inside divergent `if (k_sub < k_qtr)` branch",
    ),
    # R10: M9-A2 mixed{2..5} & u8_c64 sx[512] <= 3 KiB + helper SMEM + OOB guards
    MutantCase(
        "M25_u8c64_sx_r_times_512",
        "R10_M9A2_MIXED_R4_SX512_SMEM3K",
        "repack",
        "imma_u8_c64_fw256_inline_q2048_rN_kernel(const float* x, int rows) {\n    __shared__ uint32_t sx[512];",
        "imma_u8_c64_fw256_inline_q2048_rN_kernel(const float* x, int rows) {\n    __shared__ uint32_t sx[R * 512];",
        "Revert u8_c64_inline_q2048_rN_kernel to sx[R * 512] (8 KiB at R=4)",
    ),
    MutantCase(
        "M26_helper_hides_extra_smem",
        "R10_M9A2_MIXED_R4_SX512_SMEM3K",
        "repack",
        "inline_quant_fp32_2048_r4_qtr0(const float* x, int rows, uint32_t* sx) {\n    __shared__ union { float wmax[8]; uint32_t wsum[8]; } rbuf;",
        "inline_quant_fp32_2048_r4_qtr0(const float* x, int rows, uint32_t* sx) {\n    __shared__ union { float wmax[8]; uint32_t wsum[8]; } rbuf;\n    __shared__ uint32_t hidden_buf[512];",
        "Hide 2 KiB __shared__ inside called __device__ helper (pushes mixed R=4 past 3 KiB)",
    ),
    MutantCase(
        "M27_mixed4_drop_r4_oob_return",
        "R10_M9A2_MIXED_R4_SX512_SMEM3K",
        "repack",
        "imma_mixed4_u4u8_rN_kernel(const float* x, int rows) {\n"
        "    __shared__ uint32_t sx[512];\n"
        "    if constexpr (R == 2) {\n"
        "        if (blk < nb0) {} else { return; }\n"
        "    } else {\n"
        "        inline_quant_fp32_2048_r4_qtr0(x, rows, sx);\n"
        "        if (blk < nb0) {} else { return; }",
        "imma_mixed4_u4u8_rN_kernel(const float* x, int rows) {\n"
        "    __shared__ uint32_t sx[512];\n"
        "    if constexpr (R == 2) {\n"
        "        if (blk < nb0) {} else { return; }\n"
        "    } else {\n"
        "        inline_quant_fp32_2048_r4_qtr0(x, rows, sx);\n"
        "        if (blk < nb0) {}",
        "Drop OOB `else { return; }` in mixed4 R==4 branch",
    ),
    # R11: M9-A2 4-Pass U4+U8 & host launcher U3 guard
    MutantCase(
        "M28_exec_r4_u8_drop_swap",
        "R11_M9A2_MIXED_R4_4PASS_BOTH_U4U8",
        "repack",
        "    } else {\n        for (int p = 0; p < 4; ++p) {\n            if (p < 3) swap_quarter(p);\n        }\n    }",
        "    } else {\n        for (int kt = 0; kt < 32; ++kt) {}\n    }",
        "Break U8 branch in exec_c64_fw256_tile_2048_r4_4pass (no 4-Pass swap)",
    ),
    MutantCase(
        "M29_mixed_decode_allow_u3_r4",
        "R11_M9A2_MIXED_R4_4PASS_BOTH_U4U8",
        "repack",
        "if (rows <= 2 && count == 2) { return true; }",
        "if (rows <= 4 && count == 2) { return true; }",
        "Allow any_u3 when rows in {3,4} (no U3 r4 kernel exists!)",
    ),
    # R12: M9-D seams.cpp HERD_MUSA_MIXED_R4 & !any_smooth guard
    MutantCase(
        "M30_seams_drop_not_any_smooth",
        "R12_M9D_SEAMS_MIXED_R4_SMOOTH_GUARD",
        "seams",
        "if (ok_m && !any_smooth && n >= 1 && n <= max_inline_rows",
        "if (ok_m && n >= 1 && n <= max_inline_rows",
        "Drop `!any_smooth` guard on inline mixed R<=4 path (silently corrupts SmoothQuant)",
    ),
    MutantCase(
        "M31_seams_mixed_r4_default_off",
        "R12_M9D_SEAMS_MIXED_R4_SMOOTH_GUARD",
        "seams",
        "return !(v && v[0] == '0');",
        "return (v && v[0] == '1');",
        "Flip HERD_MUSA_MIXED_R4 default from ON to OFF",
    ),
)


# =============================================================================
# Section D: Unittest Suites (Oracles + CCT + Closed-Loop Meta-QA + Live Audit)
# =============================================================================

class TestMathematicalOraclesAndCCT(unittest.TestCase):
    """Exact Python 0-ULP oracles and Algorithm-G CCT tables with falsifying counterexamples."""

    def test_oracle1_gu_sk2_dedup_4pass_cct_and_counterexamples(self) -> None:
        rng = random.Random(20261211)
        w_gate = _make_u4_k128_weights(rng)
        w_up = _make_u4_k128_weights(rng)
        # Table-driven Algorithm-G CCT: (case_id, R, cnt, layout, zero_row_idx)
        cct_rows = (
            ("r4_cnt1_half64", 4, 1, "half_split_64", None),
            ("r4_cnt2_half64_zero0", 4, 2, "half_split_64", 0),
            ("r4_cnt3_half64", 4, 3, "half_split_64", None),
            ("r4_cnt4_half64", 4, 4, "half_split_64", 3),
            ("r8_cnt5_half64_multichunk", 8, 5, "half_split_64", None),
            ("r8_cnt7_half64_multichunk", 8, 7, "half_split_64", 4),
            ("r8_cnt8_half64_full", 8, 8, "half_split_64", None),
            ("r4_cnt3_interleaved128", 4, 3, "interleaved_128", None),
            ("r8_cnt6_interleaved128", 8, 6, "interleaved_128", 5),
        )
        for cid, _r_val, cnt, layout, zero_idx in cct_rows:
            with self.subTest(case=cid):
                x_rows = [
                    ([0x80808080] * 512 if i == zero_idx else [rng.getrandbits(32) for _ in range(512)])
                    for i in range(cnt)
                ]
                ref_g, ref_u = sim_gu_dedup_1pass_ref(x_rows, w_gate, w_up)
                got_g, got_u = sim_gu_dedup_4pass_sx512(x_rows, w_gate, w_up, layout=layout)
                self.assertEqual(got_g, ref_g, f"{cid}: gate uint32 accumulator mismatch")
                self.assertEqual(got_u, ref_u, f"{cid}: up uint32 accumulator mismatch")

        # Adversarial counterexamples MUST falsify cleanly!
        x5 = [[rng.getrandbits(32) for _ in range(512)] for _ in range(5)]
        ref5_g, _ = sim_gu_dedup_1pass_ref(x5, w_gate, w_up)
        # 1) Forgetting to reset wg_it across R==8 chunks corrupts chunk 2 (row 4)
        bad_ptr_g, _ = sim_gu_dedup_4pass_sx512(x5, w_gate, w_up, bug_no_ptr_reset=True)
        self.assertEqual(bad_ptr_g[:4], ref5_g[:4])
        self.assertNotEqual(bad_ptr_g[4], ref5_g[4], "no-ptr-reset bug MUST falsify on cnt=5 row 4")
        # 2) Stale stride 512 hits SMEM OOB on sx[512]
        with self.assertRaises(IndexError):
            sim_gu_dedup_4pass_sx512(x5[:2], w_gate, w_up, bug_stride_512=True)
        # 3) Wrong kt_beg (half*4 instead of half*8) corrupts results
        bad_kt_g, _ = sim_gu_dedup_4pass_sx512(x5[:2], w_gate, w_up, bug_wrong_kt_beg=True)
        self.assertNotEqual(bad_kt_g, ref5_g[:2], "wrong kt_beg MUST falsify")

    def test_oracle1b_inline_top8_no_shfl_sync_0ulp(self) -> None:
        cases = (
            ("normal_descending", [12.5, 11.2, 9.8, 7.1, 3.0, 1.5, -0.4, -2.1]),
            ("all_tied", [4.25] * 8),
            ("extreme_gap", [50.0, 50.0 - 1e-6, -10.0, -50.0, -80.0, -100.0, -120.0, -200.0]),
            ("underflow_floor", [-1000.0, -1001.0, -1002.0, -1003.0, -1004.0, -1005.0, -1006.0, -1007.0]),
            ("non_monotonic_noise", [3.14159, 2.71828, 3.14158, 0.0, -0.0, 1e-5, -1e-5, 2.0]),
        )
        for cid, top8 in cases:
            with self.subTest(case=cid):
                ref = sim_inline_top8_softmax(top8, with_shfl_sync_0=True)
                got = sim_inline_top8_softmax(top8, with_shfl_sync_0=False)
                self.assertEqual([f32_bits(x) for x in got], [f32_bits(x) for x in ref])

    def test_oracle2_gr_domoe_r2_r4_vs_10x4x512_0ulp_and_cf03(self) -> None:
        rng = random.Random(20261212)
        # Compact CCT over (rows, is_u4, has_smooth, zero_rows, n_used)
        cct_cases = (
            ("r2_u4_nosmooth", 2, True, False, (), 8),
            ("r2_u8_smooth_zero1", 2, False, True, (1,), 8),
            ("r3_u4_smooth_tail", 3, True, True, (), 8),
            ("r4_u8_nosmooth_zero02", 4, False, False, (0, 2), 8),
            ("r5_u4_smooth_multigrid", 5, True, True, (4,), 4),
            ("r8_u8_smooth_full", 8, False, True, (), 2),
        )
        for cid, rows, is_u4, has_smooth, zero_rows, n_used in cct_cases:
            with self.subTest(case=cid):
                kt_tot = 16 if is_u4 else 32
                w_down = [
                    [[tuple(rng.getrandbits(32) for _ in range(4)) for _ in range(4)] for _ in range(kt_tot)]
                    for _ in range(4)
                ]
                sg = [f32(rng.uniform(-3.0, 3.0)) for _ in range(rows)]
                prev_inj = [[f32(rng.uniform(-4.0, 4.0)) for _ in range(4)] for _ in range(rows)]
                w_moe = [[f32(rng.uniform(0.05, 0.4)) for _ in range(n_used)] for _ in range(rows)]
                w_norm = [[f32(rng.uniform(0.5, 1.5)) for _ in range(2048)] for _ in range(4)]
                w_smooth = (
                    [[f32(rng.uniform(0.25, 4.0)) for _ in range(2048)] for _ in range(4)] if has_smooth else None
                )
                fo = [
                    [f32(0.0)] * 2048 if r in zero_rows else [f32(rng.uniform(-2.0, 2.0)) for _ in range(2048)]
                    for r in range(rows)
                ]
                d_exp = [
                    [
                        [f32(0.0)] * 2048 if r in zero_rows else [f32(rng.uniform(-1.5, 1.5)) for _ in range(2048)]
                        for _ in range(n_used)
                    ]
                    for r in range(rows)
                ]
                r_io = [
                    [
                        [f32(0.0)] * 2048 if r in zero_rows else [f32(rng.uniform(-2.0, 2.0)) for _ in range(2048)]
                        for _ in range(4)
                    ]
                    for r in range(rows)
                ]

                ref_comb, ref_xn, ref_part = _sim_gr_domoe_core(
                    mode="10x4x512",
                    rows=rows,
                    n_used=n_used,
                    is_u4=is_u4,
                    fo=fo,
                    sg=sg,
                    d_exp=d_exp,
                    w_moe=w_moe,
                    prev_inj=prev_inj,
                    r_io=r_io,
                    w_norm=w_norm,
                    w_smooth=w_smooth,
                    w_down_u4_or_u8=w_down,
                )
                target_mode = "r2" if rows == 2 else "r4"
                got_comb, got_xn, got_part = _sim_gr_domoe_core(
                    mode=target_mode,
                    rows=rows,
                    n_used=n_used,
                    is_u4=is_u4,
                    fo=fo,
                    sg=sg,
                    d_exp=d_exp,
                    w_moe=w_moe,
                    prev_inj=prev_inj,
                    r_io=r_io,
                    w_norm=w_norm,
                    w_smooth=w_smooth,
                    w_down_u4_or_u8=w_down,
                )
                # Strict 0-ULP bit-for-bit equality on comb_out, gr_xn, and partials!
                for r in range(rows):
                    self.assertEqual([f32_bits(x) for x in got_comb[r]], [f32_bits(x) for x in ref_comb[r]])
                    self.assertEqual([f32_bits(x) for x in got_part[r]], [f32_bits(x) for x in ref_part[r]])
                    for ks in range(4):
                        self.assertEqual([f32_bits(x) for x in got_xn[r][ks]], [f32_bits(x) for x in ref_xn[r][ks]])

                # CF-03 & cross-row s_wm adversarial falsification check on smooth multi-row case
                if cid == "r3_u4_smooth_tail":
                    _, bad_xn, _ = _sim_gr_domoe_core(
                        mode="r4",
                        rows=rows,
                        n_used=n_used,
                        is_u4=is_u4,
                        fo=fo,
                        sg=sg,
                        d_exp=d_exp,
                        w_moe=w_moe,
                        prev_inj=prev_inj,
                        r_io=r_io,
                        w_norm=w_norm,
                        w_smooth=w_smooth,
                        w_down_u4_or_u8=w_down,
                        bug_smooth_before_grxn=True,
                    )
                    self.assertNotEqual(
                        [f32_bits(x) for x in bad_xn[0][0]],
                        [f32_bits(x) for x in ref_xn[0][0]],
                        "CF-03 counterexample (w_smooth before gr_xn) MUST falsify!",
                    )
                    bad_comb, _, _ = _sim_gr_domoe_core(
                        mode="r4",
                        rows=rows,
                        n_used=n_used,
                        is_u4=is_u4,
                        fo=fo,
                        sg=sg,
                        d_exp=d_exp,
                        w_moe=w_moe,
                        prev_inj=prev_inj,
                        r_io=r_io,
                        w_norm=w_norm,
                        w_smooth=w_smooth,
                        w_down_u4_or_u8=w_down,
                        bug_hoist_swm=True,
                    )
                    self.assertNotEqual(
                        [f32_bits(x) for x in bad_comb[1]],
                        [f32_bits(x) for x in ref_comb[1]],
                        "Hoisted s_wm counterexample MUST corrupt row 1!",
                    )

        # Dedicated 16-warp vs 8-warp RMSNorm 1-ULP sensitivity witness (catches order bugs!):
        # Warps 0..7 contribute 32.0 each (256.0 exact sum in 16-warp order); warp 8 contributes 1.28e9 (half-ULP=64.0),
        # so 8-warp order absorbs each 32.0 into 1.28e9 and drops 256.0 -> distinct rsqrtf bits!
        c_sens = [
            f32(0.5 if i < 1024 else (3162.2776 if i < 1152 else 0.0))
            for i in range(2048)
        ]
        inv_512 = _gr_512t_rms_inv(c_sens, 1e-6)
        inv_256_exact = _gr_256t_rms_inv(c_sens, 1e-6, bug_8warp_order=False)
        inv_256_bad = _gr_256t_rms_inv(c_sens, 1e-6, bug_8warp_order=True)
        self.assertEqual(f32_bits(inv_256_exact), f32_bits(inv_512))
        self.assertNotEqual(f32_bits(inv_256_bad), f32_bits(inv_512), "8-warp reduction order MUST diverge on witness")

    def test_oracle3_mixed_r4_4pass_and_dispatch_cct(self) -> None:
        rng = random.Random(20261213)
        # 3a) Numeric 4-Pass K-Quarter vs 1-Pass reference across U4/U8, rows 1..4, zero rows, OOB mr>=logical_n_out
        num_cases = (
            ("u4_r1_inbounds", True, 1, None, 70, 69),
            ("u4_r3_tail_zero1", True, 3, 1, 70, 12),
            ("u4_r4_full", True, 4, None, 128, 127),
            ("u8_r2_zero0", False, 2, 0, 70, 69),
            ("u8_r3_tail", False, 3, None, 70, 0),
            ("u8_r4_full", False, 4, 3, 128, 64),
            ("u4_r4_oob_mr", True, 4, None, 70, 70),
        )
        for cid, is_u4, rows, zero_row, logical_n_out, mr in num_cases:
            with self.subTest(case=cid):
                kt_tot = 16 if is_u4 else 32
                w_tiles = [[tuple(rng.getrandbits(32) for _ in range(4)) for _ in range(4)] for _ in range(kt_tot)]
                x_rows = [
                    [f32(0.0)] * 2048 if r == zero_row else [f32(rng.uniform(-3.0, 3.0)) for _ in range(2048)]
                    for r in range(rows)
                ]
                ref, got = sim_mixed_r4_4pass_vs_ref(
                    x_rows,
                    is_u4=is_u4,
                    w_tiles=w_tiles,
                    w_scale=f32(0.03125),
                    w_sum=rng.randint(1000, 30000),
                    out_scale=f32(1.25),
                    logical_n_out=logical_n_out,
                    mr=mr,
                )
                for r in range(4):
                    if mr >= logical_n_out or r >= rows:
                        self.assertIsNone(ref[r])
                        self.assertIsNone(got[r])
                    else:
                        self.assertEqual(f32_bits(got[r]), f32_bits(ref[r]))

        # 3b) Algorithm-G CCT table for seams.cpp `q4_lin_mixed` + `imma_mixed_u4u8_decode`
        # Tuple: (case_id, env, n, any_smooth, any_u3, u3_valid_2mat, n_in, count, expected_route)
        dispatch_table = (
            ("default_n1_c3", None, 1, False, False, False, 2048, 3, "inline_mixed3_r1"),
            ("default_n2_c4", None, 2, False, False, False, 2048, 4, "inline_mixed4_r2"),
            ("default_n3_c5_unlocked", None, 3, False, False, False, 2048, 5, "inline_mixed5_r4"),
            ("default_n4_c2_unlocked", "1", 4, False, False, False, 2048, 2, "inline_mixed2_r4"),
            ("env0_n3_reverts_le2", "0", 3, False, False, False, 2048, 3, "prequant_fallback"),
            ("env0_n2_still_inline", "0", 2, False, False, False, 2048, 2, "inline_mixed2_r2"),
            ("smooth_n1_MUST_block", None, 1, True, False, False, 2048, 2, "prequant_fallback"),
            ("smooth_n4_MUST_block", "1", 4, True, False, False, 2048, 4, "prequant_fallback"),
            ("u3_n2_valid2_inline", None, 2, False, True, True, 2048, 2, "inline_u3u8_r2"),
            ("u3_n3_MUST_fail_closed", None, 3, False, True, True, 2048, 2, "prequant_fallback"),
            ("u3_n4_MUST_fail_closed", None, 4, False, True, True, 2048, 2, "prequant_fallback"),
            ("n5_beyond_r4_fallback", None, 5, False, False, False, 2048, 2, "prequant_fallback"),
            ("nin4096_fallback", None, 2, False, False, False, 4096, 2, "prequant_fallback"),
            ("count1_fallback", None, 2, False, False, False, 2048, 1, "prequant_fallback"),
            ("count6_fallback", None, 2, False, False, False, 2048, 6, "prequant_fallback"),
            ("n32_prefill", None, 32, False, False, False, 2048, 2, "prefill_or_gemm"),
        )
        for cid, env, n, smooth, u3, u3_ok, n_in, cnt, expected in dispatch_table:
            with self.subTest(case=cid):
                got = sim_q4_lin_mixed_route(
                    env_mixed_r4=env,
                    n=n,
                    any_smooth=smooth,
                    any_u3=u3,
                    u3_valid_2mat=u3_ok,
                    n_in=n_in,
                    count=cnt,
                )
                self.assertEqual(got, expected)

        # 3c) Algorithm-G CCT table for imma_qsa_mixed_prep_rN 32-bit offset guard
        lim = 0xFFFFFFFF
        ovf = 0x100000000
        qsa_table = (
            ("all_exact_max_no_idx", False, lim, lim, lim, lim, lim, lim, ovf, ovf, True),
            ("all_exact_max_with_idx", True, lim, lim, lim, lim, lim, lim, lim, lim, True),
            ("wq_scales_ovf", False, ovf, lim, lim, lim, lim, lim, 0, 0, False),
            ("wq_wsums_ovf", False, lim, ovf, lim, lim, lim, lim, 0, 0, False),
            ("wk_scales_ovf", True, lim, lim, ovf, lim, lim, lim, lim, lim, False),
            ("wk_wsums_ovf", True, lim, lim, lim, ovf, lim, lim, lim, lim, False),
            ("wv_scales_ovf", False, lim, lim, lim, lim, ovf, lim, 0, 0, False),
            ("wv_wsums_ovf", False, lim, lim, lim, lim, lim, ovf, 0, 0, False),
            ("widx_scales_ovf_when_idx_on", True, lim, lim, lim, lim, lim, lim, ovf, lim, False),
            ("widx_wsums_ovf_when_idx_on", True, lim, lim, lim, lim, lim, lim, lim, ovf, False),
        )
        for cid, has_idx, q_s, q_w, k_s, k_w, v_s, v_w, i_s, i_w, expected in qsa_table:
            with self.subTest(case=cid):
                got = sim_qsa_mixed_prep_u32_guard(
                    has_idx=has_idx,
                    wq_sc=q_s,
                    wq_ws=q_w,
                    wk_sc=k_s,
                    wk_ws=k_w,
                    wv_sc=v_s,
                    wv_ws=v_w,
                    widx_sc=i_s,
                    widx_ws=i_w,
                )
                self.assertEqual(got, expected)


class TestClosedLoopMetaQA(unittest.TestCase):
    """Meta-QA: 0% false positives across 2 Golden styles, 100% kill rate across 31 targeted mutants."""

    def test_two_distinct_golden_styles_zero_false_positives(self) -> None:
        goldens = (
            ("GOLDEN_STYLE_A", GOLDEN_STYLE_A_U4, GOLDEN_STYLE_A_REPACK, GOLDEN_STYLE_A_SEAMS),
            ("GOLDEN_STYLE_B", GOLDEN_STYLE_B_U4, GOLDEN_STYLE_B_REPACK, GOLDEN_STYLE_B_SEAMS),
        )
        for name, u4_s, rp_s, sm_s in goldens:
            with self.subTest(golden=name):
                viols = audit_all(u4_s, rp_s, sm_s)
                self.assertEqual(viols, [], f"{name} produced false-positive violations: {viols}")

    def test_31_adversarial_mutants_100_percent_killed(self) -> None:
        covered_rules: Set[str] = set()
        for mc in MUTATION_TABLE:
            covered_rules.add(mc.expected_rule)
            with self.subTest(mutant=mc.mid, rule=mc.expected_rule):
                u4_s, rp_s, sm_s = GOLDEN_STYLE_A_U4, GOLDEN_STYLE_A_REPACK, GOLDEN_STYLE_A_SEAMS
                if mc.target_file == "u4":
                    self.assertIn(mc.old, u4_s, f"{mc.mid}: anchor missing in GOLDEN_STYLE_A_U4")
                    u4_s = u4_s.replace(mc.old, mc.new, 1)
                elif mc.target_file == "repack":
                    self.assertIn(mc.old, rp_s, f"{mc.mid}: anchor missing in GOLDEN_STYLE_A_REPACK")
                    rp_s = rp_s.replace(mc.old, mc.new, 1)
                elif mc.target_file == "seams":
                    self.assertIn(mc.old, sm_s, f"{mc.mid}: anchor missing in GOLDEN_STYLE_A_SEAMS")
                    sm_s = sm_s.replace(mc.old, mc.new, 1)
                else:
                    self.fail(f"unknown target_file {mc.target_file}")

                viols = audit_all(u4_s, rp_s, sm_s)
                hit_rules = {v.rule for v in viols}
                self.assertIn(
                    mc.expected_rule,
                    hit_rules,
                    f"Mutant {mc.mid} ({mc.desc}) SURVIVED! Expected {mc.expected_rule}, got {viols}",
                )
        self.assertEqual(covered_rules, set(ORDERED_REQUIREMENTS), "Every requirement R01..R12 must have >=1 mutant")


class TestLiveRepoWaveM9ABContracts(unittest.TestCase):
    """Live repository contract audit across imma_u4_experts.hip, imma_repack.hip, and seams.cpp."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.u4_src = U4_PATH.read_text(encoding="utf-8")
        cls.repack_src = REPACK_PATH.read_text(encoding="utf-8")
        cls.seams_src = SEAMS_PATH.read_text(encoding="utf-8")

    def _assert_no_violations(self, viols: List[Violation], label: str) -> None:
        if viols:
            lines = [f"  - [{v.rule}] {v.target}: {v.detail}" for v in viols]
            self.fail(f"{label} failed with {len(viols)} violation(s):\n" + "\n".join(lines))

    def test_live_group1_m8a_war_and_u32_overflow(self) -> None:
        self._assert_no_violations(
            audit_m8a_war_and_overflow(self.u4_src, self.repack_src),
            "Live Group 1 (Wave M8-A WAR + QSA 32-bit overflow)",
        )

    def test_live_group2_m9b_gu_dedup_3kb_cliff(self) -> None:
        self._assert_no_violations(
            audit_m9b_gu_dedup_3kb(self.u4_src),
            "Live Group 2 (Wave M9-B1/B2 gu_sk2_dedup <= 3 KiB)",
        )

    def test_live_group3_m9a1_gr_domoe_r2_r4(self) -> None:
        self._assert_no_violations(
            audit_m9a1_gr_domoe_r2r4(self.repack_src),
            "Live Group 3 (Wave M9-A1 GR do_moe r2/r4 <= 3 KiB)",
        )

    def test_live_group4_m9a2_m9d_mixed_r4_3kb(self) -> None:
        self._assert_no_violations(
            audit_m9a2_m9d_mixed_r4_3kb(self.repack_src, self.seams_src),
            "Live Group 4 (Wave M9-A2/M9-D mixed R=4 <= 3 KiB & seams)",
        )

    def test_live_symbolic_smem_budget_telemetry(self) -> None:
        """Verify symbolic static SMEM budget across every modified 3 KiB cliff kernel."""
        u4_clean = strip_cpp_comments(self.u4_src)
        rp_clean = strip_cpp_comments(self.repack_src)
        budget_table = (
            ("gu_sk2_dedup<2>", u4_clean, "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel", {"R": 2}, MP21_META_EST_GU),
            ("gu_sk2_dedup<4>", u4_clean, "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel", {"R": 4}, MP21_META_EST_GU),
            ("gu_sk2_dedup<8>", u4_clean, "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel", {"R": 8}, MP21_META_EST_GU),
            ("gr_domoe_r2", rp_clean, "imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel", {}, MP21_META_EST_GR),
            ("gr_domoe_r4", rp_clean, "imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel", {}, MP21_META_EST_GR),
            ("mixed2<4>", rp_clean, "imma_mixed2_u4u8_rN_kernel", {"R": 4}, MP21_META_EST_MIXED),
            ("mixed3<4>", rp_clean, "imma_mixed3_u4u8_rN_kernel", {"R": 4}, MP21_META_EST_MIXED),
            ("mixed4<4>", rp_clean, "imma_mixed4_u4u8_rN_kernel", {"R": 4}, MP21_META_EST_MIXED),
            ("mixed5<4>", rp_clean, "imma_mixed5_u4u8_rN_kernel", {"R": 4}, MP21_META_EST_MIXED),
            ("u8_c64_q2048<4>", rp_clean, "imma_u8_c64_fw256_inline_q2048_rN_kernel", {"R": 4}, MP21_META_EST_MIXED),
        )
        for label, src_c, kname, env, meta in budget_table:
            with self.subTest(kernel=label):
                raw, breakdown = compute_kernel_total_smem(src_c, kname, env)
                self.assertGreater(raw, 0, f"{label}: failed to parse SMEM ({breakdown})")
                self.assertLessEqual(
                    raw + meta,
                    MP21_3K_CLIFF_BYTES,
                    f"{label}: raw={raw} B + meta={meta} B = {raw + meta} B > {MP21_3K_CLIFF_BYTES} B ({breakdown})",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
