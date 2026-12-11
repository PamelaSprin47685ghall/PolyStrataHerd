#!/usr/bin/env python3
"""Wave M10-T2: Adversarial TDD & Verification Suite for 256T 2-Token Shared-KV QSA Scan.

Target: `ov_saw_skinny_window2_hot`, `ov_musa_qsa_shared_kv2_mode`,
        `ov_try_launch_saw4_window2_hot`, and `ov_launch_saw4_hot_tail_musa`
        in `features/turboquant-kv/src/attention_overhaul.hip`.

Ordered Requirements List (error-prone hardware/correctness contracts first):
  R1_GUARD            - `__MUSA_BUILD__` isolation, `__launch_bounds__(256, 2)`, signature
  R1_SMEM             - Exact static `__shared__` byte proof <= 2,540 B (<= 3 KiB 4-Cluster cliff)
                        with cold/hot union aliasing + static_assert guard
  R1_HW_REDLINES      - 0 global atomics, 0 SLC barriers, 0 `__shfl_down`, 0 LMEM local-array spill
  R1_LTID             - `ltid = tid & 127` / `tloc = tid >> 7` discipline on Cold V-accum,
                        Hot V-accum, record writeback, empty-split header, and per-token SMEM
  R2_BARRIER_CONV     - 100% convergent `__syncthreads()` (mini divergence dataflow analysis),
                        no early return on `my_empty` before barriers, WAR tail barriers
  R2_UNION_INDEP      - Independent per-token causal/cold_end/hot_lo computation + union ranges
  R2_SIM_EXACT        - Instruction-accurate 256T FP32 + 256/256 barrier-convergence simulator vs
                        128T `ov_saw_regq_hottail_scan` & `ov_saw_skinny_merge_window` oracles
                        at strict 0-ULP bit-identity across Algorithm G CCT coordinates +
                        constructive failure witnesses for injected kernel bugs
  R3_ENV              - `HERD_MUSA_QSA_SHARED_KV2` parser contract (unset/""/"1"->1, "0"->0,
                        "2"->2, invalid strings->1)
  R3_GATE             - `ov_try_launch_saw4_window2_hot` CCT admission matrix + CF-04 >= 32 CTAs
                        gate + `dim3(kv_heads, skinny_splits, pairs), 256` launch geometry
  R3_DISPATCH_COMPAT  - `ov_launch_saw4_hot_tail_musa` kSplit-only placement, fallback to
                        `ov_saw_skinny_window_hot<QsaFuseMode::kSplit, ...>`, merge compatibility
  R4_META_QA          - Closed-loop auditor self-test: 2 heterogeneous Golden styles (0 FP) +
                        25 targeted single-fault mutants (100% kill rate by exact rule ID)
"""

from __future__ import annotations

import math
import os
import random
import re
import struct
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
OVERHAUL_HIP = REPO_ROOT / "features/turboquant-kv/src/attention_overhaul.hip"

# Constants mirrored verbatim from attention_overhaul.hip
K_RECORD = 258
K_TILE = 16
K_SUBTILE = 8
K_HOTTILE = 4
K_UNIT = struct.unpack("<f", struct.pack("<f", 0.08838834764831845))[0]
OV_SIGN1 = (0xE46A0359, 0x42F85949, 0xA4C63BBB, 0x49F250A9)
OV_SIGN2 = (0x16ACEE90, 0x3F628FDC, 0xB7A5357A, 0xBEA56562)

_PACK_F32 = struct.Struct("<f").pack
_UNPACK_F32 = struct.Struct("<f").unpack
_UNPACK_U32 = struct.Struct("<I").unpack
_PACK_F16 = struct.Struct("<e").pack
_UNPACK_F16 = struct.Struct("<e").unpack
_PACK_U16 = struct.Struct("<H").pack
_UNPACK_U16 = struct.Struct("<H").unpack


# =============================================================================
# Part 1: C++/HIP Structural, SMEM, Divergence & Semantic Contract Auditor
# =============================================================================


def strip_comments(src: str) -> str:
    """Strip // and /* */ comments while preserving newlines and string literals."""
    out: List[str] = []
    i = 0
    n = len(src)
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
            i = min(n, i + 2)
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def compute_musa_guard_lines(src_nc: str) -> List[bool]:
    """Return per-1-based-line boolean: True iff line is inside an active __MUSA_BUILD__ branch."""
    lines = src_nc.splitlines()
    # Each stack item: (is_musa_positive_branch, is_musa_condition_family)
    stack: List[Tuple[bool, bool]] = []
    guarded: List[bool] = [False] * (len(lines) + 1)

    def _is_positive_musa(cond: str) -> bool:
        c = re.sub(r"\s+", " ", cond).strip()
        if re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", c):
            return False
        if re.search(r"\bdefined\s*\(\s*__MUSA_BUILD__\s*\)", c) or re.search(
            r"\b__MUSA_BUILD__\b", c
        ):
            # Reject top-level `||` where non-MUSA branch could also enter
            if "||" in c:
                return False
            return True
        return False

    for idx, line in enumerate(lines, start=1):
        s = line.strip()
        if s.startswith("#"):
            m_ifdef = re.match(r"^#\s*ifdef\s+(\w+)", s)
            m_ifndef = re.match(r"^#\s*ifndef\s+(\w+)", s)
            m_if = re.match(r"^#\s*if\b(.*)$", s)
            m_elif = re.match(r"^#\s*elif\b(.*)$", s)
            m_else = re.match(r"^#\s*else\b", s)
            m_endif = re.match(r"^#\s*endif\b", s)
            if m_ifdef:
                is_m = m_ifdef.group(1) == "__MUSA_BUILD__"
                stack.append((is_m, is_m))
            elif m_ifndef:
                is_m = m_ifndef.group(1) == "__MUSA_BUILD__"
                stack.append((False, is_m))
            elif m_if:
                is_m = _is_positive_musa(m_if.group(1))
                is_fam = "__MUSA_BUILD__" in m_if.group(1)
                stack.append((is_m, is_fam))
            elif m_elif and stack:
                is_m = _is_positive_musa(m_elif.group(1))
                is_fam = stack[-1][1] or ("__MUSA_BUILD__" in m_elif.group(1))
                stack[-1] = (is_m, is_fam)
            elif m_else and stack:
                prev_pos, prev_fam = stack[-1]
                stack[-1] = ((not prev_pos) if prev_fam else False, prev_fam)
            elif m_endif and stack:
                stack.pop()
        guarded[idx] = any(pos for pos, _ in stack)
    return guarded


@dataclass
class FuncSpan:
    name: str
    header: str
    params: str
    body: str
    start_line: int
    end_line: int


def extract_function(src_nc: str, func_name: str) -> Optional[FuncSpan]:
    """Extract function header, parameter list, balanced body, and line span."""
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(src_nc):
        # Skip calls or declarations ending with `;` before `{`
        p_open = m.end() - 1
        depth = 0
        i = p_open
        n = len(src_nc)
        while i < n:
            if src_nc[i] == "(":
                depth += 1
            elif src_nc[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if i >= n or depth != 0:
            continue
        p_close = i
        j = p_close + 1
        while j < n and src_nc[j] in " \t\r\n":
            j += 1
        # Allow trailing qualifiers like noexcept / const before `{`
        while j < n and src_nc[j] not in "{;":
            if src_nc[j] == "(":
                break
            j += 1
        if j >= n or src_nc[j] != "{":
            continue
        b_open = j
        depth = 0
        k = b_open
        while k < n:
            if src_nc[k] == "{":
                depth += 1
            elif src_nc[k] == "}":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        if k >= n or depth != 0:
            continue
        b_close = k
        # Walk backwards from m.start() to capture qualifiers / attributes on up to 6 lines
        line_start = src_nc.rfind("\n", 0, m.start()) + 1
        hdr_start = line_start
        for _ in range(5):
            prev_nl = src_nc.rfind("\n", 0, max(0, hdr_start - 1))
            prev_line = src_nc[prev_nl + 1 : hdr_start].strip()
            if prev_line and not prev_line.endswith((";", "}", "{")) and not prev_line.startswith("#"):
                hdr_start = prev_nl + 1
            else:
                break
        header = src_nc[hdr_start : m.start()].strip()
        # Reject call-like context inside another function (e.g. `if (foo(...)) {`)
        if re.search(r"\b(?:if|while|for|switch|return)\b\s*$", header):
            continue
        start_line = src_nc.count("\n", 0, m.start()) + 1
        end_line = src_nc.count("\n", 0, b_close) + 1
        return FuncSpan(
            name=func_name,
            header=header,
            params=src_nc[p_open + 1 : p_close],
            body=src_nc[b_open + 1 : b_close],
            start_line=start_line,
            end_line=end_line,
        )
    return None


# ---- Exact Static SMEM Calculator ----

_TYPE_LAYOUT: Dict[str, Tuple[int, int]] = {
    "uint4": (16, 16),
    "int4": (16, 16),
    "float4": (16, 16),
    "uint2": (8, 8),
    "int2": (8, 8),
    "float2": (8, 8),
    "double": (8, 8),
    "int64_t": (8, 8),
    "uint64_t": (8, 8),
    "size_t": (8, 8),
    "long long": (8, 8),
    "float": (4, 4),
    "int": (4, 4),
    "unsigned": (4, 4),
    "unsigned int": (4, 4),
    "uint32_t": (4, 4),
    "int32_t": (4, 4),
    "uint16_t": (2, 2),
    "int16_t": (2, 2),
    "__half": (2, 2),
    "half": (2, 2),
    "uint8_t": (1, 1),
    "int8_t": (1, 1),
    "unsigned char": (1, 1),
    "char": (1, 1),
    "bool": (1, 1),
}


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) // align * align if align > 1 else val


def _eval_int_expr(expr: str, consts: Dict[str, int]) -> int:
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", expr.strip())
    # Substitute known identifiers longest-first
    for k in sorted(consts.keys(), key=len, reverse=True):
        e = re.sub(rf"\b{re.escape(k)}\b", str(consts[k]), e)
    e = e.replace("/", "//")
    if not re.fullmatch(r"[\d\s+\-*()<>|&~/]+", e):
        raise ValueError(f"Unsupported constexpr arithmetic expression: {expr!r} -> {e!r}")
    return int(eval(e, {"__builtins__": {}}, {}))


def _collect_local_consts(body: str) -> Dict[str, int]:
    consts: Dict[str, int] = {
        "kMusaQsaFuseMaxSplits": 16,
        "kSkinnySplits": 256,
        "kRecord": 258,
    }
    for m in re.finditer(
        r"\bconstexpr\s+(?:int|unsigned|size_t|uint32_t)\s+(\w+)\s*=\s*([^;]+);", body
    ):
        name, expr = m.group(1), m.group(2)
        try:
            consts[name] = _eval_int_expr(expr, consts)
        except ValueError:
            pass
    return consts


def _parse_aggregate_layout(
    kind: str, inner: str, consts: Dict[str, int], explicit_align: int = 1
) -> Tuple[int, int, Dict[str, int]]:
    """Parse a C++ struct/union body into (byte_size, alignment, member_sizes)."""
    i = 0
    n = len(inner)
    cur_off = 0
    max_sz = 0
    max_align = max(1, explicit_align)
    members: Dict[str, int] = {}

    while i < n:
        while i < n and inner[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        sub_align = 1
        m_al = re.match(r"alignas\s*\(\s*([^)]+)\s*\)\s*", inner[i:])
        if m_al:
            sub_align = _eval_int_expr(m_al.group(1), consts)
            i += m_al.end()
        m_agg = re.match(r"(struct|union)\s*(?:\w+\s*)?\{", inner[i:])
        if m_agg:
            sub_kind = m_agg.group(1)
            b_open = i + m_agg.end() - 1
            depth = 0
            k = b_open
            while k < n:
                if inner[k] == "{":
                    depth += 1
                elif inner[k] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            sub_inner = inner[b_open + 1 : k]
            semi = inner.find(";", k + 1)
            tail = inner[k + 1 : semi].strip() if semi != -1 else ""
            sz, al, _ = _parse_aggregate_layout(sub_kind, sub_inner, consts, sub_align)
            # Handle array suffix on nested aggregate if any
            dims = re.findall(r"\[([^\]]+)\]", tail)
            mult = 1
            for d in dims:
                mult *= _eval_int_expr(d, consts)
            sz *= mult
            m_name = re.match(r"(\w+)", tail)
            mem_name = m_name.group(1) if m_name else f"anon_{i}"
            members[mem_name] = sz
            max_align = max(max_align, al)
            if kind == "union":
                max_sz = max(max_sz, sz)
            else:
                cur_off = _align_up(cur_off, al) + sz
            i = (semi + 1) if semi != -1 else n
            continue

        semi = inner.find(";", i)
        if semi == -1:
            break
        decl = inner[i:semi].strip()
        i = semi + 1
        if not decl or decl.startswith("static_assert"):
            continue
        # Match `<type> <name>[d1][d2]...`
        m_decl = re.match(
            r"^(?:const\s+|volatile\s+)*((?:unsigned\s+|long\s+)?\w+)\s+(\w+)((?:\s*\[[^\]]+\])*)$",
            decl,
        )
        if not m_decl:
            raise ValueError(f"Unrecognized __shared__ member declaration: {decl!r}")
        tname, mname, arr = m_decl.group(1), m_decl.group(2), m_decl.group(3)
        tname = re.sub(r"\s+", " ", tname)
        if tname not in _TYPE_LAYOUT:
            raise ValueError(f"Unknown __shared__ member type: {tname!r}")
        esz, eal = _TYPE_LAYOUT[tname]
        eal = max(eal, sub_align)
        mult = 1
        for d in re.findall(r"\[([^\]]+)\]", arr):
            mult *= _eval_int_expr(d, consts)
        sz = esz * mult
        members[mname] = sz
        max_align = max(max_align, eal)
        if kind == "union":
            max_sz = max(max_sz, sz)
        else:
            cur_off = _align_up(cur_off, eal) + sz

    final_sz = _align_up(max_sz if kind == "union" else cur_off, max_align)
    return final_sz, max_align, members


def compute_static_smem(body: str) -> Tuple[int, Dict[str, int], bool]:
    """Compute total static __shared__ bytes, named breakdown, and whether cold/hot alias in union."""
    consts = _collect_local_consts(body)
    total = 0
    breakdown: Dict[str, int] = {}
    has_cold_hot_union = False

    for m in re.finditer(r"(?:alignas\s*\(\s*([^)]+)\s*\)\s*)?__shared__\s+", body):
        explicit_align = _eval_int_expr(m.group(1), consts) if m.group(1) else 1
        pos = m.end()
        m_agg = re.match(r"(union|struct)\s*(?:\w+\s*)?\{", body[pos:])
        if m_agg:
            kind = m_agg.group(1)
            b_open = pos + m_agg.end() - 1
            depth = 0
            k = b_open
            n = len(body)
            while k < n:
                if body[k] == "{":
                    depth += 1
                elif body[k] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            inner = body[b_open + 1 : k]
            semi = body.find(";", k + 1)
            tail = body[k + 1 : semi].strip() if semi != -1 else ""
            sz, al, sub_members = _parse_aggregate_layout(kind, inner, consts, explicit_align)
            dims = re.findall(r"\[([^\]]+)\]", tail)
            for d in dims:
                sz *= _eval_int_expr(d, consts)
            vname = re.match(r"(\w+)", tail)
            label = vname.group(1) if vname else f"shared_{kind}_{m.start()}"
            total = _align_up(total, al) + sz
            breakdown[label] = sz
            for sk, ssz in sub_members.items():
                breakdown[f"{label}.{sk}"] = ssz
            if kind == "union" and ("cold" in sub_members and "hot" in sub_members):
                has_cold_hot_union = True
        else:
            semi = body.find(";", pos)
            if semi == -1:
                continue
            decl = body[pos:semi].strip()
            m_decl = re.match(
                r"^((?:unsigned\s+|long\s+)?\w+)\s+(\w+)((?:\s*\[[^\]]+\])*)$", decl
            )
            if not m_decl:
                raise ValueError(f"Unrecognized __shared__ variable declaration: {decl!r}")
            tname = re.sub(r"\s+", " ", m_decl.group(1))
            vname = m_decl.group(2)
            arr = m_decl.group(3)
            if tname not in _TYPE_LAYOUT:
                raise ValueError(f"Unknown __shared__ type: {tname!r}")
            esz, eal = _TYPE_LAYOUT[tname]
            eal = max(eal, explicit_align)
            mult = 1
            for d in re.findall(r"\[([^\]]+)\]", arr):
                mult *= _eval_int_expr(d, consts)
            sz = esz * mult
            total = _align_up(total, eal) + sz
            breakdown[vname] = sz

    return total, breakdown, has_cold_hot_union


# ---- Mini Divergence Dataflow & Barrier-Convergence Analyzer ----


def _find_var_bindings(body: str) -> Tuple[str, Optional[str], Optional[str]]:
    """Discover local names for tid (threadIdx.x), tloc (tid>>7 or tid/128), ltid (tid&127 or tid%128)."""
    m_tid = re.search(
        r"\b(?:const\s+)?(?:int|unsigned|uint32_t)\s+(\w+)\s*=\s*(?:int\s*\(\s*)?threadIdx\.x\s*\)?\s*;",
        body,
    )
    tid_var = m_tid.group(1) if m_tid else "tid"

    m_tloc = re.search(
        rf"\b(?:const\s+)?(?:int|unsigned|uint32_t)\s+(\w+)\s*=\s*(?:\(\s*)?(?:{re.escape(tid_var)}|threadIdx\.x)\s*\)?\s*(?:>>\s*7|/\s*128)\s*;",
        body,
    )
    tloc_var = m_tloc.group(1) if m_tloc else None

    m_ltid = re.search(
        rf"\b(?:const\s+)?(?:int|unsigned|uint32_t)\s+(\w+)\s*=\s*(?:\(\s*)?(?:{re.escape(tid_var)}|threadIdx\.x)\s*\)?\s*(?:&\s*127|%\s*128)\s*;",
        body,
    )
    ltid_var = m_ltid.group(1) if m_ltid else None
    return tid_var, tloc_var, ltid_var


def _infer_divergent_vars(body: str, tid_var: str, tloc_var: Optional[str], ltid_var: Optional[str]) -> Set[str]:
    """Fixed-point propagation of thread-/half-block-divergent local variables."""
    div: Set[str] = {"threadIdx", tid_var}
    if tloc_var:
        div.add(tloc_var)
    if ltid_var:
        div.add(ltid_var)
    # Collect local variable initializations
    inits: List[Tuple[str, str]] = []
    for m in re.finditer(
        r"\b(?:const\s+)?(?:bool|int|unsigned|size_t|int64_t|uint32_t|float)\s+(\w+)\s*=\s*([^;]+);",
        body,
    ):
        inits.append((m.group(1), m.group(2)))
    changed = True
    while changed:
        changed = False
        for lhs, rhs in inits:
            if lhs in div:
                continue
            rhs_ids = set(re.findall(r"(?<!\.)(?<!->)\b[A-Za-z_]\w*\b", rhs))
            if rhs_ids & div:
                div.add(lhs)
                changed = True
    return div


def _extract_balanced_parens(s: str, open_idx: int) -> Tuple[str, int]:
    depth = 0
    i = open_idx
    n = len(s)
    while i < n:
        if s[i] == "(":
            depth += 1
        elif s[i] == ")":
            depth -= 1
            if depth == 0:
                return s[open_idx + 1 : i], i
        i += 1
    return "", n - 1


def audit_barrier_convergence(
    body: str, div_vars: Set[str]
) -> Tuple[List[str], int]:
    """Verify every __syncthreads() is 100% uniform, no divergent early return precedes any barrier,
    and Cold/Hot outer tile loops end with a uniform WAR __syncthreads()."""
    errors: List[str] = []
    # Strip preprocessor directives inside body
    clean = re.sub(r"(?m)^\s*#.*$", "", body)
    n = len(clean)

    # First locate the byte offset of the last __syncthreads()
    sync_positions = [m.start() for m in re.finditer(r"\b__syncthreads\s*\(\s*\)", clean)]
    last_sync_pos = sync_positions[-1] if sync_positions else -1
    if len(sync_positions) < 4:
        errors.append(
            f"Expected >= 4 convergent __syncthreads() barriers (Cold K/softmax/V + Hot K/V), found {len(sync_positions)}"
        )

    # Token-level block stack: each entry is (kind, cond_text, is_divergent)
    stack: List[Tuple[str, str, bool]] = []
    pending_ctrl: Optional[Tuple[str, str, bool]] = None
    # Track outer Cold and Hot `for` loops to verify trailing uniform __syncthreads()
    loop_events: List[Tuple[str, List[Tuple[int, str]]]] = []

    def _cond_is_div(cond: str) -> bool:
        ids = set(re.findall(r"(?<!\.)(?<!->)\b[A-Za-z_]\w*\b", cond))
        return bool(ids & div_vars)

    i = 0
    while i < n:
        ch = clean[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == "{":
            frame = pending_ctrl if pending_ctrl is not None else ("block", "", False)
            stack.append(frame)
            pending_ctrl = None
            i += 1
            continue
        if ch == "}":
            if stack:
                stack.pop()
            pending_ctrl = None
            i += 1
            continue
        if ch == ";":
            pending_ctrl = None
            i += 1
            continue

        # Identifier / keyword
        m_id = re.match(r"[A-Za-z_]\w*", clean[i:])
        if not m_id:
            i += 1
            continue
        word = m_id.group(0)
        end_w = i + len(word)

        if word in ("if", "for", "while"):
            j = end_w
            while j < n and clean[j] in " \t\r\n":
                j += 1
            if j < n and clean[j] == "(":
                cond, close_p = _extract_balanced_parens(clean, j)
                is_div = _cond_is_div(cond)
                pending_ctrl = (word, cond, is_div)
                i = close_p + 1
                continue
        elif word == "else":
            # Inherit divergence if previous sibling `if` was divergent? Keep conservative marker.
            pending_ctrl = ("else", "", False)
            i = end_w
            continue
        elif word == "__syncthreads":
            # Check both block stack and unbraced pending_ctrl
            active_frames = list(stack) + ([pending_ctrl] if pending_ctrl else [])
            div_frames = [f"{k}({c.strip()})" for k, c, d in active_frames if d]
            if div_frames:
                errors.append(
                    f"Divergent __syncthreads() at body offset {i} inside: {', '.join(div_frames)}"
                )
            pending_ctrl = None
            i = end_w
            continue
        elif word == "return":
            if i < last_sync_pos:
                active_frames = list(stack) + ([pending_ctrl] if pending_ctrl else [])
                div_frames = [f"{k}({c.strip()})" for k, c, d in active_frames if d]
                if div_frames:
                    errors.append(
                        f"Divergent early `return` at offset {i} before remaining __syncthreads() "
                        f"(last at {last_sync_pos}) inside: {', '.join(div_frames)}"
                    )
            pending_ctrl = None
            i = end_w
            continue

        i = end_w

    # Verify both Cold and Hot outer tile loops end with a uniform __syncthreads() before `}`
    for seg_label, pat in (
        ("Cold union loop", r"for\s*\([^;]*;\s*[^;]*<\s*\w+\s*;\s*[^)]*\+=\s*(?:Tile|kTile|16)\s*\)\s*\{"),
        ("Hot union loop", r"for\s*\([^;]*;\s*[^;]*<\s*\w+\s*;\s*[^)]*\+=\s*(?:HotTile|kHotTile|4)\s*\)\s*\{"),
    ):
        m_loop = re.search(pat, clean)
        if not m_loop:
            errors.append(f"Missing {seg_label} matching pattern")
            continue
        b_open = m_loop.end() - 1
        depth = 0
        k = b_open
        while k < n:
            if clean[k] == "{":
                depth += 1
            elif clean[k] == "}":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        loop_body = clean[b_open + 1 : k].strip()
        # The last statement inside the loop (or inside its final inner sub_off loop) must be __syncthreads();
        tail = re.sub(r"[\s}]+$", "", loop_body)
        if not re.search(r"__syncthreads\s*\(\s*\)\s*;$", tail):
            errors.append(
                f"{seg_label} does not end with a convergent WAR __syncthreads(); before loop close"
            )

    return errors, len(sync_positions)


# ---- R3 Env Parser & Admission Gate Evaluators ----


def eval_env_parser_from_source(func_body: str, env_val: Optional[str]) -> int:
    """Semantically evaluate `ov_musa_qsa_shared_kv2_mode` against an arbitrary env value."""
    # Extract the inner lambda or function body
    body = func_body
    # Check env var name first
    if '"HERD_MUSA_QSA_SHARED_KV2"' not in body:
        raise ValueError("Missing getenv(\"HERD_MUSA_QSA_SHARED_KV2\")")

    # Find variable holding getenv result
    m_v = re.search(r'const\s+char\s*\*\s*(\w+)\s*=\s*(?:std::)?getenv\s*\(\s*"HERD_MUSA_QSA_SHARED_KV2"\s*\)', body)
    if not m_v:
        raise ValueError("Could not locate getenv binding for HERD_MUSA_QSA_SHARED_KV2")
    vname = m_v.group(1)

    # Evaluate sequential `if (...) return <int>;` statements + final `return <int>;`
    after = body[m_v.end() :]
    # Strip closing `};` of immediately-invoked lambda if present
    lam_end = after.find("}();")
    if lam_end != -1:
        after = after[:lam_end]

    # Parse `if (<cond>) return <val>;` in order
    pos = 0
    while pos < len(after):
        m_if = re.search(r"\bif\s*\(", after[pos:])
        if not m_if:
            break
        cond_open = pos + m_if.end() - 1
        cond, cond_close = _extract_balanced_parens(after, cond_open)
        m_ret = re.match(r"\s*\{?\s*return\s+(-?\d+)\s*;\s*\}?", after[cond_close + 1 :])
        if not m_ret:
            pos = cond_close + 1
            continue
        ret_val = int(m_ret.group(1))
        pos = cond_close + 1 + m_ret.end()

        # Evaluate cond safely against env_val
        c = re.sub(r"\s+", " ", cond).strip()
        matched = False
        if re.fullmatch(
            rf"!\s*{re.escape(vname)}\s*\|\|\s*!\s*\*\s*{re.escape(vname)}", c
        ) or re.fullmatch(
            rf"{re.escape(vname)}\s*==\s*nullptr\s*\|\|\s*{re.escape(vname)}\s*\[\s*0\s*\]\s*==\s*'\\0'", c
        ):
            matched = (env_val is None) or (env_val == "")
        elif re.fullmatch(rf"!\s*{re.escape(vname)}", c):
            matched = env_val is None
        else:
            # Pattern 1: v[0] == 'X' && v[1] == '\0'
            m_c2 = re.fullmatch(
                rf"{re.escape(vname)}\s*\[\s*0\s*\]\s*==\s*'(.)'\s*&&\s*{re.escape(vname)}\s*\[\s*1\s*\]\s*==\s*'\\0'",
                c,
            )
            # Pattern 2: v[0] == 'X' (buggy prefix match!)
            m_c1 = re.fullmatch(rf"{re.escape(vname)}\s*\[\s*0\s*\]\s*==\s*'(.)'", c)
            # Pattern 3: std::string_view(v) == "X" or sv == "X" or std::strcmp(v, "X") == 0
            m_sv = re.fullmatch(
                rf'(?:std::)?string_view\s*\(\s*{re.escape(vname)}\s*\)\s*==\s*"([^"]*)"', c
            )
            m_sc = re.fullmatch(
                rf'(?:std::)?strcmp\s*\(\s*{re.escape(vname)}\s*,\s*"([^"]*)"\s*\)\s*==\s*0', c
            )
            if m_c2:
                matched = env_val == m_c2.group(1)
            elif m_c1:
                matched = bool(env_val) and env_val[0] == m_c1.group(1)
            elif m_sv:
                matched = env_val == m_sv.group(1)
            elif m_sc:
                matched = env_val == m_sc.group(1)
            else:
                # Check alias string_view variable e.g. `const std::string_view sv(v); if (sv == "0") return 0;`
                m_sv_var = re.search(
                    rf"(?:std::)?string_view\s+(\w+)\s*(?:\(\s*{re.escape(vname)}\s*\)|=\s*{re.escape(vname)})",
                    after[: cond_open],
                )
                if m_sv_var:
                    svn = m_sv_var.group(1)
                    m_sv2 = re.fullmatch(rf'{re.escape(svn)}\s*==\s*"([^"]*)"', c)
                    if m_sv2:
                        matched = env_val == m_sv2.group(1)
        if matched:
            return ret_val

    m_def = re.search(r"\breturn\s+(-?\d+)\s*;", after[pos:])
    if not m_def:
        raise ValueError("Missing default return in ov_musa_qsa_shared_kv2_mode")
    return int(m_def.group(1))


def eval_try_launch_gate_from_source(
    func_body: str,
    *,
    mode: int,
    qr_smem: bool,
    tokens: int,
    skinny_splits: int,
    kv_heads: int,
) -> bool:
    """Semantically evaluate `ov_try_launch_saw4_window2_hot`'s guard conditions."""
    env: Dict[str, object] = {
        "mode": mode,
        "qr_smem": qr_smem,
        "tokens": tokens,
        "skinny_splits": skinny_splits,
        "kv_heads": kv_heads,
    }
    # Walk statements sequentially before the kernel launch `<<<`
    launch_idx = func_body.find("<<<")
    prefix = func_body[:launch_idx] if launch_idx != -1 else func_body

    def _cpp_expr_to_py(expr: str) -> str:
        e = expr
        e = re.sub(r"\btrue\b", "True", e)
        e = re.sub(r"\bfalse\b", "False", e)
        e = e.replace("&&", " and ").replace("||", " or ")
        # Replace unary `!` (not `!=`) with ` not `
        e = re.sub(r"!(?!=)", " not ", e)
        e = e.replace("/", "//")
        return e

    # Process local `const int VAR = EXPR;` and `if (COND) return false;` in textual order
    pos = 0
    n = len(prefix)
    while pos < n:
        m_next = re.search(r"\b(?:const\s+)?(?:int|bool)\s+(\w+)\s*=\s*([^;]+);|\bif\s*\(", prefix[pos:])
        if not m_next:
            break
        if m_next.group(1) is not None:
            vname, rhs = m_next.group(1), m_next.group(2).strip()
            pos += m_next.end()
            if "ov_musa_qsa_shared_kv2_mode" in rhs:
                env[vname] = mode
            else:
                py_rhs = _cpp_expr_to_py(rhs)
                env[vname] = eval(py_rhs, {"__builtins__": {}}, env)
        else:
            cond_open = pos + m_next.end() - 1
            cond, cond_close = _extract_balanced_parens(prefix, cond_open)
            m_ret = re.match(r"\s*\{?\s*return\s+(false|true)\s*;\s*\}?", prefix[cond_close + 1 :])
            pos = cond_close + 1 + (m_ret.end() if m_ret else 0)
            if m_ret:
                py_cond = _cpp_expr_to_py(cond)
                if bool(eval(py_cond, {"__builtins__": {}}, env)):
                    return m_ret.group(1) == "true"
    return True


def audit_source(src: str) -> Dict[str, List[str]]:
    """Run all R1/R2/R3 static & semantic audits on a source string; returns {rule_id: [violations]}."""
    rules: Dict[str, List[str]] = {
        "R1_GUARD": [],
        "R1_SMEM": [],
        "R1_HW_REDLINES": [],
        "R1_LTID": [],
        "R2_BARRIER_CONV": [],
        "R2_UNION_INDEP": [],
        "R3_ENV": [],
        "R3_GATE": [],
        "R3_DISPATCH_COMPAT": [],
    }
    src_nc = strip_comments(src)
    musa_lines = compute_musa_guard_lines(src_nc)

    k_fn = extract_function(src_nc, "ov_saw_skinny_window2_hot")
    env_fn = extract_function(src_nc, "ov_musa_qsa_shared_kv2_mode")
    try_fn = extract_function(src_nc, "ov_try_launch_saw4_window2_hot")
    disp_fn = extract_function(src_nc, "ov_launch_saw4_hot_tail_musa")

    # ---- R1_GUARD ----
    if k_fn is None:
        rules["R1_GUARD"].append("Missing kernel `ov_saw_skinny_window2_hot`")
    else:
        if not (musa_lines[k_fn.start_line] and musa_lines[k_fn.end_line]):
            rules["R1_GUARD"].append(
                f"ov_saw_skinny_window2_hot (L{k_fn.start_line}-L{k_fn.end_line}) is NOT strictly inside `#if defined(__MUSA_BUILD__)`"
            )
        if "__global__" not in k_fn.header:
            rules["R1_GUARD"].append("ov_saw_skinny_window2_hot missing `__global__`")
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*2\s*\)", k_fn.header):
            rules["R1_GUARD"].append(
                f"ov_saw_skinny_window2_hot missing `__launch_bounds__(256, 2)` (got header: {k_fn.header!r})"
            )
        for req_param in (
            "query", "kc", "ks", "vc", "vs", "hot_k", "hot_v", "rec",
            "heads", "kv_heads", "pos", "at", "room", "first", "tokens",
            "whole", "scale", "splits", "stride",
        ):
            if not re.search(rf"\b{req_param}\b", k_fn.params):
                rules["R1_GUARD"].append(f"ov_saw_skinny_window2_hot missing parameter `{req_param}`")

    if env_fn is not None and not (musa_lines[env_fn.start_line] and musa_lines[env_fn.end_line]):
        rules["R1_GUARD"].append("ov_musa_qsa_shared_kv2_mode is NOT inside `#if defined(__MUSA_BUILD__)`")
    if try_fn is not None and not (musa_lines[try_fn.start_line] and musa_lines[try_fn.end_line]):
        rules["R1_GUARD"].append("ov_try_launch_saw4_window2_hot is NOT inside `#if defined(__MUSA_BUILD__)`")

    # ---- R1_SMEM, R1_HW_REDLINES, R1_LTID, R2_BARRIER_CONV, R2_UNION_INDEP ----
    if k_fn is not None:
        kb = k_fn.body

        # R1_SMEM
        try:
            smem_bytes, breakdown, has_union = compute_static_smem(kb)
            if smem_bytes == 0:
                rules["R1_SMEM"].append("No __shared__ allocations found in ov_saw_skinny_window2_hot")
            if smem_bytes > 2540:
                rules["R1_SMEM"].append(
                    f"Static SMEM {smem_bytes} B > 2,540 B cliff budget (breakdown={breakdown})"
                )
            if not has_union:
                rules["R1_SMEM"].append(
                    f"Cold and Hot shared tiles must alias inside a __shared__ union (breakdown={breakdown})"
                )
            if not re.search(r"static_assert\s*\([^;]*<=\s*2540u?\b", kb):
                rules["R1_SMEM"].append("Missing compile-time `static_assert(... <= 2540)` SMEM cliff guard")
        except Exception as exc:
            rules["R1_SMEM"].append(f"Static SMEM parse error: {exc}")

        # R1_HW_REDLINES
        if re.search(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(", kb):
            rules["R1_HW_REDLINES"].append("Forbidden global atomic instruction found (mp_21 3.65x degrade law)")
        if re.search(r"\b(?:__musa_barrier_slc|__threadfence(?:_block|_system)?)\s*\(", kb):
            rules["R1_HW_REDLINES"].append("Forbidden SLC/global fence found in kSplit scan kernel")
        if re.search(r"\b__shfl_down(?:_sync)?\s*\(", kb):
            rules["R1_HW_REDLINES"].append("Forbidden `__shfl_down` found (allocates 512 B hidden SMEM on mp_21)")
        if not re.search(r"\b__shfl_xor(?:_sync)?\s*\(", kb):
            rules["R1_HW_REDLINES"].append("Expected `__shfl_xor` warp reduction")
        # Check non-shared local arrays for LMEM spill risk
        kb_no_shared = re.sub(
            r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+(?:(?:union|struct)\s*\{(?:[^{}]|\{[^{}]*\})*\}\s*\w*\s*;|[^;]+;)",
            "",
            kb,
            flags=re.S,
        )
        consts = _collect_local_consts(kb)
        local_arr_total = 0
        for m_arr in re.finditer(
            r"\b((?:unsigned\s+)?(?:float4|uint4|int4|float2|uint2|float|double|int|unsigned|uint32_t|int32_t|uint16_t|uint8_t))\s+(\w+)((?:\s*\[[^\]]+\])+)\s*(?:\{[^;]*\}|\s*=[^;]*)?;",
            kb_no_shared,
        ):
            tname = re.sub(r"\s+", " ", m_arr.group(1))
            vname = m_arr.group(2)
            dims = re.findall(r"\[([^\]]+)\]", m_arr.group(3))
            if tname in _TYPE_LAYOUT:
                mult = 1
                for d in dims:
                    try:
                        mult *= _eval_int_expr(d, consts)
                    except ValueError:
                        mult = 999
                sz = _TYPE_LAYOUT[tname][0] * mult
                local_arr_total += sz
                if sz > 64:
                    rules["R1_HW_REDLINES"].append(
                        f"LMEM spill risk: local array `{tname} {vname}{m_arr.group(3)}` is {sz} B (> 64 B)"
                    )
        if local_arr_total > 160:
            rules["R1_HW_REDLINES"].append(
                f"LMEM spill risk: total local array footprint {local_arr_total} B > 160 B"
            )

        # R1_LTID
        tid_var, tloc_var, ltid_var = _find_var_bindings(kb)
        if not tloc_var:
            rules["R1_LTID"].append(f"Missing `tloc = {tid_var} >> 7` (or `/ 128`) binding")
        if not ltid_var:
            rules["R1_LTID"].append(f"Missing `ltid = {tid_var} & 127` (or `% 128`) binding")
        if tloc_var and ltid_var:
            # 1) Cold V-accum: check lines around ov_s4_unpack_nib / sk_v32
            m_cv = re.search(r"sk_v32\s*\[[^;]+;.*?ov_saw_accum_v8_f4", kb, flags=re.S)
            if not m_cv:
                rules["R1_LTID"].append("Could not locate Cold V-accum block (`sk_v32` .. `ov_saw_accum_v8_f4`)")
            else:
                cv_blk = m_cv.group(0)
                if re.search(rf"\b{re.escape(tid_var)}\b", cv_blk):
                    rules["R1_LTID"].append(
                        f"Cold V-accum uses `{tid_var}` instead of `{ltid_var}` (out-of-bounds for tloc=1!)"
                    )
                for req_expr in (rf"\b{re.escape(ltid_var)}\s*>>\s*2", rf"\b{re.escape(ltid_var)}\s*>>\s*6", rf"\b{re.escape(ltid_var)}\s*&\s*3"):
                    if not re.search(req_expr, cv_blk):
                        rules["R1_LTID"].append(f"Cold V-accum missing `{req_expr}` indexing")

            # 2) Hot V-accum: check sh_u32 indexing
            m_hv = re.search(r"sh_u32\s*\[([^\]]+)\]", kb)
            if not m_hv:
                rules["R1_LTID"].append("Could not locate Hot V-accum `sh_u32[...]` load")
            else:
                hv_idx = m_hv.group(1)
                if re.search(rf"\b{re.escape(tid_var)}\b", hv_idx) or not re.search(rf"\b{re.escape(ltid_var)}\b", hv_idx):
                    rules["R1_LTID"].append(
                        f"Hot V-accum `sh_u32[{hv_idx}]` must index with `{ltid_var}`, NEVER `{tid_var}`"
                    )

            # 3) Record float2 writeback
            rec_writes = re.findall(
                r"reinterpret_cast\s*<\s*float2\s*\*\s*>\s*\(\s*ov_saw_record\s*\([^)]*\)\s*\+\s*2\s*\)\s*\[([^\]]+)\]",
                kb,
            )
            if not rec_writes:
                rules["R1_LTID"].append("Missing record float2 writeback `reinterpret_cast<float2*>(ov_saw_record(...) + 2)[ltid]`")
            for idx_expr in rec_writes:
                if idx_expr.strip() != ltid_var:
                    rules["R1_LTID"].append(
                        f"Record writeback uses `[{idx_expr.strip()}]` instead of `[{ltid_var}]` (corrupts adjacent head/split!)"
                    )

            # 4) Empty-split 64B header writeback (both dual-empty and single-empty)
            empty_hdr_ifs = re.findall(
                r"if\s*\(\s*(\w+)\s*<\s*8\s*\)\s*\{[^{}]*ov_saw_record\s*\(\s*[^,]+,\s*[^,]+,\s*(\w+)\s*,[^{}]*-INFINITY",
                kb,
                flags=re.S,
            )
            if len(empty_hdr_ifs) < 2:
                rules["R1_LTID"].append(
                    f"Expected >= 2 empty-split 64B header blocks (dual-empty + single-empty), found {len(empty_hdr_ifs)}"
                )
            for cond_v, arg_v in empty_hdr_ifs:
                if cond_v != ltid_var or arg_v != ltid_var:
                    rules["R1_LTID"].append(
                        f"Empty-split header block uses `if ({cond_v} < 8)` / head `{arg_v}` instead of `{ltid_var}`"
                    )

            # 5) Per-token SMEM isolation (scan kb_no_shared so __shared__ declarations are skipped)
            for sym in (r"cold\.weights\s*\[", r"hot\.weights\s*\[", r"\bshrink\s*\["):
                for m_s in re.finditer(sym + r"([^\]]+)\]", kb_no_shared):
                    if m_s.group(1).strip() != tloc_var:
                        rules["R1_LTID"].append(
                            f"Shared memory `{m_s.group(0)}` not indexed by `{tloc_var}`"
                        )

        # R2_BARRIER_CONV
        div_vars = _infer_divergent_vars(kb, tid_var, tloc_var, ltid_var)
        b_errs, _ = audit_barrier_convergence(kb, div_vars)
        rules["R2_BARRIER_CONV"].extend(b_errs)

        # R2_UNION_INDEP
        vis_calls = re.findall(r"\bov_visible\s*\(", kb)
        if len(vis_calls) < 2:
            rules["R2_UNION_INDEP"].append(
                f"Expected 2 independent `ov_visible(...)` calls for n0 & n1, found {len(vis_calls)}"
            )
        cold_end_ops = re.findall(r"&\s*~\s*63\b|>>\s*6\s*\)\s*<<\s*6|/\s*64\s*\*\s*64", kb)
        if len(cold_end_ops) < 2:
            rules["R2_UNION_INDEP"].append(
                f"Expected 2 independent per-token cold_end (`n & ~63`) computations for n0 & n1, found {len(cold_end_ops)}"
            )
        if not (re.search(r"\bmin\s*\(", kb) and re.search(r"\bmax\s*\(", kb)):
            rules["R2_UNION_INDEP"].append("Missing union min/max range computation across token pair")

    # ---- R3_ENV (Wave M10-V3: default OFF=0, opt-in 1=auto / 2=force) ----
    if env_fn is None:
        rules["R3_ENV"].append("Missing `ov_musa_qsa_shared_kv2_mode`")
    else:
        env_table: Sequence[Tuple[Optional[str], int]] = (
            (None, 0),
            ("", 0),
            ("1", 1),
            ("0", 0),
            ("2", 2),
            ("3", 0),
            ("-1", 0),
            ("01", 0),
            ("10", 0),
            ("20", 0),
            ("true", 0),
            (" 0", 0),
        )
        for raw_val, expected in env_table:
            try:
                got = eval_env_parser_from_source(env_fn.body, raw_val)
                if got != expected:
                    rules["R3_ENV"].append(
                        f"HERD_MUSA_QSA_SHARED_KV2={raw_val!r} returned {got}, expected {expected}"
                    )
            except Exception as exc:
                rules["R3_ENV"].append(f"Env parser eval failed on {raw_val!r}: {exc}")
                break

    # ---- R3_GATE ----
    if try_fn is None:
        rules["R3_GATE"].append("Missing `ov_try_launch_saw4_window2_hot`")
    else:
        tb = try_fn.body
        if "ov_musa_qsa_shared_kv2_mode" not in tb:
            rules["R3_GATE"].append("ov_try_launch_saw4_window2_hot does not call `ov_musa_qsa_shared_kv2_mode()`")

        # Check launch geometry: dim3(kv_heads, skinny_splits, pairs), 256
        m_launch = re.search(
            r"ov_saw_skinny_window2_hot\s*<<<\s*dim3\s*\(\s*([^,]+),\s*([^,]+),\s*([^)]+)\s*\)\s*,\s*([^,]+),",
            tb,
        )
        if not m_launch:
            rules["R3_GATE"].append("Missing `ov_saw_skinny_window2_hot<<<dim3(...), 256, ...>>>` launch")
        else:
            gx, gy, gz, blk = (g.strip() for g in m_launch.groups())
            if gx != "kv_heads":
                rules["R3_GATE"].append(f"Grid X must be `kv_heads`, got `{gx}`")
            if gy != "skinny_splits":
                rules["R3_GATE"].append(f"Grid Y must be `skinny_splits`, got `{gy}`")
            if blk != "256":
                rules["R3_GATE"].append(f"Block dim must be `256`, got `{blk}`")
            # Grid Z must equal tokens >> 1 (not raw tokens!)
            if gz == "tokens":
                rules["R3_GATE"].append("Grid Z passes `tokens` instead of `tokens >> 1` / `pairs`!")
            elif gz not in ("tokens >> 1", "(tokens >> 1)", "tokens / 2", "(tokens / 2)"):
                # Verify gz is bound to tokens >> 1 or tokens / 2
                if not re.search(
                    rf"\b{re.escape(gz)}\s*=\s*(?:tokens\s*>>\s*1|tokens\s*/\s*2)\s*;", tb
                ):
                    rules["R3_GATE"].append(
                        f"Grid Z `{gz}` is not verified to equal `tokens >> 1`"
                    )

        # Evaluate full CCT admission table directly against parsed C++ guards
        gate_cct = (
            # (label, mode, qr_smem, tokens, skinny_splits, kv_heads, expected)
            ("b2_1280_auto",        1, False, 2, 16, 2, True),   # 2*16*1 = 32 >= 32
            ("g1_doc1024_auto",     1, False, 2, 16, 2, True),   # 2*16*1 = 32 >= 32
            ("b2_288_auto_cf04",    1, False, 2,  5, 2, False),  # 2*5*1  = 10 < 32
            ("b2_288_force",        2, False, 2,  5, 2, True),   # mode=2 overrides CF-04
            ("b2_1280_off",         0, False, 2, 16, 2, False),  # mode=0 disabled
            ("odd_tokens3_auto",    1, False, 3, 16, 2, False),  # odd tokens forbidden
            ("odd_tokens3_force",   2, False, 3, 16, 2, False),  # odd tokens forbidden even in force
            ("tokens1_force",       2, False, 1, 16, 2, False),  # tokens < 2 forbidden
            ("qr_smem_auto",        1, True,  2, 16, 2, False),  # qr_smem forbidden
            ("qr_smem_force",       2, True,  2, 16, 2, False),  # qr_smem forbidden even in force
            ("split1_auto",         1, False, 2,  1, 2, False),  # skinny_splits < 2 forbidden
            ("split1_force",        2, False, 2,  1, 2, False),  # skinny_splits < 2 forbidden even in force
            ("b4_288_auto_cf04",    1, False, 4,  5, 2, False),  # 2*5*2  = 20 < 32
            ("b4_512_auto_exact32", 1, False, 4,  8, 2, True),   # 2*8*2  = 32 >= 32
            ("b4_512_31_under",     1, False, 4,  7, 2, False),  # 2*7*2  = 28 < 32
            ("b2_1920_kv1_cf04",    1, False, 2, 16, 1, False),  # 1*16*1 = 16 < 32
            ("b4_1920_kv1_exact32", 1, False, 4, 16, 1, True),   # 1*16*2 = 32 >= 32
            ("b8_256_auto",         1, False, 8,  4, 2, True),   # 2*4*4  = 32 >= 32
            ("b6_256_auto_under",   1, False, 6,  5, 2, False),  # 2*5*3  = 30 < 32
            ("b6_384_auto_over",    1, False, 6,  6, 2, True),   # 2*6*3  = 36 >= 32
        )
        for label, mode, qr_smem, tokens, splits, kv_heads, expected in gate_cct:
            try:
                got = eval_try_launch_gate_from_source(
                    tb,
                    mode=mode,
                    qr_smem=qr_smem,
                    tokens=tokens,
                    skinny_splits=splits,
                    kv_heads=kv_heads,
                )
                if got != expected:
                    rules["R3_GATE"].append(
                        f"Gate mismatch on {label} (mode={mode}, qr={qr_smem}, tok={tokens}, "
                        f"splits={splits}, kv={kv_heads}): got {got}, expected {expected}"
                    )
            except Exception as exc:
                rules["R3_GATE"].append(f"Gate eval failed on {label}: {exc}")
                break

    # ---- R3_DISPATCH_COMPAT ----
    if disp_fn is None:
        rules["R3_DISPATCH_COMPAT"].append("Missing `ov_launch_saw4_hot_tail_musa`")
    else:
        db = disp_fn.body
        idx_s1 = db.find("QsaFuseMode::kDirectSplit1")
        idx_fm = db.find("QsaFuseMode::kFusedMulti")
        idx_try = db.find("ov_try_launch_saw4_window2_hot")
        idx_ks = db.find("QsaFuseMode::kSplit")
        idx_m4 = db.find("ov_saw_skinny_merge_window<4, 2>")
        idx_m1 = db.find("ov_saw_skinny_merge_window<1>")
        if idx_try == -1:
            rules["R3_DISPATCH_COMPAT"].append(
                "ov_launch_saw4_hot_tail_musa does not invoke `ov_try_launch_saw4_window2_hot`"
            )
        else:
            if not (0 <= idx_s1 < idx_fm < idx_try < idx_ks < idx_m4 < idx_m1):
                rules["R3_DISPATCH_COMPAT"].append(
                    "Invalid dispatch ordering in ov_launch_saw4_hot_tail_musa "
                    f"(kDirectSplit1={idx_s1}, kFusedMulti={idx_fm}, try_w2={idx_try}, "
                    f"kSplit={idx_ks}, merge42={idx_m4}, merge1={idx_m1})"
                )
            # Verify fallback structure: `if (!ov_try_launch_saw4_window2_hot(...)) { ... kSplit ... }`
            m_fb = re.search(
                r"if\s*\(\s*!\s*ov_try_launch_saw4_window2_hot\s*\(", db
            )
            if not m_fb:
                rules["R3_DISPATCH_COMPAT"].append(
                    "Expected `if (!ov_try_launch_saw4_window2_hot(...))` fallback guard around legacy kSplit launch"
                )
            else:
                # Ensure both qr_smem true/false kSplit fallbacks remain intact
                after_try = db[m_fb.start() : idx_m4]
                if "ov_saw_skinny_window_hot<QsaFuseMode::kSplit, true>" not in after_try:
                    rules["R3_DISPATCH_COMPAT"].append(
                        "Missing `ov_saw_skinny_window_hot<QsaFuseMode::kSplit, true>` fallback"
                    )
                if "ov_saw_skinny_window_hot<QsaFuseMode::kSplit, false>" not in after_try:
                    rules["R3_DISPATCH_COMPAT"].append(
                        "Missing `ov_saw_skinny_window_hot<QsaFuseMode::kSplit, false>` fallback"
                    )
            # Ensure kDirectSplit1 branch was not polluted
            if idx_s1 != -1 and idx_fm != -1 and "ov_try_launch_saw4_window2_hot" in db[idx_s1:idx_fm]:
                rules["R3_DISPATCH_COMPAT"].append("kDirectSplit1 branch must not call ov_try_launch_saw4_window2_hot")

    return rules


# =============================================================================
# Part 2: Exact IEEE-754 FP32 256T + Barrier-Convergence Simulator & Oracles
# =============================================================================


def f32(x: float) -> float:
    return _UNPACK_F32(_PACK_F32(x))[0]


def f32_bits(x: float) -> int:
    return _UNPACK_U32(_PACK_F32(x))[0]


def f16_bits_to_f32(u16: int) -> float:
    return f32(_UNPACK_F16(_PACK_U16(u16 & 0xFFFF))[0])


def f32_to_f16_bits(x: float) -> int:
    return _UNPACK_U16(_PACK_F16(x))[0]


def fmaf32(a: float, b: float, c: float) -> float:
    return _UNPACK_F32(_PACK_F32(math.fma(a, b, c)))[0]


def fmaxf32(a: float, b: float) -> float:
    if math.isnan(a):
        return b
    if math.isnan(b):
        return a
    return a if a >= b else b


def expf32(x: float) -> float:
    if x < -104.0:
        return 0.0
    if x > 89.0:
        return math.inf
    return _UNPACK_F32(_PACK_F32(math.exp(x)))[0]


def ov_visible(pos: int, delta: int, capacity: int) -> int:
    if pos >= capacity - delta:
        return capacity
    if pos <= -delta:
        return 0
    return pos + delta


def ov_s4_unpack_nib(nib: int) -> int:
    v = nib & 0xF
    return v - 16 if v >= 8 else v


def ov_signed_f32(x: float, signs: Tuple[int, int, int, int], i: int) -> float:
    return f32(-x) if ((signs[i >> 5] >> (i & 31)) & 1) else f32(x)


@dataclass
class KvTestFixture:
    heads: int
    kv_heads: int
    room: int
    tokens: int
    first: int
    scale: float
    # query[tok_abs][head][256] as float32
    query: List[List[List[float]]]
    # kc[row][kh][32 uint32 words] (128 bytes = 256 nibbles)
    kc_u32: List[List[List[int]]]
    # ks[row][kh][2] float32 (decoded from FP16)
    ks_f32: List[List[Tuple[float, float]]]
    # vc[row][kh][32 uint32 words]
    vc_u32: List[List[List[int]]]
    # vs[row][kh][2] float32 (decoded from FP16)
    vs_f32: List[List[Tuple[float, float]]]
    # hot_k[ring_row 0..127][kh][256] float32 (decoded from FP16, deliberately distinct from SAW4!)
    hot_k_f32: List[List[List[float]]]
    # hot_v[ring_row 0..127][kh][256] float32 (decoded from FP16, deliberately distinct from SAW4!)
    hot_v_f32: List[List[List[float]]]


def make_fixture(
    seed: int, *, kv_heads: int, room: int, tokens: int, first: int = 0
) -> KvTestFixture:
    rng = random.Random(seed)
    heads = kv_heads * 8
    scale = f32(1.0 / math.sqrt(256.0))
    total_q_rows = first + tokens

    query = [
        [
            [f32(rng.uniform(-1.5, 1.5)) for _ in range(256)]
            for _ in range(heads)
        ]
        for _ in range(total_q_rows)
    ]

    # Non-uniform SAW4 K/V codes & FP16 scales
    kc_u32 = [
        [[rng.getrandbits(32) for _ in range(32)] for _ in range(kv_heads)]
        for _ in range(max(1, room))
    ]
    vc_u32 = [
        [[rng.getrandbits(32) for _ in range(32)] for _ in range(kv_heads)]
        for _ in range(max(1, room))
    ]
    ks_f32 = [
        [
            (
                f16_bits_to_f32(f32_to_f16_bits(rng.uniform(0.05, 0.35))),
                f16_bits_to_f32(f32_to_f16_bits(rng.uniform(0.05, 0.35))),
            )
            for _ in range(kv_heads)
        ]
        for _ in range(max(1, room))
    ]
    vs_f32 = [
        [
            (
                f16_bits_to_f32(f32_to_f16_bits(rng.uniform(0.05, 0.35))),
                f16_bits_to_f32(f32_to_f16_bits(rng.uniform(0.05, 0.35))),
            )
            for _ in range(kv_heads)
        ]
        for _ in range(max(1, room))
    ]

    # Hot ring [0..127]: deliberately independent FP16 values so any Cold/Hot mis-routing
    # (e.g., sharing cold_end at n0=127, n1=128) IMMEDIATELY diverges from 0-ULP!
    hot_k_f32 = [
        [
            [f16_bits_to_f32(f32_to_f16_bits(rng.uniform(-1.2, 1.2))) for _ in range(256)]
            for _ in range(kv_heads)
        ]
        for _ in range(128)
    ]
    hot_v_f32 = [
        [
            [f16_bits_to_f32(f32_to_f16_bits(rng.uniform(-1.2, 1.2))) for _ in range(256)]
            for _ in range(kv_heads)
        ]
        for _ in range(128)
    ]

    return KvTestFixture(
        heads=heads,
        kv_heads=kv_heads,
        room=room,
        tokens=tokens,
        first=first,
        scale=scale,
        query=query,
        kc_u32=kc_u32,
        ks_f32=ks_f32,
        vc_u32=vc_u32,
        vs_f32=vs_f32,
        hot_k_f32=hot_k_f32,
        hot_v_f32=hot_v_f32,
    )


def _dot_s4_f4_16(w0: int, w1: int, q16: Sequence[float]) -> float:
    """Exact bit-for-bit replica of `ov_saw_dot_s4_f4`."""
    d = 0.0
    for k in range(8):
        nib = (w0 >> (4 * k)) & 0xF
        v = float(nib - 16 if nib >= 8 else nib)
        d = fmaf32(v, q16[k], d)
    for k in range(8):
        nib = (w1 >> (4 * k)) & 0xF
        v = float(nib - 16 if nib >= 8 else nib)
        d = fmaf32(v, q16[8 + k], d)
    return d


def _dot_f16x16(k16: Sequence[float], q16: Sequence[float]) -> float:
    """Exact bit-for-bit replica of two `ov_saw_dot_f16x8` calls."""
    d = 0.0
    for k in range(16):
        d = fmaf32(k16[k], q16[k], d)
    return d


def _shfl_xor_reduce_sum(vals: List[float], width: int) -> List[float]:
    """Exact butterfly `__shfl_xor` sum reduction (off = width/2 .. 1)."""
    arr = list(vals)
    off = width >> 1
    while off:
        nxt = [0.0] * width
        for lane in range(width):
            nxt[lane] = f32(arr[lane] + arr[lane ^ off])
        arr = nxt
        off >>= 1
    return arr


def _shfl_xor_reduce_max(vals: List[float], width: int) -> List[float]:
    """Exact butterfly `__shfl_xor` max reduction (off = width/2 .. 1)."""
    arr = list(vals)
    off = width >> 1
    while off:
        nxt = [0.0] * width
        for lane in range(width):
            nxt[lane] = fmaxf32(arr[lane], arr[lane ^ off])
        arr = nxt
        off >>= 1
    return arr


def _alloc_rec_buffer(tokens: int, heads: int, splits: int) -> List[float]:
    """Allocate sentinel-filled record buffer (NaN poison catches unwritten headers/slots!)."""
    return [float("nan")] * (tokens * heads * splits * K_RECORD)


def _rec_offset(tok: int, heads: int, kh: int, hh: int, stride: int, split: int) -> int:
    return (tok * heads + kh * 8 + hh) * stride + split * K_RECORD


def sim_128t_window_hot_oracle(
    fx: KvTestFixture,
    *,
    pos: int,
    whole: bool,
    splits: int,
    kh: int,
    tok: int,
    split: int,
    rec_buf: List[float],
) -> None:
    """Exact 128T single-token oracle (`ov_saw_skinny_window_hot<kSplit, false>`)."""
    stride = splits * K_RECORD
    delta = (fx.first + fx.tokens) if whole else (fx.first + tok + 1)
    n = ov_visible(pos, delta, fx.room)
    tiles = (n - 1) // K_TILE + 1 if n > 0 else 0
    begin = (tiles * split // splits) * K_TILE
    end = min(n, (tiles * (split + 1) // splits) * K_TILE)

    if begin >= end:
        for hh in range(8):
            off = _rec_offset(tok, fx.heads, kh, hh, stride, split)
            rec_buf[off] = -math.inf
            rec_buf[off + 1] = 0.0
        return

    q_row = fx.query[fx.first + tok]
    # Pre-scale Q per (h, l16) exactly like `qr[0..3]`
    qr = [
        [
            [f32(q_row[kh * 8 + h][l16 * 16 + k] * fx.scale) for k in range(16)]
            for l16 in range(16)
        ]
        for h in range(8)
    ]

    # acc[hh][256] (each ltid owns (2*ltid, 2*ltid+1))
    acc = [[0.0] * 256 for _ in range(8)]
    top = [-math.inf] * 8
    sm = [0.0] * 8

    cold_end = n & ~63
    cold_hi = min(end, cold_end)
    hot_lo = max(begin, cold_end)

    # Segment 1: Cold SAW4 [begin, cold_hi)
    for base in range(begin, cold_hi, K_TILE):
        count = min(K_TILE, cold_hi - base)
        weights = [[0.0] * 8 for _ in range(K_TILE)]
        for sub_off in range(0, count, K_SUBTILE):
            scnt = min(K_SUBTILE, count - sub_off)
            for i in range(scnt):
                r = base + sub_off + i
                kw = fx.kc_u32[r][kh]
                ks0, ks1 = fx.ks_f32[r][kh]
                for h in range(8):
                    partials = [0.0] * 16
                    for l16 in range(16):
                        d = _dot_s4_f4_16(kw[l16 * 2], kw[l16 * 2 + 1], qr[h][l16])
                        partials[l16] = f32(d * (ks1 if (l16 >> 3) else ks0))
                    weights[sub_off + i][h] = _shfl_xor_reduce_sum(partials, 16)[0]

        shrink = [1.0] * 8
        for hh in range(8):
            dots = [weights[lane][hh] if lane < count else -math.inf for lane in range(32)]
            peaks = [fmaxf32(top[hh], dots[lane]) for lane in range(32)]
            peak = _shfl_xor_reduce_max(peaks, 32)[0]
            factor = 1.0 if peak == -math.inf else expf32(f32(top[hh] - peak))
            zs = [0.0 if peak == -math.inf else expf32(f32(dots[lane] - peak)) for lane in range(32)]
            for lane in range(count):
                weights[lane][hh] = zs[lane]
            z_sum = _shfl_xor_reduce_sum(zs, 32)[0]
            sm[hh] = fmaf32(sm[hh], factor, z_sum)
            top[hh] = peak
            shrink[hh] = factor

        for hh in range(8):
            sh = shrink[hh]
            ah = acc[hh]
            for d in range(256):
                ah[d] = f32(ah[d] * sh)

        for sub_off in range(0, count, K_SUBTILE):
            scnt = min(K_SUBTILE, count - sub_off)
            for j in range(scnt):
                r = base + sub_off + j
                vw = fx.vc_u32[r][kh]
                vs0, vs1 = fx.vs_f32[r][kh]
                wj = weights[sub_off + j]
                for ltid in range(128):
                    word = vw[ltid >> 2]
                    norm = vs1 if (ltid >> 6) else vs0
                    byte = (word >> ((ltid & 3) * 8)) & 0xFF
                    lo = f32(float(ov_s4_unpack_nib(byte)) * norm)
                    hi = f32(float(ov_s4_unpack_nib(byte >> 4)) * norm)
                    d0 = ltid * 2
                    for hh in range(8):
                        wval = wj[hh]
                        acc[hh][d0] = fmaf32(wval, lo, acc[hh][d0])
                        acc[hh][d0 + 1] = fmaf32(wval, hi, acc[hh][d0 + 1])

    # Segment 2: Hot H128-FP16 [hot_lo, end)
    for base in range(hot_lo, end, K_HOTTILE):
        count = min(K_HOTTILE, end - base)
        weights = [[0.0] * 8 for _ in range(K_HOTTILE)]
        for i in range(count):
            hk = fx.hot_k_f32[(base + i) & 127][kh]
            for h in range(8):
                partials = [
                    _dot_f16x16(hk[l16 * 16 : (l16 + 1) * 16], qr[h][l16])
                    for l16 in range(16)
                ]
                weights[i][h] = _shfl_xor_reduce_sum(partials, 16)[0]

        shrink = [1.0] * 8
        for hh in range(8):
            dots = [weights[lane][hh] if lane < count else -math.inf for lane in range(32)]
            peaks = [fmaxf32(top[hh], dots[lane]) for lane in range(32)]
            peak = _shfl_xor_reduce_max(peaks, 32)[0]
            factor = 1.0 if peak == -math.inf else expf32(f32(top[hh] - peak))
            zs = [0.0 if peak == -math.inf else expf32(f32(dots[lane] - peak)) for lane in range(32)]
            for lane in range(count):
                weights[lane][hh] = zs[lane]
            z_sum = _shfl_xor_reduce_sum(zs, 32)[0]
            sm[hh] = fmaf32(sm[hh], factor, z_sum)
            top[hh] = peak
            shrink[hh] = factor

        for hh in range(8):
            sh = shrink[hh]
            ah = acc[hh]
            for d in range(256):
                ah[d] = f32(ah[d] * sh)

        for j in range(count):
            hv = fx.hot_v_f32[(base + j) & 127][kh]
            wj = weights[j]
            for ltid in range(128):
                d0 = ltid * 2
                lo = hv[d0]
                hi = hv[d0 + 1]
                for hh in range(8):
                    wval = wj[hh]
                    acc[hh][d0] = fmaf32(wval, lo, acc[hh][d0])
                    acc[hh][d0 + 1] = fmaf32(wval, hi, acc[hh][d0 + 1])

    for hh in range(8):
        off = _rec_offset(tok, fx.heads, kh, hh, stride, split)
        rec_buf[off] = top[hh]
        rec_buf[off + 1] = sm[hh]
        rec_buf[off + 2 : off + 2 + 256] = acc[hh]


class BarrierDeadlockError(AssertionError):
    """Raised when a `__syncthreads()` is reached by fewer than 256 threads."""


class SmemBoundsError(AssertionError):
    """Raised when a simulated thread accesses out-of-bounds SMEM or record buffer."""


def sim_256t_window2_hot(
    fx: KvTestFixture,
    *,
    pos: int,
    whole: bool,
    splits: int,
    kh: int,
    pair_idx: int,
    split: int,
    rec_buf: List[float],
    inject_bug: Optional[str] = None,
) -> int:
    """Instruction-accurate 256T `ov_saw_skinny_window2_hot` simulator with explicit
    256/256 barrier convergence tracking and SMEM/record bounds checking.

    Returns the number of convergent `__syncthreads()` barriers executed.
    """
    stride = splits * K_RECORD
    t_pair = pair_idx * 2
    if t_pair + 1 >= fx.tokens:
        return 0

    delta0 = (fx.first + fx.tokens) if whole else (fx.first + t_pair + 1)
    delta1 = (fx.first + fx.tokens) if whole else (fx.first + t_pair + 2)
    n0 = ov_visible(pos, delta0, fx.room)
    n1 = ov_visible(pos, delta1, fx.room)

    tiles0 = (n0 - 1) // K_TILE + 1 if n0 > 0 else 0
    begin0 = (tiles0 * split // splits) * K_TILE
    end0 = min(n0, (tiles0 * (split + 1) // splits) * K_TILE)

    tiles1 = (n1 - 1) // K_TILE + 1 if n1 > 0 else 0
    begin1 = (tiles1 * split // splits) * K_TILE
    end1 = min(n1, (tiles1 * (split + 1) // splits) * K_TILE)

    empty0 = begin0 >= end0
    empty1 = begin1 >= end1

    # Track live threads (all 256 start alive)
    alive_half = [True, True]
    barrier_count = 0

    def syncthreads(tag: str) -> None:
        nonlocal barrier_count
        arrived = (128 if alive_half[0] else 0) + (128 if alive_half[1] else 0)
        if arrived != 256:
            raise BarrierDeadlockError(
                f"Deadlock at barrier `{tag}`: only {arrived}/256 threads arrived (alive_half={alive_half})"
            )
        barrier_count += 1

    # Dual-empty 64B fast exit
    if empty0 and empty1:
        for tloc in (0, 1):
            my_t = t_pair + tloc
            for ltid in range(128):
                tid = tloc * 128 + ltid
                chk = tid if inject_bug == "tid_in_empty_hdr" else ltid
                if chk < 8:
                    off = _rec_offset(my_t, fx.heads, kh, chk, stride, split)
                    rec_buf[off] = -math.inf
                    rec_buf[off + 1] = 0.0
        return 0

    # Fault witness: early return on single-empty BEFORE barriers
    if inject_bug == "early_ret_my_empty":
        if empty0:
            alive_half[0] = False
        if empty1:
            alive_half[1] = False

    my_begins = (begin0, begin1)
    my_ends = (end0, end1)
    my_empties = (empty0, empty1)

    qr: List[Optional[List[List[List[float]]]]] = [None, None]
    for tloc in (0, 1):
        if not my_empties[tloc]:
            q_row = fx.query[fx.first + t_pair + tloc]
            qr[tloc] = [
                [
                    [f32(q_row[kh * 8 + h][l16 * 16 + k] * fx.scale) for k in range(16)]
                    for l16 in range(16)
                ]
                for h in range(8)
            ]

    acc = [[[0.0] * 256 for _ in range(8)] for _ in range(2)]
    top = [[-math.inf] * 8 for _ in range(2)]
    sm = [[0.0] * 8 for _ in range(2)]

    if inject_bug == "shared_cold_end":
        # Lazy bug: sharing cold_end = n0 & ~63 across both tokens!
        cold_end0 = n0 & ~63
        cold_end1 = cold_end0
    else:
        cold_end0 = n0 & ~63
        cold_end1 = n1 & ~63

    cold_hi0 = min(end0, cold_end0)
    hot_lo0 = max(begin0, cold_end0)
    cold_hi1 = min(end1, cold_end1)
    hot_lo1 = max(begin1, cold_end1)
    my_cold_his = (cold_hi0, cold_hi1)
    my_hot_los = (hot_lo0, hot_lo1)

    # Shared memory model (exact sizes: cold 2,112 B, hot 2,304 B, shrink 64 B)
    shrink = [[1.0] * 8 for _ in range(2)]

    # ---- Segment 1: Cold SAW4 union [c_beg, c_end) ----
    has_c0 = begin0 < cold_hi0
    has_c1 = begin1 < cold_hi1
    if has_c0 or has_c1:
        c_beg = min(begin0, begin1) if (has_c0 and has_c1) else (begin0 if has_c0 else begin1)
        c_end = max(cold_hi0, cold_hi1) if (has_c0 and has_c1) else (cold_hi0 if has_c0 else cold_hi1)

        for base in range(c_beg, c_end, K_TILE):
            load_cnt = min(K_TILE, c_end - base)
            my_act = [
                (not my_empties[tl]) and (base >= my_begins[tl] and base < my_cold_his[tl])
                for tl in (0, 1)
            ]
            my_cnt = [
                min(K_TILE, my_cold_his[tl] - base) if my_act[tl] else 0
                for tl in (0, 1)
            ]
            # Cold weights[2][16][8]
            c_weights = [[[0.0] * 8 for _ in range(K_TILE)] for _ in range(2)]

            for sub_off in range(0, load_cnt, K_SUBTILE):
                scnt = min(K_SUBTILE, load_cnt - sub_off)
                # Shared load by tloc == 0 (8 rows x 32 uint32 words + 8x2 FP32 scales)
                sk_u32 = [[0] * 32 for _ in range(K_SUBTILE)]
                sks = [(0.0, 0.0)] * K_SUBTILE
                for rloc in range(scnt):
                    r = base + sub_off + rloc
                    sk_u32[rloc] = fx.kc_u32[r][kh]
                    sks[rloc] = fx.ks_f32[r][kh]
                syncthreads("cold_k_load")

                for tloc in (0, 1):
                    if my_act[tloc] and sub_off < my_cnt[tloc]:
                        my_scnt = min(K_SUBTILE, my_cnt[tloc] - sub_off)
                        q_tl = qr[tloc]
                        assert q_tl is not None
                        for i in range(my_scnt):
                            kw = sk_u32[i]
                            ks0, ks1 = sks[i]
                            for h in range(8):
                                partials = [0.0] * 16
                                for l16 in range(16):
                                    d = _dot_s4_f4_16(kw[l16 * 2], kw[l16 * 2 + 1], q_tl[h][l16])
                                    partials[l16] = f32(d * (ks1 if (l16 >> 3) else ks0))
                                c_weights[tloc][sub_off + i][h] = _shfl_xor_reduce_sum(partials, 16)[0]
                syncthreads("cold_k_done")

            for tloc in (0, 1):
                if my_act[tloc]:
                    mc = my_cnt[tloc]
                    for hh in range(8):
                        dots = [
                            c_weights[tloc][lane][hh] if lane < mc else -math.inf
                            for lane in range(32)
                        ]
                        peaks = [fmaxf32(top[tloc][hh], dots[lane]) for lane in range(32)]
                        peak = _shfl_xor_reduce_max(peaks, 32)[0]
                        factor = 1.0 if peak == -math.inf else expf32(f32(top[tloc][hh] - peak))
                        zs = [
                            0.0 if peak == -math.inf else expf32(f32(dots[lane] - peak))
                            for lane in range(32)
                        ]
                        for lane in range(mc):
                            c_weights[tloc][lane][hh] = zs[lane]
                        z_sum = _shfl_xor_reduce_sum(zs, 32)[0]
                        sm[tloc][hh] = fmaf32(sm[tloc][hh], factor, z_sum)
                        top[tloc][hh] = peak
                        shrink[tloc][hh] = factor
            syncthreads("cold_softmax_done")

            for tloc in (0, 1):
                if my_act[tloc]:
                    for hh in range(8):
                        sh = shrink[tloc][hh]
                        ah = acc[tloc][hh]
                        for d in range(256):
                            ah[d] = f32(ah[d] * sh)

            for sub_off in range(0, load_cnt, K_SUBTILE):
                scnt = min(K_SUBTILE, load_cnt - sub_off)
                sk_v32_flat = [0] * (K_SUBTILE * 32)
                sks = [(0.0, 0.0)] * K_SUBTILE
                for rloc in range(scnt):
                    r = base + sub_off + rloc
                    sk_v32_flat[rloc * 32 : (rloc + 1) * 32] = fx.vc_u32[r][kh]
                    sks[rloc] = fx.vs_f32[r][kh]
                syncthreads("cold_v_load")

                for tloc in (0, 1):
                    if my_act[tloc] and sub_off < my_cnt[tloc]:
                        my_scnt = min(K_SUBTILE, my_cnt[tloc] - sub_off)
                        for j in range(my_scnt):
                            wj = c_weights[tloc][sub_off + j]
                            for ltid in range(128):
                                tid = tloc * 128 + ltid
                                idx_t = tid if inject_bug == "tid_in_cold_v" else ltid
                                word_idx = j * 32 + (idx_t >> 2)
                                if word_idx >= len(sk_v32_flat) or (idx_t >> 6) >= 2:
                                    raise SmemBoundsError(
                                        f"Cold V-accum OOB SMEM read: tloc={tloc}, tid={tid}, "
                                        f"word_idx={word_idx}, scale_idx={idx_t >> 6}"
                                    )
                                word = sk_v32_flat[word_idx]
                                norm = sks[j][idx_t >> 6]
                                byte = (word >> ((idx_t & 3) * 8)) & 0xFF
                                lo = f32(float(ov_s4_unpack_nib(byte)) * norm)
                                hi = f32(float(ov_s4_unpack_nib(byte >> 4)) * norm)
                                d0 = ltid * 2
                                for hh in range(8):
                                    wval = wj[hh]
                                    acc[tloc][hh][d0] = fmaf32(wval, lo, acc[tloc][hh][d0])
                                    acc[tloc][hh][d0 + 1] = fmaf32(wval, hi, acc[tloc][hh][d0 + 1])
                syncthreads("cold_v_done")

    # ---- Segment 2: Hot H128-FP16 union [h_beg, h_end) ----
    has_h0 = hot_lo0 < end0
    has_h1 = hot_lo1 < end1
    if has_h0 or has_h1:
        h_beg = min(hot_lo0, hot_lo1) if (has_h0 and has_h1) else (hot_lo0 if has_h0 else hot_lo1)
        h_end = max(end0, end1) if (has_h0 and has_h1) else (end0 if has_h0 else end1)

        for base in range(h_beg, h_end, K_HOTTILE):
            h_load_cnt = min(K_HOTTILE, h_end - base)
            my_cnt = [
                min(K_HOTTILE, my_ends[tl] - base)
                if ((not my_empties[tl]) and base >= my_hot_los[tl] and base < my_ends[tl])
                else 0
                for tl in (0, 1)
            ]
            h_weights = [[[0.0] * 8 for _ in range(K_HOTTILE)] for _ in range(2)]
            sh_k = [[0.0] * 256 for _ in range(K_HOTTILE)]
            for w in range(h_load_cnt):
                sh_k[w] = fx.hot_k_f32[(base + w) & 127][kh]
            syncthreads("hot_k_load")

            for tloc in (0, 1):
                mc = my_cnt[tloc]
                if mc > 0:
                    q_tl = qr[tloc]
                    assert q_tl is not None
                    for i in range(mc):
                        hk = sh_k[i]
                        for h in range(8):
                            partials = [
                                _dot_f16x16(hk[l16 * 16 : (l16 + 1) * 16], q_tl[h][l16])
                                for l16 in range(16)
                            ]
                            h_weights[tloc][i][h] = _shfl_xor_reduce_sum(partials, 16)[0]
            syncthreads("hot_k_done")

            # Load hot_v in parallel with softmax (disjoint arrays inside smem_u.hot)
            sh_v_pairs = [(0.0, 0.0)] * (K_HOTTILE * 128)
            for w in range(h_load_cnt):
                hv = fx.hot_v_f32[(base + w) & 127][kh]
                for p in range(128):
                    sh_v_pairs[w * 128 + p] = (hv[2 * p], hv[2 * p + 1])

            for tloc in (0, 1):
                mc = my_cnt[tloc]
                if mc > 0:
                    for hh in range(8):
                        dots = [
                            h_weights[tloc][lane][hh] if lane < mc else -math.inf
                            for lane in range(32)
                        ]
                        peaks = [fmaxf32(top[tloc][hh], dots[lane]) for lane in range(32)]
                        peak = _shfl_xor_reduce_max(peaks, 32)[0]
                        factor = 1.0 if peak == -math.inf else expf32(f32(top[tloc][hh] - peak))
                        zs = [
                            0.0 if peak == -math.inf else expf32(f32(dots[lane] - peak))
                            for lane in range(32)
                        ]
                        for lane in range(mc):
                            h_weights[tloc][lane][hh] = zs[lane]
                        z_sum = _shfl_xor_reduce_sum(zs, 32)[0]
                        sm[tloc][hh] = fmaf32(sm[tloc][hh], factor, z_sum)
                        top[tloc][hh] = peak
                        shrink[tloc][hh] = factor
            syncthreads("hot_v_and_softmax_done")

            for tloc in (0, 1):
                mc = my_cnt[tloc]
                if mc > 0:
                    for hh in range(8):
                        sh = shrink[tloc][hh]
                        ah = acc[tloc][hh]
                        for d in range(256):
                            ah[d] = f32(ah[d] * sh)
                    for j in range(mc):
                        wj = h_weights[tloc][j]
                        for ltid in range(128):
                            tid = tloc * 128 + ltid
                            idx_p = j * 128 + (tid if inject_bug == "tid_in_hot_v" else ltid)
                            if idx_p >= len(sh_v_pairs):
                                raise SmemBoundsError(
                                    f"Hot V-accum OOB SMEM read: tloc={tloc}, j={j}, idx_p={idx_p}"
                                )
                            lo, hi = sh_v_pairs[idx_p]
                            d0 = ltid * 2
                            for hh in range(8):
                                wval = wj[hh]
                                acc[tloc][hh][d0] = fmaf32(wval, lo, acc[tloc][hh][d0])
                                acc[tloc][hh][d0 + 1] = fmaf32(wval, hi, acc[tloc][hh][d0 + 1])
            syncthreads("hot_v_done")

    # Epilogue: single-empty header writeback & active record writeback
    for tloc in (0, 1):
        my_t = t_pair + tloc
        if my_empties[tloc]:
            for ltid in range(128):
                tid = tloc * 128 + ltid
                chk = tid if inject_bug == "tid_in_empty_hdr" else ltid
                if chk < 8:
                    off = _rec_offset(my_t, fx.heads, kh, chk, stride, split)
                    rec_buf[off] = -math.inf
                    rec_buf[off + 1] = 0.0
            continue
        for hh in range(8):
            off = _rec_offset(my_t, fx.heads, kh, hh, stride, split)
            rec_buf[off] = top[tloc][hh]
            rec_buf[off + 1] = sm[tloc][hh]
            for ltid in range(128):
                tid = tloc * 128 + ltid
                slot = tid if inject_bug == "tid_in_rec_write" else ltid
                if slot >= 128:
                    raise SmemBoundsError(
                        f"Record writeback OOB: tloc={tloc}, slot={slot} >= 128 (corrupts adjacent record!)"
                    )
                rec_buf[off + 2 + slot * 2] = acc[tloc][hh][ltid * 2]
                rec_buf[off + 2 + slot * 2 + 1] = acc[tloc][hh][ltid * 2 + 1]

    return barrier_count


def _wht128_wave_f32(vec128: List[float]) -> List[float]:
    """Exact bit-for-bit replica of `ov_wht128_wave` (32 lanes x 4 regs)."""
    # x[lane][j] = vec128[j * 32 + lane]
    x = [[vec128[j * 32 + lane] for j in range(4)] for lane in range(32)]
    for j in range(4):
        off = 1
        while off < 32:
            nxt = [0.0] * 32
            for lane in range(32):
                b = x[lane ^ off][j]
                nxt[lane] = f32(b - x[lane][j]) if (lane & off) else f32(x[lane][j] + b)
            for lane in range(32):
                x[lane][j] = nxt[lane]
            off <<= 1
    out = [0.0] * 128
    for lane in range(32):
        a = f32(x[lane][0] + x[lane][1])
        b = f32(x[lane][0] - x[lane][1])
        c = f32(x[lane][2] + x[lane][3])
        d = f32(x[lane][2] - x[lane][3])
        out[0 * 32 + lane] = f32(a + c)
        out[1 * 32 + lane] = f32(b + d)
        out[2 * 32 + lane] = f32(a - c)
        out[3 * 32 + lane] = f32(b - d)
    return out


def sim_skinny_merge_window(
    rec_buf: List[float], *, heads: int, tokens: int, splits: int
) -> List[List[List[float]]]:
    """Exact replica of `ov_saw_skinny_merge_window<4, 2>` (splits>=8) / `<1>` (splits<8)."""
    stride = splits * K_RECORD
    parts = 4 if splits >= 8 else 1
    workers = 2 if splits >= 8 else 1
    local = parts // workers
    out = [[[0.0] * 256 for _ in range(heads)] for _ in range(tokens)]

    for t in range(tokens):
        for head in range(heads):
            base = (t * heads + head) * stride
            # Lane 0..31 max reduction
            m_lanes = [-math.inf] * 32
            for lane in range(32):
                m = -math.inf
                for s in range(lane, splits, 32):
                    m = fmaxf32(m, rec_buf[base + s * K_RECORD])
                m_lanes[lane] = m
            m_val = _shfl_xor_reduce_max(m_lanes, 32)[0]

            factors = [0.0] * splits
            tot_lanes = [0.0] * 32
            for lane in range(32):
                tot = 0.0
                for s in range(lane, splits, 32):
                    r_top = rec_buf[base + s * K_RECORD]
                    r_sum = rec_buf[base + s * K_RECORD + 1]
                    fac = expf32(f32(r_top - m_val)) if r_sum > 0.0 else 0.0
                    factors[s] = fac
                    tot = fmaf32(fac, r_sum, tot)
                tot_lanes[lane] = tot
            total = _shfl_xor_reduce_sum(tot_lanes, 32)[0]
            denom = f32(K_UNIT / total) if total > 0.0 else 0.0

            # Accumulate across Parts stripes in exact `ov_saw_skinny_merge_row` order
            for grp in (0, 1):
                g_off = grp * 128
                stripe_sums = [[[0.0] * 128 for _ in range(local)] for _ in range(parts // local)]
                for part in range(parts // local):
                    if local == 1:
                        for s in range(part, splits, parts):
                            fac = factors[s]
                            if fac == 0.0:
                                continue
                            s_off = base + s * K_RECORD + 2 + g_off
                            arr = stripe_sums[part][0]
                            for d in range(128):
                                arr[d] = fmaf32(fac, rec_buf[s_off + d], arr[d])
                    else:
                        for s in range(part * local, splits, parts):
                            for k in range(local):
                                if s + k < splits:
                                    fac = factors[s + k]
                                    if fac == 0.0:
                                        continue
                                    s_off = base + (s + k) * K_RECORD + 2 + g_off
                                    arr = stripe_sums[part][k]
                                    for d in range(128):
                                        arr[d] = fmaf32(fac, rec_buf[s_off + d], arr[d])
                acc = list(stripe_sums[0][0])
                for k in range(1, local):
                    for d in range(128):
                        acc[d] = f32(acc[d] + stripe_sums[0][k][d])
                for part in range(1, parts // local):
                    for k in range(local):
                        for d in range(128):
                            acc[d] = f32(acc[d] + stripe_sums[part][k][d])

                # ov_signed(..., ov_sign2) -> ov_wht128_wave -> * denom -> ov_signed(..., ov_sign1)
                for d in range(128):
                    acc[d] = ov_signed_f32(acc[d], OV_SIGN2, d)
                wht = _wht128_wave_f32(acc)
                for d in range(128):
                    out[t][head][g_off + d] = ov_signed_f32(f32(wht[d] * denom), OV_SIGN1, d)

    return out


# =============================================================================
# Part 3: Closed-Loop Meta-QA Fixtures (2 Heterogeneous Goldens + 23 Mutants)
# =============================================================================

GOLDEN_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
__global__ void __launch_bounds__(256, 2) ov_saw_skinny_window2_hot(
    const float* __restrict__ query, const uint8_t* __restrict__ kc,
    const uint16_t* __restrict__ ks, const uint8_t* __restrict__ vc,
    const uint16_t* __restrict__ vs,
    const uint16_t* __restrict__ hot_k, const uint16_t* __restrict__ hot_v,
    float* __restrict__ rec, int heads, int kv_heads, int64_t pos, const long long* at,
    int room, int first, int tokens, bool whole, float scale, int splits, int stride) {
    constexpr int Tile = 16;
    constexpr int HotTile = 4;
    constexpr int SubTile = 8;

    const int t_pair = int(blockIdx.z) * 2;
    if (t_pair + 1 >= tokens) return;
    const int kh = int(blockIdx.x);
    const int split = int(blockIdx.y);

    alignas(16) __shared__ union {
        struct {
            uint4 sk[SubTile][8];
            float sks[SubTile][2];
            float weights[2][Tile][8];
        } cold;
        struct {
            uint4 sh[HotTile * 32];
            float weights[2][HotTile][8];
        } hot;
    } smem_u;
    __shared__ float shrink[2][8];
    static_assert(sizeof(smem_u) + sizeof(shrink) <= 2540u, "smem cliff");

    const int tid = int(threadIdx.x);
    const int tloc = tid >> 7;
    const int ltid = tid & 127;
    const int lane = ltid & 31;
    const int wave = ltid >> 5;
    const int h = ltid >> 4;
    const int l16 = ltid & 15;
    const int half_id = l16 >> 3;
    const int sub = ltid & 7;
    const int i0 = ltid >> 3;

    const int64_t p_cur = at ? *at : pos;
    const int delta0 = whole ? (first + tokens) : (first + t_pair + 1);
    const int delta1 = whole ? (first + tokens) : (first + t_pair + 2);
    const int n0 = int(ov_visible(p_cur, delta0, room));
    const int n1 = int(ov_visible(p_cur, delta1, room));

    const int tiles0 = n0 > 0 ? (n0 - 1) / Tile + 1 : 0;
    const int begin0 = int(int64_t(tiles0) * split / splits) * Tile;
    const int end0 = min(n0, int(int64_t(tiles0) * (split + 1) / splits) * Tile);

    const int tiles1 = n1 > 0 ? (n1 - 1) / Tile + 1 : 0;
    const int begin1 = int(int64_t(tiles1) * split / splits) * Tile;
    const int end1 = min(n1, int(int64_t(tiles1) * (split + 1) / splits) * Tile);

    const bool empty0 = (begin0 >= end0);
    const bool empty1 = (begin1 >= end1);

    const int my_t = t_pair + tloc;
    float* my_rec = rec + size_t(my_t) * size_t(heads) * size_t(stride);

    if (empty0 && empty1) {
        if (ltid < 8) {
            float* hdr = ov_saw_record(my_rec, kh, ltid, stride, split);
            hdr[0] = -INFINITY;
            hdr[1] = 0.0f;
        }
        return;
    }

    const int my_begin = (tloc == 0) ? begin0 : begin1;
    const int my_end = (tloc == 0) ? end0 : end1;
    const bool my_empty = (tloc == 0) ? empty0 : empty1;

    float4 qr[4];
    float acc[8][2]{};
    float top[2]{-INFINITY, -INFINITY};
    float sum[2]{};

    const int cold_end0 = n0 & ~63;
    const int cold_hi0 = min(end0, cold_end0);
    const int hot_lo0 = max(begin0, cold_end0);
    const int cold_end1 = n1 & ~63;
    const int cold_hi1 = min(end1, cold_end1);
    const int hot_lo1 = max(begin1, cold_end1);
    const int my_cold_hi = (tloc == 0) ? cold_hi0 : cold_hi1;
    const int my_hot_lo = (tloc == 0) ? hot_lo0 : hot_lo1;

    const bool has_c0 = (begin0 < cold_hi0);
    const bool has_c1 = (begin1 < cold_hi1);
    if (has_c0 || has_c1) {
        const int c_beg = (has_c0 && has_c1) ? min(begin0, begin1) : (has_c0 ? begin0 : begin1);
        const int c_end = (has_c0 && has_c1) ? max(cold_hi0, cold_hi1) : (has_c0 ? cold_hi0 : cold_hi1);
        for (int base = c_beg; base < c_end; base += Tile) {
            const int load_cnt = min(Tile, c_end - base);
            const bool my_act = !my_empty && (base >= my_begin && base < my_cold_hi);
            const int my_cnt = my_act ? min(Tile, my_cold_hi - base) : 0;
            for (int sub_off = 0; sub_off < load_cnt; sub_off += SubTile) {
                __syncthreads();
                if (my_act && sub_off < my_cnt) {
                    float d = 0.f;
                    for (int off = 8; off; off >>= 1) d += __shfl_xor(d, off, 16);
                    if (l16 == 0) smem_u.cold.weights[tloc][sub_off][h] = d;
                }
                __syncthreads();
            }
            if (my_act) {
                for (int j = 0; j < 2; ++j) {
                    const int hh = 2 * wave + j;
                    float z = 0.f;
                    for (int off = 16; off; off >>= 1) z += __shfl_xor(z, off, 32);
                    if (lane == 0) shrink[tloc][hh] = 1.f + z;
                }
            }
            __syncthreads();
            for (int sub_off = 0; sub_off < load_cnt; sub_off += SubTile) {
                __syncthreads();
                if (my_act && sub_off < my_cnt) {
                    const uint32_t* sk_v32 = reinterpret_cast<const uint32_t*>(smem_u.cold.sk);
                    unsigned word = sk_v32[ltid >> 2];
                    float norm = smem_u.cold.sks[0][ltid >> 6];
                    const unsigned byte = word >> ((ltid & 3) * 8);
                    const float lo = float(ov_s4_unpack_nib(byte)) * norm;
                    const float hi = float(ov_s4_unpack_nib(byte >> 4)) * norm;
                    const float4* wp = reinterpret_cast<const float4*>(smem_u.cold.weights[tloc][sub_off]);
                    ov_saw_accum_v8_f4(acc, wp[0], wp[1], lo, hi);
                }
                __syncthreads();
            }
        }
    }

    const bool has_h0 = (hot_lo0 < end0);
    const bool has_h1 = (hot_lo1 < end1);
    if (has_h0 || has_h1) {
        const int h_beg = (has_h0 && has_h1) ? min(hot_lo0, hot_lo1) : (has_h0 ? hot_lo0 : hot_lo1);
        const int h_end = (has_h0 && has_h1) ? max(end0, end1) : (has_h0 ? end0 : end1);
        for (int base = h_beg; base < h_end; base += HotTile) {
            const int my_cnt = (!my_empty && base >= my_hot_lo && base < my_end) ? min(HotTile, my_end - base) : 0;
            __syncthreads();
            if (my_cnt > 0) {
                smem_u.hot.weights[tloc][0][h] = 0.f;
            }
            __syncthreads();
            if (my_cnt > 0) {
                shrink[tloc][0] = 1.f;
            }
            __syncthreads();
            if (my_cnt > 0) {
                const uint32_t* sh_u32 = reinterpret_cast<const uint32_t*>(smem_u.hot.sh);
                for (int j = 0; j < my_cnt; ++j) {
                    const uint32_t vp = sh_u32[j * 128 + ltid];
                    const float4* wp = reinterpret_cast<const float4*>(smem_u.hot.weights[tloc][j]);
                    ov_saw_accum_v8_f4(acc, wp[0], wp[1], float(vp), float(vp));
                }
            }
            __syncthreads();
        }
    }

    if (my_empty) {
        if (ltid < 8) {
            float* hdr = ov_saw_record(my_rec, kh, ltid, stride, split);
            hdr[0] = -INFINITY;
            hdr[1] = 0.0f;
        }
        return;
    }

    for (int hh = 0; hh < 8; ++hh) {
        reinterpret_cast<float2*>(ov_saw_record(my_rec, kh, hh, stride, split) + 2)[ltid] =
            make_float2(acc[hh][0], acc[hh][1]);
    }
}

static inline int ov_musa_qsa_shared_kv2_mode() {
    static const int mode = []() -> int {
        const char* v = std::getenv("HERD_MUSA_QSA_SHARED_KV2");
        if (!v || !*v) return 0;
        if (v[0] == '0' && v[1] == '\0') return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        return 0;
    }();
    return mode;
}

static inline bool ov_try_launch_saw4_window2_hot(
    const float* query, const uint8_t* kc_u8, const uint16_t* k_scales,
    const uint8_t* v_blocks, const uint16_t* v_scales,
    const uint16_t* hot_k, const uint16_t* hot_v, float* score,
    int heads, int kv_heads, int64_t pos, const long long* at,
    int room, int tokens, bool whole, float scale,
    int skinny_splits, int rec_stride, bool qr_smem, hipStream_t s) {
    const int mode = ov_musa_qsa_shared_kv2_mode();
    if (mode <= 0 || qr_smem || tokens < 2 || (tokens & 1) != 0 || skinny_splits < 2) {
        return false;
    }
    const int pairs = tokens >> 1;
    if (mode != 2 && (kv_heads * skinny_splits * pairs) < 32) {
        return false;
    }
    ov_saw_skinny_window2_hot<<<dim3(kv_heads, skinny_splits, pairs), 256, 0, s>>>(
        query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
        heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride);
    return true;
}

static void ov_launch_saw4_hot_tail_musa(int tokens) {
    if (skinny_splits == 1) {
        ov_saw_skinny_window_hot<QsaFuseMode::kDirectSplit1, false><<<1, 128>>>();
    } else {
        if (fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits && done_cnt != nullptr) {
            ov_saw_skinny_window_hot<QsaFuseMode::kFusedMulti, false><<<1, 128>>>();
        } else {
            if (!ov_try_launch_saw4_window2_hot(query, kc_u8, k_scales, v_blocks, v_scales,
                    hot_k, hot_v, score, heads, kv_heads, pos, at, room, tokens, whole, scale,
                    skinny_splits, rec_stride, qr_smem, s)) {
                if (qr_smem)
                    ov_saw_skinny_window_hot<QsaFuseMode::kSplit, true><<<1, 128>>>();
                else
                    ov_saw_skinny_window_hot<QsaFuseMode::kSplit, false><<<1, 128>>>();
            }
            if (skinny_splits >= 8)
                ov_saw_skinny_merge_window<4, 2><<<1, 128>>>();
            else
                ov_saw_skinny_merge_window<1><<<1, 64>>>();
        }
    }
}
#endif
"""

# Heterogeneous Golden Style B: different identifier names (raw_tid, tok_half, lane128),
# `/ 128` & `% 128`, `kTile`/`kHotTile`/`kSubTile`, `std::string_view` env parsing,
# and explicit `ctas` variable in CF-04 gate — MUST produce 0 false positives!
GOLDEN_STYLE_B = r"""
#ifdef __MUSA_BUILD__
__global__ void __launch_bounds__(256, 2) ov_saw_skinny_window2_hot(
    const float* __restrict__ query, const uint8_t* __restrict__ kc,
    const uint16_t* __restrict__ ks, const uint8_t* __restrict__ vc,
    const uint16_t* __restrict__ vs,
    const uint16_t* __restrict__ hot_k, const uint16_t* __restrict__ hot_v,
    float* __restrict__ rec, int heads, int kv_heads, int64_t pos, const long long* at,
    int room, int first, int tokens, bool whole, float scale, int splits, int stride) {
    constexpr int kTile = 16;
    constexpr int kHotTile = 4;
    constexpr int kSubTile = 8;

    const int t_pair = int(blockIdx.z) * 2;
    if (t_pair + 1 >= tokens) return;
    const int kh = int(blockIdx.x);
    const int split = int(blockIdx.y);

    alignas(16) __shared__ union {
        struct {
            uint4 sk[kSubTile][8];
            float sks[kSubTile][2];
            float weights[2][kTile][8];
        } cold;
        struct {
            uint4 sh[kHotTile * 32];
            float weights[2][kHotTile][8];
        } hot;
    } smem_u;
    __shared__ float shrink[2][8];
    static_assert(sizeof(smem_u) + sizeof(shrink) <= 2540, "3KB cliff");

    const int raw_tid = threadIdx.x;
    const int tok_half = raw_tid / 128;
    const int lane128 = raw_tid % 128;
    const int lane = lane128 & 31;
    const int wave = lane128 >> 5;
    const int h = lane128 >> 4;
    const int l16 = lane128 & 15;

    const int64_t p_cur = at ? *at : pos;
    const int n0 = int(ov_visible(p_cur, whole ? (first + tokens) : (first + t_pair + 1), room));
    const int n1 = int(ov_visible(p_cur, whole ? (first + tokens) : (first + t_pair + 2), room));
    const int begin0 = ((n0 > 0 ? (n0 - 1) / kTile + 1 : 0) * split / splits) * kTile;
    const int end0 = min(n0, ((n0 > 0 ? (n0 - 1) / kTile + 1 : 0) * (split + 1) / splits) * kTile);
    const int begin1 = ((n1 > 0 ? (n1 - 1) / kTile + 1 : 0) * split / splits) * kTile;
    const int end1 = min(n1, ((n1 > 0 ? (n1 - 1) / kTile + 1 : 0) * (split + 1) / splits) * kTile);
    const bool empty0 = begin0 >= end0;
    const bool empty1 = begin1 >= end1;
    float* my_rec = rec + size_t(t_pair + tok_half) * size_t(heads) * size_t(stride);

    if (empty0 && empty1) {
        if (lane128 < 8) {
            float* hdr = ov_saw_record(my_rec, kh, lane128, stride, split);
            hdr[0] = -INFINITY;
            hdr[1] = 0.0f;
        }
        return;
    }

    const int my_begin = tok_half ? begin1 : begin0;
    const int my_end = tok_half ? end1 : end0;
    const bool my_empty = tok_half ? empty1 : empty0;
    const int cold_end0 = (n0 >> 6) << 6;
    const int cold_end1 = (n1 >> 6) << 6;
    const int cold_hi0 = min(end0, cold_end0);
    const int cold_hi1 = min(end1, cold_end1);
    const int hot_lo0 = max(begin0, cold_end0);
    const int hot_lo1 = max(begin1, cold_end1);
    const int my_cold_hi = tok_half ? cold_hi1 : cold_hi0;
    const int my_hot_lo = tok_half ? hot_lo1 : hot_lo0;

    float4 qr[4];
    float acc[8][2]{};
    float top[2]{-INFINITY, -INFINITY};
    float sum[2]{};

    const bool has_c0 = begin0 < cold_hi0;
    const bool has_c1 = begin1 < cold_hi1;
    if (has_c0 || has_c1) {
        const int c_beg = (has_c0 && has_c1) ? min(begin0, begin1) : (has_c0 ? begin0 : begin1);
        const int c_end = (has_c0 && has_c1) ? max(cold_hi0, cold_hi1) : (has_c0 ? cold_hi0 : cold_hi1);
        for (int base = c_beg; base < c_end; base += kTile) {
            const int load_cnt = min(kTile, c_end - base);
            const bool active = !my_empty && base >= my_begin && base < my_cold_hi;
            const int my_cnt = active ? min(kTile, my_cold_hi - base) : 0;
            for (int sub_off = 0; sub_off < load_cnt; sub_off += kSubTile) {
                __syncthreads();
                if (active && sub_off < my_cnt) {
                    float d = __shfl_xor_sync(0xffffffffu, 0.f, 8, 16);
                    smem_u.cold.weights[tok_half][sub_off][h] = d;
                }
                __syncthreads();
            }
            if (active) shrink[tok_half][0] = 1.f;
            __syncthreads();
            for (int sub_off = 0; sub_off < load_cnt; sub_off += kSubTile) {
                __syncthreads();
                if (active && sub_off < my_cnt) {
                    const uint32_t* sk_v32 = reinterpret_cast<const uint32_t*>(smem_u.cold.sk);
                    unsigned word = sk_v32[lane128 >> 2];
                    float norm = smem_u.cold.sks[0][lane128 >> 6];
                    const unsigned byte = word >> ((lane128 & 3) * 8);
                    ov_saw_accum_v8_f4(acc, make_float4(0,0,0,0), make_float4(0,0,0,0),
                                       float(ov_s4_unpack_nib(byte)) * norm,
                                       float(ov_s4_unpack_nib(byte >> 4)) * norm);
                }
                __syncthreads();
            }
        }
    }

    const bool has_h0 = hot_lo0 < end0;
    const bool has_h1 = hot_lo1 < end1;
    if (has_h0 || has_h1) {
        const int h_beg = (has_h0 && has_h1) ? min(hot_lo0, hot_lo1) : (has_h0 ? hot_lo0 : hot_lo1);
        const int h_end = (has_h0 && has_h1) ? max(end0, end1) : (has_h0 ? end0 : end1);
        for (int base = h_beg; base < h_end; base += kHotTile) {
            const int my_cnt = (!my_empty && base >= my_hot_lo && base < my_end) ? min(kHotTile, my_end - base) : 0;
            __syncthreads();
            if (my_cnt > 0) smem_u.hot.weights[tok_half][0][h] = 0.f;
            __syncthreads();
            if (my_cnt > 0) shrink[tok_half][0] = 1.f;
            __syncthreads();
            if (my_cnt > 0) {
                const uint32_t* sh_u32 = reinterpret_cast<const uint32_t*>(smem_u.hot.sh);
                const uint32_t vp = sh_u32[0 * 128 + lane128];
                ov_saw_accum_v8_f4(acc, make_float4(0,0,0,0), make_float4(0,0,0,0), float(vp), float(vp));
            }
            __syncthreads();
        }
    }

    if (my_empty) {
        if (lane128 < 8) {
            float* hdr = ov_saw_record(my_rec, kh, lane128, stride, split);
            hdr[0] = -INFINITY;
            hdr[1] = 0.0f;
        }
        return;
    }

    for (int hh = 0; hh < 8; ++hh) {
        reinterpret_cast<float2*>(ov_saw_record(my_rec, kh, hh, stride, split) + 2)[lane128] =
            make_float2(acc[hh][0], acc[hh][1]);
    }
}

static inline int ov_musa_qsa_shared_kv2_mode() {
    static const int mode = []() -> int {
        const char* env = std::getenv("HERD_MUSA_QSA_SHARED_KV2");
        if (!env || !*env) return 0;
        const std::string_view sv(env);
        if (sv == "0") return 0;
        if (sv == "1") return 1;
        if (sv == "2") return 2;
        return 0;
    }();
    return mode;
}

static inline bool ov_try_launch_saw4_window2_hot(
    const float* query, const uint8_t* kc_u8, const uint16_t* k_scales,
    const uint8_t* v_blocks, const uint16_t* v_scales,
    const uint16_t* hot_k, const uint16_t* hot_v, float* score,
    int heads, int kv_heads, int64_t pos, const long long* at,
    int room, int tokens, bool whole, float scale,
    int skinny_splits, int rec_stride, bool qr_smem, hipStream_t s) {
    const int mode = ov_musa_qsa_shared_kv2_mode();
    if (mode <= 0) return false;
    if (qr_smem) return false;
    if (tokens < 2 || (tokens & 1) != 0) return false;
    if (skinny_splits < 2) return false;
    const int half_tok = tokens / 2;
    const int ctas = kv_heads * skinny_splits * half_tok;
    if (mode == 1 && ctas < 32) return false;
    ov_saw_skinny_window2_hot<<<dim3(kv_heads, skinny_splits, half_tok), 256, 0, s>>>(
        query, kc_u8, k_scales, v_blocks, v_scales, hot_k, hot_v, score,
        heads, kv_heads, pos, at, room, 0, tokens, whole, scale, skinny_splits, rec_stride);
    return true;
}

static void ov_launch_saw4_hot_tail_musa(int tokens) {
    if (skinny_splits == 1) {
        ov_saw_skinny_window_hot<QsaFuseMode::kDirectSplit1, false><<<1, 128>>>();
    } else {
        if (fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits && done_cnt != nullptr) {
            ov_saw_skinny_window_hot<QsaFuseMode::kFusedMulti, false><<<1, 128>>>();
        } else {
            if (!ov_try_launch_saw4_window2_hot(query, kc_u8, k_scales, v_blocks, v_scales,
                    hot_k, hot_v, score, heads, kv_heads, pos, at, room, tokens, whole, scale,
                    skinny_splits, rec_stride, qr_smem, s)) {
                if (qr_smem)
                    ov_saw_skinny_window_hot<QsaFuseMode::kSplit, true><<<1, 128>>>();
                else
                    ov_saw_skinny_window_hot<QsaFuseMode::kSplit, false><<<1, 128>>>();
            }
            if (skinny_splits >= 8)
                ov_saw_skinny_merge_window<4, 2><<<1, 128>>>();
            else
                ov_saw_skinny_merge_window<1><<<1, 64>>>();
        }
    }
}
#endif
"""


def _build_mutants() -> List[Tuple[str, str, str]]:
    """Build 25 targeted single-fault mutants (M00..M24): (mutant_id, expected_rule_id, mutated_source)."""
    g = GOLDEN_STYLE_A

    def sub_once(src: str, old: str, new: str) -> str:
        assert old in src, f"Mutant anchor not found: {old!r}"
        return src.replace(old, new, 1)

    unimplemented = r"""
#if defined(__MUSA_BUILD__)
static void ov_launch_saw4_hot_tail_musa(int tokens) {
    if (skinny_splits == 1) {
        ov_saw_skinny_window_hot<QsaFuseMode::kDirectSplit1, false><<<1, 128>>>();
    } else {
        if (fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits && done_cnt != nullptr) {
            ov_saw_skinny_window_hot<QsaFuseMode::kFusedMulti, false><<<1, 128>>>();
        } else {
            if (qr_smem)
                ov_saw_skinny_window_hot<QsaFuseMode::kSplit, true><<<1, 128>>>();
            else
                ov_saw_skinny_window_hot<QsaFuseMode::kSplit, false><<<1, 128>>>();
            if (skinny_splits >= 8)
                ov_saw_skinny_merge_window<4, 2><<<1, 128>>>();
            else
                ov_saw_skinny_merge_window<1><<<1, 64>>>();
        }
    }
}
#endif
"""

    return [
        ("M00_UNIMPLEMENTED_BASELINE", "R1_GUARD", unimplemented),
        (
            "M01_OUTSIDE_MUSA_BUILD_GUARD",
            "R1_GUARD",
            sub_once(g, "#if defined(__MUSA_BUILD__)", "#if 1"),
        ),
        (
            "M02_WRONG_LAUNCH_BOUNDS",
            "R1_GUARD",
            sub_once(g, "__launch_bounds__(256, 2)", "__launch_bounds__(128, 5)"),
        ),
        (
            "M03_SMEM_OVER_CLIFF_STRUCT_NOT_UNION",
            "R1_SMEM",
            sub_once(g, "alignas(16) __shared__ union {", "alignas(16) __shared__ struct {"),
        ),
        (
            "M04_SMEM_OVER_CLIFF_EXTRA_BUF",
            "R1_SMEM",
            sub_once(g, "__shared__ float shrink[2][8];", "__shared__ float shrink[2][8];\n    __shared__ float extra[64];"),
        ),
        (
            "M05_MISSING_SMEM_STATIC_ASSERT",
            "R1_SMEM",
            sub_once(g, 'static_assert(sizeof(smem_u) + sizeof(shrink) <= 2540u, "smem cliff");', ""),
        ),
        (
            "M06_DEAD_BRANCH_ATOMIC_ADD",
            "R1_HW_REDLINES",
            sub_once(g, "if (t_pair + 1 >= tokens) return;", "if (t_pair + 1 >= tokens) { atomicAdd(nullptr, 1u); return; }"),
        ),
        (
            "M07_SLC_BARRIER_LEAK",
            "R1_HW_REDLINES",
            sub_once(g, "if (my_empty) {", "__musa_barrier_slc();\n    if (my_empty) {"),
        ),
        (
            "M08_SHFL_DOWN_SMEM_TRAP",
            "R1_HW_REDLINES",
            sub_once(g, "__shfl_xor(d, off, 16)", "__shfl_down(d, off, 16)"),
        ),
        (
            "M09_LMEM_LARGE_LOCAL_ARRAY",
            "R1_HW_REDLINES",
            sub_once(g, "float sum[2]{};", "float sum[2]{};\n    float spill_tmp[32]{};"),
        ),
        (
            "M10_TID_IN_COLD_V_ACCUM",
            "R1_LTID",
            sub_once(g, "unsigned word = sk_v32[ltid >> 2];", "unsigned word = sk_v32[tid >> 2];"),
        ),
        (
            "M11_TID_IN_HOT_V_ACCUM",
            "R1_LTID",
            sub_once(g, "sh_u32[j * 128 + ltid]", "sh_u32[j * 128 + tid]"),
        ),
        (
            "M12_TID_IN_RECORD_WRITEBACK",
            "R1_LTID",
            sub_once(g, "ov_saw_record(my_rec, kh, hh, stride, split) + 2)[ltid]", "ov_saw_record(my_rec, kh, hh, stride, split) + 2)[tid]"),
        ),
        (
            "M13_TID_IN_EMPTY_SPLIT_HDR",
            "R1_LTID",
            sub_once(g, "if (ltid < 8) {", "if (tid < 8) {"),
        ),
        (
            "M14_SYNCTHREADS_IN_DIVERGENT_IF",
            "R2_BARRIER_CONV",
            sub_once(
                g,
                "if (my_act && sub_off < my_cnt) {",
                "if (my_act && sub_off < my_cnt) {\n                    __syncthreads();",
            ),
        ),
        (
            "M15_EARLY_RETURN_MY_EMPTY_BEFORE_BARRIER",
            "R2_BARRIER_CONV",
            sub_once(
                g,
                "const bool my_empty = (tloc == 0) ? empty0 : empty1;",
                "const bool my_empty = (tloc == 0) ? empty0 : empty1;\n    if (my_empty) return;",
            ),
        ),
        (
            "M16_MISSING_HOT_TAIL_WAR_BARRIER",
            "R2_BARRIER_CONV",
            sub_once(
                g,
                "                    ov_saw_accum_v8_f4(acc, wp[0], wp[1], float(vp), float(vp));\n                }\n            }\n            __syncthreads();",
                "                    ov_saw_accum_v8_f4(acc, wp[0], wp[1], float(vp), float(vp));\n                }\n            }",
            ),
        ),
        (
            "M17_SHARED_COLD_END_BUG",
            "R2_UNION_INDEP",
            sub_once(g, "const int cold_end1 = n1 & ~63;", "const int cold_end1 = cold_end0;"),
        ),
        (
            "M18_ENV_DEFAULT_ON_BUG",
            "R3_ENV",
            sub_once(g, "if (!v || !*v) return 0;", "if (!v || !*v) return 1;"),
        ),
        (
            "M19_ENV_PREFIX_MATCH_BUG",
            "R3_ENV",
            sub_once(g, "if (v[0] == '1' && v[1] == '\\0') return 1;", "if (v[0] == '1') return 1;"),
        ),
        (
            "M20_MISSING_CF04_32MP_GATE",
            "R3_GATE",
            sub_once(g, "if (mode != 2 && (kv_heads * skinny_splits * pairs) < 32) {\n        return false;\n    }", ""),
        ),
        (
            "M21_ALLOW_ODD_TOKENS",
            "R3_GATE",
            sub_once(g, "|| (tokens & 1) != 0", ""),
        ),
        (
            "M22_WRONG_GRID_Z_TOKENS_NOT_PAIRS",
            "R3_GATE",
            sub_once(g, "dim3(kv_heads, skinny_splits, pairs)", "dim3(kv_heads, skinny_splits, tokens)"),
        ),
        (
            "M23_BROKEN_DISPATCH_NO_FALLBACK",
            "R3_DISPATCH_COMPAT",
            sub_once(
                g,
                "if (!ov_try_launch_saw4_window2_hot(",
                "ov_try_launch_saw4_window2_hot(",
            ).replace("rec_stride, qr_smem, s)) {", "rec_stride, qr_smem, s); if (false) {"),
        ),
        (
            "M24_SHRINK_NOT_INDEXED_BY_TLOC",
            "R1_LTID",
            sub_once(g, "shrink[tloc][hh]", "shrink[0][hh]"),
        ),
    ]


# =============================================================================
# Part 4: Unit Tests (R2 Exact 0-ULP Simulator + R4 Meta-QA + Live Repo Audit)
# =============================================================================


class TestWaveM10T2NumericalAndBarrierOracle(unittest.TestCase):
    """R2_SIM_EXACT: Strict 0-ULP bit-identity + 256/256 barrier convergence across CCT coordinates."""

    def test_cct_boundary_matrix_zero_ulp_and_merge(self) -> None:
        """Compact table-driven CCT covering Algorithm G causal/cold-hot/empty/multi-pair extremes."""
        # Each row: (case_id, pos, room, tokens, first, whole, splits, kv_heads, verify_all_splits)
        cct_rows = (
            # 1) Crossing cold/hot 64-row boundary: n0=127 (cold_end=64, hot=[64,127)),
            #    n1=128 (cold_end=128, cold=[64,128), hot empty!) — distinct Hot vs Cold tensors!
            ("cold64_127_128_s2",   126, 256, 2, 0, False,  2, 2, True),
            ("cold64_127_128_s8",   126, 256, 2, 0, False,  8, 1, True),
            ("cold64_63_64_s4",      62, 128, 2, 0, False,  4, 1, True),
            ("cold64_191_192_s16",  190, 256, 2, 0, False, 16, 1, True),
            # 2) Single-empty & dual-empty splits: n0=16 (1 tile), n1=17 (2 tiles) across 16 splits
            ("single_empty_16_17",   15,  64, 2, 0, False, 16, 1, True),
            # 3) Extreme n0=0 (all splits empty), n1=1 (only split 3 non-empty)
            ("zero_one_0_1_s4",      -1,  32, 2, 0, False,  4, 1, True),
            # 4) Dual-empty all splits (n0=0, n1=0)
            ("dual_empty_0_0_s4",    -2,  32, 2, 0, False,  4, 1, True),
            # 5) Tile=16 cross + cold/hot cross + single-empty in splits=16: n0=128, n1=129
            ("tile16_128_129_s16",  127, 256, 2, 0, False, 16, 1, True),
            # 6) Disjoint adjacent hot intervals at split=15 (t0 hot=[128,144), t1 hot=[144,145))
            ("mid_tile_144_145_s16", 143, 256, 2, 0, False, 16, 1, True),
            # 7) Multi-pair tokens=4 with non-zero first=2 crossing n=127,128,129,130
            ("tok4_first2_127_130", 124, 256, 4, 2, False,  8, 1, True),
            # 8) whole=True (both tokens share delta = first + tokens)
            ("whole_true_130_s8",   126, 256, 4, 0, True,   8, 1, True),
            # 9) room clamp (n0 == n1 == room even with whole=False)
            ("room_clamp_127_s4",   126, 127, 2, 0, False,  4, 1, True),
            # 10) Production b2_1280 boundary: n0=1280 (80 tiles, all cold), n1=1281 (81 tiles, +1 hot)
            ("prod_b2_1280_1281",  1279, 1344, 2, 0, False, 16, 1, True),
        )

        for idx, (cid, pos, room, tokens, first, whole, splits, kv_heads, _) in enumerate(cct_rows):
            with self.subTest(case=cid):
                fx = make_fixture(
                    seed=1000 + idx,
                    kv_heads=kv_heads,
                    room=room,
                    tokens=tokens,
                    first=first,
                )
                rec_ref = _alloc_rec_buffer(tokens, fx.heads, splits)
                rec_dut = _alloc_rec_buffer(tokens, fx.heads, splits)

                total_barriers = 0
                for kh in range(kv_heads):
                    for sp in range(splits):
                        for t in range(tokens):
                            sim_128t_window_hot_oracle(
                                fx, pos=pos, whole=whole, splits=splits, kh=kh, tok=t, split=sp, rec_buf=rec_ref
                            )
                        for pair_idx in range(tokens >> 1):
                            total_barriers += sim_256t_window2_hot(
                                fx, pos=pos, whole=whole, splits=splits, kh=kh, pair_idx=pair_idx, split=sp, rec_buf=rec_dut
                            )

                # Strict 0-ULP record-by-record bit equality (including empty headers & active payloads)
                stride = splits * K_RECORD
                for t in range(tokens):
                    for kh in range(kv_heads):
                        for sp in range(splits):
                            for hh in range(8):
                                off = _rec_offset(t, fx.heads, kh, hh, stride, sp)
                                # Always compare 2-float header (top, sum)
                                self.assertEqual(
                                    f32_bits(rec_dut[off]),
                                    f32_bits(rec_ref[off]),
                                    f"{cid} header[0] (top) mismatch at t={t},kh={kh},hh={hh},sp={sp}: "
                                    f"dut={rec_dut[off]} ref={rec_ref[off]}",
                                )
                                self.assertEqual(
                                    f32_bits(rec_dut[off + 1]),
                                    f32_bits(rec_ref[off + 1]),
                                    f"{cid} header[1] (sum) mismatch at t={t},kh={kh},hh={hh},sp={sp}: "
                                    f"dut={rec_dut[off + 1]} ref={rec_ref[off + 1]}",
                                )
                                # Active split (sum > 0 or finite top): compare all 256 acc floats at 0-ULP
                                if rec_ref[off + 1] > 0.0:
                                    for d in range(256):
                                        self.assertEqual(
                                            f32_bits(rec_dut[off + 2 + d]),
                                            f32_bits(rec_ref[off + 2 + d]),
                                            f"{cid} acc[{d}] 0-ULP mismatch at t={t},kh={kh},hh={hh},sp={sp}",
                                        )

                # Full end-to-end merge through ov_saw_skinny_merge_window (<4,2> or <1>): strict 0-ULP!
                out_ref = sim_skinny_merge_window(rec_ref, heads=fx.heads, tokens=tokens, splits=splits)
                out_dut = sim_skinny_merge_window(rec_dut, heads=fx.heads, tokens=tokens, splits=splits)
                for t in range(tokens):
                    for h in range(fx.heads):
                        for d in range(256):
                            self.assertEqual(
                                f32_bits(out_dut[t][h][d]),
                                f32_bits(out_ref[t][h][d]),
                                f"{cid} merged output 0-ULP mismatch at t={t},h={h},d={d}",
                            )

                if cid != "dual_empty_0_0_s4":
                    self.assertGreater(total_barriers, 0, f"{cid} expected convergent barriers executed")

    def test_constructive_failure_witnesses(self) -> None:
        """Prove each canonical 256T bug quantitatively breaks barrier convergence, bounds, or 0-ULP."""
        # 1) early_ret_my_empty -> barrier deadlock on single-empty split (n0=16, n1=17, splits=16, sp=15)
        fx_se = make_fixture(seed=42, kv_heads=1, room=64, tokens=2)
        rec = _alloc_rec_buffer(2, fx_se.heads, 16)
        with self.assertRaises(BarrierDeadlockError):
            # Find the split where empty0 != empty1
            for sp in range(16):
                sim_256t_window2_hot(
                    fx_se, pos=15, whole=False, splits=16, kh=0, pair_idx=0, split=sp,
                    rec_buf=rec, inject_bug="early_ret_my_empty",
                )

        # 2) tid_in_cold_v -> OOB SMEM read on cold segment
        fx_cold = make_fixture(seed=43, kv_heads=1, room=128, tokens=2)
        with self.assertRaises(SmemBoundsError):
            sim_256t_window2_hot(
                fx_cold, pos=126, whole=False, splits=2, kh=0, pair_idx=0, split=0,
                rec_buf=_alloc_rec_buffer(2, fx_cold.heads, 2), inject_bug="tid_in_cold_v",
            )

        # 3) tid_in_hot_v -> OOB SMEM read on hot segment (j=3 -> 3*128 + tid(>=128) >= 512)
        fx_hot = make_fixture(seed=44, kv_heads=1, room=64, tokens=2)
        with self.assertRaises(SmemBoundsError):
            sim_256t_window2_hot(
                fx_hot, pos=30, whole=False, splits=2, kh=0, pair_idx=0, split=0,
                rec_buf=_alloc_rec_buffer(2, fx_hot.heads, 2), inject_bug="tid_in_hot_v",
            )

        # 4) tid_in_rec_write -> OOB record writeback for tloc=1
        with self.assertRaises(SmemBoundsError):
            sim_256t_window2_hot(
                fx_hot, pos=30, whole=False, splits=2, kh=0, pair_idx=0, split=0,
                rec_buf=_alloc_rec_buffer(2, fx_hot.heads, 2), inject_bug="tid_in_rec_write",
            )

        # 5) tid_in_empty_hdr -> leaves tloc=1 header unwritten (NaN poison survives!)
        rec_eh = _alloc_rec_buffer(2, fx_hot.heads, 4)
        sim_256t_window2_hot(
            fx_hot, pos=-2, whole=False, splits=4, kh=0, pair_idx=0, split=0,
            rec_buf=rec_eh, inject_bug="tid_in_empty_hdr",
        )
        t1_off = _rec_offset(1, fx_hot.heads, 0, 0, 4 * K_RECORD, 0)
        self.assertTrue(
            math.isnan(rec_eh[t1_off]),
            "tid_in_empty_hdr witness must leave tloc=1 header unwritten (NaN)",
        )

        # 6) shared_cold_end -> breaks 0-ULP on n0=127, n1=128 split=1!
        fx_ch = make_fixture(seed=45, kv_heads=1, room=256, tokens=2)
        ref_ch = _alloc_rec_buffer(2, fx_ch.heads, 2)
        bug_ch = _alloc_rec_buffer(2, fx_ch.heads, 2)
        for t in (0, 1):
            sim_128t_window_hot_oracle(
                fx_ch, pos=126, whole=False, splits=2, kh=0, tok=t, split=1, rec_buf=ref_ch
            )
        sim_256t_window2_hot(
            fx_ch, pos=126, whole=False, splits=2, kh=0, pair_idx=0, split=1,
            rec_buf=bug_ch, inject_bug="shared_cold_end",
        )
        t1_off = _rec_offset(1, fx_ch.heads, 0, 0, 2 * K_RECORD, 1)
        self.assertNotEqual(
            f32_bits(bug_ch[t1_off]),
            f32_bits(ref_ch[t1_off]),
            "shared_cold_end witness must diverge from 0-ULP oracle at n0=127, n1=128",
        )


class TestWaveM10T2MetaQA(unittest.TestCase):
    """R4_META_QA: 0 false positives on 2 heterogeneous Goldens + 100% kill rate on 25 mutants."""

    def test_heterogeneous_goldens_zero_false_positives(self) -> None:
        for name, src in (("GoldenStyleA", GOLDEN_STYLE_A), ("GoldenStyleB", GOLDEN_STYLE_B)):
            with self.subTest(golden=name):
                res = audit_source(src)
                failing = {k: v for k, v in res.items() if v}
                self.assertEqual(failing, {}, f"{name} produced false-positive violations: {failing}")

    def test_all_targeted_mutants_killed_by_exact_rule(self) -> None:
        mutants = _build_mutants()
        self.assertGreaterEqual(len(mutants), 16)
        for mid, expected_rule, msrc in mutants:
            with self.subTest(mutant=mid, expected_rule=expected_rule):
                res = audit_source(msrc)
                self.assertTrue(
                    bool(res[expected_rule]),
                    f"Mutant {mid} ESCAPED expected rule {expected_rule}! Full audit={res}",
                )


class TestLiveRepoWaveM10T2Contract(unittest.TestCase):
    """Live audit against `features/turboquant-kv/src/attention_overhaul.hip`."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = OVERHAUL_HIP.read_text(encoding="utf-8")
        cls.audit = audit_source(cls.src)

    def test_r1_guard_and_launch_bounds(self) -> None:
        self.assertEqual(self.audit["R1_GUARD"], [], f"R1_GUARD violations: {self.audit['R1_GUARD']}")

    def test_r1_smem_under_3kb_cliff(self) -> None:
        self.assertEqual(self.audit["R1_SMEM"], [], f"R1_SMEM violations: {self.audit['R1_SMEM']}")
        # Double-check exact byte total <= 2,540 B (expected 2,368 B)
        k_fn = extract_function(strip_comments(self.src), "ov_saw_skinny_window2_hot")
        self.assertIsNotNone(k_fn)
        smem_bytes, breakdown, has_union = compute_static_smem(k_fn.body)
        self.assertTrue(has_union)
        self.assertLessEqual(smem_bytes, 2540, f"SMEM {smem_bytes} B > 2540 B ({breakdown})")
        self.assertLessEqual(smem_bytes + 532, 3072, f"ELF SMEM estimate {smem_bytes + 532} B > 3072 B")

    def test_r1_hardware_redlines(self) -> None:
        self.assertEqual(
            self.audit["R1_HW_REDLINES"], [], f"R1_HW_REDLINES violations: {self.audit['R1_HW_REDLINES']}"
        )

    def test_r1_ltid_vs_tid_discipline(self) -> None:
        self.assertEqual(self.audit["R1_LTID"], [], f"R1_LTID violations: {self.audit['R1_LTID']}")

    def test_r2_barrier_convergence_and_single_empty_protocol(self) -> None:
        self.assertEqual(
            self.audit["R2_BARRIER_CONV"], [], f"R2_BARRIER_CONV violations: {self.audit['R2_BARRIER_CONV']}"
        )

    def test_r2_union_and_independent_boundaries(self) -> None:
        self.assertEqual(
            self.audit["R2_UNION_INDEP"], [], f"R2_UNION_INDEP violations: {self.audit['R2_UNION_INDEP']}"
        )

    def test_r3_env_parser_contract(self) -> None:
        self.assertEqual(self.audit["R3_ENV"], [], f"R3_ENV violations: {self.audit['R3_ENV']}")

    def test_r3_admission_gate_and_cf04_matrix(self) -> None:
        self.assertEqual(self.audit["R3_GATE"], [], f"R3_GATE violations: {self.audit['R3_GATE']}")

    def test_r3_dispatch_placement_and_legacy_compat(self) -> None:
        self.assertEqual(
            self.audit["R3_DISPATCH_COMPAT"],
            [],
            f"R3_DISPATCH_COMPAT violations: {self.audit['R3_DISPATCH_COMPAT']}",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
