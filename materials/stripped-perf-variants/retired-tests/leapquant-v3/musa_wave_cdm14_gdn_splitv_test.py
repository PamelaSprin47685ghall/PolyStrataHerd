#!/usr/bin/env python3
"""Wave CDM-14 Adversarial TDD RED & CCT Test Suite:
30L GDN Raw-FP16 Split-V=2/4 SMEM `s_args` Parking + `FIXED_ROWS=2` + `APPLY_GATE=true`.

Ordered Requirement Contract (precedence preserved, N = 6):
  Q1 [KERNEL_TEMPLATE_AND_STATIC_ASSERT]:
     `leap_q4_gdn_fp16_splitv_scaled_musa_kernel` in `features/leapquant-v3/src/gdn_leap.hip`
     MUST declare 4 template parameters:
       `template <int V_SPLITS, int BLOCK_T, bool APPLY_GATE = true, int FIXED_ROWS = 0>`
     with `static_assert` restricting `(V_SPLITS, BLOCK_T)` to `(2, 512) | (4, 256)` and
     `FIXED_ROWS` to `{0, 2}`, while preserving `__launch_bounds__(BLOCK_T, BLOCK_T == 256 ? 4 : 2)`.
  Q2 [SMEM_S_ARGS_VOLATILE_BARRIER]:
     The kernel MUST park pointers & loop-invariant arguments in a read-only `__shared__`
     struct `s_args`, initialize it under `tid == 0`, immediately execute an unconditional
     convergent `__syncthreads()` before loop entry, and read via `const __volatile__`
     (or `const volatile`) reference to block LLVM LICM VGPR bloat. Static SMEM MUST stay
     strictly <= 2,200 B (V2) / <= 2,000 B (V4) (and <= 2,500 B overall, safely below mp_21's
     3,072 B 4-Cluster cliff). Strictly 0 `atomic*`, 0 `__shfl_down_sync`, 0 divergent barriers.
  Q3 [FIXED_ROWS_LOOP_AND_LAUNCHER_ROUTING]:
     The kernel's row loop MUST bind `FIXED_ROWS` when `FIXED_ROWS > 0` (else runtime `rows`
     from `s_args`) with `#pragma unroll 1`. Launcher
     `leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN` MUST route ONLY `rows == 2` to
     `FIXED_ROWS = 2` and strictly route `rows in {1, 3, 4}` to `FIXED_ROWS = 0`, across all
     `(v_splits in {2, 4}) x (apply_gate in {false, true})` combinations (verified via real
     `g++ -std=c++17` compiled execution of the extracted launcher!).
  Q4 [UNGATED_SS_OUT_BEFORE_GATE_AND_MATH_ORDER]:
     Within each row iteration, warp sum-of-squares `ss_out[(t * v_heads + h) * 4 + seg]`
     MUST be computed from UNGATED `o_val = s_out[tid]` BEFORE `if constexpr (APPLY_GATE)`
     applies `o_norm[v0 + tid] * dev_output_gate(z, output_sigmoid)` to `out[out_idx]`.
     Both `snap_state` and final `sp[g]/sp[8+g]` writeback MUST be preserved.
  Q5 [SEAMS_ENV_FAIL_CLOSED_AND_WO_DEFAULT_OFF]:
     In `features/leapquant-v3/src/seams_qwen4.cpp`:
     - `HERD_MUSA_GDN_VSPLIT_WO` MUST remain default OFF (`0`), accepting only exact `"2"->2`
       and `"4"->4` (all other values -> `0`).
     - New fail-closed helper `musa_gdn_vsplit_gate_in_splitv_enabled()` MUST parse
       `HERD_MUSA_GDN_VSPLIT_GATE_IN_SPLITV`: `unset`/`""`/`"1"` -> `true` (default ON),
       `"0"` -> `false`, any other value -> diagnostic to `stderr` + `std::abort()`.
     Both helpers are extracted from live source and verified via real `g++ -std=c++17`
     subprocess CCT execution (one fresh subprocess per env witness).
  Q6 [SEAMS_GATE_IN_SPLITV_DISPATCH_LINKAGE]:
     In `seams_qwen4.cpp`'s `vsplit_wo > 0` dispatch block:
       `gate_in_splitv = musa_gdn_vsplit_gate_in_splitv_enabled();`
       `use_exact_gate = !gate_in_splitv && (resolve_u4_dense_gdn_scale_gate_decode() != nullptr);`
     When `gate_in_splitv == true`, `use_exact_gate` MUST be `false` (passing non-null
     `e->qkv_gate_` & `b.o_norm` to trigger `APPLY_GATE=true` and calling lightweight
     `musa_gdn_vsplit_wo_decode`); when `gate_in_splitv == false`, legacy `use_exact_gate`
     behavior is restored.

Algorithm G CCT Axes (coordinates for numerical oracle & launcher/env matrices):
  Axis A: v_splits       in {2, 4}
  Axis B: rows           in {1, 2, 3, 4}
  Axis C: apply_gate     in {False, True}
  Axis D: output_sigmoid in {False (SiLU), True (Sigmoid)}
  Axis E: input_regime   in {normal, zero_vector, negative_large_z, high_dr, tiny_eps, mixed_signed_norm}
  Axis F: snap_bits      in {0x0, 0x1, 0x5, 0xF}

Standalone run:
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
      features/leapquant-v3/tests/musa_wave_cdm14_gdn_splitv_test.py
"""

from __future__ import annotations

import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
GDN_HIP = ROOT / "features/leapquant-v3/src/gdn_leap.hip"
SEAMS_CPP = ROOT / "features/leapquant-v3/src/seams_qwen4.cpp"

KERNEL_NAME = "leap_q4_gdn_fp16_splitv_scaled_musa_kernel"
LAUNCHER_NAME = "leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN"
GATE_ENV_FN = "musa_gdn_vsplit_gate_in_splitv_enabled"
WO_ENV_FN = "musa_gdn_vsplit_wo_mode"


# ---------------------------------------------------------------------------
# 1. C++ Lexical, Preprocessor & AST-light Parsing Helpers
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    """Strip C/C++ comments while preserving string & char literals verbatim."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == '"':
            j = i + 1
            while j < n:
                if src[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if src[j] == '"':
                    j += 1
                    break
                j += 1
            out.append(src[i:j])
            i = j
        elif ch == "'":
            j = i + 1
            while j < n:
                if src[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if src[j] == "'":
                    j += 1
                    break
                j += 1
            out.append(src[i:j])
            i = j
        elif ch == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i + 2)
            if j < 0:
                break
            out.append("\n")
            i = j + 1
        elif ch == "/" and i + 1 < n and src[i + 1] == "*":
            j = src.find("*/", i + 2)
            if j < 0:
                break
            out.append("\n" * src[i : j + 2].count("\n"))
            i = j + 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _eval_pp_cond(expr: str, macros: Dict[str, int]) -> Optional[bool]:
    s = expr.strip()

    def repl_def(m: re.Match) -> str:
        name = m.group(1) or m.group(2)
        if name in macros:
            return "1" if macros[name] else "0"
        return f"__UNK_{name}__"

    s = re.sub(r"defined\s*\(\s*(\w+)\s*\)|defined\s+(\w+)", repl_def, s)
    for k, v in macros.items():
        s = re.sub(rf"\b{re.escape(k)}\b", str(v), s)
    if "__UNK_" in s:
        if "&&" in s and "||" not in s:
            parts = [_eval_pp_cond(p, macros) for p in expr.split("&&")]
            return False if any(p is False for p in parts) else None
        if "||" in s and "&&" not in s:
            parts = [_eval_pp_cond(p, macros) for p in expr.split("||")]
            return True if any(p is True for p in parts) else None
        return None
    py_expr = re.sub(r"!(?!=)", " not ", s.replace("&&", " and ").replace("||", " or "))
    try:
        return bool(eval(py_expr, {"__builtins__": {}}, {}))
    except Exception:
        return None


def eval_preprocessor(src: str, macros: Dict[str, int]) -> str:
    """Keep active branches for `macros` (e.g. __MUSA_BUILD__=1); preserve unknown branches."""
    stack: List[Tuple[bool, bool, bool, bool]] = []
    out: List[str] = []
    for line in src.splitlines(keepends=True):
        st = line.lstrip()
        if st.startswith("#"):
            m = re.match(r"#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", st)
            if m:
                kw, arg = m.group(1), m.group(2).strip()
                p_act = stack[-1][1] if stack else True
                if kw == "if":
                    val = _eval_pp_cond(arg, macros)
                    if val is None:
                        stack.append((p_act, p_act, False, False))
                    else:
                        stack.append((p_act, p_act and val, val, True))
                elif kw == "ifdef":
                    name = arg.split()[0] if arg else ""
                    if name in macros:
                        val = bool(macros[name])
                        stack.append((p_act, p_act and val, val, True))
                    else:
                        stack.append((p_act, p_act, False, False))
                elif kw == "ifndef":
                    name = arg.split()[0] if arg else ""
                    if name in macros:
                        val = not bool(macros[name])
                        stack.append((p_act, p_act and val, val, True))
                    else:
                        stack.append((p_act, p_act, False, False))
                elif kw == "elif" and stack:
                    pa, _, taken, known = stack.pop()
                    val = _eval_pp_cond(arg, macros)
                    if not known or val is None:
                        stack.append((pa, pa and not taken, taken, False))
                    else:
                        take = (not taken) and val
                        stack.append((pa, pa and take, taken or val, True))
                elif kw == "else" and stack:
                    pa, _, taken, known = stack.pop()
                    if known:
                        stack.append((pa, pa and not taken, True, True))
                    else:
                        stack.append((pa, pa, True, False))
                elif kw == "endif" and stack:
                    stack.pop()
                out.append("\n")
                continue
        active = stack[-1][1] if stack else True
        out.append(line if active else "\n")
    return "".join(out)


def find_matching(text: str, pos: int, open_ch: str, close_ch: str) -> int:
    """Find matching closing delimiter ignoring string/char literals."""
    depth = 0
    i = pos
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == q:
                    break
                i += 1
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


@dataclass(frozen=True)
class FuncDef:
    name: str
    template_header: str
    full_header: str
    params: str
    body: str
    start: int
    end: int


def extract_function_def(src: str, func_name: str) -> Optional[FuncDef]:
    """Extract C++ function (or template function) definition by exact name."""
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(src):
        before = src[max(0, m.start() - 160) : m.start()]
        tail = before.rstrip()
        if tail.endswith((".", "->", "=", "(", ",", "?", ":", "!", "+", "-", "/", "|", "<")):
            continue
        if re.search(r"\b(return|if|while|for|switch|else|case|sizeof|decltype|catch)\s*$", tail):
            continue
        if not re.search(r"(\w|>|\*|&|\))\s*$", tail):
            continue
        open_p = m.end() - 1
        close_p = find_matching(src, open_p, "(", ")")
        if close_p < 0:
            continue
        # Scan qualifiers (const, noexcept, etc.) until '{' or ';'
        k = close_p + 1
        while k < len(src) and src[k] not in "{;":
            k += 1
        if k >= len(src) or src[k] != "{":
            continue
        close_b = find_matching(src, k, "{", "}")
        if close_b < 0:
            continue
        # Walk backwards to find start of declaration (including template<...>)
        scan_lo = max(0, m.start() - 500)
        prefix_chunk = src[scan_lo : m.start()]
        # Find previous statement/block terminator `;`, `}`, or `{` outside angle/paren
        decl_start = scan_lo
        for sep_idx in range(len(prefix_chunk) - 1, -1, -1):
            if prefix_chunk[sep_idx] in ";{}":
                decl_start = scan_lo + sep_idx + 1
                break
        header = src[decl_start : k].strip()
        tpl_hdr = ""
        mt = re.search(r"\btemplate\s*<", header)
        if mt:
            ang_open = header.find("<", mt.start())
            ang_close = find_matching(header, ang_open, "<", ">")
            if ang_close > ang_open:
                tpl_hdr = header[mt.start() : ang_close + 1]
        return FuncDef(
            name=func_name,
            template_header=tpl_hdr,
            full_header=header,
            params=src[open_p + 1 : close_p],
            body=src[k + 1 : close_b],
            start=decl_start,
            end=close_b + 1,
        )
    return None


def split_top_level_csv(text: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in text:
        if ch in "(<[":
            depth += 1
        elif ch in ")>]":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return [p for p in parts if p]


# ---------------------------------------------------------------------------
# 2. Static SMEM Estimator & Convergent Barrier Analyzer (Q2)
# ---------------------------------------------------------------------------

_LP64_TYPES: Dict[str, Tuple[int, int]] = {
    "uint64_t": (8, 8),
    "int64_t": (8, 8),
    "std::uint64_t": (8, 8),
    "std::int64_t": (8, 8),
    "size_t": (8, 8),
    "std::size_t": (8, 8),
    "uintptr_t": (8, 8),
    "std::uintptr_t": (8, 8),
    "double": (8, 8),
    "unsigned long long": (8, 8),
    "long long": (8, 8),
    "uint4": (16, 16),
    "float4": (16, 16),
    "float2": (8, 8),
    "uint2": (8, 8),
    "float": (4, 4),
    "int": (4, 4),
    "unsigned": (4, 4),
    "unsigned int": (4, 4),
    "uint32_t": (4, 4),
    "int32_t": (4, 4),
    "std::uint32_t": (4, 4),
    "std::int32_t": (4, 4),
    "uint16_t": (2, 2),
    "int16_t": (2, 2),
    "std::uint16_t": (2, 2),
    "__half": (2, 2),
    "uint8_t": (1, 1),
    "int8_t": (1, 1),
    "std::uint8_t": (1, 1),
    "bool": (1, 1),
    "char": (1, 1),
}


def _eval_dim_expr(expr: str, v_splits: int) -> Optional[int]:
    s = expr.strip()
    env = {
        "kHeadDim": 128,
        "V_SPLITS": v_splits,
        "kRowsPerCta": 128 // v_splits,
        "BLOCK_T": 512 if v_splits == 2 else 256,
    }
    for k, v in env.items():
        s = re.sub(rf"\b{k}\b", str(v), s)
    s = s.replace("/", "//")
    if not re.fullmatch(r"[0-9+\-*()\s/]+", s):
        return None
    try:
        return int(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return None


def _type_size_align(type_str: str) -> Tuple[int, int]:
    t = re.sub(r"\b(const|volatile|__volatile__|__restrict__|restrict)\b", "", type_str).strip()
    if "*" in t:
        return (8, 8)
    t = re.sub(r"\s+", " ", t)
    if t in _LP64_TYPES:
        return _LP64_TYPES[t]
    return (8, 8)


def _struct_size_bytes(struct_body: str, v_splits: int) -> int:
    offset = 0
    max_align = 1
    for raw_stmt in struct_body.split(";"):
        stmt = raw_stmt.strip()
        if not stmt:
            continue
        # Handle comma-separated declarators e.g. `uint64_t qkv, decay, share;`
        m_head = re.match(
            r"^((?:(?:const|volatile|__volatile__|unsigned|signed|long|short)\s+)*"
            r"(?:std::)?[A-Za-z_]\w*(?:\s*\*)*)\s+(.+)$",
            stmt,
        )
        if not m_head:
            continue
        base_type = m_head.group(1).strip()
        decls = split_top_level_csv(m_head.group(2))
        for d in decls:
            d = d.strip()
            if not d:
                continue
            ptr_in_decl = "*" in d.split("[")[0]
            sz, al = (8, 8) if ptr_in_decl else _type_size_align(base_type)
            count = 1
            for bm in re.finditer(r"\[([^\]]+)\]", d):
                dim = _eval_dim_expr(bm.group(1), v_splits)
                if dim is not None:
                    count *= dim
            max_align = max(max_align, al)
            offset = ((offset + al - 1) // al) * al + sz * count
    return ((offset + max_align - 1) // max_align) * max_align


def estimate_kernel_smem_bytes(kernel_body: str, v_splits: int) -> Tuple[int, List[str]]:
    """Estimate total static __shared__ bytes inside kernel_body for V_SPLITS."""
    # Collect named struct definitions inside the kernel body first
    named_structs: Dict[str, int] = {}
    for ms in re.finditer(r"\bstruct\s+([A-Za-z_]\w*)\s*\{", kernel_body):
        brace_open = ms.end() - 1
        brace_close = find_matching(kernel_body, brace_open, "{", "}")
        if brace_close > brace_open:
            named_structs[ms.group(1)] = _struct_size_bytes(
                kernel_body[brace_open + 1 : brace_close], v_splits
            )

    total = 0
    details: List[str] = []
    pos = 0
    while True:
        m = re.search(r"\b__shared__\b", kernel_body[pos:])
        if not m:
            break
        idx = pos + m.end()
        rest = kernel_body[idx:].lstrip()
        lead_ws = len(kernel_body[idx:]) - len(rest)
        cur = idx + lead_ws
        if rest.startswith("struct") and re.match(r"struct(?:\s+[A-Za-z_]\w*)?\s*\{", rest):
            brace_open = kernel_body.find("{", cur)
            brace_close = find_matching(kernel_body, brace_open, "{", "}")
            semi = kernel_body.find(";", brace_close)
            s_sz = _struct_size_bytes(kernel_body[brace_open + 1 : brace_close], v_splits)
            var_name = kernel_body[brace_close + 1 : semi].strip() if semi > brace_close else "anon_struct"
            total += s_sz
            details.append(f"struct {var_name}={s_sz}B")
            pos = (semi + 1) if semi > brace_close else (brace_close + 1)
            continue
        semi = kernel_body.find(";", cur)
        if semi < 0:
            break
        decl = kernel_body[cur:semi].strip()
        # Check named struct variable: e.g. `SplitVArgs s_args`
        m_named = re.match(r"^(?:struct\s+)?([A-Za-z_]\w*)\s+([A-Za-z_]\w*)$", decl)
        if m_named and m_named.group(1) in named_structs:
            s_sz = named_structs[m_named.group(1)]
            total += s_sz
            details.append(f"{m_named.group(1)} {m_named.group(2)}={s_sz}B")
            pos = semi + 1
            continue
        # Array or scalar shared declaration
        m_arr = re.match(
            r"^((?:(?:unsigned|signed|long|short)\s+)*(?:std::)?[A-Za-z_]\w*(?:\s*\*)*)\s+"
            r"([A-Za-z_]\w*)((?:\s*\[[^\]]+\])*)$",
            decl,
        )
        if m_arr:
            sz, _ = _type_size_align(m_arr.group(1))
            count = 1
            for bm in re.finditer(r"\[([^\]]+)\]", m_arr.group(3)):
                dim = _eval_dim_expr(bm.group(1), v_splits)
                if dim is not None:
                    count *= dim
            b = sz * count
            total += b
            details.append(f"{m_arr.group(2)}={b}B")
        pos = semi + 1
    return total, details


def find_divergent_syncthreads(body: str) -> List[str]:
    """Detect any `__syncthreads()` nested inside a thread-dependent `if (...)` guard."""
    errs: List[str] = []
    # Track stack of (block_kind, condition_text)
    stack: List[Tuple[str, str]] = []
    i = 0
    n = len(body)
    thread_dep_pat = re.compile(r"\b(tid|threadIdx|local_r|g|row|lane|warp)\b")
    while i < n:
        ch = body[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if body[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if body[i] == q:
                    break
                i += 1
            i += 1
            continue
        # Check `if (...)` (non-constexpr)
        if body.startswith("if", i) and (i == 0 or not (body[i - 1].isalnum() or body[i - 1] == "_")):
            m_if = re.match(r"if\b(\s+constexpr)?\s*\(", body[i:])
            if m_if:
                is_ce = bool(m_if.group(1))
                p_open = i + m_if.end() - 1
                p_close = find_matching(body, p_open, "(", ")")
                if p_close > p_open:
                    cond = body[p_open + 1 : p_close]
                    # Look ahead past whitespace for '{' vs single statement
                    j = p_close + 1
                    while j < n and body[j].isspace():
                        j += 1
                    if j < n and body[j] == "{":
                        stack.append(("if_ce" if is_ce else "if", cond))
                        i = j + 1
                        continue
                    else:
                        # Single-statement `if (cond) __syncthreads();`
                        semi = body.find(";", j)
                        stmt = body[j:semi] if semi > j else ""
                        if not is_ce and "__syncthreads" in stmt and thread_dep_pat.search(cond):
                            errs.append(f"single-stmt `if ({cond.strip()}) {stmt.strip()}`")
                        i = (semi + 1) if semi > j else (p_close + 1)
                        continue
        if ch == "{":
            stack.append(("block", ""))
            i += 1
            continue
        if ch == "}":
            if stack:
                stack.pop()
            i += 1
            continue
        if body.startswith("__syncthreads", i):
            for kind, cond in stack:
                if kind == "if" and thread_dep_pat.search(cond):
                    errs.append(f"`__syncthreads()` inside thread-dependent `if ({cond.strip()})`")
                    break
            i += len("__syncthreads")
            continue
        i += 1
    return errs


# ---------------------------------------------------------------------------
# 3. Structural Audits for R1 (`gdn_leap.hip`) & R2 (`seams_qwen4.cpp`)
# ---------------------------------------------------------------------------

def audit_gdn_leap_r1(gdn_src: str) -> List[str]:
    """Audit Q1..Q4 on `gdn_leap.hip` under __MUSA_BUILD__=1."""
    errs: List[str] = []
    clean = strip_comments(gdn_src)
    musa = eval_preprocessor(clean, {"__MUSA_BUILD__": 1})

    kdef = extract_function_def(musa, KERNEL_NAME)
    if kdef is None:
        return [f"Q1_KERNEL_MISSING: `{KERNEL_NAME}` not found under __MUSA_BUILD__"]

    # Q1: 4 template parameters + static_asserts + __launch_bounds__
    if not kdef.template_header:
        errs.append(f"Q1_TEMPLATE_MISSING: `{KERNEL_NAME}` lacks template header")
    else:
        inner = kdef.template_header[kdef.template_header.find("<") + 1 : kdef.template_header.rfind(">")]
        tparams = split_top_level_csv(inner)
        if len(tparams) != 4:
            errs.append(f"Q1_TEMPLATE_ARITY: expected 4 template params, got {len(tparams)}: {tparams}")
        else:
            if not re.search(r"\bint\s+V_SPLITS\b", tparams[0]):
                errs.append(f"Q1_TPL_P0: expected `int V_SPLITS`, got `{tparams[0]}`")
            if not re.search(r"\bint\s+BLOCK_T\b", tparams[1]):
                errs.append(f"Q1_TPL_P1: expected `int BLOCK_T`, got `{tparams[1]}`")
            if not re.search(r"\bbool\s+APPLY_GATE\s*=\s*true\b", tparams[2]):
                errs.append(f"Q1_TPL_P2: expected `bool APPLY_GATE = true`, got `{tparams[2]}`")
            if not re.search(r"\bint\s+FIXED_ROWS\s*=\s*0\b", tparams[3]):
                errs.append(f"Q1_TPL_P3: expected `int FIXED_ROWS = 0`, got `{tparams[3]}`")

    if not re.search(r"__launch_bounds__\s*\(\s*BLOCK_T\s*,\s*BLOCK_T\s*==\s*256\s*\?\s*4\s*:\s*2\s*\)", kdef.full_header):
        errs.append("Q1_LAUNCH_BOUNDS: missing `__launch_bounds__(BLOCK_T, BLOCK_T == 256 ? 4 : 2)`")

    has_fixed_assert = bool(
        re.search(
            r"static_assert\s*\([^;]*FIXED_ROWS\s*==\s*0[^;]*FIXED_ROWS\s*==\s*2",
            kdef.body,
            re.S,
        )
        or re.search(
            r"static_assert\s*\([^;]*FIXED_ROWS\s*==\s*2[^;]*FIXED_ROWS\s*==\s*0",
            kdef.body,
            re.S,
        )
    )
    if not has_fixed_assert:
        errs.append("Q1_FIXED_ROWS_STATIC_ASSERT: missing `static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2, ...)`")

    # Q2: __shared__ s_args + tid == 0 init + immediate convergent __syncthreads() + const __volatile__ read
    has_s_args_decl = bool(
        re.search(r"\b__shared__\s+struct(?:\s+\w+)?\s*\{.*?\}\s*s_args\s*;", kdef.body, re.S)
        or re.search(r"\b__shared__\s+(?:struct\s+)?\w+\s+s_args\s*;", kdef.body)
    )
    if not has_s_args_decl:
        errs.append("Q2_S_ARGS_MISSING: missing `__shared__` struct `s_args` for argument parking")

    has_volatile_ref = bool(
        re.search(
            r"\bconst\s+(?:__volatile__|volatile)\s+[\w:<>\s]+&\s*(\w+)\s*=\s*s_args\s*;",
            kdef.body,
        )
    )
    if not has_volatile_ref:
        errs.append("Q2_VOLATILE_REF_MISSING: missing `const __volatile__ auto& sa = s_args;` barrier against LICM")

    # Verify `tid == 0` initializes `s_args` and is followed by convergent `__syncthreads()` BEFORE the row loop
    m_loop = re.search(r"\bfor\s*\(\s*int\s+t\s*=\s*0\s*;", kdef.body)
    pre_loop = kdef.body[: m_loop.start()] if m_loop else kdef.body
    m_tid0_init = re.search(r"if\s*\(\s*tid\s*==\s*0\s*\)\s*\{", pre_loop)
    if not m_tid0_init:
        errs.append("Q2_TID0_INIT_MISSING: missing `if (tid == 0) { ... }` initialization of `s_args` before loop")
    else:
        open_b = m_tid0_init.end() - 1
        close_b = find_matching(pre_loop, open_b, "{", "}")
        init_body = pre_loop[open_b + 1 : close_b] if close_b > open_b else ""
        if "s_args." not in init_body:
            errs.append("Q2_TID0_NO_S_ARGS_WRITE: `if (tid == 0)` block does not populate `s_args.*`")
        after_init = pre_loop[close_b + 1 :] if close_b > open_b else ""
        if "__syncthreads()" not in after_init:
            errs.append("Q2_S_ARGS_BARRIER_MISSING: missing convergent `__syncthreads()` after `s_args` init before loop")

    div_errs = find_divergent_syncthreads(kdef.body)
    for d in div_errs:
        errs.append(f"Q2_DIVERGENT_BARRIER: {d}")

    # Forbidden instructions / primitives
    if re.search(r"\b__shfl_down(?:_sync)?\b", kdef.body):
        errs.append("Q2_FORBID_SHFL_DOWN: `__shfl_down_sync` is forbidden on mp_21 (use `__shfl_xor_sync`)")
    if re.search(r"\batomic[A-Z]\w*\b|\b__musa_barrier_slc\b|\b__threadfence\b", kdef.body):
        errs.append("Q2_FORBID_ATOMIC_OR_FENCE: Split-V kernel must have 0 atomics and 0 SLC/thread fences")

    # Static SMEM budgets (V2 <= 2200 B, V4 <= 2000 B, overall <= 2500 B)
    smem_v2, det_v2 = estimate_kernel_smem_bytes(kdef.body, 2)
    smem_v4, det_v4 = estimate_kernel_smem_bytes(kdef.body, 4)
    if smem_v2 > 2200 or smem_v2 > 2500:
        errs.append(f"Q2_SMEM_V2_EXCEEDED: estimated V2 static SMEM {smem_v2} B > 2200 B ({det_v2})")
    if smem_v4 > 2000 or smem_v4 > 2500:
        errs.append(f"Q2_SMEM_V4_EXCEEDED: estimated V4 static SMEM {smem_v4} B > 2000 B ({det_v4})")

    # Q3: FIXED_ROWS loop bound + #pragma unroll 1
    if not m_loop:
        errs.append("Q3_ROW_LOOP_MISSING: missing `for (int t = 0; ...)` row loop")
    else:
        loop_hdr_end = kdef.body.find(")", m_loop.start())
        loop_hdr = kdef.body[m_loop.start() : loop_hdr_end + 1] if loop_hdr_end > 0 else ""
        bound_uses_fixed = bool(
            re.search(r"\(?\s*FIXED_ROWS\s*>\s*0\s*\)?\s*\?\s*FIXED_ROWS\s*:", kdef.body)
            or re.search(r"if\s+constexpr\s*\(\s*FIXED_ROWS\s*>\s*0\s*\)", kdef.body)
        )
        if not bound_uses_fixed:
            errs.append("Q3_FIXED_ROWS_UNUSED: kernel never binds row loop upper bound using `FIXED_ROWS`")
        # Make sure the loop condition does not bypass the FIXED_ROWS bound by writing `t < rows` or `t < sa.rows`
        if re.search(r";\s*t\s*<\s*(?:sa\.|s_args\.)?rows\s*;", loop_hdr):
            errs.append(f"Q3_LOOP_BYPASSES_FIXED_ROWS: row loop `{loop_hdr}` uses runtime `rows` directly instead of `FIXED_ROWS`-specialized bound")
        pre_unroll_win = kdef.body[max(0, m_loop.start() - 120) : m_loop.start()]
        if not re.search(r"#\s*pragma\s+unroll\s+1\b", pre_unroll_win):
            errs.append("Q3_UNROLL1_MISSING: missing `#pragma unroll 1` immediately before row loop")

    # Q4: Ungated ss_out BEFORE APPLY_GATE multiplication + seg formula + state/snap preservation
    krows_blocks: List[str] = []
    for mk in re.finditer(r"if\s*\(\s*tid\s*<\s*kRowsPerCta\s*\)\s*\{", kdef.body):
        ob_open = mk.end() - 1
        ob_close = find_matching(kdef.body, ob_open, "{", "}")
        if ob_close > ob_open:
            krows_blocks.append(kdef.body[ob_open + 1 : ob_close])
    if not krows_blocks:
        errs.append("Q4_OUTPUT_BLOCK_MISSING: missing `if (tid < kRowsPerCta)` epilogue block")
    else:
        epilogue_blocks = [b for b in krows_blocks if "s_out" in b or "ss_out" in b]
        ob = epilogue_blocks[-1] if epilogue_blocks else krows_blocks[-1]
        idx_ss_write = ob.find("ss_out")
        idx_gate_branch = ob.find("APPLY_GATE")
        idx_dev_gate = ob.find("dev_output_gate")
        if idx_ss_write < 0:
            errs.append("Q4_SS_OUT_WRITE_MISSING: missing `ss_out` write in `tid < kRowsPerCta` epilogue block")
        if idx_gate_branch < 0 or idx_dev_gate < 0:
            errs.append("Q4_APPLY_GATE_MISSING: missing `if constexpr (APPLY_GATE)` / `dev_output_gate`")
        if idx_ss_write >= 0 and idx_gate_branch >= 0 and idx_ss_write > idx_gate_branch:
            errs.append("Q4_SS_OUT_AFTER_GATE: `ss_out` write appears AFTER `APPLY_GATE` block (must be ungated first)")
        if idx_ss_write >= 0 and idx_dev_gate >= 0:
            before_ss = ob[:idx_ss_write]
            if "dev_output_gate" in before_ss or "o_norm" in before_ss:
                errs.append("Q4_GATED_SS_OUT_CONTAMINATION: `o_norm` or `dev_output_gate` appears before `ss_out` computation")
        if not re.search(r"V_SPLITS\s*==\s*2\s*\)?\s*\?[^;]*\*\s*2\s*\+\s*\(\s*tid\s*>>\s*5\s*\)", ob):
            errs.append("Q4_SEG_FORMULA_BAD: missing exact V2/V4 segment mapping `(V_SPLITS == 2) ? (sub_v * 2 + (tid >> 5)) : sub_v`")
        has_warp_xor = "__shfl_xor_sync" in ob
        has_smem_tree32 = (
            "s_red" in ob
            and bool(re.search(r"\[\s*\w+\s*\+\s*16\s*\]", ob))
            and bool(re.search(r"\[\s*\w+\s*\+\s*8\s*\]", ob))
            and bool(re.search(r"\[\s*\w+\s*\+\s*24\s*\]", ob))
        )
        if not (has_warp_xor or has_smem_tree32):
            errs.append("Q4_WARP_XOR_MISSING: missing `__shfl_xor_sync` or 0-shfl `s_red` 32-lane tree reduction for `ss_out`")

    if "leap_snap_of" not in kdef.body:
        errs.append("Q4_SNAP_MISSING: `leap_snap_of` snapshot writeback missing")
    if not re.search(r"sp\s*\[\s*g\s*\]\s*=\s*s0\s*;", kdef.body) or not re.search(r"sp\s*\[\s*8\s*\+\s*g\s*\]\s*=\s*s1\s*;", kdef.body):
        errs.append("Q4_STATE_WRITEBACK_MISSING: final `sp[g] = s0; sp[8 + g] = s1;` missing")

    # Q3 launcher static sanity
    ldef = extract_function_def(musa, LAUNCHER_NAME)
    if ldef is None:
        errs.append(f"Q3_LAUNCHER_MISSING: `{LAUNCHER_NAME}` not found under __MUSA_BUILD__")
    else:
        # Check launcher + any helper it invokes in the same file
        scope_text = ldef.body
        for helper_m in re.finditer(r"\b([A-Za-z_]\w*splitv\w*)\s*(?:<[^>]*>)?\s*\(", ldef.body):
            hname = helper_m.group(1)
            if hname not in (KERNEL_NAME, LAUNCHER_NAME):
                hdef = extract_function_def(musa, hname)
                if hdef is not None:
                    scope_text += "\n" + hdef.body
        if not re.search(rf"\b{KERNEL_NAME}\s*<[^>]*,\s*2\s*>", scope_text):
            errs.append("Q3_LAUNCHER_NO_FIXED2: launcher never instantiates `FIXED_ROWS = 2`")
        if not re.search(rf"\b{KERNEL_NAME}\s*<[^>]*,\s*0\s*>", scope_text):
            errs.append("Q3_LAUNCHER_NO_FIXED0: launcher never instantiates `FIXED_ROWS = 0`")
        if re.search(r"\brows\s*(?:>=\s*2|>\s*1)\b", scope_text):
            errs.append("Q3_LAUNCHER_MISROUTE_GE: suspicious `rows >= 2` / `rows > 1` condition in Split-V launcher (must be exact `rows == 2`)")

    return errs


def _rewrite_hip_launches_to_recorder(code: str, kernel_name: str) -> str:
    """Rewrite `kernel_name<T... ><<<grid, block, shmem, st>>>(args)` into C++ `record_launch<T...>(grid, block, args)`."""
    out: List[str] = []
    pos = 0
    pat = re.compile(rf"\b{re.escape(kernel_name)}\s*<")
    while True:
        m = pat.search(code, pos)
        if not m:
            out.append(code[pos:])
            break
        out.append(code[pos : m.start()])
        t_open = m.end() - 1
        t_close = find_matching(code, t_open, "<", ">")
        if t_close < 0:
            out.append(code[m.start() :])
            break
        tpl_args = code[t_open + 1 : t_close]
        # Expect <<< ... >>>
        chev_open = code.find("<<<", t_close + 1)
        chev_close = code.find(">>>", chev_open + 3) if chev_open >= 0 else -1
        if chev_open < 0 or chev_close < 0:
            out.append(code[m.start() : t_close + 1])
            pos = t_close + 1
            continue
        cfg_parts = split_top_level_csv(code[chev_open + 3 : chev_close])
        grid_expr = cfg_parts[0] if len(cfg_parts) > 0 else "dim3(0,0)"
        block_expr = cfg_parts[1] if len(cfg_parts) > 1 else "0"
        p_open = code.find("(", chev_close + 3)
        p_close = find_matching(code, p_open, "(", ")") if p_open >= 0 else -1
        if p_open < 0 or p_close < 0:
            out.append(code[m.start() : chev_close + 3])
            pos = chev_close + 3
            continue
        call_args = code[p_open + 1 : p_close]
        out.append(f"record_launch<{tpl_args}>({grid_expr}, {block_expr}, {call_args})")
        pos = p_close + 1
    return "".join(out)


def verify_launcher_routing_with_gxx(gdn_src: str) -> List[str]:
    """Extract `leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN` (+ any local helper),
    compile with real `g++ -std=c++17`, and verify ALL 16 (v_splits x rows x apply_gate)
    launch signatures against the Wave CDM-14 routing contract."""
    clean = strip_comments(gdn_src)
    musa = eval_preprocessor(clean, {"__MUSA_BUILD__": 1})
    ldef = extract_function_def(musa, LAUNCHER_NAME)
    if ldef is None:
        return [f"Q3_GXX_LAUNCHER_MISSING: `{LAUNCHER_NAME}` not found"]

    # Collect any local helper templates invoked by the launcher
    helper_blocks: List[str] = []
    seen_helpers = {KERNEL_NAME, LAUNCHER_NAME}
    queue = [ldef.body]
    while queue:
        cur_body = queue.pop(0)
        for hm in re.finditer(r"\b([A-Za-z_]\w*)\s*(?:<[^>]*>)?\s*\(", cur_body):
            hname = hm.group(1)
            if hname in seen_helpers or hname in ("require_arg", "as_stream", "check_hip", "hipGetLastError", "dim3"):
                continue
            hdef = extract_function_def(musa, hname)
            if hdef is not None and (KERNEL_NAME in hdef.body or "<<<" in hdef.body):
                seen_helpers.add(hname)
                hsrc = musa[hdef.start : hdef.end]
                helper_blocks.append(_rewrite_hip_launches_to_recorder(hsrc, KERNEL_NAME))
                queue.append(hdef.body)

    launcher_src = _rewrite_hip_launches_to_recorder(musa[ldef.start : ldef.end], KERNEL_NAME)
    helpers_joined = "\n\n".join(reversed(helper_blocks))

    harness = f"""
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

static constexpr int kHeadDim = 128;
struct dim3 {{
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {{}}
}};
using hipStream_t = void*;
static inline hipStream_t as_stream(void* s) {{ return s; }}
static inline int hipGetLastError() {{ return 0; }}
static inline void check_hip(int, const char*) {{}}
static inline void require_arg(bool cond, const char* msg) {{
    if (!cond) throw std::invalid_argument(msg);
}}

struct LaunchRec {{
    int v_splits;
    int block_t;
    int apply_gate;
    int fixed_rows;
    unsigned gx;
    unsigned gy;
    int block;
    int rows;
    int has_z;
    int has_onorm;
}};
static std::vector<LaunchRec> g_recs;

template <int V_SPLITS, int BLOCK_T, bool APPLY_GATE = true, int FIXED_ROWS = 0>
static void record_launch(
    dim3 grid, int block,
    const float*, const float*, const float*, float*, float*, float*,
    const float* z_base, std::size_t, const float* o_norm,
    int, int, int rows, float, bool, float*, std::size_t, unsigned) {{
    g_recs.push_back(LaunchRec{{
        V_SPLITS, BLOCK_T, APPLY_GATE ? 1 : 0, FIXED_ROWS,
        grid.x, grid.y, block, rows, z_base != nullptr ? 1 : 0, o_norm != nullptr ? 1 : 0
    }});
}}

{helpers_joined}

{launcher_src}

int main() {{
    float dummy[64] = {{}};
    int fails = 0;
    const int v_splits_arr[2] = {{2, 4}};
    const int rows_arr[4] = {{1, 2, 3, 4}};
    for (int vi = 0; vi < 2; ++vi) {{
        const int vs = v_splits_arr[vi];
        const int exp_block = (vs == 2) ? 512 : 256;
        for (int ri = 0; ri < 4; ++ri) {{
            const int rows = rows_arr[ri];
            const int exp_fr = (rows == 2) ? 2 : 0;
            for (int ag = 0; ag < 2; ++ag) {{
                g_recs.clear();
                const float* qg = ag ? dummy : nullptr;
                const float* on = ag ? dummy : nullptr;
                {LAUNCHER_NAME}(
                    qg, dummy, dummy, dummy, dummy, on, dummy, dummy,
                    128, 32, 16, rows, 1e-6f, nullptr, nullptr, 0, 0, false, vs);
                if (g_recs.size() != 1) {{
                    std::fprintf(stderr, "ERR count=%zu vs=%d rows=%d ag=%d\\n", g_recs.size(), vs, rows, ag);
                    ++fails;
                    continue;
                }}
                const auto& r = g_recs[0];
                if (r.v_splits != vs || r.block_t != exp_block || r.apply_gate != ag ||
                    r.fixed_rows != exp_fr || r.gx != 32u || r.gy != unsigned(vs) ||
                    r.block != exp_block || r.rows != rows || r.has_z != ag || r.has_onorm != ag) {{
                    std::fprintf(stderr,
                        "ERR mismatch vs=%d rows=%d ag=%d -> got(vs=%d bt=%d ag=%d fr=%d gx=%u gy=%u blk=%d r=%d z=%d on=%d) exp_fr=%d\\n",
                        vs, rows, ag, r.v_splits, r.block_t, r.apply_gate, r.fixed_rows,
                        r.gx, r.gy, r.block, r.rows, r.has_z, r.has_onorm, exp_fr);
                    ++fails;
                }}
            }}
        }}
    }}
    return fails ? 1 : 0;
}}
"""
    with tempfile.TemporaryDirectory(prefix="cdm14_launcher_") as td:
        cpp = pathlib.Path(td) / "test_launcher.cpp"
        exe = pathlib.Path(td) / "test_launcher"
        cpp.write_text(harness, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++17", "-O1", str(cpp), "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        if comp.returncode != 0:
            return [f"Q3_GXX_COMPILE_FAIL: {comp.stderr.strip()[:600]}"]
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        if run.returncode != 0:
            return [f"Q3_GXX_ROUTING_FAIL: {run.stderr.strip()}"]
    return []


def audit_seams_qwen4_r2(seams_src: str) -> List[str]:
    """Audit Q5 + Q6 on `seams_qwen4.cpp` (static + real g++ subprocess CCT)."""
    errs: List[str] = []
    clean = strip_comments(seams_src)
    musa = eval_preprocessor(clean, {"__MUSA_BUILD__": 1})

    # Extract both env helpers
    wo_fn = extract_function_def(musa, WO_ENV_FN)
    if wo_fn is None:
        errs.append(f"Q5_WO_ENV_MISSING: `{WO_ENV_FN}` not found under __MUSA_BUILD__")
    gate_fn = extract_function_def(musa, GATE_ENV_FN)
    if gate_fn is None:
        errs.append(f"Q5_GATE_ENV_MISSING: `{GATE_ENV_FN}` not found under __MUSA_BUILD__")

    # Q6: Dispatch linkage check in seams_qwen4.cpp
    m_vsplit_if = re.search(r"const\s+int\s+vsplit_wo\s*=\s*musa_gdn_vsplit_wo_mode\s*\(\s*\)\s*;", musa)
    if not m_vsplit_if:
        errs.append("Q6_VSPLIT_BLOCK_MISSING: `musa_gdn_vsplit_wo_mode()` dispatch site not found")
    else:
        win = musa[m_vsplit_if.start() : m_vsplit_if.start() + 2600]
        if GATE_ENV_FN not in win:
            errs.append(f"Q6_GATE_IN_SPLITV_NOT_CALLED: `{GATE_ENV_FN}()` not invoked in `vsplit_wo > 0` dispatch block")
        # Check exact linkage: `use_exact_gate` must be gated by `!gate_in_splitv` (or `!musa_gdn_vsplit_gate_in_splitv_enabled()`)
        m_gate_var = re.search(rf"const\s+bool\s+(\w+)\s*=\s*{GATE_ENV_FN}\s*\(\s*\)\s*;", win)
        gvar = m_gate_var.group(1) if m_gate_var else None
        m_exact = re.search(r"const\s+bool\s+use_exact_gate\s*=\s*([^;]+);", win)
        if not m_exact:
            errs.append("Q6_USE_EXACT_GATE_MISSING: `const bool use_exact_gate = ...;` not found in dispatch block")
        else:
            rhs = m_exact.group(1)
            linked = bool(
                (gvar and re.search(rf"!\s*{re.escape(gvar)}\b", rhs))
                or re.search(rf"!\s*{GATE_ENV_FN}\s*\(\s*\)", rhs)
            )
            has_sym_probe = "resolve_u4_dense_gdn_scale_gate_decode" in rhs
            if not linked or not has_sym_probe:
                errs.append(
                    f"Q6_USE_EXACT_GATE_LINKAGE_BROKEN: `use_exact_gate = {rhs.strip()}` must combine "
                    f"`!gate_in_splitv && (resolve_u4_dense_gdn_scale_gate_decode() != nullptr)`"
                )
        # Ensure APPLY_GATE polarity: when `use_exact_gate == false`, pass non-null qkv_gate_ and o_norm,
        # and call `musa_gdn_vsplit_wo_decode`
        if not re.search(r"use_exact_gate\s*\?\s*nullptr\s*:\s*e->qkv_gate_", win):
            errs.append("Q6_QKV_GATE_POLARITY: `splitv_scaled_rN` must pass `use_exact_gate ? nullptr : e->qkv_gate_`")
        if not re.search(r"use_exact_gate\s*\?\s*nullptr\s*:\s*strata::poly::fp\s*\(\s*b\.o_norm\s*\)", win):
            errs.append("Q6_O_NORM_POLARITY: `splitv_scaled_rN` must pass `use_exact_gate ? nullptr : strata::poly::fp(b.o_norm)`")
        if "musa_gdn_vsplit_wo_decode" not in win or "musa_gdn_vsplit_wo_gate_decode" not in win:
            errs.append("Q6_WO_DECODE_DISPATCH_MISSING: both `musa_gdn_vsplit_wo_decode` and `musa_gdn_vsplit_wo_gate_decode` must remain wired")

    # Q5: Compile & run real C++ subprocess CCT on both extracted env helpers
    if wo_fn is not None and gate_fn is not None:
        wo_src = musa[wo_fn.start : wo_fn.end]
        gate_src = musa[gate_fn.start : gate_fn.end]
        cpp_harness = f"""
#include <cstdio>
#include <cstdlib>
#include <cstring>

{wo_src}

{gate_src}

int main(int argc, char** argv) {{
    if (argc < 2) return 99;
    if (std::strcmp(argv[1], "wo") == 0) {{
        std::printf("%d\\n", {WO_ENV_FN}());
        return 0;
    }}
    if (std::strcmp(argv[1], "gate") == 0) {{
        std::printf("%d\\n", {GATE_ENV_FN}() ? 1 : 0);
        return 0;
    }}
    return 98;
}}
"""
        with tempfile.TemporaryDirectory(prefix="cdm14_env_") as td:
            cpp = pathlib.Path(td) / "env_test.cpp"
            exe = pathlib.Path(td) / "env_test"
            cpp.write_text(cpp_harness, encoding="utf-8")
            comp = subprocess.run(
                ["g++", "-std=c++17", "-O1", str(cpp), "-o", str(exe)],
                capture_output=True,
                text=True,
            )
            if comp.returncode != 0:
                errs.append(f"Q5_GXX_ENV_COMPILE_FAIL: {comp.stderr.strip()[:600]}")
                return errs

            # CCT Table 1: HERD_MUSA_GDN_VSPLIT_WO (Wave X41-E: default 0, exact "4"->4, exact "2"->fail-closed SIGABRT)
            wo_cases: List[Tuple[Optional[str], int]] = [
                (None, 0),
                ("", 0),
                ("0", 0),
                ("1", 0),
                ("4", 4),
                ("3", 0),
                ("20", 0),
                ("42", 0),
                ("2abc", 0),
                ("bad", 0),
            ]
            for val, expected in wo_cases:
                env = os.environ.copy()
                if val is None:
                    env.pop("HERD_MUSA_GDN_VSPLIT_WO", None)
                else:
                    env["HERD_MUSA_GDN_VSPLIT_WO"] = val
                r = subprocess.run([str(exe), "wo"], env=env, capture_output=True, text=True)
                if r.returncode != 0 or r.stdout.strip() != str(expected):
                    errs.append(
                        f"Q5_WO_ENV_MISMATCH: HERD_MUSA_GDN_VSPLIT_WO={val!r} -> "
                        f"rc={r.returncode} out={r.stdout.strip()!r}, expected rc=0 out={expected}"
                    )

            env_v2 = os.environ.copy()
            env_v2["HERD_MUSA_GDN_VSPLIT_WO"] = "2"
            r_v2 = subprocess.run([str(exe), "wo"], env=env_v2, capture_output=True, text=True)
            aborted_v2 = r_v2.returncode != 0 and (
                r_v2.returncode == -signal.SIGABRT
                or r_v2.returncode == 128 + signal.SIGABRT
                or r_v2.returncode < 0
            )
            if not aborted_v2 or "HERD_MUSA_GDN_VSPLIT_WO" not in r_v2.stderr:
                errs.append(
                    f"Q5_WO_ENV_V2_NOT_FAIL_CLOSED: HERD_MUSA_GDN_VSPLIT_WO='2' -> "
                    f"rc={r_v2.returncode} out={r_v2.stdout.strip()!r} err={r_v2.stderr.strip()!r} "
                    f"(expected SIGABRT + stderr naming HERD_MUSA_GDN_VSPLIT_WO)"
                )

            # CCT Table 2: HERD_MUSA_GDN_VSPLIT_GATE_IN_SPLITV (fail-closed: unset/""/"1"->1, "0"->0, else abort)
            gate_valid: List[Tuple[Optional[str], int]] = [
                (None, 1),
                ("", 1),
                ("1", 1),
                ("0", 0),
            ]
            for val, expected in gate_valid:
                env = os.environ.copy()
                if val is None:
                    env.pop("HERD_MUSA_GDN_VSPLIT_GATE_IN_SPLITV", None)
                else:
                    env["HERD_MUSA_GDN_VSPLIT_GATE_IN_SPLITV"] = val
                r = subprocess.run([str(exe), "gate"], env=env, capture_output=True, text=True)
                if r.returncode != 0 or r.stdout.strip() != str(expected):
                    errs.append(
                        f"Q5_GATE_ENV_VALID_MISMATCH: HERD_MUSA_GDN_VSPLIT_GATE_IN_SPLITV={val!r} -> "
                        f"rc={r.returncode} out={r.stdout.strip()!r}, expected rc=0 out={expected}"
                    )

            gate_invalid: List[str] = ["2", "true", "yes", "-1", "01", "false", "1 ", " 1"]
            for val in gate_invalid:
                env = os.environ.copy()
                env["HERD_MUSA_GDN_VSPLIT_GATE_IN_SPLITV"] = val
                r = subprocess.run([str(exe), "gate"], env=env, capture_output=True, text=True)
                # std::abort() terminates with -SIGABRT (or 134) and prints diagnostic to stderr
                aborted = r.returncode != 0 and (
                    r.returncode == -signal.SIGABRT or r.returncode == 128 + signal.SIGABRT or r.returncode < 0
                )
                if not aborted or not r.stderr.strip():
                    errs.append(
                        f"Q5_GATE_ENV_NOT_FAIL_CLOSED: HERD_MUSA_GDN_VSPLIT_GATE_IN_SPLITV={val!r} -> "
                        f"rc={r.returncode} out={r.stdout.strip()!r} err={r.stderr.strip()!r} "
                        f"(expected SIGABRT + stderr diagnostic)"
                    )

    return errs


# ---------------------------------------------------------------------------
# 4. R3 High-Precision C++ FP32/FP16 Numerical Equivalence & Falsification Oracle
# ---------------------------------------------------------------------------

_NUMERICAL_ORACLE_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr int D = 128;

// Exact IEEE-754 float32 <-> float16 round-to-nearest-even (matches GPU __float2half/__half2float)
static inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xffu) - 127;
    uint32_t mant = x & 0x7fffffu;
    if (exp == 128) return uint16_t(sign | 0x7c00u | (mant ? 0x0200u : 0u));
    if (exp > 15) return uint16_t(sign | 0x7c00u);
    if (exp < -24) return uint16_t(sign);
    if (exp < -14) {
        mant |= 0x800000u;
        int shift = -14 - exp;
        uint32_t sub = mant >> (shift + 13);
        uint32_t rem = mant & ((1u << (shift + 13)) - 1u);
        uint32_t half = 1u << (shift + 12);
        if (rem > half || (rem == half && (sub & 1u))) ++sub;
        return uint16_t(sign | sub);
    }
    uint32_t h_exp = uint32_t(exp + 15) << 10;
    uint32_t h_mant = mant >> 13;
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        ++h_mant;
        if (h_mant == 0x400u) { h_mant = 0; h_exp += 0x400u; }
    }
    return uint16_t(sign | h_exp | h_mant);
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; --e; }
            mant &= 0x3ffu;
            out = sign | (uint32_t(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline float output_gate_f(float x, bool sigmoid_gate) {
    return sigmoid_gate ? sigmoid_f(x) : x * sigmoid_f(x);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next_u32() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return uint32_t((s * 2685821657736338717ULL) >> 32);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (float(next_u32() & 0xffffffu) / float(0x1000000u));
    }
};

enum Regime {
    REG_NORMAL = 0,
    REG_ZERO_VEC = 1,
    REG_NEG_LARGE_Z = 2,
    REG_HIGH_DR = 3,
    REG_TINY_EPS = 4,
    REG_MIXED_SIGNED_NORM = 5
};

enum FaultMode {
    FAULT_NONE = 0,
    FAULT_GATE_BEFORE_SS = 1,
    FAULT_FIXED2_ON_ROWS1 = 2,
    FAULT_FIXED2_ON_ROWS34 = 3,
    FAULT_BAD_SEG_INDEX = 4
};

struct SimOut {
    std::vector<float> final_y;       // [rows, v_heads, D]
    std::vector<float> ss_out;        // [rows, v_heads, 4]
    std::vector<uint16_t> state_f16;  // [v_heads, D, D]
    std::vector<uint16_t> snap_f16;   // [rows, v_heads, D, D] (sentinel-initialized)
};

// Reference full-head GDN + exact RMSNorm + o_norm * gate(z)
static SimOut run_reference(
    int v_heads, int k_heads, int rows, float eps, bool output_sigmoid, unsigned snap_bits,
    const std::vector<float>& qkv, const std::vector<float>& decay, const std::vector<float>& share,
    const std::vector<float>& z_in, const std::vector<float>& o_norm,
    const std::vector<uint16_t>& init_state) {
    const int row_n = (2 * k_heads + v_heads) * D;
    const int d_inner = v_heads * D;
    SimOut res;
    res.final_y.assign(size_t(rows) * d_inner, -999.0f);
    res.ss_out.assign(size_t(rows) * v_heads * 4, 0.0f);
    res.state_f16 = init_state;
    res.snap_f16.assign(size_t(rows) * v_heads * D * D, 0xbeefu);

    for (int t = 0; t < rows; ++t) {
        const float* qkv_t = qkv.data() + size_t(t) * row_n;
        for (int h = 0; h < v_heads; ++h) {
            const int hk = h % k_heads;
            float sq[D], sk[D];
            float q_ss = 0.0f, k_ss = 0.0f;
            for (int i = 0; i < D; ++i) {
                float qv = qkv_t[hk * D + i];
                float kv = qkv_t[(hk + k_heads) * D + i];
                q_ss += qv * qv;
                k_ss += kv * kv;
            }
            const float q_inv = (1.0f / std::sqrt(q_ss + eps)) * (1.0f / std::sqrt(float(D)));
            const float k_inv = 1.0f / std::sqrt(k_ss + eps);
            for (int i = 0; i < D; ++i) {
                sq[i] = qkv_t[hk * D + i] * q_inv;
                sk[i] = qkv_t[(hk + k_heads) * D + i] * k_inv;
            }
            const float dc = decay[size_t(t) * v_heads + h];
            const float sh = share[size_t(t) * v_heads + h];
            uint16_t* st_h = res.state_f16.data() + size_t(h) * D * D;
            float o_vec[D];
            float o_ss_total = 0.0f;
            for (int r = 0; r < D; ++r) {
                float pred = 0.0f;
                for (int c = 0; c < D; ++c) {
                    float s_val = f16_to_f32(st_h[r * D + c]) * dc;
                    pred += s_val * sk[c];
                }
                const float v_val = qkv_t[(2 * k_heads + h) * D + r];
                const float delta = (v_val - pred) * sh;
                float o_acc = 0.0f;
                for (int c = 0; c < D; ++c) {
                    float s_new = f16_to_f32(st_h[r * D + c]) * dc + delta * sk[c];
                    uint16_t h_new = f32_to_f16(s_new);
                    st_h[r * D + c] = h_new;
                    o_acc += f16_to_f32(h_new) * sq[c];
                }
                o_vec[r] = o_acc;
                o_ss_total += o_acc * o_acc;
            }
            const float inv_rms = 1.0f / std::sqrt(o_ss_total / float(D) + eps);
            for (int r = 0; r < D; ++r) {
                const size_t idx = size_t(t) * d_inner + size_t(h) * D + r;
                res.final_y[idx] = (o_vec[r] * inv_rms) * o_norm[r] * output_gate_f(z_in[idx], output_sigmoid);
            }
            if ((snap_bits >> t) & 1u) {
                std::memcpy(res.snap_f16.data() + (size_t(t) * v_heads + h) * D * D,
                            st_h, D * D * sizeof(uint16_t));
            }
        }
    }
    return res;
}

// Split-V (V_SPLITS=2 or 4) + commutative wo inv_rms simulation (with optional adversarial fault injection)
static SimOut run_splitv_sim(
    int v_splits, bool apply_gate, int fixed_rows, FaultMode fault,
    int v_heads, int k_heads, int rows, float eps, bool output_sigmoid, unsigned snap_bits,
    const std::vector<float>& qkv, const std::vector<float>& decay, const std::vector<float>& share,
    const std::vector<float>& z_in, const std::vector<float>& o_norm,
    const std::vector<uint16_t>& init_state) {
    const int row_n = (2 * k_heads + v_heads) * D;
    const int d_inner = v_heads * D;
    const int rows_per_cta = D / v_splits;

    int eff_rows = (fixed_rows > 0) ? fixed_rows : rows;
    if (fault == FAULT_FIXED2_ON_ROWS1) eff_rows = 2;
    if (fault == FAULT_FIXED2_ON_ROWS34) eff_rows = 2;

    const int alloc_rows = std::max(rows, eff_rows);
    SimOut res;
    res.final_y.assign(size_t(alloc_rows) * d_inner, -999.0f);
    std::vector<float> mid_out(size_t(alloc_rows) * d_inner, -777.0f);
    res.ss_out.assign(size_t(alloc_rows) * v_heads * 4, 0.0f);
    res.state_f16 = init_state;
    res.snap_f16.assign(size_t(alloc_rows) * v_heads * D * D, 0xbeefu);

    // Kernel phase: (v_heads, v_splits) CTAs
    for (int h = 0; h < v_heads; ++h) {
        const int hk = h % k_heads;
        for (int sub_v = 0; sub_v < v_splits; ++sub_v) {
            const int v0 = sub_v * rows_per_cta;
            uint16_t* st_h = res.state_f16.data() + size_t(h) * D * D;
            for (int t = 0; t < eff_rows; ++t) {
                // Clamp read index for FAULT_FIXED2_ON_ROWS1 so we observe state corruption without UB crash
                const int t_read = std::min(t, rows - 1);
                const float* qkv_t = qkv.data() + size_t(t_read) * row_n;
                float sq[D], sk[D];
                float q_ss = 0.0f, k_ss = 0.0f;
                for (int i = 0; i < D; ++i) {
                    float qv = qkv_t[hk * D + i];
                    float kv = qkv_t[(hk + k_heads) * D + i];
                    q_ss += qv * qv;
                    k_ss += kv * kv;
                }
                const float q_inv = (1.0f / std::sqrt(q_ss + eps)) * (1.0f / std::sqrt(float(D)));
                const float k_inv = 1.0f / std::sqrt(k_ss + eps);
                for (int i = 0; i < D; ++i) {
                    sq[i] = qkv_t[hk * D + i] * q_inv;
                    sk[i] = qkv_t[(hk + k_heads) * D + i] * k_inv;
                }
                const float dc = decay[size_t(t_read) * v_heads + h];
                const float sh = share[size_t(t_read) * v_heads + h];
                float s_out[D];
                for (int lr = 0; lr < rows_per_cta; ++lr) {
                    const int r = v0 + lr;
                    float pred = 0.0f;
                    for (int c = 0; c < D; ++c) {
                        pred += (f16_to_f32(st_h[r * D + c]) * dc) * sk[c];
                    }
                    const float delta = (qkv_t[(2 * k_heads + h) * D + r] - pred) * sh;
                    float o_acc = 0.0f;
                    for (int c = 0; c < D; ++c) {
                        uint16_t h_new = f32_to_f16(f16_to_f32(st_h[r * D + c]) * dc + delta * sk[c]);
                        st_h[r * D + c] = h_new;
                        o_acc += f16_to_f32(h_new) * sq[c];
                    }
                    s_out[lr] = o_acc;
                }
                // Epilogue: 32-lane warp sum-of-squares per segment
                const int n_segs_here = rows_per_cta / 32;
                for (int w = 0; w < n_segs_here; ++w) {
                    float seg_sq = 0.0f;
                    for (int lane = 0; lane < 32; ++lane) {
                        const int lr = w * 32 + lane;
                        const int r = v0 + lr;
                        const size_t idx = size_t(t) * d_inner + size_t(h) * D + r;
                        const size_t z_idx = size_t(t_read) * d_inner + size_t(h) * D + r;
                        float o_val = s_out[lr];
                        if (fault == FAULT_GATE_BEFORE_SS && apply_gate) {
                            // Adversarial bug: gate BEFORE computing ss_out!
                            o_val = o_val * o_norm[r] * output_gate_f(z_in[z_idx], output_sigmoid);
                            seg_sq += o_val * o_val;
                            mid_out[idx] = o_val;
                        } else {
                            seg_sq += o_val * o_val;
                            if (apply_gate) {
                                mid_out[idx] = o_val * o_norm[r] * output_gate_f(z_in[z_idx], output_sigmoid);
                            } else {
                                mid_out[idx] = o_val;
                            }
                        }
                    }
                    int seg = (v_splits == 2) ? (sub_v * 2 + w) : sub_v;
                    if (fault == FAULT_BAD_SEG_INDEX) {
                        seg = (v_splits == 2) ? sub_v : (sub_v % 2);
                    }
                    res.ss_out[(size_t(t) * v_heads + h) * 4 + seg] = seg_sq;
                }
                if ((snap_bits >> t) & 1u) {
                    for (int lr = 0; lr < rows_per_cta; ++lr) {
                        const int r = v0 + lr;
                        std::memcpy(res.snap_f16.data() + ((size_t(t) * v_heads + h) * D + r) * D,
                                    st_h + r * D, D * sizeof(uint16_t));
                    }
                }
            }
        }
    }

    // Downstream wo scalar inv_rms phase (exact commutative multiplication)
    for (int t = 0; t < rows; ++t) {
        for (int h = 0; h < v_heads; ++h) {
            const float* ss4 = res.ss_out.data() + (size_t(t) * v_heads + h) * 4;
            const float s_tot = (ss4[0] + ss4[1]) + (ss4[2] + ss4[3]);
            const float inv_rms = 1.0f / std::sqrt(s_tot / float(D) + eps);
            for (int r = 0; r < D; ++r) {
                const size_t idx = size_t(t) * d_inner + size_t(h) * D + r;
                if (apply_gate) {
                    res.final_y[idx] = mid_out[idx] * inv_rms;
                } else {
                    res.final_y[idx] = (mid_out[idx] * inv_rms) * o_norm[r] * output_gate_f(z_in[idx], output_sigmoid);
                }
            }
        }
    }
    return res;
}

static bool compare_outputs(
    const SimOut& ref, const SimOut& got, int rows, int v_heads, unsigned snap_bits,
    double& max_abs_out, double& max_rel_out, int& state_diffs, int& snap_diffs) {
    max_abs_out = 0.0;
    max_rel_out = 0.0;
    const size_t n_y = size_t(rows) * v_heads * D;
    bool within_tol = true;
    for (size_t i = 0; i < n_y; ++i) {
        if (!std::isfinite(got.final_y[i])) {
            max_abs_out = 1e9; max_rel_out = 1e9;
            return false;
        }
        double r_val = double(ref.final_y[i]);
        double a = std::fabs(r_val - double(got.final_y[i]));
        double denom = std::max(1.0, std::fabs(r_val));
        double r = a / denom;
        if (a > max_abs_out) max_abs_out = a;
        if (r > max_rel_out) max_rel_out = r;
        // Standard IEEE-754 mixed tolerance: atol=1e-5 near zero, rtol=3e-6 (~<= 4 ULP) for high-DR outputs
        if (a > 1e-5 + 3e-6 * std::fabs(r_val)) within_tol = false;
    }
    state_diffs = 0;
    for (size_t i = 0; i < ref.state_f16.size(); ++i) {
        if (ref.state_f16[i] != got.state_f16[i]) ++state_diffs;
    }
    snap_diffs = 0;
    for (int t = 0; t < rows; ++t) {
        const size_t blk = size_t(v_heads) * D * D;
        const size_t off = size_t(t) * blk;
        for (size_t i = 0; i < blk; ++i) {
            if (ref.snap_f16[off + i] != got.snap_f16[off + i]) ++snap_diffs;
        }
    }
    (void)snap_bits;
    return (within_tol && state_diffs == 0 && snap_diffs == 0);
}

static void build_inputs(
    Regime reg, int v_heads, int k_heads, int rows, uint64_t seed,
    std::vector<float>& qkv, std::vector<float>& decay, std::vector<float>& share,
    std::vector<float>& z_in, std::vector<float>& o_norm, std::vector<uint16_t>& init_state,
    float& eps) {
    Rng rng(seed);
    const int row_n = (2 * k_heads + v_heads) * D;
    const int d_inner = v_heads * D;
    qkv.resize(size_t(rows) * row_n);
    decay.resize(size_t(rows) * v_heads);
    share.resize(size_t(rows) * v_heads);
    z_in.resize(size_t(rows) * d_inner);
    o_norm.resize(D);
    init_state.resize(size_t(v_heads) * D * D);
    eps = (reg == REG_TINY_EPS) ? 1e-8f : 1e-6f;

    for (auto& x : qkv) {
        if (reg == REG_ZERO_VEC) x = 0.0f;
        else if (reg == REG_HIGH_DR) x = rng.uniform(-12.0f, 12.0f);
        else x = rng.uniform(-1.5f, 1.5f);
    }
    for (auto& x : decay) x = rng.uniform(0.6f, 0.99f);
    for (auto& x : share) x = rng.uniform(0.05f, 0.45f);
    for (auto& x : z_in) {
        if (reg == REG_NEG_LARGE_Z) x = rng.uniform(-14.0f, -6.0f);
        else if (reg == REG_HIGH_DR) x = rng.uniform(-8.0f, 8.0f);
        else x = rng.uniform(-2.5f, 2.5f);
    }
    for (int r = 0; r < D; ++r) {
        if (reg == REG_MIXED_SIGNED_NORM) o_norm[r] = (r & 1) ? rng.uniform(-4.5f, -0.5f) : rng.uniform(0.5f, 4.5f);
        else if (reg == REG_HIGH_DR) o_norm[r] = (r < 32) ? 6.0f : 0.08f;
        else o_norm[r] = rng.uniform(0.4f, 2.2f);
    }
    for (auto& h : init_state) {
        if (reg == REG_ZERO_VEC) h = f32_to_f16(0.0f);
        else h = f32_to_f16(rng.uniform(-0.35f, 0.35f));
    }
}

int main() {
    // Use v_heads=4, k_heads=2 (exact 2:1 Qwen4 head ratio, fast exhaustive CCT)
    const int VH = 4, KH = 2;
    int fails = 0;

    // 1) CCT Table covering all 2x4x2x2 (v_splits x rows x apply_gate x output_sigmoid)
    //    paired with all 6 input regimes + snap_bits masks
    struct CctRow {
        int v_splits;
        int rows;
        bool apply_gate;
        bool output_sigmoid;
        Regime regime;
        unsigned snap_bits;
        uint64_t seed;
    };
    std::vector<CctRow> table;
    const Regime regs[6] = {
        REG_NORMAL, REG_ZERO_VEC, REG_NEG_LARGE_Z, REG_HIGH_DR, REG_TINY_EPS, REG_MIXED_SIGNED_NORM
    };
    const unsigned snaps_arr[4] = {0x0u, 0x1u, 0x5u, 0xFu};
    uint64_t seed = 0x14cd14ULL;
    int idx = 0;
    for (int vs : {2, 4}) {
        for (int rows : {1, 2, 3, 4}) {
            for (bool ag : {false, true}) {
                for (bool sig : {false, true}) {
                    table.push_back(CctRow{
                        vs, rows, ag, sig, regs[idx % 6], snaps_arr[idx % 4], seed + uint64_t(idx * 97 + 1)
                    });
                    ++idx;
                }
            }
        }
    }
    // Additional dedicated extreme witnesses for all 6 regimes on the hot decode shape (rows=2, apply_gate=true)
    for (int r = 0; r < 6; ++r) {
        table.push_back(CctRow{2, 2, true, (r & 1) != 0, regs[r], 0x3u, 9001ULL + r});
        table.push_back(CctRow{4, 2, true, (r & 1) == 0, regs[r], 0x3u, 9101ULL + r});
    }

    for (size_t i = 0; i < table.size(); ++i) {
        const auto& c = table[i];
        std::vector<float> qkv, decay, share, z_in, o_norm;
        std::vector<uint16_t> init_state;
        float eps = 1e-6f;
        build_inputs(c.regime, VH, KH, c.rows, c.seed, qkv, decay, share, z_in, o_norm, init_state, eps);
        const int fixed_rows = (c.rows == 2) ? 2 : 0;
        auto ref = run_reference(VH, KH, c.rows, eps, c.output_sigmoid, c.snap_bits,
                                 qkv, decay, share, z_in, o_norm, init_state);
        auto got = run_splitv_sim(c.v_splits, c.apply_gate, fixed_rows, FAULT_NONE,
                                  VH, KH, c.rows, eps, c.output_sigmoid, c.snap_bits,
                                  qkv, decay, share, z_in, o_norm, init_state);
        double ma = 0, mr = 0;
        int sd = 0, snd = 0;
        if (!compare_outputs(ref, got, c.rows, VH, c.snap_bits, ma, mr, sd, snd)) {
            std::fprintf(stderr,
                "CCT_FAIL row=%zu vs=%d rows=%d ag=%d sig=%d reg=%d max_abs=%.3e max_rel=%.3e sdiff=%d sndiff=%d\n",
                i, c.v_splits, c.rows, int(c.apply_gate), int(c.output_sigmoid), int(c.regime), ma, mr, sd, snd);
            ++fails;
        }
    }

    // 2) Adversarial Counterexample Falsification Witnesses (each MUST deviate massively!)
    auto assert_falsified = [&](const char* name, int vs, int rows, FaultMode fm, Regime reg, double min_rel_or_sdiff) {
        std::vector<float> qkv, decay, share, z_in, o_norm;
        std::vector<uint16_t> init_state;
        float eps = 1e-6f;
        build_inputs(reg, VH, KH, rows, 0xbadbeefULL + unsigned(fm) * 31u + unsigned(rows),
                     qkv, decay, share, z_in, o_norm, init_state, eps);
        auto ref = run_reference(VH, KH, rows, eps, false, 0xFu, qkv, decay, share, z_in, o_norm, init_state);
        auto bad = run_splitv_sim(vs, true, 0, fm, VH, KH, rows, eps, false, 0xFu, qkv, decay, share, z_in, o_norm, init_state);
        double ma = 0, mr = 0;
        int sd = 0, snd = 0;
        bool ok = compare_outputs(ref, bad, rows, VH, 0xFu, ma, mr, sd, snd);
        if (ok || (mr < min_rel_or_sdiff && sd == 0)) {
            std::fprintf(stderr, "FALSIFY_MISS %s: ok=%d max_rel=%.3e sdiff=%d\n", name, int(ok), mr, sd);
            ++fails;
        }
    };

    // Counterexample 1: gating o_val BEFORE ss_out distorts RMSNorm denominator
    assert_falsified("GATE_BEFORE_SS_V2", 2, 2, FAULT_GATE_BEFORE_SS, REG_HIGH_DR, 0.15);
    assert_falsified("GATE_BEFORE_SS_V4", 4, 2, FAULT_GATE_BEFORE_SS, REG_MIXED_SIGNED_NORM, 0.10);
    // Counterexample 2: FIXED_ROWS=2 misrouted on rows=1 corrupts state_fp16 & extra step
    assert_falsified("FIXED2_ON_ROWS1", 4, 1, FAULT_FIXED2_ON_ROWS1, REG_NORMAL, 0.05);
    // Counterexample 3: FIXED_ROWS=2 misrouted on rows=3 and rows=4 truncates tail rows
    assert_falsified("FIXED2_ON_ROWS3", 2, 3, FAULT_FIXED2_ON_ROWS34, REG_NORMAL, 10.0);
    assert_falsified("FIXED2_ON_ROWS4", 4, 4, FAULT_FIXED2_ON_ROWS34, REG_NORMAL, 10.0);
    // Counterexample 4: seg index collision/offset error in V2 and V4
    assert_falsified("BAD_SEG_V2", 2, 2, FAULT_BAD_SEG_INDEX, REG_NORMAL, 0.05);
    assert_falsified("BAD_SEG_V4", 4, 2, FAULT_BAD_SEG_INDEX, REG_NORMAL, 0.05);

    std::printf("ORACLE_OK cct_rows=%zu falsified=7 fails=%d\n", table.size(), fails);
    return fails ? 1 : 0;
}
"""


def run_numerical_oracle() -> Tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="cdm14_oracle_") as td:
        cpp = pathlib.Path(td) / "oracle.cpp"
        exe = pathlib.Path(td) / "oracle"
        cpp.write_text(_NUMERICAL_ORACLE_CPP, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++17", "-O2", str(cpp), "-o", str(exe), "-lm"],
            capture_output=True,
            text=True,
        )
        if comp.returncode != 0:
            return False, f"oracle compile error: {comp.stderr.strip()}"
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        return (run.returncode == 0), (run.stdout + run.stderr).strip()


# ---------------------------------------------------------------------------
# 5. Heterogeneous Golden Fixtures + 17 Targeted Single-Point Mutants (R4)
# ---------------------------------------------------------------------------

GOLDEN_GDN_A = r"""
#if defined(__MUSA_BUILD__)
template <int V_SPLITS, int BLOCK_T, bool APPLY_GATE = true, int FIXED_ROWS = 0>
__global__ void __launch_bounds__(BLOCK_T, BLOCK_T == 256 ? 4 : 2)
leap_q4_gdn_fp16_splitv_scaled_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    float* __restrict__ out,
    float* __restrict__ ss_out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    int k_heads, int v_heads, int rows,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps) {
    static_assert((V_SPLITS == 2 && BLOCK_T == 512) || (V_SPLITS == 4 && BLOCK_T == 256),
                  "requires (2, 512) or (4, 256)");
    static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2,
                  "FIXED_ROWS must be 0 or 2");
    constexpr int kRowsPerCta = kHeadDim / V_SPLITS;
    const int tid = int(threadIdx.x);
    const int local_r = tid >> 3;
    const int g = tid & 7;

    __shared__ struct {
        uint64_t qkv;
        uint64_t decay;
        uint64_t share;
        uint64_t out;
        uint64_t ss_out;
        uint64_t z_base;
        uint64_t o_norm;
        uint64_t snap_state_h;
        std::size_t z_row_stride;
        std::size_t snap_stride;
        std::size_t d_inner;
        std::size_t row_n;
        int k_heads;
        int v_heads;
        int rows;
        int h;
        int hk;
        int sub_v;
        int v0;
        float eps;
        unsigned snaps;
        uint8_t output_sigmoid;
    } s_args;

    if (tid == 0) {
        const int h = int(blockIdx.x);
        const int sub_v = int(blockIdx.y);
        s_args.qkv = reinterpret_cast<uint64_t>(qkv);
        s_args.decay = reinterpret_cast<uint64_t>(decay);
        s_args.share = reinterpret_cast<uint64_t>(share);
        s_args.out = reinterpret_cast<uint64_t>(out);
        s_args.ss_out = reinterpret_cast<uint64_t>(ss_out);
        s_args.z_base = reinterpret_cast<uint64_t>(z_base);
        s_args.o_norm = reinterpret_cast<uint64_t>(o_norm);
        s_args.snap_state_h = snap_state ? reinterpret_cast<uint64_t>(snap_state + std::size_t(h) * kRawFp16HeadFloats) : 0u;
        s_args.z_row_stride = z_row_stride;
        s_args.snap_stride = snap_stride;
        s_args.d_inner = std::size_t(v_heads) * kHeadDim;
        s_args.row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;
        s_args.k_heads = k_heads;
        s_args.v_heads = v_heads;
        s_args.rows = rows;
        s_args.h = h;
        s_args.hk = h % k_heads;
        s_args.sub_v = sub_v;
        s_args.v0 = sub_v * kRowsPerCta;
        s_args.eps = eps;
        s_args.snaps = snaps;
        s_args.output_sigmoid = output_sigmoid ? 1u : 0u;
    }
    __syncthreads();
    const __volatile__ auto& sa = s_args;

    const int row = sa.v0 + local_r;
    float* const state_h = state_fp16 + std::size_t(sa.h) * kRawFp16HeadFloats;
    uint4* sp = reinterpret_cast<uint4*>(reinterpret_cast<__half2*>(state_h)) + std::size_t(row) * 16u;
    uint4 s0 = sp[g];
    uint4 s1 = sp[8 + g];

    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kRowsPerCta];
    __shared__ float s_out[kRowsPerCta];
    __shared__ float s_warp[8];

    const int n_rows = (FIXED_ROWS > 0) ? FIXED_ROWS : sa.rows;
#pragma unroll 1
    for (int t = 0; t < n_rows; ++t) {
        if (tid < kRowsPerCta) { s_v[tid] = 0.0f; }
        __syncthreads();
        if (g == 0) s_out[local_r] = 0.0f;
        __syncthreads();
        if (tid < kRowsPerCta) {
            const float o_val = s_out[tid];
            float o_sq = o_val * o_val;
            for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
            if ((tid & 31) == 0) {
                const int seg = (V_SPLITS == 2) ? (sa.sub_v * 2 + (tid >> 5)) : sa.sub_v;
                reinterpret_cast<float*>(static_cast<std::size_t>(sa.ss_out))[
                    (std::size_t(t) * std::size_t(sa.v_heads) + std::size_t(sa.h)) * 4u + std::size_t(seg)] = o_sq;
            }
            const std::size_t out_idx = std::size_t(t) * sa.d_inner + std::size_t(sa.h) * kHeadDim + std::size_t(sa.v0 + tid);
            float* out_p = reinterpret_cast<float*>(static_cast<std::size_t>(sa.out));
            if constexpr (APPLY_GATE) {
                const float* on_p = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.o_norm));
                const float* z_p = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.z_base));
                out_p[out_idx] = o_val * on_p[sa.v0 + tid] * dev_output_gate(
                    z_p[std::size_t(t) * sa.z_row_stride + std::size_t(sa.h) * kHeadDim + sa.v0 + tid], sa.output_sigmoid != 0u);
            } else {
                out_p[out_idx] = o_val;
            }
        }
        if (float* dst_snap = leap_snap_of(reinterpret_cast<float*>(static_cast<std::size_t>(sa.snap_state_h)), sa.snap_stride, sa.snaps, t)) {
            uint4* snp = reinterpret_cast<uint4*>(dst_snap) + std::size_t(row) * 16u;
            snp[g] = s0;
            snp[8 + g] = s1;
        }
    }
    sp[g] = s0;
    sp[8 + g] = s1;
}

void leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN(
    const float* qkv_gate, const float* qkv_tmp, const float* alpha_tmp, const float* beta_tmp,
    float* state_fp16, const float* o_norm, float* out, float* ss_out,
    int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
    float* snap_state, std::size_t stride, unsigned snaps, bool output_sigmoid, int v_splits) {
    require_arg(s_dim == kHeadDim, "s_dim");
    require_arg(rows >= 1 && rows <= 4, "rows");
    require_arg(ss_out != nullptr, "ss_out");
    require_arg(v_splits == 2 || v_splits == 4, "v_splits");
    const int conv_dim = (2 * k_heads + v_heads) * kHeadDim;
    const int d_inner = v_heads * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim + d_inner);
    const unsigned sn_s = snap_state ? snaps : 0u;
    const hipStream_t st = as_stream(stream);
    const float* const z_ptr = qkv_gate ? (qkv_gate + conv_dim) : nullptr;
    const bool apply_gate = (z_ptr != nullptr && o_norm != nullptr);
    if (v_splits == 4) {
        if (apply_gate) {
            if (rows == 2) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, true, 2><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            } else {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, true, 0><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            }
        } else {
            if (rows == 2) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, false, 2><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            } else {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, false, 0><<<dim3(unsigned(v_heads), 4u), 256, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            }
        }
    } else {
        if (apply_gate) {
            if (rows == 2) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, true, 2><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            } else {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, true, 0><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride,
                    o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
            }
        } else {
            if (rows == 2) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, false, 2><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            } else {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, false, 0><<<dim3(unsigned(v_heads), 2u), 512, 0, st>>>(
                    qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, nullptr, 0,
                    nullptr, k_heads, v_heads, rows, eps, false, snap_state, stride, sn_s);
            }
        }
    }
    check_hip(hipGetLastError(), "splitv");
}
#endif
"""

# Heterogeneous Golden B: named struct SplitVArgs, `const volatile`, templated helper launcher
GOLDEN_GDN_B = r"""
#if defined(__MUSA_BUILD__)
template <int V_SPLITS, int BLOCK_T, bool APPLY_GATE = true, int FIXED_ROWS = 0>
__global__ void __launch_bounds__(BLOCK_T, BLOCK_T == 256 ? 4 : 2)
leap_q4_gdn_fp16_splitv_scaled_musa_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    float* __restrict__ state_fp16, float* __restrict__ out, float* __restrict__ ss_out,
    const float* __restrict__ z_base, std::size_t z_row_stride, const float* __restrict__ o_norm,
    int k_heads, int v_heads, int rows, float eps, bool output_sigmoid,
    float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps) {
    static_assert((V_SPLITS == 2 && BLOCK_T == 512) || (V_SPLITS == 4 && BLOCK_T == 256), "shape");
    static_assert(FIXED_ROWS == 2 || FIXED_ROWS == 0, "fixed_rows");
    constexpr int kRowsPerCta = kHeadDim / V_SPLITS;
    const int tid = int(threadIdx.x);
    const int local_r = tid >> 3;
    const int g = tid & 7;

    struct SplitVArgs {
        const float* qkv;
        const float* decay;
        const float* share;
        float* out;
        float* ss_out;
        const float* z_base;
        const float* o_norm;
        float* snap_state_h;
        std::size_t z_row_stride, snap_stride, d_inner, row_n;
        int k_heads, v_heads, rows, h, hk, sub_v, v0;
        float eps;
        unsigned snaps;
        bool output_sigmoid;
    };
    __shared__ SplitVArgs s_args;
    if (tid == 0) {
        const int h = int(blockIdx.x);
        const int sub_v = int(blockIdx.y);
        s_args.qkv = qkv; s_args.decay = decay; s_args.share = share;
        s_args.out = out; s_args.ss_out = ss_out; s_args.z_base = z_base; s_args.o_norm = o_norm;
        s_args.snap_state_h = snap_state ? (snap_state + std::size_t(h) * kRawFp16HeadFloats) : nullptr;
        s_args.z_row_stride = z_row_stride; s_args.snap_stride = snap_stride;
        s_args.d_inner = std::size_t(v_heads) * kHeadDim;
        s_args.row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * kHeadDim;
        s_args.k_heads = k_heads; s_args.v_heads = v_heads; s_args.rows = rows;
        s_args.h = h; s_args.hk = h % k_heads; s_args.sub_v = sub_v; s_args.v0 = sub_v * kRowsPerCta;
        s_args.eps = eps; s_args.snaps = snaps; s_args.output_sigmoid = output_sigmoid;
    }
    __syncthreads();
    const volatile SplitVArgs& sa = s_args;

    const int row = sa.v0 + local_r;
    uint4* sp = reinterpret_cast<uint4*>(state_fp16 + std::size_t(sa.h) * kRawFp16HeadFloats) + std::size_t(row) * 16u;
    uint4 s0 = sp[g]; uint4 s1 = sp[8 + g];
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kRowsPerCta];
    __shared__ float s_out[kRowsPerCta];
    __shared__ float s_warp[8];

    const int row_limit = (FIXED_ROWS > 0) ? FIXED_ROWS : sa.rows;
    #pragma unroll 1
    for (int t = 0; t < row_limit; ++t) {
        if (tid < kRowsPerCta) { s_v[tid] = 0.0f; }
        __syncthreads();
        if (tid < kRowsPerCta) {
            const float o_val = s_out[tid];
            float o_sq = o_val * o_val;
            for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
            if ((tid & 31) == 0) {
                const int seg = (V_SPLITS == 2) ? (sa.sub_v * 2 + (tid >> 5)) : sa.sub_v;
                sa.ss_out[(std::size_t(t) * std::size_t(sa.v_heads) + std::size_t(sa.h)) * 4u + seg] = o_sq;
            }
            if constexpr (APPLY_GATE) {
                sa.out[std::size_t(t) * sa.d_inner + std::size_t(sa.h) * kHeadDim + sa.v0 + tid] =
                    o_val * sa.o_norm[sa.v0 + tid] * dev_output_gate(sa.z_base[tid], sa.output_sigmoid);
            } else {
                sa.out[std::size_t(t) * sa.d_inner + std::size_t(sa.h) * kHeadDim + sa.v0 + tid] = o_val;
            }
        }
        if (float* dst_snap = leap_snap_of(sa.snap_state_h, sa.snap_stride, sa.snaps, t)) {
            uint4* snp = reinterpret_cast<uint4*>(dst_snap) + std::size_t(row) * 16u;
            snp[g] = s0; snp[8 + g] = s1;
        }
    }
    sp[g] = s0; sp[8 + g] = s1;
}

template <int V_SPLITS, int BLOCK_T, bool APPLY_GATE>
static void dispatch_splitv_scaled_helper(
    const float* qkv_tmp, const float* alpha_tmp, const float* beta_tmp,
    float* state_fp16, float* out, float* ss_out,
    const float* z_ptr, std::size_t qg_stride, const float* o_norm,
    int k_heads, int v_heads, int rows, float eps, bool output_sigmoid,
    float* snap_state, std::size_t stride, unsigned sn_s, hipStream_t st) {
    if (rows == 2) {
        leap_q4_gdn_fp16_splitv_scaled_musa_kernel<V_SPLITS, BLOCK_T, APPLY_GATE, 2>
            <<<dim3(unsigned(v_heads), unsigned(V_SPLITS)), BLOCK_T, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out,
                APPLY_GATE ? z_ptr : nullptr, APPLY_GATE ? qg_stride : 0,
                APPLY_GATE ? o_norm : nullptr, k_heads, v_heads, rows, eps,
                APPLY_GATE ? output_sigmoid : false, snap_state, stride, sn_s);
    } else {
        leap_q4_gdn_fp16_splitv_scaled_musa_kernel<V_SPLITS, BLOCK_T, APPLY_GATE, 0>
            <<<dim3(unsigned(v_heads), unsigned(V_SPLITS)), BLOCK_T, 0, st>>>(
                qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out,
                APPLY_GATE ? z_ptr : nullptr, APPLY_GATE ? qg_stride : 0,
                APPLY_GATE ? o_norm : nullptr, k_heads, v_heads, rows, eps,
                APPLY_GATE ? output_sigmoid : false, snap_state, stride, sn_s);
    }
}

void leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN(
    const float* qkv_gate, const float* qkv_tmp, const float* alpha_tmp, const float* beta_tmp,
    float* state_fp16, const float* o_norm, float* out, float* ss_out,
    int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
    float* snap_state, std::size_t stride, unsigned snaps, bool output_sigmoid, int v_splits) {
    require_arg(s_dim == kHeadDim, "s_dim");
    require_arg(rows >= 1 && rows <= 4, "rows");
    require_arg(ss_out != nullptr, "ss_out");
    require_arg(v_splits == 2 || v_splits == 4, "v_splits");
    const int conv_dim = (2 * k_heads + v_heads) * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim + v_heads * kHeadDim);
    const unsigned sn_s = snap_state ? snaps : 0u;
    const hipStream_t st = as_stream(stream);
    const float* const z_ptr = qkv_gate ? (qkv_gate + conv_dim) : nullptr;
    const bool apply_gate = (z_ptr != nullptr && o_norm != nullptr);
    if (v_splits == 4) {
        if (apply_gate) dispatch_splitv_scaled_helper<4, 256, true>(qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride, o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s, st);
        else dispatch_splitv_scaled_helper<4, 256, false>(qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride, o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s, st);
    } else {
        if (apply_gate) dispatch_splitv_scaled_helper<2, 512, true>(qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride, o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s, st);
        else dispatch_splitv_scaled_helper<2, 512, false>(qkv_tmp, alpha_tmp, beta_tmp, state_fp16, out, ss_out, z_ptr, qg_stride, o_norm, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s, st);
    }
    check_hip(hipGetLastError(), "splitv");
}
#endif
"""

GOLDEN_SEAMS_A = r"""
#if defined(__MUSA_BUILD__)
int musa_gdn_vsplit_wo_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_GDN_VSPLIT_WO");
        if (!v || !*v) return 0;
        if (v[0] == '2' && v[1] == '\0') {
            std::fprintf(stderr,
                         "[herd-musa] FATAL: HERD_MUSA_GDN_VSPLIT_WO=2 is disabled fail-closed "
                         "(mp_21 512T 27-barrier hardware hang); use unset/0 or 4\n");
            std::abort();
        }
        if (v[0] == '4' && v[1] == '\0') return 4;
        return 0;
    }();
    return mode;
}

bool musa_gdn_vsplit_gate_in_splitv_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_VSPLIT_GATE_IN_SPLITV");
        if (!v || !*v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr,
                     "[herd-musa] invalid HERD_MUSA_GDN_VSPLIT_GATE_IN_SPLITV='%s' "
                     "(expected 0|1); refusing to guess\n",
                     v);
        std::abort();
    }();
    return enabled;
}

static void dispatch_stub() {
    const int vsplit_wo = musa_gdn_vsplit_wo_mode();
    if (vsplit_wo > 0) {
        const bool gate_in_splitv = musa_gdn_vsplit_gate_in_splitv_enabled();
        const bool use_exact_gate = !gate_in_splitv && (resolve_u4_dense_gdn_scale_gate_decode() != nullptr);
        herd::leapquant::leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN(
            use_exact_gate ? nullptr : e->qkv_gate_, e->qkv_, e->alpha_, e->beta_,
            b.s, use_exact_gate ? nullptr : strata::poly::fp(b.o_norm), e->gated_, ss_buf,
            e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
            nullptr, e->rec_n_, e->snap_bits_, cfg.output_sigmoid, vsplit_wo);
        const bool ok = use_exact_gate
            ? musa_gdn_vsplit_wo_gate_decode(b.wo.p, b.wo.scale, 4096, 2048, e->gated_, ss_buf, strata::poly::fp(b.o_norm), e->qkv_gate_, 0, false, e->ao_, n, e->rms_eps_, e->st_)
            : musa_gdn_vsplit_wo_decode(b.wo.p, b.wo.scale, 4096, 2048, e->gated_, ss_buf, e->ao_, n, e->rms_eps_, e->st_);
        if (!ok) std::abort();
    }
}
#endif
"""

GOLDEN_SEAMS_B = r"""
#if defined(__MUSA_BUILD__)
int musa_gdn_vsplit_wo_mode() noexcept {
    const char* raw = std::getenv("HERD_MUSA_GDN_VSPLIT_WO");
    if (!raw || raw[0] == '\0') return 0;
    if (std::strcmp(raw, "2") == 0) {
        std::fprintf(stderr, "leapquant-v3: HERD_MUSA_GDN_VSPLIT_WO=2 disabled fail-closed\n");
        std::abort();
    }
    if (std::strcmp(raw, "4") == 0) return 4;
    return 0;
}

bool musa_gdn_vsplit_gate_in_splitv_enabled() noexcept {
    const char* raw = std::getenv("HERD_MUSA_GDN_VSPLIT_GATE_IN_SPLITV");
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "1") == 0) return true;
    if (std::strcmp(raw, "0") == 0) return false;
    std::fprintf(stderr, "leapquant-v3: bad HERD_MUSA_GDN_VSPLIT_GATE_IN_SPLITV=%s\n", raw);
    std::abort();
}

static void dispatch_stub() {
    const int vsplit_wo = musa_gdn_vsplit_wo_mode();
    if (vsplit_wo > 0) {
        const bool use_exact_gate =
            !musa_gdn_vsplit_gate_in_splitv_enabled() &&
            (resolve_u4_dense_gdn_scale_gate_decode() != nullptr);
        herd::leapquant::leap_q4_gdn_raw_fp16_state_only_splitv_scaled_rN(
            use_exact_gate ? nullptr : e->qkv_gate_, e->qkv_, e->alpha_, e->beta_,
            b.s, use_exact_gate ? nullptr : strata::poly::fp(b.o_norm), e->gated_, ss_buf,
            e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
            nullptr, e->rec_n_, e->snap_bits_, cfg.output_sigmoid, vsplit_wo);
        const bool ok = use_exact_gate
            ? musa_gdn_vsplit_wo_gate_decode(b.wo.p, b.wo.scale, 4096, 2048, e->gated_, ss_buf, strata::poly::fp(b.o_norm), e->qkv_gate_, 0, false, e->ao_, n, e->rms_eps_, e->st_)
            : musa_gdn_vsplit_wo_decode(b.wo.p, b.wo.scale, 4096, 2048, e->gated_, ss_buf, e->ao_, n, e->rms_eps_, e->st_);
        if (!ok) std::abort();
    }
}
#endif
"""


# ---------------------------------------------------------------------------
# 6. Unit Test Suite
# ---------------------------------------------------------------------------

class TestWaveCdm14GdnSplitV(unittest.TestCase):
    def test_r1_live_gdn_leap_structure_smem_and_routing(self) -> None:
        src = GDN_HIP.read_text(encoding="utf-8")
        errs = audit_gdn_leap_r1(src)
        self.assertEqual(errs, [], "R1 static/SMEM/barrier failures:\n" + "\n".join(errs))
        route_errs = verify_launcher_routing_with_gxx(src)
        self.assertEqual(route_errs, [], "R1 g++ launcher 16-case routing failures:\n" + "\n".join(route_errs))

    def test_r2_live_seams_env_fail_closed_and_dispatch_linkage(self) -> None:
        src = SEAMS_CPP.read_text(encoding="utf-8")
        errs = audit_seams_qwen4_r2(src)
        self.assertEqual(errs, [], "R2 seams_qwen4 env/dispatch failures:\n" + "\n".join(errs))

    def test_r3_numerical_equivalence_cct_and_counterexample_falsification(self) -> None:
        ok, output = run_numerical_oracle()
        self.assertTrue(ok, f"R3 numerical oracle failed:\n{output}")
        self.assertIn("ORACLE_OK", output)
        self.assertIn("falsified=7", output)

    def test_r4_heterogeneous_goldens_zero_false_positives(self) -> None:
        for label, gdn_g, seams_g in [
            ("GoldenA", GOLDEN_GDN_A, GOLDEN_SEAMS_A),
            ("GoldenB", GOLDEN_GDN_B, GOLDEN_SEAMS_B),
        ]:
            with self.subTest(golden=label):
                self.assertEqual(audit_gdn_leap_r1(gdn_g), [])
                self.assertEqual(verify_launcher_routing_with_gxx(gdn_g), [])
                self.assertEqual(audit_seams_qwen4_r2(seams_g), [])

    def test_r4_single_point_adversarial_mutants_all_killed(self) -> None:
        # Table of (mutant_id, target, mutator, expected_err_prefix)
        gdn_mutants: List[Tuple[str, str, str, str]] = [
            (
                "M01_DROP_FIXED_ROWS_TPL",
                "template <int V_SPLITS, int BLOCK_T, bool APPLY_GATE = true, int FIXED_ROWS = 0>",
                "template <int V_SPLITS, int BLOCK_T, bool APPLY_GATE = true>",
                "Q1_TEMPLATE_ARITY",
            ),
            (
                "M02_DROP_FIXED_ROWS_STATIC_ASSERT",
                'static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2,\n                  "FIXED_ROWS must be 0 or 2");',
                "",
                "Q1_FIXED_ROWS_STATIC_ASSERT",
            ),
            (
                "M03_DROP_S_ARGS_STRUCT",
                "__shared__ struct {",
                "struct LocalOnly {",
                "Q2_S_ARGS_MISSING",
            ),
            (
                "M04_DROP_VOLATILE_QUALIFIER",
                "const __volatile__ auto& sa = s_args;",
                "const auto& sa = s_args;",
                "Q2_VOLATILE_REF_MISSING",
            ),
            (
                "M05_DROP_S_ARGS_INIT_BARRIER",
                "    __syncthreads();\n    const __volatile__ auto& sa = s_args;",
                "    const __volatile__ auto& sa = s_args;",
                "Q2_S_ARGS_BARRIER_MISSING",
            ),
            (
                "M06_DIVERGENT_BARRIER_IN_TID0",
                "        s_args.output_sigmoid = output_sigmoid ? 1u : 0u;\n    }",
                "        s_args.output_sigmoid = output_sigmoid ? 1u : 0u;\n        __syncthreads();\n    }",
                "Q2_DIVERGENT_BARRIER",
            ),
            (
                "M07_SMEM_BLOAT_OVER_2500B",
                "    __shared__ float s_warp[8];",
                "    __shared__ float s_warp[8];\n    __shared__ float s_bloat[300];",
                "Q2_SMEM_V2_EXCEEDED",
            ),
            (
                "M08_FORBID_SHFL_DOWN_SYNC",
                "__shfl_xor_sync(0xffffffffu, o_sq, off)",
                "__shfl_down_sync(0xffffffffu, o_sq, off)",
                "Q2_FORBID_SHFL_DOWN",
            ),
            (
                "M09_FORBID_GLOBAL_ATOMIC",
                "if (g == 0) s_out[local_r] = 0.0f;",
                "if (g == 0) atomicAdd(&s_out[local_r], 1.0f);",
                "Q2_FORBID_ATOMIC_OR_FENCE",
            ),
            (
                "M10_IGNORE_FIXED_ROWS_IN_LOOP",
                "const int n_rows = (FIXED_ROWS > 0) ? FIXED_ROWS : sa.rows;\n#pragma unroll 1\n    for (int t = 0; t < n_rows; ++t)",
                "#pragma unroll 1\n    for (int t = 0; t < sa.rows; ++t)",
                "Q3_FIXED_ROWS_UNUSED",
            ),
            (
                "M11_MISROUTE_ROWS_GE2_TO_FIXED2",
                "if (rows == 2)",
                "if (rows >= 2)",
                "Q3_LAUNCHER_MISROUTE_GE",
            ),
            (
                "M12_NEVER_DISPATCH_FIXED2",
                "leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, true, 2>",
                "leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, true, 0>",
                "Q3_GXX_ROUTING_FAIL",
            ),
            (
                "M13_SS_OUT_AFTER_GATE",
                "const float o_val = s_out[tid];\n            float o_sq = o_val * o_val;",
                "const float o_val = s_out[tid] * o_norm[sa.v0 + tid] * dev_output_gate(0.0f, false);\n            float o_sq = o_val * o_val;",
                "Q4_GATED_SS_OUT_CONTAMINATION",
            ),
            (
                "M18_BAD_SEG_FORMULA",
                "const int seg = (V_SPLITS == 2) ? (sa.sub_v * 2 + (tid >> 5)) : sa.sub_v;",
                "const int seg = sa.sub_v;",
                "Q4_SEG_FORMULA_BAD",
            ),
        ]

        killed = 0
        for mid, old, new, exp_prefix in gdn_mutants:
            with self.subTest(mutant=mid):
                self.assertIn(old, GOLDEN_GDN_A, f"mutant anchor missing for {mid}")
                mut = GOLDEN_GDN_A.replace(old, new, 1 if mid != "M11_MISROUTE_ROWS_GE2_TO_FIXED2" else 4)
                errs = audit_gdn_leap_r1(mut)
                if not errs or exp_prefix == "Q3_GXX_ROUTING_FAIL":
                    errs = errs + verify_launcher_routing_with_gxx(mut)
                self.assertTrue(
                    any(e.startswith(exp_prefix) for e in errs),
                    f"Mutant {mid} survived or missed `{exp_prefix}`; got errs={errs}",
                )
                killed += 1

        seams_mutants: List[Tuple[str, str, str, str]] = [
            (
                "M14_VSPLIT_WO_DEFAULT_2",
                "if (!v || !*v) return 0;",
                "if (!v || !*v) return 2;",
                "Q5_WO_ENV_MISMATCH",
            ),
            (
                "M15_GATE_IN_SPLITV_NO_ABORT_ON_INVALID",
                '                     "(expected 0|1); refusing to guess\\n",\n'
                '                     v);\n'
                '        std::abort();',
                '                     "(expected 0|1); refusing to guess\\n",\n'
                '                     v);\n'
                '        return true;',
                "Q5_GATE_ENV_NOT_FAIL_CLOSED",
            ),
            (
                "M16_USE_EXACT_GATE_IGNORES_FLAG",
                "const bool use_exact_gate = !gate_in_splitv && (resolve_u4_dense_gdn_scale_gate_decode() != nullptr);",
                "const bool use_exact_gate = (resolve_u4_dense_gdn_scale_gate_decode() != nullptr);",
                "Q6_USE_EXACT_GATE_LINKAGE_BROKEN",
            ),
            (
                "M17_GATE_IN_SPLITV_DEFAULT_OFF",
                "if (!v || !*v || (v[0] == '1' && v[1] == '\\0')) return true;",
                "if (!v || !*v) return false;\n        if (v[0] == '1' && v[1] == '\\0') return true;",
                "Q5_GATE_ENV_VALID_MISMATCH",
            ),
        ]

        for mid, old, new, exp_prefix in seams_mutants:
            with self.subTest(mutant=mid):
                self.assertIn(old, GOLDEN_SEAMS_A, f"mutant anchor missing for {mid}")
                mut = GOLDEN_SEAMS_A.replace(old, new, 1)
                errs = audit_seams_qwen4_r2(mut)
                self.assertTrue(
                    any(e.startswith(exp_prefix) for e in errs),
                    f"Mutant {mid} survived or missed `{exp_prefix}`; got errs={errs}",
                )
                killed += 1

        self.assertEqual(killed, 18, f"expected 18/18 mutants killed, got {killed}")


if __name__ == "__main__":
    unittest.main()
