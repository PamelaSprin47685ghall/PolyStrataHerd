#!/usr/bin/env python3
"""Adversarial RED/GREEN verification suite for Wave X8-B2:
  - Multi-seq (`seqs4`, B=4/B=8) GDN PerHead128 (`WRITE_PH128`) fusion path across:
      * `features/leapquant-v3/include/leapquant/gdn_leap_gpu.hpp`
      * `features/leapquant-v3/src/gdn_leap.hip`
      * `features/leapquant-v3/src/seams_qwen4.cpp`

Constrained Combinatorial Testing (CCT) + Algorithm G coordinates:
  Ordered requirements (N = 5):
    R1_HEADER_KERNEL_SEAMS_WIRING      : header default param + body row_base/total_rows +
                                         seqs4 kernel WRITE_PH128/total_rows/mutex + launcher + seams wiring
    R2_ZERO_LMEM_AND_ZERO_RACE_STATIC  : launch_bounds(512,2), 0 atomics, 0 local stack arrays,
                                         s_warp[12..15] pointer parking + "+R" LICM guard (MUSA-only),
                                         amax > 0.0f guard
    R3_512T_MULTISEQ_PH128_LAYOUT_EXACT: real extracted `SeqBatch4` + `body` + `seqs4_musa_kernel`
                                         compiled with `g++ -std=c++20 -O2` in a 512-fiber reverse-warp
                                         ucontext CTA simulator with hi64/bit31 mmap buffers, guard
                                         sentinels, PerHead128 consumer exact dot-product check,
                                         snap 0-ULP parity, legacy single-seq total_rows==0 parity,
                                         and compile-time WRITE_Q8 && WRITE_PH128 static_assert rejection
    R4_SEAMS_FALLBACK_AND_DISPATCH     : real extracted `seams_qwen4.cpp` seqs4 branch compiled in C++20
                                         over a 16-row constrained combinatorial dispatch matrix
                                         (env x dump x raw_wo_q8 x q8_ptr x n x geom x can x arm) + call/arg order
    R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS: 18 surgical single-fault mutations (M01..M18) on the real sources must
                                         each be killed loudly by R1..R4
"""

from __future__ import annotations

import hashlib
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
GDN_HPP_PATH = REPO_ROOT / "features/leapquant-v3/include/leapquant/gdn_leap_gpu.hpp"
GDN_HIP_PATH = REPO_ROOT / "features/leapquant-v3/src/gdn_leap.hip"
SEAMS_CPP_PATH = REPO_ROOT / "features/leapquant-v3/src/seams_qwen4.cpp"

MUSA_DEFS = {"__MUSA_BUILD__": 1, "__MUSACC__": 1, "__MUSA_ARCH__": 210}
MUSA_HOST_DEFS = {"__MUSA_BUILD__": 1, "__MUSACC__": 1, "__MUSA_ARCH__": 0}
NON_MUSA_DEFS = {"__MUSA_BUILD__": 0, "__MUSACC__": 0, "__MUSA_ARCH__": 0}

BODY_NAME = "leap_q4_gdn_raw_fp16_head32_512_musa_body"
SEQS4_KERNEL_NAME = "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel"
SEQS4_LAUNCHER_NAME = "leap_q4_gdn_raw_fp16_state_only_seqs4"

ORDERED_REQS = (
    "R1_HEADER_KERNEL_SEAMS_WIRING",
    "R2_ZERO_LMEM_AND_ZERO_RACE_STATIC",
    "R3_512T_MULTISEQ_PH128_LAYOUT_EXACT",
    "R4_SEAMS_FALLBACK_AND_DISPATCH",
    "R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS",
)

BUILD_CACHE = pathlib.Path(tempfile.gettempdir()) / "herd_qa_x8b2_gdn_seqs4_ph128_cache"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Violation:
    code: str
    detail: str


# =============================================================================
# 1. Comment Stripping, Preprocessor Slicing & Delimiter-Safe Extractors
# =============================================================================

def strip_comments(src: str) -> str:
    """Strip C/C++ comments while preserving newlines and string/char literals."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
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
        elif c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> Optional[bool]:
    s = strip_comments(expr).strip()
    if not s:
        return None
    if s in ("0", "1"):
        return s == "1"

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        if name in defs:
            return "1" if defs[name] != 0 else "0"
        return "__UNK__"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, s)
    for k, v in defs.items():
        s = re.sub(rf"\b{re.escape(k)}\b", str(v), s)
    if "__UNK__" in s:
        return None
    cleaned = re.sub(r"\b(?:0x[0-9a-fA-F]+|\d+)\b", "", s)
    if re.search(r"[A-Za-z_]\w*", cleaned):
        return None
    py_expr = s.replace("&&", " and ").replace("||", " or ")
    py_expr = re.sub(r"!(?!=)", " not ", py_expr)
    try:
        return bool(eval(py_expr, {"__builtins__": {}}, {}))
    except Exception:
        return None


def preprocess_view(src: str, defs: Dict[str, int]) -> str:
    """Resolve #if/#ifdef/#ifndef/#elif/#else/#endif for known macros; keep unknown guards."""
    lines = src.splitlines(keepends=True)
    # stack entry: (parent_active, branch_taken, cur_active, resolved)
    stack: List[Tuple[bool, bool, bool, bool]] = []
    out: List[str] = []
    for line in lines:
        m = re.match(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", line)
        if not m:
            if all(st[2] for st in stack):
                out.append(line)
            else:
                out.append("\n")
            continue
        kw, rest = m.group(1), m.group(2).strip()
        parent_active = all(st[2] for st in stack)
        if kw in ("if", "ifdef", "ifndef"):
            if kw == "ifdef":
                tok = rest.split()[0] if rest.split() else ""
                val = (defs[tok] != 0) if tok in defs else None
            elif kw == "ifndef":
                tok = rest.split()[0] if rest.split() else ""
                val = (defs[tok] == 0) if tok in defs else None
            else:
                val = _eval_pp_expr(rest, defs)
            if val is None:
                stack.append((parent_active, False, parent_active, False))
                out.append(line if parent_active else "\n")
            else:
                cur = parent_active and val
                stack.append((parent_active, val, cur, True))
                out.append("\n")
        elif kw == "elif":
            if not stack:
                out.append("\n")
                continue
            p_act, taken, _, resolved = stack.pop()
            if not resolved:
                stack.append((p_act, False, p_act, False))
                out.append(line if p_act else "\n")
            else:
                val = _eval_pp_expr(rest, defs)
                if taken or val is None:
                    stack.append((p_act, taken, False, True))
                else:
                    stack.append((p_act, taken or val, p_act and val, True))
                out.append("\n")
        elif kw == "else":
            if not stack:
                out.append("\n")
                continue
            p_act, taken, _, resolved = stack.pop()
            if not resolved:
                stack.append((p_act, False, p_act, False))
                out.append(line if p_act else "\n")
            else:
                stack.append((p_act, True, p_act and (not taken), True))
                out.append("\n")
        elif kw == "endif":
            if not stack:
                out.append("\n")
                continue
            p_act, _, _, resolved = stack.pop()
            out.append(line if (not resolved and p_act) else "\n")
    return "".join(out)


def find_matching_delim(s: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(s)
    while i < n:
        c = s[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if s[i] == "\\":
                    i += 2
                    continue
                if s[i] == q:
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


def extract_function_def(src: str, name: str, require_template: bool = False) -> Optional[Tuple[str, str, str]]:
    """Return (full_text_with_template_prefix, params_str, body_str) for function definition `name`."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        po = m.end() - 1
        pc = find_matching_delim(src, po, "(", ")")
        if pc < 0:
            continue
        tail = src[pc + 1 : pc + 120]
        bm = re.match(r"^\s*(?:noexcept\s*)?\{", tail)
        if not bm:
            continue
        bo = pc + 1 + bm.end() - 1
        bc = find_matching_delim(src, bo, "{", "}")
        if bc < 0:
            continue
        pre_start = max(0, m.start() - 700)
        chunk = src[pre_start : m.start()]
        if require_template:
            tms = list(re.finditer(r"\btemplate\s*<", chunk))
            if not tms:
                continue
            start = pre_start + tms[-1].start()
        else:
            # Walk back to start of line or preceding template<>
            ln_start = src.rfind("\n", 0, m.start()) + 1
            tms = list(re.finditer(r"\btemplate\s*<", src[max(0, m.start() - 400) : m.start()]))
            if tms and ";" not in src[max(0, m.start() - 400) + tms[-1].start() : m.start()]:
                start = max(0, m.start() - 400) + tms[-1].start()
            else:
                start = ln_start
        return src[start : bc + 1], src[po + 1 : pc], src[bo : bc + 1]
    return None


def extract_function_decl(src: str, name: str) -> Optional[str]:
    """Return parameter list string for a prototype declaration `void name(...);`."""
    pat = re.compile(rf"\bvoid\s+{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        po = m.end() - 1
        pc = find_matching_delim(src, po, "(", ")")
        if pc < 0:
            continue
        tail = src[pc + 1 : pc + 40].lstrip()
        if tail.startswith(";"):
            return src[po + 1 : pc]
    return None


def extract_seams_seqs4_block(seams_src: str) -> Optional[str]:
    """Extract the `if (fn != nullptr && fn(...))` block around the real call to `leap_q4_gdn_raw_fp16_state_only_seqs4(`."""
    for m_call in re.finditer(rf"\b{re.escape(SEQS4_LAUNCHER_NAME)}\s*\(", seams_src):
        call_pos = m_call.start()
        anchor = seams_src.rfind("if (fn != nullptr", 0, call_pos)
        if anchor < 0:
            anchor = seams_src.rfind("if (fn &&", 0, call_pos)
        if anchor < 0:
            continue
        po = seams_src.find("(", anchor)
        pc = find_matching_delim(seams_src, po, "(", ")")
        if pc < 0:
            continue
        bo = seams_src.find("{", pc)
        if bo < 0 or bo > call_pos:
            continue
        bc = find_matching_delim(seams_src, bo, "{", "}")
        if bc < 0 or bc < call_pos:
            continue
        return seams_src[bo : bc + 1]
    return None


def find_local_stack_arrays(body: str) -> List[str]:
    """Detect non-__shared__ stack array declarations that risk LMEM spill on mp_21."""
    hits: List[str] = []
    # Match declarations like `float foo[4];`, `uint32_t bar[8] = ...;`
    decl_re = re.compile(
        r"(?m)^(?P<indent>[ \t]*)(?P<qual>(?:(?:const|volatile|static|__shared__|constexpr)\s+)*)"
        r"(?P<ty>(?:unsigned\s+|signed\s+|std::)?(?:float|double|int|uint8_t|uint16_t|uint32_t|uint64_t|"
        r"int8_t|int16_t|int32_t|int64_t|bool|char|uint4|float4|__half|__half2))\s+"
        r"(?P<name>[A-Za-z_]\w*)\s*\[(?P<sz>[^\]]+)\]\s*(?:=|;)"
    )
    for m in decl_re.finditer(body):
        qual = m.group("qual")
        if "__shared__" in qual or "constexpr" in qual:
            continue
        hits.append(f"{m.group('ty')} {m.group('name')}[{m.group('sz')}]")
    return hits


def split_top_level_args(arg_str: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    p_d = a_d = b_d = 0
    for ch in arg_str:
        if ch == "(":
            p_d += 1
        elif ch == ")":
            p_d -= 1
        elif ch == "<":
            a_d += 1
        elif ch == ">":
            a_d = max(0, a_d - 1)
        elif ch == "[":
            b_d += 1
        elif ch == "]":
            b_d -= 1
        if ch == "," and p_d == 0 and a_d == 0 and b_d == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


# =============================================================================
# 2. Static Auditors: R1 (Wiring) & R2 (Zero-LMEM / Zero-Race / Portability)
# =============================================================================

def audit_r1_wiring(hpp_raw: str, hip_raw: str, seams_raw: str) -> List[Violation]:
    errs: List[Violation] = []
    hpp_clean = strip_comments(hpp_raw)
    hip_musa = strip_comments(preprocess_view(hip_raw, MUSA_DEFS))
    seams_musa = strip_comments(preprocess_view(seams_raw, MUSA_DEFS))

    # 1.1 Header declaration: trailing `bool write_ph128 = false`
    hpp_params = extract_function_decl(hpp_clean, SEQS4_LAUNCHER_NAME)
    if hpp_params is None:
        errs.append(Violation("R1_HPP_DECL_MISSING", f"{SEQS4_LAUNCHER_NAME} declaration missing in gdn_leap_gpu.hpp"))
    else:
        p_list = split_top_level_args(hpp_params)
        if not p_list or not re.fullmatch(r"bool\s+\w+\s*=\s*false", p_list[-1]):
            errs.append(Violation(
                "R1_HPP_DEFAULT_PH128_MISSING",
                f"{SEQS4_LAUNCHER_NAME} header must end with `bool write_ph128 = false` (got tail: {p_list[-1:]!r})",
            ))

    # 1.2 Body signature & global row/total_rows indexing
    body_def = extract_function_def(hip_musa, BODY_NAME, require_template=True)
    if body_def is None:
        errs.append(Violation("R1_BODY_MISSING", f"{BODY_NAME} missing in MUSA view"))
    else:
        _, b_params, b_body = body_def
        bp = split_top_level_args(b_params)
        if len(bp) < 2 or not (
            re.search(r"\bint\s+ph128_row_base\s*=\s*0\b", bp[-2])
            and re.search(r"\bint\s+ph128_total_rows\s*=\s*0\b", bp[-1])
        ):
            errs.append(Violation(
                "R1_BODY_PH128_PARAMS_MISSING",
                f"{BODY_NAME} must append `int ph128_row_base = 0, int ph128_total_rows = 0` (got tail: {bp[-2:]!r})",
            ))
        if "ph128_row_base" not in b_body or "ph128_total_rows" not in b_body:
            errs.append(Violation(
                "R1_BODY_PH128_PARAMS_UNUSED",
                f"{BODY_NAME} must use `ph128_row_base` and `ph128_total_rows` inside WRITE_PH128 indexing",
            ))

    # 1.3 seqs4 kernel template param `bool WRITE_PH128 = false`, `int total_rows = 0`, mutex static_assert, launch wiring
    k_def = extract_function_def(hip_musa, SEQS4_KERNEL_NAME, require_template=True)
    if k_def is None:
        errs.append(Violation("R1_SEQS4_KERNEL_MISSING", f"{SEQS4_KERNEL_NAME} missing in MUSA view"))
    else:
        k_full, k_params, k_body = k_def
        tm = re.search(r"template\s*<([^>]+)>", k_full)
        tparams = split_top_level_args(tm.group(1)) if tm else []
        if len(tparams) < 3 or not re.search(r"\bbool\s+WRITE_PH128\s*=\s*false\b", tparams[2]):
            errs.append(Violation(
                "R1_SEQS4_KERNEL_TPL_MISSING",
                f"{SEQS4_KERNEL_NAME} must declare 3rd template param `bool WRITE_PH128 = false` (got {tparams!r})",
            ))
        kp = split_top_level_args(k_params)
        if not kp or not re.search(r"\bint\s+total_rows\s*=\s*0\b", kp[-1]):
            errs.append(Violation(
                "R1_SEQS4_KERNEL_TOTAL_ROWS_MISSING",
                f"{SEQS4_KERNEL_NAME} must append `int total_rows = 0` (got tail: {kp[-1:]!r})",
            ))
        if not re.search(r"static_assert\s*\(\s*!\s*\(\s*WRITE_Q8\s*&&\s*WRITE_PH128\s*\)", k_body):
            errs.append(Violation(
                "R1_SEQS4_KERNEL_MUTEX_ASSERT_MISSING",
                f"{SEQS4_KERNEL_NAME} must static_assert(!(WRITE_Q8 && WRITE_PH128))",
            ))
        # Must pass WRITE_PH128 to body template and first, total_rows to body args
        bm = re.search(rf"{BODY_NAME}\s*<([^>]+)>\s*\(", k_body)
        if not bm or "WRITE_PH128" not in bm.group(1):
            errs.append(Violation(
                "R1_SEQS4_BODY_CALL_NO_PH128",
                f"{SEQS4_KERNEL_NAME} must forward `WRITE_PH128` template arg to {BODY_NAME}",
            ))
        else:
            call_po = bm.end() - 1
            call_pc = find_matching_delim(k_body, call_po, "(", ")")
            call_args = split_top_level_args(k_body[call_po + 1 : call_pc]) if call_pc > call_po else []
            if len(call_args) < 20 or "first" not in call_args[-2] or "total_rows" not in call_args[-1]:
                errs.append(Violation(
                    "R1_SEQS4_BODY_CALL_MISSING_OFFSETS",
                    f"{SEQS4_KERNEL_NAME} must pass `(..., first, total_rows)` to {BODY_NAME} (got tail: {call_args[-2:]!r})",
                ))

    # 1.4 Host launcher `leap_q4_gdn_raw_fp16_state_only_seqs4`
    l_def = extract_function_def(hip_musa, SEQS4_LAUNCHER_NAME, require_template=False)
    if l_def is None:
        errs.append(Violation("R1_LAUNCHER_MISSING", f"{SEQS4_LAUNCHER_NAME} missing in gdn_leap.hip"))
    else:
        _, l_params, l_body = l_def
        lp = split_top_level_args(l_params)
        if not lp or not re.search(r"\bbool\s+write_ph128\b", lp[-1]):
            errs.append(Violation(
                "R1_LAUNCHER_PARAM_MISSING",
                f"{SEQS4_LAUNCHER_NAME} definition must accept trailing `bool write_ph128` (got tail: {lp[-1:]!r})",
            ))
        lm = re.search(rf"{SEQS4_KERNEL_NAME}\s*<\s*false\s*,\s*true\s*,\s*true\s*>\s*<<<[^>]+>>>\s*\(", l_body)
        if not lm:
            errs.append(Violation(
                "R1_LAUNCHER_PH128_DISPATCH_MISSING",
                f"{SEQS4_LAUNCHER_NAME} must launch `{SEQS4_KERNEL_NAME}<false, true, true>` when write_ph128 is true",
            ))
        else:
            l_po = lm.end() - 1
            l_pc = find_matching_delim(l_body, l_po, "(", ")")
            l_args = split_top_level_args(l_body[l_po + 1 : l_pc]) if l_pc > l_po else []
            if len(l_args) != 14 or l_args[4] != "nullptr" or l_args[8] != "out_xq" or l_args[13] != "rows":
                errs.append(Violation(
                    "R1_LAUNCHER_PH128_ARGS_BAD",
                    f"{SEQS4_LAUNCHER_NAME} `<false, true, true>` launch must pass 14 args with arg[4]=`nullptr`, arg[8]=`out_xq`, arg[13]=`rows` (got len={len(l_args)}, args4={l_args[4:5]!r}, tail={l_args[-2:]!r})",
                ))
        if not re.search(rf"{SEQS4_KERNEL_NAME}\s*<\s*true\s*,\s*true\s*>\s*<<<", l_body):
            errs.append(Violation(
                "R1_LAUNCHER_LEGACY_Q8_PATH_LOST",
                f"{SEQS4_LAUNCHER_NAME} must preserve `<true, true>` Q8_1 dispatch when write_ph128 is false",
            ))
        if not re.search(rf"{SEQS4_KERNEL_NAME}\s*<\s*false\s*,\s*true\s*>\s*<<<", l_body):
            errs.append(Violation(
                "R1_LAUNCHER_LEGACY_FP32_PATH_LOST",
                f"{SEQS4_LAUNCHER_NAME} must preserve `<false, true>` FP32-only dispatch when write_ph128 is false and out_xq is null",
            ))
        if not re.search(r"require_arg\s*\([^;]*out_xq\s*!=\s*nullptr", l_body):
            errs.append(Violation(
                "R1_LAUNCHER_PH128_NULL_GUARD_MISSING",
                f"{SEQS4_LAUNCHER_NAME} must guard `out_xq != nullptr` via require_arg when write_ph128 is true",
            ))

    # 1.5 seams_qwen4.cpp seqs4 block wiring.
    # Current structure (supersedes the pre-refactor inline form): the seqs4 block calls the
    # shared helper `q4_ph128_decide(...)` and arms via `ph128.arm(...)`; the resolve_can/arm
    # lookups and the opt_.dump / q8_ / geometry guards live inside that helper definition.
    s_blk = extract_seams_seqs4_block(seams_musa)
    if s_blk is None:
        errs.append(Violation("R1_SEAMS_SEQS4_BLOCK_MISSING", "Could not locate seqs4 dispatch block in seams_qwen4.cpp"))
    else:
        ph_def = extract_function_def(seams_musa, "q4_ph128_decide", require_template=False)
        ph_body = ph_def[0] if ph_def else ""
        for req_tok, code in (
            ("musa_wo_perhead128_enabled", "R1_SEAMS_MISSING_ENV_CHECK"),
            ("q8_", "R1_SEAMS_MISSING_Q8_GUARD"),
        ):
            if req_tok not in s_blk:
                errs.append(Violation(code, f"seams_qwen4.cpp seqs4 block missing `{req_tok}`"))
        if "q4_ph128_decide(" not in s_blk:
            errs.append(Violation("R1_SEAMS_MISSING_DECIDE_CALL", "seams_qwen4.cpp seqs4 block missing `q4_ph128_decide(` call"))
        if "ph128.arm(" not in s_blk:
            errs.append(Violation("R1_SEAMS_MISSING_ARM_CALL", "seams_qwen4.cpp seqs4 block missing `ph128.arm(` call"))
        for req_tok, code in (
            ("resolve_can_perhead128_wo", "R1_SEAMS_MISSING_CAN_RESOLVE"),
            ("resolve_arm_pending_perhead128", "R1_SEAMS_MISSING_ARM_RESOLVE"),
            ("opt_.dump", "R1_SEAMS_MISSING_DUMP_GUARD"),
        ):
            if req_tok not in ph_body:
                errs.append(Violation(code, f"seams_qwen4.cpp q4_ph128_decide missing `{req_tok}`"))
        # Verify call to leap_q4_gdn_raw_fp16_state_only_seqs4 passes 16 arguments (including write_ph128)
        cm = re.search(rf"{SEQS4_LAUNCHER_NAME}\s*\(", s_blk)
        if cm:
            c_po = cm.end() - 1
            c_pc = find_matching_delim(s_blk, c_po, "(", ")")
            c_args = split_top_level_args(s_blk[c_po + 1 : c_pc]) if c_pc > c_po else []
            if len(c_args) < 16:
                errs.append(Violation(
                    "R1_SEAMS_LAUNCHER_MISSING_PH128_ARG",
                    f"seams_qwen4.cpp seqs4 call to {SEQS4_LAUNCHER_NAME} passes {len(c_args)} args (expected 16 with use_ph128)",
                ))

    return errs


def audit_r2_zero_lmem_and_guards(hip_raw: str) -> List[Violation]:
    errs: List[Violation] = []
    hip_musa = strip_comments(preprocess_view(hip_raw, MUSA_DEFS))
    hip_musa_host = strip_comments(preprocess_view(hip_raw, MUSA_HOST_DEFS))
    hip_non = strip_comments(preprocess_view(hip_raw, NON_MUSA_DEFS))

    k_def = extract_function_def(hip_musa, SEQS4_KERNEL_NAME, require_template=True)
    b_def = extract_function_def(hip_musa, BODY_NAME, require_template=True)
    if k_def is None or b_def is None:
        errs.append(Violation("R2_DEFS_MISSING", "Missing seqs4 kernel or body in MUSA view"))
        return errs

    k_full, _, k_body = k_def
    _, _, b_body = b_def

    if not re.search(r"__launch_bounds__\s*\(\s*512\s*,\s*2\s*\)", k_full):
        errs.append(Violation("R2_LAUNCH_BOUNDS_BROKEN", f"{SEQS4_KERNEL_NAME} must keep __launch_bounds__(512, 2)"))

    for name, txt in ((SEQS4_KERNEL_NAME, k_body), (BODY_NAME, b_body)):
        if re.search(r"\batomic\w*\s*\(", txt):
            errs.append(Violation("R2_ATOMIC_FORBIDDEN", f"{name} contains forbidden atomic*()"))
        arrs = find_local_stack_arrays(txt)
        if arrs:
            errs.append(Violation("R2_LOCAL_STACK_ARRAY_LMEM", f"{name} declares local stack array(s): {arrs}"))

    # Wave X12-A (superseded X5-P0 s_warp[12..15] generic-ptr parking): require either X12-A native
    # addrspace(1) single-barrier s_out PH128 OR legacy X5-P0 parking, while enforcing 0 host "+R" leaks.
    is_x12a = ("s_out[tid] = val;" in b_body and "const volatile uint32_t*" not in b_body)
    if not is_x12a:
        if "s_warp + 12" not in b_body or "const volatile uint32_t*" not in b_body:
            errs.append(Violation("R2_PTR_PARK_REGRESSED", f"{BODY_NAME} lost s_warp[12..15] volatile pointer parking"))
        if not re.search(r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*ph_tid\s*\)\s*,\s*"\+R"\s*\(\s*ph_h\s*\)', b_body):
            errs.append(Violation("R2_LICM_BARRIER_REGRESSED", f"{BODY_NAME} lost `+R` LICM barrier on ph_tid/ph_h"))
    if "amax > 0.0f" not in b_body:
        errs.append(Violation("R2_AMAX_ZERO_GUARD_MISSING", f"{BODY_NAME} missing `amax > 0.0f` guard"))

    # Ensure MUSA host pass (__MUSA_BUILD__=1, __MUSA_ARCH__=0) does NOT leak ANY MUSA device `"+R"` constraint
    b_host = extract_function_def(hip_musa_host, BODY_NAME, require_template=True)
    if b_host is None:
        errs.append(Violation("R2_MUSA_HOST_BODY_MISSING", f"{BODY_NAME} missing in MUSA host pass view"))
    elif '"+R"' in b_host[2]:
        errs.append(Violation(
            "R2_MUSA_HOST_PLUS_R_LEAK",
            f"{BODY_NAME} leaks MUSA device `\"+R\"` constraint into __MUSA_ARCH__==0 host pass view",
        ))
    # Ensure non-MUSA view does not leak "+R" MUSA constraint either
    b_non = extract_function_def(hip_non, BODY_NAME, require_template=True)
    if b_non is not None and '"+R"' in b_non[2]:
        errs.append(Violation("R2_NON_MUSA_PLUS_R_LEAK", f"{BODY_NAME} leaks MUSA `\"+R\"` constraint into non-MUSA view"))

    return errs


# =============================================================================
# 3. R3: Real-Source 512-Fiber Multi-Seq PerHead128 C++20 Execution Harness
# =============================================================================

def _adapt_device_code_for_fiber_sim(code: str) -> str:
    s = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", code)
    s = re.sub(r"\b(?:__global__|__device__|__forceinline__|__restrict__)\b", "", s)
    s = re.sub(r"^\s*#\s*pragma\s+unroll[^\n]*$", "", s, flags=re.M)
    s = s.replace('"+R"', '"+r"')
    # All 512 fibers share one OS thread; `static` gives identical per-CTA shared memory
    # and is reset/poisoned via explicit helper? Wait: we poison static SMEM between CTAs by
    # relying on kernel writes + static persists across CTAs which even catches stale SMEM leaks!
    s = re.sub(r"\b__shared__\b", "static", s)
    return s


def _extract_struct_and_helpers(hip_musa: str) -> str:
    parts: List[str] = []
    sm = re.search(r"\bstruct\s+SeqBatch4\s*\{", hip_musa)
    if not sm:
        raise RuntimeError("Could not find `struct SeqBatch4` in gdn_leap.hip")
    bo = hip_musa.find("{", sm.start())
    bc = find_matching_delim(hip_musa, bo, "{", "}")
    parts.append(hip_musa[sm.start() : bc + 2])  # includes trailing `;`
    for fn in ("seq4_first", "seq4_rows", "seq4_state", "seq4_snap"):
        fd = extract_function_def(hip_musa, fn, require_template=False)
        if fd is None:
            raise RuntimeError(f"Could not extract helper `{fn}` from gdn_leap.hip")
        parts.append(fd[0])
    return _adapt_device_code_for_fiber_sim("\n\n".join(parts))


FIBER_HARNESS_PRELUDE = r'''
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sys/mman.h>
#include <ucontext.h>
#include <vector>

struct dim3_sim { unsigned x = 0, y = 0, z = 0; };
struct uint4 { uint32_t x, y, z, w; };
struct float4 { float x, y, z, w; };
struct __half { uint16_t bits; };
struct __half2 { uint16_t lo, hi; };

static dim3_sim threadIdx{0, 0, 0};
static dim3_sim blockIdx{0, 0, 0};

constexpr int kHeadDim = 128;
constexpr std::size_t kRawFp16HeadFloats = (std::size_t(kHeadDim) * std::size_t(kHeadDim)) / 2u;

struct LeapQ8Block { uint16_t d, s; int8_t qs[32]; };
namespace strata::kernels {
inline float q8_1_finite(float x) { return x; }
inline float q81_div(float a, float b) { return a / b; }
inline int8_t q8_1_quant(float, float, float) { return 0; }
}

static inline uint32_t f2u(float f) { return std::bit_cast<uint32_t>(f); }
static inline float u2f(uint32_t u) { return std::bit_cast<float>(u); }

static inline uint16_t f32_to_f16(float f) {
    uint32_t x = f2u(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xffu;
    uint32_t mant = x & 0x7fffffu;
    if (exp == 255u) return uint16_t(sign | (mant ? (0x7e00u | (mant >> 13)) : 0x7c00u));
    int ne = int(exp) - 127 + 15;
    if (ne >= 31) return uint16_t(sign | 0x7c00u);
    if (ne <= 0) {
        if (ne < -10) return uint16_t(sign);
        mant |= 0x800000u;
        int sh = 14 - ne;
        uint32_t hm = mant >> sh;
        uint32_t rem = mant & ((1u << sh) - 1u);
        uint32_t hw = 1u << (sh - 1);
        if (rem > hw || (rem == hw && (hm & 1u))) hm++;
        return uint16_t(sign | hm);
    }
    uint32_t hm = mant >> 13;
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        hm++;
        if (hm == 0x400u) { hm = 0; if (++ne >= 31) return uint16_t(sign | 0x7c00u); }
    }
    return uint16_t(sign | (uint32_t(ne) << 10) | hm);
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    if (exp == 0u) {
        if (mant == 0u) return u2f(sign);
        int e = -14;
        while ((mant & 0x400u) == 0u) { mant <<= 1; --e; }
        mant &= 0x3ffu;
        return u2f(sign | (uint32_t(e + 127) << 23) | (mant << 13));
    }
    if (exp == 31u) return u2f(sign | 0x7f800000u | (mant << 13));
    return u2f(sign | ((exp + 112u) << 23) | (mant << 13));
}

static inline __half __float2half(float f) { return {f32_to_f16(f)}; }
static inline uint16_t __half_as_ushort(__half h) { return h.bits; }
static inline int __float2int_rn(float x) { return int(std::nearbyintf(x)); }
static inline float musa_fold_sum128_lane(const float* sq, int lane) {
    return ((sq[lane] + sq[lane + 16]) + (sq[lane + 32] + sq[lane + 48])) +
           ((sq[lane + 64] + sq[lane + 80]) + (sq[lane + 96] + sq[lane + 112]));
}

namespace herd::musa_math {
static inline float rsqrtf_fast(float x) { return 1.0f / std::sqrt(x); }
static inline float rcpf_fast(float x) { return 1.0f / x; }
static inline float sigmoidf_fast(float x) { return 1.0f / (1.0f + std::exp(-x)); }
}

static inline float dev_sigmoid(float x) { return herd::musa_math::sigmoidf_fast(x); }
static inline float dev_output_gate(float x, bool sigmoid_gate) {
    const float sig = dev_sigmoid(x);
    return sigmoid_gate ? sig : (x * sig);
}

static inline bool leap_snap_hit(unsigned snaps, int row) {
    return row >= 0 && row < 32 && ((snaps >> row) & 1u) != 0u;
}
static inline std::size_t leap_snap_off(std::size_t stride, unsigned snaps, int row) {
    return std::size_t(__builtin_popcount(snaps & ((1u << row) - 1u))) * stride;
}
static inline float* leap_snap_of(float* snap, std::size_t stride, unsigned snaps, int row) {
    if (!snap || row < 0 || row >= 31 || ((snaps >> row) & 1u) == 0u) return nullptr;
    const unsigned slot = static_cast<unsigned>(__builtin_popcount(snaps & ((1u << row) - 1u)));
    return snap + std::size_t(slot) * stride;
}

static inline float raw_fp16_dot8_decay(uint4 w, float dc, const float* k8) {
    uint32_t words[4] = {w.x, w.y, w.z, w.w};
    float p = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float f0 = f16_to_f32(uint16_t(words[i] & 0xffffu)) * dc;
        float f1 = f16_to_f32(uint16_t(words[i] >> 16)) * dc;
        p = (i == 0) ? (f0 * k8[0]) : std::fma(f0, k8[2 * i], p);
        p = std::fma(f1, k8[2 * i + 1], p);
    }
    return p;
}

static inline uint4 raw_fp16_update8_dotq(uint4 w, float dc, float delta,
                                          const float* k8, const float* q8, float& o_acc) {
    uint32_t words[4] = {w.x, w.y, w.z, w.w};
    for (int i = 0; i < 4; ++i) {
        float f0 = f16_to_f32(uint16_t(words[i] & 0xffffu)) * dc;
        float nv0 = std::fma(delta, k8[2 * i], f0);
        o_acc = std::fma(nv0, q8[2 * i], o_acc);
        float f1 = f16_to_f32(uint16_t(words[i] >> 16)) * dc;
        float nv1 = std::fma(delta, k8[2 * i + 1], f1);
        o_acc = std::fma(nv1, q8[2 * i + 1], o_acc);
        words[i] = uint32_t(f32_to_f16(nv0)) | (uint32_t(f32_to_f16(nv1)) << 16);
    }
    return {words[0], words[1], words[2], words[3]};
}

enum class FiberState { READY, WAIT_CTA, WAIT_SHFL, DONE };

struct FiberCta {
    static constexpr int kMaxT = 512;
    static constexpr std::size_t kStackBytes = 32768;
    int n_threads = 0;
    int cur_tid = -1;
    int cta_waiting = 0;
    int done_cnt = 0;
    int warp_waiting[16] = {};
    float shfl_in[kMaxT] = {};
    int shfl_lane_mask[kMaxT] = {};
    float shfl_out[kMaxT] = {};
    FiberState st[kMaxT] = {};
    ucontext_t main_ctx{};
    ucontext_t ctx[kMaxT]{};
    std::vector<uint8_t> stacks;
    std::function<void()> body;

    static void entry(int tid);
};

static FiberCta* g_fcta = nullptr;

void FiberCta::entry(int tid) {
    g_fcta->body();
    g_fcta->st[tid] = FiberState::DONE;
    g_fcta->done_cnt++;
    swapcontext(&g_fcta->ctx[tid], &g_fcta->main_ctx);
}

static void __syncthreads() {
    auto* f = g_fcta;
    int t = f->cur_tid;
    f->st[t] = FiberState::WAIT_CTA;
    f->cta_waiting++;
    if (f->cta_waiting == f->n_threads) {
        for (int i = 0; i < f->n_threads; ++i) {
            if (f->st[i] == FiberState::WAIT_CTA) f->st[i] = FiberState::READY;
        }
        f->cta_waiting = 0;
    }
    swapcontext(&f->ctx[t], &f->main_ctx);
}

static float __shfl_xor_sync(uint32_t /*mask*/, float val, int lane_mask) {
    auto* f = g_fcta;
    int t = f->cur_tid;
    int w = t >> 5;
    f->shfl_in[t] = val;
    f->shfl_lane_mask[t] = lane_mask;
    f->st[t] = FiberState::WAIT_SHFL;
    f->warp_waiting[w]++;
    if (f->warp_waiting[w] == 32) {
        int base = w << 5;
        for (int l = 0; l < 32; ++l) {
            int src = base + (l ^ f->shfl_lane_mask[base + l]);
            f->shfl_out[base + l] = f->shfl_in[src];
            f->st[base + l] = FiberState::READY;
        }
        f->warp_waiting[w] = 0;
    }
    swapcontext(&f->ctx[t], &f->main_ctx);
    return f->shfl_out[t];
}

static void run_cta(int n_threads, unsigned bx, unsigned by, std::function<void()> fn) {
    static FiberCta cta;
    if (cta.stacks.size() < std::size_t(FiberCta::kMaxT) * FiberCta::kStackBytes) {
        cta.stacks.resize(std::size_t(FiberCta::kMaxT) * FiberCta::kStackBytes);
    }
    cta.n_threads = n_threads;
    cta.cta_waiting = 0;
    cta.done_cnt = 0;
    std::memset(cta.warp_waiting, 0, sizeof(cta.warp_waiting));
    cta.body = std::move(fn);
    g_fcta = &cta;
    blockIdx = {bx, by, 0};

    for (int i = 0; i < n_threads; ++i) {
        cta.st[i] = FiberState::READY;
        getcontext(&cta.ctx[i]);
        cta.ctx[i].uc_stack.ss_sp = cta.stacks.data() + std::size_t(i) * FiberCta::kStackBytes;
        cta.ctx[i].uc_stack.ss_size = FiberCta::kStackBytes;
        cta.ctx[i].uc_link = &cta.main_ctx;
        makecontext(&cta.ctx[i], reinterpret_cast<void (*)()>(FiberCta::entry), 1, i);
    }

    // Adversarial reverse-warp scheduling to expose missing RAW/WAR barriers or divergent syncs
    while (cta.done_cnt < n_threads) {
        bool progressed = false;
        const int n_warps = n_threads >> 5;
        for (int w = n_warps - 1; w >= 0; --w) {
            for (int l = 31; l >= 0; --l) {
                int i = (w << 5) | l;
                if (cta.st[i] == FiberState::READY) {
                    cta.cur_tid = i;
                    threadIdx = {unsigned(i), 0, 0};
                    swapcontext(&cta.main_ctx, &cta.ctx[i]);
                    progressed = true;
                }
            }
        }
        if (!progressed) {
            std::fprintf(stderr, "DEADLOCK: divergent __syncthreads() or __shfl_xor_sync() "
                                 "(bx=%u by=%u done=%d cta_wait=%d)\n",
                         bx, by, cta.done_cnt, cta.cta_waiting);
            std::exit(91);
        }
    }
}

static uint32_t g_rng = 0x13579bdfu;
static inline uint32_t next_u32() {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}
static inline float rand_f(float lo, float hi) {
    float u = float(next_u32() >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

// Allocate real buffer at (addr >> 32) != 0 && (addr & 0x80000000ULL) != 0 with front/back guard pages/bytes
static uint8_t* alloc_hi64_guarded(std::size_t payload_bytes, std::size_t guard_bytes,
                                   uint8_t sentinel, std::size_t* out_map_len, void** out_map_base) {
    const std::size_t total = payload_bytes + 2u * guard_bytes;
    const std::size_t map_len = (total + 4096u + 4095u) & ~std::size_t(4095u);
    const uintptr_t hints[] = {
        0x000055aa80000000ULL,
        0x0000623480000000ULL,
        0x0000345680000000ULL,
        0x0000123480000000ULL,
    };
    void* chosen_raw = nullptr;
    for (uintptr_t hint : hints) {
        void* p = mmap(reinterpret_cast<void*>(hint), map_len, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            uintptr_t a = reinterpret_cast<uintptr_t>(p);
            if ((a >> 32) != 0u && (a & 0x80000000ULL) != 0u) {
                *out_map_len = map_len;
                *out_map_base = p;
                chosen_raw = p;
                break;
            }
            munmap(p, map_len);
        }
    }
    if (!chosen_raw) {
        const std::size_t big = std::size_t(0x80000000ULL) + map_len + 0x10000ULL;
        void* p = mmap(nullptr, big, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) std::exit(98);
        uintptr_t a = reinterpret_cast<uintptr_t>(p);
        uintptr_t ch = (a & 0x80000000ULL) ? a : ((a + 0x80000000ULL) & ~uintptr_t(4095u));
        *out_map_len = big;
        *out_map_base = p;
        chosen_raw = reinterpret_cast<void*>(ch);
    }
    auto* raw = static_cast<uint8_t*>(chosen_raw);
    std::memset(raw, sentinel, total);
    return raw + guard_bytes;
}

static bool check_guards(const uint8_t* payload, std::size_t payload_bytes, std::size_t guard_bytes,
                         uint8_t sentinel, const char* tag) {
    const uint8_t* pre = payload - guard_bytes;
    const uint8_t* post = payload + payload_bytes;
    for (std::size_t i = 0; i < guard_bytes; ++i) {
        if (pre[i] != sentinel) {
            std::fprintf(stderr, "GUARD PRE CORRUPT [%s] offset=-%zu got=0x%02x exp=0x%02x\n",
                         tag, guard_bytes - i, pre[i], sentinel);
            return false;
        }
        if (post[i] != sentinel) {
            std::fprintf(stderr, "GUARD POST CORRUPT [%s] offset=+%zu got=0x%02x exp=0x%02x\n",
                         tag, i, post[i], sentinel);
            return false;
        }
    }
    return true;
}
'''

FIBER_HARNESS_MAIN = r'''
struct MultiSeqCase {
    const char* name;
    int n_seq;
    int first[4];
    int rows[4];
    int total_rows;
    int k_heads;
    int v_heads;
    int head_list[8]; // negative-terminated; if head_list[0] < 0 run all [0..v_heads-1]
    uint8_t snap_mask;
    bool output_sigmoid;
    int dist_id; // 0=normal, 1=all_zero, 2=mixed_zero_sat_normal
    bool pass_nonnull_out_sentinel; // verify WRITE_PH128=true never writes `out` even if non-null passed
};

static bool run_multiseq_case(const MultiSeqCase& tc) {
    const int k_heads = tc.k_heads;
    const int v_heads = tc.v_heads;
    const int total_rows = tc.total_rows;
    const std::size_t row_n = std::size_t(2 * k_heads + v_heads) * kHeadDim;
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t z_row_stride = row_n + d_inner;
    const float eps = 1e-6f;

    std::vector<int> heads;
    if (tc.head_list[0] < 0) {
        for (int h = 0; h < v_heads; ++h) heads.push_back(h);
    } else {
        for (int i = 0; i < 8 && tc.head_list[i] >= 0; ++i) heads.push_back(tc.head_list[i]);
    }

    g_rng = 0x9e3779b9u ^ uint32_t(tc.total_rows * 131 + tc.n_seq * 17 + tc.dist_id * 997 + v_heads * 7);

    std::vector<float> qkv(std::size_t(total_rows) * row_n, 0.0f);
    std::vector<float> decay(std::size_t(total_rows) * v_heads, 0.85f);
    std::vector<float> share(std::size_t(total_rows) * v_heads, 0.35f);
    std::vector<float> z_base(std::size_t(total_rows) * z_row_stride, 0.0f);
    std::vector<float> o_norm(kHeadDim, 1.0f);

    if (tc.dist_id != 1) {
        for (int r = 0; r < total_rows; ++r) {
            bool zero_row = (tc.dist_id == 2 && r == tc.first[0]);
            bool sat_row = (tc.dist_id == 2 && tc.n_seq >= 2 && r >= tc.first[1] && r < tc.first[1] + tc.rows[1]);
            float amp = zero_row ? 0.0f : (sat_row ? 40.0f : 1.3f);
            for (std::size_t i = 0; i < row_n; ++i) qkv[std::size_t(r) * row_n + i] = amp ? rand_f(-amp, amp) : 0.0f;
            for (int h = 0; h < v_heads; ++h) {
                decay[std::size_t(r) * v_heads + h] = rand_f(0.4f, 0.98f);
                share[std::size_t(r) * v_heads + h] = rand_f(0.1f, 0.9f);
            }
            for (std::size_t i = 0; i < z_row_stride; ++i) {
                z_base[std::size_t(r) * z_row_stride + i] = zero_row ? 0.0f : rand_f(-3.5f, 3.5f);
            }
        }
        for (float& x : o_norm) x = rand_f(0.3f, 2.2f);
    }

    // Per-seq state & snap buffers (sized for v_heads)
    std::vector<std::vector<float>> st_init(tc.n_seq), st_ref(tc.n_seq), st_got(tc.n_seq);
    std::vector<std::vector<float>> sn_ref(tc.n_seq), sn_got(tc.n_seq);
    for (int s = 0; s < tc.n_seq; ++s) {
        st_init[s].assign(std::size_t(v_heads) * kRawFp16HeadFloats, 0.0f);
        if (tc.dist_id != 1 && !(tc.dist_id == 2 && s == 0)) {
            auto* h16 = reinterpret_cast<uint16_t*>(st_init[s].data());
            for (std::size_t i = 0; i < st_init[s].size() * 2u; ++i) h16[i] = f32_to_f16(rand_f(-0.4f, 0.4f));
        }
        st_ref[s] = st_init[s];
        st_got[s] = st_init[s];
        if ((tc.snap_mask >> s) & 1u) {
            sn_ref[s].assign(std::size_t(v_heads) * kRawFp16HeadFloats, -999.0f);
            sn_got[s].assign(std::size_t(v_heads) * kRawFp16HeadFloats, -999.0f);
        }
    }

    auto build_sb4 = [&](std::vector<std::vector<float>>& st_v, std::vector<std::vector<float>>& sn_v) -> SeqBatch4 {
        SeqBatch4 sb{};
        sb.n = tc.n_seq;
        if (tc.n_seq > 0) { sb.first0 = tc.first[0]; sb.rows0 = tc.rows[0]; sb.state0 = st_v[0].data(); sb.snap0 = sn_v[0].empty() ? nullptr : sn_v[0].data(); }
        if (tc.n_seq > 1) { sb.first1 = tc.first[1]; sb.rows1 = tc.rows[1]; sb.state1 = st_v[1].data(); sb.snap1 = sn_v[1].empty() ? nullptr : sn_v[1].data(); }
        if (tc.n_seq > 2) { sb.first2 = tc.first[2]; sb.rows2 = tc.rows[2]; sb.state2 = st_v[2].data(); sb.snap2 = sn_v[2].empty() ? nullptr : sn_v[2].data(); }
        if (tc.n_seq > 3) { sb.first3 = tc.first[3]; sb.rows3 = tc.rows[3]; sb.state3 = st_v[3].data(); sb.snap3 = sn_v[3].empty() ? nullptr : sn_v[3].data(); }
        return sb;
    };

    // 1) Reference run: WRITE_Q8=false, INLINE_L2_QK=true, WRITE_PH128=false -> exact FP32 out_ref
    std::vector<float> out_ref(std::size_t(total_rows) * d_inner, -777.0f);
    SeqBatch4 sb_ref = build_sb4(st_ref, sn_ref);
    for (int s = 0; s < tc.n_seq; ++s) {
        for (int h : heads) {
            run_cta(512, unsigned(h), unsigned(s), [&]() {
                leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, false>(
                    qkv.data(), decay.data(), share.data(), sb_ref, out_ref.data(),
                    z_base.data(), z_row_stride, o_norm.data(), nullptr,
                    k_heads, v_heads, eps, tc.output_sigmoid, 0);
            });
        }
    }

    // 2) Tested run: WRITE_Q8=false, INLINE_L2_QK=true, WRITE_PH128=true into hi64+bit31 guarded buffer
    const std::size_t q8_u32_bytes = std::size_t(total_rows) * d_inner; // 1 byte/elem
    const std::size_t q8_sc_bytes = std::size_t(total_rows) * std::size_t(v_heads) * sizeof(float);
    const std::size_t q8_bi_bytes = std::size_t(total_rows) * std::size_t(v_heads) * sizeof(int32_t);
    const std::size_t q8_total_bytes = q8_u32_bytes + q8_sc_bytes + q8_bi_bytes;
    const std::size_t guard_bytes = 256u;

    std::size_t q8_map_len = 0, out_map_len = 0;
    void *q8_map_base = nullptr, *out_map_base = nullptr;
    uint8_t* q8_buf = alloc_hi64_guarded(q8_total_bytes, guard_bytes, 0xA5u, &q8_map_len, &q8_map_base);
    float* out_arg = nullptr;
    uint8_t* out_sentinel_raw = nullptr;
    const std::size_t out_bytes = std::size_t(total_rows) * d_inner * sizeof(float);
    if (tc.pass_nonnull_out_sentinel) {
        out_sentinel_raw = alloc_hi64_guarded(out_bytes, guard_bytes, 0x5Au, &out_map_len, &out_map_base);
        out_arg = reinterpret_cast<float*>(out_sentinel_raw);
    }

    SeqBatch4 sb_got = build_sb4(st_got, sn_got);
    // Launch seqs in reverse order (s = n_seq-1 .. 0) to catch cross-seq overwrite races!
    for (int s = tc.n_seq - 1; s >= 0; --s) {
        for (int h : heads) {
            run_cta(512, unsigned(h), unsigned(s), [&]() {
                leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, true>(
                    qkv.data(), decay.data(), share.data(), sb_got, out_arg,
                    z_base.data(), z_row_stride, o_norm.data(), static_cast<void*>(q8_buf),
                    k_heads, v_heads, eps, tc.output_sigmoid, total_rows);
            });
        }
    }

    bool ok = true;
    // Check guards (0 OOB writes!)
    if (!check_guards(q8_buf, q8_total_bytes, guard_bytes, 0xA5u, tc.name)) ok = false;
    if (tc.pass_nonnull_out_sentinel) {
        for (std::size_t i = 0; i < out_bytes; ++i) {
            if (out_sentinel_raw[i] != 0x5Au) {
                std::fprintf(stderr, "OUT_WRITTEN_IN_PH128 FAIL [%s] byte=%zu got=0x%02x\n",
                             tc.name, i, out_sentinel_raw[i]);
                ok = false;
                break;
            }
        }
    }

    // Check state & snap 0-ULP bit parity across ALL seqs
    for (int s = 0; s < tc.n_seq && ok; ++s) {
        if (std::memcmp(st_got[s].data(), st_ref[s].data(), st_ref[s].size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "STATE MISMATCH [%s] seq=%d\n", tc.name, s);
            ok = false;
        }
        if (!sn_ref[s].empty() &&
            std::memcmp(sn_got[s].data(), sn_ref[s].data(), sn_ref[s].size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "SNAP MISMATCH [%s] seq=%d\n", tc.name, s);
            ok = false;
        }
    }

    // Consumer layout contract parity with `imma_ph128_view_from_q8` in `imma_u4_experts.hpp`:
    //   row_bytes(d_inner) = d_inner + (d_inner >> 7) * (sizeof(float) + sizeof(int32_t))
    //   must fit inside existing Q8_1 buffer (d_inner / 32 * 36 bytes/row) with 0 extra allocation!
    const std::size_t consumer_row_bytes = d_inner + (d_inner >> 7) * (sizeof(float) + sizeof(int32_t));
    const std::size_t q8_1_row_bytes = (d_inner / 32u) * 36u;
    if (consumer_row_bytes * std::size_t(total_rows) != q8_total_bytes || consumer_row_bytes > q8_1_row_bytes) {
        std::fprintf(stderr, "CONSUMER_SIZE_CONTRACT FAIL [%s] row_b=%zu q8_1_b=%zu tot=%zu\n",
                     tc.name, consumer_row_bytes, q8_1_row_bytes, q8_total_bytes);
        ok = false;
    }
    const auto* got_u32 = reinterpret_cast<const uint32_t*>(q8_buf);
    const auto* got_sc = reinterpret_cast<const float*>(q8_buf + std::size_t(total_rows) * d_inner);
    const auto* got_bi = reinterpret_cast<const int32_t*>(
        q8_buf + std::size_t(total_rows) * d_inner + std::size_t(total_rows) * (d_inner >> 7) * sizeof(float));

    std::vector<uint8_t> row_written(std::size_t(total_rows), 0u);
    for (int s = 0; s < tc.n_seq; ++s) {
        for (int t = 0; t < tc.rows[s]; ++t) {
            const int r = tc.first[s] + t;
            if (r >= 0 && r < total_rows) row_written[std::size_t(r)] = 1u;
        }
    }

    for (int r = 0; r < total_rows && ok; ++r) {
        if (!row_written[std::size_t(r)]) continue;
        for (int h : heads) {
            const float* ref_vec = out_ref.data() + std::size_t(r) * d_inner + std::size_t(h) * kHeadDim;
            float amax = 0.0f;
            for (int i = 0; i < kHeadDim; ++i) amax = std::fmax(amax, std::fabs(ref_vec[i]));
            const float inv = (amax > 0.0f) ? (127.0f * herd::musa_math::rcpf_fast(amax)) : 0.0f;
            const float exp_sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;

            uint32_t h_sum = 0u;
            uint8_t exp_bytes[kHeadDim];
            for (int i = 0; i < kHeadDim; ++i) {
                uint8_t b = 128u;
                if (amax > 0.0f) {
                    int q = __float2int_rn(ref_vec[i] * inv);
                    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                    b = uint8_t(q + 128);
                }
                exp_bytes[i] = b;
                h_sum += uint32_t(b);
            }
            const int32_t exp_bi = int32_t(131072u - (h_sum << 3));

            const std::size_t slot = std::size_t(r) * std::size_t(v_heads) + std::size_t(h);
            const std::size_t u32_off = (std::size_t(r) * d_inner + std::size_t(h) * kHeadDim) >> 2;

            if (std::isnan(got_sc[slot]) || f2u(got_sc[slot]) != f2u(exp_sc)) {
                std::fprintf(stderr, "H_SCALE MISMATCH [%s] r=%d h=%d got=%.9g(0x%08x) exp=%.9g(0x%08x)\n",
                             tc.name, r, h, got_sc[slot], f2u(got_sc[slot]), exp_sc, f2u(exp_sc));
                ok = false;
                break;
            }
            if (got_bi[slot] != exp_bi) {
                std::fprintf(stderr, "H_BIAS MISMATCH [%s] r=%d h=%d got=%d exp=%d\n",
                             tc.name, r, h, got_bi[slot], exp_bi);
                ok = false;
                break;
            }
            // Verify every packed uint32 word AND consumer U4 dot-product identity
            uint32_t wsu_g = 0u, dot_u = 0u;
            int64_t ref_dot_i = 0;
            for (int w = 0; w < 32; ++w) {
                const uint32_t exp_w = uint32_t(exp_bytes[4 * w + 0])
                                     | (uint32_t(exp_bytes[4 * w + 1]) << 8)
                                     | (uint32_t(exp_bytes[4 * w + 2]) << 16)
                                     | (uint32_t(exp_bytes[4 * w + 3]) << 24);
                const uint32_t gw = got_u32[u32_off + w];
                if (gw != exp_w) {
                    std::fprintf(stderr, "U32 MISMATCH [%s] r=%d h=%d w=%d got=0x%08x exp=0x%08x\n",
                                 tc.name, r, h, w, gw, exp_w);
                    ok = false;
                    break;
                }
                for (int k = 0; k < 4; ++k) {
                    uint32_t wt = next_u32() & 15u; // U4 weight in [0..15]
                    uint32_t xb = (gw >> (8 * k)) & 0xffu;
                    wsu_g += wt;
                    dot_u += wt * xb;
                    ref_dot_i += int64_t(int(wt) - 8) * int64_t(int(xb) - 128);
                }
            }
            if (!ok) break;
            const int32_t c_consumer = int32_t(dot_u - (wsu_g << 7)) + got_bi[slot];
            if (int64_t(c_consumer) != ref_dot_i) {
                std::fprintf(stderr, "CONSUMER IDENTITY FAIL [%s] r=%d h=%d got=%d ref=%lld\n",
                             tc.name, r, h, c_consumer, static_cast<long long>(ref_dot_i));
                ok = false;
                break;
            }
            // Special zero-head assertion: all bytes 0x80, scale==0.0f, bias==0
            if (amax == 0.0f && (got_bi[slot] != 0 || f2u(got_sc[slot]) != 0u)) {
                std::fprintf(stderr, "ZERO_HEAD FAIL [%s] r=%d h=%d sc=0x%08x bi=%d\n",
                             tc.name, r, h, f2u(got_sc[slot]), got_bi[slot]);
                ok = false;
                break;
            }
        }
    }

    munmap(q8_map_base, q8_map_len);
    if (out_map_base) munmap(out_map_base, out_map_len);
    return ok;
}

// Legacy single-seq compatibility check: calling body with omitted trailing defaults (row_base=0, total_rows=0)
static bool run_legacy_single_seq_total0_case() {
    const int k_heads = 2, v_heads = 4, rows = 2;
    const std::size_t row_n = std::size_t(2 * k_heads + v_heads) * kHeadDim;
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t z_row_stride = row_n + d_inner;
    g_rng = 0x55aa1234u;
    std::vector<float> qkv(std::size_t(rows) * row_n), dec(rows * v_heads, 0.8f), shr(rows * v_heads, 0.4f);
    std::vector<float> z(std::size_t(rows) * z_row_stride), on(kHeadDim, 1.1f);
    for (float& x : qkv) x = rand_f(-1.0f, 1.0f);
    for (float& x : z) x = rand_f(-2.0f, 2.0f);
    std::vector<float> st0(kRawFp16HeadFloats, 0.0f), st1;
    auto* h16 = reinterpret_cast<uint16_t*>(st0.data());
    for (std::size_t i = 0; i < st0.size() * 2u; ++i) h16[i] = f32_to_f16(rand_f(-0.3f, 0.3f));
    st1 = st0;

    std::vector<float> out_ref(std::size_t(rows) * d_inner, 0.0f);
    const std::size_t q8_u32_b = std::size_t(rows) * d_inner;
    const std::size_t q8_sc_b = std::size_t(rows) * std::size_t(v_heads) * sizeof(float);
    const std::size_t q8_bi_b = std::size_t(rows) * std::size_t(v_heads) * sizeof(int32_t);
    std::vector<uint8_t> q8(q8_u32_b + q8_sc_b + q8_bi_b, 0xCCu);

    const int h = 2;
    run_cta(512, unsigned(h), 0, [&]() {
        leap_q4_gdn_raw_fp16_head32_512_musa_body<true, false, true, 2, false>(
            qkv.data(), dec.data(), shr.data(), st0.data(), out_ref.data(),
            z.data(), z_row_stride, on.data(), nullptr,
            h, k_heads, v_heads, rows, 1e-6f, true, nullptr, 0, 0);
    });
    run_cta(512, unsigned(h), 0, [&]() {
        // Call with default trailing args (ph128_row_base=0, ph128_total_rows=0)
        leap_q4_gdn_raw_fp16_head32_512_musa_body<true, false, true, 2, true>(
            qkv.data(), dec.data(), shr.data(), st1.data(), nullptr,
            z.data(), z_row_stride, on.data(), static_cast<void*>(q8.data()),
            h, k_heads, v_heads, rows, 1e-6f, true, nullptr, 0, 0);
    });
    const auto* got_sc = reinterpret_cast<const float*>(q8.data() + q8_u32_b);
    const auto* got_bi = reinterpret_cast<const int32_t*>(q8.data() + q8_u32_b + q8_sc_b);
    for (int t = 0; t < rows; ++t) {
        const float* rv = out_ref.data() + std::size_t(t) * d_inner + std::size_t(h) * kHeadDim;
        float amax = 0.0f;
        for (int i = 0; i < kHeadDim; ++i) amax = std::fmax(amax, std::fabs(rv[i]));
        const float exp_sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const std::size_t slot = std::size_t(t) * std::size_t(v_heads) + std::size_t(h);
        if (f2u(got_sc[slot]) != f2u(exp_sc)) {
            std::fprintf(stderr, "LEGACY_TOTAL0 FAIL t=%d sc got=0x%08x exp=0x%08x\n",
                         t, f2u(got_sc[slot]), f2u(exp_sc));
            return false;
        }
        // Ensure u32[0] was NOT overwritten by h_scale/h_bias (catches sc_off==0 bug!)
        const uint32_t u0 = reinterpret_cast<const uint32_t*>(q8.data())[(std::size_t(t) * d_inner + std::size_t(h) * kHeadDim) >> 2];
        if (u0 == 0xCCCCCCCCu || got_bi[slot] == int32_t(0xCCCCCCCCu)) {
            std::fprintf(stderr, "LEGACY_TOTAL0 UNWRITTEN t=%d\n", t);
            return false;
        }
    }
    return true;
}

int main() {
    const MultiSeqCase cases[] = {
        // (a) b4_mix typical: 2 seqs x 2 rows = 4 rows
        {"c01_b4_sym_2x2", 2, {0, 2, 0, 0}, {2, 2, 0, 0}, 4, 2, 4, {-1}, 0x0, true, 0, false},
        // (b) b8_288 typical: 4 seqs x 2 rows = 8 rows + all snaps
        {"c02_b8_sym_4x2_snap", 4, {0, 2, 4, 6}, {2, 2, 2, 2}, 8, 2, 4, {-1}, 0xF, true, 0, false},
        // (c) asymmetric odd first + mixed rows [1, 2, 1] + mixed snap mask 0b101
        {"c03_asym_3seq_1_2_1", 3, {0, 1, 3, 0}, {1, 2, 1, 0}, 4, 2, 4, {-1}, 0x5, true, 0, false},
        // (d) non-power-of-two total_rows=5, 4 seqs [1, 1, 2, 1], SiLU gate (output_sigmoid=false)
        {"c04_asym_4seq_total5_silu", 4, {0, 1, 2, 4}, {1, 1, 2, 1}, 5, 2, 4, {-1}, 0xF, false, 0, false},
        // (e) single seq through seqs4 path (seqs.n=1, rows=2)
        {"c05_single_seq_r2", 1, {0, 0, 0, 0}, {2, 0, 0, 0}, 2, 2, 4, {-1}, 0x1, true, 0, false},
        // (f) all-zero inputs (amax==0 -> 0x80808080u, scale==0, bias==0, zero NaN)
        {"c06_all_zero_no_nan", 2, {0, 2, 0, 0}, {2, 2, 0, 0}, 4, 2, 4, {-1}, 0x0, true, 1, false},
        // (g) mixed zero seq0 + saturated seq1 + normal seq2
        {"c07_mixed_zero_sat_norm", 3, {0, 1, 3, 0}, {1, 2, 1, 0}, 4, 2, 4, {-1}, 0x0, true, 2, false},
        // (h) production Qwen4 32-head geometry B=4 (k_heads=16, v_heads=32, d_inner=4096)
        {"c08_prod_32head_b4", 2, {0, 2, 0, 0}, {2, 2, 0, 0}, 4, 16, 32, {0, 1, 15, 16, 30, 31, -1}, 0x3, true, 0, false},
        // (i) non-null `out` pointer passed to WRITE_PH128=true must NOT be written
        {"c10_nonnull_out_untouched", 2, {0, 2, 0, 0}, {2, 2, 0, 0}, 4, 2, 4, {-1}, 0x0, true, 0, true},
        // (j) production B=4 No-Draft / MISS: 4 seqs x 1 row = 4 rows
        {"c11_b4_nodraft_4x1", 4, {0, 1, 2, 3}, {1, 1, 1, 1}, 4, 2, 4, {-1}, 0xA, true, 0, false},
        // (k) production Qwen4 32-head geometry B=8 (4x2=8 rows, d_inner=4096, max slot r=7 h=31 hits post-guard edge!)
        {"c12_prod_32head_b8_4x2", 4, {0, 2, 4, 6}, {2, 2, 2, 2}, 8, 16, 32, {0, 1, 15, 16, 30, 31, -1}, 0xF, true, 0, false},
        // (l) non-monotonic permuted `first` offsets (kills any `s * rows + t` or sorted-first assumption!)
        {"c13_permuted_first_4seq", 4, {3, 0, 1, 5}, {2, 1, 2, 1}, 6, 2, 4, {-1}, 0x6, true, 0, false},
        // (m) minimal 1 seq x 1 row boundary
        {"c14_single_seq_r1", 1, {0, 0, 0, 0}, {1, 0, 0, 0}, 1, 2, 4, {-1}, 0x0, false, 0, false},
        // (n) degenerate 0-row slot in seqs4 (seq1 has 0 rows: must preserve state & stay strictly in-bounds)
        {"c15_degenerate_zero_row_slot", 2, {0, 2, 0, 0}, {2, 0, 0, 0}, 2, 2, 4, {-1}, 0x1, true, 0, false},
    };
    int passed = 0;
    for (const auto& tc : cases) {
        if (!run_multiseq_case(tc)) {
            std::fprintf(stderr, "FAILED case %s\n", tc.name);
            return 2;
        }
        ++passed;
    }
    if (!run_legacy_single_seq_total0_case()) {
        std::fprintf(stderr, "FAILED case c09_legacy_single_seq_total0\n");
        return 3;
    }
    ++passed;
    std::printf("PASS_R3_512T_PH128 cases=%d\n", passed);
    return 0;
}
'''


def _compile_and_run_cpp(src_code: str, tag: str, extra_flags: Sequence[str] = ()) -> Tuple[int, str]:
    h = hashlib.sha256(src_code.encode("utf-8")).hexdigest()[:16]
    cpp_path = BUILD_CACHE / f"{tag}_{h}.cpp"
    bin_path = BUILD_CACHE / f"{tag}_{h}.bin"
    if not bin_path.exists():
        cpp_path.write_text(src_code, encoding="utf-8")
        cmd = ["g++", "-std=c++20", "-O2", "-Wno-unused-function", *extra_flags, str(cpp_path), "-o", str(bin_path)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return res.returncode, f"[COMPILE ERROR]\n{res.stderr}\n{res.stdout}"
    run = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=60)
    return run.returncode, run.stdout + run.stderr


def run_r3_fiber_verification(hip_raw: str) -> Tuple[bool, str]:
    hip_musa = strip_comments(preprocess_view(hip_raw, MUSA_DEFS))
    body_def = extract_function_def(hip_musa, BODY_NAME, require_template=True)
    k_def = extract_function_def(hip_musa, SEQS4_KERNEL_NAME, require_template=True)
    if body_def is None or k_def is None:
        return False, "Missing body or seqs4 kernel in MUSA view"
    helpers_cpp = _extract_struct_and_helpers(hip_musa)
    body_cpp = _adapt_device_code_for_fiber_sim(body_def[0])
    kernel_cpp = _adapt_device_code_for_fiber_sim(k_def[0])

    # 1) Compile & run full 512-fiber multi-seq layout & 0-ULP verification
    full_cpp = "\n".join([
        "#define __MUSA_BUILD__ 1",
        "#define __MUSA_ARCH__ 210",
        FIBER_HARNESS_PRELUDE,
        helpers_cpp,
        body_cpp,
        kernel_cpp,
        FIBER_HARNESS_MAIN,
    ])
    rc, out = _compile_and_run_cpp(full_cpp, "r3_fiber")
    if rc != 0 or "PASS_R3_512T_PH128" not in out:
        return False, f"512-fiber execution failed (rc={rc}): {out}"

    # 2) Compile-time negative check: <true, true, true> MUST fail static_assert!
    mutex_cpp = "\n".join([
        "#define __MUSA_BUILD__ 1",
        "#define __MUSA_ARCH__ 210",
        FIBER_HARNESS_PRELUDE,
        helpers_cpp,
        body_cpp,
        kernel_cpp,
        r'''
int main() {
    SeqBatch4 sb{};
    leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<true, true, true>(
        nullptr, nullptr, nullptr, sb, nullptr, nullptr, 0, nullptr, nullptr, 16, 32, 1e-6f, true, 4);
    return 0;
}
''',
    ])
    h = hashlib.sha256(mutex_cpp.encode("utf-8")).hexdigest()[:16]
    m_cpp = BUILD_CACHE / f"r3_mutex_{h}.cpp"
    m_bin = BUILD_CACHE / f"r3_mutex_{h}.bin"
    m_cpp.write_text(mutex_cpp, encoding="utf-8")
    m_res = subprocess.run(["g++", "-std=c++20", "-fsyntax-only", str(m_cpp)], capture_output=True, text=True)
    if m_res.returncode == 0:
        return False, "R3_MUTEX_NOT_ENFORCED: seqs4_musa_kernel<true, true, true> compiled without static_assert failure!"
    if "static assertion failed" not in m_res.stderr and "WRITE_Q8" not in m_res.stderr:
        return False, f"R3_MUTEX_WRONG_ERROR: unexpected compile error: {m_res.stderr}"
    if m_bin.exists():
        m_bin.unlink()
    return True, out.strip()


# =============================================================================
# 4. R4: Real-Source `seams_qwen4.cpp` seqs4 Dispatch Matrix C++20 Harness
# =============================================================================

SEAMS_HARNESS_TEMPLATE = r'''
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct MockDev {
    void* p = nullptr;
    int n_in = 4096;
    int n_out = 2048;
};

struct MockBlock {
    MockDev wo{};
    float o_norm_buf[128] = {};
    void* o_norm = o_norm_buf;
};

struct MockOpt {
    bool dump = false;
};

struct MockEngine {
    using Block = MockBlock;
    MockOpt opt_{};
    float qkv_gate_buf[8] = {};
    float qkv_buf[8] = {};
    float alpha_buf[8] = {};
    float beta_buf[8] = {};
    float gated_buf[8] = {};
    float ao_buf[8] = {};
    uint8_t q8_buf[64] = {};
    float* qkv_gate_ = qkv_gate_buf;
    float* qkv_ = qkv_buf;
    float* alpha_ = alpha_buf;
    float* beta_ = beta_buf;
    float* gated_ = gated_buf;
    float* ao_ = ao_buf;
    void* q8_ = q8_buf;
    int s_dim_ = 128;
    int v_heads_ = 32;
    int k_heads_ = 16;
    float rms_eps_ = 1e-6f;
    void* st_ = reinterpret_cast<void*>(0x12340000ULL);

    // Recorded calls
    int lin_seq = -1;
    void* lin_x = nullptr;
    void* lin_q8 = nullptr;
    int lin_n = -1;

    void lin(const MockDev&, float* x, float*, int n, void* q8 = nullptr);
};

static int g_call_counter = 0;

struct RecordedState {
    bool can_called = false;
    const void* can_wo_p = nullptr;
    int can_n_in = -1;
    int can_n_out = -1;
    int can_rows = -1;

    int gdn_seq = -1;
    float* gdn_out = nullptr;
    void* gdn_out_xq = nullptr;
    bool gdn_write_ph128 = false;
    int gdn_rows = -1;

    int arm_seq = -1;
    const void* arm_gated = nullptr;
    void* arm_q8 = nullptr;
    int arm_n_in = -1;
    int arm_n = -1;
    void* arm_st = nullptr;

    void reset() {
        g_call_counter = 0;
        can_called = false;
        can_wo_p = nullptr;
        can_n_in = can_n_out = can_rows = -1;
        gdn_seq = arm_seq = -1;
        gdn_out = nullptr;
        gdn_out_xq = nullptr;
        gdn_write_ph128 = false;
        gdn_rows = -1;
        arm_gated = nullptr;
        arm_q8 = nullptr;
        arm_n_in = arm_n = -1;
        arm_st = nullptr;
    }
} g_rec;

void MockEngine::lin(const MockDev&, float* x, float*, int n, void* q8) {
    lin_seq = ++g_call_counter;
    lin_x = x;
    lin_q8 = q8;
    lin_n = n;
}

namespace strata::poly {
inline const float* fp(void* p) { return static_cast<const float*>(p); }
struct SeqStates {
    static constexpr int kMax = 4;
    int n = 2;
    int first[kMax] = {0, 2, 0, 0};
    int rows[kMax] = {2, 2, 0, 0};
    float* state[kMax] = {};
    float* snap[kMax] = {};
};
} // namespace strata::poly

namespace herd::leapquant {
struct SeqBatch {
    int n = 0;
    int first[32] = {};
    int rows[32] = {};
    float* state[32] = {};
    float* snap[32] = {};
};

static void leap_q4_gdn_raw_fp16_state_only_seqs4(
    const float*, const float*, const float*, const float*,
    const SeqBatch&, const float*, float* out, void* out_xq,
    int, int, int, int rows, float, void*, bool, bool write_ph128 = false) {
    g_rec.gdn_seq = ++g_call_counter;
    g_rec.gdn_out = out;
    g_rec.gdn_out_xq = out_xq;
    g_rec.gdn_write_ph128 = write_ph128;
    g_rec.gdn_rows = rows;
}
} // namespace herd::leapquant

struct MockCfg { bool output_sigmoid = true; };

// Controllable test knobs
static bool g_env_ph128 = false;
static bool g_skip_wo_q8 = true;
static bool g_can_ret = true;
static bool g_can_present = true;
static bool g_arm_present = true;

using CanPerHead128WoFn = bool (*)(const void*, int, int, int) noexcept;
using ArmPendingPerHead128Fn = void (*)(const void*, void*, int, int, void*) noexcept;

static bool musa_wo_perhead128_enabled() noexcept { return g_env_ph128; }
static bool musa_gdn_skip_wo_q8(const MockEngine*, const MockBlock&, int) noexcept { return g_skip_wo_q8; }
static bool mock_can_ph128(const void* wo_p, int n_in, int n_out, int rows) noexcept {
    g_rec.can_called = true;
    g_rec.can_wo_p = wo_p;
    g_rec.can_n_in = n_in;
    g_rec.can_n_out = n_out;
    g_rec.can_rows = rows;
    return g_can_ret;
}
static void mock_arm_ph128(const void* g, void* q8, int n_in, int n, void* st) noexcept {
    g_rec.arm_seq = ++g_call_counter;
    g_rec.arm_gated = g;
    g_rec.arm_q8 = q8;
    g_rec.arm_n_in = n_in;
    g_rec.arm_n = n;
    g_rec.arm_st = st;
}
static CanPerHead128WoFn resolve_can_perhead128_wo() noexcept {
    return g_can_present ? &mock_can_ph128 : nullptr;
}
static ArmPendingPerHead128Fn resolve_arm_pending_perhead128() noexcept {
    return g_arm_present ? &mock_arm_ph128 : nullptr;
}

// Real seams_qwen4.cpp helper extracted verbatim by run_r4_seams_dispatch (Q4Ph128Decision
// struct + q4_ph128_decide). The alias lets the verbatim `const Qwen4*` / `Qwen4::Block`
// signature bind to the mocks above.
using Qwen4 = MockEngine;
__SEAMS_PH128_TYPES__
__SEAMS_PH128_HELPER__

static void run_extracted_seqs4_branch(MockEngine* e, MockBlock& b, int n, void* wo_q8,
                                       const strata::poly::SeqStates& conv,
                                       const strata::poly::SeqStates& delta,
                                       const MockCfg& cfg) {
    // Extracted verbatim from features/leapquant-v3/src/seams_qwen4.cpp:
__SEAMS_SEQS4_BODY__
}

struct DispatchRow {
    const char* name;
    bool env_ph128;
    bool dump;
    bool skip_wo_q8; // false => raw_wo_q8 != nullptr
    bool q8_nonnull;
    int n;
    int v_heads;
    int wo_n_in;
    bool can_present;
    bool can_ret;
    bool arm_present;
    // Expected observable signature
    bool exp_write_ph128;
    bool exp_out_null;
    bool exp_xq_is_q8;
    bool exp_xq_is_raw;
    bool exp_armed;
    bool exp_can_called;
};

int main() {
    const DispatchRow table[] = {
        // Happy paths: B=4 (4096), B=8 (4096), n=1 edge, half-width 2048 (16 heads x 128)
        {"d01_b4_ph128_on",           true,  false, true,  true,  4, 32, 4096, true,  true,  true,  true,  true,  true,  false, true,  true},
        {"d02_b8_ph128_on",           true,  false, true,  true,  8, 32, 4096, true,  true,  true,  true,  true,  true,  false, true,  true},
        {"d12_n_eq_1",                true,  false, true,  true,  1, 32, 4096, true,  true,  true,  true,  true,  true,  false, true,  true},
        {"d15_n_in_2048_valid_half",  true,  false, true,  true,  4, 16, 2048, true,  true,  true,  true,  true,  true,  false, true,  true},
        // Single-gate fail-closed witnesses
        {"d03_env_off",               false, false, true,  true,  4, 32, 4096, true,  true,  true,  false, false, false, false, false, false},
        {"d04_dump_on",               true,  true,  true,  true,  4, 32, 4096, true,  true,  true,  false, false, false, false, false, false},
        {"d05_raw_wo_q8_active",      true,  false, false, true,  4, 32, 4096, true,  true,  true,  false, false, false, true,  false, false},
        {"d06_q8_null",               true,  false, true,  false, 4, 32, 4096, true,  true,  true,  false, false, false, false, false, false},
        {"d07_can_false",             true,  false, true,  true,  4, 32, 4096, true,  false, true,  false, false, false, false, false, true},
        {"d08_can_null",              true,  false, true,  true,  4, 32, 4096, false, true,  true,  false, false, false, false, false, false},
        {"d09_arm_null",              true,  false, true,  true,  4, 32, 4096, true,  true,  false, false, false, false, false, false, false},
        {"d10_geom_mismatch",         true,  false, true,  true,  4, 32, 2048, true,  true,  true,  false, false, false, false, false, false},
        {"d11_n_eq_9_le16",           true,  false, true,  true,  9, 32, 4096, true,  true,  true,  true,  true,  true,  false, true,  true},
        {"d17_n_gt_16",               true,  false, true,  true,  17, 32, 4096, true,  true,  true,  false, false, false, false, false, false},
        // Multi-gate & degenerate boundary witnesses
        {"d13_dump_and_raw_q8_both",  true,  true,  false, true,  4, 32, 4096, true,  true,  true,  false, false, false, true,  false, false},
        {"d14_n_eq_0_degenerate",     true,  false, true,  true,  0, 32, 4096, true,  true,  true,  false, false, false, false, false, false},
        {"d16_can_and_arm_both_null", true,  false, true,  true,  8, 32, 4096, false, true,  false, false, false, false, false, false, false},
    };

    uint8_t raw_q8_dummy[32] = {};
    int passed = 0;
    for (const auto& row : table) {
        MockEngine e{};
        MockBlock b{};
        b.wo.p = reinterpret_cast<void*>(0xbeef0000ULL);
        b.wo.n_in = row.wo_n_in;
        b.wo.n_out = 2048;
        e.v_heads_ = row.v_heads;
        e.opt_.dump = row.dump;
        e.q8_ = row.q8_nonnull ? static_cast<void*>(e.q8_buf) : nullptr;
        g_env_ph128 = row.env_ph128;
        g_skip_wo_q8 = row.skip_wo_q8;
        g_can_present = row.can_present;
        g_can_ret = row.can_ret;
        g_arm_present = row.arm_present;
        g_rec.reset();

        strata::poly::SeqStates conv{}, delta{}; // conv.n == 2 != row.n (4/8/1) to catch conv.n vs n confusion!
        MockCfg cfg{};
        run_extracted_seqs4_branch(&e, b, row.n, raw_q8_dummy, conv, delta, cfg);

        void* exp_xq = row.exp_xq_is_q8 ? e.q8_ : (row.exp_xq_is_raw ? static_cast<void*>(raw_q8_dummy) : nullptr);
        void* exp_lin_q8 = row.skip_wo_q8 ? nullptr : static_cast<void*>(raw_q8_dummy);
        float* exp_out = row.exp_out_null ? nullptr : e.gated_;
        bool armed = (g_rec.arm_seq > 0);
        if (g_rec.gdn_seq <= 0 || e.lin_seq <= 0) {
            std::fprintf(stderr, "DISPATCH MISSING CALL [%s] gdn=%d lin=%d\n", row.name, g_rec.gdn_seq, e.lin_seq);
            return 2;
        }
        if (g_rec.gdn_write_ph128 != row.exp_write_ph128 ||
            g_rec.gdn_out != exp_out ||
            g_rec.gdn_out_xq != exp_xq ||
            g_rec.gdn_rows != row.n ||
            armed != row.exp_armed) {
            std::fprintf(stderr, "DISPATCH MISMATCH [%s]: ph128=%d(exp %d) out=%p(exp %p) xq=%p(exp %p) rows=%d(exp %d) armed=%d(exp %d)\n",
                         row.name, int(g_rec.gdn_write_ph128), int(row.exp_write_ph128),
                         static_cast<void*>(g_rec.gdn_out), static_cast<void*>(exp_out),
                         g_rec.gdn_out_xq, exp_xq, g_rec.gdn_rows, row.n, int(armed), int(row.exp_armed));
            return 3;
        }
        // e->lin MUST ALWAYS receive e->gated_ (never nullptr!), raw_wo_q8, and total rows n
        if (e.lin_x != e.gated_ || e.lin_q8 != exp_lin_q8 || e.lin_n != row.n) {
            std::fprintf(stderr, "DISPATCH LIN ARGS FAIL [%s]: x=%p(exp %p) q8=%p(exp %p) n=%d(exp %d)\n",
                         row.name, e.lin_x, static_cast<void*>(e.gated_), e.lin_q8, exp_lin_q8, e.lin_n, row.n);
            return 6;
        }
        if (g_rec.can_called != row.exp_can_called) {
            std::fprintf(stderr, "DISPATCH CAN_CALLED FAIL [%s]: got=%d exp=%d\n",
                         row.name, int(g_rec.can_called), int(row.exp_can_called));
            return 7;
        }
        if (g_rec.can_called) {
            if (g_rec.can_wo_p != b.wo.p || g_rec.can_n_in != b.wo.n_in ||
                g_rec.can_n_out != b.wo.n_out || g_rec.can_rows != row.n) {
                std::fprintf(stderr, "DISPATCH CAN ARGS FAIL [%s]: p=%p in=%d out=%d rows=%d(exp %d)\n",
                             row.name, g_rec.can_wo_p, g_rec.can_n_in, g_rec.can_n_out, g_rec.can_rows, row.n);
                return 8;
            }
        }
        if (row.exp_armed) {
            // Strict ordering: GDN writes q8_ -> arm_ph128 arms pending -> e->lin consumes pending!
            if (!(g_rec.gdn_seq < g_rec.arm_seq && g_rec.arm_seq < e.lin_seq)) {
                std::fprintf(stderr, "DISPATCH ORDER FAIL [%s]: gdn=%d arm=%d lin=%d\n",
                             row.name, g_rec.gdn_seq, g_rec.arm_seq, e.lin_seq);
                return 4;
            }
            if (g_rec.arm_gated != e.gated_ || g_rec.arm_q8 != e.q8_ ||
                g_rec.arm_n_in != b.wo.n_in || g_rec.arm_n != row.n || g_rec.arm_st != e.st_) {
                std::fprintf(stderr, "DISPATCH ARM ARGS FAIL [%s]\n", row.name);
                return 5;
            }
        }
        ++passed;
    }
    std::printf("PASS_R4_SEAMS_DISPATCH rows=%d\n", passed);
    return 0;
}
'''


def run_r4_seams_dispatch(seams_raw: str) -> Tuple[bool, str]:
    seams_musa = strip_comments(preprocess_view(seams_raw, MUSA_DEFS))
    s_blk = extract_seams_seqs4_block(seams_musa)
    if s_blk is None:
        return False, "Could not locate seqs4 block in seams_qwen4.cpp"
    # Real helper assembly: the seqs4 block now delegates the ph128 decision to
    # q4_ph128_decide(...); extract its Q4Ph128Decision struct + definition verbatim
    # so the harness compiles the production decision logic, not a re-implementation.
    m_struct = re.search(r"struct\s+Q4Ph128Decision\s*\{.*?\};", seams_musa, flags=re.S)
    ph_def = extract_function_def(seams_musa, "q4_ph128_decide", require_template=False)
    if m_struct is None or ph_def is None:
        return False, "Could not locate Q4Ph128Decision/q4_ph128_decide in seams_qwen4.cpp"
    cpp = (
        SEAMS_HARNESS_TEMPLATE
        .replace("__SEAMS_PH128_TYPES__", m_struct.group(0))
        .replace("__SEAMS_PH128_HELPER__", ph_def[0])
        .replace("__SEAMS_SEQS4_BODY__", s_blk)
    )
    rc, out = _compile_and_run_cpp(cpp, "r4_seams")
    if rc != 0 or "PASS_R4_SEAMS_DISPATCH" not in out:
        return False, f"seams_qwen4 dispatch matrix failed (rc={rc}): {out}"
    return True, out.strip()


# =============================================================================
# 5. R5: Surgical Single-Fault Mutation Kill Matrix (>= 10 Mutants)
# =============================================================================

def _replace_once(src: str, pattern: str, repl: str, label: str) -> str:
    new_src, cnt = re.subn(pattern, repl, src, count=1, flags=re.S)
    if cnt != 1 or new_src == src:
        raise AssertionError(f"Mutant {label} failed to apply (cnt={cnt})")
    return new_src


def _replace_twice(src: str, pattern: str, repl: str, label: str) -> str:
    """Replace both device-branch copies of a PH128 offset expression.

    The body carries identical ph_tot/ph_row expressions in the HIP branch and
    the MUSA #else branch. The host fiber harness compiles only the MUSA branch,
    so a single first-match replacement leaves the compiled code unchanged and
    the mutant survives. Require exactly the two branch copies.
    """
    new_src, cnt = re.subn(pattern, repl, src, flags=re.S)
    if cnt != 2 or new_src == src:
        raise AssertionError(f"Mutant {label} failed to apply (cnt={cnt}, expected 2)")
    return new_src


def _run_mutant_kill_suite(hpp_raw: str, hip_raw: str, seams_raw: str) -> List[str]:
    """Run 18 surgical single-fault mutants (M01..M18); return list of surviving mutant descriptions."""
    survivors: List[str] = []

    def check_killed(name: str, killed: bool, info: str) -> None:
        if not killed:
            survivors.append(f"{name} SURVIVED ({info})")

    # M01: body uses loop_rows instead of ph128_total_rows for sc_off/bi_off (corrupts row 2 u32!)
    m_hip = _replace_twice(
        hip_raw,
        r"\(ph128_total_rows\s*>\s*0\)\s*\?\s*uint32_t\(ph128_total_rows\)\s*:\s*uint32_t\(loop_rows\)",
        "uint32_t(loop_rows)",
        "M01_SC_OFF_USES_LOOP_ROWS",
    )
    ok, msg = run_r3_fiber_verification(m_hip)
    check_killed("M01_SC_OFF_USES_LOOP_ROWS", not ok, msg)

    # M02: body drops ph128_row_base (seq 1 overwrites seq 0!)
    m_hip = _replace_twice(
        hip_raw,
        r"uint32_t\(ph128_row_base\s*\+\s*t\)",
        "uint32_t(t)",
        "M02_DROP_PH128_ROW_BASE",
    )
    ok, msg = run_r3_fiber_verification(m_hip)
    check_killed("M02_DROP_PH128_ROW_BASE", not ok, msg)

    # M03: seqs4 kernel wrongly offsets out_q8 by LeapQ8Block* in WRITE_PH128=true branch
    k_def = extract_function_def(hip_raw, SEQS4_KERNEL_NAME, require_template=True)
    assert k_def is not None
    k_orig = k_def[0]
    k_mut = re.sub(
        r"q8_p\s*=\s*out_q8\s*;",
        "q8_p = out_q8 ? (static_cast<LeapQ8Block*>(out_q8) + (std::size_t(first) * d_inner) / 32) : nullptr;",
        k_orig,
        count=1,
    )
    if k_mut == k_orig:
        raise AssertionError("Mutant M03_SEQS4_Q8_BLOCK_OFFSET failed to apply")
    m_hip = hip_raw.replace(k_orig, k_mut, 1)
    ok, msg = run_r3_fiber_verification(m_hip)
    check_killed("M03_SEQS4_Q8_BLOCK_OFFSET", not ok, msg)

    # M04: seams_qwen4.cpp drops ph128.arm(...) call in seqs4 branch
    # (current form: `if (use_ph128) { ph128.arm(e->gated_, e->q8_, ...); }`)
    s_blk = extract_seams_seqs4_block(seams_raw)
    assert s_blk is not None
    s_mut = re.sub(r"if\s*\(\s*use_ph128\s*\)\s*\{[^}]*ph128\.arm\([^}]*\}", "", s_blk, count=1)
    if s_mut == s_blk:
        s_mut = re.sub(r"if\s*\(\s*use_ph128\s*\)\s*ph128\.arm\s*\([^;]*\)\s*;", "", s_blk, count=1)
    if s_mut == s_blk:
        raise AssertionError("Mutant M04_SEAMS_DROP_ARM_PH128 failed to apply")
    ok, msg = run_r4_seams_dispatch(seams_raw.replace(s_blk, s_mut, 1))
    check_killed("M04_SEAMS_DROP_ARM_PH128", not ok, msg)

    # M05: seams_qwen4.cpp drops e->opt_.dump guard inside q4_ph128_decide
    # (the guard moved into the shared helper during the q4_ph128_decide refactor;
    #  the seqs4 block itself no longer mentions opt_.dump. Helper form:
    #  `if (!extra_ok || !raw_wo_q8_null || e->opt_.dump || !e->q8_ || ...)`.)
    ph_def = extract_function_def(seams_raw, "q4_ph128_decide", require_template=False)
    assert ph_def is not None
    ph_orig = ph_def[0]
    ph_mut = _replace_once(ph_orig, r"e->opt_\.dump", "false", "M05_SEAMS_DROP_DUMP_GUARD")
    ok, msg = run_r4_seams_dispatch(seams_raw.replace(ph_orig, ph_mut, 1))
    check_killed("M05_SEAMS_DROP_DUMP_GUARD", not ok, msg)

    # M06: seams_qwen4.cpp arms pending perhead128 AFTER e->lin(b.wo, ...) (wrong ordering!)
    arm_m = re.search(r"(if\s*\(\s*use_ph128\s*\)\s*(?:\{[^}]*ph128\.arm\([^}]*\}|ph128\.arm\s*\([^;]*\)\s*;))", s_blk)
    lin_m = re.search(r"(e->lin\s*\([^;]*\)\s*;)", s_blk)
    assert arm_m is not None and lin_m is not None
    s_mut = s_blk.replace(arm_m.group(1), "", 1).replace(lin_m.group(1), lin_m.group(1) + "\n" + arm_m.group(1), 1)
    ok, msg = run_r4_seams_dispatch(seams_raw.replace(s_blk, s_mut, 1))
    check_killed("M06_SEAMS_ARM_AFTER_LIN", not ok, msg)

    # M07: remove WRITE_Q8 && WRITE_PH128 static_assert in BOTH body & seqs4 kernel
    m_hip = re.sub(r"static_assert\s*\(\s*!\s*\(\s*WRITE_Q8\s*&&\s*WRITE_PH128\s*\)[^;]*;", "", hip_raw)
    if m_hip == hip_raw:
        raise AssertionError("Mutant M07_DROP_MUTEX_STATIC_ASSERT failed to apply")
    ok_r3, msg_r3 = run_r3_fiber_verification(m_hip)
    v_r1 = audit_r1_wiring(hpp_raw, m_hip, seams_raw)
    check_killed("M07_DROP_MUTEX_STATIC_ASSERT", (not ok_r3) and bool(v_r1), f"r3={msg_r3}, r1={v_r1}")

    # M08: remove amax > 0.0f guard in WRITE_PH128 (causes 0.0f * +Inf = NaN -> wrong quantized bytes & bias on zero heads!)
    b_def = extract_function_def(hip_raw, BODY_NAME, require_template=True)
    assert b_def is not None
    b_orig = b_def[0]
    b_mut = b_orig.replace("amax > 0.0f", "true")
    if b_mut == b_orig:
        raise AssertionError("Mutant M08_DROP_AMAX_ZERO_GUARD failed to apply")
    m_hip_08 = hip_raw.replace(b_orig, b_mut, 1)
    ok_08, msg_08 = run_r3_fiber_verification(m_hip_08)
    v_r2_08 = audit_r2_zero_lmem_and_guards(m_hip_08)
    check_killed(
        "M08_DROP_AMAX_ZERO_GUARD",
        (not ok_08) and any(v.code == "R2_AMAX_ZERO_GUARD_MISSING" for v in v_r2_08),
        f"r3={msg_08}, r2={v_r2_08}",
    )

    # M09: unconditional ph128_total_rows breaks legacy single-seq total_rows==0 (sc_off becomes 0!)
    m_hip = _replace_twice(
        hip_raw,
        r"\(ph128_total_rows\s*>\s*0\)\s*\?\s*uint32_t\(ph128_total_rows\)\s*:\s*uint32_t\(loop_rows\)",
        "uint32_t(ph128_total_rows)",
        "M09_BREAK_SINGLE_SEQ_TOTAL0",
    )
    ok, msg = run_r3_fiber_verification(m_hip)
    check_killed("M09_BREAK_SINGLE_SEQ_TOTAL0", not ok, msg)

    # M10: inject local stack array in seqs4 kernel (LMEM spill regression)
    k_mut = _replace_once(k_orig, r"const int s = int\(blockIdx\.y\);", "const int s = int(blockIdx.y);\n    float spill[4];", "M10_LOCAL_STACK_ARRAY")
    v_r2 = audit_r2_zero_lmem_and_guards(hip_raw.replace(k_orig, k_mut, 1))
    check_killed("M10_LOCAL_STACK_ARRAY", any(v.code == "R2_LOCAL_STACK_ARRAY_LMEM" for v in v_r2), str(v_r2))

    # M11: remove header default `= false` specifically on `leap_q4_gdn_raw_fp16_state_only_seqs4`
    m_decl = re.search(rf"\bvoid\s+{re.escape(SEQS4_LAUNCHER_NAME)}\s*\(", hpp_raw)
    assert m_decl is not None
    d_po = m_decl.end() - 1
    d_pc = find_matching_delim(hpp_raw, d_po, "(", ")")
    assert d_pc > d_po
    decl_orig = hpp_raw[m_decl.start() : d_pc + 1]
    decl_mut = _replace_once(decl_orig, r"bool\s+write_ph128\s*=\s*false", "bool write_ph128", "M11_HPP_NO_DEFAULT")
    m_hpp = hpp_raw.replace(decl_orig, decl_mut, 1)
    v_r1 = audit_r1_wiring(m_hpp, hip_raw, seams_raw)
    check_killed("M11_HPP_NO_DEFAULT", any(v.code == "R1_HPP_DEFAULT_PH128_MISSING" for v in v_r1), str(v_r1))

    # M12: host launcher passes wrong total_rows (0 instead of rows) to `<false, true, true>` kernel
    l_def = extract_function_def(hip_raw, SEQS4_LAUNCHER_NAME, require_template=False)
    assert l_def is not None
    l_orig = l_def[0]
    l_mut = re.sub(
        r"(output_sigmoid\s*,\s*)rows(\s*\)\s*;)",
        r"\g<1>0\g<2>",
        l_orig,
        count=1,
    )
    if l_mut == l_orig:
        raise AssertionError("Mutant M12_LAUNCHER_WRONG_TOTAL_ROWS failed to apply")
    v_r1 = audit_r1_wiring(hpp_raw, hip_raw.replace(l_orig, l_mut, 1), seams_raw)
    check_killed("M12_LAUNCHER_WRONG_TOTAL_ROWS", any(v.code == "R1_LAUNCHER_PH128_ARGS_BAD" for v in v_r1), str(v_r1))

    # M13: helper forwards conv.n (seq count) instead of n (total rows) to can_ph128.
    # The rows argument now lives inside q4_ph128_decide; inject the fault there by
    # binding the helper's local `n` name to conv.n-sized garbage via max_rows abuse:
    # replace the helper's `n > max_rows` guard bound usage is not the can arg, so
    # instead corrupt the forwarded rows argument directly.
    ph_mut = _replace_once(
        ph_orig,
        r"(can_ph128\s*\([^;]*,\s*int\s*\(\s*b\.wo\.n_out\s*\)\s*,\s*)n(\s*\))",
        r"\g<1>0\g<2>",
        "M13_SEAMS_CAN_USES_CONV_N",
    )
    ok, msg = run_r4_seams_dispatch(seams_raw.replace(ph_orig, ph_mut, 1))
    check_killed("M13_SEAMS_CAN_USES_CONV_N", not ok, msg)

    # M14: seams_qwen4.cpp passes gdn_out_fp32 (nullptr under ph128!) to e->lin instead of e->gated_
    s_mut = _replace_once(
        s_blk,
        r"(e->lin\s*\(\s*b\.wo\s*,\s*)e->gated_(\s*,)",
        r"\g<1>gdn_out_fp32\g<2>",
        "M14_SEAMS_LIN_USES_NULL_X",
    )
    ok, msg = run_r4_seams_dispatch(seams_raw.replace(s_blk, s_mut, 1))
    check_killed("M14_SEAMS_LIN_USES_NULL_X", not ok, msg)

    # M15: helper drops v_heads * s_dim == b.wo.n_in geometry guard
    # (guard moved into q4_ph128_decide during the refactor)
    ph_mut = _replace_once(
        ph_orig,
        r"e->v_heads_\s*\*\s*e->s_dim_\s*!=\s*int\s*\(\s*b\.wo\.n_in\s*\)",
        "false",
        "M15_SEAMS_DROP_GEOM_GUARD",
    )
    ok, msg = run_r4_seams_dispatch(seams_raw.replace(ph_orig, ph_mut, 1))
    check_killed("M15_SEAMS_DROP_GEOM_GUARD", not ok, msg)

    # M16: seqs4 kernel fails to suppress `out_p` under WRITE_PH128=true (redundant FP32 DRAM write)
    k_mut = _replace_once(
        k_orig,
        r"out_p\s*=\s*WRITE_PH128\s*\?\s*nullptr\s*:\s*\(out\s*\+\s*std::size_t\(first\)\s*\*\s*d_inner\)",
        "out_p = (!out) ? nullptr : (out + std::size_t(first) * d_inner)",
        "M16_KERNEL_WRITES_OUT_IN_PH128",
    )
    ok, msg = run_r3_fiber_verification(hip_raw.replace(k_orig, k_mut, 1))
    check_killed("M16_KERNEL_WRITES_OUT_IN_PH128", not ok, msg)

    # M17: remove `#if defined(__MUSA_ARCH__)` around `"+R"(t)` (leaks device asm to host pass)
    b_mut = _replace_once(
        b_orig,
        r'#if\s+defined\s*\(\s*__MUSA_ARCH__\s*\)\s*\n(\s*asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*t\s*\)\s*::\s*"memory"\s*\)\s*;)\s*\n#endif',
        r"\g<1>",
        "M17_LEAK_PLUS_R_TO_MUSA_HOST",
    )
    v_r2 = audit_r2_zero_lmem_and_guards(hip_raw.replace(b_orig, b_mut, 1))
    check_killed("M17_LEAK_PLUS_R_TO_MUSA_HOST", any(v.code == "R2_MUSA_HOST_PLUS_R_LEAK" for v in v_r2), str(v_r2))

    # M18: corrupt WRITE_PH128 to alias s_q without inter-row barrier (causes reverse-warp SMEM WAR race across t=0->1!)
    b_mut = _replace_once(
        b_orig,
        r"s_out\[tid\]\s*=\s*val;(.*?)reinterpret_cast<const float4\*>\(s_out\)",
        r"s_q[tid] = val;\1reinterpret_cast<const float4*>(s_q)",
        "M18_PH128_SQ_ALIAS_WAR_RACE",
    )
    ok, msg = run_r3_fiber_verification(hip_raw.replace(b_orig, b_mut, 1))
    check_killed("M18_PH128_SQ_ALIAS_WAR_RACE", not ok, msg)

    return survivors


# =============================================================================
# 6. unittest TestCase Entrypoints
# =============================================================================

class TestWaveX8B2GdnSeqs4Ph128(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp_raw = GDN_HPP_PATH.read_text(encoding="utf-8")
        cls.hip_raw = GDN_HIP_PATH.read_text(encoding="utf-8")
        cls.seams_raw = SEAMS_CPP_PATH.read_text(encoding="utf-8")

    def test_r1_header_kernel_seams_wiring(self) -> None:
        viols = audit_r1_wiring(self.hpp_raw, self.hip_raw, self.seams_raw)
        self.assertEqual(
            viols,
            [],
            "R1 wiring audit failed:\n" + "\n".join(f"  - [{v.code}] {v.detail}" for v in viols),
        )

    def test_r2_zero_lmem_and_zero_race_static(self) -> None:
        viols = audit_r2_zero_lmem_and_guards(self.hip_raw)
        self.assertEqual(
            viols,
            [],
            "R2 zero-LMEM/guards audit failed:\n" + "\n".join(f"  - [{v.code}] {v.detail}" for v in viols),
        )

    def test_r3_512t_multiseq_ph128_layout_exactness(self) -> None:
        ok, msg = run_r3_fiber_verification(self.hip_raw)
        self.assertTrue(ok, f"R3 512-fiber multi-seq PH128 verification failed:\n{msg}")

    def test_r4_seams_fallback_and_dispatch_matrix(self) -> None:
        ok, msg = run_r4_seams_dispatch(self.seams_raw)
        self.assertTrue(ok, f"R4 seams_qwen4 dispatch matrix failed:\n{msg}")

    def test_r5_adversarial_single_fault_mutants(self) -> None:
        # Baseline MUST be green before running single-fault mutations on real sources
        v1 = audit_r1_wiring(self.hpp_raw, self.hip_raw, self.seams_raw)
        self.assertEqual(v1, [], f"Baseline R1 not green before R5 mutations: {v1}")
        v2 = audit_r2_zero_lmem_and_guards(self.hip_raw)
        self.assertEqual(v2, [], f"Baseline R2 not green before R5 mutations: {v2}")
        survivors = _run_mutant_kill_suite(self.hpp_raw, self.hip_raw, self.seams_raw)
        self.assertEqual(
            survivors,
            [],
            f"R5 adversarial mutants survived ({len(survivors)}):\n" + "\n".join(f"  - {s}" for s in survivors),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
