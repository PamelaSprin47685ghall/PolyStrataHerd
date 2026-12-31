#!/usr/bin/env python3
"""
Wave X12-A Phase A: Adversarial TDD RED Verification Suite for GDN head32_512
(addrspace(1) snap/out/q8, VGPR 123->~60 clamping, dead-warp shfl elimination,
 and 1-barrier s_out[0..127] WRITE_PH128 with inter-row overlap).

Ordered Requirements (N = 5):
  R1_SNAP_ADDRSPACE1_AND_POWER2_HK
  R2_VGPR_CLAMP_AND_NO_SWARP_PTR_PARK_TRIVIEW
  R3_INLINE_L2_NO_DEAD_WARP_AND_PH128_SOUT_1BARRIER
  R4_512FIBER_MULTIROW_0ULP_AND_ZERO_WAR_RAW_RACE
  R5_ADVERSARIAL_SINGLE_FAULT_MUTANTS
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
GDN_HIP = REPO_ROOT / "features/leapquant-v3/src/gdn_leap.hip"

BODY_NAME = "leap_q4_gdn_raw_fp16_head32_512_musa_body"
MAIN_KERNEL = "leap_q4_gdn_raw_fp16_head32_512_musa_kernel"
SEQS4_KERNEL = "leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel"
SEQS4_DPAR_KERNEL = "leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel"
SEQS8_KERNEL = "leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel"

MUSA_DEV_MACROS = {"__MUSA_BUILD__": 1, "__MUSA_ARCH__": 210}
MUSA_HOST_MACROS = {"__MUSA_BUILD__": 1}
NON_MUSA_MACROS: Dict[str, int] = {}

CACHE_DIR = Path(tempfile.gettempdir()) / "poly_wave_x12a_gdn_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Violation:
    code: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.code}] {self.detail}"


# =============================================================================
# 1. Source Parsing, Preprocessor View & Structural Helpers
# =============================================================================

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
    s = strip_comments(expr).strip()

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in macros else "0"

    s = re.sub(r"\bdefined\s*\(\s*(\w+)\s*\)|\bdefined\s+(\w+)", repl_defined, s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)

    def repl_ident(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not"):
            return tok
        return str(macros.get(tok, 0))

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl_ident, s)
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_view(src: str, macros: Dict[str, int]) -> str:
    lines = src.splitlines(keepends=True)
    out: List[str] = []
    stack: List[List[bool]] = []  # [parent_active, any_taken, cur_active]
    for line in lines:
        s = line.lstrip()
        if s.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                parent_act = all(st[2] for st in stack)
                if kw == "ifdef":
                    cond = (rest.split()[0] in macros) if rest else False
                    stack.append([parent_act, parent_act and cond, parent_act and cond])
                    out.append("\n")
                    continue
                if kw == "ifndef":
                    cond = (rest.split()[0] not in macros) if rest else False
                    stack.append([parent_act, parent_act and cond, parent_act and cond])
                    out.append("\n")
                    continue
                if kw == "if":
                    cond = _eval_pp_expr(rest, macros)
                    stack.append([parent_act, parent_act and cond, parent_act and cond])
                    out.append("\n")
                    continue
                if kw == "elif" and stack:
                    pa, taken, _ = stack[-1]
                    cond = _eval_pp_expr(rest, macros) if (pa and not taken) else False
                    stack[-1][1] = taken or cond
                    stack[-1][2] = pa and (not taken) and cond
                    out.append("\n")
                    continue
                if kw == "else" and stack:
                    pa, taken, _ = stack[-1]
                    stack[-1][2] = pa and (not taken)
                    stack[-1][1] = True
                    out.append("\n")
                    continue
                if kw == "endif" and stack:
                    stack.pop()
                    out.append("\n")
                    continue
        if all(st[2] for st in stack):
            out.append(line)
        else:
            out.append("\n")
    return "".join(out)


def find_matching_delim(s: str, start: int, op: str = "{", cl: str = "}") -> int:
    depth = 0
    i, n = start, len(s)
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
        if ch == op:
            depth += 1
        elif ch == cl:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unmatched {op!r} at offset {start}")


def extract_function_def(
    src: str, name: str, require_template: bool = False
) -> Optional[Tuple[str, str, str]]:
    """Return (full_def, header_before_brace, body_inside_braces) or None."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        pos = m.start()
        # Reject call sites: look back on same statement/line for return type/qualifiers.
        line_start = src.rfind("\n", 0, pos) + 1
        prefix = src[line_start:pos]
        if any(tok in prefix for tok in ("=", "return ", "if ", "else ", "(", "?", ":")):
            # Could still be trailing return or qualifier; check paren close -> '{'.
            pass
        p_open = src.find("(", pos)
        try:
            p_close = find_matching_delim(src, p_open, "(", ")")
        except ValueError:
            continue
        after = src[p_close + 1 :]
        hm = re.match(r"\s*(?:noexcept\s*)?(?:const\s*)?\{", after)
        if not hm:
            continue
        b_open = p_close + 1 + hm.end() - 1
        b_close = find_matching_delim(src, b_open, "{", "}")
        # Walk backward to capture attributes/template/return type.
        # Find previous ';' or '}' outside template angle brackets.
        scan = pos - 1
        while scan > 0:
            if src[scan] in (";", "}"):
                scan += 1
                break
            scan -= 1
        full_start = scan
        while full_start < pos and src[full_start].isspace():
            full_start += 1
        full = src[full_start : b_close + 1]
        header = src[full_start:b_open]
        if require_template and "template" not in header:
            continue
        body = src[b_open + 1 : b_close]
        return full, header, body
    return None


def extract_struct_def(src: str, name: str) -> Optional[str]:
    m = re.search(rf"\bstruct\s+{re.escape(name)}\s*\{{", src)
    if not m:
        return None
    bo = src.find("{", m.start())
    bc = find_matching_delim(src, bo, "{", "}")
    semi = src.find(";", bc)
    return src[m.start() : (semi + 1 if semi >= 0 else bc + 1)]


def find_enclosing_if_blocks(code: str, cond_regex: str) -> List[Tuple[int, int, str]]:
    out: List[Tuple[int, int, str]] = []
    for m in re.finditer(r"\bif\s+(?:constexpr\s*)?\(", code):
        p_open = code.find("(", m.start())
        try:
            p_close = find_matching_delim(code, p_open, "(", ")")
        except ValueError:
            continue
        cond = code[p_open + 1 : p_close]
        if not re.search(cond_regex, cond):
            continue
        after = code[p_close + 1 :]
        bm = re.match(r"\s*\{", after)
        if not bm:
            continue
        bo = p_close + 1 + bm.end() - 1
        bc = find_matching_delim(code, bo, "{", "}")
        out.append((m.start(), bc + 1, code[bo + 1 : bc]))
    return out


def find_local_stack_arrays(body: str) -> List[str]:
    found: List[str] = []
    for m in re.finditer(
        r"(?<!__shared__\s)\b(?:float|double|int|uint32_t|int32_t|uint16_t|uint8_t|uint4|float4|__half|__half2)\s+"
        r"([A-Za-z_]\w*)\s*\[\s*[^\]]+\s*\]",
        body,
    ):
        line_start = body.rfind("\n", 0, m.start()) + 1
        line = body[line_start : m.end()]
        if "__shared__" in line or "constexpr" in line or "static " in line:
            continue
        found.append(m.group(1))
    return found


def estimate_static_smem_bytes(body: str, consts: Dict[str, int]) -> Tuple[int, List[Tuple[str, int]]]:
    type_sizes = {
        "float": 4,
        "uint32_t": 4,
        "int32_t": 4,
        "int": 4,
        "unsigned": 4,
        "uint16_t": 2,
        "uint8_t": 1,
    }
    total = 0
    decls: List[Tuple[str, int]] = []
    for m in re.finditer(
        r"\b__shared__\s+(float|uint32_t|int32_t|int|unsigned|uint16_t|uint8_t)\s+([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]\s*;",
        body,
    ):
        ty, name, dim_expr = m.group(1), m.group(2), m.group(3).strip()
        dim_eval = dim_expr
        for k, v in consts.items():
            dim_eval = re.sub(rf"\b{re.escape(k)}\b", str(v), dim_eval)
        n_elem = int(eval(dim_eval, {"__builtins__": {}}, {}))
        nbytes = type_sizes[ty] * n_elem
        total += nbytes
        decls.append((name, nbytes))
    return total, decls


def count_plus_r_operands(asm_stmt: str) -> int:
    return len(re.findall(r'"\+R"', asm_stmt))


# =============================================================================
# 2. R1, R2, R3 Static Tri-View Auditors
# =============================================================================

def audit_r1_snap_addrspace1_and_power2_hk(raw_src: str) -> List[Violation]:
    errs: List[Violation] = []
    dev = strip_comments(preprocess_view(raw_src, MUSA_DEV_MACROS))

    # 1. Legacy leap_snap_of preserved untouched for 20+ other kernels
    if extract_function_def(dev, "leap_snap_of") is None:
        errs.append(Violation("R1_LEGACY_SNAP_OF_DELETED", "Must preserve legacy `leap_snap_of` for other callers"))

    # 2. New integer-offset helpers leap_snap_hit & leap_snap_off
    hit_def = extract_function_def(dev, "leap_snap_hit")
    off_def = extract_function_def(dev, "leap_snap_off")
    if hit_def is None:
        errs.append(Violation("R1_MISSING_LEAP_SNAP_HIT", "Missing `leap_snap_hit(unsigned snaps, int row)` helper"))
    else:
        if not re.search(r"\brow\s*<\s*32\b", hit_def[2]) or not re.search(r"\(\s*snaps\s*>>\s*row\s*\)\s*&\s*1u", hit_def[2]):
            errs.append(Violation("R1_SNAP_HIT_SEMANTICS", "`leap_snap_hit` must check `row < 32 && ((snaps >> row) & 1u)`"))
    if off_def is None:
        errs.append(Violation("R1_MISSING_LEAP_SNAP_OFF", "Missing `leap_snap_off(std::size_t stride, unsigned snaps, int row)` helper"))
    else:
        if "__popc" not in off_def[2]:
            errs.append(Violation("R1_SNAP_OFF_NO_POPC", "`leap_snap_off` must compute compact slot offset via `__popc`"))

    # 3. Body uses snap_state_base + leap_snap_hit + leap_snap_off, NEVER leap_snap_of
    bdef = extract_function_def(dev, BODY_NAME, require_template=True)
    if bdef is None:
        return errs + [Violation("R1_BODY_MISSING", f"Missing {BODY_NAME}")]
    _, b_hdr, b_body = bdef

    if re.search(r"\bleap_snap_of\s*\(", b_body):
        errs.append(Violation("R1_BODY_STILL_CALLS_LEAP_SNAP_OF", f"{BODY_NAME} still calls generic-ptr `leap_snap_of(...)`"))
    if "leap_snap_hit" not in b_body or "leap_snap_off" not in b_body:
        errs.append(Violation("R1_BODY_MISSING_SNAP_HIT_OFF", f"{BODY_NAME} must write snapshots via `leap_snap_hit` + `leap_snap_off`"))
    if not re.search(r"kRawFp16HeadFloats", b_body):
        errs.append(
            Violation(
                "R1_BODY_MISSING_HEAD_OFFSET_FOR_SNAP",
                f"{BODY_NAME} must take raw `snap_state_base` and add `h * kRawFp16HeadFloats + leap_snap_off(...)` inside snap branch",
            )
        )

    # 4. Power-of-2 fast path for hk (eliminates 30x 64-bit Newton-Raphson div instructions)
    if not re.search(
        r"\(\s*\(\s*k_heads\s*&\s*\(\s*k_heads\s*-\s*1\s*\)\s*\)\s*==\s*0\s*\)\s*\?\s*\(\s*h\s*&\s*\(\s*k_heads\s*-\s*1\s*\)\s*\)\s*:\s*\(\s*h\s*%\s*k_heads\s*\)",
        b_body,
    ):
        errs.append(
            Violation(
                "R1_HK_POWER2_FASTPATH_MISSING",
                "`hk` must use power-of-2 bitmask fast path `((k_heads & (k_heads - 1)) == 0) ? (h & (k_heads - 1)) : (h % k_heads)`",
            )
        )

    # 5. All 4 caller kernels must NOT ternary-merge snap pointer with nullptr
    snap_ternary_pat = re.compile(
        r"\?\s*\(?\s*(?:snap_state|snap_base|alt_base|seqs\.snap\s*\[\s*s\s*\])\s*\+[^:?;\n]+:\s*nullptr"
    )
    for kname in (MAIN_KERNEL, SEQS4_KERNEL, SEQS4_DPAR_KERNEL, SEQS8_KERNEL):
        kdef = extract_function_def(dev, kname, require_template=True)
        if kdef is None:
            errs.append(Violation("R1_CALLER_MISSING", f"Caller kernel `{kname}` missing"))
            continue
        k_body = kdef[2]
        if snap_ternary_pat.search(k_body):
            errs.append(
                Violation(
                    "R1_CALLER_SNAP_NULL_MERGE",
                    f"`{kname}` still ternary-merges snap pointer with `nullptr` (degrades addrspace(1) -> addrspace(0))",
                )
            )
        # Also forbid `snaps != 0u ? (alt_base + ...) : nullptr` style
        if re.search(r"snap_state_h\s*=\s*[^;\n]*\?[^;\n]*:\s*nullptr", k_body):
            errs.append(
                Violation(
                    "R1_CALLER_SNAP_H_NULL_MERGE",
                    f"`{kname}` still assigns `snap_state_h = ... ? ... : nullptr`",
                )
            )

    # 6. seqs4 & seqs4_dparity out_p must use compile-time `WRITE_PH128 ? nullptr : (out + ...)` (no `|| !out` merge)
    for kname in (SEQS4_KERNEL, SEQS4_DPAR_KERNEL):
        kdef = extract_function_def(dev, kname, require_template=True)
        if kdef is None:
            continue
        k_body = kdef[2]
        if re.search(r"out_p\s*=\s*\(\s*WRITE_PH128\s*\|\|\s*!\s*out\s*\)", k_body):
            errs.append(
                Violation(
                    "R1_SEQS4_OUTP_RUNTIME_NULL_MERGE",
                    f"`{kname}` still uses runtime `(WRITE_PH128 || !out) ? nullptr : ...` on `out_p`",
                )
            )
        if not re.search(r"out_p\s*=\s*WRITE_PH128\s*\?\s*nullptr\s*:", k_body):
            errs.append(
                Violation(
                    "R1_SEQS4_OUTP_NOT_COMPILETIME",
                    f"`{kname}` must assign `out_p = WRITE_PH128 ? nullptr : (out + ...)`",
                )
            )

    return errs


def audit_r2_vgpr_clamp_and_no_swarp_park_triview(raw_src: str) -> List[Violation]:
    errs: List[Violation] = []
    dev = strip_comments(preprocess_view(raw_src, MUSA_DEV_MACROS))
    host = strip_comments(preprocess_view(raw_src, MUSA_HOST_MACROS))
    non = strip_comments(preprocess_view(raw_src, NON_MUSA_MACROS))

    # 1. raw_fp16_dot8_decay: local dc_loc + single-operand "+R" barrier in MUSA dev view
    dot_dev = extract_function_def(dev, "raw_fp16_dot8_decay")
    if dot_dev is None:
        errs.append(Violation("R2_DOT8_MISSING", "Missing `raw_fp16_dot8_decay`"))
    else:
        if not re.search(r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*[A-Za-z_]\w*\s*\)\s*\)', dot_dev[2]):
            errs.append(
                Violation(
                    "R2_DOT8_MISSING_DC_PLUS_R",
                    "`raw_fp16_dot8_decay` missing MUSA single-operand `asm volatile(\"\" : \"+R\"(dc_loc))` anti-CSE guard",
                )
            )

    # 2. raw_fp16_update8_dotq: "+R" anchors on out_w.x/.y/.z/.w in MUSA dev view
    upd_dev = extract_function_def(dev, "raw_fp16_update8_dotq")
    if upd_dev is None:
        errs.append(Violation("R2_UPD8_MISSING", "Missing `raw_fp16_update8_dotq`"))
    else:
        for lane in ("x", "y", "z", "w"):
            if not re.search(rf'"\+R"\s*\(\s*out_w\.{lane}\s*\)', upd_dev[2]):
                errs.append(
                    Violation(
                        f"R2_UPD8_MISSING_OUTW_{lane.upper()}_PLUS_R",
                        f"`raw_fp16_update8_dotq` missing `\"+R\"(out_w.{lane})` anti-MachineSink anchor",
                    )
                )

    # 3. head32_512_musa_body: s0..s3 loop anti-hoist guard + NO s_warp[12..15] pointer parking
    b_dev = extract_function_def(dev, BODY_NAME, require_template=True)
    if b_dev is None:
        return errs + [Violation("R2_BODY_MISSING", f"Missing {BODY_NAME}")]
    b_body = b_dev[2]

    # Locate main row loop and check s0..s3 guard between INLINE_L2_QK end and dot8_decay
    dot_pos = b_body.find("raw_fp16_dot8_decay(")
    loop_m = re.search(r"\bfor\s*\(\s*int\s+t\s*=\s*0\s*;\s*t\s*<\s*loop_rows\s*;\s*\+\+t\s*\)\s*\{", b_body)
    if loop_m is None or dot_pos < 0:
        errs.append(Violation("R2_BODY_LOOP_MISSING", "Main row loop or `raw_fp16_dot8_decay` missing"))
    else:
        pre_dot = b_body[loop_m.start() : dot_pos]
        for sreg in ("s0", "s1", "s2", "s3"):
            if not re.search(rf'"\+R"\s*\(\s*{sreg}\.[xyzw]\s*\)', pre_dot):
                errs.append(
                    Violation(
                        f"R2_MISSING_STATE_UNPACK_BARRIER_{sreg.upper()}",
                        f"Missing in-loop `\"+R\"({sreg}.*)` guard before `raw_fp16_dot8_decay` (prevents bb.7 premature >>16 stall / V=124 PRIV=140 LMEM spill)",
                    )
                )

    # Forbidden s_warp[12..15] uint64_t -> inttoptr pointer parking
    if re.search(r"\bs_warp\s*\+\s*12\b|\bs_warp\s*\[\s*1[2-5]\s*\]", b_body):
        errs.append(Violation("R2_SWARP_PTR_PARK_REMAINS", f"{BODY_NAME} still references `s_warp[12..15]` pointer parking"))
    if re.search(r"\bconst\s+volatile\s+(?:std::)?uint32_t\s*\*", b_body):
        errs.append(Violation("R2_VOLATILE_PTR_RELOAD_REMAINS", f"{BODY_NAME} still reloads parked pointers via `const volatile uint32_t*`"))
    if re.search(r"static_cast\s*<\s*std::uintptr_t\s*>", b_body):
        errs.append(Violation("R2_INTTOPTR_REMAINS", f"{BODY_NAME} still contains `uintptr_t` inttoptr generic-addrspace cast"))

    # Every asm statement with "+R" in dev view across these 3 functions must have <= 2 operands
    for fname, fdef in (("raw_fp16_dot8_decay", dot_dev), ("raw_fp16_update8_dotq", upd_dev), (BODY_NAME, b_dev)):
        if fdef is None:
            continue
        for am in re.finditer(r"\basm\s+volatile\s*\([^;]*\)\s*;", fdef[2]):
            ops = count_plus_r_operands(am.group(0))
            if ops > 2:
                errs.append(
                    Violation(
                        "R2_MULTI_OP_PLUS_R_FORBIDDEN",
                        f"`{fname}` has `asm volatile` with {ops} `\"+R\"` operands (max 2 on mp_21)",
                    )
                )

    # 4. Tri-view leak guard: MUSA_HOST and NON_MUSA must have ZERO "+R" and ZERO __musa_*
    for view_name, view_src in (("MUSA_HOST", host), ("NON_MUSA", non)):
        for fname, req_tpl in (
            ("raw_fp16_dot8_decay", False),
            ("raw_fp16_update8_dotq", False),
            (BODY_NAME, True),
        ):
            fdef = extract_function_def(view_src, fname, require_template=req_tpl)
            if fdef is None:
                if view_name == "MUSA_HOST":
                    errs.append(Violation("R2_HOST_VIEW_FUNC_MISSING", f"{fname} missing in {view_name} view"))
                continue
            if '"+R"' in fdef[2]:
                errs.append(Violation("R2_PLUS_R_LEAK_NON_DEV", f"`{fname}` leaks `\"+R\"` into {view_name} view"))
            if "__musa_" in fdef[2]:
                errs.append(Violation("R2_MUSA_INTRINSIC_LEAK", f"`{fname}` leaks `__musa_*` into {view_name} view"))

    # 5. Exact static SMEM 2,112 B, 0 local stack arrays, 0 atomics
    smem_b, decls = estimate_static_smem_bytes(b_body, {"kHeadDim": 128})
    got_names = [d[0] for d in decls]
    if smem_b != 2112 or got_names != ["s_q", "s_k", "s_v", "s_out", "s_warp"]:
        errs.append(
            Violation(
                "R2_SMEM_CHANGED",
                f"{BODY_NAME} static SMEM must stay exact 2112 B [s_q, s_k, s_v, s_out, s_warp], got {smem_b} B {got_names}",
            )
        )
    arrs = find_local_stack_arrays(b_body)
    if arrs:
        errs.append(Violation("R2_LOCAL_STACK_ARRAY", f"{BODY_NAME} declares local stack arrays: {arrs}"))
    if re.search(r"\batomic\w*\s*\(", b_body):
        errs.append(Violation("R2_ATOMIC_FORBIDDEN", f"{BODY_NAME} contains forbidden atomic*()"))

    return errs


def audit_r3_inline_l2_and_ph128_sout_1barrier(raw_src: str) -> List[Violation]:
    errs: List[Violation] = []
    dev = strip_comments(preprocess_view(raw_src, MUSA_DEV_MACROS))
    non = strip_comments(preprocess_view(raw_src, NON_MUSA_MACROS))

    b_dev = extract_function_def(dev, BODY_NAME, require_template=True)
    if b_dev is None:
        return [Violation("R3_BODY_MISSING", f"Missing {BODY_NAME}")]
    b_body = b_dev[2]

    # 1. INLINE_L2_QK non-EXACT_SQRT shfl must be guarded by `if (tid < 2 * kHeadDim)`
    inl_blks = find_enclosing_if_blocks(b_body, r"^\s*INLINE_L2_QK\s*$")
    if not inl_blks:
        errs.append(Violation("R3_INLINE_L2_BLOCK_MISSING", "Missing `if constexpr (INLINE_L2_QK)` block"))
    else:
        inl = inl_blks[0][2]
        ex_blks = find_enclosing_if_blocks(inl, r"^\s*EXACT_SQRT\s*$")
        if not ex_blks:
            errs.append(Violation("R3_EXACT_SQRT_BLOCK_MISSING", "Missing `if constexpr (EXACT_SQRT)` inside INLINE_L2_QK"))
        else:
            after_ex = inl[ex_blks[0][1] :]
            # Extract else branch of EXACT_SQRT
            em = re.match(r"\s*else\s*\{", after_ex)
            if not em:
                errs.append(Violation("R3_EXACT_SQRT_ELSE_MISSING", "Missing `else` branch of `EXACT_SQRT`"))
            else:
                eo = em.end() - 1
                ec = find_matching_delim(after_ex, eo, "{", "}")
                fast_l2 = after_ex[eo + 1 : ec]
                guarded = find_enclosing_if_blocks(fast_l2, r"\btid\s*<\s*2\s*\*\s*kHeadDim\b")
                if not guarded or "__shfl_xor_sync" not in guarded[0][2]:
                    errs.append(
                        Violation(
                            "R3_INLINE_L2_DEAD_WARP_SHFL",
                            "Non-EXACT_SQRT `INLINE_L2_QK` shfl loop must be guarded by `if (tid < 2 * kHeadDim)` to stop Warps 8..15 MUTEX contention",
                        )
                    )

    # 2. WRITE_PH128 quantization block: uses s_out[0..127], ZERO shfl in tid<128, ONLY 1 barrier (NO inter-row Barrier B)
    ph_blks = [b for b in find_enclosing_if_blocks(b_body, r"\bWRITE_PH128\b") if "131072" in b[2]]
    if len(ph_blks) != 1:
        return errs + [Violation("R3_PH128_BLOCK_MISSING", f"Expected 1 WRITE_PH128 quant block, found {len(ph_blks)}")]
    qblk = ph_blks[0][2]

    # Must NOT write to s_q or touch s_warp in WRITE_PH128 (s_q/s_warp[0..7] clash with next row t+1 without Barrier B!)
    if re.search(r"\bs_q\b", qblk):
        errs.append(Violation("R3_PH128_STILL_USES_SQ", "`WRITE_PH128` must reuse dead `s_out[0..127]`, NEVER `s_q`"))
    if re.search(r"\bs_warp\b", qblk):
        errs.append(Violation("R3_PH128_STILL_USES_SWARP", "`WRITE_PH128` must NOT touch `s_warp` (prevents WAR clash with next row)"))
    if not re.search(r"\bs_out\s*\[\s*tid\s*\]\s*=\s*val\s*;", qblk):
        errs.append(Violation("R3_PH128_MISSING_SOUT_STORE", "`WRITE_PH128` must store `s_out[tid] = val;` under `tid < kHeadDim`"))
    if not re.search(r"reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\(\s*s_out\s*\)", qblk):
        errs.append(Violation("R3_PH128_MISSING_SOUT_F4_LOAD", "`WRITE_PH128` `tid < 32` must load `const float4*` from `s_out`"))

    # tid < kHeadDim stage must have ZERO __shfl_xor_sync and ZERO fmaxf
    t128_blks = find_enclosing_if_blocks(qblk, r"\btid\s*<\s*kHeadDim\b")
    if not t128_blks:
        errs.append(Violation("R3_PH128_MISSING_TID128_STAGE", "`WRITE_PH128` missing `if (tid < kHeadDim)` store stage"))
    else:
        t128 = t128_blks[0][2]
        if "__shfl_xor_sync" in t128:
            errs.append(Violation("R3_PH128_4WARP_SHFL_REMAINS", "`WRITE_PH128` `tid < kHeadDim` stage must have 0 `__shfl_xor_sync`"))
        if "fmaxf" in t128:
            errs.append(Violation("R3_PH128_4WARP_FMAXF_REMAINS", "`WRITE_PH128` `tid < kHeadDim` stage must have 0 `fmaxf`"))

    # Strictly 1 __syncthreads() in WRITE_PH128 (Barrier B `if (t + 1 < loop_rows) __syncthreads()` deleted!)
    syncs = re.findall(r"\b__syncthreads\s*\(\s*\)", qblk)
    if len(syncs) != 1:
        errs.append(
            Violation(
                "R3_PH128_BARRIER_COUNT_NE1",
                f"`WRITE_PH128` must contain strictly 1 `__syncthreads()` (no inter-row Barrier B), found {len(syncs)}",
            )
        )
    if re.search(r"\bt\s*\+\s*1\s*<\s*loop_rows\b", qblk):
        errs.append(Violation("R3_PH128_INTERROW_BARRIER_B_REMAINS", "`WRITE_PH128` still contains inter-row `t + 1 < loop_rows` guard"))

    # MUSA fast reciprocal + amax > 0.0f guard; non-MUSA must NOT leak herd::musa_math
    if not re.search(r"\bamax\s*>\s*0(?:\.0f?)?", qblk):
        errs.append(Violation("R3_PH128_AMAX_GUARD_MISSING", "`WRITE_PH128` missing `amax > 0.0f` NaN guard"))
    if not re.search(r"\bherd::musa_math::rcpf_fast\s*\(\s*amax\s*\)", qblk):
        errs.append(Violation("R3_PH128_RCPF_FAST_MISSING", "MUSA `WRITE_PH128` missing `herd::musa_math::rcpf_fast(amax)`"))
    if not re.search(r"\bq8_p\b", qblk):
        errs.append(Violation("R3_PH128_NOT_USING_NATIVE_Q8P", "`WRITE_PH128` must directly address native `addrspace(1)` parameter `q8_p`"))

    b_non = extract_function_def(non, BODY_NAME, require_template=True)
    if b_non is not None:
        non_ph = [b for b in find_enclosing_if_blocks(b_non[2], r"\bWRITE_PH128\b") if "131072" in b[2]]
        if non_ph and "herd::musa_math" in non_ph[0][2]:
            errs.append(Violation("R3_NON_MUSA_MATH_LEAK", "Non-MUSA `WRITE_PH128` leaks `herd::musa_math`"))

    return errs


# =============================================================================
# 3. R4: Real-Source 512-Fiber Byte-Tracked SMEM & Adversarial Scheduler Harness
# =============================================================================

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
#include <unistd.h>
#include <vector>

struct dim3_sim { unsigned x = 0, y = 0, z = 0; };
struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct __half { uint16_t bits; };
struct __half2 { uint16_t lo, hi; };

static dim3_sim threadIdx{0, 0, 0};
static dim3_sim blockIdx{0, 0, 0};

constexpr int kHeadDim = 128;
constexpr std::size_t kRawFp16HeadFloats = (std::size_t(kHeadDim) * std::size_t(kHeadDim)) / 2u;

struct SeqBatch {
    static constexpr int kMax = 32;
    int n = 0;
    int first[kMax] = {};
    int rows[kMax] = {};
    float* state[kMax] = {};
    float* snap[kMax] = {};
};

struct LeapQ8Block { uint16_t d, s; int8_t qs[32]; };
namespace strata::kernels {
inline float q8_1_finite(float x) { return std::isfinite(x) ? x : 0.0f; }
inline float q81_div(float a, float b) { return a / b; }
inline int8_t q8_1_quant(float x, float d, float amax) {
    if (amax <= 0.0f || d <= 0.0f) return 0;
    int q = int(std::nearbyintf(x / d));
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return static_cast<int8_t>(q);
}
}

static inline uint32_t f2u(float f) { return std::bit_cast<uint32_t>(f); }
static inline float u2f(uint32_t u) { return std::bit_cast<float>(u); }
static inline int __popc(unsigned x) { return __builtin_popcount(x); }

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

static inline float2 __half22float2(__half2 h) { return {f16_to_f32(h.lo), f16_to_f32(h.hi)}; }
static inline __half2 __floats2half2_rn(float a, float b) { return {f32_to_f16(a), f32_to_f16(b)}; }
static inline __half __float2half(float f) { return {f32_to_f16(f)}; }
static inline uint16_t __half_as_ushort(__half h) { return h.bits; }
static inline int __float2int_rn(float x) { return int(std::nearbyintf(x)); }

namespace herd::musa_math {
static inline float rsqrtf_fast(float x) { return 1.0f / std::sqrt(x); }
static inline float rcpf_fast(float x) { return 1.0f / x; }
static inline float sigmoidf_fast(float x) { return 1.0f / (1.0f + std::exp(-x)); }
}

enum class FiberState { READY, WAIT_CTA, WAIT_SHFL, DONE };
enum class SchedMode { WARP0_LAG_REVERSE, INTERLEAVED_REVERSE, FORWARD };

struct FiberCta {
    static constexpr int kMaxT = 512;
    static constexpr std::size_t kStackBytes = 32768;
    int n_threads = 0;
    int cur_tid = -1;
    int cta_waiting = 0;
    int done_cnt = 0;
    uint32_t epoch = 1;
    int total_barriers = 0;
    int warp_shfl_calls[16] = {};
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

// Element-granular SMEM race detector (tracks WAR / RAW / WAW / UNINIT across barriers).
template <int N>
struct TrackedSmemF {
    const char* name = "smem";
    float data[N];
    uint32_t w_epoch[N];
    int w_tid[N];
    uint32_t r_epoch[N];
    int r_tid[N];
    uint32_t run_id = 0;

    void reset(const char* nm, uint32_t rid) {
        name = nm;
        run_id = rid;
        for (int i = 0; i < N; ++i) {
            data[i] = u2f(0x7fc01234u); // qNaN poison
            w_epoch[i] = 0u;
            w_tid[i] = -1;
            r_epoch[i] = 0u;
            r_tid[i] = -1;
        }
    }

    void check_idx(int idx, const char* op) const {
        if (idx < 0 || idx >= N) {
            std::fprintf(stderr, "SMEM_OOB(%s %s idx=%d N=%d tid=%d)\n",
                         name, op, idx, N, g_fcta ? g_fcta->cur_tid : -1);
            std::exit(92);
        }
    }

    void record_write(int idx, float v) {
        check_idx(idx, "write");
        const uint32_t ep = g_fcta->epoch;
        const int tid = g_fcta->cur_tid;
        if (w_epoch[idx] == ep && w_tid[idx] != tid) {
            std::fprintf(stderr, "SMEM_WAW_RACE(%s[%d] ep=%u prev_tid=%d cur_tid=%d)\n",
                         name, idx, ep, w_tid[idx], tid);
            std::exit(93);
        }
        if (r_epoch[idx] == ep && r_tid[idx] != tid) {
            std::fprintf(stderr, "SMEM_WAR_RACE(%s[%d] ep=%u reader_tid=%d writer_tid=%d)\n",
                         name, idx, ep, r_tid[idx], tid);
            std::exit(94);
        }
        data[idx] = v;
        w_epoch[idx] = ep;
        w_tid[idx] = tid;
    }

    float record_read(int idx) {
        check_idx(idx, "read");
        const uint32_t ep = g_fcta->epoch;
        const int tid = g_fcta->cur_tid;
        if (w_epoch[idx] == 0u) {
            std::fprintf(stderr, "SMEM_UNINIT_READ(%s[%d] ep=%u tid=%d)\n", name, idx, ep, tid);
            std::exit(95);
        }
        if (w_epoch[idx] == ep && w_tid[idx] != tid) {
            std::fprintf(stderr, "SMEM_RAW_RACE(%s[%d] ep=%u writer_tid=%d reader_tid=%d)\n",
                         name, idx, ep, w_tid[idx], tid);
            std::exit(96);
        }
        r_epoch[idx] = ep;
        r_tid[idx] = tid;
        return data[idx];
    }

    struct Proxy {
        TrackedSmemF* arr;
        int idx;
        operator float() const { return arr->record_read(idx); }
        Proxy& operator=(float v) { arr->record_write(idx, v); return *this; }
        Proxy& operator=(const Proxy& o) { return (*this = float(o)); }
    };

    Proxy operator[](int idx) { return Proxy{this, idx}; }
    Proxy operator[](unsigned idx) { return Proxy{this, int(idx)}; }
};

struct TrackedPtrF {
    TrackedSmemF<128>* arr128 = nullptr;
    int off = 0;
    float operator[](int idx) const { return arr128->record_read(off + idx); }
    TrackedPtrF operator+(int d) const { return TrackedPtrF{arr128, off + d}; }
};

static inline float4 tracked_load_f4(TrackedSmemF<128>& arr, int f4_idx) {
    int base = f4_idx * 4;
    return {
        arr.record_read(base + 0),
        arr.record_read(base + 1),
        arr.record_read(base + 2),
        arr.record_read(base + 3),
    };
}

static inline float4 tracked_load_f4_ptr(const TrackedPtrF& p, int f4_idx) {
    int base = p.off + f4_idx * 4;
    return {
        p.arr128->record_read(base + 0),
        p.arr128->record_read(base + 1),
        p.arr128->record_read(base + 2),
        p.arr128->record_read(base + 3),
    };
}

// Global CTA-scoped tracked SMEM banks reset on every CTA launch
static uint32_t g_cta_run_id = 0;
static TrackedSmemF<128> g_sm_q, g_sm_k, g_sm_v, g_sm_out;
static TrackedSmemF<16> g_sm_warp;

static void reset_cta_smem() {
    ++g_cta_run_id;
    g_sm_q.reset("s_q", g_cta_run_id);
    g_sm_k.reset("s_k", g_cta_run_id);
    g_sm_v.reset("s_v", g_cta_run_id);
    g_sm_out.reset("s_out", g_cta_run_id);
    g_sm_warp.reset("s_warp", g_cta_run_id);
}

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
        f->epoch++;
        f->total_barriers++;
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
        f->warp_shfl_calls[w]++;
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

struct CtaStats {
    int total_barriers = 0;
    int warp_shfl_calls[16] = {};
};

static CtaStats run_cta(int n_threads, unsigned bx, unsigned by, SchedMode mode, std::function<void()> fn) {
    static FiberCta cta;
    if (cta.stacks.size() < std::size_t(FiberCta::kMaxT) * FiberCta::kStackBytes) {
        cta.stacks.resize(std::size_t(FiberCta::kMaxT) * FiberCta::kStackBytes);
    }
    reset_cta_smem();
    cta.n_threads = n_threads;
    cta.cta_waiting = 0;
    cta.done_cnt = 0;
    cta.epoch = 1;
    cta.total_barriers = 0;
    std::memset(cta.warp_shfl_calls, 0, sizeof(cta.warp_shfl_calls));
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

    const int n_warps = n_threads >> 5;
    auto step_warp = [&](int w, bool rev_lane) -> bool {
        bool p = false;
        if (rev_lane) {
            for (int l = 31; l >= 0; --l) {
                int i = (w << 5) | l;
                if (cta.st[i] == FiberState::READY) {
                    cta.cur_tid = i;
                    threadIdx = {unsigned(i), 0, 0};
                    swapcontext(&cta.main_ctx, &cta.ctx[i]);
                    p = true;
                }
            }
        } else {
            for (int l = 0; l < 32; ++l) {
                int i = (w << 5) | l;
                if (cta.st[i] == FiberState::READY) {
                    cta.cur_tid = i;
                    threadIdx = {unsigned(i), 0, 0};
                    swapcontext(&cta.main_ctx, &cta.ctx[i]);
                    p = true;
                }
            }
        }
        return p;
    };

    while (cta.done_cnt < n_threads) {
        bool progressed = false;
        if (mode == SchedMode::WARP0_LAG_REVERSE) {
            // Drain Warps 1..15 to their next CTA barrier/DONE BEFORE Warp 0 gets a single step!
            // This maximally weaponizes missing Barrier B: Warps 1..15 rush into row t+1's qkv/L2
            // while Warp 0 hasn't even started reading s_out[0..127] for row t's WRITE_PH128!
            bool non0 = true;
            while (non0) {
                non0 = false;
                for (int w = n_warps - 1; w >= 1; --w) {
                    if (step_warp(w, true)) { non0 = true; progressed = true; }
                }
            }
            if (step_warp(0, true)) progressed = true;
        } else if (mode == SchedMode::INTERLEAVED_REVERSE) {
            for (int w = n_warps - 1; w >= 0; --w) {
                if (step_warp(w, (w & 1) == 0)) progressed = true;
            }
        } else {
            for (int w = 0; w < n_warps; ++w) {
                if (step_warp(w, false)) progressed = true;
            }
        }
        if (!progressed) {
            std::fprintf(stderr, "DEADLOCK: divergent __syncthreads() or __shfl_xor_sync() "
                                 "(bx=%u by=%u done=%d cta_wait=%d)\n",
                         bx, by, cta.done_cnt, cta.cta_waiting);
            std::exit(91);
        }
    }
    CtaStats stats;
    stats.total_barriers = cta.total_barriers;
    std::memcpy(stats.warp_shfl_calls, cta.warp_shfl_calls, sizeof(stats.warp_shfl_calls));
    return stats;
}

// Hardware mprotect(PROT_NONE) tail-guarded buffer
template <typename T>
struct GuardedBuf {
    void* map_base = nullptr;
    std::size_t map_bytes = 0;
    T* ptr = nullptr;
    std::size_t count = 0;

    GuardedBuf() = default;
    explicit GuardedBuf(std::size_t n_elems, bool prot_read_all = false) { alloc(n_elems, prot_read_all); }
    ~GuardedBuf() { release(); }
    GuardedBuf(const GuardedBuf&) = delete;
    GuardedBuf& operator=(const GuardedBuf&) = delete;

    void release() {
        if (map_base) {
            munmap(map_base, map_bytes);
            map_base = nullptr;
            ptr = nullptr;
            count = 0;
            map_bytes = 0;
        }
    }

    void alloc(std::size_t n_elems, bool prot_read_all = false) {
        release();
        count = n_elems;
        const std::size_t pg = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
        const std::size_t data_bytes = std::max<std::size_t>(n_elems * sizeof(T), 16u);
        const std::size_t rw_pages = ((data_bytes + pg - 1u) / pg) * pg;
        const std::size_t guard_bytes = 16u * pg; // 64 KiB PROT_NONE tail guard
        map_bytes = rw_pages + guard_bytes;
        map_base = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (map_base == MAP_FAILED) { std::perror("mmap"); std::exit(97); }
        if (mprotect(static_cast<uint8_t*>(map_base) + rw_pages, guard_bytes, PROT_NONE) != 0) {
            std::perror("mprotect tail");
            std::exit(97);
        }
        // Align end of data right against the PROT_NONE page (16B aligned)
        std::size_t aligned_bytes = (n_elems * sizeof(T) + 15u) & ~std::size_t(15u);
        if (aligned_bytes > rw_pages) aligned_bytes = rw_pages;
        ptr = reinterpret_cast<T*>(static_cast<uint8_t*>(map_base) + (rw_pages - aligned_bytes));
        std::memset(ptr, 0, n_elems * sizeof(T));
        if (prot_read_all) {
            if (mprotect(map_base, rw_pages, PROT_READ) != 0) {
                std::perror("mprotect ro");
                std::exit(97);
            }
        }
    }

    void protect_readonly() {
        const std::size_t pg = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
        const std::size_t guard_bytes = 16u * pg;
        if (mprotect(map_base, map_bytes - guard_bytes, PROT_READ) != 0) {
            std::perror("mprotect ro");
            std::exit(97);
        }
    }

    void protect_none() {
        if (mprotect(map_base, map_bytes, PROT_NONE) != 0) {
            std::perror("mprotect none");
            std::exit(97);
        }
    }
};
'''


def _adapt_device_code_for_tracked_fiber_sim(code: str) -> str:
    s = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", code)
    s = re.sub(r"\b(?:__global__|__device__|__forceinline__|__restrict__)\b", "", s)
    s = re.sub(r"^\s*#\s*pragma\s+unroll[^\n]*$", "", s, flags=re.M)
    # Strip MUSA device inline asm("+R") to host-portable no-op in CPU simulation
    s = re.sub(r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\([^)]*\)(?:\s*,\s*"\+R"\s*\([^)]*\))*\s*(?:::\s*"memory"\s*)?\)\s*;', "(void)0;", s)
    s = re.sub(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)\s*;', "(void)0;", s)
    # Bind head32_512 __shared__ declarations to our element-granular TrackedSmemF globals
    s = re.sub(r"\b__shared__\s+float\s+s_q\s*\[\s*kHeadDim\s*\]\s*;", "auto& s_q = g_sm_q;", s)
    s = re.sub(r"\b__shared__\s+float\s+s_k\s*\[\s*kHeadDim\s*\]\s*;", "auto& s_k = g_sm_k;", s)
    s = re.sub(r"\b__shared__\s+float\s+s_v\s*\[\s*kHeadDim\s*\]\s*;", "auto& s_v = g_sm_v;", s)
    s = re.sub(r"\b__shared__\s+float\s+s_out\s*\[\s*kHeadDim\s*\]\s*;", "auto& s_out = g_sm_out;", s)
    s = re.sub(r"\b__shared__\s+float\s+s_warp\s*\[\s*16\s*\]\s*;", "auto& s_warp = g_sm_warp;", s)
    # Adapt TrackedSmemF pointer arithmetic / float4 loads inside body & helpers
    s = re.sub(
        r"const\s+float4\s*\*\s*(?:const\s+)?so4\s*=\s*reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\(\s*(s_out|s_q|s_k|s_v)\s*\)\s*;",
        r"auto so4 = [&](int _idx) -> float4 { return tracked_load_f4(\1, _idx); };",
        s,
    )
    s = re.sub(r"\bso4\s*\[\s*([^\]]+)\s*\]", r"so4(\1)", s)
    s = re.sub(
        r"reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\(\s*(s_out|s_q|s_k|s_v)\s*\)\s*\[\s*([^\]]+)\s*\]",
        r"tracked_load_f4(\1, \2)",
        s,
    )
    # Adapt `s_k + expr`, `s_q + expr` passed into raw_fp16_dot8_decay / raw_fp16_update8_dotq
    s = re.sub(r"\b(s_k|s_q)\s*\+\s*([A-Za-z0-9_ +*]+?)(?=[,)])", r"TrackedPtrF{&\1, int(\2)}", s)
    # Adapt EXACT_SQRT `const float* squares = (tid < kHeadDim) ? s_q : s_k;`
    s = re.sub(
        r"const\s+float\s*\*\s*squares\s*=\s*\(\s*tid\s*<\s*kHeadDim\s*\)\s*\?\s*s_q\s*:\s*s_k\s*;",
        "const TrackedPtrF squares = (tid < kHeadDim) ? TrackedPtrF{&s_q, 0} : TrackedPtrF{&s_k, 0};",
        s,
    )
    return s


def _adapt_helper_for_tracked_ptr(code: str, fn_name: str) -> str:
    s = _adapt_device_code_for_tracked_fiber_sim(code)
    if fn_name == "musa_fold_sum128_lane":
        s = re.sub(r"const\s+float\s*\*\s*squares", "const TrackedPtrF& squares", s)
    elif fn_name == "raw_fp16_dot8_decay":
        s = re.sub(r"const\s+float\s*\*\s*k8", "const TrackedPtrF& k8", s)
        s = re.sub(r"const\s+float4\s*\*\s*k4\s*=\s*reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\(\s*k8\s*\)\s*;", "", s)
        s = re.sub(r"\bk4\s*\[\s*([01])\s*\]", r"tracked_load_f4_ptr(k8, \1)", s)
    elif fn_name == "raw_fp16_update8_dotq":
        s = re.sub(r"const\s+float\s*\*\s*k8", "const TrackedPtrF& k8", s)
        s = re.sub(r"const\s+float\s*\*\s*q8", "const TrackedPtrF& q8", s)
        s = re.sub(r"const\s+float4\s*\*\s*k4\s*=\s*reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\(\s*k8\s*\)\s*;", "", s)
        s = re.sub(r"const\s+float4\s*\*\s*q4\s*=\s*reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\(\s*q8\s*\)\s*;", "", s)
        s = re.sub(r"\bk4\s*\[\s*([01])\s*\]", r"tracked_load_f4_ptr(k8, \1)", s)
        s = re.sub(r"\bq4\s*\[\s*([01])\s*\]", r"tracked_load_f4_ptr(q8, \1)", s)
    return s


def extract_live_bundle(raw_src: str) -> str:
    dev = strip_comments(preprocess_view(raw_src, MUSA_DEV_MACROS))
    parts: List[str] = []
    for st in ("SeqBatch4", "SeqBatch8"):
        sd = extract_struct_def(dev, st)
        if sd is None:
            raise RuntimeError(f"Missing `struct {st}`")
        parts.append(sd)

    for fn in (
        "dev_sigmoid",
        "dev_output_gate",
        "musa_fold_sum128_lane",
        "leap_snap_hit",
        "leap_snap_off",
        "leap_snap_of",
        "seq4_first",
        "seq4_rows",
        "seq4_state",
        "seq4_snap",
        "seq8_first",
        "seq8_rows",
        "seq8_state",
        "seq8_snap",
        "raw_fp16_dot8_decay",
        "raw_fp16_update8_dotq",
    ):
        fd = extract_function_def(dev, fn, require_template=False)
        if fd is None:
            raise RuntimeError(f"R4_MISSING_SYMBOL: `{fn}` not found in gdn_leap.hip")
        parts.append(_adapt_helper_for_tracked_ptr(fd[0], fn))

    for tpl_fn in (BODY_NAME, MAIN_KERNEL, SEQS4_KERNEL, SEQS4_DPAR_KERNEL, SEQS8_KERNEL):
        fd = extract_function_def(dev, tpl_fn, require_template=True)
        if fd is None:
            raise RuntimeError(f"R4_MISSING_SYMBOL: template `{tpl_fn}` not found in gdn_leap.hip")
        parts.append(_adapt_device_code_for_tracked_fiber_sim(fd[0]))

    return "\n\n".join(parts)


FIBER_DRIVER_MAIN = r'''
// Independent FP32/FP16 Golden Reference matching the exact algebraic contract of head32_512
struct RefOut {
    std::vector<uint16_t> state_f16;
    std::vector<std::vector<uint16_t>> snaps_f16; // compact popcount-indexed snapshots
    std::vector<float> out_f32;
    std::vector<uint8_t> ph_u8;
    std::vector<float> ph_sc;
    std::vector<int32_t> ph_bi;
};

static RefOut run_golden_head(
    const float* qkv_p, const float* dec_p, const float* shr_p,
    const uint16_t* init_state_f16, const float* z_p, std::size_t z_row_stride,
    const float* o_norm, int h, int k_heads, int v_heads, int rows,
    float eps, bool output_sigmoid, unsigned snaps, bool has_snap,
    bool inline_l2, bool exact_sqrt, bool write_ph128, bool write_out,
    int ph_row_base, int ph_total_rows) {
    RefOut R;
    R.state_f16.assign(init_state_f16, init_state_f16 + 128 * 128);
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * 128u;
    const std::size_t d_inner = std::size_t(v_heads) * 128u;
    const int hk = h % k_heads;
    const int tot_ph = (ph_total_rows > 0) ? ph_total_rows : rows;
    if (write_out) R.out_f32.assign(std::size_t(rows) * 128u, 0.0f);
    if (write_ph128) {
        R.ph_u8.assign(std::size_t(rows) * 128u, 0u);
        R.ph_sc.assign(std::size_t(rows), 0.0f);
        R.ph_bi.assign(std::size_t(rows), 0);
    }

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (int t = 0; t < rows; ++t) {
        const float* qkv_t = qkv_p + std::size_t(t) * row_n;
        float sq[128], sk[128], sv[128];
        for (int i = 0; i < 128; ++i) {
            sq[i] = qkv_t[hk * 128 + i];
            sk[i] = qkv_t[(hk + k_heads) * 128 + i];
            sv[i] = qkv_t[(2 * k_heads + h) * 128 + i];
        }
        if (inline_l2) {
            auto l2_sum_exact = [&](const float* arr) {
                float p16[16];
                for (int lane = 0; lane < 16; ++lane) {
                    p16[lane] = ((arr[lane]*arr[lane] + arr[lane+16]*arr[lane+16]) +
                                 (arr[lane+32]*arr[lane+32] + arr[lane+48]*arr[lane+48])) +
                                ((arr[lane+64]*arr[lane+64] + arr[lane+80]*arr[lane+80]) +
                                 (arr[lane+96]*arr[lane+96] + arr[lane+112]*arr[lane+112]));
                }
                for (int off = 1; off <= 8; off <<= 1) {
                    float tmp[16];
                    for (int l = 0; l < 16; ++l) tmp[l] = p16[l] + p16[l ^ off];
                    std::memcpy(p16, tmp, sizeof(p16));
                }
                return p16[0];
            };
            auto l2_sum_fast = [&](const float* arr) {
                float wsum[4];
                for (int w = 0; w < 4; ++w) {
                    float v[32];
                    for (int l = 0; l < 32; ++l) v[l] = arr[w*32+l] * arr[w*32+l];
                    for (int off = 16; off > 0; off >>= 1) {
                        float tmp[32];
                        for (int l = 0; l < 32; ++l) tmp[l] = v[l] + v[l ^ off];
                        std::memcpy(v, tmp, sizeof(v));
                    }
                    wsum[w] = v[0];
                }
                return (wsum[0] + wsum[1]) + (wsum[2] + wsum[3]);
            };
            if (exact_sqrt) {
                float dq = std::sqrt(l2_sum_exact(sq) + eps);
                float dk = std::sqrt(l2_sum_exact(sk) + eps);
                for (int i = 0; i < 128; ++i) {
                    sq[i] = (sq[i] / dq) * kInvSqrt128;
                    sk[i] = sk[i] / dk;
                }
            } else {
                float rq = herd::musa_math::rsqrtf_fast(l2_sum_fast(sq) + eps);
                float rk = herd::musa_math::rsqrtf_fast(l2_sum_fast(sk) + eps);
                for (int i = 0; i < 128; ++i) {
                    sq[i] = sq[i] * rq * kInvSqrt128;
                    sk[i] = sk[i] * rk;
                }
            }
        }

        const float dc = dec_p[std::size_t(t) * std::size_t(v_heads) + h];
        const float sh = shr_p[std::size_t(t) * std::size_t(v_heads) + h];
        float sout[128];
        for (int row = 0; row < 128; ++row) {
            float pred_g[4];
            for (int g = 0; g < 4; ++g) {
                float p = 0.0f;
                for (int blk = 0; blk < 4; ++blk) {
                    int kb = blk * 4 + g;
                    float pp = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        float f = f16_to_f32(R.state_f16[row * 128 + kb * 8 + j]) * dc;
                        pp = (j == 0) ? (f * sk[kb * 8 + j]) : std::fma(f, sk[kb * 8 + j], pp);
                    }
                    p = (blk == 0) ? pp : (p + pp);
                }
                pred_g[g] = p;
            }
            float p01 = pred_g[0] + pred_g[1];
            float p23 = pred_g[2] + pred_g[3];
            float pred = p01 + p23;
            float delta = (sv[row] - pred) * sh;

            float o_g[4];
            for (int g = 0; g < 4; ++g) {
                float o = 0.0f;
                for (int blk = 0; blk < 4; ++blk) {
                    int kb = blk * 4 + g;
                    for (int j = 0; j < 8; ++j) {
                        float f = f16_to_f32(R.state_f16[row * 128 + kb * 8 + j]) * dc;
                        float nv = std::fma(delta, sk[kb * 8 + j], f);
                        o = std::fma(nv, sq[kb * 8 + j], o);
                        R.state_f16[row * 128 + kb * 8 + j] = f32_to_f16(nv);
                    }
                }
                o_g[g] = o;
            }
            sout[row] = (o_g[0] + o_g[1]) + (o_g[2] + o_g[3]);
        }

        // RMSNorm warp-tree exact order
        float rw[4];
        for (int w = 0; w < 4; ++w) {
            float v[32];
            for (int l = 0; l < 32; ++l) v[l] = sout[w*32+l] * sout[w*32+l];
            for (int off = 16; off > 0; off >>= 1) {
                float tmp[32];
                for (int l = 0; l < 32; ++l) tmp[l] = v[l] + v[l ^ off];
                std::memcpy(v, tmp, sizeof(v));
            }
            rw[w] = v[0];
        }
        float osum = (rw[0] + rw[1]) + (rw[2] + rw[3]);
        float inv_rms = herd::musa_math::rsqrtf_fast(osum / 128.0f + eps);
        float vals[128];
        for (int i = 0; i < 128; ++i) {
            float zv = z_p[std::size_t(t) * z_row_stride + std::size_t(h) * 128u + i];
            vals[i] = sout[i] * inv_rms * o_norm[i] * dev_output_gate(zv, output_sigmoid);
            if (write_out) R.out_f32[std::size_t(t) * 128u + i] = vals[i];
        }
        if (write_ph128) {
            float amax = 0.0f;
            for (int i = 0; i < 128; ++i) amax = std::fmax(amax, std::fabs(vals[i]));
            float inv = (amax > 0.0f) ? (127.0f * herd::musa_math::rcpf_fast(amax)) : 0.0f;
            uint32_t sum_u = 0;
            for (int i = 0; i < 128; ++i) {
                uint32_t b = 128u;
                if (amax > 0.0f) {
                    int q = __float2int_rn(vals[i] * inv);
                    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                    b = uint32_t(q + 128);
                }
                R.ph_u8[std::size_t(t) * 128u + i] = uint8_t(b);
                sum_u += b;
            }
            R.ph_sc[t] = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            R.ph_bi[t] = int32_t(131072u - (sum_u << 3));
        }
        if (has_snap && t < 32 && ((snaps >> t) & 1u)) {
            R.snaps_f16.push_back(R.state_f16);
        }
        (void)d_inner;
        (void)ph_row_base;
        (void)tot_ph;
    }
    return R;
}

static uint32_t g_rng = 0x12345678u;
static float randf(float scale = 1.0f) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    float u = float(g_rng & 0x00ffffffu) / float(0x01000000u);
    return (u * 2.0f - 1.0f) * scale;
}

static void check_cta_budgets(
    const char* tag, const CtaStats& st, int rows,
    bool inline_l2, bool exact_sqrt, bool write_ph128, bool has_q8) {
    int per_row_bar = (inline_l2 ? (exact_sqrt ? 3 : 2) : 1) + 2 + ((write_ph128 && has_q8) ? 1 : 0);
    int exp_bar = rows * per_row_bar;
    if (st.total_barriers != exp_bar) {
        std::fprintf(stderr, "R3_BARRIER_MISMATCH(%s): got=%d expected=%d (rows=%d inl=%d ex=%d ph=%d q8=%d)\n",
                     tag, st.total_barriers, exp_bar, rows, inline_l2, exact_sqrt, write_ph128, has_q8);
        std::exit(81);
    }
    for (int w = 0; w < 16; ++w) {
        int exp_shfl = 4; // 2 pred + 2 o
        if (w < 4) exp_shfl += 5; // RMSNorm
        if (inline_l2) {
            if (exact_sqrt) {
                if (w == 0 || w == 4) exp_shfl += 4;
            } else {
                if (w < 8) exp_shfl += 5; // Warps 8..15 MUST be 0!
            }
        }
        // WRITE_PH128 is strictly 0-shfl (eliminates 10x cluster mutex locks & mcc mp_21 divergent-shfl high-32-bit ptr clobber!)
        (void)write_ph128;
        (void)has_q8;
        exp_shfl *= rows;
        if (st.warp_shfl_calls[w] != exp_shfl) {
            std::fprintf(stderr, "R3_WARP_SHFL_MISMATCH(%s warp=%d): got=%d expected=%d\n",
                         tag, w, st.warp_shfl_calls[w], exp_shfl);
            std::exit(82);
        }
    }
}

template <bool INLINE_L2, bool EXACT_SQRT, int FIXED_ROWS, bool WRITE_PH128>
static void run_main_witness(
    const char* tag, int rows, int k_heads, int v_heads, int h,
    unsigned snaps, bool snap_null, bool out_null, bool q8_null,
    bool output_sigmoid, bool zero_v, float val_scale, SchedMode sched) {
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * 128u;
    const std::size_t d_inner = std::size_t(v_heads) * 128u;
    const std::size_t z_stride = d_inner + 64u;
    const std::size_t snap_stride = std::size_t(v_heads) * kRawFp16HeadFloats;
    const int n_snaps = snap_null ? 0 : __builtin_popcount(snaps & ((1u << rows) - 1u));

    GuardedBuf<float> qkv(std::size_t(rows) * row_n);
    GuardedBuf<float> dec(std::size_t(rows) * v_heads);
    GuardedBuf<float> shr(std::size_t(rows) * v_heads);
    GuardedBuf<float> zbuf(std::size_t(rows) * z_stride);
    GuardedBuf<float> onorm(128u);
    GuardedBuf<float> state(std::size_t(v_heads) * kRawFp16HeadFloats);
    GuardedBuf<float> snap(std::max<std::size_t>(1u, std::size_t(n_snaps)) * snap_stride);
    if (snap_null || n_snaps == 0) snap.protect_none();
    GuardedBuf<float> out(std::size_t(rows) * d_inner);
    if (out_null) out.protect_none();
    const std::size_t ph_bytes = std::size_t(rows) * (d_inner + std::size_t(v_heads) * (sizeof(float) + sizeof(int32_t)));
    GuardedBuf<uint8_t> ph_buf(ph_bytes);
    if (q8_null) ph_buf.protect_none();

    for (std::size_t i = 0; i < qkv.count; ++i) qkv.ptr[i] = zero_v ? 0.0f : randf(val_scale);
    for (std::size_t i = 0; i < dec.count; ++i) dec.ptr[i] = 0.75f + 0.1f * randf(1.0f);
    for (std::size_t i = 0; i < shr.count; ++i) shr.ptr[i] = 0.25f + 0.1f * randf(1.0f);
    for (std::size_t i = 0; i < zbuf.count; ++i) zbuf.ptr[i] = randf(1.5f);
    for (std::size_t i = 0; i < 128u; ++i) onorm.ptr[i] = 0.8f + 0.3f * randf(1.0f);
    auto* st_u16 = reinterpret_cast<uint16_t*>(state.ptr);
    for (std::size_t i = 0; i < std::size_t(v_heads) * 128u * 128u; ++i) {
        st_u16[i] = zero_v ? f32_to_f16(0.0f) : f32_to_f16(randf(0.5f));
    }

    std::vector<uint16_t> init_h(st_u16 + std::size_t(h) * 128u * 128u,
                                 st_u16 + std::size_t(h + 1) * 128u * 128u);
    const float eps = 1e-5f;
    RefOut gold = run_golden_head(
        qkv.ptr, dec.ptr, shr.ptr, init_h.data(), zbuf.ptr, z_stride, onorm.ptr,
        h, k_heads, v_heads, rows, eps, output_sigmoid, snaps, !snap_null,
        INLINE_L2, EXACT_SQRT, WRITE_PH128 && !q8_null, !out_null, 0, rows);

    SeqBatch dummy_seqs{};
    CtaStats stats = run_cta(512, unsigned(h), 0u, sched, [&]() {
        if constexpr (EXACT_SQRT) {
            float* st_h = state.ptr + std::size_t(h) * kRawFp16HeadFloats;
            leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2, false, true, FIXED_ROWS, WRITE_PH128>(
                qkv.ptr, dec.ptr, shr.ptr, st_h,
                out_null ? nullptr : out.ptr, zbuf.ptr, z_stride, onorm.ptr,
                q8_null ? nullptr : static_cast<void*>(ph_buf.ptr),
                h, k_heads, v_heads, rows, eps, output_sigmoid,
                snap_null ? nullptr : snap.ptr, snap_stride, snaps, 0, rows);
        } else {
            leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, INLINE_L2, false, FIXED_ROWS, WRITE_PH128>(
                qkv.ptr, dec.ptr, shr.ptr, state.ptr, dummy_seqs,
                out_null ? nullptr : out.ptr, zbuf.ptr, z_stride, onorm.ptr,
                q8_null ? nullptr : static_cast<void*>(ph_buf.ptr),
                k_heads, v_heads, rows, eps, output_sigmoid,
                snap_null ? nullptr : snap.ptr, snap_stride, snaps);
        }
    });

    check_cta_budgets(tag, stats, rows, INLINE_L2, EXACT_SQRT, WRITE_PH128, !q8_null);

    // 0-ULP state_fp16 check
    if (std::memcmp(st_u16 + std::size_t(h) * 128u * 128u, gold.state_f16.data(), 128u * 128u * 2u) != 0) {
        std::fprintf(stderr, "R4_STATE_MISMATCH(%s)\n", tag);
        std::exit(83);
    }
    // 0-ULP snapshots check
    if (!snap_null) {
        auto* sn_u16 = reinterpret_cast<uint16_t*>(snap.ptr);
        for (std::size_t si = 0; si < gold.snaps_f16.size(); ++si) {
            const uint16_t* got_s = sn_u16 + si * (snap_stride * 2u) + std::size_t(h) * 128u * 128u;
            if (std::memcmp(got_s, gold.snaps_f16[si].data(), 128u * 128u * 2u) != 0) {
                std::fprintf(stderr, "R4_SNAP_MISMATCH(%s slot=%zu)\n", tag, si);
                std::exit(84);
            }
        }
    }
    // 0-ULP FP32 out check
    if (!out_null) {
        for (int t = 0; t < rows; ++t) {
            const float* got_o = out.ptr + std::size_t(t) * d_inner + std::size_t(h) * 128u;
            if (std::memcmp(got_o, gold.out_f32.data() + std::size_t(t) * 128u, 128u * sizeof(float)) != 0) {
                std::fprintf(stderr, "R4_OUT_F32_MISMATCH(%s t=%d)\n", tag, t);
                std::exit(85);
            }
        }
    }
    // 0-ULP PerHead128 check
    if (WRITE_PH128 && !q8_null) {
        const std::size_t sc_off = std::size_t(rows) * d_inner;
        const std::size_t bi_off = std::size_t(rows) * (d_inner + std::size_t(v_heads) * sizeof(float));
        for (int t = 0; t < rows; ++t) {
            const uint8_t* got_u8 = ph_buf.ptr + std::size_t(t) * d_inner + std::size_t(h) * 128u;
            if (std::memcmp(got_u8, gold.ph_u8.data() + std::size_t(t) * 128u, 128u) != 0) {
                std::fprintf(stderr, "R4_PH128_U8_MISMATCH(%s t=%d)\n", tag, t);
                std::exit(86);
            }
            const std::size_t slot = std::size_t(t) * std::size_t(v_heads) + std::size_t(h);
            float gsc = reinterpret_cast<const float*>(ph_buf.ptr + sc_off)[slot];
            int32_t gbi = reinterpret_cast<const int32_t*>(ph_buf.ptr + bi_off)[slot];
            if (f2u(gsc) != f2u(gold.ph_sc[t]) || gbi != gold.ph_bi[t]) {
                std::fprintf(stderr, "R4_PH128_META_MISMATCH(%s t=%d sc=%g/%g bi=%d/%d)\n",
                             tag, t, gsc, gold.ph_sc[t], gbi, gold.ph_bi[t]);
                std::exit(87);
            }
        }
    }
}

static void run_seqs4_and_dparity_witnesses() {
    const int k_heads = 16, v_heads = 32, h = 11;
    const std::size_t row_n = (2 * std::size_t(k_heads) + std::size_t(v_heads)) * 128u;
    const std::size_t d_inner = std::size_t(v_heads) * 128u;
    const std::size_t z_stride = d_inner + 32u;
    const float eps = 1e-5f;

    // w12: seqs4 WRITE_PH128=true, n=4 asymmetric multi-step rows={2,4,1,3}, non-monotonic first={5,0,9,2}, total=10
    {
        const int tot = 10;
        const int firsts[4] = {5, 0, 9, 2};
        const int rws[4] = {2, 4, 1, 3};
        GuardedBuf<float> qkv(std::size_t(tot) * row_n), dec(std::size_t(tot) * v_heads),
            shr(std::size_t(tot) * v_heads), zbuf(std::size_t(tot) * z_stride), onorm(128u);
        GuardedBuf<float> st[4], sn[4];
        for (int s = 0; s < 4; ++s) {
            st[s].alloc(std::size_t(v_heads) * kRawFp16HeadFloats);
            sn[s].alloc(std::size_t(v_heads) * kRawFp16HeadFloats);
        }
        for (std::size_t i = 0; i < qkv.count; ++i) qkv.ptr[i] = randf(1.2f);
        for (std::size_t i = 0; i < dec.count; ++i) dec.ptr[i] = 0.7f + 0.1f * randf(1.0f);
        for (std::size_t i = 0; i < shr.count; ++i) shr.ptr[i] = 0.3f + 0.1f * randf(1.0f);
        for (std::size_t i = 0; i < zbuf.count; ++i) zbuf.ptr[i] = randf(1.0f);
        for (std::size_t i = 0; i < 128u; ++i) onorm.ptr[i] = 1.0f + 0.2f * randf(1.0f);
        std::vector<uint16_t> init_h[4];
        for (int s = 0; s < 4; ++s) {
            auto* p = reinterpret_cast<uint16_t*>(st[s].ptr);
            for (std::size_t i = 0; i < std::size_t(v_heads) * 128u * 128u; ++i) p[i] = f32_to_f16(randf(0.4f));
            init_h[s].assign(p + std::size_t(h) * 128u * 128u, p + std::size_t(h + 1) * 128u * 128u);
        }
        const std::size_t ph_bytes = std::size_t(tot) * (d_inner + std::size_t(v_heads) * (sizeof(float) + sizeof(int32_t)));
        GuardedBuf<uint8_t> ph_buf(ph_bytes);
        SeqBatch4 b4{4, firsts[0], firsts[1], firsts[2], firsts[3], rws[0], rws[1], rws[2], rws[3],
                     st[0].ptr, st[1].ptr, st[2].ptr, st[3].ptr,
                     sn[0].ptr, sn[1].ptr, nullptr, sn[3].ptr};
        for (int s = 0; s < 4; ++s) {
            CtaStats cst = run_cta(512, unsigned(h), unsigned(s), SchedMode::WARP0_LAG_REVERSE, [&]() {
                leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, true>(
                    qkv.ptr, dec.ptr, shr.ptr, b4, nullptr, zbuf.ptr, z_stride, onorm.ptr,
                    ph_buf.ptr, k_heads, v_heads, eps, false, tot);
            });
            check_cta_budgets("w12_seqs4_ph128", cst, rws[s], true, true, true, true);
            RefOut gold = run_golden_head(
                qkv.ptr + std::size_t(firsts[s]) * row_n,
                dec.ptr + std::size_t(firsts[s]) * v_heads,
                shr.ptr + std::size_t(firsts[s]) * v_heads,
                init_h[s].data(),
                zbuf.ptr + std::size_t(firsts[s]) * z_stride, z_stride, onorm.ptr,
                h, k_heads, v_heads, rws[s], eps, false, (s != 2) ? 1u : 0u, (s != 2),
                true, true, true, false, firsts[s], tot);
            auto* got_st = reinterpret_cast<uint16_t*>(st[s].ptr) + std::size_t(h) * 128u * 128u;
            if (std::memcmp(got_st, gold.state_f16.data(), 128u * 128u * 2u) != 0) {
                std::fprintf(stderr, "R4_W12_STATE_MISMATCH(s=%d)\n", s); std::exit(83);
            }
            if (s != 2) {
                auto* got_sn = reinterpret_cast<uint16_t*>(sn[s].ptr) + std::size_t(h) * 128u * 128u;
                if (std::memcmp(got_sn, gold.snaps_f16[0].data(), 128u * 128u * 2u) != 0) {
                    std::fprintf(stderr, "R4_W12_SNAP_MISMATCH(s=%d)\n", s); std::exit(84);
                }
            }
            const std::size_t sc_off = std::size_t(tot) * d_inner;
            const std::size_t bi_off = std::size_t(tot) * (d_inner + std::size_t(v_heads) * sizeof(float));
            for (int t = 0; t < rws[s]; ++t) {
                int gr = firsts[s] + t;
                if (std::memcmp(ph_buf.ptr + std::size_t(gr) * d_inner + std::size_t(h) * 128u,
                                gold.ph_u8.data() + std::size_t(t) * 128u, 128u) != 0) {
                    std::fprintf(stderr, "R4_W12_PH_U8_MISMATCH(s=%d t=%d)\n", s, t); std::exit(86);
                }
                const std::size_t slot = std::size_t(gr) * std::size_t(v_heads) + std::size_t(h);
                if (f2u(reinterpret_cast<const float*>(ph_buf.ptr + sc_off)[slot]) != f2u(gold.ph_sc[t]) ||
                    reinterpret_cast<const int32_t*>(ph_buf.ptr + bi_off)[slot] != gold.ph_bi[t]) {
                    std::fprintf(stderr, "R4_W12_PH_META_MISMATCH(s=%d t=%d)\n", s, t); std::exit(87);
                }
            }
        }
    }

    // w13: seqs4 FP32 out (WRITE_PH128=false)
    {
        const int tot = 5;
        const int firsts[4] = {0, 2, 3, 0};
        const int rws[4] = {2, 1, 2, 0};
        GuardedBuf<float> qkv(std::size_t(tot) * row_n), dec(std::size_t(tot) * v_heads),
            shr(std::size_t(tot) * v_heads), zbuf(std::size_t(tot) * z_stride), onorm(128u),
            out(std::size_t(tot) * d_inner);
        GuardedBuf<float> st[3], sn[3];
        for (int s = 0; s < 3; ++s) {
            st[s].alloc(std::size_t(v_heads) * kRawFp16HeadFloats);
            sn[s].alloc(std::size_t(v_heads) * kRawFp16HeadFloats);
        }
        for (std::size_t i = 0; i < qkv.count; ++i) qkv.ptr[i] = randf(1.0f);
        for (std::size_t i = 0; i < dec.count; ++i) dec.ptr[i] = 0.8f;
        for (std::size_t i = 0; i < shr.count; ++i) shr.ptr[i] = 0.2f;
        for (std::size_t i = 0; i < zbuf.count; ++i) zbuf.ptr[i] = randf(1.0f);
        for (std::size_t i = 0; i < 128u; ++i) onorm.ptr[i] = 1.0f;
        std::vector<uint16_t> init_h[3];
        for (int s = 0; s < 3; ++s) {
            auto* p = reinterpret_cast<uint16_t*>(st[s].ptr);
            for (std::size_t i = 0; i < std::size_t(v_heads) * 128u * 128u; ++i) p[i] = f32_to_f16(randf(0.3f));
            init_h[s].assign(p + std::size_t(h) * 128u * 128u, p + std::size_t(h + 1) * 128u * 128u);
        }
        SeqBatch4 b4{3, firsts[0], firsts[1], firsts[2], 0, rws[0], rws[1], rws[2], 0,
                     st[0].ptr, st[1].ptr, st[2].ptr, nullptr,
                     sn[0].ptr, nullptr, sn[2].ptr, nullptr};
        for (int s = 0; s < 3; ++s) {
            CtaStats cst = run_cta(512, unsigned(h), unsigned(s), SchedMode::INTERLEAVED_REVERSE, [&]() {
                leap_q4_gdn_fp16_head32_512_seqs4_musa_kernel<false, true, false>(
                    qkv.ptr, dec.ptr, shr.ptr, b4, out.ptr, zbuf.ptr, z_stride, onorm.ptr,
                    nullptr, k_heads, v_heads, eps, true, tot);
            });
            check_cta_budgets("w13_seqs4_fp32", cst, rws[s], true, true, false, false);
            RefOut gold = run_golden_head(
                qkv.ptr + std::size_t(firsts[s]) * row_n,
                dec.ptr + std::size_t(firsts[s]) * v_heads,
                shr.ptr + std::size_t(firsts[s]) * v_heads,
                init_h[s].data(),
                zbuf.ptr + std::size_t(firsts[s]) * z_stride, z_stride, onorm.ptr,
                h, k_heads, v_heads, rws[s], eps, true, (s != 1) ? 1u : 0u, (s != 1),
                true, true, false, true, firsts[s], tot);
            for (int t = 0; t < rws[s]; ++t) {
                if (std::memcmp(out.ptr + std::size_t(firsts[s] + t) * d_inner + std::size_t(h) * 128u,
                                gold.out_f32.data() + std::size_t(t) * 128u, 128u * sizeof(float)) != 0) {
                    std::fprintf(stderr, "R4_W13_OUT_MISMATCH(s=%d t=%d)\n", s, t); std::exit(85);
                }
            }
        }
    }

    // w14 & w15: seqs4_dparity with wlen==1 && parity==1 PROT_READ trap + bank1==nullptr fallback
    {
        const int tot = 6;
        const int firsts[4] = {0, 2, 3, 5};
        const int rws[4] = {2, 1, 2, 1};
        const uint8_t par[4] = {1u, 1u, 0u, 1u}; // seq 1: wlen==1 && par==1 (bank0 PROT_READ!); seq 3: bank1==nullptr!
        GuardedBuf<float> qkv(std::size_t(tot) * row_n), dec(std::size_t(tot) * v_heads),
            shr(std::size_t(tot) * v_heads), zbuf(std::size_t(tot) * z_stride), onorm(128u);
        GuardedBuf<float> b0[4], b1[4];
        for (int s = 0; s < 4; ++s) {
            b0[s].alloc(std::size_t(v_heads) * kRawFp16HeadFloats);
            b1[s].alloc(std::size_t(v_heads) * kRawFp16HeadFloats);
            auto* p0 = reinterpret_cast<uint16_t*>(b0[s].ptr);
            auto* p1 = reinterpret_cast<uint16_t*>(b1[s].ptr);
            for (std::size_t i = 0; i < std::size_t(v_heads) * 128u * 128u; ++i) {
                p0[i] = f32_to_f16(randf(0.4f));
                p1[i] = f32_to_f16(randf(0.4f));
            }
        }
        // Hardware write-protect bank0 of seq 1 (wlen==1 && parity==1 -> alt is bank0 -> MUST NOT BE WRITTEN!)
        b0[1].protect_readonly();
        for (std::size_t i = 0; i < qkv.count; ++i) qkv.ptr[i] = randf(1.0f);
        for (std::size_t i = 0; i < dec.count; ++i) dec.ptr[i] = 0.72f;
        for (std::size_t i = 0; i < shr.count; ++i) shr.ptr[i] = 0.28f;
        for (std::size_t i = 0; i < zbuf.count; ++i) zbuf.ptr[i] = randf(1.0f);
        for (std::size_t i = 0; i < 128u; ++i) onorm.ptr[i] = 0.9f;
        const std::size_t ph_bytes = std::size_t(tot) * (d_inner + std::size_t(v_heads) * (sizeof(float) + sizeof(int32_t)));
        GuardedBuf<uint8_t> ph_buf(ph_bytes);
        SeqBatch4 sb{4, firsts[0], firsts[1], firsts[2], firsts[3], rws[0], rws[1], rws[2], rws[3],
                     b0[0].ptr, b0[1].ptr, b0[2].ptr, b0[3].ptr,
                     b1[0].ptr, b1[1].ptr, b1[2].ptr, nullptr};
        for (int s = 0; s < 4; ++s) {
            bool use_b1 = (par[s] != 0u) && (s != 3);
            float* cur_src = use_b1 ? b1[s].ptr : b0[s].ptr;
            float* alt_dst = use_b1 ? b0[s].ptr : ((s == 3) ? nullptr : b1[s].ptr);
            auto* cur_u16 = reinterpret_cast<uint16_t*>(cur_src) + std::size_t(h) * 128u * 128u;
            std::vector<uint16_t> init_h(cur_u16, cur_u16 + 128u * 128u);
            CtaStats cst = run_cta(512, unsigned(h), unsigned(s), SchedMode::WARP0_LAG_REVERSE, [&]() {
                leap_q4_gdn_fp16_head32_512_seqs4_dparity_musa_kernel<false, true, true>(
                    qkv.ptr, dec.ptr, shr.ptr, sb, par, nullptr, zbuf.ptr, z_stride, onorm.ptr,
                    ph_buf.ptr, k_heads, v_heads, eps, false, tot);
            });
            check_cta_budgets("w14_dparity", cst, rws[s], true, true, true, true);
            bool expect_snap = (rws[s] == 2 && alt_dst != nullptr);
            RefOut gold = run_golden_head(
                qkv.ptr + std::size_t(firsts[s]) * row_n,
                dec.ptr + std::size_t(firsts[s]) * v_heads,
                shr.ptr + std::size_t(firsts[s]) * v_heads,
                init_h.data(),
                zbuf.ptr + std::size_t(firsts[s]) * z_stride, z_stride, onorm.ptr,
                h, k_heads, v_heads, rws[s], eps, false, expect_snap ? 1u : 0u, expect_snap,
                true, true, true, false, firsts[s], tot);
            if (std::memcmp(cur_u16, gold.state_f16.data(), 128u * 128u * 2u) != 0) {
                std::fprintf(stderr, "R4_W14_CUR_MISMATCH(s=%d)\n", s); std::exit(83);
            }
            if (expect_snap) {
                auto* alt_u16 = reinterpret_cast<uint16_t*>(alt_dst) + std::size_t(h) * 128u * 128u;
                if (std::memcmp(alt_u16, gold.snaps_f16[0].data(), 128u * 128u * 2u) != 0) {
                    std::fprintf(stderr, "R4_W14_ALT_MISMATCH(s=%d)\n", s); std::exit(84);
                }
            }
        }
    }

    // w16: seqs8 caller check
    {
        const int tot = 8;
        GuardedBuf<float> qkv(std::size_t(tot) * row_n), dec(std::size_t(tot) * v_heads),
            shr(std::size_t(tot) * v_heads), zbuf(std::size_t(tot) * z_stride), onorm(128u),
            out(std::size_t(tot) * d_inner);
        GuardedBuf<float> st[5], sn[5];
        for (int s = 0; s < 5; ++s) {
            st[s].alloc(std::size_t(v_heads) * kRawFp16HeadFloats);
            sn[s].alloc(std::size_t(v_heads) * kRawFp16HeadFloats);
            auto* p = reinterpret_cast<uint16_t*>(st[s].ptr);
            for (std::size_t i = 0; i < std::size_t(v_heads) * 128u * 128u; ++i) p[i] = f32_to_f16(randf(0.4f));
        }
        for (std::size_t i = 0; i < qkv.count; ++i) qkv.ptr[i] = randf(0.9f);
        for (std::size_t i = 0; i < dec.count; ++i) dec.ptr[i] = 0.78f;
        for (std::size_t i = 0; i < shr.count; ++i) shr.ptr[i] = 0.22f;
        for (std::size_t i = 0; i < zbuf.count; ++i) zbuf.ptr[i] = randf(1.0f);
        for (std::size_t i = 0; i < 128u; ++i) onorm.ptr[i] = 1.0f;
        SeqBatch8 b8{};
        b8.n = 5;
        b8.first0 = 0; b8.rows0 = 2; b8.state0 = st[0].ptr; b8.snap0 = sn[0].ptr;
        b8.first1 = 2; b8.rows1 = 1; b8.state1 = st[1].ptr; b8.snap1 = nullptr;
        b8.first2 = 3; b8.rows2 = 2; b8.state2 = st[2].ptr; b8.snap2 = sn[2].ptr;
        b8.first3 = 5; b8.rows3 = 1; b8.state3 = st[3].ptr; b8.snap3 = nullptr;
        b8.first4 = 6; b8.rows4 = 2; b8.state4 = st[4].ptr; b8.snap4 = sn[4].ptr;
        const int f8[5] = {0, 2, 3, 5, 6}, r8[5] = {2, 1, 2, 1, 2};
        for (int s = 0; s < 5; ++s) {
            auto* p = reinterpret_cast<uint16_t*>(st[s].ptr) + std::size_t(h) * 128u * 128u;
            std::vector<uint16_t> init_h(p, p + 128u * 128u);
            CtaStats cst = run_cta(512, unsigned(h), unsigned(s), SchedMode::WARP0_LAG_REVERSE, [&]() {
                leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false>(
                    qkv.ptr, dec.ptr, shr.ptr, b8, out.ptr, zbuf.ptr, z_stride, onorm.ptr,
                    nullptr, k_heads, v_heads, eps, false);
            });
            check_cta_budgets("w16_seqs8", cst, r8[s], false, false, false, false);
            RefOut gold = run_golden_head(
                qkv.ptr + std::size_t(f8[s]) * row_n,
                dec.ptr + std::size_t(f8[s]) * v_heads,
                shr.ptr + std::size_t(f8[s]) * v_heads,
                init_h.data(),
                zbuf.ptr + std::size_t(f8[s]) * z_stride, z_stride, onorm.ptr,
                h, k_heads, v_heads, r8[s], eps, false, (r8[s] == 2) ? 1u : 0u, (r8[s] == 2),
                false, false, false, true, f8[s], tot);
            if (std::memcmp(p, gold.state_f16.data(), 128u * 128u * 2u) != 0) {
                std::fprintf(stderr, "R4_W16_STATE_MISMATCH(s=%d)\n", s); std::exit(83);
            }
            if (r8[s] == 2) {
                auto* sp = reinterpret_cast<uint16_t*>(sn[s].ptr) + std::size_t(h) * 128u * 128u;
                if (std::memcmp(sp, gold.snaps_f16[0].data(), 128u * 128u * 2u) != 0) {
                    std::fprintf(stderr, "R4_W16_SNAP_MISMATCH(s=%d)\n", s); std::exit(84);
                }
            }
        }
    }
}

int main() {
    // 18 Algorithm G witnesses spanning rows in {1,2,3,4,8}, multi-step wlen=4/8, sparse snaps,
    // power-of-2 & non-power-of-2 k_heads, null ptrs, amax==0, extreme saturation, seqs4/dparity/seqs8.
    run_main_witness<true,  false, 1, true >("w01_r1_inl_ph128_pow2",        1, 16, 32,  0, 0x0u,  true,  true,  false, false, false, 1.0f,  SchedMode::WARP0_LAG_REVERSE);
    run_main_witness<true,  false, 2, true >("w02_r2_inl_ph128_snap1",       2, 16, 32,  7, 0x1u,  false, false, false, false, false, 1.2f,  SchedMode::WARP0_LAG_REVERSE);
    run_main_witness<true,  false, 4, true >("w03_r4_wlen4_inl_ph128_s012",  4, 16, 32,  3, 0x7u,  false, true,  false, false, false, 1.1f,  SchedMode::WARP0_LAG_REVERSE);
    run_main_witness<true,  false, 0, true >("w04_r4_wlen4_sparse_snaps",    4, 16, 32, 15, 0x5u,  false, false, false, true,  false, 1.0f,  SchedMode::INTERLEAVED_REVERSE);
    run_main_witness<true,  false, 0, true >("w05_r8_wlen8_sparse_snaps",    8, 16, 32, 21, 0x2Bu, false, true,  false, false, false, 0.9f,  SchedMode::WARP0_LAG_REVERSE);
    run_main_witness<true,  false, 0, true >("w06_r4_nonpow2_kheads12",      4, 12, 24, 19, 0x3u,  false, false, false, false, false, 1.0f,  SchedMode::WARP0_LAG_REVERSE);
    run_main_witness<false, false, 0, true >("w07_r3_no_inl_null_snap",      3, 16, 32,  5, 0x7u,  true,  true,  false, false, false, 1.0f,  SchedMode::WARP0_LAG_REVERSE);
    run_main_witness<true,  false, 2, true >("w08_r2_inl_ph128_null_q8",     2, 16, 32,  9, 0x1u,  false, false, true,  false, false, 1.0f,  SchedMode::WARP0_LAG_REVERSE);
    run_main_witness<true,  false, 2, true >("w09_r2_inl_ph128_zero_amax",   2, 16, 32,  2, 0x1u,  false, true,  false, false, true,  1.0f,  SchedMode::WARP0_LAG_REVERSE);
    run_main_witness<true,  false, 2, false>("w10_r2_inl_fp32_only",         2, 16, 32, 13, 0x1u,  false, false, true,  true,  false, 1.0f,  SchedMode::FORWARD);
    run_main_witness<true,  true,  0, true >("w11_r4_exact_sqrt_ph128",      4, 16, 32,  6, 0x3u,  false, true,  false, false, false, 1.0f,  SchedMode::WARP0_LAG_REVERSE);
    run_seqs4_and_dparity_witnesses(); // w12..w16
    run_main_witness<true,  false, 2, true >("w17_r2_extreme_saturation",    2, 16, 32, 17, 0x1u,  false, true,  false, false, false, 200.0f, SchedMode::WARP0_LAG_REVERSE);
    run_main_witness<true,  false, 0, true >("w18_r4_max_head31_tailguard",  4, 16, 32, 31, 0xFu,  false, false, false, false, false, 1.0f,  SchedMode::WARP0_LAG_REVERSE);
    std::printf("X12A_FIBER_ALL_OK count=18\n");
    return 0;
}
'''


def compile_and_run_cpp(cpp_src: str, tag: str) -> subprocess.CompletedProcess[str]:
    h = hashlib.sha256(cpp_src.encode("utf-8")).hexdigest()[:16]
    src_path = CACHE_DIR / f"{tag}_{h}.cpp"
    exe_path = CACHE_DIR / f"{tag}_{h}.bin"
    if not exe_path.exists():
        src_path.write_text(cpp_src, encoding="utf-8")
        c = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wno-unused-function", "-Wno-unused-variable",
             str(src_path), "-lm", "-o", str(exe_path)],
            text=True,
            capture_output=True,
        )
        if c.returncode != 0:
            raise AssertionError(f"g++ compile failed for {tag}:\n{c.stderr}\n{c.stdout}")
    return subprocess.run([str(exe_path)], text=True, capture_output=True, timeout=60)


def run_r4_fiber_harness(raw_src: str, tag: str = "x12a_live") -> subprocess.CompletedProcess[str]:
    bundle = extract_live_bundle(raw_src)
    cpp = FIBER_HARNESS_PRELUDE + "\n" + bundle + "\n" + FIBER_DRIVER_MAIN
    return compile_and_run_cpp(cpp, tag)


def check_prelude_self_compiles() -> None:
    """Guarantees our TrackedSmem + 512-fiber prelude itself has 0 syntax/type errors even in RED."""
    smoke = FIBER_HARNESS_PRELUDE + "\nint main() { GuardedBuf<float> b(16); b.ptr[0]=1.0f; return 0; }\n"
    res = compile_and_run_cpp(smoke, "x12a_prelude_smoke")
    if res.returncode != 0:
        raise AssertionError(f"Prelude smoke failed rc={res.returncode}: {res.stderr}")


# =============================================================================
# 4. R5: 15 Surgical Single-Fault Adversarial Mutants
# =============================================================================

@dataclass(frozen=True)
class MutantSpec:
    mid: str
    desc: str
    mutate: Callable[[str], str]
    needs_runtime: bool


def _sub_once(src: str, pat: str, repl: str, name: str) -> str:
    out, n = re.subn(pat, repl, src, count=1, flags=re.S)
    if n != 1:
        raise AssertionError(f"Mutant {name} anchor failed to match (n={n})")
    return out


def _replace_in_func(src: str, fn_name: str, req_tpl: bool, pat: str, repl: str, name: str) -> str:
    fd = extract_function_def(src, fn_name, require_template=req_tpl)
    if fd is None:
        raise AssertionError(f"Mutant {name} missing target func {fn_name}")
    orig = fd[0]
    mut, n = re.subn(pat, repl, orig, count=1, flags=re.S)
    if n != 1:
        raise AssertionError(f"Mutant {name} pattern did not match in {fn_name}")
    return src.replace(orig, mut, 1)


MUTANTS: Tuple[MutantSpec, ...] = (
    MutantSpec(
        "M01_RESTORE_LEAP_SNAP_OF_IN_BODY",
        "Restore generic-ptr `leap_snap_of(...)` call inside head32_512_musa_body",
        lambda s: _replace_in_func(
            s, BODY_NAME, True,
            r"if\s*\([^;\n]*leap_snap_hit\s*\([^)]*\)\s*\)",
            "if (float* dst_snap = leap_snap_of(snap_state_base, snap_stride, snaps, t))",
            "M01",
        ),
        needs_runtime=False,
    ),
    MutantSpec(
        "M02_RESTORE_CALLER_SNAP_NULL_MERGE",
        "Restore `snap_state ? (snap_state + ...) : nullptr` ternary merge in main kernel",
        lambda s: _replace_in_func(
            s, MAIN_KERNEL, True,
            r"state_h\s*=\s*state_fp16\s*\+\s*std::size_t\(h\)\s*\*\s*kRawFp16HeadFloats;",
            "state_h = state_fp16 + std::size_t(h) * kRawFp16HeadFloats;\n"
            "        float* snap_state_h = snap_state ? (snap_state + std::size_t(h) * kRawFp16HeadFloats) : nullptr; (void)snap_state_h;",
            "M02",
        ),
        needs_runtime=False,
    ),
    MutantSpec(
        "M03_RESTORE_SEQS4_OUTP_RUNTIME_NULL",
        "Restore runtime `(WRITE_PH128 || !out) ? nullptr : ...` in seqs4 kernel",
        lambda s: _replace_in_func(
            s, SEQS4_KERNEL, True,
            r"out_p\s*=\s*WRITE_PH128\s*\?\s*nullptr\s*:",
            "out_p = (WRITE_PH128 || !out) ? nullptr :",
            "M03",
        ),
        needs_runtime=False,
    ),
    MutantSpec(
        "M04_DROP_DOT8_DC_PLUS_R",
        "Remove single-operand `\"+R\"` anti-CSE barrier in raw_fp16_dot8_decay",
        lambda s: _replace_in_func(
            s, "raw_fp16_dot8_decay", False,
            r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\([^)]*\)\s*\)\s*;',
            "",
            "M04",
        ),
        needs_runtime=False,
    ),
    MutantSpec(
        "M05_DROP_UPD8_OUTW_PLUS_R",
        "Remove `\"+R\"(out_w.w)` anti-MachineSink barrier in raw_fp16_update8_dotq",
        lambda s: _replace_in_func(
            s, "raw_fp16_update8_dotq", False,
            r'asm\s+volatile\s*\(\s*""\s*:\s*"\+R"\s*\(\s*out_w\.w\s*\)\s*\)\s*;',
            "",
            "M05",
        ),
        needs_runtime=False,
    ),
    MutantSpec(
        "M06_LEAK_PLUS_R_TO_MUSA_HOST",
        "Remove `#if defined(__MUSA_ARCH__)` around `\"+R\"(dc_loc)` so it leaks to host pass",
        lambda s: _replace_in_func(
            s, "raw_fp16_dot8_decay", False,
            r"#if\s+defined\s*\(\s*__MUSA_ARCH__\s*\)\s*\n(\s*asm\s+volatile\s*\([^\n]*\"\+R\"[^\n]*\)\s*;)\s*\n#endif",
            r"\1",
            "M06",
        ),
        needs_runtime=False,
    ),
    MutantSpec(
        "M07_RESTORE_SWARP_PTR_PARK",
        "Reintroduce `s_warp + 12` volatile pointer parking inside body",
        lambda s: _replace_in_func(
            s, BODY_NAME, True,
            r"__shared__\s+float\s+s_warp\s*\[\s*16\s*\]\s*;",
            "__shared__ float s_warp[16]; const volatile uint32_t* _bad = reinterpret_cast<const volatile uint32_t*>(s_warp + 12); (void)_bad;",
            "M07",
        ),
        needs_runtime=False,
    ),
    MutantSpec(
        "M08_DROP_INLINE_L2_DEAD_WARP_GUARD",
        "Remove `if (tid < 2 * kHeadDim)` guard around INLINE_L2_QK shfl -> dead Warps 8..15 contend",
        lambda s: _replace_in_func(
            s, BODY_NAME, True,
            r"if\s*\(\s*tid\s*<\s*2\s*\*\s*kHeadDim\s*\)\s*\{\s*(float\s+sq\s*=\s*qk_val\s*\*\s*qk_val;.*?s_warp\s*\[\s*tid\s*>>\s*5\s*\]\s*=\s*sq;\s*)\}",
            r"if (true) { \1 }",
            "M08",
        ),
        needs_runtime=True,
    ),
    MutantSpec(
        "M09_PH128_USES_SQ_WITHOUT_BARRIER_B",
        "Misuse `s_q` instead of `s_out` in WRITE_PH128 without Barrier B -> real 512-fiber WAR race!",
        lambda s: _replace_in_func(
            s, BODY_NAME, True,
            r"s_out\s*\[\s*tid\s*\]\s*=\s*val\s*;(.*?)reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\(\s*s_out\s*\)",
            r"s_q[tid] = val;\1reinterpret_cast<const float4*>(s_q)",
            "M09",
        ),
        needs_runtime=True,
    ),
    MutantSpec(
        "M10_PH128_DROP_ONLY_BARRIER",
        "Delete the single `__syncthreads()` inside WRITE_PH128 -> real 512-fiber RAW race!",
        lambda s: _replace_in_func(
            s, BODY_NAME, True,
            r"(s_out\s*\[\s*tid\s*\]\s*=\s*val\s*;[^}]*\}\s*)__syncthreads\s*\(\s*\)\s*;",
            r"\1/* dropped barrier */",
            "M10",
        ),
        needs_runtime=True,
    ),
    MutantSpec(
        "M11_PH128_KEEP_INTERROW_BARRIER_B",
        "Re-add redundant inter-row `if (t + 1 < loop_rows) __syncthreads();` in WRITE_PH128",
        lambda s: _replace_in_func(
            s, BODY_NAME, True,
            r"(131072u\s*-\s*\([^;\n]+\);\s*\}\s*\})",
            r"\1 if (t + 1 < loop_rows) __syncthreads();",
            "M11",
        ),
        needs_runtime=True,
    ),
    MutantSpec(
        "M12_BREAK_SNAP_OFF_POPC",
        "Replace `__popc(...)` in `leap_snap_off` with `unsigned(row)` -> breaks sparse bitmasks w04/w05",
        lambda s: _replace_in_func(
            s, "leap_snap_off", False,
            r"__popc\s*\([^)]*\)",
            "unsigned(row)",
            "M12",
        ),
        needs_runtime=True,
    ),
    MutantSpec(
        "M13_BREAK_NONPOW2_HK",
        "Always mask `h & (k_heads - 1)` ignoring non-power-of-2 k_heads -> breaks w06 (k_heads=12)",
        lambda s: _replace_in_func(
            s, BODY_NAME, True,
            r"\(\s*\(\s*k_heads\s*&\s*\(\s*k_heads\s*-\s*1\s*\)\s*\)\s*==\s*0\s*\)\s*\?\s*\(\s*h\s*&\s*\(\s*k_heads\s*-\s*1\s*\)\s*\)\s*:\s*\(\s*h\s*%\s*k_heads\s*\)",
            "(h & (k_heads - 1))",
            "M13",
        ),
        needs_runtime=True,
    ),
    MutantSpec(
        "M14_DROP_AMAX_ZERO_GUARD",
        "Drop `amax > 0.0f` guards in WRITE_PH128 inv + quant path -> 0/0 NaN on w09_zero_amax",
        lambda s: _replace_in_func(
            _replace_in_func(
                s, BODY_NAME, True,
                r"\(\s*amax\s*>\s*0\.0f\s*\)\s*\?\s*\(\s*127\.0f\s*\*\s*herd::musa_math::rcpf_fast\s*\(\s*amax\s*\)\s*\)\s*:\s*0\.0f",
                "(127.0f * herd::musa_math::rcpf_fast(amax))",
                "M14a",
            ),
            BODY_NAME, True,
            r"\bif\s*\(\s*amax\s*>\s*0\.0f\s*\)\s*\{",
            "if (true) {",
            "M14b",
        ),
        needs_runtime=True,
    ),
    MutantSpec(
        "M15_WRONG_HBIAS_CONST",
        "Corrupt PerHead128 bias constant `131072u -> 65536u` -> killed by h_bias 0-ULP check",
        lambda s: _replace_in_func(
            s, BODY_NAME, True,
            r"131072u",
            "65536u",
            "M15",
        ),
        needs_runtime=True,
    ),
)


# =============================================================================
# 5. Unittest Suite (N = 5 Ordered Requirements)
# =============================================================================

class TestWaveX12AGdnHead32AddrspaceVgpr(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = GDN_HIP.read_text(encoding="utf-8")
        # Always verify our TrackedSmem + 512-fiber runtime prelude compiles cleanly even in RED!
        check_prelude_self_compiles()

    def test_r1_snap_addrspace1_and_power2_hk(self) -> None:
        errs = audit_r1_snap_addrspace1_and_power2_hk(self.raw_src)
        self.assertEqual([], errs, "R1 violations:\n" + "\n".join(str(e) for e in errs))

    def test_r2_vgpr_clamp_and_no_swarp_ptr_park_triview(self) -> None:
        errs = audit_r2_vgpr_clamp_and_no_swarp_park_triview(self.raw_src)
        self.assertEqual([], errs, "R2 violations:\n" + "\n".join(str(e) for e in errs))

    def test_r3_inline_l2_no_dead_warp_and_ph128_sout_1barrier(self) -> None:
        errs = audit_r3_inline_l2_and_ph128_sout_1barrier(self.raw_src)
        self.assertEqual([], errs, "R3 violations:\n" + "\n".join(str(e) for e in errs))

    def test_r4_512fiber_multirow_0ulp_and_zero_war_raw_race(self) -> None:
        try:
            res = run_r4_fiber_harness(self.raw_src, "x12a_r4_live")
        except RuntimeError as exc:
            self.fail(str(exc))
        self.assertEqual(
            0, res.returncode,
            f"R4 512-fiber harness failed rc={res.returncode}\nSTDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}",
        )
        self.assertIn("X12A_FIBER_ALL_OK count=18", res.stdout)

    def test_r5_adversarial_single_fault_mutants(self) -> None:
        # Precondition: live source must pass R1..R4 before killing single-fault mutants.
        base_errs = (
            audit_r1_snap_addrspace1_and_power2_hk(self.raw_src)
            + audit_r2_vgpr_clamp_and_no_swarp_park_triview(self.raw_src)
            + audit_r3_inline_l2_and_ph128_sout_1barrier(self.raw_src)
        )
        self.assertEqual([], base_errs, "R5 blocked: baseline R1..R3 not GREEN:\n" + "\n".join(str(e) for e in base_errs))
        base_rt = run_r4_fiber_harness(self.raw_src, "x12a_r5_base")
        self.assertEqual(0, base_rt.returncode, f"R5 blocked: baseline R4 not GREEN:\n{base_rt.stderr}")

        survivors: List[str] = []
        for m in MUTANTS:
            mut_src = m.mutate(self.raw_src)
            m_errs = (
                audit_r1_snap_addrspace1_and_power2_hk(mut_src)
                + audit_r2_vgpr_clamp_and_no_swarp_park_triview(mut_src)
                + audit_r3_inline_l2_and_ph128_sout_1barrier(mut_src)
            )
            killed_static = len(m_errs) > 0
            killed_runtime = False
            if m.needs_runtime:
                try:
                    rt = run_r4_fiber_harness(mut_src, f"x12a_{m.mid.lower()}")
                    killed_runtime = rt.returncode != 0
                except AssertionError:
                    killed_runtime = True
                # Runtime-required mutants MUST be killed at runtime (even if static also flags them)!
                if not killed_runtime:
                    survivors.append(f"{m.mid} ({m.desc}) SURVIVED runtime 512-fiber check!")
            else:
                if not killed_static:
                    survivors.append(f"{m.mid} ({m.desc}) SURVIVED static tri-view check!")

        self.assertEqual([], survivors, "Mutant survivors:\n" + "\n".join(survivors))


if __name__ == "__main__":
    unittest.main()
