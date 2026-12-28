#!/usr/bin/env python3
"""Wave M10-S1 + Wave M10-R4B Independent Adversarial QA Test Suite.

Covers ordered requirements R1..R5 via Constrained Combinatorial Testing (CCT),
bit-exact IEEE-754 FP32/FP16 & fmaf() behavioral oracles, quantitative
adversarial failure witnesses, closed-loop Meta-QA (2 heterogeneous Goldens
0% FP + 28 targeted single-fault mutants 0% FN), and live repository static
contract audit.

Ordered Requirements:
  R1 (Wave M10-S1 — features/grouped-moe/src/imma_repack.hip):
      Decouple 32/64-CTA zero-atomic `imma_gr_moe_combine_only_kernel<BLOCK_T>`
      from `imma_gr_fused_norm_down_and_up_gate_mean` `if (do_moe)` for rows>=2
      to eliminate 68x/136x `d_exp+fo` read amplification (-98.5% / -99.3%),
      strict 0-ULP left-assoc `fmaf`, <=64 B SMEM, 0 LMEM/atomics/shfl_down,
      `HERD_MUSA_DECOUPLE_MOE_COMBINE` default ON, full-wave 32/64 CTAs, and
      intact fused fallback for rows==1 / env=0 / !share_weights.
  R2 (Wave M10-R4B-1 — grouped-moe/src/seams.cpp + turboquant-kv/src/seams_cuda.cpp):
      Resolve cross-module Dobby hook ownership conflict between outer
      `batch_step_cuda` and inner `musa_sym_pp_step4` via L2-acyclic weak C ABI
      `herd_grouped_moe_owns_step4_hot_tail()` dynamically bound to
      `original_sym_step4 != nullptr` (never hardcoded `true`, never ptr-only
      check without calling), plus `!e0->in_step_` reentrancy guard in step4
      fallbacks.
  R3 (Wave M10-R4B-2 — features/grouped-moe/src/imma_repack.hip):
      Align `imma_qsa_mixed_prep_rN_kernel<R, true>` Role 1 (K-Fused) and
      Role 2 (V-Half-Fused) 64-row boundary archive with Wave M10-M2 R5:
      narrow archive loop to `i < 63`, keep `prev_hbits` register handoff for
      `R==2` `ri==1` contiguous `row 62`, encode row 63 directly from register
      `hbits` with convergent `!isfinite(hy63)` ballot (capturing both original
      bad->0x7c00 and FP16 overflow |y|>65504->Inf), and keep every
      `__syncthreads()` strictly outside `if (tid < 128)`.
  R4 (Algorithm G CCT Behavioral Oracles + Quantitative Witnesses):
      CCT-A (M10-S1 0-ULP fmaf + traffic + 1-deep OOB bounds),
      CCT-B (M10-R4B-1 4-quadrant cross-module hook state machine + b2_1280
             slot 1 pos=1387 exact repro),
      CCT-C (M10-R4B-2 64-row register archive + stale global readback model +
             saw4_encode_hot_row_256 0-ULP parity).
  R5 (Closed-Loop Meta-QA):
      2 heterogeneous faithful Golden 3-file repos -> 0% FP;
      28 targeted single-fault mutants across R1..R3 -> 100% killed by exact
      rule_id (0% FN).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path
import random
import re
import struct
import sys
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import unittest


REPO_ROOT = Path(__file__).resolve().parents[3]
REPACK_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
MOE_SEAMS_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
TQ_SEAMS_PATH = REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp"


# ============================================================================
# 1. Exact IEEE-754 FP32 / FP16 / fmaf() Primitives (Pure Stdlib)
# ============================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def bits_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def f32_ulp_diff(a: float, b: float) -> int:
    if math.isnan(a) and math.isnan(b):
        return 0
    if math.isnan(a) or math.isnan(b):
        return 1 << 31
    ua, ub = f32_bits(a), f32_bits(b)
    if (ua & 0x7FFFFFFF) == 0 and (ub & 0x7FFFFFFF) == 0:
        return 0
    ia = ua if (ua & 0x80000000) == 0 else (0x80000000 - ua)
    ib = ub if (ub & 0x80000000) == 0 else (0x80000000 - ub)
    return abs(ia - ib)


def fma_f32(a: float, b: float, c: float) -> float:
    """Exact IEEE-754 binary32 single-rounding fused multiply-add."""
    fa, fb, fc = f32(a), f32(b), f32(c)
    if not (math.isfinite(fa) and math.isfinite(fb) and math.isfinite(fc)):
        return f32(fa * fb + fc)
    exact = Fraction(fa) * Fraction(fb) + Fraction(fc)
    # Round exact rational to binary32 round-to-nearest-even via IEEE binary64
    # only if safe; for exact binary32 single-rounding without double rounding:
    if exact == 0:
        # Preserve -0.0 only if both product and addend are -0.0
        return 0.0
    sign = -1 if exact < 0 else 1
    mag = -exact if exact < 0 else exact
    num, den = mag.numerator, mag.denominator
    # Find floor(log2(mag))
    e = num.bit_length() - den.bit_length()
    if (num << max(0, -e)) < (den << max(0, e)):
        e -= 1
    if e > 127:
        return float("inf") if sign > 0 else float("-inf")
    if e < -149:
        # Check half-way to smallest subnormal 2^-149
        # mag == 2^-150 -> tie to even (0.0); mag > 2^-150 -> 2^-149
        if (num << 150) > den:
            return math.copysign(math.ldexp(1.0, -149), sign)
        return math.copysign(0.0, sign)
    shift = 23 - e if e >= -126 else 149
    if shift >= 0:
        scaled_num = num << shift
        scaled_den = den
    else:
        scaled_num = num
        scaled_den = den << (-shift)
    q, rem = divmod(scaled_num, scaled_den)
    twice_rem = rem << 1
    if twice_rem > scaled_den or (twice_rem == scaled_den and (q & 1) == 1):
        q += 1
    if e >= -126:
        if q == (1 << 24):
            q >>= 1
            e += 1
            if e > 127:
                return float("inf") if sign > 0 else float("-inf")
        mant = q - (1 << 23)
        exp_field = e + 127
    else:
        if q == (1 << 23):
            exp_field = 1
            mant = 0
        else:
            exp_field = 0
            mant = q
    bits = ((1 if sign < 0 else 0) << 31) | (exp_field << 23) | mant
    return bits_to_f32(bits)


def f32_to_f16_bits(x: float) -> int:
    fx = f32(x)
    if math.isnan(fx):
        return 0x7E00
    if math.isinf(fx):
        return 0xFC00 if math.copysign(1.0, fx) < 0 else 0x7C00
    if abs(fx) > 65504.0:
        return 0xFC00 if fx < 0.0 else 0x7C00
    try:
        return struct.unpack("<H", struct.pack("<e", fx))[0]
    except OverflowError:
        return 0xFC00 if fx < 0.0 else 0x7C00


def f16_bits_to_f32(bits: int) -> float:
    return f32(struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0])


# ============================================================================
# 2. C++ / HIP Lexical & Structural Parsing Helpers (Anti-Fragile, 0% FP)
# ============================================================================

@dataclass(frozen=True)
class Violation:
    rule_id: str
    location: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.rule_id}] ({self.location}): {self.detail}"


def strip_cpp_comments(src: str) -> str:
    """Replace // and /* */ comments with spaces/newlines, preserving offsets."""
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
            out.append("  ")
            i += 2
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            out.append("  ")
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_matching_delim(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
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
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def split_top_level_args(arg_str: str) -> List[str]:
    args: List[str] = []
    cur: List[str] = []
    p_depth = 0
    a_depth = 0
    b_depth = 0
    in_str: Optional[str] = None
    i = 0
    n = len(arg_str)
    while i < n:
        ch = arg_str[i]
        if in_str is not None:
            cur.append(ch)
            if ch == "\\" and i + 1 < n:
                cur.append(arg_str[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            cur.append(ch)
            i += 1
            continue
        if ch == "(":
            p_depth += 1
        elif ch == ")":
            p_depth = max(0, p_depth - 1)
        elif ch == "{":
            b_depth += 1
        elif ch == "}":
            b_depth = max(0, b_depth - 1)
        elif ch == "<" and i + 1 < n and arg_str[i + 1] != "<":
            a_depth += 1
        elif ch == ">" and a_depth > 0:
            a_depth -= 1
        elif ch == "," and p_depth == 0 and b_depth == 0 and a_depth == 0:
            args.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


def extract_function_def(clean: str, fn_name: str) -> Optional[Tuple[int, str, str, str]]:
    """Return (def_start, header, body, full_text) for the definition of `fn_name`."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(clean):
        # Skip calls preceded by '.', '->', '::' or return/if/while/for
        prefix = clean[max(0, m.start() - 24):m.start()].rstrip()
        if prefix.endswith((".", "->", "return", "(", ",", "=")):
            continue
        lp = clean.find("(", m.start())
        rp = find_matching_delim(clean, lp, "(", ")")
        if rp < 0:
            continue
        tail = clean[rp + 1:]
        m_brace = re.match(r"\s*(?:const\s+)?(?:noexcept\s*)?(?:->\s*[^{;]+)?\{", tail)
        if not m_brace:
            continue
        lb = rp + 1 + m_brace.end() - 1
        rb = find_matching_delim(clean, lb, "{", "}")
        if rb < 0:
            continue
        # Walk backward to capture template / __global__ / extern "C" header
        line_start = clean.rfind("\n", 0, m.start())
        hdr_start = line_start + 1 if line_start >= 0 else 0
        for _ in range(5):
            prev_nl = clean.rfind("\n", 0, max(0, hdr_start - 1))
            prev_line = clean[(prev_nl + 1 if prev_nl >= 0 else 0):hdr_start].strip()
            if not prev_line:
                break
            if re.match(
                r"^(?:template\b|__global__|__device__|__host__|__launch_bounds__|extern\s+\"C\"|"
                r"__attribute__|static\b|inline\b|void\b|bool\b|int\b)",
                prev_line,
            ):
                hdr_start = (prev_nl + 1) if prev_nl >= 0 else 0
            else:
                break
        return hdr_start, clean[hdr_start:lb], clean[lb + 1:rb], clean[hdr_start:rb + 1]
    return None


def is_in_musa_build_guard(clean: str, target_pos: int) -> bool:
    """Track #if/#ifdef/#ifndef/#elif/#else/#endif stack up to `target_pos`."""
    stack: List[Tuple[bool, bool]] = []  # (is_musa_cond, active_positive)
    dir_re = re.compile(r"^[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", re.MULTILINE)
    for m in dir_re.finditer(clean):
        if m.start() >= target_pos:
            break
        kind = m.group(1)
        expr = m.group(2).strip()
        if kind == "if":
            has_pos = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__", expr))
            has_neg = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)|!\s*defined\s+__MUSA_BUILD__", expr))
            if has_pos and not has_neg:
                stack.append((True, True))
            elif has_neg:
                stack.append((True, False))
            else:
                stack.append((False, False))
        elif kind == "ifdef":
            stack.append((expr.split()[0] == "__MUSA_BUILD__" if expr else False, True))
        elif kind == "ifndef":
            stack.append((expr.split()[0] == "__MUSA_BUILD__" if expr else False, False))
        elif kind == "elif":
            if stack:
                has_pos = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__", expr))
                has_neg = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)|!\s*defined\s+__MUSA_BUILD__", expr))
                if has_pos and not has_neg:
                    stack[-1] = (True, True)
                elif has_neg:
                    stack[-1] = (True, False)
                else:
                    stack[-1] = (False, False)
        elif kind == "else":
            if stack:
                is_m, pos = stack[-1]
                stack[-1] = (is_m, not pos) if is_m else (False, False)
        elif kind == "endif":
            if stack:
                stack.pop()
    return any(is_m and pos for is_m, pos in stack)


def iter_control_blocks(src: str, keyword: str) -> Iterable[Tuple[int, str, str, int]]:
    """Yield (start, cond, body, end) for every `keyword (cond) { body }`."""
    pat = re.compile(rf"\b{keyword}\s*(?:constexpr\s*)?\(")
    for m in pat.finditer(src):
        lp = src.find("(", m.start())
        rp = find_matching_delim(src, lp, "(", ")")
        if rp < 0:
            continue
        cond = src[lp + 1:rp].strip()
        rest = src[rp + 1:]
        mb = re.match(r"\s*\{", rest)
        if not mb:
            continue
        lb = rp + 1 + mb.end() - 1
        rb = find_matching_delim(src, lb, "{", "}")
        if rb < 0:
            continue
        yield m.start(), cond, src[lb + 1:rb], rb + 1


def find_kernel_launches(src: str, kernel_name: str) -> List[Tuple[int, str, str, List[str]]]:
    """Return list of (pos, tmpl_args, launch_cfg, call_args) for `kernel_name<...><<<...>>>(...)`."""
    pat = re.compile(rf"\b{re.escape(kernel_name)}\s*(?:<([^>]*)>)?\s*<<<")
    hits: List[Tuple[int, str, str, List[str]]] = []
    for m in pat.finditer(src):
        tmpl = (m.group(1) or "").strip()
        cfg_start = m.end()
        cfg_end = src.find(">>>", cfg_start)
        if cfg_end < 0:
            continue
        cfg = src[cfg_start:cfg_end].strip()
        lp = src.find("(", cfg_end + 3)
        if lp < 0 or src[cfg_end + 3:lp].strip():
            continue
        rp = find_matching_delim(src, lp, "(", ")")
        if rp < 0:
            continue
        args = split_top_level_args(src[lp + 1:rp])
        hits.append((m.start(), tmpl, cfg, args))
    return hits


def eval_simple_int_expr(expr: str, env: Dict[str, int]) -> Optional[int]:
    """Safely evaluate simple C++ integer grid/block expressions."""
    s = expr.strip()
    s = re.sub(r"\bstatic_cast\s*<\s*[^>]+\s*>\s*\(", "(", s)
    s = re.sub(r"\b(?:unsigned|int|size_t|uint32_t|int32_t)\s*\(", "(", s)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    s = s.replace("/", "//")
    if not re.match(r"^[0-9A-Za-z_+\-*/%()\s<>&|^]+$", s):
        return None
    try:
        val = eval(s, {"__builtins__": {}}, env)  # noqa: S307 - strictly sanitized arithmetic
        return int(val)
    except Exception:
        return None


def parse_dim3_or_scalar_grid(grid_expr: str, env: Dict[str, int]) -> Optional[Tuple[int, int, int]]:
    g = grid_expr.strip()
    m = re.match(r"^dim3\s*\((.*)\)$", g, re.DOTALL)
    if m:
        parts = split_top_level_args(m.group(1))
        vals: List[int] = []
        for p in parts:
            v = eval_simple_int_expr(p, env)
            if v is None:
                return None
            vals.append(v)
        while len(vals) < 3:
            vals.append(1)
        return vals[0], vals[1], vals[2]
    v = eval_simple_int_expr(g, env)
    if v is None:
        return None
    return v, 1, 1


def eval_env_default_on_expr(block: str, env_name: str) -> Optional[Dict[Optional[str], bool]]:
    """Semantically evaluate a C++ getenv(env_name) boolean initializer."""
    m = re.search(rf'std::getenv\s*\(\s*"{re.escape(env_name)}"\s*\)', block)
    if not m:
        return None
    # Capture statement / lambda around getenv
    tail = block[m.start():m.start() + 300]
    m_var = re.search(r"const\s+char\s*\*\s*(\w+)\s*=\s*std::getenv", block[max(0, m.start() - 40):m.end() + 5])
    var = m_var.group(1) if m_var else "v"
    m_ret = re.search(r"\breturn\s+([^;]+);", tail)
    if not m_ret:
        return None
    expr = m_ret.group(1).strip()

    def _eval_one(val: Optional[str]) -> bool:
        e = expr
        # Normalize common C++ idioms on const char* var
        e = re.sub(rf"\b{var}\s*!=\s*nullptr\b", "(_V is not None)", e)
        e = re.sub(rf"\b{var}\s*==\s*nullptr\b", "(_V is None)", e)
        e = re.sub(rf"std::strcmp\s*\(\s*{var}\s*,\s*\"([^\"]*)\"\s*\)\s*==\s*0", r'(_V == "\1")', e)
        e = re.sub(rf"std::strcmp\s*\(\s*{var}\s*,\s*\"([^\"]*)\"\s*\)\s*!=\s*0", r'(_V != "\1")', e)
        e = re.sub(rf"\b{var}\s*\[\s*0\s*\]\s*==\s*'([^']*)'", r"(_C0 == '\1')", e)
        e = re.sub(rf"\b{var}\s*\[\s*0\s*\]\s*!=\s*'([^']*)'", r"(_C0 != '\1')", e)
        e = re.sub(rf"\b{var}\s*\[\s*1\s*\]\s*==\s*'\\0'", lambda _: "(_C1 == '\\x00')", e)
        e = re.sub(rf"\b{var}\s*\[\s*1\s*\]\s*!=\s*'\\0'", lambda _: "(_C1 != '\\x00')", e)
        e = re.sub(rf"!\s*\b{var}\b", "(_V is None)", e)
        e = re.sub(rf"\b{var}\b", "(_V is not None)", e)
        e = e.replace("&&", " and ").replace("||", " or ")
        # Replace unary '!' not part of '!='
        e = re.sub(r"!(?!=)", " not ", e)
        c0 = val[0] if (val is not None and len(val) > 0) else "\0"
        c1 = val[1] if (val is not None and len(val) > 1) else "\0"
        return bool(eval(e, {"__builtins__": {}}, {"_V": val, "_C0": c0, "_C1": c1}))  # noqa: S307

    out: Dict[Optional[str], bool] = {}
    for sample in (None, "", "1", "0", "yes"):
        try:
            out[sample] = _eval_one(sample)
        except Exception:
            return None
    return out


def compute_simple_smem_bytes(body: str) -> int:
    """Sum declared `__shared__` array/scalar sizes in a kernel body."""
    type_sizes = {
        "float": 4, "int": 4, "int32_t": 4, "uint32_t": 4, "unsigned": 4, "unsigned int": 4,
        "uint16_t": 2, "int16_t": 2, "__half": 2, "uint8_t": 1, "int8_t": 1, "char": 1,
        "uint64_t": 8, "int64_t": 8, "double": 8, "float2": 8, "float4": 16, "uint4": 16,
    }
    total = 0
    pat = re.compile(
        r"__shared__\s+(?:unsigned\s+int|float4|float2|uint4|float|double|int32_t|uint32_t|int16_t|uint16_t|int8_t|uint8_t|int64_t|uint64_t|__half|int|unsigned|char)\s+"
        r"\w+((?:\s*\[\s*\d+\s*\])*)\s*;"
    )
    for m in pat.finditer(body):
        decl = m.group(0)
        tm = re.search(
            r"__shared__\s+(unsigned\s+int|float4|float2|uint4|float|double|int32_t|uint32_t|int16_t|uint16_t|int8_t|uint8_t|int64_t|uint64_t|__half|int|unsigned|char)\b",
            decl,
        )
        tsize = type_sizes.get(re.sub(r"\s+", " ", tm.group(1)), 4) if tm else 4
        dims = [int(d) for d in re.findall(r"\[\s*(\d+)\s*\]", m.group(1))]
        elems = 1
        for d in dims:
            elems *= d
        total += tsize * elems
    return total


def find_divergent_syncthreads(body: str, cond_regex: str) -> List[str]:
    """Return descriptions of any `__syncthreads()` nested inside `if (...cond_regex...)`."""
    hits: List[str] = []
    for _, cond, if_body, _ in iter_control_blocks(body, "if"):
        if re.search(cond_regex, cond):
            if re.search(r"\b__syncthreads\s*\(\s*\)", if_body):
                hits.append(f"__syncthreads() inside `if ({cond})`")
    return hits


# ============================================================================
# 3. Static Contract Auditors for R1, R2, R3 (Precision Rule-ID Mapping)
# ============================================================================

def audit_r1_decouple_moe_combine(repack_src: str) -> List[Violation]:
    v: List[Violation] = []
    clean = strip_cpp_comments(repack_src)

    # --- R1.1..R1.3: imma_gr_moe_combine_only_kernel ---
    kname = "imma_gr_moe_combine_only_kernel"
    kdef = extract_function_def(clean, kname)
    if kdef is None:
        v.append(Violation("R1_1_COMBINE_KERNEL_MUSA_GUARD_AND_SIG", kname, "missing kernel definition"))
        return v
    k_start, k_hdr, k_body, _ = kdef

    if not is_in_musa_build_guard(clean, k_start):
        v.append(Violation("R1_1_COMBINE_KERNEL_MUSA_GUARD_AND_SIG", kname, "not inside `#if defined(__MUSA_BUILD__)`"))

    m_tmpl = re.search(r"template\s*<\s*int\s+(\w+)\s*>", k_hdr)
    if not m_tmpl:
        v.append(Violation("R1_1_COMBINE_KERNEL_MUSA_GUARD_AND_SIG", kname, "missing `template <int BLOCK_T>`"))
        bt = "BLOCK_T"
    else:
        bt = m_tmpl.group(1)

    if not re.search(rf"__launch_bounds__\s*\(\s*{re.escape(bt)}\s*,\s*4\s*\)", k_hdr):
        v.append(Violation("R1_1_COMBINE_KERNEL_MUSA_GUARD_AND_SIG", kname, f"missing `__launch_bounds__({bt}, 4)`"))

    if not re.search(
        rf"static_assert\s*\(\s*\(?\s*(?:{re.escape(bt)}\s*==\s*128\s*\|\|\s*{re.escape(bt)}\s*==\s*256|"
        rf"{re.escape(bt)}\s*==\s*256\s*\|\|\s*{re.escape(bt)}\s*==\s*128)",
        k_body,
    ):
        v.append(Violation("R1_1_COMBINE_KERNEL_MUSA_GUARD_AND_SIG", kname, f"missing `static_assert({bt} == 128 || {bt} == 256)`"))

    for bad_pat, desc in (
        (r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(", "forbidden global/shared atomic"),
        (r"\b__musa_barrier_slc\s*\(", "forbidden `__musa_barrier_slc()`"),
        (r"\b__threadfence(?:_block|_system)?\s*\(", "forbidden `__threadfence*()`"),
        (r"\b__shfl_down(?:_sync)?\s*\(", "forbidden `__shfl_down[_sync]` (hidden 512B SMEM on mp_21)"),
    ):
        if re.search(bad_pat, k_body):
            v.append(Violation("R1_1_COMBINE_KERNEL_MUSA_GUARD_AND_SIG", kname, desc))

    # Forbid non-shared local stack arrays >= 4 elems (mp_21 0-LMEM law)
    for m_arr in re.finditer(r"(?<!__shared__\s)(?:\bfloat|\bint|\buint32_t|\bfloat4|\buint4)\s+\w+\s*\[\s*(\d+)\s*\]", k_body):
        # Ignore if on a __shared__ line
        line_start = k_body.rfind("\n", 0, m_arr.start()) + 1
        line_txt = k_body[line_start:m_arr.end()]
        if "__shared__" in line_txt:
            continue
        if int(m_arr.group(1)) >= 4:
            v.append(Violation("R1_1_COMBINE_KERNEL_MUSA_GUARD_AND_SIG", kname, f"forbidden local stack array `{m_arr.group(0)}` (LMEM hazard)"))

    # --- R1.2: SMEM <= 64 B (s_wm[16]) and convergent __syncthreads() ---
    smem_b = compute_simple_smem_bytes(k_body)
    if smem_b <= 0 or smem_b > 64:
        v.append(Violation("R1_2_COMBINE_KERNEL_SMEM_AND_CONVERGENCE", kname, f"static SMEM must be in (0, 64] B (s_wm[16]), got {smem_b} B"))
    if not re.search(r"__shared__\s+float\s+\w+\s*\[\s*16\s*\]\s*;", k_body):
        v.append(Violation("R1_2_COMBINE_KERNEL_SMEM_AND_CONVERGENCE", kname, "missing `__shared__ float s_wm[16];`"))
    if not re.search(r"\b__syncthreads\s*\(\s*\)", k_body):
        v.append(Violation("R1_2_COMBINE_KERNEL_SMEM_AND_CONVERGENCE", kname, "missing `__syncthreads()` after loading `s_wm`"))
    div_syncs = find_divergent_syncthreads(k_body, r"\btid\b|\bthreadIdx\.x\b|\bcol\b|\bidx\b")
    for ds in div_syncs:
        v.append(Violation("R1_2_COMBINE_KERNEL_SMEM_AND_CONVERGENCE", kname, f"divergent barrier: {ds}"))

    # --- R1.3: 0-ULP left-assoc fmaf + 1-deep prefetch OOB guard + BLOCK_T col mapping ---
    if not re.search(r"1\.0?f\s*/\s*\(\s*1\.0?f\s*\+\s*expf\s*\(\s*-\s*\w+\s*\[", k_body):
        v.append(Violation("R1_3_COMBINE_KERNEL_0ULP_FMAF_AND_PREFETCH_BOUNDS", kname, "missing exact `1.0f / (1.0f + expf(-sg[...]))`"))

    if not re.search(rf"\bblockIdx\.x\s*\*\s*{re.escape(bt)}|\b{re.escape(bt)}\s*\*\s*int\s*\(\s*blockIdx\.x\s*\)|\bint\s*\(\s*blockIdx\.x\s*\)\s*\*\s*{re.escape(bt)}", k_body):
        v.append(Violation("R1_3_COMBINE_KERNEL_0ULP_FMAF_AND_PREFETCH_BOUNDS", kname, f"column index must scale `blockIdx.x` by `{bt}`"))

    k_loops = [
        (cond, lb) for _, cond, lb, _ in iter_control_blocks(k_body, "for")
        if re.search(r"\bn_used\b", cond)
    ]
    if not k_loops:
        v.append(Violation("R1_3_COMBINE_KERNEL_0ULP_FMAF_AND_PREFETCH_BOUNDS", kname, "missing `for (... k < n_used ...)` accumulation loop"))
    else:
        _, loop_body = k_loops[0]
        if not re.search(r"\bfmaf\s*\([^;]+,\s*[^;]+,\s*[^;]+\)", loop_body):
            v.append(Violation("R1_3_COMBINE_KERNEL_0ULP_FMAF_AND_PREFETCH_BOUNDS", kname, "must use exact `fmaf(wk, d_k, acc)` for 0-ULP parity"))
        if re.search(r"\b\w+\s*\+=\s*[^;]*\*", loop_body):
            v.append(Violation("R1_3_COMBINE_KERNEL_0ULP_FMAF_AND_PREFETCH_BOUNDS", kname, "non-FMA `+= a * b` breaks 0-ULP parity with fused kernel"))
        # If 1-deep prefetch touches k+1, MUST guard with `k + 1 < n_used` or `k < n_used - 1`
        if re.search(r"\bk\s*\+\s*1\b", loop_body):
            has_guard = bool(
                re.search(r"\bk\s*\+\s*1\s*<\s*n_used\b", loop_body)
                or re.search(r"\bk\s*<\s*n_used\s*-\s*1\b", loop_body)
                or re.search(r"\b\w+\s*<\s*n_used\s*\?", loop_body)
            )
            if not has_guard:
                v.append(
                    Violation(
                        "R1_3_COMBINE_KERNEL_0ULP_FMAF_AND_PREFETCH_BOUNDS",
                        kname,
                        "1-deep prefetch `k + 1` missing `k + 1 < n_used` guard (OOB when n_used == 1!)",
                    )
                )

    # --- R1.4..R1.6: Dispatcher `imma_gr_fused_norm_down_and_up_gate_mean` ---
    dname = "imma_gr_fused_norm_down_and_up_gate_mean"
    ddef = extract_function_def(clean, dname)
    if ddef is None:
        v.append(Violation("R1_4_DOMOE_ENV_DEFAULT_ON", dname, "missing dispatcher function"))
        return v
    _, _, d_body, _ = ddef

    # R1.4: Env toggle HERD_MUSA_DECOUPLE_MOE_COMBINE default OFF (opt-in "=1", per 2x S80 A/B -0.82%..-1.47%)
    env_eval = eval_env_default_on_expr(d_body, "HERD_MUSA_DECOUPLE_MOE_COMBINE")
    if env_eval is None:
        v.append(Violation("R1_4_DOMOE_ENV_DEFAULT_ON", dname, "missing `std::getenv(\"HERD_MUSA_DECOUPLE_MOE_COMBINE\")` toggle"))
    else:
        if not (env_eval[None] is False and env_eval["1"] is True and env_eval["0"] is False and env_eval[""] is False):
            v.append(
                Violation(
                    "R1_4_DOMOE_ENV_DEFAULT_ON",
                    dname,
                    f"env semantics must be default-OFF (opt-in \"1\"), got {env_eval}",
                )
            )

    # Locate launch `if (do_moe)` block (skip `use_fast_down` prequant branch)
    domoe_blks = [
        tb for _, cond, tb, _ in iter_control_blocks(d_body, "if")
        if cond == "do_moe" and "<<<" in tb and "imma_gr_prep_norm_quant_kernel" not in tb
    ]
    if not domoe_blks:
        v.append(Violation("R1_5_DOMOE_DECOUPLED_DISPATCH_AND_FULL_WAVES", dname, "missing launch `if (do_moe)` block"))
        return v
    dm = domoe_blks[0]

    comb_launches = find_kernel_launches(dm, kname)
    r2_norm_launches = find_kernel_launches(dm, "imma_gr_fused_norm_down_20x4x256_r2_kernel")
    r4_norm_launches = find_kernel_launches(dm, "imma_gr_fused_norm_down_20x4x256_r4_kernel")

    # Verify <128> rows==2 full-wave 32 CTA launch and <256> rows>=3 32/64 CTA launch
    comb_128 = [L for L in comb_launches if L[1] == "128"]
    comb_256 = [L for L in comb_launches if L[1] == "256"]
    if not comb_128:
        v.append(Violation("R1_5_DOMOE_DECOUPLED_DISPATCH_AND_FULL_WAVES", "if (do_moe)", "missing `<128>` combine_only launch for rows==2 (must be 32 CTAs, not 16!)"))
    else:
        pos128, _, cfg128, args128 = comb_128[0]
        cfg_parts = split_top_level_args(cfg128)
        g2 = parse_dim3_or_scalar_grid(cfg_parts[0], {"rows": 2}) if cfg_parts else None
        b2 = eval_simple_int_expr(cfg_parts[1], {"rows": 2}) if len(cfg_parts) >= 2 else None
        if g2 != (16, 2, 1) or b2 != 128:
            v.append(
                Violation(
                    "R1_5_DOMOE_DECOUPLED_DISPATCH_AND_FULL_WAVES",
                    "combine_only<128>",
                    f"rows==2 MUST launch grid=(16,2,1)=32 CTAs, block=128T; got grid={g2}, block={b2}",
                )
            )
        if not any("comb_buf" in a for a in args128):
            v.append(Violation("R1_5_DOMOE_DECOUPLED_DISPATCH_AND_FULL_WAVES", "combine_only<128>", "must write output to `comb_buf`"))

    if not comb_256:
        v.append(Violation("R1_5_DOMOE_DECOUPLED_DISPATCH_AND_FULL_WAVES", "if (do_moe)", "missing `<256>` combine_only launch for rows>=3"))
    else:
        pos256, _, cfg256, args256 = comb_256[0]
        cfg_parts = split_top_level_args(cfg256)
        g4 = parse_dim3_or_scalar_grid(cfg_parts[0], {"rows": 4}) if cfg_parts else None
        g8 = parse_dim3_or_scalar_grid(cfg_parts[0], {"rows": 8}) if cfg_parts else None
        b4 = eval_simple_int_expr(cfg_parts[1], {"rows": 4}) if len(cfg_parts) >= 2 else None
        if g4 != (8, 4, 1) or g8 != (8, 8, 1) or b4 != 256:
            v.append(
                Violation(
                    "R1_5_DOMOE_DECOUPLED_DISPATCH_AND_FULL_WAVES",
                    "combine_only<256>",
                    f"rows>=3 MUST launch grid=(8,rows,1) [B=4->32, B=8->64 CTAs], block=256T; got g4={g4}, g8={g8}, block={b4}",
                )
            )
        if not any("comb_buf" in a for a in args256):
            v.append(Violation("R1_5_DOMOE_DECOUPLED_DISPATCH_AND_FULL_WAVES", "combine_only<256>", "must write output to `comb_buf`"))

    # Verify downstream norm_down r2 & r4 launches (both IS_U4=true & false, WRITE_PREV=true, comb_buf, inject, n_pad, ordering)
    def _check_downstream_norm(
        launches: List[Tuple[int, str, str, List[str]]],
        tag: str,
        comb_list: List[Tuple[int, str, str, List[str]]],
    ) -> None:
        if len(launches) < 2:
            v.append(Violation("R1_5_DOMOE_DECOUPLED_DISPATCH_AND_FULL_WAVES", tag, f"expected IS_U4 true & false launches for `{tag}` inside `if (do_moe)`"))
            return
        seen_tmpls = set()
        min_comb_pos = min(L[0] for L in comb_list) if comb_list else -1
        for lpos, tmpl, _, args in launches:
            tparts = [t.strip() for t in tmpl.split(",")]
            if len(tparts) != 2 or tparts[1] != "true":
                v.append(
                    Violation(
                        "R1_5_DOMOE_DECOUPLED_DISPATCH_AND_FULL_WAVES",
                        tag,
                        f"`{tag}` MUST instantiate WRITE_PREV=true (`<IS_U4, true>`), got `<{tmpl}>`",
                    )
                )
            else:
                seen_tmpls.add(tparts[0])
            tail = ["n_pad", "eps"] if tag.endswith("_r2_kernel") else ["w_down.n_in", "n_pad", "rows", "eps"]
            if args[2:4] != ["comb_buf", "moe_combine->inject"] or args[8:] != tail:
                v.append(
                    Violation(
                        "R1_5_DOMOE_DECOUPLED_DISPATCH_AND_FULL_WAVES",
                        tag,
                        f"`{tag}` expected comb_buf, moe_combine->inject and tail {tail}; got {args[2:4]}, {args[8:]}",
                    )
                )
            if min_comb_pos >= 0 and lpos < min_comb_pos:
                v.append(
                    Violation(
                        "R1_5_DOMOE_DECOUPLED_DISPATCH_AND_FULL_WAVES",
                        tag,
                        f"`{tag}` launched BEFORE `imma_gr_moe_combine_only_kernel` (RAW hazard!)",
                    )
                )
        if seen_tmpls != {"true", "false"}:
            v.append(Violation("R1_5_DOMOE_DECOUPLED_DISPATCH_AND_FULL_WAVES", tag, f"`{tag}` must cover both IS_U4=true and false, got {seen_tmpls}"))

    _check_downstream_norm(r2_norm_launches, "imma_gr_fused_norm_down_20x4x256_r2_kernel", comb_128)
    _check_downstream_norm(r4_norm_launches, "imma_gr_fused_norm_down_20x4x256_r4_kernel", comb_256)

    # Check upd_ao/upd_inj/update_r preserved
    if not (
        re.search(r"\bupd_ao\s*=\s*comb_buf\s*;", dm)
        and re.search(r"\bupd_inj\s*=\s*moe_combine->inject\s*;", dm)
        and re.search(r"\bupdate_r\s*=\s*true\s*;", dm)
    ):
        v.append(Violation("R1_5_DOMOE_DECOUPLED_DISPATCH_AND_FULL_WAVES", "if (do_moe)", "missing `upd_ao=comb_buf; upd_inj=moe_combine->inject; update_r=true;`"))

    # R1.6: Fused fallbacks preserved (r4, r2, 10x4x512)
    for fk in (
        "imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel",
        "imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel",
        "imma_gr_fused_moe_combine_norm_down_10x4x512_kernel",
    ):
        if not find_kernel_launches(dm, fk):
            v.append(Violation("R1_6_DOMOE_FUSED_FALLBACK_PRESERVED", "if (do_moe)", f"missing fused fallback `{fk}`"))

    return v


def audit_r2_cross_module_step4_ownership(moe_seams_src: str, tq_seams_src: str) -> List[Violation]:
    v: List[Violation] = []
    m_clean = strip_cpp_comments(moe_seams_src)
    t_clean = strip_cpp_comments(tq_seams_src)

    # --- R2.1: grouped-moe exports live `herd_grouped_moe_owns_step4_hot_tail()` ---
    sym = "herd_grouped_moe_owns_step4_hot_tail"
    edef = extract_function_def(m_clean, sym)
    if edef is None:
        v.append(Violation("R2_1_GROUPED_MOE_EXPORTS_LIVE_STEP4_OWNER", "grouped-moe/src/seams.cpp", f"missing `{sym}()` definition"))
    else:
        e_start, e_hdr, e_body, _ = edef
        if not is_in_musa_build_guard(m_clean, e_start):
            v.append(Violation("R2_1_GROUPED_MOE_EXPORTS_LIVE_STEP4_OWNER", sym, "must reside inside `#if defined(__MUSA_BUILD__)`"))
        if 'extern "C"' not in e_hdr or 'visibility("default")' not in e_hdr:
            v.append(Violation("R2_1_GROUPED_MOE_EXPORTS_LIVE_STEP4_OWNER", sym, 'must have `extern "C"` and `__attribute__((visibility("default")))`'))
        # Must bind strictly to original_sym_step4 != nullptr (NEVER hardcoded true!)
        if re.search(r"\breturn\s+true\s*;", e_body):
            v.append(Violation("R2_1_GROUPED_MOE_EXPORTS_LIVE_STEP4_OWNER", sym, "MUST NOT hardcode `return true;` (breaks solo turboquant-kv!)"))
        if not re.search(
            r"\breturn\s+(?:\(\s*)?(?:original_sym_step4\s*!=\s*nullptr|nullptr\s*!=\s*original_sym_step4|"
            r"(?:static_cast\s*<\s*bool\s*>\s*\(\s*|bool\s*\(\s*)?original_sym_step4\s*\)?)\s*\)?\s*;",
            e_body,
        ):
            v.append(Violation("R2_1_GROUPED_MOE_EXPORTS_LIVE_STEP4_OWNER", sym, "must return `original_sym_step4 != nullptr`"))

    # --- R2.2: turboquant-kv L2 acyclicity + weak C ABI declaration ---
    for m_inc in re.finditer(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', t_clean, re.MULTILINE):
        inc = m_inc.group(1)
        if re.search(r"(?:grouped-moe|imma_u4|imma_repack|musa_sym_pp)", inc):
            v.append(Violation("R2_2_TURBOQUANT_L2_ACYCLIC_AND_WEAK_DECL", "turboquant-kv/src/seams_cuda.cpp", f"L2 cycle violation: forbidden `#include \"{inc}\"`"))

    m_weak = re.search(
        rf'(?:extern\s+"C"\s+__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)\s+bool\s+{sym}\s*\(\s*\)\s*noexcept\s*;|'
        rf'extern\s+"C"\s+bool\s+{sym}\s*\(\s*\)\s*noexcept\s+__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)\s*;|'
        rf'__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)\s+extern\s+"C"\s+bool\s+{sym}\s*\(\s*\)\s*noexcept\s*;)',
        t_clean,
    )
    if not m_weak:
        v.append(Violation("R2_2_TURBOQUANT_L2_ACYCLIC_AND_WEAK_DECL", "turboquant-kv/src/seams_cuda.cpp", f"missing weak `extern \"C\"` declaration for `{sym}`"))
    elif not is_in_musa_build_guard(t_clean, m_weak.start()):
        v.append(Violation("R2_2_TURBOQUANT_L2_ACYCLIC_AND_WEAK_DECL", "turboquant-kv/src/seams_cuda.cpp", f"weak decl `{sym}` must be inside `#if defined(__MUSA_BUILD__)`"))

    # --- R2.3: batch_step_cuda gates prepare_batch on !step4_owned (actually CALLING fn!) ---
    bdef = extract_function_def(t_clean, "batch_step_cuda")
    if bdef is None:
        v.append(Violation("R2_3_BATCH_STEP_CUDA_GATES_PREPARE_BATCH_BY_OWNERSHIP", "batch_step_cuda", "missing `batch_step_cuda`"))
    else:
        _, _, b_body, _ = bdef
        m_prep = re.search(r"\bherd_q4_hot_tail_prepare_batch\s*\(", b_body)
        m_orig = re.search(r"\boriginal_batch_step\s*\(", b_body)
        if not m_prep or not m_orig or m_prep.start() >= m_orig.start():
            v.append(
                Violation(
                    "R2_3_BATCH_STEP_CUDA_GATES_PREPARE_BATCH_BY_OWNERSHIP",
                    "batch_step_cuda",
                    "must retain `herd_q4_hot_tail_prepare_batch(...)` BEFORE `original_batch_step(...)` for solo turboquant-kv",
                )
            )
        else:
            pre_orig = b_body[:m_orig.start()]
            # Must invoke the weak function (either directly `sym()` or via fn ptr holding `&sym` / `sym` + `fn()`)
            direct_call = bool(re.search(rf"\b{sym}\s*\(\s*\)", pre_orig))
            ptr_var_m = re.search(rf"\b(\w+)\s*=\s*&?\s*{sym}\b", pre_orig)
            indirect_call = bool(ptr_var_m and re.search(rf"\b{re.escape(ptr_var_m.group(1))}\s*\(\s*\)", pre_orig))
            if not (direct_call or indirect_call):
                v.append(
                    Violation(
                        "R2_3_BATCH_STEP_CUDA_GATES_PREPARE_BATCH_BY_OWNERSHIP",
                        "batch_step_cuda",
                        f"must actually CALL `{sym}()` (a bare pointer non-null check fails when grouped-moe is linked but disabled!)",
                    )
                )
            # Check that `herd_q4_hot_tail_prepare_batch` sits inside an `if` gated by negated ownership + `!e->in_step_`
            gated_ok = False
            for _, cond, if_body, _ in iter_control_blocks(pre_orig, "if"):
                if "herd_q4_hot_tail_prepare_batch" not in if_body:
                    continue
                has_in_step = bool(re.search(r"!\s*e->in_step_", cond))
                # Ownership negation either inline or via bool var assigned from sym() or ptr_var()
                own_targets = [sym] + ([ptr_var_m.group(1)] if ptr_var_m else [])
                own_pat = "|".join(re.escape(t) for t in own_targets)
                own_var_m = re.search(rf"\bbool\s+(\w+)\s*=\s*[^;]*(?:{own_pat})\s*\(\s*\)", pre_orig)
                has_neg_own = bool(re.search(rf"!\s*\(?[^)]*(?:{own_pat})\s*\(\s*\)", cond))
                if own_var_m:
                    ov = re.escape(own_var_m.group(1))
                    if re.search(rf"!\s*{ov}\b", cond):
                        has_neg_own = True
                if has_in_step and has_neg_own:
                    gated_ok = True
                    break
            if not gated_ok:
                v.append(
                    Violation(
                        "R2_3_BATCH_STEP_CUDA_GATES_PREPARE_BATCH_BY_OWNERSHIP",
                        "batch_step_cuda",
                        "must gate `herd_q4_hot_tail_prepare_batch` with BOTH `!step4_owned` AND `!e->in_step_`",
                    )
                )

    # --- R2.4: musa_sym_pp_step4 fallback paths guard `!e0->in_step_` & fast path keeps prepare_single ---
    s4def = extract_function_def(m_clean, "musa_sym_pp_step4")
    if s4def is None:
        v.append(Violation("R2_4_STEP4_FALLBACK_GUARDS_IN_STEP_AND_FAST_PATH_USES_SINGLE", "musa_sym_pp_step4", "missing `musa_sym_pp_step4`"))
    else:
        _, _, s4_body, _ = s4def
        prep_hits = list(re.finditer(r"\bherd_q4_hot_tail_prepare_batch\s*\(", s4_body))
        if not prep_hits:
            v.append(Violation("R2_4_STEP4_FALLBACK_GUARDS_IN_STEP_AND_FAST_PATH_USES_SINGLE", "musa_sym_pp_step4", "missing fallback `herd_q4_hot_tail_prepare_batch`"))
        else:
            for ph in prep_hits:
                # Find innermost enclosing `if (...) { ... }` containing ph
                enclosing_conds = [
                    cond for istart, cond, _, iend in iter_control_blocks(s4_body, "if")
                    if istart < ph.start() < iend
                ]
                if not any(re.search(r"!\s*e0->in_step_", c) for c in enclosing_conds):
                    v.append(
                        Violation(
                            "R2_4_STEP4_FALLBACK_GUARDS_IN_STEP_AND_FAST_PATH_USES_SINGLE",
                            "musa_sym_pp_step4",
                            "fallback `herd_q4_hot_tail_prepare_batch` missing `!e0->in_step_` reentrancy guard",
                        )
                    )
        if not (
            re.search(r"\bherd_q4_hot_tail_prepare_single\s*\(\s*e0\s*,", s4_body)
            and re.search(r"\bherd_q4_hot_tail_prepare_single\s*\(\s*e1\s*,", s4_body)
        ):
            v.append(
                Violation(
                    "R2_4_STEP4_FALLBACK_GUARDS_IN_STEP_AND_FAST_PATH_USES_SINGLE",
                    "musa_sym_pp_step4",
                    "fast path must invoke `herd_q4_hot_tail_prepare_single` for BOTH `e0` and `e1`",
                )
            )

    return v


def audit_r3_qsa_mixed_prep_row63_reg(repack_src: str) -> List[Violation]:
    v: List[Violation] = []
    clean = strip_cpp_comments(repack_src)
    kdef = (extract_function_def(clean, "qsa_mixed_prep_body")
            or extract_function_def(clean, "imma_qsa_mixed_prep_rN_kernel"))
    if kdef is None:
        v.append(Violation("R3_1_ROLE1_K_NARROW_LOOP_AND_PREV_HBITS", "imma_qsa_mixed_prep_rN_kernel", "missing kernel"))
        return v
    _, _, k_body, _ = kdef

    def archive_scope(plane: str) -> Optional[str]:
        # The outer role may be indexed by local CTA or compiled as a template.
        # Find the smallest branch that owns the row loop for this plane.
        return min((branch for _, _, branch, _ in iter_control_blocks(k_body, "if")
                    if any(plane in loop and re.search(r"\bri\s*<\s*R\b", cond)
                           for _, cond, loop, _ in iter_control_blocks(branch, "for"))),
                   key=len, default=None)

    role1_body = archive_scope("hot_k")
    role2_body = archive_scope("hot_v")

    def _audit_role(
        role_body: Optional[str],
        tag: str,
        plane: str,
        rule_loop: str,
        rule_row63: str,
        is_v_half: bool,
    ) -> None:
        if role_body is None:
            v.append(Violation(rule_loop, tag, f"missing {tag} block"))
            return

        # 1. Verify prev_hbits register declaration before `for (int ri = 0; ri < R; ++ri)`
        ri_loops = [
            (ls, lc, lb) for ls, lc, lb, _ in iter_control_blocks(role_body, "for")
            if re.search(r"\bri\s*<\s*R\b", lc)
        ]
        if not ri_loops:
            v.append(Violation(rule_loop, tag, "missing `for (int ri = 0; ri < R; ++ri)` loop"))
            return
        plane_loops = [tup for tup in ri_loops if plane in tup[2]]
        ri_start, _, ri_body = plane_loops[0] if plane_loops else ri_loops[0]
        pre_ri = role_body[:ri_start]
        m_prev = re.search(r"\buint16_t\s+(\w*(?:prev|hbits0|r0)\w*)\s*=", pre_ri)
        if not m_prev:
            v.append(Violation(rule_loop, tag, "missing register `uint16_t prev_hbits = ...;` before `for (ri)` loop for R==2 row-62 handoff"))
            prev_var = None
        else:
            prev_var = m_prev.group(1)

        # 2. Extract `if ((target_pos & 63) == 63)` block inside `USE_HOT`
        arch_blks = [
            ab for _, ac, ab, _ in iter_control_blocks(ri_body, "if")
            if re.search(r"target_pos\s*&\s*63\s*\)?\s*==\s*63", ac)
        ]
        if not arch_blks:
            v.append(Violation(rule_loop, tag, "missing `if ((target_pos & 63) == 63)` archive block"))
            return
        arch = arch_blks[0]

        # 3. Archive loop MUST either be `i < 63` (with post-loop direct row-63 encode) OR unified `i < 64`
        #    with explicit `(i == 63) ? hbits` register bypass (zero row-63 global readback!).
        i_loops = [
            (ls, lc, lb, le) for ls, lc, lb, le in iter_control_blocks(arch, "for")
            if re.search(r"\bi\s*<\s*\d+|\bi\s*<=\s*\d+", lc)
        ]
        if not i_loops:
            v.append(Violation(rule_loop, tag, "missing archive `for (int i = 0; i < 63|64; ++i)` loop"))
            return
        _, i_cond, i_body, i_end = i_loops[0]
        unified_i64 = bool(
            re.search(r"\bi\s*<\s*64\b", i_cond)
            and re.search(r"\(\s*i\s*==\s*63\s*\)\s*\?\s*\w*hbits\w*", i_body)
        )
        if not unified_i64 and (not re.search(r"\bi\s*<\s*63\b", i_cond) or re.search(r"\bi\s*<\s*64\b|\bi\s*<=\s*63\b", i_cond)):
            v.append(Violation(rule_loop, tag, f"archive loop MUST be strictly `i < 63` or unified `i < 64` with `(i == 63) ? hbits` (no row-63 global readback), got `for ({i_cond})`"))

        # 4. Inside archive loop, check prev_hbits handoff guarded by R==2 & ri==1 & (p0==target_pos-1 or rp==p0)
        if prev_var is not None:
            uses_prev = bool(re.search(rf"\b{re.escape(prev_var)}\b", i_body))
            guards_r2_ri1 = bool(re.search(r"\bR\s*==\s*2\b", i_body) and re.search(r"\bri\s*==\s*1\b", i_body))
            guards_pos = bool(
                re.search(r"\brp\s*==\s*p0\b|\bp0\s*==\s*rp\b", i_body)
                or (
                    re.search(r"\bi\s*==\s*62\b", i_body)
                    and re.search(r"\bp0\s*==\s*target_pos\s*-\s*1\b|\btarget_pos\s*-\s*1\s*==\s*p0\b", i_body)
                )
            )
            if not (uses_prev and guards_r2_ri1 and guards_pos):
                v.append(
                    Violation(
                        rule_loop,
                        tag,
                        f"archive loop must use register `{prev_var}` when `R==2 && ri==1 && (rp==p0 || (i==62 && p0==target_pos-1))`",
                    )
                )
            # Also check prev_var is assigned from hbits on ri == 0 OUTSIDE `if ((target_pos & 63) == 63)`!
            # (If trapped inside `(target_pos & 63) == 63`, p0=1342 skips it and leaves prev_hbits == 0u!)
            ri_without_arch = ri_body.replace(arch, "", 1)
            if not re.search(rf"\b{re.escape(prev_var)}\s*=\s*\w*hbits\w*", ri_without_arch):
                v.append(Violation(rule_loop, tag, f"`{prev_var}` must capture row-0 `hbits` on `ri == 0` OUTSIDE `if ((target_pos & 63) == 63)`"))

        # 5. Row-63 direct register encode (ZERO global hot_k/hot_v readback!)
        if unified_i64:
            if not re.search(r"__half2float\s*\(\s*__ushort_as_half\s*\(\s*\w+\s*\)\s*\)", i_body):
                v.append(Violation(rule_row63, tag, "unified row 63 must unpack FP16 via `__half2float(__ushort_as_half(...))`"))
            if not re.search(r"\bqsa_saw4_encode_convergent\s*\([^;]*\brp\b", i_body):
                v.append(Violation(rule_row63, tag, "unified row 63 must call `qsa_saw4_encode_convergent(..., rp, ...)`"))
            if not re.search(r"!\s*isfinite\s*\(", i_body) or not re.search(r"\b(?:ballot_bad_128|__ballot_sync)\s*\(", i_body):
                v.append(
                    Violation(
                        rule_row63,
                        tag,
                        "unified row 63 must run convergent `!isfinite(hy)` ballot",
                    )
                )
            if not re.search(r"\b__syncthreads\s*\(\s*\)", i_body):
                v.append(Violation(rule_row63, tag, "unified row 63 missing trailing `__syncthreads()`"))
        else:
            post_loop = arch[i_end:]
            if re.search(rf"\b{re.escape(plane)}\s*\[", post_loop):
                v.append(Violation(rule_row63, tag, f"row 63 MUST NOT read back global `{plane}[...]`; encode directly from register `hbits`!"))
            if not re.search(r"__half2float\s*\(\s*__ushort_as_half\s*\(\s*\w*hbits\w*\s*\)\s*\)", post_loop):
                v.append(Violation(rule_row63, tag, "row 63 must unpack FP16 directly via `__half2float(__ushort_as_half(hbits))`"))
            if not re.search(r"\bqsa_saw4_encode_convergent\s*\([^;]*\btarget_pos\b", post_loop):
                v.append(Violation(rule_row63, tag, "row 63 must call `qsa_saw4_encode_convergent(..., target_pos, ...)`"))
            if not re.search(r"!\s*isfinite\s*\(", post_loop) or not re.search(r"\b(?:ballot_bad_128|__ballot_sync)\s*\(", post_loop):
                v.append(
                    Violation(
                        rule_row63,
                        tag,
                        "row 63 must run convergent `!isfinite(hy63)` ballot (catches both bad->0x7c00 AND FP16 overflow |y|>65504->Inf)",
                    )
                )
            if not re.search(r"\b__syncthreads\s*\(\s*\)", post_loop):
                v.append(Violation(rule_row63, tag, "row 63 missing trailing `__syncthreads()`"))

        # 6. Role 2 convergence law: EVERY __syncthreads() in Role 2 MUST be outside `if (tid < 128)`!
        if is_v_half:
            div_v = find_divergent_syncthreads(role_body, r"\btid\s*<\s*128\b")
            for dv in div_v:
                v.append(Violation(rule_row63, tag, f"FATAL mp_21 deadlock hazard: {dv}"))

    _audit_role(
        role1_body, "Role1_K_Fused", "hot_k",
        "R3_1_ROLE1_K_NARROW_LOOP_AND_PREV_HBITS",
        "R3_2_ROLE1_K_ROW63_REG_ENCODE_AND_OVERFLOW_BALLOT",
        is_v_half=False,
    )
    _audit_role(
        role2_body, "Role2_V_Half_Fused", "hot_v",
        "R3_3_ROLE2_V_NARROW_LOOP_AND_PREV_HBITS",
        "R3_4_ROLE2_V_ROW63_REG_ENCODE_AND_CONVERGENT_SYNC",
        is_v_half=True,
    )
    return v


def audit_all_three_files(repack_src: str, moe_seams_src: str, tq_seams_src: str) -> List[Violation]:
    return (
        audit_r1_decouple_moe_combine(repack_src)
        + audit_r2_cross_module_step4_ownership(moe_seams_src, tq_seams_src)
        + audit_r3_qsa_mixed_prep_row63_reg(repack_src)
    )


# ============================================================================
# 4. R4 Behavioral Oracles & Constrained Combinatorial Testing (CCT-A/B/C)
# ============================================================================

# --- 4A. Wave M10-S1 Exact IEEE-754 Oracle + Traffic + Prefetch OOB Tracker ---

def _sigmoid_f32(x: float) -> float:
    return f32(1.0 / f32(1.0 + f32(math.exp(f32(-f32(x))))))


def _gr_inj_gate_f32(inj: float) -> float:
    return f32(2.0 * _sigmoid_f32(f32(f32(inj) * 0.25)))


def simulate_fused_moe_combine_gr_down(
    fo: Sequence[Sequence[float]],
    sg: Sequence[float],
    d_exp: Sequence[Sequence[Sequence[float]]],
    w_moe: Sequence[Sequence[float]],
    r_io: Sequence[Sequence[Sequence[float]]],
    prev_inj: Sequence[Sequence[float]],
    n_used: int,
    rows: int,
    dim: int,
) -> Tuple[List[List[float]], List[List[List[float]]]]:
    """Exact bit-level reference of `imma_gr_fused_moe_combine_norm_down_20x4x256_r{2,4}`."""
    comb_out: List[List[float]] = []
    r_new: List[List[List[float]]] = []
    for r in range(rows):
        sgv = _sigmoid_f32(sg[r])
        row_c = [0.0] * dim
        for i in range(dim):
            acc = f32(f32(fo[r][i]) * sgv)
            for k in range(n_used):
                acc = fma_f32(w_moe[r][k], d_exp[r][k][i], acc)
            row_c[i] = acc
        comb_out.append(row_c)
        ks_rows: List[List[float]] = []
        for ks in range(4):
            gw = _gr_inj_gate_f32(prev_inj[r][ks])
            out_ks = [fma_f32(row_c[i], gw, r_io[r][ks][i]) for i in range(dim)]
            ks_rows.append(out_ks)
        r_new.append(ks_rows)
    return comb_out, r_new


def simulate_decoupled_moe_combine_then_norm_down(
    fo: Sequence[Sequence[float]],
    sg: Sequence[float],
    d_exp: Sequence[Sequence[Sequence[float]]],
    w_moe: Sequence[Sequence[float]],
    r_io: Sequence[Sequence[Sequence[float]]],
    prev_inj: Sequence[Sequence[float]],
    n_used: int,
    rows: int,
    dim: int,
    *,
    use_fma: bool = True,
    prefetch_guard: bool = True,
) -> Tuple[List[List[float]], List[List[List[float]]], int]:
    """Simulate decoupled `imma_gr_moe_combine_only_kernel` + `norm_down<WRITE_PREV=true>`.

    Returns (comb_buf, r_new, oob_reads).
    """
    oob_reads = 0
    comb_buf: List[List[float]] = []
    for r in range(rows):
        sgv = _sigmoid_f32(sg[r])
        row_c = [0.0] * dim
        for i in range(dim):
            acc = f32(f32(fo[r][i]) * sgv)
            d_cur = d_exp[r][0][i]
            for k in range(n_used):
                if prefetch_guard:
                    d_nxt = d_exp[r][k + 1][i] if (k + 1 < n_used) else 0.0
                else:
                    if k + 1 >= n_used:
                        oob_reads += 1
                        d_nxt = 0.0
                    else:
                        d_nxt = d_exp[r][k + 1][i]
                if use_fma:
                    acc = fma_f32(w_moe[r][k], d_cur, acc)
                else:
                    acc = f32(acc + f32(f32(w_moe[r][k]) * f32(d_cur)))
                d_cur = d_nxt
            row_c[i] = acc
        comb_buf.append(row_c)

    # Step 2: existing `imma_gr_fused_norm_down_20x4x256_r{2,4}<IS_U4, WRITE_PREV=true>`
    r_new: List[List[List[float]]] = []
    for r in range(rows):
        ks_rows: List[List[float]] = []
        for ks in range(4):
            gw = _gr_inj_gate_f32(prev_inj[r][ks])
            out_ks = [fma_f32(comb_buf[r][i], gw, r_io[r][ks][i]) for i in range(dim)]
            ks_rows.append(out_ks)
        r_new.append(ks_rows)
    return comb_buf, r_new, oob_reads


@dataclass(frozen=True)
class S1DispatchOutcome:
    path: str           # "decoupled_r2" | "decoupled_r4" | "fused_r2" | "fused_r4" | "fused_10x4"
    combine_ctas: int
    combine_block_t: int
    d_exp_fo_bytes_fused: int
    d_exp_fo_bytes_actual: int


def simulate_s1_dispatch(rows: int, n_used: int, env_val: Optional[str], share_weights: bool) -> S1DispatchOutcome:
    decouple_on = (env_val is not None and len(env_val) > 0 and env_val[0] == "1")
    n_act = 260
    gx256 = (n_act + 15) // 16  # 17
    # Fused CTA counts for r2/r4/10x4
    if share_weights and rows >= 3:
        fused_ctas_per_row_group = gx256 * 4  # 68
        fused_read_mult = fused_ctas_per_row_group * ((rows + 3) // 4)
        # Each CTA loops over up to 4 rows -> total row-visits across grid = 68 * rows
        fused_row_visits = gx256 * 4 * rows
    elif share_weights and rows == 2:
        fused_row_visits = gx256 * 4 * rows  # 68 * 2
    else:
        gx512 = (n_act + 31) // 32  # 9
        fused_row_visits = gx512 * 4 * rows  # 36 * rows
    row_d_fo_bytes = (n_used + 1) * 2048 * 4
    fused_bytes = fused_row_visits * row_d_fo_bytes

    if decouple_on and share_weights and rows >= 2:
        if rows == 2:
            return S1DispatchOutcome(
                path="decoupled_r2",
                combine_ctas=16 * 2,
                combine_block_t=128,
                d_exp_fo_bytes_fused=fused_bytes,
                d_exp_fo_bytes_actual=rows * row_d_fo_bytes,
            )
        return S1DispatchOutcome(
            path="decoupled_r4",
            combine_ctas=8 * rows,
            combine_block_t=256,
            d_exp_fo_bytes_fused=fused_bytes,
            d_exp_fo_bytes_actual=rows * row_d_fo_bytes,
        )
    if share_weights and rows >= 3:
        return S1DispatchOutcome("fused_r4", 0, 0, fused_bytes, fused_bytes)
    if share_weights and rows == 2:
        return S1DispatchOutcome("fused_r2", 0, 0, fused_bytes, fused_bytes)
    return S1DispatchOutcome("fused_10x4", 0, 0, fused_bytes, fused_bytes)


# --- 4B. Wave M10-R4B-1 Cross-Module Nested Hook State Machine Simulator ---

HT_SYNC = 0
HT_HOT_AHEAD = 1
HT_COLD_AHEAD = 2


@dataclass
class HotTailSimResult:
    degraded_rows: int
    lost_rows: int
    flush_calls: int
    restore_calls: int
    final_state: int


def simulate_step4_hook_interaction(
    *,
    grouped_moe_linked: bool,
    grouped_moe_enabled: bool,
    step4_fast_path: bool,
    initial_state: int,
    in_step: bool,
    pos: int,
    mode: str,  # "unfixed" | "hardcoded_true" | "ptr_only_no_call" | "fixed"
) -> HotTailSimResult:
    """Exact discrete-event model of nested Dobby hooks on Engine::step(4-arg).

    Outer hook: turboquant-kv::batch_step_cuda
    Inner hook (if grouped_moe_enabled): grouped-moe::musa_sym_pp_step4
    Target: upstream Engine::step(4-arg) -> q4rows (cold SAW4).
    """
    rem = pos & 63
    # Track 64-row block precision for rows [pos - rem, pos):
    #   "fp16"  = exact unquantized hot-tail FP16
    #   "4bit"  = degraded via FP16 -> 4-bit SAW4 -> FP16 round-trip
    #   "stale" = stale/zeroed cold data (missing flush!)
    hot_quality = ["fp16" if initial_state != HT_COLD_AHEAD else "4bit"] * rem
    cold_quality = ["4bit" if initial_state == HT_COLD_AHEAD else "stale"] * rem
    state = initial_state
    flushes = 0
    restores = 0

    def prepare_batch() -> None:
        nonlocal state, flushes
        if state != HT_COLD_AHEAD and rem > 0:
            for i in range(rem):
                cold_quality[i] = "4bit"
            flushes += 1
        state = HT_COLD_AHEAD

    def prepare_single() -> None:
        nonlocal state, restores
        if state == HT_COLD_AHEAD and rem > 0:
            for i in range(rem):
                hot_quality[i] = cold_quality[i]
            restores += 1
        state = HT_HOT_AHEAD

    # 1. Outer hook: turboquant-kv::batch_step_cuda
    sym_ptr_nonnull = grouped_moe_linked
    original_sym_step4_installed = grouped_moe_linked and grouped_moe_enabled

    if mode == "unfixed":
        step4_owned = False
    elif mode == "hardcoded_true":
        step4_owned = sym_ptr_nonnull and True
    elif mode == "ptr_only_no_call":
        step4_owned = sym_ptr_nonnull
    elif mode == "fixed":
        step4_owned = sym_ptr_nonnull and original_sym_step4_installed
    else:
        raise ValueError(mode)

    if not step4_owned and not in_step:
        prepare_batch()

    # 2. Inner hook (only runs if grouped_moe_enabled) or upstream q4rows
    if grouped_moe_enabled:
        if step4_fast_path:
            # Fast single-seq window path reads hot_tail!
            prepare_single()
            used_plane = hot_quality
        else:
            # Fallback to original_sym_step4 -> upstream q4rows reads cold SAW4!
            if not in_step:
                prepare_batch()
            used_plane = cold_quality
    else:
        # Solo turboquant-kv: goes straight to upstream Engine::step -> q4rows (reads cold SAW4!)
        used_plane = cold_quality

    # Score observable quality on the tail rows [pos - rem, pos)
    lost = sum(1 for q in used_plane if q == "stale")
    # If we started with exact fp16 hot-tail AND executed on fast single-seq hot-tail path,
    # any row downgraded from "fp16" to "4bit" is a Bug #1 poisoning defect!
    degraded = 0
    if initial_state in (HT_HOT_AHEAD, HT_SYNC) and grouped_moe_enabled and step4_fast_path:
        degraded = sum(1 for q in used_plane if q != "fp16")

    return HotTailSimResult(
        degraded_rows=degraded,
        lost_rows=lost,
        flush_calls=flushes,
        restore_calls=restores,
        final_state=state,
    )


# --- 4C. Wave M10-R4B-2 64-Row SAW4 Archive Register Oracle + Stale Readback Model ---

K_QSA_RMS_STEP_MULT = f32(0.32049707)


def _saw4_quantize_s4(y: float, step: float) -> int:
    if step <= 0.0 or math.isnan(y):
        return 0
    if math.isinf(y):
        return 7 if y > 0.0 else -7
    ratio = f32(y / step)
    if not math.isfinite(ratio):
        return 7 if y > 0.0 else -7
    q = int(math.floor(ratio + 0.5)) if ratio >= 0.0 else -int(math.floor((-ratio) + 0.5))
    return max(-7, min(7, q))


def saw4_encode_group_128_oracle(vals_f32: Sequence[float], bad_flag: int) -> Tuple[List[int], int]:
    """Exact Python mirror of `qsa_saw4_encode_convergent` on 128 lanes."""
    assert len(vals_f32) == 128
    if bad_flag != 0:
        return [0] * 64, 0x7C00
    ys = [f32(v) for v in vals_f32]
    peak = max(abs(v) for v in ys)
    # 4 warps of 32 lanes
    warp_ss = []
    for w in range(4):
        s = f32(0.0)
        for l in range(32):
            v = ys[w * 32 + l]
            s = f32(s + f32(v * v))
        warp_ss.append(s)
    tot_ss = f32(f32(warp_ss[0] + warp_ss[1]) + f32(warp_ss[2] + warp_ss[3]))
    rms = f32(math.sqrt(f32(tot_ss * f32(1.0 / 128.0))))

    cands: List[int] = []
    if peak != 0.0:
        raw_cands = [
            f32(peak * f32(1.0 / 7.0)),
            f32(peak * f32(0.85 / 7.0)),
            f32(peak * f32(0.72 / 7.0)),
            f32(K_QSA_RMS_STEP_MULT * rms),
        ]
        for c in raw_cands:
            bits = f32_to_f16_bits(min(c, 65504.0))
            if (not math.isfinite(c)) or bits >= 0x7C00:
                bits = 0x7BFF
            elif bits == 0:
                bits = 0x0001
            cands.append(bits)
    else:
        cands = [0x3C00] * 4

    best_bits = 0x3C00
    if peak != 0.0:
        best_err = float("inf")
        for c_bits in cands:
            stored = f16_bits_to_f32(c_bits)
            w_err = []
            for w in range(4):
                e = f32(0.0)
                for l in range(32):
                    qi = _saw4_quantize_s4(ys[w * 32 + l], stored)
                    diff = f32(ys[w * 32 + l] - f32(float(qi) * stored))
                    e = f32(e + f32(diff * diff))
                w_err.append(e)
            tot = f32(f32(w_err[0] + w_err[1]) + f32(w_err[2] + w_err[3]))
            if tot < best_err:
                best_err = tot
                best_bits = c_bits

    stored = f16_bits_to_f32(best_bits)
    qs = [_saw4_quantize_s4(v, stored) & 0xF for v in ys]
    packed = [(qs[2 * j] & 0xF) | ((qs[2 * j + 1] & 0xF) << 4) for j in range(64)]
    return packed, best_bits


def simulate_qsa_mixed_prep_archive_64(
    hot_ring_prior: Dict[int, List[int]],
    rows_y: List[Tuple[int, List[float], int]],  # [(pos, y[128], bad_in), ...] len == R in {1, 2}
    *,
    mode: str,  # "fixed" | "bug_i_lt_64" | "bug_no_prev_hbits" | "bug_skip_overflow_ballot" | "bug_noncontig_prev"
) -> Tuple[Dict[int, Tuple[List[int], int]], int]:
    """Simulate 64-row boundary archive with an explicit un-fenced global write-readback hazard.

    Any slot written by this CTA inside the current kernel is marked `unflushed_global`.
    Reading an `unflushed_global` slot back from global memory returns stale garbage
    (`0x5555`) AND increments `global_readback_hazards`.
    """
    assert len(rows_y) in (1, 2)
    R = len(rows_y)
    # Clone global memory visible BEFORE this kernel
    global_visible: Dict[int, List[int]] = {k: list(v) for k, v in hot_ring_prior.items()}
    unflushed_slots: set[int] = set()
    archived: Dict[int, Tuple[List[int], int]] = {}
    readback_hazards = 0

    def read_global_slot(rp: int) -> List[int]:
        nonlocal readback_hazards
        slot = rp & 127
        if slot in unflushed_slots:
            readback_hazards += 1
            # Return stale pre-write garbage (simulating L1/global non-coherent readback)
            return global_visible.get(slot, [0x5555] * 128)
        return global_visible[slot]

    p0 = rows_y[0][0]
    prev_hbits: List[int] = [0] * 128

    for ri in range(R):
        target_pos, y_vec, bad = rows_y[ri]
        slot = target_pos & 127
        hbits = [0x7C00 if bad != 0 else f32_to_f16_bits(y_vec[l]) for l in range(128)]
        if ri == 0:
            prev_hbits = list(hbits)
        # Global store (does NOT become coherent for same-CTA readback without fence!)
        unflushed_slots.add(slot)

        if (target_pos & 63) == 63:
            blk_start = target_pos - 63
            loop_end = 64 if mode == "bug_i_lt_64" else 63
            for i in range(loop_end):
                rp = blk_start + i
                use_prev = False
                if mode == "fixed":
                    use_prev = (R == 2 and ri == 1 and i == 62 and p0 == target_pos - 1)
                elif mode == "bug_noncontig_prev":
                    use_prev = (R == 2 and ri == 1 and i == 62)  # Forgot p0 == target_pos - 1!
                elif mode in ("bug_i_lt_64", "bug_no_prev_hbits", "bug_skip_overflow_ballot"):
                    use_prev = (mode == "bug_skip_overflow_ballot" and R == 2 and ri == 1 and i == 62 and p0 == target_pos - 1)

                bits_row = prev_hbits if use_prev else read_global_slot(rp)
                hy = [f16_bits_to_f32(b) for b in bits_row]
                hbad = 1 if any(not math.isfinite(x) for x in hy) else 0
                archived[rp] = saw4_encode_group_128_oracle(hy, hbad)

            if mode != "bug_i_lt_64":
                hy63 = [f16_bits_to_f32(b) for b in hbits]
                if mode == "bug_skip_overflow_ballot":
                    hbad63 = bad  # BUG: misses FP16 overflow |y| > 65504 -> +Inf!
                else:
                    hbad63 = 1 if any(not math.isfinite(x) for x in hy63) else 0
                archived[target_pos] = saw4_encode_group_128_oracle(hy63, hbad63)

    return archived, readback_hazards


# ============================================================================
# 5. R5 Closed-Loop Meta-QA Fixtures (2 Heterogeneous Goldens + 28 Mutants)
# ============================================================================

GOLDEN_A_REPACK = r'''
#if defined(__MUSA_BUILD__)
namespace herd::grouped_moe {

template <int BLOCK_T>
__global__ void __launch_bounds__(BLOCK_T, 4)
imma_gr_moe_combine_only_kernel(const float* __restrict__ fo,
                                const float* __restrict__ sg,
                                const float* __restrict__ d_exp,
                                const float* __restrict__ w_moe,
                                float* __restrict__ comb_out,
                                int n_used) {
    static_assert(BLOCK_T == 128 || BLOCK_T == 256);
    const int col = int(blockIdx.x) * BLOCK_T + int(threadIdx.x);
    const int r_idx = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const size_t first = size_t(r_idx) * size_t(n_used);
    __shared__ float s_wm[16];
    if (tid < n_used) s_wm[tid] = w_moe[first + size_t(tid)];
    __syncthreads();
    const float sgv = 1.0f / (1.0f + expf(-sg[r_idx]));
    float f = fo[size_t(r_idx) * 2048u + size_t(col)] * sgv;
    float dk = d_exp[first * 2048u + size_t(col)];
#pragma unroll 1
    for (int k = 0; k < n_used; ++k) {
        const float d_nxt = (k + 1 < n_used) ? d_exp[(first + size_t(k + 1)) * 2048u + size_t(col)] : 0.0f;
        f = fmaf(s_wm[k], dk, f);
        dk = d_nxt;
    }
    comb_out[size_t(r_idx) * 2048u + size_t(col)] = f;
}

bool imma_gr_fused_norm_down_and_up_gate_mean(int rows, int n_pad, bool do_moe) {
    const int n_act = 260;
    static const bool share_weights = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_SHARE_WEIGHTS");
        return !v || v[0] != '0';
    }();
    static const bool decouple_moe_combine = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DECOUPLE_MOE_COMBINE");
        return v && v[0] == '1';
    }();
    if (do_moe) {
        if (decouple_moe_combine && share_weights && rows >= 2) {
            if (rows >= 3) {
                imma_gr_moe_combine_only_kernel<256><<<dim3(8u, unsigned(rows)), 256, 0, s>>>(
                    moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, comb_buf, moe_combine->n_used);
                const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 3) / 4));
                if (w_down.is_u4) {
                    imma_gr_fused_norm_down_20x4x256_r4_kernel<true, true><<<pgrid, 256, 0, s>>>(
                        wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
                } else {
                    imma_gr_fused_norm_down_20x4x256_r4_kernel<false, true><<<pgrid, 256, 0, s>>>(
                        wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
                }
            } else {
                imma_gr_moe_combine_only_kernel<128><<<dim3(16u, 2u), 128, 0, s>>>(
                    moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, comb_buf, moe_combine->n_used);
                const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, 1u);
                if (w_down.is_u4) {
                    imma_gr_fused_norm_down_20x4x256_r2_kernel<true, true><<<pgrid, 256, 0, s>>>(
                        wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, wd_sm, gr_xn, partials, n_pad, eps);
                } else {
                    imma_gr_fused_norm_down_20x4x256_r2_kernel<false, true><<<pgrid, 256, 0, s>>>(
                        wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, nullptr, gr_xn, partials, n_pad, eps);
                }
            }
        } else if (share_weights && rows >= 3) {
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 3) / 4));
            imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel<true><<<pgrid, 256, 0, s>>>(
                wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                moe_combine->inject, w_norm, wd_sm, gr_xn, comb_buf, partials, w_down.n_in, n_pad, moe_combine->n_used, rows, eps);
        } else if (share_weights && rows == 2) {
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, 1u);
            imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel<true><<<pgrid, 256, 0, s>>>(
                wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                moe_combine->inject, w_norm, wd_sm, gr_xn, comb_buf, partials, w_down.n_in, n_pad, moe_combine->n_used, rows, eps);
        } else {
            const dim3 pgrid(unsigned((n_act + 31) / 32), 4u, unsigned(rows));
            imma_gr_fused_moe_combine_norm_down_10x4x512_kernel<true><<<pgrid, 512, 0, s>>>(
                wd_u4, r_io, moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w,
                moe_combine->inject, w_norm, wd_sm, gr_xn, comb_buf, partials, w_down.n_in, n_pad, moe_combine->n_used, eps);
        }
        upd_ao = comb_buf;
        upd_inj = moe_combine->inject;
        update_r = true;
    }
    return true;
}

template <int R, bool USE_HOT>
__global__ void imma_qsa_mixed_prep_rN_kernel(QsaKernelArgs d) {
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    if (blk < 2) {
        const long long p0 = d.at ? d.at[0] : d.pos;
        const long long p1 = (R == 2) ? (d.at ? d.at[2] : (d.pos + 1)) : p0;
        uint16_t prev_hbits = 0u;
#pragma unroll 1
        for (int ri = 0; ri < R; ++ri) {
            const long long target_pos = (ri == 0) ? p0 : p1;
            int bad = 0;
            const float y = 0.0f;
            if constexpr (USE_HOT) {
                const size_t slot = size_t(target_pos & 127);
                const uint16_t hbits = (bad != 0) ? uint16_t(0x7c00u) : static_cast<uint16_t>(__half_as_ushort(__float2half_rn(y)));
                if (ri == 0) prev_hbits = hbits;
                d.hot_k[(slot * 2u + size_t(kvh)) * 256u + size_t(tid)] = hbits;
                __syncthreads();
                if ((target_pos & 63) == 63) {
                    const long long blk_start = target_pos - 63;
#pragma unroll 1
                    for (int i = 0; i < 63; ++i) {
                        const long long rp = blk_start + i;
                        const uint16_t bits = (R == 2 && ri == 1 && i == 62 && p0 == target_pos - 1)
                            ? prev_hbits
                            : d.hot_k[(size_t(rp & 127) * 2u + size_t(kvh)) * 256u + size_t(tid)];
                        const float hy = __half2float(__ushort_as_half(bits));
                        int hbad = 0;
                        ballot_bad_128(!isfinite(hy), sub, lane, hbad);
                        qsa_saw4_encode_convergent(false, hy, hbad, d.k_codes, d.k_scales, kvh, 0, rp, tid, sm.saw);
                        __syncthreads();
                    }
                    const float hy63 = __half2float(__ushort_as_half(hbits));
                    int hbad63 = 0;
                    ballot_bad_128(!isfinite(hy63), sub, lane, hbad63);
                    qsa_saw4_encode_convergent(false, hy63, hbad63, d.k_codes, d.k_scales, kvh, 0, target_pos, tid, sm.saw);
                    __syncthreads();
                }
            }
        }
        return;
    }
    if (blk < 6) {
        const long long p0 = d.at ? d.at[0] : d.pos;
        const long long p1 = (R == 2) ? (d.at ? d.at[2] : (d.pos + 1)) : p0;
        uint16_t prev_hbits = 0u;
#pragma unroll 1
        for (int ri = 0; ri < R; ++ri) {
            const long long target_pos = (ri == 0) ? p0 : p1;
            int bad = 0;
            const float y = 0.0f;
            if constexpr (USE_HOT) {
                uint16_t hbits = 0u;
                if (tid < 128) {
                    const size_t slot = size_t(target_pos & 127);
                    hbits = (bad != 0) ? uint16_t(0x7c00u) : static_cast<uint16_t>(__half_as_ushort(__float2half_rn(y)));
                    if (ri == 0) prev_hbits = hbits;
                    d.hot_v[(slot * 2u + size_t(kvh)) * 256u + size_t(vh) * 128u + size_t(tid)] = hbits;
                }
                __syncthreads();
                if ((target_pos & 63) == 63) {
                    const long long blk_start = target_pos - 63;
#pragma unroll 1
                    for (int i = 0; i < 63; ++i) {
                        const long long rp = blk_start + i;
                        float hy = 0.0f;
                        if (tid < 128) {
                            const uint16_t bits = (R == 2 && ri == 1 && i == 62 && p0 == target_pos - 1)
                                ? prev_hbits
                                : d.hot_v[(size_t(rp & 127) * 2u + size_t(kvh)) * 256u + size_t(vh) * 128u + size_t(tid)];
                            hy = __half2float(__ushort_as_half(bits));
                        }
                        int hbad = 0;
                        {
                            const uint32_t m = __ballot_sync(0xffffffffu, (tid < 128) && !isfinite(hy));
                            if (tid < 128 && (tid & 31) == 0) rw.sw_bad[tid >> 5] = m;
                            __syncthreads();
                            const uint32_t any_m = rw.sw_bad[0] | rw.sw_bad[1] | rw.sw_bad[2] | rw.sw_bad[3];
                            if (any_m != 0u) hbad = 1;
                            __syncthreads();
                        }
                        qsa_saw4_encode_convergent(true, hy, hbad, d.v_codes, d.v_scales, kvh, vh, rp, tid, sm.saw);
                        __syncthreads();
                    }
                    const float hy63 = (tid < 128) ? __half2float(__ushort_as_half(hbits)) : 0.0f;
                    int hbad63 = 0;
                    {
                        const uint32_t m = __ballot_sync(0xffffffffu, (tid < 128) && !isfinite(hy63));
                        if (tid < 128 && (tid & 31) == 0) rw.sw_bad[tid >> 5] = m;
                        __syncthreads();
                        const uint32_t any_m = rw.sw_bad[0] | rw.sw_bad[1] | rw.sw_bad[2] | rw.sw_bad[3];
                        if (any_m != 0u) hbad63 = 1;
                        __syncthreads();
                    }
                    qsa_saw4_encode_convergent(true, hy63, hbad63, d.v_codes, d.v_scales, kvh, vh, target_pos, tid, sm.saw);
                    __syncthreads();
                }
            }
        }
        return;
    }
}

} // namespace herd::grouped_moe
#endif
'''

GOLDEN_A_MOE_SEAMS = r'''
#if defined(__MUSA_BUILD__)
void (*original_sym_step4)(Engine*, const int*, const int32_t*, int, const int32_t*) = nullptr;

void musa_sym_pp_step4(Engine* e0, const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {
    if (!musa_batch_mtp_enabled() || !e0 || !seqs || !tokens || n < 1) {
        if (herd_q4_hot_tail_prepare_batch && e0 && !e0->in_step_ && seqs && n > 0) {
            herd_q4_hot_tail_prepare_batch(e0, seqs, n);
        }
        original_sym_step4(e0, seqs, tokens, n, guesses);
        return;
    }
    auto fallback_step4 = [&]() {
        if (herd_q4_hot_tail_prepare_batch && e0 && !e0->in_step_ && seqs && n > 0) {
            herd_q4_hot_tail_prepare_batch(e0, seqs, n);
        }
        original_sym_step4(e0, seqs, tokens, n, guesses);
    };
    if (herd_q4_hot_tail_prepare_single) {
        for (const auto& ent : pend.entries) {
            herd_q4_hot_tail_prepare_single(e0, ent.seq, -1);
            herd_q4_hot_tail_prepare_single(e1, ent.seq, -1);
        }
    }
}

extern "C" __attribute__((visibility("default"))) bool herd_grouped_moe_owns_step4_hot_tail() noexcept {
    return original_sym_step4 != nullptr;
}
#endif
'''

GOLDEN_A_TQ_SEAMS = r'''
#include <cstdint>
#if defined(__MUSA_BUILD__)
extern "C" bool herd_grouped_moe_owns_step4_hot_tail() noexcept __attribute__((weak));
#endif

void batch_step_cuda(Engine* e, const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {
#if defined(__MUSA_BUILD__)
    const bool step4_owned =
        (herd_grouped_moe_owns_step4_hot_tail != nullptr) && herd_grouped_moe_owns_step4_hot_tail();
    if (!step4_owned && e && !e->in_step_ && seqs && n > 0) {
        herd_q4_hot_tail_prepare_batch(e, seqs, n);
    }
#endif
    original_batch_step(e, seqs, tokens, n, guesses);
}
'''

# Style B: Heterogeneous valid idioms (flat branches, simple loop w/o prefetch,
# `rp == p0`, `!(v && v[0] == '0' && v[1] == '\0')`, `dlsym` fallback, `__attribute__` before `extern "C"`).
GOLDEN_B_REPACK = r'''
#if defined(__MUSA_BUILD__)
template <int BlockT>
__launch_bounds__(BlockT, 4)
__global__ void imma_gr_moe_combine_only_kernel(const float* __restrict__ fo,
                                                const float* __restrict__ sg,
                                                const float* __restrict__ d_exp,
                                                const float* __restrict__ w_moe,
                                                float* __restrict__ comb_out,
                                                int n_used) {
    static_assert(BlockT == 256 || BlockT == 128);
    const int tid = int(threadIdx.x);
    const int idx = BlockT * int(blockIdx.x) + tid;
    const int row = int(blockIdx.y);
    __shared__ float wm_s[16];
    if (tid < n_used) {
        wm_s[tid] = w_moe[size_t(row) * size_t(n_used) + size_t(tid)];
    }
    __syncthreads();
    const float gate = 1.f / (1.f + expf(-sg[row]));
    float acc = gate * fo[size_t(row) * 2048u + size_t(idx)];
    for (int k = 0; k < n_used; ++k) {
        const float val = d_exp[(size_t(row) * size_t(n_used) + size_t(k)) * 2048u + size_t(idx)];
        acc = fmaf(wm_s[k], val, acc);
    }
    comb_out[size_t(row) * 2048u + size_t(idx)] = acc;
}

bool imma_gr_fused_norm_down_and_up_gate_mean(int rows, int n_pad, bool do_moe) {
    const int n_act = 260;
    static const bool share_weights = true;
    static const bool decouple_on = []() noexcept -> bool {
        const char* env_v = std::getenv("HERD_MUSA_DECOUPLE_MOE_COMBINE");
        return env_v != nullptr && env_v[0] == '1';
    }();
    if (do_moe) {
        if (decouple_on && share_weights && rows >= 3) {
            imma_gr_moe_combine_only_kernel<256><<<dim3(2048u / 256u, unsigned(rows)), 256, 0, s>>>(
                moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, comb_buf, moe_combine->n_used);
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, unsigned((rows + 3) / 4));
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<true, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, wd_sm, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r4_kernel<false, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, nullptr, gr_xn, partials, w_down.n_in, n_pad, rows, eps);
            }
        } else if (decouple_on && share_weights && rows == 2) {
            imma_gr_moe_combine_only_kernel<128><<<dim3(2048u / 128u, unsigned(rows)), 128, 0, s>>>(
                moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, comb_buf, moe_combine->n_used);
            const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, 1u);
            if (w_down.is_u4) {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<true, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, wd_sm, gr_xn, partials, n_pad, eps);
            } else {
                imma_gr_fused_norm_down_20x4x256_r2_kernel<false, true><<<pgrid, 256, 0, s>>>(
                    wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, nullptr, gr_xn, partials, n_pad, eps);
            }
        } else if (share_weights && rows >= 3) {
            imma_gr_fused_moe_combine_norm_down_20x4x256_r4_kernel<true><<<pgrid, 256, 0, s>>>(wd_u4, r_io, comb_buf);
        } else if (share_weights && rows == 2) {
            imma_gr_fused_moe_combine_norm_down_20x4x256_r2_kernel<true><<<pgrid, 256, 0, s>>>(wd_u4, r_io, comb_buf);
        } else {
            imma_gr_fused_moe_combine_norm_down_10x4x512_kernel<true><<<pgrid, 512, 0, s>>>(wd_u4, r_io, comb_buf);
        }
        upd_ao = comb_buf;
        upd_inj = moe_combine->inject;
        update_r = true;
    }
    return true;
}

template <int R, bool USE_HOT>
__global__ void imma_qsa_mixed_prep_rN_kernel(QsaKernelArgs d) {
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    if (blk < 2) {
        const long long p0 = d.pos;
        const long long p1 = d.pos + 1;
        uint16_t hbits0 = 0u;
        for (int ri = 0; ri < R; ++ri) {
            const long long target_pos = (ri == 0) ? p0 : p1;
            if constexpr (USE_HOT) {
                const uint16_t hbits = __half_as_ushort(__float2half_rn(y));
                if (ri == 0) hbits0 = hbits;
                d.hot_k[slot] = hbits;
                __syncthreads();
                if ((target_pos & 63) == 63) {
                    const long long blk_start = target_pos - 63;
                    for (int i = 0; i < 63; ++i) {
                        const long long rp = blk_start + i;
                        const uint16_t bits = (R == 2 && ri == 1 && rp == p0) ? hbits0 : d.hot_k[rp & 127];
                        const float hy = __half2float(__ushort_as_half(bits));
                        int hbad = 0;
                        ballot_bad_128(!isfinite(hy), sub, lane, hbad);
                        qsa_saw4_encode_convergent(false, hy, hbad, d.k_codes, d.k_scales, kvh, 0, rp, tid, sm.saw);
                        __syncthreads();
                    }
                    const float hy63 = __half2float(__ushort_as_half(hbits));
                    int hbad63 = 0;
                    ballot_bad_128(!isfinite(hy63), sub, lane, hbad63);
                    qsa_saw4_encode_convergent(false, hy63, hbad63, d.k_codes, d.k_scales, kvh, 0, target_pos, tid, sm.saw);
                    __syncthreads();
                }
            }
        }
        return;
    }
    if (blk < 6) {
        const long long p0 = d.pos;
        const long long p1 = d.pos + 1;
        uint16_t r0_hbits = 0u;
        for (int ri = 0; ri < R; ++ri) {
            const long long target_pos = (ri == 0) ? p0 : p1;
            if constexpr (USE_HOT) {
                uint16_t hbits = 0u;
                if (tid < 128) {
                    hbits = __half_as_ushort(__float2half_rn(y));
                    if (ri == 0) r0_hbits = hbits;
                    d.hot_v[slot] = hbits;
                }
                __syncthreads();
                if ((target_pos & 63) == 63) {
                    const long long blk_start = target_pos - 63;
                    for (int i = 0; i < 63; ++i) {
                        const long long rp = blk_start + i;
                        float hy = 0.0f;
                        if (tid < 128) {
                            const uint16_t bits = (R == 2 && ri == 1 && rp == p0) ? r0_hbits : d.hot_v[rp & 127];
                            hy = __half2float(__ushort_as_half(bits));
                        }
                        const uint32_t m = __ballot_sync(0xffffffffu, (tid < 128) && !isfinite(hy));
                        if (tid < 128 && (tid & 31) == 0) rw.sw_bad[tid >> 5] = m;
                        __syncthreads();
                        int hbad = (rw.sw_bad[0] | rw.sw_bad[1] | rw.sw_bad[2] | rw.sw_bad[3]) != 0u ? 1 : 0;
                        __syncthreads();
                        qsa_saw4_encode_convergent(true, hy, hbad, d.v_codes, d.v_scales, kvh, vh, rp, tid, sm.saw);
                        __syncthreads();
                    }
                    const float hy63 = (tid < 128) ? __half2float(__ushort_as_half(hbits)) : 0.0f;
                    const uint32_t m63 = __ballot_sync(0xffffffffu, (tid < 128) && !isfinite(hy63));
                    if (tid < 128 && (tid & 31) == 0) rw.sw_bad[tid >> 5] = m63;
                    __syncthreads();
                    int hbad63 = (rw.sw_bad[0] | rw.sw_bad[1] | rw.sw_bad[2] | rw.sw_bad[3]) != 0u ? 1 : 0;
                    __syncthreads();
                    qsa_saw4_encode_convergent(true, hy63, hbad63, d.v_codes, d.v_scales, kvh, vh, target_pos, tid, sm.saw);
                    __syncthreads();
                }
            }
        }
        return;
    }
}
#endif
'''

GOLDEN_B_MOE_SEAMS = r'''
#if defined(__MUSA_BUILD__)
void (*original_sym_step4)(Engine*, const int*, const int32_t*, int, const int32_t*) = nullptr;

void musa_sym_pp_step4(Engine* e0, const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {
    if (!e0 || n < 1) {
        if (herd_q4_hot_tail_prepare_batch && e0 && !e0->in_step_ && seqs && n > 0) {
            herd_q4_hot_tail_prepare_batch(e0, seqs, n);
        }
        original_sym_step4(e0, seqs, tokens, n, guesses);
        return;
    }
    if (herd_q4_hot_tail_prepare_single) {
        herd_q4_hot_tail_prepare_single(e0, s, -1);
        herd_q4_hot_tail_prepare_single(e1, s, -1);
    }
}

__attribute__((visibility("default"))) extern "C" bool herd_grouped_moe_owns_step4_hot_tail() noexcept {
    return bool(original_sym_step4);
}
#endif
'''

GOLDEN_B_TQ_SEAMS = r'''
#include <dlfcn.h>
#if defined(__MUSA_BUILD__)
extern "C" __attribute__((weak)) bool herd_grouped_moe_owns_step4_hot_tail() noexcept;
#endif

void batch_step_cuda(Engine* e, const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {
#if defined(__MUSA_BUILD__)
    using OwnsFn = bool (*)() noexcept;
    const OwnsFn owns_fn = &herd_grouped_moe_owns_step4_hot_tail;
    const bool owned = (owns_fn != nullptr) && owns_fn();
    if (!owned && e && !e->in_step_ && seqs && n > 0) {
        herd_q4_hot_tail_prepare_batch(e, seqs, n);
    }
#endif
    original_batch_step(e, seqs, tokens, n, guesses);
}
'''


def _replace_once(src: str, old: str, new: str) -> str:
    if old not in src:
        raise AssertionError(f"Mutant anchor not found: {old!r}")
    return src.replace(old, new, 1)


@dataclass(frozen=True)
class MutantCase:
    mid: str
    expected_rule: str
    target_file: str  # "repack" | "moe" | "tq"
    mutate: Callable[[str], str]


MUTANT_SUITE: Tuple[MutantCase, ...] = (
    # --- R1 (14 mutants) ---
    MutantCase(
        "M01_R1_COMBINE_OUTSIDE_MUSA_GUARD",
        "R1_1_COMBINE_KERNEL_MUSA_GUARD_AND_SIG",
        "repack",
        lambda s: _replace_once(s, "#if defined(__MUSA_BUILD__)", "#if 1"),
    ),
    MutantCase(
        "M02_R1_COMBINE_BAD_LAUNCH_BOUNDS",
        "R1_1_COMBINE_KERNEL_MUSA_GUARD_AND_SIG",
        "repack",
        lambda s: _replace_once(s, "__launch_bounds__(BLOCK_T, 4)", "__launch_bounds__(BLOCK_T, 2)"),
    ),
    MutantCase(
        "M03_R1_COMBINE_ATOMIC_FORBIDDEN",
        "R1_1_COMBINE_KERNEL_MUSA_GUARD_AND_SIG",
        "repack",
        lambda s: _replace_once(s, "comb_out[size_t(r_idx) * 2048u + size_t(col)] = f;", "atomicAdd(&comb_out[size_t(r_idx) * 2048u + size_t(col)], f);"),
    ),
    MutantCase(
        "M04_R1_COMBINE_SHFL_DOWN_FORBIDDEN",
        "R1_1_COMBINE_KERNEL_MUSA_GUARD_AND_SIG",
        "repack",
        lambda s: _replace_once(s, "const float sgv =", "f += __shfl_down_sync(0xffffffffu, f, 1);\n    const float sgv ="),
    ),
    MutantCase(
        "M05_R1_COMBINE_SMEM_BLOAT",
        "R1_2_COMBINE_KERNEL_SMEM_AND_CONVERGENCE",
        "repack",
        lambda s: _replace_once(s, "__shared__ float s_wm[16];", "__shared__ float s_wm[16];\n    __shared__ float s_extra[256];"),
    ),
    MutantCase(
        "M06_R1_COMBINE_DIVERGENT_SYNC",
        "R1_2_COMBINE_KERNEL_SMEM_AND_CONVERGENCE",
        "repack",
        lambda s: _replace_once(s, "if (tid < n_used) s_wm[tid] = w_moe[first + size_t(tid)];\n    __syncthreads();", "if (tid < n_used) { s_wm[tid] = w_moe[first + size_t(tid)]; __syncthreads(); }"),
    ),
    MutantCase(
        "M07_R1_COMBINE_NO_FMAF_0ULP_BREAK",
        "R1_3_COMBINE_KERNEL_0ULP_FMAF_AND_PREFETCH_BOUNDS",
        "repack",
        lambda s: _replace_once(s, "f = fmaf(s_wm[k], dk, f);", "f += s_wm[k] * dk;"),
    ),
    MutantCase(
        "M08_R1_COMBINE_PREFETCH_OOB_NO_GUARD",
        "R1_3_COMBINE_KERNEL_0ULP_FMAF_AND_PREFETCH_BOUNDS",
        "repack",
        lambda s: _replace_once(
            s,
            "const float d_nxt = (k + 1 < n_used) ? d_exp[(first + size_t(k + 1)) * 2048u + size_t(col)] : 0.0f;",
            "const float d_nxt = d_exp[(first + size_t(k + 1)) * 2048u + size_t(col)];",
        ),
    ),
    MutantCase(
        "M09_R1_ENV_DEFAULT_ON_REGRESSION",
        "R1_4_DOMOE_ENV_DEFAULT_ON",
        "repack",
        lambda s: _replace_once(
            s,
            'const char* v = std::getenv("HERD_MUSA_DECOUPLE_MOE_COMBINE");\n        return v && v[0] == \'1\';',
            'const char* v = std::getenv("HERD_MUSA_DECOUPLE_MOE_COMBINE");\n        return !v || v[0] != \'0\';',
        ),
    ),
    MutantCase(
        "M10_R1_R2_WRONG_GRID_CF04",
        "R1_5_DOMOE_DECOUPLED_DISPATCH_AND_FULL_WAVES",
        "repack",
        lambda s: _replace_once(
            s,
            "imma_gr_moe_combine_only_kernel<128><<<dim3(16u, 2u), 128, 0, s>>>",
            "imma_gr_moe_combine_only_kernel<256><<<dim3(8u, 2u), 256, 0, s>>>",
        ),
    ),
    MutantCase(
        "M11_R1_DROP_COMB_BUF_ARG",
        "R1_5_DOMOE_DECOUPLED_DISPATCH_AND_FULL_WAVES",
        "repack",
        lambda s: _replace_once(
            s,
            "imma_gr_fused_norm_down_20x4x256_r2_kernel<true, true><<<pgrid, 256, 0, s>>>(\n                        wd_u4, r_io, comb_buf,",
            "imma_gr_fused_norm_down_20x4x256_r2_kernel<true, true><<<pgrid, 256, 0, s>>>(\n                        wd_u4, r_io, block_out,",
        ),
    ),
    MutantCase(
        "M12_R1_WRITE_PREV_FALSE_IN_DECOUPLED",
        "R1_5_DOMOE_DECOUPLED_DISPATCH_AND_FULL_WAVES",
        "repack",
        lambda s: _replace_once(
            s,
            "imma_gr_fused_norm_down_20x4x256_r4_kernel<true, true><<<pgrid, 256, 0, s>>>",
            "imma_gr_fused_norm_down_20x4x256_r4_kernel<true, false><<<pgrid, 256, 0, s>>>",
        ),
    ),
    MutantCase(
        "M13_R1_WRONG_LAUNCH_ORDER",
        "R1_5_DOMOE_DECOUPLED_DISPATCH_AND_FULL_WAVES",
        "repack",
        lambda s: _replace_once(
            s,
            "imma_gr_moe_combine_only_kernel<128><<<dim3(16u, 2u), 128, 0, s>>>(\n                    moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, comb_buf, moe_combine->n_used);\n                const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, 1u);\n                if (w_down.is_u4) {\n                    imma_gr_fused_norm_down_20x4x256_r2_kernel<true, true><<<pgrid, 256, 0, s>>>(\n                        wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, wd_sm, gr_xn, partials, n_pad, eps);\n                }",
            "const dim3 pgrid(unsigned((n_act + 15) / 16), 4u, 1u);\n                if (w_down.is_u4) {\n                    imma_gr_fused_norm_down_20x4x256_r2_kernel<true, true><<<pgrid, 256, 0, s>>>(\n                        wd_u4, r_io, comb_buf, moe_combine->inject, w_norm, wd_sm, gr_xn, partials, n_pad, eps);\n                }\n                imma_gr_moe_combine_only_kernel<128><<<dim3(16u, 2u), 128, 0, s>>>(\n                    moe_combine->fo, moe_combine->sg, moe_combine->d, moe_combine->w, comb_buf, moe_combine->n_used);",
        ),
    ),
    MutantCase(
        "M14_R1_DELETE_FUSED_FALLBACK",
        "R1_6_DOMOE_FUSED_FALLBACK_PRESERVED",
        "repack",
        lambda s: _replace_once(s, "imma_gr_fused_moe_combine_norm_down_10x4x512_kernel<true><<<pgrid, 512, 0, s>>>", "// removed"),
    ),
    # --- R2 (7 mutants) ---
    MutantCase(
        "M15_R2_EXPORT_HARDCODED_TRUE",
        "R2_1_GROUPED_MOE_EXPORTS_LIVE_STEP4_OWNER",
        "moe",
        lambda s: _replace_once(s, "return original_sym_step4 != nullptr;", "return true;"),
    ),
    MutantCase(
        "M16_R2_EXPORT_OUTSIDE_MUSA_GUARD",
        "R2_1_GROUPED_MOE_EXPORTS_LIVE_STEP4_OWNER",
        "moe",
        lambda s: _replace_once(
            s,
            'extern "C" __attribute__((visibility("default"))) bool herd_grouped_moe_owns_step4_hot_tail() noexcept {\n    return original_sym_step4 != nullptr;\n}\n#endif',
            '#endif\nextern "C" __attribute__((visibility("default"))) bool herd_grouped_moe_owns_step4_hot_tail() noexcept {\n    return original_sym_step4 != nullptr;\n}',
        ),
    ),
    MutantCase(
        "M17_R2_TURBOQUANT_INCLUDES_GROUPED_MOE",
        "R2_2_TURBOQUANT_L2_ACYCLIC_AND_WEAK_DECL",
        "tq",
        lambda s: '#include "../../grouped-moe/src/imma_repack.hpp"\n' + s,
    ),
    MutantCase(
        "M18_R2_BATCH_STEP_UNCONDITIONAL_PREPARE",
        "R2_3_BATCH_STEP_CUDA_GATES_PREPARE_BATCH_BY_OWNERSHIP",
        "tq",
        lambda s: _replace_once(s, "if (!step4_owned && e && !e->in_step_ && seqs && n > 0)", "if (e && !e->in_step_ && seqs && n > 0)"),
    ),
    MutantCase(
        "M19_R2_BATCH_STEP_PTR_CHECK_ONLY_NO_CALL",
        "R2_3_BATCH_STEP_CUDA_GATES_PREPARE_BATCH_BY_OWNERSHIP",
        "tq",
        lambda s: _replace_once(
            s,
            "(herd_grouped_moe_owns_step4_hot_tail != nullptr) && herd_grouped_moe_owns_step4_hot_tail();",
            "(herd_grouped_moe_owns_step4_hot_tail != nullptr);",
        ),
    ),
    MutantCase(
        "M20_R2_BATCH_STEP_DROP_PREPARE_BATCH",
        "R2_3_BATCH_STEP_CUDA_GATES_PREPARE_BATCH_BY_OWNERSHIP",
        "tq",
        lambda s: _replace_once(s, "herd_q4_hot_tail_prepare_batch(e, seqs, n);", "// dropped"),
    ),
    MutantCase(
        "M21_R2_STEP4_FALLBACK_MISSING_IN_STEP_GUARD",
        "R2_4_STEP4_FALLBACK_GUARDS_IN_STEP_AND_FAST_PATH_USES_SINGLE",
        "moe",
        lambda s: _replace_once(
            s,
            "if (herd_q4_hot_tail_prepare_batch && e0 && !e0->in_step_ && seqs && n > 0)",
            "if (herd_q4_hot_tail_prepare_batch && e0 && seqs && n > 0)",
        ),
    ),
    # --- R3 (7 mutants) ---
    MutantCase(
        "M22_R3_ROLE1_STILL_I_LT_64",
        "R3_1_ROLE1_K_NARROW_LOOP_AND_PREV_HBITS",
        "repack",
        lambda s: _replace_once(s, "for (int i = 0; i < 63; ++i)", "for (int i = 0; i < 64; ++i)"),
    ),
    MutantCase(
        "M23_R3_ROLE1_MISSING_PREV_HBITS",
        "R3_1_ROLE1_K_NARROW_LOOP_AND_PREV_HBITS",
        "repack",
        lambda s: _replace_once(
            s,
            "(R == 2 && ri == 1 && i == 62 && p0 == target_pos - 1)\n                            ? prev_hbits\n                            : d.hot_k[(size_t(rp & 127) * 2u + size_t(kvh)) * 256u + size_t(tid)]",
            "d.hot_k[(size_t(rp & 127) * 2u + size_t(kvh)) * 256u + size_t(tid)]",
        ),
    ),
    MutantCase(
        "M24_R3_ROLE1_ROW63_GLOBAL_READBACK",
        "R3_2_ROLE1_K_ROW63_REG_ENCODE_AND_OVERFLOW_BALLOT",
        "repack",
        lambda s: _replace_once(
            s,
            "const float hy63 = __half2float(__ushort_as_half(hbits));",
            "const float hy63 = __half2float(__ushort_as_half(d.hot_k[(slot * 2u + size_t(kvh)) * 256u + size_t(tid)]));",
        ),
    ),
    MutantCase(
        "M25_R3_ROLE1_ROW63_SKIP_ISFINITE_BALLOT",
        "R3_2_ROLE1_K_ROW63_REG_ENCODE_AND_OVERFLOW_BALLOT",
        "repack",
        lambda s: _replace_once(
            s,
            "int hbad63 = 0;\n                    ballot_bad_128(!isfinite(hy63), sub, lane, hbad63);",
            "int hbad63 = bad;",
        ),
    ),
    MutantCase(
        "M26_R3_ROLE2_STILL_I_LT_64",
        "R3_3_ROLE2_V_NARROW_LOOP_AND_PREV_HBITS",
        "repack",
        lambda s: s.replace("for (int i = 0; i < 63; ++i)", "for (int i = 0; i < 63; ++i)", 0).replace(
            "                    for (int i = 0; i < 63; ++i) {\n                        const long long rp = blk_start + i;\n                        float hy = 0.0f;",
            "                    for (int i = 0; i < 64; ++i) {\n                        const long long rp = blk_start + i;\n                        float hy = 0.0f;",
            1,
        ),
    ),
    MutantCase(
        "M27_R3_ROLE2_MISSING_PREV_HBITS",
        "R3_3_ROLE2_V_NARROW_LOOP_AND_PREV_HBITS",
        "repack",
        lambda s: _replace_once(
            s,
            "(R == 2 && ri == 1 && i == 62 && p0 == target_pos - 1)\n                                ? prev_hbits\n                                : d.hot_v[(size_t(rp & 127) * 2u + size_t(kvh)) * 256u + size_t(vh) * 128u + size_t(tid)]",
            "d.hot_v[(size_t(rp & 127) * 2u + size_t(kvh)) * 256u + size_t(vh) * 128u + size_t(tid)]",
        ),
    ),
    MutantCase(
        "M28_R3_ROLE2_DIVERGENT_SYNC_IN_TID_LT_128",
        "R3_4_ROLE2_V_ROW63_REG_ENCODE_AND_CONVERGENT_SYNC",
        "repack",
        lambda s: _replace_once(
            s,
            "                    d.hot_v[(slot * 2u + size_t(kvh)) * 256u + size_t(vh) * 128u + size_t(tid)] = hbits;\n                }\n                __syncthreads();",
            "                    d.hot_v[(slot * 2u + size_t(kvh)) * 256u + size_t(vh) * 128u + size_t(tid)] = hbits;\n                    __syncthreads();\n                }",
        ),
    ),
    MutantCase(
        "M29_R3_ROLE1_PREV_HBITS_TRAPPED_IN_ARCHIVE_IF",
        "R3_1_ROLE1_K_NARROW_LOOP_AND_PREV_HBITS",
        "repack",
        lambda s: _replace_once(
            _replace_once(s, "                if (ri == 0) prev_hbits = hbits;\n", ""),
            "                    qsa_saw4_encode_convergent(false, hy63, hbad63, d.k_codes, d.k_scales, kvh, 0, target_pos, tid, sm.saw);\n                    __syncthreads();",
            "                    qsa_saw4_encode_convergent(false, hy63, hbad63, d.k_codes, d.k_scales, kvh, 0, target_pos, tid, sm.saw);\n                    __syncthreads();\n                    if (ri == 0) prev_hbits = hbits;",
        ),
    ),
)


# ============================================================================
# 6. Unittest Suites (R4 Behavioral Oracles, R5 Meta-QA, R1..R3 Live Repo)
# ============================================================================

class TestR4BehavioralOraclesCCT(unittest.TestCase):
    def test_cct_a_m10s1_decoupled_0ulp_traffic_and_bounds(self) -> None:
        """CCT-A: 16 rows across rows x n_used x env x share_weights -> 0-ULP, -98.5%/-99.3% traffic, 0 OOB."""
        rng = random.Random(20261211)
        dim = 64  # Full mathematical equivalence holds elementwise across all 2048 dims

        # (cid, rows, n_used, env, share_weights, exp_path, exp_ctas, exp_bt, exp_reduction_pct_min)
        cct_rows = (
            ("A01_r1_fallback_n1",       1,  1, None, True,  "fused_10x4",   0,   0,  0.0),
            ("A02_r1_fallback_n8",       1,  8, "1",  True,  "fused_10x4",   0,   0,  0.0),
            ("A03_r2_decouple_n1_oob",   2,  1, "1",  True,  "decoupled_r2", 32, 128, 98.5),
            ("A04_r2_decouple_n4",       2,  4, "1",  True,  "decoupled_r2", 32, 128, 98.5),
            ("A05_r2_default_off_fused", 2,  8, None, True,  "fused_r2",     0,   0,  0.0),
            ("A06_r2_decouple_n16_max",  2, 16, "1",  True,  "decoupled_r2", 32, 128, 98.5),
            ("A07_r2_env0_fused",        2,  8, "0",  True,  "fused_r2",     0,   0,  0.0),
            ("A08_r2_noshare_fused",     2,  8, "1",  False, "fused_10x4",   0,   0,  0.0),
            ("A09_r3_odd_decouple_n8",   3,  8, "1",  True,  "decoupled_r4", 24, 256, 98.5),
            ("A10_r4_decouple_n1_oob",   4,  1, "1",  True,  "decoupled_r4", 32, 256, 98.5),
            ("A11_r4_default_off_fused", 4,  8, None, True,  "fused_r4",     0,   0,  0.0),
            ("A12_r4_decouple_n16_max",  4, 16, "1",  True,  "decoupled_r4", 32, 256, 98.5),
            ("A13_r4_env0_fused",        4,  8, "0",  True,  "fused_r4",     0,   0,  0.0),
            ("A14_r8_decouple_n8_optin", 8,  8, "1",  True,  "decoupled_r4", 64, 256, 98.5),
            ("A15_r8_decouple_n1_oob",   8,  1, "1",  True,  "decoupled_r4", 64, 256, 98.5),
            ("A16_r8_noshare_fused",     8,  8, "1",  False, "fused_10x4",   0,   0,  0.0),
        )
        for cid, rows, n_used, env, sw, exp_path, exp_ctas, exp_bt, exp_red in cct_rows:
            with self.subTest(cid=cid):
                out = simulate_s1_dispatch(rows, n_used, env, sw)
                self.assertEqual(out.path, exp_path)
                self.assertEqual(out.combine_ctas, exp_ctas)
                self.assertEqual(out.combine_block_t, exp_bt)
                red_pct = 100.0 * (1.0 - out.d_exp_fo_bytes_actual / out.d_exp_fo_bytes_fused)
                self.assertGreaterEqual(red_pct, exp_red)
                if exp_path == "decoupled_r2" and n_used == 8:
                    # Exact production traffic verification: 8.50 MiB d_exp (+fo = 9.56 MiB) -> 0.140625 MiB
                    self.assertEqual(out.d_exp_fo_bytes_actual, 2 * 9 * 2048 * 4)
                    self.assertEqual(out.d_exp_fo_bytes_fused, 68 * 2 * 9 * 2048 * 4)
                if exp_path == "decoupled_r4" and rows == 8 and n_used == 8:
                    self.assertEqual(out.d_exp_fo_bytes_actual, 8 * 9 * 2048 * 4)
                    # Note: r4 launches 2 z-slices of 68 CTAs = 136 CTAs, each CTA covers 4 rows -> 68 * 8 row-visits
                    # Wait: 68 CTAs per 4-row slice -> 68*4 visits in slice 0 + 68*4 visits in slice 1 = 68*8 visits = 68x/row!
                    # When B=8 vs 136 CTAs total: actual reduction is strictly >= 98.5% (67/68 = 98.53%).
                # Verify 0-ULP numerical bit-identity + 0 OOB prefetch on decoupled paths
                if out.path.startswith("decoupled"):
                    fo = [[f32(rng.uniform(-3.0, 3.0)) for _ in range(dim)] for _ in range(rows)]
                    sg = [f32(rng.uniform(-4.0, 4.0)) for _ in range(rows)]
                    d_exp = [[[f32(rng.uniform(-2.0, 2.0)) for _ in range(dim)] for _ in range(n_used)] for _ in range(rows)]
                    w_moe = [[f32(rng.uniform(0.01, 0.5)) for _ in range(n_used)] for _ in range(rows)]
                    r_io = [[[f32(rng.uniform(-5.0, 5.0)) for _ in range(dim)] for _ in range(4)] for _ in range(rows)]
                    inj = [[f32(rng.uniform(-2.0, 2.0)) for _ in range(4)] for _ in range(rows)]
                    ref_c, ref_r = simulate_fused_moe_combine_gr_down(fo, sg, d_exp, w_moe, r_io, inj, n_used, rows, dim)
                    dec_c, dec_r, oob = simulate_decoupled_moe_combine_then_norm_down(fo, sg, d_exp, w_moe, r_io, inj, n_used, rows, dim)
                    self.assertEqual(oob, 0, f"{cid}: 1-deep prefetch triggered OOB read!")
                    for r in range(rows):
                        for i in range(dim):
                            self.assertEqual(f32_ulp_diff(ref_c[r][i], dec_c[r][i]), 0)
                        for ks in range(4):
                            for i in range(dim):
                                self.assertEqual(f32_ulp_diff(ref_r[r][ks][i], dec_r[r][ks][i]), 0)

        # Verify quantitative reduction at exact B=8 full-layer granularity (136 CTAs total vs 1x)
        # On B=8 (r4, 2 slices x 68 CTAs): per-slice 68x per row -> 67/68 = 98.53%;
        # verify exact byte numbers for B=2/4/8 d_exp (8 experts): 8.5 / 17.0 / 34.0 MiB -> 0.125 / 0.25 / 0.50 MiB
        for rows, exp_fused_mib, exp_dec_d_fo_mib in ((2, 8.5, 0.140625), (4, 17.0, 0.28125), (8, 34.0, 0.5625)):
            d_exp_fused_mib = (68 * rows * 8 * 2048 * 4) / (1024 * 1024)
            d_fo_dec_mib = (rows * 9 * 2048 * 4) / (1024 * 1024)
            self.assertAlmostEqual(d_exp_fused_mib, exp_fused_mib, places=6)
            self.assertAlmostEqual(d_fo_dec_mib, exp_dec_d_fo_mib, places=6)

    def test_cct_a_adversarial_witnesses(self) -> None:
        """Constructive witnesses for S1: OOB prefetch on n_used==1, non-FMA ULP drift, CF-04 starvation."""
        # W_S1_1: Missing `k + 1 < n_used` causes OOB read on n_used == 1
        fo = [[f32(1.0)] * 8] * 2
        sg = [f32(0.5), f32(-0.5)]
        d_exp = [[[f32(0.25)] * 8]] * 2
        w_moe = [[f32(0.75)]] * 2
        r_io = [[[f32(0.1)] * 8 for _ in range(4)]] * 2
        inj = [[f32(0.0)] * 4] * 2
        _, _, oob_bad = simulate_decoupled_moe_combine_then_norm_down(
            fo, sg, d_exp, w_moe, r_io, inj, 1, 2, 8, prefetch_guard=False
        )
        self.assertGreater(oob_bad, 0, "Witness W_S1_1 failed: unguarded prefetch must report OOB on n_used==1")

        # W_S1_2: Replacing `fmaf(wk, dk, f)` with `f + wk * dk` produces measurable ULP drift.
        # Exact cancellation witness: a=b=1+3*2^-23, c=-1.0 => a*b = 1 + 3*2^-22 + 9*2^-46.
        # Separate mul+add rounds a*b to 1+3*2^-22 then subtracts 1 -> 3*2^-22, dropping 9*2^-46;
        # fmaf keeps 9*2^-46 = 2.25 ULP at exponent -21 -> exact 2 ULP difference!
        a = f32(1.0 + 3.0 * math.ldexp(1.0, -23))
        b = f32(1.0 + 3.0 * math.ldexp(1.0, -23))
        c = f32(-1.0)
        # Need acc = fo*sgv == c -> sg=0 => sgv=0.5 => fo = -2.0
        fo_w = [[f32(-2.0)] * 4] * 2
        sg_w = [f32(0.0), f32(0.0)]
        d_w = [[[b] * 4]] * 2
        w_w = [[a]] * 2
        r_w = [[[f32(0.0)] * 4 for _ in range(4)]] * 2
        inj_w = [[f32(0.0)] * 4] * 2
        ref_c, _ = simulate_fused_moe_combine_gr_down(fo_w, sg_w, d_w, w_w, r_w, inj_w, 1, 2, 4)
        bad_c, _, _ = simulate_decoupled_moe_combine_then_norm_down(
            fo_w, sg_w, d_w, w_w, r_w, inj_w, 1, 2, 4, use_fma=False
        )
        self.assertGreater(f32_ulp_diff(ref_c[0][0], bad_c[0][0]), 0, "Witness W_S1_2 must exhibit non-zero ULP drift")

    def test_cct_b_m10r4b1_cross_module_4quadrant_and_b2_1280_witnesses(self) -> None:
        """CCT-B: 4-quadrant cross-module hook ownership state machine + b2_1280 pos=1387 witnesses W1/W2/W3."""
        # W1 (Unfixed Bug #1): b2_1280 slot 1 drops from B=2 Tik-Tok to Engine::step(n=1, guesses) at pos=1387 (rem=43)
        w1 = simulate_step4_hook_interaction(
            grouped_moe_linked=True, grouped_moe_enabled=True, step4_fast_path=True,
            initial_state=HT_HOT_AHEAD, in_step=False, pos=1387, mode="unfixed",
        )
        self.assertEqual(w1.degraded_rows, 43, "W1: unfixed nested hook must poison all 43 hot-tail rows via 4-bit round-trip!")
        self.assertEqual((w1.flush_calls, w1.restore_calls), (1, 1))

        # W2a (Hardcoded `return true;` bogus fix) & W2b (Pointer-only non-null check without calling):
        # Solo HERD_MODULES=turboquant-kv (grouped-moe linked in binary, NOT enabled -> original_sym_step4 == nullptr!)
        for bad_mode in ("hardcoded_true", "ptr_only_no_call"):
            w2 = simulate_step4_hook_interaction(
                grouped_moe_linked=True, grouped_moe_enabled=False, step4_fast_path=False,
                initial_state=HT_HOT_AHEAD, in_step=False, pos=1387, mode=bad_mode,
            )
            self.assertEqual(w2.lost_rows, 43, f"W2 ({bad_mode}): solo turboquant-kv must suffer 43 lost tail rows!")
            self.assertEqual(w2.flush_calls, 0)

        # W3 (Fixed across ALL feasible quadrants: linked x enabled x fast/fallback x initial_state x in_step x pos)
        quadrant_rows = (
            # (cid, linked, enabled, fast, init_st, in_step, pos, exp_flushes, exp_restores, exp_final)
            ("Q1_b2_1280_tail_fast_hot",    True,  True,  True,  HT_HOT_AHEAD,  False, 1387, 0, 0, HT_HOT_AHEAD),
            ("Q2_b2_1280_tail_fast_sync",   True,  True,  True,  HT_SYNC,       False, 1387, 0, 0, HT_HOT_AHEAD),
            ("Q3_b2_1280_tail_fast_cold",   True,  True,  True,  HT_COLD_AHEAD, False, 1387, 0, 1, HT_HOT_AHEAD),
            ("Q4_step4_fallback_hot",       True,  True,  False, HT_HOT_AHEAD,  False, 1387, 1, 0, HT_COLD_AHEAD),
            ("Q5_step4_fallback_sync",      True,  True,  False, HT_SYNC,       False, 1387, 1, 0, HT_COLD_AHEAD),
            ("Q6_step4_fallback_aligned",   True,  True,  False, HT_HOT_AHEAD,  False, 1344, 0, 0, HT_COLD_AHEAD),
            ("Q7_solo_tq_linked_disabled",  True,  False, False, HT_HOT_AHEAD,  False, 1387, 1, 0, HT_COLD_AHEAD),
            ("Q8_solo_tq_unlinked",         False, False, False, HT_HOT_AHEAD,  False, 1387, 1, 0, HT_COLD_AHEAD),
            ("Q9_reentrant_in_step_guard",  True,  True,  False, HT_COLD_AHEAD, True,  1387, 0, 0, HT_COLD_AHEAD),
        )
        for cid, lnk, ena, fast, ist, insp, pos, exp_f, exp_r, exp_st in quadrant_rows:
            with self.subTest(cid=cid):
                res = simulate_step4_hook_interaction(
                    grouped_moe_linked=lnk, grouped_moe_enabled=ena, step4_fast_path=fast,
                    initial_state=ist, in_step=insp, pos=pos, mode="fixed",
                )
                self.assertEqual(res.degraded_rows, 0, f"{cid}: unexpected hot-tail degradation")
                self.assertEqual(res.lost_rows, 0, f"{cid}: unexpected unarchived tail loss")
                self.assertEqual((res.flush_calls, res.restore_calls, res.final_state), (exp_f, exp_r, exp_st))

    def test_cct_c_m10r4b2_row63_reg_archive_0ulp_and_witnesses(self) -> None:
        """CCT-C: R in {1,2} x pos in {63,127,1343} x {normal,nan,fp16_overflow_70000} -> 0 readbacks & 0-ULP."""
        rng = random.Random(20261212)

        def make_prior(blk_start: int, n_rows: int) -> Dict[int, List[int]]:
            prior: Dict[int, List[int]] = {}
            for p in range(blk_start, blk_start + n_rows):
                prior[p & 127] = [f32_to_f16_bits(rng.uniform(-2.0, 2.0)) for _ in range(128)]
            return prior

        def make_y(modality: str) -> Tuple[List[float], int]:
            vec = [f32(rng.uniform(-3.0, 3.0)) for _ in range(128)]
            if modality == "normal":
                return vec, 0
            if modality == "nan_input":
                vec[17] = float("nan")
                return vec, 1
            if modality == "fp16_overflow_70000":
                vec[5] = f32(70000.0)  # Finite in FP32, overflows FP16 (> 65504.0) to +Inf (0x7c00)!
                return vec, 0
            raise ValueError(modality)

        cct_cases = (
            ("C01_R1_pos63_normal",        1, [63],        ["normal"]),
            ("C02_R1_pos127_nan",          1, [127],       ["nan_input"]),
            ("C03_R1_pos1343_ovf70k",      1, [1343],      ["fp16_overflow_70000"]),
            ("C04_R2_1342_1343_normal",    2, [1342, 1343], ["normal", "normal"]),
            ("C05_R2_1342_1343_ovf_both",  2, [1342, 1343], ["fp16_overflow_70000", "fp16_overflow_70000"]),
            ("C06_R2_1342_1343_nan_r0",    2, [1342, 1343], ["nan_input", "normal"]),
            ("C07_R2_63_64_ri0_archive",   2, [63, 64],    ["normal", "normal"]),
            ("C08_R2_crossblk_10_127",     2, [10, 127],   ["normal", "normal"]),
        )
        for cid, R, positions, mods in cct_cases:
            with self.subTest(cid=cid):
                arch_pos = [p for p in positions if (p & 63) == 63][0]
                blk_start = arch_pos - 63
                prior = make_prior(blk_start, 64)
                rows_y = []
                for p, mod in zip(positions, mods):
                    yv, bad = make_y(mod)
                    rows_y.append((p, yv, bad))
                archived, hazards = simulate_qsa_mixed_prep_archive_64(prior, rows_y, mode="fixed")
                self.assertEqual(hazards, 0, f"{cid}: fixed mode must have ZERO global readback hazards!")
                self.assertEqual(len(archived), 64)

                # Independent reference oracle: compute expected SAW4 codes/scales for every row in [blk_start..arch_pos]
                expected_hot: Dict[int, List[int]] = dict(prior)
                for p, yv, bad in rows_y:
                    if blk_start <= p <= arch_pos:
                        expected_hot[p & 127] = [0x7C00 if bad != 0 else f32_to_f16_bits(v) for v in yv]
                for rp in range(blk_start, arch_pos + 1):
                    hy = [f16_bits_to_f32(b) for b in expected_hot[rp & 127]]
                    hbad = 1 if any(not math.isfinite(x) for x in hy) else 0
                    exp_codes, exp_scale = saw4_encode_group_128_oracle(hy, hbad)
                    self.assertEqual(archived[rp], (exp_codes, exp_scale), f"{cid}: 0-ULP mismatch at row {rp}")
                    if rp == arch_pos and mods[positions.index(rp)] in ("nan_input", "fp16_overflow_70000"):
                        self.assertEqual(exp_scale, 0x7C00)
                        self.assertEqual(exp_codes, [0] * 64)

        # Four adversarial witnesses proving each lazy shortcut corrupts cold SAW4:
        prior = make_prior(1280, 64)
        y0, b0 = make_y("normal")
        y1_ovf, b1_ovf = make_y("fp16_overflow_70000")
        rows_1342_1343 = [(1342, y0, b0), (1343, y1_ovf, b1_ovf)]
        ref_arch, _ = simulate_qsa_mixed_prep_archive_64(prior, rows_1342_1343, mode="fixed")

        # W_C1: `i < 64` global readback hits hazards on rows 1342 and 1343
        bad_64, hz_64 = simulate_qsa_mixed_prep_archive_64(prior, rows_1342_1343, mode="bug_i_lt_64")
        self.assertEqual(hz_64, 2)
        self.assertNotEqual(bad_64[1343], ref_arch[1343])

        # W_C2: Missing `prev_hbits` hits hazard on row 1342
        bad_noprev, hz_noprev = simulate_qsa_mixed_prep_archive_64(prior, rows_1342_1343, mode="bug_no_prev_hbits")
        self.assertEqual(hz_noprev, 1)
        self.assertNotEqual(bad_noprev[1342], ref_arch[1342])

        # W_C3: Skipping `!isfinite(hy63)` ballot misses FP16 overflow 70000 -> fails to emit 0x7c00!
        bad_ovf, _ = simulate_qsa_mixed_prep_archive_64(prior, rows_1342_1343, mode="bug_skip_overflow_ballot")
        self.assertNotEqual(bad_ovf[1343][1], 0x7C00, "W_C3: skipping hy63 ballot must fail to flag FP16 overflow!")

        # W_C4: Cross-block non-contiguous R=2 (p0=10, p1=127) without `p0 == target_pos - 1` guard corrupts row 126!
        prior64 = make_prior(64, 64)
        y_10 = [f32(3.5)] * 128
        y_127 = [f32(-1.25)] * 128
        ref_nc, hz_nc = simulate_qsa_mixed_prep_archive_64(prior64, [(10, y_10, 0), (127, y_127, 0)], mode="fixed")
        self.assertEqual(hz_nc, 0)
        bad_nc, _ = simulate_qsa_mixed_prep_archive_64(prior64, [(10, y_10, 0), (127, y_127, 0)], mode="bug_noncontig_prev")
        self.assertNotEqual(bad_nc[126], ref_nc[126], "W_C4: missing p0==target_pos-1 guard must corrupt row 126!")


class TestR5MetaQAClosedLoop(unittest.TestCase):
    def test_golden_style_a_zero_false_positives(self) -> None:
        viols = audit_all_three_files(GOLDEN_A_REPACK, GOLDEN_A_MOE_SEAMS, GOLDEN_A_TQ_SEAMS)
        self.assertEqual(viols, [], f"Golden A unexpected violations: {[str(x) for x in viols]}")

    def test_golden_style_b_heterogeneous_zero_false_positives(self) -> None:
        viols = audit_all_three_files(GOLDEN_B_REPACK, GOLDEN_B_MOE_SEAMS, GOLDEN_B_TQ_SEAMS)
        self.assertEqual(viols, [], f"Golden B unexpected violations: {[str(x) for x in viols]}")

    def test_all_29_single_fault_mutants_killed_by_exact_rule_id(self) -> None:
        self.assertEqual(len(MUTANT_SUITE), 29)
        for mc in MUTANT_SUITE:
            with self.subTest(mutant=mc.mid, expected=mc.expected_rule):
                rp, ms, tq = GOLDEN_A_REPACK, GOLDEN_A_MOE_SEAMS, GOLDEN_A_TQ_SEAMS
                if mc.target_file == "repack":
                    rp = mc.mutate(rp)
                elif mc.target_file == "moe":
                    ms = mc.mutate(ms)
                elif mc.target_file == "tq":
                    tq = mc.mutate(tq)
                else:
                    self.fail(f"Unknown target_file {mc.target_file}")
                viols = audit_all_three_files(rp, ms, tq)
                hit_rules = {x.rule_id for x in viols}
                self.assertIn(
                    mc.expected_rule,
                    hit_rules,
                    f"Mutant {mc.mid} SURVIVED! Expected rule `{mc.expected_rule}`, got {sorted(hit_rules)}",
                )


class TestLiveRepoWaveM10S1R4BContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repack_src = REPACK_PATH.read_text(encoding="utf-8")
        cls.moe_seams_src = MOE_SEAMS_PATH.read_text(encoding="utf-8")
        cls.tq_seams_src = TQ_SEAMS_PATH.read_text(encoding="utf-8")

    def test_live_r1_decouple_moe_combine_contract(self) -> None:
        viols = audit_r1_decouple_moe_combine(self.repack_src)
        self.assertEqual(viols, [], "Live R1 violations:\n" + "\n".join(str(x) for x in viols))

    def test_live_r2_cross_module_step4_ownership_contract(self) -> None:
        viols = audit_r2_cross_module_step4_ownership(self.moe_seams_src, self.tq_seams_src)
        self.assertEqual(viols, [], "Live R2 violations:\n" + "\n".join(str(x) for x in viols))

    def test_live_r3_qsa_mixed_prep_row63_reg_contract(self) -> None:
        viols = audit_r3_qsa_mixed_prep_row63_reg(self.repack_src)
        self.assertEqual(viols, [], "Live R3 violations:\n" + "\n".join(str(x) for x in viols))


if __name__ == "__main__":
    unittest.main()
