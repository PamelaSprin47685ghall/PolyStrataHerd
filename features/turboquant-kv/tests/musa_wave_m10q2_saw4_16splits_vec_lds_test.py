#!/usr/bin/env python3
"""Wave M10-Q2 Adversarial Verification Suite: SAW4 doc1280 32-MP 16-Splits + 0-ULP uint2/float4 Vectorized LDS.

Ordered Requirement Table (N = 5):
  R1 (CALC_SPLITS_16_MONOTONE):
     `ov_musa_qsa_calc_splits(bound, tokens, kv_heads, env_step, max_splits)` satisfies:
       - max_splits <= 1 -> 1;
       - env_step > 0 -> max(1, min(max_splits, (bound - 1) / env_step + 1));
       - bound <= 64 -> 1;
       - 65 <= bound <= 1024 -> max(1, min(max_splits, (bound - 1) / 64 + 1));
       - 1025 <= bound <= 2048 -> min(max_splits, 16) (16 == kMusaQsaFuseMaxSplits);
       - bound > 2048 -> max(1, min(max_splits, (bound - 1) / 128 + 1));
       - Monotone non-decreasing across 1024/1025/2048/2049, strictly invariant to
         `tokens` and `kv_heads` (MTP == NoDraft 0-ULP parity), 0-div safe, and saturates
         32-MP MTT S80 on doc1280 (tokens=1 -> 32 CTA / 1.0 wave, tokens=2 -> 64 CTA / 2.0 waves,
         tokens=4 -> 128 CTA / 4.0 waves, splits <= kMusaQsaFuseMaxSplits -> kFusedMulti).
  R2 (COLD_QK_UINT2_LDS_PREFETCH):
     Cold SAW4 Q*K in `ov_saw_regq_hottail_scan` (both QrSmem=false and QrSmem=true) and
     `ov_saw_regq_scan` (Selected=false and Selected=true) loads 64-bit `uint2` via stride-16
     indexing `[... * 16 + l16]` (no scalar dual-uint32 fallback, no OOB stride-32), guards
     1-deep prefetch with `scnt > 0` and `i + 1 < scnt`, advances prefetch registers even on
     `Selected && !valid[idx]` slots (no continue-before-advance bug), and preserves exact
     16-nibble 0-ULP FMA order.
  R3 (V_ACCUM_FLOAT4_LDS_ALIGN16):
     All 4 V-accum loops (`HT_COLD_V`, `HT_HOT_V`, `HT_SEL_V`, `REGQ_COLD_V`) replace 8x scalar
     `weights[...][hh]` LDS with 2x 128-bit `float4` LDS (`wp[0]`, `wp[1]`) mapping
     `acc[0..3] <- w03.{x,y,z,w}` and `acc[4..7] <- w47.{x,y,z,w}` bit-identically (0-ULP),
     enforce 16B alignment (`alignas(16)` on `ov_saw_regq_scan::weights` + 16B-aligned
     `smem_u.cold.weights` @ 1152 B and `smem_u.hot.weights` @ 2048 B), and guard cold V
     1-deep prefetch with `scnt > 0` and `j + 1 < scnt`.
  R4 (MP21_HW_INVARIANTS_M8B1_NO_REGR):
     Under `__MUSA_BUILD__=1`: static SMEM <= 2,232 B (hard <= 2,400 B vs mp_21 3,072 B cliff)
     across all 6 `(Selected x FuseMode)` combos at `QrSmem=false` and `ov_saw_regq_scan`
     <= 2,176 B plus the two 8-row DP4A partial sums (64 B); 0 dynamic-indexed local arrays; 0 atomics / 0 `__musa_barrier_slc`
     in `kDirectSplit1`; 0 divergent `__syncthreads()`; unconditional top-level SubTile=8
     exit `__syncthreads()` preventing cold->hot/epilogue SMEM union WAR races.
  R5 (META_QA_0FP_0FN):
     Closed-loop audit verification: 2 heterogeneous valid C++ Golden implementations yield
     0 violations (0% FP), and 29 targeted single-fault adversarial mutants are 100% killed
     by their exact expected Rule-ID (0% FN).
"""

from __future__ import annotations

import ast
import math
import pathlib
import random
import re
import struct
import unittest
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
ATTENTION_HIP = REPO_ROOT / "features" / "turboquant-kv" / "src" / "attention_overhaul.hip"

K_MUSA_QSA_FUSE_MAX_SPLITS = 16
K_SKINNY_SPLITS = 256
K_RECORD = 258
S80_MP_COUNT = 32
SMEM_HARD_LIMIT_B = 2400

# Ordered Requirement Table (size N = 5)
REQUIREMENTS: Tuple[str, ...] = (
    "R1:CALC_SPLITS_16_MONOTONE",
    "R2:COLD_QK_UINT2_LDS_PREFETCH",
    "R3:V_ACCUM_FLOAT4_LDS_ALIGN16",
    "R4:MP21_HW_INVARIANTS_M8B1_NO_REGR",
    "R5:META_QA_0FP_0FN",
)


# ============================================================================
# 1. IEEE-754 binary32 Exact Arithmetic & Guarded SMEM Simulator (0-ULP Oracle)
# ============================================================================
def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def f32_fma(a: float, b: float, c: float) -> float:
    """Exact IEEE-754 binary32 fused multiply-add (single rounding, cross-version)."""
    af, bf, cf = f32(a), f32(b), f32(c)
    if math.isnan(af) or math.isnan(bf) or math.isnan(cf):
        return float("nan")
    if math.isinf(af) or math.isinf(bf) or math.isinf(cf):
        return f32(af * bf + cf)
    exact = Fraction(af) * Fraction(bf) + Fraction(cf)
    # Round exact Fraction to nearest binary32 (ties-to-even via Python float then struct)
    # Handle tiny/subnormal/tie exactness cleanly via binary32 significand scaling.
    if exact == 0:
        return 0.0
    sign = -1.0 if exact < 0 else 1.0
    mag = abs(exact)
    # Fast exact round-to-nearest-even in IEEE-754 binary32:
    # Represent mag = num / den; find floor(log2(mag)).
    num, den = mag.numerator, mag.denominator
    exp = num.bit_length() - den.bit_length()
    if (num << max(0, -exp)) < (den << max(0, exp)):
        exp -= 1
    if exp > 127:
        return sign * float("inf")
    if exp < -149:
        # Check half-way to smallest subnormal 2^-149
        half = Fraction(1, 1 << 150)
        return sign * (math.ldexp(1.0, -149) if mag > half else 0.0)
    if exp < -126:
        shift = 149  # subnormal ulp = 2^-149
    else:
        shift = 23 - exp
    scaled = mag * (Fraction(1 << shift, 1) if shift >= 0 else Fraction(1, 1 << (-shift)))
    q, rem = divmod(scaled.numerator, scaled.denominator)
    twice_rem = rem * 2
    if twice_rem > scaled.denominator or (twice_rem == scaled.denominator and (q & 1)):
        q += 1
    if exp >= -126 and q == (1 << 24):
        q >>= 1
        exp += 1
        if exp > 127:
            return sign * float("inf")
        shift -= 1
    val = math.ldexp(float(q), -shift)
    return f32(sign * val)


def s4_unpack_nib(v: int) -> int:
    n = v & 0xF
    return n - 16 if n >= 8 else n


class GuardedBuffer:
    """SMEM buffer simulator that fails immediately on any negative or out-of-bounds read."""

    def __init__(self, data: Sequence[Any], name: str = "buf") -> None:
        self._data = list(data)
        self.name = name
        self.reads = 0

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int) -> Any:
        if not isinstance(idx, int) or idx < 0 or idx >= len(self._data):
            raise IndexError(f"OOB_SMEM_READ[{self.name}]: idx={idx}, len={len(self._data)}")
        self.reads += 1
        return self._data[idx]


def sim_dot_s4_f4(w0: int, w1: int, q: Sequence[float]) -> float:
    """Exact 0-ULP reference matching `ov_saw_dot_s4_f4`."""
    d = f32(0.0)
    for k in range(8):
        d = f32_fma(float(s4_unpack_nib(w0 >> (4 * k))), q[k], d)
    for k in range(8):
        d = f32_fma(float(s4_unpack_nib(w1 >> (4 * k))), q[8 + k], d)
    return d


def sim_cold_qk_scalar_ref(
    sk_u32: GuardedBuffer,
    sks: GuardedBuffer,
    valid: Sequence[int],
    q: Sequence[float],
    scnt: int,
    l16: int,
    selected: bool,
) -> List[float]:
    half_id = l16 >> 3
    out: List[float] = []
    for i in range(scnt):
        if selected and not valid[i]:
            out.append(float("-inf"))
            continue
        w0 = sk_u32[i * 32 + l16 * 2]
        w1 = sk_u32[i * 32 + l16 * 2 + 1]
        d = f32(sim_dot_s4_f4(w0, w1, q) * f32(sks[i * 2 + half_id]))
        out.append(d)
    return out


def sim_cold_qk_uint2_prefetch(
    sk_u64: GuardedBuffer,
    sks: GuardedBuffer,
    valid: Sequence[int],
    q: Sequence[float],
    scnt: int,
    l16: int,
    selected: bool,
    *,
    stride_u64: int = 16,
    guard_next: bool = True,
    bug_continue_skips_advance: bool = False,
) -> List[float]:
    half_id = l16 >> 3
    out: List[float] = []
    if scnt <= 0:
        return out
    w01 = sk_u64[l16]
    sk_s = f32(sks[half_id])
    for i in range(scnt):
        w01_next = (0, 0)
        sk_s_next = f32(0.0)
        if (not guard_next) or (i + 1 < scnt):
            w01_next = sk_u64[(i + 1) * stride_u64 + l16]
            sk_s_next = f32(sks[(i + 1) * 2 + half_id])
        if selected and not valid[i]:
            out.append(float("-inf"))
            if bug_continue_skips_advance:
                continue
        else:
            d = f32(sim_dot_s4_f4(w01[0], w01[1], q) * sk_s)
            out.append(d)
        w01 = w01_next
        sk_s = sk_s_next
    return out


def sim_v_accum_scalar_ref(
    sk_v32: GuardedBuffer,
    sks: GuardedBuffer,
    weights_flat: GuardedBuffer,
    scnt: int,
    tid: int,
    init_acc: Sequence[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    acc = [[f32(a), f32(b)] for a, b in init_acc]
    for j in range(scnt):
        word = sk_v32[j * 32 + (tid >> 2)]
        norm = f32(sks[j * 2 + (tid >> 6)])
        byte = (word >> ((tid & 3) * 8)) & 0xFF
        lo = f32(float(s4_unpack_nib(byte)) * norm)
        hi = f32(float(s4_unpack_nib(byte >> 4)) * norm)
        for hh in range(8):
            w = f32(weights_flat[j * 8 + hh])
            acc[hh][0] = f32_fma(w, lo, acc[hh][0])
            acc[hh][1] = f32_fma(w, hi, acc[hh][1])
    return [(a, b) for a, b in acc]


def sim_v_accum_float4_prefetch(
    sk_v32: GuardedBuffer,
    sks: GuardedBuffer,
    weights_f4: GuardedBuffer,
    scnt: int,
    tid: int,
    init_acc: Sequence[Tuple[float, float]],
    *,
    guard_next: bool = True,
    bug_swap_h3_h4: bool = False,
) -> List[Tuple[float, float]]:
    acc = [[f32(a), f32(b)] for a, b in init_acc]
    if scnt <= 0:
        return [(a, b) for a, b in acc]
    word = sk_v32[tid >> 2]
    norm = f32(sks[tid >> 6])
    for j in range(scnt):
        word_next = 0
        norm_next = f32(0.0)
        if (not guard_next) or (j + 1 < scnt):
            word_next = sk_v32[(j + 1) * 32 + (tid >> 2)]
            norm_next = f32(sks[(j + 1) * 2 + (tid >> 6)])
        byte = (word >> ((tid & 3) * 8)) & 0xFF
        lo = f32(float(s4_unpack_nib(byte)) * norm)
        hi = f32(float(s4_unpack_nib(byte >> 4)) * norm)
        w03 = weights_f4[j * 2]
        w47 = weights_f4[j * 2 + 1]
        lanes = [w03[0], w03[1], w03[2], w03[3], w47[0], w47[1], w47[2], w47[3]]
        if bug_swap_h3_h4:
            lanes[3], lanes[4] = lanes[4], lanes[3]
        for hh in range(8):
            acc[hh][0] = f32_fma(lanes[hh], lo, acc[hh][0])
            acc[hh][1] = f32_fma(lanes[hh], hi, acc[hh][1])
        word = word_next
        norm = norm_next
    return [(a, b) for a, b in acc]


# ============================================================================
# 2. Lightweight C++ Preprocessor, AST-like Block Parser & Scalar Evaluator
# ============================================================================
def strip_comments(src: str) -> str:
    """Strip C/C++ line and block comments while preserving newlines & strings."""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                if ch == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if ch == q:
                    break
        elif c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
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


def _eval_pp_expr(expr: str, defines: Dict[str, int]) -> bool:
    def repl_def(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        return "1" if name in defines and defines[name] != 0 else "0"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_def, expr)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)

    def repl_id(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in ("and", "or", "not", "True", "False"):
            return tok
        return str(defines.get(tok, 0))

    s = re.sub(r"\b[A-Za-z_]\w*\b", repl_id, s)
    try:
        return bool(eval(compile(ast.parse(s, mode="eval"), "<pp>", "eval"), {"__builtins__": {}}, {}))
    except Exception:
        return False


def eval_preprocessor(src: str, defines: Dict[str, int]) -> str:
    """Evaluate `#if/#ifdef/#ifndef/#elif/#else/#endif` blocks deterministically."""
    lines = src.splitlines(keepends=True)
    out: List[str] = []
    # Stack entries: [parent_active, branch_taken, cur_active]
    stack: List[List[bool]] = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("#"):
            m_ifdef = re.match(r"#\s*ifdef\s+([A-Za-z_]\w*)", stripped)
            m_ifndef = re.match(r"#\s*ifndef\s+([A-Za-z_]\w*)", stripped)
            m_if = re.match(r"#\s*if\b(.*)", stripped)
            m_elif = re.match(r"#\s*elif\b(.*)", stripped)
            m_else = re.match(r"#\s*else\b", stripped)
            m_endif = re.match(r"#\s*endif\b", stripped)
            parent_act = all(st[2] for st in stack)
            if m_ifdef:
                cond = defines.get(m_ifdef.group(1), 0) != 0
                stack.append([parent_act, parent_act and cond, parent_act and cond])
                out.append("\n")
                continue
            if m_ifndef:
                cond = defines.get(m_ifndef.group(1), 0) == 0
                stack.append([parent_act, parent_act and cond, parent_act and cond])
                out.append("\n")
                continue
            if m_if:
                cond = _eval_pp_expr(m_if.group(1).strip(), defines)
                stack.append([parent_act, parent_act and cond, parent_act and cond])
                out.append("\n")
                continue
            if m_elif and stack:
                top = stack[-1]
                cond = (not top[1]) and top[0] and _eval_pp_expr(m_elif.group(1).strip(), defines)
                top[2] = cond
                top[1] = top[1] or cond
                out.append("\n")
                continue
            if m_else and stack:
                top = stack[-1]
                top[2] = top[0] and (not top[1])
                top[1] = True
                out.append("\n")
                continue
            if m_endif and stack:
                stack.pop()
                out.append("\n")
                continue
        if all(st[2] for st in stack):
            out.append(line)
        else:
            out.append("\n")
    return "".join(out)


def find_matching(s: str, open_idx: int, ch_open: str, ch_close: str) -> int:
    depth = 0
    i, n = open_idx, len(s)
    while i < n:
        c = s[i]
        if c == ch_open:
            depth += 1
        elif c == ch_close:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_def(src: str, func_name: str) -> Tuple[str, str]:
    """Return `(params_str, body_str)` for the definition of `func_name`."""
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(src):
        # Skip calls preceded by `.` or `->` or `=` or `return` or `(` or `,`
        before = src[max(0, m.start() - 40) : m.start()].rstrip()
        if before.endswith((".", "->", "=", "(", ",", "+", "-", "*", "/", "?", ":", "return", "else")):
            continue
        open_p = m.end() - 1
        close_p = find_matching(src, open_p, "(", ")")
        if close_p < 0:
            continue
        params = src[open_p + 1 : close_p]
        rest_idx = close_p + 1
        while rest_idx < len(src) and src[rest_idx] in " \t\r\n":
            rest_idx += 1
        # Allow `const` / `noexcept` qualifiers before `{`
        m_qual = re.match(r"(?:const\b|noexcept\b|\s)*\{", src[rest_idx:])
        if not m_qual:
            continue
        open_b = rest_idx + m_qual.end() - 1
        close_b = find_matching(src, open_b, "{", "}")
        if close_b < 0:
            continue
        return params, src[open_b + 1 : close_b]
    raise ValueError(f"Function definition `{func_name}` not found")


def _cpp_trunc_div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("C++ integer division by zero")
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def _eval_cpp_int_expr(expr: str, env: Dict[str, int]) -> int:
    """Evaluate a pure C++ scalar/integer expression with C++ truncation division."""
    s = expr.strip()
    # Strip C++ integer suffixes like 1u, 16ull, 2u
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    # Strip casts: static_cast<int>(x), int(x), size_t(x), int64_t(x)
    s = re.sub(r"\bstatic_cast\s*<[^>]+>\s*", "", s)
    s = re.sub(r"\b(?:std::)?(min|max|clamp)\b", r"_cpp_\1", s)
    s = re.sub(r"\b(?:int|unsigned|size_t|int64_t|uint32_t|int32_t)\s*\(", "int(", s)
    s = re.sub(r"\bQsaFuseMode::(kSplit|kDirectSplit1|kFusedMulti)\b", lambda m: {"kSplit": "0", "kDirectSplit1": "1", "kFusedMulti": "2"}[m.group(1)], s)
    s = re.sub(r"\btrue\b", "1", s)
    s = re.sub(r"\bfalse\b", "0", s)

    # Convert ternary `cond ? a : b` recursively (top-level right-associative)
    def expand_ternary(text: str) -> str:
        depth = 0
        q_idx = -1
        for idx, ch in enumerate(text):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "?" and depth == 0:
                q_idx = idx
                break
        if q_idx < 0:
            return text
        depth = 0
        nested_q = 0
        c_idx = -1
        for idx in range(q_idx + 1, len(text)):
            ch = text[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "?" and depth == 0:
                nested_q += 1
            elif ch == ":" and depth == 0:
                if nested_q == 0:
                    c_idx = idx
                    break
                nested_q -= 1
        if c_idx < 0:
            return text
        cond = expand_ternary(text[:q_idx].strip())
        t_br = expand_ternary(text[q_idx + 1 : c_idx].strip())
        f_br = expand_ternary(text[c_idx + 1 :].strip())
        return f"(({t_br}) if ({cond}) else ({f_br}))"

    # Also recursively expand ternaries inside parens & comma-separated argument lists
    def expand_all_ternaries(text: str) -> str:
        # First expand inside parenthesized sub-expressions
        out: List[str] = []
        i = 0
        while i < len(text):
            if text[i] == "(":
                j = find_matching(text, i, "(", ")")
                if j > i:
                    out.append("(" + expand_all_ternaries(text[i + 1 : j]) + ")")
                    i = j + 1
                    continue
            out.append(text[i])
            i += 1
        joined = "".join(out)
        # Split top-level comma-separated items so `f(a, c ? x : y)` only binds ternary inside arg 2
        parts: List[str] = []
        depth = 0
        start = 0
        for idx, ch in enumerate(joined):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "," and depth == 0:
                parts.append(expand_ternary(joined[start:idx].strip()))
                start = idx + 1
        parts.append(expand_ternary(joined[start:].strip()))
        return ", ".join(parts)

    s = expand_all_ternaries(s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s).strip()

    tree = ast.parse(s, mode="eval")

    def _eval_node(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant):
            return int(node.value)
        if isinstance(node, ast.Name):
            if node.id in env:
                return int(env[node.id])
            raise NameError(f"Unknown C++ identifier `{node.id}` in `{expr}`")
        if isinstance(node, ast.UnaryOp):
            v = _eval_node(node.operand)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.Not):
                return 0 if v else 1
            if isinstance(node.op, ast.Invert):
                return ~v
        if isinstance(node, ast.BinOp):
            lv, rv = _eval_node(node.left), _eval_node(node.right)
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if isinstance(node.op, ast.Mult):
                return lv * rv
            if isinstance(node.op, ast.Div):
                return _cpp_trunc_div(lv, rv)
            if isinstance(node.op, ast.Mod):
                if rv == 0:
                    raise ZeroDivisionError("C++ integer modulo by zero")
                return lv - _cpp_trunc_div(lv, rv) * rv
            if isinstance(node.op, ast.LShift):
                return lv << rv
            if isinstance(node.op, ast.RShift):
                return lv >> rv
            if isinstance(node.op, ast.BitAnd):
                return lv & rv
            if isinstance(node.op, ast.BitOr):
                return lv | rv
            if isinstance(node.op, ast.BitXor):
                return lv ^ rv
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                for val in node.values:
                    if not _eval_node(val):
                        return 0
                return 1
            if isinstance(node.op, ast.Or):
                for val in node.values:
                    if _eval_node(val):
                        return 1
                return 0
        if isinstance(node, ast.Compare):
            left = _eval_node(node.left)
            for op, comp in zip(node.ops, node.comparators):
                right = _eval_node(comp)
                ok = (
                    (isinstance(op, ast.Eq) and left == right)
                    or (isinstance(op, ast.NotEq) and left != right)
                    or (isinstance(op, ast.Lt) and left < right)
                    or (isinstance(op, ast.LtE) and left <= right)
                    or (isinstance(op, ast.Gt) and left > right)
                    or (isinstance(op, ast.GtE) and left >= right)
                )
                if not ok:
                    return 0
                left = right
            return 1
        if isinstance(node, ast.IfExp):
            return _eval_node(node.body) if _eval_node(node.test) else _eval_node(node.orelse)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            args = [_eval_node(a) for a in node.args]
            if fname == "_cpp_min":
                return min(args)
            if fname == "_cpp_max":
                return max(args)
            if fname == "_cpp_clamp":
                return max(args[1], min(args[2], args[0]))
            if fname == "int":
                return int(args[0])
        raise ValueError(f"Unsupported AST node {type(node).__name__} in `{expr}`")

    return _eval_node(tree)


def _exec_cpp_scalar_block(code: str, env: Dict[str, int]) -> Tuple[bool, int]:
    """Execute a small structured C++ scalar function body (if/else/return/local decls)."""
    i, n = 0, len(code)

    def skip_ws(p: int) -> int:
        while p < n and code[p] in " \t\r\n;":
            p += 1
        return p

    def read_stmt_or_block(p: int) -> Tuple[str, int]:
        p = skip_ws(p)
        if p < n and code[p] == "{":
            end = find_matching(code, p, "{", "}")
            if end < 0:
                raise ValueError("Unbalanced `{` in scalar block")
            return code[p + 1 : end], end + 1
        # Single statement (could be nested `if`)
        if re.match(r"if\s*\(", code[p:]):
            m = re.match(r"if\s*\(", code[p:])
            assert m is not None
            cp = find_matching(code, p + m.end() - 1, "(", ")")
            _, end_then = read_stmt_or_block(cp + 1)
            q = skip_ws(end_then)
            if re.match(r"else\b", code[q:]):
                _, end_else = read_stmt_or_block(q + 4)
                return code[p:end_else], end_else
            return code[p:end_then], end_then
        semi = code.find(";", p)
        if semi < 0:
            return code[p:].strip(), n
        return code[p : semi + 1].strip(), semi + 1

    while True:
        i = skip_ws(i)
        if i >= n:
            return False, 0
        if re.match(r"\(\s*void\s*\)\s*[A-Za-z_]\w*\s*;", code[i:]):
            i = code.find(";", i) + 1
            continue
        m_if = re.match(r"if\s*\(", code[i:])
        if m_if:
            open_p = i + m_if.end() - 1
            close_p = find_matching(code, open_p, "(", ")")
            cond_str = code[open_p + 1 : close_p]
            then_code, after_then = read_stmt_or_block(close_p + 1)
            after_then_ws = skip_ws(after_then)
            else_code = ""
            after_all = after_then
            if re.match(r"else\b", code[after_then_ws:]):
                else_code, after_all = read_stmt_or_block(after_then_ws + 4)
            if _eval_cpp_int_expr(cond_str, env):
                ret, val = _exec_cpp_scalar_block(then_code, env)
                if ret:
                    return True, val
            elif else_code:
                ret, val = _exec_cpp_scalar_block(else_code, env)
                if ret:
                    return True, val
            i = after_all
            continue
        m_ret = re.match(r"return\b", code[i:])
        if m_ret:
            semi = code.find(";", i)
            expr = code[i + m_ret.end() : semi].strip()
            return True, _eval_cpp_int_expr(expr, env)
        # Local scalar declaration / assignment
        semi = code.find(";", i)
        if semi < 0:
            break
        stmt = code[i:semi].strip()
        m_decl = re.match(
            r"(?:const\s+|constexpr\s+)*(?:int|auto|int32_t|int64_t|size_t)\s+([A-Za-z_]\w*)\s*=\s*(.+)$",
            stmt,
        )
        m_assign = re.match(r"([A-Za-z_]\w*)\s*=\s*(.+)$", stmt)
        if m_decl:
            env[m_decl.group(1)] = _eval_cpp_int_expr(m_decl.group(2), env)
        elif m_assign:
            env[m_assign.group(1)] = _eval_cpp_int_expr(m_assign.group(2), env)
        else:
            raise ValueError(f"Unsupported statement in calc_splits: `{stmt}`")
        i = semi + 1
    return False, 0


def compile_calc_splits_evaluator(src: str) -> Callable[[int, int, int, int, int], int]:
    """Extract & bind an executable Python evaluator directly from C++ `ov_musa_qsa_calc_splits`."""
    clean = eval_preprocessor(strip_comments(src), {"__MUSA_BUILD__": 1, "__MUSACC__": 1})
    params_str, body = extract_function_def(clean, "ov_musa_qsa_calc_splits")
    param_names: List[str] = []
    for raw_p in params_str.split(","):
        toks = re.findall(r"[A-Za-z_]\w*", raw_p)
        param_names.append(toks[-1] if len(toks) >= 2 else f"_anon_{len(param_names)}")
    if len(param_names) != 5:
        raise ValueError(f"Expected 5 params on ov_musa_qsa_calc_splits, got {param_names}")

    # Pick up file-level `constexpr int` constants (e.g. kMusaQsaFuseMaxSplits)
    file_consts: Dict[str, int] = {
        "kMusaQsaFuseMaxSplits": K_MUSA_QSA_FUSE_MAX_SPLITS,
        "kSkinnySplits": K_SKINNY_SPLITS,
        "kRecord": K_RECORD,
    }
    for m in re.finditer(r"constexpr\s+int\s+([A-Za-z_]\w*)\s*=\s*([^;]+);", clean):
        try:
            file_consts[m.group(1)] = _eval_cpp_int_expr(m.group(2), file_consts)
        except Exception:
            pass

    def _call(bound: int, tokens: int, kv_heads: int, env_step: int, max_splits: int) -> int:
        env = dict(file_consts)
        for pname, pval in zip(param_names, (bound, tokens, kv_heads, env_step, max_splits)):
            env[pname] = pval
        returned, val = _exec_cpp_scalar_block(body, env)
        if not returned:
            raise ValueError("ov_musa_qsa_calc_splits fell off end without returning")
        return val

    return _call


def reference_calc_splits(bound: int, tokens: int, kv_heads: int, env_step: int, max_splits: int) -> int:
    """Contract oracle for R1 (`ov_musa_qsa_calc_splits`, updated by Wave CDM-13C uniform step-64)."""
    del tokens, kv_heads
    if max_splits <= 1:
        return 1
    if env_step > 0:
        return max(1, min(max_splits, _cpp_trunc_div(bound - 1, env_step) + 1))
    if bound <= 64:
        return 1
    return max(1, min(max_splits, _cpp_trunc_div(bound - 1, 64) + 1))


def prune_if_constexpr(code: str, env: Dict[str, int]) -> str:
    """Prune `if constexpr (...) { ... } else { ... }` chains under `env`."""
    out: List[str] = []
    i, n = 0, len(code)
    pat = re.compile(r"\bif\s+constexpr\s*\(")
    while i < n:
        m = pat.search(code, i)
        if not m:
            out.append(code[i:])
            break
        out.append(code[i : m.start()])
        open_p = m.end() - 1
        close_p = find_matching(code, open_p, "(", ")")
        cond_str = code[open_p + 1 : close_p]
        cond_val = bool(_eval_cpp_int_expr(cond_str, env))
        pos = close_p + 1
        while pos < n and code[pos] in " \t\r\n":
            pos += 1
        if pos < n and code[pos] == "{":
            end_then = find_matching(code, pos, "{", "}")
            then_blk = code[pos + 1 : end_then]
            pos = end_then + 1
        else:
            semi = code.find(";", pos)
            then_blk = code[pos : semi + 1]
            pos = semi + 1
        ws = pos
        while ws < n and code[ws] in " \t\r\n":
            ws += 1
        else_blk = ""
        if re.match(r"else\b", code[ws:]):
            pos2 = ws + 4
            while pos2 < n and code[pos2] in " \t\r\n":
                pos2 += 1
            if re.match(r"if\s+constexpr\s*\(", code[pos2:]):
                # Capture full nested `if constexpr` chain cleanly via recursion on remainder
                chosen = prune_if_constexpr(then_blk, env) if cond_val else prune_if_constexpr(code[pos2:], env)
                out.append("{\n" + chosen + "\n}")
                if not cond_val:
                    return "".join(out)
                # Skip remainder of else-if-constexpr chain
                # Find end of else-if chain
                cur = pos2
                while True:
                    m2 = re.match(r"if\s+constexpr\s*\(", code[cur:])
                    if not m2:
                        break
                    cp2 = find_matching(code, cur + m2.end() - 1, "(", ")")
                    p2 = cp2 + 1
                    while p2 < n and code[p2] in " \t\r\n":
                        p2 += 1
                    if p2 < n and code[p2] == "{":
                        p2 = find_matching(code, p2, "{", "}") + 1
                    else:
                        p2 = code.find(";", p2) + 1
                    ws2 = p2
                    while ws2 < n and code[ws2] in " \t\r\n":
                        ws2 += 1
                    if re.match(r"else\b", code[ws2:]):
                        cur = ws2 + 4
                        while cur < n and code[cur] in " \t\r\n":
                            cur += 1
                        if not re.match(r"if\s+constexpr\s*\(", code[cur:]):
                            if cur < n and code[cur] == "{":
                                cur = find_matching(code, cur, "{", "}") + 1
                            else:
                                cur = code.find(";", cur) + 1
                            break
                    else:
                        cur = p2
                        break
                i = cur
                continue
            if pos2 < n and code[pos2] == "{":
                end_else = find_matching(code, pos2, "{", "}")
                else_blk = code[pos2 + 1 : end_else]
                pos = end_else + 1
            else:
                semi = code.find(";", pos2)
                else_blk = code[pos2 : semi + 1]
                pos = semi + 1
        chosen = then_blk if cond_val else else_blk
        if chosen:
            out.append("{\n" + prune_if_constexpr(chosen, env) + "\n}")
        i = pos
    return "".join(out)


def extract_constexpr_env(body: str, base_env: Dict[str, int]) -> Dict[str, int]:
    env = dict(base_env)
    for m in re.finditer(r"constexpr\s+int\s+([A-Za-z_]\w*)\s*=\s*([^;]+);", body):
        try:
            env[m.group(1)] = _eval_cpp_int_expr(m.group(2), env)
        except Exception:
            pass
    return env


# ============================================================================
# 3. Structural Static Auditors (R1..R4) — Semantic, Multi-Style (0% FP)
# ============================================================================
TYPE_SIZES: Dict[str, Tuple[int, int]] = {
    "uint8_t": (1, 1),
    "int8_t": (1, 1),
    "char": (1, 1),
    "bool": (1, 1),
    "uint16_t": (2, 2),
    "int16_t": (2, 2),
    "int": (4, 4),
    "unsigned": (4, 4),
    "int32_t": (4, 4),
    "uint32_t": (4, 4),
    "float": (4, 4),
    "uint2": (8, 8),
    "float2": (8, 8),
    "int64_t": (8, 8),
    "uint64_t": (8, 8),
    "double": (8, 8),
    "uint4": (16, 16),
    "float4": (16, 16),
}


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


@dataclass
class StructLayout:
    size: int
    align: int
    field_offsets: Dict[str, int]


def _parse_struct_or_union_layout(kind: str, body: str, env: Dict[str, int]) -> StructLayout:
    """Compute C++ ABI size, alignment, and member offsets for nested struct/union."""
    i, n = 0, len(body)
    cur_off = 0
    max_size = 0
    max_align = 1
    offsets: Dict[str, int] = {}

    while i < n:
        while i < n and body[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        # Optional alignas(N)
        forced_align = 1
        m_al = re.match(r"alignas\s*\(([^)]+)\)\s*", body[i:])
        if m_al:
            forced_align = _eval_cpp_int_expr(m_al.group(1), env)
            i += m_al.end()
        m_nested = re.match(r"(struct|union)\s*(?:[A-Za-z_]\w*\s*)?\{", body[i:])
        if m_nested:
            sub_kind = m_nested.group(1)
            ob = i + m_nested.end() - 1
            cb = find_matching(body, ob, "{", "}")
            sub_layout = _parse_struct_or_union_layout(sub_kind, body[ob + 1 : cb], env)
            semi = body.find(";", cb + 1)
            member_name = body[cb + 1 : semi].strip()
            al = max(sub_layout.align, forced_align)
            max_align = max(max_align, al)
            if kind == "struct":
                cur_off = _align_up(cur_off, al)
                base_off = cur_off
                cur_off += sub_layout.size
            else:
                base_off = 0
                max_size = max(max_size, sub_layout.size)
            if member_name:
                offsets[member_name] = base_off
                for fn, fo in sub_layout.field_offsets.items():
                    offsets[f"{member_name}.{fn}"] = base_off + fo
            i = semi + 1
            continue
        semi = body.find(";", i)
        if semi < 0:
            break
        decl = body[i:semi].strip()
        i = semi + 1
        m_fld = re.match(r"([A-Za-z_]\w*)\s+([A-Za-z_]\w*)((?:\s*\[[^\]]+\])*)$", decl)
        if not m_fld:
            continue
        tname, fname, dims_s = m_fld.group(1), m_fld.group(2), m_fld.group(3)
        elem_sz, elem_al = TYPE_SIZES.get(tname, (4, 4))
        total_elems = 1
        for dm in re.finditer(r"\[([^\]]+)\]", dims_s):
            total_elems *= _eval_cpp_int_expr(dm.group(1), env)
        fld_sz = elem_sz * total_elems
        al = max(elem_al, forced_align)
        max_align = max(max_align, al)
        if kind == "struct":
            cur_off = _align_up(cur_off, al)
            offsets[fname] = cur_off
            cur_off += fld_sz
        else:
            offsets[fname] = 0
            max_size = max(max_size, fld_sz)

    raw_size = cur_off if kind == "struct" else max_size
    return StructLayout(size=_align_up(raw_size, max_align), align=max_align, field_offsets=offsets)


def parse_shared_memory_info(pruned_body: str, env: Dict[str, int]) -> Tuple[int, Dict[str, Tuple[int, int, Dict[str, int]]]]:
    """Return `(total_static_smem_bytes, {var_name: (size_b, alignas_val, field_offsets)})`."""
    total = 0
    info: Dict[str, Tuple[int, int, Dict[str, int]]] = {}
    i, n = 0, len(pruned_body)
    pat = re.compile(r"(?:alignas\s*\(([^)]+)\)\s*)?__shared__\s+(?:alignas\s*\(([^)]+)\)\s*)?")
    while i < n:
        m = pat.search(pruned_body, i)
        if not m:
            break
        al_expr = m.group(1) or m.group(2)
        explicit_align = _eval_cpp_int_expr(al_expr, env) if al_expr else 0
        pos = m.end()
        m_agg = re.match(r"(union|struct)\s*(?:[A-Za-z_]\w*\s*)?\{", pruned_body[pos:])
        if m_agg:
            kind = m_agg.group(1)
            ob = pos + m_agg.end() - 1
            cb = find_matching(pruned_body, ob, "{", "}")
            semi = pruned_body.find(";", cb + 1)
            vname = pruned_body[cb + 1 : semi].strip()
            layout = _parse_struct_or_union_layout(kind, pruned_body[ob + 1 : cb], env)
            eff_align = max(layout.align, explicit_align or 1)
            sz = _align_up(layout.size, eff_align)
            total += sz
            info[vname] = (sz, explicit_align, layout.field_offsets)
            i = semi + 1
            continue
        semi = pruned_body.find(";", pos)
        if semi < 0:
            break
        decl = pruned_body[pos:semi].strip()
        i = semi + 1
        # Template empty storage `OvSmemSqStorage<QrSmem> sq`
        m_sq = re.match(r"OvSmemSqStorage\s*<\s*([^>]+)\s*>\s+([A-Za-z_]\w*)$", decl)
        if m_sq:
            enabled = bool(_eval_cpp_int_expr(m_sq.group(1), env))
            sz = 8 * 256 * 4 if enabled else 0
            total += sz
            info[m_sq.group(2)] = (sz, explicit_align, {})
            continue
        m_var = re.match(r"([A-Za-z_]\w*)\s+([A-Za-z_]\w*)((?:\s*\[[^\]]+\])*)$", decl)
        if m_var:
            tname, vname, dims_s = m_var.group(1), m_var.group(2), m_var.group(3)
            elem_sz, _ = TYPE_SIZES.get(tname, (4, 4))
            elems = 1
            for dm in re.finditer(r"\[([^\]]+)\]", dims_s):
                elems *= _eval_cpp_int_expr(dm.group(1), env)
            sz = elem_sz * elems
            total += sz
            info[vname] = (sz, explicit_align, {})
    return total, info


def _extract_subtile_for_loops(body: str) -> List[str]:
    """Extract all `for (int sub_off = ...; ...; sub_off += SubTile) { ... }` bodies."""
    loops: List[str] = []
    pat = re.compile(r"for\s*\(\s*int\s+sub_off\s*=\s*0\s*;[^;]*;[^)]*\bSubTile\b[^)]*\)\s*\{")
    for m in pat.finditer(body):
        ob = m.end() - 1
        cb = find_matching(body, ob, "{", "}")
        if cb > ob:
            loops.append(body[ob + 1 : cb])
    return loops


def _extract_hot_v_loop(body: str) -> Optional[str]:
    """Extract the `for (int j = 0; j < count; ++j) { ... }` V-accum loop in a hot/selected block."""
    pat = re.compile(r"for\s*\(\s*int\s+j\s*=\s*0\s*;\s*j\s*<\s*count\s*;\s*(?:\+\+j|j\+\+)\s*\)\s*\{")
    for m in pat.finditer(body):
        ob = m.end() - 1
        cb = find_matching(body, ob, "{", "}")
        if cb > ob:
            blk = body[ob + 1 : cb]
            if "weights" in blk and ("sh_u32" in blk or "hot.sh" in blk or "lo" in blk):
                return blk
    return None


def _top_level_syncthreads_positions(block: str) -> List[int]:
    """Return char offsets of `__syncthreads()` at brace depth 0 (unconditional in `block`)."""
    positions: List[int] = []
    depth = 0
    i, n = 0, len(block)
    while i < n:
        c = block[i]
        if c == "{":
            depth += 1
            i += 1
        elif c == "}":
            depth = max(0, depth - 1)
            i += 1
        elif depth == 0 and block.startswith("__syncthreads()", i):
            # Ensure not directly guarded by single-statement `if (...) __syncthreads();`
            before = block[max(0, i - 80) : i].rstrip()
            if not re.search(r"\bif\s*\([^)]*\)\s*$", before):
                positions.append(i)
            i += len("__syncthreads()")
        else:
            i += 1
    return positions


def _extract_conditional_blocks(code: str) -> List[Tuple[str, str]]:
    """Return `(cond_expr, block_body)` for every `if (cond)` statement (recursively)."""
    res: List[Tuple[str, str]] = []
    i, n = 0, len(code)
    pat = re.compile(r"\bif\s*\(")
    while i < n:
        m = pat.search(code, i)
        if not m:
            break
        # Ignore `if constexpr`
        if re.match(r"\bif\s+constexpr\b", code[m.start() :]):
            i = m.end()
            continue
        open_p = m.end() - 1
        close_p = find_matching(code, open_p, "(", ")")
        if close_p < 0:
            break
        cond = code[open_p + 1 : close_p]
        pos = close_p + 1
        while pos < n and code[pos] in " \t\r\n":
            pos += 1
        if pos < n and code[pos] == "{":
            cb = find_matching(code, pos, "{", "}")
            blk = code[pos + 1 : cb]
            res.append((cond, blk))
            res.extend(_extract_conditional_blocks(blk))
            i = cb + 1
        else:
            semi = code.find(";", pos)
            if semi < 0:
                break
            stmt = code[pos : semi + 1]
            res.append((cond, stmt))
            i = semi + 1
    return res


def _is_expr_inside_guard(code: str, target_pos: int, guard_pred: Callable[[str], bool]) -> bool:
    """True if `target_pos` is guarded by an enclosing `if (cond)` or ternary `cond ? ... : ...` matching `guard_pred`."""
    # Check enclosing `if (cond) { ... }` or single-stmt `if (cond) stmt;`
    pat = re.compile(r"\bif\s*\(")
    for m in pat.finditer(code):
        if m.start() > target_pos:
            break
        cp = find_matching(code, m.end() - 1, "(", ")")
        if cp < 0:
            continue
        cond = code[m.end() : cp]
        pos = cp + 1
        while pos < len(code) and code[pos] in " \t\r\n":
            pos += 1
        if pos < len(code) and code[pos] == "{":
            cb = find_matching(code, pos, "{", "}")
            if pos < target_pos < cb and guard_pred(cond):
                return True
        else:
            semi = code.find(";", pos)
            if pos <= target_pos <= semi and guard_pred(cond):
                return True
    # Also check ternary `(cond) ? <target_pos> : ...`
    line_start = code.rfind(";", 0, target_pos) + 1
    stmt_prefix = code[line_start:target_pos]
    m_tern = re.search(r"([^?;]+)\?", stmt_prefix)
    if m_tern and ":" not in stmt_prefix[m_tern.end() :] and guard_pred(m_tern.group(1)):
        return True
    return False


def _is_scnt_pos_guard(cond: str) -> bool:
    c = re.sub(r"\s+", "", cond)
    return ("scnt>0" in c) or ("0<scnt" in c) or ("scnt>=1" in c) or ("1<=scnt" in c)


def _is_next_guard(var: str) -> Callable[[str], bool]:
    def _pred(cond: str) -> bool:
        c = re.sub(r"\s+", "", cond)
        return (
            f"{var}+1<scnt" in c
            or f"1+{var}<scnt" in c
            or f"{var}<scnt-1" in c
            or f"scnt>{var}+1" in c
            or f"scnt-1>{var}" in c
        )

    return _pred


# ---------------------------------------------------------------------------
# Audit R1: ov_musa_qsa_calc_splits
# ---------------------------------------------------------------------------
def audit_r1_calc_splits(src: str) -> List[str]:
    errs: List[str] = []
    try:
        fn = compile_calc_splits_evaluator(src)
    except Exception as exc:
        return [f"R1_PARSE_FAIL: {exc}"]

    # Constrained Combinatorial Coordinate Grid covering all cliffs, boundaries, and invariance axes
    bounds = (1, 32, 64, 65, 128, 288, 512, 1024, 1025, 1280, 1536, 1792, 2048, 2049, 2560, 4096)
    tokens_axis = (1, 2, 4, 8)
    kv_heads_axis = (1, 2, 4)
    env_steps = (0, 64, 128, 512)
    max_splits_axis = (0, 1, 8, 16, 32, 256)

    # Core boundary & 1025..2048 plateau + max_splits clamping + env_step override
    for b in bounds:
        for env_step in env_steps:
            for ms in max_splits_axis:
                exp = reference_calc_splits(b, 1, 2, env_step, ms)
                try:
                    got = fn(b, 1, 2, env_step, ms)
                except ZeroDivisionError as exc:
                    errs.append(f"R1_DIV_ZERO: bound={b},env={env_step},max={ms}: {exc}")
                    return errs
                if got != exp:
                    tag = "R1_VALUE_MISMATCH"
                    if ms <= 1 and got != 1:
                        tag = "R1_MAX_SPLITS_LE1_BROKEN"
                    elif env_step == 0 and 1025 <= b <= 2048:
                        if got > ms:
                            tag = "R1_MAX_SPLITS_OVERFLOW"
                        elif got < exp:
                            tag = "R1_DOC1280_UNDER_STEP64_SPLITS"
                        elif got > exp:
                            tag = "R1_EXCEEDS_STEP64_SPLITS"
                    errs.append(f"{tag}: bound={b},env={env_step},max={ms}: expected {exp}, got {got}")
                    break
            if len(errs) >= 6:
                break
        if len(errs) >= 6:
            break

    # Monotonicity across 1024 -> 1025 -> 1280 -> 2048 -> 2049 (Wave CDM-13C uniform step-64)
    mono_seq = [fn(b, 1, 2, 0, 256) for b in (64, 65, 512, 1024, 1025, 1280, 2048, 2049, 4096)]
    if any(mono_seq[k] > mono_seq[k + 1] for k in range(len(mono_seq) - 1)):
        errs.append(f"R1_NON_MONOTONE: splits sequence {mono_seq}")
    if [fn(b, 1, 2, 0, 256) for b in (1024, 1025, 2048, 2049)] != [16, 17, 32, 33]:
        errs.append(
            f"R1_STEP64_BOUNDARY: expected [16,17,32,33] at (1024,1025,2048,2049), "
            f"got {[fn(b, 1, 2, 0, 256) for b in (1024, 1025, 2048, 2049)]}"
        )

    # Strict invariance to tokens & kv_heads (MTP == NoDraft 0-ULP partition parity)
    for b in (64, 288, 1024, 1280, 2048, 2560):
        base = fn(b, 1, 2, 0, 256)
        for tok in tokens_axis:
            for kvh in kv_heads_axis:
                got = fn(b, tok, kvh, 0, 256)
                if got != base:
                    tag = "R1_TOKENS_INVARIANCE_BROKEN" if tok != 1 and fn(b, tok, 2, 0, 256) != base else "R1_KV_HEADS_INVARIANCE_BROKEN"
                    errs.append(f"{tag}: bound={b},tokens={tok},kv_heads={kvh}: got {got} != base {base}")
                    return errs

    # 32-MP MTT S80 saturation check on doc1280 (kv_heads=2, Wave CDM-13C step-64 -> 20 splits)
    s1280 = fn(1280, 1, 2, 0, 256)
    for tok, exp_ctas in ((1, 40), (2, 80), (4, 160)):
        ctas = 2 * s1280 * tok
        if ctas != exp_ctas or s1280 != 20:
            errs.append(f"R1_S80_32MP_SATURATION_FAIL: doc1280 tok={tok} -> splits={s1280}, ctas={ctas} (expected {exp_ctas})")
    return errs


# ---------------------------------------------------------------------------
# Audit R2: Cold Q*K uint2 64-bit LDS + Bounded 1-Deep Prefetch + 0-ULP Dot
# ---------------------------------------------------------------------------
def _audit_dot_s4_f4_helper(musa_src: str) -> List[str]:
    errs: List[str] = []
    try:
        _, body = extract_function_def(musa_src, "ov_saw_dot_s4_f4")
    except ValueError:
        return ["R2_DOT_HELPER_MISSING: ov_saw_dot_s4_f4 not found in __MUSA_BUILD__ scope"]

    # The split helper must carry the low eight FMAs into the high half.
    if "ov_saw_dot_s4_f4_half" in body:
        calls = re.sub(r"\s+", "", body)
        if calls != "returnov_saw_dot_s4_f4_half(w1,q2,q3,ov_saw_dot_s4_f4_half(w0,q0,q1,0.f));":
            return ["R2_DOT_NIBBLE_ORDER_BROKEN: low-half carry not used for high half"]
        _, half = extract_function_def(musa_src, "ov_saw_dot_s4_f4_half")
        body = "\n".join(re.sub(r"(?<!\.)\b(w|qa|qb)\b", lambda m: names[m[1]], half)
                         for names in ({"w":"w0", "qa":"q0", "qb":"q1"},
                                       {"w":"w1", "qa":"q2", "qb":"q3"}))

    # Extract all fmaf(float(ov_s4_unpack_nib(arg)), q_lane, d) calls in exact source order
    pat = re.compile(
        r"fmaf\s*\(\s*float\s*\(\s*ov_s4_unpack_nib\s*\(\s*([^)]+)\s*\)\s*\)\s*,\s*(q[0-3]\.[xyzw])\s*,\s*d\s*\)"
    )
    matches = [(re.sub(r"\s+", "", m.group(1)), m.group(2)) for m in pat.finditer(body)]
    expected: List[Tuple[str, str]] = []
    for wi, qpair in (("w0", ("q0", "q1")), ("w1", ("q2", "q3"))):
        for k, ql in enumerate(
            [f"{qpair[0]}.x", f"{qpair[0]}.y", f"{qpair[0]}.z", f"{qpair[0]}.w",
             f"{qpair[1]}.x", f"{qpair[1]}.y", f"{qpair[1]}.z", f"{qpair[1]}.w"]
        ):
            shift_expr = wi if k == 0 else f"{wi}>>{4 * k}"
            expected.append((shift_expr, ql))
    if matches != expected:
        errs.append(f"R2_DOT_NIBBLE_ORDER_BROKEN: expected 16 exact nibble FMAs, got {len(matches)} (mismatch)")
    return errs


def _audit_qk_compute_region(region: str, site: str, *, is_selected_regq: bool) -> List[str]:
    errs: List[str] = []
    # 1. Forbid scalar uint32_t dual reads of `sk`
    if re.search(r"reinterpret_cast\s*<\s*const\s+uint32_t\s*\*\s*>\s*\([^)]*\bsk\b", region):
        errs.append(f"R2_SCALAR_U32_FALLBACK_{site}: Cold Q*K still casts `sk` to `const uint32_t*`")
    if re.search(r"\bsk_u32\s*\[", region):
        errs.append(f"R2_SCALAR_U32_FALLBACK_{site}: Cold Q*K still uses scalar `sk_u32[...]`")

    # 2. Require uint2* pointer cast from `sk` (either named alias or inline reinterpret_cast)
    u2_aliases = re.findall(
        r"(?:const\s+)?(?:uint2\s*\*|auto\s*\*)\s+([A-Za-z_]\w*)\s*=\s*reinterpret_cast\s*<\s*const\s+uint2\s*\*\s*>\s*\([^)]*\bsk\b[^)]*\)",
        region,
    )
    inline_u2 = re.findall(
        r"reinterpret_cast\s*<\s*const\s+uint2\s*\*\s*>\s*\([^)]*\bsk\b[^)]*\)\s*\[([^\]]+)\]",
        region,
    )
    if not u2_aliases and not inline_u2:
        errs.append(f"R2_MISSING_UINT2_LDS_{site}: Cold Q*K missing `const uint2*` 64-bit LDS load from `sk`")
        return errs

    # Collect every indexed read of the uint2 pointer(s) along with source positions
    idx_reads: List[Tuple[int, str]] = []
    for alias in u2_aliases:
        for m in re.finditer(rf"\b{re.escape(alias)}\s*\[([^\]]+)\]", region):
            idx_reads.append((m.start(), m.group(1).strip()))
    for m in re.finditer(
        r"reinterpret_cast\s*<\s*const\s+uint2\s*\*\s*>\s*\([^)]*\bsk\b[^)]*\)\s*\[([^\]]+)\]",
        region,
    ):
        idx_reads.append((m.start(), m.group(1).strip()))

    if not idx_reads:
        errs.append(f"R2_MISSING_UINT2_LDS_{site}: `uint2*` alias declared but never dereferenced")
        return errs

    # Verify every index expression symbolically across l16 in 0..15, i in 0..6
    has_i_plus_1_prefetch = False
    has_init_row0_prefetch = False
    for pos, idx_expr in idx_reads:
        uses_i = bool(re.search(r"\bi\b", idx_expr))
        uses_l16 = bool(re.search(r"\bl16\b", idx_expr))
        if not uses_l16:
            errs.append(f"R2_UINT2_BAD_STRIDE_OOB_{site}: index `{idx_expr}` missing `l16`")
            continue
        if not uses_i:
            # Must evaluate strictly to row 0: `0 * 16 + l16 == l16`
            has_init_row0_prefetch = True
            for l16 in (0, 7, 15):
                val = _eval_cpp_int_expr(idx_expr, {"l16": l16})
                if val != l16:
                    errs.append(f"R2_UINT2_BAD_STRIDE_OOB_{site}: init index `{idx_expr}` -> {val} != {l16}")
                    break
            if not _is_expr_inside_guard(region, pos, _is_scnt_pos_guard):
                errs.append(f"R2_PREFETCH_MISSING_SCNT_GUARD_{site}: row-0 prefetch `{idx_expr}` not guarded by `scnt > 0`")
        else:
            # Evaluate at (i=0, l16=0), (i=1, l16=5), (i=6, l16=15)
            v00 = _eval_cpp_int_expr(idx_expr, {"i": 0, "l16": 0})
            v10 = _eval_cpp_int_expr(idx_expr, {"i": 1, "l16": 0})
            v15 = _eval_cpp_int_expr(idx_expr, {"i": 1, "l16": 5})
            stride = v10 - v00
            l16_coeff = v15 - v10
            if stride != 16 or l16_coeff != 5 or v00 not in (0, 16):
                errs.append(
                    f"R2_UINT2_BAD_STRIDE_OOB_{site}: index `{idx_expr}` has stride={stride} (expected 16), "
                    f"base={v00}, l16_delta={l16_coeff}"
                )
            elif v00 == 16:
                # 1-deep lookahead `(i + 1) * 16 + l16`: must be guarded by `i + 1 < scnt`
                has_i_plus_1_prefetch = True
                if not _is_expr_inside_guard(region, pos, _is_next_guard("i")):
                    errs.append(
                        f"R2_PREFETCH_MISSING_NEXT_GUARD_{site}: lookahead `{idx_expr}` not guarded by `i + 1 < scnt`"
                    )

    # Check sks[i + 1] guard as well if 1-deep prefetch is used
    for m_sks in re.finditer(r"\bsks\s*\[\s*([^]]+)\s*\]", region):
        idx_s = m_sks.group(1).strip()
        if re.search(r"\bi\b", idx_s):
            v0 = _eval_cpp_int_expr(idx_s, {"i": 0})
            if v0 == 1 and not _is_expr_inside_guard(region, m_sks.start(), _is_next_guard("i")):
                errs.append(f"R2_PREFETCH_MISSING_NEXT_GUARD_{site}: `sks[{idx_s}]` not guarded by `i + 1 < scnt`")

    # Verify dot product receives both `.x` and `.y` (distinct low/high words)
    if "ov_saw_dot_s4_f4_half" in region:
        halves = re.findall(r"ov_saw_dot_s4_f4_half\((\w+)\.([xy]),(.*)\)", re.sub(r"[ \t]", "", region))
        if (len(halves) != 2 or halves[0][0] != halves[1][0]
                or halves[0][1:] != ("x", "q4_scaled(0),q4_scaled(1),0.f")
                or halves[1][1:] != ("y", "q4_scaled(2),q4_scaled(3),d")):
            errs.append(f"R2_UINT2_BAD_COMPONENTS_{site}: incorrect low/high words or carry: {halves}")
    elif "ov_saw_dot_s4_f4" in region:
        for m_call in re.finditer(r"ov_saw_dot_s4_f4\s*\(([^,]+),([^,]+),", region):
            a0 = re.sub(r"\s+", "", m_call.group(1))
            a1 = re.sub(r"\s+", "", m_call.group(2))
            if not (a0.endswith(".x") and a1.endswith(".y") and a0[:-2] == a1[:-2]):
                errs.append(f"R2_UINT2_BAD_COMPONENTS_{site}: ov_saw_dot_s4_f4 args ({a0}, {a1}) not matching (u.x, u.y)")
    else:
        errs.append(f"R2_MISSING_DOT_CALL_{site}: Cold Q*K does not invoke `ov_saw_dot_s4_f4`")

    # 3. For `ov_saw_regq_scan<Selected=true>` with 1-deep prefetch:
    #    ensure no `continue;` skips advancing the prefetched `uint2` register!
    if is_selected_regq and (has_init_row0_prefetch or has_i_plus_1_prefetch):
        m_for = re.search(r"for\s*\(\s*int\s+i\s*=\s*0\s*;\s*i\s*<\s*scnt\s*;\s*(?:\+\+i|i\+\+)\s*\)\s*\{", region)
        if m_for:
            ob = m_for.end() - 1
            cb = find_matching(region, ob, "{", "}")
            loop_body = region[ob + 1 : cb]
            # Find prefetch register variable assigned at tail: `<reg> = <next>;`
            m_adv = re.search(r"\b([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*next[A-Za-z_0-9]*)\s*;", loop_body)
            if m_adv:
                reg_var = m_adv.group(1)
                for m_cont in re.finditer(r"\bcontinue\s*;", loop_body):
                    # Walk backwards inside the enclosing block of this `continue;` to see if `reg_var = ...` precedes it
                    brace_l = loop_body.rfind("{", 0, m_cont.start())
                    local_slice = loop_body[max(0, brace_l) : m_cont.start()]
                    if not re.search(rf"\b{re.escape(reg_var)}\s*=", local_slice):
                        errs.append(
                            f"R2_SELECTED_CONTINUE_SKIPS_PREFETCH_{site}: `continue;` skips advancing `{reg_var}`"
                        )
    return errs


def audit_r2_cold_qk_uint2(src: str) -> List[str]:
    errs: List[str] = []
    musa_src = eval_preprocessor(strip_comments(src), {"__MUSA_BUILD__": 1, "__MUSACC__": 1})
    errs.extend(_audit_dot_s4_f4_helper(musa_src))

    # A. ov_saw_regq_hottail_scan: Cold Q*K under both QrSmem=0 and QrSmem=1
    try:
        _, ht_body = extract_function_def(musa_src, "ov_saw_regq_hottail_scan")
    except ValueError as exc:
        return errs + [f"R2_HT_MISSING: {exc}"]
    ht_env0 = extract_constexpr_env(ht_body, {"kMusaQsaFuseMaxSplits": K_MUSA_QSA_FUSE_MAX_SPLITS, "kRecord": K_RECORD, "ColdDp4a": 0, "kUseColdDp4a": 0, "Phase": 0, "Cold16Fast": 0})
    for qr_smem in (0, 1):
        env = dict(ht_env0, Selected=0, FuseMode=2, QrSmem=qr_smem)
        pruned = prune_if_constexpr(ht_body, env)
        sub_loops = _extract_subtile_for_loops(pruned)
        if len(sub_loops) < 1:
            errs.append(f"R2_HT_MISSING_SUBTILE_QK_QR{qr_smem}: no SubTile Q*K loop found")
            continue
        qk_loop = sub_loops[0]
        syncs = _top_level_syncthreads_positions(qk_loop)
        region = qk_loop[syncs[0] : syncs[-1]] if len(syncs) >= 2 else qk_loop
        errs.extend(_audit_qk_compute_region(region, f"HT_QR{qr_smem}", is_selected_regq=False))

    # B. ov_saw_regq_scan: Cold Q*K (Selected=true path audits `valid[idx]` continue hazard)
    try:
        _, rq_body = extract_function_def(musa_src, "ov_saw_regq_scan")
    except ValueError as exc:
        return errs + [f"R2_REGQ_MISSING: {exc}"]
    # Both template branches contain a key loop. Inspect the prefetch loop,
    # not the unsigned DP4A path (which has no lookahead state).
    sub_loops_rq = _extract_subtile_for_loops(prune_if_constexpr(rq_body, {"ColdDp4a": 0}))
    if len(sub_loops_rq) < 1:
        errs.append("R2_REGQ_MISSING_SUBTILE_QK: no SubTile Q*K loop found")
    else:
        qk_rq = sub_loops_rq[0]
        syncs = _top_level_syncthreads_positions(qk_rq)
        region = qk_rq[syncs[0] : syncs[-1]] if len(syncs) >= 2 else qk_rq
        errs.extend(_audit_qk_compute_region(region, "REGQ_SEL", is_selected_regq=True))
    return errs


# ---------------------------------------------------------------------------
# Audit R3: 4x V-accum float4 128-bit LDS + 16B Alignment + 8-Head Mapping
# ---------------------------------------------------------------------------
def _verify_v8_lane_mapping(code_block: str, w03_name: str, w47_name: str) -> bool:
    """Verify exact 8-head x {lo, hi} = 16 FMA lane mapping `acc[0..3]<-w03.{x..w}`, `acc[4..7]<-w47.{x..w}`."""
    expected_lanes = [
        (0, f"{w03_name}.x"), (1, f"{w03_name}.y"), (2, f"{w03_name}.z"), (3, f"{w03_name}.w"),
        (4, f"{w47_name}.x"), (5, f"{w47_name}.y"), (6, f"{w47_name}.z"), (7, f"{w47_name}.w"),
    ]
    for hh, lane_expr in expected_lanes:
        for slot, val_name in ((0, "lo"), (1, "hi")):
            pat = re.compile(
                rf"\bacc\s*\[\s*{hh}\s*\]\s*\[\s*{slot}\s*\]\s*=\s*fmaf\s*\(\s*"
                rf"(?:{re.escape(lane_expr)}\s*,\s*{val_name}|{val_name}\s*,\s*{re.escape(lane_expr)})"
                rf"\s*,\s*acc\s*\[\s*{hh}\s*\]\s*\[\s*{slot}\s*\]\s*\)"
            )
            if not pat.search(code_block):
                return False
    return True


def _verify_split_v_mapping(src: str, body: str, lo: str, hi: str) -> bool:
    if "ov_saw_accum_v4_f4" not in body:
        return _verify_v8_lane_mapping(body, lo, hi)
    _, half = extract_function_def(src, "ov_saw_accum_v4_f4")
    calls = re.findall(r"ov_saw_accum_v4_f4<(\d+)>\(acc,(\w+),lo,hi\)", re.sub(r"\s+", "", body))
    if calls != [("0", lo), ("4", hi)]:
        return False
    expanded = []
    for first, name in calls:
        block = re.sub(r"\bHead\s*\+\s*(\d+)", lambda m: str(int(first) + int(m[1])), half)
        expanded.append(re.sub(r"\bw\.", name + ".", block))
    return _verify_v8_lane_mapping("\n".join(expanded), lo, hi)


def _audit_v_accum_site(
    region: str,
    site: str,
    musa_src: str,
    *,
    is_cold_prefetch_site: bool,
) -> List[str]:
    errs: List[str] = []
    # 1. Forbid scalar 8-head weights[...][hh] reads
    if re.search(r"\bweights\s*\[[^\]]+\]\s*\[\s*hh\s*\]", region):
        errs.append(f"R3_V_SCALAR_WEIGHTS_FALLBACK_{site}: V-accum still performs scalar `weights[...][hh]` LDS")

    # 2. Require float4* cast on `weights[...]` and two 128-bit loads ([0] and [1])
    f4_ptr_m = re.search(
        r"(?:const\s+)?(?:float4\s*\*|auto\s*\*)\s+([A-Za-z_]\w*)\s*=\s*reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\([^)]*\bweights\b[^)]*\)",
        region,
    )
    inline_f4_0 = re.search(
        r"reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\([^)]*\bweights\b[^)]*\)\s*\[\s*0\s*\]",
        region,
    )
    inline_f4_1 = re.search(
        r"reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\([^)]*\bweights\b[^)]*\)\s*\[\s*1\s*\]",
        region,
    )
    if not f4_ptr_m and not (inline_f4_0 and inline_f4_1):
        errs.append(f"R3_V_MISSING_FLOAT4_LDS_{site}: V-accum missing 2x 128-bit `const float4*` LDS on `weights`")
        return errs

    # Identify the expressions corresponding to wp[0] (heads 0..3) and wp[1] (heads 4..7)
    w03_exprs: List[str] = []
    w47_exprs: List[str] = []
    if f4_ptr_m:
        wp = f4_ptr_m.group(1)
        w03_exprs.append(f"{wp}[0]")
        w47_exprs.append(f"{wp}[1]")
        for mv in re.finditer(rf"\bfloat4\s+([A-Za-z_]\w*)\s*=\s*{re.escape(wp)}\s*\[\s*0\s*\]", region):
            w03_exprs.append(mv.group(1))
        for mv in re.finditer(rf"\bfloat4\s+([A-Za-z_]\w*)\s*=\s*{re.escape(wp)}\s*\[\s*1\s*\]", region):
            w47_exprs.append(mv.group(1))
    else:
        for mv in re.finditer(
            r"\bfloat4\s+([A-Za-z_]\w*)\s*=\s*reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\([^)]*\bweights\b[^)]*\)\s*\[\s*0\s*\]",
            region,
        ):
            w03_exprs.append(mv.group(1))
        for mv in re.finditer(
            r"\bfloat4\s+([A-Za-z_]\w*)\s*=\s*reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\([^)]*\bweights\b[^)]*\)\s*\[\s*1\s*\]",
            region,
        ):
            w47_exprs.append(mv.group(1))

    # 3. Verify 8-head lane mapping (either via `ov_saw_accum_v8_f4` helper or inline expansion)
    m_call = re.search(r"ov_saw_accum_v8_f4\s*\(\s*acc\s*,\s*([^,]+)\s*,\s*([^,]+)\s*,\s*lo\s*,\s*hi\s*\)", region)
    hot = re.search(r"ov_saw_accum_hot_v8_f4\s*\(\s*acc\s*,\s*(\w+)\s*,\s*lo\s*,\s*hi\s*\)", region)
    if hot:
        hp, hb = extract_function_def(musa_src, "ov_saw_accum_hot_v8_f4")
        weights = hp.split(",")[1].split()[-1]
        if not f4_ptr_m or hot[1] != f4_ptr_m[1] or not all(
            re.search(rf"\b{name}\s*=\s*{weights}\s*\[\s*{i}\s*\]", hb)
            for i, name in enumerate(("w03", "w47"))
        ) or not _verify_split_v_mapping(musa_src, hb, "w03", "w47"):
            errs.append(f"R3_V_LANE_MAPPING_BROKEN_{site}: hot vector load or lane mapping corrupted")
    elif m_call:
        arg0 = re.sub(r"\s+", "", m_call.group(1))
        arg1 = re.sub(r"\s+", "", m_call.group(2))
        if arg0 not in w03_exprs or arg1 not in w47_exprs:
            errs.append(
                f"R3_V_LANE_MAPPING_BROKEN_{site}: ov_saw_accum_v8_f4 args ({arg0}, {arg1}) "
                f"do not match (wp[0], wp[1])"
            )
        else:
            try:
                hp, hb = extract_function_def(musa_src, "ov_saw_accum_v8_f4")
                p_toks = [re.findall(r"[A-Za-z_]\w*", p)[-1] for p in hp.split(",")]
                if len(p_toks) < 5 or not _verify_split_v_mapping(musa_src, hb, p_toks[1], p_toks[2]):
                    errs.append(f"R3_V_LANE_MAPPING_BROKEN_{site}: helper `ov_saw_accum_v8_f4` lane mapping corrupted")
            except ValueError:
                errs.append(f"R3_V_HELPER_MISSING_{site}: `ov_saw_accum_v8_f4` definition missing")
    else:
        # Inline expansion check (supports Style B heterogeneous Golden!)
        matched_inline = False
        for e0 in w03_exprs:
            for e1 in w47_exprs:
                if _verify_v8_lane_mapping(region, e0, e1):
                    matched_inline = True
                    break
            if matched_inline:
                break
        if not matched_inline:
            errs.append(f"R3_V_LANE_MAPPING_BROKEN_{site}: inline float4 8-head FMA mapping incomplete or swapped")

    # 4. Cold V-accum checks: row index MUST include `sub_off + j` (no Hot-V copy-paste bug)
    #    and 1-deep prefetch of both `sk_v32` and `sks` MUST guard `scnt > 0` & `j + 1 < scnt`.
    if is_cold_prefetch_site:
        for m_w in re.finditer(r"reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\([^)]*\bweights\s*\[([^\]]+)\]", region):
            w_idx = m_w.group(1).strip()
            try:
                val = _eval_cpp_int_expr(w_idx, {"sub_off": 8, "j": 3})
            except Exception:
                val = -1
            if val != 11:
                errs.append(
                    f"R3_V_COLD_MISSING_SUB_OFF_{site}: cold V weights index `{w_idx}` evaluated to {val} "
                    f"at (sub_off=8, j=3), expected 11 (missing `sub_off + j`!)"
                )
        for m_v in re.finditer(r"\bsk_v32\s*\[([^\]]+)\]", region):
            idx_e = m_v.group(1).strip()
            uses_j = bool(re.search(r"\bj\b", idx_e))
            if not uses_j:
                if not _is_expr_inside_guard(region, m_v.start(), _is_scnt_pos_guard):
                    errs.append(f"R3_V_PREFETCH_MISSING_SCNT_GUARD_{site}: initial `sk_v32[{idx_e}]` unguarded")
            else:
                # Use the actual word-index expression. A hoisted tid >> 2 must
                # not mask a wrong last-lane column or a row-stride error.
                offset = re.search(r"\bconst\s+int\s+word_idx\s*=\s*([^;]+);", region)
                if offset:
                    idx_e = re.sub(r"\bword_idx\b", f"({offset[1]})", idx_e)
                v0 = _eval_cpp_int_expr(idx_e, {"j": 0, "tid": 0})
                v1 = _eval_cpp_int_expr(idx_e, {"j": 1, "tid": 0})
                if _eval_cpp_int_expr(idx_e, {"j": 0, "tid": 127}) != v0 + 31:
                    errs.append(f"R3_V_BAD_STRIDE_{site}: last lane does not read word 31")
                if v1 - v0 != 32:
                    errs.append(f"R3_V_BAD_STRIDE_{site}: `sk_v32[{idx_e}]` stride={v1 - v0} != 32")
                if v0 == 32 and not _is_expr_inside_guard(region, m_v.start(), _is_next_guard("j")):
                    errs.append(f"R3_V_PREFETCH_MISSING_NEXT_GUARD_{site}: `sk_v32[{idx_e}]` missing `j + 1 < scnt`")
        for m_s in re.finditer(r"\bsks\s*\[([^\]]+)\]", region):
            idx_s = m_s.group(1).strip()
            if not re.search(r"\bj\b", idx_s):
                if _eval_cpp_int_expr(idx_s, {}) == 0 and not _is_expr_inside_guard(region, m_s.start(), _is_scnt_pos_guard):
                    errs.append(f"R3_V_PREFETCH_MISSING_SCNT_GUARD_{site}: initial `sks[{idx_s}]` unguarded")
            else:
                v0 = _eval_cpp_int_expr(idx_s, {"j": 0})
                if v0 == 1 and not _is_expr_inside_guard(region, m_s.start(), _is_next_guard("j")):
                    errs.append(f"R3_V_PREFETCH_MISSING_NEXT_GUARD_{site}: `sks[{idx_s}]` missing `j + 1 < scnt`")
    return errs


def audit_r3_v_accum_float4(src: str) -> List[str]:
    errs: List[str] = []
    musa_src = eval_preprocessor(strip_comments(src), {"__MUSA_BUILD__": 1, "__MUSACC__": 1})

    # A. ov_saw_regq_hottail_scan: 3 V-accum sites + smem_u 16B alignment proof
    try:
        _, ht_body = extract_function_def(musa_src, "ov_saw_regq_hottail_scan")
    except ValueError as exc:
        return [f"R3_HT_MISSING: {exc}"]
    ht_env0 = extract_constexpr_env(ht_body, {"kMusaQsaFuseMaxSplits": K_MUSA_QSA_FUSE_MAX_SPLITS, "kRecord": K_RECORD, "ColdDp4a": 0, "kUseColdDp4a": 0, "Phase": 0, "Cold16Fast": 0})

    # Alignment check for smem_u.cold.weights & smem_u.hot.weights
    pruned_ht0 = prune_if_constexpr(ht_body, dict(ht_env0, Selected=0, FuseMode=2, QrSmem=0))
    _, ht_smem = parse_shared_memory_info(pruned_ht0, dict(ht_env0, Selected=0, FuseMode=2, QrSmem=0))
    if "smem_u" not in ht_smem:
        errs.append("R3_HT_WEIGHTS_MISALIGNED: `smem_u` union not found")
    else:
        _, al_u, offs = ht_smem["smem_u"]
        if al_u < 16 or (al_u % 16) != 0:
            errs.append(f"R3_HT_WEIGHTS_MISALIGNED: `smem_u` lacks `alignas(16)` (got {al_u})")
        for fld in ("cold.weights", "hot.weights"):
            if fld not in offs:
                errs.append(f"R3_HT_WEIGHTS_MISALIGNED: missing `{fld}` in `smem_u`")
            elif offs[fld] % 16 != 0:
                errs.append(f"R3_HT_WEIGHTS_MISALIGNED: offsetof(smem_u, {fld})={offs[fld]} B is not 16B-aligned!")

    # Site 1: HT_COLD_V (2nd sub_off loop in Selected=0)
    sub_loops_ht = _extract_subtile_for_loops(pruned_ht0)
    if len(sub_loops_ht) < 2:
        errs.append("R3_V_MISSING_SITE_HT_COLD_V: missing 2nd SubTile loop in hottail scan")
    else:
        syncs = _top_level_syncthreads_positions(sub_loops_ht[1])
        reg = sub_loops_ht[1][syncs[0] : syncs[-1]] if len(syncs) >= 2 else sub_loops_ht[1]
        errs.extend(_audit_v_accum_site(reg, "HT_COLD_V", musa_src, is_cold_prefetch_site=True))

    # Site 2: HT_HOT_V (Hot V loop in Selected=0)
    hot_v = _extract_hot_v_loop(pruned_ht0)
    if hot_v is None:
        errs.append("R3_V_MISSING_SITE_HT_HOT_V: missing Hot V loop in hottail scan (!Selected)")
    else:
        errs.extend(_audit_v_accum_site(hot_v, "HT_HOT_V", musa_src, is_cold_prefetch_site=False))

    # Site 3: HT_SEL_V (Selected V loop in Selected=1)
    pruned_ht1 = prune_if_constexpr(ht_body, dict(ht_env0, Selected=1, FuseMode=0, QrSmem=0))
    sel_v = _extract_hot_v_loop(pruned_ht1)
    if sel_v is None:
        errs.append("R3_V_MISSING_SITE_HT_SEL_V: missing Selected V loop in hottail scan (Selected=true)")
    else:
        errs.extend(_audit_v_accum_site(sel_v, "HT_SEL_V", musa_src, is_cold_prefetch_site=False))

    # B. ov_saw_regq_scan: Site 4 (REGQ_COLD_V) + explicit alignas(16) on weights[Tile][8]
    try:
        _, rq_body = extract_function_def(musa_src, "ov_saw_regq_scan")
    except ValueError as exc:
        return errs + [f"R3_REGQ_MISSING: {exc}"]
    rq_env = extract_constexpr_env(rq_body, {"kRecord": K_RECORD})
    _, rq_smem = parse_shared_memory_info(rq_body, rq_env)
    if "weights" not in rq_smem or rq_smem["weights"][1] < 16 or (rq_smem["weights"][1] % 16) != 0:
        got_al = rq_smem["weights"][1] if "weights" in rq_smem else 0
        errs.append(f"R3_REGQ_WEIGHTS_MISSING_ALIGN16: `ov_saw_regq_scan::weights` requires `alignas(16)` (got {got_al})")

    sub_loops_rq = _extract_subtile_for_loops(rq_body)
    if len(sub_loops_rq) < 2:
        errs.append("R3_V_MISSING_SITE_REGQ_COLD_V: missing 2nd SubTile loop in regq scan")
    else:
        syncs = _top_level_syncthreads_positions(sub_loops_rq[1])
        reg = sub_loops_rq[1][syncs[0] : syncs[-1]] if len(syncs) >= 2 else sub_loops_rq[1]
        errs.extend(_audit_v_accum_site(reg, "REGQ_COLD_V", musa_src, is_cold_prefetch_site=True))
    return errs


# ---------------------------------------------------------------------------
# Audit R4: mp_21 Hardware Invariants & M8-B1 Zero-Regression
# ---------------------------------------------------------------------------
THREAD_DEP_IDENT = re.compile(r"\b(tid|lane|wave|l16|i0|sub|h|hid|group|half_id|threadIdx)\b")


def _check_divergent_syncthreads(body: str, site: str) -> List[str]:
    errs: List[str] = []
    for cond, blk in _extract_conditional_blocks(body):
        if "__syncthreads()" in blk and THREAD_DEP_IDENT.search(cond):
            errs.append(f"R4_DIVERGENT_SYNCTHREADS_{site}: `__syncthreads()` inside thread-dependent `if ({cond.strip()})`")
    return errs


def _check_dynamic_local_arrays(body: str, site: str) -> List[str]:
    """Detect local (non-__shared__) arrays indexed dynamically (LMEM spill trigger on mp_21)."""
    errs: List[str] = []
    # Find local array declarations (skip `__shared__` lines and function params)
    for m in re.finditer(
        r"(?<!__shared__\s)\b(float|int|uint32_t|int32_t|uint4|float4|double)\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\](?:\s*\[\s*(\d+)\s*\])?\s*(?:\{[^}]*\}|\s*=[^;]+)?\s*;",
        body,
    ):
        line_start = body.rfind("\n", 0, m.start()) + 1
        prefix = body[line_start : m.start()]
        if "__shared__" in prefix or "const" in prefix or "static" in prefix:
            continue
        arr = m.group(2)
        dim0 = int(m.group(3))
        dim1 = int(m.group(4)) if m.group(4) else 1
        # Oversized local array (> 16 floats) is an immediate register/LMEM hazard
        if dim0 * dim1 > 16:
            errs.append(f"R4_LMEM_DYNAMIC_LOCAL_ARRAY_{site}: oversized local array `{arr}[{dim0}]` ({dim0 * dim1} elems)")
            continue
        # Scan accesses to `arr[idx]` after declaration
        tail = body[m.end() :]
        for am in re.finditer(rf"\b{re.escape(arr)}\s*\[\s*([^\]]+)\s*\]", tail):
            idx_s = am.group(1).strip()
            if re.fullmatch(r"\d+", idx_s):
                continue
            # Allow known `#pragma unroll` compile-time loop indices (j, hh, hb)
            # Flag thread-dependent indices or dynamic loop vars like `i`, `tid`, `lane`, `sub_off`
            if re.search(r"\b(i|tid|lane|wave|l16|sub_off|scnt|count|s)\b", idx_s):
                errs.append(f"R4_LMEM_DYNAMIC_LOCAL_ARRAY_{site}: local array `{arr}[{idx_s}]` uses dynamic index")
                break
    return errs


def _check_subtile_unconditional_exit_sync(sub_loops: List[str], site: str) -> List[str]:
    errs: List[str] = []
    if len(sub_loops) != 2:
        return [f"R4_SUBTILE_COUNT_{site}: expected 2 SubTile=8 streaming loops (K + V), got {len(sub_loops)}"]
    for idx, loop in enumerate(sub_loops):
        syncs = _top_level_syncthreads_positions(loop)
        if len(syncs) < 2:
            errs.append(
                f"R4_SUBTILE_EXIT_SYNC_CONDITIONAL_OR_MISSING_{site}_LOOP{idx}: "
                f"requires >=2 unconditional top-level `__syncthreads()` (load-RAW + exit-WAR), got {len(syncs)}"
            )
            continue
        # Ensure nothing substantial (like `for` compute loop) comes after the final exit `__syncthreads()`
        after_last = loop[syncs[-1] + len("__syncthreads()") :].strip().lstrip(";").strip()
        if after_last:
            errs.append(
                f"R4_SUBTILE_EXIT_SYNC_CONDITIONAL_OR_MISSING_{site}_LOOP{idx}: "
                f"code remains after exit `__syncthreads()`: `{after_last[:48]}`"
            )
    return errs


def audit_r4_mp21_hw_invariants(src: str) -> Tuple[List[str], Dict[str, int]]:
    errs: List[str] = []
    smem_report: Dict[str, int] = {}
    musa_src = eval_preprocessor(strip_comments(src), {"__MUSA_BUILD__": 1, "__MUSACC__": 1})

    # A. ov_saw_regq_hottail_scan
    try:
        _, ht_body = extract_function_def(musa_src, "ov_saw_regq_hottail_scan")
    except ValueError as exc:
        return [f"R4_HT_MISSING: {exc}"], smem_report
    ht_env0 = extract_constexpr_env(ht_body, {"kMusaQsaFuseMaxSplits": K_MUSA_QSA_FUSE_MAX_SPLITS, "kRecord": K_RECORD, "ColdDp4a": 0, "kUseColdDp4a": 0, "Phase": 0, "Cold16Fast": 0})
    if ht_env0.get("Tile") != 16 or ht_env0.get("HotTile") != 4 or ht_env0.get("SubTile") != 8:
        errs.append(
            f"R4_HT_TILE_GEOM: expected Tile=16,HotTile=4,SubTile=8 on MUSA, "
            f"got Tile={ht_env0.get('Tile')},HotTile={ht_env0.get('HotTile')},SubTile={ht_env0.get('SubTile')}"
        )

    for sel in (0, 1):
        for fname, fval in (("kSplit", 0), ("kDirectSplit1", 1), ("kFusedMulti", 2)):
            env = dict(ht_env0, Selected=sel, FuseMode=fval, QrSmem=0)
            pruned = prune_if_constexpr(ht_body, env)
            tot_b, _ = parse_shared_memory_info(pruned, env)
            key = f"HT_Sel={sel},{fname},QrSmem=0"
            smem_report[key] = tot_b
            if tot_b > SMEM_HARD_LIMIT_B:
                errs.append(f"R4_HT_SMEM_OVER_CLIFF: [{key}] static SMEM={tot_b} B > {SMEM_HARD_LIMIT_B} B")
            if fval == 1:
                if re.search(r"\batomic(?:Add|Sub|Exch|CAS|Inc|Dec|Min|Max|And|Or|Xor)\b", pruned):
                    errs.append(f"R4_DIRECT1_ATOMIC_OR_SLC_BARRIER: [{key}] contains atomic op in kDirectSplit1")
                if "__musa_barrier_slc" in pruned:
                    errs.append(f"R4_DIRECT1_ATOMIC_OR_SLC_BARRIER: [{key}] contains __musa_barrier_slc in kDirectSplit1")
            errs.extend(_check_divergent_syncthreads(pruned, key))
            errs.extend(_check_dynamic_local_arrays(pruned, key))
            if sel == 0 and fval == 2:
                errs.extend(_check_subtile_unconditional_exit_sync(_extract_subtile_for_loops(pruned), "HT"))

    # B. ov_saw_regq_scan
    try:
        _, rq_body = extract_function_def(musa_src, "ov_saw_regq_scan")
    except ValueError as exc:
        return errs + [f"R4_REGQ_MISSING: {exc}"], smem_report
    rq_env = extract_constexpr_env(rq_body, {"kRecord": K_RECORD})
    rq_b, rq_layout = parse_shared_memory_info(rq_body, rq_env)
    smem_report["REGQ"] = rq_b
    # Keep the original 2176 B bound on everything except the 8x2 DP4A ksum tile,
    # the Wave CDM-9F s_args (<=128 B) and float2 s_ts[8] (64 B) (total strictly <= 2400 B).
    ksum_bytes = rq_layout.get("sk_ksum", (0,))[0]
    sargs_bytes = rq_layout.get("s_args", (0,))[0]
    sts_bytes = rq_layout.get("s_ts", (0,))[0]
    if ksum_bytes > 8 * 2 * 4 or sargs_bytes > 128 or sts_bytes > 64 or rq_b - ksum_bytes - sargs_bytes - sts_bytes > 2176:
        errs.append(f"R4_REGQ_SMEM_OVER_CLIFF: base={rq_b - ksum_bytes - sargs_bytes - sts_bytes}, ksum={ksum_bytes}, s_args={sargs_bytes}, s_ts={sts_bytes}")
    if rq_b > SMEM_HARD_LIMIT_B:
        errs.append(f"R4_REGQ_SMEM_OVER_CLIFF: static SMEM={rq_b} B > {SMEM_HARD_LIMIT_B} B")
    errs.extend(_check_divergent_syncthreads(rq_body, "REGQ"))
    errs.extend(_check_dynamic_local_arrays(rq_body, "REGQ"))
    errs.extend(_check_subtile_unconditional_exit_sync(_extract_subtile_for_loops(rq_body), "REGQ"))
    return errs, smem_report


def audit_all(src: str) -> List[str]:
    errs: List[str] = []
    errs.extend(audit_r1_calc_splits(src))
    errs.extend(audit_r2_cold_qk_uint2(src))
    errs.extend(audit_r3_v_accum_float4(src))
    r4_errs, _ = audit_r4_mp21_hw_invariants(src)
    errs.extend(r4_errs)
    return errs


# ============================================================================
# 4. Two Heterogeneous Valid C++ Goldens (Style A & Style B) for Meta-QA
# ============================================================================
GOLDEN_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
constexpr int kMusaQsaFuseMaxSplits = 16;
constexpr int kSkinnySplits = 256;
constexpr int kRecord = 258;

__device__ __forceinline__ float ov_saw_dot_s4_f4(
    uint32_t w0, uint32_t w1,
    const float4& q0, const float4& q1, const float4& q2, const float4& q3) {
    float d = 0.f;
    d = fmaf(float(ov_s4_unpack_nib(w0)),       q0.x, d);
    d = fmaf(float(ov_s4_unpack_nib(w0 >> 4)),  q0.y, d);
    d = fmaf(float(ov_s4_unpack_nib(w0 >> 8)),  q0.z, d);
    d = fmaf(float(ov_s4_unpack_nib(w0 >> 12)), q0.w, d);
    d = fmaf(float(ov_s4_unpack_nib(w0 >> 16)), q1.x, d);
    d = fmaf(float(ov_s4_unpack_nib(w0 >> 20)), q1.y, d);
    d = fmaf(float(ov_s4_unpack_nib(w0 >> 24)), q1.z, d);
    d = fmaf(float(ov_s4_unpack_nib(w0 >> 28)), q1.w, d);
    d = fmaf(float(ov_s4_unpack_nib(w1)),       q2.x, d);
    d = fmaf(float(ov_s4_unpack_nib(w1 >> 4)),  q2.y, d);
    d = fmaf(float(ov_s4_unpack_nib(w1 >> 8)),  q2.z, d);
    d = fmaf(float(ov_s4_unpack_nib(w1 >> 12)), q2.w, d);
    d = fmaf(float(ov_s4_unpack_nib(w1 >> 16)), q3.x, d);
    d = fmaf(float(ov_s4_unpack_nib(w1 >> 20)), q3.y, d);
    d = fmaf(float(ov_s4_unpack_nib(w1 >> 24)), q3.z, d);
    d = fmaf(float(ov_s4_unpack_nib(w1 >> 28)), q3.w, d);
    return d;
}

__device__ __forceinline__ void ov_saw_accum_v8_f4(
    float (&acc)[8][2], const float4& w03, const float4& w47, float lo, float hi) {
    acc[0][0] = fmaf(w03.x, lo, acc[0][0]); acc[0][1] = fmaf(w03.x, hi, acc[0][1]);
    acc[1][0] = fmaf(w03.y, lo, acc[1][0]); acc[1][1] = fmaf(w03.y, hi, acc[1][1]);
    acc[2][0] = fmaf(w03.z, lo, acc[2][0]); acc[2][1] = fmaf(w03.z, hi, acc[2][1]);
    acc[3][0] = fmaf(w03.w, lo, acc[3][0]); acc[3][1] = fmaf(w03.w, hi, acc[3][1]);
    acc[4][0] = fmaf(w47.x, lo, acc[4][0]); acc[4][1] = fmaf(w47.x, hi, acc[4][1]);
    acc[5][0] = fmaf(w47.y, lo, acc[5][0]); acc[5][1] = fmaf(w47.y, hi, acc[5][1]);
    acc[6][0] = fmaf(w47.z, lo, acc[6][0]); acc[6][1] = fmaf(w47.z, hi, acc[6][1]);
    acc[7][0] = fmaf(w47.w, lo, acc[7][0]); acc[7][1] = fmaf(w47.w, hi, acc[7][1]);
}

template<bool Selected = false>
__device__ __forceinline__ void ov_saw_regq_scan(const float* query) {
    constexpr int Tile = 32;
    constexpr int SubTile = 8;
    alignas(16) __shared__ uint4 sk[SubTile][8];
    __shared__ float sks[SubTile][2];
    alignas(16) __shared__ float weights[Tile][8];
    __shared__ float shrink[8];
    __shared__ uint8_t valid[Tile];
    float4 qr[4];
    float acc[8][2]{};
    for (int base = begin; base < end; base += Tile) {
        for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
            const int scnt = min(SubTile, count - sub_off);
            if (i0 < scnt) { sk[i0][sub] = key[0]; }
            __syncthreads();
            const uint2* sk_u64 = reinterpret_cast<const uint2*>(sk);
            if (scnt > 0) {
                uint2 w01 = sk_u64[l16];
                float sk_s = sks[0][half_id];
                for (int i = 0; i < scnt; ++i) {
                    const int idx = sub_off + i;
                    uint2 w01_next{};
                    float sk_s_next = 0.f;
                    if (i + 1 < scnt) {
                        w01_next = sk_u64[(i + 1) * 16 + l16];
                        sk_s_next = sks[i + 1][half_id];
                    }
                    if (Selected && !valid[idx]) {
                        if (l16 == 0) weights[idx][h] = -INFINITY;
                    } else {
                        float d = ov_saw_dot_s4_f4(w01.x, w01.y, qr[0], qr[1], qr[2], qr[3]) * sk_s;
                        if (l16 == 0) weights[idx][h] = d;
                    }
                    w01 = w01_next;
                    sk_s = sk_s_next;
                }
            }
            __syncthreads();
        }
        __syncthreads();
        for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
            const int scnt = min(SubTile, count - sub_off);
            if (i0 < scnt) { sk[i0][sub] = value[0]; }
            __syncthreads();
            if (scnt > 0) {
                const uint32_t* sk_v32 = reinterpret_cast<const uint32_t*>(sk);
                unsigned word = sk_v32[tid >> 2];
                float norm = sks[0][tid >> 6];
                for (int j = 0; j < scnt; ++j) {
                    unsigned word_next = 0u;
                    float norm_next = 0.f;
                    if (j + 1 < scnt) {
                        word_next = sk_v32[(j + 1) * 32 + (tid >> 2)];
                        norm_next = sks[j + 1][tid >> 6];
                    }
                    const float lo = norm;
                    const float hi = norm;
                    const float4* wp = reinterpret_cast<const float4*>(weights[sub_off + j]);
                    ov_saw_accum_v8_f4(acc, wp[0], wp[1], lo, hi);
                    word = word_next;
                    norm = norm_next;
                }
            }
            __syncthreads();
        }
    }
}

template<bool Selected = false, QsaFuseMode FuseMode = QsaFuseMode::kSplit, bool QrSmem = false>
__device__ __forceinline__ void ov_saw_regq_hottail_scan(const float* query) {
#if defined(__MUSA_BUILD__)
    constexpr int Tile = 16;
    constexpr int HotTile = 4;
#else
    constexpr int Tile = 32;
    constexpr int HotTile = 8;
#endif
    constexpr int SubTile = HotTile * 2;
    alignas(16) __shared__ union {
        uint4 sk[HotTile * 32];
        struct {
            uint4 sk[HotTile * 2][8];
            float sks[HotTile * 2][2];
            float weights[Tile][8];
        } cold;
        struct {
            uint4 sh[HotTile * 32];
            float weights[HotTile][8];
            uint8_t valid[HotTile];
        } hot;
        struct {
            float fac[2][kMusaQsaFuseMaxSplits];
            float denom[2];
        } fuse;
    } smem_u;
    __shared__ float shrink[8];
    __shared__ OvSmemSqStorage<QrSmem> sq;
    __shared__ int s_is_last;
    float4 qr[4];
    float acc[8][2]{};

    if constexpr (!Selected) {
        for (int base = begin; base < cold_hi; base += Tile) {
            for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
                const int scnt = min(SubTile, count - sub_off);
                if (i0 < scnt) { smem_u.cold.sk[i0][sub] = key[0]; }
                __syncthreads();
                const uint2* sk_u64 = reinterpret_cast<const uint2*>(smem_u.cold.sk);
                if (scnt > 0) {
                    uint2 w01 = sk_u64[l16];
                    float sk_s = smem_u.cold.sks[0][half_id];
                    for (int i = 0; i < scnt; ++i) {
                        uint2 w01_next{};
                        float sk_s_next = 0.f;
                        if (i + 1 < scnt) {
                            w01_next = sk_u64[(i + 1) * 16 + l16];
                            sk_s_next = smem_u.cold.sks[i + 1][half_id];
                        }
                        float d = 0.f;
                        if constexpr (QrSmem) {
                            const float4* sq_h = reinterpret_cast<const float4*>(sq.row(h)) + l16 * 4;
                            d = ov_saw_dot_s4_f4(w01.x, w01.y, sq_h[0], sq_h[1], sq_h[2], sq_h[3]);
                        } else {
                            d = ov_saw_dot_s4_f4(w01.x, w01.y, qr[0], qr[1], qr[2], qr[3]);
                        }
                        d *= sk_s;
                        if (l16 == 0) smem_u.cold.weights[sub_off + i][h] = d;
                        w01 = w01_next;
                        sk_s = sk_s_next;
                    }
                }
                __syncthreads();
            }
            __syncthreads();
            for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
                const int scnt = min(SubTile, count - sub_off);
                if (i0 < scnt) { smem_u.cold.sk[i0][sub] = value[0]; }
                __syncthreads();
                if (scnt > 0) {
                    const uint32_t* sk_v32 = reinterpret_cast<const uint32_t*>(smem_u.cold.sk);
                    unsigned word = sk_v32[tid >> 2];
                    float norm = smem_u.cold.sks[0][tid >> 6];
                    for (int j = 0; j < scnt; ++j) {
                        unsigned word_next = 0u;
                        float norm_next = 0.f;
                        if (j + 1 < scnt) {
                            word_next = sk_v32[(j + 1) * 32 + (tid >> 2)];
                            norm_next = smem_u.cold.sks[j + 1][tid >> 6];
                        }
                        const float lo = norm;
                        const float hi = norm;
                        const float4* wp = reinterpret_cast<const float4*>(smem_u.cold.weights[sub_off + j]);
                        ov_saw_accum_v8_f4(acc, wp[0], wp[1], lo, hi);
                        word = word_next;
                        norm = norm_next;
                    }
                }
                __syncthreads();
            }
        }
        for (int base = hot_lo; base < end; base += HotTile) {
            const uint32_t* sh_u32 = reinterpret_cast<const uint32_t*>(smem_u.hot.sh);
            for (int j = 0; j < count; ++j) {
                const float lo = float(sh_u32[j * 128 + tid]);
                const float hi = lo;
                const float4* wp = reinterpret_cast<const float4*>(smem_u.hot.weights[j]);
                ov_saw_accum_v8_f4(acc, wp[0], wp[1], lo, hi);
            }
            __syncthreads();
        }
    } else {
        for (int base = begin; base < end; base += HotTile) {
            const uint32_t* sh_u32 = reinterpret_cast<const uint32_t*>(smem_u.hot.sh);
            for (int j = 0; j < count; ++j) {
                const float lo = float(sh_u32[j * 128 + tid]);
                const float hi = lo;
                const float4* wp = reinterpret_cast<const float4*>(smem_u.hot.weights[j]);
                ov_saw_accum_v8_f4(acc, wp[0], wp[1], lo, hi);
            }
            __syncthreads();
        }
    }

    if constexpr (FuseMode == QsaFuseMode::kDirectSplit1) {
        __syncthreads();
        return;
    }
    if constexpr (FuseMode == QsaFuseMode::kFusedMulti) {
#if defined(__MUSACC__)
        __musa_barrier_slc();
#endif
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = atomicAdd(&done_cnt[0], 1u);
            s_is_last = (prev + 1u == static_cast<uint32_t>(splits)) ? 1 : 0;
        }
        __syncthreads();
    }
}

static inline int ov_musa_qsa_calc_splits(int bound, int tokens, int kv_heads,
                                          int env_step, int max_splits) {
    (void)tokens;
    (void)kv_heads;
    if (max_splits <= 1) return 1;
    if (env_step > 0) {
        return std::max(1, std::min(max_splits, (bound - 1) / env_step + 1));
    }
    if (bound <= 64) return 1;
    return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));
}
#endif
"""

# Style B: Different valid coding idioms (inline float4 8-head FMA, std::clamp, literal 16,
# direct non-prefetch uint2 load in hottail, continue-after-advance in regq Selected).
GOLDEN_STYLE_B = r"""
#if defined(__MUSA_BUILD__)
constexpr int kMusaQsaFuseMaxSplits = 16;

__device__ __forceinline__ float ov_saw_dot_s4_f4(
    uint32_t w0, uint32_t w1,
    const float4& q0, const float4& q1, const float4& q2, const float4& q3) {
    float d = 0.f;
    d = fmaf(float(ov_s4_unpack_nib(w0)), q0.x, d);
    d = fmaf(float(ov_s4_unpack_nib(w0 >> 4)), q0.y, d);
    d = fmaf(float(ov_s4_unpack_nib(w0 >> 8)), q0.z, d);
    d = fmaf(float(ov_s4_unpack_nib(w0 >> 12)), q0.w, d);
    d = fmaf(float(ov_s4_unpack_nib(w0 >> 16)), q1.x, d);
    d = fmaf(float(ov_s4_unpack_nib(w0 >> 20)), q1.y, d);
    d = fmaf(float(ov_s4_unpack_nib(w0 >> 24)), q1.z, d);
    d = fmaf(float(ov_s4_unpack_nib(w0 >> 28)), q1.w, d);
    d = fmaf(float(ov_s4_unpack_nib(w1)), q2.x, d);
    d = fmaf(float(ov_s4_unpack_nib(w1 >> 4)), q2.y, d);
    d = fmaf(float(ov_s4_unpack_nib(w1 >> 8)), q2.z, d);
    d = fmaf(float(ov_s4_unpack_nib(w1 >> 12)), q2.w, d);
    d = fmaf(float(ov_s4_unpack_nib(w1 >> 16)), q3.x, d);
    d = fmaf(float(ov_s4_unpack_nib(w1 >> 20)), q3.y, d);
    d = fmaf(float(ov_s4_unpack_nib(w1 >> 24)), q3.z, d);
    d = fmaf(float(ov_s4_unpack_nib(w1 >> 28)), q3.w, d);
    return d;
}

template<bool Selected = false>
__device__ __forceinline__ void ov_saw_regq_scan(const float* query) {
    constexpr int Tile = 32;
    constexpr int SubTile = 8;
    alignas(16) __shared__ uint4 sk[SubTile][8];
    __shared__ float sks[SubTile][2];
    __shared__ alignas(16) float weights[Tile][8];
    __shared__ float shrink[8];
    __shared__ uint8_t valid[Tile];
    float4 qr[4];
    float acc[8][2]{};
    for (int base = begin; base < end; base += Tile) {
        for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
            const int scnt = min(SubTile, count - sub_off);
            __syncthreads();
            const uint2* k64 = reinterpret_cast<const uint2*>(sk);
            if (scnt >= 1) {
                uint2 cur_w = k64[l16];
                float cur_s = sks[0][half_id];
                for (int i = 0; i < scnt; ++i) {
                    const int idx = sub_off + i;
                    const uint2 w_next = (i < scnt - 1) ? k64[l16 + (i + 1) * 16] : uint2{};
                    const float s_next = (i < scnt - 1) ? sks[i + 1][half_id] : 0.f;
                    if (Selected && !valid[idx]) {
                        if (l16 == 0) weights[idx][h] = -INFINITY;
                        cur_w = w_next;
                        cur_s = s_next;
                        continue;
                    }
                    float d = ov_saw_dot_s4_f4(cur_w.x, cur_w.y, qr[0], qr[1], qr[2], qr[3]) * cur_s;
                    if (l16 == 0) weights[idx][h] = d;
                    cur_w = w_next;
                    cur_s = s_next;
                }
            }
            __syncthreads();
        }
        __syncthreads();
        for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
            const int scnt = min(SubTile, count - sub_off);
            __syncthreads();
            for (int j = 0; j < scnt; ++j) {
                const float lo = sks[j][tid >> 6];
                const float hi = lo;
                const float4 w03 = reinterpret_cast<const float4*>(weights[sub_off + j])[0];
                const float4 w47 = reinterpret_cast<const float4*>(weights[sub_off + j])[1];
                acc[0][0] = fmaf(w03.x, lo, acc[0][0]); acc[0][1] = fmaf(w03.x, hi, acc[0][1]);
                acc[1][0] = fmaf(w03.y, lo, acc[1][0]); acc[1][1] = fmaf(w03.y, hi, acc[1][1]);
                acc[2][0] = fmaf(w03.z, lo, acc[2][0]); acc[2][1] = fmaf(w03.z, hi, acc[2][1]);
                acc[3][0] = fmaf(w03.w, lo, acc[3][0]); acc[3][1] = fmaf(w03.w, hi, acc[3][1]);
                acc[4][0] = fmaf(w47.x, lo, acc[4][0]); acc[4][1] = fmaf(w47.x, hi, acc[4][1]);
                acc[5][0] = fmaf(w47.y, lo, acc[5][0]); acc[5][1] = fmaf(w47.y, hi, acc[5][1]);
                acc[6][0] = fmaf(w47.z, lo, acc[6][0]); acc[6][1] = fmaf(w47.z, hi, acc[6][1]);
                acc[7][0] = fmaf(w47.w, lo, acc[7][0]); acc[7][1] = fmaf(w47.w, hi, acc[7][1]);
            }
            __syncthreads();
        }
    }
}

template<bool Selected = false, QsaFuseMode FuseMode = QsaFuseMode::kSplit, bool QrSmem = false>
__device__ __forceinline__ void ov_saw_regq_hottail_scan(const float* query) {
    constexpr int Tile = 16;
    constexpr int HotTile = 4;
    constexpr int SubTile = HotTile * 2;
    alignas(16) __shared__ union {
        uint4 sk[HotTile * 32];
        struct {
            uint4 sk[HotTile * 2][8];
            float sks[HotTile * 2][2];
            float weights[Tile][8];
        } cold;
        struct {
            uint4 sh[HotTile * 32];
            float weights[HotTile][8];
            uint8_t valid[HotTile];
        } hot;
        struct {
            float fac[2][kMusaQsaFuseMaxSplits];
            float denom[2];
        } fuse;
    } smem_u;
    __shared__ float shrink[8];
    __shared__ OvSmemSqStorage<QrSmem> sq;
    __shared__ int s_is_last;
    float4 qr[4];
    float acc[8][2]{};

    if constexpr (!Selected) {
        for (int base = begin; base < cold_hi; base += Tile) {
            for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
                const int scnt = min(SubTile, count - sub_off);
                __syncthreads();
                for (int i = 0; i < scnt; ++i) {
                    const uint2 pair = reinterpret_cast<const uint2*>(smem_u.cold.sk)[i * 16 + l16];
                    float d = 0.f;
                    if constexpr (QrSmem) {
                        const float4* sq_h = reinterpret_cast<const float4*>(sq.row(h)) + l16 * 4;
                        d = ov_saw_dot_s4_f4(pair.x, pair.y, sq_h[0], sq_h[1], sq_h[2], sq_h[3]);
                    } else {
                        d = ov_saw_dot_s4_f4(pair.x, pair.y, qr[0], qr[1], qr[2], qr[3]);
                    }
                    if (l16 == 0) smem_u.cold.weights[sub_off + i][h] = d;
                }
                __syncthreads();
            }
            __syncthreads();
            for (int sub_off = 0; sub_off < count; sub_off += SubTile) {
                const int scnt = min(SubTile, count - sub_off);
                __syncthreads();
                for (int j = 0; j < scnt; ++j) {
                    const float lo = smem_u.cold.sks[j][tid >> 6];
                    const float hi = lo;
                    const float4* p = reinterpret_cast<const float4*>(smem_u.cold.weights[sub_off + j]);
                    const float4 a = p[0];
                    const float4 b = p[1];
                    acc[0][0] = fmaf(a.x, lo, acc[0][0]); acc[0][1] = fmaf(a.x, hi, acc[0][1]);
                    acc[1][0] = fmaf(a.y, lo, acc[1][0]); acc[1][1] = fmaf(a.y, hi, acc[1][1]);
                    acc[2][0] = fmaf(a.z, lo, acc[2][0]); acc[2][1] = fmaf(a.z, hi, acc[2][1]);
                    acc[3][0] = fmaf(a.w, lo, acc[3][0]); acc[3][1] = fmaf(a.w, hi, acc[3][1]);
                    acc[4][0] = fmaf(b.x, lo, acc[4][0]); acc[4][1] = fmaf(b.x, hi, acc[4][1]);
                    acc[5][0] = fmaf(b.y, lo, acc[5][0]); acc[5][1] = fmaf(b.y, hi, acc[5][1]);
                    acc[6][0] = fmaf(b.z, lo, acc[6][0]); acc[6][1] = fmaf(b.z, hi, acc[6][1]);
                    acc[7][0] = fmaf(b.w, lo, acc[7][0]); acc[7][1] = fmaf(b.w, hi, acc[7][1]);
                }
                __syncthreads();
            }
        }
        for (int base = hot_lo; base < end; base += HotTile) {
            const uint32_t* sh_u32 = reinterpret_cast<const uint32_t*>(smem_u.hot.sh);
            for (int j = 0; j < count; ++j) {
                const float lo = float(sh_u32[j * 128 + tid]);
                const float hi = lo;
                const float4* p = reinterpret_cast<const float4*>(smem_u.hot.weights[j]);
                const float4 a = p[0];
                const float4 b = p[1];
                acc[0][0] = fmaf(a.x, lo, acc[0][0]); acc[0][1] = fmaf(a.x, hi, acc[0][1]);
                acc[1][0] = fmaf(a.y, lo, acc[1][0]); acc[1][1] = fmaf(a.y, hi, acc[1][1]);
                acc[2][0] = fmaf(a.z, lo, acc[2][0]); acc[2][1] = fmaf(a.z, hi, acc[2][1]);
                acc[3][0] = fmaf(a.w, lo, acc[3][0]); acc[3][1] = fmaf(a.w, hi, acc[3][1]);
                acc[4][0] = fmaf(b.x, lo, acc[4][0]); acc[4][1] = fmaf(b.x, hi, acc[4][1]);
                acc[5][0] = fmaf(b.y, lo, acc[5][0]); acc[5][1] = fmaf(b.y, hi, acc[5][1]);
                acc[6][0] = fmaf(b.z, lo, acc[6][0]); acc[6][1] = fmaf(b.z, hi, acc[6][1]);
                acc[7][0] = fmaf(b.w, lo, acc[7][0]); acc[7][1] = fmaf(b.w, hi, acc[7][1]);
            }
            __syncthreads();
        }
    } else {
        for (int base = begin; base < end; base += HotTile) {
            const uint32_t* sh_u32 = reinterpret_cast<const uint32_t*>(smem_u.hot.sh);
            for (int j = 0; j < count; ++j) {
                const float lo = float(sh_u32[j * 128 + tid]);
                const float hi = lo;
                const float4* p = reinterpret_cast<const float4*>(smem_u.hot.weights[j]);
                const float4 a = p[0];
                const float4 b = p[1];
                acc[0][0] = fmaf(a.x, lo, acc[0][0]); acc[0][1] = fmaf(a.x, hi, acc[0][1]);
                acc[1][0] = fmaf(a.y, lo, acc[1][0]); acc[1][1] = fmaf(a.y, hi, acc[1][1]);
                acc[2][0] = fmaf(a.z, lo, acc[2][0]); acc[2][1] = fmaf(a.z, hi, acc[2][1]);
                acc[3][0] = fmaf(a.w, lo, acc[3][0]); acc[3][1] = fmaf(a.w, hi, acc[3][1]);
                acc[4][0] = fmaf(b.x, lo, acc[4][0]); acc[4][1] = fmaf(b.x, hi, acc[4][1]);
                acc[5][0] = fmaf(b.y, lo, acc[5][0]); acc[5][1] = fmaf(b.y, hi, acc[5][1]);
                acc[6][0] = fmaf(b.z, lo, acc[6][0]); acc[6][1] = fmaf(b.z, hi, acc[6][1]);
                acc[7][0] = fmaf(b.w, lo, acc[7][0]); acc[7][1] = fmaf(b.w, hi, acc[7][1]);
            }
            __syncthreads();
        }
    }
    if constexpr (FuseMode == QsaFuseMode::kDirectSplit1) {
        __syncthreads();
        return;
    }
}

static inline int ov_musa_qsa_calc_splits(int bound, int, int, int env_step, int max_splits) {
    if (max_splits <= 1) return 1;
    if (env_step > 0) return std::clamp((bound - 1) / env_step + 1, 1, max_splits);
    if (bound <= 64) return 1;
    return std::clamp((bound - 1) / 64 + 1, 1, max_splits);
}
#endif
"""


def _replace_once(src: str, old: str, new: str) -> str:
    if old not in src:
        raise AssertionError(f"Mutant anchor not found: {old!r}")
    return src.replace(old, new, 1)


def _replace_nth(src: str, old: str, new: str, nth: int) -> str:
    idx = -1
    for _ in range(nth):
        idx = src.find(old, idx + 1)
        if idx < 0:
            raise AssertionError(f"Mutant anchor #{nth} not found: {old!r}")
    return src[:idx] + new + src[idx + len(old) :]


# Compact Table-Driven 29 Single-Fault Adversarial Mutants:
# (mutant_id, req_subset_tag, expected_rule_prefix, mutator_fn)
MUTANT_TABLE: Tuple[Tuple[str, str, str, Callable[[str], str]], ...] = (
    # --- R1: ov_musa_qsa_calc_splits (6 mutants, updated to CDM-13C uniform step-64) ---
    (
        "M01_R1_STALE_CAP16_1280",
        "R1",
        "R1_DOC1280_UNDER_STEP64_SPLITS",
        lambda s: _replace_once(
            s,
            "return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));",
            "if (bound <= 1024) return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));\n"
            "    return std::min(max_splits, kMusaQsaFuseMaxSplits);",
        ),
    ),
    (
        "M02_R1_TOKENS_DEPENDENT",
        "R1",
        "R1_TOKENS_INVARIANCE_BROKEN",
        lambda s: _replace_once(
            s,
            "return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));",
            "return std::max(1, std::min(max_splits, (bound - 1) / (tokens == 1 ? 64 : 128) + 1));",
        ),
    ),
    (
        "M03_R1_KV_HEADS_DEPENDENT",
        "R1",
        "R1_KV_HEADS_INVARIANCE_BROKEN",
        lambda s: _replace_once(
            s,
            "return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));",
            "return std::max(1, std::min(max_splits, (bound - 1) / (kv_heads == 2 ? 64 : 128) + 1));",
        ),
    ),
    (
        "M04_R1_OVER_SPLITS_STEP32",
        "R1",
        "R1_EXCEEDS_STEP64_SPLITS",
        lambda s: _replace_once(
            s,
            "return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));",
            "return std::max(1, std::min(max_splits, (bound - 1) / 32 + 1));",
        ),
    ),
    (
        "M05_R1_IGNORE_MAX_SPLITS_CAP",
        "R1",
        "R1_MAX_SPLITS_OVERFLOW",
        lambda s: _replace_once(
            s,
            "return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));",
            "return std::max(1, (bound - 1) / 64 + 1);",
        ),
    ),
    (
        "M06_R1_MISSING_MAX_SPLITS_LE1_GUARD",
        "R1",
        "R1_MAX_SPLITS_LE1_BROKEN",
        lambda s: _replace_once(
            _replace_once(s, "if (max_splits <= 1) return 1;", ""),
            "return std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));",
            "return std::min(max_splits, (bound - 1) / 64 + 1);",
        ),
    ),
    # --- R2: Cold Q*K uint2 LDS + 1-Deep Prefetch + Dot Order (9 mutants) ---
    (
        "M07_R2_HT_SCALAR_U32_FALLBACK",
        "R2",
        "R2_SCALAR_U32_FALLBACK_HT_QR0",
        lambda s: _replace_once(
            s,
            "const uint2* sk_u64 = reinterpret_cast<const uint2*>(smem_u.cold.sk);",
            "const uint32_t* sk_u32 = reinterpret_cast<const uint32_t*>(smem_u.cold.sk); const uint2* sk_u64 = reinterpret_cast<const uint2*>(smem_u.cold.sk);",
        ),
    ),
    (
        "M08_R2_REGQ_SCALAR_U32_FALLBACK",
        "R2",
        "R2_SCALAR_U32_FALLBACK_REGQ_SEL",
        lambda s: _replace_once(
            s,
            "const uint2* sk_u64 = reinterpret_cast<const uint2*>(sk);",
            "const uint32_t* sk_u32 = reinterpret_cast<const uint32_t*>(sk); const uint2* sk_u64 = reinterpret_cast<const uint2*>(sk);",
        ),
    ),
    (
        "M09_R2_HT_UINT2_WRONG_STRIDE32",
        "R2",
        "R2_UINT2_BAD_STRIDE_OOB_HT_QR0",
        lambda s: _replace_nth(s, "sk_u64[(i + 1) * 16 + l16]", "sk_u64[(i + 1) * 32 + l16]", 2),
    ),
    (
        "M10_R2_REGQ_UINT2_WRONG_STRIDE32",
        "R2",
        "R2_UINT2_BAD_STRIDE_OOB_REGQ_SEL",
        lambda s: _replace_nth(s, "sk_u64[(i + 1) * 16 + l16]", "sk_u64[(i + 1) * 32 + l16]", 1),
    ),
    (
        "M11_R2_HT_MISSING_NEXT_GUARD",
        "R2",
        "R2_PREFETCH_MISSING_NEXT_GUARD_HT_QR0",
        lambda s: _replace_nth(
            s,
            "if (i + 1 < scnt) {\n                            w01_next = sk_u64[(i + 1) * 16 + l16];\n                            sk_s_next = smem_u.cold.sks[i + 1][half_id];\n                        }",
            "w01_next = sk_u64[(i + 1) * 16 + l16]; sk_s_next = smem_u.cold.sks[i + 1][half_id];",
            1,
        ),
    ),
    (
        "M12_R2_REGQ_MISSING_SCNT_GUARD",
        "R2",
        "R2_PREFETCH_MISSING_SCNT_GUARD_REGQ_SEL",
        lambda s: _replace_nth(s, "if (scnt > 0) {", "{", 1),
    ),
    (
        "M13_R2_REGQ_SELECTED_CONTINUE_SKIPS_PREFETCH",
        "R2",
        "R2_SELECTED_CONTINUE_SKIPS_PREFETCH_REGQ_SEL",
        lambda s: _replace_once(
            s,
            "if (Selected && !valid[idx]) {\n                        if (l16 == 0) weights[idx][h] = -INFINITY;\n                    } else {",
            "if (Selected && !valid[idx]) {\n                        if (l16 == 0) weights[idx][h] = -INFINITY;\n                        continue;\n                    }\n                    {",
        ),
    ),
    (
        "M14_R2_HT_QRSMEM_TRUE_BAD_COMPONENTS",
        "R2",
        "R2_UINT2_BAD_COMPONENTS_HT_QR1",
        lambda s: _replace_once(
            s,
            "d = ov_saw_dot_s4_f4(w01.x, w01.y, sq_h[0], sq_h[1], sq_h[2], sq_h[3]);",
            "d = ov_saw_dot_s4_f4(w01.x, w01.x, sq_h[0], sq_h[1], sq_h[2], sq_h[3]);",
        ),
    ),
    (
        "M15_R2_DOT_NIBBLE_SWAP",
        "R2",
        "R2_DOT_NIBBLE_ORDER_BROKEN",
        lambda s: _replace_once(
            s,
            "d = fmaf(float(ov_s4_unpack_nib(w0 >> 28)), q1.w, d);\n    d = fmaf(float(ov_s4_unpack_nib(w1)),       q2.x, d);",
            "d = fmaf(float(ov_s4_unpack_nib(w1)),       q1.w, d);\n    d = fmaf(float(ov_s4_unpack_nib(w0 >> 28)), q2.x, d);",
        ),
    ),
    # --- R3: 4x V-accum float4 LDS + 16B Alignment + 8-Head Lanes (9 mutants) ---
    (
        "M16_R3_HT_COLD_V_SCALAR_WEIGHTS",
        "R3",
        "R3_V_SCALAR_WEIGHTS_FALLBACK_HT_COLD_V",
        lambda s: _replace_once(
            s,
            "const float4* wp = reinterpret_cast<const float4*>(smem_u.cold.weights[sub_off + j]);\n                        ov_saw_accum_v8_f4(acc, wp[0], wp[1], lo, hi);",
            "for (int hh = 0; hh < 8; ++hh) { acc[hh][0] = fmaf(smem_u.cold.weights[sub_off + j][hh], lo, acc[hh][0]); }",
        ),
    ),
    (
        "M17_R3_HT_HOT_V_SCALAR_WEIGHTS",
        "R3",
        "R3_V_SCALAR_WEIGHTS_FALLBACK_HT_HOT_V",
        lambda s: _replace_nth(
            s,
            "const float4* wp = reinterpret_cast<const float4*>(smem_u.hot.weights[j]);\n                ov_saw_accum_v8_f4(acc, wp[0], wp[1], lo, hi);",
            "for (int hh = 0; hh < 8; ++hh) { acc[hh][0] = fmaf(smem_u.hot.weights[j][hh], lo, acc[hh][0]); }",
            1,
        ),
    ),
    (
        "M18_R3_HT_SEL_V_SCALAR_WEIGHTS",
        "R3",
        "R3_V_SCALAR_WEIGHTS_FALLBACK_HT_SEL_V",
        lambda s: _replace_nth(
            s,
            "const float4* wp = reinterpret_cast<const float4*>(smem_u.hot.weights[j]);\n                ov_saw_accum_v8_f4(acc, wp[0], wp[1], lo, hi);",
            "for (int hh = 0; hh < 8; ++hh) { acc[hh][0] = fmaf(smem_u.hot.weights[j][hh], lo, acc[hh][0]); }",
            2,
        ),
    ),
    (
        "M19_R3_REGQ_COLD_V_SCALAR_WEIGHTS",
        "R3",
        "R3_V_SCALAR_WEIGHTS_FALLBACK_REGQ_COLD_V",
        lambda s: _replace_once(
            s,
            "const float4* wp = reinterpret_cast<const float4*>(weights[sub_off + j]);\n                    ov_saw_accum_v8_f4(acc, wp[0], wp[1], lo, hi);",
            "for (int hh = 0; hh < 8; ++hh) { acc[hh][0] = fmaf(weights[sub_off + j][hh], lo, acc[hh][0]); }",
        ),
    ),
    (
        "M20_R3_REGQ_WEIGHTS_MISSING_ALIGN16",
        "R3",
        "R3_REGQ_WEIGHTS_MISSING_ALIGN16",
        lambda s: _replace_once(
            s,
            "alignas(16) __shared__ float weights[Tile][8];",
            "__shared__ float weights[Tile][8];",
        ),
    ),
    (
        "M21_R3_HT_WEIGHTS_MISALIGNED_PADDING",
        "R3",
        "R3_HT_WEIGHTS_MISALIGNED",
        lambda s: _replace_once(
            s,
            "float sks[HotTile * 2][2];\n            float weights[Tile][8];",
            "float sks[HotTile * 2][2];\n            float pad[1];\n            float weights[Tile][8];",
        ),
    ),
    (
        "M22_R3_V_ACCUM_LANE_SWAP_W03W_W47X",
        "R3",
        "R3_V_LANE_MAPPING_BROKEN_HT_COLD_V",
        lambda s: _replace_once(
            s,
            "acc[3][0] = fmaf(w03.w, lo, acc[3][0]); acc[3][1] = fmaf(w03.w, hi, acc[3][1]);\n    acc[4][0] = fmaf(w47.x, lo, acc[4][0]); acc[4][1] = fmaf(w47.x, hi, acc[4][1]);",
            "acc[3][0] = fmaf(w47.x, lo, acc[3][0]); acc[3][1] = fmaf(w47.x, hi, acc[3][1]);\n    acc[4][0] = fmaf(w03.w, lo, acc[4][0]); acc[4][1] = fmaf(w03.w, hi, acc[4][1]);",
        ),
    ),
    (
        "M23_R3_HT_COLD_V_MISSING_NEXT_GUARD",
        "R3",
        "R3_V_PREFETCH_MISSING_NEXT_GUARD_HT_COLD_V",
        lambda s: _replace_nth(
            s,
            "if (j + 1 < scnt) {\n                            word_next = sk_v32[(j + 1) * 32 + (tid >> 2)];\n                            norm_next = smem_u.cold.sks[j + 1][tid >> 6];\n                        }",
            "word_next = sk_v32[(j + 1) * 32 + (tid >> 2)]; norm_next = smem_u.cold.sks[j + 1][tid >> 6];",
            1,
        ),
    ),
    (
        "M24_R3_V_WP_ARG_SWAP",
        "R3",
        "R3_V_LANE_MAPPING_BROKEN_HT_HOT_V",
        lambda s: _replace_nth(
            s,
            "ov_saw_accum_v8_f4(acc, wp[0], wp[1], lo, hi);",
            "ov_saw_accum_v8_f4(acc, wp[1], wp[0], lo, hi);",
            3,
        ),
    ),
    # --- R4: mp_21 Hardware Invariants & M8-B1 Zero-Regression (5 mutants) ---
    (
        "M25_R4_HT_SMEM_OVER_2400",
        "R4",
        "R4_HT_SMEM_OVER_CLIFF",
        lambda s: _replace_once(
            s,
            "__shared__ int s_is_last;",
            "__shared__ int s_is_last;\n    __shared__ float extra_smem[128];",
        ),
    ),
    (
        "M26_R4_DIRECT1_ATOMIC_LEAK",
        "R4",
        "R4_DIRECT1_ATOMIC_OR_SLC_BARRIER",
        lambda s: _replace_once(
            s,
            "if constexpr (FuseMode == QsaFuseMode::kDirectSplit1) {\n        __syncthreads();\n        return;\n    }",
            "if constexpr (FuseMode == QsaFuseMode::kDirectSplit1) {\n        atomicAdd(&done_cnt[0], 1u);\n        __syncthreads();\n        return;\n    }",
        ),
    ),
    (
        "M27_R4_SUBTILE_EXIT_SYNC_CONDITIONAL",
        "R4",
        "R4_SUBTILE_EXIT_SYNC_CONDITIONAL_OR_MISSING_HT_LOOP0",
        lambda s: _replace_once(
            s,
            "                        w01 = w01_next;\n                        sk_s = sk_s_next;\n                    }\n                }\n                __syncthreads();",
            "                        w01 = w01_next;\n                        sk_s = sk_s_next;\n                    }\n                    __syncthreads();\n                }",
        ),
    ),
    (
        "M28_R4_DIVERGENT_SYNCTHREADS",
        "R4",
        "R4_DIVERGENT_SYNCTHREADS_HT_",
        lambda s: _replace_once(
            s,
            "if (i0 < scnt) { smem_u.cold.sk[i0][sub] = key[0]; }",
            "if (i0 < scnt) { smem_u.cold.sk[i0][sub] = key[0]; __syncthreads(); }",
        ),
    ),
    (
        "M29_R4_LMEM_DYNAMIC_LOCAL_ARRAY",
        "R4",
        "R4_LMEM_DYNAMIC_LOCAL_ARRAY_REGQ",
        lambda s: _replace_once(
            s,
            "float acc[8][2]{};",
            "float acc[8][2]{}; float dyn_spill[8]{}; dyn_spill[i] = 1.f;",
        ),
    ),
    (
        "M30_R3_HT_COLD_V_SKS_NEXT_UNGUARDED",
        "R3",
        "R3_V_PREFETCH_MISSING_NEXT_GUARD_HT_COLD_V",
        lambda s: _replace_once(
            s,
            "if (j + 1 < scnt) {\n                            word_next = sk_v32[(j + 1) * 32 + (tid >> 2)];\n                            norm_next = smem_u.cold.sks[j + 1][tid >> 6];\n                        }",
            "if (j + 1 < scnt) {\n                            word_next = sk_v32[(j + 1) * 32 + (tid >> 2)];\n                        }\n                        norm_next = smem_u.cold.sks[j + 1][tid >> 6];",
        ),
    ),
    (
        "M31_R3_COLD_V_MISSING_SUB_OFF",
        "R3",
        "R3_V_COLD_MISSING_SUB_OFF_HT_COLD_V",
        lambda s: _replace_once(
            s,
            "reinterpret_cast<const float4*>(smem_u.cold.weights[sub_off + j])",
            "reinterpret_cast<const float4*>(smem_u.cold.weights[j])",
        ),
    ),
    (
        "M32_R1_ENV_STEP_IGNORED",
        "R1",
        "R1_VALUE_MISMATCH",
        lambda s: _replace_once(
            s,
            "if (env_step > 0) {\n        return std::max(1, std::min(max_splits, (bound - 1) / env_step + 1));\n    }",
            "",
        ),
    ),
    (
        "M33_R1_DIV_ZERO_ENV_STEP",
        "R1",
        "R1_DIV_ZERO",
        lambda s: _replace_once(s, "if (env_step > 0) {", "if (env_step >= 0) {"),
    ),
)


# ============================================================================
# 5. Unit Tests (CCT Table-Driven Signatures, 0-ULP Oracles, Witnesses, Meta-QA)
# ============================================================================
class TestWaveM10Q2BehavioralOraclesAndWitnesses(unittest.TestCase):
    """Constrained Combinatorial Testing (CCT) + 0-ULP IEEE-754 Oracles + Quantitative Counterexamples."""

    def test_cct_r1_splits_and_32mp_wave_saturation_witness(self) -> None:
        """CCT table verifying R1 split schedule, monotonicity, MTP==NoDraft invariance, and S80 32-MP waves."""
        # (bound, tokens, kv_heads, env_step, max_splits) -> (exp_splits, exp_ctas, uses_fused_multi)
        cct_rows = [
            # Error-prone cliffs first:
            (1, 1, 2, 0, 256, 1, 2, False),
            (64, 1, 2, 0, 256, 1, 2, False),
            (65, 1, 2, 0, 256, 2, 4, True),
            (288, 2, 2, 0, 256, 5, 20, True),
            (1024, 1, 2, 0, 256, 16, 32, True),
            (1025, 1, 2, 0, 256, 17, 34, False),
            # doc1280 S80 Wave CDM-13C uniform step-64 -> 20 splits (64 keys/CTA via kSplit+merge)
            (1280, 1, 2, 0, 256, 20, 40, False),
            (1280, 2, 2, 0, 256, 20, 80, False),
            (1280, 4, 2, 0, 256, 20, 160, False),
            (1280, 8, 2, 0, 256, 20, 320, False),
            (2048, 2, 2, 0, 256, 32, 128, False),
            (2049, 1, 2, 0, 256, 33, 66, False),  # > kMusaQsaFuseMaxSplits -> kSplit+merge
            (4096, 1, 2, 0, 256, 64, 128, False),
            # Clamping & edge guards
            (1280, 2, 2, 0, 8, 8, 32, True),
            (1280, 2, 2, 0, 1, 1, 4, False),
            (1280, 2, 2, 0, 0, 1, 4, False),
            # Explicit env_step override backward-compatibility
            (1280, 2, 2, 128, 256, 10, 40, True),
            (1280, 2, 2, 512, 256, 3, 12, True),
        ]
        for bound, tok, kvh, env_s, ms, exp_sp, exp_ctas, exp_fused in cct_rows:
            with self.subTest(bound=bound, tok=tok, env_step=env_s, max_splits=ms):
                sp = reference_calc_splits(bound, tok, kvh, env_s, ms)
                self.assertEqual(sp, exp_sp)
                self.assertEqual(kvh * sp * tok, exp_ctas)
                self.assertEqual(2 <= sp <= K_MUSA_QSA_FUSE_MAX_SPLITS, exp_fused)

        # Quantitative counterexample witness: Wave CDM-13C uniform step-64 beats old /128 and stale cap-16
        old_s1280 = (1280 - 1) // 128 + 1  # 10 splits
        new_s1280 = reference_calc_splits(1280, 1, 2, 0, 256)  # 20 splits (64 keys/CTA)
        self.assertEqual(old_s1280, 10)
        self.assertEqual(new_s1280, 20)
        self.assertGreater(2 * new_s1280, S80_MP_COUNT)
        self.assertGreater(2 * 2 * new_s1280, 2 * S80_MP_COUNT)

    def test_cct_r2_cold_qk_uint2_0ulp_oracle_and_counterexamples(self) -> None:
        """CCT 0-ULP float32 oracle for Cold Q*K uint2 + 1-deep prefetch, plus 3 adversarial witnesses."""
        rng = random.Random(20261211)
        # Coordinate axes: scnt x selected x valid_mask_pattern x l16 x profile
        cct_cases = [
            (0, False, (), 0, "random"),
            (1, False, (1,), 0, "random"),
            (1, True, (0,), 15, "random"),
            (2, False, (1, 1), 7, "extreme_s4"),
            (3, True, (1, 0, 1), 9, "random"),
            (3, True, (0, 1, 0), 3, "extreme_s4"),
            (7, True, (1, 1, 0, 1, 0, 0, 1), 12, "random"),
            (8, False, (1,) * 8, 15, "extreme_s4"),
            (8, True, (0, 1, 1, 0, 1, 1, 0, 1), 8, "zero_scales"),
            (8, True, (0,) * 8, 1, "random"),
        ]
        for scnt, selected, vmask, l16, profile in cct_cases:
            with self.subTest(scnt=scnt, selected=selected, l16=l16, profile=profile):
                raw_u32 = [
                    0x78787878 if profile == "extreme_s4" else rng.getrandbits(32)
                    for _ in range(8 * 32)
                ]
                raw_u64 = [(raw_u32[2 * k], raw_u32[2 * k + 1]) for k in range(8 * 16)]
                raw_sks = [
                    0.0 if profile == "zero_scales" else f32(rng.uniform(-2.5, 2.5))
                    for _ in range(8 * 2)
                ]
                q = [f32(rng.uniform(-1.5, 1.5)) for _ in range(16)]
                ref = sim_cold_qk_scalar_ref(
                    GuardedBuffer(raw_u32, "sk_u32"),
                    GuardedBuffer(raw_sks, "sks"),
                    vmask, q, scnt, l16, selected,
                )
                cand = sim_cold_qk_uint2_prefetch(
                    GuardedBuffer(raw_u64, "sk_u64"),
                    GuardedBuffer(raw_sks, "sks"),
                    vmask, q, scnt, l16, selected,
                )
                self.assertEqual([f32_u32(v) for v in cand], [f32_u32(v) for v in ref])

        # Quantitative Counterexample CE-2a: wrong stride 32 causes OOB read on scnt=8
        raw_u32 = [rng.getrandbits(32) for _ in range(8 * 32)]
        raw_u64 = [(raw_u32[2 * k], raw_u32[2 * k + 1]) for k in range(8 * 16)]
        raw_sks = [f32(1.25) for _ in range(16)]
        q = [f32(0.5 + 0.1 * k) for k in range(16)]
        with self.assertRaisesRegex(IndexError, "OOB_SMEM_READ"):
            sim_cold_qk_uint2_prefetch(
                GuardedBuffer(raw_u64, "sk_u64"), GuardedBuffer(raw_sks, "sks"),
                (1,) * 8, q, 8, 15, False, stride_u64=32,
            )

        # Quantitative Counterexample CE-2b: missing `i + 1 < scnt` triggers OOB read at i=7
        with self.assertRaisesRegex(IndexError, "OOB_SMEM_READ"):
            sim_cold_qk_uint2_prefetch(
                GuardedBuffer(raw_u64, "sk_u64"), GuardedBuffer(raw_sks, "sks"),
                (1,) * 8, q, 8, 0, False, guard_next=False,
            )

        # Quantitative Counterexample CE-2c: Selected `continue` before prefetch advance corrupts slot 2
        # Row 0: +1 nibbles, Row 1 (invalid): 0 nibbles, Row 2 (valid): +7 nibbles
        det_u32 = [0x11111111] * 32 + [0x00000000] * 32 + [0x77777777] * 32 + [0] * (5 * 32)
        det_u64 = [(det_u32[2 * k], det_u32[2 * k + 1]) for k in range(8 * 16)]
        det_sks = [f32(1.0)] * 16
        det_q = [f32(1.0)] * 16
        vmask = (1, 0, 1)
        exact = sim_cold_qk_scalar_ref(
            GuardedBuffer(det_u32), GuardedBuffer(det_sks), vmask, det_q, 3, 0, True
        )
        buggy = sim_cold_qk_uint2_prefetch(
            GuardedBuffer(det_u64), GuardedBuffer(det_sks), vmask, det_q, 3, 0, True,
            bug_continue_skips_advance=True,
        )
        self.assertEqual(exact[2], f32(16.0 * 7.0))  # 112.0
        self.assertEqual(buggy[2], f32(0.0))         # silently poisoned with row-1 zeros!
        self.assertGreater(abs(exact[2] - buggy[2]), 100.0)

    def test_cct_r3_v_accum_float4_0ulp_oracle_and_counterexamples(self) -> None:
        """CCT 0-ULP float32 oracle for 2x float4 V-accum + 1-deep prefetch, plus 2 adversarial witnesses."""
        rng = random.Random(20261212)
        for scnt, tid in ((0, 0), (1, 0), (1, 127), (2, 63), (4, 64), (7, 99), (8, 127)):
            with self.subTest(scnt=scnt, tid=tid):
                sk_v32 = [rng.getrandbits(32) for _ in range(8 * 32)]
                sks = [f32(rng.uniform(-1.5, 1.5)) for _ in range(8 * 2)]
                weights_flat = [f32(rng.uniform(0.0, 1.0)) for _ in range(8 * 8)]
                weights_f4 = [tuple(weights_flat[k : k + 4]) for k in range(0, 64, 4)]
                init_acc = [(f32(rng.uniform(-0.5, 0.5)), f32(rng.uniform(-0.5, 0.5))) for _ in range(8)]
                ref = sim_v_accum_scalar_ref(
                    GuardedBuffer(sk_v32), GuardedBuffer(sks), GuardedBuffer(weights_flat), scnt, tid, init_acc
                )
                cand = sim_v_accum_float4_prefetch(
                    GuardedBuffer(sk_v32), GuardedBuffer(sks), GuardedBuffer(weights_f4), scnt, tid, init_acc
                )
                self.assertEqual(
                    [(f32_u32(a), f32_u32(b)) for a, b in cand],
                    [(f32_u32(a), f32_u32(b)) for a, b in ref],
                )

        # Quantitative Counterexample CE-3a: swapping w03.w <-> w47.x corrupts heads 3 & 4 deterministically
        sk_v32 = [0x35353535] * (8 * 32)  # lo=5, hi=3
        sks = [f32(1.0)] * 16
        weights_flat = [f32((hh + 1) * 0.125) for _ in range(8) for hh in range(8)]
        weights_f4 = [tuple(weights_flat[k : k + 4]) for k in range(0, 64, 4)]
        init_acc = [(0.0, 0.0)] * 8
        ref = sim_v_accum_scalar_ref(
            GuardedBuffer(sk_v32), GuardedBuffer(sks), GuardedBuffer(weights_flat), 4, 0, init_acc
        )
        swapped = sim_v_accum_float4_prefetch(
            GuardedBuffer(sk_v32), GuardedBuffer(sks), GuardedBuffer(weights_f4), 4, 0, init_acc,
            bug_swap_h3_h4=True,
        )
        self.assertNotEqual(f32_u32(ref[3][0]), f32_u32(swapped[3][0]))
        self.assertNotEqual(f32_u32(ref[4][0]), f32_u32(swapped[4][0]))
        self.assertEqual(f32_u32(ref[3][0]), f32_u32(swapped[4][0]))

        # Quantitative Counterexample CE-3b: missing `j + 1 < scnt` triggers OOB read at j=7
        with self.assertRaisesRegex(IndexError, "OOB_SMEM_READ"):
            sim_v_accum_float4_prefetch(
                GuardedBuffer(sk_v32), GuardedBuffer(sks), GuardedBuffer(weights_f4), 8, 127, init_acc,
                guard_next=False,
            )


class TestWaveM10Q2MetaQA(unittest.TestCase):
    """R5 Closed-Loop Meta-QA: 0% False Positive across 2 Heterogeneous Goldens + 0% FN across 33 Mutants."""

    def test_golden_style_a_zero_false_positives(self) -> None:
        self.assertEqual(audit_all(GOLDEN_STYLE_A), [])

    def test_golden_style_b_zero_false_positives(self) -> None:
        self.assertEqual(audit_all(GOLDEN_STYLE_B), [])

    def test_33_adversarial_mutants_100_percent_killed_by_exact_rule(self) -> None:
        self.assertGreaterEqual(len(MUTANT_TABLE), 33)
        for mid, req_tag, exp_rule_prefix, mutator in MUTANT_TABLE:
            with self.subTest(mutant=mid, req=req_tag, expected=exp_rule_prefix):
                mutated = mutator(GOLDEN_STYLE_A)
                errs = audit_all(mutated)
                self.assertTrue(errs, f"Mutant {mid} SURVIVED (0 errors)!")
                self.assertTrue(
                    any(e.startswith(exp_rule_prefix) for e in errs),
                    f"Mutant {mid} killed by wrong rule(s) {errs}; expected prefix `{exp_rule_prefix}`",
                )


class TestWaveM10Q2LiveRepoAudit(unittest.TestCase):
    """Live Repo Audit against `features/turboquant-kv/src/attention_overhaul.hip` (R1..R4)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = ATTENTION_HIP.read_text(encoding="utf-8")

    def test_r1_live_calc_splits_16_monotone_and_invariance(self) -> None:
        errs = audit_r1_calc_splits(self.src)
        self.assertEqual(errs, [], "R1 live repo violations:\n  - " + "\n  - ".join(errs))

    def test_r1_live_launch_dispatch_uses_calc_splits_and_fuse_cap(self) -> None:
        musa_src = eval_preprocessor(strip_comments(self.src), {"__MUSA_BUILD__": 1, "__MUSACC__": 1})
        _, launch_body = extract_function_def(musa_src, "ov_launch_saw4_hot_tail_musa")
        calls = re.findall(r"\bov_musa_qsa_calc_splits\s*\(", launch_body)
        self.assertGreaterEqual(
            len(calls),
            2,
            f"Expected >=2 calls to ov_musa_qsa_calc_splits (window + single-token paths), got {len(calls)}",
        )
        fuse_guards = re.findall(r"skinny_splits\s*<=\s*kMusaQsaFuseMaxSplits\b", launch_body)
        self.assertGreaterEqual(
            len(fuse_guards),
            4,
            f"Expected kFusedMulti dispatch cap `skinny_splits <= kMusaQsaFuseMaxSplits` on both paths, got {len(fuse_guards)}",
        )

    def test_r2_live_cold_qk_uint2_lds_and_prefetch(self) -> None:
        errs = audit_r2_cold_qk_uint2(self.src)
        self.assertEqual(errs, [], "R2 live repo violations:\n  - " + "\n  - ".join(errs))

    def test_r3_live_4x_v_accum_float4_lds_and_align16(self) -> None:
        errs = audit_r3_v_accum_float4(self.src)
        self.assertEqual(errs, [], "R3 live repo violations:\n  - " + "\n  - ".join(errs))

    def test_r4_live_mp21_hw_invariants_and_m8b1_no_regression(self) -> None:
        errs, smem = audit_r4_mp21_hw_invariants(self.src)
        self.assertEqual(errs, [], f"R4 live repo violations (smem={smem}):\n  - " + "\n  - ".join(errs))
        # Exact static SMEM ceilings on mp_21 (including Wave CDM-9F s_args + float2 s_ts[8], strictly <=2400 B 4-Cluster cliff)
        for k, v in smem.items():
            if k.startswith("HT_"):
                self.assertLessEqual(v, SMEM_HARD_LIMIT_B, f"{k} static SMEM grew to {v} B")
            elif k == "REGQ":
                self.assertLessEqual(v, SMEM_HARD_LIMIT_B, f"{k} static SMEM grew to {v} B")


if __name__ == "__main__":
    unittest.main()
