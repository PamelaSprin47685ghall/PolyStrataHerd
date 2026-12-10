#!/usr/bin/env python3
"""Wave L5 Adversarial QA Suite: MUSA 64-CTA GDN `conv_l2_gates` Tail-Wave Elimination.

Audit Target (read-only):
  - features/leapquant-v3/src/gdn_leap.hip
      * `leap_q4_conv_l2_gates_shfl_musa_kernel` (single-row MUSA warp-shuffle)
      * `leap_q4_conv_l2_gates_shfl_window_musa_kernel` (multi-row window MUSA warp-shuffle)
      * `leap_q4_conv_l2_gates_kernel` (generic CUDA/HIP fallback)
      * All 9 host launch sites across 4 fused entry points:
          - `leap_q4_gdn_decode_fused` (5 launches)
          - `leap_q4_gdn_step_seqs_fused` (1 launch)
          - `leap_q4_gdn_raw_fp16_decode_fused` (2 launches)
          - `leap_q4_gdn_raw_fp16_step_seqs_fused` (1 launch)

Ordered Requirements (N = 8, Constrained Combinatorial Testing + Table-Driven Signatures):
  R1  Zero Residual 65-CTA Tail Wave:
      - Comment-stripped `gdn_leap.hip` has ZERO `conv_heads + 1` (or arithmetic
        variants like `1 + conv_heads`, `2 * k_heads + v_heads + 1`) and ZERO
        `b == conv_heads` / `blockIdx.x == conv_heads` dead branches.
  R2  64-CTA Bounds Guard & Valid `< conv_heads` Gate Folding Contract (All 3 Kernels):
      - Strict brace-matched body extraction for all 3 kernels.
      - Each kernel computes `conv_heads = 2 * k_heads + v_heads`, guards with
        `if (b >= conv_heads) return;`, and folds gates into `b == 2 * k_heads`
        (first V-head CTA: strictly `< conv_heads` whenever `v_heads > 0`, skips
        `is_qk` L2-norm/__syncthreads(), hides SFU latency under Q/K sync shadow).
      - Folded gate block MUST appear AFTER `qkv_out[...] = y;` (single-row) and
        `st[2] = s2;` (window/generic) so conv live ranges are dead, and BEFORE
        `if constexpr (InitHead)` so `zero_slot` collective barriers stay isolated.
  R3  Stride-Loop Coverage (`v_heads > blockDim.x`, `rows * v_heads > blockDim.x`) & Indexing:
      - Single-row kernel iterates `for (int i = d; i < v_heads; i += int(blockDim.x))`
        (forbids single-shot `if (d < v_heads)` which silently drops heads >= 128).
      - Window & generic kernels compute `total = rows * v_heads` and iterate
        `for (int at = d; at < total; at += int(blockDim.x))` (forbids `if (d < total)`
        and hardcoded `rows <= 8`, since `raw_fp16_decode_fused` dispatches all `rows > 1`
        to `shfl_window_musa_kernel`).
      - Multi-row row/head decomposition (`t = at / v_heads`, `h = at - t * v_heads` or
        `at % v_heads`), `beta_alpha` row stride `2 * v_heads`, and per-head `dt[h]`/`a[h]`
        (forbids indexing `dt[at]`/`a[at]`).
      - Window kernel retains `if (t + 1 < rows) __syncthreads();` in `is_qk` loop to
        prevent `sw[4]` WAR race across rows.
  R4  MTT S80 (mp_21) Silicon Redlines:
      - ZERO cross-CTA synchronization (`__musa_barrier_slc`, `__threadfence`, atomics,
        cooperative_groups) in all 3 kernels.
      - Statement-level ZERO local stack arrays (0 B/thread LMEM; allows `__shared__` only).
      - Both MUSA shfl kernels preserve `__launch_bounds__(kHeadDim, 8)`, deterministic
        conv4 FMA `fmaf(v, w3, fmaf(s2, w2, fmaf(s1, w1, __fmul_rn(s0, w0))))`, and
        4-warp `__shfl_xor_sync` + balanced `(sw[0] + sw[1]) + (sw[2] + sw[3])` + `rsqrtf`.
  R5  Exact 9 Host Launch Sites & Positive-Head Entry Guards:
      - Every `leap_q4_conv_l2_gates*<<<...>>>` launch in `gdn_leap.hip` is catalogued by
        enclosing host function: exact count == 9, every grid-X == `conv_heads`, every
        block-X == `kHeadDim`.
      - All 4 host functions enforce positive heads (`v_heads > 0 && k_heads > 0` or
        `n_head > 0 && k_heads > 0`) guaranteeing `0 < 2 * k_heads < conv_heads`.
  R6  Constrained Combinatorial Testing (CCT) IEEE-754 0-ULP Bit-Exact Oracle:
      - Compares 65-CTA baseline schedule vs 64-CTA `b == 2 * k_heads` folded schedule
        across error-prone meaningful subsets of:
          kernel_kind x (k_heads, v_heads, rows) x init_head x state_init_kind x
          snap_mode x value_profile x cta_schedule_order.
      - Covers Qwen4 (16, 32, 1..8), large `v_heads = 192 > 128`, `rows = 16` (`total = 512`),
        non-power-of-two odd triples, `InitHead=True` with `2 * k_heads < v_heads` overlap,
        softplus threshold `g = 20.0f` ± 1 ULP, extremes & `-0.0f`, sparse `snap_past`
        bitmasks, and null `snap_past` with nonzero mask.
      - Bit-exact (`uint32`) 0-ULP parity on `qkv_out`, `alpha_out`, `beta_out`, `past`,
        `snap_past`, and `state`, plus explicit check that CTA `2 * k_heads` never corrupts
        its own V-head 0 conv output.
  R7  Adversarial Counterexamples (CE1-CE7):
      - Constructively proves 7 lazy-DevOps failure modes break bit-exactness and are
        immediately caught by the Oracle.
  R8  Meta-QA Closed-Loop Self-Check:
      - Real `gdn_leap.hip` passes with 0 errors (0 FP on faithful code; RED on real bugs).
      - 17 targeted single-point negative source mutations are ALL caught with their
        expected error tags (0 FN).
"""
from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import sys
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable


ROOT = pathlib.Path(__file__).resolve().parents[3]
GDN_HIP = ROOT / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"

K_HEAD_DIM = 128
K_BLOCK_DIM = 128
K_GROUPS_PER_ROW = 4
K_PACK_MAGIC = 0x4C505134  # symbolic marker matching header check semantics
K_STATE_FLOATS_SIM = 16  # compact deterministic mirror of PackedHead per head


# =============================================================================
# Strict IEEE-754 Float32 Primitives (Zero External Dependencies)
# =============================================================================

_PACK_F = struct.Struct("<f").pack
_UNPACK_F = struct.Struct("<f").unpack
_PACK_I = struct.Struct("<I").pack
_UNPACK_I = struct.Struct("<I").unpack
_PACK_D = struct.Struct("<d").pack
_UNPACK_Q = struct.Struct("<Q").unpack


def f32(x: float) -> float:
    if math.isnan(x):
        return float("nan")
    try:
        return _UNPACK_F(_PACK_F(x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def f32_bits(x: float) -> int:
    return _UNPACK_I(_PACK_F(f32(x)))[0]


def bits_to_f32(u: int) -> float:
    return _UNPACK_F(_PACK_I(u & 0xFFFFFFFF))[0]


def _round_fraction_to_f32(val: Fraction, neg_zero_sign: bool = False) -> float:
    if val == 0:
        return -0.0 if neg_zero_sign else 0.0
    neg = val < 0
    if neg:
        val = -val
    num, den = val.numerator, val.denominator
    # Find floor(log2(num / den))
    exp = num.bit_length() - den.bit_length()
    if exp >= 0:
        if num < (den << exp):
            exp -= 1
    else:
        if (num << (-exp)) < den:
            exp -= 1
    if exp > 127:
        return -math.inf if neg else math.inf
    if exp < -149:
        # Check subnormal tie at 2^-150
        # 2^-150 * den vs num
        lhs = num << 150
        if lhs > den:
            return bits_to_f32(0x80000001 if neg else 0x00000001)
        return -0.0 if neg else 0.0
    if exp >= -126:
        # Normal: shift so integer part is 24 bits [2^23, 2^24)
        shift = 23 - exp
        if shift >= 0:
            s_num = num << shift
            q, r = divmod(s_num, den)
        else:
            s_den = den << (-shift)
            q, r = divmod(num, s_den)
            den = s_den
        twice_r = r << 1
        if twice_r > den or (twice_r == den and (q & 1)):
            q += 1
            if q == (1 << 24):
                q >>= 1
                exp += 1
                if exp > 127:
                    return -math.inf if neg else math.inf
        bits = ((1 if neg else 0) << 31) | ((exp + 127) << 23) | (q & 0x7FFFFF)
        return bits_to_f32(bits)
    # Subnormal: scale by 2^149
    s_num = num << 149
    q, r = divmod(s_num, den)
    twice_r = r << 1
    if twice_r > den or (twice_r == den and (q & 1)):
        q += 1
        if q == (1 << 23):
            bits = ((1 if neg else 0) << 31) | (1 << 23)
            return bits_to_f32(bits)
    bits = ((1 if neg else 0) << 31) | (q & 0x7FFFFF)
    return bits_to_f32(bits)


def fma_f32(a: float, b: float, c: float) -> float:
    """Exact IEEE-754 single-rounding float32 FMA(a, b, c)."""
    a = f32(a)
    b = f32(b)
    c = f32(c)
    if math.isnan(a) or math.isnan(b) or math.isnan(c):
        return float("nan")
    if math.isinf(a) or math.isinf(b) or math.isinf(c):
        return f32(a * b + c)
    # Product of two float32 values (24+24=48 <= 53) is exact in float64.
    p = a * b
    s = p + c
    if s == 0.0:
        # IEEE-754 RNE: (-0) + (-0) = -0, otherwise +0
        if p == 0.0 and c == 0.0:
            neg = math.copysign(1.0, p) < 0.0 and math.copysign(1.0, c) < 0.0
            return -0.0 if neg else 0.0
        return 0.0
    if not math.isfinite(s):
        return f32(s)
    # Double-rounding check: float64 has 29 extra mantissa bits over float32.
    # Only values within +-1 f64 ULP of a float32 midpoint can double-round.
    u64 = _UNPACK_Q(_PACK_D(s))[0]
    low29 = u64 & 0x1FFFFFFF
    if low29 not in (0x0FFFFFFF, 0x10000000, 0x10000001):
        return f32(s)
    exact = Fraction(a) * Fraction(b) + Fraction(c)
    return _round_fraction_to_f32(exact, neg_zero_sign=(math.copysign(1.0, s) < 0.0))


def fmul_f32(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def fadd_f32(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def fdiv_f32(a: float, b: float) -> float:
    return f32(f32(a) / f32(b))


def exp_f32(x: float) -> float:
    x = f32(x)
    if math.isnan(x):
        return float("nan")
    if x > 89.0:
        return math.inf
    if x < -104.0:
        return 0.0
    return f32(math.exp(x))


def log_f32(x: float) -> float:
    x = f32(x)
    if math.isnan(x) or x < 0.0:
        return float("nan")
    if x == 0.0:
        return -math.inf
    if math.isinf(x):
        return math.inf
    return f32(math.log(x))


def sqrt_f32(x: float) -> float:
    x = f32(x)
    if math.isnan(x) or x < 0.0:
        return float("nan")
    return f32(math.sqrt(x))


def rsqrt_f32(x: float) -> float:
    x = f32(x)
    if math.isnan(x) or x < 0.0:
        return float("nan")
    if x == 0.0:
        return math.inf
    return f32(1.0 / math.sqrt(x))


def dev_sigmoid_f32(x: float) -> float:
    return fdiv_f32(1.0, fadd_f32(1.0, exp_f32(f32(-x))))


def leap_snap_slot(snap_enabled: bool, snaps: int, row: int) -> int | None:
    """Mirrors `leap_snap_of` (gdn_leap.hip:141): returns compact slot index or None."""
    if not snap_enabled or row < 0 or row >= 32:
        return None
    if ((snaps >> row) & 1) == 0:
        return None
    mask = snaps & ((1 << row) - 1)
    return mask.bit_count()


# =============================================================================
# Comment Stripping & Strict Brace-Matched Source Parser (No Window Bleed)
# =============================================================================

def strip_comments(src: str) -> str:
    """Remove C/C++ line & block comments while preserving string literals and newlines."""
    out: list[str] = []
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
        elif ch in ('"', "'"):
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
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def extract_brace_block(src: str, open_idx: int) -> tuple[str, int]:
    """Extract a `{...}` block with exact brace nesting (ignoring string literals)."""
    assert src[open_idx] == "{"
    depth = 0
    i, n = open_idx, len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[open_idx : i + 1], i + 1
        i += 1
    raise ValueError(f"Unmatched '{{' at offset {open_idx}")


def extract_function_def(clean_src: str, func_name: str) -> tuple[str, str]:
    """Return (signature_header, braced_body) for a C++/HIP function or __global__ kernel."""
    pat = re.compile(
        rf"(?:template\s*<[^>]*>\s*)?"
        rf"(?:__global__\s+)?"
        rf"(?:static\s+|inline\s+)*"
        rf"void\s+"
        rf"(?:__launch_bounds__\s*\([^)]*\)\s*)?"
        rf"\b{re.escape(func_name)}\s*\(",
        re.MULTILINE,
    )
    for m in pat.finditer(clean_src):
        # Walk balanced parameter list `(...)`
        p = m.end() - 1
        depth = 0
        while p < len(clean_src):
            if clean_src[p] == "(":
                depth += 1
            elif clean_src[p] == ")":
                depth -= 1
                if depth == 0:
                    p += 1
                    break
            p += 1
        # Skip whitespace / qualifiers until `{` or `;`
        while p < len(clean_src) and clean_src[p].isspace():
            p += 1
        if p < len(clean_src) and clean_src[p] == "{":
            body, _ = extract_brace_block(clean_src, p)
            return clean_src[m.start() : p], body
    raise ValueError(f"Function definition not found: {func_name}")


def find_local_stack_arrays(body: str) -> list[str]:
    """Statement-level local stack array detector (catches inline `__shared__ T a[4]; T bad[4];`)."""
    # Match declarations of scalar/vector local arrays without `__shared__` or `static` or `constexpr`
    type_kw = (
        r"(?:const\s+|volatile\s+)*"
        r"(?:unsigned\s+|signed\s+)?"
        r"(?:float|double|int|short|char|long|bool|half|half2|__half|__half2|"
        r"uint8_t|uint16_t|uint32_t|uint64_t|int8_t|int16_t|int32_t|int64_t|"
        r"std::uint8_t|std::uint16_t|std::uint32_t|std::uint64_t|std::size_t|"
        r"uint2|uint4|float2|float4)"
    )
    decl_pat = re.compile(
        rf"(?<!\w)(?:__shared__\s+|static\s+|constexpr\s+)*"
        rf"({type_kw})\s+([A-Za-z_]\w*)\s*\[[^\]]*\]"
    )
    offenders: list[str] = []
    # Split body into individual statements at `;`, `{`, `}`
    for raw_stmt in re.split(r"[;{}]", body):
        stmt = raw_stmt.strip()
        if not stmt or "[" not in stmt:
            continue
        # Strip leading control headers (`if (...)`, `for (...)`, `else`)
        for m in decl_pat.finditer(stmt):
            full = m.group(0)
            if "__shared__" in full or "static" in full or "constexpr" in full:
                continue
            offenders.append(full.strip())
    return offenders


def split_top_level_args(arg_str: str) -> list[str]:
    """Split comma-separated launch config args respecting `(...)` and `<...>` nesting."""
    parts: list[str] = []
    cur: list[str] = []
    p_depth = 0
    a_depth = 0
    for ch in arg_str:
        if ch == "(":
            p_depth += 1
        elif ch == ")":
            p_depth = max(0, p_depth - 1)
        elif ch == "<":
            a_depth += 1
        elif ch == ">":
            a_depth = max(0, a_depth - 1)
        if ch == "," and p_depth == 0 and a_depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


# =============================================================================
# Source Contract Auditor (R1..R5) — Compact Table-Driven Signatures
# =============================================================================

@dataclass(frozen=True)
class KernelSpec:
    name: str
    is_musa_shfl: bool
    is_multi_row: bool
    pre_gate_anchor: str


KERNEL_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec(
        name="leap_q4_conv_l2_gates_shfl_musa_kernel",
        is_musa_shfl=True,
        is_multi_row=False,
        pre_gate_anchor="qkv_out[c] = y;",
    ),
    KernelSpec(
        name="leap_q4_conv_l2_gates_shfl_window_musa_kernel",
        is_musa_shfl=True,
        is_multi_row=True,
        pre_gate_anchor="st[2] = s2;",
    ),
    KernelSpec(
        name="leap_q4_conv_l2_gates_kernel",
        is_musa_shfl=False,
        is_multi_row=True,
        pre_gate_anchor="st[2] = s2;",
    ),
)


@dataclass(frozen=True)
class HostLaunchSpec:
    host_func: str
    head_guard_regex: str
    expected_launches: tuple[tuple[str, str], ...]  # (kernel_name, template_arg_or_empty)


HOST_LAUNCH_SPECS: tuple[HostLaunchSpec, ...] = (
    HostLaunchSpec(
        host_func="leap_q4_gdn_decode_fused",
        head_guard_regex=r"require_arg\s*\(\s*v_heads\s*>\s*0\s*&&\s*k_heads\s*>\s*0\s*,",
        expected_launches=(
            ("leap_q4_conv_l2_gates_shfl_musa_kernel", "true"),
            ("leap_q4_conv_l2_gates_kernel", "true"),
            ("leap_q4_conv_l2_gates_kernel", "false"),
            ("leap_q4_conv_l2_gates_shfl_window_musa_kernel", ""),
            ("leap_q4_conv_l2_gates_kernel", "false"),
        ),
    ),
    HostLaunchSpec(
        host_func="leap_q4_gdn_step_seqs_fused",
        head_guard_regex=r"require_arg\s*\(\s*n_head\s*>\s*0\s*&&\s*k_heads\s*>\s*0\s*,",
        expected_launches=(
            ("leap_q4_conv_l2_gates_shfl_musa_kernel", "true"),
        ),
    ),
    HostLaunchSpec(
        host_func="leap_q4_gdn_raw_fp16_decode_fused",
        head_guard_regex=r"require_arg\s*\(\s*v_heads\s*>\s*0\s*&&\s*k_heads\s*>\s*0\s*,",
        expected_launches=(
            ("leap_q4_conv_l2_gates_shfl_musa_kernel", "false"),
            ("leap_q4_conv_l2_gates_shfl_window_musa_kernel", "false"),
        ),
    ),
    HostLaunchSpec(
        host_func="leap_q4_gdn_raw_fp16_step_seqs_fused",
        head_guard_regex=r"require_arg\s*\(\s*n_head\s*>\s*0\s*&&\s*k_heads\s*>\s*0\s*,",
        expected_launches=(
            ("leap_q4_conv_l2_gates_shfl_musa_kernel", "false"),
        ),
    ),
)


FORBIDDEN_SYNC_TOKENS: tuple[tuple[str, str], ...] = (
    (r"\b__musa_barrier_slc\b", "__musa_barrier_slc"),
    (r"\b__threadfence\w*\b", "__threadfence"),
    (r"\batomic(?:Add|Sub|Exch|CAS|Min|Max|Inc|Dec|And|Or|Xor)\b", "global atomic"),
    (r"\bcooperative_groups\b|\bthis_grid\b", "cooperative_groups"),
)


def audit_gdn_64cta(raw_src: str) -> list[tuple[str, str]]:
    """Return list of `(error_tag, detail)` violations against R1..R5."""
    errs: list[tuple[str, str]] = []
    clean = strip_comments(raw_src)

    # --- R1: Zero residual 65-CTA tail-wave patterns anywhere in file ---
    r1_patterns = (
        ("R1_CONV_HEADS_PLUS_1", r"\bconv_heads\s*\+\s*1\b|\b1\s*\+\s*conv_heads\b"),
        (
            "R1_CONV_HEADS_PLUS_1",
            r"2\s*\*\s*k_heads\s*\+\s*(?:v_heads|n_head)\s*\+\s*1\b",
        ),
        (
            "R1_B_EQ_CONV_HEADS",
            r"\b(?:b|blockIdx\.x)\s*==\s*conv_heads\b|\bconv_heads\s*==\s*(?:b|blockIdx\.x)\b",
        ),
    )
    for tag, pat in r1_patterns:
        for m in re.finditer(pat, clean):
            line = clean.count("\n", 0, m.start()) + 1
            errs.append((tag, f"line {line}: forbidden residual `{m.group(0)}`"))

    # --- R2, R3, R4: Per-kernel strict brace-scoped verification ---
    for spec in KERNEL_SPECS:
        try:
            sig, body = extract_function_def(clean, spec.name)
        except ValueError as exc:
            errs.append(("R2_KERNEL_MISSING", str(exc)))
            continue

        # R2a: conv_heads formula & bounds guard
        if not re.search(r"\bconst\s+int\s+conv_heads\s*=\s*2\s*\*\s*k_heads\s*\+\s*v_heads\s*;", body):
            errs.append(("R2_MISSING_CONV_HEADS_DEF", f"{spec.name}: missing conv_heads = 2*k_heads + v_heads"))
        if not re.search(r"\bif\s*\(\s*b\s*>=\s*conv_heads\s*\)\s*return\s*;", body):
            errs.append(("R2_MISSING_BOUNDS_GUARD", f"{spec.name}: missing `if (b >= conv_heads) return;`"))

        # R2b: gate fold into b == 2 * k_heads (exact first V-head CTA)
        fold_m = re.search(
            r"\bif\s*\(\s*(?:b\s*==\s*2\s*\*\s*k_heads|2\s*\*\s*k_heads\s*==\s*b)\s*\)\s*\{",
            body,
        )
        if not fold_m:
            errs.append(("R2_MISSING_GATE_FOLD_2K", f"{spec.name}: missing `if (b == 2 * k_heads) {{ ... }}`"))
            gate_block = ""
        else:
            gate_block, _ = extract_brace_block(body, fold_m.end() - 1)
            # R2c: live-range ordering (after conv output/past store, before InitHead)
            pre_pos = body.find(spec.pre_gate_anchor)
            if pre_pos < 0 or fold_m.start() < pre_pos:
                errs.append((
                    "R2_GATE_BEFORE_CONV_DEAD",
                    f"{spec.name}: gate fold must occur AFTER `{spec.pre_gate_anchor}`",
                ))
            init_pos = body.find("if constexpr (InitHead)")
            if init_pos >= 0 and fold_m.start() > init_pos:
                errs.append((
                    "R2_GATE_AFTER_INIT_HEAD",
                    f"{spec.name}: gate fold must occur BEFORE `if constexpr (InitHead)`",
                ))

        # R3: Stride loop & indexing contracts inside gate_block
        if gate_block:
            if not spec.is_multi_row:
                loop_m = re.search(
                    r"\bfor\s*\(\s*int\s+(\w+)\s*=\s*d\s*;\s*\1\s*<\s*v_heads\s*;\s*\1\s*\+=\s*"
                    r"(?:int\s*\(\s*blockDim\.x\s*\)|blockDim\.x|kHeadDim)\s*\)",
                    gate_block,
                )
                if not loop_m:
                    errs.append((
                        "R3_SINGLE_ROW_STRIDE_LOOP",
                        f"{spec.name}: missing blockDim.x stride loop over v_heads",
                    ))
                else:
                    iv = re.escape(loop_m.group(1))
                    checks = (
                        (rf"beta_alpha\s*\[\s*{iv}\s*\]", "beta_alpha[i]"),
                        (rf"beta_alpha\s*\[\s*v_heads\s*\+\s*{iv}\s*\]", "beta_alpha[v_heads + i]"),
                        (rf"dt\s*\[\s*{iv}\s*\]", "dt[i]"),
                        (rf"a\s*\[\s*{iv}\s*\]", "a[i]"),
                        (rf"alpha_out\s*\[\s*{iv}\s*\]", "alpha_out[i]"),
                        (rf"beta_out\s*\[\s*{iv}\s*\]", "beta_out[i]"),
                    )
                    for pat, desc in checks:
                        if not re.search(pat, gate_block):
                            errs.append(("R3_SINGLE_ROW_INDEXING", f"{spec.name}: missing `{desc}`"))
            else:
                if not re.search(r"\bconst\s+int\s+total\s*=\s*rows\s*\*\s*v_heads\s*;", gate_block):
                    errs.append(("R3_MULTI_ROW_TOTAL", f"{spec.name}: missing `const int total = rows * v_heads;`"))
                loop_m = re.search(
                    r"\bfor\s*\(\s*int\s+(\w+)\s*=\s*d\s*;\s*\1\s*<\s*total\s*;\s*\1\s*\+=\s*"
                    r"(?:int\s*\(\s*blockDim\.x\s*\)|blockDim\.x|kHeadDim)\s*\)",
                    gate_block,
                )
                if not loop_m:
                    errs.append((
                        "R3_MULTI_ROW_STRIDE_LOOP",
                        f"{spec.name}: missing blockDim.x stride loop over rows * v_heads",
                    ))
                else:
                    at_var = re.escape(loop_m.group(1))
                    t_m = re.search(rf"\bconst\s+int\s+(\w+)\s*=\s*{at_var}\s*/\s*v_heads\s*;", gate_block)
                    if not t_m:
                        errs.append(("R3_MULTI_ROW_DECOMP", f"{spec.name}: missing `t = {loop_m.group(1)} / v_heads`"))
                    else:
                        t_var = re.escape(t_m.group(1))
                        h_m = re.search(
                            rf"\bconst\s+int\s+(\w+)\s*=\s*(?:{at_var}\s*-\s*{t_var}\s*\*\s*v_heads|{at_var}\s*%\s*v_heads)\s*;",
                            gate_block,
                        )
                        if not h_m:
                            errs.append(("R3_MULTI_ROW_DECOMP", f"{spec.name}: missing `h = at - t * v_heads` (or `% v_heads`)"))
                        else:
                            h_var = re.escape(h_m.group(1))
                            # Verify beta_alpha row stride is 2 * v_heads
                            if not re.search(
                                rf"beta_alpha\s*\+\s*(?:std::size_t\s*\(\s*{t_var}\s*\)|{t_var})\s*\*\s*"
                                rf"(?:std::size_t\s*\(\s*2\s*\*\s*v_heads\s*\)|2\s*\*\s*v_heads)",
                                gate_block,
                            ):
                                errs.append((
                                    "R3_MULTI_ROW_BA_STRIDE",
                                    f"{spec.name}: beta_alpha row stride must be `2 * v_heads`",
                                ))
                            # Verify per-head dt[h] and a[h] (forbid dt[at]/a[at])
                            if re.search(rf"\b(?:dt|a)\s*\[\s*{at_var}\s*\]", gate_block):
                                errs.append((
                                    "R3_MULTI_ROW_HEAD_INDEX_BUG",
                                    f"{spec.name}: forbidden `dt[{loop_m.group(1)}]` or `a[{loop_m.group(1)}]`",
                                ))
                            for pat, desc in (
                                (rf"\bdt\s*\[\s*{h_var}\s*\]", f"dt[{h_m.group(1)}]"),
                                (rf"\ba\s*\[\s*{h_var}\s*\]", f"a[{h_m.group(1)}]"),
                                (rf"\balpha_out\s*\[\s*{at_var}\s*\]", f"alpha_out[{loop_m.group(1)}]"),
                                (rf"\bbeta_out\s*\[\s*{at_var}\s*\]", f"beta_out[{loop_m.group(1)}]"),
                            ):
                                if not re.search(pat, gate_block):
                                    errs.append(("R3_MULTI_ROW_INDEXING", f"{spec.name}: missing `{desc}`"))

            # Softplus threshold & sigmoid check in all 3 kernels
            if not re.search(
                r"expf\s*\(\s*\(\s*g\s*>\s*20\.0f\s*\?\s*g\s*:\s*logf\s*\(\s*1\.0f\s*\+\s*expf\s*\(\s*g\s*\)\s*\)\s*\)\s*\*\s*a\s*\[",
                gate_block,
            ):
                errs.append(("R3_GATE_SOFTPLUS_FORMULA", f"{spec.name}: altered softplus/alpha_out formula"))
            if not re.search(r"dev_sigmoid\s*\(\s*raw_b\s*\)", gate_block):
                errs.append(("R3_GATE_SIGMOID_FORMULA", f"{spec.name}: missing `dev_sigmoid(raw_b)`"))

        # Window shfl kernel MUST guard sw[4] reuse across rows
        if spec.is_musa_shfl and spec.is_multi_row:
            if not re.search(r"\bif\s*\(\s*t\s*\+\s*1\s*<\s*rows\s*\)\s*__syncthreads\s*\(\s*\)\s*;", body):
                errs.append((
                    "R3_WINDOW_SW_WAR_BARRIER",
                    f"{spec.name}: missing `if (t + 1 < rows) __syncthreads();` in is_qk loop",
                ))

        # R4a: Zero cross-CTA sync
        for tok_pat, tok_desc in FORBIDDEN_SYNC_TOKENS:
            if re.search(tok_pat, body):
                errs.append(("R4_CROSS_CTA_SYNC", f"{spec.name}: forbidden `{tok_desc}`"))

        # R4b: Zero local stack arrays (0 B LMEM)
        bad_arrays = find_local_stack_arrays(body)
        if bad_arrays:
            errs.append(("R4_LOCAL_STACK_ARRAY", f"{spec.name}: non-shared stack array(s): {bad_arrays}"))

        # R4c: MUSA shfl determinism & launch bounds
        if spec.is_musa_shfl:
            if not re.search(r"__launch_bounds__\s*\(\s*kHeadDim\s*,\s*8\s*\)", sig):
                errs.append(("R4_LAUNCH_BOUNDS", f"{spec.name}: expected `__launch_bounds__(kHeadDim, 8)`"))
            if not re.search(
                r"fmaf\s*\(\s*v\s*,\s*w3\s*,\s*fmaf\s*\(\s*s2\s*,\s*w2\s*,\s*fmaf\s*\(\s*s1\s*,\s*w1\s*,\s*__fmul_rn\s*\(\s*s0\s*,\s*w0\s*\)\s*\)\s*\)\s*\)",
                body,
            ):
                errs.append(("R4_CONV4_FMA_ORDER", f"{spec.name}: deterministic conv4 FMA chain broken"))
            if not re.search(r"__shfl_xor_sync\s*\(\s*0xffffffffu\s*,\s*sq\s*,\s*off\s*\)", body):
                errs.append(("R4_WARP_SHFL_SYNC", f"{spec.name}: missing 4-warp __shfl_xor_sync"))
            if not re.search(r"\(\s*sw\s*\[\s*0\s*\]\s*\+\s*sw\s*\[\s*1\s*\]\s*\)\s*\+\s*\(\s*sw\s*\[\s*2\s*\]\s*\+\s*sw\s*\[\s*3\s*\]\s*\)", body):
                errs.append(("R4_BALANCED_SW_TREE", f"{spec.name}: missing balanced `(sw[0]+sw[1])+(sw[2]+sw[3])`"))
            if not re.search(r"rsqrtf\s*\(\s*ss\s*\+\s*eps\s*\)", body):
                errs.append(("R4_RSQRTF_NORM", f"{spec.name}: missing `rsqrtf(ss + eps)`"))

    # --- R5: Exhaustive 9-site host launch audit + positive-head guards ---
    launch_pat = re.compile(
        r"\b(leap_q4_conv_l2_gates\w*)\s*(?:<\s*([^>]*?)\s*>)?\s*<<<\s*([^>]+?)\s*>>>"
    )
    all_file_launches = list(launch_pat.finditer(clean))
    expected_total = sum(len(hs.expected_launches) for hs in HOST_LAUNCH_SPECS)
    if len(all_file_launches) != expected_total:
        errs.append((
            "R5_GLOBAL_LAUNCH_COUNT",
            f"expected {expected_total} total conv_l2_gates launches, found {len(all_file_launches)}",
        ))

    seen_in_hosts = 0
    for hspec in HOST_LAUNCH_SPECS:
        try:
            _, hbody = extract_function_def(clean, hspec.host_func)
        except ValueError as exc:
            errs.append(("R5_HOST_FUNC_MISSING", str(exc)))
            continue
        if not re.search(hspec.head_guard_regex, hbody):
            errs.append((
                "R5_POSITIVE_HEAD_GUARD",
                f"{hspec.host_func}: missing positive-head require_arg guard",
            ))
        host_launches = list(launch_pat.finditer(hbody))
        seen_in_hosts += len(host_launches)
        actual_sig: list[tuple[str, str]] = []
        for idx, lm in enumerate(host_launches):
            kname = lm.group(1)
            targ = (lm.group(2) or "").strip()
            cfg_args = split_top_level_args(lm.group(3))
            actual_sig.append((kname, targ))
            if len(cfg_args) < 2:
                errs.append(("R5_LAUNCH_CFG", f"{hspec.host_func}[{idx}]: malformed <<<{lm.group(3)}>>>"))
                continue
            grid_x, block_x = cfg_args[0], cfg_args[1]
            if grid_x != "conv_heads":
                errs.append((
                    "R5_LAUNCH_GRID_NOT_CONV_HEADS",
                    f"{hspec.host_func}[{idx}] ({kname}): grid_x=`{grid_x}`, expected `conv_heads`",
                ))
            if block_x != "kHeadDim":
                errs.append((
                    "R5_LAUNCH_BLOCK_NOT_KHEADDIM",
                    f"{hspec.host_func}[{idx}] ({kname}): block_x=`{block_x}`, expected `kHeadDim`",
                ))
        if tuple(actual_sig) != hspec.expected_launches:
            errs.append((
                "R5_HOST_LAUNCH_SIGNATURE",
                f"{hspec.host_func}: actual={actual_sig}, expected={list(hspec.expected_launches)}",
            ))

    if seen_in_hosts != len(all_file_launches):
        errs.append((
            "R5_UNACCOUNTED_LAUNCH",
            f"found {len(all_file_launches) - seen_in_hosts} launch(es) outside the 4 audited host functions",
        ))

    return errs


# =============================================================================
# Bit-Exact IEEE-754 GPU Schedule Simulator (65-CTA Oracle vs 64-CTA Folded)
# =============================================================================

@dataclass
class KernelInputs:
    k_heads: int
    v_heads: int
    rows: int
    eps: float
    qkv_gate: list[float]      # [rows * (conv_dim + d_inner)]
    beta_alpha: list[float]    # [rows * 2 * v_heads]
    conv_w: list[float]        # [conv_dim * 4]
    past_init: list[float]     # [conv_dim * 3]
    dt: list[float]            # [v_heads]
    a: list[float]             # [v_heads]
    snap_enabled: bool
    snaps: int
    snap_slots: int
    init_head: bool
    state_init: list[int]      # [v_heads * K_STATE_FLOATS_SIM] raw uint32 words
    rank: int


@dataclass
class KernelOutputs:
    qkv_out: list[int]         # uint32 bit patterns
    alpha_out: list[int]       # uint32 bit patterns
    beta_out: list[int]        # uint32 bit patterns
    past: list[int]            # uint32 bit patterns
    snap_past: list[int]       # uint32 bit patterns
    state: list[int]           # uint32 words
    vhead0_qkv_out: list[int]  # explicit slice of CTA `2 * k_heads` own V-head output


def _simulate_conv_cta(
    b: int,
    inp: KernelInputs,
    kernel_kind: str,
    qkv_out: list[float],
    past: list[float],
    snap_past: list[float],
    state: list[int],
    *,
    bug_skip_sw_barrier: bool = False,
) -> None:
    """Exact thread-by-thread simulation of CTA `b in [0, conv_heads)`."""
    conv_heads = 2 * inp.k_heads + inp.v_heads
    conv_dim = conv_heads * K_HEAD_DIM
    d_inner = inp.v_heads * K_HEAD_DIM
    qg_stride = conv_dim + d_inner
    is_q = b < inp.k_heads
    is_qk = b < 2 * inp.k_heads
    q_scale = fdiv_f32(1.0, sqrt_f32(float(K_HEAD_DIM)))
    use_fma = kernel_kind in ("shfl_1row", "shfl_win")

    # Per-thread registers for d in 0..127
    s0 = [0.0] * K_HEAD_DIM
    s1 = [0.0] * K_HEAD_DIM
    s2 = [0.0] * K_HEAD_DIM
    w0 = [0.0] * K_HEAD_DIM
    w1 = [0.0] * K_HEAD_DIM
    w2 = [0.0] * K_HEAD_DIM
    w3 = [0.0] * K_HEAD_DIM
    for d in range(K_HEAD_DIM):
        c = b * K_HEAD_DIM + d
        w0[d] = inp.conv_w[c * 4 + 0]
        w1[d] = inp.conv_w[c * 4 + 1]
        w2[d] = inp.conv_w[c * 4 + 2]
        w3[d] = inp.conv_w[c * 4 + 3]
        s0[d] = past[c * 3 + 0]
        s1[d] = past[c * 3 + 1]
        s2[d] = past[c * 3 + 2]

    sw_prev = [0.0, 0.0, 0.0, 0.0]
    for t in range(inp.rows):
        y_vec = [0.0] * K_HEAD_DIM
        snap_slot = leap_snap_slot(inp.snap_enabled, inp.snaps, t)
        for d in range(K_HEAD_DIM):
            c = b * K_HEAD_DIM + d
            v = inp.qkv_gate[t * qg_stride + c]
            if use_fma:
                acc = fmul_f32(s0[d], w0[d])
                acc = fma_f32(s1[d], w1[d], acc)
                acc = fma_f32(s2[d], w2[d], acc)
                s_val = fma_f32(v, w3[d], acc)
            else:
                s_val = fadd_f32(
                    fadd_f32(fadd_f32(fmul_f32(s0[d], w0[d]), fmul_f32(s1[d], w1[d])), fmul_f32(s2[d], w2[d])),
                    fmul_f32(v, w3[d]),
                )
            s0[d], s1[d], s2[d] = s1[d], s2[d], v
            if snap_slot is not None:
                base = snap_slot * (conv_dim * 3) + c * 3
                snap_past[base + 0] = s0[d]
                snap_past[base + 1] = s1[d]
                snap_past[base + 2] = s2[d]
            y_vec[d] = fmul_f32(s_val, dev_sigmoid_f32(s_val))

        if is_qk:
            # 4-warp shfl_xor(16, 8, 4, 2, 1) reduction (exact lane-by-lane order)
            sq = [fmul_f32(y, y) for y in y_vec]
            sw = [0.0, 0.0, 0.0, 0.0]
            for w_idx in range(4):
                w_base = w_idx * 32
                lanes = sq[w_base : w_base + 32]
                for off in (16, 8, 4, 2, 1):
                    lanes = [fadd_f32(lanes[l], lanes[l ^ off]) for l in range(32)]
                sw[w_idx] = lanes[0]
            if bug_skip_sw_barrier and t > 0:
                # Counterexample model: fast warp 0 overwrote sw[0] with row t
                # while lagging warp 3 still reads stale sw[3] from row t-1.
                sw_read = [sw[0], sw[1], sw[2], sw_prev[3]]
            else:
                sw_read = sw
            sw_prev = sw
            ss = fadd_f32(fadd_f32(sw_read[0], sw_read[1]), fadd_f32(sw_read[2], sw_read[3]))
            if use_fma:
                inv = rsqrt_f32(fadd_f32(ss, inp.eps))
                for d in range(K_HEAD_DIM):
                    val = fmul_f32(y_vec[d], inv)
                    if is_q:
                        val = fmul_f32(val, q_scale)
                    y_vec[d] = val
            else:
                denom = sqrt_f32(fadd_f32(ss, inp.eps))
                for d in range(K_HEAD_DIM):
                    val = fdiv_f32(y_vec[d], denom)
                    if is_q:
                        val = fmul_f32(val, q_scale)
                    y_vec[d] = val

        for d in range(K_HEAD_DIM):
            c = b * K_HEAD_DIM + d
            qkv_out[t * conv_dim + c] = y_vec[d]

    for d in range(K_HEAD_DIM):
        c = b * K_HEAD_DIM + d
        past[c * 3 + 0] = s0[d]
        past[c * 3 + 1] = s1[d]
        past[c * 3 + 2] = s2[d]


def _simulate_init_head_cta(b: int, inp: KernelInputs, state: list[int]) -> None:
    if not inp.init_head or b >= inp.v_heads:
        return
    base = b * K_STATE_FLOATS_SIM
    slot = state[base : base + K_STATE_FLOATS_SIM]
    if slot[0] != K_PACK_MAGIC and all(w == 0 for w in slot):
        state[base + 0] = K_PACK_MAGIC
        state[base + 1] = 0
        state[base + 2] = inp.rank & 0xFFFFFFFF
        for i in range(3, K_STATE_FLOATS_SIM):
            state[base + i] = 0x3C003C00  # packed fp16 1.0f sentinel


def _simulate_gates_cta(
    inp: KernelInputs,
    kernel_kind: str,
    alpha_out: list[float],
    beta_out: list[float],
    *,
    bug_no_stride_loop: bool = False,
    bug_dt_at_index: bool = False,
    bug_ba_stride_v: bool = False,
) -> None:
    """Exact thread-by-thread gate computation with optional fault injection for CE1..CE5."""
    total = inp.v_heads if kernel_kind == "shfl_1row" else inp.rows * inp.v_heads
    for d in range(K_BLOCK_DIM):
        at = d
        while at < total:
            if kernel_kind == "shfl_1row":
                t, h = 0, at
            else:
                t = at // inp.v_heads
                h = at - t * inp.v_heads
            row_stride = inp.v_heads if bug_ba_stride_v else (2 * inp.v_heads)
            ba_off = t * row_stride
            raw_b = inp.beta_alpha[ba_off + h]
            raw_a = inp.beta_alpha[ba_off + inp.v_heads + h]
            idx_param = (at % inp.v_heads) if (bug_dt_at_index and at >= inp.v_heads) else (at if bug_dt_at_index else h)
            # For CE3 specifically, simulate wrong dt[at] by reading out-of-head slot
            if bug_dt_at_index:
                dt_val = inp.dt[at] if at < inp.v_heads else f32(9.876543)
                a_val = inp.a[at] if at < inp.v_heads else f32(-1.234567)
            else:
                dt_val = inp.dt[idx_param]
                a_val = inp.a[idx_param]
            g = fadd_f32(raw_a, dt_val)
            sp = g if g > f32(20.0) else log_f32(fadd_f32(1.0, exp_f32(g)))
            alpha_out[at] = exp_f32(fmul_f32(sp, a_val))
            beta_out[at] = dev_sigmoid_f32(raw_b)
            if bug_no_stride_loop:
                break
            at += K_BLOCK_DIM


def simulate_kernel(
    inp: KernelInputs,
    kernel_kind: str,
    mode: str,
    cta_order: str = "asc",
    seed: int = 0,
    *,
    bug_no_stride_loop: bool = False,
    bug_dt_at_index: bool = False,
    bug_ba_stride_v: bool = False,
    bug_orphan_gate_branch: bool = False,
    bug_pollute_vhead0: bool = False,
    bug_skip_sw_barrier: bool = False,
) -> KernelOutputs:
    """Simulate either `65cta_oracle` or `64cta_folded` under arbitrary CTA execution order."""
    assert mode in ("65cta_oracle", "64cta_folded")
    conv_heads = 2 * inp.k_heads + inp.v_heads
    conv_dim = conv_heads * K_HEAD_DIM
    total_gates = inp.rows * inp.v_heads
    # Fill output buffers with deterministic sentinel so uncomputed slots are immediately caught.
    poison = f32(-777.25)
    qkv_out = [poison] * (inp.rows * conv_dim)
    alpha_out = [poison] * total_gates
    beta_out = [poison] * total_gates
    past = list(inp.past_init)
    snap_past = [poison] * (inp.snap_slots * conv_dim * 3)
    state = list(inp.state_init)

    grid_x = conv_heads + 1 if mode == "65cta_oracle" else conv_heads
    ctas = list(range(grid_x))
    if cta_order == "desc":
        ctas.reverse()
    elif cta_order == "v_first":
        ctas = [b for b in ctas if b >= 2 * inp.k_heads] + [b for b in ctas if b < 2 * inp.k_heads]
    elif cta_order == "rand":
        rng = random.Random(seed)
        rng.shuffle(ctas)
    elif cta_order != "asc":
        raise ValueError(f"Unknown cta_order: {cta_order}")

    for b in ctas:
        if mode == "65cta_oracle":
            if b == conv_heads:
                _simulate_gates_cta(inp, kernel_kind, alpha_out, beta_out)
                continue
            if b >= conv_heads:
                continue
            _simulate_conv_cta(b, inp, kernel_kind, qkv_out, past, snap_past, state)
            _simulate_init_head_cta(b, inp, state)
        else:
            if b >= conv_heads:
                continue
            _simulate_conv_cta(
                b, inp, kernel_kind, qkv_out, past, snap_past, state,
                bug_skip_sw_barrier=bug_skip_sw_barrier,
            )
            gate_cta = conv_heads if bug_orphan_gate_branch else (2 * inp.k_heads)
            if b == gate_cta:
                _simulate_gates_cta(
                    inp, kernel_kind, alpha_out, beta_out,
                    bug_no_stride_loop=bug_no_stride_loop,
                    bug_dt_at_index=bug_dt_at_index,
                    bug_ba_stride_v=bug_ba_stride_v,
                )
                if bug_pollute_vhead0 and inp.v_heads > 0:
                    qkv_out[2 * inp.k_heads * K_HEAD_DIM] = beta_out[0]
            _simulate_init_head_cta(b, inp, state)

    vhead0_slice: list[int] = []
    if inp.v_heads > 0:
        for t in range(inp.rows):
            base = t * conv_dim + (2 * inp.k_heads) * K_HEAD_DIM
            vhead0_slice.extend(f32_bits(x) for x in qkv_out[base : base + K_HEAD_DIM])

    return KernelOutputs(
        qkv_out=[f32_bits(x) for x in qkv_out],
        alpha_out=[f32_bits(x) for x in alpha_out],
        beta_out=[f32_bits(x) for x in beta_out],
        past=[f32_bits(x) for x in past],
        snap_past=[f32_bits(x) for x in snap_past],
        state=state,
        vhead0_qkv_out=vhead0_slice,
    )


def make_inputs(
    k_heads: int,
    v_heads: int,
    rows: int,
    *,
    init_head: bool,
    state_init_kind: str,
    snap_mode: str,
    value_profile: str,
    seed: int,
) -> KernelInputs:
    rng = random.Random(seed)
    conv_heads = 2 * k_heads + v_heads
    conv_dim = conv_heads * K_HEAD_DIM
    d_inner = v_heads * K_HEAD_DIM
    qg_stride = conv_dim + d_inner

    def rand_f32(lo: float, hi: float) -> float:
        return f32(rng.uniform(lo, hi))

    qkv_gate = [rand_f32(-2.5, 2.5) for _ in range(rows * qg_stride)]
    beta_alpha = [rand_f32(-3.0, 3.0) for _ in range(rows * 2 * v_heads)]
    conv_w = [rand_f32(-1.2, 1.2) for _ in range(conv_dim * 4)]
    past_init = [rand_f32(-1.5, 1.5) for _ in range(conv_dim * 3)]
    dt = [rand_f32(-2.0, 2.0) for _ in range(v_heads)]
    a = [rand_f32(-1.5, -0.05) for _ in range(v_heads)]

    if value_profile == "softplus_boundary":
        # Pack exact g == 20.0f ± {0, 1} ULP and deep negative/positive transitions across heads/rows
        boundary_gs = [
            bits_to_f32(f32_bits(20.0) - 1),
            f32(20.0),
            bits_to_f32(f32_bits(20.0) + 1),
            f32(19.5),
            f32(20.5),
            f32(0.0),
            f32(-0.0),
            f32(-30.0),
        ]
        for h in range(v_heads):
            dt[h] = f32(0.0)
            a[h] = f32(-0.25 if (h & 1) == 0 else -0.05)
        for t in range(rows):
            for h in range(v_heads):
                idx = t * (2 * v_heads)
                beta_alpha[idx + h] = boundary_gs[(t + h) % len(boundary_gs)]
                beta_alpha[idx + v_heads + h] = boundary_gs[(t * 3 + h) % len(boundary_gs)]
    elif value_profile == "extremes_and_neg_zero":
        special_ba = [f32(-88.0), f32(-40.0), f32(-0.0), f32(0.0), f32(20.0), f32(40.0), f32(80.0), f32(120.0)]
        special_a = [f32(-0.5), f32(-0.01), f32(-0.0), f32(0.0), f32(-1.0)]
        for h in range(v_heads):
            dt[h] = f32(-0.0) if (h % 3 == 0) else f32(0.25)
            a[h] = special_a[h % len(special_a)]
        for t in range(rows):
            for h in range(v_heads):
                idx = t * (2 * v_heads)
                beta_alpha[idx + h] = special_ba[(t + h) % len(special_ba)]
                beta_alpha[idx + v_heads + h] = special_ba[(t * 5 + h) % len(special_ba)]
        for i in range(0, len(qkv_gate), 17):
            qkv_gate[i] = f32(-0.0)
        for i in range(0, len(past_init), 19):
            past_init[i] = f32(-0.0)
    elif value_profile != "normal":
        raise ValueError(f"Unknown value_profile: {value_profile}")

    if snap_mode == "none":
        snap_enabled, snaps, snap_slots = False, 0, 0
    elif snap_mode == "row0_only":
        snap_enabled, snaps, snap_slots = True, 1, 1
    elif snap_mode == "all":
        active_rows = min(rows, 32)
        snaps = (1 << active_rows) - 1
        snap_enabled, snap_slots = True, active_rows
    elif snap_mode == "sparse_mask":
        snaps = 0
        for r in range(min(rows, 32)):
            if r % 2 == 0 or r == rows - 1:
                snaps |= (1 << r)
        snap_enabled, snap_slots = True, snaps.bit_count()
    elif snap_mode == "null_ptr_nonzero_mask":
        # Mirrors host `sn_p = snap_past ? snaps : 0u` when snap_past == nullptr
        snap_enabled, snaps, snap_slots = False, 0xFFFF, 0
    else:
        raise ValueError(f"Unknown snap_mode: {snap_mode}")

    state_init = [0] * (v_heads * K_STATE_FLOATS_SIM)
    if state_init_kind == "mixed":
        for h in range(v_heads):
            base = h * K_STATE_FLOATS_SIM
            if h % 3 == 1:
                state_init[base + 0] = K_PACK_MAGIC
                state_init[base + 2] = 7
            elif h % 3 == 2:
                state_init[base + 5] = 0xDEADBEEF  # non-zero uninitialized slot -> must NOT init
    elif state_init_kind == "already_packed":
        for h in range(v_heads):
            state_init[h * K_STATE_FLOATS_SIM] = K_PACK_MAGIC
    elif state_init_kind != "all_zero":
        raise ValueError(f"Unknown state_init_kind: {state_init_kind}")

    return KernelInputs(
        k_heads=k_heads,
        v_heads=v_heads,
        rows=rows,
        eps=f32(1e-6),
        qkv_gate=qkv_gate,
        beta_alpha=beta_alpha,
        conv_w=conv_w,
        past_init=past_init,
        dt=dt,
        a=a,
        snap_enabled=snap_enabled,
        snaps=snaps,
        snap_slots=snap_slots,
        init_head=init_head,
        state_init=state_init,
        rank=4,
    )


def assert_bit_exact(label: str, ref: KernelOutputs, got: KernelOutputs) -> None:
    fields = ("qkv_out", "alpha_out", "beta_out", "past", "snap_past", "state", "vhead0_qkv_out")
    for name in fields:
        a = getattr(ref, name)
        b = getattr(got, name)
        if a != b:
            for idx, (u, v) in enumerate(zip(a, b)):
                if u != v:
                    raise AssertionError(
                        f"[{label}] 0-ULP mismatch in `{name}` at idx={idx}: "
                        f"ref=0x{u:08x} ({bits_to_f32(u)!r}) vs got=0x{v:08x} ({bits_to_f32(v)!r})"
                    )
            raise AssertionError(f"[{label}] length mismatch in `{name}`: {len(a)} vs {len(b)}")


# =============================================================================
# R6: Constrained Combinatorial Testing (CCT) Table — Error-Prone Subsets First
# =============================================================================

@dataclass(frozen=True)
class CctCase:
    name: str
    kernel_kind: str
    k_heads: int
    v_heads: int
    rows: int
    init_head: bool
    state_init_kind: str
    snap_mode: str
    value_profile: str
    schedules: tuple[str, ...]


CCT_CASES: tuple[CctCase, ...] = (
    # 1. Error-prone stride-loop overflow (v_heads > 128, rows*v_heads > 128, rows > 8!)
    CctCase("large_vheads_192_single", "shfl_1row", 8, 192, 1, True, "mixed", "row0_only", "normal", ("asc", "desc", "rand")),
    CctCase("large_vheads_192_win3_total576", "shfl_win", 4, 192, 3, True, "mixed", "sparse_mask", "normal", ("asc", "v_first", "rand")),
    CctCase("raw_fp16_rows16_total512", "shfl_win", 16, 32, 16, False, "all_zero", "sparse_mask", "normal", ("asc", "desc")),
    CctCase("generic_rows12_v45_total540", "generic", 7, 45, 12, False, "all_zero", "all", "normal", ("asc", "rand")),
    # 2. InitHead + `2 * k_heads < v_heads` triple-role overlap on CTA `b == 2 * k_heads`
    CctCase("overlap_2k_lt_v_single_zero", "shfl_1row", 4, 16, 1, True, "all_zero", "row0_only", "normal", ("asc", "desc", "v_first")),
    CctCase("overlap_2k_lt_v_single_mixed", "shfl_1row", 4, 16, 1, True, "mixed", "none", "softplus_boundary", ("asc", "rand")),
    CctCase("overlap_2k_lt_v_win3_mixed", "shfl_win", 1, 16, 3, True, "mixed", "sparse_mask", "extremes_and_neg_zero", ("asc", "v_first", "rand")),
    CctCase("overlap_2k_lt_v_generic_packed", "generic", 3, 19, 5, True, "already_packed", "all", "softplus_boundary", ("asc", "desc")),
    # 3. Non-power-of-two odd triples (div/mod boundary hazards)
    CctCase("odd_3_5_1_shfl", "shfl_1row", 3, 5, 1, True, "mixed", "row0_only", "softplus_boundary", ("asc", "rand")),
    CctCase("odd_5_7_3_win", "shfl_win", 5, 7, 3, True, "all_zero", "sparse_mask", "extremes_and_neg_zero", ("asc", "desc")),
    CctCase("odd_7_13_11_total143_win", "shfl_win", 7, 13, 11, False, "all_zero", "sparse_mask", "normal", ("asc", "v_first", "rand")),
    CctCase("odd_17_3_5_2k_gt_v_generic", "generic", 17, 3, 5, True, "all_zero", "null_ptr_nonzero_mask", "normal", ("asc", "desc")),
    # 4. Minimal degenerate boundary (1, 1, 1) -> conv_heads=3, b=2
    CctCase("minimal_1_1_1_shfl", "shfl_1row", 1, 1, 1, True, "all_zero", "row0_only", "extremes_and_neg_zero", ("asc", "desc")),
    CctCase("minimal_1_1_2_win", "shfl_win", 1, 1, 2, True, "mixed", "all", "softplus_boundary", ("asc", "v_first")),
    # 5. Qwen4 production target (k_heads=16, v_heads=32 -> exact 64 CTAs = 2.0 full waves on 32-MP S80)
    CctCase("qwen4_64cta_rows1_init_true", "shfl_1row", 16, 32, 1, True, "mixed", "row0_only", "normal", ("asc", "desc", "v_first", "rand")),
    CctCase("qwen4_64cta_rows1_raw_fp16", "shfl_1row", 16, 32, 1, False, "all_zero", "none", "softplus_boundary", ("asc", "rand")),
    CctCase("qwen4_64cta_rows2_win", "shfl_win", 16, 32, 2, True, "all_zero", "all", "normal", ("asc", "desc")),
    CctCase("qwen4_64cta_rows4_win", "shfl_win", 16, 32, 4, False, "all_zero", "sparse_mask", "extremes_and_neg_zero", ("asc", "v_first", "rand")),
    CctCase("qwen4_64cta_rows8_total256_win", "shfl_win", 16, 32, 8, True, "mixed", "sparse_mask", "softplus_boundary", ("asc", "desc", "v_first", "rand")),
    CctCase("qwen4_64cta_rows8_generic", "generic", 16, 32, 8, False, "all_zero", "null_ptr_nonzero_mask", "extremes_and_neg_zero", ("asc", "rand")),
)


def run_r6_cct_oracle() -> int:
    """Execute all CCT combinations across all CTA schedules; return total schedule checks."""
    checks = 0
    for idx, tc in enumerate(CCT_CASES):
        inp = make_inputs(
            tc.k_heads,
            tc.v_heads,
            tc.rows,
            init_head=tc.init_head,
            state_init_kind=tc.state_init_kind,
            snap_mode=tc.snap_mode,
            value_profile=tc.value_profile,
            seed=20261210 + idx * 97,
        )
        # Verify structural wave property for Qwen4 cases
        if tc.name.startswith("qwen4_64cta_"):
            conv_heads = 2 * tc.k_heads + tc.v_heads
            assert conv_heads == 64 and conv_heads % 32 == 0, f"{tc.name}: expected 64 CTAs"
            assert 2 * tc.k_heads == 32 and (2 * tc.k_heads) < conv_heads

        ref_65 = simulate_kernel(inp, tc.kernel_kind, "65cta_oracle", cta_order="asc")
        # Sanity: no poison values survive in alpha_out / beta_out / qkv_out
        poison_bits = f32_bits(f32(-777.25))
        assert poison_bits not in ref_65.alpha_out, f"{tc.name}: poison in ref alpha_out"
        assert poison_bits not in ref_65.beta_out, f"{tc.name}: poison in ref beta_out"
        assert poison_bits not in ref_65.qkv_out, f"{tc.name}: poison in ref qkv_out"

        for s_idx, sched in enumerate(tc.schedules):
            got_64 = simulate_kernel(
                inp, tc.kernel_kind, "64cta_folded", cta_order=sched, seed=9001 + idx * 13 + s_idx
            )
            assert_bit_exact(f"{tc.name}/{sched}", ref_65, got_64)
            checks += 1
    return checks


# =============================================================================
# R7: Explicit Adversarial Counterexample Proofs (CE1..CE6)
# =============================================================================

@dataclass(frozen=True)
class CounterexampleSpec:
    cid: str
    desc: str
    kernel_kind: str
    k_heads: int
    v_heads: int
    rows: int
    fault_kwargs: dict[str, bool]
    expected_broken_field: str


COUNTEREXAMPLES: tuple[CounterexampleSpec, ...] = (
    CounterexampleSpec(
        cid="CE1",
        desc="Single-row gate drops stride loop (`if (d < v_heads)` loses heads 128..191)",
        kernel_kind="shfl_1row",
        k_heads=8,
        v_heads=192,
        rows=1,
        fault_kwargs={"bug_no_stride_loop": True},
        expected_broken_field="alpha_out",
    ),
    CounterexampleSpec(
        cid="CE2",
        desc="Window gate drops stride loop (`if (d < total)` loses rows 4..7 at total=256)",
        kernel_kind="shfl_win",
        k_heads=16,
        v_heads=32,
        rows=8,
        fault_kwargs={"bug_no_stride_loop": True},
        expected_broken_field="alpha_out",
    ),
    CounterexampleSpec(
        cid="CE3",
        desc="Multi-row gate indexes `dt[at]`/`a[at]` instead of `dt[h]`/`a[h]`",
        kernel_kind="shfl_win",
        k_heads=16,
        v_heads=32,
        rows=4,
        fault_kwargs={"bug_dt_at_index": True},
        expected_broken_field="alpha_out",
    ),
    CounterexampleSpec(
        cid="CE4",
        desc="Grid cut to `conv_heads` while gate branch left at dead `b == conv_heads`",
        kernel_kind="shfl_1row",
        k_heads=16,
        v_heads=32,
        rows=1,
        fault_kwargs={"bug_orphan_gate_branch": True},
        expected_broken_field="alpha_out",
    ),
    CounterexampleSpec(
        cid="CE5",
        desc="Folded gate branch accidentally corrupts CTA `2*k_heads` own V-head 0 `qkv_out`",
        kernel_kind="shfl_1row",
        k_heads=16,
        v_heads=32,
        rows=1,
        fault_kwargs={"bug_pollute_vhead0": True},
        expected_broken_field="vhead0_qkv_out",
    ),
    CounterexampleSpec(
        cid="CE6",
        desc="Window kernel omits `if (t + 1 < rows) __syncthreads();` causing sw[4] WAR race",
        kernel_kind="shfl_win",
        k_heads=16,
        v_heads=32,
        rows=4,
        fault_kwargs={"bug_skip_sw_barrier": True},
        expected_broken_field="qkv_out",
    ),
    CounterexampleSpec(
        cid="CE7",
        desc="Multi-row gate uses `beta_alpha` row stride `v_heads` instead of `2 * v_heads`",
        kernel_kind="shfl_win",
        k_heads=16,
        v_heads=32,
        rows=4,
        fault_kwargs={"bug_ba_stride_v": True},
        expected_broken_field="beta_out",
    ),
)


def run_r7_counterexamples() -> int:
    for idx, ce in enumerate(COUNTEREXAMPLES):
        inp = make_inputs(
            ce.k_heads, ce.v_heads, ce.rows,
            init_head=True, state_init_kind="mixed", snap_mode="sparse_mask",
            value_profile="normal", seed=7700 + idx,
        )
        ref = simulate_kernel(inp, ce.kernel_kind, "65cta_oracle", cta_order="asc")
        buggy = simulate_kernel(inp, ce.kernel_kind, "64cta_folded", cta_order="asc", **ce.fault_kwargs)
        ref_field = getattr(ref, ce.expected_broken_field)
        bug_field = getattr(buggy, ce.expected_broken_field)
        if ref_field == bug_field:
            raise AssertionError(f"{ce.cid} FAILED to trigger falsification on `{ce.expected_broken_field}`: {ce.desc}")
    return len(COUNTEREXAMPLES)


# =============================================================================
# R8: Meta-QA Negative Source Mutation Self-Check (14 Targeted Mutations, 0 FN)
# =============================================================================

def _replace_once(src: str, old: str, new: str, label: str) -> str:
    if old not in src:
        raise AssertionError(f"Mutation `{label}` anchor not found in source: {old!r}")
    return src.replace(old, new, 1)


def _replace_in_kernel(src: str, kernel_name: str, old: str, new: str, label: str) -> str:
    clean = strip_comments(src)
    # Locate kernel in raw_src directly
    m = re.search(rf"\b{re.escape(kernel_name)}\s*\(", src)
    assert m is not None, f"Mutation `{label}`: kernel `{kernel_name}` not found"
    pos = src.find(old, m.start())
    assert pos != -1, f"Mutation `{label}`: anchor {old!r} not found in `{kernel_name}`"
    _ = clean
    return src[:pos] + new + src[pos + len(old) :]


@dataclass(frozen=True)
class MutationSpec:
    mid: str
    desc: str
    expected_tags: tuple[str, ...]
    mutate: Callable[[str], str]


MUTATIONS: tuple[MutationSpec, ...] = (
    MutationSpec(
        "M01",
        "Revert one launch site to `<<<conv_heads + 1, kHeadDim, 0, st>>>`",
        ("R1_CONV_HEADS_PLUS_1", "R5_LAUNCH_GRID_NOT_CONV_HEADS"),
        lambda s: _replace_once(
            s,
            "leap_q4_conv_l2_gates_shfl_musa_kernel<true><<<conv_heads, kHeadDim, 0, st>>>",
            "leap_q4_conv_l2_gates_shfl_musa_kernel<true><<<conv_heads + 1, kHeadDim, 0, st>>>",
            "M01",
        ),
    ),
    MutationSpec(
        "M02",
        "Leave dead `if (b == conv_heads)` branch in single-row kernel",
        ("R1_B_EQ_CONV_HEADS", "R2_MISSING_GATE_FOLD_2K"),
        lambda s: _replace_in_kernel(
            s, "leap_q4_conv_l2_gates_shfl_musa_kernel",
            "if (b == 2 * k_heads) {", "if (b == conv_heads) {", "M02",
        ),
    ),
    MutationSpec(
        "M03",
        "Drop `if (b >= conv_heads) return;` bounds guard in single-row kernel",
        ("R2_MISSING_BOUNDS_GUARD",),
        lambda s: _replace_in_kernel(
            s, "leap_q4_conv_l2_gates_shfl_musa_kernel",
            "if (b >= conv_heads) return;", "/* guard removed */", "M03",
        ),
    ),
    MutationSpec(
        "M04",
        "Fold window gates into Q-head CTA `b == 0` instead of V-head CTA `b == 2 * k_heads`",
        ("R2_MISSING_GATE_FOLD_2K",),
        lambda s: _replace_in_kernel(
            s, "leap_q4_conv_l2_gates_shfl_window_musa_kernel",
            "if (b == 2 * k_heads) {", "if (b == 0) {", "M04",
        ),
    ),
    MutationSpec(
        "M05",
        "Hoist gate block above `qkv_out[c] = y;` (extends conv register live range)",
        ("R2_GATE_BEFORE_CONV_DEAD",),
        lambda s: _replace_in_kernel(
            s, "leap_q4_conv_l2_gates_shfl_musa_kernel",
            "    qkv_out[c] = y;\n\n    if (b == 2 * k_heads) {",
            "    if (b == 2 * k_heads) { /* hoisted */ }\n    qkv_out[c] = y;\n    if (false) {",
            "M05",
        ),
    ),
    MutationSpec(
        "M06",
        "Replace single-row stride loop with single-shot `if (d < v_heads)`",
        ("R3_SINGLE_ROW_STRIDE_LOOP",),
        lambda s: _replace_in_kernel(
            s, "leap_q4_conv_l2_gates_shfl_musa_kernel",
            "for (int i = d; i < v_heads; i += int(blockDim.x)) {",
            "if (d < v_heads) { const int i = d;",
            "M06",
        ),
    ),
    MutationSpec(
        "M07",
        "Replace window stride loop with single-shot `if (d < total)`",
        ("R3_MULTI_ROW_STRIDE_LOOP",),
        lambda s: _replace_in_kernel(
            s, "leap_q4_conv_l2_gates_shfl_window_musa_kernel",
            "for (int at = d; at < total; at += int(blockDim.x)) {",
            "if (d < total) { const int at = d;",
            "M07",
        ),
    ),
    MutationSpec(
        "M08",
        "Mis-index `dt[at]` instead of `dt[h]` in window kernel",
        ("R3_MULTI_ROW_HEAD_INDEX_BUG",),
        lambda s: _replace_in_kernel(
            s, "leap_q4_conv_l2_gates_shfl_window_musa_kernel",
            "const float g = raw_a + dt[h];",
            "const float g = raw_a + dt[at];",
            "M08",
        ),
    ),
    MutationSpec(
        "M09",
        "Corrupt `beta_alpha` row stride from `2 * v_heads` to `v_heads` in generic kernel",
        ("R3_MULTI_ROW_BA_STRIDE",),
        lambda s: _replace_in_kernel(
            s, "leap_q4_conv_l2_gates_kernel",
            "beta_alpha + std::size_t(t) * std::size_t(2 * v_heads);",
            "beta_alpha + std::size_t(t) * std::size_t(v_heads);",
            "M09",
        ),
    ),
    MutationSpec(
        "M10",
        "Drop `if (t + 1 < rows) __syncthreads();` in window kernel is_qk loop",
        ("R3_WINDOW_SW_WAR_BARRIER",),
        lambda s: _replace_in_kernel(
            s, "leap_q4_conv_l2_gates_shfl_window_musa_kernel",
            "if (t + 1 < rows) __syncthreads();",
            "/* war barrier removed */",
            "M10",
        ),
    ),
    MutationSpec(
        "M11",
        "Inject forbidden cross-CTA `__musa_barrier_slc()` in single-row kernel",
        ("R4_CROSS_CTA_SYNC",),
        lambda s: _replace_in_kernel(
            s, "leap_q4_conv_l2_gates_shfl_musa_kernel",
            "qkv_out[c] = y;",
            "qkv_out[c] = y; __musa_barrier_slc();",
            "M11",
        ),
    ),
    MutationSpec(
        "M12",
        "Smuggle local stack array `float spill[4];` on same line as `__shared__ float sw[4];`",
        ("R4_LOCAL_STACK_ARRAY",),
        lambda s: _replace_in_kernel(
            s, "leap_q4_conv_l2_gates_shfl_musa_kernel",
            "__shared__ float sw[4];",
            "__shared__ float sw[4]; float spill[4];",
            "M12",
        ),
    ),
    MutationSpec(
        "M13",
        "Break deterministic conv4 FMA chain in single-row MUSA kernel",
        ("R4_CONV4_FMA_ORDER",),
        lambda s: _replace_in_kernel(
            s, "leap_q4_conv_l2_gates_shfl_musa_kernel",
            "fmaf(v, w3, fmaf(s2, w2, fmaf(s1, w1, __fmul_rn(s0, w0))))",
            "s0 * w0 + s1 * w1 + s2 * w2 + v * w3",
            "M13",
        ),
    ),
    MutationSpec(
        "M14",
        "Remove positive-head `require_arg` entry guard in `leap_q4_gdn_raw_fp16_decode_fused`",
        ("R5_POSITIVE_HEAD_GUARD",),
        lambda s: _replace_once(
            s,
            'require_arg(v_heads > 0 && k_heads > 0, "leap_q4_gdn_raw_fp16_decode_fused: heads must be positive");',
            "/* guard deleted */",
            "M14",
        ),
    ),
    MutationSpec(
        "M15",
        "Move folded gate block AFTER `if constexpr (InitHead)` in single-row kernel",
        ("R2_GATE_AFTER_INIT_HEAD",),
        lambda s: _replace_in_kernel(
            s, "leap_q4_conv_l2_gates_shfl_musa_kernel",
            "    if (b == 2 * k_heads) {",
            "    if constexpr (InitHead) {}\n    if (b == 2 * k_heads) {",
            "M15",
        ),
    ),
    MutationSpec(
        "M16",
        "Alter softplus saturation threshold from `20.0f` to `10.0f` in window kernel",
        ("R3_GATE_SOFTPLUS_FORMULA",),
        lambda s: _replace_in_kernel(
            s, "leap_q4_conv_l2_gates_shfl_window_musa_kernel",
            "g > 20.0f ? g : logf(1.0f + expf(g))",
            "g > 10.0f ? g : logf(1.0f + expf(g))",
            "M16",
        ),
    ),
    MutationSpec(
        "M17",
        "Corrupt launch block dimension from `kHeadDim` to `256` at raw_fp16 window site",
        ("R5_LAUNCH_BLOCK_NOT_KHEADDIM",),
        lambda s: _replace_once(
            s,
            "leap_q4_conv_l2_gates_shfl_window_musa_kernel<false><<<conv_heads, kHeadDim, 0, st>>>",
            "leap_q4_conv_l2_gates_shfl_window_musa_kernel<false><<<conv_heads, 256, 0, st>>>",
            "M17",
        ),
    ),
)


def run_r8_meta_qa(real_src: str) -> tuple[int, int]:
    # 1. Real source must pass 100% cleanly (0 FP; catches genuine regressions as RED)
    real_errs = audit_gdn_64cta(real_src)
    if real_errs:
        formatted = "\n".join(f"  - [{tag}] {msg}" for tag, msg in real_errs)
        raise AssertionError(f"Real gdn_leap.hip FAILED Wave L5 64-CTA audit:\n{formatted}")

    # 2. Every negative mutation MUST be caught by all its expected tags (0 FN)
    for mut in MUTATIONS:
        mutated = mut.mutate(real_src)
        errs = audit_gdn_64cta(mutated)
        got_tags = {tag for tag, _ in errs}
        missing = [t for t in mut.expected_tags if t not in got_tags]
        if missing:
            raise AssertionError(
                f"Meta-QA FALSE NEGATIVE on {mut.mid} ({mut.desc}): "
                f"expected tags {mut.expected_tags}, missing {missing}, got {sorted(got_tags)}"
            )
    return len(HOST_LAUNCH_SPECS), len(MUTATIONS)


# =============================================================================
# Main Entrypoint
# =============================================================================

def main() -> int:
    if not GDN_HIP.is_file():
        print(f"FAIL: missing target source {GDN_HIP}", file=sys.stderr)
        return 1

    real_src = GDN_HIP.read_text(encoding="utf-8")

    # Sanity self-test on exact fma_f32 double-rounding corner
    # 1.0 + 2^-24 + 2^-48 must round UP to 1.0 + 2^-23 (whereas double-rounding rounds to even 1.0)
    a_t = bits_to_f32(0x3F800001)  # 1 + 2^-23
    b_t = bits_to_f32(0x33800000)  # 2^-24
    # a_t * b_t = 2^-24 + 2^-47; + 1.0 = 1 + 2^-24 + 2^-47 -> strictly > midpoint -> 1 + 2^-23
    assert f32_bits(fma_f32(a_t, b_t, 1.0)) == 0x3F800001, "fma_f32 double-rounding sanity failed"

    host_cnt, mut_cnt = run_r8_meta_qa(real_src)
    cct_checks = run_r6_cct_oracle()
    ce_cnt = run_r7_counterexamples()

    print(
        f"PASS [Wave L5 GDN 64-CTA QA]: "
        f"R1-R5 real source audit CLEAN (3 kernels, {host_cnt} host funcs, 9 launches) | "
        f"R6 CCT bit-exact 0-ULP ({len(CCT_CASES)} configs x {cct_checks} schedules) | "
        f"R7 counterexamples ({ce_cnt}/{ce_cnt} falsified) | "
        f"R8 Meta-QA mutations ({mut_cnt}/{mut_cnt} caught, 0 FP, 0 FN)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
