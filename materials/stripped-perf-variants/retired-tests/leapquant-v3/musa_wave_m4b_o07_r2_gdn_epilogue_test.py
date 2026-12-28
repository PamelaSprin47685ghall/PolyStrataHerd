#!/usr/bin/env python3
"""Wave M4 Slice B Adversarial QA Suite (O-07-r2 + imma_mixed*_r2 <= 3 KiB SMEM):
Zero-Barrier, Zero-Atomic, 0-LMEM, 0-ULP 2-Row GDN `conv4 + SiLU + past + snap_past + alpha/beta`
Epilogue Fusion into `imma_mixed2_gdn_conv_gates_r2_kernel` + 2-Pass K-Half `<= 3 KiB` SMEM
Breakthrough for `imma_mixed{2..5}_u4u8_rN_kernel<2>` (or dedicated `r2` dispatch).

Hardware First Principles (MTT S80 mp_21, MUSA 4.3.0):
  1. 4-Cluster 3 KiB SMEM Occupancy Cliff: static SMEM <= 3,072 B keeps 4 CTA/MP;
     `sx[2 * 512]` = 4,096 B drops occupancy. 2-Pass K-Half (`[0..1024)` + `[1024..2048)`)
     holds `sx[512]` (2,048 B) + warp scratch <= 2,560 B while reading each weight `uint4` ONCE.
  2. Static Global-Atomic Degrade Law: ANY `.global_atomic_count > 0` (even in a dead branch)
     degrades kernel latency ~3.65x. Strictly 0 `atomicAdd`/`atomicCAS`/`atomicExch`.
  3. 0-LMEM Iron Law: zero non-`__shared__` stack arrays -> 0 B/thread local memory.

Ordered Requirements (N = 5 primary groups, preserving precedence & sequence):
  R1  [O-07-r2 Kernel & Launcher Contract in `imma_repack.hip` / `imma_repack.hpp`]:
      - `imma_mixed2_gdn_conv_gates_r2_kernel` inside `#if defined(__MUSA_BUILD__)`,
        `__launch_bounds__(256, 4)`, 0 atomics, 0 cross-CTA barriers (`__musa_barrier_slc` /
        `__threadfence`), 0 stack local arrays (0-LMEM), static SMEM <= 2,560 B (forbids
        `sx[1024]` / `sx[2*512]`).
      - U8-first (`blk == 0` runs 2-Pass K-Half `beta_alpha` `0..15` + `16..31`; `blk >= 1`
        runs 2-Pass K-Half `wqkv_gate` `0..7` + `8..15`), 2-deep prefetch with `kt + 1 < ...`
        tail guard, single weight pass (each `uint4` loaded once).
      - Exact 2-step causal `fmaf` conv4 + SiLU + `past = {s2, v0, v1}` + exact `__popc`
        `snap_past` indexing (`snaps == 2` MUST write slot 0, NEVER `snap_past + snap_stride`!)
        + `z` passthrough (`qkv_gate_out[mr]` and `qkv_gate_out[wqkv_n_out + mr]`)
        + 2-row `beta_out`/`alpha_out` (`+ v_heads` stride).
      - Host launcher `imma_mixed2_gdn_conv_gates_r2` declared in `imma_repack.hpp`, defined in
        `imma_repack.hip`, with full null/shape/type/pad guards and `sn_p = snap_past ? snaps : 0u`.
  R2  [`imma_mixed{2,3,4,5}_u4u8_rN_kernel` `R == 2` 2-Pass K-Half `<= 3 KiB` SMEM & `R == 4` Intact]:
      - For all 4 mixed kernels (`mixed2`, `mixed3`, `mixed4`, `mixed5`), the `rows == 2` path
        MUST use 2-Pass K-Half `sx[512]` with static SMEM <= 2,560 B (<= 3,072 B cliff),
        0-LMEM, 0-atomic, single weight pass, 2-deep prefetch with tail guard.
      - Accepts BOTH valid C++ designs (parameterized `if constexpr (R == 2)` with conditional
        SMEM inside `rN_kernel<R>`, OR dedicated `imma_mixed{2..5}_u4u8_r2_kernel` dispatched on
        `rows == 2`). `rows in {3, 4}` (`R == 4`) path MUST remain intact and dispatched.
  R3  [Zero-Coupling Weak C ABI Export in `features/grouped-moe/src/seams.cpp`]:
      - Exports `extern "C" __attribute__((visibility("default"))) bool
        herd_imma_gdn_mixed2_conv_gates_r2(...) noexcept` inside `#if defined(__MUSA_BUILD__)`
        with exact normalized 23-parameter C ABI, `HERD_MUSA_GDN_FUSE_CONV_EPILOGUE` opt-out
        (`=0` returns `false`), `n_in == 2048` / `!is_u3` / `!tp2_lookup_dense` / U8 `ba` guards.
      - Preserves `herd_imma_gdn_mixed2_conv_gates_r1` intact.
  R4  [Multi-Row State-Only Launcher & Weak/dlsym Wiring in `leapquant-v3`]:
      - `gdn_leap_gpu.hpp` + `gdn_leap.hip` expose `leap_q4_gdn_raw_fp16_state_only_rN` (or
        `leap_q4_gdn_raw_fp16_state_only` taking `int rows`) inside `#if defined(__MUSA_BUILD__)`,
        passing `rows` (NEVER hardcoded `1`!) to `leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true>`,
        launching ZERO `leap_q4_conv_l2_gates*` kernels, and preserving `state_only_r1`.
      - `seams_qwen4.cpp` has ZERO cross-module `#include`, declares `__attribute__((weak))
        extern "C" bool herd_imma_gdn_mixed2_conv_gates_r2(...) noexcept` matching the exporter's
        23-param C ABI + `dlsym(RTLD_DEFAULT, ...)` fallback, gates strictly on
        `raw_fp16 && !e->rows_of_` and `n == 2` (NOT `n >= 3`!) + `epilogue_enabled` +
        `conv_epilogue_allowed`, invokes multi-row `state_only` with `rows = 2` (or `n`),
        and falls back cleanly to `lin_mixed + leap_q4_gdn_raw_fp16_decode_fused` when `false`/null.
  R5  [Algorithm G 2^N CCT Oracle + 7 Behavioral Counterexamples + 18-Mutation Meta-QA Self-Check]:
      - Strict IEEE-754 float32 0-ULP bit-parity oracle across 20 CCT rows covering 2-Pass K-Half
        quant/dot (`lo_only`/`hi_only`/`tied`/`all_zero`/`-0.0f`), 2-step causal conv4 + `snap_past`
        `__popc` canary traps (`snaps = 0,1,2,3,0xA,0xF`, `null` ptr), softplus `20.0f` ±1 ULP,
        `z` passthrough, and 2-row inline L2 norm GDN.
      - 7 constructive behavioral counterexamples proving DevOps shortcuts break parity/bounds.
      - Closed-loop Meta-QA: 2 distinct golden C++ styles pass with 0 FP; 18 single-point mutations
        are ALL killed with exact diagnostic codes (0 FN).

Standalone runnable (stdlib only, pytest compatible):
    PYTHONDONTWRITEBYTECODE=1 python3 features/leapquant-v3/tests/musa_wave_m4b_o07_r2_gdn_epilogue_test.py
"""
from __future__ import annotations

import ast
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
IMMA_REPACK_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
IMMA_REPACK_HPP = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hpp"
GROUPED_SEAMS_CPP = ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
GDN_LEAP_GPU_HPP = ROOT / "features" / "leapquant-v3" / "include" / "leapquant" / "gdn_leap_gpu.hpp"
GDN_LEAP_HIP = ROOT / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"
LEAP_SEAMS_QWEN4_CPP = ROOT / "features" / "leapquant-v3" / "src" / "seams_qwen4.cpp"

ABI_SYMBOL_R1 = "herd_imma_gdn_mixed2_conv_gates_r1"
ABI_SYMBOL_R2 = "herd_imma_gdn_mixed2_conv_gates_r2"
K_HEAD_DIM = 128
K_SMEM_HARD_BUDGET_BYTES = 2560  # Strictly well below 3,072 B S80 4-Cluster cliff
K_SMEM_CLIFF_BYTES = 3072

# Exact normalized 23-parameter C ABI contract (types only, canonicalized).
EXPECTED_ABI_PARAM_TYPES: tuple[str, ...] = (
    "const void*",     # 1  wqkv_gate_p
    "float",           # 2  wqkv_scale
    "int",             # 3  wqkv_n_in
    "int",             # 4  wqkv_n_out
    "const void*",     # 5  ba_p
    "float",           # 6  ba_scale
    "int",             # 7  ba_n_in
    "int",             # 8  ba_n_out
    "const float*",    # 9  x
    "float*",          # 10 qkv_gate_out
    "const float*",    # 11 conv_w
    "float*",          # 12 past
    "float*",          # 13 qkv_out
    "const float*",    # 14 dt
    "const float*",    # 15 a
    "float*",          # 16 alpha_out
    "float*",          # 17 beta_out
    "int",             # 18 k_heads
    "int",             # 19 v_heads
    "float*",          # 20 snap_past
    "size_t",          # 21 snap_stride
    "unsigned",        # 22 snaps
    "void*",           # 23 stream
)


# =============================================================================
# Strict IEEE-754 Float32 Primitives (Zero External Dependencies)
# =============================================================================

_PACK_F = struct.Struct("<f").pack
_UNPACK_F = struct.Struct("<f").unpack
_PACK_I = struct.Struct("<I").pack
_UNPACK_I = struct.Struct("<I").unpack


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
        return -0.0 if neg else 0.0
    shift = (23 - exp) if exp >= -126 else 149
    if shift >= 0:
        snum, sden = num << shift, den
    else:
        snum, sden = num, den << (-shift)
    q, r = divmod(snum, sden)
    twice_r = r << 1
    if twice_r > sden or (twice_r == sden and (q & 1)):
        q += 1
    if exp >= -126:
        if q == (1 << 24):
            q >>= 1
            exp += 1
            if exp > 127:
                return -math.inf if neg else math.inf
        bits = ((1 if neg else 0) << 31) | ((exp + 127) << 23) | (q & 0x7FFFFF)
    else:
        if q == (1 << 23):
            bits = ((1 if neg else 0) << 31) | (1 << 23)
        else:
            bits = ((1 if neg else 0) << 31) | (q & 0x7FFFFF)
    return bits_to_f32(bits)


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def f32_div(a: float, b: float) -> float:
    return f32(f32(a) / f32(b))


def f32_fma(a: float, b: float, c: float) -> float:
    fa, fb, fc = f32(a), f32(b), f32(c)
    if math.isnan(fa) or math.isnan(fb) or math.isnan(fc):
        return float("nan")
    if math.isinf(fa) or math.isinf(fb) or math.isinf(fc):
        return f32(fa * fb + fc)
    exact = Fraction(fa) * Fraction(fb) + Fraction(fc)
    neg_zero = (exact == 0) and (
        math.copysign(1.0, fa) * math.copysign(1.0, fb) < 0.0 and math.copysign(1.0, fc) < 0.0
    )
    return _round_fraction_to_f32(exact, neg_zero_sign=neg_zero)


def f32_exp(x: float) -> float:
    fx = f32(x)
    if fx > 88.72283935546875:
        return math.inf
    if fx < -104.0:
        return 0.0
    return f32(math.exp(fx))


def f32_log(x: float) -> float:
    return f32(math.log(f32(x)))


def f32_rsqrt(x: float) -> float:
    return f32(1.0 / math.sqrt(f32(x)))


def f32_sigmoid(x: float) -> float:
    return f32_div(1.0, f32_add(1.0, f32_exp(f32(-f32(x)))))


def f32_silu(x: float) -> float:
    return f32_mul(f32(x), f32_sigmoid(x))


def float2int_rn(x: float) -> int:
    fx = f32(x)
    if fx >= 2147483647.0:
        return 2147483647
    if fx <= -2147483648.0:
        return -2147483648
    # Python round() uses IEEE round-half-to-even, identical to __float2int_rn.
    return int(round(fx))


def clamp_i32(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else (hi if v > hi else v)


def u32_wrap(v: int) -> int:
    return v & 0xFFFFFFFF


def i32_wrap(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 0x100000000 if (v & 0x80000000) else v


def dp4a_u8(a: int, b: int, acc: int) -> int:
    s = acc
    for sh in (0, 8, 16, 24):
        s += ((a >> sh) & 0xFF) * ((b >> sh) & 0xFF)
    return u32_wrap(s)


def popcount32(v: int) -> int:
    return (v & 0xFFFFFFFF).bit_count()


def leap_snap_of_offset(snaps: int, row: int, snap_stride: int) -> int | None:
    """Exact mirror of gdn_leap.hip:141 `leap_snap_of(snap, stride, snaps, row)`."""
    if row < 32 and ((snaps >> row) & 1):
        slot = popcount32(snaps & ((1 << row) - 1))
        return slot * snap_stride
    return None


# =============================================================================
# Part 1: IEEE-754 0-ULP Oracle for 2-Pass K-Half Quant/Dot & 2-Step GDN R2
# =============================================================================

K_IN = 2048
K_HALF = 1024


def _pack4_u8(vals: list[float], inv: float) -> tuple[int, int]:
    b0 = clamp_i32(float2int_rn(f32_mul(vals[0], inv)), -127, 127) + 128
    b1 = clamp_i32(float2int_rn(f32_mul(vals[1], inv)), -127, 127) + 128
    b2 = clamp_i32(float2int_rn(f32_mul(vals[2], inv)), -127, 127) + 128
    b3 = clamp_i32(float2int_rn(f32_mul(vals[3], inv)), -127, 127) + 128
    word = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    return word, (b0 + b1 + b2 + b3)


def quant_full_2048(x_row: list[float]) -> tuple[list[int], float, int]:
    """Reference single-pass full 2048-dim quantization (`inline_quant_fp32_2048_to_sx`)."""
    assert len(x_row) == K_IN
    row_amax = 0.0
    for v in x_row:
        av = abs(f32(v))
        if av > row_amax:
            row_amax = av
    row_amax = f32(row_amax)
    out_scale = f32_mul(row_amax, f32_div(1.0, 127.0)) if row_amax > 0.0 else 0.0
    inv = f32_div(127.0, row_amax) if row_amax > 0.0 else 0.0
    sx = [0] * 512
    x_sum = 0
    if row_amax > 0.0:
        for i in range(512):
            w, s = _pack4_u8(x_row[4 * i : 4 * i + 4], inv)
            sx[i] = w
            x_sum += s
    else:
        sx = [0x80808080] * 512
        x_sum = K_IN * 128
    return sx, out_scale, u32_wrap(x_sum)


def quant_2pass_khalf_r2(
    x_rows: list[list[float]],
    *,
    bug_per_half_amax: bool = False,
    bug_drop_pass1_xsum: bool = False,
) -> tuple[list[list[int]], list[list[int]], list[float], list[int]]:
    """2-Pass K-Half quantization sharing a single 512-word (2,048 B) `sx[512]` buffer across 2 rows.
    Pass 0 holds row0[0..1024) in sx[0..256) and row1[0..1024) in sx[256..512).
    Pass 1 holds row0[1024..2048) in sx[0..256) and row1[1024..2048) in sx[256..512).
    Global `row_amax` MUST be computed over the FULL 2048 elements before Pass 0!
    """
    assert len(x_rows) == 2 and all(len(r) == K_IN for r in x_rows)
    sx_pass0: list[list[int]] = [[0] * 256, [0] * 256]
    sx_pass1: list[list[int]] = [[0] * 256, [0] * 256]
    scales: list[float] = [0.0, 0.0]
    sums: list[int] = [0, 0]

    for r in range(2):
        xr = x_rows[r]
        amax_lo = f32(max(abs(f32(v)) for v in xr[:K_HALF]))
        amax_hi = f32(max(abs(f32(v)) for v in xr[K_HALF:]))
        full_amax = f32(max(amax_lo, amax_hi))
        am0 = amax_lo if bug_per_half_amax else full_amax
        am1 = amax_hi if bug_per_half_amax else full_amax
        scales[r] = f32_mul(am0, f32_div(1.0, 127.0)) if am0 > 0.0 else 0.0

        inv0 = f32_div(127.0, am0) if am0 > 0.0 else 0.0
        inv1 = f32_div(127.0, am1) if am1 > 0.0 else 0.0

        s_lo = 0
        if am0 > 0.0:
            for i in range(256):
                w, s = _pack4_u8(xr[4 * i : 4 * i + 4], inv0)
                sx_pass0[r][i] = w
                s_lo += s
        else:
            sx_pass0[r] = [0x80808080] * 256
            s_lo = K_HALF * 128

        s_hi = 0
        if am1 > 0.0:
            for i in range(256):
                w, s = _pack4_u8(xr[K_HALF + 4 * i : K_HALF + 4 * i + 4], inv1)
                sx_pass1[r][i] = w
                s_hi += s
        else:
            sx_pass1[r] = [0x80808080] * 256
            s_hi = K_HALF * 128

        sums[r] = u32_wrap(s_lo if bug_drop_pass1_xsum else (s_lo + s_hi))
    return sx_pass0, sx_pass1, scales, sums


def dot_row_ref_full(
    is_u4: bool,
    w_q: list[int],
    w_scale: float,
    w_sum: int,
    out_scale: float,
    sx_full: list[int],
    x_scale: float,
    x_sum: int,
) -> float:
    """Reference integer `__dp4a` accumulation over full 512 uint32 words (`sx[512]`)."""
    assert len(w_q) == K_IN
    acc = 0
    if is_u4:
        # 16 k128 tiles * 32 uint32 words = 512 words; weights are 4-bit unsigned in [0..15]
        for wi in range(512):
            base = wi * 4
            w_word = (
                (w_q[base] & 0xF)
                | ((w_q[base + 1] & 0xF) << 8)
                | ((w_q[base + 2] & 0xF) << 16)
                | ((w_q[base + 3] & 0xF) << 24)
            )
            acc = dp4a_u8(w_word, sx_full[wi], acc)
        sd = i32_wrap(acc - (w_sum << 7) - (x_sum << 3) + (K_IN << 10))
    else:
        for wi in range(512):
            base = wi * 4
            w_word = (
                (w_q[base] & 0xFF)
                | ((w_q[base + 1] & 0xFF) << 8)
                | ((w_q[base + 2] & 0xFF) << 16)
                | ((w_q[base + 3] & 0xFF) << 24)
            )
            acc = dp4a_u8(w_word, sx_full[wi], acc)
        sd = i32_wrap(acc - ((w_sum + x_sum) << 7) + K_IN * 16384)
    return f32_mul(f32(float(sd)), f32_mul(f32_mul(f32(w_scale), f32(out_scale)), f32(x_scale)))


def dot_r2_2pass_khalf(
    is_u4: bool,
    w_q: list[int],
    w_scale: float,
    w_sum: int,
    out_scale: float,
    sx_pass0: list[list[int]],
    sx_pass1: list[list[int]],
    scales: list[float],
    sums: list[int],
    *,
    bug_wrong_bias_half_k: bool = False,
) -> tuple[float, float]:
    """2-Pass K-Half integer `__dp4a` accumulation over 2 rows, reading each weight once."""
    acc = [0, 0]
    for half_idx, sx_half in ((0, sx_pass0), (1, sx_pass1)):
        w_off_words = half_idx * 256
        for wi in range(256):
            base = (w_off_words + wi) * 4
            if is_u4:
                w_word = (
                    (w_q[base] & 0xF)
                    | ((w_q[base + 1] & 0xF) << 8)
                    | ((w_q[base + 2] & 0xF) << 16)
                    | ((w_q[base + 3] & 0xF) << 24)
                )
            else:
                w_word = (
                    (w_q[base] & 0xFF)
                    | ((w_q[base + 1] & 0xFF) << 8)
                    | ((w_q[base + 2] & 0xFF) << 16)
                    | ((w_q[base + 3] & 0xFF) << 24)
                )
            acc[0] = dp4a_u8(w_word, sx_half[0][wi], acc[0])
            acc[1] = dp4a_u8(w_word, sx_half[1][wi], acc[1])

    k_const = K_HALF if bug_wrong_bias_half_k else K_IN
    out = [0.0, 0.0]
    for r in range(2):
        if is_u4:
            sd = i32_wrap(acc[r] - (w_sum << 7) - (sums[r] << 3) + (k_const << 10))
        else:
            sd = i32_wrap(acc[r] - ((w_sum + sums[r]) << 7) + k_const * 16384)
        out[r] = f32_mul(f32(float(sd)), f32_mul(f32_mul(f32(w_scale), f32(out_scale)), f32(scales[r])))
    return out[0], out[1]


@dataclass
class GdnR2Outputs:
    qkv_out: list[float]          # [2 * conv_dim]
    qkv_gate_out: list[float]     # [2 * wqkv_n_out], only [t*wqkv_n_out + conv_dim .. + wqkv_n_out) valid
    past: list[float]             # [conv_dim * 3]
    snap_past: list[int] | None   # bit-pattern buffer [3 * snap_stride] including canary slots!
    alpha_out: list[float]        # [2 * v_heads]
    beta_out: list[float]         # [2 * v_heads]
    l2_q: list[list[float]]       # [2][k_heads * 128]
    l2_k: list[list[float]]       # [2][k_heads * 128]
    l2_v: list[list[float]]       # [2][v_heads * 128]


CANARY_BITS = 0xDEADBEEF


def _inline_l2_qk_4warp(qkv_row: list[float], k_heads: int, v_heads: int, eps: float) -> tuple[list[float], list[float], list[float]]:
    """Exact 4-warp balanced shfl tree mirroring `leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true>`."""
    q_scale = f32_div(1.0, f32(math.sqrt(float(K_HEAD_DIM))))
    l2_q: list[float] = []
    l2_k: list[float] = []
    for hk in range(k_heads):
        q_slice = qkv_row[hk * K_HEAD_DIM : (hk + 1) * K_HEAD_DIM]
        k_slice = qkv_row[(k_heads + hk) * K_HEAD_DIM : (k_heads + hk + 1) * K_HEAD_DIM]
        wq = [0.0] * 4
        wk = [0.0] * 4
        for w in range(4):
            sq = 0.0
            sk = 0.0
            for lane in range(32):
                qv = f32(q_slice[w * 32 + lane])
                kv = f32(k_slice[w * 32 + lane])
                sq = f32_add(sq, f32_mul(qv, qv))
                sk = f32_add(sk, f32_mul(kv, kv))
            wq[w] = sq
            wk[w] = sk
        ss_q = f32_add(f32_add(wq[0], wq[1]), f32_add(wq[2], wq[3]))
        ss_k = f32_add(f32_add(wk[0], wk[1]), f32_add(wk[2], wk[3]))
        inv_q = f32_rsqrt(f32_add(ss_q, f32(eps)))
        inv_k = f32_rsqrt(f32_add(ss_k, f32(eps)))
        for i in range(K_HEAD_DIM):
            l2_q.append(f32_mul(f32_mul(f32(q_slice[i]), inv_q), q_scale))
            l2_k.append(f32_mul(f32(k_slice[i]), inv_k))
    v_start = 2 * k_heads * K_HEAD_DIM
    l2_v = [f32(v) for v in qkv_row[v_start : v_start + v_heads * K_HEAD_DIM]]
    return l2_q, l2_k, l2_v


def run_split_reference_r2(
    wqkv_vals: list[list[float]],   # [2][wqkv_n_out]
    ba_vals: list[list[float]],     # [2][2 * v_heads]
    conv_w: list[float],            # [conv_dim * 4]
    past_init: list[float],         # [conv_dim * 3]
    dt: list[float],                # [v_heads]
    a: list[float],                 # [v_heads]
    k_heads: int,
    v_heads: int,
    snaps: int,
    snap_past_present: bool,
    snap_stride: int,
    eps: float,
) -> GdnR2Outputs:
    """Upstream 2-step sequential execution: row 0 -> row 1 with exact `leap_snap_of`."""
    conv_dim = (2 * k_heads + v_heads) * K_HEAD_DIM
    d_inner = v_heads * K_HEAD_DIM
    wqkv_n_out = conv_dim + d_inner

    past = [f32(v) for v in past_init]
    snap_buf = [CANARY_BITS] * (3 * snap_stride) if snap_past_present else None
    qkv_out = [0.0] * (2 * conv_dim)
    qkv_gate_out = [0.0] * (2 * wqkv_n_out)
    alpha_out = [0.0] * (2 * v_heads)
    beta_out = [0.0] * (2 * v_heads)

    for t in range(2):
        # Gates (ba)
        for i in range(v_heads):
            beta_out[t * v_heads + i] = f32_sigmoid(ba_vals[t][i])
            g = f32_add(f32(ba_vals[t][v_heads + i]), f32(dt[i]))
            sp = g if g > 20.0 else f32_log(f32_add(1.0, f32_exp(g)))
            alpha_out[t * v_heads + i] = f32_exp(f32_mul(sp, f32(a[i])))

        # Conv4 + past + snap_past + SiLU
        snap_off = leap_snap_of_offset(snaps, t, snap_stride) if snap_past_present else None
        for mr in range(conv_dim):
            w0, w1, w2, w3 = conv_w[mr * 4 : mr * 4 + 4]
            s0, s1, s2 = past[mr * 3 : mr * 3 + 3]
            v = f32(wqkv_vals[t][mr])
            acc = f32_fma(v, w3, f32_fma(s2, w2, f32_fma(s1, w1, f32_mul(s0, w0))))
            if snap_buf is not None and snap_off is not None:
                base = snap_off + mr * 3
                snap_buf[base + 0] = f32_bits(s1)
                snap_buf[base + 1] = f32_bits(s2)
                snap_buf[base + 2] = f32_bits(v)
            past[mr * 3 + 0] = s1
            past[mr * 3 + 1] = s2
            past[mr * 3 + 2] = v
            qkv_out[t * conv_dim + mr] = f32_silu(acc)

        # z passthrough
        for mr in range(conv_dim, wqkv_n_out):
            qkv_gate_out[t * wqkv_n_out + mr] = f32(wqkv_vals[t][mr])

    l2_q, l2_k, l2_v = [], [], []
    for t in range(2):
        qq, kk, vv = _inline_l2_qk_4warp(qkv_out[t * conv_dim : (t + 1) * conv_dim], k_heads, v_heads, eps)
        l2_q.append(qq)
        l2_k.append(kk)
        l2_v.append(vv)

    return GdnR2Outputs(qkv_out, qkv_gate_out, past, snap_buf, alpha_out, beta_out, l2_q, l2_k, l2_v)


def run_fused_r2_oracle(
    wqkv_vals: list[list[float]],
    ba_vals: list[list[float]],
    conv_w: list[float],
    past_init: list[float],
    dt: list[float],
    a: list[float],
    k_heads: int,
    v_heads: int,
    snaps: int,
    snap_past_present: bool,
    snap_stride: int,
    eps: float,
    *,
    bug_hardcode_snap1_stride: bool = False,
    bug_wrong_causal_conv1: bool = False,
    bug_overwrite_gate_row0: bool = False,
    bug_wrong_z_stride: bool = False,
    bug_state_only_hardcode_rows1: bool = False,
) -> GdnR2Outputs:
    """Exact model of `imma_mixed2_gdn_conv_gates_r2_kernel` + `state_only_rN(..., rows=2)`."""
    conv_dim = (2 * k_heads + v_heads) * K_HEAD_DIM
    d_inner = v_heads * K_HEAD_DIM
    wqkv_n_out = conv_dim + d_inner

    past = [f32(v) for v in past_init]
    snap_buf = [CANARY_BITS] * (3 * snap_stride) if snap_past_present else None
    qkv_out = [0.0] * (2 * conv_dim)
    qkv_gate_out = [0.0] * (2 * wqkv_n_out)
    alpha_out = [0.0] * (2 * v_heads)
    beta_out = [0.0] * (2 * v_heads)

    # blk == 0: U8 beta_alpha for both rows
    for i in range(v_heads):
        v0_b = f32(ba_vals[0][i])
        v1_b = f32(ba_vals[1][i])
        beta_out[i] = f32_sigmoid(v0_b)
        beta_out[(0 if bug_overwrite_gate_row0 else v_heads) + i] = f32_sigmoid(v1_b)

        v0_a = f32(ba_vals[0][v_heads + i])
        v1_a = f32(ba_vals[1][v_heads + i])
        g0 = f32_add(v0_a, f32(dt[i]))
        g1 = f32_add(v1_a, f32(dt[i]))
        sp0 = g0 if g0 > 20.0 else f32_log(f32_add(1.0, f32_exp(g0)))
        sp1 = g1 if g1 > 20.0 else f32_log(f32_add(1.0, f32_exp(g1)))
        alpha_out[i] = f32_exp(f32_mul(sp0, f32(a[i])))
        alpha_out[(0 if bug_overwrite_gate_row0 else v_heads) + i] = f32_exp(f32_mul(sp1, f32(a[i])))

    # blk >= 1: U4 wqkv_gate epilogue (register-only 2-step causal conv4 + z passthrough)
    sn_p = snaps if snap_past_present else 0
    for mr in range(wqkv_n_out):
        v0 = f32(wqkv_vals[0][mr])
        v1 = f32(wqkv_vals[1][mr])
        if mr < conv_dim:
            w0, w1, w2, w3 = conv_w[mr * 4 : mr * 4 + 4]
            s0, s1, s2 = past[mr * 3 : mr * 3 + 3]
            sum0 = f32_fma(v0, w3, f32_fma(s2, w2, f32_fma(s1, w1, f32_mul(s0, w0))))
            if bug_wrong_causal_conv1:
                # Classic bug: reuses s0,s1,s2 instead of shifted s1,s2,v0
                sum1 = f32_fma(v1, w3, f32_fma(s2, w2, f32_fma(s1, w1, f32_mul(s0, w0))))
            else:
                sum1 = f32_fma(v1, w3, f32_fma(v0, w2, f32_fma(s2, w1, f32_mul(s1, w0))))

            if snap_buf is not None:
                if sn_p & 1:
                    base0 = mr * 3
                    snap_buf[base0 + 0] = f32_bits(s1)
                    snap_buf[base0 + 1] = f32_bits(s2)
                    snap_buf[base0 + 2] = f32_bits(v0)
                if sn_p & 2:
                    if bug_hardcode_snap1_stride:
                        off1 = snap_stride  # BUG when snaps == 2 (bit0 == 0): writes slot 1 OOB!
                    else:
                        off1 = snap_stride if (sn_p & 1) else 0  # exact __popc(sn_p & 1) * snap_stride
                    base1 = off1 + mr * 3
                    snap_buf[base1 + 0] = f32_bits(s2)
                    snap_buf[base1 + 1] = f32_bits(v0)
                    snap_buf[base1 + 2] = f32_bits(v1)

            past[mr * 3 + 0] = s2
            past[mr * 3 + 1] = v0
            past[mr * 3 + 2] = v1
            qkv_out[mr] = f32_silu(sum0)
            qkv_out[conv_dim + mr] = f32_silu(sum1)
        else:
            qkv_gate_out[mr] = v0
            stride_z = conv_dim if bug_wrong_z_stride else wqkv_n_out
            if stride_z + mr < len(qkv_gate_out):
                qkv_gate_out[stride_z + mr] = v1

    l2_q, l2_k, l2_v = [], [], []
    eff_rows = 1 if bug_state_only_hardcode_rows1 else 2
    for t in range(eff_rows):
        qq, kk, vv = _inline_l2_qk_4warp(qkv_out[t * conv_dim : (t + 1) * conv_dim], k_heads, v_heads, eps)
        l2_q.append(qq)
        l2_k.append(kk)
        l2_v.append(vv)
    if eff_rows < 2:
        l2_q.append([0.0] * (k_heads * K_HEAD_DIM))
        l2_k.append([0.0] * (k_heads * K_HEAD_DIM))
        l2_v.append([0.0] * (v_heads * K_HEAD_DIM))

    return GdnR2Outputs(qkv_out, qkv_gate_out, past, snap_buf, alpha_out, beta_out, l2_q, l2_k, l2_v)


def _compare_gdn_outputs_0ulp(ref: GdnR2Outputs, got: GdnR2Outputs) -> list[str]:
    diffs: list[str] = []
    for name, a_arr, b_arr in (
        ("qkv_out", ref.qkv_out, got.qkv_out),
        ("qkv_gate_out", ref.qkv_gate_out, got.qkv_gate_out),
        ("past", ref.past, got.past),
        ("alpha_out", ref.alpha_out, got.alpha_out),
        ("beta_out", ref.beta_out, got.beta_out),
    ):
        if len(a_arr) != len(b_arr):
            diffs.append(f"{name} len {len(a_arr)} != {len(b_arr)}")
            continue
        for idx, (va, vb) in enumerate(zip(a_arr, b_arr)):
            if f32_bits(va) != f32_bits(vb):
                diffs.append(f"{name}[{idx}] ref={va!r}(0x{f32_bits(va):08x}) != got={vb!r}(0x{f32_bits(vb):08x})")
                break
    if (ref.snap_past is None) != (got.snap_past is None):
        diffs.append("snap_past presence mismatch")
    elif ref.snap_past is not None and got.snap_past is not None:
        for idx, (ba, bb) in enumerate(zip(ref.snap_past, got.snap_past)):
            if ba != bb:
                diffs.append(f"snap_past[{idx}] ref=0x{ba:08x} != got=0x{bb:08x}")
                break
    for name, a2, b2 in (("l2_q", ref.l2_q, got.l2_q), ("l2_k", ref.l2_k, got.l2_k), ("l2_v", ref.l2_v, got.l2_v)):
        for r in range(2):
            for idx, (va, vb) in enumerate(zip(a2[r], b2[r])):
                if f32_bits(va) != f32_bits(vb):
                    diffs.append(f"{name}[{r}][{idx}] ref=0x{f32_bits(va):08x} != got=0x{f32_bits(vb):08x}")
                    break
    return diffs


# =============================================================================
# Algorithm G Constrained Combinatorial Test (CCT) Tables
# =============================================================================

@dataclass(frozen=True)
class TwoPassCctRow:
    name: str
    is_u4: bool
    profile: str  # "normal", "lo_only", "hi_only", "tied_equal", "all_zero_r0", "all_zero_r1", "both_zero", "neg_zero", "subnormal"
    seed: int


TWO_PASS_CCT_TABLE: tuple[TwoPassCctRow, ...] = (
    # High-risk asymmetric half peaks (immediately kills per-half amax shortcuts!)
    TwoPassCctRow("u4_hi_only_peak", True, "hi_only", 11),
    TwoPassCctRow("u8_hi_only_peak", False, "hi_only", 12),
    TwoPassCctRow("u4_lo_only_peak", True, "lo_only", 13),
    TwoPassCctRow("u8_lo_only_peak", False, "lo_only", 14),
    # Degenerate zero rows & negative zero sign
    TwoPassCctRow("u4_all_zero_r0_active_r1", True, "all_zero_r0", 15),
    TwoPassCctRow("u8_all_zero_r1_active_r0", False, "all_zero_r1", 16),
    TwoPassCctRow("u4_both_zero", True, "both_zero", 17),
    TwoPassCctRow("u8_neg_zero_and_tiny", False, "neg_zero", 18),
    # Boundary ties & normal random
    TwoPassCctRow("u4_tied_equal_halves", True, "tied_equal", 19),
    TwoPassCctRow("u8_normal_random", False, "normal", 20),
)


@dataclass(frozen=True)
class GdnR2CctRow:
    name: str
    k_heads: int
    v_heads: int
    snaps: int
    snap_past_present: bool
    profile: str  # "normal", "softplus_20_edge", "extreme_g", "zero_qk", "neg_zero"
    seed: int


GDN_R2_CCT_TABLE: tuple[GdnR2CctRow, ...] = (
    # Core snap_past __popc truth table (error-prone bit1-only snaps=2 FIRST!)
    GdnR2CctRow("snaps_bit1_only_popc0_canary", 2, 4, 0b0010, True, "normal", 201),
    GdnR2CctRow("snaps_bit1_bit3_popc0_canary", 2, 4, 0b1010, True, "normal", 202),
    GdnR2CctRow("snaps_both_bits_0_and_1", 2, 4, 0b0011, True, "normal", 203),
    GdnR2CctRow("snaps_bit0_only", 2, 4, 0b0001, True, "normal", 204),
    GdnR2CctRow("snaps_zero_canary_untouched", 2, 4, 0b0000, True, "normal", 205),
    GdnR2CctRow("snaps_all_bits_null_ptr_safe", 2, 4, 0xF, False, "normal", 206),
    # Softplus g == 20.0f ±1 ULP & extreme gates
    GdnR2CctRow("softplus_20_edge_snaps3", 2, 4, 0b0011, True, "softplus_20_edge", 207),
    GdnR2CctRow("extreme_g_pos90_neg90", 2, 4, 0b0010, True, "extreme_g", 208),
    # Degenerate zero Q/K & -0.0f preservation + Qwen4 head ratio (k=4, v=8)
    GdnR2CctRow("zero_qk_nonzero_vz", 2, 4, 0b0001, True, "zero_qk", 209),
    GdnR2CctRow("neg_zero_preserve", 4, 8, 0b0011, True, "neg_zero", 210),
)


def _make_x_rows(profile: str, seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    rows: list[list[float]] = []
    for r in range(2):
        if profile == "both_zero":
            rows.append([0.0] * K_IN)
        elif profile == "all_zero_r0" and r == 0:
            rows.append([0.0] * K_IN)
        elif profile == "all_zero_r1" and r == 1:
            rows.append([0.0] * K_IN)
        elif profile == "hi_only":
            lo = [f32(rng.uniform(-0.02, 0.02)) for _ in range(K_HALF)]
            hi = [f32(rng.uniform(-4.5, 4.5)) for _ in range(K_HALF)]
            rows.append(lo + hi)
        elif profile == "lo_only":
            lo = [f32(rng.uniform(-4.5, 4.5)) for _ in range(K_HALF)]
            hi = [f32(rng.uniform(-0.02, 0.02)) for _ in range(K_HALF)]
            rows.append(lo + hi)
        elif profile == "tied_equal":
            base = [f32(rng.uniform(-1.5, 1.5)) for _ in range(K_HALF)]
            base[17] = f32(3.25)
            hi = [f32(-v) for v in base]
            rows.append(base + hi)
        elif profile == "neg_zero":
            vals = [-0.0 if (i % 3 == 0) else f32(rng.uniform(-1e-4, 1e-4)) for i in range(K_IN)]
            rows.append(vals)
        else:
            rows.append([f32(rng.uniform(-2.0, 2.0)) for _ in range(K_IN)])
    return rows


def _make_gdn_r2_inputs(row: GdnR2CctRow):
    rng = random.Random(row.seed)
    conv_dim = (2 * row.k_heads + row.v_heads) * K_HEAD_DIM
    d_inner = row.v_heads * K_HEAD_DIM
    wqkv_n_out = conv_dim + d_inner

    wqkv_vals = [[f32(rng.uniform(-1.5, 1.5)) for _ in range(wqkv_n_out)] for _ in range(2)]
    ba_vals = [[f32(rng.uniform(-3.0, 3.0)) for _ in range(2 * row.v_heads)] for _ in range(2)]
    conv_w = [f32(rng.uniform(-0.8, 0.8)) for _ in range(conv_dim * 4)]
    past_init = [f32(rng.uniform(-1.2, 1.2)) for _ in range(conv_dim * 3)]
    dt = [f32(rng.uniform(-1.0, 1.0)) for _ in range(row.v_heads)]
    a = [f32(rng.uniform(-0.5, -0.01)) for _ in range(row.v_heads)]

    if row.profile == "softplus_20_edge":
        b20 = f32_bits(20.0)
        edge_targets = [bits_to_f32(b20 - 1), 20.0, bits_to_f32(b20 + 1), f32(19.999)]
        for i in range(row.v_heads):
            dt[i] = 0.0
            ba_vals[0][row.v_heads + i] = edge_targets[i % len(edge_targets)]
            ba_vals[1][row.v_heads + i] = edge_targets[(i + 1) % len(edge_targets)]
    elif row.profile == "extreme_g":
        for i in range(row.v_heads):
            dt[i] = 0.0
            ba_vals[0][row.v_heads + i] = f32(90.0 if (i % 2 == 0) else -90.0)
            ba_vals[1][row.v_heads + i] = f32(-90.0 if (i % 2 == 0) else 90.0)
    elif row.profile == "zero_qk":
        qk_dim = 2 * row.k_heads * K_HEAD_DIM
        for t in range(2):
            for i in range(qk_dim):
                wqkv_vals[t][i] = 0.0
        for i in range(qk_dim * 3):
            past_init[i] = 0.0
    elif row.profile == "neg_zero":
        for i in range(0, conv_dim, 5):
            wqkv_vals[0][i] = -0.0
            wqkv_vals[1][i] = -0.0
            past_init[i * 3] = -0.0

    # Deliberately choose a non-tight snap_stride > 3 * conv_dim (like real e->rec_n_)
    snap_stride = conv_dim * 3 + 137
    eps = f32(1e-6)
    return wqkv_vals, ba_vals, conv_w, past_init, dt, a, snap_stride, eps


def run_cct_numerical_oracle() -> list[str]:
    errs: list[str] = []
    # 1. 2-Pass K-Half Quant + Dot vs Full 2048-dim Reference (0-ULP)
    for row in TWO_PASS_CCT_TABLE:
        rng = random.Random(row.seed + 900)
        x_rows = _make_x_rows(row.profile, row.seed)
        w_q = [rng.randint(0, 15 if row.is_u4 else 255) for _ in range(K_IN)]
        w_sum = sum(w_q)
        w_scale = f32(rng.uniform(0.002, 0.08))
        out_scale = f32(rng.uniform(0.5, 1.5))

        ref_y = []
        for r in range(2):
            sx_full, x_sc, x_su = quant_full_2048(x_rows[r])
            ref_y.append(dot_row_ref_full(row.is_u4, w_q, w_scale, w_sum, out_scale, sx_full, x_sc, x_su))

        sx0, sx1, sc2, su2 = quant_2pass_khalf_r2(x_rows)
        got_y = dot_r2_2pass_khalf(row.is_u4, w_q, w_scale, w_sum, out_scale, sx0, sx1, sc2, su2)

        for r in range(2):
            if f32_bits(ref_y[r]) != f32_bits(got_y[r]):
                errs.append(
                    f"CCT-2PASS[{row.name}] row={r}: ref={ref_y[r]!r}(0x{f32_bits(ref_y[r]):08x}) "
                    f"!= got={got_y[r]!r}(0x{f32_bits(got_y[r]):08x})"
                )

    # 2. Full 2-Step GDN Conv4 + SiLU + Past + Snap_Past + Gates + Inline L2 (0-ULP)
    for row in GDN_R2_CCT_TABLE:
        wqkv_vals, ba_vals, conv_w, past_init, dt, a, snap_stride, eps = _make_gdn_r2_inputs(row)
        ref = run_split_reference_r2(
            wqkv_vals, ba_vals, conv_w, past_init, dt, a,
            row.k_heads, row.v_heads, row.snaps, row.snap_past_present, snap_stride, eps,
        )
        got = run_fused_r2_oracle(
            wqkv_vals, ba_vals, conv_w, past_init, dt, a,
            row.k_heads, row.v_heads, row.snaps, row.snap_past_present, snap_stride, eps,
        )
        diffs = _compare_gdn_outputs_0ulp(ref, got)
        for d in diffs:
            errs.append(f"CCT-GDN-R2[{row.name}]: {d}")

        # Explicitly verify canary integrity on unused snap slots
        if row.snap_past_present and got.snap_past is not None:
            conv_dim = (2 * row.k_heads + row.v_heads) * K_HEAD_DIM
            used_slots = popcount32(row.snaps & 0x3)
            for slot in range(used_slots, 3):
                for off in range(slot * snap_stride, slot * snap_stride + conv_dim * 3):
                    if got.snap_past[off] != CANARY_BITS:
                        errs.append(
                            f"CCT-CANARY-CLOBBER[{row.name}]: unused snap slot {slot} modified at off={off}"
                        )
                        break
    return errs


def run_behavioral_counterexamples() -> list[str]:
    """7 constructive adversarial counterexamples proving lazy shortcuts break parity/bounds."""
    errs: list[str] = []

    # CE1: snaps == 2 (bit1 only) hardcoded to `snap_past + snap_stride` clobbers slot 1 & misses slot 0!
    row_s2 = GDN_R2_CCT_TABLE[0]
    assert row_s2.snaps == 0b0010 and row_s2.snap_past_present
    args_s2 = _make_gdn_r2_inputs(row_s2)
    ref_s2 = run_split_reference_r2(args_s2[0], args_s2[1], args_s2[2], args_s2[3], args_s2[4], args_s2[5],
                                    row_s2.k_heads, row_s2.v_heads, row_s2.snaps, True, args_s2[6], args_s2[7])
    bad_s2 = run_fused_r2_oracle(args_s2[0], args_s2[1], args_s2[2], args_s2[3], args_s2[4], args_s2[5],
                                 row_s2.k_heads, row_s2.v_heads, row_s2.snaps, True, args_s2[6], args_s2[7],
                                 bug_hardcode_snap1_stride=True)
    if not _compare_gdn_outputs_0ulp(ref_s2, bad_s2):
        errs.append("CE1-FAIL: hardcoded snap_past + snap_stride for snaps==2 was not falsified!")

    # CE2: 2-Pass K-Half per-half independent amax breaks on hi_only vector!
    x_hi = _make_x_rows("hi_only", 11)
    rng = random.Random(911)
    w_q = [rng.randint(0, 15) for _ in range(K_IN)]
    w_sum = sum(w_q)
    sx_f0, xsc0, xsu0 = quant_full_2048(x_hi[0])
    ref0 = dot_row_ref_full(True, w_q, 0.02, w_sum, 1.0, sx_f0, xsc0, xsu0)
    b_sx0, b_sx1, b_sc, b_su = quant_2pass_khalf_r2(x_hi, bug_per_half_amax=True)
    bad0, _ = dot_r2_2pass_khalf(True, w_q, 0.02, w_sum, 1.0, b_sx0, b_sx1, b_sc, b_su)
    if f32_bits(ref0) == f32_bits(bad0):
        errs.append("CE2-FAIL: per-half amax shortcut was not falsified on hi_only!")

    # CE3: Dropping Pass 1 x_sum OR using K/2 bias constant breaks integer dot parity!
    b_sx0, b_sx1, b_sc, b_su = quant_2pass_khalf_r2(x_hi, bug_drop_pass1_xsum=True)
    bad_xsum, _ = dot_r2_2pass_khalf(True, w_q, 0.02, w_sum, 1.0, b_sx0, b_sx1, b_sc, b_su)
    g_sx0, g_sx1, g_sc, g_su = quant_2pass_khalf_r2(x_hi)
    bad_bias, _ = dot_r2_2pass_khalf(True, w_q, 0.02, w_sum, 1.0, g_sx0, g_sx1, g_sc, g_su, bug_wrong_bias_half_k=True)
    if f32_bits(ref0) == f32_bits(bad_xsum) or f32_bits(ref0) == f32_bits(bad_bias):
        errs.append("CE3-FAIL: dropped x_sum or half-K bias was not falsified!")

    # CE4..CE7: Causal conv1 bug, gate row0 overwrite, z stride bug, state_only rows=1 bug
    for ce_tag, kw in (
        ("CE4-CAUSAL-CONV1", {"bug_wrong_causal_conv1": True}),
        ("CE5-GATE-ROW0-CLOBBER", {"bug_overwrite_gate_row0": True}),
        ("CE6-Z-STRIDE", {"bug_wrong_z_stride": True}),
        ("CE7-STATE-ONLY-ROWS1", {"bug_state_only_hardcode_rows1": True}),
    ):
        bad = run_fused_r2_oracle(
            args_s2[0], args_s2[1], args_s2[2], args_s2[3], args_s2[4], args_s2[5],
            row_s2.k_heads, row_s2.v_heads, row_s2.snaps, True, args_s2[6], args_s2[7],
            **kw,
        )
        if not _compare_gdn_outputs_0ulp(ref_s2, bad):
            errs.append(f"{ce_tag}-FAIL: counterexample was not falsified!")

    return errs


# =============================================================================
# Part 2: Comment-Stripped, Brace-Balanced C++/CUDA/HIP Static Contract Auditor
# =============================================================================

def strip_comments(src: str) -> str:
    """Strip C/C++ line & block comments while preserving string literals and newlines."""
    out: list[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
            quote = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == quote:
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


def extract_brace_block(src: str, open_idx: int) -> str:
    assert src[open_idx] == "{"
    depth = 0
    i, n = open_idx, len(src)
    while i < n:
        ch = src[i]
        if ch == '"' or ch == "'":
            q = ch
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                elif src[i] == q:
                    i += 1
                    break
                else:
                    i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[open_idx : i + 1]
        i += 1
    raise ValueError(f"Unclosed brace at offset {open_idx}")


def extract_paren_group(src: str, open_idx: int) -> tuple[str, int]:
    assert src[open_idx] == "("
    depth = 0
    i, n = open_idx, len(src)
    while i < n:
        ch = src[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return src[open_idx + 1 : i], i
        i += 1
    raise ValueError(f"Unclosed paren at offset {open_idx}")


def find_function_def(clean_src: str, name: str) -> tuple[str, str, int] | None:
    """Locate a C/C++/CUDA function definition by exact symbol name.
    Returns (header_before_brace, body_including_braces, def_start_offset) or None.
    """
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean_src):
        try:
            _, close_p = extract_paren_group(clean_src, m.end() - 1)
        except ValueError:
            continue
        tail = clean_src[close_p + 1 :]
        # Skip optional qualifiers (`const`, `noexcept`, `override`, attributes)
        tm = re.match(r"\s*(?:(?:const|noexcept(?:\s*\([^)]*\))?|__attribute__\s*\(\([^)]*\)\))\s*)*(\{|;)", tail)
        if not tm or tm.group(1) != "{":
            continue
        brace_idx = close_p + 1 + tm.start(1)
        # Walk backwards to capture template<...> / __global__ / extern "C" header
        line_start = clean_src.rfind("\n", 0, m.start())
        hdr_start = max(0, line_start - 400)
        # Trim to the previous top-level `;` or `}` or `#` directive boundary
        prev_sep = max(
            clean_src.rfind("}", hdr_start, m.start()),
            clean_src.rfind(";", hdr_start, m.start()),
        )
        if prev_sep != -1:
            hdr_start = prev_sep + 1
        header = clean_src[hdr_start:brace_idx].strip()
        body = extract_brace_block(clean_src, brace_idx)
        return header, body, m.start()
    return None


def find_function_decl_or_def_params(clean_src: str, name: str, *, require_def: bool = False) -> tuple[str, str, int] | None:
    """Find declaration or definition of `name` and return (header_prefix, param_text, offset)."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean_src):
        # Reject call sites where token before `name` is `.` / `->` / `=` / `(` / `,` / `&&` / `||` / `return` / `?` / `:`
        prefix = clean_src[max(0, m.start() - 260) : m.start()]
        stripped_prefix = prefix.rstrip()
        if not stripped_prefix:
            continue
        if stripped_prefix[-1] in ".=(,&|?:!":
            continue
        if re.search(r"\breturn\s*$", stripped_prefix):
            continue
        if stripped_prefix.endswith("->"):
            continue
        try:
            params, close_p = extract_paren_group(clean_src, m.end() - 1)
        except ValueError:
            continue
        tail = clean_src[close_p + 1 :]
        tm = re.match(r"\s*(?:(?:const|noexcept(?:\s*\([^)]*\))?|__attribute__\s*\(\([^)]*\)\))\s*)*(\{|;)", tail)
        if not tm:
            continue
        is_def = tm.group(1) == "{"
        if require_def and not is_def:
            continue
        # Must look like a type/decl prefix (contains `bool` or `void`)
        line_chunk = prefix[max(prefix.rfind(";"), prefix.rfind("}"), prefix.rfind("\n#")) + 1 :]
        if not re.search(r"\b(?:bool|void)\b", line_chunk):
            continue
        return line_chunk.strip(), params, m.start()
    return None


def is_inside_musa_guard(clean_src: str, offset: int) -> bool:
    """Track nested `#if` / `#ifdef` / `#ifndef` / `#elif` / `#else` / `#endif` stack up to `offset`."""
    stack: list[tuple[bool, bool]] = []  # (is_musa_cond, negated)
    for line in clean_src[:offset].splitlines(keepends=True):
        s = line.strip()
        if s.startswith("#"):
            if re.match(r"#\s*ifdef\s+__MUSA_BUILD__\b", s):
                stack.append((True, False))
            elif re.match(r"#\s*ifndef\s+__MUSA_BUILD__\b", s):
                stack.append((True, True))
            elif re.match(r"#\s*(?:ifdef|ifndef)\b", s):
                stack.append((False, False))
            elif re.match(r"#\s*if\b", s):
                has_musa = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__\b", s))
                neg = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)|!\s*defined\s+__MUSA_BUILD__\b", s))
                stack.append((has_musa, neg))
            elif re.match(r"#\s*elif\b", s) and stack:
                has_musa = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__\b", s))
                neg = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)|!\s*defined\s+__MUSA_BUILD__\b", s))
                stack[-1] = (has_musa, neg)
            elif re.match(r"#\s*else\b", s) and stack:
                is_m, neg = stack[-1]
                stack[-1] = (is_m, not neg)
            elif re.match(r"#\s*endif\b", s) and stack:
                stack.pop()
    return any(is_m and not neg for is_m, neg in stack)


def normalize_c_param_type(raw_param: str) -> str:
    """Normalize a single C/C++ parameter declaration to canonical type string."""
    p = " ".join(raw_param.strip().split())
    # Strip default value
    if "=" in p:
        p = p.split("=", 1)[0].strip()
    # Strip qualifiers that do not affect C ABI
    p = re.sub(r"\b__restrict__\b|\brestrict\b", "", p)
    p = re.sub(r"\bstd::size_t\b", "size_t", p)
    p = re.sub(r"\bunsigned\s+int\b", "unsigned", p)
    p = " ".join(p.split())
    # Remove trailing parameter identifier if present (keeping `*` and `const`)
    m = re.match(r"^(.*?)(\b[A-Za-z_]\w*)$", p)
    if m:
        head, tail = m.group(1).strip(), m.group(2)
        if head and tail not in ("void", "float", "int", "unsigned", "size_t", "double", "char", "bool", "const"):
            p = head
    p = re.sub(r"\s*\*\s*", "*", p)
    p = re.sub(r"\b(const)\*", r"\1 *", p)
    p = " ".join(p.split())
    return p


def parse_abi_param_types(param_text: str) -> tuple[str, ...]:
    parts = [s.strip() for s in param_text.split(",") if s.strip()]
    return tuple(normalize_c_param_type(p) for p in parts)


def find_local_arrays(body: str) -> list[str]:
    """Detect non-`__shared__` stack local array declarations inside a device function body."""
    found: list[str] = []
    # Match statements like `float arr[4];` or `uint32_t x[8] = ...;` without `__shared__` or `constexpr`
    stmt_pat = re.compile(
        r"(?:^|[;{}])\s*(?!__shared__\b)(?!static\s+__shared__\b)(?!constexpr\b)(?!const\s+constexpr\b)"
        r"((?:const\s+)?(?:unsigned\s+|signed\s+)?"
        r"(?:float|double|int|int32_t|uint32_t|int16_t|uint16_t|int8_t|uint8_t|half|__half|__half2|uint4|float4|size_t|bool)"
        r"\s+[A-Za-z_]\w*\s*\[[^\]]+\]\s*(?:=|;))",
        re.MULTILINE,
    )
    for m in stmt_pat.finditer(body):
        found.append(" ".join(m.group(1).split()))
    return found


_TYPE_SIZES: dict[str, int] = {
    "uint32_t": 4,
    "int32_t": 4,
    "unsigned": 4,
    "unsigned int": 4,
    "int": 4,
    "float": 4,
    "uint16_t": 2,
    "int16_t": 2,
    "__half": 2,
    "half": 2,
    "__half2": 4,
    "uint8_t": 1,
    "int8_t": 1,
    "bool": 1,
    "uint64_t": 8,
    "int64_t": 8,
    "double": 8,
    "uint4": 16,
    "float4": 16,
    "uint2": 8,
    "float2": 8,
}


def _eval_cpp_const_expr(expr: str, env: dict[str, int]) -> int:
    """Safely evaluate integer C++ constant expression supporting `?:`, `==`, `!=`, arithmetic, and env vars."""
    s = expr.strip()
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    # Convert C++ ternary `cond ? a : b` recursively into Python `((a) if (cond) else (b))`
    while "?" in s:
        # Find innermost ternary without nested `?`
        m = re.search(r"([^?:()]+|\([^()]*\))\s*\?\s*([^?:()]+|\([^()]*\))\s*:\s*([^?:()]+|\([^()]*\))", s)
        if not m:
            # Handle parenthesized condition with arithmetic
            m = re.search(r"\(([^()]+)\)\s*\?\s*([^?:]+?)\s*:\s*([^?:,;)]+)", s)
        if not m:
            raise ValueError(f"Unsupported ternary expression: {expr}")
        cond, t_val, f_val = m.group(1), m.group(2), m.group(3)
        repl = f"(({t_val}) if ({cond}) else ({f_val}))"
        s = s[: m.start()] + repl + s[m.end() :]
    s = s.replace("&&", " and ").replace("||", " or ")
    tree = ast.parse(s, mode="eval")

    def _ev(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, bool)):
            return int(node.value)
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise ValueError(f"Unknown symbol `{node.id}` in `{expr}`")
        if isinstance(node, ast.UnaryOp):
            v = _ev(node.operand)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.Not):
                return int(not v)
        if isinstance(node, ast.BinOp):
            l, r = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, (ast.Div, ast.FloorDiv)):
                return l // r
            if isinstance(node.op, ast.LShift):
                return l << r
            if isinstance(node.op, ast.RShift):
                return l >> r
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            l, r = _ev(node.left), _ev(node.comparators[0])
            op = node.ops[0]
            if isinstance(op, ast.Eq):
                return int(l == r)
            if isinstance(op, ast.NotEq):
                return int(l != r)
            if isinstance(op, ast.Lt):
                return int(l < r)
            if isinstance(op, ast.LtE):
                return int(l <= r)
            if isinstance(op, ast.Gt):
                return int(l > r)
            if isinstance(op, ast.GtE):
                return int(l >= r)
        if isinstance(node, ast.BoolOp):
            vals = [_ev(v) for v in node.values]
            return int(all(vals) if isinstance(node.op, ast.And) else any(vals))
        if isinstance(node, ast.IfExp):
            return _ev(node.body) if _ev(node.test) else _ev(node.orelse)
        raise ValueError(f"Unsupported AST node {type(node).__name__} in `{expr}`")

    return _ev(tree)


def prune_inactive_if_constexpr(body: str, r_val: int) -> str:
    """Prune `if constexpr (R == 4)` / `if constexpr (R != 2)` inactive branches when evaluating `R == r_val`."""
    out = body
    # Iteratively prune `if constexpr (<cond>) { ... } [else { ... }]`
    pat = re.compile(r"\bif\s+constexpr\s*\(([^)]+)\)\s*\{")
    pos = 0
    while True:
        m = pat.search(out, pos)
        if not m:
            break
        cond_str = m.group(1).strip()
        try:
            cond_val = bool(_eval_cpp_const_expr(cond_str, {"R": r_val}))
        except ValueError:
            pos = m.end()
            continue
        then_block = extract_brace_block(out, m.end() - 1)
        after_then = m.end() - 1 + len(then_block)
        em = re.match(r"\s*else\s*\{", out[after_then:])
        if em:
            else_open = after_then + em.end() - 1
            else_block = extract_brace_block(out, else_open)
            end_all = else_open + len(else_block)
            chosen = then_block if cond_val else else_block
        else:
            end_all = after_then
            chosen = then_block if cond_val else "{}"
        out = out[: m.start()] + chosen + out[end_all:]
        pos = m.start()
    return out


def estimate_static_smem_bytes(
    clean_file: str,
    body: str,
    r_val: int | None = None,
    *,
    visited: set[str] | None = None,
) -> tuple[int, list[str]]:
    """Estimate static `__shared__` byte footprint of a kernel (including called `__device__` helpers)."""
    if visited is None:
        visited = set()
    active = prune_inactive_if_constexpr(body, r_val) if r_val is not None else body

    env: dict[str, int] = {}
    if r_val is not None:
        env["R"] = r_val
    # Collect local constexpr ints
    for cm in re.finditer(r"\bconstexpr\s+(?:int|unsigned|size_t)\s+([A-Za-z_]\w*)\s*=\s*([^;]+);", active):
        try:
            env[cm.group(1)] = _eval_cpp_const_expr(cm.group(2), env)
        except ValueError:
            pass

    total = 0
    details: list[str] = []
    # Match `__shared__ [union { ... }]` or `__shared__ <type> <name>[dims]...;`
    sh_pat = re.compile(
        r"\b__shared__\s+"
        r"(unsigned\s+int|uint32_t|int32_t|uint16_t|int16_t|uint8_t|int8_t|uint64_t|int64_t|"
        r"float4|float2|uint4|uint2|float|double|int|unsigned|__half2|__half|half|bool)\s+"
        r"([A-Za-z_]\w*)"
        r"((?:\s*\[[^\]]+\])*)\s*;",
    )
    for sm in sh_pat.finditer(active):
        ty = " ".join(sm.group(1).split())
        nm = sm.group(2)
        dims_str = sm.group(3)
        elem_bytes = _TYPE_SIZES[ty]
        elems = 1
        if dims_str:
            for dm in re.finditer(r"\[([^\]]+)\]", dims_str):
                elems *= _eval_cpp_const_expr(dm.group(1), env)
        nbytes = elem_bytes * elems
        total += nbytes
        details.append(f"{nm}:{nbytes}B")

    # Recursively inspect called same-file `__device__` helpers (e.g., `inline_quant_fp32_2048*`)
    helper_calls = set(re.findall(r"\b([A-Za-z_]\w*)\s*(?:<[^>]+>)?\s*\(", active))
    for hname in sorted(helper_calls):
        if hname in visited or hname in ("if", "for", "while", "switch", "return", "sizeof", "static_assert"):
            continue
        if not re.match(r"^(?:inline_quant|exec_c64|imma_)", hname):
            continue
        hdef = find_function_def(clean_file, hname)
        if hdef is None:
            continue
        hhdr, hbody, _ = hdef
        if "__device__" not in hhdr or "__global__" in hhdr:
            continue
        visited.add(hname)
        sub_b, sub_d = estimate_static_smem_bytes(clean_file, hbody, r_val, visited=visited)
        if sub_b > 0:
            total += sub_b
            details.extend([f"{hname}.{d}" for d in sub_d])

    return total, details


def split_top_level_args(arg_text: str) -> list[str]:
    """Split a C++ argument list by top-level commas (respecting `()`, `<>`, `[]`)."""
    args: list[str] = []
    cur: list[str] = []
    p_depth = 0
    b_depth = 0
    a_depth = 0
    for ch in arg_text:
        if ch == "(":
            p_depth += 1
        elif ch == ")":
            p_depth = max(0, p_depth - 1)
        elif ch == "[":
            b_depth += 1
        elif ch == "]":
            b_depth = max(0, b_depth - 1)
        elif ch == "<":
            a_depth += 1
        elif ch == ">":
            a_depth = max(0, a_depth - 1)
        elif ch == "," and p_depth == 0 and b_depth == 0 and a_depth == 0:
            args.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


def iter_if_conditions(src: str) -> list[tuple[str, int, int]]:
    """Return list of (condition_text, if_start, close_paren_idx) for every `if (...)` using balanced parens."""
    res: list[tuple[str, int, int]] = []
    for m in re.finditer(r"\bif\s*(?:constexpr\s*)?\(", src):
        try:
            cond, close_p = extract_paren_group(src, m.end() - 1)
        except ValueError:
            continue
        res.append((cond, m.start(), close_p))
    return res


def _check_2deep_prefetch_and_tail_guard(body: str, tag_prefix: str, *, require_u4_and_u8: bool = True) -> list[str]:
    errs: list[str] = []
    # Must contain 2-deep preload + next-iteration guarded reload `if (kt + 1 < ...)` (balanced parens!)
    has_tail_guard = any(
        re.search(r"\b\w+\s*\+\s*1\s*<", cond) for cond, _, _ in iter_if_conditions(body)
    )
    if not has_tail_guard:
        errs.append(f"{tag_prefix}-PREFETCH-TAIL-GUARD: missing 2-deep prefetch tail guard `if (kt + 1 < ...)`")
    # Must preload `uint4 w_cur = ...` before loop and advance `w_cur = w_nxt`
    if not (re.search(r"\buint4\s+\w+\s*=\s*\w+\s*\[", body) and re.search(r"\b\w+\s*=\s*\w+\s*;\s*\}", body)):
        errs.append(f"{tag_prefix}-PREFETCH-2DEEP: missing 2-deep register pipeline (`uint4 w_cur = ...` + `w_cur = w_nxt`)")
    if require_u4_and_u8:
        # Must cover both K-halves: pass0 and pass1 (either via half-loop or 0..15 / 16..31 & 0..7 / 8..15)
        has_half_loop = bool(re.search(r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*2\s*;", body))
        has_split_u8 = bool(re.search(r"\b16\b", body) and re.search(r"\b32\b", body))
        has_split_u4 = bool(re.search(r"\b8\b", body) and re.search(r"\b16\b", body))
        if not (has_half_loop or (has_split_u8 and has_split_u4)):
            errs.append(f"{tag_prefix}-2PASS-KHALF: missing 2-pass K-half iteration structure (0..15/16..31 & 0..7/8..15)")
        if "__syncthreads" not in body:
            errs.append(f"{tag_prefix}-2PASS-WAR-SYNC: missing `__syncthreads()` guarding Pass-0->Pass-1 `sx[512]` reuse (WAR hazard!)")
        if re.search(r"\b1024u?\s*<<\s*10\b|\b1024u?\s*\*\s*16384u?\b", body):
            errs.append(f"{tag_prefix}-HALF-K-BIAS-BUG: U4/U8 zero-point bias must use full `2048u`, NOT half `1024u`!")
    return errs


# =============================================================================
# Part 3: Source Contract Auditors (R1..R4)
# =============================================================================

def audit_r1_imma_repack_o07_r2(repack_hip_src: str, repack_hpp_src: str) -> list[str]:
    errs: list[str] = []
    clean_hip = strip_comments(repack_hip_src)
    clean_hpp = strip_comments(repack_hpp_src)

    # R1.a Header declaration in imma_repack.hpp
    if find_function_decl_or_def_params(clean_hpp, "imma_mixed2_gdn_conv_gates_r2") is None:
        errs.append("R1-HPP-DECL: `imma_mixed2_gdn_conv_gates_r2` not declared in imma_repack.hpp")

    # R1.b Kernel definition in imma_repack.hip
    kname = "imma_mixed2_gdn_conv_gates_r2_kernel"
    found = find_function_def(clean_hip, kname)
    if found is None:
        errs.append(f"R1-MISSING-KERNEL: `{kname}` not defined in imma_repack.hip")
    else:
        hdr, body, pos = found
        if not is_inside_musa_guard(clean_hip, pos):
            errs.append(f"R1-MUSA-GUARD: `{kname}` MUST live inside `#if defined(__MUSA_BUILD__)`")
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", hdr):
            errs.append(f"R1-LAUNCH-BOUNDS: `{kname}` MUST carry `__launch_bounds__(256, 4)`")

        # Hardware Laws: 0 atomic, 0 cross-CTA barrier, 0 LMEM
        if re.search(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\b", body):
            errs.append(f"R1-ATOMIC-FORBIDDEN: `{kname}` MUST have 0 global atomics (S80 3.65x degrade law!)")
        if re.search(r"\b(?:__musa_barrier_slc|__musa_barrier_ext|__threadfence|__threadfence_system)\b", body):
            errs.append(f"R1-CROSS-CTA-BARRIER: `{kname}` MUST be zero-barrier (no `__musa_barrier_slc`/`__threadfence`)")
        local_arrs = find_local_arrays(body)
        if local_arrs:
            errs.append(f"R1-LMEM: `{kname}` declares non-`__shared__` local array(s): {local_arrs}")

        # 3 KiB SMEM cliff check (strict <= 2,560 B; explicitly forbid sx[1024] / sx[2*512])
        if re.search(r"__shared__\s+uint32_t\s+\w+\s*\[\s*(?:1024|2\s*\*\s*512|512\s*\*\s*2)\s*\]", body):
            errs.append(f"R1-SMEM-1024-FORBIDDEN: `{kname}` MUST NOT allocate `sx[1024]` / `sx[2*512]` (4 KiB breaks 3 KiB cliff!)")
        smem_bytes, smem_items = estimate_static_smem_bytes(clean_hip, body, r_val=2)
        if smem_bytes == 0:
            errs.append(f"R1-SMEM-MISSING: `{kname}` has 0 static SMEM (expected 2-pass K-half `sx[512]`)")
        elif smem_bytes > K_SMEM_HARD_BUDGET_BYTES:
            errs.append(
                f"R1-SMEM-OVER-BUDGET: `{kname}` static SMEM = {smem_bytes} B > {K_SMEM_HARD_BUDGET_BYTES} B "
                f"(cliff {K_SMEM_CLIFF_BYTES} B): {smem_items}"
            )

        # Dispatch layout: either legacy 193-CTA U8-first (`blk == 0`) or Wave M10-GDN-1 192-CTA piggyback (`b64 < ba_n_out`)
        has_legacy_193 = bool(re.search(r"\bblk\s*==\s*0\b", body))
        has_piggyback_192 = bool(re.search(r"\bb64\s*<\s*ba_n_out\b", body))
        if not (has_legacy_193 or has_piggyback_192):
            errs.append(f"R1-U8-FIRST: `{kname}` must dispatch `ba` on `blk == 0` (legacy) or piggyback `b64 < ba_n_out` (192-CTA)")
        if not (re.search(r"\bbeta_out\b", body) and re.search(r"\balpha_out\b", body)):
            errs.append(f"R1-GATES-OUT: `{kname}` must write both `beta_out` and `alpha_out`")
        # Must write row 1 gates at `+ v_heads` (or `r * v_heads`)
        if not re.search(r"beta_out\s*\[\s*(?:[^]]*\+\s*v_heads|v_heads\s*\+|[^]]*\*\s*v_heads)", body):
            errs.append(f"R1-GATES-ROW1-STRIDE: `{kname}` must write row-1 `beta_out` at `+ v_heads` stride")
        if not re.search(r"alpha_out\s*\[\s*(?:[^]]*\+\s*v_heads|v_heads\s*\+|[^]]*\*\s*v_heads)", body):
            errs.append(f"R1-GATES-ROW1-STRIDE: `{kname}` must write row-1 `alpha_out` at `+ v_heads` stride")

        # 2-deep prefetch + tail guard + 2-pass K-half (checked on kernel + any called tile helper)
        check_scope = body
        for hname in set(re.findall(r"\b([A-Za-z_]\w*)\s*(?:<[^>]+>)?\s*\(", body)):
            if re.match(r"^(?:exec_c64|imma_mixed|gdn_)", hname):
                hdef = find_function_def(clean_hip, hname)
                if hdef and "__device__" in hdef[0]:
                    check_scope += "\n" + hdef[1]
        errs.extend(_check_2deep_prefetch_and_tail_guard(check_scope, "R1"))

        # Exact 2-step causal conv4 + past = {s2, v0, v1} + qkv_out[conv_dim + mr] + z at wqkv_n_out + mr
        if len(re.findall(r"\bfmaf\s*\(", body)) < 4:
            errs.append(f"R1-CONV4-FMAF: `{kname}` must compute 2-step causal conv4 with exact `fmaf`")
        if not re.search(r"\bst\s*\[\s*0\s*\]\s*=\s*s2\s*;[^;]*\bst\s*\[\s*1\s*\]\s*=\s*v0\s*;[^;]*\bst\s*\[\s*2\s*\]\s*=\s*v1\s*;", body, re.DOTALL):
            errs.append(f"R1-PAST-FINAL-STATE: `{kname}` must update `past` to final 2-step state `{ '{s2, v0, v1}' }` (not r1 copy-paste `{ '{s1, s2, v0}' }`)")
        if not re.search(r"qkv_out\s*\[\s*(?:size_t\s*\(\s*conv_dim\s*\)\s*\+|conv_dim\s*\+)", body):
            errs.append(f"R1-QKV-ROW1-STRIDE: `{kname}` must write row-1 `qkv_out` at `conv_dim + mr`")
        if not re.search(r"qkv_gate_out\s*\[\s*(?:size_t\s*\(\s*wqkv_n_out\s*\)\s*\+|wqkv_n_out\s*\+)", body):
            errs.append(f"R1-Z-ROW1-STRIDE: `{kname}` must write row-1 z passthrough at `wqkv_n_out + mr`")

        # CRITICAL ADVERSARIAL CHECK: snap_past MUST use `__popc` OR conditional `(snaps & 1u) ? snap_stride : 0`
        # and MUST NEVER hardcode `snap_past + snap_stride` unconditionally on bit 1!
        has_popc = bool(re.search(r"__popc\s*\(|leap_snap_of\s*\(", body))
        has_cond_slot1 = bool(
            re.search(r"\(\s*snaps\s*&\s*1u?\s*\)\s*\?\s*(?:size_t\s*\(\s*)?snap_stride", body)
            or re.search(r"if\s*\(\s*snaps\s*&\s*1u?\s*\)[^;{}]*snap_stride", body)
            or re.search(r"size_t\s*\(\s*snaps\s*&\s*1u?\s*\)\s*\*\s*snap_stride", body)
            or re.search(r"snap_stride\s*\*\s*(?:size_t\s*\(\s*)?\(\s*snaps\s*&\s*1u?\s*\)", body)
        )
        # Explicitly catch unconditional `snap_past + snap_stride` inside `if (... snaps & 2u ...)`
        uncond_snap1_bug = False
        for cond, _, close_p in iter_if_conditions(body):
            if re.search(r"\bsnaps\s*&\s*2u?\b", cond):
                tail = body[close_p + 1 :].lstrip()
                if tail.startswith("{"):
                    blk_txt = extract_brace_block(body, close_p + 1 + (len(body[close_p + 1 :]) - len(tail)))
                    if re.search(r"snap_past\s*\+\s*(?:size_t\s*\(\s*)?snap_stride(?!\s*\*)(?![^;]*\?)", blk_txt):
                        uncond_snap1_bug = True
        if uncond_snap1_bug or not (has_popc or has_cond_slot1):
            errs.append(
                f"R1-SNAP-PAST-POPC: `{kname}` MUST index `snap_past` via `__popc` or "
                f"`(snaps & 1u) ? snap_stride : 0` so `snaps == 2` writes slot 0 (NEVER unconditional `+ snap_stride`!)"
            )

    # R1.c Host launcher in imma_repack.hip
    lname = "imma_mixed2_gdn_conv_gates_r2"
    lfound = find_function_def(clean_hip, lname)
    if lfound is None:
        errs.append(f"R1-MISSING-LAUNCHER: `{lname}` not defined in imma_repack.hip")
    else:
        _, lbody, lpos = lfound
        if not is_inside_musa_guard(clean_hip, lpos):
            errs.append(f"R1-LAUNCHER-MUSA-GUARD: `{lname}` must live inside `#if defined(__MUSA_BUILD__)`")
        launch_193 = bool(re.search(rf"\b{re.escape(kname)}\s*<<<\s*unsigned\s*\(\s*1\s*\+\s*nb_wqkv\s*\)\s*,\s*256\s*,", lbody))
        launch_192 = bool(re.search(rf"\b{re.escape(kname)}\s*<<<\s*unsigned\s*\(\s*nb_wqkv\s*\)\s*,\s*256\s*,", lbody))
        if not (launch_193 or launch_192):
            errs.append(f"R1-LAUNCHER-GRID: `{lname}` must launch `{kname}<<<unsigned(nb_wqkv), 256, ...>>>` (192-CTA) or legacy `unsigned(1 + nb_wqkv)`")
        elif launch_192 and not re.search(r"\bnb_wqkv\s*<\s*ba\.n_out\b", lbody):
            errs.append(f"R1-LAUNCHER-GRID-BA-GUARD: `{lname}` 192-CTA launch must guard `nb_wqkv < ba.n_out`")
        for guard_tag, pat in (
            ("N_IN", r"wqkv\.n_in\s*!=\s*2048"),
            ("TYPES", r"!wqkv\.is_u4.*wqkv\.is_u3.*ba\.is_u4.*ba\.is_u3"),
            ("BA_NP", r"ba_np\s*!=\s*64"),
            ("SNAP_NULL", r"snap_past\s*\?\s*snaps\s*:\s*0u?"),
        ):
            if not re.search(pat, lbody, re.DOTALL):
                errs.append(f"R1-LAUNCHER-GUARD-{guard_tag}: `{lname}` missing guard matching `{pat}`")

    return errs


def audit_r2_mixed_r2_smem3k(repack_hip_src: str) -> list[str]:
    """Audit `imma_mixed{2,3,4,5}_u4u8_rN` (`rows == 2` <= 2,560 B SMEM 2-Pass K-Half, `R == 4` intact)."""
    errs: list[str] = []
    clean = strip_comments(repack_hip_src)

    # Check host dispatcher `imma_mixed_u4u8_decode` keeps both rows==2 and rows in {3,4} (R==4)
    dfound = find_function_def(clean, "imma_mixed_u4u8_decode")
    if dfound is None:
        return ["R2-MISSING-DECODE: `imma_mixed_u4u8_decode` not found in imma_repack.hip"]
    _, dbody, _ = dfound

    uses_dedicated_r2 = all(
        find_function_def(clean, f"imma_mixed{k}_u4u8_r2_kernel") is not None for k in (2, 3, 4, 5)
    )
    if not re.search(r"integral_constant\s*<\s*int\s*,\s*4\s*>|imma_mixed2_u4u8_rN_kernel\s*<\s*4\s*>", dbody):
        errs.append("R2-R4-REGRESSION: `imma_mixed_u4u8_decode` must preserve `R == 4` dispatch for rows in {3, 4}")

    if uses_dedicated_r2:
        # Style B: dedicated `imma_mixed{2..5}_u4u8_r2_kernel` dispatched when `rows == 2`
        if not re.search(r"rows\s*==\s*2", dbody) or not re.search(r"imma_mixed2_u4u8_r2_kernel\s*<<<", dbody):
            errs.append("R2-DISPATCH-R2: `imma_mixed_u4u8_decode` must dispatch `imma_mixed{2..5}_u4u8_r2_kernel` on `rows == 2`")
        target_kernels = [(k, f"imma_mixed{k}_u4u8_r2_kernel") for k in (2, 3, 4, 5)]
    else:
        # Style A: `imma_mixed{2..5}_u4u8_rN_kernel<R>` with `R == 2` SMEM <= 2,560 B
        if not re.search(r"rows\s*==\s*2", dbody):
            errs.append("R2-DISPATCH-R2: `imma_mixed_u4u8_decode` missing `rows == 2` dispatch")
        target_kernels = [(k, f"imma_mixed{k}_u4u8_rN_kernel") for k in (2, 3, 4, 5)]

    for k, kname in target_kernels:
        kfound = find_function_def(clean, kname)
        if kfound is None:
            errs.append(f"R2-MISSING-MIXED{k}: `{kname}` not defined in imma_repack.hip")
            continue
        khdr, kbody, kpos = kfound
        if not is_inside_musa_guard(clean, kpos):
            errs.append(f"R2-MUSA-GUARD-M{k}: `{kname}` must live inside `#if defined(__MUSA_BUILD__)`")
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", khdr):
            errs.append(f"R2-LB-M{k}: `{kname}` must keep `__launch_bounds__(256, 4)`")
        if re.search(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\b", kbody):
            errs.append(f"R2-ATOMIC-M{k}: `{kname}` must have 0 global atomics")
        larrs = find_local_arrays(kbody)
        if larrs:
            errs.append(f"R2-LMEM-M{k}: `{kname}` has stack local arrays: {larrs}")

        smem_b, smem_items = estimate_static_smem_bytes(clean, kbody, r_val=2)
        if smem_b == 0:
            errs.append(f"R2-SMEM-ZERO-M{k}: `{kname}` has 0 detected SMEM for R==2")
        elif smem_b > K_SMEM_HARD_BUDGET_BYTES:
            errs.append(
                f"R2-SMEM-OVER-3KB-M{k}: `{kname}` (R==2) static SMEM = {smem_b} B > {K_SMEM_HARD_BUDGET_BYTES} B "
                f"(cliff {K_SMEM_CLIFF_BYTES} B): {smem_items}"
            )

        # Verify called tile helper(s) for R==2 implement 2-pass K-half & 2-deep prefetch with tail guard
        active_r2 = prune_inactive_if_constexpr(kbody, 2)
        scope = active_r2
        for hname in set(re.findall(r"\b([A-Za-z_]\w*)\s*(?:<[^>]+>)?\s*\(", active_r2)):
            if re.match(r"^(?:exec_c64|inline_quant|imma_)", hname):
                hdef = find_function_def(clean, hname)
                if hdef and "__device__" in hdef[0]:
                    scope += "\n" + prune_inactive_if_constexpr(hdef[1], 2)
        if re.search(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\b", scope):
            errs.append(f"R2-HELPER-ATOMIC-M{k}: `{kname}` helper has global atomics")
        hlarrs = find_local_arrays(scope)
        if hlarrs:
            errs.append(f"R2-HELPER-LMEM-M{k}: `{kname}` helper has stack local arrays: {hlarrs}")
        errs.extend(_check_2deep_prefetch_and_tail_guard(scope, f"R2-M{k}"))

    # Also ensure `imma_mixed{2..5}_u4u8_rN_kernel` still exist for R==4!
    for k in (2, 3, 4, 5):
        if find_function_def(clean, f"imma_mixed{k}_u4u8_rN_kernel") is None:
            errs.append(f"R2-R4-KERNEL-MISSING-M{k}: `imma_mixed{k}_u4u8_rN_kernel` missing (needed for R==4)")

    return errs


def audit_r3_grouped_seams_export(seams_cpp_src: str) -> tuple[list[str], tuple[str, ...] | None]:
    errs: list[str] = []
    clean = strip_comments(seams_cpp_src)

    # Preserve r1 export intact
    if find_function_def(clean, ABI_SYMBOL_R1) is None:
        errs.append(f"R3-R1-REGRESSION: `{ABI_SYMBOL_R1}` export removed from grouped-moe/src/seams.cpp")

    found_def = find_function_def(clean, ABI_SYMBOL_R2)
    found_params = find_function_decl_or_def_params(clean, ABI_SYMBOL_R2, require_def=True)
    if found_def is None or found_params is None:
        errs.append(f"R3-MISSING-EXPORT: `{ABI_SYMBOL_R2}` not exported in grouped-moe/src/seams.cpp")
        return errs, None

    hdr, body, pos = found_def
    _, raw_params, _ = found_params
    if not is_inside_musa_guard(clean, pos):
        errs.append(f"R3-MUSA-GUARD: `{ABI_SYMBOL_R2}` must live inside `#if defined(__MUSA_BUILD__)`")
    if not re.search(r'extern\s+"C"', hdr):
        errs.append(f"R3-EXTERN-C: `{ABI_SYMBOL_R2}` must be `extern \"C\"`")
    if not re.search(r'__attribute__\s*\(\s*\(\s*visibility\s*\(\s*"default"\s*\)\s*\)\s*\)', hdr):
        errs.append(f"R3-VISIBILITY: `{ABI_SYMBOL_R2}` must carry `__attribute__((visibility(\"default\")))`")
    if not re.search(r"\bnoexcept\b", clean[pos : pos + len(raw_params) + 120]):
        errs.append(f"R3-NOEXCEPT: `{ABI_SYMBOL_R2}` must be `noexcept`")

    param_types = parse_abi_param_types(raw_params)
    if param_types != EXPECTED_ABI_PARAM_TYPES:
        errs.append(
            f"R3-ABI-PARAMS: `{ABI_SYMBOL_R2}` params ({len(param_types)}) mismatch expected ({len(EXPECTED_ABI_PARAM_TYPES)}): "
            f"got={param_types}"
        )

    for tag, pat in (
        ("ENV-GATE", r'HERD_MUSA_GDN_FUSE_CONV_EPILOGUE'),
        ("N-IN-2048", r"wqkv_n_in\s*!=\s*2048.*ba_n_in\s*!=\s*2048|ba_n_in\s*!=\s*2048.*wqkv_n_in\s*!=\s*2048"),
        ("TP2-GUARD", r"tp2_lookup_dense"),
        ("NO-U3-GUARD", r"u4_wqkv->is_u3"),
        ("U8-BA-GUARD", r"imma_lookup_u8\s*\(\s*ba_p\s*\)"),
        ("CALL-R2", r"imma_mixed2_gdn_conv_gates_r2\s*\("),
    ):
        if not re.search(pat, body, re.DOTALL):
            errs.append(f"R3-EXPORT-{tag}: `{ABI_SYMBOL_R2}` missing required check/call `{pat}`")

    return errs, param_types


def audit_r4_leapquant_wiring(
    gdn_hpp_src: str,
    gdn_hip_src: str,
    seams_qwen4_src: str,
    exported_abi_types: tuple[str, ...] | None,
) -> list[str]:
    errs: list[str] = []
    clean_hpp = strip_comments(gdn_hpp_src)
    clean_hip = strip_comments(gdn_hip_src)
    clean_q4 = strip_comments(seams_qwen4_src)

    # R4.a Zero cross-module #include in seams_qwen4.cpp
    for inc in re.findall(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', clean_q4, re.MULTILINE):
        if any(bad in inc for bad in ("grouped-moe", "grouped_moe", "imma_repack", "imma_u4_experts", "musa_sym_pp")):
            errs.append(f"R4-CROSS-MODULE-INCLUDE: seams_qwen4.cpp MUST NOT include `{inc}`")

    # R4.b Multi-row state_only declaration & definition in gdn_leap_gpu.hpp + gdn_leap.hip
    state_fn_name = None
    for cand in ("leap_q4_gdn_raw_fp16_state_only_rN", "leap_q4_gdn_raw_fp16_state_only"):
        if find_function_def(clean_hip, cand) is not None:
            state_fn_name = cand
            break

    # Preserve backward-compatible `leap_q4_gdn_raw_fp16_state_only_r1`
    if find_function_decl_or_def_params(clean_hpp, "leap_q4_gdn_raw_fp16_state_only_r1") is None:
        errs.append("R4-R1-HPP-REGRESSION: `leap_q4_gdn_raw_fp16_state_only_r1` removed from gdn_leap_gpu.hpp")
    if find_function_def(clean_hip, "leap_q4_gdn_raw_fp16_state_only_r1") is None:
        errs.append("R4-R1-HIP-REGRESSION: `leap_q4_gdn_raw_fp16_state_only_r1` removed from gdn_leap.hip")

    if state_fn_name is None:
        errs.append(
            "R4-MISSING-STATE-ONLY-RN: neither `leap_q4_gdn_raw_fp16_state_only_rN` nor "
            "`leap_q4_gdn_raw_fp16_state_only` defined in gdn_leap.hip"
        )
    else:
        hpp_decl = find_function_decl_or_def_params(clean_hpp, state_fn_name)
        if hpp_decl is None:
            errs.append(f"R4-STATE-ONLY-RN-HPP: `{state_fn_name}` not declared in gdn_leap_gpu.hpp")
        elif not is_inside_musa_guard(clean_hpp, hpp_decl[2]):
            errs.append(f"R4-STATE-ONLY-RN-HPP-MUSA: `{state_fn_name}` declaration must be inside `#if defined(__MUSA_BUILD__)`")
        elif not re.search(r"\bint\s+rows\b", hpp_decl[1]):
            errs.append(f"R4-STATE-ONLY-RN-ROWS-PARAM: `{state_fn_name}` must take `int rows` parameter")

        sdef = find_function_def(clean_hip, state_fn_name)
        assert sdef is not None
        _, sbody, spos = sdef
        if not is_inside_musa_guard(clean_hip, spos):
            errs.append(f"R4-STATE-ONLY-RN-HIP-MUSA: `{state_fn_name}` must be inside `#if defined(__MUSA_BUILD__)`")
        if re.search(r"leap_q4_conv_l2_gates", sbody):
            errs.append(f"R4-STATE-ONLY-RN-NO-CONV: `{state_fn_name}` MUST NOT launch any conv kernel")
        if not re.search(r"\brows\s*(?:>\s*0|>=\s*1|<\s*1|<=\s*0)\b", sbody):
            errs.append(f"R4-STATE-ONLY-RN-ROWS-GUARD: `{state_fn_name}` must validate `rows > 0` / `rows >= 1`")

        # Extract the exact kernel launch call to `leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true[, true|false]>`
        km = re.search(
            r"leap_q4_gdn_raw_fp16_head32_512_musa_kernel\s*<\s*false\s*,\s*true(?:\s*,\s*(?:true|false))?\s*>\s*<<<\s*v_heads\s*,\s*512\s*,[^>]+>>>\s*\(",
            sbody,
        )
        if km is None:
            errs.append(
                f"R4-STATE-ONLY-RN-LAUNCH: `{state_fn_name}` must launch "
                "`leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true><<<v_heads, 512, 0, st>>>`"
            )
        else:
            kargs_str, _ = extract_paren_group(sbody, km.end() - 1)
            kargs = split_top_level_args(kargs_str)
            # Parameter index 12 (0-based) is `rows_in`:
            # 0:qkv, 1:decay, 2:share, 3:state_fp16, 4:seqs, 5:out, 6:z_base, 7:z_row_stride,
            # 8:o_norm, 9:out_q8, 10:k_heads, 11:v_heads, 12:rows_in, 13:eps, ...
            if len(kargs) < 13:
                errs.append(f"R4-STATE-ONLY-RN-ARGS: unexpected arg count ({len(kargs)}) in kernel launch")
            elif kargs[12] == "1" or kargs[12] == "1u":
                errs.append(
                    f"R4-STATE-ONLY-RN-HARDCODED-1: `{state_fn_name}` hardcodes `rows_in = 1` instead of forwarding `rows`!"
                )
            elif "rows" not in kargs[12]:
                errs.append(
                    f"R4-STATE-ONLY-RN-ROWS-ARG: `{state_fn_name}` must forward `rows` to `rows_in` (arg 12), got `{kargs[12]}`"
                )
            if len(kargs) >= 7 and not re.search(r"qkv_gate\s*\+\s*conv_dim", kargs[6]):
                errs.append(f"R4-STATE-ONLY-RN-ZBASE: arg 6 (`z_base`) must be `qkv_gate + conv_dim`, got `{kargs[6]}`")

    # R4.c Weak extern "C" declaration & dlsym + n==2 gating in seams_qwen4.cpp
    weak_decl = find_function_decl_or_def_params(clean_q4, ABI_SYMBOL_R2, require_def=False)
    if weak_decl is None:
        errs.append(f"R4-MISSING-WEAK-DECL: `{ABI_SYMBOL_R2}` weak declaration missing in seams_qwen4.cpp")
    else:
        wprefix, wparams, wpos = weak_decl
        if not is_inside_musa_guard(clean_q4, wpos):
            errs.append(f"R4-WEAK-MUSA-GUARD: `{ABI_SYMBOL_R2}` declaration must be inside `#if defined(__MUSA_BUILD__)`")
        if not re.search(r'extern\s+"C"', wprefix):
            errs.append(f"R4-WEAK-EXTERN-C: `{ABI_SYMBOL_R2}` must be `extern \"C\"`")
        if not re.search(r"__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)", wprefix):
            errs.append(f"R4-WEAK-ATTR: `{ABI_SYMBOL_R2}` must carry `__attribute__((weak))`")
        wtypes = parse_abi_param_types(wparams)
        if wtypes != EXPECTED_ABI_PARAM_TYPES:
            errs.append(f"R4-WEAK-ABI-MISMATCH: weak decl params ({len(wtypes)}) != expected ({len(EXPECTED_ABI_PARAM_TYPES)})")
        if exported_abi_types is not None and wtypes != exported_abi_types:
            errs.append(f"R4-CROSS-TU-ABI-DRIFT: seams_qwen4.cpp weak decl != seams.cpp export!")

    if not re.search(rf'dlsym\s*\(\s*RTLD_DEFAULT\s*,\s*"{re.escape(ABI_SYMBOL_R2)}"\s*\)', clean_q4):
        errs.append(f"R4-MISSING-DLSYM: seams_qwen4.cpp must provide `dlsym(RTLD_DEFAULT, \"{ABI_SYMBOL_R2}\")` fallback")

    # Audit the GDN hook dispatch region in seams_qwen4.cpp
    gdn_hook_m = re.search(r"if\s*\(\s*!e->rows_of_\s*&&\s*b\.wqkv_gate\.p\s*&&\s*b\.beta_alpha\.p", clean_q4)
    if gdn_hook_m is None:
        errs.append("R4-GDN-BLOCK-MISSING: could not locate `!e->rows_of_ && b.wqkv_gate.p && b.beta_alpha.p` dispatch block")
    else:
        open_b = clean_q4.find("{", gdn_hook_m.end())
        gdn_block = extract_brace_block(clean_q4, open_b)
        if ABI_SYMBOL_R1 not in gdn_block:
            errs.append(f"R4-R1-WIRING-LOST: `{ABI_SYMBOL_R1}` dispatch lost in seams_qwen4.cpp")
        if ABI_SYMBOL_R2 not in gdn_block:
            errs.append(f"R4-R2-WIRING-MISSING: `{ABI_SYMBOL_R2}` not invoked inside `!e->rows_of_` GDN block")

        # Check strict gating via balanced-paren `if (...)` extractor (handles `(n == 1 || n == 2)`!)
        epilogue_gates = [
            " ".join(cond.split())
            for cond, _, _ in iter_if_conditions(gdn_block)
            if "musa_gdn_fuse_conv_epilogue_enabled" in cond
        ]
        has_rn_dispatch = "herd_imma_gdn_mixed2_conv_gates_rN" in gdn_block
        has_r8_dispatch = "herd_imma_gdn_mixed2_conv_gates_r8" in gdn_block
        if not epilogue_gates:
            errs.append("R4-EPILOGUE-GATE-MISSING: missing `musa_gdn_fuse_conv_epilogue_enabled()` gate")
        else:
            for cond_txt in epilogue_gates:
                if "raw_fp16" not in cond_txt or "leap_q4_gdn_raw_fp16_conv_epilogue_allowed()" not in cond_txt:
                    errs.append(
                        f"R4-EPILOGUE-GATE-INCOMPLETE: gate must check `raw_fp16` and `conv_epilogue_allowed()`: `{cond_txt}`"
                    )
                if has_r8_dispatch:
                    overwide_pat = r"\bn\s*<=\s*9\b|\bn\s*<=\s*[1-9][0-9]+\b|\bn\s*>=\s*2\b|\bn\s*>\s*1\b"
                elif has_rn_dispatch:
                    overwide_pat = r"\bn\s*<=\s*[5-9]\b|\bn\s*>=\s*2\b|\bn\s*>\s*1\b"
                else:
                    overwide_pat = r"\bn\s*<=\s*[3-9]\b|\bn\s*>=\s*2\b|\bn\s*>\s*1\b"
                if re.search(overwide_pat, cond_txt):
                    errs.append(f"R4-GATE-OVERWIDE: epilogue gate must restrict to `n == 1` or `n == 2` (NOT `{cond_txt}`)!")
            joined = " || ".join(epilogue_gates)
            r2_gate_scope = gdn_block if has_rn_dispatch else joined
            if not re.search(r"\bn\s*==\s*2\b|\bn\s*<=\s*2\b", r2_gate_scope):
                errs.append(f"R4-R2-GATE-MISSING: no `n == 2` / `n <= 2` gate found for `{ABI_SYMBOL_R2}`: `{joined}`")

        # Verify multi-row state_only is called on `fused_ok` with rows = `n` or `2` (NEVER `1`),
        # and fallback `lin_mixed + decode_fused` remains after it
        if state_fn_name:
            call_m = re.search(rf"\b{re.escape(state_fn_name)}\s*\(", gdn_block)
            if call_m is None:
                errs.append(f"R4-STATE-ONLY-CALL-MISSING: `{state_fn_name}` not called inside seams_qwen4.cpp GDN block")
            else:
                call_args_str, _ = extract_paren_group(gdn_block, call_m.end() - 1)
                call_args = split_top_level_args(call_args_str)
                # Find index of `int rows` from header decl (defaults to 11 if matches standard 18-param signature)
                rows_idx = 11
                hpp_decl2 = find_function_decl_or_def_params(clean_hpp, state_fn_name)
                if hpp_decl2 is not None:
                    p_list = split_top_level_args(hpp_decl2[1])
                    for idx_p, p_item in enumerate(p_list):
                        if re.search(r"\bint\s+rows\b", p_item):
                            rows_idx = idx_p
                            break
                if len(call_args) > rows_idx:
                    r_arg = call_args[rows_idx]
                    if r_arg in ("1", "1u") or not re.search(r"\b(?:n|2)\b", r_arg):
                        errs.append(
                            f"R4-CALLER-ROWS-ARG: `{state_fn_name}` caller must pass `n` or `2` for `rows` (arg {rows_idx}), got `{r_arg}`"
                        )
        idx_r2 = gdn_block.find(ABI_SYMBOL_R2)
        idx_lin_mixed = gdn_block.find("e->lin_mixed(")
        idx_dec_fused = gdn_block.find("leap_q4_gdn_raw_fp16_decode_fused(")
        if idx_lin_mixed == -1 or idx_dec_fused == -1:
            errs.append("R4-FALLBACK-MISSING: fallback `e->lin_mixed` + `leap_q4_gdn_raw_fp16_decode_fused` missing!")
        elif idx_r2 != -1 and not (idx_r2 < idx_lin_mixed < idx_dec_fused):
            errs.append("R4-FALLBACK-ORDER: `r2` fused dispatch must precede fallback `lin_mixed` and `decode_fused`")

    return errs


def run_full_source_audit(
    repack_hip: str,
    repack_hpp: str,
    seams_cpp: str,
    gdn_hpp: str,
    gdn_hip: str,
    seams_qwen4: str,
) -> list[str]:
    errs: list[str] = []
    errs.extend(audit_r1_imma_repack_o07_r2(repack_hip, repack_hpp))
    errs.extend(audit_r2_mixed_r2_smem3k(repack_hip))
    r3_errs, exported_types = audit_r3_grouped_seams_export(seams_cpp)
    errs.extend(r3_errs)
    errs.extend(audit_r4_leapquant_wiring(gdn_hpp, gdn_hip, seams_qwen4, exported_types))
    return errs


# =============================================================================
# Part 4: Closed-Loop Meta-QA Self-Check (2 Golden Styles 0 FP, 14 Mutations 0 FN)
# =============================================================================

_SYNTH_REPACK_HPP = """
#if defined(__MUSA_BUILD__)
bool imma_mixed2_gdn_conv_gates_r1(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream);
bool imma_mixed2_gdn_conv_gates_r2(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream);
#endif
"""

_SYNTH_REPACK_HIP_STYLE_A = """
#if defined(__MUSA_BUILD__)
#ifndef TEST_INNER_NESTED_GUARD
#define TEST_INNER_NESTED_GUARD
#endif
__device__ __forceinline__ void
inline_quant_fp32_2048_khalf_r2_to_sx(const float* __restrict__ x, int half_idx,
                                      uint32_t* sx, float& xsc0, float& xsc1,
                                      uint32_t& xsu0, uint32_t& xsu1) {
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    (void)x; (void)half_idx; (void)sx; (void)xsc0; (void)xsc1; (void)xsu0; (void)xsu1;
    (void)s_wmax; (void)s_wsum;
}

__device__ __forceinline__ void
exec_c64_fw256_tile_2048_r2_2pass(bool is_u4, const void* base, size_t sc, size_t ws,
                                  float* y, int no, float os, int blk, int rows,
                                  const float* x, uint32_t* sx) {
    float xsc0 = 0.f, xsc1 = 0.f;
    uint32_t xsu0 = 0u, xsu1 = 0u;
    const uint4* wp = reinterpret_cast<const uint4*>(base);
    unsigned int acc0 = 0u, acc1 = 0u;
    for (int half = 0; half < 2; ++half) {
        if (half == 1) __syncthreads();
        inline_quant_fp32_2048_khalf_r2_to_sx(x, half, sx, xsc0, xsc1, xsu0, xsu1);
        const int kt_end = is_u4 ? 8 : 16;
        uint4 w_cur = wp[0];
        for (int kt = 0; kt < kt_end; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < kt_end) w_nxt = wp[size_t(kt + 1) * 256u];
            acc0 = __dp4a(w_cur.x, sx[kt], acc0);
            acc1 = __dp4a(w_cur.x, sx[256 + kt], acc1);
            w_cur = w_nxt;
        }
    }
    const int32_t sd0 = int32_t(acc0 - (xsu0 << 3) + (2048u << 10));
    (void)sd0; (void)sc; (void)ws; (void)y; (void)no; (void)os; (void)blk; (void)rows;
}

__global__ void __launch_bounds__(256, 4)
imma_mixed2_gdn_conv_gates_r2_kernel(
    const float* __restrict__ x,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    __shared__ uint32_t sx[512];
    float xsc0 = 0.f, xsc1 = 0.f;
    uint32_t xsu0 = 0u, xsu1 = 0u;
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;
    if (blk == 0) {
        const uint4* wp = reinterpret_cast<const uint4*>(ba_base) + size_t(tid);
        unsigned int acc0 = 0u, acc1 = 0u;
        for (int half = 0; half < 2; ++half) {
            if (half == 1) __syncthreads();
            inline_quant_fp32_2048_khalf_r2_to_sx(x, half, sx, xsc0, xsc1, xsu0, xsu1);
            const int kt_beg = half * 16;
            const int kt_end = kt_beg + 16;
            uint4 w_cur = wp[size_t(kt_beg) * 256u];
            for (int kt = kt_beg; kt < kt_end; ++kt) {
                uint4 w_nxt;
                if (kt + 1 < kt_end) w_nxt = wp[size_t(kt + 1) * 256u];
                acc0 = __dp4a(w_cur.x, sx[0], acc0);
                acc1 = __dp4a(w_cur.x, sx[256], acc1);
                w_cur = w_nxt;
            }
        }
        if (k4 == 0 && r64 < ba_n_out) {
            if (r64 < v_heads) {
                beta_out[r64] = 1.0f;
                beta_out[v_heads + r64] = 1.0f;
            } else {
                const int i = r64 - v_heads;
                alpha_out[i] = 1.0f;
                alpha_out[v_heads + i] = 1.0f;
            }
        }
        return;
    }
    const int b64 = blk - 1;
    if (b64 >= nb_wqkv) return;
    const uint4* wp = reinterpret_cast<const uint4*>(wqkv_base) + size_t(b64) * 16u * 256u + size_t(tid);
    unsigned int acc0 = 0u, acc1 = 0u;
    for (int half = 0; half < 2; ++half) {
        if (half == 1) __syncthreads();
        inline_quant_fp32_2048_khalf_r2_to_sx(x, half, sx, xsc0, xsc1, xsu0, xsu1);
        const int kt_beg = half * 8;
        const int kt_end = kt_beg + 8;
        uint4 w_cur = wp[size_t(kt_beg) * 256u];
        for (int kt = kt_beg; kt < kt_end; ++kt) {
            uint4 w_nxt;
            if (kt + 1 < kt_end) w_nxt = wp[size_t(kt + 1) * 256u];
            acc0 = __dp4a(w_cur.x & 0x0F0F0F0Fu, sx[0], acc0);
            acc1 = __dp4a(w_cur.x & 0x0F0F0F0Fu, sx[256], acc1);
            w_cur = w_nxt;
        }
    }
    if (k4 == 0) {
        const int mr = b64 * 64 + r64;
        if (mr < wqkv_n_out) {
            const int32_t sd0 = int32_t(acc0 - (xsu0 << 3) + (2048u << 10));
            const int32_t sd1 = int32_t(acc1 - (xsu1 << 3) + (2048u << 10));
            const float v0 = float(sd0);
            const float v1 = float(sd1);
            if (mr < conv_dim) {
                const float* wc = conv_w + size_t(mr) * 4u;
                float* st = past + size_t(mr) * 3u;
                const float s0 = st[0], s1 = st[1], s2 = st[2];
                const float sum0 = fmaf(v0, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
                const float sum1 = fmaf(v1, wc[3], fmaf(v0, wc[2], fmaf(s2, wc[1], __fmul_rn(s1, wc[0]))));
                if (snap_past) {
                    if (snaps & 1u) {
                        float* dst0 = snap_past + size_t(mr) * 3u;
                        dst0[0] = s1; dst0[1] = s2; dst0[2] = v0;
                    }
                    if (snaps & 2u) {
                        const size_t off1 = size_t(__popc(snaps & 1u)) * snap_stride;
                        float* dst1 = snap_past + off1 + size_t(mr) * 3u;
                        dst1[0] = s2; dst1[1] = v0; dst1[2] = v1;
                    }
                }
                st[0] = s2; st[1] = v0; st[2] = v1;
                qkv_out[mr] = sum0;
                qkv_out[size_t(conv_dim) + size_t(mr)] = sum1;
            } else {
                qkv_gate_out[mr] = v0;
                qkv_gate_out[size_t(wqkv_n_out) + size_t(mr)] = v1;
            }
        }
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1) {
    constexpr int kSxWords = (R == 2) ? 512 : (R * 512);
    __shared__ uint32_t sx[kSxWords];
    if constexpr (R == 2) {
        exec_c64_fw256_tile_2048_r2_2pass(u4_0, b0, sc0, ws0, y0, no0, os0, int(blockIdx.x), rows, x, sx);
    } else {
        (void)b1; (void)sc1; (void)ws1; (void)y1; (void)no1; (void)nb1; (void)os1; (void)u4_1;
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed3_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2) {
    constexpr int kSxWords = (R == 2) ? 512 : (R * 512);
    __shared__ uint32_t sx[kSxWords];
    if constexpr (R == 2) {
        exec_c64_fw256_tile_2048_r2_2pass(u4_0, b0, sc0, ws0, y0, no0, os0, int(blockIdx.x), rows, x, sx);
    } else {
        (void)b1; (void)b2;
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed4_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
    constexpr int kSxWords = (R == 2) ? 512 : (R * 512);
    __shared__ uint32_t sx[kSxWords];
    if constexpr (R == 2) {
        exec_c64_fw256_tile_2048_r2_2pass(u4_0, b0, sc0, ws0, y0, no0, os0, int(blockIdx.x), rows, x, sx);
    } else {
        (void)b1; (void)b2; (void)b3;
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed5_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3,
                           const void* b4, size_t sc4, size_t ws4, float* y4, int no4, int nb4, float os4, bool u4_4) {
    constexpr int kSxWords = (R == 2) ? 512 : (R * 512);
    __shared__ uint32_t sx[kSxWords];
    if constexpr (R == 2) {
        exec_c64_fw256_tile_2048_r2_2pass(u4_0, b0, sc0, ws0, y0, no0, os0, int(blockIdx.x), rows, x, sx);
    } else {
        (void)b1; (void)b2; (void)b3; (void)b4;
    }
}

bool imma_mixed_u4u8_decode(const ImmaGrMatDesc* mats, float* const* ys, int count,
                            const float* x, int rows, void* stream) {
    auto launch_rN = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        imma_mixed2_u4u8_rN_kernel<R><<<1, 256, 0, stream>>>(x, rows, 0,0,0,0,0,0,0,true, 0,0,0,0,0,0,0,false);
        return true;
    };
    if (rows == 2) return launch_rN(std::integral_constant<int, 2>{});
    return launch_rN(std::integral_constant<int, 4>{});
}

bool imma_mixed2_gdn_conv_gates_r2(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream) {
    if (!wqkv.base || !ba.base || !x || !qkv_gate_out || !conv_w || !past || !qkv_out ||
        !dt || !a || !alpha_out || !beta_out) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if (ba_np != 64) return false;
    const int nb_wqkv = wqkv.n_out >> 6;
    const unsigned sn_p = snap_past ? snaps : 0u;
    imma_mixed2_gdn_conv_gates_r2_kernel<<<unsigned(1 + nb_wqkv), 256, 0, stream>>>(
        x, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
        wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
        qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
        (2 * k_heads + v_heads) * 128, v_heads, snap_past, snap_stride, sn_p);
    return true;
}
#endif
"""

_SYNTH_REPACK_HIP_STYLE_B = _SYNTH_REPACK_HIP_STYLE_A.replace(
    "const size_t off1 = size_t(__popc(snaps & 1u)) * snap_stride;",
    "const size_t off1 = (snaps & 1u) ? snap_stride : 0u;",
).replace(
    """template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_rN_kernel""",
    """__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_r2_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1) {
    __shared__ uint32_t sx[512];
    exec_c64_fw256_tile_2048_r2_2pass(u4_0, b0, sc0, ws0, y0, no0, os0, int(blockIdx.x), rows, x, sx);
    (void)b1; (void)sc1; (void)ws1; (void)y1; (void)no1; (void)nb1; (void)os1; (void)u4_1;
}
__global__ void __launch_bounds__(256, 4)
imma_mixed3_u4u8_r2_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0) {
    __shared__ uint32_t sx[512];
    exec_c64_fw256_tile_2048_r2_2pass(u4_0, b0, sc0, ws0, y0, no0, os0, int(blockIdx.x), rows, x, sx);
}
__global__ void __launch_bounds__(256, 4)
imma_mixed4_u4u8_r2_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0) {
    __shared__ uint32_t sx[512];
    exec_c64_fw256_tile_2048_r2_2pass(u4_0, b0, sc0, ws0, y0, no0, os0, int(blockIdx.x), rows, x, sx);
}
__global__ void __launch_bounds__(256, 4)
imma_mixed5_u4u8_r2_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0) {
    __shared__ uint32_t sx[512];
    exec_c64_fw256_tile_2048_r2_2pass(u4_0, b0, sc0, ws0, y0, no0, os0, int(blockIdx.x), rows, x, sx);
}
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_mixed2_u4u8_rN_kernel""",
).replace(
    "if (rows == 2) return launch_rN(std::integral_constant<int, 2>{});",
    "if (rows == 2) { imma_mixed2_u4u8_r2_kernel<<<1, 256, 0, stream>>>(x, rows, 0,0,0,0,0,0,0,true, 0,0,0,0,0,0,0,false); return true; }",
)

_SYNTH_SEAMS_CPP = """
#if defined(__MUSA_BUILD__)
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_r1(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept { return false; }

extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_r2(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_EPILOGUE");
        return !v || v[0] != '0';
    }();
    if (!enabled || !wqkv_gate_p || !ba_p || !x) return false;
    if (wqkv_n_in != 2048 || ba_n_in != 2048) return false;
    if (gm::tp2_lookup_dense(wqkv_gate_p) || gm::tp2_lookup_dense(ba_p)) return false;
    const gm::ImmaU4DenseMeta* u4_wqkv = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const gm::ImmaU8Meta* u8_ba = gm::imma_lookup_u8(ba_p);
    if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;
    return gm::imma_mixed2_gdn_conv_gates_r2(
        d_wqkv, d_ba, x, qkv_gate_out, conv_w, past, qkv_out,
        dt, a, alpha_out, beta_out, k_heads, v_heads,
        snap_past, snap_stride, snaps, stream);
}
#endif
"""

_SYNTH_GDN_HPP = """
#if defined(__MUSA_BUILD__)
void leap_q4_gdn_raw_fp16_state_only_r1(
    const float* qkv_gate, const float* qkv_tmp, const float* alpha_tmp, const float* beta_tmp,
    float* state_fp16, const float* o_norm, float* out, void* out_xq,
    int s_dim, int v_heads, int k_heads, float eps, void* stream,
    float* snap_state, std::size_t stride, unsigned snaps, bool output_sigmoid);
void leap_q4_gdn_raw_fp16_state_only_rN(
    const float* qkv_gate, const float* qkv_tmp, const float* alpha_tmp, const float* beta_tmp,
    float* state_fp16, const float* o_norm, float* out, void* out_xq,
    int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
    float* snap_state, std::size_t stride, unsigned snaps, bool output_sigmoid);
#endif
"""

_SYNTH_GDN_HIP = """
#if defined(__MUSA_BUILD__)
void leap_q4_gdn_raw_fp16_state_only_rN(
    const float* qkv_gate, const float* qkv_tmp, const float* alpha_tmp, const float* beta_tmp,
    float* state_fp16, const float* o_norm, float* out, void* out_xq,
    int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
    float* snap_state, std::size_t stride, unsigned snaps, bool output_sigmoid) {
    require_arg(rows > 0, "rows must be positive");
    const int conv_dim = (2 * k_heads + v_heads) * kHeadDim;
    const std::size_t qg_stride = std::size_t(conv_dim + v_heads * kHeadDim);
    const unsigned sn_s = snap_state ? snaps : 0u;
    const hipStream_t st = as_stream(stream);
    const SeqBatch empty_seqs{};
    leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true><<<v_heads, 512, 0, st>>>(
        qkv_tmp, alpha_tmp, beta_tmp, state_fp16, empty_seqs, out, qkv_gate + conv_dim, qg_stride,
        o_norm, out_xq, k_heads, v_heads, rows, eps, output_sigmoid, snap_state, stride, sn_s);
}
void leap_q4_gdn_raw_fp16_state_only_r1(
    const float* qkv_gate, const float* qkv_tmp, const float* alpha_tmp, const float* beta_tmp,
    float* state_fp16, const float* o_norm, float* out, void* out_xq,
    int s_dim, int v_heads, int k_heads, float eps, void* stream,
    float* snap_state, std::size_t stride, unsigned snaps, bool output_sigmoid) {
    leap_q4_gdn_raw_fp16_state_only_rN(qkv_gate, qkv_tmp, alpha_tmp, beta_tmp, state_fp16,
        o_norm, out, out_xq, s_dim, v_heads, k_heads, 1, eps, stream, snap_state, stride, snaps, output_sigmoid);
}
#endif
"""

_SYNTH_SEAMS_QWEN4 = """
#include <leapquant/gdn_leap_gpu.hpp>
#if defined(__MUSA_BUILD__)
#include <dlfcn.h>
extern "C" __attribute__((weak)) bool herd_imma_gdn_mixed2_conv_gates_r1(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_gdn_mixed2_conv_gates_r2(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept;
#endif
void hook() {
    if (!e->rows_of_ && b.wqkv_gate.p && b.beta_alpha.p && e->s_dim_ == 128 && n < 16) {
#if defined(__MUSA_BUILD__)
        if (raw_fp16 && (n == 1 || n == 2) && musa_gdn_fuse_conv_epilogue_enabled() &&
            herd::leapquant::leap_q4_gdn_raw_fp16_conv_epilogue_allowed()) {
            auto fn1 = dlsym(RTLD_DEFAULT, "herd_imma_gdn_mixed2_conv_gates_r1");
            auto fn2 = dlsym(RTLD_DEFAULT, "herd_imma_gdn_mixed2_conv_gates_r2");
            bool fused_ok = (n == 1) ? herd_imma_gdn_mixed2_conv_gates_r1(...) : herd_imma_gdn_mixed2_conv_gates_r2(...);
            if (fused_ok) {
                herd::leapquant::leap_q4_gdn_raw_fp16_state_only_rN(
                    e->qkv_gate_, e->qkv_, e->alpha_, e->beta_,
                    b.s, o_norm, e->gated_, raw_wo_q8,
                    e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,
                    nullptr, e->rec_n_, e->snap_bits_, true);
                e->lin(b.wo, e->gated_, e->ao_, n, raw_wo_q8);
                return;
            }
        }
#endif
        if (!e->lin_mixed(ws, ys, 2, n)) {}
        herd::leapquant::leap_q4_gdn_raw_fp16_decode_fused(...);
    }
}
"""


@dataclass(frozen=True)
class MutationSpec:
    name: str
    target: str  # "repack_hip", "repack_hpp", "seams_cpp", "gdn_hpp", "gdn_hip", "seams_qwen4"
    old: str
    new: str
    expected_tag: str


META_QA_MUTATIONS: tuple[MutationSpec, ...] = (
    MutationSpec(
        "M01_r2_sx_1024_cliff",
        "repack_hip",
        "__shared__ uint32_t sx[512];",
        "__shared__ uint32_t sx[1024];",
        "R1-SMEM",
    ),
    MutationSpec(
        "M02_snap_past_hardcoded_stride",
        "repack_hip",
        "const size_t off1 = size_t(__popc(snaps & 1u)) * snap_stride;\n                        float* dst1 = snap_past + off1 + size_t(mr) * 3u;",
        "float* dst1 = snap_past + snap_stride + size_t(mr) * 3u;",
        "R1-SNAP-PAST-POPC",
    ),
    MutationSpec(
        "M03_dead_atomic_in_r2",
        "repack_hip",
        "const int b64 = blk - 1;",
        "if (false) atomicAdd((unsigned int*)0, 1u);\n    const int b64 = blk - 1;",
        "R1-ATOMIC-FORBIDDEN",
    ),
    MutationSpec(
        "M04_barrier_slc_in_r2",
        "repack_hip",
        "const int b64 = blk - 1;",
        "__musa_barrier_slc();\n    const int b64 = blk - 1;",
        "R1-CROSS-CTA-BARRIER",
    ),
    MutationSpec(
        "M05_lmem_local_array_in_r2",
        "repack_hip",
        "const int b64 = blk - 1;",
        "float tmp_lmem[4];\n    const int b64 = blk - 1;",
        "R1-LMEM",
    ),
    MutationSpec(
        "M06_missing_prefetch_tail_guard",
        "repack_hip",
        "if (kt + 1 < kt_end) w_nxt = wp[size_t(kt + 1) * 256u];",
        "w_nxt = wp[size_t(kt + 1) * 256u];",
        "PREFETCH-TAIL-GUARD",
    ),
    MutationSpec(
        "M07_missing_musa_guard",
        "repack_hip",
        "#if defined(__MUSA_BUILD__)",
        "#if 1",
        "R1-MUSA-GUARD",
    ),
    MutationSpec(
        "M08_mixed4_r2_still_4kb_smem",
        "repack_hip",
        """imma_mixed4_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
    constexpr int kSxWords = (R == 2) ? 512 : (R * 512);
    __shared__ uint32_t sx[kSxWords];""",
        """imma_mixed4_u4u8_rN_kernel(const float* __restrict__ x, int rows,
                           const void* b0, size_t sc0, size_t ws0, float* y0, int no0, int nb0, float os0, bool u4_0,
                           const void* b1, size_t sc1, size_t ws1, float* y1, int no1, int nb1, float os1, bool u4_1,
                           const void* b2, size_t sc2, size_t ws2, float* y2, int no2, int nb2, float os2, bool u4_2,
                           const void* b3, size_t sc3, size_t ws3, float* y3, int no3, int nb3, float os3, bool u4_3) {
    __shared__ uint32_t sx[R * 512];""",
        "R2-SMEM-OVER-3KB-M4",
    ),
    MutationSpec(
        "M09_r4_dispatch_dropped",
        "repack_hip",
        "return launch_rN(std::integral_constant<int, 4>{});",
        "return false;",
        "R2-R4-REGRESSION",
    ),
    MutationSpec(
        "M10_export_env_gate_removed",
        "seams_cpp",
        'std::getenv("HERD_MUSA_GDN_FUSE_CONV_EPILOGUE")',
        '"1"',
        "R3-EXPORT-ENV-GATE",
    ),
    MutationSpec(
        "M11_cross_tu_abi_drift",
        "seams_cpp",
        "float* snap_past, std::size_t snap_stride, unsigned snaps,\n    void* stream) noexcept {\n    static const bool enabled",
        "float* snap_past, int snap_stride, unsigned snaps,\n    void* stream) noexcept {\n    static const bool enabled",
        "R3-ABI-PARAMS",
    ),
    MutationSpec(
        "M12_state_only_hardcoded_rows1",
        "gdn_hip",
        "k_heads, v_heads, rows, eps, output_sigmoid",
        "k_heads, v_heads, 1, eps, output_sigmoid",
        "R4-STATE-ONLY-RN-HARDCODED-1",
    ),
    MutationSpec(
        "M13_cross_module_include",
        "seams_qwen4",
        "#include <leapquant/gdn_leap_gpu.hpp>",
        '#include <leapquant/gdn_leap_gpu.hpp>\n#include "imma_repack.hpp"',
        "R4-CROSS-MODULE-INCLUDE",
    ),
    MutationSpec(
        "M14_overwide_n_le_4_gate",
        "seams_qwen4",
        "if (raw_fp16 && (n == 1 || n == 2) && musa_gdn_fuse_conv_epilogue_enabled()",
        "if (raw_fp16 && n <= 4 && musa_gdn_fuse_conv_epilogue_enabled()",
        "R4-GATE-OVERWIDE",
    ),
    MutationSpec(
        "M15_missing_war_syncthreads",
        "repack_hip",
        "if (half == 1) __syncthreads();",
        "/* removed WAR sync */",
        "2PASS-WAR-SYNC",
    ),
    MutationSpec(
        "M16_half_k_bias_1024",
        "repack_hip",
        "2048u << 10",
        "1024u << 10",
        "HALF-K-BIAS-BUG",
    ),
    MutationSpec(
        "M17_past_final_state_r1_copypaste",
        "repack_hip",
        "st[0] = s2; st[1] = v0; st[2] = v1;",
        "st[0] = s1; st[1] = s2; st[2] = v0;",
        "R1-PAST-FINAL-STATE",
    ),
    MutationSpec(
        "M18_caller_hardcoded_rows1",
        "seams_qwen4",
        "e->s_dim_, e->v_heads_, e->k_heads_, n, e->rms_eps_, e->st_,",
        "e->s_dim_, e->v_heads_, e->k_heads_, 1, e->rms_eps_, e->st_,",
        "R4-CALLER-ROWS-ARG",
    ),
)


def run_meta_qa_self_check() -> list[str]:
    errs: list[str] = []
    # 1. Both legitimate C++ design styles MUST pass with 0 FP
    for style_name, hip_src in (("StyleA_rN_constexpr", _SYNTH_REPACK_HIP_STYLE_A), ("StyleB_dedicated_r2", _SYNTH_REPACK_HIP_STYLE_B)):
        got = run_full_source_audit(
            hip_src, _SYNTH_REPACK_HPP, _SYNTH_SEAMS_CPP, _SYNTH_GDN_HPP, _SYNTH_GDN_HIP, _SYNTH_SEAMS_QWEN4
        )
        if got:
            errs.append(f"META-FP[{style_name}]: golden reference failed with {got}")

    # 2. All 14 single-point mutations MUST be caught with expected tag (0 FN)
    base_map = {
        "repack_hip": _SYNTH_REPACK_HIP_STYLE_A,
        "repack_hpp": _SYNTH_REPACK_HPP,
        "seams_cpp": _SYNTH_SEAMS_CPP,
        "gdn_hpp": _SYNTH_GDN_HPP,
        "gdn_hip": _SYNTH_GDN_HIP,
        "seams_qwen4": _SYNTH_SEAMS_QWEN4,
    }
    for mut in META_QA_MUTATIONS:
        cur = dict(base_map)
        src = cur[mut.target]
        if mut.old not in src:
            errs.append(f"META-BAD-SPEC[{mut.name}]: target snippet not found in {mut.target}")
            continue
        cur[mut.target] = src.replace(mut.old, mut.new)
        got = run_full_source_audit(
            cur["repack_hip"], cur["repack_hpp"], cur["seams_cpp"],
            cur["gdn_hpp"], cur["gdn_hip"], cur["seams_qwen4"],
        )
        if not any(mut.expected_tag in e for e in got):
            errs.append(f"META-FN[{mut.name}]: expected tag `{mut.expected_tag}`, got {got}")

    return errs


# =============================================================================
# Pytest & Standalone Runner Entrypoints
# =============================================================================

def test_cct_2pass_khalf_and_r2_gdn_0ulp_parity() -> None:
    errs = run_cct_numerical_oracle()
    assert not errs, "\n".join(errs)


def test_adversarial_counterexamples_falsify_shortcuts() -> None:
    errs = run_behavioral_counterexamples()
    assert not errs, "\n".join(errs)


def test_meta_qa_zero_fp_zero_fn() -> None:
    errs = run_meta_qa_self_check()
    assert not errs, "\n".join(errs)


def test_live_repo_m4b_contract_audit() -> None:
    errs = run_full_source_audit(
        IMMA_REPACK_HIP.read_text(encoding="utf-8"),
        IMMA_REPACK_HPP.read_text(encoding="utf-8"),
        GROUPED_SEAMS_CPP.read_text(encoding="utf-8"),
        GDN_LEAP_GPU_HPP.read_text(encoding="utf-8"),
        GDN_LEAP_HIP.read_text(encoding="utf-8"),
        LEAP_SEAMS_QWEN4_CPP.read_text(encoding="utf-8"),
    )
    assert not errs, "Live repo M4-B contract failures:\n  - " + "\n  - ".join(errs)


def main() -> int:
    oracle_errs = run_cct_numerical_oracle()
    if oracle_errs:
        print("FAIL: CCT 0-ULP oracle:", file=sys.stderr)
        for e in oracle_errs:
            print("  -", e, file=sys.stderr)
        return 1
    print(f"PASS: CCT 0-ULP oracle ({len(TWO_PASS_CCT_TABLE)} 2-pass K-half + {len(GDN_R2_CCT_TABLE)} 2-step GDN R2 rows)")

    ce_errs = run_behavioral_counterexamples()
    if ce_errs:
        print("FAIL: Behavioral counterexamples:", file=sys.stderr)
        for e in ce_errs:
            print("  -", e, file=sys.stderr)
        return 1
    print("PASS: 7/7 adversarial behavioral counterexamples falsified")

    meta_errs = run_meta_qa_self_check()
    if meta_errs:
        print("FAIL: Meta-QA self-check:", file=sys.stderr)
        for e in meta_errs:
            print("  -", e, file=sys.stderr)
        return 1
    print(f"PASS: Meta-QA self-check (2 golden styles 0 FP, {len(META_QA_MUTATIONS)}/{len(META_QA_MUTATIONS)} mutations killed)")

    live_errs = run_full_source_audit(
        IMMA_REPACK_HIP.read_text(encoding="utf-8"),
        IMMA_REPACK_HPP.read_text(encoding="utf-8"),
        GROUPED_SEAMS_CPP.read_text(encoding="utf-8"),
        GDN_LEAP_GPU_HPP.read_text(encoding="utf-8"),
        GDN_LEAP_HIP.read_text(encoding="utf-8"),
        LEAP_SEAMS_QWEN4_CPP.read_text(encoding="utf-8"),
    )
    print("\n=== Wave M4 Slice B (O-07-r2 + imma_mixed*_r2 <= 3 KiB SMEM) Live Repo Contract Audit ===")
    if live_errs:
        for e in live_errs:
            print("  [RED]", e)
        print(f"\nSUMMARY: RED ({len(live_errs)} contract failure(s))")
        return 1
    print("SUMMARY: GREEN (R1..R4 all passing)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
