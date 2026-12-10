#!/usr/bin/env python3
"""Wave L4C Adversarial TDD RED Suite: MUSA 64/128-CTA Low-VGPR Split-V GDN Kernels.

Targets:
  - features/leapquant-v3/src/gdn_leap.hip
      * `leap_q4_gdn_fp16_splitv_musa_kernel` (16T/row, 1xuint4, V_SPLITS in {1,2,4})
      * `leap_q4_gdn_fp16_splitv_mega_musa_kernel` (fused conv4+L2+gates+Split-V, no s_ps0/1/2)
      * `musa_gdn_split_ws` per-device [0..7] workspace + capture fail-closed + prewarm
      * `HERD_MUSA_GDN_SPLIT_V` (modes 0..4) & `HERD_MUSA_GDN_SPLIT_MEGA` toggles
  - features/leapquant-v3/src/seams_qwen4.cpp
      * `recurrent(const Qwen4* e)` wraps `leap_gdn_raw_fp16_prewarm_barrier` in `DeviceGuard(e->device_)`

Ordered Requirements (N = 10, Constrained Combinatorial Testing + Table-Driven Signatures):
  R1  Legacy Preservation & Legacy Regex Safety:
      - `leap_q4_gdn_raw_fp16_head32_512_musa_kernel` (<<<v_heads, 512>>>) intact
      - `leap_q4_gdn_raw_fp16_mega_head32_512_musa_kernel` (<<<v_heads, 512>>>) intact
      - `HERD_MUSA_GDN_MEGA_FUSED` remains default OFF
      - New kernels MUST be named `leap_q4_gdn_fp16_splitv_musa_kernel` &
        `leap_q4_gdn_fp16_splitv_mega_musa_kernel` and MUST NOT match legacy regex
        `\\w*raw_fp16\\w*kernel\\w*` (which forces <<<v_heads, 512>>> in wave_k test).
  R2  Env Toggles, `seqs.n >= 2` Zero-Atomic Dispatch, & Strict `__MUSA_BUILD__` Isolation:
      - `HERD_MUSA_GDN_SPLIT_V` supports modes 0..4 (0=off, 1=32x512 S=1, 2=64x512 S=2,
        3=128x256 S=4, 4=128x512 S=4); `HERD_MUSA_GDN_SPLIT_MEGA` controls fused splitv_mega.
      - `leap_q4_gdn_raw_fp16_step_seqs_fused` uses V_SPLITS=1, USE_SEQS=true (zero atomics).
      - Zero leakage of splitv symbols or env vars outside `#if defined(__MUSA_BUILD__)`.
  R3  16T/row 1xuint4 Architecture, 0-LMEM Zero Local Arrays, No s_ps Bloat, tid==0 SFU,
      and `WRITE_Q8` / `HAS_SNAP` Template Specializations:
      - 16T/row (`& 15`, `shfl_xor` 1/2/4/8) + vectorized `__half2`/`half2`/`uint4`.
      - Statement-level 0-local-array check (catches `__shared__ float a[4]; float bad[4];`).
      - `splitv_mega` forbids `s_ps0`/`s_ps1`/`s_ps2`/`orig_ps*` SMEM bloat and computes
        `dc`/`sh` gate SFUs under `tid == 0` only (no 512x SFU repetition).
      - Both kernels specialize `WRITE_Q8` and `HAS_SNAP` (supporting null out_q8/snap).
  R4  Head-Mapping Invariant, Deterministic Conv4 FMA, & Fixed o_norm Reduction Tree:
      - `hk = h % k_heads` (forbid `h / 2` or `h >> 1`).
      - `splitv_mega` uses `fmaf(v, w3, fmaf(s2, w2, fmaf(s1, w1, __fmul_rn(s0, w0))))`.
      - Fixed o_norm reduction tree `(p0+p1)+(p2+p3)` / `p0+p1` (forbid float `atomicAdd`).
  R5  mp_21 Spin-Free Last-Arriver Protocol, Volatile L1 Bypass, 64B Alignment, Graph Reset:
      - FORBID `__threadfence()` (4.85x slower on mp_21) and ANY spin-wait loop.
      - EVERY `__musa_barrier_slc()` MUST be lexically guarded inside `tid == 0`
        (outside `tid == 0` causes +516 us/layer catastrophe on mp_21).
      - Cross-CTA reads of `o_scratch` and `part_sq` MUST use `volatile` pointer reads.
      - `arrived` and `qk_bar` MUST be 64B-aligned (`alignas(64)` or `* 16` / `<< 4` stride)
        and reset to `0` by the last arriver before `__musa_barrier_slc()` (Graph idempotent).
  R6  Per-Device [0..7] Workspace, Stream-Capture Fail-Closed, & Multi-GPU DeviceGuard Prewarm:
      - `musa_gdn_split_ws` indexed by `dev in [0..7]` via `cudaGetDevice`/`hipGetDevice`.
      - Fail-closed returns `nullptr` when `leap_gdn_stream_is_capturing(...)` is true and unallocated.
      - `leap_gdn_raw_fp16_prewarm_barrier` prewarms split workspace as well.
      - `seams_qwen4.cpp` `recurrent()` wraps prewarm call in `DeviceGuard(e->device_)` (or equivalent
        device switch + restore) so multi-GPU dev=0/1 are both prewarmed at load time.
  R7  Constrained Combinatorial Testing (CCT) Numerical & Concurrency Model Checker:
      - Table-driven meaningful subsets of V_SPLITS {1,2,4} x rows {1,2,4} x CTA schedules
        (asc, desc, head-interleaved, sub-interleaved, pair-reverse, seeded random permutations)
        x snap_bits x null snap pointers x WRITE_Q8 x output_sigmoid x 3 Graph replays + keep(k).
      - Proves 0-ULP schedule invariance, 0-ULP splitv vs splitv_mega exactness, 0-ULP
        V_SPLITS=1/2/4 exactness under fixed 32-row binary reduction tree, exact snap_past/past
        for multi-row windows, and counter==0 post-condition after every replay round.
  R8  Explicit Adversarial Counterexample Proofs (>= 6):
      - CE1 WAR race (early peer overwrites past[q/k] before sibling reads)
      - CE2 Overwrite past[q/k] before snap_past replay
      - CE3 Missing arrived/qk_bar reset corrupting Graph replay #2
      - CE4 Wrong head map `hk = h // 2`
      - CE5 Order-dependent float atomicAdd for o_norm vs fixed binary tree
      - CE6 Non-deterministic conv4 FMA reassociation
  R9  Meta-QA Golden Snapshot Check: 0 False Positives (0 FP) on faithful implementation.
  R10 Meta-QA Negative Source Mutations: 20 targeted single-point mutations, ALL caught
      with exact expected error tags (0 False Negatives, 0 FN).
"""
from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import sys
from dataclasses import dataclass
from typing import Callable

ROOT = pathlib.Path(__file__).resolve().parents[3]
GDN_HIP = ROOT / "features/leapquant-v3/src/gdn_leap.hip"
SEAMS_Q4 = ROOT / "features/leapquant-v3/src/seams_qwen4.cpp"

SPLITV_KERN = "leap_q4_gdn_fp16_splitv_musa_kernel"
SPLITV_MEGA_KERN = "leap_q4_gdn_fp16_splitv_mega_musa_kernel"
LEGACY_HEAD32_KERN = "leap_q4_gdn_raw_fp16_head32_512_musa_kernel"
LEGACY_MEGA_KERN = "leap_q4_gdn_raw_fp16_mega_head32_512_musa_kernel"
LEGACY_RAW_FP16_REGEX = re.compile(
    r"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?(\w*raw_fp16\w*kernel\w*)\s*\(",
    flags=re.I,
)


# ============================================================================
# 1. Exact IEEE-754 FP32 / binary16 / FMA Primitives (stdlib only)
# ============================================================================
_ST_F = struct.Struct("<f")
_ST_I = struct.Struct("<I")
_ST_E = struct.Struct("<e")
_ST_H = struct.Struct("<H")
_PACK_F = _ST_F.pack
_UNPACK_F = _ST_F.unpack
_UNPACK_I = _ST_I.unpack
_PACK_E = _ST_E.pack
_UNPACK_E = _ST_E.unpack
_PACK_H = _ST_H.pack
_UNPACK_H = _ST_H.unpack
_F16_LUT: tuple[float, ...] = tuple(_UNPACK_E(_PACK_H(i))[0] for i in range(65536))
_HAS_FMA = hasattr(math, "fma")
_MATH_FMA = getattr(math, "fma", None)


def f32(x: float) -> float:
    return _UNPACK_F(_PACK_F(float(x)))[0]


def f32_bits(x: float) -> int:
    return _UNPACK_I(_PACK_F(float(x)))[0]


def fmul_rn(a: float, b: float) -> float:
    return _UNPACK_F(_PACK_F(_UNPACK_F(_PACK_F(a))[0] * _UNPACK_F(_PACK_F(b))[0]))[0]


def fmaf32(a: float, b: float, c: float) -> float:
    if _HAS_FMA:
        return _UNPACK_F(_PACK_F(_MATH_FMA(a, b, c)))[0]
    return _UNPACK_F(_PACK_F(a * b + c))[0]


def f16_bits(x: float) -> int:
    if x != x:
        return 0x7E00
    if x > 65504.0:
        x = 65504.0
    elif x < -65504.0:
        x = -65504.0
    return _UNPACK_H(_PACK_E(x))[0]


def bits_to_f16(b: int) -> float:
    return _F16_LUT[b & 0xFFFF]


def dev_sigmoid(x: float) -> float:
    fx = f32(x)
    if fx >= 0.0:
        e = math.exp(-fx)
        return f32(1.0 / (1.0 + e))
    e = math.exp(fx)
    return f32(e / (1.0 + e))


def dev_silu(x: float) -> float:
    return f32(f32(x) * dev_sigmoid(x))


def dev_output_gate(z: float, output_sigmoid: bool) -> float:
    s = dev_sigmoid(z)
    return s if output_sigmoid else f32(f32(z) * s)


def gdn_alpha_gate(raw_a: float, dt_h: float, a_h: float) -> float:
    g = f32(f32(raw_a) + f32(dt_h))
    sp = g if g > 20.0 else f32(math.log(1.0 + math.exp(g)))
    return f32(math.exp(f32(sp * f32(a_h))))


def conv4_fma_det(
    s0: float, s1: float, s2: float, v: float, w0: float, w1: float, w2: float, w3: float
) -> float:
    """Exact deterministic order: fmaf(v, w3, fmaf(s2, w2, fmaf(s1, w1, __fmul_rn(s0, w0))))."""
    acc = fmul_rn(s0, w0)
    acc = fmaf32(s1, w1, acc)
    acc = fmaf32(s2, w2, acc)
    return fmaf32(v, w3, acc)


def conv4_fma_bad_reassoc(
    s0: float, s1: float, s2: float, v: float, w0: float, w1: float, w2: float, w3: float
) -> float:
    """BUGGY reassociated conv4 sum (used only in CE6)."""
    lo = f32(fmul_rn(s0, w0) + fmul_rn(s1, w1))
    hi = f32(fmul_rn(s2, w2) + fmul_rn(v, w3))
    return f32(lo + hi)


def popcount(x: int) -> int:
    return bin(x & 0xFFFFFFFF).count("1")


def snap_slot_index(snaps: int, row: int) -> int | None:
    if row < 32 and ((snaps >> row) & 1):
        return popcount(snaps & ((1 << row) - 1))
    return None


def quantize_q8_1_block(vals32: list[float]) -> tuple[int, int, list[int]]:
    assert len(vals32) == 32
    amax = max(abs(v) for v in vals32)
    s_sum = 0.0
    for v in vals32:
        s_sum = f32(s_sum + v)
    d = f32(min(amax / 127.0, 65504.0))
    if amax == 0.0:
        qs = [0] * 32
    else:
        qs = []
        for v in vals32:
            q = int(math.floor(v / d + 0.5)) if v >= 0.0 else -int(math.floor(-v / d + 0.5))
            qs.append(max(-127, min(127, q)))
    return f16_bits(d), f16_bits(max(-65504.0, min(65504.0, s_sum))), qs


def reduce_tree_16(vals: list[float]) -> float:
    """Exact 16-lane shfl_xor(1,2,4,8) binary tree reduction matching 16T/row GDN."""
    assert len(vals) == 16
    a = [f32(vals[2 * i] + vals[2 * i + 1]) for i in range(8)]
    b = [f32(a[2 * i] + a[2 * i + 1]) for i in range(4)]
    c = [f32(b[2 * i] + b[2 * i + 1]) for i in range(2)]
    return f32(c[0] + c[1])


def reduce_chunk_sq(o_vec: list[float], start: int, count: int) -> float:
    """Fixed binary sub-chunk sum of squares (matches V_SPLITS=1/2/4 identically)."""
    unit = len(o_vec) // 4
    assert unit > 0 and count % unit == 0
    chunks = []
    for c0 in range(start, start + count, unit):
        s = 0.0
        for d in range(c0, c0 + unit):
            s = f32(s + f32(o_vec[d] * o_vec[d]))
        chunks.append(s)
    while len(chunks) > 1:
        chunks = [f32(chunks[2 * i] + chunks[2 * i + 1]) for i in range(len(chunks) // 2)]
    return chunks[0]


def raw_fp16_row_16t(
    q: list[float],
    k: list[float],
    v_r: float,
    dc: float,
    sh: float,
    state_row_bits: list[int],
) -> tuple[float, list[int]]:
    """Exact 16T/row 1xuint4 recurrence (supports s_dim=128 exact & compact s_dim=32)."""
    s_dim = len(q)
    assert s_dim % 16 == 0 and len(state_row_bits) == s_dim
    epl = s_dim // 16
    lut = _F16_LUT
    lane_pred = [0.0] * 16
    for g in range(16):
        k_off = g * epl
        p = f32(f32(lut[state_row_bits[k_off]] * dc) * k[k_off])
        for j in range(1, epl):
            fk = f32(lut[state_row_bits[k_off + j]] * dc)
            p = fmaf32(fk, k[k_off + j], p)
        lane_pred[g] = p
    pred = reduce_tree_16(lane_pred)
    delta = f32(f32(v_r - pred) * sh)

    new_bits = [0] * s_dim
    lane_o = [0.0] * 16
    for g in range(16):
        k_off = g * epl
        acc = 0.0
        for j in range(epl):
            idx = k_off + j
            nv = fmaf32(delta, k[idx], f32(lut[state_row_bits[idx]] * dc))
            acc = fmaf32(nv, q[idx], acc)
            new_bits[idx] = f16_bits(nv)
        lane_o[g] = acc
    return reduce_tree_16(lane_o), new_bits


def raw_fp16_row_4t_legacy(
    q: list[float],
    k: list[float],
    v_r: float,
    dc: float,
    sh: float,
    state_row_bits: list[int],
) -> tuple[float, list[int]]:
    """Legacy 4T/row 4xuint4 recurrence (head32_512 baseline for cross-check)."""
    s_dim = len(q)
    assert s_dim == 128
    gp_list = [0.0] * 4
    for g in range(4):
        gp = 0.0
        for blk in range(g, 16, 4):
            k_off = blk * 8
            p = f32(f32(bits_to_f16(state_row_bits[k_off]) * dc) * k[k_off])
            for j in range(1, 8):
                fk = f32(bits_to_f16(state_row_bits[k_off + j]) * dc)
                p = fmaf32(fk, k[k_off + j], p)
            gp = f32(gp + p)
        gp_list[g] = gp
    pred = f32(f32(gp_list[0] + gp_list[1]) + f32(gp_list[2] + gp_list[3]))
    delta = f32(f32(v_r - pred) * sh)

    new_bits = [0] * 128
    go_list = [0.0] * 4
    for g in range(4):
        go = 0.0
        for blk in range(g, 16, 4):
            k_off = blk * 8
            for j in range(8):
                idx = k_off + j
                nv = fmaf32(delta, k[idx], f32(bits_to_f16(state_row_bits[idx]) * dc))
                go = fmaf32(nv, q[idx], go)
                new_bits[idx] = f16_bits(nv)
        go_list[g] = go
    return f32(f32(go_list[0] + go_list[1]) + f32(go_list[2] + go_list[3])), new_bits


# ============================================================================
# 2. Synthetic GDN Fixture & Two-Kernel / Split-V / Split-V-Mega Simulators
# ============================================================================
@dataclass
class GdnFixture:
    k_heads: int
    v_heads: int
    s_dim: int
    rows: int
    eps: float
    output_sigmoid: bool
    snaps: int
    has_snap_past: bool
    has_snap_state: bool
    write_q8: bool
    # Inputs:
    qkv_gate: list[list[float]]   # [rows][conv_dim + v_heads*s_dim] (q | k | v | z)
    beta_alpha: list[list[float]]  # [rows][2 * v_heads] (beta | raw_alpha)
    conv_w: list[list[float]]     # [conv_dim][4]
    dt: list[float]               # [v_heads]
    a_param: list[float]          # [v_heads]
    o_norm: list[float]           # [s_dim]
    init_past: list[list[float]]  # [conv_dim][3]
    init_state: list[list[int]]   # [v_heads][s_dim * s_dim] (FP16 bits)


@dataclass
class GdnSimResult:
    out: list[list[float]]
    q8: list[list[tuple[int, int, list[int]]]]
    past: list[list[float]]
    state_bits: list[list[int]]
    snap_past: dict[int, list[list[float]]]
    snap_state: dict[int, list[list[int]]]
    arrived_after: list[int]
    qk_bar_after: list[int]


def make_fixture(
    seed: int,
    k_heads: int = 4,
    v_heads: int = 8,
    rows: int = 2,
    snaps: int = 0b11,
    has_snap_past: bool = True,
    has_snap_state: bool = True,
    write_q8: bool = True,
    output_sigmoid: bool = False,
    s_dim: int = 32,
) -> GdnFixture:
    """Deterministic fixture (s_dim=32 for fast exhaustive CCT; s_dim=128 for full-dim check)."""
    rng = random.Random(seed)
    assert s_dim % 32 == 0
    qk_dim = k_heads * s_dim
    v_dim = v_heads * s_dim
    conv_dim = 2 * qk_dim + v_dim

    def rvec(n: int, scale: float = 0.35) -> list[float]:
        return [f32(rng.uniform(-scale, scale)) for _ in range(n)]

    qkv_gate = [rvec(conv_dim + v_dim, 0.4) for _ in range(rows)]
    beta_alpha = [rvec(2 * v_heads, 0.6) for _ in range(rows)]
    conv_w = [rvec(4, 0.5) for _ in range(conv_dim)]
    dt = rvec(v_heads, 0.3)
    a_param = [f32(-rng.uniform(0.05, 0.45)) for _ in range(v_heads)]
    o_norm = [f32(rng.uniform(0.5, 1.5)) for _ in range(s_dim)]
    init_past = [rvec(3, 0.35) for _ in range(conv_dim)]
    init_state = [
        [f16_bits(rng.uniform(-0.25, 0.25)) for _ in range(s_dim * s_dim)]
        for _ in range(v_heads)
    ]
    return GdnFixture(
        k_heads=k_heads,
        v_heads=v_heads,
        s_dim=s_dim,
        rows=rows,
        eps=f32(1e-6),
        output_sigmoid=output_sigmoid,
        snaps=snaps,
        has_snap_past=has_snap_past,
        has_snap_state=has_snap_state,
        write_q8=write_q8,
        qkv_gate=qkv_gate,
        beta_alpha=beta_alpha,
        conv_w=conv_w,
        dt=dt,
        a_param=a_param,
        o_norm=o_norm,
        init_past=init_past,
        init_state=init_state,
    )


def _l2_normalize_128(vec: list[float], eps: float, scale: float = 1.0) -> list[float]:
    ss = 0.0
    for x in vec:
        ss = f32(ss + f32(x * x))
    inv = f32(scale / math.sqrt(f32(ss + eps)))
    return [f32(x * inv) for x in vec]


def run_conv_l2_gates_oracle(
    fx: GdnFixture,
    past_inout: list[list[float]],
    conv_fn: Callable = conv4_fma_det,
) -> tuple[
    list[list[list[float]]],  # q_out[t][hk][128]
    list[list[list[float]]],  # k_out[t][hk][128]
    list[list[list[float]]],  # v_out[t][h][128]
    list[list[float]],        # alpha[t][h]
    list[list[float]],        # beta[t][h]
    dict[int, list[list[float]]],  # snap_past[slot][conv_dim][3]
]:
    """Reference conv4 + SiLU + Q/K L2 norm + alpha/beta gates matching upstream."""
    s_dim = fx.s_dim
    qk_dim = fx.k_heads * s_dim
    v_dim = fx.v_heads * s_dim
    conv_dim = 2 * qk_dim + v_dim
    inv_sqrt_d = f32(1.0 / math.sqrt(float(s_dim)))

    q_all: list[list[list[float]]] = []
    k_all: list[list[list[float]]] = []
    v_all: list[list[list[float]]] = []
    alpha_all: list[list[float]] = []
    beta_all: list[list[float]] = []
    snap_past: dict[int, list[list[float]]] = {}

    for t in range(fx.rows):
        row_conv = [0.0] * conv_dim
        for c in range(conv_dim):
            s0, s1, s2 = past_inout[c]
            val = fx.qkv_gate[t][c]
            w0, w1, w2, w3 = fx.conv_w[c]
            conv_v = conv_fn(s0, s1, s2, val, w0, w1, w2, w3)
            row_conv[c] = dev_silu(conv_v)
            past_inout[c] = [s1, s2, val]

        slot = snap_slot_index(fx.snaps, t)
        if slot is not None and fx.has_snap_past:
            snap_past[slot] = [list(row) for row in past_inout]

        q_t = []
        k_t = []
        for hk in range(fx.k_heads):
            q_raw = row_conv[hk * s_dim : (hk + 1) * s_dim]
            k_raw = row_conv[qk_dim + hk * s_dim : qk_dim + (hk + 1) * s_dim]
            q_t.append(_l2_normalize_128(q_raw, fx.eps, inv_sqrt_d))
            k_t.append(_l2_normalize_128(k_raw, fx.eps, 1.0))
        v_t = [
            row_conv[2 * qk_dim + h * s_dim : 2 * qk_dim + (h + 1) * s_dim]
            for h in range(fx.v_heads)
        ]
        q_all.append(q_t)
        k_all.append(k_t)
        v_all.append(v_t)

        b_t = [dev_sigmoid(fx.beta_alpha[t][h]) for h in range(fx.v_heads)]
        a_t = [
            gdn_alpha_gate(fx.beta_alpha[t][fx.v_heads + h], fx.dt[h], fx.a_param[h])
            for h in range(fx.v_heads)
        ]
        beta_all.append(b_t)
        alpha_all.append(a_t)

    return q_all, k_all, v_all, alpha_all, beta_all, snap_past


def run_two_kernel_splitv_sim(
    fx: GdnFixture,
    v_splits: int,
    cta_schedule: list[tuple[int, int]],
    *,
    past_state: list[list[float]] | None = None,
    fp16_state: list[list[int]] | None = None,
    arrived_state: list[int] | None = None,
    use_legacy_4t: bool = False,
    bug_wrong_head_map: bool = False,
    bug_no_counter_reset: bool = False,
    bug_atomic_order_sq: bool = False,
    conv_fn: Callable = conv4_fma_det,
) -> GdnSimResult:
    """Two-kernel model: conv_l2_gates followed by Split-V GDN kernel with arbitrary CTA order."""
    assert v_splits in (1, 2, 4)
    s_dim = fx.s_dim
    rows_per_sub = s_dim // v_splits
    qk_dim = fx.k_heads * s_dim
    v_dim = fx.v_heads * s_dim
    conv_dim = 2 * qk_dim + v_dim

    past = [list(r) for r in (past_state if past_state is not None else fx.init_past)]
    state = [list(r) for r in (fp16_state if fp16_state is not None else fx.init_state)]
    arrived = list(arrived_state) if arrived_state is not None else [0] * fx.v_heads

    q_all, k_all, v_all, alpha_all, beta_all, snap_past = run_conv_l2_gates_oracle(
        fx, past, conv_fn=conv_fn
    )

    o_scratch = [
        [[0.0] * s_dim for _ in range(fx.v_heads)] for _ in range(fx.rows)
    ]
    part_sq = [
        [[0.0] * v_splits for _ in range(fx.v_heads)] for _ in range(fx.rows)
    ]
    atomic_sq = [[0.0] * fx.v_heads for _ in range(fx.rows)]
    out = [[0.0] * v_dim for _ in range(fx.rows)]
    q8: list[list[tuple[int, int, list[int]]]] = [
        [(0, 0, [0] * 32) for _ in range(fx.v_heads * (s_dim // 32))] for _ in range(fx.rows)
    ]
    snap_state: dict[int, list[list[int]]] = {}
    for t in range(fx.rows):
        slot = snap_slot_index(fx.snaps, t)
        if slot is not None and fx.has_snap_state:
            snap_state[slot] = [[0] * (s_dim * s_dim) for _ in range(fx.v_heads)]

    row_kernel = raw_fp16_row_4t_legacy if use_legacy_4t else raw_fp16_row_16t

    for h, sub_v in cta_schedule:
        hk = (h // 2) % fx.k_heads if bug_wrong_head_map else (h % fx.k_heads)
        r0 = sub_v * rows_per_sub
        r1 = r0 + rows_per_sub
        for t in range(fx.rows):
            q_h = q_all[t][hk]
            k_h = k_all[t][hk]
            v_h = v_all[t][h]
            dc = alpha_all[t][h]
            sh = beta_all[t][h]
            for r in range(r0, r1):
                o_val, new_row = row_kernel(
                    q_h, k_h, v_h[r], dc, sh, state[h][r * s_dim : (r + 1) * s_dim]
                )
                state[h][r * s_dim : (r + 1) * s_dim] = new_row
                o_scratch[t][h][r] = o_val
            slot = snap_slot_index(fx.snaps, t)
            if slot is not None and fx.has_snap_state:
                snap_state[slot][h][r0 * s_dim : r1 * s_dim] = list(
                    state[h][r0 * s_dim : r1 * s_dim]
                )
            sub_sq = reduce_chunk_sq(o_scratch[t][h], r0, rows_per_sub)
            part_sq[t][h][sub_v] = sub_sq
            atomic_sq[t][h] = f32(atomic_sq[t][h] + sub_sq)

        # Last-arriver barrier for head h
        if v_splits == 1:
            is_last = True
        else:
            prev = arrived[h]
            arrived[h] = prev + 1
            is_last = prev == v_splits - 1

        if is_last:
            for t in range(fx.rows):
                if bug_atomic_order_sq:
                    ss = atomic_sq[t][h]
                elif v_splits == 1:
                    ss = part_sq[t][h][0]
                elif v_splits == 2:
                    ss = f32(part_sq[t][h][0] + part_sq[t][h][1])
                else:
                    ss = f32(
                        f32(part_sq[t][h][0] + part_sq[t][h][1])
                        + f32(part_sq[t][h][2] + part_sq[t][h][3])
                    )
                inv = f32(1.0 / math.sqrt(f32(ss / float(s_dim)) + fx.eps))
                z_base = conv_dim + h * s_dim
                out_h = [
                    f32(
                        f32(f32(o_scratch[t][h][d] * inv) * fx.o_norm[d])
                        * dev_output_gate(fx.qkv_gate[t][z_base + d], fx.output_sigmoid)
                    )
                    for d in range(s_dim)
                ]
                out[t][h * s_dim : (h + 1) * s_dim] = out_h
                if fx.write_q8:
                    for b in range(s_dim // 32):
                        q8[t][h * (s_dim // 32) + b] = quantize_q8_1_block(
                            out_h[b * 32 : (b + 1) * 32]
                        )
            if v_splits > 1 and not bug_no_counter_reset:
                arrived[h] = 0

    return GdnSimResult(
        out=out,
        q8=q8 if fx.write_q8 else [],
        past=past,
        state_bits=state,
        snap_past=snap_past,
        snap_state=snap_state,
        arrived_after=arrived,
        qk_bar_after=[0] * fx.k_heads,
    )


def run_splitv_mega_sim(
    fx: GdnFixture,
    v_splits: int,
    cta_schedule: list[tuple[int, int]],
    *,
    past_state: list[list[float]] | None = None,
    fp16_state: list[list[int]] | None = None,
    arrived_state: list[int] | None = None,
    qk_bar_state: list[int] | None = None,
    bug_war_early_overwrite_qk: bool = False,
    bug_overwrite_past_before_snap: bool = False,
    bug_no_counter_reset: bool = False,
    bug_wrong_head_map: bool = False,
    bug_atomic_order_sq: bool = False,
    conv_fn: Callable = conv4_fma_det,
) -> GdnSimResult:
    """Faithful Split-V-Mega concurrency simulator (0 s_ps SMEM, read-only past[q/k] until qk last-arriver)."""
    assert v_splits in (1, 2, 4)
    s_dim = fx.s_dim
    rows_per_sub = s_dim // v_splits
    qk_dim = fx.k_heads * s_dim
    v_dim = fx.v_heads * s_dim
    conv_dim = 2 * qk_dim + v_dim
    inv_sqrt_d = f32(1.0 / math.sqrt(float(s_dim)))
    peers_per_hk = fx.v_heads // fx.k_heads
    assert fx.v_heads % fx.k_heads == 0

    past = [list(r) for r in (past_state if past_state is not None else fx.init_past)]
    state = [list(r) for r in (fp16_state if fp16_state is not None else fx.init_state)]
    arrived = list(arrived_state) if arrived_state is not None else [0] * fx.v_heads
    qk_bar = list(qk_bar_state) if qk_bar_state is not None else [0] * fx.k_heads

    o_scratch = [
        [[0.0] * s_dim for _ in range(fx.v_heads)] for _ in range(fx.rows)
    ]
    part_sq = [
        [[0.0] * v_splits for _ in range(fx.v_heads)] for _ in range(fx.rows)
    ]
    atomic_sq = [[0.0] * fx.v_heads for _ in range(fx.rows)]
    out = [[0.0] * v_dim for _ in range(fx.rows)]
    q8: list[list[tuple[int, int, list[int]]]] = [
        [(0, 0, [0] * 32) for _ in range(fx.v_heads * (s_dim // 32))] for _ in range(fx.rows)
    ]
    snap_past: dict[int, list[list[float]]] = {}
    snap_state: dict[int, list[list[int]]] = {}
    for t in range(fx.rows):
        slot = snap_slot_index(fx.snaps, t)
        if slot is not None:
            if fx.has_snap_past:
                snap_past[slot] = [[0.0, 0.0, 0.0] for _ in range(conv_dim)]
            if fx.has_snap_state:
                snap_state[slot] = [[0] * (s_dim * s_dim) for _ in range(fx.v_heads)]

    for h, sub_v in cta_schedule:
        hk = (h // 2) % fx.k_heads if bug_wrong_head_map else (h % fx.k_heads)
        r0 = sub_v * rows_per_sub
        r1 = r0 + rows_per_sub

        # Read-only load of initial past[q/k] and exclusive slice of past[v] into local shift registers
        q_shift = [list(past[hk * s_dim + d]) for d in range(s_dim)]
        k_shift = [list(past[qk_dim + hk * s_dim + d]) for d in range(s_dim)]
        v_shift = [list(past[2 * qk_dim + h * s_dim + d]) for d in range(r0, r1)]

        for t in range(fx.rows):
            # Phase 1: Conv4 + SiLU + L2 norm for Q, K, and exclusive V[r0..r1)
            q_raw = [0.0] * s_dim
            k_raw = [0.0] * s_dim
            for d in range(s_dim):
                cq = hk * s_dim + d
                val_q = fx.qkv_gate[t][cq]
                q_raw[d] = dev_silu(
                    conv_fn(q_shift[d][0], q_shift[d][1], q_shift[d][2], val_q, *fx.conv_w[cq])
                )
                q_shift[d] = [q_shift[d][1], q_shift[d][2], val_q]

                ck = qk_dim + hk * s_dim + d
                val_k = fx.qkv_gate[t][ck]
                k_raw[d] = dev_silu(
                    conv_fn(k_shift[d][0], k_shift[d][1], k_shift[d][2], val_k, *fx.conv_w[ck])
                )
                k_shift[d] = [k_shift[d][1], k_shift[d][2], val_k]

            q_h = _l2_normalize_128(q_raw, fx.eps, inv_sqrt_d)
            k_h = _l2_normalize_128(k_raw, fx.eps, 1.0)

            v_slice = [0.0] * rows_per_sub
            for i in range(rows_per_sub):
                d = r0 + i
                cv = 2 * qk_dim + h * s_dim + d
                val_v = fx.qkv_gate[t][cv]
                v_slice[i] = dev_silu(
                    conv_fn(v_shift[i][0], v_shift[i][1], v_shift[i][2], val_v, *fx.conv_w[cv])
                )
                v_shift[i] = [v_shift[i][1], v_shift[i][2], val_v]

            # Exclusive V channels can be snapped directly at every step t
            slot = snap_slot_index(fx.snaps, t)
            if slot is not None and fx.has_snap_past:
                for i in range(rows_per_sub):
                    cv = 2 * qk_dim + h * s_dim + r0 + i
                    snap_past[slot][cv] = list(v_shift[i])

            # Single-thread (tid == 0) SFU gates dc & sh
            sh = dev_sigmoid(fx.beta_alpha[t][h])
            dc = gdn_alpha_gate(fx.beta_alpha[t][fx.v_heads + h], fx.dt[h], fx.a_param[h])

            # Phase 2: 16T/row 1xuint4 recurrence on rows [r0..r1)
            for i in range(rows_per_sub):
                r = r0 + i
                o_val, new_row = raw_fp16_row_16t(
                    q_h, k_h, v_slice[i], dc, sh, state[h][r * s_dim : (r + 1) * s_dim]
                )
                state[h][r * s_dim : (r + 1) * s_dim] = new_row
                o_scratch[t][h][r] = o_val

            if slot is not None and fx.has_snap_state:
                snap_state[slot][h][r0 * s_dim : r1 * s_dim] = list(
                    state[h][r0 * s_dim : r1 * s_dim]
                )

            sub_sq = reduce_chunk_sq(o_scratch[t][h], r0, rows_per_sub)
            part_sq[t][h][sub_v] = sub_sq
            atomic_sq[t][h] = f32(atomic_sq[t][h] + sub_sq)

        # Exclusive past[v] writeback (no peer contention)
        for i in range(rows_per_sub):
            cv = 2 * qk_dim + h * s_dim + r0 + i
            past[cv] = list(v_shift[i])

        # BUG injection (CE1): early peer overwrites shared past[q/k] before peers finish reading!
        if bug_war_early_overwrite_qk:
            for d in range(s_dim):
                past[hk * s_dim + d] = list(q_shift[d])
                past[qk_dim + hk * s_dim + d] = list(k_shift[d])

        # Phase 3a: Per-head V_SPLITS Last-Arriver -> o_norm + output_gate + optional Q8
        if v_splits == 1:
            is_head_last = True
        else:
            prev_h = arrived[h]
            arrived[h] = prev_h + 1
            is_head_last = prev_h == v_splits - 1

        if is_head_last:
            for t in range(fx.rows):
                if bug_atomic_order_sq:
                    ss = atomic_sq[t][h]
                elif v_splits == 1:
                    ss = part_sq[t][h][0]
                elif v_splits == 2:
                    ss = f32(part_sq[t][h][0] + part_sq[t][h][1])
                else:
                    ss = f32(
                        f32(part_sq[t][h][0] + part_sq[t][h][1])
                        + f32(part_sq[t][h][2] + part_sq[t][h][3])
                    )
                inv = f32(1.0 / math.sqrt(f32(ss / float(s_dim)) + fx.eps))
                z_base = conv_dim + h * s_dim
                out_h = [
                    f32(
                        f32(f32(o_scratch[t][h][d] * inv) * fx.o_norm[d])
                        * dev_output_gate(fx.qkv_gate[t][z_base + d], fx.output_sigmoid)
                    )
                    for d in range(s_dim)
                ]
                out[t][h * s_dim : (h + 1) * s_dim] = out_h
                if fx.write_q8:
                    for b in range(s_dim // 32):
                        q8[t][h * (s_dim // 32) + b] = quantize_q8_1_block(
                            out_h[b * 32 : (b + 1) * 32]
                        )
            if v_splits > 1 and not bug_no_counter_reset:
                arrived[h] = 0

            # Phase 3b: Per-hk Q/K Last-Arriver (triggered only by each head's last sub-CTA!)
            if peers_per_hk == 1:
                is_qk_last = True
            else:
                prev_qk = qk_bar[hk]
                qk_bar[hk] = prev_qk + 1
                is_qk_last = prev_qk == peers_per_hk - 1

            if is_qk_last:
                # Re-read unmodified past[q/k] from hot SLC, replay snap_past[q/k] FIRST, then commit past[q/k]!
                if bug_overwrite_past_before_snap:
                    # BUG (CE2): overwrite past[q/k] before snap_past replay!
                    for d in range(s_dim):
                        past[hk * s_dim + d] = list(q_shift[d])
                        past[qk_dim + hk * s_dim + d] = list(k_shift[d])
                q_rep = [list(past[hk * s_dim + d]) for d in range(s_dim)]
                k_rep = [list(past[qk_dim + hk * s_dim + d]) for d in range(s_dim)]
                for t in range(fx.rows):
                    slot = snap_slot_index(fx.snaps, t)
                    for d in range(s_dim):
                        cq = hk * s_dim + d
                        ck = qk_dim + hk * s_dim + d
                        q_rep[d] = [q_rep[d][1], q_rep[d][2], fx.qkv_gate[t][cq]]
                        k_rep[d] = [k_rep[d][1], k_rep[d][2], fx.qkv_gate[t][ck]]
                        if slot is not None and fx.has_snap_past:
                            snap_past[slot][cq] = list(q_rep[d])
                            snap_past[slot][ck] = list(k_rep[d])
                if not bug_overwrite_past_before_snap:
                    for d in range(s_dim):
                        past[hk * s_dim + d] = list(q_rep[d])
                        past[qk_dim + hk * s_dim + d] = list(k_rep[d])
                if peers_per_hk > 1 and not bug_no_counter_reset:
                    qk_bar[hk] = 0

    return GdnSimResult(
        out=out,
        q8=q8 if fx.write_q8 else [],
        past=past,
        state_bits=state,
        snap_past=snap_past,
        snap_state=snap_state,
        arrived_after=arrived,
        qk_bar_after=qk_bar,
    )


def build_cta_schedule(v_heads: int, v_splits: int, kind: str) -> list[tuple[int, int]]:
    ctas = [(h, s) for h in range(v_heads) for s in range(v_splits)]
    if kind == "asc":
        return ctas
    if kind == "desc":
        return list(reversed(ctas))
    if kind == "sub_interleaved":
        return [(h, s) for s in range(v_splits) for h in range(v_heads)]
    if kind == "head_interleaved":
        evens = [(h, s) for h in range(0, v_heads, 2) for s in range(v_splits)]
        odds = [(h, s) for h in range(1, v_heads, 2) for s in range(v_splits)]
        return odds + evens
    if kind == "pair_reverse":
        half = v_heads // 2
        hi = [(h, s) for h in range(half, v_heads) for s in reversed(range(v_splits))]
        lo = [(h, s) for h in range(0, half) for s in range(v_splits)]
        return hi + lo
    if kind.startswith("rand_"):
        rng = random.Random(int(kind.split("_")[1]))
        out = list(ctas)
        rng.shuffle(out)
        return out
    raise ValueError(f"Unknown schedule kind: {kind}")


def assert_bit_exact_result(a: GdnSimResult, b: GdnSimResult, ctx: str) -> None:
    assert len(a.out) == len(b.out), f"{ctx}: out row count mismatch"
    for t in range(len(a.out)):
        for i, (va, vb) in enumerate(zip(a.out[t], b.out[t])):
            assert f32_bits(va) == f32_bits(vb), (
                f"{ctx}: out[{t}][{i}] bit mismatch {va!r} (0x{f32_bits(va):08x}) "
                f"!= {vb!r} (0x{f32_bits(vb):08x})"
            )
    assert a.q8 == b.q8, f"{ctx}: out_q8 mismatch"
    assert len(a.past) == len(b.past), f"{ctx}: past dim mismatch"
    for c in range(len(a.past)):
        for k in range(3):
            assert f32_bits(a.past[c][k]) == f32_bits(b.past[c][k]), (
                f"{ctx}: past[{c}][{k}] bit mismatch"
            )
    assert a.state_bits == b.state_bits, f"{ctx}: state_fp16 bits mismatch"
    assert set(a.snap_past.keys()) == set(b.snap_past.keys()), f"{ctx}: snap_past slot keys mismatch"
    for slot in a.snap_past:
        for c in range(len(a.snap_past[slot])):
            for k in range(3):
                assert f32_bits(a.snap_past[slot][c][k]) == f32_bits(b.snap_past[slot][c][k]), (
                    f"{ctx}: snap_past[{slot}][{c}][{k}] bit mismatch"
                )
    assert a.snap_state == b.snap_state, f"{ctx}: snap_state mismatch"


# ============================================================================
# 3. C++/HIP Preprocessor & Lexical Contract Auditing Engine
# ============================================================================
def strip_comments(src: str) -> str:
    """Remove // and /* */ comments while preserving line count and string literals."""
    out: list[str] = []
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
                if c == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if c == quote:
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


def strip_comments_and_strings(src: str) -> str:
    """Remove comments and string/char literal bodies (keeping quotes) for safe lexical parsing."""
    no_cmt = strip_comments(src)
    out: list[str] = []
    i = 0
    n = len(no_cmt)
    while i < n:
        ch = no_cmt[i]
        if ch == '"' or ch == "'":
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = no_cmt[i]
                if c == "\\" and i + 1 < n:
                    i += 2
                    continue
                if c == "\n":
                    out.append("\n")
                i += 1
                if c == quote:
                    out.append(quote)
                    break
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def slice_by_musa_macro(src: str, musa_defined: bool) -> str:
    """Evaluate `#if*` blocks tracking `__MUSA_BUILD__` while keeping unknown macros active."""
    lines = strip_comments(src).splitlines()
    # Stack entries: (branch_active, any_branch_taken, is_musa_guard)
    stack: list[tuple[bool, bool, bool]] = []
    out: list[str] = []

    def eval_musa_cond(expr: str) -> bool | None:
        e = expr.strip()
        if re.fullmatch(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__", e):
            return musa_defined
        if re.fullmatch(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)|!\s*defined\s+__MUSA_BUILD__", e):
            return not musa_defined
        if "__MUSA_BUILD__" in e:
            if re.search(r"!\s*defined\s*\(?\s*__MUSA_BUILD__", e):
                return not musa_defined
            if re.search(r"defined\s*\(?\s*__MUSA_BUILD__", e):
                return musa_defined
        return None

    for line in lines:
        s = line.strip()
        if s.startswith("#"):
            m_ifdef = re.match(r"#\s*ifdef\s+(\w+)", s)
            m_ifndef = re.match(r"#\s*ifndef\s+(\w+)", s)
            m_if = re.match(r"#\s*if\b(.*)", s)
            m_elif = re.match(r"#\s*elif\b(.*)", s)
            m_else = re.match(r"#\s*else\b", s)
            m_endif = re.match(r"#\s*endif\b", s)
            parent_on = all(st[0] for st in stack)
            if m_ifdef:
                if m_ifdef.group(1) == "__MUSA_BUILD__":
                    act = parent_on and musa_defined
                    stack.append((act, musa_defined, True))
                else:
                    stack.append((parent_on, True, False))
                continue
            if m_ifndef:
                if m_ifndef.group(1) == "__MUSA_BUILD__":
                    act = parent_on and (not musa_defined)
                    stack.append((act, not musa_defined, True))
                else:
                    stack.append((parent_on, True, False))
                continue
            if m_if:
                val = eval_musa_cond(m_if.group(1))
                if val is not None:
                    stack.append((parent_on and val, val, True))
                else:
                    stack.append((parent_on, True, False))
                continue
            if m_elif and stack:
                _, taken, is_m = stack.pop()
                parent_on = all(st[0] for st in stack)
                val = eval_musa_cond(m_elif.group(1))
                if is_m or val is not None:
                    v = True if val is None else val
                    act = parent_on and (not taken) and v
                    stack.append((act, taken or v, True))
                else:
                    stack.append((parent_on, True, False))
                continue
            if m_else and stack:
                _, taken, is_m = stack.pop()
                parent_on = all(st[0] for st in stack)
                if is_m:
                    stack.append((parent_on and (not taken), True, True))
                else:
                    stack.append((parent_on, True, False))
                continue
            if m_endif and stack:
                stack.pop()
                continue
        if all(st[0] for st in stack):
            out.append(line)
    return "\n".join(out)


def extract_function_body(code: str, pattern: str) -> str | None:
    """Locate function/kernel definition matching `pattern` (ending at `(`) and return `{...}` body."""
    cleaned = strip_comments_and_strings(code)
    for m in re.finditer(pattern, cleaned):
        # Walk balanced (...) parameter list
        i = m.end() - 1
        assert cleaned[i] == "("
        depth = 0
        n = len(cleaned)
        while i < n:
            if cleaned[i] == "(":
                depth += 1
            elif cleaned[i] == ")":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        # Skip trailing qualifiers (noexcept, const, -> ret, etc.) until `{` or `;`
        while i < n and cleaned[i] not in "{;":
            i += 1
        if i >= n or cleaned[i] == ";":
            continue  # Forward declaration, keep searching for definition
        start = i
        bdepth = 0
        while i < n:
            if cleaned[i] == "{":
                bdepth += 1
            elif cleaned[i] == "}":
                bdepth -= 1
                if bdepth == 0:
                    return cleaned[start : i + 1]
            i += 1
    return None


def extract_kernel_header_and_body(code: str, kname: str) -> tuple[str, str] | None:
    """Return (template_plus_signature, brace_body) for __global__ kernel `kname`."""
    cleaned = strip_comments_and_strings(code)
    pat = re.compile(
        rf"(?:template\s*<[^>]+>\s*)?__global__\s+void\s+"
        rf"(?:__launch_bounds__\s*\([^)]*\)\s*)?{re.escape(kname)}\s*\(",
        flags=re.S,
    )
    m = pat.search(cleaned)
    if not m:
        return None
    # Walk parameter list
    i = m.end() - 1
    depth = 0
    n = len(cleaned)
    while i < n:
        if cleaned[i] == "(":
            depth += 1
        elif cleaned[i] == ")":
            depth -= 1
            if depth == 0:
                i += 1
                break
        i += 1
    sig = cleaned[m.start() : i]
    while i < n and cleaned[i] not in "{;":
        i += 1
    if i >= n or cleaned[i] != "{":
        return None
    start = i
    bdepth = 0
    while i < n:
        if cleaned[i] == "{":
            bdepth += 1
        elif cleaned[i] == "}":
            bdepth -= 1
            if bdepth == 0:
                return sig, cleaned[start : i + 1]
        i += 1
    return None


def find_local_stack_arrays(body: str) -> list[str]:
    """Statement-level local stack array audit (catches `__shared__ float ok[4]; float bad[4];`)."""
    # Split body into semicolon-delimited statements while ignoring semicolons inside `(...)`
    stmts: list[str] = []
    cur: list[str] = []
    pdepth = 0
    for ch in body:
        if ch == "(":
            pdepth += 1
            cur.append(ch)
        elif ch == ")":
            pdepth = max(0, pdepth - 1)
            cur.append(ch)
        elif ch in "{}" and pdepth == 0:
            if cur:
                stmts.append("".join(cur))
                cur = []
        elif ch == ";" and pdepth == 0:
            stmts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur:
        stmts.append("".join(cur))

    scalar_types = (
        r"(?:float|double|int|unsigned|short|char|bool|half|__half|__half2|half2|"
        r"uint8_t|int8_t|uint16_t|int16_t|uint32_t|int32_t|uint64_t|int64_t|"
        r"size_t|uint4|int4|float2|float4|ushort2)"
    )
    arr_decl_re = re.compile(
        rf"^(?:(?:const|volatile|alignas\s*\([^)]*\)|unsigned|signed|long)\s+)*"
        rf"{scalar_types}\s+(\w+)\s*\[\s*[^\]]+\s*\]"
    )
    bad: list[str] = []
    for raw in stmts:
        s = raw.strip()
        if not s:
            continue
        # Strip leading control labels like `else`
        s = re.sub(r"^(?:else\s+)+", "", s).strip()
        if re.search(r"\b(?:__shared__|static|constexpr|extern|typedef|using)\b", s):
            continue
        if arr_decl_re.search(s):
            bad.append(s)
    return bad


def _cond_guards_tid0(cond: str, tid0_vars: set[str]) -> bool:
    """True iff condition constrains execution strictly to thread 0 (tid==0 / threadIdx.x==0)."""
    # Must NOT use top-level `||` that could widen beyond thread 0
    if "||" in cond:
        return False
    if re.search(r"\b(?:tid|threadIdx\.x)\s*==\s*0u?\b|\b0u?\s*==\s*(?:tid|threadIdx\.x)\b", cond):
        return True
    for v in tid0_vars:
        if re.search(rf"\b{re.escape(v)}\b", cond) and not re.search(rf"!\s*{re.escape(v)}\b", cond):
            return True
    return False


def find_unguarded_slc_barriers(body: str) -> list[str]:
    """Verify EVERY `__musa_barrier_slc()` in `body` executes strictly inside a `tid == 0` guard."""
    # Detect alias booleans like `const bool is_t0 = (tid == 0);` or `bool last_t0 = (tid == 0 && ...);`
    tid0_vars: set[str] = set()
    for m in re.finditer(
        r"\b(?:const\s+)?bool\s+(\w+)\s*=\s*([^;]+);",
        body,
    ):
        vname, rhs = m.group(1), m.group(2)
        if "||" not in rhs and re.search(
            r"\b(?:tid|threadIdx\.x)\s*==\s*0u?\b|\b0u?\s*==\s*(?:tid|threadIdx\.x)\b", rhs
        ):
            tid0_vars.add(vname)

    # Walk tokens tracking `{}` block stack and whether each block is `tid == 0` guarded
    # Also recognize single-statement `if (tid == 0) __musa_barrier_slc();` and early-return
    # `if (tid != 0) return;` within the current block!
    token_re = re.compile(
        r"__musa_barrier_slc\s*\([^)]*\)|\bif\b|\belse\b|\breturn\b|[{}();]|[A-Za-z_]\w*"
    )
    tokens = list(token_re.finditer(body))
    # Block stack: list of [is_tid0_guarded_from_header, early_return_tid_ne0_in_block]
    block_stack: list[list[bool]] = []
    pending_if_tid0: bool | None = None
    in_single_stmt_if_tid0 = False
    unguarded: list[str] = []

    idx = 0
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        text = tok.group(0)

        if text == "if":
            # Parse balanced `(...)` condition right after `if`
            if idx + 1 < n and tokens[idx + 1].group(0) == "(":
                pstart = tokens[idx + 1].start()
                pdepth = 0
                j = idx + 1
                while j < n:
                    if tokens[j].group(0) == "(":
                        pdepth += 1
                    elif tokens[j].group(0) == ")":
                        pdepth -= 1
                        if pdepth == 0:
                            break
                    j += 1
                pend = tokens[j].end() if j < n else len(body)
                cond = body[pstart + 1 : pend - 1]
                # Check early-return guard: `if (tid != 0) return;` or `if (tid > 0) return;`
                is_ne0 = bool(
                    "&&" not in cond
                    and re.search(
                        r"\b(?:tid|threadIdx\.x)\s*(?:!=|>)\s*0u?\b|\b0u?\s*(?:!=|<)\s*(?:tid|threadIdx\.x)\b",
                        cond,
                    )
                )
                if is_ne0 and j + 1 < n:
                    nxt = tokens[j + 1].group(0)
                    if nxt == "return" or (
                        nxt == "{" and j + 2 < n and tokens[j + 2].group(0) == "return"
                    ):
                        if block_stack:
                            block_stack[-1][1] = True
                is_t0 = _cond_guards_tid0(cond, tid0_vars)
                if j + 1 < n and tokens[j + 1].group(0) == "{":
                    pending_if_tid0 = is_t0
                else:
                    in_single_stmt_if_tid0 = is_t0
                idx = j + 1
                continue

        if text == "{":
            hdr = bool(pending_if_tid0)
            pending_if_tid0 = None
            in_single_stmt_if_tid0 = False
            block_stack.append([hdr, False])
            idx += 1
            continue

        if text == "}":
            if block_stack:
                block_stack.pop()
            pending_if_tid0 = None
            in_single_stmt_if_tid0 = False
            idx += 1
            continue

        if text == ";":
            in_single_stmt_if_tid0 = False
            idx += 1
            continue

        if text.startswith("__musa_barrier_slc"):
            guarded = in_single_stmt_if_tid0 or any(b[0] or b[1] for b in block_stack)
            if not guarded:
                pos = tok.start()
                ctx = body[max(0, pos - 60) : min(len(body), pos + 60)].replace("\n", " ")
                unguarded.append(ctx.strip())
            idx += 1
            continue

        idx += 1

    return unguarded


def find_ungated_sfu_gate_in_mega(body: str) -> bool:
    """Return True if `splitv_mega` computes `alpha`/`dc` (`expf`/`log1pf`) inside `tid == 0` guard."""
    # Check that `dc`/`sh` gate calculation (referencing dt/a_param/beta_alpha/alpha_gate)
    # happens inside a `tid == 0` block and is broadcast via `__shared__`.
    # Strategy: locate all `if (...tid == 0...) { ... }` blocks and see if gate expf/logf/sigmoid
    # + shared store (`s_dc` / `s_sh` / `s_alpha` / `s_beta` / `s_gate`) lives inside one,
    # AND ensure no top-level (all-thread) `gdn_alpha_gate` or `expf(... * a[` runs outside `tid == 0`.
    tid0_blocks: list[tuple[int, int, str]] = []
    for m in re.finditer(
        r"\bif\s*\(([^)]*(?:\btid\s*==\s*0u?|\b0u?\s*==\s*tid|\bthreadIdx\.x\s*==\s*0u?)[^)]*)\)\s*\{",
        body,
    ):
        if "||" in m.group(1):
            continue
        start = m.end() - 1
        i = start
        depth = 0
        while i < len(body):
            if body[i] == "{":
                depth += 1
            elif body[i] == "}":
                depth -= 1
                if depth == 0:
                    tid0_blocks.append((start, i + 1, body[start : i + 1]))
                    break
            i += 1

    has_tid0_gate = False
    for _, _, blk in tid0_blocks:
        if re.search(r"\b(?:expf|__expf|log1pf|logf|gdn_alpha_gate|dev_sigmoid)\b", blk) and re.search(
            r"\b(?:dt|a_param|\ba\[|beta_alpha|raw_a|s_dc|s_sh|s_alpha|s_beta|s_gate)\b", blk
        ):
            has_tid0_gate = True
            break
    if not has_tid0_gate:
        return False

    # Now blank out all `tid == 0` blocks and verify alpha/dc expf is NOT duplicated outside them!
    chars = list(body)
    for s, e, _ in tid0_blocks:
        for k in range(s, e):
            chars[k] = " "
    outside = "".join(chars)
    if re.search(r"\bgdn_alpha_gate\s*\(", outside):
        return False
    if re.search(r"\b(?:expf|__expf)\s*\([^;\n]*\b(?:a_h|a_param|a\[|sp\s*\*)\b", outside):
        return False
    if re.search(r"\b(?:log1pf|logf)\s*\([^;\n]*\b(?:dt|raw_a|beta_alpha)\b", outside):
        return False
    return True


# ============================================================================
# 4. Source Contract Auditor (R1..R6) returning structured tagged errors
# ============================================================================
def audit_source_contracts(gdn_hip_src: str, seams_q4_src: str) -> list[str]:
    """Return list of `[TAG] detail` violations. Empty list == ALL R1..R6 PASS."""
    errs: list[str] = []

    hip_musa = slice_by_musa_macro(gdn_hip_src, musa_defined=True)
    hip_non_musa = slice_by_musa_macro(gdn_hip_src, musa_defined=False)
    seams_musa = slice_by_musa_macro(seams_q4_src, musa_defined=True)
    seams_non_musa = slice_by_musa_macro(seams_q4_src, musa_defined=False)

    hip_musa_clean = strip_comments_and_strings(hip_musa)

    # ---- R1: Legacy Preservation & Legacy Regex Safety ----
    if LEGACY_HEAD32_KERN not in hip_musa:
        errs.append("[R1_LEGACY_HEAD32] missing legacy leap_q4_gdn_raw_fp16_head32_512_musa_kernel")
    elif not re.search(
        rf"{LEGACY_HEAD32_KERN}(?:<[^>]+>)?\s*<<<\s*(?:dim3\(\s*)?v_heads\b[^,]*,\s*512\b",
        hip_musa_clean,
    ):
        errs.append("[R1_LEGACY_HEAD32] legacy head32_512 launch must remain <<<v_heads, 512>>>")

    if LEGACY_MEGA_KERN not in hip_musa:
        errs.append("[R1_LEGACY_MEGA] missing legacy leap_q4_gdn_raw_fp16_mega_head32_512_musa_kernel")
    elif not re.search(
        rf"{LEGACY_MEGA_KERN}(?:<[^>]+>)?\s*<<<\s*(?:dim3\(\s*)?v_heads\b[^,]*,\s*512\b",
        hip_musa_clean,
    ):
        errs.append("[R1_LEGACY_MEGA] legacy mega_head32_512 launch must remain <<<v_heads, 512>>>")

    if "HERD_MUSA_GDN_MEGA_FUSED" not in hip_musa:
        errs.append("[R1_LEGACY_MEGA_ENV] missing HERD_MUSA_GDN_MEGA_FUSED")
    else:
        idx = hip_musa.index("HERD_MUSA_GDN_MEGA_FUSED")
        win = hip_musa[max(0, idx - 120) : idx + 360]
        if not re.search(
            r"return\s+v\s*&&\s*(?:v\s*\[0\]\s*==\s*'1'|std::strcmp\s*\(\s*v\s*,\s*\"1\"\s*\)\s*==\s*0)",
            win,
        ) or re.search(r"v\s*\[0\]\s*(?:==\s*'0'|!=\s*'0')|strcmp\s*\(\s*v\s*,\s*\"0\"\s*\)", win):
            errs.append("[R1_LEGACY_MEGA_DEFAULT_OFF] HERD_MUSA_GDN_MEGA_FUSED must stay default OFF")

    # Ensure NO new splitv kernel triggers legacy raw_fp16 regex!
    for m in LEGACY_RAW_FP16_REGEX.finditer(hip_musa_clean):
        kn = m.group(1)
        if "split" in kn.lower():
            errs.append(
                f"[R1_NAME_COLLISION_RAW_FP16] split kernel `{kn}` matches legacy `*raw_fp16*kernel*` regex!"
            )

    splitv_parsed = extract_kernel_header_and_body(hip_musa, SPLITV_KERN)
    mega_parsed = extract_kernel_header_and_body(hip_musa, SPLITV_MEGA_KERN)
    if splitv_parsed is None:
        errs.append(f"[R1_MISSING_SPLITV_KERN] missing __global__ `{SPLITV_KERN}` under __MUSA_BUILD__")
    if mega_parsed is None:
        errs.append(f"[R1_MISSING_SPLITV_MEGA_KERN] missing __global__ `{SPLITV_MEGA_KERN}` under __MUSA_BUILD__")

    # ---- R2: Env Toggles, seqs.n >= 2 Zero-Atomic Dispatch, & __MUSA_BUILD__ Isolation ----
    if '"HERD_MUSA_GDN_SPLIT_V"' not in hip_musa:
        errs.append("[R2_ENV_SPLIT_V] missing HERD_MUSA_GDN_SPLIT_V env toggle in MUSA slice")
    if '"HERD_MUSA_GDN_SPLIT_MEGA"' not in hip_musa:
        errs.append("[R2_ENV_SPLIT_MEGA] missing HERD_MUSA_GDN_SPLIT_MEGA env toggle in MUSA slice")

    # Verify modes 1..4 dispatch (S=1 32x512, S=2 64x512, S=4 128x256, S=4 128x512)
    # Accepts direct `kernel<...><<<..., 512/256>>>` OR templated launcher `<<<..., BLOCK_T>>>`
    # instantiated with both 512 and 256!
    if splitv_parsed is not None:
        direct_512 = bool(re.search(rf"{SPLITV_KERN}\s*<[^>]+>\s*<<<[^,]+,\s*512\b", hip_musa_clean))
        direct_256 = bool(re.search(rf"{SPLITV_KERN}\s*<[^>]+>\s*<<<[^,]+,\s*256\b", hip_musa_clean))
        tpl_launcher = bool(re.search(rf"{SPLITV_KERN}\s*<[^>]+>\s*<<<[^,]+,\s*BLOCK_T\b", hip_musa_clean))
        tpl_has_512 = bool(re.search(r"splitv\w*\s*<\s*[124]\s*,\s*512\b", hip_musa_clean))
        tpl_has_256 = bool(re.search(r"splitv\w*\s*<\s*4\s*,\s*256\b", hip_musa_clean))
        if not ((direct_512 and direct_256) or (tpl_launcher and tpl_has_512 and tpl_has_256)):
            errs.append(
                "[R2_DISPATCH_MODES] splitv must dispatch both 512T (modes 1/2/4) and 256T (mode 3)"
            )

    # Check step_seqs_fused uses V_SPLITS=1 and USE_SEQS=true (zero atomics) for multi-seq path
    seqs_body = extract_function_body(hip_musa, r"\bleap_q4_gdn_raw_fp16_step_seqs_fused\s*\(")
    if seqs_body is None:
        errs.append("[R2_SEQS_FN_MISSING] missing leap_q4_gdn_raw_fp16_step_seqs_fused in MUSA slice")
    else:
        seqs_calls = list(re.finditer(rf"{SPLITV_KERN}\s*<([^>]+)>\s*<<<", seqs_body))
        seqs_helper = bool(
            re.search(r"dispatch_musa_gdn_splitv\w*\s*<\s*1\s*,\s*512\s*,\s*true\b", seqs_body)
            or re.search(r"launch_musa_gdn_splitv\s*\([^;]*\btrue\b", seqs_body)
        )
        if not seqs_calls and not seqs_helper:
            errs.append("[R2_SEQS_ZERO_ATOMIC] step_seqs_fused does not dispatch splitv V_SPLITS=1 path")
        for cm in seqs_calls:
            targs = [a.strip() for a in cm.group(1).split(",")]
            # Expect V_SPLITS=1 and USE_SEQS=true (reject V_SPLITS in {2, 4})
            if not targs or targs[0] != "1" or "true" not in targs:
                errs.append(
                    f"[R2_SEQS_ZERO_ATOMIC] step_seqs_fused must launch splitv with V_SPLITS=1 & USE_SEQS=true, got <{cm.group(1)}>"
                )

    # Strict __MUSA_BUILD__ isolation (zero CUDA/HIP leakage)
    for sym in (SPLITV_KERN, SPLITV_MEGA_KERN, "HERD_MUSA_GDN_SPLIT_V", "HERD_MUSA_GDN_SPLIT_MEGA"):
        if sym in hip_non_musa:
            errs.append(f"[R2_MUSA_ISOLATION] `{sym}` leaked outside __MUSA_BUILD__ in gdn_leap.hip")
        if sym in seams_non_musa:
            errs.append(f"[R2_MUSA_ISOLATION] `{sym}` leaked outside __MUSA_BUILD__ in seams_qwen4.cpp")

    # ---- R3, R4, R5: Per-Kernel Audits ----
    for kname, parsed, is_mega in (
        (SPLITV_KERN, splitv_parsed, False),
        (SPLITV_MEGA_KERN, mega_parsed, True),
    ):
        if parsed is None:
            continue
        sig, body = parsed

        # R3a: Template specializations WRITE_Q8 & HAS_SNAP
        if "WRITE_Q8" not in sig or "HAS_SNAP" not in sig:
            errs.append(f"[R3_TEMPLATE_SPEC] {kname} must template-specialize WRITE_Q8 and HAS_SNAP")

        # R3b: 16T/row 1xuint4 + shfl_xor(1,2,4,8) + half2/uint4 (inline or via raw_fp16_dot8_decay/update8_dotq)
        has_fp16_vec = bool(
            re.search(r"__half2|half2|__half22float2|__float22half2_rn", body)
            or ("raw_fp16_dot8_decay" in body and "raw_fp16_update8_dotq" in body)
        )
        if not (
            re.search(r"&\s*15\b|%\s*16\b", body)
            and re.search(r"__shfl_xor_sync\s*\([^;]+,\s*8\b", body)
            and has_fp16_vec
            and "uint4" in body
        ):
            errs.append(f"[R3_16T_1XUINT4] {kname} must use 16T/row (&15, shfl_xor 8) + uint4/half2")

        # R3c: Statement-level 0 local stack arrays
        local_arrs = find_local_stack_arrays(body)
        if local_arrs:
            errs.append(f"[R3_ZERO_LOCAL_ARRAY] {kname} has forbidden local array(s): {local_arrs}")

        # R3d: splitv_mega specific — NO s_ps0/1/2 SMEM bloat, tid==0 SFU only
        if is_mega:
            if re.search(r"\b(?:s_ps[012]|orig_ps[012]|s_orig_ps)\b", body):
                errs.append(f"[R3_MEGA_NO_SPS_BLOAT] {kname} must NOT allocate s_ps0/1/2 or orig_ps*")
            if not find_ungated_sfu_gate_in_mega(body):
                errs.append(
                    f"[R3_MEGA_TID0_SFU] {kname} must compute dc/sh gate SFUs strictly inside tid==0 and broadcast"
                )

        # R4a: Head mapping hk = h % k_heads (FORBID h / 2 or h >> 1)
        if not re.search(r"\bhk\s*=\s*\w+\s*%\s*k_heads\b|\b\w+\s*%\s*k_heads\b", body):
            errs.append(f"[R4_HEAD_MAP] {kname} missing `hk = h % k_heads`")
        if re.search(r"\bhk\s*=\s*\w+\s*(?:/\s*2|>>\s*1)\b", body):
            errs.append(f"[R4_HEAD_MAP] {kname} uses forbidden `h / 2` or `h >> 1`")

        # R4b: splitv_mega deterministic conv4 FMA chain
        if is_mega:
            if not re.search(
                r"fmaf\s*\([^,]+,\s*[^,]+,\s*fmaf\s*\([^,]+,\s*[^,]+,\s*fmaf\s*\([^,]+,\s*[^,]+,\s*__fmul_rn\s*\(",
                body,
            ):
                errs.append(
                    f"[R4_CONV4_DET_FMA] {kname} missing deterministic fmaf(..., __fmul_rn(...)) conv4 chain"
                )

        # R4c: Forbid float atomicAdd for part_sq / o_norm reduction
        if re.search(r"atomicAdd\s*\(\s*&[^,]*part_sq|atomicAdd\s*\(\s*&[^,]*sq", body):
            errs.append(f"[R4_FIXED_ONORM_TREE] {kname} must NOT float-atomicAdd part_sq (use fixed tree)")

        # R5a: Forbid __threadfence (4.85x slower on mp_21)
        if "__threadfence" in body:
            errs.append(f"[R5_NO_THREADFENCE] {kname} must NOT call __threadfence() (use __musa_barrier_slc)")

        # R5b: Forbid spin-wait loops
        if re.search(
            r"\b(?:while|for)\s*\([^)]*(?:atomicAdd|atomicCAS|arrived|qk_bar|bar\[)",
            body,
        ):
            errs.append(f"[R5_NO_SPIN_WAIT] {kname} has forbidden spin-wait polling loop")

        # R5c: Must use __musa_barrier_slc() and EVERY occurrence MUST be under tid==0
        if "__musa_barrier_slc" not in body:
            errs.append(f"[R5_MISSING_SLC_BARRIER] {kname} missing __musa_barrier_slc()")
        else:
            bad_bars = find_unguarded_slc_barriers(body)
            if bad_bars:
                errs.append(
                    f"[R5_BARRIER_OUTSIDE_TID0] {kname} has __musa_barrier_slc() outside tid==0: {bad_bars}"
                )

        # R5d: Must use volatile reads for cross-CTA o_scratch & part_sq
        if not re.search(r"\bvolatile\s+float\b|\bconst\s+volatile\s+float\b", body):
            errs.append(
                f"[R5_VOLATILE_L1_BYPASS] {kname} missing volatile float* for cross-CTA o_scratch/part_sq read"
            )

        # R5e: Counter self-reset for MUSA Graph replay idempotency
        if not re.search(r"arrived\s*=\s*0u?\b|atomicExch\s*\([^)]*arrived[^)]*,\s*0u?\s*\)", body):
            errs.append(f"[R5_COUNTER_RESET] {kname} missing arrived=0 reset for MUSA Graph replay")
        if is_mega:
            if not re.search(
                r"qk_bar\s*\[[^\]]+\]\s*=\s*0u?\b|atomicExch\s*\([^)]*qk_bar[^)]*,\s*0u?\s*\)", body
            ):
                errs.append(f"[R5_COUNTER_RESET] {kname} missing qk_bar[...]=0 reset for MUSA Graph replay")

        # R5f: 64B cache-line alignment / stride for qk_bar in mega
        if is_mega:
            if re.search(r"qk_bar\s*\[\s*hk\s*\]", body):
                errs.append(f"[R5_64B_ALIGN] {kname} indexes qk_bar[hk] without 64B stride (* 16 / << 4)")
            elif not re.search(r"qk_bar\s*\[\s*hk\s*(?:\*\s*16|<<\s*4)", body):
                errs.append(f"[R5_64B_ALIGN] {kname} missing 64B-strided qk_bar[hk * 16] / [hk << 4]")

    # 64B alignment on head_red struct (arrived / part_sq)
    if splitv_parsed is not None or mega_parsed is not None:
        has_head_red_64b = bool(
            re.search(r"struct\s+alignas\s*\(\s*64\s*\)\s+\w*(?:HeadRed|SplitHead|Red)\w*", hip_musa_clean)
            or re.search(r"alignas\s*\(\s*64\s*\)\s+[^;\n]*(?:arrived|part_sq)", hip_musa_clean)
            or re.search(r"arrived\s*\[\s*\w+\s*(?:\*\s*16|<<\s*4)", hip_musa_clean)
        )
        if not has_head_red_64b:
            errs.append("[R5_64B_ALIGN] missing 64B cache-line alignment (`alignas(64)` or `* 16`) for arrived/head_red")

    # ---- R6: Per-Device [0..7] Workspace, Capture Fail-Closed, Prewarm, & seams DeviceGuard ----
    ws_body = extract_function_body(hip_musa, r"\bmusa_gdn_split_ws\s*\(")
    if ws_body is None:
        errs.append("[R6_SPLIT_WS_MISSING] missing musa_gdn_split_ws() per-device workspace helper")
    else:
        if not (
            re.search(r"\[8\]", ws_body)
            and re.search(r"(?:cudaGetDevice|hipGetDevice)\s*\(", ws_body)
        ):
            errs.append("[R6_PER_DEVICE_WS] musa_gdn_split_ws must isolate state per device [8] via GetDevice")
        if not re.search(r"leap_gdn_stream_is_capturing\s*\([^)]*\)\s*\)\s*return\s+nullptr\s*;", ws_body):
            errs.append(
                "[R6_CAPTURE_FAIL_CLOSED] musa_gdn_split_ws must fail-closed return nullptr when stream is capturing"
            )

    prewarm_body = extract_function_body(hip_musa, r"\bleap_gdn_raw_fp16_prewarm_barrier\s*\(")
    if prewarm_body is None:
        errs.append("[R6_PREWARM_SPLIT_WS] missing leap_gdn_raw_fp16_prewarm_barrier")
    elif "musa_gdn_split_ws" not in prewarm_body:
        errs.append(
            "[R6_PREWARM_SPLIT_WS] leap_gdn_raw_fp16_prewarm_barrier must prewarm musa_gdn_split_ws"
        )

    rec_body = extract_function_body(seams_musa, r"\brecurrent\s*\(")
    if rec_body is None:
        errs.append("[R6_RECURRENT_DEVICE_GUARD] missing recurrent() in seams_qwen4.cpp")
    else:
        has_guard = bool(
            re.search(r"DeviceGuard\s+\w+\s*\(\s*e->device_\s*\)", rec_body)
            or (
                re.search(r"cudaGetDevice\s*\(", rec_body)
                and re.search(r"cudaSetDevice\s*\(\s*e->device_\s*\)", rec_body)
            )
        )
        if not has_guard:
            errs.append(
                "[R6_RECURRENT_DEVICE_GUARD] seams_qwen4.cpp recurrent() must wrap prewarm_barrier in DeviceGuard(e->device_)"
            )

    return errs


# ============================================================================
# 5. CCT Test Matrix (R7) & Adversarial Counterexample Proofs (R8)
# ============================================================================
@dataclass(frozen=True)
class CctCase:
    name: str
    k_heads: int
    v_heads: int
    v_splits: int
    rows: int
    snaps: int
    has_snap_past: bool
    has_snap_state: bool
    write_q8: bool
    output_sigmoid: bool
    schedules: tuple[str, ...]
    replays: int
    seed: int


# Compact table-driven meaningful subsets of 2^N (error-prone combinations first!)
CCT_MATRIX: tuple[CctCase, ...] = (
    # Error-prone: S=4, multi-row window rows=4, sparse snap_bits=0b1010, sigmoid=True, 3 Graph replays, reversed/random CTAs
    CctCase("S4_R4_SPARSE_SNAP_SIG_Q8", 4, 8, 4, 4, 0b1010, True, True, True, True, ("asc", "desc", "pair_reverse", "rand_42"), 3, 101),
    # Error-prone: S=2, rows=2, full snaps=0b11, SiLU gate, Q8 on, interleaved & random CTAs, 3 replays
    CctCase("S2_R2_FULL_SNAP_SILU_Q8", 4, 8, 2, 2, 0b11, True, True, True, False, ("asc", "desc", "sub_interleaved", "head_interleaved", "rand_7"), 3, 102),
    # Error-prone: S=4, rows=2, non-zero snaps=0b11 BUT snap_past=NULL & snap_state=NULL (null safety!)
    CctCase("S4_R2_NULL_SNAPS", 4, 8, 4, 2, 0b11, False, False, True, False, ("asc", "desc", "rand_99"), 3, 103),
    # Error-prone: S=4, rows=2, snap_past=non-null, snap_state=NULL, WRITE_Q8=False
    CctCase("S4_R2_PAST_ONLY_NOQ8", 4, 8, 4, 2, 0b01, True, False, False, True, ("asc", "pair_reverse"), 2, 104),
    # Error-prone: S=2, rows=1 decode, snaps=0, WRITE_Q8=True, 4:1 v/k ratio (peers_per_hk=4!)
    CctCase("S2_R1_PEERS4_DECODE", 2, 8, 2, 1, 0, False, False, True, False, ("asc", "desc", "pair_reverse", "rand_13"), 3, 105),
    # Error-prone: S=4, rows=1 decode, 1:1 v/k ratio (peers_per_hk=1!), WRITE_Q8=False
    CctCase("S4_R1_PEERS1_NOQ8", 4, 4, 4, 1, 0, False, False, False, True, ("asc", "desc", "sub_interleaved"), 2, 106),
    # Baseline zero-atomic mode S=1 (matches mode 1 & seqs.n >= 2), rows=4, snaps=0b1111
    CctCase("S1_R4_ZERO_ATOMIC_FULL", 4, 8, 1, 4, 0b1111, True, True, True, False, ("asc", "desc", "pair_reverse"), 3, 107),
    # Exact Qwen4 peer ratio (k_heads=4, v_heads=8 -> peers=2), S=2, rows=4, snaps=0b0101
    CctCase("S2_R4_ALT_SNAP_3REPLAY", 4, 8, 2, 4, 0b0101, True, True, True, True, ("asc", "desc", "rand_314"), 3, 108),
)


def run_r7_cct_suite() -> None:
    # 1) Table-driven CCT across all cases, schedules, and multi-round Graph replays
    for tc in CCT_MATRIX:
        fx = make_fixture(
            seed=tc.seed,
            k_heads=tc.k_heads,
            v_heads=tc.v_heads,
            rows=tc.rows,
            snaps=tc.snaps,
            has_snap_past=tc.has_snap_past,
            has_snap_state=tc.has_snap_state,
            write_q8=tc.write_q8,
            output_sigmoid=tc.output_sigmoid,
        )
        # Multi-round MUSA Graph replay: persist past, state, arrived, qk_bar across rounds!
        ref_past = [list(r) for r in fx.init_past]
        ref_state = [list(r) for r in fx.init_state]
        ref_arr = [0] * fx.v_heads

        mega_states: dict[str, tuple[list[list[float]], list[list[int]], list[int], list[int]]] = {
            sk: ([list(r) for r in fx.init_past], [list(r) for r in fx.init_state], [0] * fx.v_heads, [0] * fx.k_heads)
            for sk in tc.schedules
        }

        for r_idx in range(tc.replays):
            sched0 = build_cta_schedule(fx.v_heads, tc.v_splits, tc.schedules[0])
            ref_res = run_two_kernel_splitv_sim(
                fx,
                tc.v_splits,
                sched0,
                past_state=ref_past,
                fp16_state=ref_state,
                arrived_state=ref_arr,
            )
            assert all(c == 0 for c in ref_res.arrived_after), (
                f"{tc.name} round {r_idx}: two-kernel arrived counter leaked: {ref_res.arrived_after}"
            )
            ref_past, ref_state, ref_arr = ref_res.past, ref_res.state_bits, ref_res.arrived_after

            for sk in tc.schedules:
                mp, ms, ma, mq = mega_states[sk]
                sched = build_cta_schedule(fx.v_heads, tc.v_splits, sk)
                mega_res = run_splitv_mega_sim(
                    fx,
                    tc.v_splits,
                    sched,
                    past_state=mp,
                    fp16_state=ms,
                    arrived_state=ma,
                    qk_bar_state=mq,
                )
                assert all(c == 0 for c in mega_res.arrived_after), (
                    f"{tc.name} [{sk}] round {r_idx}: mega arrived counter leaked: {mega_res.arrived_after}"
                )
                assert all(c == 0 for c in mega_res.qk_bar_after), (
                    f"{tc.name} [{sk}] round {r_idx}: mega qk_bar counter leaked: {mega_res.qk_bar_after}"
                )
                assert_bit_exact_result(ref_res, mega_res, f"{tc.name}[{sk}][replay={r_idx}]")
                mega_states[sk] = (
                    mega_res.past,
                    mega_res.state_bits,
                    mega_res.arrived_after,
                    mega_res.qk_bar_after,
                )

    # 2) Full-dimension s_dim=128 Cross-V_SPLITS (S=1 vs S=2 vs S=4) 0-ULP equivalence
    #    + close numerical parity vs legacy 4T/row 4xuint4 head32_512 baseline
    fx_cross = make_fixture(seed=777, k_heads=2, v_heads=4, rows=2, snaps=0b11, s_dim=128)
    r_s1 = run_splitv_mega_sim(fx_cross, 1, build_cta_schedule(4, 1, "asc"))
    r_s2 = run_splitv_mega_sim(fx_cross, 2, build_cta_schedule(4, 2, "desc"))
    r_s4 = run_splitv_mega_sim(fx_cross, 4, build_cta_schedule(4, 4, "rand_55"))
    assert_bit_exact_result(r_s1, r_s2, "Cross-V_SPLITS(s_dim=128) S=1 vs S=2")
    assert_bit_exact_result(r_s1, r_s4, "Cross-V_SPLITS(s_dim=128) S=1 vs S=4")

    # Compare 16T/row vs legacy 4T/row: tight numerical agreement (FP16 state + tree reassociation only)
    r_4t = run_two_kernel_splitv_sim(
        fx_cross, 1, build_cta_schedule(4, 1, "asc"), use_legacy_4t=True
    )
    max_diff = max(
        abs(a - b) for t in range(fx_cross.rows) for a, b in zip(r_s4.out[t], r_4t.out[t])
    )
    assert max_diff < 5e-4, f"16T/row splitv diverged from 4T/row legacy baseline: max_diff={max_diff}"

    # 3) Speculative keep(k) rollback equivalence: 4-token window snapped at row 1 (keep=2)
    #    must match running 2 tokens from scratch identically!
    fx_win = make_fixture(seed=888, k_heads=4, v_heads=8, rows=4, snaps=0b0010)
    win_res = run_splitv_mega_sim(fx_win, 4, build_cta_schedule(8, 4, "pair_reverse"))
    fx_2tok = GdnFixture(
        k_heads=fx_win.k_heads,
        v_heads=fx_win.v_heads,
        s_dim=fx_win.s_dim,
        rows=2,
        eps=fx_win.eps,
        output_sigmoid=fx_win.output_sigmoid,
        snaps=0,
        has_snap_past=False,
        has_snap_state=False,
        write_q8=False,
        qkv_gate=fx_win.qkv_gate[:2],
        beta_alpha=fx_win.beta_alpha[:2],
        conv_w=fx_win.conv_w,
        dt=fx_win.dt,
        a_param=fx_win.a_param,
        o_norm=fx_win.o_norm,
        init_past=fx_win.init_past,
        init_state=fx_win.init_state,
    )
    tok2_res = run_splitv_mega_sim(fx_2tok, 2, build_cta_schedule(8, 2, "desc"))
    assert win_res.snap_past[0] == tok2_res.past, "keep(2) snap_past rollback mismatch!"
    assert win_res.snap_state[0] == tok2_res.state_bits, "keep(2) snap_state rollback mismatch!"


def run_r8_counterexamples() -> None:
    fx = make_fixture(seed=2026, k_heads=4, v_heads=8, rows=3, snaps=0b111)
    sched_desc = build_cta_schedule(8, 4, "desc")
    ref = run_splitv_mega_sim(fx, 4, sched_desc)

    # CE1: WAR race (peer overwrites shared past[q/k] before sibling reads)
    ce1 = run_splitv_mega_sim(fx, 4, sched_desc, bug_war_early_overwrite_qk=True)
    caught_ce1 = False
    try:
        assert_bit_exact_result(ref, ce1, "CE1_WAR_RACE")
    except AssertionError:
        caught_ce1 = True
    assert caught_ce1, "CE1 FAILED TO CATCH WAR race!"

    # CE2: Overwrite past[q/k] before replaying snap_past[q/k]
    ce2 = run_splitv_mega_sim(fx, 4, sched_desc, bug_overwrite_past_before_snap=True)
    caught_ce2 = False
    try:
        assert_bit_exact_result(ref, ce2, "CE2_OVERWRITE_BEFORE_SNAP")
    except AssertionError:
        caught_ce2 = True
    assert caught_ce2, "CE2 FAILED TO CATCH overwrite-past-before-snap bug!"

    # CE3: Missing counter reset breaks Graph replay #2
    r1_good = run_splitv_mega_sim(fx, 4, sched_desc)
    r2_good = run_splitv_mega_sim(
        fx, 4, sched_desc,
        past_state=r1_good.past, fp16_state=r1_good.state_bits,
        arrived_state=r1_good.arrived_after, qk_bar_state=r1_good.qk_bar_after,
    )
    r1_bug = run_splitv_mega_sim(fx, 4, sched_desc, bug_no_counter_reset=True)
    r2_bug = run_splitv_mega_sim(
        fx, 4, sched_desc,
        past_state=r1_bug.past, fp16_state=r1_bug.state_bits,
        arrived_state=r1_bug.arrived_after, qk_bar_state=r1_bug.qk_bar_after,
        bug_no_counter_reset=True,
    )
    caught_ce3 = any(c != 0 for c in r1_bug.arrived_after) and (r2_bug.out != r2_good.out)
    assert caught_ce3, "CE3 FAILED TO CATCH missing counter reset on Graph replay #2!"

    # CE4: Wrong head map `hk = h // 2` instead of `hk = h % k_heads`
    ce4 = run_splitv_mega_sim(fx, 4, sched_desc, bug_wrong_head_map=True)
    caught_ce4 = False
    try:
        assert_bit_exact_result(ref, ce4, "CE4_WRONG_HEAD_MAP")
    except AssertionError:
        caught_ce4 = True
    assert caught_ce4, "CE4 FAILED TO CATCH wrong head map h // 2!"

    # CE5: Order-dependent float atomicAdd for o_norm vs fixed binary tree
    # Craft adversarial magnitudes across the 4 V_SPLITS slices to expose float32 non-associativity:
    # slice 0 produces part_sq ~ O(1e4), slices 1..3 produce ~ O(1e-2) so (big+small+small+small) != (small+small+small+big)
    fx_na = make_fixture(seed=9001, k_heads=4, v_heads=8, rows=1, snaps=0, s_dim=32)
    v_off0 = 2 * fx_na.k_heads * fx_na.s_dim
    sub = fx_na.s_dim // 4
    fx_na.init_state[0] = [0] * (fx_na.s_dim * fx_na.s_dim)
    for d in range(fx_na.s_dim):
        fx_na.conv_w[v_off0 + d] = [0.0, 0.0, 0.0, 1.0]
    slice_vals = (40.0, 0.5, 0.55, 0.6)
    for s_idx, sval in enumerate(slice_vals):
        for d in range(s_idx * sub, (s_idx + 1) * sub):
            fx_na.qkv_gate[0][v_off0 + d] = f32(sval)
    ce5_asc = run_splitv_mega_sim(
        fx_na, 4, build_cta_schedule(8, 4, "asc"), bug_atomic_order_sq=True
    )
    ce5_desc = run_splitv_mega_sim(
        fx_na, 4, build_cta_schedule(8, 4, "desc"), bug_atomic_order_sq=True
    )
    caught_ce5 = False
    try:
        assert_bit_exact_result(ce5_asc, ce5_desc, "CE5_ATOMIC_ORDER_SQ")
    except AssertionError:
        caught_ce5 = True
    assert caught_ce5, "CE5 FAILED TO CATCH non-associative atomicAdd o_norm drift!"

    # CE6: Non-deterministic conv4 FMA reassociation
    fx_fma = make_fixture(seed=31415, k_heads=4, v_heads=8, rows=1, snaps=0)
    # Cancellation-prone values where FMA rounding order differs from pairwise mul+add
    fx_fma.init_past[0] = [f32(1.0000001), f32(-1.0), f32(1e-7)]
    fx_fma.qkv_gate[0][0] = f32(1e-7)
    fx_fma.conv_w[0] = [f32(1.3), f32(1.3), f32(0.7), f32(0.9)]
    ce6_det = run_splitv_mega_sim(fx_fma, 4, sched_desc, conv_fn=conv4_fma_det)
    ce6_bad = run_splitv_mega_sim(fx_fma, 4, sched_desc, conv_fn=conv4_fma_bad_reassoc)
    caught_ce6 = False
    try:
        assert_bit_exact_result(ce6_det, ce6_bad, "CE6_CONV4_REASSOC")
    except AssertionError:
        caught_ce6 = True
    assert caught_ce6, "CE6 FAILED TO CATCH non-deterministic conv4 FMA reassociation!"


# ============================================================================
# 6. Meta-QA: Golden Snapshot (0 FP) & 20 Single-Point Negative Mutations (0 FN)
# ============================================================================
GOLDEN_GDN_HIP = r"""
#if defined(__MUSA_BUILD__)
static bool musa_gdn_mega_fused_enabled() {
    const char* v = std::getenv("HERD_MUSA_GDN_MEGA_FUSED");
    return v && v[0] == '1';
}

static int musa_gdn_split_v_mode() {
    const char* v = std::getenv("HERD_MUSA_GDN_SPLIT_V");
    if (!v) return 2;
    return v[0] - '0';
}

static bool musa_gdn_split_mega_enabled() {
    const char* v = std::getenv("HERD_MUSA_GDN_SPLIT_MEGA");
    return v && v[0] == '1';
}

struct alignas(64) MusaGdnSplitHeadRed {
    float part_sq[8][4];
    uint32_t arrived;
    uint32_t pad[7];
};

struct MusaGdnSplitWs {
    float* o_scratch;
    MusaGdnSplitHeadRed* head_red;
    uint32_t* qk_bar;
};

static MusaGdnSplitWs* musa_gdn_split_ws(int v_heads, int k_heads, void* stream) {
    static MusaGdnSplitWs* s_ws[8] = {};
    int dev = 0;
    (void)cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) return nullptr;
    if (s_ws[dev]) return s_ws[dev];
    if (leap_gdn_stream_is_capturing(stream)) return nullptr;
    // allocate and zero
    return s_ws[dev];
}

__global__ void __launch_bounds__(512)
leap_q4_gdn_raw_fp16_head32_512_musa_kernel(int v_heads, int k_heads) {
    int h = blockIdx.x;
    int hk = h % k_heads;
    (void)hk;
}

__global__ void __launch_bounds__(512)
leap_q4_gdn_raw_fp16_mega_head32_512_musa_kernel(int v_heads, int k_heads) {
    int h = blockIdx.x;
    int hk = h % k_heads;
    (void)hk;
}

template <int V_SPLITS, int BLOCK_T, bool WRITE_Q8, bool HAS_SNAP, bool USE_SEQS>
__global__ void __launch_bounds__(BLOCK_T)
leap_q4_gdn_fp16_splitv_musa_kernel(
    const float* qkv, const float* alpha, const float* beta,
    uint16_t* state_fp16, const float* z, const float* o_norm,
    float* out, void* out_q8, float* o_scratch, MusaGdnSplitHeadRed* head_red,
    int v_heads, int k_heads, int rows, float eps, bool output_sigmoid,
    uint16_t* snap_state, unsigned snaps)
{
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ uint32_t s_is_last;
    const int tid = threadIdx.x;
    const int h = blockIdx.x / V_SPLITS;
    const int sub_v = blockIdx.x % V_SPLITS;
    const int hk = h % k_heads;
    const int g = tid & 15;
    const int k_off = g * 8;
    float pred = 0.0f;
    uint4 pack = *reinterpret_cast<const uint4*>(state_fp16 + k_off);
    __half2 h0 = *reinterpret_cast<const __half2*>(&pack.x);
    pred += __half22float2(h0).x;
    for (int off = 1; off <= 8; off <<= 1) pred += __shfl_xor_sync(0xFFFFFFFFu, pred, off);
    (void)__shfl_xor_sync(0xFFFFFFFFu, pred, 8);
    if (V_SPLITS > 1) {
        __syncthreads();
        if (tid == 0) {
            __musa_barrier_slc();
            uint32_t prev = atomicAdd(&head_red[h].arrived, 1u);
            s_is_last = (prev == static_cast<uint32_t>(V_SPLITS - 1)) ? 1u : 0u;
        }
        __syncthreads();
        if (!s_is_last) return;
        const volatile float* v_psq = head_red[h].part_sq[0];
        const volatile float* v_osc = o_scratch + h * 128;
        float ss = (V_SPLITS == 2) ? (v_psq[0] + v_psq[1])
                                   : ((v_psq[0] + v_psq[1]) + (v_psq[2] + v_psq[3]));
        float inv = rsqrtf(ss / 128.0f + eps);
        if (tid < 128) out[h * 128 + tid] = v_osc[tid] * inv * o_norm[tid];
        __syncthreads();
        if (tid == 0) {
            head_red[h].arrived = 0u;
            __musa_barrier_slc();
        }
    }
    (void)hk; (void)sub_v; (void)qkv; (void)alpha; (void)beta; (void)z;
    (void)out_q8; (void)rows; (void)output_sigmoid; (void)snap_state; (void)snaps;
    (void)s_q; (void)s_k;
}

template <int V_SPLITS, int BLOCK_T, bool WRITE_Q8, bool HAS_SNAP>
__global__ void __launch_bounds__(BLOCK_T)
leap_q4_gdn_fp16_splitv_mega_musa_kernel(
    const float* qkv_gate, const float* beta_alpha, const float* conv_w,
    const float* dt, const float* a_param, float* past, uint16_t* state_fp16,
    const float* o_norm, float* out, void* out_q8,
    float* o_scratch, MusaGdnSplitHeadRed* head_red, uint32_t* qk_bar,
    int v_heads, int k_heads, int rows, float eps, bool output_sigmoid,
    float* snap_past, uint16_t* snap_state, unsigned snaps)
{
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_dc;
    __shared__ float s_sh;
    __shared__ uint32_t s_is_last;
    __shared__ uint32_t s_is_qk_last;
    const int tid = threadIdx.x;
    const int h = blockIdx.x / V_SPLITS;
    const int sub_v = blockIdx.x % V_SPLITS;
    const int hk = h % k_heads;
    const int g = tid & 15;
    const int k_off = g * 8;

    float cval = fmaf(qkv_gate[0], conv_w[3], fmaf(past[2], conv_w[2], fmaf(past[1], conv_w[1], __fmul_rn(past[0], conv_w[0]))));
    if (tid == 0) {
        float raw_a = beta_alpha[v_heads + h];
        float sp = log1pf(expf(raw_a + dt[h]));
        s_dc = expf(sp * a_param[h]);
        s_sh = 1.0f / (1.0f + expf(-beta_alpha[h]));
    }
    __syncthreads();
    uint4 pack = *reinterpret_cast<const uint4*>(state_fp16 + k_off);
    __half2 h0 = *reinterpret_cast<const __half2*>(&pack.x);
    float pred = __half22float2(h0).x * s_dc + cval * s_sh;
    pred += __shfl_xor_sync(0xFFFFFFFFu, pred, 1);
    pred += __shfl_xor_sync(0xFFFFFFFFu, pred, 2);
    pred += __shfl_xor_sync(0xFFFFFFFFu, pred, 4);
    pred += __shfl_xor_sync(0xFFFFFFFFu, pred, 8);

    if (V_SPLITS > 1) {
        __syncthreads();
        if (tid == 0) {
            __musa_barrier_slc();
            uint32_t prev = atomicAdd(&head_red[h].arrived, 1u);
            s_is_last = (prev == static_cast<uint32_t>(V_SPLITS - 1)) ? 1u : 0u;
        }
        __syncthreads();
        if (!s_is_last) return;
        const volatile float* v_psq = head_red[h].part_sq[0];
        const volatile float* v_osc = o_scratch + h * 128;
        float ss = (V_SPLITS == 2) ? (v_psq[0] + v_psq[1])
                                   : ((v_psq[0] + v_psq[1]) + (v_psq[2] + v_psq[3]));
        float inv = rsqrtf(ss / 128.0f + eps);
        if (tid < 128) out[h * 128 + tid] = v_osc[tid] * inv * o_norm[tid];
        __syncthreads();
        if (tid == 0) {
            head_red[h].arrived = 0u;
            __musa_barrier_slc();
        }
    }
    const uint32_t peers = static_cast<uint32_t>(v_heads / k_heads);
    if (tid == 0) {
        __musa_barrier_slc();
        uint32_t prev_qk = atomicAdd(&qk_bar[hk * 16], 1u);
        s_is_qk_last = (prev_qk == peers - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_qk_last) {
        if (HAS_SNAP && snap_past) snap_past[0] = past[0];
        past[0] = qkv_gate[0];
        __syncthreads();
        if (tid == 0) {
            qk_bar[hk * 16] = 0u;
            __musa_barrier_slc();
        }
    }
    (void)sub_v; (void)out_q8; (void)rows; (void)output_sigmoid; (void)snap_state; (void)snaps;
    (void)s_q; (void)s_k;
}

void leap_gdn_raw_fp16_prewarm_barrier(int k_heads, void* stream) {
    (void)musa_gdn_split_ws(32, k_heads, stream);
}

void leap_q4_gdn_raw_fp16_decode_fused(int v_heads, int k_heads, void* stream) {
    int mode = musa_gdn_split_v_mode();
    if (mode == 2) {
        leap_q4_gdn_fp16_splitv_musa_kernel<2, 512, true, true, false><<<v_heads * 2, 512>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, v_heads, k_heads, 1, 1e-6f, false, nullptr, 0u);
    } else if (mode == 3) {
        leap_q4_gdn_fp16_splitv_musa_kernel<4, 256, true, true, false><<<v_heads * 4, 256>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, v_heads, k_heads, 1, 1e-6f, false, nullptr, 0u);
    } else if (musa_gdn_split_mega_enabled()) {
        leap_q4_gdn_fp16_splitv_mega_musa_kernel<4, 512, true, true><<<v_heads * 4, 512>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, v_heads, k_heads, 1, 1e-6f,
            false, nullptr, nullptr, 0u);
    } else if (musa_gdn_mega_fused_enabled()) {
        leap_q4_gdn_raw_fp16_mega_head32_512_musa_kernel<<<v_heads, 512>>>(v_heads, k_heads);
    } else {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<<<v_heads, 512>>>(v_heads, k_heads);
    }
    (void)stream;
}

void leap_q4_gdn_raw_fp16_step_seqs_fused(int v_heads, int k_heads, int n_seqs) {
    leap_q4_gdn_fp16_splitv_musa_kernel<1, 512, true, false, true><<<v_heads * n_seqs, 512>>>(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, v_heads, k_heads, 1, 1e-6f, false, nullptr, 0u);
}
#endif
"""

GOLDEN_SEAMS_Q4 = r"""
struct DeviceGuard {
    int prev = -1;
    bool switched = false;
    explicit DeviceGuard(int target) noexcept {
        if (target < 0) return;
        if (cudaGetDevice(&prev) == cudaSuccess && prev != target) {
            if (cudaSetDevice(target) == cudaSuccess) switched = true;
        }
    }
    ~DeviceGuard() noexcept { if (switched) (void)cudaSetDevice(prev); }
};

std::size_t recurrent(const Qwen4* e) {
#if defined(__MUSA_BUILD__)
    if (e->n_gdn_ && musa_gdn_raw_fp16_enabled(e)) {
        DeviceGuard dev_guard(e->device_);
        herd::leapquant::leap_gdn_raw_fp16_prewarm_barrier(e->k_heads_, nullptr);
    }
#endif
    return 0;
}
"""


@dataclass(frozen=True)
class SourceMutation:
    name: str
    expected_tag: str
    mutate: Callable[[str, str], tuple[str, str]]


def _replace_once(src: str, old: str, new: str) -> str:
    assert old in src, f"Mutation anchor not found: {old!r}"
    return src.replace(old, new, 1)


NEGATIVE_MUTATIONS: tuple[SourceMutation, ...] = (
    SourceMutation(
        "MUT_01_BAD_NAME_RAW_FP16",
        "[R1_NAME_COLLISION_RAW_FP16]",
        lambda h, s: (_replace_once(h, SPLITV_KERN, "leap_q4_gdn_raw_fp16_splitv_musa_kernel"), s),
    ),
    SourceMutation(
        "MUT_02_DROP_LEGACY_HEAD32",
        "[R1_LEGACY_HEAD32]",
        lambda h, s: (h.replace(LEGACY_HEAD32_KERN, "removed_head32_kern"), s),
    ),
    SourceMutation(
        "MUT_03_FLIP_LEGACY_MEGA_ON",
        "[R1_LEGACY_MEGA_DEFAULT_OFF]",
        lambda h, s: (_replace_once(h, "return v && v[0] == '1';", "return !v || v[0] != '0';"), s),
    ),
    SourceMutation(
        "MUT_04_BARRIER_OUTSIDE_TID0",
        "[R5_BARRIER_OUTSIDE_TID0]",
        lambda h, s: (
            _replace_once(
                h,
                "        if (tid == 0) {\n            __musa_barrier_slc();",
                "        __musa_barrier_slc();\n        if (tid == 0) {",
            ),
            s,
        ),
    ),
    SourceMutation(
        "MUT_05_USE_THREADFENCE",
        "[R5_NO_THREADFENCE]",
        lambda h, s: (
            _replace_once(h, "            __musa_barrier_slc();", "            __threadfence();"),
            s,
        ),
    ),
    SourceMutation(
        "MUT_06_SPIN_WAIT_LOOP",
        "[R5_NO_SPIN_WAIT]",
        lambda h, s: (
            _replace_once(
                h,
                "if (!s_is_last) return;",
                "while (atomicAdd(&head_red[h].arrived, 0u) < V_SPLITS) {}\n        if (!s_is_last) return;",
            ),
            s,
        ),
    ),
    SourceMutation(
        "MUT_07_DROP_VOLATILE_READ",
        "[R5_VOLATILE_L1_BYPASS]",
        lambda h, s: (h.replace("const volatile float*", "const float*"), s),
    ),
    SourceMutation(
        "MUT_08_NO_64B_ALIGN_QK_BAR",
        "[R5_64B_ALIGN]",
        lambda h, s: (h.replace("qk_bar[hk * 16]", "qk_bar[hk]"), s),
    ),
    SourceMutation(
        "MUT_09_NO_64B_ALIGN_HEAD_RED",
        "[R5_64B_ALIGN]",
        lambda h, s: (_replace_once(h, "struct alignas(64) MusaGdnSplitHeadRed", "struct MusaGdnSplitHeadRed"), s),
    ),
    SourceMutation(
        "MUT_10_NO_COUNTER_RESET_ARRIVED",
        "[R5_COUNTER_RESET]",
        lambda h, s: (_replace_once(h, "head_red[h].arrived = 0u;", "// forgot reset"), s),
    ),
    SourceMutation(
        "MUT_11_NO_COUNTER_RESET_QK_BAR",
        "[R5_COUNTER_RESET]",
        lambda h, s: (_replace_once(h, "qk_bar[hk * 16] = 0u;", "// forgot qk reset"), s),
    ),
    SourceMutation(
        "MUT_12_WRONG_HEAD_MAP_DIV2",
        "[R4_HEAD_MAP]",
        lambda h, s: (_replace_once(h, "const int hk = h % k_heads;", "const int hk = h / 2;"), s),
    ),
    SourceMutation(
        "MUT_13_LOCAL_ARRAY_SAME_LINE",
        "[R3_ZERO_LOCAL_ARRAY]",
        lambda h, s: (
            _replace_once(h, "__shared__ float s_q[128];", "__shared__ float s_q[128]; float sneaky_spill[4];"),
            s,
        ),
    ),
    SourceMutation(
        "MUT_14_MEGA_SPS_SMEM_BLOAT",
        "[R3_MEGA_NO_SPS_BLOAT]",
        lambda h, s: (
            _replace_once(h, "__shared__ float s_dc;", "__shared__ float s_ps0[128];\n    __shared__ float s_dc;"),
            s,
        ),
    ),
    SourceMutation(
        "MUT_15_MEGA_SFU_ALL_THREADS",
        "[R3_MEGA_TID0_SFU]",
        lambda h, s: (
            _replace_once(
                h,
                "    if (tid == 0) {\n        float raw_a = beta_alpha[v_heads + h];\n        float sp = log1pf(expf(raw_a + dt[h]));\n        s_dc = expf(sp * a_param[h]);\n        s_sh = 1.0f / (1.0f + expf(-beta_alpha[h]));\n    }",
                "    float raw_a = beta_alpha[v_heads + h];\n    float sp = log1pf(expf(raw_a + dt[h]));\n    s_dc = expf(sp * a_param[h]);\n    s_sh = 1.0f / (1.0f + expf(-beta_alpha[h]));",
            ),
            s,
        ),
    ),
    SourceMutation(
        "MUT_16_BAD_CONV4_FMA_ORDER",
        "[R4_CONV4_DET_FMA]",
        lambda h, s: (
            _replace_once(
                h,
                "fmaf(qkv_gate[0], conv_w[3], fmaf(past[2], conv_w[2], fmaf(past[1], conv_w[1], __fmul_rn(past[0], conv_w[0]))))",
                "(past[0] * conv_w[0] + past[1] * conv_w[1]) + (past[2] * conv_w[2] + qkv_gate[0] * conv_w[3])",
            ),
            s,
        ),
    ),
    SourceMutation(
        "MUT_17_NO_CAPTURE_FAIL_CLOSED",
        "[R6_CAPTURE_FAIL_CLOSED]",
        lambda h, s: (
            _replace_once(h, "if (leap_gdn_stream_is_capturing(stream)) return nullptr;", "// removed capture guard"),
            s,
        ),
    ),
    SourceMutation(
        "MUT_18_NO_PREWARM_SPLIT_WS",
        "[R6_PREWARM_SPLIT_WS]",
        lambda h, s: (
            _replace_once(h, "(void)musa_gdn_split_ws(32, k_heads, stream);", "(void)k_heads; (void)stream;"),
            s,
        ),
    ),
    SourceMutation(
        "MUT_19_NO_DEVICE_GUARD_RECURRENT",
        "[R6_RECURRENT_DEVICE_GUARD]",
        lambda h, s: (h, _replace_once(s, "DeviceGuard dev_guard(e->device_);", "// forgot DeviceGuard")),
    ),
    SourceMutation(
        "MUT_20_LEAK_OUTSIDE_MUSA_GUARD",
        "[R2_MUSA_ISOLATION]",
        lambda h, s: (h + '\nstatic const char* leaked = "HERD_MUSA_GDN_SPLIT_V";\n', s),
    ),
    SourceMutation(
        "MUT_21_DROP_WRITE_Q8_TEMPLATE",
        "[R3_TEMPLATE_SPEC]",
        lambda h, s: (
            _replace_once(
                h,
                "template <int V_SPLITS, int BLOCK_T, bool WRITE_Q8, bool HAS_SNAP, bool USE_SEQS>",
                "template <int V_SPLITS, int BLOCK_T, bool HAS_SNAP, bool USE_SEQS>",
            ),
            s,
        ),
    ),
    SourceMutation(
        "MUT_22_SEQS_USES_SPLIT_ATOMICS",
        "[R2_SEQS_ZERO_ATOMIC]",
        lambda h, s: (
            _replace_once(
                h,
                "leap_q4_gdn_fp16_splitv_musa_kernel<1, 512, true, false, true>",
                "leap_q4_gdn_fp16_splitv_musa_kernel<2, 512, true, false, false>",
            ),
            s,
        ),
    ),
)


def run_r9_r10_meta_qa() -> None:
    # R9: Golden Snapshot -> 0 False Positives
    golden_errs = audit_source_contracts(GOLDEN_GDN_HIP, GOLDEN_SEAMS_Q4)
    assert not golden_errs, f"R9 META-QA FALSE POSITIVE on Golden Snapshot: {golden_errs}"

    # R10: 22 Negative Mutations -> 0 False Negatives (exact target tag hit!)
    for mut in NEGATIVE_MUTATIONS:
        mh, ms = mut.mutate(GOLDEN_GDN_HIP, GOLDEN_SEAMS_Q4)
        errs = audit_source_contracts(mh, ms)
        assert any(mut.expected_tag in e for e in errs), (
            f"R10 META-QA FALSE NEGATIVE on {mut.name}: expected tag `{mut.expected_tag}`, got {errs}"
        )


# ============================================================================
# 7. Real Repository Source Audit & Entrypoint
# ============================================================================
def main() -> int:
    print("=== Wave L4C Adversarial TDD Suite (GDN 64/128-CTA Split-V) ===")

    run_r7_cct_suite()
    print(f"[PASS] R7 CCT Numerical & Concurrency Suite ({len(CCT_MATRIX)} matrix cases + cross-V_SPLITS + keep rollback)")

    run_r8_counterexamples()
    print("[PASS] R8 Explicit Counterexamples (6/6 caught: WAR, overwrite-before-snap, no-reset, h//2, atomicAdd-sq, conv4-reassoc)")

    run_r9_r10_meta_qa()
    print(f"[PASS] R9/R10 Meta-QA Self-Check (Golden 0 FP; {len(NEGATIVE_MUTATIONS)}/{len(NEGATIVE_MUTATIONS)} negative mutations 0 FN)")

    # Real repository audit
    hip_src = GDN_HIP.read_text(encoding="utf-8")
    seams_src = SEAMS_Q4.read_text(encoding="utf-8")
    real_errs = audit_source_contracts(hip_src, seams_src)
    if real_errs:
        print(f"[RED] Real repository contract audit found {len(real_errs)} violation(s):")
        for e in real_errs:
            print(f"  - {e}")
        return 1

    print("[PASS] Real repository contract audit (R1..R6): ALL PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
