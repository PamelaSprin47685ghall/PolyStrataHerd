#!/usr/bin/env python3
"""Wave K Route 2A Adversarial TDD Suite: MUSA Single-Kernel Fused GDN Mega Kernel.

Fuses conv4 + SiLU + Q/K L2 norm + alpha/beta gates + Raw-FP16 32-CTA x 512T state recurrence
+ RMSNorm * o_norm * output_gate(z) + optional out_q8 + snap_past/snap_state into ONE kernel:
  `leap_q4_gdn_raw_fp16_mega_head32_512_musa_kernel`
eliminating 15 launches/card and qkv_tmp/alpha_tmp/beta_tmp DRAM round-trips.

Ordered Requirements (N = 10, Constrained Combinatorial Testing + Table-Driven Signatures):
  R1  Grid/Block & 0 B LMEM red line: __launch_bounds__(512), grid=v_heads (32 CTAs x 512T = 16,384T
      on MTT S80, avoiding the 8,192T trough), ZERO non-__shared__ local stack arrays.
  R2  Head-mapping & peer grouping: hk = h % k_heads (FORBID h / 2 or h >> 1), peers = v_heads / k_heads
      (Qwen4: k_heads=16, v_heads=32, peers=2; generalized to peers=1 and peers=4).
  R3  Deterministic conv4 FMA order + SiLU + L2 norm + alpha/beta gates directly from qkv_gate/beta_alpha
      (NO qkv_tmp/alpha_tmp/beta_tmp DRAM round-trip):
      conv4 MUST use `fmaf(v, w3, fmaf(s2, w2, fmaf(s1, w1, __fmul_rn(s0, w0))))`.
  R4  Read-only `past` entry load + `orig_s0/1/2` register preservation for rows=2..8 `snap_past` replay
      without mid-loop mutation of shared Q/K `past`.
  R5  Spin-free, deadlock-free, 64B cache-line strided (`* 16` / `<< 4`) last-arriver writeback protocol:
      `__threadfence()` + `atomicAdd(&bar[hk * 16], 1u)`; only `prev == peers - 1` writes back
      `past[q/k]` + `snap_past[q/k]` and resets `bar[hk * 16] = 0u` (MUSA Graph replay idempotent).
      NO spin-wait loops (`while` on barrier) allowed.
  R6  Exact numerical & state-machine parity vs two-kernel baseline (`conv_l2_gates` + `raw_fp16_head32_512`)
      across rows=1..8, sparse/full `snaps` masks (0, 0b1, 0b101, 0b11111111, etc.), `output_sigmoid`,
      optional `out_q8`, null `snap_past`/`snap_state` with non-zero `snaps`, and `keep(k)` rollback.
  R7  Adversarial concurrency model checking across all peer schedules (A-then-B, B-then-A, 1-SM serial
      CTA 0..31, 1-SM serial CTA 31..0, lockstep, random micro-step interleavings) across multi-round
      Graph replays + 4 explicit counterexample proofs (WAR race, 1-SM spin deadlock, bar leak on replay,
      corrupted snap_past without orig_s0/1/2).
  R8  `HERD_MUSA_GDN_MEGA_FUSED` env toggle (default ON under `__MUSA_BUILD__`, `=0` disables) with
      fail-closed fallback to two-kernel Raw-FP16 path when disabled or unsupported.
  R9  Strict `#if defined(__MUSA_BUILD__)` platform isolation across gdn_leap.hip, gdn_leap_gpu.hpp,
      and seams_qwen4.cpp (zero CUDA/HIP leakage).
  R10 >= 6 (10 implemented) adversarial negative source mutations ALL caught loudly by check_source_contracts().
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
SEAMS_Q4 = ROOT / "features/leapquant-v3/src/seams_qwen4.cpp"
GDN_HPP = ROOT / "features/leapquant-v3/include/leapquant/gdn_leap_gpu.hpp"
GDN_HIP = ROOT / "features/leapquant-v3/src/gdn_leap.hip"

K_HEAD_DIM = 128
K_V_HEADS = 32
K_K_HEADS = 16
K_BAR_STRIDE_U32 = 16  # 16 * 4 B = 64 B cache line (anti false-sharing)


# ---------------------------------------------------------------------------
# 1. Exact IEEE-754 FP32 / binary16 / FMA Primitives (stdlib only)
# ---------------------------------------------------------------------------
def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def fmul_rn(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def fmaf32(a: float, b: float, c: float) -> float:
    fa, fb, fc = f32(a), f32(b), f32(c)
    if hasattr(math, "fma"):
        return f32(math.fma(fa, fb, fc))
    return f32(fa * fb + fc)


def f16_bits(x: float) -> int:
    if math.isnan(x):
        return 0x7E00
    if x > 65504.0:
        x = 65504.0
    elif x < -65504.0:
        x = -65504.0
    return struct.unpack("<H", struct.pack("<e", float(x)))[0]


def bits_to_f16(b: int) -> float:
    return struct.unpack("<e", struct.pack("<H", b & 0xFFFF))[0]


def q_f16(x: float) -> float:
    return bits_to_f16(f16_bits(x))


def dev_sigmoid(x: float) -> float:
    fx = f32(x)
    if fx >= 0.0:
        e = math.exp(-fx)
        return f32(1.0 / (1.0 + e))
    e = math.exp(fx)
    return f32(e / (1.0 + e))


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


def popcount(x: int) -> int:
    return bin(x & 0xFFFFFFFF).count("1")


def snap_slot_index(snaps: int, row: int) -> int | None:
    if row < 32 and ((snaps >> row) & 1):
        return popcount(snaps & ((1 << row) - 1))
    return None


def quantize_q8_1_block(vals32: list[float]) -> tuple[int, int, list[int]]:
    assert len(vals32) == 32
    amax = max(abs(v) for v in vals32)
    s_sum = sum(vals32)
    d = min(amax / 127.0, 65504.0)
    if amax == 0.0:
        qs = [0] * 32
    else:
        qs = []
        for v in vals32:
            q = int(math.floor(v / d + 0.5)) if v >= 0.0 else -int(math.floor(-v / d + 0.5))
            qs.append(max(-127, min(127, q)))
    return f16_bits(d), f16_bits(max(-65504.0, min(65504.0, s_sum))), qs


def raw_fp16_head_step(
    q: list[float],
    k: list[float],
    v: list[float],
    dc: float,
    sh: float,
    z_h: list[float],
    o_norm: list[float],
    state_bits_h: list[int],
    s_dim: int,
    eps: float,
    output_sigmoid: bool,
    want_q8: bool,
) -> tuple[list[float], list[tuple[int, int, list[int]]]]:
    """Exact Raw-FP16 recurrence matching raw_fp16_dot8_decay + raw_fp16_update8_dotq."""
    assert s_dim % 8 == 0
    n_blk = s_dim // 8
    n_groups = min(4, n_blk)
    o_vec = [0.0] * s_dim
    for r in range(s_dim):
        base = r * s_dim
        pred = 0.0
        for g in range(n_groups):
            gp = 0.0
            for blk in range(g, n_blk, n_groups):
                k_off = blk * 8
                p = f32(f32(bits_to_f16(state_bits_h[base + k_off]) * dc) * k[k_off])
                for lane in range(1, 8):
                    fk = f32(bits_to_f16(state_bits_h[base + k_off + lane]) * dc)
                    p = fmaf32(fk, k[k_off + lane], p)
                gp = f32(gp + p)
            pred = f32(pred + gp)
        delta = f32(f32(v[r] - pred) * sh)
        o_acc = 0.0
        for g in range(n_groups):
            go = 0.0
            for blk in range(g, n_blk, n_groups):
                k_off = blk * 8
                for lane in range(8):
                    idx = base + k_off + lane
                    nv = fmaf32(delta, k[k_off + lane], f32(bits_to_f16(state_bits_h[idx]) * dc))
                    go = fmaf32(nv, q[k_off + lane], go)
                    state_bits_h[idx] = f16_bits(nv)
            o_acc = f32(o_acc + go)
        o_vec[r] = o_acc

    ss = sum(f32(x * x) for x in o_vec)
    inv = f32(1.0 / math.sqrt(f32(ss / float(s_dim)) + eps))
    out_h = [
        f32(f32(f32(o_vec[d] * inv) * o_norm[d]) * dev_output_gate(z_h[d], output_sigmoid))
        for d in range(s_dim)
    ]
    q8_h: list[tuple[int, int, list[int]]] = []
    if want_q8:
        for b in range(0, s_dim, 32):
            q8_h.append(quantize_q8_1_block(out_h[b : b + 32]))
    return out_h, q8_h


@dataclass
class GdnRunResult:
    out: list[list[float]]                  # [rows][v_heads * s_dim]
    q8: list[list[tuple[int, int, list[int]]]]  # [rows][v_heads * (s_dim // 32)]
    past: list[list[float]]                 # [conv_dim][3]
    state_bits: list[list[int]]             # [v_heads][s_dim * s_dim]
    snap_past: dict[int, list[list[float]]]  # slot -> [conv_dim][3]
    snap_state: dict[int, list[list[int]]]   # slot -> [v_heads][s_dim * s_dim]


def make_gdn_fixture(
    seed: int,
    k_heads: int,
    v_heads: int,
    s_dim: int,
    rows: int,
    zero_input: bool = False,
    large_gate: bool = False,
) -> dict:
    rng = random.Random(seed)
    conv_heads = 2 * k_heads + v_heads
    conv_dim = conv_heads * s_dim
    d_inner = v_heads * s_dim
    qg_stride = conv_dim + d_inner

    if zero_input:
        qkv_gate = [[0.0] * qg_stride for _ in range(rows)]
        beta_alpha = [[0.0] * (2 * v_heads) for _ in range(rows)]
        past0 = [[0.0, 0.0, 0.0] for _ in range(conv_dim)]
        state0 = [[0] * (s_dim * s_dim) for _ in range(v_heads)]
    else:
        qkv_gate = [[f32(rng.uniform(-0.8, 0.8)) for _ in range(qg_stride)] for _ in range(rows)]
        beta_alpha = [
            [
                f32(rng.uniform(-1.5, 1.5) if j < v_heads else (25.0 if large_gate else rng.uniform(-1.5, 1.5)))
                for j in range(2 * v_heads)
            ]
            for _ in range(rows)
        ]
        past0 = [[f32(rng.uniform(-0.6, 0.6)) for _ in range(3)] for _ in range(conv_dim)]
        state0 = [[f16_bits(rng.uniform(-0.25, 0.25)) for _ in range(s_dim * s_dim)] for _ in range(v_heads)]

    conv_w = [[f32(rng.uniform(-0.5, 0.5)) for _ in range(4)] for _ in range(conv_dim)]
    dt = [f32(rng.uniform(-0.4, 0.4)) for _ in range(v_heads)]
    a = [f32(rng.uniform(-0.6, -0.05)) for _ in range(v_heads)]
    o_norm = [f32(rng.uniform(0.5, 1.5)) for _ in range(s_dim)]
    return {
        "k_heads": k_heads,
        "v_heads": v_heads,
        "s_dim": s_dim,
        "conv_dim": conv_dim,
        "d_inner": d_inner,
        "qg_stride": qg_stride,
        "rows": rows,
        "qkv_gate": qkv_gate,
        "beta_alpha": beta_alpha,
        "conv_w": conv_w,
        "dt": dt,
        "a": a,
        "o_norm": o_norm,
        "past0": past0,
        "state0": state0,
        "eps": f32(1e-6),
    }


def clone_past(past: list[list[float]]) -> list[list[float]]:
    return [row[:] for row in past]


def clone_state(state_bits: list[list[int]]) -> list[list[int]]:
    return [head[:] for head in state_bits]


# ---------------------------------------------------------------------------
# 2. Two-Kernel Baseline Oracle vs Single-Kernel Fused Mega Reference
# ---------------------------------------------------------------------------
def run_two_kernel_baseline(
    fx: dict,
    snaps: int,
    output_sigmoid: bool,
    want_q8: bool,
    has_snap_past: bool = True,
    has_snap_state: bool = True,
) -> GdnRunResult:
    """Kernel 1: conv_l2_gates_shfl[_window] -> qkv_tmp/alpha_tmp/beta_tmp + past + snap_past.
    Kernel 2: raw_fp16_head32_512 -> state_fp16 + snap_state + out + out_q8."""
    k_heads, v_heads, s_dim = fx["k_heads"], fx["v_heads"], fx["s_dim"]
    conv_heads = 2 * k_heads + v_heads
    conv_dim, d_inner = fx["conv_dim"], fx["d_inner"]
    rows, eps = fx["rows"], fx["eps"]
    q_scale = f32(1.0 / math.sqrt(float(s_dim)))
    sn_p = snaps if has_snap_past else 0
    sn_s = snaps if has_snap_state else 0

    past = clone_past(fx["past0"])
    state_bits = clone_state(fx["state0"])
    qkv_tmp = [[0.0] * conv_dim for _ in range(rows)]
    alpha_tmp = [[0.0] * v_heads for _ in range(rows)]
    beta_tmp = [[0.0] * v_heads for _ in range(rows)]
    snap_past: dict[int, list[list[float]]] = {}
    snap_state: dict[int, list[list[int]]] = {}

    # Kernel 1: conv4 + SiLU + L2 + gates
    for t in range(rows):
        slot_p = snap_slot_index(sn_p, t)
        if slot_p is not None and slot_p not in snap_past:
            snap_past[slot_p] = [[0.0, 0.0, 0.0] for _ in range(conv_dim)]
        for b in range(conv_heads):
            ys = [0.0] * s_dim
            for d in range(s_dim):
                c = b * s_dim + d
                w0, w1, w2, w3 = fx["conv_w"][c]
                s0, s1, s2 = past[c]
                v = fx["qkv_gate"][t][c]
                sm = conv4_fma_det(s0, s1, s2, v, w0, w1, w2, w3)
                past[c] = [s1, s2, v]
                if slot_p is not None:
                    snap_past[slot_p][c] = [s1, s2, v]
                ys[d] = f32(sm * dev_sigmoid(sm))
            if b < 2 * k_heads:
                ss = sum(f32(y * y) for y in ys)
                inv = f32(1.0 / math.sqrt(f32(ss + eps)))
                for d in range(s_dim):
                    yv = f32(ys[d] * inv)
                    if b < k_heads:
                        yv = f32(yv * q_scale)
                    qkv_tmp[t][b * s_dim + d] = yv
            else:
                for d in range(s_dim):
                    qkv_tmp[t][b * s_dim + d] = ys[d]
        for h in range(v_heads):
            raw_b = fx["beta_alpha"][t][h]
            raw_a = fx["beta_alpha"][t][v_heads + h]
            alpha_tmp[t][h] = gdn_alpha_gate(raw_a, fx["dt"][h], fx["a"][h])
            beta_tmp[t][h] = dev_sigmoid(raw_b)

    # Kernel 2: Raw-FP16 32-CTA x 512T state recurrence
    out = [[0.0] * d_inner for _ in range(rows)]
    q8 = [[] for _ in range(rows)]
    for t in range(rows):
        slot_s = snap_slot_index(sn_s, t)
        if slot_s is not None and slot_s not in snap_state:
            snap_state[slot_s] = [[0] * (s_dim * s_dim) for _ in range(v_heads)]
        for h in range(v_heads):
            hk = h % k_heads
            q = qkv_tmp[t][hk * s_dim : (hk + 1) * s_dim]
            k = qkv_tmp[t][(k_heads + hk) * s_dim : (k_heads + hk + 1) * s_dim]
            v = qkv_tmp[t][(2 * k_heads + h) * s_dim : (2 * k_heads + h + 1) * s_dim]
            z_h = fx["qkv_gate"][t][conv_dim + h * s_dim : conv_dim + (h + 1) * s_dim]
            out_h, q8_h = raw_fp16_head_step(
                q, k, v, alpha_tmp[t][h], beta_tmp[t][h], z_h, fx["o_norm"],
                state_bits[h], s_dim, eps, output_sigmoid, want_q8,
            )
            out[t][h * s_dim : (h + 1) * s_dim] = out_h
            q8[t].extend(q8_h)
            if slot_s is not None:
                snap_state[slot_s][h] = state_bits[h][:]

    return GdnRunResult(out=out, q8=q8, past=past, state_bits=state_bits,
                        snap_past=snap_past, snap_state=snap_state)


def compare_results(ref: GdnRunResult, got: GdnRunResult) -> tuple[float, float, float, int, int, int]:
    max_out = 0.0
    for r_row, g_row in zip(ref.out, got.out):
        for a, b in zip(r_row, g_row):
            max_out = max(max_out, abs(a - b))
    max_past = 0.0
    for r_c, g_c in zip(ref.past, got.past):
        for a, b in zip(r_c, g_c):
            max_past = max(max_past, abs(a - b))
    assert set(ref.snap_past.keys()) == set(got.snap_past.keys()), (
        f"snap_past slots mismatch: ref={sorted(ref.snap_past)} vs got={sorted(got.snap_past)}"
    )
    max_sp = 0.0
    for slot in ref.snap_past:
        for r_c, g_c in zip(ref.snap_past[slot], got.snap_past[slot]):
            for a, b in zip(r_c, g_c):
                max_sp = max(max_sp, abs(a - b))
    st_diff = sum(
        1 for rh, gh in zip(ref.state_bits, got.state_bits) for a, b in zip(rh, gh) if a != b
    )
    assert set(ref.snap_state.keys()) == set(got.snap_state.keys()), (
        f"snap_state slots mismatch: ref={sorted(ref.snap_state)} vs got={sorted(got.snap_state)}"
    )
    ss_diff = sum(
        1
        for slot in ref.snap_state
        for rh, gh in zip(ref.snap_state[slot], got.snap_state[slot])
        for a, b in zip(rh, gh)
        if a != b
    )
    q8_diff = sum(1 for r_row, g_row in zip(ref.q8, got.q8) for a, b in zip(r_row, g_row) if a != b)
    return max_out, max_past, max_sp, st_diff, ss_diff, q8_diff


# ---------------------------------------------------------------------------
# 3. Micro-Step Concurrency & Last-Arriver Protocol Simulator
# ---------------------------------------------------------------------------
@dataclass
class ConcurrencyAudit:
    result: GdnRunResult
    deadlocked: bool
    war_races: int
    bar_nonzero_slots: int
    cacheline_collisions: int
    steps_executed: int


def simulate_mega_kernel(
    fx: dict,
    snaps: int,
    output_sigmoid: bool,
    want_q8: bool,
    schedule: str,
    bar: list[int],
    past_mem: list[list[float]],
    state_mem: list[list[int]],
    has_snap_past: bool = True,
    has_snap_state: bool = True,
    protocol: str = "last_arriver_exact",
    seed: int = 0,
) -> ConcurrencyAudit:
    """Micro-step CTA scheduler modelling v_heads CTAs x 512T on MTT S80.

    Supported `protocol` values:
      - "last_arriver_exact": faithful contract (entry read + orig_s0/1/2 + fence + atomicAdd + last writeback + bar=0)
      - "bug_unsync_h_lt_k":  COUNTEREXAMPLE 1 — h < k_heads writes past[q/k] without barrier (WAR race!)
      - "bug_spin_wait":      COUNTEREXAMPLE 2 — spin-wait `while bar[hk*16] < peers` (deadlocks on 1-SM!)
      - "bug_forget_clear":   COUNTEREXAMPLE 3 — last-arriver forgets `bar[hk*16] = 0` (breaks replay 2!)
      - "bug_no_orig_snap":   COUNTEREXAMPLE 4 — last-arriver writes final s0/1/2 into all snap_past slots!
    """
    k_heads, v_heads, s_dim = fx["k_heads"], fx["v_heads"], fx["s_dim"]
    assert v_heads % k_heads == 0
    peers = v_heads // k_heads
    conv_dim, d_inner = fx["conv_dim"], fx["d_inner"]
    rows, eps = fx["rows"], fx["eps"]
    q_scale = f32(1.0 / math.sqrt(float(s_dim)))
    sn_p = snaps if has_snap_past else 0
    sn_s = snaps if has_snap_state else 0
    assert len(bar) >= k_heads * K_BAR_STRIDE_U32

    out = [[0.0] * d_inner for _ in range(rows)]
    q8_by_head: list[list[list[tuple[int, int, list[int]]]]] = [
        [[] for _ in range(v_heads)] for _ in range(rows)
    ]
    snap_past: dict[int, list[list[float]]] = {}
    snap_state: dict[int, list[list[int]]] = {}
    for t in range(rows):
        sp = snap_slot_index(sn_p, t)
        if sp is not None:
            snap_past[sp] = [[0.0, 0.0, 0.0] for _ in range(conv_dim)]
        ss = snap_slot_index(sn_s, t)
        if ss is not None:
            snap_state[ss] = [[0] * (s_dim * s_dim) for _ in range(v_heads)]

    # Track per-channel write epoch to catch any WAR race loudly.
    qk_written_epoch = [0] * (2 * k_heads * s_dim)
    touched_bar_lines: dict[int, set[int]] = {}
    war_races = 0

    # Per-CTA state machine
    class CtaState:
        __slots__ = (
            "h", "hk", "pc", "t", "q_s", "k_s", "v_s", "q_orig", "k_orig",
            "is_last", "fenced", "done", "spin_count", "loaded_past",
        )

        def __init__(self, h: int) -> None:
            self.h = h
            self.hk = h % k_heads
            self.pc = "LOAD_PAST"
            self.t = 0
            self.q_s: list[list[float]] = []
            self.k_s: list[list[float]] = []
            self.v_s: list[list[float]] = []
            self.q_orig: list[list[float]] = []
            self.k_orig: list[list[float]] = []
            self.is_last = False
            self.fenced = False
            self.done = False
            self.spin_count = 0
            self.loaded_past = False

    ctas = [CtaState(h) for h in range(v_heads)]

    def step_cta(cta: CtaState) -> bool:
        """Advance one micro-step; return True if made progress, False if spinning."""
        nonlocal war_races
        h, hk = cta.h, cta.hk
        q_base = hk * s_dim
        k_base = (k_heads + hk) * s_dim
        v_base = (2 * k_heads + h) * s_dim

        if cta.pc == "LOAD_PAST":
            # Detect WAR: if another peer already overwrote past[q/k] before we loaded it!
            if any(qk_written_epoch[q_base + d] > 0 or qk_written_epoch[k_base + d] > 0 for d in range(s_dim)):
                war_races += 1
            cta.q_s = [past_mem[q_base + d][:] for d in range(s_dim)]
            cta.k_s = [past_mem[k_base + d][:] for d in range(s_dim)]
            cta.v_s = [past_mem[v_base + d][:] for d in range(s_dim)]
            cta.q_orig = [row[:] for row in cta.q_s]
            cta.k_orig = [row[:] for row in cta.k_s]
            cta.loaded_past = True
            cta.pc = "COMPUTE_T"
            return True

        if cta.pc == "COMPUTE_T":
            t = cta.t
            slot_p = snap_slot_index(sn_p, t)
            slot_s = snap_slot_index(sn_s, t)
            # Q, K, V conv4 + SiLU + L2 in registers/SMEM (zero qkv_tmp DRAM)
            qy = [0.0] * s_dim
            ky = [0.0] * s_dim
            vy = [0.0] * s_dim
            for d in range(s_dim):
                cq, ck, cv = q_base + d, k_base + d, v_base + d
                vq = fx["qkv_gate"][t][cq]
                vk = fx["qkv_gate"][t][ck]
                vv = fx["qkv_gate"][t][cv]
                sq = conv4_fma_det(*cta.q_s[d], vq, *fx["conv_w"][cq])
                sk = conv4_fma_det(*cta.k_s[d], vk, *fx["conv_w"][ck])
                sv = conv4_fma_det(*cta.v_s[d], vv, *fx["conv_w"][cv])
                cta.q_s[d] = [cta.q_s[d][1], cta.q_s[d][2], vq]
                cta.k_s[d] = [cta.k_s[d][1], cta.k_s[d][2], vk]
                cta.v_s[d] = [cta.v_s[d][1], cta.v_s[d][2], vv]
                if slot_p is not None:
                    snap_past[slot_p][cv] = cta.v_s[d][:]
                qy[d] = f32(sq * dev_sigmoid(sq))
                ky[d] = f32(sk * dev_sigmoid(sk))
                vy[d] = f32(sv * dev_sigmoid(sv))

            q_ss = sum(f32(x * x) for x in qy)
            k_ss = sum(f32(x * x) for x in ky)
            q_inv = f32(1.0 / math.sqrt(f32(q_ss + eps)))
            k_inv = f32(1.0 / math.sqrt(f32(k_ss + eps)))
            q_vec = [f32(f32(x * q_inv) * q_scale) for x in qy]
            k_vec = [f32(x * k_inv) for x in ky]

            raw_b = fx["beta_alpha"][t][h]
            raw_a = fx["beta_alpha"][t][v_heads + h]
            dc = gdn_alpha_gate(raw_a, fx["dt"][h], fx["a"][h])
            sh = dev_sigmoid(raw_b)
            z_h = fx["qkv_gate"][t][conv_dim + h * s_dim : conv_dim + (h + 1) * s_dim]
            out_h, q8_h = raw_fp16_head_step(
                q_vec, k_vec, vy, dc, sh, z_h, fx["o_norm"],
                state_mem[h], s_dim, eps, output_sigmoid, want_q8,
            )
            out[t][h * s_dim : (h + 1) * s_dim] = out_h
            q8_by_head[t][h] = q8_h
            if slot_s is not None:
                snap_state[slot_s][h] = state_mem[h][:]

            cta.t += 1
            if cta.t >= rows:
                cta.pc = "WRITE_PAST_V"
            return True

        if cta.pc == "WRITE_PAST_V":
            for d in range(s_dim):
                past_mem[v_base + d] = cta.v_s[d][:]
            if protocol == "bug_unsync_h_lt_k":
                cta.is_last = h < k_heads
                cta.pc = "WRITEBACK_QK" if cta.is_last else "DONE"
                if cta.pc == "DONE":
                    cta.done = True
            else:
                cta.pc = "FENCE_ATOMIC"
            return True

        if cta.pc == "FENCE_ATOMIC":
            cta.fenced = True
            bar_idx = hk * K_BAR_STRIDE_U32
            line_id = (bar_idx * 4) // 64
            touched_bar_lines.setdefault(line_id, set()).add(hk)
            prev = bar[bar_idx]
            bar[bar_idx] = prev + 1
            if protocol == "bug_spin_wait":
                cta.is_last = h < k_heads
                cta.pc = "SPIN_WAIT"
                return True
            cta.is_last = prev == (peers - 1)
            if cta.is_last:
                cta.pc = "WRITEBACK_QK"
            else:
                cta.pc = "DONE"
                cta.done = True
            return True

        if cta.pc == "SPIN_WAIT":
            bar_idx = hk * K_BAR_STRIDE_U32
            if bar[bar_idx] < peers:
                cta.spin_count += 1
                return False  # stalled waiting for peer CTA
            cta.pc = "WRITEBACK_QK" if cta.is_last else "DONE"
            if cta.pc == "DONE":
                cta.done = True
            return True

        if cta.pc == "WRITEBACK_QK":
            # Verify no peer is still waiting to load old past[q/k]
            for peer_cta in ctas:
                if peer_cta.hk == hk and not peer_cta.loaded_past:
                    war_races += 1
            if sn_p != 0:
                if protocol == "bug_no_orig_snap":
                    for t in range(rows):
                        slot_p = snap_slot_index(sn_p, t)
                        if slot_p is not None:
                            for d in range(s_dim):
                                snap_past[slot_p][q_base + d] = cta.q_s[d][:]
                                snap_past[slot_p][k_base + d] = cta.k_s[d][:]
                else:
                    q_rep = [row[:] for row in cta.q_orig]
                    k_rep = [row[:] for row in cta.k_orig]
                    for t in range(rows):
                        slot_p = snap_slot_index(sn_p, t)
                        for d in range(s_dim):
                            cq, ck = q_base + d, k_base + d
                            q_rep[d] = [q_rep[d][1], q_rep[d][2], fx["qkv_gate"][t][cq]]
                            k_rep[d] = [k_rep[d][1], k_rep[d][2], fx["qkv_gate"][t][ck]]
                            if slot_p is not None:
                                snap_past[slot_p][cq] = q_rep[d][:]
                                snap_past[slot_p][ck] = k_rep[d][:]
            for d in range(s_dim):
                past_mem[q_base + d] = cta.q_s[d][:]
                past_mem[k_base + d] = cta.k_s[d][:]
                qk_written_epoch[q_base + d] += 1
                qk_written_epoch[k_base + d] += 1
            if protocol in ("bug_unsync_h_lt_k", "bug_forget_clear"):
                cta.pc = "DONE"
                cta.done = True
            else:
                cta.pc = "CLEAR_BAR"
            return True

        if cta.pc == "CLEAR_BAR":
            bar[hk * K_BAR_STRIDE_U32] = 0
            cta.pc = "DONE"
            cta.done = True
            return True

        return False

    # Build CTA scheduling order according to `schedule`
    steps = 0
    deadlocked = False
    max_steps = v_heads * (rows + 20)

    def run_serial_order(order: list[int]) -> None:
        nonlocal steps, deadlocked
        for h in order:
            cta = ctas[h]
            stall = 0
            while not cta.done:
                progressed = step_cta(cta)
                steps += 1
                if not progressed:
                    stall += 1
                    if stall >= 8:
                        deadlocked = True
                        return
                else:
                    stall = 0
                if steps > max_steps:
                    deadlocked = True
                    return

    if schedule == "single_sm_serial_fwd":
        run_serial_order(list(range(v_heads)))
    elif schedule == "single_sm_serial_rev":
        run_serial_order(list(range(v_heads - 1, -1, -1)))
    elif schedule == "A_then_B_per_group":
        order = [hk + p * k_heads for hk in range(k_heads) for p in range(peers)]
        run_serial_order(order)
    elif schedule == "B_then_A_per_group":
        order = [hk + p * k_heads for hk in range(k_heads) for p in range(peers - 1, -1, -1)]
        run_serial_order(order)
    elif schedule == "lockstep_interleaved":
        while any(not c.done for c in ctas):
            any_prog = False
            for c in ctas:
                if not c.done:
                    if step_cta(c):
                        any_prog = True
                    steps += 1
            if not any_prog or steps > max_steps:
                deadlocked = True
                break
    elif schedule == "adversarial_random_interleave":
        rng = random.Random(seed)
        no_prog = 0
        while any(not c.done for c in ctas):
            alive = [c for c in ctas if not c.done]
            c = rng.choice(alive)
            if step_cta(c):
                no_prog = 0
            else:
                no_prog += 1
            steps += 1
            if no_prog > len(alive) * 8 or steps > max_steps:
                deadlocked = True
                break
    else:
        raise ValueError(f"Unknown schedule {schedule!r}")

    q8_flat = []
    for t in range(rows):
        row_q8: list[tuple[int, int, list[int]]] = []
        for h in range(v_heads):
            row_q8.extend(q8_by_head[t][h])
        q8_flat.append(row_q8)

    bar_nonzero = sum(1 for x in bar if x != 0)
    cl_collisions = sum(1 for hks in touched_bar_lines.values() if len(hks) > 1)
    res = GdnRunResult(
        out=out, q8=q8_flat, past=clone_past(past_mem), state_bits=clone_state(state_mem),
        snap_past=snap_past, snap_state=snap_state,
    )
    return ConcurrencyAudit(
        result=res,
        deadlocked=deadlocked,
        war_races=war_races,
        bar_nonzero_slots=bar_nonzero,
        cacheline_collisions=cl_collisions,
        steps_executed=steps,
    )


# ---------------------------------------------------------------------------
# 4. Part 1: Math & State-Machine CCT Matrix (R2, R3, R4, R6)
# ---------------------------------------------------------------------------
def test_math_and_state_machine_cct() -> None:
    """Table-driven CCT across rows=1..8, snaps masks, output_sigmoid, q8, null snaps, and peer counts."""
    # Compact rows: (label, seed, k_heads, v_heads, s_dim, rows, snaps, out_sig, want_q8, snap_p, snap_s, zero_in, large_g)
    matrix = [
        ("r1_decode_nosnap_q8",     101, 4,  8,  32, 1, 0x00, True,  True,  True,  True,  False, False),
        ("r1_decode_snap1",         102, 4,  8,  32, 1, 0x01, True,  True,  True,  True,  False, False),
        ("r1_null_snap_past_mask",  103, 4,  8,  32, 1, 0x01, True,  False, False, True,  False, False),
        ("r2_window_snap01",        104, 4,  8,  32, 2, 0x01, True,  True,  True,  True,  False, False),
        ("r3_window_sparse_101",    105, 4,  8,  32, 3, 0x05, True,  True,  True,  True,  False, False),
        ("r4_window_sparse_0101",   106, 4,  8,  32, 4, 0x05, True,  True,  True,  True,  False, False),
        ("r5_window_asym_10110",    107, 4,  8,  32, 5, 0x16, True,  True,  True,  True,  False, False),
        ("r6_window_gap_001001",    108, 4,  8,  32, 6, 0x09, True,  False, True,  True,  False, False),
        ("r7_window_alt_1010101",   109, 4,  8,  32, 7, 0x55, True,  True,  True,  True,  False, False),
        ("r8_window_full_0xff",     110, 4,  8,  32, 8, 0xFF, True,  True,  True,  True,  False, False),
        ("r8_window_nosnap",        111, 4,  8,  32, 8, 0x00, True,  True,  True,  True,  False, False),
        ("r4_silu_gate_qwen35",     112, 4,  8,  32, 4, 0x05, False, True,  True,  True,  False, False),
        ("r4_zero_input_degen",     113, 4,  8,  32, 4, 0x0D, True,  True,  True,  True,  True,  False),
        ("r4_large_softplus_gt20",  114, 4,  8,  32, 4, 0x0D, True,  True,  True,  True,  False, True),
        ("peers1_k4_v4_r4_snap101", 115, 4,  4,  32, 4, 0x05, True,  True,  True,  True,  False, False),
        ("peers4_k4_v16_r4_101",    116, 4,  16, 32, 4, 0x05, True,  True,  True,  True,  False, False),
        ("qwen4_exact_k16_v32_r4",  117, 16, 32, 32, 4, 0x05, True,  True,  True,  True,  False, False),
    ]

    for (label, seed, kh, vh, sd, rows, snaps, out_sig, wq8, sp_on, ss_on, z_in, lg_g) in matrix:
        fx = make_gdn_fixture(seed, kh, vh, sd, rows, zero_input=z_in, large_gate=lg_g)
        ref = run_two_kernel_baseline(fx, snaps, out_sig, wq8, has_snap_past=sp_on, has_snap_state=ss_on)
        bar = [0] * (kh * K_BAR_STRIDE_U32)
        audit = simulate_mega_kernel(
            fx, snaps, out_sig, wq8,
            schedule="adversarial_random_interleave",
            bar=bar,
            past_mem=clone_past(fx["past0"]),
            state_mem=clone_state(fx["state0"]),
            has_snap_past=sp_on,
            has_snap_state=ss_on,
            seed=seed + 999,
        )
        assert not audit.deadlocked and audit.war_races == 0 and audit.bar_nonzero_slots == 0
        max_out, max_past, max_sp, st_d, ss_d, q8_d = compare_results(ref, audit.result)
        sig = (max_out <= 1e-6, max_past == 0.0, max_sp == 0.0, st_d == 0, ss_d == 0, q8_d == 0)
        assert sig == (True, True, True, True, True, True), (
            f"R6 math/state parity FAILED on {label}: "
            f"max_out={max_out:.3e}, max_past={max_past:.3e}, max_sp={max_sp:.3e}, "
            f"st_diff={st_d}, ss_diff={ss_d}, q8_diff={q8_d}"
        )

    # Full-dimension (s_dim=128 -> exact 4-way 16-block register tile) spot check on rows=1 & rows=2
    for kh_f, vh_f, rows, snaps in ((2, 4, 1, 0x01), (2, 4, 2, 0x03)):
        fx_full = make_gdn_fixture(404 + rows, kh_f, vh_f, K_HEAD_DIM, rows)
        ref_full = run_two_kernel_baseline(fx_full, snaps, True, True)
        bar_full = [0] * (kh_f * K_BAR_STRIDE_U32)
        aud_full = simulate_mega_kernel(
            fx_full, snaps, True, True, "B_then_A_per_group",
            bar_full, clone_past(fx_full["past0"]), clone_state(fx_full["state0"]),
        )
        assert not aud_full.deadlocked and aud_full.war_races == 0 and aud_full.bar_nonzero_slots == 0
        m_o, m_p, m_sp, sd, ssd, qd = compare_results(ref_full, aud_full.result)
        assert m_o <= 1e-6 and m_p == 0.0 and m_sp == 0.0 and sd == 0 and ssd == 0 and qd == 0

    # Window keep(k) rollback parity: run window(rows=8, snaps=0b01010101), rollback to snap_slot for k=3
    # (snap at t=2 -> slot 1) + replay token 3, compare against sequential single-token oracle!
    fx8 = make_gdn_fixture(777, 4, 8, 32, 8)
    snaps8 = 0b01010101  # snaps after t=0, 2, 4, 6
    bar8 = [0] * (4 * K_BAR_STRIDE_U32)
    aud8 = simulate_mega_kernel(
        fx8, snaps8, True, True, "single_sm_serial_rev",
        bar8, clone_past(fx8["past0"]), clone_state(fx8["state0"]),
    )
    # Restore after t=2 (3 tokens kept: t=0,1,2 -> slot_index(0b01010101, 2) == 1), then replay t=3
    slot_t2 = snap_slot_index(snaps8, 2)
    assert slot_t2 == 1
    fx_replay = dict(fx8)
    fx_replay["rows"] = 1
    fx_replay["qkv_gate"] = [fx8["qkv_gate"][3]]
    fx_replay["beta_alpha"] = [fx8["beta_alpha"][3]]
    fx_replay["past0"] = clone_past(aud8.result.snap_past[slot_t2])
    fx_replay["state0"] = clone_state(aud8.result.snap_state[slot_t2])
    aud_rep = simulate_mega_kernel(
        fx_replay, 0, True, True, "A_then_B_per_group",
        bar8, clone_past(fx_replay["past0"]), clone_state(fx_replay["state0"]),
    )
    # Compare against sequential 4-step (t=0..3) single-step baseline oracle
    seq_past = clone_past(fx8["past0"])
    seq_state = clone_state(fx8["state0"])
    seq_last = None
    for t in range(4):
        fx_t = dict(fx8)
        fx_t["rows"] = 1
        fx_t["qkv_gate"] = [fx8["qkv_gate"][t]]
        fx_t["beta_alpha"] = [fx8["beta_alpha"][t]]
        fx_t["past0"] = seq_past
        fx_t["state0"] = seq_state
        seq_last = run_two_kernel_baseline(fx_t, 0, True, True)
        seq_past = seq_last.past
        seq_state = seq_last.state_bits
    assert seq_last is not None
    m_o, m_p, _, sd, _, qd = compare_results(seq_last, aud_rep.result)
    assert m_o == 0.0 and m_p == 0.0 and sd == 0 and qd == 0, (
        f"keep(k) rollback parity mismatch: out={m_o}, past={m_p}, state={sd}, q8={qd}"
    )

    # R3 deterministic conv4 FMA order sensitivity proof (exact cancellation: (1+2^-23)^2 - (1+2^-22) == 2^-46 vs 0.0)
    s0, w0 = f32(-1.0), f32(1.0 + 2.0**-22)
    s1, w1 = f32(1.0 + 2.0**-23), f32(1.0 + 2.0**-23)
    s2, w2, v, w3 = f32(0.0), f32(0.0), f32(0.0), f32(0.0)
    det = conv4_fma_det(s0, s1, s2, v, w0, w1, w2, w3)
    naive = f32(f32(f32(s0 * w0) + f32(s1 * w1)) + f32(f32(s2 * w2) + f32(v * w3)))
    if hasattr(math, "fma"):
        assert det == f32(2.0**-46) and naive == 0.0 and det != naive, (
            f"Expected exact chained FMA 2^-46 != naive 0.0 (got det={det}, naive={naive})"
        )

    print(
        f"PASS: R2/R3/R4/R6 math & state-machine CCT matrix "
        f"({len(matrix)} cases + full Qwen4 16k/32v/128d + keep(k) rollback + FMA 1-ULP sensitivity)"
    )


# ---------------------------------------------------------------------------
# 5. Part 2: Concurrency Model Checking + 4 Explicit Counterexamples (R5, R7)
# ---------------------------------------------------------------------------
def test_concurrency_model_and_counterexamples() -> None:
    schedules = [
        "A_then_B_per_group",
        "B_then_A_per_group",
        "single_sm_serial_fwd",
        "single_sm_serial_rev",
        "lockstep_interleaved",
        "adversarial_random_interleave",
    ]
    peer_configs = [
        ("peers2_qwen4_16k_32v", 16, 32),
        ("peers4_4k_16v",        4,  16),
        ("peers1_4k_4v",         4,  4),
    ]

    # Multi-round Graph replay idempotency (3 consecutive rounds sharing the SAME bar[] WITHOUT memset!)
    checked = 0
    for pname, kh, vh in peer_configs:
        for sched in schedules:
            bar = [0] * (kh * K_BAR_STRIDE_U32)
            # Run 3 consecutive Graph-replayed steps (rows=1, rows=4 snaps=0b101, rows=8 snaps=0b11111111)
            cur_past = None
            cur_state = None
            ref_past = None
            ref_state = None
            for rnd, (rows, snaps) in enumerate(((1, 0), (4, 0x05), (8, 0xFF))):
                fx = make_gdn_fixture(900 + rnd * 31 + kh, kh, vh, 16, rows)
                if cur_past is not None:
                    fx["past0"] = clone_past(ref_past)
                    fx["state0"] = clone_state(ref_state)
                else:
                    cur_past = clone_past(fx["past0"])
                    cur_state = clone_state(fx["state0"])
                    ref_past = clone_past(fx["past0"])
                    ref_state = clone_state(fx["state0"])

                ref = run_two_kernel_baseline(fx, snaps, True, False)
                ref_past, ref_state = ref.past, ref.state_bits

                aud = simulate_mega_kernel(
                    fx, snaps, True, False, sched, bar, cur_past, cur_state,
                    protocol="last_arriver_exact", seed=1234 + rnd,
                )
                assert not aud.deadlocked, f"DEADLOCK under {pname}/{sched} round {rnd}"
                assert aud.war_races == 0, f"WAR RACE ({aud.war_races}) under {pname}/{sched} round {rnd}"
                assert aud.bar_nonzero_slots == 0, (
                    f"BAR LEAK ({aud.bar_nonzero_slots} non-zero) after {pname}/{sched} round {rnd}"
                )
                assert aud.cacheline_collisions == 0, f"64B cache-line false sharing under {pname}/{sched}"
                m_o, m_p, m_sp, sd, ssd, qd = compare_results(ref, aud.result)
                assert m_o <= 1e-6 and m_p == 0.0 and m_sp == 0.0 and sd == 0 and ssd == 0 and qd == 0, (
                    f"Parity failure under {pname}/{sched} round {rnd}: "
                    f"out={m_o}, past={m_p}, sp={m_sp}, st={sd}, ss={ssd}, q8={qd}"
                )
                checked += 1

    # ---- Explicit Counterexample Proofs (4 buggy protocols MUST fail loudly with exact fault mode) ----
    fx_ce = make_gdn_fixture(2026, 16, 32, 16, 4)
    ref_ce = run_two_kernel_baseline(fx_ce, 0x05, True, False)

    # CE1: Unsynchronized `h < k_heads` writeback -> WAR race under A_then_B (h=0..15 overwrite before h=16..31 read!)
    bar1 = [0] * (16 * K_BAR_STRIDE_U32)
    aud_ce1 = simulate_mega_kernel(
        fx_ce, 0x05, True, False, "A_then_B_per_group",
        bar1, clone_past(fx_ce["past0"]), clone_state(fx_ce["state0"]),
        protocol="bug_unsync_h_lt_k",
    )
    m_o1, _, _, _, _, _ = compare_results(ref_ce, aud_ce1.result)
    assert aud_ce1.war_races >= 16 and m_o1 > 1e-3, (
        f"CE1 FAILED to expose unsync WAR race: war_races={aud_ce1.war_races}, max_out={m_o1}"
    )

    # CE2: Spin-wait `while (bar[hk*16] < peers)` -> guaranteed DEADLOCK under 1-SM strict serial scheduling!
    bar2 = [0] * (16 * K_BAR_STRIDE_U32)
    aud_ce2 = simulate_mega_kernel(
        fx_ce, 0x05, True, False, "single_sm_serial_fwd",
        bar2, clone_past(fx_ce["past0"]), clone_state(fx_ce["state0"]),
        protocol="bug_spin_wait",
    )
    assert aud_ce2.deadlocked, "CE2 FAILED to prove 1-SM deadlock for spin-wait barrier!"

    # CE3: Forget to clear `bar[hk*16] = 0` -> Round 1 passes, Round 2 Graph replay DROPS past[q/k] writeback!
    bar3 = [0] * (16 * K_BAR_STRIDE_U32)
    p3 = clone_past(fx_ce["past0"])
    s3 = clone_state(fx_ce["state0"])
    aud_ce3_r1 = simulate_mega_kernel(fx_ce, 0x05, True, False, "lockstep_interleaved", bar3, p3, s3,
                                      protocol="bug_forget_clear")
    assert not aud_ce3_r1.deadlocked and aud_ce3_r1.bar_nonzero_slots == 16
    fx_ce_r2 = make_gdn_fixture(2027, 16, 32, 16, 4)
    fx_ce_r2["past0"] = clone_past(p3)
    fx_ce_r2["state0"] = clone_state(s3)
    ref_ce_r2 = run_two_kernel_baseline(fx_ce_r2, 0x05, True, False)
    aud_ce3_r2 = simulate_mega_kernel(fx_ce_r2, 0x05, True, False, "lockstep_interleaved", bar3, p3, s3,
                                      protocol="bug_forget_clear")
    _, m_p3, m_sp3, _, _, _ = compare_results(ref_ce_r2, aud_ce3_r2.result)
    assert m_p3 > 1e-2 and m_sp3 > 1e-2 and aud_ce3_r2.bar_nonzero_slots == 16, (
        f"CE3 FAILED to expose missed writeback on Graph replay 2: past_err={m_p3}, sp_err={m_sp3}"
    )

    # CE4: Forget to preserve orig_s0/1/2 -> snap_past slot 0 corrupted by final t=3 state!
    bar4 = [0] * (16 * K_BAR_STRIDE_U32)
    aud_ce4 = simulate_mega_kernel(
        fx_ce, 0x05, True, False, "lockstep_interleaved",
        bar4, clone_past(fx_ce["past0"]), clone_state(fx_ce["state0"]),
        protocol="bug_no_orig_snap",
    )
    _, _, m_sp4, _, _, _ = compare_results(ref_ce, aud_ce4.result)
    assert m_sp4 > 1e-2, f"CE4 FAILED to expose snap_past corruption without orig_s0/1/2: sp_err={m_sp4}"

    print(
        f"PASS: R5/R7 concurrency model checker ({checked} schedule x peer x Graph-replay runs) "
        "+ 4 explicit counterexample proofs (WAR, 1-SM deadlock, replay bar leak, orig_past corruption)"
    )


# ---------------------------------------------------------------------------
# 6. Part 3: Env-Gating & Dispatch CCT Matrix (R8, R9)
# ---------------------------------------------------------------------------
def test_mega_gating_cct() -> None:
    def dispatch_route(
        is_musa: bool,
        env_raw: str | None,
        env_mega: str | None,
        rows: int,
        k_heads: int,
        v_heads: int,
        s_dim: int,
        bar_ready: bool,
    ) -> str:
        raw_on = is_musa and not (env_raw is not None and env_raw.startswith("0"))
        if not raw_on:
            return "packed_head"
        mega_on = not (env_mega is not None and env_mega.startswith("0"))
        can_mega = (
            mega_on
            and bar_ready
            and s_dim == K_HEAD_DIM
            and 1 <= rows <= 8
            and k_heads > 0
            and k_heads <= 16
            and v_heads >= 16
            and (v_heads % k_heads == 0)
        )
        return "mega_single_kernel" if can_mega else "raw_fp16_two_kernel"

    gate_cases = [
        ("musa_default_r1",          True,  None, None, 1,  16, 32, 128, True,  "mega_single_kernel"),
        ("musa_default_r4_win",      True,  None, None, 4,  16, 32, 128, True,  "mega_single_kernel"),
        ("musa_default_r8_win",      True,  None, None, 8,  16, 32, 128, True,  "mega_single_kernel"),
        ("musa_mega_env0_off",       True,  None, "0",  1,  16, 32, 128, True,  "raw_fp16_two_kernel"),
        ("musa_mega_env1_on",        True,  "1",  "1",  4,  16, 32, 128, True,  "mega_single_kernel"),
        ("musa_raw_env0_packed",     True,  "0",  "1",  1,  16, 32, 128, True,  "packed_head"),
        ("musa_rows9_fallback",      True,  None, None, 9,  16, 32, 128, True,  "raw_fp16_two_kernel"),
        ("musa_nondiv_heads_fb",     True,  None, None, 1,  12, 32, 128, True,  "raw_fp16_two_kernel"),
        ("musa_kheads_gt16_fb",      True,  None, None, 1,  32, 32, 128, True,  "raw_fp16_two_kernel"),
        ("musa_bar_unavail_fb",      True,  None, None, 1,  16, 32, 128, False, "raw_fp16_two_kernel"),
        ("cuda_isolated_packed",     False, None, None, 1,  16, 32, 128, True,  "packed_head"),
        ("cuda_env1_still_isolated", False, "1",  "1",  4,  16, 32, 128, True,  "packed_head"),
    ]
    for label, musa, er, em, rows, kh, vh, sd, br, expected in gate_cases:
        got = dispatch_route(musa, er, em, rows, kh, vh, sd, br)
        assert got == expected, f"R8/R9 gate CCT {label} mismatch: got {got!r}, expected {expected!r}"
    print(f"PASS: R8/R9 mega dispatch & fail-closed fallback CCT matrix ({len(gate_cases)} subsets)")


# ---------------------------------------------------------------------------
# 7. Part 4: C++ Source Contract Static Verification (R1..R9)
# ---------------------------------------------------------------------------
def strip_comments(code: str) -> str:
    code = re.sub(r"/\*[\s\S]*?\*/", " ", code)
    code = re.sub(r"//[^\n]*", "", code)
    return code


def eval_ifdef_slice(src: str, defines: set[str]) -> str:
    out: list[str] = []
    stack: list[tuple[bool, bool, bool]] = []
    known = {
        "__MUSA_BUILD__",
        "__HIP_PLATFORM_AMD__",
        "__CUDACC__",
        "__HIPCC__",
        "STRATA_USE_HIP",
        "STRATA_GPU_METAL",
    }

    def is_active() -> bool:
        return all(x[2] for x in stack)

    def eval_expr(expr: str) -> bool | None:
        expr = expr.strip()
        tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expr)) - {"defined"}
        if not tokens or not tokens.issubset(known):
            return None
        py_expr = re.sub(
            r"defined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)",
            lambda m: "True" if m.group(1) in defines else "False",
            expr,
        )
        py_expr = re.sub(
            r"defined\s+([A-Za-z_][A-Za-z0-9_]*)",
            lambda m: "True" if m.group(1) in defines else "False",
            py_expr,
        )
        for tok in known:
            py_expr = re.sub(rf"\b{tok}\b", "True" if tok in defines else "False", py_expr)
        py_expr = py_expr.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
        try:
            return bool(eval(py_expr, {"__builtins__": {}}, {}))
        except Exception:
            return None

    for line in src.splitlines(keepends=True):
        s = line.lstrip()
        if s.startswith("#"):
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                if kw in ("ifdef", "ifndef", "if"):
                    parent = is_active()
                    if kw == "ifdef":
                        val = eval_expr(f"defined({rest.split()[0]})") if rest else None
                    elif kw == "ifndef":
                        val = eval_expr(f"!defined({rest.split()[0]})") if rest else None
                    else:
                        val = eval_expr(rest)
                    if val is None:
                        stack.append((parent, False, parent))
                    else:
                        cur = parent and val
                        stack.append((parent, cur, cur))
                elif kw == "elif" and stack:
                    parent, taken, _ = stack.pop()
                    val = eval_expr(rest)
                    if val is None:
                        stack.append((parent, taken, parent))
                    else:
                        cur = parent and (not taken) and val
                        stack.append((parent, taken or cur, cur))
                elif kw == "else" and stack:
                    parent, taken, _ = stack.pop()
                    cur = parent and (not taken)
                    stack.append((parent, True, cur))
                elif kw == "endif" and stack:
                    stack.pop()
                continue
        if is_active():
            out.append(line)
    return "".join(out)


def extract_brace_block(src: str, anchor: str, start_pos: int = 0) -> str:
    idx = src.find(anchor, start_pos)
    assert idx != -1, f"Missing anchor {anchor!r}"
    brace = src.find("{", idx)
    assert brace != -1, f"Missing opening '{{' after {anchor!r}"
    depth = 0
    i = brace
    in_str = False
    esc = False
    while i < len(src):
        ch = src[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return src[idx : i + 1]
        i += 1
    raise AssertionError(f"Unclosed brace block for {anchor!r}")


def assert_zero_local_arrays(kernel_body: str, kernel_name: str) -> None:
    clean = strip_comments(kernel_body)
    open_b = clean.find("{")
    body = clean[open_b + 1 :] if open_b != -1 else clean
    decl_re = re.compile(
        r"(?<!__shared__\s)"
        r"\b(?:float|double|int|unsigned|uint8_t|uint16_t|uint32_t|uint64_t|int8_t|int16_t|int32_t|"
        r"int64_t|__half|__half2|half|half2|uint2|uint4|float2|float4|std::uint16_t|std::uint32_t)\s+"
        r"[A-Za-z_]\w*\s*\[[^\]]+\]"
    )
    for m in decl_re.finditer(body):
        line_start = body.rfind("\n", 0, m.start()) + 1
        line_prefix = body[line_start : m.start()]
        if "__shared__" in line_prefix or "static" in line_prefix or "constexpr" in line_prefix:
            continue
        raise AssertionError(
            f"R1 LMEM VIOLATION in {kernel_name}: local stack array forbidden (0 B LMEM): "
            f"{body[line_start : m.end() + 16].strip()!r}"
        )


def check_source_contracts(files: dict[str, str]) -> None:
    seams_raw = files["seams_qwen4.cpp"]
    hpp_raw = files["gdn_leap_gpu.hpp"]
    hip_raw = files["gdn_leap.hip"]

    seams_musa = strip_comments(eval_ifdef_slice(seams_raw, {"__MUSA_BUILD__"}))
    seams_cuda = strip_comments(eval_ifdef_slice(seams_raw, {"__CUDACC__"}))
    seams_hip = strip_comments(eval_ifdef_slice(seams_raw, {"__HIP_PLATFORM_AMD__", "STRATA_USE_HIP"}))
    hpp_musa = strip_comments(eval_ifdef_slice(hpp_raw, {"__MUSA_BUILD__"}))
    hpp_cuda = strip_comments(eval_ifdef_slice(hpp_raw, {"__CUDACC__"}))
    hip_musa = strip_comments(eval_ifdef_slice(hip_raw, {"__MUSA_BUILD__"}))
    hip_cuda = strip_comments(eval_ifdef_slice(hip_raw, {"__CUDACC__"}))
    hip_amd = strip_comments(eval_ifdef_slice(hip_raw, {"__HIP_PLATFORM_AMD__", "STRATA_USE_HIP"}))

    kname = "leap_q4_gdn_raw_fp16_mega_head32_512_musa_kernel"

    # ---- R1: Mega kernel presence + __launch_bounds__(512) + 0 B LMEM ----
    km = re.search(
        rf"__global__\s+void\s+__launch_bounds__\(\s*512\s*(?:,\s*\d+\s*)?\)\s+{kname}\s*\(",
        hip_musa,
    )
    assert km, (
        f"R1 VIOLATION: gdn_leap.hip (__MUSA_BUILD__) missing "
        f"`__global__ void __launch_bounds__(512) {kname}(...)`"
    )
    kblock = extract_brace_block(hip_musa, km.group(0))
    open_brace = kblock.find("{")
    kparams = kblock[:open_brace]
    kbody = kblock[open_brace:]
    assert_zero_local_arrays(kblock, kname)

    # ---- R3: Zero qkv_tmp/alpha_tmp/beta_tmp dependency + deterministic conv4 FMA order ----
    for forbidden_tmp in ("qkv_tmp", "alpha_tmp", "beta_tmp"):
        assert not re.search(rf"\b{forbidden_tmp}\b", kparams), (
            f"R3 VIOLATION: {kname} must eliminate {forbidden_tmp} DRAM round-trip, not take it as a parameter"
        )
    assert re.search(
        r"fmaf\s*\([^;]*fmaf\s*\([^;]*fmaf\s*\([^;]*__fmul_rn\s*\(",
        kbody,
    ), (
        f"R3 VIOLATION in {kname}: conv4 must use deterministic "
        "`fmaf(v, w3, fmaf(s2, w2, fmaf(s1, w1, __fmul_rn(s0, w0))))` order"
    )
    assert re.search(r"\brsqrtf\s*\(", kbody) and re.search(r"dev_sigmoid\s*\(", kbody), (
        f"R3 VIOLATION in {kname}: missing inline SiLU + Q/K L2 rsqrtf normalization"
    )
    assert re.search(r"beta_alpha", kparams) and re.search(r"conv_w", kparams) and re.search(r"\bpast\b", kparams), (
        f"R3 VIOLATION in {kname}: must read qkv_gate, beta_alpha, conv_w, past directly"
    )

    # ---- R2: Exact head mapping hk = h % k_heads (FORBID h / 2 or h >> 1) & peers = v_heads / k_heads ----
    assert re.search(r"\b\w+\s*%\s*k_heads\b", kbody), (
        f"R2 VIOLATION in {kname}: must map key head via `h % k_heads`"
    )
    assert not re.search(r"\bhk\s*=\s*\w+\s*(?:/\s*2|>>\s*1)\b", kbody), (
        f"R2 VIOLATION in {kname}: FORBIDDEN wrong head map `h / 2` or `h >> 1` (must be `h % k_heads`)"
    )
    assert re.search(r"v_heads\s*/\s*k_heads|\bpeers\b", kbody), (
        f"R2/R5 VIOLATION in {kname}: must derive peer group size `peers = v_heads / k_heads`"
    )

    # ---- R4: Preserve initial past (orig_s0/1/2, orig_ps0/1/2, etc.) for rows > 1 && snap_past replay ----
    orig_vars = set(
        re.findall(
            r"\b(?:(?:orig|init|saved|base|start)_?(?:[qkp]_?s?|s_?)([012])|(?:[qkp]_?s?|s)([012])_?(?:orig|init|saved|base|start))\b",
            kbody,
            flags=re.I,
        )
    )
    orig_digits = {a or b for a, b in orig_vars}
    assert orig_digits == {"0", "1", "2"}, (
        f"R4 VIOLATION in {kname}: must preserve initial past registers (e.g. orig_s0/orig_s1/orig_s2 or "
        f"orig_ps0/orig_ps1/orig_ps2) before loop for rows>1 snap_past replay; found digits={sorted(orig_digits)}"
    )
    assert re.search(r"leap_snap_of\s*\(\s*snap_past\b", kbody), (
        f"R4 VIOLATION in {kname}: must write snap_past via leap_snap_of(snap_past, ...)"
    )
    assert re.search(r"leap_snap_of\s*\(\s*snap_state", kbody), (
        f"R6 VIOLATION in {kname}: must write snap_state via leap_snap_of(snap_state..., ...)"
    )

    # ---- R5: Spin-free, deadlock-free, 64B cache-line strided last-arriver writeback ----
    assert re.search(r"(?:__threadfence|__musa_barrier_slc)\s*\(\s*\)", kbody), (
        f"R5 VIOLATION in {kname}: missing `__musa_barrier_slc()` / `__threadfence()` before last-arriver atomicAdd"
    )
    m_atomic = re.search(r"atomicAdd\s*\(\s*([^,\n]+),\s*1u?\s*\)", kbody)
    assert m_atomic, (
        f"R5 VIOLATION in {kname}: missing `atomicAdd(&bar[hk * 16], 1u)` last-arriver arrival counter"
    )
    bar_expr = m_atomic.group(1)
    # Require 64B cache-line stride (* 16 or << 4) on barrier index (anti false-sharing)
    has_stride16 = bool(
        re.search(r"(?:\*\s*16\w*|<<\s*4\b)", bar_expr)
        or re.search(r"\bbar\w*\s*(?:\+\s*|\[\s*)[^;\]]*(?:\*\s*16\w*|<<\s*4\b)", kbody)
        or re.search(r"k\w*BarStride\w*\s*=\s*16\b", hip_musa)
    )
    assert has_stride16, (
        f"R5 VIOLATION in {kname}: barrier index must use 64B cache-line stride (`* 16` or `<< 4`) "
        f"to prevent false sharing; saw atomicAdd target {bar_expr!r}"
    )
    # Must check prev == peers - 1 (or prev + 1 == peers), allowing C++ static_cast / unsigned casts
    cast_opt = r"(?:static_cast\s*<[^>]+>\s*\(\s*|\(\s*|unsigned\s*\(\s*|std::uint32_t\s*\(\s*|uint32_t\s*\(\s*)?"
    assert re.search(
        rf"==\s*{cast_opt}(?:peers|v_heads\s*/\s*k_heads)\s*-\s*1u?\b"
        rf"|\+\s*1u?\s*==\s*{cast_opt}(?:peers|v_heads\s*/\s*k_heads)\b",
        kbody,
    ), f"R5 VIOLATION in {kname}: missing last-arriver predicate (`prev == peers - 1`)"

    # Must reset bar slot to 0 on last arriver (MUSA Graph replay idempotency!)
    post_atomic = kbody[m_atomic.end() :]
    has_bar_clear = bool(
        re.search(r"\b\w*bar\w*\s*\[[^\]]+\]\s*=\s*0u?\s*;", post_atomic, flags=re.I)
        or re.search(r"\*\s*\w*bar\w*\s*=\s*0u?\s*;", post_atomic, flags=re.I)
        or re.search(r"atomicExch\s*\([^,]+,\s*0u?\s*\)", post_atomic)
    )
    assert has_bar_clear, (
        f"R5 VIOLATION in {kname}: last arriver MUST reset barrier slot to 0u for Graph replay idempotency!"
    )
    # Must replay snap_past in post-atomic last-arriver section (not mid-loop for Q/K!)
    assert re.search(r"leap_snap_of\s*\(\s*snap_past\b", post_atomic), (
        f"R4/R5 VIOLATION in {kname}: last-arriver post-atomic section must replay snap_past for Q/K channels"
    )
    # STRICTLY FORBID spin-wait loops on barrier (deadlocks on 1-SM or constrained scheduling!)
    assert not re.search(
        r"\bwhile\s*\([^)]*(?:bar|arr|atomicAdd|atomicCAS|volatile)",
        kbody,
        flags=re.I,
    ), f"R5 DEADLOCK VIOLATION in {kname}: spin-wait loop on barrier is FORBIDDEN!"

    # ---- R6: Raw-FP16 recurrence + RMSNorm + output_gate + out_q8 fused ----
    assert re.search(r"raw_fp16_dot8_decay|__half2float|__half2", kbody), (
        f"R6 VIOLATION in {kname}: must perform Raw-FP16 state recurrence"
    )
    assert "o_norm" in kbody and re.search(r"dev_output_gate|output_sigmoid", kbody), (
        f"R6 VIOLATION in {kname}: must fuse RMSNorm * o_norm * output_gate(z, output_sigmoid)"
    )
    assert re.search(r"out_q8|out_xq|LeapQ8Block", kbody), (
        f"R6 VIOLATION in {kname}: must support fused optional out_q8 output quantization"
    )

    # ---- R8: HERD_MUSA_GDN_MEGA_FUSED env toggle (opt-in =1 on MUSA per S80 A/B) + launch + fallback ----
    combined_musa = hip_musa + "\n" + seams_musa
    assert "HERD_MUSA_GDN_MEGA_FUSED" in combined_musa, (
        "R8 VIOLATION: missing `HERD_MUSA_GDN_MEGA_FUSED` env toggle in MUSA slice of gdn_leap.hip / seams_qwen4.cpp"
    )
    env_idx = combined_musa.index("HERD_MUSA_GDN_MEGA_FUSED")
    env_win = combined_musa[max(0, env_idx - 120) : env_idx + 400]
    assert re.search(
        r"return\s+v\s*&&\s*(?:v\s*\[0\]\s*==\s*'1'|std::strcmp\s*\(\s*v\s*,\s*\"1\"\s*\)\s*==\s*0)",
        env_win,
    ), "R8 VIOLATION: HERD_MUSA_GDN_MEGA_FUSED must default OFF (opt-in '1' only per S80 A/B)"
    assert not re.search(
        r"v\s*\[0\]\s*(?:==\s*'0'|!=\s*'0')|strcmp\s*\(\s*v\s*,\s*\"0\"\s*\)",
        env_win,
    ), "R8 VIOLATION: HERD_MUSA_GDN_MEGA_FUSED must NOT default ON (causes +0.45 ms/step regression on S80)"

    # Verify kernel launch uses grid=v_heads (32 CTAs) and block=512T, while keeping 2-kernel fallback!
    assert re.search(
        rf"{kname}(?:<[^>]+>)?\s*<<<\s*(?:dim3\(\s*)?v_heads\b[^,]*,\s*512\b",
        hip_musa,
    ), f"R1/R8 VIOLATION: {kname} must launch with grid=v_heads (32 CTAs) and block=512T"
    assert "leap_q4_gdn_raw_fp16_head32_512_musa_kernel" in hip_musa, (
        "R8 VIOLATION: two-kernel Raw-FP16 fallback path must remain intact when HERD_MUSA_GDN_MEGA_FUSED=0"
    )

    # Verify seams_qwen4.cpp wires to a declared Raw-FP16 / mega entry point in gdn_leap_gpu.hpp
    assert re.search(r"leap_q4_gdn_raw_fp16_decode_fused\s*\(", seams_musa) and re.search(
        r"void\s+leap_q4_gdn_raw_fp16_decode_fused\s*\(", hpp_musa
    ), "R8 VIOLATION: seams_qwen4.cpp / gdn_leap_gpu.hpp Raw-FP16 decode entry point mismatch"

    # ---- R8b: Cold-start Whole-Pass MUSA Graph capture barrier-prewarm invariant ----
    # If pair_bar is lazily allocated via cudaMalloc/hipMalloc and returns nullptr during stream capture,
    # a 1-token cold start entering sym_pp_exec_graph before any prefill would permanently capture the
    # 2-kernel fallback graph unless seams_qwen4.cpp prewarms the barrier during load/recurrent()!
    uses_lazy_capture_null_bar = bool(
        re.search(r"leap_gdn_stream_is_capturing\s*\([^)]*\)\s*\)\s*return\s+nullptr\s*;", hip_musa)
    )
    if uses_lazy_capture_null_bar:
        rec_body = extract_brace_block(seams_musa, "std::size_t recurrent(") if "std::size_t recurrent(" in seams_musa else seams_musa
        has_load_prewarm = bool(
            re.search(r"prewarm\w*bar|bar\w*prewarm|pair_bar|mega\w*prewarm|raw_fp16\w*prewarm", rec_body, flags=re.I)
            or re.search(r"prewarm\w*bar|bar\w*prewarm|mega\w*prewarm|raw_fp16\w*prewarm", seams_musa, flags=re.I)
        )
        assert has_load_prewarm, (
            "R8b COLD-GRAPH BUG: gdn_leap.hip lazily allocates pair_bar and returns nullptr when "
            "leap_gdn_stream_is_capturing(stream) is true, yet seams_qwen4.cpp never prewarms pair_bar "
            "at load/recurrent() time — a 1-token cold prompt entering Whole-Pass MUSA Graph capture "
            "will permanently record the 2-kernel fallback instead of the fused Mega kernel!"
        )

    # ---- R9: Strict __MUSA_BUILD__ platform isolation (zero CUDA/HIP leakage) ----
    for label, slice_txt in (
        ("gdn_leap.hip CUDA", hip_cuda),
        ("gdn_leap.hip HIP", hip_amd),
        ("seams_qwen4.cpp CUDA", seams_cuda),
        ("seams_qwen4.cpp HIP", seams_hip),
        ("gdn_leap_gpu.hpp CUDA", hpp_cuda),
    ):
        assert kname not in slice_txt, f"R9 VIOLATION: {kname} leaked into {label} slice"
        assert "HERD_MUSA_GDN_MEGA_FUSED" not in slice_txt, (
            f"R9 VIOLATION: HERD_MUSA_GDN_MEGA_FUSED leaked into {label} slice"
        )


# ---------------------------------------------------------------------------
# 8. Part 5: 10 Adversarial Negative Mutation Self-Checks (R10)
# ---------------------------------------------------------------------------
def _build_minimal_synthetic_green_fixture() -> dict[str, str]:
    """Minimal syntactically faithful fixture used ONLY while real source is RED (TDD pre-impl)."""
    seams = """
#if defined(__MUSA_BUILD__)
std::size_t recurrent(const Qwen4* e) {
    leap_gdn_raw_fp16_prewarm_barrier(e->k_heads_, nullptr);
    return 0;
}
void gdn(Qwen4* e, Qwen4::Block& b, int n) {
    leap_q4_gdn_raw_fp16_decode_fused(e->qkv_gate_, e->beta_alpha_, b.conv, b.past,
        e->qkv_, e->alpha_, e->beta_, b.dt, b.a, b.s, b.o_norm, e->gated_, nullptr,
        128, 32, 16, n, 1e-6f, e->st_, nullptr, nullptr, 0, 0, true);
}
#endif
"""
    hpp = """
#if defined(__MUSA_BUILD__)
void leap_gdn_raw_fp16_prewarm_barrier(int k_heads, void* stream = nullptr);
void leap_q4_gdn_raw_fp16_decode_fused(const float* qkv_gate, const float* beta_alpha,
    const float* conv_w, float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
    const float* dt, const float* a, float* state_fp16, const float* o_norm, float* out,
    void* out_xq, int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
    float* snap_past, float* snap_state, std::size_t stride, unsigned snaps, bool output_sigmoid);
#endif
"""
    hip = """
#if defined(__MUSA_BUILD__)
static bool musa_gdn_mega_fused_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_MEGA_FUSED");
        return !(v && v[0] == '0');
    }();
    return on;
}

static unsigned* musa_gdn_pair_barrier(int k_heads, void* stream) {
    if (stream && leap_gdn_stream_is_capturing(stream)) return nullptr;
    return nullptr;
}

__global__ void __launch_bounds__(512) leap_q4_gdn_raw_fp16_mega_head32_512_musa_kernel(
    const float* __restrict__ qkv_gate,
    const float* __restrict__ beta_alpha,
    const float* __restrict__ conv_w,
    float* __restrict__ past,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    float* __restrict__ state_fp16,
    const float* __restrict__ o_norm,
    float* __restrict__ out,
    void* __restrict__ out_q8,
    unsigned* __restrict__ bar,
    int k_heads, int v_heads, int rows, float eps, bool output_sigmoid,
    float* __restrict__ snap_past, float* __restrict__ snap_state,
    std::size_t stride, unsigned snaps) {
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int hk = h % k_heads;
    const int peers = v_heads / k_heads;
    __shared__ float s_q[128];
    __shared__ int s_is_last;
    float s0 = past[0], s1 = past[1], s2 = past[2];
    const float orig_s0 = s0, orig_s1 = s1, orig_s2 = s2;
    float sum = fmaf(qkv_gate[0], conv_w[3], fmaf(s2, conv_w[2], fmaf(s1, conv_w[1], __fmul_rn(s0, conv_w[0]))));
    float y = sum * dev_sigmoid(sum) * rsqrtf(sum * sum + eps);
    float pred = raw_fp16_dot8_decay(uint4{}, 1.0f, s_q);
    float val = pred * o_norm[0] * dev_output_gate(y, output_sigmoid);
    if (out_q8) { auto* qb = static_cast<LeapQ8Block*>(out_q8); (void)qb; }
    if (float* ds = leap_snap_of(snap_state, stride, snaps, 0)) ds[0] = val;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const unsigned prev = atomicAdd(&bar[hk * 16], 1u);
        s_is_last = (prev == unsigned(peers - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last) {
        if (snap_past && snaps) {
            float r0 = orig_s0, r1 = orig_s1, r2 = orig_s2;
            for (int t = 0; t < rows; ++t) {
                if (float* sp = leap_snap_of(snap_past, stride, snaps, t)) {
                    sp[0] = r0; sp[1] = r1; sp[2] = r2;
                }
            }
        }
        past[0] = s0; past[1] = s1; past[2] = s2;
        __syncthreads();
        if (tid == 0) bar[hk * 16] = 0u;
    }
}

void leap_q4_gdn_raw_fp16_decode_fused(...) {
    if (musa_gdn_mega_fused_enabled()) {
        leap_q4_gdn_raw_fp16_mega_head32_512_musa_kernel<<<v_heads, 512, 0, st>>>();
        return;
    }
    leap_q4_gdn_raw_fp16_head32_512_musa_kernel<<<v_heads, 512, 0, st>>>();
}
#endif
"""
    return {"seams_qwen4.cpp": seams, "gdn_leap_gpu.hpp": hpp, "gdn_leap.hip": hip}


def test_adversarial_mutation_self_checks(files: dict[str, str]) -> None:
    good = dict(files)
    using_real = True
    try:
        check_source_contracts(good)
    except AssertionError:
        using_real = False
        good = _build_minimal_synthetic_green_fixture()
        check_source_contracts(good)

    kname = "leap_q4_gdn_raw_fp16_mega_head32_512_musa_kernel"

    def mutate_in_mega_kernel(src: str, fn: Callable[[str], str]) -> str:
        km = re.search(rf"__global__\s+void\s+__launch_bounds__\([^)]*\)\s+{kname}\s*\(", src)
        assert km, f"Cannot locate {kname} for mutation"
        blk = extract_brace_block(src, km.group(0))
        new_blk = fn(blk)
        return src.replace(blk, new_blk, 1)

    mutations: list[tuple[str, str, Callable[[str], str]]] = [
        (
            "drop_threadfence",
            "gdn_leap.hip",
            lambda s: mutate_in_mega_kernel(s, lambda b: re.sub(r"(?:__threadfence|__musa_barrier_slc)\s*\(\s*\)\s*;", "", b)),
        ),
        (
            "forget_clear_bar",
            "gdn_leap.hip",
            lambda s: mutate_in_mega_kernel(
                s,
                lambda b: re.sub(
                    r"\b\w*bar\w*\s*\[[^\]]+\]\s*=\s*0u?\s*;|atomicExch\s*\([^,]+,\s*0u?\s*\)\s*;",
                    "/* leaked bar */",
                    b,
                    flags=re.I,
                ),
            ),
        ),
        (
            "inject_local_array_lmem",
            "gdn_leap.hip",
            lambda s: mutate_in_mega_kernel(
                s,
                lambda b: b.replace("{", "{\n    float spill[4];\n", 1),
            ),
        ),
        (
            "drop_orig_past_save",
            "gdn_leap.hip",
            lambda s: mutate_in_mega_kernel(
                s,
                lambda b: re.sub(
                    r"\b(?:(?:orig|init|saved|base|start)_?(?:[qkp]_?s?|s_?)[012]|(?:[qkp]_?s?|s)[012]_?(?:orig|init|saved|base|start))\b",
                    "stale_reg",
                    b,
                    flags=re.I,
                ),
            ),
        ),
        (
            "remove_env_gate",
            "gdn_leap.hip",
            lambda s: s.replace("HERD_MUSA_GDN_MEGA_FUSED", "HERD_REMOVED_TOGGLE"),
        ),
        (
            "env_defaults_on",
            "gdn_leap.hip",
            lambda s: re.sub(
                r"(HERD_MUSA_GDN_MEGA_FUSED\"[^\n]*\n)[\s\S]{0,180}?(return\s+[^;]+;)",
                r"\1    return !(v && v[0] == '0');",
                s,
                count=1,
            ),
        ),
        (
            "drop_cacheline_stride16",
            "gdn_leap.hip",
            lambda s: mutate_in_mega_kernel(
                s,
                lambda b: re.sub(r"(?:\*\s*16\w*|<<\s*4\b)", "* 1", b),
            ),
        ),
        (
            "inject_spin_wait_deadlock",
            "gdn_leap.hip",
            lambda s: mutate_in_mega_kernel(
                s,
                lambda b: re.sub(
                    r"(atomicAdd\s*\([^;]+;)",
                    r"\1\n    while (bar[hk * 16] < unsigned(peers)) {}",
                    b,
                    count=1,
                ),
            ),
        ),
        (
            "wrong_head_map_div2",
            "gdn_leap.hip",
            lambda s: mutate_in_mega_kernel(
                s,
                lambda b: re.sub(r"\b(\w+)\s*%\s*k_heads\b", r"\1 / 2", b),
            ),
        ),
        (
            "drop_deterministic_conv4_fma",
            "gdn_leap.hip",
            lambda s: mutate_in_mega_kernel(
                s,
                lambda b: b.replace("__fmul_rn", "naive_mul"),
            ),
        ),
    ]
    if re.search(r"leap_gdn_stream_is_capturing\s*\([^)]*\)\s*\)\s*return\s+nullptr\s*;", good["gdn_leap.hip"]):
        mutations.append(
            (
                "drop_cold_graph_prewarm",
                "seams_qwen4.cpp",
                lambda s: re.sub(
                    r"\b\w*(?:prewarm\w*bar|bar\w*prewarm|pair_bar|mega\w*prewarm|raw_fp16\w*prewarm)\w*\b",
                    "no_prewarm_noop",
                    s,
                    flags=re.I,
                ),
            )
        )

    for name, fname, mutate in mutations:
        mutated = dict(good)
        # Special case: env gate may live in seams_qwen4.cpp instead of gdn_leap.hip
        target_file = fname
        if name in ("remove_env_gate", "env_defaults_off") and "HERD_MUSA_GDN_MEGA_FUSED" not in good[fname]:
            target_file = "seams_qwen4.cpp"
        mutated[target_file] = mutate(good[target_file])
        assert mutated[target_file] != good[target_file], (
            f"Mutation {name!r} was a no-op on {target_file}!"
        )
        caught = False
        try:
            check_source_contracts(mutated)
        except AssertionError:
            caught = True
        assert caught, f"ADVERSARIAL SELF-CHECK FAILURE: mutation {name!r} on {target_file} was NOT caught!"

    tag = "real repo" if using_real else "synthetic GREEN fixture (repo currently RED)"
    print(f"PASS: All {len(mutations)} adversarial negative mutations caught loudly ({tag})")


def main() -> int:
    test_math_and_state_machine_cct()
    test_concurrency_model_and_counterexamples()
    test_mega_gating_cct()
    files = {
        "seams_qwen4.cpp": SEAMS_Q4.read_text(encoding="utf-8"),
        "gdn_leap_gpu.hpp": GDN_HPP.read_text(encoding="utf-8"),
        "gdn_leap.hip": GDN_HIP.read_text(encoding="utf-8"),
    }
    test_adversarial_mutation_self_checks(files)
    check_source_contracts(files)
    print("PASS: Wave K Route 2A (MUSA Single-Kernel Fused GDN Mega) ALL CHECKS GREEN!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
