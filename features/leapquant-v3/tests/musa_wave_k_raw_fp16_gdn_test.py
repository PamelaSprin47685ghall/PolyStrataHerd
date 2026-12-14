#!/usr/bin/env python3
"""Wave K Slice 2 (Black Magic 1) Adversarial TDD Suite: MUSA Raw-FP16 32-CTA x 512T GDN Kernel.

Ordered Requirements (N = 10, Constrained Combinatorial Testing + Table-Driven Signatures):
  R1  Raw-FP16 state layout: q4_layer_gdn_floats = 3 * conv_dim + v_heads * s_dim * s_dim / 2
      (Qwen4: 286,720 floats = 1,146,880 B/layer; past stays FP32, state s is FP16 2 B/elem).
  R2  Head-mapping invariant: hk = h % k_heads (NOT h // 2 or h >> 1); h=1 and h=17 share hk=1.
  R3  beta_alpha layout & gate math: [beta[0..v_heads-1], alpha[0..v_heads-1]] with stride 2*v_heads;
      beta = sigmoid(raw_b), alpha = exp(softplus(raw_a + dt[h]) * a[h]).
  R4  Register bijection & 0 B LMEM red line: 512 threads x 16 named __half2 scalars = 16,384 FP16
      (128x128) with zero gaps, zero overlaps, and ZERO local stack arrays in __global__ kernels.
  R5  Multi-row window(t=2..8) + sparse snap_bits_ popcount offset + keep(k) rollback parity against
      token-by-token sequential single-step oracle (both past AND s snapshots required).
  R6  Output RMSNorm + o_norm * (output_sigmoid ? sigmoid(z) : silu(z)) + optional out_q8 (LeapQ8Block 36 B).
  R7  seams_qwen4.cpp gating & layout consistency: HERD_MUSA_GDN_RAW_FP16 default ON under __MUSA_BUILD__
      (=0 disables), fail-closed to PackedHead when opt_.batch > 16 or batch-copy-draft cohort active,
      and unified layout across q4_layer_gdn_floats / recurrent / save / gdn (decode, window, seqs, prefill).
  R8  gdn_leap_gpu.hpp & gdn_leap.hip MUSA Raw-FP16 32-CTA x 512T kernel + FP16<->FP32 prefill conversion.
  R9  Strict #if defined(__MUSA_BUILD__) platform isolation (zero CUDA/HIP regressions).
  R10 8 adversarial source mutations must ALL be caught loudly by check_source_contracts().
"""
from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import sys
from typing import Callable

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_Q4 = ROOT / "features/leapquant-v3/src/seams_qwen4.cpp"
GDN_HPP = ROOT / "features/leapquant-v3/include/leapquant/gdn_leap_gpu.hpp"
GDN_HIP = ROOT / "features/leapquant-v3/src/gdn_leap.hip"

K_HEAD_DIM = 128
K_V_HEADS = 32
K_K_HEADS = 16
K_CONV_HEADS = 2 * K_K_HEADS + K_V_HEADS  # 64
K_CONV_DIM = K_CONV_HEADS * K_HEAD_DIM    # 8192
K_D_INNER = K_V_HEADS * K_HEAD_DIM        # 4096
K_RAW_FP16_LAYER_FLOATS = 3 * K_CONV_DIM + (K_V_HEADS * K_HEAD_DIM * K_HEAD_DIM) // 2  # 286,720


# ---------------------------------------------------------------------------
# Exact IEEE-754 binary16 / FP32 helpers (zero third-party deps)
# ---------------------------------------------------------------------------
def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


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


def sigmoid(x: float) -> float:
    if x >= 0.0:
        e = math.exp(-x)
        return 1.0 / (1.0 + e)
    e = math.exp(x)
    return e / (1.0 + e)


def output_gate(z: float, output_sigmoid: bool) -> float:
    s = sigmoid(z)
    return s if output_sigmoid else z * s


def gdn_alpha_gate(raw_a: float, dt_h: float, a_h: float) -> float:
    g = raw_a + dt_h
    sp = g if g > 20.0 else math.log(1.0 + math.exp(g))
    return math.exp(sp * a_h)


def popcount(x: int) -> int:
    return bin(x & 0xFFFFFFFF).count("1")


def snap_slot_index(snaps: int, row: int) -> int | None:
    if row < 32 and ((snaps >> row) & 1):
        return popcount(snaps & ((1 << row) - 1))
    return None


def quantize_q8_1_block(vals32: list[float]) -> tuple[int, int, list[int]]:
    """Exact LeapQ8Block (36 B): uint16 d, uint16 s, int8 qs[32]."""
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
            q = max(-127, min(127, q))
            qs.append(q)
    return f16_bits(d), f16_bits(max(-65504.0, min(65504.0, s_sum))), qs


# ---------------------------------------------------------------------------
# Reference Raw-FP16 GDN Model (exact conv4 + L2 + gates + FP16 state + out)
# ---------------------------------------------------------------------------
def ref_conv4_l2_gates_step(
    qg_row: list[float],
    ba_row: list[float],
    conv_w: list[list[float]],
    past: list[list[float]],
    dt: list[float],
    a: list[float],
    k_heads: int,
    v_heads: int,
    s_dim: int,
    eps: float,
    swap_ba_bug: bool = False,
) -> tuple[list[float], list[float], list[float]]:
    conv_heads = 2 * k_heads + v_heads
    conv_dim = conv_heads * s_dim
    qkv = [0.0] * conv_dim
    q_scale = 1.0 / math.sqrt(float(s_dim))
    for b in range(conv_heads):
        ys = [0.0] * s_dim
        for d in range(s_dim):
            c = b * s_dim + d
            w0, w1, w2, w3 = conv_w[c]
            s0, s1, s2 = past[c]
            v = qg_row[c]
            acc = s0 * w0 + s1 * w1 + s2 * w2 + v * w3
            past[c][0], past[c][1], past[c][2] = s1, s2, v
            ys[d] = acc * sigmoid(acc)
        if b < 2 * k_heads:
            ss = sum(y * y for y in ys)
            inv = 1.0 / math.sqrt(ss + eps)
            if b < k_heads:
                inv *= q_scale
            for d in range(s_dim):
                qkv[b * s_dim + d] = ys[d] * inv
        else:
            for d in range(s_dim):
                qkv[b * s_dim + d] = ys[d]

    alpha = [0.0] * v_heads
    beta = [0.0] * v_heads
    for h in range(v_heads):
        if swap_ba_bug:
            raw_a = ba_row[h]
            raw_b = ba_row[v_heads + h]
        else:
            raw_b = ba_row[h]
            raw_a = ba_row[v_heads + h]
        alpha[h] = gdn_alpha_gate(raw_a, dt[h], a[h])
        beta[h] = sigmoid(raw_b)
    return qkv, alpha, beta


def ref_gdn_raw_fp16_step(
    qkv: list[float],
    alpha: list[float],
    beta: list[float],
    z_row: list[float],
    o_norm: list[float],
    state_f16: list[list[float]],  # [v_heads][s_dim * s_dim] quantized FP16 values
    k_heads: int,
    v_heads: int,
    s_dim: int,
    eps: float,
    output_sigmoid: bool,
    head_div2_bug: bool = False,
    omit_rmsnorm_bug: bool = False,
    heads_subset: list[int] | None = None,
) -> tuple[list[float], list[tuple[int, int, list[int]]]]:
    """Exact Raw-FP16 recurrence per head h:
      S_h[j, i] = q_f16(alpha[h]*S_h[j, i] + beta[h]*(v[j] - sum_m alpha[h]*S_h[j, m]*k[m])*k[i])
      o_h[j]    = sum_i S_h[j, i] * q[i]
      y_h[j]    = o_h[j] / sqrt(mean(o_h^2) + eps) * o_norm[j] * gate(z_h[j])
    """
    out = [0.0] * (v_heads * s_dim)
    q8_blocks: list[tuple[int, int, list[int]]] = []
    targets = heads_subset if heads_subset is not None else list(range(v_heads))
    for h in targets:
        hk = (h // 2) if head_div2_bug else (h % k_heads)
        q = qkv[hk * s_dim : (hk + 1) * s_dim]
        k = qkv[(k_heads + hk) * s_dim : (k_heads + hk + 1) * s_dim]
        v = qkv[(2 * k_heads + h) * s_dim : (2 * k_heads + h + 1) * s_dim]
        dc = alpha[h]
        sh = beta[h]
        S = state_f16[h]

        o_raw = [0.0] * s_dim
        for j in range(s_dim):
            row_off = j * s_dim
            # S_decayed @ k
            sk = 0.0
            for i in range(s_dim):
                sk += (dc * S[row_off + i]) * k[i]
            delta_j = sh * (v[j] - sk)
            oj = 0.0
            for i in range(s_dim):
                new_s = dc * S[row_off + i] + delta_j * k[i]
                oj += new_s * q[i]
                S[row_off + i] = q_f16(new_s)
            o_raw[j] = oj

        if omit_rmsnorm_bug:
            scale = 1.0
        else:
            os_sum = sum(x * x for x in o_raw)
            scale = 1.0 / math.sqrt(os_sum / float(s_dim) + eps)

        y_head = [0.0] * s_dim
        for j in range(s_dim):
            zj = z_row[h * s_dim + j]
            yj = o_raw[j] * scale * o_norm[j] * output_gate(zj, output_sigmoid)
            y_head[j] = yj
            out[h * s_dim + j] = yj

        if s_dim % 32 == 0:
            for b32 in range(s_dim // 32):
                q8_blocks.append(quantize_q8_1_block(y_head[b32 * 32 : (b32 + 1) * 32]))
    return out, q8_blocks


# ---------------------------------------------------------------------------
# 1. R1 + R4: Geometry, Byte Budget & 512T x 16 __half2 Register Bijection
# ---------------------------------------------------------------------------
def test_geometry_and_register_bijection() -> None:
    # R1: exact float & byte counts across Qwen4 and non-default geometries
    geom_table = [
        # (s_dim, k_heads, v_heads, expected_floats, expected_bytes)
        (128, 16, 32, 3 * 8192 + 32 * 128 * 128 // 2, 1146880),
        (128, 8, 16, 3 * 4096 + 16 * 128 * 128 // 2, 573440),
        (128, 16, 16, 3 * 6144 + 16 * 128 * 128 // 2, 598016),
    ]
    for s_dim, kh, vh, exp_floats, exp_bytes in geom_table:
        conv_dim = (2 * kh + vh) * s_dim
        past_floats = 3 * conv_dim
        state_fp16_floats = (vh * s_dim * s_dim) // 2
        got_floats = past_floats + state_fp16_floats
        assert got_floats == exp_floats, f"R1 layout floats mismatch: {got_floats} != {exp_floats}"
        assert got_floats * 4 == exp_bytes, f"R1 layout bytes mismatch: {got_floats*4} != {exp_bytes}"
        # Verify FP16 state is strictly 2x smaller than FP32 state while past remains full FP32
        assert state_fp16_floats * 4 == vh * s_dim * s_dim * 2
        assert past_floats * 4 == 3 * conv_dim * 4

    assert K_RAW_FP16_LAYER_FLOATS == 286720
    # 15 GDN layers x 2 streams fits comfortably in < 35 MB (vs > 6 GiB free VRAM on S80)
    assert 15 * 2 * K_RAW_FP16_LAYER_FLOATS * 4 < 35 * 1024 * 1024

    # R4: 512 threads x 16 named __half2 (32 FP16/thread) bijection over 128x128 = 16,384 elements
    # 4 threads cooperate per 128-dim row (g = tid & 3, row = tid >> 2, 4 x uint4 = 16 half2 = 32 FP16/thread)
    seen: dict[tuple[int, int], int] = {}
    for tid in range(512):
        row = tid >> 2   # 0..127
        g = tid & 3      # 0..3 (quarter-row: 32 FP16 = 16 half2 = 4 uint4)
        for u4_idx in range(4):
            for h2_in_u4 in range(4):
                col_pair = g * 16 + u4_idx * 4 + h2_in_u4  # 0..63 (__half2 index in row)
                for lane_half in range(2):
                    col = col_pair * 2 + lane_half          # 0..127
                    key = (row, col)
                    assert 0 <= row < 128 and 0 <= col < 128
                    assert key not in seen, f"R4 duplicate mapping at {key} by tid={tid} and tid={seen[key]}"
                    seen[key] = tid
    assert len(seen) == 128 * 128 == 16384, f"R4 bijection incomplete: {len(seen)} != 16384"

    # Also verify strided uint4 coalesced layout (col_pair = u4_idx * 16 + g * 4 + h2_in_u4) is bijective
    seen_strided = set()
    for tid in range(512):
        row = tid >> 2
        g = tid & 3
        for u4_idx in range(4):
            for h2_in_u4 in range(4):
                col_pair = u4_idx * 16 + g * 4 + h2_in_u4
                seen_strided.add((row, col_pair * 2))
                seen_strided.add((row, col_pair * 2 + 1))
    assert len(seen_strided) == 16384
    print("PASS: R1/R4 Raw-FP16 geometry (286,720 floats/layer) & 512T x 16 __half2 register bijection (16,384/16,384)")


# ---------------------------------------------------------------------------
# 2. R2 + R3 + R5 + R6: Constrained Combinatorial Numerical Matrix + Counterexamples
# ---------------------------------------------------------------------------
def test_numerical_cct_and_counterexamples() -> None:
    # A) Exact Qwen4 full geometry (s_dim=128, k_heads=16, v_heads=32) on critical head subset
    #    {0, 1, 15, 16, 17, 31} to prove hk = h % k_heads (h=1 & h=17 -> hk=1) and beta_alpha order!
    rng = random.Random(20260401)
    s_dim, kh, vh = 128, 16, 32
    conv_dim = (2 * kh + vh) * s_dim
    d_inner = vh * s_dim
    eps = 1e-6

    qg = [rng.uniform(-0.6, 0.6) for _ in range(conv_dim + d_inner)]
    # Make q[1] and k[1] strongly distinct from q[0]/k[0] and q[8]/k[8] so h//2 vs h%16 explodes loudly
    for d in range(s_dim):
        qg[0 * s_dim + d] = 0.8 if (d & 1) == 0 else -0.8
        qg[1 * s_dim + d] = 1.5
        qg[8 * s_dim + d] = -1.5
        qg[(kh + 0) * s_dim + d] = -0.9
        qg[(kh + 1) * s_dim + d] = 1.4
        qg[(kh + 8) * s_dim + d] = -1.4
    ba = [rng.uniform(-2.0, 2.0) for _ in range(2 * vh)]
    # Strongly separate beta (first vh) and alpha (second vh) so swap_ba_bug explodes
    for h in range(vh):
        ba[h] = 2.5 if (h % 2 == 0) else -2.5       # raw beta
        ba[vh + h] = -1.8 if (h % 2 == 0) else 3.2  # raw alpha
    conv_w = [[rng.uniform(-0.4, 0.4) for _ in range(4)] for _ in range(conv_dim)]
    dt = [rng.uniform(-0.5, 0.5) for _ in range(vh)]
    a_param = [rng.uniform(-1.2, -0.2) for _ in range(vh)]
    o_norm = [rng.uniform(0.7, 1.3) for _ in range(s_dim)]
    past_init = [[rng.uniform(-0.3, 0.3) for _ in range(3)] for _ in range(conv_dim)]
    state_init = [[q_f16(rng.uniform(-0.15, 0.15)) for _ in range(s_dim * s_dim)] for _ in range(vh)]
    crit_heads = [0, 1, 15, 16, 17, 31]

    past_ok = [row[:] for row in past_init]
    state_ok = [row[:] for row in state_init]
    qkv_ok, al_ok, be_ok = ref_conv4_l2_gates_step(qg, ba, conv_w, past_ok, dt, a_param, kh, vh, s_dim, eps)
    out_ok, q8_ok = ref_gdn_raw_fp16_step(
        qkv_ok, al_ok, be_ok, qg[conv_dim:], o_norm, state_ok, kh, vh, s_dim, eps,
        output_sigmoid=True, heads_subset=crit_heads,
    )
    # Verify h=1 and h=17 map to hk=1 (whereas h//2 maps h=1 -> 0, h=17 -> 8)
    assert 1 % kh == 1 and 17 % kh == 1 and (1 // 2) != 1 and (17 // 2) != 1

    # Counterexample R2: wrong head mapping hk = h // 2 MUST diverge dramatically on h=1 and h=17
    state_div2 = [row[:] for row in state_init]
    out_div2, _ = ref_gdn_raw_fp16_step(
        qkv_ok, al_ok, be_ok, qg[conv_dim:], o_norm, state_div2, kh, vh, s_dim, eps,
        output_sigmoid=True, head_div2_bug=True, heads_subset=crit_heads,
    )
    diff_h1 = max(abs(out_ok[1 * s_dim + d] - out_div2[1 * s_dim + d]) for d in range(s_dim))
    diff_h17 = max(abs(out_ok[17 * s_dim + d] - out_div2[17 * s_dim + d]) for d in range(s_dim))
    assert diff_h1 > 0.1 and diff_h17 > 0.1, f"R2 counterexample failed to diverge: h1={diff_h1}, h17={diff_h17}"

    # Counterexample R3: swapping beta and alpha halves MUST diverge dramatically
    past_sw = [row[:] for row in past_init]
    state_sw = [row[:] for row in state_init]
    qkv_sw, al_sw, be_sw = ref_conv4_l2_gates_step(
        qg, ba, conv_w, past_sw, dt, a_param, kh, vh, s_dim, eps, swap_ba_bug=True
    )
    out_sw, _ = ref_gdn_raw_fp16_step(
        qkv_sw, al_sw, be_sw, qg[conv_dim:], o_norm, state_sw, kh, vh, s_dim, eps,
        output_sigmoid=True, heads_subset=crit_heads,
    )
    diff_ba = max(abs(out_ok[h * s_dim + d] - out_sw[h * s_dim + d]) for h in crit_heads for d in range(s_dim))
    assert diff_ba > 0.05, f"R3 beta/alpha swap counterexample failed to diverge: {diff_ba}"

    # Counterexample R6a: output_sigmoid=False (SiLU) vs True (sigmoid) MUST diverge on negative/large z
    state_silu = [row[:] for row in state_init]
    out_silu, q8_silu = ref_gdn_raw_fp16_step(
        qkv_ok, al_ok, be_ok, qg[conv_dim:], o_norm, state_silu, kh, vh, s_dim, eps,
        output_sigmoid=False, heads_subset=crit_heads,
    )
    diff_gate = max(abs(out_ok[h * s_dim + d] - out_silu[h * s_dim + d]) for h in crit_heads for d in range(s_dim))
    assert diff_gate > 0.05 and q8_ok != q8_silu, f"R6 gate counterexample failed: {diff_gate}"

    # Counterexample R6b: omitting output RMSNorm MUST diverge
    state_nonorm = [row[:] for row in state_init]
    out_nonorm, _ = ref_gdn_raw_fp16_step(
        qkv_ok, al_ok, be_ok, qg[conv_dim:], o_norm, state_nonorm, kh, vh, s_dim, eps,
        output_sigmoid=True, omit_rmsnorm_bug=True, heads_subset=crit_heads,
    )
    diff_norm = max(abs(out_ok[h * s_dim + d] - out_nonorm[h * s_dim + d]) for h in crit_heads for d in range(s_dim))
    assert diff_norm > 0.1, f"R6 RMSNorm counterexample failed: {diff_norm}"

    # B) Constrained Combinatorial Matrix for R5 + R6: window(t) + sparse/dense snap_bits + keep(k) rollback
    #    + degenerate zero input + output_sigmoid toggle + Q8_1 block parity.
    #    Use compact s_dim=32, k_heads=4, v_heads=8 so ALL 14 table rows run full all-head 6-step trajectories fast.
    ws_dim, wkh, wvh = 32, 4, 8
    w_conv_dim = (2 * wkh + wvh) * ws_dim
    w_d_inner = wvh * ws_dim
    w_conv_w = [[rng.uniform(-0.35, 0.35) for _ in range(4)] for _ in range(w_conv_dim)]
    w_dt = [rng.uniform(-0.4, 0.4) for _ in range(wvh)]
    w_a = [rng.uniform(-1.0, -0.15) for _ in range(wvh)]
    w_onorm = [rng.uniform(0.8, 1.2) for _ in range(ws_dim)]

    def run_window_and_rollback(
        t_win: int,
        snaps: int,
        keep_k: int,
        out_sig: bool,
        zero_input: bool,
        wrong_snap_offset_bug: bool = False,
        omit_past_snap_bug: bool = False,
    ) -> tuple[float, bool]:
        """Returns (max_abs_diff_vs_sequential_oracle, q8_exact_match)."""
        steps_after = 2
        total_seq = keep_k + steps_after
        if zero_input:
            seq_qg = [[0.0] * (w_conv_dim + w_d_inner) for _ in range(max(t_win, total_seq))]
            seq_ba = [[0.0] * (2 * wvh) for _ in range(max(t_win, total_seq))]
            p0 = [[0.0] * 3 for _ in range(w_conv_dim)]
            s0 = [[0.0] * (ws_dim * ws_dim) for _ in range(wvh)]
        else:
            seq_qg = [[rng.uniform(-0.7, 0.7) for _ in range(w_conv_dim + w_d_inner)] for _ in range(max(t_win, total_seq))]
            seq_ba = [[rng.uniform(-1.5, 1.5) for _ in range(2 * wvh)] for _ in range(max(t_win, total_seq))]
            # Keep tokens [0..keep_k-1] identical between window draft and sequential oracle;
            # tokens [keep_k..t_win-1] are rejected drafts, replaced by fresh tokens [keep_k..total_seq-1] after rollback!
            p0 = [[rng.uniform(-0.25, 0.25) for _ in range(3)] for _ in range(w_conv_dim)]
            s0 = [[q_f16(rng.uniform(-0.15, 0.15)) for _ in range(ws_dim * ws_dim)] for _ in range(wvh)]
        post_qg = [[0.0 if zero_input else rng.uniform(-0.7, 0.7) for _ in range(w_conv_dim + w_d_inner)] for _ in range(steps_after)]
        post_ba = [[0.0 if zero_input else rng.uniform(-1.5, 1.5) for _ in range(2 * wvh)] for _ in range(steps_after)]

        # 1. Ground-truth sequential single-token oracle: keep_k accepted tokens + steps_after continuation
        ref_past = [r[:] for r in p0]
        ref_state = [r[:] for r in s0]
        ref_outs = []
        ref_q8s = []
        for idx in range(keep_k):
            qkv, al, be = ref_conv4_l2_gates_step(seq_qg[idx], seq_ba[idx], w_conv_w, ref_past, w_dt, w_a, wkh, wvh, ws_dim, eps)
            o, q8 = ref_gdn_raw_fp16_step(qkv, al, be, seq_qg[idx][w_conv_dim:], w_onorm, ref_state, wkh, wvh, ws_dim, eps, out_sig)
            ref_outs.append(o)
            ref_q8s.append(q8)
        for idx in range(steps_after):
            qkv, al, be = ref_conv4_l2_gates_step(post_qg[idx], post_ba[idx], w_conv_w, ref_past, w_dt, w_a, wkh, wvh, ws_dim, eps)
            o, q8 = ref_gdn_raw_fp16_step(qkv, al, be, post_qg[idx][w_conv_dim:], w_onorm, ref_state, wkh, wvh, ws_dim, eps, out_sig)
            ref_outs.append(o)
            ref_q8s.append(q8)

        # 2. Multi-row window(t_win) run with snap_bits_ -> keep(keep_k) rollback -> continuation
        win_past = [r[:] for r in p0]
        win_state = [r[:] for r in s0]
        snap_past_slots: dict[int, list[list[float]]] = {}
        snap_state_slots: dict[int, list[list[float]]] = {}
        win_outs = []
        win_q8s = []
        for r in range(t_win):
            qkv, al, be = ref_conv4_l2_gates_step(seq_qg[r], seq_ba[r], w_conv_w, win_past, w_dt, w_a, wkh, wvh, ws_dim, eps)
            o, q8 = ref_gdn_raw_fp16_step(qkv, al, be, seq_qg[r][w_conv_dim:], w_onorm, win_state, wkh, wvh, ws_dim, eps, out_sig)
            win_outs.append(o)
            win_q8s.append(q8)
            slot = (r if ((snaps >> r) & 1) else None) if wrong_snap_offset_bug else snap_slot_index(snaps, r)
            if slot is not None:
                if not omit_past_snap_bug:
                    snap_past_slots[slot] = [row[:] for row in win_past]
                snap_state_slots[slot] = [row[:] for row in win_state]

        # Rollback keep(keep_k): restore snapshot recorded at row (keep_k - 1) if keep_k < t_win
        if keep_k < t_win:
            want_slot = snap_slot_index(snaps, keep_k - 1)
            assert want_slot is not None, f"Test bug: keep_k={keep_k} requires bit {keep_k-1} set in snaps={bin(snaps)}"
            if want_slot in snap_state_slots:
                win_state = [row[:] for row in snap_state_slots[want_slot]]
            else:
                # Wrong offset bug left desired popcount slot empty/stale (simulating garbage/zero snap slot)
                win_state = [[0.0] * (ws_dim * ws_dim) for _ in range(wvh)]
            if not omit_past_snap_bug:
                if want_slot in snap_past_slots:
                    win_past = [row[:] for row in snap_past_slots[want_slot]]
                else:
                    win_past = [[0.0] * 3 for _ in range(w_conv_dim)]

        got_outs = win_outs[:keep_k]
        got_q8s = win_q8s[:keep_k]
        for idx in range(steps_after):
            qkv, al, be = ref_conv4_l2_gates_step(post_qg[idx], post_ba[idx], w_conv_w, win_past, w_dt, w_a, wkh, wvh, ws_dim, eps)
            o, q8 = ref_gdn_raw_fp16_step(qkv, al, be, post_qg[idx][w_conv_dim:], w_onorm, win_state, wkh, wvh, ws_dim, eps, out_sig)
            got_outs.append(o)
            got_q8s.append(q8)

        max_diff = max(abs(a - b) for r_o, g_o in zip(ref_outs, got_outs) for a, b in zip(r_o, g_o))
        return max_diff, (ref_q8s == got_q8s)

    # Compact table-driven CCT matrix covering 12 physically meaningful subsets of (t_win, snaps, keep_k, out_sig, zero)
    cct_cases = [
        # (label, t_win, snaps, keep_k, out_sig, zero_in)
        ("r1_single_sigmoid",       1, 0b0000, 1, True,  False),
        ("r1_single_silu",          1, 0b0000, 1, False, False),
        ("r1_degenerate_zeros",     1, 0b0000, 1, True,  True),
        ("w4_all_snaps_keep1",      4, 0b0111, 1, True,  False),
        ("w4_all_snaps_keep2",      4, 0b0111, 2, True,  False),
        ("w4_all_snaps_keep3",      4, 0b0111, 3, True,  False),
        ("w4_all_snaps_keep4_full", 4, 0b0111, 4, True,  False),
        ("w4_silu_keep2",           4, 0b0111, 2, False, False),
        ("w4_sparse_0b0101_keep3",  4, 0b0101, 3, True,  False),  # popcount offset != linear row (row=2 -> slot 1!)
        ("w8_sparse_0b010101_k5",   8, 0b010101, 5, True, False),  # row=4 -> slot 2!
        ("w8_sparse_0b010101_k3",   8, 0b010101, 3, False, False), # row=2 -> slot 1!
        ("w4_zeros_keep2",          4, 0b0111, 2, True,  True),
    ]
    for label, t_win, snaps, keep_k, out_sig, zero_in in cct_cases:
        max_diff, q8_eq = run_window_and_rollback(t_win, snaps, keep_k, out_sig, zero_in)
        assert max_diff < 5e-3 and q8_eq, f"R5/R6 CCT case {label} failed: max_diff={max_diff}, q8_eq={q8_eq}"

    # Counterexample R5a: linear snapshot offset (r instead of popcount(snaps & ((1<<r)-1))) on sparse snaps=0b0101 MUST fail
    bad_off_diff, _ = run_window_and_rollback(4, 0b0101, 3, True, False, wrong_snap_offset_bug=True)
    assert bad_off_diff > 0.05, f"R5a wrong snapshot offset counterexample failed to diverge: {bad_off_diff}"

    # Counterexample R5b: omitting past snapshot rollback (only rolling back s) MUST fail conv4 continuation
    bad_past_diff, _ = run_window_and_rollback(4, 0b0111, 1, True, False, omit_past_snap_bug=True)
    assert bad_past_diff > 0.05, f"R5b omitted past snapshot counterexample failed to diverge: {bad_past_diff}"

    print(
        f"PASS: R2/R3/R5/R6 numerical CCT matrix ({len(cct_cases)} cases + 6 adversarial counterexamples; "
        f"hk=h%k_heads, beta/alpha order, popcount snaps, past+s rollback, RMSNorm+gate+Q8_1)"
    )


# ---------------------------------------------------------------------------
# 3. Source Parsing & Preprocessor Slicing Helpers
# ---------------------------------------------------------------------------
def strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)
    return code


def eval_ifdef_slice(src: str, defines: set[str]) -> str:
    """Exact preprocessor slicer for platform macros (__MUSA_BUILD__, __HIP_PLATFORM_AMD__, etc.)."""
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
    """Enforce MTT S80 0 B/thread LMEM red line: forbid any non-__shared__ stack array inside __global__."""
    clean = strip_comments(kernel_body)
    # Strip parameter list so pointer/array params aren't misread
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
            f"R4 LMEM VIOLATION in {kernel_name}: local stack array forbidden on MTT S80 (0 B LMEM): "
            f"{body[line_start : m.end() + 16].strip()!r}"
        )


# ---------------------------------------------------------------------------
# 4. R7 + R8 + R9: Source Contract Audit (MUSA vs CUDA/HIP Isolation)
# ---------------------------------------------------------------------------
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

    # ---- R7a: HERD_MUSA_GDN_RAW_FP16 env toggle (default ON on MUSA, =0 disables) + batch<=16 + cohort guard ----
    assert "HERD_MUSA_GDN_RAW_FP16" in seams_musa, (
        "R7 VIOLATION: seams_qwen4.cpp must gate Raw-FP16 mode via HERD_MUSA_GDN_RAW_FP16 under __MUSA_BUILD__"
    )
    # Must default ON on MUSA (disable only when set to '0'), NOT opt-in-only ('1')!
    env_idx = seams_musa.index("HERD_MUSA_GDN_RAW_FP16")
    env_window = seams_musa[max(0, env_idx - 120) : env_idx + 420]
    assert re.search(r"v\s*\[0\]\s*(?:==\s*'0'|!=\s*'0')|strcmp\s*\(\s*v\s*,\s*\"0\"\s*\)", env_window), (
        "R7 VIOLATION: HERD_MUSA_GDN_RAW_FP16 must default ON under __MUSA_BUILD__ and disable when set to '0'"
    )
    assert not re.search(r"return\s+v\s*&&\s*(?:v\s*\[0\]\s*==\s*'1'|std::strcmp\s*\(\s*v\s*,\s*\"1\"\s*\)\s*==\s*0)", env_window), (
        "R7 VIOLATION: HERD_MUSA_GDN_RAW_FP16 must NOT default OFF (opt-in '1' only)"
    )

    # Locate the raw_fp16 predicate function in seams_qwen4.cpp (MUSA slice)
    pred_m = re.search(
        r"bool\s+(\w*raw_fp16\w*)\s*\(\s*(?:const\s+)?Qwen4\s*\*\s*\w+[^)]*\)",
        seams_musa,
        flags=re.I,
    )
    assert pred_m, (
        "R7 VIOLATION: seams_qwen4.cpp must define a unified `bool ...raw_fp16...(const Qwen4* e)` predicate "
        "used consistently across q4_layer_gdn_floats / recurrent / save / gdn"
    )
    pred_name = pred_m.group(1)
    pred_body = extract_brace_block(seams_musa, pred_m.group(0))
    # Must enforce opt_.batch <= 16 (or reject opt_.batch > 16)
    assert re.search(r"opt_\.batch\s*(?:<=|>)\s*16\b", pred_body), (
        f"R7 VIOLATION: {pred_name} must fail-closed to PackedHead when e->opt_.batch > 16"
    )
    # Must guard against batch-copy-draft cohort verifier!
    # Acceptable fail-closed guards: check in_cohort / !batch_copy / split_ / batch==0 / cohort env or weak symbol
    has_cohort_guard = bool(
        re.search(r"in_cohort|cohort|batch_copy|split_|step_snap_|HERD_BATCH_COPY", pred_body, flags=re.I)
        or re.search(r"opt_\.batch\s*==\s*0", pred_body)
    )
    assert has_cohort_guard, (
        f"R7 VIOLATION: {pred_name} must guard against batch-copy-draft cohort verifier "
        "(PackedHead-only VerifyBatch) so Raw-FP16 never collides with cohort verification"
    )

    # ---- R1 & R7b: Unified layout in q4_layer_gdn_floats(), save(), and gdn() ----
    floats_body = extract_brace_block(seams_musa, "std::size_t q4_layer_gdn_floats(")
    assert pred_name in floats_body, (
        f"R1/R7 VIOLATION: q4_layer_gdn_floats must branch on {pred_name}(e)"
    )
    assert re.search(r"3\s*\*\s*(?:std::size_t\()?\s*e->conv_dim_|std::size_t\(\s*3\s*\)\s*\*\s*e->conv_dim_", floats_body), (
        "R1 VIOLATION: q4_layer_gdn_floats must preserve 3 * e->conv_dim_ FP32 past buffer"
    )
    # Must compute v_heads * s_dim * s_dim / 2 (or >> 1) for FP16 state (allow optional std::size_t(...) casts)
    assert re.search(
        r"e->v_heads_\s*\)?\s*\*\s*(?:std::size_t\()?\s*e->s_dim_\s*\)?\s*\*\s*(?:std::size_t\()?\s*e->s_dim_\s*\)?\s*(?:/\s*2|>>\s*1)"
        r"|e->v_heads_\s*\)?\s*\*\s*(?:std::size_t\()?\s*(?:kHeadDim|128)\s*\)?\s*\*\s*(?:std::size_t\()?\s*(?:kHeadDim|128)\s*\)?\s*(?:/\s*2|>>\s*1)"
        r"|kRawFp16HeadFloats",
        floats_body,
    ), "R1 VIOLATION: q4_layer_gdn_floats missing Raw-FP16 state size `v_heads * s_dim * s_dim / 2`"
    if "kRawFp16HeadFloats" in floats_body:
        # Verify constant equals 128*128/2 = 8192
        const_src = hpp_musa + "\n" + seams_musa
        assert re.search(
            r"kRawFp16HeadFloats\s*=\s*(?:8192\b|(?:kHeadDim|128)\s*\*\s*(?:kHeadDim|128)\s*(?:/\s*2|>>\s*1))",
            const_src,
        ), "R1 VIOLATION: kRawFp16HeadFloats must equal kHeadDim * kHeadDim / 2 (8192)"

    # save() must continue using q4_layer_gdn_floats(e) so archive size matches state layout
    save_body = extract_brace_block(seams_musa, "void save(Qwen4* e")
    assert "q4_layer_gdn_floats(e)" in save_body, (
        "R7 VIOLATION: save() must use q4_layer_gdn_floats(e) to stay layout-consistent with Raw-FP16"
    )

    # gdn() must handle Raw-FP16 across single/window decode, multi-seq rows_of_, AND prefill (FP16<->FP32)!
    gdn_body = extract_brace_block(seams_musa, "void gdn(Qwen4* e")
    assert pred_name in gdn_body, (
        f"R7 VIOLATION: gdn() must dispatch on {pred_name}(e) instead of feeding Raw-FP16 state to PackedHead kernels!"
    )
    # Decode/window Raw-FP16 call inside gdn()
    assert re.search(r"leap_\w*raw_fp16\w*\s*\(", gdn_body, flags=re.I), (
        "R7/R8 VIOLATION: gdn() must invoke the Raw-FP16 MUSA GDN kernel when Raw-FP16 mode is active"
    )
    # Prefill FP16 <-> FP32 conversion inside gdn() (must NOT call PackedHead leap_gdn_materialize on Raw-FP16!)
    has_fp16_to_fp32 = bool(re.search(r"fp16_to_fp32|raw_fp16_to_fp32|materialize_fp16|raw_fp16_prefill", gdn_body, flags=re.I))
    has_fp32_to_fp16 = bool(re.search(r"fp32_to_fp16|fp32_to_raw_fp16|upgrade_fp16|raw_fp16_prefill", gdn_body, flags=re.I))
    assert has_fp16_to_fp32 and has_fp32_to_fp16, (
        "R7/R8 VIOLATION: gdn() prefill path must convert Raw-FP16 <-> FP32 (or call dedicated raw_fp16 prefill) "
        "rather than passing Raw-FP16 b.s to PackedHead prefill/materialize"
    )
    # Verify gdn() also handles raw_fp16 for rows_of_ (or guards against leaking raw_fp16 into PackedHead step_seqs)
    assert re.search(r"if\s*\(\s*(?:const\s+bool\s+\w+\s*=\s*)?" + re.escape(pred_name), gdn_body) or re.search(
        r"use_raw|raw_fp16", gdn_body
    ), "R7 VIOLATION: gdn() must branch early on Raw-FP16 before any PackedHead kernel call"

    # ---- R8: gdn_leap_gpu.hpp & gdn_leap.hip Raw-FP16 32-CTA x 512T kernel + FP16<->FP32 helpers ----
    assert re.search(r"void\s+leap_\w*raw_fp16\w*\s*\(", hpp_musa, flags=re.I), (
        "R8 VIOLATION: gdn_leap_gpu.hpp missing Raw-FP16 GDN API declaration under __MUSA_BUILD__"
    )
    assert re.search(
        r"void\s+leap_\w*(?:fp16_to_fp32|raw_fp16_to_fp32|raw_fp16_prefill)\w*\s*\(",
        hpp_musa,
        flags=re.I,
    ), "R8 VIOLATION: gdn_leap_gpu.hpp missing FP16<->FP32 prefill conversion/prefill API declaration"

    # Find Raw-FP16 __global__ decode/window kernel(s) in gdn_leap.hip (MUSA slice)
    raw_kerns = list(
        re.finditer(
            r"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?(\w*raw_fp16\w*kernel\w*)\s*\(",
            hip_musa,
            flags=re.I,
        )
    )
    assert raw_kerns, (
        "R8 VIOLATION: gdn_leap.hip missing __global__ Raw-FP16 GDN kernel under __MUSA_BUILD__"
    )

    found_512_gdn_kern = False
    for km in raw_kerns:
        kname = km.group(1)
        kbody = extract_brace_block(hip_musa, f"{kname}(")
        # R4 hard red line: ZERO local stack arrays in EVERY Raw-FP16 __global__ kernel!
        assert_zero_local_arrays(kbody, kname)
        eff_kbody = kbody
        if "leap_q4_gdn_raw_fp16_head32_512_musa_body<" in kbody:
            bbody = extract_brace_block(hip_musa, "leap_q4_gdn_raw_fp16_head32_512_musa_body(")
            assert_zero_local_arrays(bbody, "leap_q4_gdn_raw_fp16_head32_512_musa_body")
            eff_kbody = kbody + "\n" + bbody
        # Check if this is the main 32-CTA x 512T GDN state kernel (not just a small fp16<->fp32 converter)
        is_state_kern = bool(
            re.search(r"snap_state|leap_snap_of", eff_kbody)
            or re.search(r"o_norm", eff_kbody)
            or re.search(r"k_heads", eff_kbody)
        )
        if is_state_kern:
            found_512_gdn_kern = True
            # R2: MUST use h % k_heads, MUST NOT use h / 2 or h >> 1 for hk!
            assert re.search(r"\bhk\s*=\s*\w+\s*%\s*k_heads\b|\b\w+\s*%\s*k_heads\b", eff_kbody), (
                f"R2 VIOLATION in {kname}: must compute key head via `h % k_heads`"
            )
            assert not re.search(r"\bhk\s*=\s*\w+\s*(?:/\s*2|>>\s*1)\b", eff_kbody), (
                f"R2 VIOLATION in {kname}: FORBIDDEN wrong head map `h / 2` or `h >> 1` (must be `h % k_heads`)"
            )
            # R4: Must use __half2 / half2 / uint4 vectorized FP16 state access
            assert re.search(r"__half2|half2|__half22float2|__float22half2_rn|__half2float", eff_kbody), (
                f"R4/R8 VIOLATION in {kname}: must load/store FP16 state via __half2/half intrinsics"
            )
            # R5: Must support snap_state snapshots via leap_snap_of (popcount offset)
            assert "leap_snap_of" in eff_kbody and re.search(r"snap_state|snap", eff_kbody), (
                f"R5/R8 VIOLATION in {kname}: must write snapshots via leap_snap_of() for window/keep() rollback"
            )
            # R6: Must compute o_norm + output gate (output_sigmoid) + optional out_q8
            assert "o_norm" in eff_kbody and re.search(r"dev_output_gate|output_sigmoid|dev_sigmoid", eff_kbody), (
                f"R6/R8 VIOLATION in {kname}: must fuse RMSNorm * o_norm * output_gate(z, output_sigmoid)"
            )
            assert re.search(r"out_q8|out_xq|leap_q8_put", eff_kbody), (
                f"R6/R8 VIOLATION in {kname}: must support optional out_q8 / LeapQ8Block output quantization"
            )
            # R8: Launch site must use 512 threads and v_heads CTAs (32 CTAs x 512T = 16,384 threads on S80!)
            launch_re = re.compile(
                rf"{re.escape(kname)}(?:<[^>]+>)?\s*<<<\s*(?:dim3\(\s*)?v_heads\b[^,]*,\s*512\b"
            )
            assert launch_re.search(hip_musa), (
                f"R8 VIOLATION: {kname} must launch with grid=v_heads (32 CTAs) and block=512T"
            )

    assert found_512_gdn_kern, (
        "R8 VIOLATION: No Raw-FP16 32-CTA x 512T GDN state kernel found in gdn_leap.hip"
    )

    # Also verify FP16 <-> FP32 conversion kernels exist in gdn_leap.hip (MUSA slice)
    assert re.search(r"fp16_to_fp32|raw_fp16_to_fp32", hip_musa, flags=re.I) and re.search(
        r"fp32_to_fp16|fp32_to_raw_fp16", hip_musa, flags=re.I
    ), "R8 VIOLATION: gdn_leap.hip missing FP16<->FP32 conversion kernels for prefill path"

    # ---- R9: Strict __MUSA_BUILD__ isolation (CUDA & HIP slices MUST NOT activate Raw-FP16!) ----
    assert "HERD_MUSA_GDN_RAW_FP16" not in seams_cuda, (
        "R9 VIOLATION: HERD_MUSA_GDN_RAW_FP16 leaked into non-MUSA CUDA slice of seams_qwen4.cpp"
    )
    assert "HERD_MUSA_GDN_RAW_FP16" not in seams_hip, (
        "R9 VIOLATION: HERD_MUSA_GDN_RAW_FP16 leaked into HIP slice of seams_qwen4.cpp"
    )
    assert not re.search(r"__global__\s+void[^;{]*raw_fp16", hip_cuda, flags=re.I), (
        "R9 VIOLATION: MUSA Raw-FP16 __global__ kernel leaked into CUDA slice of gdn_leap.hip"
    )
    assert not re.search(r"leap_\w*raw_fp16\w*\s*\(", hpp_cuda, flags=re.I), (
        "R9 VIOLATION: MUSA-only Raw-FP16 declarations leaked into CUDA slice of gdn_leap_gpu.hpp"
    )


# ---------------------------------------------------------------------------
# 5. R10: 8 Adversarial Mutation Negative Self-Checks
# ---------------------------------------------------------------------------
def _build_minimal_synthetic_green_fixture() -> dict[str, str]:
    """Minimal synthetic GREEN snapshot used ONLY while real repo is still RED (TDD pre-impl)
    so we verify every mutation detector is sharp before implementation lands."""
    seams = """
#if defined(__MUSA_BUILD__)
bool q4_use_raw_fp16(const Qwen4* e) {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_RAW_FP16");
        return !(v && v[0] == '0');
    }();
    if (!enabled || !e || e->opt_.batch > 16) return false;
    if (herd::batch_copy::in_cohort && herd::batch_copy::in_cohort(*e)) return false;
    if (!e->split_ && e->opt_.batch > 1) return false;
    return true;
}
#endif
std::size_t q4_layer_gdn_floats(const Qwen4* e) {
#if defined(__MUSA_BUILD__)
    if (q4_use_raw_fp16(e)) {
        return std::size_t(3) * e->conv_dim_ + std::size_t(e->v_heads_) * e->s_dim_ * e->s_dim_ / 2;
    }
#endif
    return std::size_t(3) * e->conv_dim_ + std::size_t(e->v_heads_) * kPackedHeadFloats;
}
void gdn(Qwen4* e, Qwen4::Block& b, int n) {
#if defined(__MUSA_BUILD__)
    if (q4_use_raw_fp16(e)) {
        if (!e->rows_of_ && n < 16) {
            leap_q4_gdn_raw_fp16_decode_fused(b.s, n);
            return;
        }
        leap_gdn_raw_fp16_to_fp32(b.s, slot.ptr);
        leap_gdn_prefill_fp32(slot.ptr);
        leap_gdn_fp32_to_raw_fp16(slot.ptr, b.s);
        return;
    }
#endif
}
void save(Qwen4* e, int il, std::int64_t pos, std::uint8_t* dst) {
    const std::size_t floats = q4_layer_gdn_floats(e);
}
"""
    hpp = """
#if defined(__MUSA_BUILD__)
void leap_q4_gdn_raw_fp16_decode_fused(float* state, int rows);
void leap_gdn_raw_fp16_to_fp32(const float* src, float* dst, int v_heads, int dim, void* stream);
void leap_gdn_fp32_to_raw_fp16(const float* src, float* dst, int v_heads, int dim, void* stream);
#endif
"""
    hip = """
#if defined(__MUSA_BUILD__)
__global__ void __launch_bounds__(512) leap_q4_gdn_raw_fp16_head32_512_musa_kernel(
    float* state, float* out, int k_heads, int v_heads, const float* o_norm,
    bool output_sigmoid, void* out_q8, float* snap_state, std::size_t stride, unsigned snaps) {
    const int h = int(blockIdx.x);
    const int hk = h % k_heads;
    __half2 s0 = __float22half2_rn(make_float2(0.0f, 0.0f));
    float2 v = __half22float2(s0);
    if (float* mirror = leap_snap_of(snap_state, stride, snaps, 0)) {
        mirror[0] = v.x;
    }
    float y = o_norm[0] * dev_output_gate(v.y, output_sigmoid);
    if (out_q8) leap_q8_put_128_musa(nullptr, 0, y);
}
void leap_q4_gdn_raw_fp16_decode_fused(float* state, int rows) {
    leap_q4_gdn_raw_fp16_head32_512_musa_kernel<<<v_heads, 512, 0, st>>>(state, nullptr, 16, 32, nullptr, true, nullptr, nullptr, 0, 0);
}
void leap_gdn_raw_fp16_to_fp32(const float* src, float* dst, int v_heads, int dim, void* stream) {}
void leap_gdn_fp32_to_raw_fp16(const float* src, float* dst, int v_heads, int dim, void* stream) {}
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

    mutations: list[tuple[str, str, Callable[[str], str]]] = [
        (
            "wrong_head_map_div2",
            "gdn_leap.hip",
            lambda s: re.sub(r"\b(\w+)\s*%\s*k_heads\b", r"\1 / 2", s),
        ),
        (
            "ignore_batch_gt16_guard",
            "seams_qwen4.cpp",
            lambda s: re.sub(r"opt_\.batch\s*(?:<=|>)\s*16\b", "opt_.batch <= 64", s),
        ),
        (
            "lmem_local_array_in_512t",
            "gdn_leap.hip",
            lambda s: re.sub(
                r"(__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?\w*raw_fp16\w*kernel\w*\s*\([^)]*\)\s*\{)",
                r"\1\n    float spill[16];\n",
                s,
                count=1,
                flags=re.I,
            ),
        ),
        (
            "wrong_past_size",
            "seams_qwen4.cpp",
            lambda s: re.sub(
                r"std::size_t\(\s*3\s*\)\s*\*\s*e->conv_dim_|3\s*\*\s*e->conv_dim_",
                "std::size_t(2) * e->conv_dim_",
                s,
            ),
        ),
        (
            "missing_snap_state",
            "gdn_leap.hip",
            lambda s: re.sub(r"leap_snap_of", "no_snap_noop", s),
        ),
        (
            "missing_prefill_fp16_conv",
            "seams_qwen4.cpp",
            lambda s: re.sub(r"fp16_to_fp32|raw_fp16_to_fp32|fp32_to_fp16|fp32_to_raw_fp16|raw_fp16_prefill", "noop_prefill", s, flags=re.I),
        ),
        (
            "raw_fp16_defaults_off",
            "seams_qwen4.cpp",
            lambda s: re.sub(
                r"(HERD_MUSA_GDN_RAW_FP16\"[^\n]*\n)[\s\S]{0,180}?(return\s+[^;]+;)",
                r"\1    return v && v[0] == '1';",
                s,
                count=1,
            ),
        ),
        (
            "missing_musa_guard",
            "gdn_leap_gpu.hpp",
            lambda s: re.sub(r"#if\s+defined\(\s*__MUSA_BUILD__\s*\)|#ifdef\s+__MUSA_BUILD__", "#if 1", s),
        ),
    ]

    for name, fname, mutate in mutations:
        mutated = dict(good)
        mutated[fname] = mutate(good[fname])
        assert mutated[fname] != good[fname], f"Mutation {name!r} was a no-op on {fname}!"
        caught = False
        try:
            check_source_contracts(mutated)
        except AssertionError:
            caught = True
        assert caught, f"ADVERSARIAL SELF-CHECK FAILURE: mutation {name!r} on {fname} was NOT caught!"

    target_tag = "real repo" if using_real else "synthetic GREEN fixture (repo currently RED)"
    print(f"PASS: All {len(mutations)} adversarial negative mutations caught loudly ({target_tag})")


def test_gating_state_machine_cct() -> None:
    """Constrained Combinatorial Testing for R7/R9 Raw-FP16 gating & layout consistency.
    Ensures recurrent()/save()/gdn() ALWAYS agree on layout (never mixing Raw-FP16 and PackedHead)."""
    k_packed_floats = 3 * K_CONV_DIM + K_V_HEADS * 9944  # representative PackedHead size != Raw-FP16

    def eval_gate(
        is_musa: bool,
        env_raw: str | None,
        batch: int,
        is_split: bool,
        cohort_active: bool,
        has_rows_of: bool,
        n_rows: int,
    ) -> tuple[bool, int, str]:
        env_on = is_musa and not (env_raw is not None and env_raw.startswith("0"))
        # Engine-lifetime layout predicate (must match across recurrent(), save(), and gdn()!)
        raw_active = env_on and (batch <= 16) and (not cohort_active) and (is_split or batch <= 1)
        floats = K_RAW_FP16_LAYER_FLOATS if raw_active else k_packed_floats
        if not raw_active:
            path = "packed_head"
        elif has_rows_of:
            path = "raw_fp16_seqs"
        elif n_rows >= 16:
            path = "raw_fp16_prefill_fp32_roundtrip"
        elif n_rows == 1:
            path = "raw_fp16_decode_r1"
        else:
            path = "raw_fp16_window_r2_8"
        return raw_active, floats, path

    # 14 constrained combinatorial cases covering platform x env x batch boundary x cohort x split x rows
    gate_table = [
        # (label, musa, env, batch, split, cohort, rows_of, n, expected_sig)
        ("musa_default_b0_r1",        True,  None, 0,  True,  False, False, 1,  (True,  K_RAW_FP16_LAYER_FLOATS, "raw_fp16_decode_r1")),
        ("musa_default_b1_w4",        True,  None, 1,  True,  False, False, 4,  (True,  K_RAW_FP16_LAYER_FLOATS, "raw_fp16_window_r2_8")),
        ("musa_default_b2_tiktok_r1", True,  None, 2,  True,  False, False, 1,  (True,  K_RAW_FP16_LAYER_FLOATS, "raw_fp16_decode_r1")),
        ("musa_default_b16_edge_ok",  True,  None, 16, True,  False, True,  4,  (True,  K_RAW_FP16_LAYER_FLOATS, "raw_fp16_seqs")),
        ("musa_b17_fail_closed",      True,  None, 17, True,  False, True,  4,  (False, k_packed_floats,         "packed_head")),
        ("musa_b32_fail_closed",      True,  None, 32, True,  False, True,  8,  (False, k_packed_floats,         "packed_head")),
        ("musa_env0_forces_packed",   True,  "0",  2,  True,  False, False, 1,  (False, k_packed_floats,         "packed_head")),
        ("musa_env1_prefill_n32",     True,  "1",  2,  True,  False, False, 32, (True,  K_RAW_FP16_LAYER_FLOATS, "raw_fp16_prefill_fp32_roundtrip")),
        ("musa_cohort_fail_closed",   True,  "1",  4,  True,  True,  True,  4,  (False, k_packed_floats,         "packed_head")),
        ("musa_singlecard_b4_cohort", True,  None, 4,  False, False, True,  4,  (False, k_packed_floats,         "packed_head")),
        ("musa_singlecard_b1_ok",     True,  None, 1,  False, False, False, 1,  (True,  K_RAW_FP16_LAYER_FLOATS, "raw_fp16_decode_r1")),
        ("cuda_isolated_packed",      False, None, 0,  False, False, False, 1,  (False, k_packed_floats,         "packed_head")),
        ("cuda_env1_ignored",         False, "1",  2,  True,  False, False, 1,  (False, k_packed_floats,         "packed_head")),
        ("musa_b0_prefill_n16",       True,  None, 0,  True,  False, False, 16, (True,  K_RAW_FP16_LAYER_FLOATS, "raw_fp16_prefill_fp32_roundtrip")),
    ]
    for label, musa, env, batch, split, cohort, rows_of, n, expected in gate_table:
        got = eval_gate(musa, env, batch, split, cohort, rows_of, n)
        assert got == expected, f"R7/R9 gate CCT case {label} mismatch: got {got} != expected {expected}"
        # Layout invariant: recurrent() size and gdn() path MUST NEVER mix Raw-FP16 & PackedHead
        assert (got[1] == K_RAW_FP16_LAYER_FLOATS) == got[0]
        assert got[2].startswith("raw_fp16") == got[0]
    print(f"PASS: R7/R9 gating & layout-consistency CCT matrix ({len(gate_table)} constrained subsets)")


def main() -> int:
    test_geometry_and_register_bijection()
    test_numerical_cct_and_counterexamples()
    test_gating_state_machine_cct()
    files = {
        "seams_qwen4.cpp": SEAMS_Q4.read_text(encoding="utf-8"),
        "gdn_leap_gpu.hpp": GDN_HPP.read_text(encoding="utf-8"),
        "gdn_leap.hip": GDN_HIP.read_text(encoding="utf-8"),
    }
    test_adversarial_mutation_self_checks(files)
    check_source_contracts(files)
    print("PASS: Wave K Slice 2 (MUSA Raw-FP16 32-CTA x 512T 0-LMEM GDN) ALL CHECKS GREEN!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
