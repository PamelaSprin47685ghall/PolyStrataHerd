#!/usr/bin/env python3
"""Wave M10-H Adversarial QA & Algorithm-G CCT Suite:
GR Up-Gate-Mean Single-Pass R==8 Kernel (<= 3 KiB SMEM, 0 LMEM, 0 ATOM, 0-ULP).

Target production file audited (read-only by QA):
  - features/grouped-moe/src/imma_repack.hip
      * imma_gr_finish_up_gate_mean_32x256_rN_kernel<R, IS_U4_UP, UPDATE_R> (R in {2, 4, 8})
      * imma_gr_fused_norm_down_and_up_gate_mean (rows >= 5 -> <8>, grid.y == 1)

Ordered requirement set (N = 5):
  R01_TEMPLATE_R8_AND_SMEM3K_CLIFF
      Support R in {2, 4, 8} with __launch_bounds__(256, 4); eliminate s_lo_q[256]
      via 4-lane warp-shuffle byte packing; alias s_wmax[8]/s_wsum[8] in one union (32 B)
      and alias s_mix[R*32] with retired s_lo[R*64] in one union so raw static SMEM at R==8
      is <= 2,400 B (exact target 2,288 B + 532 B mp_21 ELF metadata = 2,820 B <= 3,072 B);
      forbid thread-local arrays (0 B LMEM) and static atomicAdd (0 ATOM).
  R02_4LANE_SHFL_PACK_0ULP_AND_CONVERGENT_BARRIERS
      4-lane little-endian warp-shuffle pack is bit-identical to s_lo_q[256] across
      hc_lr in {128, 256}, row_amax == 0 (0x80808080u), and m_rows in {5, 6, 7, 8};
      shuffle executes under full-warp convergent control flow (never inside tid&3==0);
      convergent __syncthreads() guards s_wmax->s_wsum union WAR, Phase-1 loop tail,
      Phase 2->3 s_lo->s_mix union WAR, and Phase-3 s_mix write->read RAW.
  R03_PHASE2_PHASE3_8ROW_EXACT_PARITY
      Scalar-unrolled 8-row Phase 2 (both IS_U4_UP=true & false, aA0..aA7 / aB0..aB7 + shfl4)
      and Phase 3 (mh0..mh7, s_mix[r*32+row32] half exchange, out_mixed write with r < m_rows
      bounds guard) match 2-pass R==4 oracle bit-for-bit (0-ULP) with zero tail OOB.
  R04_LAUNCHER_DISPATCH_R8_GRID_Y_1
      imma_gr_fused_norm_down_and_up_gate_mean dispatches share_weights && rows >= 5 BEFORE
      rows >= 3 with grid.y == (rows+7)/8 (strictly 1 for rows in [5..8]) across all 4
      (IS_U4_UP x UPDATE_R) combinations while preserving <4>, <2>, and r1 paths.
  R05_META_QA_AND_LIVE_AUDIT
      Closed-loop Meta-QA: 3 heterogeneous faithful C++ styles yield 0% FP;
      22 single-fault adversarial mutants are 100% killed on exact rule prefix;
      live repo audit against features/grouped-moe/src/imma_repack.hip.

Pure Python stdlib only. Runnable directly or via `python3 -m unittest`.
"""

from __future__ import annotations

import math
import os
import re
import struct
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

MP21_ELF_SMEM_META = 532
MP21_SMEM_CLIFF = 3072
RAW_SMEM_R8_LIMIT = 2400

# ============================================================================
# 1. Exact IEEE-754 float32 & DP4A Reference Math Helpers
# ============================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def f32_div(a: float, b: float) -> float:
    return f32(f32(a) / f32(b))


def f32_fma(a: float, b: float, c: float) -> float:
    if hasattr(math, "fma"):
        return f32(math.fma(f32(a), f32(b), f32(c)))
    return f32(float(f32(a)) * float(f32(b)) + float(f32(c)))


def f32_exp(x: float) -> float:
    x = f32(x)
    if x > 88.72283935546875:
        return float("inf")
    if x < -103.97207641601562:
        return 0.0
    return f32(math.exp(x))


def float2int_rn(x: float) -> int:
    x = f32(x)
    if math.isnan(x):
        return 0
    return int(round(x))  # Python round() is IEEE-754 round-half-to-even!


def u32(v: int) -> int:
    return v & 0xFFFFFFFF


def i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 0x100000000 if (v & 0x80000000) else v


def dp4a_u8(a: int, b: int, acc: int) -> int:
    s = 0
    for sh in (0, 8, 16, 24):
        s += ((a >> sh) & 0xFF) * ((b >> sh) & 0xFF)
    return u32(acc + s)


def det_val(seed: int, scale: float = 1.0) -> float:
    x = ((seed * 1103515245 + 12345) & 0x7FFFFFFF) / float(0x7FFFFFFF)
    return f32((x * 2.0 - 1.0) * scale)


# ============================================================================
# 2. Behavioral Models: Phase 1 4-Lane Shuffle Pack & Full Phase 1-3 Oracle
# ============================================================================

def phase1_pack_reference_s_lo_q(y_row: Sequence[float], hc_lr: int, up_out_scale: float) -> Tuple[List[int], float, int]:
    """Legacy s_lo_q[256] byte-array little-endian uint32 pack reference."""
    assert hc_lr in (128, 256)
    row_amax = 0.0
    for t in range(256):
        yt = f32(y_row[t]) if t < hc_lr else 0.0
        a = abs(yt)
        if a > row_amax:
            row_amax = a
    row_amax = f32(row_amax)
    lo_sc = f32(f32_mul(row_amax, f32(1.0 / 127.0)) if row_amax > 0.0 else 0.0)
    lo_sc = f32_mul(lo_sc, up_out_scale)
    lo_inv = f32_div(127.0, row_amax) if row_amax > 0.0 else 0.0

    s_lo_q = [0] * 256
    lo_su = 0
    for t in range(256):
        u = 0
        if t < hc_lr:
            if row_amax > 0.0:
                q = max(-127, min(127, float2int_rn(f32_mul(y_row[t], lo_inv)))) + 128
                u = q & 0xFF
            else:
                u = 128
            s_lo_q[t] = u
        lo_su = u32(lo_su + u)

    s_lo = [0x80808080] * 64
    for w in range(hc_lr >> 2):
        b0, b1, b2, b3 = s_lo_q[w * 4 : w * 4 + 4]
        s_lo[w] = u32(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))
    return s_lo, lo_sc, lo_su


def phase1_pack_4lane_shfl(
    y_row: Sequence[float],
    hc_lr: int,
    up_out_scale: float,
    style: str = "shfl_down",
    *,
    bug_big_endian: bool = False,
    bug_zero_fill_zero: bool = False,
    bug_skip_tail_hc_lr: bool = False,
) -> Tuple[List[int], float, int]:
    """256-thread simulation of 4-lane warp-shuffle uint32 packing (zero s_lo_q SMEM)."""
    assert hc_lr in (128, 256)
    row_amax = 0.0
    for t in range(256):
        yt = f32(y_row[t]) if t < hc_lr else 0.0
        a = abs(yt)
        if a > row_amax:
            row_amax = a
    row_amax = f32(row_amax)
    lo_sc = f32_mul(f32_mul(row_amax, f32(1.0 / 127.0)) if row_amax > 0.0 else 0.0, up_out_scale)
    lo_inv = f32_div(127.0, row_amax) if row_amax > 0.0 else 0.0

    # Per-thread u register across all 256 threads
    u_reg = [0] * 256
    for t in range(256):
        if t < hc_lr:
            if row_amax > 0.0:
                u_reg[t] = (max(-127, min(127, float2int_rn(f32_mul(y_row[t], lo_inv)))) + 128) & 0xFF
            else:
                u_reg[t] = 0 if bug_zero_fill_zero else 128

    lo_su = u32(sum(u_reg))
    s_lo = [0x80808080] * 64

    # Full-warp convergent shuffle (every lane in 0..31 participates)
    for w_id in range(8):
        base = w_id * 32
        lane_u = u_reg[base : base + 32]
        if style == "shfl_down":
            u1 = [lane_u[min(31, l + 1)] for l in range(32)]
            u2 = [lane_u[min(31, l + 2)] for l in range(32)]
            u3 = [lane_u[min(31, l + 3)] for l in range(32)]
            packed = [
                u32((lane_u[l] << 24) | (u1[l] << 16) | (u2[l] << 8) | u3[l])
                if bug_big_endian
                else u32(lane_u[l] | (u1[l] << 8) | (u2[l] << 16) | (u3[l] << 24))
                for l in range(32)
            ]
        elif style == "shfl_xor":
            b1 = [lane_u[l ^ 1] for l in range(32)]
            pair = [
                u32((lane_u[l] << 8) | b1[l]) if bug_big_endian else u32(lane_u[l] | (b1[l] << 8))
                for l in range(32)
            ]
            hi16 = [pair[l ^ 2] for l in range(32)]
            packed = [
                u32((pair[l] << 16) | hi16[l]) if bug_big_endian else u32(pair[l] | (hi16[l] << 16))
                for l in range(32)
            ]
        elif style == "shfl_idx":
            packed = []
            for l in range(32):
                g = l & ~3
                b0, b1, b2, b3 = lane_u[g], lane_u[g + 1], lane_u[g + 2], lane_u[g + 3]
                if bug_big_endian:
                    packed.append(u32((b0 << 24) | (b1 << 16) | (b2 << 8) | b3))
                else:
                    packed.append(u32(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)))
        else:
            raise ValueError(style)

        for l in range(32):
            tid = base + l
            if (tid & 3) == 0 and (bug_skip_tail_hc_lr or tid < hc_lr):
                s_lo[tid >> 2] = packed[l]

    return s_lo, lo_sc, lo_su


@dataclass
class GrUpBlockState:
    """Synthetic single-CTA (one b32 block of 32 output columns) state for Phase 1-3 simulation."""
    rows: int
    hc_lr: int
    is_u4_up: bool
    update_r: bool
    fused_inj: bool
    b32: int
    down_n_pad: int
    down_out_scale: float
    up_out_scale: float
    partials: List[List[float]]       # [rows][4 * down_n_pad]
    wd_scales: List[float]            # [down_n_pad]
    prev_inj: List[List[float]]       # [rows][4]
    prev_ao: List[List[float]]        # [rows][32] (for this b32 slice)
    r_io_init: List[List[List[float]]]  # [rows][4][32]
    gr_xn: List[List[List[float]]]    # [rows][4][32]
    w_up: Dict[Tuple[int, int, int], Tuple[int, int, int, int]]  # (c, l128, kt) -> uint4
    wu_scales: List[List[float]]      # [4][32]
    wu_sums: List[List[int]]          # [4][32]


def build_synthetic_gr_block(
    rows: int,
    hc_lr: int,
    is_u4_up: bool,
    update_r: bool,
    fused_inj: bool,
    b32: int,
    seed: int,
) -> GrUpBlockState:
    down_n_pad = hc_lr + 64
    partials = [
        [det_val(seed + r * 1009 + i * 17, 0.75) for i in range(4 * down_n_pad)]
        for r in range(rows)
    ]
    # Make row 0 on even seeds test exact zero-row edge when seed % 7 == 0
    if seed % 7 == 0 and rows >= 6:
        for k in range(4):
            for mr in range(hc_lr):
                partials[rows - 1][k * down_n_pad + mr] = 0.0
    wd_scales = [f32(abs(det_val(seed + 31 + mr * 7, 0.25)) + 0.05) for mr in range(down_n_pad)]
    prev_inj = [[det_val(seed + 101 + r * 13 + c * 3, 2.0) for c in range(4)] for r in range(rows)]
    prev_ao = [[det_val(seed + 211 + r * 37 + col, 1.5) for col in range(32)] for r in range(rows)]
    r_io_init = [
        [[det_val(seed + 307 + r * 131 + c * 41 + col, 1.2) for col in range(32)] for c in range(4)]
        for r in range(rows)
    ]
    gr_xn = [
        [[det_val(seed + 409 + r * 149 + c * 53 + col, 1.1) for col in range(32)] for c in range(4)]
        for r in range(rows)
    ]
    k_steps = (hc_lr >> 7) if is_u4_up else (hc_lr >> 6)
    w_up: Dict[Tuple[int, int, int], Tuple[int, int, int, int]] = {}
    for c in range(4):
        for l128 in range(128):
            for kt in range(k_steps):
                base = seed + c * 9973 + l128 * 61 + kt * 19
                w_up[(c, l128, kt)] = (
                    u32((base * 2654435761) ^ 0xA5A55A5A),
                    u32((base * 2246822519 + 1) ^ 0x3C3CC3C3),
                    u32((base * 3266489917 + 2) ^ 0x55AA33CC),
                    u32((base * 668265263 + 3) ^ 0xF0F00F0F),
                )
    wu_scales = [[f32(abs(det_val(seed + 503 + c * 43 + d, 0.02)) + 0.001) for d in range(32)] for c in range(4)]
    wu_sums = [[((seed + c * 97 + d * 13) & 0x3FFF) for d in range(32)] for c in range(4)]
    return GrUpBlockState(
        rows=rows,
        hc_lr=hc_lr,
        is_u4_up=is_u4_up,
        update_r=update_r,
        fused_inj=fused_inj,
        b32=b32,
        down_n_pad=down_n_pad,
        down_out_scale=f32(1.0),
        up_out_scale=f32(0.875),
        partials=partials,
        wd_scales=wd_scales,
        prev_inj=prev_inj,
        prev_ao=prev_ao,
        r_io_init=r_io_init,
        gr_xn=gr_xn,
        w_up=w_up,
        wu_scales=wu_scales,
        wu_sums=wu_sums,
    )


def simulate_gr_up_gate_mean(
    st: GrUpBlockState,
    tile_r: int,
    *,
    use_4lane_shfl: bool = False,
    bug_missing_p23_war: bool = False,
    bug_miss_shfl4_row5: bool = False,
    bug_miss_u8_hi_rows: bool = False,
    bug_miss_mrows_oob: bool = False,
    bug_bad_smix_idx: bool = False,
) -> Dict[str, object]:
    """Exact bit-accurate CTA-grid simulation for tile_r in {4, 8} with canary sentinels."""
    pad_rows = ((st.rows + tile_r - 1) // tile_r) * tile_r
    canary_f = f32(-987654.25)
    out_mixed = [[canary_f for _ in range(32)] for _ in range(pad_rows + 2)]
    r_io = [
        [[st.r_io_init[r][c][col] if r < st.rows else canary_f for col in range(32)] for c in range(4)]
        for r in range(pad_rows + 2)
    ]
    gr_lo = [[canary_f for _ in range(st.hc_lr)] for _ in range(pad_rows + 2)]
    out_inj = [[canary_f for _ in range(4)] for _ in range(pad_rows + 2)]

    weight_passes = 0
    grid_y = (st.rows + tile_r - 1) // tile_r
    for by in range(grid_y):
        weight_passes += 1
        row_base = by * tile_r
        m_rows = min(tile_r, st.rows - row_base)

        # Union-aliased SMEM buffer: s_lo[tile_r * 64] overlaid by s_mix[tile_r * 32]
        s_lo = [[0x80808080] * 64 for _ in range(tile_r)]
        s_lo_sc = [0.0] * tile_r
        s_lo_su = [0] * tile_r

        # Phase 1
        for r in range(tile_r):
            if r < m_rows:
                row = row_base + r
                pbase = st.partials[row]
                def finish_dot(mr: int) -> float:
                    s4 = f32_add(
                        f32_add(
                            f32_add(pbase[0 * st.down_n_pad + mr], pbase[1 * st.down_n_pad + mr]),
                            pbase[2 * st.down_n_pad + mr],
                        ),
                        pbase[3 * st.down_n_pad + mr],
                    )
                    return f32_mul(s4, f32_mul(st.wd_scales[mr], st.down_out_scale))

                if st.b32 == 0 and st.fused_inj:
                    for t in range(4):
                        out_inj[row][t] = finish_dot(st.hc_lr + t)

                y_vec = [0.0] * 256
                for t in range(st.hc_lr):
                    v = f32_mul(finish_dot(t), 0.25)
                    y = f32_div(v, f32_add(1.0, f32_exp(f32(-v))))
                    y_vec[t] = y
                    if st.b32 == 0:
                        gr_lo[row][t] = y

                if st.update_r:
                    gw = [
                        f32_mul(2.0, f32_div(1.0, f32_add(1.0, f32_exp(f32(-f32_mul(st.prev_inj[row][c], 0.25))))))
                        for c in range(4)
                    ]
                    for c in range(4):
                        for col in range(32):
                            r_io[row][c][col] = f32_fma(st.prev_ao[row][col], gw[c], r_io[row][c][col])

                if use_4lane_shfl:
                    words, lsc, lsu = phase1_pack_4lane_shfl(y_vec, st.hc_lr, st.up_out_scale, "shfl_down")
                else:
                    words, lsc, lsu = phase1_pack_reference_s_lo_q(y_vec, st.hc_lr, st.up_out_scale)
                s_lo[r] = words
                s_lo_sc[r] = lsc
                s_lo_su[r] = lsu

        # Simulate missing Phase 2->3 WAR barrier: half==1 finishes first and overwrites
        # union-aliased s_mix[0..tile_r*32-1] (= first half of s_lo!) BEFORE half==0 reads s_lo!
        s_lo_half0 = [list(row_w) for row_w in s_lo]
        s_mix = [0.0] * (tile_r * 32)

        # Phase 2 + Phase 3 per half (run half=1 first to expose any missing P2->P3 WAR!)
        mh_by_half: Dict[int, List[List[float]]] = {0: [], 1: []}
        for half in (1, 0):
            active_s_lo = s_lo if half == 1 else s_lo_half0
            if half == 0 and bug_missing_p23_war:
                # Corrupt first half of s_lo with bit-patterns of s_mix written by half==1!
                for idx_m, mv in enumerate(s_mix):
                    r_c = idx_m // 64
                    w_c = idx_m % 64
                    if r_c < tile_r:
                        active_s_lo[r_c][w_c] = f32_bits(mv)

            cA = half * 2
            cB = half * 2 + 1
            aA = [[0] * tile_r for _ in range(128)]
            aB = [[0] * tile_r for _ in range(128)]
            if st.is_u4_up:
                k128 = st.hc_lr >> 7
                for l128 in range(128):
                    k4 = l128 & 3
                    for kt in range(k128):
                        off = kt * 32 + k4
                        wA = st.w_up[(cA, l128, kt)]
                        wB = st.w_up[(cB, l128, kt)]
                        for r in range(tile_r):
                            xp = active_s_lo[r]
                            for wi, (o0, o1) in enumerate(((0, 4), (8, 12), (16, 20), (24, 28))):
                                aA[l128][r] = dp4a_u8(wA[wi] & 0x0F0F0F0F, xp[off + o0], aA[l128][r])
                                aA[l128][r] = dp4a_u8((wA[wi] >> 4) & 0x0F0F0F0F, xp[off + o1], aA[l128][r])
                                aB[l128][r] = dp4a_u8(wB[wi] & 0x0F0F0F0F, xp[off + o0], aB[l128][r])
                                aB[l128][r] = dp4a_u8((wB[wi] >> 4) & 0x0F0F0F0F, xp[off + o1], aB[l128][r])
            else:
                k64 = st.hc_lr >> 6
                for l128 in range(128):
                    k4 = l128 & 3
                    for kt in range(k64):
                        off = kt * 16 + k4
                        wA = st.w_up[(cA, l128, kt)]
                        wB = st.w_up[(cB, l128, kt)]
                        r_lim = 4 if (bug_miss_u8_hi_rows and tile_r == 8) else tile_r
                        for r in range(r_lim):
                            xp = active_s_lo[r]
                            for wi, o in enumerate((0, 4, 8, 12)):
                                aA[l128][r] = dp4a_u8(wA[wi], xp[off + o], aA[l128][r])
                                aB[l128][r] = dp4a_u8(wB[wi], xp[off + o], aB[l128][r])

            # 4-lane warp shuffle reduction
            mh_rows = [[0.0] * 32 for _ in range(tile_r)]
            for row32 in range(32):
                base_l = row32 * 4
                for r in range(tile_r):
                    if bug_miss_shfl4_row5 and r == 5:
                        dotA = aA[base_l][r]
                        dotB = aB[base_l][r]
                    else:
                        dotA = u32(aA[base_l][r] + aA[base_l + 1][r] + aA[base_l + 2][r] + aA[base_l + 3][r])
                        dotB = u32(aB[base_l][r] + aB[base_l + 1][r] + aB[base_l + 2][r] + aB[base_l + 3][r])
                    if r >= m_rows:
                        continue
                    row = row_base + r
                    lo_sc = s_lo_sc[r]
                    lo_su = s_lo_su[r]
                    wu_suA = st.wu_sums[cA][row32]
                    wu_suB = st.wu_sums[cB][row32]
                    wu_scA = st.wu_scales[cA][row32]
                    wu_scB = st.wu_scales[cB][row32]
                    if st.is_u4_up:
                        sdA = i32(dotA - (wu_suA << 7) - (lo_su << 3) + (st.hc_lr << 10))
                        sdB = i32(dotB - (wu_suB << 7) - (lo_su << 3) + (st.hc_lr << 10))
                    else:
                        sdA = i32(dotA - ((wu_suA + lo_su) << 7) + st.hc_lr * 16384)
                        sdB = i32(dotB - ((wu_suB + lo_su) << 7) + st.hc_lr * 16384)
                    gateA = f32_mul(f32(sdA), f32_mul(wu_scA, lo_sc))
                    sigA = f32_div(1.0, f32_add(1.0, f32_exp(f32(-gateA))))
                    mh = f32_fma(st.gr_xn[row][cA][row32], sigA, 0.0)
                    gateB = f32_mul(f32(sdB), f32_mul(wu_scB, lo_sc))
                    sigB = f32_div(1.0, f32_add(1.0, f32_exp(f32(-gateB))))
                    mh = f32_fma(st.gr_xn[row][cB][row32], sigB, mh)
                    if half == 1:
                        s_idx = (row32 * tile_r + r) if bug_bad_smix_idx else (r * 32 + row32)
                        s_mix[s_idx] = mh
                    mh_rows[r][row32] = mh
            mh_by_half[half] = mh_rows

        # Write out_mixed from half==0
        for r in range(tile_r):
            if r < m_rows or bug_miss_mrows_oob:
                for row32 in range(32):
                    val = f32_mul(f32_add(mh_by_half[0][r][row32], s_mix[r * 32 + row32]), 0.25)
                    out_mixed[row_base + r][row32] = val

    return {
        "out_mixed": out_mixed,
        "r_io": r_io,
        "gr_lo": gr_lo,
        "out_inj": out_inj,
        "canary": canary_f,
        "weight_passes": weight_passes,
        "grid_y": grid_y,
    }


# ============================================================================
# 3. C++ Lexical Stripper, Brace Parser & Static SMEM/Barrier/Launcher Auditor
# ============================================================================

def strip_cpp_comments_and_strings(src: str) -> str:
    """Replace // comments, /* */ comments, and string literals with spaces (preserve newlines)."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            out.append("  ")
            i += 2
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            out.append("  ")
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
        elif c in ('"', "'"):
            q = c
            out.append(" ")
            i += 1
            while i < n:
                ch = src[i]
                if ch == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                out.append("\n" if ch == "\n" else " ")
                i += 1
                if ch == q:
                    break
        else:
            out.append(c)
            i += 1
    return "".join(out)


def find_matching(src: str, open_idx: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    for i in range(open_idx, len(src)):
        ch = src[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_function_block(clean: str, fn_name: str) -> Optional[Tuple[str, str]]:
    """Return (header_including_template, body_inside_outer_braces) for fn_name."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(clean):
        lp = m.end() - 1
        rp = find_matching(clean, lp, "(", ")")
        if rp < 0:
            continue
        j = rp + 1
        while j < len(clean) and clean[j] in " \t\r\n":
            j += 1
        # Allow noexcept / const qualifiers between ) and {
        qual = re.match(r"(?:(?:noexcept|const)\s*)*", clean[j:])
        if qual:
            j += qual.end()
        if j < len(clean) and clean[j] == "{":
            end = find_matching(clean, j, "{", "}")
            if end < 0:
                continue
            # Scan backwards up to 400 chars for template<...> / __global__ / __launch_bounds__
            start = max(0, m.start() - 400)
            hdr_slice = clean[start : m.start()]
            # Cut after last `;` or `}` in hdr_slice
            cut = max(hdr_slice.rfind(";"), hdr_slice.rfind("}"))
            hdr = hdr_slice[cut + 1 :] + clean[m.start() : j]
            return hdr, clean[j + 1 : end]
    return None


TYPE_SIZES: Dict[str, int] = {
    "uint8_t": 1,
    "int8_t": 1,
    "char": 1,
    "unsigned char": 1,
    "uint16_t": 2,
    "int16_t": 2,
    "__half": 2,
    "uint32_t": 4,
    "int32_t": 4,
    "unsigned int": 4,
    "unsigned": 4,
    "int": 4,
    "float": 4,
    "uint64_t": 8,
    "int64_t": 8,
    "double": 8,
    "float2": 8,
    "uint2": 8,
    "float4": 16,
    "uint4": 16,
}


def eval_int_expr(expr: str, env: Dict[str, int]) -> Optional[int]:
    e = expr.strip()
    if not e:
        return None
    for k, v in env.items():
        e = re.sub(rf"\b{re.escape(k)}\b", str(v), e)
    e = re.sub(r"(\d+)[uUlL]+\b", r"\1", e)
    if not re.fullmatch(r"[\d\s+\-*/()<>|&]+", e):
        return None
    try:
        return int(eval(e, {"__builtins__": {}}, {}))  # noqa: S307 - sanitized numeric expr
    except Exception:
        return None


def _parse_fields_block(
    block: str,
    is_union: bool,
    env: Dict[str, int],
    union_groups: List[Set[str]],
    all_fields: Dict[str, int],
) -> int:
    """Recursively compute byte size of a struct/union body and record union sibling groups."""
    i = 0
    n = len(block)
    total = 0
    max_sz = 0
    group_names: Set[str] = set()

    def record_member(sz: int, names: Set[str]) -> None:
        nonlocal total, max_sz
        if is_union:
            if sz > max_sz:
                max_sz = sz
            group_names.update(names)
        else:
            # Align to 4 bytes for 4+ byte members
            align = 4 if sz >= 4 else sz
            if align > 1 and (total % align) != 0:
                total += align - (total % align)
            total += sz

    while i < n:
        while i < n and block[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        m_comp = re.match(r"(struct|union)\b(?:\s+\w+)?\s*\{", block[i:])
        if m_comp:
            kind = m_comp.group(1)
            ob = i + m_comp.end() - 1
            cb = find_matching(block, ob, "{", "}")
            if cb < 0:
                break
            inner = block[ob + 1 : cb]
            sub_fields: Dict[str, int] = {}
            sub_unions: List[Set[str]] = []
            sub_sz = _parse_fields_block(inner, kind == "union", env, sub_unions, sub_fields)
            union_groups.extend(sub_unions)
            all_fields.update(sub_fields)
            # Check optional trailing var/array before `;`
            semi = block.find(";", cb + 1)
            if semi < 0:
                semi = n
            tail = block[cb + 1 : semi].strip()
            mult = 1
            for am in re.finditer(r"\[([^\]]+)\]", tail):
                dim = eval_int_expr(am.group(1), env)
                if dim is not None:
                    mult *= dim
            vname = re.sub(r"\[[^\]]*\]", "", tail).strip()
            names = set(sub_fields.keys())
            if vname:
                names.add(vname)
            record_member(sub_sz * mult, names)
            i = semi + 1
            continue

        semi = block.find(";", i)
        if semi < 0:
            semi = n
        stmt = block[i:semi].strip()
        i = semi + 1
        if not stmt:
            continue
        # Match scalar/array declaration: `<type> name1[d1], name2[d2]`
        matched_type = None
        for tname in sorted(TYPE_SIZES.keys(), key=len, reverse=True):
            tm = re.match(rf"^(?:const\s+)?{re.escape(tname)}\b\s+(.*)$", stmt)
            if tm:
                matched_type = (tname, TYPE_SIZES[tname], tm.group(1))
                break
        if matched_type is None:
            continue
        _, tsz, rest = matched_type
        for decl in rest.split(","):
            decl = decl.strip()
            if not decl:
                continue
            vm = re.match(r"^(\w+)((?:\s*\[[^\]]+\])*)", decl)
            if not vm:
                continue
            vname = vm.group(1)
            dims_s = vm.group(2)
            mult = 1
            for am in re.finditer(r"\[([^\]]+)\]", dims_s):
                dim = eval_int_expr(am.group(1), env)
                if dim is not None:
                    mult *= dim
            sz = tsz * mult
            all_fields[vname] = sz
            record_member(sz, {vname})

    if is_union and len(group_names) >= 2:
        union_groups.append(group_names)
    return max_sz if is_union else total


def analyze_shared_memory(body: str, r_val: int) -> Tuple[int, List[Set[str]], Dict[str, int]]:
    """Parse all `__shared__` declarations in kernel body at given R."""
    env = {"R": r_val}
    # Pick up local constexpr ints in body (e.g., kTile = ...)
    for cm in re.finditer(r"\bconstexpr\s+int\s+(\w+)\s*=\s*([^;]+);", body):
        val = eval_int_expr(cm.group(2), env)
        if val is not None:
            env[cm.group(1)] = val

    total_bytes = 0
    union_groups: List[Set[str]] = []
    all_fields: Dict[str, int] = {}

    pos = 0
    while True:
        m = re.search(r"\b__shared__\s+", body[pos:])
        if not m:
            break
        start = pos + m.end()
        # Find end of declaration (handle struct/union braces)
        m_comp = re.match(r"(struct|union)\b(?:\s+\w+)?\s*\{", body[start:])
        if m_comp:
            ob = start + m_comp.end() - 1
            cb = find_matching(body, ob, "{", "}")
            if cb < 0:
                break
            semi = body.find(";", cb + 1)
            if semi < 0:
                break
            decl_text = body[start : semi + 1]
            pos = semi + 1
        else:
            semi = body.find(";", start)
            if semi < 0:
                break
            decl_text = body[start : semi + 1]
            pos = semi + 1

        sub_unions: List[Set[str]] = []
        sub_fields: Dict[str, int] = {}
        sz = _parse_fields_block(decl_text, False, env, sub_unions, sub_fields)
        # Align each top-level __shared__ object to 4 bytes
        if sz >= 4 and (total_bytes % 4) != 0:
            total_bytes += 4 - (total_bytes % 4)
        total_bytes += sz
        union_groups.extend(sub_unions)
        all_fields.update(sub_fields)

    return total_bytes, union_groups, all_fields


def enclosing_if_conditions(body: str, idx: int) -> List[str]:
    """Return list of `if (...)` conditions whose braced body encloses `idx`."""
    conds: List[str] = []
    for im in re.finditer(r"\bif\s*(?:constexpr\s*)?\(", body[:idx]):
        lp = im.end() - 1
        rp = find_matching(body, lp, "(", ")")
        if rp < 0:
            continue
        cond = " ".join(body[lp + 1 : rp].split())
        j = rp + 1
        while j < len(body) and body[j] in " \t\r\n":
            j += 1
        if j < len(body) and body[j] == "{":
            eb = find_matching(body, j, "{", "}")
            if j < idx < eb:
                conds.append(cond)
        else:
            semi = body.find(";", j)
            if j <= idx < semi:
                conds.append(cond)
    return conds


def is_thread_divergent_cond(cond: str) -> bool:
    """Return True if condition depends on thread-varying lane/tid/half/k4 (not CTA-uniform)."""
    return bool(re.search(r"\b(?:tid|threadIdx|half|k4|l128|row32|lane)\b", cond))


def audit_wave_m10h_source(hip_src: str) -> List[str]:
    """Audit Wave M10-H requirements R01..R04 against C++/HIP source text."""
    errs: List[str] = []
    clean = strip_cpp_comments_and_strings(hip_src)

    # ---- Locate kernel ----
    kinfo = extract_function_block(clean, "imma_gr_finish_up_gate_mean_32x256_rN_kernel")
    if kinfo is None:
        errs.append("R01_KERNEL_MISSING: `imma_gr_finish_up_gate_mean_32x256_rN_kernel` not found")
        return errs
    khdr, kbody = kinfo

    # ==================== R01: Template R==8, <= 3 KiB SMEM, 0 LMEM, 0 ATOM ====================
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", khdr):
        errs.append("R01_LAUNCH_BOUNDS: kernel must keep `__launch_bounds__(256, 4)`")

    sa_m = re.search(r"static_assert\s*\(([^;]+)\)\s*;", kbody)
    if sa_m:
        if not re.search(r"\bR\s*==\s*8\b", sa_m.group(1)):
            errs.append(f"R01_STATIC_ASSERT_NO_R8: static_assert does not permit R == 8 (`{sa_m.group(1).strip()}`)")
    else:
        errs.append("R01_STATIC_ASSERT_MISSING: expected `static_assert` permitting R in {2, 4, 8}")

    smem_r8, union_groups, smem_fields = analyze_shared_memory(kbody, 8)
    if "s_lo_q" in smem_fields:
        errs.append(
            "R01_S_LO_Q_RESIDUAL: `s_lo_q[256]` byte buffer must be eliminated via 4-lane warp-shuffle packing"
        )

    def share_same_union(a: str, b: str) -> bool:
        return any((a in g and b in g) for g in union_groups)

    if "s_lo" not in smem_fields or "s_mix" not in smem_fields:
        errs.append("R01_SMEM_FIELDS_MISSING: kernel must declare shared `s_lo` and `s_mix`")
    elif not share_same_union("s_lo", "s_mix"):
        errs.append(
            "R01_S_LO_S_MIX_NOT_UNIONED: `s_mix[R*32]` must union-alias retired `s_lo[R*64]` to stay <= 3 KiB at R==8"
        )

    if "s_wmax" not in smem_fields or "s_wsum" not in smem_fields:
        errs.append("R01_SWMAX_SWSUM_MISSING: kernel must declare shared `s_wmax` and `s_wsum`")
    elif not share_same_union("s_wmax", "s_wsum"):
        errs.append("R01_SWMAX_SWSUM_NOT_UNIONED: `s_wmax[8]` and `s_wsum[8]` must share one 32 B union")

    elf_smem_r8 = smem_r8 + MP21_ELF_SMEM_META
    if smem_r8 > RAW_SMEM_R8_LIMIT or elf_smem_r8 > MP21_SMEM_CLIFF:
        errs.append(
            f"R01_SMEM_OVER_3KB_CLIFF: R==8 raw SMEM={smem_r8} B (est. ELF={elf_smem_r8} B) "
            f"exceeds limit (raw<={RAW_SMEM_R8_LIMIT} B, ELF<={MP21_SMEM_CLIFF} B)"
        )

    # Zero thread-local arrays (LMEM killer) - ignore __shared__ declarations
    kbody_no_shared = kbody
    # Remove __shared__ blocks from copy before checking local arrays
    tmp_parts: List[str] = []
    pos = 0
    while True:
        sm = re.search(r"\b__shared__\s+", kbody_no_shared[pos:])
        if not sm:
            tmp_parts.append(kbody_no_shared[pos:])
            break
        tmp_parts.append(kbody_no_shared[pos : pos + sm.start()])
        st = pos + sm.end()
        mc = re.match(r"(struct|union)\b(?:\s+\w+)?\s*\{", kbody_no_shared[st:])
        if mc:
            cb = find_matching(kbody_no_shared, st + mc.end() - 1, "{", "}")
            semi = kbody_no_shared.find(";", cb + 1) if cb >= 0 else -1
            pos = (semi + 1) if semi >= 0 else len(kbody_no_shared)
        else:
            semi = kbody_no_shared.find(";", st)
            pos = (semi + 1) if semi >= 0 else len(kbody_no_shared)
    local_body = "".join(tmp_parts)
    for lm in re.finditer(
        r"\b(?:unsigned\s+int|uint32_t|int32_t|int|float|uint8_t|__half|uint4|float4)\s+(\w+)\s*\[\s*([^\]]+)\s*\]",
        local_body,
    ):
        errs.append(f"R01_LOCAL_ARRAY_LMEM: thread-local array `{lm.group(0)}` spills to LMEM on mp_21")

    if re.search(r"\batomic(?:Add|Max|Min|Exch|CAS|Inc|Dec|And|Or|Xor)\b", kbody):
        errs.append("R01_STATIC_ATOMIC_FORBIDDEN: kernel contains static atomic instruction (3.65x S80 penalty)")

    # ==================== R02: 4-Lane Shuffle Pack & Convergent Barriers ====================
    # Locate Phase 1 (before Phase 2 accumulators `aA0`) and Phase 3 (`finish_row` / `s_mix`)
    m_p2 = re.search(r"\baA0\b", kbody)
    m_p3_mix_wr = re.search(r"\bs_mix\s*\[[^\]]+\]\s*=", kbody)
    m_p3_mix_rd = re.search(r"out_mixed\s*\[", kbody)
    if not m_p2:
        errs.append("R02_PHASE2_NOT_FOUND: cannot locate Phase 2 accumulator `aA0`")
        return errs
    p1_body = kbody[: m_p2.start()]

    # Verify s_lo write in Phase 1 uses 4-lane warp shuffle (down / xor / idx) with little-endian shifts
    shfl_matches = list(re.finditer(r"\b__shfl(?:_down|_xor|)_sync\s*\([^;]+\)", p1_body))
    if not shfl_matches:
        errs.append("R02_SHFL_PACK_MISSING: Phase 1 must pack 4 quantized bytes using 4-lane `__shfl*_sync`")
    else:
        for sm in shfl_matches:
            conds = enclosing_if_conditions(p1_body, sm.start())
            bad_conds = [c for c in conds if is_thread_divergent_cond(c)]
            if bad_conds:
                errs.append(
                    f"R02_DIVERGENT_SHFL_PACK: `__shfl*_sync` inside thread-divergent guard `{bad_conds[0]}`"
                )
                break

    # Verify little-endian shift pattern (never reversed `(u << 24) | (u1 << 16)`)
    has_le_4byte = bool(
        re.search(r"<<\s*8\b", p1_body)
        and re.search(r"<<\s*16\b", p1_body)
        and re.search(r"<<\s*24\b", p1_body)
    )
    has_le_2step = bool(re.search(r"<<\s*8\b", p1_body) and re.search(r"<<\s*16\b", p1_body))
    if not (has_le_4byte or has_le_2step):
        errs.append("R02_PACK_SHIFTS_MISSING: Phase 1 missing little-endian byte-pack shifts (`<< 8` / `<< 16`)")
    # Detect explicit big-endian inversion: `(u << 24) | (... << 16) | (... << 8)`
    if re.search(r"\bu\b\s*<<\s*24\b", p1_body) or re.search(r"\bpair\b\s*<<\s*16\b", p1_body):
        errs.append("R02_BIG_ENDIAN_PACK_BUG: Phase 1 byte-pack shifts reversed to big-endian")

    # Verify s_lo write uses `tid >> 2` (or `tid / 4`) under `(tid & 3) == 0` AND `tid < hc_lr` (hc_lr=128 safety!)
    m_slo_wr = re.search(r"\bs_lo\s*\[[^\]]*(?:tid\s*>>\s*2|tid\s*/\s*4)[^\]]*\]\s*=", p1_body)
    if not m_slo_wr:
        errs.append("R02_S_LO_SHFL_STORE_MISSING: Phase 1 must write packed uint32 into `s_lo[r * 64 + (tid >> 2)]`")
    else:
        wr_conds = enclosing_if_conditions(p1_body, m_slo_wr.start())
        joined_wr = " && ".join(wr_conds)
        if not re.search(r"\(\s*tid\s*&\s*3\s*\)\s*==\s*0|tid\s*%\s*4\s*==\s*0", joined_wr):
            errs.append("R02_S_LO_STORE_MISSING_LANE0_GUARD: Phase 1 `s_lo` store missing `(tid & 3) == 0` guard")
        if not re.search(r"\btid\s*<\s*hc_lr\b|\(\s*tid\s*>>\s*2\s*\)\s*<\s*\(\s*hc_lr\s*>>\s*2\s*\)", joined_wr):
            errs.append("R02_S_LO_STORE_MISSING_HCLR_GUARD: Phase 1 `s_lo` store missing `tid < hc_lr` bound guard (hc_lr=128 safety)")

    # Verify zero-row fallback still preserves 0x80808080u / 128u bias
    if "0x80808080" not in p1_body:
        errs.append("R02_ZERO_PAD_MISSING: Phase 1 must preserve `0x80808080u` zero-bias fill for inactive rows")

    # Barrier 1: s_wmax -> s_wsum union WAR barrier
    m_bmax = re.search(r"\bimma_block_max_256_shfl\s*\(", p1_body)
    m_bsum = re.search(r"\bimma_block_sum_u_256_shfl\s*\(", p1_body)
    if not (m_bmax and m_bsum and m_bmax.start() < m_bsum.start()):
        errs.append("R02_REDUCTION_HELPERS_MISSING: Phase 1 must invoke block_max then block_sum")
    else:
        between_max_sum = p1_body[m_bmax.end() : m_bsum.start()]
        syncs_between = list(re.finditer(r"\b__syncthreads\s*\(\s*\)", between_max_sum))
        if not syncs_between:
            errs.append(
                "R02_MISSING_SWMAX_SWSUM_WAR_BARRIER: missing convergent `__syncthreads()` between "
                "`s_wmax` (block_max) and union-aliased `s_wsum` (block_sum)"
            )
        else:
            conv_ok = False
            for sy in syncs_between:
                abs_pos = m_bmax.end() + sy.start()
                if not any(is_thread_divergent_cond(c) for c in enclosing_if_conditions(p1_body, abs_pos)):
                    conv_ok = True
                    break
            if not conv_ok:
                errs.append("R02_DIVERGENT_SWMAX_SWSUM_BARRIER: `__syncthreads()` between block_max and block_sum is thread-divergent")

    # Barrier 2: Phase 1 loop tail convergent __syncthreads() (outside `if (r < m_rows)`)
    m_p1_for = re.search(r"\bfor\s*\(\s*int\s+r\s*=\s*0\s*;\s*r\s*<\s*R\s*;", p1_body)
    if not m_p1_for:
        errs.append("R02_PHASE1_FOR_LOOP_MISSING: missing `for (int r = 0; r < R; ...)` loop in Phase 1")
    else:
        ob = p1_body.find("{", m_p1_for.end())
        cb = find_matching(p1_body, ob, "{", "}")
        p1_loop_body = p1_body[ob + 1 : cb]
        # Must have a __syncthreads() at top level of the for-loop (not nested in if(r<m_rows))
        tail_syncs = [
            sy
            for sy in re.finditer(r"\b__syncthreads\s*\(\s*\)", p1_loop_body)
            if not enclosing_if_conditions(p1_loop_body, sy.start())
        ]
        if not tail_syncs:
            errs.append("R02_MISSING_PHASE1_LOOP_TAIL_BARRIER: Phase 1 `for (r = 0..R)` missing top-level convergent `__syncthreads()`")

    # Barrier 3: Phase 2 -> Phase 3 s_lo -> s_mix union WAR barrier
    if not m_p3_mix_wr:
        errs.append("R02_SMIX_WRITE_MISSING: Phase 3 missing write to `s_mix[...]`")
    else:
        # Must have a convergent __syncthreads() AFTER last Phase 2 read of `s_lo` and BEFORE `s_mix[...] =`
        p2_to_p3 = kbody[m_p2.start() : m_p3_mix_wr.start()]
        s_lo_reads = list(re.finditer(r"\bs_lo\b", p2_to_p3))
        if not s_lo_reads:
            errs.append("R02_PHASE2_SLO_READ_MISSING: Phase 2 never reads `s_lo`")
        else:
            after_last_slo = p2_to_p3[s_lo_reads[-1].end() :]
            war_syncs = list(re.finditer(r"\b__syncthreads\s*\(\s*\)", after_last_slo))
            war_conv_ok = False
            for sy in war_syncs:
                abs_pos = m_p2.start() + s_lo_reads[-1].end() + sy.start()
                if not any(is_thread_divergent_cond(c) for c in enclosing_if_conditions(kbody, abs_pos)):
                    war_conv_ok = True
                    break
            if not war_conv_ok:
                errs.append(
                    "R02_MISSING_P2_TO_P3_UNION_WAR_BARRIER: missing convergent `__syncthreads()` after Phase 2 "
                    "`s_lo` reads and before Phase 3 union-aliased `s_mix` writes"
                )

    # Barrier 4: Phase 3 s_mix write -> out_mixed read RAW barrier
    if m_p3_mix_wr and m_p3_mix_rd and m_p3_mix_wr.start() < m_p3_mix_rd.start():
        p3_mid = kbody[m_p3_mix_wr.end() : m_p3_mix_rd.start()]
        raw_conv_ok = False
        for sy in re.finditer(r"\b__syncthreads\s*\(\s*\)", p3_mid):
            abs_pos = m_p3_mix_wr.end() + sy.start()
            if not any(is_thread_divergent_cond(c) for c in enclosing_if_conditions(kbody, abs_pos)):
                raw_conv_ok = True
                break
        if not raw_conv_ok:
            errs.append("R02_MISSING_P3_SMIX_RAW_BARRIER: missing convergent `__syncthreads()` between `s_mix` write and `out_mixed` read")
    else:
        errs.append("R02_PHASE3_OUT_MIXED_MISSING: Phase 3 missing `out_mixed` write after `s_mix`")

    # Global check: NO __syncthreads() anywhere in kernel inside thread-divergent guard
    for sy in re.finditer(r"\b__syncthreads\s*\(\s*\)", kbody):
        bad = [c for c in enclosing_if_conditions(kbody, sy.start()) if is_thread_divergent_cond(c)]
        if bad:
            errs.append(f"R02_DIVERGENT_BARRIER: `__syncthreads()` inside thread-divergent condition `{bad[0]}`")
            break

    # ==================== R03: Phase 2 & Phase 3 8-Row Exact Scalar Expansion ====================
    # Check 8 scalar accumulators aA0..aA7, aB0..aB7 and mh0..mh7
    for idx in range(8):
        for sym in (f"aA{idx}", f"aB{idx}", f"mh{idx}"):
            if not re.search(rf"\b{sym}\b", kbody):
                errs.append(f"R03_MISSING_SCALAR_ROW_{idx}: missing scalar `{sym}` for R==8 expansion")

    # Check BOTH IS_U4_UP=true and IS_U4_UP=false Phase 2 branches accumulate all 8 rows (offsets 256..448)
    m_isu4 = re.search(r"\bif\s+constexpr\s*\(\s*IS_U4_UP\s*\)\s*\{", kbody)
    if not m_isu4:
        errs.append("R03_IS_U4_UP_BRANCH_MISSING: missing `if constexpr (IS_U4_UP)` in Phase 2")
    else:
        u4_ob = m_isu4.end() - 1
        u4_cb = find_matching(kbody, u4_ob, "{", "}")
        u4_blk = kbody[u4_ob + 1 : u4_cb]
        # Locate matching else { ... }
        m_else = re.match(r"\s*else\s*\{", kbody[u4_cb + 1 :])
        u8_blk = ""
        if m_else:
            u8_ob = u4_cb + 1 + m_else.end() - 1
            u8_cb = find_matching(kbody, u8_ob, "{", "}")
            u8_blk = kbody[u8_ob + 1 : u8_cb]
        else:
            errs.append("R03_IS_U8_UP_BRANCH_MISSING: missing `else` (U8 hc_up) branch in Phase 2")

        for bname, blk in (("U4", u4_blk), ("U8", u8_blk)):
            if not blk:
                continue
            for idx in range(4, 8):
                if not (re.search(rf"\baA{idx}\b", blk) and re.search(rf"\baB{idx}\b", blk)):
                    errs.append(f"R03_PHASE2_{bname}_MISSING_ROW_{idx}: Phase 2 {bname} branch omits aA{idx}/aB{idx}")
                off_val = idx * 64
                if not re.search(rf"\b{off_val}\b|\b{idx}\s*\*\s*64\b", blk):
                    errs.append(f"R03_PHASE2_{bname}_MISSING_OFFSET_{off_val}: Phase 2 {bname} omits s_lo row {idx} offset {off_val}")

    # Check shfl4 reduction covers all 8 rows (aA4..aA7 and aB4..aB7)
    shfl_region = kbody[m_p2.start() : (m_p3_mix_wr.start() if m_p3_mix_wr else len(kbody))]
    for idx in range(4, 8):
        if not (
            re.search(rf"\bshfl4\s*\(\s*aA{idx}\s*\)|__shfl_xor_sync\s*\([^;]*\baA{idx}\b", shfl_region)
            and re.search(rf"\bshfl4\s*\(\s*aB{idx}\s*\)|__shfl_xor_sync\s*\([^;]*\baB{idx}\b", shfl_region)
        ):
            errs.append(f"R03_SHFL4_MISSING_ROW_{idx}: 4-lane shuffle reduction omits aA{idx}/aB{idx}")

    # Check Phase 3 s_mix write uses stride 32 under `half == 1`
    if m_p3_mix_wr:
        smix_wr_stmt = kbody[m_p3_mix_wr.start() : kbody.find(";", m_p3_mix_wr.start())]
        if not re.search(r"\bs_mix\s*\[\s*r\s*\*\s*32\s*\+\s*row32\s*\]", smix_wr_stmt):
            errs.append(f"R03_SMIX_STRIDE_BUG: Phase 3 `s_mix` write must use `s_mix[r * 32 + row32]` (got `{smix_wr_stmt.strip()}`)")
        smix_conds = enclosing_if_conditions(kbody, m_p3_mix_wr.start())
        if not any(re.search(r"\bhalf\s*==\s*1\b", c) for c in smix_conds):
            errs.append("R03_SMIX_WRITE_MISSING_HALF1_GUARD: Phase 3 `s_mix` write must be guarded by `half == 1`")

    # Check Phase 3 finish_row + out_mixed write cover rows 4..7 AND guard `< m_rows`
    p3_body = kbody[m_p3_mix_wr.start() :] if m_p3_mix_wr else ""
    for idx in range(4, 8):
        if not re.search(rf"\bmh{idx}\s*=\s*finish_row\s*\(\s*{idx}\s*,\s*aA{idx}\s*,\s*aB{idx}\s*\)", p3_body):
            errs.append(f"R03_PHASE3_FINISH_ROW_MISSING_{idx}: Phase 3 missing `mh{idx} = finish_row({idx}, aA{idx}, aB{idx})`")
        # Out-mixed write must exist AND be guarded by `{idx} < m_rows` (or `m_rows > {idx}`)
        m_om = re.search(rf"out_mixed\s*\[\s*size_t\s*\(\s*row_base\s*\+\s*{idx}\s*\)", p3_body)
        if not m_om:
            errs.append(f"R03_OUT_MIXED_MISSING_ROW_{idx}: Phase 3 missing `out_mixed` write for row offset {idx}")
        else:
            conds = enclosing_if_conditions(p3_body, m_om.start())
            if not any(
                re.search(rf"\b{idx}\s*<\s*m_rows\b|\bm_rows\s*>\s*{idx}\b", c) for c in conds
            ):
                errs.append(f"R03_OUT_MIXED_UNBOUNDED_ROW_{idx}: `out_mixed` write for row {idx} lacks `{idx} < m_rows` guard")

    # ==================== R04: Launcher Dispatch R==8 with grid.y == 1 ====================
    linfo = extract_function_block(clean, "imma_gr_fused_norm_down_and_up_gate_mean")
    if linfo is None:
        errs.append("R04_LAUNCHER_MISSING: `imma_gr_fused_norm_down_and_up_gate_mean` not found")
        return errs
    _, lbody = linfo

    # Find all `imma_gr_finish_up_gate_mean_32x256_rN_kernel<R, ...>` launch occurrences
    m_r8_first = re.search(r"imma_gr_finish_up_gate_mean_32x256_rN_kernel\s*<\s*8\s*,", lbody)
    m_r4_first = re.search(r"imma_gr_finish_up_gate_mean_32x256_rN_kernel\s*<\s*4\s*,", lbody)
    m_r2_first = re.search(r"imma_gr_finish_up_gate_mean_32x256_rN_kernel\s*<\s*2\s*,", lbody)
    m_r1_first = re.search(r"imma_gr_finish_up_gate_mean_32x256_kernel\s*<", lbody)

    if not m_r8_first:
        errs.append("R04_R8_DISPATCH_MISSING: launcher never dispatches `imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, ...>`")
    else:
        if m_r4_first and m_r8_first.start() > m_r4_first.start():
            errs.append(
                "R04_R8_SHADOWED_BY_R4: `<8>` dispatch appears AFTER `<4>` (`rows >= 3` would hijack rows 5..8!)"
            )
        # Check enclosing `if` of `<8>` dispatch checks `share_weights` and `rows >= 5` (or `rows > 4`)
        r8_conds = enclosing_if_conditions(lbody, m_r8_first.start())
        r8_gate = next(
            (c for c in r8_conds if "share_weights" in c and re.search(r"\brows\s*>=\s*5\b|\brows\s*>\s*4\b", c)),
            None,
        )
        if r8_gate is None:
            errs.append("R04_R8_GATE_MISSING: `<8>` dispatch must be gated by `share_weights && rows >= 5` (or `rows > 4`)")
        else:
            # Extract the enclosing `if (share_weights && rows >= 5) { ... }` block
            r8_blk = ""
            for im in re.finditer(r"\bif\s*\(", lbody[: m_r8_first.start()]):
                lp = im.end() - 1
                rp = find_matching(lbody, lp, "(", ")")
                if rp < 0:
                    continue
                c = " ".join(lbody[lp + 1 : rp].split())
                if c == r8_gate:
                    ob = lbody.find("{", rp)
                    cb = find_matching(lbody, ob, "{", "}")
                    if ob < m_r8_first.start() < cb:
                        r8_blk = lbody[ob + 1 : cb]
                        break
            # Check ugrid(x, y) using balanced-paren extraction (handles nested `unsigned((rows + 7) / 8)`!)
            ug_m = re.search(r"\bugrid\s*\(", r8_blk)
            if not ug_m:
                errs.append("R04_R8_UGRID_MISSING: missing `dim3 ugrid(64u, ...)` inside `<8>` dispatch block")
            else:
                ug_lp = ug_m.end() - 1
                ug_rp = find_matching(r8_blk, ug_lp, "(", ")")
                ug_args_raw = r8_blk[ug_lp + 1 : ug_rp] if ug_rp > ug_lp else ""
                # Split top-level comma args
                args: List[str] = []
                dep = 0
                cur_a: List[str] = []
                for ch in ug_args_raw:
                    if ch == "(":
                        dep += 1
                    elif ch == ")":
                        dep -= 1
                    if ch == "," and dep == 0:
                        args.append("".join(cur_a).strip())
                        cur_a = []
                    else:
                        cur_a.append(ch)
                if cur_a:
                    args.append("".join(cur_a).strip())
                if len(args) < 2:
                    errs.append(f"R04_R8_UGRID_ARGS: expected 2D `ugrid(64u, grid_y)` (got `{ug_args_raw}`)")
                else:
                    gx_val = eval_int_expr(args[0], {})
                    if gx_val != 64:
                        errs.append(f"R04_R8_BAD_GRID_X: `<8>` ugrid.x `{args[0]}` evaluates to {gx_val}, expected 64")
                    # Strip C++ functional casts like `unsigned(...)` / `static_cast<unsigned>(...)` before numeric eval
                    gy_clean = re.sub(r"\b(?:unsigned|int|size_t|uint32_t)\s*\(", "(", args[1])
                    gy_clean = re.sub(r"\bstatic_cast\s*<[^>]+>\s*\(", "(", gy_clean)
                    gy_clean = gy_clean.replace("/", "//")
                    gy_ok = True
                    for test_r in (5, 6, 7, 8):
                        v = eval_int_expr(gy_clean, {"rows": test_r})
                        if v != 1:
                            gy_ok = False
                            break
                    if not gy_ok:
                        errs.append(
                            f"R04_R8_BAD_GRID_Y: `<8>` ugrid.y `{args[1]}` must evaluate to 1 for all rows in [5..8] "
                            "(`(rows + 7) / 8` or `1u`, NEVER `(rows + 3) / 4`)"
                        )
            # All 4 (IS_U4_UP x UPDATE_R) combinations must be instantiated for R==8
            for u4_b in ("true", "false"):
                for upd_b in ("true", "false"):
                    if not re.search(
                        rf"imma_gr_finish_up_gate_mean_32x256_rN_kernel\s*<\s*8\s*,\s*{u4_b}\s*,\s*{upd_b}\s*>",
                        r8_blk,
                    ):
                        errs.append(f"R04_R8_MISSING_INST_{u4_b}_{upd_b}: `<8, {u4_b}, {upd_b}>` not dispatched in launcher")

    if not m_r4_first:
        errs.append("R04_R4_PATH_LOST: launcher lost `<4, ...>` dispatch for rows in [3..4]")
    if not m_r2_first:
        errs.append("R04_R2_PATH_LOST: launcher lost `<2, ...>` dispatch for rows == 2")
    if not m_r1_first:
        errs.append("R04_R1_PATH_LOST: launcher lost single-row `imma_gr_finish_up_gate_mean_32x256_kernel` path")

    return errs


# ============================================================================
# 4. Golden Reference C++ Styles (Meta-QA 0% False-Positive Verification)
# ============================================================================

GOLDEN_STYLE_A = r"""
template <int R, bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_gate_mean_32x256_rN_kernel(const float* __restrict__ partials,
                                             const float* __restrict__ wd_scales,
                                             float down_out_scale, int down_n_pad,
                                             float* __restrict__ gr_lo,
                                             float* __restrict__ out_inj,
                                             bool fused_inj,
                                             const uint4* __restrict__ w_up,
                                             const float* __restrict__ wu_scales,
                                             const uint32_t* __restrict__ wu_sums,
                                             const float* __restrict__ gr_xn,
                                             float* __restrict__ out_mixed,
                                             float* __restrict__ r_io,
                                             const float* __restrict__ prev_ao,
                                             const float* __restrict__ prev_inj,
                                             float up_out_scale, int hc_lr, int rows) {
    static_assert(R == 2 || R == 4 || R == 8);
    const int b32 = int(blockIdx.x);
    const int b64 = b32 >> 1;
    const int sub32 = b32 & 1;
    const int row_base = int(blockIdx.y) * R;
    const int m_rows = min(R, rows - row_base);
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t s_lo[R * 64];
        float s_mix[R * 32];
    } buf;
    __shared__ struct {
        union {
            float s_wmax[8];
            uint32_t s_wsum[8];
        } red;
        float s_gw[4];
        float s_ao[32];
    } prep;
    __shared__ float s_lo_sc[R];
    __shared__ uint32_t s_lo_su[R];

#pragma unroll 1
    for (int r = 0; r < R; ++r) {
        if (r < m_rows) {
            const int row = row_base + r;
            if constexpr (UPDATE_R) {
                if (tid < 4) prep.s_gw[tid] = 2.0f * (1.0f / (1.0f + expf(-prev_inj[size_t(row) * 4u + size_t(tid)] * 0.25f)));
                if (tid < 32) prep.s_ao[tid] = prev_ao[size_t(row) * 2048u + size_t(b32 * 32 + tid)];
            }
            const float* pbase = partials + size_t(row) * 4u * size_t(down_n_pad);
            auto finish_dot = [&](int mr) -> float {
                const float sum4 = pbase[0 * size_t(down_n_pad) + size_t(mr)]
                                 + pbase[1 * size_t(down_n_pad) + size_t(mr)]
                                 + pbase[2 * size_t(down_n_pad) + size_t(mr)]
                                 + pbase[3 * size_t(down_n_pad) + size_t(mr)];
                return sum4 * (wd_scales[mr] * down_out_scale);
            };
            if (b32 == 0 && fused_inj && out_inj && tid < 4) {
                out_inj[size_t(row) * 4u + size_t(tid)] = finish_dot(hc_lr + tid);
            }
            float y = 0.0f;
            if (tid < hc_lr) {
                const float v = finish_dot(tid) * 0.25f;
                y = v / (1.0f + __expf(-v));
                if (b32 == 0 && gr_lo) gr_lo[size_t(row) * size_t(hc_lr) + size_t(tid)] = y;
            }
            const float row_amax = imma_block_max_256_shfl(fabsf(y), prep.red.s_wmax);
            __syncthreads();
            if constexpr (UPDATE_R) {
                if (tid < 128) {
                    const int c = tid >> 5;
                    const int col = tid & 31;
                    const size_t r_off = (size_t(row) * 4u + size_t(c)) * 2048u + size_t(b32 * 32 + col);
                    r_io[r_off] = fmaf(prep.s_ao[col], prep.s_gw[c], r_io[r_off]);
                }
            }
            const float lo_sc = ((row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f) * up_out_scale;
            const float lo_inv = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
            uint32_t u = 0u;
            if (tid < hc_lr) {
                u = (row_amax > 0.0f) ? uint32_t(max(-127, min(127, __float2int_rn(y * lo_inv))) + 128) : 128u;
            }
            const uint32_t u1 = __shfl_down_sync(0xffffffffu, u, 1);
            const uint32_t u2 = __shfl_down_sync(0xffffffffu, u, 2);
            const uint32_t u3 = __shfl_down_sync(0xffffffffu, u, 3);
            if ((tid & 3) == 0 && tid < hc_lr) {
                buf.s_lo[r * 64 + (tid >> 2)] = (u & 0xffu) | ((u1 & 0xffu) << 8) | ((u2 & 0xffu) << 16) | ((u3 & 0xffu) << 24);
            }
            const uint32_t lo_su = imma_block_sum_u_256_shfl(u, prep.red.s_wsum);
            if (tid == 0) {
                s_lo_sc[r] = lo_sc;
                s_lo_su[r] = lo_su;
            }
        } else {
            if (tid < 64) buf.s_lo[r * 64 + tid] = 0x80808080u;
            if (tid == 0) {
                s_lo_sc[r] = 0.0f;
                s_lo_su[r] = 0u;
            }
        }
        __syncthreads();
    }

    const int half = tid >> 7;
    const int l128 = tid & 127;
    const int loff = sub32 * 128 + l128;
    const int k4 = tid & 3;
    unsigned int aA0 = 0u, aB0 = 0u, aA1 = 0u, aB1 = 0u;
    unsigned int aA2 = 0u, aB2 = 0u, aA3 = 0u, aB3 = 0u;
    unsigned int aA4 = 0u, aB4 = 0u, aA5 = 0u, aB5 = 0u;
    unsigned int aA6 = 0u, aB6 = 0u, aA7 = 0u, aB7 = 0u;

    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        if (k128 > 0) {
            const size_t step_c = 32u * size_t(k128) * 256u;
            const uint4* wpA = w_up + size_t((half * 2) * 32 + b64) * size_t(k128) * 256u + size_t(loff);
            const uint4* wpB = wpA + step_c;
            auto dp_u4_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x & 0x0F0F0F0Fu, xp[0], a); a = __dp4a((wv.x >> 4) & 0x0F0F0F0Fu, xp[4], a);
                a = __dp4a(wv.y & 0x0F0F0F0Fu, xp[8], a); a = __dp4a((wv.y >> 4) & 0x0F0F0F0Fu, xp[12], a);
                a = __dp4a(wv.z & 0x0F0F0F0Fu, xp[16], a); a = __dp4a((wv.z >> 4) & 0x0F0F0F0Fu, xp[20], a);
                a = __dp4a(wv.w & 0x0F0F0F0Fu, xp[24], a); a = __dp4a((wv.w >> 4) & 0x0F0F0F0Fu, xp[28], a);
            };
            uint4 wA = wpA[0];
#pragma unroll 1
            for (int kt = 0; kt < k128; ++kt) {
                const uint4 wB = wpB[size_t(kt) * 256u];
                const int off = kt * 32 + k4;
                dp_u4_row(wA, buf.s_lo + off, aA0);
                dp_u4_row(wA, buf.s_lo + 64 + off, aA1);
                if constexpr (R >= 3) dp_u4_row(wA, buf.s_lo + 128 + off, aA2);
                if constexpr (R >= 4) dp_u4_row(wA, buf.s_lo + 192 + off, aA3);
                if constexpr (R >= 5) dp_u4_row(wA, buf.s_lo + 256 + off, aA4);
                if constexpr (R >= 6) dp_u4_row(wA, buf.s_lo + 320 + off, aA5);
                if constexpr (R >= 7) dp_u4_row(wA, buf.s_lo + 384 + off, aA6);
                if constexpr (R >= 8) dp_u4_row(wA, buf.s_lo + 448 + off, aA7);
                if (kt + 1 < k128) wA = wpA[size_t(kt + 1) * 256u];
                dp_u4_row(wB, buf.s_lo + off, aB0);
                dp_u4_row(wB, buf.s_lo + 64 + off, aB1);
                if constexpr (R >= 3) dp_u4_row(wB, buf.s_lo + 128 + off, aB2);
                if constexpr (R >= 4) dp_u4_row(wB, buf.s_lo + 192 + off, aB3);
                if constexpr (R >= 5) dp_u4_row(wB, buf.s_lo + 256 + off, aB4);
                if constexpr (R >= 6) dp_u4_row(wB, buf.s_lo + 320 + off, aB5);
                if constexpr (R >= 7) dp_u4_row(wB, buf.s_lo + 384 + off, aB6);
                if constexpr (R >= 8) dp_u4_row(wB, buf.s_lo + 448 + off, aB7);
            }
        }
    } else {
        const int k64 = hc_lr >> 6;
        if (k64 > 0) {
            const size_t step_c = 32u * size_t(k64) * 256u;
            const uint4* wpA = w_up + size_t((half * 2) * 32 + b64) * size_t(k64) * 256u + size_t(loff);
            const uint4* wpB = wpA + step_c;
            auto dp_u8_row = [](uint4 wv, const uint32_t* xp, unsigned int& a) {
                a = __dp4a(wv.x, xp[0], a); a = __dp4a(wv.y, xp[4], a);
                a = __dp4a(wv.z, xp[8], a); a = __dp4a(wv.w, xp[12], a);
            };
            uint4 wA = wpA[0];
#pragma unroll 1
            for (int kt = 0; kt < k64; ++kt) {
                const uint4 wB = wpB[size_t(kt) * 256u];
                const int off = kt * 16 + k4;
                dp_u8_row(wA, buf.s_lo + off, aA0);
                dp_u8_row(wA, buf.s_lo + 64 + off, aA1);
                if constexpr (R >= 3) dp_u8_row(wA, buf.s_lo + 128 + off, aA2);
                if constexpr (R >= 4) dp_u8_row(wA, buf.s_lo + 192 + off, aA3);
                if constexpr (R >= 5) dp_u8_row(wA, buf.s_lo + 256 + off, aA4);
                if constexpr (R >= 6) dp_u8_row(wA, buf.s_lo + 320 + off, aA5);
                if constexpr (R >= 7) dp_u8_row(wA, buf.s_lo + 384 + off, aA6);
                if constexpr (R >= 8) dp_u8_row(wA, buf.s_lo + 448 + off, aA7);
                if (kt + 1 < k64) wA = wpA[size_t(kt + 1) * 256u];
                dp_u8_row(wB, buf.s_lo + off, aB0);
                dp_u8_row(wB, buf.s_lo + 64 + off, aB1);
                if constexpr (R >= 3) dp_u8_row(wB, buf.s_lo + 128 + off, aB2);
                if constexpr (R >= 4) dp_u8_row(wB, buf.s_lo + 192 + off, aB3);
                if constexpr (R >= 5) dp_u8_row(wB, buf.s_lo + 256 + off, aB4);
                if constexpr (R >= 6) dp_u8_row(wB, buf.s_lo + 320 + off, aB5);
                if constexpr (R >= 7) dp_u8_row(wB, buf.s_lo + 384 + off, aB6);
                if constexpr (R >= 8) dp_u8_row(wB, buf.s_lo + 448 + off, aB7);
            }
        }
    }

    auto shfl4 = [](unsigned int& v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
    };
    shfl4(aA0); shfl4(aB0);
    shfl4(aA1); shfl4(aB1);
    if constexpr (R >= 3) { shfl4(aA2); shfl4(aB2); }
    if constexpr (R >= 4) { shfl4(aA3); shfl4(aB3); }
    if constexpr (R >= 5) { shfl4(aA4); shfl4(aB4); }
    if constexpr (R >= 6) { shfl4(aA5); shfl4(aB5); }
    if constexpr (R >= 7) { shfl4(aA6); shfl4(aB6); }
    if constexpr (R >= 8) { shfl4(aA7); shfl4(aB7); }

    __syncthreads();

    const int row32 = l128 >> 2;
    const int d = b32 * 32 + row32;
    float mh0 = 0.0f, mh1 = 0.0f, mh2 = 0.0f, mh3 = 0.0f;
    float mh4 = 0.0f, mh5 = 0.0f, mh6 = 0.0f, mh7 = 0.0f;
    if (k4 == 0) {
        const int cA = half * 2;
        const int cB = half * 2 + 1;
        const int mrA = cA * 2048 + d;
        const int mrB = cB * 2048 + d;
        const uint32_t wu_suA = wu_sums[mrA];
        const uint32_t wu_suB = wu_sums[mrB];
        const float wu_scA = wu_scales[mrA];
        const float wu_scB = wu_scales[mrB];
        auto finish_row = [&](int r, uint32_t dotA, uint32_t dotB) -> float {
            if (r >= m_rows) return 0.0f;
            const int row = row_base + r;
            const float lo_sc = s_lo_sc[r];
            const uint32_t lo_su = s_lo_su[r];
            float mix_half = 0.0f;
            int32_t sdA, sdB;
            if constexpr (IS_U4_UP) {
                sdA = int32_t(dotA - (wu_suA << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
                sdB = int32_t(dotB - (wu_suB << 7) - (lo_su << 3) + (uint32_t(hc_lr) << 10));
            } else {
                sdA = int32_t(dotA - ((wu_suA + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
                sdB = int32_t(dotB - ((wu_suB + lo_su) << 7) + uint32_t(hc_lr) * 16384u);
            }
            const float gateA = float(sdA) * (wu_scA * lo_sc);
            mix_half = fmaf(gr_xn[(size_t(row) * 4u + size_t(cA)) * 2048u + size_t(d)], 1.0f / (1.0f + __expf(-gateA)), mix_half);
            const float gateB = float(sdB) * (wu_scB * lo_sc);
            mix_half = fmaf(gr_xn[(size_t(row) * 4u + size_t(cB)) * 2048u + size_t(d)], 1.0f / (1.0f + __expf(-gateB)), mix_half);
            if (half == 1) buf.s_mix[r * 32 + row32] = mix_half;
            return mix_half;
        };
        mh0 = finish_row(0, aA0, aB0);
        mh1 = finish_row(1, aA1, aB1);
        if constexpr (R >= 3) mh2 = finish_row(2, aA2, aB2);
        if constexpr (R >= 4) mh3 = finish_row(3, aA3, aB3);
        if constexpr (R >= 5) mh4 = finish_row(4, aA4, aB4);
        if constexpr (R >= 6) mh5 = finish_row(5, aA5, aB5);
        if constexpr (R >= 7) mh6 = finish_row(6, aA6, aB6);
        if constexpr (R >= 8) mh7 = finish_row(7, aA7, aB7);
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        out_mixed[size_t(row_base + 0) * 2048u + size_t(d)] = (mh0 + buf.s_mix[0 * 32 + row32]) * 0.25f;
        if (1 < m_rows) out_mixed[size_t(row_base + 1) * 2048u + size_t(d)] = (mh1 + buf.s_mix[1 * 32 + row32]) * 0.25f;
        if constexpr (R >= 3) if (2 < m_rows) out_mixed[size_t(row_base + 2) * 2048u + size_t(d)] = (mh2 + buf.s_mix[2 * 32 + row32]) * 0.25f;
        if constexpr (R >= 4) if (3 < m_rows) out_mixed[size_t(row_base + 3) * 2048u + size_t(d)] = (mh3 + buf.s_mix[3 * 32 + row32]) * 0.25f;
        if constexpr (R >= 5) if (4 < m_rows) out_mixed[size_t(row_base + 4) * 2048u + size_t(d)] = (mh4 + buf.s_mix[4 * 32 + row32]) * 0.25f;
        if constexpr (R >= 6) if (5 < m_rows) out_mixed[size_t(row_base + 5) * 2048u + size_t(d)] = (mh5 + buf.s_mix[5 * 32 + row32]) * 0.25f;
        if constexpr (R >= 7) if (6 < m_rows) out_mixed[size_t(row_base + 6) * 2048u + size_t(d)] = (mh6 + buf.s_mix[6 * 32 + row32]) * 0.25f;
        if constexpr (R >= 8) if (7 < m_rows) out_mixed[size_t(row_base + 7) * 2048u + size_t(d)] = (mh7 + buf.s_mix[7 * 32 + row32]) * 0.25f;
    }
}

bool imma_gr_fused_norm_down_and_up_gate_mean(int rows, bool share_weights, bool is_u4, bool update_r) {
    if (share_weights && rows >= 5) {
        const dim3 ugrid(64u, unsigned((rows + 7) / 8));
        if (is_u4) {
            if (update_r) imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, true, true><<<ugrid, 256>>>();
            else          imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, true, false><<<ugrid, 256>>>();
        } else {
            if (update_r) imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, false, true><<<ugrid, 256>>>();
            else          imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, false, false><<<ugrid, 256>>>();
        }
    } else if (share_weights && rows >= 3) {
        const dim3 ugrid(64u, unsigned((rows + 3) / 4));
        imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, true, true><<<ugrid, 256>>>();
        imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, false, false><<<ugrid, 256>>>();
    } else if (share_weights && rows == 2) {
        const dim3 ugrid(64u, 1u);
        imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, true, true><<<ugrid, 256>>>();
        imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, false, false><<<ugrid, 256>>>();
    } else {
        const dim3 ugrid(64u, unsigned(rows));
        imma_gr_finish_up_gate_mean_32x256_kernel<true, true><<<ugrid, 256>>>();
        imma_gr_finish_up_gate_mean_32x256_kernel<false, false><<<ugrid, 256>>>();
    }
    return true;
}
"""

# Style B: 2-step __shfl_xor_sync butterfly + separate __shared__ prep vars + decoy comments + ugrid(64u, 1u)
GOLDEN_STYLE_B = (
    GOLDEN_STYLE_A.replace(
        """    __shared__ struct {
        union {
            float s_wmax[8];
            uint32_t s_wsum[8];
        } red;
        float s_gw[4];
        float s_ao[32];
    } prep;""",
        """    /* Decoy comment: old s_lo_q[256], atomicAdd, unsigned int aA[8]; float mh[8]; */
    __shared__ union {
        float s_wmax[8];
        uint32_t s_wsum[8];
    } red;
    __shared__ float s_gw[4];
    __shared__ float s_ao[32];""",
    )
    .replace("prep.red.", "red.")
    .replace("prep.s_gw", "s_gw")
    .replace("prep.s_ao", "s_ao")
    .replace(
        """            const uint32_t u1 = __shfl_down_sync(0xffffffffu, u, 1);
            const uint32_t u2 = __shfl_down_sync(0xffffffffu, u, 2);
            const uint32_t u3 = __shfl_down_sync(0xffffffffu, u, 3);
            if ((tid & 3) == 0 && tid < hc_lr) {
                buf.s_lo[r * 64 + (tid >> 2)] = (u & 0xffu) | ((u1 & 0xffu) << 8) | ((u2 & 0xffu) << 16) | ((u3 & 0xffu) << 24);
            }""",
        """            const uint32_t b1 = __shfl_xor_sync(0xffffffffu, u, 1);
            const uint32_t pair = (u & 0xffu) | ((b1 & 0xffu) << 8);
            const uint32_t hi16 = __shfl_xor_sync(0xffffffffu, pair, 2);
            if ((tid & 3) == 0 && tid < hc_lr) {
                buf.s_lo[r * 64 + (tid >> 2)] = pair | (hi16 << 16);
            }""",
    )
    .replace("const dim3 ugrid(64u, unsigned((rows + 7) / 8));", "const dim3 ugrid(64u, 1u);")
    .replace("if (share_weights && rows >= 5)", "if (share_weights && rows > 4)")
)

# Style C: __shfl_sync indexed pack + `m_rows > idx` guard style + `rows + 7 >> 3`
GOLDEN_STYLE_C = (
    GOLDEN_STYLE_A.replace(
        """            const uint32_t u1 = __shfl_down_sync(0xffffffffu, u, 1);
            const uint32_t u2 = __shfl_down_sync(0xffffffffu, u, 2);
            const uint32_t u3 = __shfl_down_sync(0xffffffffu, u, 3);
            if ((tid & 3) == 0 && tid < hc_lr) {
                buf.s_lo[r * 64 + (tid >> 2)] = (u & 0xffu) | ((u1 & 0xffu) << 8) | ((u2 & 0xffu) << 16) | ((u3 & 0xffu) << 24);
            }""",
        """            const int g0 = tid & ~3;
            const uint32_t b0 = __shfl_sync(0xffffffffu, u, g0 + 0);
            const uint32_t b1 = __shfl_sync(0xffffffffu, u, g0 + 1);
            const uint32_t b2 = __shfl_sync(0xffffffffu, u, g0 + 2);
            const uint32_t b3 = __shfl_sync(0xffffffffu, u, g0 + 3);
            if ((tid & 3) == 0 && tid < hc_lr) {
                buf.s_lo[r * 64 + (tid >> 2)] = (b0 & 0xffu) | ((b1 & 0xffu) << 8) | ((b2 & 0xffu) << 16) | ((b3 & 0xffu) << 24);
            }""",
    )
    .replace("if (4 < m_rows)", "if (m_rows > 4)")
    .replace("if (5 < m_rows)", "if (m_rows > 5)")
    .replace("if (6 < m_rows)", "if (m_rows > 6)")
    .replace("if (7 < m_rows)", "if (m_rows > 7)")
    .replace("unsigned((rows + 7) / 8)", "unsigned((rows + 7) >> 3)")
)


def _apply_replace_once(src: str, old: str, new: str) -> str:
    assert old in src, f"Mutant anchor not found: {old!r}"
    return src.replace(old, new, 1)


# 22 Single-Fault Adversarial Mutants: (name, transform, expected_rule_prefix)
SINGLE_FAULT_MUTANTS: List[Tuple[str, object, str]] = [
    (
        "M01_static_assert_missing_r8",
        lambda s: _apply_replace_once(s, "static_assert(R == 2 || R == 4 || R == 8);", "static_assert(R == 2 || R == 4);"),
        "R01_",
    ),
    (
        "M02_launch_bounds_dropped",
        lambda s: _apply_replace_once(s, "__launch_bounds__(256, 4)", ""),
        "R01_",
    ),
    (
        "M03_s_lo_q_retained",
        lambda s: _apply_replace_once(s, "float s_ao[32];", "float s_ao[32];\n        uint8_t s_lo_q[256];"),
        "R01_",
    ),
    (
        "M04_s_lo_and_s_mix_split_over_3kb",
        lambda s: _apply_replace_once(
            s,
            "    __shared__ union {\n        uint32_t s_lo[R * 64];\n        float s_mix[R * 32];\n    } buf;",
            "    __shared__ struct {\n        uint32_t s_lo[R * 64];\n        float s_mix[R * 32];\n    } buf;",
        ),
        "R01_",
    ),
    (
        "M05_swmax_swsum_not_unioned",
        lambda s: _apply_replace_once(
            s,
            "        union {\n            float s_wmax[8];\n            uint32_t s_wsum[8];\n        } red;",
            "        struct {\n            float s_wmax[8];\n            uint32_t s_wsum[8];\n        } red;",
        ),
        "R01_",
    ),
    (
        "M06_local_array_aA_lmem",
        lambda s: _apply_replace_once(
            s,
            "unsigned int aA0 = 0u, aB0 = 0u, aA1 = 0u, aB1 = 0u;",
            "unsigned int aA[8]; unsigned int aA0 = 0u, aB0 = 0u, aA1 = 0u, aB1 = 0u;",
        ),
        "R01_",
    ),
    (
        "M07_local_array_mh_lmem",
        lambda s: _apply_replace_once(
            s,
            "float mh0 = 0.0f, mh1 = 0.0f, mh2 = 0.0f, mh3 = 0.0f;",
            "float mh[8]; float mh0 = 0.0f, mh1 = 0.0f, mh2 = 0.0f, mh3 = 0.0f;",
        ),
        "R01_",
    ),
    (
        "M08_dead_branch_atomicAdd",
        lambda s: _apply_replace_once(
            s,
            "if (b32 == 0 && fused_inj",
            "if (false) atomicAdd(out_mixed, 0.0f);\n            if (b32 == 0 && fused_inj",
        ),
        "R01_",
    ),
    (
        "M09_divergent_shfl_inside_tid_mod4",
        lambda s: _apply_replace_once(
            s,
            """            const uint32_t u1 = __shfl_down_sync(0xffffffffu, u, 1);
            const uint32_t u2 = __shfl_down_sync(0xffffffffu, u, 2);
            const uint32_t u3 = __shfl_down_sync(0xffffffffu, u, 3);
            if ((tid & 3) == 0 && tid < hc_lr) {
                buf.s_lo[r * 64 + (tid >> 2)] = (u & 0xffu) | ((u1 & 0xffu) << 8) | ((u2 & 0xffu) << 16) | ((u3 & 0xffu) << 24);
            }""",
            """            if ((tid & 3) == 0 && tid < hc_lr) {
                const uint32_t u1 = __shfl_down_sync(0xffffffffu, u, 1);
                const uint32_t u2 = __shfl_down_sync(0xffffffffu, u, 2);
                const uint32_t u3 = __shfl_down_sync(0xffffffffu, u, 3);
                buf.s_lo[r * 64 + (tid >> 2)] = (u & 0xffu) | ((u1 & 0xffu) << 8) | ((u2 & 0xffu) << 16) | ((u3 & 0xffu) << 24);
            }""",
        ),
        "R02_",
    ),
    (
        "M10_big_endian_pack_bug",
        lambda s: _apply_replace_once(
            s,
            "(u & 0xffu) | ((u1 & 0xffu) << 8) | ((u2 & 0xffu) << 16) | ((u3 & 0xffu) << 24)",
            "(u << 24) | ((u1 & 0xffu) << 16) | ((u2 & 0xffu) << 8) | (u3 & 0xffu)",
        ),
        "R02_",
    ),
    (
        "M11_missing_swmax_swsum_war_barrier",
        lambda s: _apply_replace_once(
            s,
            "const float row_amax = imma_block_max_256_shfl(fabsf(y), prep.red.s_wmax);\n            __syncthreads();",
            "const float row_amax = imma_block_max_256_shfl(fabsf(y), prep.red.s_wmax);",
        ),
        "R02_",
    ),
    (
        "M12_missing_phase1_loop_tail_barrier",
        lambda s: _apply_replace_once(
            s,
            "        __syncthreads();\n    }\n\n    const int half = tid >> 7;",
            "    }\n\n    const int half = tid >> 7;",
        ),
        "R02_",
    ),
    (
        "M13_missing_p2_to_p3_union_war_barrier",
        lambda s: _apply_replace_once(
            s,
            "if constexpr (R >= 8) { shfl4(aA7); shfl4(aB7); }\n\n    __syncthreads();",
            "if constexpr (R >= 8) { shfl4(aA7); shfl4(aB7); }",
        ),
        "R02_",
    ),
    (
        "M14_missing_p3_smix_raw_barrier",
        lambda s: _apply_replace_once(
            s,
            "    __syncthreads();\n    if (half == 0 && k4 == 0) {",
            "    if (half == 0 && k4 == 0) {",
        ),
        "R02_",
    ),
    (
        "M15_phase2_u4_missing_row7",
        lambda s: _apply_replace_once(
            s,
            "if constexpr (R >= 8) dp_u4_row(wA, buf.s_lo + 448 + off, aA7);",
            "",
        ),
        "R03_",
    ),
    (
        "M16_phase2_u8_missing_row6",
        lambda s: _apply_replace_once(
            s,
            "if constexpr (R >= 7) dp_u8_row(wB, buf.s_lo + 384 + off, aB6);",
            "",
        ),
        "R03_",
    ),
    (
        "M17_shfl4_missing_row5",
        lambda s: _apply_replace_once(
            s,
            "if constexpr (R >= 6) { shfl4(aA5); shfl4(aB5); }",
            "",
        ),
        "R03_",
    ),
    (
        "M18_out_mixed_row7_missing_mrows_guard",
        lambda s: _apply_replace_once(
            s,
            "if constexpr (R >= 8) if (7 < m_rows) out_mixed[size_t(row_base + 7) * 2048u + size_t(d)]",
            "if constexpr (R >= 8) out_mixed[size_t(row_base + 7) * 2048u + size_t(d)]",
        ),
        "R03_",
    ),
    (
        "M19_launcher_r8_shadowed_by_r4",
        lambda s: _apply_replace_once(
            s,
            """    if (share_weights && rows >= 5) {
        const dim3 ugrid(64u, unsigned((rows + 7) / 8));
        if (is_u4) {
            if (update_r) imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, true, true><<<ugrid, 256>>>();
            else          imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, true, false><<<ugrid, 256>>>();
        } else {
            if (update_r) imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, false, true><<<ugrid, 256>>>();
            else          imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, false, false><<<ugrid, 256>>>();
        }
    } else if (share_weights && rows >= 3) {
        const dim3 ugrid(64u, unsigned((rows + 3) / 4));
        imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, true, true><<<ugrid, 256>>>();
        imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, false, false><<<ugrid, 256>>>();""",
            """    if (share_weights && rows >= 3) {
        const dim3 ugrid(64u, unsigned((rows + 3) / 4));
        imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, true, true><<<ugrid, 256>>>();
        imma_gr_finish_up_gate_mean_32x256_rN_kernel<4, false, false><<<ugrid, 256>>>();
    } else if (share_weights && rows >= 5) {
        const dim3 ugrid(64u, unsigned((rows + 7) / 8));
        if (is_u4) {
            if (update_r) imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, true, true><<<ugrid, 256>>>();
            else          imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, true, false><<<ugrid, 256>>>();
        } else {
            if (update_r) imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, false, true><<<ugrid, 256>>>();
            else          imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, false, false><<<ugrid, 256>>>();
        }""",
        ),
        "R04_",
    ),
    (
        "M20_launcher_r8_wrong_grid_y_div4",
        lambda s: _apply_replace_once(
            s,
            "const dim3 ugrid(64u, unsigned((rows + 7) / 8));",
            "const dim3 ugrid(64u, unsigned((rows + 3) / 4));",
        ),
        "R04_",
    ),
    (
        "M21_launcher_r8_missing_u8_inst",
        lambda s: _apply_replace_once(
            s,
            "else          imma_gr_finish_up_gate_mean_32x256_rN_kernel<8, false, false><<<ugrid, 256>>>();",
            "",
        ),
        "R04_",
    ),
    (
        "M22_launcher_r2_path_lost",
        lambda s: _apply_replace_once(
            s,
            """    } else if (share_weights && rows == 2) {
        const dim3 ugrid(64u, 1u);
        imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, true, true><<<ugrid, 256>>>();
        imma_gr_finish_up_gate_mean_32x256_rN_kernel<2, false, false><<<ugrid, 256>>>();""",
            "",
        ),
        "R04_",
    ),
    (
        "M23_missing_inactive_row_bias_pad",
        lambda s: _apply_replace_once(
            s,
            "if (tid < 64) buf.s_lo[r * 64 + tid] = 0x80808080u;",
            "if (tid < 64) buf.s_lo[r * 64 + tid] = 0u;",
        ),
        "R02_",
    ),
    (
        "M24_s_lo_store_missing_hclr_guard",
        lambda s: _apply_replace_once(
            s,
            "if ((tid & 3) == 0 && tid < hc_lr)",
            "if ((tid & 3) == 0)",
        ),
        "R02_",
    ),
    (
        "M25_smix_stride_oob_64",
        lambda s: _apply_replace_once(
            s,
            "if (half == 1) buf.s_mix[r * 32 + row32] = mix_half;",
            "if (half == 1) buf.s_mix[r * 64 + row32] = mix_half;",
        ),
        "R03_",
    ),
]


# ============================================================================
# 5. Unit Test Suite (Algorithm-G Table-Driven CCT + Meta-QA + Live Repo Audit)
# ============================================================================

class TestWaveM10HGrUpR8(unittest.TestCase):
    def test_01_cct_4lane_shfl_pack_and_barrier_contract(self) -> None:
        """R02: Table-driven CCT for 4-lane warp-shuffle pack vs s_lo_q[256] + 4 adversarial witnesses."""
        # Rows: (case_id, hc_lr, mode, up_out_scale, style)
        cct_rows = [
            ("P01_hc256_norm_down",  256, "normal",    1.0,    "shfl_down"),
            ("P02_hc256_norm_xor",   256, "normal",    0.75,   "shfl_xor"),
            ("P03_hc256_norm_idx",   256, "normal",    1.25,   "shfl_idx"),
            ("P04_hc128_norm_down",  128, "normal",    1.0,    "shfl_down"),
            ("P05_hc128_norm_xor",   128, "normal",    0.5,    "shfl_xor"),
            ("P06_hc128_norm_idx",   128, "normal",    2.0,    "shfl_idx"),
            ("P07_hc256_zero_down",  256, "zero",      1.0,    "shfl_down"),
            ("P08_hc256_zero_xor",   256, "zero",      1.0,    "shfl_xor"),
            ("P09_hc128_zero_down",  128, "zero",      1.0,    "shfl_down"),
            ("P10_hc256_sat_down",   256, "saturated", 0.125,  "shfl_down"),
            ("P11_hc256_tiny_xor",   256, "subnormal", 1.0,    "shfl_xor"),
            ("P12_hc128_edge_down",  128, "alternating", 1.0,  "shfl_down"),
        ]
        for idx, (cid, hc_lr, mode, up_sc, style) in enumerate(cct_rows):
            if mode == "zero":
                y = [0.0] * 256
            elif mode == "saturated":
                y = [f32(1e4 if (t % 2 == 0) else -1e4) if t < hc_lr else 0.0 for t in range(256)]
            elif mode == "subnormal":
                y = [f32(1e-20 * (1 if t % 3 else -1)) if t < hc_lr else 0.0 for t in range(256)]
            elif mode == "alternating":
                y = [f32((-1.0 if t & 1 else 1.0) * (1.0 + (t & 7) * 0.25)) if t < hc_lr else 0.0 for t in range(256)]
            else:
                y = [det_val(idx * 577 + t * 13, 3.5) if t < hc_lr else 0.0 for t in range(256)]

            ref_lo, ref_sc, ref_su = phase1_pack_reference_s_lo_q(y, hc_lr, f32(up_sc))
            got_lo, got_sc, got_su = phase1_pack_4lane_shfl(y, hc_lr, f32(up_sc), style=style)
            with self.subTest(case=cid):
                self.assertEqual(got_lo, ref_lo, f"{cid}: packed uint32 words diverge from s_lo_q reference")
                self.assertEqual(f32_bits(got_sc), f32_bits(ref_sc), f"{cid}: lo_sc bit mismatch")
                self.assertEqual(got_su, ref_su, f"{cid}: lo_su mismatch")
                if mode == "zero":
                    self.assertEqual(got_lo[: hc_lr >> 2], [0x80808080] * (hc_lr >> 2))
                    self.assertEqual(got_su, hc_lr * 128)
                if hc_lr == 128:
                    # Upper 32 words must remain untouched 0x80808080 bias fill
                    self.assertEqual(got_lo[32:], [0x80808080] * 32)

        # Constructive adversarial witnesses proving each R02 defect breaks bit-exactness
        y_probe = [det_val(9001 + t * 17, 2.5) for t in range(256)]
        ref_lo, _, _ = phase1_pack_reference_s_lo_q(y_probe, 256, f32(1.0))
        bad_be, _, _ = phase1_pack_4lane_shfl(y_probe, 256, f32(1.0), bug_big_endian=True)
        self.assertNotEqual(bad_be, ref_lo, "Witness W1 (big-endian pack) must diverge from little-endian oracle")

        y_zero = [0.0] * 256
        ref_z, _, ref_zsu = phase1_pack_reference_s_lo_q(y_zero, 256, f32(1.0))
        bad_z, _, bad_zsu = phase1_pack_4lane_shfl(y_zero, 256, f32(1.0), bug_zero_fill_zero=True)
        self.assertNotEqual((bad_z, bad_zsu), (ref_z, ref_zsu), "Witness W2 (zero fill 0 instead of 0x80808080)")

        y_128 = [det_val(4201 + t * 11, 2.0) if t < 128 else 0.0 for t in range(256)]
        ref_128, _, _ = phase1_pack_reference_s_lo_q(y_128, 128, f32(1.0))
        bad_128, _, _ = phase1_pack_4lane_shfl(y_128, 128, f32(1.0), bug_skip_tail_hc_lr=True)
        self.assertNotEqual(bad_128, ref_128, "Witness W3 (unbounded tail write clobbers upper 32 words at hc_lr=128)")

        # Witness W4: missing Phase 2->3 s_lo->s_mix union WAR barrier corrupts half==0 output
        st_war = build_synthetic_gr_block(8, 256, False, True, True, 0, seed=777)
        ref_war = simulate_gr_up_gate_mean(st_war, tile_r=4, use_4lane_shfl=False)
        bad_war = simulate_gr_up_gate_mean(st_war, tile_r=8, use_4lane_shfl=True, bug_missing_p23_war=True)
        self.assertNotEqual(bad_war["out_mixed"][:8], ref_war["out_mixed"][:8], "Witness W4 (missing P2->P3 WAR must corrupt output)")

    def test_02_cct_phase2_phase3_8row_0ulp_oracle(self) -> None:
        """R03: 16-row Algorithm-G CCT comparing single-pass R==8 against 2-pass R==4 0-ULP oracle + 4 witnesses."""
        # (case_id, rows, hc_lr, is_u4_up, update_r, fused_inj, b32, seed)
        cct_matrix = [
            ("C01_r8_u8_updT_hc256_b0",   8, 256, False, True,  True,  0,  101),  # Qwen4 default B=8 hot path!
            ("C02_r8_u8_updF_hc256_b1",   8, 256, False, False, False, 1,  107),
            ("C03_r8_u4_updT_hc256_b0",   8, 256, True,  True,  True,  0,  113),
            ("C04_r8_u4_updF_hc256_b63",  8, 256, True,  False, True,  63, 127),
            ("C05_r5_u8_updT_hc256_b0",   5, 256, False, True,  True,  0,  131),  # Tail row boundary 5 (3 inactive!)
            ("C06_r6_u8_updF_hc256_b0",   6, 256, False, False, True,  0,  140),  # seed%7==0 -> row 5 exact zero!
            ("C07_r7_u4_updT_hc256_b0",   7, 256, True,  True,  False, 0,  149),  # Tail row boundary 7 (1 inactive!)
            ("C08_r5_u4_updF_hc128_b0",   5, 128, True,  False, True,  0,  157),
            ("C09_r6_u8_updT_hc128_b0",   6, 128, False, True,  True,  0,  163),
            ("C10_r7_u8_updF_hc128_b17",  7, 128, False, False, False, 17, 173),
            ("C11_r8_u4_updT_hc128_b0",   8, 128, True,  True,  True,  0,  182),  # seed%7==0 -> row 7 exact zero!
            ("C12_r8_u8_updT_hc128_b63",  8, 128, False, True,  False, 63, 191),
        ]
        for cid, rows, hc_lr, is_u4, upd_r, f_inj, b32, seed in cct_matrix:
            st = build_synthetic_gr_block(rows, hc_lr, is_u4, upd_r, f_inj, b32, seed)
            ref = simulate_gr_up_gate_mean(st, tile_r=4, use_4lane_shfl=False)
            got = simulate_gr_up_gate_mean(st, tile_r=8, use_4lane_shfl=True)
            with self.subTest(case=cid):
                # 1. Single-pass weight read strictly halves R==4's 2 passes!
                self.assertEqual(ref["weight_passes"], 2)
                self.assertEqual(got["weight_passes"], 1)
                self.assertEqual(got["grid_y"], 1)
                # 2. 0-ULP bit-for-bit equality on all active rows
                for r in range(rows):
                    self.assertEqual(
                        [f32_bits(x) for x in got["out_mixed"][r]],
                        [f32_bits(x) for x in ref["out_mixed"][r]],
                        f"{cid}: out_mixed row {r} bit mismatch",
                    )
                    for c in range(4):
                        self.assertEqual(
                            [f32_bits(x) for x in got["r_io"][r][c]],
                            [f32_bits(x) for x in ref["r_io"][r][c]],
                            f"{cid}: r_io row {r} stream {c} bit mismatch",
                        )
                    self.assertEqual(
                        [f32_bits(x) for x in got["gr_lo"][r]],
                        [f32_bits(x) for x in ref["gr_lo"][r]],
                        f"{cid}: gr_lo row {r} bit mismatch",
                    )
                    self.assertEqual(
                        [f32_bits(x) for x in got["out_inj"][r]],
                        [f32_bits(x) for x in ref["out_inj"][r]],
                        f"{cid}: out_inj row {r} bit mismatch",
                    )
                # 3. Inactive tail rows (>= rows) must remain untouched canary sentinels!
                canary_bits = f32_bits(got["canary"])
                for r_oob in range(rows, len(got["out_mixed"])):
                    self.assertTrue(
                        all(f32_bits(x) == canary_bits for x in got["out_mixed"][r_oob]),
                        f"{cid}: out_mixed OOB clobber at inactive row {r_oob}",
                    )
                    self.assertTrue(
                        all(f32_bits(x) == canary_bits for c in range(4) for x in got["r_io"][r_oob][c]),
                        f"{cid}: r_io OOB clobber at inactive row {r_oob}",
                    )
                    self.assertTrue(
                        all(f32_bits(x) == canary_bits for x in got["gr_lo"][r_oob]),
                        f"{cid}: gr_lo OOB clobber at inactive row {r_oob}",
                    )
                    self.assertTrue(
                        all(f32_bits(x) == canary_bits for x in got["out_inj"][r_oob]),
                        f"{cid}: out_inj OOB clobber at inactive row {r_oob}",
                    )

        # 4 Constructive behavioral counterexamples for R03
        st8 = build_synthetic_gr_block(8, 256, False, False, False, 0, seed=555)
        ref8 = simulate_gr_up_gate_mean(st8, tile_r=4)
        self.assertNotEqual(
            simulate_gr_up_gate_mean(st8, tile_r=8, use_4lane_shfl=True, bug_miss_shfl4_row5=True)["out_mixed"][5],
            ref8["out_mixed"][5],
            "Witness W5 (missing shfl4 on row 5)",
        )
        self.assertNotEqual(
            simulate_gr_up_gate_mean(st8, tile_r=8, use_4lane_shfl=True, bug_miss_u8_hi_rows=True)["out_mixed"][4:8],
            ref8["out_mixed"][4:8],
            "Witness W6 (U8 Phase 2 omits rows 4..7)",
        )
        self.assertNotEqual(
            simulate_gr_up_gate_mean(st8, tile_r=8, use_4lane_shfl=True, bug_bad_smix_idx=True)["out_mixed"][:8],
            ref8["out_mixed"][:8],
            "Witness W7 (transposed s_mix indexing)",
        )
        st5 = build_synthetic_gr_block(5, 256, False, False, False, 0, seed=556)
        bad_oob = simulate_gr_up_gate_mean(st5, tile_r=8, use_4lane_shfl=True, bug_miss_mrows_oob=True)
        self.assertNotEqual(
            f32_bits(bad_oob["out_mixed"][5][0]),
            f32_bits(bad_oob["canary"]),
            "Witness W8 (missing m_rows guard clobbers canary at row 5)",
        )

    def test_03_cct_launcher_dispatch_and_smem_cliff(self) -> None:
        """R01 + R04: Verify exact SMEM budget cliff math and launcher dispatch table for rows 1..8."""
        # SMEM math proof: legacy vs unioned R in {2, 4, 8}
        def legacy_smem(r: int) -> int:
            prep_sz = 32 + 32 + 256 + 16 + 128  # 464 B
            sm_sz = max(prep_sz, r * 32 * 4)
            return sm_sz + r * 64 * 4 + r * 4 + r * 4

        def wave_m10h_smem(r: int) -> int:
            buf_sz = max(r * 64 * 4, r * 32 * 4)  # union(s_lo, s_mix)
            prep_sz = 32 + 16 + 128               # union(s_wmax, s_wsum)=32 + s_gw=16 + s_ao=128 = 176 B
            return buf_sz + prep_sz + r * 4 + r * 4

        self.assertEqual(legacy_smem(8), 3136)
        self.assertGreater(legacy_smem(8) + MP21_ELF_SMEM_META, MP21_SMEM_CLIFF)  # 3,668 B > 3,072 B!
        self.assertEqual(wave_m10h_smem(2), 704)
        self.assertEqual(wave_m10h_smem(4), 1232)
        self.assertEqual(wave_m10h_smem(8), 2288)
        self.assertLessEqual(wave_m10h_smem(8), RAW_SMEM_R8_LIMIT)
        self.assertEqual(wave_m10h_smem(8) + MP21_ELF_SMEM_META, 2820)
        self.assertLessEqual(wave_m10h_smem(8) + MP21_ELF_SMEM_META, MP21_SMEM_CLIFF)

        # Launcher dispatch table across share_weights x rows(1..8)
        def model_dispatch(share: bool, rows: int) -> Tuple[str, int]:
            if share and rows >= 5:
                return ("rN<8>", (rows + 7) // 8)
            if share and rows >= 3:
                return ("rN<4>", (rows + 3) // 4)
            if share and rows == 2:
                return ("rN<2>", 1)
            return ("r1", rows)

        expected = [
            (False, 1, ("r1", 1)),
            (False, 4, ("r1", 4)),
            (False, 8, ("r1", 8)),
            (True,  1, ("r1", 1)),
            (True,  2, ("rN<2>", 1)),
            (True,  3, ("rN<4>", 1)),
            (True,  4, ("rN<4>", 1)),
            (True,  5, ("rN<8>", 1)),
            (True,  6, ("rN<8>", 1)),
            (True,  7, ("rN<8>", 1)),
            (True,  8, ("rN<8>", 1)),
        ]
        for share, rows, want in expected:
            with self.subTest(share=share, rows=rows):
                self.assertEqual(model_dispatch(share, rows), want)

    def test_04_meta_qa_three_golden_styles_zero_fp(self) -> None:
        """R05: 3 heterogeneous faithful C++ implementations must achieve 0% false positives."""
        for name, src in (
            ("GOLDEN_STYLE_A_shfl_down", GOLDEN_STYLE_A),
            ("GOLDEN_STYLE_B_shfl_xor_decoy", GOLDEN_STYLE_B),
            ("GOLDEN_STYLE_C_shfl_idx_mrows_gt", GOLDEN_STYLE_C),
        ):
            with self.subTest(style=name):
                errs = audit_wave_m10h_source(src)
                self.assertEqual(errs, [], f"{name} produced false positive(s): {errs}")
                # Double-check exact parsed SMEM on Golden Style A & B
                clean = strip_cpp_comments_and_strings(src)
                _, kb = extract_function_block(clean, "imma_gr_finish_up_gate_mean_32x256_rN_kernel")
                sm8, _, _ = analyze_shared_memory(kb, 8)
                self.assertEqual(sm8, 2288, f"{name} SMEM parser returned {sm8} != 2288")

    def test_05_meta_qa_25_single_fault_mutants_killed(self) -> None:
        """R05: All 25 single-fault adversarial mutants must be killed on their exact rule prefix."""
        self.assertEqual(len(SINGLE_FAULT_MUTANTS), 25)
        for mname, fn, expected_prefix in SINGLE_FAULT_MUTANTS:
            with self.subTest(mutant=mname):
                mut_src = fn(GOLDEN_STYLE_A)
                errs = audit_wave_m10h_source(mut_src)
                self.assertTrue(errs, f"Mutant {mname} SURVIVED audit (expected {expected_prefix}*)!")
                self.assertTrue(
                    any(e.startswith(expected_prefix) for e in errs),
                    f"Mutant {mname} failed on wrong rule(s): {errs} (expected prefix {expected_prefix})",
                )

    def test_06_live_repo_contract_audit(self) -> None:
        """R05: Live static contract audit on features/grouped-moe/src/imma_repack.hip."""
        self.assertTrue(REPACK_HIP.is_file(), f"Missing target file: {REPACK_HIP}")
        src = REPACK_HIP.read_text(encoding="utf-8")
        errs = audit_wave_m10h_source(src)
        self.assertEqual(
            errs,
            [],
            f"Wave M10-H live repo audit RED ({len(errs)} violation(s)):\n  - " + "\n  - ".join(errs),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
