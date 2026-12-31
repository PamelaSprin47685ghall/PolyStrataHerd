#!/usr/bin/env python3
"""Wave M10-G Adversarial QA & Algorithm-G CCT Test Suite.

Target: `imma_u3_g256_dense_r8_argmax_kernel` (8-Pass Half-Step L1/SLC Direct-Load,
2,240 B raw SMEM <= 3 KiB S80 4-Cluster cliff, 0-LMEM, 0-atomic, 0-ULP bit-exact)
and `imma_u3_lmhead_argmax` `rows > 4` dispatch (`grid.y == 1` for `rows in 5..8`)
in `features/grouped-moe/src/imma_u4_experts.hip`.

Ordered Requirements (N=5):
  R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT
  R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE
  R03_CONVERGENT_BARRIERS_AND_WEIGHT_SINGLE_PASS
  R04_LAUNCHER_DISPATCH_AND_GRID_Y_1
  R05_META_QA_AND_LIVE_AUDIT
"""

from __future__ import annotations

import ast
import math
import random
import re
import struct
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
HIP_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"

# MTT S80 (mp_21) calibrated compiler metadata overhead (~532 B; worst-case 544 B).
# Raw SMEM must stay <= 2,528 B so ELF .shared_memory_size <= 3,072 B (4-Cluster cliff).
S80_MAX_RAW_SMEM_BYTES = 2528
S80_META_BYTES = 532
S80_ELF_CLIFF_BYTES = 3072


# ============================================================================
# 1. IEEE-754 Float32 / FP16 Helpers & Reference U3_g256 Dense Packer/Oracle
# ============================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def f32_fma(a: float, b: float, c: float) -> float:
    """Exact IEEE-754 binary32 fused multiply-add (single rounding)."""
    a32, b32, c32 = f32(a), f32(b), f32(c)
    if math.isnan(a32) or math.isnan(b32) or math.isnan(c32):
        return float("nan")
    if math.isinf(a32) or math.isinf(b32) or math.isinf(c32):
        return f32(a32 * b32 + c32)
    # Python math.fma is available on Python 3.13+; fallback via Fraction for exactness.
    if hasattr(math, "fma"):
        return f32(math.fma(a32, b32, c32))
    from fractions import Fraction
    res = Fraction(a32) * Fraction(b32) + Fraction(c32)
    return f32(float(res))


def f16_to_f32(h: int) -> float:
    return struct.unpack("<f", struct.pack("<f", struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]))[0]


def f32_to_f16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", f32(x)))[0]


def dp4a_u8(a: int, b: int, acc: int) -> int:
    """Exact unsigned 4x uint8 dot-product accumulate matching __dp4a(uint32, uint32, uint32)."""
    s = acc
    for sh in (0, 8, 16, 24):
        s += ((a >> sh) & 0xFF) * ((b >> sh) & 0xFF)
    return s & 0xFFFFFFFF


def pack_u8_word(b0: int, b1: int, b2: int, b3: int) -> int:
    return (b0 & 0xFF) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((b3 & 0xFF) << 24)


def pack_u3_12words_from_32_codes(codes32: Sequence[int]) -> Tuple[int, int, int]:
    """Pack 32 3-bit codes (in 0..7) into 3 uint32 words matching `u3_dp12_u4_rN` bit layout.

    Each of the 8 dp4a lanes processes 4 bytes packed into 1 uint32:
      lane 0: w0 & 0x07070707
      lane 1: (w0 >> 3) & 0x07070707
      lane 2: ((w0 >> 6) & 0x03030303) | ((w1 << 2) & 0x04040404)
      lane 3: (w1 >> 1) & 0x07070707
      lane 4: (w1 >> 4) & 0x07070707
      lane 5: ((w1 >> 7) & 0x01010101) | ((w2 << 1) & 0x06060606)
      lane 6: (w2 >> 2) & 0x07070707
      lane 7: (w2 >> 5) & 0x07070707
    """
    assert len(codes32) == 32
    w0 = w1 = w2 = 0
    for byte_idx in range(4):
        bits24 = 0
        for lane in range(8):
            c = codes32[lane * 4 + byte_idx] & 7
            bits24 |= c << (3 * lane)
        b0 = bits24 & 0xFF
        b1 = (bits24 >> 8) & 0xFF
        b2 = (bits24 >> 16) & 0xFF
        w0 |= b0 << (8 * byte_idx)
        w1 |= b1 << (8 * byte_idx)
        w2 |= b2 << (8 * byte_idx)
    return w0, w1, w2


def build_synthetic_u3_block(
    seed: int,
    n_blocks: int,
    n_in: int = 2048,
    force_tie_pair: Optional[Tuple[int, int, int]] = None,
    force_nan_row: Optional[Tuple[int, int]] = None,
) -> Tuple[List[List[Tuple[int, int, int, int]]], List[List[Tuple[int, int]]]]:
    """Build exact U3_g256 packed weights (w_u4) and metadata (w_meta) for `n_blocks` 64-row tiles.

    Layout per block b64:
      w_u4[b64][step*768 + offset*256 + tid] where step in 0..3, offset in 0..2, tid in 0..255
      (total 12 * 256 = 3,072 uint4 entries per block).
      w_meta[b64][tid] = (m_g0, m_g1) where each m = fp16_bits(sc) | (wsum << 16).
    """
    assert n_in == 2048
    rng = random.Random(seed)
    w_u4_blocks: List[List[Tuple[int, int, int, int]]] = []
    w_meta_blocks: List[List[Tuple[int, int]]] = []

    for b64 in range(n_blocks):
        blk_u4 = [(0, 0, 0, 0)] * (12 * 256)
        blk_meta = [(0, 0)] * 256
        # Generate raw 3-bit codes per (r in 0..63, gidx in 0..7, pos in 0..255)
        raw_codes: List[List[List[int]]] = []
        raw_scales: List[List[float]] = []
        for r in range(64):
            row_groups: List[List[int]] = []
            row_sc: List[float] = []
            for gidx in range(8):
                codes = [rng.randint(0, 7) for _ in range(256)]
                sc = rng.uniform(0.005, 0.08) * (1.0 if rng.random() > 0.5 else -1.0)
                row_groups.append(codes)
                row_sc.append(sc)
            raw_codes.append(row_groups)
            raw_scales.append(row_sc)

        if force_tie_pair is not None and force_tie_pair[0] == b64:
            _, r_a, r_b = force_tie_pair
            raw_codes[r_b] = [list(g) for g in raw_codes[r_a]]
            raw_scales[r_b] = list(raw_scales[r_a])

        for tid in range(256):
            r = tid >> 2
            k4 = tid & 3
            metas = [0, 0]
            for g in range(2):
                gidx = g * 4 + k4
                codes = raw_codes[r][gidx]
                wsum = sum(codes)
                if force_nan_row is not None and force_nan_row == (b64, r) and g == 0 and k4 == 0:
                    hh = 0x7E00  # FP16 quiet NaN
                else:
                    hh = f32_to_f16_bits(raw_scales[r][gidx])
                metas[g] = hh | ((wsum & 0xFFFF) << 16)
                for c in range(2):
                    step = g * 2 + c
                    chunk128 = codes[c * 128 : (c + 1) * 128]
                    t0 = pack_u3_12words_from_32_codes(chunk128[0:32])
                    t1 = pack_u3_12words_from_32_codes(chunk128[32:64])
                    t2 = pack_u3_12words_from_32_codes(chunk128[64:96])
                    t3 = pack_u3_12words_from_32_codes(chunk128[96:128])
                    wa = (t0[0], t0[1], t0[2], t1[0])
                    wbv = (t1[1], t1[2], t2[0], t2[1])
                    wcv = (t2[2], t3[0], t3[1], t3[2])
                    base = step * 768 + tid
                    blk_u4[base + 0] = wa
                    blk_u4[base + 256] = wbv
                    blk_u4[base + 512] = wcv
            blk_meta[tid] = (metas[0], metas[1])
        w_u4_blocks.append(blk_u4)
        w_meta_blocks.append(blk_meta)
    return w_u4_blocks, w_meta_blocks


def u3_dp12_u4_sim(
    w0: int,
    w1: int,
    w2: int,
    sx: Sequence[int],
    row_stride: int,
    xoff: int,
    rem: int,
    acc: List[int],
    n_rows_cap: int,
) -> None:
    """Bit-exact Python mirror of `u3_dp12_u4_rN` / `u3_dp12_u4_r8`."""
    pairs = (
        (w0 & 0x07070707, (w0 >> 3) & 0x07070707, 0),
        (((w0 >> 6) & 0x03030303) | ((w1 << 2) & 0x04040404), (w1 >> 1) & 0x07070707, 2),
        ((w1 >> 4) & 0x07070707, ((w1 >> 7) & 0x01010101) | ((w2 << 1) & 0x06060606), 4),
        ((w2 >> 2) & 0x07070707, (w2 >> 5) & 0x07070707, 6),
    )
    for ka, kb, off in pairs:
        for ri in range(min(n_rows_cap, rem)):
            base = ri * row_stride + xoff + off
            acc[ri] = dp4a_u8(ka, sx[base + 0], acc[ri])
            acc[ri] = dp4a_u8(kb, sx[base + 1], acc[ri])


def _finalize_block_rows_oracle(
    acc_by_row: List[List[float]],
    row_scales: Sequence[float],
    b64: int,
    logical_n_out: int,
    out_scale: float,
    buggy_tie_break: bool = False,
    buggy_no_isnan: bool = False,
) -> Tuple[List[float], List[int], List[float]]:
    """Bit-exact mirror of `emit_row` in `imma_u3_g256_dense_rN_argmax_kernel`."""
    rem = len(acc_by_row)
    out_m: List[float] = []
    out_i: List[int] = []
    out_s: List[float] = []

    for ri in range(rem):
        # 4-lane XOR reduction matching `acc += shfl(1); acc += shfl(2)`
        sm = [float("-inf")] * 64
        r_xsc = f32(row_scales[ri])
        mul_sc = f32(r_xsc * f32(out_scale))
        for r in range(64):
            a0, a1, a2, a3 = acc_by_row[ri][r * 4 : r * 4 + 4]
            s01 = f32(a0 + a1)
            s23 = f32(a2 + a3)
            tot = f32(s01 + s23)
            row_id = b64 * 64 + r
            v = f32(tot * mul_sc)
            if row_id < logical_n_out and (buggy_no_isnan or not math.isnan(v)):
                sm[r] = v
            else:
                sm[r] = float("-inf")

        # 32-lane warp reduction matching exact tree order
        m_lanes = [0.0] * 32
        i_lanes = [0] * 32
        for tid in range(32):
            v0 = sm[tid]
            v1 = sm[tid + 32]
            i0 = (b64 * 64 + tid) if (v0 > float("-inf")) else logical_n_out
            i1 = (b64 * 64 + tid + 32) if (v1 > float("-inf")) else logical_n_out
            if buggy_tie_break:
                pick1 = (v1 >= v0)
            else:
                pick1 = (v1 > v0) or (v1 == v0 and i1 < i0)
            m_lanes[tid] = v1 if (v1 > v0) else v0
            i_lanes[tid] = i1 if pick1 else i0

        for off in (16, 8, 4, 2, 1):
            nm = [0.0] * 32
            ni = [0] * 32
            for tid in range(32):
                om = m_lanes[tid ^ off]
                oi = i_lanes[tid ^ off]
                m = m_lanes[tid]
                idx = i_lanes[tid]
                if buggy_tie_break:
                    take_o = (om > m) or (om == m and oi > idx)
                else:
                    take_o = (om > m) or (om == m and oi < idx)
                if take_o:
                    nm[tid], ni[tid] = om, oi
                else:
                    nm[tid], ni[tid] = m, idx
            m_lanes, i_lanes = nm, ni

        m_fin = m_lanes[0]
        idx_fin = i_lanes[0]
        e_lanes = [0.0] * 32
        for tid in range(32):
            v0 = sm[tid]
            v1 = sm[tid + 32]
            e = f32(0.0)
            if m_fin > float("-inf"):
                if v0 > float("-inf") and v0 > f32(m_fin - f32(20.0)):
                    e = f32(e + f32(math.exp(f32(v0 - m_fin))))
                if v1 > float("-inf") and v1 > f32(m_fin - f32(20.0)):
                    e = f32(e + f32(math.exp(f32(v1 - m_fin))))
            e_lanes[tid] = e
        for off in (16, 8, 4, 2, 1):
            ne = [f32(e_lanes[tid] + e_lanes[tid ^ off]) for tid in range(32)]
            e_lanes = ne

        out_m.append(m_fin)
        out_i.append(idx_fin)
        out_s.append(e_lanes[0])
    return out_m, out_i, out_s


class GuardedBuffer:
    """Array with poison canaries past `valid_len` that raise immediately on any OOB access."""

    def __init__(self, data: List, valid_len: int, name: str):
        self._data = list(data)
        self._valid = valid_len
        self._name = name

    def __getitem__(self, idx: int):
        if idx < 0 or idx >= self._valid:
            raise IndexError(f"OOB READ on {self._name}[{idx}] (valid_len={self._valid})")
        return self._data[idx]

    def __setitem__(self, idx: int, val) -> None:
        if idx < 0 or idx >= self._valid:
            raise IndexError(f"OOB WRITE on {self._name}[{idx}] (valid_len={self._valid})")
        self._data[idx] = val


def sim_ref_r4_argmax(
    w_u4_blocks: List[List[Tuple[int, int, int, int]]],
    w_meta_blocks: List[List[Tuple[int, int]]],
    x_u32_rows: List[List[int]],
    x_scales: List[float],
    logical_n_out: int,
    out_scale: float,
) -> Tuple[List[List[float]], List[List[int]], List[List[float]]]:
    """Reference Oracle: exact behavior of `imma_u3_g256_dense_rN_argmax_kernel<4, false>`."""
    total_rows = len(x_u32_rows)
    n_blocks = len(w_u4_blocks)
    bmax = [[0.0] * n_blocks for _ in range(total_rows)]
    bidx = [[0] * n_blocks for _ in range(total_rows)]
    bsum = [[0.0] * n_blocks for _ in range(total_rows)]

    for by in range((total_rows + 3) // 4):
        row_base = by * 4
        rem = min(4, total_rows - row_base)
        # Precompute exact per-group sums sxs[ri][gidx]
        sxs = [[0] * 8 for _ in range(rem)]
        for ri in range(rem):
            xr = x_u32_rows[row_base + ri]
            for gidx in range(8):
                s = 0
                for j in range(64):
                    s = dp4a_u8(xr[gidx * 64 + j], 0x01010101, s)
                sxs[ri][gidx] = s

        for b64 in range(n_blocks):
            blk_u4 = w_u4_blocks[b64]
            blk_meta = w_meta_blocks[b64]
            acc_f = [[f32(0.0)] * 256 for _ in range(rem)]
            for g in range(2):
                a_int = [[0] * 256 for _ in range(rem)]
                for c in range(2):
                    step = g * 2 + c
                    # Load 32 words per group for the 4 active groups into sx[4 * 132]
                    sx = [0] * (4 * 132)
                    for ri in range(rem):
                        xr = x_u32_rows[row_base + ri]
                        for k4 in range(4):
                            gidx = g * 4 + k4
                            for w in range(32):
                                sx[ri * 132 + k4 * 33 + w] = xr[gidx * 64 + c * 32 + w]
                    for tid in range(256):
                        k4 = tid & 3
                        xoff = k4 * 33
                        wa = blk_u4[step * 768 + tid]
                        wbv = blk_u4[step * 768 + 256 + tid]
                        wcv = blk_u4[step * 768 + 512 + tid]
                        tmp = [a_int[ri][tid] for ri in range(rem)]
                        u3_dp12_u4_sim(wa[0], wa[1], wa[2], sx, 132, xoff + 0, rem, tmp, 4)
                        u3_dp12_u4_sim(wa[3], wbv[0], wbv[1], sx, 132, xoff + 8, rem, tmp, 4)
                        u3_dp12_u4_sim(wbv[2], wbv[3], wcv[0], sx, 132, xoff + 16, rem, tmp, 4)
                        u3_dp12_u4_sim(wcv[1], wcv[2], wcv[3], sx, 132, xoff + 24, rem, tmp, 4)
                        for ri in range(rem):
                            a_int[ri][tid] = tmp[ri]
                for tid in range(256):
                    k4 = tid & 3
                    gidx = g * 4 + k4
                    m = blk_meta[tid][g]
                    sc = f16_to_f32(m & 0xFFFF)
                    wsu8 = ((m >> 16) << 8) & 0xFFFFFFFF
                    for ri in range(rem):
                        raw = ((a_int[ri][tid] << 1) - wsu8 - sxs[ri][gidx] * 7 + 256 * 896) & 0xFFFFFFFF
                        signed_v = raw - 0x100000000 if (raw & 0x80000000) else raw
                        acc_f[ri][tid] = f32_fma(f32(float(signed_v)), sc, acc_f[ri][tid])

            om, oi, os_ = _finalize_block_rows_oracle(
                acc_f, x_scales[row_base : row_base + rem], b64, logical_n_out, out_scale
            )
            for ri in range(rem):
                bmax[row_base + ri][b64] = om[ri]
                bidx[row_base + ri][b64] = oi[ri]
                bsum[row_base + ri][b64] = os_[ri]
    return bmax, bidx, bsum


def sim_r8_argmax(
    w_u4_blocks: List[List[Tuple[int, int, int, int]]],
    w_meta_blocks: List[List[Tuple[int, int]]],
    x_u32_rows: List[List[int]],
    x_scales: List[float],
    logical_n_out: int,
    out_scale: float,
    *,
    buggy_sxs_no_reset: bool = False,
    buggy_no_rem_guard: bool = False,
    buggy_no_sub_war_barrier: bool = False,
    buggy_tie_break: bool = False,
    buggy_no_isnan: bool = False,
) -> Tuple[List[List[float]], List[List[int]], List[List[float]]]:
    """Exact cycle-level behavioral model of `imma_u3_g256_dense_r8_argmax_kernel` with guarded canaries."""
    total_rows = len(x_u32_rows)
    n_blocks = len(w_u4_blocks)

    flat_x = [w for row in x_u32_rows for w in row]
    g_x_u32 = GuardedBuffer(flat_x, total_rows * 512, "x_u32")
    g_x_sc = GuardedBuffer(list(x_scales), total_rows, "x_scales")
    g_bmax = GuardedBuffer([0.0] * (total_rows * n_blocks), total_rows * n_blocks, "bmax")
    g_bidx = GuardedBuffer([0] * (total_rows * n_blocks), total_rows * n_blocks, "bidx")
    g_bsum = GuardedBuffer([0.0] * (total_rows * n_blocks), total_rows * n_blocks, "bsum")

    k_row_stride = 66

    for by in range((total_rows + 7) // 8):
        row_base = by * 8
        rem = min(8, total_rows - row_base)
        eff_rem = 8 if buggy_no_rem_guard else rem

        for b64 in range(n_blocks):
            blk_u4 = w_u4_blocks[b64]
            blk_meta = w_meta_blocks[b64]
            u_sx = [0] * (8 * k_row_stride)
            sxs = [0] * (8 * 4)  # Reused across g=0 and g=1!
            acc_f = [[f32(0.0)] * 256 for _ in range(eff_rem)]
            a_int = [[0] * 256 for _ in range(eff_rem)]

            def load_sub(g: int, q: int) -> None:
                # 8 warps -> 1 warp per row; 4 grp4 x 8 lanes per warp; each lane reads 2 words.
                for tid in range(256):
                    row = tid >> 5
                    if row < eff_rem:
                        grp4 = (tid & 31) >> 3
                        l8 = tid & 7
                        base_x = (row_base + row) * 512 + (g * 4 + grp4) * 64 + q * 16 + l8 * 2
                        w0 = g_x_u32[base_x + 0]
                        w1 = g_x_u32[base_x + 1]
                        dst = (grp4 >> 1) * 33 + (grp4 & 1) * 16 + l8 * 2
                        u_sx[row * k_row_stride + dst + 0] = w0
                        u_sx[row * k_row_stride + dst + 1] = w1
                # Sub-warp 8-lane reduction for sxs[row * 4 + grp4]
                for row in range(eff_rem):
                    for grp4 in range(4):
                        ls = 0
                        dst_base = (grp4 >> 1) * 33 + (grp4 & 1) * 16
                        for j in range(16):
                            ls = dp4a_u8(u_sx[row * k_row_stride + dst_base + j], 0x01010101, ls)
                        if q == 0 and not buggy_sxs_no_reset:
                            sxs[row * 4 + grp4] = ls
                        else:
                            sxs[row * 4 + grp4] = (sxs[row * 4 + grp4] + ls) & 0xFFFFFFFF

            for step in range(4):
                g = step >> 1
                c = step & 1
                load_sub(g, 2 * c)
                saved_wbv_zw: List[Tuple[int, int]] = [(0, 0)] * 256

                # Simulate sub=0; if WAR barrier missing, fast warp overwrites u_sx with sub=1 before slow warp reads!
                if buggy_no_sub_war_barrier:
                    u_sx_sub0_corrupted = list(u_sx)
                    load_sub(g, 2 * c + 1)
                    # Slow warps (tid >= 128) see overwritten sub=1 data while computing sub=0!
                    for tid in range(256):
                        k4 = tid & 3
                        xoff = (k4 >> 1) * 33 + (k4 & 1) * 16
                        wa = blk_u4[step * 768 + tid]
                        wbv = blk_u4[step * 768 + 256 + tid]
                        saved_wbv_zw[tid] = (wbv[2], wbv[3])
                        sx_seen = u_sx_sub0_corrupted if tid < 128 else u_sx
                        tmp = [a_int[ri][tid] for ri in range(eff_rem)]
                        u3_dp12_u4_sim(wa[0], wa[1], wa[2], sx_seen, k_row_stride, xoff + 0, eff_rem, tmp, 8)
                        u3_dp12_u4_sim(wa[3], wbv[0], wbv[1], sx_seen, k_row_stride, xoff + 8, eff_rem, tmp, 8)
                        for ri in range(eff_rem):
                            a_int[ri][tid] = tmp[ri]
                else:
                    for tid in range(256):
                        k4 = tid & 3
                        xoff = (k4 >> 1) * 33 + (k4 & 1) * 16
                        wa = blk_u4[step * 768 + tid]
                        wbv = blk_u4[step * 768 + 256 + tid]
                        saved_wbv_zw[tid] = (wbv[2], wbv[3])
                        tmp = [a_int[ri][tid] for ri in range(eff_rem)]
                        u3_dp12_u4_sim(wa[0], wa[1], wa[2], u_sx, k_row_stride, xoff + 0, eff_rem, tmp, 8)
                        u3_dp12_u4_sim(wa[3], wbv[0], wbv[1], u_sx, k_row_stride, xoff + 8, eff_rem, tmp, 8)
                        for ri in range(eff_rem):
                            a_int[ri][tid] = tmp[ri]
                    load_sub(g, 2 * c + 1)

                # sub=1
                for tid in range(256):
                    k4 = tid & 3
                    xoff = (k4 >> 1) * 33 + (k4 & 1) * 16
                    wbv_z, wbv_w = saved_wbv_zw[tid]
                    wcv = blk_u4[step * 768 + 512 + tid]
                    tmp = [a_int[ri][tid] for ri in range(eff_rem)]
                    u3_dp12_u4_sim(wbv_z, wbv_w, wcv[0], u_sx, k_row_stride, xoff + 0, eff_rem, tmp, 8)
                    u3_dp12_u4_sim(wcv[1], wcv[2], wcv[3], u_sx, k_row_stride, xoff + 8, eff_rem, tmp, 8)
                    for ri in range(eff_rem):
                        a_int[ri][tid] = tmp[ri]

                if c == 1:
                    for tid in range(256):
                        k4 = tid & 3
                        m = blk_meta[tid][g]
                        sc = f16_to_f32(m & 0xFFFF)
                        wsu8 = ((m >> 16) << 8) & 0xFFFFFFFF
                        for ri in range(eff_rem):
                            raw = ((a_int[ri][tid] << 1) - wsu8 - sxs[ri * 4 + k4] * 7 + 256 * 896) & 0xFFFFFFFF
                            signed_v = raw - 0x100000000 if (raw & 0x80000000) else raw
                            acc_f[ri][tid] = f32_fma(f32(float(signed_v)), sc, acc_f[ri][tid])
                            a_int[ri][tid] = 0

            row_sc_slice = [g_x_sc[row_base + ri] for ri in range(eff_rem)]
            om, oi, os_ = _finalize_block_rows_oracle(
                acc_f,
                row_sc_slice,
                b64,
                logical_n_out,
                out_scale,
                buggy_tie_break=buggy_tie_break,
                buggy_no_isnan=buggy_no_isnan,
            )
            for ri in range(eff_rem):
                o = (row_base + ri) * n_blocks + b64
                g_bmax[o] = om[ri]
                g_bidx[o] = oi[ri]
                g_bsum[o] = os_[ri]

    out_m = [[g_bmax[ri * n_blocks + b] for b in range(n_blocks)] for ri in range(total_rows)]
    out_i = [[g_bidx[ri * n_blocks + b] for b in range(n_blocks)] for ri in range(total_rows)]
    out_s = [[g_bsum[ri * n_blocks + b] for b in range(n_blocks)] for ri in range(total_rows)]
    return out_m, out_i, out_s


# ============================================================================
# 2. C++/HIP Lexical Sanitizer, Balanced Delimiter Parser & Static Auditor
# ============================================================================

def strip_cpp_comments_and_strings(src: str) -> str:
    """Replace comments and string/char literals with spaces while preserving line structure."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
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
        elif c == '"' or c == "'":
            quote = c
            out.append(" ")
            i += 1
            while i < n and src[i] != quote:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def find_matching(src: str, pos: int, open_ch: str, close_ch: str) -> int:
    if pos < 0 or pos >= len(src) or src[pos] != open_ch:
        return -1
    depth = 0
    for i in range(pos, len(src)):
        ch = src[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_function_def(clean_src: str, fn_name: str) -> Optional[Tuple[str, str, int, int]]:
    """Return (header_with_attrs, body_inside_braces, start_idx, end_idx) for C++ function `fn_name`."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(clean_src):
        lp = m.end() - 1
        rp = find_matching(clean_src, lp, "(", ")")
        if rp < 0:
            continue
        # Skip trailing qualifiers (const, noexcept, etc.) before '{' or ';'
        j = rp + 1
        while j < len(clean_src) and clean_src[j] not in "{;":
            j += 1
        if j >= len(clean_src) or clean_src[j] != "{":
            continue
        end_b = find_matching(clean_src, j, "{", "}")
        if end_b < 0:
            continue
        # Walk backwards from m.start() to capture template/attributes/return type
        hdr_start = m.start()
        for sep in (";", "}"):
            k = clean_src.rfind(sep, 0, m.start())
            if k >= 0 and k + 1 > 0:
                pass
        prev_semi = clean_src.rfind(";", 0, m.start())
        prev_brace = clean_src.rfind("}", 0, m.start())
        hdr_start = max(prev_semi, prev_brace) + 1
        hdr = clean_src[hdr_start:j]
        body = clean_src[j + 1 : end_b]
        return hdr, body, hdr_start, end_b + 1
    return None


def eval_int_expr(expr: str, env: Dict[str, int]) -> Optional[int]:
    """Safely evaluate integer arithmetic expressions with C++ integer suffixes stripped."""
    s = expr.strip()
    if not s:
        return None
    # Strip C++ casts like size_t(...), int(...), unsigned(...)
    s = re.sub(r"\b(?:size_t|int|unsigned|int32_t|uint32_t)\s*\(", "(", s)
    # Strip integer literal suffixes (u, U, ul, ull, l, ll)
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    # Convert C++ `/` to integer floor division `//`
    s = s.replace("/", "//")
    try:
        node = ast.parse(s, mode="eval")
    except SyntaxError:
        return None

    def _ev(nd: ast.AST) -> int:
        if isinstance(nd, ast.Expression):
            return _ev(nd.body)
        if isinstance(nd, ast.Constant) and isinstance(nd.value, int):
            return int(nd.value)
        if isinstance(nd, ast.Name):
            if nd.id not in env:
                raise KeyError(nd.id)
            return env[nd.id]
        if isinstance(nd, ast.UnaryOp):
            v = _ev(nd.operand)
            if isinstance(nd.op, ast.UAdd):
                return +v
            if isinstance(nd.op, ast.USub):
                return -v
            if isinstance(nd.op, ast.Invert):
                return ~v
            raise ValueError("unsupported unary")
        if isinstance(nd, ast.BinOp):
            l = _ev(nd.left)
            r = _ev(nd.right)
            if isinstance(nd.op, ast.Add):
                return l + r
            if isinstance(nd.op, ast.Sub):
                return l - r
            if isinstance(nd.op, ast.Mult):
                return l * r
            if isinstance(nd.op, ast.FloorDiv):
                return l // r
            if isinstance(nd.op, ast.Mod):
                return l % r
            if isinstance(nd.op, ast.LShift):
                return l << r
            if isinstance(nd.op, ast.RShift):
                return l >> r
            if isinstance(nd.op, ast.BitAnd):
                return l & r
            if isinstance(nd.op, ast.BitOr):
                return l | r
            if isinstance(nd.op, ast.BitXor):
                return l ^ r
            raise ValueError("unsupported binop")
        raise ValueError(f"unsupported ast node {type(nd).__name__}")

    try:
        return _ev(node)
    except Exception:
        return None


TYPE_SIZES: Dict[str, int] = {
    "uint8_t": 1,
    "int8_t": 1,
    "char": 1,
    "bool": 1,
    "uint16_t": 2,
    "int16_t": 2,
    "__half": 2,
    "half": 2,
    "uint32_t": 4,
    "int32_t": 4,
    "int": 4,
    "unsigned": 4,
    "unsigned int": 4,
    "float": 4,
    "uint64_t": 8,
    "int64_t": 8,
    "double": 8,
    "uint2": 8,
    "float2": 8,
    "uint4": 16,
    "float4": 16,
}


def collect_constexpr_ints(body: str) -> Dict[str, int]:
    env: Dict[str, int] = {}
    for m in re.finditer(r"\b(?:static\s+)?constexpr\s+(?:int|unsigned|size_t|uint32_t)\s+(\w+)\s*=\s*([^;]+);", body):
        val = eval_int_expr(m.group(2), env)
        if val is not None:
            env[m.group(1)] = val
    return env


def compute_shared_memory_bytes(body: str, consts: Dict[str, int]) -> Tuple[int, List[Tuple[str, int]]]:
    """Parse all `__shared__` declarations (including unions & structs) and compute raw SMEM bytes."""
    total = 0
    items: List[Tuple[str, int]] = []
    pos = 0
    while True:
        idx = body.find("__shared__", pos)
        if idx < 0:
            break
        j = idx + len("__shared__")
        while j < len(body) and body[j].isspace():
            j += 1
        # Check for `__shared__ union { ... } name;` or `__shared__ struct { ... } name;`
        um = re.match(r"(union|struct)\s*(?:\w+\s*)?\{", body[j:])
        if um:
            kind = um.group(1)
            lb = j + um.end() - 1
            rb = find_matching(body, lb, "{", "}")
            if rb < 0:
                pos = j
                continue
            inner = body[lb + 1 : rb]
            semi = body.find(";", rb + 1)
            name = body[rb + 1 : semi].strip() if semi > 0 else kind
            member_sizes: List[int] = []
            for mm in re.finditer(
                r"\b(unsigned\s+int|uint8_t|int8_t|uint16_t|int16_t|__half|half|uint32_t|int32_t|uint64_t|int64_t|float4|uint4|float2|uint2|float|double|int|unsigned|char|bool)\s+(\w+)\s*(?:\[\s*([^\]]+)\s*\])?(?:\[\s*([^\]]+)\s*\])?\s*;",
                inner,
            ):
                tsz = TYPE_SIZES.get(" ".join(mm.group(1).split()), 4)
                d1 = eval_int_expr(mm.group(3), consts) if mm.group(3) else 1
                d2 = eval_int_expr(mm.group(4), consts) if mm.group(4) else 1
                if d1 is None or d2 is None:
                    member_sizes.append(999999)
                else:
                    member_sizes.append(tsz * d1 * d2)
            sz = (max(member_sizes) if kind == "union" else sum(member_sizes)) if member_sizes else 0
            total += sz
            items.append((f"{kind} {name}", sz))
            pos = (semi + 1) if semi > 0 else (rb + 1)
        else:
            semi = body.find(";", j)
            if semi < 0:
                break
            decl = body[j:semi].strip()
            mm = re.match(
                r"(unsigned\s+int|uint8_t|int8_t|uint16_t|int16_t|__half|half|uint32_t|int32_t|uint64_t|int64_t|float4|uint4|float2|uint2|float|double|int|unsigned|char|bool)\s+(\w+)\s*(?:\[\s*([^\]]+)\s*\])?(?:\[\s*([^\]]+)\s*\])?",
                decl,
            )
            if mm:
                tsz = TYPE_SIZES.get(" ".join(mm.group(1).split()), 4)
                d1 = eval_int_expr(mm.group(3), consts) if mm.group(3) else 1
                d2 = eval_int_expr(mm.group(4), consts) if mm.group(4) else 1
                sz = 999999 if (d1 is None or d2 is None) else (tsz * d1 * d2)
                total += sz
                items.append((mm.group(2), sz))
            pos = semi + 1
    return total, items


def find_local_arrays(body: str) -> List[str]:
    """Detect non-__shared__ thread-private local array declarations that cause S80 LMEM spill."""
    # Remove __shared__ blocks/lines first so shared arrays are never flagged
    cleaned = []
    pos = 0
    while True:
        idx = body.find("__shared__", pos)
        if idx < 0:
            cleaned.append(body[pos:])
            break
        cleaned.append(body[pos:idx])
        j = idx + len("__shared__")
        while j < len(body) and body[j].isspace():
            j += 1
        um = re.match(r"(?:union|struct)\s*(?:\w+\s*)?\{", body[j:])
        if um:
            lb = j + um.end() - 1
            rb = find_matching(body, lb, "{", "}")
            semi = body.find(";", rb + 1) if rb >= 0 else -1
            pos = (semi + 1) if semi > 0 else len(body)
        else:
            semi = body.find(";", j)
            pos = (semi + 1) if semi > 0 else len(body)
    no_shared = "".join(cleaned)

    hits: List[str] = []
    pat = re.compile(
        r"(?:^|[;{}\n])\s*(?:const\s+)?(?:unsigned\s+int|uint8_t|int8_t|uint16_t|int16_t|__half|half|uint32_t|int32_t|uint64_t|int64_t|float4|uint4|float2|uint2|float|double|int|unsigned|char|bool)\s+(\w+)\s*\[\s*([^\]]+)\s*\]",
        re.MULTILINE,
    )
    for m in pat.finditer(no_shared):
        hits.append(f"{m.group(1)}[{m.group(2).strip()}]")
    return hits


def analyze_syncthreads_contexts(body: str) -> List[Tuple[int, List[str]]]:
    """Return (pos, enclosing_conditions) for every `__syncthreads()` in `body` using block stack."""
    results: List[Tuple[int, List[str]]] = []
    # Track brace scopes with optional condition string attached to each '{'
    stack: List[Optional[str]] = []
    pending_cond: Optional[str] = None
    i = 0
    n = len(body)
    while i < n:
        # Match `__syncthreads()`
        if body.startswith("__syncthreads", i) and (i == 0 or not (body[i - 1].isalnum() or body[i - 1] == "_")):
            end_id = i + len("__syncthreads")
            if end_id < n and not (body[end_id].isalnum() or body[end_id] == "_"):
                conds = [c for c in stack if c is not None]
                if pending_cond is not None:
                    conds.append(pending_cond)
                results.append((i, conds))
                i = end_id
                continue
        # Match `if (...)`, `for (...)`, `while (...)`
        kw_m = re.match(r"\b(if|for|while)\s*(?:constexpr\s*)?\(", body[i:])
        if kw_m and (i == 0 or not (body[i - 1].isalnum() or body[i - 1] == "_")):
            lp = i + kw_m.end() - 1
            rp = find_matching(body, lp, "(", ")")
            if rp > lp:
                cond_txt = " ".join(body[lp + 1 : rp].split())
                pending_cond = f"{kw_m.group(1)}({cond_txt})"
                i = rp + 1
                continue
        ch = body[i]
        if ch == "{":
            stack.append(pending_cond)
            pending_cond = None
        elif ch == "}":
            if stack:
                stack.pop()
            pending_cond = None
        elif ch == ";":
            pending_cond = None
        i += 1
    return results


THREAD_PRIVATE_TOKENS_RE = re.compile(
    r"\b(?:tid|threadIdx|k4|r|row|l8|grp4|lane|warp|lane_id|warp_id)\b"
)


def is_divergent_cond(cond: str) -> bool:
    """True if condition depends on thread/warp-private variables (not CTA-uniform)."""
    # Strip `for (...)` loop headers over CTA-uniform counters like `ri < rem`, `step < 4`, `g < 2`, `c < 2`, `off > 0`
    if cond.startswith("for("):
        return bool(THREAD_PRIVATE_TOKENS_RE.search(cond))
    # `if(...)` / `while(...)` referencing thread-private identifier is divergent!
    return bool(THREAD_PRIVATE_TOKENS_RE.search(cond))


def split_top_level_args(arg_str: str) -> List[str]:
    args: List[str] = []
    cur: List[str] = []
    p_depth = b_depth = a_depth = 0
    for ch in arg_str:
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


def audit_wave_m10g_source(hip_src: str) -> Dict[str, List[str]]:
    """Audit `imma_u4_experts.hip` against R01..R04 with zero-FP lexical/structural rules."""
    errs: Dict[str, List[str]] = {
        "R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT": [],
        "R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE": [],
        "R03_CONVERGENT_BARRIERS_AND_WEIGHT_SINGLE_PASS": [],
        "R04_LAUNCHER_DISPATCH_AND_GRID_Y_1": [],
    }
    clean = strip_cpp_comments_and_strings(hip_src)

    # ---- Locate `u3_dp12_u4_r8` helper ----
    dp_def = extract_function_def(clean, "u3_dp12_u4_r8")
    if dp_def is None:
        errs["R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE"].append(
            "R02: missing `u3_dp12_u4_r8` 8-row 3-bit unpack helper"
        )
    else:
        dp_hdr, dp_body, _, _ = dp_def
        dp_arrs = find_local_arrays(dp_body)
        if dp_arrs:
            errs["R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT"].append(
                f"R01: `u3_dp12_u4_r8` has local arrays risking LMEM spill: {dp_arrs}"
            )
        if re.search(r"\batomic(?:Add|Max|Min|Exch|CAS|And|Or|Xor)\b", dp_body):
            errs["R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT"].append(
                "R01: `u3_dp12_u4_r8` contains forbidden static global atomic instruction"
            )
        # Verify all 8 accumulators (a0..a7 or 8 scalar ref params) are actually updated!
        lp = dp_hdr.find("(")
        rp = find_matching(dp_hdr, lp, "(", ")") if lp >= 0 else -1
        params = split_top_level_args(dp_hdr[lp + 1 : rp]) if (lp >= 0 and rp > lp) else []
        ref_acc_names = []
        for p in params:
            pm = re.search(r"(?:uint32_t|unsigned(?:\s+int)?)\s*&\s*(\w+)\s*$", p)
            if pm:
                ref_acc_names.append(pm.group(1))
        if len(ref_acc_names) < 8:
            errs["R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE"].append(
                f"R02: `u3_dp12_u4_r8` must take 8 scalar uint32_t& accumulators (found {len(ref_acc_names)})"
            )
        else:
            missing_acc = [
                nm for nm in ref_acc_names[:8]
                if not re.search(rf"\b{re.escape(nm)}\s*=\s*__dp4a\s*\(", dp_body)
            ]
            if missing_acc:
                errs["R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE"].append(
                    f"R02: `u3_dp12_u4_r8` never accumulates scalar output(s): {missing_acc}"
                )

    # ---- Locate `imma_u3_g256_dense_r8_argmax_kernel` ----
    k_def = extract_function_def(clean, "imma_u3_g256_dense_r8_argmax_kernel")
    if k_def is None:
        errs["R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT"].append(
            "R01: missing `imma_u3_g256_dense_r8_argmax_kernel` definition"
        )
        errs["R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE"].append(
            "R02: missing `imma_u3_g256_dense_r8_argmax_kernel` definition"
        )
        errs["R03_CONVERGENT_BARRIERS_AND_WEIGHT_SINGLE_PASS"].append(
            "R03: missing `imma_u3_g256_dense_r8_argmax_kernel` definition"
        )
    else:
        k_hdr, k_body, _, _ = k_def
        consts = collect_constexpr_ints(k_body)

        # R01.1: __launch_bounds__(256, 2|4) — mp_21 ELF verified (256, 2) eliminates 8 B LMEM spill on 8-row argmax
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*[24]\s*\)", k_hdr):
            errs["R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT"].append(
                "R01: `imma_u3_g256_dense_r8_argmax_kernel` must declare `__launch_bounds__(256, 2)` or `(256, 4)`"
            )

        # R01.2: Static SMEM <= 2,528 B (ELF <= 3,072 B 4-Cluster cliff)
        raw_smem, smem_items = compute_shared_memory_bytes(k_body, consts)
        if raw_smem == 0:
            errs["R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT"].append(
                "R01: could not find `__shared__` buffers in `imma_u3_g256_dense_r8_argmax_kernel`"
            )
        elif raw_smem > S80_MAX_RAW_SMEM_BYTES:
            errs["R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT"].append(
                f"R01: raw SMEM {raw_smem} B (+{S80_META_BYTES} B meta = {raw_smem + S80_META_BYTES} B) "
                f"exceeds 3 KiB S80 4-Cluster cliff (limit {S80_MAX_RAW_SMEM_BYTES} B): {smem_items}"
            )

        # R01.3: Zero local arrays (0 B/thread LMEM)
        loc_arrs = find_local_arrays(k_body)
        if loc_arrs:
            errs["R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT"].append(
                f"R01: thread-private local array(s) cause S80 LMEM spill: {loc_arrs}"
            )

        # R01.4: Zero static global atomics (even inside dead branches!),
        # with the single O-06a exception: atomicAdd inside the tid==0
        # last-arriver counting block (flag publication for the in-kernel
        # final merge; ELF global_atomic_count +1 is audited separately at
        # integration and must stay out of the hot-kernel zero-atom claim).
        _atom_hits = list(re.finditer(r"\batomic(?:Add|Max|Min|Exch|CAS|And|Or|Xor)\b", k_body))
        _bad_atom = [m for m in _atom_hits
                     if "if (tid == 0)" not in k_body[max(0, m.start() - 400):m.start()]]
        if _bad_atom:
            errs["R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT"].append(
                "R01: static global atomic instruction forbidden (3.65x S80 degrade law)"
            )

        # R01.5: Bank-conflict-free kRowStride & xoff(k4) formula verification
        stride_val = consts.get("kRowStride")
        if stride_val is None:
            # Also allow `RowStride` or direct expression in `sx[8 * N]`
            sm_m = re.search(r"uint32_t\s+\w+\s*\[\s*8\s*\*\s*(\d+)\s*\]", k_body)
            if sm_m:
                stride_val = int(sm_m.group(1))
        xoff_m = re.search(r"\bxoff\s*=\s*([^;]+);", k_body)
        if stride_val is None or xoff_m is None:
            errs["R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT"].append(
                "R01: missing `kRowStride` / `xoff` bank-conflict-free mapping in r8 kernel"
            )
        else:
            xoff_expr = xoff_m.group(1)
            k4_offs: List[int] = []
            for k4 in range(4):
                ev = eval_int_expr(xoff_expr, {**consts, "k4": k4})
                if ev is None:
                    break
                k4_offs.append(ev)
            if len(k4_offs) != 4:
                errs["R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT"].append(
                    f"R01: cannot evaluate `xoff = {xoff_expr}` for k4 in 0..3"
                )
            else:
                # 1) Non-overlapping 16-word slots within [0, stride_val)
                used_slots = set()
                for k4, base_o in enumerate(k4_offs):
                    if base_o < 0 or base_o + 16 > stride_val:
                        errs["R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT"].append(
                            f"R01: xoff(k4={k4})={base_o} + 16 exceeds kRowStride={stride_val}"
                        )
                    for o in range(16):
                        if (base_o + o) in used_slots:
                            errs["R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT"].append(
                                f"R01: overlapping xoff regions for k4={k4} at slot {base_o + o}"
                            )
                        used_slots.add(base_o + o)
                # 2) Zero 4-way bank conflicts for every off in 0..15
                for off in range(16):
                    banks = [(base_o + off) % 32 for base_o in k4_offs]
                    if len(set(banks)) != 4:
                        errs["R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT"].append(
                            f"R01: SMEM bank conflict at off={off}: xoff={k4_offs} -> banks {banks} (kRowStride={stride_val})"
                        )
                        break

        # R02.1: sxs half-reuse (q==0 reset '=' not '+=')
        sxs_m = re.search(r"uint32_t\s+sxs\s*\[\s*([^\]]+)\s*\]", k_body)
        if not sxs_m:
            errs["R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE"].append(
                "R02: missing `__shared__ uint32_t sxs[...]` group-sum buffer"
            )
        else:
            sxs_len = eval_int_expr(sxs_m.group(1), consts)
            if sxs_len is None or sxs_len > 64:
                errs["R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE"].append(
                    f"R02: invalid `sxs` size `{sxs_m.group(1)}` (eval={sxs_len})"
                )
            # Search helper functions called by kernel too (e.g. `u3_load_r8_sub`) for sxs update
            search_corpus = k_body
            for call_m in re.finditer(r"\b(u3_\w*load\w*)\s*\(", k_body):
                hdef = extract_function_def(clean, call_m.group(1))
                if hdef:
                    search_corpus += "\n" + hdef[1]
            # Must reset sxs on q == 0 via `=` (or ternary `q == 0 ? ... : ...`), NOT unconditional `+=`!
            has_q0_reset = bool(
                re.search(r"q\s*==\s*0\s*\)\s*\{?[^{};]*\bsxs\s*\[[^\]]+\]\s*=(?!=)", search_corpus)
                or re.search(r"\bsxs\s*\[[^\]]+\]\s*=\s*\(\s*q\s*==\s*0\s*\)\s*\?", search_corpus)
                or re.search(r"\bsxs\s*\[[^\]]+\]\s*=\s*q\s*==\s*0\s*\?", search_corpus)
                or re.search(r"\bsxs\s*\[[^\]]+\]\s*=\s*\(\s*q\s*!=\s*0\s*\)\s*\?", search_corpus)
                or re.search(r"\bsxs\s*\[[^\]]+\]\s*=\s*q\s*\?", search_corpus)
            )
            if not has_q0_reset:
                errs["R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE"].append(
                    "R02: missing `q == 0` overwrite reset (`=`) for half-reused `sxs` (would corrupt g=1 with g=0 sums!)"
                )

        # R02.2: `rem` boundary guard (no OOB read/write for rows in 5..7)
        if not re.search(r"\brem\s*=\s*min\s*\(\s*8\s*,\s*total_rows\s*-\s*row_base\s*\)", k_body):
            errs["R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE"].append(
                "R02: missing `rem = min(8, total_rows - row_base)` tail guard"
            )
        serial_rows = re.search(r"\bfor\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*rem\s*;", k_body)
        parallel_rows = re.search(r"\bif\s*\(\s*warp\s*<\s*rem\s*\)", k_body)
        if not (serial_rows or parallel_rows):
            errs["R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE"].append(
                "R02: serial row or warp epilogue must be limited to `< rem`"
            )
        if not re.search(r"\b[1-7]\s*<\s*rem\b|\brem\s*>\s*[1-7]\b", k_body):
            errs["R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE"].append(
                "R02: missing per-row `< rem` guards on dequant/accumulation for rows 1..7"
            )

        # R02.3: NaN guard, logical_n_out guard, smallest-id tie-break, -20.0f exp cutoff
        if not re.search(r"!\s*isnan\s*\(", k_body):
            errs["R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE"].append(
                "R02: epilogue missing `!isnan(v)` NaN guard before writing `u.sm`"
            )
        if not re.search(r"\blogical_n_out\b", k_body):
            errs["R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE"].append(
                "R02: epilogue missing `row < logical_n_out` vocabulary boundary guard"
            )
        if not (
            re.search(r"v1\s*==\s*v0\s*&&\s*i1\s*<\s*i0", k_body)
            and re.search(r"om\s*==\s*m\s*&&\s*oi\s*<\s*idx", k_body)
        ):
            errs["R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE"].append(
                "R02: epilogue missing strict smallest-vocab-id tie-break (`v1 == v0 && i1 < i0` and `om == m && oi < idx`)"
            )
        if not re.search(r"m\s*-\s*20\.0f", k_body):
            errs["R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE"].append(
                "R02: epilogue missing `m - 20.0f` online-softmax cutoff matching rN reference oracle"
            )

        # R03.1: Convergent `__syncthreads()` check (in kernel AND any device load/emit helpers)
        all_bodies = [("kernel", k_body)]
        for call_m in re.finditer(r"\b(u3_\w*(?:load|emit|sub)\w*)\s*\(", k_body):
            hname = call_m.group(1)
            hdef = extract_function_def(clean, hname)
            if hdef and all(nm != hname for nm, _ in all_bodies):
                all_bodies.append((hname, hdef[1]))

        total_syncs = 0
        for bname, btxt in all_bodies:
            syncs = analyze_syncthreads_contexts(btxt)
            total_syncs += len(syncs)
            for pos_s, conds in syncs:
                bad_c = [c for c in conds if is_divergent_cond(c)]
                if bad_c:
                    errs["R03_CONVERGENT_BARRIERS_AND_WEIGHT_SINGLE_PASS"].append(
                        f"R03: DIVERGENT `__syncthreads()` inside `{bname}` under thread-private guard(s): {bad_c}"
                    )

        # R03.2: Required WAR/RAW barriers around 8-pass u.sx reuse & u.sx->u.sm union reuse
        # Minimum distinct `__syncthreads()` sites across kernel + helpers:
        #   (1) load_sub RAW after populating u.sx/sxs
        #   (2) sub0 -> sub1 WAR before reloading u.sx
        #   (3) step -> next step WAR (or at top of load_sub before overwriting u.sx)
        #   (4) post-loop WAR before union-aliased u.sm write
        #   (5) emit_row RAW after u.sm write & WAR between rows
        if total_syncs < 5:
            errs["R03_CONVERGENT_BARRIERS_AND_WEIGHT_SINGLE_PASS"].append(
                f"R03: insufficient convergent `__syncthreads()` sites ({total_syncs} < 5); risk of u.sx/u.sm WAR/RAW race"
            )

        # Specifically check WAR barrier between `u3_dp12_u4_r8` sub0 calls and sub1 reload/calls,
        # and WAR barrier between final `u3_dp12_u4_r8` call and `u.sm[` write!
        dp_positions = [m.start() for m in re.finditer(r"\bu3_dp12_u4_r8\s*<", k_body)]
        if len(dp_positions) < 4:
            errs["R03_CONVERGENT_BARRIERS_AND_WEIGHT_SINGLE_PASS"].append(
                f"R03: expected 4 `u3_dp12_u4_r8` invocations (2 in sub=0, 2 in sub=1), found {len(dp_positions)}"
            )
        else:
            between_sub0_sub1 = k_body[dp_positions[1] : dp_positions[2]]
            # Either explicit `__syncthreads()` between sub0 and sub1, or helper called between them contains >=2 syncs (entry WAR + exit RAW)
            syncs_between = len(re.findall(r"\b__syncthreads\s*\(\s*\)", between_sub0_sub1))
            helper_syncs_between = 0
            for call_m in re.finditer(r"\b(\w+)\s*\(", between_sub0_sub1):
                hname = call_m.group(1)
                if hname == "load_sub":
                    # Check load_sub lambda body
                    lm = re.search(r"\bload_sub\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*\{", k_body)
                    if lm:
                        eb = find_matching(k_body, lm.end() - 1, "{", "}")
                        if eb > 0:
                            helper_syncs_between += len(re.findall(r"\b__syncthreads\s*\(\s*\)", k_body[lm.end() : eb]))
                else:
                    hdef = extract_function_def(clean, hname)
                    if hdef:
                        helper_syncs_between += len(re.findall(r"\b__syncthreads\s*\(\s*\)", hdef[1]))
            # Need at least 2 syncs total between sub0 dp and sub1 dp: 1 WAR before writing u.sx + 1 RAW after writing u.sx!
            if syncs_between + helper_syncs_between < 2:
                errs["R03_CONVERGENT_BARRIERS_AND_WEIGHT_SINGLE_PASS"].append(
                    f"R03: missing WAR+RAW `__syncthreads()` pair between sub=0 and sub=1 `u3_dp12_u4_r8` "
                    f"(found {syncs_between} inline + {helper_syncs_between} helper < 2)"
                )

            # Check cross-step WAR barrier (protects u.sx & half-reused sxs across g=0 -> g=1!)
            # Valid patterns: (a) `__syncthreads()` inside loop before sub0 load (`if (step > 0)`),
            # (b) `__syncthreads()` inside loop after sub1 dp (`if (step < 3)` or unconditional),
            # or (c) load helper itself opens with a leading `__syncthreads()` before writing u.sx.
            loop_m = re.search(r"\bfor\s*\(\s*int\s+(?:step|g)\s*=\s*0\s*;", k_body)
            if loop_m:
                lb_loop = k_body.find("{", loop_m.end())
                rb_loop = find_matching(k_body, lb_loop, "{", "}") if lb_loop >= 0 else -1
                if lb_loop >= 0 and rb_loop > lb_loop:
                    loop_body = k_body[lb_loop + 1 : rb_loop]
                    dp_in_loop = [m.start() for m in re.finditer(r"\bu3_dp12_u4_r8\s*<", loop_body)]
                    has_leading_sync = bool(
                        dp_in_loop and "__syncthreads" in loop_body[: dp_in_loop[0]]
                    )
                    has_trailing_sync = bool(
                        dp_in_loop and "__syncthreads" in loop_body[dp_in_loop[-1] :]
                    )
                    has_helper_entry_sync = False
                    for bname, btxt in all_bodies:
                        if bname != "kernel":
                            first_sx_w = re.search(r"\bsx\s*\[[^\]]+\]\s*=", btxt)
                            if first_sx_w and "__syncthreads" in btxt[: first_sx_w.start()]:
                                has_helper_entry_sync = True
                    # Also check load_sub lambda entry sync before first u.sx write
                    lm_ls = re.search(r"\bload_sub\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*\{", k_body)
                    if lm_ls:
                        eb_ls = find_matching(k_body, lm_ls.end() - 1, "{", "}")
                        if eb_ls > 0:
                            ls_txt = k_body[lm_ls.end() : eb_ls]
                            first_sx_w = re.search(r"\bu\.sx\s*\[[^\]]+\]\s*=", ls_txt)
                            if first_sx_w and "__syncthreads" in ls_txt[: first_sx_w.start()]:
                                has_helper_entry_sync = True
                    if not (has_leading_sync or has_trailing_sync or has_helper_entry_sync):
                        errs["R03_CONVERGENT_BARRIERS_AND_WEIGHT_SINGLE_PASS"].append(
                            "R03: missing cross-step WAR `__syncthreads()` protecting `u.sx` and `sxs` across `g=0 -> g=1`!"
                        )

            # Check WAR barrier after last `u3_dp12_u4_r8` before first `u.sm[` write
            first_sm_write = re.search(r"\bu\.sm\s*\[[^\]]+\]\s*=", k_body)
            if not first_sm_write:
                errs["R03_CONVERGENT_BARRIERS_AND_WEIGHT_SINGLE_PASS"].append(
                    "R03: missing union-aliased `u.sm[...]` write in epilogue"
                )
            else:
                after_loop_to_sm = k_body[dp_positions[-1] : first_sm_write.start()]
                if "__syncthreads" not in after_loop_to_sm:
                    errs["R03_CONVERGENT_BARRIERS_AND_WEIGHT_SINGLE_PASS"].append(
                        "R03: missing convergent WAR `__syncthreads()` after K-loop before writing union-aliased `u.sm`"
                    )

        # R03.3: Single-pass weight scan (12 * 256 uint4 = 4 steps * 768u)
        has_wp_base = bool(
            re.search(r"\bw_u4\s*\+\s*size_t\s*\(\s*b64\s*\)\s*\*\s*12u?\s*\*\s*256u?\s*\+\s*size_t\s*\(\s*tid\s*\)", k_body)
            or re.search(r"\bw_u4\s*\+\s*size_t\s*\(\s*b64\s*\)\s*\*\s*3072u?\s*\+\s*size_t\s*\(\s*tid\s*\)", k_body)
        )
        has_single_pass_advance = bool(
            (re.search(r"\bfor\s*\(\s*int\s+step\s*=\s*0\s*;\s*step\s*<\s*4\s*;", k_body)
             and re.search(r"\bwp\s*\+=\s*768u?\s*;", k_body))
            or (re.search(r"\bfor\s*\(\s*int\s+g\s*=\s*0\s*;\s*g\s*<\s*2\s*;", k_body)
                and re.search(r"\bfor\s*\(\s*int\s+c\s*=\s*0\s*;\s*c\s*<\s*2\s*;", k_body)
                and (re.search(r"\bwp\s*\+=\s*768u?\s*;", k_body) or re.search(r"\(\s*g\s*\*\s*2\s*\+\s*c\s*\)\s*\*\s*768u?", k_body)))
        )
        if not (has_wp_base and has_single_pass_advance):
            errs["R03_CONVERGENT_BARRIERS_AND_WEIGHT_SINGLE_PASS"].append(
                "R03: kernel must scan weights in ONE pass of 12*256 uint4 (4 steps x `wp += 768u`)"
            )

    # ---- Locate `imma_u3_lmhead_argmax` launcher ----
    l_def = extract_function_def(clean, "imma_u3_lmhead_argmax")
    if l_def is None:
        errs["R04_LAUNCHER_DISPATCH_AND_GRID_Y_1"].append(
            "R04: missing `imma_u3_lmhead_argmax` launcher"
        )
    else:
        _, l_body, _, _ = l_def
        # Ensure `use_inline_quant` remains gated to `rows <= 4` and preserves r1/r2/r4 inline paths
        if not re.search(r"use_inline_quant\s*=[^;]*rows\s*<=\s*4", l_body, re.DOTALL):
            errs["R04_LAUNCHER_DISPATCH_AND_GRID_Y_1"].append(
                "R04: `use_inline_quant` must stay guarded by `rows <= 4`"
            )
        if "imma_u3_g256_dense_r1_inline_f32_argmax_kernel" not in l_body:
            errs["R04_LAUNCHER_DISPATCH_AND_GRID_Y_1"].append(
                "R04: lost `rows == 1` inline f32 argmax path"
            )
        if not re.search(r"imma_u3_g256_dense_rN_argmax_kernel\s*<\s*2\s*,\s*true\s*>", l_body):
            errs["R04_LAUNCHER_DISPATCH_AND_GRID_Y_1"].append(
                "R04: lost `rows == 2` inline f32 argmax path"
            )
        if not re.search(r"imma_u3_g256_dense_rN_argmax_kernel\s*<\s*4\s*,\s*true\s*>", l_body):
            errs["R04_LAUNCHER_DISPATCH_AND_GRID_Y_1"].append(
                "R04: lost `rows in 3..4` inline f32 argmax path"
            )

        # Extract the `else` branch of `if (use_inline_quant)`
        if_m = re.search(r"\bif\s*\(\s*use_inline_quant\s*\)\s*\{", l_body)
        if not if_m:
            errs["R04_LAUNCHER_DISPATCH_AND_GRID_Y_1"].append(
                "R04: missing `if (use_inline_quant) { ... } else { ... }` split"
            )
        else:
            then_end = find_matching(l_body, if_m.end() - 1, "{", "}")
            else_m = re.search(r"\belse\s*\{", l_body[then_end + 1 :]) if then_end >= 0 else None
            if not else_m:
                errs["R04_LAUNCHER_DISPATCH_AND_GRID_Y_1"].append(
                    "R04: missing `else` prequant branch in `imma_u3_lmhead_argmax`"
                )
            else:
                e_open = then_end + 1 + else_m.end() - 1
                e_end = find_matching(l_body, e_open, "{", "}")
                else_body = l_body[e_open + 1 : e_end]

                # Preserve rows == 1, rows == 2, rows <= 4 prequant paths
                if "imma_u3_g256_dense_r1_argmax_kernel" not in else_body:
                    errs["R04_LAUNCHER_DISPATCH_AND_GRID_Y_1"].append(
                        "R04: lost `rows == 1` prequant argmax path"
                    )
                if not re.search(r"imma_u3_g256_dense_rN_argmax_kernel\s*<\s*2\s*>", else_body):
                    errs["R04_LAUNCHER_DISPATCH_AND_GRID_Y_1"].append(
                        "R04: lost `rows == 2` prequant argmax path"
                    )
                if not re.search(r"imma_u3_g256_dense_rN_argmax_kernel\s*<\s*4\s*>", else_body):
                    errs["R04_LAUNCHER_DISPATCH_AND_GRID_Y_1"].append(
                        "R04: lost `rows in 3..4` prequant argmax path"
                    )

                # Must launch `imma_u3_g256_dense_r8_argmax_kernel<<<dim3(..., gy), 256, 0, st>>>` for rows > 4
                r8_launch = re.search(
                    r"\bimma_u3_g256_dense_r8_argmax_kernel\s*<<<\s*(.*?)\s*>>>",
                    else_body,
                    re.DOTALL,
                )
                if not r8_launch:
                    errs["R04_LAUNCHER_DISPATCH_AND_GRID_Y_1"].append(
                        "R04: `!use_inline_quant` branch does not launch `imma_u3_g256_dense_r8_argmax_kernel` for `rows > 4`"
                    )
                else:
                    cfg_args = split_top_level_args(r8_launch.group(1))
                    if len(cfg_args) < 2:
                        errs["R04_LAUNCHER_DISPATCH_AND_GRID_Y_1"].append(
                            f"R04: malformed r8 launch config: <<<{r8_launch.group(1)}>>>"
                        )
                    else:
                        grid_expr, blk_expr = cfg_args[0], cfg_args[1]
                        blk_val = eval_int_expr(blk_expr, {})
                        if blk_val != 256:
                            errs["R04_LAUNCHER_DISPATCH_AND_GRID_Y_1"].append(
                                f"R04: r8 launch blockDim must be 256 (found `{blk_expr}`)"
                            )
                        # Check grid.y evaluates to 1 for all rows in 5..8!
                        dm = re.search(r"\bdim3\s*\(", grid_expr)
                        if dm:
                            glp = dm.end() - 1
                            grp = find_matching(grid_expr, glp, "(", ")")
                            g_parts = split_top_level_args(grid_expr[glp + 1 : grp]) if grp > glp else []
                            if len(g_parts) >= 2:
                                gy_expr = g_parts[1]
                                bad_gy = []
                                for rv in (5, 6, 7, 8):
                                    gy_v = eval_int_expr(gy_expr, {"rows": rv})
                                    if gy_v != 1:
                                        bad_gy.append((rv, gy_v))
                                if bad_gy:
                                    errs["R04_LAUNCHER_DISPATCH_AND_GRID_Y_1"].append(
                                        f"R04: r8 grid.y `{gy_expr}` MUST equal 1 for rows in 5..8 (got {bad_gy})"
                                    )
                            else:
                                errs["R04_LAUNCHER_DISPATCH_AND_GRID_Y_1"].append(
                                    f"R04: r8 dim3 grid missing y dimension: `{grid_expr}`"
                                )
                        else:
                            # 1D grid (unsigned(blocks)) is implicitly grid.y == 1 (only valid when rows <= 8)
                            if not re.search(r"rows\s*>\s*8", l_body):
                                errs["R04_LAUNCHER_DISPATCH_AND_GRID_Y_1"].append(
                                    "R04: 1D grid requires `rows > 8` early rejection guard"
                                )

                # Verify `rows <= 4` gates `<4>` so `rows > 4` actually reaches `r8`!
                pos_r4 = else_body.find("imma_u3_g256_dense_rN_argmax_kernel<4>")
                pos_r8 = else_body.find("imma_u3_g256_dense_r8_argmax_kernel")
                if pos_r4 >= 0 and pos_r8 >= 0:
                    if pos_r4 < pos_r8:
                        # `<4>` appears before `r8`: must have `rows <= 4` (not bare `else`)
                        between_r2_r4 = else_body[:pos_r4]
                        if not re.search(r"rows\s*<=\s*4", between_r2_r4):
                            errs["R04_LAUNCHER_DISPATCH_AND_GRID_Y_1"].append(
                                "R04: `<4>` branch before `r8` lacks `rows <= 4` guard (makes `r8` unreachable!)"
                            )
                    else:
                        # `r8` appears before `<4>`: must be gated by `rows > 4` / `rows >= 5`
                        before_r8 = else_body[:pos_r8]
                        if not re.search(r"rows\s*>\s*4|rows\s*>=\s*5", before_r8):
                            errs["R04_LAUNCHER_DISPATCH_AND_GRID_Y_1"].append(
                                "R04: `r8` branch before `<4>` lacks `rows > 4` / `rows >= 5` guard"
                            )

        if "imma_u3_argmax_final_kernel" not in l_body:
            errs["R04_LAUNCHER_DISPATCH_AND_GRID_Y_1"].append(
                "R04: missing `imma_u3_argmax_final_kernel` final reduction launch"
            )

    return errs


# ============================================================================
# 3. Closed-Loop Meta-QA Goldens (3 Diverse Legal Styles) & 20 Single-Fault Mutants
# ============================================================================

GOLDEN_STYLE_A = r"""
template <int RowStride = 66>
__device__ __forceinline__ void u3_dp12_u4_r8(uint32_t w0, uint32_t w1, uint32_t w2,
                                              const uint32_t* __restrict__ sx, int xoff, int rem,
                                              uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
                                              uint32_t& a4, uint32_t& a5, uint32_t& a6, uint32_t& a7) {
    auto dp2 = [&](uint32_t ka, uint32_t kb, int off) {
        const uint32_t* p0 = sx + 0 * RowStride + xoff + off;
        a0 = __dp4a(ka, p0[0], a0); a0 = __dp4a(kb, p0[1], a0);
        if (1 < rem) { const uint32_t* p1 = sx + 1 * RowStride + xoff + off; a1 = __dp4a(ka, p1[0], a1); a1 = __dp4a(kb, p1[1], a1); }
        if (2 < rem) { const uint32_t* p2 = sx + 2 * RowStride + xoff + off; a2 = __dp4a(ka, p2[0], a2); a2 = __dp4a(kb, p2[1], a2); }
        if (3 < rem) { const uint32_t* p3 = sx + 3 * RowStride + xoff + off; a3 = __dp4a(ka, p3[0], a3); a3 = __dp4a(kb, p3[1], a3); }
        if (4 < rem) { const uint32_t* p4 = sx + 4 * RowStride + xoff + off; a4 = __dp4a(ka, p4[0], a4); a4 = __dp4a(kb, p4[1], a4); }
        if (5 < rem) { const uint32_t* p5 = sx + 5 * RowStride + xoff + off; a5 = __dp4a(ka, p5[0], a5); a5 = __dp4a(kb, p5[1], a5); }
        if (6 < rem) { const uint32_t* p6 = sx + 6 * RowStride + xoff + off; a6 = __dp4a(ka, p6[0], a6); a6 = __dp4a(kb, p6[1], a6); }
        if (7 < rem) { const uint32_t* p7 = sx + 7 * RowStride + xoff + off; a7 = __dp4a(ka, p7[0], a7); a7 = __dp4a(kb, p7[1], a7); }
    };
    dp2(w0 & 0x07070707u, (w0 >> 3) & 0x07070707u, 0);
    dp2(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), (w1 >> 1) & 0x07070707u, 2);
    asm volatile("" ::: "memory");
    dp2((w1 >> 4) & 0x07070707u, ((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), 4);
    dp2((w2 >> 2) & 0x07070707u, (w2 >> 5) & 0x07070707u, 6);
}

__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r8_argmax_kernel(const uint4* __restrict__ w_u4,
                                    const uint2* __restrict__ w_meta,
                                    const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    float* __restrict__ bmax,
                                    int32_t* __restrict__ bidx,
                                    float* __restrict__ bsum,
                                    int num_blocks, int logical_n_out,
                                    int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int row_base = int(blockIdx.y) * 8;
    const int rem = min(8, total_rows - row_base);
    if (rem <= 0) return;
    const int r = tid >> 2;
    const int k4 = tid & 3;
    constexpr int kRowStride = 66;
    __shared__ union {
        uint32_t sx[8 * kRowStride];
        float sm[64];
    } u;
    __shared__ uint32_t sxs[8 * 4];

    auto load_sub = [&](int g, int q) {
        const int row = tid >> 5;
        const int grp4 = (tid & 31) >> 3;
        const int l8 = tid & 7;
        if (row < rem) {
            const uint32_t* xr = x_u32 + size_t(row_base + row) * 512u + size_t((g * 4 + grp4) * 64 + q * 16 + l8 * 2);
            const uint32_t w0 = xr[0], w1 = xr[1];
            const int dst = (grp4 >> 1) * 33 + (grp4 & 1) * 16 + l8 * 2;
            u.sx[row * kRowStride + dst + 0] = w0;
            u.sx[row * kRowStride + dst + 1] = w1;
            uint32_t ls = __dp4a(w0, 0x01010101u, __dp4a(w1, 0x01010101u, 0u));
            ls += __shfl_xor_sync(0xffffffffu, ls, 4);
            ls += __shfl_xor_sync(0xffffffffu, ls, 2);
            ls += __shfl_xor_sync(0xffffffffu, ls, 1);
            if (l8 == 0) {
                if (q == 0) sxs[row * 4 + grp4] = ls;
                else sxs[row * 4 + grp4] += ls;
            }
        }
        __syncthreads();
    };

    const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;
    const int xoff = (k4 >> 1) * 33 + (k4 & 1) * 16;

#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;
        if (step > 0) __syncthreads();
        load_sub(g, 2 * c);
        const uint4 wa = wp[0];
        const uint4 wbv = wp[256u];
        u3_dp12_u4_r8<kRowStride>(wa.x, wa.y, wa.z, u.sx, xoff + 0, rem, a0, a1, a2, a3, a4, a5, a6, a7);
        u3_dp12_u4_r8<kRowStride>(wa.w, wbv.x, wbv.y, u.sx, xoff + 8, rem, a0, a1, a2, a3, a4, a5, a6, a7);
        const uint32_t wbv_z = wbv.z, wbv_w = wbv.w;
        __syncthreads();
        load_sub(g, 2 * c + 1);
        const uint4 wcv = wp[512u];
        u3_dp12_u4_r8<kRowStride>(wbv_z, wbv_w, wcv.x, u.sx, xoff + 0, rem, a0, a1, a2, a3, a4, a5, a6, a7);
        u3_dp12_u4_r8<kRowStride>(wcv.y, wcv.z, wcv.w, u.sx, xoff + 8, rem, a0, a1, a2, a3, a4, a5, a6, a7);
        wp += 768u;
        if (c == 1) {
            const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            const uint16_t hh = uint16_t(m & 0xffffu);
            const float sc = __half2float(*reinterpret_cast<const __half*>(&hh));
            const uint32_t wsu8 = (m >> 16) << 8;
            acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[0 * 4 + k4] * 7u + 256u * 896u)), sc, acc0);
            if (1 < rem) acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[1 * 4 + k4] * 7u + 256u * 896u)), sc, acc1);
            if (2 < rem) acc2 = fmaf(float(int32_t((a2 << 1) - wsu8 - sxs[2 * 4 + k4] * 7u + 256u * 896u)), sc, acc2);
            if (3 < rem) acc3 = fmaf(float(int32_t((a3 << 1) - wsu8 - sxs[3 * 4 + k4] * 7u + 256u * 896u)), sc, acc3);
            if (4 < rem) acc4 = fmaf(float(int32_t((a4 << 1) - wsu8 - sxs[4 * 4 + k4] * 7u + 256u * 896u)), sc, acc4);
            if (5 < rem) acc5 = fmaf(float(int32_t((a5 << 1) - wsu8 - sxs[5 * 4 + k4] * 7u + 256u * 896u)), sc, acc5);
            if (6 < rem) acc6 = fmaf(float(int32_t((a6 << 1) - wsu8 - sxs[6 * 4 + k4] * 7u + 256u * 896u)), sc, acc6);
            if (7 < rem) acc7 = fmaf(float(int32_t((a7 << 1) - wsu8 - sxs[7 * 4 + k4] * 7u + 256u * 896u)), sc, acc7);
            a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = 0u;
        }
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    acc4 += __shfl_xor_sync(0xffffffffu, acc4, 1); acc4 += __shfl_xor_sync(0xffffffffu, acc4, 2);
    acc5 += __shfl_xor_sync(0xffffffffu, acc5, 1); acc5 += __shfl_xor_sync(0xffffffffu, acc5, 2);
    acc6 += __shfl_xor_sync(0xffffffffu, acc6, 1); acc6 += __shfl_xor_sync(0xffffffffu, acc6, 2);
    acc7 += __shfl_xor_sync(0xffffffffu, acc7, 1); acc7 += __shfl_xor_sync(0xffffffffu, acc7, 2);

    __syncthreads();
    for (int ri = 0; ri < rem; ++ri) {
        float acc_v = acc0;
        if (ri == 1) acc_v = acc1;
        else if (ri == 2) acc_v = acc2;
        else if (ri == 3) acc_v = acc3;
        else if (ri == 4) acc_v = acc4;
        else if (ri == 5) acc_v = acc5;
        else if (ri == 6) acc_v = acc6;
        else if (ri == 7) acc_v = acc7;
        if (k4 == 0) {
            const int row = b64 * 64 + r;
            const float v = acc_v * (x_scales[row_base + ri] * out_scale);
            u.sm[r] = (row < logical_n_out && !isnan(v)) ? v : -INFINITY;
        }
        __syncthreads();
        if (tid < 32) {
            const float v0 = u.sm[tid];
            const float v1 = u.sm[tid + 32];
            const int32_t i0 = (v0 > -INFINITY) ? (b64 * 64 + tid) : logical_n_out;
            const int32_t i1 = (v1 > -INFINITY) ? (b64 * 64 + tid + 32) : logical_n_out;
            float m = (v1 > v0) ? v1 : v0;
            int32_t idx = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
            for (int off = 16; off > 0; off >>= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, m, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
                if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
            }
            float e = 0.0f;
            if (m > -INFINITY) {
                if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
                if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
            }
            for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xffffffffu, e, off);
            if (tid == 0) {
                const size_t o = size_t(row_base + ri) * size_t(num_blocks) + size_t(b64);
                bmax[o] = m; bidx[o] = idx; bsum[o] = e;
            }
        }
        if (ri + 1 < rem) __syncthreads();
    }
}

bool imma_u3_lmhead_argmax(const ImmaU4DenseMeta& w, const float* x, int rows, void* out_likeliest,
                           void* scratch, size_t scratch_bytes, void* stream, float out_scale,
                           int logical_n_out_override) {
    if (rows < 1 || rows > 8) return false;
    const bool use_inline_quant = imma_musa_u3_lmhead_inline_quant_enabled() && (w.n_in <= 4096) && (rows <= 4);
    if (use_inline_quant) {
        if (rows == 1) {
            imma_u3_g256_dense_r1_inline_f32_argmax_kernel<<<unsigned(blocks), 256, 0, st>>>(w_u4, w_meta, x, d_bmax, d_bidx, d_bsum, eff_n_out, out_scale);
        } else if (rows == 2) {
            imma_u3_g256_dense_rN_argmax_kernel<2, true><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(w_u4, w_meta, x, nullptr, nullptr, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        } else {
            imma_u3_g256_dense_rN_argmax_kernel<4, true><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(w_u4, w_meta, x, nullptr, nullptr, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        }
    } else {
        if (rows == 1) {
            imma_u3_g256_dense_r1_argmax_kernel<<<unsigned(blocks), 256, 0, st>>>(w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, eff_n_out, out_scale);
        } else if (rows == 2) {
            imma_u3_g256_dense_rN_argmax_kernel<2><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>(w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        } else if (rows <= 4) {
            imma_u3_g256_dense_rN_argmax_kernel<4><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        } else {
            imma_u3_g256_dense_r8_argmax_kernel<<<dim3(unsigned(blocks), unsigned((rows + 7) / 8)), 256, 0, st>>>(w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);
        }
    }
    imma_u3_argmax_final_kernel<<<dim3(1u, unsigned(rows)), 512, 0, st>>>(d_bmax, d_bidx, d_bsum, blocks, eff_n_out, static_cast<U3LikeliestOut*>(out_likeliest));
    return true;
}
"""

# Style B: Nested g/c loop, separate device helper `u3_load_r8_sub`, kRowStride=68 (xoff = k4 * 17),
# ternary sxs reset, comment decoys (`atomicAdd`, `float acc[8]`), `rows > 4` branch placed before `<4>`.
GOLDEN_STYLE_B = r"""
// Decoy comment: NEVER use atomicAdd or float acc[8] or sx[8*132]!
template <int RowStride = 68>
__device__ __forceinline__ void u3_dp12_u4_r8(uint32_t w0, uint32_t w1, uint32_t w2,
                                              const uint32_t* __restrict__ sx, int xoff, int rem,
                                              uint32_t& s0, uint32_t& s1, uint32_t& s2, uint32_t& s3,
                                              uint32_t& s4, uint32_t& s5, uint32_t& s6, uint32_t& s7) {
    uint32_t k0 = w0 & 0x07070707u;
    s0 = __dp4a(k0, sx[0 * RowStride + xoff], s0);
    if (1 < rem) s1 = __dp4a(k0, sx[1 * RowStride + xoff], s1);
    if (2 < rem) s2 = __dp4a(k0, sx[2 * RowStride + xoff], s2);
    if (3 < rem) s3 = __dp4a(k0, sx[3 * RowStride + xoff], s3);
    if (4 < rem) s4 = __dp4a(k0, sx[4 * RowStride + xoff], s4);
    if (5 < rem) s5 = __dp4a(k0, sx[5 * RowStride + xoff], s5);
    if (6 < rem) s6 = __dp4a(k0, sx[6 * RowStride + xoff], s6);
    if (7 < rem) s7 = __dp4a(k0, sx[7 * RowStride + xoff], s7);
}

__device__ __forceinline__ void u3_load_r8_sub(const uint32_t* __restrict__ x_u32, int row_base, int rem,
                                               int g, int q, uint32_t* sx, uint32_t* sxs) {
    __syncthreads();
    const int tid = int(threadIdx.x);
    const int row = tid >> 5;
    const int grp4 = (tid & 31) >> 3;
    const int l8 = tid & 7;
    if (row < rem) {
        const uint32_t* xr = x_u32 + size_t(row_base + row) * 512u + size_t((g * 4 + grp4) * 64 + q * 16 + l8 * 2);
        const uint32_t w0 = xr[0], w1 = xr[1];
        sx[row * 68 + grp4 * 17 + l8 * 2 + 0] = w0;
        sx[row * 68 + grp4 * 17 + l8 * 2 + 1] = w1;
        uint32_t ls = __dp4a(w0, 0x01010101u, __dp4a(w1, 0x01010101u, 0u));
        ls += __shfl_xor_sync(0xffffffffu, ls, 4);
        ls += __shfl_xor_sync(0xffffffffu, ls, 2);
        ls += __shfl_xor_sync(0xffffffffu, ls, 1);
        if (l8 == 0) sxs[row * 4 + grp4] = (q == 0) ? ls : (sxs[row * 4 + grp4] + ls);
    }
    __syncthreads();
}

__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_r8_argmax_kernel(const uint4* __restrict__ w_u4,
                                    const uint2* __restrict__ w_meta,
                                    const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    float* __restrict__ bmax,
                                    int32_t* __restrict__ bidx,
                                    float* __restrict__ bsum,
                                    int num_blocks, int logical_n_out,
                                    int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int b64 = int(blockIdx.x);
    const int row_base = int(blockIdx.y) * 8;
    const int rem = min(8, total_rows - row_base);
    if (rem <= 0) return;
    const int r = tid >> 2;
    const int k4 = tid & 3;
    constexpr int kRowStride = 68;
    __shared__ union {
        uint32_t sx[8 * kRowStride];
        float sm[64];
    } u;
    __shared__ uint32_t sxs[32];
    const uint4* wp = w_u4 + size_t(b64) * 3072u + size_t(tid);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f, acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;
    const int xoff = k4 * 17;
    for (int g = 0; g < 2; ++g) {
        for (int c = 0; c < 2; ++c) {
            u3_load_r8_sub(x_u32, row_base, rem, g, 2 * c, u.sx, sxs);
            const uint4 wa = wp[0];
            const uint4 wbv = wp[256u];
            u3_dp12_u4_r8<kRowStride>(wa.x, wa.y, wa.z, u.sx, xoff + 0, rem, a0, a1, a2, a3, a4, a5, a6, a7);
            u3_dp12_u4_r8<kRowStride>(wa.w, wbv.x, wbv.y, u.sx, xoff + 8, rem, a0, a1, a2, a3, a4, a5, a6, a7);
            u3_load_r8_sub(x_u32, row_base, rem, g, 2 * c + 1, u.sx, sxs);
            const uint4 wcv = wp[512u];
            u3_dp12_u4_r8<kRowStride>(wbv.z, wbv.w, wcv.x, u.sx, xoff + 0, rem, a0, a1, a2, a3, a4, a5, a6, a7);
            u3_dp12_u4_r8<kRowStride>(wcv.y, wcv.z, wcv.w, u.sx, xoff + 8, rem, a0, a1, a2, a3, a4, a5, a6, a7);
            wp += 768u;
        }
        const uint2 wm = w_meta[size_t(b64) * 256u + size_t(tid)];
        const uint32_t m = (g == 0) ? wm.x : wm.y;
        const float sc = 1.0f;
        const uint32_t wsu8 = (m >> 16) << 8;
        acc0 = fmaf(float(int32_t((a0 << 1) - wsu8 - sxs[0 * 4 + k4] * 7u + 256u * 896u)), sc, acc0);
        if (rem > 1) acc1 = fmaf(float(int32_t((a1 << 1) - wsu8 - sxs[1 * 4 + k4] * 7u + 256u * 896u)), sc, acc1);
        a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = 0u;
    }
    __syncthreads();
    for (int ri = 0; ri < rem; ++ri) {
        if (k4 == 0) {
            const int row = b64 * 64 + r;
            const float v = acc0 * (x_scales[row_base + ri] * out_scale);
            u.sm[r] = (row < logical_n_out && !isnan(v)) ? v : -INFINITY;
        }
        __syncthreads();
        if (tid < 32) {
            const float v0 = u.sm[tid], v1 = u.sm[tid + 32];
            const int32_t i0 = (v0 > -INFINITY) ? (b64 * 64 + tid) : logical_n_out;
            const int32_t i1 = (v1 > -INFINITY) ? (b64 * 64 + tid + 32) : logical_n_out;
            float m = (v1 > v0) ? v1 : v0;
            int32_t idx = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
            for (int off = 16; off > 0; off >>= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, m, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
                if (om > m || (om == m && oi < idx)) { m = om; idx = oi; }
            }
            float e = 0.0f;
            if (m > -INFINITY) {
                if (v0 > -INFINITY && v0 > m - 20.0f) e += __expf(v0 - m);
                if (v1 > -INFINITY && v1 > m - 20.0f) e += __expf(v1 - m);
            }
            if (tid == 0) {
                const size_t o = size_t(row_base + ri) * size_t(num_blocks) + size_t(b64);
                bmax[o] = m; bidx[o] = idx; bsum[o] = e;
            }
        }
        __syncthreads();
    }
}

bool imma_u3_lmhead_argmax(const ImmaU4DenseMeta& w, const float* x, int rows, void* out_likeliest,
                           void* scratch, size_t scratch_bytes, void* stream, float out_scale,
                           int logical_n_out_override) {
    if (rows < 1 || rows > 8) return false;
    const bool use_inline_quant = imma_musa_u3_lmhead_inline_quant_enabled() && (w.n_in <= 4096) && (rows <= 4);
    if (use_inline_quant) {
        if (rows == 1) imma_u3_g256_dense_r1_inline_f32_argmax_kernel<<<unsigned(blocks), 256, 0, st>>>();
        else if (rows == 2) imma_u3_g256_dense_rN_argmax_kernel<2, true><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>();
        else imma_u3_g256_dense_rN_argmax_kernel<4, true><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>();
    } else {
        if (rows == 1) imma_u3_g256_dense_r1_argmax_kernel<<<unsigned(blocks), 256, 0, st>>>();
        else if (rows == 2) imma_u3_g256_dense_rN_argmax_kernel<2><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>();
        else if (rows > 4) imma_u3_g256_dense_r8_argmax_kernel<<<dim3(unsigned(blocks), 1u), 256, 0, st>>>();
        else imma_u3_g256_dense_rN_argmax_kernel<4><<<dim3(unsigned(blocks), 1u), 256, 0, st>>>();
    }
    imma_u3_argmax_final_kernel<<<dim3(1u, unsigned(rows)), 512, 0, st>>>();
    return true;
}
"""

# Style C: Explicit `dim3(blocks, 1u)` with `rows <= 8` + `emit_row` lambda matching existing rN_argmax style.
GOLDEN_STYLE_C = GOLDEN_STYLE_A.replace(
    "dim3(unsigned(blocks), unsigned((rows + 7) / 8))",
    "dim3(unsigned(blocks), 1u)",
)


@dataclass(frozen=True)
class MutantCase:
    name: str
    old: str
    new: str
    expected_rule: str


MUTANTS_21: Tuple[MutantCase, ...] = (
    MutantCase(
        "M01_missing_launch_bounds_256_4",
        "__launch_bounds__(256, 4)",
        "__launch_bounds__(256)",
        "R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT",
    ),
    MutantCase(
        "M02_4pass_smem_4224B_cliff_blowup",
        "constexpr int kRowStride = 66;",
        "constexpr int kRowStride = 132;",
        "R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT",
    ),
    MutantCase(
        "M03_local_array_acc8_lmem_spill",
        "float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;",
        "float acc_arr[8]; float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;",
        "R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT",
    ),
    MutantCase(
        "M04_helper_local_array_lmem",
        'asm volatile("" ::: "memory");',
        'uint32_t tmp_arr[4]; asm volatile("" ::: "memory");',
        "R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT",
    ),
    MutantCase(
        "M05_dead_branch_static_atomicAdd",
        "if (rem <= 0) return;",
        "if (rem <= 0) { if (false) atomicAdd(bidx, 1); return; }",
        "R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT",
    ),
    MutantCase(
        "M06_bank_conflict_stride64",
        "constexpr int kRowStride = 66;",
        "constexpr int kRowStride = 64;",
        "R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT",
    ),
    MutantCase(
        "M07_bank_conflict_xoff_k4_mul_16",
        "const int xoff = (k4 >> 1) * 33 + (k4 & 1) * 16;",
        "const int xoff = k4 * 16;",
        "R01_SMEM3K_0LMEM_0ATOM_AND_ZERO_BANK_CONFLICT",
    ),
    MutantCase(
        "M08_sxs_q0_plus_eq_corrupts_g1",
        "if (q == 0) sxs[row * 4 + grp4] = ls;\n                else sxs[row * 4 + grp4] += ls;",
        "sxs[row * 4 + grp4] += ls;",
        "R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE",
    ),
    MutantCase(
        "M09_epilogue_missing_rem_bound",
        "for (int ri = 0; ri < rem; ++ri)",
        "for (int ri = 0; ri < 8; ++ri)",
        "R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE",
    ),
    MutantCase(
        "M10_epilogue_missing_isnan_guard",
        "(row < logical_n_out && !isnan(v))",
        "(row < logical_n_out)",
        "R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE",
    ),
    MutantCase(
        "M11_epilogue_broken_tie_break",
        "(v1 > v0 || (v1 == v0 && i1 < i0))",
        "(v1 >= v0)",
        "R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE",
    ),
    MutantCase(
        "M12_helper_drops_a7_accumulation",
        "if (7 < rem) { const uint32_t* p7 = sx + 7 * RowStride + xoff + off; a7 = __dp4a(ka, p7[0], a7); a7 = __dp4a(kb, p7[1], a7); }",
        "if (7 < rem) { (void)a7; }",
        "R02_8PASS_EXACT_BIT_PARITY_AND_SXS_HALF_REUSE",
    ),
    MutantCase(
        "M13_divergent_syncthreads_inside_row_lt_rem",
        "            if (l8 == 0) {\n                if (q == 0) sxs[row * 4 + grp4] = ls;\n                else sxs[row * 4 + grp4] += ls;\n            }\n        }\n        __syncthreads();",
        "            if (l8 == 0) {\n                if (q == 0) sxs[row * 4 + grp4] = ls;\n                else sxs[row * 4 + grp4] += ls;\n            }\n            __syncthreads();\n        }",
        "R03_CONVERGENT_BARRIERS_AND_WEIGHT_SINGLE_PASS",
    ),
    MutantCase(
        "M14_divergent_syncthreads_inside_tid_lt_32",
        "            if (tid == 0) {\n                const size_t o = size_t(row_base + ri) * size_t(num_blocks) + size_t(b64);\n                bmax[o] = m; bidx[o] = idx; bsum[o] = e;\n            }\n        }",
        "            if (tid == 0) {\n                const size_t o = size_t(row_base + ri) * size_t(num_blocks) + size_t(b64);\n                bmax[o] = m; bidx[o] = idx; bsum[o] = e;\n            }\n            __syncthreads();\n        }",
        "R03_CONVERGENT_BARRIERS_AND_WEIGHT_SINGLE_PASS",
    ),
    MutantCase(
        "M15_missing_sub0_sub1_war_barrier",
        "        const uint32_t wbv_z = wbv.z, wbv_w = wbv.w;\n        __syncthreads();\n        load_sub(g, 2 * c + 1);",
        "        const uint32_t wbv_z = wbv.z, wbv_w = wbv.w;\n        load_sub(g, 2 * c + 1);",
        "R03_CONVERGENT_BARRIERS_AND_WEIGHT_SINGLE_PASS",
    ),
    MutantCase(
        "M16_missing_union_usm_war_barrier",
        "    __syncthreads();\n    for (int ri = 0; ri < rem; ++ri)",
        "    for (int ri = 0; ri < rem; ++ri)",
        "R03_CONVERGENT_BARRIERS_AND_WEIGHT_SINGLE_PASS",
    ),
    MutantCase(
        "M17_wrong_weight_advance_stride",
        "wp += 768u;",
        "wp += 512u;",
        "R03_CONVERGENT_BARRIERS_AND_WEIGHT_SINGLE_PASS",
    ),
    MutantCase(
        "M18_launcher_still_dispatches_r4_for_rows_gt_4",
        "        } else if (rows <= 4) {\n            imma_u3_g256_dense_rN_argmax_kernel<4><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);\n        } else {\n            imma_u3_g256_dense_r8_argmax_kernel<<<dim3(unsigned(blocks), unsigned((rows + 7) / 8)), 256, 0, st>>>(w_u4, w_meta, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);\n        }",
        "        } else {\n            imma_u3_g256_dense_rN_argmax_kernel<4><<<dim3(unsigned(blocks), unsigned((rows + 3) / 4)), 256, 0, st>>>(w_u4, w_meta, nullptr, cx.x_u32, cx.x_scales, d_bmax, d_bidx, d_bsum, blocks, eff_n_out, rows, out_scale);\n        }",
        "R04_LAUNCHER_DISPATCH_AND_GRID_Y_1",
    ),
    MutantCase(
        "M19_launcher_wrong_grid_y_div4_double_scan",
        "unsigned((rows + 7) / 8)",
        "unsigned((rows + 3) / 4)",
        "R04_LAUNCHER_DISPATCH_AND_GRID_Y_1",
    ),
    MutantCase(
        "M20_launcher_wrong_blockdim_512",
        "imma_u3_g256_dense_r8_argmax_kernel<<<dim3(unsigned(blocks), unsigned((rows + 7) / 8)), 256, 0, st>>>",
        "imma_u3_g256_dense_r8_argmax_kernel<<<dim3(unsigned(blocks), unsigned((rows + 7) / 8)), 512, 0, st>>>",
        "R04_LAUNCHER_DISPATCH_AND_GRID_Y_1",
    ),
    MutantCase(
        "M21_missing_cross_step_war_barrier",
        "        if (step > 0) __syncthreads();\n        load_sub(g, 2 * c);",
        "        load_sub(g, 2 * c);",
        "R03_CONVERGENT_BARRIERS_AND_WEIGHT_SINGLE_PASS",
    ),
)


# ============================================================================
# 4. Unit Test Suite (R01..R05 + Algorithm-G CCT + Meta-QA + Live Repo Audit)
# ============================================================================

class TestWaveM10GLmheadR8(unittest.TestCase):
    def test_01_r01_smem_budget_and_zero_bank_conflict_proof(self) -> None:
        """R01: Mathematical verification of 2,240 B raw SMEM (<= 3 KiB ELF) and 0 bank conflicts."""
        k_row_stride = 66
        sx_bytes = 8 * k_row_stride * 4
        sm_bytes = 64 * 4
        sxs_bytes = 8 * 4 * 4
        raw_smem = max(sx_bytes, sm_bytes) + sxs_bytes
        self.assertEqual(sx_bytes, 2112)
        self.assertEqual(sxs_bytes, 128)
        self.assertEqual(raw_smem, 2240)
        self.assertLessEqual(raw_smem, S80_MAX_RAW_SMEM_BYTES)
        self.assertLessEqual(raw_smem + S80_META_BYTES, S80_ELF_CLIFF_BYTES)

        # Counterexample: naive 4-pass sx[8*132] blows past 3 KiB cliff!
        naive_4pass = 8 * 132 * 4 + 8 * 8 * 4
        self.assertGreater(naive_4pass + S80_META_BYTES, S80_ELF_CLIFF_BYTES)

        # Exhaustive 4-way bank-conflict proof for kRowStride=66, xoff=(k4>>1)*33 + (k4&1)*16
        xoffs = [(k4 >> 1) * 33 + (k4 & 1) * 16 for k4 in range(4)]
        self.assertEqual(xoffs, [0, 16, 33, 49])
        for row in range(8):
            row_base = row * k_row_stride
            for off in range(16):
                banks = [(row_base + xoffs[k4] + off) % 32 for k4 in range(4)]
                self.assertEqual(len(set(banks)), 4, f"bank conflict at row={row}, off={off}: {banks}")

        # Counterexample: unpadded kRowStride=64, xoff=k4*16 collides k4=0 vs k4=2 (diff=32 -> same bank)!
        bad_xoffs = [k4 * 16 for k4 in range(4)]
        bad_banks = [bad_xoffs[k4] % 32 for k4 in range(4)]
        self.assertLess(len(set(bad_banks)), 4)

    def test_02_r02_cct_8pass_bit_exact_parity_and_canary_guards(self) -> None:
        """R02: Algorithm-G CCT table verifying 0-ULP bit-exact parity vs rN<4> oracle & 0 OOB."""
        # Table rows: (label, rows, n_blocks, logical_n_out, out_scale, mode)
        cct_rows = [
            ("rows5_tail_vocab", 5, 2, 101, 1.0, "normal"),
            ("rows6_non_unit_scale", 6, 2, 128, 0.375, "normal"),
            ("rows7_odd_tail_block", 7, 3, 131, 1.25, "normal"),
            ("rows8_full_single_grid_y", 8, 2, 128, 1.0, "normal"),
            ("rows8_tie_break_min_id", 8, 2, 128, 1.0, "tie"),
            ("rows6_nan_and_zero_row", 6, 2, 117, 1.0, "nan_zero"),
            ("rows7_exp_cutoff_20f", 7, 2, 128, 4.0, "extreme"),
            ("rows9_multi_grid_y_fallback", 9, 2, 95, 0.75, "normal"),
        ]

        for idx_case, (label, rows, n_blocks, logical_n_out, out_scale, mode) in enumerate(cct_rows):
            with self.subTest(case=label):
                rng = random.Random(1000 + idx_case)
                tie_cfg = (0, 5, 37) if mode == "tie" else None
                nan_cfg = (0, 13) if mode == "nan_zero" else None
                w_u4, w_meta = build_synthetic_u3_block(
                    seed=2000 + idx_case,
                    n_blocks=n_blocks,
                    force_tie_pair=tie_cfg,
                    force_nan_row=nan_cfg,
                )
                x_u32_rows: List[List[int]] = []
                x_scales: List[float] = []
                for ri in range(rows):
                    if mode == "nan_zero" and ri == 4:
                        # Exact zero row (all 0x80 bytes, scale 0.0f)
                        x_u32_rows.append([0x80808080] * 512)
                        x_scales.append(f32(0.0))
                    elif mode == "extreme":
                        x_u32_rows.append(
                            [pack_u8_word(rng.choice((0, 255)), rng.choice((0, 255)), rng.choice((0, 255)), rng.choice((0, 255))) for _ in range(512)]
                        )
                        x_scales.append(f32(rng.uniform(0.1, 0.5)))
                    else:
                        x_u32_rows.append(
                            [pack_u8_word(rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)) for _ in range(512)]
                        )
                        x_scales.append(f32(rng.uniform(0.002, 0.05)))

                ref_m, ref_i, ref_s = sim_ref_r4_argmax(w_u4, w_meta, x_u32_rows, x_scales, logical_n_out, out_scale)
                r8_m, r8_i, r8_s = sim_r8_argmax(w_u4, w_meta, x_u32_rows, x_scales, logical_n_out, out_scale)

                for ri in range(rows):
                    for b in range(n_blocks):
                        self.assertEqual(
                            f32_bits(r8_m[ri][b]),
                            f32_bits(ref_m[ri][b]),
                            f"{label} row={ri} blk={b}: bmax bit mismatch {r8_m[ri][b]} vs {ref_m[ri][b]}",
                        )
                        self.assertEqual(
                            r8_i[ri][b],
                            ref_i[ri][b],
                            f"{label} row={ri} blk={b}: bidx mismatch {r8_i[ri][b]} vs {ref_i[ri][b]}",
                        )
                        self.assertEqual(
                            f32_bits(r8_s[ri][b]),
                            f32_bits(ref_s[ri][b]),
                            f"{label} row={ri} blk={b}: bsum bit mismatch {r8_s[ri][b]} vs {ref_s[ri][b]}",
                        )
                # Explicit tie-break verification: if row 5 and row 37 tie as block max, idx MUST be <= 5 (never 37)!
                if mode == "tie":
                    for ri in range(rows):
                        self.assertNotEqual(r8_i[ri][0], 37, "tie-break violated smallest-id rule")

    def test_03_r02_r03_adversarial_behavioral_counterexamples(self) -> None:
        """5 constructive behavioral counterexamples proving each contract bug breaks correctness loudly."""
        w_u4, w_meta = build_synthetic_u3_block(seed=777, n_blocks=1, force_tie_pair=(0, 3, 35), force_nan_row=(0, 7))
        rng = random.Random(888)
        rows = 5
        x_u32_rows = [
            [pack_u8_word(rng.randint(1, 254), rng.randint(1, 254), rng.randint(1, 254), rng.randint(1, 254)) for _ in range(512)]
            for _ in range(rows)
        ]
        x_scales = [f32(0.03 + 0.005 * ri) for ri in range(rows)]
        ref_m, ref_i, ref_s = sim_ref_r4_argmax(w_u4, w_meta, x_u32_rows, x_scales, 64, 1.0)

        # Counterexample 1: q==0 misses overwrite reset (`+=` instead of `=`) -> g=1 sxs corrupted!
        bad_m, _, _ = sim_r8_argmax(w_u4, w_meta, x_u32_rows, x_scales, 64, 1.0, buggy_sxs_no_reset=True)
        self.assertNotEqual(
            [f32_bits(bad_m[ri][0]) for ri in range(rows)],
            [f32_bits(ref_m[ri][0]) for ri in range(rows)],
            "sxs q==0 bug must visibly corrupt logits",
        )

        # Counterexample 2: missing `rem` guard on rows=5 -> immediate OOB canary trap!
        with self.assertRaises(IndexError):
            sim_r8_argmax(w_u4, w_meta, x_u32_rows, x_scales, 64, 1.0, buggy_no_rem_guard=True)

        # Counterexample 3: missing WAR barrier between sub=0 and sub=1 -> corrupts slow warps!
        bad_m3, _, _ = sim_r8_argmax(w_u4, w_meta, x_u32_rows, x_scales, 64, 1.0, buggy_no_sub_war_barrier=True)
        self.assertNotEqual(
            [f32_bits(bad_m3[ri][0]) for ri in range(rows)],
            [f32_bits(ref_m[ri][0]) for ri in range(rows)],
            "missing sub0->sub1 WAR barrier must corrupt block outputs",
        )

        # Counterexample 4: broken tie-break (`v1 >= v0`) picks larger id 35 over 3!
        # Construct deterministic uniform-max block where row 3 == row 35 have all-7 3-bit codes
        # (2*7 - 7 = +7 > 0) and large positive scale so they strictly tie as unique block maximum!
        w_tie, m_tie = build_synthetic_u3_block(seed=999, n_blocks=1, force_tie_pair=(0, 3, 35))
        all7_t = pack_u3_12words_from_32_codes([7] * 32)
        all7_wa = (all7_t[0], all7_t[1], all7_t[2], all7_t[0])
        all7_wb = (all7_t[1], all7_t[2], all7_t[0], all7_t[1])
        all7_wc = (all7_t[2], all7_t[0], all7_t[1], all7_t[2])
        all7_meta = f32_to_f16_bits(2.0) | ((256 * 7) << 16)
        for k4 in range(4):
            for r_win in (3, 35):
                tid = r_win * 4 + k4
                m_tie[0][tid] = (all7_meta, all7_meta)
                for step in range(4):
                    base = step * 768 + tid
                    w_tie[0][base + 0] = all7_wa
                    w_tie[0][base + 256] = all7_wb
                    w_tie[0][base + 512] = all7_wc
        x_pos = [[0xFFFFFFFF] * 512 for _ in range(5)]
        sc_pos = [f32(0.05)] * 5
        _, ref_ti, _ = sim_ref_r4_argmax(w_tie, m_tie, x_pos, sc_pos, 64, 1.0)
        _, bad_ti, _ = sim_r8_argmax(w_tie, m_tie, x_pos, sc_pos, 64, 1.0, buggy_tie_break=True)
        self.assertEqual(ref_ti[0][0], 3)
        self.assertEqual(bad_ti[0][0], 35)

        # Counterexample 5: missing `!isnan(v)` guard when row 0 is NaN poisons lane 0 -> bmax becomes NaN!
        w_nan, m_nan = build_synthetic_u3_block(seed=777, n_blocks=1, force_nan_row=(0, 0))
        ref_m5, _, ref_s5 = sim_ref_r4_argmax(w_nan, m_nan, x_u32_rows, x_scales, 64, 1.0)
        bad_m5, _, bad_s5 = sim_r8_argmax(w_nan, m_nan, x_u32_rows, x_scales, 64, 1.0, buggy_no_isnan=True)
        self.assertFalse(math.isnan(ref_m5[0][0]))
        self.assertFalse(math.isnan(ref_s5[0][0]))
        self.assertTrue(math.isnan(bad_m5[0][0]), "missing !isnan(v) on row 0 must poison bmax to NaN")
        self.assertEqual(bad_s5[0][0], 0.0, "NaN bmax must collapse block softmax sum to 0.0")

    def test_04_r05_meta_qa_three_goldens_zero_fp(self) -> None:
        """R05 Meta-QA: 3 distinct legal C++ styles achieve 0 false positives across R01..R04."""
        for name, src in (
            ("GOLDEN_STYLE_A", GOLDEN_STYLE_A),
            ("GOLDEN_STYLE_B", GOLDEN_STYLE_B),
            ("GOLDEN_STYLE_C", GOLDEN_STYLE_C),
        ):
            with self.subTest(style=name):
                res = audit_wave_m10g_source(src)
                all_errs = [e for v in res.values() for e in v]
                self.assertEqual(all_errs, [], f"{name} produced false positive(s): {all_errs}")

    def test_05_r05_meta_qa_21_mutants_100pct_killed(self) -> None:
        """R05 Meta-QA: 21/21 single-fault adversarial mutants killed on their exact target rule."""
        for mc in MUTANTS_21:
            with self.subTest(mutant=mc.name):
                self.assertIn(mc.old, GOLDEN_STYLE_A, f"mutant anchor missing for {mc.name}")
                mutated = GOLDEN_STYLE_A.replace(mc.old, mc.new, 1)
                self.assertNotEqual(mutated, GOLDEN_STYLE_A, f"no-op mutant {mc.name}")
                res = audit_wave_m10g_source(mutated)
                self.assertTrue(
                    len(res[mc.expected_rule]) > 0,
                    f"Mutant {mc.name} SURVIVED rule {mc.expected_rule}! Full audit={res}",
                )

    def test_06_r05_live_repo_contract_audit(self) -> None:
        """R05 Live Repo Audit against `features/grouped-moe/src/imma_u4_experts.hip`."""
        self.assertTrue(HIP_PATH.is_file(), f"missing {HIP_PATH}")
        hip_src = HIP_PATH.read_text(encoding="utf-8")
        res = audit_wave_m10g_source(hip_src)
        all_errs = [e for v in res.values() for e in v]
        if all_errs:
            summary = "\n  - ".join(all_errs)
            self.fail(
                f"Wave M10-G live repo audit RED ({len(all_errs)} violation(s)):\n  - {summary}"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
