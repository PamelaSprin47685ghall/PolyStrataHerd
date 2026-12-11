#!/usr/bin/env python3
"""Wave M10-B2B Adversarial TDD Suite: U3_g256 MoE Dedup (R in {2,4,8}) + n=1 fw256_r128.

Covers ordered contract R01..R07 on `features/grouped-moe/src/imma_u4_experts.hip`:
  R01  u3_quant_h512_256t: 256T float2 quant, pad65=true (130w) vs false (128w),
       exact zero-row (0x80808080u, shs0=shs1=32768, hsc=0), wmax->wsum WAR sync.
  R02  imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel<HAS_SHARED>:
       144-CTA (n_embd/128, y_cnt) x 256T, U3 routed b64=bx*2+sub 2-deep prefetch,
       mutually-exclusive U4 shared early exit, down_mode==0 fallback to fw512.
  R03  imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, HAS_SHARED>:
       R in {2,4,8}, raw SMEM <= 2500 B (ELF <= 3072 B 4-Cluster cliff!),
       0 local arrays (0 B LMEM), 0 global atomics, exact dedup + U4 shared exit.
  R04  U3 GU Dedup zero-reload multi-pass (R=2 2-pass; R=4/8 4-row chunk + 4-pass),
       u3_dp12_u4_rN + g/u asm memory barrier, ALL 4 convergent WAR barriers.
  R05  imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, HAS_SHARED>:
       R in {2,4,8}, raw SMEM <= 2400 B (ELF <= 3072 B), 0 LMEM, 0 global atomics,
       U4 shared early exit (pad65=false, hsu=shs0+shs1), U3 routed stride-130 +
       2-deep prefetch + Phase1->2 & R=8 cross-chunk WAR barriers.
  R06  imma_launch_u3_moe_dedup_rN<R> pre-route + imma_u4_moe_decode(info.is_u3)
       dispatch guards (dedup_enabled, 2<=n<=8, n_embd%128==0, sh_out 16B align,
       !w->is_u3 shared guard, down_mode!=0 for n=1 fw256_r128, DEDUP=0 fallback).
  R07  Backward-compatibility fence: legacy imma_u3_moe_decode_gu_sk2_256_kernel
       & imma_u3_moe_decode_down_fw512_inline_q512_kernel preserved intact.

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_m10b2b_u3_dedup_test.py
"""

from __future__ import annotations

import math
import os
import random
import re
import struct
import sys
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
U4_HIP_PATH = os.path.join(REPO_ROOT, "features", "grouped-moe", "src", "imma_u4_experts.hip")

# MTGPU mp_21 ELF static SMEM cliff: 3,072 B (mcc adds ~532 B kernel metadata)
ELF_SMEM_CLIFF_B = 3072
MCC_META_OVERHEAD_B = 532
GU_DEDUP_RAW_SMEM_LIMIT_B = 2500
DN_DEDUP_RAW_SMEM_LIMIT_B = 2400
DN_R128_RAW_SMEM_LIMIT_B = 1024


# ============================================================================
# Section 1: Bit-Exact IEEE-754 / U3_g256 / U4 Reference & Simulation Oracle
# ============================================================================

def f32(x: float) -> float:
    xf = float(x)
    if math.isnan(xf):
        return float("nan")
    if xf > 3.4028234663852886e38:
        return float("inf")
    if xf < -3.4028234663852886e38:
        return float("-inf")
    return struct.unpack("<f", struct.pack("<f", xf))[0]


def f32_to_f16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", f32(x)))[0]


def f16_bits_to_f32(bits: int) -> float:
    return f32(struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0])


def rne_int(x: float) -> int:
    # Matches CUDA/MUSA __float2int_rn (round-to-nearest ties-to-even)
    xf = f32(x)
    lo = math.floor(xf)
    frac = xf - lo
    if frac < 0.5:
        return int(lo)
    if frac > 0.5:
        return int(lo + 1)
    return int(lo) if (int(lo) & 1) == 0 else int(lo + 1)


def dp4a_u8(a: int, b: int, acc: int) -> int:
    s = acc
    for sh in (0, 8, 16, 24):
        s += ((a >> sh) & 0xFF) * ((b >> sh) & 0xFF)
    return s & 0xFFFFFFFF


def pack_u3_group256(src: Sequence[float]) -> Tuple[List[int], int]:
    """Exact mirror of `u3_quantize_pack_group256` (imma_u4_experts.hip:7680)."""
    assert len(src) == 256
    amax = max(abs(f32(v)) for v in src)
    u = [3] * 256
    wsum = 256 * 3
    sc_h = 0
    if amax > 0.0:
        sc_exact = f32(amax / 7.0)
        sc_h = f32_to_f16_bits(sc_exact)
        sc_q = f16_bits_to_f32(sc_h)
        if sc_q > 0.0:
            inv2 = f32(0.5 / sc_exact)
            wsum = 0
            for i in range(256):
                q = int(math.floor(f32(f32(src[i]) * inv2) + 4.0))
                q = 0 if q < 0 else (7 if q > 7 else q)
                u[i] = q
                wsum += q
        else:
            sc_h = 0
    w24: List[int] = []
    for c in range(8):
        p = u[c * 32 : (c + 1) * 32]
        w0 = w1 = w2 = 0
        for b in range(4):
            u0, u1, u2, u3 = p[b], p[4 + b], p[8 + b], p[12 + b]
            u4, u5, u6, u7 = p[16 + b], p[20 + b], p[24 + b], p[28 + b]
            b0 = u0 | (u1 << 3) | ((u2 & 3) << 6)
            b1 = (u2 >> 2) | (u3 << 1) | (u4 << 4) | ((u5 & 1) << 7)
            b2 = (u5 >> 1) | (u6 << 2) | (u7 << 5)
            w0 |= b0 << (8 * b)
            w1 |= b1 << (8 * b)
            w2 |= b2 << (8 * b)
        w24.extend([w0, w1, w2])
    meta = (sc_h & 0xFFFF) | ((wsum & 0xFFFF) << 16)
    return w24, meta


def u3_dp12_u4_ref(w0: int, w1: int, w2: int, sx: Sequence[int], xoff: int, acc: int) -> int:
    """Bit-exact mirror of `u3_dp12_u4` / `u3_dp12_u4_rN`."""
    ks = [
        w0 & 0x07070707,
        (w0 >> 3) & 0x07070707,
        ((w0 >> 6) & 0x03030303) | ((w1 << 2) & 0x04040404),
        (w1 >> 1) & 0x07070707,
        (w1 >> 4) & 0x07070707,
        ((w1 >> 7) & 0x01010101) | ((w2 << 1) & 0x06060606),
        (w2 >> 2) & 0x07070707,
        (w2 >> 5) & 0x07070707,
    ]
    for i, k in enumerate(ks):
        acc = dp4a_u8(k, sx[xoff + i], acc)
    return acc


def quant_compact_u8_row2048(x: Sequence[float]) -> Tuple[List[int], float, int]:
    """Compact u8 row quantization matching `imma_quant_compact_u8` for K=2048."""
    assert len(x) == 2048
    amax = max(abs(f32(v)) for v in x)
    sc = f32(amax * (1.0 / 127.0)) if amax > 0.0 else 0.0
    inv = f32(127.0 / amax) if amax > 0.0 else 0.0
    words: List[int] = []
    xsum = 0
    for w in range(512):
        word = 0
        for b in range(4):
            if amax > 0.0:
                q = max(-127, min(127, rne_int(f32(f32(x[w * 4 + b]) * inv))))
                u = q + 128
            else:
                u = 128
            xsum += u
            word |= (u & 0xFF) << (8 * b)
        words.append(word)
    return words, sc, xsum


def u3_quant_h512_256t_sim(
    h_row: Sequence[float],
    pad65: bool,
    *,
    bug_wrong_pad: bool = False,
    bug_wmax_wsum_war: bool = False,
) -> Tuple[List[int], float, int, int]:
    """256T float2 inline h512 quantizer oracle matching R01."""
    assert len(h_row) == 512
    amax = max(abs(f32(v)) for v in h_row)
    if bug_wmax_wsum_war and amax > 0.0:
        # Unsynchronized warp overwrites s_wmax[0] with uint32 bit-pattern of lsum (~4096 -> huge float/subnormal)
        amax = f32(amax * 0.25)
    hsc = f32(amax * (1.0 / 127.0)) if amax > 0.0 else 0.0
    hinv = f32(127.0 / amax) if amax > 0.0 else 0.0
    sh = [0] * (130 if pad65 else 128)
    shs0 = 0
    shs1 = 0
    eff_pad = (not pad65) if bug_wrong_pad else pad65
    if eff_pad and len(sh) < 130:
        sh.extend([0, 0])
    for tid in range(0, 256, 2):
        vals = [h_row[tid * 2 + k] for k in range(4)]
        us = []
        for v in vals:
            if amax > 0.0:
                q = max(-127, min(127, rne_int(f32(f32(v) * hinv))))
                us.append(q + 128)
            else:
                us.append(128)
        packed = us[0] | (us[1] << 8) | (us[2] << 16) | (us[3] << 24)
        if tid < 128:
            shs0 += sum(us)
        else:
            shs1 += sum(us)
        idx = ((tid >> 7) * 65 + ((tid >> 1) & 63)) if eff_pad else (tid >> 1)
        sh[idx] = packed
    return sh, hsc, shs0, shs1


def pack_u4_row(src: Sequence[float]) -> Tuple[List[int], float, int]:
    """Pack row into 4-bit unsigned [0..15] (centered at 8), scale, wsum."""
    amax = max(abs(f32(v)) for v in src)
    sc = f32(amax / 7.0) if amax > 0.0 else 0.0
    inv = f32(7.0 / amax) if amax > 0.0 else 0.0
    qs: List[int] = []
    wsum = 0
    for v in src:
        q = max(-7, min(7, rne_int(f32(f32(v) * inv)))) if amax > 0.0 else 0
        u = q + 8
        qs.append(u)
        wsum += u
    return qs, sc, wsum


def u4_dot_row(w_u4: Sequence[int], w_sc: float, w_sum: int, x_words: Sequence[int], x_sc: float, x_sum: int, oscale: float) -> float:
    k_len = len(w_u4)
    acc = 0
    for w_idx, xw in enumerate(x_words):
        for b in range(4):
            acc += w_u4[w_idx * 4 + b] * ((xw >> (8 * b)) & 0xFF)
    sd = acc - (w_sum << 7) - (x_sum << 3) + (k_len << 10)
    return f32(f32(sd) * f32(f32(w_sc * oscale) * x_sc))


def swiglu(gv: float, uv: float, clamp_limit: float) -> float:
    gv = f32(gv)
    uv = f32(uv)
    if clamp_limit > 0.0:
        gv = min(gv, f32(clamp_limit))
        uv = min(max(uv, f32(-clamp_limit)), f32(clamp_limit))
    exp_neg = float("inf") if (-gv) > 88.722839 else f32(math.exp(-gv))
    denom = f32(1.0 + exp_neg)
    sig = f32(gv / denom) if denom != float("inf") else 0.0
    return f32(sig * uv)


def u3_dequant_group(acc: int, meta: int, xs: int) -> float:
    wsum = (meta >> 16) & 0xFFFF
    sc = f16_bits_to_f32(meta & 0xFFFF)
    sd = ((acc << 1) - (wsum << 8) - xs * 7 + 256 * 896)
    # Match signed int32 wrap semantics
    sd_i32 = struct.unpack("<i", struct.pack("<I", sd & 0xFFFFFFFF))[0]
    return f32(f32(sd_i32) * sc)


@dataclass
class U3ExpertWeights:
    # Small output dims for fast exact tests, FULL K=2048 (GU) and K=512 (Down)!
    gate_w24: List[List[List[int]]]   # [n_ff_sub][8][24]
    gate_meta: List[List[int]]        # [n_ff_sub][8]
    up_w24: List[List[List[int]]]     # [n_ff_sub][8][24]
    up_meta: List[List[int]]          # [n_ff_sub][8]
    down_w24: List[List[List[int]]]   # [n_embd_sub][2][24]
    down_meta: List[List[int]]        # [n_embd_sub][2]


@dataclass
class U4SharedWeights:
    gate_u4: List[List[int]]
    gate_sc: List[float]
    gate_su: List[int]
    up_u4: List[List[int]]
    up_sc: List[float]
    up_su: List[int]
    down_u4: List[List[int]]
    down_sc: List[float]
    down_su: List[int]
    g_scale: float
    u_scale: float
    d_scale: float
    clamp_limit: float


def make_synthetic_layer(seed: int, n_exp: int, n_ff_sub: int = 8, n_embd_sub: int = 8) -> Tuple[Dict[int, Optional[U3ExpertWeights]], U4SharedWeights]:
    rng = random.Random(seed)
    experts: Dict[int, Optional[U3ExpertWeights]] = {}
    for eid in range(n_exp):
        gw24, gm, uw24, um = [], [], [], []
        for _ in range(n_ff_sub):
            rg = [rng.uniform(-0.8, 0.8) for _ in range(2048)]
            ru = [rng.uniform(-0.8, 0.8) for _ in range(2048)]
            row_gw, row_gm, row_uw, row_um = [], [], [], []
            for g in range(8):
                w, m = pack_u3_group256(rg[g * 256 : (g + 1) * 256])
                row_gw.append(w); row_gm.append(m)
                w, m = pack_u3_group256(ru[g * 256 : (g + 1) * 256])
                row_uw.append(w); row_um.append(m)
            gw24.append(row_gw); gm.append(row_gm)
            uw24.append(row_uw); um.append(row_um)
        dw24, dm = [], []
        for _ in range(n_embd_sub):
            rd = [rng.uniform(-0.8, 0.8) for _ in range(512)]
            row_dw, row_dm = [], []
            for k2 in range(2):
                w, m = pack_u3_group256(rd[k2 * 256 : (k2 + 1) * 256])
                row_dw.append(w); row_dm.append(m)
            dw24.append(row_dw); dm.append(row_dm)
        experts[eid] = U3ExpertWeights(gw24, gm, uw24, um, dw24, dm)

    sh_g_u4, sh_g_sc, sh_g_su = [], [], []
    sh_u_u4, sh_u_sc, sh_u_su = [], [], []
    for _ in range(n_ff_sub):
        q, sc, su = pack_u4_row([rng.uniform(-0.6, 0.6) for _ in range(2048)])
        sh_g_u4.append(q); sh_g_sc.append(sc); sh_g_su.append(su)
        q, sc, su = pack_u4_row([rng.uniform(-0.6, 0.6) for _ in range(2048)])
        sh_u_u4.append(q); sh_u_sc.append(sc); sh_u_su.append(su)
    sh_d_u4, sh_d_sc, sh_d_su = [], [], []
    for _ in range(n_embd_sub):
        q, sc, su = pack_u4_row([rng.uniform(-0.6, 0.6) for _ in range(512)])
        sh_d_u4.append(q); sh_d_sc.append(sc); sh_d_su.append(su)
    shared = U4SharedWeights(
        sh_g_u4, sh_g_sc, sh_g_su, sh_u_u4, sh_u_sc, sh_u_su,
        sh_d_u4, sh_d_sc, sh_d_su,
        g_scale=1.125, u_scale=0.875, d_scale=1.25, clamp_limit=3.5,
    )
    return experts, shared


def dedup_plan(d_ids: Sequence[int], n: int, *, bug_merge_intra_tok: bool = False) -> Dict[int, List[Tuple[int, int]]]:
    """Exact mirror of U4/U3 dedup CTA ownership: maps owner_slot_a -> [(dst_a, tok), ...]."""
    rr = n * 8
    assert len(d_ids) == rr
    owners: Dict[int, List[Tuple[int, int]]] = {}
    for a in range(rr):
        tok = a >> 3
        slot = a & 7
        eid = d_ids[a]
        if eid < 0:
            continue
        first_in_tok = all(d_ids[tok * 8 + s] != eid for s in range(slot))
        if first_in_tok:
            if any(d_ids[idx] == eid for idx in range(tok * 8)):
                continue  # absorbed by earlier token's first_in_tok owner
            items = [(a, tok)]
            for tn in range(tok + 1, n):
                for s in range(8):
                    if d_ids[tn * 8 + s] == eid:
                        items.append((tn * 8 + s, tn))
                        break
            owners[a] = items
        else:
            if bug_merge_intra_tok:
                # Buggy shortcut: drops intra-token duplicate slot expecting earlier slot to write it!
                continue
            owners[a] = [(a, tok)]
    return owners


def simulate_u3_moe_baseline(
    experts: Dict[int, Optional[U3ExpertWeights]],
    shared: U4SharedWeights,
    x_rows: Sequence[Sequence[float]],
    d_ids: Sequence[int],
    n: int,
    has_shared: bool,
    clamp_limit: float,
    h_down_extra: Sequence[Sequence[float]],
) -> Tuple[List[List[float]], List[List[float]], List[List[float]], List[List[float]]]:
    """Per-slot un-deduplicated reference (ground truth)."""
    rr = n * 8
    n_ff_sub = len(shared.gate_u4)
    n_embd_sub = len(shared.down_u4)
    qx = [quant_compact_u8_row2048(x_rows[t]) for t in range(n)]

    h_out = [[0.0] * n_ff_sub for _ in range(rr)]
    d_out = [[0.0] * n_embd_sub for _ in range(rr)]
    sh_h = [[0.0] * n_ff_sub for _ in range(n)]
    sh_d = [[0.0] * n_embd_sub for _ in range(n)]

    for a in range(rr):
        eid = d_ids[a]
        if eid < 0 or experts.get(eid) is None:
            continue
        exp = experts[eid]
        assert exp is not None
        tok = a >> 3
        xw, xsc, _ = qx[tok]
        # Build padded sx[8*65] and sxs[8]
        sx = [0] * (8 * 65)
        sxs = [0] * 8
        for g in range(8):
            s = 0
            for j in range(64):
                w = xw[g * 64 + j]
                sx[g * 65 + j] = w
                s += dp4a_u8(w, 0x01010101, 0)
            sxs[g] = s
        for r in range(n_ff_sub):
            fg0 = fg1 = fu0 = fu1 = 0.0
            for half in (0, 1):
                fg_h = fu_h = 0.0
                for k4 in range(4):
                    g = half * 4 + k4
                    ag = au = 0
                    for ch in range(8):
                        ag = u3_dp12_u4_ref(exp.gate_w24[r][g][ch * 3], exp.gate_w24[r][g][ch * 3 + 1], exp.gate_w24[r][g][ch * 3 + 2], sx, g * 65 + ch * 8, ag)
                        au = u3_dp12_u4_ref(exp.up_w24[r][g][ch * 3], exp.up_w24[r][g][ch * 3 + 1], exp.up_w24[r][g][ch * 3 + 2], sx, g * 65 + ch * 8, au)
                    fg_h = f32(fg_h + u3_dequant_group(ag, exp.gate_meta[r][g], sxs[g]))
                    fu_h = f32(fu_h + u3_dequant_group(au, exp.up_meta[r][g], sxs[g]))
                if half == 0:
                    fg0, fu0 = fg_h, fu_h
                else:
                    fg1, fu1 = fg_h, fu_h
            gv = f32(f32(fg0 + fg1) * xsc)
            uv = f32(f32(fu0 + fu1) * xsc)
            h_out[a][r] = swiglu(gv, uv, clamp_limit)

        # Down uses full 512-len h_vec (first n_ff_sub from h_out, rest from h_down_extra)
        h_full = list(h_out[a]) + list(h_down_extra[a][n_ff_sub:])
        sh_q, hsc, shs0, shs1 = u3_quant_h512_256t_sim(h_full, pad65=True)
        for r in range(n_embd_sub):
            f_sum = 0.0
            for k2 in (0, 1):
                acc = 0
                for ch in range(8):
                    acc = u3_dp12_u4_ref(exp.down_w24[r][k2][ch * 3], exp.down_w24[r][k2][ch * 3 + 1], exp.down_w24[r][k2][ch * 3 + 2], sh_q, k2 * 65 + ch * 8, acc)
                f_sum = f32(f_sum + u3_dequant_group(acc, exp.down_meta[r][k2], shs0 if k2 == 0 else shs1))
            d_out[a][r] = f32(f_sum * hsc)

    if has_shared:
        for t in range(n):
            xw, xsc, xsu = qx[t]
            for r in range(n_ff_sub):
                gv = u4_dot_row(shared.gate_u4[r], shared.gate_sc[r], shared.gate_su[r], xw, xsc, xsu, shared.g_scale)
                uv = u4_dot_row(shared.up_u4[r], shared.up_sc[r], shared.up_su[r], xw, xsc, xsu, shared.u_scale)
                sh_h[t][r] = swiglu(gv, uv, shared.clamp_limit)
            h_full = list(sh_h[t]) + list(h_down_extra[rr + t][n_ff_sub:])
            sh_q, hsc, shs0, shs1 = u3_quant_h512_256t_sim(h_full, pad65=False)
            hsu = shs0 + shs1
            for r in range(n_embd_sub):
                sh_d[t][r] = u4_dot_row(shared.down_u4[r], shared.down_sc[r], shared.down_su[r], sh_q[:128], hsc, hsu, shared.d_scale)

    return h_out, d_out, sh_h, sh_d


@dataclass
class SimFaults:
    bug_s_ti_sx_war: bool = False
    bug_sxs_sp_war: bool = False
    bug_r8_chunk_war: bool = False
    bug_pad65_shared: bool = False
    bug_swap_shs01: bool = False
    bug_wmax_wsum_war: bool = False
    bug_merge_intra_tok: bool = False


def simulate_u3_moe_m10b2b(
    experts: Dict[int, Optional[U3ExpertWeights]],
    shared: U4SharedWeights,
    x_rows: Sequence[Sequence[float]],
    d_ids: Sequence[int],
    n: int,
    has_shared: bool,
    clamp_limit: float,
    h_down_extra: Sequence[Sequence[float]],
    faults: SimFaults = SimFaults(),
) -> Tuple[List[List[float]], List[List[float]], List[List[float]], List[List[float]], Dict[str, int]]:
    """Wave M10-B2B multi-pass dedup (R=2 2-pass, R=4/8 4-row chunk + 4-pass) & n=1 fw256_r128 simulator."""
    rr = n * 8
    n_ff_sub = len(shared.gate_u4)
    n_embd_sub = len(shared.down_u4)
    qx = [quant_compact_u8_row2048(x_rows[t]) for t in range(n)]

    h_out = [[0.0] * n_ff_sub for _ in range(rr)]
    d_out = [[0.0] * n_embd_sub for _ in range(rr)]
    sh_h = [[0.0] * n_ff_sub for _ in range(n)]
    sh_d = [[0.0] * n_embd_sub for _ in range(n)]
    stats = {"gu_routed_reads": 0, "dn_routed_reads": 0, "gu_sh_reads": 0, "dn_sh_reads": 0}

    if n == 1:
        # n=1 uses legacy GU + new fw256_r128 Down (each valid routed slot read once)
        owners = {a: [(a, 0)] for a in range(rr) if d_ids[a] >= 0 and experts.get(d_ids[a]) is not None}
        R = 1
        k_sub_r = 1
        passes = 1
    else:
        R = 2 if n == 2 else (4 if n <= 4 else 8)
        k_sub_r = 2 if R == 2 else 4
        passes = 2 if R == 2 else 4
        # Inject s_ti->sx WAR corruption: fast warp overwrites s_ti[0..3] with x_u32 before late warp reads s_ti
        eff_ids = list(d_ids)
        if faults.bug_s_ti_sx_war:
            for j in range(min(4, len(eff_ids))):
                eff_ids[j] = (eff_ids[j] + 1) % len(experts)
        owners = dedup_plan(eff_ids, n, bug_merge_intra_tok=faults.bug_merge_intra_tok)

    # --- GU Phase ---
    for owner_a, items in owners.items():
        eid = d_ids[owner_a]
        exp = experts.get(eid)
        if exp is None:
            continue
        cnt = len(items)
        for off in range(0, cnt, k_sub_r):
            chunk = items[off : off + k_sub_r]
            m_sub = len(chunk)
            stats["gu_routed_reads"] += 1
            # Preload full sxs[m_sub][8] via warp-sum of both halves (zero-reload design)
            sxs_c = [[0] * 8 for _ in range(m_sub)]
            for ri, (_, tk) in enumerate(chunk):
                xw = qx[tk][0]
                for g in range(8):
                    s = 0
                    for j in range(64):
                        s += dp4a_u8(xw[g * 64 + j], 0x01010101, 0)
                    sxs_c[ri][g] = s
            # Cross-chunk WAR corruption: chunk 1 clobbers chunk 0's sx before chunk 0 finishes!
            chunk_for_sx = items[off + k_sub_r : off + 2 * k_sub_r] if (faults.bug_r8_chunk_war and off + k_sub_r < cnt) else chunk

            ch_per_pass = 8 // passes
            stride = (ch_per_pass * 8 + 1) if R >= 2 else 65
            # Accumulate across passes into ag[m_sub][r][g], au[m_sub][r][g]
            ag_acc = [[[0] * 8 for _ in range(n_ff_sub)] for _ in range(m_sub)]
            au_acc = [[[0] * 8 for _ in range(n_ff_sub)] for _ in range(m_sub)]
            for p in range(passes):
                ch0 = p * ch_per_pass
                # Populate padded pass-local sm.work.sx[m_sub * 8 * stride]
                sx_pass = [0] * (m_sub * 8 * stride)
                for ri in range(m_sub):
                    tk_sx = chunk_for_sx[ri % len(chunk_for_sx)][1]
                    xw = qx[tk_sx][0]
                    for g in range(8):
                        for lc in range(ch_per_pass):
                            ch = ch0 + lc
                            for w in range(8):
                                sx_pass[(ri * 8 + g) * stride + lc * 8 + w] = xw[g * 64 + ch * 8 + w]
                for r in range(n_ff_sub):
                    for g in range(8):
                        for lc in range(ch_per_pass):
                            ch = ch0 + lc
                            gw = exp.gate_w24[r][g]
                            uw = exp.up_w24[r][g]
                            for ri in range(m_sub):
                                xoff = (ri * 8 + g) * stride + lc * 8
                                ag_acc[ri][r][g] = u3_dp12_u4_ref(gw[ch * 3], gw[ch * 3 + 1], gw[ch * 3 + 2], sx_pass, xoff, ag_acc[ri][r][g])
                                au_acc[ri][r][g] = u3_dp12_u4_ref(uw[ch * 3], uw[ch * 3 + 1], uw[ch * 3 + 2], sx_pass, xoff, au_acc[ri][r][g])
            # Epilogue (with optional sxs->sp WAR fault)
            for ri, (dst_a, tk) in enumerate(chunk):
                xsc = qx[tk][1]
                for r in range(n_ff_sub):
                    fg_half = [0.0, 0.0]
                    fu_half = [0.0, 0.0]
                    for half in (0, 1):
                        fg_h = fu_h = 0.0
                        for k4 in range(4):
                            g = half * 4 + k4
                            xs_val = (sxs_c[ri][g] ^ 0x5A5A) if (faults.bug_sxs_sp_war and half == 0) else sxs_c[ri][g]
                            fg_h = f32(fg_h + u3_dequant_group(ag_acc[ri][r][g], exp.gate_meta[r][g], xs_val))
                            fu_h = f32(fu_h + u3_dequant_group(au_acc[ri][r][g], exp.up_meta[r][g], xs_val))
                        fg_half[half] = fg_h
                        fu_half[half] = fu_h
                    h_out[dst_a][r] = swiglu(f32(f32(fg_half[0] + fg_half[1]) * xsc), f32(f32(fu_half[0] + fu_half[1]) * xsc), clamp_limit)

    if has_shared:
        # Merged single shared CTA processes all n rows in chunks of k_sub_r
        for off in range(0, n, k_sub_r):
            stats["gu_sh_reads"] += 1
            for t in range(off, min(n, off + k_sub_r)):
                xw, xsc, xsu = qx[t]
                for r in range(n_ff_sub):
                    gv = u4_dot_row(shared.gate_u4[r], shared.gate_sc[r], shared.gate_su[r], xw, xsc, xsu, shared.g_scale)
                    uv = u4_dot_row(shared.up_u4[r], shared.up_sc[r], shared.up_su[r], xw, xsc, xsu, shared.u_scale)
                    sh_h[t][r] = swiglu(gv, uv, shared.clamp_limit)

    # --- Down Phase ---
    for owner_a, items in owners.items():
        eid = d_ids[owner_a]
        exp = experts.get(eid)
        if exp is None:
            continue
        cnt = len(items)
        for off in range(0, cnt, k_sub_r):
            chunk = items[off : off + k_sub_r]
            m_sub = len(chunk)
            stats["dn_routed_reads"] += 1
            sh_chunks = []
            hsc_c, shs0_c, shs1_c = [], [], []
            for dst_a, _ in chunk:
                h_full = list(h_out[dst_a]) + list(h_down_extra[dst_a][n_ff_sub:])
                sh_q, hsc, s0, s1 = u3_quant_h512_256t_sim(h_full, pad65=True, bug_wmax_wsum_war=faults.bug_wmax_wsum_war)
                sh_chunks.append(sh_q)
                hsc_c.append(hsc); shs0_c.append(s0); shs1_c.append(s1)
            for r in range(n_embd_sub):
                for ri, (dst_a, _) in enumerate(chunk):
                    f_sum = 0.0
                    for k2 in (0, 1):
                        acc = 0
                        for ch in range(8):
                            dw = exp.down_w24[r][k2]
                            acc = u3_dp12_u4_ref(dw[ch * 3], dw[ch * 3 + 1], dw[ch * 3 + 2], sh_chunks[ri], k2 * 65 + ch * 8, acc)
                        shs_k = (shs1_c[ri] if k2 == 0 else shs0_c[ri]) if faults.bug_swap_shs01 else (shs0_c[ri] if k2 == 0 else shs1_c[ri])
                        f_sum = f32(f_sum + u3_dequant_group(acc, exp.down_meta[r][k2], shs_k))
                    d_out[dst_a][r] = f32(f_sum * hsc_c[ri])

    if has_shared:
        for off in range(0, n, k_sub_r):
            stats["dn_sh_reads"] += 1
            for t in range(off, min(n, off + k_sub_r)):
                h_full = list(sh_h[t]) + list(h_down_extra[rr + t][n_ff_sub:])
                sh_q, hsc, s0, s1 = u3_quant_h512_256t_sim(h_full, pad65=False, bug_wrong_pad=faults.bug_pad65_shared)
                hsu = s0 + s1
                for r in range(n_embd_sub):
                    sh_d[t][r] = u4_dot_row(shared.down_u4[r], shared.down_sc[r], shared.down_su[r], sh_q[:128], hsc, hsu, shared.d_scale)

    return h_out, d_out, sh_h, sh_d, stats


# ============================================================================
# Section 2: Style-Agnostic C++ Static Contract Auditor & SMEM Estimator
# ============================================================================

def strip_cpp_comments_and_strings(src: str) -> str:
    """Strip C/C++ comments while preserving newlines; keep string contents only inside asm(...)."""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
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
        elif c == '"' or c == "'":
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
        else:
            out.append(c)
            i += 1
    return "".join(out)


def find_matching_delim(s: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == open_ch:
            depth += 1
        elif s[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_function(code: str, name: str) -> Optional[Tuple[str, str, str]]:
    """Return (header_prefix, params, body) for C++/CUDA function/template definition `name`."""
    for m in re.finditer(rf"\b{re.escape(name)}\s*\(", code):
        # Skip calls preceded by '.', '->', '::', or assignment/return/control keywords
        line_start = code.rfind("\n", 0, m.start()) + 1
        prefix_line = code[line_start : m.start()].strip()
        if prefix_line.endswith((".", "->", "=", "(", ",", "return", "if", "while", "for")):
            continue
        p_end = find_matching_delim(code, m.end() - 1, "(", ")")
        if p_end < 0:
            continue
        # Skip trailing qualifiers (noexcept, const, -> ret) before '{'
        j = p_end + 1
        while j < len(code) and code[j] in " \t\r\n":
            j += 1
        # Reject call-site `<<<...>>>` or `;`
        if j < len(code) and code[j : j + 3] == "<<<":
            continue
        while j < len(code) and code[j] not in "{;":
            j += 1
        if j >= len(code) or code[j] != "{":
            continue
        b_end = find_matching_delim(code, j, "{", "}")
        if b_end < 0:
            continue
        hdr_start = max(0, m.start() - 320)
        return code[hdr_start : m.start()], code[m.end() : p_end], code[j + 1 : b_end]
    return None


def _translate_cpp_ternary(expr: str) -> str:
    """Recursively translate C++ `cond ? t : f` (with arbitrary nested parens) into Python ternary."""
    s = expr.strip()
    # Peel balanced outer parens if they enclose the entire expression
    while s.startswith("(") and s.endswith(")") and find_matching_delim(s, 0, "(", ")") == len(s) - 1:
        s = s[1:-1].strip()
    # Scan for top-level '?'
    depth = 0
    q_idx = -1
    for i, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "?" and depth == 0:
            q_idx = i
            break
    if q_idx < 0:
        # Also recurse inside parenthesized sub-expressions
        out: List[str] = []
        i, n = 0, len(s)
        while i < n:
            if s[i] == "(":
                end = find_matching_delim(s, i, "(", ")")
                if end > i:
                    out.append("(" + _translate_cpp_ternary(s[i + 1 : end]) + ")")
                    i = end + 1
                    continue
            out.append(s[i])
            i += 1
        return "".join(out)
    # Find matching ':' at depth == 0 (accounting for nested ternaries)
    depth = 0
    q_nest = 0
    c_idx = -1
    for i in range(q_idx + 1, len(s)):
        ch = s[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0:
            if ch == "?":
                q_nest += 1
            elif ch == ":":
                if q_nest == 0:
                    c_idx = i
                    break
                q_nest -= 1
    if c_idx < 0:
        return s
    cond_py = _translate_cpp_ternary(s[:q_idx])
    then_py = _translate_cpp_ternary(s[q_idx + 1 : c_idx])
    else_py = _translate_cpp_ternary(s[c_idx + 1 :])
    return f"(({then_py}) if ({cond_py}) else ({else_py}))"


def _eval_int_expr(expr: str, env: Dict[str, int]) -> int:
    """Safely evaluate integer constant expression with C++ ternary & integer ops."""
    e = expr.strip()
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    e = _translate_cpp_ternary(e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"(?<!=)/(?!=)", "//", e)
    return int(eval(e, {"__builtins__": {}}, env))


TYPE_SIZES = {
    "uint8_t": 1, "int8_t": 1, "char": 1, "bool": 1,
    "uint16_t": 2, "int16_t": 2, "short": 2, "__half": 2,
    "uint32_t": 4, "int32_t": 4, "int": 4, "unsigned": 4, "unsigned int": 4, "float": 4,
    "uint64_t": 8, "int64_t": 8, "double": 8, "size_t": 8, "float2": 8, "uint2": 8,
    "float4": 16, "uint4": 16,
}


def _parse_block_bytes(block: str, env: Dict[str, int], is_union: bool) -> int:
    """Recursively compute size in bytes of a C++ struct/union body."""
    items: List[int] = []
    i, n = 0, len(block)
    while i < n:
        while i < n and block[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        m_comp = re.match(r"(struct|union)\b(?:\s+\w+)?\s*\{", block[i:])
        if m_comp:
            kind = m_comp.group(1)
            lb = i + m_comp.end() - 1
            rb = find_matching_delim(block, lb, "{", "}")
            if rb < 0:
                break
            inner_sz = _parse_block_bytes(block[lb + 1 : rb], env, is_union=(kind == "union"))
            # Check optional array dimension after closing brace: `} name[N];`
            semi = block.find(";", rb + 1)
            tail = block[rb + 1 : semi] if semi >= 0 else ""
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", tail):
                mult *= _eval_int_expr(dm.group(1), env)
            items.append(inner_sz * mult)
            i = (semi + 1) if semi >= 0 else n
            continue
        semi = block.find(";", i)
        if semi < 0:
            break
        stmt = block[i:semi].strip()
        i = semi + 1
        if not stmt:
            continue
        m_t = re.match(
            r"^(?:const\s+|volatile\s+)?(unsigned\s+int|uint8_t|int8_t|uint16_t|int16_t|uint32_t|int32_t|uint64_t|int64_t|size_t|float2|float4|uint2|uint4|__half|float|double|int|unsigned|short|char|bool)\s+(.+)$",
            stmt,
        )
        if not m_t:
            continue
        tsize = TYPE_SIZES[re.sub(r"\s+", " ", m_t.group(1))]
        # Support comma-separated declarators e.g. `float a[8], b[8];`
        for decl in m_t.group(2).split(","):
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", decl):
                mult *= _eval_int_expr(dm.group(1), env)
            items.append(tsize * mult)
    if not items:
        return 0
    return max(items) if is_union else sum(items)


def estimate_static_smem_bytes(body: str, template_env: Dict[str, int]) -> Tuple[int, List[Tuple[str, int]]]:
    """Compute exact static `__shared__` byte footprint for a kernel body at given template params."""
    env = dict(template_env)
    # Harvest constexpr / const int scalars inside body via multi-pass fixed point (handles chained & multi-line defs)
    decls = list(
        re.finditer(
            r"\b(?:static\s+)?(?:constexpr|const)\s+(?:unsigned\s+int|int|unsigned|size_t|int32_t|uint32_t)\s+(\w+)\s*=\s*([^;]+);",
            body,
            re.S,
        )
    )
    for _ in range(5):
        changed = False
        for cm in decls:
            k, expr = cm.group(1), cm.group(2)
            if k in env:
                continue
            try:
                env[k] = _eval_int_expr(expr, env)
                changed = True
            except Exception:
                pass
        if not changed:
            break
    total = 0
    breakdown: List[Tuple[str, int]] = []
    i, n = 0, len(body)
    for m in re.finditer(r"\b__shared__\s+", body):
        pos = m.end()
        m_comp = re.match(r"(struct|union)\b(?:\s+\w+)?\s*\{", body[pos:])
        if m_comp:
            kind = m_comp.group(1)
            lb = pos + m_comp.end() - 1
            rb = find_matching_delim(body, lb, "{", "}")
            if rb < 0:
                continue
            sz = _parse_block_bytes(body[lb + 1 : rb], env, is_union=(kind == "union"))
            semi = body.find(";", rb + 1)
            tail = body[rb + 1 : semi].strip() if semi >= 0 else ""
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", tail):
                mult *= _eval_int_expr(dm.group(1), env)
            name = re.sub(r"\[.*$", "", tail).strip() or kind
            total += sz * mult
            breakdown.append((f"{kind} {name}", sz * mult))
        else:
            semi = body.find(";", pos)
            if semi < 0:
                continue
            stmt = body[pos:semi].strip()
            sz = _parse_block_bytes(stmt + ";", env, is_union=False)
            total += sz
            breakdown.append((stmt, sz))
    return total, breakdown


def find_local_arrays(body: str) -> List[str]:
    """Detect non-__shared__ local array declarations inside device kernel body (LMEM spill risk!)."""
    # Blank out __shared__ union/struct/var declarations first
    cleaned = body
    spans: List[Tuple[int, int]] = []
    for m in re.finditer(r"\b__shared__\s+", cleaned):
        pos = m.end()
        m_comp = re.match(r"(?:struct|union)\b(?:\s+\w+)?\s*\{", cleaned[pos:])
        if m_comp:
            lb = pos + m_comp.end() - 1
            rb = find_matching_delim(cleaned, lb, "{", "}")
            semi = cleaned.find(";", rb + 1) if rb >= 0 else -1
            if semi >= 0:
                spans.append((m.start(), semi + 1))
        else:
            semi = cleaned.find(";", pos)
            if semi >= 0:
                spans.append((m.start(), semi + 1))
    for s, e in reversed(spans):
        cleaned = cleaned[:s] + " " + cleaned[e:]
    bad: List[str] = []
    pat = re.compile(
        r"\b(?:const\s+)?(?:unsigned\s+int|uint8_t|int8_t|uint16_t|int16_t|uint32_t|int32_t|uint64_t|int64_t|float|double|int|uint4|float4|__half)\s+(\w+)\s*\[[^\]]+\]\s*[;=]"
    )
    for m in pat.finditer(cleaned):
        bad.append(m.group(0).strip())
    return bad


def find_global_atomics(body: str) -> List[str]:
    return re.findall(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\b", body)


def extract_if_block(body: str, cond_regex: str) -> Optional[Tuple[int, int, str]]:
    """Find `if (...) { ... }` matching `cond_regex` inside condition and return (start, end, inner_body)."""
    for m in re.finditer(r"\bif\s*(?:constexpr\s*)?\(", body):
        cp = find_matching_delim(body, m.end() - 1, "(", ")")
        if cp < 0:
            continue
        cond = body[m.end() : cp]
        if not re.search(cond_regex, cond):
            continue
        j = cp + 1
        while j < len(body) and body[j] in " \t\r\n":
            j += 1
        if j < len(body) and body[j] == "{":
            be = find_matching_delim(body, j, "{", "}")
            if be >= 0:
                return m.start(), be + 1, body[j + 1 : be]
    return None


def audit_wave_m10b2b_source(raw_src: str) -> Tuple[List[Tuple[str, str]], Dict[str, Dict[int, int]]]:
    """Run full R01..R07 style-agnostic static audit on `imma_u4_experts.hip` text."""
    code = strip_cpp_comments_and_strings(raw_src)
    errs: List[Tuple[str, str]] = []
    smem_report: Dict[str, Dict[int, int]] = {}

    # ---------------- R01: u3_quant_h512_256t ----------------
    fn_q = extract_function(code, "u3_quant_h512_256t")
    if not fn_q:
        errs.append(("R01.missing", "missing device helper `u3_quant_h512_256t`"))
    else:
        _, q_params, q_body = fn_q
        if "float2" not in q_body:
            errs.append(("R01.float2", "u3_quant_h512_256t must vector-load float2 (256T x 2 = 512 elems)"))
        m_bmax = re.search(r"\bu4_block_max_256_shfl\s*\(", q_body)
        if not m_bmax:
            errs.append(("R01.block_max", "u3_quant_h512_256t must call `u4_block_max_256_shfl`"))
        else:
            # Find first write to wsum parameter (4th arg)
            q_plist = [p.strip() for p in q_params.split(",")]
            wsum_param = re.findall(r"\b(\w+)\s*$", q_plist[3])[0] if len(q_plist) >= 4 and re.findall(r"\b(\w+)\s*$", q_plist[3]) else "s_wsum"
            m_ws = re.search(rf"\b{re.escape(wsum_param)}\s*\[", q_body[m_bmax.end() :])
            if not m_ws:
                errs.append(("R01.wsum_write", f"u3_quant_h512_256t missing warp-sum store into `{wsum_param}[...]`"))
            else:
                between = q_body[m_bmax.end() : m_bmax.end() + m_ws.start()]
                if "__syncthreads" not in between:
                    errs.append(("R01.wmax_wsum_war", "u3_quant_h512_256t missing convergent `__syncthreads()` between `u4_block_max_256_shfl` and `s_wsum[...]` write (union WAR race!)"))
                after_ws = q_body[m_bmax.end() + m_ws.end() :]
                if "__syncthreads" not in after_ws:
                    errs.append(("R01.wsum_read_sync", "u3_quant_h512_256t missing `__syncthreads()` after `s_wsum[...]` write before summing 0..3 / 4..7"))
                else:
                    # Also enforce trailing WAR sync AFTER reading s_wsum[7] so back-to-back calls reusing union rw are WAR-safe!
                    m_last_r = None
                    for mr in re.finditer(rf"\b{re.escape(wsum_param)}\s*\[\s*7\s*\]", after_ws):
                        m_last_r = mr
                    if m_last_r and "__syncthreads" not in after_ws[m_last_r.end() :]:
                        errs.append((
                            "R01.wsum_to_next_wmax_war",
                            "u3_quant_h512_256t missing trailing convergent `__syncthreads()` after reading `s_wsum[7]` "
                            "(back-to-back calls reusing union-aliased `s_wmax`/`s_wsum` suffer WAR corruption!)",
                        ))
        if not (re.search(r"\*\s*65\b|65\s*\*", q_body) and re.search(r">>\s*1\b", q_body)):
            errs.append(("R01.pad65_layout", "u3_quant_h512_256t must support both pad65=true (*65, 130w) and pad65=false (tid>>1, 128w)"))
        if "0x8080" not in q_body:
            errs.append(("R01.zero_row", "u3_quant_h512_256t must initialize zero-row quant to 0x8080/0x80808080u"))
        # Must compute split half-sums (0..3 and 4..7)
        if not (re.search(r"\[\s*0\s*\]", q_body) and re.search(r"\[\s*4\s*\]", q_body) and re.search(r"\[\s*7\s*\]", q_body)):
            errs.append(("R01.split_shs01", "u3_quant_h512_256t must separately reduce warp sums [0..3] -> shs0 and [4..7] -> shs1"))

    # ---------------- R02: n=1 imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel ----------------
    fn_r128 = extract_function(code, "imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel")
    if not fn_r128:
        errs.append(("R02.missing", "missing `imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel`"))
    else:
        hdr, _, body = fn_r128
        if not re.search(r"__launch_bounds__\s*\(\s*256\b", hdr):
            errs.append(("R02.launch_bounds", "u3 down_fw256_r128 must use `__launch_bounds__(256, ...)`"))
        smem_b, _ = estimate_static_smem_bytes(body, {})
        smem_report["u3_down_fw256_r128"] = {1: smem_b}
        if smem_b > DN_R128_RAW_SMEM_LIMIT_B:
            errs.append(("R02.smem", f"u3 down_fw256_r128 raw SMEM {smem_b} B > {DN_R128_RAW_SMEM_LIMIT_B} B"))
        if find_local_arrays(body):
            errs.append(("R02.lmem", f"u3 down_fw256_r128 declares local array(s): {find_local_arrays(body)}"))
        if find_global_atomics(body):
            errs.append(("R02.atomic", f"u3 down_fw256_r128 uses forbidden global atomic(s): {find_global_atomics(body)}"))
        if "u3_quant_h512_256t" not in body:
            errs.append(("R02.quant_helper", "u3 down_fw256_r128 must invoke `u3_quant_h512_256t`"))
        if not re.search(r"if\s+constexpr\s*\(\s*HAS_SHARED\s*\)", body) or not re.search(r"\breturn\s*;", body):
            errs.append(("R02.shared_early_exit", "u3 down_fw256_r128 must have `if constexpr (HAS_SHARED)` early-exit shared branch"))
        if not (re.search(r">>\s*7\b", body) and re.search(r"(?:\*\s*2|<<\s*1)\s*\)?\s*\+", body)):
            errs.append(("R02.b64_mapping", "u3 down_fw256_r128 routed path must map `sub = tid >> 7`, `b64 = bx * 2 + sub`"))
        if not (re.search(r"\*\s*65\b", body) and "u3_dp12_u4" in body):
            errs.append(("R02.u3_dp12", "u3 down_fw256_r128 routed path must use `k2 * 65` + `u3_dp12_u4`"))
        # 2-deep prefetch check: reload on `ch + 1 < 8` (or `c + 1 < 8`)
        if not re.search(r"\+\s*1\s*<\s*8\b", body):
            errs.append(("R02.prefetch_2deep", "u3 down_fw256_r128 routed path missing 2-deep weight prefetch (`ch + 1 < 8`)"))
        if not (re.search(r"256u?\s*\*\s*896u?|229376u?", body) and re.search(r"__shfl_xor_sync\s*\([^,]+,\s*\w+\s*,\s*1\s*\)", body)):
            errs.append(("R02.dequant_shfl", "u3 down_fw256_r128 routed path missing U3 meta dequant formula or lane-1 shuffle"))

    # ---------------- R03 & R04: imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel ----------------
    fn_gu = extract_function(code, "imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel")
    if not fn_gu:
        errs.append(("R03.missing", "missing `imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel`"))
    else:
        hdr, _, body = fn_gu
        if not re.search(r"__launch_bounds__\s*\(\s*256\b", hdr):
            errs.append(("R03.launch_bounds", "u3 gu_sk2_dedup must use `__launch_bounds__(256, ...)`"))
        if not re.search(r"static_assert\s*\([^;]*R\s*==\s*2[^;]*R\s*==\s*4[^;]*R\s*==\s*8", body):
            errs.append(("R03.static_assert", "u3 gu_sk2_dedup must `static_assert(R == 2 || R == 4 || R == 8)`"))
        smem_report["u3_gu_sk2_dedup"] = {}
        for r_val in (2, 4, 8):
            sb, _ = estimate_static_smem_bytes(body, {"R": r_val})
            smem_report["u3_gu_sk2_dedup"][r_val] = sb
            if sb <= 0 or sb > GU_DEDUP_RAW_SMEM_LIMIT_B:
                errs.append((
                    f"R03.smem_r{r_val}",
                    f"u3 gu_sk2_dedup<R={r_val}> raw SMEM {sb} B exceeds {GU_DEDUP_RAW_SMEM_LIMIT_B} B "
                    f"(ELF est {sb + MCC_META_OVERHEAD_B} B vs {ELF_SMEM_CLIFF_B} B cliff!)",
                ))
        if find_local_arrays(body):
            errs.append(("R03.lmem", f"u3 gu_sk2_dedup declares local array(s) (LMEM spill): {find_local_arrays(body)}"))
        if find_global_atomics(body):
            errs.append(("R03.atomic", f"u3 gu_sk2_dedup uses forbidden global atomic(s): {find_global_atomics(body)}"))
        # Dedup semantics + null/neg guards (allow either `if (!exp_base) return;` or `if (!d_slots_layer[eid]) return;`)
        if not (
            re.search(r"<\s*0\s*\)\s*return\s*;", body)
            and re.search(r"if\s*\(\s*!\w+(?:\s*\[[^\]]+\])?\s*\)\s*return\s*;", body)
        ):
            errs.append(("R03.null_neg_guard", "u3 gu_sk2_dedup missing `eid < 0` or null `d_slots_layer[eid]`/`exp_base` early return"))
        if not re.search(r"for\s*\([^;]*;\s*\w+\s*<\s*\w+\s*\*\s*8\b", body):
            errs.append(("R03.dedup_cross_tok", "u3 gu_sk2_dedup missing cross-token prior-slot dedup scan (`< tok * 8`)"))
        if not re.search(r"if\s+constexpr\s*\(\s*HAS_SHARED\s*\)", body):
            errs.append(("R03.shared_branch", "u3 gu_sk2_dedup missing `if constexpr (HAS_SHARED)` U4 shared branch"))
        else:
            sh_blk = extract_if_block(body, r"\bHAS_SHARED\b")
            if not sh_blk or "return;" not in sh_blk[2]:
                errs.append(("R03.shared_early_exit", "u3 gu_sk2_dedup HAS_SHARED branch must early-return (`return;`) to isolate U4 shared register lifetime"))

        # Strip HAS_SHARED block so routed WAR/U3 checks strictly audit the U3 routed path!
        routed_body = body
        sh_blk = extract_if_block(body, r"\bHAS_SHARED\b")
        if sh_blk:
            routed_body = body[: sh_blk[0]] + "\n" + body[sh_blk[1] :]

        if "u3_dp12_u4_rN" not in routed_body:
            errs.append(("R04.u3_dp12_rN", "u3 gu_sk2_dedup routed path must invoke `u3_dp12_u4_rN` sliding-window primitive"))
        if not re.search(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)', routed_body):
            errs.append(("R04.gu_asm_barrier", 'u3 gu_sk2_dedup routed path missing `asm volatile("" ::: "memory")` between gate & up'))

        # WAR-1: Convergent __syncthreads() after Phase 1 s_ti dedup and before Phase 2 sx/sxs writes!
        # Locate Phase 1->2 transition: after dedup loop and before `u3_dp12_u4_rN`
        m_dp = re.search(r"\bu3_dp12_u4_rN\b", routed_body)
        if not m_dp:
            errs.append(("R04.war1_missing", "cannot verify WAR-1 without u3_dp12_u4_rN"))
        else:
            pre_dp = routed_body[: m_dp.start()]
            # Must have at least 2 __syncthreads() before first u3_dp12_u4_rN:
            # (a) after loading s_ti, (b) after reading s_ti (WAR-1 before writing sm.work.sx), (c) after writing sm.work.sx!
            # Even if s_ti read finishes inside Phase 1, there MUST be >= 1 sync between s_ti read & first sx write, AND >= 1 sync between sx write & u3_dp12!
            syncs_pre = [m.start() for m in re.finditer(r"\b__syncthreads\s*\(\s*\)\s*;", pre_dp)]
            if len(syncs_pre) < 3:
                errs.append((
                    "R04.war1_sti_to_sx",
                    f"u3 gu_sk2_dedup routed path needs >=3 `__syncthreads()` before first K-loop (s_ti load, s_ti->sx WAR-1, sx load RAW), found {len(syncs_pre)}",
                ))
        # WAR-2: Pass transition syncs (both R==2 and R!=2 branches must have __syncthreads() around sx reload)
        r2_blk = extract_if_block(routed_body, r"\bR\s*==\s*2\b")
        if not r2_blk:
            errs.append(("R04.r2_branch", "u3 gu_sk2_dedup routed path missing `if constexpr (R == 2)` 2-pass specialization"))
        else:
            r2_inner = r2_blk[2]
            # Check R==2 has >= 2 syncs inside pass loop (before & after sx reload) + WAR-3 before sp write
            if len(re.findall(r"\b__syncthreads\s*\(\s*\)\s*;", r2_inner)) < 5:
                errs.append(("R04.r2_war_syncs", "u3 gu_sk2_dedup<R=2> missing required pass-reload or sxs->sp WAR `__syncthreads()`"))
            # Check R!=2 (4/8) else branch exists after r2_blk
            tail_after_r2 = routed_body[r2_blk[1] :]
            m_else = re.match(r"\s*else\s*\{", tail_after_r2)
            if not m_else:
                errs.append(("R04.r48_branch", "u3 gu_sk2_dedup routed path missing `else` branch for R in {4,8} 4-row chunk + 4-pass"))
            else:
                el_end = find_matching_delim(tail_after_r2, m_else.end() - 1, "{", "}")
                r48_inner = tail_after_r2[m_else.end() : el_end] if el_end >= 0 else ""
                m_for = re.search(r"for\s*\([^;]*;\s*\w+\s*<\s*\w+\s*;\s*\w+\s*\+=\s*(\w+)\s*\)\s*\{", r48_inner)
                if not m_for:
                    errs.append(("R04.r48_chunk_loop", "u3 gu_sk2_dedup<R=4/8> missing 4-row chunk loop (`off += kSubR` / `+= 4`)"))
                # WAR-2/3/4: check semantic syncs in R=4/8 (pass RAW + pass WAR + sxs->sp WAR + sp->ep + R==8 cross-chunk >= 5 text syncs)
                if len(re.findall(r"\b__syncthreads\s*\(\s*\)\s*;", r48_inner)) < 5:
                    errs.append(("R04.r48_war_syncs", "u3 gu_sk2_dedup<R=4/8> missing required pass-reload, sxs->sp WAR, or cross-chunk `__syncthreads()`"))
                # WAR-4: R==8 cross-chunk sync (must sync after epilogue before next chunk overwrites sx/sp!)
                if m_for:
                    fe = find_matching_delim(r48_inner, m_for.end() - 1, "{", "}")
                    chunk_body = r48_inner[m_for.end() : fe] if fe >= 0 else ""
                    # Find last write to h_buf (epilogue store) and verify a convergent __syncthreads() follows it!
                    m_ep_last = None
                    for mh in re.finditer(r"\bh_buf\b|\bout_base\b", chunk_body):
                        m_ep_last = mh
                    if not m_ep_last or "__syncthreads" not in chunk_body[m_ep_last.end() :]:
                        errs.append(("R04.war4_r8_cross_chunk", "u3 gu_sk2_dedup<R=8> missing convergent `__syncthreads()` after chunk epilogue before next chunk overwrites SMEM!"))
        # WAR-3 explicit check in BOTH R==2 and R==4/8: strictly between last `sxs` read (or `u3_dp12_u4_rN`) and `half==1` sp write!
        for tag, seg in [("r2", r2_blk[2] if r2_blk else ""), ("r48", r48_inner if r2_blk and m_else else "")]:
            if not seg:
                continue
            m_half1 = re.search(r"if\s*\([^)]*==\s*1[^)]*==\s*0[^)]*\)", seg)
            if not m_half1:
                errs.append((f"R04.war3_{tag}_sp_write", f"u3 gu_sk2_dedup<{tag}> missing `half == 1 && k4 == 0` union sp write"))
            else:
                before_sp = seg[: m_half1.start()]
                anchor_pos = 0
                for m_an in re.finditer(r"\bsxs\b|\bu3_dp12_u4_rN\b", before_sp):
                    anchor_pos = m_an.end()
                pre_sp = before_sp[anchor_pos:]
                if "__syncthreads" not in pre_sp:
                    errs.append((f"R04.war3_{tag}_sxs_to_sp", f"u3 gu_sk2_dedup<{tag}> missing convergent `__syncthreads()` after `sxs` read before union `sp` write (sxs->sp WAR race!)"))
                # Advance past the full `if (half == 1 && k4 == 0) { ... }` block before scanning for sp->epilogue sync!
                after_cond = m_half1.end()
                while after_cond < len(seg) and seg[after_cond] in " \t\r\n":
                    after_cond += 1
                if after_cond < len(seg) and seg[after_cond] == "{":
                    sp_end = find_matching_delim(seg, after_cond, "{", "}")
                    after_sp_start = (sp_end + 1) if sp_end >= 0 else after_cond
                else:
                    semi = seg.find(";", after_cond)
                    after_sp_start = (semi + 1) if semi >= 0 else after_cond
                m_half0 = re.search(r"if\s*\([^)]*==\s*0[^)]*==\s*0[^)]*\)", seg[after_sp_start:])
                post_sp = seg[after_sp_start : after_sp_start + m_half0.start()] if m_half0 else seg[after_sp_start : after_sp_start + 260]
                if "__syncthreads" not in post_sp:
                    errs.append((f"R04.war3_{tag}_sp_to_ep", f"u3 gu_sk2_dedup<{tag}> missing convergent `__syncthreads()` after union `sp` write before `half == 0` epilogue"))

    # ---------------- R05: imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel ----------------
    fn_dn = extract_function(code, "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel")
    if not fn_dn:
        errs.append(("R05.missing", "missing `imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel`"))
    else:
        hdr, _, body = fn_dn
        if not re.search(r"__launch_bounds__\s*\(\s*256\b", hdr):
            errs.append(("R05.launch_bounds", "u3 down_fw256_dedup must use `__launch_bounds__(256, ...)`"))
        if not re.search(r"static_assert\s*\([^;]*R\s*==\s*2[^;]*R\s*==\s*4[^;]*R\s*==\s*8", body):
            errs.append(("R05.static_assert", "u3 down_fw256_dedup must `static_assert(R == 2 || R == 4 || R == 8)`"))
        smem_report["u3_down_fw256_dedup"] = {}
        for r_val in (2, 4, 8):
            sb, _ = estimate_static_smem_bytes(body, {"R": r_val})
            smem_report["u3_down_fw256_dedup"][r_val] = sb
            if sb <= 0 or sb > DN_DEDUP_RAW_SMEM_LIMIT_B:
                errs.append((
                    f"R05.smem_r{r_val}",
                    f"u3 down_fw256_dedup<R={r_val}> raw SMEM {sb} B exceeds {DN_DEDUP_RAW_SMEM_LIMIT_B} B "
                    f"(ELF est {sb + MCC_META_OVERHEAD_B} B vs {ELF_SMEM_CLIFF_B} B cliff!)",
                ))
        if find_local_arrays(body):
            errs.append(("R05.lmem", f"u3 down_fw256_dedup declares local array(s): {find_local_arrays(body)}"))
        if find_global_atomics(body):
            errs.append(("R05.atomic", f"u3 down_fw256_dedup uses forbidden global atomic(s): {find_global_atomics(body)}"))

        sh_blk = extract_if_block(body, r"\bHAS_SHARED\b")
        if not sh_blk or "return;" not in sh_blk[2]:
            errs.append(("R05.shared_early_exit", "u3 down_fw256_dedup must early-return in `if constexpr (HAS_SHARED)` U4 shared branch"))
        else:
            sh_inner = sh_blk[2]
            # Verify U4 shared passes pad65=false to u3_quant_h512_256t
            q_calls_sh = re.findall(r"u3_quant_h512_256t\s*\(([^;]+?)\)\s*;", sh_inner, re.S)
            if not q_calls_sh or not any(re.search(r",\s*false\s*,", c) for c in q_calls_sh):
                errs.append(("R05.shared_pad65_false", "u3 down_fw256_dedup U4 shared branch must call `u3_quant_h512_256t(..., false, ...)` (pad65=false)"))
            if not re.search(r"\+\s*\w*shs1|\w*shs0\s*\+", sh_inner):
                errs.append(("R05.shared_hsu_sum", "u3 down_fw256_dedup U4 shared branch must sum `shs0 + shs1` for U4 hsu"))

        routed_dn = body[: sh_blk[0]] + "\n" + body[sh_blk[1] :] if sh_blk else body
        # Check Phase 1->2 WAR barrier before first u3_quant_h512_256t on routed path
        m_q1 = re.search(r"\bu3_quant_h512_256t\s*\(", routed_dn)
        if not m_q1:
            errs.append(("R05.routed_quant", "u3 down_fw256_dedup routed path must call `u3_quant_h512_256t`"))
        else:
            syncs_before_q = len(re.findall(r"\b__syncthreads\s*\(\s*\)\s*;", routed_dn[: m_q1.start()]))
            if syncs_before_q < 2:
                errs.append(("R05.war1_sti_to_sh", f"u3 down_fw256_dedup needs >=2 `__syncthreads()` before quant (s_ti load + s_ti->sh WAR), found {syncs_before_q}"))
            q_calls_rt = re.findall(r"u3_quant_h512_256t\s*\(([^;]+?)\)\s*;", routed_dn, re.S)
            if not any(re.search(r",\s*true\s*,", c) for c in q_calls_rt):
                errs.append(("R05.routed_pad65_true", "u3 down_fw256_dedup routed path must call `u3_quant_h512_256t(..., true, ...)` (pad65=true)"))
        if not re.search(r"u3_dp12_u4_rN\s*<[^,>]+,\s*130\s*>", routed_dn):
            errs.append(("R05.u3_dp12_stride130", "u3 down_fw256_dedup routed path must call `u3_dp12_u4_rN<..., 130>`"))
        if not re.search(r"\+\s*1\s*<\s*8\b", routed_dn):
            errs.append(("R05.prefetch_2deep", "u3 down_fw256_dedup routed path missing 2-deep prefetch (`ch + 1 < 8`)"))
        if not (re.search(r"256u?\s*\*\s*896u?|229376u?", routed_dn) and re.search(r"__shfl_xor_sync\s*\([^,]+,\s*\w+\s*,\s*1\s*\)", routed_dn)):
            errs.append(("R05.dequant_shfl", "u3 down_fw256_dedup routed path missing U3 meta dequant formula or lane-1 shuffle"))
        # Must select shs0 vs shs1 by k2
        if not re.search(r"\?\s*[^:;]*0[^:;]*:\s*[^;]*1|\[\s*\w*\s*\*\s*2\s*\+\s*\w*k2|\[\s*\w*k2\s*\]", routed_dn):
            errs.append(("R05.shs_k2_select", "u3 down_fw256_dedup routed path must select per-256-group `shs0`/`shs1` by `k2`"))
        # Cross-chunk WAR barrier for R==8 in routed chunk loop
        m_dn_for = re.search(r"for\s*\([^;]*;\s*\w+\s*<\s*\w+\s*;\s*\w+\s*\+=\s*\w+\s*\)\s*\{", routed_dn)
        if not m_dn_for:
            errs.append(("R05.chunk_loop", "u3 down_fw256_dedup missing chunk loop (`off += kSubR` / `+= 4`)"))
        else:
            fe = find_matching_delim(routed_dn, m_dn_for.end() - 1, "{", "}")
            cbody = routed_dn[m_dn_for.end() : fe] if fe >= 0 else ""
            m_dbuf = None
            for md in re.finditer(r"\bd_buf\b|\bout_r\b", cbody):
                m_dbuf = md
            if not m_dbuf or "__syncthreads" not in cbody[m_dbuf.end() :]:
                errs.append(("R05.r8_cross_chunk_war", "u3 down_fw256_dedup missing convergent `__syncthreads()` after chunk epilogue before next chunk overwrites `sh`!"))

    # ---------------- R06: imma_launch_u3_moe_dedup_rN & imma_u4_moe_decode dispatch ----------------
    fn_ln = extract_function(code, "imma_launch_u3_moe_dedup_rN")
    if not fn_ln:
        errs.append(("R06.launch_missing", "missing `imma_launch_u3_moe_dedup_rN`"))
    else:
        _, _, lbody = fn_ln
        if "imma_u4_route_top8_batch_kernel" not in lbody:
            errs.append(("R06.launch_preroute", "imma_launch_u3_moe_dedup_rN must pre-route via `imma_u4_route_top8_batch_kernel` when `do_inline_route`"))
        if "imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel" not in lbody:
            errs.append(("R06.launch_gu", "imma_launch_u3_moe_dedup_rN missing `imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel` launch"))
        if "imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel" not in lbody:
            errs.append(("R06.launch_dn", "imma_launch_u3_moe_dedup_rN missing `imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel` launch"))
        if not re.search(r"n_embd\s*/\s*128\b", lbody):
            errs.append(("R06.launch_dn_grid", "imma_launch_u3_moe_dedup_rN Down grid.x must be `info.n_embd / 128`"))

    fn_dec = extract_function(code, "imma_u4_moe_decode")
    if not fn_dec:
        errs.append(("R06.decode_missing", "missing `imma_u4_moe_decode`"))
    else:
        _, _, dbody = fn_dec
        u3_blk = extract_if_block(dbody, r"info\.is_u3\b")
        if not u3_blk:
            errs.append(("R06.u3_branch_missing", "imma_u4_moe_decode missing `if (info.is_u3)` branch"))
        else:
            u3_inner = u3_blk[2]
            if "imma_musa_moe_dedup_enabled" not in u3_inner:
                errs.append(("R06.dedup_env_guard", "imma_u4_moe_decode(is_u3) must gate dedup on `imma_musa_moe_dedup_enabled()`"))
            if not re.search(r"n\s*>=\s*2\s*&&\s*n\s*<=\s*8", u3_inner):
                errs.append(("R06.n_range_guard", "imma_u4_moe_decode(is_u3) must gate dedup on `n >= 2 && n <= 8`"))
            if not re.search(r"n_embd\s*&\s*127\s*\)\s*==\s*0|n_embd\s*%\s*128\s*==\s*0", u3_inner):
                errs.append(("R06.n_embd_128_guard", "imma_u4_moe_decode(is_u3) must require `(info.n_embd & 127) == 0`"))
            if not re.search(r"sh_out\b[^;]*&\s*15u?", u3_inner):
                errs.append(("R06.sh_out_align16_guard", "imma_u4_moe_decode(is_u3) must guard `shared_append->sh_out` 16B alignment"))
            if not (re.search(r"w_down->is_u3", u3_inner) and re.search(r"w_gate->is_u3", u3_inner)):
                errs.append(("R06.shared_not_u3_guard", "imma_u4_moe_decode(is_u3) must preserve `!w->is_u3` shared expert guard"))
            for r_val in (2, 4, 8):
                if not re.search(rf"imma_launch_u3_moe_dedup_rN\s*<\s*{r_val}\s*>", u3_inner):
                    errs.append((f"R06.dispatch_r{r_val}", f"imma_u4_moe_decode(is_u3) missing `imma_launch_u3_moe_dedup_rN<{r_val}>` dispatch"))
            if "imma_musa_moe_down_mode" not in u3_inner:
                errs.append(("R06.down_mode_guard", "imma_u4_moe_decode(is_u3) must gate `u3_down_fw256_r128` on `imma_musa_moe_down_mode() != 0` with fallback to `fw512`"))
            if "imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel" not in u3_inner:
                errs.append(("R06.dispatch_fw256_r128", "imma_u4_moe_decode(is_u3) missing `imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel` dispatch"))
            if "imma_u3_moe_decode_down_fw512_inline_q512_kernel" not in u3_inner:
                errs.append(("R06.fallback_fw512", "imma_u4_moe_decode(is_u3) removed `fw512` fallback (breaks down_mode=0 & Wave I fence!)"))

    # ---------------- R07: Legacy U3 kernel fence ----------------
    for legacy_name in ("imma_u3_moe_decode_gu_sk2_256_kernel", "imma_u3_moe_decode_down_fw512_inline_q512_kernel"):
        fn_leg = extract_function(code, legacy_name)
        if not fn_leg:
            errs.append((f"R07.{legacy_name}", f"legacy kernel `{legacy_name}` missing or broken"))
        elif "#pragma unroll 1" not in fn_leg[2] or "u3_dp12_u4(" not in fn_leg[2]:
            errs.append((f"R07.{legacy_name}_intact", f"legacy kernel `{legacy_name}` lost `#pragma unroll 1` or `u3_dp12_u4`"))

    return errs, smem_report


# ============================================================================
# Section 3: Heterogeneous Golden Fixtures & 24 Targeted Single-Point Mutants
# ============================================================================

GOLDEN_STYLE_A = r"""
__device__ __forceinline__ void u3_quant_h512_256t(const float* __restrict__ h_row_ptr,
                                                   uint32_t* __restrict__ sh,
                                                   float* __restrict__ s_wmax,
                                                   uint32_t* __restrict__ s_wsum,
                                                   int tid, bool pad65,
                                                   float& out_hsc, uint32_t& out_shs0, uint32_t& out_shs1) {
    const float2 v2 = reinterpret_cast<const float2*>(h_row_ptr)[tid];
    const float row_amax = u4_block_max_256_shfl(fmaxf(fabsf(v2.x), fabsf(v2.y)), s_wmax);
    __syncthreads();
    out_hsc = (row_amax > 0.0f) ? (row_amax * (1.0f / 127.0f)) : 0.0f;
    uint32_t pair16 = 0x8080u;
    uint32_t lsum = 256u;
    const uint32_t mate = __shfl_xor_sync(0xffffffffu, pair16, 1);
    if ((tid & 1) == 0) sh[pad65 ? ((tid >> 7) * 65 + ((tid >> 1) & 63)) : (tid >> 1)] = pair16 | (mate << 16);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
    if ((tid & 31) == 0) s_wsum[tid >> 5] = lsum;
    __syncthreads();
    out_shs0 = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
    out_shs1 = (s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]);
    __syncthreads();
}

template <bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, 3)
imma_u3_moe_decode_gu_sk2_256_kernel(int a) {
#pragma unroll 1
    for (int ch = 0; ch < 8; ++ch) { acc = u3_dp12_u4(0, 0, 0, nullptr, acc); }
}

template <bool HAS_SHARED>
__global__ void __launch_bounds__(512, 2)
imma_u3_moe_decode_down_fw512_inline_q512_kernel(int a) {
#pragma unroll 1
    for (int ch = 0; ch < 8; ++ch) { acc = u3_dp12_u4(0, 0, 0, nullptr, acc); }
}

template <bool HAS_SHARED>
__global__ void __launch_bounds__(256, 3)
imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel(const void* const* d_slots_layer, int n_embd, int rr) {
    const int bx = int(blockIdx.x), tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (int(blockIdx.y) >= rr);
    __shared__ uint32_t sh[130];
    __shared__ union { float s_wmax[8]; uint32_t s_wsum[8]; } rw;
    float hsc = 0.0f; uint32_t shs0 = 0u, shs1 = 0u;
    u3_quant_h512_256t(h_row_ptr, sh, rw.s_wmax, rw.s_wsum, tid, !is_sh, hsc, shs0, shs1);
    if constexpr (HAS_SHARED) {
        if (is_sh) { const uint32_t hsu = shs0 + shs1; (void)hsu; return; }
    }
    const int sub = tid >> 7;
    const int l128 = tid & 127;
    const int r = l128 >> 1;
    const int k2 = l128 & 1;
    const int b64 = bx * 2 + sub;
    uint32_t w0 = wp[0], w1 = wp[128u], w2 = wp[256u];
    uint32_t acc = 0u;
#pragma unroll 1
    for (int ch = 0; ch < 8; ++ch) {
        acc = u3_dp12_u4(w0, w1, w2, sh + k2 * 65 + ch * 8, acc);
        if (ch + 1 < 8) { w0 = wp[384u]; w1 = wp[512u]; w2 = wp[640u]; }
    }
    const uint32_t shs_k = (k2 == 0) ? shs0 : shs1;
    float f = float(int32_t((acc << 1) - ((m >> 16) << 8) - shs_k * 7u + 256u * 896u));
    f += __shfl_xor_sync(0xffffffffu, f, 1);
    if (k2 == 0) out_row_ptr[b64 * 64 + r] = f * hsc;
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 3)
imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel(const void* const* d_slots_layer, const int32_t* d_ids, float* h_buf, int n, int rr) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = (R == 2) ? 2 : 4;
    constexpr int kMaxSlots = R * 8;
    constexpr int kSxWords = (R == 2) ? 528 : 544;
    const int tid = int(threadIdx.x), a = int(blockIdx.y);
    const bool is_sh = HAS_SHARED && (a == rr);
    __shared__ union {
        int32_t s_ti[kMaxSlots];
        struct { uint32_t sx[kSxWords]; uint32_t sxs[kSubR * 8]; } work;
        struct { float sfg[kSubR * 32]; float sfu[kSubR * 32]; } sp;
    } sm;
    __shared__ uint32_t s_park[6];
    if constexpr (HAS_SHARED) {
        if (is_sh) {
            return;
        }
    }
    if (tid < rr) sm.s_ti[tid] = d_ids[tid];
    __syncthreads();
    const int tok = a >> 3, slot = a & 7;
    const int eid = sm.s_ti[a];
    if (eid < 0) return;
    for (int idx = 0; idx < tok * 8; ++idx) { if (sm.s_ti[idx] == eid) return; }
    const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);
    if (!exp_base) return;
    __syncthreads();
    if (tid == 0) s_park[0] = uint32_t(eid);
    if constexpr (R == 2) {
        sm.work.sx[tid] = 0u;
        __syncthreads();
        for (int pass = 0; pass < 2; ++pass) {
            for (int lc = 0; lc < 4; ++lc) {
                u3_dp12_u4_rN<2, 264>(0, 0, 0, sm.work.sx, 0, 2, ag0, ag1, ag2, ag3);
                asm volatile("" ::: "memory");
                u3_dp12_u4_rN<2, 264>(0, 0, 0, sm.work.sx, 0, 2, au0, au1, au2, au3);
            }
            if (pass == 0) { __syncthreads(); sm.work.sx[tid] = 1u; __syncthreads(); }
        }
        const uint32_t xs0 = sm.work.sxs[0]; (void)xs0;
        __syncthreads();
        if (half == 1 && k4 == 0) { sm.sp.sfg[0] = 0.0f; sm.sp.sfu[0] = 0.0f; }
        __syncthreads();
        if (half == 0 && k4 == 0) { h_buf[0] = sm.sp.sfg[0]; }
    } else {
        for (int off = 0; off < cnt; off += kSubR) {
            sm.work.sx[tid] = 0u;
            __syncthreads();
            for (int pass = 0; pass < 4; ++pass) {
                if (pass > 0) { __syncthreads(); sm.work.sx[tid] = 1u; __syncthreads(); }
                u3_dp12_u4_rN<4, 136>(0, 0, 0, sm.work.sx, 0, 4, ag0, ag1, ag2, ag3);
                asm volatile("" ::: "memory");
                u3_dp12_u4_rN<4, 136>(0, 0, 0, sm.work.sx, 0, 4, au0, au1, au2, au3);
            }
            const uint32_t xs0 = sm.work.sxs[0]; (void)xs0;
            __syncthreads();
            if (half == 1 && k4 == 0) { sm.sp.sfg[0] = 0.0f; sm.sp.sfu[0] = 0.0f; }
            __syncthreads();
            if (half == 0 && k4 == 0) { h_buf[0] = sm.sp.sfg[0]; }
            if constexpr (R == 8) { if (off + kSubR < cnt) __syncthreads(); }
        }
    }
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 3)
imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(const void* const* d_slots_layer, const int32_t* d_ids, float* d_buf, int n, int rr) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = (R == 2) ? 2 : 4;
    constexpr int kMaxSlots = R * 8;
    const int tid = int(threadIdx.x), a = int(blockIdx.y), bx = int(blockIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);
    __shared__ union {
        int32_t s_ti[kMaxSlots];
        struct {
            uint32_t sh[kSubR * 130];
            union { float s_wmax[8]; uint32_t s_wsum[8]; } rw;
            float hsc[kSubR];
            uint32_t shs[kSubR * 2];
        } work;
    } sm;
    __shared__ uint32_t s_park[6];
    if constexpr (HAS_SHARED) {
        if (is_sh) {
            u3_quant_h512_256t(sh_h_buf, sm.work.sh, sm.work.rw.s_wmax, sm.work.rw.s_wsum, tid, false, hsc, shs0, shs1);
            const uint32_t hsu = shs0 + shs1; (void)hsu;
            return;
        }
    }
    if (tid < rr) sm.s_ti[tid] = d_ids[tid];
    __syncthreads();
    const int eid = sm.s_ti[a];
    if (eid < 0) return;
    __syncthreads();
    const int sub = tid >> 7, l128 = tid & 127, r = l128 >> 1, k2 = l128 & 1;
    const int b64 = bx * 2 + sub;
    for (int off = 0; off < cnt; off += kSubR) {
        u3_quant_h512_256t(h_buf, sm.work.sh, sm.work.rw.s_wmax, sm.work.rw.s_wsum, tid, true, hsc, shs0, shs1);
        __syncthreads();
        uint32_t w0 = wp[0], w1 = wp[128u], w2 = wp[256u];
        for (int ch = 0; ch < 8; ++ch) {
            u3_dp12_u4_rN<kSubR, 130>(w0, w1, w2, sm.work.sh, k2 * 65 + ch * 8, m_sub, a0, a1, a2, a3);
            if (ch + 1 < 8) { w0 = wp[384u]; w1 = wp[512u]; w2 = wp[640u]; }
        }
        const uint32_t shs_k = sm.work.shs[0 * 2 + k2];
        float f = float(int32_t((a0 << 1) - ((m >> 16) << 8) - shs_k * 7u + 256u * 896u));
        f += __shfl_xor_sync(0xffffffffu, f, 1);
        if (k2 == 0) d_buf[b64 * 64 + r] = f * sm.work.hsc[0];
        if constexpr (R == 8) { if (off + kSubR < cnt) __syncthreads(); }
    }
}

template <int R>
static inline void imma_launch_u3_moe_dedup_rN(int n, int rr) {
    if (do_inline_route) {
        imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(rl, n_expert, d_ids, d_wts);
    }
    imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true><<<dim3(16, y_gu), 256, 0, st>>>(d_slots_layer, ids_use, h_buf, n, rr);
    imma_u3_moe_decode_down_fw256_dedup_rN_inline_q512_kernel<R, true><<<dim3(info.n_embd / 128, y_dn), 256, 0, st>>>(d_slots_layer, ids_use, d_buf, n, rr);
}

bool imma_u4_moe_decode(const ImmaU4ExpertLayer& info, int n) {
    if (info.is_u3) {
        if (append_sh && shared_append->w_down->is_u3) return false;
        if (run_sh_gu && (shared_append->w_gate->is_u3 || shared_append->w_up->is_u3)) return false;
        const bool sh_out_al16 = (!append_sh || ((reinterpret_cast<uintptr_t>(shared_append->sh_out) & 15u) == 0u));
        if (imma_musa_moe_dedup_enabled() && (n >= 2 && n <= 8) && ((info.n_embd & 127) == 0) && sh_out_al16) {
            if (n == 2) imma_launch_u3_moe_dedup_rN<2>(n, rr);
            else if (n <= 4) imma_launch_u3_moe_dedup_rN<4>(n, rr);
            else imma_launch_u3_moe_dedup_rN<8>(n, rr);
            return true;
        }
        if ((imma_musa_moe_down_mode() != 0) && ((info.n_embd & 127) == 0) && sh_out_al16) {
            imma_u3_moe_decode_down_fw256_r128_inline_q512_kernel<true><<<dim3(info.n_embd / 128, y_cnt), 256, 0, st>>>(d_slots_layer, info.n_embd, rr);
        } else {
            imma_u3_moe_decode_down_fw512_inline_q512_kernel<true><<<dim3(info.n_embd / 256, y_cnt), 512, 0, st>>>(0);
        }
        return true;
    }
    return false;
}
"""

# Style B: Different identifier names, alternative equivalent expressions (% 128, bitshifts, unconditional cross-chunk sync, separate union/struct styles)
GOLDEN_STYLE_B = (
    GOLDEN_STYLE_A
    .replace("s_wmax", "u_wmax")
    .replace("s_wsum", "u_wsum")
    .replace("s_park", "park_meta")
    .replace("kSubR", "kRowsPerChunk")
    .replace("kMaxSlots", "kSlotCap")
    .replace("constexpr int kSxWords = (R == 2) ? 528 : 544;", "constexpr int kRowStrideB = (R == 2) ? (8 * 33) : (8 * 17); constexpr int kSxWords = kRowsPerChunk * kRowStrideB;")
    .replace("((info.n_embd & 127) == 0)", "(info.n_embd % 128 == 0)")
    .replace("const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[eid]);\n    if (!exp_base) return;", "if (!d_slots_layer[eid]) return;")
    .replace("bx * 2 + sub", "(bx << 1) + sub")
    .replace("if constexpr (R == 8) { if (off + kRowsPerChunk < cnt) __syncthreads(); }", "__syncthreads();")
    .replace("sm.work.shs[0 * 2 + k2]", "(k2 == 0) ? sm.work.shs[0] : sm.work.shs[1]")
)


def _mutate_once(src: str, old: str, new: str) -> str:
    assert old in src, f"Mutant anchor not found: {old!r}"
    return src.replace(old, new, 1)


MUTANTS: List[Tuple[str, str, callable]] = [
    ("M01_R01_DROP_WMAX_WSUM_WAR_SYNC", "R01.wmax_wsum_war",
     lambda s: _mutate_once(s, "const float row_amax = u4_block_max_256_shfl(fmaxf(fabsf(v2.x), fabsf(v2.y)), s_wmax);\n    __syncthreads();",
                            "const float row_amax = u4_block_max_256_shfl(fmaxf(fabsf(v2.x), fabsf(v2.y)), s_wmax);")),
    ("M02_R01_DROP_PAD65_LAYOUT", "R01.pad65_layout",
     lambda s: _mutate_once(s, "sh[pad65 ? ((tid >> 7) * 65 + ((tid >> 1) & 63)) : (tid >> 1)]", "sh[tid >> 1]")),
    ("M03_R01_DROP_ZERO_ROW_0X8080", "R01.zero_row",
     lambda s: _mutate_once(s, "uint32_t pair16 = 0x8080u;", "uint32_t pair16 = 0u;")),
    ("M04_R02_DROP_2DEEP_PREFETCH", "R02.prefetch_2deep",
     lambda s: _mutate_once(s, "if (ch + 1 < 8) { w0 = wp[384u]; w1 = wp[512u]; w2 = wp[640u]; }", "/* no prefetch */")),
    ("M05_R02_DROP_SHARED_EARLY_EXIT", "R02.shared_early_exit",
     lambda s: _mutate_once(s, "if constexpr (HAS_SHARED) {\n        if (is_sh) { const uint32_t hsu = shs0 + shs1; (void)hsu; return; }\n    }", "")),
    ("M06_R02_INJECT_LOCAL_ARRAY_LMEM", "R02.lmem",
     lambda s: _mutate_once(s, "uint32_t acc = 0u;", "uint32_t acc = 0u; float spill[16] = {};")),
    ("M07_R03_GU_SMEM_BREACH_3KB_CLIFF", "R03.smem_r8",
     lambda s: _mutate_once(s, "__shared__ uint32_t s_park[6];", "__shared__ uint32_t s_park[6]; __shared__ int32_t s_extra[64];")),
    ("M08_R03_GU_LOCAL_ARRAY_LMEM", "R03.lmem",
     lambda s: _mutate_once(s, "const int tok = a >> 3, slot = a & 7;", "const int tok = a >> 3, slot = a & 7; uint32_t tmp[8] = {};")),
    ("M09_R03_GU_GLOBAL_ATOMIC", "R03.atomic",
     lambda s: _mutate_once(s, "if (tid == 0) s_park[0] = uint32_t(eid);", "if (tid == 0) atomicAdd(&s_park[0], 1u);")),
    ("M10_R03_GU_MISSING_NULL_GUARD", "R03.null_neg_guard",
     lambda s: _mutate_once(s, "if (!exp_base) return;", "/* no null guard */")),
    ("M11_R04_GU_DROP_ASM_BARRIER", "R04.gu_asm_barrier",
     lambda s: s.replace('asm volatile("" ::: "memory");', "")),
    ("M12_R04_GU_DROP_WAR1_STI_TO_SX", "R04.war1_sti_to_sx",
     lambda s: _mutate_once(s, "if (!exp_base) return;\n    __syncthreads();", "if (!exp_base) return;")),
    ("M13_R04_GU_DROP_WAR3_R2_SXS_TO_SP", "R04.war3_r2_sxs_to_sp",
     lambda s: _mutate_once(s, "const uint32_t xs0 = sm.work.sxs[0]; (void)xs0;\n        __syncthreads();\n        if (half == 1 && k4 == 0)",
                            "const uint32_t xs0 = sm.work.sxs[0]; (void)xs0;\n        if (half == 1 && k4 == 0)")),
    ("M14_R04_GU_DROP_WAR4_R8_CROSS_CHUNK", "R04.war4_r8_cross_chunk",
     lambda s: _mutate_once(s, "if (half == 0 && k4 == 0) { h_buf[0] = sm.sp.sfg[0]; }\n            if constexpr (R == 8) { if (off + kSubR < cnt) __syncthreads(); }",
                            "if (half == 0 && k4 == 0) { h_buf[0] = sm.sp.sfg[0]; }")),
    ("M15_R05_DN_SMEM_BREACH_3KB_CLIFF", "R05.smem_r8",
     lambda s: _mutate_once(s, "float hsc[kSubR];\n            uint32_t shs[kSubR * 2];\n        } work;\n    } sm;\n    __shared__ uint32_t s_park[6];",
                            "float hsc[kSubR];\n            uint32_t shs[kSubR * 2];\n        } work;\n    } sm;\n    __shared__ uint32_t s_park[6]; __shared__ int32_t s_extra_dn[64];")),
    ("M16_R05_DN_SHARED_PAD65_TRUE_BUG", "R05.shared_pad65_false",
     lambda s: _mutate_once(s, "u3_quant_h512_256t(sh_h_buf, sm.work.sh, sm.work.rw.s_wmax, sm.work.rw.s_wsum, tid, false, hsc, shs0, shs1);",
                            "u3_quant_h512_256t(sh_h_buf, sm.work.sh, sm.work.rw.s_wmax, sm.work.rw.s_wsum, tid, true, hsc, shs0, shs1);")),
    ("M17_R05_DN_DROP_WAR1_STI_TO_SH", "R05.war1_sti_to_sh",
     lambda s: _mutate_once(s, "if (eid < 0) return;\n    __syncthreads();\n    const int sub",
                            "if (eid < 0) return;\n    const int sub")),
    ("M18_R05_DN_WRONG_STRIDE_128", "R05.u3_dp12_stride130",
     lambda s: _mutate_once(s, "u3_dp12_u4_rN<kSubR, 130>", "u3_dp12_u4_rN<kSubR, 128>")),
    ("M19_R05_DN_DROP_R8_CROSS_CHUNK_WAR", "R05.r8_cross_chunk_war",
     lambda s: _mutate_once(s, "if (k2 == 0) d_buf[b64 * 64 + r] = f * sm.work.hsc[0];\n        if constexpr (R == 8) { if (off + kSubR < cnt) __syncthreads(); }",
                            "if (k2 == 0) d_buf[b64 * 64 + r] = f * sm.work.hsc[0];")),
    ("M20_R06_LAUNCH_MISSING_PREROUTE", "R06.launch_preroute",
     lambda s: _mutate_once(s, "imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(rl, n_expert, d_ids, d_wts);", "")),
    ("M21_R06_DISPATCH_DROP_DEDUP_ENV", "R06.dedup_env_guard",
     lambda s: _mutate_once(s, "imma_musa_moe_dedup_enabled() && ", "")),
    ("M22_R06_DISPATCH_DROP_SH_OUT_ALIGN16", "R06.sh_out_align16_guard",
     lambda s: _mutate_once(s, "((reinterpret_cast<uintptr_t>(shared_append->sh_out) & 15u) == 0u)", "true")),
    ("M23_R06_DISPATCH_DROP_DOWN_MODE_FALLBACK", "R06.down_mode_guard",
     lambda s: _mutate_once(s, "(imma_musa_moe_down_mode() != 0) && ", "")),
    ("M24_R07_DELETE_LEGACY_FW512_FENCE", "R07.imma_u3_moe_decode_down_fw512_inline_q512_kernel",
     lambda s: _mutate_once(s, "imma_u3_moe_decode_down_fw512_inline_q512_kernel(", "imma_u3_moe_decode_down_removed(")),
    ("M25_R01_DROP_TRAILING_WSUM_WAR_SYNC", "R01.wsum_to_next_wmax_war",
     lambda s: _mutate_once(s, "out_shs1 = (s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]);\n    __syncthreads();",
                            "out_shs1 = (s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]);")),
]


# ============================================================================
# Section 4: Unit Tests (CCT Oracle + 8 Witnesses + Meta-QA + Live Repo Audit)
# ============================================================================

class TestWaveM10B2BU3Dedup(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.n_exp = 16
        cls.n_ff_sub = 4
        cls.n_embd_sub = 4
        cls.experts, cls.shared = make_synthetic_layer(20261211, cls.n_exp, cls.n_ff_sub, cls.n_embd_sub)
        cls.experts_with_null = dict(cls.experts)
        cls.experts_with_null[15] = None

    def _build_case(self, n: int, mode: str, seed: int):
        rng = random.Random(seed)
        x_rows = [[rng.uniform(-1.5, 1.5) for _ in range(2048)] for _ in range(n)]
        rr = n * 8
        h_extra = [[rng.uniform(-1.0, 1.0) for _ in range(512)] for _ in range(rr + n)]
        clamp = 3.0

        if mode == "all_same":
            d_ids = [s for _ in range(n) for s in range(8)]
        elif mode == "partial_zipf":
            d_ids = [(s if (t & 1) == 0 else (s if s < 4 else (s + 4) % 12)) for t in range(n) for s in range(8)]
        elif mode == "all_disjoint":
            d_ids = [(t * 8 + s) % 14 for t in range(n) for s in range(8)]
        elif mode == "dup_within_tok":
            # Same token selects eid=3 twice in slots 1 and 5 -> intra-token dup must NOT be dropped!
            d_ids = [[0, 3, 2, 4, 5, 3, 6, 7][s] if t == 0 else [3, 1, 2, 4, 5, 6, 7, 8][s] for t in range(n) for s in range(8)]
        elif mode == "null_and_neg":
            d_ids = [15 if s == 0 else (-1 if s == 7 else ((s + t) % 10)) for t in range(n) for s in range(8)]
        elif mode == "zero_h_row":
            x_rows = [[0.0] * 2048 for _ in range(n)]
            h_extra = [[0.0] * 512 for _ in range(rr + n)]
            d_ids = [s for _ in range(n) for s in range(8)]
        elif mode == "clamp_extreme":
            x_rows = [[rng.choice([-40.0, 40.0]) for _ in range(2048)] for _ in range(n)]
            d_ids = [s % 6 for _ in range(n) for s in range(8)]
            clamp = 2.0
        else:
            raise ValueError(mode)
        return x_rows, d_ids, clamp, h_extra

    def test_01_cct_bit_exact_oracle_matrix(self) -> None:
        """Constrained Combinatorial Testing across n in {1,2,3,4,8} x HAS_SHARED x routing/edge modes."""
        # Table rows: (tag, n, has_shared, mode, use_null_table)
        cct_rows = [
            ("n1_sh1_base",        1, True,  "all_same",       False),
            ("n1_sh0_null_neg",    1, False, "null_and_neg",   True),
            ("n1_sh1_zero_row",    1, True,  "zero_h_row",     False),
            ("n2_sh1_all_same",    2, True,  "all_same",       False),
            ("n2_sh0_partial",     2, False, "partial_zipf",   False),
            ("n2_sh1_dup_intratok",2, True,  "dup_within_tok", False),
            ("n2_sh1_clamp_ext",   2, True,  "clamp_extreme",  False),
            ("n3_sh1_partial",     3, True,  "partial_zipf",   False),
            ("n3_sh0_null_neg",    3, False, "null_and_neg",   True),
            ("n4_sh1_all_same",    4, True,  "all_same",       False),
            ("n4_sh1_all_disjoint",4, True,  "all_disjoint",   False),
            ("n4_sh0_zero_row",    4, False, "zero_h_row",     False),
            ("n8_sh1_all_same_2ch",8, True,  "all_same",       False),  # cnt=8 -> 2 full 4-row chunks!
            ("n8_sh1_partial",     8, True,  "partial_zipf",   False),
            ("n8_sh0_dup_intratok",8, False, "dup_within_tok", False),
            ("n8_sh1_null_neg",    8, True,  "null_and_neg",   True),
        ]
        for idx, (tag, n, has_sh, mode, use_null) in enumerate(cct_rows):
            with self.subTest(case=tag):
                exp_tbl = self.experts_with_null if use_null else self.experts
                x_rows, d_ids, clamp, h_extra = self._build_case(n, mode, 1000 + idx)
                bh, bd, bsh_h, bsh_d = simulate_u3_moe_baseline(
                    exp_tbl, self.shared, x_rows, d_ids, n, has_sh, clamp, h_extra
                )
                mh, md, msh_h, msh_d, stats = simulate_u3_moe_m10b2b(
                    exp_tbl, self.shared, x_rows, d_ids, n, has_sh, clamp, h_extra
                )
                # 0-ULP exact equality on every routed & shared output!
                self.assertEqual(mh, bh, f"{tag}: GU routed mismatch vs baseline")
                self.assertEqual(md, bd, f"{tag}: Down routed mismatch vs baseline")
                self.assertEqual(msh_h, bsh_h, f"{tag}: GU shared mismatch vs baseline")
                self.assertEqual(msh_d, bsh_d, f"{tag}: Down shared mismatch vs baseline")

                # Verify exact deduplicated weight-read counts
                k_sub_r = 1 if n == 1 else (2 if n == 2 else 4)
                expected_sh_reads = (math.ceil(n / k_sub_r) if has_sh else 0)
                self.assertEqual(stats["gu_sh_reads"], expected_sh_reads, f"{tag}: GU shared read count")
                self.assertEqual(stats["dn_sh_reads"], expected_sh_reads, f"{tag}: Down shared read count")
                if mode == "all_same" and n >= 2:
                    # 8 unique experts, each read ceil(n / k_sub_r) times (NEVER 8*n times!)
                    exp_routed_reads = 8 * math.ceil(n / k_sub_r)
                    self.assertEqual(stats["gu_routed_reads"], exp_routed_reads, f"{tag}: GU dedup read count")
                    self.assertEqual(stats["dn_routed_reads"], exp_routed_reads, f"{tag}: Down dedup read count")
                if mode == "zero_h_row":
                    sh_q, hsc, s0, s1 = u3_quant_h512_256t_sim([0.0] * 512, pad65=True)
                    self.assertEqual((hsc, s0, s1), (0.0, 32768, 32768))
                    self.assertTrue(all(sh_q[k * 65 + j] == 0x80808080 for k in (0, 1) for j in range(64)))

    def test_02_adversarial_counterexample_witnesses(self) -> None:
        """8 concrete adversarial failure witnesses proving why every barrier/layout rule is load-bearing."""
        # W01: s_ti -> sx WAR corruption on R=2
        x2, ids2, cl2, he2 = self._build_case(2, "all_same", 2001)
        bh2, bd2, _, _ = simulate_u3_moe_baseline(self.experts, self.shared, x2, ids2, 2, True, cl2, he2)
        mh_w1, _, _, _, _ = simulate_u3_moe_m10b2b(self.experts, self.shared, x2, ids2, 2, True, cl2, he2, SimFaults(bug_s_ti_sx_war=True))
        self.assertNotEqual(mh_w1, bh2, "W01 witness failed to falsify missing s_ti->sx WAR barrier")

        # W02: sxs -> sp WAR corruption on R=2
        mh_w2, _, _, _, _ = simulate_u3_moe_m10b2b(self.experts, self.shared, x2, ids2, 2, True, cl2, he2, SimFaults(bug_sxs_sp_war=True))
        self.assertNotEqual(mh_w2, bh2, "W02 witness failed to falsify missing sxs->sp WAR barrier")

        # W03: R=8 cross-chunk WAR corruption (cnt=8 -> chunk 1 clobbers chunk 0)
        x8, ids8, cl8, he8 = self._build_case(8, "all_same", 2003)
        bh8, _, _, _ = simulate_u3_moe_baseline(self.experts, self.shared, x8, ids8, 8, True, cl8, he8)
        mh_w3, _, _, _, _ = simulate_u3_moe_m10b2b(self.experts, self.shared, x8, ids8, 8, True, cl8, he8, SimFaults(bug_r8_chunk_war=True))
        self.assertNotEqual(mh_w3, bh8, "W03 witness failed to falsify missing R=8 cross-chunk WAR barrier")

        # W04: pad65 misapplied to U4 Shared corrupts K[256..511]
        _, _, _, bsh_d2 = simulate_u3_moe_baseline(self.experts, self.shared, x2, ids2, 2, True, cl2, he2)
        _, _, _, msh_w4, _ = simulate_u3_moe_m10b2b(self.experts, self.shared, x2, ids2, 2, True, cl2, he2, SimFaults(bug_pad65_shared=True))
        self.assertNotEqual(msh_w4, bsh_d2, "W04 witness failed to falsify pad65=true on U4 Shared")

        # W05: shs0 / shs1 swapped across k2=0/1 on asymmetric h_buf
        he_asym = [[1.5 if j < 256 else -0.2 for j in range(512)] for _ in range(18)]
        _, bd_asym, _, _ = simulate_u3_moe_baseline(self.experts, self.shared, x2, ids2, 2, True, cl2, he_asym)
        _, md_w5, _, _, _ = simulate_u3_moe_m10b2b(self.experts, self.shared, x2, ids2, 2, True, cl2, he_asym, SimFaults(bug_swap_shs01=True))
        self.assertNotEqual(md_w5, bd_asym, "W05 witness failed to falsify swapped shs0/shs1")

        # W06: SMEM cliff breach (> 3,072 B ELF) if s_ti[64] is placed outside union
        raw_breach = 4 * 8 * 17 * 4 + 4 * 8 * 4 + 64 * 4  # sx(2176) + sxs(128) + s_ti_outside(256) = 2560 B
        self.assertGreater(raw_breach + MCC_META_OVERHEAD_B, ELF_SMEM_CLIFF_B, "W06 must prove cliff breach")

        # W07: s_wmax -> s_wsum union WAR corruption in u3_quant_h512_256t
        _, md_w7, _, _, _ = simulate_u3_moe_m10b2b(self.experts, self.shared, x2, ids2, 2, True, cl2, he2, SimFaults(bug_wmax_wsum_war=True))
        self.assertNotEqual(md_w7, bd2, "W07 witness failed to falsify missing s_wmax->s_wsum WAR barrier")

        # W08: Intra-token duplicate slot erroneously merged/dropped leaves slot 5 at 0.0
        xd, idsd, cld, hed = self._build_case(2, "dup_within_tok", 2008)
        bhd, _, _, _ = simulate_u3_moe_baseline(self.experts, self.shared, xd, idsd, 2, False, cld, hed)
        mhd_w8, _, _, _, _ = simulate_u3_moe_m10b2b(self.experts, self.shared, xd, idsd, 2, False, cld, hed, SimFaults(bug_merge_intra_tok=True))
        self.assertEqual(mhd_w8[5], [0.0] * self.n_ff_sub)
        self.assertNotEqual(mhd_w8[5], bhd[5], "W08 witness failed to falsify intra-token dup drop bug")

    def test_03_meta_qa_heterogeneous_goldens_zero_fp(self) -> None:
        """2 heterogeneous valid C++ styles MUST pass static contract audit with 0 false positives."""
        for label, src in [("StyleA", GOLDEN_STYLE_A), ("StyleB", GOLDEN_STYLE_B)]:
            errs, rep = audit_wave_m10b2b_source(src)
            self.assertEqual(errs, [], f"Meta-QA false positive on {label}: {errs}")
            for r_val in (2, 4, 8):
                self.assertLessEqual(rep["u3_gu_sk2_dedup"][r_val] + MCC_META_OVERHEAD_B, ELF_SMEM_CLIFF_B)
                self.assertLessEqual(rep["u3_down_fw256_dedup"][r_val] + MCC_META_OVERHEAD_B, ELF_SMEM_CLIFF_B)

    def test_04_meta_qa_24_mutants_100pct_kill(self) -> None:
        """All 24 targeted single-point mutants MUST be killed on their exact expected rule ID."""
        for mname, expected_rule, mut_fn in MUTANTS:
            with self.subTest(mutant=mname):
                msrc = mut_fn(GOLDEN_STYLE_A)
                errs, _ = audit_wave_m10b2b_source(msrc)
                rules = {r for r, _ in errs}
                self.assertIn(expected_rule, rules, f"Mutant {mname} survived! expected `{expected_rule}`, got {errs}")

    def test_05_live_repo_contract_audit(self) -> None:
        """Audit live `features/grouped-moe/src/imma_u4_experts.hip` against R01..R07 & 3 KiB ELF cliff."""
        with open(U4_HIP_PATH, "r", encoding="utf-8") as f:
            src = f.read()
        errs, rep = audit_wave_m10b2b_source(src)
        print(f"\n[Wave M10-B2B Live SMEM Estimate (+{MCC_META_OVERHEAD_B} B mcc meta vs {ELF_SMEM_CLIFF_B} B cliff)]:")
        for k, mp in rep.items():
            parts = ", ".join(f"R={r}: {b}B (ELF~{b + MCC_META_OVERHEAD_B}B)" for r, b in sorted(mp.items()))
            print(f"  {k}: {parts}")
        self.assertEqual(
            errs,
            [],
            f"Live repo `imma_u4_experts.hip` failed {len(errs)} Wave M10-B2B rule(s):\n"
            + "\n".join(f"  - [{r}] {msg}" for r, msg in errs),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
