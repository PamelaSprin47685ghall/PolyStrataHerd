#!/usr/bin/env python3
"""Wave L Slice L1A (HC 4-Stream U8/U4 + Router 32-CTA SK8) Adversarial TDD Test & Contract Audit.

Targets `features/grouped-moe/src/imma_repack.hip` optimizations for 2x MTT S80 (mp_21):
  1. `imma_gr_fused_norm_down_20x4x256_kernel` (IS_U4=false & true): 2-deep register software prefetch
  2. `imma_gr_fused_moe_combine_norm_down` upgrade: 64-CTA x 512T Split-K=8 + 2-deep prefetch
  3. `imma_gr_finish_up_gate_mean` upgrade: 64-CTA x 256T (2-streams-per-half + 0-VGPR ping-pong 2-deep)
  4. `imma_u8_router_shgate_inline_r1_kernel` upgrade: 32-CTA SK8 + CTA 0 piggybacked sh_gate + 2-deep

Ordered requirement set (N = 12):
  R1  [NormDown-2Deep-Math-OOB]: Guarded Python simulation of `imma_gr_fused_norm_down_20x4x256_kernel`
      across U8 (k64_seg=32, 8 steps) and U4 (k128_seg=16, 4 steps), WRITE_PREV={F,T},
      w_smooth={None, 100x outlier}, zero/extreme inputs proves 100% bit-exact parity with 1-deep,
      ZERO OOB reads past kt_beg+k_seg-1, and gr_xn written ONLY by sub_g==0 without smooth pollution.
  R2  [NormDown-Contract]: Source contract confirms BOTH IS_U4 and U8 branches implement 2-deep prefetch
      with strict tail guards (`kt + 4 < k128_seg` / `kt + 4 < k64_seg`), preserve unscaled gr_xn write
      by sub_g==0, stay under `#if defined(__MUSA_BUILD__)`, and declare 0 local arrays (0 B LMEM).
  R3  [MoeCombine-64CTA-SK8-Math-OOB]: Guarded simulation of 64-CTA x 512T SK8 (`sub_g=0..n_pad/16-1`,
      `b64=sub_g>>2, sub=sub_g&3, lane64=tid&63, k_sub=tid>>6`) proves 1-to-1 coverage of 0..n_pad-1
      matching `20x4x256` Contig64 addresses byte-for-byte, exclusive writes (`comb_out` iff
      `sub_g==0 && ks==0`, `gr_xn` iff `sub_g==0`), ZERO OOB on U8 (4 steps) & U4 (2 steps) 2-deep
      (`kt + 8 < k_seg`), and bit-exact 8-way sr_a/sr_w reduction vs 4-way baseline.
  R4  [MoeCombine-Contract]: Launch `pgrid` upgraded to `n_pad / 16` (64 CTAs for n_pad=256), kernel uses
      512T SK8 (`tid >> 6`, `tid & 63`, `+= 8`), guarded 2-deep prefetch in BOTH U4 & U8, full 8-way
      reduction (`tid < 16`, stride 16, 8 terms), `partials` offset `* 16 + tid`, exclusive `comb_out`/
      `gr_xn` guards, and 0 local arrays.
  R5  [FinishUp-64CTA-Math-OOB]: Guarded simulation of 64-CTA x 256T (`b32=0..63`, `half=tid>>7`,
      `l128=tid&127`, `b64=b32>>1`, `loff=(b32&1)*128+l128`) proves exact Contig64 address identity
      with 32-CTA baseline across `hc_lr in {128, 192, 256}` & `IS_U4_UP in {F, T}` (specifically
      hammering single-step `IS_U4_UP=T, hc_lr=128 -> k128=1` and odd-step `IS_U4_UP=F, hc_lr=192 ->
      k64=3`), ZERO OOB on both strided and ping-pong 2-deep schedules, exact `UPDATE_R` coverage of all
      4*2048=8192 floats (write count strictly 1 via `tid < 128` + `s_ao[32]`), exclusive `b32==0`
      writes for `out_inj`/`gr_lo`, and exact `half=1 -> SMEM[32] -> half=0` merge for `out_mixed`.
  R6  [FinishUp-Contract]: Launch `ugrid` upgraded to 64 CTAs, kernel uses `half = tid >> 7`,
      `l128 = tid & 127`, Contig64 `(b32 >> 1)` / `(b32 & 1) * 128`, guarded 2-deep prefetch in BOTH
      IS_U4_UP & U8 (`kt + 1 < k128` / `kt + 1 < k64`), `s_ao[32]` + `if (tid < 128)` for `UPDATE_R`,
      exclusive `b32 == 0` guards, `half=1 -> s_mix[32] -> __syncthreads() -> half=0` merge, and
      0 local arrays.
  R7  [Router-32CTA-SK8-Math-OOB]: Guarded simulation of 32-CTA SK8 (`n_b8=(n_expert+7)>>3`,
      `b64=blk>>3, sub16=(blk>>1)&3, sub8=blk&1, lane32=tid&31, k_sub=tid>>5`) across
      `n_expert in {12, 64, 128, 250, 256}`, `SHGATE_BF16 in {F, T}`, `xn_u32_out in {None, valid}`
      proves exact 0..n_expert-1 coverage, ZERO OOB on 2-deep (`kt + 8 < 32`) and non-multiple-of-8
      tails (`n_expert=12, 250`), bit-exact `rl_out`/`sg_out`/`xn_u32_out` parity vs 17-CTA SK4, and
      CTA 0 executes `sh_gate -> __syncthreads() -> inline_quant -> rows 0..7` without early return.
  R8  [Router-Contract]: Launch for `rows == 1` uses 32-CTA grid (`n_out >> 3` or `(n_out + 7) >> 3`)
      WITHOUT corrupting `rows >= 2` (`rN` keeps `(n_out >> 4) + 1`); `imma_u8_router_shgate_inline_r1_kernel`
      removes legacy `blk == n_b16` branch, piggybacks `sh_gate` on `blk == 0` followed by
      `__syncthreads()` and NO early return, uses SK8 (`tid >> 5`, `tid & 31`, `+= 8`), guarded 2-deep
      (`kt + 8 < 32`), 8-way reduction (`tid < 8`, `blk * 8 + tid`), `mr < n_expert` bounds check, and
      0 local arrays.
  R9  [Falsifying-Counterexamples]: Deliberately buggy implementations (unguarded tail prefetch,
      k128=1 OOB, missing `tid < 128`, partial 4-way reduction, missing `mr < n_expert`, CTA 0 early
      return, duplicate CTA writes) are all caught deterministically by the guarded simulator.
  R10 [MUSA-Isolation-And-0LMEM]: All 4 target kernels live strictly inside `#if defined(__MUSA_BUILD__)`
      and declare 0 non-`__shared__` local stack arrays (0 B/thread LMEM invariant).
  R11 [Source-Contract-Audit]: Full comment-stripped static contract verification against live
      `features/grouped-moe/src/imma_repack.hip`.
  R12 [Adversarial-Mutations]: 16 negative mutations targeting classic DevOps shortcuts/typos all fail
      `check_source_contracts` loudly (zero silent escapes).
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
HIP_PATH = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"


# ---------------------------------------------------------------------------
# Guarded Memory & Precision Helpers (Catch 1-Element OOB & Multi-CTA Races)
# ---------------------------------------------------------------------------

class GuardedBuffer:
    """Bounds-checked buffer that traps any OOB read/write and counts per-slot writes."""

    def __init__(self, data: list, name: str):
        self._data = list(data)
        self.name = name
        self.read_count = 0
        self.write_counts = [0] * len(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def read(self, idx: int):
        if idx < 0 or idx >= len(self._data):
            raise IndexError(f"OOB READ on {self.name}: idx={idx}, valid=[0, {len(self._data) - 1}]")
        self.read_count += 1
        return self._data[idx]

    def write(self, idx: int, val) -> None:
        if idx < 0 or idx >= len(self._data):
            raise IndexError(f"OOB WRITE on {self.name}: idx={idx}, valid=[0, {len(self._data) - 1}]")
        self._data[idx] = val
        self.write_counts[idx] += 1

    def raw(self) -> list:
        return self._data


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_to_bf16_u16(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", f32(x)))[0]
    return (u >> 16) & 0xFFFF


def bf16_u16_to_f32(h: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (h & 0xFFFF) << 16))[0]


def f32_to_fp16_u16(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(x)))[0]


def fp16_u16_to_f32(h: int) -> float:
    return f32(struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0])


def round_to_nearest_even_int(x: float) -> int:
    """Matches CUDA/MUSA __float2int_rn (round half to even)."""
    return int(round(f32(x)))


def dp4a_u8(a_u32: int, b_u32: int, acc: int) -> int:
    return (
        acc
        + (a_u32 & 0xFF) * (b_u32 & 0xFF)
        + ((a_u32 >> 8) & 0xFF) * ((b_u32 >> 8) & 0xFF)
        + ((a_u32 >> 16) & 0xFF) * ((b_u32 >> 16) & 0xFF)
        + ((a_u32 >> 24) & 0xFF) * ((b_u32 >> 24) & 0xFF)
    ) & 0xFFFFFFFF


def pack4_u8(vals: list[float], qinv: float) -> tuple[int, int]:
    """Matches pack4_u8_from_f4: quantize 4 floats to unsigned [1..255] centered at 128."""
    word = 0
    lsum = 0
    for i in range(4):
        q = max(-127, min(127, round_to_nearest_even_int(vals[i] * qinv))) + 128
        word |= (q & 0xFF) << (8 * i)
        lsum += q
    return word, lsum


def pack_contig64_u8(w_q: list[list[int]], n_out: int, n_in: int) -> list[tuple[int, int, int, int]]:
    """Pack uint8 matrix [n_out][n_in] into Contig64 uint4 array [n_out/64][n_in/64][4][64]."""
    assert (n_out % 64) == 0 and (n_in % 64) == 0
    k64 = n_in // 64
    total = (n_out // 64) * k64 * 256
    buf = [(0, 0, 0, 0)] * total
    for b64 in range(n_out // 64):
        for kt in range(k64):
            for sub in range(4):
                for lane64 in range(64):
                    r16 = lane64 >> 2
                    k4 = lane64 & 3
                    r = b64 * 64 + sub * 16 + r16
                    words = []
                    for ks in range(4):
                        c0 = kt * 64 + ks * 16 + k4 * 4
                        w = (
                            (w_q[r][c0] & 0xFF)
                            | ((w_q[r][c0 + 1] & 0xFF) << 8)
                            | ((w_q[r][c0 + 2] & 0xFF) << 16)
                            | ((w_q[r][c0 + 3] & 0xFF) << 24)
                        )
                        words.append(w)
                    idx = ((b64 * k64 + kt) * 4 + sub) * 64 + lane64
                    buf[idx] = (words[0], words[1], words[2], words[3])
    return buf


def pack_contig64_u4(w_q: list[list[int]], n_out: int, n_in: int) -> list[tuple[int, int, int, int]]:
    """Pack uint4 [0..15] matrix [n_out][n_in] into Contig64 U4 uint4 array [n_out/64][n_in/128][4][64]."""
    assert (n_out % 64) == 0 and (n_in % 128) == 0
    k128 = n_in // 128
    total = (n_out // 64) * k128 * 256
    buf = [(0, 0, 0, 0)] * total
    for b64 in range(n_out // 64):
        for kt in range(k128):
            for sub in range(4):
                for lane64 in range(64):
                    r16 = lane64 >> 2
                    k4 = lane64 & 3
                    r = b64 * 64 + sub * 16 + r16
                    words = []
                    for g in range(4):
                        c_lo = kt * 128 + (2 * g) * 16 + k4 * 4
                        c_hi = kt * 128 + (2 * g + 1) * 16 + k4 * 4
                        w = 0
                        for b in range(4):
                            byte_v = (w_q[r][c_lo + b] & 0xF) | ((w_q[r][c_hi + b] & 0xF) << 4)
                            w |= byte_v << (8 * b)
                        words.append(w)
                    idx = ((b64 * k128 + kt) * 4 + sub) * 64 + lane64
                    buf[idx] = (words[0], words[1], words[2], words[3])
    return buf


def make_synth_u8_matrix(n_out: int, n_in: int, seed: int) -> tuple[list[tuple[int, int, int, int]], list[int]]:
    """Direct Contig64 U8 uint4 synthesis with exact per-row w_sums (mathematically identical to pack_contig64_u8)."""
    assert (n_out % 64) == 0 and (n_in % 64) == 0
    rng = random.Random(seed)
    k64 = n_in // 64
    total = (n_out // 64) * k64 * 256
    buf = [(0, 0, 0, 0)] * total
    w_sums = [0] * n_out
    getbits = rng.getrandbits
    for b64 in range(n_out // 64):
        r_base = b64 * 64
        for kt in range(k64):
            tile_base = (b64 * k64 + kt) * 256
            for loff in range(256):
                r = r_base + (loff >> 2)
                w0 = getbits(32) | 0x01010101
                w1 = getbits(32) | 0x01010101
                w2 = getbits(32) | 0x01010101
                w3 = getbits(32) | 0x01010101
                buf[tile_base + loff] = (w0, w1, w2, w3)
                w_sums[r] += (
                    (w0 & 0xFF) + ((w0 >> 8) & 0xFF) + ((w0 >> 16) & 0xFF) + ((w0 >> 24) & 0xFF)
                    + (w1 & 0xFF) + ((w1 >> 8) & 0xFF) + ((w1 >> 16) & 0xFF) + ((w1 >> 24) & 0xFF)
                    + (w2 & 0xFF) + ((w2 >> 8) & 0xFF) + ((w2 >> 16) & 0xFF) + ((w2 >> 24) & 0xFF)
                    + (w3 & 0xFF) + ((w3 >> 8) & 0xFF) + ((w3 >> 16) & 0xFF) + ((w3 >> 24) & 0xFF)
                )
    return buf, w_sums


def make_synth_u4_matrix(n_out: int, n_in: int, seed: int) -> tuple[list[tuple[int, int, int, int]], list[int]]:
    """Direct Contig64 U4 uint4 synthesis with exact per-row w_sums (mathematically identical to pack_contig64_u4)."""
    assert (n_out % 64) == 0 and (n_in % 128) == 0
    rng = random.Random(seed)
    k128 = n_in // 128
    total = (n_out // 64) * k128 * 256
    buf = [(0, 0, 0, 0)] * total
    w_sums = [0] * n_out
    getbits = rng.getrandbits
    for b64 in range(n_out // 64):
        r_base = b64 * 64
        for kt in range(k128):
            tile_base = (b64 * k128 + kt) * 256
            for loff in range(256):
                r = r_base + (loff >> 2)
                w0, w1, w2, w3 = getbits(32), getbits(32), getbits(32), getbits(32)
                buf[tile_base + loff] = (w0, w1, w2, w3)
                s = 0
                for w in (w0, w1, w2, w3):
                    lo = w & 0x0F0F0F0F
                    hi = (w >> 4) & 0x0F0F0F0F
                    s += (
                        (lo & 0xF) + ((lo >> 8) & 0xF) + ((lo >> 16) & 0xF) + ((lo >> 24) & 0xF)
                        + (hi & 0xF) + ((hi >> 8) & 0xF) + ((hi >> 16) & 0xF) + ((hi >> 24) & 0xF)
                    )
                w_sums[r] += s
    return buf, w_sums


def sigmoid_f32(x: float) -> float:
    x = f32(x)
    if x >= 0.0:
        return f32(1.0 / (1.0 + math.exp(-x)))
    ex = math.exp(x)
    return f32(ex / (1.0 + ex))


def silu_f32(x: float) -> float:
    return f32(x * sigmoid_f32(x))


def quantize_2048_to_sx(vals: list[float]) -> tuple[list[int], float, int]:
    assert len(vals) == 2048
    amax = max(abs(v) for v in vals)
    if amax > 0.0:
        xsc = f32(amax * (1.0 / 127.0))
        qinv = f32(127.0 / amax)
        sx = [0] * 512
        xsu = 0
        for i in range(512):
            w, ls = pack4_u8(vals[i * 4 : i * 4 + 4], qinv)
            sx[i] = w
            xsu += ls
        return sx, xsc, xsu
    return [0x80808080] * 512, 0.0, 2048 * 128


def dp4a_u4_tile(wv: tuple[int, int, int, int], sx: list[int], xp_base: int, acc: int, wsum: int) -> tuple[int, int]:
    w0, w1, w2, w3 = wv
    for off, w in ((0, w0), (8, w1), (16, w2), (24, w3)):
        lo = w & 0x0F0F0F0F
        hi = (w >> 4) & 0x0F0F0F0F
        xlo = sx[xp_base + off]
        xhi = sx[xp_base + off + 4]
        acc += (
            (lo & 0xF) * (xlo & 0xFF) + ((lo >> 8) & 0xF) * ((xlo >> 8) & 0xFF)
            + ((lo >> 16) & 0xF) * ((xlo >> 16) & 0xFF) + ((lo >> 24) & 0xF) * ((xlo >> 24) & 0xFF)
            + (hi & 0xF) * (xhi & 0xFF) + ((hi >> 8) & 0xF) * ((xhi >> 8) & 0xFF)
            + ((hi >> 16) & 0xF) * ((xhi >> 16) & 0xFF) + ((hi >> 24) & 0xF) * ((xhi >> 24) & 0xFF)
        )
        wsum += (
            (lo & 0xF) + ((lo >> 8) & 0xF) + ((lo >> 16) & 0xF) + ((lo >> 24) & 0xF)
            + (hi & 0xF) + ((hi >> 8) & 0xF) + ((hi >> 16) & 0xF) + ((hi >> 24) & 0xF)
        )
    return acc & 0xFFFFFFFF, wsum & 0xFFFFFFFF


def dp4a_u8_tile(wv: tuple[int, int, int, int], sx: list[int], xp_base: int, acc: int, wsum: int) -> tuple[int, int]:
    w0, w1, w2, w3 = wv
    for off, w in ((0, w0), (4, w1), (8, w2), (12, w3)):
        xv = sx[xp_base + off]
        b0 = w & 0xFF
        b1 = (w >> 8) & 0xFF
        b2 = (w >> 16) & 0xFF
        b3 = (w >> 24) & 0xFF
        acc += b0 * (xv & 0xFF) + b1 * ((xv >> 8) & 0xFF) + b2 * ((xv >> 16) & 0xFF) + b3 * ((xv >> 24) & 0xFF)
        wsum += b0 + b1 + b2 + b3
    return acc & 0xFFFFFFFF, wsum & 0xFFFFFFFF


def u32_to_i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


# ---------------------------------------------------------------------------
# Part 1 (R1): `imma_gr_fused_norm_down_20x4x256_kernel` 2-deep vs 1-deep
# ---------------------------------------------------------------------------

def sim_norm_down_20x4x256(
    w_buf: GuardedBuffer,
    r_io: list[float],
    block_out: list[float] | None,
    prev_inj: list[float] | None,
    w_norm: list[float],
    w_smooth: list[int] | None,
    n_in: int,
    n_out_pad: int,
    is_u4: bool,
    write_prev: bool,
    use_2deep: bool,
    bug_unguarded_tail: bool = False,
    eps: float = 1e-6,
) -> tuple[GuardedBuffer, GuardedBuffer]:
    """Exact thread/CTA simulation of `imma_gr_fused_norm_down_20x4x256_kernel`."""
    gr_xn = GuardedBuffer([0.0] * (4 * 2048), "gr_xn")
    partials = GuardedBuffer([0.0] * (4 * n_out_pad), "partials")
    n_subg = n_out_pad // 16
    k_tiles = (n_in >> 7) if is_u4 else (n_in >> 6)
    k_seg = k_tiles >> 2

    for ks in range(4):
        stream_off = ks * 2048
        c = list(r_io[stream_off : stream_off + 2048])
        if write_prev:
            assert block_out is not None and prev_inj is not None
            gw = f32(2.0 * sigmoid_f32(prev_inj[ks] * 0.25))
            c = [f32(block_out[i] * gw + c[i]) for i in range(2048)]
        ss = sum(v * v for v in c)
        inv = f32(1.0 / math.sqrt(ss * (1.0 / 2048.0) + eps))
        x = [f32(c[i] * inv * w_norm[stream_off + i]) for i in range(2048)]
        if w_smooth is not None:
            q = [f32(x[i] * fp16_u16_to_f32(w_smooth[stream_off + i])) for i in range(2048)]
        else:
            q = x
        sx, xsc, xsu = quantize_2048_to_sx(q)
        kt_beg = ks * k_seg

        for sub_g in range(n_subg):
            b64 = sub_g >> 2
            sub = sub_g & 3
            if sub_g == 0:
                for i in range(2048):
                    gr_xn.write(stream_off + i, x[i])

            sr_a = [0] * 64
            sr_w = [0] * 64
            for k_sub in range(4):
                for r16 in range(16):
                    acc_row = 0
                    ws_row = 0
                    for k4 in range(4):
                        lane64 = (r16 << 2) | k4
                        wp_base = (b64 * k_tiles * 4 + sub) * 64 + lane64
                        acc = 0
                        wsum = 0
                        if not use_2deep:
                            for kt in range(k_sub, k_seg, 4):
                                wv = w_buf.read(wp_base + (kt_beg + kt) * 256)
                                xp_base = kt * (32 if is_u4 else 16) + k4
                                acc, wsum = (dp4a_u4_tile if is_u4 else dp4a_u8_tile)(wv, sx, xp_base, acc, wsum)
                        else:
                            cur = w_buf.read(wp_base + (kt_beg + k_sub) * 256)
                            for kt in range(k_sub, k_seg, 4):
                                nxt = None
                                if bug_unguarded_tail or (kt + 4 < k_seg):
                                    nxt = w_buf.read(wp_base + (kt_beg + kt + 4) * 256)
                                xp_base = kt * (32 if is_u4 else 16) + k4
                                acc, wsum = (dp4a_u4_tile if is_u4 else dp4a_u8_tile)(cur, sx, xp_base, acc, wsum)
                                if nxt is not None:
                                    cur = nxt
                        acc_row = (acc_row + acc) & 0xFFFFFFFF
                        ws_row = (ws_row + wsum) & 0xFFFFFFFF
                    sr_a[k_sub * 16 + r16] = acc_row
                    sr_w[k_sub * 16 + r16] = ws_row

            for r16 in range(16):
                dot_u = (sr_a[r16] + sr_a[16 + r16] + sr_a[32 + r16] + sr_a[48 + r16]) & 0xFFFFFFFF
                ws_u = (sr_w[r16] + sr_w[16 + r16] + sr_w[32 + r16] + sr_w[48 + r16]) & 0xFFFFFFFF
                if is_u4:
                    sd = u32_to_i32(dot_u - (ws_u << 7) - (xsu << 3) + (2048 << 10))
                else:
                    sd = u32_to_i32(dot_u - ((ws_u + xsu) << 7) + 2048 * 16384)
                partials.write(ks * n_out_pad + sub_g * 16 + r16, f32(float(sd) * xsc))

    return gr_xn, partials


def test_r1_norm_down_2deep_matrix() -> None:
    # Compact CCT table (error-prone regimes first):
    # (label, is_u4, write_prev, use_smooth, regime, n_out_pad)
    cases = [
        ("U4_wpT_smooth_outlier", True,  True,  True,  "outlier", 256),
        ("U8_wpT_noSmooth_norm",  False, True,  False, "normal",  256),
        ("U4_wpF_smooth_zero",    True,  False, True,  "zero",    128),
        ("U8_wpF_noSmooth_zero",  False, False, False, "zero",    128),
        ("U4_wpT_noSmooth_ext",   True,  True,  False, "extreme", 192),
        ("U8_wpF_noSmooth_ext",   False, False, False, "extreme", 192),
        ("U4_wpF_smooth_norm",    True,  False, True,  "normal",  256),
        ("U8_wpT_noSmooth_outl",  False, True,  False, "outlier", 256),
    ]
    w_u8_cache: dict[int, list[tuple[int, int, int, int]]] = {}
    w_u4_cache: dict[int, list[tuple[int, int, int, int]]] = {}

    for ci, (label, is_u4, write_prev, use_smooth, regime, n_out_pad) in enumerate(cases):
        if is_u4:
            if n_out_pad not in w_u4_cache:
                w_u4_cache[n_out_pad], _ = make_synth_u4_matrix(n_out_pad, 8192, 100 + n_out_pad)
            w_raw = w_u4_cache[n_out_pad]
        else:
            if n_out_pad not in w_u8_cache:
                w_u8_cache[n_out_pad], _ = make_synth_u8_matrix(n_out_pad, 8192, 200 + n_out_pad)
            w_raw = w_u8_cache[n_out_pad]

        rng = random.Random(1000 + ci)
        if regime == "zero":
            r_io = [0.0] * 8192
            block_out = [0.0] * 2048
        elif regime == "extreme":
            r_io = [rng.choice([-1e3, 1e3, -1e-4, 1e-4]) for _ in range(8192)]
            block_out = [rng.choice([-500.0, 500.0]) for _ in range(2048)]
        elif regime == "outlier":
            r_io = [rng.uniform(-0.5, 0.5) for _ in range(8192)]
            for s in range(4):
                r_io[s * 2048 + 17] = 80.0
                r_io[s * 2048 + 1023] = -95.0
            block_out = [rng.uniform(-0.2, 0.2) for _ in range(2048)]
        else:
            r_io = [rng.uniform(-1.5, 1.5) for _ in range(8192)]
            block_out = [rng.uniform(-0.8, 0.8) for _ in range(2048)]
        prev_inj = [rng.uniform(-3.0, 3.0) for _ in range(4)]
        w_norm = [rng.uniform(0.5, 1.5) for _ in range(8192)]
        w_smooth = (
            [f32_to_fp16_u16(0.05 if (i % 2048) in (17, 1023) else rng.uniform(0.6, 1.8)) for i in range(8192)]
            if use_smooth
            else None
        )

        gx1, p1 = sim_norm_down_20x4x256(
            GuardedBuffer(w_raw, f"w_1d_{label}"), r_io, block_out, prev_inj, w_norm, w_smooth,
            8192, n_out_pad, is_u4, write_prev, use_2deep=False,
        )
        gx2, p2 = sim_norm_down_20x4x256(
            GuardedBuffer(w_raw, f"w_2d_{label}"), r_io, block_out, prev_inj, w_norm, w_smooth,
            8192, n_out_pad, is_u4, write_prev, use_2deep=True,
        )
        assert gx2.raw() == gx1.raw(), f"{label}: gr_xn diverged between 1-deep and 2-deep!"
        assert p2.raw() == p1.raw(), f"{label}: partials not 100% bit-exact between 1-deep and 2-deep!"
        assert all(c == 1 for c in gx2.write_counts), f"{label}: gr_xn write count must be strictly 1!"
        assert all(c == 1 for c in p2.write_counts), f"{label}: partials write count must be strictly 1!"

        # Verify gr_xn is strictly unscaled (identical with/without w_smooth)
        if use_smooth:
            gx_nosm, _ = sim_norm_down_20x4x256(
                GuardedBuffer(w_raw, f"w_nosm_{label}"), r_io, block_out, prev_inj, w_norm, None,
                8192, n_out_pad, is_u4, write_prev, use_2deep=True,
            )
            assert gx2.raw() == gx_nosm.raw(), f"{label}: w_smooth polluted gr_xn!"

    # Falsifying counterexample (R9): unguarded tail prefetch MUST trap OOB on ks==3, last b64!
    for is_u4, w_raw in ((True, w_u4_cache[256]), (False, w_u8_cache[256])):
        caught = False
        try:
            sim_norm_down_20x4x256(
                GuardedBuffer(w_raw, "w_oob"), [0.25] * 8192, None, None, [1.0] * 8192, None,
                8192, 256, is_u4, False, use_2deep=True, bug_unguarded_tail=True,
            )
        except IndexError:
            caught = True
        assert caught, f"Counterexample failed: unguarded tail prefetch (is_u4={is_u4}) escaped OOB trap!"

    print(f"PASS: R1 norm_down_20x4x256 2-deep ({len(cases)} CCT cases + U4/U8 OOB counterexamples) bit-exact!")


# ---------------------------------------------------------------------------
# Part 2 (R3): `imma_gr_fused_moe_combine_norm_down` 64-CTA x 512T SK8 + 2-deep
# ---------------------------------------------------------------------------

def sim_moe_combine_norm_down(
    w_buf: GuardedBuffer,
    r_io: list[float],
    fo: list[float],
    sg: list[float],
    d_exp: list[float],
    w_moe: list[float],
    prev_inj: list[float],
    w_norm: list[float],
    w_smooth: list[int] | None,
    n_in: int,
    n_out_pad: int,
    n_used: int,
    rows: int,
    is_u4: bool,
    mode: str,  # "32cta_sk4" | "64cta_sk8_2deep"
    bug_unguarded_tail: bool = False,
    bug_half_reduce: bool = False,
    bug_missing_subg0: bool = False,
    eps: float = 1e-6,
) -> tuple[GuardedBuffer, GuardedBuffer, GuardedBuffer, set[tuple[int, int, int, int]]]:
    """Simulates old 32-CTA SK4 vs new 64-CTA SK8 + 2-deep and records exact Contig64 read addresses."""
    gr_xn = GuardedBuffer([0.0] * (rows * 4 * 2048), "gr_xn")
    comb_out = GuardedBuffer([0.0] * (rows * 2048), "comb_out")
    partials = GuardedBuffer([0.0] * (rows * 4 * n_out_pad), "partials")
    accessed_addrs: set[tuple[int, int, int, int]] = set()  # (row_out, ks, kt, addr)
    k_tiles = (n_in >> 7) if is_u4 else (n_in >> 6)
    k_seg = k_tiles >> 2

    for row in range(rows):
        first = row * n_used
        sgv = sigmoid_f32(sg[row])
        f_vec = [f32(fo[row * 2048 + i] * sgv) for i in range(2048)]
        for k in range(n_used):
            wk = w_moe[first + k]
            base_d = (first + k) * 2048
            for i in range(2048):
                f_vec[i] = f32(wk * d_exp[base_d + i] + f_vec[i])

        for ks in range(4):
            gw = f32(2.0 * sigmoid_f32(prev_inj[row * 4 + ks] * 0.25))
            stream_off = (row * 4 + ks) * 2048
            c = [f32(f_vec[i] * gw + r_io[stream_off + i]) for i in range(2048)]
            ss = sum(v * v for v in c)
            inv = f32(1.0 / math.sqrt(ss * (1.0 / 2048.0) + eps))
            x = [f32(c[i] * inv * w_norm[ks * 2048 + i]) for i in range(2048)]
            q = [f32(x[i] * fp16_u16_to_f32(w_smooth[ks * 2048 + i])) for i in range(2048)] if w_smooth else x
            sx, xsc, xsu = quantize_2048_to_sx(q)
            kt_beg = ks * k_seg

            if mode == "32cta_sk4":
                n_b32 = n_out_pad // 32
                for b32 in range(n_b32):
                    if b32 == 0 and ks == 0:
                        for i in range(2048):
                            comb_out.write(row * 2048 + i, f_vec[i])
                    if b32 == 0:
                        for i in range(2048):
                            gr_xn.write(stream_off + i, x[i])
                    b64 = b32 >> 1
                    sr_a = [0] * 128
                    sr_w = [0] * 128
                    for k_sub in range(4):
                        for r32 in range(32):
                            acc_row = 0
                            ws_row = 0
                            for k4 in range(4):
                                lane128 = (r32 << 2) | k4
                                loff = (b32 & 1) * 128 + lane128
                                wp_base = b64 * k_tiles * 256 + loff
                                acc = 0
                                wsum = 0
                                for kt in range(k_sub, k_seg, 4):
                                    addr = wp_base + (kt_beg + kt) * 256
                                    accessed_addrs.add((b32 * 32 + r32, ks, kt, addr))
                                    wv = w_buf.read(addr)
                                    xp_base = kt * (32 if is_u4 else 16) + k4
                                    acc, wsum = (dp4a_u4_tile if is_u4 else dp4a_u8_tile)(wv, sx, xp_base, acc, wsum)
                                acc_row = (acc_row + acc) & 0xFFFFFFFF
                                ws_row = (ws_row + wsum) & 0xFFFFFFFF
                            sr_a[k_sub * 32 + r32] = acc_row
                            sr_w[k_sub * 32 + r32] = ws_row
                    for r32 in range(32):
                        dot_u = (sr_a[r32] + sr_a[32 + r32] + sr_a[64 + r32] + sr_a[96 + r32]) & 0xFFFFFFFF
                        ws_u = (sr_w[r32] + sr_w[32 + r32] + sr_w[64 + r32] + sr_w[96 + r32]) & 0xFFFFFFFF
                        sd = (
                            u32_to_i32(dot_u - (ws_u << 7) - (xsu << 3) + (2048 << 10))
                            if is_u4
                            else u32_to_i32(dot_u - ((ws_u + xsu) << 7) + 2048 * 16384)
                        )
                        partials.write((row * 4 + ks) * n_out_pad + b32 * 32 + r32, f32(float(sd) * xsc))
            else:
                # 64-CTA x 512T SK8 + 2-deep prefetch (n_out_pad / 16 CTAs per stream)
                n_subg = n_out_pad // 16
                for sub_g in range(n_subg):
                    if (bug_missing_subg0 or sub_g == 0) and ks == 0:
                        for i in range(2048):
                            comb_out.write(row * 2048 + i, f_vec[i])
                    if sub_g == 0:
                        for i in range(2048):
                            gr_xn.write(stream_off + i, x[i])
                    b64 = sub_g >> 2
                    sub = sub_g & 3
                    sr_a = [0] * 128
                    sr_w = [0] * 128
                    for k_sub in range(8):
                        for r16 in range(16):
                            acc_row = 0
                            ws_row = 0
                            for k4 in range(4):
                                lane64 = (r16 << 2) | k4
                                wp_base = (b64 * k_tiles * 4 + sub) * 64 + lane64
                                acc = 0
                                wsum = 0
                                cur_addr = wp_base + (kt_beg + k_sub) * 256
                                cur = w_buf.read(cur_addr)
                                for kt in range(k_sub, k_seg, 8):
                                    accessed_addrs.add((sub_g * 16 + r16, ks, kt, wp_base + (kt_beg + kt) * 256))
                                    nxt = None
                                    if bug_unguarded_tail or (kt + 8 < k_seg):
                                        nxt = w_buf.read(wp_base + (kt_beg + kt + 8) * 256)
                                    xp_base = kt * (32 if is_u4 else 16) + k4
                                    acc, wsum = (dp4a_u4_tile if is_u4 else dp4a_u8_tile)(cur, sx, xp_base, acc, wsum)
                                    if nxt is not None:
                                        cur = nxt
                                acc_row = (acc_row + acc) & 0xFFFFFFFF
                                ws_row = (ws_row + wsum) & 0xFFFFFFFF
                            sr_a[k_sub * 16 + r16] = acc_row
                            sr_w[k_sub * 16 + r16] = ws_row
                    n_terms = 4 if bug_half_reduce else 8
                    for r16 in range(16):
                        dot_u = sum(sr_a[t * 16 + r16] for t in range(n_terms)) & 0xFFFFFFFF
                        ws_u = sum(sr_w[t * 16 + r16] for t in range(n_terms)) & 0xFFFFFFFF
                        sd = (
                            u32_to_i32(dot_u - (ws_u << 7) - (xsu << 3) + (2048 << 10))
                            if is_u4
                            else u32_to_i32(dot_u - ((ws_u + xsu) << 7) + 2048 * 16384)
                        )
                        partials.write((row * 4 + ks) * n_out_pad + sub_g * 16 + r16, f32(float(sd) * xsc))

    return gr_xn, comb_out, partials, accessed_addrs


def test_r3_moe_combine_64cta_sk8_matrix() -> None:
    # Verify sub_g -> (b64, sub) bijection and 100% Contig64 address identity with 20x4x256
    for n_pad in (128, 192, 256):
        covered = []
        for sub_g in range(n_pad // 16):
            b64 = sub_g >> 2
            sub = sub_g & 3
            for r16 in range(16):
                covered.append(b64 * 64 + sub * 16 + r16)
        assert covered == list(range(n_pad)), f"sub_g mapping broken for n_pad={n_pad}!"

    # Compact CCT table (error-prone shapes first: U4 2-step, non-pow2 n_pad=192, n_used=1, rows=2)
    cases = [
        ("U4_npad256_nu8_r1_smooth", True,  256, 8,  1, True),
        ("U8_npad256_nu8_r1",        False, 256, 8,  1, False),
        ("U4_npad192_nu1_r2",        True,  192, 1,  2, False),
        ("U8_npad192_nu16_r1",       False, 192, 16, 1, False),
        ("U4_npad128_nu8_r2_smooth", True,  128, 8,  2, True),
        ("U8_npad128_nu1_r2",        False, 128, 1,  2, False),
    ]
    w_cache: dict[tuple[bool, int], list[tuple[int, int, int, int]]] = {}

    for ci, (label, is_u4, n_pad, n_used, rows, use_smooth) in enumerate(cases):
        key = (is_u4, n_pad)
        if key not in w_cache:
            w_cache[key], _ = (make_synth_u4_matrix if is_u4 else make_synth_u8_matrix)(n_pad, 8192, 300 + ci * 17 + n_pad)
        w_raw = w_cache[key]
        rng = random.Random(2000 + ci)
        r_io = [rng.uniform(-1.0, 1.0) for _ in range(rows * 8192)]
        fo = [rng.uniform(-0.5, 0.5) for _ in range(rows * 2048)]
        sg = [rng.uniform(-2.0, 2.0) for _ in range(rows)]
        d_exp = [rng.uniform(-0.5, 0.5) for _ in range(rows * n_used * 2048)]
        w_moe = [rng.uniform(0.05, 0.5) for _ in range(rows * n_used)]
        prev_inj = [rng.uniform(-2.0, 2.0) for _ in range(rows * 4)]
        w_norm = [rng.uniform(0.5, 1.5) for _ in range(8192)]
        w_smooth = [f32_to_fp16_u16(rng.uniform(0.5, 2.0)) for _ in range(8192)] if use_smooth else None

        gx_ref, co_ref, p_ref, addrs_ref = sim_moe_combine_norm_down(
            GuardedBuffer(w_raw, f"w_ref_{label}"), r_io, fo, sg, d_exp, w_moe, prev_inj, w_norm, w_smooth,
            8192, n_pad, n_used, rows, is_u4, mode="32cta_sk4",
        )
        gx_new, co_new, p_new, addrs_new = sim_moe_combine_norm_down(
            GuardedBuffer(w_raw, f"w_new_{label}"), r_io, fo, sg, d_exp, w_moe, prev_inj, w_norm, w_smooth,
            8192, n_pad, n_used, rows, is_u4, mode="64cta_sk8_2deep",
        )
        assert addrs_new == addrs_ref, f"{label}: 64-CTA SK8 weight address set diverged from 32-CTA SK4!"
        assert gx_new.raw() == gx_ref.raw(), f"{label}: gr_xn mismatch!"
        assert co_new.raw() == co_ref.raw(), f"{label}: comb_out mismatch!"
        assert p_new.raw() == p_ref.raw(), f"{label}: 8-way SK8 partials not bit-exact with 4-way SK4!"
        assert all(c == 1 for c in co_new.write_counts), f"{label}: comb_out must be written strictly once!"
        assert all(c == 1 for c in gx_new.write_counts), f"{label}: gr_xn must be written strictly once!"
        assert all(c == 1 for c in p_new.write_counts), f"{label}: partials must be written strictly once!"

    # Falsifying counterexamples (R9):
    w_u4_256 = w_cache[(True, 256)]
    base_args = ([0.2] * 8192, [0.1] * 2048, [0.5], [0.3] * 2048, [0.5], [0.1] * 4, [1.0] * 8192, None, 8192, 256, 1, 1, True)
    # 1) Unguarded kt + 8 OOB trap on U4 (2 steps!)
    caught_oob = False
    try:
        sim_moe_combine_norm_down(GuardedBuffer(w_u4_256, "w_oob"), *base_args, mode="64cta_sk8_2deep", bug_unguarded_tail=True)
    except IndexError:
        caught_oob = True
    assert caught_oob, "Counterexample failed: unguarded U4 kt+8 prefetch escaped OOB trap!"

    # 2) Half reduction (only 4 of 8 sr_a slots) diverges loudly
    _, _, p_ok, _ = sim_moe_combine_norm_down(GuardedBuffer(w_u4_256, "w_ok"), *base_args, mode="64cta_sk8_2deep")
    _, _, p_bad, _ = sim_moe_combine_norm_down(GuardedBuffer(w_u4_256, "w_bad"), *base_args, mode="64cta_sk8_2deep", bug_half_reduce=True)
    assert p_bad.raw() != p_ok.raw(), "Counterexample failed: 4-of-8 partial reduction escaped detection!"

    # 3) Missing sub_g==0 guard causes 16x concurrent write race on comb_out
    _, co_race, _, _ = sim_moe_combine_norm_down(GuardedBuffer(w_u4_256, "w_race"), *base_args, mode="64cta_sk8_2deep", bug_missing_subg0=True)
    assert any(c > 1 for c in co_race.write_counts), "Counterexample failed: missing sub_g==0 race escaped!"

    print(f"PASS: R3 moe_combine_norm_down 64-CTA SK8 ({len(cases)} CCT cases + 3 counterexamples) bit-exact!")


# ---------------------------------------------------------------------------
# Part 3 (R5): `imma_gr_finish_up_gate_mean` 64-CTA x 256T (2-streams/half + 2-deep)
# ---------------------------------------------------------------------------

def sim_finish_up_gate_mean(
    partials: list[float],
    wd_scales: list[float],
    down_out_scale: float,
    down_n_pad: int,
    w_up: GuardedBuffer,
    wu_scales: list[float],
    wu_sums: list[int],
    gr_xn: list[float],
    r_io_init: list[float],
    prev_ao: list[float] | None,
    prev_inj: list[float] | None,
    up_out_scale: float,
    hc_lr: int,
    rows: int,
    is_u4_up: bool,
    update_r: bool,
    fused_inj: bool,
    mode: str,  # "32cta" | "64cta_strided2d" | "64cta_pingpong2d"
    bug_unguarded_tail: bool = False,
    bug_missing_tid128: bool = False,
    bug_double_quarter: bool = False,
) -> tuple[GuardedBuffer, GuardedBuffer, GuardedBuffer, GuardedBuffer, set[tuple[int, int, int, int]]]:
    gr_lo = GuardedBuffer([0.0] * (rows * hc_lr), "gr_lo")
    out_inj = GuardedBuffer([0.0] * (rows * 4), "out_inj")
    out_mixed = GuardedBuffer([0.0] * (rows * 2048), "out_mixed")
    r_io = GuardedBuffer(list(r_io_init), "r_io")
    accessed_addrs: set[tuple[int, int, int, int]] = set()  # (stream_c, d, kt, addr)
    k_steps = (hc_lr >> 7) if is_u4_up else (hc_lr >> 6)
    step_c = 32 * k_steps * 256

    def finish_dot(row: int, mr: int) -> float:
        pbase = row * 4 * down_n_pad
        s4 = f32(
            f32(f32(partials[pbase + mr] + partials[pbase + down_n_pad + mr]) + partials[pbase + 2 * down_n_pad + mr])
            + partials[pbase + 3 * down_n_pad + mr]
        )
        return f32(s4 * f32(wd_scales[mr] * down_out_scale))

    for row in range(rows):
        y_vec = [silu_f32(f32(finish_dot(row, i) * 0.25)) for i in range(hc_lr)]
        row_amax = max(abs(v) for v in y_vec)
        lo_sc = f32((f32(row_amax * (1.0 / 127.0)) if row_amax > 0.0 else 0.0) * up_out_scale)
        lo_inv = f32(127.0 / row_amax) if row_amax > 0.0 else 0.0
        s_lo_q = [
            (max(-127, min(127, round_to_nearest_even_int(y_vec[i] * lo_inv))) + 128) if row_amax > 0.0 else 128
            for i in range(hc_lr)
        ]
        lo_su = sum(s_lo_q)
        s_lo = [
            (s_lo_q[i * 4] | (s_lo_q[i * 4 + 1] << 8) | (s_lo_q[i * 4 + 2] << 16) | (s_lo_q[i * 4 + 3] << 24))
            for i in range(hc_lr // 4)
        ]
        s_gw = (
            [f32(2.0 * sigmoid_f32(prev_inj[row * 4 + c] * 0.25)) for c in range(4)]
            if (update_r and prev_inj is not None)
            else [0.0] * 4
        )

        def eval_stream(c: int, d: int, dot_u: int) -> float:
            mr = c * 2048 + d
            if is_u4_up:
                sd = u32_to_i32(dot_u - (wu_sums[mr] << 7) - (lo_su << 3) + (hc_lr << 10))
            else:
                sd = u32_to_i32(dot_u - ((wu_sums[mr] + lo_su) << 7) + hc_lr * 16384)
            gate = f32(float(sd) * f32(wu_scales[mr] * lo_sc))
            xv = gr_xn[(row * 4 + c) * 2048 + d]
            return f32(xv * sigmoid_f32(gate))

        if mode == "32cta":
            for b64 in range(32):
                if b64 == 0 and fused_inj:
                    for t in range(4):
                        out_inj.write(row * 4 + t, finish_dot(row, hc_lr + t))
                if b64 == 0:
                    for t in range(hc_lr):
                        gr_lo.write(row * hc_lr + t, y_vec[t])
                if update_r:
                    assert prev_ao is not None
                    s_ao = [prev_ao[row * 2048 + b64 * 64 + i] for i in range(64)]
                    for tid in range(256):
                        c = tid >> 6
                        col = tid & 63
                        r_off = (row * 4 + c) * 2048 + b64 * 64 + col
                        r_io.write(r_off, f32(s_ao[col] * s_gw[c] + r_io.read(r_off)))

                for col64 in range(64):
                    d = b64 * 64 + col64
                    dots = [0, 0, 0, 0]
                    for k4 in range(4):
                        tid = (col64 << 2) | k4
                        wp0 = b64 * k_steps * 256 + tid
                        a = [0, 0, 0, 0]
                        for kt in range(k_steps):
                            xp_base = kt * (32 if is_u4_up else 16) + k4
                            for c in range(4):
                                addr = wp0 + c * step_c + kt * 256
                                accessed_addrs.add((c, d, kt, addr))
                                wv = w_up.read(addr)
                                a[c], _ = (dp4a_u4_tile if is_u4_up else dp4a_u8_tile)(wv, s_lo, xp_base, a[c], 0)
                        for c in range(4):
                            dots[c] = (dots[c] + a[c]) & 0xFFFFFFFF
                    mix01 = f32(eval_stream(0, d, dots[0]) + eval_stream(1, d, dots[1]))
                    mix23 = f32(eval_stream(2, d, dots[2]) + eval_stream(3, d, dots[3]))
                    out_mixed.write(row * 2048 + d, f32(f32(mix01 + mix23) * 0.25))
        else:
            # 64-CTA x 256T: b32=0..63, half=tid>>7 ({0,1} vs {2,3}), l128=tid&127 (32 cols x 4 k4)
            for b32 in range(64):
                b64 = b32 >> 1
                if b32 == 0 and fused_inj:
                    for t in range(4):
                        out_inj.write(row * 4 + t, finish_dot(row, hc_lr + t))
                if b32 == 0:
                    for t in range(hc_lr):
                        gr_lo.write(row * hc_lr + t, y_vec[t])
                if update_r:
                    assert prev_ao is not None
                    s_ao = [prev_ao[row * 2048 + b32 * 32 + i] for i in range(32)]
                    n_upd_threads = 256 if bug_missing_tid128 else 128
                    for tid in range(n_upd_threads):
                        c = tid >> 5
                        col = tid & 31
                        r_off = (row * 4 + c) * 2048 + b32 * 32 + col
                        r_io.write(r_off, f32(s_ao[col] * s_gw[c] + r_io.read(r_off)))

                s_mix = [0.0] * 32
                half0_mix = [0.0] * 32
                for half in (1, 0):
                    c0 = half * 2
                    c1 = c0 + 1
                    for col32 in range(32):
                        d = b32 * 32 + col32
                        dot0 = 0
                        dot1 = 0
                        for k4 in range(4):
                            l128 = (col32 << 2) | k4
                            loff = (b32 & 1) * 128 + l128
                            wp0 = (half * 2 * 32 + b64) * k_steps * 256 + loff
                            wp1 = wp0 + step_c
                            a0 = 0
                            a1 = 0

                            def read_up_tile(stream_c: int, base_ptr: int, kt_idx: int):
                                if kt_idx < 0 or kt_idx >= k_steps:
                                    raise IndexError(
                                        f"CROSS-TILE OOB READ on w_up: stream={stream_c}, b64={b64}, "
                                        f"kt={kt_idx}, valid=[0, {k_steps - 1}]"
                                    )
                                return w_up.read(base_ptr + kt_idx * 256)

                            if mode == "64cta_strided2d":
                                cur0 = read_up_tile(c0, wp0, 0)
                                cur1 = read_up_tile(c1, wp1, 0)
                                for kt in range(k_steps):
                                    accessed_addrs.add((c0, d, kt, wp0 + kt * 256))
                                    accessed_addrs.add((c1, d, kt, wp1 + kt * 256))
                                    nxt0 = nxt1 = None
                                    if bug_unguarded_tail or (kt + 1 < k_steps):
                                        nxt0 = read_up_tile(c0, wp0, kt + 1)
                                        nxt1 = read_up_tile(c1, wp1, kt + 1)
                                    xp_base = kt * (32 if is_u4_up else 16) + k4
                                    a0, _ = (dp4a_u4_tile if is_u4_up else dp4a_u8_tile)(cur0, s_lo, xp_base, a0, 0)
                                    a1, _ = (dp4a_u4_tile if is_u4_up else dp4a_u8_tile)(cur1, s_lo, xp_base, a1, 0)
                                    if nxt0 is not None:
                                        cur0, cur1 = nxt0, nxt1
                            else:
                                # 0-VGPR cross-stream ping-pong 2-deep:
                                # prefetch c0(0) -> loop: prefetch c1(kt), MAC c0(kt), guarded prefetch c0(kt+1), MAC c1(kt)
                                w_a = read_up_tile(c0, wp0, 0)
                                for kt in range(k_steps):
                                    accessed_addrs.add((c0, d, kt, wp0 + kt * 256))
                                    accessed_addrs.add((c1, d, kt, wp1 + kt * 256))
                                    w_b = read_up_tile(c1, wp1, kt)
                                    xp_base = kt * (32 if is_u4_up else 16) + k4
                                    a0, _ = (dp4a_u4_tile if is_u4_up else dp4a_u8_tile)(w_a, s_lo, xp_base, a0, 0)
                                    if bug_unguarded_tail or (kt + 1 < k_steps):
                                        w_a = read_up_tile(c0, wp0, kt + 1)
                                    a1, _ = (dp4a_u4_tile if is_u4_up else dp4a_u8_tile)(w_b, s_lo, xp_base, a1, 0)
                            dot0 = (dot0 + a0) & 0xFFFFFFFF
                            dot1 = (dot1 + a1) & 0xFFFFFFFF
                        mix_h = f32(eval_stream(c0, d, dot0) + eval_stream(c1, d, dot1))
                        if half == 1:
                            s_mix[col32] = f32(mix_h * 0.25) if bug_double_quarter else mix_h
                        else:
                            half0_mix[col32] = mix_h
                # Barrier: half=1 wrote s_mix[0..31], now half=0 merges and stores out_mixed
                for col32 in range(32):
                    d = b32 * 32 + col32
                    out_mixed.write(row * 2048 + d, f32(f32(half0_mix[col32] + s_mix[col32]) * 0.25))

    return gr_lo, out_inj, out_mixed, r_io, accessed_addrs


def test_r5_finish_up_64cta_matrix() -> None:
    # Compact CCT table (MOST ERROR-PRONE CASES FIRST: k128=1 single-step & k64=3 odd-step!)
    cases = [
        ("U4_lr128_k1_updT_injT_r1",   True,  128, True,  True,  1, "normal"),
        ("U8_lr192_k3_updT_injT_r1",   False, 192, True,  True,  1, "normal"),
        ("U4_lr256_k2_updT_injT_r2",   True,  256, True,  True,  2, "normal"),
        ("U8_lr256_k4_updT_injT_r2",   False, 256, True,  True,  2, "normal"),
        ("U8_lr128_k2_updF_injF_r1",   False, 128, False, False, 1, "normal"),
        ("U4_lr128_k1_updF_injT_r2",   True,  128, False, True,  2, "extreme"),
        ("U8_lr192_k3_updF_injF_zero", False, 192, False, False, 1, "zero"),
        ("U4_lr256_k2_updT_injF_ext",  True,  256, True,  False, 1, "extreme"),
    ]
    w_cache: dict[tuple[bool, int], tuple[list[tuple[int, int, int, int]], list[int]]] = {}

    for ci, (label, is_u4, hc_lr, upd_r, fused_inj, rows, regime) in enumerate(cases):
        key = (is_u4, hc_lr)
        if key not in w_cache:
            w_cache[key] = (make_synth_u4_matrix if is_u4 else make_synth_u8_matrix)(8192, hc_lr, 500 + ci * 13 + hc_lr)
        w_raw, wu_sums = w_cache[key]
        down_n_pad = ((hc_lr + 4 + 63) // 64) * 64
        rng = random.Random(3000 + ci)

        if regime == "zero":
            partials = [0.0] * (rows * 4 * down_n_pad)
        elif regime == "extreme":
            partials = [rng.choice([-50.0, 50.0, -0.01, 0.01]) for _ in range(rows * 4 * down_n_pad)]
        else:
            partials = [rng.uniform(-4.0, 4.0) for _ in range(rows * 4 * down_n_pad)]
        wd_scales = [rng.uniform(0.01, 0.1) for _ in range(down_n_pad)]
        wu_scales = [rng.uniform(0.005, 0.05) for _ in range(8192)]
        gr_xn = [rng.uniform(-2.0, 2.0) for _ in range(rows * 8192)]
        r_io_init = [rng.uniform(-3.0, 3.0) for _ in range(rows * 8192)]
        prev_ao = [rng.uniform(-1.0, 1.0) for _ in range(rows * 2048)] if upd_r else None
        prev_inj = [rng.uniform(-2.0, 2.0) for _ in range(rows * 4)] if upd_r else None

        lo_ref, inj_ref, mix_ref, rio_ref, addrs_ref = sim_finish_up_gate_mean(
            partials, wd_scales, 1.25, down_n_pad, GuardedBuffer(w_raw, f"w_ref_{label}"),
            wu_scales, wu_sums, gr_xn, r_io_init, prev_ao, prev_inj, 0.8, hc_lr, rows,
            is_u4, upd_r, fused_inj, mode="32cta",
        )
        for sched in ("64cta_strided2d", "64cta_pingpong2d"):
            lo_n, inj_n, mix_n, rio_n, addrs_n = sim_finish_up_gate_mean(
                partials, wd_scales, 1.25, down_n_pad, GuardedBuffer(w_raw, f"w_{sched}_{label}"),
                wu_scales, wu_sums, gr_xn, r_io_init, prev_ao, prev_inj, 0.8, hc_lr, rows,
                is_u4, upd_r, fused_inj, mode=sched,
            )
            assert addrs_n == addrs_ref, f"{label}/{sched}: Contig64 weight addresses diverged from 32-CTA!"
            assert lo_n.raw() == lo_ref.raw(), f"{label}/{sched}: gr_lo mismatch!"
            assert inj_n.raw() == inj_ref.raw(), f"{label}/{sched}: out_inj mismatch!"
            assert mix_n.raw() == mix_ref.raw(), f"{label}/{sched}: out_mixed mismatch!"
            assert rio_n.raw() == rio_ref.raw(), f"{label}/{sched}: r_io mismatch!"
            assert all(c == 1 for c in lo_n.write_counts), f"{label}/{sched}: gr_lo must be written strictly once (b32==0)!"
            assert all(c == (1 if fused_inj else 0) for c in inj_n.write_counts), f"{label}/{sched}: out_inj write count invalid!"
            assert all(c == 1 for c in mix_n.write_counts), f"{label}/{sched}: out_mixed write count must be 1!"
            assert all(c == (1 if upd_r else 0) for c in rio_n.write_counts), f"{label}/{sched}: r_io write count invalid!"

    # Falsifying counterexamples (R9):
    # 1) Single-step U4 (hc_lr=128 -> k128=1) unguarded 2-deep MUST trap OOB on BOTH strided & ping-pong!
    w_u4_128, ws_u4_128 = w_cache[(True, 128)]
    for sched in ("64cta_strided2d", "64cta_pingpong2d"):
        caught_k1 = False
        try:
            sim_finish_up_gate_mean(
                [0.5] * (4 * 192), [0.05] * 192, 1.0, 192, GuardedBuffer(w_u4_128, "w_k1_oob"),
                [0.01] * 8192, ws_u4_128, [0.5] * 8192, [0.1] * 8192, [0.2] * 2048, [0.3] * 4,
                1.0, 128, 1, True, True, True, mode=sched, bug_unguarded_tail=True,
            )
        except IndexError:
            caught_k1 = True
        assert caught_k1, f"Counterexample failed: k128=1 unguarded prefetch ({sched}) escaped OOB trap!"

    # 2) Missing `if (tid < 128)` in UPDATE_R MUST trap OOB write (c=4..7)!
    caught_r = False
    try:
        sim_finish_up_gate_mean(
            [0.5] * (4 * 192), [0.05] * 192, 1.0, 192, GuardedBuffer(w_u4_128, "w_r_oob"),
            [0.01] * 8192, ws_u4_128, [0.5] * 8192, [0.1] * 8192, [0.2] * 2048, [0.3] * 4,
            1.0, 128, 1, True, True, True, mode="64cta_pingpong2d", bug_missing_tid128=True,
        )
    except IndexError:
        caught_r = True
    assert caught_r, "Counterexample failed: missing tid<128 guard in UPDATE_R escaped OOB trap!"

    # 3) Double 0.25f scaling on half=1 diverges loudly
    _, _, mix_ok, _, _ = sim_finish_up_gate_mean(
        [0.5] * (4 * 192), [0.05] * 192, 1.0, 192, GuardedBuffer(w_u4_128, "w_q_ok"),
        [0.01] * 8192, ws_u4_128, [0.5] * 8192, [0.1] * 8192, None, None,
        1.0, 128, 1, True, False, False, mode="64cta_pingpong2d",
    )
    _, _, mix_bad, _, _ = sim_finish_up_gate_mean(
        [0.5] * (4 * 192), [0.05] * 192, 1.0, 192, GuardedBuffer(w_u4_128, "w_q_bad"),
        [0.01] * 8192, ws_u4_128, [0.5] * 8192, [0.1] * 8192, None, None,
        1.0, 128, 1, True, False, False, mode="64cta_pingpong2d", bug_double_quarter=True,
    )
    assert mix_bad.raw() != mix_ok.raw(), "Counterexample failed: double 0.25 scaling escaped!"

    print(f"PASS: R5 finish_up_gate_mean 64-CTA ({len(cases)} CCT cases x 2 schedules + 3 counterexamples) exact!")


# ---------------------------------------------------------------------------
# Part 4 (R7): `imma_u8_router_shgate_inline_r1_kernel` 32-CTA SK8 + CTA0 sh_gate
# ---------------------------------------------------------------------------

def sim_router_shgate_r1(
    w_buf: GuardedBuffer,
    w_scales: list[float],
    w_sums: list[int],
    w_shgate_f32: list[float],
    shgate_bf16: bool,
    xn_f32: list[float],
    router_scale: float,
    n_expert: int,
    has_xn_out: bool,
    mode: str,  # "17cta_sk4" | "32cta_sk8_2deep"
    bug_unguarded_tail: bool = False,
    bug_drop_mr_guard: bool = False,
    bug_cta0_early_return: bool = False,
    bug_missing_shgate_sync: bool = False,
) -> tuple[GuardedBuffer, GuardedBuffer, GuardedBuffer | None, float | None, int | None, set[tuple[int, int, int]]]:
    rl_out = GuardedBuffer([0.0] * n_expert, "rl_out")
    sg_out = GuardedBuffer([0.0], "sg_out")
    xn_u32_out = GuardedBuffer([0] * 512, "xn_u32_out") if has_xn_out else None
    xn_sc_out: float | None = None
    xn_su_out: int | None = None
    accessed: set[tuple[int, int, int]] = set()  # (mr, kt, addr)

    w_shgate_eff = [bf16_u16_to_f32(f32_to_bf16_u16(v)) for v in w_shgate_f32] if shgate_bf16 else [f32(v) for v in w_shgate_f32]

    def run_shgate() -> float:
        # Match 256-thread x 8-FMA reduction
        per_tid = []
        if shgate_bf16:
            for tid in range(256):
                acc = 0.0
                for j in range(8):
                    idx = tid * 8 + j
                    acc = f32(w_shgate_eff[idx] * xn_f32[idx] + acc)
                per_tid.append(acc)
        else:
            for tid in range(256):
                acc = 0.0
                for j in range(4):
                    acc = f32(w_shgate_eff[tid * 4 + j] * xn_f32[tid * 4 + j] + acc)
                for j in range(4):
                    acc = f32(w_shgate_eff[1024 + tid * 4 + j] * xn_f32[1024 + tid * 4 + j] + acc)
                per_tid.append(acc)
        return f32(sum(per_tid))

    sx, xsc, xsu = quantize_2048_to_sx(xn_f32)

    if mode == "17cta_sk4":
        n_b16 = (n_expert + 15) >> 4
        sg_out.write(0, run_shgate())
        for blk in range(n_b16):
            if blk == 0 and xn_u32_out is not None:
                for i in range(512):
                    xn_u32_out.write(i, sx[i])
                xn_sc_out, xn_su_out = xsc, xsu
            b64 = blk >> 2
            sub = blk & 3
            sr = [0] * 64
            for k_sub in range(4):
                for r16 in range(16):
                    acc_row = 0
                    for k4 in range(4):
                        lane64 = (r16 << 2) | k4
                        wp_base = (b64 * 32 * 4 + sub) * 64 + lane64
                        acc = 0
                        for kt in range(k_sub, 32, 4):
                            addr = wp_base + kt * 256
                            mr = blk * 16 + r16
                            if mr < n_expert:
                                accessed.add((mr, kt, addr))
                            wv = w_buf.read(addr)
                            acc, _ = dp4a_u8_tile(wv, sx, kt * 16 + k4, acc, 0)
                        acc_row = (acc_row + acc) & 0xFFFFFFFF
                    sr[k_sub * 16 + r16] = acc_row
            for r16 in range(16):
                mr = blk * 16 + r16
                if mr < n_expert:
                    dot_u = (sr[r16] + sr[16 + r16] + sr[32 + r16] + sr[48 + r16]) & 0xFFFFFFFF
                    d = u32_to_i32(dot_u - ((w_sums[mr] + xsu) << 7) + 2048 * 16384)
                    rl_out.write(mr, f32(float(d) * f32(w_scales[mr] * router_scale * xsc)))
    else:
        n_b8 = (n_expert + 7) >> 3
        for blk in range(n_b8):
            shgate_synced = True
            if blk == 0:
                sg_out.write(0, run_shgate())
                if bug_cta0_early_return:
                    continue
                shgate_synced = not bug_missing_shgate_sync
            if not shgate_synced:
                raise RuntimeError("SMEM WAR race: CTA 0 entered inline_quant without __syncthreads() after sh_gate!")

            if blk == 0 and xn_u32_out is not None:
                for i in range(512):
                    xn_u32_out.write(i, sx[i])
                xn_sc_out, xn_su_out = xsc, xsu

            b64 = blk >> 3
            sub16 = (blk >> 1) & 3
            sub8 = blk & 1
            sr = [0] * 64
            for k_sub in range(8):
                for r8 in range(8):
                    acc_row = 0
                    for k4 in range(4):
                        lane32 = (r8 << 2) | k4
                        wp_base = (b64 * 32 * 4 + sub16) * 64 + (sub8 * 32 + lane32)
                        acc = 0
                        cur = w_buf.read(wp_base + k_sub * 256)
                        for kt in range(k_sub, 32, 8):
                            mr = blk * 8 + r8
                            if mr < n_expert:
                                accessed.add((mr, kt, wp_base + kt * 256))
                            nxt = None
                            if bug_unguarded_tail or (kt + 8 < 32):
                                nxt = w_buf.read(wp_base + (kt + 8) * 256)
                            acc, _ = dp4a_u8_tile(cur, sx, kt * 16 + k4, acc, 0)
                            if nxt is not None:
                                cur = nxt
                        acc_row = (acc_row + acc) & 0xFFFFFFFF
                    sr[k_sub * 8 + r8] = acc_row
            for r8 in range(8):
                mr = blk * 8 + r8
                if bug_drop_mr_guard or (mr < n_expert):
                    dot_u = sum(sr[t * 8 + r8] for t in range(8)) & 0xFFFFFFFF
                    # Guard w_sums/w_scales access only if mr < len else pass dummy to trigger rl_out OOB
                    if mr < n_expert:
                        d = u32_to_i32(dot_u - ((w_sums[mr] + xsu) << 7) + 2048 * 16384)
                        val = f32(float(d) * f32(w_scales[mr] * router_scale * xsc))
                    else:
                        val = 0.0
                    rl_out.write(mr, val)

    return rl_out, sg_out, xn_u32_out, xn_sc_out, xn_su_out, accessed


def test_r7_router_32cta_sk8_matrix() -> None:
    # Compact CCT table (non-8-multiple tails FIRST, then production 256, 64, 128!)
    cases = [
        ("bf16_ne12_tail",   True,  12,  True,  1.0,  "normal"),
        ("f32_ne250_tail",   False, 250, True,  0.75, "normal"),
        ("bf16_ne256_prod",  True,  256, True,  1.0,  "normal"),
        ("f32_ne256_zero",   False, 256, False, 1.0,  "zero"),
        ("bf16_ne64_ext",    True,  64,  True,  2.5,  "extreme"),
        ("f32_ne128_negsc",  False, 128, True,  -0.5, "normal"),
    ]
    w_cache: dict[int, tuple[list[tuple[int, int, int, int]], list[int]]] = {}

    for ci, (label, bf16, n_exp, has_xn_out, r_scale, regime) in enumerate(cases):
        n_pad = ((n_exp + 63) // 64) * 64
        if n_pad not in w_cache:
            w_cache[n_pad] = make_synth_u8_matrix(n_pad, 2048, 700 + n_pad)
        w_raw, w_sums = w_cache[n_pad]
        rng = random.Random(4000 + ci)
        w_scales = [rng.uniform(0.01, 0.2) for _ in range(n_pad)]
        w_shgate = [rng.uniform(-1.0, 1.0) for _ in range(2048)]
        if regime == "zero":
            xn = [0.0] * 2048
        elif regime == "extreme":
            xn = [rng.choice([-1e2, 1e2, -1e-3, 1e-3]) for _ in range(2048)]
        else:
            xn = [rng.uniform(-2.0, 2.0) for _ in range(2048)]

        rl_ref, sg_ref, xu_ref, xsc_ref, xsu_ref, addrs_ref = sim_router_shgate_r1(
            GuardedBuffer(w_raw, f"w_ref_{label}"), w_scales, w_sums, w_shgate, bf16, xn, r_scale,
            n_exp, has_xn_out, mode="17cta_sk4",
        )
        rl_new, sg_new, xu_new, xsc_new, xsu_new, addrs_new = sim_router_shgate_r1(
            GuardedBuffer(w_raw, f"w_new_{label}"), w_scales, w_sums, w_shgate, bf16, xn, r_scale,
            n_exp, has_xn_out, mode="32cta_sk8_2deep",
        )
        assert addrs_new == addrs_ref, f"{label}: 32-CTA SK8 Contig64 addresses diverged from 17-CTA SK4!"
        assert rl_new.raw() == rl_ref.raw(), f"{label}: rl_out not bit-exact!"
        assert sg_new.raw() == sg_ref.raw(), f"{label}: sg_out mismatch!"
        assert all(c == 1 for c in rl_new.write_counts), f"{label}: every expert 0..{n_exp-1} must be written strictly once!"
        assert sg_new.write_counts == [1], f"{label}: sg_out[0] must be written strictly once!"
        if has_xn_out:
            assert xu_new is not None and xu_ref is not None
            assert xu_new.raw() == xu_ref.raw(), f"{label}: xn_u32_out mismatch!"
            assert all(c == 1 for c in xu_new.write_counts), f"{label}: xn_u32_out write count must be 1!"
            assert xsc_new == xsc_ref and xsu_new == xsu_ref, f"{label}: xn_sc/su mismatch!"

    # Falsifying counterexamples (R9):
    w_256, ws_256 = w_cache[256]
    w_sc = [0.05] * 256
    w_sg = [0.1] * 2048
    xn_1 = [0.25] * 2048

    # 1) Unguarded kt + 8 < 32 MUST trap OOB!
    caught = False
    try:
        sim_router_shgate_r1(
            GuardedBuffer(w_256, "w_oob"), w_sc, ws_256, w_sg, True, xn_1, 1.0, 256, True,
            mode="32cta_sk8_2deep", bug_unguarded_tail=True,
        )
    except IndexError:
        caught = True
    assert caught, "Counterexample failed: Router unguarded kt+8 escaped OOB trap!"

    # 2) Missing `mr < n_expert` on n_expert=250 MUST trap OOB write on rl_out[250..255]!
    caught = False
    try:
        sim_router_shgate_r1(
            GuardedBuffer(w_256, "w_tail"), w_sc, ws_256, w_sg, False, xn_1, 1.0, 250, True,
            mode="32cta_sk8_2deep", bug_drop_mr_guard=True,
        )
    except IndexError:
        caught = True
    assert caught, "Counterexample failed: missing mr<n_expert on n_expert=250 escaped OOB write trap!"

    # 3) CTA 0 early return leaves experts 0..7 AND xn_u32_out completely unwritten!
    rl_ret, _, xu_ret, _, _, _ = sim_router_shgate_r1(
        GuardedBuffer(w_256, "w_ret"), w_sc, ws_256, w_sg, True, xn_1, 1.0, 256, True,
        mode="32cta_sk8_2deep", bug_cta0_early_return=True,
    )
    assert rl_ret.write_counts[:8] == [0] * 8 and xu_ret is not None and all(c == 0 for c in xu_ret.write_counts), (
        "Counterexample failed: CTA 0 early return escaped detection!"
    )

    # 4) Missing __syncthreads() after sh_gate triggers SMEM WAR hazard trap!
    caught = False
    try:
        sim_router_shgate_r1(
            GuardedBuffer(w_256, "w_sync"), w_sc, ws_256, w_sg, True, xn_1, 1.0, 256, True,
            mode="32cta_sk8_2deep", bug_missing_shgate_sync=True,
        )
    except RuntimeError:
        caught = True
    assert caught, "Counterexample failed: missing __syncthreads() after sh_gate escaped trap!"

    print(f"PASS: R7 router_shgate_inline_r1 32-CTA SK8 ({len(cases)} CCT cases + 4 counterexamples) bit-exact!")


# ---------------------------------------------------------------------------
# C++ Source Parsing, 0-LMEM Audit & Wave L1A Contract Verification (R2/R4/R6/R8/R10/R11)
# ---------------------------------------------------------------------------

def strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)
    return code


def extract_brace_block(src: str, anchor: str) -> str:
    idx = src.find(anchor)
    assert idx != -1, f"Missing anchor: {anchor!r}"
    open_idx = src.find("{", idx)
    assert open_idx != -1, f"Missing opening brace after anchor: {anchor!r}"
    depth = 0
    in_line = False
    in_blk = False
    in_str = False
    in_chr = False
    i = open_idx
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_line:
            if c == "\n":
                in_line = False
        elif in_blk:
            if c == "*" and nxt == "/":
                in_blk = False
                i += 1
        elif in_str:
            if c == "\\":
                i += 1
            elif c == '"':
                in_str = False
        elif in_chr:
            if c == "\\":
                i += 1
            elif c == "'":
                in_chr = False
        else:
            if c == "/" and nxt == "/":
                in_line = True
                i += 1
            elif c == "/" and nxt == "*":
                in_blk = True
                i += 1
            elif c == '"':
                in_str = True
            elif c == "'":
                in_chr = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return src[idx : i + 1]
        i += 1
    raise AssertionError(f"Unbalanced braces for anchor: {anchor!r}")


def extract_kernel_def(src: str, name: str) -> str:
    """Locate the actual `__global__` definition of `name` (never matching call sites)."""
    pat = re.compile(
        r"(?:template\s*<[^>]*>\s*)?__global__\s+void\b[^{;]*\b" + re.escape(name) + r"\s*\(",
        flags=re.S,
    )
    m = pat.search(src)
    assert m is not None, f"Missing __global__ kernel definition for {name!r}"
    return extract_brace_block(src, src[m.start() : m.end()])


def _strip_shared_aggregates(code: str) -> str:
    out, i, n = [], 0, len(code)
    pat = re.compile(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+(?:alignas\s*\([^)]*\)\s*)?(?:union|struct)\b[^{;]*\{")
    while i < n:
        m = pat.search(code, i)
        if not m:
            out.append(code[i:])
            break
        out.append(code[i:m.start()])
        j, d = m.end() - 1, 0
        while j < n:
            if code[j] == "{":
                d += 1
            elif code[j] == "}":
                d -= 1
                if d == 0:
                    j += 1
                    break
            j += 1
        while j < n and code[j] != ";":
            j += 1
        i = min(n, j + 1)
    return "".join(out)


def assert_zero_local_arrays(kernel_block: str, label: str) -> None:
    clean = strip_comments(kernel_block)
    body = _strip_shared_aggregates(clean[clean.find("{") :])
    pat = re.compile(
        r"(?m)^[ \t]*(?!__shared__\b)(?!static\s+constexpr\b)(?!constexpr\b)"
        r"(?:const\s+)?(?:unsigned\s+)?(?:float|double|int|int8_t|int16_t|int32_t|int64_t|"
        r"uint8_t|uint16_t|uint32_t|uint64_t|uint2|uint4|float2|float4|__half|__half2)\s+"
        r"([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]"
    )
    offenders = pat.findall(body)
    assert not offenders, (
        f"0-LMEM VIOLATION: {label} declares non-__shared__ local array(s) {offenders}!"
    )


def is_inside_musa_guard(src: str, needle: str) -> bool:
    idx = src.find(needle)
    if idx == -1:
        return False
    depth = 0
    musa_depths: list[int] = []
    for line in src[:idx].splitlines():
        s = line.strip()
        if re.match(r"#\s*if\b", s):
            depth += 1
            if "__MUSA_BUILD__" in s:
                musa_depths.append(depth)
        elif re.match(r"#\s*ifdef\b", s):
            depth += 1
            if "__MUSA_BUILD__" in s:
                musa_depths.append(depth)
        elif re.match(r"#\s*ifndef\b", s):
            depth += 1
        elif re.match(r"#\s*elif\b", s):
            if musa_depths and musa_depths[-1] == depth:
                musa_depths.pop()
            if "__MUSA_BUILD__" in s:
                musa_depths.append(depth)
        elif re.match(r"#\s*else\b", s):
            if musa_depths and musa_depths[-1] == depth:
                musa_depths.pop()
        elif re.match(r"#\s*endif\b", s):
            if musa_depths and musa_depths[-1] == depth:
                musa_depths.pop()
            depth = max(0, depth - 1)
    return bool(musa_depths)


def extract_if_else_constexpr(body: str, cond_token: str) -> tuple[str, str]:
    """Extract (then_block, else_block) of `if constexpr (<cond_token>)`."""
    m = re.search(r"if\s+constexpr\s*\(\s*" + re.escape(cond_token) + r"\s*\)", body)
    assert m is not None, f"Missing `if constexpr ({cond_token})` block"
    then_blk = extract_brace_block(body[m.start() :], body[m.start() : m.end()])
    after_pos = m.start() + len(then_blk)
    rest = body[after_pos:]
    me = re.match(r"\s*else\b", rest)
    assert me is not None, f"Missing `else` branch after `if constexpr ({cond_token})`"
    else_blk = extract_brace_block(rest[me.start() :], rest[me.start() : me.end()])
    return then_blk, else_blk


def assert_2deep_prefetch_branch(
    branch: str,
    label: str,
    step: int,
    bound_pat: str,
    ptr_pat: str = r"wp",
) -> None:
    """Assert 2-deep register software prefetch: pre-loop load + guarded next-step load inside loop."""
    clean = strip_comments(branch)
    m_for = re.search(r"\bfor\s*\([^)]*\)", clean)
    assert m_for is not None, f"{label}: missing K-loop `for (...)`"
    pre_loop = clean[: m_for.start()]
    for_blk = extract_brace_block(clean[m_for.start() :], m_for.group(0))

    # 1) Pre-loop prefetch of first uint4 (must read weight pointer before loop starts)
    assert re.search(r"\buint4\b[^;\n]*=\s*" + ptr_pat + r"\s*\[", pre_loop), (
        f"{label}: missing 2-deep pre-loop initial uint4 prefetch from `{ptr_pat}[...]`!"
    )

    # 2) Loop stride check
    hdr = m_for.group(0)
    if step == 1:
        assert re.search(r"(\+\+\s*\w+|\w+\s*\+\+|\+=\s*1\b)", hdr), (
            f"{label}: expected step-1 loop header, got `{hdr}`"
        )
    else:
        assert re.search(rf"\+=\s*{step}\b", hdr), (
            f"{label}: expected K-loop stride `+= {step}`, got `{hdr}`"
        )

    # 3) Strict tail guard around the next-step prefetch inside the loop
    guard_pat = re.compile(
        rf"if\s*\(\s*\w+\s*\+\s*{step}\s*<\s*(?:{bound_pat})\s*\)"
        rf"|"
        rf"\(\s*\w+\s*\+\s*{step}\s*<\s*(?:{bound_pat})\s*\)\s*\?",
        flags=re.S,
    )
    m_guard = guard_pat.search(for_blk)
    assert m_guard is not None, (
        f"{label}: missing tail-guarded 2-deep prefetch condition `kt + {step} < ({bound_pat})`!"
    )

    # Verify the guarded statement actually prefetches next step `kt + step` from weight pointer
    after_guard = for_blk[m_guard.end() :]
    if after_guard.lstrip().startswith("{"):
        guarded_stmt = extract_brace_block(after_guard, "{")
    else:
        semi = after_guard.find(";")
        guarded_stmt = after_guard[: semi + 1] if semi != -1 else after_guard
    assert re.search(rf"{ptr_pat}\s*\[[^\]]*\+\s*{step}\b[^\]]*\]", guarded_stmt), (
        f"{label}: tail guard does not protect `{ptr_pat}[... + {step} ...]` prefetch!"
    )


def _check_r2_norm_down(hip_src: str) -> None:
    k_nd_name = "imma_gr_fused_norm_down_20x4x256_kernel"
    assert is_inside_musa_guard(hip_src, k_nd_name), f"R10: {k_nd_name} not inside #if defined(__MUSA_BUILD__)!"
    k_nd = extract_kernel_def(hip_src, k_nd_name)
    assert_zero_local_arrays(k_nd, k_nd_name)
    k_nd_clean = strip_comments(k_nd)
    k_nd_body = k_nd_clean[k_nd_clean.find("{") :]
    nd_u4, nd_u8 = extract_if_else_constexpr(k_nd_body, "IS_U4")
    assert_2deep_prefetch_branch(nd_u4, f"R2/{k_nd_name}[IS_U4]", step=4, bound_pat=r"k128_seg|k_seg")
    assert_2deep_prefetch_branch(nd_u8, f"R2/{k_nd_name}[U8]", step=4, bound_pat=r"k64_seg|k_seg")
    assert re.search(r"if\s*\(\s*sub_g\s*==\s*0\s*\)[^{]*\{[^}]*gr_xn", k_nd_body, flags=re.S), (
        f"R2/{k_nd_name}: missing exclusive `sub_g == 0` write of unscaled `gr_xn`!"
    )
    gr_pos = k_nd_body.find("gr_xn + stream_off")
    sm_pos = k_nd_body.find("w_smooth")
    assert gr_pos != -1 and sm_pos != -1 and gr_pos < sm_pos, (
        f"R2/{k_nd_name}: `gr_xn` MUST be written BEFORE applying `w_smooth`!"
    )


def _check_r4_moe_combine(hip_src: str) -> None:
    gr_fn = extract_brace_block(hip_src, "bool imma_gr_fused_norm_down_and_up_gate_mean(")
    gr_fn_clean = strip_comments(gr_fn)
    domoe_blk = None
    for m_domoe in re.finditer(r"if\s*\(\s*do_moe\s*\)", gr_fn_clean):
        cand = extract_brace_block(gr_fn_clean[m_domoe.start() :], m_domoe.group(0))
        if "pgrid" in cand or "<<<" in cand:
            domoe_blk = cand
            break
    assert domoe_blk is not None, "R4: missing `if (do_moe)` kernel launch branch!"

    assert re.search(r"pgrid\s*\([^)]*(?:n_pad\s*/\s*16\b|n_pad\s*>>\s*4\b)", domoe_blk), (
        "R4: `do_moe` pgrid not upgraded to 64-CTA (`n_pad / 16` or `n_pad >> 4`)!"
    )
    assert not re.search(r"pgrid\s*\([^)]*n_pad\s*/\s*32\b", domoe_blk), (
        "R4: `do_moe` pgrid still uses legacy 32-CTA `n_pad / 32`!"
    )
    m_mc_call = re.search(r"\b(imma_gr_fused_moe_combine_norm_down\w*)\s*<\s*true\s*>\s*<<<\s*pgrid\s*,\s*512\b", domoe_blk)
    assert m_mc_call is not None, "R4: cannot resolve 512T `moe_combine_norm_down` kernel call in `do_moe`!"
    k_mc_name = m_mc_call.group(1)

    assert is_inside_musa_guard(hip_src, k_mc_name), f"R10: {k_mc_name} not inside #if defined(__MUSA_BUILD__)!"
    k_mc = extract_kernel_def(hip_src, k_mc_name)
    assert_zero_local_arrays(k_mc, k_mc_name)
    k_mc_clean = strip_comments(k_mc)

    assert re.search(r"__launch_bounds__\s*\(\s*512\b", k_mc_clean), f"R4/{k_mc_name}: must use 512T launch bounds!"
    assert re.search(r"tid\s*>>\s*6\b", k_mc_clean) and re.search(r"tid\s*&\s*63\b", k_mc_clean), (
        f"R4/{k_mc_name}: missing SK8 thread mapping (`tid >> 6` and `tid & 63`)!"
    )
    assert re.search(r"\b(?:sub_g|b16)\s*>>\s*2\b", k_mc_clean) and re.search(r"\b(?:sub_g|b16)\s*&\s*3\b", k_mc_clean), (
        f"R4/{k_mc_name}: missing Contig64 16-row CTA mapping (`sub_g >> 2` and `sub_g & 3`)!"
    )
    assert re.search(
        r"if\s*\(\s*(?:(?:sub_g|b16)\s*==\s*0\s*&&\s*ks\s*==\s*0|ks\s*==\s*0\s*&&\s*(?:sub_g|b16)\s*==\s*0)\s*\)[^{]*\{[^}]*comb_out",
        k_mc_clean,
        flags=re.S,
    ), f"R4/{k_mc_name}: `comb_out` must be written exclusively by `sub_g == 0 && ks == 0`!"
    assert re.search(r"if\s*\(\s*(?:sub_g|b16)\s*==\s*0\s*\)[^{]*\{[^}]*gr_xn", k_mc_clean, flags=re.S), (
        f"R4/{k_mc_name}: `gr_xn` must be written exclusively by `sub_g == 0`!"
    )
    mc_u4, mc_u8 = extract_if_else_constexpr(k_mc_clean, "IS_U4")
    assert_2deep_prefetch_branch(mc_u4, f"R4/{k_mc_name}[IS_U4]", step=8, bound_pat=r"k128_seg|k_seg")
    assert_2deep_prefetch_branch(mc_u8, f"R4/{k_mc_name}[U8]", step=8, bound_pat=r"k64_seg|k_seg")
    assert re.search(r"sr_a\s*\[\s*k_sub\s*\*\s*16\b", k_mc_clean), (
        f"R4/{k_mc_name}: expected 16-row stride `sr_a[k_sub * 16 + ...]` for SK8!"
    )
    m_t16 = re.search(r"if\s*\(\s*tid\s*<\s*16\s*\)", k_mc_clean)
    assert m_t16 is not None, f"R4/{k_mc_name}: missing `if (tid < 16)` final 8-way reduction!"
    t16_blk = extract_brace_block(k_mc_clean[m_t16.start() :], m_t16.group(0))
    for arr in ("sr_a", "sr_w"):
        has_unrolled_8 = all(
            re.search(rf"\b{arr}\s*\[\s*(?:{off}\s*\+\s*tid|tid\s*\+\s*{off})\s*\]", t16_blk)
            for off in (16, 32, 48, 64, 80, 96, 112)
        )
        has_loop_8 = bool(
            re.search(r"for\s*\([^;]*;\s*\w+\s*<\s*8\s*;", t16_blk)
            and re.search(rf"\b{arr}\s*\[", t16_blk)
        )
        assert has_unrolled_8 or has_loop_8, (
            f"R4/{k_mc_name}: final reduction in `if (tid < 16)` must sum ALL 8 SK8 `{arr}` partials (0..112)!"
        )
    assert re.search(r"partials\s*\[[^\]]*\*\s*16\s*\+\s*tid\s*\)?\s*\]", t16_blk), (
        f"R4/{k_mc_name}: `partials` store offset must use `sub_g * 16 + tid`!"
    )


def _check_r6_finish_up(hip_src: str) -> None:
    gr_fn = extract_brace_block(hip_src, "bool imma_gr_fused_norm_down_and_up_gate_mean(")
    gr_fn_clean = strip_comments(gr_fn)
    assert re.search(r"ugrid\s*\(\s*64u?\s*,", gr_fn_clean), (
        "R6: `ugrid` not upgraded to 64 CTAs (`dim3 ugrid(64u, unsigned(rows))`)!"
    )
    assert not re.search(r"ugrid\s*\(\s*32u?\s*,", gr_fn_clean), (
        "R6: `ugrid` still uses legacy 32 CTAs!"
    )
    m_up_call = re.search(r"\b(imma_gr_finish_up_gate_mean\w*)\s*<\s*true\s*,\s*true\s*>\s*<<<\s*ugrid\s*,\s*256\b", gr_fn_clean)
    assert m_up_call is not None, "R6: cannot resolve 256T `finish_up_gate_mean` kernel call!"
    k_up_name = m_up_call.group(1)

    assert is_inside_musa_guard(hip_src, k_up_name), f"R10: {k_up_name} not inside #if defined(__MUSA_BUILD__)!"
    k_up = extract_kernel_def(hip_src, k_up_name)
    assert_zero_local_arrays(k_up, k_up_name)
    k_up_clean = strip_comments(k_up)

    assert re.search(r"tid\s*>>\s*7\b", k_up_clean) and re.search(r"tid\s*&\s*127\b", k_up_clean), (
        f"R6/{k_up_name}: missing 2-streams-per-half split (`tid >> 7` and `tid & 127`)!"
    )
    has_inline_sub32 = bool(re.search(r"\(\s*b32\s*&\s*1\s*\)\s*(?:\*\s*128\b|<<\s*7\b)", k_up_clean))
    m_sub32_var = re.search(r"\b([A-Za-z_]\w*)\s*=\s*b32\s*&\s*1\b", k_up_clean)
    has_named_sub32 = bool(
        m_sub32_var
        and re.search(rf"\b{re.escape(m_sub32_var.group(1))}\s*(?:\*\s*128\b|<<\s*7\b)", k_up_clean)
    )
    assert re.search(r"\bb32\s*>>\s*1\b", k_up_clean) and (has_inline_sub32 or has_named_sub32), (
        f"R6/{k_up_name}: missing Contig64 32-col CTA mapping (`b32 >> 1` and `(b32 & 1) * 128`)!"
    )
    assert re.search(r"__shared__\s+float\s+s_ao\s*\[\s*32\s*\]", k_up_clean), (
        f"R6/{k_up_name}: `UPDATE_R` must shrink `s_ao` to `s_ao[32]` for 32-col CTAs!"
    )
    assert re.search(r"if\s*\(\s*tid\s*<\s*128\s*\)", k_up_clean), (
        f"R6/{k_up_name}: `UPDATE_R` r_io write MUST be guarded by `if (tid < 128)` (4 streams x 32 cols)!"
    )
    m_t128 = re.search(r"if\s*\(\s*tid\s*<\s*128\s*\)", k_up_clean)
    t128_blk = extract_brace_block(k_up_clean[m_t128.start() :], m_t128.group(0))
    assert re.search(r"tid\s*>>\s*5\b", t128_blk) and re.search(r"tid\s*&\s*31\b", t128_blk) and "r_io" in t128_blk, (
        f"R6/{k_up_name}: `if (tid < 128)` must update `r_io` with `c = tid >> 5` and `col = tid & 31`!"
    )
    assert re.search(r"b32\s*==\s*0\b[^;{]*out_inj", k_up_clean, flags=re.S) or re.search(
        r"if\s*\([^)]*b32\s*==\s*0[^)]*\)[^{]*\{[^}]*out_inj", k_up_clean, flags=re.S
    ), f"R6/{k_up_name}: `out_inj` must be written exclusively by `b32 == 0`!"
    assert re.search(r"if\s*\([^)]*b32\s*==\s*0[^)]*gr_lo[^)]*\)", k_up_clean), (
        f"R6/{k_up_name}: `gr_lo` must be written exclusively by `b32 == 0`!"
    )
    up_u4, up_u8 = extract_if_else_constexpr(k_up_clean, "IS_U4_UP")
    assert_2deep_prefetch_branch(up_u4, f"R6/{k_up_name}[IS_U4_UP]", step=1, bound_pat=r"k128", ptr_pat=r"wp\w*")
    assert_2deep_prefetch_branch(up_u8, f"R6/{k_up_name}[U8]", step=1, bound_pat=r"k64", ptr_pat=r"wp\w*")
    assert re.search(r"__shared__\s+float\s+\w+\s*\[\s*32\s*\]", k_up_clean.replace("s_ao[32]", "")), (
        f"R6/{k_up_name}: missing 32-float SMEM buffer to merge `half == 1` into `half == 0`!"
    )
    m_mix_store = re.search(r"out_mixed\s*\[", k_up_clean)
    assert m_mix_store is not None
    last_shfl = k_up_clean.rfind("__shfl_xor_sync", 0, m_mix_store.start())
    assert last_shfl != -1, f"R6/{k_up_name}: missing k4 shuffle reduction before `out_mixed`!"
    between_shfl_and_store = k_up_clean[last_shfl : m_mix_store.start()]
    assert "__syncthreads()" in between_shfl_and_store, (
        f"R6/{k_up_name}: missing `__syncthreads()` between `half == 1` SMEM write and `half == 0` `out_mixed` merge!"
    )


def _check_r8_router(hip_src: str) -> None:
    k_rt_name = "imma_u8_router_shgate_inline_r1_kernel"
    assert is_inside_musa_guard(hip_src, k_rt_name), f"R10: {k_rt_name} not inside #if defined(__MUSA_BUILD__)!"
    k_rt = extract_kernel_def(hip_src, k_rt_name)
    assert_zero_local_arrays(k_rt, k_rt_name)
    k_rt_clean = strip_comments(k_rt)

    assert "n_b16" not in k_rt_clean, f"R8/{k_rt_name}: legacy 17-CTA `n_b16` branch must be removed!"
    m_blk0_sg = re.search(r"if\s*\(\s*blk\s*==\s*0\s*\)", k_rt_clean)
    assert m_blk0_sg is not None, f"R8/{k_rt_name}: missing `if (blk == 0)` piggybacked `sh_gate` block!"
    blk0_sg = extract_brace_block(k_rt_clean[m_blk0_sg.start() :], m_blk0_sg.group(0))
    assert "sg_out" in blk0_sg and "imma_block_sum_f_256_shfl" in blk0_sg, (
        f"R8/{k_rt_name}: first `if (blk == 0)` must compute `sh_gate` and write `sg_out[0]`!"
    )
    assert not re.search(r"\breturn\s*;", blk0_sg), (
        f"R8/{k_rt_name}: CTA 0 `sh_gate` block MUST NOT `return;` (it must continue to inline_quant & rows 0..7)!"
    )
    sg_pos = blk0_sg.find("sg_out")
    assert "__syncthreads()" in blk0_sg[sg_pos:], (
        f"R8/{k_rt_name}: missing `__syncthreads()` after CTA 0 `sh_gate` write before SMEM reuse / inline_quant!"
    )
    assert re.search(r"tid\s*>>\s*5\b", k_rt_clean) and re.search(r"tid\s*&\s*31\b", k_rt_clean), (
        f"R8/{k_rt_name}: missing SK8 thread split (`tid >> 5` and `tid & 31`)!"
    )
    assert re.search(r"blk\s*>>\s*3\b", k_rt_clean), (
        f"R8/{k_rt_name}: missing Contig64 `b64 = blk >> 3` mapping!"
    )
    assert_2deep_prefetch_branch(k_rt_clean, f"R8/{k_rt_name}", step=8, bound_pat=r"32u?")
    m_t8 = re.search(r"if\s*\(\s*tid\s*<\s*8\s*\)", k_rt_clean)
    assert m_t8 is not None, f"R8/{k_rt_name}: missing `if (tid < 8)` final 8-way reduction!"
    t8_blk = extract_brace_block(k_rt_clean[m_t8.start() :], m_t8.group(0))
    has_rt_unroll8 = all(
        re.search(rf"\bsr\s*\[\s*(?:{off}\s*\+\s*tid|tid\s*\+\s*{off})\s*\]", t8_blk)
        for off in (8, 16, 24, 32, 40, 48, 56)
    )
    has_rt_loop8 = bool(re.search(r"for\s*\([^;]*;\s*\w+\s*<\s*8\s*;", t8_blk) and re.search(r"\bsr\s*\[", t8_blk))
    assert has_rt_unroll8 or has_rt_loop8, (
        f"R8/{k_rt_name}: `if (tid < 8)` must sum ALL 8 SK8 partials (0..56)!"
    )
    assert re.search(r"blk\s*\*\s*8\s*\+\s*tid\b", t8_blk), (
        f"R8/{k_rt_name}: expected `mr = blk * 8 + tid`!"
    )
    assert re.search(r"if\s*\(\s*mr\s*<\s*n_expert\s*\)", t8_blk), (
        f"R8/{k_rt_name}: missing `if (mr < n_expert)` OOB guard on `rl_out[mr]`!"
    )

    rt_fn = extract_brace_block(hip_src, "bool imma_u8_router_and_shgate(")
    rt_fn_clean = strip_comments(rt_fn)
    m_r1 = re.search(r"if\s*\(\s*rows\s*==\s*1\s*\)", rt_fn_clean)
    assert m_r1 is not None, "R8: missing `if (rows == 1)` launch branch in `imma_u8_router_and_shgate`!"
    r1_blk = extract_brace_block(rt_fn_clean[m_r1.start() :], m_r1.group(0))
    m_r1_grid = re.search(r"imma_u8_router_shgate_inline_r1_kernel\s*<\s*true\s*>\s*<<<\s*([^,]+)\s*,\s*256", r1_blk)
    assert m_r1_grid is not None, "R8: missing `imma_u8_router_shgate_inline_r1_kernel<true><<<..., 256` launch!"
    r1_grid_expr = m_r1_grid.group(1).strip()
    if re.fullmatch(r"[A-Za-z_]\w*", r1_grid_expr):
        m_decl = re.search(rf"\b{re.escape(r1_grid_expr)}\s*=\s*([^;]+);", rt_fn_clean[: m_r1.start() + len(r1_blk)])
        assert m_decl is not None, f"R8: cannot find definition of `{r1_grid_expr}`!"
        r1_grid_val = m_decl.group(1)
    else:
        r1_grid_val = r1_grid_expr
    assert re.search(r"(?:n_out\s*>>\s*3\b|\(\s*w_router\.n_out\s*\+\s*7\s*\)\s*>>\s*3\b|n_out\s*/\s*8\b)", r1_grid_val), (
        f"R8: `rows == 1` router grid must be 32-CTA (`n_out >> 3` or `(n_out + 7) >> 3`), got `{r1_grid_val}`!"
    )
    assert "+ 1" not in r1_grid_val, (
        f"R8: `rows == 1` router grid must NOT add `+ 1` extra sh_gate CTA (`{r1_grid_val}`)!"
    )

    m_r2 = re.search(r"else\s+if\s*\(\s*rows\s*==\s*2\s*\)", rt_fn_clean)
    assert m_r2 is not None, "R8: missing `else if (rows == 2)` branch!"
    r2_blk = extract_brace_block(rt_fn_clean[m_r2.start() :], m_r2.group(0))
    m_r2_grid = re.search(r"imma_u8_router_shgate_inline_rN_kernel\s*<\s*true\s*,\s*2\s*>\s*<<<\s*([^,]+)\s*,\s*256", r2_blk)
    assert m_r2_grid is not None
    r2_grid_expr = m_r2_grid.group(1).strip()
    if re.fullmatch(r"[A-Za-z_]\w*", r2_grid_expr):
        m_decl2 = re.search(rf"\b{re.escape(r2_grid_expr)}\s*=\s*([^;]+);", rt_fn_clean[: m_r2.start() + len(r2_blk)])
        assert m_decl2 is not None
        r2_grid_val = m_decl2.group(1)
    else:
        r2_grid_val = r2_grid_expr
    assert re.search(r"(?:n_out\s*>>\s*4\s*\)\s*\+\s*1|n_out\s*\+\s*7\s*\)\s*>>\s*3)\b", r2_grid_val), (
        f"R8: `rows >= 2` rN router grid invalid (`{r2_grid_val}`; expected 17-CTA `(n_out >> 4) + 1` or Wave M2 O-20b 32-CTA `(n_out + 7) >> 3`)!"
    )


def _check_r4_moe_combine_l4a_48reg(hip_src: str) -> None:
    """Wave L4A 48-reg guard for real repo: 40-CTA `n_pad / 32` (regs=43) supersedes 80-CTA SK8 (regs=51)."""
    gr_fn = extract_brace_block(hip_src, "bool imma_gr_fused_norm_down_and_up_gate_mean(")
    gr_fn_clean = strip_comments(gr_fn)
    domoe_blk = None
    for m_domoe in re.finditer(r"if\s*\(\s*do_moe\s*\)", gr_fn_clean):
        cand = extract_brace_block(gr_fn_clean[m_domoe.start() :], m_domoe.group(0))
        if "imma_gr_prep_norm_quant_kernel" in cand:
            continue
        if "pgrid" in cand or "imma_gr_fused_moe_combine_norm_down" in cand:
            domoe_blk = cand
            break
    assert domoe_blk is not None, "R4-L4A: missing `if (do_moe)` kernel launch branch!"
    assert re.search(r"pgrid\s*\([^)]*(?:n_pad|\(\s*n_act\s*\+\s*31\s*\))\s*/\s*32\b", domoe_blk), (
        "R4-L4A: `do_moe` pgrid must stay at <=40-CTA `n_pad / 32` or `(n_act + 31) / 32` (Wave L4A 48-reg / M6-A zero-skip guard)!"
    )
    m_mc_call = re.search(r"\b(imma_gr_fused_moe_combine_norm_down\w*)\s*<\s*true\s*>\s*<<<\s*pgrid\s*,\s*512\b", domoe_blk)
    assert m_mc_call is not None, "R4-L4A: cannot resolve 512T `moe_combine_norm_down` kernel call in `do_moe`!"
    k_mc_name = m_mc_call.group(1)
    assert is_inside_musa_guard(hip_src, k_mc_name), f"R10: {k_mc_name} not inside #if defined(__MUSA_BUILD__)!"
    k_mc = extract_kernel_def(hip_src, k_mc_name)
    assert_zero_local_arrays(k_mc, k_mc_name)


def check_source_contracts(hip_src: str, *, real_repo_l4a: bool = False) -> None:
    """Strict static Wave L1A contract audit across all 4 kernels (aggregates all slice failures)."""
    r4_fn = _check_r4_moe_combine_l4a_48reg if real_repo_l4a else _check_r4_moe_combine
    failures: list[str] = []
    for fn in (_check_r2_norm_down, r4_fn, _check_r6_finish_up, _check_r8_router):
        try:
            fn(hip_src)
        except AssertionError as exc:
            failures.append(str(exc))
    if failures:
        raise AssertionError("Wave L1A contract audit RED (" + str(len(failures)) + "/4 slices failed):\n  - " + "\n  - ".join(failures))


# ---------------------------------------------------------------------------
# Part 6 (R12): 16 Adversarial Mutation Self-Checks (Prove Zero Blind Spots!)
# ---------------------------------------------------------------------------

CANONICAL_WAVE_L1A_SKELETON = r"""
#if defined(__MUSA_BUILD__)
template <bool IS_U4, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_20x4x256_kernel(const uint4* __restrict__ w, float* __restrict__ gr_xn,
                                        const uint16_t* __restrict__ w_smooth, float* __restrict__ partials,
                                        int n_in, int n_out_padded) {
    const int sub_g = int(blockIdx.x), ks = int(blockIdx.y), row = int(blockIdx.z);
    const int b64 = sub_g >> 2, sub = sub_g & 3, tid = int(threadIdx.x);
    __shared__ uint32_t sx[512];
    const size_t stream_off = (size_t(row) * 4u + size_t(ks)) * 2048u;
    if (sub_g == 0) {
        float4* xn4 = reinterpret_cast<float4*>(gr_xn + stream_off);
        xn4[tid] = make_float4(0,0,0,0);
    }
    if (w_smooth) { (void)w_smooth; }
    const int lane64 = tid & 63, k_sub = tid >> 6, k4 = tid & 3;
    unsigned int acc = 0u, wsum = 0u;
    if constexpr (IS_U4) {
        const int k128 = n_in >> 7, k128_seg = k128 >> 2, kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64);
        uint4 wv = wp[size_t(kt_beg + k_sub) * 256u];
        for (int kt = k_sub; kt < k128_seg; kt += 4) {
            uint4 nxt;
            if (kt + 4 < k128_seg) nxt = wp[size_t(kt_beg + kt + 4) * 256u];
            acc += wv.x;
            wv = nxt;
        }
    } else {
        const int k64 = n_in >> 6, k64_seg = k64 >> 2, kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64);
        uint4 wv = wp[size_t(kt_beg + k_sub) * 256u];
        for (int kt = k_sub; kt < k64_seg; kt += 4) {
            uint4 nxt;
            if (kt + 4 < k64_seg) nxt = wp[size_t(kt_beg + kt + 4) * 256u];
            acc += wv.x;
            wv = nxt;
        }
    }
    __shared__ unsigned int sr_a[64], sr_w[64];
    if (tid < 16) partials[sub_g * 16 + tid] = float(sr_a[tid]);
}

template <bool IS_U4>
__global__ void __launch_bounds__(512, 2)
imma_gr_fused_moe_combine_norm_down_16x4x512_kernel(const uint4* __restrict__ w, float* __restrict__ gr_xn,
                                                    float* __restrict__ comb_out, float* __restrict__ partials,
                                                    int n_in, int n_out_padded) {
    const int sub_g = int(blockIdx.x), ks = int(blockIdx.y), row = int(blockIdx.z), tid = int(threadIdx.x);
    __shared__ uint32_t sx[512];
    if (sub_g == 0 && ks == 0) {
        reinterpret_cast<float4*>(comb_out + size_t(row) * 2048u)[tid] = make_float4(0,0,0,0);
    }
    if (sub_g == 0) {
        reinterpret_cast<float4*>(gr_xn + (size_t(row) * 4u + size_t(ks)) * 2048u)[tid] = make_float4(0,0,0,0);
    }
    const int b64 = sub_g >> 2, sub = sub_g & 3, lane64 = tid & 63, k_sub = tid >> 6, k4 = tid & 3;
    unsigned int acc = 0u, wsum = 0u;
    if constexpr (IS_U4) {
        const int k128 = n_in >> 7, k128_seg = k128 >> 2, kt_beg = ks * k128_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k128) * 4u + size_t(sub)) * 64u + size_t(lane64);
        uint4 wv = wp[size_t(kt_beg + k_sub) * 256u];
        for (int kt = k_sub; kt < k128_seg; kt += 8) {
            uint4 nxt;
            if (kt + 8 < k128_seg) nxt = wp[size_t(kt_beg + kt + 8) * 256u];
            acc += wv.x;
            wv = nxt;
        }
    } else {
        const int k64 = n_in >> 6, k64_seg = k64 >> 2, kt_beg = ks * k64_seg;
        const uint4* wp = w + (size_t(b64) * size_t(k64) * 4u + size_t(sub)) * 64u + size_t(lane64);
        uint4 wv = wp[size_t(kt_beg + k_sub) * 256u];
        for (int kt = k_sub; kt < k64_seg; kt += 8) {
            uint4 nxt;
            if (kt + 8 < k64_seg) nxt = wp[size_t(kt_beg + kt + 8) * 256u];
            acc += wv.x;
            wv = nxt;
        }
    }
    __shared__ unsigned int sr_a[128], sr_w[128];
    if (k4 == 0) { sr_a[k_sub * 16 + (lane64 >> 2)] = acc; sr_w[k_sub * 16 + (lane64 >> 2)] = wsum; }
    __syncthreads();
    if (tid < 16) {
        const uint32_t dot_u = sr_a[tid] + sr_a[16 + tid] + sr_a[32 + tid] + sr_a[48 + tid]
                             + sr_a[64 + tid] + sr_a[80 + tid] + sr_a[96 + tid] + sr_a[112 + tid];
        const uint32_t ws_u  = sr_w[tid] + sr_w[16 + tid] + sr_w[32 + tid] + sr_w[48 + tid]
                             + sr_w[64 + tid] + sr_w[80 + tid] + sr_w[96 + tid] + sr_w[112 + tid];
        partials[(size_t(row) * 4u + size_t(ks)) * size_t(n_out_padded) + size_t(sub_g * 16 + tid)] = float(dot_u - ws_u);
    }
}

template <bool IS_U4_UP, bool UPDATE_R>
__global__ void __launch_bounds__(256, 4)
imma_gr_finish_up_gate_mean_64x256_kernel(const uint4* __restrict__ w_up, float* __restrict__ gr_lo,
                                          float* __restrict__ out_inj, bool fused_inj,
                                          float* __restrict__ out_mixed, float* __restrict__ r_io,
                                          const float* __restrict__ prev_ao, int hc_lr) {
    const int b32 = int(blockIdx.x), row = int(blockIdx.y), tid = int(threadIdx.x);
    const int half = tid >> 7, l128 = tid & 127, b64 = b32 >> 1, loff = (b32 & 1) * 128 + l128;
    __shared__ float s_ao[32];
    __shared__ float s_mix[32];
    __shared__ float s_gw[4];
    if constexpr (UPDATE_R) {
        if (tid < 32) s_ao[tid] = prev_ao[b32 * 32 + tid];
    }
    if (b32 == 0 && fused_inj && out_inj && tid < 4) { out_inj[tid] = 0.0f; }
    if (b32 == 0 && gr_lo) gr_lo[tid] = 0.0f;
    if constexpr (UPDATE_R) {
        if (tid < 128) {
            const int c = tid >> 5;
            const int col = tid & 31;
            r_io[c * 2048 + b32 * 32 + col] = s_ao[col] * s_gw[c];
        }
    }
    unsigned int a0 = 0u, a1 = 0u;
    if constexpr (IS_U4_UP) {
        const int k128 = hc_lr >> 7;
        const size_t step_c = 32u * size_t(k128) * 256u;
        const uint4* wp0 = w_up + (size_t(half) * 2u * 32u + size_t(b64)) * size_t(k128) * 256u + size_t(loff);
        const uint4* wp1 = wp0 + step_c;
        uint4 wa = wp0[0];
        for (int kt = 0; kt < k128; ++kt) {
            uint4 wb = wp1[size_t(kt) * 256u];
            a0 += wa.x;
            if (kt + 1 < k128) wa = wp0[size_t(kt + 1) * 256u];
            a1 += wb.x;
        }
    } else {
        const int k64 = hc_lr >> 6;
        const size_t step_c = 32u * size_t(k64) * 256u;
        const uint4* wp0 = w_up + (size_t(half) * 2u * 32u + size_t(b64)) * size_t(k64) * 256u + size_t(loff);
        const uint4* wp1 = wp0 + step_c;
        uint4 wa = wp0[0];
        for (int kt = 0; kt < k64; ++kt) {
            uint4 wb = wp1[size_t(kt) * 256u];
            a0 += wa.x;
            if (kt + 1 < k64) wa = wp0[size_t(kt + 1) * 256u];
            a1 += wb.x;
        }
    }
    a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
    if (half == 1 && (l128 & 3) == 0) s_mix[l128 >> 2] = float(a0);
    __syncthreads();
    if (half == 0 && (l128 & 3) == 0) {
        out_mixed[b32 * 32 + (l128 >> 2)] = (float(a0) + s_mix[l128 >> 2]) * 0.25f;
    }
}

template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_inline_r1_kernel(const uint4* __restrict__ w64, float* __restrict__ rl_out,
                                       float* __restrict__ sg_out, int n_expert) {
    const int blk = int(blockIdx.x), tid = int(threadIdx.x);
    if (blk == 0) {
        __shared__ float sf[8];
        const float tot = imma_block_sum_f_256_shfl(0.0f, sf);
        if (tid == 0) sg_out[0] = tot;
        __syncthreads();
    }
    const int b64 = blk >> 3, sub16 = (blk >> 1) & 3, sub8 = blk & 1;
    const int lane32 = tid & 31, k_sub = tid >> 5, k4 = tid & 3;
    const uint4* wp = w64 + (size_t(b64) * 32u * 4u + size_t(sub16)) * 64u + size_t(sub8 * 32 + lane32);
    unsigned int acc = 0u;
    uint4 wv = wp[size_t(k_sub) * 256u];
    for (int kt = k_sub; kt < 32; kt += 8) {
        uint4 nxt;
        if (kt + 8 < 32) nxt = wp[size_t(kt + 8) * 256u];
        acc += wv.x;
        wv = nxt;
    }
    __shared__ unsigned int sr[64];
    if (k4 == 0) sr[k_sub * 8 + (lane32 >> 2)] = acc;
    __syncthreads();
    if (tid < 8) {
        const int mr = blk * 8 + tid;
        if (mr < n_expert) {
            const uint32_t dot_u = sr[tid] + sr[8 + tid] + sr[16 + tid] + sr[24 + tid]
                                 + sr[32 + tid] + sr[40 + tid] + sr[48 + tid] + sr[56 + tid];
            rl_out[mr] = float(dot_u);
        }
    }
}

bool imma_u8_router_and_shgate(const ImmaU8Meta& w_router, int rows, cudaStream_t s) {
    const unsigned grid_x = unsigned((w_router.n_out >> 4) + 1);
    const unsigned r1_grid_x = unsigned((w_router.n_out + 7) >> 3);
    if (rows == 1) {
        imma_u8_router_shgate_inline_r1_kernel<true><<<r1_grid_x, 256, 0, s>>>(nullptr, nullptr, nullptr, 256);
    } else if (rows == 2) {
        imma_u8_router_shgate_inline_rN_kernel<true, 2><<<grid_x, 256, 0, s>>>(nullptr, nullptr, nullptr, 256, 2);
    }
    return true;
}

bool imma_gr_fused_norm_down_and_up_gate_mean(int n_pad, int rows, bool do_moe, cudaStream_t s) {
    if (do_moe) {
        const dim3 pgrid(unsigned(n_pad / 16), 4u, unsigned(rows));
        imma_gr_fused_moe_combine_norm_down_16x4x512_kernel<true><<<pgrid, 512, 0, s>>>(nullptr, nullptr, nullptr, nullptr, 8192, n_pad);
    }
    const dim3 ugrid(64u, unsigned(rows));
    imma_gr_finish_up_gate_mean_64x256_kernel<true, true><<<ugrid, 256, 0, s>>>(nullptr, nullptr, nullptr, true, nullptr, nullptr, nullptr, 256);
    return true;
}
#endif
"""


def test_r12_adversarial_mutation_self_checks(live_hip: str) -> None:
    # Prefer live_hip as mutation base once Wave L1A is GREEN; fall back to canonical skeleton during TDD RED.
    try:
        check_source_contracts(live_hip)
        base = live_hip
        mode = "live-source"
    except AssertionError:
        check_source_contracts(CANONICAL_WAVE_L1A_SKELETON)
        base = CANONICAL_WAVE_L1A_SKELETON
        mode = "canonical-skeleton"

    def replace_in_kernel(src: str, kname: str, old: str, new: str) -> str:
        blk = extract_kernel_def(src, kname)
        assert old in blk, f"Pattern {old!r} not found in {kname}"
        return src.replace(blk, blk.replace(old, new, 1), 1)

    def sub_in_kernel(src: str, kname: str, pat: str, repl: str) -> str:
        blk = extract_kernel_def(src, kname)
        nblk, cnt = re.subn(pat, repl, blk, count=1, flags=re.S)
        assert cnt == 1, f"Regex {pat!r} did not match in {kname}"
        return src.replace(blk, nblk, 1)

    # Resolve dynamic kernel names on chosen base
    gr_fn = strip_comments(extract_brace_block(base, "bool imma_gr_fused_norm_down_and_up_gate_mean("))
    mc_name = re.search(r"\b(imma_gr_fused_moe_combine_norm_down\w*)\s*<\s*true\s*>\s*<<<", gr_fn).group(1)
    up_name = re.search(r"\b(imma_gr_finish_up_gate_mean\w*)\s*<\s*true\s*,\s*true\s*>\s*<<<", gr_fn).group(1)

    mutations: list[tuple[str, Callable[[str], str]]] = [
        (
            "M01_norm_down_drop_u4_2deep_guard",
            lambda s: sub_in_kernel(
                s, "imma_gr_fused_norm_down_20x4x256_kernel",
                r"\(\s*\w+\s*\+\s*4\s*<\s*(?:k128_seg|k_seg)\s*\)",
                "(true)",
            ),
        ),
        (
            "M02_norm_down_drop_u8_preloop_prefetch",
            lambda s: sub_in_kernel(
                s,
                "imma_gr_fused_norm_down_20x4x256_kernel",
                r"(if\s+constexpr\s*\(\s*IS_U4\s*\).*?\belse\s*\{.*?)uint4\s+\w+\s*=\s*wp\s*\[[^\]]+\]\s*;",
                r"\1/* removed pre-loop prefetch */",
            ),
        ),
        (
            "M03_norm_down_inject_local_array_lmem",
            lambda s: sub_in_kernel(s, "imma_gr_fused_norm_down_20x4x256_kernel", r"unsigned int acc", "uint4 wbuf[2];\n    unsigned int acc"),
        ),
        (
            "M04_moe_combine_pgrid_reverts_div32",
            lambda s: re.sub(
                r"(if\s*\(\s*do_moe\s*\)\s*\{\s*const\s+dim3\s+pgrid\s*\(\s*unsigned\s*\(\s*n_pad\s*)(?:/\s*16|>>\s*4)",
                r"\1/ 32",
                s,
                count=1,
            ),
        ),
        (
            "M05_moe_combine_reverts_sk4",
            lambda s: sub_in_kernel(s, mc_name, r"tid\s*>>\s*6\b", "tid >> 7"),
        ),
        (
            "M06_moe_combine_drops_upper4_reduction",
            lambda s: sub_in_kernel(s, mc_name, r"\+\s*sr_a\s*\[\s*(?:64\s*\+\s*tid|tid\s*\+\s*64)\s*\].*?sr_a\s*\[\s*(?:112\s*\+\s*tid|tid\s*\+\s*112)\s*\]", ""),
        ),
        (
            "M07_moe_combine_drops_subg0_comb_out_guard",
            lambda s: sub_in_kernel(s, mc_name, r"if\s*\(\s*(?:(?:sub_g|b16)\s*==\s*0\s*&&\s*ks\s*==\s*0|ks\s*==\s*0\s*&&\s*(?:sub_g|b16)\s*==\s*0)\s*\)", "if (ks == 0)"),
        ),
        (
            "M08_finish_up_ugrid_reverts_32",
            lambda s: re.sub(r"ugrid\s*\(\s*64u?\s*,", "ugrid(32u,", s, count=1),
        ),
        (
            "M09_finish_up_drops_k128_1_guard",
            lambda s: sub_in_kernel(s, up_name, r"\(\s*\w+\s*\+\s*1\s*<\s*k128\s*\)", "(true)"),
        ),
        (
            "M10_finish_up_drops_tid128_r_io_guard",
            lambda s: sub_in_kernel(s, up_name, r"if\s*\(\s*tid\s*<\s*128\s*\)", "if (true)"),
        ),
        (
            "M11_finish_up_drops_half_merge_syncthreads",
            lambda s: sub_in_kernel(s, up_name, r"(__shfl_xor_sync.*?)__syncthreads\s*\(\s*\)\s*;", r"\1/* dropped sync */"),
        ),
        (
            "M12_router_drops_shgate_syncthreads",
            lambda s: sub_in_kernel(s, "imma_u8_router_shgate_inline_r1_kernel", r"(sg_out\[0\]\s*=\s*[^;]+;\s*)__syncthreads\s*\(\s*\)\s*;", r"\1/* dropped sync */"),
        ),
        (
            "M13_router_cta0_keeps_early_return",
            lambda s: sub_in_kernel(s, "imma_u8_router_shgate_inline_r1_kernel", r"(sg_out\[0\]\s*=\s*[^;]+;)", r"\1 return;"),
        ),
        (
            "M14_router_drops_mr_bounds_check",
            lambda s: sub_in_kernel(s, "imma_u8_router_shgate_inline_r1_kernel", r"if\s*\(\s*mr\s*<\s*n_expert\s*\)", "if (true)"),
        ),
        (
            "M15_router_clobbers_rN_grid",
            lambda s: re.sub(r"unsigned\s*\(\s*\(\s*w_router\.n_out\s*>>\s*4\s*\)\s*\+\s*1\s*\)", "unsigned(w_router.n_out >> 3)", s, count=1),
        ),
        (
            "M16_router_r1_grid_still_17cta",
            lambda s: re.sub(r"(imma_u8_router_shgate_inline_r1_kernel\s*<\s*true\s*>\s*<<<\s*)[^,]+,", r"\1unsigned((w_router.n_out >> 4) + 1),", s, count=1),
        ),
        (
            "M17_router_drops_2deep_tail_guard",
            lambda s: sub_in_kernel(s, "imma_u8_router_shgate_inline_r1_kernel", r"\(\s*\w+\s*\+\s*8\s*<\s*32u?\s*\)", "(true)"),
        ),
        (
            "M18_moe_combine_drops_u4_2deep_guard",
            lambda s: sub_in_kernel(s, mc_name, r"\(\s*\w+\s*\+\s*8\s*<\s*(?:k128_seg|k_seg)\s*\)", "(true)"),
        ),
    ]

    for mname, mut_fn in mutations:
        mutated = mut_fn(base)
        assert mutated != base, f"Mutation {mname} was a no-op!"
        caught = False
        try:
            check_source_contracts(mutated)
        except AssertionError:
            caught = True
        assert caught, f"SELF-CHECK FAILURE: negative mutation {mname} escaped check_source_contracts!"

    print(f"PASS: R12 All {len(mutations)} adversarial negative mutations caught loudly ({mode})!")


def main() -> int:
    hip_src = HIP_PATH.read_text(encoding="utf-8")
    test_r1_norm_down_2deep_matrix()
    test_r3_moe_combine_64cta_sk8_matrix()
    test_r5_finish_up_64cta_matrix()
    test_r7_router_32cta_sk8_matrix()
    test_r12_adversarial_mutation_self_checks(hip_src)
    check_source_contracts(hip_src, real_repo_l4a=True)
    print("PASS: Wave L Slice L1A (HC 4-Stream U8/U4 + Router 32-CTA SK8 + L4A 48-reg guard) ALL GREEN!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
