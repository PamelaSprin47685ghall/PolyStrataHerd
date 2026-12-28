#!/usr/bin/env python3
"""Wave L4D-QSA adversarial TDD & Constrained Combinatorial Testing (CCT) suite:
MUSA QSA Empty-Split Fast Early-Out + Spin-Free Last-Arriver Fused Merge.

Target under test (strictly under #if defined(__MUSA_BUILD__)):
  features/turboquant-kv/src/attention_overhaul.hip

Ordered Requirements (N = 10 -> prioritized physically meaningful subsets of 2^N):
  R1  MUSA_GUARD               All new L4D-QSA code strictly under #if defined(__MUSA_BUILD__).
  R2  EMPTY_SPLIT_EARLY_OUT    Compute n/tiles/begin/end BEFORE any query touch (s_args.query
                               park / direct qh load) & scan; empty split (begin >= end)
                               writes ONLY 64B header (hdr={-inf, 0.f}) then returns, skips
                               8192B acc write (>100x). Two-stage: scan NEVER arrives on
                               done_cnt (no atomicAdd(&done_cnt...), no done_cnt[...] index);
                               the kFusedMulti tail only writes rec and returns.
  R3  MERGE_SKIP_ZERO_FACTOR   ov_saw_skinny_merge_row skips f == 0.f in BOTH Local == 1 AND
                               Local > 1 branches (prevents 0.f * NaN poisoning & saves DRAM).
  R4  SPLITS1_DIRECT_WHT128    splits == 1 reuses existing sk SMEM (0 extra SMEM, 0 score_
                               DRAM writes, 0 atomics) to run inverse H128 directly to output
                               (including n == 0 writing exact zeros without 0/0 NaN).
  R5  TWOSTAGE_FUSE_MERGE_CORE 2 <= splits <= 16 fused merge controlled by env
                               HERD_MUSA_QSA_FUSE_MERGE (default OFF, only "1" enables);
                               scan uses FuseMode==kFusedMulti (rec only, 0 atomics), then a
                               separate stream-ordered ov_saw_skinny_fuse_merge_window launch
                               merges; splits > 16 strictly falls back to 2-launch merge.
  R6  LEGACY_DONE_CNT_POOL     Legacy per-device (dev in 0..7) 4 KiB 64B-stride pool is KEPT
                               ONLY as a retained symbol: ov_musa_qsa_done_cnt stays
                               capture fail-closed (nullptr, never hipMalloc in capture) and
                               bounds-checked, but NO live path arrives on / indexes / resets
                               it; herd_musa_prewarm_qsa_done_cnt is a documented no-op.
  R7  NO_SCAN_ATOMIC_GUARDS    Scan+twostage merge: 0 atomicAdd/0 __musa_barrier_slc/0 volatile
                               cross-CTA reads (stream order publishes rec); FORBIDS
                               __threadfence() & spin-wait loops; merge skips f == 0.f.
  R8  GRAPH_REPLAY_IDEMPOTENT  Two-stage merge is stateless across MUSA Graph replays: no
                               arrival counter to reset, scan+merge recompute from rec.
  R9  SINGLE_AND_WINDOW_MERGE  Covers BOTH ov_saw_skinny_hot scan AND ov_saw_skinny_window_hot
                               scan; the single merge kernel ov_saw_skinny_fuse_merge_window
                               (grid (kv_heads, tokens)) merges both layouts.
  R10 ZERO_LMEM_AND_P1_UNROLL  0 B/thread LMEM: statement-level check forbids dynamic local
                               stack arrays (blocking same-line __shared__ bypass); if P1
                               qr->SMEM is used, acc[8][2] keeps #pragma unroll.
"""
from __future__ import annotations

import math
import pathlib
import random
import re
import sys
from dataclasses import dataclass
from typing import Callable

ROOT = pathlib.Path(__file__).resolve().parents[3]
ATTN_HIP = ROOT / "features/turboquant-kv/src/attention_overhaul.hip"

# Verbatim constants from features/turboquant-kv/src/attention_overhaul.hip
OV_SIGN1 = (0xE46A0359, 0x42F85949, 0xA4C63BBB, 0x49F250A9)
OV_SIGN2 = (0x16ACEE90, 0x3F628FDC, 0xB7A5357A, 0xBEA56562)
K_RECORD = 258
K_HEAD_DIM = 256
K_HEADS_PER_KV = 8
K_TILE = 32
K_UNIT = 0.08838834764831845  # 1 / sqrt(128)
K_FUSE_MAX_SPLITS = 16
K_DONE_BUF_BYTES = 4096
K_DONE_STRIDE_U32 = 16  # 64B cacheline per slot
K_MAX_DONE_SLOTS = K_DONE_BUF_BYTES // (K_DONE_STRIDE_U32 * 4)  # 64 slots
EMPTY_HDR_BYTES = K_HEADS_PER_KV * 2 * 4  # 64 B
FULL_REC_BYTES = K_HEADS_PER_KV * K_RECORD * 4  # 8256 B


# ============================================================================
# 1. Exact Mathematical Oracle (ov_signed, ov_wht128_wave, ov_visible, splits)
# ============================================================================

def ov_signed(x: float, signs: tuple[int, int, int, int], i: int) -> float:
    return -x if ((signs[i >> 5] >> (i & 31)) & 1) else x


def ov_visible(pos: int, delta: int, capacity: int) -> int:
    if pos >= capacity - delta:
        return capacity
    if pos <= -delta:
        return 0
    return pos + delta


def split_bounds(n: int, split: int, splits: int) -> tuple[int, int]:
    tiles = (n - 1) // K_TILE + 1 if n > 0 else 0
    first = (tiles * split) // splits
    last = (tiles * (split + 1)) // splits
    return first * K_TILE, min(n, last * K_TILE)


def ov_wht128_wave_sim(vec128: list[float]) -> list[float]:
    """Exact 32-lane x 4-val warp butterfly mirroring ov_wht128_wave in attention_overhaul.hip."""
    assert len(vec128) == 128
    # Lane l holds x[j] = vec128[j * 32 + l] for j in 0..3
    lanes = [[vec128[j * 32 + l] for j in range(4)] for l in range(32)]
    # 5 intra-warp butterfly stages (off = 1, 2, 4, 8, 16)
    for off in (1, 2, 4, 8, 16):
        nxt = [[0.0] * 4 for _ in range(32)]
        for l in range(32):
            p = l ^ off
            flip = bool(l & off)
            for j in range(4):
                a, b = lanes[l][j], lanes[p][j]
                nxt[l][j] = (b - a) if flip else (a + b)
        lanes = nxt
    # 2 cross-register stages (0<->1, 2<->3 then 0<->2, 1<->3)
    out = [0.0] * 128
    for l in range(32):
        x0, x1, x2, x3 = lanes[l]
        a0, a1 = x0 + x1, x0 - x1
        a2, a3 = x2 + x3, x2 - x3
        r = (a0 + a2, a1 + a3, a0 - a2, a1 - a3)
        for j in range(4):
            out[j * 32 + l] = r[j]
    return out


def wht128_naive(vec128: list[float]) -> list[float]:
    a = list(vec128)
    step = 1
    while step < 128:
        for i in range(0, 128, step * 2):
            for j in range(step):
                u, v = a[i + j], a[i + j + step]
                a[i + j], a[i + j + step] = u + v, u - v
        step <<= 1
    return a


def inverse_h128_256(acc256: list[float], total: float) -> list[float]:
    denom = (K_UNIT / total) if total > 0.0 else 0.0
    out = [0.0] * K_HEAD_DIM
    for grp in (0, 1):
        base = grp * 128
        signed = [ov_signed(acc256[base + i], OV_SIGN2, i) for i in range(128)]
        wht = ov_wht128_wave_sim(signed)
        for i in range(128):
            out[base + i] = ov_signed(wht[i] * denom, OV_SIGN1, i)
    return out


def verify_wht128_equivalence() -> None:
    rng = random.Random(20261210)
    v = [rng.uniform(-2.0, 2.0) for _ in range(128)]
    w_wave = ov_wht128_wave_sim(v)
    w_ref = wht128_naive(v)
    err = max(abs(a - b) for a, b in zip(w_wave, w_ref))
    assert err < 1e-11, f"ov_wht128_wave mismatch vs naive WHT128: max_err={err}"


# ============================================================================
# 2. Hardware-Faithful Concurrency, Memory-Guard & Poisoned-Scratch Simulator
# ============================================================================

class BoundsViolationError(RuntimeError):
    pass


class PoisonReadError(RuntimeError):
    pass


class GuardedArray:
    """Strict bounds-checked flat device buffer with NaN/Inf poison and R/W byte accounting."""

    def __init__(self, size: int, fill: float = float("nan"), elem_bytes: int = 4) -> None:
        self.size = size
        self.elem_bytes = elem_bytes
        self.data = [fill] * size
        self.written = [False] * size
        self.bytes_written = 0
        self.bytes_read = 0
        self.poison_reads = 0

    def poison(self, rng: random.Random) -> None:
        # Alternate quiet NaN and huge +/-1e20 to catch both 0*NaN=NaN and unskipped garbage.
        for i in range(self.size):
            self.data[i] = float("nan") if (i & 1) == 0 else (1e20 if (i & 2) else -1e20)
            self.written[i] = False

    def write(self, idx: int, val: float) -> None:
        if idx < 0 or idx >= self.size:
            raise BoundsViolationError(f"GuardedArray OOB write idx={idx} size={self.size}")
        self.data[idx] = val
        self.written[idx] = True
        self.bytes_written += self.elem_bytes

    def read(self, idx: int) -> float:
        if idx < 0 or idx >= self.size:
            raise BoundsViolationError(f"GuardedArray OOB read idx={idx} size={self.size}")
        self.bytes_read += self.elem_bytes
        val = self.data[idx]
        if not self.written[idx]:
            self.poison_reads += 1
        return val


class DoneCounterBank:
    """Legacy per-device 4 KiB 64B-aligned d_done_cnt pool (retained symbol only).

    The two-stage path never arrives on it, so a clean replay must execute ZERO
    atomics and leave every bank either unallocated or all-zero. The methods stay
    so injected legacy faults (CE1/CE2) have something concrete to break.
    """

    def __init__(self, num_devices: int = 8) -> None:
        self.banks: dict[int, list[int] | None] = {d: None for d in range(num_devices)}
        self.atomics = 0

    def get(self, dev: int, capturing: bool) -> list[int] | None:
        assert 0 <= dev < len(self.banks)
        buf = self.banks[dev]
        if buf is None:
            if capturing:
                return None  # Fail-closed: NEVER hipMalloc during stream capture
            buf = [0] * (K_MAX_DONE_SLOTS * K_DONE_STRIDE_U32)
            self.banks[dev] = buf
        return buf

    def atomic_add(self, buf: list[int], idx: int, inc: int = 1) -> int:
        if idx < 0 or idx >= len(buf):
            raise BoundsViolationError(f"d_done_cnt OOB atomic idx={idx} len={len(buf)}")
        old = buf[idx]
        buf[idx] = old + inc
        self.atomics += 1
        return old


@dataclass(frozen=True)
class SimFaults:
    """Injected adversarial DevOps bug flags (all False = clean two-stage spec)."""
    empty_return_before_header: bool = False  # CE1: empty split skips its 64B header -> merge reads poison
    legacy_arrival_without_reset: bool = False  # CE2: legacy last-arriver reintroduced, no self-reset
    missing_zero_factor_skip: bool = False    # CE3: reads NaN-poisoned empty split acc
    window_row_collision: bool = False        # CE4: merge writes every token to row t=0
    counter_at_score_tail: bool = False       # CE5: OOB write past score_stride
    fuse_over_cap16: bool = False             # CE6: illegally fuses splits > 16


def gen_synthetic_qkv(
    rng: random.Random, tokens: int, kv_heads: int, n_max: int
) -> tuple[list[list[float]], list[list[list[float]]], list[list[list[float]]]]:
    """Generate rotated-domain Q[tok*heads][256], K[key][kh][256], V[key][kh][256]."""
    heads = kv_heads * K_HEADS_PER_KV
    q = [[rng.uniform(-0.4, 0.4) for _ in range(K_HEAD_DIM)] for _ in range(tokens * heads)]
    k = [[[rng.uniform(-0.4, 0.4) for _ in range(K_HEAD_DIM)] for _ in range(kv_heads)] for _ in range(n_max)]
    v = [[[rng.uniform(-0.8, 0.8) for _ in range(K_HEAD_DIM)] for _ in range(kv_heads)] for _ in range(n_max)]
    return q, k, v


def scan_split_local(
    q_tok_kh: list[list[float]],
    k_rows: list[list[list[float]]],
    v_rows: list[list[list[float]]],
    kh: int,
    begin: int,
    end: int,
    scale: float,
) -> tuple[list[float], list[float], list[list[float]]]:
    """Compute exact per-split online softmax (top[8], sum[8], acc[8][256]) over [begin, end)."""
    tops = [-math.inf] * K_HEADS_PER_KV
    sums = [0.0] * K_HEADS_PER_KV
    accs = [[0.0] * K_HEAD_DIM for _ in range(K_HEADS_PER_KV)]
    if begin >= end:
        return tops, sums, accs
    for p in range(begin, end):
        kp = k_rows[p][kh]
        vp = v_rows[p][kh]
        for hh in range(K_HEADS_PER_KV):
            qh = q_tok_kh[hh]
            dot = sum(a * b for a, b in zip(qh, kp)) * scale
            peak = max(tops[hh], dot)
            factor = 1.0 if peak == -math.inf else math.exp(tops[hh] - peak)
            w = 0.0 if peak == -math.inf else math.exp(dot - peak)
            sums[hh] = sums[hh] * factor + w
            tops[hh] = peak
            acc_h = accs[hh]
            for d in range(K_HEAD_DIM):
                acc_h[d] = acc_h[d] * factor + w * vp[d]
    return tops, sums, accs


def reference_two_launch(
    q: list[list[float]],
    k: list[list[list[float]]],
    v: list[list[list[float]]],
    tokens: int,
    kv_heads: int,
    pos: int,
    room: int,
    whole: bool,
    splits: int,
    scale: float,
) -> list[list[float]]:
    """Exact 2-launch reference (scan all splits -> merge -> inverse H128)."""
    heads = kv_heads * K_HEADS_PER_KV
    out = [[0.0] * K_HEAD_DIM for _ in range(tokens * heads)]
    for t in range(tokens):
        delta = tokens if whole else (t + 1)
        n = ov_visible(pos, delta, room)
        for kh in range(kv_heads):
            q_kh = [q[t * heads + kh * 8 + hh] for hh in range(8)]
            split_res = [scan_split_local(q_kh, k, v, kh, *split_bounds(n, s, splits), scale)
                         for s in range(splits)]
            for hh in range(8):
                m = max(sr[0][hh] for sr in split_res)
                total = 0.0
                acc = [0.0] * K_HEAD_DIM
                for sr in split_res:
                    r0, r1, r_acc = sr[0][hh], sr[1][hh], sr[2][hh]
                    if r1 <= 0.0 or m == -math.inf:
                        continue
                    f = math.exp(r0 - m)
                    total += f * r1
                    for d in range(K_HEAD_DIM):
                        acc[d] += f * r_acc[d]
                out[t * heads + kh * 8 + hh] = inverse_h128_256(acc, total)
    return out


def build_arrival_order(
    tokens: int, kv_heads: int, splits: int, n_per_tok: list[int], order: str
) -> list[tuple[int, int, int]]:
    ctas = [(t, kh, s) for t in range(tokens) for kh in range(kv_heads) for s in range(splits)]
    if order == "forward":
        return ctas
    if order == "reverse":
        return list(reversed(ctas))
    if order == "interleaved":
        return sorted(ctas, key=lambda x: (x[2], x[1], x[0]))
    if order == "empty_last":
        # Force all non-empty splits first, and guarantee an empty split arrives dead last!
        def is_empty(c: tuple[int, int, int]) -> int:
            b, e = split_bounds(n_per_tok[c[0]], c[2], splits)
            return 1 if b >= e else 0
        return sorted(ctas, key=lambda c: (is_empty(c), c[0], c[1], c[2]))
    if order == "empty_first":
        def is_nonempty(c: tuple[int, int, int]) -> int:
            b, e = split_bounds(n_per_tok[c[0]], c[2], splits)
            return 0 if b >= e else 1
        return sorted(ctas, key=lambda c: (is_nonempty(c), c[0], c[1], c[2]))
    if order.startswith("random_"):
        rng = random.Random(int(order.split("_")[1]))
        rng.shuffle(ctas)
        return ctas
    raise ValueError(f"Unknown arrival order: {order}")


@dataclass(frozen=True)
class ReplayMetrics:
    mode: str  # "splits1_direct" | "fused_twostage" | "two_launch"
    launches: int
    max_abs_err: float
    done_cnt_all_zero: bool
    empty_splits_seen: int
    empty_write_bytes_per_split: float
    score_bytes_written: int
    atomics_executed: int
    poison_reads: int


def run_wave_l4d_sim(
    tokens: int,
    kv_heads: int,
    room: int,
    pos: int,
    whole: bool,
    splits: int,
    arrival_order: str,
    env_fuse: bool,
    capture_unalloc: bool,
    replays: int,
    dev: int = 0,
    score_stride_override: int | None = None,
    faults: SimFaults = SimFaults(),
) -> ReplayMetrics:
    """Run 1..replays consecutive Graph replays under poisoned scratch & strict memory bounds."""
    heads = kv_heads * K_HEADS_PER_KV
    rec_stride = splits * K_RECORD
    score_stride = score_stride_override if score_stride_override is not None else tokens * rec_stride
    # Total score floats matches qwen4.cpp allocation: heads * score_stride
    score_floats = heads * score_stride
    score = GuardedArray(score_floats, fill=float("nan"), elem_bytes=4)
    bank = DoneCounterBank(num_devices=8)
    scale = 1.0 / math.sqrt(K_HEAD_DIM)
    rng = random.Random(1337 + tokens * 97 + splits * 31 + pos)

    last_mode = ""
    last_launches = 0
    worst_err = 0.0
    total_empty_splits = 0
    total_empty_write_bytes = 0
    total_score_writes = 0
    total_atomics = 0
    total_poison_reads = 0

    for rep in range(replays):
        # Re-poison score_ and output before EVERY replay to expose missed writes/resets.
        score.poison(rng)
        score.bytes_written = 0
        score.bytes_read = 0
        score.poison_reads = 0
        bank.atomics = 0
        out = [[-9999.0] * K_HEAD_DIM for _ in range(tokens * heads)]

        n_per_tok = [ov_visible(pos, tokens if whole else (t + 1), room) for t in range(tokens)]
        n_max = max(n_per_tok) if n_per_tok else 0
        q, k, v = gen_synthetic_qkv(rng, tokens, kv_heads, n_max)
        ref = reference_two_launch(q, k, v, tokens, kv_heads, pos, room, whole, splits, scale)

        # Decide dispatch mode exactly per the two-stage spec (+ injected fault overrides).
        # capture_unalloc no longer gates the fuse (the legacy pool is never consulted on
        # this path); it is kept in the signature to prove capture cannot change the mode.
        done_buf: list[int] | None = None
        legacy_merged = False  # CE2 only: legacy arrival must hit exactly `splits` once
        cap_limit = 999999 if faults.fuse_over_cap16 else K_FUSE_MAX_SPLITS
        if env_fuse and splits == 1:
            mode = "splits1_direct"
            launches = 1
        elif env_fuse and 2 <= splits <= cap_limit:
            mode = "fused_twostage"
            launches = 2  # scan (kFusedMulti, rec only) + separate fuse_merge_window
        else:
            mode = "two_launch"
            launches = 2

        last_mode, last_launches = mode, launches
        ctas = build_arrival_order(tokens, kv_heads, splits, n_per_tok, arrival_order)

        for t, kh, s in ctas:
            n = n_per_tok[t]
            begin, end = split_bounds(n, s, splits)
            is_empty = begin >= end
            q_kh = [q[t * heads + kh * 8 + hh] for hh in range(8)]

            # Case A: splits == 1 direct WHT128 reusing sk SMEM (0 score_ writes, 0 atomics)
            if mode == "splits1_direct":
                if is_empty:
                    total_empty_splits += 1
                    for hh in range(8):
                        out[t * heads + kh * 8 + hh] = [0.0] * K_HEAD_DIM
                    continue
                tops, sums, accs = scan_split_local(q_kh, k, v, kh, begin, end, scale)
                # Faithfully model 128T float2->sk SMEM repack->(group,lane,j*32+lane) WHT128
                for hh in range(8):
                    sk_smem = [0.0] * K_HEAD_DIM
                    for tid in range(128):
                        sk_smem[2 * tid] = accs[hh][2 * tid]
                        sk_smem[2 * tid + 1] = accs[hh][2 * tid + 1]
                    out[t * heads + kh * 8 + hh] = inverse_h128_256(sk_smem, sums[hh])
                continue

            # Write split record into score_ (base offset mirrors ov_saw_skinny_window_hot)
            r_tok_off = t * heads * rec_stride
            def rec_idx(hh: int, split_i: int) -> int:
                return r_tok_off + (kh * 8 + hh) * rec_stride + split_i * K_RECORD

            if is_empty:
                total_empty_splits += 1
                if faults.empty_return_before_header and mode == "fused_twostage":
                    continue  # CE1: returns before the 64B header -> merge reads poison!
                w_before = score.bytes_written
                for hh in range(8):
                    base = rec_idx(hh, s)
                    score.write(base + 0, -math.inf)
                    score.write(base + 1, 0.0)
                total_empty_write_bytes += score.bytes_written - w_before
            else:
                tops, sums, accs = scan_split_local(q_kh, k, v, kh, begin, end, scale)
                for hh in range(8):
                    base = rec_idx(hh, s)
                    score.write(base + 0, tops[hh])
                    score.write(base + 1, sums[hh])
                    for d in range(K_HEAD_DIM):
                        score.write(base + 2 + d, accs[hh][d])

            # Case B (two-stage): the kFusedMulti scan only writes rec above and returns;
            # a separate stream-ordered merge launch combines the splits (no arrival).
            if mode == "fused_twostage" and faults.counter_at_score_tail:
                # CE5: legacy counter rehoused at the tail of score_ -> GuardedArray catches OOB!
                slot = t * kv_heads + kh
                tail_idx = tokens * heads * rec_stride + slot * K_DONE_STRIDE_U32
                score.write(tail_idx, 1.0)
            if mode == "fused_twostage" and faults.legacy_arrival_without_reset:
                # CE2: legacy in-scan arrival reintroduced WITHOUT self-reset -> replay #2 breaks.
                if done_buf is None:
                    done_buf = bank.get(dev, capturing=False)
                assert done_buf is not None
                slot = t * kv_heads + kh
                prev = bank.atomic_add(done_buf, slot * K_DONE_STRIDE_U32, 1)
                if prev == splits - 1 and done_buf[slot * K_DONE_STRIDE_U32] == splits:
                    # Exactly-once arrival fired the (legacy) merge; counter stays dirty.
                    legacy_merged = True

        # Case B2: separate two-stage merge kernel (ov_saw_skinny_fuse_merge_window).
        # Runs AFTER every scan CTA has written rec (stream order publishes it).
        if mode == "fused_twostage" and not (
            faults.legacy_arrival_without_reset and not legacy_merged
        ):
            for t in range(tokens):
                t_out = 0 if faults.window_row_collision else t
                r_tok_off = t * heads * rec_stride
                for kh in range(kv_heads):
                    for hh in range(8):
                        head = kh * 8 + hh
                        base_head = r_tok_off + head * rec_stride
                        m = -math.inf
                        for sp in range(splits):
                            r1 = score.read(base_head + sp * K_RECORD + 1)
                            if r1 > 0.0:
                                m = max(m, score.read(base_head + sp * K_RECORD + 0))
                        total = 0.0
                        acc = [0.0] * K_HEAD_DIM
                        for sp in range(splits):
                            b = base_head + sp * K_RECORD
                            r0 = score.read(b + 0)
                            r1 = score.read(b + 1)
                            f = math.exp(r0 - m) if (r1 > 0.0 and m > -math.inf) else 0.0
                            total += f * r1
                            if f == 0.0 and not faults.missing_zero_factor_skip:
                                continue
                            for d in range(K_HEAD_DIM):
                                acc[d] += f * score.read(b + 2 + d)
                        out[t_out * heads + head] = inverse_h128_256(acc, total)

        # Case C: 2-launch merge kernel (ov_saw_skinny_merge_row, both Local==1 and Local>1)
        if mode == "two_launch":
            for t in range(tokens):
                r_tok_off = t * heads * rec_stride
                for head in range(heads):
                    base_head = r_tok_off + head * rec_stride
                    m = -math.inf
                    for sp in range(splits):
                        m = max(m, score.read(base_head + sp * K_RECORD + 0))
                    factors = [0.0] * splits
                    total = 0.0
                    for sp in range(splits):
                        b = base_head + sp * K_RECORD
                        r0 = score.read(b + 0)
                        r1 = score.read(b + 1)
                        f = math.exp(r0 - m) if (r1 > 0.0 and m > -math.inf) else 0.0
                        factors[sp] = f
                        total += f * r1
                    acc = [0.0] * K_HEAD_DIM
                    # Models both Local == 1 (splits < 8) and Local > 1 (splits >= 8) paths
                    for sp in range(splits):
                        f = factors[sp]
                        if f == 0.0 and not faults.missing_zero_factor_skip:
                            continue
                        b = base_head + sp * K_RECORD + 2
                        for d in range(K_HEAD_DIM):
                            acc[d] += f * score.read(b + d)
                    out[t * heads + head] = inverse_h128_256(acc, total)

        # Validate numerical equivalence for this replay
        for row_o, row_r in zip(out, ref):
            for vo, vr in zip(row_o, row_r):
                if math.isnan(vo) or math.isinf(vo):
                    worst_err = float("inf")
                else:
                    worst_err = max(worst_err, abs(vo - vr))

        total_score_writes += score.bytes_written
        total_atomics += bank.atomics
        total_poison_reads += score.poison_reads

    done_all_zero = all(
        (buf is None or all(v == 0 for v in buf)) for buf in bank.banks.values()
    )
    avg_empty_w = (total_empty_write_bytes / total_empty_splits) if total_empty_splits else 0.0
    return ReplayMetrics(
        mode=last_mode,
        launches=last_launches,
        max_abs_err=worst_err,
        done_cnt_all_zero=done_all_zero,
        empty_splits_seen=total_empty_splits,
        empty_write_bytes_per_split=avg_empty_w,
        score_bytes_written=total_score_writes,
        atomics_executed=total_atomics,
        poison_reads=total_poison_reads,
    )


# Compact table-driven CCT matrix covering prioritized subsets of 2^10 (error-prone first!)
# Columns: (name, reqs, tokens, kv_heads, room, pos, whole, splits, order, env_fuse, cap_unalloc, replays, exp_mode)
CCT_CASES: tuple[tuple, ...] = (
    # --- High-risk empty-split + Last-Arriver + Graph replay combos ---
    ("graph_on_15_of_16_empty_arriver_last", "R2,R5,R7,R8", 1, 2, 1024, 16, False, 16, "empty_last",    True,  False, 3, "fused_twostage"),
    ("graph_on_15_of_16_empty_reverse",      "R2,R5,R7,R8", 1, 2, 1024, 16, False, 16, "reverse",       True,  False, 3, "fused_twostage"),
    ("all_empty_n0_splits16_fused",          "R2,R5,R7,R8", 1, 2, 1024, -1, False, 16, "random_11",     True,  False, 3, "fused_twostage"),
    ("window4_empty_last_interleaved",       "R2,R5,R8,R9", 4, 2, 1024, 16, False, 16, "empty_last",    True,  False, 3, "fused_twostage"),
    ("window2_whole_true_mixed_empty",       "R2,R5,R8,R9", 2, 2, 512,  32, True,  8,  "interleaved",   True,  False, 3, "fused_twostage"),
    ("window8_max_tokens_64_slots",          "R5,R6,R8,R9", 8, 2, 256,  64, False, 4,  "random_42",     True,  False, 3, "fused_twostage"),
    # --- splits == 1 direct WHT128 (0 score_ write, 0 atomics) ---
    ("splits1_single_tok_n1",                "R4,R9",       1, 2, 64,   0,  False, 1,  "forward",       True,  False, 3, "splits1_direct"),
    ("splits1_single_tok_n0_all_empty",      "R2,R4",       1, 2, 64,   -1, False, 1,  "forward",       True,  False, 3, "splits1_direct"),
    ("splits1_single_tok_n65_hot_and_cold",  "R4,R9",       1, 2, 128,  64, False, 1,  "forward",       True,  False, 3, "splits1_direct"),
    ("splits1_window4_direct_zero_score",    "R4,R9",       4, 2, 128,  15, False, 1,  "reverse",       True,  False, 3, "splits1_direct"),
    ("splits1_capture_unalloc_still_direct", "R4,R6",       2, 2, 64,   31, True,  1,  "forward",       True,  True,  2, "splits1_direct"),
    # --- Boundary splits: 2 (min fused), 4, 8, 16 (max fused), 32 (>16 fallback) ---
    ("splits2_min_fused_n15",                "R2,R5,R8",    1, 2, 128,  14, False, 2,  "empty_last",    True,  False, 3, "fused_twostage"),
    ("splits2_min_fused_n64_full",           "R5,R7,R8",    1, 2, 128,  63, False, 2,  "reverse",       True,  False, 3, "fused_twostage"),
    ("splits4_n65_cold_hot_boundary",        "R5,R7,R8",    1, 2, 256,  64, False, 4,  "empty_first",   True,  False, 3, "fused_twostage"),
    ("splits8_n128_window2_causal",          "R5,R8,R9",    2, 2, 512,  127,False, 8,  "random_7",      True,  False, 3, "fused_twostage"),
    ("splits16_exact_cap_n512_full",         "R5,R7,R8",    1, 2, 1024, 511,False, 16, "random_99",     True,  False, 3, "fused_twostage"),
    ("splits16_exact_cap_n1024_full",        "R5,R7,R8",    1, 1, 1024,1023,False, 16, "reverse",       True,  False, 2, "fused_twostage"),
    # --- Guardrails & Fallbacks (R3, R5, R6): splits > 16, env=0, capture unalloc ---
    ("splits32_exceeds_16_fallback_2launch", "R2,R3,R5",    1, 2, 2048, 32, False, 32, "empty_last",    True,  False, 2, "two_launch"),
    ("splits32_window2_fallback_local_gt1",  "R2,R3,R5,R9", 2, 2, 2048, 65, False, 32, "interleaved",   True,  False, 2, "two_launch"),
    ("env_fuse_off_splits16_2launch_local2", "R2,R3,R5",    1, 2, 1024, 16, False, 16, "reverse",       False, False, 2, "two_launch"),
    ("env_fuse_off_splits4_2launch_local1",  "R2,R3,R5",    2, 2, 256,  15, False, 4,  "forward",       False, False, 2, "two_launch"),
    ("env_fuse_off_splits1_2launch",         "R3,R5",       1, 2, 64,   15, False, 1,  "forward",       False, False, 2, "two_launch"),
    ("capture_unalloc_still_twostage",       "R2,R3,R6",    2, 2, 1024, 16, False, 16, "empty_last",    True,  True,  2, "fused_twostage"),
    ("single_kv_head_n256_splits8",          "R5,R8,R9",    3, 1, 512,  255,False, 8,  "random_5",      True,  False, 3, "fused_twostage"),
)


def run_cct_simulation_suite() -> None:
    verify_wht128_equivalence()
    for (
        name, _reqs, tokens, kv_heads, room, pos, whole, splits,
        order, env_fuse, cap_unalloc, replays, exp_mode,
    ) in CCT_CASES:
        m = run_wave_l4d_sim(
            tokens, kv_heads, room, pos, whole, splits, order, env_fuse, cap_unalloc, replays,
        )
        exp_launches = 1 if exp_mode == "splits1_direct" else 2
        assert m.mode == exp_mode, f"[CCT {name}] mode={m.mode} != expected {exp_mode}"
        assert m.launches == exp_launches, f"[CCT {name}] launches={m.launches} != {exp_launches}"
        assert m.max_abs_err < 1e-11, f"[CCT {name}] numerical drift max_abs_err={m.max_abs_err}"
        assert m.done_cnt_all_zero, f"[CCT {name}] legacy d_done_cnt non-zero after {replays} replays!"
        assert m.atomics_executed == 0, f"[CCT {name}] two-stage path executed {m.atomics_executed} atomics!"
        assert m.poison_reads == 0, f"[CCT {name}] read poisoned uninitialized score_ ({m.poison_reads}x)!"
        if exp_mode == "splits1_direct":
            assert m.score_bytes_written == 0, f"[CCT {name}] splits==1 wrote {m.score_bytes_written}B to score_!"
            assert m.atomics_executed == 0, f"[CCT {name}] splits==1 executed {m.atomics_executed} atomics!"
        elif m.empty_splits_seen > 0:
            ratio = FULL_REC_BYTES / m.empty_write_bytes_per_split
            assert m.empty_write_bytes_per_split == EMPTY_HDR_BYTES, (
                f"[CCT {name}] empty split wrote {m.empty_write_bytes_per_split}B != {EMPTY_HDR_BYTES}B"
            )
            assert ratio > 100.0, f"[CCT {name}] empty write reduction {ratio:.1f}x <= 100x"


def run_adversarial_counterexamples() -> None:
    """Six explicit counterexamples proving lazy shortcuts fail loudly (0 false negatives)."""
    # CE1: Empty split returns before its 64B header -> two-stage merge reads poison (no arrival to hide it)
    m1 = run_wave_l4d_sim(
        1, 2, 1024, 16, False, 16, "empty_last", True, False, 1,
        faults=SimFaults(empty_return_before_header=True),
    )
    assert m1.max_abs_err > 100.0 and m1.poison_reads > 0, (
        f"CE1 failed to trigger poison/corruption: {m1}"
    )

    # CE2: Legacy in-scan arrival reintroduced WITHOUT self-reset -> Replay #1 passes, Replay #2 breaks!
    m2_r1 = run_wave_l4d_sim(
        1, 2, 1024, 16, False, 16, "reverse", True, False, 1,
        faults=SimFaults(legacy_arrival_without_reset=True),
    )
    m2_r2 = run_wave_l4d_sim(
        1, 2, 1024, 16, False, 16, "reverse", True, False, 2,
        faults=SimFaults(legacy_arrival_without_reset=True),
    )
    assert m2_r1.max_abs_err < 1e-11 and not m2_r1.done_cnt_all_zero, "CE2 replay #1 must look clean except dirty counter"
    assert m2_r2.max_abs_err > 100.0, f"CE2 replay #2 must fail when the legacy arrival keeps no reset: {m2_r2}"

    # CE3: Missing zero-factor skip in BOTH two-stage merge AND 2-launch merge_row (splits=32, Local>1)
    for splits_ce3, env_ce3 in ((16, True), (32, True), (8, False)):
        m3 = run_wave_l4d_sim(
            1, 2, 1024, 16, False, splits_ce3, "forward", env_ce3, False, 1,
            faults=SimFaults(missing_zero_factor_skip=True),
        )
        assert math.isinf(m3.max_abs_err) and m3.poison_reads > 0, (
            f"CE3 (splits={splits_ce3}, fuse={env_ce3}) failed to poison output with NaN: {m3}"
        )

    # CE4: Two-stage merge writes every token to row t=0 -> cross-token output collision
    m4 = run_wave_l4d_sim(
        2, 2, 256, 64, False, 4, "interleaved", True, False, 1,
        faults=SimFaults(window_row_collision=True),
    )
    assert m4.max_abs_err > 1e-3, (
        f"CE4 window row collision failed to break output: {m4}"
    )

    # CE5: Placing d_done_cnt at score_ tail with qwen4.cpp max_context=4096, chunk=1 (score_stride=4096)
    oob_caught = False
    try:
        run_wave_l4d_sim(
            1, 2, 4096, 16, False, 16, "forward", True, False, 1,
            score_stride_override=4096,
            faults=SimFaults(counter_at_score_tail=True),
        )
    except BoundsViolationError:
        oob_caught = True
    assert oob_caught, "CE5 score_ tail counter MUST trigger GuardedArray BoundsViolationError!"

    # CE6: Illegally fusing splits=32 (> 16 guardrail)
    m6 = run_wave_l4d_sim(
        1, 2, 2048, 32, False, 32, "forward", True, False, 1,
        faults=SimFaults(fuse_over_cap16=True),
    )
    assert m6.mode != "two_launch", "CE6 must visibly diverge from required 2-launch fallback!"


# ============================================================================
# 3. Source Contract & Preprocessor-Stack Static Auditor (0 FP / 0 FN)
# ============================================================================

def strip_comments_keep_lines(src: str) -> str:
    """Strip C/C++ // and /* */ comments and string literals while keeping 1:1 line numbers."""
    out: list[str] = []
    i, n = 0, len(src)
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
            i = min(n, i + 2)
        elif c == '"' or c == "'":
            quote = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                if ch == "\\" and i + 1 < n:
                    out.append(" ")
                    if src[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                    continue
                if ch == quote:
                    out.append(ch)
                    i += 1
                    break
                out.append("\n" if ch == "\n" else ch)
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def compute_musa_guard_lines(clean_src: str) -> list[bool]:
    """Track #if/#ifdef/#ifndef/#elif/#else/#endif stack; return 1-based list of in___MUSA_BUILD__."""
    lines = clean_src.splitlines()
    # Stack entries: [state_of_branch: "musa_pos" | "musa_neg" | "other"]
    stack: list[str] = []
    in_musa: list[bool] = [False] * (len(lines) + 1)

    def classify_cond(expr: str, directive: str) -> str:
        if directive == "ifdef":
            return "musa_pos" if re.search(r"\b__MUSA_BUILD__\b", expr) else "other"
        if directive == "ifndef":
            return "musa_neg" if re.search(r"\b__MUSA_BUILD__\b", expr) else "other"
        if not re.search(r"\b__MUSA_BUILD__\b", expr):
            return "other"
        # Detect negated forms like !defined(__MUSA_BUILD__)
        if re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)|!\s*defined\s+__MUSA_BUILD__", expr):
            return "musa_neg"
        # Reject OR with non-MUSA condition (e.g., defined(__MUSA_BUILD__) || defined(__HIP__))
        if "||" in expr:
            return "other"
        return "musa_pos"

    i = 0
    while i < len(lines):
        raw = lines[i]
        line_no = i + 1
        # Handle line continuations for preprocessor directives
        stripped = raw.lstrip()
        if stripped.startswith("#"):
            joined = stripped
            end_i = i
            while joined.endswith("\\") and end_i + 1 < len(lines):
                joined = joined[:-1] + " " + lines[end_i + 1].strip()
                end_i += 1
            m = re.match(r"#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", joined)
            if m:
                d, expr = m.group(1), m.group(2)
                if d in ("if", "ifdef", "ifndef"):
                    stack.append(classify_cond(expr, d))
                elif d == "elif":
                    if stack:
                        stack[-1] = classify_cond(expr, "if")
                elif d == "else":
                    if stack:
                        prev = stack[-1]
                        stack[-1] = "musa_pos" if prev == "musa_neg" else ("musa_neg" if prev == "musa_pos" else "other")
                elif d == "endif":
                    if stack:
                        stack.pop()
            active = ("musa_pos" in stack) and ("musa_neg" not in stack)
            for ln in range(line_no, end_i + 2):
                if ln < len(in_musa):
                    in_musa[ln] = active
            i = end_i + 1
            continue
        in_musa[line_no] = ("musa_pos" in stack) and ("musa_neg" not in stack)
        i += 1
    return in_musa


@dataclass(frozen=True)
class FuncSpan:
    name: str
    header: str
    body: str
    start_line: int
    end_line: int


CPP_NON_FUNC_NAMES: frozenset[str] = frozenset({
    "if", "else", "for", "while", "do", "switch", "case", "return", "sizeof", "alignas",
    "constexpr", "const", "volatile", "static", "inline", "template", "typename",
    "static_cast", "reinterpret_cast", "const_cast", "dynamic_cast",
    "void", "bool", "char", "short", "int", "long", "unsigned", "signed", "float", "double",
    "int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t", "uint64_t",
    "size_t", "ptrdiff_t", "uintptr_t", "intptr_t", "half", "__half", "float2", "float4", "uint4",
})


def extract_function(clean_src: str, name: str) -> FuncSpan | None:
    """Extract definition (not forward decl) of function/template `name` with balanced braces."""
    if name in CPP_NON_FUNC_NAMES:
        return None
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean_src):
        # Exclude calls / casts inside expressions (preceded by '.', '->', '=', ',', '(', 'return', etc.)
        line_start = clean_src.rfind("\n", 0, m.start()) + 1
        prefix = clean_src[line_start:m.start()].strip()
        if re.search(r"(?:\.|->|=|,|\(|\[|!|&&|\|\||\+|-|/|%|\?|:|\breturn|\belse|\bif|\bwhile|\bfor|\bcase)\s*$", prefix):
            continue
        # Require non-empty return-type/qualifier context on current or immediately preceding line
        prev_nl = clean_src.rfind("\n", 0, max(0, line_start - 1))
        prev_line = clean_src[prev_nl + 1:max(0, line_start - 1)].strip()
        if not prefix and not prev_line:
            continue
        # Skip template invocation like `name<...>(...)`? `pat` checks `name(` directly.
        # Walk balanced parens for parameter list
        p = m.end() - 1
        depth = 0
        n = len(clean_src)
        while p < n:
            if clean_src[p] == "(":
                depth += 1
            elif clean_src[p] == ")":
                depth -= 1
                if depth == 0:
                    p += 1
                    break
            p += 1
        if depth != 0:
            continue
        # Skip optional qualifiers (const, noexcept, __launch_bounds__, etc.) to '{' or ';'
        q = p
        while q < n and clean_src[q] not in "{;":
            q += 1
        if q >= n or clean_src[q] != "{":
            continue
        # Match balanced braces
        b_depth = 0
        end = q
        while end < n:
            if clean_src[end] == "{":
                b_depth += 1
            elif clean_src[end] == "}":
                b_depth -= 1
                if b_depth == 0:
                    end += 1
                    break
            end += 1
        if b_depth != 0:
            continue
        start_line = clean_src.count("\n", 0, m.start()) + 1
        end_line = clean_src.count("\n", 0, end) + 1
        return FuncSpan(
            name=name,
            header=clean_src[m.start():q],
            body=clean_src[q:end],
            start_line=start_line,
            end_line=end_line,
        )
    return None


def find_matching_brace(text: str, open_pos: int) -> int:
    depth = 0
    for i in range(open_pos, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def check_slc_barriers_inside_tid0(code: str) -> tuple[int, bool]:
    """Return (barrier_count, all_inside_tid0) via lexical block-stack tracking."""
    tokens = list(re.finditer(
        r"\b__musa_barrier_slc\s*\(|\bif\s*\(|\belse\b|[{}();]",
        code,
    ))
    # Stack of (block_is_tid0, tid0_early_return_guard_active)
    brace_stack: list[list[bool]] = [[False, False]]
    pending_if_tid0: bool | None = None
    pending_single_tid0 = False
    count = 0
    all_ok = True

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        s = tok.group(0)
        if s.startswith("if"):
            # Extract balanced condition text after `if (`
            p = tok.end() - 1
            depth = 0
            end_p = p
            while end_p < len(code):
                if code[end_p] == "(":
                    depth += 1
                elif code[end_p] == ")":
                    depth -= 1
                    if depth == 0:
                        break
                end_p += 1
            cond = code[p + 1:end_p]
            # Strictly require tid==0 or threadIdx.x==0 or !tid without top-level ||
            has_or = "||" in cond
            is_tid0 = (not has_or) and bool(re.search(
                r"\b(?:tid|threadIdx\.x)\s*==\s*0\b|\b0\s*==\s*(?:tid|threadIdx\.x)\b|!\s*(?:tid|threadIdx\.x)\b",
                cond,
            ))
            # Also detect early-exit guard `if (tid != 0) return;`
            is_not_tid0 = (not has_or) and bool(re.search(
                r"\b(?:tid|threadIdx\.x)\s*!=\s*0\b|\b0\s*!=\s*(?:tid|threadIdx\.x)\b",
                cond,
            ))
            after = code[end_p + 1:].lstrip()
            if is_not_tid0 and re.match(r"return\s*;", after):
                brace_stack[-1][1] = True
            pending_if_tid0 = is_tid0
            pending_single_tid0 = is_tid0 and not after.startswith("{")
            # Advance idx past tokens inside condition parens
            while idx + 1 < len(tokens) and tokens[idx + 1].start() <= end_p:
                idx += 1
        elif s == "else":
            pending_if_tid0 = False
            pending_single_tid0 = False
        elif s == "{":
            frame_tid0 = bool(pending_if_tid0)
            brace_stack.append([frame_tid0, False])
            pending_if_tid0 = None
            pending_single_tid0 = False
        elif s == "}":
            if len(brace_stack) > 1:
                brace_stack.pop()
            pending_if_tid0 = None
            pending_single_tid0 = False
        elif s == ";":
            pending_single_tid0 = False
            pending_if_tid0 = None
        elif s.startswith("__musa_barrier_slc"):
            count += 1
            in_tid0 = pending_single_tid0 or any(f[0] or f[1] for f in brace_stack)
            if not in_tid0:
                all_ok = False
        idx += 1
    return count, all_ok


# Allowed register-unrolled small arrays already present in ov_saw_regq_hottail_scan / WHT128
ALLOWED_REG_ARRAYS: set[tuple[str, str]] = {
    ("qr", "[4]"),
    ("acc", "[8][2]"),
    ("top", "[2]"),
    ("sum", "[2]"),
    ("x", "[4]"),
    ("v", "[4]"),
    ("val", "[4]"),
    ("out_v", "[4]"),
    ("w", "[4]"),
    ("m_val", "[2]"),
    ("s_val", "[2]"),
}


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


def find_forbidden_local_arrays(body: str) -> list[str]:
    """Statement-by-statement check (split by ';') blocking same-line `__shared__ a[8]; float b[16];`."""
    # Replace braces with ';' so block boundaries isolate statements cleanly.
    flat = _strip_shared_aggregates(body).replace("{", ";").replace("}", ";")
    # Strip preprocessor lines inside body (e.g., #pragma unroll)
    flat = re.sub(r"(?m)^\s*#.*$", "", flat)
    type_kw = (
        r"(?:float|double|int|int32_t|uint32_t|int64_t|uint64_t|uint8_t|uint16_t|"
        r"unsigned|short|char|half|__half|float2|float4|uint4|bool)"
    )
    decl_start_re = re.compile(
        rf"^(?:(?:const|volatile|register)\s+)*{type_kw}\b(.*)$", re.S
    )
    var_arr_re = re.compile(r"(?:^|,)\s*(?:\*\s*)?([A-Za-z_]\w*)\s*((?:\[[^\]]+\])+)")
    bad: list[str] = []
    for raw_stmt in flat.split(";"):
        stmt = raw_stmt.strip()
        if not stmt:
            continue
        # Only ignore storage-qualified declarations at THIS statement's start!
        if re.match(r"^(?:alignas\s*\([^)]*\)\s*)?(?:__shared__|__constant__|static|constexpr)\b", stmt):
            continue
        # Ignore control statements `for (int i = 0` etc. unless they declare an array
        if re.match(r"^(?:for|if|while|switch|return)\b", stmt):
            continue
        m = decl_start_re.match(stmt)
        if not m:
            continue
        rest = m.group(1)
        for vm in var_arr_re.finditer(rest):
            vname = vm.group(1)
            dims = re.sub(r"\s+", "", vm.group(2))
            if (vname, dims) not in ALLOWED_REG_ARRAYS:
                bad.append(f"{vname}{dims}")
    return bad


def audit_attention_overhaul_source(src: str, *, wave_m3_slc: bool = False) -> set[str]:
    """Audit attention_overhaul.hip against Wave L4D-QSA R1..R10; returns set of DEFECT_* codes."""
    defects: set[str] = set()
    clean = strip_comments_keep_lines(src)
    in_musa = compute_musa_guard_lines(clean)

    scan = extract_function(clean, "ov_saw_regq_hottail_scan")
    skinny = extract_function(clean, "ov_saw_skinny_hot")
    window = extract_function(clean, "ov_saw_skinny_window_hot")
    merge_row = extract_function(clean, "ov_saw_skinny_merge_row")
    launch = extract_function(clean, "ov_launch_saw4_hot_tail_musa")

    if not all((scan, skinny, window, merge_row, launch)):
        defects.add("DEFECT_MISSING_CORE_FUNCTIONS")
        return defects
    assert scan and skinny and window and merge_row and launch

    # Collect any NEW helper functions reachable via call-graph BFS from scan/skinny/window/launch
    # (excluding pre-existing cross-platform helpers defined outside __MUSA_BUILD__).
    preexisting_shared = {
        scan.name, skinny.name, window.name, merge_row.name, launch.name,
        "ov_wht128_wave", "ov_saw_skinny_merge", "ov_saw_skinny_merge_window",
        "ov_saw_selected_merge", "ov_saw_selected_hot", "ov_visible", "ov_signed",
        "ov_s4_unpack_nib", "ov_check", "ov_load_selected_hot_row",
        "attend_split_k_decode", "attend_selected_turbo3",
    }
    extra_helpers: list[FuncSpan] = []
    seen_helpers: set[str] = set(preexisting_shared)
    bfs_queue: list[FuncSpan] = [scan, skinny, window, launch]
    while bfs_queue:
        cur = bfs_queue.pop(0)
        for cand in set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^;{}()]*>)?\s*\(", cur.body)):
            if cand in seen_helpers or cand in ("if", "for", "while", "switch", "return", "sizeof", "alignas", "static_cast", "reinterpret_cast", "min", "max", "fmaxf", "expf", "fmaf", "make_float2", "make_float4", "atomicAdd", "atomicExch", "__shfl_xor", "__syncthreads", "__musa_barrier_slc", "__half2float", "__ushort_as_half"):
                continue
            seen_helpers.add(cand)
            fn = extract_function(clean, cand)
            if fn is not None:
                extra_helpers.append(fn)
                bfs_queue.append(fn)

    def iter_if_blocks(code: str, cond_pat: str) -> list[tuple[int, int, str]]:
        """Return list of (start, end, body_text) for `if (<cond_pat>) { ... }` or single-stmt `if (...) ...;`."""
        out_blocks: list[tuple[int, int, str]] = []
        for im in re.finditer(r"\bif(?:\s+constexpr)?\s*\(", code):
            p = im.end() - 1
            depth, end_p = 0, p
            while end_p < len(code):
                if code[end_p] == "(":
                    depth += 1
                elif code[end_p] == ")":
                    depth -= 1
                    if depth == 0:
                        break
                end_p += 1
            if depth != 0:
                continue
            cond = code[p + 1:end_p]
            if not re.search(cond_pat, cond):
                continue
            q = end_p + 1
            while q < len(code) and code[q].isspace():
                q += 1
            if q < len(code) and code[q] == "{":
                end_b = find_matching_brace(code, q)
                if end_b > q:
                    out_blocks.append((im.start(), end_b + 1, code[q + 1:end_b]))
            else:
                semi = code.find(";", q)
                if semi > q:
                    out_blocks.append((im.start(), semi + 1, code[q:semi + 1]))
        return out_blocks

    # Combined MUSA Wave L4D-QSA code surface
    device_fns = [scan, skinny, window] + [
        h for h in extra_helpers if "__device__" in clean[max(0, clean.rfind("\n", 0, clean.find(h.header)) - 80):clean.find(h.header)]
        or "threadIdx" in h.body or "ov_wht128_wave" in h.body or "atomicAdd" in h.body
    ]
    host_fns = [launch] + [h for h in extra_helpers if h not in device_fns]
    device_code = "\n".join(f.body for f in device_fns)
    host_code = "\n".join(f.body for f in host_fns)

    # --- R1: Strict #if defined(__MUSA_BUILD__) guard on all new Wave L4D-QSA symbols ---
    musa_guarded_targets = [scan, skinny, window, launch] + extra_helpers
    for fn in musa_guarded_targets:
        if not (in_musa[fn.start_line] and in_musa[fn.end_line]):
            defects.add("DEFECT_OUTSIDE_MUSA_GUARD")
    for kw in ("HERD_MUSA_QSA_FUSE_MERGE", "__musa_barrier_slc"):
        for km in re.finditer(rf"\b{kw}\b", clean):
            ln = clean.count("\n", 0, km.start()) + 1
            if not in_musa[ln]:
                defects.add("DEFECT_OUTSIDE_MUSA_GUARD")

    # --- R2: Empty-split fast early-out BEFORE qr load & scan; 64B header only; NEVER return before atomicAdd ---
    qr_pos = scan.body.find("qh[")
    cold_loop_pos = scan.body.find("base < cold_hi")
    empty_check = re.search(
        r"\bbegin\s*>=\s*end\b|\bend\s*<=\s*begin\b|\bbegin\s*<\s*end\b|\bend\s*>\s*begin\b",
        scan.body,
    )
    if qr_pos < 0 or cold_loop_pos < 0 or not empty_check or empty_check.start() >= qr_pos:
        defects.add("DEFECT_NO_EARLY_OUT_BEFORE_QR")
    else:
        # Check that acc float2 write (8192B) is guarded against empty splits (not unconditionally executed on empty split)
        acc_write = re.search(
            r"reinterpret_cast<\s*float2\s*\*>\s*\([^)]*record\s*\(|"
            r"record\s*\([^;]*\+\s*2\s*;[\s\S]{0,120}?reinterpret_cast<\s*float2\s*\*>",
            scan.body,
        )
        if not acc_write:
            defects.add("DEFECT_NO_EARLY_OUT_BEFORE_QR")
        else:
            # Verify empty-split branch does NOT execute an unguarded `return;` before atomicAdd/fused merge
            empty_branch_m = re.search(r"\bif\s*\(\s*(?:begin\s*>=\s*end|end\s*<=\s*begin)\s*\)\s*\{", scan.body)
            if empty_branch_m:
                end_b = find_matching_brace(scan.body, empty_branch_m.end() - 1)
                ebody = scan.body[empty_branch_m.end():end_b] if end_b > 0 else ""
                # Must write -INFINITY and 0.f (or rely on top=-INFINITY, sum=0 initialized before branch)
                if not (("-INFINITY" in ebody or "top[" in ebody) and ("0.f" in ebody or "0.0f" in ebody or "sum[" in ebody)):
                    defects.add("DEFECT_NO_EARLY_OUT_BEFORE_QR")
                # Remove brace-balanced guarded returns (e.g., `if (!done_cnt) return;` or `if (out && splits == 1) { ... return; }`)
                guarded_spans = iter_if_blocks(ebody, r"(?:done|fuse|splits\s*==\s*1|!\s*out|!\s*output|FuseMode|QsaFuseMode|kDirectSplit1|kSplit)")
                ebody_rem = []
                cursor = 0
                for s_i, e_i, _ in sorted(guarded_spans):
                    if s_i >= cursor:
                        ebody_rem.append(ebody[cursor:s_i])
                        cursor = e_i
                ebody_rem.append(ebody[cursor:])
                if re.search(r"\breturn\s*;", "".join(ebody_rem)):
                    defects.add("DEFECT_EARLY_OUT_RETURNS_BEFORE_ATOMIC")
            else:
                # Alternate style: `if (begin < end) { ... qr ... scan ... acc write ... }` -> verify acc_write is inside!
                nonempty_m = re.search(r"\bif\s*\(\s*(?:begin\s*<\s*end|end\s*>\s*begin|!empty)\s*\)\s*\{", scan.body)
                if nonempty_m:
                    end_b = find_matching_brace(scan.body, nonempty_m.end() - 1)
                    if not (nonempty_m.end() < acc_write.start() < end_b):
                        defects.add("DEFECT_NO_EARLY_OUT_BEFORE_QR")
                else:
                    # Must at least guard acc_write with `!empty` / `begin < end` / `!is_empty`
                    pre_acc = scan.body[max(0, acc_write.start() - 160):acc_write.start()]
                    if not re.search(r"\bif\s*\([^)]*(?:!empty|!is_empty|begin\s*<\s*end|end\s*>\s*begin|has_work)", pre_acc):
                        defects.add("DEFECT_NO_EARLY_OUT_BEFORE_QR")

    # --- R3: ov_saw_skinny_merge_row skips f == 0.f in BOTH Local == 1 AND Local > 1 branches ---
    loc1_m = re.search(r"if\s+constexpr\s*\(\s*Local\s*==\s*1\s*\)\s*\{", merge_row.body)
    if not loc1_m:
        defects.add("DEFECT_MERGE_ROW_LOCAL1_NO_SKIP")
        defects.add("DEFECT_MERGE_ROW_LOCALN_NO_SKIP")
    else:
        loc1_end = find_matching_brace(merge_row.body, loc1_m.end() - 1)
        loc1_body = merge_row.body[loc1_m.end():loc1_end]
        else_m = re.match(r"\s*else\s*\{", merge_row.body[loc1_end + 1:])
        locn_body = ""
        if else_m:
            locn_open = loc1_end + 1 + else_m.end() - 1
            locn_end = find_matching_brace(merge_row.body, locn_open)
            locn_body = merge_row.body[locn_open + 1:locn_end]
        skip_zero_re = re.compile(
            r"\bif\s*\(\s*(?:f\s*(?:==|<=)\s*0\.?0?f?\s*\)\s*continue\b|!\s*\(\s*f\s*>\s*0\.?0?f?\s*\)\s*\)\s*continue\b|"
            r"f\s*(?:!=|>)\s*0\.?0?f?\s*\))"
        )
        if not skip_zero_re.search(loc1_body):
            defects.add("DEFECT_MERGE_ROW_LOCAL1_NO_SKIP")
        if not skip_zero_re.search(locn_body):
            defects.add("DEFECT_MERGE_ROW_LOCALN_NO_SKIP")

    # --- R4: splits == 1 direct WHT128 reusing sk SMEM (0 score_ write, 0 atomics) ---
    s1_blocks = iter_if_blocks(device_code, r"(?:\bsplits\s*==\s*1\b|FuseMode\s*==\s*QsaFuseMode::kDirectSplit1)")
    has_direct_wht = (
        bool(s1_blocks)
        and "ov_wht128_wave" in device_code
        and "ov_sign2" in device_code
        and "ov_sign1" in device_code
        and "kUnit" in device_code
        and all("atomicAdd" not in b for _, _, b in s1_blocks)
        and any(
            ("ov_wht128_wave" in b or bool(re.search(r"\bov_[A-Za-z0-9_]*(?:wht|direct|fuse)[A-Za-z0-9_]*\s*\(", b)))
            for _, _, b in s1_blocks
        )
    )
    if not has_direct_wht:
        defects.add("DEFECT_NO_SPLITS1_DIRECT_WHT")

    # --- R5: HERD_MUSA_QSA_FUSE_MERGE default OFF (only "1" enables multi-split fusion via the
    # two-stage ov_saw_skinny_fuse_merge(_window) path; splits==1 always direct) & splits <= 16 cap ---
    env_m = re.search(r'"HERD_MUSA_QSA_FUSE_MERGE"', host_code)
    if not env_m:
        defects.add("DEFECT_NO_ENV_FUSE_GATE")
    else:
        # Inspect window around getenv("HERD_MUSA_QSA_FUSE_MERGE") strictly within the enclosing function body
        fn_end = host_code.find("\n}", env_m.end())
        win_hi = min(len(host_code), env_m.end() + 260)
        if fn_end != -1:
            win_hi = min(win_hi, fn_end + 2)
        env_win = host_code[max(0, env_m.start() - 120):win_hi]
        # Default OFF: only the exact "1" arm may enable fusion (unset/"0"/anything else stays off);
        # non-"1" enable arms (default-ON or atoi!=0) are rejected.
        opt_in_ok = re.search(r'(?:strcmp\s*\([^)]*"1"\s*\)\s*==\s*0|\[\s*0\s*\]\s*==\s*[\'"]1[\'"])', env_win)
        default_off_neg = re.search(r'(?:!\s*v\b|!\s*env\b|\|\|\s*!|\?\s*true\s*:)', env_win)
        if not opt_in_ok or default_off_neg:
            defects.add("DEFECT_NO_ENV_FUSE_GATE")

    # Check splits <= 16 guardrail in launch (either literal 16, < 17, or named constexpr <= 16)
    cap_const_ok = False
    for cm in re.finditer(r"constexpr\s+int\s+([A-Za-z_]\w*(?:Fuse|Max|Split)[A-Za-z_0-9]*)\s*=\s*(\d+)\s*;", clean):
        if int(cm.group(2)) <= 16 and re.search(rf"skinny_splits\s*<=\s*{re.escape(cm.group(1))}\b", launch.body):
            cap_const_ok = True
    literal_cap_ok = bool(re.search(
        r"\bskinny_splits\s*(?:<=\s*16\b|<\s*17\b)|\b16\s*>=\s*skinny_splits\b",
        launch.body,
    ))
    if not (cap_const_ok or literal_cap_ok):
        defects.add("DEFECT_NO_SPLITS_CAP_16")

    # --- R6: Dedicated per-device 4 KiB 64B-aligned d_done_cnt (NOT score_ tail) + capture fail-closed ---
    # Forbid deriving done_cnt from score + ... (including ternary expressions or casts to uint32_t*/unsigned int*)
    if (
        re.search(r"reinterpret_cast<\s*(?:unsigned(?:\s+int)?|uint32_t|int32_t)\s*\*>\s*\(\s*score\b", host_code)
        or re.search(r"\b(?:done_cnt|done|counters?)\s*=[^;]*\bscore\s*\+", host_code)
    ):
        defects.add("DEFECT_DONE_CNT_IN_SCORE_TAIL")
    # Require hipGetDevice + per-device table/array + hipMalloc (4096 / 64B-aligned) in reachable host code
    reachable_host_code = launch.body + "\n" + "\n".join(
        h.body for h in host_fns if h is not launch and re.search(rf"\b{re.escape(h.name)}\s*\(", launch.body)
    )
    has_per_dev = (
        "hipGetDevice" in reachable_host_code
        and "hipMalloc" in reachable_host_code
        and bool(re.search(r"\[\s*(?:8|kMaxDevs|kMaxDevices|16)\s*\]", reachable_host_code))
    )
    if not has_per_dev:
        defects.add("DEFECT_DONE_CNT_IN_SCORE_TAIL")

    # Stream capture fail-closed check
    has_capture_guard = (
        "hipStreamIsCapturing" in reachable_host_code
        and ("hipStreamCaptureStatusNone" in reachable_host_code or "hipStreamCaptureStatusActive" in reachable_host_code)
        and "nullptr" in reachable_host_code
    )
    if not has_capture_guard:
        defects.add("DEFECT_NO_CAPTURE_FAIL_CLOSED")

    # 64B cacheline stride on done_cnt slot indexing (slot * 16 or slot << 4 or struct stride >= 16)
    has_cacheline_stride = bool(re.search(
        r"(?:\*\s*16\b|<<\s*4\b|\*\s*k[A-Za-z0-9_]*Stride\b|alignas\s*\(\s*64\s*\))",
        device_code,
    )) and "atomicAdd" in device_code
    if not has_cacheline_stride:
        defects.add("DEFECT_DONE_CNT_STRIDE_NOT_CACHELINE")

    # --- R7: MUSA active branch forbids __threadfence, NO spin-wait, SLC barrier semantics ---
    # Strip `#if defined(__MUSACC__) ... #else <non-musa fallback> #endif` else-branches before threadfence scan.
    musa_device_code = re.sub(
        r"#\s*if\s+defined\s*\(\s*__MUSACC__\s*\)([\s\S]*?)#\s*else\b[\s\S]*?#\s*endif\b",
        r"\1",
        device_code,
    )
    if re.search(r"\b__threadfence(?:_system|_block)?\s*\(|\bmembar_gl\b", musa_device_code):
        defects.add("DEFECT_FORBIDDEN_THREADFENCE")

    # Spin-wait detection: while/do/for loop polling done_cnt or atomicAdd(..., 0)
    if re.search(
        r"\b(?:while|for)\s*\([^)]*(?:done_cnt|done\[|atomicAdd\s*\([^,]+,\s*0\s*\)|volatile[^)]*done)",
        device_code,
    ) or re.search(r"\bdo\s*\{[^{}]*(?:done_cnt|done\[)[^{}]*\}\s*while\b", device_code, re.S):
        defects.add("DEFECT_FORBIDDEN_SPIN_WAIT")

    slc_cnt, all_tid0 = check_slc_barriers_inside_tid0(device_code)
    if wave_m3_slc:
        # Wave M3 (O-04) proved ALL 128T must invoke __musa_barrier_slc() for release+acquire
        # (non-tid0 lanes must flush dirty L1 & invalidate stale L1; volatile is eliminated).
        if slc_cnt < 2 or all_tid0:
            defects.add("DEFECT_SLC_BARRIER_OUTSIDE_TID0")
    else:
        if slc_cnt == 0 or not all_tid0:
            defects.add("DEFECT_SLC_BARRIER_OUTSIDE_TID0")

        # Volatile cross-CTA read in Last-Arriver merge (legacy L4D model)
        if not re.search(r"\bvolatile\s+float\s*\*", device_code):
            defects.add("DEFECT_NO_VOLATILE_CROSS_CTA_READ")

    # Empty-split skip inside Last-Arriver fused merge (skip r[1] <= 0.f or f == 0.f)
    # Search in device_code after atomicAdd (or inside any fused merge helper)
    atomic_pos = device_code.find("atomicAdd")
    if atomic_pos < 0:
        defects.add("DEFECT_FUSED_MERGE_NO_EMPTY_SKIP")
        defects.add("DEFECT_NO_SELF_RESET")
    else:
        fused_merge_region = device_code[atomic_pos:]
        # Also include any helper called after atomicAdd
        for h in extra_helpers:
            if h.name in fused_merge_region:
                fused_merge_region += "\n" + h.body
        has_fused_empty_skip = bool(re.search(
            r"(?:if\s*\(\s*(?:f\s*(?:==|<=)\s*0\.?0?f?|!\s*\(\s*f\s*>\s*0\.?0?f?\s*\)|r1\s*<=\s*0\.?0?f?|r\[\s*1\s*\]\s*<=\s*0\.?0?f?)\s*\)\s*continue\b|"
            r"if\s*\(\s*(?:f\s*(?:>|!=)\s*0\.?0?f?|r1\s*>\s*0\.?0?f?|r\[\s*1\s*\]\s*>\s*0\.?0?f?)\s*\)\s*\{)",
            fused_merge_region,
        ))
        if not has_fused_empty_skip:
            defects.add("DEFECT_FUSED_MERGE_NO_EMPTY_SKIP")

        # --- R8: Self-reset done_cnt[slot * 16] = 0u + SLC barrier ---
        has_reset = bool(re.search(
            r"(?:done_cnt|done)\s*\[[^\]]+\]\s*=\s*0u?\s*;|atomicExch\s*\([^,]+,\s*0u?\s*\)",
            fused_merge_region,
        ))
        # Must have >= 2 __musa_barrier_slc calls (1 before atomicAdd + 1 after reset) OR reset followed by __musa_barrier_slc
        reset_m = re.search(
            r"(?:done_cnt|done)\s*\[[^\]]+\]\s*=\s*0u?\s*;|atomicExch\s*\([^,]+,\s*0u?\s*\)",
            fused_merge_region,
        )
        has_post_reset_slc = bool(reset_m and "__musa_barrier_slc" in fused_merge_region[reset_m.end():])
        if not (has_reset and has_post_reset_slc):
            defects.add("DEFECT_NO_SELF_RESET")

    # --- R9: Both single-token (slot = kh) AND window (slot = t * kv_heads + kh) wired ---
    skinny_fused = bool(re.search(r"\b(?:out|output)\b", skinny.header) and re.search(r"\bdone", skinny.header))
    window_fused = bool(re.search(r"\b(?:out|output)\b", window.header) and re.search(r"\bdone", window.header))
    kh_expr = r"(?:kh\b|(?:static_cast<\s*int\s*>\s*|int\s*)\(\s*blockIdx\.x\s*\)|blockIdx\.x\b)"
    window_slot_ok = bool(re.search(
        rf"\bt\s*\*\s*kv_heads\s*\+\s*{kh_expr}|{kh_expr}\s*\+\s*t\s*\*\s*kv_heads\b",
        window.body,
    ))
    # Also check launch skips ov_saw_skinny_merge_window / ov_saw_skinny_merge when fused
    # Support both `if (!fused) { ... merge ... }` and `if (fused) { ... } else { ... merge ... }`
    fused_guard_blocks = iter_if_blocks(launch.body, r"(?:fuse|fused|done_cnt)")
    guard_bodies: list[str] = []
    for _s_i, e_i, b_txt in fused_guard_blocks:
        guard_bodies.append(b_txt)
        # Include paired `else { ... }` if present
        em = re.match(r"\s*else\s*\{", launch.body[e_i:])
        if em:
            e_open = e_i + em.end() - 1
            e_close = find_matching_brace(launch.body, e_open)
            if e_close > e_open:
                guard_bodies.append(launch.body[e_open + 1:e_close])
    launch_skips_merge_window = any("ov_saw_skinny_merge_window" in b for b in guard_bodies)
    launch_skips_merge_single = any(bool(re.search(r"\bov_saw_skinny_merge\s*<", b)) for b in guard_bodies)
    if not (skinny_fused and window_fused and window_slot_ok and launch_skips_merge_window and launch_skips_merge_single):
        defects.add("DEFECT_WINDOW_SLOT_MISSING_OR_COLLIDES")

    # --- R10: 0 B/thread LMEM (statement-level array check) + P1 qr->SMEM keeps acc unroll ---
    for fn in device_fns:
        if find_forbidden_local_arrays(fn.body):
            defects.add("DEFECT_LOCAL_STACK_ARRAY_LMEM")
    # If P1 moves qr into __shared__ memory, verify acc[8][2] loops retain #pragma unroll
    if re.search(r"__shared__\s+(?:float4|float)\s+q(?:r|sh|_smem)\b", scan.body):
        if "#pragma unroll" not in scan.body:
            defects.add("DEFECT_LOCAL_STACK_ARRAY_LMEM")

    return defects


# ============================================================================
# 4. Meta-QA Self-Check: 2 Equivalent Goldens (0 FP) + 20 Adversarial Mutations (0 FN)
# ============================================================================

GOLDEN_HIP_SOURCE = r"""
#if defined(__MUSA_BUILD__)
static unsigned int* ov_musa_qsa_done_cnt(hipStream_t st) {
    static unsigned int* bufs[8] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 8) return nullptr;
    if (!bufs[dev]) {
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(st, &cap) != hipSuccess || cap != hipStreamCaptureStatusNone)
            return nullptr;
        unsigned int* p = nullptr;
        if (hipMalloc(&p, 4096) != hipSuccess) return nullptr;
        if (hipMemset(p, 0, 4096) != hipSuccess) { hipFree(p); return nullptr; }
        bufs[dev] = p;
    }
    return bufs[dev];
}

static bool ov_musa_qsa_fuse_enabled() {
    const char* env = std::getenv("HERD_MUSA_QSA_FUSE_MERGE");
    return env && env[0] == '1';
}

template<bool Selected = false>
__device__ __forceinline__ void ov_saw_regq_hottail_scan(
    const float* __restrict__ query, const uint8_t* __restrict__ kc,
    const uint16_t* __restrict__ ks, const uint8_t* __restrict__ vc,
    const uint16_t* __restrict__ vs,
    const uint16_t* __restrict__ hot_k, const uint16_t* __restrict__ hot_v,
    float* __restrict__ rec, int kv_heads,
    int64_t pos, int room, int delta, float scale, int splits, int stride, int kh, int split,
    int64_t sel_cold_end = 0, const int32_t* __restrict__ sel_ids = nullptr,
    float* __restrict__ out = nullptr, unsigned int* done_cnt = nullptr, int done_slot = 0) {
    constexpr int Tile = 32;
    alignas(16) __shared__ uint4 sk[Tile][8];
    __shared__ float sks[Tile][2];
    __shared__ float weights[Tile][9];
    __shared__ float shrink[8];
    __shared__ int is_last;

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int h = tid >> 4, l16 = tid & 15;
    const int n = Selected ? (room > 0 ? room : 0) : int(ov_visible(pos, delta, room));

    const auto record = [&](int hh) {
        const int head = kh * 8 + hh;
        return rec + size_t(head) * stride + split * kRecord;
    };

    float acc[8][2]{};
    float top[2]{-INFINITY, -INFINITY}, sum[2]{};

    if constexpr (!Selected) {
        const int tiles = n > 0 ? (n - 1) / Tile + 1 : 0;
        const int first = int(int64_t(tiles) * split / splits);
        const int last = int(int64_t(tiles) * (split + 1) / splits);
        const int begin = first * Tile;
        const int end = min(n, last * Tile);
        const int cold_end = n & ~63;
        const int cold_hi = min(end, cold_end);

        if (begin >= end) {
            if (out && splits == 1) {
                for (int hh = 0; hh < 8; ++hh) {
                    float* dst = out + size_t(kh * 8 + hh) * 256;
                    dst[2 * tid] = 0.f;
                    dst[2 * tid + 1] = 0.f;
                }
                return;
            }
            if (lane == 0) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float* hdr = record(wave * 2 + j);
                    hdr[0] = -INFINITY;
                    hdr[1] = 0.f;
                }
            }
            if (!done_cnt) return;
        } else {
            float4 qr[4];
            const float4* qh = reinterpret_cast<const float4*>(query) + (kh * 8 + h) * 64 + l16 * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 qv = qh[j];
                qr[j] = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
            }
            for (int base = begin; base < cold_hi; base += Tile) {
                acc[0][0] += qr[0].x;
            }
            if (out && splits == 1) {
                float* sm = reinterpret_cast<float*>(sk);
                const int group = wave & 1;
                for (int hh = 0; hh < 8; ++hh) {
                    sm[2 * tid] = acc[hh][0];
                    sm[2 * tid + 1] = acc[hh][1];
                    if (lane == 0 && (wave * 2 + (hh & 1)) == hh) shrink[hh] = sum[hh & 1];
                    __syncthreads();
                    if (tid < 64) {
                        float v[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            v[j] = ov_signed(sm[group * 128 + j * 32 + lane], ov_sign2, j * 32 + lane);
                        ov_wht128_wave(v, lane);
                        const float denom = shrink[hh] > 0.f ? kUnit / shrink[hh] : 0.f;
                        float* dst = out + size_t(kh * 8 + hh) * 256 + group * 128 + lane;
#pragma unroll
                        for (int j = 0; j < 4; ++j) dst[j * 32] = ov_signed(v[j] * denom, ov_sign1, j * 32 + lane);
                    }
                    __syncthreads();
                }
                return;
            }
            if (lane == 0) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float* hdr = record(wave * 2 + j);
                    hdr[0] = top[j];
                    hdr[1] = sum[j];
                }
            }
#pragma unroll
            for (int hh = 0; hh < 8; ++hh)
                reinterpret_cast<float2*>(record(hh) + 2)[tid] = make_float2(acc[hh][0], acc[hh][1]);
        }

        if (out && done_cnt && splits >= 2) {
            __syncthreads();
            if (tid == 0) {
                __musa_barrier_slc();
                const unsigned int prev = atomicAdd(&done_cnt[done_slot * 16], 1u);
                is_last = (prev == unsigned(splits - 1)) ? 1 : 0;
            }
            __syncthreads();
            if (!is_last) return;
            const volatile float* vrec = reinterpret_cast<const volatile float*>(rec);
            const int group = wave & 1;
            for (int hh = 0; hh < 8; ++hh) {
                const volatile float* base = vrec + size_t(kh * 8 + hh) * stride;
                float m = -INFINITY;
                for (int s = 0; s < splits; ++s) m = fmaxf(m, base[s * kRecord]);
                float total = 0.f;
                float v[4]{};
                for (int s = 0; s < splits; ++s) {
                    const volatile float* r = base + s * kRecord;
                    const float r1 = r[1];
                    if (r1 <= 0.f) continue;
                    const float f = expf(r[0] - m);
                    total = fmaf(f, r1, total);
                    if (tid < 64) {
                        const volatile float* src = r + 2 + group * 128 + lane;
#pragma unroll
                        for (int j = 0; j < 4; ++j) v[j] = fmaf(f, src[j * 32], v[j]);
                    }
                }
                if (tid < 64) {
                    const float denom = total > 0.f ? kUnit / total : 0.f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[j] = ov_signed(v[j], ov_sign2, j * 32 + lane);
                    ov_wht128_wave(v, lane);
                    float* dst = out + size_t(kh * 8 + hh) * 256 + group * 128 + lane;
#pragma unroll
                    for (int j = 0; j < 4; ++j) dst[j * 32] = ov_signed(v[j] * denom, ov_sign1, j * 32 + lane);
                }
            }
            __syncthreads();
            if (tid == 0) {
                done_cnt[done_slot * 16] = 0u;
                __musa_barrier_slc();
            }
        }
    }
}

__global__ void __launch_bounds__(128, 5) ov_saw_skinny_hot(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,
    const uint16_t* vs, const uint16_t* hot_k, const uint16_t* hot_v,
    float* rec, int kv_heads, int64_t pos, const long long* at,
    int room, int delta, float scale, int splits, int stride,
    float* out = nullptr, unsigned int* done_cnt = nullptr) {
    ov_saw_regq_hottail_scan<false>(query, kc, ks, vc, vs, hot_k, hot_v, rec, kv_heads,
        at ? *at : pos, room, delta, scale, splits, stride, blockIdx.x, blockIdx.y,
        0, nullptr, out, done_cnt, int(blockIdx.x));
}

__global__ void __launch_bounds__(128, 5) ov_saw_skinny_window_hot(
    const float* query, const uint8_t* kc, const uint16_t* ks, const uint8_t* vc,
    const uint16_t* vs, const uint16_t* hot_k, const uint16_t* hot_v,
    float* rec, int heads, int kv_heads, int64_t pos, const long long* at,
    int room, int first, int tokens, bool whole, float scale, int splits, int stride,
    float* out = nullptr, unsigned int* done_cnt = nullptr) {
    const int t = int(blockIdx.z);
    if (t >= tokens) return;
    const size_t q_off = size_t(first + t) * size_t(heads) * 256u;
    const size_t r_off = size_t(t) * size_t(heads) * size_t(stride);
    const int delta = whole ? (first + tokens) : (first + t + 1);
    const int slot = t * kv_heads + int(blockIdx.x);
    ov_saw_regq_hottail_scan<false>(query + q_off, kc, ks, vc, vs, hot_k, hot_v, rec + r_off, kv_heads,
        at ? *at : pos, room, delta, scale, splits, stride, blockIdx.x, blockIdx.y,
        0, nullptr, out ? (out + q_off) : nullptr, done_cnt, slot);
}
#endif

template<int Parts, int Workers>
__device__ __forceinline__ void ov_saw_skinny_merge_row(
    const float* base, float* out, int head, int splits) {
    constexpr int Local = Parts / Workers;
    __shared__ float factors[kSkinnySplits];
    const int tid = threadIdx.x, lane = tid & 31, group = (tid >> 5) & 1, part = tid >> 6;
    float denom = 0.f;
    float sums[Local][4]{};
    if constexpr (Local == 1) {
        for (int s = part; s < splits; s += Parts) {
            const float f = factors[s];
            if (f == 0.f) continue;
            const float* src = base + s * kRecord + 2 + group * 128 + lane;
            for (int j = 0; j < 4; ++j) sums[0][j] = fmaf(f, src[j * 32], sums[0][j]);
        }
    } else {
        for (int s = part * Local; s < splits; s += Parts) {
            for (int k = 0; k < Local; ++k) if (s + k < splits) {
                const float f = factors[s + k];
                if (f == 0.f) continue;
                const float* src = base + (s + k) * kRecord + 2 + group * 128 + lane;
                for (int j = 0; j < 4; ++j) sums[k][j] = fmaf(f, src[j * 32], sums[k][j]);
            }
        }
    }
}

#if defined(__MUSA_BUILD__)
static void ov_launch_saw4_hot_tail_musa(
    const float* query, const int8_t* k_codes, const uint16_t* k_scales,
    const uint8_t* v_blocks, const uint16_t* v_scales,
    const uint16_t* hot_k, const uint16_t* hot_v,
    float* output, int heads, int kv_heads, int64_t pos, int tokens, bool whole,
    float scale, void* stream, float* score, int score_stride,
    const long long* at, int max_keys, bool exact_saw) {
    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int room = at ? max_keys : (max_keys > 0 ? max_keys : int(pos + tokens));
    const int bound = std::max(1, at ? room : int(pos + tokens));
    const bool fuse_env = ov_musa_qsa_fuse_enabled();
    if (tokens >= 2 && tokens <= 8) {
        const int skinny_splits = std::min({kSkinnySplits, (bound - 1) / 64 + 1,
                                            score_stride / (tokens * kRecord)});
        if (skinny_splits >= 1) {
            const int rec_stride = skinny_splits * kRecord;
            unsigned int* done_cnt = (fuse_env && skinny_splits >= 2 && skinny_splits <= 16 && tokens * kv_heads <= 64)
                ? ov_musa_qsa_done_cnt(s) : nullptr;
            const bool fused = fuse_env && (skinny_splits == 1 || (skinny_splits <= 16 && done_cnt != nullptr));
            ov_saw_skinny_window_hot<<<dim3(kv_heads, skinny_splits, tokens), 128, 0, s>>>(
                query, reinterpret_cast<const uint8_t*>(k_codes), k_scales,
                v_blocks, v_scales, hot_k, hot_v, score, heads, kv_heads, pos, at, room,
                0, tokens, whole, scale, skinny_splits, rec_stride,
                fused ? output : nullptr, fused ? done_cnt : nullptr);
            if (!fused) {
                if (skinny_splits >= 8)
                    ov_saw_skinny_merge_window<4, 2><<<dim3(heads, tokens), 128, 0, s>>>(
                        score, output, heads, 0, rec_stride, skinny_splits);
                else
                    ov_saw_skinny_merge_window<1><<<dim3(heads, tokens), 64, 0, s>>>(
                        score, output, heads, 0, rec_stride, skinny_splits);
            }
            return;
        }
    }
    for (int t = 0; t < tokens; ++t) {
        const int skinny_splits = std::max(1, std::min({kSkinnySplits, (bound - 1) / 64 + 1,
                                                        score_stride / kRecord}));
        const int rec_stride = skinny_splits * kRecord;
        const size_t offset = size_t(t) * size_t(heads) * 256u;
        unsigned int* done_cnt = (fuse_env && skinny_splits >= 2 && skinny_splits <= 16 && kv_heads <= 64)
            ? ov_musa_qsa_done_cnt(s) : nullptr;
        const bool fused = fuse_env && (skinny_splits == 1 || (skinny_splits <= 16 && done_cnt != nullptr));
        ov_saw_skinny_hot<<<dim3(kv_heads, skinny_splits), 128, 0, s>>>(
            query + offset, reinterpret_cast<const uint8_t*>(k_codes), k_scales,
            v_blocks, v_scales, hot_k, hot_v, score, kv_heads, pos, at, room,
            whole ? tokens : (t + 1), scale, skinny_splits, rec_stride,
            fused ? (output + offset) : nullptr, fused ? done_cnt : nullptr);
        if (!fused) {
            if (skinny_splits >= 8)
                ov_saw_skinny_merge<4, 2><<<heads, 128, 0, s>>>(score, output + offset, rec_stride, skinny_splits);
            else
                ov_saw_skinny_merge<1><<<heads, 64, 0, s>>>(score, output + offset, rec_stride, skinny_splits);
        }
    }
}
#endif
"""


def make_alt_golden(src: str) -> str:
    """Equivalent valid style (different syntax choices) to prove auditor has 0 brittle FP."""
    s = src
    s = s.replace("if (begin >= end)", "if (end <= begin)")
    s = s.replace("if (f == 0.f) continue;", "if (!(f > 0.f)) continue;")
    s = s.replace("done_slot * 16", "done_slot << 4")
    s = s.replace("if (tid == 0)", "if (threadIdx.x == 0)")
    s = s.replace("return !env || env[0] != '0';", 'return env == nullptr || std::strcmp(env, "0") != 0;')
    s = s.replace("skinny_splits <= 16", "skinny_splits < 17")
    return s


# 20 targeted single-fault negative mutations -> each MUST trigger its exact DEFECT_* code!
MUTATION_CASES: tuple[tuple[str, str, Callable[[str], str]], ...] = (
    ("M01_outside_musa_guard", "DEFECT_OUTSIDE_MUSA_GUARD",
     lambda s: s.replace("#if defined(__MUSA_BUILD__)", "#if defined(__HIP_PLATFORM_AMD__)", 1)),
    ("M02_negated_musa_guard", "DEFECT_OUTSIDE_MUSA_GUARD",
     lambda s: s.replace("#if defined(__MUSA_BUILD__)", "#if !defined(__MUSA_BUILD__)", 1)),
    ("M03_early_out_after_qr_load", "DEFECT_NO_EARLY_OUT_BEFORE_QR",
     lambda s: s.replace("if (begin >= end) {", "float4 qr_early = qh[0]; if (begin >= end) {", 1)),
    ("M04_empty_split_bare_return_deadlock", "DEFECT_EARLY_OUT_RETURNS_BEFORE_ATOMIC",
     lambda s: s.replace("if (!done_cnt) return;", "return;", 1)),
    ("M05_merge_row_local1_no_skip", "DEFECT_MERGE_ROW_LOCAL1_NO_SKIP",
     lambda s: s.replace("if (f == 0.f) continue;", "/* skipped */", 1)),
    ("M06_merge_row_localn_no_skip", "DEFECT_MERGE_ROW_LOCALN_NO_SKIP",
     lambda s: (lambda parts: parts[0] + "if (f == 0.f) continue;" + parts[1] + "/* missing */" + parts[2])(
         s.split("if (f == 0.f) continue;", 2)
     )),
    ("M07_no_splits1_direct_wht", "DEFECT_NO_SPLITS1_DIRECT_WHT",
     lambda s: s.replace("if (out && splits == 1) {", "if (false) {", 2)),
    ("M08_splits1_calls_atomic", "DEFECT_NO_SPLITS1_DIRECT_WHT",
     lambda s: s.replace("float* sm = reinterpret_cast<float*>(sk);",
                         "atomicAdd(done_cnt, 1u); float* sm = reinterpret_cast<float*>(sk);", 1)),
    ("M09_env_fuse_default_on_unsafe", "DEFECT_NO_ENV_FUSE_GATE",
     lambda s: s.replace("return env && env[0] == '1';", "return !env || env[0] != '0';", 1)),
    ("M10_env_fuse_missing", "DEFECT_NO_ENV_FUSE_GATE",
     lambda s: s.replace('"HERD_MUSA_QSA_FUSE_MERGE"', '"HERD_WRONG_ENV"', 1)),
    ("M11_missing_splits_cap16", "DEFECT_NO_SPLITS_CAP_16",
     lambda s: s.replace("skinny_splits <= 16", "skinny_splits <= 64")),
    ("M12_done_cnt_at_score_tail", "DEFECT_DONE_CNT_IN_SCORE_TAIL",
     lambda s: s.replace("ov_musa_qsa_done_cnt(s)", "reinterpret_cast<unsigned int*>(score + heads * rec_stride)")),
    ("M13_missing_capture_fail_closed", "DEFECT_NO_CAPTURE_FAIL_CLOSED",
     lambda s: s.replace("hipStreamIsCapturing(st, &cap) != hipSuccess || cap != hipStreamCaptureStatusNone", "false", 1)),
    ("M14_forbidden_threadfence", "DEFECT_FORBIDDEN_THREADFENCE",
     lambda s: s.replace("__musa_barrier_slc();", "__threadfence();", 1)),
    ("M15_forbidden_spin_wait", "DEFECT_FORBIDDEN_SPIN_WAIT",
     lambda s: s.replace("if (!is_last) return;", "while (atomicAdd(&done_cnt[done_slot * 16], 0) < splits) {} if (!is_last) return;", 1)),
    ("M16_slc_barrier_outside_tid0", "DEFECT_SLC_BARRIER_OUTSIDE_TID0",
     lambda s: s.replace("if (tid == 0) {\n                __musa_barrier_slc();",
                         "__musa_barrier_slc();\n            if (tid == 0) {", 1)),
    ("M17_missing_volatile_cross_cta", "DEFECT_NO_VOLATILE_CROSS_CTA_READ",
     lambda s: s.replace("const volatile float*", "const float*")),
    ("M18_fused_merge_no_empty_skip", "DEFECT_FUSED_MERGE_NO_EMPTY_SKIP",
     lambda s: s.replace("if (r1 <= 0.f) continue;", "/* no skip */", 1)),
    ("M19_missing_self_reset", "DEFECT_NO_SELF_RESET",
     lambda s: s.replace("done_cnt[done_slot * 16] = 0u;", "/* forgot reset */", 1)),
    ("M20_window_slot_collision", "DEFECT_WINDOW_SLOT_MISSING_OR_COLLIDES",
     lambda s: s.replace("const int slot = t * kv_heads + int(blockIdx.x);", "const int slot = int(blockIdx.x);", 1)),
    ("M21_local_stack_array_same_line_shared_bypass", "DEFECT_LOCAL_STACK_ARRAY_LMEM",
     lambda s: s.replace("__shared__ float shrink[8];", "__shared__ float shrink[8]; float factors[16];", 1)),
    ("M22_done_cnt_no_cacheline_stride", "DEFECT_DONE_CNT_STRIDE_NOT_CACHELINE",
     lambda s: s.replace("done_slot * 16", "done_slot")),
)


def run_meta_qa_self_checks() -> None:
    d_gold = audit_attention_overhaul_source(GOLDEN_HIP_SOURCE)
    assert not d_gold, f"Meta-QA FALSE POSITIVE on GOLDEN_HIP_SOURCE: {sorted(d_gold)}"
    d_alt = audit_attention_overhaul_source(make_alt_golden(GOLDEN_HIP_SOURCE))
    assert not d_alt, f"Meta-QA FALSE POSITIVE on GOLDEN_ALT_HIP_SOURCE: {sorted(d_alt)}"
    for name, expected_defect, mutator in MUTATION_CASES:
        mutated = mutator(GOLDEN_HIP_SOURCE)
        assert mutated != GOLDEN_HIP_SOURCE, f"Meta-QA mutation {name} was a no-op!"
        got = audit_attention_overhaul_source(mutated)
        assert expected_defect in got, (
            f"Meta-QA FALSE NEGATIVE on {name}: expected {expected_defect}, got {sorted(got)}"
        )


# ============================================================================
# 5. Real Repository Contract Audit
# ============================================================================

def run_real_repo_audit() -> set[str]:
    assert ATTN_HIP.is_file(), f"Missing target source: {ATTN_HIP}"
    return audit_attention_overhaul_source(ATTN_HIP.read_text(encoding="utf-8"), wave_m3_slc=True)


def main(argv: list[str]) -> int:
    self_check_only = "--self-check-only" in argv
    run_cct_simulation_suite()
    print(f"[PASS] Module 1A: CCT simulation matrix ({len(CCT_CASES)} combinations, up to 3x poisoned Graph replays)")
    run_adversarial_counterexamples()
    print("[PASS] Module 1B: 6/6 adversarial counterexamples caught (deadlock, replay#2, NaN poison, slot collision, score_ OOB, cap>16)")
    run_meta_qa_self_checks()
    print(f"[PASS] Module 2/3: Meta-QA self-check (2 equivalent Goldens = 0 FP, {len(MUTATION_CASES)}/{len(MUTATION_CASES)} negative mutations = 0 FN)")

    if self_check_only:
        return 0

    defects = run_real_repo_audit()
    if defects:
        print(f"[RED]  Module 4: Real repo {ATTN_HIP.relative_to(ROOT)} failed {len(defects)} Wave L4D-QSA contract(s):")
        for d in sorted(defects):
            print(f"       - {d}")
        return 1
    print(f"[PASS] Module 4: Real repo {ATTN_HIP.relative_to(ROOT)} passed ALL Wave L4D-QSA R1..R10 contracts!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
