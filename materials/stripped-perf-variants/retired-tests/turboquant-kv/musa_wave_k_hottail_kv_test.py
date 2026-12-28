#!/usr/bin/env python3
"""Wave K Slice 3 (Black Magic 2) adversarial TDD test suite:
MUSA QSA 128-slot H128-FP16 Hot-Tail Dual-Speed KV Cache.

Covers:
  1. Ordered requirements R1..R10 compressed into a constrained combinatorial state-machine
     table (16 meaningful interaction subsets + 3 failing adversarial counterexamples):
     - R1: 128-slot ring hot[p & 127] rollback safety vs 64-slot corruption counterexample
     - R2: In-kernel blk 16..19 64-block flush to SAW4 (0 extra Graph nodes, 0 cross-CTA race,
           idempotent overwrite on window rollback + retry)
     - R3: Two-phase zero-in-loop-branch hybrid attention (cold [0, cold_end) SAW4 +
           hot [cold_end, n) H128-FP16, cold_end = n & ~63, single trailing inverse H128)
     - R4: 0 B/thread LMEM invariant (no local stack arrays in MUSA hot-tail kernels)
     - R5: HERD_MUSA_QSA_HOT_TAIL default-ON (=0 off) strictly under #if defined(__MUSA_BUILD__)
     - R6: Per-QSA-layer per-sequence 128-slot FP16 hot_k/hot_v (256 KiB/layer/seq) isolation
     - R7: Prefill q4store tail sync ([cold_end, pos+n) -> hot)
     - R8: Archive q4save hot-tail flush to SAW4 + q4load hot-tail restore/compatibility
     - R9: Sparse QSA (ov_saw_selected) / Hachi boundary safety
     - R10: Non-finite (NaN/Inf) fail-closed 0x7c00 sentinel & negative target_pos trap
  2. Hybrid attention numerical accuracy + Split-K boundary matrix (12 cases + 3 counterexamples).
  3. Real source contract audit across saw4_gpu.hpp, saw4.hip, attention_overhaul.hip,
     attention_gpu.hpp, and seams_cuda.cpp.
  4. 8 adversarial negative mutation self-checks catching classic DevOps shortcuts.
"""
from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import sys
from dataclasses import dataclass, field
from typing import Callable

ROOT = pathlib.Path(__file__).resolve().parents[3]
SAW4_HPP = ROOT / "features/turboquant-kv/include/saw4_gpu.hpp"
ATTN_HPP = ROOT / "features/turboquant-kv/include/attention_gpu.hpp"
SAW4_HIP = ROOT / "features/turboquant-kv/src/saw4.hip"
ATTN_HIP = ROOT / "features/turboquant-kv/src/attention_overhaul.hip"
SEAMS_CUDA = ROOT / "features/turboquant-kv/src/seams_cuda.cpp"

# Exact SAW4-v2 constants mirrored verbatim from features/turboquant-kv/src/saw4.hip:18-48
K_SIGN1 = (
    -1, 1, 1, -1, -1, 1, -1, 1, -1, -1, 1, 1, 1, 1, 1, 1,
    1, -1, 1, -1, 1, -1, -1, 1, 1, 1, -1, 1, 1, -1, -1, -1,
    -1, 1, 1, -1, 1, 1, -1, 1, -1, 1, 1, -1, -1, 1, -1, 1,
    1, 1, 1, -1, -1, -1, -1, -1, 1, -1, 1, 1, 1, 1, -1, 1,
    -1, -1, 1, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1, 1, 1,
    1, -1, -1, 1, 1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1, -1,
    -1, 1, 1, -1, 1, -1, 1, -1, 1, 1, 1, 1, -1, 1, -1, 1,
    1, -1, 1, 1, -1, -1, -1, -1, -1, 1, 1, -1, 1, 1, -1, 1,
)
K_SIGN2 = (
    1, 1, 1, 1, -1, 1, 1, -1, 1, -1, -1, -1, 1, -1, -1, -1,
    1, 1, -1, -1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1, 1, 1,
    1, 1, -1, -1, -1, 1, -1, -1, -1, -1, -1, -1, 1, 1, 1, -1,
    1, -1, 1, 1, 1, -1, -1, 1, -1, -1, -1, -1, -1, -1, 1, 1,
    1, -1, 1, -1, -1, -1, -1, 1, -1, 1, -1, 1, -1, -1, 1, 1,
    -1, 1, -1, 1, 1, -1, 1, -1, -1, -1, -1, 1, -1, -1, 1, -1,
    1, -1, 1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, -1, -1, 1,
    -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, -1,
)
K_INV_SQRT128 = 1.0 / math.sqrt(128.0)
K_CAND_MULT = (1.0, 0.85, 0.72)
K_RMS_STEP_MULT = 0.3356
K_HOT_SLOTS = 128
K_BLOCK_SIZE = 64
K_HEAD_DIM = 256
K_KV_HEADS = 2
K_Q_HEADS = 16


# ============================================================================
# 1. Exact IEEE-754 FP16, H128 Rademacher WHT, and SAW4-v2 reference codec
# ============================================================================

def f32_to_f16_bits(x: float) -> int:
    if math.isnan(x):
        return 0x7E00
    if math.isinf(x):
        return 0x7C00 if x > 0 else 0xFC00
    clamped = max(-65504.0, min(65504.0, float(x)))
    return struct.unpack("<H", struct.pack("<e", clamped))[0]


def f16_bits_to_f32(bits: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0])


def round_half_to_even_int(x: float) -> int:
    return int(round(x))


def wht128_fwd(vec128: list[float]) -> list[float]:
    assert len(vec128) == 128
    v = [vec128[i] * K_SIGN1[i] for i in range(128)]
    h = 1
    while h < 128:
        for i in range(0, 128, h * 2):
            for j in range(h):
                a = v[i + j]
                b = v[i + j + h]
                v[i + j] = a + b
                v[i + j + h] = a - b
        h <<= 1
    return [v[i] * (K_INV_SQRT128 * K_SIGN2[i]) for i in range(128)]


def wht128_inv(vec128: list[float]) -> list[float]:
    assert len(vec128) == 128
    v = [vec128[i] * K_SIGN2[i] for i in range(128)]
    h = 1
    while h < 128:
        for i in range(0, 128, h * 2):
            for j in range(h):
                a = v[i + j]
                b = v[i + j + h]
                v[i + j] = a + b
                v[i + j + h] = a - b
        h <<= 1
    return [v[i] * (K_INV_SQRT128 * K_SIGN1[i]) for i in range(128)]


def rotate256_fwd(vec256: list[float]) -> list[float]:
    return wht128_fwd(vec256[:128]) + wht128_fwd(vec256[128:])


def rotate256_inv(vec256: list[float]) -> list[float]:
    return wht128_inv(vec256[:128]) + wht128_inv(vec256[128:])


def saw4_encode_half_from_rotated(rot128: list[float]) -> tuple[bytes, int]:
    """Encode a 128-dim already-H128-rotated half-head into 64 packed S4 bytes + FP16 scale."""
    if any(not math.isfinite(x) for x in rot128):
        return bytes(64), 0x7C00
    pk = max(abs(x) for x in rot128)
    ss = sum(x * x for x in rot128)
    if pk == 0.0:
        return bytes(64), 0x0001
    rms = math.sqrt(ss / 128.0)
    cands = [pk * m / 7.0 for m in K_CAND_MULT] + [K_RMS_STEP_MULT * rms]
    best_bits = 0x0001
    best_err = float("inf")
    for c in cands:
        bits = f32_to_f16_bits(min(max(c, 1e-7), 65504.0))
        if bits == 0:
            bits = 0x0001
        step = f16_bits_to_f32(bits)
        inv = 1.0 / step
        err = 0.0
        for y in rot128:
            q = max(-7, min(7, round_half_to_even_int(y * inv)))
            diff = y - q * step
            err += diff * diff
        if err < best_err:
            best_err = err
            best_bits = bits
    step = f16_bits_to_f32(best_bits)
    inv = 1.0 / step
    # Optional LS refine step (mirrors saw4.hip)
    num = 0.0
    den = 0.0
    for y in rot128:
        q = max(-7, min(7, round_half_to_even_int(y * inv)))
        num += y * q
        den += q * q
    if den > 0.0 and num > 0.0:
        ref_bits = f32_to_f16_bits(min(max(num / den, 1e-7), 65504.0))
        if ref_bits != 0:
            ref_step = f16_bits_to_f32(ref_bits)
            ref_inv = 1.0 / ref_step
            ref_err = 0.0
            for y in rot128:
                q = max(-7, min(7, round_half_to_even_int(y * ref_inv)))
                diff = y - q * ref_step
                ref_err += diff * diff
            if ref_err < best_err:
                best_bits = ref_bits
                step = ref_step
                inv = ref_inv
    qs = [max(-7, min(7, round_half_to_even_int(y * inv))) for y in rot128]
    packed = bytearray(64)
    for i in range(64):
        lo = qs[2 * i] & 0xF
        hi = qs[2 * i + 1] & 0xF
        assert lo != 0x8 and hi != 0x8
        packed[i] = lo | (hi << 4)
    return bytes(packed), best_bits


def saw4_decode_half_to_rotated(packed: bytes, scale_bits: int) -> list[float]:
    if scale_bits == 0x7C00:
        return [0.0] * 128
    step = f16_bits_to_f32(scale_bits)
    out = [0.0] * 128
    for i in range(64):
        b = packed[i]
        lo = b & 0xF
        hi = (b >> 4) & 0xF
        if lo >= 8:
            lo -= 16
        if hi >= 8:
            hi -= 16
        out[2 * i] = lo * step
        out[2 * i + 1] = hi * step
    return out


# ============================================================================
# 2. Part 1: Constrained Combinatorial State-Machine Model (R1, R2, R6, R7, R8, R10)
# ============================================================================

@dataclass
class SeqKvState:
    max_ctx: int = 256
    hot_slots: int = K_HOT_SLOTS
    # Cold SAW4 planes: per-row (codes[64*2], scales[2]) for 1 kv_head (sufficient to test exact invariants)
    cold_codes: dict[int, tuple[bytes, bytes]] = field(default_factory=dict)
    cold_scales: dict[int, tuple[int, int]] = field(default_factory=dict)
    # Hot ring buffer: slot -> 256-dim H128-rotated FP16 bits (and tag pos for corruption audit!)
    hot_f16: list[list[int]] = field(default_factory=list)
    hot_tag_pos: list[int] = field(default_factory=list)
    # Ground-truth committed rotated vectors for oracle comparison
    truth_rot: dict[int, list[float]] = field(default_factory=dict)
    pos: int = 0
    flushed_blocks: list[int] = field(default_factory=list)
    extra_graph_nodes: int = 0
    idempotent_flush: bool = True

    def __post_init__(self) -> None:
        self.hot_f16 = [[0] * 256 for _ in range(self.hot_slots)]
        self.hot_tag_pos = [-1] * self.hot_slots

    def _flush_block64(self, blk64_start: int) -> None:
        assert blk64_start % 64 == 0
        if not self.idempotent_flush and blk64_start in self.flushed_blocks:
            return  # buggy shortcut: refuses to re-archive overwritten rollback block
        for p in range(blk64_start, blk64_start + 64):
            slot = p & (self.hot_slots - 1)
            f16_row = self.hot_f16[slot]
            rot = [f16_bits_to_f32(b) for b in f16_row]
            c0, s0 = saw4_encode_half_from_rotated(rot[:128])
            c1, s1 = saw4_encode_half_from_rotated(rot[128:])
            self.cold_codes[p] = (c0, c1)
            self.cold_scales[p] = (s0, s1)
        self.flushed_blocks.append(blk64_start)

    def write_hot_and_maybe_flush(self, p: int, raw256: list[float]) -> None:
        if p < 0:
            raise ValueError("HERD_GPU_TRAP: negative target_pos")
        rot = rotate256_fwd(raw256)
        slot = p & (self.hot_slots - 1)
        self.hot_f16[slot] = [f32_to_f16_bits(v) for v in rot]
        self.hot_tag_pos[slot] = p
        # In-kernel blk 16..19 flush on 64-block boundary (0 extra Graph nodes!)
        if (p & 63) == 63:
            self._flush_block64(p - 63)

    def decode_step(self, raw256: list[float]) -> None:
        p = self.pos
        self.write_hot_and_maybe_flush(p, raw256)
        self.truth_rot[p] = rotate256_fwd(raw256)
        self.pos += 1

    def window_step(self, raw_rows: list[list[float]], keep_k: int) -> None:
        assert 1 <= keep_k <= len(raw_rows)
        p0 = self.pos
        # Sequential per-plane inside blk 16..19 (r == 0) prevents cross-blockIdx.y race!
        for t, raw in enumerate(raw_rows):
            self.write_hot_and_maybe_flush(p0 + t, raw)
        for t in range(keep_k):
            self.truth_rot[p0 + t] = rotate256_fwd(raw_rows[t])
        self.pos = p0 + keep_k

    def prefill(self, raw_rows: list[list[float]], sync_hot_tail: bool = True) -> None:
        p0 = self.pos
        n = len(raw_rows)
        end = p0 + n
        cold_end = end & ~63
        # Write full SAW4 for all rows (or [0, cold_end)), and sync hot tail [cold_end, end)
        # Note: if p0 was unaligned (< cold_end), prefill must also ensure [p0 & ~63, p0) reached SAW4!
        if p0 < cold_end and (p0 & 63) != 0:
            # Earlier hot tail [p0 & ~63 .. p0-1] must be flushed along with new rows up to (p0 & ~63) + 63
            for t, raw in enumerate(raw_rows):
                self.write_hot_and_maybe_flush(p0 + t, raw)
                self.truth_rot[p0 + t] = rotate256_fwd(raw)
        else:
            for t, raw in enumerate(raw_rows):
                p = p0 + t
                rot = rotate256_fwd(raw)
                self.truth_rot[p] = rot
                if p < cold_end:
                    c0, s0 = saw4_encode_half_from_rotated(rot[:128])
                    c1, s1 = saw4_encode_half_from_rotated(rot[128:])
                    self.cold_codes[p] = (c0, c1)
                    self.cold_scales[p] = (s0, s1)
                elif sync_hot_tail:
                    slot = p & (self.hot_slots - 1)
                    self.hot_f16[slot] = [f32_to_f16_bits(v) for v in rot]
                    self.hot_tag_pos[slot] = p
        self.pos = end

    def save_archive(self, flush_tail: bool = True) -> dict[int, tuple[tuple[bytes, bytes], tuple[int, int]]]:
        """Serialize SAW4 archive [0, pos): MUST flush hot tail [cold_end, pos) first!"""
        cold_end = self.pos & ~63
        if flush_tail and self.pos > cold_end:
            for p in range(cold_end, self.pos):
                slot = p & (self.hot_slots - 1)
                rot = [f16_bits_to_f32(b) for b in self.hot_f16[slot]]
                c0, s0 = saw4_encode_half_from_rotated(rot[:128])
                c1, s1 = saw4_encode_half_from_rotated(rot[128:])
                self.cold_codes[p] = (c0, c1)
                self.cold_scales[p] = (s0, s1)
        out = {}
        for p in range(self.pos):
            if p not in self.cold_codes:
                out[p] = ((bytes(64), bytes(64)), (0, 0))  # corrupted un-flushed row!
            else:
                out[p] = (self.cold_codes[p], self.cold_scales[p])
        return out

    def load_archive(
        self,
        archive: dict[int, tuple[tuple[bytes, bytes], tuple[int, int]]],
        restore_hot_tail: bool = True,
    ) -> None:
        n = len(archive)
        self.cold_codes.clear()
        self.cold_scales.clear()
        self.hot_f16 = [[0] * 256 for _ in range(self.hot_slots)]
        self.hot_tag_pos = [-1] * self.hot_slots
        cold_end = n & ~63
        for p in range(n):
            (c0, c1), (s0, s1) = archive[p]
            self.cold_codes[p] = (c0, c1)
            self.cold_scales[p] = (s0, s1)
            if restore_hot_tail and p >= cold_end:
                rot = saw4_decode_half_to_rotated(c0, s0) + saw4_decode_half_to_rotated(c1, s1)
                slot = p & (self.hot_slots - 1)
                self.hot_f16[slot] = [f32_to_f16_bits(v) for v in rot]
                self.hot_tag_pos[slot] = p
        self.pos = n

    def read_visible_rotated(self, p: int) -> list[float]:
        """Two-phase reader contract: [0, cold_end) -> SAW4, [cold_end, pos) -> FP16 hot[p & (slots-1)]."""
        assert 0 <= p < self.pos
        cold_end = self.pos & ~63
        if p < cold_end:
            c0, c1 = self.cold_codes[p]
            s0, s1 = self.cold_scales[p]
            return saw4_decode_half_to_rotated(c0, s0) + saw4_decode_half_to_rotated(c1, s1)
        slot = p & (self.hot_slots - 1)
        return [f16_bits_to_f32(b) for b in self.hot_f16[slot]]

    def audit_integrity(self) -> tuple[int, bool, bool]:
        """Return (corrupted_hot_slots, cold_exact_vs_truth_saw4, tail_close_vs_truth)."""
        cold_end = self.pos & ~63
        corrupted = 0
        for p in range(cold_end, self.pos):
            slot = p & (self.hot_slots - 1)
            if self.hot_tag_pos[slot] != p:
                corrupted += 1
        cold_exact = True
        for p in range(cold_end):
            if p not in self.cold_codes:
                cold_exact = False
                break
            truth = self.truth_rot[p]
            # Expected SAW4 from FP16-rounded hot row (or direct truth for prefill)
            exp_rot_f16 = [f16_bits_to_f32(f32_to_f16_bits(v)) for v in truth]
            ec0, es0 = saw4_encode_half_from_rotated(exp_rot_f16[:128])
            ec1, es1 = saw4_encode_half_from_rotated(exp_rot_f16[128:])
            dc0, ds0 = saw4_encode_half_from_rotated(truth[:128])
            dc1, ds1 = saw4_encode_half_from_rotated(truth[128:])
            got = (self.cold_codes[p], self.cold_scales[p])
            if got != ((ec0, ec1), (es0, es1)) and got != ((dc0, dc1), (ds0, ds1)):
                cold_exact = False
                break
        tail_ok = True
        for p in range(cold_end, self.pos):
            got_v = self.read_visible_rotated(p)
            truth = self.truth_rot[p]
            # Tolerate SAW4 quantization error if restored from archive, or FP16 error if hot
            if any(not math.isfinite(x) for x in truth):
                continue
            max_err = max(abs(a - b) for a, b in zip(got_v, truth))
            if max_err > 0.35:  # un-synced zero tail gives > 1.5 error!
                tail_ok = False
                break
        return corrupted, cold_exact, tail_ok


def make_vec(rng: random.Random, scale: float = 1.0) -> list[float]:
    return [rng.gauss(0.0, scale) for _ in range(256)]


def test_combinatorial_state_machine_and_counterexamples() -> None:
    rng = random.Random(20261210)
    # Pre-generate deterministic token streams so every table row is fast & reproducible
    stream = [make_vec(rng, 1.0) for _ in range(260)]
    alt_stream = [make_vec(rng, 1.3) for _ in range(40)]

    # Parameterized table of 16 constrained combinatorial subsets across R1, R2, R6, R7, R8, R10
    # Each entry: (case_name, runner_fn, expected_signature)
    # Compact signature = (final_pos, cold_end, corrupted_hot_slots, cold_exact, tail_ok, extra_nodes)
    cases: list[tuple[str, Callable[[], SeqKvState], tuple[int, int, int, bool, bool, int]]] = []

    def run_decode_n(n: int) -> SeqKvState:
        st = SeqKvState()
        for i in range(n):
            st.decode_step(stream[i])
        return st

    # Subsets 1..5: degenerate / exact boundary / multi-block crossings
    cases.append(("C01_single_token_pos0", lambda: run_decode_n(1), (1, 0, 0, True, True, 0)))
    cases.append(("C02_pre_boundary_63", lambda: run_decode_n(63), (63, 0, 0, True, True, 0)))
    cases.append(("C03_exact_boundary_64", lambda: run_decode_n(64), (64, 64, 0, True, True, 0)))
    cases.append(("C04_post_boundary_65", lambda: run_decode_n(65), (65, 64, 0, True, True, 0)))
    cases.append(("C05_three_blocks_192", lambda: run_decode_n(192), (192, 192, 0, True, True, 0)))

    # Subset 6: THE canonical killer rollback across 64 boundary (pos=60..67 -> keep(2) -> 62 -> retry new tokens)
    def run_rollback_60_67_keep2() -> SeqKvState:
        st = run_decode_n(60)
        st.window_step(stream[60:68], keep_k=2)  # writes 60..67 (triggers flush 0..63!), rolls back to 62
        # Overwrite 62..67 with DIFFERENT tokens -> must overwrite 62..63 and idempotently re-flush 0..63!
        st.window_step(alt_stream[0:6], keep_k=6)
        return st

    cases.append(("C06_win8_cross64_keep2_retry", run_rollback_60_67_keep2, (68, 64, 0, True, True, 0)))

    # Subset 7: Rollback landing exactly ON the 64 boundary (pos=63..70 -> keep(1) -> 64 -> decode 64)
    def run_rollback_exact_64() -> SeqKvState:
        st = run_decode_n(63)
        st.window_step(stream[63:71], keep_k=1)  # commits 63 (flushes 0..63), drops 64..70 -> pos=64
        st.decode_step(alt_stream[10])           # writes 64
        return st

    cases.append(("C07_win8_cross64_keep1_exact64", run_rollback_exact_64, (65, 64, 0, True, True, 0)))

    # Subset 8: Rollback across 128-slot ring wrap-around (pos=124..131 -> keep(3) -> 127 -> decode 127..132)
    def run_rollback_wrap128() -> SeqKvState:
        st = run_decode_n(124)
        st.window_step(stream[124:132], keep_k=3)  # commits 124..126, drops 127..131 (slots 127,0,1,2,3)
        for i in range(6):
            st.decode_step(alt_stream[12 + i])     # 127..132 (flushes 64..127 with NEW 127!)
        return st

    cases.append(("C08_win8_wrap128_keep3_retry", run_rollback_wrap128, (133, 128, 0, True, True, 0)))

    # Subset 9: Repeated rollbacks inside same 64-block before crossing boundary
    def run_double_rollback() -> SeqKvState:
        st = run_decode_n(58)
        st.window_step(stream[58:66], keep_k=2)     # 58..59 committed, 60..65 rejected
        st.window_step(alt_stream[0:8], keep_k=3)   # 60..62 committed, 63..67 rejected
        st.window_step(alt_stream[10:15], keep_k=5) # 63..67 committed (re-flushes 0..63 cleanly!)
        return st

    cases.append(("C09_double_rollback_cross64", run_double_rollback, (68, 64, 0, True, True, 0)))

    # Subsets 10..13: Prefill + Decode interactions (R7)
    def run_prefill_70_decode() -> SeqKvState:
        st = SeqKvState()
        st.prefill(stream[:70])
        st.decode_step(stream[70])
        return st

    cases.append(("C10_prefill70_then_decode", run_prefill_70_decode, (71, 64, 0, True, True, 0)))

    def run_prefill_64_exact_decode() -> SeqKvState:
        st = SeqKvState()
        st.prefill(stream[:64])
        st.decode_step(stream[64])
        return st

    cases.append(("C11_prefill64_exact_then_decode", run_prefill_64_exact_decode, (65, 64, 0, True, True, 0)))

    def run_prefill_50_append_20() -> SeqKvState:
        st = SeqKvState()
        st.prefill(stream[:50])
        st.prefill(stream[50:70])  # crosses 64 boundary from unaligned prefill tail!
        st.decode_step(stream[70])
        return st

    cases.append(("C12_prefill50_plus_prefill20_cross64", run_prefill_50_append_20, (71, 64, 0, True, True, 0)))

    def run_prefill_135_gt_ring() -> SeqKvState:
        st = SeqKvState()
        st.prefill(stream[:135])  # > 128 slots! Tail [128..134] must live in hot[0..6]
        st.decode_step(stream[135])
        return st

    cases.append(("C13_prefill135_gt128_then_decode", run_prefill_135_gt_ring, (136, 128, 0, True, True, 0)))

    # Subsets 14..15: Archive save + load roundtrip (R8)
    def run_save_load_unaligned_70() -> SeqKvState:
        st1 = run_decode_n(70)
        arch = st1.save_archive(flush_tail=True)
        st2 = SeqKvState()
        st2.load_archive(arch, restore_hot_tail=True)
        st2.truth_rot = dict(st1.truth_rot)
        for i in range(70, 130):
            st2.decode_step(stream[i])
        # Update truth_rot for 64..69 which were restored from SAW4 archive before block 64..127 re-flush
        for p in range(64, 70):
            (c0, c1), (s0, s1) = arch[p]
            st2.truth_rot[p] = saw4_decode_half_to_rotated(c0, s0) + saw4_decode_half_to_rotated(c1, s1)
        return st2

    cases.append(("C14_save_load_unaligned70_continue130", run_save_load_unaligned_70, (130, 128, 0, True, True, 0)))

    # Subset 15: Multi-sequence isolation (R6)
    def run_multiseq_isolation() -> SeqKvState:
        seq0 = SeqKvState()
        seq1 = SeqKvState()
        for i in range(70):
            seq0.decode_step(stream[i])
            if i < 15:
                seq1.decode_step(alt_stream[i])
        c1, cold1, tail1 = seq1.audit_integrity()
        assert (seq1.pos, c1, cold1, tail1) == (15, 0, True, True)
        return seq0

    cases.append(("C15_multiseq_isolation", run_multiseq_isolation, (70, 64, 0, True, True, 0)))

    # Subset 16: Non-finite NaN/Inf fail-closed sentinel 0x7c00 on flush (R10)
    def run_nan_fail_closed() -> SeqKvState:
        st = run_decode_n(62)
        bad = list(stream[62])
        bad[5] = float("nan")
        st.decode_step(bad)
        st.decode_step(stream[63])  # triggers flush of 0..63!
        assert st.cold_scales[62][0] == 0x7C00 and st.cold_codes[62][0] == bytes(64), (
            "R10 VIOLATION: NaN half-head must fail closed with 0x7c00 sentinel and zero codes"
        )
        # Negative target_pos trap check
        trapped = False
        try:
            st.write_hot_and_maybe_flush(-1, stream[0])
        except ValueError:
            trapped = True
        assert trapped, "R10 VIOLATION: negative target_pos must trap"
        return st

    cases.append(("C16_nan_fail_closed_and_neg_trap", run_nan_fail_closed, (64, 64, 0, True, True, 0)))

    for name, fn, expected in cases:
        st = fn()
        corrupted, cold_exact, tail_ok = st.audit_integrity()
        sig = (st.pos, st.pos & ~63, corrupted, cold_exact, tail_ok, st.extra_graph_nodes)
        assert sig == expected, f"{name} signature mismatch: got {sig}, expected {expected}"

    # ---- Adversarial Counterexamples (MUST FAIL!) ----
    # Counterexample A: 64-slot ring buffer corrupts [0..3] when window(60..67) rolls back with keep(2)
    st64 = SeqKvState(hot_slots=64)
    for i in range(60):
        st64.decode_step(stream[i])
    # Suppose pos=60..67 runs in window(8), keeps 2 (pos=62), then retries 62..63 -> re-flush 0..63!
    # With 64 slots, writing 64..67 clobbered hot[0..3] (which held pos=0..3!!), so re-flushing 0..63
    # corrupts cold[0..3] with rejected speculative tokens 64..67!
    st64.window_step(stream[60:68], keep_k=2)
    st64.window_step(alt_stream[0:2], keep_k=2)  # reaches 63 -> re-flushes 0..63 using clobbered hot[0..3]!
    _, cold_exact_64, _ = st64.audit_integrity()
    assert not cold_exact_64, (
        "COUNTEREXAMPLE A FAILED: 64-slot buffer MUST corrupt cold[0..3] on cross-64 rollback+re-flush!"
    )

    # Counterexample B: non-idempotent flush skips re-archiving block 0 after rollback -> stale draft in cold[62..63]
    st_noidem = SeqKvState(hot_slots=128, idempotent_flush=False)
    for i in range(60):
        st_noidem.decode_step(stream[i])
    st_noidem.window_step(stream[60:68], keep_k=2)
    st_noidem.window_step(alt_stream[0:4], keep_k=4)
    _, cold_exact_noidem, _ = st_noidem.audit_integrity()
    assert not cold_exact_noidem, (
        "COUNTEREXAMPLE B FAILED: non-idempotent flush MUST leave stale rejected draft in cold[62..63]!"
    )

    # Counterexample C: missing q4store prefill hot-tail sync -> zero tail read on first decode!
    st_nosync = SeqKvState(hot_slots=128)
    st_nosync.prefill(stream[:70], sync_hot_tail=False)
    st_nosync.decode_step(stream[70])
    corrupted_ns, _, tail_ok_ns = st_nosync.audit_integrity()
    assert corrupted_ns > 0 and not tail_ok_ns, (
        "COUNTEREXAMPLE C FAILED: omitting prefill hot-tail sync MUST fail tail integrity!"
    )

    print(f"PASS: Hot-tail 128-slot state-machine combinatorial matrix ({len(cases)} subsets + 3 counterexamples)")


# ============================================================================
# 3. Part 2: Hybrid Attention Numerical Accuracy & Split-K Matrix (R3)
# ============================================================================

def exact_fp32_attention(q_raw: list[float], ks_raw: list[list[float]], vs_raw: list[list[float]], scale: float) -> list[float]:
    dots = [sum(a * b for a, b in zip(q_raw, k)) * scale for k in ks_raw]
    mx = max(dots)
    exps = [math.exp(d - mx) for d in dots]
    denom = sum(exps)
    out = [0.0] * 256
    for w, v in zip(exps, vs_raw):
        p = w / denom
        for d in range(256):
            out[d] += p * v[d]
    return out


def hybrid_splitk_attention(
    q_rot: list[float],
    st_k: SeqKvState,
    st_v: SeqKvState,
    n: int,
    scale: float,
    splits: int,
    *,
    cold_end_override: int | None = None,
    pure_saw4: bool = False,
) -> list[float]:
    """Exact two-phase zero-in-loop-branch Split-K model mirroring ov_saw_regq_scan + ov_saw_skinny_merge."""
    cold_end = n if pure_saw4 else (cold_end_override if cold_end_override is not None else (n & ~63))
    records: list[tuple[float, float, list[float]]] = []
    # Partition [0, n) across splits cleanly (identical coverage across cold & hot phases)
    covered: list[int] = []
    for sp in range(splits):
        begin = (n * sp) // splits
        end = (n * (sp + 1)) // splits
        top = -float("inf")
        s_exp = 0.0
        acc = [0.0] * 256

        # Phase 1: Cold SAW4 loop [begin, min(end, cold_end)) -- ZERO branch inside loop!
        c_hi = min(end, cold_end)
        for idx in range(begin, c_hi):
            covered.append(idx)
            kc0, kc1 = st_k.cold_codes[idx]
            ks0, ks1 = st_k.cold_scales[idx]
            vc0, vc1 = st_v.cold_codes[idx]
            vs0, vs1 = st_v.cold_scales[idx]
            k_rot = saw4_decode_half_to_rotated(kc0, ks0) + saw4_decode_half_to_rotated(kc1, ks1)
            v_rot = saw4_decode_half_to_rotated(vc0, vs0) + saw4_decode_half_to_rotated(vc1, vs1)
            dot = sum(a * b for a, b in zip(q_rot, k_rot)) * scale
            peak = max(top, dot)
            fac = 1.0 if peak == -float("inf") else math.exp(top - peak)
            z = 0.0 if peak == -float("inf") else math.exp(dot - peak)
            s_exp = s_exp * fac + z
            top = peak
            for d in range(256):
                acc[d] = acc[d] * fac + z * v_rot[d]

        # Phase 2: Hot FP16 loop [max(begin, cold_end), end) -- ZERO branch inside loop!
        h_lo = max(begin, cold_end)
        for idx in range(h_lo, end):
            covered.append(idx)
            k_slot = idx & (st_k.hot_slots - 1)
            v_slot = idx & (st_v.hot_slots - 1)
            k_rot = [f16_bits_to_f32(b) for b in st_k.hot_f16[k_slot]]
            v_rot = [f16_bits_to_f32(b) for b in st_v.hot_f16[v_slot]]
            dot = sum(a * b for a, b in zip(q_rot, k_rot)) * scale
            peak = max(top, dot)
            fac = 1.0 if peak == -float("inf") else math.exp(top - peak)
            z = 0.0 if peak == -float("inf") else math.exp(dot - peak)
            s_exp = s_exp * fac + z
            top = peak
            for d in range(256):
                acc[d] = acc[d] * fac + z * v_rot[d]

        records.append((top, s_exp, acc))

    assert sorted(covered) == list(range(n)), f"Split-K partition bug: covered {len(covered)} != {n}"

    # Merge splits (mirrors ov_saw_skinny_merge: softmax combine in H128 domain, ONE inverse H128 at end)
    g_top = max(r[0] for r in records)
    g_sum = 0.0
    g_acc = [0.0] * 256
    for top, s_exp, acc in records:
        if top == -float("inf"):
            continue
        fac = math.exp(top - g_top)
        g_sum += s_exp * fac
        for d in range(256):
            g_acc[d] += acc[d] * fac
    inv_sum = 1.0 / g_sum
    rot_out = [x * inv_sum for x in g_acc]
    return rotate256_inv(rot_out)


def cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / max(na * nb, 1e-12)


def test_hybrid_attention_matrix_and_counterexamples() -> None:
    rng = random.Random(777)
    max_n = 192
    q_raw = make_vec(rng, 1.0)
    q_rot = rotate256_fwd(q_raw)
    ks_raw = [make_vec(rng, 1.0) for _ in range(max_n)]
    vs_raw = [make_vec(rng, 1.0) for _ in range(max_n)]
    scale = 1.0 / math.sqrt(256.0)

    # Full-boundary matrix covering pure hot, exact block boundaries, cold+hot hybrid, and Split-K=1/2/4
    matrix = [
        (1, 1), (17, 1), (32, 2), (63, 2),
        (64, 1), (64, 2), (65, 2), (96, 4),
        (127, 4), (128, 4), (129, 4), (135, 4), (192, 4),
    ]
    st_k = SeqKvState()
    st_v = SeqKvState()
    cur = 0
    for n, splits in matrix:
        while cur < n:
            st_k.decode_step(ks_raw[cur])
            st_v.decode_step(vs_raw[cur])
            cur += 1
        ref = exact_fp32_attention(q_raw, ks_raw[:n], vs_raw[:n], scale)
        out_sp1 = hybrid_splitk_attention(q_rot, st_k, st_v, n, scale, 1)
        out_sp = hybrid_splitk_attention(q_rot, st_k, st_v, n, scale, splits)
        split_diff = max(abs(a - b) for a, b in zip(out_sp1, out_sp))
        assert split_diff < 1e-5, f"Split-K mismatch at n={n} splits={splits}: {split_diff}"

        cos = cosine_sim(ref, out_sp)
        max_abs = max(abs(a - b) for a, b in zip(ref, out_sp))
        if n < 64:
            # Pure FP16 hot tail: near-exact FP16 precision!
            assert cos > 0.9999 and max_abs < 5e-3, f"Pure hot tail n={n} bad precision: cos={cos} max={max_abs}"
        elif (n & 63) == 0:
            # Exact block boundary (cold_end == n): BIT-EXACT against pure SAW4!
            pure = hybrid_splitk_attention(q_rot, st_k, st_v, n, scale, splits, pure_saw4=True)
            bit_diff = max(abs(a - b) for a, b in zip(out_sp, pure))
            assert bit_diff == 0.0, f"Exact boundary n={n} MUST match pure SAW4 bit-exact, got {bit_diff}"
            assert cos > 0.98, f"SAW4 boundary n={n} bad cosine {cos}"
        else:
            # Hybrid cold SAW4 + hot FP16: strictly accurate across cold/hot splice
            assert cos > 0.982, f"Hybrid n={n} bad cosine {cos}"

    # ---- Adversarial Counterexamples (MUST FAIL!) ----
    # Counterexample D: wrong cold_end mask (n & ~31 instead of n & ~63) at n=96 reads un-flushed cold [64..95]!
    st_k96 = SeqKvState()
    st_v96 = SeqKvState()
    for i in range(96):
        st_k96.decode_step(ks_raw[i])
        st_v96.decode_step(vs_raw[i])
    crashed_d = False
    try:
        hybrid_splitk_attention(q_rot, st_k96, st_v96, 96, scale, 2, cold_end_override=(96 & ~31))
    except KeyError:
        crashed_d = True
    assert crashed_d, "COUNTEREXAMPLE D FAILED: wrong cold_end (n & ~31) MUST hit un-flushed cold rows [64..95]!"

    # Counterexample E: storing unrotated FP16 in hot tail breaks H128 basis orthogonality at trailing inv-WHT!
    st_k_bad = SeqKvState()
    st_v_bad = SeqKvState()
    for i in range(17):
        st_k_bad.hot_f16[i] = [f32_to_f16_bits(v) for v in ks_raw[i]]  # BUG: forgot rotate256_fwd!
        st_v_bad.hot_f16[i] = [f32_to_f16_bits(v) for v in vs_raw[i]]
        st_k_bad.pos = i + 1
        st_v_bad.pos = i + 1
    out_bad_basis = hybrid_splitk_attention(q_rot, st_k_bad, st_v_bad, 17, scale, 1)
    ref17 = exact_fp32_attention(q_raw, ks_raw[:17], vs_raw[:17], scale)
    assert cosine_sim(ref17, out_bad_basis) < 0.5, (
        "COUNTEREXAMPLE E FAILED: unrotated hot tail MUST destroy cosine similarity!"
    )

    # Counterexample F: 64-slot wrap bug when pos=64 has a strong attention peak and pos=128 clobbers slot 0!
    ks_spike = [list(v) for v in ks_raw[:135]]
    vs_spike = [list(v) for v in vs_raw[:135]]
    ks_spike[64] = [3.0 * x for x in q_raw]
    vs_spike[64] = [5.0 * x for x in vs_raw[0]]
    ks_spike[128] = [3.0 * x for x in q_raw]
    vs_spike[128] = [-5.0 * x for x in vs_raw[0]]
    st_k_64 = SeqKvState(hot_slots=64)
    st_v_64 = SeqKvState(hot_slots=64)
    for i in range(135):
        st_k_64.decode_step(ks_spike[i])
        st_v_64.decode_step(vs_spike[i])
    # With 64 slots, pos=128..134 clobbered hot[0..6] (which held pos=64..70); reading [64..134] from 64-slot ring
    # reads -vs_spike[64] instead of +vs_spike[64], destroying attention output!
    out_wrong_slot = hybrid_splitk_attention(q_rot, st_k_64, st_v_64, 135, scale, 2, cold_end_override=64)
    ref135 = exact_fp32_attention(q_raw, ks_spike, vs_spike, scale)
    assert cosine_sim(ref135, out_wrong_slot) < 0.50, (
        "COUNTEREXAMPLE F FAILED: wrong 64-slot wrap MUST destroy attention when spike row 64 is clobbered by row 128!"
    )

    print(f"PASS: Hybrid H128-FP16 + SAW4 Split-K attention matrix ({len(matrix)} cases + 3 counterexamples)")


# ============================================================================
# 4. Part 3: Source Contract Audit (R1..R10) + 0-LMEM & Zero-In-Loop-Branch
# ============================================================================

def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def extract_brace_block(src: str, anchor: str) -> str:
    idx = src.find(anchor)
    assert idx != -1, f"Anchor not found: {anchor!r}"
    open_idx = src.find("{", idx)
    assert open_idx != -1, f"Opening brace not found after: {anchor!r}"
    depth = 0
    for i in range(open_idx, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : i + 1]
    raise AssertionError(f"Unclosed brace block for anchor: {anchor!r}")


def assert_zero_local_arrays(body: str, kernel_name: str) -> None:
    """Enforce 0 B/thread LMEM: reject any non-__shared__ local C array declaration inside kernel body."""
    clean = strip_comments(body)
    for line in clean.splitlines():
        s = line.strip()
        if not s or "__shared__" in s or "constexpr" in s or "static " in s or "typedef" in s or "using " in s:
            continue
        if re.match(
            r"^(?:const\s+)?(?:float|double|int|unsigned|uint8_t|uint16_t|uint32_t|int32_t|int8_t|__half|half|uint4|float4|float2)\s+\w+\s*\[[^\]]+\]\s*[;=]",
            s,
        ):
            raise AssertionError(
                f"R4 VIOLATION (0-LMEM): local stack array `{s}` inside `{kernel_name}` risks LMEM spill on mp_21!"
            )


def is_inside_musa_guard(src: str, needle_re: str) -> bool:
    """Track preprocessor #if/#elif/#else/#endif stack to check whether needle_re appears under __MUSA_BUILD__."""
    clean = strip_comments(src)
    stack: list[bool] = []
    rx = re.compile(needle_re)
    for line in clean.splitlines():
        s = line.strip()
        if re.match(r"^#\s*if(?:def|ndef)?\b", s):
            stack.append("__MUSA_BUILD__" in s and not re.match(r"^#\s*ifndef\b", s))
            continue
        if re.match(r"^#\s*elif\b", s):
            if stack:
                stack[-1] = "__MUSA_BUILD__" in s
            continue
        if re.match(r"^#\s*else\b", s):
            if stack:
                stack[-1] = False
            continue
        if re.match(r"^#\s*endif\b", s):
            if stack:
                stack.pop()
            continue
        if any(stack) and rx.search(line):
            return True
    return False


def check_source_contracts(files: dict[str, str]) -> None:
    saw_hpp = files["saw4_gpu.hpp"]
    attn_hpp = files["attention_gpu.hpp"]
    saw_hip = files["saw4.hip"]
    attn_hip = files["attention_overhaul.hip"]
    seams = files["seams_cuda.cpp"]

    saw_hpp_c = strip_comments(saw_hpp)
    attn_hpp_c = strip_comments(attn_hpp)
    saw_hip_c = strip_comments(saw_hip)
    attn_hip_c = strip_comments(attn_hip)
    seams_c = strip_comments(seams)

    # ---- R1 & R2 & R4: saw4_gpu.hpp + saw4.hip hot-tail 128-slot ring + in-kernel 64-block flush ----
    assert re.search(r"hot_k|HotTail|hot_tail", saw_hpp_c), (
        "R1/R2 VIOLATION: saw4_gpu.hpp missing MUSA hot-tail 5-in-1 / flush API declaration (hot_k/hot_v)"
    )
    assert re.search(r"hot_v|HotTail|hot_tail", saw_hpp_c), (
        "R1/R2 VIOLATION: saw4_gpu.hpp missing hot_v in hot-tail API declaration"
    )
    assert re.search(r"q4_prep_5in1\w*\([^;]*(?:hot_k|hot_tail|HotTail)", saw_hpp_c, flags=re.S), (
        "R2 VIOLATION: saw4_gpu.hpp must expose hot-tail parameters on q4_prep_5in1* (0 extra Graph nodes!)"
    )

    # Verify MUSA guard wraps hot-tail declarations in saw4_gpu.hpp
    assert is_inside_musa_guard(saw_hpp, r"q4_prep_5in1\w*\("), (
        "R5 VIOLATION: hot-tail declarations in saw4_gpu.hpp must live inside #if defined(__MUSA_BUILD__)"
    )

    # Locate hot-tail kernel(s) or updated q4_prep_5in1_body in saw4.hip
    hot_kernels = re.findall(
        r"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?(\w*5in1\w*|\w*hot\w*tail\w*|\w*hottail\w*)\s*\(",
        saw_hip,
        flags=re.I,
    )
    assert hot_kernels, "R2 VIOLATION: saw4.hip missing MUSA hot-tail 5-in-1 __global__ kernel"
    # Check 0 B LMEM across every 5-in-1 / hot-tail kernel AND q4_prep_5in1_body
    for kn in sorted(set(hot_kernels)):
        kb = extract_brace_block(saw_hip, f"{kn}(")
        assert_zero_local_arrays(kb, kn)
    prep_body = extract_brace_block(saw_hip, "q4_prep_5in1_body(") if "q4_prep_5in1_body(" in saw_hip else ""
    if prep_body:
        assert_zero_local_arrays(prep_body, "q4_prep_5in1_body")

    # Collect all hot-tail implementation text in saw4.hip (from first hot_k occurrence onwards or across 5in1 region)
    ht_pos = saw_hip_c.find("hot_k")
    assert ht_pos != -1, "R1/R2 VIOLATION: saw4.hip does not implement hot_k/hot_v hot-tail path"
    saw_ht_region = saw_hip_c[max(0, ht_pos - 400) :]

    # R1: MUST index 128-slot ring via & 127 or % 128 (NOT 64-slot & 63 / % 64!)
    assert re.search(r"(?:&\s*127\w*|%\s*128\w*|kHotTailSlots\s*-\s*1|kHotSlots\s*-\s*1)", saw_ht_region), (
        "R1 VIOLATION: saw4.hip hot-tail ring buffer MUST use 128-slot indexing (& 127 / % 128) to prevent window rollback clobber!"
    )
    if prep_body:
        prep_c = strip_comments(prep_body)
        assert re.search(r"(?:&\s*127\w*|%\s*128\w*|kHotTailSlots\s*-\s*1|kHotSlots\s*-\s*1)", prep_c), (
            "R1 VIOLATION: q4_prep_5in1_body MUST itself use 128-slot hot-tail ring indexing!"
        )
    assert not re.search(
        r"(?:hot_[kv]\s*\[[^\]]*|\bslot\s*=\s*[^;]*)(?:&\s*63\b|%\s*64\b)", saw_ht_region
    ), "R1 VIOLATION: saw4.hip uses unsafe 64-slot hot ring indexing (& 63 / % 64)!"

    # R2: Must write H128-rotated FP16 (__float2half / __half_as_ushort) directly to hot buffer,
    # AND flush 64 rows to SAW4 ONLY at 64-block boundary ((p & 63) == 63 or similar) inside blk 16..19!
    assert re.search(r"__float2half|__half_as_ushort", saw_ht_region), (
        "R2/R3 VIOLATION: saw4.hip hot-tail must store H128-rotated vectors as FP16 (uint16_t)"
    )
    assert re.search(r"&\s*63\w*\s*\)\s*==\s*63|%\s*64\w*\s*==\s*63|==\s*63\b", saw_ht_region), (
        "R2 VIOLATION: saw4.hip must trigger 64-row SAW4 archive flush strictly on 64-block boundary ((p & 63) == 63)"
    )
    has_loop_64 = bool(re.search(r"for\s*\([^;]*;\s*\w+\s*<\s*64\b", saw_ht_region))
    has_loop_63_plus_reg = bool(
        re.search(r"for\s*\([^;]*;\s*\w+\s*<\s*63\b", saw_ht_region)
        and re.search(r"saw4_encode_y_256\s*\([^;]*\btarget_pos\b", saw_ht_region)
    )
    assert has_loop_64 or has_loop_63_plus_reg, (
        "R2 VIOLATION: saw4.hip boundary flush must iterate all 64 rows (either <64 loop or <63 + register 64th row) into SAW4"
    )
    # R2 race guard: if window 5-in-1 kernel accepts hot_k/hot_v, blk [N_HEAD..N_HEAD+2*N_KV) MUST serialize
    # rows on r == 0 (like idx block does for idx_raw_ring) so a flush at p=63 cannot race across blockIdx.y CTAs!
    if "q4_prep_5in1_window_musa_kernel(" in saw_hip:
        win_body = strip_comments(extract_brace_block(saw_hip, "q4_prep_5in1_window_musa_kernel("))
        if "hot_k" in win_body:
            has_kv_blk_guard = bool(
                re.search(r"blk\s*>=\s*(?:16|N_HEAD)\b|blk\s*==\s*(?:20|kKvEnd)\b[\s\S]{0,400}hot_k", win_body)
            )
            has_r0_serial = bool(
                re.search(r"if\s*\(\s*r\s*!=\s*0\s*\)\s*return\s*;", win_body)
                and re.search(r"for\s*\([^;]*;\s*\w+\s*<\s*rows\b", win_body)
            )
            assert has_kv_blk_guard and has_r0_serial, (
                "R2 RACE VIOLATION: q4_prep_5in1_window_musa_kernel with hot_k MUST serialize KV blocks "
                "(blk >= 16 or blk >= N_HEAD) on r == 0 across rows to prevent cross-CTA data race when flushing "
                "a completed 64-token block!"
            )
    # R10: Negative target_pos guard + NaN/Inf 0x7c00 sentinel preserved
    assert "HERD_GPU_TRAP()" in saw_hip_c and "0x7c00" in saw_hip_c, (
        "R10 VIOLATION: saw4.hip must retain HERD_GPU_TRAP() and 0x7c00 NaN/Inf fail-closed sentinel"
    )

    # ---- R3: attention_overhaul.hip (+ attention_gpu.hpp) two-phase cold SAW4 + hot FP16 zero-in-loop-branch ----
    assert re.search(r"hot_k|HotTail|hot_tail", attn_hip_c), (
        "R3 VIOLATION: attention_overhaul.hip missing hot_k/hot_v hybrid scan support"
    )
    assert re.search(r"hot_k|HotTail|hot_tail", attn_hpp_c), (
        "R3 VIOLATION: attention_gpu.hpp missing hot_k/hot_v parameter on decode attention entry point"
    )

    # Find the MUSA regq / hybrid scan function body
    scan_anchor = "ov_saw_regq_scan("
    assert scan_anchor in attn_hip, "R3 VIOLATION: ov_saw_regq_scan not found in attention_overhaul.hip"
    scan_body = extract_brace_block(attn_hip, scan_anchor)
    # Also include any dedicated hot-tail helper/kernel if split out
    hot_scan_extra = ""
    for m in re.finditer(r"(?:__device__|__global__)[^\n]*(\w*hot\w*scan\w*|\w*hottail\w*)\s*\(", attn_hip, flags=re.I):
        hot_scan_extra += "\n" + extract_brace_block(attn_hip, f"{m.group(1)}(")
    scan_all = strip_comments(scan_body + "\n" + hot_scan_extra)

    # Must compute exact 64-aligned cold_end = n & ~63 (or (n >> 6) << 6 or n - (n & 63))
    assert re.search(
        r"cold_end\s*=\s*[^;]*(?:&\s*~\s*63\w*|&\s*~?\s*0x3f|>>\s*6\s*\)\s*<<\s*6|-\s*\(\s*\w+\s*&\s*63\w*\s*\)|/\s*64\s*\)\s*\*\s*64)",
        scan_all,
    ), "R3 VIOLATION: attention_overhaul.hip must compute 64-aligned cold_end = n & ~63"
    assert not re.search(r"cold_end\s*=\s*[^;]*&\s*~\s*31\b", scan_all), (
        "R3 VIOLATION: attention_overhaul.hip cold_end uses wrong 32-alignment (~31 instead of ~63)!"
    )

    # Must index hot_k / hot_v with 128-slot mask (& 127 or % 128)
    assert re.search(r"(?:&\s*127\w*|%\s*128\w*)", scan_all), (
        "R3 VIOLATION: attention_overhaul.hip hot-tail reader MUST wrap indices with 128-slot mask (& 127 / % 128)"
    )

    # Must use TWO SEPARATE loops (cold loop + hot loop), NOT an in-loop `if (... < cold_end)` branch!
    assert not re.search(r"if\s*\(\s*(?:p0|p1|kp|vp|idx|pos_i)\s*<\s*cold_end\s*\)", scan_all), (
        "R3 VIOLATION: attention_overhaul.hip has per-key branch `if (idx < cold_end)` inside scan loop; "
        "MUST split into two separate branchless cold [0, cold_end) and hot [cold_end, n) loops!"
    )
    # Verify there are at least two distinct tile/key loops in the hybrid scan
    tile_loops = re.findall(r"for\s*\(\s*int\s+(?:base|idx|h_base|hot_base|hb|p)\s*=", scan_all)
    assert len(tile_loops) >= 2, (
        f"R3 VIOLATION: expected >= 2 separate loops (cold SAW4 loop + hot FP16 loop) in attention_overhaul.hip, found {len(tile_loops)}"
    )

    # ---- R5, R6, R7, R8, R9: seams_cuda.cpp lifecycle, toggle, allocation, prefill, save/load, sparse ----
    # R5: HERD_MUSA_QSA_HOT_TAIL default ON under __MUSA_BUILD__, =0 disables
    m_env = re.search(r'std::getenv\(\s*"HERD_MUSA_QSA_HOT_TAIL"\s*\)[\s\S]{0,220}', seams_c)
    assert m_env, "R5 VIOLATION: seams_cuda.cpp missing HERD_MUSA_QSA_HOT_TAIL environment variable"
    env_snip = m_env.group(0)
    assert re.search(r"!\s*\([^)]*v\[0\]\s*==\s*'0'|v\[0\]\s*!=\s*'0'|std::atoi\([^)]*\)\s*!=\s*0", env_snip), (
        "R5 VIOLATION: HERD_MUSA_QSA_HOT_TAIL must default ON on MUSA (disabled only when explicitly '0')"
    )
    # Check __MUSA_BUILD__ guard wraps HERD_MUSA_QSA_HOT_TAIL
    assert is_inside_musa_guard(seams, r"HERD_MUSA_QSA_HOT_TAIL"), (
        "R5 VIOLATION: HERD_MUSA_QSA_HOT_TAIL path in seams_cuda.cpp must be guarded by #if defined(__MUSA_BUILD__)"
    )

    # R6: 128-slot FP16 allocation per QSA layer per sequence (256 KiB = 128 * 2 * 256 * 2B * 2 planes)
    alloc_body = strip_comments(extract_brace_block(seams, "void q4alloc("))
    assert re.search(r"hot_k|hot_v|hot_tail|HotTail", seams_c), (
        "R6 VIOLATION: seams_cuda.cpp missing per-sequence QSA hot_k/hot_v storage"
    )
    assert re.search(r"128\w*\s*\*", alloc_body) or re.search(r"kHotTailSlots\s*=\s*128|kHotSlots\s*=\s*128", seams_c), (
        "R6 VIOLATION: seams_cuda.cpp must allocate 128 slots per QSA layer per sequence (256 KiB/layer/seq)"
    )
    assert not re.search(r"kHot(?:Tail)?Slots\s*=\s*64\b", seams_c), (
        "R6 VIOLATION: seams_cuda.cpp hot slot count must be 128, NOT 64!"
    )

    # R7: Prefill q4store syncs hot tail [cold_end, pos+n)
    q4store_body = strip_comments(extract_brace_block(seams, "void q4store("))
    assert re.search(r"hot_k|hot_v|hot_tail|sync_hot|fill_hot|store_hot", q4store_body, flags=re.I), (
        "R7 VIOLATION: seams_cuda.cpp::q4store (prefill) MUST sync trailing rows [cold_end, pos+n) into hot_k/hot_v!"
    )

    # R8: Archive q4save flushes hot tail to SAW4 before memcpy; q4load restores hot tail
    q4save_body = strip_comments(extract_brace_block(seams, "void q4save("))
    assert re.search(r"flush\w*hot|hot\w*flush|hot_tail|hot_k", q4save_body, flags=re.I), (
        "R8 VIOLATION: seams_cuda.cpp::q4save MUST flush unarchived hot tail to SAW4 before archive D2H copy!"
    )
    q4load_body = strip_comments(extract_brace_block(seams, "void q4load("))
    assert re.search(r"restore\w*hot|fill\w*hot|load\w*hot|hot_tail|hot_k|dequant\w*hot", q4load_body, flags=re.I), (
        "R8 VIOLATION: seams_cuda.cpp::q4load MUST restore/repopulate hot tail after archive H2D load!"
    )

    # R9: q4attn wires hot_k/hot_v only on safe dense SAW4 path (guarded by !sparse && !hachi_may_run)
    q4attn_body = strip_comments(extract_brace_block(seams, "void q4attn("))
    assert re.search(r"hot_k|hot_tail|q4_prep_5in1\w*hot", q4attn_body, flags=re.I), (
        "R9 VIOLATION: seams_cuda.cpp::q4attn must dispatch hot-tail 5-in-1 and pass hot_k/hot_v to q4apply"
    )
    assert "!sparse" in q4attn_body and "!hachi_may_run" in q4attn_body, (
        "R9 VIOLATION: seams_cuda.cpp::q4attn hot-tail path must remain strictly guarded by !sparse && !hachi_may_run"
    )


# ============================================================================
# 5. Part 4: 8 Adversarial Negative Mutation Self-Checks
# ============================================================================

def _build_minimal_synthetic_green_fixture() -> dict[str, str]:
    """Minimal syntactically faithful fixture used ONLY while real source is still RED."""
    saw_hpp = """
#pragma once
#if defined(__MUSA_BUILD__)
namespace herd::saw4 {
constexpr int kHotTailSlots = 128;
void q4_prep_5in1_musa(const float* qg, const float* kraw, const float* vraw,
                       const float* q_norm, const float* k_norm, float* q_out,
                       void* k_codes, uint16_t* k_scales, void* v_codes, uint16_t* v_scales,
                       const float* idx_kraw, const float* idx_k_norm,
                       float* idx_raw_ring, float* idx_pool, int idx_block,
                       int n_rot, float theta_scale, int64_t pos, int64_t turn0,
                       float eps, const long long* at, void* stream,
                       uint16_t* hot_k = nullptr, uint16_t* hot_v = nullptr);
void q4_hot_tail_flush_to_saw4(const uint16_t* hot_k, const uint16_t* hot_v,
                               void* k_codes, uint16_t* k_scales, void* v_codes, uint16_t* v_scales,
                               int64_t begin_pos, int64_t end_pos, void* stream);
void q4_hot_tail_fill_from_kv(const float* k_rot_or_raw, const float* v_raw,
                              uint16_t* hot_k, uint16_t* hot_v,
                              int64_t pos, int rows, void* stream);
void q4_hot_tail_restore_from_saw4(const void* k_codes, const uint16_t* k_scales,
                                   const void* v_codes, const uint16_t* v_scales,
                                   uint16_t* hot_k, uint16_t* hot_v,
                                   int64_t begin_pos, int64_t end_pos, void* stream);
}
#endif
"""
    attn_hpp = """
#pragma once
namespace herd::turbo3 {
void attend_split_k_decode(const float* query, const int8_t* k_codes,
                           const uint16_t* k_scales, const uint8_t* v_blocks,
                           float* output, int dim, int heads, int kv_heads,
                           int64_t pos, int tokens, bool whole, float scale,
                           void* stream, bool q8_values, float* score,
                           int chunk, int score_stride,
                           const long long* at = nullptr, int max_keys = 0,
                           bool k_turbo4 = false, const uint16_t* v_scales = nullptr,
                           int codec = 0, bool exact_saw = false,
                           const uint16_t* hot_k = nullptr, const uint16_t* hot_v = nullptr);
}
"""
    saw_hip = """
#if defined(__MUSA_BUILD__)
__device__ __forceinline__ void q4_prep_5in1_body(
    uint8_t* k_codes, uint16_t* k_scales, uint16_t* hot_k, uint16_t* hot_v, long long target_pos) {
    if (target_pos < 0) HERD_GPU_TRAP();
    if (hot_k && hot_v) {
        int slot = int(target_pos & 127LL);
        hot_k[slot] = __half_as_ushort(__float2half(0.0f));
        if ((target_pos & 63LL) == 63LL) {
            long long blk0 = target_pos - 63LL;
            for (int r = 0; r < 64; ++r) {
                int s = int((blk0 + r) & 127LL);
                uint16_t v = hot_k[s];
                k_scales[blk0 + r] = v ? 0x3c00 : 0x7c00;
            }
        }
        return;
    }
    k_scales[target_pos] = 0x7c00;
}
__global__ void __launch_bounds__(256, 4)
q4_prep_5in1_musa_kernel(uint8_t* kc, uint16_t* ks, uint16_t* hot_k, uint16_t* hot_v, long long pos) {
    q4_prep_5in1_body(kc, ks, hot_k, hot_v, pos);
}
#endif
"""
    attn_hip = """
#if defined(__MUSA_BUILD__)
template<bool Selected>
__device__ void ov_saw_regq_scan(const uint8_t* kc, const uint16_t* ks,
                                 const uint16_t* hot_k, const uint16_t* hot_v, int n) {
    const int cold_end = (!Selected && hot_k && hot_v) ? (n & ~63) : n;
    for (int base = 0; base < cold_end; base += 32) {
        (void)kc[base];
    }
    if (!Selected && hot_k && hot_v) {
        for (int h_base = cold_end; h_base < n; h_base += 32) {
            int slot = h_base & 127;
            (void)hot_k[slot];
            (void)hot_v[slot];
        }
    }
}
#endif
"""
    seams = """
#if defined(__MUSA_BUILD__)
constexpr int kHotTailSlots = 128;
bool qsa_hot_tail_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_QSA_HOT_TAIL");
        return !(v && v[0] == '0' && v[1] == '\\0');
    }();
    return on;
}
#endif
void q4alloc(Qwen4* e) {
    size_t hot_bytes = 128 * size_t(e->n_kv_) * size_t(e->head_dim_) * sizeof(uint16_t);
    (void)hot_bytes;
}
void q4store(Qwen4* e, Qwen4::Block& b, int64_t pos, int n, bool projected) {
    #if defined(__MUSA_BUILD__)
    if (qsa_hot_tail_enabled()) { q4_hot_tail_fill_from_kv(nullptr, nullptr, b.hot_k, b.hot_v, pos, n, e->st_); }
    #endif
}
void q4attn(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
    if (!sparse && !hachi_may_run) {
        q4_prep_5in1_musa(b.hot_k, b.hot_v);
    }
}
void q4save(Qwen4* e, int64_t first, int64_t n, uint8_t* dst) {
    #if defined(__MUSA_BUILD__)
    if (qsa_hot_tail_enabled()) { q4_hot_tail_flush_to_saw4(b.hot_k, b.hot_v); }
    #endif
}
void q4load(Qwen4* e, const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    #if defined(__MUSA_BUILD__)
    if (qsa_hot_tail_enabled()) { q4_hot_tail_restore_from_saw4(b.hot_k, b.hot_v); }
    #endif
}
"""
    return {
        "saw4_gpu.hpp": saw_hpp,
        "attention_gpu.hpp": attn_hpp,
        "saw4.hip": saw_hip,
        "attention_overhaul.hip": attn_hip,
        "seams_cuda.cpp": seams,
    }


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
            "M1_slots_64_instead_of_128",
            "saw4.hip",
            lambda s: re.sub(r"&\s*127\w*|%\s*128\w*", "& 63", s),
        ),
        (
            "M2_missing_boundary_flush_64",
            "saw4.hip",
            lambda s: re.sub(r"for\s*\([^;]*;\s*\w+\s*<\s*(?:64|63)\b", "for (int r = 0; r < 0", s),
        ),
        (
            "M3_lmem_local_array_in_hottail_kernel",
            "saw4.hip",
            lambda s: re.sub(
                r"(__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?\w*5in1\w*\s*\([^)]*\)\s*\{)",
                r"\1\n    float spilled_lmem_arr[16];\n",
                s,
                count=1,
                flags=re.I,
            ),
        ),
        (
            "M4_wrong_cold_end_mask_31",
            "attention_overhaul.hip",
            lambda s: re.sub(
                r"(cold_end\s*=\s*[^;]*)(?:&\s*~\s*63\w*|&\s*~?\s*0x3f|>>\s*6\s*\)\s*<<\s*6|-\s*\(\s*\w+\s*&\s*63\w*\s*\)|/\s*64\s*\)\s*\*\s*64)",
                r"\1& ~31",
                s,
            ),
        ),
        (
            "M5_in_loop_branch_cold_end",
            "attention_overhaul.hip",
            lambda s: re.sub(
                r"(cold_end\s*=[\s\S]*?for\s*\(\s*int\s+base\s*=[^\{]*\{)",
                r"\1\n    if (idx < cold_end) { (void)kc[0]; }\n",
                s,
                count=1,
            ),
        ),
        (
            "M6_missing_q4save_hot_flush",
            "seams_cuda.cpp",
            lambda s: s.replace(
                extract_brace_block(s, "void q4save("),
                re.sub(r"[^\n]*(?:flush\w*hot|hot\w*flush|hot_tail|hot_k)[^\n]*", "", extract_brace_block(s, "void q4save("), flags=re.I),
            ),
        ),
        (
            "M7_missing_q4store_hot_sync",
            "seams_cuda.cpp",
            lambda s: s.replace(
                extract_brace_block(s, "void q4store("),
                re.sub(r"[^\n]*(?:hot_k|hot_v|hot_tail|sync_hot|fill_hot|store_hot)[^\n]*", "", extract_brace_block(s, "void q4store("), flags=re.I),
            ),
        ),
        (
            "M8_env_toggle_defaults_off",
            "seams_cuda.cpp",
            lambda s: re.sub(
                r'(std::getenv\(\s*"HERD_MUSA_QSA_HOT_TAIL"\s*\);[^\n]*\n[^\n]*)',
                r'const char* v = std::getenv("HERD_MUSA_QSA_HOT_TAIL");\nreturn v && v[0] == \'1\';\n',
                s,
                count=1,
            ),
        ),
    ]

    for mname, fname, mutator in mutations:
        mutated = dict(good)
        mutated[fname] = mutator(good[fname])
        assert mutated[fname] != good[fname], f"Mutation `{mname}` was a no-op on {fname}!"
        caught = False
        try:
            check_source_contracts(mutated)
        except AssertionError:
            caught = True
        assert caught, f"ADVERSARIAL MUTATION `{mname}` on {fname} WAS NOT CAUGHT!"

    target_desc = "real repo tree" if using_real else "synthetic GREEN fixture (real tree currently RED)"
    print(f"PASS: All {len(mutations)} adversarial negative mutations caught loudly ({target_desc})")


def main() -> int:
    test_combinatorial_state_machine_and_counterexamples()
    test_hybrid_attention_matrix_and_counterexamples()
    files = {
        "saw4_gpu.hpp": SAW4_HPP.read_text(encoding="utf-8"),
        "attention_gpu.hpp": ATTN_HPP.read_text(encoding="utf-8"),
        "saw4.hip": SAW4_HIP.read_text(encoding="utf-8"),
        "attention_overhaul.hip": ATTN_HIP.read_text(encoding="utf-8"),
        "seams_cuda.cpp": SEAMS_CUDA.read_text(encoding="utf-8"),
    }
    test_adversarial_mutation_self_checks(files)
    check_source_contracts(files)
    print("PASS: Wave K Slice 3 (QSA 128-slot H128-FP16 Hot-Tail Dual-Speed KV) ALL CHECKS GREEN!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
