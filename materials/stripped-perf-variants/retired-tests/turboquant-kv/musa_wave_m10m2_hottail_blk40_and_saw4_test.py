#!/usr/bin/env python3
"""Wave M10-K + Wave M10-M2 Adversarial TDD RED QA Suite.

Target contracts (ordered requirements N=7: R1..R7):
  R1: seams_cuda.cpp::q4_hot_tail_init excludes MTP draft layer blk.40
      (il >= e->n_layer_ or loop bound min(blocks_.size(), n_layer_)),
      ensuring layer_to_qsa[40] == -1 and q4_hot_tail_ptrs(e, 40, ...) == false.
  R2: seams_cuda.cpp::q4_hot_tail_sync_all_layers NEVER early-returns on kHotTailSync,
      flushes on both kHotTailHotAhead and kHotTailSync (keeping kHotTailHotAhead
      identifier for legacy m2 S09 fence), restores on kHotTailColdAhead;
      seams_cuda.cpp::q4save flushes when state != kHotTailColdAhead (HotAhead or Sync).
  R3: seams_cuda.cpp::q4rows passes q_rotated=true (14th arg) to q4apply inside
      dense_rows > 0 -> if (any_sparse) (preventing H128^2 = I double-rotation),
      and symmetrically does NOT pass q_rotated=true in the dense_rows == 0 fallback.
  R4: seams_cuda.cpp::copy_seq guards TCO tail-recursion bypass of GPU1 Dobby hook
      with thread_local reentrancy depth + exception-safe RAII guard, walking e->next_
      chain at top-level exit (when from != to) for q4_hot_tail_copy_seq + trim_step_graphs.
  R5: saw4.hip::q4_prep_5in1_body inside if ((target_pos & 63) == 63):
      (R5.1) caches cur_bad = sm.s_bad[sub] BEFORE the i-loop (s_bad clobber guard);
      (R5.2) narrows hot_plane read loop to i < 63 (never reading back hot_plane[target_pos&127]);
      (R5.3) encodes row 63 (target_pos) directly via saw4_encode_y_256 using register hbits
             with FP16 roundtrip (__half2float(__ushort_as_half(hbits)));
      (R5.4) reduces FP16 overflow (!isfinite(y63) / (hbits & 0x7c00u) == 0x7c00u) into
             bad_flag across lanes so |y| > 65504.0f maintains 0-ULP parity with
             saw4_encode_hot_row_256 (which checks !isfinite(y) post-FP16 load).
  R6: seams.cpp::musa_sym_pp_step3 & musa_sym_pp_step4 stop unconditional top-level
      herd_q4_hot_tail_prepare_batch poisoning while preserving legacy m2 S04 ordering:
      - step3: fallback calls prepare_batch (lexically before first sym_pp_launch_stage0);
        fast path n == 1 and Plan A split sub-groups with m0 == 1 or m1 == 1 call
        herd_q4_hot_tail_prepare_single on BOTH e0 and e1; multi-row (m >= 2) calls prepare_batch.
      - step4: fallback calls prepare_batch (lexically before first sym_pp_window_stage0);
        fast path entering sym_pp_window_stage0/1 calls herd_q4_hot_tail_prepare_single
        on BOTH e0 and e1 (never poisoning single-seq window replay to kHotTailColdAhead).
  R7: Algorithm G / Constrained Combinatorial Testing (CCT) behavioral state-machine
      Oracle, >= 8 quantitative falsifying counterexample witnesses, closed-loop Meta-QA
      (2 heterogeneous legal C++ Goldens with 0% FP + 25 targeted single-point mutants
      with 100% exact Rule-ID kill), and Live Repo static contract audit.
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
import re
import struct
import sys
import unittest
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CUDA_PATH = REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp"
SAW4_HIP_PATH = REPO_ROOT / "features" / "turboquant-kv" / "src" / "saw4.hip"
SEAMS_CPP_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"


# =============================================================================
# Part 1: Pure-Python Numerical Primitives (IEEE-754 FP16, H128 WHT, SAW4)
# =============================================================================

K_HOT_TAIL_BLOCK = 64
K_HOT_TAIL_SLOTS = 128
K_SAW_GROUP_DIM = 128
K_INV_SQRT_128 = 1.0 / math.sqrt(128.0)
K_RMS_STEP_MULT = 0.4493

# Deterministic +/-1 diagonal signs matching H128 involution:
# H = D2 * WHT128 * D1; since WHT128 is symmetric orthogonal (W^2 = I) and D1=D2=D,
# (D * W * D)^2 = D * W * D^2 * W * D = D * W^2 * D = D^2 = I.
SIGN_D = [1.0 if ((i * 2654435761 >> 17) & 1) == 0 else -1.0 for i in range(128)]


def f32_to_f16_bits(val: float) -> int:
    """Round float32 to IEEE-754 binary16 uint16 (matches __float2half_rn)."""
    if math.isnan(val):
        return 0x7E00
    if math.isinf(val):
        return 0x7C00 if val > 0 else 0xFC00
    if val > 65504.0:
        return 0x7C00
    if val < -65504.0:
        return 0xFC00
    return struct.unpack("<H", struct.pack("<e", val))[0]


def f16_bits_to_f32(bits: int) -> float:
    """Decode IEEE-754 binary16 uint16 to float (matches __half2float)."""
    return float(struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0])


def wht128_signed(vec: Sequence[float]) -> List[float]:
    """Exact 128-point signed Walsh-Hadamard transform (strict involution H^2 = I)."""
    assert len(vec) == 128
    x = [vec[i] * SIGN_D[i] for i in range(128)]
    h = 1
    while h < 128:
        nxt = [0.0] * 128
        for i in range(128):
            peer = x[i ^ h]
            nxt[i] = (peer - x[i]) if (i & h) else (x[i] + peer)
        x = nxt
        h <<= 1
    return [x[i] * (K_INV_SQRT_128 * SIGN_D[i]) for i in range(128)]


def dot128(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def quantize_s4(y: float, step: float) -> int:
    if step <= 0.0 or not math.isfinite(y):
        return 0
    q = int(math.floor(y / step + 0.5)) if y >= 0.0 else -int(math.floor(-y / step + 0.5))
    return max(-8, min(7, q))


def saw4_encode_y_128(ys: Sequence[float], bad_flag: int) -> Tuple[int, Tuple[int, ...]]:
    """Faithful 128-lane mirror of saw4.hip::saw4_encode_y_256 for one sub-group."""
    assert len(ys) == 128
    vals = [0.0] * 128 if bad_flag != 0 else list(ys)
    peak = max(abs(v) for v in vals)
    rms = math.sqrt(sum(v * v for v in vals) / 128.0)

    cands: List[int] = []
    for lane in range(4):
        if peak != 0.0:
            if lane == 0:
                cand = peak / 7.0
            elif lane == 1:
                cand = peak * (0.85 / 7.0)
            elif lane == 2:
                cand = peak * (0.72 / 7.0)
            else:
                cand = K_RMS_STEP_MULT * rms
            clamped = min(cand, 65504.0) if math.isfinite(cand) else 65504.0
            bits = f32_to_f16_bits(clamped)
            if (not math.isfinite(cand)) or bits >= 0x7C00:
                bits = 0x7BFF
            elif bits == 0:
                bits = 0x0001
            cands.append(bits)
        else:
            cands.append(0x3C00)

    if peak == 0.0:
        best_bits = 0x3C00
    else:
        best_bits = cands[0]
        best_err = float("inf")
        for c in range(4):
            stored = f16_bits_to_f32(cands[c])
            err = 0.0
            for v in vals:
                qi = quantize_s4(v, stored)
                diff = v - qi * stored
                err += diff * diff
            if c == 0 or err < best_err:
                best_err = err
                best_bits = cands[c]

    if bad_flag != 0:
        return 0x7C00, tuple(0 for _ in range(128))
    stored = f16_bits_to_f32(best_bits)
    codes = tuple(quantize_s4(v, stored) & 0xF for v in vals)
    return best_bits, codes


def saw4_encode_hot_row_128(
    hot_bits: Sequence[int], s_bad_shared: List[int]
) -> Tuple[int, Tuple[int, ...]]:
    """Faithful mirror of saw4.hip::saw4_encode_hot_row_256 (clobbers s_bad_shared[0])."""
    assert len(hot_bits) == 128
    s_bad_shared[0] = 0
    ys = [f16_bits_to_f32(b) for b in hot_bits]
    for y in ys:
        if not math.isfinite(y):
            s_bad_shared[0] = 1
    return saw4_encode_y_128(ys, s_bad_shared[0])


def simulate_q4_prep_5in1_archive_block(
    rows_64_fp32: Sequence[Sequence[float]],
    target_pos: int,
    stale_slot_bits: Optional[Sequence[int]] = None,
    *,
    fault_loop_64_restrict_alias: bool = False,
    fault_drop_cur_bad_save: bool = False,
    fault_missing_fp16_overflow_bad: bool = False,
) -> Dict[int, Tuple[int, Tuple[int, ...]]]:
    """Simulate q4_prep_5in1_body hot_tail archive at (target_pos & 63) == 63."""
    assert len(rows_64_fp32) == 64
    assert (target_pos & 63) == 63
    blk_start = target_pos - 63
    hot_ring: Dict[int, List[int]] = {}
    if stale_slot_bits is not None:
        hot_ring[target_pos & 127] = list(stale_slot_bits)

    # Prior 63 steps (i = 0..62) wrote FP16 into hot_plane ring slots
    for i in range(63):
        p = blk_start + i
        row = rows_64_fp32[i]
        bad = any(not math.isfinite(v) for v in row)
        bits = [0x7C00 if bad else f32_to_f16_bits(v) for v in row]
        hot_ring[p & 127] = bits

    # Step 63 (target_pos): compute s_bad[sub] from FP32 row, compute register hbits
    row63 = rows_64_fp32[63]
    s_bad_shared = [1 if any(not math.isfinite(v) for v in row63) else 0]
    cur_bad_fp32 = s_bad_shared[0]
    hbits63 = [0x7C00 if cur_bad_fp32 else f32_to_f16_bits(v) for v in row63]
    # Write to hot_plane[target_pos & 127] — under __restrict__ const read-back alias,
    # a broken read-back may observe stale_slot_bits instead of hbits63.
    stale_copy = list(hot_ring.get(target_pos & 127, [0] * 128))
    hot_ring[target_pos & 127] = list(hbits63)

    archived: Dict[int, Tuple[int, Tuple[int, ...]]] = {}
    if fault_loop_64_restrict_alias:
        # Broken loop i = 0..63 reading hot_plane through const __restrict__
        for i in range(64):
            p = blk_start + i
            read_bits = stale_copy if i == 63 else hot_ring[p & 127]
            archived[p] = saw4_encode_hot_row_128(read_bits, s_bad_shared)
        return archived

    # Fixed path: loop i = 0..62 reads prior 63 rows (which clobbers s_bad_shared[0]!)
    for i in range(63):
        p = blk_start + i
        archived[p] = saw4_encode_hot_row_128(hot_ring[p & 127], s_bad_shared)

    # Row 63 directly from register hbits63
    if fault_drop_cur_bad_save:
        # Bug: reads s_bad_shared[0] AFTER loop (clobbered by row 62!)
        bad63 = s_bad_shared[0]
        y63 = [0.0 if bad63 else f16_bits_to_f32(b) for b in hbits63]
        archived[target_pos] = saw4_encode_y_128(y63, bad63)
    elif fault_missing_fp16_overflow_bad:
        # Bug: only uses FP32 cur_bad, never folds FP16 overflow (hbits==0x7c00/0xfc00)
        bad63 = cur_bad_fp32
        y63 = [0.0 if bad63 else f16_bits_to_f32(b) for b in hbits63]
        archived[target_pos] = saw4_encode_y_128(y63, bad63)
    else:
        # Full 0-ULP contract: fold FP16 roundtrip non-finiteness into bad_flag
        y63 = [0.0 if cur_bad_fp32 else f16_bits_to_f32(b) for b in hbits63]
        bad63 = 1 if (cur_bad_fp32 != 0 or any(not math.isfinite(v) for v in y63)) else 0
        archived[target_pos] = saw4_encode_y_128(y63, bad63)
    return archived


# =============================================================================
# Part 2: Dual-GPU Multi-Sequence Hot-Tail & Pipeline Behavioral State Machine
# =============================================================================

HOT_SYNC = 0
HOT_AHEAD = 1
COLD_AHEAD = 2

STATE_NAMES = {HOT_SYNC: "SYNC", HOT_AHEAD: "HOT_AHEAD", COLD_AHEAD: "COLD_AHEAD"}


@dataclasses.dataclass
class SimFaults:
    """Single-point fault injection switches mapping 1-to-1 to R1..R6 defects."""
    r1_include_blk40: bool = False
    r2_sync_early_return_on_sync: bool = False
    r2_sync_inner_only_hot_ahead: bool = False
    r2_q4save_only_hot_ahead: bool = False
    r3_sparse_double_rotate: bool = False
    r3_dense0_skip_rotate: bool = False
    r4_copy_seq_tco_skip_gpu1: bool = False
    r4_copy_seq_no_depth_guard: bool = False
    r4_copy_seq_no_raii_on_exc: bool = False
    r5_restrict_alias_loop64: bool = False
    r5_drop_cur_bad_save: bool = False
    r5_missing_fp16_overflow_bad: bool = False
    r6_step3_unconditional_prepare_batch: bool = False
    r6_step3_planA_skip_m1_single: bool = False
    r6_step3_skip_e1_single: bool = False
    r6_step4_unconditional_prepare_batch: bool = False
    r6_step4_skip_fastpath_single: bool = False


class GpuEngineSim:
    """Single GPU stage (GPU0: L0..21 main; GPU1: L22..39 main + L40 draft blk.40)."""

    def __init__(
        self,
        dev: int,
        main_layers: Sequence[int],
        has_draft_blk40: bool,
        n_layer: int,
        n_seqs: int,
        faults: SimFaults,
    ) -> None:
        self.dev = dev
        self.n_layer = n_layer
        self.layers = list(main_layers) + ([n_layer] if has_draft_blk40 else [])
        self.faults = faults
        self.bound = 0
        self.pos = 0
        self.seq_pos = [0] * n_seqs
        self.next_engine: Optional[GpuEngineSim] = None
        self.step_graphs_trimmed = 0
        self.hot_copy_count = 0

        # R1: q4_hot_tail_init decides which layers join hot_tail
        self.layer_to_qsa: Dict[int, int] = {}
        idx = 0
        for il in self.layers:
            if (not faults.r1_include_blk40) and il >= self.n_layer:
                self.layer_to_qsa[il] = -1
            else:
                self.layer_to_qsa[il] = idx
                idx += 1

        # Per-layer, per-seq hot_tail 128-slot ring and cold SAW4 KV store (row_pos -> value tag)
        self.hot_kv: Dict[Tuple[int, int], Dict[int, int]] = {
            (il, s): {} for il in self.layers if self.layer_to_qsa[il] >= 0 for s in range(n_seqs)
        }
        self.cold_kv: Dict[Tuple[int, int], Dict[int, int]] = {
            (il, s): {} for il in self.layers for s in range(n_seqs)
        }
        self.seq_state: List[int] = [HOT_SYNC] * n_seqs
        self.sealed_bank: List[bool] = [False] * n_seqs

    def has_hot_tail_layer(self, il: int) -> bool:
        return self.layer_to_qsa.get(il, -1) >= 0

    def hold(self, seq: int) -> None:
        if seq == self.bound:
            return
        self.seq_pos[self.bound] = self.pos
        self.bound = seq
        self.pos = self.seq_pos[seq]

    def resolve_pos(self, seq: int, pos: int = -1) -> int:
        if pos >= 0:
            return pos
        return self.pos if seq == self.bound else self.seq_pos[seq]

    def set_pos(self, seq: int, new_pos: int) -> None:
        if seq == self.bound:
            self.pos = new_pos
        self.seq_pos[seq] = new_pos

    def flush_hot_to_cold(self, seq: int, cur_pos: int) -> None:
        tail_len = cur_pos & (K_HOT_TAIL_BLOCK - 1)
        if tail_len == 0:
            return
        base = cur_pos - tail_len
        for il in self.layers:
            if not self.has_hot_tail_layer(il):
                continue
            hot = self.hot_kv[(il, seq)]
            cold = self.cold_kv[(il, seq)]
            for p in range(base, cur_pos):
                cold[p] = hot.get(p & 127, 0)

    def restore_cold_to_hot(self, seq: int, cur_pos: int) -> None:
        tail_len = cur_pos & (K_HOT_TAIL_BLOCK - 1)
        if tail_len == 0:
            return
        base = cur_pos - tail_len
        for il in self.layers:
            if not self.has_hot_tail_layer(il):
                continue
            hot = self.hot_kv[(il, seq)]
            cold = self.cold_kv[(il, seq)]
            for p in range(base, cur_pos):
                hot[p & 127] = cold.get(p, 0)

    def write_hot_single_step(self, seq: int, pos: int, token_tag: int, layers: Optional[Sequence[int]] = None) -> None:
        """Graph-replay or eager single-seq write: writes hot_tail (archives at mod 64 == 63) or cold if no hot_tail."""
        target_layers = self.layers if layers is None else layers
        for il in target_layers:
            val = (il + 1) * 100000 + seq * 10000 + pos * 10 + token_tag
            if self.has_hot_tail_layer(il):
                hot = self.hot_kv[(il, seq)]
                hot[pos & 127] = val
                if (pos & 63) == 63:
                    cold = self.cold_kv[(il, seq)]
                    for p in range(pos - 63, pos + 1):
                        cold[p] = hot.get(p & 127, 0)
            else:
                self.cold_kv[(il, seq)][pos] = val

    def write_cold_batch_step(self, seq: int, pos: int, token_tag: int) -> None:
        """Batch q4rows path writes directly to cold SAW4 KV."""
        for il in self.layers:
            if il >= self.n_layer:
                continue
            val = (il + 1) * 100000 + seq * 10000 + pos * 10 + token_tag
            self.cold_kv[(il, seq)][pos] = val

    def read_single_step_tail(self, seq: int, cur_pos: int, il: int) -> List[int]:
        """Single-seq hot_tail reader reads cold [0..blk_end) + hot_tail [blk_end..cur_pos)."""
        blk_end = cur_pos & ~(K_HOT_TAIL_BLOCK - 1)
        cold = self.cold_kv[(il, seq)]
        if not self.has_hot_tail_layer(il):
            return [cold.get(p, 0) for p in range(cur_pos)]
        hot = self.hot_kv[(il, seq)]
        out = [cold.get(p, 0) for p in range(blk_end)]
        for p in range(blk_end, cur_pos):
            out.append(hot.get(p & 127, 0))
        return out

    def read_cold_all(self, seq: int, cur_pos: int, il: int) -> List[int]:
        cold = self.cold_kv[(il, seq)]
        return [cold.get(p, 0) for p in range(cur_pos)]


class DualGpuHotTailSim:
    """Dual-GPU MTT S80 PP=2 (e0: L0..21, e1: L22..39 + blk.40) state-machine oracle."""

    def __init__(self, n_seqs: int = 4, faults: Optional[SimFaults] = None) -> None:
        self.faults = faults or SimFaults()
        self.n_layer = 40
        # Small representative layer set: GPU0 owns L3 (main QSA), GPU1 owns L23 (main QSA) + L40 (draft blk.40)
        self.e0 = GpuEngineSim(0, [3], False, self.n_layer, n_seqs, self.faults)
        self.e1 = GpuEngineSim(1, [23], True, self.n_layer, n_seqs, self.faults)
        self.e0.next_engine = self.e1
        self.copy_seq_depth = 0
        self.prepare_single_log: List[Tuple[int, int]] = []
        self.prepare_batch_log: List[Tuple[int, ...]] = []
        # Ground-truth KV oracle: (il, seq, pos) -> exact expected tag
        self.expected_kv: Dict[Tuple[int, int, int], int] = {}

    def _record_expected(self, seq: int, pos: int, token_tag: int, include_draft: bool = False) -> None:
        for il in (3, 23):
            self.expected_kv[(il, seq, pos)] = (il + 1) * 100000 + seq * 10000 + pos * 10 + token_tag
        if include_draft:
            self.expected_kv[(40, seq, pos)] = 41 * 100000 + seq * 10000 + pos * 10 + token_tag

    def prepare_single(self, eng: GpuEngineSim, seq: int, pos: int = -1) -> None:
        self.prepare_single_log.append((eng.dev, seq))
        st = eng.seq_state[seq]
        if st == COLD_AHEAD:
            cur_pos = eng.resolve_pos(seq, pos)
            eng.restore_cold_to_hot(seq, cur_pos)
        eng.seq_state[seq] = HOT_AHEAD

    def prepare_batch(self, root: GpuEngineSim, seqs: Sequence[int]) -> None:
        self.prepare_batch_log.append(tuple(seqs))
        cur: Optional[GpuEngineSim] = root
        while cur is not None:
            for s in seqs:
                st = cur.seq_state[s]
                if st != COLD_AHEAD:
                    cur_pos = cur.resolve_pos(s, -1)
                    cur.flush_hot_to_cold(s, cur_pos)
                cur.seq_state[s] = COLD_AHEAD
            cur = cur.next_engine

    def mark_hot_ahead(self, root: GpuEngineSim, seq: int) -> None:
        cur: Optional[GpuEngineSim] = root
        while cur is not None:
            preserve_cold = (cur is not root)
            if not (preserve_cold and cur.seq_state[seq] == COLD_AHEAD):
                cur.seq_state[seq] = HOT_AHEAD
            cur = cur.next_engine

    def sync_all_layers(self, eng: GpuEngineSim, seq: int, pos: int = -1) -> None:
        st = eng.seq_state[seq]
        if self.faults.r2_sync_early_return_on_sync and st == HOT_SYNC:
            return
        cur_pos = eng.resolve_pos(seq, pos)
        if cur_pos > 0 and (cur_pos & (K_HOT_TAIL_BLOCK - 1)) != 0:
            if self.faults.r2_sync_inner_only_hot_ahead:
                if st == HOT_AHEAD:
                    eng.flush_hot_to_cold(seq, cur_pos)
                elif st == COLD_AHEAD:
                    eng.restore_cold_to_hot(seq, cur_pos)
            else:
                if st in (HOT_AHEAD, HOT_SYNC):
                    eng.flush_hot_to_cold(seq, cur_pos)
                elif st == COLD_AHEAD:
                    eng.restore_cold_to_hot(seq, cur_pos)
        eng.seq_state[seq] = HOT_SYNC

    def q4save(self, eng: GpuEngineSim, seq: int, first: int, n: int) -> Dict[int, List[int]]:
        eng.hold(seq)
        st = eng.seq_state[seq]
        should_flush = (st == HOT_AHEAD) if self.faults.r2_q4save_only_hot_ahead else (st != COLD_AHEAD)
        if should_flush:
            end = first + n
            tail_start = max(first, end & ~(K_HOT_TAIL_BLOCK - 1))
            if tail_start < end:
                for il in eng.layers:
                    if not eng.has_hot_tail_layer(il):
                        continue
                    hot = eng.hot_kv[(il, seq)]
                    cold = eng.cold_kv[(il, seq)]
                    for p in range(tail_start, end):
                        cold[p] = hot.get(p & 127, 0)
        return {il: [eng.cold_kv[(il, seq)].get(p, 0) for p in range(first, first + n)] for il in eng.layers}

    def graph_replay_single_step(self, seq: int, token_tag: int, advance_draft_blk40: bool = False) -> None:
        """Simulate MUSA Graph Replay advancing hot_tail WITHOUT host q4attn re-entry."""
        p = self.e0.resolve_pos(seq, -1)
        assert p == self.e1.resolve_pos(seq, -1)
        self.e0.write_hot_single_step(seq, p, token_tag, layers=[3])
        e1_layers = [23, 40] if advance_draft_blk40 else [23]
        self.e1.write_hot_single_step(seq, p, token_tag, layers=e1_layers)
        self.e0.set_pos(seq, p + 1)
        self.e1.set_pos(seq, p + 1)
        self._record_expected(seq, p, token_tag, include_draft=advance_draft_blk40)
        # Note: if blk.40 was included in hot_tail and host runs draft rollback/sync,
        # draft rows [blk_start..pos) are lost on cold reads unless blk.40 is excluded!

    def draft_step_blk40_only(self, seq: int, pos: int, token_tag: int) -> None:
        """Simulate blk.40 draft head advancing and reading back cold KV (e.g., draft verify)."""
        self.e1.write_hot_single_step(seq, pos, token_tag, layers=[40])
        self.expected_kv[(40, seq, pos)] = 41 * 100000 + seq * 10000 + pos * 10 + token_tag
        # When blk.40 shares GPU1's seq_state, draft rollback/sync can reset GPU1 state to SYNC!
        if self.faults.r1_include_blk40 and self.e1.seq_state[seq] == HOT_AHEAD:
            self.e1.seq_state[seq] = HOT_SYNC

    def copy_seq(
        self,
        e: GpuEngineSim,
        src: int,
        dst: int,
        *,
        tco_build: bool = True,
        inject_exception: bool = False,
    ) -> None:
        """Model Wave M10-K Engine::copy_seq Dobby hook (TCO & non-TCO + RAII exception safety)."""
        is_top = (self.copy_seq_depth == 0) or self.faults.r4_copy_seq_no_depth_guard
        self.copy_seq_depth += 1
        try:
            # Native Engine::copy_seq copies cold KV & pos on e, then tail-recurses to next_
            if inject_exception:
                raise RuntimeError("simulated original_copy_seq failure")
            self._native_copy_one(e, src, dst)
            if e.next_engine is not None:
                if tco_build:
                    # TCO jumps directly into native body, bypassing Dobby hook on e1!
                    self._native_copy_one(e.next_engine, src, dst)
                else:
                    # Non-TCO re-enters Dobby hook on e1
                    self.copy_seq(e.next_engine, src, dst, tco_build=False)
            if self.faults.r4_copy_seq_no_raii_on_exc:
                self.copy_seq_depth -= 1
        finally:
            if not self.faults.r4_copy_seq_no_raii_on_exc:
                self.copy_seq_depth -= 1

        if (not is_top) or src == dst:
            return

        # Walk e->next_ chain unless r4_copy_seq_tco_skip_gpu1 fault is active
        chain = [e] if self.faults.r4_copy_seq_tco_skip_gpu1 else self._chain(e)
        for cur in chain:
            cur.hot_copy_count += 1
            for il in cur.layers:
                if cur.has_hot_tail_layer(il):
                    cur.hot_kv[(il, dst)] = dict(cur.hot_kv[(il, src)])
            cur.seq_state[dst] = cur.seq_state[src]
            if cur.sealed_bank[dst]:
                cur.sealed_bank[dst] = False
                cur.step_graphs_trimmed += 1

        # Update oracle ground truth for dst
        p_src = self.e0.resolve_pos(src, -1)
        for il in (3, 23, 40):
            for p in range(p_src):
                if (il, src, p) in self.expected_kv:
                    self.expected_kv[(il, dst, p)] = self.expected_kv[(il, src, p)]

    def _native_copy_one(self, eng: GpuEngineSim, src: int, dst: int) -> None:
        p = eng.resolve_pos(src, -1)
        eng.set_pos(dst, p)
        for il in eng.layers:
            eng.cold_kv[(il, dst)] = dict(eng.cold_kv[(il, src)])

    @staticmethod
    def _chain(root: GpuEngineSim) -> List[GpuEngineSim]:
        out: List[GpuEngineSim] = []
        cur: Optional[GpuEngineSim] = root
        while cur is not None:
            out.append(cur)
            cur = cur.next_engine
        return out

    def _prep_group(self, group_seqs: Sequence[int], *, skip_m1_single: bool = False) -> None:
        m = len(group_seqs)
        if m == 1 and not skip_m1_single:
            self.prepare_single(self.e0, group_seqs[0], -1)
            if not self.faults.r6_step3_skip_e1_single:
                self.prepare_single(self.e1, group_seqs[0], -1)
        else:
            self.prepare_batch(self.e0, group_seqs)

    def _run_stage_group(self, group_seqs: Sequence[int], token_tag: int) -> None:
        m = len(group_seqs)
        for s in group_seqs:
            p = self.e0.resolve_pos(s, -1)
            if m == 1:
                # Single-seq stage0/1 graph replay uses hot_tail directly!
                self.e0.write_hot_single_step(s, p, token_tag, layers=[3])
                self.e1.write_hot_single_step(s, p, token_tag, layers=[23])
                self.mark_hot_ahead(self.e0, s)
                self.mark_hot_ahead(self.e1, s)
            else:
                self.e0.write_cold_batch_step(s, p, token_tag)
                self.e1.write_cold_batch_step(s, p, token_tag)
            self.e0.set_pos(s, p + 1)
            self.e1.set_pos(s, p + 1)
            self._record_expected(s, p, token_tag, include_draft=False)

    def musa_sym_pp_step3(
        self, seqs: Sequence[int], token_tag: int, *, ep2: bool = False, fallback: bool = False
    ) -> None:
        n = len(seqs)
        if self.faults.r6_step3_unconditional_prepare_batch:
            self.prepare_batch(self.e0, seqs)
        if fallback:
            if not self.faults.r6_step3_unconditional_prepare_batch:
                self.prepare_batch(self.e0, seqs)
            for s in seqs:
                p = self.e0.resolve_pos(s, -1)
                self.e0.write_cold_batch_step(s, p, token_tag)
                self.e1.write_cold_batch_step(s, p, token_tag)
                self.e0.set_pos(s, p + 1)
                self.e1.set_pos(s, p + 1)
                self._record_expected(s, p, token_tag)
            return

        if n == 1 or ep2:
            if not self.faults.r6_step3_unconditional_prepare_batch:
                self._prep_group(seqs, skip_m1_single=False)
            self._run_stage_group(seqs, token_tag)
            return

        m0 = n // 2
        g0 = list(seqs[:m0])
        g1 = list(seqs[m0:])
        if not self.faults.r6_step3_unconditional_prepare_batch:
            self._prep_group(g0, skip_m1_single=self.faults.r6_step3_planA_skip_m1_single)
            self._prep_group(g1, skip_m1_single=self.faults.r6_step3_planA_skip_m1_single)
        self._run_stage_group(g0, token_tag)
        self._run_stage_group(g1, token_tag)

    def musa_sym_pp_step4(
        self, seqs: Sequence[int], token_tag: int, *, win_len: int = 2, fallback: bool = False
    ) -> None:
        if self.faults.r6_step4_unconditional_prepare_batch:
            self.prepare_batch(self.e0, seqs)
        if fallback:
            if not self.faults.r6_step4_unconditional_prepare_batch:
                self.prepare_batch(self.e0, seqs)
            for s in seqs:
                for step_i in range(win_len):
                    p = self.e0.resolve_pos(s, -1)
                    self.e0.write_cold_batch_step(s, p, token_tag + step_i)
                    self.e1.write_cold_batch_step(s, p, token_tag + step_i)
                    self.e0.set_pos(s, p + 1)
                    self.e1.set_pos(s, p + 1)
                    self._record_expected(s, p, token_tag + step_i)
            return

        # Fast path: per-seq single-sequence window replay (sym_pp_window_stage0/1)
        for s in seqs:
            if (not self.faults.r6_step4_unconditional_prepare_batch) and (
                not self.faults.r6_step4_skip_fastpath_single
            ):
                self.prepare_single(self.e0, s, -1)
                self.prepare_single(self.e1, s, -1)
            for step_i in range(win_len):
                p = self.e0.resolve_pos(s, -1)
                self.e0.write_hot_single_step(s, p, token_tag + step_i, layers=[3])
                self.e1.write_hot_single_step(s, p, token_tag + step_i, layers=[23])
                self.e0.set_pos(s, p + 1)
                self.e1.set_pos(s, p + 1)
                self._record_expected(s, p, token_tag + step_i)
            # Window stage exit marks HOT_AHEAD (note: preserve_cold on e1 if e1 was COLD_AHEAD!)
            self.mark_hot_ahead(self.e0, s)
            self.mark_hot_ahead(self.e1, s)

    def simulate_q4rows_attention_dot(
        self,
        q_raw: Sequence[float],
        k_raw: Sequence[float],
        *,
        dense_rows: int,
        any_sparse: bool,
    ) -> Tuple[float, float]:
        """Return (expected_dot, actual_dot) for sparse row in q4rows (H128 invariance check)."""
        k_rot = wht128_signed(k_raw)
        q_expected = wht128_signed(q_raw)
        expected_dot = dot128(q_expected, k_rot)

        if dense_rows > 0:
            # dense_rows > 0 pre-rotates ALL n queries via rotate_query_h128
            q_buf = wht128_signed(q_raw)
            if any_sparse:
                # q4apply(..., q_rotated)
                q_rotated_arg = not self.faults.r3_sparse_double_rotate
                q_used = q_buf if q_rotated_arg else wht128_signed(q_buf)
                return expected_dot, dot128(q_used, k_rot)
            return expected_dot, dot128(q_buf, k_rot)

        # dense_rows == 0 fallback: rotate_query_h128 was NOT called beforehand
        q_rotated_arg = self.faults.r3_dense0_skip_rotate
        q_used = list(q_raw) if q_rotated_arg else wht128_signed(q_raw)
        return expected_dot, dot128(q_used, k_rot)


# =============================================================================
# Part 3: Lexical-Safe C++ Static Contract Auditor (R1..R6)
# =============================================================================

def strip_comments_and_strings(src: str) -> str:
    """Replace C/C++ comments and string/char literals with spaces, preserving newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if c == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            continue
        if c in ('"', "'"):
            quote = c
            out.append(quote)
            i += 1
            while i < n:
                ch = src[i]
                if ch == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if ch == quote:
                    out.append(quote)
                    i += 1
                    break
                out.append("\n" if ch == "\n" else " ")
                i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def find_matching_delim(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        ch = text[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_function_body(clean_src: str, func_name: str) -> Optional[str]:
    """Extract the balanced {...} body of a C/C++/HIP function definition named func_name."""
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(clean_src):
        # Reject member calls like obj.func( or ptr->func(
        prefix = clean_src[max(0, m.start() - 32) : m.start()].rstrip()
        if prefix.endswith(".") or prefix.endswith("->") or prefix.endswith("::"):
            if not re.search(r"\b(?:void|bool|int|size_t|float|auto)\s+[\w:]+$", prefix):
                continue
        # Reject call-sites inside expressions (preceded by =, (, ,, return, !, &, |, ?, :, ;)
        # Require a plausible return-type token or qualifier right before func_name
        line_start = clean_src.rfind("\n", 0, m.start()) + 1
        before = clean_src[line_start : m.start()].strip()
        if not before:
            continue
        if re.search(r"(?:return|else|if|while|for|[=(,!?:+\-*/&|<>])$", before):
            continue
        lparen = m.end() - 1
        rparen = find_matching_delim(clean_src, lparen, "(", ")")
        if rparen < 0:
            continue
        tail = clean_src[rparen + 1 :]
        m_brace = re.match(r"[\s\w:()]*\{", tail)
        if not m_brace:
            continue
        # Must not hit ';' before '{'
        between = tail[: m_brace.end() - 1]
        if ";" in between:
            continue
        lbrace = rparen + 1 + m_brace.end() - 1
        rbrace = find_matching_delim(clean_src, lbrace, "{", "}")
        if rbrace < 0:
            continue
        return clean_src[lbrace + 1 : rbrace]
    return None


def iter_calls(clean_body: str, callee_name: str) -> List[Tuple[int, int, str]]:
    """Return list of (start, end, raw_args_inside_parens) for all calls to callee_name."""
    pat = re.compile(rf"\b{re.escape(callee_name)}\s*\(")
    res: List[Tuple[int, int, str]] = []
    for m in pat.finditer(clean_body):
        lp = m.end() - 1
        rp = find_matching_delim(clean_body, lp, "(", ")")
        if rp < 0:
            continue
        res.append((m.start(), rp + 1, clean_body[lp + 1 : rp]))
    return res


def split_top_level_args(arg_text: str) -> List[str]:
    args: List[str] = []
    depth_p = depth_b = depth_s = 0
    start = 0
    for i, ch in enumerate(arg_text):
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p = max(0, depth_p - 1)
        elif ch == "{":
            depth_b += 1
        elif ch == "}":
            depth_b = max(0, depth_b - 1)
        elif ch == "[":
            depth_s += 1
        elif ch == "]":
            depth_s = max(0, depth_s - 1)
        elif ch == "," and depth_p == 0 and depth_b == 0 and depth_s == 0:
            args.append(arg_text[start:i].strip())
            start = i + 1
    tail = arg_text[start:].strip()
    if tail or args:
        args.append(tail)
    return args


def extract_block_after_regex(clean_body: str, pattern: str) -> Optional[Tuple[int, int, str]]:
    """Find pattern followed by '{' and return (match_start, rbrace+1, block_inner)."""
    m = re.search(pattern, clean_body, flags=re.DOTALL)
    if not m:
        return None
    lbrace = clean_body.find("{", m.end() - 1)
    if lbrace < 0:
        return None
    rbrace = find_matching_delim(clean_body, lbrace, "{", "}")
    if rbrace < 0:
        return None
    return m.start(), rbrace + 1, clean_body[lbrace + 1 : rbrace]


def _audit_r1(cuda_clean: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    body = extract_function_body(cuda_clean, "q4_hot_tail_init")
    if body is None:
        return [("R1", "q4_hot_tail_init function body not found")]

    # Locate the loop populating l2q / n_qsa
    for_m = re.search(r"\bfor\s*\(([^;]*);([^;]*);([^)]*)\)\s*\{", body)
    if not for_m:
        return [("R1", "q4_hot_tail_init layer loop not found")]
    lbrace = for_m.end() - 1
    rbrace = find_matching_delim(body, lbrace, "{", "}")
    loop_cond = for_m.group(2)
    loop_body = body[lbrace + 1 : rbrace]
    before_loop = body[: for_m.start()]

    # Detect dangerous off-by-one guards explicitly
    if re.search(r"\bil\s*>\s*e->n_layer_\b", loop_body) and not re.search(
        r"\bil\s*>=\s*e->n_layer_\b", loop_body
    ):
        errs.append(("R1", "q4_hot_tail_init uses off-by-one `il > e->n_layer_` (still includes blk.40!)"))
        return errs
    if re.search(r"\bil\s*<=\s*e->n_layer_\b", loop_cond):
        errs.append(("R1", "q4_hot_tail_init loop uses off-by-one `il <= e->n_layer_` (still includes blk.40!)"))
        return errs

    # Style A: loop body skips il >= e->n_layer_ (or e->n_layer_ <= il) via continue/break.
    # Use balanced paren matching so nested calls like e->runs(il) or size_t(il) never truncate!
    body_skips = False
    for m_if in re.finditer(r"\bif\s*\(", loop_body):
        lp = m_if.end() - 1
        rp = find_matching_delim(loop_body, lp, "(", ")")
        if rp < 0:
            continue
        cond_txt = loop_body[lp + 1 : rp]
        after_if = loop_body[rp + 1 :].lstrip()
        if re.search(r"\bil\s*>=\s*e->n_layer_|\be->n_layer_\s*<=\s*il\b", cond_txt) and re.match(
            r"(?:\{\s*)?(?:continue|break)\s*;", after_if
        ):
            body_skips = True
            break
    # Style B: loop header bounds il strictly below e->n_layer_ (directly or via min(..., e->n_layer_) var)
    cond_direct = bool(re.search(r"\bil\s*<\s*(?:std::)?min\s*(?:<[^>]+>)?\s*\([^;]*\be->n_layer_\b", loop_cond)) or bool(
        re.search(r"\bil\s*<\s*e->n_layer_\b", loop_cond)
    )
    cond_via_var = False
    m_var = re.search(r"\bil\s*<\s*(\w+)\b", loop_cond)
    if m_var:
        vname = m_var.group(1)
        if re.search(
            rf"\b{re.escape(vname)}\s*=\s*[^;]*(?:std::)?min\s*(?:<[^>]+>)?\s*\([^;]*\be->n_layer_\b",
            before_loop,
        ):
            cond_via_var = True

    if not (body_skips or cond_direct or cond_via_var):
        errs.append(
            ("R1", "q4_hot_tail_init does not exclude draft layer blk.40 (il >= e->n_layer_)")
        )
    if not re.search(r"\bn_qsa\s*\+\+|\+\+\s*n_qsa\b", loop_body):
        errs.append(("R1", "q4_hot_tail_init layer loop missing n_qsa counter increment"))
    return errs


def _audit_r2(cuda_clean: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    # R2a: q4_hot_tail_sync_all_layers
    sync_body = extract_function_body(cuda_clean, "q4_hot_tail_sync_all_layers")
    if sync_body is None:
        errs.append(("R2", "q4_hot_tail_sync_all_layers function body not found"))
    else:
        if re.search(r"\bif\s*\(\s*\w+\s*==\s*kHotTailSync\s*\)\s*return\s*;", sync_body):
            errs.append(
                ("R2", "q4_hot_tail_sync_all_layers still early-returns on kHotTailSync (drops Graph Replay tail)")
            )
        if not re.search(r"\bkHotTailHotAhead\b", sync_body):
            errs.append(
                ("R2", "q4_hot_tail_sync_all_layers must retain kHotTailHotAhead identifier (legacy m2 S09 fence)")
            )
        if "q4_flush_hot_tail_layer" not in sync_body:
            errs.append(("R2", "q4_hot_tail_sync_all_layers missing q4_flush_hot_tail_layer call"))
        else:
            # Verify flush is gated to cover BOTH kHotTailHotAhead and kHotTailSync
            flush_covers_both = bool(
                re.search(
                    r"\bif\s*\([^)]*(?:"
                    r"kHotTailHotAhead\s*\|\|\s*[^)]*kHotTailSync|"
                    r"kHotTailSync\s*\|\|\s*[^)]*kHotTailHotAhead|"
                    r"!=\s*kHotTailColdAhead"
                    r")[^)]*\)[^{;]*q4_flush_hot_tail_layer\s*\(",
                    sync_body,
                    flags=re.DOTALL,
                )
            ) or bool(
                re.search(
                    r"\bif\s*\([^)]*(?:"
                    r"kHotTailHotAhead\s*\|\|\s*[^)]*kHotTailSync|"
                    r"kHotTailSync\s*\|\|\s*[^)]*kHotTailHotAhead|"
                    r"!=\s*kHotTailColdAhead"
                    r")[^)]*\)\s*\{[^}]*q4_flush_hot_tail_layer\s*\(",
                    sync_body,
                    flags=re.DOTALL,
                )
            )
            if not flush_covers_both:
                errs.append(
                    ("R2", "q4_hot_tail_sync_all_layers flush guard does not cover BOTH kHotTailHotAhead and kHotTailSync")
                )
        if not re.search(
            r"kHotTailColdAhead[^;{]*[^{;]*q4_restore_hot_tail_layer\s*\(|"
            r"kHotTailColdAhead[^{]*\{[^}]*q4_restore_hot_tail_layer\s*\(",
            sync_body,
            flags=re.DOTALL,
        ):
            errs.append(("R2", "q4_hot_tail_sync_all_layers missing kHotTailColdAhead -> q4_restore_hot_tail_layer"))

    # R2b: q4save
    save_body = extract_function_body(cuda_clean, "q4save")
    if save_body is None:
        errs.append(("R2", "q4save function body not found"))
    else:
        if "saw4_flush_hot_range_musa" not in save_body:
            errs.append(("R2", "q4save missing saw4_flush_hot_range_musa flush call"))
        # Check q4_hot_tail_get_state predicate allows both HotAhead and Sync
        # Use iter_calls so nested calls like e->bound() never truncate regex!
        get_st_calls = iter_calls(save_body, "q4_hot_tail_get_state")
        direct_not_cold = any(
            bool(re.match(r"\s*!=\s*kHotTailColdAhead\b", save_body[end:]))
            for _, end, _ in get_st_calls
        )
        save_allows_sync = direct_not_cold or bool(
            re.search(
                r"(?:kHotTailHotAhead\s*\|\|\s*[^)]*kHotTailSync|kHotTailSync\s*\|\|\s*[^)]*kHotTailHotAhead)",
                save_body,
            )
        ) or bool(
            get_st_calls and re.search(r"\b\w+\s*!=\s*kHotTailColdAhead\b", save_body)
        )
        if not save_allows_sync:
            errs.append(("R2", "q4save only flushes kHotTailHotAhead (skips kHotTailSync after Graph Replay)"))
        if not re.search(r"\btail_start\s*<\s*end\b", save_body):
            errs.append(("R2", "q4save missing `tail_start < end` boundary guard"))
    return errs


def _audit_r3(cuda_clean: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    body = extract_function_body(cuda_clean, "q4rows")
    if body is None:
        return [("R3", "q4rows function body not found")]

    # Locate the if (any_sparse) { ... } block inside dense_rows > 0 (after rotate_query_h128)
    rot_idx = body.find("rotate_query_h128")
    if rot_idx < 0:
        return [("R3", "q4rows missing rotate_query_h128 anchor")]

    any_sparse_blk = extract_block_after_regex(body[rot_idx:], r"\bif\s*\(\s*any_sparse\s*\)\s*\{")
    if any_sparse_blk is None:
        return [("R3", "q4rows missing `if (any_sparse)` block after rotate_query_h128")]
    as_start_rel, as_end_rel, as_inner = any_sparse_blk
    as_abs_end = rot_idx + as_end_rel

    sparse_calls = iter_calls(as_inner, "q4apply")
    if not sparse_calls:
        errs.append(("R3", "q4rows `if (any_sparse)` block missing q4apply call"))
    else:
        for _, _, raw_args in sparse_calls:
            args = split_top_level_args(raw_args)
            if len(args) < 14 or args[13].strip() != "true":
                errs.append(
                    (
                        "R3",
                        f"q4rows mixed dense+sparse `if (any_sparse)` q4apply must pass 14th arg q_rotated=true "
                        f"(got {len(args)} args, arg14={(args[13] if len(args) >= 14 else None)!r})",
                    )
                )

    # Symmetric fence: trailing dense_rows == 0 fallback after the dense_rows > 0 `return;`
    ret_idx = body.find("return;", as_abs_end)
    if ret_idx < 0:
        errs.append(("R3", "q4rows missing `return;` separating dense_rows>0 and dense_rows==0 paths"))
        return errs
    fallback_tail = body[ret_idx + len("return;") :]
    fb_calls = iter_calls(fallback_tail, "q4apply")
    if not fb_calls:
        errs.append(("R3", "q4rows dense_rows==0 fallback path missing q4apply call"))
    else:
        for _, _, raw_args in fb_calls:
            args = split_top_level_args(raw_args)
            if len(args) >= 14 and args[13].strip() == "true":
                errs.append(
                    (
                        "R3",
                        "q4rows dense_rows==0 fallback q4apply MUST NOT pass q_rotated=true "
                        "(rotate_query_h128 was NOT pre-called on this path!)",
                    )
                )
    return errs


def _audit_r4(cuda_clean: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    body = extract_function_body(cuda_clean, "copy_seq")
    if body is None:
        return [("R4", "copy_seq function body not found")]

    if not re.search(r"\bthread_local\s+int\s+\w+", body):
        errs.append(("R4", "copy_seq missing thread_local reentrancy depth counter"))
    # Exception-safe RAII guard (struct with destructor decrementing depth)
    if not re.search(r"\bstruct\s+\w+\s*\{[^}]*~\w+\s*\(\s*\)\s*\{[^}]*(?:--\w+|\w+--|\w+\s*-=\s*1)", body, flags=re.DOTALL):
        errs.append(("R4", "copy_seq missing exception-safe RAII destructor guard for reentrancy depth"))
    # Guard against from == to self-copy
    if not (
        re.search(r"\bfrom\s*==\s*to\b", body)
        or re.search(r"\bfrom\s*!=\s*to\b", body)
    ):
        errs.append(("R4", "copy_seq missing `from == to` / `from != to` self-copy guard"))
    # Walk e->next_ chain to counter GCC/Clang -O3 TCO skipping GPU1 Dobby hook
    has_next_walk = bool(
        re.search(r"\b(?:for|while)\s*\([^)]*->next_\.get\s*\(\s*\)", body)
        or re.search(r"=\s*\w+->next_\.get\s*\(\s*\)", body)
    )
    if not has_next_walk:
        errs.append(("R4", "copy_seq does not walk `e->next_` chain (vulnerable to -O3 TCO GPU1 bypass)"))
    if not re.search(r"\bq4_hot_tail_copy_seq\s*\(\s*(?!e\s*,)\w+\s*,\s*from\s*,\s*to\s*\)", body):
        errs.append(("R4", "copy_seq does not invoke q4_hot_tail_copy_seq(cur, from, to) across next_ chain"))
    if "trim_step_graphs" not in body:
        errs.append(("R4", "copy_seq missing trim_step_graphs invalidation across chain"))
    return errs


def _audit_r5(saw4_clean: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    body = extract_function_body(saw4_clean, "q4_prep_5in1_body")
    if body is None:
        return [("R5", "q4_prep_5in1_body function body not found in saw4.hip")]

    hot_blk = extract_block_after_regex(body, r"\bif\s*\(\s*hot_k\s*&&\s*hot_v\s*\)\s*\{")
    if hot_blk is None:
        return [("R5", "q4_prep_5in1_body missing `if (hot_k && hot_v)` hot-tail block")]
    _, _, hot_inner = hot_blk

    arch_blk = extract_block_after_regex(
        hot_inner, r"\bif\s*\(\s*\(\s*target_pos\s*&\s*63\s*\)\s*==\s*63\s*\)\s*\{"
    )
    if arch_blk is None:
        return [("R5", "q4_prep_5in1_body missing `if ((target_pos & 63) == 63)` archive block")]
    arch_start, _, arch_inner = arch_blk
    before_arch = hot_inner[:arch_start]

    # Locate the archive for-loop inside if ((target_pos & 63) == 63)
    for_m = re.search(r"\bfor\s*\(([^;]*);([^;]*);([^)]*)\)\s*\{", arch_inner)
    if not for_m:
        return [("R5", "q4_prep_5in1_body archive block missing for-loop")]
    loop_lbrace = for_m.end() - 1
    loop_rbrace = find_matching_delim(arch_inner, loop_lbrace, "{", "}")
    loop_cond = for_m.group(2)
    before_loop = before_arch + "\n" + arch_inner[: for_m.start()]
    after_loop = arch_inner[loop_rbrace + 1 :]

    # R5.1: cur_bad cached in local int variable BEFORE the loop (since saw4_encode_hot_row_256 clobbers sm.s_bad)
    cur_bad_m = re.search(r"\b(?:const\s+)?int\s+(\w+)\s*=\s*sm\.s_bad\s*\[\s*sub\s*\]\s*;", before_loop)
    if not cur_bad_m:
        errs.append(
            ("R5", "R5.1: must cache `const int cur_bad = sm.s_bad[sub]` BEFORE the i-loop (s_bad clobber guard)")
        )
        cur_bad_var = None
    else:
        cur_bad_var = cur_bad_m.group(1)

    # R5.2: loop strictly bounded to 63 prior rows (i < 63 or i <= 62), never i < 64 / kHotTailBlock
    loop_is_63 = bool(re.search(r"\b\w+\s*<\s*63\b|\b\w+\s*<=\s*62\b", loop_cond)) and not bool(
        re.search(r"\b64\b|\bkHotTailBlock\b|<=\s*63\b", loop_cond)
    )
    if not loop_is_63:
        errs.append(
            ("R5", f"R5.2: archive loop must iterate strictly over 0..62 (got condition `{loop_cond.strip()}`)")
        )
    if "saw4_encode_hot_row_256" in after_loop or re.search(r"\bhot_plane\s*\[", after_loop):
        errs.append(
            ("R5", "R5.2: post-loop row 63 archive must NOT read back through `hot_plane[...]` (__restrict__ alias)")
        )

    # R5.3: after loop encodes row 63 directly via saw4_encode_y_256 using FP16-roundtripped register hbits
    enc_calls = iter_calls(after_loop, "saw4_encode_y_256")
    if not enc_calls:
        errs.append(("R5", "R5.3: missing direct saw4_encode_y_256 call for row 63 after i < 63 loop"))
        return errs

    _, _, raw_args = enc_calls[0]
    args = split_top_level_args(raw_args)
    if len(args) < 7:
        errs.append(("R5", f"R5.3: saw4_encode_y_256 has too few arguments ({len(args)})"))
        return errs
    y_arg, bad_arg, pos_arg = args[0], args[1], args[6]

    if not re.search(r"\btarget_pos\b|\bblk_start\s*\+\s*63\b", pos_arg):
        errs.append(("R5", f"R5.3: saw4_encode_y_256 row index must be target_pos/blk_start+63 (got `{pos_arg}`)"))

    # FP16 roundtrip check on y_arg (either inline or assigned variable in after_loop / before_loop)
    fp16_rt_pat = r"__half2float\s*\(\s*__ushort_as_half\s*\(\s*\w+\s*\)\s*\)"
    y_has_fp16_rt = bool(re.search(fp16_rt_pat, y_arg)) or bool(
        re.match(r"^\w+$", y_arg)
        and re.search(rf"\b{re.escape(y_arg)}\s*=[^;]*{fp16_rt_pat}", after_loop + "\n" + before_loop)
    )
    if not y_has_fp16_rt:
        errs.append(
            ("R5", "R5.3: row 63 y must use register FP16 roundtrip `__half2float(__ushort_as_half(hbits))`")
        )

    # Check bad_arg does NOT read un-restored clobbered sm.s_bad[sub]
    s_bad_restored_after_loop = bool(
        cur_bad_var
        and re.search(rf"\bsm\.s_bad\s*\[\s*\w+\s*\]\s*=\s*{re.escape(cur_bad_var)}\b", after_loop)
    )
    if re.search(r"\bsm\.s_bad\s*\[\s*sub\s*\]", bad_arg) and not s_bad_restored_after_loop:
        errs.append(
            ("R5", "R5.1/R5.3: saw4_encode_y_256 passes clobbered sm.s_bad[sub] instead of saved cur_bad!")
        )

    # R5.4: FP16 overflow (!isfinite(y63) or (hbits & 0x7c00u) == 0x7c00u) folded into bad_flag across lanes
    # Style A: after loop, reset sm.s_bad from cur_bad + atomicOr(&sm.s_bad[sub], 1) on !isfinite(y63) / hbits Inf
    # Style B: before cur_bad capture (after hbits = __float2half_rn(y)), atomicOr(&sm.s_bad[sub], 1) on hbits Inf + __syncthreads()
    fp16_overflow_after = bool(
        s_bad_restored_after_loop
        and re.search(
            r"(?:!isfinite\s*\([^)]*\)|\(\s*\w+\s*&\s*0x7c00u?\s*\)\s*==\s*0x7c00u?)[^;]*atomicOr\s*\(\s*&\s*sm\.s_bad\s*\[\s*sub\s*\]\s*,\s*1\s*\)",
            after_loop,
            flags=re.DOTALL,
        )
    )
    fp16_overflow_before = False
    if cur_bad_m:
        pre_cur_bad = before_loop[: cur_bad_m.start()]
        if "__float2half_rn" in pre_cur_bad and re.search(
            r"(?:\(\s*\w+\s*&\s*0x7c00u?\s*\)\s*==\s*0x7c00u?|!isfinite\s*\(\s*__half2float)[^;]*atomicOr\s*\(\s*&\s*sm\.s_bad\s*\[\s*sub\s*\]\s*,\s*1\s*\)",
            pre_cur_bad,
            flags=re.DOTALL,
        ):
            fp16_overflow_before = True

    if not (fp16_overflow_after or fp16_overflow_before):
        errs.append(
            (
                "R5",
                "R5.4: FP16 overflow (`|y| > 65504.0f` -> hbits 0x7c00/0xfc00) is NOT folded into bad_flag "
                "across lanes before saw4_encode_y_256 (breaks 0-ULP parity with saw4_encode_hot_row_256!)",
            )
        )
    return errs


def _has_top_level_unconditional_prepare_batch(func_body: str, first_guard_pat: str) -> bool:
    """Detect unconditional prepare_batch before the first fallback/guard `if (...)`."""
    m_guard = re.search(first_guard_pat, func_body)
    prefix = func_body[: m_guard.start()] if m_guard else func_body
    # Allow a helper lambda definition like `auto fallback = [&]() { ... prepare_batch ... };`
    # Strip lambda bodies before checking top-level execution!
    stripped_prefix = re.sub(
        r"\bauto\s+\w+\s*=\s*\[[^\]]*\]\s*(?:\([^)]*\))?\s*\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}\s*;",
        "",
        prefix,
        flags=re.DOTALL,
    )
    return bool(re.search(r"\bherd_q4_hot_tail_prepare_batch\s*\(", stripped_prefix))


def _calls_single_for_both_engines(snippet: str) -> bool:
    calls = iter_calls(snippet, "herd_q4_hot_tail_prepare_single")
    has_e0 = False
    has_e1 = False
    for _, _, raw_args in calls:
        args = split_top_level_args(raw_args)
        if not args:
            continue
        a0 = args[0].replace(" ", "")
        if a0 in ("e0", "&e0"):
            has_e0 = True
        elif a0 in ("e1", "&e1"):
            has_e1 = True
    return has_e0 and has_e1


def _audit_r6(seams_cpp_clean: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    # --- R6a: musa_sym_pp_step3 ---
    step3 = extract_function_body(seams_cpp_clean, "musa_sym_pp_step3")
    if step3 is None:
        errs.append(("R6", "musa_sym_pp_step3 function body not found"))
    else:
        if _has_top_level_unconditional_prepare_batch(step3, r"\bif\s*\(\s*!\s*sym_pp_can_take_pair\b"):
            errs.append(
                ("R6", "musa_sym_pp_step3 still calls unconditional top-level herd_q4_hot_tail_prepare_batch (poisons n==1 & Plan A m==1!)")
            )
        # Legacy m2 S04 compatibility: prepare_batch must lexically appear before first sym_pp_launch_stage0
        m_pb = re.search(r"\bherd_q4_hot_tail_prepare_batch\s*\(", step3)
        m_s0 = re.search(r"\bsym_pp_launch_stage0\s*\(", step3)
        if not (m_pb and m_s0 and m_pb.start() < m_s0.start()):
            errs.append(
                ("R6", "musa_sym_pp_step3 violates m2 S04 fence: fallback prepare_batch must precede first sym_pp_launch_stage0")
            )
        # Check fast path (after sym_pp_can_take_pair) calls prepare_single on BOTH e0 and e1
        m_can = re.search(r"\bif\s*\(\s*!\s*sym_pp_can_take_pair\b", step3)
        fast3 = step3[m_can.end() :] if m_can else step3
        if not _calls_single_for_both_engines(fast3):
            errs.append(
                ("R6", "musa_sym_pp_step3 fast path must call herd_q4_hot_tail_prepare_single on BOTH e0 and e1")
            )

        # Check Plan A split section (after `const int m0 = n / 2;`) handles m0 == 1 and m1 == 1!
        m_plana = re.search(r"\bm0\s*=\s*n\s*/\s*2\s*;", fast3)
        if not m_plana:
            errs.append(("R6", "musa_sym_pp_step3 missing Plan A `m0 = n / 2` section"))
        else:
            plana = fast3[m_plana.start() :]
            # Style A: inspect ALL reusable helper lambdas defined before Plan A using balanced braces
            pre_plana = fast3[: m_plana.start()]
            plana_uses_helper = False
            for lm in re.finditer(r"\bauto\s+(\w+)\s*=\s*\[[^\]]*\]\s*\([^)]*\)\s*\{", pre_plana):
                hname = lm.group(1)
                lb = lm.end() - 1
                rb = find_matching_delim(pre_plana, lb, "{", "}")
                if rb < 0:
                    continue
                hbody = pre_plana[lb + 1 : rb]
                if (
                    _calls_single_for_both_engines(hbody)
                    and "herd_q4_hot_tail_prepare_batch" in hbody
                    and len(iter_calls(plana, hname)) >= 2
                ):
                    plana_uses_helper = True
                    break
            # Style B: direct inline prepare_single(e0&e1) calls inside Plan A for both m0 and m1
            plana_inline_ok = (
                bool(re.search(r"\bm0\s*==\s*1\b", plana))
                and bool(re.search(r"\bm1\s*==\s*1\b", plana))
                and len(iter_calls(plana, "herd_q4_hot_tail_prepare_single")) >= 4
                and _calls_single_for_both_engines(plana)
            )
            if not (plana_uses_helper or plana_inline_ok):
                errs.append(
                    (
                        "R6",
                        "musa_sym_pp_step3 Plan A split (m0, m1) does not handle m0==1 and m1==1 via "
                        "herd_q4_hot_tail_prepare_single on BOTH e0 and e1",
                    )
                )

    # --- R6b: musa_sym_pp_step4 ---
    step4 = extract_function_body(seams_cpp_clean, "musa_sym_pp_step4")
    if step4 is None:
        errs.append(("R6", "musa_sym_pp_step4 function body not found"))
    else:
        if _has_top_level_unconditional_prepare_batch(step4, r"\bif\s*\(\s*!\s*musa_batch_mtp_enabled\b"):
            errs.append(
                ("R6", "musa_sym_pp_step4 still calls unconditional top-level herd_q4_hot_tail_prepare_batch (poisons window replay!)")
            )
        # Legacy m2 S04 compatibility: fallback prepare_batch must precede first sym_pp_window_stage0
        m_pb4 = re.search(r"\bherd_q4_hot_tail_prepare_batch\s*\(", step4)
        m_w0 = re.search(r"\bsym_pp_window_stage0\s*\(", step4)
        if not (m_pb4 and m_w0 and m_pb4.start() < m_w0.start()):
            errs.append(
                ("R6", "musa_sym_pp_step4 violates m2 S04 fence: fallback prepare_batch must precede first sym_pp_window_stage0")
            )
        # Fast path (after total_rows > e1->wlogits_rows_ check, before/inside window loop) must call prepare_single(e0 & e1)
        m_fast4 = re.search(r"\bsym_pp_tel\s*\(\s*\)\.bgen_beats\b", step4)
        fast4 = step4[m_fast4.start() :] if m_fast4 else step4
        if not _calls_single_for_both_engines(fast4):
            errs.append(
                ("R6", "musa_sym_pp_step4 fast path entering sym_pp_window_stage0/1 must call herd_q4_hot_tail_prepare_single on BOTH e0 and e1")
            )
    return errs


def audit_wave_m10m2(
    seams_cuda_src: str, saw4_src: str, seams_cpp_src: str
) -> List[Tuple[str, str]]:
    """Run full static contract audit across R1..R6 and return [(rule_id, message), ...]."""
    cuda_clean = strip_comments_and_strings(seams_cuda_src)
    saw4_clean = strip_comments_and_strings(saw4_src)
    cpp_clean = strip_comments_and_strings(seams_cpp_src)
    violations: List[Tuple[str, str]] = []
    violations.extend(_audit_r1(cuda_clean))
    violations.extend(_audit_r2(cuda_clean))
    violations.extend(_audit_r3(cuda_clean))
    violations.extend(_audit_r4(cuda_clean))
    violations.extend(_audit_r5(saw4_clean))
    violations.extend(_audit_r6(cpp_clean))
    return violations


# =============================================================================
# Part 4: Algorithm G / CCT Table-Driven Behavioral Test Suite
# =============================================================================

@dataclasses.dataclass(frozen=True)
class CctRow:
    case_id: str
    subset: Tuple[str, ...]
    witness_note: str
    run_fn: Callable[[SimFaults], Tuple[Any, ...]]
    expected_sig: Tuple[Any, ...]
    fault_killer: Optional[SimFaults] = None


def _build_cct_table() -> List[CctRow]:
    """Compact Constrained Combinatorial Testing table (18 rows over R1..R6 subsets).

    Error-prone combinations & boundary degeneracies come first; distinct witnesses
    are preserved even when exercising the same ordered requirement subset.
    """

    def c01_blk40_excluded_across_mod64(f: SimFaults) -> Tuple[Any, ...]:
        sim = DualGpuHotTailSim(n_seqs=2, faults=f)
        for p in range(96):
            sim.graph_replay_single_step(0, token_tag=(p % 7) + 1, advance_draft_blk40=True)
        cold_draft = sim.e1.read_cold_all(0, 96, 40)
        exp_draft = [sim.expected_kv[(40, 0, p)] for p in range(96)]
        return (sim.e1.layer_to_qsa[40] == -1, cold_draft == exp_draft)

    def c02_blk40_zero_tail_degenerate(f: SimFaults) -> Tuple[Any, ...]:
        sim = DualGpuHotTailSim(n_seqs=2, faults=f)
        # Degenerate boundary: pos == 64 (mod 64 == 0) + draft_step at pos == 64 clobbers e1 state if blk.40 in hot_tail
        sim.prepare_single(sim.e0, 0)
        sim.prepare_single(sim.e1, 0)
        for p in range(64):
            sim.graph_replay_single_step(0, token_tag=3, advance_draft_blk40=False)
        sim.draft_step_blk40_only(0, 64, token_tag=9)
        return (sim.e1.layer_to_qsa[40] == -1, sim.e1.seq_state[0] == HOT_AHEAD, sim.e1.cold_kv[(40, 0)].get(64, 0) == sim.expected_kv[(40, 0, 64)])

    def c03_sync_all_layers_on_sync_after_graph_replay(f: SimFaults) -> Tuple[Any, ...]:
        sim = DualGpuHotTailSim(n_seqs=2, faults=f)
        # Graph Replay advances pos=0..81 while seq_state stays HOT_SYNC!
        for p in range(81):
            sim.graph_replay_single_step(0, token_tag=2)
        sim.sync_all_layers(sim.e0, 0)
        sim.sync_all_layers(sim.e1, 0)
        e0_ok = sim.e0.read_cold_all(0, 81, 3) == [sim.expected_kv[(3, 0, p)] for p in range(81)]
        e1_ok = sim.e1.read_cold_all(0, 81, 23) == [sim.expected_kv[(23, 0, p)] for p in range(81)]
        return (e0_ok, e1_ok, sim.e0.seq_state[0] == HOT_SYNC, sim.e1.seq_state[0] == HOT_SYNC)

    def c04_q4save_on_sync_after_graph_replay(f: SimFaults) -> Tuple[Any, ...]:
        sim = DualGpuHotTailSim(n_seqs=2, faults=f)
        for p in range(77):
            sim.graph_replay_single_step(0, token_tag=5)
        saved0 = sim.q4save(sim.e0, 0, 0, 77)
        saved1 = sim.q4save(sim.e1, 0, 0, 77)
        return (
            saved0[3] == [sim.expected_kv[(3, 0, p)] for p in range(77)],
            saved1[23] == [sim.expected_kv[(23, 0, p)] for p in range(77)],
        )

    def c05_sync_all_layers_cold_ahead_restores(f: SimFaults) -> Tuple[Any, ...]:
        sim = DualGpuHotTailSim(n_seqs=2, faults=f)
        # Batch writes directly to cold, leaving hot_tail empty and state COLD_AHEAD
        sim.prepare_batch(sim.e0, [0])
        for p in range(19):
            sim.e0.write_cold_batch_step(0, p, 4)
            sim.e1.write_cold_batch_step(0, p, 4)
            sim.e0.set_pos(0, p + 1)
            sim.e1.set_pos(0, p + 1)
            sim._record_expected(0, p, 4)
        sim.sync_all_layers(sim.e0, 0)
        sim.sync_all_layers(sim.e1, 0)
        return (
            sim.e0.read_single_step_tail(0, 19, 3) == [sim.expected_kv[(3, 0, p)] for p in range(19)],
            sim.e1.read_single_step_tail(0, 19, 23) == [sim.expected_kv[(23, 0, p)] for p in range(19)],
            sim.e0.seq_state[0] == HOT_SYNC,
        )

    def c06_q4rows_mixed_dense_sparse_h128(f: SimFaults) -> Tuple[Any, ...]:
        sim = DualGpuHotTailSim(n_seqs=2, faults=f)
        q_raw = [math.sin(0.31 * i + 0.7) for i in range(128)]
        k_raw = [math.cos(0.19 * i - 0.4) + 0.5 * math.sin(0.31 * i + 0.7) for i in range(128)]
        exp_d, act_d = sim.simulate_q4rows_attention_dot(q_raw, k_raw, dense_rows=1, any_sparse=True)
        return (abs(act_d - exp_d) < 1e-9,)

    def c07_q4rows_dense0_sparse_only_symmetric_fence(f: SimFaults) -> Tuple[Any, ...]:
        sim = DualGpuHotTailSim(n_seqs=2, faults=f)
        q_raw = [math.sin(0.31 * i + 0.7) for i in range(128)]
        k_raw = [math.cos(0.19 * i - 0.4) + 0.5 * math.sin(0.31 * i + 0.7) for i in range(128)]
        exp_d, act_d = sim.simulate_q4rows_attention_dot(q_raw, k_raw, dense_rows=0, any_sparse=True)
        return (abs(act_d - exp_d) < 1e-9,)

    def c08_copy_seq_tco_gpu1_hottail_and_prepare_batch(f: SimFaults) -> Tuple[Any, ...]:
        sim = DualGpuHotTailSim(n_seqs=3, faults=f)
        for p in range(77):
            sim.graph_replay_single_step(0, token_tag=6)
        sim.e1.sealed_bank[1] = True
        sim.copy_seq(sim.e0, 0, 1, tco_build=True)
        sim.prepare_batch(sim.e0, [1])
        e1_cold = sim.e1.read_cold_all(1, 77, 23)
        exp_e1 = [sim.expected_kv[(23, 1, p)] for p in range(77)]
        return (e1_cold == exp_e1, sim.e1.step_graphs_trimmed == 1)

    def c09_copy_seq_non_tco_no_double_copy_and_self_copy(f: SimFaults) -> Tuple[Any, ...]:
        sim = DualGpuHotTailSim(n_seqs=3, faults=f)
        for p in range(15):
            sim.graph_replay_single_step(0, token_tag=2)
        sim.copy_seq(sim.e0, 0, 1, tco_build=False)
        sim.copy_seq(sim.e0, 1, 1, tco_build=True)  # degenerate from == to
        return (sim.e0.hot_copy_count == 1, sim.e1.hot_copy_count == 1, sim.copy_seq_depth == 0)

    def c10_copy_seq_exception_raii_depth_recovery(f: SimFaults) -> Tuple[Any, ...]:
        sim = DualGpuHotTailSim(n_seqs=3, faults=f)
        for p in range(15):
            sim.graph_replay_single_step(0, token_tag=3)
        try:
            sim.copy_seq(sim.e0, 0, 1, tco_build=True, inject_exception=True)
        except RuntimeError:
            pass
        # Subsequent copy_seq MUST still run as top-level!
        sim.copy_seq(sim.e0, 0, 2, tco_build=True)
        exp_src = [sim.expected_kv[(23, 0, p)] for p in range(15)]
        return (
            sim.copy_seq_depth == 0,
            sim.e1.read_single_step_tail(2, 15, 23) == exp_src,
        )

    def c11_saw4_row63_clean_with_stale_slot127(f: SimFaults) -> Tuple[Any, ...]:
        rows = [[0.25 * math.sin(i + 0.13 * j) for j in range(128)] for i in range(64)]
        stale = [f32_to_f16_bits(99.0) for _ in range(128)]
        arch = simulate_q4_prep_5in1_archive_block(
            rows, 127, stale_slot_bits=stale,
            fault_loop_64_restrict_alias=f.r5_restrict_alias_loop64,
            fault_drop_cur_bad_save=f.r5_drop_cur_bad_save,
            fault_missing_fp16_overflow_bad=f.r5_missing_fp16_overflow_bad,
        )
        ref = saw4_encode_hot_row_128([f32_to_f16_bits(v) for v in rows[63]], [0])
        return (arch[127] == ref,)

    def c12_saw4_row63_nan_row62_clean(f: SimFaults) -> Tuple[Any, ...]:
        rows = [[0.5] * 128 for _ in range(63)] + [[float("nan")] + [0.5] * 127]
        arch = simulate_q4_prep_5in1_archive_block(
            rows, 63,
            fault_loop_64_restrict_alias=f.r5_restrict_alias_loop64,
            fault_drop_cur_bad_save=f.r5_drop_cur_bad_save,
            fault_missing_fp16_overflow_bad=f.r5_missing_fp16_overflow_bad,
        )
        return (arch[63][0] == 0x7C00, all(c == 0 for c in arch[63][1]))

    def c13_saw4_row63_clean_row62_nan(f: SimFaults) -> Tuple[Any, ...]:
        rows = [[0.5] * 128 for _ in range(62)] + [[float("nan")] + [0.5] * 127] + [[1.25] * 128]
        arch = simulate_q4_prep_5in1_archive_block(
            rows, 63,
            fault_loop_64_restrict_alias=f.r5_restrict_alias_loop64,
            fault_drop_cur_bad_save=f.r5_drop_cur_bad_save,
            fault_missing_fp16_overflow_bad=f.r5_missing_fp16_overflow_bad,
        )
        ref = saw4_encode_hot_row_128([f32_to_f16_bits(1.25)] * 128, [0])
        return (arch[63] == ref, arch[63][0] != 0x7C00)

    def c14_saw4_row63_fp16_overflow_70000(f: SimFaults) -> Tuple[Any, ...]:
        rows = [[0.5] * 128 for _ in range(63)] + [[70000.0] + [1.0] * 127]
        arch = simulate_q4_prep_5in1_archive_block(
            rows, 127,
            fault_loop_64_restrict_alias=f.r5_restrict_alias_loop64,
            fault_drop_cur_bad_save=f.r5_drop_cur_bad_save,
            fault_missing_fp16_overflow_bad=f.r5_missing_fp16_overflow_bad,
        )
        ref = saw4_encode_hot_row_128([f32_to_f16_bits(v) for v in rows[63]], [0])
        return (arch[127] == ref, arch[127][0] == 0x7C00)

    def c15_step3_planA_n2_and_n3_single_subgroups(f: SimFaults) -> Tuple[Any, ...]:
        sim = DualGpuHotTailSim(n_seqs=4, faults=f)
        # Put seqs 0,1,2 in COLD_AHEAD with 10 batch-written cold rows
        sim.prepare_batch(sim.e0, [0, 1, 2])
        for s in (0, 1, 2):
            for p in range(10):
                sim.e0.write_cold_batch_step(s, p, 1)
                sim.e1.write_cold_batch_step(s, p, 1)
                sim.e0.set_pos(s, p + 1)
                sim.e1.set_pos(s, p + 1)
                sim._record_expected(s, p, 1)
        # step3(n=3): Plan A splits G0=[0] (m0=1 -> prepare_single on e0 & e1!), G1=[1,2] (m1=2 -> prepare_batch)
        sim.musa_sym_pp_step3([0, 1, 2], token_tag=7)
        s0_e0_ok = sim.e0.read_single_step_tail(0, 11, 3) == [sim.expected_kv[(3, 0, p)] for p in range(11)]
        s0_e1_ok = sim.e1.read_single_step_tail(0, 11, 23) == [sim.expected_kv[(23, 0, p)] for p in range(11)]
        s1_e1_ok = sim.e1.read_cold_all(1, 11, 23) == [sim.expected_kv[(23, 1, p)] for p in range(11)]
        return (s0_e0_ok, s0_e1_ok, s1_e1_ok, sim.e0.seq_state[0] == HOT_AHEAD, sim.e1.seq_state[0] == HOT_AHEAD)

    def c16_step4_fastpath_b2_window_no_cold_poisoning(f: SimFaults) -> Tuple[Any, ...]:
        sim = DualGpuHotTailSim(n_seqs=3, faults=f)
        # Seed seq 0 & 1 via batch path (COLD_AHEAD) at pos=17, then enter step4 fast path (window replay)
        sim.prepare_batch(sim.e0, [0, 1])
        for s in (0, 1):
            for p in range(17):
                sim.e0.write_cold_batch_step(s, p, 2)
                sim.e1.write_cold_batch_step(s, p, 2)
                sim.e0.set_pos(s, p + 1)
                sim.e1.set_pos(s, p + 1)
                sim._record_expected(s, p, 2)
        sim.musa_sym_pp_step4([0, 1], token_tag=5, win_len=2, fallback=False)
        ok_all = all(
            sim.e0.read_single_step_tail(s, 19, 3) == [sim.expected_kv[(3, s, p)] for p in range(19)]
            and sim.e1.read_single_step_tail(s, 19, 23) == [sim.expected_kv[(23, s, p)] for p in range(19)]
            for s in (0, 1)
        )
        return (ok_all, sim.e0.seq_state[0] == HOT_AHEAD, sim.e1.seq_state[1] == HOT_AHEAD)

    def c17_step4_fallback_flushes_hot_to_cold(f: SimFaults) -> Tuple[Any, ...]:
        sim = DualGpuHotTailSim(n_seqs=2, faults=f)
        for p in range(13):
            sim.graph_replay_single_step(0, token_tag=3)
        sim.musa_sym_pp_step4([0], token_tag=6, win_len=2, fallback=True)
        return (
            sim.e0.read_cold_all(0, 15, 3) == [sim.expected_kv[(3, 0, p)] for p in range(15)],
            sim.e1.read_cold_all(0, 15, 23) == [sim.expected_kv[(23, 0, p)] for p in range(15)],
            sim.e0.seq_state[0] == COLD_AHEAD,
        )

    def c18_full_6rule_interaction_chain(f: SimFaults) -> Tuple[Any, ...]:
        sim = DualGpuHotTailSim(n_seqs=4, faults=f)
        # 1) Single-seq graph replay to pos=70 (with blk.40 draft KV) -> R1
        for p in range(70):
            sim.graph_replay_single_step(0, token_tag=1, advance_draft_blk40=True)
        # 2) TCO copy_seq(0 -> 1) -> R4
        sim.copy_seq(sim.e0, 0, 1, tco_build=True)
        # 3) step4 B=2 window replay on [0, 1] -> R6(step4)
        sim.musa_sym_pp_step4([0, 1], token_tag=4, win_len=2, fallback=False)
        # 4) step3(n=2) Plan A (m0=1, m1=1) -> R6(step3)
        sim.musa_sym_pp_step3([0, 1], token_tag=6)
        # 5) q4rows mixed dense+sparse H128 dot check -> R3
        q_raw = [math.sin(0.23 * i + 0.1) for i in range(128)]
        k_raw = [math.cos(0.17 * i + 0.2) + 0.4 * math.sin(0.23 * i + 0.1) for i in range(128)]
        exp_d, act_d = sim.simulate_q4rows_attention_dot(q_raw, k_raw, dense_rows=1, any_sparse=True)
        # 6) saw4 archive at pos=127 with row62 NaN + row63 clean -> R5
        rows = [[0.5] * 128 for _ in range(62)] + [[float("nan")] + [0.5] * 127] + [[1.5] * 128]
        arch = simulate_q4_prep_5in1_archive_block(
            rows, 127, stale_slot_bits=[f32_to_f16_bits(50.0)] * 128,
            fault_loop_64_restrict_alias=f.r5_restrict_alias_loop64,
            fault_drop_cur_bad_save=f.r5_drop_cur_bad_save,
            fault_missing_fp16_overflow_bad=f.r5_missing_fp16_overflow_bad,
        )
        ref63 = saw4_encode_hot_row_128([f32_to_f16_bits(1.5)] * 128, [0])
        # 7) Reset seq 1 state to SYNC (as after replay) and q4save -> R2
        sim.e0.seq_state[1] = HOT_SYNC
        sim.e1.seq_state[1] = HOT_SYNC
        saved1 = sim.q4save(sim.e1, 1, 0, 73)
        return (
            sim.e1.read_cold_all(0, 70, 40) == [sim.expected_kv[(40, 0, p)] for p in range(70)],
            saved1[23] == [sim.expected_kv[(23, 1, p)] for p in range(73)],
            abs(act_d - exp_d) < 1e-9,
            arch[127] == ref63,
        )

    return [
        CctRow("C01", ("R1",), "blk40 excluded across mod-64 boundary (96 steps)", c01_blk40_excluded_across_mod64, (True, True), SimFaults(r1_include_blk40=True)),
        CctRow("C02", ("R1",), "blk40 degenerate mod-64==0 + draft state clobber", c02_blk40_zero_tail_degenerate, (True, True, True), SimFaults(r1_include_blk40=True)),
        CctRow("C03", ("R2",), "sync_all_layers flushes kHotTailSync after Graph Replay", c03_sync_all_layers_on_sync_after_graph_replay, (True, True, True, True), SimFaults(r2_sync_early_return_on_sync=True)),
        CctRow("C03b", ("R2",), "sync_all_layers inner-if no-op trap on kHotTailSync", c03_sync_all_layers_on_sync_after_graph_replay, (True, True, True, True), SimFaults(r2_sync_inner_only_hot_ahead=True)),
        CctRow("C04", ("R2",), "q4save flushes kHotTailSync tail after Graph Replay", c04_q4save_on_sync_after_graph_replay, (True, True), SimFaults(r2_q4save_only_hot_ahead=True)),
        CctRow("C05", ("R2",), "sync_all_layers restores COLD_AHEAD -> SYNC", c05_sync_all_layers_cold_ahead_restores, (True, True, True), None),
        CctRow("C06", ("R3",), "q4rows mixed dense+sparse passes q_rotated=true", c06_q4rows_mixed_dense_sparse_h128, (True,), SimFaults(r3_sparse_double_rotate=True)),
        CctRow("C07", ("R3",), "q4rows dense_rows==0 symmetric fence (no q_rotated=true)", c07_q4rows_dense0_sparse_only_symmetric_fence, (True,), SimFaults(r3_dense0_skip_rotate=True)),
        CctRow("C08", ("R4",), "TCO copy_seq walks e->next_ to copy GPU1 hot_tail & trim graphs", c08_copy_seq_tco_gpu1_hottail_and_prepare_batch, (True, True), SimFaults(r4_copy_seq_tco_skip_gpu1=True)),
        CctRow("C09", ("R4",), "Non-TCO copy_seq single-copy guard + degenerate from==to", c09_copy_seq_non_tco_no_double_copy_and_self_copy, (True, True, True), SimFaults(r4_copy_seq_no_depth_guard=True)),
        CctRow("C10", ("R4",), "copy_seq exception RAII depth restoration", c10_copy_seq_exception_raii_depth_recovery, (True, True), SimFaults(r4_copy_seq_no_raii_on_exc=True)),
        CctRow("C11", ("R5",), "saw4 row 63 clean with stale hot_plane[127] alias", c11_saw4_row63_clean_with_stale_slot127, (True,), SimFaults(r5_restrict_alias_loop64=True)),
        CctRow("C12", ("R5",), "saw4 row 63 NaN erased by clean row 62 without cur_bad", c12_saw4_row63_nan_row62_clean, (True, True), SimFaults(r5_drop_cur_bad_save=True)),
        CctRow("C13", ("R5",), "saw4 clean row 63 poisoned by row 62 NaN without cur_bad", c13_saw4_row63_clean_row62_nan, (True, True), SimFaults(r5_drop_cur_bad_save=True)),
        CctRow("C14", ("R5",), "saw4 row 63 FP16 overflow (70000.0) 0-ULP bad_flag parity", c14_saw4_row63_fp16_overflow_70000, (True, True), SimFaults(r5_missing_fp16_overflow_bad=True)),
        CctRow("C15", ("R6",), "step3 Plan A n=3 (m0=1, m1=2) prepares e0 & e1 single for G0", c15_step3_planA_n2_and_n3_single_subgroups, (True, True, True, True, True), SimFaults(r6_step3_planA_skip_m1_single=True)),
        CctRow("C15b", ("R6",), "step3 Plan A n=3 missing e1 prepare_single", c15_step3_planA_n2_and_n3_single_subgroups, (True, True, True, True, True), SimFaults(r6_step3_skip_e1_single=True)),
        CctRow("C16", ("R6",), "step4 fast-path B=2 window replay uses prepare_single (no COLD_AHEAD poison)", c16_step4_fastpath_b2_window_no_cold_poisoning, (True, True, True), SimFaults(r6_step4_unconditional_prepare_batch=True)),
        CctRow("C17", ("R2", "R6"), "step4 fallback path calls prepare_batch flushing hot->cold", c17_step4_fallback_flushes_hot_to_cold, (True, True, True), None),
        CctRow("C18", ("R1", "R2", "R3", "R4", "R5", "R6"), "Full 6-rule end-to-end dual-GPU interaction chain", c18_full_6rule_interaction_chain, (True, True, True, True), SimFaults(r4_copy_seq_tco_skip_gpu1=True)),
    ]


# =============================================================================
# Part 5: Meta-QA Golden Fixtures (2 Heterogeneous Styles) & 25 Mutants
# =============================================================================

GOLDEN_A_CUDA = r"""
void q4_hot_tail_init(Qwen4* e) {
    std::vector<int> l2q(e->blocks_.size(), -1);
    int n_qsa = 0;
    for (int il = 0; il < int(e->blocks_.size()); ++il) {
        if (il >= e->n_layer_ || !e->runs(il) || e->blocks_[size_t(il)].gdn) continue;
        l2q[size_t(il)] = n_qsa++;
    }
}

void q4_hot_tail_sync_all_layers(Qwen4* q4, int seq, int64_t pos) {
    if (!q4 || !q4_hot_tail_has(q4)) return;
    const uint8_t cur_st = q4_hot_tail_get_state(q4, seq);
    const int64_t cur_pos = q4_hot_tail_resolve_pos(q4, seq, pos);
    if (cur_pos > 0 && (cur_pos & (herd::saw4::kHotTailBlock - 1)) != 0) {
        for (int il = 0; il < int(q4->blocks_.size()); ++il) {
            const auto& b = q4->blocks_[size_t(il)];
            if (!q4->runs(il) || b.gdn) continue;
            if (cur_st == kHotTailHotAhead || cur_st == kHotTailSync) q4_flush_hot_tail_layer(q4, b, il, seq, cur_pos);
            else if (cur_st == kHotTailColdAhead) q4_restore_hot_tail_layer(q4, b, il, seq, cur_pos);
        }
    }
    q4_hot_tail_set_state(q4, seq, kHotTailSync);
}

void q4rows(Qwen4* e, const Qwen4::Block& b, int il, int n) {
    if (dense_rows > 0) {
        herd::saw4::rotate_query_h128(e->q_, int(hq), n, e->st_);
        if (any_sparse) {
            for (int i = 0; i < n; ++i) {
                q4apply(e, b, c, r.seq, il, row_i, r.pos + j, m, ai, room, pool,
                        pool && room > e->qsa_dense_limit(b.idx_block), true, /*q_rotated=*/true);
            }
        }
        q4project_out(e, b, n);
        return;
    }
    for (int i = 0; i < n; ++i) {
        q4apply(e, b, c, r.seq, il, row_i, r.pos + j, m, ai, room, pool,
                pool && room > e->qsa_dense_limit(b.idx_block), true);
    }
    q4project_out(e, b, n);
}

void q4save(Qwen4* e, int64_t first, int64_t n, uint8_t* dst) {
    if (q4_hot_tail_has(e) && q4_hot_tail_get_state(e, e->bound()) != kHotTailColdAhead) {
        const int64_t end = first + n;
        const int64_t tail_start = std::max(first, end & ~int64_t(herd::saw4::kHotTailBlock - 1));
        if (tail_start < end) {
            herd::saw4::saw4_flush_hot_range_musa(hk, hv, c.k, c.ks, c.v, c.vs, e->n_kv_,
                tail_start, int(end - tail_start), e->st_);
        }
    }
}

void copy_seq(Engine* e, int from, int to) {
    thread_local int copy_seq_depth = 0;
    const bool is_top = (copy_seq_depth == 0);
    {
        struct CopySeqDepthGuard {
            int& depth;
            ~CopySeqDepthGuard() { --depth; }
        } depth_guard{copy_seq_depth};
        ++copy_seq_depth;
        original_copy_seq(e, from, to);
    }
    if (!is_top || from == to) return;
    for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {
        q4_hot_tail_copy_seq(cur, from, to);
        int previous_device;
        ck(cudaGetDevice(&previous_device), "dev");
        if (previous_device != cur->device_) ck(cudaSetDevice(cur->device_), "dev");
        cur->trim_step_graphs(0, true);
    }
}
"""

GOLDEN_A_SAW4 = r"""
template <bool USE_HOT = false, int MODE = 0>
__device__ __forceinline__ void q4_prep_5in1_body(Q4Prep5in1Smem& sm, long long target_pos, uint16_t* hot_k, uint16_t* hot_v) {
    if constexpr (USE_HOT) {
    if (hot_k && hot_v) {
        uint16_t* hot_plane = is_v ? hot_v : hot_k;
        const size_t slot = size_t(target_pos & 127);
        const int cur_bad = sm.s_bad[sub];
        uint16_t hbits = (cur_bad != 0)
            ? uint16_t(0x7c00u)
            : static_cast<uint16_t>(__half_as_ushort(__float2half_rn(y)));
        hot_plane[(slot * 2u + size_t(kvh)) * 256u + size_t(tid)] = hbits;
        __syncthreads();
        if ((target_pos & 63) == 63) {
            const long long blk_start = target_pos - 63;
            for (int i = 0; i < 63; ++i) {
                saw4_encode_hot_row_256(hot_plane, dst_codes_base, dst_scales_base,
                                        2, kvh, blk_start + i, tid, sub, lane,
                                        sm.s_bad, sm.s_wpk, sm.s_wss, sm.s_werr,
                                        sm.cand_bits, sm.s_scale_bits, sm.s_q);
                __syncthreads();
            }
            const float y63 = (cur_bad != 0) ? 0.0f : __half2float(__ushort_as_half(hbits));
            if (tid < 2) sm.s_bad[tid] = cur_bad;
            __syncthreads();
            if (!isfinite(y63)) atomicOr(&sm.s_bad[sub], 1);
            __syncthreads();
            saw4_encode_y_256(y63, sm.s_bad[sub], dst_codes_base, dst_scales_base,
                              2, kvh, target_pos, sub, lane,
                              sm.s_wpk, sm.s_wss, sm.s_werr,
                              sm.cand_bits, sm.s_scale_bits, sm.s_q);
            __syncthreads();
        }
        return;
    }
    }
}
"""

GOLDEN_A_SEAMS_CPP = r"""
void musa_sym_pp_step3(Engine* e0, const int* seqs, const int32_t* tokens, int n) {
    if (!sym_pp_can_take_pair(e0, n)) {
        if (herd_q4_hot_tail_prepare_batch && e0 && seqs && n > 0) {
            herd_q4_hot_tail_prepare_batch(e0, seqs, n);
        }
        original_sym_step3(e0, seqs, tokens, n);
        return;
    }
    Engine* e1 = e0->next_.get();
    auto prep_group = [&](const int* g_seqs, int g_n) {
        if (g_n == 1 && herd_q4_hot_tail_prepare_single) {
            herd_q4_hot_tail_prepare_single(e0, g_seqs[0], -1);
            herd_q4_hot_tail_prepare_single(e1, g_seqs[0], -1);
        } else if (g_n > 0 && herd_q4_hot_tail_prepare_batch) {
            herd_q4_hot_tail_prepare_batch(e0, g_seqs, g_n);
        }
    };
    if (n == 1 || gm::sym_ep2_is_ready()) {
        prep_group(seqs, n);
        sym_pp_launch_stage0(e0, seqs, tokens, n, 0, -1, true);
        sym_pp_launch_stage1(e1, seqs, tokens, n, 0, picks, false, true);
        return;
    }
    const int m0 = n / 2;
    const int m1 = n - m0;
    prep_group(seqs, m0);
    prep_group(seqs + m0, m1);
    sym_pp_launch_stage0(e0, seqs, tokens, m0, 0, -1, true);
    sym_pp_launch_stage1(e1, seqs, tokens, m0, 0, picks, false, true);
    sym_pp_launch_stage0(e0, seqs + m0, tokens + m0, m1, 1, 0, true);
    sym_pp_launch_stage1(e1, seqs + m0, tokens + m0, m1, 1, picks, false, true);
}

void musa_sym_pp_step4(Engine* e0, const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {
    if (!guesses) {
        musa_sym_pp_step3(e0, seqs, tokens, n);
        return;
    }
    auto fallback_step4 = [&]() {
        if (herd_q4_hot_tail_prepare_batch && e0 && seqs && n > 0) {
            herd_q4_hot_tail_prepare_batch(e0, seqs, n);
        }
        original_sym_step4(e0, seqs, tokens, n, guesses);
    };
    if (!musa_batch_mtp_enabled() || !e0 || !seqs || !tokens || n < 1 || !sym_pp_can_take_pair(e0, 2)) {
        fallback_step4();
        return;
    }
    Engine* e1 = e0->next_.get();
    if (!e1 || !e1->draft_) {
        fallback_step4();
        return;
    }
    sym_pp_tel().bgen_beats.fetch_add(1, std::memory_order_relaxed);
    for (int i = 0; i < n; ++i) {
        const auto& ent = pend.entries[size_t(i)];
        if (herd_q4_hot_tail_prepare_single) {
            herd_q4_hot_tail_prepare_single(e0, ent.seq, -1);
            herd_q4_hot_tail_prepare_single(e1, ent.seq, -1);
        }
        sym_pp_window_stage0(e0, ent.toks, ent.win_len, nullptr, slot, prev_slot, ent.snap0, ent.snap_key);
        sym_pp_window_stage1(e1, ent.toks, ent.win_len, picks, slot, ent.row_off, ent.snap1, ent.snap_key);
    }
}
"""

# Golden Style B: Heterogeneous legal C++ implementation style (must also yield 0% FP)
GOLDEN_B_CUDA = r"""
void q4_hot_tail_init(Qwen4* e) {
    std::vector<int> l2q(e->blocks_.size(), -1);
    int n_qsa = 0;
    const int layer_cap = std::min(int(e->blocks_.size()), e->n_layer_);
    for (int il = 0; il < layer_cap; ++il) {
        if (!e->runs(il) || e->blocks_[size_t(il)].gdn) continue;
        l2q[size_t(il)] = n_qsa++;
    }
}

void q4_hot_tail_sync_all_layers(Qwen4* q4, int seq, int64_t pos) {
    if (!q4 || !q4_hot_tail_has(q4)) return;
    const uint8_t st = q4_hot_tail_get_state(q4, seq);
    static_assert(kHotTailHotAhead != kHotTailColdAhead && kHotTailSync != kHotTailColdAhead);
    const int64_t cur_pos = q4_hot_tail_resolve_pos(q4, seq, pos);
    if (cur_pos > 0 && (cur_pos & (herd::saw4::kHotTailBlock - 1)) != 0) {
        for (int il = 0; il < int(q4->blocks_.size()); ++il) {
            const auto& b = q4->blocks_[size_t(il)];
            if (!q4->runs(il) || b.gdn) continue;
            if (st != kHotTailColdAhead) {
                q4_flush_hot_tail_layer(q4, b, il, seq, cur_pos);
            } else if (st == kHotTailColdAhead) {
                q4_restore_hot_tail_layer(q4, b, il, seq, cur_pos);
            }
        }
    }
    q4_hot_tail_set_state(q4, seq, kHotTailSync);
}

void q4rows(Qwen4* e, const Qwen4::Block& b, int il, int n) {
    if (dense_rows > 0) {
        herd::saw4::rotate_query_h128(e->q_, int(hq), n, e->st_);
        if (any_sparse) {
            q4apply(e, b, c, r.seq, il, row_i, r.pos + j, m, ai, room, pool, sparse_flag, true, true);
        }
        return;
    }
    q4apply(e, b, c, r.seq, il, row_i, r.pos + j, m, ai, room, pool, sparse_flag, true, false);
}

void q4save(Qwen4* e, int64_t first, int64_t n, uint8_t* dst) {
    const uint8_t st = q4_hot_tail_get_state(e, e->bound());
    if (q4_hot_tail_has(e) && (st == kHotTailHotAhead || st == kHotTailSync)) {
        const int64_t end = first + n;
        const int64_t tail_start = std::max(first, end & ~int64_t(herd::saw4::kHotTailBlock - 1));
        if (tail_start < end) {
            herd::saw4::saw4_flush_hot_range_musa(hk, hv, c.k, c.ks, c.v, c.vs, e->n_kv_,
                tail_start, int(end - tail_start), e->st_);
        }
    }
}

void copy_seq(Engine* e, int from, int to) {
    thread_local int depth = 0;
    const bool top = (depth == 0);
    {
        struct DepthPop { int& d; ~DepthPop() { d -= 1; } } pop{depth};
        ++depth;
        original_copy_seq(e, from, to);
    }
    if (!top) return;
    if (from != to) {
        Engine* cur = e;
        while (cur != nullptr) {
            q4_hot_tail_copy_seq(cur, from, to);
            cur->trim_step_graphs(0, true);
            cur = cur->next_.get();
        }
    }
}
"""

GOLDEN_B_SAW4 = r"""
template <bool USE_HOT = false, int MODE = 0>
__device__ __forceinline__ void q4_prep_5in1_body(Q4Prep5in1Smem& sm, long long target_pos, uint16_t* hot_k, uint16_t* hot_v) {
    if constexpr (USE_HOT) {
    if (hot_k && hot_v) {
        uint16_t* hot_plane = is_v ? hot_v : hot_k;
        const size_t slot = size_t(target_pos & 127);
        uint16_t hbits = (sm.s_bad[sub] != 0)
            ? uint16_t(0x7c00u)
            : static_cast<uint16_t>(__half_as_ushort(__float2half_rn(y)));
        if ((hbits & 0x7c00u) == 0x7c00u) atomicOr(&sm.s_bad[sub], 1);
        __syncthreads();
        const int cur_bad = sm.s_bad[sub];
        hot_plane[(slot * 2u + size_t(kvh)) * 256u + size_t(tid)] = hbits;
        __syncthreads();
        if ((target_pos & 63) == 63) {
            const long long blk_start = target_pos - 63;
            for (int i = 0; i <= 62; ++i) {
                saw4_encode_hot_row_256(hot_plane, dst_codes_base, dst_scales_base,
                                        2, kvh, blk_start + i, tid, sub, lane,
                                        sm.s_bad, sm.s_wpk, sm.s_wss, sm.s_werr,
                                        sm.cand_bits, sm.s_scale_bits, sm.s_q);
                __syncthreads();
            }
            const float y63 = (cur_bad != 0) ? 0.0f : __half2float(__ushort_as_half(hbits));
            saw4_encode_y_256(y63, cur_bad, dst_codes_base, dst_scales_base,
                              2, kvh, blk_start + 63, sub, lane,
                              sm.s_wpk, sm.s_wss, sm.s_werr,
                              sm.cand_bits, sm.s_scale_bits, sm.s_q);
            __syncthreads();
        }
        return;
    }
    }
}
"""

GOLDEN_B_SEAMS_CPP = r"""
void musa_sym_pp_step3(Engine* e0, const int* seqs, const int32_t* tokens, int n) {
    if (!sym_pp_can_take_pair(e0, n)) {
        if (herd_q4_hot_tail_prepare_batch && e0 && seqs && n > 0) herd_q4_hot_tail_prepare_batch(e0, seqs, n);
        original_sym_step3(e0, seqs, tokens, n);
        return;
    }
    Engine* e1 = e0->next_.get();
    if (n == 1 || gm::sym_ep2_is_ready()) {
        if (n == 1 && herd_q4_hot_tail_prepare_single) {
            herd_q4_hot_tail_prepare_single(e0, seqs[0], -1);
            herd_q4_hot_tail_prepare_single(e1, seqs[0], -1);
        } else if (herd_q4_hot_tail_prepare_batch) {
            herd_q4_hot_tail_prepare_batch(e0, seqs, n);
        }
        sym_pp_launch_stage0(e0, seqs, tokens, n, 0, -1, true);
        sym_pp_launch_stage1(e1, seqs, tokens, n, 0, picks, false, true);
        return;
    }
    const int m0 = n / 2;
    const int m1 = n - m0;
    if (m0 == 1 && herd_q4_hot_tail_prepare_single) {
        herd_q4_hot_tail_prepare_single(e0, seqs[0], -1);
        herd_q4_hot_tail_prepare_single(e1, seqs[0], -1);
    } else if (herd_q4_hot_tail_prepare_batch) {
        herd_q4_hot_tail_prepare_batch(e0, seqs, m0);
    }
    if (m1 == 1 && herd_q4_hot_tail_prepare_single) {
        herd_q4_hot_tail_prepare_single(e0, seqs[m0], -1);
        herd_q4_hot_tail_prepare_single(e1, seqs[m0], -1);
    } else if (herd_q4_hot_tail_prepare_batch) {
        herd_q4_hot_tail_prepare_batch(e0, seqs + m0, m1);
    }
    sym_pp_launch_stage0(e0, seqs, tokens, m0, 0, -1, true);
    sym_pp_launch_stage1(e1, seqs, tokens, m0, 0, picks, false, true);
    sym_pp_launch_stage0(e0, seqs + m0, tokens + m0, m1, 1, 0, true);
    sym_pp_launch_stage1(e1, seqs + m0, tokens + m0, m1, 1, picks, false, true);
}

void musa_sym_pp_step4(Engine* e0, const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {
    if (!guesses) {
        musa_sym_pp_step3(e0, seqs, tokens, n);
        return;
    }
    if (!musa_batch_mtp_enabled() || !e0 || !seqs || !tokens || n < 1 || !sym_pp_can_take_pair(e0, 2)) {
        if (herd_q4_hot_tail_prepare_batch && e0 && seqs && n > 0) herd_q4_hot_tail_prepare_batch(e0, seqs, n);
        original_sym_step4(e0, seqs, tokens, n, guesses);
        return;
    }
    Engine* e1 = e0->next_.get();
    sym_pp_tel().bgen_beats.fetch_add(1, std::memory_order_relaxed);
    if (herd_q4_hot_tail_prepare_single) {
        for (const auto& ent : pend.entries) {
            herd_q4_hot_tail_prepare_single(e0, ent.seq, -1);
            herd_q4_hot_tail_prepare_single(e1, ent.seq, -1);
        }
    }
    for (int i = 0; i < n; ++i) {
        sym_pp_window_stage0(e0, ent.toks, ent.win_len, nullptr, slot, prev_slot, ent.snap0, ent.snap_key);
        sym_pp_window_stage1(e1, ent.toks, ent.win_len, picks, slot, ent.row_off, ent.snap1, ent.snap_key);
    }
}
"""


def _build_mutants() -> List[Tuple[str, str, str, str, str]]:
    """Return 25 targeted single-point adversarial mutants: (name, expected_rule, cuda, saw4, cpp)."""

    def m_cuda(name: str, rule: str, old: str, new: str) -> Tuple[str, str, str, str, str]:
        assert old in GOLDEN_A_CUDA, f"Mutant anchor missing in GOLDEN_A_CUDA for {name}"
        return (name, rule, GOLDEN_A_CUDA.replace(old, new, 1), GOLDEN_A_SAW4, GOLDEN_A_SEAMS_CPP)

    def m_saw4(name: str, rule: str, old: str, new: str) -> Tuple[str, str, str, str, str]:
        assert old in GOLDEN_A_SAW4, f"Mutant anchor missing in GOLDEN_A_SAW4 for {name}"
        return (name, rule, GOLDEN_A_CUDA, GOLDEN_A_SAW4.replace(old, new, 1), GOLDEN_A_SEAMS_CPP)

    def m_cpp(name: str, rule: str, old: str, new: str) -> Tuple[str, str, str, str, str]:
        assert old in GOLDEN_A_SEAMS_CPP, f"Mutant anchor missing in GOLDEN_A_SEAMS_CPP for {name}"
        return (name, rule, GOLDEN_A_CUDA, GOLDEN_A_SAW4, GOLDEN_A_SEAMS_CPP.replace(old, new, 1))

    return [
        # R1 mutants
        m_cuda("M01_R1_drop_blk40_guard", "R1",
               "if (il >= e->n_layer_ || !e->runs(il) || e->blocks_[size_t(il)].gdn) continue;",
               "if (!e->runs(il) || e->blocks_[size_t(il)].gdn) continue;"),
        m_cuda("M02_R1_off_by_one_gt", "R1",
               "if (il >= e->n_layer_ || !e->runs(il) || e->blocks_[size_t(il)].gdn) continue;",
               "if (il > e->n_layer_ || !e->runs(il) || e->blocks_[size_t(il)].gdn) continue;"),
        m_cuda("M03_R1_commented_out_guard", "R1",
               "if (il >= e->n_layer_ || !e->runs(il) || e->blocks_[size_t(il)].gdn) continue;",
               "// if (il >= e->n_layer_) continue;\n        if (!e->runs(il) || e->blocks_[size_t(il)].gdn) continue;"),
        # R2 mutants
        m_cuda("M04_R2_sync_early_return_on_sync", "R2",
               "const uint8_t cur_st = q4_hot_tail_get_state(q4, seq);",
               "const uint8_t cur_st = q4_hot_tail_get_state(q4, seq);\n    if (cur_st == kHotTailSync) return;"),
        m_cuda("M05_R2_sync_inner_only_hot_ahead", "R2",
               "if (cur_st == kHotTailHotAhead || cur_st == kHotTailSync) q4_flush_hot_tail_layer",
               "if (cur_st == kHotTailHotAhead) q4_flush_hot_tail_layer"),
        m_cuda("M06_R2_sync_drop_cold_restore", "R2",
               "else if (cur_st == kHotTailColdAhead) q4_restore_hot_tail_layer(q4, b, il, seq, cur_pos);",
               "// dropped cold restore"),
        m_cuda("M07_R2_q4save_only_hot_ahead", "R2",
               "q4_hot_tail_get_state(e, e->bound()) != kHotTailColdAhead",
               "q4_hot_tail_get_state(e, e->bound()) == kHotTailHotAhead"),
        # R3 mutants
        m_cuda("M08_R3_sparse_missing_q_rotated", "R3",
               "pool && room > e->qsa_dense_limit(b.idx_block), true, /*q_rotated=*/true);",
               "pool && room > e->qsa_dense_limit(b.idx_block), true);"),
        m_cuda("M09_R3_sparse_passes_false", "R3",
               "pool && room > e->qsa_dense_limit(b.idx_block), true, /*q_rotated=*/true);",
               "pool && room > e->qsa_dense_limit(b.idx_block), true, false);"),
        m_cuda("M10_R3_dense0_wrongly_passes_true", "R3",
               "pool && room > e->qsa_dense_limit(b.idx_block), true);",
               "pool && room > e->qsa_dense_limit(b.idx_block), true, true);"),
        # R4 mutants
        m_cuda("M11_R4_drop_next_walk", "R4",
               "for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {\n        q4_hot_tail_copy_seq(cur, from, to);",
               "{\n        Engine* cur = e;\n        q4_hot_tail_copy_seq(e, from, to);"),
        m_cuda("M12_R4_drop_thread_local_depth", "R4",
               "thread_local int copy_seq_depth = 0;",
               "int copy_seq_depth = 0;"),
        m_cuda("M13_R4_drop_raii_depth_guard", "R4",
               "struct CopySeqDepthGuard {\n            int& depth;\n            ~CopySeqDepthGuard() { --depth; }\n        } depth_guard{copy_seq_depth};\n        ++copy_seq_depth;\n        original_copy_seq(e, from, to);",
               "++copy_seq_depth;\n        original_copy_seq(e, from, to);\n        --copy_seq_depth;"),
        m_cuda("M14_R4_drop_from_eq_to_guard", "R4",
               "if (!is_top || from == to) return;",
               "if (!is_top) return;"),
        # R5 mutants
        m_saw4("M15_R5_loop_still_64", "R5",
               "for (int i = 0; i < 63; ++i)",
               "for (int i = 0; i < 64; ++i)"),
        m_saw4("M16_R5_drop_row63_encode", "R5",
               "saw4_encode_y_256(y63, sm.s_bad[sub], dst_codes_base, dst_scales_base,\n                              2, kvh, target_pos, sub, lane,\n                              sm.s_wpk, sm.s_wss, sm.s_werr,\n                              sm.cand_bits, sm.s_scale_bits, sm.s_q);",
               "// dropped row 63 encode"),
        m_saw4("M17_R5_read_clobbered_s_bad", "R5",
               "const int cur_bad = sm.s_bad[sub];",
               "// forgot to save cur_bad"),
        m_saw4("M18_R5_read_back_hot_plane_row63", "R5",
               "const float y63 = (cur_bad != 0) ? 0.0f : __half2float(__ushort_as_half(hbits));",
               "const float y63 = __half2float(__ushort_as_half(hot_plane[(slot * 2u + size_t(kvh)) * 256u + size_t(tid)]));"),
        m_saw4("M19_R5_missing_fp16_overflow_bad", "R5",
               "if (tid < 2) sm.s_bad[tid] = cur_bad;\n            __syncthreads();\n            if (!isfinite(y63)) atomicOr(&sm.s_bad[sub], 1);\n            __syncthreads();\n            saw4_encode_y_256(y63, sm.s_bad[sub],",
               "saw4_encode_y_256(y63, cur_bad,"),
        # R6 mutants
        m_cpp("M20_R6_step3_unconditional_prepare_batch", "R6",
              "void musa_sym_pp_step3(Engine* e0, const int* seqs, const int32_t* tokens, int n) {\n    if (!sym_pp_can_take_pair(e0, n)) {",
              "void musa_sym_pp_step3(Engine* e0, const int* seqs, const int32_t* tokens, int n) {\n    if (herd_q4_hot_tail_prepare_batch) herd_q4_hot_tail_prepare_batch(e0, seqs, n);\n    if (!sym_pp_can_take_pair(e0, n)) {"),
        m_cpp("M21_R6_step3_missing_planA_m1_single", "R6",
              "prep_group(seqs, m0);\n    prep_group(seqs + m0, m1);",
              "if (herd_q4_hot_tail_prepare_batch) herd_q4_hot_tail_prepare_batch(e0, seqs, n);"),
        m_cpp("M22_R6_step3_missing_e1_prepare_single", "R6",
              "herd_q4_hot_tail_prepare_single(e0, g_seqs[0], -1);\n            herd_q4_hot_tail_prepare_single(e1, g_seqs[0], -1);",
              "herd_q4_hot_tail_prepare_single(e0, g_seqs[0], -1);"),
        m_cpp("M23_R6_step4_unconditional_prepare_batch", "R6",
              "auto fallback_step4 = [&]() {",
              "if (herd_q4_hot_tail_prepare_batch) herd_q4_hot_tail_prepare_batch(e0, seqs, n);\n    auto fallback_step4 = [&]() {"),
        m_cpp("M24_R6_step4_missing_fastpath_prepare_single", "R6",
              "if (herd_q4_hot_tail_prepare_single) {\n            herd_q4_hot_tail_prepare_single(e0, ent.seq, -1);\n            herd_q4_hot_tail_prepare_single(e1, ent.seq, -1);\n        }",
              "// forgot fastpath prepare_single"),
        m_cpp("M25_R6_step4_breaks_m2_s04_order", "R6",
              "auto fallback_step4 = [&]() {\n        if (herd_q4_hot_tail_prepare_batch && e0 && seqs && n > 0) {\n            herd_q4_hot_tail_prepare_batch(e0, seqs, n);\n        }\n        original_sym_step4(e0, seqs, tokens, n, guesses);\n    };",
              "auto fallback_step4 = [&]() { original_sym_step4(e0, seqs, tokens, n, guesses); };"),
    ]


# =============================================================================
# Part 6: Unittest Suite (CCT Oracle, Counterexamples, Meta-QA, Live Repo)
# =============================================================================

class TestWaveM10M2BehavioralOracleAndCCT(unittest.TestCase):
    """Behavioral State-Machine Oracle + Algorithm G / CCT Table + 8 Counterexamples."""

    def test_h128_strict_involution_and_inner_product_preservation(self) -> None:
        q = [math.sin(0.29 * i + 0.5) for i in range(128)]
        k = [math.cos(0.17 * i - 0.3) + 0.6 * math.sin(0.29 * i + 0.5) for i in range(128)]
        q_rot = wht128_signed(q)
        k_rot = wht128_signed(k)
        q_dbl = wht128_signed(q_rot)
        # H^2 == I
        self.assertLess(max(abs(a - b) for a, b in zip(q, q_dbl)), 1e-12)
        # Orthogonal inner product invariance: <H q, H k> == <q, k>
        self.assertAlmostEqual(dot128(q, k), dot128(q_rot, k_rot), places=10)
        # Double-rotated query <H^2 q, H k> == <q, H k> destroys inner product!
        raw_dot = dot128(q, k)
        corrupted_dot = dot128(q_dbl, k_rot)
        self.assertGreater(abs(corrupted_dot - raw_dot) / abs(raw_dot), 0.5)

    def test_cct_table_healthy_and_fault_falsification(self) -> None:
        rows = _build_cct_table()
        covered_rules = set()
        for row in rows:
            covered_rules.update(row.subset)
            with self.subTest(case=row.case_id, subset=row.subset, note=row.witness_note):
                healthy_sig = row.run_fn(SimFaults())
                self.assertEqual(
                    healthy_sig,
                    row.expected_sig,
                    f"Healthy contract failed for {row.case_id} ({row.witness_note})",
                )
                if row.fault_killer is not None:
                    broken_sig = row.run_fn(row.fault_killer)
                    self.assertNotEqual(
                        broken_sig,
                        row.expected_sig,
                        f"Fault injection did NOT falsify {row.case_id} ({row.witness_note})!",
                    )
        self.assertEqual(covered_rules, {"R1", "R2", "R3", "R4", "R5", "R6"})

    def test_witness_W1_blk40_loses_32_of_64_draft_kv_rows(self) -> None:
        """W1 (R1): blk.40 in hot_tail silently drops 32 unarchived draft KV rows across mod-64."""
        broken = DualGpuHotTailSim(n_seqs=1, faults=SimFaults(r1_include_blk40=True))
        fixed = DualGpuHotTailSim(n_seqs=1, faults=SimFaults())
        for sim in (broken, fixed):
            for p in range(96):  # 64 archived + 32 tail rows
                sim.graph_replay_single_step(0, token_tag=4, advance_draft_blk40=True)
        lost_broken = sum(
            1 for p in range(96) if broken.e1.cold_kv[(40, 0)].get(p, 0) != broken.expected_kv[(40, 0, p)]
        )
        lost_fixed = sum(
            1 for p in range(96) if fixed.e1.cold_kv[(40, 0)].get(p, 0) != fixed.expected_kv[(40, 0, p)]
        )
        self.assertEqual(lost_broken, 32, "Broken blk.40 hot_tail must lose exact 32/64 tail rows")
        self.assertEqual(lost_fixed, 0, "Fixed blk.40 exclusion must lose 0 draft KV rows")

    def test_witness_W2_sync_all_layers_and_q4save_on_kHotTailSync(self) -> None:
        """W2 (R2): Graph Replay keeps seq_state==SYNC; early-return / inner-if / q4save drop 17 tail rows."""
        for label, fault in (
            ("sync_early_return", SimFaults(r2_sync_early_return_on_sync=True)),
            ("sync_inner_only_hot_ahead", SimFaults(r2_sync_inner_only_hot_ahead=True)),
        ):
            with self.subTest(trap=label):
                sim = DualGpuHotTailSim(n_seqs=1, faults=fault)
                for p in range(81):  # 64 archived + 17 unarchived tail rows
                    sim.graph_replay_single_step(0, token_tag=3)
                sim.sync_all_layers(sim.e1, 0)
                lost = sum(1 for p in range(81) if sim.e1.cold_kv[(23, 0)].get(p, 0) != sim.expected_kv[(23, 0, p)])
                self.assertEqual(lost, 17)
        # q4save witness
        sim_save_bad = DualGpuHotTailSim(n_seqs=1, faults=SimFaults(r2_q4save_only_hot_ahead=True))
        for p in range(81):
            sim_save_bad.graph_replay_single_step(0, token_tag=3)
        saved = sim_save_bad.q4save(sim_save_bad.e1, 0, 0, 81)[23]
        lost_save = sum(1 for p in range(81) if saved[p] != sim_save_bad.expected_kv[(23, 0, p)])
        self.assertEqual(lost_save, 17)

    def test_witness_W3_q4rows_double_rotation_and_dense0_symmetric_fence(self) -> None:
        """W3 (R3): Mixed dense+sparse double-rotation vs dense_rows==0 skipped-rotation both destroy dot."""
        q_raw = [math.sin(0.37 * i + 0.2) for i in range(128)]
        k_raw = [0.8 * math.sin(0.37 * i + 0.2) + 0.2 * math.cos(0.11 * i) for i in range(128)]
        sim_dbl = DualGpuHotTailSim(faults=SimFaults(r3_sparse_double_rotate=True))
        exp_d, bad_d = sim_dbl.simulate_q4rows_attention_dot(q_raw, k_raw, dense_rows=2, any_sparse=True)
        self.assertGreater(abs(bad_d - exp_d) / abs(exp_d), 0.70)

        sim_skip = DualGpuHotTailSim(faults=SimFaults(r3_dense0_skip_rotate=True))
        exp_d2, bad_d2 = sim_skip.simulate_q4rows_attention_dot(q_raw, k_raw, dense_rows=0, any_sparse=True)
        self.assertGreater(abs(bad_d2 - exp_d2) / abs(exp_d2), 0.70)

    def test_witness_W4_copy_seq_tco_gpu1_zero_overwrite_and_raii_leak(self) -> None:
        """W4 (R4): TCO bypass leaves GPU1 hot_tail[to]=0; prepare_batch zeroes 13 cold SAW4 tail rows."""
        sim_bad = DualGpuHotTailSim(n_seqs=2, faults=SimFaults(r4_copy_seq_tco_skip_gpu1=True))
        for p in range(77):  # 64 archived + 13 tail rows
            sim_bad.graph_replay_single_step(0, token_tag=5)
        sim_bad.copy_seq(sim_bad.e0, 0, 1, tco_build=True)
        sim_bad.prepare_batch(sim_bad.e0, [1])
        zeroed = sum(1 for p in range(64, 77) if sim_bad.e1.cold_kv[(23, 1)].get(p, -1) == 0)
        self.assertEqual(zeroed, 13, "TCO bypass must cause all 13 tail rows on GPU1 to be overwritten with 0")

    def test_witness_W5_saw4_row63_cur_bad_alias_and_fp16_overflow(self) -> None:
        """W5 (R5): Four quantitative witnesses — stale alias, NaN erasure, NaN poisoning, FP16 overflow 0-ULP."""
        # W5a: Row 63 NaN erased by clean Row 62
        rows_nan63 = [[0.5] * 128 for _ in range(63)] + [[float("nan")] + [0.5] * 127]
        bad_a = simulate_q4_prep_5in1_archive_block(rows_nan63, 63, fault_drop_cur_bad_save=True)
        self.assertNotEqual(bad_a[63][0], 0x7C00, "Dropping cur_bad must silently erase row-63 NaN bad flag")

        # W5b: Clean Row 63 poisoned by Row 62 NaN
        rows_nan62 = [[0.5] * 128 for _ in range(62)] + [[float("nan")] + [0.5] * 127] + [[1.25] * 128]
        bad_b = simulate_q4_prep_5in1_archive_block(rows_nan62, 63, fault_drop_cur_bad_save=True)
        self.assertEqual(bad_b[63][0], 0x7C00, "Dropping cur_bad must poison clean row 63 to 0x7c00")

        # W5c: Stale hot_plane[127] __restrict__ read-back alias
        rows_clean = [[0.4 * math.cos(0.1 * j)] * 128 for j in range(64)]
        stale = [f32_to_f16_bits(-123.0)] * 128
        bad_c = simulate_q4_prep_5in1_archive_block(
            rows_clean, 127, stale_slot_bits=stale, fault_loop_64_restrict_alias=True
        )
        good_c = simulate_q4_prep_5in1_archive_block(rows_clean, 127, stale_slot_bits=stale)
        self.assertNotEqual(bad_c[127], good_c[127])

        # W5d: FP16 overflow (|y| = 70000.0 > 65504.0) 0-ULP parity failure when cur_bad omits FP16 check
        rows_ovf = [[0.5] * 128 for _ in range(63)] + [[70000.0] + [1.0] * 127]
        ref_hot = saw4_encode_hot_row_128([f32_to_f16_bits(v) for v in rows_ovf[63]], [0])
        bad_ovf = simulate_q4_prep_5in1_archive_block(
            rows_ovf, 127, fault_missing_fp16_overflow_bad=True
        )[127]
        good_ovf = simulate_q4_prep_5in1_archive_block(rows_ovf, 127)[127]
        self.assertEqual(ref_hot[0], 0x7C00)
        self.assertEqual(bad_ovf[0], 0x7BFF, "Missing FP16 overflow reduction yields scale=0x7bff instead of 0x7c00!")
        self.assertNotEqual(bad_ovf, ref_hot)
        self.assertEqual(good_ovf, ref_hot)

    def test_witness_W6_step3_and_step4_prepare_batch_poisoning(self) -> None:
        """W6 (R6): Unconditional prepare_batch in step4 poisons window replay to COLD_AHEAD, losing 17 rows."""
        sim_bad = DualGpuHotTailSim(n_seqs=2, faults=SimFaults(r6_step4_unconditional_prepare_batch=True))
        sim_bad.prepare_batch(sim_bad.e0, [0, 1])
        for s in (0, 1):
            for p in range(17):
                sim_bad.e0.write_cold_batch_step(s, p, 2)
                sim_bad.e1.write_cold_batch_step(s, p, 2)
                sim_bad.e0.set_pos(s, p + 1)
                sim_bad.e1.set_pos(s, p + 1)
                sim_bad._record_expected(s, p, 2)
        sim_bad.musa_sym_pp_step4([0, 1], token_tag=5, win_len=2, fallback=False)
        # All 17 prior batch rows are missing from hot_tail because prepare_single was never called!
        lost_e0 = sum(
            1 for p in range(17)
            if sim_bad.e0.read_single_step_tail(0, 19, 3)[p] != sim_bad.expected_kv[(3, 0, p)]
        )
        self.assertEqual(lost_e0, 17)


class TestWaveM10M2ClosedLoopMetaQA(unittest.TestCase):
    """Closed-loop Meta-QA: 2 Heterogeneous Goldens (0% FP) + 25 Single-Point Mutants (100% kill)."""

    def test_golden_style_A_zero_false_positives(self) -> None:
        violations = audit_wave_m10m2(GOLDEN_A_CUDA, GOLDEN_A_SAW4, GOLDEN_A_SEAMS_CPP)
        self.assertEqual(violations, [], f"Golden Style A false positives: {violations}")

    def test_golden_style_B_zero_false_positives(self) -> None:
        violations = audit_wave_m10m2(GOLDEN_B_CUDA, GOLDEN_B_SAW4, GOLDEN_B_SEAMS_CPP)
        self.assertEqual(violations, [], f"Golden Style B false positives: {violations}")

    def test_all_25_targeted_mutants_killed_on_exact_rule_id(self) -> None:
        mutants = _build_mutants()
        self.assertGreaterEqual(len(mutants), 25)
        for name, expected_rule, cuda_s, saw4_s, cpp_s in mutants:
            with self.subTest(mutant=name, expected_rule=expected_rule):
                violations = audit_wave_m10m2(cuda_s, saw4_s, cpp_s)
                hit_rules = {r for r, _ in violations}
                self.assertIn(
                    expected_rule,
                    hit_rules,
                    f"Mutant `{name}` ESCAPED `{expected_rule}`! Got violations={violations}",
                )


class TestWaveM10M2LiveRepoStaticContract(unittest.TestCase):
    """Live Repo static contract audit against seams_cuda.cpp, saw4.hip, seams.cpp."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.seams_cuda_src = SEAMS_CUDA_PATH.read_text(encoding="utf-8")
        cls.saw4_src = SAW4_HIP_PATH.read_text(encoding="utf-8")
        cls.seams_cpp_src = SEAMS_CPP_PATH.read_text(encoding="utf-8")
        cls.violations = audit_wave_m10m2(cls.seams_cuda_src, cls.saw4_src, cls.seams_cpp_src)

    def _assert_rule_clean(self, rule_id: str) -> None:
        rule_errs = [msg for r, msg in self.violations if r == rule_id]
        self.assertEqual(
            rule_errs,
            [],
            f"Live repo violates {rule_id}:\n  - " + "\n  - ".join(rule_errs),
        )

    def test_live_R1_q4_hot_tail_init_excludes_blk40(self) -> None:
        self._assert_rule_clean("R1")

    def test_live_R2_sync_all_layers_and_q4save_handle_kHotTailSync(self) -> None:
        self._assert_rule_clean("R2")

    def test_live_R3_q4rows_mixed_sparse_q_rotated_and_dense0_fence(self) -> None:
        self._assert_rule_clean("R3")

    def test_live_R4_copy_seq_tco_next_walk_and_raii(self) -> None:
        self._assert_rule_clean("R4")

    def test_live_R5_saw4_row63_register_archive_cur_bad_and_fp16_overflow(self) -> None:
        self._assert_rule_clean("R5")

    def test_live_R6_step3_and_step4_hot_tail_prepare_single_split(self) -> None:
        self._assert_rule_clean("R6")


if __name__ == "__main__":
    unittest.main(verbosity=2)
