#!/usr/bin/env python3
"""Wave M2 adversarial TDD RED test suite:
SAW4 hot_tail <-> q4rows bidirectional coherence state machine.

Covers ordered requirements R1..R12 compressed into:
  1. Real Dual-GPU (GPU0 + GPU1) QSA Cold-SAW4 / Hot-FP16 discrete-event coherence simulator
     faithfully modeling saw4.hip 64-row in-kernel archive overwrite semantics, bound_ vs
     seqs_[s].pos divergence, MUSA Graph recording_ mode, and all state transitions.
  2. Constrained Combinatorial Testing (CCT) table (20 physically meaningful subsets of 2^12,
     prioritizing degenerate, multi-requirement interactions, ordering traps, and failure/cleanup).
  3. 12 simulator fault-injection adversarial counterexamples proving every classic DevOps
     shortcut produces observable stale KV reads, Cold SAW4 corruption, or illegal 0-row restores.
  4. Real C++ source contract audit (S01..S12) using comment-stripped brace-balanced function
     extraction across `features/turboquant-kv/src/seams_cuda.cpp` and
     `features/grouped-moe/src/seams.cpp`, plus 12 source-level mutation self-checks proving
     each audit rule is falsifiable and cannot be fooled by comments or partial wiring.
"""
from __future__ import annotations

import pathlib
import re
import sys
from dataclasses import dataclass, field
from typing import Callable

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CUDA = ROOT / "features/turboquant-kv/src/seams_cuda.cpp"
SEAMS_MOE = ROOT / "features/grouped-moe/src/seams.cpp"

K_HOT_BLOCK = 64
K_HOT_SLOTS = 128

# Ordered 3-state coherence enum (R1)
SYNC = 0
HOT_AHEAD = 1
COLD_AHEAD = 2
STATE_NAMES = {SYNC: "SYNC", HOT_AHEAD: "HOT_AHEAD", COLD_AHEAD: "COLD_AHEAD"}

# Ordered requirements R1..R12
REQUIREMENTS = (
    "R1:  Q4HotTailArena 3-state seq_state (SYNC/HOT_AHEAD/COLD_AHEAD), sized n_seqs, init SYNC",
    "R2:  prepare_batch walks PP e->next_, reads live bound_/seqs_[s].pos, flushes HOT_AHEAD -> COLD_AHEAD",
    "R3:  Defect A: batch_step_cuda calls prepare_batch BEFORE original_batch_step; weak C ABI in step3 & step4",
    "R4:  q4rows unconditionally marks touched r.seq COLD_AHEAD (even recording_); flush gated by HOT_AHEAD",
    "R5:  prepare_single restores [pos&~63, pos) when COLD_AHEAD & (pos&63)!=0, never rows==0, exits COLD_AHEAD",
    "R6:  Defect B: q4attn (!recording_) + musa_sym_pp_bgen_mtp_tiktok (&e0 & e1) prepare_single BEFORE graph",
    "R7:  q4store handles HOT_AHEAD (flush) AND COLD_AHEAD (restore prefix, never overwrite cold) -> SYNC",
    "R8:  reset(Engine*) resets seq_state[bound_] = SYNC unconditionally BEFORE `if (!extensions_active())`",
    "R9:  copy_seq(from, to) propagates seq_state[to]=seq_state[from], skips redundant hot memcpy if COLD_AHEAD",
    "R10: load_state restores non-64-aligned prefix on COLD_AHEAD/cross-block rollback and sets seq_state=SYNC",
    "R11: 64-row archive boundary invariance: 0 stale reads & 0 Cold SAW4 corruptions across mixed transitions",
    "R12: Falsifiability: 12 simulator fault injections + 12 source mutations must all fail loudly",
)


# ============================================================================
# 1. Real Dual-GPU KV Plane Discrete-Event Coherence Simulator
# ============================================================================

@dataclass
class FaultFlags:
    """Classic DevOps shortcut faults injectable into the simulator."""
    skip_batch_flush_on_rec: bool = False          # Defect A: rely only on q4rows !recording_ flush
    skip_gpu1_batch_walk: bool = False             # Forget to walk e->next_ in prepare_batch
    skip_q4rows_mark_cold_on_rec: bool = False     # Only mark COLD_AHEAD when !recording_
    blind_flush_cold_ahead_in_q4rows: bool = False # Flush stale hot over cold in q4rows
    skip_tiktok_prepare_single: bool = False       # Defect B: forget prepare_single in tiktok
    skip_tiktok_e1_prepare: bool = False           # Call prepare_single only for e0, forget e1
    skip_q4store_restore_cold: bool = False        # Forget restore in q4store when COLD_AHEAD
    blind_flush_cold_in_q4store: bool = False      # Flush stale hot over cold in q4store
    skip_reset_before_ext_guard: bool = False      # Put reset_seq AFTER `if (!extensions_active())`
    skip_copy_seq_state_prop: bool = False         # Copy hot VRAM but forget seq_state[to]=from
    always_copy_hot_on_cold_ahead: bool = False    # Redundant hot memcpy when COLD_AHEAD
    read_stale_seqs_pos_for_bound: bool = False    # Read seqs_[s].pos instead of pos_ when s==bound_
    restore_zero_rows_on_aligned: bool = False     # Call restore with rows==0 when (pos&63)==0
    skip_clear_cold_on_aligned_single: bool = False# Leave COLD_AHEAD stuck when (pos&63)==0
    skip_load_state_cold_restore: bool = False     # Only restore on cross-block rollback, ignore COLD_AHEAD


@dataclass
class CardSim:
    device: int
    n_qsa: int
    n_seqs: int
    hot_enabled: bool = True
    extensions_active: bool = False
    bound: int = 0
    pos: int = 0
    seqs_pos: list[int] = field(default_factory=list)
    seq_state: list[int] = field(default_factory=list)
    # cold[qi][seq][p] = token_tag (None means uninitialized/zero)
    cold: list[list[dict[int, int]]] = field(default_factory=list)
    # hot[qi][seq][slot 0..127] = token_tag (None means zero/uninitialized)
    hot: list[list[list[int | None]]] = field(default_factory=list)
    # oracle[qi][seq][p] = authoritative expected token_tag
    oracle: list[list[dict[int, int]]] = field(default_factory=list)
    # saved snapshots for load_state: snap_id -> (pos, oracle_copy, cold_copy)
    snaps: dict[int, tuple[int, list[dict[int, int]], list[dict[int, int]]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.seqs_pos = [0] * self.n_seqs
        self.seq_state = [SYNC] * self.n_seqs
        self.cold = [[{} for _ in range(self.n_seqs)] for _ in range(self.n_qsa)]
        self.hot = [[[None] * K_HOT_SLOTS for _ in range(self.n_seqs)] for _ in range(self.n_qsa)]
        self.oracle = [[{} for _ in range(self.n_seqs)] for _ in range(self.n_qsa)]

    def hold(self, seq: int) -> None:
        if seq == self.bound:
            return
        self.seqs_pos[self.bound] = self.pos
        self.bound = seq
        self.pos = self.seqs_pos[seq]

    def live_pos(self, seq: int, fault_stale_bound: bool = False) -> int:
        if fault_stale_bound:
            return self.seqs_pos[seq]
        return self.pos if seq == self.bound else self.seqs_pos[seq]

    def set_pos(self, seq: int, new_pos: int) -> None:
        if seq == self.bound:
            self.pos = new_pos
        else:
            self.seqs_pos[seq] = new_pos


@dataclass
class SimMetrics:
    stale_reads: int = 0
    cold_corruptions: int = 0
    illegal_zero_restores: int = 0
    unnecessary_copies: int = 0
    flushes: int = 0
    restores: int = 0
    hot_copies: int = 0
    errors: list[str] = field(default_factory=list)


class DualGpuKvSim:
    """Faithful dual-S80 (GPU0 + GPU1) SAW4 hot_tail <-> q4rows simulator."""

    def __init__(
        self,
        n_seqs: int = 10,
        n_qsa_per_card: int = 2,
        hot_enabled: bool = True,
        extensions_active: bool = False,
        faults: FaultFlags | None = None,
    ) -> None:
        self.n_seqs = n_seqs
        self.hot_enabled = hot_enabled
        self.faults = faults or FaultFlags()
        self.cards = [
            CardSim(0, n_qsa_per_card, n_seqs, hot_enabled, extensions_active),
            CardSim(1, n_qsa_per_card, n_seqs, hot_enabled, extensions_active),
        ]
        self.metrics = SimMetrics()
        self._tag_gen = 1000

    def _next_tag(self) -> int:
        self._tag_gen += 1
        return self._tag_gen

    def _valid_seq(self, seq: int) -> bool:
        return 0 <= seq < self.n_seqs

    def _flush_layer(self, c: CardSim, qi: int, seq: int, end_pos: int) -> None:
        if not c.hot_enabled or not self._valid_seq(seq):
            return
        if end_pos <= 0 or (end_pos & (K_HOT_BLOCK - 1)) == 0:
            return
        first = end_pos & ~(K_HOT_BLOCK - 1)
        self.metrics.flushes += 1
        for p in range(first, end_pos):
            val = c.hot[qi][seq][p & (K_HOT_SLOTS - 1)]
            exp = c.oracle[qi][seq].get(p)
            if val is None or val != exp:
                self.metrics.cold_corruptions += 1
                self.metrics.errors.append(
                    f"dev{c.device} L{qi} seq{seq} flush overwrote cold[{p}] with stale hot={val} (expected {exp})"
                )
            if val is not None:
                c.cold[qi][seq][p] = val
            else:
                c.cold[qi][seq].pop(p, None)

    def _restore_layer(self, c: CardSim, qi: int, seq: int, r_start: int, r_rows: int) -> None:
        if not c.hot_enabled or not self._valid_seq(seq):
            return
        if r_rows <= 0:
            self.metrics.illegal_zero_restores += 1
            self.metrics.errors.append(f"dev{c.device} L{qi} seq{seq} illegal saw4_restore rows={r_rows}")
            return
        self.metrics.restores += 1
        for p in range(r_start, r_start + r_rows):
            val = c.cold[qi][seq].get(p)
            exp = c.oracle[qi][seq].get(p)
            if val is None or val != exp:
                self.metrics.stale_reads += 1
                self.metrics.errors.append(
                    f"dev{c.device} L{qi} seq{seq} restore read stale cold[{p}]={val} (expected {exp})"
                )
            c.hot[qi][seq][p & (K_HOT_SLOTS - 1)] = val

    def _verify_cold_range(self, c: CardSim, qi: int, seq: int, end_pos: int, ctx: str) -> None:
        for p in range(0, end_pos):
            val = c.cold[qi][seq].get(p)
            exp = c.oracle[qi][seq].get(p)
            if val != exp:
                self.metrics.stale_reads += 1
                self.metrics.errors.append(
                    f"dev{c.device} L{qi} seq{seq} {ctx} cold[{p}]={val} != oracle {exp}"
                )

    def _verify_hybrid_range(self, c: CardSim, qi: int, seq: int, end_pos: int, ctx: str) -> None:
        cold_end = end_pos & ~(K_HOT_BLOCK - 1)
        for p in range(0, cold_end):
            val = c.cold[qi][seq].get(p)
            exp = c.oracle[qi][seq].get(p)
            if val != exp:
                self.metrics.stale_reads += 1
                self.metrics.errors.append(
                    f"dev{c.device} L{qi} seq{seq} {ctx} hybrid cold[{p}]={val} != oracle {exp}"
                )
        for p in range(cold_end, end_pos):
            val = c.hot[qi][seq][p & (K_HOT_SLOTS - 1)] if c.hot_enabled else c.cold[qi][seq].get(p)
            exp = c.oracle[qi][seq].get(p)
            if val != exp:
                self.metrics.stale_reads += 1
                self.metrics.errors.append(
                    f"dev{c.device} L{qi} seq{seq} {ctx} hybrid hot[{p}]={val} != oracle {exp}"
                )

    # --- Contract APIs ---

    def prepare_batch(self, seqs: list[int]) -> None:
        if not self.hot_enabled or not seqs:
            return
        cards = [self.cards[0]] if self.faults.skip_gpu1_batch_walk else self.cards
        for c in cards:
            for s in seqs:
                if not self._valid_seq(s):
                    continue
                st = c.seq_state[s]
                if st == HOT_AHEAD:
                    end_pos = c.live_pos(s, self.faults.read_stale_seqs_pos_for_bound)
                    for qi in range(c.n_qsa):
                        self._flush_layer(c, qi, s, end_pos)
                    c.seq_state[s] = COLD_AHEAD
                # SYNC stays SYNC until q4rows actually writes Cold; COLD_AHEAD is O(1) no-op.

    def prepare_single_card(self, c: CardSim, seq: int, pos: int) -> None:
        if not c.hot_enabled or not self._valid_seq(seq):
            return
        if c.seq_state[seq] != COLD_AHEAD:
            return
        rem = pos & (K_HOT_BLOCK - 1)
        if pos > 0 and rem != 0:
            r_start = pos & ~(K_HOT_BLOCK - 1)
            for qi in range(c.n_qsa):
                self._restore_layer(c, qi, seq, r_start, rem)
            c.seq_state[seq] = HOT_AHEAD
        else:
            if self.faults.restore_zero_rows_on_aligned:
                for qi in range(c.n_qsa):
                    self._restore_layer(c, qi, seq, pos, 0)
            if not self.faults.skip_clear_cold_on_aligned_single:
                c.seq_state[seq] = HOT_AHEAD

    def q4store_prefill(self, seq: int, n_rows: int, recording: bool = False) -> None:
        if n_rows <= 0 or not self._valid_seq(seq):
            return
        tags = [self._next_tag() for _ in range(n_rows)]
        for c in self.cards:
            c.hold(seq)
            pos = c.pos
            if c.hot_enabled and not recording and pos > 0 and (pos & (K_HOT_BLOCK - 1)) != 0:
                st = c.seq_state[seq]
                if st == HOT_AHEAD or (st == COLD_AHEAD and self.faults.blind_flush_cold_in_q4store):
                    for qi in range(c.n_qsa):
                        self._flush_layer(c, qi, seq, pos)
                elif st == COLD_AHEAD and not self.faults.skip_q4store_restore_cold:
                    r_start = pos & ~(K_HOT_BLOCK - 1)
                    r_rows = pos - r_start
                    for qi in range(c.n_qsa):
                        self._restore_layer(c, qi, seq, r_start, r_rows)
            for qi in range(c.n_qsa):
                for j, tag in enumerate(tags):
                    p = pos + j
                    c.oracle[qi][seq][p] = tag
                    c.cold[qi][seq][p] = tag
                    if c.hot_enabled:
                        c.hot[qi][seq][p & (K_HOT_SLOTS - 1)] = tag
                self._verify_cold_range(c, qi, seq, pos + n_rows, "q4store")
            c.pos = pos + n_rows
            if c.hot_enabled:
                c.seq_state[seq] = SYNC

    def q4attn_single(self, seq: int, wlen: int = 1, keep_n: int | None = None, recording: bool = False) -> None:
        if wlen <= 0 or not self._valid_seq(seq):
            return
        if keep_n is None:
            keep_n = wlen
        tags = [self._next_tag() for _ in range(wlen)]
        for c in self.cards:
            c.hold(seq)
            pos = c.pos
            if c.hot_enabled and not recording:
                self.prepare_single_card(c, seq, pos)
            for qi in range(c.n_qsa):
                for j, tag in enumerate(tags):
                    p = pos + j
                    c.oracle[qi][seq][p] = tag
                    if c.hot_enabled:
                        c.hot[qi][seq][p & (K_HOT_SLOTS - 1)] = tag
                        # Exact saw4.hip:1147-1156 64-row archive boundary overwrite!
                        if (p & (K_HOT_BLOCK - 1)) == (K_HOT_BLOCK - 1):
                            blk_start = p - (K_HOT_BLOCK - 1)
                            for i in range(K_HOT_BLOCK):
                                rp = blk_start + i
                                hv = c.hot[qi][seq][rp & (K_HOT_SLOTS - 1)]
                                exp = c.oracle[qi][seq].get(rp)
                                if hv is None or hv != exp:
                                    self.metrics.cold_corruptions += 1
                                    self.metrics.errors.append(
                                        f"dev{c.device} L{qi} seq{seq} 64-archive@{p} corrupted cold[{rp}] "
                                        f"with hot={hv} (expected {exp})"
                                    )
                                if hv is not None:
                                    c.cold[qi][seq][rp] = hv
                                else:
                                    c.cold[qi][seq].pop(rp, None)
                    else:
                        c.cold[qi][seq][p] = tag
                    self._verify_hybrid_range(c, qi, seq, p + 1, f"q4attn(rec={recording})")
                # Rollback rejected window rows in oracle (hot ring keeps 128 slots safe)
                for j in range(keep_n, wlen):
                    c.oracle[qi][seq].pop(pos + j, None)
            c.pos = pos + keep_n
            if c.hot_enabled and not recording:
                c.seq_state[seq] = HOT_AHEAD

    def graph_replay_single(self, seq: int, steps: int = 1) -> None:
        """Model captured MUSA Graph replay: GPU writes hot_tail without invoking host C++ q4attn."""
        for _ in range(steps):
            self.q4attn_single(seq, wlen=1, keep_n=1, recording=True)

    def batch_step(self, seqs: list[int], recording: bool = True, is_step3: bool = False) -> None:
        if not seqs:
            return
        # Defect A: prepare_batch BEFORE graph capture/replay!
        if not self.faults.skip_batch_flush_on_rec:
            self.prepare_batch(seqs)
        # Execute q4rows on both cards
        row_tags = {s: self._next_tag() for s in seqs if self._valid_seq(s)}
        for c in self.cards:
            for s in seqs:
                if not self._valid_seq(s):
                    continue
                pos = c.live_pos(s)
                if not recording and c.hot_enabled:
                    if c.seq_state[s] == HOT_AHEAD or (
                        c.seq_state[s] == COLD_AHEAD and self.faults.blind_flush_cold_ahead_in_q4rows
                    ):
                        for qi in range(c.n_qsa):
                            self._flush_layer(c, qi, s, pos)
                tag = row_tags[s]
                for qi in range(c.n_qsa):
                    c.oracle[qi][s][pos] = tag
                    c.cold[qi][s][pos] = tag
                    # q4rows reads strictly Cold SAW4 [0..pos] (never hot_tail!)
                    self._verify_cold_range(
                        c, qi, s, pos + 1, f"q4rows(step3={is_step3},rec={recording})"
                    )
                c.set_pos(s, pos + 1)
                if c.hot_enabled:
                    if not (recording and self.faults.skip_q4rows_mark_cold_on_rec):
                        c.seq_state[s] = COLD_AHEAD

    def bgen_mtp_tiktok(self, seqs: list[int], beats_per_slot: int = 1, wlen: int = 2, keep_n: int = 2) -> None:
        if not seqs:
            return
        # Defect B: prepare_single for BOTH e0 AND e1 BEFORE entering graph capture/replay!
        if not self.faults.skip_tiktok_prepare_single:
            for s in seqs:
                if not self._valid_seq(s):
                    continue
                p0 = self.cards[0].live_pos(s)
                self.prepare_single_card(self.cards[0], s, p0)
                if not self.faults.skip_tiktok_e1_prepare:
                    p1 = self.cards[1].live_pos(s)
                    self.prepare_single_card(self.cards[1], s, p1)
        # First beat captures graph (host q4attn marks HOT_AHEAD if not stuck); subsequent beats replay graph.
        for b_idx in range(beats_per_slot):
            for s in seqs:
                self.q4attn_single(s, wlen=wlen, keep_n=keep_n, recording=True)
                if b_idx == 0:
                    for c in self.cards:
                        if c.hot_enabled and c.seq_state[s] == SYNC:
                            c.seq_state[s] = HOT_AHEAD

    def reset_seq(self, seq: int) -> None:
        if not self._valid_seq(seq):
            return
        for c in self.cards:
            c.hold(seq)
            if c.hot_enabled:
                if not (self.faults.skip_reset_before_ext_guard and not c.extensions_active):
                    c.seq_state[seq] = SYNC
            c.pos = 0
            c.seqs_pos[seq] = 0
            for qi in range(c.n_qsa):
                c.oracle[qi][seq].clear()
                c.cold[qi][seq].clear()
                # Note: upstream reset does NOT cudaMemset hot_k/hot_v! Leftover hot data stays!

    def copy_seq(self, src: int, dst: int) -> None:
        if src == dst or not self._valid_seq(src) or not self._valid_seq(dst):
            return
        for c in self.cards:
            src_pos = c.live_pos(src)
            c.set_pos(dst, src_pos)
            for qi in range(c.n_qsa):
                c.oracle[qi][dst] = dict(c.oracle[qi][src])
                c.cold[qi][dst] = dict(c.cold[qi][src])
            if c.hot_enabled:
                src_st = c.seq_state[src]
                if src_st != COLD_AHEAD or self.faults.always_copy_hot_on_cold_ahead:
                    if src_st == COLD_AHEAD:
                        self.metrics.unnecessary_copies += 1
                    self.metrics.hot_copies += 1
                    for qi in range(c.n_qsa):
                        c.hot[qi][dst] = list(c.hot[qi][src])
                if not self.faults.skip_copy_seq_state_prop:
                    c.seq_state[dst] = src_st

    def save_snap(self, seq: int, snap_id: int) -> None:
        for c in self.cards:
            c.hold(seq)
            # Like q4save: flush hot tail into cold before saving snapshot
            if c.hot_enabled and c.seq_state[seq] == HOT_AHEAD:
                for qi in range(c.n_qsa):
                    self._flush_layer(c, qi, seq, c.pos)
                c.seq_state[seq] = SYNC
            c.snaps[snap_id] = (
                c.pos,
                [dict(c.oracle[qi][seq]) for qi in range(c.n_qsa)],
                [dict(c.cold[qi][seq]) for qi in range(c.n_qsa)],
            )

    def load_state(self, seq: int, snap_id: int) -> None:
        if not self._valid_seq(seq):
            return
        for c in self.cards:
            c.hold(seq)
            old_pos = c.pos
            pos, snap_oracle, snap_cold = c.snaps[snap_id]
            c.pos = pos
            for qi in range(c.n_qsa):
                c.oracle[qi][seq] = dict(snap_oracle[qi])
                c.cold[qi][seq] = dict(snap_cold[qi])
            if c.hot_enabled:
                was_cold_ahead = c.seq_state[seq] == COLD_AHEAD
                cross_block_rb = pos < old_pos and pos < (old_pos & ~(K_HOT_BLOCK - 1))
                need_restore = (pos > 0 and (pos & (K_HOT_BLOCK - 1)) != 0) and (
                    cross_block_rb or (was_cold_ahead and not self.faults.skip_load_state_cold_restore)
                )
                if need_restore:
                    r_start = pos & ~(K_HOT_BLOCK - 1)
                    r_rows = pos - r_start
                    for qi in range(c.n_qsa):
                        self._restore_layer(c, qi, seq, r_start, r_rows)
                c.seq_state[seq] = SYNC


# ============================================================================
# 2. Constrained Combinatorial Testing (CCT) Table (20 subsets of 2^12)
# ============================================================================

@dataclass(frozen=True)
class CctCase:
    cid: str
    reqs: tuple[str, ...]
    desc: str
    run: Callable[[DualGpuKvSim], None]
    expected_states: dict[int, int]  # seq -> expected final state on BOTH GPU0 & GPU1
    min_flushes: int = 0
    min_restores: int = 0
    exact_hot_copies: int | None = None
    hot_enabled: bool = True
    extensions_active: bool = False


def _op_c01_degenerate(sim: DualGpuKvSim) -> None:
    sim.prepare_batch([])
    sim.reset_seq(0)
    sim.copy_seq(0, 0)
    sim.copy_seq(-1, 2)
    sim.copy_seq(0, 99)
    sim.prepare_batch([-1, 99])
    sim.q4store_prefill(0, 0)


def _op_c02_defect_a_core(sim: DualGpuKvSim) -> None:
    sim.q4store_prefill(1, 37)
    for _ in range(20):
        sim.q4attn_single(1, wlen=1)
    # pos=57, HOT_AHEAD -> batch_step(recording=True) for 10 steps -> pos=67
    for _ in range(10):
        sim.batch_step([1], recording=True)


def _op_c03_defect_a_and_b_64_boundary(sim: DualGpuKvSim) -> None:
    sim.q4store_prefill(1, 37)
    for _ in range(20):
        sim.q4attn_single(1, wlen=1)
    for _ in range(10):
        sim.batch_step([1], recording=True)
    # pos=67 (COLD_AHEAD) -> tiktok 67 -> 129 crossing 127 archive boundary!
    sim.bgen_mtp_tiktok([1], beats_per_slot=31, wlen=2, keep_n=2)


def _op_c04_full_contract_marathon(sim: DualGpuKvSim) -> None:
    # Exact adversarial sequence mandated by contract item #5:
    # prefill(37) -> single(20->57) -> batch(rec,10->67) -> tiktok(67->129) ->
    # reset -> B=2 -> B=4 -> B=8 -> copy_seq -> load_state rollback!
    sim.q4store_prefill(1, 37)
    for _ in range(20):
        sim.q4attn_single(1, wlen=1)
    for _ in range(10):
        sim.batch_step([1], recording=True)
    sim.bgen_mtp_tiktok([1], beats_per_slot=31, wlen=2, keep_n=2)  # 67 -> 129
    sim.reset_seq(1)

    # B=2: mix prefill + tiktok + batch_step across 64-boundary
    for s in (1, 2):
        sim.q4store_prefill(s, 33 + s)
    sim.bgen_mtp_tiktok([1, 2], beats_per_slot=16, wlen=2, keep_n=2)
    for _ in range(5):
        sim.batch_step([1, 2], recording=True)
    sim.bgen_mtp_tiktok([1, 2], beats_per_slot=10, wlen=2, keep_n=2)

    # B=4: reuse seqs 1,2 after reset + new seqs 3,4
    for s in (1, 2, 3, 4):
        sim.reset_seq(s)
        sim.q4store_prefill(s, 55 + s)
    for _ in range(7):
        sim.batch_step([1, 2, 3, 4], recording=True)
    sim.bgen_mtp_tiktok([1, 2, 3, 4], beats_per_slot=15, wlen=2, keep_n=2)

    # B=8: reuse seqs 1..4 + new seqs 5..8, mix batch -> tiktok -> copy_seq -> load_state
    for s in range(1, 9):
        sim.reset_seq(s)
        sim.q4store_prefill(s, 20 + s * 3)
    sim.save_snap(3, snap_id=1)  # pos=29
    for _ in range(12):
        sim.batch_step(list(range(1, 9)), recording=True)
    sim.bgen_mtp_tiktok(list(range(1, 9)), beats_per_slot=18, wlen=2, keep_n=2)
    for _ in range(4):
        sim.batch_step(list(range(1, 9)), recording=True)
    # copy_seq from COLD_AHEAD seq 2 -> seq 9, then run tiktok on seq 9 across 64-boundary
    sim.copy_seq(2, 9)
    sim.bgen_mtp_tiktok([9], beats_per_slot=20, wlen=2, keep_n=2)
    # load_state rollback on COLD_AHEAD seq 3 back to snap 1 (pos=29), then single across 64-boundary!
    sim.load_state(3, snap_id=1)
    for _ in range(40):
        sim.q4attn_single(3, wlen=1)


def _op_c05_exact_64_boundaries(sim: DualGpuKvSim) -> None:
    # Test pos in {0, 1, 63, 64, 65, 127, 128, 129}: zero illegal rows==0 restores AND COLD_AHEAD cleared!
    for idx, init_len in enumerate((0, 1, 63, 64, 65, 127, 128, 129)):
        s = idx + 1
        if init_len > 0:
            sim.q4store_prefill(s, init_len)
        sim.batch_step([s], recording=True)  # becomes COLD_AHEAD at init_len + 1
        # Make exact 64-aligned seqs hit aligned prepare_single
        if init_len == 63:  # now pos == 64!
            sim.bgen_mtp_tiktok([s], beats_per_slot=3, wlen=2, keep_n=2)  # 64 -> 70
            # Next step MUST NOT think seq is still COLD_AHEAD!
            sim.q4attn_single(s, wlen=1)
        elif init_len == 127:  # now pos == 128!
            sim.q4attn_single(s, wlen=1)  # 128 -> 129
            sim.q4attn_single(s, wlen=1)  # 129 -> 130
        else:
            sim.bgen_mtp_tiktok([s], beats_per_slot=2, wlen=2, keep_n=2)


def _op_c06_reverse_overwrite_q4rows(sim: DualGpuKvSim) -> None:
    # Seq enters q4rows(rec=True) -> pos=67 (COLD_AHEAD, hot has stale pre-64 data),
    # then enters q4rows(rec=False) -> MUST NOT flush stale hot over fresh cold[64..66]!
    sim.q4store_prefill(1, 60)
    for _ in range(7):
        sim.batch_step([1], recording=True)   # pos=67, COLD_AHEAD
    sim.batch_step([1], recording=False)      # pos=68, must NOT blind-flush!
    sim.bgen_mtp_tiktok([1], beats_per_slot=30, wlen=2, keep_n=2)  # cross 127 boundary!


def _op_c07_q4store_after_cold_ahead(sim: DualGpuKvSim) -> None:
    # COLD_AHEAD at non-64-aligned pos=67 -> q4store(5 rows) must restore [64..67), NOT flush stale hot!
    sim.q4store_prefill(1, 62)
    for _ in range(5):
        sim.batch_step([1], recording=True)   # pos=67, COLD_AHEAD
    sim.q4store_prefill(1, 5)                 # pos=72, SYNC
    for _ in range(58):
        sim.q4attn_single(1, wlen=1)          # 72 -> 130 crossing 127 archive!


def _op_c08_q4store_after_hot_ahead(sim: DualGpuKvSim) -> None:
    sim.q4store_prefill(1, 20)
    for _ in range(17):
        sim.q4attn_single(1, wlen=1)          # pos=37, HOT_AHEAD
    sim.q4store_prefill(1, 10)                # flush [0..37), store [37..47) -> SYNC


def _op_c09_step3_after_hot_ahead(sim: DualGpuKvSim) -> None:
    for s in (1, 2):
        sim.q4store_prefill(s, 30 + s)
        for _ in range(9):
            sim.q4attn_single(s, wlen=1)      # HOT_AHEAD at 40, 41
    for _ in range(6):
        sim.batch_step([1, 2], recording=True, is_step3=True)


def _op_c10_bound_vs_seqs_pos_lag(sim: DualGpuKvSim) -> None:
    # Seq 1 stays bound on both cards while advancing from 20 -> 55 (so seqs_pos[1] still lags at 0!).
    sim.q4store_prefill(1, 20)
    for _ in range(35):
        sim.q4attn_single(1, wlen=1)          # bound=1, pos=55, seqs_pos[1]=0!
    sim.batch_step([1], recording=True)       # prepare_batch MUST read pos_=55, not seqs_pos[1]=0!


def _op_c11_reset_without_extensions(sim: DualGpuKvSim) -> None:
    # Pure SAW4 (extensions_active=False!): seq 1 reaches COLD_AHEAD@67, then reset_seq(1) ->
    # MUST reset seq_state[1]=SYNC BEFORE `if (!extensions_active())`!
    sim.q4store_prefill(1, 60)
    for _ in range(7):
        sim.batch_step([1], recording=True)   # COLD_AHEAD @ 67
    sim.reset_seq(1)                          # MUST reset to SYNC!
    # Captured graph replay writes hot[0..2] without running host prepare_single: if reset() left
    # seq_state stuck in COLD_AHEAD, the next non-recording q4attn will clobber hot[0..2] from empty cold!
    sim.graph_replay_single(1, steps=3)       # pos 0 -> 3 (hot[0..2] populated, cold[0..2] empty)
    for _ in range(63):
        sim.q4attn_single(1, wlen=1)          # 3 -> 66 crossing 63 archive!
    # Also test HOT_AHEAD -> reset -> batch_step
    sim.reset_seq(1)
    sim.q4store_prefill(1, 10)
    sim.batch_step([1], recording=True)


def _op_c12_copy_seq_all_three_states(sim: DualGpuKvSim) -> None:
    # 1) SYNC copy (seq 1 -> 4)
    sim.q4store_prefill(1, 35)
    sim.copy_seq(1, 4)
    sim.q4attn_single(4, wlen=1)
    # 2) HOT_AHEAD copy (seq 2 -> 5): dst MUST inherit HOT_AHEAD so batch_step flushes it!
    sim.q4store_prefill(2, 20)
    for _ in range(15):
        sim.q4attn_single(2, wlen=1)          # pos=35, HOT_AHEAD
    sim.copy_seq(2, 5)
    sim.batch_step([5], recording=True)       # MUST flush seq 5!
    # 3) COLD_AHEAD copy (seq 3 -> 6): MUST skip pointless hot memcpy & restore when dst enters single!
    sim.q4store_prefill(3, 60)
    for _ in range(7):
        sim.batch_step([3], recording=True)   # pos=67, COLD_AHEAD
    sim.copy_seq(3, 6)
    sim.bgen_mtp_tiktok([6], beats_per_slot=31, wlen=2, keep_n=2)  # 67 -> 129!


def _op_c13_load_state_cold_and_cross_block(sim: DualGpuKvSim) -> None:
    sim.q4store_prefill(1, 37)
    sim.save_snap(1, snap_id=10)              # pos=37
    sim.q4store_prefill(1, 25)                # pos=62 (SYNC)
    for _ in range(4):
        sim.batch_step([1], recording=True)   # pos=66 (COLD_AHEAD: cold[64..65] live, hot[64..65] NEVER written!)
    sim.save_snap(1, snap_id=20)              # pos=66 (still COLD_AHEAD)
    for _ in range(5):
        sim.batch_step([1], recording=True)   # pos=71, COLD_AHEAD (same 64-block as 66!)
    # Same-block rollback from COLD_AHEAD (71 -> 66): hot[64..65] is empty -> MUST restore [64..66)!
    sim.load_state(1, snap_id=20)
    for _ in range(64):
        sim.q4attn_single(1, wlen=1)          # 66 -> 130 across 127 boundary!
    # Cross-block rollback (130 -> 37) -> MUST restore [0..37) and end SYNC!
    sim.load_state(1, snap_id=10)
    for _ in range(30):
        sim.q4attn_single(1, wlen=1)          # 37 -> 67 across 63 boundary!


def _op_c14_heterogeneous_b4_cohort(sim: DualGpuKvSim) -> None:
    sim.q4store_prefill(1, 37)
    for _ in range(20):
        sim.q4attn_single(1, wlen=1)          # slot 1: HOT_AHEAD @ 57
    sim.q4store_prefill(2, 60)
    for _ in range(7):
        sim.batch_step([2], recording=True)   # slot 2: COLD_AHEAD @ 67
    sim.q4store_prefill(3, 64)                # slot 3: SYNC @ 64
    sim.q4store_prefill(4, 120)
    for _ in range(9):
        sim.q4attn_single(4, wlen=1)          # slot 4: HOT_AHEAD @ 129
    sim.batch_step([1, 2, 3, 4], recording=True)
    sim.bgen_mtp_tiktok([1, 2, 3, 4], beats_per_slot=12, wlen=2, keep_n=2)


def _op_c15_b8_rapid_oscillation(sim: DualGpuKvSim) -> None:
    seqs = list(range(1, 9))
    for s in seqs:
        sim.q4store_prefill(s, 48 + s)
    for _cycle in range(5):
        sim.bgen_mtp_tiktok(seqs, beats_per_slot=7, wlen=2, keep_n=2)
        for _ in range(3):
            sim.batch_step(seqs, recording=True)
    sim.bgen_mtp_tiktok(seqs, beats_per_slot=6, wlen=2, keep_n=2)


def _op_c16_window_rollback_straddling_64(sim: DualGpuKvSim) -> None:
    sim.q4store_prefill(1, 62)
    # Offer [62, 63], reject 63 (keep_n=1 -> pos=63, 64-archive ran with draft row 63 then rolled back)
    sim.q4attn_single(1, wlen=2, keep_n=1)
    # Re-offer [63, 64], accept both (keep_n=2 -> pos=65, 64-archive cleanly overwrote [0..63] with true row 63!)
    sim.q4attn_single(1, wlen=2, keep_n=2)
    # Switch immediately to batch_step at pos=65 -> must flush row 64!
    sim.batch_step([1], recording=True)       # pos=66, COLD_AHEAD
    # Switch back to tiktok -> must restore [64, 66) and cross 127!
    sim.bgen_mtp_tiktok([1], beats_per_slot=32, wlen=2, keep_n=2)


def _op_c17_pp_dual_gpu_symmetry(sim: DualGpuKvSim) -> None:
    sim.q4store_prefill(1, 45)
    sim.q4store_prefill(2, 50)
    sim.bgen_mtp_tiktok([1, 2], beats_per_slot=8, wlen=2, keep_n=2)
    sim.batch_step([1, 2], recording=True)
    sim.bgen_mtp_tiktok([1, 2], beats_per_slot=10, wlen=2, keep_n=2)
    assert sim.cards[0].seq_state == sim.cards[1].seq_state
    assert sim.cards[0].pos == sim.cards[1].pos


def _op_c18_graph_capture_idempotency(sim: DualGpuKvSim) -> None:
    # Repeated tiktok graph replays after prepare_single must NOT re-trigger restore on every beat
    sim.q4store_prefill(1, 60)
    for _ in range(7):
        sim.batch_step([1], recording=True)
    sim.bgen_mtp_tiktok([1], beats_per_slot=10, wlen=2, keep_n=2)
    r_after_first = sim.metrics.restores
    sim.bgen_mtp_tiktok([1], beats_per_slot=10, wlen=2, keep_n=2)
    assert sim.metrics.restores == r_after_first, "Redundant restore when already HOT_AHEAD!"


def _op_c19_batch_o1_idempotency(sim: DualGpuKvSim) -> None:
    # Repeated batch_step calls after first flush must be O(1) zero-flush no-ops!
    sim.q4store_prefill(1, 20)
    for _ in range(15):
        sim.q4attn_single(1, wlen=1)          # HOT_AHEAD @ 35
    sim.batch_step([1], recording=True)
    f_after_first = sim.metrics.flushes
    assert f_after_first > 0
    for _ in range(10):
        sim.batch_step([1], recording=True)
    assert sim.metrics.flushes == f_after_first, "Redundant flush when already COLD_AHEAD!"


def _op_c20_hot_tail_disabled_noop(sim: DualGpuKvSim) -> None:
    sim.q4store_prefill(1, 37)
    for _ in range(10):
        sim.q4attn_single(1, wlen=1)
    for _ in range(10):
        sim.batch_step([1], recording=True)
    sim.bgen_mtp_tiktok([1], beats_per_slot=10, wlen=2, keep_n=2)
    sim.copy_seq(1, 2)
    sim.reset_seq(1)


CCT_CASES: tuple[CctCase, ...] = (
    CctCase("C01", ("R1", "R8", "R9"), "Empty/degenerate bounds & self-copy", _op_c01_degenerate, {0: SYNC}),
    CctCase("C02", ("R1", "R2", "R3", "R4"), "Defect A core: single->batch(rec)", _op_c02_defect_a_core, {1: COLD_AHEAD}, min_flushes=4),
    CctCase("C03", ("R2", "R3", "R4", "R5", "R6", "R11"), "Defect A+B across 64-boundary", _op_c03_defect_a_and_b_64_boundary, {1: HOT_AHEAD}, min_flushes=4, min_restores=4),
    CctCase("C04", ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11"), "Full contract #5 marathon", _op_c04_full_contract_marathon, {1: COLD_AHEAD, 3: HOT_AHEAD, 9: HOT_AHEAD}, min_flushes=4, min_restores=4),
    CctCase("C05", ("R4", "R5", "R6", "R11"), "Exact 64-alignment pos in {0,1,63,64,65,127,128,129}", _op_c05_exact_64_boundaries, {1: HOT_AHEAD, 3: HOT_AHEAD, 4: HOT_AHEAD, 7: HOT_AHEAD}, min_restores=4),
    CctCase("C06", ("R4", "R5", "R11"), "Reverse-overwrite trap: q4rows(rec)->q4rows(!rec)", _op_c06_reverse_overwrite_q4rows, {1: HOT_AHEAD}, min_restores=4),
    CctCase("C07", ("R4", "R7", "R11"), "q4store after COLD_AHEAD @ pos=67", _op_c07_q4store_after_cold_ahead, {1: HOT_AHEAD}, min_restores=4),
    CctCase("C08", ("R1", "R7"), "q4store after HOT_AHEAD @ pos=37 -> SYNC", _op_c08_q4store_after_hot_ahead, {1: SYNC}, min_flushes=4),
    CctCase("C09", ("R2", "R3", "R4"), "step3 after HOT_AHEAD on dual-GPU PP", _op_c09_step3_after_hot_ahead, {1: COLD_AHEAD, 2: COLD_AHEAD}, min_flushes=8),
    CctCase("C10", ("R2", "R3"), "bound_ vs seqs_[s].pos divergence", _op_c10_bound_vs_seqs_pos_lag, {1: COLD_AHEAD}, min_flushes=4),
    CctCase("C11", ("R8", "R11"), "reset() with extensions_active=False (pure SAW4)", _op_c11_reset_without_extensions, {1: COLD_AHEAD}, extensions_active=False),
    CctCase("C12", ("R2", "R5", "R9", "R11"), "copy_seq across SYNC/HOT_AHEAD/COLD_AHEAD", _op_c12_copy_seq_all_three_states, {4: HOT_AHEAD, 5: COLD_AHEAD, 6: HOT_AHEAD}, min_flushes=4, min_restores=4, exact_hot_copies=4),
    CctCase("C13", ("R4", "R10", "R11"), "load_state same-block COLD_AHEAD + cross-block rollback", _op_c13_load_state_cold_and_cross_block, {1: HOT_AHEAD}, min_restores=8),
    CctCase("C14", ("R2", "R3", "R4", "R5", "R6"), "Heterogeneous B=4 cohort entering batch then tiktok", _op_c14_heterogeneous_b4_cohort, {1: HOT_AHEAD, 2: HOT_AHEAD, 3: HOT_AHEAD, 4: HOT_AHEAD}, min_flushes=8, min_restores=12),
    CctCase("C15", ("R2", "R4", "R5", "R6", "R11"), "B=8 rapid tiktok<->batch oscillation across 3x64 bounds", _op_c15_b8_rapid_oscillation, {s: HOT_AHEAD for s in range(1, 9)}, min_flushes=16, min_restores=16),
    CctCase("C16", ("R2", "R5", "R11"), "Window rollback straddling 64-boundary + batch + tiktok", _op_c16_window_rollback_straddling_64, {1: HOT_AHEAD}, min_flushes=4, min_restores=4),
    CctCase("C17", ("R2", "R6"), "PP GPU0/GPU1 strict symmetry invariant", _op_c17_pp_dual_gpu_symmetry, {1: HOT_AHEAD, 2: HOT_AHEAD}, min_flushes=8, min_restores=8),
    CctCase("C18", ("R5", "R6"), "O(1) steady-state zero-restore idempotency in tiktok", _op_c18_graph_capture_idempotency, {1: HOT_AHEAD}, min_restores=4),
    CctCase("C19", ("R2", "R4"), "O(1) steady-state zero-flush idempotency in batch_step", _op_c19_batch_o1_idempotency, {1: COLD_AHEAD}, min_flushes=4),
    CctCase("C20", ("R1", "R8", "R9"), "HERD_MUSA_QSA_HOT_TAIL=0 disabled safe no-op", _op_c20_hot_tail_disabled_noop, {1: SYNC, 2: SYNC}, exact_hot_copies=0, hot_enabled=False),
)


def run_cct_suite() -> list[str]:
    failures: list[str] = []
    for tc in CCT_CASES:
        sim = DualGpuKvSim(hot_enabled=tc.hot_enabled, extensions_active=tc.extensions_active)
        try:
            tc.run(sim)
        except AssertionError as exc:
            failures.append(f"{tc.cid} ({tc.desc}): assertion failed: {exc}")
            continue
        m = sim.metrics
        if m.stale_reads != 0 or m.cold_corruptions != 0 or m.illegal_zero_restores != 0 or m.unnecessary_copies != 0:
            failures.append(
                f"{tc.cid} ({tc.desc}): signature violation stale={m.stale_reads} "
                f"corrupt={m.cold_corruptions} zero_rest={m.illegal_zero_restores} "
                f"unnec_cp={m.unnecessary_copies} sample={m.errors[:2]}"
            )
        if m.flushes < tc.min_flushes:
            failures.append(f"{tc.cid}: flushes={m.flushes} < expected min {tc.min_flushes}")
        if m.restores < tc.min_restores:
            failures.append(f"{tc.cid}: restores={m.restores} < expected min {tc.min_restores}")
        if tc.exact_hot_copies is not None and m.hot_copies != tc.exact_hot_copies:
            failures.append(f"{tc.cid}: hot_copies={m.hot_copies} != expected {tc.exact_hot_copies}")
        for seq, exp_st in tc.expected_states.items():
            for c in sim.cards:
                if c.seq_state[seq] != exp_st:
                    failures.append(
                        f"{tc.cid}: dev{c.device} seq{seq} state={STATE_NAMES[c.seq_state[seq]]} "
                        f"!= expected {STATE_NAMES[exp_st]}"
                    )
    return failures


# ============================================================================
# 3. 12 Simulator Fault-Injection Counterexamples (R12)
# ============================================================================

def _op_m03_sync_into_q4rows_rec(sim: DualGpuKvSim) -> None:
    # Starts SYNC (not HOT_AHEAD), so prepare_batch does not mark COLD_AHEAD; q4rows(rec=True) MUST mark it!
    sim.q4store_prefill(1, 62)
    for _ in range(5):
        sim.batch_step([1], recording=True)   # pos=67, cold[64..66] live, hot[64..66] empty
    sim.bgen_mtp_tiktok([1], beats_per_slot=31, wlen=2, keep_n=2)  # cross 127 archive!


SIM_MUTATIONS: tuple[tuple[str, FaultFlags, Callable[[DualGpuKvSim], None], str], ...] = (
    ("M01_defect_a_skip_batch_flush", FaultFlags(skip_batch_flush_on_rec=True), _op_c02_defect_a_core, "stale_reads"),
    ("M02_forget_gpu1_next_walk", FaultFlags(skip_gpu1_batch_walk=True), _op_c02_defect_a_core, "stale_reads"),
    ("M03_skip_q4rows_mark_cold_rec", FaultFlags(skip_q4rows_mark_cold_on_rec=True), _op_m03_sync_into_q4rows_rec, "cold_corruptions"),
    ("M04_blind_flush_cold_in_q4rows", FaultFlags(blind_flush_cold_ahead_in_q4rows=True), _op_c06_reverse_overwrite_q4rows, "cold_corruptions"),
    ("M05_defect_b_skip_tiktok_prep", FaultFlags(skip_tiktok_prepare_single=True), _op_c03_defect_a_and_b_64_boundary, "cold_corruptions"),
    ("M06_skip_tiktok_e1_prep", FaultFlags(skip_tiktok_e1_prepare=True), _op_c03_defect_a_and_b_64_boundary, "cold_corruptions"),
    ("M07_skip_q4store_cold_restore", FaultFlags(skip_q4store_restore_cold=True), _op_c07_q4store_after_cold_ahead, "cold_corruptions"),
    ("M08_blind_flush_cold_in_q4store", FaultFlags(blind_flush_cold_in_q4store=True), _op_c07_q4store_after_cold_ahead, "cold_corruptions"),
    ("M09_reset_after_ext_guard", FaultFlags(skip_reset_before_ext_guard=True), _op_c11_reset_without_extensions, "stale_reads"),
    ("M10_copy_seq_forget_state_prop", FaultFlags(skip_copy_seq_state_prop=True), _op_c12_copy_seq_all_three_states, "stale_reads"),
    ("M11_copy_seq_redundant_cold_cp", FaultFlags(always_copy_hot_on_cold_ahead=True), _op_c12_copy_seq_all_three_states, "unnecessary_copies"),
    ("M12_bound_pos_lag_and_zero_rest", FaultFlags(read_stale_seqs_pos_for_bound=True, restore_zero_rows_on_aligned=True),
     lambda sim: (_op_c10_bound_vs_seqs_pos_lag(sim), _op_c05_exact_64_boundaries(sim)), "illegal_zero_restores"),
    ("M13_load_state_skip_cold_rest", FaultFlags(skip_load_state_cold_restore=True), _op_c13_load_state_cold_and_cross_block, "cold_corruptions"),
    ("M14_aligned_single_stuck_cold", FaultFlags(skip_clear_cold_on_aligned_single=True), _op_c05_exact_64_boundaries, "stale_reads"),
)


def run_sim_mutation_self_checks() -> list[str]:
    failures: list[str] = []
    for mid, faults, op, expected_metric in SIM_MUTATIONS:
        sim = DualGpuKvSim(faults=faults)
        caught = False
        try:
            op(sim)
        except AssertionError:
            caught = True
        val = getattr(sim.metrics, expected_metric)
        if not caught and val == 0:
            failures.append(f"Sim mutation {mid} was NOT caught (metric {expected_metric} == 0, metrics={sim.metrics})")
    return failures


# ============================================================================
# 4. Comment-Stripped Brace-Balanced Real C++ Source Contract Auditor (S01..S12)
# ============================================================================

def strip_cpp_comments_and_strings(src: str) -> str:
    """Replace // comments, /* */ comments, and string literals with spaces preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
        elif ch in ('"', "'"):
            # Preserve exact C linkage specifier `"C"` while stripping all other string contents.
            if ch == '"' and src[i:i + 3] == '"C"':
                out.append('"C"')
                i += 3
                continue
            quote = ch
            out.append(quote)
            i += 1
            while i < n:
                c2 = src[i]
                if c2 == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if c2 == quote:
                    out.append(quote)
                    i += 1
                    break
                out.append("\n" if c2 == "\n" else " ")
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def extract_all_blocks(clean_src: str, header_re: str) -> list[str]:
    """Extract all brace-balanced C++ struct/function bodies matching header_re."""
    blocks: list[str] = []
    for m in re.finditer(header_re, clean_src, re.MULTILINE | re.DOTALL):
        brace_start = clean_src.find("{", m.end() - 1)
        if brace_start < 0:
            continue
        depth = 0
        for idx in range(brace_start, len(clean_src)):
            c = clean_src[idx]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    blocks.append(clean_src[m.start():idx + 1])
                    break
    return blocks


def extract_block(clean_src: str, header_re: str) -> str | None:
    """Extract first brace-balanced C++ struct/function body starting at regex match."""
    blocks = extract_all_blocks(clean_src, header_re)
    return blocks[0] if blocks else None


def _has_state_token(text: str, kind: str) -> bool:
    if kind == "sync":
        return bool(re.search(r"\b\w*sync\w*\b", text, re.IGNORECASE))
    if kind == "hot":
        return bool(re.search(r"\b\w*hot_?ahead\w*\b", text, re.IGNORECASE))
    if kind == "cold":
        return bool(re.search(r"\b\w*cold_?ahead\w*\b", text, re.IGNORECASE))
    return False


def audit_sources(cuda_src: str, moe_src: str) -> list[tuple[str, bool, str]]:
    """Return list of (check_id, passed, detail) across S01..S12."""
    c_clean = strip_cpp_comments_and_strings(cuda_src)
    m_clean = strip_cpp_comments_and_strings(moe_src)
    results: list[tuple[str, bool, str]] = []

    def rec(sid: str, ok: bool, detail: str) -> None:
        results.append((sid, ok, detail))

    # S01 (R1): Q4HotTailArena 3-state seq_state vector sized n_seqs, init SYNC
    arena_blk = extract_block(c_clean, r"\bstruct\s+Q4HotTailArena\s*\{")
    init_blk = extract_block(c_clean, r"\bvoid\s+q4_hot_tail_init\s*\([^)]*\)\s*\{")
    s01_arena = (
        arena_blk is not None
        and bool(re.search(r"std::vector<\s*uint8_t\s*>\s+seq_state\s*;", arena_blk))
    )
    s01_states = (
        _has_state_token(c_clean, "hot")
        and _has_state_token(c_clean, "cold")
        and bool(re.search(r"(?:kHotTail|HotTail|Q4HotTail|HOT_TAIL_)\w*Sync|SYNC", c_clean, re.IGNORECASE))
    )
    s01_init = (
        init_blk is not None
        and bool(re.search(r"seq_state\s*\.\s*assign\s*\(\s*(?:size_t\s*\()?\s*n_seqs", init_blk))
    )
    rec(
        "S01",
        s01_arena and s01_states and s01_init,
        f"arena_vec={s01_arena} three_states={s01_states} init_n_seqs={s01_init}",
    )

    # S02 (R2): prepare_batch walks PP e->next_, reads live bound_/seqs_[s].pos, flushes HOT_AHEAD -> COLD_AHEAD
    pb_abi = extract_block(
        c_clean,
        r"extern\s+\"C\"[^{;]*\bherd_q4_hot_tail_prepare_batch\s*\([^{;]*\{",
    )
    pb_helpers = extract_all_blocks(
        c_clean,
        r"\b(?:void|bool|int64_t)\s+q4_hot_tail_(?:prepare_batch|resolve_pos)\w*\s*\([^{;]*\{",
    )
    pb_combined = "\n".join([b for b in ([pb_abi] + pb_helpers) if b])
    s02_exists = pb_abi is not None
    s02_pp_walk = bool(re.search(r"->\s*next_\s*\.\s*get\s*\(\s*\)", pb_combined))
    s02_live_pos = bool(re.search(r"bound(?:_|\s*\(\s*\))", pb_combined)) and bool(re.search(r"seqs_\s*\[", pb_combined)) and bool(re.search(r"->\s*pos_", pb_combined))
    s02_hot_to_cold = (
        _has_state_token(pb_combined, "hot")
        and _has_state_token(pb_combined, "cold")
        and "q4_flush_hot_tail_layer" in pb_combined
    )
    rec(
        "S02",
        s02_exists and s02_pp_walk and s02_live_pos and s02_hot_to_cold,
        f"abi={s02_exists} pp_walk={s02_pp_walk} live_pos={s02_live_pos} hot_to_cold={s02_hot_to_cold}",
    )

    # S03 (R3): batch_step_cuda calls prepare_batch BEFORE original_batch_step
    bs_blk = extract_block(c_clean, r"\bvoid\s+batch_step_cuda\s*\([^)]*\)\s*\{")
    s03_ok = False
    if bs_blk:
        m_prep = re.search(r"\b(?:herd_q4_hot_tail_prepare_batch|q4_hot_tail_prepare_batch\w*)\s*\(", bs_blk)
        m_orig = re.search(r"\boriginal_batch_step\s*\(", bs_blk)
        s03_ok = m_prep is not None and m_orig is not None and m_prep.start() < m_orig.start()
    rec("S03", s03_ok, f"batch_step_cuda prepare_batch before original_batch_step={s03_ok}")

    # S04 (R3): grouped-moe/src/seams.cpp weak ABI + calls in BOTH step3 AND step4 before graph capture/launch
    m_decl_batch = bool(
        re.search(
            r"extern\s+\"C\"[^;]*\bherd_q4_hot_tail_prepare_batch\b[^;]*__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)|"
            r"__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)[^;]*\bherd_q4_hot_tail_prepare_batch\b",
            m_clean,
        )
    )
    step3_blk = extract_block(m_clean, r"\bvoid\s+musa_sym_pp_step3\s*\([^)]*\)\s*\{")
    step4_blk = extract_block(m_clean, r"\bvoid\s+musa_sym_pp_step4\s*\([^)]*\)\s*\{")

    def _called_before(blk: str | None, call_re: str, target_re: str) -> bool:
        if not blk:
            return False
        mc = re.search(call_re, blk)
        mt = re.search(target_re, blk)
        return mc is not None and mt is not None and mc.start() < mt.start()

    s04_step3 = _called_before(step3_blk, r"\bherd_q4_hot_tail_prepare_batch\s*\(", r"\bsym_pp_launch_stage0\s*\(")
    s04_step4 = _called_before(step4_blk, r"\bherd_q4_hot_tail_prepare_batch\s*\(", r"\bsym_pp_window_stage0\s*\(|\bsym_pp_launch_stage0\s*\(")
    rec(
        "S04",
        m_decl_batch and s04_step3 and s04_step4,
        f"weak_decl={m_decl_batch} step3={s04_step3} step4={s04_step4}",
    )

    # S05 (R4): q4rows marks touched r.seq COLD_AHEAD unconditionally (even when recording_)
    # AND guards non-recording flush by HOT_AHEAD (no blind flush over COLD_AHEAD!)
    q4rows_blk = extract_block(c_clean, r"\bvoid\s+q4rows\s*\([^)]*\)\s*\{")
    s05_mark_cold_uncond = False
    s05_flush_gated = False
    if q4rows_blk:
        # Check that COLD_AHEAD marking exists OUTSIDE the `if (!(e->recording_ && !e->direct_) ...)` guard,
        # OR explicitly iterates rows_of_ unconditionally to set COLD_AHEAD.
        rec_guard = extract_block(q4rows_blk, r"if\s*\(\s*!\s*\(\s*e->recording_\s*&&\s*!e->direct_\s*\)[^)]*\)")
        q4rows_without_rec_guard = q4rows_blk.replace(rec_guard, "", 1) if rec_guard else q4rows_blk
        # Either COLD_AHEAD is set outside the !recording_ block, OR there is no !recording_ guard blocking COLD_AHEAD mark
        s05_mark_cold_uncond = (
            _has_state_token(q4rows_without_rec_guard, "cold")
            and "rows_of_" in q4rows_without_rec_guard
        )
        # Flush inside q4rows must be conditioned on HOT_AHEAD (or delegated to a helper checking HOT_AHEAD)
        if "q4_flush_hot_tail_layer" in q4rows_blk:
            s05_flush_gated = _has_state_token(q4rows_blk, "hot")
        else:
            # Delegated to helper (e.g., q4_hot_tail_flush_if_hot / prepare_batch)
            s05_flush_gated = bool(re.search(r"q4_hot_tail_\w*(?:flush|prepare_batch)\w*\s*\(", q4rows_blk))
    rec(
        "S05",
        s05_mark_cold_uncond and s05_flush_gated,
        f"uncond_mark_cold={s05_mark_cold_uncond} flush_gated_hot={s05_flush_gated}",
    )

    # S06 (R5): prepare_single checks COLD_AHEAD, restores [pos&~63, pos) only when pos>0 & rem!=0,
    # clears COLD_AHEAD even on 64-aligned pos, and exports extern "C" herd_q4_hot_tail_prepare_single
    ps_abi = extract_block(
        c_clean,
        r"extern\s+\"C\"[^{;]*\bherd_q4_hot_tail_prepare_single\s*\([^{;]*\{",
    )
    ps_helpers = extract_all_blocks(
        c_clean,
        r"\b(?:void|bool)\s+q4_(?:hot_tail_prepare_single|restore_hot_tail)\w*\s*\([^{;]*\{",
    )
    ps_combined = "\n".join([b for b in ([ps_abi] + ps_helpers) if b])
    s06_abi = ps_abi is not None
    s06_cold_check = _has_state_token(ps_combined, "cold") and _has_state_token(ps_combined, "hot")
    s06_restore = "saw4_restore_hot_from_saw_musa" in ps_combined
    s06_rem_guard = bool(re.search(r"pos\s*>\s*0", ps_combined)) and bool(
        re.search(r"kHotTailBlock\s*-\s*1|&\s*63|%\s*64", ps_combined)
    )
    # Ensure state transition to HOT_AHEAD/SYNC happens outside the `if (pos > 0 && rem != 0)` block
    # (or in both branches) so 64-aligned pos cannot remain stuck in COLD_AHEAD!
    s06_clears_aligned = False
    for blk in (ps_helpers + ([ps_abi] if ps_abi else [])):
        if not _has_state_token(blk, "cold"):
            continue
        rem_if = extract_block(blk, r"if\s*\([^{]*?(?:kHotTailBlock\s*-\s*1|&\s*63|%\s*64)[^{]*\)\s*\{")
        outside_rem_if = blk.replace(rem_if, "", 1) if rem_if else blk
        if _has_state_token(outside_rem_if, "hot") or _has_state_token(outside_rem_if, "sync"):
            s06_clears_aligned = True
            break
    rec(
        "S06",
        s06_abi and s06_cold_check and s06_restore and s06_rem_guard and s06_clears_aligned,
        f"abi={s06_abi} cold_to_hot={s06_cold_check} restore={s06_restore} rem_guard={s06_rem_guard} aligned_clear={s06_clears_aligned}",
    )

    # S07 (R6): q4attn single-stream 5-in-1 hot-tail path calls prepare_single when !e->recording_ & marks HOT_AHEAD
    q4attn_blk = extract_block(c_clean, r"\bvoid\s+q4attn\s*\([^{;]*\{")
    s07_prep = False
    s07_mark_hot = False
    if q4attn_blk:
        m_prep = re.search(r"\b(?:q4_hot_tail_prepare_single\w*|herd_q4_hot_tail_prepare_single)\s*\(", q4attn_blk)
        m_5in1 = re.search(r"\bq4_prep_5in1_(?:musa|window_musa)\s*\(", q4attn_blk)
        s07_prep = m_prep is not None and m_5in1 is not None and m_prep.start() < m_5in1.start() and "!e->recording_" in q4attn_blk[max(0, m_prep.start() - 120):m_prep.start()]
        s07_mark_hot = _has_state_token(q4attn_blk, "hot")
    rec("S07", s07_prep and s07_mark_hot, f"q4attn_prep_before_5in1={s07_prep} mark_hot={s07_mark_hot}")

    # S08 (R6): musa_sym_pp_bgen_mtp_tiktok declares weak herd_q4_hot_tail_prepare_single and calls it
    # for BOTH &e0 AND e1 BEFORE entering graph capture/replay (sym_pp_window_stage0 / launch_draft_slot)!
    m_decl_single = bool(
        re.search(
            r"extern\s+\"C\"[^;]*\bherd_q4_hot_tail_prepare_single\b[^;]*__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)|"
            r"__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)[^;]*\bherd_q4_hot_tail_prepare_single\b",
            m_clean,
        )
    )
    tik_blk = extract_block(m_clean, r"\bbool\s+musa_sym_pp_bgen_mtp_tiktok\s*\([^{;]*\{")
    s08_e0 = False
    s08_e1 = False
    if tik_blk:
        m_stage0 = re.search(r"\bsym_pp_window_stage0\s*\(", tik_blk)
        prefix = tik_blk[:m_stage0.start()] if m_stage0 else ""
        s08_e0 = bool(re.search(r"\bherd_q4_hot_tail_prepare_single\s*\(\s*&e0\b", prefix))
        s08_e1 = bool(re.search(r"\bherd_q4_hot_tail_prepare_single\s*\(\s*e1\b", prefix))
    rec(
        "S08",
        m_decl_single and s08_e0 and s08_e1,
        f"weak_decl={m_decl_single} tiktok_e0_before_graph={s08_e0} tiktok_e1_before_graph={s08_e1}",
    )

    # S09 (R7): q4store handles HOT_AHEAD (flush) AND COLD_AHEAD (restore prefix) and ends SYNC
    q4store_blk = extract_block(c_clean, r"\bvoid\s+q4store\s*\([^)]*\)\s*\{")
    s09_hot_flush = False
    s09_cold_restore = False
    s09_set_sync = False
    if q4store_blk:
        m_store = re.search(r"\bstore\s*\(\s*q4cache\s*\(", q4store_blk)
        m_fill = re.search(r"\bsaw4_fill_hot_from_kv_musa\s*\(", q4store_blk)
        pre_store = q4store_blk[:m_store.start()] if m_store else ""
        if "q4_hot_tail_sync_all_layers" in pre_store:
            sync_blk = extract_block(c_clean, r"\bvoid\s+q4_hot_tail_sync_all_layers\s*\([^{;]*\{")
            if sync_blk:
                pre_store = pre_store + "\n" + sync_blk
        post_fill = q4store_blk[m_fill.start():] if m_fill else ""
        s09_hot_flush = _has_state_token(pre_store, "hot") and "q4_flush_hot_tail_layer" in pre_store
        s09_cold_restore = _has_state_token(pre_store, "cold") and (
            "saw4_restore_hot_from_saw_musa" in pre_store
            or bool(re.search(r"q4_hot_tail_prepare_single|q4_restore_hot_tail", pre_store))
        )
        s09_set_sync = _has_state_token(post_fill, "sync")
    rec(
        "S09",
        s09_hot_flush and s09_cold_restore and s09_set_sync,
        f"hot_flush={s09_hot_flush} cold_restore={s09_cold_restore} post_sync={s09_set_sync}",
    )

    # S10 (R8): reset(Engine* e) MUST reset hot_tail seq_state BEFORE `if (!extensions_active())`!
    reset_blk = extract_block(c_clean, r"\bvoid\s+reset\s*\(\s*Engine\s*\*\s*e\s*\)\s*\{")
    s10_ok = False
    if reset_blk:
        m_ext = re.search(r"if\s*\(\s*!\s*extensions_active\s*\(\s*\)\s*\)", reset_blk)
        before_ext = reset_blk[:m_ext.start()] if m_ext else reset_blk
        s10_ok = bool(re.search(r"\bq4_hot_tail_(?:reset|set_state)\w*\s*\(", before_ext)) or (
            "seq_state" in before_ext and _has_state_token(before_ext, "sync")
        )
    rec("S10", s10_ok, f"reset_before_extensions_active_guard={s10_ok}")

    # S11 (R9): q4_hot_tail_copy_seq propagates seq_state[to] = seq_state[from] & skips memcpy if COLD_AHEAD
    cp_blk = extract_block(c_clean, r"\bvoid\s+q4_hot_tail_copy_seq\s*\([^)]*\)\s*\{")
    s11_prop = False
    s11_skip_cold = False
    if cp_blk:
        s11_prop = bool(re.search(r"seq_state\s*\[\s*(?:size_t\s*\()?\s*to\s*\)?\s*\]\s*=", cp_blk))
        m_memcpy = re.search(r"\bcudaMemcpyAsync\s*\(", cp_blk)
        pre_cp = cp_blk[:m_memcpy.start()] if m_memcpy else ""
        s11_skip_cold = _has_state_token(pre_cp, "cold") and ("return" in pre_cp or "if" in pre_cp)
    rec("S11", s11_prop and s11_skip_cold, f"propagate_state={s11_prop} skip_memcpy_on_cold={s11_skip_cold}")

    # S12 (R10): load_state handles COLD_AHEAD prefix restore and sets seq_state = SYNC
    ls_blk = extract_block(c_clean, r"\bvoid\s+load_state\s*\([^)]*\)\s*\{")
    s12_cold = False
    s12_sync = False
    if ls_blk:
        ls_expanded = ls_blk
        if "q4_restore_hot_tail_layer" in ls_blk:
            rest_blk = extract_block(c_clean, r"\bvoid\s+q4_restore_hot_tail_layer\s*\([^{;]*\{")
            if rest_blk:
                ls_expanded = ls_blk + "\n" + rest_blk
        s12_cold = _has_state_token(ls_expanded, "cold") and "saw4_restore_hot_from_saw_musa" in ls_expanded
        s12_sync = _has_state_token(ls_blk, "sync") and bool(
            re.search(r"q4_hot_tail_(?:set_state|reset)\w*\s*\(|seq_state\s*\[", ls_blk)
        )
    rec("S12", s12_cold and s12_sync, f"cold_restore={s12_cold} set_sync={s12_sync}")

    return results


# ============================================================================
# 5. Source Auditor Mutation Self-Checks (12 targeted mutations -> prove 0 false passes!)
# ============================================================================

MINIMAL_GOOD_CUDA = r'''
enum Q4HotTailState : uint8_t {
    kHotTailSync = 0,
    kHotTailHotAhead = 1,
    kHotTailColdAhead = 2,
};
struct Q4HotTailArena {
    uint16_t* base = nullptr;
    int device = 0;
    int n_seqs = 0;
    int n_qsa = 0;
    size_t plane_elems = 0;
    std::vector<int> layer_to_qsa;
    std::vector<uint8_t> seq_state;
};
void q4_hot_tail_init(Qwen4* e) {
    arena.seq_state.assign(size_t(n_seqs), uint8_t(kHotTailSync));
}
void q4_hot_tail_set_state(const Engine* e, int seq, uint8_t st) {
    a.seq_state[size_t(seq)] = st;
}
void q4_hot_tail_prepare_batch_impl(Engine* e, const int* seqs, int n) {
    for (Engine* cur = e; cur; cur = cur->next_.get()) {
        for (int i = 0; i < n; ++i) {
            const int s = seqs[i];
            const int64_t pos = (s == cur->bound_) ? cur->pos_ : cur->seqs_[size_t(s)].pos;
            if (st == kHotTailHotAhead) {
                q4_flush_hot_tail_layer(q4, b, il, s, pos);
            }
            q4_hot_tail_set_state(cur, s, kHotTailColdAhead);
        }
    }
}
extern "C" void herd_q4_hot_tail_prepare_batch(void* ep, const int* seqs, int n) noexcept {
    q4_hot_tail_prepare_batch_impl(static_cast<Engine*>(ep), seqs, n);
}
void q4_hot_tail_prepare_single_impl(Qwen4* e, int seq, int64_t pos) {
    if (st != kHotTailColdAhead) return;
    if (pos > 0 && (pos & (herd::saw4::kHotTailBlock - 1)) != 0) {
        saw4_restore_hot_from_saw_musa(c.k, c.ks, c.v, c.vs, hk, hv, e->n_kv_, r_start, r_rows, e->st_);
    }
    q4_hot_tail_set_state(e, seq, kHotTailHotAhead);
}
extern "C" void herd_q4_hot_tail_prepare_single(void* ep, int seq, int64_t pos) noexcept {
    q4_hot_tail_prepare_single_impl(static_cast<Qwen4*>(ep), seq, pos);
}
void q4_hot_tail_copy_seq(Engine* e, int from, int to) {
    const uint8_t st = a.seq_state[size_t(from)];
    a.seq_state[size_t(to)] = st;
    if (st == kHotTailColdAhead) return;
    cudaMemcpyAsync(dst, src, pair_bytes, cudaMemcpyDeviceToDevice, cs(e->st_));
}
void q4store(Qwen4* e, Qwen4::Block& b, int64_t pos, int n, bool projected) {
    if (has_hot && !e->recording_ && pos > 0 && (pos & (herd::saw4::kHotTailBlock - 1)) != 0) {
        if (st == kHotTailHotAhead) q4_flush_hot_tail_layer(e, b, il_store, e->bound(), pos);
        else if (st == kHotTailColdAhead) saw4_restore_hot_from_saw_musa(c.k, c.ks, c.v, c.vs, hot_k, hot_v, e->n_kv_, r_start, r_rows, e->st_);
    }
    store(q4cache(e, b, e->bound()), e->k_, e->v_, e->n_kv_ * e->head_dim_, pos, n, at, e->st_);
    if (has_hot) {
        saw4_fill_hot_from_kv_musa(e->k_, e->v_, hot_k, hot_v, e->n_kv_, pos, n, at, e->st_);
        q4_hot_tail_set_state(e, e->bound(), kHotTailSync);
    }
}
void q4rows(Qwen4* e, Qwen4::Block& b, int il, int n) {
    if (!(e->recording_ && !e->direct_) && n > 0 && q4_hot_tail_has(e)) {
        for (int i = 0; i < n; ++i) {
            if (q4_hot_tail_get_state(e, e->rows_of_[i].seq) == kHotTailHotAhead)
                q4_flush_hot_tail_layer(e, b, il, e->rows_of_[i].seq, e->rows_of_[i].pos);
        }
    }
    if (n > 0 && q4_hot_tail_has(e)) {
        for (int i = 0; i < n; ++i) q4_hot_tail_set_state(e, e->rows_of_[i].seq, kHotTailColdAhead);
    }
}
void q4attn(Qwen4* e, Qwen4::Block& b, int il, int64_t pos, int n) {
    if (!e->recording_) q4_hot_tail_prepare_single_impl(e, e->bound(), pos);
    q4_prep_5in1_musa();
    q4_hot_tail_set_state(e, e->bound(), kHotTailHotAhead);
}
void reset(Engine* e) {
    q4_hot_tail_set_state(e, e->bound(), kHotTailSync);
    if (!extensions_active()) return original_reset(e);
    original_reset(e);
}
void load_state(Engine* e, const uint8_t* src, int64_t pos) {
    const bool was_cold = (q4_hot_tail_get_state(e, e->bound()) == kHotTailColdAhead);
    original_load_state(e, src, pos);
    if (was_cold && pos > 0 && (pos & 63) != 0) {
        saw4_restore_hot_from_saw_musa(c.k, c.ks, c.v, c.vs, hk, hv, q4->n_kv_, r_start, r_rows, q4->st_);
    }
    q4_hot_tail_set_state(e, e->bound(), kHotTailSync);
}
void batch_step_cuda(Engine* e, const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {
    q4_hot_tail_prepare_batch_impl(e, seqs, n);
    original_batch_step(e, seqs, tokens, n, guesses);
}
'''

MINIMAL_GOOD_MOE = r'''
extern "C" void herd_q4_hot_tail_prepare_batch(void* engine_ptr, const int* seqs, int n) noexcept __attribute__((weak));
extern "C" void herd_q4_hot_tail_prepare_single(void* engine_ptr, int seq, int64_t pos) noexcept __attribute__((weak));
void musa_sym_pp_step3(Engine* e0, const int* seqs, const int32_t* tokens, int n) {
    if (herd_q4_hot_tail_prepare_batch) herd_q4_hot_tail_prepare_batch(e0, seqs, n);
    sym_pp_launch_stage0(e0, seqs, tokens, n, 0, -1, true);
}
void musa_sym_pp_step4(Engine* e0, const int* seqs, const int32_t* tokens, int n, const int32_t* guesses) {
    if (herd_q4_hot_tail_prepare_batch) herd_q4_hot_tail_prepare_batch(e0, seqs, n);
    sym_pp_window_stage0(e0, toks, 2);
}
bool musa_sym_pp_bgen_mtp_tiktok(strata::poly::Engine& e0, void* session, SymSlotLayout* slots, const std::vector<int>& active_b, bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    if (herd_q4_hot_tail_prepare_single) {
        herd_q4_hot_tail_prepare_single(&e0, s, p0);
        herd_q4_hot_tail_prepare_single(e1, s, p1);
    }
    sym_pp_window_stage0(&e0, S[0].toks, S[0].wlen);
    return true;
}
'''


def run_source_mutation_self_checks() -> list[str]:
    failures: list[str] = []
    # Baseline synthetic good implementation MUST pass all S01..S12!
    base_res = dict((sid, ok) for sid, ok, _ in audit_sources(MINIMAL_GOOD_CUDA, MINIMAL_GOOD_MOE))
    for sid, ok in base_res.items():
        if not ok:
            failures.append(f"Synthetic baseline unexpectedly failed {sid}")

    mutations: list[tuple[str, str, str, str]] = [
        ("SM01_drop_seq_state", "S01", MINIMAL_GOOD_CUDA.replace("std::vector<uint8_t> seq_state;", ""), MINIMAL_GOOD_MOE),
        ("SM02_drop_next_walk", "S02", MINIMAL_GOOD_CUDA.replace("cur = cur->next_.get()", "cur = nullptr"), MINIMAL_GOOD_MOE),
        ("SM03_prepare_after_orig", "S03", MINIMAL_GOOD_CUDA.replace(
            "q4_hot_tail_prepare_batch_impl(e, seqs, n);\n    original_batch_step(e, seqs, tokens, n, guesses);",
            "original_batch_step(e, seqs, tokens, n, guesses);\n    q4_hot_tail_prepare_batch_impl(e, seqs, n);",
        ), MINIMAL_GOOD_MOE),
        ("SM04_drop_step3_call", "S04", MINIMAL_GOOD_CUDA, MINIMAL_GOOD_MOE.replace(
            "if (herd_q4_hot_tail_prepare_batch) herd_q4_hot_tail_prepare_batch(e0, seqs, n);\n    sym_pp_launch_stage0",
            "// comment herd_q4_hot_tail_prepare_batch(e0, seqs, n);\n    sym_pp_launch_stage0",
        )),
        ("SM05_q4rows_mark_cold_only_nonrec", "S05", MINIMAL_GOOD_CUDA.replace(
            "if (n > 0 && q4_hot_tail_has(e)) {\n        for (int i = 0; i < n; ++i) q4_hot_tail_set_state(e, e->rows_of_[i].seq, kHotTailColdAhead);\n    }",
            "",
        ), MINIMAL_GOOD_MOE),
        ("SM06_prepare_single_stuck_aligned", "S06", MINIMAL_GOOD_CUDA.replace(
            "    if (pos > 0 && (pos & (herd::saw4::kHotTailBlock - 1)) != 0) {\n        saw4_restore_hot_from_saw_musa(c.k, c.ks, c.v, c.vs, hk, hv, e->n_kv_, r_start, r_rows, e->st_);\n    }\n    q4_hot_tail_set_state(e, seq, kHotTailHotAhead);",
            "    if (pos > 0 && (pos & (herd::saw4::kHotTailBlock - 1)) != 0) {\n        saw4_restore_hot_from_saw_musa(c.k, c.ks, c.v, c.vs, hk, hv, e->n_kv_, r_start, r_rows, e->st_);\n        q4_hot_tail_set_state(e, seq, kHotTailHotAhead);\n    }",
        ), MINIMAL_GOOD_MOE),
        ("SM07_q4attn_drop_prep", "S07", MINIMAL_GOOD_CUDA.replace(
            "if (!e->recording_) q4_hot_tail_prepare_single_impl(e, e->bound(), pos);",
            "// omitted",
        ), MINIMAL_GOOD_MOE),
        ("SM08_tiktok_drop_e1", "S08", MINIMAL_GOOD_CUDA, MINIMAL_GOOD_MOE.replace(
            "herd_q4_hot_tail_prepare_single(e1, s, p1);",
            "// forgot e1: herd_q4_hot_tail_prepare_single(e1, s, p1);",
        )),
        ("SM09_q4store_drop_cold_restore", "S09", MINIMAL_GOOD_CUDA.replace(
            "else if (st == kHotTailColdAhead) saw4_restore_hot_from_saw_musa(c.k, c.ks, c.v, c.vs, hot_k, hot_v, e->n_kv_, r_start, r_rows, e->st_);",
            "",
        ), MINIMAL_GOOD_MOE),
        ("SM10_reset_after_ext_guard", "S10", MINIMAL_GOOD_CUDA.replace(
            "q4_hot_tail_set_state(e, e->bound(), kHotTailSync);\n    if (!extensions_active()) return original_reset(e);",
            "if (!extensions_active()) return original_reset(e);\n    q4_hot_tail_set_state(e, e->bound(), kHotTailSync);",
        ), MINIMAL_GOOD_MOE),
        ("SM11_copy_seq_always_memcpy", "S11", MINIMAL_GOOD_CUDA.replace(
            "if (st == kHotTailColdAhead) return;",
            "",
        ), MINIMAL_GOOD_MOE),
        ("SM12_load_state_drop_cold", "S12", MINIMAL_GOOD_CUDA.replace(
            "const bool was_cold = (q4_hot_tail_get_state(e, e->bound()) == kHotTailColdAhead);",
            "const bool was_cold = false;",
        ), MINIMAL_GOOD_MOE),
    ]
    for mid, expected_sid, bad_cuda, bad_moe in mutations:
        res_map = dict((sid, ok) for sid, ok, _ in audit_sources(bad_cuda, bad_moe))
        if res_map.get(expected_sid, True):
            failures.append(f"Source mutation {mid} was NOT caught by {expected_sid}!")
    return failures


def main() -> int:
    print("=== Wave M2 SAW4 hot_tail <-> q4rows Bidirectional Coherence Adversarial Test Suite ===")
    cct_fail = run_cct_suite()
    print(f"[1/4] CCT discrete-event suite ({len(CCT_CASES)} cases across 2^12): "
          f"{'PASS' if not cct_fail else f'FAIL ({len(cct_fail)})'}")
    for f in cct_fail:
        print(f"  FAIL: {f}")

    sim_mut_fail = run_sim_mutation_self_checks()
    print(f"[2/4] Simulator fault-injection counterexamples ({len(SIM_MUTATIONS)} faults): "
          f"{'PASS' if not sim_mut_fail else f'FAIL ({len(sim_mut_fail)})'}")
    for f in sim_mut_fail:
        print(f"  FAIL: {f}")

    src_mut_fail = run_source_mutation_self_checks()
    print(f"[3/4] Source-auditor mutation self-checks (12 mutations): "
          f"{'PASS' if not src_mut_fail else f'FAIL ({len(src_mut_fail)})'}")
    for f in src_mut_fail:
        print(f"  FAIL: {f}")

    cuda_text = SEAMS_CUDA.read_text(encoding="utf-8")
    moe_text = SEAMS_MOE.read_text(encoding="utf-8")
    src_results = audit_sources(cuda_text, moe_text)
    src_fail = [(sid, det) for sid, ok, det in src_results if not ok]
    passed_cnt = len(src_results) - len(src_fail)
    print(f"[4/4] Live C++ source contract audit ({passed_cnt}/{len(src_results)} PASS):")
    for sid, ok, det in src_results:
        print(f"  [{'PASS' if ok else 'RED '}] {sid}: {det}")

    total_failures = len(cct_fail) + len(sim_mut_fail) + len(src_mut_fail) + len(src_fail)
    if total_failures == 0:
        print("ALL PASS: SAW4 hot_tail <-> q4rows bidirectional coherence verified.")
        return 0
    print(f"RED / FAIL: {total_failures} failure(s) detected.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
