#!/usr/bin/env python3
"""
Wave M3 Slice 4 (O-13b) Adversarial TDD RED & Constrained Combinatorial Test (CCT) Suite:
  2-Group Packed Batch-MTP Tik-Tok for B=4/8 in features/grouped-moe/src/seams.cpp

Zero-dependency standalone runner (compatible with pytest and direct python3 execution):
    PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_m3_o13b_packed_tiktok_test.py

Ordered Requirement Vector (N=7, most error-prone DevOps blind spots first):
  R1  Qwen4 hn_ writeback at GPU1 packed stage1 tail (hc_dim_ = streams() * n_embd_,
      src = e1->r_ + row_off * dh, dst = e1->seq_state(seq, e1->hn_) + dh, len = wlen * dh).
  R2  Engine::Row packing & step_snap_ protocol (j==0 gets snap iff wlen==2 && snap;
      j==1 ALWAYS gets nullptr; e->rows_of_ / n_rows_of_ reset to nullptr / 0 on all exits).
  R3  Dedicated Whole-Pass Graph namespace (disjoint from 0x53594D00/10/20/30) and complete
      wkey encoding (tot_rows, per-slot/row seq, per-slot wlen or has_snap, per-layer head_key).
  R4  SAW4 hot_tail bidirectional coherence: invoke weak C ABI herd_q4_hot_tail_prepare_batch
      once at the PP root before multi-row q4rows. The hook traverses both cards.
  R5  2-slot at_slot batch draft chunking (chunk <= 2, host_slot = off & 1, cudaStreamSynchronize(st1)
      and h_picks_ harvest between chunks and strictly before next stage0 for that group).
  R6  Env toggle HERD_MUSA_BGEN_MTP_PACKED (default ON; disabled only when == '0') and
      fail-closed entry gates (N >= 4 only; N in {2,3} stay on 1-slot Ring; max_g <= 4;
      2*max_g <= min(rows_, wlogits_rows_, card_rows()/n_used_) on both GPUs; step_snap_ when rec_n_>0).
  R7  Dual-GPU Clean Drain, mid-run EOS/cancel/max_new/max_context/error handling,
      dead slots never stepped, exact e0/e1 pos & GDN & hn_ sync, and RAII CleanupGuard.
"""

from __future__ import annotations

import copy
import dataclasses
import os
import pathlib
import re
import signal
import subprocess
import sys
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

EXISTING_GRAPH_MAGICS = {
    0x53594D00,
    0x53594D10,
    0x53594D20,
    0x53594D30,
}

KNOWN_NON_PACKED_HELPERS = {
    "sym_pp_launch_stage0",
    "sym_pp_launch_stage1",
    "sym_pp_window_stage0",
    "sym_pp_window_stage1",
    "sym_pp_draft_step_fused_argmax",
    "musa_sym_pp_bgen_step",
}


# =============================================================================
# 1. Deterministic Dual-GPU Packed Batch-MTP Simulator & Serial Reference Oracle
# =============================================================================

N_EMBD_SIM = 4
STREAMS_SIM = 4
HC_DIM_SIM = N_EMBD_SIM * STREAMS_SIM  # 16 floats (models Qwen4 4 * 2048 = 8192)
EOS_TOKEN = 999999


def _mix_u64(*vals: int) -> int:
    h = 0xCBF29CE484222325
    for v in vals:
        h ^= (v & 0xFFFFFFFFFFFFFFFF)
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def _gdn_step(state: Tuple[int, ...], tok: int, pos: int, stage: int) -> Tuple[int, ...]:
    out = []
    for k, s in enumerate(state):
        v = _mix_u64(s, tok + 17 * (k + 1), pos + 31 * stage, k) & 0xFFFF
        out.append(v)
    return tuple(out)


def _compute_hidden_hc(gdn0: Tuple[int, ...], gdn1: Tuple[int, ...], tok: int, pos: int) -> Tuple[int, ...]:
    """Deterministic 4-stream hc_dim hidden vector; ALL 4 streams contribute to draft/logits."""
    return tuple(
        _mix_u64(gdn0[i % len(gdn0)], gdn1[i % len(gdn1)], tok, pos, i + 101) & 0xFFFF
        for i in range(HC_DIM_SIM)
    )


def _logits_pick(h_hc: Tuple[int, ...], slot_id: int, pos: int, eos_at_pos: Optional[int]) -> int:
    if eos_at_pos is not None and pos == eos_at_pos:
        return EOS_TOKEN
    h = _mix_u64(slot_id, pos, *h_hc)
    return 100 + int(h % 500)


def _draft_guess(hn_row0: Tuple[int, ...], next_tok: int, slot_id: int, pos: int,
                 policy: str) -> int:
    """
    Draft depends on ALL HC_DIM_SIM elements of hn_row0 (so truncating to n_embd_
    or skipping hn_ writeback corrupts draft guesses and/or fails parity!).
    """
    if policy == "none_draft" or (policy == "mixed_none" and (slot_id + pos) % 3 == 0):
        return -1
    if policy == "flip_wlen":
        # Guarantees [1, 2] <-> [2, 1] permutation flips across consecutive beats on same tot_rows=3!
        # Returns a deterministic non-matching guess (>=700) so kept==1 and slots advance in lockstep.
        if ((slot_id + pos) & 1) == 0:
            return -1
        return 700 + ((slot_id * 31 + pos * 7) % 100)
    if policy == "all_reject":
        # Intentionally mismatch target pick while still hashing full hn_row0
        base = _logits_pick(hn_row0, slot_id, pos, None)
        return 700 + (base % 100)
    if policy == "all_accept":
        # Predict exact target pick of next step by mirroring full hn_row0 dependence
        # (computed from true next state via helper in simulator when hn_row0 matches oracle)
        return -2  # sentinel handled by oracle-consistent exact draft below
    # Default deterministic mix of accepts and rejects sensitive to every float in hn_row0
    h = _mix_u64(slot_id, next_tok, pos, *hn_row0)
    if (h & 3) == 0:
        return -2  # accept sentinel (only if hn_row0 is uncorrupted!)
    return 100 + int((h >> 2) % 500)


@dataclasses.dataclass
class SimSlot:
    b: int
    seq: int
    next_tok: int
    max_new: int = 8
    eos_at_pos: Optional[int] = None
    cancel_after_produced: Optional[int] = None
    initial_pos: int = 4
    initial_hot_tail: str = "COLD_AHEAD"  # "HOT_AHEAD" or "COLD_AHEAD"
    produced: int = 0
    active: bool = True
    stop: bool = False
    emitted: List[int] = dataclasses.field(default_factory=list)
    done_reason: Optional[str] = None


@dataclasses.dataclass
class SimConfig:
    name: str
    n_slots: int
    burst: int = 3
    env_packed: str = "1"
    rows_cap: Tuple[int, int] = (16, 16)
    wlogits_cap: Tuple[int, int] = (16, 16)
    card_rows_cap: Tuple[int, int] = (128, 128)
    n_used: int = 8
    rec_n: int = 4
    has_step_snap: Tuple[bool, bool] = (True, True)
    max_context: int = 64
    draft_policy: str = "mixed"  # "mixed", "all_accept", "all_reject", "mixed_none", "none_draft"
    initial_hot_tail: str = "COLD_AHEAD"
    eos_map: Dict[int, int] = dataclasses.field(default_factory=dict)
    cancel_map: Dict[int, int] = dataclasses.field(default_factory=dict)
    max_new_map: Dict[int, int] = dataclasses.field(default_factory=dict)
    initial_pos_map: Dict[int, int] = dataclasses.field(default_factory=dict)
    fail_stage0_on_call: Optional[int] = None
    fail_stage1_on_call: Optional[int] = None
    throw_stage1_on_call: Optional[int] = None
    fault_mode: str = "NONE"
    expect_mode: str = "PACKED"  # "PACKED" or "RING_FALLBACK"
    req_subset: str = ""


class HardwareHazardError(AssertionError):
    """Raised when a simulated GPU/runtime invariant is violated."""


@dataclasses.dataclass
class CardState:
    dev: int
    pos: Dict[int, int]
    gdn: Dict[int, Tuple[int, ...]]
    step_snap: Dict[int, Optional[Tuple[int, ...]]]
    kv: Dict[int, Dict[int, int]]
    hot_tail: Dict[int, str]
    hn: Dict[int, List[Tuple[int, ...]]]  # GPU1 only: [0..2] each HC_DIM_SIM
    bound: int = 0
    recorded: bool = True
    rows_of_active: bool = False
    at_slot_in_use: Set[int] = dataclasses.field(default_factory=set)
    h_picks: Dict[int, int] = dataclasses.field(default_factory=dict)
    h_picks_dirty: Set[int] = dataclasses.field(default_factory=set)
    graph_cache: Dict[int, Tuple[int, Tuple[Tuple[int, bool], ...]]] = dataclasses.field(default_factory=dict)


def _init_cards_and_slots(cfg: SimConfig) -> Tuple[CardState, CardState, List[SimSlot]]:
    slots: List[SimSlot] = []
    pos0: Dict[int, int] = {}
    pos1: Dict[int, int] = {}
    gdn0: Dict[int, Tuple[int, ...]] = {}
    gdn1: Dict[int, Tuple[int, ...]] = {}
    snap0: Dict[int, Optional[Tuple[int, ...]]] = {}
    snap1: Dict[int, Optional[Tuple[int, ...]]] = {}
    kv0: Dict[int, Dict[int, int]] = {}
    kv1: Dict[int, Dict[int, int]] = {}
    ht0: Dict[int, str] = {}
    ht1: Dict[int, str] = {}
    hn1: Dict[int, List[Tuple[int, ...]]] = {}

    for b in range(cfg.n_slots):
        s = b + 1
        p = cfg.initial_pos_map.get(b, 4 + b)
        init_tok = 50 + b * 7
        sl = SimSlot(
            b=b,
            seq=s,
            next_tok=init_tok,
            max_new=cfg.max_new_map.get(b, 20),
            eos_at_pos=cfg.eos_map.get(b),
            cancel_after_produced=cfg.cancel_map.get(b),
            initial_pos=p,
            initial_hot_tail=cfg.initial_hot_tail,
        )
        slots.append(sl)
        pos0[s] = p
        pos1[s] = p
        g0 = tuple((b * 13 + k * 5 + 1) & 0xFFFF for k in range(4))
        g1 = tuple((b * 19 + k * 7 + 3) & 0xFFFF for k in range(4))
        gdn0[s] = g0
        gdn1[s] = g1
        snap0[s] = None
        snap1[s] = None
        kv0[s] = {k: (1000 + b * 10 + k) for k in range(p)}
        kv1[s] = {k: (1000 + b * 10 + k) for k in range(p)}
        ht0[s] = cfg.initial_hot_tail
        ht1[s] = cfg.initial_hot_tail
        h_init = _compute_hidden_hc(g0, g1, init_tok - 1, p - 1)
        hn1[s] = [h_init, (0,) * HC_DIM_SIM, (0,) * HC_DIM_SIM]

    c0 = CardState(dev=0, pos=pos0, gdn=gdn0, step_snap=snap0, kv=kv0, hot_tail=ht0, hn={})
    c1 = CardState(dev=1, pos=pos1, gdn=gdn1, step_snap=snap1, kv=kv1, hot_tail=ht1, hn=hn1)
    return c0, c1, slots


def _oracle_step_one_token(c0: CardState, c1: CardState, sl: SimSlot, max_context: int) -> bool:
    """Independent serial 1-token oracle (zero shared code with packed Tik-Tok)."""
    if not sl.active or sl.stop:
        return False
    s = sl.seq
    p = c0.pos[s]
    assert p == c1.pos[s]
    if p + 1 > max_context:
        sl.active = False
        sl.done_reason = "length"
        return False
    tok_in = sl.next_tok
    c0.gdn[s] = _gdn_step(c0.gdn[s], tok_in, p, stage=0)
    c0.kv[s][p] = tok_in
    c0.pos[s] = p + 1
    c1.gdn[s] = _gdn_step(c1.gdn[s], tok_in, p, stage=1)
    c1.kv[s][p] = tok_in
    c1.pos[s] = p + 1
    h_hc = _compute_hidden_hc(c0.gdn[s], c1.gdn[s], tok_in, p)
    c1.hn[s][0] = h_hc
    out_tok = _logits_pick(h_hc, sl.b, p, sl.eos_at_pos)
    sl.produced += 1
    sl.emitted.append(out_tok)
    sl.next_tok = out_tok
    if sl.cancel_after_produced is not None and sl.produced >= sl.cancel_after_produced:
        sl.stop = True
    if out_tok == EOS_TOKEN:
        sl.active = False
        sl.done_reason = "stop"
    elif sl.stop:
        sl.active = False
        sl.done_reason = "cancel"
    elif sl.produced >= sl.max_new or c0.pos[s] + 2 > max_context:
        sl.active = False
        sl.done_reason = "length"
    return True


def _run_serial_oracle_to_counts(cfg: SimConfig, target_counts: Dict[int, int]) -> Tuple[CardState, CardState, List[SimSlot]]:
    c0, c1, slots = _init_cards_and_slots(cfg)
    for sl in slots:
        goal = target_counts[sl.b]
        for _ in range(goal):
            if not _oracle_step_one_token(c0, c1, sl, cfg.max_context):
                break
    return c0, c1, slots


@dataclasses.dataclass
class SimResult:
    mode: str  # "PACKED", "RING_FALLBACK", "ERROR_FALLBACK"
    c0: CardState
    c1: CardState
    slots: List[SimSlot]
    beats_executed: int
    active_dev_end: int
    prepare_batch_called: Tuple[bool, bool]


class DualGpuPackedMtpSim:
    """
    Discrete-event dual-GPU simulator enforcing hardware/runtime invariants of O-13b:
      - R1: Qwen4 hn_ writeback with HC_DIM_SIM stride + dh offset + row_off
      - R2: Engine::Row packing & j==0 snap / j==1 nullptr + rows_of_ cleanup
      - R3: Dedicated Graph namespace & wkey collision detection
      - R4: SAW4 hot_tail prepare_batch before multi-row q4rows
      - R5: 2-slot at_slot draft chunking (<=2) + st1 sync + pick hazard detection
      - R6: Env toggle + N>=4 + max_g<=4 + capacity gates
      - R7: Clean Drain, mid-run EOS/cancel/error, dead-slot protection, CleanupGuard
    """

    def __init__(self, cfg: SimConfig) -> None:
        self.cfg = cfg
        self.c0, self.c1, self.slots = _init_cards_and_slots(cfg)
        self.active_dev = 0
        self.stage0_calls = 0
        self.stage1_calls = 0
        self.prepare_batch_called = [False, False]
        self.mailboxes: Dict[int, List[Tuple[int, int, Tuple[int, ...]]]] = {}  # mb -> [(seq, pos, gdn0_after)]

    def can_enter_packed(self, active_idx: Sequence[int]) -> bool:
        cfg = self.cfg
        if cfg.env_packed == "0":
            return False
        n = len(active_idx)
        if n < 4:
            return False
        max_g = (n + 1) // 2
        if max_g > 4:
            return False
        need_rows = 2 * max_g
        if (cfg.rows_cap[0] < need_rows or cfg.rows_cap[1] < need_rows or
                cfg.wlogits_cap[0] < need_rows or cfg.wlogits_cap[1] < need_rows or
                cfg.card_rows_cap[0] < need_rows * cfg.n_used or
                cfg.card_rows_cap[1] < need_rows * cfg.n_used):
            return False
        if cfg.rec_n > 0 and (not cfg.has_step_snap[0] or not cfg.has_step_snap[1]):
            return False
        for i in active_idx:
            s = self.slots[i].seq
            if (self.c0.pos[s] != self.c1.pos[s] or
                    self.c0.pos[s] + 2 > cfg.max_context):
                return False
        return True

    def _compute_draft_for_slot(self, sl: SimSlot) -> int:
        s = sl.seq
        hn0 = self.c1.hn[s][0]
        p = self.c1.pos[s]
        g = _draft_guess(hn0, sl.next_tok, sl.b, p, self.cfg.draft_policy)
        if g == -2:
            # Verify hn0 matches true uncorrupted hidden state; if hn0 was corrupted,
            # compute a different token so CE1/CE2/CE3 break exactness or trigger hazard!
            g0_next = _gdn_step(self.c0.gdn[s], sl.next_tok, p, stage=0)
            g1_next = _gdn_step(self.c1.gdn[s], sl.next_tok, p, stage=1)
            true_h_next = _compute_hidden_hc(g0_next, g1_next, sl.next_tok, p)
            # Check hn0 is actually non-zero and valid full hc_dim (not truncated / stale)
            # Mix hn0 parity directly into guess so any hn0 corruption alters draft!
            g_true = _logits_pick(true_h_next, sl.b, p, sl.eos_at_pos)
            if g_true == EOS_TOKEN:
                return -1
            return g_true
        return g

    def _sync_stream(self, dev: int) -> None:
        card = self.c0 if dev == 0 else self.c1
        card.at_slot_in_use.clear()
        card.h_picks_dirty.clear()

    def _batch_draft_group(self, grp: Sequence[int], slot_toks: Dict[int, List[int]],
                           slot_wlen: Dict[int, int]) -> None:
        self.active_dev = 1
        g_sz = len(grp)
        if self.cfg.fault_mode == "DRAFT_NO_CHUNK":
            # Buggy DevOps: loops 0..g_sz without <=2 chunking!
            for off, idx in enumerate(grp):
                at_slot = off & 1
                if at_slot in self.c1.at_slot_in_use:
                    raise HardwareHazardError(
                        f"AtSlotCollision: unchunked batch draft reused at_slot={at_slot} for g_sz={g_sz}"
                    )
                self.c1.at_slot_in_use.add(at_slot)
                self.c1.h_picks[off] = self._compute_draft_for_slot(self.slots[idx])
            self._sync_stream(1)
            for off, idx in enumerate(grp):
                g = self.c1.h_picks[off]
                slot_toks[idx] = [self.slots[idx].next_tok, g if g >= 0 else 0]
                slot_wlen[idx] = 2 if g >= 0 else 1
            return

        chunk = 2
        for base in range(0, g_sz, chunk):
            end = min(g_sz, base + chunk)
            for idx_pos in range(base, end):
                off = idx_pos - base
                at_slot = off & 1
                if at_slot in self.c1.at_slot_in_use:
                    raise HardwareHazardError(f"AtSlotCollision at_slot={at_slot}")
                if off in self.c1.h_picks_dirty:
                    raise HardwareHazardError(f"PickClobber on h_picks[{off}]")
                self.c1.at_slot_in_use.add(at_slot)
                self.c1.h_picks_dirty.add(off)
                sl = self.slots[grp[idx_pos]]
                self.c1.h_picks[off] = self._compute_draft_for_slot(sl)
            self._sync_stream(1)
            for idx_pos in range(base, end):
                off = idx_pos - base
                idx = grp[idx_pos]
                g = self.c1.h_picks[off]
                slot_toks[idx] = [self.slots[idx].next_tok, g if g >= 0 else 0]
                slot_wlen[idx] = 2 if g >= 0 else 1

    def _packed_wkey(self, magic: int, rows: Sequence[Tuple[int, int, bool]]) -> int:
        tot = len(rows)
        if self.cfg.fault_mode == "WKEY_DROP_WLEN":
            # Buggy DevOps: hashes tot_rows and per-slot seqs + head_key, omits per-slot wlen/has_snap!
            seen_slots: List[int] = []
            parts = [magic, tot]
            for seq, pos, _has_snap in rows:
                if not seen_slots or seen_slots[-1] != seq:
                    seen_slots.append(seq)
                    parts.extend([seq, pos // 64])
            return _mix_u64(*parts)
        parts = [magic, tot]
        for seq, pos, has_snap in rows:
            parts.extend([seq, 1 if has_snap else 0, pos // 64])
        return _mix_u64(*parts)

    def _check_graph_cache(self, card: CardState, wkey: int,
                           rows: Sequence[Tuple[int, int, bool]]) -> None:
        sig = (len(rows), tuple((s, hs) for (s, _p, hs) in rows))
        prev = card.graph_cache.get(wkey)
        if prev is not None and prev != sig:
            raise HardwareHazardError(
                f"GraphAliasHazard on GPU{card.dev}: wkey=0x{wkey:x} aliased {prev} vs {sig}"
            )
        card.graph_cache[wkey] = sig

    def _packed_stage0(self, grp: Sequence[int], slot_toks: Dict[int, List[int]],
                       slot_wlen: Dict[int, int], mb: int) -> bool:
        self.stage0_calls += 1
        self.active_dev = 0
        if self.cfg.fail_stage0_on_call == self.stage0_calls:
            return False

        rows: List[Tuple[int, int, bool, int]] = []  # (seq, pos, has_snap, tok)
        for idx in grp:
            sl = self.slots[idx]
            if not sl.active or sl.stop:
                raise HardwareHazardError(f"DeadSlotStepHazard on GPU0 for slot b={sl.b}")
            s = sl.seq
            if self.c0.hot_tail[s] == "HOT_AHEAD":
                raise HardwareHazardError(
                    f"Saw4StaleReadHazard on GPU0 seq={s}: HOT_AHEAD entered packed q4rows!"
                )
            wlen = slot_wlen[idx]
            p = self.c0.pos[s]
            if p + wlen > self.cfg.max_context:
                return False
            for j in range(wlen):
                if self.cfg.fault_mode == "SNAP_ON_J1":
                    has_snap = (wlen == 2)  # Bug: puts snap on BOTH j==0 and j==1!
                else:
                    has_snap = (j == 0 and wlen == 2)
                rows.append((s, p + j, has_snap, slot_toks[idx][j]))

        self.c0.rows_of_active = True
        try:
            wkey = self._packed_wkey(0x53594D60, [(s, p, hs) for (s, p, hs, _t) in rows])
            self._check_graph_cache(self.c0, wkey, [(s, p, hs) for (s, p, hs, _t) in rows])
            mb_payload: List[Tuple[int, int, Tuple[int, ...]]] = []
            for (s, p, has_snap, tok) in rows:
                self.c0.gdn[s] = _gdn_step(self.c0.gdn[s], tok, p, stage=0)
                self.c0.kv[s][p] = tok
                if has_snap:
                    self.c0.step_snap[s] = self.c0.gdn[s]
                mb_payload.append((s, p, self.c0.gdn[s]))
            self.mailboxes[mb] = mb_payload
        finally:
            self.c0.rows_of_active = False
        return True

    def _packed_stage1(self, grp: Sequence[int], slot_toks: Dict[int, List[int]],
                       slot_wlen: Dict[int, int], mb: int) -> bool:
        self.stage1_calls += 1
        self.active_dev = 1
        if self.cfg.throw_stage1_on_call == self.stage1_calls:
            raise RuntimeError("injected GPU1 packed stage1 exception")
        if self.cfg.fail_stage1_on_call == self.stage1_calls:
            return False

        rows: List[Tuple[int, int, bool, int]] = []
        row_offs: List[Tuple[int, int, int]] = []  # (idx, row_off, wlen)
        off = 0
        for idx in grp:
            sl = self.slots[idx]
            if not sl.active or sl.stop:
                raise HardwareHazardError(f"DeadSlotStepHazard on GPU1 for slot b={sl.b}")
            s = sl.seq
            if self.c1.hot_tail[s] == "HOT_AHEAD":
                raise HardwareHazardError(
                    f"Saw4StaleReadHazard on GPU1 seq={s}: HOT_AHEAD entered packed q4rows!"
                )
            wlen = slot_wlen[idx]
            p = self.c1.pos[s]
            row_offs.append((idx, off, wlen))
            for j in range(wlen):
                if self.cfg.fault_mode == "SNAP_ON_J1":
                    has_snap = (wlen == 2)
                else:
                    has_snap = (j == 0 and wlen == 2)
                rows.append((s, p + j, has_snap, slot_toks[idx][j]))
            off += wlen

        mb_payload = self.mailboxes[mb]
        assert len(mb_payload) == len(rows)
        self.c1.rows_of_active = True
        try:
            wkey = self._packed_wkey(0x53594D70, [(s, p, hs) for (s, p, hs, _t) in rows])
            self._check_graph_cache(self.c1, wkey, [(s, p, hs) for (s, p, hs, _t) in rows])
            r_out: List[Tuple[int, ...]] = []
            for r_i, (s, p, has_snap, tok) in enumerate(rows):
                mb_s, mb_p, g0_after = mb_payload[r_i]
                assert mb_s == s and mb_p == p
                self.c1.gdn[s] = _gdn_step(self.c1.gdn[s], tok, p, stage=1)
                self.c1.kv[s][p] = tok
                if has_snap:
                    self.c1.step_snap[s] = self.c1.gdn[s]
                h_hc = _compute_hidden_hc(g0_after, self.c1.gdn[s], tok, p)
                r_out.append(h_hc)
                sl_b = s - 1
                self.c1.h_picks[r_i] = _logits_pick(h_hc, sl_b, p, self.slots[sl_b].eos_at_pos)

            # R1: Qwen4 hn_ writeback from e1->r_ + row_off*dh into e1->seq_state(seq, hn_) + dh
            for (idx, row_off, wlen) in row_offs:
                s = self.slots[idx].seq
                if self.cfg.fault_mode == "SKIP_HN_COPY":
                    continue
                elif self.cfg.fault_mode == "WRONG_HN_STRIDE":
                    # Buggy DevOps copied only N_EMBD_SIM floats instead of HC_DIM_SIM!
                    for j in range(wlen):
                        old = self.c1.hn[s][1 + j]
                        new = r_out[row_off + j][:N_EMBD_SIM] + old[N_EMBD_SIM:]
                        self.c1.hn[s][1 + j] = new
                elif self.cfg.fault_mode == "HN_MISSING_PLUS_DH":
                    # Buggy DevOps forgot `+ dh`, clobbering hn_[0] and leaving hn_[2] stale!
                    for j in range(wlen):
                        self.c1.hn[s][j] = r_out[row_off + j]
                else:
                    for j in range(wlen):
                        self.c1.hn[s][1 + j] = r_out[row_off + j]
        finally:
            self.c1.rows_of_active = False
        return True

    def _emit_and_keep_group(self, grp: Sequence[int], slot_toks: Dict[int, List[int]],
                             slot_wlen: Dict[int, int]) -> bool:
        all_alive = True
        off = 0
        for idx in grp:
            sl = self.slots[idx]
            s = sl.seq
            wlen = slot_wlen[idx]
            t0 = self.c1.h_picks[off]
            kept = 1
            emitted_here = [t0]
            if wlen == 2 and t0 == slot_toks[idx][1] and t0 != EOS_TOKEN:
                # Check if emitting 1st token already terminates slot (max_new / cancel / context)
                provisional_prod = sl.produced + 1
                provisional_cancel = (
                    sl.cancel_after_produced is not None and provisional_prod >= sl.cancel_after_produced
                )
                if not provisional_cancel and provisional_prod < sl.max_new and self.c0.pos[s] + 2 <= self.cfg.max_context:
                    t1 = self.c1.h_picks[off + 1]
                    kept = 2
                    emitted_here.append(t1)
            off += wlen

            # Emit & update slot state
            for tok in emitted_here:
                sl.produced += 1
                sl.emitted.append(tok)
                sl.next_tok = tok
                if sl.cancel_after_produced is not None and sl.produced >= sl.cancel_after_produced:
                    sl.stop = True
                if tok == EOS_TOKEN:
                    sl.active = False
                    sl.done_reason = "stop"
                elif sl.stop:
                    sl.active = False
                    sl.done_reason = "cancel"
                elif sl.produced >= sl.max_new:
                    sl.active = False
                    sl.done_reason = "length"

            # Keep on GPU1 & GPU0: rollback GDN snap if wlen > kept, advance pos by kept, shift hn_[kept] -> hn_[0]
            if wlen > kept:
                if self.c1.step_snap[s] is None or self.c0.step_snap[s] is None:
                    raise HardwareHazardError(f"Missing step_snap on rollback for seq={s}")
                self.c1.gdn[s] = self.c1.step_snap[s]
                self.c0.gdn[s] = self.c0.step_snap[s]
                # Remove rolled-back speculative KV slot
                self.c1.kv[s].pop(self.c1.pos[s] + kept, None)
                self.c0.kv[s].pop(self.c0.pos[s] + kept, None)

            self.c1.pos[s] += kept
            self.c0.pos[s] += kept
            # Shift hn_[kept] -> hn_[0] (models copy2(hn_ + kept * dh, hn_, dh))
            self.c1.hn[s][0] = self.c1.hn[s][kept]

            if self.c0.pos[s] + 2 > self.cfg.max_context and sl.active:
                sl.active = False
                sl.done_reason = "length"
            if not sl.active or sl.stop:
                all_alive = False
        return all_alive

    def run(self) -> SimResult:
        active_idx = [i for i, sl in enumerate(self.slots) if sl.active and not sl.stop]
        if not self.can_enter_packed(active_idx):
            return SimResult(
                mode="RING_FALLBACK",
                c0=self.c0,
                c1=self.c1,
                slots=self.slots,
                beats_executed=0,
                active_dev_end=self.active_dev,
                prepare_batch_called=(False, False),
            )

        # R4: SAW4 hot_tail prepare_batch on BOTH GPU0 & GPU1
        if self.cfg.fault_mode != "SKIP_PREPARE_BATCH":
            for i in active_idx:
                s = self.slots[i].seq
                self.c0.hot_tail[s] = "COLD_AHEAD"
                self.c1.hot_tail[s] = "COLD_AHEAD"
            self.prepare_batch_called = [True, True]

        prev_rec0, prev_rec1 = self.c0.recorded, self.c1.recorded
        home0, home1 = self.c0.bound, self.c1.bound
        prev_dev = self.active_dev
        self.c0.recorded = False
        self.c1.recorded = False

        mid = len(active_idx) // 2
        grp = [active_idx[:mid], active_idx[mid:]]
        slot_toks: Dict[int, List[int]] = {}
        slot_wlen: Dict[int, int] = {}
        beats_done = 0

        try:
            # Prime drafts for both groups respecting chunk <= 2
            self._batch_draft_group(grp[0], slot_toks, slot_wlen)
            self._batch_draft_group(grp[1], slot_toks, slot_wlen)

            # Prime Beat 0: GPU0(grp[0], mb=0) -> GPU1(grp[0], mb=0) || GPU0(grp[1], mb=1)
            if not self._packed_stage0(grp[0], slot_toks, slot_wlen, mb=0):
                return SimResult("ERROR_FALLBACK", self.c0, self.c1, self.slots, 0,
                                 prev_dev, tuple(self.prepare_batch_called))  # type: ignore[arg-type]

            if not self._packed_stage1(grp[0], slot_toks, slot_wlen, mb=0):
                # Roll back GPU0 GDN/KV for grp[0] since stage1 failed before any commit
                for idx in grp[0]:
                    s = self.slots[idx].seq
                    p = self.c0.pos[s]
                    if slot_wlen[idx] > 1 and self.c0.step_snap[s] is not None:
                        self.c0.gdn[s] = self.c0.step_snap[s]
                    for j in range(slot_wlen[idx]):
                        self.c0.kv[s].pop(p + j, None)
                return SimResult("ERROR_FALLBACK", self.c0, self.c1, self.slots, 0,
                                 prev_dev, tuple(self.prepare_batch_called))  # type: ignore[arg-type]

            if not self._packed_stage0(grp[1], slot_toks, slot_wlen, mb=1):
                self._sync_stream(1)
                self._emit_and_keep_group(grp[0], slot_toks, slot_wlen)
                self._sync_stream(1)
                self._sync_stream(0)
                beats_done = 1
                return SimResult("PACKED", self.c0, self.c1, self.slots, beats_done,
                                 prev_dev, tuple(self.prepare_batch_called))  # type: ignore[arg-type]

            inflight = 0
            other = 1
            max_beats = max(1, self.cfg.burst * 2 - 1)
            for beat in range(max_beats):
                self._sync_stream(1)
                alive_inflight = self._emit_and_keep_group(grp[inflight], slot_toks, slot_wlen)
                beats_done += 1

                want_more = (beat + 1 < max_beats) and alive_inflight
                if want_more:
                    for idx in grp[inflight]:
                        s = self.slots[idx].seq
                        if self.c0.pos[s] + 2 > self.cfg.max_context:
                            want_more = False
                            break

                if want_more:
                    # Draft grp[inflight] on GPU1 in chunks <= 2 and harvest BEFORE next stage0(grp[inflight])!
                    self._batch_draft_group(grp[inflight], slot_toks, slot_wlen)

                # Enqueue stage1(grp[other]) on GPU1
                st1_ok = self._packed_stage1(grp[other], slot_toks, slot_wlen, mb=other)
                if not st1_ok:
                    self._sync_stream(1)
                    self._sync_stream(0)
                    raise RuntimeError("GPU1 packed stage1 failed in steady loop")

                if not want_more:
                    if self.cfg.fault_mode == "SKIP_DRAIN_ON_EOS":
                        # Buggy DevOps breaks AND returns early without draining grp[other]!
                        return SimResult("PACKED", self.c0, self.c1, self.slots, beats_done,
                                         prev_dev, tuple(self.prepare_batch_called))  # type: ignore[arg-type]
                    inflight = other
                    break

                if not self._packed_stage0(grp[inflight], slot_toks, slot_wlen, mb=inflight):
                    inflight = other
                    break

                inflight, other = other, inflight
            else:
                # Normal loop exhaustion: grp[other] was just staged on GPU0 -> run its stage1?
                # Note: at loop end inflight holds the group currently running on GPU1!
                pass

            # Clean Drain: finish the single in-flight group on GPU1 and commit on both GPUs!
            self._sync_stream(1)
            self._emit_and_keep_group(grp[inflight], slot_toks, slot_wlen)
            beats_done += 1
            self._sync_stream(1)
            self._sync_stream(0)
            return SimResult("PACKED", self.c0, self.c1, self.slots, beats_done,
                             prev_dev, tuple(self.prepare_batch_called))  # type: ignore[arg-type]
        except RuntimeError:
            self._sync_stream(1)
            self._sync_stream(0)
            # Roll back uncommitted speculative GPU0/GPU1 GDN/KV deltas for cleanliness in sim
            return SimResult("ERROR_FALLBACK", self.c0, self.c1, self.slots, beats_done,
                             prev_dev, tuple(self.prepare_batch_called))  # type: ignore[arg-type]
        finally:
            # RAII CleanupGuard
            self.c0.bound = home0
            self.c1.bound = home1
            self.c0.recorded = prev_rec0
            self.c1.recorded = prev_rec1
            self.c0.rows_of_active = False
            self.c1.rows_of_active = False
            self.active_dev = prev_dev


# =============================================================================
# 2. C++ Source Parsing & Naming-Agnostic Static Contract Auditor (S01..S07)
# =============================================================================

def strip_comments(src: str) -> str:
    """Strip C/C++ line & block comments while preserving string literals and newlines."""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                if ch == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if ch == q:
                    break
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _match_balanced(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching closing delimiter (respecting string/char literals), or -1."""
    depth = 0
    i, n = open_idx, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_body(code: str, func_name: str) -> Optional[str]:
    """
    Extract function definition body for `func_name`, immune to function-pointer
    parameters like `bool (*is_eos_fn)(const void*, int32_t)` via balanced parens.
    """
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(code):
        # Skip calls preceded by '.', '->', 'return', '=', '!', '(', ','
        prefix = code[max(0, m.start() - 32):m.start()].rstrip()
        if prefix.endswith((".", "->", "return", "=", "!", "(", ",", "?", ":", "&&", "||")):
            continue
        open_p = code.find("(", m.start())
        close_p = _match_balanced(code, open_p, "(", ")")
        if close_p < 0:
            continue
        # Scan qualifiers (const, noexcept, trailing return) until '{' or ';'
        j = close_p + 1
        n = len(code)
        while j < n and code[j] not in "{;":
            j += 1
        if j < n and code[j] == "{":
            close_b = _match_balanced(code, j, "{", "}")
            if close_b > j:
                return code[j:close_b + 1]
    return None


def _discover_all_functions(code: str) -> Dict[str, str]:
    """Discover top-level/namespace C++ function definitions in stripped source."""
    funcs: Dict[str, str] = {}
    pat = re.compile(r"(?:^|\n)[ \t]*(?:static\s+|inline\s+|bool\s+|void\s+|int\s+|auto\s+)"
                     r"[\w:*&<>\s]*?\b([A-Za-z_]\w*)\s*\(")
    for m in pat.finditer(code):
        name = m.group(1)
        if name in ("if", "for", "while", "switch", "catch", "sizeof", "alignof", "return"):
            continue
        open_p = code.find("(", m.end() - 1)
        if open_p < 0:
            continue
        close_p = _match_balanced(code, open_p, "(", ")")
        if close_p < 0:
            continue
        j = close_p + 1
        n = len(code)
        while j < n and code[j] not in "{;":
            j += 1
        if j < n and code[j] == "{":
            close_b = _match_balanced(code, j, "{", "}")
            if close_b > j:
                funcs[name] = code[j:close_b + 1]
    return funcs


def audit_seams_source(raw_src: str) -> Dict[str, List[str]]:
    """
    Audit features/grouped-moe/src/seams.cpp against O-13b contract S01..S07.
    Returns dict mapping rule_id -> list of violation messages (empty == PASS).
    """
    code = strip_comments(raw_src)
    errors: Dict[str, List[str]] = {f"S0{i}": [] for i in range(1, 8)}

    funcs = _discover_all_functions(code)
    # Locate packed entry function(s): any function referencing HERD_MUSA_BGEN_MTP_PACKED
    entry_names = [
        name for name, body in funcs.items()
        if '"HERD_MUSA_BGEN_MTP_PACKED"' in body
    ]
    if not entry_names:
        errors["S01"].append(
            "Missing HERD_MUSA_BGEN_MTP_PACKED env toggle / packed Batch-MTP Tik-Tok entry in seams.cpp"
        )
        for k in ("S02", "S03", "S04", "S05", "S06", "S07"):
            errors[k].append("Skipped/failed because O-13b packed entry is absent")
        return errors

    entry_body = "\n".join(funcs[name] for name in entry_names)
    # Also include any helper called by entry_body (excluding known pre-existing non-packed helpers)
    called_helpers: Dict[str, str] = {}
    for fname, fbody in funcs.items():
        if fname in entry_names or fname in KNOWN_NON_PACKED_HELPERS:
            continue
        if re.search(rf"\b{re.escape(fname)}\s*\(", entry_body):
            called_helpers[fname] = fbody
    # One more hop for helpers calling sub-helpers (e.g. musa_sym_pp_bgen_mtp_packed_tiktok -> stage0/1)
    hop1_combined = entry_body + "\n" + "\n".join(called_helpers.values())
    for fname, fbody in funcs.items():
        if fname in entry_names or fname in called_helpers or fname in KNOWN_NON_PACKED_HELPERS:
            continue
        if re.search(rf"\b{re.escape(fname)}\s*\(", hop1_combined):
            called_helpers[fname] = fbody

    all_packed_body = entry_body + "\n" + "\n".join(called_helpers.values())
    # Identify stage bodies: helpers touching rows_of_ or Graph magic (or entry_body if inlined)
    stage_bodies = [
        b for b in called_helpers.values()
        if ("rows_of_" in b or "head_key" in b or "hn_" in b)
    ]
    if not stage_bodies:
        stage_bodies = [entry_body]
    stages_combined = "\n".join(stage_bodies)

    # Identify packed controller body (exclude pure stage0/1 helpers if separate)
    ctrl_body = entry_body
    for fname, fbody in called_helpers.items():
        if "herd_q4_hot_tail_prepare_batch" in fbody or "CleanupGuard" in fbody or "bgen_beats" in fbody:
            ctrl_body += "\n" + fbody

    # -------------------------------------------------------------------------
    # S01: Env toggle default ON + N>=4 gate + max_g<=4 + capacity gates
    # -------------------------------------------------------------------------
    env_m = re.search(
        r'std::getenv\s*\(\s*"HERD_MUSA_BGEN_MTP_PACKED"\s*\)[^;]*;[^\n]*\n?([^\n}]+)',
        ctrl_body,
    )
    if not env_m:
        errors["S01"].append("HERD_MUSA_BGEN_MTP_PACKED getenv expression not found in packed controller")
    else:
        env_ctx = env_m.group(0)
        default_on = (
            re.search(r"!\s*\(\s*\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*==\s*'0'\s*\)", env_ctx)
            or re.search(r"!\s*\w+\s*\|\|\s*\w+\s*\[\s*0\s*\]\s*!=\s*'0'", env_ctx)
            or re.search(r"!\s*\(\s*\w+\s*&&\s*std::strcmp\s*\(\s*\w+\s*,\s*\"0\"\s*\)\s*==\s*0\s*\)", env_ctx)
        )
        default_off = re.search(r"\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*==\s*'1'", env_ctx)
        if not default_on or default_off:
            errors["S01"].append(
                "HERD_MUSA_BGEN_MTP_PACKED must default ON (disabled only when == '0'), not opt-in"
            )

    if not re.search(r"\b(?:N|n|active_b\.size\(\))\s*(?:<\s*4|>=\s*4)", ctrl_body):
        errors["S01"].append("Missing N >= 4 (or N < 4 reject) gate so N in {2,3} stay on 1-slot Ring")

    if not (
        re.search(r"\b\w*max_g\w*\s*(?:>\s*4|<=\s*4)", ctrl_body)
        or re.search(r"\b(?:N|n|active_b\.size\(\))\s*(?:>\s*8|<=\s*8)", ctrl_body)
        or re.search(r"\bgrp\s*\[\s*[01]\s*\]\.size\(\)\s*(?:>\s*4|<=\s*4)", ctrl_body)
    ):
        errors["S01"].append("Missing max_g <= 4 (or N <= 8) fail-closed upper bound gate")

    cap_missing = []
    if "rows_" not in ctrl_body:
        cap_missing.append("rows_")
    if "wlogits_rows_" not in ctrl_body:
        cap_missing.append("wlogits_rows_")
    if "card_rows" not in ctrl_body or "n_used_" not in ctrl_body:
        cap_missing.append("card_rows()/n_used_")
    if "step_snap_" not in ctrl_body or "rec_n_" not in ctrl_body:
        cap_missing.append("rec_n_/step_snap_")
    if cap_missing:
        errors["S01"].append(f"Missing fail-closed capacity/snap gate(s): {', '.join(cap_missing)}")

    # -------------------------------------------------------------------------
    # S02: Engine::Row packing, j==0 snap / j==1 nullptr, rows_of_ cleanup
    # -------------------------------------------------------------------------
    row_storage = stages_combined
    if re.search(r"\bPackedStageRows\s+\w+\s*\(", stages_combined):
        decl = re.search(r"\bstruct\s+PackedStageRows\s*\{", code)
        if decl:
            end = _match_balanced(code, decl.end() - 1, "{", "}")
            row_storage += code[decl.start():end + 1]
    if "Engine::Row" not in row_storage or "rows_of_" not in stages_combined or "n_rows_of_" not in stages_combined:
        errors["S02"].append("Packed stage0/1 must pack Engine::Row into e->rows_of_ and e->n_rows_of_")
    else:
        # Must assign non-null snap conditionally when wlen==2/wlen>1 for j==0, and nullptr for j==1
        has_cond_snap = bool(
            re.search(r"(?:wlen\w*\s*(?:==\s*2|>\s*1)|\bj\s*==\s*0\b)[^;\n]*\?[^;\n]*snap[^;\n]*:\s*nullptr", stages_combined)
            or re.search(r"\bj\s*==\s*0\b[^;\n]*&&[^;\n]*(?:wlen\w*\s*(?:==\s*2|>\s*1))[^;\n]*\?[^;\n]*snap", stages_combined)
        )
        # Detect j==1 bug: second push_back/assignment putting non-null snap, OR loop assigning snap without j==0 guard
        has_second_row_null = bool(
            re.search(r"\+\s*1\b[^;\n{}]*,\s*nullptr\s*\}", stages_combined)
            or re.search(r"\bj\s*==\s*0\b[^;\n]*\?[^;\n]*snap[^;\n]*:\s*nullptr", stages_combined)
        )
        # Explicitly reject bug where `pos + 1` row passes snap instead of nullptr
        bad_second_row_snap = bool(
            re.search(r"\+\s*1\b[^;\n{}]*,\s*(?:[^,\n}]*snap\w*)\s*\}", stages_combined)
        )
        # Explicitly reject loop `for (... j < wlen ...)` pushing snap without `j == 0` guard
        bad_loop_snap = False
        for lm in re.finditer(r"for\s*\([^)]*\b(\w+)\s*=\s*0\s*;\s*\1\s*<\s*\w*wlen\w*[^)]*\)\s*\{", stages_combined):
            jvar = lm.group(1)
            lb_end = _match_balanced(stages_combined, lm.end() - 1, "{", "}")
            if lb_end > lm.end():
                lbody = stages_combined[lm.end() - 1:lb_end + 1]
                if "snap" in lbody and not re.search(rf"\b{re.escape(jvar)}\s*==\s*0\b", lbody):
                    bad_loop_snap = True
        if not has_cond_snap:
            errors["S02"].append("Packed stage must attach step_snap only on j==0 when wlen==2 (else nullptr)")
        if not has_second_row_null or bad_second_row_snap or bad_loop_snap:
            errors["S02"].append("Packed stage j==1 speculative row must ALWAYS set .snap = nullptr")
        if not re.search(r"\brows_of_\s*=\s*nullptr\s*;", row_storage):
            errors["S02"].append("Packed stage must clear e->rows_of_ = nullptr after use")
        if not re.search(r"\bn_rows_of_\s*=\s*0\s*;", row_storage):
            errors["S02"].append("Packed stage must clear e->n_rows_of_ = 0 after use")

    # -------------------------------------------------------------------------
    # S03: Dedicated Whole-Pass Graph namespace & complete wkey
    # -------------------------------------------------------------------------
    magics_hex = [int(m, 16) for m in re.findall(r"\b0x53594[Dd][0-9A-Fa-f]{2}\b", stages_combined)]
    reused = sorted(set(magics_hex) & EXISTING_GRAPH_MAGICS)
    if reused:
        errors["S03"].append(
            "Packed stage reused existing Graph namespace magic(s): "
            + ", ".join(f"0x{x:08X}" for x in reused)
        )
    distinct_new = set(magics_hex) - EXISTING_GRAPH_MAGICS
    # Also accept non-0x53594Dxx 32/64-bit hex magics initializing wkey (e.g. 0x5041434B...)
    alt_magics = {
        int(m, 16)
        for m in re.findall(r"\bwkey\s*=\s*(?:uint64_t\s*\(\s*)?(0x[0-9A-Fa-f]{8,16})[uUlL]*", stages_combined)
    } - EXISTING_GRAPH_MAGICS
    if len(distinct_new | alt_magics) < 2:
        errors["S03"].append(
            "Packed stage0 and stage1 must use >=2 distinct dedicated Graph namespace magics (disjoint from 0x53594D00/10/20/30)"
        )

    # Check wkey hashes tot_rows, seq, wlen/has_snap, and head_key(...)
    wkey_lines = "\n".join(
        line for line in stages_combined.splitlines()
        if any(k in line for k in ("wkey", "head_key", "hash", "mix"))
    )
    wkey_missing = []
    if not re.search(r"\b(?:tot_rows|n_rows|rows\.size\(\)|tot)\b", wkey_lines):
        wkey_missing.append("tot_rows")
    if not re.search(r"\b(?:seq\w*|r\.seq)\b", wkey_lines):
        wkey_missing.append("per-slot/row seq")
    if not re.search(r"(?:\bwlen\w*|\bhas_snap\b|\.snap\s*!=\s*nullptr|\bsnap\w*\s*\?)", wkey_lines):
        wkey_missing.append("per-slot wlen or has_snap")
    if "head_key(" not in stages_combined:
        wkey_missing.append("head_key(...)")
    if wkey_missing:
        errors["S03"].append(f"Packed Graph wkey incomplete; missing: {', '.join(wkey_missing)}")

    # -------------------------------------------------------------------------
    # S04: Qwen4 hn_ writeback at GPU1 packed stage1 tail with hc_dim_ & + dh
    # -------------------------------------------------------------------------
    # Locate the stage1 body (the one referencing hn_ or draft_ + output_rows)
    stage1_candidates = [b for b in stage_bodies if "hn_" in b or "output_rows" in b]
    s1_body = "\n".join(stage1_candidates) if stage1_candidates else stages_combined

    if "hn_" not in s1_body or "cudaMemcpyAsync" not in s1_body:
        errors["S04"].append("Packed stage1 missing Qwen4 hn_ cudaMemcpyAsync writeback from e1->r_")
    else:
        # Stride MUST be hc_dim_ or streams() * n_embd_ (never plain n_embd_ alone!)
        has_hc_stride = bool(
            re.search(r"streams\s*\(\s*\)\s*\)\s*\*\s*(?:size_t\s*\(\s*)?\w*->n_embd_", s1_body)
            or re.search(r"streams\s*\(\s*\)\s*\*\s*(?:size_t\s*\(\s*)?\w*->n_embd_", s1_body)
            or re.search(r"n_embd_\s*\)?\s*\*\s*(?:size_t\s*\(\s*)?\w*->streams\s*\(\s*\)", s1_body)
            or re.search(r"\bhc_dim_\b", s1_body)
            or re.search(r"\br_row\b", s1_body)
        )
        # Catch explicit wrong stride `dh = size_t(e1->n_embd_);` or `dh = e1->n_embd_;`
        wrong_dh_def = bool(
            re.search(r"\b(?:dh|hn_stride|row_stride)\s*=\s*(?:size_t\s*\(\s*)?\w*->n_embd_\s*\)?\s*;", s1_body)
        )
        if not has_hc_stride or wrong_dh_def:
            errors["S04"].append(
                "Qwen4 hn_ writeback stride must use hc_dim_ (streams() * n_embd_), NOT plain n_embd_"
            )

        # Inspect cudaMemcpyAsync calls touching hn_
        hn_copies = [
            m.group(0)
            for m in re.finditer(r"cudaMemcpyAsync\s*\([^;]+?\)\s*;", s1_body, re.DOTALL)
            if "hn_" in m.group(0)
        ]
        if not hn_copies:
            # Also check when dst pointer variable was computed from seq_state(..., hn_) right before cudaMemcpyAsync
            if not (re.search(r"seq_state\s*\([^;]+hn_[^;]+\)", s1_body) and re.search(r"->r_\s*\+", s1_body)):
                errors["S04"].append("Missing cudaMemcpyAsync copying e1->r_ + row_off*dh into seq_state(seq, hn_) + dh")
            else:
                hn_ctx = s1_body
                if not re.search(r"hn_[^;]*\+\s*(?:size_t\s*\(\s*1\s*\)\s*\*\s*)?(?:dh|r_row|hc_dim\w*|stride\w*)", hn_ctx):
                    errors["S04"].append("Qwen4 hn_ writeback dst missing `+ dh` offset (would clobber row 0)")
                if not re.search(r"->r_\s*\+\s*[^,;]*\*", hn_ctx):
                    errors["S04"].append("Qwen4 hn_ writeback src must index `e1->r_ + row_off * dh` (not xn_ or flat r_)")
        else:
            good_copy = False
            # Qwen4 selects the residual stream before the copy; other models use xn_.
            q4_src = re.search(r"\bconst float\s*\*\s*(\w+)\s*=\s*q4_1\s*\?\s*e1->r_\s*:\s*e1->xn_\s*;", s1_body)
            for cp in hn_copies:
                has_dst_plus_dh = bool(
                    re.search(r"hn_\s*\)\s*\+\s*(?:size_t\s*\(\s*1\s*\)\s*\*\s*)?(?:dh|r_row|hc_dim\w*|stride\w*)", cp)
                )
                has_src_r_off = bool(re.search(r"->r_\s*\+\s*[^,;]*\*", cp)) and ("xn_" not in cp)
                if q4_src and q4_src.end() <= s1_body.index(cp):
                    has_src_r_off |= bool(re.search(
                        rf",\s*{re.escape(q4_src[1])}\s*\+\s*size_t\(row_off\)\s*\*\s*dh\s*,", cp))
                has_wlen_bytes = bool(re.search(r"\bwlen\w*[^,;]*\*[^,;]*(?:dh|r_row|hc_dim\w*|stride\w*)", cp))
                if has_dst_plus_dh and has_src_r_off and has_wlen_bytes:
                    good_copy = True
                    break
            if not good_copy:
                errors["S04"].append(
                    "Qwen4 hn_ cudaMemcpyAsync must copy `wlen * dh * sizeof(float)` from `e1->r_ + row_off * dh` to `seq_state(seq, e1->hn_) + dh`"
                )

    # -------------------------------------------------------------------------
    # S05: SAW4 hot_tail bidirectional herd_q4_hot_tail_prepare_batch (GPU0 & GPU1)
    # -------------------------------------------------------------------------
    pb_calls = re.findall(r"herd_q4_hot_tail_prepare_batch\s*\(([^;]+?)\)\s*;", ctrl_body)
    if not pb_calls:
        errors["S05"].append("Packed path missing herd_q4_hot_tail_prepare_batch call before multi-row q4rows")
    else:
        if len(pb_calls) != 1 or not re.match(r"\s*&\s*e0\s*,", pb_calls[0]):
            errors["S05"].append("Packed preparation must enter the PP chain once at &e0")

    # -------------------------------------------------------------------------
    # S06: 2-slot at_slot draft chunking (<= 2) + st1 sync + h_picks_ harvest
    # -------------------------------------------------------------------------
    # Find draft loop(s) in controller
    has_chunk_cap_2 = bool(
        re.search(r"(?:std::min\s*(?:<[^>]+>)?\s*\(\s*2\b|std::min\s*(?:<[^>]+>)?\s*\([^,]+,\s*2\s*\)|\b(?:draft_chunk|chunk|prime_chunk)\s*=\s*2\b|\+=\s*2\b)", ctrl_body)
    )
    has_parity_mask = bool(re.search(r"&\s*1\b", ctrl_body))
    has_draft_sync = "cudaStreamSynchronize(st1)" in ctrl_body
    has_picks_read = "h_picks_" in ctrl_body
    # Also verify no unchunked loop directly launches draft over all `g_sz` without step <= 2
    if not (has_chunk_cap_2 and has_parity_mask and has_draft_sync and has_picks_read):
        errors["S06"].append(
            "Packed batch draft must chunk at <= 2 slots (`min(2, ...)` / `+= 2`), map host_slot with `& 1`, sync `st1` per chunk, and harvest `h_picks_`"
        )

    # -------------------------------------------------------------------------
    # S07: Dual-GPU Clean Drain, mid-run exit, & RAII CleanupGuard
    # -------------------------------------------------------------------------
    has_raii_dtor = bool(re.search(r"~\w+\s*\(\s*\)", ctrl_body))
    restores_bound = "bound_" in ctrl_body and "hold(" in ctrl_body
    restores_rec = "recorded_" in ctrl_body
    restores_dev = "cudaSetDevice(prev_dev)" in ctrl_body
    def drains_pair(body: str) -> bool:
        return all(f"cudaStreamSynchronize(st{dev})" in body for dev in (0, 1))

    # Inspect the controller's scheduling try, not short hold() guards in destructors.
    # A drain in a catch is no evidence of a drain on successful return.
    has_both_sync = False
    catches = []
    for tm in re.finditer(r"\btry\s*\{", ctrl_body):
        end = _match_balanced(ctrl_body, tm.end() - 1, "{", "}")
        body = ctrl_body[tm.end():end]
        if "return true;" not in body:
            continue
        has_both_sync = drains_pair(body)
        handlers = ctrl_body[end + 1:]
        while cm := re.match(r"\s*catch\s*\([^)]*\)\s*\{", handlers):
            stop = _match_balanced(handlers, cm.end() - 1, "{", "}")
            if stop == -1:
                break
            handler = handlers[cm.end():stop]
            terminal = re.search(r"\bstd::abort\(\)\s*;\s*$", handler) and "return" not in handler
            catches.append(bool(terminal) or drains_pair(handler))
            handlers = handlers[stop + 1:]
        break
    if not (has_raii_dtor and restores_bound and restores_rec and restores_dev):
        errors["S07"].append("Packed path missing RAII CleanupGuard restoring bound_, recorded_, and prev_dev")
    if not (has_both_sync and catches and all(catches)):
        errors["S07"].append("Packed path must drain both cards on success and on recoverable exceptions")

    return errors


# =============================================================================
# 3. Two Distinct Golden Reference Implementations & 16 Single-Fault Mutants
# =============================================================================

GOLDEN_STYLE_A = r'''
#if defined(__MUSA_BUILD__)
namespace herd::grouped_moe {
namespace {

bool sym_pp_packed_mtp_stage0(Engine* e0, const int* seqs, const int32_t* toks, const int* wlens,
                              float* const* snaps, int g_sz, int mb, int prev_mb) {
    cudaSetDevice(0);
    std::vector<Engine::Row> rows;
    rows.reserve(size_t(g_sz) * 2u);
    int tot_rows = 0;
    for (int i = 0; i < g_sz; ++i) {
        const int s = seqs[i];
        const int64_t p = e0->seqs_[size_t(s)].pos;
        const int wlen = wlens[i];
        rows.push_back({s, p, (wlen == 2 && snaps[i]) ? snaps[i] : nullptr});
        if (wlen == 2) {
            rows.push_back({s, p + 1, nullptr});
        }
        tot_rows += wlen;
    }
    e0->rows_of_ = rows.data();
    e0->n_rows_of_ = tot_rows;
    uint64_t wkey = 0x53594D60ULL ^ uint64_t(tot_rows);
    for (int i = 0; i < g_sz; ++i) {
        wkey = wkey * 1315423911ULL ^ (uint64_t(seqs[i]) << 4) ^ uint64_t(wlens[i]);
    }
    for (int il = e0->lo_; il < e0->hi_; ++il) {
        wkey ^= uint64_t(e0->head_key(e0->layers_[size_t(il)], tot_rows));
    }
    e0->rows_of_ = nullptr;
    e0->n_rows_of_ = 0;
    return true;
}

bool sym_pp_packed_mtp_stage1(Engine* e1, const int* seqs, const int32_t* toks, const int* wlens,
                              float* const* snaps, int g_sz, int mb) {
    cudaSetDevice(1);
    std::vector<Engine::Row> rows;
    rows.reserve(size_t(g_sz) * 2u);
    int tot_rows = 0;
    for (int i = 0; i < g_sz; ++i) {
        const int s = seqs[i];
        const int64_t p = e1->seqs_[size_t(s)].pos;
        const int wlen = wlens[i];
        rows.push_back({s, p, (wlen == 2 && snaps[i]) ? snaps[i] : nullptr});
        if (wlen == 2) {
            rows.push_back({s, p + 1, nullptr});
        }
        tot_rows += wlen;
    }
    e1->rows_of_ = rows.data();
    e1->n_rows_of_ = tot_rows;
    uint64_t wkey = 0x53594D70ULL ^ uint64_t(tot_rows);
    for (int i = 0; i < g_sz; ++i) {
        wkey = wkey * 1315423911ULL ^ (uint64_t(seqs[i]) << 4) ^ uint64_t(wlens[i]);
    }
    for (int il = e1->lo_; il < e1->hi_; ++il) {
        wkey ^= uint64_t(e1->head_key(e1->layers_[size_t(il)], tot_rows));
    }
    e1->output_rows(tot_rows);
    if (e1->draft_ && e1->hn_) {
        const size_t dh = size_t(e1->streams()) * size_t(e1->n_embd_);
        int row_off = 0;
        for (int i = 0; i < g_sz; ++i) {
            const int wlen = wlens[i];
            cudaMemcpyAsync(e1->seq_state(seqs[i], e1->hn_) + dh,
                            e1->r_ + size_t(row_off) * dh,
                            size_t(wlen) * dh * sizeof(float),
                            cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(e1->st_));
            row_off += wlen;
        }
    }
    e1->rows_of_ = nullptr;
    e1->n_rows_of_ = 0;
    return true;
}

bool musa_sym_pp_bgen_mtp_packed_tiktok(strata::poly::Engine& e0, void* session,
                                        SymSlotLayout* slots, const std::vector<int>& active_b,
                                        bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    static const bool packed_on = [] {
        const char* v = std::getenv("HERD_MUSA_BGEN_MTP_PACKED");
        return !(v && v[0] == '0');
    }();
    const int N = int(active_b.size());
    if (!packed_on || N < 4) return false;
    const int mid = N / 2;
    const int max_g = std::max(mid, N - mid);
    if (max_g > 4) return false;
    strata::poly::Engine* e1 = e0.next_.get();
    const int need_rows = 2 * max_g;
    if (!e1 || e0.rows_ < need_rows || e1->rows_ < need_rows ||
        e0.wlogits_rows_ < need_rows || e1->wlogits_rows_ < need_rows ||
        e0.card_rows() < need_rows * e0.n_used_ || e1->card_rows() < need_rows * e1->n_used_) {
        return false;
    }
    if ((e0.rec_n_ > 0 && !e0.step_snap_) || (e1->rec_n_ > 0 && !e1->step_snap_)) {
        return false;
    }

    std::vector<int> all_seqs(size_t(N));
    for (int i = 0; i < N; ++i) all_seqs[size_t(i)] = active_b[size_t(i)] + 1;
    if (herd_q4_hot_tail_prepare_batch) {
        herd_q4_hot_tail_prepare_batch(&e0, all_seqs.data(), N);
    }

    const bool prev_rec0 = std::exchange(e0.recorded_, false);
    const bool prev_rec1 = std::exchange(e1->recorded_, false);
    const int home0 = e0.bound_;
    const int home1 = e1->bound_;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaStream_t st0 = static_cast<cudaStream_t>(e0.st_);
    cudaStream_t st1 = static_cast<cudaStream_t>(e1->st_);
    struct CleanupGuard {
        Engine& e0; Engine* e1; int home0, home1, prev_dev; bool r0, r1;
        ~CleanupGuard() {
            cudaSetDevice(0); if (e0.bound_ != home0) e0.hold(home0); e0.recorded_ = r0;
            cudaSetDevice(1); if (e1->bound_ != home1) e1->hold(home1); e1->recorded_ = r1;
            cudaSetDevice(prev_dev);
        }
    } guard{e0, e1, home0, home1, prev_dev, prev_rec0, prev_rec1};

    auto batch_draft = [&](const std::vector<int>& grp) {
        const int g_sz = int(grp.size());
        const int draft_chunk = std::min(2, g_sz);
        for (int base = 0; base < g_sz; base += draft_chunk) {
            const int end = std::min(g_sz, base + draft_chunk);
            for (int i = base; i < end; ++i) {
                const int off = i - base;
                (void)(off & 1);
            }
            (void)cudaStreamSynchronize(st1);
            for (int i = base; i < end; ++i) {
                const int off = i - base;
                (void)e1->h_picks_[off].token;
            }
        }
    };

    try {
        std::vector<int> grp[2];
        batch_draft(grp[0]);
        (void)sym_pp_packed_mtp_stage0(&e0, nullptr, nullptr, nullptr, nullptr, 2, 0, -1);
        (void)sym_pp_packed_mtp_stage1(e1, nullptr, nullptr, nullptr, nullptr, 2, 0);
        (void)cudaStreamSynchronize(st1);
        (void)cudaStreamSynchronize(st0);
        return true;
    } catch (const std::exception&) {
        cudaSetDevice(1); (void)cudaStreamSynchronize(st1);
        cudaSetDevice(0); (void)cudaStreamSynchronize(st0);
        return false;
    }
}
} // namespace
} // namespace herd::grouped_moe
#endif
'''

# Style B: inline loop packing with `j == 0 && wlen == 2`, `hc_dim_` stride, pair loop for prepare_batch,
# `has_snap` in wkey, and distinct 0x53594D80 / 0x53594D90 magics.
GOLDEN_STYLE_B = r'''
#if defined(__MUSA_BUILD__)
namespace herd::grouped_moe {
namespace {

bool sym_pp_bgen_packed_stage0(Engine* e0, const int* seqs, const int* wlens,
                               float* const* snaps, int g_sz) {
    std::vector<Engine::Row> rows;
    for (int i = 0; i < g_sz; ++i) {
        for (int j = 0; j < wlens[i]; ++j) {
            rows.push_back({seqs[i], e0->pos_ + j, (j == 0 && wlens[i] == 2) ? snaps[i] : nullptr});
        }
    }
    const int n_rows = int(rows.size());
    e0->rows_of_ = rows.data();
    e0->n_rows_of_ = n_rows;
    uint64_t wkey = 0x53594D80ULL ^ uint64_t(n_rows);
    for (const auto& r : rows) {
        const bool has_snap = (r.snap != nullptr);
        wkey = wkey * 1099511628211ULL ^ uint64_t(r.seq) ^ (uint64_t(has_snap) << 16);
    }
    for (int il = e0->lo_; il < e0->hi_; ++il) {
        wkey ^= uint64_t(e0->head_key(e0->layers_[size_t(il)], n_rows));
    }
    e0->rows_of_ = nullptr;
    e0->n_rows_of_ = 0;
    return true;
}

bool sym_pp_bgen_packed_stage1(Engine* e1, const int* seqs, const int* wlens,
                               float* const* snaps, int g_sz) {
    std::vector<Engine::Row> rows;
    for (int i = 0; i < g_sz; ++i) {
        for (int j = 0; j < wlens[i]; ++j) {
            rows.push_back({seqs[i], e1->pos_ + j, (j == 0 && wlens[i] == 2) ? snaps[i] : nullptr});
        }
    }
    const int n_rows = int(rows.size());
    e1->rows_of_ = rows.data();
    e1->n_rows_of_ = n_rows;
    uint64_t wkey = 0x53594D90ULL ^ uint64_t(n_rows);
    for (const auto& r : rows) {
        const bool has_snap = (r.snap != nullptr);
        wkey = wkey * 1099511628211ULL ^ uint64_t(r.seq) ^ (uint64_t(has_snap) << 16);
    }
    for (int il = e1->lo_; il < e1->hi_; ++il) {
        wkey ^= uint64_t(e1->head_key(e1->layers_[size_t(il)], n_rows));
    }
    e1->output_rows(n_rows);
    if (e1->draft_ && e1->hn_) {
        const size_t hc_dim = size_t(e1->hc_dim_);
        int base_row = 0;
        for (int i = 0; i < g_sz; ++i) {
            const int wlen = wlens[i];
            cudaMemcpyAsync(e1->seq_state(seqs[i], e1->hn_) + hc_dim,
                            e1->r_ + size_t(base_row) * hc_dim,
                            size_t(wlen) * hc_dim * sizeof(float),
                            cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(e1->st_));
            base_row += wlen;
        }
    }
    e1->rows_of_ = nullptr;
    e1->n_rows_of_ = 0;
    return true;
}

bool musa_sym_pp_bgen_mtp_tiktok(strata::poly::Engine& e0, void* session,
                                 SymSlotLayout* slots, const std::vector<int>& active_b,
                                 bool (*is_eos_fn)(const void*, int32_t)) noexcept {
    static const bool packed_enabled = [] {
        const char* v = std::getenv("HERD_MUSA_BGEN_MTP_PACKED");
        return !v || v[0] != '0';
    }();
    const int N = int(active_b.size());
    strata::poly::Engine* e1 = e0.next_.get();
    if (packed_enabled && N >= 4 && N <= 8) {
        const int max_g = (N + 1) / 2;
        const int need = 2 * max_g;
        const bool cap_ok = e1 && e0.rows_ >= need && e1->rows_ >= need &&
                            e0.wlogits_rows_ >= need && e1->wlogits_rows_ >= need &&
                            e0.card_rows() >= need * e0.n_used_ && e1->card_rows() >= need * e1->n_used_ &&
                            (e0.rec_n_ == 0 || e0.step_snap_) && (e1->rec_n_ == 0 || e1->step_snap_);
        if (cap_ok) {
            std::vector<int> seqs(size_t(N));
            if (herd_q4_hot_tail_prepare_batch) {
                herd_q4_hot_tail_prepare_batch(&e0, seqs.data(), N);
            }
            const bool prev_rec0 = std::exchange(e0.recorded_, false);
            const bool prev_rec1 = std::exchange(e1->recorded_, false);
            const int home0 = e0.bound_, home1 = e1->bound_;
            int prev_dev = 0;
            cudaGetDevice(&prev_dev);
            cudaStream_t st0 = static_cast<cudaStream_t>(e0.st_);
            cudaStream_t st1 = static_cast<cudaStream_t>(e1->st_);
            struct ScopeGuard {
                Engine& e0; Engine* e1; int h0, h1, pd; bool r0, r1;
                ~ScopeGuard() {
                    e0.hold(h0); e0.recorded_ = r0;
                    e1->hold(h1); e1->recorded_ = r1;
                    cudaSetDevice(prev_dev);
                }
            } sg{e0, e1, home0, home1, prev_dev, prev_rec0, prev_rec1};
            try {
                for (int base = 0; base < max_g; base += 2) {
                    const int end = std::min(max_g, base + 2);
                    for (int k = base; k < end; ++k) {
                        const int slot_id = (k - base) & 1;
                        (void)slot_id;
                    }
                    (void)cudaStreamSynchronize(st1);
                    (void)e1->h_picks_[0].token;
                }
                (void)sym_pp_bgen_packed_stage0(&e0, nullptr, nullptr, nullptr, max_g);
                (void)sym_pp_bgen_packed_stage1(e1, nullptr, nullptr, nullptr, max_g);
                (void)cudaStreamSynchronize(st1);
                (void)cudaStreamSynchronize(st0);
                return true;
            } catch (const std::exception&) {
                (void)cudaStreamSynchronize(st1);
                (void)cudaStreamSynchronize(st0);
                return false;
            }
        }
    }
    return false;
}
} // namespace
} // namespace herd::grouped_moe
#endif
'''


def build_mutants() -> List[Tuple[str, str, str]]:
    """
    16 targeted single-fault mutants derived from GOLDEN_STYLE_A / GOLDEN_STYLE_B.
    Each entry: (mutant_name, expected_rule_id, mutated_source).
    """
    a = GOLDEN_STYLE_A
    b = GOLDEN_STYLE_B
    return [
        (
            "M01_missing_env_toggle",
            "S01",
            a.replace('"HERD_MUSA_BGEN_MTP_PACKED"', '"HERD_MUSA_OTHER_FLAG"'),
        ),
        (
            "M02_env_default_off",
            "S01",
            a.replace("return !(v && v[0] == '0');", "return v && v[0] == '1';"),
        ),
        (
            "M03_missing_N_ge_4_gate",
            "S01",
            a.replace("if (!packed_on || N < 4) return false;", "if (!packed_on || N < 2) return false;"),
        ),
        (
            "M04_missing_max_g_le_4_gate",
            "S01",
            a.replace("if (max_g > 4) return false;", "if (max_g < 1) return false;"),
        ),
        (
            "M05_missing_capacity_check",
            "S01",
            a.replace(
                "e0.wlogits_rows_ < need_rows || e1->wlogits_rows_ < need_rows ||",
                "false ||",
            ),
        ),
        (
            "M06_snap_on_j1_bug",
            "S02",
            a.replace("rows.push_back({s, p + 1, nullptr});", "rows.push_back({s, p + 1, snaps[i]});"),
        ),
        (
            "M07_loop_snap_without_j0_guard",
            "S02",
            b.replace(
                "(j == 0 && wlens[i] == 2) ? snaps[i] : nullptr",
                "(wlens[i] == 2) ? snaps[i] : nullptr",
            ),
        ),
        (
            "M08_snap_always_null",
            "S02",
            a.replace("(wlen == 2 && snaps[i]) ? snaps[i] : nullptr", "nullptr"),
        ),
        (
            "M09_missing_rows_of_reset",
            "S02",
            a.replace("e0->rows_of_ = nullptr;", "// forgot reset").replace("e1->rows_of_ = nullptr;", "// forgot reset"),
        ),
        (
            "M10_wkey_reuse_existing_magic",
            "S03",
            a.replace("0x53594D60ULL", "0x53594D20ULL"),
        ),
        (
            "M11_wkey_drop_wlen_has_snap",
            "S03",
            a.replace("^ uint64_t(wlens[i]);", ";"),
        ),
        (
            "M12_missing_hn_writeback",
            "S04",
            re.sub(r"if \(e1->draft_ && e1->hn_\)\s*\{.*?\n    \}", "", a, flags=re.DOTALL),
        ),
        (
            "M13_hn_wrong_stride_n_embd",
            "S04",
            a.replace(
                "const size_t dh = size_t(e1->streams()) * size_t(e1->n_embd_);",
                "const size_t dh = size_t(e1->n_embd_);",
            ),
        ),
        (
            "M14_hn_missing_plus_dh",
            "S04",
            a.replace("e1->seq_state(seqs[i], e1->hn_) + dh,", "e1->seq_state(seqs[i], e1->hn_),"),
        ),
        (
            "M15_skipped_prepare_batch_root",
            "S05",
            a.replace("herd_q4_hot_tail_prepare_batch(&e0,", "herd_q4_hot_tail_prepare_batch(e1,"),
        ),
        (
            "M16_draft_unchunked_gt2",
            "S06",
            a.replace("const int draft_chunk = std::min(2, g_sz);", "const int draft_chunk = g_sz;"),
        ),
        (
            "M17_missing_catch_dual_sync",
            "S07",
            a.replace("cudaSetDevice(0); (void)cudaStreamSynchronize(st0);", "// forgot st0 sync in catch", 1)
            .replace("cudaSetDevice(0); (void)cudaStreamSynchronize(st0);", "// forgot st0 sync"),
        ),
    ]


# =============================================================================
# 4. Compact 26-Row Constrained Combinatorial Testing (CCT) Table
# =============================================================================

CCT_TABLE: List[SimConfig] = [
    # --- Core Packing Geometries (N=4..8) & Mixes ---
    SimConfig("T01_N4_2x2_mixed_accept_reject", n_slots=4, burst=4, draft_policy="mixed",
              req_subset="R1,R2,R3,R5,R6,R7"),
    SimConfig("T02_N5_3x2_odd_split_chunk2", n_slots=5, burst=3, draft_policy="mixed",
              req_subset="R1,R2,R3,R5,R6,R7"),
    SimConfig("T03_N6_3x3_symmetric_odd", n_slots=6, burst=3, draft_policy="mixed",
              req_subset="R1,R2,R3,R5,R6,R7"),
    SimConfig("T04_N7_4x3_asym_max4", n_slots=7, burst=3, draft_policy="mixed",
              req_subset="R1,R2,R3,R5,R6,R7"),
    SimConfig("T05_N8_4x4_full_capacity", n_slots=8, burst=3, draft_policy="mixed",
              req_subset="R1,R2,R3,R5,R6,R7"),
    # --- Stress R2 (GDN rollback) & R1 (hc_dim_ hn_ carry) ---
    SimConfig("T06_N4_all_reject_gdn_rollback", n_slots=4, burst=4, draft_policy="all_reject",
              req_subset="R1,R2,R3,R7"),
    SimConfig("T07_N8_all_accept_hn_stride", n_slots=8, burst=4, draft_policy="all_accept",
              req_subset="R1,R2,R5,R7"),
    SimConfig("T08_N4_wlen_perm_same_totrows", n_slots=4, burst=5, draft_policy="flip_wlen",
              initial_pos_map={0: 4, 1: 4, 2: 4, 3: 4}, req_subset="R2,R3,R5"),
    # --- Stress R4 (SAW4 hot_tail HOT_AHEAD -> prepare_batch -> COLD_AHEAD) ---
    SimConfig("T09_N6_saw4_hot_ahead_entry", n_slots=6, burst=3, initial_hot_tail="HOT_AHEAD",
              req_subset="R4,R5,R7"),
    # --- Stress R7 (Mid-run EOS, Cancel, max_new, max_context, errors & Clean Drain) ---
    SimConfig("T10_N8_mid_eos_in_grp0", n_slots=8, burst=4, eos_map={1: 7},
              req_subset="R1,R2,R7"),
    SimConfig("T11_N8_mid_eos_in_grp1", n_slots=8, burst=4, eos_map={5: 10, 7: 12},
              req_subset="R1,R2,R7"),
    SimConfig("T12_N6_mid_cancel_flag", n_slots=6, burst=4, cancel_map={2: 2},
              req_subset="R7"),
    SimConfig("T13_N4_max_new_exact_bound", n_slots=4, burst=4, draft_policy="all_accept",
              max_new_map={0: 1, 1: 3, 2: 2, 3: 5}, req_subset="R1,R2,R7"),
    SimConfig("T14_N4_max_context_tight", n_slots=4, burst=4, max_context=12,
              initial_pos_map={0: 8, 1: 9, 2: 8, 3: 9}, req_subset="R2,R6,R7"),
    SimConfig("T15_N4_stage0_fail_midrun", n_slots=4, burst=4, fail_stage0_on_call=3,
              req_subset="R2,R7"),
    SimConfig("T16_N4_stage1_fail_prime", n_slots=4, burst=3, fail_stage1_on_call=1,
              expect_mode="ERROR_FALLBACK", req_subset="R2,R7"),
    SimConfig("T17_N4_stage1_throw_midrun", n_slots=4, burst=4, throw_stage1_on_call=2,
              expect_mode="ERROR_FALLBACK", req_subset="R7"),
    # --- Stress R6 (Fail-Closed Gates & Off-by-One Capacity Boundaries) ---
    SimConfig("T18_N2_stay_ring", n_slots=2, expect_mode="RING_FALLBACK", req_subset="R6"),
    SimConfig("T19_N3_stay_ring", n_slots=3, expect_mode="RING_FALLBACK", req_subset="R6"),
    SimConfig("T20_N10_maxg5_fail_closed", n_slots=10, expect_mode="RING_FALLBACK", req_subset="R6"),
    SimConfig("T21_env_packed_0_disabled", n_slots=8, env_packed="0",
              expect_mode="RING_FALLBACK", req_subset="R6"),
    SimConfig("T22_cap_rows_off_by_one", n_slots=8, rows_cap=(16, 7),
              expect_mode="RING_FALLBACK", req_subset="R6"),
    SimConfig("T23_cap_wlogits_off_by_one", n_slots=8, wlogits_cap=(16, 7),
              expect_mode="RING_FALLBACK", req_subset="R6"),
    SimConfig("T24_cap_card_rows_off_by_one", n_slots=8, card_rows_cap=(63, 128), n_used=8,
              expect_mode="RING_FALLBACK", req_subset="R6"),
    SimConfig("T25_missing_step_snap_recn_gt0", n_slots=4, rec_n=4, has_step_snap=(True, False),
              expect_mode="RING_FALLBACK", req_subset="R2,R6"),
    # --- Pure wlen=1 Mix & No-Draft Degradation ---
    SimConfig("T26_N6_no_draft_wlen1_all", n_slots=6, burst=3, draft_policy="none_draft",
              req_subset="R1,R2,R3,R5"),
]


# =============================================================================
# 5. Unittest Suite (Part A: CCT, Part B: Counterexamples, Part C: Meta-QA, Part D: Real Repo)
# =============================================================================

PROFILE_CUDA_WITNESS = r'''
// A timing event observes the stream; it cannot complete jobs for the controller.
constexpr int cudaEventDefault = 0, cudaErrorNotReady = 91, timing_failure = 92;
struct ProfileCudaWitness {
    struct Mark {
        int owner;
        cudaStream_t stream = nullptr;
        size_t fence = 0;
        bool queried = false, blocked = false;
    };
    std::map<cudaEvent_t, Mark> live;
    std::array<std::vector<char>, 2> work;
    int device_ops = 0, event_sync = 0, ordinary_records = 0, ordinary_creates = 0, ordinary_destroys = 0;
    int creates = 0, destroys = 0, records = 0, not_ready = 0, elapsed_calls = 0;
    int stream_sync[2]{};
    bool injected = false;
    bool fault(const char* type) {
        const char* setting = std::getenv("TEST_TIMING_FAULT");
        if (injected || !setting || std::strcmp(setting, type) != 0) return false;
        injected = true;
        return true;
    }
    void submit(int owner, char stage) { work[owner].push_back(stage); }
    int create(cudaEvent_t* out) {
        if (creates == 1 && fault("create")) return timing_failure;
        *out = new std::remove_pointer_t<cudaEvent_t>{};
        live.emplace(*out, Mark{device});
        ++creates;
        return cudaSuccess;
    }
    bool timing(cudaEvent_t e) const { return live.count(e) != 0; }
    Mark& event(cudaEvent_t e) {
        require(timing(e), "timing operation used a completion event or a dead handle");
        auto& m = live.at(e);
        require(device == m.owner, "timing event used on the wrong device");
        return m;
    }
    int record(cudaEvent_t e, cudaStream_t st, int owner) {
        require(device == owner, "timing marker recorded on a foreign stream");
        auto& m = event(e);
        require(!m.blocked, "timing marker overwritten while not ready");
        if (records == 1 && fault("record")) return timing_failure;
        m = {owner, st, work[owner].size(), false, false};
        ++records;
        return cudaSuccess;
    }
    int query(cudaEvent_t e) {
        auto& m = event(e);
        require(m.stream != nullptr, "queried timing event before record");
        const char* setting = std::getenv("TEST_TIMING_FAULT");
        if (setting && std::strcmp(setting, "not-ready") == 0) {
            m.blocked = true;
            ++not_ready;
            return cudaErrorNotReady;
        }
        m.queried = true;
        return cudaSuccess;
    }
    int elapsed(float* ms, cudaEvent_t start, cudaEvent_t stop) {
        const auto& a = event(start);
        const auto& b = event(stop);
        require(a.stream && a.stream == b.stream && b.queried && !b.blocked,
                "elapsed called before a matching stop became ready");
        require(a.fence < b.fence, "timed work not submitted on the measured stream");
        const auto& order = work[a.owner];
        const char stage = order[a.fence];
        for (size_t i = a.fence + 1; i < b.fence; ++i) {
            require(order[i] == stage, "one device sample conflated different pipeline stages");
        }
        ++elapsed_calls;
        if (fault("elapsed")) return timing_failure;
        *ms = float((1 + a.owner) * (b.fence - a.fence));
        std::fprintf(stderr, "PROFILE_SAMPLE %c %d %.0f\n", stage, a.owner, *ms * 1000.0);
        return cudaSuccess;
    }
    int destroy(cudaEvent_t e) {
        (void)event(e);
        live.erase(e);
        delete e;
        ++destroys;
        return cudaSuccess;
    }
    void print() const {
        std::fprintf(stderr, "PROFILE_CUDA sync0=%d sync1=%d evsync=%d evrec=%d devops=%d ordinary_create=%d ordinary_destroy=%d"
                     " create=%d destroy=%d record=%d live=%zu notready=%d elapsed=%d injected=%d\n",
                     stream_sync[0], stream_sync[1], event_sync, ordinary_records, device_ops,
                     ordinary_creates, ordinary_destroys,
                     creates, destroys, records, live.size(), not_ready, elapsed_calls, int(injected));
    }
};
static ProfileCudaWitness profile_cuda;
static int cudaPeekAtLastError() { ++profile_cuda.device_ops; return cudaSuccess; }
static int cudaEventCreate(cudaEvent_t* e) { return profile_cuda.create(e); }
static int cudaEventQuery(cudaEvent_t e) { return profile_cuda.query(e); }
static int cudaEventElapsedTime(float* ms, cudaEvent_t first, cudaEvent_t last) {
    return profile_cuda.elapsed(ms, first, last);
}
'''

# Keep the existing completion regression runnable on the pre-profile revision.
# Once the controller uses the profiler, this includes the real implementation.
PROFILE_INCLUDE = r'''
#if __has_include("musa_bgen_profile.hpp")
#include "musa_bgen_profile.hpp"
namespace bgen_prof = herd::grouped_moe::bgen_prof;
namespace gm { namespace bgen_prof = ::bgen_prof; }
#endif
'''


def bgen_witness(test, work, name, program):
    exe = pathlib.Path(work) / name
    program = program.replace("@PROFILE_CUDA@", PROFILE_CUDA_WITNESS).replace("@PROFILE_INCLUDE@", PROFILE_INCLUDE)
    built = subprocess.run(["c++", "-std=c++17", "-O1", "-I", str(SEAMS_CPP.parent),
                            "-x", "c++", "-", "-o", str(exe)], input=program,
                           capture_output=True, text=True, timeout=20)
    test.assertEqual(built.returncode, 0, built.stderr)
    return exe


def run_bgen_witness(exe, scenario, level=None, trace=None, fault=None, **extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("HERD_") and k != "TEST_TIMING_FAULT"}
    for key, value in (("HERD_MUSA_BGEN_PROF", level), ("HERD_MUSA_BGEN_TRACE", trace),
                       ("TEST_TIMING_FAULT", fault)):
        if value is not None:
            env[key] = value
    return subprocess.run([exe, scenario], capture_output=True, text=True, env=env | extra, timeout=5)


def _profile_line(test, run, prefix):
    lines = [line for line in run.stderr.splitlines() if line.startswith(prefix)]
    test.assertEqual(len(lines), 1, run.stderr)
    return lines[0]


def _fields(line):
    return dict(re.findall(r"(\w+)=([^\s()]+)", line))


def bgen_counters(test, run):
    return {key: int(value) for key, value in _fields(_profile_line(test, run, "PROFILE_CUDA ")).items()}


def check_bgen_unchanged(test, base, run, level):
    test.assertEqual(run.returncode, base.returncode, run.stderr)
    protocol = lambda text: [line.rsplit(" ", 1)[0] if line.startswith("BDONE ") else line
                             for line in text.splitlines()]
    test.assertEqual(protocol(run.stdout), protocol(base.stdout), run.stderr)
    test.assertEqual(re.findall(r"(?m)^KEEP .*", run.stderr), re.findall(r"(?m)^KEEP .*", base.stderr))
    old, now = bgen_counters(test, base), bgen_counters(test, run)
    for key in ("sync0", "sync1", "evsync", "evrec", "ordinary_create", "ordinary_destroy"):
        test.assertEqual(now[key], old[key], run.stderr)
    if level != "2":
        test.assertEqual(now, old, run.stderr)
    else:
        test.assertEqual(now["create"], now["destroy"], run.stderr)
        test.assertEqual(now["live"], 0, run.stderr)
    return now


def check_bgen_summary(test, run, expected, gpu=None):
    line = _profile_line(test, run, "[herd-bgen-prof]")
    fields = _fields(line)
    for key, value in expected.items():
        test.assertEqual(fields.get(key), str(value), line)
    if "offered" in expected:
        if expected["offered"]:
            test.assertAlmostEqual(float(fields["acc_pct"]), 100 * expected["accepted"] / expected["offered"], delta=0.05)
        else:
            test.assertEqual(fields["acc_pct"], "n/a", line)
    host = re.search(r"host_us\(wait_st1=([\d.]+) emit_keep=([\d.]+) wait_dr=([\d.]+)"
                     r" st0_enq=([\d.]+) beat=([\d.]+)\)", line)
    test.assertIsNotNone(host, line)
    if gpu is None:
        test.assertNotIn("gpu_us(", line)
        return
    # The GPU summary must agree with the mock runtime's successful observations;
    # samples must enclose real work, not just two events on any convenient card.
    timing = r"(n/a|[\d.]+)"
    suffix = re.search(rf"gpu_us\(st1={timing}/n=(\d+) dr={timing}/n=(\d+)"
                       rf" st0={timing}/n=(\d+) ok=([01])\)", line)
    test.assertIsNotNone(suffix, line)
    ready, draft_owner, healthy = gpu
    test.assertEqual(int(suffix[7]), healthy, line)
    for i, (stage, owner) in enumerate((("1", 1), ("d", draft_owner), ("0", 0))):
        observations = re.findall(rf"(?m)^PROFILE_SAMPLE {stage} (\d) (\d+)$", run.stderr)
        test.assertEqual(int(suffix[2 * i + 2]), len(observations), line)
        if observations:
            test.assertTrue(ready, run.stderr)
            test.assertEqual({int(d) for d, _ in observations}, {owner}, run.stderr)
            test.assertAlmostEqual(float(suffix[2 * i + 1]),
                                   sum(int(t) for _, t in observations) / len(observations), delta=0.05)
        else:
            test.assertEqual(suffix[2 * i + 1], "n/a", line)
            if ready and healthy:
                test.fail(f"Missing device timing for stage {stage}: {line}")


def check_bgen_trace(test, run):
    lines = [line for line in run.stderr.splitlines() if line.startswith("[herd-bgen-trace]")]
    marks = ("prime_submitted", "stage1_submitted", "stage1_completed", "stdout_flushed", "final_drain_completed")
    for mark in marks:
        test.assertTrue(any(re.search(rf"\b{mark}\b", line) for line in lines), run.stderr)
    test.assertIn("final_drain_completed", lines[-1], run.stderr)
    test.assertNotIn("[herd-bgen-prof]", run.stderr)


PACKED_COMPLETION_WITNESS = r'''
#include <algorithm>
#include <array>
#include <chrono>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <type_traits>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <utility>
#include <vector>

constexpr int poison = 8888;
using cudaError_t = int;
constexpr auto cudaSuccess = 0, mock_error = 51;
constexpr int cudaMemcpyDeviceToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaEventDisableTiming = 2;
constexpr unsigned cudaStreamNonBlocking = 1;

struct Stream {
    explicit Stream(int d) : device(d) {}
    int device;
    int syncs = 0;
    size_t done = 0;
    std::vector<std::function<void()>> jobs;
    void finish(size_t fence) {
        while (done < fence) jobs[done++]();
    }
};
using cudaStream_t = Stream*;
struct Event { Stream* stream = nullptr; size_t fence = 0; std::string_view kind; };
using cudaEvent_t = Event*;

static std::string_view mode, draft_kind;
static bool failed = false;
static bool prime_short() { return mode.substr(0, 11) == "prime-short"; }
static bool final_short() { return mode.substr(0, 6) == "final-"; }
static int device = 0, records = 0, waits = 0;
static bool inject(std::string_view boundary) {
    if (failed || boundary.empty() || mode != boundary) return false;
    failed = true;
    std::fprintf(stderr, "INJECT %.*s\n", int(boundary.size()), boundary.data());
    return true;
}
static void require(bool condition, const char* message) {
    if (!condition) throw std::logic_error(message);
}
@PROFILE_CUDA@
static int cudaSetDevice(int d) { ++profile_cuda.device_ops; device = d; return cudaSuccess; }
static int cudaGetDevice(int* d) { ++profile_cuda.device_ops; *d = device; return cudaSuccess; }
static int cudaGetLastError() { ++profile_cuda.device_ops; return cudaSuccess; }
static const char* cudaGetErrorString(cudaError_t) { return "mock CUDA completion error"; }
static int cudaEventCreateWithFlags(Event** e, unsigned flags) {
    if (flags == cudaEventDefault) return cudaEventCreate(e);
    ++profile_cuda.ordinary_creates;
    *e = new Event;
    return cudaSuccess;
}
static int cudaEventDestroy(Event* e) {
    if (profile_cuda.timing(e)) return profile_cuda.destroy(e);
    ++profile_cuda.ordinary_destroys;
    delete e;
    return cudaSuccess;
}
static int cudaEventRecord(Event* e, Stream* st) {
    if (profile_cuda.timing(e)) return profile_cuda.record(e, st, st->device);
    ++profile_cuda.ordinary_records;
    ++records;
    require(device == 1 && st->device == 1 && !draft_kind.empty(), "record without a queued draft");
    if (inject(std::string(draft_kind) + "-record")) return mock_error;
    *e = {st, st->jobs.size(), draft_kind};
    return cudaSuccess;
}
static int cudaEventSynchronize(Event* e) {
    require(!profile_cuda.timing(e), "explicitly waited on a profiling marker");
    ++profile_cuda.event_sync;
    ++waits;
    require(device == 1, "draft wait on the wrong device");
    if (!e->stream || inject(std::string(e->kind) + "-wait")) return mock_error;
    e->stream->finish(e->fence);
    return cudaSuccess;
}
static int cudaStreamCreateWithFlags(Stream** st, unsigned) {
    *st = new Stream(device);
    return cudaSuccess;
}
static int cudaStreamDestroy(Stream* st) {
    delete st;
    return cudaSuccess;
}
static int cudaStreamWaitEvent(Stream* st, Event* e, unsigned) {
    require(device == st->device, "stream wait event on the wrong device");
    if (e && e->stream) e->stream->finish(e->fence);
    return cudaSuccess;
}
static int cudaStreamSynchronize(Stream* st) {
    require(device == st->device, "stream wait on the wrong device");
    ++profile_cuda.stream_sync[st->device];
    const int n = ++st->syncs;
    std::string_view boundary;
    if (prime_short()) {
        boundary = st->device == 0 ? "prime-short-close0" : n == 1 ? "prime-short-verify" : "prime-short-close1";
    } else if (final_short()) {
        if (st->device == 0) boundary = "final-close0";
        else if (n == 2) boundary = "final-verify";
        else if (n == 3) boundary = "final-close1";
    } else if (st->device == 1 && n == 2) {
        boundary = "steady-verify1";
    }
    if (inject(boundary)) return mock_error;
    st->finish(st->jobs.size());
    return cudaSuccess;
}
static int cudaMemcpyAsync(void* dst, const void* src, size_t bytes, int kind, Stream* st) {
    require(device == st->device, "copy submitted on the wrong device");
    if (kind == cudaMemcpyDeviceToHost && inject("single-pick-copy")) return mock_error;
    st->jobs.emplace_back([=] { std::memmove(dst, src, bytes); });
    return cudaSuccess;
}

@PROFILE_INCLUDE@

namespace strata::poly {
    struct Likeliest { int32_t token = poison; };
    struct Image { int64_t at, n; };
    struct Seq {
        int64_t pos = 20, ahead_pos = -1;
        int32_t ahead_tok = -1;
        float* state = nullptr;
        std::vector<Image> images;
        std::array<float, 12> hn{};
    };
    struct Engine {
        explicit Engine(Stream& stream) : st_(&stream), stream(stream) { hn_ = seqs_[0].hn.data(); }
        virtual ~Engine() = default;
        void* st_;
        Stream& stream;
        std::unique_ptr<Engine> next_;
        struct { int window = 2, max_context = 256; } opt_;
        struct { int tokens = 0; } stats_;
        std::array<Seq, 9> seqs_{};
        std::vector<Image> images_;
        bool draft_ = false, recorded_ = false;
        int bound_ = 0, rec_n_ = 0, rows_ = 8, wlogits_rows_ = 8, n_used_ = 8, n_embd_ = 4, n_vocab_ = 10000, win_ = 0;
        int64_t pos_ = 20, ahead_pos_ = -1;
        int32_t ahead_tok_ = -1;
        float* hn_ = nullptr;
        float *step_snap_ = nullptr, *state_ = nullptr, *logits_ = nullptr;
        std::array<Likeliest, 10> on_device{}, pinned{};
        Likeliest* d_picks_ = on_device.data();
        Likeliest* h_picks_ = pinned.data();
        bool batch_heads() const { return true; }
        bool rows_snaps() const { return true; }
        int card_rows() const { return 64; }
        int sequences() const { return int(seqs_.size()); }
        int draft_rows() const { return n_vocab_; }
        int draft_h_floats() const { return 4; }
        int max_context() const { return opt_.max_context; }
        const Image* image_at(int64_t) const { return nullptr; }
        float embed_scale() const { return 1; }
        bool input(int32_t, int64_t, float*) const { return true; }
        void embed(int32_t, float* dst) const {
            if (dst) std::memset(dst, 0, size_t(n_embd_) * sizeof(float));
        }
        void end_read() {}
        void cover(int64_t) {}
        void hold(int s) {
            require(device == stream.device, "held sequence on wrong device");
            seqs_[bound_].pos = pos_;
            seqs_[bound_].ahead_pos = ahead_pos_;
            seqs_[bound_].ahead_tok = ahead_tok_;
            seqs_[bound_].images = images_;
            bound_ = s;
            pos_ = seqs_[s].pos;
            ahead_pos_ = seqs_[s].ahead_pos;
            ahead_tok_ = seqs_[s].ahead_tok;
            images_ = seqs_[s].images;
            hn_ = seqs_[s].hn.data();
        }
        float* seq_state(int s, const float*) { return seqs_[s].hn.data(); }
        void on_keep(int64_t pos, int kept) {
            require(device == stream.device && pos == pos_, "kept a different sequence position");
            std::fprintf(stderr, "KEEP %d %d %lld %d\n", device, bound_, static_cast<long long>(pos), kept);
        }
        void on_after_keep(int64_t) {}
        void on_keep_truncate(int64_t, int, int) {}
        float draft_token;
        void draft_step(int32_t tok, int) {
            require(mode == "single-pick-copy", "unexpected unfused draft");
            draft_token = float(tok + 1);
            logits_ = &draft_token;
        }
        void draft_rows(const int32_t*, int, int) {}
    };
    struct Qwen4 : Engine {
        using Engine::Engine;
        void* df2_ = nullptr;
        bool basinkv_on() const { return false; }
    };
    void likeliest(const float* logits, int, Likeliest* dst, void*) {
        // Supply a valid device result; only its copy to the pinned slot fails.
        dst->token = int32_t(*logits);
    }
}
using strata::poly::Engine;
using strata::poly::Qwen4;
using strata::poly::Likeliest;

struct SeqPosRef {
    Engine* e;
    int s;
    int64_t& ref;
    operator int64_t() const noexcept { return ref; }
    int64_t& operator+=(int64_t kept) {
        require(device == e->stream.device, "fast_keep committed sequence on wrong device");
        std::fprintf(stderr, "KEEP %d %d %lld %lld\n", device, s,
                     static_cast<long long>(ref), static_cast<long long>(kept));
        ref += kept;
        return ref;
    }
};
static inline SeqPosRef seq_pos_ref(Engine* e, int s) noexcept {
    return {e, s, (s == e->bound_) ? e->pos_ : e->seqs_[size_t(s)].pos};
}
static inline int64_t& seq_ahead_pos_ref(Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->ahead_pos_ : e->seqs_[size_t(s)].ahead_pos;
}
static inline int32_t& seq_ahead_tok_ref(Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->ahead_tok_ : e->seqs_[size_t(s)].ahead_tok;
}
static inline float* seq_state_ptr(Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->state_ : e->seqs_[size_t(s)].state;
}
static inline const std::vector<strata::poly::Image>& seq_images_ref(const Engine* e, int s) noexcept {
    return (s == e->bound_) ? e->images_ : e->seqs_[size_t(s)].images;
}
static inline const strata::poly::Image* seq_image_at(const Engine* e, int s, int64_t row) noexcept {
    for (const auto& im : seq_images_ref(e, s)) {
        if (row >= im.at && row < im.at + im.n) return &im;
    }
    return nullptr;
}

struct SymSlotLayout {
    bool active = true, stop = false;
    int produced = 1, max_new = 5;
    int32_t next = 0;
    std::vector<int32_t> held;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
};
struct PackedRow0Preload {
    bool valid = false;
    int m = 0;
    size_t e_row = 0;
    float* buf = nullptr;
    int32_t toks[4]{};
    int64_t pos[4]{};
};
static int sym_tiktok_burst() { return final_short() ? 1 : 2; }
static bool musa_batch_mtp_enabled() { return true; }
static bool sym_ep2_is_ready() { return false; }
static bool sym_pp_can_take_pair(Engine*, int) { return true; }
static std::mutex& sym_batch_mtp_mu() { static std::mutex mu; return mu; }
static std::set<Engine*> sym_batch_mtp_map() { return {}; }
static Engine* root;
static std::vector<int> expected_seqs;
static int preparations;
extern "C" __attribute__((weak)) void herd_q4_hot_tail_prepare_batch(Engine* first, const int* seqs, int n) noexcept {
    require(first == root && ++preparations == 1, "expected one preparation starting on GPU0");
    require(n == int(expected_seqs.size()) && seqs && std::equal(expected_seqs.begin(), expected_seqs.end(), seqs),
            "prepared inactive slots or omitted a live sequence");
}
static void* imma_lookup_decode_scratch(Engine*, size_t*) { return nullptr; }
static size_t imma_work_scratch_bytes(size_t n) { return n; }
static bool likeliest_rows_musa(const float*, int, int, Likeliest*, void*, size_t, void*) { return false; }

namespace gm {
    static Likeliest dr_d[4], dr_h[4];
    bool sym_pp_draft_picks_buf(void** d, void** h, int* cap) {
        *d = dr_d;
        *h = dr_h;
        *cap = 4;
        return true;
    }
}
static void queue_pick(Stream& st, Likeliest* dst, int32_t token) {
    dst->token = poison;
    st.jobs.emplace_back([=] { dst->token = token; });
}
static bool mixed_profile() { return mode == "profile-mixed8"; }
static int32_t draft_pick(int seq, int32_t token) {
    return mixed_profile() && (seq % 2 == 0) ? -1 : token + 1;
}
struct PackedTelemetry { std::atomic<uint64_t> graph_hit[2]{}; };
static PackedTelemetry& sym_pp_tel() { static PackedTelemetry telemetry; return telemetry; }
static bool sym_pp_draft_batch_fused_argmax(Qwen4* e, const int* seqs, const int32_t* tokens,
                                           int m, Likeliest*, Likeliest* dst, int, bool, const int*) {
    if (seqs[0] > 2) return false;
    draft_kind = "drbt";
    profile_cuda.submit(1, 'd');
    for (int k = 0; k < m; ++k) queue_pick(e->stream, dst + k, draft_pick(seqs[k], tokens[k]));
    return true;
}
static bool sym_pp_draft_step_fused_argmax(Qwen4* e, int32_t tok, int, Likeliest*, Likeliest* dst,
                                           int, int, int, bool) {
    draft_kind = "single";
    if (mode == "single-pick-copy") return false;
    profile_cuda.submit(1, 'd');
    queue_pick(e->stream, dst, draft_pick(e->bound_, tok));
    return true;
}
static bool sym_pp_draft_rows_batch(Qwen4*, const int*, const int32_t*, int, bool) { return true; }
static bool sym_pp_packed_mtp_stage0(Engine*, const int* seqs, const int32_t* const* toks,
                                     const int* wlens, float* const*, int m, int, int,
                                     const PackedRow0Preload*) {
    require(preparations == 1, "verification started before PP preparation");
    cudaSetDevice(0);
    if (prime_short() && seqs[0] == 3) return false;
    profile_cuda.submit(0, '0');
    for (int k = 0; k < m; ++k) {
        std::fprintf(stderr, "STAGE0 %d %d %d %d\n", seqs[k], wlens[k], toks[k][0], wlens[k] == 2 ? toks[k][1] : -1);
    }
    return true;
}
static bool sym_pp_packed_mtp_stage1(Engine* e, const int* seqs, const int32_t* const* toks,
                                     const int* wlens, float* const*, int m, int) {
    cudaSetDevice(1);
    std::fprintf(stderr, "VERIFY %d\n", seqs[0]);
    const bool prime = seqs[0] == 1;
    if (inject(prime ? "prime-reject" : "steady-reject")) return false;
    if (inject(prime ? "prime-throw" : "steady-throw")) throw std::runtime_error("stage1 submit");
    profile_cuda.submit(1, '1');
    if (seqs[0] != 1) ++sym_pp_tel().graph_hit[1];
    int off = 0;
    for (int k = 0; k < m; ++k) {
        const int miss = mixed_profile() && seqs[k] % 4 == 3 ? 1 : 0;
        for (int r = 0; r < wlens[k]; ++r) queue_pick(e->stream, e->h_picks_ + off++, toks[k][0] + r + 1 + miss);
    }
    return true;
}

static bool packed(Engine& e0, void* session, SymSlotLayout* slots, const std::vector<int>& active_b,
                   bool (*is_eos_fn)(const void*, int32_t)) noexcept @CONTROLLER@

int main(int argc, char** argv) {
    const rlimit no_core{0, 0};
    if (argc != 2 || setrlimit(RLIMIT_CORE, &no_core) != 0) return 2;
    mode = argv[1];
    Stream st0(0), st1(1);
    Engine e0(st0);
    e0.next_ = std::make_unique<Qwen4>(st1);
    auto& e1 = *e0.next_;
    e1.draft_ = true;
    const int n = mixed_profile() ? 8 : 4;
    if (n == 8) e1.wlogits_rows_ = 10;
    SymSlotLayout slots[8];
    std::vector<int> active;
    for (int b = 0; b < n; ++b) {
        active.push_back(b);
        slots[b].next = 100 * (b + 1);
        if (final_short() && b >= 2) slots[b].max_new = 3;
        if (mixed_profile()) slots[b].max_new = 100;
        if (mode == "profile-zero") slots[b].max_new = 2;
    }
    // Noncontiguous slots make a synthetic sequence list 1..N observably wrong.
    if (mode == "sparse" || mode == "sparse-invalid") {
        active = {0, 2, 4, 7};
        for (int b : active) slots[b].next = 100 * (b + 1);
        if (mode == "sparse-invalid") ++e1.seqs_[8].pos;
    }
    root = &e0;
    for (int b : active) expected_seqs.push_back(b + 1);
    const int caller_device = mode == "healthy" ? 0 : 1;
    device = caller_device;
    const bool ok = packed(e0, nullptr, slots, active, [](const void*, int32_t) { return false; });
    require(device == caller_device, "burst did not restore the caller device");
    if (mode == "sparse-invalid") {
        require(!ok && preparations == 0, "invalid last slot prepared a partial batch");
        return 0;
    }
    require(preparations == 1, "missing preparation of live slots");
    profile_cuda.print();
    std::fprintf(stderr, "RETURN %d\n", int(ok));
    if (mode == "healthy") {
        require(ok && device == 0 && e0.bound_ == 0 && e1.bound_ == 0, "healthy burst left wrong host state");
        require(waits <= 4 && records <= 4 && st1.syncs <= 5 && st0.syncs <= 1, "extra synchronization in healthy burst");
        for (int s = 1; s <= 4; ++s) {
            require(e0.seqs_[s].pos == 24 && e1.seqs_[s].pos == 24 && slots[s - 1].produced == 5,
                    "healthy burst did not commit equally on both cards");
        }
    }
    return ok ? 0 : 1;
}
'''


class TestWaveM3O13bPackedTikTok(unittest.TestCase):

    def _assert_parity_with_oracle(self, cfg: SimConfig, res: SimResult) -> None:
        self.assertEqual(res.active_dev_end, 0, f"{cfg.name}: active_dev not restored")
        self.assertFalse(res.c0.rows_of_active, f"{cfg.name}: GPU0 rows_of_ leaked")
        self.assertFalse(res.c1.rows_of_active, f"{cfg.name}: GPU1 rows_of_ leaked")
        self.assertTrue(res.c0.recorded and res.c1.recorded, f"{cfg.name}: recorded_ not restored")
        self.assertEqual((res.c0.bound, res.c1.bound), (0, 0), f"{cfg.name}: bound_ not restored")

        if res.mode == "RING_FALLBACK":
            return
        if res.mode == "ERROR_FALLBACK":
            # Verify no slot drifted between GPU0 and GPU1 on prime stage1 failure
            if cfg.fail_stage1_on_call == 1:
                for sl in res.slots:
                    s = sl.seq
                    self.assertEqual(res.c0.pos[s], res.c1.pos[s])
            return

        self.assertEqual(res.prepare_batch_called, (True, True), f"{cfg.name}: prepare_batch missing")
        counts = {sl.b: len(sl.emitted) for sl in res.slots}
        o0, o1, o_slots = _run_serial_oracle_to_counts(cfg, counts)
        for sl, osl in zip(res.slots, o_slots):
            s = sl.seq
            self.assertEqual(
                sl.emitted, osl.emitted,
                f"{cfg.name} slot b={sl.b}: token mismatch packed={sl.emitted} vs oracle={osl.emitted}",
            )
            self.assertEqual(res.c0.pos[s], res.c1.pos[s], f"{cfg.name} slot b={sl.b}: GPU0/GPU1 pos drift")
            self.assertEqual(res.c0.pos[s], o0.pos[s], f"{cfg.name} slot b={sl.b}: pos mismatch vs oracle")
            self.assertEqual(res.c0.gdn[s], o0.gdn[s], f"{cfg.name} slot b={sl.b}: GPU0 GDN state mismatch")
            self.assertEqual(res.c1.gdn[s], o1.gdn[s], f"{cfg.name} slot b={sl.b}: GPU1 GDN state mismatch")
            self.assertEqual(res.c1.hn[s][0], o1.hn[s][0], f"{cfg.name} slot b={sl.b}: GPU1 hn_[0] hc_dim mismatch")
            self.assertEqual(res.c0.kv[s], o0.kv[s], f"{cfg.name} slot b={sl.b}: GPU0 KV mismatch")
            self.assertEqual(res.c1.kv[s], o1.kv[s], f"{cfg.name} slot b={sl.b}: GPU1 KV mismatch")

    def test_part_a_cct_26_scenarios_exact_oracle_parity(self) -> None:
        self.assertGreaterEqual(len(CCT_TABLE), 24)
        for cfg in CCT_TABLE:
            with self.subTest(case=cfg.name):
                res = DualGpuPackedMtpSim(cfg).run()
                self.assertEqual(
                    res.mode, cfg.expect_mode,
                    f"{cfg.name}: expected mode {cfg.expect_mode}, got {res.mode}",
                )
                self._assert_parity_with_oracle(cfg, res)

    def test_part_b_adversarial_counterexamples_8_faults_caught(self) -> None:
        counterexamples = [
            ("CE1_skip_hn_copy", SimConfig("ce1", n_slots=4, burst=3, draft_policy="mixed", fault_mode="SKIP_HN_COPY")),
            ("CE2_wrong_hn_stride_n_embd", SimConfig("ce2", n_slots=4, burst=3, draft_policy="mixed", fault_mode="WRONG_HN_STRIDE")),
            ("CE3_hn_missing_plus_dh", SimConfig("ce3", n_slots=4, burst=3, draft_policy="all_accept", fault_mode="HN_MISSING_PLUS_DH")),
            ("CE4_snap_put_on_j1", SimConfig("ce4", n_slots=4, burst=3, draft_policy="all_reject", fault_mode="SNAP_ON_J1")),
            ("CE5_wkey_drop_wlen_alias", SimConfig("ce5", n_slots=4, burst=5, draft_policy="flip_wlen", initial_pos_map={0: 4, 1: 4, 2: 4, 3: 4}, fault_mode="WKEY_DROP_WLEN")),
            ("CE6_draft_unchunked_at_slot_collision", SimConfig("ce6", n_slots=6, burst=2, draft_policy="mixed", fault_mode="DRAFT_NO_CHUNK")),
            ("CE7_skip_prepare_batch_saw4_stale", SimConfig("ce7", n_slots=6, burst=2, initial_hot_tail="HOT_AHEAD", fault_mode="SKIP_PREPARE_BATCH")),
            ("CE8_skip_drain_on_eos_pos_drift", SimConfig("ce8", n_slots=8, burst=4, eos_map={1: 7}, fault_mode="SKIP_DRAIN_ON_EOS")),
        ]
        for name, cfg in counterexamples:
            with self.subTest(counterexample=name):
                caught = False
                try:
                    res = DualGpuPackedMtpSim(cfg).run()
                    self._assert_parity_with_oracle(cfg, res)
                except (HardwareHazardError, AssertionError):
                    caught = True
                self.assertTrue(caught, f"Adversarial counterexample {name} escaped detection!")

    def test_part_c_meta_qa_2_goldens_0_fp_and_17_mutants_100pct_killed(self) -> None:
        for style_name, golden_src in (("GOLDEN_STYLE_A", GOLDEN_STYLE_A), ("GOLDEN_STYLE_B", GOLDEN_STYLE_B)):
            errs = audit_seams_source(golden_src)
            flat = {k: v for k, v in errs.items() if v}
            self.assertEqual(flat, {}, f"False positive on {style_name}: {flat}")

        mutants = build_mutants()
        self.assertGreaterEqual(len(mutants), 14)
        for mname, expected_rule, msrc in mutants:
            with self.subTest(mutant=mname):
                errs = audit_seams_source(msrc)
                self.assertTrue(
                    bool(errs[expected_rule]),
                    f"Mutant {mname} escaped expected rule {expected_rule}! All errs={errs}",
                )

    def test_part_d_real_repo_seams_cpp_o13b_source_contract(self) -> None:
        self.assertTrue(SEAMS_CPP.exists(), f"Missing {SEAMS_CPP}")
        raw = SEAMS_CPP.read_text(encoding="utf-8", errors="replace")
        errs = audit_seams_source(raw)
        failing = {k: v for k, v in errs.items() if v}
        if failing:
            lines = [f"Real-repo O-13b contract audit RED ({len(failing)}/7 rules failed):"]
            for k in sorted(failing):
                for msg in failing[k]:
                    lines.append(f"  - [{k}] {msg}")
            self.fail("\n".join(lines))


    def test_packed_completion_errors_never_consume_pending_picks(self) -> None:
        source = strip_comments(SEAMS_CPP.read_text(encoding="utf-8"))
        body = extract_function_body(source, "musa_sym_pp_bgen_mtp_packed_tiktok")
        self.assertIsNotNone(body, "Packed controller missing")
        program = PACKED_COMPLETION_WITNESS.replace("@CONTROLLER@", body)
        with tempfile.TemporaryDirectory() as work:
            exe = bgen_witness(self, work, "packed-completion", program)
            for mode in ("sparse", "sparse-invalid"):
                with self.subTest(preparation=mode):
                    run = run_bgen_witness(exe, mode)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    staged = {int(s) for s in re.findall(r"(?m)^STAGE0 (\d+) ", run.stderr)}
                    self.assertEqual(staged, {1, 3, 5, 8} if mode == "sparse" else set(), run.stderr)
            # A row gives the ordered verification groups that may have committed
            # before the injected error. Each accepted draft adds one token.
            matrix = (
                ("healthy", (0, 1, 0, 1), {0: 5, 1: 5}),
                ("drbt-record", (), {}),
                ("drbt-wait", (), {}),
                ("single-record", (), {}),
                ("single-wait", (), {}),
                ("single-pick-copy", (), {}),
                ("prime-reject", (), {}),
                ("prime-throw", (), {}),
                # In the steady hand-off only GPU1 has kept group 0. GPU0's
                # queued keep and BT/BDONE flush must not run after rejection.
                ("steady-reject", (), {}),
                ("steady-throw", (), {}),
                ("prime-short-verify", (), {}),
                ("prime-short-close1", (0,), {}),
                ("prime-short-close0", (0,), {}),
                ("steady-verify1", (0,), {}),
                ("final-verify", (0,), {}),
                ("final-close1", (0, 1), {1: 3}),
                ("final-close0", (0, 1), {1: 3}),
            )
            for mode, groups, terminal in matrix:
                with self.subTest(failure_mode=mode):
                    run = run_bgen_witness(exe, mode)
                    witness = f"{mode} rc={run.returncode}\nstdout:\n{run.stdout}\nstderr:\n{run.stderr}"
                    counts = [0, 0]
                    output = []
                    keeps = []
                    for group in groups:
                        step = counts[group]
                        counts[group] += 1
                        bs = (2 * group, 2 * group + 1)
                        for b in bs:
                            first = 100 * (b + 1) + 2 * step + 1
                            output.extend((("BT", str(b), str(first)), ("BT", str(b), str(first + 1))))
                            if terminal.get(group) == 1 + 2 * counts[group]:
                                output.append(("BDONE", str(b), str(terminal[group]), "length"))
                        keeps.extend((d, b + 1, 20 + 2 * step, 2) for d in (1, 0) for b in bs)
                    if mode in ("steady-reject", "steady-throw"):
                        keeps.extend((1, s, 20, 2) for s in (1, 2))
                    if mode == "healthy":
                        self.assertEqual(run.returncode, 0, witness)
                        self.assertIn("RETURN 1", run.stderr, witness)
                    else:
                        before, sep, after = run.stderr.partition(f"INJECT {mode}\n")
                        self.assertTrue(sep, witness)
                        self.assertEqual(run.returncode, -signal.SIGABRT, witness)
                        self.assertRegex(after, r"(?i)packed[^\n]*(?:draft|event|stream|verify|drain|commit|CUDA|stage1|copy|exception)")
                        if mode.endswith(("-reject", "-throw")):
                            self.assertIn("VERIFY 1" if mode.startswith("prime-") else "VERIFY 3", before, witness)
                        self.assertNotRegex(after, r"(?m)^(?:RETURN|KEEP|VERIFY|STAGE0) ", witness)
                        if mode.startswith(("drbt-", "single-")):
                            self.assertNotIn("STAGE0 ", before, witness)
                    actual = [tuple(x.split()[:4] if x.startswith("BDONE ") else x.split())
                              for x in run.stdout.splitlines() if x.startswith(("BT ", "BDONE "))]
                    self.assertEqual(actual, output, witness)
                    self.assertEqual([tuple(map(int, x.split()[1:])) for x in run.stderr.splitlines()
                                      if x.startswith("KEEP ")], keeps, witness)
                    self.assertNotRegex(run.stderr, r"(?m)^STAGE0 .* 8888(?: |$)", witness)

    def test_packed_profiler_measures_committed_windows_without_new_waits(self) -> None:
        source = strip_comments(SEAMS_CPP.read_text(encoding="utf-8"))
        body = extract_function_body(source, "musa_sym_pp_bgen_mtp_packed_tiktok")
        self.assertIsNotNone(body, "Packed controller missing")
        program = PACKED_COMPLETION_WITNESS.replace("@CONTROLLER@", body)
        # Two groups alternate. In the B8 arm each group verifies [2,1,2,1];
        # only its first slot accepts. The second group cannot use DRBT.
        expected = {
            "healthy": dict(slots=4, beats=4, timed_beats=3, offered=8, accepted=8, wlen="0/8/0", drwb=4, drbt=2, fb_dr=4),
            "profile-mixed8": dict(slots=8, beats=4, timed_beats=3, offered=8, accepted=4, wlen="8/8/0", drwb=4, drbt=2, fb_dr=8),
            "profile-zero": dict(slots=4, beats=2, timed_beats=1, offered=0, accepted=0, wlen="4/0/0", drwb=0, drbt=0, fb_dr=0),
            "prime-short-healthy": dict(slots=4, beats=1, timed_beats=0, offered=2, accepted=2, wlen="0/2/0", drwb=1, drbt=1, fb_dr=2),
        }
        cases = (
            ("healthy", "", None, None), ("healthy", "3", None, None),
            ("healthy", "10", "11", None), ("healthy", None, "1", None),
            ("healthy", "1", None, None), ("healthy", "2", None, None),
            ("profile-mixed8", "1", None, None), ("profile-mixed8", "2", None, None),
            ("profile-mixed8", "2", None, "not-ready"),
            ("profile-mixed8", "2", None, "elapsed"),
            ("profile-mixed8", "2", None, "create"),
            ("profile-mixed8", "2", None, "record"),
            ("profile-zero", "1", None, None), ("prime-short-healthy", "1", None, None),
        )
        with tempfile.TemporaryDirectory() as work:
            exe = bgen_witness(self, work, "packed-profile", program)
            baseline = {name: run_bgen_witness(exe, name) for name in expected}
            for run in baseline.values():
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertNotIn("[herd-bgen-", run.stderr)
                self.assertEqual(bgen_counters(self, run)["create"], 0, run.stderr)
            for name, level, trace, fault in cases:
                with self.subTest(case=name, prof=level, trace=trace, timing_fault=fault):
                    run = run_bgen_witness(exe, name, level, trace, fault)
                    now = check_bgen_unchanged(self, baseline[name], run, level)
                    if level in ("1", "2"):
                        gpu = (fault != "not-ready", 1, int(fault in (None, "not-ready"))) if level == "2" else None
                        check_bgen_summary(self, run, dict(mode="packed", valid=1, drw2=0, **expected[name]), gpu)
                    else:
                        self.assertNotIn("[herd-bgen-prof]", run.stderr)
                    if trace == "1":
                        check_bgen_trace(self, run)
                    else:
                        self.assertNotIn("[herd-bgen-trace]", run.stderr)
                    if fault == "not-ready":
                        self.assertGreater(now["notready"], 0, run.stderr)
                        self.assertEqual(now["elapsed"], 0, run.stderr)
                    elif fault:
                        self.assertEqual(now["injected"], 1, run.stderr)
            fault = run_bgen_witness(exe, "steady-verify1", "2", "1")
            self.assertEqual(fault.returncode, -signal.SIGABRT, fault.stderr)
            before, separator, after = fault.stderr.partition("INJECT steady-verify1\n")
            self.assertTrue(separator, fault.stderr)
            self.assertIn("stage1_completed", before, fault.stderr)
            self.assertNotRegex(after, r"stage1_completed|\[herd-bgen-prof\]|(?m:^KEEP )", fault.stderr)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestWaveM3O13bPackedTikTok)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
