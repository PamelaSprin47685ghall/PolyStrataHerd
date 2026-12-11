#!/usr/bin/env python3
"""
Wave M10-R4 Adversarial TDD QA Suite:
Dual-GPU Hot-Tail Lifecycle TCO Immunity (`reset`, `load_state`) +
`musa_sym_pp_eval` / `musa_sym_pp_window` Single-Seq Prepare Guards.

Ordered Requirements (R1..R5):
  R1 (`seams_cuda.cpp::reset`):
     - `thread_local int` depth counter + RAII destructor guard covering ALL
       `original_reset(e)` calls (including the early-return `!extensions_active()`).
     - BEFORE `if (!extensions_active())`, when `is_top` (`depth == 0`) inside
       `#if defined(__MUSA_BUILD__)`, walk the entire PP chain via `->next_.get()`
       and call `q4_hot_tail_set_state(cur, cur->bound(), kHotTailSync)` for every
       card with `q4_hot_tail_has(cur)`.
  R2 (`seams_cuda.cpp::load_state`):
     - `thread_local int` depth counter + RAII destructor guard wrapping
       `original_load_state(e, src, pos)` (exception-safe against `std::logic_error`).
     - BEFORE `original_load_state(...)`, when `is_top` inside `#if defined(__MUSA_BUILD__)`,
       walk `->next_.get()` to snapshot EVERY `Qwen4*` card's `{q4, old_pos = q4->pos_,
       old_state = q4_hot_tail_get_state(q4, q4->bound())}` prior to upstream overwriting
       every card's `pos_`.
     - AFTER `original_load_state(...)`, when `is_top`, preserve/RAII-restore caller GPU
       device and switch dynamically per card (`cur_dev` updated or per-card `cudaGetDevice`),
       enforce strict `((crossed_block || was_cold_ahead) && pos > 0 && (pos & 63) != 0)`
       WITHOUT skipping `crossed_block` when `old_pos <= pos_block + 128`, restore every
       `!b.gdn && q4->runs(il)` layer on `snap.q4`, and unconditionally reset
       `q4_hot_tail_set_state(snap.q4, seq, kHotTailSync)` for every card.
  R3 (`grouped-moe/src/seams.cpp::musa_sym_pp_eval`):
     - Unconditionally (under weak-symbol null guard) call
       `herd_q4_hot_tail_prepare_single` on BOTH `e0` and `e1` BEFORE
       `sym_pp_launch_stage0(...)`, preventing Graph Capture (`recording_=true`)
       and Graph Replay from silently swallowing `kHotTailColdAhead`.
  R4 (`grouped-moe/src/seams.cpp::musa_sym_pp_window`):
     - Unconditionally (under weak-symbol null guard) call
       `herd_q4_hot_tail_prepare_single` on BOTH `e0` and `e1` BEFORE
       `sym_pp_window_stage0(...)`.
  R5 (Algorithm G Dual-GPU Behavioral Simulator + CCT Matrix + 7 Fatal Witnesses + Meta-QA):
     - High-fidelity dual-GPU simulator with strict hardware `current_device` enforcement,
       128-slot hot-tail ring, 64-row boundary archive, TCO=True/False,
       `extensions_active=True/False`, `LogicError` exception injection, and
       Graph Capture/Replay (`recording_=True`).
     - Compact table-driven CCT matrix covering error-prone 2^N requirement interactions.
     - 7 constructive fatal counterexample witnesses (W1..W7).
     - Closed-loop Meta-QA: 2 heterogeneous compliant C++ Goldens (0% FP) +
       28 targeted single-fault adversarial mutants killed on exact `rule_id` (0% FN).
"""

from __future__ import annotations

import pathlib
import re
import unittest
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CUDA_PATH = REPO_ROOT / "features" / "turboquant-kv" / "src" / "seams_cuda.cpp"
MOE_SEAMS_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

# ============================================================================
# Part 1: High-Fidelity Dual-GPU Hot-Tail Lifecycle Simulator (Algorithm G)
# ============================================================================

K_HOT_BLOCK = 64
K_HOT_SLOTS = 128

SYNC = 0
HOT_AHEAD = 1
COLD_AHEAD = 2

STATE_NAMES = {SYNC: "SYNC", HOT_AHEAD: "HOT_AHEAD", COLD_AHEAD: "COLD_AHEAD"}


class SimLogicError(Exception):
    """Mirrors upstream Engine::load_state std::logic_error on out-of-range pos."""


class WrongDeviceError(AssertionError):
    """Raised when a GPU kernel/memcpy is launched while cudaGetDevice != card.device."""


@dataclass(frozen=True)
class KvRow:
    """Distinguishes uninitialized zero garbage, hot FP16, and cold SAW4 archived rows."""
    tag: str       # "ZERO", "HOT", "COLD"
    req_id: int
    pos: int
    tok: int

    def matches_oracle(self, other: "KvRow") -> bool:
        return self.req_id == other.req_id and self.pos == other.pos and self.tok == other.tok and self.tag != "ZERO"


ZERO_ROW = KvRow("ZERO", -1, -1, -1)


@dataclass
class FaultInjection:
    """Single-fault toggles matching each predictable DevOps bug."""
    no_reset_chain_walk: bool = False
    reset_after_ext_guard: bool = False
    non_raii_reset_depth: bool = False
    no_reset_is_top: bool = False
    no_load_state_chain_walk: bool = False
    snapshot_after_original_load_state: bool = False
    non_raii_load_state_depth: bool = False
    no_load_state_is_top: bool = False
    stale_prev_dev_no_cur_dev: bool = False
    skip_crossed_block_within_128: bool = False
    drop_load_state_was_cold_ahead: bool = False
    sync_trapped_in_restore_if: bool = False
    eval_skip_prepare_single: bool = False
    eval_skip_e1_prepare_single: bool = False
    window_skip_prepare_single: bool = False
    window_skip_e1_prepare_single: bool = False


@dataclass
class CardSim:
    device: int
    n_seqs: int = 4
    n_qsa_layers: int = 5
    max_context: int = 4096
    bound: int = 0
    pos: int = 0
    recording: bool = False
    seq_pos: List[int] = field(default_factory=list)
    seq_state: List[int] = field(default_factory=list)
    # cold[seq][pos] -> KvRow; hot[seq][slot in 0..127] -> KvRow; oracle[seq][pos] -> KvRow
    cold: List[Dict[int, KvRow]] = field(default_factory=list)
    hot: List[List[KvRow]] = field(default_factory=list)
    oracle: List[Dict[int, KvRow]] = field(default_factory=list)
    restore_calls: int = 0
    load_state_restore_calls: int = 0
    flush_calls: int = 0
    reset_calls: int = 0

    def __post_init__(self) -> None:
        self.seq_pos = [0] * self.n_seqs
        self.seq_state = [SYNC] * self.n_seqs
        self.cold = [{} for _ in range(self.n_seqs)]
        self.hot = [[ZERO_ROW for _ in range(K_HOT_SLOTS)] for _ in range(self.n_seqs)]
        self.oracle = [{} for _ in range(self.n_seqs)]

    def hold(self, seq: int) -> None:
        self.seq_pos[self.bound] = self.pos
        self.bound = seq
        self.pos = self.seq_pos[seq]

    def resolve_pos(self, seq: int, pos: int) -> int:
        if pos >= 0:
            return pos
        if seq == self.bound:
            return self.pos
        return self.seq_pos[seq]


class DualGpuHotTailSim:
    """
    Exact dual-GPU (`e0` dev=0 -> `e1` dev=1) simulation of:
      - `seams_cuda.cpp::{reset, load_state, copy_seq, q4_hot_tail_prepare_single,
        q4_hot_tail_prepare_batch, q4attn}`
      - `saw4.hip::q4_prep_5in1_musa` (128-slot ring write + 64-row boundary archive)
      - `grouped-moe/src/seams.cpp::{musa_sym_pp_eval, musa_sym_pp_window}`
    """

    def __init__(
        self,
        *,
        tco: bool = True,
        extensions_active: bool = False,
        caller_dev: int = 0,
        faults: Optional[FaultInjection] = None,
    ) -> None:
        self.tco = tco
        self.extensions_active = extensions_active
        self.current_device = caller_dev
        self.faults = faults or FaultInjection()
        self.cards: Tuple[CardSim, CardSim] = (CardSim(device=0), CardSim(device=1))
        self._reset_depth = 0
        self._load_state_depth = 0
        self._copy_seq_depth = 0
        self.snaps: Dict[int, Tuple[int, List[Dict[int, KvRow]], List[Dict[int, KvRow]]]] = {}
        self.attention_corruptions: List[str] = []

    def _assert_dev(self, card: CardSim, op: str) -> None:
        if self.current_device != card.device:
            raise WrongDeviceError(
                f"{op} on card(dev={card.device}) while current_device={self.current_device}"
            )

    def _restore_hot_layer(self, card: CardSim, seq: int, end_pos: int) -> None:
        if end_pos <= 0 or (end_pos & (K_HOT_BLOCK - 1)) == 0:
            return
        self._assert_dev(card, "q4_restore_hot_tail_layer")
        r_start = end_pos & ~(K_HOT_BLOCK - 1)
        r_rows = end_pos - r_start
        for i in range(r_rows):
            p = r_start + i
            row = card.cold[seq].get(p, ZERO_ROW)
            card.hot[seq][p & (K_HOT_SLOTS - 1)] = (
                ZERO_ROW if row.tag == "ZERO" else KvRow("HOT", row.req_id, row.pos, row.tok)
            )
        card.restore_calls += 1

    def _flush_hot_layer(self, card: CardSim, seq: int, end_pos: int) -> None:
        if end_pos <= 0 or (end_pos & (K_HOT_BLOCK - 1)) == 0:
            return
        self._assert_dev(card, "q4_flush_hot_tail_layer")
        first = end_pos & ~(K_HOT_BLOCK - 1)
        rows = end_pos - first
        for i in range(rows):
            p = first + i
            h = card.hot[seq][p & (K_HOT_SLOTS - 1)]
            card.cold[seq][p] = ZERO_ROW if h.tag == "ZERO" else KvRow("COLD", h.req_id, h.pos, h.tok)
        card.flush_calls += 1

    def prepare_single(self, card: CardSim, seq: int, pos: int = -1) -> None:
        if card.seq_state[seq] == COLD_AHEAD:
            cur_pos = card.resolve_pos(seq, pos)
            if cur_pos > 0 and (cur_pos & (K_HOT_BLOCK - 1)) != 0:
                prev_dev = self.current_device
                try:
                    self.current_device = card.device
                    self._restore_hot_layer(card, seq, cur_pos)
                finally:
                    self.current_device = prev_dev
        card.seq_state[seq] = HOT_AHEAD

    def prepare_batch_seq(self, seq: int, pos: int = -1) -> None:
        for card in self.cards:
            if card.seq_state[seq] != COLD_AHEAD:
                cur_pos = card.resolve_pos(seq, pos)
                if cur_pos > 0 and (cur_pos & (K_HOT_BLOCK - 1)) != 0:
                    prev_dev = self.current_device
                    try:
                        self.current_device = card.device
                        self._flush_hot_layer(card, seq, cur_pos)
                    finally:
                        self.current_device = prev_dev
            card.seq_state[seq] = COLD_AHEAD

    def hold_both(self, seq: int) -> None:
        for c in self.cards:
            c.hold(seq)

    def prefill_cold(self, seq: int, n_tokens: int, req_id: int) -> None:
        """Models prefill writing directly to cold SAW4 without touching hot_tail."""
        self.hold_both(seq)
        for c in self.cards:
            start = c.pos
            for off in range(n_tokens):
                p = start + off
                row = KvRow("COLD", req_id, p, req_id * 10000 + p)
                c.cold[seq][p] = row
                c.oracle[seq][p] = row
            c.pos = start + n_tokens
            c.seq_pos[seq] = c.pos
            # Prefill leaves cold SAW4 ahead (when aligned or unaligned); hot_tail untouched!
            c.seq_state[seq] = COLD_AHEAD

    def save_mark(self, seq: int, mark_id: int) -> None:
        """Models Conversations::before / Engine::save_state -> q4_hot_tail_sync_all_layers."""
        self.hold_both(seq)
        for c in self.cards:
            prev_dev = self.current_device
            try:
                self.current_device = c.device
                if c.seq_state[seq] != COLD_AHEAD:
                    self._flush_hot_layer(c, seq, c.pos)
                else:
                    self._restore_hot_layer(c, seq, c.pos)
            finally:
                self.current_device = prev_dev
            c.seq_state[seq] = SYNC
        self.snaps[mark_id] = (
            self.cards[0].pos,
            [dict(c.cold[seq]) for c in self.cards],
            [dict(c.oracle[seq]) for c in self.cards],
        )

    def _original_reset(self, card_idx: int) -> None:
        c = self.cards[card_idx]
        c.pos = 0
        c.seq_pos[c.bound] = 0
        if card_idx + 1 < len(self.cards):
            if self.tco:
                self._original_reset(card_idx + 1)
            else:
                self.reset(card_idx + 1)

    def reset(self, card_idx: int = 0, *, inject_throw: bool = False) -> None:
        """Models seams_cuda.cpp::reset(Engine* e) hook."""
        is_top = True if self.faults.no_reset_is_top else (self._reset_depth == 0)

        def _do_hot_reset() -> None:
            if not is_top:
                return
            targets = [self.cards[card_idx]] if self.faults.no_reset_chain_walk else list(self.cards[card_idx:])
            for cur in targets:
                cur.seq_state[cur.bound] = SYNC
                cur.reset_calls += 1

        def _run_body() -> None:
            if not self.faults.reset_after_ext_guard:
                _do_hot_reset()
            if not self.extensions_active:
                if inject_throw:
                    raise SimLogicError("simulated reset failure")
                self._original_reset(card_idx)
                return
            if self.faults.reset_after_ext_guard:
                _do_hot_reset()
            if inject_throw:
                raise SimLogicError("simulated reset failure")
            self._original_reset(card_idx)

        if self.faults.non_raii_reset_depth:
            self._reset_depth += 1
            _run_body()
            self._reset_depth -= 1
        else:
            self._reset_depth += 1
            try:
                _run_body()
            finally:
                self._reset_depth -= 1

    def _original_load_state(self, card_idx: int, pos: int, mark_id: Optional[int]) -> None:
        c = self.cards[card_idx]
        if pos < 0 or pos > c.max_context:
            raise SimLogicError(f"load_state: pos {pos} outside [0, {c.max_context}]")
        if mark_id is not None:
            m_pos, m_colds, m_oracles = self.snaps[mark_id]
            assert m_pos == pos
            c.cold[c.bound] = dict(m_colds[card_idx])
            c.oracle[c.bound] = dict(m_oracles[card_idx])
        c.pos = pos
        c.seq_pos[c.bound] = pos
        if card_idx + 1 < len(self.cards):
            if self.tco:
                self._original_load_state(card_idx + 1, pos, mark_id)
            else:
                self.load_state(pos, mark_id, card_idx=card_idx + 1)

    def load_state(self, pos: int, mark_id: Optional[int] = None, *, card_idx: int = 0) -> None:
        """Models seams_cuda.cpp::load_state(Engine* e, src, pos) hook."""
        is_top = True if self.faults.no_load_state_is_top else (self._load_state_depth == 0)

        snaps: List[Tuple[CardSim, int, int]] = []
        if is_top and not self.faults.snapshot_after_original_load_state:
            targets = [self.cards[card_idx]] if self.faults.no_load_state_chain_walk else list(self.cards[card_idx:])
            for cur in targets:
                snaps.append((cur, cur.pos, cur.seq_state[cur.bound]))

        if self.faults.non_raii_load_state_depth:
            self._load_state_depth += 1
            self._original_load_state(card_idx, pos, mark_id)
            self._load_state_depth -= 1
        else:
            self._load_state_depth += 1
            try:
                self._original_load_state(card_idx, pos, mark_id)
            finally:
                self._load_state_depth -= 1

        if not is_top:
            return

        if self.faults.snapshot_after_original_load_state:
            targets = [self.cards[card_idx]] if self.faults.no_load_state_chain_walk else list(self.cards[card_idx:])
            for cur in targets:
                snaps.append((cur, cur.pos, cur.seq_state[cur.bound]))

        prev_dev = self.current_device
        cur_dev = prev_dev
        try:
            for q4, old_pos, old_state in snaps:
                crossed_block = (
                    pos < old_pos and pos > 0 and pos < (old_pos & ~(K_HOT_BLOCK - 1))
                )
                if crossed_block and self.faults.skip_crossed_block_within_128:
                    pos_block = pos & ~(K_HOT_BLOCK - 1)
                    if old_pos <= pos_block + K_HOT_SLOTS:
                        crossed_block = False
                was_cold_ahead = False if self.faults.drop_load_state_was_cold_ahead else (old_state == COLD_AHEAD)
                need_restore = (crossed_block or was_cold_ahead) and pos > 0 and (pos & (K_HOT_BLOCK - 1)) != 0
                if need_restore:
                    if self.faults.stale_prev_dev_no_cur_dev:
                        if prev_dev != q4.device:
                            self.current_device = q4.device
                    else:
                        if cur_dev != q4.device:
                            self.current_device = q4.device
                            cur_dev = q4.device
                    self._restore_hot_layer(q4, q4.bound, pos)
                    q4.load_state_restore_calls += 1
                    if self.faults.sync_trapped_in_restore_if:
                        q4.seq_state[q4.bound] = SYNC
                if not self.faults.sync_trapped_in_restore_if:
                    q4.seq_state[q4.bound] = SYNC
        finally:
            self.current_device = prev_dev

    def copy_seq(self, src: int, dst: int) -> None:
        """Models Wave M10-K fixed Engine::copy_seq (walks e->next_)."""
        if src == dst:
            return
        for c in self.cards:
            c.seq_pos[dst] = c.resolve_pos(src, -1)
            if c.bound == dst:
                c.pos = c.seq_pos[dst]
            c.cold[dst] = dict(c.cold[src])
            c.oracle[dst] = dict(c.oracle[src])
            src_st = c.seq_state[src]
            c.seq_state[dst] = src_st
            if src_st != COLD_AHEAD:
                c.hot[dst] = list(c.hot[src])

    def _run_q4attn_step(
        self,
        card: CardSim,
        seq: int,
        n_rows: int,
        req_id: int,
        *,
        mode: str,  # "eager", "graph_capture", "graph_replay"
    ) -> None:
        """
        Models `seams_cuda.cpp::q4attn` + `saw4.hip::q4_prep_5in1_musa` +
        `attention_overhaul.hip::ov_saw_regq_hottail_scan`.
        """
        prev_dev = self.current_device
        try:
            self.current_device = card.device
            if mode == "eager":
                self.prepare_single(card, seq, card.pos)
            elif mode == "graph_capture":
                # Matches seams_cuda.cpp:2182 / 2264-2268 when e->recording_ == true:
                # does NOT call prepare_single; silently sets HOT_AHEAD!
                card.seq_state[seq] = HOT_AHEAD
            elif mode == "graph_replay":
                # Graph replay skips host q4attn completely (state untouched)!
                pass
            else:
                raise ValueError(mode)

            for r in range(n_rows):
                p = card.pos + r
                row = KvRow("HOT", req_id, p, req_id * 10000 + p)
                card.oracle[seq][p] = row
                card.hot[seq][p & (K_HOT_SLOTS - 1)] = row

                # Exact saw4.hip:1164-1190 64-row boundary archive!
                if (p & (K_HOT_BLOCK - 1)) == (K_HOT_BLOCK - 1):
                    blk_start = p - (K_HOT_BLOCK - 1)
                    for i in range(K_HOT_BLOCK - 1):
                        h = card.hot[seq][(blk_start + i) & (K_HOT_SLOTS - 1)]
                        card.cold[seq][blk_start + i] = (
                            ZERO_ROW if h.tag == "ZERO" else KvRow("COLD", h.req_id, h.pos, h.tok)
                        )
                    card.cold[seq][p] = KvRow("COLD", row.req_id, row.pos, row.tok)

                # Attention read check over [0..p] using cold_end = (p+1) & ~63
                n_vis = p + 1
                cold_end = n_vis & ~(K_HOT_BLOCK - 1)
                for k in range(cold_end):
                    got = card.cold[seq].get(k, ZERO_ROW)
                    exp = card.oracle[seq][k]
                    if not got.matches_oracle(exp):
                        self.attention_corruptions.append(
                            f"dev={card.device} seq={seq} step_pos={p} cold[{k}]={got} != {exp}"
                        )
                        break
                for k in range(cold_end, n_vis):
                    got = card.hot[seq][k & (K_HOT_SLOTS - 1)]
                    exp = card.oracle[seq][k]
                    if not got.matches_oracle(exp):
                        self.attention_corruptions.append(
                            f"dev={card.device} seq={seq} step_pos={p} hot[{k}]={got} != {exp}"
                        )
                        break

            card.pos += n_rows
            card.seq_pos[seq] = card.pos
        finally:
            self.current_device = prev_dev

    def musa_sym_pp_eval(self, seq: int, req_id: int, *, mode: str = "graph_replay") -> None:
        self.hold_both(seq)
        if not self.faults.eval_skip_prepare_single:
            self.prepare_single(self.cards[0], seq, -1)
            if not self.faults.eval_skip_e1_prepare_single:
                self.prepare_single(self.cards[1], seq, -1)
        for c in self.cards:
            self._run_q4attn_step(c, seq, 1, req_id, mode=mode)

    def musa_sym_pp_window(self, seq: int, t: int, req_id: int, *, mode: str = "graph_replay") -> None:
        self.hold_both(seq)
        if not self.faults.window_skip_prepare_single:
            self.prepare_single(self.cards[0], seq, -1)
            if not self.faults.window_skip_e1_prepare_single:
                self.prepare_single(self.cards[1], seq, -1)
        for c in self.cards:
            self._run_q4attn_step(c, seq, t, req_id, mode=mode)

    def bgen_batch_step(self, seqs: Sequence[int], req_ids: Sequence[int]) -> None:
        """Models `prepare_batch` + `q4rows` reading/writing cold SAW4."""
        for seq in seqs:
            self.prepare_batch_seq(seq, -1)
        for seq, req_id in zip(seqs, req_ids):
            for c in self.cards:
                p = c.resolve_pos(seq, -1)
                row = KvRow("COLD", req_id, p, req_id * 10000 + p)
                c.cold[seq][p] = row
                c.oracle[seq][p] = row
                # Verify entire cold history [0..p]
                for k in range(p + 1):
                    got = c.cold[seq].get(k, ZERO_ROW)
                    exp = c.oracle[seq][k]
                    if not got.matches_oracle(exp):
                        self.attention_corruptions.append(
                            f"bgen dev={c.device} seq={seq} pos={p} cold[{k}]={got} != {exp}"
                        )
                        break
                c.seq_pos[seq] = p + 1
                if c.bound == seq:
                    c.pos = p + 1

    def count_cold_mismatches(self, card_idx: int, seq: int, start: int, end: int) -> int:
        c = self.cards[card_idx]
        bad = 0
        for p in range(start, end):
            got = c.cold[seq].get(p, ZERO_ROW)
            exp = c.oracle[seq].get(p, ZERO_ROW)
            if not got.matches_oracle(exp):
                bad += 1
        return bad


# ============================================================================
# Part 2: Structure-Aware Static Contract Auditor (R1..R4, 0% FP / 0% FN)
# ============================================================================

@dataclass(frozen=True)
class Finding:
    rule_id: str
    detail: str


def strip_cpp_comments_keep_strings(src: str) -> str:
    """Strip // and /* */ comments while preserving string/char literals and newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == '"' or ch == "'":
            q = ch
            out.append(ch)
            i += 1
            while i < n:
                c2 = src[i]
                out.append(c2)
                if c2 == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if c2 == q:
                    break
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_matching_brace(text: str, open_idx: int) -> int:
    assert text[open_idx] == "{"
    depth = 0
    i = open_idx
    n = len(text)
    in_str: Optional[str] = None
    while i < n:
        ch = text[i]
        if in_str is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_body(clean_src: str, sig_pattern: str) -> Optional[str]:
    m = re.search(sig_pattern, clean_src)
    if not m:
        return None
    brace = clean_src.find("{", m.end() - 1)
    if brace < 0:
        return None
    end = find_matching_brace(clean_src, brace)
    if end < 0:
        return None
    return clean_src[brace : end + 1]


def compute_brace_ranges(body: str) -> List[Tuple[int, int, int]]:
    """Return list of (open_idx, close_idx, depth) for every {...} pair in body."""
    stack: List[Tuple[int, int]] = []
    ranges: List[Tuple[int, int, int]] = []
    in_str: Optional[str] = None
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if in_str is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if ch == "{":
            stack.append((i, len(stack)))
        elif ch == "}":
            if stack:
                op, d = stack.pop()
                ranges.append((op, i, d))
        i += 1
    return ranges


def enclosing_block(ranges: Sequence[Tuple[int, int, int]], pos: int) -> Optional[Tuple[int, int, int]]:
    best: Optional[Tuple[int, int, int]] = None
    for op, cl, d in ranges:
        if op <= pos <= cl:
            if best is None or d > best[2]:
                best = (op, cl, d)
    return best


def compute_musa_guard_mask(body: str) -> List[bool]:
    """Track whether each char offset inside body is guarded by `#if defined(__MUSA_BUILD__)` or `#ifdef __MUSA_BUILD__`."""
    mask = [False] * len(body)
    stack: List[bool] = []
    idx = 0
    for line in body.splitlines(keepends=True):
        s = line.lstrip()
        if s.startswith("#"):
            if re.match(r"^#\s*if\b.*__MUSA_BUILD__", s) or re.match(r"^#\s*ifdef\s+__MUSA_BUILD__\b", s):
                # Reject `#if !defined(__MUSA_BUILD__)`
                neg = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", s))
                stack.append(not neg)
            elif re.match(r"^#\s*(?:if|ifdef|ifndef)\b", s):
                stack.append(False)
            elif re.match(r"^#\s*else\b", s):
                if stack:
                    stack[-1] = False
            elif re.match(r"^#\s*elif\b", s):
                if stack:
                    neg = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", s))
                    stack[-1] = bool(re.search(r"__MUSA_BUILD__", s)) and not neg
            elif re.match(r"^#\s*endif\b", s):
                if stack:
                    stack.pop()
        in_musa = any(stack)
        if in_musa:
            for k in range(idx, idx + len(line)):
                mask[k] = True
        idx += len(line)
    return mask


def find_raii_depth_guards(body: str, depth_var: str) -> List[Tuple[int, int, int]]:
    """
    Find all RAII guard instances whose destructor decrements depth (or member bound to depth).
    Returns list of (decl_pos, scope_open, scope_close) for each live guard instance.
    Supports both:
      - `struct G { int& d; ~G() { --d; } } g{depth};`
      - `struct G { int& d; G(int& x) : d(x) { ++d; } ~G() { --d; } }; G g(depth);`
      - `struct G { ~G() { --depth; } } g;`
    """
    ranges = compute_brace_ranges(body)
    live_scopes: List[Tuple[int, int, int]] = []

    for m in re.finditer(r"\b(?:struct|class)\s+([A-Za-z_]\w*)\s*\{", body):
        gtype = m.group(1)
        op = body.find("{", m.end() - 1)
        cl = find_matching_brace(body, op)
        if cl < 0:
            continue
        struct_body = body[op : cl + 1]
        # Verify destructor exists and decrements a depth/ref variable
        dtor_m = re.search(rf"~\s*{re.escape(gtype)}\s*\(\s*\)\s*(?:noexcept\s*)?\{{", struct_body)
        if not dtor_m:
            continue
        dtor_op = struct_body.find("{", dtor_m.end() - 1)
        dtor_cl = find_matching_brace(struct_body, dtor_op)
        if dtor_cl < 0:
            continue
        dtor_code = struct_body[dtor_op : dtor_cl + 1]
        if not re.search(r"(--\s*[A-Za-z_]\w*|[A-Za-z_]\w*\s*--|[A-Za-z_]\w*\s*-=\s*1)", dtor_code):
            continue

        # Check inline variable after `}`: `} guard{depth};` or `} guard(depth);` or `} guard;`
        tail = body[cl + 1 : cl + 120]
        inline_m = re.match(r"\s*[A-Za-z_]\w*(?:\s*(?:\{[^;]*\}|\([^;]*\)))?\s*;", tail)
        if inline_m:
            inst_pos = cl + 1
            stmt_text = tail[: inline_m.end()]
            if depth_var in stmt_text or depth_var in dtor_code:
                enc = enclosing_block(ranges, m.start())
                if enc:
                    live_scopes.append((inst_pos, enc[0], enc[1]))

        # Check separate declaration `G guard(depth);` or `G guard{depth};`
        for dm in re.finditer(
            rf"\b{re.escape(gtype)}\s+[A-Za-z_]\w*\s*(?:\([^;]*\)|\{{[^;]*\}})?\s*;",
            body[cl + 1 :],
        ):
            inst_pos = cl + 1 + dm.start()
            if depth_var in dm.group(0) or depth_var in dtor_code:
                enc = enclosing_block(ranges, inst_pos)
                if enc:
                    live_scopes.append((inst_pos, enc[0], enc[1]))

    return live_scopes


def find_chain_loops(body: str) -> List[Tuple[int, int, str, str]]:
    """
    Find all `for` / `while` loops traversing `->next_.get()` in `body`.
    Returns list of (loop_start, loop_end, loop_var, loop_body_text).
    """
    loops: List[Tuple[int, int, str, str]] = []
    # Pattern A: for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) { ... }
    for m in re.finditer(
        r"\bfor\s*\(\s*(?:Engine|auto)\s*\*\s*([A-Za-z_]\w*)\s*=\s*e\s*;[^;]*;\s*\1\s*=\s*\1->next_\.get\(\s*\)\s*\)\s*\{",
        body,
    ):
        op = body.find("{", m.end() - 1)
        cl = find_matching_brace(body, op)
        if cl > op:
            loops.append((m.start(), cl + 1, m.group(1), body[op : cl + 1]))
    # Pattern B: while (cur) { ... cur = cur->next_.get(); }
    for m in re.finditer(r"\bwhile\s*\(\s*([A-Za-z_]\w*)(?:\s*!=\s*nullptr)?\s*\)\s*\{", body):
        var = m.group(1)
        op = body.find("{", m.end() - 1)
        cl = find_matching_brace(body, op)
        if cl > op:
            lbody = body[op : cl + 1]
            if re.search(rf"\b{re.escape(var)}\s*=\s*{re.escape(var)}->next_\.get\(\s*\)", lbody):
                loops.append((m.start(), cl + 1, var, lbody))
    return loops


def audit_r1_reset(clean_cuda: str) -> List[Finding]:
    findings: List[Finding] = []
    body = extract_function_body(clean_cuda, r"\bvoid\s+reset\s*\(\s*Engine\s*\*\s*e\s*\)\s*\{")
    if not body:
        return [Finding("R1_RESET_NOT_FOUND", "void reset(Engine* e) not found in seams_cuda.cpp")]

    # 1. thread_local depth counter + is_top check
    tl_m = re.search(r"\bthread_local\s+(?:int|int32_t|unsigned|size_t)\s+([A-Za-z_]\w*)\s*=\s*0\s*;", body)
    if not tl_m:
        findings.append(Finding("R1_RESET_DEPTH_GUARD", "reset() missing `thread_local int <depth> = 0;`"))
        return findings
    depth_var = tl_m.group(1)
    has_is_top = bool(
        re.search(rf"\b{re.escape(depth_var)}\s*==\s*0\b|\b0\s*==\s*{re.escape(depth_var)}\b", body)
    )
    if not has_is_top:
        findings.append(Finding("R1_RESET_DEPTH_GUARD", f"reset() missing top-level `{depth_var} == 0` gate"))

    # 2. RAII guard covering EVERY `original_reset(` call (including early return!)
    raii_scopes = find_raii_depth_guards(body, depth_var)
    orig_calls = [m.start() for m in re.finditer(r"\boriginal_reset\s*\(", body)]
    if not raii_scopes:
        findings.append(
            Finding("R1_RESET_RAII_GUARD", f"reset() missing RAII destructor guard decrementing `{depth_var}`")
        )
    else:
        ext_m = re.search(r"\bif\s*\(\s*!\s*extensions_active\s*\(\s*\)\s*\)", body)
        for pos in orig_calls:
            covered = any(decl <= pos <= cl for decl, _, cl in raii_scopes)
            if not covered:
                if ext_m and pos < ext_m.end() + 80:
                    findings.append(
                        Finding(
                            "R1_RESET_EARLY_RETURN_RAII",
                            "reset() early-return `if (!extensions_active()) return original_reset(e);` "
                            "is NOT covered by RAII depth guard",
                        )
                    )
                else:
                    findings.append(
                        Finding("R1_RESET_RAII_GUARD", "reset() has `original_reset()` outside RAII depth guard")
                    )

    # 3. BEFORE `if (!extensions_active())`, inside `#if defined(__MUSA_BUILD__)`, walk chain via `->next_.get()`
    ext_m = re.search(r"\bif\s*\(\s*!\s*extensions_active\s*\(\s*\)\s*\)", body)
    before_ext_end = ext_m.start() if ext_m else len(body)
    before_ext = body[:before_ext_end]
    musa_mask = compute_musa_guard_mask(body)

    if not re.search(r"\bq4_hot_tail_set_state\s*\(", before_ext):
        findings.append(
            Finding(
                "R1_RESET_BEFORE_EXT_GUARD",
                "reset() must reset hot_tail state BEFORE `if (!extensions_active())` (preserves m2 S10)",
            )
        )
        return findings

    chain_loops = [lp for lp in find_chain_loops(before_ext)]
    if not chain_loops:
        findings.append(
            Finding(
                "R1_RESET_CHAIN_WALK",
                "reset() hot_tail sync before `extensions_active()` must walk `e->next_.get()` chain (TCO bypasses GPU1)",
            )
        )
        return findings

    valid_walk = False
    for lp_start, _, lvar, lbody in chain_loops:
        has_has = bool(re.search(rf"\bq4_hot_tail_has\s*\(\s*{re.escape(lvar)}\s*\)", lbody))
        has_set = bool(
            re.search(
                rf"\bq4_hot_tail_set_state\s*\(\s*{re.escape(lvar)}\s*,\s*{re.escape(lvar)}->bound_\s*,\s*kHotTailSync\s*\)"
                rf"|\bq4_hot_tail_set_state\s*\(\s*{re.escape(lvar)}\s*,\s*{re.escape(lvar)}->bound\(\s*\)\s*,\s*kHotTailSync\s*\)",
                lbody,
            )
        )
        in_musa = musa_mask[lp_start] if lp_start < len(musa_mask) else False
        if has_has and has_set and in_musa:
            valid_walk = True
            break
    if not valid_walk:
        findings.append(
            Finding(
                "R1_RESET_CHAIN_WALK",
                "reset() chain walk must be inside `#if defined(__MUSA_BUILD__)` and call "
                "`q4_hot_tail_has(cur)` + `q4_hot_tail_set_state(cur, cur->bound(), kHotTailSync)` on loop variable `cur`",
            )
        )
    return findings


def audit_r2_load_state(clean_cuda: str) -> List[Finding]:
    findings: List[Finding] = []
    body = extract_function_body(
        clean_cuda, r"\bvoid\s+load_state\s*\(\s*Engine\s*\*\s*e\s*,\s*const\s+uint8_t\s*\*\s*src\s*,\s*int64_t\s+pos\s*\)\s*\{"
    )
    if not body:
        return [Finding("R2_LOAD_STATE_NOT_FOUND", "void load_state(...) not found in seams_cuda.cpp")]

    orig_m = re.search(r"\boriginal_load_state\s*\(\s*e\s*,\s*src\s*,\s*pos\s*\)\s*;", body)
    if not orig_m:
        return [Finding("R2_LOAD_STATE_NOT_FOUND", "load_state() missing original_load_state(e, src, pos)")]

    pre_call = body[: orig_m.start()]
    post_call = body[orig_m.end() :]
    musa_mask = compute_musa_guard_mask(body)

    # 1. thread_local depth counter + is_top gate
    tl_m = re.search(r"\bthread_local\s+(?:int|int32_t|unsigned|size_t)\s+([A-Za-z_]\w*)\s*=\s*0\s*;", pre_call)
    if not tl_m:
        findings.append(Finding("R2_LOAD_STATE_DEPTH_GUARD", "load_state() missing `thread_local int <depth> = 0;`"))
        return findings
    depth_var = tl_m.group(1)
    has_is_top = bool(
        re.search(rf"\b{re.escape(depth_var)}\s*==\s*0\b|\b0\s*==\s*{re.escape(depth_var)}\b", body)
    )
    if not has_is_top:
        findings.append(Finding("R2_LOAD_STATE_DEPTH_GUARD", f"load_state() missing `{depth_var} == 0` top-level gate"))

    # 2. RAII guard wrapping original_load_state(...)
    raii_scopes = find_raii_depth_guards(body, depth_var)
    if not any(decl <= orig_m.start() <= cl for decl, _, cl in raii_scopes):
        findings.append(
            Finding(
                "R2_LOAD_STATE_RAII_GUARD",
                f"load_state() must wrap `original_load_state(e, src, pos)` in an exception-safe RAII guard "
                f"decrementing `{depth_var}`",
            )
        )

    # 3. Pre-call full chain snapshot inside `#if defined(__MUSA_BUILD__)`
    pre_loops = find_chain_loops(pre_call)
    valid_pre_snap = False
    for lp_start, _, lvar, lbody in pre_loops:
        in_musa = musa_mask[lp_start] if lp_start < len(musa_mask) else False
        casts_q4 = bool(re.search(rf"dynamic_cast\s*<\s*Qwen4\s*\*\s*>\s*\(\s*{re.escape(lvar)}\s*\)", lbody))
        q4_m = re.search(
            rf"(?:auto|Qwen4)\s*\*\s*([A-Za-z_]\w*)\s*=\s*dynamic_cast\s*<\s*Qwen4\s*\*\s*>\s*\(\s*{re.escape(lvar)}\s*\)",
            lbody,
        )
        q4_var = q4_m.group(1) if q4_m else lvar
        has_check = bool(
            re.search(rf"\bq4_hot_tail_has\s*\(\s*(?:{re.escape(q4_var)}|{re.escape(lvar)})\s*\)", lbody)
        )
        reads_pos = bool(re.search(rf"\b(?:{re.escape(q4_var)}|{re.escape(lvar)})->pos_\b", lbody))
        reads_state = bool(
            re.search(
                rf"\bq4_hot_tail_get_state\s*\(\s*(?:{re.escape(q4_var)}|{re.escape(lvar)})\s*,\s*"
                rf"(?:{re.escape(q4_var)}|{re.escape(lvar)})->bound(?:\(\s*\)|_)\s*\)",
                lbody,
            )
        )
        if in_musa and casts_q4 and has_check and reads_pos and reads_state:
            valid_pre_snap = True
            break
    if not valid_pre_snap:
        findings.append(
            Finding(
                "R2_LOAD_STATE_PRECALL_SNAPSHOT",
                "load_state() must walk `e->next_.get()` BEFORE `original_load_state()` inside "
                "`#if defined(__MUSA_BUILD__)` and snapshot every Qwen4 card's `pos_` and `q4_hot_tail_get_state()`",
            )
        )

    # 4. Forbidden 128-slot ring skip trap check across entire load_state body
    if re.search(r"\bkHotTailSlots\b", body) or re.search(
        r"(?:\+\s*128\b|-\s*[A-Za-z_]\w*\s*<=?\s*128\b|>=\s*128\b|>\s*128\b|<=\s*128\b)", post_call
    ):
        findings.append(
            Finding(
                "R2_LOAD_STATE_NO_128_SKIP_TRAP",
                "load_state() must NEVER skip `crossed_block` restore based on 128-slot / `kHotTailSlots` "
                "(prefill(1024)->eval(1024)->load_state(1023) leaves hot_tail zeroed!)",
            )
        )

    # 5. Locate post-call per-card recovery loop (contains `q4_restore_hot_tail_layer`)
    post_ranges = compute_brace_ranges(post_call)
    restore_m = re.search(r"\bq4_restore_hot_tail_layer\s*\(([^)]+)\)", post_call)
    if not restore_m:
        findings.append(
            Finding("R2_LOAD_STATE_PER_CARD_TARGET", "load_state() post-call missing `q4_restore_hot_tail_layer(...)`")
        )
        return findings

    # Find per-card loop enclosing `q4_restore_hot_tail_layer` (NOT the inner layer loop `for (int il = ...)`)
    per_card_loop: Optional[Tuple[int, int, str, str]] = None
    # Match range-based for (`for (const auto& s : snaps)`) or indexed for (`for (size_t i = 0; i < n_snaps; ++i)`)
    for fm in re.finditer(r"\bfor\s*\(([^)]+)\)\s*\{", post_call):
        hdr = fm.group(1)
        if re.search(r"\bblocks_\.size\s*\(\s*\)", hdr):
            continue  # inner layer loop
        op = post_call.find("{", fm.end() - 1)
        cl = find_matching_brace(post_call, op)
        if op < restore_m.start() < cl:
            lbody = post_call[op : cl + 1]
            # Extract per-card item variable name (e.g. `snap` or `snaps[i]`)
            rm = re.search(r":\s*([A-Za-z_]\w*)", hdr)
            if rm:
                # range-based for: `const auto& snap : snaps`
                vm = re.search(r"([A-Za-z_]\w*)\s*:", hdr)
                item_var = vm.group(1) if vm else ""
            else:
                # indexed for: look for `const auto& snap = ...[idx]` or direct `[idx]`
                im = re.search(r"([A-Za-z_]\w*)\s*=", hdr)
                idx_var = im.group(1) if im else ""
                am = re.search(rf"([A-Za-z_]\w*)\s*=\s*[A-Za-z_]\w*\s*\[\s*{re.escape(idx_var)}\s*\]", lbody)
                item_var = am.group(1) if am else idx_var
            per_card_loop = (fm.start(), cl + 1, item_var, lbody)
            break

    if not per_card_loop:
        findings.append(
            Finding("R2_LOAD_STATE_PER_CARD_TARGET", "load_state() post-call missing per-card snapshot recovery loop")
        )
        return findings

    loop_start, loop_end, item_var, loop_body = per_card_loop

    # 6. Per-card target check: q4_restore_hot_tail_layer & q4_hot_tail_set_state must NOT hardcode outer `e`
    # Check first arg of q4_restore_hot_tail_layer and q4_hot_tail_set_state inside loop_body
    rest_args = [a.strip() for a in restore_m.group(1).split(",")]
    set_m = re.search(r"\bq4_hot_tail_set_state\s*\(([^)]+)\)", loop_body)
    if not set_m:
        findings.append(
            Finding(
                "R2_LOAD_STATE_UNCONDITIONAL_SYNC",
                "load_state() per-card loop missing `q4_hot_tail_set_state(..., kHotTailSync)`",
            )
        )
    else:
        set_args = [a.strip() for a in set_m.group(1).split(",")]
        # Verify neither restore nor set_state directly uses outer `e` or `dynamic_cast<Qwen4*>(e)`
        bad_target = False
        if rest_args[0] == "e" or (
            re.search(rf"\b{re.escape(rest_args[0])}\s*=\s*dynamic_cast<Qwen4\*>\(\s*e\s*\)", post_call)
        ):
            bad_target = True
        if set_args[0] == "e" or (
            re.search(rf"\b{re.escape(set_args[0])}\s*=\s*dynamic_cast<Qwen4\*>\(\s*e\s*\)", post_call)
        ):
            bad_target = True
        if not set_args or "kHotTailSync" not in set_args[-1]:
            findings.append(
                Finding("R2_LOAD_STATE_UNCONDITIONAL_SYNC", "load_state() must set state to `kHotTailSync`")
            )
        if bad_target:
            findings.append(
                Finding(
                    "R2_LOAD_STATE_PER_CARD_TARGET",
                    "load_state() per-card loop passes outer `e` instead of snapshot card pointer `snap.q4`",
                )
            )

        # Verify q4_hot_tail_set_state is at top level of per-card loop (NOT trapped inside restore `if`)
        loop_ranges = compute_brace_ranges(loop_body)
        set_enc = enclosing_block(loop_ranges, set_m.start())
        if set_enc is None or set_enc[2] != 0:
            findings.append(
                Finding(
                    "R2_LOAD_STATE_UNCONDITIONAL_SYNC",
                    "load_state() `q4_hot_tail_set_state(..., kHotTailSync)` must execute unconditionally "
                    "at top level of per-card loop (not nested inside `if (need_restore)`)",
                )
            )

    # 7. Restore predicate check: BOTH crossed_block AND was_cold_ahead + (pos & 63 != 0)
    has_crossed = bool(
        re.search(r"\bpos\s*<\s*[A-Za-z0-9_.>]+\s*&&", loop_body)
        and re.search(r"&\s*~\s*(?:int64_t\s*\()?\s*(?:herd::saw4::kHotTailBlock\s*-\s*1|63)\s*\)?", loop_body)
    )
    has_cold = bool(
        re.search(r"==\s*kHotTailColdAhead\b|\bkHotTailColdAhead\s*==|\bwas_cold(?:_ahead)?\b", loop_body)
    )
    # Also reject `was_cold_ahead = false;` sabotage
    if re.search(r"\bwas_cold\w*\s*=\s*false\b", loop_body):
        has_cold = False
    has_or_combine = bool(re.search(r"\|\|", loop_body))
    has_unaligned = bool(
        re.search(
            r"\(\s*pos\s*&\s*\(\s*herd::saw4::kHotTailBlock\s*-\s*1\s*\)\s*\)\s*!=\s*0"
            r"|\(\s*pos\s*&\s*63\s*\)\s*!=\s*0"
            r"|\(\s*pos\s*%\s*(?:64|herd::saw4::kHotTailBlock)\s*\)\s*!=\s*0",
            loop_body,
        )
    )
    if not (has_crossed and has_cold and has_or_combine and has_unaligned):
        findings.append(
            Finding(
                "R2_LOAD_STATE_RESTORE_PREDICATE",
                f"load_state() restore predicate incomplete: crossed={has_crossed}, "
                f"cold_ahead={has_cold}, or_combine={has_or_combine}, unaligned={has_unaligned}",
            )
        )

    # 8. Dynamic device switch + RAII restore prev_dev check
    # Check RAII device restore guard exists in post_call
    has_dev_raii = False
    for sm in re.finditer(r"\b(?:struct|class)\s+([A-Za-z_]\w*)\s*\{", post_call):
        gtype = sm.group(1)
        op = post_call.find("{", sm.end() - 1)
        cl = find_matching_brace(post_call, op)
        if cl < 0:
            continue
        sbody = post_call[op : cl + 1]
        if re.search(rf"~\s*{re.escape(gtype)}\s*\(\s*\)", sbody) and "cudaSetDevice" in sbody:
            has_dev_raii = True
            break

    get_dev_in_loop = bool(re.search(r"\bcudaGetDevice\s*\(", loop_body))
    get_dev_before_loop = bool(re.search(r"\bcudaGetDevice\s*\(\s*&\s*([A-Za-z_]\w*)\s*\)", post_call[:loop_start]))
    set_dev_m = re.search(r"\bcudaSetDevice\s*\(\s*([^)]+)\)", loop_body)

    dev_switch_ok = False
    if has_dev_raii and set_dev_m:
        if get_dev_in_loop:
            # Per-card `cudaGetDevice(&dev)` + per-card RAII + `cudaSetDevice(q4->device_)` is always safe
            dev_switch_ok = True
        elif get_dev_before_loop:
            # Inspect nearest `if (...)` directly guarding `cudaSetDevice(...)` inside loop_body
            prefix = loop_body[: set_dev_m.start()]
            # Match either `if (track_var != expr->device_)` or `if (expr->device_ != track_var)`
            cond_matches = list(
                re.finditer(
                    r"\bif\s*\(\s*(?:([A-Za-z_]\w*)\s*!=\s*([A-Za-z0-9_.>-]+device_)"
                    r"|([A-Za-z0-9_.>-]+device_)\s*!=\s*([A-Za-z_]\w*))\s*\)",
                    prefix,
                )
            )
            if not cond_matches:
                # Only treat as unconditional if `cudaSetDevice` is NOT preceded by an unparsed `!=` if-guard
                nearest_if = list(re.finditer(r"\bif\s*\(([^;{}]*)\)\s*\{?\s*(?:ck\s*\()?\s*$", prefix))
                if not nearest_if or "device_" not in nearest_if[-1].group(1):
                    dev_switch_ok = True
            else:
                cm = cond_matches[-1]
                track_var = cm.group(1) or cm.group(4)
                # Tracked var MUST be updated inside loop (e.g. `cur_dev = snap.q4->device_;`)!
                if track_var and re.search(rf"\b{re.escape(track_var)}\s*=\s*[A-Za-z0-9_.>-]+device_\s*;", loop_body):
                    dev_switch_ok = True
    if not dev_switch_ok:
        findings.append(
            Finding(
                "R2_LOAD_STATE_DEVICE_SWITCH",
                f"load_state() device switching unsafe: raii={has_dev_raii}, "
                f"get_in_loop={get_dev_in_loop}, get_before={get_dev_before_loop}, "
                f"set_in_loop={set_dev_m is not None} (must update cur_dev per card or re-query per card)",
            )
        )

    return findings


def _audit_sym_pp_prepare_single(
    clean_moe: str,
    *,
    fn_sig_re: str,
    stage0_call: str,
    rule_prefix: str,
    fn_label: str,
) -> List[Finding]:
    findings: List[Finding] = []
    body = extract_function_body(clean_moe, fn_sig_re)
    if not body:
        return [Finding(f"{rule_prefix}_NOT_FOUND", f"{fn_label} not found in grouped-moe/src/seams.cpp")]

    st0_m = re.search(rf"\b{re.escape(stage0_call)}\s*\(", body)
    if not st0_m:
        return [Finding(f"{rule_prefix}_NOT_FOUND", f"{fn_label} missing {stage0_call}()")]

    # Identify variable name for e1 (`Engine* <e1_var> = e0->next_.get();`)
    e1_m = re.search(r"\b(?:Engine|auto)\s*\*\s*([A-Za-z_]\w*)\s*=\s*e0->next_\.get\(\s*\)", body)
    e1_var = e1_m.group(1) if e1_m else "e1"

    call_re = re.compile(r"\bherd_q4_hot_tail_prepare_single\s*\(\s*([^,]+)\s*,\s*([^,]+)\s*,\s*([^)]+)\s*\)")
    all_calls = list(call_re.finditer(body))
    before_calls = [m for m in all_calls if m.start() < st0_m.start()]
    after_calls = [m for m in all_calls if m.start() >= st0_m.start()]

    if not all_calls:
        findings.append(
            Finding(
                f"{rule_prefix}_PREPARE_SINGLE_BOTH_CARDS",
                f"{fn_label} missing `herd_q4_hot_tail_prepare_single` calls for e0 & {e1_var}",
            )
        )
        return findings

    if not before_calls and after_calls:
        findings.append(
            Finding(
                f"{rule_prefix}_PREPARE_BEFORE_STAGE0",
                f"{fn_label} calls `herd_q4_hot_tail_prepare_single` AFTER `{stage0_call}()` instead of BEFORE",
            )
        )
        return findings

    # Check both e0 and e1 are prepared BEFORE stage0
    called_targets = {m.group(1).strip() for m in before_calls}
    has_e0 = "e0" in called_targets
    has_e1 = (e1_var in called_targets) or ("e0->next_.get()" in called_targets)
    if not (has_e0 and has_e1):
        findings.append(
            Finding(
                f"{rule_prefix}_PREPARE_SINGLE_BOTH_CARDS",
                f"{fn_label} must call `herd_q4_hot_tail_prepare_single` for BOTH e0 and {e1_var} before "
                f"`{stage0_call}()`; got targets={sorted(called_targets)}",
            )
        )

    # Check weak-symbol null guard AND ensure calls are NOT trapped inside unrelated conditional branches
    ranges = compute_brace_ranges(body)
    for m in before_calls:
        # Walk up enclosing brace blocks (depth > 0)
        ancestors = sorted(
            [(op, cl, d) for op, cl, d in ranges if op < m.start() < cl and d > 0],
            key=lambda x: x[2],
        )
        guarded_by_weak = False
        trapped_in_unrelated_if = False

        # Single-statement `if (herd_q4_hot_tail_prepare_single) herd_q4_hot_tail_prepare_single(...);`
        prefix_line = body[max(0, m.start() - 120) : m.start()]
        if re.search(r"\bif\s*\(\s*herd_q4_hot_tail_prepare_single\s*(?:!=\s*nullptr\s*)?\)\s*$", prefix_line):
            guarded_by_weak = True

        for op, _, _ in ancestors:
            hdr_slice = body[max(0, op - 160) : op]
            # Extract nearest control header preceding `{`
            if_m = list(re.finditer(r"\bif\s*\(([^;{}]*)\)\s*$", hdr_slice))
            if if_m:
                cond = if_m[-1].group(1)
                if "herd_q4_hot_tail_prepare_single" in cond:
                    guarded_by_weak = True
                    # Reject extra gating conditions combined with weak guard like `if (use_split_lmhead && herd_...`
                    stripped_cond = re.sub(
                        r"\bherd_q4_hot_tail_prepare_single\b(?:\s*!=\s*nullptr)?", "", cond
                    ).strip(" ()&|")
                    if stripped_cond:
                        trapped_in_unrelated_if = True
                else:
                    trapped_in_unrelated_if = True
            else:
                # Could be an `else {` or loop
                if re.search(r"\b(?:else|for|while|switch)\b[^;{}]*$", hdr_slice):
                    trapped_in_unrelated_if = True

        if not guarded_by_weak:
            findings.append(
                Finding(
                    f"{rule_prefix}_WEAK_GUARD",
                    f"{fn_label} invokes weak `herd_q4_hot_tail_prepare_single` without non-null guard",
                )
            )
            break
        if trapped_in_unrelated_if:
            findings.append(
                Finding(
                    f"{rule_prefix}_UNCONDITIONAL_PREPARE",
                    f"{fn_label} traps `herd_q4_hot_tail_prepare_single` inside an unrelated conditional branch",
                )
            )
            break

    return findings


def audit_m10r4_sources(cuda_src: str, moe_src: str) -> List[Finding]:
    clean_cuda = strip_cpp_comments_keep_strings(cuda_src)
    clean_moe = strip_cpp_comments_keep_strings(moe_src)
    findings: List[Finding] = []
    findings.extend(audit_r1_reset(clean_cuda))
    findings.extend(audit_r2_load_state(clean_cuda))
    findings.extend(
        _audit_sym_pp_prepare_single(
            clean_moe,
            fn_sig_re=r"\bvoid\s+musa_sym_pp_eval\s*\([^)]*\)\s*\{",
            stage0_call="sym_pp_launch_stage0",
            rule_prefix="R3_EVAL",
            fn_label="musa_sym_pp_eval",
        )
    )
    findings.extend(
        _audit_sym_pp_prepare_single(
            clean_moe,
            fn_sig_re=r"\bvoid\s+musa_sym_pp_window\s*\([^)]*\)\s*\{",
            stage0_call="sym_pp_window_stage0",
            rule_prefix="R4_WINDOW",
            fn_label="musa_sym_pp_window",
        )
    )
    return findings


# ============================================================================
# Part 3: Two Heterogeneous Compliant Golden C++ Fixtures (0% FP Proof)
# ============================================================================

GOLDEN_STYLE_A_CUDA = r"""
void reset(Engine* e) {
    thread_local int reset_depth = 0;
    const bool is_top = (reset_depth == 0);
    struct ResetDepthGuard {
        int& depth;
        ~ResetDepthGuard() { --depth; }
    } depth_guard{reset_depth};
    ++reset_depth;
#if defined(__MUSA_BUILD__)
    if (is_top) {
        for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {
            if (q4_hot_tail_has(cur)) q4_hot_tail_set_state(cur, cur->bound(), kHotTailSync);
        }
    }
#endif
    if (!extensions_active()) return original_reset(e);
    original_reset(e);
}

void load_state(Engine* e, const uint8_t* src, int64_t pos) {
    const int64_t old_pos = e->pos_;
    thread_local int load_state_depth = 0;
    const bool is_top = (load_state_depth == 0);
#if defined(__MUSA_BUILD__)
    struct HotTailLoadSnap {
        Qwen4* q4;
        int64_t old_pos;
        uint8_t old_state;
    };
    std::vector<HotTailLoadSnap> ht_snaps;
    if (is_top) {
        for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {
            if (auto* q4 = dynamic_cast<Qwen4*>(cur); q4 && q4_hot_tail_has(q4)) {
                ht_snaps.push_back({q4, q4->pos_, q4_hot_tail_get_state(q4, q4->bound())});
            }
        }
    }
#endif
    {
        struct LoadStateDepthGuard {
            int& depth;
            ~LoadStateDepthGuard() { --depth; }
        } depth_guard{load_state_depth};
        ++load_state_depth;
        original_load_state(e, src, pos);
    }
#if defined(__MUSA_BUILD__)
    if (is_top && !ht_snaps.empty()) {
        int prev_dev = 0;
        ck(cudaGetDevice(&prev_dev), "Q4 hot-tail load_state device");
        struct RestoreDev {
            int dev;
            ~RestoreDev() { (void)cudaSetDevice(dev); }
        } restore{prev_dev};
        int cur_dev = prev_dev;
        for (const auto& snap : ht_snaps) {
            const int seq = snap.q4->bound();
            const bool crossed_block =
                pos < snap.old_pos && pos > 0 &&
                pos < (snap.old_pos & ~int64_t(herd::saw4::kHotTailBlock - 1));
            const bool was_cold_ahead = (snap.old_state == kHotTailColdAhead);
            if ((crossed_block || was_cold_ahead) && pos > 0 &&
                (pos & (herd::saw4::kHotTailBlock - 1)) != 0) {
                if (cur_dev != snap.q4->device_) {
                    ck(cudaSetDevice(snap.q4->device_), "Q4 hot-tail load_state set device");
                    cur_dev = snap.q4->device_;
                }
                for (int il = 0; il < int(snap.q4->blocks_.size()); ++il) {
                    const auto& b = snap.q4->blocks_[size_t(il)];
                    if (!snap.q4->runs(il) || b.gdn) continue;
                    q4_restore_hot_tail_layer(snap.q4, b, il, seq, pos);
                }
            }
            q4_hot_tail_set_state(snap.q4, seq, kHotTailSync);
        }
    }
#endif
}
"""

GOLDEN_STYLE_A_MOE = r"""
void musa_sym_pp_eval(Engine* e0, const int32_t* tokens, int n, bool want_logits) {
    if (n != 1 || !want_logits) {
        original_sym_eval(e0, tokens, n, want_logits);
        return;
    }
    Engine* e1 = e0->next_.get();
    const int seq = e0->bound_;
    if (herd_q4_hot_tail_prepare_single) {
        herd_q4_hot_tail_prepare_single(e0, seq, -1);
        herd_q4_hot_tail_prepare_single(e1, seq, -1);
    }
    if (!sym_pp_launch_stage0(e0, &seq, tokens, 1, 0, -1, true)) return;
    (void)sym_pp_launch_stage1(e1, &seq, tokens, 1, 0, true, true, true, false);
}

void musa_sym_pp_window(Engine* e0, const int32_t* tokens, int t) {
    Engine* e1 = e0->next_.get();
    if (!e1 || e0->bound_ != e1->bound_) {
        original_sym_window(e0, tokens, t);
        return;
    }
    if (herd_q4_hot_tail_prepare_single) {
        herd_q4_hot_tail_prepare_single(e0, e0->bound_, -1);
        herd_q4_hot_tail_prepare_single(e1, e1->bound_, -1);
    }
    if (!sym_pp_window_stage0(e0, tokens, t, nullptr)) return;
}
"""

# Style B: constructor-increment RAII class, while(node) traversal, fixed-size array,
# per-card cudaGetDevice + per-card RAII DevGuard, modulo % 64, renamed locals.
GOLDEN_STYLE_B_CUDA = r"""
void reset(Engine* e) {
    thread_local int depth_r = 0;
    const bool outer_call = (0 == depth_r);
    class DepthScope {
        int& ref_;
    public:
        explicit DepthScope(int& r) : ref_(r) { ++ref_; }
        ~DepthScope() noexcept { ref_ -= 1; }
    };
    DepthScope scope(depth_r);
#ifdef __MUSA_BUILD__
    if (outer_call) {
        Engine* node = e;
        while (node != nullptr) {
            if (q4_hot_tail_has(node)) {
                q4_hot_tail_set_state(node, node->bound_, kHotTailSync);
            }
            node = node->next_.get();
        }
    }
#endif
    if (!extensions_active()) return original_reset(e);
    original_reset(e);
}

void load_state(Engine* e, const uint8_t* src, int64_t pos) {
    thread_local int depth_ls = 0;
    const bool outer_call = (depth_ls == 0);
#ifdef __MUSA_BUILD__
    struct CardRec {
        Qwen4* card;
        int64_t prev_pos;
        bool was_cold;
    };
    CardRec recs[8];
    int n_recs = 0;
    if (outer_call) {
        Engine* node = e;
        while (node) {
            auto* q = dynamic_cast<Qwen4*>(node);
            if (q && q4_hot_tail_has(q) && n_recs < 8) {
                recs[n_recs++] = {q, q->pos_, q4_hot_tail_get_state(q, q->bound_) == kHotTailColdAhead};
            }
            node = node->next_.get();
        }
    }
#endif
    {
        class LoadDepthScope {
            int& d_;
        public:
            explicit LoadDepthScope(int& d) : d_(d) { ++d_; }
            ~LoadDepthScope() { d_--; }
        };
        LoadDepthScope ds(depth_ls);
        original_load_state(e, src, pos);
    }
#ifdef __MUSA_BUILD__
    if (outer_call) {
        for (int idx = 0; idx < n_recs; ++idx) {
            const auto& rec = recs[idx];
            const int target_seq = rec.card->bound_;
            const bool crossed = (pos < rec.prev_pos && pos > 0 && pos < (rec.prev_pos & ~int64_t(63)));
            if ((crossed || rec.was_cold) && pos > 0 && (pos % 64) != 0) {
                int saved_dev = 0;
                ck(cudaGetDevice(&saved_dev), "save");
                struct CardDevGuard {
                    int d;
                    ~CardDevGuard() { (void)cudaSetDevice(d); }
                } gd{saved_dev};
                if (saved_dev != rec.card->device_) {
                    ck(cudaSetDevice(rec.card->device_), "switch");
                }
                for (int il = 0; il < int(rec.card->blocks_.size()); ++il) {
                    const auto& b = rec.card->blocks_[size_t(il)];
                    if (!rec.card->runs(il) || b.gdn) continue;
                    q4_restore_hot_tail_layer(rec.card, b, il, target_seq, pos);
                }
            }
            q4_hot_tail_set_state(rec.card, target_seq, kHotTailSync);
        }
    }
#endif
}
"""

GOLDEN_STYLE_B_MOE = r"""
void musa_sym_pp_eval(Engine* e0, const int32_t* tokens, int n, bool want_logits) {
    if (n != 1 || !want_logits) {
        original_sym_eval(e0, tokens, n, want_logits);
        return;
    }
    Engine* peer = e0->next_.get();
    const int target_seq = e0->bound_;
    if (herd_q4_hot_tail_prepare_single != nullptr) {
        herd_q4_hot_tail_prepare_single(e0, target_seq, -1);
        herd_q4_hot_tail_prepare_single(peer, target_seq, -1);
    }
    if (!sym_pp_launch_stage0(e0, &target_seq, tokens, 1, 0, -1, true)) return;
}

void musa_sym_pp_window(Engine* e0, const int32_t* tokens, int t) {
    Engine* peer = e0->next_.get();
    if (!peer || e0->bound_ != peer->bound_) {
        original_sym_window(e0, tokens, t);
        return;
    }
    const int s = e0->bound_;
    if (herd_q4_hot_tail_prepare_single) {
        herd_q4_hot_tail_prepare_single(e0, s, -1);
        herd_q4_hot_tail_prepare_single(peer, s, -1);
    }
    if (!sym_pp_window_stage0(e0, tokens, t, nullptr)) return;
}
"""


# ============================================================================
# Part 4: 28 Single-Fault Adversarial Mutants (Meta-QA 0% FN Proof)
# ============================================================================

def _replace_once(src: str, old: str, new: str) -> str:
    cnt = src.count(old)
    assert cnt == 1, f"Expected exactly 1 occurrence of snippet, found {cnt}: {old[:80]!r}"
    return src.replace(old, new, 1)


@dataclass(frozen=True)
class MutantCase:
    mid: str
    expected_rule: str
    target: str  # "cuda" or "moe"
    mutate: Callable[[str], str]


ADVERSARIAL_MUTANTS: Tuple[MutantCase, ...] = (
    # ---- R1 (reset): 6 mutants ----
    MutantCase(
        "M01_reset_no_depth_guard",
        "R1_RESET_DEPTH_GUARD",
        "cuda",
        lambda s: _replace_once(
            s,
            "    thread_local int reset_depth = 0;\n"
            "    const bool is_top = (reset_depth == 0);\n"
            "    struct ResetDepthGuard {\n"
            "        int& depth;\n"
            "        ~ResetDepthGuard() { --depth; }\n"
            "    } depth_guard{reset_depth};\n"
            "    ++reset_depth;\n",
            "    const bool is_top = true;\n",
        ),
    ),
    MutantCase(
        "M02_reset_non_raii_depth",
        "R1_RESET_RAII_GUARD",
        "cuda",
        lambda s: _replace_once(
            s,
            "    struct ResetDepthGuard {\n"
            "        int& depth;\n"
            "        ~ResetDepthGuard() { --depth; }\n"
            "    } depth_guard{reset_depth};\n"
            "    ++reset_depth;\n",
            "    ++reset_depth;\n",
        ),
    ),
    MutantCase(
        "M03_reset_early_return_outside_raii",
        "R1_RESET_EARLY_RETURN_RAII",
        "cuda",
        lambda s: _replace_once(
            s,
            "    struct ResetDepthGuard {\n"
            "        int& depth;\n"
            "        ~ResetDepthGuard() { --depth; }\n"
            "    } depth_guard{reset_depth};\n"
            "    ++reset_depth;\n"
            "#if defined(__MUSA_BUILD__)\n"
            "    if (is_top) {\n"
            "        for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {\n"
            "            if (q4_hot_tail_has(cur)) q4_hot_tail_set_state(cur, cur->bound(), kHotTailSync);\n"
            "        }\n"
            "    }\n"
            "#endif\n"
            "    if (!extensions_active()) return original_reset(e);\n"
            "    original_reset(e);",
            "#if defined(__MUSA_BUILD__)\n"
            "    if (is_top) {\n"
            "        for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {\n"
            "            if (q4_hot_tail_has(cur)) q4_hot_tail_set_state(cur, cur->bound(), kHotTailSync);\n"
            "        }\n"
            "    }\n"
            "#endif\n"
            "    if (!extensions_active()) return original_reset(e);\n"
            "    struct ResetDepthGuard {\n"
            "        int& depth;\n"
            "        ~ResetDepthGuard() { --depth; }\n"
            "    } depth_guard{reset_depth};\n"
            "    ++reset_depth;\n"
            "    original_reset(e);",
        ),
    ),
    MutantCase(
        "M04_reset_hot_tail_after_ext_guard",
        "R1_RESET_BEFORE_EXT_GUARD",
        "cuda",
        lambda s: _replace_once(
            s,
            "#if defined(__MUSA_BUILD__)\n"
            "    if (is_top) {\n"
            "        for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {\n"
            "            if (q4_hot_tail_has(cur)) q4_hot_tail_set_state(cur, cur->bound(), kHotTailSync);\n"
            "        }\n"
            "    }\n"
            "#endif\n"
            "    if (!extensions_active()) return original_reset(e);",
            "    if (!extensions_active()) return original_reset(e);\n"
            "#if defined(__MUSA_BUILD__)\n"
            "    if (is_top) {\n"
            "        for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {\n"
            "            if (q4_hot_tail_has(cur)) q4_hot_tail_set_state(cur, cur->bound(), kHotTailSync);\n"
            "        }\n"
            "    }\n"
            "#endif",
        ),
    ),
    MutantCase(
        "M05_reset_single_card_only",
        "R1_RESET_CHAIN_WALK",
        "cuda",
        lambda s: _replace_once(
            s,
            "        for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {\n"
            "            if (q4_hot_tail_has(cur)) q4_hot_tail_set_state(cur, cur->bound(), kHotTailSync);\n"
            "        }",
            "        if (q4_hot_tail_has(e)) q4_hot_tail_set_state(e, e->bound(), kHotTailSync);",
        ),
    ),
    MutantCase(
        "M06_reset_loop_uses_e_not_cur",
        "R1_RESET_CHAIN_WALK",
        "cuda",
        lambda s: _replace_once(
            s,
            "if (q4_hot_tail_has(cur)) q4_hot_tail_set_state(cur, cur->bound(), kHotTailSync);",
            "if (q4_hot_tail_has(cur)) q4_hot_tail_set_state(e, e->bound(), kHotTailSync);",
        ),
    ),
    # ---- R2 (load_state): 12 mutants ----
    MutantCase(
        "M07_load_state_no_depth_guard",
        "R2_LOAD_STATE_DEPTH_GUARD",
        "cuda",
        lambda s: _replace_once(
            s,
            "    thread_local int load_state_depth = 0;\n    const bool is_top = (load_state_depth == 0);",
            "    const bool is_top = true;",
        ),
    ),
    MutantCase(
        "M08_load_state_non_raii_depth",
        "R2_LOAD_STATE_RAII_GUARD",
        "cuda",
        lambda s: _replace_once(
            s,
            "    {\n"
            "        struct LoadStateDepthGuard {\n"
            "            int& depth;\n"
            "            ~LoadStateDepthGuard() { --depth; }\n"
            "        } depth_guard{load_state_depth};\n"
            "        ++load_state_depth;\n"
            "        original_load_state(e, src, pos);\n"
            "    }",
            "    ++load_state_depth;\n    original_load_state(e, src, pos);\n    --load_state_depth;",
        ),
    ),
    MutantCase(
        "M09_load_state_snapshot_after_original",
        "R2_LOAD_STATE_PRECALL_SNAPSHOT",
        "cuda",
        lambda s: _replace_once(
            s,
            "    if (is_top) {\n"
            "        for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {\n"
            "            if (auto* q4 = dynamic_cast<Qwen4*>(cur); q4 && q4_hot_tail_has(q4)) {\n"
            "                ht_snaps.push_back({q4, q4->pos_, q4_hot_tail_get_state(q4, q4->bound())});\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "#endif\n"
            "    {\n"
            "        struct LoadStateDepthGuard {\n"
            "            int& depth;\n"
            "            ~LoadStateDepthGuard() { --depth; }\n"
            "        } depth_guard{load_state_depth};\n"
            "        ++load_state_depth;\n"
            "        original_load_state(e, src, pos);\n"
            "    }\n"
            "#if defined(__MUSA_BUILD__)\n"
            "    if (is_top && !ht_snaps.empty()) {",
            "#endif\n"
            "    {\n"
            "        struct LoadStateDepthGuard {\n"
            "            int& depth;\n"
            "            ~LoadStateDepthGuard() { --depth; }\n"
            "        } depth_guard{load_state_depth};\n"
            "        ++load_state_depth;\n"
            "        original_load_state(e, src, pos);\n"
            "    }\n"
            "#if defined(__MUSA_BUILD__)\n"
            "    if (is_top) {\n"
            "        for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {\n"
            "            if (auto* q4 = dynamic_cast<Qwen4*>(cur); q4 && q4_hot_tail_has(q4)) {\n"
            "                ht_snaps.push_back({q4, q4->pos_, q4_hot_tail_get_state(q4, q4->bound())});\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    if (is_top && !ht_snaps.empty()) {",
        ),
    ),
    MutantCase(
        "M10_load_state_single_card_snapshot",
        "R2_LOAD_STATE_PRECALL_SNAPSHOT",
        "cuda",
        lambda s: _replace_once(
            s,
            "        for (Engine* cur = e; cur != nullptr; cur = cur->next_.get()) {\n"
            "            if (auto* q4 = dynamic_cast<Qwen4*>(cur); q4 && q4_hot_tail_has(q4)) {\n"
            "                ht_snaps.push_back({q4, q4->pos_, q4_hot_tail_get_state(q4, q4->bound())});\n"
            "            }\n"
            "        }",
            "        if (auto* q4 = dynamic_cast<Qwen4*>(e); q4 && q4_hot_tail_has(q4)) {\n"
            "            ht_snaps.push_back({q4, q4->pos_, q4_hot_tail_get_state(q4, q4->bound())});\n"
            "        }",
        ),
    ),
    MutantCase(
        "M11_load_state_missing_old_state_snapshot",
        "R2_LOAD_STATE_PRECALL_SNAPSHOT",
        "cuda",
        lambda s: _replace_once(
            s,
            "ht_snaps.push_back({q4, q4->pos_, q4_hot_tail_get_state(q4, q4->bound())});",
            "ht_snaps.push_back({q4, q4->pos_, kHotTailSync});",
        ),
    ),
    MutantCase(
        "M12_load_state_stale_prev_dev_no_cur_dev",
        "R2_LOAD_STATE_DEVICE_SWITCH",
        "cuda",
        lambda s: _replace_once(
            s,
            "        int cur_dev = prev_dev;\n"
            "        for (const auto& snap : ht_snaps) {\n"
            "            const int seq = snap.q4->bound();\n"
            "            const bool crossed_block =\n"
            "                pos < snap.old_pos && pos > 0 &&\n"
            "                pos < (snap.old_pos & ~int64_t(herd::saw4::kHotTailBlock - 1));\n"
            "            const bool was_cold_ahead = (snap.old_state == kHotTailColdAhead);\n"
            "            if ((crossed_block || was_cold_ahead) && pos > 0 &&\n"
            "                (pos & (herd::saw4::kHotTailBlock - 1)) != 0) {\n"
            "                if (cur_dev != snap.q4->device_) {\n"
            "                    ck(cudaSetDevice(snap.q4->device_), \"Q4 hot-tail load_state set device\");\n"
            "                    cur_dev = snap.q4->device_;\n"
            "                }",
            "        for (const auto& snap : ht_snaps) {\n"
            "            const int seq = snap.q4->bound();\n"
            "            const bool crossed_block =\n"
            "                pos < snap.old_pos && pos > 0 &&\n"
            "                pos < (snap.old_pos & ~int64_t(herd::saw4::kHotTailBlock - 1));\n"
            "            const bool was_cold_ahead = (snap.old_state == kHotTailColdAhead);\n"
            "            if ((crossed_block || was_cold_ahead) && pos > 0 &&\n"
            "                (pos & (herd::saw4::kHotTailBlock - 1)) != 0) {\n"
            "                if (prev_dev != snap.q4->device_) {\n"
            "                    ck(cudaSetDevice(snap.q4->device_), \"Q4 hot-tail load_state set device\");\n"
            "                }",
        ),
    ),
    MutantCase(
        "M13_load_state_no_restore_prev_dev_raii",
        "R2_LOAD_STATE_DEVICE_SWITCH",
        "cuda",
        lambda s: _replace_once(
            s,
            "        struct RestoreDev {\n"
            "            int dev;\n"
            "            ~RestoreDev() { (void)cudaSetDevice(dev); }\n"
            "        } restore{prev_dev};\n",
            "",
        ),
    ),
    MutantCase(
        "M14_load_state_drop_was_cold_ahead",
        "R2_LOAD_STATE_RESTORE_PREDICATE",
        "cuda",
        lambda s: _replace_once(
            s,
            "const bool was_cold_ahead = (snap.old_state == kHotTailColdAhead);",
            "const bool was_cold_ahead = false;",
        ),
    ),
    MutantCase(
        "M15_load_state_drop_crossed_block",
        "R2_LOAD_STATE_RESTORE_PREDICATE",
        "cuda",
        lambda s: _replace_once(
            s,
            "            const bool crossed_block =\n"
            "                pos < snap.old_pos && pos > 0 &&\n"
            "                pos < (snap.old_pos & ~int64_t(herd::saw4::kHotTailBlock - 1));\n",
            "            const bool crossed_block = false;\n",
        ),
    ),
    MutantCase(
        "M16_load_state_skip_128_ring_trap",
        "R2_LOAD_STATE_NO_128_SKIP_TRAP",
        "cuda",
        lambda s: _replace_once(
            s,
            "            const bool crossed_block =\n"
            "                pos < snap.old_pos && pos > 0 &&\n"
            "                pos < (snap.old_pos & ~int64_t(herd::saw4::kHotTailBlock - 1));",
            "            const bool crossed_block =\n"
            "                pos < snap.old_pos && pos > 0 &&\n"
            "                pos < (snap.old_pos & ~int64_t(herd::saw4::kHotTailBlock - 1)) &&\n"
            "                snap.old_pos > (pos & ~int64_t(herd::saw4::kHotTailBlock - 1)) + herd::saw4::kHotTailSlots;",
        ),
    ),
    MutantCase(
        "M17_load_state_sync_trapped_in_restore_if",
        "R2_LOAD_STATE_UNCONDITIONAL_SYNC",
        "cuda",
        lambda s: _replace_once(
            s,
            "                    q4_restore_hot_tail_layer(snap.q4, b, il, seq, pos);\n"
            "                }\n"
            "            }\n"
            "            q4_hot_tail_set_state(snap.q4, seq, kHotTailSync);",
            "                    q4_restore_hot_tail_layer(snap.q4, b, il, seq, pos);\n"
            "                }\n"
            "                q4_hot_tail_set_state(snap.q4, seq, kHotTailSync);\n"
            "            }",
        ),
    ),
    MutantCase(
        "M18_load_state_restore_uses_e_not_snap",
        "R2_LOAD_STATE_PER_CARD_TARGET",
        "cuda",
        lambda s: _replace_once(
            s,
            "q4_hot_tail_set_state(snap.q4, seq, kHotTailSync);",
            "q4_hot_tail_set_state(e, seq, kHotTailSync);",
        ),
    ),
    # ---- R3 (musa_sym_pp_eval): 5 mutants ----
    MutantCase(
        "M19_eval_drop_prepare_single",
        "R3_EVAL_PREPARE_SINGLE_BOTH_CARDS",
        "moe",
        lambda s: _replace_once(
            s,
            "    if (herd_q4_hot_tail_prepare_single) {\n"
            "        herd_q4_hot_tail_prepare_single(e0, seq, -1);\n"
            "        herd_q4_hot_tail_prepare_single(e1, seq, -1);\n"
            "    }\n",
            "",
        ),
    ),
    MutantCase(
        "M20_eval_drop_e1_prepare_single",
        "R3_EVAL_PREPARE_SINGLE_BOTH_CARDS",
        "moe",
        lambda s: _replace_once(
            s,
            "        herd_q4_hot_tail_prepare_single(e0, seq, -1);\n"
            "        herd_q4_hot_tail_prepare_single(e1, seq, -1);",
            "        herd_q4_hot_tail_prepare_single(e0, seq, -1);",
        ),
    ),
    MutantCase(
        "M21_eval_prepare_after_stage0",
        "R3_EVAL_PREPARE_BEFORE_STAGE0",
        "moe",
        lambda s: _replace_once(
            s,
            "    if (herd_q4_hot_tail_prepare_single) {\n"
            "        herd_q4_hot_tail_prepare_single(e0, seq, -1);\n"
            "        herd_q4_hot_tail_prepare_single(e1, seq, -1);\n"
            "    }\n"
            "    if (!sym_pp_launch_stage0(e0, &seq, tokens, 1, 0, -1, true)) return;",
            "    if (!sym_pp_launch_stage0(e0, &seq, tokens, 1, 0, -1, true)) return;\n"
            "    if (herd_q4_hot_tail_prepare_single) {\n"
            "        herd_q4_hot_tail_prepare_single(e0, seq, -1);\n"
            "        herd_q4_hot_tail_prepare_single(e1, seq, -1);\n"
            "    }",
        ),
    ),
    MutantCase(
        "M22_eval_prepare_no_weak_guard",
        "R3_EVAL_WEAK_GUARD",
        "moe",
        lambda s: _replace_once(
            s,
            "    if (herd_q4_hot_tail_prepare_single) {\n"
            "        herd_q4_hot_tail_prepare_single(e0, seq, -1);\n"
            "        herd_q4_hot_tail_prepare_single(e1, seq, -1);\n"
            "    }",
            "    herd_q4_hot_tail_prepare_single(e0, seq, -1);\n"
            "    herd_q4_hot_tail_prepare_single(e1, seq, -1);",
        ),
    ),
    MutantCase(
        "M23_eval_prepare_trapped_in_conditional",
        "R3_EVAL_UNCONDITIONAL_PREPARE",
        "moe",
        lambda s: _replace_once(
            s,
            "    if (herd_q4_hot_tail_prepare_single) {\n"
            "        herd_q4_hot_tail_prepare_single(e0, seq, -1);\n"
            "        herd_q4_hot_tail_prepare_single(e1, seq, -1);\n"
            "    }",
            "    if (use_split_lmhead && herd_q4_hot_tail_prepare_single) {\n"
            "        herd_q4_hot_tail_prepare_single(e0, seq, -1);\n"
            "        herd_q4_hot_tail_prepare_single(e1, seq, -1);\n"
            "    }",
        ),
    ),
    # ---- R4 (musa_sym_pp_window): 5 mutants ----
    MutantCase(
        "M24_window_drop_prepare_single",
        "R4_WINDOW_PREPARE_SINGLE_BOTH_CARDS",
        "moe",
        lambda s: _replace_once(
            s,
            "    if (herd_q4_hot_tail_prepare_single) {\n"
            "        herd_q4_hot_tail_prepare_single(e0, e0->bound_, -1);\n"
            "        herd_q4_hot_tail_prepare_single(e1, e1->bound_, -1);\n"
            "    }\n",
            "",
        ),
    ),
    MutantCase(
        "M25_window_drop_e1_prepare_single",
        "R4_WINDOW_PREPARE_SINGLE_BOTH_CARDS",
        "moe",
        lambda s: _replace_once(
            s,
            "        herd_q4_hot_tail_prepare_single(e0, e0->bound_, -1);\n"
            "        herd_q4_hot_tail_prepare_single(e1, e1->bound_, -1);",
            "        herd_q4_hot_tail_prepare_single(e0, e0->bound_, -1);",
        ),
    ),
    MutantCase(
        "M26_window_prepare_after_stage0",
        "R4_WINDOW_PREPARE_BEFORE_STAGE0",
        "moe",
        lambda s: _replace_once(
            s,
            "    if (herd_q4_hot_tail_prepare_single) {\n"
            "        herd_q4_hot_tail_prepare_single(e0, e0->bound_, -1);\n"
            "        herd_q4_hot_tail_prepare_single(e1, e1->bound_, -1);\n"
            "    }\n"
            "    if (!sym_pp_window_stage0(e0, tokens, t, nullptr)) return;",
            "    if (!sym_pp_window_stage0(e0, tokens, t, nullptr)) return;\n"
            "    if (herd_q4_hot_tail_prepare_single) {\n"
            "        herd_q4_hot_tail_prepare_single(e0, e0->bound_, -1);\n"
            "        herd_q4_hot_tail_prepare_single(e1, e1->bound_, -1);\n"
            "    }",
        ),
    ),
    MutantCase(
        "M27_window_prepare_no_weak_guard",
        "R4_WINDOW_WEAK_GUARD",
        "moe",
        lambda s: _replace_once(
            s,
            "    if (herd_q4_hot_tail_prepare_single) {\n"
            "        herd_q4_hot_tail_prepare_single(e0, e0->bound_, -1);\n"
            "        herd_q4_hot_tail_prepare_single(e1, e1->bound_, -1);\n"
            "    }",
            "    herd_q4_hot_tail_prepare_single(e0, e0->bound_, -1);\n"
            "    herd_q4_hot_tail_prepare_single(e1, e1->bound_, -1);",
        ),
    ),
    MutantCase(
        "M28_window_prepare_trapped_in_need_pass",
        "R4_WINDOW_UNCONDITIONAL_PREPARE",
        "moe",
        lambda s: _replace_once(
            s,
            "    if (herd_q4_hot_tail_prepare_single) {\n"
            "        herd_q4_hot_tail_prepare_single(e0, e0->bound_, -1);\n"
            "        herd_q4_hot_tail_prepare_single(e1, e1->bound_, -1);\n"
            "    }",
            "    if (need_pass) {\n"
            "        if (herd_q4_hot_tail_prepare_single) {\n"
            "            herd_q4_hot_tail_prepare_single(e0, e0->bound_, -1);\n"
            "            herd_q4_hot_tail_prepare_single(e1, e1->bound_, -1);\n"
            "        }\n"
            "    }",
        ),
    ),
    MutantCase(
        "M29_load_state_stale_prev_dev_reversed_cmp",
        "R2_LOAD_STATE_DEVICE_SWITCH",
        "cuda",
        lambda s: _replace_once(
            s,
            "        int cur_dev = prev_dev;\n"
            "        for (const auto& snap : ht_snaps) {\n"
            "            const int seq = snap.q4->bound();\n"
            "            const bool crossed_block =\n"
            "                pos < snap.old_pos && pos > 0 &&\n"
            "                pos < (snap.old_pos & ~int64_t(herd::saw4::kHotTailBlock - 1));\n"
            "            const bool was_cold_ahead = (snap.old_state == kHotTailColdAhead);\n"
            "            if ((crossed_block || was_cold_ahead) && pos > 0 &&\n"
            "                (pos & (herd::saw4::kHotTailBlock - 1)) != 0) {\n"
            "                if (cur_dev != snap.q4->device_) {\n"
            "                    ck(cudaSetDevice(snap.q4->device_), \"Q4 hot-tail load_state set device\");\n"
            "                    cur_dev = snap.q4->device_;\n"
            "                }",
            "        for (const auto& snap : ht_snaps) {\n"
            "            const int seq = snap.q4->bound();\n"
            "            const bool crossed_block =\n"
            "                pos < snap.old_pos && pos > 0 &&\n"
            "                pos < (snap.old_pos & ~int64_t(herd::saw4::kHotTailBlock - 1));\n"
            "            const bool was_cold_ahead = (snap.old_state == kHotTailColdAhead);\n"
            "            if ((crossed_block || was_cold_ahead) && pos > 0 &&\n"
            "                (pos & (herd::saw4::kHotTailBlock - 1)) != 0) {\n"
            "                if (snap.q4->device_ != prev_dev) {\n"
            "                    ck(cudaSetDevice(snap.q4->device_), \"Q4 hot-tail load_state set device\");\n"
            "                }",
        ),
    ),
)


# ============================================================================
# Part 5: Algorithm G CCT Matrix & 7 Constructive Fatal Witnesses (W1..W7)
# ============================================================================

@dataclass(frozen=True)
class CctRow:
    cid: str
    reqs: Tuple[str, ...]
    tco: bool
    ext_active: bool
    caller_dev: int
    scenario: Callable[[DualGpuHotTailSim], None]
    check_seq: int
    exp_states: Tuple[int, int]  # (gpu0_state, gpu1_state) for check_seq
    exp_load_restores: Tuple[int, int]  # exact load_state_restore_calls on (gpu0, gpu1)
    min_total_restores: Tuple[int, int] = (0, 0)


def _sc_r1_reset_after_cold(sim: DualGpuHotTailSim) -> None:
    sim.prefill_cold(0, 50, req_id=1)
    sim.reset()


def _sc_r2_load_1023_after_1152(sim: DualGpuHotTailSim) -> None:
    sim.prefill_cold(0, 1023, req_id=1)
    sim.save_mark(0, mark_id=1023)
    sim.musa_sym_pp_eval(0, req_id=1, mode="eager")  # pos=1024
    # Advance to 1152 overwriting ring slots [0..127] with new req_id=2 data
    for _ in range(128):
        sim.musa_sym_pp_eval(0, req_id=2, mode="graph_replay")
    sim.load_state(1023, mark_id=1023)


def _sc_r2_aligned_64_no_restore_still_sync(sim: DualGpuHotTailSim) -> None:
    sim.prefill_cold(0, 128, req_id=1)
    sim.save_mark(0, mark_id=128)
    sim.prefill_cold(0, 70, req_id=1)  # pos=198, COLD_AHEAD
    sim.load_state(128, mark_id=128)   # aligned boundary -> 0 restores, MUST still set SYNC!


def _sc_r2_r3_doc1024_dup_full_chain(sim: DualGpuHotTailSim) -> None:
    # Exact reproduction of reg_b2_doc1024_dup:
    # 1) g1_doc1024 prefill 1023 -> mark(1023) -> eval(1023) -> 128 decode steps (pos=1152)
    sim.prefill_cold(0, 1023, req_id=1)
    sim.save_mark(0, mark_id=1023)
    sim.musa_sym_pp_eval(0, req_id=1, mode="graph_capture")  # pos=1024 (64-boundary)
    sim.copy_seq(0, 1)  # Slot 0 gets clean 1024
    for _ in range(128):
        sim.musa_sym_pp_eval(0, req_id=9, mode="graph_replay")  # overwrites hot_tail[0..127]
    # 2) Conversations::resume hits mark(1023) -> load_state(1023)
    sim.load_state(1023, mark_id=1023)
    # 3) BGEN 1 evaluates final prompt token tok[1023] via Graph Replay -> archives [960..1023]
    sim.musa_sym_pp_eval(0, req_id=1, mode="graph_replay")
    sim.copy_seq(0, 2)  # Slot 1
    # 4) bgen batch step reads cold SAW4 for both Slot 0 (seq=1) and Slot 1 (seq=2)
    sim.bgen_batch_step([1, 2], [1, 1])


def _sc_r2_prefill1024_eval1024_load1023(sim: DualGpuHotTailSim) -> None:
    # Build mark(1023) on seq=0, then prefill 1 more token to 1024 (COLD_AHEAD) and copy_seq(0, 1):
    # copy_seq skips hot memcpy on COLD_AHEAD, so seq=1 has ALL-ZERO hot_tail[0..127] at pos=1024!
    # Next eval(1024) on seq=1 writes only slot 0 (pos=1025, HOT_AHEAD, old_pos <= 960 + 128!).
    # Then load_state(1023) on seq=1 followed by eval(1023) archives hot_tail[64..126] into cold [960..1022]!
    sim.prefill_cold(0, 1023, req_id=1)
    sim.save_mark(0, mark_id=1023)
    sim.prefill_cold(0, 1, req_id=1)  # seq=0 pos=1024, COLD_AHEAD
    sim.copy_seq(0, 1)                # seq=1 pos=1024, COLD_AHEAD, hot_tail[64..126] is ALL ZERO!
    sim.musa_sym_pp_eval(1, req_id=1, mode="graph_replay")  # seq=1 pos=1025, HOT_AHEAD (writes slot 0 only)
    sim.load_state(1023, mark_id=1023)  # seq=1 bound: old_pos=1025 <= 960+128!
    sim.musa_sym_pp_eval(1, req_id=1, mode="graph_replay")  # archives [960..1023]


def _sc_r2_throw_then_valid_load(sim: DualGpuHotTailSim) -> None:
    # Advance to pos=1152 in HOT_AHEAD (normal decode) so hot_tail holds req_id=2 garbage;
    # trigger SimLogicError on invalid pos=-1; then run valid load_state(1023) + eval(1023).
    sim.prefill_cold(0, 1023, req_id=1)
    sim.save_mark(0, mark_id=1023)
    sim.musa_sym_pp_eval(0, req_id=1, mode="eager")  # pos=1024
    for _ in range(128):
        sim.musa_sym_pp_eval(0, req_id=2, mode="graph_replay")  # pos=1152, HOT_AHEAD
    try:
        sim.load_state(-1, None)
    except SimLogicError:
        pass
    sim.load_state(1023, mark_id=1023)
    sim.musa_sym_pp_eval(0, req_id=1, mode="graph_replay")


def _sc_r3_cold_to_eval_graph_capture_and_replay(sim: DualGpuHotTailSim) -> None:
    sim.prefill_cold(0, 1000, req_id=1)  # pos=1000, COLD_AHEAD, hot_tail ZERO
    sim.musa_sym_pp_eval(0, req_id=1, mode="graph_capture")  # pos=1001
    sim.musa_sym_pp_eval(0, req_id=1, mode="graph_replay")   # pos=1002


def _sc_r4_cold_to_window_graph_capture_and_replay(sim: DualGpuHotTailSim) -> None:
    sim.prefill_cold(0, 1000, req_id=1)  # pos=1000, COLD_AHEAD, hot_tail ZERO
    sim.musa_sym_pp_window(0, 2, req_id=1, mode="graph_capture")  # pos=1002
    sim.musa_sym_pp_window(0, 3, req_id=1, mode="graph_replay")   # pos=1005


def _sc_r1_r3_reset_then_new_req_batch(sim: DualGpuHotTailSim) -> None:
    sim.prefill_cold(0, 100, req_id=1)  # leaves both cards COLD_AHEAD
    sim.reset()
    # Request 2: single-seq Graph Replay advances 0 -> 50, then switches to batch_step
    for _ in range(50):
        sim.musa_sym_pp_eval(0, req_id=2, mode="graph_replay")
    sim.bgen_batch_step([0], [2])


CCT_TABLE: Tuple[CctRow, ...] = (
    CctRow("C01_R1_tco_extF_dev0", ("R1",), True, False, 0, _sc_r1_reset_after_cold, 0, (SYNC, SYNC), (0, 0)),
    CctRow("C02_R1_notco_extT_dev1", ("R1",), False, True, 1, _sc_r1_reset_after_cold, 0, (SYNC, SYNC), (0, 0)),
    CctRow("C03_R2_tco_dev0_1023", ("R2", "R3"), True, False, 0, _sc_r2_load_1023_after_1152, 0, (SYNC, SYNC), (1, 1)),
    CctRow("C04_R2_tco_dev1_1023", ("R2", "R3"), True, False, 1, _sc_r2_load_1023_after_1152, 0, (SYNC, SYNC), (1, 1)),
    CctRow("C05_R2_notco_dev1_zero_dup", ("R2", "R3"), False, False, 1, _sc_r2_load_1023_after_1152, 0, (SYNC, SYNC), (1, 1)),
    CctRow("C06_R2_aligned64_sync_only", ("R2",), True, False, 1, _sc_r2_aligned_64_no_restore_still_sync, 0, (SYNC, SYNC), (0, 0)),
    CctRow("C07_R2R3_doc1024_dup_tco_dev1", ("R2", "R3"), True, False, 1, _sc_r2_r3_doc1024_dup_full_chain, 0, (HOT_AHEAD, HOT_AHEAD), (1, 1)),
    CctRow("C08_R2R3_prefill1024_load1023_tco", ("R2", "R3"), True, False, 0, _sc_r2_prefill1024_eval1024_load1023, 1, (HOT_AHEAD, HOT_AHEAD), (1, 1)),
    CctRow("C09_R2R3_throw_recovery_tco", ("R2", "R3"), True, False, 1, _sc_r2_throw_then_valid_load, 0, (HOT_AHEAD, HOT_AHEAD), (1, 1)),
    CctRow("C10_R3_cold_eval_capture_replay", ("R3",), True, False, 0, _sc_r3_cold_to_eval_graph_capture_and_replay, 0, (HOT_AHEAD, HOT_AHEAD), (0, 0), (1, 1)),
    CctRow("C11_R4_cold_window_capture_replay", ("R4",), True, False, 1, _sc_r4_cold_to_window_graph_capture_and_replay, 0, (HOT_AHEAD, HOT_AHEAD), (0, 0), (1, 1)),
    CctRow("C12_R1R3_reset_then_req2_batch", ("R1", "R3"), True, False, 0, _sc_r1_r3_reset_then_new_req_batch, 0, (COLD_AHEAD, COLD_AHEAD), (0, 0)),
)


# ============================================================================
# Part 6: Unit Test Suites (Behavioral CCT + W1..W7 + Meta-QA + Live Repo)
# ============================================================================

class TestWaveM10R4BehavioralAndWitnesses(unittest.TestCase):
    def test_01_cct_matrix_all_12_rows_clean(self) -> None:
        """All 12 Algorithm-G CCT rows must pass with 0 corruption, exact states, exact load_state restores, and caller_dev preserved."""
        for row in CCT_TABLE:
            with self.subTest(cid=row.cid, reqs=row.reqs):
                sim = DualGpuHotTailSim(
                    tco=row.tco, extensions_active=row.ext_active, caller_dev=row.caller_dev
                )
                row.scenario(sim)
                self.assertEqual(sim.attention_corruptions, [], f"{row.cid}: corruptions={sim.attention_corruptions}")
                self.assertEqual(
                    (sim.cards[0].seq_state[row.check_seq], sim.cards[1].seq_state[row.check_seq]),
                    row.exp_states,
                    f"{row.cid}: unexpected final seq_state",
                )
                self.assertEqual(
                    (sim.cards[0].load_state_restore_calls, sim.cards[1].load_state_restore_calls),
                    row.exp_load_restores,
                    f"{row.cid}: unexpected load_state restore counts (duplicate or missing restore!)",
                )
                self.assertGreaterEqual(sim.cards[0].restore_calls, row.min_total_restores[0])
                self.assertGreaterEqual(sim.cards[1].restore_calls, row.min_total_restores[1])
                self.assertEqual(sim.current_device, row.caller_dev, f"{row.cid}: leaked CUDA device")
                self.assertEqual(sim._reset_depth, 0)
                self.assertEqual(sim._load_state_depth, 0)

    def test_02_witness_w1_reg_b2_doc1024_dup_tco_gpu1_corruption(self) -> None:
        """W1: `reg_b2_doc1024_dup` — without load_state chain walk, GPU1 cold SAW4 [960..1022] is 63/63 corrupted; fixed is 0/63."""
        buggy = DualGpuHotTailSim(
            tco=True, extensions_active=False, caller_dev=1, faults=FaultInjection(no_load_state_chain_walk=True)
        )
        _sc_r2_r3_doc1024_dup_full_chain(buggy)
        self.assertEqual(buggy.count_cold_mismatches(0, 2, 960, 1023), 0, "GPU0 should stay clean")
        self.assertEqual(
            buggy.count_cold_mismatches(1, 2, 960, 1023),
            63,
            "Buggy TCO load_state MUST corrupt all 63 rows [960..1022] on GPU1 Slot 1!",
        )
        self.assertGreater(len(buggy.attention_corruptions), 0)

        fixed = DualGpuHotTailSim(tco=True, extensions_active=False, caller_dev=1)
        _sc_r2_r3_doc1024_dup_full_chain(fixed)
        self.assertEqual(fixed.count_cold_mismatches(0, 2, 0, 1024), 0)
        self.assertEqual(fixed.count_cold_mismatches(1, 2, 0, 1024), 0)
        self.assertEqual(fixed.attention_corruptions, [])

    def test_03_witness_w2_prefill1024_eval1024_load1023_128_skip_trap(self) -> None:
        """W2: Skipping crossed_block when old_pos <= pos_block + 128 zeros all 63 cold rows [960..1022] on BOTH cards."""
        buggy = DualGpuHotTailSim(
            tco=True, faults=FaultInjection(skip_crossed_block_within_128=True)
        )
        _sc_r2_prefill1024_eval1024_load1023(buggy)
        self.assertEqual(buggy.count_cold_mismatches(0, 1, 960, 1023), 63)
        self.assertEqual(buggy.count_cold_mismatches(1, 1, 960, 1023), 63)

        fixed = DualGpuHotTailSim(tco=True)
        _sc_r2_prefill1024_eval1024_load1023(fixed)
        self.assertEqual(fixed.count_cold_mismatches(0, 1, 0, 1024), 0)
        self.assertEqual(fixed.count_cold_mismatches(1, 1, 0, 1024), 0)
        self.assertEqual(fixed.attention_corruptions, [])

    def test_04_witness_w3_load_state_exception_non_raii_depth_leak(self) -> None:
        """W3: Non-RAII `--depth` leaks depth=1 on SimLogicError, permanently disabling ALL future load_state restores."""
        buggy = DualGpuHotTailSim(
            tco=True, faults=FaultInjection(non_raii_load_state_depth=True)
        )
        _sc_r2_throw_then_valid_load(buggy)
        self.assertEqual(buggy._load_state_depth, 1)
        self.assertEqual(buggy.cards[0].load_state_restore_calls, 0)
        self.assertEqual(buggy.cards[1].load_state_restore_calls, 0)
        self.assertEqual(buggy.count_cold_mismatches(0, 0, 960, 1023), 63)
        self.assertEqual(buggy.count_cold_mismatches(1, 0, 960, 1023), 63)

        fixed = DualGpuHotTailSim(tco=True)
        _sc_r2_throw_then_valid_load(fixed)
        self.assertEqual(fixed._load_state_depth, 0)
        self.assertEqual((fixed.cards[0].load_state_restore_calls, fixed.cards[1].load_state_restore_calls), (1, 1))
        self.assertEqual(fixed.attention_corruptions, [])

    def test_05_witness_w4_non_tco_zero_duplicate_restore(self) -> None:
        """W4: Under TCO=False (non-tail-call build), depth guard ensures GPU1 restores ONCE, not twice."""
        buggy = DualGpuHotTailSim(tco=False, faults=FaultInjection(no_load_state_is_top=True))
        _sc_r2_load_1023_after_1152(buggy)
        self.assertEqual(buggy.cards[1].load_state_restore_calls, 2, "Without is_top guard, GPU1 double-restores!")

        fixed = DualGpuHotTailSim(tco=False)
        _sc_r2_load_1023_after_1152(fixed)
        self.assertEqual((fixed.cards[0].load_state_restore_calls, fixed.cards[1].load_state_restore_calls), (1, 1))

    def test_06_witness_w5_eval_and_window_graph_capture_replay_swallow_cold_ahead(self) -> None:
        """W5: Missing prepare_single in musa_sym_pp_eval or musa_sym_pp_window corrupts first Graph Capture & Replay steps."""
        for label, fault, scenario in (
            ("eval_both_missing", FaultInjection(eval_skip_prepare_single=True), _sc_r3_cold_to_eval_graph_capture_and_replay),
            ("eval_e1_missing", FaultInjection(eval_skip_e1_prepare_single=True), _sc_r3_cold_to_eval_graph_capture_and_replay),
            ("window_both_missing", FaultInjection(window_skip_prepare_single=True), _sc_r4_cold_to_window_graph_capture_and_replay),
            ("window_e1_missing", FaultInjection(window_skip_e1_prepare_single=True), _sc_r4_cold_to_window_graph_capture_and_replay),
        ):
            with self.subTest(case=label):
                buggy = DualGpuHotTailSim(tco=True, faults=fault)
                scenario(buggy)
                self.assertGreater(len(buggy.attention_corruptions), 0, f"{label} must trigger corruption")
                self.assertTrue(any("dev=1" in m for m in buggy.attention_corruptions))

                fixed = DualGpuHotTailSim(tco=True)
                scenario(fixed)
                self.assertEqual(fixed.attention_corruptions, [])
                self.assertEqual((fixed.cards[0].restore_calls, fixed.cards[1].restore_calls), (1, 1))

    def test_07_witness_w6_reset_tco_gpu1_stale_cold_ahead_corruption(self) -> None:
        """W6: reset() skipping GPU1 under TCO=True (or running after extensions_active) loses req 2 GPU1 hot tail."""
        for label, fault in (
            ("no_reset_chain_walk", FaultInjection(no_reset_chain_walk=True)),
            ("reset_after_ext_guard", FaultInjection(reset_after_ext_guard=True)),
        ):
            with self.subTest(case=label):
                buggy = DualGpuHotTailSim(tco=True, extensions_active=False, faults=fault)
                buggy.prefill_cold(0, 100, req_id=1)
                buggy.reset()
                self.assertEqual(buggy.cards[1].seq_state[0], COLD_AHEAD)
                # Request 2 advances 50 tokens via Graph Replay (state stays COLD_AHEAD on GPU1!)
                # then switches to batch_step -> prepare_batch skips flush because state == COLD_AHEAD!
                for _ in range(50):
                    buggy._run_q4attn_step(buggy.cards[0], 0, 1, req_id=2, mode="graph_replay")
                    buggy._run_q4attn_step(buggy.cards[1], 0, 1, req_id=2, mode="graph_replay")
                buggy.bgen_batch_step([0], [2])
                self.assertEqual(buggy.count_cold_mismatches(1, 0, 0, 50), 50)

        fixed = DualGpuHotTailSim(tco=True, extensions_active=False)
        _sc_r1_r3_reset_then_new_req_batch(fixed)
        self.assertEqual(fixed.count_cold_mismatches(0, 0, 0, 50), 0)
        self.assertEqual(fixed.count_cold_mismatches(1, 0, 0, 50), 0)
        self.assertEqual(fixed.attention_corruptions, [])

    def test_08_witness_w7_stale_prev_dev_wrong_device_launch(self) -> None:
        """W7: Comparing against stale `prev_dev` (without updating `cur_dev`) launches GPU1 restore while device==0!"""
        buggy = DualGpuHotTailSim(
            tco=True, caller_dev=1, faults=FaultInjection(stale_prev_dev_no_cur_dev=True)
        )
        with self.assertRaises(WrongDeviceError):
            _sc_r2_load_1023_after_1152(buggy)

        fixed = DualGpuHotTailSim(tco=True, caller_dev=1)
        _sc_r2_load_1023_after_1152(fixed)
        self.assertEqual(fixed.current_device, 1)
        self.assertEqual(fixed.attention_corruptions, [])


class TestWaveM10R4MetaQAClosedLoop(unittest.TestCase):
    def test_01_golden_style_a_zero_false_positives(self) -> None:
        findings = audit_m10r4_sources(GOLDEN_STYLE_A_CUDA, GOLDEN_STYLE_A_MOE)
        self.assertEqual(findings, [], f"Golden Style A false positives: {findings}")

    def test_02_golden_style_b_heterogeneous_zero_false_positives(self) -> None:
        findings = audit_m10r4_sources(GOLDEN_STYLE_B_CUDA, GOLDEN_STYLE_B_MOE)
        self.assertEqual(findings, [], f"Golden Style B false positives: {findings}")

    def test_03_all_28_adversarial_mutants_killed_by_exact_rule_id(self) -> None:
        self.assertGreaterEqual(len(ADVERSARIAL_MUTANTS), 28)
        for mc in ADVERSARIAL_MUTANTS:
            with self.subTest(mutant=mc.mid, expected_rule=mc.expected_rule):
                cuda_s = mc.mutate(GOLDEN_STYLE_A_CUDA) if mc.target == "cuda" else GOLDEN_STYLE_A_CUDA
                moe_s = mc.mutate(GOLDEN_STYLE_A_MOE) if mc.target == "moe" else GOLDEN_STYLE_A_MOE
                findings = audit_m10r4_sources(cuda_s, moe_s)
                got_rules: Set[str] = {f.rule_id for f in findings}
                self.assertIn(
                    mc.expected_rule,
                    got_rules,
                    f"Mutant {mc.mid} ESCAPED! expected={mc.expected_rule}, got={findings}",
                )


class TestWaveM10R4LiveRepoContractAudit(unittest.TestCase):
    def test_live_repo_satisfies_r1_to_r4(self) -> None:
        cuda_src = SEAMS_CUDA_PATH.read_text(encoding="utf-8")
        moe_src = MOE_SEAMS_PATH.read_text(encoding="utf-8")
        findings = audit_m10r4_sources(cuda_src, moe_src)
        self.assertEqual(
            findings,
            [],
            "Wave M10-R4 live repo contract violations:\n"
            + "\n".join(f"  - [{f.rule_id}] {f.detail}" for f in findings),
        )


if __name__ == "__main__":
    unittest.main()
