#!/usr/bin/env python3
"""Wave E-Sym: Symmetric Dual MTT S80 (PP-Dense 20+20 + Tik-Tok + EP=2) adversarial contract tests.

Covers:
1. Tik-Tok continuous interleaved pipeline state-machine & 2-slot double-buffered mailbox oracle
   across constrained combinatorial subsets of:
     - batch width B in {1, 2, 3, 4}
     - unequal max_new lengths, min_len=1 boundaries, early EOS, max_context ceiling
     - mid-flight BSTOP (targeting GPU1 in-flight slot, GPU0 in-flight slot, or competing with max_new)
     - mid-flight stdin preemption drain + re-entrant resume across consecutive turns
     - strict invariants: w_slot != r_slot, zero overwrite of unread mailbox, monotonic seq_tx/seq_rx
       with zero leaked flags on drain (seq_tx == seq_rx), bit-exact token/pos/held/KV parity vs
       sequential reference engine, and genuine dual-GPU overlap beats for B >= 2.
2. Dual MTT S80 (mp_21, mtgpu 5.2.0 / MUSA 4.3) hardware-law & source-contract audit:
     - musa_sym_pp.{hpp,hip} exist, strict #if defined(__MUSA_BUILD__) isolation + non-MUSA stubs,
       wired into decode.cu under __MUSA_BUILD__
     - zero calls to driver-broken / unsupported APIs (musa/mu/cudaMemcpyPeer*, __activemask,
       __nanosleep, muStreamWaitValue*, muStreamWriteValue*, peer-pointer atomics)
     - required 2-Engine Tell-Not-Ask primitives: dedicated DMA stream + DeviceToDevice async copy +
       same-device Event fork/join + clock64() backoff wait_flag + 2-slot mailbox + peer access
     - error-hygiene & BO-leak prevention: GetLastError() cleanup on musa_tp2.hip shadow-graph
       failure paths; atexit + set_terminate dual-GPU cleanup hooks & device restore in musa_sym_pp.hip
     - architectural seams: step_picks_ propagation to next_, GPU0 whole-pass MUSA Graph,
       Engine::open dual-card pairing, HERD_MUSA_SYM_PP + Stage 2 symmetric 128+128 EP=2 hooks.
3. Adversarial negative self-checks proving every check catches real DevOps shortcuts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import pathlib
import re
import sys
from typing import Callable, Optional

ROOT = pathlib.Path(__file__).resolve().parents[3]


# ============================================================================
# Part 1: Deterministic Stateful Sequential Oracle & 2-Slot Tik-Tok Simulator
# ============================================================================

EOS_TOKEN = 2


def mix_hash(tag: str, *vals: object) -> int:
    h = hashlib.blake2b(digest_size=8)
    h.update(tag.encode("ascii"))
    for v in vals:
        h.update(b"|")
        h.update(str(v).encode("ascii"))
    return int.from_bytes(h.digest(), "little")


@dataclass
class SlotState:
    slot_id: int
    next_tok: int
    max_new: int
    held: list[int]
    produced: int = 0
    active: bool = True
    stop: bool = False
    finish_reason: Optional[str] = None
    emitted: list[int] = field(default_factory=list)

    def clone(self) -> "SlotState":
        return SlotState(
            slot_id=self.slot_id,
            next_tok=self.next_tok,
            max_new=self.max_new,
            held=list(self.held),
            produced=self.produced,
            active=self.active,
            stop=self.stop,
            finish_reason=self.finish_reason,
            emitted=list(self.emitted),
        )


@dataclass
class ActivationPacket:
    group_tag: str
    seq_ids: tuple[int, ...]
    positions: tuple[int, ...]
    input_tokens: tuple[int, ...]
    hidden: tuple[int, ...]


class TwoSlotMailbox:
    """Exact model of GPU0 -> GPU1 2-slot double-buffered DMA/BAR2 mailbox."""

    def __init__(self) -> None:
        self.inbox: list[Optional[ActivationPacket]] = [None, None]
        self.flag: list[int] = [0, 0]
        self.seq_tx: list[int] = [0, 0]
        self.seq_rx: list[int] = [0, 0]
        self.in_use_by_gpu1: Optional[int] = None
        self.writes_total: int = 0
        self.reads_total: int = 0

    def gpu0_push(self, slot: int, pkt: ActivationPacket) -> None:
        assert slot in (0, 1), f"invalid mailbox slot {slot}"
        if self.in_use_by_gpu1 == slot:
            raise AssertionError(
                f"MAILBOX HAZARD: GPU0 writing slot {slot} while GPU1 is reading slot {slot}!"
            )
        if self.flag[slot] != self.seq_rx[slot]:
            raise AssertionError(
                f"MAILBOX OVERWRITE: slot {slot} still unread "
                f"(flag={self.flag[slot]} != seq_rx={self.seq_rx[slot]})!"
            )
        self.inbox[slot] = pkt
        self.seq_tx[slot] += 1
        self.flag[slot] = self.seq_tx[slot]
        self.writes_total += 1

    def gpu1_begin_read(self, slot: int) -> ActivationPacket:
        assert slot in (0, 1), f"invalid mailbox slot {slot}"
        want = self.seq_rx[slot] + 1
        if self.flag[slot] != want:
            raise AssertionError(
                f"MAILBOX FLAG MISMATCH on slot {slot}: flag={self.flag[slot]}, want={want}"
            )
        pkt = self.inbox[slot]
        if pkt is None:
            raise AssertionError(f"MAILBOX EMPTY on slot {slot} despite flag={self.flag[slot]}")
        self.in_use_by_gpu1 = slot
        return pkt

    def gpu1_end_read(self, slot: int) -> None:
        assert self.in_use_by_gpu1 == slot
        self.seq_rx[slot] += 1
        self.in_use_by_gpu1 = None
        self.reads_total += 1

    def assert_drained(self) -> None:
        for s in (0, 1):
            if self.seq_tx[s] != self.seq_rx[s] or self.flag[s] != self.seq_rx[s]:
                raise AssertionError(
                    f"MAILBOX LEAK on slot {s}: seq_tx={self.seq_tx[s]}, "
                    f"flag={self.flag[s]}, seq_rx={self.seq_rx[s]}"
                )
        assert self.in_use_by_gpu1 is None


class CardHalfEngine:
    """Stateful half-model (GPU0: L0..19, GPU1: L20..39 + lm_head)."""

    def __init__(self, card_id: int, max_context: int, eos_schedule: dict[tuple[int, int], int]) -> None:
        self.card_id = card_id
        self.max_context = max_context
        self.eos_schedule = eos_schedule
        self.pos: dict[int, int] = {}
        self.kv_sig: dict[int, int] = {}

    def init_seq(self, seq_id: int, init_pos: int) -> None:
        self.pos[seq_id] = init_pos
        self.kv_sig[seq_id] = mix_hash(f"init_c{self.card_id}", seq_id, init_pos)

    def run_gpu0_layers(self, seq_ids: list[int], tokens: list[int], group_tag: str) -> ActivationPacket:
        assert self.card_id == 0
        positions: list[int] = []
        hiddens: list[int] = []
        for sid, tok in zip(seq_ids, tokens):
            p = self.pos[sid]
            if p + 1 > self.max_context:
                raise AssertionError(f"GPU0 context overflow: seq={sid} pos={p} max={self.max_context}")
            kv_new = mix_hash("gpu0_kv", self.kv_sig[sid], sid, p, tok)
            self.kv_sig[sid] = kv_new
            self.pos[sid] = p + 1
            positions.append(p)
            hiddens.append(mix_hash("gpu0_r", kv_new, sid, p, tok))
        return ActivationPacket(
            group_tag=group_tag,
            seq_ids=tuple(seq_ids),
            positions=tuple(positions),
            input_tokens=tuple(tokens),
            hidden=tuple(hiddens),
        )

    def run_gpu1_layers_and_pick(self, pkt: ActivationPacket) -> list[int]:
        assert self.card_id == 1
        picked: list[int] = []
        for sid, p_in, tok_in, h0 in zip(pkt.seq_ids, pkt.positions, pkt.input_tokens, pkt.hidden):
            p = self.pos[sid]
            if p != p_in:
                raise AssertionError(f"GPU1 pos desync: seq={sid} gpu1_pos={p} != gpu0_pos={p_in}")
            if p + 1 > self.max_context:
                raise AssertionError(f"GPU1 context overflow: seq={sid} pos={p} max={self.max_context}")
            kv_new = mix_hash("gpu1_kv", self.kv_sig[sid], sid, p, h0)
            self.kv_sig[sid] = kv_new
            self.pos[sid] = p + 1
            if (sid, p) in self.eos_schedule:
                out_tok = self.eos_schedule[(sid, p)]
            else:
                raw = mix_hash("lm_head", kv_new, h0, tok_in) % 50000
                out_tok = raw if raw != EOS_TOKEN else raw + 1
            picked.append(out_tok)
        return picked


def emit_slot_token(sl: SlotState, fed_tok: int, out_tok: int, max_context: int) -> None:
    """Exact mirror of main.cpp:1426-1461 emit + held + BDONE rules."""
    sl.held.append(fed_tok)
    sl.produced += 1
    sl.emitted.append(out_tok)
    reason: Optional[str] = None
    if out_tok == EOS_TOKEN:
        reason = "stop"
    elif sl.stop:
        reason = "cancel"
    elif sl.produced >= sl.max_new:
        reason = "length"
    elif len(sl.held) + 2 > max_context:
        reason = "length"
    if reason is not None:
        sl.active = False
        sl.finish_reason = reason
    sl.next_tok = out_tok


@dataclass
class SimOutcome:
    slots: list[SlotState]
    pos_e0: dict[int, int]
    pos_e1: dict[int, int]
    kv_e0: dict[int, int]
    kv_e1: dict[int, int]
    overlap_beats: int
    serial_steps: int
    mailbox_writes: int
    mailbox_reads: int


def run_sequential_oracle(
    init_slots: list[SlotState],
    max_context: int,
    eos_schedule: dict[tuple[int, int], int],
    bstop_events: dict[int, list[int]],
) -> SimOutcome:
    """Reference sequential engine matching upstream main.cpp step() semantics per slot."""
    slots = [s.clone() for s in init_slots]
    e0 = CardHalfEngine(0, max_context, eos_schedule)
    e1 = CardHalfEngine(1, max_context, eos_schedule)
    slot_steps = {s.slot_id: 0 for s in slots}
    for s in slots:
        e0.init_seq(s.slot_id, len(s.held))
        e1.init_seq(s.slot_id, len(s.held))

    serial_steps = 0
    while any(s.active for s in slots):
        active_now = [s for s in slots if s.active]
        for s in active_now:
            st_k = slot_steps[s.slot_id]
            if st_k in bstop_events and s.slot_id in bstop_events[st_k]:
                s.stop = True
        sids = [s.slot_id for s in active_now]
        toks = [s.next_tok for s in active_now]
        pkt = e0.run_gpu0_layers(sids, toks, "seq")
        out_toks = e1.run_gpu1_layers_and_pick(pkt)
        for s, ftok, otok in zip(active_now, toks, out_toks):
            emit_slot_token(s, ftok, otok, max_context)
            slot_steps[s.slot_id] += 1
        serial_steps += 1

    return SimOutcome(
        slots=slots,
        pos_e0=dict(e0.pos),
        pos_e1=dict(e1.pos),
        kv_e0=dict(e0.kv_sig),
        kv_e1=dict(e1.kv_sig),
        overlap_beats=0,
        serial_steps=serial_steps,
        mailbox_writes=0,
        mailbox_reads=0,
    )


class TikTokRunner:
    """Reference 2-slot double-buffered continuous interleaved Tik-Tok state machine."""

    def __init__(
        self,
        init_slots: list[SlotState],
        max_context: int,
        eos_schedule: dict[tuple[int, int], int],
        *,
        bug_single_mailbox_slot: bool = False,
        bug_skip_drain_on_interrupt: bool = False,
        bug_force_serial: bool = False,
        bug_skip_max_context: bool = False,
    ) -> None:
        self.slots = [s.clone() for s in init_slots]
        self.max_context = max_context
        self.e0 = CardHalfEngine(0, max_context, eos_schedule)
        self.e1 = CardHalfEngine(1, max_context, eos_schedule)
        for s in self.slots:
            self.e0.init_seq(s.slot_id, len(s.held))
            self.e1.init_seq(s.slot_id, len(s.held))
        self.mb = TwoSlotMailbox()
        self.slot_steps: dict[int, int] = {s.slot_id: 0 for s in self.slots}
        self.overlap_beats = 0
        self.serial_steps = 0
        self.next_mb_slot = 0
        self.bug_single_mailbox_slot = bug_single_mailbox_slot
        self.bug_skip_drain_on_interrupt = bug_skip_drain_on_interrupt
        self.bug_force_serial = bug_force_serial
        self.bug_skip_max_context = bug_skip_max_context

    def _alloc_mb_slot(self) -> int:
        if self.bug_single_mailbox_slot:
            return 0
        s = self.next_mb_slot
        self.next_mb_slot ^= 1
        return s

    def _emit_group(self, grp: list[SlotState], fed_toks: list[int], out_toks: list[int]) -> None:
        for sl, ftok, otok in zip(grp, fed_toks, out_toks):
            if self.bug_skip_max_context:
                emit_slot_token(sl, ftok, otok, 10**9)
            else:
                emit_slot_token(sl, ftok, otok, self.max_context)
            self.slot_steps[sl.slot_id] += 1

    def _apply_bstop(self, grp: list[SlotState], bstop_events: dict[int, list[int]]) -> None:
        for sl in grp:
            k = self.slot_steps[sl.slot_id]
            if k in bstop_events and sl.slot_id in bstop_events[k]:
                sl.stop = True

    def run_until_interrupt_or_done(
        self,
        bstop_events: dict[int, list[int]],
        interrupt_after_beats: Optional[int] = None,
    ) -> None:
        beats_done = 0
        while True:
            active = [s for s in self.slots if s.active]
            if not active:
                break
            if interrupt_after_beats is not None and beats_done >= interrupt_after_beats:
                break

            if len(active) < 2 or self.bug_force_serial:
                self._apply_bstop(active, bstop_events)
                sids = [s.slot_id for s in active]
                toks = [s.next_tok for s in active]
                pkt = self.e0.run_gpu0_layers(sids, toks, "solo")
                out_toks = self.e1.run_gpu1_layers_and_pick(pkt)
                self._emit_group(active, toks, out_toks)
                self.serial_steps += 1
                beats_done += 1
                continue

            mid = (len(active) + 1) // 2
            groups = [active[:mid], active[mid:]]

            # Prime beat: GPU0 runs Group 0 (L0..19) and pushes into mailbox slot w_slot
            g0 = [s for s in groups[0] if s.active]
            self._apply_bstop(g0, bstop_events)
            g0_sids = [s.slot_id for s in g0]
            g0_toks = [s.next_tok for s in g0]
            w_slot = self._alloc_mb_slot()
            pkt0 = self.e0.run_gpu0_layers(g0_sids, g0_toks, "G0")
            self.mb.gpu0_push(w_slot, pkt0)

            inflight_grp: list[SlotState] = g0
            inflight_toks: list[int] = g0_toks
            inflight_mb_slot: int = w_slot
            next_group_idx = 1

            while True:
                partner = [s for s in groups[next_group_idx] if s.active]
                must_drain = (
                    (interrupt_after_beats is not None and beats_done >= interrupt_after_beats)
                    or not partner
                )
                if must_drain:
                    if self.bug_skip_drain_on_interrupt:
                        return
                    pkt_in = self.mb.gpu1_begin_read(inflight_mb_slot)
                    out_toks = self.e1.run_gpu1_layers_and_pick(pkt_in)
                    self.mb.gpu1_end_read(inflight_mb_slot)
                    self._emit_group(inflight_grp, inflight_toks, out_toks)
                    beats_done += 1
                    self.mb.assert_drained()
                    break

                # TRUE DUAL-GPU OVERLAP BEAT: GPU1 reads r_slot while GPU0 computes partner & pushes w_slot
                r_slot = inflight_mb_slot
                w_slot = self._alloc_mb_slot()
                pkt_gpu1 = self.mb.gpu1_begin_read(r_slot)

                self._apply_bstop(partner, bstop_events)
                p_sids = [s.slot_id for s in partner]
                p_toks = [s.next_tok for s in partner]
                pkt_gpu0 = self.e0.run_gpu0_layers(p_sids, p_toks, f"G{next_group_idx}")
                self.mb.gpu0_push(w_slot, pkt_gpu0)

                out_toks = self.e1.run_gpu1_layers_and_pick(pkt_gpu1)
                self.mb.gpu1_end_read(r_slot)
                self._emit_group(inflight_grp, inflight_toks, out_toks)

                self.overlap_beats += 1
                beats_done += 1

                inflight_grp = partner
                inflight_toks = p_toks
                inflight_mb_slot = w_slot
                next_group_idx ^= 1

    def outcome(self) -> SimOutcome:
        self.mb.assert_drained()
        return SimOutcome(
            slots=[s.clone() for s in self.slots],
            pos_e0=dict(self.e0.pos),
            pos_e1=dict(self.e1.pos),
            kv_e0=dict(self.e0.kv_sig),
            kv_e1=dict(self.e1.kv_sig),
            overlap_beats=self.overlap_beats,
            serial_steps=self.serial_steps,
            mailbox_writes=self.mb.writes_total,
            mailbox_reads=self.mb.reads_total,
        )


@dataclass(frozen=True)
class TikTokCase:
    name: str
    max_news: tuple[int, ...]
    init_lens: tuple[int, ...]
    max_context: int = 128
    eos_at: tuple[tuple[int, int], ...] = ()
    bstop_at: tuple[tuple[int, int], ...] = ()
    interrupt_beats: tuple[int, ...] = ()
    expect_overlap: bool = True


TIKTOK_CASES: tuple[TikTokCase, ...] = (
    TikTokCase("B1_degenerate_no_tiktok", (8,), (10,), expect_overlap=False),
    TikTokCase("B2_equal_lengths", (8, 8), (12, 15)),
    TikTokCase("B2_unequal_5_16", (5, 16), (10, 10)),
    TikTokCase("B2_min_len_1_1", (1, 1), (8, 9), expect_overlap=True),
    TikTokCase("B2_min_len_1_6", (1, 6), (8, 9), expect_overlap=True),
    TikTokCase("B2_early_eos_slot0", (10, 10), (10, 10), eos_at=((0, 2),)),
    TikTokCase("B2_simultaneous_eos_both", (10, 10), (10, 10), eos_at=((0, 3), (1, 3))),
    TikTokCase("B2_max_context_ceiling", (10, 10), (10, 12), max_context=16),
    TikTokCase("B2_bstop_inflight_gpu1", (10, 10), (10, 10), bstop_at=((2, 0),)),
    TikTokCase("B2_bstop_gpu0_and_maxlen", (4, 10), (10, 10), bstop_at=((3, 1),)),
    TikTokCase("B2_stdin_interrupt_reentrant", (9, 9), (10, 10), interrupt_beats=(3,)),
    TikTokCase("B2_double_interrupt_parity_flip", (11, 7), (10, 12), interrupt_beats=(2, 3)),
    TikTokCase("B3_odd_partition_unequal_eos", (4, 9, 6), (8, 12, 10), eos_at=((2, 1),)),
    TikTokCase(
        "B4_quad_unequal_bstop_interrupt",
        (3, 7, 5, 11),
        (6, 8, 10, 12),
        bstop_at=((2, 1),),
        interrupt_beats=(4,),
    ),
)


def build_slots_and_schedules(
    case: TikTokCase,
) -> tuple[list[SlotState], dict[tuple[int, int], int], dict[int, list[int]]]:
    init_slots: list[SlotState] = []
    eos_sched: dict[tuple[int, int], int] = {}
    for idx, (mn, ilen) in enumerate(zip(case.max_news, case.init_lens)):
        held = [1000 + idx * 100 + j for j in range(ilen)]
        init_slots.append(SlotState(slot_id=idx, next_tok=500 + idx, max_new=mn, held=held, produced=0))
    for sid, step_off in case.eos_at:
        eos_sched[(sid, case.init_lens[sid] + step_off)] = EOS_TOKEN
    bstop_map: dict[int, list[int]] = {}
    for step_idx, sid in case.bstop_at:
        bstop_map.setdefault(step_idx, []).append(sid)
    return init_slots, eos_sched, bstop_map


def assert_tiktok_matches_oracle(case: TikTokCase, **runner_kwargs: bool) -> SimOutcome:
    init_slots, eos_sched, bstop_map = build_slots_and_schedules(case)
    ref = run_sequential_oracle(init_slots, case.max_context, eos_sched, bstop_map)

    runner = TikTokRunner(init_slots, case.max_context, eos_sched, **runner_kwargs)
    for ib in case.interrupt_beats:
        runner.run_until_interrupt_or_done(bstop_map, interrupt_after_beats=ib)
        runner.mb.assert_drained()
        assert runner.e0.pos == runner.e1.pos, (
            f"{case.name}: pos desync after interrupt yield: e0={runner.e0.pos} e1={runner.e1.pos}"
        )
    runner.run_until_interrupt_or_done(bstop_map, interrupt_after_beats=None)
    got = runner.outcome()

    assert got.pos_e0 == ref.pos_e0 and got.pos_e1 == ref.pos_e1, (
        f"{case.name}: pos mismatch got=({got.pos_e0},{got.pos_e1}) ref=({ref.pos_e0},{ref.pos_e1})"
    )
    assert got.kv_e0 == ref.kv_e0 and got.kv_e1 == ref.kv_e1, f"{case.name}: KV state divergence!"
    assert got.mailbox_writes == got.mailbox_reads, (
        f"{case.name}: mailbox write/read count mismatch ({got.mailbox_writes} vs {got.mailbox_reads})"
    )
    for gs, rs in zip(got.slots, ref.slots):
        assert not gs.active and not rs.active, f"{case.name}: slot {gs.slot_id} left active!"
        assert gs.emitted == rs.emitted, (
            f"{case.name}: slot {gs.slot_id} token mismatch got={gs.emitted} ref={rs.emitted}"
        )
        assert gs.held == rs.held, f"{case.name}: slot {gs.slot_id} held history mismatch"
        assert gs.produced == rs.produced, f"{case.name}: slot {gs.slot_id} produced count mismatch"
        assert gs.finish_reason == rs.finish_reason, (
            f"{case.name}: slot {gs.slot_id} finish_reason got={gs.finish_reason} ref={rs.finish_reason}"
        )
    if case.expect_overlap:
        assert got.overlap_beats > 0, (
            f"{case.name}: expected genuine dual-GPU Tik-Tok overlap beats > 0, got 0 (fell back to serial!)"
        )
    else:
        assert got.overlap_beats == 0 and got.mailbox_writes == 0, (
            f"{case.name}: B=1 should bypass 2-slot Tik-Tok mailbox (got overlap={got.overlap_beats})"
        )
    return got


def test_tiktok_state_machine_combinatorial() -> None:
    total_overlap = 0
    for case in TIKTOK_CASES:
        res = assert_tiktok_matches_oracle(case)
        total_overlap += res.overlap_beats
    print(
        f"PASS: Tik-Tok 2-slot mailbox state machine ({len(TIKTOK_CASES)}/{len(TIKTOK_CASES)} "
        f"combinatorial cases bit-exact vs sequential oracle, {total_overlap} overlap beats)"
    )


# ============================================================================
# Part 2: Dual MTT S80 Hardware-Law & Wave E-Sym Static Source Contract Audit
# ============================================================================

def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//.*", "", src)
    return src


def extract_function_body(code: str, fn_name: str) -> Optional[str]:
    m = re.search(rf"\b{re.escape(fn_name)}\s*\([^;{{}}]*\)[^{{;]*\{{", code)
    if not m:
        return None
    start = m.end() - 1
    depth = 0
    for i in range(start, len(code)):
        ch = code[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return code[start : i + 1]
    return None


FORBIDDEN_MUSA_APIS: tuple[tuple[str, str], ...] = (
    (r"\bmusaMemcpyPeer(?:Async)?\b", "triggers mtgpu rm fw export semaphore err -22 & SIGSEGV"),
    (r"\bmuMemcpyPeer(?:Async)?(?:_v\d+)?\b", "triggers mtgpu rm fw export semaphore err -22 & SIGSEGV"),
    (r"\bcudaMemcpyPeer(?:Async)?\b", "maps to broken musaMemcpyPeer* on MUSA 4.3"),
    (r"\b__activemask\s*\(", "broken / unsupported on mp_21 warpSize=128"),
    (r"\b__nanosleep\s*\(", "undeclared / unsupported on mp_21; must use clock64() backoff"),
    (r"\bmuStreamWaitValue(?:32|64)(?:_v\d+)?\b", "returns MUSA_ERROR_NOT_SUPPORTED (801) on MTT S80"),
    (r"\bmuStreamWriteValue(?:32|64)(?:_v\d+)?\b", "returns MUSA_ERROR_NOT_SUPPORTED (801) on MTT S80"),
)


def audit_sym_pp_sources(files: dict[str, Optional[str]]) -> list[str]:
    """Return list of contract violations (empty list == PASS). Pure function for negative self-tests."""
    errs: list[str] = []

    hpp_raw = files.get("musa_sym_pp.hpp")
    hip_raw = files.get("musa_sym_pp.hip")
    decode_raw = files.get("decode.cu")
    seams_raw = files.get("seams.cpp")
    tp2_hip_raw = files.get("musa_tp2.hip")

    # 1. File existence
    if hpp_raw is None:
        errs.append("MISSING_FILE: features/grouped-moe/src/musa_sym_pp.hpp does not exist")
    if hip_raw is None:
        errs.append("MISSING_FILE: features/grouped-moe/src/musa_sym_pp.hip does not exist")
    if decode_raw is None:
        errs.append("MISSING_FILE: features/grouped-moe/src/decode.cu does not exist")
    if seams_raw is None:
        errs.append("MISSING_FILE: features/grouped-moe/src/seams.cpp does not exist")
    if tp2_hip_raw is None:
        errs.append("MISSING_FILE: features/grouped-moe/src/musa_tp2.hip does not exist")

    # 2. musa_tp2.hip shadow-graph error hygiene (prevents GPU1 err leaking to GPU0 q4_gr_norm_musa)
    if tp2_hip_raw is not None:
        tp2_code = strip_comments(tp2_hip_raw)
        for fn in ("tp2_graph_on_instantiate", "tp2_graph_on_end_capture"):
            body = extract_function_body(tp2_code, fn)
            if body is None:
                errs.append(f"TP2_MISSING_FN: {fn} not found in musa_tp2.hip")
            elif not re.search(r"\b(?:musa|cuda)GetLastError\s*\(\s*\)", body):
                errs.append(
                    f"TP2_ERR_LEAK: {fn} in musa_tp2.hip must clear per-thread error via "
                    f"musaGetLastError()/cudaGetLastError() so GPU1 failure never poisons GPU0"
                )

    if hpp_raw is None or hip_raw is None or decode_raw is None or seams_raw is None:
        return errs

    hpp = strip_comments(hpp_raw)
    hip = strip_comments(hip_raw)
    decode = strip_comments(decode_raw)
    seams = strip_comments(seams_raw)
    combined = hpp + "\n" + hip + "\n" + seams

    # 3. Strict MUSA-only guard isolation + non-MUSA stub + wired into decode.cu
    if "#if defined(__MUSA_BUILD__)" not in hpp or "#else" not in hpp:
        errs.append("ISOLATION: musa_sym_pp.hpp must guard MUSA APIs with #if defined(__MUSA_BUILD__) and #else stubs")
    if "#if defined(__MUSA_BUILD__)" not in hip:
        errs.append("ISOLATION: musa_sym_pp.hip must guard all device/MUSA code under #if defined(__MUSA_BUILD__)")
    else:
        before_guard = hip.split("#if defined(__MUSA_BUILD__)", 1)[0]
        if re.search(r"\b(?:__global__|__device__|cudaMalloc|musaMalloc|cudaMemcpy|musaMemcpy)\b", before_guard):
            errs.append("ISOLATION: MUSA/device code leaked before #if defined(__MUSA_BUILD__) in musa_sym_pp.hip")
    if not re.search(r'#include\s+"musa_sym_pp\.hip"', decode):
        errs.append('BUILD_WIRING: features/grouped-moe/src/decode.cu must #include "musa_sym_pp.hip" under __MUSA_BUILD__')

    # 4. Blacklisted driver-crashing / unsupported MTT S80 APIs
    for fname, content in (("musa_sym_pp.hpp", hpp), ("musa_sym_pp.hip", hip)):
        for pat, why in FORBIDDEN_MUSA_APIS:
            if re.search(pat, content):
                errs.append(f"FORBIDDEN_API: {fname} matches /{pat}/ ({why})")
    if re.search(r"\batomic(?:Add|Exch|CAS|Max|Min|Inc|Dec)\s*\(\s*&?\s*\w*(?:peer|remote)\w*", hip, flags=re.I):
        errs.append("FORBIDDEN_API: musa_sym_pp.hip performs atomic op on peer/remote BAR2 pointer (nativeAtomic=0)")

    # 5. Required 2-Engine Tell-Not-Ask primitives (hardware-verified 92.7% utilization recipe)
    if not re.search(r"\b(?:cuda|musa)StreamCreate(?:WithFlags|WithPriority)?\s*\(", hip):
        errs.append("DMA_ENGINE: musa_sym_pp.hip must create dedicated copy/DMA stream(s)")
    if not re.search(r"\b(?:dma_st|st_dma|copy_st|st_copy)\b", hip):
        errs.append("DMA_ENGINE: musa_sym_pp.hip must maintain explicit dedicated DMA stream (dma_st/st_dma)")
    if not re.search(r"\b(?:cuda|musa)MemcpyDeviceToDevice\b", hip) and not re.search(
        r"\bmuMemcpyDtoDAsync(?:_v\d+)?\b", hip
    ):
        errs.append("DMA_D2D: musa_sym_pp.hip must use DeviceToDevice async DMA (cuda/musaMemcpyDeviceToDevice)")
    if not re.search(r"\b(?:cuda|musa)MemcpyAsync\b", hip) and not re.search(
        r"\bmuMemcpyDtoDAsync(?:_v\d+)?\b", hip
    ):
        errs.append("DMA_ASYNC: musa_sym_pp.hip must issue asynchronous DMA transfers (cuda/musaMemcpyAsync)")
    if not (re.search(r"\b(?:cuda|musa)EventRecord\b", hip) and re.search(r"\b(?:cuda|musa)StreamWaitEvent\b", hip)):
        errs.append("EVENT_FORK: musa_sym_pp.hip must use same-device EventRecord + StreamWaitEvent to fork/join st_dma")
    if not re.search(r"\bclock64\s*\(\s*\)", hip):
        errs.append("BACKOFF_SPIN: musa_sym_pp.hip must use clock64() backoff inside wait_flag kernel")
    if not re.search(r"\b(?:cuda|musa)DeviceEnablePeerAccess\b", hip):
        errs.append("PEER_ACCESS: musa_sym_pp.hip must enable bidirectional BAR2 peer access")
    if not (re.search(r"\b\w*seq_tx\w*\b", hip) and re.search(r"\b\w*seq_rx\w*\b", hip)):
        errs.append("MAILBOX_SEQ: musa_sym_pp.hip must track monotonic GPU-resident seq_tx and seq_rx")
    if not re.search(r"\[\s*(?:2|kSymSlots|kPpSlots|kMailboxSlots|kSlots)\s*\]", hip):
        errs.append("DOUBLE_BUFFER: musa_sym_pp.hip must allocate >= 2-slot double-buffered mailbox")

    # 6. Safe cleanup hooks (prevent mtgpu 5.2.0 GPU1 BO leaks on exit/terminate)
    if not re.search(r"\bstd::atexit\b|\batexit\s*\(", hip):
        errs.append("CLEANUP_HOOK: musa_sym_pp.hip must register atexit cleanup for dual-GPU resources")
    if not re.search(r"\bset_terminate\b", hip):
        errs.append("CLEANUP_HOOK: musa_sym_pp.hip must register std::set_terminate cleanup for dual-GPU resources")

    # 7. Device-context restore hygiene
    if re.search(r"\b(?:cuda|musa)SetDevice\s*\(", hip) and not re.search(
        r"\b(?:cuda|musa)GetDevice\s*\(", hip
    ):
        errs.append("DEV_HYGIENE: musa_sym_pp.hip calls SetDevice without GetDevice/restore")

    # 8. Core Wave E-Sym architectural deliverables
    if not re.search(r"(?:next_|e1|peer)\s*->\s*step_picks_", combined):
        errs.append("STEP_PICKS_FIX: must propagate step_picks_ to next_/e1 so GPU1 runs on-card likeliest_rows")
    if not re.search(r"(?:whole_pass|sym_pp_.*graph|gpu0_.*graph|pp_graph|step_passes_)", combined, flags=re.I):
        errs.append("GPU0_WHOLE_GRAPH: must provide GPU0 whole-pass MUSA Graph capture/replay under split_")
    if not re.search(r"HERD_MUSA_SYM_PP", combined):
        errs.append("ENV_GATE: missing HERD_MUSA_SYM_PP control flag")
    if not re.search(
        r"(?:sym_pp_register_pair|sym_pp_pair|sym_ep2_register|musa_sym_pp_bgen_step|open_engine|Engine4open|musa_open)",
        combined,
    ):
        errs.append("ENGINE_PAIRING: must pair e0 (dev=0) and e1 (dev=1) from Engine::open / split_ chain")
    if not (
        re.search(r"\bHERD_MUSA_SYM_EP2\b", combined)
        and re.search(r"(?:sym_ep2|n_exp\s*/\s*2|n_expert\s*/\s*2)", combined, flags=re.I)
    ):
        errs.append("SYMMETRIC_EP2: missing Stage 2 HERD_MUSA_SYM_EP2 gate and symmetric 128+128 EP=2 (n_exp/2) contract")

    return errs


# ============================================================================
# Part 3: Adversarial Negative Self-Checks (Falsify Every Test Gate!)
# ============================================================================

def _good_synthetic_files() -> dict[str, Optional[str]]:
    """Minimal clean synthetic fixture satisfying all Wave E-Sym contracts."""
    return {
        "musa_sym_pp.hpp": (
            "#pragma once\n"
            "#if defined(__MUSA_BUILD__)\n"
            "namespace herd::grouped_moe {\n"
            "bool sym_pp_enabled() noexcept;\n"
            "bool sym_ep2_enabled() noexcept;\n"
            "void sym_pp_register_pair(void* e0, void* e1) noexcept;\n"
            "}\n"
            "#else\n"
            "namespace herd::grouped_moe { inline bool sym_pp_enabled() noexcept { return false; } }\n"
            "#endif\n"
        ),
        "musa_sym_pp.hip": (
            '#include "musa_sym_pp.hpp"\n'
            "#if defined(__MUSA_BUILD__)\n"
            "// Safe comment mentioning musaMemcpyPeerAsync and __nanosleep must NOT trigger false positives.\n"
            "constexpr int kSymSlots = 2;\n"
            "struct SymState {\n"
            "    cudaStream_t dma_st[2];\n"
            "    uint8_t* inbox[kSymSlots];\n"
            "    uint32_t* seq_tx; uint32_t* seq_rx;\n"
            "};\n"
            "__global__ void sym_wait_flag(volatile uint32_t* f, uint32_t want) {\n"
            "    uint64_t t0 = clock64();\n"
            "    while (*f < want) { if (clock64() - t0 > 100000000ULL) break; }\n"
            "}\n"
            "bool sym_pp_init() {\n"
            "    int prev = 0; cudaGetDevice(&prev); cudaSetDevice(0);\n"
            "    cudaDeviceEnablePeerAccess(1, 0);\n"
            "    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);\n"
            "    cudaEventRecord(ev, st_comp); cudaStreamWaitEvent(dma_st, ev, 0);\n"
            "    cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, dma_st);\n"
            "    std::atexit(cleanup); std::set_terminate(term_cleanup);\n"
            "    cudaSetDevice(prev); return true;\n"
            "}\n"
            "#endif\n"
        ),
        "decode.cu": '#if defined(__MUSA_BUILD__)\n#include "musa_sym_pp.hip"\n#endif\n',
        "seams.cpp": (
            'const char* v = std::getenv("HERD_MUSA_SYM_PP");\n'
            'const char* ep = std::getenv("HERD_MUSA_SYM_EP2");\n'
            "void hook_open(Engine* e0) { sym_pp_register_pair(e0, e0->next_.get()); }\n"
            "void hook_step(Engine* e0) {\n"
            "    e0->next_->step_picks_ = e0->step_picks_;\n"
            "    void* g = e0->step_passes_[key];\n"
            "    const int half = n_exp / 2;\n"
            "}\n"
        ),
        "musa_tp2.hip": (
            "void tp2_graph_on_end_capture(void* s, void* g) {\n"
            "    const auto err = musaStreamEndCapture(st, &g1);\n"
            "    if (err != musaSuccess) { (void)musaGetLastError(); }\n"
            "}\n"
            "void tp2_graph_on_instantiate(void* g, void* e) {\n"
            "    const auto err = musaGraphInstantiateWithFlags(&ge1, g1, 0);\n"
            "    if (err != musaSuccess) { (void)musaGetLastError(); }\n"
            "}\n"
        ),
    }


def _expect_raises(label: str, fn: Callable[[], None], needle: str) -> None:
    try:
        fn()
    except AssertionError as exc:
        if needle not in str(exc):
            raise AssertionError(f"self-test '{label}' raised wrong error: {exc!r} (expected {needle!r})") from exc
        return
    raise AssertionError(f"self-test '{label}' FAILED TO CATCH injected bug!")


def test_negative_self_checks() -> None:
    # 1. State-machine adversarial fault injections
    case_b2 = TIKTOK_CASES[1]   # B2_equal_lengths
    case_int = TIKTOK_CASES[10] # B2_stdin_interrupt_reentrant
    case_ctx = TIKTOK_CASES[7]  # B2_max_context_ceiling

    _expect_raises(
        "single_slot_mailbox_hazard",
        lambda: assert_tiktok_matches_oracle(case_b2, bug_single_mailbox_slot=True),
        "MAILBOX HAZARD",
    )
    _expect_raises(
        "interrupt_skip_drain_leak",
        lambda: assert_tiktok_matches_oracle(case_int, bug_skip_drain_on_interrupt=True),
        "MAILBOX LEAK",
    )
    _expect_raises(
        "fake_serial_no_overlap",
        lambda: assert_tiktok_matches_oracle(case_b2, bug_force_serial=True),
        "overlap beats > 0",
    )
    _expect_raises(
        "skip_max_context_ceiling",
        lambda: assert_tiktok_matches_oracle(case_ctx, bug_skip_max_context=True),
        "context overflow",
    )

    # 2. Source-contract auditor baseline + mutation checks (table-driven)
    base = _good_synthetic_files()
    base["musa_sym_pp.hip"] = (
        "/* Block comment referencing cudaMemcpyPeerAsync and muStreamWaitValue32 must be ignored. */\n"
        + (base["musa_sym_pp.hip"] or "")
    )
    base_errs = audit_sym_pp_sources(base)
    assert not base_errs, f"Synthetic clean fixture unexpectedly failed audit: {base_errs}"

    mutations: list[tuple[str, str, Callable[[str], str], str]] = [
        ("peer_async_blacklist", "musa_sym_pp.hip", lambda s: s + "\nmusaMemcpyPeerAsync(a,0,b,1,8,st);\n", "FORBIDDEN_API"),
        ("nanosleep_blacklist", "musa_sym_pp.hip", lambda s: s.replace("clock64()", "__nanosleep(64)"), "FORBIDDEN_API"),
        ("waitvalue_blacklist", "musa_sym_pp.hip", lambda s: s + "\nmuStreamWaitValue32(st, p, 1, 0);\n", "FORBIDDEN_API"),
        ("activemask_blacklist", "musa_sym_pp.hip", lambda s: s + "\nunsigned m = __activemask();\n", "FORBIDDEN_API"),
        ("peer_atomic_blacklist", "musa_sym_pp.hip", lambda s: s + "\natomicAdd(peer_flag, 1u);\n", "FORBIDDEN_API"),
        ("missing_atexit", "musa_sym_pp.hip", lambda s: s.replace("std::atexit(cleanup);", ""), "CLEANUP_HOOK"),
        ("missing_terminate", "musa_sym_pp.hip", lambda s: s.replace("std::set_terminate(term_cleanup);", ""), "CLEANUP_HOOK"),
        ("missing_d2d", "musa_sym_pp.hip", lambda s: s.replace("cudaMemcpyDeviceToDevice", "cudaMemcpyHostToDevice"), "DMA_D2D"),
        ("missing_event_fork", "musa_sym_pp.hip", lambda s: s.replace("cudaEventRecord(ev, st_comp);", ""), "EVENT_FORK"),
        ("missing_clock64", "musa_sym_pp.hip", lambda s: s.replace("clock64()", "0ULL"), "BACKOFF_SPIN"),
        ("missing_musa_guard", "musa_sym_pp.hip", lambda s: s.replace("#if defined(__MUSA_BUILD__)", ""), "ISOLATION"),
        ("missing_dev_restore", "musa_sym_pp.hip", lambda s: s.replace("cudaGetDevice(&prev);", ""), "DEV_HYGIENE"),
        ("missing_decode_inc", "decode.cu", lambda s: "", "BUILD_WIRING"),
        ("missing_step_picks", "seams.cpp", lambda s: s.replace("e0->next_->step_picks_ = e0->step_picks_;", ""), "STEP_PICKS_FIX"),
        ("missing_tp2_err_clear", "musa_tp2.hip", lambda s: s.replace("(void)musaGetLastError();", ""), "TP2_ERR_LEAK"),
        ("missing_sym_ep2", "seams.cpp", lambda s: s.replace("HERD_MUSA_SYM_EP2", "X").replace("n_exp / 2", "n_exp"), "SYMMETRIC_EP2"),
    ]
    for label, fname, mutator, expected_tag in mutations:
        mfiles = dict(base)
        src = mfiles[fname]
        assert src is not None
        mfiles[fname] = mutator(src)
        got_errs = audit_sym_pp_sources(mfiles)
        assert any(expected_tag in e for e in got_errs), (
            f"self-test '{label}' failed to emit {expected_tag}; got={got_errs}"
        )

    print(f"PASS: Adversarial negative self-checks (4 state-machine + {len(mutations)} source-contract mutations caught)")


def test_real_repo_source_contracts() -> None:
    rel_map = {
        "musa_sym_pp.hpp": ROOT / "features/grouped-moe/src/musa_sym_pp.hpp",
        "musa_sym_pp.hip": ROOT / "features/grouped-moe/src/musa_sym_pp.hip",
        "decode.cu": ROOT / "features/grouped-moe/src/decode.cu",
        "seams.cpp": ROOT / "features/grouped-moe/src/seams.cpp",
        "musa_tp2.hip": ROOT / "features/grouped-moe/src/musa_tp2.hip",
    }
    files: dict[str, Optional[str]] = {
        k: (p.read_text() if p.exists() else None) for k, p in rel_map.items()
    }
    errs = audit_sym_pp_sources(files)
    if errs:
        msg = "\n  - ".join(errs)
        raise AssertionError(f"Wave E-Sym source contract audit FAILED ({len(errs)} violation(s)):\n  - {msg}")
    print("PASS: Wave E-Sym real-repo hardware-law & seam contract audit")


if __name__ == "__main__":
    test_negative_self_checks()
    test_tiktok_state_machine_combinatorial()
    test_real_repo_source_contracts()
    print("ALL WAVE E-SYM SYMMETRIC DUAL-MTT-S80 CONTRACT TESTS PASSED")
    sys.exit(0)
