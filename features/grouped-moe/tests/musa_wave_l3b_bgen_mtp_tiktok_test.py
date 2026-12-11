#!/usr/bin/env python3
"""Wave L3B Adversarial TDD Contract & CCT Suite:
2-Stream BGEN --batch-mtp Cross-Step Continuous Tik-Tok + MTP Zero-Bubble Pipeline
(`musa_sym_pp_bgen_mtp_tiktok`) & `HERD_MUSA_U4_RESERVE_MIB` default 2400 MiB.

Ordered requirement set (N = 9, hazard & lifecycle precedence):
  R1: Physical Slot Zero-Race & Pipelined Event Overlap Model + Counterexamples:
      - `draft(cur)` writes physically isolated `dst_slot=2` (`d_picks_+2`, `h_picks_+2`,
        requiring `e1->wlogits_rows_ >= 3`) and `host_slot=cur` (`h_at[1][cur&1]`), strictly
        disjoint from concurrent `stage1(other)` writing `d_picks_[0..1]`/`h_picks_[0..1]`
        and `h_at[1][other&1]`, and safe across `draft_rows(kept=2)` `h_r_[0]`/`ev_hr_` usage.
      - After enqueueing `stage1(other)`, host waits ONLY on lightweight `ev_dr`
        (`cudaEventSynchronize(ev_dr)`), NEVER on full `cudaStreamSynchronize(st1)`, proving
        true GPU0/GPU1 cross-step overlap.
      - Explicit counterexamples prove slot-0 collision, host_slot collision, and stream-sync
        serialization are caught loudly.
  R2: Full 2-Stream Cross-Step Tik-Tok + MTP State Machine CCT Matrix vs Reference Oracle:
      - Table-driven Constrained Combinatorial Testing across 12 physically meaningful subsets:
        all-accept, all-reject (GDN `snap0`/`snap1` rollback isolation), alternating accept/reject,
        initial unguessed (`wlen=1`), single-slot EOS mid-pipeline, guessed-EOS (`alive0=False` ->
        `out_kept=1` + rollback, zero extra token!), both-slots EOS same beat, `max_new` exact
        boundary (`produced + 1 == max_new` forces `wlen=1`, zero over-emit), `max_context` exact
        boundary, `burst` cap Clean Drain, mid-loop `stage0(cur)` failure Clean Drain, and
        multi-burst resumption parity against a single-step reference oracle matching `main.cpp`.
      - Explicit counterexamples prove forgetting `kept=2`/`pos+=2`, over-emitting past `max_new`,
        omitting Clean Drain of `other`, or dropping GDN rollback are caught loudly.
  R3: Delegation, Toggle Default & Fail-Closed Preconditions (Source Contract):
      - `musa_sym_pp_bgen_step` rejects non-greedy slots (`!sym_slot_greedy`) BEFORE delegating
        `e0.steps_guesses()` to `musa_sym_pp_bgen_mtp_tiktok`.
      - `HERD_MUSA_BGEN_MTP_TIKTOK` defaults ON (`'0'` disables); fail-closed on
        `active_b.size() != 2`, `sym_ep2_is_ready()`, `wlogits_rows_ < 3`, missing `step_snap_`
        when `rec_n_ > 0`, non-empty `sym_batch_mtp_map()`, `p0 != p1`, `max_context`.
  R4: Disjoint Pick/Host Slots, Fused `picks=true`, & Lightweight `ev_dr` Overlap (Source Contract):
      - `sym_pp_window_stage1` passes `picks=true`, `out_row_off=0`, `slot=other`.
      - Steady loop calls `launch_draft_slot(cur, 2, cur, ev_dr)`, queues `stage1(other)`, then
        calls ONLY `cudaEventSynchronize(ev_dr)` (FORBIDDEN: `cudaStreamSynchronize(st1)` between
        `stage1(other)` enqueue and `ev_dr` harvest) and reads `e1->h_picks_[2].token`.
  R5: Per-Seq GDN Rollback, `blk.40` `draft_rows` Sync, Clean Drain & RAII `CleanupGuard` (Source):
      - `snap0`/`snap1` indexed by `size_t(s) * size_t(rec_n_)`, D2D rewind on `kept < wlen`.
      - `keep_gpu1` computes `first = (ahead_pos_ == pos_ && toks[0] == ahead_tok_) ? 1 : 0`,
        calls `draft_rows(toks, first, kept)`, resets `ahead_pos_ = -1`.
      - Clean Drain commits `other` (`emit_mtp_slot`, `keep_gpu1`, `keep_gpu0`) + syncs `st1`/`st0`.
      - RAII `CleanupGuard` destroys `ev_dr` and restores `home1`, `home0`, `recorded_`, `prev_dev`.
  R6: `HERD_MUSA_U4_RESERVE_MIB` Default 2400 MiB & `>= 512` Floor Guard (Source Contract).
  R7: Deep Adversarial Edge-Hazard Audit (Real-Bug Hunters — Fail RED on real source defects!):
      - R7a: Per-sequence `image_at` binding hazard (`e0.image_at(...)` MUST NOT be called when
        `e0.bound_` is not bound to the target sequence — e.g. entry loop before `hold(s)`, and
        `can_guess_next`/`want_next_cur` where `e1` holds `S[cur].seq` while `e0` holds `S[other]`).
      - R7b: Prime `stage1(S[0])` failure cleanup hazard (`sym_pp_window_stage0` sets `e0.win_ = t`;
        returning `false` without resetting `e0.win_ = 0` causes upstream `Engine::bind()` to throw
        `"bind: a window's tokens are not kept yet"`).
  R8: Strict `#if defined(__MUSA_BUILD__)` Compilation Guard Isolation.
  R9: 16 Targeted Adversarial In-Memory Negative Mutations (100% catch rate with error-substring
      matching to prevent false-positive catches).
"""

from __future__ import annotations

import pathlib
import re
import sys
from dataclasses import dataclass, field
from typing import Callable

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"


# ---------------------------------------------------------------------------
# Helpers: comment stripping, balanced brace extraction, preprocessor stack
# ---------------------------------------------------------------------------

def strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)
    return code


def extract_brace_block(src: str, anchor: str, start_from: int = 0) -> str:
    idx = src.find(anchor, start_from)
    assert idx != -1, f"Missing anchor: {anchor!r}"
    open_idx = src.find("{", idx)
    assert open_idx != -1, f"Missing opening brace after anchor: {anchor!r}"
    depth = 0
    in_line = in_block = in_str = in_chr = False
    i, n = open_idx, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_line:
            if c == "\n":
                in_line = False
        elif in_block:
            if c == "*" and nxt == "/":
                in_block = False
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
                in_block = True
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


def extract_function_by_name(src: str, fn_name: str) -> str:
    m = re.search(
        rf"(?:^|\n)[ \t]*(?:static[ \t]+)?(?:inline[ \t]+)?[A-Za-z_][\w:*&<>, \t]*?\b{re.escape(fn_name)}\s*\([^;{{}}]*\)\s*(?:noexcept\s*)?\{{",
        src,
        flags=re.S,
    )
    assert m is not None, f"Function definition not found: {fn_name}"
    return extract_brace_block(src, m.group(0), start_from=m.start())


def is_guarded_by_musa_build(src: str, needle: str) -> bool:
    """Walk preprocessor #if/#elif/#else/#endif stack and verify needle sits inside active __MUSA_BUILD__."""
    pos = src.find(needle)
    assert pos != -1, f"Symbol/needle not found in source: {needle!r}"
    stack: list[tuple[str, bool]] = []  # (expr, active_branch_has_musa_build)
    line_offset = 0
    for line in src.splitlines(keepends=True):
        if line_offset <= pos < line_offset + len(line):
            return any(has_musa for _, has_musa in stack)
        s = line.strip()
        if s.startswith("#"):
            m_if = re.match(r"#\s*(if|ifdef|ifndef)\b(.*)", s)
            m_elif = re.match(r"#\s*elif\b(.*)", s)
            m_else = re.match(r"#\s*else\b", s)
            m_endif = re.match(r"#\s*endif\b", s)
            if m_if:
                kind, expr = m_if.group(1), m_if.group(2)
                if kind == "ifdef":
                    has_m = "__MUSA_BUILD__" in expr
                elif kind == "ifndef":
                    has_m = False
                else:
                    has_m = (
                        "__MUSA_BUILD__" in expr
                        and not re.search(r"!\s*(?:defined\s*\(\s*)?__MUSA_BUILD__", expr)
                    )
                stack.append((expr, has_m))
            elif m_elif and stack:
                expr = m_elif.group(1)
                has_m = (
                    "__MUSA_BUILD__" in expr
                    and not re.search(r"!\s*(?:defined\s*\(\s*)?__MUSA_BUILD__", expr)
                )
                stack[-1] = (expr, has_m)
            elif m_else and stack:
                expr, _ = stack[-1]
                has_m = bool(re.search(r"!\s*(?:defined\s*\(\s*)?__MUSA_BUILD__", expr))
                stack[-1] = (f"else({expr})", has_m)
            elif m_endif and stack:
                stack.pop()
        line_offset += len(line)
    return False


# ---------------------------------------------------------------------------
# R1: Physical Slot Zero-Race & Pipelined Event Overlap Simulator
# ---------------------------------------------------------------------------

@dataclass
class GpuOp:
    tag: str
    reads: set[str]
    writes: set[str]
    duration_ms: float
    completed: bool = False


class DualGpuTimelineSim:
    """Adversarial dual-GPU timeline & memory hazard checker for 2-stream Tik-Tok + MTP.

    Models GPU0 (st0) and GPU1 (st1) FIFO queues, device/host pick buffers `picks[0..2]`,
    per-dev 2-slot `h_at[dev][0..1]`, pinned `h_r[0..hr_cap-1]`, `ev_hr_`, `ev_h2d_done`,
    and `ev_dr`. Detects any Host-vs-GPU or overlapping GPU-vs-GPU read/write hazard on
    pending (uncompleted) stream ops, and measures cross-step overlap vs serialization!
    """

    def __init__(self, hr_cap: int = 2, wlogits_rows: int = 3) -> None:
        self.hr_cap = hr_cap
        self.wlogits_rows = wlogits_rows
        self.st0: list[GpuOp] = []
        self.st1: list[GpuOp] = []
        self.ev_dr_idx: int | None = None
        self.ev_hr_idx: int | None = None
        self.ev_h2d_idx: dict[tuple[int, int], int] = {}
        self.hazards: list[str] = []
        self.overlapped_beats: int = 0
        self.serialized_beats: int = 0

    def _pending_ops(self, stream: list[GpuOp]) -> list[GpuOp]:
        return [op for op in stream if not op.completed]

    def _check_host_access(self, who: str, access_kind: str, res: str, stream: list[GpuOp]) -> None:
        for op in self._pending_ops(stream):
            if access_kind == "W" and (res in op.reads or res in op.writes):
                self.hazards.append(f"HOST-WRITE-HAZARD: {who} writes {res} while GPU op {op.tag} is in-flight")
            elif access_kind == "R" and (res in op.writes):
                self.hazards.append(f"HOST-READ-HAZARD: {who} reads {res} while GPU op {op.tag} is still writing it")

    def sync_stream(self, dev: int) -> None:
        st = self.st0 if dev == 0 else self.st1
        for op in st:
            op.completed = True

    def sync_event_idx(self, dev: int, idx: int | None) -> None:
        if idx is None:
            return
        st = self.st0 if dev == 0 else self.st1
        for i in range(min(idx, len(st))):
            st[i].completed = True

    def record_ev_dr(self) -> None:
        self.ev_dr_idx = len(self.st1)

    def sync_ev_dr(self) -> None:
        self.sync_event_idx(1, self.ev_dr_idx)

    def enqueue_keep1_draft_rows(self, kept: int) -> None:
        """Models keep_gpu1 -> Qwen4::draft_rows(kept=2) -> draft_input_q4 touching h_r_[0] + ev_hr_."""
        if kept >= 2:
            # Qwen4::draft_input_q4 waits ev_hr_, writes h_r_[0], copies to cur_, records ev_hr_
            self.sync_event_idx(1, self.ev_hr_idx)
            self._check_host_access("draft_input_q4", "W", "h_r[0]", self.st1)
            self.st1.append(GpuOp("draft_rows_h2d", reads={"h_r[0]"}, writes={"cur_"}, duration_ms=0.05))
            self.ev_hr_idx = len(self.st1)
            self.st1.append(GpuOp("draft_rows_blk40", reads={"cur_"}, writes={"hn_"}, duration_ms=0.25))
        else:
            self.st1.append(GpuOp("keep1_copy_hn", reads={"hn_"}, writes={"hn_"}, duration_ms=0.02))

    def enqueue_draft_fused(self, dst_slot: int, host_slot: int, record_dr: bool) -> None:
        if dst_slot >= self.wlogits_rows:
            self.hazards.append(f"OOB-PICK-SLOT: draft dst_slot={dst_slot} >= wlogits_rows={self.wlogits_rows}")
        hr_slot = (host_slot % self.hr_cap) if host_slot >= 0 else 0
        if host_slot <= 0 or host_slot >= self.hr_cap:
            self.sync_event_idx(1, self.ev_hr_idx)
        self._check_host_access(f"draft(host_slot={host_slot})", "W", f"h_r[{hr_slot}]", self.st1)
        self.st1.append(GpuOp(f"draft_hr_h2d[{hr_slot}]", reads={f"h_r[{hr_slot}]"}, writes={"cur_"}, duration_ms=0.03))
        self.ev_hr_idx = len(self.st1)

        at_slot = (host_slot & 1) if host_slot >= 0 else 0
        self.sync_event_idx(1, self.ev_h2d_idx.get((1, at_slot)))
        self._check_host_access(f"draft(at_slot={at_slot})", "W", f"h_at[1][{at_slot}]", self.st1)
        self.st1.append(GpuOp(f"draft_at_h2d[{at_slot}]", reads={f"h_at[1][{at_slot}]"}, writes={"at1"}, duration_ms=0.01))
        self.ev_h2d_idx[(1, at_slot)] = len(self.st1)

        self.st1.append(
            GpuOp(
                f"draft_graph[dst={dst_slot}]",
                reads={"cur_", "at1", "hn_"},
                writes={f"d_picks[{dst_slot}]", f"h_picks[{dst_slot}]"},
                duration_ms=0.8,
            )
        )
        if record_dr:
            self.record_ev_dr()

    def enqueue_stage1(self, slot: int, wlen: int, out_row_off: int = 0) -> None:
        at_slot = slot & 1
        self.sync_event_idx(1, self.ev_h2d_idx.get((1, at_slot)))
        self._check_host_access(f"stage1(slot={slot})", "W", f"h_at[1][{at_slot}]", self.st1)
        self.st1.append(GpuOp(f"stage1_at_h2d[{at_slot}]", reads={f"h_at[1][{at_slot}]"}, writes={"at1"}, duration_ms=0.01))
        self.ev_h2d_idx[(1, at_slot)] = len(self.st1)
        writes = set()
        for r in range(wlen):
            pidx = out_row_off + r
            if pidx >= self.wlogits_rows:
                self.hazards.append(f"OOB-PICK-SLOT: stage1 row={pidx} >= wlogits_rows={self.wlogits_rows}")
            writes.add(f"d_picks[{pidx}]")
            writes.add(f"h_picks[{pidx}]")
        self.st1.append(GpuOp(f"stage1(slot={slot},wlen={wlen})", reads={"at1"}, writes=writes, duration_ms=10.0))

    def host_read_draft_pick(self, dst_slot: int) -> None:
        self._check_host_access("harvest_draft_pick", "R", f"h_picks[{dst_slot}]", self.st1)

    def run_steady_beats(
        self,
        *,
        draft_dst_slot: int = 2,
        use_other_host_slot: bool = False,
        serialize_with_stream_sync: bool = False,
        beats: int = 6,
    ) -> DualGpuTimelineSim:
        """Simulate steady-state beats with optional injected hazard bugs."""
        cur, other = 0, 1
        # Prime leaves stage1(0) completed/in-flight on st1; beat starts by syncing st1.
        self.enqueue_stage1(slot=0, wlen=2, out_row_off=0)
        for beat in range(beats):
            self.sync_stream(1)  # wait stage1(cur)
            kept_cur = 2 if (beat % 2 == 0) else 1  # stress both kept=2 (draft_rows h_r_[0]) & kept=1
            self.enqueue_keep1_draft_rows(kept=kept_cur)
            dr_host_slot = other if use_other_host_slot else cur
            self.enqueue_draft_fused(dst_slot=draft_dst_slot, host_slot=dr_host_slot, record_dr=True)
            self.enqueue_stage1(slot=other, wlen=2, out_row_off=0)

            if serialize_with_stream_sync:
                self.sync_stream(1)
            else:
                self.sync_ev_dr()

            # Check whether stage1(other) is STILL executing on GPU1 while host harvests draft(cur)!
            stage1_still_running = any(
                (not op.completed) and op.tag.startswith(f"stage1(slot={other}") for op in self.st1
            )
            if stage1_still_running:
                self.overlapped_beats += 1
            else:
                self.serialized_beats += 1

            self.host_read_draft_pick(draft_dst_slot)
            # Launch GPU0 keep0(cur) + stage0(cur) concurrently with GPU1 stage1(other)
            self.st0.append(GpuOp(f"keep0+stage0(slot={cur})", reads=set(), writes={f"dma[{cur}]"}, duration_ms=10.0))
            cur, other = other, cur
        self.sync_stream(1)
        self.sync_stream(0)
        return self


def test_r1_physical_slot_zero_race_and_overlap() -> None:
    # Golden: both hr_cap=2 (normal) and hr_cap=1 (narrow rows_) MUST have 0 hazards & 100% overlap!
    for hr_cap in (2, 1, 8):
        sim = DualGpuTimelineSim(hr_cap=hr_cap, wlogits_rows=3).run_steady_beats(
            draft_dst_slot=2, use_other_host_slot=False, serialize_with_stream_sync=False, beats=8
        )
        assert not sim.hazards, f"Unexpected hazards for golden hr_cap={hr_cap}: {sim.hazards}"
        assert sim.overlapped_beats == 8 and sim.serialized_beats == 0, (
            f"Expected 8/8 overlapped beats, got overlap={sim.overlapped_beats}, serial={sim.serialized_beats}"
        )

    # Counterexample CE1a: draft(cur) writing dst_slot=0 collides with in-flight stage1(other) writing [0..1]!
    ce1a = DualGpuTimelineSim(hr_cap=2, wlogits_rows=3).run_steady_beats(
        draft_dst_slot=0, use_other_host_slot=False, serialize_with_stream_sync=False, beats=4
    )
    assert any("HOST-READ-HAZARD" in h and "h_picks[0]" in h for h in ce1a.hazards), (
        f"CE1a failed to catch dst_slot=0 vs stage1[0..1] race: {ce1a.hazards}"
    )

    # Counterexample CE1b: draft(cur) using host_slot=other forces stage1(other) to stall on draft's h_at event
    # OR if h2d wait is omitted, stomps h_at[1][other]. Verify explicit collision on shared at_slot!
    ce1b_sim = DualGpuTimelineSim(hr_cap=2, wlogits_rows=3)
    ce1b_sim.enqueue_draft_fused(dst_slot=2, host_slot=1, record_dr=True)  # cur=0 mistakenly uses host_slot=other=1
    # Before stage1(other=1) runs wait_h2d, h_at[1][1] is actively read by pending draft_at_h2d[1]!
    ce1b_sim._check_host_access("stage1_without_disjoint_slot", "W", "h_at[1][1]", ce1b_sim.st1)
    assert any("HOST-WRITE-HAZARD" in h and "h_at[1][1]" in h for h in ce1b_sim.hazards), (
        f"CE1b failed to catch shared h_at[1][other] contention: {ce1b_sim.hazards}"
    )

    # Counterexample CE1c: calling cudaStreamSynchronize(st1) after stage1(other) kills 100% overlap!
    ce1c = DualGpuTimelineSim(hr_cap=2, wlogits_rows=3).run_steady_beats(
        draft_dst_slot=2, use_other_host_slot=False, serialize_with_stream_sync=True, beats=4
    )
    assert ce1c.overlapped_beats == 0 and ce1c.serialized_beats == 4, (
        f"CE1c failed to catch stream-sync serialization: overlap={ce1c.overlapped_beats}"
    )

    # Counterexample CE1d: wlogits_rows < 3 causes OOB pick-slot write on dst_slot=2!
    ce1d = DualGpuTimelineSim(hr_cap=2, wlogits_rows=2).run_steady_beats(
        draft_dst_slot=2, use_other_host_slot=False, serialize_with_stream_sync=False, beats=2
    )
    assert any("OOB-PICK-SLOT" in h for h in ce1d.hazards), (
        f"CE1d failed to catch wlogits_rows=2 OOB on dst_slot=2: {ce1d.hazards}"
    )


# ---------------------------------------------------------------------------
# R2: 2-Stream Cross-Step Tik-Tok + MTP State Machine CCT Matrix vs Oracle
# ---------------------------------------------------------------------------

@dataclass
class SimSlot:
    b: int
    seq: int
    next_tok: int
    held: list[int]
    max_new: int
    produced: int = 0
    active: bool = True
    stop: bool = False


@dataclass
class SimEngine:
    max_context: int
    has_draft: bool
    rec_n: int = 4
    wlogits_rows: int = 3
    seqs_pos: dict[int, int] = field(default_factory=dict)
    seqs_gdn: dict[int, tuple[int, ...]] = field(default_factory=dict)
    seqs_ahead: dict[int, tuple[int, int]] = field(default_factory=dict)
    seqs_blk40_kv: dict[int, list[int]] = field(default_factory=dict)
    step_snap: dict[int, tuple[int, ...]] = field(default_factory=dict)
    bound: int = 0
    win: int = 0
    h_picks: list[int] = field(default_factory=lambda: [-1, -1, -1])

    def hold(self, seq: int) -> None:
        self.bound = seq

    @property
    def pos(self) -> int:
        return self.seqs_pos[self.bound]

    @pos.setter
    def pos(self, v: int) -> None:
        self.seqs_pos[self.bound] = v

    @property
    def gdn(self) -> tuple[int, ...]:
        return self.seqs_gdn[self.bound]

    @gdn.setter
    def gdn(self, v: tuple[int, ...]) -> None:
        self.seqs_gdn[self.bound] = v


class DeterministicModelOracle:
    """Deterministic causal model + configurable draft head for exact CCT parity testing."""

    def __init__(
        self,
        *,
        eos_tok: int = 999,
        draft_policy: Callable[[int, int, int], int] | None = None,
        next_tok_fn: Callable[[int, int, int], int] | None = None,
    ) -> None:
        self.eos_tok = eos_tok
        self._draft_policy = draft_policy
        self._next_tok_fn = next_tok_fn

    def advance_gdn(self, gdn: tuple[int, ...], tok: int, pos: int) -> tuple[int, ...]:
        return tuple(((g * 131 + tok * 17 + pos * 7 + i) & 0xFFFF) for i, g in enumerate(gdn))

    def main_pick(self, seq: int, pos: int, fed_tok: int) -> int:
        if self._next_tok_fn is not None:
            return self._next_tok_fn(seq, pos, fed_tok)
        return 10 + ((seq * 31 + pos * 7 + fed_tok * 3) % 80)

    def draft_pick(self, seq: int, pos: int, fed_tok: int) -> int:
        if self._draft_policy is not None:
            return self._draft_policy(seq, pos, fed_tok)
        return self.main_pick(seq, pos, fed_tok)


def run_single_step_reference_oracle(
    model: DeterministicModelOracle,
    init_slots: list[SimSlot],
    max_context: int,
    max_rounds: int = 200,
) -> tuple[dict[int, list[int]], dict[int, str | None], dict[int, int], dict[int, tuple[int, ...]]]:
    """Authoritative reference oracle matching upstream `main.cpp:1416-1472` step-by-step."""
    slots = {
        s.b: SimSlot(s.b, s.seq, s.next_tok, list(s.held), s.max_new, s.produced, s.active, s.stop)
        for s in init_slots
    }
    pos = {s.b: len(s.held) for s in init_slots}
    gdn = {s.b: (s.seq, s.seq + 1, s.seq + 2, s.seq + 3) for s in init_slots}
    emitted: dict[int, list[int]] = {s.b: [] for s in init_slots}
    done_reason: dict[int, str | None] = {s.b: None for s in init_slots}

    for _ in range(max_rounds):
        live = [b for b in sorted(slots) if slots[b].active]
        if not live:
            break
        for b in live:
            sl = slots[b]
            tok_in = sl.next_tok
            sl.held.append(tok_in)
            gdn[b] = model.advance_gdn(gdn[b], tok_in, pos[b])
            out = model.main_pick(sl.seq, pos[b], tok_in)
            pos[b] += 1
            sl.produced += 1
            emitted[b].append(out)
            fin = (
                "stop" if out == model.eos_tok
                else "cancel" if sl.stop
                else "length" if sl.produced >= sl.max_new
                else "length" if len(sl.held) + 2 > max_context
                else None
            )
            if fin is not None:
                done_reason[b] = fin
                sl.active = False
            sl.next_tok = out
    return emitted, done_reason, pos, gdn


def run_bgen_mtp_tiktok_sim(
    model: DeterministicModelOracle,
    init_slots: list[SimSlot],
    *,
    max_context: int,
    burst: int = 64,
    fail_stage0_on_beat: int | None = None,
    # Fault-injection knobs for counterexample tests:
    bug_forget_keep2_advance: bool = False,
    bug_skip_max_new_guard: bool = False,
    bug_skip_alive0_guard: bool = False,
    bug_skip_clean_drain: bool = False,
    bug_skip_gdn_rollback: bool = False,
    run_until_all_done: bool = True,
) -> tuple[dict[int, list[int]], dict[int, str | None], SimEngine, SimEngine, dict[int, SimSlot], int, list[tuple[int, int, int]]]:
    """Faithful Python model of `musa_sym_pp_bgen_mtp_tiktok` + outer BGEN loop fallback."""
    slots = {
        s.b: SimSlot(s.b, s.seq, s.next_tok, list(s.held), s.max_new, s.produced, s.active, s.stop)
        for s in init_slots
    }
    e0 = SimEngine(max_context=max_context, has_draft=False)
    e1 = SimEngine(max_context=max_context, has_draft=True)
    for s in init_slots:
        init_gdn = (s.seq, s.seq + 1, s.seq + 2, s.seq + 3)
        e0.seqs_pos[s.seq] = len(s.held)
        e1.seqs_pos[s.seq] = len(s.held)
        e0.seqs_gdn[s.seq] = init_gdn
        e1.seqs_gdn[s.seq] = init_gdn
        e1.seqs_ahead[s.seq] = (-1, -1)
        e1.seqs_blk40_kv[s.seq] = list(s.held)

    emitted: dict[int, list[int]] = {s.b: [] for s in init_slots}
    done_reason: dict[int, str | None] = {s.b: None for s in init_slots}
    wlen_trace: list[tuple[int, int, int]] = []  # (b, produced_before, wlen)
    in_flight_count = 0

    def can_guess_next(sl: SimSlot, pos: int) -> bool:
        budget_ok = True if bug_skip_max_new_guard else (sl.produced + 1 < sl.max_new)
        return (
            sl.active
            and not sl.stop
            and budget_ok
            and (len(sl.held) + 3 <= e0.max_context)
            and (pos + 2 <= e0.max_context)
        )

    def launch_draft_slot(S_item: dict, dst_off: int) -> bool:
        sl = slots[S_item["b"]]
        e1.hold(S_item["seq"])
        if not can_guess_next(sl, e1.pos):
            return False
        guess = model.draft_pick(S_item["seq"], e1.pos, sl.next_tok)
        e1.h_picks[dst_off] = guess
        # blk.40 records KV for pos_ on i==0
        kv = e1.seqs_blk40_kv[S_item["seq"]]
        if len(kv) == e1.pos:
            kv.append(sl.next_tok)
        else:
            kv[e1.pos] = sl.next_tok
        e1.seqs_ahead[S_item["seq"]] = (e1.pos, sl.next_tok)
        return True

    def stage0(S_item: dict) -> bool:
        e0.hold(S_item["seq"])
        g = e0.gdn
        for j in range(S_item["wlen"]):
            g = model.advance_gdn(g, S_item["toks"][j], e0.pos + j)
            if j == 0 and S_item["wlen"] > 1:
                e0.step_snap[S_item["seq"]] = g
        e0.gdn = g
        e0.win = S_item["wlen"]
        return True

    def stage1(S_item: dict) -> bool:
        e1.hold(S_item["seq"])
        g = e1.gdn
        for j in range(S_item["wlen"]):
            g = model.advance_gdn(g, S_item["toks"][j], e1.pos + j)
            if j == 0 and S_item["wlen"] > 1:
                e1.step_snap[S_item["seq"]] = g
            e1.h_picks[j] = model.main_pick(S_item["seq"], e1.pos + j, S_item["toks"][j])
        e1.gdn = g
        e1.win = S_item["wlen"]
        return True

    def emit_mtp_slot(S_item: dict) -> int:
        sl = slots[S_item["b"]]

        def emit_one(tok: int) -> bool:
            sl.produced += 1
            emitted[S_item["b"]].append(tok)
            fin = (
                "stop" if tok == model.eos_tok
                else "cancel" if sl.stop
                else "length" if sl.produced >= sl.max_new
                else "length" if len(sl.held) + 2 > e0.max_context
                else None
            )
            if fin is not None:
                done_reason[S_item["b"]] = fin
                sl.active = False
                return False
            return True

        sl.held.append(S_item["toks"][0])
        wlen_trace.append((S_item["b"], sl.produced, S_item["wlen"]))
        out_kept = 1
        t = e1.h_picks[0]
        alive0 = emit_one(t)
        can_take_second = True if bug_skip_alive0_guard else alive0
        if can_take_second and S_item["wlen"] == 2 and t == S_item["toks"][1]:
            sl.held.append(t)
            out_kept = 1 if bug_forget_keep2_advance else 2
            t = e1.h_picks[1]
            emit_one(t)
        sl.next_tok = t
        return out_kept

    def keep_gpu0(S_item: dict, kept: int) -> None:
        e0.hold(S_item["seq"])
        if kept < S_item["wlen"] and not bug_skip_gdn_rollback:
            e0.gdn = e0.step_snap[S_item["seq"]]
        e0.pos += kept
        e0.win = 0

    def keep_gpu1(S_item: dict, kept: int) -> None:
        e1.hold(S_item["seq"])
        if kept < S_item["wlen"] and not bug_skip_gdn_rollback:
            e1.gdn = e1.step_snap[S_item["seq"]]
        ahead_pos, ahead_tok = e1.seqs_ahead[S_item["seq"]]
        first = 1 if (ahead_pos == e1.pos and S_item["toks"][0] == ahead_tok) else 0
        kv = e1.seqs_blk40_kv[S_item["seq"]]
        for j in range(first, kept):
            if len(kv) == e1.pos + j:
                kv.append(S_item["toks"][j])
            else:
                kv[e1.pos + j] = S_item["toks"][j]
        # Truncate any speculative KV past pos_ + kept
        del kv[e1.pos + kept :]
        e1.pos += kept
        e1.seqs_ahead[S_item["seq"]] = (-1, -1)
        e1.win = 0

    def one_tiktok_call(active_b: list[int]) -> bool:
        nonlocal in_flight_count
        if len(active_b) != 2 or burst <= 0:
            return False
        S = []
        for b in active_b:
            s = b + 1
            p0, p1 = e0.seqs_pos[s], e1.seqs_pos[s]
            if p0 != p1 or p0 + 2 > e0.max_context or p1 + 2 > e1.max_context:
                return False
            S.append({"b": b, "seq": s, "toks": [0, 0], "wlen": 1})

        # Prime
        dr0 = launch_draft_slot(S[0], 0)
        dr1 = launch_draft_slot(S[1], 1)
        g0 = e1.h_picks[0] if dr0 else -1
        g1 = e1.h_picks[1] if dr1 else -1
        S[0]["toks"] = [slots[S[0]["b"]].next_tok, g0 if g0 >= 0 else 0]
        S[0]["wlen"] = 2 if g0 >= 0 else 1
        S[1]["toks"] = [slots[S[1]["b"]].next_tok, g1 if g1 >= 0 else 0]
        S[1]["wlen"] = 2 if g1 >= 0 else 1

        stage0(S[0])
        stage1(S[0])
        stage0(S[1])
        in_flight_count = 2

        cur, other = 0, 1
        max_beats = max(1, burst * 2 - 1)
        for beat in range(max_beats):
            kept_cur = emit_mtp_slot(S[cur])
            keep_gpu1(S[cur], kept_cur)
            sl_cur = slots[S[cur]["b"]]
            want_next_cur = (
                (beat + 1 < max_beats)
                and sl_cur.active
                and not sl_cur.stop
                and (e1.pos + 1 <= e1.max_context)
            )
            has_dr = launch_draft_slot(S[cur], 2) if want_next_cur else False
            stage1(S[other])
            g_next = e1.h_picks[2] if has_dr else -1
            keep_gpu0(S[cur], kept_cur)
            in_flight_count -= 1  # cur fully committed on both GPUs
            if not want_next_cur:
                break
            S[cur]["toks"] = [sl_cur.next_tok, g_next if g_next >= 0 else 0]
            S[cur]["wlen"] = 2 if g_next >= 0 else 1
            if fail_stage0_on_beat is not None and beat == fail_stage0_on_beat:
                break
            stage0(S[cur])
            in_flight_count += 1
            cur, other = other, cur

        if not bug_skip_clean_drain:
            kept_other = emit_mtp_slot(S[other])
            keep_gpu1(S[other], kept_other)
            keep_gpu0(S[other], kept_other)
            in_flight_count -= 1
        return True

    def one_single_slot_fallback(b: int) -> None:
        sl = slots[b]
        S_item = {"b": b, "seq": sl.seq, "toks": [sl.next_tok, 0], "wlen": 1}
        stage0(S_item)
        stage1(S_item)
        k = emit_mtp_slot(S_item)
        keep_gpu1(S_item, k)
        keep_gpu0(S_item, k)

    # Outer BGEN loop
    calls = 0
    while calls < 100:
        calls += 1
        active_b = [b for b in sorted(slots) if slots[b].active]
        if not active_b:
            break
        if len(active_b) == 2 and one_tiktok_call(active_b):
            if not run_until_all_done:
                break
        else:
            for b in active_b:
                one_single_slot_fallback(b)
            if not run_until_all_done:
                break

    return emitted, done_reason, e0, e1, slots, in_flight_count, wlen_trace


def test_r2_cct_state_machine_matrix_and_counterexamples() -> None:
    """Table-driven CCT across 12 physically meaningful subsets + 4 falsifying counterexamples."""

    def mk_slots(max_new0: int, max_new1: int, p0_len: int = 2, p1_len: int = 2) -> list[SimSlot]:
        return [
            SimSlot(b=0, seq=1, next_tok=101, held=list(range(1, 1 + p0_len)), max_new=max_new0),
            SimSlot(b=1, seq=2, next_tok=202, held=list(range(50, 50 + p1_len)), max_new=max_new1),
        ]

    # Table-driven CCT matrix: (name, model, slots, max_context, burst, fail_beat)
    cases = [
        (
            "01_all_accept_100pct",
            DeterministicModelOracle(eos_tok=999),
            mk_slots(10, 10),
            64,
            64,
            None,
        ),
        (
            "02_all_reject_0pct_gdn_rollback",
            DeterministicModelOracle(eos_tok=999, draft_policy=lambda s, p, t: 888),
            mk_slots(9, 8),
            64,
            64,
            None,
        ),
        (
            "03_alternating_accept_reject_cross_slot",
            DeterministicModelOracle(
                eos_tok=999,
                draft_policy=lambda s, p, t: (
                    DeterministicModelOracle().main_pick(s, p, t) if ((s + p) % 2 == 0) else 777
                ),
            ),
            mk_slots(11, 12),
            64,
            64,
            None,
        ),
        (
            "04_initial_unguessed_wlen1_slot0_and_slot1",
            DeterministicModelOracle(
                eos_tok=999,
                draft_policy=lambda s, p, t: -1 if p == 2 else DeterministicModelOracle().main_pick(s, p, t),
            ),
            mk_slots(8, 8),
            64,
            64,
            None,
        ),
        (
            "05_single_slot_eos_mid_pipeline",
            DeterministicModelOracle(
                eos_tok=999,
                next_tok_fn=lambda s, p, t: 999 if (s == 1 and p == 5) else 10 + ((s * 19 + p * 5 + t) % 70),
            ),
            mk_slots(12, 12),
            64,
            64,
            None,
        ),
        (
            "06_guessed_eos_alive0_false_must_keep1_and_rollback",
            DeterministicModelOracle(
                eos_tok=999,
                # Draft accurately guesses EOS=999 at pos==4 for seq 1!
                next_tok_fn=lambda s, p, t: 999 if (s == 1 and p == 4) else 20 + ((s * 13 + p * 7) % 60),
                draft_policy=lambda s, p, t: 999 if (s == 1 and p == 4) else 20 + ((s * 13 + p * 7) % 60),
            ),
            mk_slots(10, 10),
            64,
            64,
            None,
        ),
        (
            "07_both_slots_eos_same_beat",
            DeterministicModelOracle(
                eos_tok=999,
                next_tok_fn=lambda s, p, t: 999 if p == 5 else 15 + ((s * 11 + p * 3) % 50),
                draft_policy=lambda s, p, t: 888,  # 1 token/beat so both hit pos==5 on exact same beat+drain
            ),
            mk_slots(10, 10),
            64,
            64,
            None,
        ),
        (
            "08_max_new_exact_odd_and_one_no_overemit",
            DeterministicModelOracle(eos_tok=999),  # 100% accurate draft! Tests produced+1 == max_new guard
            mk_slots(1, 5),
            64,
            64,
            None,
        ),
        (
            "09_max_context_exact_boundary",
            DeterministicModelOracle(eos_tok=999),
            mk_slots(20, 20, p0_len=4, p1_len=5),
            10,  # held.size()+2 > 10 stops exactly at held_len==9 (5 new for b=0, 4 new for b=1)
            64,
            None,
        ),
        (
            "10_burst_cap_1_clean_drain",
            DeterministicModelOracle(eos_tok=999),
            mk_slots(10, 10),
            64,
            1,  # max_beats=1 -> immediate drain after 1 beat + 1 drain
            None,
        ),
        (
            "11_stage0_mid_fail_clean_drain",
            DeterministicModelOracle(eos_tok=999),
            mk_slots(10, 10),
            64,
            64,
            2,  # beat 2 fails stage0(cur) -> breaks to Clean Drain of other -> resumes cleanly
        ),
        (
            "12_multi_burst_small_resumption_mixed",
            DeterministicModelOracle(
                eos_tok=999,
                draft_policy=lambda s, p, t: (
                    DeterministicModelOracle().main_pick(s, p, t) if (p % 3 != 1) else 700
                ),
            ),
            mk_slots(13, 15, p0_len=3, p1_len=2),
            64,
            2,
            None,
        ),
    ]

    for name, model, init_slots, max_ctx, burst, fail_beat in cases:
        ref_emit, ref_done, ref_pos, ref_gdn = run_single_step_reference_oracle(
            model, init_slots, max_context=max_ctx
        )
        got_emit, got_done, e0, e1, final_slots, inflight, wtrace = run_bgen_mtp_tiktok_sim(
            model, init_slots, max_context=max_ctx, burst=burst, fail_stage0_on_beat=fail_beat
        )
        assert inflight == 0, f"[{name}] Dangling in-flight slots after drain: {inflight}"
        assert e0.win == 0 and e1.win == 0, f"[{name}] Non-zero win_ after return: e0={e0.win}, e1={e1.win}"
        max_new_by_b = {s.b: s.max_new for s in init_slots}
        for b_tr, prod_before, wlen_tr in wtrace:
            if prod_before + 1 == max_new_by_b[b_tr]:
                assert wlen_tr == 1, (
                    f"[{name}] slot {b_tr} at produced+1==max_new ({prod_before}+1=={max_new_by_b[b_tr]}) "
                    f"MUST force wlen=1, got wlen={wlen_tr}"
                )
        for sl0 in init_slots:
            b, seq = sl0.b, sl0.seq
            assert got_emit[b] == ref_emit[b], (
                f"[{name}] slot {b} emitted mismatch:\n  got={got_emit[b]}\n  ref={ref_emit[b]}"
            )
            assert got_done[b] == ref_done[b], f"[{name}] slot {b} done reason {got_done[b]} != {ref_done[b]}"
            assert final_slots[b].produced <= sl0.max_new, (
                f"[{name}] slot {b} OVER-EMITTED: produced={final_slots[b].produced} > max_new={sl0.max_new}"
            )
            assert len(final_slots[b].held) == e0.seqs_pos[seq] == e1.seqs_pos[seq] == ref_pos[b], (
                f"[{name}] slot {b} pos/held desync: held={len(final_slots[b].held)}, "
                f"e0={e0.seqs_pos[seq]}, e1={e1.seqs_pos[seq]}, ref={ref_pos[b]}"
            )
            assert e0.seqs_gdn[seq] == e1.seqs_gdn[seq] == ref_gdn[b], (
                f"[{name}] slot {b} GDN state diverged after rollback/commit: "
                f"e0={e0.seqs_gdn[seq]}, e1={e1.seqs_gdn[seq]}, ref={ref_gdn[b]}"
            )
            assert e1.seqs_blk40_kv[seq] == final_slots[b].held, (
                f"[{name}] slot {b} blk.40 KV desync: kv={e1.seqs_blk40_kv[seq]} vs held={final_slots[b].held}"
            )

    # Falsifying Counterexample CE2a: forgetting to advance kept/pos by 2 on accept!
    m_acc = DeterministicModelOracle(eos_tok=999)
    sl_acc = mk_slots(6, 6)
    _, _, ref_pos, _ = run_single_step_reference_oracle(m_acc, sl_acc, max_context=64)
    _, _, e0_a, e1_a, fs_a, _, _ = run_bgen_mtp_tiktok_sim(
        m_acc, sl_acc, max_context=64, bug_forget_keep2_advance=True
    )
    assert e0_a.seqs_pos[1] != len(fs_a[0].held) or e0_a.seqs_pos[1] != ref_pos[0], (
        "CE2a failed to detect forgotten kept=2 pos advancement!"
    )

    # Falsifying Counterexample CE2b-1: omitting produced+1 < max_new allows illegal wlen=2 on last token!
    sl_ovr = mk_slots(3, 3)  # odd max_new -> at produced=2, produced+1==max_new MUST force wlen=1!
    _, _, _, _, _, _, wtrace_b1 = run_bgen_mtp_tiktok_sim(
        m_acc, sl_ovr, max_context=64, bug_skip_max_new_guard=True
    )
    assert any(prod_before + 1 == 3 and wlen_tr == 2 for _, prod_before, wlen_tr in wtrace_b1), (
        f"CE2b-1 failed to detect illegal wlen=2 at produced+1==max_new: {wtrace_b1}"
    )

    # Falsifying Counterexample CE2b-2: omitting alive0 guard on 2nd emit over-emits past max_new!
    got_b2, _, _, _, fs_b2, _, _ = run_bgen_mtp_tiktok_sim(
        m_acc, sl_ovr, max_context=64, bug_skip_max_new_guard=True, bug_skip_alive0_guard=True
    )
    assert any(fs_b2[b].produced > sl_ovr[b].max_new or len(got_b2[b]) > sl_ovr[b].max_new for b in (0, 1)), (
        f"CE2b-2 failed to detect max_new over-emit: produced={[fs_b2[b].produced for b in (0, 1)]}"
    )

    # Falsifying Counterexample CE2c: omitting Clean Drain of `other` leaves dangling in-flight & e0/e1 pos desync!
    sl_drn = mk_slots(6, 6)
    _, _, e0_c, e1_c, _, inf_c, _ = run_bgen_mtp_tiktok_sim(
        m_acc, sl_drn, max_context=64, burst=1, bug_skip_clean_drain=True, run_until_all_done=False
    )
    assert inf_c != 0 and (e0_c.win != 0 or e1_c.win != 0), (
        f"CE2c failed to detect omitted Clean Drain: inflight={inf_c}, win=({e0_c.win},{e1_c.win})"
    )

    # Falsifying Counterexample CE2d: omitting GDN snap rollback on reject diverges GDN state from reference!
    m_rej = DeterministicModelOracle(eos_tok=999, draft_policy=lambda s, p, t: 888)
    sl_rej = mk_slots(4, 4)
    _, _, _, ref_gdn_d = run_single_step_reference_oracle(m_rej, sl_rej, max_context=64)
    _, _, e0_d, e1_d, _, _, _ = run_bgen_mtp_tiktok_sim(
        m_rej, sl_rej, max_context=64, bug_skip_gdn_rollback=True
    )
    assert e0_d.seqs_gdn[1] != ref_gdn_d[0] and e1_d.seqs_gdn[1] != ref_gdn_d[0], (
        "CE2d failed to detect missing GDN snap0/snap1 rollback on reject!"
    )


# ---------------------------------------------------------------------------
# R3 - R6 + R8: Core Static Source Contract Auditor (used by R9 mutation self-test!)
# ---------------------------------------------------------------------------

def audit_core_contracts(src: str) -> None:
    """Strict AST/brace-block-aware audit of Wave L3B core contracts (R3, R4, R5, R6, R8)."""
    # R8: Strict #if defined(__MUSA_BUILD__) guard isolation
    for needle in (
        "bool musa_sym_pp_bgen_mtp_tiktok(",
        "bool musa_sym_pp_bgen_step(",
        "HERD_MUSA_U4_RESERVE_MIB",
    ):
        assert is_guarded_by_musa_build(src, needle), (
            f"[R8-MUSA-GUARD] {needle!r} is NOT guarded by #if defined(__MUSA_BUILD__)"
        )

    fn_bgen_step = strip_comments(extract_function_by_name(src, "musa_sym_pp_bgen_step"))
    fn_tiktok = strip_comments(extract_function_by_name(src, "musa_sym_pp_bgen_mtp_tiktok"))
    fn_cache = strip_comments(extract_function_by_name(src, "musa_fill_expert_cache"))

    # --- R3: Delegation, Toggle Default & Fail-Closed Preconditions ---
    m_greedy = re.search(r"if\s*\(\s*!\s*sym_slot_greedy\s*\(", fn_bgen_step)
    m_deleg = re.search(
        r"if\s*\(\s*e0\.steps_guesses\s*\(\s*\)\s*\)\s*\{?\s*return\s+musa_sym_pp_bgen_mtp_tiktok\s*\(",
        fn_bgen_step,
        flags=re.S,
    )
    assert m_greedy is not None, "[R3-GREEDY] musa_sym_pp_bgen_step missing !sym_slot_greedy guard"
    assert m_deleg is not None, "[R3-DELEG] musa_sym_pp_bgen_step missing e0.steps_guesses() -> musa_sym_pp_bgen_mtp_tiktok delegation"
    assert m_greedy.start() < m_deleg.start(), (
        "[R3-GREEDY-ORDER] !sym_slot_greedy check MUST precede e0.steps_guesses() delegation"
    )

    # HERD_MUSA_BGEN_MTP_TIKTOK defaults ON (=0 disables)
    assert re.search(
        r'std::getenv\s*\(\s*"HERD_MUSA_BGEN_MTP_TIKTOK"\s*\)\s*;\s*return\s*!\s*\(\s*\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*==\s*\'0\'\s*\)',
        fn_tiktok,
        flags=re.S,
    ), "[R3-TOGGLE] HERD_MUSA_BGEN_MTP_TIKTOK must default ON and disable only when v[0] == '0'"

    for tag, pat in (
        ("R3-BATCH-MTP-ON", r"!\s*musa_batch_mtp_enabled\s*\(\s*\)"),
        ("R3-ACTIVE-EQ-2", r"(?:active_b\.size\s*\(\s*\)\s*!=\s*2|N\s*<\s*2)"),
        ("R3-NO-EP2", r"sym_ep2_is_ready\s*\(\s*\)"),
        ("R3-CAN-TAKE-PAIR", r"!\s*sym_pp_can_take_pair\s*\(\s*&e0\s*,\s*2\s*\)"),
        ("R3-WLOGITS-3", r"e1->wlogits_rows_\s*<\s*3"),
        ("R3-DRAFT-PICKS-PTRS", r"!\s*e1->draft_\s*\|\|\s*!\s*e1->hn_\s*\|\|\s*!\s*e1->d_picks_\s*\|\|\s*!\s*e1->h_picks_"),
        ("R3-STEP-SNAP-GUARD", r"e0\.rec_n_\s*>\s*0\s*&&\s*!\s*e0\.step_snap_.*e1->rec_n_\s*>\s*0\s*&&\s*!\s*e1->step_snap_"),
        ("R3-MTP-MAP-EMPTY", r"sym_batch_mtp_map\s*\(\s*\)\.count\s*\(\s*&e0\s*\)\s*!=\s*0"),
        ("R3-POS-EQUAL", r"p0\s*!=\s*p1"),
        ("R3-MAX-CONTEXT-ENTRY", r"p0\s*\+\s*2\s*>\s*e0\.opt_\.max_context"),
        ("R3-BUDGET-GUARD", r"sl\.produced\s*\+\s*1\s*<\s*sl\.max_new"),
        ("R3-HELD-CONTEXT-GUARD", r"sl\.held\.size\s*\(\s*\)\s*\)\s*\+\s*3\s*<=\s*e0\.max_context\s*\(\s*\)"),
    ):
        assert re.search(pat, fn_tiktok, flags=re.S), f"[{tag}] Missing precondition guard matching {pat!r}"

    # --- R4: Disjoint Pick/Host Slots, Fused picks=true, Lightweight ev_dr Overlap ---
    assert re.search(r"cudaEventCreateWithFlags\s*\(\s*&ev_dr\s*,\s*cudaEventDisableTiming\s*\)", fn_tiktok), (
        "[R4-EV-CREATE] Missing non-timing ev_dr creation"
    )
    assert re.search(r"if\s*\(\s*ev_mark\s*\).*cudaEventRecord\s*\(\s*ev_mark\s*,\s*st1\s*\)", fn_tiktok, flags=re.S), (
        "[R4-EV-RECORD] launch_draft_slot must record ev_mark on st1"
    )

    # Extract steady loop body specifically
    steady_loop = extract_brace_block(fn_tiktok, "for (int beat = 0; beat < max_beats; ++beat)")

    # Wave M10-F allows `dr0_dst = b2_wlen3_ready ? 3 : 2` (always >= 2, disjoint from stage1[0..1] and stage1[0..2] under wlen3).
    dr_dst_var = None
    m_dr_dst = re.search(r"\bconst\s+int\s+(\w+)\s*=\s*[^;]*\?\s*([3-9])\s*:\s*([2-9])\s*;", fn_tiktok)
    if m_dr_dst:
        dr_dst_var = m_dr_dst.group(1)
    dst_pat = rf"(?:2|{re.escape(dr_dst_var)})" if dr_dst_var else r"2"

    m_dr_call = re.search(
        rf"launch_draft_slot\s*\(\s*cur\s*,\s*{dst_pat}\s*,\s*(?:cur|mb_cur)\s*,\s*ev_dr\s*(?:,\s*[^)]*)?\)",
        steady_loop,
    )
    assert m_dr_call is not None, (
        "[R4-DISJOINT-DRAFT] Steady loop MUST call launch_draft_slot(cur, 2|dr0_dst>=2, cur|mb_cur, ev_dr) "
        "(dst_slot>=2 isolated from stage1[0..1], host_slot isolated from peer)"
    )

    m_ev_sync = re.search(r"cudaEventSynchronize\s*\(\s*ev_dr\s*\)", steady_loop)
    assert m_ev_sync is not None, "[R4-EV-SYNC] Steady loop MUST synchronize ONLY on lightweight ev_dr"
    m_st1_other = re.search(
        r"sym_pp_window_stage1\s*\(\s*e1\s*,\s*S\s*\[\s*(?:other|size_t\s*\(\s*nxt\s*\))\s*\]\.toks\s*,\s*S\s*\[\s*(?:other|size_t\s*\(\s*nxt\s*\))\s*\]\.wlen\s*,\s*true\s*,\s*(?:other|mb_nxt)\s*,\s*0\s*,\s*S\s*\[\s*(?:other|size_t\s*\(\s*nxt\s*\))\s*\]\.snap1\s*,\s*S\s*\[\s*(?:other|size_t\s*\(\s*nxt\s*\))\s*\]\.snap_key\s*\)",
        steady_loop[: m_ev_sync.start()],
        flags=re.S,
    )
    assert m_st1_other is not None, (
        "[R4-STAGE1-PICKS-TRUE] Steady loop MUST call sym_pp_window_stage1(e1, S[nxt].toks, "
        "S[nxt].wlen, true, mb_nxt, 0, S[nxt].snap1, S[nxt].snap_key)"
    )
    assert not re.search(
        r"sym_pp_window_stage1\s*\(\s*e1\s*,\s*S\s*\[\s*(?:other|size_t\s*\(\s*nxt\s*\))\s*\]\.toks\s*,\s*S\s*\[\s*(?:other|size_t\s*\(\s*nxt\s*\))\s*\]\.wlen\s*,\s*false\s*,",
        steady_loop,
        flags=re.S,
    ), "[R4-STAGE1-PICKS-TRUE] FORBIDDEN picks=false in steady loop sym_pp_window_stage1(nxt)!"
    assert m_dr_call.start() < m_st1_other.start() < m_ev_sync.start(), (
        "[R4-OVERLAP-ORDER] Required order: launch_draft_slot(cur,2|dr0_dst,mb_cur,ev_dr) -> "
        "enqueue stage1(nxt) -> cudaEventSynchronize(ev_dr)"
    )

    # FORBIDDEN: full-stream cudaStreamSynchronize(st1) between enqueueing stage1(nxt) and reading h_picks_[2|dr0_dst]
    m_read_pick2 = re.search(rf"e1->h_picks_\s*\[\s*{dst_pat}\s*\]\.token", steady_loop[m_ev_sync.start():])
    assert m_read_pick2 is not None, (
        "[R4-PICK2-READ] Must read e1->h_picks_[2|dr0_dst].token strictly AFTER cudaEventSynchronize(ev_dr)"
    )
    pick2_abs_end = m_ev_sync.start() + m_read_pick2.end()
    between_st1_and_pick2 = steady_loop[m_st1_other.end() : pick2_abs_end]
    assert not re.search(r"cudaStreamSynchronize\s*\(\s*st1\s*\)", between_st1_and_pick2), (
        "[R4-NO-ST1-SERIALIZE] FORBIDDEN cudaStreamSynchronize(st1) between stage1(nxt) enqueue and ev_dr harvest!"
    )

    # Prime stage1(0) must also pass picks=true
    assert re.search(
        r"sym_pp_window_stage1\s*\(\s*e1\s*,\s*S\s*\[\s*0\s*\]\.toks\s*,\s*S\s*\[\s*0\s*\]\.wlen\s*,\s*true\s*,\s*0\s*,\s*0\s*,",
        fn_tiktok,
        flags=re.S,
    ), "[R4-PRIME-PICKS-TRUE] Prime sym_pp_window_stage1(S[0]) must pass picks=true"

    # --- R5: Per-Seq GDN Snap Rollback, blk.40 draft_rows, Clean Drain & RAII CleanupGuard ---
    assert re.search(r"e0\.step_snap_\s*\+\s*size_t\s*\(\s*s\s*\)\s*\*\s*size_t\s*\(\s*e0\.rec_n_\s*\)", fn_tiktok), (
        "[R5-SNAP0-OFFSET] snap0 must index e0.step_snap_ by size_t(s) * size_t(e0.rec_n_)"
    )
    assert re.search(r"e1->step_snap_\s*\+\s*size_t\s*\(\s*s\s*\)\s*\*\s*size_t\s*\(\s*e1->rec_n_\s*\)", fn_tiktok), (
        "[R5-SNAP1-OFFSET] snap1 must index e1->step_snap_ by size_t(s) * size_t(e1->rec_n_)"
    )

    keep0_blk = extract_brace_block(fn_tiktok, "auto keep_gpu0 =")
    keep1_blk = extract_brace_block(fn_tiktok, "auto keep_gpu1 =")
    has_k0_direct = bool(re.search(r"cudaMemcpyAsync\s*\(\s*e0\.state_\s*,\s*S\s*\[\s*(?:idx|size_t\s*\(\s*idx\s*\))\s*\]\.snap0", keep0_blk))
    has_k0_offset = bool(
        re.search(r"const\s+float\*\s+(\w+)\s*=\s*S\s*\[\s*(?:idx|size_t\s*\(\s*idx\s*\))\s*\]\.snap0", keep0_blk)
        and re.search(r"cudaMemcpyAsync\s*\(\s*e0\.state_\s*,\s*snap_src\s*,", keep0_blk)
    )
    assert has_k0_direct or has_k0_offset, (
        "[R5-KEEP0-ROLLBACK] keep_gpu0 missing D2D GDN rollback from S[idx].snap0"
    )
    has_k1_direct = bool(re.search(r"cudaMemcpyAsync\s*\(\s*e1->state_\s*,\s*S\s*\[\s*(?:idx|size_t\s*\(\s*idx\s*\))\s*\]\.snap1", keep1_blk))
    has_k1_offset = bool(
        re.search(r"const\s+float\*\s+(\w+)\s*=\s*S\s*\[\s*(?:idx|size_t\s*\(\s*idx\s*\))\s*\]\.snap1", keep1_blk)
        and re.search(r"cudaMemcpyAsync\s*\(\s*e1->state_\s*,\s*snap_src\s*,", keep1_blk)
    )
    assert has_k1_direct or has_k1_offset, (
        "[R5-KEEP1-ROLLBACK] keep_gpu1 missing D2D GDN rollback from S[idx].snap1"
    )
    assert re.search(
        r"e1->ahead_pos_\s*==\s*e1->pos_\s*&&\s*S\s*\[\s*(?:idx|size_t\s*\(\s*idx\s*\))\s*\]\.toks\s*\[\s*0\s*\]\s*==\s*e1->ahead_tok_.*e1->draft_rows\s*\(\s*S\s*\[\s*(?:idx|size_t\s*\(\s*idx\s*\))\s*\]\.toks\s*,\s*first\s*,\s*kept\s*\)",
        keep1_blk,
        flags=re.S,
    ), "[R5-KEEP1-DRAFT-ROWS] keep_gpu1 must check ahead_pos_/ahead_tok_ and call e1->draft_rows(toks, first, kept)"

    cg_blk = extract_brace_block(fn_tiktok, "struct CleanupGuard")
    for tag, pat in (
        ("R5-CG-EV-DESTROY", r"cudaEventDestroy\s*\(\s*ev\s*\)"),
        ("R5-CG-HOLD-H1", r"e1p->hold\s*\(\s*h1\s*\)"),
        ("R5-CG-HOLD-H0", r"e0p->hold\s*\(\s*h0\s*\)"),
        ("R5-CG-REC0", r"e0p->recorded_\s*="),
        ("R5-CG-REC1", r"e1p->recorded_\s*="),
        ("R5-CG-PREV-DEV", r"cudaSetDevice\s*\(\s*pdev\s*\)"),
    ):
        assert re.search(pat, cg_blk), f"[{tag}] CleanupGuard missing {pat!r}"

    # Clean Drain after steady loop
    after_loop_idx = fn_tiktok.find(steady_loop) + len(steady_loop)
    catch_idx = fn_tiktok.find("catch", after_loop_idx)
    assert catch_idx != -1, "[R5-CATCH] Missing catch block in musa_sym_pp_bgen_mtp_tiktok"
    drain_region = fn_tiktok[after_loop_idx:catch_idx]
    for tag, pat in (
        ("R5-DRAIN-EMIT-OTHER", r"emit_mtp_slot\s*\(\s*(?:other|nxt)\s*,\s*(?:kept_other|kept_nxt)\s*\)"),
        ("R5-DRAIN-KEEP1-OTHER", r"keep_gpu1\s*\(\s*(?:other|nxt)\s*,\s*(?:kept_other|kept_nxt)\s*\)"),
        ("R5-DRAIN-KEEP0-OTHER", r"keep_gpu0\s*\(\s*(?:other|nxt)\s*,\s*(?:kept_other|kept_nxt)\s*\)"),
        ("R5-DRAIN-SYNC-ST1", r"cudaStreamSynchronize\s*\(\s*st1\s*\)"),
        ("R5-DRAIN-SYNC-ST0", r"cudaStreamSynchronize\s*\(\s*st0\s*\)"),
    ):
        assert re.search(pat, drain_region), f"[{tag}] Clean Drain missing {pat!r}"

    # --- R6: HERD_MUSA_U4_RESERVE_MIB default 2400 MiB & >= 512 floor ---
    assert re.search(r"\bint\s+default_res\s*=\s*2400\s*;", fn_cache), (
        "[R6-RESERVE-2400] musa_fill_expert_cache must set default_res = 2400"
    )
    assert re.search(
        r'std::getenv\s*\(\s*"HERD_MUSA_U4_RESERVE_MIB"\s*\).*?parsed\s*>=\s*512',
        fn_cache,
        flags=re.S,
    ), "[R6-RESERVE-ENV] HERD_MUSA_U4_RESERVE_MIB override with >= 512 floor guard missing"


# ---------------------------------------------------------------------------
# R7: Deep Adversarial Edge-Hazard Audit (Real-Bug Hunters!)
# ---------------------------------------------------------------------------

def audit_adversarial_edge_hazards(src: str) -> None:
    """Falsifying checks for subtle cross-sequence & error-recovery defects in seams.cpp.

    Each assertion here targets a concrete failure mode verified against upstream Engine::hold /
    Engine::image_at / Engine::bind semantics in third_party/upstream/engine/src/poly/engine.cpp.
    """
    fn_tiktok = strip_comments(extract_function_by_name(src, "musa_sym_pp_bgen_mtp_tiktok"))
    errors: list[str] = []

    # R7a-1: Entry loop checks slot s = b + 1 WITHOUT calling e0.hold(s) or checking e0.seqs_[s].images.
    # Calling bare e0.image_at(...) reads e0.images_ of whichever sequence is currently bound (e0.bound_),
    # NOT sequence s! (Upstream engine.cpp:2034 swaps images_ inside take_bound/hold).
    entry_loop = extract_brace_block(
        fn_tiktok,
        "for (int idx = 0; idx < N; ++idx)" if "for (int idx = 0; idx < N; ++idx)" in fn_tiktok
        else "for (int idx = 0; idx < 2; ++idx)",
    )
    has_entry_seq_image_guard = bool(
        re.search(r"\be0\.hold\s*\(\s*s\s*\)", entry_loop)
        or re.search(r"seqs_\s*\[\s*(?:size_t\s*\(\s*)?s\s*\)?\s*\]\.images", entry_loop)
        or re.search(r"s\s*==\s*e0\.bound_[^;]*\?[^;]*e0\.image_at", entry_loop)
    )
    if re.search(r"\be0\.image_at\s*\(", entry_loop) and not has_entry_seq_image_guard:
        errors.append(
            "[R7a-ENTRY-IMAGE-WRONG-SEQ] Entry loop calls bare e0.image_at(...) without e0.hold(s) or "
            "per-seq e0.seqs_[s].images check; Engine::image_at() inspects currently-bound e0.images_ "
            "(e0.bound_), NOT slot sequence s! (Counterexample: seq 0 has no images, seq 1 has an image at p0 -> entry guard silently passes!)"
        )

    # R7a-2: can_guess_next is called from launch_draft_slot(cur) where e1->hold(S[cur].seq) is active,
    # while e0 is STILL bound to S[other].seq (or home0 during Prime)!
    can_guess_blk = extract_brace_block(fn_tiktok, "auto can_guess_next =")
    if re.search(r"\be0\.image_at\s*\(", can_guess_blk):
        errors.append(
            "[R7a-GUESS-IMAGE-WRONG-SEQ] can_guess_next() calls e0.image_at(...), but at its call site "
            "inside launch_draft_slot(cur), e1 holds S[cur].seq while e0 is bound to S[other].seq (or home0)! "
            "Must query e1->image_at(...) (which holds S[cur].seq) instead of e0.image_at(...)."
        )

    # R7a-3: want_next_cur in steady loop runs right after keep_gpu1(cur) (e1 holds cur) and BEFORE
    # keep_gpu0(cur) (e0 still holds other)! Calling e0.image_at(e1->pos_) checks other's images at cur's pos!
    steady_loop = extract_brace_block(fn_tiktok, "for (int beat = 0; beat < max_beats; ++beat)")
    m_want = re.search(r"const\s+bool\s+want_next_cur\s*=(.*?);", steady_loop, flags=re.S)
    assert m_want is not None, "[R7a-WANT-NEXT-MISSING] want_next_cur declaration missing in steady loop"
    if re.search(r"\be0\.image_at\s*\(", m_want.group(1)):
        errors.append(
            "[R7a-STEADY-IMAGE-WRONG-SEQ] want_next_cur evaluates e0.image_at(e1->pos_) while e1 holds "
            "S[cur].seq and e0 STILL holds S[other].seq! Must query e1->image_at(e1->pos_)."
        )

    # R7b: Prime stage1(S[0]) failure fallback after stage0(S[0]) ALREADY set e0.win_ = S[0].wlen!
    # Returning false with e0.win_ > 0 causes upstream Engine::bind() to throw:
    #   "bind: a window's tokens are not kept yet" (engine.cpp:2058).
    m_prime_st1_fail = re.search(
        r"if\s*\(\s*!\s*sym_pp_window_stage1\s*\(\s*e1\s*,\s*S\s*\[\s*0\s*\]\.toks.*?return\s+false\s*;\s*\}",
        fn_tiktok,
        flags=re.S,
    )
    if m_prime_st1_fail is not None:
        fail_body = m_prime_st1_fail.group(0)
        if not re.search(r"\be0\.win_\s*=\s*0\s*;", fail_body):
            errors.append(
                "[R7b-PRIME-STAGE1-FAIL-DIRTY-WIN] Prime `if (!sym_pp_window_stage1(e1, S[0]...))` returns "
                "`false` after `sym_pp_window_stage0(&e0, S[0]...)` already mutated `e0.win_ = S[0].wlen` "
                "(and GPU0 GDN `e0.state_`), WITHOUT resetting `e0.win_ = 0`! Upstream fallback calls "
                "`e0.bind(...)` which throws `std::logic_error(\"bind: a window's tokens are not kept yet\")`."
            )

    if errors:
        raise AssertionError("Real edge-hazard defect(s) detected in seams.cpp:\n  - " + "\n  - ".join(errors))


# ---------------------------------------------------------------------------
# R9: 16 Targeted Adversarial In-Memory Negative Mutations (0 False Negatives)
# ---------------------------------------------------------------------------

def test_r9_adversarial_negative_mutations(golden_src: str) -> None:
    # Baseline MUST pass core contracts first so every mutation catch is genuine (no masked errors)!
    audit_core_contracts(golden_src)

    mutations: list[tuple[str, str, str, str]] = [
        # (name, target_substr, replacement_substr, expected_error_tag)
        (
            "M01_draft_slot_collision_dst0",
            "launch_draft_slot(cur, dr0_dst, mb_cur, ev_dr",
            "launch_draft_slot(cur, 0, mb_cur, ev_dr",
            "R4-DISJOINT-DRAFT",
        ),
        (
            "M02_draft_host_slot_collision_other",
            "launch_draft_slot(cur, dr0_dst, mb_cur, ev_dr",
            "launch_draft_slot(cur, dr0_dst, mb_nxt, ev_dr",
            "R4-DISJOINT-DRAFT",
        ),
        (
            "M03_replace_ev_dr_with_st1_stream_sync",
            "(void)cudaEventSynchronize(ev_dr);",
            "(void)cudaStreamSynchronize(st1);",
            "R4-EV-SYNC",
        ),
        (
            "M04_inject_extra_st1_sync_before_ev_dr",
            "(void)cudaEventSynchronize(ev_dr);",
            "(void)cudaStreamSynchronize(st1); (void)cudaEventSynchronize(ev_dr);",
            "R4-NO-ST1-SERIALIZE",
        ),
        (
            "M05_stage1_other_picks_false_full_vocab_d2h",
            "e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, /*picks=*/true, mb_nxt, 0,\n                    S[size_t(nxt)].snap1, S[size_t(nxt)].snap_key",
            "e1, S[size_t(nxt)].toks, S[size_t(nxt)].wlen, /*picks=*/false, mb_nxt, 0,\n                    S[size_t(nxt)].snap1, S[size_t(nxt)].snap_key",
            "R4-STAGE1-PICKS-TRUE",
        ),
        (
            "M06_wlogits_rows_lt2_allows_pick2_oob",
            "e0.wlogits_rows_ < 2 || e1->wlogits_rows_ < 3",
            "e0.wlogits_rows_ < 2 || e1->wlogits_rows_ < 2",
            "R3-WLOGITS-3",
        ),
        (
            "M07_drop_step_snap_guard",
            "if ((e0.rec_n_ > 0 && !e0.step_snap_) || (e1->rec_n_ > 0 && !e1->step_snap_))",
            "if (false)",
            "R3-STEP-SNAP-GUARD",
        ),
        (
            "M08_drop_greedy_guard_before_delegation",
            "if (!sym_slot_greedy(slots[b])) return false;",
            "/* greedy check removed */",
            "R3-GREEDY",
        ),
        (
            "M09_default_toggle_off_instead_of_on",
            "const char* v = std::getenv(\"HERD_MUSA_BGEN_MTP_TIKTOK\");\n        return !(v && v[0] == '0');",
            "const char* v = std::getenv(\"HERD_MUSA_BGEN_MTP_TIKTOK\");\n        return (v && v[0] == '1');",
            "R3-TOGGLE",
        ),
        (
            "M10_drop_max_new_budget_guard_in_can_guess",
            "(sl.produced + 1 < sl.max_new) &&",
            "(true) &&",
            "R3-BUDGET-GUARD",
        ),
        (
            "M11_drop_sym_batch_mtp_map_guard",
            "if (sym_batch_mtp_map().count(&e0) != 0) return false;",
            "/* map guard removed */",
            "R3-MTP-MAP-EMPTY",
        ),
        (
            "M12_drop_cleanup_guard_event_destroy",
            "if (ev) (void)cudaEventDestroy(ev);",
            "/* leaked ev_dr */",
            "R5-CG-EV-DESTROY",
        ),
        (
            "M13_drop_cleanup_guard_restore_home0",
            "try { e0p->hold(h0); } catch (...) {}",
            "/* leaked bound0 */",
            "R5-CG-HOLD-H0",
        ),
        (
            "M14_drop_clean_drain_keep_gpu0_other",
            "keep_gpu1(nxt, kept_nxt);\n        keep_gpu0(nxt, kept_nxt);",
            "keep_gpu1(nxt, kept_nxt);\n        /* dropped keep0(nxt) */",
            "R5-DRAIN-KEEP0-OTHER",
        ),
        (
            "M15_drop_keep1_gdn_snap_rollback",
            "(void)cudaMemcpyAsync(e1->state_, snap_src, size_t(e1->rec_n_) * sizeof(float),",
            "// dropped snap1 rollback\n                (void)0; if (false) (void)cudaMemcpyAsync(nullptr, nullptr, 0,",
            "R5-KEEP1-ROLLBACK",
        ),
        (
            "M16_revert_u4_reserve_mib_to_3400",
            "int default_res = 2400;",
            "int default_res = 3400;",
            "R6-RESERVE-2400",
        ),
        (
            "M17_drop_steps_guesses_delegation",
            "if (e0.steps_guesses()) {\n        return musa_sym_pp_bgen_mtp_tiktok(e0, session, slots, active_b, is_eos_fn);\n    }",
            "if (e0.steps_guesses()) return false;",
            "R3-DELEG",
        ),
        (
            "M18_leak_bgen_mtp_tiktok_outside_musa_build",
            "bool musa_sym_pp_bgen_mtp_tiktok(",
            "#endif\nbool musa_sym_pp_bgen_mtp_tiktok(",
            "R8-MUSA-GUARD",
        ),
    ]

    for name, target, repl, expected_tag in mutations:
        # Scope ring-body mutations to musa_sym_pp_bgen_mtp_tiktok when target also appears in O-13b packed helper above
        ring_pos = golden_src.find("bool musa_sym_pp_bgen_mtp_tiktok(")
        if ring_pos != -1 and not name.startswith(("M16_", "M17_", "M18_")):
            assert target in golden_src[ring_pos:], f"Mutation setup error ({name}): target anchor not found in ring fn"
            count = 0 if name == "M03_replace_ev_dr_with_st1_stream_sync" else 1
            mutated = golden_src[:ring_pos] + (
                golden_src[ring_pos:].replace(target, repl) if count == 0 else golden_src[ring_pos:].replace(target, repl, 1)
            )
        else:
            assert target in golden_src, f"Mutation setup error ({name}): target anchor not found in seams.cpp"
            mutated = golden_src.replace(target, repl, 1)
        try:
            audit_core_contracts(mutated)
        except AssertionError as exc:
            assert expected_tag in str(exc), (
                f"Mutation {name} caught by WRONG assertion! expected tag={expected_tag!r}, got: {exc}"
            )
        else:
            raise AssertionError(f"FALSE NEGATIVE: mutation {name} was NOT caught by audit_core_contracts!")

    # Also verify R7 edge-hazard auditor is satisfiable (0 false positives when patched cleanly in-memory)
    patched_r7 = (
        golden_src.replace(
            "e0.image_at(p0) || e0.image_at(p0 + 1)",
            "((s == e0.bound_) ? (e0.image_at(p0) || e0.image_at(p0 + 1)) : false)",
            1,
        )
        .replace("!e0.image_at(pos) && !e0.image_at(pos + 1)", "!e1->image_at(pos) && !e1->image_at(pos + 1)", 1)
        .replace("!e0.image_at(e1->pos_)", "!e1->image_at(e1->pos_)", 1)
        .replace(
            "cudaSetDevice(0); (void)cudaStreamSynchronize(st0);\n            return false;",
            "cudaSetDevice(0); (void)cudaStreamSynchronize(st0);\n            e0.win_ = 0;\n            return false;",
            1,
        )
    )
    audit_adversarial_edge_hazards(patched_r7)


# ---------------------------------------------------------------------------
# Runner: execute ALL suites and report full breakdown without hiding any RED!
# ---------------------------------------------------------------------------

def main() -> int:
    src = SEAMS_CPP.read_text(encoding="utf-8")
    suites: list[tuple[str, Callable[[], None]]] = [
        ("R1_physical_slot_zero_race_and_overlap", test_r1_physical_slot_zero_race_and_overlap),
        ("R2_cct_state_machine_matrix_12x_and_4ce", test_r2_cct_state_machine_matrix_and_counterexamples),
        ("R3_R6_R8_core_source_contracts", lambda: audit_core_contracts(src)),
        ("R9_adversarial_negative_mutations_18x", lambda: test_r9_adversarial_negative_mutations(src)),
        ("R7_adversarial_edge_hazards_real_bugs", lambda: audit_adversarial_edge_hazards(src)),
    ]
    passed = 0
    failed = 0
    for name, fn in suites:
        try:
            fn()
            print(f"[PASS] {name}")
            passed += 1
        except AssertionError as exc:
            print(f"[FAIL] {name}:\n{exc}\n")
            failed += 1
    print(f"\nWave L3B QA Summary: {passed}/{len(suites)} passed, {failed} failed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
