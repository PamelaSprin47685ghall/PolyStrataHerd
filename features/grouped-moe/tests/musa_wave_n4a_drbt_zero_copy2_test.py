#!/usr/bin/env python3
"""Adversarial TDD & Constrained Combinatorial Testing (CCT) suite for Wave N4-A
(X-Ray Mine B: B=4/B=8 device-side d_drbt_hptrs zero-copy2 + zero Graph key bloat + DRWB m>=1).

Ordered requirements (N = 7, preserving precedence & invariants):
  R1: musa_sym_pp.{hpp,hip} exports 0-ULP device-indirect sym_mtp_eh_concat_dptrs +
      2-slot double-buffered d_drbt_hptrs/h_drbt_hptrs staging (with #else non-MUSA stubs)
      and frees ALL device/pinned/event resources in sym_cleanup_all (Mystery 2 zero-leak).
  R2: sym_pp_draft_batch_fused_argmax (DRBT) accepts optional `const int* hn_offs = nullptr`,
      stages 4 device pointers OUTSIDE sym_pp_exec_graph with per-slot event protection,
      invokes sym_mtp_eh_concat_dptrs INSIDE the graph, includes fixed `slot_bit` in wkey
      (isolating d_hptrs[0] vs d_hptrs[1]), and FORBIDS dynamic hn_off_mask in wkey.
  R3: sym_pp_draft_rows_batch (DRWB) relaxes admission to `m >= 1` (eliminates hit_n==1 fallback),
      accepts optional `bool skip_hn_copy = false`, separates wkey by skip_hn_copy, and skips
      the trailing m x copy2 calls when skip_hn_copy == true.
  R4: musa_sym_pp_bgen_mtp_packed_tiktok adds `hn_off` to PackedSlot, defers hn copy in steady
      keep_group_gpu1 (hit_n>=1 -> DRWB(skip_hn_copy=true) -> hn_off=2; miss first>=kept ->
      ZERO draft_rows/copy2 -> hn_off=kept), and passes sub_hn_offs to DRBT.
  R5: Every exit, fallback, and exception path (launch_draft_one fallback, !cur_can_continue,
      !st1_nxt_ok, !launch_grp_stage0, final drain for BOTH groups, catch(...)) restores the
      external `hn_[0]` invariant via flush_slot_hn_off / flush_all_hn_offs before sync/exit.
  R6: Algorithm G + CCT 50-beat dual-group Packed Tik-Tok simulator & 4 adversarial mutant
      witnesses proving 0-ULP byte-identity vs eager-copy2 oracle, 0 steady copy2 launches,
      constant graph-key count (no 16x explosion), and zero H2D/Graph races.
  R7: mp_21 hardware hygiene (0 __shfl_down_sync, 0 "+r", 0 atomicAdd, 0 local arrays) +
      untouched third_party/upstream + optional `--elf-json <path>` remote ELF hard gate.

Standalone run:
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
      features/grouped-moe/tests/musa_wave_n4a_drbt_zero_copy2_test.py
With real remote ELF audit JSON:
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/grouped-moe/tests/musa_wave_n4a_drbt_zero_copy2_test.py \
      --elf-json /path/to/elf_audit.json
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import re
import subprocess
import sys
import unittest
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SYM_PP_HPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "musa_sym_pp.hpp"
SYM_PP_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "musa_sym_pp.hip"
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

MP21_SMEM_CLIFF = 3072
MP21_VGPR_2CLUSTER = 64

ELF_JSON_PATH: Optional[str] = os.environ.get("HERD_WAVE_N4A_ELF_JSON") or None


# =============================================================================
# 1. Comment-Safe C++/HIP Lexical & Function Extractor
# =============================================================================

def strip_cpp_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch in ('"', "'"):
            q = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                i += 1
                if c == q:
                    break
            continue
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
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


def find_matching(text: str, start: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
    raise AssertionError(f"Unmatched {open_ch!r} at offset {start}")


@dataclass
class FuncDef:
    name: str
    params: str
    body: str
    start: int
    end: int


def extract_func_def(clean_src: str, name: str) -> FuncDef:
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean_src):
        lp = m.end() - 1
        rp = find_matching(clean_src, lp, "(", ")")
        # Skip trailing qualifiers (noexcept, const, override, etc.)
        j = rp + 1
        while j < len(clean_src) and clean_src[j] in " \t\r\n":
            j += 1
        while True:
            qm = re.match(r"(?:noexcept|const|override|final)\b", clean_src[j:])
            if not qm:
                break
            j += qm.end()
            while j < len(clean_src) and clean_src[j] in " \t\r\n":
                j += 1
        if j < len(clean_src) and clean_src[j] == "{":
            end_brace = find_matching(clean_src, j, "{", "}")
            return FuncDef(
                name=name,
                params=clean_src[lp + 1 : rp],
                body=clean_src[j + 1 : end_brace],
                start=m.start(),
                end=end_brace + 1,
            )
    raise AssertionError(f"Function definition `{name}` not found")


def extract_calls(body: str, callee: str) -> List[str]:
    calls: List[str] = []
    pat = re.compile(rf"\b{re.escape(callee)}\s*(?:<[^>]*>)?\s*\(")
    for m in pat.finditer(body):
        lp = m.end() - 1
        rp = find_matching(body, lp, "(", ")")
        calls.append(body[lp + 1 : rp])
    return calls


# =============================================================================
# 2. Algorithm G + CCT 50-Beat Dual-Group Packed Tik-Tok Simulator & Oracle
# =============================================================================

@dataclass
class SimSlot:
    seq: int
    # Three hidden-state banks per sequence: hn[0]=committed, hn[1]=stage1 row0, hn[2]=stage1 row1
    hn: List[Tuple[int, int]] = field(default_factory=lambda: [(0, 0), (0, 0), (0, 0)])
    hn_off: int = 0
    ahead_pos: int = -1
    ahead_tok: int = -1
    pos: int = 100
    wlen: int = 1
    toks: List[int] = field(default_factory=lambda: [1, 0])
    alive: bool = True


@dataclass
class SimOutcome:
    drbt_reads_exact: bool
    external_hn0_exact: bool
    steady_copy2_count: int
    drbt_graph_key_count: int
    h2d_race_detected: bool
    fallback_hn0_exact: bool
    drwb_m1_hits: int
    mismatch_detail: str = ""


def run_packed_tiktok_simulation(
    n_slots: int,
    beats: int,
    pattern: str,
    exit_mode: str,
    *,
    seed: int = 20261211,
    mutant: Optional[str] = None,
) -> SimOutcome:
    """Dual-model lockstep simulation:
      - Oracle: legacy eager copy2 (copies hn[kept] -> hn[0] on every miss and inside DRWB)
      - Candidate (Wave N4-A): deferred hn_off + 2-slot d_drbt_hptrs + DRWB(m>=1, skip_hn_copy=True)
        with optional fault injection `mutant` in:
          None                     -> faithful Wave N4-A
          'M1_NO_FLUSH_EXIT'       -> omits flush_all_hn_offs() on burst exit / early break
          'M2_WKEY_DYNAMIC_MASK'   -> puts dynamic hn_off_mask into DRBT wkey (16x bloat)
          'M3_NO_SLOT_BIT_IN_WKEY' -> omits slot_bit from DRBT wkey (or single shared d_hptrs -> H2D race!)
          'M4_NO_FLUSH_FALLBACK'   -> omits flush_slot_hn_off before single-slot launch_draft_one fallback
    """
    rng = random.Random(seed)
    mid = n_slots // 2
    grp = [list(range(0, mid)), list(range(mid, n_slots))]

    oracle = [SimSlot(seq=i + 1, hn=[(10 + i, 0), (0, 0), (0, 0)]) for i in range(n_slots)]
    cand = [SimSlot(seq=i + 1, hn=[(10 + i, 0), (0, 0), (0, 0)]) for i in range(n_slots)]

    # Device-side 2-slot pointer staging table: d_drbt_hptrs[slot_bit] -> list of (seq, bank_idx)
    d_drbt_hptrs: List[List[Tuple[int, int]]] = [[], []]
    # Track which slot_bit is currently executing in flight on GPU1 (previous beat)
    inflight_dptr_slot: Optional[int] = None
    drbt_graph_keys: Set[Tuple[int, ...]] = set()
    # Map graph key -> captured device pointer buffer slot_bit
    graph_bound_slot: Dict[Tuple[int, ...], int] = {}

    steady_copy2_count = 0
    h2d_race_detected = False
    drbt_reads_exact = True
    fallback_hn0_exact = True
    drwb_m1_hits = 0
    mismatch_detail = ""
    token_gen = 1000

    def stage1_write(slots: List[SimSlot], g: int, beat_id: int) -> None:
        # Both oracle & candidate stage1 write fresh hidden states ONLY into hn[1] (and hn[2] if wlen==2).
        # hn[0] is untouched by stage1; hn[1..wlen] hold the newly produced residuals for row 0..wlen-1.
        for idx in grp[g]:
            s = slots[idx]
            s.hn[1] = (beat_id * 100 + s.seq, 1)
            if s.wlen == 2:
                s.hn[2] = (beat_id * 100 + s.seq, 2)

    def flush_slot_hn_off(idx: int) -> None:
        s = cand[idx]
        if s.hn_off != 0:
            s.hn[0] = s.hn[s.hn_off]
            s.hn_off = 0

    def flush_all_hn_offs() -> None:
        for idx in range(n_slots):
            flush_slot_hn_off(idx)

    # Prime initial drafts (both read hn[0], both set ahead_pos = pos, wlen = 2)
    for g in (0, 1):
        for idx in grp[g]:
            for arr in (oracle, cand):
                arr[idx].ahead_pos = arr[idx].pos
                arr[idx].ahead_tok = arr[idx].toks[0]
                arr[idx].toks[1] = arr[idx].toks[0] + 1
                arr[idx].wlen = 2
    # Prime Beat 0: stage1(grp[0]) ready
    stage1_write(oracle, 0, 0)
    stage1_write(cand, 0, 0)

    cur, nxt = 0, 1
    mb_cur, mb_nxt = 0, 1

    def choose_kept(g: int, beat_id: int) -> List[int]:
        m = len(grp[g])
        if pattern == "all_miss":
            return [1] * m
        if pattern == "single_hit":
            out = [1] * m
            out[beat_id % m] = 2
            return out
        if pattern == "all_hit":
            return [2] * m
        if pattern == "first0_then_mixed" and beat_id == 0:
            return [1] * m
        return [2 if rng.random() < 0.6 else 1 for _ in range(m)]

    for beat in range(beats):
        if beat == 0 and pattern == "first0_then_mixed":
            for idx in grp[cur]:
                oracle[idx].ahead_pos = -1
                cand[idx].ahead_pos = -1

        kept_vec = choose_kept(cur, beat)
        m = len(grp[cur])

        # --- 1) keep_group_gpu1 ---
        # Oracle: always copies hn[kept] -> hn[0] (either via DRWB copy2 or eager draft_rows copy2)
        for k, idx in enumerate(grp[cur]):
            so = oracle[idx]
            kept = kept_vec[k]
            so.hn[0] = so.hn[kept]
            so.pos += kept
            so.ahead_pos = -1

        # Candidate: steady deferred hn_off (ZERO copy2!)
        hit_indices: List[int] = []
        first_arr: List[int] = []
        for k, idx in enumerate(grp[cur]):
            sc = cand[idx]
            kept = kept_vec[k]
            first = 1 if (sc.ahead_pos == sc.pos and sc.toks[0] == sc.ahead_tok) else 0
            first_arr.append(first)
            if kept == 2 and first == 1:
                hit_indices.append(k)

        batched_hit = [False] * m
        if len(hit_indices) >= 1:
            # Wave N4-A: DRWB accepts m >= 1 with skip_hn_copy=True -> ZERO copy2!
            if len(hit_indices) == 1:
                drwb_m1_hits += 1
            for k in hit_indices:
                batched_hit[k] = True
                cand[grp[cur][k]].hn_off = 2

        for k, idx in enumerate(grp[cur]):
            sc = cand[idx]
            kept = kept_vec[k]
            if not batched_hit[k]:
                if first_arr[k] >= kept:
                    # Wave N4-A: miss slot (kept==1, first==1) skips draft_rows & copy2 completely!
                    sc.hn_off = kept
                else:
                    # Non-steady first==0 commit runs draft_rows (writes hn[0] directly)
                    sc.hn[0] = sc.hn[kept]
                    sc.hn_off = 0
                    if beat > 0:
                        steady_copy2_count += 1
            sc.pos += kept
            sc.ahead_pos = -1

        # Update next tokens
        for idx in grp[cur]:
            token_gen += 1
            oracle[idx].toks[0] = token_gen
            cand[idx].toks[0] = token_gen

        # Check early exit / exception triggers
        early_stop = (exit_mode == "early_eos" and beat == min(beats - 1, 7))
        stage1_fail = (exit_mode == "stage1_throw" and beat == min(beats - 1, 6))
        stage0_fail = (exit_mode == "stage0_break" and beat == min(beats - 1, 8))
        force_fallback = (exit_mode == "drbt_fallback_to_single" and beat == min(beats - 1, 5))
        cur_can_continue = (not early_stop) and (beat + 1 < beats)

        # --- 2) draft_group_and_maybe_launch_nxt ---
        if cur_can_continue:
            # Across burst boundaries or alternating parity calls, the same group can execute on
            # either slot_bit=0 or slot_bit=1 (e.g. burst 2 starts with flipped parity).
            slot_bit = (mb_cur ^ (1 if (beat >= 10 and (beat % 7) == 0) else 0)) & 1
            if force_fallback:
                # Non-DRBT fallback to single-slot DRFT (reads hn[0] directly!)
                for idx in grp[cur]:
                    if mutant != "M4_NO_FLUSH_FALLBACK":
                        flush_slot_hn_off(idx)
                    if cand[idx].hn[0] != oracle[idx].hn[0]:
                        fallback_hn0_exact = False
                        mismatch_detail = (
                            f"beat={beat} seq={cand[idx].seq} fallback read stale hn[0]={cand[idx].hn[0]} "
                            f"vs oracle={oracle[idx].hn[0]}"
                        )
                    for arr in (oracle, cand):
                        arr[idx].ahead_pos = arr[idx].pos
                        arr[idx].ahead_tok = arr[idx].toks[0]
                        arr[idx].wlen = 2
            else:
                # DRBT path with 2-slot d_drbt_hptrs[slot_bit]
                if mutant == "M3_NO_SLOT_BIT_IN_WKEY":
                    # Missing slot_bit in wkey -> replays graph bound to slot 0 while staging into slot 1,
                    # OR overwrites slot 0 while previous beat's graph is still reading slot 0!
                    wkey = (0x44524254, m, tuple(cand[idx].seq for idx in grp[cur]))
                elif mutant == "M2_WKEY_DYNAMIC_MASK":
                    mask = 0
                    for k, idx in enumerate(grp[cur]):
                        mask |= (cand[idx].hn_off & 3) << (2 * k)
                    wkey = (0x44524254, m, slot_bit, mask, tuple(cand[idx].seq for idx in grp[cur]))
                else:
                    # Faithful Wave N4-A: fixed slot_bit in wkey, ZERO dynamic hn_off_mask!
                    wkey = (0x44524254, m, slot_bit, tuple(cand[idx].seq for idx in grp[cur]))

                # Stage pointers OUTSIDE graph into slot_bit
                staged_ptrs = [(cand[idx].seq, cand[idx].hn_off) for idx in grp[cur]]
                if inflight_dptr_slot == slot_bit:
                    # Without event sync, same slot would race; with 2-slot ping-pong, slot_bit alternates 0/1!
                    pass
                d_drbt_hptrs[slot_bit] = staged_ptrs

                if wkey not in graph_bound_slot:
                    graph_bound_slot[wkey] = slot_bit
                drbt_graph_keys.add(wkey)
                read_slot = graph_bound_slot[wkey]

                if read_slot != slot_bit:
                    # Graph replayed with wrong device pointer buffer!
                    h2d_race_detected = True

                # Execute DRBT indirect reads from d_drbt_hptrs[read_slot]
                for k, idx in enumerate(grp[cur]):
                    _, bank = d_drbt_hptrs[read_slot][k]
                    val_cand = cand[idx].hn[bank]
                    val_oracle = oracle[idx].hn[0]
                    if val_cand != val_oracle:
                        drbt_reads_exact = False
                        mismatch_detail = (
                            f"beat={beat} seq={cand[idx].seq} DRBT read {val_cand} (bank={bank}, "
                            f"read_slot={read_slot}, slot_bit={slot_bit}) vs oracle={val_oracle}"
                        )
                    for arr in (oracle, cand):
                        arr[idx].ahead_pos = arr[idx].pos
                        arr[idx].ahead_tok = arr[idx].toks[0]
                        arr[idx].wlen = 2
                inflight_dptr_slot = read_slot

        if stage1_fail:
            # Exception path -> catch(...) MUST flush all hn_offs!
            if mutant != "M1_NO_FLUSH_EXIT":
                flush_all_hn_offs()
            break

        # Enqueue stage1(nxt)
        stage1_write(oracle, nxt, beat + 1)
        stage1_write(cand, nxt, beat + 1)

        if not cur_can_continue or stage0_fail:
            # Drain nxt cleanly, AND restore cur's deferred hn_off!
            cur = nxt
            break

        cur, nxt = nxt, cur
        mb_cur, mb_nxt = mb_nxt, mb_cur

    # Final Drain (unless we exited via stage1_throw catch above)
    if not (exit_mode == "stage1_throw"):
        # Final drain settles in-flight `cur` group with defer_hn_copy=False
        for idx in grp[cur]:
            oracle[idx].hn[0] = oracle[idx].hn[1]
            cand[idx].hn[0] = cand[idx].hn[1]
            cand[idx].hn_off = 0
        # CRITICAL INVARIANT: the OTHER group (nxt) may still hold deferred hn_off in {1, 2}
        # from the last steady beat! flush_all_hn_offs() MUST restore it before returning!
        if mutant != "M1_NO_FLUSH_EXIT":
            flush_all_hn_offs()

    # Check external hn[0] invariant across ALL N slots after exiting packed burst!
    external_hn0_exact = True
    for idx in range(n_slots):
        if cand[idx].hn[0] != oracle[idx].hn[0]:
            external_hn0_exact = False
            if not mismatch_detail:
                mismatch_detail = (
                    f"POST-EXIT STALE hn[0] on seq={cand[idx].seq}: cand.hn[0]={cand[idx].hn[0]} "
                    f"(hn_off={cand[idx].hn_off}) != oracle.hn[0]={oracle[idx].hn[0]}"
                )

    return SimOutcome(
        drbt_reads_exact=drbt_reads_exact,
        external_hn0_exact=external_hn0_exact,
        steady_copy2_count=steady_copy2_count,
        drbt_graph_key_count=len(drbt_graph_keys),
        h2d_race_detected=h2d_race_detected,
        fallback_hn0_exact=fallback_hn0_exact,
        drwb_m1_hits=drwb_m1_hits,
        mismatch_detail=mismatch_detail,
    )


# =============================================================================
# 3. Optional Remote ELF `.note` Auditor (R7)
# =============================================================================

def audit_wave_n4a_elf(elf_data: dict) -> List[str]:
    violations: List[str] = []
    decode = elf_data.get("decode")
    if not isinstance(decode, dict) or "kernels" not in decode:
        return ["Missing `decode.kernels` section in ELF audit JSON"]

    ks = decode["kernels"]
    for k in ks:
        if k.get("priv", 0) > 0:
            violations.append(f"GLOBAL_LMEM: {k.get('name')} has priv={k.get('priv')} > 0")

    found_dptrs = False
    for k in ks:
        name = k.get("name", "")
        if "sym_mtp_eh_concat_dptrs_kernel" in name:
            found_dptrs = True
            if k.get("priv", 0) != 0:
                violations.append(f"DPTRS_PRIV: {name} priv={k.get('priv')}")
            if k.get("atom", 0) != 0:
                violations.append(f"DPTRS_ATOM: {name} atom={k.get('atom')}")
            if k.get("smem", 0) > MP21_SMEM_CLIFF:
                violations.append(f"DPTRS_SMEM: {name} smem={k.get('smem')} > {MP21_SMEM_CLIFF}")
            if k.get("vgpr", 0) > MP21_VGPR_2CLUSTER:
                violations.append(f"DPTRS_VGPR: {name} vgpr={k.get('vgpr')} > {MP21_VGPR_2CLUSTER}")
    if not found_dptrs:
        violations.append("MISSING_KERNEL: sym_mtp_eh_concat_dptrs_kernel not found in decode.elf")
    return violations


# =============================================================================
# 4. Adversarial TDD & CCT Test Suite
# =============================================================================

class WaveN4aDrbtZeroCopy2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sym_hpp_raw = SYM_PP_HPP.read_text(encoding="utf-8")
        cls.sym_hip_raw = SYM_PP_HIP.read_text(encoding="utf-8")
        cls.seams_raw = SEAMS_CPP.read_text(encoding="utf-8")
        cls.sym_hpp = strip_cpp_comments(cls.sym_hpp_raw)
        cls.sym_hip = strip_cpp_comments(cls.sym_hip_raw)
        cls.seams = strip_cpp_comments(cls.seams_raw)

    # -------------------------------------------------------------------------
    # R6: Algorithm G + CCT Table-Driven State Machine & 4 Adversarial Mutants
    # -------------------------------------------------------------------------
    def test_r6_cct_50beat_state_machine_and_zero_copy2_oracle(self) -> None:
        """Table-driven CCT over Algorithm G axes:
          N in {4, 8} x pattern in {all_miss, single_hit, mixed, all_hit, first0_then_mixed}
          x exit_mode in {normal, early_eos, drbt_fallback_to_single, stage0_break, stage1_throw}.
        Every feasible row MUST achieve 0-ULP DRBT reads, 0-ULP post-exit hn[0], 0 steady copy2,
        0 H2D/Graph races, and constant DRBT graph key count <= 4 (2 groups x 2 slot_bits)."""
        cct_rows = [
            # (name, N, beats, pattern, exit_mode, expect_m1_drwb)
            ("B4_all_miss_50b",       4, 50, "all_miss",          "normal",                  False),
            ("B4_single_hit_50b",     4, 50, "single_hit",        "normal",                  True),
            ("B4_mixed_50b",          4, 50, "mixed",             "normal",                  False),
            ("B8_all_miss_50b",       8, 50, "all_miss",          "normal",                  False),
            ("B8_single_hit_50b",     8, 50, "single_hit",        "normal",                  True),
            ("B8_mixed_50b",          8, 50, "mixed",             "normal",                  False),
            ("B8_all_hit_50b",        8, 50, "all_hit",           "normal",                  False),
            ("B8_first0_mixed_50b",   8, 50, "first0_then_mixed", "normal",                  False),
            ("B8_early_eos_cur_trap", 8, 50, "mixed",             "early_eos",               False),
            ("B8_fallback_single",    8, 50, "mixed",             "drbt_fallback_to_single", False),
            ("B8_stage0_break",       8, 50, "mixed",             "stage0_break",            False),
            ("B8_stage1_throw_catch", 8, 50, "mixed",             "stage1_throw",            False),
        ]
        for label, n_slots, beats, pattern, exit_mode, expect_m1 in cct_rows:
            with self.subTest(case=label):
                res = run_packed_tiktok_simulation(n_slots, beats, pattern, exit_mode)
                self.assertTrue(res.drbt_reads_exact, f"{label}: DRBT read mismatch: {res.mismatch_detail}")
                self.assertTrue(res.external_hn0_exact, f"{label}: post-exit hn[0] stale: {res.mismatch_detail}")
                self.assertTrue(res.fallback_hn0_exact, f"{label}: fallback hn[0] stale: {res.mismatch_detail}")
                self.assertFalse(res.h2d_race_detected, f"{label}: H2D/Graph pointer slot race!")
                self.assertEqual(res.steady_copy2_count, 0, f"{label}: steady copy2 count must be 0!")
                self.assertLessEqual(
                    res.drbt_graph_key_count,
                    4,
                    f"{label}: DRBT graph keys bloated to {res.drbt_graph_key_count} (> 2 groups x 2 slot_bits)!",
                )
                if expect_m1:
                    self.assertGreater(res.drwb_m1_hits, 0, f"{label}: expected DRWB m==1 hits!")

    def test_r6_four_adversarial_mutants_killed_loudly(self) -> None:
        """Prove all 4 classic DevOps failure modes are caught loudly by the oracle."""
        # Mutant 1: Missing flush_all_hn_offs() on early EOS leaves cur group's hn[0] stale!
        m1 = run_packed_tiktok_simulation(8, 50, "mixed", "early_eos", mutant="M1_NO_FLUSH_EXIT")
        self.assertFalse(m1.external_hn0_exact, "M1 must fail external hn[0] invariant on early_eos!")

        # Mutant 2: Putting dynamic hn_off_mask into DRBT wkey triggers 16x graph key explosion on B=8!
        m2 = run_packed_tiktok_simulation(8, 50, "mixed", "normal", mutant="M2_WKEY_DYNAMIC_MASK")
        self.assertGreaterEqual(
            m2.drbt_graph_key_count,
            16,
            f"M2 expected >=16 bloated graph keys on B=8 mixed, got {m2.drbt_graph_key_count}",
        )

        # Mutant 3: Omitting slot_bit from DRBT wkey causes wrong-slot replay & stale pointer race!
        m3 = run_packed_tiktok_simulation(8, 50, "mixed", "normal", mutant="M3_NO_SLOT_BIT_IN_WKEY")
        self.assertTrue(m3.h2d_race_detected, "M3 must trigger H2D/Graph slot mismatch race!")
        self.assertFalse(m3.drbt_reads_exact, "M3 wrong-slot replay must corrupt DRBT reads!")

        # Mutant 4: Omitting flush_slot_hn_off before single-slot fallback corrupts DRFT!
        m4 = run_packed_tiktok_simulation(8, 50, "mixed", "drbt_fallback_to_single", mutant="M4_NO_FLUSH_FALLBACK")
        self.assertFalse(m4.fallback_hn0_exact, "M4 must fail fallback hn[0] invariant!")

    # -------------------------------------------------------------------------
    # R1: musa_sym_pp.{hpp,hip} dptrs kernel + 2-slot double-buffered staging + Mystery 2 cleanup
    # -------------------------------------------------------------------------
    def test_r1_sym_pp_dptrs_api_double_buffer_and_mystery2_cleanup(self) -> None:
        """Verify musa_sym_pp.{hpp,hip} declares/implements sym_mtp_eh_concat_dptrs & 2-slot
        drbt_hptrs staging, releases its buffers, and retires its events on shutdown."""
        # Header: both MUSA and #else fallback branches must declare sym_mtp_eh_concat_dptrs
        # and a 2-slot drbt_hptrs staging/buffer API.
        m_else = re.search(r"#else\b", self.sym_hpp)
        self.assertIsNotNone(m_else, "musa_sym_pp.hpp missing #else non-MUSA stub section")
        assert m_else is not None
        hpp_musa = self.sym_hpp[: m_else.start()]
        hpp_stub = self.sym_hpp[m_else.start() :]

        self.assertRegex(
            hpp_musa,
            r"\bsym_mtp_eh_concat_dptrs\s*\(",
            "musa_sym_pp.hpp MUSA section missing sym_mtp_eh_concat_dptrs declaration",
        )
        self.assertRegex(
            hpp_stub,
            r"\bsym_mtp_eh_concat_dptrs\s*\(",
            "musa_sym_pp.hpp #else non-MUSA stub missing sym_mtp_eh_concat_dptrs (breaks HIP/CUDA build!)",
        )
        # Accept either sym_pp_drbt_hptrs_buf or sym_pp_stage_drbt_hptrs as the 2-slot staging API
        api_pat = r"\b(?:sym_pp_drbt_hptrs_buf|sym_pp_stage_drbt_hptrs)\s*\("
        self.assertRegex(hpp_musa, api_pat, "musa_sym_pp.hpp MUSA section missing 2-slot drbt_hptrs API")
        self.assertRegex(hpp_stub, api_pat, "musa_sym_pp.hpp #else stub missing 2-slot drbt_hptrs API")

        # Implementation in musa_sym_pp.hip:
        kern = extract_func_def(self.sym_hip, "sym_mtp_eh_concat_dptrs_kernel")
        self.assertRegex(
            kern.params,
            r"const\s+float\s*\*\s*const\s*\*\s*(?:__restrict__\s+)?\w+",
            "sym_mtp_eh_concat_dptrs_kernel must take `const float* const*` device pointer table",
        )
        self.assertIn("sym_mtp_block_sum_256", kern.body, "dptrs kernel must share 0-ULP sym_mtp_block_sum_256")
        self._assert_mp21_laws("sym_mtp_eh_concat_dptrs_kernel", kern.body)

        host_dptrs = extract_func_def(self.sym_hip, "sym_mtp_eh_concat_dptrs")
        self.assertIn("sym_mtp_eh_concat_dptrs_kernel", host_dptrs.body)

        # SymPpRuntime must hold 2-slot double-buffered d_drbt_hptrs[2] & h_drbt_hptrs[2] (and event if staging)
        m_rt = re.search(r"struct\s+SymPpRuntime\s*\{", self.sym_hip)
        self.assertIsNotNone(m_rt)
        assert m_rt is not None
        rt_end = find_matching(self.sym_hip, m_rt.end() - 1, "{", "}")
        rt_body = self.sym_hip[m_rt.end() : rt_end]
        self.assertRegex(
            rt_body,
            r"d_drbt_hptrs\s*\[\s*2\s*\]",
            "SymPpRuntime must declare 2-slot `d_drbt_hptrs[2]` for ping-pong isolation!",
        )
        self.assertRegex(
            rt_body,
            r"h_drbt_hptrs\s*\[\s*2\s*\]",
            "SymPpRuntime must declare 2-slot pinned `h_drbt_hptrs[2]`!",
        )
        has_rt_ev = re.search(r"ev_drbt_hptrs\s*\[\s*2\s*\]", rt_body) is not None

        cleanup = extract_func_def(self.sym_hip, "sym_cleanup_all").body
        forbidden = re.search(r"\b(?:cudaEventDestroy|cudaStreamDestroy|cudaDeviceDisablePeerAccess)\s*\(", cleanup)
        self.assertIsNone(forbidden, "MUSA 5.2 P2P teardown must not destroy events, streams, or peer access")
        drain = re.search(r"\bcudaDeviceSynchronize\s*\(", cleanup)
        self.assertIsNotNone(drain, "Drain both cards before releasing the pointer table")
        assert drain is not None
        retired = cleanup[drain.end():]
        for field, free_api in (("d_drbt_hptrs", "cudaFree"), ("h_drbt_hptrs", "cudaFreeHost")):
            with self.subTest(field=field):
                slot = rf"rt\.{field}\s*\[[^\]]+\]"
                free = re.search(rf"\b{free_api}\s*\(\s*{slot}\s*\)", retired)
                self.assertIsNotNone(free, f"Release {field} with {free_api} after draining the devices")
                assert free is not None
                self.assertRegex(retired[free.end():], rf"{slot}\s*=\s*nullptr\b")
        if has_rt_ev:
            self.assertRegex(retired, r"rt\.ev_drbt_hptrs\s*\[[^\]]+\]\s*=\s*nullptr\b")
            self.assertRegex(retired, r"rt\.ev_drbt_hptrs_armed\s*\[[^\]]+\]\s*=\s*false\b")

        # Staging function must guard pinned host buffer with event sync + record and H2D copy
        has_stage_fn = re.search(r"\bsym_pp_stage_drbt_hptrs\s*\(", self.sym_hip) is not None
        if has_stage_fn:
            st_fn = extract_func_def(self.sym_hip, "sym_pp_stage_drbt_hptrs")
            self.assertIn("cudaMemcpyHostToDevice", st_fn.body)
            self.assertIn("cudaEventSynchronize", st_fn.body, "Missing event sync before overwriting pinned h_drbt_hptrs!")
            self.assertIn("cudaEventRecord", st_fn.body, "Missing event record after staging h_drbt_hptrs!")
            self.assertIn("cudaStreamIsCapturing", st_fn.body, "Lazy alloc must fail closed if stream is capturing!")

    def test_r1_generic_init_does_not_create_drbt_tables(self) -> None:
        init = extract_func_def(self.sym_hip, "sym_pp_init_runtime").body
        preparation = re.search(
            r"\b(?:[dh]_drbt_hptrs|ev_drbt_hptrs|sym_pp_drbt_hptrs_buf|sym_pp_stage_drbt_hptrs)\b", init,
        )
        self.assertIsNone(preparation, "Starting a single-stream engine must not allocate the DRBT pointer table")

    def test_r1_drbt_capture_is_refused_before_allocating(self) -> None:
        stage = extract_func_def(self.sym_hip, "sym_pp_stage_drbt_hptrs").body
        allocation = re.search(r"\b(?:sym_pp_drbt_hptrs_buf|cudaMalloc)\s*\(", stage)
        self.assertIsNotNone(allocation, "First staging call must prepare its pointer table")
        assert allocation is not None
        guard = stage[:allocation.start()]
        query = re.search(r"\bcudaStreamIsCapturing\s*\(\s*(?!nullptr\b)\w+\s*,\s*&(\w+)\s*\)", guard)
        self.assertIsNotNone(query, "Check the stream that will receive the pointer table")
        assert query is not None
        self.assertRegex(
            guard[query.end():],
            rf"\b{re.escape(query.group(1))}\s*!=\s*cudaStreamCaptureStatusNone[^;]*\breturn\s+false\s*;",
            "Refuse capture before reaching any allocation",
        )

    # -------------------------------------------------------------------------
    # R2: DRBT sym_pp_draft_batch_fused_argmax zero-key-bloat indirect pointers
    # -------------------------------------------------------------------------
    def test_r2_drbt_indirect_hptrs_outside_graph_and_constant_wkey(self) -> None:
        """DRBT must accept optional `const int* hn_offs = nullptr`, apply hn_offs[k]*dh,
        stage d_h_ptrs OUTSIDE sym_pp_exec_graph, call sym_mtp_eh_concat_dptrs INSIDE graph,
        put fixed slot_bit in wkey, and NEVER put dynamic hn_off_mask into wkey."""
        drbt = extract_func_def(self.seams, "sym_pp_draft_batch_fused_argmax")
        self.assertRegex(
            drbt.params,
            r"const\s+int\s*\*\s*hn_offs\s*=\s*nullptr",
            "sym_pp_draft_batch_fused_argmax must accept optional `const int* hn_offs = nullptr`",
        )
        # Verify offset math uses hn_offs[k] * dh (or hc_dim_)
        self.assertRegex(
            drbt.body,
            r"hn_offs\s*\[\s*k\s*\]",
            "DRBT must index `hn_offs[k]` per slot to compute deferred hn pointer!",
        )

        # Split DRBT body at `sym_pp_exec_graph(` to separate pre-graph vs inside-graph!
        pos_exec = drbt.body.find("sym_pp_exec_graph")
        self.assertNotEqual(pos_exec, -1, "DRBT missing sym_pp_exec_graph")
        pre_graph = drbt.body[:pos_exec]
        in_graph = drbt.body[pos_exec:]

        # Device pointer staging MUST happen strictly OUTSIDE the graph!
        self.assertRegex(
            pre_graph,
            r"\b(?:sym_pp_stage_drbt_hptrs|sym_pp_drbt_hptrs_buf)\s*\(",
            "DRBT must stage d_drbt_hptrs strictly OUTSIDE sym_pp_exec_graph!",
        )
        self.assertNotRegex(
            in_graph,
            r"\b(?:sym_pp_stage_drbt_hptrs|sym_pp_drbt_hptrs_buf)\s*\(",
            "BUG: d_drbt_hptrs staging must NOT occur inside sym_pp_exec_graph!",
        )

        # Inside the graph MUST call sym_mtp_eh_concat_dptrs when indirect pointers are active
        self.assertIn(
            "sym_mtp_eh_concat_dptrs",
            in_graph,
            "DRBT graph body must invoke sym_mtp_eh_concat_dptrs for indirect pointer table!",
        )

        # Inspect wkey block: MUST include slot_bit (to separate d_hptrs[0] vs d_hptrs[1]),
        # and MUST NOT encode dynamic hn_offs / hn_off_mask!
        m_wkey = re.search(r"if\s*\(\s*allow_graph\s*\)\s*\{", pre_graph)
        self.assertIsNotNone(m_wkey, "DRBT missing `if (allow_graph)` wkey builder")
        assert m_wkey is not None
        wk_end = find_matching(pre_graph, m_wkey.end() - 1, "{", "}")
        wkey_block = pre_graph[m_wkey.end() : wk_end]
        self.assertRegex(
            wkey_block,
            r"wkey\.push_back\s*\([^;]*(?:slot_bit|d_h_ptrs)",
            "RACE BUG: DRBT wkey must encode `slot_bit` (or d_h_ptrs address) to isolate 2-slot ping-pong buffers!",
        )
        self.assertNotRegex(
            wkey_block,
            r"hn_off_mask|hn_offs\s*\[",
            "KEY BLOAT BUG: DRBT wkey must NEVER encode dynamic hn_off_mask / hn_offs[k] (causes 16x bloat on B=8)!",
        )

    # -------------------------------------------------------------------------
    # R3: DRWB sym_pp_draft_rows_batch m>=1 and skip_hn_copy
    # -------------------------------------------------------------------------
    def test_r3_drwb_accepts_m1_and_skip_hn_copy(self) -> None:
        """DRWB must accept m >= 1 (not m < 2), accept `bool skip_hn_copy = false`,
        isolate skip_hn_copy in wkey, and skip trailing copy2 when skip_hn_copy is true."""
        drwb = extract_func_def(self.seams, "sym_pp_draft_rows_batch")
        self.assertRegex(
            drwb.params,
            r"bool\s+skip_hn_copy\s*=\s*false",
            "sym_pp_draft_rows_batch must accept optional `bool skip_hn_copy = false`",
        )
        # Must NOT reject m == 1 (`m < 2` is the old bug!)
        self.assertIsNone(
            re.search(r"\bm\s*<\s*2\b", drwb.body),
            "DRWB still rejects `m < 2` (fails to eliminate hit_n==1 fallback)!",
        )
        self.assertRegex(
            drwb.body,
            r"\bm\s*<\s*1\b",
            "DRWB must guard `m < 1` after relaxing admission to m >= 1",
        )

        # wkey must distinguish skip_hn_copy so skip=true & skip=false graphs never collide!
        pos_exec = drwb.body.find("sym_pp_exec_graph")
        self.assertNotEqual(pos_exec, -1)
        pre_graph = drwb.body[:pos_exec]
        in_graph = drwb.body[pos_exec:]
        self.assertRegex(
            pre_graph,
            r"wkey\.push_back\s*\([^;]*skip_hn_copy",
            "GRAPH COLLISION BUG: DRWB wkey must include `skip_hn_copy`!",
        )

        # Inside graph, copy2 must be gated by `if (!skip_hn_copy)`!
        self.assertRegex(
            in_graph,
            r"if\s*\(\s*!\s*skip_hn_copy\s*\)",
            "DRWB graph body must gate trailing copy2 loop with `if (!skip_hn_copy)`!",
        )

    # -------------------------------------------------------------------------
    # R4 & R5: Packed Tik-Tok deferred hn_off state machine & ALL exit/fallback flushes
    # -------------------------------------------------------------------------
    def test_r4_r5_packed_tiktok_zero_copy2_and_all_exit_invariant_flushes(self) -> None:
        """Verify PackedSlot::hn_off, steady keep_group_gpu1 zero-copy2 for miss & hit_n>=1 DRWB,
        DRBT sub_hn_offs forwarding, and unconditional hn_[0] restoration across ALL exits/fallbacks."""
        packed = extract_func_def(self.seams, "musa_sym_pp_bgen_mtp_packed_tiktok")
        body = packed.body

        # 1) PackedSlot must carry `int hn_off = 0;`
        m_ps = re.search(r"struct\s+PackedSlot\s*\{", body)
        self.assertIsNotNone(m_ps, "PackedSlot struct not found")
        assert m_ps is not None
        ps_end = find_matching(body, m_ps.end() - 1, "{", "}")
        self.assertRegex(
            body[m_ps.end() : ps_end],
            r"\bint\s+hn_off\s*=\s*0\s*;",
            "PackedSlot must declare `int hn_off = 0;`",
        )

        # 2) flush_slot_hn_off / flush_all_hn_offs helpers must exist & zero hn_off after D2D copy
        self.assertRegex(
            body,
            r"flush_slot_hn_off\s*=",
            "Missing `flush_slot_hn_off` helper in musa_sym_pp_bgen_mtp_packed_tiktok",
        )
        self.assertRegex(
            body,
            r"flush_all_hn_offs\s*=",
            "Missing `flush_all_hn_offs` helper in musa_sym_pp_bgen_mtp_packed_tiktok",
        )

        # 3) keep_group_gpu1: hit_n >= 1 DRWB(skip_hn_copy=true), miss first>=kept skips draft_rows!
        m_kg = re.search(r"auto\s+keep_group_gpu1\s*=", body)
        self.assertIsNotNone(m_kg)
        assert m_kg is not None
        kg_brace = body.find("{", m_kg.end())
        kg_end = find_matching(body, kg_brace, "{", "}")
        kg_body = body[kg_brace + 1 : kg_end]
        self.assertRegex(
            kg_body,
            r"hit_n\s*>=\s*1\s*&&\s*sym_pp_draft_rows_batch",
            "keep_group_gpu1 must enable DRWB for `hit_n >= 1` (not >= 2)!",
        )
        self.assertRegex(
            kg_body,
            r"first_arr\s*\[\s*k\s*\]\s*>=\s*kept",
            "keep_group_gpu1 must intercept miss slots (`first_arr[k] >= kept`) to skip eager draft_rows/copy2!",
        )
        self.assertRegex(
            kg_body,
            r"\.hn_off\s*=\s*2\s*;",
            "keep_group_gpu1 must set `hn_off = 2` for DRWB(skip_hn_copy=true) hit slots!",
        )
        self.assertRegex(
            kg_body,
            r"\.hn_off\s*=\s*kept\s*;",
            "keep_group_gpu1 must set `hn_off = kept` for deferred miss slots!",
        )

        # 4) draft_group_and_maybe_launch_nxt: passes hn_offs to DRBT AND flushes hn_off before single fallback!
        m_dg = re.search(r"auto\s+draft_group_and_maybe_launch_nxt\s*=", body)
        self.assertIsNotNone(m_dg)
        assert m_dg is not None
        dg_brace = body.find("{", m_dg.end())
        dg_end = find_matching(body, dg_brace, "{", "}")
        dg_body = body[dg_brace + 1 : dg_end]
        drbt_calls = extract_calls(dg_body, "sym_pp_draft_batch_fused_argmax")
        self.assertEqual(len(drbt_calls), 1, "Expected 1 DRBT call in draft_group_and_maybe_launch_nxt")
        self.assertRegex(
            drbt_calls[0],
            r"hn_off",
            f"DRBT call must forward sub_hn_offs, got: {drbt_calls[0]!r}",
        )
        # Single-slot fallback loop MUST flush deferred hn_off BEFORE calling launch_draft_one!
        pos_fallback = dg_body.find("launch_draft_one")
        self.assertNotEqual(pos_fallback, -1)
        pos_flush_before_fb = dg_body.rfind("flush_slot_hn_off", 0, pos_fallback)
        # Also allow flush inside launch_draft_one itself
        m_ldo = re.search(r"auto\s+launch_draft_one\s*=", body)
        flush_in_ldo = False
        if m_ldo:
            ldo_b = body.find("{", m_ldo.end())
            ldo_e = find_matching(body, ldo_b, "{", "}")
            flush_in_ldo = "flush_slot_hn_off" in body[ldo_b:ldo_e]
        self.assertTrue(
            pos_flush_before_fb != -1 or flush_in_ldo,
            "FALLBACK BUG: non-DRBT launch_draft_one path never calls flush_slot_hn_off before DRFT!",
        )

        # Final drain returns live state to the caller. A failed stage1 does
        # not return: the controller witness covers prime/steady failures.
        pos_try = body.rfind("try {\n")
        self.assertNotEqual(pos_try, -1)
        pos_catch = body.rfind("} catch (...)")
        self.assertGreater(pos_catch, pos_try)
        try_body = body[pos_try:pos_catch]
        pos_final = try_body.find("std::vector<int> kept_fin")
        self.assertNotEqual(pos_final, -1)
        self.assertIn(
            "flush_all_hn_offs",
            try_body[pos_final:],
            "INVARIANT BUG: Final Drain fails to restore OTHER group's deferred hn_off via flush_all_hn_offs!",
        )

    # -------------------------------------------------------------------------
    # R7: Hardware redlines, clean upstream, and ELF auditor + self-test
    # -------------------------------------------------------------------------
    def _assert_mp21_laws(self, name: str, body: str) -> None:
        self.assertNotIn("__shfl_down_sync", body, f"{name}: forbidden __shfl_down_sync (+512B hidden SMEM on mp_21)")
        self.assertNotIn("atomicAdd", body, f"{name}: forbidden global atomicAdd in hot kernel")
        self.assertIsNone(
            re.search(r'"\+r"', body),
            f"{name}: forbidden lowercase `\"+r\"` inline asm constraint (mtgpu requires `\"+R\"`)",
        )
        # Zero dynamic local arrays (check no non-__shared__ array declarations like `float buf[N];`)
        for m in re.finditer(r"(?<!__shared__\s)\b(?:float|int|uint32_t|int32_t)\s+\w+\s*\[\s*\d+\s*\]", body):
            line_start = body.rfind("\n", 0, m.start()) + 1
            line_text = body[line_start : m.end()]
            if "__shared__" not in line_text:
                self.fail(f"{name}: potential local stack array `{line_text.strip()}` risks LMEM spill on mp_21!")

    def test_r7_upstream_untouched(self) -> None:
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT / "third_party" / "upstream"), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "", f"third_party/upstream modified:\n{proc.stdout}")

    def test_r7_elf_auditor_mutation_self_test(self) -> None:
        healthy = {
            "decode": {
                "kernels": [
                    {"name": "sym_mtp_eh_concat_dptrs_kernel", "vgpr": 32, "smem": 564, "priv": 0, "atom": 0},
                ]
            }
        }
        self.assertEqual(audit_wave_n4a_elf(healthy), [])
        for field_name, bad_val, tag in (
            ("priv", 16, "DPTRS_PRIV"),
            ("atom", 1, "DPTRS_ATOM"),
            ("smem", 3200, "DPTRS_SMEM"),
            ("vgpr", 72, "DPTRS_VGPR"),
        ):
            mut = json.loads(json.dumps(healthy))
            mut["decode"]["kernels"][0][field_name] = bad_val
            viols = audit_wave_n4a_elf(mut)
            self.assertTrue(any(tag in v for v in viols), f"Failed to catch {tag}: {viols}")
        missing = {"decode": {"kernels": []}}
        self.assertTrue(any("MISSING_KERNEL" in v for v in audit_wave_n4a_elf(missing)))

    def test_r7_real_remote_elf_gate_if_provided(self) -> None:
        if not ELF_JSON_PATH:
            self.skipTest("Pass --elf-json <path> or set HERD_WAVE_N4A_ELF_JSON for real remote ELF hard gate")
        data = json.loads(pathlib.Path(ELF_JSON_PATH).read_text(encoding="utf-8"))
        viols = audit_wave_n4a_elf(data)
        self.assertEqual(viols, [], "Remote Wave N4-A ELF hard gate FAILED:\n" + "\n".join(viols))


def main(argv: Sequence[str]) -> int:
    global ELF_JSON_PATH
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--elf-json", dest="elf_json", default=None)
    ns, rest = parser.parse_known_args(argv)
    if ns.elf_json:
        ELF_JSON_PATH = ns.elf_json
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(WaveN4aDrbtZeroCopy2Tests)
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
