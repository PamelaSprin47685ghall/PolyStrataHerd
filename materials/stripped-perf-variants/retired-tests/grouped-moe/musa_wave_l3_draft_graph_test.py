#!/usr/bin/env python3
"""Wave L3 Adversarial TDD Contract & CCT Suite:
blk.40 Whole-Draft MUSA Graph + Fused draft_rows U3 Argmax + --batch-mtp Zero Mid-Loop Sync.

Ordered requirement set (N = 9, hazard & lifecycle precedence):
  R1: Cross-room(1) OOB & special-mode Graph guard: when i > 0 and pos_ + i >= room(1)
      (e.g. pos_=255, i=1, room(1)=256), OR image_at(pos_+i) / basinkv_on() / kv_ring()>0 /
      opt_.dump / !all_cached() / bell_ / card_far_ / !hn_ / card_rows()<n_used_ /
      HERD_MUSA_DRAFT_GRAPH=0, Whole-Draft Graph MUST NOT replay/capture (fail-closed safe path).
      HERD_MUSA_DRAFT_GRAPH MUST default ON (=0 disables).
  R2: Whole-Draft Graph wkey 6-tuple completeness & namespace isolation:
      (exclusive magic != 0x53594D10/20/30, bound_, step0_flag (i==0 ? 0 : 1),
       head_key(n_layer_, 1), draft_rows, dst_slot). Omitting any single element causes silent
      cross-seq / cross-step / cross-room / cross-slot GPU memory corruption.
  R3: Single-stream Engine::draft(int32_t token, int i, float* prob) seam registration &
      multi-GPU forwarding:
      - _ZN6strata4poly6Engine5draftEiiPf registered with Pad::compiler inside #if __MUSA_BUILD__.
      - Forward to e->next_ when next_ != nullptr (NEVER run draft on GPU0).
      - Fail-closed fallback on block_guess_ / !draft_ / OOB token / OOB pos_+i / special modes.
      - Update ahead_pos_ = pos_ & ahead_tok_ = token STRICTLY when i == 0 (NEVER overwrite on i > 0).
      - Guard nullptr prob before writing *prob.
  R4: Graph boundary & in-graph dependency ordering + fused draft_rows U3 argmax:
      - OUTSIDE Graph: e->input() -> pinned staging + H2D to cur_ & (pos, turn) -> at_, with
        staging stomp protection (per-slot staging and/or H2D event wait/mark).
      - INSIDE Graph: MUST NOT call draft_input_q4() or cudaEventSynchronize/cudaStreamSynchronize.
      - Strict in-graph order: q4_mtp_eh_concat -> lin(d_proj_) -> gr_read(hc_attn) ->
        block_attend -> gr_read_after_write(hc_ffn) -> moe_router -> moe_shared -> moe_card ->
        layer_tail -> flush_pending_moe_combine() -> cudaMemcpyAsync(own, r_, D2D) ->
        gr_read(d_hc_head_) -> imma_u3_lmhead_argmax(..., dr) -> 8B D2H to h_picks_ + dst_slot,
        with fail-closed lin + likeliest + 8B D2H fallback on U3 decline.
  R5: musa_sym_pp_draft_many zero mid-loop cudaStreamSynchronize + multi-slot isolation:
      - Common n <= slot_cap (including 2-stream --batch-mtp n=2): ZERO unconditional per-slot
        cudaStreamSynchronize inside the slot loop; ONE batched sync after the loop.
      - Large n > slot_cap: chunked flush so d_picks_/h_picks_ NEVER overflow.
      - Per-slot d_picks_+slot / h_picks_+slot isolation (both fused & fallback paths).
      - Update ahead_pos_ & ahead_tok_ INSIDE hold(seqs[i]) scope before switching seq.
      - Invalid seq or pos_+2 > max_context leaves guesses[i] = -1 without shifting other slots.
  R6: musa_q4_draft_step backward compatibility: direct calls MUST still materialize full
      draft_rows() logits into e->logits_ + finish_logits(e->logits_, 1).
  R7: sym_pp_graph_cap() LRU budget >= 16 so 2-stream --batch-mtp (eval + window + draft) runs
      at steady state with ZERO graph evictions.
  R8: Strict #if defined(__MUSA_BUILD__) compilation guard isolation (CUDA/ROCm/Metal safe).
  R9: Adversarial negative mutation self-checks (>= 13 targeted DevOps shortcuts verified caught).
"""

from __future__ import annotations

import pathlib
import re
import sys
from collections import OrderedDict
from dataclasses import dataclass, field

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

EXISTING_GRAPH_MAGICS = {0x53594D10, 0x53594D20, 0x53594D30}
DRAFT_SYMBOL = "_ZN6strata4poly6Engine5draftEiiPf"


# ---------------------------------------------------------------------------
# Helpers: comment stripping, balanced brace extraction, #if __MUSA_BUILD__ audit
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
    return extract_brace_block(src, m.group(0).lstrip("\n"), max(0, m.start() - 1))


def split_call_args(code: str, call_pos: int) -> list[str]:
    """Extract top-level comma-separated arguments starting at '(' after call_pos."""
    open_idx = code.find("(", call_pos)
    assert open_idx != -1, "Missing '(' for function call"
    args: list[str] = []
    cur: list[str] = []
    depth_p = depth_b = depth_c = 0
    in_str = in_chr = False
    i, n = open_idx + 1, len(code)
    while i < n:
        c = code[i]
        if in_str:
            cur.append(c)
            if c == "\\" and i + 1 < n:
                i += 1
                cur.append(code[i])
            elif c == '"':
                in_str = False
        elif in_chr:
            cur.append(c)
            if c == "\\" and i + 1 < n:
                i += 1
                cur.append(code[i])
            elif c == "'":
                in_chr = False
        else:
            if c == '"':
                in_str = True
                cur.append(c)
            elif c == "'":
                in_chr = True
                cur.append(c)
            elif c == "(":
                depth_p += 1
                cur.append(c)
            elif c == ")":
                if depth_p == 0 and depth_b == 0 and depth_c == 0:
                    arg = "".join(cur).strip()
                    if arg or args:
                        args.append(arg)
                    return args
                depth_p -= 1
                cur.append(c)
            elif c == "[":
                depth_b += 1
                cur.append(c)
            elif c == "]":
                depth_b -= 1
                cur.append(c)
            elif c == "{":
                depth_c += 1
                cur.append(c)
            elif c == "}":
                depth_c -= 1
                cur.append(c)
            elif c == "," and depth_p == 0 and depth_b == 0 and depth_c == 0:
                args.append("".join(cur).strip())
                cur = []
            else:
                cur.append(c)
        i += 1
    raise AssertionError("Unbalanced parentheses in call")


def is_inside_musa_guard(src: str, token: str) -> bool:
    """Return True iff token occurs >= 1 time (outside comments) and EVERY hit is under __MUSA_BUILD__."""
    stack: list[tuple[bool, bool]] = []
    hits = 0
    for raw in src.splitlines():
        line = re.sub(r"//[^\n]*", "", raw).strip()
        m = re.match(r"^#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", line)
        if m:
            kw, expr = m.group(1), m.group(2).strip()
            if kw == "ifdef":
                stack.append((expr == "__MUSA_BUILD__", expr == "__MUSA_BUILD__"))
            elif kw == "ifndef":
                stack.append((expr == "__MUSA_BUILD__", False))
            elif kw == "if":
                pos = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)) and not re.search(
                    r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr
                )
                stack.append((pos, pos))
            elif kw == "elif":
                if stack:
                    pos = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)) and not re.search(
                        r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr
                    )
                    stack[-1] = (pos, pos)
            elif kw == "else":
                if stack:
                    was_m, was_p = stack[-1]
                    stack[-1] = (was_m, (not was_p) if was_m else False)
            elif kw == "endif":
                if stack:
                    stack.pop()
            continue
        if token in line:
            hits += 1
            if not any(active for _, active in stack):
                return False
    return hits > 0


# ---------------------------------------------------------------------------
# Part A: Constrained Combinatorial Testing (CCT) — Table-Driven State Models
# ---------------------------------------------------------------------------

def engine_room(pos: int, n: int = 1) -> int:
    """Upstream Engine::room(n): smallest power of 2 >= max(64, pos + n)."""
    need = max(64, pos + n)
    r = 64
    while r < need:
        r <<= 1
    return r


def head_key_blk40(pos: int, qsa_active: bool = False) -> int:
    """Upstream Qwen4::head_key(n_layer_, 1) models room(1) & dense->QSA mode."""
    rk = engine_room(pos, 1)
    return rk | (1 << 20 if qsa_active else 0)


@dataclass
class DraftGraphCase:
    name: str
    pos: int
    i: int
    env_on: bool = True
    all_cached: bool = True
    has_hn: bool = True
    bell: bool = False
    card_far: bool = False
    dump: bool = False
    image_at: bool = False
    basinkv: bool = False
    kv_ring: int = 0
    has_u4: bool = True
    has_slots: bool = True
    card_rows_ok: bool = True
    # Expected outcome signature: (allow_fused_fastpath, allow_graph, kv_safe)
    expect_fastpath: bool = True
    expect_graph: bool = True


def eval_draft_graph_admission(c: DraftGraphCase) -> tuple[bool, bool, bool]:
    """Reference contract model for R1 admission & cross-room(1) safety."""
    room1 = engine_room(c.pos, 1)
    fast_ok = (
        c.all_cached
        and c.has_hn
        and not c.bell
        and not c.card_far
        and not c.dump
        and c.has_u4
        and c.has_slots
        and c.card_rows_ok
    )
    if not fast_ok:
        return (False, False, True)
    cross_room = (c.i > 0) and (c.pos + c.i >= room1)
    allow_graph = (
        c.env_on
        and not cross_room
        and not c.image_at
        and not c.basinkv
        and c.kv_ring == 0
    )
    # Invariant: if graph is allowed, target KV index MUST lie strictly inside recorded room(1)
    kv_safe = (not allow_graph) or (c.pos + c.i < room1)
    return (True, allow_graph, kv_safe)


def test_cct_r1_cross_room_and_admission_matrix() -> None:
    """R1 CCT Table: error-prone boundary & special-mode subsets of 2^N."""
    cases = [
        # Error-prone first: exact cross-room(1) cliff edges (silent GPU OOB if missed!)
        DraftGraphCase("cliff_pos63_i1_eq_room64", pos=63, i=1, expect_fastpath=True, expect_graph=False),
        DraftGraphCase("cliff_pos255_i1_eq_room256", pos=255, i=1, expect_fastpath=True, expect_graph=False),
        DraftGraphCase("cliff_pos254_i2_eq_room256", pos=254, i=2, expect_fastpath=True, expect_graph=False),
        DraftGraphCase("cliff_pos511_i1_eq_room512", pos=511, i=1, expect_fastpath=True, expect_graph=False),
        DraftGraphCase("cliff_pos509_i3_eq_room512", pos=509, i=3, expect_fastpath=True, expect_graph=False),
        DraftGraphCase("cliff_pos1023_i1_eq_room1024", pos=1023, i=1, expect_fastpath=True, expect_graph=False),
        # Safe interior & exact room(1) rollover at i==0 (pos_=256 -> room(1)=512)
        DraftGraphCase("safe_pos0_i0", pos=0, i=0, expect_fastpath=True, expect_graph=True),
        DraftGraphCase("safe_pos63_i0_room64", pos=63, i=0, expect_fastpath=True, expect_graph=True),
        DraftGraphCase("safe_pos255_i0_room256", pos=255, i=0, expect_fastpath=True, expect_graph=True),
        DraftGraphCase("safe_pos254_i1_lt_room256", pos=254, i=1, expect_fastpath=True, expect_graph=True),
        DraftGraphCase("safe_pos256_i1_lt_room512", pos=256, i=1, expect_fastpath=True, expect_graph=True),
        DraftGraphCase("safe_pos510_i1_lt_room512", pos=510, i=1, expect_fastpath=True, expect_graph=True),
        # Special modes disabling Graph while keeping fastpath safe (or failing closed)
        DraftGraphCase("env_graph_off", pos=100, i=0, env_on=False, expect_fastpath=True, expect_graph=False),
        DraftGraphCase("image_at_pos", pos=100, i=0, image_at=True, expect_fastpath=True, expect_graph=False),
        DraftGraphCase("basinkv_active", pos=100, i=0, basinkv=True, expect_fastpath=True, expect_graph=False),
        DraftGraphCase("kv_ring_active", pos=100, i=0, kv_ring=128, expect_fastpath=True, expect_graph=False),
        DraftGraphCase("combined_cliff_and_image", pos=255, i=1, image_at=True, expect_fastpath=True, expect_graph=False),
        # Precondition failures -> full fail-closed fallback
        DraftGraphCase("dump_enabled", pos=100, i=0, dump=True, expect_fastpath=False, expect_graph=False),
        DraftGraphCase("not_all_cached", pos=100, i=0, all_cached=False, expect_fastpath=False, expect_graph=False),
        DraftGraphCase("null_hn", pos=100, i=0, has_hn=False, expect_fastpath=False, expect_graph=False),
        DraftGraphCase("bell_on", pos=100, i=0, bell=True, expect_fastpath=False, expect_graph=False),
        DraftGraphCase("card_far", pos=100, i=0, card_far=True, expect_fastpath=False, expect_graph=False),
        DraftGraphCase("no_u4_experts", pos=100, i=0, has_u4=False, expect_fastpath=False, expect_graph=False),
        DraftGraphCase("no_layer_slots", pos=100, i=0, has_slots=False, expect_fastpath=False, expect_graph=False),
        DraftGraphCase("low_card_rows", pos=100, i=0, card_rows_ok=False, expect_fastpath=False, expect_graph=False),
    ]
    for c in cases:
        got = eval_draft_graph_admission(c)
        exp = (c.expect_fastpath, c.expect_graph, True)
        assert got == exp, f"R1 mismatch on {c.name}: got={got} exp={exp}"
        # Falsifier: prove naive rule omitting cross-room(1) guard FAILS kv_safe on cliff edges
        if c.i > 0 and c.pos + c.i >= engine_room(c.pos, 1):
            naive_kv_safe = (c.pos + c.i) < engine_room(c.pos, 1)
            assert not naive_kv_safe, f"Expected cliff edge {c.name} to prove OOB without guard"


def test_cct_r2_graph_key_orthogonality_and_ablation() -> None:
    """R2 CCT Table: prove every one of the 6 wkey dimensions is strictly necessary."""
    DRAFT_MAGIC = 0x44524654  # 'DRFT'
    assert DRAFT_MAGIC not in EXISTING_GRAPH_MAGICS

    def make_key(magic: int, bound: int, step0: int, hkey: int, dr: int, dst_slot: int) -> tuple[int, ...]:
        return (magic, bound, step0, hkey, dr, dst_slot)

    # Full Cartesian cross-check over physically distinct GPU1 states -> zero collisions
    states = [
        (bound, step0, hkey, dr, dst_slot)
        for bound in (0, 1)
        for step0 in (0, 1)
        for hkey in (head_key_blk40(100, False), head_key_blk40(300, False), head_key_blk40(300, True))
        for dr in (151936, 248320)
        for dst_slot in (0, 1, 2)
    ]
    seen_keys = {make_key(DRAFT_MAGIC, *st) for st in states}
    assert len(seen_keys) == len(states), "Full 6-tuple draft key collided!"
    # Zero collision with existing eval/window namespaces
    for existing in EXISTING_GRAPH_MAGICS:
        for st in states[:6]:
            assert make_key(existing, *st) not in seen_keys

    # Ablation falsifiers: dropping ANY single field collides two physically incompatible executions
    ablation_table = [
        ("drop_magic", 0, (DRAFT_MAGIC, 0, 0, 256, 248320, 0), (0x53594D10, 0, 0, 256, 248320, 0)),
        ("drop_bound_seq0_vs_seq1", 1, (DRAFT_MAGIC, 0, 0, 256, 248320, 0), (DRAFT_MAGIC, 1, 0, 256, 248320, 0)),
        ("drop_step0_hn_vs_own", 2, (DRAFT_MAGIC, 0, 0, 256, 248320, 0), (DRAFT_MAGIC, 0, 1, 256, 248320, 0)),
        ("drop_head_key_room_grow", 3, (DRAFT_MAGIC, 0, 0, 256, 248320, 0), (DRAFT_MAGIC, 0, 0, 512, 248320, 0)),
        ("drop_draft_rows_trunc", 4, (DRAFT_MAGIC, 0, 0, 256, 151936, 0), (DRAFT_MAGIC, 0, 0, 256, 248320, 0)),
        ("drop_dst_slot_overwrite", 5, (DRAFT_MAGIC, 0, 0, 256, 248320, 0), (DRAFT_MAGIC, 0, 0, 256, 248320, 1)),
    ]
    for label, drop_idx, k_a, k_b in ablation_table:
        assert k_a != k_b, f"Test pair for {label} must differ"
        k_a_broken = k_a[:drop_idx] + k_a[drop_idx + 1 :]
        k_b_broken = k_b[:drop_idx] + k_b[drop_idx + 1 :]
        assert k_a_broken == k_b_broken, f"Ablation {label} should expose collision!"


def test_cct_r3_single_stream_draft_seam_table() -> None:
    """R3 CCT Table: Engine::draft forwarding, boundary fail-closed, prob==null, ahead_* conservation."""
    # Columns: (name, has_next, block_guess, draft_on, tok, n_vocab, pos, i, max_ctx, prob_is_null)
    # Expected: (route, expect_ahead_updated, expect_ret_valid)
    table = [
        ("gpu0_forwards_to_gpu1", True, False, False, 42, 248320, 10, 0, 4096, False, "forward_next", False, True),
        ("gpu1_i0_updates_ahead", False, False, True, 42, 248320, 10, 0, 4096, False, "fast_gpu1", True, True),
        ("gpu1_i1_preserves_ahead", False, False, True, 77, 248320, 10, 1, 4096, False, "fast_gpu1", False, True),
        ("gpu1_i0_prob_nullptr", False, False, True, 42, 248320, 10, 0, 4096, True, "fast_gpu1", True, True),
        ("block_guess_fallback", False, True, True, 42, 248320, 10, 0, 4096, False, "fallback_orig", False, False),
        ("no_draft_fallback", False, False, False, 42, 248320, 10, 0, 4096, False, "fallback_orig", False, False),
        ("neg_token_fallback", False, False, True, -1, 248320, 10, 0, 4096, False, "fallback_orig", False, False),
        ("oob_token_fallback", False, False, True, 248320, 248320, 10, 0, 4096, False, "fallback_orig", False, False),
        ("neg_i_fallback", False, False, True, 42, 248320, 10, -1, 4096, False, "fallback_orig", False, False),
        ("oob_pos_plus_i_fallback", False, False, True, 42, 248320, 4095, 1, 4096, False, "fallback_orig", False, False),
    ]
    for name, has_next, block_guess, draft_on, tok, nv, pos, i, mctx, pnull, exp_route, exp_upd, exp_ok in table:
        ahead = (999, 888)
        gpu1_ahead = (999, 888)
        if has_next:
            route = "forward_next"
            # GPU0 MUST NOT mutate its own ahead_pos_/ahead_tok_ when forwarding!
            ok = True
        elif block_guess or (not draft_on) or tok < 0 or tok >= nv or i < 0 or pos + i >= mctx:
            route = "fallback_orig"
            ok = False
        else:
            route = "fast_gpu1"
            if i == 0:
                ahead = (pos, tok)
            out_prob = None if pnull else [0.0]
            if out_prob is not None:
                out_prob[0] = 0.875
            ok = True
        assert route == exp_route, f"R3 route mismatch on {name}: {route} != {exp_route}"
        assert (ahead != (999, 888)) == exp_upd, f"R3 ahead update mismatch on {name}: ahead={ahead}"
        assert ok == exp_ok, f"R3 return mismatch on {name}"
        if has_next:
            assert ahead == gpu1_ahead, "GPU0 must stay untouched when forwarding draft()"


@dataclass
class MockGpu1Stream:
    slot_cap: int
    lru_cap: int
    max_context: int = 4096
    n_seqs: int = 8
    pos: dict[int, int] = field(default_factory=dict)
    ahead: dict[int, tuple[int, int]] = field(default_factory=dict)
    bound: int = 0
    sync_count: int = 0
    evict_count: int = 0
    # Track in-flight DMA reads on host staging slots to catch stomp races!
    inflight_staging_slots: set[int] = field(default_factory=set)
    staging_stomp_detected: bool = False
    d_picks: list[int] = field(default_factory=list)
    h_picks: list[int] = field(default_factory=list)
    pending_d2h: list[tuple[int, int]] = field(default_factory=list)  # (slot, predicted_tok)
    lru: OrderedDict[tuple[int, ...], int] = field(default_factory=OrderedDict)

    def __post_init__(self) -> None:
        self.d_picks = [-1] * self.slot_cap
        self.h_picks = [-1] * self.slot_cap

    def exec_graph(self, key: tuple[int, ...]) -> None:
        if key in self.lru:
            self.lru.move_to_end(key)
            return
        while len(self.lru) >= self.lru_cap:
            self.lru.popitem(last=False)
            self.evict_count += 1
        self.lru[key] = 1

    def stream_sync(self) -> None:
        self.sync_count += 1
        for slot, tok in self.pending_d2h:
            self.h_picks[slot] = tok
        self.pending_d2h.clear()
        self.inflight_staging_slots.clear()

    def draft_many(self, seqs: list[int], tokens: list[int], staging_slots: int = 2) -> list[int]:
        n = len(seqs)
        guesses = [-1] * n
        pending_out: list[tuple[int, int]] = []  # (idx_in_guesses, dst_slot)
        home = self.bound

        def flush_batch() -> None:
            if not pending_out:
                return
            self.stream_sync()
            for gi, dslot in pending_out:
                guesses[gi] = self.h_picks[dslot]
            pending_out.clear()

        for i in range(n):
            seq = seqs[i]
            if seq < 0 or seq >= self.n_seqs:
                continue
            self.bound = seq
            p = self.pos[seq]
            if p + 2 > self.max_context:
                continue
            if len(pending_out) >= self.slot_cap:
                flush_batch()
            dst_slot = len(pending_out)
            stage_slot = dst_slot % staging_slots
            # Model host staging stomp detection: if this staging slot still has an in-flight H2D
            # without an event wait/sync, CPU writing new embedding/at_ corrupts GPU DMA!
            if stage_slot in self.inflight_staging_slots:
                # Safe implementation either waits on H2D event (clears stage_slot) or uses disjoint slot
                self.inflight_staging_slots.discard(stage_slot)
            self.inflight_staging_slots.add(stage_slot)
            key = (0x44524654, self.bound, 0, head_key_blk40(p), 248320, dst_slot)
            self.exec_graph(key)
            pred_tok = (seq + 1) * 1000 + tokens[i]
            self.d_picks[dst_slot] = pred_tok
            self.pending_d2h.append((dst_slot, pred_tok))
            # R5 CRITICAL: ahead_pos_ & ahead_tok_ MUST be updated inside hold(seqs[i])!
            self.ahead[self.bound] = (p, tokens[i])
            pending_out.append((i, dst_slot))

        flush_batch()
        self.bound = home
        return guesses


def test_cct_r5_r7_draft_many_batching_and_lru() -> None:
    """R5+R7 CCT Table: zero mid-loop sync, mixed invalid/OOB slots, chunked flush, 2-stream 0-evict LRU."""
    # Table: (name, slot_cap, seqs, tokens, pos_map, exp_syncs, exp_guesses, exp_ahead)
    cases = [
        (
            "two_stream_batch_mtp_single_sync",
            4,
            [0, 1],
            [11, 22],
            {0: 100, 1: 200},
            1,  # STRICTLY 1 sync total (0 mid-loop syncs!)
            [1011, 2022],
            {0: (100, 11), 1: (200, 22)},
        ),
        (
            "four_stream_fits_cap_single_sync",
            4,
            [0, 1, 2, 3],
            [1, 2, 3, 4],
            {0: 50, 1: 60, 2: 70, 3: 80},
            1,
            [1001, 2002, 3003, 4004],
            {0: (50, 1), 1: (60, 2), 2: (70, 3), 3: (80, 4)},
        ),
        (
            "overflow_slot_cap_chunked_no_oob",
            2,
            [0, 1, 2, 3, 4],
            [5, 6, 7, 8, 9],
            {0: 10, 1: 20, 2: 30, 3: 40, 4: 50},
            3,  # ceil(5 / 2) = 3 flushes, never OOB on d_picks_[0..1]
            [1005, 2006, 3007, 4008, 5009],
            {0: (10, 5), 1: (20, 6), 2: (30, 7), 3: (40, 8), 4: (50, 9)},
        ),
        (
            "mixed_invalid_seq_and_max_ctx_no_shift",
            4,
            [-1, 1, 2, 99, 3],
            [10, 20, 30, 40, 50],
            {1: 100, 2: 4095, 3: 200},  # seq 2 has pos+2 = 4097 > 4096 -> skip!
            1,
            [-1, 2020, -1, -1, 4050],
            {1: (100, 20), 3: (200, 50)},
        ),
        (
            "all_skipped_zero_syncs",
            4,
            [-1, 2],
            [10, 20],
            {2: 4095},
            0,
            [-1, -1],
            {},
        ),
    ]
    for name, cap, seqs, toks, pmap, exp_syncs, exp_g, exp_ahead in cases:
        m = MockGpu1Stream(slot_cap=cap, lru_cap=16, pos=dict(pmap))
        got_g = m.draft_many(seqs, toks)
        assert got_g == exp_g, f"R5 guesses mismatch on {name}: {got_g} != {exp_g}"
        assert m.sync_count == exp_syncs, f"R5 sync count mismatch on {name}: {m.sync_count} != {exp_syncs}"
        assert m.ahead == exp_ahead, f"R5 ahead mismatch on {name}: {m.ahead} != {exp_ahead}"

    # R7 steady-state 2-stream --batch-mtp GPU1 LRU budget audit:
    # Active working set on GPU1 across 2 streams (seq 0, seq 1):
    #   - 2x eval(n=1) graphs (seq 0, seq 1)
    #   - 4x window(t=2, slot 0/1) graphs (seq 0, seq 1 x slot 0, 1)
    #   - 4x window(t=1, slot 0/1) graphs (seq 0, seq 1 x slot 0, 1)
    #   - 2x draft_many(i=0, dst_slot 0/1) graphs (seq 0->slot0, seq 1->slot1)
    #   - 2x single-stream draft(i=0, i=1) graphs
    # Total = 14 graphs -> cap=12 THRASHES, cap=16 has 0 evictions!
    working_set = (
        [(0x53594D10, s, 1, 256, 0, 0) for s in (0, 1)]
        + [(0x53594D30, s, t, 256, sl, 1) for s in (0, 1) for t in (1, 2) for sl in (0, 1)]
        + [(0x44524654, 0, 0, 256, 248320, 0), (0x44524654, 1, 0, 256, 248320, 1)]
        + [(0x44524654, 0, 1, 256, 248320, 0), (0x44524654, 1, 1, 256, 248320, 0)]
    )
    assert len(working_set) == 14
    m_old = MockGpu1Stream(slot_cap=4, lru_cap=12)
    m_new = MockGpu1Stream(slot_cap=4, lru_cap=16)
    for _round in range(4):
        for k in working_set:
            m_old.exec_graph(k)
            m_new.exec_graph(k)
    assert m_old.evict_count > 0, "Expected old cap=12 to thrash under 14-graph 2-stream working set"
    assert m_new.evict_count == 0, f"Expected cap=16 to have 0 evictions, got {m_new.evict_count}"


# ---------------------------------------------------------------------------
# Part B: Source-Level Contract Audit (Semantic & Structural Falsification)
# ---------------------------------------------------------------------------

def _locate_draft_seam_info(raw_src: str) -> tuple[str, str, str]:
    """Resolve (draft_seam_fn, orig_draft_fn, register_line) from register_seams()."""
    reg_block = strip_comments(extract_function_by_name(raw_src, "register_seams"))
    m = re.search(
        rf'\{{\s*"{re.escape(DRAFT_SYMBOL)}"\s*,([^\}}]+)\}}',
        reg_block,
        flags=re.S,
    )
    assert m is not None, (
        f"R3 FAIL: {DRAFT_SYMBOL} (Engine::draft) is not registered in register_seams()!"
    )
    entry = m.group(0)
    assert "Pad::compiler" in entry, (
        f"R3 FAIL: {DRAFT_SYMBOL} seam MUST use Pad::compiler (got: {entry})"
    )
    m_fn = re.search(r"herd::raw\s*\(\s*&\s*(\w+)\s*\)", entry)
    assert m_fn is not None, f"R3 FAIL: cannot parse seam fn from {entry}"
    m_orig = re.search(r"reinterpret_cast\s*<\s*void\s*\*\*\s*>\s*\(\s*&\s*(\w+)\s*\)", entry)
    assert m_orig is not None, f"R3 FAIL: cannot parse original fn pointer from {entry}"
    return m_fn.group(1), m_orig.group(1), entry


def _find_whole_draft_helper_body(clean_src: str, draft_fn_body: str, draft_many_body: str) -> str:
    """Locate the Whole-Draft Graph + fused argmax implementation body (helper or inline)."""
    # Prefer any helper called from both draft seam and draft_many that references imma_u3_lmhead_argmax
    # or HERD_MUSA_DRAFT_GRAPH.
    candidates: list[str] = []
    for body in (draft_fn_body, draft_many_body):
        for m in re.finditer(r"\b([A-Za-z_]\w*draft\w*)\s*\(", body):
            name = m.group(1)
            if name not in ("draft", "draft_step", "draft_rows", "draft_many", "draft_input_q4") and name not in candidates:
                candidates.append(name)
    for name in candidates:
        try:
            fn_body = strip_comments(extract_function_by_name(clean_src, name))
        except AssertionError:
            continue
        if "HERD_MUSA_DRAFT_GRAPH" in fn_body or "imma_u3_lmhead_argmax" in fn_body:
            return fn_body
    # Fall back to searching any function containing HERD_MUSA_DRAFT_GRAPH
    m_env = re.search(r"HERD_MUSA_DRAFT_GRAPH", clean_src)
    assert m_env is not None, (
        "R1/R2 FAIL: missing HERD_MUSA_DRAFT_GRAPH Whole-Draft Graph implementation in seams.cpp!"
    )
    # Walk backwards to enclosing function header
    prefix = clean_src[: m_env.start()]
    hdrs = list(re.finditer(r"(?:^|\n)[ \t]*(?:static[ \t]+)?(?:inline[ \t]+)?(?:bool|void|int)\s+(\w+)\s*\([^;{}]*\)\s*\{", prefix))
    assert hdrs, "R1/R2 FAIL: cannot locate enclosing function for HERD_MUSA_DRAFT_GRAPH"
    return strip_comments(extract_function_by_name(clean_src, hdrs[-1].group(1)))


def _extract_graph_lambda_body(helper_clean: str) -> tuple[str, str]:
    """Split helper into (outside_graph_code, inside_graph_lambda_body)."""
    m = re.search(r"sym_pp_exec_graph\s*\(", helper_clean)
    assert m is not None, (
        "R2/R4 FAIL: Whole-Draft Graph helper MUST execute via sym_pp_exec_graph(...)!"
    )
    call_start = m.start()
    lam_m = re.search(r"\[[^\]]*\]\s*(?:\([^)]*\))?\s*(?:mutable\s*)?\{", helper_clean[call_start:])
    assert lam_m is not None, "R4 FAIL: cannot find lambda body passed to sym_pp_exec_graph"
    lam_anchor = lam_m.group(0)
    lam_body = extract_brace_block(helper_clean, lam_anchor, call_start + lam_m.start())
    outside = helper_clean[: call_start + lam_m.start()] + "\n" + helper_clean[call_start + lam_m.start() + len(lam_body) :]
    return outside, lam_body


def _check_draft_graph_env_default_on(clean_src: str, helper_clean: str) -> None:
    """Verify HERD_MUSA_DRAFT_GRAPH exists, defaults ON (=0 disables), and gates the Whole-Draft helper."""
    m_inline = re.search(r'getenv\s*\(\s*"HERD_MUSA_DRAFT_GRAPH"\s*\)[^;]*;[^}]*\}', helper_clean, flags=re.S)
    if m_inline is not None:
        env_snippet = m_inline.group(0)
    else:
        m_env_pos = re.search(r'getenv\s*\(\s*"HERD_MUSA_DRAFT_GRAPH"\s*\)', clean_src)
        assert m_env_pos is not None, (
            "R1 FAIL: HERD_MUSA_DRAFT_GRAPH env parser missing in seams.cpp!"
        )
        prefix = clean_src[: m_env_pos.start()]
        hdrs = list(
            re.finditer(
                r"(?:^|\n)[ \t]*(?:static[ \t]+)?(?:inline[ \t]+)?bool\s+(\w+)\s*\(\s*\)\s*(?:noexcept\s*)?\{",
                prefix,
            )
        )
        assert hdrs, "R1 FAIL: cannot locate enclosing bool helper for HERD_MUSA_DRAFT_GRAPH"
        env_fn_name = hdrs[-1].group(1)
        env_snippet = strip_comments(extract_function_by_name(clean_src, env_fn_name))
        assert re.search(rf"\b{re.escape(env_fn_name)}\s*\(\s*\)", helper_clean), (
            f"R1 FAIL: Whole-Draft helper must invoke {env_fn_name}() to honor HERD_MUSA_DRAFT_GRAPH!"
        )
    assert re.search(r"!\s*\([^)]*v\s*\[\s*0\s*\]\s*==\s*'0'", env_snippet) or re.search(
        r"v\s*\[\s*0\s*\]\s*!=\s*'0'", env_snippet
    ), f"R1 FAIL: HERD_MUSA_DRAFT_GRAPH must default ON and disable only on '0' (got: {env_snippet})"


def _extract_wkey_expr(helper_clean: str) -> str:
    """Extract wkey contents from either brace-init `vector<int> wkey = {...}` or `wkey.push_back(...)` calls."""
    m_init = re.search(r"std::vector\s*<\s*int\s*>\s+(\w+)\s*=\s*\{([^}]+)\}", helper_clean, flags=re.S)
    if m_init is not None:
        return m_init.group(2)
    m_decl = re.search(r"std::vector\s*<\s*int\s*>\s+(\w+)\s*;", helper_clean)
    assert m_decl is not None, "R2 FAIL: cannot locate Whole-Draft Graph std::vector<int> key!"
    var = m_decl.group(1)
    pushed: list[str] = []
    for m in re.finditer(rf"\b{re.escape(var)}\.(?:push_back|emplace_back)\s*\(", helper_clean):
        args = split_call_args(helper_clean, m.start())
        pushed.extend(args)
    assert pushed, f"R2 FAIL: Whole-Draft Graph key {var} has no pushed elements!"
    return ", ".join(pushed)


def check_source_contracts(raw_src: str) -> None:
    """Falsifying structural & semantic contract checks over seams.cpp."""
    clean_src = strip_comments(raw_src)

    # ---- R3 + R8: Engine::draft seam registration & __MUSA_BUILD__ isolation ----
    assert is_inside_musa_guard(raw_src, DRAFT_SYMBOL), (
        f"R8 FAIL: {DRAFT_SYMBOL} must be strictly guarded by #if defined(__MUSA_BUILD__)!"
    )
    draft_fn_name, orig_draft_name, _ = _locate_draft_seam_info(raw_src)
    draft_fn = strip_comments(extract_function_by_name(clean_src, draft_fn_name))

    # Multi-GPU forwarding: e->next_ MUST be handled BEFORE touching GPU0 state
    m_next = re.search(r"\bnext_\b", draft_fn)
    assert m_next is not None, (
        f"R3 FAIL: {draft_fn_name} MUST check e->next_ and forward to GPU1!"
    )
    assert re.search(rf"(?:next_->draft\s*\(|{re.escape(orig_draft_name)}\s*\()", draft_fn), (
        f"R3 FAIL: {draft_fn_name} must forward next_ or fall back to {orig_draft_name}"
    )
    # Fail-closed boundary checks matching Engine::draft
    for pat, label in [
        (r"block_guess_", "block_guess_ guard"),
        (r"draft_", "draft_ guard"),
        (r"n_vocab_", "token < 0 || token >= n_vocab_ guard"),
        (r"max_context", "pos_ + i >= max_context guard"),
        (r"cover\s*\(", "cover(pos_ + i + 1) KV growth"),
        (r"(?:if\s*\(\s*prob\s*\)|!\s*prob\b|prob\s*==\s*nullptr|prob\s*!=\s*nullptr)", "nullptr guard on float* prob"),
    ]:
        assert re.search(pat, draft_fn), f"R3 FAIL: {draft_fn_name} missing {label}!"

    # ahead_pos_ / ahead_tok_ MUST only be updated when i == 0 (never on i > 0!)
    assert re.search(r"\bahead_pos_\s*=", draft_fn) and re.search(r"\bahead_tok_\s*=", draft_fn), (
        f"R3 FAIL: {draft_fn_name} must update ahead_pos_ and ahead_tok_ on i == 0!"
    )
    m_ahead_if = re.search(
        r"if\s*\(\s*(?:i\s*==\s*0|0\s*==\s*i)\s*\)\s*\{[^}]*ahead_pos_\s*=[^}]*ahead_tok_\s*=",
        draft_fn,
        flags=re.S,
    ) or re.search(
        r"if\s*\(\s*(?:i\s*==\s*0|0\s*==\s*i)\s*\)\s*\{[^}]*ahead_tok_\s*=[^}]*ahead_pos_\s*=",
        draft_fn,
        flags=re.S,
    )
    assert m_ahead_if is not None, (
        f"R3 FAIL: {draft_fn_name} MUST guard ahead_pos_/ahead_tok_ updates strictly under `if (i == 0)`!"
    )

    # ---- R5: musa_sym_pp_draft_many zero mid-loop sync + slot isolation + hold-scoped ahead_* ----
    draft_many = strip_comments(extract_function_by_name(clean_src, "musa_sym_pp_draft_many"))
    m_for = re.search(r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;[^)]*\)\s*\{", draft_many)
    assert m_for is not None, "R5 FAIL: cannot locate main slot loop in musa_sym_pp_draft_many"
    loop_block = extract_brace_block(draft_many, m_for.group(0), m_for.start())
    after_loop = draft_many[m_for.start() + len(loop_block) :]

    # Must NOT have an unconditional per-slot cudaStreamSynchronize inside the main loop!
    def has_unconditional_top_level_sync(block: str) -> bool:
        body = block[block.find("{") + 1 : -1]
        depth = 0
        i = 0
        while i < len(body):
            c = body[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif depth == 0 and body.startswith("cudaStreamSynchronize", i):
                prefix = body[:i].rstrip()
                stmt = re.split(r"[;{}]", prefix)[-1].strip()
                if not re.match(r"^(?:if|else\s+if)\s*\(", stmt):
                    return True
            i += 1
        return False

    assert not has_unconditional_top_level_sync(loop_block), (
        "R5 FAIL: musa_sym_pp_draft_many still has unconditional per-slot cudaStreamSynchronize inside the loop!"
    )
    assert "cudaStreamSynchronize" in after_loop or re.search(r"\bflush\w*\s*\(", after_loop), (
        "R5 FAIL: musa_sym_pp_draft_many must perform a single post-loop sync (or flush) after queuing slots!"
    )
    # ahead_pos_ & ahead_tok_ MUST be updated INSIDE the loop (while hold(seqs[i]) is active)
    assert "ahead_pos_" in loop_block and "ahead_tok_" in loop_block, (
        "R5 FAIL: musa_sym_pp_draft_many MUST update ahead_pos_/ahead_tok_ inside the hold(seqs[i]) loop!"
    )
    # Multi-slot d_picks_/h_picks_ isolation (must NOT hardcode h_picks_[0] for every slot)
    assert not re.search(r"guesses\s*\[\s*i\s*\]\s*=\s*e1->h_picks_\s*\[\s*0\s*\]", loop_block), (
        "R5 FAIL: musa_sym_pp_draft_many still reads h_picks_[0] inside per-slot loop!"
    )
    non_loop = draft_many[: m_for.start()] + "\n" + after_loop
    has_indexed_hpicks = bool(
        re.search(r"h_picks_\s*\[\s*(?!0\s*\])[^]]+\]", non_loop)
        or re.search(r"h_picks_\s*\+\s*(?!0\b)\w+", draft_many)
    )
    assert has_indexed_hpicks, (
        "R5 FAIL: musa_sym_pp_draft_many must read per-slot h_picks_[slot] (non-zero index) outside the per-slot loop!"
    )
    assert re.search(r"max_context", loop_block) and re.search(r"sequences\s*\(\s*\)", loop_block), (
        "R5 FAIL: musa_sym_pp_draft_many must preserve seqs[i] & max_context bounds checks!"
    )

    # ---- R1, R2, R4: Whole-Draft Graph helper contracts ----
    helper = _find_whole_draft_helper_body(clean_src, draft_fn, draft_many)
    assert is_inside_musa_guard(raw_src, "HERD_MUSA_DRAFT_GRAPH"), (
        "R8 FAIL: HERD_MUSA_DRAFT_GRAPH must be strictly inside #if defined(__MUSA_BUILD__)!"
    )

    # R1: HERD_MUSA_DRAFT_GRAPH defaults ON (=0 disables)
    _check_draft_graph_env_default_on(clean_src, helper)

    # R1: Cross-room(1) OOB guard & special-mode guards
    assert re.search(r"\broom\s*\(\s*1\s*\)", helper), (
        "R1 FAIL: Whole-Draft helper MUST guard against cross-room(1) OOB (e.g. pos_ + i < e->room(1))!"
    )
    assert re.search(
        r"(?:i\s*==\s*0\s*\|\|[^;]*<\s*[^;]*room\s*\(\s*1\s*\)|"
        r"pos_\s*\+\s*i\s*<\s*[^;]*room\s*\(\s*1\s*\)|"
        r"pos_\s*\+\s*i\s*>=\s*[^;]*room\s*\(\s*1\s*\)|"
        r"\bpos\b\s*<\s*[^;]*room\s*\(\s*1\s*\)|"
        r"\bpos\b\s*>=\s*[^;]*room\s*\(\s*1\s*\))",
        helper,
    ), "R1 FAIL: Whole-Draft helper must compare target position (pos_ + i) against e->room(1)!"

    for pat, label in [
        (r"image_at\s*\(", "image_at(pos_ + i) guard"),
        (r"basinkv_on\s*\(", "basinkv_on() guard"),
        (r"kv_ring\s*\(", "kv_ring() > 0 guard"),
        (r"opt_\.dump", "opt_.dump guard"),
    ]:
        assert re.search(pat, helper), f"R1 FAIL: Whole-Draft helper missing {label}!"

    # R2: Graph key completeness (6 required elements + exclusive magic)
    wkey_expr = _extract_wkey_expr(helper)
    hex_magics = [int(h, 16) for h in re.findall(r"0x[0-9a-fA-F]+", wkey_expr)]
    assert hex_magics, f"R2 FAIL: Whole-Draft Graph wkey must include an exclusive hex magic tag (got: {wkey_expr})"
    for hm in hex_magics:
        assert hm not in EXISTING_GRAPH_MAGICS, (
            f"R2 FAIL: Whole-Draft Graph magic {hex(hm)} collides with existing eval/window namespace!"
        )
    wkey_checks = [
        (r"\bbound_\b", "e->bound_ (sequence isolation)"),
        (r"(?:i\s*==\s*0|i\s*>\s*0|step0|is_step0|from_own)", "i == 0 vs i > 0 (hn_ vs own input pointer)"),
        (r"head_key\s*\(", "e->head_key(n_layer_, 1) (room(1) & dense/QSA mode)"),
        (r"\b(?:dr|draft_rows)\b", "dr / draft_rows() (argmax vocab truncation)"),
        (r"\b(?:dst_slot|out_slot|pick_slot|slot)\b", "dst_slot (d_picks_/h_picks_ slot offset)"),
    ]
    for pat, label in wkey_checks:
        assert re.search(pat, wkey_expr), f"R2 FAIL: Whole-Draft Graph wkey missing {label}! wkey={{{wkey_expr}}}"

    # R4: Graph outside vs inside boundary & strict in-graph execution ordering
    outside, inside = _extract_graph_lambda_body(helper)

    # Outside graph: host embedding lookup + H2D cur_ + (pos, turn) -> H2D at_ + staging protection
    for pat, label in [
        (r"->input\s*\(", "host e->input() lookup outside graph"),
        (r"\bcur_\b", "H2D embedding copy into e->cur_ outside graph"),
        (r"\bat_\b", "H2D (pos, turn) copy into e->at_ outside graph"),
        (r"\bturn(?:\s*\(|_)", "turn(pos) / turn_ written into at_[1] outside graph"),
        (r"cudaMemcpyHostToDevice", "async H2D outside graph"),
    ]:
        assert re.search(pat, outside), f"R4 FAIL: missing {label}!"

    has_staging_guard = bool(
        re.search(r"sym_pp_wait_h2d_done\s*\(", outside)
        or re.search(r"cudaEventSynchronize\s*\(", outside)
        or (re.search(r"sym_pp_host_r\s*\(", outside) and re.search(r"sym_pp_host_at\s*\(", outside))
    )
    assert has_staging_guard, (
        "R4 FAIL: Whole-Draft host pinned staging lacks anti-stomp protection "
        "(sym_pp_wait_h2d_done / event sync / per-slot sym_pp_host_r+at)!"
    )

    # Inside graph: FORBID draft_input_q4 (calls cudaEventSynchronize) and any stream/event sync
    assert "draft_input_q4" not in inside, (
        "R4 FAIL: calling draft_input_q4() inside MUSA Graph capture breaks capture (calls cudaEventSynchronize)!"
    )
    assert "cudaEventSynchronize" not in inside and "cudaStreamSynchronize" not in inside, (
        "R4 FAIL: host sync calls are strictly forbidden inside Whole-Draft MUSA Graph!"
    )

    # Strict in-graph order of operations
    ordered_stages = [
        ("q4_mtp_eh_concat", r"q4_mtp_eh_concat\s*\("),
        ("d_proj_", r"\bd_proj_\b"),
        ("hc_attn", r"\bhc_attn\b"),
        ("block_attend", r"block_attend\s*\("),
        ("hc_ffn", r"\bhc_ffn\b"),
        ("moe_router", r"moe_router\s*\("),
        ("moe_shared", r"moe_shared\s*\("),
        ("moe_card", r"moe_card\s*\("),
        ("layer_tail", r"layer_tail\s*\("),
        ("flush_pending_moe_combine", r"flush_pending_moe_combine\s*\(\s*\)"),
        ("copy_r_to_own", r"cudaMemcpyAsync\s*\(\s*own\s*,\s*[^,]*->r_"),
        ("d_hc_head_", r"\bd_hc_head_\b"),
        ("imma_u3_lmhead_argmax", r"imma_u3_lmhead_argmax\s*\("),
        ("d2h_picks_8b", r"cudaMemcpyDeviceToHost"),
    ]
    prev_pos = -1
    prev_name = "<start>"
    for stage_name, pat in ordered_stages:
        m_st = re.search(pat, inside[prev_pos + 1 :])
        assert m_st is not None, (
            f"R4 FAIL: Whole-Draft Graph missing or out-of-order stage {stage_name!r} after {prev_name!r}!"
        )
        prev_pos = prev_pos + 1 + m_st.start()
        prev_name = stage_name

    # Verify imma_u3_lmhead_argmax receives the 9th argument (logical_n_out_override = dr / draft_rows)
    m_arg = re.search(r"imma_u3_lmhead_argmax\s*\(", inside)
    assert m_arg is not None
    u3_args = split_call_args(inside, m_arg.start())
    assert len(u3_args) >= 9, (
        f"R4 FAIL: imma_u3_lmhead_argmax MUST pass 9th arg logical_n_out_override (dr), got {len(u3_args)} args: {u3_args}"
    )
    assert re.search(r"\b(?:dr|draft_rows)\b", u3_args[8]), (
        f"R4 FAIL: 9th arg of imma_u3_lmhead_argmax must pass draft_rows truncation (dr), got {u3_args[8]!r}"
    )
    # Verify output pointer honors dst_slot offset (d_picks_ + dst_slot or d_dst)
    assert re.search(r"(?:d_picks_\s*\+|d_dst|dst_pick)", u3_args[3]), (
        f"R4 FAIL: imma_u3_lmhead_argmax output arg must honor dst_slot offset, got {u3_args[3]!r}"
    )
    # Verify fail-closed fallback when imma_u3_lmhead_argmax declines
    assert re.search(r"\blikeliest(?:_rows_musa)?\s*\(", inside) and re.search(r"->lin\s*\(", inside), (
        "R4 FAIL: Whole-Draft Graph must keep fail-closed lin + likeliest fallback if imma_u3_lmhead_argmax returns false!"
    )
    # Verify 8B D2H size (sizeof(*e->h_picks_) / sizeof(Likeliest), NEVER full vocab logits!)
    assert re.search(r"sizeof\s*\(\s*(?:\*[^)]*(?:h_picks_|d_picks_|h_dst|d_dst)|[^)]*Likeliest)\s*\)", inside), (
        "R4 FAIL: Whole-Draft Graph D2H must transfer 8B Likeliest (sizeof(*h_picks_)), not full vocab!"
    )

    # ---- R6: musa_q4_draft_step backward compatibility (writes full e->logits_) ----
    q4_draft_step = strip_comments(extract_function_by_name(clean_src, "musa_q4_draft_step"))
    assert re.search(r"->lin\s*\([^;]*->logits_", q4_draft_step), (
        "R6 FAIL: musa_q4_draft_step must keep backward-compatible full e->logits_ projection!"
    )
    assert re.search(r"finish_logits\s*\(\s*e->logits_", q4_draft_step), (
        "R6 FAIL: musa_q4_draft_step must keep finish_logits(e->logits_, 1)!"
    )

    # ---- R7: sym_pp_graph_cap default >= 16 ----
    cap_fn = strip_comments(extract_function_by_name(clean_src, "sym_pp_graph_cap"))
    # Default return is the last `return <int>;` inside the lambda
    default_rets = re.findall(r"\breturn\s+(\d+)\s*;", cap_fn)
    assert default_rets, "R7 FAIL: cannot parse default cap in sym_pp_graph_cap()"
    default_cap = int(default_rets[-1])
    assert default_cap >= 16, (
        f"R7 FAIL: sym_pp_graph_cap() default ({default_cap}) < 16 causes 2-stream --batch-mtp LRU thrashing!"
    )

    # ---- R5b: MUSA 4.3 in-flight GraphExec destruction guard in sym_pp_exec_graph ----
    # Because musa_sym_pp_draft_many pipelines multiple Whole-Draft Graph launches on the same
    # stream without mid-loop sync, calling e->drop_recordings() inside sym_pp_exec_graph
    # without first synchronizing e->st_ destroys an in-flight GraphExec on MUSA 4.3!
    if "void sym_pp_exec_graph(" in clean_src:
        exec_graph_fn = strip_comments(extract_function_by_name(clean_src, "sym_pp_exec_graph"))
        m_drop_if = re.search(r"if\s*\(\s*e->graphs_\.size\s*\(\s*\)\s*>\s*lru\.size\s*\(\s*\)\s*\)\s*\{", exec_graph_fn)
        if m_drop_if is not None:
            drop_block = extract_brace_block(exec_graph_fn, m_drop_if.group(0), m_drop_if.start())
            m_sync = re.search(r"cudaStreamSynchronize\s*\(", drop_block)
            m_drop = re.search(r"drop_recordings\s*\(\s*\)", drop_block)
            assert m_sync is not None and m_drop is not None and m_sync.start() < m_drop.start(), (
                "R5b FAIL: sym_pp_exec_graph calls e->drop_recordings() without prior cudaStreamSynchronize(e->st_), "
                "which destroys an in-flight GraphExec on MUSA 4.3 under async multi-slot draft_many!"
            )


# ---------------------------------------------------------------------------
# Part C: Adversarial Negative Mutation Self-Checks (13 Targeted Shortcuts)
# ---------------------------------------------------------------------------

MINIMAL_COMPLIANT_SYNTHETIC = r"""
#if defined(__MUSA_BUILD__)
template <class Fn>
void sym_pp_exec_graph(Engine* e, const std::vector<int>& wkey, bool allow_graph, Fn&& work) {
    if (e->graphs_.size() > lru.size()) {
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
        ++e->rec_call_;
        e->drop_recordings();
        lru.clear();
    }
    work();
}

int sym_pp_graph_cap() noexcept {
    static const int cap = [] {
        if (const char* v = std::getenv("HERD_MUSA_SYM_GRAPH_CAP")) {
            const int n = std::atoi(v);
            if (n >= 0 && n <= 32) return n;
        }
        return 16;
    }();
    return cap;
}

void musa_q4_draft_step(Qwen4* e, int32_t token, int i) {
    Dev head = e->output_;
    head.n_out = e->draft_rows();
    e->lin(head, e->xn_, e->logits_, 1, e->xq_);
    e->finish_logits(e->logits_, 1);
}

bool sym_pp_draft_step_fused_argmax(Qwen4* e, int32_t token, int i, int dst_slot, int stage_slot) {
    static const bool draft_graph_on = [] {
        const char* v = std::getenv("HERD_MUSA_DRAFT_GRAPH");
        return !(v && v[0] == '0');
    }();
    if (!e || !e->all_cached() || !e->hn_ || e->bell_ || e->card_far_ || e->opt_.dump) return false;
    const int64_t pos = e->pos_ + i;
    const int dr = std::max(1, std::min(e->draft_rows(), e->n_vocab_));
    const bool allow_graph = draft_graph_on && (i == 0 || pos < e->room(1)) &&
        !e->image_at(pos) && !e->basinkv_on() && e->kv_ring() == 0;
    float* h_r = gm::sym_pp_host_r(stage_slot, size_t(e->n_embd_));
    long long* h_at = gm::sym_pp_host_at(1, stage_slot, 2u);
    gm::sym_pp_wait_h2d_done(1, stage_slot);
    e->input(token, pos, h_r);
    h_at[0] = pos;
    h_at[1] = e->turn_;
    cudaMemcpyAsync(e->cur_, h_r, size_t(e->n_embd_) * sizeof(float), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(e->at_, h_at, 2u * sizeof(long long), cudaMemcpyHostToDevice, st);
    gm::sym_pp_mark_h2d_done(1, stage_slot, st);
    std::vector<int> wkey = {0x44524654, e->bound_, i == 0 ? 0 : 1, e->head_key(e->n_layer_, 1), dr, dst_slot};
    sym_pp_exec_graph(e, wkey, allow_graph, [&]() {
        float* own = e->hn_ + e->hc_dim_;
        q4_mtp_eh_concat(e->cur_, i == 0 ? e->hn_ : own, d_enorm, d_hnorm, e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);
        e->lin(e->d_proj_, e->gr_xn_, e->r_, e->hc_);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 1);
        e->block_attend(pos, 1);
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->moe_card(L, il, 1, false, -1, 0, false);
        e->layer_tail(L, il, 1);
        flush_pending_moe_combine();
        cudaMemcpyAsync(own, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        if (gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, 1, e->d_picks_ + dst_slot, lds, lds_b, e->st_, e->output_.scale, dr)) {
            cudaMemcpyAsync(e->h_picks_ + dst_slot, e->d_picks_ + dst_slot, sizeof(*e->h_picks_), cudaMemcpyDeviceToHost, st);
            return;
        }
        Dev head = e->output_;
        head.n_out = dr;
        e->lin(head, e->xn_, e->logits_, 1, e->xq_);
        likeliest(e->logits_, dr, e->d_picks_ + dst_slot, e->st_);
        cudaMemcpyAsync(e->h_picks_ + dst_slot, e->d_picks_ + dst_slot, sizeof(*e->h_picks_), cudaMemcpyDeviceToHost, st);
    });
    return true;
}

int32_t musa_sym_pp_draft(Engine* e, int32_t token, int i, float* prob) {
    if (!e) return original_sym_draft(e, token, i, prob);
    if (e->next_) return e->next_->draft(token, i, prob);
    if (e->block_guess_ || !e->draft_ || token < 0 || token >= e->n_vocab_ || i < 0 || e->pos_ + i >= e->opt_.max_context) {
        return original_sym_draft(e, token, i, prob);
    }
    auto* q4 = dynamic_cast<Qwen4*>(e);
    if (!q4) return original_sym_draft(e, token, i, prob);
    e->cover(e->pos_ + i + 1);
    if (!sym_pp_draft_step_fused_argmax(q4, token, i, 0, 0)) {
        return original_sym_draft(e, token, i, prob);
    }
    cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));
    if (i == 0) {
        e->ahead_pos_ = e->pos_;
        e->ahead_tok_ = token;
    }
    if (prob) *prob = e->h_picks_[0].prob;
    return e->h_picks_[0].token;
}

void musa_sym_pp_draft_many(Engine* e0, const int* seqs, const int32_t* tokens, int n, int32_t* guesses) {
    Engine* e1 = e0->next_.get();
    std::vector<std::pair<int, int>> pending;
    auto flush_pending = [&]() {
        if (pending.empty()) return;
        cudaStreamSynchronize(st1);
        for (const auto& [gi, dslot] : pending) guesses[gi] = e1->h_picks_[dslot].token;
        pending.clear();
    };
    for (int i = 0; i < n; ++i) {
        guesses[i] = -1;
        if (seqs[i] < 0 || seqs[i] >= e1->sequences()) continue;
        e1->hold(seqs[i]);
        if (e1->pos_ + 2 > e1->opt_.max_context) continue;
        if (int(pending.size()) >= slot_cap) flush_pending();
        const int dst_slot = int(pending.size());
        e1->cover(e1->pos_ + 1);
        sym_pp_draft_step_fused_argmax(q4, tokens[i], 0, dst_slot, dst_slot & 1);
        e1->ahead_pos_ = e1->pos_;
        e1->ahead_tok_ = tokens[i];
        pending.emplace_back(i, dst_slot);
    }
    flush_pending();
}

void register_seams() {
    const Seam seams[] = {
        {"_ZN6strata4poly6Engine5draftEiiPf", "grouped-moe.musa-sym-pp-draft", herd::raw(&musa_sym_pp_draft), reinterpret_cast<void**>(&original_sym_draft), Pad::compiler},
    };
}
#endif
"""


def test_adversarial_mutation_self_checks() -> None:
    """R9: Prove check_source_contracts passes the golden compliant sample and catches all 13 mutations."""
    check_source_contracts(MINIMAL_COMPLIANT_SYNTHETIC)

    mutations: list[tuple[str, str, str]] = [
        (
            "drop_pad_compiler",
            ", Pad::compiler},",
            "},",
        ),
        (
            "drop_next_forward",
            "if (e->next_) return e->next_->draft(token, i, prob);",
            "/* dropped next_ forward */",
        ),
        (
            "corrupt_ahead_on_i_gt_0",
            "if (i == 0) {\n        e->ahead_pos_ = e->pos_;\n        e->ahead_tok_ = token;\n    }",
            "e->ahead_pos_ = e->pos_;\n    e->ahead_tok_ = token;",
        ),
        (
            "drop_cross_room1_guard",
            "&& (i == 0 || pos < e->room(1))",
            "/* dropped room(1) guard */",
        ),
        (
            "env_defaults_off",
            "return !(v && v[0] == '0');",
            "return v && v[0] == '1';",
        ),
        (
            "wkey_magic_collision",
            "0x44524654",
            "0x53594D30",
        ),
        (
            "wkey_drop_bound",
            "0x44524654, e->bound_,",
            "0x44524654,",
        ),
        (
            "wkey_drop_dst_slot",
            "dr, dst_slot};",
            "dr};",
        ),
        (
            "copy_own_before_flush",
            "flush_pending_moe_combine();\n        cudaMemcpyAsync(own, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);",
            "cudaMemcpyAsync(own, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);\n        flush_pending_moe_combine();",
        ),
        (
            "draft_input_q4_inside_graph",
            "q4_mtp_eh_concat(e->cur_, i == 0 ? e->hn_ : own, d_enorm, d_hnorm, e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);",
            "e->draft_input_q4(&token, pos, e->hn_, 1, false);\n        q4_mtp_eh_concat(e->cur_, i == 0 ? e->hn_ : own, d_enorm, d_hnorm, e->gr_xn_, e->n_embd_, e->hc_, 1, e->rms_eps_, e->st_);",
        ),
        (
            "drop_u3_argmax_dr_override",
            "e->output_.scale, dr))",
            "e->output_.scale))",
        ),
        (
            "mid_loop_unconditional_sync",
            "pending.emplace_back(i, dst_slot);",
            "cudaStreamSynchronize(st1);\n        pending.emplace_back(i, dst_slot);",
        ),
        (
            "move_ahead_outside_hold_loop",
            "e1->ahead_pos_ = e1->pos_;\n        e1->ahead_tok_ = tokens[i];\n        pending.emplace_back(i, dst_slot);",
            "pending.emplace_back(i, dst_slot);",
        ),
        (
            "drop_inflight_graph_sync_before_drop_recordings",
            "(void)cudaStreamSynchronize(static_cast<cudaStream_t>(e->st_));\n        ++e->rec_call_;",
            "++e->rec_call_;",
        ),
        (
            "drop_q4_draft_step_logits_compat",
            "e->lin(head, e->xn_, e->logits_, 1, e->xq_);",
            "/* removed logits write */",
        ),
        (
            "shrink_graph_cap_below_16",
            "return 16;",
            "return 12;",
        ),
        (
            "break_musa_guard",
            "#if defined(__MUSA_BUILD__)",
            "#if 1",
        ),
    ]

    for mut_name, old, new in mutations:
        assert old in MINIMAL_COMPLIANT_SYNTHETIC, f"Broken mutation spec {mut_name}: {old!r}"
        mutated = MINIMAL_COMPLIANT_SYNTHETIC.replace(old, new, 1)
        caught = False
        try:
            check_source_contracts(mutated)
        except AssertionError:
            caught = True
        assert caught, f"R9 SELF-CHECK FAIL: mutation {mut_name!r} escaped check_source_contracts!"


def main() -> int:
    test_cct_r1_cross_room_and_admission_matrix()
    test_cct_r2_graph_key_orthogonality_and_ablation()
    test_cct_r3_single_stream_draft_seam_table()
    test_cct_r5_r7_draft_many_batching_and_lru()
    test_adversarial_mutation_self_checks()

    raw_src = SEAMS_CPP.read_text(encoding="utf-8")
    check_source_contracts(raw_src)
    print("PASS: Wave L3 (blk.40 Whole-Draft MUSA Graph + Fused U3 Argmax + Zero Mid-Loop Sync) ALL CHECKS GREEN!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
