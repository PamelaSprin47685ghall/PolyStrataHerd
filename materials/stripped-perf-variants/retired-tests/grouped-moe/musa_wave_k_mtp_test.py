#!/usr/bin/env python3
"""Wave K Slice 5 Adversarial TDD Regression & Contract Audit (2x MTT S80 mp_21 Native Qwen4 MTP).

Ordered requirement set (N = 10, precedence & lifecycle order):
  R1: HERD_MUSA_SYM_PP_DRAFT defaults ON (=0 falls back); musa_sym_pp_eval & musa_sym_pp_window
      accept e1->draft_ when enabled while ALWAYS rejecting e0->draft_ and fuse_draft_.
  R2: Strict residual copy ordering under defer_moe_combine: BOTH sym_pp_launch_stage1 (eval) and
      sym_pp_window_stage1 MUST copy e1->r_ -> e1->hn_ + dh (dh = draft_h_floats(), NEVER e1->hn_!)
      STRICTLY AFTER BOTH e1->output_rows(...) AND flush_pending_moe_combine()!
  R3: MUSA Graph wkey isolation: BOTH sym_pp_launch_stage1 and sym_pp_window_stage1 MUST encode
      e1->draft_ into wkey so draft=false and draft=true never collide on a recorded graph.
  R4: musa_sym_pp_eval post-sync e1->draft_rows(tokens, first, 1) contract: MUST capture
      e1->ahead_pos_ and e1->ahead_tok_ BEFORE sym_pp_launch_stage1 (which advances e1->pos_ and
      resets ahead_pos_ = -1), and MUST invoke draft_rows with e1->pos_ == pos_before before
      restoring e1->pos_ = pos_before + 1 (zero +1 KV shift, exact ahead_pos_ dedup).
  R5: Register _ZN6strata4poly5Qwen410draft_stepEii seam inside #if defined(__MUSA_BUILD__), gated
      by HERD_MUSA_MTP_DRAFT (default ON, =0 falls back) with fail-closed fallback to original
      when !all_cached() / dump / preconditions fail.
  R6: Qwen4::draft_step MUSA seam runs full on-card U4 path (draft_input_q4 -> block_attend ->
      gr_read_after_write -> moe_router -> moe_shared -> moe_card(L, n_layer_, 1, ...)), MUST
      materialize deferred moe_left_ (q4_moe_combine_gr_write / layer_tail+flush) BEFORE copying
      r_ -> own (= hn_ + hc_dim_), then gr_read(d_hc_head_) -> slice head.n_out = draft_rows()
      (NEVER hardcode n_vocab_) -> lin -> finish_logits.
  R7: musa_fill_expert_cache & moe_card compatibility with il == n_layer_ (blk.40):
      layers_.size() <= 64 safe uint64_t layer_mask shift; AND because upstream non-Metal
      Engine::d_slots_ is sized strictly to n_layer_ * n_expert_ (engine.cpp:4884), il == n_layer_
      MUST NEVER OOB-index e->d_slots_ + n_layer_ * n_expert_ or OOB-memcpy past n_layer_ * n_expert_
      (must use a dedicated blk.40 device slot table / d_tab_ / exp_-carved table).
  R8: 33-CTA Router+sh_gate+Shared_GU search in lin_raw MUST include il == n_layer_ (blk.40)
      instead of stopping at q4->hi_ (which equals n_layer_ and silently drops blk.40!).
  R9: End-to-end 2-GPU --layer-split MTP + Copy-Lookup state machine combinatorial matrix &
      6 falsifying counterexamples covering all classic DevOps blind spots.
  R10: Strict #if defined(__MUSA_BUILD__) isolation + 13 adversarial negative mutation self-checks.
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import sys
from dataclasses import dataclass, field

ROOT = pathlib.Path(__file__).resolve().parents[3]
GM_SRC = ROOT / "features" / "grouped-moe" / "src"


# ---------------------------------------------------------------------------
# Helpers: C++ block extraction, comment stripping & preprocessor scope audit
# ---------------------------------------------------------------------------

def extract_brace_block(src: str, anchor: str, start_from: int = 0) -> str:
    idx = src.find(anchor, start_from)
    assert idx != -1, f"Missing anchor: {anchor!r}"
    open_idx = src.find("{", idx)
    assert open_idx != -1, f"Missing opening brace after anchor: {anchor!r}"
    depth = 0
    in_line = False
    in_block = False
    in_str = False
    in_chr = False
    i = open_idx
    n = len(src)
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


def strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)
    return code


def is_inside_musa_guard(src: str, token: str) -> bool:
    """Return True iff every non-comment occurrence of token sits under an active __MUSA_BUILD__ #if."""
    lines = src.splitlines()
    stack: list[tuple[bool, bool]] = []  # (is_musa_positive, active_positive_branch)
    hits = 0
    for raw_line in lines:
        line = re.sub(r"//[^\n]*", "", raw_line).strip()
        m_if = re.match(r"^#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", line)
        if m_if:
            kw, expr = m_if.group(1), m_if.group(2).strip()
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
                    was_musa, was_pos = stack[-1]
                    stack[-1] = (was_musa, not was_pos if was_musa else False)
            elif kw == "endif":
                if stack:
                    stack.pop()
            continue
        if token in line:
            hits += 1
            if not any(is_m and act for is_m, act in stack):
                return False
    return hits > 0


# ---------------------------------------------------------------------------
# Part 1: 2-GPU --layer-split MTP + Copy-Lookup Constrained Combinatorial Simulator
# ---------------------------------------------------------------------------

def snap_tokens_model(t: int, snap_places: int = 3) -> int:
    """Exact mirror of upstream Engine::snap_tokens(t)."""
    if t <= 1 or snap_places <= 0:
        return 0
    if t - 1 <= snap_places:
        return (1 << (t - 1)) - 1
    mask = 1
    for i in range(1, snap_places):
        idx = (i * (t - 1)) // snap_places
        mask |= 1 << idx
    return mask


def vec_add(a: list[float], b: list[float], scale: float = 1.0) -> list[float]:
    return [x + scale * y for x, y in zip(a, b)]


def vec_mix_sig(a: list[float], b: list[float], gate_logit: float) -> list[float]:
    g = 1.0 / (1.0 + math.exp(-gate_logit))
    return [x + g * y for x, y in zip(a, b)]


@dataclass
class FaultInject:
    """Adversarial DevOps fault knobs to prove each bug causes loud observable failure."""
    hn_copy_before_flush: bool = False        # Copies r_ before output_rows + flush_pending_moe_combine
    hn_overwrite_slot0: bool = False          # Copies to hn_[0] instead of hn_[dh]
    eval_stale_pos_and_ahead: bool = False    # Calls draft_rows after pos_++ and ahead_pos_=-1
    draft_drop_moe_left: bool = False         # Calls raw q4_gr_write ignoring moe_left_ (drops routed + sg_)
    draft_hardcode_n_vocab: bool = False      # Uses n_vocab instead of draft_rows()
    wkey_ignore_draft: bool = False           # Omits e1->draft_ from Graph wkey
    d_slots_oob_blk40: bool = False           # Indexes d_slots_[n_layer_ * n_expert_] on non-Metal


@dataclass
class DualGpuMtpModel:
    """Faithful mathematical & state-machine oracle for 2-GPU Qwen4 (--layer-split + blk.40 MTP)."""
    split_layer: int = 21
    n_layer: int = 40
    n_vocab: int = 248320
    draft_vocab: int = 65536
    n_expert: int = 256
    dh: int = 8  # compact scaled hc_dim (represents 8192 = 4 * 2048)
    sym_pp_draft_env: bool = True
    mtp_draft_env: bool = True
    e0_draft_corrupt: bool = False
    all_cached: bool = True
    fuse_draft: bool = False
    fault: FaultInject = field(default_factory=FaultInject)

    # Mutable engine state
    pos0: int = 0
    pos1: int = 0
    e0_draft: bool = False
    e1_draft: bool = True
    ahead_pos: int = -1
    ahead_tok: int = -1
    hn_slots: list[list[float]] = field(default_factory=list)
    draft_kv: dict[int, tuple[int, list[float]]] = field(default_factory=dict)
    draft_kv_writes: dict[int, int] = field(default_factory=dict)
    gdn_state: list[int] = field(default_factory=list)
    snap_states: list[list[int]] = field(default_factory=list)
    win_toks: list[int] = field(default_factory=list)
    win_len: int = 0
    graph_cache: dict[tuple, str] = field(default_factory=dict)
    sym_pp_eval_hits: int = 0
    sym_pp_window_hits: int = 0
    fallback_hits: int = 0
    draft_step_fast_hits: int = 0
    draft_step_fallback_hits: int = 0
    ahead_dedup_skips: int = 0
    graph_collisions: int = 0
    oob_faults: int = 0
    vocab_slice_violations: int = 0

    def __post_init__(self) -> None:
        self.e0_draft = self.e0_draft_corrupt
        self.hn_slots = [[0.0] * self.dh for _ in range(10)]
        self.gdn_state = []
        # Upstream non-Metal d_slots_ only allocates n_layer * n_expert entries.
        self._upstream_d_slots_len = self.n_layer * self.n_expert
        self._blk40_d_slots = [f"u4_blk40_exp_{e}" for e in range(self.n_expert)]

    # Deterministic synthetic trunk dynamics (L0..split-1 on GPU0, split..39 on GPU1)
    def _embed(self, tok: int, pos: int) -> list[float]:
        return [math.sin(0.13 * (tok + 1) + 0.07 * (pos + 1) + 0.31 * d) for d in range(self.dh)]

    def _l38_residual(self, tok: int, pos: int) -> list[float]:
        base = self._embed(tok, pos)
        return [v * 0.75 + 0.25 * math.cos(0.19 * (pos + 1) + d) for d, v in enumerate(base)]

    def _l39_moe_delta(self, tok: int, pos: int) -> list[float]:
        # Distinct non-trivial L39 FFN+MoE contribution deferred into output_rows / flush!
        return [1.85 * math.cos(0.41 * (tok + 3) + 0.29 * (pos + 2) + 0.53 * d) for d in range(self.dh)]

    def true_l39_residual(self, tok: int, pos: int) -> list[float]:
        return vec_add(self._l38_residual(tok, pos), self._l39_moe_delta(tok, pos))

    def _blk40_step_math(self, tok: int, pos: int, h_in: list[float], drop_moe_left: bool) -> tuple[list[float], list[float], int]:
        # eh_proj + QSA + HC_ffn + MoE(routed + shared) -> new 4-stream residual r_40 -> logits
        emb = self._embed(tok, pos)
        r_pre = [0.6 * e + 0.4 * h for e, h in zip(emb, h_in)]
        # Shared expert raw output fo_ (before sg_ sigmoid) and routed weighted sum d_wts * d_
        sh_fo = [0.3 * math.sin(r + 0.2 * d) for d, r in enumerate(r_pre)]
        sg_logit = 0.8 + 0.1 * (tok % 5)
        routed_sum = [1.4 * math.cos(1.3 * r - 0.17 * d) for d, r in enumerate(r_pre)]
        if drop_moe_left:
            # Classic bug: calling q4_gr_write(r_, fo_, ...) while moe_left_==true drops routed_sum AND sg_ gate!
            r_post = vec_add(r_pre, sh_fo)
        else:
            combined = vec_add(routed_sum, [v * (1.0 / (1.0 + math.exp(-sg_logit))) for v in sh_fo])
            r_post = vec_add(r_pre, combined)
        # Produce deterministic logits over allowed vocab slice
        n_out = self.n_vocab if self.fault.draft_hardcode_n_vocab else self.draft_vocab
        if n_out != self.draft_vocab:
            self.vocab_slice_violations += 1
        # Compact deterministic logits (first 16 buckets represent vocab projection; argmax stays within n_out)
        score_vec = [sum(r_post[d] * math.cos(0.37 * (k + 1) + 0.23 * d) for d in range(self.dh)) for k in range(16)]
        best_k = max(range(16), key=lambda k: (score_vec[k], -k))
        tok_out = (best_k * 4099 + int(abs(r_post[0]) * 100)) % n_out
        return r_post, score_vec, tok_out

    def _record_or_replay_graph(self, tag: str, n: int, has_draft: bool) -> str:
        key = (tag, n) if self.fault.wkey_ignore_draft else (tag, n, has_draft)
        expected_body = f"{tag}:n={n}:draft={has_draft}"
        if key in self.graph_cache:
            if self.graph_cache[key] != expected_body:
                self.graph_collisions += 1
            return self.graph_cache[key]
        self.graph_cache[key] = expected_body
        return expected_body

    def _draft_rows(self, tokens: list[int], first: int, n: int, pos_used: int) -> None:
        # Upstream Qwen4::draft_rows: writes blk.40 KV for [first, n) at pos_used + at using hn_[at],
        # then rolls hn_[n] -> hn_[0] and resets ahead_pos_ = -1.
        for at in range(first, n):
            p = pos_used + at
            self.draft_kv[p] = (tokens[at], list(self.hn_slots[at]))
            self.draft_kv_writes[p] = self.draft_kv_writes.get(p, 0) + 1
        self.hn_slots[0] = list(self.hn_slots[n])
        self.ahead_pos = -1

    def eval_one(self, tok: int) -> None:
        assert self.pos0 == self.pos1
        can_take = (
            not self.e0_draft
            and (self.sym_pp_draft_env or not self.e1_draft)
            and self.all_cached
        )
        if not can_take:
            self.fallback_hits += 1
            # Upstream fallback path (exact semantics)
            r_final = self.true_l39_residual(tok, self.pos1)
            if self.e1_draft:
                self.hn_slots[1] = list(r_final)
                first = 1 if (self.ahead_pos == self.pos1 and tok == self.ahead_tok) else 0
                if first == 1:
                    self.ahead_dedup_skips += 1
                self._draft_rows([tok], first, 1, self.pos1)
            self.gdn_state.append(tok)
            self.pos0 += 1
            self.pos1 += 1
            return

        self.sym_pp_eval_hits += 1
        pos_before = self.pos1
        ahead_pos_before = self.ahead_pos
        ahead_tok_before = self.ahead_tok

        # Graph key check on GPU1
        graph_body = self._record_or_replay_graph("stage1_eval", 1, self.e1_draft)
        graph_copies_hn = graph_body.endswith("draft=True")

        # GPU1 L39 runs with defer_moe_combine = True: r_ holds L38 until output_rows + flush!
        r_cur = self._l38_residual(tok, pos_before)
        if self.e1_draft and graph_copies_hn and self.fault.hn_copy_before_flush:
            dst_slot = 0 if self.fault.hn_overwrite_slot0 else 1
            self.hn_slots[dst_slot] = list(r_cur)

        # output_rows + flush_pending_moe_combine materializes L39 residual into e1->r_
        r_cur = vec_add(r_cur, self._l39_moe_delta(tok, pos_before))

        if self.e1_draft and graph_copies_hn and not self.fault.hn_copy_before_flush:
            dst_slot = 0 if self.fault.hn_overwrite_slot0 else 1
            self.hn_slots[dst_slot] = list(r_cur)

        # sym_pp_launch_stage1 advances pos1 and clears ahead_pos
        self.gdn_state.append(tok)
        self.pos0 = pos_before + 1
        self.pos1 = pos_before + 1
        self.ahead_pos = -1

        if self.e1_draft:
            if self.fault.eval_stale_pos_and_ahead:
                # Buggy DevOps: reads wiped ahead_pos & already-incremented pos1!
                first = 1 if (self.ahead_pos == self.pos1 and tok == self.ahead_tok) else 0
                self._draft_rows([tok], first, 1, self.pos1)
            else:
                first = 1 if (ahead_pos_before == pos_before and tok == ahead_tok_before) else 0
                if first == 1:
                    self.ahead_dedup_skips += 1
                # Temporarily restore pos_before while calling e1->draft_rows, then restore pos_before + 1
                self._draft_rows([tok], first, 1, pos_before)

    def draft(self, tok: int, i: int) -> tuple[int, list[float]]:
        assert self.e1_draft and self.pos0 == self.pos1
        p = self.pos1 + i
        h_in = self.hn_slots[0] if i == 0 else self.hn_slots[1]  # own = hn_ + dh

        use_fast = self.mtp_draft_env and self.all_cached
        if use_fast:
            self.draft_step_fast_hits += 1
            # Check blk.40 slot table access safety (index == n_layer_ == 40)
            if self.fault.d_slots_oob_blk40:
                idx = self.n_layer * self.n_expert
                if idx >= self._upstream_d_slots_len:
                    self.oob_faults += 1
            else:
                assert len(self._blk40_d_slots) == self.n_expert
            r_post, scores, next_tok = self._blk40_step_math(tok, p, h_in, drop_moe_left=self.fault.draft_drop_moe_left)
        else:
            self.draft_step_fallback_hits += 1
            r_post, scores, next_tok = self._blk40_step_math(tok, p, h_in, drop_moe_left=False)

        # block_attend writes blk.40 KV at pos + i (i==0 becomes reusable by eval/keep via ahead_pos_)
        self.draft_kv[p] = (tok, list(h_in))
        self.draft_kv_writes[p] = self.draft_kv_writes.get(p, 0) + 1
        # Save raw 4-stream residual into own = hn_ + dh for step i + 1
        self.hn_slots[1] = list(r_post)
        if i == 0:
            self.ahead_pos = self.pos1
            self.ahead_tok = tok
        return next_tok, scores

    def window(self, tokens: list[int]) -> None:
        t = len(tokens)
        assert 2 <= t <= 8 and self.pos0 == self.pos1
        can_take = (
            not self.e0_draft
            and (self.sym_pp_draft_env or not self.e1_draft)
            and not self.fuse_draft
            and self.all_cached
        )
        self.win_toks = list(tokens)
        self.win_len = t

        # Record recurrent snapshots according to snap_tokens(t)
        snaps = snap_tokens_model(t)
        self.snap_states = []
        base_state = list(self.gdn_state)
        for i in range(t):
            base_state.append(tokens[i])
            if (snaps >> i) & 1:
                self.snap_states.append(list(base_state))
        self.gdn_state = list(base_state)

        if not can_take:
            self.fallback_hits += 1
            if self.e1_draft:
                for i in range(t):
                    self.hn_slots[1 + i] = self.true_l39_residual(tokens[i], self.pos1 + i)
            return

        self.sym_pp_window_hits += 1
        graph_body = self._record_or_replay_graph("stage1_window", t, self.e1_draft)
        graph_copies_hn = graph_body.endswith("draft=True")

        r_batch = [self._l38_residual(tokens[i], self.pos1 + i) for i in range(t)]
        if self.e1_draft and graph_copies_hn and self.fault.hn_copy_before_flush:
            for i in range(t):
                dst = (0 if self.fault.hn_overwrite_slot0 else 1) + i
                self.hn_slots[dst] = list(r_batch[i])

        # output_rows + flush_pending_moe_combine materializes L39 residuals
        r_batch = [vec_add(r_batch[i], self._l39_moe_delta(tokens[i], self.pos1 + i)) for i in range(t)]
        if self.e1_draft and graph_copies_hn and not self.fault.hn_copy_before_flush:
            for i in range(t):
                dst = (0 if self.fault.hn_overwrite_slot0 else 1) + i
                self.hn_slots[dst] = list(r_batch[i])

    def keep(self, n: int) -> None:
        assert 1 <= n <= self.win_len
        if n < self.win_len:
            left = snap_tokens_model(self.win_len) & ((1 << n) - 1)
            from_idx = left.bit_length()
            snap_slot = bin(left).count("1") - 1
            self.gdn_state = list(self.snap_states[snap_slot])
            # Replay unsnapshotted [from_idx, n) tokens into recurrent state
            for idx in range(from_idx, n):
                self.gdn_state.append(self.win_toks[idx])

        if self.e1_draft:
            first = 1 if (self.ahead_pos == self.pos1 and self.win_toks[0] == self.ahead_tok) else 0
            if first == 1:
                self.ahead_dedup_skips += 1
            self._draft_rows(self.win_toks, first, n, self.pos1)

        self.pos0 += n
        self.pos1 += n
        self.win_len = 0


def test_combinatorial_mtp_state_machine() -> None:
    """Table-driven constrained combinatorial matrix across physically meaningful subsets of R1..R9."""

    # Each row maps a distinct subset of features/interactions -> compact observable outcome signature
    # (final_pos, expected_eval_hits, expected_win_hits, expected_fallbacks, expected_dedups, expect_fast_draft)
    cases = [
        # 1. Pure MTP chain (K=3), Copy-Lookup miss, full accept n==t==4, then eval(1) -> dedup + exact KV
        ("mtp_k3_full_accept_then_eval", dict(split=21, sym_env=True, mtp_env=True, cached=True, fuse=False, e0_d=False),
         [("eval", 101), ("mtp_win", 102, 3, 4), ("eval", 109)],
         (6, 2, 1, 0, 1, True)),
        # 2. Partial accept inside t=6 window (hits unsnapshotted gap replay from=4, n=5 < t=6!)
        ("mtp_k5_partial_accept_gap_replay", dict(split=22, sym_env=True, mtp_env=True, cached=True, fuse=False, e0_d=False),
         [("eval", 201), ("mtp_win", 202, 5, 5), ("mtp_win", 208, 2, 2)],
         (8, 1, 2, 0, 2, True)),
        # 3. Complete reject (n==1 of t=4) followed immediately by another MTP draft round
        ("mtp_k3_full_reject_then_retry", dict(split=21, sym_env=True, mtp_env=True, cached=True, fuse=False, e0_d=False),
         [("eval", 301), ("mtp_win", 302, 3, 1), ("mtp_win", 303, 2, 3)],
         (5, 1, 2, 0, 2, True)),
        # 4. Copy-Lookup priority hit (skips MTP draft; ahead_pos stays -1 so draft_rows writes all n tokens!)
        ("copy_lookup_priority_then_mtp_fallback", dict(split=20, sym_env=True, mtp_env=True, cached=True, fuse=False, e0_d=False),
         [("eval", 401), ("lookup_win", [402, 403, 404, 405], 4), ("mtp_win", 406, 3, 2)],
         (7, 1, 2, 0, 1, True)),
        # 5. Draft token 0 followed by eval(1) with SAME token (tests musa_sym_pp_eval ahead_pos_ dedup!)
        ("draft0_then_eval1_same_tok_dedup", dict(split=21, sym_env=True, mtp_env=True, cached=True, fuse=False, e0_d=False),
         [("eval", 501), ("draft_only", 502), ("eval", 502)],
         (2, 2, 0, 0, 1, True)),
        # 6. Draft token 0 followed by eval(1) with DIFFERENT token (ahead_tok mismatch -> MUST NOT skip!)
        ("draft0_then_eval1_diff_tok_no_dedup", dict(split=21, sym_env=True, mtp_env=True, cached=True, fuse=False, e0_d=False),
         [("eval", 601), ("draft_only", 602), ("eval", 699)],
         (2, 2, 0, 0, 0, True)),
        # 7. HERD_MUSA_SYM_PP_DRAFT=0 disables sym_pp for e1->draft_ -> clean fallback, identical math
        ("env_sym_pp_draft_off_fallback", dict(split=21, sym_env=False, mtp_env=True, cached=True, fuse=False, e0_d=False),
         [("eval", 701), ("mtp_win", 702, 2, 3)],
         (4, 0, 0, 2, 1, True)),
        # 8. HERD_MUSA_MTP_DRAFT=0 keeps sym_pp eval/window fast while draft_step falls back cleanly
        ("env_mtp_draft_off_fallback", dict(split=21, sym_env=True, mtp_env=False, cached=True, fuse=False, e0_d=False),
         [("eval", 801), ("mtp_win", 802, 2, 3)],
         (4, 1, 1, 0, 1, False)),
        # 9. Non-all_cached forces BOTH sym_pp and draft_step fail-closed fallback
        ("not_all_cached_fail_closed", dict(split=21, sym_env=True, mtp_env=True, cached=False, fuse=False, e0_d=False),
         [("eval", 901), ("mtp_win", 902, 2, 2)],
         (3, 0, 0, 2, 1, False)),
        # 10. e0->draft_ == true MUST always be rejected by sym_pp even when HERD_MUSA_SYM_PP_DRAFT=1
        ("e0_draft_always_rejected", dict(split=21, sym_env=True, mtp_env=True, cached=True, fuse=False, e0_d=True),
         [("eval", 1001), ("mtp_win", 1002, 2, 3)],
         (4, 0, 0, 2, 1, True)),
        # 11. fuse_draft_ == true MUST reject musa_sym_pp_window (mutually exclusive with DFlash2 fuse)
        ("fuse_draft_rejects_window", dict(split=21, sym_env=True, mtp_env=True, cached=True, fuse=True, e0_d=False),
         [("eval", 1101), ("mtp_win", 1102, 2, 3)],
         (4, 1, 0, 1, 1, True)),
        # 12. Max window t=8 with partial accept n=7 (exercises 3-place snap_tokens gap replay & 8-slot hn_)
        ("max_window_t8_partial_accept_n7", dict(split=21, sym_env=True, mtp_env=True, cached=True, fuse=False, e0_d=False),
         [("eval", 1201), ("lookup_win", [1202, 1203, 1204, 1205, 1206, 1207, 1208, 1209], 7), ("mtp_win", 1210, 2, 3)],
         (11, 1, 2, 0, 1, True)),
    ]

    for name, cfg, ops, expected_sig in cases:
        m = DualGpuMtpModel(
            split_layer=cfg["split"],
            sym_pp_draft_env=cfg["sym_env"],
            mtp_draft_env=cfg["mtp_env"],
            all_cached=cfg["cached"],
            fuse_draft=cfg["fuse"],
            e0_draft_corrupt=cfg["e0_d"],
        )
        committed_toks: list[int] = []
        for op in ops:
            kind = op[0]
            if kind == "eval":
                tok = op[1]
                m.eval_one(tok)
                committed_toks.append(tok)
            elif kind == "draft_only":
                m.draft(op[1], 0)
            elif kind == "mtp_win":
                anchor, k_draft, accept_n = op[1], op[2], op[3]
                cur = anchor
                win = [anchor]
                for step_i in range(k_draft):
                    nxt, _ = m.draft(cur, step_i)
                    win.append(nxt)
                    cur = nxt
                m.window(win)
                m.keep(accept_n)
                committed_toks.extend(win[:accept_n])
            elif kind == "lookup_win":
                win, accept_n = list(op[1]), op[2]
                m.window(win)
                m.keep(accept_n)
                committed_toks.extend(win[:accept_n])

        sig = (
            m.pos1,
            m.sym_pp_eval_hits,
            m.sym_pp_window_hits,
            m.fallback_hits,
            m.ahead_dedup_skips,
            m.draft_step_fast_hits > 0 if any(o[0] in ("mtp_win", "draft_only") for o in ops) else True,
        )
        assert sig == expected_sig, f"Case {name!r} signature mismatch: got {sig}, expected {expected_sig}"
        assert m.pos0 == m.pos1 == len(committed_toks)
        assert m.gdn_state == committed_toks, f"Case {name!r}: GDN state diverged after keep/replay"
        assert m.graph_collisions == 0 and m.oob_faults == 0 and m.vocab_slice_violations == 0

        # Verify every committed position p in [0, pos) has exact blk.40 KV (tok[p], true_l39_residual(p-1))
        for p in range(m.pos1):
            assert p in m.draft_kv, f"Case {name!r}: missing blk.40 KV at pos {p}"
            kv_tok, kv_h = m.draft_kv[p]
            assert kv_tok == committed_toks[p], f"Case {name!r}: blk.40 KV tok mismatch at pos {p}"
            expected_h = [0.0] * m.dh if p == 0 else m.true_l39_residual(committed_toks[p - 1], p - 1)
            max_err = max(abs(a - b) for a, b in zip(kv_h, expected_h))
            assert max_err < 1e-12, f"Case {name!r}: blk.40 KV h_in mismatch at pos {p}: max_err={max_err}"

        # Verify hn_[0] holds the exact last committed token's L39 residual for the next draft(t, 0)
        last_h_ref = m.true_l39_residual(committed_toks[-1], m.pos1 - 1)
        assert max(abs(a - b) for a, b in zip(m.hn_slots[0], last_h_ref)) < 1e-12, (
            f"Case {name!r}: hn_[0] does not match last committed L39 residual"
        )

    print(f"PASS: 2-GPU --layer-split MTP + Copy-Lookup combinatorial matrix ({len(cases)} subsets)")


# ---------------------------------------------------------------------------
# Part 2: 6 Explicit Falsifying Counterexamples
# ---------------------------------------------------------------------------

def test_falsifying_counterexamples() -> None:
    # CE1: Copying r_ -> hn_ + dh BEFORE output_rows + flush_pending_moe_combine feeds stale L38 residual!
    ref = DualGpuMtpModel()
    bad_order = DualGpuMtpModel(fault=FaultInject(hn_copy_before_flush=True))
    ref.eval_one(42)
    bad_order.eval_one(42)
    _, ref_scores = ref.draft(99, 0)
    _, bad_scores = bad_order.draft(99, 0)
    h_diff = max(abs(a - b) for a, b in zip(ref.hn_slots[0], bad_order.hn_slots[0]))
    score_diff = max(abs(a - b) for a, b in zip(ref_scores, bad_scores))
    assert h_diff > 0.5 and score_diff > 0.2, (
        f"CE1 failed to distinguish pre-flush stale L38 residual: h_diff={h_diff}, score_diff={score_diff}"
    )

    # CE2: musa_sym_pp_eval calling draft_rows AFTER sym_pp_launch_stage1 increments pos_ & wipes ahead_pos_
    bad_eval = DualGpuMtpModel(fault=FaultInject(eval_stale_pos_and_ahead=True))
    bad_eval.eval_one(10)
    bad_eval.draft(20, 0)  # writes KV at pos=1, sets ahead_pos=1, ahead_tok=20
    bad_eval.eval_one(20)  # buggy: fails dedup AND writes shifted KV at pos=2!
    assert 2 in bad_eval.draft_kv and bad_eval.ahead_dedup_skips == 0, (
        "CE2 failed to catch +1 shifted blk.40 KV write and missed ahead_pos dedup!"
    )

    # CE3: Qwen4::draft_step calling raw q4_gr_write after moe_card(moe_sum_later==true) drops routed experts + sg_!
    good_step = DualGpuMtpModel()
    bad_step = DualGpuMtpModel(fault=FaultInject(draft_drop_moe_left=True))
    good_step.eval_one(77)
    bad_step.eval_one(77)
    _, sc_good = good_step.draft(88, 0)
    _, sc_bad = bad_step.draft(88, 0)
    own_diff = max(abs(a - b) for a, b in zip(good_step.hn_slots[1], bad_step.hn_slots[1]))
    assert own_diff > 0.5 and max(abs(a - b) for a, b in zip(sc_good, sc_bad)) > 0.5, (
        "CE3 failed to catch dropped moe_left_ routed experts + sg_ gate in draft_step!"
    )

    # CE4: draft_step hardcoding n_vocab_ instead of Engine::draft_rows()
    bad_vocab = DualGpuMtpModel(fault=FaultInject(draft_hardcode_n_vocab=True))
    bad_vocab.eval_one(11)
    bad_vocab.draft(12, 0)
    assert bad_vocab.vocab_slice_violations == 1, "CE4 failed to catch hardcoded n_vocab_!"

    # CE5: MUSA Graph wkey omitting e1->draft_ causes cross-mode graph collision
    bad_wkey = DualGpuMtpModel(fault=FaultInject(wkey_ignore_draft=True))
    bad_wkey.e1_draft = False
    bad_wkey.eval_one(5)
    bad_wkey.e1_draft = True
    bad_wkey.eval_one(6)
    assert bad_wkey.graph_collisions == 1, "CE5 failed to catch MUSA Graph wkey collision on draft_ toggle!"

    # CE6: Non-Metal upstream d_slots_ only has n_layer * n_expert entries -> il == n_layer_ OOB!
    bad_slots = DualGpuMtpModel(fault=FaultInject(d_slots_oob_blk40=True))
    bad_slots.eval_one(15)
    bad_slots.draft(16, 0)
    assert bad_slots.oob_faults == 1, "CE6 failed to catch d_slots_ OOB access at il == n_layer_!"

    print("PASS: All 6 falsifying MTP counterexamples trigger loud observable failures")


# ---------------------------------------------------------------------------
# Part 3: Source Contract Checks (features/grouped-moe/src/seams.cpp)
# ---------------------------------------------------------------------------

def _check_hn_copy_after_output_and_flush(fn_body_clean: str, fn_name: str) -> None:
    """Assert hn_ + dh copy sits strictly AFTER BOTH output_rows(...) AND flush_pending_moe_combine()."""
    # Narrow to the sym_pp_exec_graph lambda (avoiding the optional do_prof1 profiling branch)
    graph_idx = fn_body_clean.find("sym_pp_exec_graph(")
    assert graph_idx != -1, f"R2 VIOLATION: {fn_name} missing sym_pp_exec_graph("
    graph_region = fn_body_clean[graph_idx:]

    out_m = re.search(r"e1->output_rows\s*\(", graph_region)
    assert out_m, f"R2 VIOLATION: {fn_name} graph lambda missing e1->output_rows("
    flush_m = re.search(r"flush_pending_moe_combine\s*\(\s*\)", graph_region[out_m.end() :])
    assert flush_m, f"R2 VIOLATION: {fn_name} graph lambda missing flush_pending_moe_combine() after output_rows"
    flush_end = out_m.end() + flush_m.end()

    # Look for ANY copy touching e1->hn_ inside the graph lambda
    any_hn_copy = list(
        re.finditer(
            r"(?:copy2|cudaMemcpyAsync)\s*\([^;]*e1->r_[^;]*e1->hn_|(?:copy2|cudaMemcpyAsync)\s*\([^;]*e1->hn_[^;]*e1->r_",
            graph_region,
        )
    )
    assert any_hn_copy, (
        f"R2 VIOLATION: {fn_name} missing e1->r_ -> e1->hn_ + dh copy inside sym_pp_exec_graph!"
    )
    for m in any_hn_copy:
        assert m.start() > flush_end, (
            f"R2 VIOLATION: {fn_name} copies e1->r_ into e1->hn_ BEFORE output_rows + flush_pending_moe_combine()! "
            f"Under defer_moe_combine, e1->r_ still holds stale L38 residual until BOTH complete!"
        )
        # Must write to e1->hn_ + <offset>, NEVER clobber e1->hn_[0..dh) directly!
        stmt_end = graph_region.find(";", m.start())
        stmt = graph_region[m.start() : stmt_end if stmt_end != -1 else m.end() + 80]
        assert re.search(r"e1->hn_\s*\+", stmt), (
            f"R2 VIOLATION: {fn_name} writes to e1->hn_ without '+ dh' offset (would clobber previous token's residual!): {stmt!r}"
        )

    # Copy must be guarded by e1->draft_ (and e1->hn_ / draft_h_from_residual) so draft_=false never derefs null hn_
    pre_ctx = graph_region[max(0, any_hn_copy[0].start() - 320) : any_hn_copy[0].start()]
    assert "e1->draft_" in pre_ctx or "raw_h" in pre_ctx, (
        f"R2 VIOLATION: {fn_name} e1->hn_ copy must be guarded by e1->draft_"
    )


def _check_wkey_encodes_draft(fn_body_clean: str, fn_name: str) -> None:
    m_wk = re.search(r"if\s*\(\s*whole_ok\s*\)\s*\{", fn_body_clean)
    assert m_wk, f"R3 VIOLATION: {fn_name} missing if (whole_ok) wkey builder"
    wkey_block = extract_brace_block(fn_body_clean, "if (whole_ok)", max(0, m_wk.start() - 2))
    assert re.search(r"e1->draft_", wkey_block), (
        f"R3 VIOLATION: {fn_name} MUSA Graph wkey MUST encode e1->draft_ to prevent draft on/off graph collision!"
    )


def check_source_contracts(files: dict[str, str]) -> None:
    seams = files["seams.cpp"]
    seams_c = strip_comments(seams)

    # ---- R1: HERD_MUSA_SYM_PP_DRAFT default ON + e0->draft_ ALWAYS rejected ----
    m_sp_env = re.search(r'std::getenv\(\s*"HERD_MUSA_SYM_PP_DRAFT"\s*\)[\s\S]{0,220}', seams_c)
    assert m_sp_env, "R1 VIOLATION: seams.cpp missing HERD_MUSA_SYM_PP_DRAFT environment toggle"
    assert re.search(r"!\s*\([^)]*v\[0\]\s*==\s*'0'|v\[0\]\s*!=\s*'0'|std::atoi\([^)]*\)\s*!=\s*0", m_sp_env.group(0)), (
        "R1 VIOLATION: HERD_MUSA_SYM_PP_DRAFT must default ON (disabled only when explicitly '0')"
    )
    assert is_inside_musa_guard(seams, "HERD_MUSA_SYM_PP_DRAFT"), (
        "R10 VIOLATION: HERD_MUSA_SYM_PP_DRAFT must be guarded inside #if defined(__MUSA_BUILD__)"
    )

    eval_body = strip_comments(extract_brace_block(seams, "void musa_sym_pp_eval("))
    win_body = strip_comments(extract_brace_block(seams, "void musa_sym_pp_window("))

    # e0->draft_ MUST still be unconditionally rejected in BOTH eval and window
    assert re.search(r"\be0->draft_\b", eval_body), (
        "R1 VIOLATION: musa_sym_pp_eval MUST still reject e0->draft_ (non-tail card cannot hold MTP)"
    )
    assert re.search(r"\be0->draft_\b", win_body), (
        "R1 VIOLATION: musa_sym_pp_window MUST still reject e0->draft_"
    )
    # Neither eval nor window may unconditionally reject e1->draft_ / e0->next_->draft_
    assert not re.search(r"\|\|\s*e0->next_->draft_\s*\|\|", eval_body), (
        "R1 VIOLATION: musa_sym_pp_eval still unconditionally rejects e0->next_->draft_!"
    )
    assert not re.search(r"\|\|\s*e1->draft_\s*\|\|", win_body), (
        "R1 VIOLATION: musa_sym_pp_window still unconditionally rejects e1->draft_!"
    )
    # fuse_draft_ MUST remain rejected in musa_sym_pp_window
    assert "e0->fuse_draft_" in win_body and "e1->fuse_draft_" in win_body, (
        "R1 VIOLATION: musa_sym_pp_window must keep rejecting e0->fuse_draft_ || e1->fuse_draft_"
    )

    # ---- R2 & R3: sym_pp_launch_stage1 & sym_pp_window_stage1 hn_ copy ordering + wkey isolation ----
    st1_body = strip_comments(extract_brace_block(seams, "bool sym_pp_launch_stage1("))
    win1_body = strip_comments(extract_brace_block(seams, "bool sym_pp_window_stage1("))

    _check_hn_copy_after_output_and_flush(st1_body, "sym_pp_launch_stage1")
    _check_hn_copy_after_output_and_flush(win1_body, "sym_pp_window_stage1")
    _check_wkey_encodes_draft(st1_body, "sym_pp_launch_stage1")
    _check_wkey_encodes_draft(win1_body, "sym_pp_window_stage1")

    # ---- R4: musa_sym_pp_eval captures ahead_pos_/ahead_tok_ BEFORE stage1 & calls e1->draft_rows with pos_before ----
    st1_call = eval_body.find("sym_pp_launch_stage1(")
    assert st1_call != -1, "R4 VIOLATION: musa_sym_pp_eval missing sym_pp_launch_stage1 call"
    ahead_pos_read = eval_body.find("e1->ahead_pos_")
    ahead_tok_read = eval_body.find("e1->ahead_tok_")
    assert ahead_pos_read != -1 and ahead_pos_read < st1_call, (
        "R4 VIOLATION: musa_sym_pp_eval MUST read e1->ahead_pos_ BEFORE sym_pp_launch_stage1 (which resets ahead_pos_ = -1)!"
    )
    assert ahead_tok_read != -1 and ahead_tok_read < st1_call, (
        "R4 VIOLATION: musa_sym_pp_eval MUST read e1->ahead_tok_ BEFORE sym_pp_launch_stage1!"
    )
    sync1 = eval_body.find("cudaStreamSynchronize(", st1_call)
    draft_rows_call = eval_body.find("e1->draft_rows(", st1_call)
    assert sync1 != -1 and draft_rows_call != -1 and draft_rows_call > sync1, (
        "R4 VIOLATION: musa_sym_pp_eval MUST call e1->draft_rows(...) AFTER syncing e1->st_!"
    )
    # Must temporarily restore e1->pos_ = pos_before around e1->draft_rows(...) because stage1 already incremented pos_!
    between_sync_and_end = eval_body[sync1:]
    dr_rel = between_sync_and_end.find("e1->draft_rows(")
    pos_restore = re.search(r"e1->pos_\s*=\s*pos_before\b", between_sync_and_end)
    pos_re_advance = re.search(
        r"e1->pos_\s*=\s*(?:pos_before\s*\+\s*1\b|[A-Za-z_]\w*)",
        between_sync_and_end[dr_rel:],
    )
    has_raii_pos_guard = bool(re.search(r"~[A-Za-z_]\w*\s*\([^)]*\)\s*\{[^}]*pos_\s*=", between_sync_and_end[:dr_rel]))
    assert pos_restore and pos_restore.start() < dr_rel and (pos_re_advance or has_raii_pos_guard), (
        "R4 VIOLATION: musa_sym_pp_eval MUST set e1->pos_ = pos_before before e1->draft_rows(...) "
        "and restore e1->pos_ afterward to prevent +1 shifted blk.40 KV rows!"
    )

    # ---- R5 & R6: _ZN6strata4poly5Qwen410draft_stepEii seam registration & implementation ----
    draft_sym = "_ZN6strata4poly5Qwen410draft_stepEii"
    assert draft_sym in seams_c, (
        f"R5 VIOLATION: seams.cpp does not register Qwen4::draft_step seam ({draft_sym})!"
    )
    assert is_inside_musa_guard(seams, draft_sym), (
        f"R10 VIOLATION: {draft_sym} registration must be inside #if defined(__MUSA_BUILD__)"
    )

    # Extract replacement & original symbol names from the seam table entry
    m_reg = re.search(
        r'"_ZN6strata4poly5Qwen410draft_stepEii"\s*,\s*"[^"]+"\s*,\s*herd::raw\(\s*&\s*(\w+)\s*\)\s*,'
        r'\s*reinterpret_cast<void\*\*>\(\s*&\s*(\w+)\s*\)',
        seams_c,
    )
    assert m_reg, f"R5 VIOLATION: malformed seam registration entry for {draft_sym}"
    repl_fn, orig_fn = m_reg.group(1), m_reg.group(2)

    m_def = re.search(rf"\bvoid\s+{re.escape(repl_fn)}\s*\(", seams)
    assert m_def, f"R5 VIOLATION: definition of {repl_fn}(...) not found in seams.cpp"
    draft_body = strip_comments(extract_brace_block(seams, m_def.group(0), m_def.start()))

    # HERD_MUSA_MTP_DRAFT default ON + fail-closed fallback to orig_fn
    m_mtp_env = re.search(r'std::getenv\(\s*"HERD_MUSA_MTP_DRAFT"\s*\)[\s\S]{0,220}', seams_c)
    assert m_mtp_env, "R5 VIOLATION: seams.cpp missing HERD_MUSA_MTP_DRAFT environment toggle"
    assert re.search(r"!\s*\([^)]*v\[0\]\s*==\s*'0'|v\[0\]\s*!=\s*'0'|std::atoi\([^)]*\)\s*!=\s*0", m_mtp_env.group(0)), (
        "R5 VIOLATION: HERD_MUSA_MTP_DRAFT must default ON (disabled only when explicitly '0')"
    )
    assert is_inside_musa_guard(seams, "HERD_MUSA_MTP_DRAFT"), (
        "R10 VIOLATION: HERD_MUSA_MTP_DRAFT must be guarded inside #if defined(__MUSA_BUILD__)"
    )
    assert f"{orig_fn}(" in draft_body, (
        f"R5 VIOLATION: {repl_fn} missing fail-closed fallback call to {orig_fn}(...)"
    )
    assert "all_cached()" in draft_body, (
        f"R5 VIOLATION: {repl_fn} must check e->all_cached() before taking on-card U4 draft path"
    )

    # Core Qwen4::draft_step operations
    for req_tok, desc in [
        ("draft_input_q4(", "e->draft_input_q4(...)"),
        ("block_attend(", "e->block_attend(...)"),
        ("gr_read_after_write(", "e->gr_read_after_write(B.hc_ffn, ...)"),
        ("moe_router(", "e->moe_router(L, 1)"),
        ("moe_shared(", "e->moe_shared(L, n_layer_, 1)"),
        ("moe_card(", "e->moe_card(L, n_layer_, 1, ...)"),
        ("d_hc_head_", "e->gr_read(e->d_hc_head_, ...)"),
        ("draft_rows()", "head.n_out = e->draft_rows() vocab slice"),
        ("finish_logits(", "e->finish_logits(...)"),
    ]:
        assert req_tok in draft_body, f"R6 VIOLATION: {repl_fn} missing required step {desc} ({req_tok!r})"

    # R6 critical anti-shortcut: MUST handle moe_left_ (q4_moe_combine_gr_write or layer_tail+flush) BEFORE copying r_ -> own!
    has_moe_combine = (
        "q4_moe_combine_gr_write" in draft_body
        or ("layer_tail(" in draft_body and "flush_pending_moe_combine" in draft_body)
    )
    assert "moe_left_" in draft_body and has_moe_combine, (
        f"R6 VIOLATION: {repl_fn} MUST handle e->moe_left_ via q4_moe_combine_gr_write (or layer_tail+flush) "
        f"after moe_card(); calling raw q4_gr_write silently drops all 8 routed experts + sg_ gate!"
    )

    # R6: Copy r_ -> own (hn_ + hc_dim_) MUST happen AFTER MoE combine write to r_
    combine_pos = max(
        draft_body.find("q4_moe_combine_gr_write"),
        draft_body.find("flush_pending_moe_combine"),
        draft_body.find("q4_gr_write("),
    )
    own_copy_m = re.search(
        r"(?:copy2|cudaMemcpyAsync)\s*\([^;]*\b(?:r_|e->r_)\b[^;]*\bown\b|(?:copy2|cudaMemcpyAsync)\s*\([^;]*\bown\b[^;]*\b(?:r_|e->r_)\b",
        draft_body,
    )
    assert own_copy_m and own_copy_m.start() > combine_pos, (
        f"R6 VIOLATION: {repl_fn} must copy finalized r_ -> own (hn_ + hc_dim_) strictly AFTER MoE write to r_!"
    )
    assert re.search(r"own\s*=\s*e->hn_\s*\+\s*(?:size_t\()?\s*e->(?:hc_dim_|draft_h_floats\(\))", draft_body), (
        f"R6 VIOLATION: {repl_fn} must define own = e->hn_ + e->hc_dim_ (or draft_h_floats())"
    )

    # R6: Vocab slice must assign head.n_out = ...draft_rows(), NEVER hardcode n_vocab_!
    assert re.search(r"\.n_out\s*=\s*[^;]*draft_rows\s*\(\s*\)", draft_body), (
        f"R6 VIOLATION: {repl_fn} must slice head.n_out = e->draft_rows() (never hardcode n_vocab_!)"
    )
    assert not re.search(r"\.n_out\s*=\s*[^;]*n_vocab_", draft_body), (
        f"R6 VIOLATION: {repl_fn} hardcodes head.n_out = n_vocab_ instead of draft_rows()!"
    )

    # ---- R7: musa_fill_expert_cache & moe_card blk.40 (il == n_layer_) compatibility + anti-OOB ----
    fill_body = strip_comments(extract_brace_block(seams, "void musa_fill_expert_cache("))
    assert "e->layers_.size()" in fill_body and "int(e->layers_.size()) > 64" in fill_body, (
        "R7 VIOLATION: musa_fill_expert_cache must iterate e->layers_.size() with <= 64 layer_mask guard"
    )
    # CRITICAL OOB GUARD: Upstream non-Metal d_slots_ is sized strictly to n_layer_ * n_expert_!
    # Neither musa_fill_expert_cache nor ensure_musa_d_slots may memcpy layers_.size() * n_exp into e->d_slots_!
    assert not re.search(
        r"e->h_slots_\.assign\s*\(\s*e->layers_\.size\(\)\s*\*\s*size_t\(\s*n_exp\s*\)",
        fill_body,
    ), (
        "R7 OOB VIOLATION: musa_fill_expert_cache attempts to memcpy layers_.size()*n_exp into upstream e->d_slots_, "
        "which on non-Metal is only allocated for n_layer_*n_expert_ (GPU heap overflow)!"
    )
    moe_card_body = strip_comments(extract_brace_block(seams, "bool moe_card("))
    # When index >= e->n_layer_ (blk.40), moe_card MUST NOT index e->d_slots_ + size_t(index) * n_expert_!
    has_blk40_slot_guard = bool(
        re.search(
            r"(?:index\s*>=\s*e->n_layer_|index\s*==\s*e->n_layer_|draft_slots|layer_slots_for|musa_layer_slots)",
            moe_card_body,
        )
    )
    assert has_blk40_slot_guard, (
        "R7 OOB VIOLATION: moe_card() indexes e->d_slots_ + size_t(index) * e->n_expert_ without guarding "
        "index == e->n_layer_ (blk.40)! Upstream non-Metal d_slots_ only has n_layer_ rows -> GPU OOB crash!"
    )

    # ---- R8: 33-CTA Router search in lin_raw must include il == n_layer_ (blk.40) ----
    lin_raw_body = strip_comments(extract_brace_block(seams, "void lin_raw("))
    m_rtr_loop = re.search(r"gate_inp\.p\s*==\s*w\.p", lin_raw_body)
    assert m_rtr_loop, "R8 VIOLATION: lin_raw missing router gate_inp.p == w.p lookup"
    rtr_ctx = lin_raw_body[max(0, m_rtr_loop.start() - 320) : m_rtr_loop.end() + 80]
    assert not re.search(r"il_hi\s*=\s*std::min<int>\(\s*int\(\s*q4->layers_\.size\(\)\s*\)\s*,\s*q4->hi_\s*\)", rtr_ctx), (
        "R8 VIOLATION: lin_raw 33-CTA Router loop caps il_hi at q4->hi_ (= n_layer_), silently excluding blk.40 (il == n_layer_)!"
    )


# ---------------------------------------------------------------------------
# Part 4: 13 Adversarial Negative Mutation Self-Checks
# ---------------------------------------------------------------------------

def _build_minimal_synthetic_green_fixture() -> dict[str, str]:
    """Minimal syntactically faithful fixture used ONLY while real source is RED to prove mutation lethality."""
    return {
        "seams.cpp": """
#if defined(__MUSA_BUILD__)
static const void* const* musa_layer_slots(Engine* e, int index) {
    if (index == e->n_layer_) return nullptr;
    return e->d_slots_ + size_t(index) * size_t(e->n_expert_);
}
void musa_fill_expert_cache(Engine* e) {
    if (int(e->layers_.size()) > 64) return;
    for (int il = 0; il < int(e->layers_.size()); ++il) {}
    if (e->d_slots_) {
        e->h_slots_.assign(size_t(e->n_layer_) * size_t(n_exp), nullptr);
    }
}
bool moe_card(Engine* e, Layer& layer, int index, int rows, bool a, int b, int c, bool d) {
    const void* const* layer_slots = musa_layer_slots(e, index);
    (void)layer_slots;
    return true;
}
void lin_raw(Engine* e, const Dev& w, const float* x, float* y, int rows, const void* xq, int a, bool b) {
    const int il_lo = std::max(0, q4->lo_);
    const int il_hi = std::min<int>(int(q4->layers_.size()), q4->hi_ + (q4->draft_ ? 1 : 0));
    for (int il = il_lo; il < il_hi; ++il) {
        if (q4->layers_[size_t(il)].gate_inp.p == w.p) {}
    }
}
static bool sym_pp_draft_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_SYM_PP_DRAFT");
        return !(v && v[0] == '0');
    }();
    return on;
}
bool sym_pp_launch_stage1(Engine* e1, const int* seqs, const int32_t* tokens, int n, int slot, bool picks, bool eval_logits_dst, bool allow_graph) {
    std::vector<int> wkey;
    if (whole_ok) {
        wkey.push_back(0x53594D10 | (eval_logits_dst ? 2 : 0) | (picks ? 1 : 0) | (e1->draft_ ? 4 : 0));
    }
    sym_pp_exec_graph(e1, wkey, whole_ok, [&] {
        e1->output_rows(0, n, e1->xn_);
        flush_pending_moe_combine();
        if (eval_logits_dst && e1->draft_ && e1->draft_h_from_residual() && e1->hn_) {
            const size_t dh = size_t(e1->draft_h_floats());
            copy2(e1->r_, e1->hn_ + dh, n * int(dh), nullptr, nullptr, 0, e1->st_);
        }
    });
    return true;
}
void musa_sym_pp_eval(Engine* e0, const int32_t* tokens, int n, bool want_logits) {
    if (n != 1 || !want_logits || !sym_pp_can_take_pair(e0, 1) ||
        e0->draft_ || (!sym_pp_draft_enabled() && e0->next_->draft_) || e0->image_at(e0->pos_)) {
        original_sym_eval(e0, tokens, n, want_logits);
        return;
    }
    Engine* e1 = e0->next_.get();
    const int64_t pos_before = e1->pos_;
    const int draft_first = (e1->ahead_pos_ == pos_before && tokens[0] == e1->ahead_tok_) ? 1 : 0;
    if (!sym_pp_launch_stage1(e1, &seq, tokens, 1, 0, picks, true, true)) return;
    cudaStreamSynchronize(st1);
    if (e1->draft_) {
        e1->pos_ = pos_before;
        e1->draft_rows(tokens, draft_first, 1);
        e1->pos_ = pos_before + 1;
    }
}
bool sym_pp_window_stage1(Engine* e1, const int32_t* tokens, int t, bool picks) {
    std::vector<int> wkey;
    if (whole_ok) {
        wkey.push_back(0x53594D30 | (picks ? 1 : 0) | (e1->draft_ ? 2 : 0));
    }
    sym_pp_exec_graph(e1, wkey, whole_ok, [&] {
        e1->output_rows(0, t, e1->xn_);
        flush_pending_moe_combine();
        if (e1->draft_ && e1->draft_h_from_residual() && e1->hn_) {
            const size_t dh = size_t(e1->draft_h_floats());
            copy2(e1->r_, e1->hn_ + dh, t * int(dh), nullptr, nullptr, 0, e1->st_);
        }
    });
    return true;
}
void musa_sym_pp_window(Engine* e0, const int32_t* tokens, int t) {
    Engine* e1 = e0->next_.get();
    if (!e1 || e0->draft_ || (!sym_pp_draft_enabled() && e1->draft_) || e0->fuse_draft_ || e1->fuse_draft_) {
        original_sym_window(e0, tokens, t);
        return;
    }
}
void musa_q4_draft_step(Qwen4* e, int32_t token, int i) {
    static const bool mtp_on = [] {
        const char* v = std::getenv("HERD_MUSA_MTP_DRAFT");
        return !(v && v[0] == '0');
    }();
    if (!mtp_on || !e || !e->all_cached() || e->opt_.dump) {
        original_q4_draft_step(e, token, i);
        return;
    }
    Layer& L = e->layers_[size_t(e->n_layer_)];
    auto& B = e->blocks_[size_t(e->n_layer_)];
    float* own = e->hn_ + e->hc_dim_;
    e->draft_input_q4(&token, e->pos_ + i, i == 0 ? e->hn_ : own, 1, false);
    e->block_attend(e->pos_ + i, 1);
    e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
    e->moe_router(L, 1);
    e->moe_shared(L, e->n_layer_, 1);
    e->moe_left_ = false;
    if (!e->moe_card(L, e->n_layer_, 1, false, -1, 0, false)) {
        if (e->moe(L, e->n_layer_, 1)) e->moe_add(1);
    }
    if (e->moe_left_) {
        e->moe_left_ = false;
        q4_moe_combine_gr_write(e->r_, e->fo_, e->sg_, e->d_, e->d_wts_, nullptr, nullptr, e->gr_inj_ffn_, nullptr, 0, e->n_embd_, e->n_used_, e->hc_, 1, e->st_);
    } else {
        q4_gr_write(e->r_, e->fo_, e->gr_inj_ffn_, e->n_embd_, e->hc_, 1, e->st_);
    }
    copy2(e->r_, own, e->hc_dim_, nullptr, nullptr, 0, e->st_);
    e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
    Dev head = e->output_;
    head.n_out = e->draft_rows();
    e->lin(head, e->xn_, e->logits_, 1, e->xq_);
    e->finish_logits(e->logits_, 1);
}
int register_seams() {
    const struct { const char* s; const char* n; void* r; void** o; } seams[] = {
        {"_ZN6strata4poly5Qwen410draft_stepEii", "grouped-moe.musa-q4-draft-step", herd::raw(&musa_q4_draft_step), reinterpret_cast<void**>(&original_q4_draft_step)},
    };
    return 1;
}
#endif
""",
    }


def test_adversarial_mutation_self_checks(real_files: dict[str, str]) -> None:
    try:
        check_source_contracts(real_files)
        good_files = dict(real_files)
        mode = "live GREEN tree"
    except AssertionError:
        good_files = _build_minimal_synthetic_green_fixture()
        check_source_contracts(good_files)
        mode = "synthetic GREEN fixture (real tree currently RED)"

    def _mutate_in_graph(src: str, fn_anchor: str, target_marker: str) -> str:
        blk = extract_brace_block(src, fn_anchor)
        g_pos = blk.find("sym_pp_exec_graph(")
        assert g_pos != -1, f"Missing sym_pp_exec_graph in {fn_anchor}"
        head, tail = blk[:g_pos], blk[g_pos:]
        m_stmt = re.search(
            r"(?:copy2|cudaMemcpyAsync)\s*\([^;]*e1->(?:r_[^;]*e1->hn_|hn_[^;]*e1->r_)[^;]*;",
            tail,
        )
        assert m_stmt, f"Could not locate e1->r_ -> e1->hn_ copy statement in {fn_anchor}"
        stmt = m_stmt.group(0)
        tail2 = tail[: m_stmt.start()] + tail[m_stmt.end() :]
        t_pos = tail2.find(target_marker)
        assert t_pos != -1, f"Missing {target_marker!r} in {fn_anchor} graph lambda"
        tail2 = tail2[:t_pos] + stmt + "\n        " + tail2[t_pos:]
        return src.replace(blk, head + tail2, 1)

    def _mutate_in_fn(src: str, fn_anchor: str, transform) -> str:
        blk = extract_brace_block(src, fn_anchor)
        blk2 = transform(blk)
        assert blk2 != blk, f"In-function mutation was a no-op for {fn_anchor}"
        return src.replace(blk, blk2, 1)

    def _mutate_wkey_drop_draft(src: str, fn_anchor: str) -> str:
        blk = extract_brace_block(src, fn_anchor)
        m_wk = re.search(r"if\s*\(\s*whole_ok\s*\)\s*\{", blk)
        assert m_wk
        wk = extract_brace_block(blk, "if (whole_ok)", max(0, m_wk.start() - 2))
        wk2 = wk.replace("e1->draft_", "false")
        assert wk2 != wk
        return src.replace(blk, blk.replace(wk, wk2, 1), 1)

    def _mutate_draft_step_fn(src: str, transform) -> str:
        m_reg = re.search(
            r'"_ZN6strata4poly5Qwen410draft_stepEii"\s*,\s*"[^"]+"\s*,\s*herd::raw\(\s*&\s*(\w+)\s*\)',
            strip_comments(src),
        )
        assert m_reg
        repl_fn = m_reg.group(1)
        m_def = re.search(rf"\bvoid\s+{re.escape(repl_fn)}\s*\(", src)
        assert m_def
        blk = extract_brace_block(src, m_def.group(0), m_def.start())
        blk2 = transform(blk)
        assert blk2 != blk
        return src.replace(blk, blk2, 1)

    mutations = [
        (
            "hn_copy_before_output_rows_stage1",
            lambda s: _mutate_in_graph(s, "bool sym_pp_launch_stage1(", "e1->output_rows("),
        ),
        (
            "hn_copy_before_flush_window_stage1",
            lambda s: _mutate_in_graph(s, "bool sym_pp_window_stage1(", "flush_pending_moe_combine()"),
        ),
        (
            "hn_copy_clobbers_slot0_no_dh_offset",
            lambda s: _mutate_in_fn(
                s,
                "bool sym_pp_window_stage1(",
                lambda b: re.sub(r"e1->hn_\s*\+\s*[A-Za-z0-9_()>-]+", "e1->hn_", b),
            ),
        ),
        (
            "missing_wkey_draft_isolation",
            lambda s: _mutate_wkey_drop_draft(s, "bool sym_pp_window_stage1("),
        ),
        (
            "missing_eval_draft_rows_call",
            lambda s: _mutate_in_fn(s, "void musa_sym_pp_eval(", lambda b: b.replace("e1->draft_rows(", "// dropped(")),
        ),
        (
            "eval_missing_pos_before_restore",
            lambda s: _mutate_in_fn(
                s,
                "void musa_sym_pp_eval(",
                lambda b: re.sub(r"e1->pos_\s*=\s*pos_before\b", "// dropped pos restore", b),
            ),
        ),
        (
            "eval_ahead_pos_read_after_stage1",
            lambda s: _mutate_in_fn(s, "void musa_sym_pp_eval(", lambda b: b.replace("e1->ahead_pos_", "(-1)")),
        ),
        (
            "allow_e0_draft_in_eval",
            lambda s: _mutate_in_fn(s, "void musa_sym_pp_eval(", lambda b: b.replace("e0->draft_", "false")),
        ),
        (
            "sym_pp_draft_defaults_off",
            lambda s: re.sub(
                r'(std::getenv\(\s*"HERD_MUSA_SYM_PP_DRAFT"\s*\)\s*;\s*return\s+)[^;]+;',
                r"\1(v && v[0] == '1');",
                s,
                count=1,
            ),
        ),
        (
            "missing_draft_step_seam_registration",
            lambda s: s.replace("_ZN6strata4poly5Qwen410draft_stepEii", "_ZN6strata4poly5Qwen4_REMOVED_Eii"),
        ),
        (
            "draft_step_skips_moe_left_combine",
            lambda s: _mutate_draft_step_fn(
                s,
                lambda b: b.replace("moe_left_", "dropped_flag_")
                .replace("q4_moe_combine_gr_write", "dropped_combine")
                .replace("layer_tail(", "dropped_tail("),
            ),
        ),
        (
            "draft_step_hardcodes_n_vocab",
            lambda s: _mutate_draft_step_fn(
                s,
                lambda b: re.sub(r"\.n_out\s*=\s*[^;]*draft_rows\s*\(\s*\)", ".n_out = e->n_vocab_", b),
            ),
        ),
        (
            "moe_card_blk40_d_slots_oob",
            lambda s: _mutate_in_fn(
                s,
                "bool moe_card(",
                lambda b: re.sub(
                    r"\b(?:musa_layer_slots|layer_slots_for|draft_slots)\b",
                    "raw_oob_slots",
                    b,
                )
                .replace("index >= e->n_layer_", "false")
                .replace("index == e->n_layer_", "false"),
            ),
        ),
        (
            "lin_raw_router_caps_at_hi_dropping_blk40",
            lambda s: _mutate_in_fn(
                s,
                "void lin_raw(",
                lambda b: re.sub(
                    r"il_hi\s*=\s*[^;]+;",
                    "il_hi = std::min<int>(int(q4->layers_.size()), q4->hi_);",
                    b,
                    count=1,
                ),
            ),
        ),
    ]

    for name, mutator in mutations:
        mut = dict(good_files)
        mut["seams.cpp"] = mutator(good_files["seams.cpp"])
        assert mut["seams.cpp"] != good_files["seams.cpp"], f"Mutation {name!r} was a no-op!"
        caught = False
        try:
            check_source_contracts(mut)
        except AssertionError:
            caught = True
        assert caught, f"ADVERSARIAL SELF-CHECK FAILED: mutation {name!r} slipped past check_source_contracts!"

    print(f"PASS: All {len(mutations)} adversarial negative mutations caught loudly ({mode})")


def test_batch_mtp_dual_gpu_contracts_and_state_machine() -> None:
    """Wave K (Black Magic 6): 2-stream concurrent native MTP (--batch-mtp) on 2x MTT S80."""
    seams = (GM_SRC / "seams.cpp").read_text(encoding="utf-8")
    seams_c = strip_comments(seams)
    bcd = (GM_SRC.parents[2] / "features" / "batch-copy-draft" / "src" / "seams.cpp").read_text(encoding="utf-8")
    bcd_c = strip_comments(bcd)

    # 1. Source contracts: batch-copy-draft enables steps_guesses() for dual-GPU MUSA --batch-mtp
    assert "musa_dual_batch_mtp_enabled" in bcd_c, "Missing musa_dual_batch_mtp_enabled in batch-copy-draft/seams.cpp"
    assert "HERD_MUSA_BATCH_MTP" in bcd_c and "HERD_MUSA_BATCH_MTP" in seams_c
    # 1b. MTP accuracy guard: blk.<n_layer> / nextn.* dense weights MUST stay IMMA U8 (not per-row U4!)
    assert "HERD_MUSA_DRAFT_DENSE_U8" in seams_c and "is_draft_block" in seams_c, (
        "MTP accuracy guard missing: blk.40 / nextn.* dense weights must stay U8 to preserve 85-97% acceptance!"
    )
    # 2. Source contracts: grouped-moe hooks draft_many, step(4-arg), keep_step (NOT steps_guesses -> no double hook!)
    for sym, fn in [
        ("_ZN6strata4poly6Engine4stepEPKiS3_iS3_", "musa_sym_pp_step4"),
        ("_ZN6strata4poly6Engine10draft_manyEPKiS3_iPi", "musa_sym_pp_draft_many"),
        ("_ZN6strata4poly6Engine9keep_stepEPKi", "musa_sym_pp_keep_step"),
    ]:
        assert sym in seams_c and fn in seams_c, f"Missing Black Magic 6 seam {fn} ({sym})"
    assert "_ZNK6strata4poly6Engine13steps_guessesEv" not in seams_c, (
        "grouped-moe must NOT duplicate-hook Engine::steps_guesses (already hooked by batch-copy-draft)!"
    )
    # 3. Verify step4 uses per-seq step_snap_ (zero extra cudaMalloc) & dual slots (i & 1)
    st4 = strip_comments(extract_brace_block(seams, "void musa_sym_pp_step4("))
    assert "step_snap_" in st4 and "i & 1" in st4 and "sym_pp_window_stage0(" in st4 and "sym_pp_window_stage1(" in st4
    ks = strip_comments(extract_brace_block(seams, "void musa_sym_pp_keep_step("))
    assert "on_keep_truncate(" in ks and "e1->draft_rows(" in ks and "ent.snap0" in ks and "ent.snap1" in ks

    # 4. Combinatorial 2-stream state machine: all 4 (keep0, keep1) in {1,2}^2 + mixed unguessed slot
    for seq_plan in [
        [(2, 2), (2, 2)],  # both guessed, both accepted
        [(2, 1), (2, 2)],  # slot 0 rejected -> rewind GDN state0, slot 1 accepted
        [(2, 2), (2, 1)],  # slot 0 accepted, slot 1 rejected
        [(2, 1), (2, 1)],  # both rejected -> both rewind independently via step_snap_[seq]
        [(2, 2), (1, 1)],  # mixed: slot 0 guessed, slot 1 unguessed
    ]:
        pos0 = {1: 10, 2: 20}
        pos1 = {1: 10, 2: 20}
        state0 = {1: "S0_10", 2: "S0_20"}
        state1 = {1: "S1_10", 2: "S1_20"}
        snap0 = {}
        snap1 = {}
        hn1 = {1: ["H0_10", None, None], 2: ["H0_20", None, None]}
        ahead = {1: (10, 101), 2: (20, 201)}
        # Step4: simulate dual-slot Tik-Tok window execution
        entries = []
        row_off = 0
        for idx, (wlen, _kept) in enumerate(seq_plan):
            seq = idx + 1
            toks = [seq * 100 + 1, seq * 100 + 2]
            if wlen == 2:
                snap0[seq] = f"S0_{pos0[seq] + 1}"
                snap1[seq] = f"S1_{pos1[seq] + 1}"
            state0[seq] = f"S0_{pos0[seq] + wlen}"
            state1[seq] = f"S1_{pos1[seq] + wlen}"
            for j in range(wlen):
                hn1[seq][1 + j] = f"H_{seq}_{pos1[seq] + j}"
            entries.append((seq, wlen, row_off, toks))
            row_off += wlen
        # Keep_step: commit or rewind each slot independently
        for (seq, wlen, _off, toks), (_w, k) in zip(entries, seq_plan):
            if k < wlen:
                state0[seq] = snap0[seq]
                state1[seq] = snap1[seq]
            first = 1 if (ahead[seq][0] == pos1[seq] and toks[0] == ahead[seq][1]) else 0
            assert first == 1, "ahead hit must skip redundant first-token draft KV write"
            hn1[seq][0] = hn1[seq][k]
            pos0[seq] += k
            pos1[seq] += k
            assert state0[seq] == f"S0_{pos0[seq]}"
            assert state1[seq] == f"S1_{pos1[seq]}"
            assert hn1[seq][0] == f"H_{seq}_{pos1[seq] - 1}"
    print("PASS: Wave K Black Magic 6 (2-Stream Concurrent Native MTP --batch-mtp) contracts & state machine!")


def main() -> int:
    files = {
        "seams.cpp": (GM_SRC / "seams.cpp").read_text(encoding="utf-8"),
    }
    test_combinatorial_mtp_state_machine()
    test_falsifying_counterexamples()
    test_adversarial_mutation_self_checks(files)
    check_source_contracts(files)
    test_batch_mtp_dual_gpu_contracts_and_state_machine()
    print("PASS: Wave K Slice 5+6 (2x MTT S80 Single+2-Stream Native Qwen4 blk.40 MTP) ALL CHECKS GREEN!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
