#!/usr/bin/env python3
"""Wave L5 Adversarial TDD RED QA Suite: Single-Stream Native MTP `fast_picks`.

Tests the Wave L5 single-stream native MTP `fast_picks` optimization in
`features/grouped-moe/src/seams.cpp` (zero new GPU kernels; reuses existing
`imma_u3_lmhead_argmax` + `8B * t` `Likeliest` D2H in `sym_pp_gpu1_tail_logits`).

Ordered Requirements (N = 10):
  R1  Symbol hooks in `register_seams()` (under `#if defined(__MUSA_BUILD__)`):
      MUST hook global strong `_ZN6strata4poly11most_likelyEPKfi`, `serve` path
      `Session::generate<serve>`, AND `once` CLI path (either `Session::generate<once>`
      with its ABI-correct 24B `OnToken` + empty `OnProgress` signature, OR `once()`
      directly). MUST NOT hook inline/weak `Engine::guesses_at_once()`.
  R2  Env toggle `HERD_MUSA_MTP_FAST_PICKS`: defaults ON (unset / non-'0');
      setting `=0` cleanly disables `fast_picks` and falls back to full logits D2H.
  R3  Complete safety guard matrix (`greedy && !follow && !reads_logits`):
      greedy matches upstream `Sampler::greedy`: `temperature <= 0.f` AND
      `(penalty_last_n == 0 || (penalty_repeat == 1.f && penalty_freq == 0.f &&
      penalty_present == 0.f))` (specifically catching `penalty_last_n == -1`!).
      Non-zero `top_k/top_p/min_p` at `temperature <= 0` MUST remain eligible.
  R4  Window/engine capability guards in `musa_sym_pp_window`:
      requires active session permission + `HERD_MUSA_MTP_FAST_PICKS` ON +
      `d_picks_ && h_picks_` non-null + bounded `t` (`t <= 4` or `t <= 8` and
      `t <= wlogits_rows_`) + U3 `lm_head` argmax availability.
      CRITICAL: on `stage0`/`stage1` failure fallback to `original_sym_window`,
      ONLY upstream `orig_eval_picks` may restore `e0/e1->eval_picks_ = true`,
      NEVER synthetic `fast_picks`!
  R5  RAII scope guard (`~Guard()`) in `Session::generate` / `once` hooks managing
      `thread_local` state: guarantees cleanup on normal return, early return
      (`cancel`/`prefill_only`), C++ exception unwind, back-to-back request
      transitions (greedy -> sampled/follow/top-probs), and nested/re-entrant calls.
  R6  `musa_sym_pp_window` fused path: passes `picks = true` to `sym_pp_window_stage1`
      -> `imma_u3_lmhead_argmax` + `t * sizeof(Likeliest)` (`8B * t`) D2H, and
      publishes the valid window ticket ONLY after GPU1 synchronization succeeds.
  R7  `most_likely(const float* p, int n)` exact pointer & stride validation:
      O(1) returns `h_picks_[row_idx].token` iff `thread_local` ticket is active,
      `p != nullptr`, `n == vocab` (exact!), `p` is within `[base, base + rows * vocab)`,
      offset from `base` is an exact multiple of `vocab` (remainder == 0), and
      `0 <= row_idx < valid_rows` (strict `<`).
  R8  Fail-closed delegation to `original_most_likely(p, n)` on any non-matching
      pointer (`nullptr`, `p < base`, unaligned `base + 1`, off-by-one `row == rows`,
      `n != vocab`, `n <= 0`, `draft` / `pen_` / external buffer, inactive/other thread).
  R9  Stale-ticket invalidation: invalidate previous window ticket at entry to
      `musa_sym_pp_window` (BEFORE any early return / fallback `original_sym_window`),
      on `stage0`/`stage1` fallback, on non-fast-picks `eval`/`keep`, and on RAII exit.
  R10 `#if defined(__MUSA_BUILD__)` build isolation (no non-MUSA leaks) and zero
      edits to `third_party/upstream/`.

Run:
    PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_l5_mtp_fast_picks_test.py
    PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_l5_mtp_fast_picks_test.py --self-check-only
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

# Exact verified mangled symbols from upstream strata-poly ELF
SYM_MOST_LIKELY = "_ZN6strata4poly11most_likelyEPKfi"
SYM_GEN_SERVE = (
    "_ZN12_GLOBAL__N_17Session8generateIZNS_L5serveERS0_EUliE1_ZNS_L5serveES2_EUllldbE_E"
    "ENS0_6ResultERKSt6vectorIiSaIiEERKNS_8PicturesEillRKNS_8SamplingERKSt6atomicIbET_T0_"
    "PKSt8functionIFblEEb"
)
SYM_GEN_ONCE = (
    "_ZN12_GLOBAL__N_17Session8generateIZNS_L4onceERS0_RKSt6vectorIiSaIiEERKNS_8PicturesE"
    "ixRKNS_8SamplingEiEUliE_ZNS_L4onceES2_S7_SA_ixSD_iEUllldbE_EENS0_6ResultES7_SA_illSD_"
    "RKSt6atomicIbET_T0_PKSt8functionIFblEEb"
)
SYM_ONCE_FN = (
    "_ZN12_GLOBAL__N_1L4onceERNS_7SessionERKSt6vectorIiSaIiEERKNS_8PicturesEixRKNS_8SamplingEi"
)
SYM_FORBIDDEN_GUESSES_AT_ONCE = "_ZNK6strata4poly6Engine15guesses_at_onceEv"


# =============================================================================
# Part 1: Upstream Binary Symbol Ground-Truth Check (when local build exists)
# =============================================================================

def verify_upstream_elf_symbols() -> str:
    bins = sorted(REPO_ROOT.glob("build/*/upstream/strata-poly"))
    if not bins:
        return "SKIP (no local build/*/upstream/strata-poly)"
    binary = bins[0]
    proc = subprocess.run(["nm", str(binary)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return f"SKIP (nm failed rc={proc.returncode})"
    syms: dict[str, set[str]] = {}
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            syms.setdefault(parts[2], set()).add(parts[1])
    assert "T" in syms.get(SYM_MOST_LIKELY, set()), (
        f"Upstream ELF missing strong global T {SYM_MOST_LIKELY}"
    )
    assert "t" in syms.get(SYM_GEN_SERVE, set()), f"Upstream ELF missing {SYM_GEN_SERVE}"
    assert "t" in syms.get(SYM_GEN_ONCE, set()), f"Upstream ELF missing {SYM_GEN_ONCE}"
    assert "t" in syms.get(SYM_ONCE_FN, set()), f"Upstream ELF missing {SYM_ONCE_FN}"
    assert "W" in syms.get(SYM_FORBIDDEN_GUESSES_AT_ONCE, set()), (
        f"Expected weak inline {SYM_FORBIDDEN_GUESSES_AT_ONCE} in ELF"
    )
    return f"PASS ({binary.relative_to(REPO_ROOT)}: 4 target symbols + 1 forbidden weak symbol verified)"


# =============================================================================
# Part 2: Constrained Combinatorial Testing (CCT) Oracle & State Machine
# =============================================================================

LIKELIEST_BYTES = 8  # struct Likeliest { int32_t token; float prob; };
POISON_LOGIT = float("nan")
POISON_TOKEN = -999999


@dataclass(frozen=True)
class SamplingCfg:
    temperature: float = 0.0
    top_p: float = 1.0
    min_p: float = 0.0
    top_k: int = 20
    penalty_last_n: int = 0
    penalty_repeat: float = 1.0
    penalty_freq: float = 0.0
    penalty_present: float = 0.0


def upstream_penalizes(s: SamplingCfg) -> bool:
    """Exact match to third_party/upstream/engine/src/poly/main.cpp:170-173."""
    return s.penalty_last_n != 0 and (
        s.penalty_repeat != 1.0 or s.penalty_freq != 0.0 or s.penalty_present != 0.0
    )


def upstream_sampler_greedy(s: SamplingCfg) -> bool:
    """Exact match to third_party/upstream/engine/src/poly/main.cpp:116."""
    return (s.temperature <= 0.0) and (not upstream_penalizes(s))


def upstream_most_likely(logits: list[float], n: int) -> int:
    """Exact match to engine.cpp:11321 (lowest id of largest finite score; 0 if empty/all-NaN)."""
    if n <= 0:
        return 0
    best_val = None
    for i in range(n):
        v = logits[i]
        if math.isnan(v):
            continue
        if best_val is None or v > best_val:
            best_val = v
    if best_val is None:
        return 0
    for i in range(n):
        if logits[i] == best_val:
            return i
    return 0


def gpu_u3_argmax(row_logits: list[float]) -> tuple[int, float]:
    """Exact match to imma_u3_lmhead_argmax tie-breaking: strict > or (== and idx < best)."""
    tok = upstream_most_likely(row_logits, len(row_logits))
    top = row_logits[tok] if row_logits else 0.0
    denom = sum(math.exp(v - top) for v in row_logits if not math.isnan(v))
    prob = (1.0 / denom) if denom > 0.0 else 0.0
    return tok, prob


class VirtualFloatArena:
    """Flat virtual float address space to catch UB, wraparound, unaligned & OOB pointers."""

    def __init__(self) -> None:
        self._next_addr = 0x10000  # element units (1 unit = 4 bytes = 1 float)
        self._allocs: list[tuple[int, int, str, list[float]]] = []

    def alloc(self, n_floats: int, name: str, fill: float = 0.0) -> int:
        # Leave unmapped guard gap of 1024 floats between regions
        base = self._next_addr
        self._next_addr += n_floats + 1024
        buf = [fill] * n_floats
        self._allocs.append((base, n_floats, name, buf))
        return base

    def write_slice(self, addr: int, vals: list[float]) -> None:
        for base, length, _, buf in self._allocs:
            if base <= addr and addr + len(vals) <= base + length:
                off = addr - base
                buf[off : off + len(vals)] = vals
                return
        raise AssertionError(f"Out-of-bounds write_slice at addr={addr} len={len(vals)}")

    def read_slice(self, addr: int, n: int) -> list[float]:
        if addr == 0:
            raise AssertionError("Null pointer dereference in read_slice")
        if n <= 0:
            return []
        for base, length, _, buf in self._allocs:
            if base <= addr and addr + n <= base + length:
                off = addr - base
                return list(buf[off : off + n])
        raise AssertionError(f"Out-of-bounds/unmapped read_slice at addr={addr} n={n}")


@dataclass
class FastPicksTicket:
    active: bool = False
    base_addr: int = 0
    vocab: int = 0
    valid_rows: int = 0
    h_picks: list[tuple[int, float]] | None = None


@dataclass(frozen=True)
class OutcomeSig:
    """Compact observable outcome signature for table-driven CCT verification."""

    used_fast_picks: bool
    d2h_bytes: int
    delegated_orig: bool
    returned_token: int
    post_ticket_valid: bool
    post_scope_active: bool
    poison_detected: bool


class FastPicksSimulator:
    """Faithful behavioral oracle of Wave L5 `fast_picks` with thread_local isolation."""

    def __init__(self, vocab: int = 64, max_wrows: int = 8, max_fast_t: int = 4) -> None:
        self.vocab = vocab
        self.max_wrows = max_wrows
        self.max_fast_t = max_fast_t
        self.arena = VirtualFloatArena()
        self.h_wlogits_addr = self.arena.alloc(max_wrows * vocab, "h_wlogits", POISON_LOGIT)
        self.h_logits_addr = self.arena.alloc(vocab, "h_logits", POISON_LOGIT)
        self.draft_buf_addr = self.arena.alloc(vocab, "draft_logits", 0.0)
        self.pen_buf_addr = self.arena.alloc(vocab, "sampler_pen", 0.0)
        self.ext_buf_addr = self.arena.alloc(vocab, "external_buf", 0.0)
        self.h_picks: list[tuple[int, float]] | None = [(POISON_TOKEN, 0.0)] * max_wrows
        self.d_picks_valid = True
        self.u3_lmhead_avail = True
        self.eval_picks_e0 = False
        self.eval_picks_e1 = False
        self.env_fast_picks: str | None = None  # None -> default ON
        self._tls = threading.local()
        self.last_d2h_bytes = 0
        self.last_used_fast_picks = False
        self.orig_most_likely_calls = 0
        self.fast_most_likely_hits = 0
        self.original_window_saw_eval_picks: bool | None = None

    def _scope_allowed(self) -> bool:
        return getattr(self._tls, "allowed", False)

    def _set_scope_allowed(self, v: bool) -> None:
        self._tls.allowed = v

    def _ticket(self) -> FastPicksTicket:
        t = getattr(self._tls, "ticket", None)
        if t is None:
            t = FastPicksTicket()
            self._tls.ticket = t
        return t

    def invalidate_ticket(self) -> None:
        self._tls.ticket = FastPicksTicket()

    def env_enabled(self) -> bool:
        return not (self.env_fast_picks is not None and self.env_fast_picks.startswith("0"))

    class _GenerateScopeGuard:
        def __init__(self, sim: FastPicksSimulator, allow: bool) -> None:
            self.sim = sim
            self.prev_allowed = sim._scope_allowed()
            self.sim.invalidate_ticket()
            self.sim._set_scope_allowed(allow)

        def __enter__(self) -> FastPicksSimulator._GenerateScopeGuard:
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            self.sim.invalidate_ticket()
            self.sim._set_scope_allowed(self.prev_allowed)
            return False  # never swallow exceptions

    def enter_generate(
        self,
        sampling: SamplingCfg,
        *,
        follow: bool = False,
        reads_logits: bool = False,
        path: str = "serve",
    ) -> FastPicksSimulator._GenerateScopeGuard:
        assert path in ("serve", "once")
        allow = (
            self.env_enabled()
            and upstream_sampler_greedy(sampling)
            and (not follow)
            and (not reads_logits)
        )
        return self._GenerateScopeGuard(self, allow)

    def _original_sym_window(self, true_rows: list[list[float]]) -> None:
        """Models upstream Engine::window fallback."""
        self.original_window_saw_eval_picks = self.eval_picks_e0 or self.eval_picks_e1
        orig_picks = self.eval_picks_e0 or self.eval_picks_e1
        self.eval_picks_e0 = False
        self.eval_picks_e1 = False
        t = len(true_rows)
        if orig_picks and self.d_picks_valid and self.h_picks is not None:
            for r in range(t):
                self.h_picks[r] = gpu_u3_argmax(true_rows[r])
            self.last_d2h_bytes = t * LIKELIEST_BYTES
        else:
            for r in range(t):
                self.arena.write_slice(self.h_wlogits_addr + r * self.vocab, true_rows[r])
            self.last_d2h_bytes = t * self.vocab * 4

    def musa_sym_pp_window(
        self,
        true_rows: list[list[float]],
        *,
        t_override: int | None = None,
        stage0_ok: bool = True,
        stage1_ok: bool = True,
        has_image: bool = False,
    ) -> None:
        # R9: ALWAYS invalidate stale ticket at entry BEFORE any early return or fallback!
        self.invalidate_ticket()
        self.last_used_fast_picks = False
        self.original_window_saw_eval_picks = None

        t = len(true_rows) if t_override is None else t_override
        if t < 2 or t > self.max_wrows or has_image:
            if 1 <= t <= min(self.max_wrows, len(true_rows)):
                self._original_sym_window(true_rows[:t])
            else:
                self.last_d2h_bytes = 0
            return

        orig_picks = self.eval_picks_e0 or self.eval_picks_e1
        self.eval_picks_e0 = False
        self.eval_picks_e1 = False

        can_fast = (
            (not orig_picks)
            and self.env_enabled()
            and self._scope_allowed()
            and (1 <= t <= self.max_fast_t)
            and (t <= self.max_wrows)
            and self.d_picks_valid
            and (self.h_picks is not None)
            and self.u3_lmhead_avail
        )
        picks = (orig_picks and self.d_picks_valid and self.h_picks is not None) or can_fast

        if not stage0_ok or not stage1_ok:
            # R4 CRITICAL: restore eval_picks_ ONLY for upstream orig_picks, NEVER synthetic fast_picks!
            if orig_picks:
                self.eval_picks_e0 = True
                self.eval_picks_e1 = True
            self.invalidate_ticket()
            self._original_sym_window(true_rows[:t])
            return

        if picks:
            assert self.h_picks is not None
            # Poison h_wlogits_ to PROVE fast_picks never reads or relies on host logits!
            for r in range(t):
                self.arena.write_slice(
                    self.h_wlogits_addr + r * self.vocab, [POISON_LOGIT] * self.vocab
                )
                self.h_picks[r] = gpu_u3_argmax(true_rows[r])
            self.last_d2h_bytes = t * LIKELIEST_BYTES
            if can_fast:
                self.last_used_fast_picks = True
                self._tls.ticket = FastPicksTicket(
                    active=True,
                    base_addr=self.h_wlogits_addr,
                    vocab=self.vocab,
                    valid_rows=t,
                    h_picks=self.h_picks,
                )
        else:
            for r in range(t):
                self.arena.write_slice(self.h_wlogits_addr + r * self.vocab, true_rows[r])
            self.last_d2h_bytes = t * self.vocab * 4

    def musa_sym_pp_eval(self, row_logits: list[float]) -> None:
        self.invalidate_ticket()
        self.arena.write_slice(self.h_logits_addr, row_logits)
        self.last_d2h_bytes = self.vocab * 4

    def musa_sym_pp_keep(self) -> None:
        self.invalidate_ticket()

    def hook_most_likely(self, ptr_addr: int, n: int) -> tuple[int, bool]:
        """Returns (token, delegated_to_orig)."""
        tk = self._ticket()
        if (
            tk.active
            and ptr_addr != 0
            and tk.h_picks is not None
            and tk.vocab > 0
            and n == tk.vocab
            and ptr_addr >= tk.base_addr
        ):
            diff = ptr_addr - tk.base_addr
            if diff % tk.vocab == 0:
                row = diff // tk.vocab
                if 0 <= row < tk.valid_rows:
                    self.fast_most_likely_hits += 1
                    return tk.h_picks[row][0], False

        self.orig_most_likely_calls += 1
        if ptr_addr == 0 or n <= 0:
            return 0, True
        vals = self.arena.read_slice(ptr_addr, n)
        return upstream_most_likely(vals, n), True


def make_logits_row(vocab: int, winner: int, rng: random.Random, tie_with: int | None = None) -> list[float]:
    row = [rng.uniform(-4.0, 2.0) for _ in range(vocab)]
    peak = 7.5
    row[winner] = peak
    if tie_with is not None:
        row[tie_with] = peak
    return row


def run_cct_guard_matrix() -> int:
    """Table 1: Constrained Combinatorial Testing across the 2^N safety guard space."""
    rng = random.Random(20261210)
    V = 32
    # Each row: (name, SamplingCfg, follow, reads_logits, env, u3, dp, hp, t, path, expect_fast)
    cases: list[tuple[str, SamplingCfg, bool, bool, str | None, bool, bool, bool, int, str, bool]] = [
        # Error-prone & boundary cases FIRST
        ("greedy_serve_default_env_t2", SamplingCfg(0.0, 0.95, 0.05, 40, 0, 1.0, 0.0, 0.0), False, False, None, True, True, True, 2, "serve", True),
        ("greedy_once_default_env_t2", SamplingCfg(0.0, 0.95, 0.05, 40, 0, 1.0, 0.0, 0.0), False, False, None, True, True, True, 2, "once", True),
        ("greedy_env_1_t4_upper_bound", SamplingCfg(0.0), False, False, "1", True, True, True, 4, "serve", True),
        ("greedy_env_empty_defaults_on", SamplingCfg(0.0), False, False, "", True, True, True, 3, "once", True),
        ("greedy_neg_zero_temp", SamplingCfg(-0.0), False, False, None, True, True, True, 2, "serve", True),
        ("greedy_neg_temp", SamplingCfg(-1.0), False, False, None, True, True, True, 2, "serve", True),
        ("greedy_pen_last_n_zero_ignores_coeffs", SamplingCfg(0.0, 1.0, 0.0, 0, 0, 1.4, 0.3, 0.2), False, False, None, True, True, True, 2, "serve", True),
        ("greedy_pen_last_n_64_trivial_coeffs", SamplingCfg(0.0, 1.0, 0.0, 0, 64, 1.0, 0.0, 0.0), False, False, None, True, True, True, 2, "serve", True),
        # Single-factor fail-closed checks (every guard must independently block fast_picks)
        ("fail_temp_tiny_positive", SamplingCfg(1e-6), False, False, None, True, True, True, 2, "serve", False),
        ("fail_temp_0p7", SamplingCfg(0.7), False, False, None, True, True, True, 2, "serve", False),
        ("fail_temp_nan", SamplingCfg(float("nan")), False, False, None, True, True, True, 2, "serve", False),
        ("fail_penalty_repeat_pos_n", SamplingCfg(0.0, 1.0, 0.0, 0, 64, 1.1, 0.0, 0.0), False, False, None, True, True, True, 2, "serve", False),
        ("fail_penalty_repeat_neg1_all_history", SamplingCfg(0.0, 1.0, 0.0, 0, -1, 1.1, 0.0, 0.0), False, False, None, True, True, True, 2, "serve", False),
        ("fail_penalty_freq_neg1", SamplingCfg(0.0, 1.0, 0.0, 0, -1, 1.0, 0.05, 0.0), False, False, None, True, True, True, 2, "once", False),
        ("fail_penalty_present_pos_n", SamplingCfg(0.0, 1.0, 0.0, 0, 32, 1.0, 0.0, 0.05), False, False, None, True, True, True, 2, "once", False),
        ("fail_follow_true_serve", SamplingCfg(0.0), True, False, None, True, True, True, 2, "serve", False),
        ("fail_follow_true_once", SamplingCfg(0.0), True, False, None, True, True, True, 2, "once", False),
        ("fail_reads_logits_top_probs_once", SamplingCfg(0.0), False, True, None, True, True, True, 2, "once", False),
        ("fail_reads_logits_serve", SamplingCfg(0.0), False, True, None, True, True, True, 2, "serve", False),
        ("fail_env_disabled_0", SamplingCfg(0.0), False, False, "0", True, True, True, 2, "serve", False),
        ("fail_u3_unavailable", SamplingCfg(0.0), False, False, None, False, True, True, 2, "serve", False),
        ("fail_d_picks_null", SamplingCfg(0.0), False, False, None, True, False, True, 2, "serve", False),
        ("fail_h_picks_null", SamplingCfg(0.0), False, False, None, True, True, False, 2, "serve", False),
        ("fail_t_gt_4_cap", SamplingCfg(0.0), False, False, None, True, True, True, 5, "serve", False),
        ("fail_t_eq_1_degenerate", SamplingCfg(0.0), False, False, None, True, True, True, 1, "serve", False),
        ("fail_t_eq_0_degenerate", SamplingCfg(0.0), False, False, None, True, True, True, 0, "serve", False),
        ("fail_t_eq_9_over_wrows", SamplingCfg(0.0), False, False, None, True, True, True, 9, "serve", False),
        # Multi-factor adversarial combinations
        ("fail_combo_follow_and_reads_logits", SamplingCfg(0.0), True, True, "1", True, True, True, 2, "once", False),
        ("fail_combo_env0_and_non_u3", SamplingCfg(0.0), False, False, "0", False, True, True, 2, "serve", False),
    ]

    for (name, scfg, follow, reads_logits, env, u3, dp, hp, t, path, expect_fast) in cases:
        sim = FastPicksSimulator(vocab=V, max_wrows=8, max_fast_t=4)
        sim.env_fast_picks = env
        sim.u3_lmhead_avail = u3
        sim.d_picks_valid = dp
        sim.h_picks = [(POISON_TOKEN, 0.0)] * 8 if hp else None

        n_gen = max(t, 1)
        winners = [rng.randrange(V) for _ in range(n_gen)]
        true_rows = [make_logits_row(V, w, rng) for w in winners]

        with sim.enter_generate(scfg, follow=follow, reads_logits=reads_logits, path=path):
            sim.musa_sym_pp_window(true_rows, t_override=t)
            if 1 <= t <= sim.max_wrows:
                tok0, delegated0 = sim.hook_most_likely(sim.h_wlogits_addr, V)
                if reads_logits:
                    # Caller inspects full logits via picked_from (--top-probs): MUST NOT be poisoned!
                    got_logits = sim.arena.read_slice(sim.h_wlogits_addr, V)
                    assert not any(math.isnan(x) for x in got_logits), f"{name}: poisoned logits under reads_logits!"
                poison_leaked = (tok0 == POISON_TOKEN)
                expected_d2h = (t * LIKELIEST_BYTES) if expect_fast else (t * V * 4)
                sig = OutcomeSig(
                    used_fast_picks=sim.last_used_fast_picks,
                    d2h_bytes=sim.last_d2h_bytes,
                    delegated_orig=delegated0,
                    returned_token=tok0,
                    post_ticket_valid=sim._ticket().active,
                    post_scope_active=sim._scope_allowed(),
                    poison_detected=poison_leaked,
                )
                expected_sig = OutcomeSig(
                    used_fast_picks=expect_fast,
                    d2h_bytes=expected_d2h,
                    delegated_orig=(not expect_fast),
                    returned_token=winners[0],
                    post_ticket_valid=expect_fast,
                    post_scope_active=(
                        sim.env_enabled() and upstream_sampler_greedy(scfg) and not follow and not reads_logits
                    ),
                    poison_detected=False,
                )
                assert sig == expected_sig, f"CCT guard case {name} mismatch:\n  got={sig}\n  exp={expected_sig}"
            else:
                assert not sim.last_used_fast_picks, f"{name}: degenerate t={t} must not activate fast_picks"
                assert not sim._ticket().active, f"{name}: degenerate t={t} must not publish ticket"

        # Post-generate RAII invariant: scope & ticket MUST be spotless after exit
        assert not sim._scope_allowed(), f"{name}: scope leaked after generate exit"
        assert not sim._ticket().active, f"{name}: ticket leaked after generate exit"

    return len(cases)


def run_cct_pointer_matrix() -> int:
    """Table 2: `most_likely(p, n)` exact pointer, alignment, bounds, n==vocab, and tie-breaking."""
    rng = random.Random(20261211)
    V = 32
    T = 3
    sim = FastPicksSimulator(vocab=V, max_wrows=8, max_fast_t=4)

    # Row 0 has a tie between token 5 and token 19 (MUST pick lower id 5!)
    # Row 1 has all-negative logits with winner 31
    # Row 2 has winner 0
    row0 = make_logits_row(V, winner=5, rng=rng, tie_with=19)
    row1 = [-10.0 - 0.1 * i for i in range(V)]
    row1[31] = -0.25
    row2 = make_logits_row(V, winner=0, rng=rng)
    true_rows = [row0, row1, row2]

    # Populate distinct non-poison data in non-window buffers + OOB row T to verify exact fallback
    draft_row = make_logits_row(V, winner=11, rng=rng)
    pen_row = make_logits_row(V, winner=13, rng=rng)
    ext_row = make_logits_row(V, winner=17, rng=rng)
    hlogits_row = make_logits_row(V, winner=23, rng=rng)
    oob_row3 = make_logits_row(V, winner=29, rng=rng)
    sim.arena.write_slice(sim.draft_buf_addr, draft_row)
    sim.arena.write_slice(sim.pen_buf_addr, pen_row)
    sim.arena.write_slice(sim.ext_buf_addr, ext_row)
    sim.arena.write_slice(sim.h_logits_addr, hlogits_row)
    sim.arena.write_slice(sim.h_wlogits_addr + T * V, oob_row3)
    # Also place clean row at row T+1 and partial slice for unaligned tests
    sim.arena.write_slice(sim.h_wlogits_addr + (T + 1) * V, make_logits_row(V, winner=7, rng=rng))

    with sim.enter_generate(SamplingCfg(0.0), path="serve"):
        sim.musa_sym_pp_window(true_rows)
        assert sim.last_used_fast_picks and sim._ticket().active

        # Unaligned slice inside h_wlogits_ beyond poisoned rows: put known finite values at base+T*V+1
        # and also verify base+1 (unaligned inside row 0) delegates to original_most_likely (never returns h_picks_[0]!)
        sim.arena.write_slice(sim.h_wlogits_addr + 1, [1.0] * (V - 1) + [9.0])  # row0+1..row1+0 -> max at idx V-1
        # Wait: keep row0[0] poisoned so only exact row0 hit avoids it!
        sim.arena.write_slice(sim.h_wlogits_addr, [POISON_LOGIT])

        # Build pointer table: (case_name, ptr_addr, n, expect_delegated, expect_tok)
        ptr_cases: list[tuple[str, int, int, bool, int]] = [
            ("exact_row0_tie_lowest_id", sim.h_wlogits_addr + 0 * V, V, False, 5),
            ("exact_row1_all_negative", sim.h_wlogits_addr + 1 * V, V, False, 31),
            ("exact_row2_last_valid", sim.h_wlogits_addr + 2 * V, V, False, 0),
            ("unaligned_plus_1_must_delegate", sim.h_wlogits_addr + 1, V, True, V - 1),
            ("unaligned_row3_plus_3_must_delegate", sim.h_wlogits_addr + T * V + 3, V, True, 29 - 3),
            ("oob_row_eq_valid_rows_off_by_one", sim.h_wlogits_addr + T * V, V, True, 29),
            ("oob_row_t_plus_1", sim.h_wlogits_addr + (T + 1) * V, V, True, 7),
            ("wrong_n_vocab_minus_1", sim.h_wlogits_addr + 1, V - 1, True, 0),
            ("wrong_n_zero", sim.h_wlogits_addr, 0, True, 0),
            ("wrong_n_negative", sim.h_wlogits_addr, -1, True, 0),
            ("nullptr", 0, V, True, 0),
            ("draft_buf_outside_window", sim.draft_buf_addr, V, True, 11),
            ("pen_buf_outside_window", sim.pen_buf_addr, V, True, 13),
            ("ext_buf_outside_window", sim.ext_buf_addr, V, True, 17),
            ("h_logits_buf_outside_window", sim.h_logits_addr, V, True, 23),
        ]
        # Separate check for exact base_addr with n = V - 1 (write finite row at row 2's prefix? No, test with dedicated finite buffer)
        for cname, ptr, n, exp_del, exp_tok in ptr_cases:
            tok, delegated = sim.hook_most_likely(ptr, n)
            assert (delegated, tok) == (exp_del, exp_tok), (
                f"Pointer case {cname} failed: got=(delegated={delegated}, tok={tok}) "
                f"exp=(delegated={exp_del}, tok={exp_tok})"
            )

        # Explicitly check p == base_addr with n == V - 1 and n == V + 1 (must NOT hit ticket!)
        finite_row0 = make_logits_row(V, winner=2, rng=rng)
        sim.arena.write_slice(sim.h_wlogits_addr, finite_row0)
        tok_n_minus_1, del_n_minus_1 = sim.hook_most_likely(sim.h_wlogits_addr, V - 1)
        assert del_n_minus_1 and tok_n_minus_1 == 2, (
            f"p==base with n==V-1 MUST delegate! got=({del_n_minus_1}, {tok_n_minus_1})"
        )
        # Note: ticket is still valid for exact n == V and returns h_picks_[0] == 5 (not 2!)
        tok_exact_again, del_exact_again = sim.hook_most_likely(sim.h_wlogits_addr, V)
        assert (not del_exact_again) and tok_exact_again == 5

        # Negative offset: allocate a buffer strictly BELOW h_wlogits_addr in a fresh arena
        sim2 = FastPicksSimulator(vocab=V, max_wrows=4, max_fast_t=4)
        below_addr = sim2.arena.alloc(V, "below_buf", 0.0)
        # Move h_wlogits_addr above below_addr by reallocating
        sim2.h_wlogits_addr = sim2.arena.alloc(4 * V, "h_wlogits_high", POISON_LOGIT)
        assert below_addr < sim2.h_wlogits_addr
        sim2.arena.write_slice(below_addr, make_logits_row(V, winner=14, rng=rng))
        with sim2.enter_generate(SamplingCfg(0.0), path="once"):
            sim2.musa_sym_pp_window([make_logits_row(V, 3, rng), make_logits_row(V, 4, rng)])
            tok_neg, del_neg = sim2.hook_most_likely(below_addr, V)
            assert del_neg and tok_neg == 14, f"p < base wraparound bug! got=({del_neg}, {tok_neg})"

    return len(ptr_cases) + 2


def run_cct_lifecycle_counterexamples() -> int:
    """Table 3: 10 lifecycle, fallback, stale-ticket, RAII exception, reentrancy & TLS counterexamples."""
    rng = random.Random(20261212)
    V = 32
    completed = 0

    # 1. Exception unwind RAII
    sim = FastPicksSimulator(vocab=V)
    try:
        with sim.enter_generate(SamplingCfg(0.0), path="serve"):
            sim.musa_sym_pp_window([make_logits_row(V, 6, rng), make_logits_row(V, 7, rng)])
            assert sim._ticket().active and sim._scope_allowed()
            raise RuntimeError("simulated CUDA/cancel exception mid-generate")
    except RuntimeError:
        pass
    assert not sim._scope_allowed() and not sim._ticket().active, "RAII failed on exception unwind!"
    sim.arena.write_slice(sim.h_wlogits_addr, make_logits_row(V, 21, rng))
    tok, deleg = sim.hook_most_likely(sim.h_wlogits_addr, V)
    assert deleg and tok == 21
    completed += 1

    # 2. Early return (cancel / prefill_only)
    with sim.enter_generate(SamplingCfg(0.0), path="once"):
        pass  # exits immediately without ever calling window()
    assert not sim._scope_allowed() and not sim._ticket().active
    completed += 1

    # 3. Back-to-back requests: greedy -> sampled (temp > 0)
    with sim.enter_generate(SamplingCfg(0.0), path="serve"):
        sim.musa_sym_pp_window([make_logits_row(V, 1, rng), make_logits_row(V, 2, rng)])
        assert sim.last_used_fast_picks
    with sim.enter_generate(SamplingCfg(0.8), path="serve"):
        sim.musa_sym_pp_window([make_logits_row(V, 19, rng), make_logits_row(V, 20, rng)])
        assert not sim.last_used_fast_picks
        assert sim.last_d2h_bytes == 2 * V * 4
        tok, deleg = sim.hook_most_likely(sim.h_wlogits_addr, V)
        assert deleg and tok == 19
    completed += 1

    # 4. Back-to-back requests: greedy -> --top-probs (reads_logits=True)
    with sim.enter_generate(SamplingCfg(0.0), path="once"):
        sim.musa_sym_pp_window([make_logits_row(V, 3, rng), make_logits_row(V, 4, rng)])
    with sim.enter_generate(SamplingCfg(0.0), reads_logits=True, path="once"):
        sim.musa_sym_pp_window([make_logits_row(V, 25, rng), make_logits_row(V, 26, rng)])
        assert not sim.last_used_fast_picks
        raw = sim.arena.read_slice(sim.h_wlogits_addr, V)
        assert not any(math.isnan(x) for x in raw) and upstream_most_likely(raw, V) == 25
    completed += 1

    # 5. ZOMBIE TOKEN KILLER: Round 1 fast_picks leaves h_picks_=[10,11];
    #    Round 2 falls back to original_sym_window (e.g. image_at) writing true logits [27,28]
    #    while h_picks_ STILL holds stale [10,11]!
    with sim.enter_generate(SamplingCfg(0.0), path="serve"):
        sim.musa_sym_pp_window([make_logits_row(V, 10, rng), make_logits_row(V, 11, rng)])
        assert sim.hook_most_likely(sim.h_wlogits_addr, V) == (10, False)
        sim.musa_sym_pp_window([make_logits_row(V, 27, rng), make_logits_row(V, 28, rng)], has_image=True)
        assert not sim._ticket().active, "Stale ticket survived fallback window!"
        assert sim.hook_most_likely(sim.h_wlogits_addr, V) == (27, True), "Zombie token returned!"
        assert sim.hook_most_likely(sim.h_wlogits_addr + V, V) == (28, True)
    completed += 1

    # 6. CRITICAL TRAP: stage0/stage1 failure MUST NOT restore synthetic fast_picks into eval_picks_!
    #    Case 6a: upstream card_picks=False (eval_picks=False), synthetic fast_picks=True, stage1 fails.
    with sim.enter_generate(SamplingCfg(0.0), path="serve"):
        sim.eval_picks_e0 = False
        sim.eval_picks_e1 = False
        sim.musa_sym_pp_window(
            [make_logits_row(V, 15, rng), make_logits_row(V, 16, rng)], stage1_ok=False
        )
        assert sim.original_window_saw_eval_picks is False, (
            "BUG: synthetic fast_picks leaked into eval_picks_ on stage1 fallback!"
        )
        assert not sim._ticket().active
        assert sim.last_d2h_bytes == 2 * V * 4
        assert sim.hook_most_likely(sim.h_wlogits_addr, V) == (15, True)
    #    Case 6b: upstream DID set eval_picks_=True (card_picks=True), stage0 fails -> MUST restore!
    with sim.enter_generate(SamplingCfg(0.0), path="serve"):
        sim.eval_picks_e0 = True
        sim.eval_picks_e1 = False
        sim.musa_sym_pp_window(
            [make_logits_row(V, 12, rng), make_logits_row(V, 13, rng)], stage0_ok=False
        )
        assert sim.original_window_saw_eval_picks is True, (
            "Upstream orig_eval_picks MUST still be preserved on stage0 fallback!"
        )
        assert sim.h_picks is not None and sim.h_picks[0][0] == 12
    completed += 1

    # 7. Stale ticket invalidated by subsequent eval() and keep()
    with sim.enter_generate(SamplingCfg(0.0), path="serve"):
        sim.musa_sym_pp_window([make_logits_row(V, 8, rng), make_logits_row(V, 9, rng)])
        assert sim._ticket().active
        sim.musa_sym_pp_eval(make_logits_row(V, 30, rng))
        assert not sim._ticket().active
        sim.musa_sym_pp_window([make_logits_row(V, 8, rng), make_logits_row(V, 9, rng)])
        assert sim._ticket().active
        sim.musa_sym_pp_keep()
        assert not sim._ticket().active
    completed += 1

    # 8. Nested / re-entrant generate: outer greedy -> inner sampled -> outer restored cleanly
    with sim.enter_generate(SamplingCfg(0.0), path="serve"):
        sim.musa_sym_pp_window([make_logits_row(V, 4, rng), make_logits_row(V, 5, rng)])
        assert sim._scope_allowed() and sim._ticket().active
        with sim.enter_generate(SamplingCfg(0.9), path="once"):
            assert not sim._scope_allowed() and not sim._ticket().active
            sim.musa_sym_pp_window([make_logits_row(V, 22, rng), make_logits_row(V, 23, rng)])
            assert not sim.last_used_fast_picks
        assert sim._scope_allowed(), "Outer greedy scope must be restored after inner exit"
        assert not sim._ticket().active, "Inner exit must not leave stale ticket"
    assert not sim._scope_allowed()
    completed += 1

    # 9. Multi-thread `thread_local` isolation
    sim_mt = FastPicksSimulator(vocab=V)
    barrier_ready = threading.Event()
    barrier_done = threading.Event()
    other_thread_res: list[tuple[int, bool]] = []

    def worker() -> None:
        barrier_ready.wait(timeout=5.0)
        # Worker thread has NO fast_picks scope/ticket; reading a clean buffer must delegate
        sim_mt.arena.write_slice(sim_mt.ext_buf_addr, make_logits_row(V, 18, random.Random(99)))
        other_thread_res.append(sim_mt.hook_most_likely(sim_mt.ext_buf_addr, V))
        # Even if worker checks h_wlogits_addr directly, it MUST NOT hit main thread's TLS ticket!
        other_thread_res.append((int(sim_mt._ticket().active), sim_mt._scope_allowed()))
        barrier_done.set()

    th = threading.Thread(target=worker)
    th.start()
    with sim_mt.enter_generate(SamplingCfg(0.0), path="serve"):
        sim_mt.musa_sym_pp_window([make_logits_row(V, 2, rng), make_logits_row(V, 3, rng)])
        assert sim_mt._ticket().active
        barrier_ready.set()
        assert barrier_done.wait(timeout=5.0)
    th.join(timeout=5.0)
    assert other_thread_res == [(18, True), (0, False)], f"TLS leaked across threads: {other_thread_res}"
    completed += 1

    # 10. Full 20-round single-stream native MTP decode parity (fast_picks ON vs OFF)
    V_big = 128
    sim_on = FastPicksSimulator(vocab=V_big, max_wrows=8, max_fast_t=4)
    sim_off = FastPicksSimulator(vocab=V_big, max_wrows=8, max_fast_t=4)
    sim_off.env_fast_picks = "0"

    out_on: list[int] = []
    out_off: list[int] = []
    bytes_on = 0
    bytes_off = 0
    rng_seq = random.Random(777)

    with sim_on.enter_generate(SamplingCfg(0.0), path="once"), sim_off.enter_generate(SamplingCfg(0.0), path="once"):
        for step in range(20):
            t = [1, 2, 2, 3, 4, 2, 5, 2, 3, 2][step % 10]
            rows = [make_logits_row(V_big, rng_seq.randrange(V_big), rng_seq) for _ in range(t)]
            st1_ok = (step != 7)  # inject 1 stage1 failure fallback
            img = (step == 13)    # inject 1 image fallback
            if t == 1:
                sim_on.musa_sym_pp_eval(rows[0])
                sim_off.musa_sym_pp_eval(rows[0])
                bytes_on += sim_on.last_d2h_bytes
                bytes_off += sim_off.last_d2h_bytes
                tok_a, _ = sim_on.hook_most_likely(sim_on.h_logits_addr, V_big)
                tok_b, _ = sim_off.hook_most_likely(sim_off.h_logits_addr, V_big)
                out_on.append(tok_a)
                out_off.append(tok_b)
            else:
                sim_on.musa_sym_pp_window(rows, stage1_ok=st1_ok, has_image=img)
                sim_off.musa_sym_pp_window(rows, stage1_ok=st1_ok, has_image=img)
                bytes_on += sim_on.last_d2h_bytes
                bytes_off += sim_off.last_d2h_bytes
                for r in range(t):
                    tok_a, _ = sim_on.hook_most_likely(sim_on.h_wlogits_addr + r * V_big, V_big)
                    tok_b, _ = sim_off.hook_most_likely(sim_off.h_wlogits_addr + r * V_big, V_big)
                    out_on.append(tok_a)
                    out_off.append(tok_b)
                sim_on.musa_sym_pp_keep()
                sim_off.musa_sym_pp_keep()

    assert out_on == out_off, f"Multi-round MTP parity mismatch: {out_on} != {out_off}"
    assert bytes_on < bytes_off, f"Expected D2H reduction: on={bytes_on}, off={bytes_off}"
    assert sim_on.fast_most_likely_hits >= 30 and sim_off.fast_most_likely_hits == 0
    completed += 1

    return completed


# =============================================================================
# Part 3: AST-lite C++ Source Contract Auditor (Zero Cross-Function Bleed)
# =============================================================================

def strip_comments_preserve_lines(src: str) -> str:
    """Strip // and /* */ comments while preserving string literals and line count."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == '"' or c == "'":
            quote = c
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
                if ch == quote:
                    break
        elif c == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif c == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n and not (src[i] == "*" and i + 1 < n and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i < n:
                out.append("  ")
                i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def compute_musa_guard_mask(clean_src: str) -> list[bool]:
    """Per-line boolean: True iff line lies inside an active `#if defined(__MUSA_BUILD__)` block."""
    lines = clean_src.splitlines()
    stack: list[tuple[bool, bool]] = []  # (is_musa_cond, active_branch_is_musa)
    mask: list[bool] = []
    for line in lines:
        s = line.strip()
        if s.startswith("#"):
            m_if = re.match(r"#\s*(if|ifdef|ifndef)\b(.*)", s)
            m_elif = re.match(r"#\s*elif\b(.*)", s)
            m_else = re.match(r"#\s*else\b", s)
            m_endif = re.match(r"#\s*endif\b", s)
            if m_if:
                kw, expr = m_if.group(1), m_if.group(2)
                is_musa_pos = (
                    (kw == "ifdef" and "__MUSA_BUILD__" in expr)
                    or (
                        kw == "if"
                        and "defined(__MUSA_BUILD__)" in expr.replace(" ", "")
                        and "!defined(__MUSA_BUILD__)" not in expr.replace(" ", "")
                    )
                )
                stack.append((is_musa_pos, is_musa_pos))
            elif m_elif and stack:
                expr = m_elif.group(1)
                is_musa_pos = (
                    "defined(__MUSA_BUILD__)" in expr.replace(" ", "")
                    and "!defined(__MUSA_BUILD__)" not in expr.replace(" ", "")
                )
                stack[-1] = (is_musa_pos, is_musa_pos)
            elif m_else and stack:
                was_musa, _ = stack[-1]
                stack[-1] = (was_musa, False)
            elif m_endif and stack:
                stack.pop()
        mask.append(any(active for _, active in stack))
    return mask


def line_of_offset(text: str, pos: int) -> int:
    return text.count("\n", 0, pos)


def extract_braced_block(text: str, open_brace_pos: int) -> tuple[str, int]:
    """Given index of `{`, returns (block_including_braces, end_pos_exclusive)."""
    assert text[open_brace_pos] == "{"
    depth = 0
    i = open_brace_pos
    n = len(text)
    in_str: str | None = None
    while i < n:
        ch = text[i]
        if in_str is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch in ('"', "'"):
                in_str = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[open_brace_pos : i + 1], i + 1
        i += 1
    raise ValueError(f"Unclosed brace at offset {open_brace_pos}")


def find_function_body(clean_src: str, func_name: str) -> tuple[str, int, int] | None:
    """Find definition body `{...}` of `func_name(...)` (skipping calls/declarations)."""
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(clean_src):
        # Scan matching ')'
        i = m.end() - 1
        depth = 0
        n = len(clean_src)
        while i < n:
            if clean_src[i] == "(":
                depth += 1
            elif clean_src[i] == ")":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        # Allow optional qualifiers (`const`, `noexcept`, trailing return) before `{`
        rest = clean_src[i : i + 120]
        m_brace = re.match(r"[\s\w:&*<>,\-\(\)]*?\{", rest)
        if not m_brace:
            continue
        # Reject if there's a ';' or '=' before '{' (call or assignment or declaration)
        prefix = rest[: m_brace.end() - 1]
        if ";" in prefix or "=" in prefix:
            continue
        # Reject if immediately preceded by '.', '->', '::' call context like `foo.bar(`
        before = clean_src[max(0, m.start() - 30) : m.start()].rstrip()
        if before.endswith((".", "->", "return", "(", ",", "&&", "||", "!", "?")):
            continue
        brace_pos = i + m_brace.end() - 1
        body, end_pos = extract_braced_block(clean_src, brace_pos)
        return body, m.start(), end_pos
    return None


def find_enclosing_function(clean_src: str, needle_pos: int) -> tuple[str, str, int, int] | None:
    """Find the innermost top-level / namespace-level function body enclosing `needle_pos`."""
    # Walk backwards to find candidate function headers whose brace block encloses needle_pos
    best: tuple[str, str, int, int] | None = None
    pat = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
    for m in pat.finditer(clean_src, 0, needle_pos):
        fname = m.group(1)
        if fname in ("if", "for", "while", "switch", "catch", "sizeof", "alignof", "decltype", "static_assert"):
            continue
        i = m.end() - 1
        depth = 0
        n = len(clean_src)
        while i < n:
            if clean_src[i] == "(":
                depth += 1
            elif clean_src[i] == ")":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        rest = clean_src[i : i + 120]
        m_brace = re.match(r"[\s\w:&*<>,\-\(\)]*?\{", rest)
        if not m_brace:
            continue
        prefix = rest[: m_brace.end() - 1]
        if ";" in prefix or "=" in prefix:
            continue
        before = clean_src[max(0, m.start() - 25) : m.start()].rstrip()
        if before.endswith((".", "->", "return", "(", ",", "&&", "||", "!", "?")):
            continue
        brace_pos = i + m_brace.end() - 1
        if brace_pos > needle_pos:
            continue
        try:
            body, end_pos = extract_braced_block(clean_src, brace_pos)
        except ValueError:
            continue
        if brace_pos < needle_pos < end_pos:
            if best is None or (end_pos - brace_pos) < (best[3] - best[2]):
                best = (fname, body, m.start(), end_pos)
    return best


@dataclass
class AuditFinding:
    req: str
    passed: bool
    detail: str


def audit_seams_source(src: str) -> list[AuditFinding]:
    """Run all S1..S9 static contract checks on a `seams.cpp` source string."""
    clean = strip_comments_preserve_lines(src)
    musa_mask = compute_musa_guard_mask(clean)
    findings: list[AuditFinding] = []

    def in_musa(pos: int) -> bool:
        ln = line_of_offset(clean, pos)
        return 0 <= ln < len(musa_mask) and musa_mask[ln]

    reg_res = find_function_body(clean, "register_seams")
    if reg_res is None:
        return [AuditFinding("S1", False, "register_seams() definition not found")]
    reg_body, reg_start, _ = reg_res

    # Build constexpr string constant table (`constexpr char kFoo[] = "...";`) so register_seams
    # entries referencing named symbol constants (e.g. opt_seams[] with kSymGenerateServeSymbol)
    # are resolved cleanly with zero false positives.
    str_consts: dict[str, str] = {}
    for cm in re.finditer(
        r"\b(?:static\s+)?(?:constexpr|const)\s+char\s+(?:const\s+)?(?:\*\s*)?([A-Za-z_]\w*)\s*(?:\[\s*\])?\s*=\s*((?:\"[^\"]*\"\s*)+);",
        clean,
    ):
        cname = cm.group(1)
        val = "".join(re.findall(r'"([^"]*)"', cm.group(2)))
        str_consts[cname] = val

    def find_reg_entry(symbol: str) -> tuple[str, int] | None:
        # Try direct string literal first, then any constexpr symbol name bound to `symbol`
        needles = [f'"{symbol}"'] + [k for k, v in str_consts.items() if v == symbol]
        for nd in needles:
            if nd.startswith('"'):
                idx = reg_body.find(nd)
            else:
                m_id = re.search(rf"\b{re.escape(nd)}\b", reg_body)
                idx = m_id.start() if m_id else -1
            if idx < 0:
                continue
            lbrace = reg_body.rfind("{", 0, idx)
            if lbrace < 0:
                continue
            try:
                entry, _ = extract_braced_block(reg_body, lbrace)
            except ValueError:
                continue
            if "herd::raw" in entry:
                return entry, reg_start + idx
        return None

    def extract_replacement_and_orig(entry: str) -> tuple[str | None, str | None]:
        m_rep = re.search(r"herd::raw\s*\(\s*&\s*([A-Za-z_]\w*)\s*\)", entry)
        tail = entry[m_rep.end() :] if m_rep else entry
        m_ori = re.search(r"reinterpret_cast\s*<\s*void\s*\*\*\s*>\s*\(\s*&\s*([A-Za-z_]\w*)\s*\)", tail)
        if not m_ori:
            m_ori = re.search(r"&\s*([A-Za-z_]\w*)\s*\)", tail)
        return (m_rep.group(1) if m_rep else None), (m_ori.group(1) if m_ori else None)

    # -------------------------------------------------------------------------
    # S1: Symbol hooks in register_seams + forbidden guesses_at_once + once ABI
    # -------------------------------------------------------------------------
    e_ml = find_reg_entry(SYM_MOST_LIKELY)
    e_serve = find_reg_entry(SYM_GEN_SERVE)
    e_once_gen = find_reg_entry(SYM_GEN_ONCE)
    e_once_fn = find_reg_entry(SYM_ONCE_FN)
    e_forbid = find_reg_entry(SYM_FORBIDDEN_GUESSES_AT_ONCE)

    s1_errs: list[str] = []
    if e_ml is None:
        s1_errs.append(f"missing {SYM_MOST_LIKELY} registration")
    elif not in_musa(e_ml[1]):
        s1_errs.append("most_likely registration outside #if defined(__MUSA_BUILD__)")
    if e_serve is None:
        s1_errs.append("missing Session::generate<serve> registration")
    elif not in_musa(e_serve[1]):
        s1_errs.append("Session::generate<serve> registration outside #if defined(__MUSA_BUILD__)")
    if e_once_gen is None and e_once_fn is None:
        s1_errs.append("missing `once` CLI path hook (neither Session::generate<once> nor once() registered)")
    else:
        once_entry = e_once_gen if e_once_gen is not None else e_once_fn
        assert once_entry is not None
        if not in_musa(once_entry[1]):
            s1_errs.append("`once` path registration outside #if defined(__MUSA_BUILD__)")
    if e_forbid is not None or SYM_FORBIDDEN_GUESSES_AT_ONCE in clean:
        s1_errs.append("FORBIDDEN hook/reference to Engine::guesses_at_once() detected")

    # ABI check if Session::generate<once> is hooked directly: MUST NOT reuse serve's function or `(void*, void*)` lambda pair!
    serve_fn_name = extract_replacement_and_orig(e_serve[0])[0] if e_serve else None
    once_fn_name = None
    once_is_direct_once_fn = False
    if e_once_gen is not None:
        once_fn_name = extract_replacement_and_orig(e_once_gen[0])[0]
        if once_fn_name and once_fn_name == serve_fn_name:
            s1_errs.append("ABI BUG: Session::generate<once> reuses serve wrapper function (24B OnToken stack mismatch -> SIGSEGV!)")
        elif once_fn_name:
            # Inspect the parameter list of once_fn_name
            m_sig = re.search(rf"\b{re.escape(once_fn_name)}\s*\(([^)]*)\)", clean)
            if m_sig:
                params = m_sig.group(1)
                # Serve's signature has two consecutive `void*` params for on_token, on_progress;
                # Once's OnToken is 24 bytes (3 pointers struct) and OnProgress is empty class!
                if re.search(r"std::atomic\s*<\s*bool\s*>\s*&[^,]*,\s*void\s*\*\s*\w*\s*,\s*void\s*\*", params):
                    s1_errs.append(
                        "ABI BUG: Session::generate<once> wrapper uses serve's `(void*, void*)` lambda params "
                        "(once OnToken is 24B by-value struct, not 8B void*!)"
                    )
    elif e_once_fn is not None:
        once_fn_name = extract_replacement_and_orig(e_once_fn[0])[0]
        once_is_direct_once_fn = True

    findings.append(AuditFinding("S1", not s1_errs, "; ".join(s1_errs) if s1_errs else "all hooks registered & ABI safe"))

    # -------------------------------------------------------------------------
    # S2: HERD_MUSA_MTP_FAST_PICKS env toggle (default ON, =0 disables)
    # -------------------------------------------------------------------------
    s2_errs: list[str] = []
    env_pos = clean.find('"HERD_MUSA_MTP_FAST_PICKS"')
    if env_pos < 0:
        s2_errs.append("missing HERD_MUSA_MTP_FAST_PICKS env toggle")
    else:
        if not in_musa(env_pos):
            s2_errs.append("HERD_MUSA_MTP_FAST_PICKS toggle outside #if defined(__MUSA_BUILD__)")
        enc = find_enclosing_function(clean, env_pos)
        if enc is None:
            s2_errs.append("HERD_MUSA_MTP_FAST_PICKS not inside a parseable function")
        else:
            _, env_body, _, _ = enc
            # Extract lambda or function body immediately containing the getenv call
            # Reject default-OFF patterns like `return v && v[0] == '1'` or `strcmp(v, "1") == 0`
            has_default_on = bool(
                re.search(r"!\s*\(\s*\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*==\s*'0'\s*\)", env_body)
                or re.search(r"if\s*\(\s*!\s*\w+\s*(?:\|\|\s*!\s*\*\s*\w+)?\s*\)\s*return\s+true\s*;", env_body)
                or re.search(r"return\s+!\s*\w+\s*\|\|\s*\w+\s*\[\s*0\s*\]\s*!=\s*'0'", env_body)
                or re.search(r"return\s+!\s*\(\s*\w+\s*&&\s*(?:std::)?strcmp\s*\(\s*\w+\s*,\s*\"0\"\s*\)\s*==\s*0\s*\)", env_body)
                or re.search(r"return\s+\(\s*!\s*\w+\s*\|\|\s*(?:std::)?strcmp\s*\(\s*\w+\s*,\s*\"0\"\s*\)\s*!=\s*0\s*\)", env_body)
            )
            has_default_off = bool(
                re.search(r"return\s+\w+\s*&&\s*\w+\s*\[\s*0\s*\]\s*==\s*'1'", env_body)
                or re.search(r"return\s+\w+\s*&&\s*(?:std::)?strcmp\s*\(\s*\w+\s*,\s*\"1\"\s*\)\s*==\s*0", env_body)
                or re.search(r"if\s*\(\s*!\s*\w+\s*\)\s*return\s+false\s*;", env_body)
            )
            if has_default_off or not has_default_on:
                s2_errs.append("HERD_MUSA_MTP_FAST_PICKS must default ON and disable only on '0'")
    findings.append(AuditFinding("S2", not s2_errs, "; ".join(s2_errs) if s2_errs else "env toggle defaults ON, =0 disables"))

    # Pre-scan RAII struct/class definitions inside MUSA section (needed by both S3 helper expansion & S4)
    raii_structs: dict[str, str] = {}
    for sm in re.finditer(r"\b(?:struct|class)\s+([A-Za-z_]\w*)\s*\{", clean):
        sname = sm.group(1)
        if not in_musa(sm.start()):
            continue
        try:
            sbody, _ = extract_braced_block(clean, sm.end() - 1)
        except ValueError:
            continue
        if re.search(rf"~\s*{re.escape(sname)}\s*\(\s*\)", sbody):
            raii_structs[sname] = sbody

    # Collect generate/once wrapper bodies + up to 3 hops of local helpers & referenced RAII struct bodies
    def collect_wrapper_text(fn_name: str | None) -> tuple[str, list[str]]:
        if not fn_name:
            return "", []
        res = find_function_body(clean, fn_name)
        if res is None:
            return "", []
        body, start_pos, _ = res
        errs = []
        if not in_musa(start_pos):
            errs.append(f"{fn_name}() outside #if defined(__MUSA_BUILD__)")
        combined = body
        seen_names: set[str] = {fn_name}
        frontier = [body]
        skip_kw = {"if", "for", "while", "switch", "return", "sizeof", "alignof", "reinterpret_cast", "static_cast", "const_cast", "decltype"}
        for _ in range(3):
            next_frontier: list[str] = []
            for chunk in frontier:
                # Expand referenced RAII struct bodies (e.g. guard constructors doing greedy/follow checks)
                for sname, sbody in raii_structs.items():
                    if sname not in seen_names and re.search(rf"\b{re.escape(sname)}\b", chunk):
                        seen_names.add(sname)
                        combined += "\n" + sbody
                        next_frontier.append(sbody)
                # Expand called local helper functions
                for call_m in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", chunk):
                    callee = call_m.group(1)
                    if callee in skip_kw or callee in seen_names:
                        continue
                    h_res = find_function_body(clean, callee)
                    if h_res and len(h_res[0]) < 3000:
                        seen_names.add(callee)
                        combined += "\n" + h_res[0]
                        next_frontier.append(h_res[0])
            if not next_frontier:
                break
            frontier = next_frontier
        return combined, errs

    serve_text, serve_m_errs = collect_wrapper_text(serve_fn_name)
    once_text, once_m_errs = collect_wrapper_text(once_fn_name)
    both_gen_text = serve_text + "\n" + once_text

    # -------------------------------------------------------------------------
    # S3: Complete safety guard matrix (greedy incl. all penalties !=0, !follow, !reads_logits)
    # -------------------------------------------------------------------------
    s3_errs: list[str] = []
    s3_errs.extend(serve_m_errs)
    s3_errs.extend(once_m_errs)
    if not serve_text:
        s3_errs.append("serve generate wrapper body not found")
    if not once_text:
        s3_errs.append("once wrapper body not found")

    if both_gen_text.strip():
        # Check greedy logic: temperature <= 0 + penalty_last_n + repeat/freq/present
        has_temp = bool(re.search(r"temperature\s*<=\s*0", both_gen_text))
        has_pen_n = "penalty_last_n" in both_gen_text
        has_pen_all = all(
            k in both_gen_text for k in ("penalty_repeat", "penalty_freq", "penalty_present")
        )
        # Catch classic lazy bug: `penalty_last_n > 0` instead of `penalty_last_n != 0` / `== 0`
        has_pen_gt_bug = bool(re.search(r"penalty_last_n\s*>\s*0", both_gen_text))
        if not has_temp:
            s3_errs.append("missing `temperature <= 0` greedy check in generate wrapper")
        if not (has_pen_n and has_pen_all):
            s3_errs.append("incomplete greedy check: must guard penalty_last_n, penalty_repeat, penalty_freq, penalty_present")
        if has_pen_gt_bug:
            s3_errs.append("BUG: `penalty_last_n > 0` misses negative `penalty_last_n == -1` (all-history penalty)!")

        # Check !follow and !reads_logits in generate wrappers (or top_probs for direct once())
        has_follow = bool(re.search(r"follow|0xc28", both_gen_text, re.IGNORECASE))
        has_reads_logits = bool(re.search(r"reads_logits|0xc38", both_gen_text, re.IGNORECASE))
        if not has_follow:
            s3_errs.append("missing `!follow` safety guard in generate wrapper")
        if not has_reads_logits:
            s3_errs.append("missing `!reads_logits` safety guard in generate wrapper")
        if once_is_direct_once_fn and once_text:
            if not re.search(r"top_probs|reads_logits|0xc38", once_text, re.IGNORECASE):
                s3_errs.append("once() wrapper must guard `top_probs > 0` / `reads_logits`")
            if not re.search(r"follow|0xc28", once_text, re.IGNORECASE):
                s3_errs.append("once() wrapper must guard `!follow`")

        # Must also check HERD_MUSA_MTP_FAST_PICKS env toggle (either in wrapper or window)
        if "HERD_MUSA_MTP_FAST_PICKS" not in both_gen_text and "fast_picks" not in both_gen_text.lower():
            s3_errs.append("generate wrapper does not reference fast_picks toggle/state")

    findings.append(AuditFinding("S3", not s3_errs, "; ".join(s3_errs) if s3_errs else "greedy + !follow + !reads_logits guards complete"))

    # -------------------------------------------------------------------------
    # S4: RAII scope guard (`~Guard()`) managing `thread_local` state
    # -------------------------------------------------------------------------
    s4_errs: list[str] = []

    # Check both serve and once wrappers instantiate a RAII guard struct
    used_raii: list[str] = []
    for sname in raii_structs:
        if re.search(rf"\b{re.escape(sname)}\b", both_gen_text):
            used_raii.append(sname)

    if not used_raii:
        s4_errs.append("generate/once wrappers MUST use a RAII scope guard struct with destructor `~Guard()` (exception safety)")
    else:
        # Verify both serve_text and once_text instantiate a RAII guard
        if serve_text and not any(re.search(rf"\b{re.escape(sn)}\b", serve_text) for sn in used_raii):
            s4_errs.append("serve generate wrapper missing RAII scope guard instantiation")
        if once_text and not any(re.search(rf"\b{re.escape(sn)}\b", once_text) for sn in used_raii):
            s4_errs.append("once wrapper missing RAII scope guard instantiation")
        # Verify destructor restores/clears permission AND NEVER resurrects a stale window ticket
        raii_bodies = "\n".join(raii_structs[sn] for sn in used_raii)
        if not re.search(r"=\s*(?:prev|old|saved|false|\{\}|nullptr)", raii_bodies):
            s4_errs.append("RAII destructor does not restore/clear state")
        for sn in used_raii:
            sb = raii_structs[sn]
            m_dtor = re.search(rf"~\s*{re.escape(sn)}\s*\(\s*\)[^{{]*\{{", sb)
            if m_dtor:
                dtor_body, _ = extract_braced_block(sb, m_dtor.end() - 1)
                # Expand 1-hop helper called in dtor (e.g. invalidate_ticket())
                dtor_exp = dtor_body
                for cm in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", dtor_body):
                    hr = find_function_body(clean, cm.group(1))
                    if hr and len(hr[0]) < 1200:
                        dtor_exp += "\n" + hr[0]
                # If struct stores a whole ctx snapshot (not just `bool`), assigning `ctx = prev;`
                # in dtor resurrects a stale window ticket on nested/re-entrant generate()!
                stores_whole_ctx = not re.search(r"\bbool\s+\w+\s*;", sb)
                clears_ticket_in_dtor = bool(
                    re.search(
                        r"=\s*\{\s*\}|\.(?:valid|active|valid_rows|rows|base\w*|picks\w*|ticket\w*)\s*=\s*(?:false|0|nullptr)",
                        dtor_exp,
                    )
                )
                if stores_whole_ctx and not clears_ticket_in_dtor:
                    s4_errs.append(
                        f"STALE-TICKET RESURRECTION BUG in ~{sn}(): restores entire saved ctx snapshot "
                        "without clearing window ticket fields (nested/re-entrant generate resurrects stale h_picks_!)"
                    )

    # Identify thread_local state variable(s) shared with the most_likely hook / RAII guards
    ml_fn_name_s4 = extract_replacement_and_orig(e_ml[0])[0] if e_ml else None
    ml_body_s4 = (find_function_body(clean, ml_fn_name_s4) or ("", 0, 0))[0] if ml_fn_name_s4 else ""
    all_tls_vars = re.findall(r"\bthread_local\b[^;]*\b([A-Za-z_]\w*)\s*(?:=|\{|;)", clean)
    shared_tls_vars = [
        v for v in all_tls_vars
        if v in ml_body_s4 and (v in both_gen_text or any(v in raii_structs[sn] for sn in used_raii))
    ]
    if not shared_tls_vars:
        s4_errs.append("fast_picks state/ticket MUST be `thread_local` (multi-thread isolation)")

    findings.append(AuditFinding("S4", not s4_errs, "; ".join(s4_errs) if s4_errs else f"RAII guard ({', '.join(used_raii)}) + thread_local ({', '.join(shared_tls_vars)}) verified"))

    # -------------------------------------------------------------------------
    # S5 & S6: musa_sym_pp_window entry invalidation, synthetic vs orig_eval_picks, capability guards
    # -------------------------------------------------------------------------
    win_res = find_function_body(clean, "musa_sym_pp_window")
    s5_errs: list[str] = []
    s6_errs: list[str] = []
    if win_res is None:
        s5_errs.append("musa_sym_pp_window() not found")
        s6_errs.append("musa_sym_pp_window() not found")
    else:
        win_body, _, _ = win_res
        # S5a: entry invalidation BEFORE first `original_sym_window(` call
        first_orig_call = win_body.find("original_sym_window(")
        pre_fallback = win_body[:first_orig_call] if first_orig_call >= 0 else win_body
        # Expand any 1-hop helper called in pre_fallback (e.g. `invalidate_mtp_fast_picks_ticket()`)
        pre_expanded = pre_fallback
        for cm in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", pre_fallback):
            cname = cm.group(1)
            if cname in ("if", "for", "while", "switch", "return"):
                continue
            h_res = find_function_body(clean, cname)
            if h_res and len(h_res[0]) < 1500:
                pre_expanded += "\n" + h_res[0]
        has_entry_inval = False
        for tv in shared_tls_vars:
            if re.search(
                rf"\b{re.escape(tv)}\s*(?:\.\w+\s*=\s*(?:false|0|nullptr)|=\s*\{{\s*\}})",
                pre_expanded,
            ):
                has_entry_inval = True
                break
        if not has_entry_inval:
            s5_errs.append("musa_sym_pp_window MUST invalidate stale fast_picks ticket BEFORE first early return / original_sym_window fallback")

        # S5b: stage0/stage1 failure MUST NOT restore synthetic fast_picks into eval_picks_!
        # Look for `if (picks) { e0->eval_picks_ = true; e1->eval_picks_ = true; }` where `picks` was combined with fast_picks!
        picks_decl = re.search(r"\bbool\s+picks\s*=\s*([^;]+);", win_body)
        if picks_decl:
            picks_rhs = picks_decl.group(1)
            combines_fast = bool(re.search(r"\|\|", picks_rhs) and re.search(r"fast|mtp|synth", picks_rhs, re.IGNORECASE))
            if combines_fast and re.search(r"if\s*\(\s*picks\s*\)\s*\{[^}]*eval_picks_\s*=\s*true", win_body):
                s5_errs.append(
                    "CRITICAL BUG: `if (picks) { e0->eval_picks_ = true; ... }` restores synthetic fast_picks "
                    "on stage0/stage1 fallback! Must restore ONLY upstream `orig_picks`/`caller_picks`."
                )

        # S6: musa_sym_pp_window capability guards & post-sync ticket publication
        # Check fast_picks eligibility inside musa_sym_pp_window (or helper it calls)
        win_expanded = win_body
        for call_m in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", win_body):
            callee = call_m.group(1)
            if callee in ("if", "for", "while", "switch", "return", "original_sym_window", "sym_pp_window_stage0", "sym_pp_window_stage1"):
                continue
            h_res = find_function_body(clean, callee)
            if h_res and len(h_res[0]) < 2000 and h_res[0] not in win_expanded:
                win_expanded += "\n" + h_res[0]

        has_fast_in_win = any(tv in win_expanded for tv in shared_tls_vars) or bool(
            re.search(r"fast_pick|mtp_pick|pick_ticket|pick_ctx|pick_state", win_expanded, re.IGNORECASE)
        )
        if not has_fast_in_win:
            s6_errs.append("musa_sym_pp_window does not wire fast_picks activation/publication")
        else:
            if "h_picks_" not in win_expanded or "d_picks_" not in win_expanded:
                s6_errs.append("musa_sym_pp_window fast_picks guard must check both d_picks_ and h_picks_ non-null")
            if not re.search(r"is_u3|imma_lookup_u4_dense|lmhead_fused_argmax", win_expanded):
                s6_errs.append("musa_sym_pp_window fast_picks guard must verify U3 lm_head argmax availability (is_u3)")
            if not re.search(r"\bt\s*<=\s*(?:4|8)\b|\bt\s*<\s*(?:5|9)\b", win_expanded):
                s6_errs.append("musa_sym_pp_window fast_picks guard missing explicit upper bound on `t`")
            # Ticket publication MUST occur AFTER GPU1 cudaStreamSynchronize!
            sync_pos = win_body.rfind("cudaStreamSynchronize")
            # Find where ticket is published (writing h_wlogits_ or h_picks_ or valid=true)
            pub_m = None
            for m in re.finditer(r"h_wlogits_|valid\s*=\s*true|active\s*=\s*true", win_body):
                pub_m = m
            if pub_m is None:
                s6_errs.append("musa_sym_pp_window missing ticket publication (h_wlogits_ / valid=true)")
            elif sync_pos >= 0 and pub_m.start() < sync_pos:
                # Check if there's a cudaStreamSynchronize(e1->st_) BEFORE publication
                e1_sync = re.search(r"cudaStreamSynchronize\s*\([^)]*e1->st_", win_body)
                if e1_sync is None or pub_m.start() < e1_sync.start():
                    s6_errs.append("ticket published BEFORE GPU1 cudaStreamSynchronize(e1->st_)!")

    findings.append(AuditFinding("S5", not s5_errs, "; ".join(s5_errs) if s5_errs else "window entry invalidation & fallback eval_picks isolation clean"))
    findings.append(AuditFinding("S6", not s6_errs, "; ".join(s6_errs) if s6_errs else "window capability guards & post-sync ticket publication verified"))

    # -------------------------------------------------------------------------
    # S7: most_likely hook exact pointer / stride / bounds / n == vocab / fallback
    # -------------------------------------------------------------------------
    s7_errs: list[str] = []
    if e_ml is None:
        s7_errs.append("most_likely hook not registered")
    else:
        ml_fn, ml_orig = extract_replacement_and_orig(e_ml[0])
        if not ml_fn or not ml_orig:
            s7_errs.append("cannot parse most_likely replacement/original symbols in register_seams")
        else:
            ml_res = find_function_body(clean, ml_fn)
            if ml_res is None:
                s7_errs.append(f"most_likely replacement function `{ml_fn}` definition not found")
            else:
                ml_body, ml_start, _ = ml_res
                if not in_musa(ml_start):
                    s7_errs.append(f"`{ml_fn}` outside #if defined(__MUSA_BUILD__)")
                # 1. Null / lower-bound guard AND UB-free uintptr_t address arithmetic (no cross-object pointer subtraction UB!)
                has_uintptr = bool(re.search(r"\buintptr_t\b", ml_body))
                has_raw_ptr_sub_ub = bool(
                    re.search(r"\bptrdiff_t\b", ml_body)
                    or (not has_uintptr and re.search(r"\b(?:logits|p)\s*-\s*[\w.->]+", ml_body))
                )
                if has_raw_ptr_sub_ub or not has_uintptr:
                    s7_errs.append(
                        "UB BUG: most_likely hook must compare addresses via `uintptr_t` byte offset "
                        "(raw `const float*` pointer subtraction across distinct allocations like `Sampler::pen_` is C++ UB "
                        "and discards sub-float byte misalignment!)"
                    )
                has_null_or_ge = bool(re.search(r">=\s*\w+", ml_body)) and bool(
                    re.search(r"\b\w+\s*!=\s*nullptr\b|!\s*\w+|\b\w+\s*&&", ml_body)
                )
                if not has_null_or_ge:
                    s7_errs.append("most_likely hook missing null-pointer / lower-bound (`pa >= ba`) guard")
                # 2. Exact `n == vocab` check
                if not re.search(r"\bn\s*==\s*[A-Za-z_][\w.->]*|[A-Za-z_][\w.->]*\s*==\s*n\b|\bn\s*!=\s*[A-Za-z_][\w.->]*", ml_body):
                    s7_errs.append("most_likely hook missing exact `n == vocab` check")
                # 3. Exact stride modulo (`% ... == 0`) check
                if not re.search(r"%\s*[\w.->\s*()]+==\s*0|%\s*[\w.->\s*()]+!=\s*0", ml_body):
                    s7_errs.append("most_likely hook missing exact stride divisibility (`% stride == 0`) check")
                # 4. Strict upper bound `< valid_rows` (reject off-by-one `<=`)
                if re.search(r"\b(?:row|idx|row_idx|r)\s*<=\s*[A-Za-z_][\w.->]*(?:row|cnt|t|n|len)", ml_body, re.IGNORECASE):
                    s7_errs.append("OFF-BY-ONE BUG: most_likely hook uses `row <= valid_rows` instead of strict `<`!")
                if not re.search(r"<\s*[A-Za-z_][\w.->]*|(?:\w+)\s*>=\s*[A-Za-z_][\w.->]*", ml_body):
                    s7_errs.append("most_likely hook missing strict row upper-bound check")
                # 5. Returns `.token` from picks array
                if ".token" not in ml_body:
                    s7_errs.append("most_likely hook must return `h_picks_[row].token`")
                # 6. Delegates to original_most_likely on miss
                if f"{ml_orig}(" not in ml_body:
                    s7_errs.append(f"most_likely hook must delegate misses to `{ml_orig}(p, n)`")
    findings.append(AuditFinding("S7", not s7_errs, "; ".join(s7_errs) if s7_errs else "most_likely pointer/stride/bounds/n==vocab/fallback verified"))

    # -------------------------------------------------------------------------
    # S8: Zero new GPU kernels & tail helper keeps 8B*t D2H
    # -------------------------------------------------------------------------
    s8_errs: list[str] = []
    tail_res = find_function_body(clean, "sym_pp_gpu1_tail_logits")
    if tail_res is None:
        s8_errs.append("sym_pp_gpu1_tail_logits() not found")
    else:
        tail_body = tail_res[0]
        if "imma_u3_lmhead_argmax(" not in tail_body:
            s8_errs.append("sym_pp_gpu1_tail_logits missing imma_u3_lmhead_argmax reuse")
        if "sizeof(*e1->h_picks_)" not in tail_body and "sizeof(Likeliest)" not in tail_body:
            s8_errs.append("sym_pp_gpu1_tail_logits missing `n * sizeof(Likeliest)` D2H")
    if "__global__" in clean:
        s8_errs.append("Wave L5 fast_picks must add ZERO new __global__ GPU kernels in seams.cpp")
    findings.append(AuditFinding("S8", not s8_errs, "; ".join(s8_errs) if s8_errs else "zero new GPU kernels; reuses imma_u3_lmhead_argmax + 8B*t D2H"))

    return findings


# =============================================================================
# Part 4: Meta-QA Self-Check (2 Golden Styles = 0 FP; 16 Mutations = 0 FN)
# =============================================================================

_GOLDEN_STYLE_A = f"""
#if defined(__MUSA_BUILD__)
namespace {{
struct SymFastPicksCtx {{
    bool allowed = false;
    bool valid = false;
    const float* base_wlogits = nullptr;
    const Likeliest* h_picks = nullptr;
    int vocab = 0;
    int valid_rows = 0;
}};
thread_local SymFastPicksCtx g_mtp_fast_picks{{}};

inline void invalidate_mtp_fast_picks_ticket() noexcept {{
    g_mtp_fast_picks.valid = false;
    g_mtp_fast_picks.base_wlogits = nullptr;
    g_mtp_fast_picks.h_picks = nullptr;
    g_mtp_fast_picks.vocab = 0;
    g_mtp_fast_picks.valid_rows = 0;
}}

bool musa_mtp_fast_picks_enabled() noexcept {{
    static const bool on = [] {{
        const char* v = std::getenv("HERD_MUSA_MTP_FAST_PICKS");
        return !(v && v[0] == '0');
    }}();
    return on;
}}

struct FastPicksSamplingLayout {{
    float temperature, top_p, min_p;
    int top_k, penalty_last_n;
    float penalty_repeat, penalty_freq, penalty_present;
    unsigned long long seed;
}};

inline bool sym_sampling_greedy(const FastPicksSamplingLayout& s) noexcept {{
    return s.temperature <= 0.f &&
           (s.penalty_last_n == 0 ||
            (s.penalty_repeat == 1.f && s.penalty_freq == 0.f && s.penalty_present == 0.f));
}}

inline bool session_allows_fast_picks(const void* session, const FastPicksSamplingLayout& s) noexcept {{
    if (!musa_mtp_fast_picks_enabled() || !session || !sym_sampling_greedy(s)) return false;
    const auto* raw = static_cast<const uint8_t*>(session);
    const void* follow = nullptr;
    bool reads_logits = false;
    std::memcpy(&follow, raw + 0xc28, sizeof(follow));
    std::memcpy(&reads_logits, raw + 0xc38, sizeof(reads_logits));
    return follow == nullptr && !reads_logits;
}}

struct MtpFastPicksScopeGuard {{
    bool prev_allowed;
    explicit MtpFastPicksScopeGuard(bool allow) noexcept : prev_allowed(g_mtp_fast_picks.allowed) {{
        invalidate_mtp_fast_picks_ticket();
        g_mtp_fast_picks.allowed = allow;
    }}
    ~MtpFastPicksScopeGuard() noexcept {{
        invalidate_mtp_fast_picks_ticket();
        g_mtp_fast_picks.allowed = prev_allowed;
    }}
}};

int (*original_most_likely)(const float*, int) = nullptr;
int musa_fast_picks_most_likely(const float* p, int n) {{
    const auto& ctx = g_mtp_fast_picks;
    if (ctx.valid && p != nullptr && ctx.base_wlogits != nullptr && ctx.h_picks != nullptr &&
        ctx.vocab > 0 && n == ctx.vocab) {{
        const uintptr_t pa = reinterpret_cast<uintptr_t>(p);
        const uintptr_t ba = reinterpret_cast<uintptr_t>(ctx.base_wlogits);
        const size_t stride = size_t(ctx.vocab) * sizeof(float);
        if (pa >= ba) {{
            const uintptr_t diff = pa - ba;
            if ((diff % stride) == 0) {{
                const int row = int(diff / stride);
                if (row >= 0 && row < ctx.valid_rows) {{
                    return ctx.h_picks[row].token;
                }}
            }}
        }}
    }}
    return original_most_likely(p, n);
}}

struct GenResult {{ int64_t a, b, c, d, e, f; double g, h; const char* i; }};
using ServeGenFn = GenResult (*)(void*, const void*, const void*, int32_t, int64_t, int64_t,
                                 const FastPicksSamplingLayout&, const std::atomic<bool>&,
                                 void*, void*, const void*, bool);
ServeGenFn original_serve_generate = nullptr;
GenResult musa_serve_generate(void* sess, const void* ids, const void* pics, int32_t pad,
                              int64_t turn_at, int64_t max_new, const FastPicksSamplingLayout& s,
                              const std::atomic<bool>& stop, void* on_tok, void* on_prog,
                              const void* between, bool prefill_only) {{
    MtpFastPicksScopeGuard guard(session_allows_fast_picks(sess, s));
    return original_serve_generate(sess, ids, pics, pad, turn_at, max_new, s, stop, on_tok, on_prog, between, prefill_only);
}}

using OnceFn = int (*)(void*, const void*, const void*, int32_t, long long, const FastPicksSamplingLayout&, int);
OnceFn original_once_fn = nullptr;
int musa_once_wrapper(void* sess, const void* ids, const void* pics, int32_t pad, long long max_new,
                      const FastPicksSamplingLayout& s, int top_probs) {{
    const bool allow = (top_probs <= 0) && session_allows_fast_picks(sess, s);
    MtpFastPicksScopeGuard guard(allow);
    return original_once_fn(sess, ids, pics, pad, max_new, s, top_probs);
}}

void sym_pp_gpu1_tail_logits(Engine* e1, int n, bool picks, bool eval_logits_dst, cudaStream_t st1, int out_row_off = 0) {{
    if (picks && e1->d_picks_ && e1->h_picks_) {{
        if (gm::imma_u3_lmhead_argmax(*out_u4, e1->xn_, n, e1->d_picks_ + out_row_off, lds, 0, e1->st_, 1.0f)) {{
            cudaMemcpyAsync(e1->h_picks_ + out_row_off, e1->d_picks_ + out_row_off, size_t(n) * sizeof(*e1->h_picks_), cudaMemcpyDeviceToHost, st1);
            return;
        }}
    }}
}}

void musa_sym_pp_window(Engine* e0, const int32_t* tokens, int t) {{
    invalidate_mtp_fast_picks_ticket();
    if (!e0 || !tokens || t < 2) {{
        original_sym_window(e0, tokens, t);
        return;
    }}
    Engine* e1 = e0->next_.get();
    const bool orig_picks = (std::exchange(e1->eval_picks_, false) || std::exchange(e0->eval_picks_, false)) &&
                            (e1->d_picks_ != nullptr);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e1->output_.p);
    const bool fast_picks = !orig_picks && musa_mtp_fast_picks_enabled() && g_mtp_fast_picks.allowed &&
                            t <= 4 && t <= e1->wlogits_rows_ &&
                            e1->d_picks_ != nullptr && e1->h_picks_ != nullptr &&
                            musa_lmhead_fused_argmax_enabled() && out_u4 && out_u4->is_u3;
    const bool picks = orig_picks || fast_picks;
    if (!sym_pp_window_stage0(e0, tokens, t, nullptr)) {{
        if (orig_picks) {{ e0->eval_picks_ = true; e1->eval_picks_ = true; }}
        original_sym_window(e0, tokens, t);
        return;
    }}
    if (!sym_pp_window_stage1(e1, tokens, t, picks)) {{
        if (orig_picks) {{ e0->eval_picks_ = true; e1->eval_picks_ = true; }}
        original_sym_window(e0, tokens, t);
        return;
    }}
    cudaSetDevice(1);
    cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
    if (fast_picks) {{
        g_mtp_fast_picks.base_wlogits = e1->h_wlogits_;
        g_mtp_fast_picks.h_picks = e1->h_picks_;
        g_mtp_fast_picks.vocab = e1->n_vocab_;
        g_mtp_fast_picks.valid_rows = t;
        g_mtp_fast_picks.valid = true;
    }}
}}
#endif

int register_seams() {{
    const struct {{ const char* symbol; const char* name; void* replacement; void** original; }} seams[] = {{
#if defined(__MUSA_BUILD__)
        {{"{SYM_MOST_LIKELY}", "grouped-moe.musa-mtp-fast-picks-most-likely", herd::raw(&musa_fast_picks_most_likely), reinterpret_cast<void**>(&original_most_likely)}},
        {{"{SYM_GEN_SERVE}", "grouped-moe.musa-mtp-fast-picks-gen-serve", herd::raw(&musa_serve_generate), reinterpret_cast<void**>(&original_serve_generate)}},
        {{"{SYM_ONCE_FN}", "grouped-moe.musa-mtp-fast-picks-once", herd::raw(&musa_once_wrapper), reinterpret_cast<void**>(&original_once_fn)}},
#endif
    }};
    return 0;
}}
}}
"""

# Golden Style B: hooks Session::generate<once> directly with 24B OnceOnToken + EmptyOnProgress
# via constexpr symbol names & opt_seams[], uses uintptr_t byte offsets, and allows t <= 8.
_GOLDEN_STYLE_B = f"""
#if defined(__MUSA_BUILD__)
namespace {{
constexpr char kSymGenServeB[] = "{SYM_GEN_SERVE}";
constexpr char kSymGenOnceB[] = "{SYM_GEN_ONCE}";

struct FastPicksState {{
    bool scope_on = false;
    bool ticket_active = false;
    const float* base = nullptr;
    const Likeliest* picks = nullptr;
    int n_vocab = 0;
    int rows = 0;
}};
thread_local FastPicksState tls_fp_state{{}};

bool fast_picks_env_on() noexcept {{
    const char* v = std::getenv("HERD_MUSA_MTP_FAST_PICKS");
    if (!v || !*v) return true;
    return std::strcmp(v, "0") != 0;
}}

struct SampMirror {{
    float temperature, top_p, min_p;
    int top_k, penalty_last_n;
    float penalty_repeat, penalty_freq, penalty_present;
    unsigned long long seed;
}};

struct OnceOnToken {{ void* a; void* b; void* c; }};
struct OnceOnProgress {{}};

struct ScopeReset {{
    bool saved;
    explicit ScopeReset(const void* session, const SampMirror& s) noexcept : saved(tls_fp_state.scope_on) {{
        tls_fp_state.ticket_active = false;
        const bool greedy = s.temperature <= 0.f &&
            (s.penalty_last_n == 0 ||
             (s.penalty_repeat == 1.f && s.penalty_freq == 0.f && s.penalty_present == 0.f));
        const void* follow = nullptr;
        bool reads_logits = false;
        if (session) {{
            std::memcpy(&follow, static_cast<const uint8_t*>(session) + 0xc28, sizeof(follow));
            std::memcpy(&reads_logits, static_cast<const uint8_t*>(session) + 0xc38, sizeof(reads_logits));
        }}
        tls_fp_state.scope_on = fast_picks_env_on() && greedy && follow == nullptr && !reads_logits;
    }}
    ~ScopeReset() noexcept {{
        tls_fp_state.ticket_active = false;
        tls_fp_state.scope_on = saved;
    }}
}};

int (*orig_ml)(const float*, int) = nullptr;
int hook_ml(const float* p, int n) {{
    if (tls_fp_state.ticket_active && p && tls_fp_state.base && tls_fp_state.picks &&
        n == tls_fp_state.n_vocab && tls_fp_state.n_vocab > 0) {{
        const uintptr_t pa = reinterpret_cast<uintptr_t>(p);
        const uintptr_t ba = reinterpret_cast<uintptr_t>(tls_fp_state.base);
        const size_t stride_b = size_t(tls_fp_state.n_vocab) * sizeof(float);
        if (pa >= ba) {{
            const uintptr_t diff_b = pa - ba;
            if ((diff_b % stride_b) == 0) {{
                const int r = int(diff_b / stride_b);
                if (r < tls_fp_state.rows) return tls_fp_state.picks[r].token;
            }}
        }}
    }}
    return orig_ml(p, n);
}}

struct R {{ int64_t a, b, c, d, e, f; double g, h; const char* i; }};
R (*orig_gen_serve)(void*, const void*, const void*, int32_t, int64_t, int64_t, const SampMirror&, const std::atomic<bool>&, void*, void*, const void*, bool) = nullptr;
R (*orig_gen_once)(void*, const void*, const void*, int32_t, int64_t, int64_t, const SampMirror&, const std::atomic<bool>&, OnceOnToken, OnceOnProgress, const void*, bool) = nullptr;

R hook_gen_serve(void* sess, const void* ids, const void* pics, int32_t pad, int64_t turn_at, int64_t max_new,
                 const SampMirror& s, const std::atomic<bool>& stop, void* ot, void* op, const void* bw, bool po) {{
    ScopeReset guard(sess, s);
    return orig_gen_serve(sess, ids, pics, pad, turn_at, max_new, s, stop, ot, op, bw, po);
}}

R hook_gen_once(void* sess, const void* ids, const void* pics, int32_t pad, int64_t turn_at, int64_t max_new,
                const SampMirror& s, const std::atomic<bool>& stop, OnceOnToken ot, OnceOnProgress op, const void* bw, bool po) {{
    ScopeReset guard(sess, s);
    return orig_gen_once(sess, ids, pics, pad, turn_at, max_new, s, stop, ot, op, bw, po);
}}

void sym_pp_gpu1_tail_logits(Engine* e1, int n, bool picks, bool eval_logits_dst, cudaStream_t st1, int out_row_off = 0) {{
    if (picks && e1->d_picks_ && e1->h_picks_) {{
        if (gm::imma_u3_lmhead_argmax(*out_u4, e1->xn_, n, e1->d_picks_ + out_row_off, lds, 0, e1->st_, 1.0f)) {{
            cudaMemcpyAsync(e1->h_picks_ + out_row_off, e1->d_picks_ + out_row_off, size_t(n) * sizeof(Likeliest), cudaMemcpyDeviceToHost, st1);
            return;
        }}
    }}
}}

void musa_sym_pp_window(Engine* e0, const int32_t* tokens, int t) {{
    tls_fp_state.ticket_active = false;
    if (!e0 || !tokens || t < 2) {{
        original_sym_window(e0, tokens, t);
        return;
    }}
    Engine* e1 = e0->next_.get();
    const bool caller_picks = (std::exchange(e1->eval_picks_, false) || std::exchange(e0->eval_picks_, false)) &&
                              (e1->d_picks_ != nullptr);
    const auto* out_u4 = gm::imma_lookup_u4_dense(e1->output_.p);
    const bool use_fp = !caller_picks && fast_picks_env_on() && tls_fp_state.scope_on &&
                        t <= 8 && t <= e1->wlogits_rows_ &&
                        e1->d_picks_ && e1->h_picks_ && out_u4 && out_u4->is_u3;
    const bool picks = caller_picks || use_fp;
    if (!sym_pp_window_stage0(e0, tokens, t, nullptr)) {{
        if (caller_picks) {{ e0->eval_picks_ = true; e1->eval_picks_ = true; }}
        original_sym_window(e0, tokens, t);
        return;
    }}
    if (!sym_pp_window_stage1(e1, tokens, t, picks)) {{
        if (caller_picks) {{ e0->eval_picks_ = true; e1->eval_picks_ = true; }}
        original_sym_window(e0, tokens, t);
        return;
    }}
    cudaSetDevice(1);
    cudaStreamSynchronize(static_cast<cudaStream_t>(e1->st_));
    if (use_fp) {{
        tls_fp_state.base = e1->h_wlogits_;
        tls_fp_state.picks = e1->h_picks_;
        tls_fp_state.n_vocab = e1->n_vocab_;
        tls_fp_state.rows = t;
        tls_fp_state.ticket_active = true;
    }}
}}
#endif

int register_seams() {{
    const struct {{ const char* symbol; const char* name; void* replacement; void** original; }} seams[] = {{
#if defined(__MUSA_BUILD__)
        {{"{SYM_MOST_LIKELY}", "gm.ml", herd::raw(&hook_ml), reinterpret_cast<void**>(&orig_ml)}},
#endif
    }};
#if defined(__MUSA_BUILD__)
    const struct {{ const char* symbol; const char* name; void* replacement; void** original; }} opt_seams[] = {{
        {{kSymGenServeB, "gm.gs", herd::raw(&hook_gen_serve), reinterpret_cast<void**>(&orig_gen_serve)}},
        {{kSymGenOnceB, "gm.go", herd::raw(&hook_gen_once), reinterpret_cast<void**>(&orig_gen_once)}},
    }};
#endif
    return 0;
}}
}}
"""


def run_meta_qa_self_check() -> tuple[int, int]:
    """Verify 0 false positives on 2 distinct Golden styles & 0 false negatives on 16 mutations."""
    for label, golden in (("GoldenA_once_fn_uintptr", _GOLDEN_STYLE_A), ("GoldenB_gen_once_ptrdiff", _GOLDEN_STYLE_B)):
        res = audit_seams_source(golden)
        bad = [f for f in res if not f.passed]
        assert not bad, f"Meta-QA FALSE POSITIVE on {label}: {bad}"

    mutations: list[tuple[str, str, Callable[[str], str], str]] = [
        ("M01_missing_once_hook", _GOLDEN_STYLE_A,
         lambda s: re.sub(rf'^\s*\{{"{re.escape(SYM_ONCE_FN)}".*$', "", s, flags=re.MULTILINE), "S1"),
        ("M02_once_abi_mismatch_void_ptr_pair", _GOLDEN_STYLE_B,
         lambda s: s.replace("OnceOnToken ot, OnceOnProgress op", "void* ot, void* op"), "S1"),
        ("M03_missing_most_likely_hook", _GOLDEN_STYLE_A,
         lambda s: re.sub(rf'^\s*\{{"{re.escape(SYM_MOST_LIKELY)}".*$', "", s, flags=re.MULTILINE), "S1"),
        ("M04_forbidden_guesses_at_once_hook", _GOLDEN_STYLE_A,
         lambda s: s.replace(SYM_ONCE_FN, SYM_ONCE_FN + '"},\n        {"' + SYM_FORBIDDEN_GUESSES_AT_ONCE), "S1"),
        ("M05_env_default_off", _GOLDEN_STYLE_A,
         lambda s: s.replace("return !(v && v[0] == '0');", "return v && v[0] == '1';"), "S2"),
        ("M06_missing_follow_guard", _GOLDEN_STYLE_A,
         lambda s: s.replace("const void* follow = nullptr;", "").replace("std::memcpy(&follow, raw + 0xc28, sizeof(follow));", "").replace("follow == nullptr && ", ""), "S3"),
        ("M07_missing_reads_logits_guard", _GOLDEN_STYLE_A,
         lambda s: s.replace("bool reads_logits = false;", "").replace("std::memcpy(&reads_logits, raw + 0xc38, sizeof(reads_logits));", "").replace("&& !reads_logits", ""), "S3"),
        ("M08_greedy_only_temp_no_penalty", _GOLDEN_STYLE_A,
         lambda s: re.sub(r"return s\.temperature <= 0\.f &&[^;]+;", "return s.temperature <= 0.f;", s), "S3"),
        ("M09_penalty_last_n_gt_zero_bug", _GOLDEN_STYLE_A,
         lambda s: s.replace("s.penalty_last_n == 0", "!(s.penalty_last_n > 0)"), "S3"),
        ("M10_no_raii_manual_reset_only", _GOLDEN_STYLE_A,
         lambda s: s.replace("~MtpFastPicksScopeGuard()", "void manual_reset()"), "S4"),
        ("M11_missing_n_eq_vocab_check", _GOLDEN_STYLE_A,
         lambda s: s.replace("&& n == ctx.vocab", ""), "S7"),
        ("M12_missing_stride_modulo_check", _GOLDEN_STYLE_A,
         lambda s: s.replace("if ((diff % stride) == 0)", "if (true)"), "S7"),
        ("M13_oob_row_le_valid_rows", _GOLDEN_STYLE_A,
         lambda s: s.replace("row < ctx.valid_rows", "row <= ctx.valid_rows"), "S7"),
        ("M14_missing_window_entry_invalidate", _GOLDEN_STYLE_A,
         lambda s: s.replace("void musa_sym_pp_window(Engine* e0, const int32_t* tokens, int t) {\n    invalidate_mtp_fast_picks_ticket();",
                             "void musa_sym_pp_window(Engine* e0, const int32_t* tokens, int t) {"), "S5"),
        ("M15_restore_synthetic_picks_on_fallback", _GOLDEN_STYLE_A,
         lambda s: s.replace("if (orig_picks) { e0->eval_picks_ = true; e1->eval_picks_ = true; }",
                             "if (picks) { e0->eval_picks_ = true; e1->eval_picks_ = true; }"), "S5"),
        ("M16_outside_musa_build_guard", _GOLDEN_STYLE_A,
         lambda s: s.replace(
             f'#if defined(__MUSA_BUILD__)\n        {{"{SYM_MOST_LIKELY}"',
             f'        {{"{SYM_MOST_LIKELY}"' + '\n#if defined(__MUSA_BUILD__)\n        {"_dummy"',
         ).replace('        {"_dummy"', '        // moved\n        {"_dummy_unused"', 1), "S1"),
        ("M17_raii_dtor_resurrects_stale_ticket", _GOLDEN_STYLE_A,
         lambda s: s.replace(
             "struct MtpFastPicksScopeGuard {\n    bool prev_allowed;\n    explicit MtpFastPicksScopeGuard(bool allow) noexcept : prev_allowed(g_mtp_fast_picks.allowed) {\n        invalidate_mtp_fast_picks_ticket();\n        g_mtp_fast_picks.allowed = allow;\n    }\n    ~MtpFastPicksScopeGuard() noexcept {\n        invalidate_mtp_fast_picks_ticket();\n        g_mtp_fast_picks.allowed = prev_allowed;\n    }\n};",
             "struct MtpFastPicksScopeGuard {\n    SymFastPicksCtx prev;\n    explicit MtpFastPicksScopeGuard(bool allow) noexcept : prev(g_mtp_fast_picks) {\n        g_mtp_fast_picks = {};\n        g_mtp_fast_picks.allowed = allow;\n    }\n    ~MtpFastPicksScopeGuard() noexcept { g_mtp_fast_picks = prev; }\n};",
         ), "S4"),
        ("M18_cross_object_pointer_subtraction_ub", _GOLDEN_STYLE_B,
         lambda s: s.replace(
             "const uintptr_t pa = reinterpret_cast<uintptr_t>(p);\n        const uintptr_t ba = reinterpret_cast<uintptr_t>(tls_fp_state.base);\n        const size_t stride_b = size_t(tls_fp_state.n_vocab) * sizeof(float);\n        if (pa >= ba) {\n            const uintptr_t diff_b = pa - ba;\n            if ((diff_b % stride_b) == 0) {\n                const int r = int(diff_b / stride_b);",
             "if (p >= tls_fp_state.base) {\n            const ptrdiff_t diff = p - tls_fp_state.base;\n            if ((diff % tls_fp_state.n_vocab) == 0) {\n                const int r = int(diff / tls_fp_state.n_vocab);",
         ), "S7"),
    ]

    for mname, base, mut_fn, expected_req in mutations:
        mutated = mut_fn(base)
        assert mutated != base, f"Mutation {mname} was a no-op!"
        res = audit_seams_source(mutated)
        failed_reqs = [f.req for f in res if not f.passed]
        assert expected_req in failed_reqs, (
            f"Meta-QA FALSE NEGATIVE on {mname}: expected {expected_req} to fail, got failed={failed_reqs}"
        )

    return 2, len(mutations)


# =============================================================================
# Main Runner
# =============================================================================

def main(argv: list[str]) -> int:
    self_check_only = "--self-check-only" in argv

    elf_status = verify_upstream_elf_symbols()
    print(f"[1/4] Upstream ELF symbol ground-truth: {elf_status}")

    n_guard = run_cct_guard_matrix()
    n_ptr = run_cct_pointer_matrix()
    n_life = run_cct_lifecycle_counterexamples()
    print(
        f"[2/4] CCT Behavioral Oracle PASS: "
        f"{n_guard} guard combos + {n_ptr} pointer/stride/tie cases + {n_life} lifecycle counterexamples"
    )

    n_gold, n_mut = run_meta_qa_self_check()
    print(
        f"[3/4] Meta-QA Auditor Self-Check PASS: "
        f"{n_gold}/{n_gold} Golden styles (0 FP), {n_mut}/{n_mut} negative mutations caught (0 FN)"
    )

    if self_check_only:
        print("SELF-CHECK ONLY: PASS")
        return 0

    src = SEAMS_CPP.read_text(encoding="utf-8")
    findings = audit_seams_source(src)
    failed = [f for f in findings if not f.passed]
    print(f"[4/4] Real repo audit (`{SEAMS_CPP.relative_to(REPO_ROOT)}`):")
    for f in findings:
        tag = "PASS" if f.passed else "FAIL"
        print(f"  [{tag}] {f.req}: {f.detail}")

    if failed:
        print(f"\nOVERALL: RED ({len(failed)}/{len(findings)} static contracts failing)")
        return 1
    print(f"\nOVERALL: GREEN ({len(findings)}/{len(findings)} static contracts + all CCT & Meta-QA passed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
