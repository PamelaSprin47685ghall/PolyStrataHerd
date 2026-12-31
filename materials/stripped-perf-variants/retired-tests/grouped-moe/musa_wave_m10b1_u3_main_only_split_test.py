#!/usr/bin/env python3
"""
Wave M10-B Part 1 Adversarial QA Suite (`musa_wave_m10b1_u3_main_only_split_test.py`)
=====================================================================================
Target contract: `features/grouped-moe/src/seams.cpp::musa_fill_expert_cache`
Per-layer U3_g256 / U4 routed expert cache planning, adaptive VRAM trim, per-layer
packing offsets, disjoint mask construction, idempotent registry clear, dual
registration (`HERD_MUSA_U3_EXPERTS=main`: `blk.0..39` U3 + `blk.40` locked U4),
and mixed-slot `trade_sizes` / `max_slot_bytes` safety.

Ordered Requirement List (N = 7, preserving precedence & execution sequence):
  R1: ENV_THREE_STATE_AND_CHESTERTON_FENCE
      Keep `u3_experts_on` default OFF (`=1` all-U3, never `!(v && v[0]=='0')`!),
      add exact `"main"` / `"MAIN"` mode parsing, keep full `u3_eligible` shape guard
      (`n_embd == 2048 && n_ff == 512 && imma_u3_eligible_shape(n_embd, n_ff) &&
        imma_u3_eligible_shape(n_ff, n_embd)`).
  R2: LAYER_PLAN_PER_LAYER_FMT_AND_BLK40_U4_LOCK
      Per-layer 3-state format (`native` / `U4` / `U3`) in `LayerPlan`; in `main` mode,
      `il < e->n_layer_` chooses U3 while draft layer `il == e->n_layer_` is locked to U4
      (never `il <= e->n_layer_` and never hardcoded `il < 40`); each layer accumulates
      its own `size_t(n_exp) * slot_bytes` into `need_total`.
  R3: ADAPTIVE_VRAM_TRIM_PER_LAYER_BYTES
      When `need_total > budget`, tail-down trim deducts EACH trimmed layer's OWN
      `size_t(n_exp) * p.slot_bytes` BEFORE overwriting `p.slot_bytes = p.raw_slot_bytes`
      (never uniform `exp_layer_bytes` / `u4_layer_bytes` / `u3_layer_bytes`), clears its
      format to native, updates per-format counters, and guards fallback on total packed
      layers `(u3_layers + u4_layers) <= 0` (NOT `u4_layers <= 0`, which falsely falls back
      on GPU0 under `main` mode where `u4_layers == 0`!).
  R4: PER_LAYER_PACKING_BRANCH_AND_OFFSETS
      Packing loop dispatches per-layer U3 (`imma_pack_u3_moe_gu_rows` +
      `imma_pack_u3_moe_down_rows` with `u3_gate_bytes`, `u3_gate_bytes + u3_up_bytes`)
      vs U4 (`imma_pack_u4_rows` with `gate_bytes`, `gate_bytes + up_bytes`), never
      cross-wiring offsets; `L.card = 1` pre-marking covers BOTH U3 and U4 layers.
  R5: DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER
      Build algebraically disjoint `u3_mask` and `u4_mask` (`(u3_mask & u4_mask) == 0`);
      call `gm::imma_clear_u4_experts(e)` strictly BEFORE `gm::imma_register_u4_experts`;
      register `is_u3=true` when `u3_mask != 0` with U3 offsets/meta/0 wsums/`u3_slot_bytes`,
      and `is_u3=false` when `u4_mask != 0` with U4 offsets/scales/wsums/`u4_slot_bytes`.
  R6: TRADE_SIZES_AND_MAX_SLOT_BYTES_MIXED
      Deduplicate all distinct per-layer `slot_bytes` into `trade_sizes` with exact
      `L.trade` index and `e->n_trade_ = trade_sizes.size()`; size `host_batch` and
      `e->slot_max_` from `max_slot_bytes = max(p.slot_bytes)` so U4 `blk.40` (1,597,696 B)
      cannot heap-overflow a U3-sized `host_batch` (1,229,056 B).
  R7: EXACT_BYTE_AND_VRAM_SAVING_ORACLE
      Exact Qwen4-35B-A3B (`n_embd=2048, n_ff=512, n_exp=256, n_layer=40, blk.40=draft`)
      byte/MiB accounting across `split in {21, 22, 23}` and all env/trim/reentry combos:
      U4 slot = 1,597,696 B (390.0625 MiB/layer), U3 slot = 1,229,056 B (300.0625 MiB/layer),
      exact saving = 94,371,840 B = 90.0 MiB/layer (-23.0732%), 40 main layers = -3,600.0 MiB.

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_m10b1_u3_main_only_split_test.py
"""

from __future__ import annotations

import pathlib
import re
import unittest
from dataclasses import dataclass
from typing import Callable, Optional


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

# ============================================================================
# Part 1: Exact C++ Header Geometry & Reference Behavioral Oracle
# ============================================================================

K_IMMA_U4_GROUP_K = 256
K_IMMA_U4_MAX_K = 32768
K_BATCH_EXPERTS = 32
MIB = 1024 * 1024

FMT_NATIVE = 0
FMT_U4 = 1
FMT_U3 = 2


def imma_u4_align16(n: int) -> int:
    return (n + 15) & ~15


def imma_u4_align256(n: int) -> int:
    return (n + 255) & ~255


def imma_u4_eligible_shape(n_in: int, n_out: int) -> bool:
    return (
        n_in >= K_IMMA_U4_GROUP_K
        and n_in <= K_IMMA_U4_MAX_K
        and (n_in % K_IMMA_U4_GROUP_K) == 0
        and n_out >= 64
        and (n_out % 64) == 0
    )


def imma_u4_scales_off(n_in: int, n_out: int) -> int:
    return imma_u4_align16((n_out * n_in) >> 1)


def imma_u4_wsums_off(n_in: int, n_out: int) -> int:
    return imma_u4_align16(imma_u4_scales_off(n_in, n_out) + n_out * 4)


def imma_u4_bytes(n_in: int, n_out: int) -> int:
    if not imma_u4_eligible_shape(n_in, n_out):
        return 0
    return imma_u4_align16(imma_u4_wsums_off(n_in, n_out) + n_out * 4)


def imma_u3_eligible_shape(n_in: int, n_out: int) -> bool:
    return (
        n_in >= 256
        and n_in <= K_IMMA_U4_MAX_K
        and (n_in % 256) == 0
        and n_out >= 64
        and (n_out % 64) == 0
    )


def imma_u3_meta_off(n_in: int, n_out: int) -> int:
    return imma_u4_align16((n_out * n_in * 3) >> 3)


def imma_u3_bytes(n_in: int, n_out: int) -> int:
    if not imma_u3_eligible_shape(n_in, n_out):
        return 0
    n_groups = n_out * (n_in // 256)
    return imma_u4_align16(imma_u3_meta_off(n_in, n_out) + n_groups * 4)


@dataclass(frozen=True)
class LayerSpec:
    il: int
    moe: bool = True
    raw_ok: bool = True
    raw_slot_bytes: int = 860_160  # typical IQ2_S/IQ3_XXS+IQ3_S compact native slot


@dataclass(frozen=True)
class RegistryEntry:
    engine_key: str
    is_u3: bool
    gate_off: int
    up_off: int
    down_off: int
    gu_scales_off: int
    gu_wsums_off: int
    d_scales_off: int
    d_wsums_off: int
    slot_bytes: int
    layer_mask: int


class ExpertRegistryModel:
    """Models Wave M10-B dual-entry U4ExpertRegistry keyed by (engine_key, is_u3)."""

    def __init__(self) -> None:
        self.entries: list[RegistryEntry] = []

    def clear_engine(self, engine_key: str) -> None:
        self.entries = [e for e in self.entries if e.engine_key != engine_key]

    def insert(self, info: RegistryEntry) -> None:
        for i, cur in enumerate(self.entries):
            if cur.engine_key == info.engine_key and cur.is_u3 == info.is_u3:
                self.entries[i] = info
                return
        self.entries.append(info)

    def lookup(self, engine_key: str, il: int) -> Optional[RegistryEntry]:
        bit = 1 << il
        matches = [
            e for e in self.entries if e.engine_key == engine_key and (e.layer_mask & bit) != 0
        ]
        if len(matches) > 1:
            raise AssertionError(f"Ambiguous dual registry hit on engine={engine_key} il={il}")
        return matches[0] if matches else None


@dataclass(frozen=True)
class FillOutcome:
    fallback: bool
    u3_layers: int
    u4_layers: int
    native_layers: int
    u3_mask: int
    u4_mask: int
    need_total: int
    trade_sizes: tuple[int, ...]
    max_slot_bytes: int
    host_batch_bytes: int
    card_layers: tuple[int, ...]
    layer_fmts: tuple[tuple[int, int], ...]
    layer_trades: tuple[tuple[int, int], ...]
    registered_count: int
    heap_overflow_detected: bool
    budget_violation_detected: bool
    mask_overlap_detected: bool


def parse_env_contract(env_val: Optional[str]) -> tuple[bool, bool]:
    """Reference R1 parser: returns (u3_all, u3_main_only)."""
    if env_val is None:
        return False, False
    u3_all = len(env_val) > 0 and env_val[0] == "1"
    u3_main = env_val.lower() == "main"
    return u3_all, u3_main


def simulate_musa_fill_expert_cache(
    *,
    env_val: Optional[str],
    n_embd: int,
    n_ff: int,
    n_exp: int,
    n_layer: int,
    layers: list[LayerSpec],
    budget: int,
    registry: ExpertRegistryModel,
    engine_key: str = "eng0",
    # Fault-injection hooks for constructive adversarial counterexamples:
    bug_blk40_le: bool = False,
    bug_hardcode_40: bool = False,
    bug_trim_uniform_u4: bool = False,
    bug_trim_uniform_u3: bool = False,
    bug_trim_overwrite_slot_first: bool = False,
    bug_u4_only_fallback_guard: bool = False,
    bug_skip_clear: bool = False,
    bug_host_batch_u3_only: bool = False,
    bug_u3_offset_crosswire: bool = False,
    bug_non_disjoint_mask: bool = False,
) -> FillOutcome:
    """Reference behavioral oracle with optional single-fault injection."""
    gate_bytes = imma_u4_align256(imma_u4_bytes(n_embd, n_ff))
    up_bytes = gate_bytes
    down_bytes = imma_u4_align256(imma_u4_bytes(n_ff, n_embd))
    u4_slot_bytes = imma_u4_align256(gate_bytes + up_bytes + down_bytes) + 256

    u3_all, u3_main_only = parse_env_contract(env_val)
    u3_eligible = (
        n_embd == 2048
        and n_ff == 512
        and imma_u3_eligible_shape(n_embd, n_ff)
        and imma_u3_eligible_shape(n_ff, n_embd)
    )
    u3_gate_bytes = imma_u4_align256(imma_u3_bytes(n_embd, n_ff)) if u3_eligible else 0
    u3_up_bytes = u3_gate_bytes
    u3_down_bytes = imma_u4_align256(imma_u3_bytes(n_ff, n_embd)) if u3_eligible else 0
    u3_slot_bytes = (
        imma_u4_align256(u3_gate_bytes + u3_up_bytes + u3_down_bytes) + 256
        if u3_eligible
        else 0
    )

    plans: list[dict[str, int | bool]] = []
    need_total = 0
    u3_layers = 0
    u4_layers = 0
    native_layers = 0

    for L in layers:
        if not L.moe:
            continue
        is_main_layer = (
            (L.il <= n_layer)
            if bug_blk40_le
            else ((L.il < 40) if bug_hardcode_40 else (L.il < n_layer))
        )
        want_u3 = u3_eligible and (u3_all or (u3_main_only and is_main_layer))
        fmt = FMT_U3 if want_u3 else FMT_U4
        sb = u3_slot_bytes if fmt == FMT_U3 else u4_slot_bytes
        plans.append(
            {
                "il": L.il,
                "fmt": fmt,
                "raw_ok": L.raw_ok,
                "raw_slot_bytes": L.raw_slot_bytes,
                "slot_bytes": sb,
            }
        )
        need_total += n_exp * sb
        if fmt == FMT_U3:
            u3_layers += 1
        else:
            u4_layers += 1

    # Adaptive tail-down VRAM trim
    if need_total > budget:
        for idx in range(len(plans) - 1, -1, -1):
            if need_total <= budget:
                break
            p = plans[idx]
            raw_layer_bytes = n_exp * int(p["raw_slot_bytes"])
            if bug_trim_overwrite_slot_first:
                p["slot_bytes"] = int(p["raw_slot_bytes"])
                cur_layer_bytes = n_exp * int(p["slot_bytes"])
            elif bug_trim_uniform_u4:
                cur_layer_bytes = n_exp * u4_slot_bytes
            elif bug_trim_uniform_u3:
                cur_layer_bytes = n_exp * (u3_slot_bytes if u3_slot_bytes else u4_slot_bytes)
            else:
                cur_layer_bytes = n_exp * int(p["slot_bytes"])
            if (not p["raw_ok"]) or raw_layer_bytes >= cur_layer_bytes:
                continue
            if p["fmt"] == FMT_U3:
                u3_layers -= 1
            elif p["fmt"] == FMT_U4:
                u4_layers -= 1
            p["fmt"] = FMT_NATIVE
            p["slot_bytes"] = int(p["raw_slot_bytes"])
            need_total -= cur_layer_bytes - raw_layer_bytes
            native_layers += 1

    real_bytes_required = sum(n_exp * int(p["slot_bytes"]) for p in plans)
    budget_violation = False

    if bug_u4_only_fallback_guard:
        fail_cond = (u4_layers <= 0) or (need_total > budget)
    else:
        fail_cond = ((u3_layers + u4_layers) <= 0) or (need_total > budget)

    if fail_cond:
        return FillOutcome(
            fallback=True,
            u3_layers=u3_layers,
            u4_layers=u4_layers,
            native_layers=native_layers,
            u3_mask=0,
            u4_mask=0,
            need_total=need_total,
            trade_sizes=(),
            max_slot_bytes=0,
            host_batch_bytes=0,
            card_layers=(),
            layer_fmts=tuple((int(p["il"]), int(p["fmt"])) for p in plans),
            layer_trades=(),
            registered_count=len([e for e in registry.entries if e.engine_key == engine_key]),
            heap_overflow_detected=False,
            budget_violation_detected=False,
            mask_overlap_detected=False,
        )

    if real_bytes_required > budget:
        budget_violation = True

    u3_mask = 0
    u4_mask = 0
    trade_sizes: list[int] = []
    max_slot_bytes = 0
    for p in plans:
        il = int(p["il"])
        fmt = int(p["fmt"])
        sb = int(p["slot_bytes"])
        if fmt == FMT_U3:
            u3_mask |= 1 << il
            if bug_non_disjoint_mask:
                u4_mask |= 1 << il
        elif fmt == FMT_U4:
            u4_mask |= 1 << il
        if sb not in trade_sizes:
            trade_sizes.append(sb)
        if sb > max_slot_bytes:
            max_slot_bytes = sb

    host_batch_slot = u3_slot_bytes if (bug_host_batch_u3_only and u3_slot_bytes > 0) else max_slot_bytes
    host_batch_bytes = K_BATCH_EXPERTS * host_batch_slot

    # Simulate per-layer packing bounds & offsets
    heap_overflow = False
    layer_trades: list[tuple[int, int]] = []
    for p in plans:
        il = int(p["il"])
        fmt = int(p["fmt"])
        sb = int(p["slot_bytes"])
        trade_idx = trade_sizes.index(sb)
        layer_trades.append((il, trade_idx))
        if fmt == FMT_U3:
            up_off = gate_bytes if bug_u3_offset_crosswire else u3_gate_bytes
            down_off = up_off + (up_bytes if bug_u3_offset_crosswire else u3_up_bytes)
            end_in_slot = down_off + u3_down_bytes
            if end_in_slot > sb:
                heap_overflow = True
        elif fmt == FMT_U4:
            end_in_slot = gate_bytes + up_bytes + down_bytes
            if end_in_slot > sb:
                heap_overflow = True
        if K_BATCH_EXPERTS * sb > host_batch_bytes:
            heap_overflow = True

    card_layers = tuple(
        int(p["il"]) for p in plans if int(p["fmt"]) in (FMT_U3, FMT_U4)
    )

    if not bug_skip_clear:
        registry.clear_engine(engine_key)

    if u3_mask != 0:
        registry.insert(
            RegistryEntry(
                engine_key=engine_key,
                is_u3=True,
                gate_off=0,
                up_off=u3_gate_bytes,
                down_off=u3_gate_bytes + u3_up_bytes,
                gu_scales_off=imma_u3_meta_off(n_embd, n_ff),
                gu_wsums_off=0,
                d_scales_off=imma_u3_meta_off(n_ff, n_embd),
                d_wsums_off=0,
                slot_bytes=u3_slot_bytes,
                layer_mask=u3_mask,
            )
        )
    if u4_mask != 0:
        registry.insert(
            RegistryEntry(
                engine_key=engine_key,
                is_u3=False,
                gate_off=0,
                up_off=gate_bytes,
                down_off=gate_bytes + up_bytes,
                gu_scales_off=imma_u4_scales_off(n_embd, n_ff),
                gu_wsums_off=imma_u4_wsums_off(n_embd, n_ff),
                d_scales_off=imma_u4_scales_off(n_ff, n_embd),
                d_wsums_off=imma_u4_wsums_off(n_ff, n_embd),
                slot_bytes=u4_slot_bytes,
                layer_mask=u4_mask,
            )
        )

    eng_entries = [e for e in registry.entries if e.engine_key == engine_key]
    seen_bits = 0
    overlap = (u3_mask & u4_mask) != 0
    for ent in eng_entries:
        if (seen_bits & ent.layer_mask) != 0:
            overlap = True
        seen_bits |= ent.layer_mask

    return FillOutcome(
        fallback=False,
        u3_layers=u3_layers,
        u4_layers=u4_layers,
        native_layers=native_layers,
        u3_mask=u3_mask,
        u4_mask=u4_mask,
        need_total=need_total,
        trade_sizes=tuple(trade_sizes),
        max_slot_bytes=max_slot_bytes,
        host_batch_bytes=host_batch_bytes,
        card_layers=card_layers,
        layer_fmts=tuple((int(p["il"]), int(p["fmt"])) for p in plans),
        layer_trades=tuple(layer_trades),
        registered_count=len(eng_entries),
        heap_overflow_detected=heap_overflow,
        budget_violation_detected=budget_violation,
        mask_overlap_detected=overlap,
    )


# ============================================================================
# Part 2: Style-Agnostic C++ Static Contract Auditor (R1..R6)
# ============================================================================

def strip_cpp_comments(src: str) -> str:
    """Strip C/C++ line & block comments while preserving string literals."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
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
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def extract_brace_block(src: str, anchor: str, start_from: int = 0) -> Optional[str]:
    """Extract balanced `{ ... }` block starting at first `{` after `anchor`."""
    idx = src.find(anchor, start_from)
    if idx < 0:
        return None
    brace = src.find("{", idx)
    if brace < 0:
        return None
    depth = 0
    in_str: Optional[str] = None
    i = brace
    n = len(src)
    while i < n:
        ch = src[i]
        if in_str:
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
                    return src[brace : i + 1]
        i += 1
    return None


def extract_paren_expr(src: str, start_from: int = 0) -> Optional[str]:
    """Extract balanced `(...)` expression starting at first `(` at or after `start_from`."""
    open_p = src.find("(", start_from)
    if open_p < 0:
        return None
    depth = 0
    in_str: Optional[str] = None
    i = open_p
    n = len(src)
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch in ('"', "'"):
                in_str = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return src[open_p + 1 : i]
        i += 1
    return None


def extract_fill_tail(seams_src: str) -> Optional[str]:
    """Extract the PP/single-GPU U4/U3 cache-fill section inside `musa_fill_expert_cache`."""
    clean = strip_cpp_comments(seams_src)
    fn_block = extract_brace_block(clean, "void musa_fill_expert_cache(")
    if fn_block is None:
        return None
    pos = fn_block.find("u3_experts_on")
    if pos < 0:
        return fn_block
    return fn_block[max(0, pos - 40) :]


@dataclass(frozen=True)
class AuditViolation:
    rule: str
    message: str


def audit_seams_m10b1_contracts(seams_src: str) -> list[AuditViolation]:
    """
    Style-agnostic semantic audit of Wave M10-B Part 1 in `seams.cpp`.
    Accepts heterogeneous valid C++ styles (`uint8_t fmt` vs `enum class`,
    dual explicit registration blocks vs shared registration helper lambda)
    while killing every single-fault shortcut in R1..R6.
    """
    vs: list[AuditViolation] = []

    def add(rule: str, msg: str) -> None:
        vs.append(AuditViolation(rule, msg))

    clean = strip_cpp_comments(seams_src)
    fn_block = extract_brace_block(clean, "void musa_fill_expert_cache(")
    if fn_block is None:
        add("R1_ENV_THREE_STATE_AND_CHESTERTON_FENCE", "Missing `void musa_fill_expert_cache(`")
        return vs

    tail = extract_fill_tail(seams_src)
    assert tail is not None

    # ------------------------------------------------------------------
    # R1: ENV_THREE_STATE_AND_CHESTERTON_FENCE
    # ------------------------------------------------------------------
    u3_on_m = re.search(r"u3_experts_on\s*=\s*\[\]\s*\{(.*?)\}\s*\(\s*\)\s*;", tail, flags=re.S)
    if not u3_on_m:
        add("R1_ENV_THREE_STATE_AND_CHESTERTON_FENCE", "Missing `u3_experts_on` env lambda")
    else:
        lam = u3_on_m.group(1)
        if "HERD_MUSA_U3_EXPERTS" not in lam:
            add("R1_ENV_THREE_STATE_AND_CHESTERTON_FENCE", "`u3_experts_on` missing HERD_MUSA_U3_EXPERTS")
        if re.search(r"!\s*\(\s*v\s*&&\s*(?:v\[0\]|\*v)\s*==\s*'0'\s*\)", lam):
            add(
                "R1_ENV_THREE_STATE_AND_CHESTERTON_FENCE",
                "Chesterton fence broken: `u3_experts_on` must NOT default ON (`!(v && v[0]=='0')`)",
            )
        if not re.search(
            r"v\s*&&\s*(?:v\[0\]|\*v)\s*==\s*'1'|std::strcmp\s*\(\s*v\s*,\s*\"1\"\s*\)\s*==\s*0",
            lam,
        ):
            add("R1_ENV_THREE_STATE_AND_CHESTERTON_FENCE", "`u3_experts_on` must retain explicit `=1` opt-in")

    # Main-only parser (`main` / `MAIN`) — forbid sloppy single-char `v[0] == 'm'` shortcut!
    main_lam_m = re.search(
        r"u3_(?:experts_)?main\w*\s*=\s*\[\]\s*\{(.*?)\}\s*\(\s*\)\s*;", tail, flags=re.S
    )
    if not main_lam_m:
        add(
            "R1_ENV_THREE_STATE_AND_CHESTERTON_FENCE",
            "Missing `u3_experts_main_only` (or `u3_main*`) env parser for `HERD_MUSA_U3_EXPERTS=main`",
        )
    else:
        mlam = main_lam_m.group(1)
        if "HERD_MUSA_U3_EXPERTS" not in mlam:
            add("R1_ENV_THREE_STATE_AND_CHESTERTON_FENCE", "main-only parser missing HERD_MUSA_U3_EXPERTS")
        exact_main = (
            re.search(r'(?:std::)?strcmp\s*\(\s*\w+\s*,\s*"main"\s*\)\s*==\s*0', mlam)
            or re.search(r'strcasecmp\s*\(\s*\w+\s*,\s*"main"\s*\)\s*==\s*0', mlam)
            or re.search(r'std::string_view\s*\(\s*\w+\s*\)\s*==\s*"main"', mlam)
            or re.search(r'std::string\s*\(\s*\w+\s*\)\s*==\s*"main"', mlam)
        )
        if not exact_main:
            add(
                "R1_ENV_THREE_STATE_AND_CHESTERTON_FENCE",
                'main-only parser must perform exact `"main"` comparison (e.g. strcmp/strcasecmp), not sloppy prefix check',
            )
        if re.search(r"\b(?:v\[0\]|\*v)\s*==\s*'m'\b", mlam) and not exact_main:
            add(
                "R1_ENV_THREE_STATE_AND_CHESTERTON_FENCE",
                "main-only parser uses sloppy `v[0] == 'm'` prefix shortcut",
            )

    # Shape guard: n_embd == 2048, n_ff == 512, imma_u3_eligible_shape(n_embd, n_ff) & (n_ff, n_embd)
    for pat, desc in (
        (r"n_embd\s*==\s*2048", "n_embd == 2048"),
        (r"n_ff\s*==\s*512", "n_ff == 512"),
        (r"imma_u3_eligible_shape\s*\(\s*n_embd\s*,\s*n_ff\s*\)", "imma_u3_eligible_shape(n_embd, n_ff)"),
        (r"imma_u3_eligible_shape\s*\(\s*n_ff\s*,\s*n_embd\s*\)", "imma_u3_eligible_shape(n_ff, n_embd)"),
    ):
        if not re.search(pat, tail):
            add("R1_ENV_THREE_STATE_AND_CHESTERTON_FENCE", f"Missing U3 shape eligibility guard `{desc}`")

    # ------------------------------------------------------------------
    # R2: LAYER_PLAN_PER_LAYER_FMT_AND_BLK40_U4_LOCK
    # ------------------------------------------------------------------
    lp_block = extract_brace_block(tail, "struct LayerPlan")
    if lp_block is None:
        add("R2_LAYER_PLAN_PER_LAYER_FMT_AND_BLK40_U4_LOCK", "Missing `struct LayerPlan`")
    else:
        has_tri_state = (
            re.search(r"\b(?:uint8_t|int|ExpFmt|LayerFmt|Format|Fmt)\s+\w*fmt\w*\s*;", lp_block)
            or (
                re.search(r"\bbool\s+use_u4\s*;", lp_block)
                and re.search(r"\bbool\s+(?:use_u3|is_u3)\s*;", lp_block)
            )
        )
        if not has_tri_state:
            add(
                "R2_LAYER_PLAN_PER_LAYER_FMT_AND_BLK40_U4_LOCK",
                "`struct LayerPlan` must carry per-layer 3-state format (native/U4/U3), not single `bool use_u4`",
            )

    # Extract plan construction loop
    plan_loop_m = re.search(
        r"for\s*\(\s*int\s+il\s*=\s*0\s*;\s*il\s*<\s*int\s*\(\s*e->layers_\.size\s*\(\s*\)\s*\)\s*;\s*\+\+il\s*\)",
        tail,
    )
    if not plan_loop_m:
        add("R2_LAYER_PLAN_PER_LAYER_FMT_AND_BLK40_U4_LOCK", "Missing LayerPlan population loop over `e->layers_`")
    else:
        plan_loop = extract_brace_block(tail, plan_loop_m.group(0), plan_loop_m.start()) or ""
        if re.search(r"\bil\s*<=\s*e->n_layer_\b", plan_loop):
            add(
                "R2_LAYER_PLAN_PER_LAYER_FMT_AND_BLK40_U4_LOCK",
                "Off-by-one bug: `il <= e->n_layer_` would downgrade draft layer `blk.40` to U3! Must use `il < e->n_layer_`",
            )
        if re.search(r"\bil\s*<\s*40\b", plan_loop):
            add(
                "R2_LAYER_PLAN_PER_LAYER_FMT_AND_BLK40_U4_LOCK",
                "Hardcoded `il < 40` in main-layer predicate; must compare dynamically against `e->n_layer_`",
            )
        if not re.search(r"\bil\s*<\s*e->n_layer_\b", plan_loop):
            add(
                "R2_LAYER_PLAN_PER_LAYER_FMT_AND_BLK40_U4_LOCK",
                "Plan loop missing `il < e->n_layer_` main-vs-draft discriminator locking `blk.40` to U4",
            )
        # Must accumulate per-layer slot bytes (not fixed uniform exp_layer_bytes)
        if re.search(r"need_total\s*\+=\s*exp_layer_bytes\b", plan_loop):
            add(
                "R2_LAYER_PLAN_PER_LAYER_FMT_AND_BLK40_U4_LOCK",
                "Plan loop still accumulates uniform `exp_layer_bytes` instead of per-layer slot bytes",
            )
        if not (
            re.search(r"u3_slot_bytes", plan_loop) and re.search(r"u4_slot_bytes", plan_loop)
        ) and not re.search(r"need_total\s*\+=\s*size_t\s*\(\s*n_exp\s*\)\s*\*\s*\w*slot", plan_loop):
            add(
                "R2_LAYER_PLAN_PER_LAYER_FMT_AND_BLK40_U4_LOCK",
                "Plan loop must select per-layer `u3_slot_bytes` vs `u4_slot_bytes` and accumulate into `need_total`",
            )
        if not re.search(r"u3_slot_bytes", plan_loop) or not re.search(r"u4_slot_bytes", plan_loop):
            add(
                "R2_LAYER_PLAN_PER_LAYER_FMT_AND_BLK40_U4_LOCK",
                "Plan loop must reference both `u3_slot_bytes` and `u4_slot_bytes`",
            )

    # ------------------------------------------------------------------
    # R3: ADAPTIVE_VRAM_TRIM_PER_LAYER_BYTES
    # ------------------------------------------------------------------
    trim_if_m = re.search(r"if\s*\(\s*need_total\s*>\s*budget\s*\)", tail)
    if not trim_if_m:
        add("R3_ADAPTIVE_VRAM_TRIM_PER_LAYER_BYTES", "Missing `if (need_total > budget)` adaptive trim block")
    else:
        trim_block = extract_brace_block(tail, trim_if_m.group(0), trim_if_m.start()) or ""
        # Forbid uniform layer-bytes deduction
        if re.search(
            r"need_total\s*-=\s*\(\s*(?:exp_layer_bytes|u4_layer_bytes|u3_layer_bytes)\s*-",
            trim_block,
        ):
            add(
                "R3_ADAPTIVE_VRAM_TRIM_PER_LAYER_BYTES",
                "Trim loop deducts uniform `exp/u4/u3_layer_bytes` instead of this layer's own `n_exp * p.slot_bytes`",
            )
        # Must compute current layer bytes from p.slot_bytes BEFORE overwriting p.slot_bytes = p.raw_slot_bytes
        read_slot_m = re.search(
            r"(?:size_t\s*\(\s*n_exp\s*\)\s*\*\s*p\.slot_bytes|p\.slot_bytes\s*\*\s*size_t\s*\(\s*n_exp\s*\)|\w+\s*=\s*p\.slot_bytes\s*;)",
            trim_block,
        )
        write_slot_m = re.search(r"p\.slot_bytes\s*=\s*p\.raw_slot_bytes\s*;", trim_block)
        if not read_slot_m:
            add(
                "R3_ADAPTIVE_VRAM_TRIM_PER_LAYER_BYTES",
                "Trim loop must compute per-layer bytes from `p.slot_bytes`",
            )
        if not write_slot_m:
            add(
                "R3_ADAPTIVE_VRAM_TRIM_PER_LAYER_BYTES",
                "Trim loop must update `p.slot_bytes = p.raw_slot_bytes`",
            )
        if read_slot_m and write_slot_m and read_slot_m.start() > write_slot_m.start():
            add(
                "R3_ADAPTIVE_VRAM_TRIM_PER_LAYER_BYTES",
                "Ordering bug: trim loop overwrites `p.slot_bytes = p.raw_slot_bytes` BEFORE reading old `p.slot_bytes`",
            )
        # Must update both U3 and U4 counts (or unified packed_layers + per-format counts)
        tracks_both_counts = (
            re.search(r"--\s*u3_layers|u3_layers\s*--", trim_block)
            and re.search(r"--\s*u4_layers|u4_layers\s*--", trim_block)
        ) or re.search(r"--\s*(?:packed_layers|repacked_layers)", trim_block)
        if not tracks_both_counts:
            add(
                "R3_ADAPTIVE_VRAM_TRIM_PER_LAYER_BYTES",
                "Trim loop must decrement BOTH `u3_layers` and `u4_layers` according to trimmed layer's format",
            )

        # Fallback guard right after trim_block: MUST NOT check `u4_layers <= 0` alone!
        after_trim = tail[trim_if_m.start() + len(trim_block) : trim_if_m.start() + len(trim_block) + 450]
        fb_cond: Optional[str] = None
        for if_m in re.finditer(r"\bif\s*\(", after_trim):
            expr = extract_paren_expr(after_trim, if_m.start())
            if expr is not None and re.search(r"need_total\s*>\s*budget", expr):
                fb_cond = expr
                break
        if fb_cond is None:
            add("R3_ADAPTIVE_VRAM_TRIM_PER_LAYER_BYTES", "Missing post-trim fallback guard checking `need_total > budget`")
        else:
            if re.search(r"(?<![+])\bu4_layers\s*<=\s*0", fb_cond) and "u3_layers" not in fb_cond:
                add(
                    "R3_ADAPTIVE_VRAM_TRIM_PER_LAYER_BYTES",
                    "Fatal GPU0 bug: post-trim fallback guard checks `u4_layers <= 0` without `u3_layers` (GPU0 in `main` mode has `u4_layers == 0`!)",
                )

    # ------------------------------------------------------------------
    # R4: PER_LAYER_PACKING_BRANCH_AND_OFFSETS & L.card
    # ------------------------------------------------------------------
    pack_loop_m = re.search(r"for\s*\(\s*const\s+auto&\s+plan\s*:\s*plans\s*\)", tail)
    if not pack_loop_m:
        add("R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS", "Missing packing loop `for (const auto& plan : plans)`")
    else:
        pack_loop = extract_brace_block(tail, pack_loop_m.group(0), pack_loop_m.start()) or ""
        if re.search(r"\buse_u3_exp\b", pack_loop):
            add(
                "R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS",
                "Packing loop still branches on global `use_u3_exp` instead of per-layer `plan` format",
            )

        # Accept EITHER:
        #   Style 1 (direct offsets): U3 uses `dst + u3_gate_bytes` / `dst + u3_gate_bytes + u3_up_bytes`,
        #                             U4 uses `dst + gate_bytes` / `dst + gate_bytes + up_bytes`;
        #   Style 2 (per-layer ternary offset locals):
        #     `gvar = is_u3 ? u3_gate_bytes : gate_bytes;` AND `uvar = is_u3 ? u3_up_bytes : up_bytes;`
        #     (strictly non-swapped!) and pack calls write to `dst + gvar` and `dst + gvar + uvar`.
        gvar_m = re.search(
            r"const\s+size_t\s+(\w+)\s*=\s*\w+\s*\?\s*u3_gate_bytes\s*:\s*gate_bytes\s*;",
            pack_loop,
        )
        uvar_m = re.search(
            r"const\s+size_t\s+(\w+)\s*=\s*\w+\s*\?\s*u3_up_bytes\s*:\s*up_bytes\s*;",
            pack_loop,
        )
        # Explicitly catch swapped ternary offsets!
        if re.search(r"\?\s*gate_bytes\s*:\s*u3_gate_bytes|\?\s*up_bytes\s*:\s*u3_up_bytes", pack_loop):
            add(
                "R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS",
                "Swapped ternary packing offset: U3/U4 gate_bytes or up_bytes arms are inverted!",
            )

        if not re.search(r"imma_pack_u3_moe_gu_rows\s*\([^;]*,\s*dst\s*,", pack_loop):
            add("R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS", "Missing U3 gate pack call `imma_pack_u3_moe_gu_rows(..., dst, ...)`")
        if not re.search(r"imma_pack_u4_rows\s*\([^;]*,\s*dst\s*,", pack_loop):
            add("R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS", "Missing U4 gate pack call `imma_pack_u4_rows(..., dst, ...)`")

        if gvar_m and uvar_m:
            gv, uv = re.escape(gvar_m.group(1)), re.escape(uvar_m.group(1))
            if not re.search(rf"imma_pack_u3_moe_gu_rows\s*\([^;]*,\s*dst\s*\+\s*{gv}\s*,", pack_loop):
                add("R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS", f"U3 up pack must write to `dst + {gvar_m.group(1)}`")
            if not re.search(rf"imma_pack_u3_moe_down_rows\s*\([^;]*,\s*dst\s*\+\s*{gv}\s*\+\s*{uv}\s*,", pack_loop):
                add("R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS", f"U3 down pack must write to `dst + {gvar_m.group(1)} + {uvar_m.group(1)}`")
            if not re.search(rf"imma_pack_u4_rows\s*\([^;]*,\s*dst\s*\+\s*{gv}\s*,", pack_loop):
                add("R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS", f"U4 up pack must write to `dst + {gvar_m.group(1)}`")
            if not re.search(rf"imma_pack_u4_rows\s*\([^;]*,\s*dst\s*\+\s*{gv}\s*\+\s*{uv}\s*,", pack_loop):
                add("R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS", f"U4 down pack must write to `dst + {gvar_m.group(1)} + {uvar_m.group(1)}`")
        else:
            if not re.search(
                r"imma_pack_u3_moe_gu_rows\s*\([^;]*,\s*dst\s*\+\s*u3_gate_bytes\s*,", pack_loop
            ):
                add(
                    "R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS",
                    "U3 up pack must write to `dst + u3_gate_bytes` (must not use U4 `gate_bytes`)",
                )
            if not re.search(
                r"imma_pack_u3_moe_down_rows\s*\([^;]*,\s*dst\s*\+\s*u3_gate_bytes\s*\+\s*u3_up_bytes\s*,",
                pack_loop,
            ):
                add(
                    "R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS",
                    "U3 down pack must write to `dst + u3_gate_bytes + u3_up_bytes`",
                )
            if not re.search(
                r"imma_pack_u4_rows\s*\([^;]*,\s*dst\s*\+\s*gate_bytes\s*,", pack_loop
            ):
                add(
                    "R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS",
                    "U4 up pack must write to `dst + gate_bytes` (must not use `u3_gate_bytes`)",
                )
            if not re.search(
                r"imma_pack_u4_rows\s*\([^;]*,\s*dst\s*\+\s*gate_bytes\s*\+\s*up_bytes\s*,",
                pack_loop,
            ):
                add(
                    "R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS",
                    "U4 down pack must write to `dst + gate_bytes + up_bytes`",
                )

        # Locate L.card = 1 loop AFTER pack_loop
        after_pack = tail[pack_loop_m.start() + len(pack_loop) :]
        card_loop_m = re.search(r"for\s*\(\s*const\s+auto&\s+plan\s*:\s*plans\s*\)", after_pack)
        if not card_loop_m:
            add("R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS", "Missing `L.card = 1` pre-marking loop over `plans`")
        else:
            card_loop = extract_brace_block(after_pack, card_loop_m.group(0), card_loop_m.start()) or ""
            if "L.card = 1" not in card_loop:
                add("R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS", "Pre-marking loop missing `L.card = 1`")
            # Must cover BOTH U3 and U4 (not just `plan.fmt == 1/kFmtU4` or `plan.use_u4` without U3!)
            only_u4_card = (
                re.search(r"if\s*\(\s*plan\.fmt\s*==\s*(?:1|\w*U4)\s*\|\|", card_loop)
                and not re.search(r"plan\.fmt\s*==\s*(?:2|\w*U3)", card_loop)
            ) or (
                re.search(r"if\s*\(\s*plan\.use_u4\s*\|\|", card_loop)
                and not re.search(r"plan\.(?:use_u3|is_u3)", card_loop)
            )
            if only_u4_card:
                add(
                    "R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS",
                    "`L.card = 1` pre-marking covers only U4 and misses U3 layers!",
                )
            covers_repacked = bool(
                re.search(r"plan\.fmt\s*!=\s*(?:0|\w*(?:::)?Native)", card_loop)
                or re.search(r"plan\.fmt\s*>\s*0", card_loop)
                or (
                    re.search(r"plan\.fmt\s*==\s*(?:1|\w*(?:::)?U4)", card_loop)
                    and re.search(r"plan\.fmt\s*==\s*(?:2|\w*(?:::)?U3)", card_loop)
                )
                or (
                    re.search(r"plan\.use_u4", card_loop)
                    and re.search(r"plan\.(?:use_u3|is_u3)", card_loop)
                )
            )
            if not covers_repacked:
                add(
                    "R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS",
                    "`L.card = 1` condition must cover both U3 and U4 packed layers",
                )

    # ------------------------------------------------------------------
    # R5: DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER
    # ------------------------------------------------------------------
    if not re.search(r"\bu3_mask\b", tail) or not re.search(r"\bu4_mask\b", tail):
        add("R5_DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER", "Missing separate `u3_mask` and `u4_mask` bitmasks")
    else:
        # Check mask construction loop uses mutually exclusive if/else-if (never setting both for same layer)
        mask_loop_m = re.search(
            r"for\s*\(\s*const\s+auto&\s+\w+\s*:\s*plans\s*\)\s*\{[^}]*(?:u3_mask|u4_mask)[^}]*\}",
            tail,
            flags=re.S,
        )
        if not mask_loop_m:
            add("R5_DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER", "Missing `plans` loop populating `u3_mask` and `u4_mask`")
        else:
            mloop = mask_loop_m.group(0)
            if "u3_mask" not in mloop or "u4_mask" not in mloop:
                add(
                    "R5_DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER",
                    "Mask loop must populate both `u3_mask` and `u4_mask`",
                )
            # Check mutual exclusion: must have `else if` or `switch` or mutually distinct predicates
            has_mutex_branch = bool(
                re.search(r"else\s+if\b", mloop)
                or re.search(r"\bswitch\s*\(", mloop)
                or (
                    re.search(r"fmt\s*==\s*(?:2|ExpFmt::U3|LayerFmt::U3)[^{;]*u3_mask", mloop)
                    and re.search(r"fmt\s*==\s*(?:1|ExpFmt::U4|LayerFmt::U4)[^{;]*u4_mask", mloop)
                )
            )
            # Detect explicit overlap bug: same branch setting both u3_mask and u4_mask
            same_branch_overlap = bool(
                re.search(
                    r"u3_mask\s*\|=[^;]+;\s*u4_mask\s*\|=|u4_mask\s*\|=[^;]+;\s*u3_mask\s*\|=",
                    mloop,
                )
            )
            if same_branch_overlap or not has_mutex_branch:
                add(
                    "R5_DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER",
                    "`u3_mask` and `u4_mask` construction must be mutually exclusive (zero bit overlap)",
                )

    clear_m = re.search(r"(?:gm::)?imma_clear_u4_experts\s*\(\s*e\s*\)\s*;", tail)
    reg_matches = list(re.finditer(r"(?:gm::)?imma_register_u4_experts\s*\(", tail))
    if not clear_m:
        add(
            "R5_DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER",
            "Missing idempotent `gm::imma_clear_u4_experts(e);` before registration",
        )
    if not reg_matches:
        add("R5_DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER", "Missing `gm::imma_register_u4_experts(...)`")
    elif clear_m and clear_m.start() > reg_matches[0].start():
        add(
            "R5_DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER",
            "Ordering bug: `imma_clear_u4_experts(e)` MUST precede `imma_register_u4_experts(...)`!",
        )

    # Check dual conditional registration (`u3_mask != 0` and `u4_mask != 0`)
    reg_region = tail[clear_m.start() :] if clear_m else tail
    u3_if_m = re.search(r"if\s*\(\s*u3_mask\s*(?:!=\s*0u?)?\s*\)", reg_region)
    u4_if_m = re.search(r"if\s*\(\s*u4_mask\s*(?:!=\s*0u?)?\s*\)", reg_region)
    if not u3_if_m or not u4_if_m:
        add(
            "R5_DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER",
            "Must conditionally register BOTH `if (u3_mask != 0)` and `if (u4_mask != 0)`",
        )
    else:
        # Case A: Dual explicit blocks each calling `imma_register_u4_experts`
        if len(reg_matches) >= 2:
            u3_blk = extract_brace_block(reg_region, u3_if_m.group(0), u3_if_m.start()) or ""
            u4_blk = extract_brace_block(reg_region, u4_if_m.group(0), u4_if_m.start()) or ""
            for pat, desc in (
                (r"\.is_u3\s*=\s*true\s*;", "u3 info.is_u3 = true"),
                (r"\.up_off\s*=\s*u3_gate_bytes\s*;", "u3 info.up_off = u3_gate_bytes"),
                (r"\.down_off\s*=\s*u3_gate_bytes\s*\+\s*u3_up_bytes\s*;", "u3 info.down_off = u3_gate_bytes + u3_up_bytes"),
                (r"\.gu_scales_off\s*=\s*(?:gm::)?imma_u3_meta_off\s*\(\s*n_embd\s*,\s*n_ff\s*\)", "u3 gu_scales_off"),
                (r"\.gu_wsums_off\s*=\s*0u?\s*;", "u3 gu_wsums_off = 0"),
                (r"\.d_scales_off\s*=\s*(?:gm::)?imma_u3_meta_off\s*\(\s*n_ff\s*,\s*n_embd\s*\)", "u3 d_scales_off"),
                (r"\.d_wsums_off\s*=\s*0u?\s*;", "u3 d_wsums_off = 0"),
                (r"\.slot_bytes\s*=\s*u3_slot_bytes\s*;", "u3 slot_bytes = u3_slot_bytes"),
                (r"\.layer_mask\s*=\s*u3_mask\s*;", "u3 layer_mask = u3_mask"),
                (r"imma_register_u4_experts\s*\(", "u3 register call"),
            ):
                if not re.search(pat, u3_blk):
                    add("R5_DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER", f"U3 registration block missing `{desc}`")
            for pat, desc in (
                (r"\.is_u3\s*=\s*false\s*;", "u4 info.is_u3 = false"),
                (r"\.up_off\s*=\s*gate_bytes\s*;", "u4 info.up_off = gate_bytes"),
                (r"\.down_off\s*=\s*gate_bytes\s*\+\s*up_bytes\s*;", "u4 info.down_off = gate_bytes + up_bytes"),
                (r"\.gu_scales_off\s*=\s*(?:gm::)?imma_u4_scales_off\s*\(\s*n_embd\s*,\s*n_ff\s*\)", "u4 gu_scales_off"),
                (r"\.gu_wsums_off\s*=\s*(?:gm::)?imma_u4_wsums_off\s*\(\s*n_embd\s*,\s*n_ff\s*\)", "u4 gu_wsums_off"),
                (r"\.d_scales_off\s*=\s*(?:gm::)?imma_u4_scales_off\s*\(\s*n_ff\s*,\s*n_embd\s*\)", "u4 d_scales_off"),
                (r"\.d_wsums_off\s*=\s*(?:gm::)?imma_u4_wsums_off\s*\(\s*n_ff\s*,\s*n_embd\s*\)", "u4 d_wsums_off"),
                (r"\.slot_bytes\s*=\s*u4_slot_bytes\s*;", "u4 slot_bytes = u4_slot_bytes"),
                (r"\.layer_mask\s*=\s*u4_mask\s*;", "u4 layer_mask = u4_mask"),
                (r"imma_register_u4_experts\s*\(", "u4 register call"),
            ):
                if not re.search(pat, u4_blk):
                    add("R5_DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER", f"U4 registration block missing `{desc}`")
        else:
            # Case B: Single helper lambda invoked under both `if (u3_mask)` and `if (u4_mask)`
            for pat, desc in (
                (r"\.up_off\s*=\s*\w+\s*\?\s*u3_gate_bytes\s*:\s*gate_bytes\s*;", "ternary up_off"),
                (
                    r"\.down_off\s*=\s*\w+\s*\?\s*\(?\s*u3_gate_bytes\s*\+\s*u3_up_bytes\s*\)?\s*:\s*\(?\s*gate_bytes\s*\+\s*up_bytes\s*\)?\s*;",
                    "ternary down_off",
                ),
                (
                    r"\.gu_scales_off\s*=\s*\w+\s*\?\s*(?:gm::)?imma_u3_meta_off\s*\(\s*n_embd\s*,\s*n_ff\s*\)\s*:\s*(?:gm::)?imma_u4_scales_off\s*\(\s*n_embd\s*,\s*n_ff\s*\)",
                    "ternary gu_scales_off",
                ),
                (
                    r"\.gu_wsums_off\s*=\s*\w+\s*\?\s*0u?\s*:\s*(?:gm::)?imma_u4_wsums_off\s*\(\s*n_embd\s*,\s*n_ff\s*\)",
                    "ternary gu_wsums_off",
                ),
                (
                    r"\.d_scales_off\s*=\s*\w+\s*\?\s*(?:gm::)?imma_u3_meta_off\s*\(\s*n_ff\s*,\s*n_embd\s*\)\s*:\s*(?:gm::)?imma_u4_scales_off\s*\(\s*n_ff\s*,\s*n_embd\s*\)",
                    "ternary d_scales_off",
                ),
                (
                    r"\.d_wsums_off\s*=\s*\w+\s*\?\s*0u?\s*:\s*(?:gm::)?imma_u4_wsums_off\s*\(\s*n_ff\s*,\s*n_embd\s*\)",
                    "ternary d_wsums_off",
                ),
                (r"\.slot_bytes\s*=\s*\w+\s*\?\s*u3_slot_bytes\s*:\s*u4_slot_bytes\s*;", "ternary slot_bytes"),
                (r"if\s*\(\s*u3_mask\s*(?:!=\s*0u?)?\s*\)\s*(?:\{?\s*)?\w+\s*\(\s*true\s*,\s*u3_mask\s*\)", "invoke helper(true, u3_mask)"),
                (r"if\s*\(\s*u4_mask\s*(?:!=\s*0u?)?\s*\)\s*(?:\{?\s*)?\w+\s*\(\s*false\s*,\s*u4_mask\s*\)", "invoke helper(false, u4_mask)"),
            ):
                if not re.search(pat, reg_region):
                    add("R5_DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER", f"Helper registration missing `{desc}`")

    # ------------------------------------------------------------------
    # R6: TRADE_SIZES_AND_MAX_SLOT_BYTES_MIXED
    # ------------------------------------------------------------------
    for pat, desc in (
        (r"trade_sizes\.push_back\s*\(\s*\w+\.slot_bytes\s*\)", "trade_sizes.push_back(p.slot_bytes)"),
        (r"max_slot_bytes\s*=\s*std::max\s*\(\s*max_slot_bytes\s*,\s*\w+\.slot_bytes\s*\)", "max_slot_bytes = std::max(max_slot_bytes, p.slot_bytes)"),
        (r"e->slot_max_\s*=\s*max_slot_bytes\s*;", "e->slot_max_ = max_slot_bytes"),
        (r"e->n_trade_\s*=\s*int\s*\(\s*trade_sizes\.size\s*\(\s*\)\s*\)\s*;", "e->n_trade_ = int(trade_sizes.size())"),
        (r"host_batch\s*\(\s*size_t\s*\(\s*kBatchExperts\s*\)\s*\*\s*max_slot_bytes\s*\)", "host_batch(kBatchExperts * max_slot_bytes)"),
        (r"L\.trade\s*=\s*int\s*\(\s*std::find\s*\(\s*trade_sizes\.begin", "L.trade = index in trade_sizes"),
    ):
        if not re.search(pat, tail):
            add("R6_TRADE_SIZES_AND_MAX_SLOT_BYTES_MIXED", f"Missing mixed-slot safety contract `{desc}`")

    return vs


# ============================================================================
# Part 3: Two Heterogeneous Valid Golden Styles for Closed-Loop Meta-QA
# ============================================================================

GOLDEN_STYLE_A = r"""
void musa_fill_expert_cache(Engine* e) {
    const int n_embd = e->n_embd_;
    const int n_ff = e->n_ff_exp_;
    const int n_exp = e->n_expert_;
    const size_t gate_bytes = gm::imma_u4_align256(gm::imma_u4_bytes(n_embd, n_ff));
    const size_t up_bytes = gate_bytes;
    const size_t down_bytes = gm::imma_u4_align256(gm::imma_u4_bytes(n_ff, n_embd));
    const size_t u4_slot_bytes = gm::imma_u4_align256(gate_bytes + up_bytes + down_bytes) + 256u;
    static const bool u3_experts_on = [] {
        const char* v = std::getenv("HERD_MUSA_U3_EXPERTS");
        return v && v[0] == '1';
    }();
    static const bool u3_experts_main_only = [] {
        const char* v = std::getenv("HERD_MUSA_U3_EXPERTS");
        return v && (std::strcmp(v, "main") == 0 || std::strcmp(v, "MAIN") == 0);
    }();
    const bool u3_eligible = (n_embd == 2048) && (n_ff == 512) &&
                             gm::imma_u3_eligible_shape(n_embd, n_ff) &&
                             gm::imma_u3_eligible_shape(n_ff, n_embd);
    const size_t u3_gate_bytes = u3_eligible ? gm::imma_u4_align256(gm::imma_u3_bytes(n_embd, n_ff)) : size_t(0);
    const size_t u3_up_bytes = u3_gate_bytes;
    const size_t u3_down_bytes = u3_eligible ? gm::imma_u4_align256(gm::imma_u3_bytes(n_ff, n_embd)) : size_t(0);
    const size_t u3_slot_bytes = u3_eligible
        ? (gm::imma_u4_align256(u3_gate_bytes + u3_up_bytes + u3_down_bytes) + 256u)
        : size_t(0);

    struct LayerPlan {
        int il;
        uint8_t fmt; // 0=native, 1=U4, 2=U3
        bool raw_ok;
        size_t raw_slot_bytes;
        size_t slot_bytes;
    };
    std::vector<LayerPlan> plans;
    size_t need_total = 0;
    int u3_layers = 0;
    int u4_layers = 0;
    int native_layers = 0;
    for (int il = 0; il < int(e->layers_.size()); ++il) {
        const Layer& L = e->layers_[size_t(il)];
        if (!L.moe) continue;
        const bool want_u3 = u3_eligible && (u3_experts_on || (u3_experts_main_only && il < e->n_layer_));
        const uint8_t fmt = want_u3 ? uint8_t(2) : uint8_t(1);
        const size_t sb = (fmt == 2) ? u3_slot_bytes : u4_slot_bytes;
        plans.push_back({il, fmt, raw_ok, raw_slot, sb});
        need_total += size_t(n_exp) * sb;
        if (fmt == 2) ++u3_layers;
        else ++u4_layers;
    }

    if (need_total > budget) {
        for (int idx = int(plans.size()) - 1; idx >= 0 && need_total > budget; --idx) {
            auto& p = plans[size_t(idx)];
            const size_t cur_layer_bytes = size_t(n_exp) * p.slot_bytes;
            const size_t raw_layer_bytes = size_t(n_exp) * p.raw_slot_bytes;
            if (!p.raw_ok || raw_layer_bytes >= cur_layer_bytes) continue;
            if (p.fmt == 2) --u3_layers;
            else if (p.fmt == 1) --u4_layers;
            p.fmt = 0;
            p.slot_bytes = p.raw_slot_bytes;
            need_total -= (cur_layer_bytes - raw_layer_bytes);
            ++native_layers;
        }
    }
    if ((u3_layers + u4_layers) <= 0 || need_total > budget) {
        original_fill_expert_cache(e);
        return;
    }

    uint64_t u3_mask = 0;
    uint64_t u4_mask = 0;
    std::vector<size_t> trade_sizes;
    size_t max_slot_bytes = 0;
    for (const auto& p : plans) {
        if (p.fmt == 2) u3_mask |= (uint64_t(1) << unsigned(p.il));
        else if (p.fmt == 1) u4_mask |= (uint64_t(1) << unsigned(p.il));
        if (std::find(trade_sizes.begin(), trade_sizes.end(), p.slot_bytes) == trade_sizes.end()) {
            trade_sizes.push_back(p.slot_bytes);
        }
        max_slot_bytes = std::max(max_slot_bytes, p.slot_bytes);
    }

    e->slot_max_ = max_slot_bytes;
    e->n_trade_ = int(trade_sizes.size());
    std::vector<uint8_t> host_batch(size_t(kBatchExperts) * max_slot_bytes);

    for (const auto& plan : plans) {
        Layer& L = e->layers_[size_t(plan.il)];
        const size_t sb = plan.slot_bytes;
        L.slot_bytes = sb;
        L.trade = int(std::find(trade_sizes.begin(), trade_sizes.end(), sb) - trade_sizes.begin());
        if (plan.fmt == 2) {
            gm::imma_pack_u3_moe_gu_rows(tmp.data(), dst, n_embd, n_ff, 0, n_ff);
            gm::imma_pack_u3_moe_gu_rows(tmp.data(), dst + u3_gate_bytes, n_embd, n_ff, 0, n_ff);
            gm::imma_pack_u3_moe_down_rows(tmp.data(), dst + u3_gate_bytes + u3_up_bytes, n_ff, n_embd, 0, n_embd);
        } else if (plan.fmt == 1) {
            gm::imma_pack_u4_rows(tmp.data(), dst, n_embd, n_ff, 0, n_ff);
            gm::imma_pack_u4_rows(tmp.data(), dst + gate_bytes, n_embd, n_ff, 0, n_ff);
            gm::imma_pack_u4_rows(tmp.data(), dst + gate_bytes + up_bytes, n_ff, n_embd, 0, n_embd);
        }
    }

    for (const auto& plan : plans) {
        Layer& L = e->layers_[size_t(plan.il)];
        if (plan.fmt != 0 || native_ok) {
            L.card = 1;
        }
    }

    gm::imma_clear_u4_experts(e);
    if (u3_mask != 0) {
        gm::ImmaU4ExpertLayer info{};
        info.engine_key = e;
        info.n_embd = n_embd;
        info.n_ff = n_ff;
        info.n_expert = n_exp;
        info.gate_off = 0;
        info.up_off = u3_gate_bytes;
        info.down_off = u3_gate_bytes + u3_up_bytes;
        info.gu_scales_off = gm::imma_u3_meta_off(n_embd, n_ff);
        info.gu_wsums_off = 0u;
        info.d_scales_off = gm::imma_u3_meta_off(n_ff, n_embd);
        info.d_wsums_off = 0u;
        info.slot_bytes = u3_slot_bytes;
        info.layer_mask = u3_mask;
        info.is_u3 = true;
        gm::imma_register_u4_experts(info);
    }
    if (u4_mask != 0) {
        gm::ImmaU4ExpertLayer info{};
        info.engine_key = e;
        info.n_embd = n_embd;
        info.n_ff = n_ff;
        info.n_expert = n_exp;
        info.gate_off = 0;
        info.up_off = gate_bytes;
        info.down_off = gate_bytes + up_bytes;
        info.gu_scales_off = gm::imma_u4_scales_off(n_embd, n_ff);
        info.gu_wsums_off = gm::imma_u4_wsums_off(n_embd, n_ff);
        info.d_scales_off = gm::imma_u4_scales_off(n_ff, n_embd);
        info.d_wsums_off = gm::imma_u4_wsums_off(n_ff, n_embd);
        info.slot_bytes = u4_slot_bytes;
        info.layer_mask = u4_mask;
        info.is_u3 = false;
        gm::imma_register_u4_experts(info);
    }
}
"""

GOLDEN_STYLE_B = r"""
void musa_fill_expert_cache(Engine* e) {
    const int n_embd = e->n_embd_;
    const int n_ff = e->n_ff_exp_;
    const int n_exp = e->n_expert_;
    const size_t gate_bytes = gm::imma_u4_align256(gm::imma_u4_bytes(n_embd, n_ff));
    const size_t up_bytes = gate_bytes;
    const size_t down_bytes = gm::imma_u4_align256(gm::imma_u4_bytes(n_ff, n_embd));
    const size_t u4_slot_bytes = gm::imma_u4_align256(gate_bytes + up_bytes + down_bytes) + 256u;
    static const bool u3_experts_on = [] {
        const char* v = std::getenv("HERD_MUSA_U3_EXPERTS");
        return v && std::strcmp(v, "1") == 0;
    }();
    static const bool u3_main_only = [] {
        const char* v = std::getenv("HERD_MUSA_U3_EXPERTS");
        return v && strcasecmp(v, "main") == 0;
    }();
    const bool can_u3 = (n_embd == 2048) && (n_ff == 512) &&
                        gm::imma_u3_eligible_shape(n_embd, n_ff) &&
                        gm::imma_u3_eligible_shape(n_ff, n_embd);
    const size_t u3_gate_bytes = can_u3 ? gm::imma_u4_align256(gm::imma_u3_bytes(n_embd, n_ff)) : 0u;
    const size_t u3_up_bytes = u3_gate_bytes;
    const size_t u3_down_bytes = can_u3 ? gm::imma_u4_align256(gm::imma_u3_bytes(n_ff, n_embd)) : 0u;
    const size_t u3_slot_bytes = can_u3 ? (gm::imma_u4_align256(u3_gate_bytes + u3_up_bytes + u3_down_bytes) + 256u) : 0u;

    enum class ExpFmt : uint8_t { Native = 0, U4 = 1, U3 = 2 };
    struct LayerPlan {
        int il;
        ExpFmt fmt;
        bool raw_ok;
        size_t raw_slot_bytes;
        size_t slot_bytes;
    };
    std::vector<LayerPlan> plans;
    size_t need_total = 0;
    int u3_layers = 0, u4_layers = 0, native_layers = 0;
    for (int il = 0; il < int(e->layers_.size()); ++il) {
        const Layer& L = e->layers_[size_t(il)];
        if (!L.moe) continue;
        const ExpFmt f = (can_u3 && (u3_experts_on || (u3_main_only && il < e->n_layer_)))
            ? ExpFmt::U3 : ExpFmt::U4;
        const size_t slot = (f == ExpFmt::U3) ? u3_slot_bytes : u4_slot_bytes;
        plans.push_back({il, f, raw_ok, raw_slot, slot});
        need_total += size_t(n_exp) * slot;
        if (f == ExpFmt::U3) ++u3_layers; else ++u4_layers;
    }

    if (need_total > budget) {
        for (int idx = int(plans.size()) - 1; idx >= 0 && need_total > budget; --idx) {
            auto& p = plans[size_t(idx)];
            const size_t cur_bytes = p.slot_bytes * size_t(n_exp);
            const size_t raw_bytes = p.raw_slot_bytes * size_t(n_exp);
            if (!p.raw_ok || raw_bytes >= cur_bytes) continue;
            if (p.fmt == ExpFmt::U3) u3_layers--;
            else if (p.fmt == ExpFmt::U4) u4_layers--;
            p.fmt = ExpFmt::Native;
            p.slot_bytes = p.raw_slot_bytes;
            need_total -= (cur_bytes - raw_bytes);
            ++native_layers;
        }
    }
    if ((u3_layers + u4_layers) <= 0 || need_total > budget) {
        original_fill_expert_cache(e);
        return;
    }

    uint64_t u3_mask = 0, u4_mask = 0;
    std::vector<size_t> trade_sizes;
    size_t max_slot_bytes = 0;
    for (const auto& p : plans) {
        switch (p.fmt) {
            case ExpFmt::U3: u3_mask |= (uint64_t(1) << unsigned(p.il)); break;
            case ExpFmt::U4: u4_mask |= (uint64_t(1) << unsigned(p.il)); break;
            default: break;
        }
        if (std::find(trade_sizes.begin(), trade_sizes.end(), p.slot_bytes) == trade_sizes.end()) {
            trade_sizes.push_back(p.slot_bytes);
        }
        max_slot_bytes = std::max(max_slot_bytes, p.slot_bytes);
    }

    e->slot_max_ = max_slot_bytes;
    e->n_trade_ = int(trade_sizes.size());
    std::vector<uint8_t> host_batch(size_t(kBatchExperts) * max_slot_bytes);

    for (const auto& plan : plans) {
        Layer& L = e->layers_[size_t(plan.il)];
        const size_t sb = plan.slot_bytes;
        L.slot_bytes = sb;
        L.trade = int(std::find(trade_sizes.begin(), trade_sizes.end(), sb) - trade_sizes.begin());
        if (plan.fmt != ExpFmt::Native) {
            const bool is_u3 = (plan.fmt == ExpFmt::U3);
            if (is_u3) {
                gm::imma_pack_u3_moe_gu_rows(tmp.data(), dst, n_embd, n_ff, 0, n_ff);
                gm::imma_pack_u3_moe_gu_rows(tmp.data(), dst + u3_gate_bytes, n_embd, n_ff, 0, n_ff);
                gm::imma_pack_u3_moe_down_rows(tmp.data(), dst + u3_gate_bytes + u3_up_bytes, n_ff, n_embd, 0, n_embd);
            } else {
                gm::imma_pack_u4_rows(tmp.data(), dst, n_embd, n_ff, 0, n_ff);
                gm::imma_pack_u4_rows(tmp.data(), dst + gate_bytes, n_embd, n_ff, 0, n_ff);
                gm::imma_pack_u4_rows(tmp.data(), dst + gate_bytes + up_bytes, n_ff, n_embd, 0, n_embd);
            }
        }
    }

    for (const auto& plan : plans) {
        Layer& L = e->layers_[size_t(plan.il)];
        if (plan.fmt == ExpFmt::U3 || plan.fmt == ExpFmt::U4 || native_ok) {
            L.card = 1;
        }
    }

    gm::imma_clear_u4_experts(e);
    auto register_fmt = [&](bool is_u3, uint64_t mask) {
        gm::ImmaU4ExpertLayer info{};
        info.engine_key = e;
        info.n_embd = n_embd;
        info.n_ff = n_ff;
        info.n_expert = n_exp;
        info.gate_off = 0;
        info.up_off = is_u3 ? u3_gate_bytes : gate_bytes;
        info.down_off = is_u3 ? (u3_gate_bytes + u3_up_bytes) : (gate_bytes + up_bytes);
        info.gu_scales_off = is_u3 ? gm::imma_u3_meta_off(n_embd, n_ff) : gm::imma_u4_scales_off(n_embd, n_ff);
        info.gu_wsums_off = is_u3 ? 0u : gm::imma_u4_wsums_off(n_embd, n_ff);
        info.d_scales_off = is_u3 ? gm::imma_u3_meta_off(n_ff, n_embd) : gm::imma_u4_scales_off(n_ff, n_embd);
        info.d_wsums_off = is_u3 ? 0u : gm::imma_u4_wsums_off(n_ff, n_embd);
        info.slot_bytes = is_u3 ? u3_slot_bytes : u4_slot_bytes;
        info.layer_mask = mask;
        info.is_u3 = is_u3;
        gm::imma_register_u4_experts(info);
    };
    if (u3_mask != 0) register_fmt(true, u3_mask);
    if (u4_mask != 0) register_fmt(false, u4_mask);
}
"""

GOLDEN_STYLE_C = r"""
void musa_fill_expert_cache(Engine* e) {
    const int n_embd = e->n_embd_;
    const int n_ff = e->n_ff_exp_;
    const int n_exp = e->n_expert_;
    const size_t gate_bytes = gm::imma_u4_align256(gm::imma_u4_bytes(n_embd, n_ff));
    const size_t up_bytes = gate_bytes;
    const size_t down_bytes = gm::imma_u4_align256(gm::imma_u4_bytes(n_ff, n_embd));
    const size_t u4_slot_bytes = gm::imma_u4_align256(gate_bytes + up_bytes + down_bytes) + 256u;
    static const bool u3_experts_on = [] {
        const char* v = std::getenv("HERD_MUSA_U3_EXPERTS");
        return v && v[0] == '1';
    }();
    static const bool u3_experts_main_only = [] {
        const char* v = std::getenv("HERD_MUSA_U3_EXPERTS");
        return v && (std::strcmp(v, "main") == 0 || std::strcmp(v, "MAIN") == 0);
    }();
    const bool u3_eligible = (n_embd == 2048) && (n_ff == 512) &&
                             gm::imma_u3_eligible_shape(n_embd, n_ff) &&
                             gm::imma_u3_eligible_shape(n_ff, n_embd);
    const size_t u3_gate_bytes = u3_eligible ? gm::imma_u4_align256(gm::imma_u3_bytes(n_embd, n_ff)) : 0u;
    const size_t u3_up_bytes = u3_gate_bytes;
    const size_t u3_down_bytes = u3_eligible ? gm::imma_u4_align256(gm::imma_u3_bytes(n_ff, n_embd)) : 0u;
    const size_t u3_slot_bytes = u3_eligible
        ? (gm::imma_u4_align256(u3_gate_bytes + u3_up_bytes + u3_down_bytes) + 256u)
        : 0u;

    constexpr uint8_t kFmtNative = 0;
    constexpr uint8_t kFmtU4 = 1;
    constexpr uint8_t kFmtU3 = 2;
    struct LayerPlan {
        int il;
        uint8_t fmt;
        bool raw_ok;
        size_t raw_slot_bytes;
        size_t slot_bytes;
    };
    std::vector<LayerPlan> plans;
    size_t need_total = 0;
    int u3_layers = 0, u4_layers = 0, native_layers = 0;
    for (int il = 0; il < int(e->layers_.size()); ++il) {
        const Layer& L = e->layers_[size_t(il)];
        if (!L.moe) continue;
        const uint8_t fmt = (u3_eligible && (u3_experts_on || (u3_experts_main_only && il < e->n_layer_)))
            ? kFmtU3 : kFmtU4;
        const size_t sb = (fmt == kFmtU3) ? u3_slot_bytes : u4_slot_bytes;
        plans.push_back({il, fmt, raw_ok, raw_slot, sb});
        need_total += size_t(n_exp) * sb;
        if (fmt == kFmtU3) ++u3_layers;
        else ++u4_layers;
    }

    if (need_total > budget) {
        for (int idx = int(plans.size()) - 1; idx >= 0 && need_total > budget; --idx) {
            auto& p = plans[size_t(idx)];
            const size_t cur_layer_bytes = size_t(n_exp) * p.slot_bytes;
            const size_t raw_layer_bytes = size_t(n_exp) * p.raw_slot_bytes;
            if (!p.raw_ok || raw_layer_bytes >= cur_layer_bytes) continue;
            if (p.fmt == kFmtU3) --u3_layers;
            else if (p.fmt == kFmtU4) --u4_layers;
            p.fmt = kFmtNative;
            p.slot_bytes = p.raw_slot_bytes;
            need_total -= (cur_layer_bytes - raw_layer_bytes);
            ++native_layers;
        }
    }
    if ((u3_layers + u4_layers) <= 0 || need_total > budget) {
        original_fill_expert_cache(e);
        return;
    }

    uint64_t u3_mask = 0, u4_mask = 0;
    std::vector<size_t> trade_sizes;
    size_t max_slot_bytes = 0;
    for (const auto& p : plans) {
        if (p.fmt == kFmtU3) u3_mask |= (uint64_t(1) << unsigned(p.il));
        else if (p.fmt == kFmtU4) u4_mask |= (uint64_t(1) << unsigned(p.il));
        if (std::find(trade_sizes.begin(), trade_sizes.end(), p.slot_bytes) == trade_sizes.end()) {
            trade_sizes.push_back(p.slot_bytes);
        }
        max_slot_bytes = std::max(max_slot_bytes, p.slot_bytes);
    }

    e->slot_max_ = max_slot_bytes;
    e->n_trade_ = int(trade_sizes.size());
    std::vector<uint8_t> host_batch(size_t(kBatchExperts) * max_slot_bytes);

    for (const auto& plan : plans) {
        Layer& L = e->layers_[size_t(plan.il)];
        const size_t sb = plan.slot_bytes;
        L.slot_bytes = sb;
        L.trade = int(std::find(trade_sizes.begin(), trade_sizes.end(), sb) - trade_sizes.begin());
        if (plan.fmt != kFmtNative) {
            const bool layer_is_u3 = (plan.fmt == kFmtU3);
            const size_t l_gate_bytes = layer_is_u3 ? u3_gate_bytes : gate_bytes;
            const size_t l_up_bytes = layer_is_u3 ? u3_up_bytes : up_bytes;
            if (layer_is_u3) gm::imma_pack_u3_moe_gu_rows(tmp.data(), dst, n_embd, n_ff, 0, n_ff);
            else gm::imma_pack_u4_rows(tmp.data(), dst, n_embd, n_ff, 0, n_ff);
            if (layer_is_u3) gm::imma_pack_u3_moe_gu_rows(tmp.data(), dst + l_gate_bytes, n_embd, n_ff, 0, n_ff);
            else gm::imma_pack_u4_rows(tmp.data(), dst + l_gate_bytes, n_embd, n_ff, 0, n_ff);
            if (layer_is_u3) gm::imma_pack_u3_moe_down_rows(tmp.data(), dst + l_gate_bytes + l_up_bytes, n_ff, n_embd, 0, n_embd);
            else gm::imma_pack_u4_rows(tmp.data(), dst + l_gate_bytes + l_up_bytes, n_ff, n_embd, 0, n_embd);
        }
    }

    for (const auto& plan : plans) {
        Layer& L = e->layers_[size_t(plan.il)];
        if (plan.fmt != kFmtNative || native_ok) {
            L.card = 1;
        }
    }

    gm::imma_clear_u4_experts(e);
    if (u3_mask != 0) {
        gm::ImmaU4ExpertLayer info_u3{};
        info_u3.engine_key = e;
        info_u3.n_embd = n_embd;
        info_u3.n_ff = n_ff;
        info_u3.n_expert = n_exp;
        info_u3.gate_off = 0;
        info_u3.up_off = u3_gate_bytes;
        info_u3.down_off = u3_gate_bytes + u3_up_bytes;
        info_u3.gu_scales_off = gm::imma_u3_meta_off(n_embd, n_ff);
        info_u3.gu_wsums_off = 0u;
        info_u3.d_scales_off = gm::imma_u3_meta_off(n_ff, n_embd);
        info_u3.d_wsums_off = 0u;
        info_u3.slot_bytes = u3_slot_bytes;
        info_u3.layer_mask = u3_mask;
        info_u3.is_u3 = true;
        gm::imma_register_u4_experts(info_u3);
    }
    if (u4_mask != 0) {
        gm::ImmaU4ExpertLayer info_u4{};
        info_u4.engine_key = e;
        info_u4.n_embd = n_embd;
        info_u4.n_ff = n_ff;
        info_u4.n_expert = n_exp;
        info_u4.gate_off = 0;
        info_u4.up_off = gate_bytes;
        info_u4.down_off = gate_bytes + up_bytes;
        info_u4.gu_scales_off = gm::imma_u4_scales_off(n_embd, n_ff);
        info_u4.gu_wsums_off = gm::imma_u4_wsums_off(n_embd, n_ff);
        info_u4.d_scales_off = gm::imma_u4_scales_off(n_ff, n_embd);
        info_u4.d_wsums_off = gm::imma_u4_wsums_off(n_ff, n_embd);
        info_u4.slot_bytes = u4_slot_bytes;
        info_u4.layer_mask = u4_mask;
        info_u4.is_u3 = false;
        gm::imma_register_u4_experts(info_u4);
    }
}
"""


# ============================================================================
# Part 4: Unit Test Suite (CCT Tables + Adversarial Counterexamples + Meta-QA + Live Repo)
# ============================================================================

def _qwen4_gpu0_layers(split: int) -> list[LayerSpec]:
    return [LayerSpec(il=il) for il in range(split)]


def _qwen4_gpu1_layers(split: int, n_layer: int = 40) -> list[LayerSpec]:
    # blk.split..39 (main) + blk.40 (draft)
    return [LayerSpec(il=il) for il in range(split, n_layer + 1)]


class TestWaveM10B1U3MainOnlySplit(unittest.TestCase):
    """Constrained Combinatorial Testing & Meta-QA for Wave M10-B Part 1."""

    # ------------------------------------------------------------------
    # Test 1: R7 Exact Byte & VRAM Saving Accounting (Qwen4-35B-A3B)
    # ------------------------------------------------------------------
    def test_01_r7_exact_byte_and_vram_saving_oracle(self) -> None:
        n_embd, n_ff, n_exp, n_layer = 2048, 512, 256, 40

        u4_gate = imma_u4_align256(imma_u4_bytes(n_embd, n_ff))
        u4_down = imma_u4_align256(imma_u4_bytes(n_ff, n_embd))
        u4_slot = imma_u4_align256(u4_gate * 2 + u4_down) + 256
        u4_layer = n_exp * u4_slot

        u3_gate = imma_u4_align256(imma_u3_bytes(n_embd, n_ff))
        u3_down = imma_u4_align256(imma_u3_bytes(n_ff, n_embd))
        u3_slot = imma_u4_align256(u3_gate * 2 + u3_down) + 256
        u3_layer = n_exp * u3_slot

        self.assertEqual(u4_gate, 528_384)
        self.assertEqual(u4_down, 540_672)
        self.assertEqual(u4_slot, 1_597_696)
        self.assertEqual(u4_layer, 409_010_176)  # 390.0625 MiB

        self.assertEqual(u3_gate, 409_600)
        self.assertEqual(u3_down, 409_600)
        self.assertEqual(u3_slot, 1_229_056)
        self.assertEqual(u3_layer, 314_638_336)  # 300.0625 MiB

        layer_saving_bytes = u4_layer - u3_layer
        self.assertEqual(layer_saving_bytes, 90 * MIB)  # exact 90.0000 MiB/layer
        bw_saving_pct = (layer_saving_bytes / u4_layer) * 100.0
        self.assertAlmostEqual(bw_saving_pct, 23.073225, places=4)

        # Verify across split in {21, 22, 23}: dual-GPU total main saving == exact 3,600 MiB
        # and blk.40 stays strictly U4 in `main` mode!
        ample_budget = 16 * 1024 * MIB
        for split in (21, 22, 23):
            reg = ExpertRegistryModel()
            out0_u4 = simulate_musa_fill_expert_cache(
                env_val=None, n_embd=n_embd, n_ff=n_ff, n_exp=n_exp, n_layer=n_layer,
                layers=_qwen4_gpu0_layers(split), budget=ample_budget, registry=reg, engine_key="gpu0",
            )
            out1_u4 = simulate_musa_fill_expert_cache(
                env_val=None, n_embd=n_embd, n_ff=n_ff, n_exp=n_exp, n_layer=n_layer,
                layers=_qwen4_gpu1_layers(split), budget=ample_budget, registry=reg, engine_key="gpu1",
            )
            out0_main = simulate_musa_fill_expert_cache(
                env_val="main", n_embd=n_embd, n_ff=n_ff, n_exp=n_exp, n_layer=n_layer,
                layers=_qwen4_gpu0_layers(split), budget=ample_budget, registry=reg, engine_key="gpu0",
            )
            out1_main = simulate_musa_fill_expert_cache(
                env_val="main", n_embd=n_embd, n_ff=n_ff, n_exp=n_exp, n_layer=n_layer,
                layers=_qwen4_gpu1_layers(split), budget=ample_budget, registry=reg, engine_key="gpu1",
            )

            # GPU0: all split layers U3, zero U4, MUST NOT fall back!
            self.assertFalse(out0_main.fallback)
            self.assertEqual((out0_main.u3_layers, out0_main.u4_layers), (split, 0))
            self.assertEqual(out0_main.u3_mask & out0_main.u4_mask, 0)
            self.assertEqual(out0_main.trade_sizes, (u3_slot,))
            self.assertEqual(out0_main.registered_count, 1)

            # GPU1: (40 - split) main layers U3 + blk.40 U4; dual entries, mixed trade_sizes, max=u4_slot
            self.assertFalse(out1_main.fallback)
            self.assertEqual((out1_main.u3_layers, out1_main.u4_layers), (40 - split, 1))
            self.assertEqual(out1_main.u3_mask & out1_main.u4_mask, 0)
            self.assertEqual(out1_main.u4_mask, 1 << 40)
            self.assertEqual(out1_main.trade_sizes, (u3_slot, u4_slot))
            self.assertEqual(out1_main.max_slot_bytes, u4_slot)
            self.assertEqual(out1_main.host_batch_bytes, K_BATCH_EXPERTS * u4_slot)
            self.assertEqual(out1_main.registered_count, 2)
            self.assertFalse(out1_main.heap_overflow_detected)

            # Lookup parity on every layer 0..40
            for il in range(split):
                ent = reg.lookup("gpu0", il)
                self.assertIsNotNone(ent)
                self.assertTrue(ent.is_u3)
                self.assertEqual(ent.slot_bytes, u3_slot)
            for il in range(split, 40):
                ent = reg.lookup("gpu1", il)
                self.assertIsNotNone(ent)
                self.assertTrue(ent.is_u3)
                self.assertEqual(ent.slot_bytes, u3_slot)
            ent40 = reg.lookup("gpu1", 40)
            self.assertIsNotNone(ent40)
            self.assertFalse(ent40.is_u3)
            self.assertEqual(ent40.slot_bytes, u4_slot)
            self.assertEqual(ent40.up_off, u4_gate)
            self.assertEqual(ent40.down_off, u4_gate * 2)

            # Exact total VRAM savings across both cards == 3,600 MiB for every split!
            saving0 = out0_u4.need_total - out0_main.need_total
            saving1 = out1_u4.need_total - out1_main.need_total
            self.assertEqual(saving0, split * 90 * MIB)
            self.assertEqual(saving1, (40 - split) * 90 * MIB)
            self.assertEqual(saving0 + saving1, 3600 * MIB)

    # ------------------------------------------------------------------
    # Test 2: Algorithm-G Constrained Combinatorial Testing (Table-Driven)
    # ------------------------------------------------------------------
    def test_02_cct_table_driven_requirement_subsets(self) -> None:
        u4_slot = 1_597_696
        u3_slot = 1_229_056
        raw_slot = 860_160
        n_exp = 256
        u4_layer = n_exp * u4_slot
        u3_layer = n_exp * u3_slot
        raw_layer = n_exp * raw_slot
        ample = 20 * 1024 * MIB

        # Table rows: (case_id, req_subset, env, shape, n_layer, layers, budget, pre_env, expected_sig)
        # Signature: (fallback, u3_cnt, u4_cnt, nat_cnt, reg_cnt, blk40_is_u3_or_none, trade_cnt, max_slot)
        cct_rows: list[tuple] = [
            # Empty/default env -> all U4 (Chesterton fence)
            (
                "C01_default_unset_gpu1_sp22",
                ("R1", "R2", "R5", "R6"),
                None, (2048, 512), 40, _qwen4_gpu1_layers(22), ample, None,
                (False, 0, 19, 0, 1, False, 1, u4_slot),
            ),
            # Explicit =0 -> all U4
            (
                "C02_env_0_gpu1_sp22",
                ("R1", "R2", "R5"),
                "0", (2048, 512), 40, _qwen4_gpu1_layers(22), ample, None,
                (False, 0, 19, 0, 1, False, 1, u4_slot),
            ),
            # Explicit =1 -> all U3 (including blk.40)
            (
                "C03_env_1_all_u3_gpu1_sp22",
                ("R1", "R2", "R5", "R6"),
                "1", (2048, 512), 40, _qwen4_gpu1_layers(22), ample, None,
                (False, 19, 0, 0, 1, True, 1, u3_slot),
            ),
            # Uppercase "MAIN" -> same as "main", GPU1 mixed U3+U4
            (
                "C04_env_MAIN_upper_gpu1_sp22",
                ("R1", "R2", "R4", "R5", "R6"),
                "MAIN", (2048, 512), 40, _qwen4_gpu1_layers(22), ample, None,
                (False, 18, 1, 0, 2, False, 2, u4_slot),
            ),
            # Malformed/prefix env strings fail closed to full U4
            (
                "C05_env_sloppy_prefix_m_rejected",
                ("R1", "R2"),
                "m", (2048, 512), 40, _qwen4_gpu1_layers(22), ample, None,
                (False, 0, 19, 0, 1, False, 1, u4_slot),
            ),
            (
                "C06_env_main2_rejected",
                ("R1", "R2"),
                "main2", (2048, 512), 40, _qwen4_gpu1_layers(22), ample, None,
                (False, 0, 19, 0, 1, False, 1, u4_slot),
            ),
            (
                "C07_env_empty_string_rejected",
                ("R1", "R2"),
                "", (2048, 512), 40, _qwen4_gpu1_layers(22), ample, None,
                (False, 0, 19, 0, 1, False, 1, u4_slot),
            ),
            # Non-2048/512 shape rejects U3 even under env="main" and env="1"
            (
                "C08_ineligible_nembd_1024_main",
                ("R1", "R2", "R5"),
                "main", (1024, 512), 40, _qwen4_gpu1_layers(22), ample, None,
                (False, 0, 19, 0, 1, False, 1,
                 imma_u4_align256(2 * imma_u4_align256(imma_u4_bytes(1024, 512)) + imma_u4_align256(imma_u4_bytes(512, 1024))) + 256),
            ),
            (
                "C09_ineligible_nff_384_env1",
                ("R1", "R2", "R5"),
                "1", (2048, 384), 40, _qwen4_gpu1_layers(22), ample, None,
                (False, 0, 19, 0, 1, False, 1,
                 imma_u4_align256(2 * imma_u4_align256(imma_u4_bytes(2048, 384)) + imma_u4_align256(imma_u4_bytes(384, 2048))) + 256),
            ),
            # Dynamic n_layer=28 (non-40 model) locks draft il=28 to U4, main 0..27 to U3
            (
                "C10_dynamic_nlayer_28_main",
                ("R2", "R5", "R6"),
                "main", (2048, 512), 28, _qwen4_gpu1_layers(20, n_layer=28), ample, None,
                (False, 8, 1, 0, 2, None, 2, u4_slot),
            ),
            # GPU0 under main: ALL U3, ZERO U4 -> MUST succeed (not false fallback!)
            (
                "C11_gpu0_all_u3_zero_u4_main",
                ("R2", "R3", "R5"),
                "main", (2048, 512), 40, _qwen4_gpu0_layers(22), ample, None,
                (False, 22, 0, 0, 1, None, 1, u3_slot),
            ),
            # Adaptive trim: tight budget trims ONLY blk.40 (U4 -> native) -> leaves 18 U3 + 0 U4 + 1 native!
            (
                "C12_trim_blk40_only_exact_u4_deduction",
                ("R2", "R3", "R5", "R6"),
                "main", (2048, 512), 40, _qwen4_gpu1_layers(22),
                18 * u3_layer + 1 * raw_layer, None,
                (False, 18, 0, 1, 1, None, 2, u3_slot),
            ),
            # Adaptive trim: trims blk.40 (U4) AND blk.39 (U3) -> exact heterogeneous deduction!
            (
                "C13_trim_heterogeneous_u4_then_u3",
                ("R2", "R3", "R5", "R6"),
                "main", (2048, 512), 40, _qwen4_gpu1_layers(22),
                17 * u3_layer + 2 * raw_layer, None,
                (False, 17, 0, 2, 1, None, 2, u3_slot),
            ),
            # Adaptive trim: blk.40 has raw_ok=False (untrimmable!) -> skips blk.40, trims blk.39 (U3)!
            # Result has ALL 3 trade sizes simultaneously: U3 + U4 + native!
            (
                "C14_trim_skip_untrimmable_blk40_3_trades",
                ("R2", "R3", "R5", "R6"),
                "main", (2048, 512), 40,
                [LayerSpec(il=il) for il in range(22, 40)] + [LayerSpec(il=40, raw_ok=False)],
                17 * u3_layer + 1 * u4_layer + 1 * raw_layer, None,
                (False, 17, 1, 1, 2, False, 3, u4_slot),
            ),
            # Adaptive trim exhausted -> all 19 trimmed -> u3+u4 == 0 -> clean fallback
            (
                "C15_trim_all_exhausted_fallback",
                ("R3", "R5"),
                "main", (2048, 512), 40, _qwen4_gpu1_layers(22),
                19 * raw_layer, None,
                (True, 0, 0, 19, 0, None, 0, 0),
            ),
            # Reentrancy: pre-populated U4 registry -> reload with "main" clears stale full-U4 entry
            (
                "C16_reentry_u4_to_main_idempotent_clear",
                ("R1", "R2", "R5"),
                "main", (2048, 512), 40, _qwen4_gpu1_layers(22), ample, "0",
                (False, 18, 1, 0, 2, False, 2, u4_slot),
            ),
            # Reentrancy: pre-populated "main" (2 entries) -> reload with "0" clears stale U3 entry!
            (
                "C17_reentry_main_to_u4_clears_stale_u3",
                ("R1", "R2", "R5"),
                "0", (2048, 512), 40, _qwen4_gpu1_layers(22), ample, "main",
                (False, 0, 19, 0, 1, False, 1, u4_slot),
            ),
            # Sparse non-MoE layers interleaved: bitmask must index by `L.il`, not dense index
            (
                "C18_sparse_non_moe_layers_bitmask_by_il",
                ("R2", "R4", "R5"),
                "main", (2048, 512), 40,
                [LayerSpec(il=37, moe=False), LayerSpec(il=38, moe=True),
                 LayerSpec(il=39, moe=False), LayerSpec(il=40, moe=True)],
                ample, None,
                (False, 1, 1, 0, 2, False, 2, u4_slot),
            ),
        ]

        for cid, _subset, env, (ne, nf), n_layer, layers, budget, pre_env, expected in cct_rows:
            with self.subTest(case=cid):
                reg = ExpertRegistryModel()
                if pre_env is not None:
                    simulate_musa_fill_expert_cache(
                        env_val=pre_env, n_embd=ne, n_ff=nf, n_exp=n_exp,
                        n_layer=n_layer, layers=layers, budget=ample, registry=reg,
                    )
                out = simulate_musa_fill_expert_cache(
                    env_val=env, n_embd=ne, n_ff=nf, n_exp=n_exp,
                    n_layer=n_layer, layers=layers, budget=budget, registry=reg,
                )
                ent40 = reg.lookup("eng0", 40) if not out.fallback else None
                blk40_flag = None if ent40 is None else ent40.is_u3
                sig = (
                    out.fallback,
                    out.u3_layers,
                    out.u4_layers,
                    out.native_layers,
                    out.registered_count,
                    blk40_flag,
                    len(out.trade_sizes),
                    out.max_slot_bytes,
                )
                self.assertEqual(sig, expected, f"{cid}: outcome mismatch")
                self.assertFalse(out.heap_overflow_detected, f"{cid}: unexpected heap overflow")
                self.assertFalse(out.budget_violation_detected, f"{cid}: unexpected budget violation")
                self.assertFalse(out.mask_overlap_detected, f"{cid}: u3_mask & u4_mask overlapped!")

                if cid == "C10_dynamic_nlayer_28_main":
                    self.assertFalse(reg.lookup("eng0", 28).is_u3)
                    self.assertTrue(reg.lookup("eng0", 27).is_u3)
                if cid == "C18_sparse_non_moe_layers_bitmask_by_il":
                    self.assertEqual(out.u3_mask, 1 << 38)
                    self.assertEqual(out.u4_mask, 1 << 40)
                    self.assertEqual(out.card_layers, (38, 40))

    # ------------------------------------------------------------------
    # Test 3: Constructive Adversarial Counterexamples (Behavior Falsification)
    # ------------------------------------------------------------------
    def test_03_adversarial_behavioral_counterexamples(self) -> None:
        u4_slot, u3_slot, raw_slot, n_exp = 1_597_696, 1_229_056, 860_160, 256
        u4_layer, u3_layer, raw_layer = n_exp * u4_slot, n_exp * u3_slot, n_exp * raw_slot
        ample = 20 * 1024 * MIB

        # W1: `il <= e->n_layer_` silently downgrades blk.40 (Q4_K) to U3
        reg = ExpertRegistryModel()
        bad = simulate_musa_fill_expert_cache(
            env_val="main", n_embd=2048, n_ff=512, n_exp=n_exp, n_layer=40,
            layers=_qwen4_gpu1_layers(22), budget=ample, registry=reg, bug_blk40_le=True,
        )
        self.assertEqual(bad.u4_layers, 0)
        self.assertTrue(reg.lookup("eng0", 40).is_u3)  # caught!

        # W2: Hardcoded `il < 40` downgrades draft layer il=28 on a 28-layer model
        reg = ExpertRegistryModel()
        bad = simulate_musa_fill_expert_cache(
            env_val="main", n_embd=2048, n_ff=512, n_exp=n_exp, n_layer=28,
            layers=_qwen4_gpu1_layers(20, n_layer=28), budget=ample, registry=reg, bug_hardcode_40=True,
        )
        self.assertTrue(reg.lookup("eng0", 28).is_u3)  # caught!

        # W3: GPU0 in `main` mode has u4_layers==0; `u4_layers <= 0` causes 100% false fallback!
        reg = ExpertRegistryModel()
        bad = simulate_musa_fill_expert_cache(
            env_val="main", n_embd=2048, n_ff=512, n_exp=n_exp, n_layer=40,
            layers=_qwen4_gpu0_layers(22), budget=ample, registry=reg, bug_u4_only_fallback_guard=True,
        )
        self.assertTrue(bad.fallback)  # fatal GPU0 false fallback!

        # W4: Trim deducts uniform u4_layer on a U3 layer -> phantom -90 MiB -> real OOM (> budget)!
        reg = ExpertRegistryModel()
        tight = 17 * u3_layer + 1 * raw_layer - 40 * MIB  # real trim needs 2 layers; phantom -90 MiB stops at 1 -> OOM!
        bad = simulate_musa_fill_expert_cache(
            env_val="main", n_embd=2048, n_ff=512, n_exp=n_exp, n_layer=40,
            layers=[LayerSpec(il=il) for il in range(22, 40)],  # all U3
            budget=tight, registry=reg, bug_trim_uniform_u4=True,
        )
        self.assertTrue(bad.budget_violation_detected)  # OOM caught!

        # W5: Trim deducts uniform u3_layer on blk.40 (U4) -> under-deducts 90 MiB -> over-trims blk.39!
        reg = ExpertRegistryModel()
        exact_after_blk40 = 18 * u3_layer + 1 * raw_layer
        bad = simulate_musa_fill_expert_cache(
            env_val="main", n_embd=2048, n_ff=512, n_exp=n_exp, n_layer=40,
            layers=_qwen4_gpu1_layers(22), budget=exact_after_blk40, registry=reg,
            bug_trim_uniform_u3=True,
        )
        self.assertEqual(bad.native_layers, 2)  # needlessly evicted blk.39!

        # W6: Trim overwrites p.slot_bytes before reading old bytes -> trims 0 bytes -> false fallback!
        reg = ExpertRegistryModel()
        bad = simulate_musa_fill_expert_cache(
            env_val="main", n_embd=2048, n_ff=512, n_exp=n_exp, n_layer=40,
            layers=_qwen4_gpu1_layers(22), budget=exact_after_blk40, registry=reg,
            bug_trim_overwrite_slot_first=True,
        )
        self.assertTrue(bad.fallback)

        # W7: `host_batch` sized from `u3_slot_bytes` instead of `max_slot_bytes` -> heap overflow on blk.40!
        reg = ExpertRegistryModel()
        bad = simulate_musa_fill_expert_cache(
            env_val="main", n_embd=2048, n_ff=512, n_exp=n_exp, n_layer=40,
            layers=_qwen4_gpu1_layers(22), budget=ample, registry=reg, bug_host_batch_u3_only=True,
        )
        self.assertTrue(bad.heap_overflow_detected)

        # W8: U3 packing cross-wired with U4 `gate_bytes`/`up_bytes` -> overflows U3 slot boundary!
        reg = ExpertRegistryModel()
        bad = simulate_musa_fill_expert_cache(
            env_val="main", n_embd=2048, n_ff=512, n_exp=n_exp, n_layer=40,
            layers=_qwen4_gpu1_layers(22), budget=ample, registry=reg, bug_u3_offset_crosswire=True,
        )
        self.assertTrue(bad.heap_overflow_detected)

        # W9: Missing `imma_clear_u4_experts(e)` on reentry U4->main -> stale full-U4 entry overlaps new U3!
        reg = ExpertRegistryModel()
        simulate_musa_fill_expert_cache(
            env_val="0", n_embd=2048, n_ff=512, n_exp=n_exp, n_layer=40,
            layers=_qwen4_gpu1_layers(22), budget=ample, registry=reg,
        )
        bad = simulate_musa_fill_expert_cache(
            env_val="main", n_embd=2048, n_ff=512, n_exp=n_exp, n_layer=40,
            layers=_qwen4_gpu1_layers(22), budget=ample, registry=reg, bug_skip_clear=True,
        )
        # Note: insert overwrote (eng0, False) with u4_mask=(1<<40), so test the reverse reentry (main -> "0"):
        reg2 = ExpertRegistryModel()
        simulate_musa_fill_expert_cache(
            env_val="main", n_embd=2048, n_ff=512, n_exp=n_exp, n_layer=40,
            layers=_qwen4_gpu1_layers(22), budget=ample, registry=reg2,
        )
        bad2 = simulate_musa_fill_expert_cache(
            env_val="0", n_embd=2048, n_ff=512, n_exp=n_exp, n_layer=40,
            layers=_qwen4_gpu1_layers(22), budget=ample, registry=reg2, bug_skip_clear=True,
        )
        self.assertTrue(bad2.mask_overlap_detected)
        with self.assertRaises(AssertionError):
            reg2.lookup("eng0", 22)

        # W10: Non-disjoint u3_mask & u4_mask causes ambiguous lookup
        reg = ExpertRegistryModel()
        bad = simulate_musa_fill_expert_cache(
            env_val="main", n_embd=2048, n_ff=512, n_exp=n_exp, n_layer=40,
            layers=_qwen4_gpu1_layers(22), budget=ample, registry=reg, bug_non_disjoint_mask=True,
        )
        self.assertTrue(bad.mask_overlap_detected)

    # ------------------------------------------------------------------
    # Test 4: Closed-Loop Meta-QA — 3 Heterogeneous Golden Styles (0 FP)
    # ------------------------------------------------------------------
    def test_04_meta_qa_three_golden_styles_zero_false_positives(self) -> None:
        for name, code in (
            ("GOLDEN_STYLE_A", GOLDEN_STYLE_A),
            ("GOLDEN_STYLE_B", GOLDEN_STYLE_B),
            ("GOLDEN_STYLE_C", GOLDEN_STYLE_C),
        ):
            with self.subTest(style=name):
                vs = audit_seams_m10b1_contracts(code)
                self.assertEqual(
                    vs,
                    [],
                    f"{name} triggered false positives:\n"
                    + "\n".join(f"  [{v.rule}] {v.message}" for v in vs),
                )

    # ------------------------------------------------------------------
    # Test 5: Closed-Loop Meta-QA — 26 Single-Fault Mutants 100% Killed
    # ------------------------------------------------------------------
    def test_05_meta_qa_26_single_fault_mutants_killed(self) -> None:
        # (mutant_id, base_code, old, new, expected_rule)
        mutants: list[tuple[str, str, str, str, str]] = [
            (
                "M01_ENV_DEFAULT_ON",
                GOLDEN_STYLE_A,
                "return v && v[0] == '1';",
                "return !(v && v[0] == '0');",
                "R1_ENV_THREE_STATE_AND_CHESTERTON_FENCE",
            ),
            (
                "M02_MISSING_MAIN_ENV",
                GOLDEN_STYLE_A,
                'static const bool u3_experts_main_only = [] {\n'
                '        const char* v = std::getenv("HERD_MUSA_U3_EXPERTS");\n'
                '        return v && (std::strcmp(v, "main") == 0 || std::strcmp(v, "MAIN") == 0);\n'
                '    }();',
                "static const bool u3_experts_main_only = false;",
                "R1_ENV_THREE_STATE_AND_CHESTERTON_FENCE",
            ),
            (
                "M03_LOOSE_PREFIX_M",
                GOLDEN_STYLE_A,
                'return v && (std::strcmp(v, "main") == 0 || std::strcmp(v, "MAIN") == 0);',
                "return v && v[0] == 'm';",
                "R1_ENV_THREE_STATE_AND_CHESTERTON_FENCE",
            ),
            (
                "M04_DROP_SHAPE_2048_512",
                GOLDEN_STYLE_A,
                "(n_embd == 2048) && (n_ff == 512) &&",
                "",
                "R1_ENV_THREE_STATE_AND_CHESTERTON_FENCE",
            ),
            (
                "M05_SINGLE_BOOL_LAYERPLAN",
                GOLDEN_STYLE_A,
                "uint8_t fmt; // 0=native, 1=U4, 2=U3",
                "bool use_u4;",
                "R2_LAYER_PLAN_PER_LAYER_FMT_AND_BLK40_U4_LOCK",
            ),
            (
                "M06_OFF_BY_ONE_BLK40_U3",
                GOLDEN_STYLE_A,
                "il < e->n_layer_",
                "il <= e->n_layer_",
                "R2_LAYER_PLAN_PER_LAYER_FMT_AND_BLK40_U4_LOCK",
            ),
            (
                "M07_HARDCODED_LAYER_40",
                GOLDEN_STYLE_A,
                "il < e->n_layer_",
                "il < 40",
                "R2_LAYER_PLAN_PER_LAYER_FMT_AND_BLK40_U4_LOCK",
            ),
            (
                "M08_GLOBAL_SLOT_IN_PLAN",
                GOLDEN_STYLE_A,
                "need_total += size_t(n_exp) * sb;",
                "need_total += exp_layer_bytes;",
                "R2_LAYER_PLAN_PER_LAYER_FMT_AND_BLK40_U4_LOCK",
            ),
            (
                "M09_TRIM_FIXED_LAYER_BYTES",
                GOLDEN_STYLE_A,
                "need_total -= (cur_layer_bytes - raw_layer_bytes);",
                "need_total -= (u4_layer_bytes - raw_layer_bytes);",
                "R3_ADAPTIVE_VRAM_TRIM_PER_LAYER_BYTES",
            ),
            (
                "M10_TRIM_ORDER_OVERWRITE_SLOT_FIRST",
                GOLDEN_STYLE_A,
                "            const size_t cur_layer_bytes = size_t(n_exp) * p.slot_bytes;\n"
                "            const size_t raw_layer_bytes = size_t(n_exp) * p.raw_slot_bytes;\n"
                "            if (!p.raw_ok || raw_layer_bytes >= cur_layer_bytes) continue;\n"
                "            if (p.fmt == 2) --u3_layers;\n"
                "            else if (p.fmt == 1) --u4_layers;\n"
                "            p.fmt = 0;\n"
                "            p.slot_bytes = p.raw_slot_bytes;",
                "            p.slot_bytes = p.raw_slot_bytes;\n"
                "            const size_t cur_layer_bytes = size_t(n_exp) * p.slot_bytes;\n"
                "            const size_t raw_layer_bytes = size_t(n_exp) * p.raw_slot_bytes;\n"
                "            if (!p.raw_ok || raw_layer_bytes >= cur_layer_bytes) continue;\n"
                "            if (p.fmt == 2) --u3_layers;\n"
                "            else if (p.fmt == 1) --u4_layers;\n"
                "            p.fmt = 0;",
                "R3_ADAPTIVE_VRAM_TRIM_PER_LAYER_BYTES",
            ),
            (
                "M11_TRIM_ZERO_U4_FALSE_FALLBACK",
                GOLDEN_STYLE_A,
                "if ((u3_layers + u4_layers) <= 0 || need_total > budget)",
                "if (u4_layers <= 0 || need_total > budget)",
                "R3_ADAPTIVE_VRAM_TRIM_PER_LAYER_BYTES",
            ),
            (
                "M12_TRIM_NO_U3_DECREMENT",
                GOLDEN_STYLE_A,
                "            if (p.fmt == 2) --u3_layers;\n            else if (p.fmt == 1) --u4_layers;",
                "            --u4_layers;",
                "R3_ADAPTIVE_VRAM_TRIM_PER_LAYER_BYTES",
            ),
            (
                "M13_PACK_WRONG_U3_UP_OFFSET",
                GOLDEN_STYLE_A,
                "gm::imma_pack_u3_moe_gu_rows(tmp.data(), dst + u3_gate_bytes, n_embd, n_ff, 0, n_ff);",
                "gm::imma_pack_u3_moe_gu_rows(tmp.data(), dst + gate_bytes, n_embd, n_ff, 0, n_ff);",
                "R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS",
            ),
            (
                "M14_PACK_WRONG_U4_DOWN_OFFSET",
                GOLDEN_STYLE_A,
                "gm::imma_pack_u4_rows(tmp.data(), dst + gate_bytes + up_bytes, n_ff, n_embd, 0, n_embd);",
                "gm::imma_pack_u4_rows(tmp.data(), dst + u3_gate_bytes + u3_up_bytes, n_ff, n_embd, 0, n_embd);",
                "R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS",
            ),
            (
                "M15_PACK_GLOBAL_USE_U3_FLAG",
                GOLDEN_STYLE_A,
                "if (plan.fmt == 2) {",
                "if (use_u3_exp) {",
                "R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS",
            ),
            (
                "M16_CARD_MISSES_U3",
                GOLDEN_STYLE_A,
                "if (plan.fmt != 0 || native_ok)",
                "if (plan.fmt == 1 || native_ok)",
                "R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS",
            ),
            (
                "M17_MISSING_CLEAR_BEFORE_REG",
                GOLDEN_STYLE_A,
                "gm::imma_clear_u4_experts(e);",
                "",
                "R5_DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER",
            ),
            (
                "M18_CLEAR_AFTER_REGISTER",
                GOLDEN_STYLE_B,
                "    gm::imma_clear_u4_experts(e);\n    auto register_fmt",
                "    auto register_fmt",
                "R5_DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER",
            ),
            (
                "M19_NON_DISJOINT_MASK",
                GOLDEN_STYLE_A,
                "        if (p.fmt == 2) u3_mask |= (uint64_t(1) << unsigned(p.il));\n"
                "        else if (p.fmt == 1) u4_mask |= (uint64_t(1) << unsigned(p.il));",
                "        if (p.fmt == 2) { u3_mask |= (uint64_t(1) << unsigned(p.il)); u4_mask |= (uint64_t(1) << unsigned(p.il)); }",
                "R5_DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER",
            ),
            (
                "M20_SINGLE_REGISTER_ONLY",
                GOLDEN_STYLE_B,
                "    if (u4_mask != 0) register_fmt(false, u4_mask);",
                "",
                "R5_DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER",
            ),
            (
                "M21_U3_REG_WRONG_WSUMS",
                GOLDEN_STYLE_A,
                "        info.gu_wsums_off = 0u;",
                "        info.gu_wsums_off = gm::imma_u4_wsums_off(n_embd, n_ff);",
                "R5_DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER",
            ),
            (
                "M22_U3_REG_WRONG_SLOT_OR_DOWN",
                GOLDEN_STYLE_A,
                "        info.slot_bytes = u3_slot_bytes;",
                "        info.slot_bytes = u4_slot_bytes;",
                "R5_DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER",
            ),
            (
                "M23_HOST_BATCH_USE_U3_SLOT_HEAP_OVERFLOW",
                GOLDEN_STYLE_A,
                "std::vector<uint8_t> host_batch(size_t(kBatchExperts) * max_slot_bytes);",
                "std::vector<uint8_t> host_batch(size_t(kBatchExperts) * u3_slot_bytes);",
                "R6_TRADE_SIZES_AND_MAX_SLOT_BYTES_MIXED",
            ),
            (
                "M24_TRADE_SIZES_MISSING_MAX_SLOT",
                GOLDEN_STYLE_A,
                "e->slot_max_ = max_slot_bytes;",
                "e->slot_max_ = u3_slot_bytes;",
                "R6_TRADE_SIZES_AND_MAX_SLOT_BYTES_MIXED",
            ),
            (
                "M25_TERNARY_PACK_OFFSET_SWAPPED",
                GOLDEN_STYLE_C,
                "const size_t l_gate_bytes = layer_is_u3 ? u3_gate_bytes : gate_bytes;",
                "const size_t l_gate_bytes = layer_is_u3 ? gate_bytes : u3_gate_bytes;",
                "R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS",
            ),
            (
                "M26_CARD_KFMT_U4_ONLY",
                GOLDEN_STYLE_C,
                "if (plan.fmt != kFmtNative || native_ok)",
                "if (plan.fmt == kFmtU4 || native_ok)",
                "R4_PER_LAYER_PACKING_BRANCH_AND_OFFSETS",
            ),
        ]

        # Also test explicit ordering inversion (clear placed AFTER register calls)
        inv_code = GOLDEN_STYLE_B.replace("    gm::imma_clear_u4_experts(e);\n", "")
        inv_code = inv_code.replace(
            "    if (u4_mask != 0) register_fmt(false, u4_mask);",
            "    if (u4_mask != 0) register_fmt(false, u4_mask);\n    gm::imma_clear_u4_experts(e);",
        )
        inv_vs = audit_seams_m10b1_contracts(inv_code)
        self.assertTrue(
            any(v.rule == "R5_DISJOINT_MASKS_IDEMPOTENT_CLEAR_AND_DUAL_REGISTER" for v in inv_vs),
            "Clear-after-register inversion was NOT killed!",
        )

        self.assertEqual(len(mutants), 26)
        for mid, base, old, new, expected_rule in mutants:
            with self.subTest(mutant=mid):
                self.assertIn(old, base, f"{mid}: anchor not found in golden base")
                mutated = base.replace(old, new, 1)
                vs = audit_seams_m10b1_contracts(mutated)
                hit_rules = {v.rule for v in vs}
                self.assertIn(
                    expected_rule,
                    hit_rules,
                    f"{mid} survived! Expected kill on `{expected_rule}`, got: {vs}",
                )

    # ------------------------------------------------------------------
    # Test 6: Live Repo Contract Audit (`features/grouped-moe/src/seams.cpp`)
    # ------------------------------------------------------------------
    def test_06_live_repo_seams_cpp_contract_audit(self) -> None:
        src = SEAMS_CPP.read_text(encoding="utf-8")
        vs = audit_seams_m10b1_contracts(src)
        if vs:
            summary = "\n".join(f"  [{v.rule}] {v.message}" for v in vs)
            self.fail(
                f"Wave M10-B1 live repo audit found {len(vs)} contract violation(s) in {SEAMS_CPP}:\n{summary}"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
