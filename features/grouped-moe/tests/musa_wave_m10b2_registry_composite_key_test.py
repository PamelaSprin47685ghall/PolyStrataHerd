#!/usr/bin/env python3
"""Wave M10-B Part 2A — Adversarial TDD RED & Algorithm-G CCT Test Suite.

Target contract:
  Upgrade `U4ExpertRegistry` in `features/grouped-moe/src/imma_u4_experts.hip`
  from single-key `engine_key` lookup/insert to composite-key `(engine_key, is_u3)`
  registration so GPU1 can simultaneously hold U3 main layers (`blk.0..39`) and
  U4 tail layer (`blk.40`) under `HERD_MUSA_U3_EXPERTS=main`, closing the loop
  with Wave M10-B1 dual-registration in `features/grouped-moe/src/seams.cpp`.

Ordered Requirements:
  R01_CAPACITY_AND_LOCK_FREE_CONTRACT
  R02_COMPOSITE_KEY_INSERT_NO_CLOBBER
  R03_DISJOINT_MASK_POKA_YOKE_AND_DEAD_SLOT_REUSE
  R04_CLEAR_ENGINE_REMOVES_BOTH_FORMATS_ONLY_TARGET
  R05_LIVE_SOURCE_AND_META_QA

Pure Python stdlib unittest; zero external dependencies.
"""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
import re
import unittest
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
IMMA_U4_EXPERTS_HIP = REPO_ROOT / "features/grouped-moe/src/imma_u4_experts.hip"
IMMA_U4_EXPERTS_HPP = REPO_ROOT / "features/grouped-moe/src/imma_u4_experts.hpp"
SEAMS_CPP = REPO_ROOT / "features/grouped-moe/src/seams.cpp"

ORDERED_REQUIREMENTS: Tuple[str, ...] = (
    "R01_CAPACITY_AND_LOCK_FREE_CONTRACT",
    "R02_COMPOSITE_KEY_INSERT_NO_CLOBBER",
    "R03_DISJOINT_MASK_POKA_YOKE_AND_DEAD_SLOT_REUSE",
    "R04_CLEAR_ENGINE_REMOVES_BOTH_FORMATS_ONLY_TARGET",
    "R05_LIVE_SOURCE_AND_META_QA",
)

MASK_64_ALL = (1 << 64) - 1


def mask_range(lo: int, hi_inclusive: int) -> int:
    m = 0
    for il in range(lo, hi_inclusive + 1):
        m |= 1 << il
    return m


# =============================================================================
# Section 1: Behavioral Python Oracle + Broken Counterexample Models
# =============================================================================


@dataclasses.dataclass
class SimExpertLayer:
    engine_key: Optional[int]
    layer_mask: int
    is_u3: bool
    slot_bytes: int = 0
    gate_off: int = 0
    tag: str = ""

    def __post_init__(self) -> None:
        self.layer_mask &= MASK_64_ALL


class SimU4ExpertRegistry:
    """Faithful spec oracle for composite-key `(engine_key, is_u3)` U4ExpertRegistry."""

    kMaxEngines: int = 32

    def __init__(self, max_engines: int = 32) -> None:
        self.kMaxEngines = max_engines
        self.entries: List[SimExpertLayer] = [
            SimExpertLayer(None, 0, False) for _ in range(max_engines)
        ]
        self.count: int = 0

    def insert(self, info: SimExpertLayer) -> None:
        if info.engine_key is None:
            return
        info = copy.copy(info)
        n = self.count
        match_idx = -1
        dead_idx = -1
        for i in range(n):
            e = self.entries[i]
            if e.engine_key == info.engine_key:
                if e.is_u3 == info.is_u3:
                    match_idx = i
                else:
                    if info.layer_mask != 0:
                        e.layer_mask &= (~info.layer_mask) & MASK_64_ALL
                    if e.layer_mask == 0 and dead_idx < 0:
                        dead_idx = i
            elif e.layer_mask == 0 and dead_idx < 0:
                dead_idx = i

        if match_idx >= 0:
            self.entries[match_idx] = info
        elif info.layer_mask != 0:
            if dead_idx >= 0:
                self.entries[dead_idx] = info
            elif n < self.kMaxEngines:
                self.entries[n] = info
                self.count = n + 1

    def find(self, engine_key: Optional[int], il: int) -> Optional[SimExpertLayer]:
        if engine_key is None or il < 0 or il >= 64:
            return None
        bit = 1 << il
        for i in range(self.count):
            e = self.entries[i]
            if e.engine_key == engine_key and (e.layer_mask & bit):
                return e
        return None

    def find_all_hits(self, engine_key: Optional[int], il: int) -> List[SimExpertLayer]:
        if engine_key is None or il < 0 or il >= 64:
            return []
        bit = 1 << il
        hits: List[SimExpertLayer] = []
        for i in range(self.count):
            e = self.entries[i]
            if e.engine_key == engine_key and (e.layer_mask & bit):
                hits.append(e)
        return hits

    def clear_engine(self, engine_key: Optional[int]) -> None:
        n = self.count
        dst = 0
        for i in range(n):
            if self.entries[i].engine_key != engine_key:
                if dst != i:
                    self.entries[dst] = self.entries[i]
                dst += 1
        self.count = dst


class BrokenSingleKeyClobberRegistry(SimU4ExpertRegistry):
    """Legacy single-key bug: second insert for same engine clobbers first format."""

    def insert(self, info: SimExpertLayer) -> None:
        if info.engine_key is None:
            return
        info = copy.copy(info)
        for i in range(self.count):
            if self.entries[i].engine_key == info.engine_key:
                self.entries[i] = info
                return
        if self.count < self.kMaxEngines:
            self.entries[self.count] = info
            self.count += 1


class BrokenNoComplementaryStripRegistry(SimU4ExpertRegistry):
    """Bug: composite-key insert without stripping overlap from opposite `is_u3` entry."""

    def insert(self, info: SimExpertLayer) -> None:
        if info.engine_key is None:
            return
        info = copy.copy(info)
        for i in range(self.count):
            e = self.entries[i]
            if e.engine_key == info.engine_key and e.is_u3 == info.is_u3:
                self.entries[i] = info
                return
        if info.layer_mask != 0 and self.count < self.kMaxEngines:
            self.entries[self.count] = info
            self.count += 1


class BrokenWholePeerZeroStripRegistry(SimU4ExpertRegistry):
    """Bug: zeroes entire opposite-format mask instead of `&= ~info.layer_mask`."""

    def insert(self, info: SimExpertLayer) -> None:
        if info.engine_key is None:
            return
        info = copy.copy(info)
        match_idx = -1
        dead_idx = -1
        for i in range(self.count):
            e = self.entries[i]
            if e.engine_key == info.engine_key:
                if e.is_u3 == info.is_u3:
                    match_idx = i
                else:
                    if info.layer_mask != 0:
                        e.layer_mask = 0  # BUG: wipes non-overlapping layers like blk.40!
                    if e.layer_mask == 0 and dead_idx < 0:
                        dead_idx = i
            elif e.layer_mask == 0 and dead_idx < 0:
                dead_idx = i
        if match_idx >= 0:
            self.entries[match_idx] = info
        elif info.layer_mask != 0:
            if dead_idx >= 0:
                self.entries[dead_idx] = info
            elif self.count < self.kMaxEngines:
                self.entries[self.count] = info
                self.count += 1


class BrokenCrossEngineStripRegistry(SimU4ExpertRegistry):
    """Bug: strips `~info.layer_mask` from opposite-format entries across ALL engines."""

    def insert(self, info: SimExpertLayer) -> None:
        if info.engine_key is None:
            return
        info = copy.copy(info)
        match_idx = -1
        dead_idx = -1
        for i in range(self.count):
            e = self.entries[i]
            if e.engine_key == info.engine_key and e.is_u3 == info.is_u3:
                match_idx = i
            elif e.is_u3 != info.is_u3:
                if info.layer_mask != 0:
                    e.layer_mask &= (~info.layer_mask) & MASK_64_ALL  # BUG: cross-engine!
                if e.layer_mask == 0 and dead_idx < 0:
                    dead_idx = i
            elif e.layer_mask == 0 and dead_idx < 0:
                dead_idx = i
        if match_idx >= 0:
            self.entries[match_idx] = info
        elif info.layer_mask != 0:
            if dead_idx >= 0:
                self.entries[dead_idx] = info
            elif self.count < self.kMaxEngines:
                self.entries[self.count] = info
                self.count += 1


class BrokenNoDeadSlotReuseRegistry(SimU4ExpertRegistry):
    """Bug: strips masks into dead slots (`layer_mask==0`) but never reuses them."""

    def insert(self, info: SimExpertLayer) -> None:
        if info.engine_key is None:
            return
        info = copy.copy(info)
        match_idx = -1
        for i in range(self.count):
            e = self.entries[i]
            if e.engine_key == info.engine_key:
                if e.is_u3 == info.is_u3:
                    match_idx = i
                elif info.layer_mask != 0:
                    e.layer_mask &= (~info.layer_mask) & MASK_64_ALL
        if match_idx >= 0:
            self.entries[match_idx] = info
        elif info.layer_mask != 0 and self.count < self.kMaxEngines:
            self.entries[self.count] = info
            self.count += 1


class BrokenZeroMaskAllocSlotRegistry(SimU4ExpertRegistry):
    """Bug: inserts empty `layer_mask == 0` entries into fresh slots, leaking capacity."""

    def insert(self, info: SimExpertLayer) -> None:
        if info.engine_key is None:
            return
        info = copy.copy(info)
        match_idx = -1
        for i in range(self.count):
            e = self.entries[i]
            if e.engine_key == info.engine_key:
                if e.is_u3 == info.is_u3:
                    match_idx = i
                else:
                    e.layer_mask &= (~info.layer_mask) & MASK_64_ALL
        if match_idx >= 0:
            self.entries[match_idx] = info
        elif self.count < self.kMaxEngines:
            self.entries[self.count] = info
            self.count += 1


class BrokenClearBreaksFirstRegistry(SimU4ExpertRegistry):
    """Bug: `clear_engine` stops after removing the first entry for `engine_key`."""

    def clear_engine(self, engine_key: Optional[int]) -> None:
        for i in range(self.count):
            if self.entries[i].engine_key == engine_key:
                for j in range(i, self.count - 1):
                    self.entries[j] = self.entries[j + 1]
                self.count -= 1
                break  # BUG: leaves second format (U4 or U3) dangling!


class BrokenClearNoCompactionRegistry(SimU4ExpertRegistry):
    """Bug: `clear_engine` zeroes mask without compacting `count`."""

    def clear_engine(self, engine_key: Optional[int]) -> None:
        for i in range(self.count):
            if self.entries[i].engine_key == engine_key:
                self.entries[i].layer_mask = 0  # BUG: never decrements count


class BrokenCapacity16Registry(SimU4ExpertRegistry):
    """Bug: keeps legacy `kMaxEngines = 16`, insufficient for 16 engines x 2 formats."""

    def __init__(self) -> None:
        super().__init__(max_engines=16)


class BrokenNoIl64GuardRegistry(SimU4ExpertRegistry):
    """Bug: `find` fails to guard `il >= 64` (models 64-bit hardware shift wraparound)."""

    def find(self, engine_key: Optional[int], il: int) -> Optional[SimExpertLayer]:
        if engine_key is None or il < 0:
            return None
        bit = 1 << (il & 63)  # Models x86/GPU 64-bit shift count masking UB
        for i in range(self.count):
            e = self.entries[i]
            if e.engine_key == engine_key and (e.layer_mask & bit):
                return e
        return None


class GroundTruthTracker:
    """Independent mathematical map `(engine_key, il) -> SimExpertLayer` for oracle checks."""

    def __init__(self) -> None:
        self.map: Dict[Tuple[int, int], SimExpertLayer] = {}
        self.engines: Set[int] = set()

    def apply_insert(self, info: SimExpertLayer) -> None:
        if info.engine_key is None:
            return
        self.engines.add(info.engine_key)
        # First clear any existing layers of same (engine_key, is_u3) because replacing entry
        for il in range(64):
            cur = self.map.get((info.engine_key, il))
            if cur is not None and cur.is_u3 == info.is_u3:
                del self.map[(info.engine_key, il)]
        # Write new layer_mask bits (automatically overrides opposite format on overlap)
        for il in range(64):
            if (info.layer_mask >> il) & 1:
                self.map[(info.engine_key, il)] = copy.copy(info)

    def apply_clear(self, engine_key: Optional[int]) -> None:
        if engine_key is None:
            return
        self.engines.add(engine_key)
        for il in range(64):
            self.map.pop((engine_key, il), None)


def verify_registry_invariants(
    reg: SimU4ExpertRegistry,
    truth: GroundTruthTracker,
    extra_engines: Sequence[int] = (),
) -> None:
    """Assert all behavioral invariants I1..I5 against independent mathematical truth."""
    assert 0 <= reg.count <= reg.kMaxEngines, (
        f"I4 capacity invariant violated: count={reg.count}, kMaxEngines={reg.kMaxEngines}"
    )

    all_engines = sorted(truth.engines | set(extra_engines))

    # I3: Null engine and out-of-bounds layer indices must never match
    for bad_il in (-64, -1, 0, 39, 40, 63, 64, 65, 128):
        got_null = reg.find(None, bad_il)
        assert got_null is None, f"I3 failed: find(None, {bad_il}) returned {got_null}"

    for eng in all_engines:
        for oob_il in (-65, -1, 64, 65, 127, 128):
            got_oob = reg.find(eng, oob_il)
            assert got_oob is None, (
                f"I3 failed: find({eng}, {oob_il}) returned {got_oob} (OOB layer hit!)"
            )

        for il in range(64):
            # I1: Disjointness — at most one active entry can match (eng, il)
            hits = reg.find_all_hits(eng, il)
            assert len(hits) <= 1, (
                f"I1 disjoint-mask violated for (engine={eng}, il={il}): "
                f"{len(hits)} simultaneous hits: {hits}"
            )
            # I2: Exact routing equivalence with ground truth
            got = reg.find(eng, il)
            exp = truth.map.get((eng, il))
            if exp is None:
                assert got is None, (
                    f"I2 mismatch for (engine={eng}, il={il}): expected None, got {got}"
                )
            else:
                assert got is not None, (
                    f"I2 mismatch for (engine={eng}, il={il}): expected {exp}, got None"
                )
                assert got.engine_key == exp.engine_key, (
                    f"I2 engine_key mismatch at ({eng}, {il})"
                )
                assert got.is_u3 == exp.is_u3, (
                    f"I2 is_u3 mismatch at ({eng}, {il}): expected {exp.is_u3}, got {got.is_u3}"
                )
                assert got.slot_bytes == exp.slot_bytes and got.gate_off == exp.gate_off, (
                    f"I2 payload mismatch at ({eng}, {il}): expected {exp}, got {got}"
                )


# =============================================================================
# Section 2: Algorithm-G Constrained Combinatorial Test (CCT) Suite
# =============================================================================


@dataclasses.dataclass(frozen=True)
class CctScenario:
    cid: str
    requirements: Tuple[str, ...]
    description: str
    runner: Callable[[SimU4ExpertRegistry, GroundTruthTracker], None]


def _step_insert(
    reg: SimU4ExpertRegistry, truth: GroundTruthTracker, layer: SimExpertLayer
) -> None:
    reg.insert(layer)
    truth.apply_insert(layer)


def _step_clear(
    reg: SimU4ExpertRegistry, truth: GroundTruthTracker, engine_key: Optional[int]
) -> None:
    reg.clear_engine(engine_key)
    truth.apply_clear(engine_key)


def _cct_01_single_gpu_u4_baseline(reg: SimU4ExpertRegistry, truth: GroundTruthTracker) -> None:
    e0 = 0x1000
    _step_clear(reg, truth, e0)
    _step_insert(reg, truth, SimExpertLayer(e0, mask_range(0, 40), False, 4096, 128, "u4_all"))
    verify_registry_invariants(reg, truth, [e0, 0x9999])


def _cct_02_dual_gpu_split21_u3_then_u4(reg: SimU4ExpertRegistry, truth: GroundTruthTracker) -> None:
    """Qwen4 41 layers split=21: GPU0=[0..20] U3; GPU1=[21..39] U3 + [40] U4."""
    e0, e1 = 0x2000, 0x2001
    _step_clear(reg, truth, e0)
    _step_insert(reg, truth, SimExpertLayer(e0, mask_range(0, 20), True, 3072, 64, "g0_u3"))
    _step_clear(reg, truth, e1)
    _step_insert(reg, truth, SimExpertLayer(e1, mask_range(21, 39), True, 3072, 64, "g1_u3"))
    _step_insert(reg, truth, SimExpertLayer(e1, 1 << 40, False, 4096, 128, "g1_u4_blk40"))
    verify_registry_invariants(reg, truth, [e0, e1])
    assert reg.find(e1, 39).is_u3 is True
    assert reg.find(e1, 40).is_u3 is False


def _cct_03_dual_gpu_split21_u4_then_u3(reg: SimU4ExpertRegistry, truth: GroundTruthTracker) -> None:
    """Reverse registration order on GPU1: U4 blk.40 first, then U3 blk.21..39."""
    e0, e1 = 0x2100, 0x2101
    _step_insert(reg, truth, SimExpertLayer(e0, mask_range(0, 20), True, 3072, 64))
    _step_insert(reg, truth, SimExpertLayer(e1, 1 << 40, False, 4096, 128))
    _step_insert(reg, truth, SimExpertLayer(e1, mask_range(21, 39), True, 3072, 64))
    verify_registry_invariants(reg, truth, [e0, e1])


def _cct_04_dual_gpu_split22_and_split23(reg: SimU4ExpertRegistry, truth: GroundTruthTracker) -> None:
    """Verify split=22 and split=23 transitions via clear + dual register."""
    e0, e1 = 0x2200, 0x2201
    for split in (22, 23):
        _step_clear(reg, truth, e0)
        _step_insert(reg, truth, SimExpertLayer(e0, mask_range(0, split - 1), True, 3000 + split, 16))
        _step_clear(reg, truth, e1)
        _step_insert(reg, truth, SimExpertLayer(e1, mask_range(split, 39), True, 3000 + split, 32))
        _step_insert(reg, truth, SimExpertLayer(e1, 1 << 40, False, 4000 + split, 64))
        verify_registry_invariants(reg, truth, [e0, e1])


def _cct_05_single_gpu_41_layers_u3_main_u4_blk40(
    reg: SimU4ExpertRegistry, truth: GroundTruthTracker
) -> None:
    """Single-GPU `HERD_MUSA_U3_EXPERTS=main`: blk.0..39 U3 + blk.40 U4 on same engine."""
    e0 = 0x3000
    _step_clear(reg, truth, e0)
    _step_insert(reg, truth, SimExpertLayer(e0, mask_range(0, 39), True, 3072, 11))
    _step_insert(reg, truth, SimExpertLayer(e0, 1 << 40, False, 4096, 22))
    verify_registry_invariants(reg, truth, [e0])


def _cct_06_no_clear_partial_overlap_u4_to_u3_keeps_blk40(
    reg: SimU4ExpertRegistry, truth: GroundTruthTracker
) -> None:
    """Critical Poka-Yoke: U4[0..40] then U3[0..39] WITHOUT clear MUST keep blk.40 as U4!"""
    e0 = 0x4000
    _step_insert(reg, truth, SimExpertLayer(e0, mask_range(0, 40), False, 4096, 100))
    verify_registry_invariants(reg, truth, [e0])
    # Migrate 0..39 to U3 without calling clear_engine
    _step_insert(reg, truth, SimExpertLayer(e0, mask_range(0, 39), True, 3072, 200))
    verify_registry_invariants(reg, truth, [e0])
    assert reg.find(e0, 0).is_u3 is True
    assert reg.find(e0, 39).is_u3 is True
    assert reg.find(e0, 40) is not None and reg.find(e0, 40).is_u3 is False


def _cct_07_no_clear_full_roundtrip_u4_u3_u4(
    reg: SimU4ExpertRegistry, truth: GroundTruthTracker
) -> None:
    """Full mask flip U4 -> U3 -> U4 without clear_engine leaves zero dual hits."""
    e0 = 0x4100
    m = mask_range(0, 40)
    _step_insert(reg, truth, SimExpertLayer(e0, m, False, 4096, 1))
    verify_registry_invariants(reg, truth, [e0])
    _step_insert(reg, truth, SimExpertLayer(e0, m, True, 3072, 2))
    verify_registry_invariants(reg, truth, [e0])
    _step_insert(reg, truth, SimExpertLayer(e0, m, False, 4096, 3))
    verify_registry_invariants(reg, truth, [e0])


def _cct_08_partial_overlap_cross_engine_isolation(
    reg: SimU4ExpertRegistry, truth: GroundTruthTracker
) -> None:
    """Stripping overlap on e1 MUST NOT disturb identical layer bits on e0."""
    e0, e1 = 0x4200, 0x4201
    _step_insert(reg, truth, SimExpertLayer(e0, mask_range(0, 40), False, 4096, 10))
    _step_insert(reg, truth, SimExpertLayer(e1, mask_range(0, 40), False, 4096, 20))
    # Migrate e1 layers 0..39 to U3 -> must NOT touch e0's U4 layers 0..39!
    _step_insert(reg, truth, SimExpertLayer(e1, mask_range(0, 39), True, 3072, 30))
    verify_registry_invariants(reg, truth, [e0, e1])
    for il in range(41):
        assert reg.find(e0, il).is_u3 is False


def _cct_09_clear_engine_removes_both_formats_preserves_peer(
    reg: SimU4ExpertRegistry, truth: GroundTruthTracker
) -> None:
    """`clear_engine(e1)` deletes BOTH U3 and U4 of e1 while leaving e0's U3+U4 intact."""
    e0, e1, e2 = 0x5000, 0x5001, 0x5002
    for e in (e0, e1, e2):
        _step_insert(reg, truth, SimExpertLayer(e, mask_range(0, 39), True, 3072, e))
        _step_insert(reg, truth, SimExpertLayer(e, 1 << 40, False, 4096, e + 1))
    verify_registry_invariants(reg, truth, [e0, e1, e2])
    _step_clear(reg, truth, e1)
    verify_registry_invariants(reg, truth, [e0, e1, e2])
    assert reg.count == 4, f"Expected compacted count=4 after clearing e1's 2 entries, got {reg.count}"
    for il in range(41):
        assert reg.find(e1, il) is None
    assert reg.find(e0, 0).is_u3 is True and reg.find(e0, 40).is_u3 is False
    assert reg.find(e2, 0).is_u3 is True and reg.find(e2, 40).is_u3 is False


def _cct_10_clear_and_rebuild_cycles_no_leak(
    reg: SimU4ExpertRegistry, truth: GroundTruthTracker
) -> None:
    """40 clear+dual-register cycles across changing engine pointers must not overflow."""
    for step in range(40):
        e = 0x6000 + step
        _step_insert(reg, truth, SimExpertLayer(e, mask_range(0, 39), True, 3072, step))
        _step_insert(reg, truth, SimExpertLayer(e, 1 << 40, False, 4096, step + 100))
        verify_registry_invariants(reg, truth, [e])
        _step_clear(reg, truth, e)
        verify_registry_invariants(reg, truth, [e])
    assert reg.count == 0


def _cct_11_dead_slot_reuse_without_clear_100_engines(
    reg: SimU4ExpertRegistry, truth: GroundTruthTracker
) -> None:
    """Dead slots created by full mask flips / empty-mask updates MUST be reused across engines."""
    # Create 20 engines that flip U4 -> U3 (creating 20 dead U4 slots), then introduce
    # 12 more engines (each taking 1 slot) — total active = 32 <= kMaxEngines=32!
    # Without dead-slot reuse this requires 20*2 + 12 = 52 > 32 slots and FAILS.
    for k in range(20):
        e = 0x7000 + k
        _step_insert(reg, truth, SimExpertLayer(e, mask_range(0, 15), False, 4096, k))
        _step_insert(reg, truth, SimExpertLayer(e, mask_range(0, 15), True, 3072, k + 100))
    for k in range(12):
        e = 0x7100 + k
        _step_insert(reg, truth, SimExpertLayer(e, mask_range(16, 31), False, 4096, k + 200))
    verify_registry_invariants(reg, truth)


def _cct_12_zero_mask_new_engine_no_slot_leak_no_peer_harm(
    reg: SimU4ExpertRegistry, truth: GroundTruthTracker
) -> None:
    """Inserting `layer_mask == 0` for 50 distinct engines must not allocate slots or harm peers."""
    e_live = 0x8000
    _step_insert(reg, truth, SimExpertLayer(e_live, mask_range(0, 40), False, 4096, 77))
    # Insert zero-mask opposite format for same engine: must NOT wipe e_live's U4!
    _step_insert(reg, truth, SimExpertLayer(e_live, 0, True, 3072, 88))
    # Insert zero-mask entries for 50 dummy engines: must NOT consume table capacity!
    for k in range(50):
        _step_insert(reg, truth, SimExpertLayer(0x8100 + k, 0, (k % 2) == 0, 1024, k))
    # Table must still accept 15 more dual-format engines (30 slots + 1 = 31 <= 32)
    for k in range(15):
        e = 0x8200 + k
        _step_insert(reg, truth, SimExpertLayer(e, mask_range(0, 10), True, 3072, k))
        _step_insert(reg, truth, SimExpertLayer(e, mask_range(11, 20), False, 4096, k))
    verify_registry_invariants(reg, truth, [e_live])


def _cct_13_null_engine_key_safe_reject(
    reg: SimU4ExpertRegistry, truth: GroundTruthTracker
) -> None:
    """Inserting `engine_key = None` must be ignored without polluting slots or count."""
    _step_insert(reg, truth, SimExpertLayer(None, mask_range(0, 63), True, 3072, 1))
    _step_insert(reg, truth, SimExpertLayer(None, mask_range(0, 63), False, 4096, 2))
    assert reg.count == 0
    _step_insert(reg, truth, SimExpertLayer(0x9000, 1 << 0, True, 3072, 3))
    verify_registry_invariants(reg, truth, [0x9000])


def _cct_14_full_capacity_16_engines_x_2_formats_32_slots(
    reg: SimU4ExpertRegistry, truth: GroundTruthTracker
) -> None:
    """Exact capacity boundary: 16 distinct engines x 2 formats = 32 simultaneous entries."""
    for k in range(16):
        e = 0xA000 + k
        _step_insert(reg, truth, SimExpertLayer(e, mask_range(0, 39), True, 3072, k * 2))
        _step_insert(reg, truth, SimExpertLayer(e, 1 << 40, False, 4096, k * 2 + 1))
    assert reg.count == 32, f"Expected full 32 slots used, got {reg.count}"
    verify_registry_invariants(reg, truth)
    # Updating existing composite keys when table is 100% full must still succeed in-place!
    _step_insert(reg, truth, SimExpertLayer(0xA007, mask_range(0, 38), True, 3111, 999))
    _step_insert(reg, truth, SimExpertLayer(0xA007, mask_range(39, 40), False, 4222, 888))
    verify_registry_invariants(reg, truth)


def _cct_15_high_bit_63_and_oob_64_boundary(
    reg: SimU4ExpertRegistry, truth: GroundTruthTracker
) -> None:
    """Verify bit 0, bit 31, bit 32, bit 63 work without 32-bit shift truncation, and il=64 is None."""
    e0 = 0xB000
    m_u3 = (1 << 0) | (1 << 31) | (1 << 63)
    m_u4 = (1 << 1) | (1 << 32) | (1 << 62)
    _step_insert(reg, truth, SimExpertLayer(e0, m_u3, True, 3072, 11))
    _step_insert(reg, truth, SimExpertLayer(e0, m_u4, False, 4096, 22))
    verify_registry_invariants(reg, truth, [e0])
    assert reg.find(e0, 32).is_u3 is False
    assert reg.find(e0, 63).is_u3 is True
    assert reg.find(e0, 64) is None
    assert reg.find(e0, -1) is None


def _cct_16_interleaved_even_odd_layer_migration(
    reg: SimU4ExpertRegistry, truth: GroundTruthTracker
) -> None:
    """Checkerboard bitmask (even U3, odd U4) followed by shifting single bits across formats."""
    e0 = 0xC000
    even_m = sum(1 << i for i in range(0, 41, 2))
    odd_m = sum(1 << i for i in range(1, 41, 2))
    _step_insert(reg, truth, SimExpertLayer(e0, even_m, True, 3072, 1))
    _step_insert(reg, truth, SimExpertLayer(e0, odd_m, False, 4096, 2))
    verify_registry_invariants(reg, truth, [e0])
    # Move layer 40 (even) from U3 to U4 while keeping odd layers in U4
    _step_insert(reg, truth, SimExpertLayer(e0, odd_m | (1 << 40), False, 4096, 3))
    verify_registry_invariants(reg, truth, [e0])
    assert reg.find(e0, 40).is_u3 is False
    assert reg.find(e0, 38).is_u3 is True
    assert reg.find(e0, 39).is_u3 is False


def _cct_17_same_key_in_place_update_payload_refresh(
    reg: SimU4ExpertRegistry, truth: GroundTruthTracker
) -> None:
    """Repeated insert with same `(engine_key, is_u3)` updates in-place without growing count."""
    e0 = 0xD000
    _step_insert(reg, truth, SimExpertLayer(e0, mask_range(0, 39), True, 3072, 1))
    _step_insert(reg, truth, SimExpertLayer(e0, 1 << 40, False, 4096, 2))
    assert reg.count == 2
    for rev in range(10):
        _step_insert(reg, truth, SimExpertLayer(e0, mask_range(0, 39), True, 3072 + rev, 10 + rev))
        _step_insert(reg, truth, SimExpertLayer(e0, 1 << 40, False, 4096 + rev, 20 + rev))
        assert reg.count == 2
    verify_registry_invariants(reg, truth, [e0])


def _cct_18_clear_nonexistent_engine_noop(
    reg: SimU4ExpertRegistry, truth: GroundTruthTracker
) -> None:
    """Clearing an unregistered engine or `None` must leave all live entries untouched."""
    e0 = 0xE000
    _step_insert(reg, truth, SimExpertLayer(e0, mask_range(0, 39), True, 3072, 5))
    _step_insert(reg, truth, SimExpertLayer(e0, 1 << 40, False, 4096, 6))
    _step_clear(reg, truth, 0xDEAD)
    _step_clear(reg, truth, None)
    assert reg.count == 2
    verify_registry_invariants(reg, truth, [e0, 0xDEAD])


def _cct_19_reactivate_dead_same_key_while_peer_stripped(
    reg: SimU4ExpertRegistry, truth: GroundTruthTracker
) -> None:
    """Same-key dead slot reactivation must update in-place without duplicating `(e, is_u3)`."""
    e0 = 0xF000
    # Slot 0: (e0, U4, 0..39); Slot 1: (e0, U3, 40)
    _step_insert(reg, truth, SimExpertLayer(e0, mask_range(0, 39), False, 4096, 1))
    _step_insert(reg, truth, SimExpertLayer(e0, 1 << 40, True, 3072, 2))
    # Deactivate (e0, U3) via empty mask -> Slot 1 stays same-key dead slot
    _step_insert(reg, truth, SimExpertLayer(e0, 0, True, 3072, 3))
    verify_registry_invariants(reg, truth, [e0])
    # Re-activate (e0, U3) taking ALL 0..39 from U4 (strips Slot 0 to dead while matching Slot 1!)
    _step_insert(reg, truth, SimExpertLayer(e0, mask_range(0, 39), True, 3072, 4))
    verify_registry_invariants(reg, truth, [e0])
    assert reg.count == 2, f"Expected count <= 2 without duplicate composite slot, got {reg.count}"


def _cct_20_full_32_clear_half_refill_zero_ghosts(
    reg: SimU4ExpertRegistry, truth: GroundTruthTracker
) -> None:
    """Fill all 32 slots, clear 8 dual-format engines (16 slots), refill 8 new engines cleanly."""
    first_wave = [0xF100 + k for k in range(16)]
    for k, e in enumerate(first_wave):
        _step_insert(reg, truth, SimExpertLayer(e, mask_range(0, 39), True, 3072, k))
        _step_insert(reg, truth, SimExpertLayer(e, 1 << 40, False, 4096, k))
    assert reg.count == 32
    # Clear odd-indexed engines (8 engines x 2 formats = 16 slots freed)
    cleared = first_wave[1::2]
    for e in cleared:
        _step_clear(reg, truth, e)
    assert reg.count == 16
    verify_registry_invariants(reg, truth, first_wave)
    # Refill 8 brand-new engines x 2 formats = back to 32 slots
    second_wave = [0xF200 + k for k in range(8)]
    for k, e in enumerate(second_wave):
        _step_insert(reg, truth, SimExpertLayer(e, mask_range(0, 39), True, 3100 + k, k))
        _step_insert(reg, truth, SimExpertLayer(e, 1 << 40, False, 4100 + k, k))
    assert reg.count == 32
    verify_registry_invariants(reg, truth, first_wave + second_wave)


CCT_SCENARIOS: Tuple[CctScenario, ...] = (
    CctScenario("CCT-01", ("R01", "R02"), "Single-GPU U4 all-layers baseline", _cct_01_single_gpu_u4_baseline),
    CctScenario("CCT-02", ("R01", "R02"), "Dual-GPU split=21 U3-then-U4 dual registration", _cct_02_dual_gpu_split21_u3_then_u4),
    CctScenario("CCT-03", ("R02",), "Dual-GPU split=21 reverse order U4-then-U3", _cct_03_dual_gpu_split21_u4_then_u3),
    CctScenario("CCT-04", ("R02", "R04"), "Dual-GPU split=22 -> split=23 clear+re-register", _cct_04_dual_gpu_split22_and_split23),
    CctScenario("CCT-05", ("R02",), "Single-GPU 41 layers: U3 blk.0..39 + U4 blk.40", _cct_05_single_gpu_41_layers_u3_main_u4_blk40),
    CctScenario("CCT-06", ("R02", "R03"), "No-clear partial overlap U4[0..40] -> U3[0..39] preserves blk.40", _cct_06_no_clear_partial_overlap_u4_to_u3_keeps_blk40),
    CctScenario("CCT-07", ("R02", "R03"), "No-clear full roundtrip U4 -> U3 -> U4", _cct_07_no_clear_full_roundtrip_u4_u3_u4),
    CctScenario("CCT-08", ("R03",), "Partial overlap strip isolation across engines", _cct_08_partial_overlap_cross_engine_isolation),
    CctScenario("CCT-09", ("R04",), "clear_engine removes BOTH U3 & U4 of target, preserves peers", _cct_09_clear_engine_removes_both_formats_preserves_peer),
    CctScenario("CCT-10", ("R01", "R04"), "40 clear+dual-register rebuild cycles zero leak", _cct_10_clear_and_rebuild_cycles_no_leak),
    CctScenario("CCT-11", ("R01", "R03"), "Dead-slot reuse across engines without clear_engine", _cct_11_dead_slot_reuse_without_clear_100_engines),
    CctScenario("CCT-12", ("R01", "R03"), "Empty layer_mask==0 no slot leak & no peer harm", _cct_12_zero_mask_new_engine_no_slot_leak_no_peer_harm),
    CctScenario("CCT-13", ("R03",), "Null engine_key safely ignored", _cct_13_null_engine_key_safe_reject),
    CctScenario("CCT-14", ("R01", "R02"), "Full 32-slot capacity (16 engines x 2 formats) + in-place update", _cct_14_full_capacity_16_engines_x_2_formats_32_slots),
    CctScenario("CCT-15", ("R01",), "High-bit 32/63 shift precision + il=-1/64 OOB guard", _cct_15_high_bit_63_and_oob_64_boundary),
    CctScenario("CCT-16", ("R02", "R03"), "Interleaved even/odd checkerboard bitmask partial shift", _cct_16_interleaved_even_odd_layer_migration),
    CctScenario("CCT-17", ("R02",), "Repeated same-composite-key in-place payload refresh", _cct_17_same_key_in_place_update_payload_refresh),
    CctScenario("CCT-18", ("R04",), "clear_engine on nonexistent / null engine is no-op", _cct_18_clear_nonexistent_engine_noop),
    CctScenario("CCT-19", ("R02", "R03"), "Same-key dead-slot reactivation while stripping peer to zero", _cct_19_reactivate_dead_same_key_while_peer_stripped),
    CctScenario("CCT-20", ("R01", "R04"), "Full 32-slot -> clear half -> refill 16 slots zero ghosts", _cct_20_full_32_clear_half_refill_zero_ghosts),
)


# =============================================================================
# Section 3: C++ Lexical + Control-Flow Semantic Contract Auditor
# =============================================================================


def strip_cpp_comments_and_strings(src: str) -> str:
    """Strip C++ comments and string/char literal bodies while preserving structure & newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        # Line comment
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        # Block comment
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            out.append(" ")
            continue
        # Raw string literal R"delim(...)delim"
        if ch == "R" and nxt == '"':
            j = i + 2
            while j < n and src[j] != "(" and src[j] != "\n":
                j += 1
            if j < n and src[j] == "(":
                delim = src[i + 2 : j]
                end_seq = ")" + delim + '"'
                k = src.find(end_seq, j + 1)
                if k != -1:
                    out.append('""')
                    out.append("\n" * src[i : k + len(end_seq)].count("\n"))
                    i = k + len(end_seq)
                    continue
        # Double-quoted string
        if ch == '"':
            out.append('""')
            i += 1
            while i < n and src[i] != '"':
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            i += 1
            continue
        # Char literal
        if ch == "'":
            out.append("''")
            i += 1
            while i < n and src[i] != "'":
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                else:
                    i += 1
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def match_balanced(s: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching close_ch for s[open_idx] == open_ch, or -1."""
    if open_idx < 0 or open_idx >= len(s) or s[open_idx] != open_ch:
        return -1
    depth = 0
    for i in range(open_idx, len(s)):
        c = s[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_struct_body(clean_src: str, struct_name: str) -> Optional[str]:
    m = re.search(rf"\b(?:struct|class)\s+{re.escape(struct_name)}\b[^{{;]*\{{", clean_src)
    if not m:
        return None
    open_idx = m.end() - 1
    close_idx = match_balanced(clean_src, open_idx, "{", "}")
    if close_idx < 0:
        return None
    return clean_src[open_idx + 1 : close_idx]


def extract_method_body(container: str, method_name: str) -> Optional[str]:
    """Extract body `{...}` of a C++ method/function definition (ignoring call sites)."""
    pat = re.compile(rf"\b{re.escape(method_name)}\s*\(")
    for m in pat.finditer(container):
        paren_open = m.end() - 1
        paren_close = match_balanced(container, paren_open, "(", ")")
        if paren_close < 0:
            continue
        # Check trailing qualifiers between `)` and `{`
        rest = container[paren_close + 1 :]
        q = re.match(
            r"^\s*(?:(?:const|noexcept(?:\s*\([^)]*\))?|override|final|constexpr)\s*)*\{",
            rest,
        )
        if not q:
            continue
        brace_open = paren_close + 1 + q.end() - 1
        brace_close = match_balanced(container, brace_open, "{", "}")
        if brace_close < 0:
            continue
        return container[brace_open + 1 : brace_close]
    return None


def _skip_ws(s: str, i: int) -> int:
    n = len(s)
    while i < n and s[i].isspace():
        i += 1
    return i


def _read_statement(s: str, i: int) -> Tuple[str, int]:
    """Parse one C++ statement starting at index i; returns (stmt_text, next_idx)."""
    n = len(s)
    i = _skip_ws(s, i)
    if i >= n:
        return "", n
    if s[i] == "{":
        end = match_balanced(s, i, "{", "}")
        return (s[i : end + 1], end + 1) if end >= 0 else (s[i:], n)

    # Control headers that wrap a sub-statement
    for kw in ("if", "for", "while", "switch"):
        if re.match(rf"\b{kw}\b", s[i:]):
            p = _skip_ws(s, i + len(kw))
            if p < n and s[p] == "(":
                p_end = match_balanced(s, p, "(", ")")
                if p_end >= 0:
                    _, body_end = _read_statement(s, p_end + 1)
                    nxt = _skip_ws(s, body_end)
                    if kw == "if" and re.match(r"\belse\b", s[nxt:]):
                        _, else_end = _read_statement(s, nxt + 4)
                        return s[i:else_end], else_end
                    return s[i:body_end], body_end

    # Plain statement ending with ';' at paren/brace depth 0
    depth_p = 0
    depth_b = 0
    j = i
    while j < n:
        c = s[j]
        if c == "(":
            depth_p += 1
        elif c == ")":
            depth_p = max(0, depth_p - 1)
        elif c == "{":
            depth_b += 1
        elif c == "}":
            if depth_b == 0:
                return s[i:j], j
            depth_b -= 1
        elif c == ";" and depth_p == 0 and depth_b == 0:
            return s[i : j + 1], j + 1
        j += 1
    return s[i:], n


def _split_block_statements(block_body: str) -> List[str]:
    stmts: List[str] = []
    i = 0
    n = len(block_body)
    while i < n:
        i = _skip_ws(block_body, i)
        if i >= n:
            break
        stmt, nxt = _read_statement(block_body, i)
        if nxt <= i:
            break
        if stmt.strip():
            stmts.append(stmt.strip())
        i = nxt
    return stmts


def _unwrap_block(stmt: str) -> str:
    st = stmt.strip()
    if st.startswith("{") and st.endswith("}"):
        if match_balanced(st, 0, "{", "}") == len(st) - 1:
            return st[1:-1]
    return st


@dataclasses.dataclass
class LeafStmtEvent:
    stmt: str
    cond_chain: Tuple[Tuple[bool, str], ...]  # (is_positive, condition_expr)
    in_loop: bool


def _collect_leaf_events(
    code: str,
    cond_chain: Tuple[Tuple[bool, str], ...] = (),
    in_loop: bool = False,
) -> List[LeafStmtEvent]:
    """Walk C++ statement tree and record each leaf statement with its active guard predicates."""
    events: List[LeafStmtEvent] = []
    active_chain = list(cond_chain)
    for stmt in _split_block_statements(code):
        if stmt.startswith("{") and stmt.endswith("}") and match_balanced(stmt, 0, "{", "}") == len(stmt) - 1:
            events.extend(_collect_leaf_events(stmt[1:-1], tuple(active_chain), in_loop))
            continue

        # `if (...) then [else ...]`
        m_if = re.match(r"^if\s*\(", stmt)
        if m_if:
            p_open = m_if.end() - 1
            p_close = match_balanced(stmt, p_open, "(", ")")
            if p_close > 0:
                cond_expr = stmt[p_open + 1 : p_close].strip()
                then_stmt, after_then = _read_statement(stmt, p_close + 1)
                rest = stmt[after_then:].lstrip()
                else_stmt = ""
                if re.match(r"^else\b", rest):
                    else_stmt = rest[4:].strip()

                events.extend(
                    _collect_leaf_events(
                        _unwrap_block(then_stmt),
                        tuple(active_chain) + ((True, cond_expr),),
                        in_loop,
                    )
                )
                if else_stmt:
                    events.extend(
                        _collect_leaf_events(
                            _unwrap_block(else_stmt),
                            tuple(active_chain) + ((False, cond_expr),),
                            in_loop,
                        )
                    )
                else:
                    # Early-exit guard (`if (cond) { ... return/continue; }`) implies !cond for
                    # subsequent statements in the enclosing block.
                    then_leafs = _split_block_statements(_unwrap_block(then_stmt))
                    if then_leafs and re.search(r"\b(?:return|continue)\b", then_leafs[-1]):
                        active_chain.append((False, cond_expr))
                continue

        # `for (...) body` / `while (...) body`
        m_loop = re.match(r"^(?:for|while)\s*\(", stmt)
        if m_loop:
            p_open = m_loop.end() - 1
            p_close = match_balanced(stmt, p_open, "(", ")")
            if p_close > 0:
                loop_body, _ = _read_statement(stmt, p_close + 1)
                events.extend(
                    _collect_leaf_events(
                        _unwrap_block(loop_body),
                        tuple(active_chain),
                        in_loop=True,
                    )
                )
                continue

        events.append(LeafStmtEvent(stmt=stmt, cond_chain=tuple(active_chain), in_loop=in_loop))
    return events


def _eval_simple_int_expr(expr: str) -> Optional[int]:
    expr = expr.strip()
    if not re.fullmatch(r"[0-9a-fA-FxXuUlL\s+\-*/()<>]+", expr):
        return None
    cleaned = re.sub(r"([0-9a-fA-FxX]+)[uUlL]+\b", r"\1", expr)
    try:
        val = eval(cleaned, {"__builtins__": {}}, {})  # noqa: S307 (strictly numeric regex-gated)
        return int(val)
    except Exception:
        return None


def _find_entry_aliases(body: str) -> Set[str]:
    aliases: Set[str] = set()
    for m in re.finditer(
        r"\b(?:auto|ImmaU4ExpertLayer|const\s+auto|const\s+ImmaU4ExpertLayer)\s*[&*]\s*(\w+)\s*=\s*&?\s*entries\s*\[",
        body,
    ):
        aliases.add(m.group(1))
    return aliases


def _entry_member_re(aliases: Set[str], field: str) -> str:
    heads = [r"entries\s*\[[^\]]+\]"] + [rf"\b{re.escape(a)}\b" for a in sorted(aliases)]
    return rf"(?:{'|'.join(heads)})\s*(?:\.|->)\s*{re.escape(field)}\b"


def _entry_obj_re(aliases: Set[str]) -> str:
    heads = [r"entries\s*\[[^\]]+\]"] + [rf"\b{re.escape(a)}\b" for a in sorted(aliases)]
    return rf"(?:{'|'.join(heads)})"


def _find_info_mask_aliases(body: str) -> Set[str]:
    aliases: Set[str] = {r"info\s*\.\s*layer_mask"}
    for m in re.finditer(
        r"\b(?:const\s+)?(?:uint64_t|std::uint64_t|unsigned\s+long\s+long|auto)\s+(\w+)\s*=\s*info\s*\.\s*layer_mask\b",
        body,
    ):
        aliases.add(rf"\b{re.escape(m.group(1))}\b")
    return aliases


def _cond_asserts_same_engine(cond_chain: Sequence[Tuple[bool, str]], aliases: Set[str]) -> bool:
    ek = _entry_member_re(aliases, "engine_key")
    eq_pat = rf"(?:{ek}\s*==\s*info\s*\.\s*engine_key|info\s*\.\s*engine_key\s*==\s*{ek})"
    ne_pat = rf"(?:{ek}\s*!=\s*info\s*\.\s*engine_key|info\s*\.\s*engine_key\s*!=\s*{ek})"
    for is_pos, cond in cond_chain:
        if is_pos and re.search(eq_pat, cond):
            return True
        if (not is_pos) and re.search(ne_pat, cond):
            return True
    return False


def _cond_asserts_same_u3(cond_chain: Sequence[Tuple[bool, str]], aliases: Set[str]) -> bool:
    u3 = _entry_member_re(aliases, "is_u3")
    eq_pat = rf"(?:{u3}\s*==\s*info\s*\.\s*is_u3|info\s*\.\s*is_u3\s*==\s*{u3})"
    ne_pat = rf"(?:{u3}\s*!=\s*info\s*\.\s*is_u3|info\s*\.\s*is_u3\s*!=\s*{u3})"
    for is_pos, cond in cond_chain:
        if is_pos and re.search(eq_pat, cond):
            return True
        if (not is_pos) and re.search(ne_pat, cond):
            return True
    return False


def _cond_asserts_diff_u3(cond_chain: Sequence[Tuple[bool, str]], aliases: Set[str]) -> bool:
    u3 = _entry_member_re(aliases, "is_u3")
    eq_pat = rf"(?:{u3}\s*==\s*info\s*\.\s*is_u3|info\s*\.\s*is_u3\s*==\s*{u3})"
    ne_pat = rf"(?:{u3}\s*!=\s*info\s*\.\s*is_u3|info\s*\.\s*is_u3\s*!=\s*{u3})"
    for is_pos, cond in cond_chain:
        if is_pos and re.search(ne_pat, cond):
            return True
        if (not is_pos) and re.search(eq_pat, cond):
            return True
    return False


def _cond_asserts_nonzero_info_mask(
    cond_chain: Sequence[Tuple[bool, str]], mask_aliases: Set[str]
) -> bool:
    m_re = f"(?:{'|'.join(sorted(mask_aliases))})"
    for is_pos, cond in cond_chain:
        if is_pos:
            if re.search(rf"{m_re}\s*!=\s*0(?:ULL|ull|u|U)?\b", cond):
                return True
            if re.search(rf"\b0(?:ULL|ull|u|U)?\s*!=\s*{m_re}", cond):
                return True
            if re.search(rf"(?:^|[(&|!])\s*{m_re}\s*(?:$|[)&|])", cond) and not re.search(
                rf"!\s*{m_re}", cond
            ):
                return True
        else:
            if re.search(rf"{m_re}\s*==\s*0(?:ULL|ull|u|U)?\b", cond):
                return True
            if re.search(rf"\b0(?:ULL|ull|u|U)?\s*==\s*{m_re}", cond):
                return True
            if re.search(rf"!\s*{m_re}", cond):
                return True
    return False


def _cond_asserts_nonnull_info_engine(cond_chain: Sequence[Tuple[bool, str]]) -> bool:
    ek = r"info\s*\.\s*engine_key"
    for is_pos, cond in cond_chain:
        if is_pos:
            if re.search(rf"{ek}\s*!=\s*(?:nullptr|0|NULL)\b", cond):
                return True
            if re.search(rf"\b(?:nullptr|0|NULL)\s*!=\s*{ek}", cond):
                return True
            if re.search(rf"(?:^|[(&|])\s*{ek}\s*(?:$|[)&|])", cond) and not re.search(
                rf"!\s*{ek}", cond
            ):
                return True
        else:
            if re.search(rf"!\s*{ek}", cond):
                return True
            if re.search(rf"{ek}\s*==\s*(?:nullptr|0|NULL)\b", cond):
                return True
            if re.search(rf"\b(?:nullptr|0|NULL)\s*==\s*{ek}", cond):
                return True
    return False


def _cond_asserts_zero_entry_mask(cond_chain: Sequence[Tuple[bool, str]], aliases: Set[str]) -> bool:
    em = _entry_member_re(aliases, "layer_mask")
    for is_pos, cond in cond_chain:
        if is_pos:
            if re.search(rf"{em}\s*==\s*0(?:ULL|ull|u|U)?\b", cond):
                return True
            if re.search(rf"!\s*{em}", cond):
                return True
        else:
            if re.search(rf"{em}\s*!=\s*0(?:ULL|ull|u|U)?\b", cond):
                return True
    return False


def _audit_lock_discipline_in_method(body: str, method_name: str, errors: List[str]) -> None:
    """Verify `acq()` / `rel()` pairing and no lock-leaking early returns after `acq()`."""
    has_acq = bool(re.search(r"\bacq\s*\(\s*\)", body))
    has_rel = bool(re.search(r"\brel\s*\(\s*\)", body))
    if not has_acq or not has_rel:
        errors.append(
            f"R01: `{method_name}()` must pair spinlock `acq()` and `rel()` "
            f"(found acq={has_acq}, rel={has_rel})"
        )
        return

    # Walk top-level + nested statements sequentially; once `acq()` is seen,
    # any `return` must be preceded in the same local block by `rel()`.
    def check_returns_after_acq(code: str, locked: bool) -> bool:
        stmts = _split_block_statements(code)
        prev_was_rel = False
        for stmt in stmts:
            if stmt.startswith("{") and stmt.endswith("}") and match_balanced(stmt, 0, "{", "}") == len(stmt) - 1:
                locked = check_returns_after_acq(stmt[1:-1], locked)
                prev_was_rel = False
                continue

            m_if = re.match(r"^if\s*\(", stmt)
            if m_if:
                p_open = m_if.end() - 1
                p_close = match_balanced(stmt, p_open, "(", ")")
                if p_close > 0:
                    then_stmt, after_then = _read_statement(stmt, p_close + 1)
                    rest = stmt[after_then:].lstrip()
                    else_stmt = rest[4:].strip() if re.match(r"^else\b", rest) else ""
                    check_returns_after_acq(_unwrap_block(then_stmt), locked)
                    if else_stmt:
                        check_returns_after_acq(_unwrap_block(else_stmt), locked)
                    prev_was_rel = False
                    continue

            m_loop = re.match(r"^(?:for|while)\s*\(", stmt)
            if m_loop:
                p_open = m_loop.end() - 1
                p_close = match_balanced(stmt, p_open, "(", ")")
                if p_close > 0:
                    loop_body, _ = _read_statement(stmt, p_close + 1)
                    check_returns_after_acq(_unwrap_block(loop_body), locked)
                    prev_was_rel = False
                    continue

            if re.search(r"\bacq\s*\(\s*\)", stmt):
                locked = True
                prev_was_rel = False
            elif re.search(r"\brel\s*\(\s*\)", stmt):
                locked = False
                prev_was_rel = True
            elif re.match(r"^return\b", stmt):
                if locked and not prev_was_rel:
                    errors.append(
                        f"R01: `{method_name}()` executes `{stmt}` while holding spinlock "
                        "without prior `rel()` (deadlock risk!)"
                    )
                prev_was_rel = False
            else:
                prev_was_rel = False
        return locked

    check_returns_after_acq(body, locked=False)


def audit_u4_expert_registry_source(src: str) -> List[str]:
    """Static semantic contract audit for `U4ExpertRegistry` (R01..R04)."""
    errors: List[str] = []
    clean = strip_cpp_comments_and_strings(src)
    reg_body = extract_struct_body(clean, "U4ExpertRegistry")
    if reg_body is None:
        return ["R01: Could not locate `struct U4ExpertRegistry` definition"]

    # -------------------------------------------------------------------------
    # R01: Capacity >= 32, lock-free find, spinlock Chesterton's fence
    # -------------------------------------------------------------------------
    kmax_val: Optional[int] = None
    m_kmax = re.search(
        r"\b(?:static\s+)?(?:constexpr|const)\s+(?:int|size_t|std::size_t|unsigned)\s+kMaxEngines\s*=\s*([^;]+);",
        reg_body,
    )
    if m_kmax:
        kmax_val = _eval_simple_int_expr(m_kmax.group(1))
    else:
        m_enum = re.search(r"\benum\b[^{]*\{[^}]*\bkMaxEngines\s*=\s*([^,}]+)", reg_body)
        if m_enum:
            kmax_val = _eval_simple_int_expr(m_enum.group(1))

    if kmax_val is None or kmax_val < 32:
        errors.append(
            f"R01: `U4ExpertRegistry::kMaxEngines` must be >= 32 for 2-format dual registration "
            f"(got {kmax_val!r})"
        )

    if not re.search(r"\bImmaU4ExpertLayer\s+entries\s*\[\s*kMaxEngines\s*\]", reg_body):
        errors.append("R01: `entries` array must be sized by `kMaxEngines`")

    # Chesterton's fence: spinlock only, forbid std::mutex / lock_guard
    for forbidden in (
        r"\bstd::mutex\b",
        r"\bstd::shared_mutex\b",
        r"\bstd::recursive_mutex\b",
        r"\bstd::timed_mutex\b",
        r"\bpthread_mutex_t\b",
        r"\bstd::lock_guard\b",
        r"\bstd::unique_lock\b",
        r"\bstd::scoped_lock\b",
    ):
        if re.search(forbidden, reg_body):
            errors.append(
                f"R01: Chesterton's fence violated — forbidden mutex/lock type `{forbidden}` "
                "in `U4ExpertRegistry` (must keep zero-dynamic-init `std::atomic<bool>` spinlock)"
            )

    if not re.search(r"\bstd::atomic\s*<\s*bool\s*>\s+\w+", reg_body):
        errors.append("R01: `U4ExpertRegistry` must retain `std::atomic<bool>` spinlock member")

    acq_body = extract_method_body(reg_body, "acq")
    rel_body = extract_method_body(reg_body, "rel")
    if acq_body is None or not re.search(r"memory_order_(?:acquire|acq_rel|seq_cst)", acq_body):
        errors.append("R01: `acq()` missing acquire-semantics atomic lock acquisition")
    if rel_body is None or not re.search(r"store\s*\(\s*false\s*,\s*std::memory_order_(?:release|seq_cst)", rel_body):
        errors.append("R01: `rel()` missing release-semantics `store(false, std::memory_order_release)`")

    # `find()` contract
    find_body = extract_method_body(reg_body, "find")
    if find_body is None:
        errors.append("R01: Could not locate `U4ExpertRegistry::find()`")
    else:
        for bad_lock in (r"\bacq\s*\(", r"\brel\s*\(", r"\block\s*\.\s*(?:exchange|store|compare_exchange)"):
            if re.search(bad_lock, find_body):
                errors.append(f"R01: `find()` MUST remain lock-free (found `{bad_lock}`)")

        count_loads = re.findall(r"\bcount\s*\.\s*load\s*\(([^)]*)\)", find_body)
        if not count_loads:
            errors.append("R01: `find()` must load `count` via `count.load(std::memory_order_acquire)`")
        else:
            for arg in count_loads:
                a = arg.strip()
                if "memory_order_relaxed" in a:
                    errors.append("R01: `find()` must NOT use `memory_order_relaxed` on `count.load()`")
                elif a and ("memory_order_acquire" not in a and "memory_order_seq_cst" not in a):
                    errors.append(f"R01: `find()` `count.load({a})` must use acquire/seq_cst semantics")

        has_null_guard = bool(
            re.search(r"!\s*engine_key\b|\bengine_key\s*==\s*(?:nullptr|0|NULL)\b|\b(?:nullptr|0|NULL)\s*==\s*engine_key\b", find_body)
        )
        has_unsigned_range_guard = bool(
            re.search(r"(?:static_cast\s*<\s*unsigned(?:\s+int)?\s*>\s*\(\s*il\s*\)|unsigned\s*\(\s*il\s*\))\s*(?:>=\s*64|>\s*63)", find_body)
        )
        has_lo_guard = has_unsigned_range_guard or bool(re.search(r"\bil\s*<\s*0\b|\b0\s*>\s*il\b", find_body))
        has_hi_guard = has_unsigned_range_guard or bool(re.search(r"\bil\s*>=\s*64\b|\bil\s*>\s*63\b|\b64\s*<=\s*il\b|\b63\s*<\s*il\b", find_body))
        if not (has_null_guard and has_lo_guard and has_hi_guard):
            errors.append(
                f"R01: `find()` must guard `!engine_key || il < 0 || il >= 64` "
                f"(null={has_null_guard}, lo={has_lo_guard}, hi={has_hi_guard})"
            )

        has_64bit_shift = bool(
            re.search(
                r"(?:(?:std::)?uint64_t\s*\(\s*1\s*\)|(?:std::)?uint64_t\s*\{\s*1\s*\}|static_cast\s*<\s*(?:std::)?uint64_t\s*>\s*\(\s*1\s*\)|1[uU][lL]{2})\s*<<",
                find_body,
            )
        )
        if not has_64bit_shift:
            errors.append("R01: `find()` must form 64-bit mask via `uint64_t(1) << ...` / `1ULL << ...` (forbid 32-bit `1 << il` UB)")

    # -------------------------------------------------------------------------
    # R02 + R03: `insert()` composite key, complementary strip, dead-slot reuse,
    #            null-engine & zero-mask guards, release store
    # -------------------------------------------------------------------------
    insert_body = extract_method_body(reg_body, "insert")
    if insert_body is None:
        errors.append("R02: Could not locate `U4ExpertRegistry::insert()`")
    else:
        _audit_lock_discipline_in_method(insert_body, "insert", errors)

        # R01 release store check on insert
        ins_stores = re.findall(r"\bcount\s*\.\s*store\s*\(([^;]+)\)", insert_body)
        if not ins_stores:
            errors.append("R01: `insert()` must publish grown `count` via `count.store(..., std::memory_order_release)`")
        else:
            for st_args in ins_stores:
                if "memory_order_relaxed" in st_args or (
                    "memory_order_release" not in st_args
                    and "memory_order_seq_cst" not in st_args
                    and "," in st_args
                ):
                    errors.append(
                        f"R01: `insert()` `count.store({st_args.strip()})` must use `std::memory_order_release`"
                    )

        aliases = _find_entry_aliases(insert_body)
        mask_aliases = _find_info_mask_aliases(insert_body)
        leaf_events = _collect_leaf_events(insert_body)

        entry_obj = _entry_obj_re(aliases)
        entry_mask = _entry_member_re(aliases, "layer_mask")
        mask_expr = f"(?:{'|'.join(sorted(mask_aliases))})"

        # Track index vars assigned inside composite-key match or dead-slot detection
        composite_match_vars: Set[str] = set()
        single_key_match_vars: Set[str] = set()
        dead_slot_vars: Set[str] = set()

        found_composite_update = False
        found_legacy_single_key_clobber = False
        found_valid_complementary_strip = False
        found_cross_engine_strip = False
        found_whole_peer_zero = False
        found_dead_slot_reuse = False
        found_compaction_in_insert = False
        found_unguarded_zero_mask_alloc = False
        found_unguarded_null_engine_write = False

        # First pass: identify index variables recorded in loops
        for ev in leaf_events:
            st = ev.stmt
            # e.g., `match_idx = i;` / `dead_idx = i;`
            m_idx = re.match(r"^(\w+)\s*=\s*(\w+)\s*;$", st)
            if m_idx and ev.in_loop:
                lhs = m_idx.group(1)
                if _cond_asserts_same_engine(ev.cond_chain, aliases):
                    if _cond_asserts_same_u3(ev.cond_chain, aliases):
                        composite_match_vars.add(lhs)
                    elif not _cond_asserts_diff_u3(ev.cond_chain, aliases) and not _cond_asserts_zero_entry_mask(ev.cond_chain, aliases):
                        single_key_match_vars.add(lhs)
                if _cond_asserts_zero_entry_mask(ev.cond_chain, aliases):
                    dead_slot_vars.add(lhs)

        # Second pass: verify semantic writes and guards
        for ev in leaf_events:
            st = ev.stmt

            # Check entry writes (`entries[X] = info;` or `e = info;`)
            m_assign = re.search(rf"({entry_obj})\s*=\s*info\s*;", st)
            if m_assign:
                lhs_expr = m_assign.group(1)
                if not _cond_asserts_nonnull_info_engine(ev.cond_chain):
                    found_unguarded_null_engine_write = True

                # Case A: direct inside loop
                if ev.in_loop:
                    if _cond_asserts_same_engine(ev.cond_chain, aliases) and _cond_asserts_same_u3(ev.cond_chain, aliases):
                        found_composite_update = True
                    elif _cond_asserts_same_engine(ev.cond_chain, aliases) and not _cond_asserts_diff_u3(ev.cond_chain, aliases) and not _cond_asserts_zero_entry_mask(ev.cond_chain, aliases):
                        found_legacy_single_key_clobber = True
                    elif _cond_asserts_zero_entry_mask(ev.cond_chain, aliases):
                        found_dead_slot_reuse = True
                        if not _cond_asserts_nonzero_info_mask(ev.cond_chain, mask_aliases):
                            found_unguarded_zero_mask_alloc = True
                else:
                    # Case B: post-loop indexed write `entries[var] = info;`
                    m_sub = re.search(r"entries\s*\[\s*(\w+)(?:\s*\+\+)?\s*\]", lhs_expr)
                    idx_var = m_sub.group(1) if m_sub else ""
                    if idx_var in composite_match_vars:
                        found_composite_update = True
                    elif idx_var in single_key_match_vars:
                        found_legacy_single_key_clobber = True
                    elif idx_var in dead_slot_vars:
                        found_dead_slot_reuse = True
                        if not _cond_asserts_nonzero_info_mask(ev.cond_chain, mask_aliases):
                            found_unguarded_zero_mask_alloc = True
                    else:
                        # Fresh slot append (`entries[n] = info;` or `entries[dst++] = info;`)
                        if not _cond_asserts_nonzero_info_mask(ev.cond_chain, mask_aliases):
                            found_unguarded_zero_mask_alloc = True

            # Check complementary bitmask strip (`layer_mask &= ~info.layer_mask` or `= layer_mask & ~info.layer_mask`)
            is_bit_strip = bool(
                re.search(rf"{entry_mask}\s*&=\s*~\s*\(?{mask_expr}\)?", st)
                or re.search(rf"{entry_mask}\s*=\s*{entry_mask}\s*&\s*~\s*\(?{mask_expr}\)?", st)
            )
            if is_bit_strip:
                same_eng = _cond_asserts_same_engine(ev.cond_chain, aliases)
                diff_u3 = _cond_asserts_diff_u3(ev.cond_chain, aliases)
                if same_eng and diff_u3:
                    found_valid_complementary_strip = True
                elif not same_eng:
                    found_cross_engine_strip = True

            # Check destructive whole-mask zeroing on peer (`layer_mask = 0;`)
            if re.search(rf"{entry_mask}\s*=\s*0(?:ULL|ull|u|U)?\s*;", st):
                if _cond_asserts_same_engine(ev.cond_chain, aliases) and _cond_asserts_diff_u3(ev.cond_chain, aliases):
                    found_whole_peer_zero = True

            # Check compaction loop removing `layer_mask == 0` dead slots inside `insert()`
            if ev.in_loop and re.search(r"entries\s*\[\s*\w+\s*\]\s*=\s*entries\s*\[\s*\w+\s*\]", st):
                for is_pos, cond in ev.cond_chain:
                    if is_pos and re.search(rf"{entry_mask}\s*!=\s*0", cond):
                        found_compaction_in_insert = True

        # Check also if dead-slot reuse scans non-matching engines (not trapped solely inside
        # `if (engine_key == info.engine_key)`!).
        has_global_dead_scan = found_compaction_in_insert
        if found_dead_slot_reuse:
            for ev in leaf_events:
                if ev.in_loop and _cond_asserts_zero_entry_mask(ev.cond_chain, aliases):
                    if not _cond_asserts_same_engine(ev.cond_chain, aliases):
                        has_global_dead_scan = True
                        break

        if found_legacy_single_key_clobber:
            errors.append(
                "R02: `insert()` contains legacy single-key overwrite on `engine_key` "
                "without checking `is_u3 == info.is_u3` (clobbers dual U3/U4 registration!)"
            )
        if not found_composite_update:
            errors.append(
                "R02: `insert()` must match existing entries by composite key "
                "`(engine_key == info.engine_key && is_u3 == info.is_u3)`"
            )
        if found_whole_peer_zero:
            errors.append(
                "R03: `insert()` destroys non-overlapping peer layers by setting `layer_mask = 0`; "
                "must strip only overlapping bits via `layer_mask &= ~info.layer_mask`"
            )
        if found_cross_engine_strip:
            errors.append(
                "R03: `insert()` strips `layer_mask` without guarding `engine_key == info.engine_key` "
                "(cross-engine corruption risk!)"
            )
        if not found_valid_complementary_strip:
            errors.append(
                "R03: `insert()` must strip overlapping bits from same-engine opposite-`is_u3` "
                "entry via `layer_mask &= ~info.layer_mask`"
            )
        if not (found_dead_slot_reuse or found_compaction_in_insert):
            errors.append(
                "R03: `insert()` must reuse dead slots (`layer_mask == 0`) or compact dead slots "
                "so repeated format transitions cannot exhaust `kMaxEngines`"
            )
        elif not has_global_dead_scan:
            errors.append(
                "R03: `insert()` dead-slot detection is restricted to `engine_key == info.engine_key` "
                "only; must also recycle dead slots (`layer_mask == 0`) left by other engines"
            )
        if found_unguarded_zero_mask_alloc:
            errors.append(
                "R03: `insert()` can allocate/fill a new slot for `info.layer_mask == 0` "
                "(leaks table capacity; must guard new-slot allocation with `info.layer_mask != 0`)"
            )
        if found_unguarded_null_engine_write:
            errors.append(
                "R03: `insert()` writes into `entries` without guarding `!info.engine_key` / "
                "`info.engine_key == nullptr`"
            )

    # -------------------------------------------------------------------------
    # R04: `clear_engine()` removes ALL entries for target engine, compacts,
    #      preserves peers, publishes via release store
    # -------------------------------------------------------------------------
    clear_body = extract_method_body(reg_body, "clear_engine")
    if clear_body is None:
        errors.append("R04: Could not locate `U4ExpertRegistry::clear_engine()`")
    else:
        _audit_lock_discipline_in_method(clear_body, "clear_engine", errors)

        clear_stores = re.findall(r"\bcount\s*\.\s*store\s*\(([^;]+)\)", clear_body)
        if not clear_stores:
            errors.append(
                "R04: `clear_engine()` must compact and publish new count via "
                "`count.store(dst, std::memory_order_release)`"
            )
        else:
            for st_args in clear_stores:
                if "memory_order_relaxed" in st_args or (
                    "memory_order_release" not in st_args
                    and "memory_order_seq_cst" not in st_args
                    and "," in st_args
                ):
                    errors.append(
                        f"R04: `clear_engine()` `count.store({st_args.strip()})` must use "
                        "`std::memory_order_release`"
                    )
                if re.match(r"^\s*0\s*(?:,|$)", st_args):
                    errors.append(
                        "R04: `clear_engine()` wipes all engines via `count.store(0, ...)` "
                        "instead of filtering only `engine_key`"
                    )

        # Verify loop scans all entries without early `break`/`return` and retains `!= engine_key`
        clear_events = _collect_leaf_events(clear_body)
        in_loop_events = [ev for ev in clear_events if ev.in_loop]
        if not in_loop_events:
            errors.append("R04: `clear_engine()` must iterate over all `0..n-1` entries")
        else:
            for ev in in_loop_events:
                if re.search(r"\b(?:break|return)\b", ev.stmt):
                    errors.append(
                        f"R04: `clear_engine()` exits loop early via `{ev.stmt}` "
                        "(drops only 1 of 2 format entries for target engine!)"
                    )

            keeps_other_engines = any(
                re.search(r"entries\s*\[\s*\w+\s*\]\s*=\s*entries\s*\[\s*\w+\s*\]", ev.stmt)
                and any(
                    (is_pos and re.search(r"engine_key\s*!=\s*engine_key|!=\s*engine_key", c))
                    or ((not is_pos) and re.search(r"engine_key\s*==\s*engine_key|==\s*engine_key", c))
                    for is_pos, c in ev.cond_chain
                )
                for ev in in_loop_events
            )
            if not keeps_other_engines:
                errors.append(
                    "R04: `clear_engine()` must compact surviving entries where "
                    "`entries[i].engine_key != engine_key`"
                )

    return errors


def _extract_if_blocks_by_cond(code: str, cond_regex: str) -> List[str]:
    """Extract full brace-balanced bodies of all `if (<cond>) { ... }` matching `cond_regex`."""
    blocks: List[str] = []
    for m in re.finditer(r"\bif\s*\(", code):
        p_open = m.end() - 1
        p_close = match_balanced(code, p_open, "(", ")")
        if p_close < 0:
            continue
        cond = code[p_open + 1 : p_close].strip()
        if not re.search(cond_regex, cond):
            continue
        stmt, _ = _read_statement(code, p_close + 1)
        blocks.append(_unwrap_block(stmt))
    return blocks


def audit_seams_dual_register_closure(seams_src: str) -> List[str]:
    """Audit Wave M10-B1 dual-registration call site in `seams.cpp` (R05 closure)."""
    errors: List[str] = []
    clean = strip_cpp_comments_and_strings(seams_src)
    fn_body = extract_method_body(clean, "musa_fill_expert_cache")
    if fn_body is None:
        return ["R05: Could not locate `musa_fill_expert_cache()` in `seams.cpp`"]

    clear_pos = fn_body.find("imma_clear_u4_experts")
    reg_positions = [m.start() for m in re.finditer(r"\bimma_register_u4_experts\s*\(", fn_body)]
    if clear_pos < 0:
        errors.append("R05: `musa_fill_expert_cache()` must call `imma_clear_u4_experts(e)` before registering")
    if len(reg_positions) < 2:
        errors.append(
            f"R05: `musa_fill_expert_cache()` expected >= 2 `imma_register_u4_experts()` calls "
            f"(U3 + U4 dual registration), found {len(reg_positions)}"
        )
    elif clear_pos >= 0 and clear_pos > reg_positions[0]:
        errors.append("R05: `imma_clear_u4_experts(e)` must precede `imma_register_u4_experts(...)`")

    u3_blocks = _extract_if_blocks_by_cond(fn_body, r"\bu3_mask\s*!=\s*0|\bu3_mask\b(?!\s*==\s*0)")
    u4_blocks = _extract_if_blocks_by_cond(fn_body, r"\bu4_mask\s*!=\s*0|\bu4_mask\b(?!\s*==\s*0)")

    has_u3_branch = any(
        re.search(r"\.\s*is_u3\s*=\s*true\b", b)
        and re.search(r"\.\s*layer_mask\s*=\s*u3_mask\b", b)
        and re.search(r"\bimma_register_u4_experts\s*\(", b)
        for b in u3_blocks
    )
    has_u4_branch = any(
        re.search(r"\.\s*is_u3\s*=\s*false\b", b)
        and re.search(r"\.\s*layer_mask\s*=\s*u4_mask\b", b)
        and re.search(r"\bimma_register_u4_experts\s*\(", b)
        for b in u4_blocks
    )
    if not has_u3_branch:
        errors.append("R05: `musa_fill_expert_cache()` missing `if (u3_mask != 0)` U3 registration (`is_u3 = true`, `layer_mask = u3_mask`)")
    if not has_u4_branch:
        errors.append("R05: `musa_fill_expert_cache()` missing `if (u4_mask != 0)` U4 registration (`is_u3 = false`, `layer_mask = u4_mask`)")

    # Verify u3_mask and u4_mask bit updates are accumulated independently
    if not (re.search(r"\bu3_mask\s*\|=", fn_body) and re.search(r"\bu4_mask\s*\|=", fn_body)):
        errors.append("R05: `musa_fill_expert_cache()` must accumulate disjoint `u3_mask` and `u4_mask` bitmasks")

    return errors


def audit_hip_api_wrappers(hip_src: str) -> List[str]:
    """Verify public C++ API wrappers delegate directly to `U4ExpertRegistry` methods."""
    errors: List[str] = []
    clean = strip_cpp_comments_and_strings(hip_src)
    checks = (
        ("imma_register_u4_experts", r"\.insert\s*\("),
        ("imma_lookup_u4_experts", r"\.find\s*\("),
        ("imma_clear_u4_experts", r"\.clear_engine\s*\("),
    )
    for fn, pat in checks:
        body = extract_method_body(clean, fn)
        if body is None or not re.search(pat, body):
            errors.append(f"R05: Wrapper `{fn}` missing delegation matching `{pat}`")
    return errors


# =============================================================================
# Section 4: Meta-QA Golden Styles (0% FP) & 20 Adversarial Mutants (100% Kill)
# =============================================================================


GOLDEN_STYLE_A = r"""
struct U4ExpertRegistry {
    static constexpr int kMaxEngines = 32;
    std::atomic<bool> lock{false};
    ImmaU4ExpertLayer entries[kMaxEngines]{};
    std::atomic<int> count{0};

    void acq() noexcept {
        while (lock.exchange(true, std::memory_order_acquire)) {
            while (lock.load(std::memory_order_relaxed)) {}
        }
    }
    void rel() noexcept { lock.store(false, std::memory_order_release); }

    void insert(const ImmaU4ExpertLayer& info) noexcept {
        if (!info.engine_key) return;
        acq();
        const int n = count.load(std::memory_order_relaxed);
        int match_idx = -1;
        int dead_idx = -1;
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key == info.engine_key) {
                if (entries[i].is_u3 == info.is_u3) {
                    match_idx = i;
                } else if (info.layer_mask != 0) {
                    entries[i].layer_mask &= ~info.layer_mask;
                    if (entries[i].layer_mask == 0 && dead_idx < 0) dead_idx = i;
                }
            } else if (entries[i].layer_mask == 0 && dead_idx < 0) {
                dead_idx = i;
            }
        }
        if (match_idx >= 0) {
            entries[match_idx] = info;
        } else if (info.layer_mask != 0) {
            if (dead_idx >= 0) {
                entries[dead_idx] = info;
            } else if (n < kMaxEngines) {
                entries[n] = info;
                count.store(n + 1, std::memory_order_release);
            }
        }
        rel();
    }

    const ImmaU4ExpertLayer* find(const void* engine_key, int il) const noexcept {
        if (!engine_key || il < 0 || il >= 64) return nullptr;
        const int n = count.load(std::memory_order_acquire);
        const uint64_t bit = uint64_t(1) << unsigned(il);
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key == engine_key && (entries[i].layer_mask & bit)) {
                return &entries[i];
            }
        }
        return nullptr;
    }

    void clear_engine(const void* engine_key) noexcept {
        acq();
        int n = count.load(std::memory_order_relaxed);
        int dst = 0;
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key != engine_key) {
                if (dst != i) entries[dst] = entries[i];
                ++dst;
            }
        }
        count.store(dst, std::memory_order_release);
        rel();
    }
};
"""

GOLDEN_STYLE_B = r"""
struct U4ExpertRegistry {
    static constexpr int kMaxEngines = 32;
    std::atomic<bool> lock{false};
    ImmaU4ExpertLayer entries[kMaxEngines]{};
    std::atomic<int> count{0};

    void acq() noexcept {
        while (lock.exchange(true, std::memory_order_acquire)) {
            while (lock.load(std::memory_order_relaxed)) {}
        }
    }
    void rel() noexcept { lock.store(false, std::memory_order_release); }

    void insert(const ImmaU4ExpertLayer& info) noexcept {
        if (info.engine_key == nullptr) return;
        acq();
        const int n = count.load(std::memory_order_relaxed);
        if (info.layer_mask != 0) {
            for (int i = 0; i < n; ++i) {
                if (entries[i].engine_key == info.engine_key && entries[i].is_u3 != info.is_u3) {
                    entries[i].layer_mask &= ~info.layer_mask;
                }
            }
        }
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key == info.engine_key && entries[i].is_u3 == info.is_u3) {
                entries[i] = info;
                rel();
                return;
            }
        }
        if (info.layer_mask == 0) {
            rel();
            return;
        }
        for (int i = 0; i < n; ++i) {
            if (entries[i].layer_mask == 0) {
                entries[i] = info;
                rel();
                return;
            }
        }
        if (n < kMaxEngines) {
            entries[n] = info;
            count.store(n + 1, std::memory_order_release);
        }
        rel();
    }

    const ImmaU4ExpertLayer* find(const void* engine_key, int il) const noexcept {
        if (engine_key == nullptr || il < 0 || il >= 64) return nullptr;
        const int n = count.load(std::memory_order_acquire);
        const uint64_t bit = 1ULL << unsigned(il);
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key == engine_key && (entries[i].layer_mask & bit)) return &entries[i];
        }
        return nullptr;
    }

    void clear_engine(const void* engine_key) noexcept {
        acq();
        const int n = count.load(std::memory_order_relaxed);
        int dst = 0;
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key == engine_key) continue;
            if (dst != i) entries[dst] = entries[i];
            ++dst;
        }
        count.store(dst, std::memory_order_release);
        rel();
    }
};
"""

GOLDEN_STYLE_C = r"""
struct U4ExpertRegistry {
    static constexpr size_t kMaxEngines = 64;
    std::atomic<bool> lock{false};
    ImmaU4ExpertLayer entries[kMaxEngines]{};
    std::atomic<int> count{0};

    void acq() noexcept {
        while (lock.exchange(true, std::memory_order_acquire)) {}
    }
    void rel() noexcept { lock.store(false, std::memory_order_release); }

    void insert(const ImmaU4ExpertLayer& info) noexcept {
        if (info.engine_key == nullptr || info.layer_mask == 0) return;
        acq();
        const int n = count.load(std::memory_order_relaxed);
        int match = -1;
        for (int i = 0; i < n; ++i) {
            auto& e = entries[i];
            if (e.engine_key != info.engine_key) continue;
            if (e.is_u3 == info.is_u3) {
                match = i;
            } else {
                e.layer_mask &= ~info.layer_mask;
            }
        }
        if (match >= 0) {
            entries[match] = info;
            rel();
            return;
        }
        int dst = 0;
        for (int i = 0; i < n; ++i) {
            if (entries[i].layer_mask != 0) {
                if (dst != i) entries[dst] = entries[i];
                ++dst;
            }
        }
        if (dst < int(kMaxEngines)) {
            entries[dst++] = info;
        }
        count.store(dst, std::memory_order_release);
        rel();
    }

    const ImmaU4ExpertLayer* find(const void* engine_key, int il) const noexcept {
        if (!engine_key || static_cast<unsigned>(il) >= 64) return nullptr;
        const int n = count.load(std::memory_order_acquire);
        const uint64_t bit = static_cast<uint64_t>(1) << unsigned(il);
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key == engine_key && (entries[i].layer_mask & bit)) return &entries[i];
        }
        return nullptr;
    }

    void clear_engine(const void* engine_key) noexcept {
        acq();
        const int n = count.load(std::memory_order_relaxed);
        int dst = 0;
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key != engine_key) {
                if (dst != i) entries[dst] = entries[i];
                ++dst;
            }
        }
        count.store(dst, std::memory_order_release);
        rel();
    }
};
"""

GOLDEN_STYLE_D = r"""
struct U4ExpertRegistry {
    enum { kMaxEngines = 32 };
    std::atomic<bool> lock{false};
    ImmaU4ExpertLayer entries[kMaxEngines]{};
    std::atomic<int> count{0};

    void acq() noexcept {
        while (lock.exchange(true, std::memory_order_acquire)) {
            while (lock.load(std::memory_order_relaxed)) {}
        }
    }
    void rel() noexcept { lock.store(false, std::memory_order_release); }

    void insert(const ImmaU4ExpertLayer& info) noexcept {
        if (!info.engine_key) return;
        const uint64_t mask = info.layer_mask;
        acq();
        const int n = count.load(std::memory_order_relaxed);
        int match_idx = -1;
        int dead_idx = -1;
        for (int i = 0; i < n; ++i) {
            auto& cur = entries[i];
            if (cur.engine_key == info.engine_key) {
                if (cur.is_u3 == info.is_u3) {
                    match_idx = i;
                } else if (mask != 0) {
                    cur.layer_mask = cur.layer_mask & ~mask;
                    if (!cur.layer_mask && dead_idx < 0) dead_idx = i;
                }
            } else if (!cur.layer_mask && dead_idx < 0) {
                dead_idx = i;
            }
        }
        if (match_idx >= 0) {
            entries[match_idx] = info;
        } else if (mask != 0) {
            if (dead_idx >= 0) {
                entries[dead_idx] = info;
            } else if (n < kMaxEngines) {
                entries[n] = info;
                count.store(n + 1, std::memory_order_release);
            }
        }
        rel();
    }

    const ImmaU4ExpertLayer* find(const void* engine_key, int il) const noexcept {
        if (!engine_key || il < 0 || il > 63) return nullptr;
        const int n = count.load(std::memory_order_acquire);
        const uint64_t bit = uint64_t{1} << unsigned(il);
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key == engine_key && (entries[i].layer_mask & bit)) return &entries[i];
        }
        return nullptr;
    }

    void clear_engine(const void* engine_key) noexcept {
        acq();
        int n = count.load(std::memory_order_relaxed);
        int dst = 0;
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key != engine_key) {
                if (dst != i) entries[dst] = entries[i];
                ++dst;
            }
        }
        count.store(dst, std::memory_order_release);
        rel();
    }
};
"""

GOLDEN_SEAMS_SNIPPET = r"""
void musa_fill_expert_cache(Qwen4* e) {
    uint64_t u3_mask = 0;
    uint64_t u4_mask = 0;
    for (int il = 0; il < 41; ++il) {
        if (il < 40) {
            u3_mask |= (uint64_t(1) << unsigned(il));
        } else {
            u4_mask |= (uint64_t(1) << unsigned(il));
        }
    }
    gm::imma_clear_u4_experts(e);
    if (u3_mask != 0) {
        gm::ImmaU4ExpertLayer info_u3{};
        info_u3.engine_key = e;
        info_u3.layer_mask = u3_mask;
        info_u3.is_u3 = true;
        gm::imma_register_u4_experts(info_u3);
    }
    if (u4_mask != 0) {
        gm::ImmaU4ExpertLayer info_u4{};
        info_u4.engine_key = e;
        info_u4.layer_mask = u4_mask;
        info_u4.is_u3 = false;
        gm::imma_register_u4_experts(info_u4);
    }
}
"""


def _build_mutants() -> List[Tuple[str, str, str, str]]:
    """Return list of `(mutant_id, expected_rule_prefix, kind, mutated_source)`."""
    mutants: List[Tuple[str, str, str, str]] = [
        (
            "M01_kMaxEngines_16",
            "R01",
            "registry",
            GOLDEN_STYLE_A.replace("kMaxEngines = 32", "kMaxEngines = 16"),
        ),
        (
            "M02_mutex_instead_of_spinlock",
            "R01",
            "registry",
            GOLDEN_STYLE_A.replace("std::atomic<bool> lock{false};", "std::mutex lock;"),
        ),
        (
            "M03_find_relaxed_load",
            "R01",
            "registry",
            GOLDEN_STYLE_A.replace(
                "const int n = count.load(std::memory_order_acquire);",
                "const int n = count.load(std::memory_order_relaxed);",
            ),
        ),
        (
            "M04_find_takes_lock",
            "R01",
            "registry",
            GOLDEN_STYLE_A.replace(
                "const int n = count.load(std::memory_order_acquire);",
                "const_cast<U4ExpertRegistry*>(this)->acq(); const int n = count.load(std::memory_order_acquire);",
            ),
        ),
        (
            "M05_find_no_il64_guard",
            "R01",
            "registry",
            GOLDEN_STYLE_A.replace(
                "if (!engine_key || il < 0 || il >= 64) return nullptr;",
                "if (!engine_key || il < 0) return nullptr;",
            ),
        ),
        (
            "M06_find_32bit_shift",
            "R01",
            "registry",
            GOLDEN_STYLE_A.replace(
                "const uint64_t bit = uint64_t(1) << unsigned(il);",
                "const uint64_t bit = 1 << il;",
            ),
        ),
        (
            "M07_insert_missing_release_store",
            "R01",
            "registry",
            GOLDEN_STYLE_A.replace(
                "count.store(n + 1, std::memory_order_release);",
                "count.store(n + 1, std::memory_order_relaxed);",
            ),
        ),
        (
            "M08_insert_early_return_leaks_lock",
            "R01",
            "registry",
            GOLDEN_STYLE_B.replace(
                "if (info.layer_mask == 0) {\n            rel();\n            return;\n        }",
                "if (info.layer_mask == 0) {\n            return;\n        }",
            ),
        ),
        (
            "M09_legacy_single_key_clobber",
            "R02",
            "registry",
            re.sub(
                r"void insert\(const ImmaU4ExpertLayer& info\) noexcept \{.*?\n    \}",
                r"""void insert(const ImmaU4ExpertLayer& info) noexcept {
        if (!info.engine_key) return;
        acq();
        const int n = count.load(std::memory_order_relaxed);
        for (int i = 0; i < n; ++i) {
            if (entries[i].engine_key == info.engine_key) {
                entries[i] = info;
                rel();
                return;
            }
        }
        if (info.layer_mask != 0 && n < kMaxEngines) {
            entries[n] = info;
            count.store(n + 1, std::memory_order_release);
        }
        rel();
    }""",
                GOLDEN_STYLE_A,
                flags=re.S,
            ),
        ),
        (
            "M10_insert_missing_complementary_strip",
            "R03",
            "registry",
            GOLDEN_STYLE_A.replace("entries[i].layer_mask &= ~info.layer_mask;", "/* stripped removed */"),
        ),
        (
            "M11_insert_zeroes_whole_peer_mask",
            "R03",
            "registry",
            GOLDEN_STYLE_A.replace("entries[i].layer_mask &= ~info.layer_mask;", "entries[i].layer_mask = 0;"),
        ),
        (
            "M12_insert_cross_engine_strip_leak",
            "R03",
            "registry",
            GOLDEN_STYLE_B.replace(
                "if (entries[i].engine_key == info.engine_key && entries[i].is_u3 != info.is_u3)",
                "if (entries[i].is_u3 != info.is_u3)",
            ),
        ),
        (
            "M13_insert_no_dead_slot_reuse",
            "R03",
            "registry",
            GOLDEN_STYLE_A.replace(
                "if (dead_idx >= 0) {\n                entries[dead_idx] = info;\n            } else if (n < kMaxEngines) {",
                "if (n < kMaxEngines) {",
            ),
        ),
        (
            "M14_insert_allows_zero_mask_alloc_slot",
            "R03",
            "registry",
            GOLDEN_STYLE_A.replace("} else if (info.layer_mask != 0) {", "} else {"),
        ),
        (
            "M15_insert_no_null_engine_guard",
            "R03",
            "registry",
            GOLDEN_STYLE_A.replace("if (!info.engine_key) return;\n", ""),
        ),
        (
            "M16_clear_breaks_after_first_match",
            "R04",
            "registry",
            GOLDEN_STYLE_A.replace(
                "if (entries[i].engine_key != engine_key) {\n                if (dst != i) entries[dst] = entries[i];\n                ++dst;\n            }",
                "if (entries[i].engine_key == engine_key) { break; }\n            if (dst != i) entries[dst] = entries[i];\n            ++dst;",
            ),
        ),
        (
            "M17_clear_no_compaction_store",
            "R04",
            "registry",
            GOLDEN_STYLE_A.replace(
                "count.store(dst, std::memory_order_release);",
                "/* forgot to publish compacted count */",
            ),
        ),
        (
            "M18_clear_relaxed_store",
            "R04",
            "registry",
            GOLDEN_STYLE_A.replace(
                "count.store(dst, std::memory_order_release);",
                "count.store(dst, std::memory_order_relaxed);",
            ),
        ),
        (
            "M19_clear_wipes_all_engines",
            "R04",
            "registry",
            re.sub(
                r"void clear_engine\(const void\* engine_key\) noexcept \{.*?\n    \}",
                r"""void clear_engine(const void* engine_key) noexcept {
        (void)engine_key;
        acq();
        count.store(0, std::memory_order_release);
        rel();
    }""",
                GOLDEN_STYLE_A,
                flags=re.S,
            ),
        ),
        (
            "M20_seams_missing_clear_before_register",
            "R05",
            "seams",
            GOLDEN_SEAMS_SNIPPET.replace("gm::imma_clear_u4_experts(e);", "/* missing clear */"),
        ),
        (
            "M21_seams_u4_wrong_is_u3_true",
            "R05",
            "seams",
            GOLDEN_SEAMS_SNIPPET.replace("info_u4.is_u3 = false;", "info_u4.is_u3 = true;"),
        ),
        (
            "M22_seams_missing_u4_register",
            "R05",
            "seams",
            GOLDEN_SEAMS_SNIPPET.replace("gm::imma_register_u4_experts(info_u4);", "/* dropped U4 reg */"),
        ),
    ]
    return mutants


# =============================================================================
# Section 5: Unittest Cases (CCT + Counterexamples + Meta-QA + Live Repo Audit)
# =============================================================================


class TestWaveM10B2CompositeKeyRegistry(unittest.TestCase):
    """Adversarial TDD RED & Algorithm-G CCT suite for Wave M10-B Part 2A."""

    def test_01_cct_oracle_all_20_scenarios(self) -> None:
        """All 20 Algorithm-G CCT scenarios pass on faithful composite-key oracle."""
        self.assertEqual(len(CCT_SCENARIOS), 20)
        covered_reqs: Set[str] = set()
        for sc in CCT_SCENARIOS:
            with self.subTest(cid=sc.cid, desc=sc.description):
                reg = SimU4ExpertRegistry(max_engines=32)
                truth = GroundTruthTracker()
                sc.runner(reg, truth)
                covered_reqs.update(sc.requirements)
        self.assertTrue(
            {"R01", "R02", "R03", "R04"}.issubset(covered_reqs),
            f"CCT requirement coverage gap: {covered_reqs}",
        )

    def test_02_adversarial_behavioral_counterexamples_falsified(self) -> None:
        """All 10 broken behavioral models MUST be falsified by specific CCT witnesses."""
        broken_models: List[Tuple[str, Callable[[], SimU4ExpertRegistry], Tuple[str, ...]]] = [
            ("SingleKeyClobber", BrokenSingleKeyClobberRegistry, ("CCT-02", "CCT-05")),
            ("NoComplementaryStrip", BrokenNoComplementaryStripRegistry, ("CCT-06", "CCT-07")),
            ("WholePeerZeroStrip", BrokenWholePeerZeroStripRegistry, ("CCT-06", "CCT-16")),
            ("CrossEngineStrip", BrokenCrossEngineStripRegistry, ("CCT-08",)),
            ("NoDeadSlotReuse", BrokenNoDeadSlotReuseRegistry, ("CCT-11",)),
            ("ZeroMaskAllocSlot", BrokenZeroMaskAllocSlotRegistry, ("CCT-12",)),
            ("ClearBreaksFirst", BrokenClearBreaksFirstRegistry, ("CCT-09", "CCT-20")),
            ("ClearNoCompaction", BrokenClearNoCompactionRegistry, ("CCT-09", "CCT-10", "CCT-20")),
            ("Capacity16", BrokenCapacity16Registry, ("CCT-14", "CCT-20")),
            ("NoIl64Guard", BrokenNoIl64GuardRegistry, ("CCT-15",)),
        ]
        scenario_map = {sc.cid: sc for sc in CCT_SCENARIOS}

        for name, factory, expected_witnesses in broken_models:
            with self.subTest(broken_model=name):
                for cid in expected_witnesses:
                    sc = scenario_map[cid]
                    reg = factory()
                    truth = GroundTruthTracker()
                    with self.assertRaises(
                        AssertionError,
                        msg=f"Broken model `{name}` escaped witness `{cid}` ({sc.description})!",
                    ):
                        sc.runner(reg, truth)

    def test_03_meta_qa_golden_styles_zero_false_positives(self) -> None:
        """Four heterogeneous legal C++ styles MUST pass static audit with 0 false positives."""
        styles = (
            ("GOLDEN_STYLE_A_single_loop_idx", GOLDEN_STYLE_A),
            ("GOLDEN_STYLE_B_two_phase_early_return", GOLDEN_STYLE_B),
            ("GOLDEN_STYLE_C_ref_alias_compact_64", GOLDEN_STYLE_C),
            ("GOLDEN_STYLE_D_mask_alias_enum_bitand", GOLDEN_STYLE_D),
        )
        for style_name, code in styles:
            with self.subTest(style=style_name):
                errs = audit_u4_expert_registry_source(code)
                self.assertEqual(
                    errs,
                    [],
                    f"False positive on legal style `{style_name}`:\n" + "\n".join(errs),
                )

        seams_errs = audit_seams_dual_register_closure(GOLDEN_SEAMS_SNIPPET)
        self.assertEqual(seams_errs, [], f"False positive on GOLDEN_SEAMS_SNIPPET: {seams_errs}")

    def test_04_meta_qa_22_adversarial_mutants_100_percent_killed(self) -> None:
        """All 22 single-point adversarial C++ mutants MUST be killed on their target rule."""
        mutants = _build_mutants()
        self.assertGreaterEqual(len(mutants), 22)
        for mut_id, exp_rule, kind, code in mutants:
            with self.subTest(mutant=mut_id, expected_rule=exp_rule):
                if kind == "registry":
                    errs = audit_u4_expert_registry_source(code)
                else:
                    errs = audit_seams_dual_register_closure(code)
                self.assertTrue(
                    len(errs) > 0,
                    f"Mutant `{mut_id}` SURVIVED static contract audit!",
                )
                self.assertTrue(
                    any(e.startswith(exp_rule + ":") for e in errs),
                    f"Mutant `{mut_id}` failed, but not on expected rule `{exp_rule}`: {errs}",
                )

    def test_05_live_repo_registry_and_seams_closure(self) -> None:
        """LIVE REPO AUDIT: `imma_u4_experts.hip` + `seams.cpp` must satisfy R01..R05 end-to-end."""
        self.assertTrue(IMMA_U4_EXPERTS_HIP.is_file(), f"Missing {IMMA_U4_EXPERTS_HIP}")
        self.assertTrue(IMMA_U4_EXPERTS_HPP.is_file(), f"Missing {IMMA_U4_EXPERTS_HPP}")
        self.assertTrue(SEAMS_CPP.is_file(), f"Missing {SEAMS_CPP}")

        hip_src = IMMA_U4_EXPERTS_HIP.read_text(encoding="utf-8")
        hpp_src = IMMA_U4_EXPERTS_HPP.read_text(encoding="utf-8")
        seams_src = SEAMS_CPP.read_text(encoding="utf-8")

        # Header struct must still expose `is_u3` and `layer_mask`
        hpp_clean = strip_cpp_comments_and_strings(hpp_src)
        layer_body = extract_struct_body(hpp_clean, "ImmaU4ExpertLayer")
        self.assertIsNotNone(layer_body, "Missing `struct ImmaU4ExpertLayer` in header")
        assert layer_body is not None
        self.assertRegex(layer_body, r"\buint64_t\s+layer_mask\b")
        self.assertRegex(layer_body, r"\bbool\s+is_u3\b")

        reg_errs = audit_u4_expert_registry_source(hip_src)
        wrap_errs = audit_hip_api_wrappers(hip_src)
        seams_errs = audit_seams_dual_register_closure(seams_src)

        all_errs = reg_errs + wrap_errs + seams_errs
        self.assertEqual(
            all_errs,
            [],
            "Live repo Wave M10-B Part 2A contract violations:\n  - " + "\n  - ".join(all_errs),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
