#!/usr/bin/env python3
"""Wave L5 Adversarial TDD & Constrained Combinatorial Testing (CCT) Suite:
Mystery 1 (QSA splits==1 Decoupling + Opt-In HERD_MUSA_QSA_FUSE_MERGE + Prewarm/Free)
& Mystery 2 (Zero-Leak MUSA Engine Teardown Sequence & mtgpu 5.2.0 Heap-Safety).

Read-only audited targets (strictly under #if defined(__MUSA_BUILD__)):
  1. features/turboquant-kv/src/attention_overhaul.hip
  2. features/turboquant-kv/src/seams_cuda.cpp
  3. features/grouped-moe/src/musa_sym_pp.hip
  4. features/grouped-moe/src/prefill.hip
  5. features/grouped-moe/src/seams.cpp

Ordered Requirements (N = 12, error-prone first -> physically meaningful subsets of 2^N):
  R1  QSA_FUSE_OPT_IN_DEFAULT_OFF       ov_musa_qsa_fuse_merge_enabled() defaults OFF; ONLY
                                        HERD_MUSA_QSA_FUSE_MERGE=1 (v && v[0] == '1') enables it.
  R2  QSA_SPLITS1_DECOUPLED_BOTH        BOTH window (tokens in 2..8) AND single-token branches in
                                        ov_launch_saw4_hot_tail_musa decouple skinny_splits == 1
                                        from fuse_on, NEVER allocate done_cnt for splits == 1, and
                                        kernel splits == 1 path never dereferences null done_cnt.
  R3  QSA_PREWARM_NOOP_OFF_SAFE_FREE    Exported prewarm/free symbols: prewarm is strict 0-B no-op
                                        when fuse_on is OFF or stream == nullptr; free guards OOB
                                        dev (<0 || >=8), locks mutex, atomically swaps pointer to
                                        nullptr (zero double-free), switches & restores device.
  R4  SEAMS_CUDA_QSA_AND_PREDESTROY     Weak MUSA C decls; q4_hot_tail_init calls prewarm on
                                        e->device_; destroy(Engine* e) unconditionally invokes
                                        herd_musa_pre_engine_destroy(e) OUTSIDE bh::states() `if`
                                        and BEFORE original_destroy(e), plus q4_hot_tail_free(e)
                                        and herd_musa_free_qsa_done_cnt(e->device_).
  R5  SYM_PP_CLEANUP_EXPORT_SAFE        musa_sym_pp.hip exports extern "C" herd_musa_sym_cleanup_all
                                        calling idempotent sym_cleanup_all() (atomic ready.exchange);
                                        FORBIDS cudaEventDestroy / cudaStreamDestroy /
                                        cudaDeviceDisablePeerAccess (mtgpu 5.2.0 SIGABRT trap).
  R6  PREFILL_FREE_EXPORT_STRICT_API    prefill.hip exports extern "C" herd_musa_free_prefill_scratches
                                        with dev OOB guard, device restore, lock + cudaFree + field
                                        reset (cap_bytes=0, has_last=false) for both sgemm & compact
                                        ctxs; FORBIDS cudaEventDestroy / mublasDestroy / cudaStreamDestroy.
  R7  PRE_DESTROY_STEP1_SYM_PP          seams.cpp Step 1: if e->next_ && sym_pp_is_ready(), record
                                        s_sym_pp_ever_active, sync both devices' streams, invoke weak
                                        herd_musa_sym_cleanup_all() BEFORE ~Engine() next_.reset().
  R8  PRE_DESTROY_STEP2_GRAPHS          seams.cpp Step 2: switch to e->device_, sync all 4 streams
                                        (swap_st_/up_/rs_/st_), purge sym_graph_lru(dev_idx),
                                        drop_recordings(), trim_step_graphs(0, true), destroy every
                                        GraphExec in e->graphs_ & clear graphs_/step_passes_/rec_made_
                                        BEFORE ~Engine() calls cudaFree(dev_allocs_).
  R9  PRE_DESTROY_STEP3_SLOTS_PREFILL   seams.cpp Step 3: under g_draft_slots_lock free e's
                                        dev_slots AND invoke weak herd_musa_free_prefill_scratches.
  R10 PRE_DESTROY_STEP4_P2P_STREAM      seams.cpp Step 4: HERD_MUSA_SKIP_P2P_STREAM_DESTROY
                                        defaults ON (only '0' disables); persists s_sym_pp_ever_active
                                        across e0 -> e1 teardown so BOTH e0->st_ AND e1->st_ are
                                        nulled when P2P was active; restores prev_dev.
  R11 STRICT_TEARDOWN_TOTAL_ORDER       Enforces intra-function statement order in seams_cuda.cpp
                                        (pre_destroy < hot_tail_free/free_qsa_done < original_destroy)
                                        and seams.cpp (Step 1 < Step 2 < Step 3 < Step 4 < restore).
  R12 MUSA_GUARD_AND_WEAK_LINKAGE       All MUSA-only symbols & calls reside under __MUSA_BUILD__;
                                        cross-module C hooks use extern "C" + __attribute__((weak))
                                        and null-check before calling (no -rdynamic dependency).
"""
from __future__ import annotations

import itertools
import pathlib
import re
import sys
from dataclasses import dataclass, field
from typing import Callable

ROOT = pathlib.Path(__file__).resolve().parents[3]

TARGET_PATHS: dict[str, pathlib.Path] = {
    "attention_overhaul.hip": ROOT / "features/turboquant-kv/src/attention_overhaul.hip",
    "seams_cuda.cpp": ROOT / "features/turboquant-kv/src/seams_cuda.cpp",
    "musa_sym_pp.hip": ROOT / "features/grouped-moe/src/musa_sym_pp.hip",
    "prefill.hip": ROOT / "features/grouped-moe/src/prefill.hip",
    "seams.cpp": ROOT / "features/grouped-moe/src/seams.cpp",
}

ALL_REQS = tuple(f"R{i}" for i in range(1, 13))


@dataclass(frozen=True)
class Defect:
    code: str
    req: str
    file: str
    message: str


# ============================================================================
# SECTION A: Constrained Combinatorial Testing (CCT) Behavioral Models
# ============================================================================

# --- A1: Mystery 1 — QSA Fusion Decision + Prewarm / Free Lifecycle Model ---

K_QSA_FUSE_MAX_SPLITS = 16
K_QSA_DONE_MAX_SLOTS = 64
K_QSA_DONE_BYTES = 4096
K_QSA_MAX_DEVS = 8


def eval_fuse_env(env_val: str | None) -> bool:
    """R1: opt-in strictly when env is non-null and env[0] == '1'."""
    return bool(env_val) and env_val[0] == "1"


@dataclass
class QsaDonePoolModel:
    """Faithful state-machine model of per-device g_buf[8] done_cnt pool."""
    env_val: str | None
    bufs: list[int | None] = field(default_factory=lambda: [None] * K_QSA_MAX_DEVS)
    next_addr: int = 0x10000
    alloc_events: int = 0
    alloc_bytes: int = 0
    free_events: int = 0
    double_frees: int = 0
    oob_accesses: int = 0
    capturing_alloc_attempts: int = 0
    freed_addrs: set[int] = field(default_factory=set)

    def fuse_enabled(self) -> bool:
        return eval_fuse_env(self.env_val)

    def get_or_alloc(self, dev: int, slots: int, stream_nonnull: bool, is_capturing: bool) -> int | None:
        if slots <= 0 or slots > K_QSA_DONE_MAX_SLOTS:
            return None
        if dev < 0 or dev >= K_QSA_MAX_DEVS:
            return None
        if self.bufs[dev] is not None:
            return self.bufs[dev]
        if not stream_nonnull or is_capturing:
            if is_capturing:
                self.capturing_alloc_attempts += 1
            return None
        addr = self.next_addr
        self.next_addr += K_QSA_DONE_BYTES
        self.bufs[dev] = addr
        self.alloc_events += 1
        self.alloc_bytes += K_QSA_DONE_BYTES
        return addr

    def prewarm(self, dev: int, stream_nonnull: bool, is_capturing: bool) -> None:
        if not self.fuse_enabled() or not stream_nonnull:
            return
        self.get_or_alloc(dev, K_QSA_DONE_MAX_SLOTS, stream_nonnull, is_capturing)

    def free(self, dev: int) -> None:
        if dev < 0 or dev >= K_QSA_MAX_DEVS:
            return
        p = self.bufs[dev]
        self.bufs[dev] = None
        if p is None:
            return
        if p in self.freed_addrs:
            self.double_frees += 1
        self.freed_addrs.add(p)
        self.free_events += 1


@dataclass(frozen=True)
class QsaDispatchSig:
    fused: bool
    done_cnt_nonnull: bool
    launches_merge: bool
    alloc_bytes_after_prewarm: int
    alloc_bytes_total: int


def run_qsa_dispatch_scenario(
    env_val: str | None,
    branch: str,
    skinny_splits: int,
    kv_heads: int,
    tokens: int,
    prewarm_mode: str,
    launch_capturing: bool,
    dev: int = 0,
) -> tuple[QsaDispatchSig, QsaDonePoolModel]:
    pool = QsaDonePoolModel(env_val=env_val)
    if prewarm_mode == "prewarm_ok":
        pool.prewarm(dev, stream_nonnull=True, is_capturing=False)
    elif prewarm_mode == "prewarm_null_stream":
        pool.prewarm(dev, stream_nonnull=False, is_capturing=False)
    elif prewarm_mode == "prewarm_capturing":
        pool.prewarm(dev, stream_nonnull=True, is_capturing=True)
    bytes_after_prewarm = pool.alloc_bytes

    fuse_on = pool.fuse_enabled()
    req_slots = (kv_heads * tokens) if branch == "window" else kv_heads
    done_cnt = (
        pool.get_or_alloc(dev, req_slots, stream_nonnull=True, is_capturing=launch_capturing)
        if (fuse_on and 2 <= skinny_splits <= K_QSA_FUSE_MAX_SPLITS)
        else None
    )
    fused = (skinny_splits == 1) or (
        fuse_on and skinny_splits <= K_QSA_FUSE_MAX_SPLITS and done_cnt is not None
    )
    sig = QsaDispatchSig(
        fused=fused,
        done_cnt_nonnull=(done_cnt is not None),
        launches_merge=(not fused),
        alloc_bytes_after_prewarm=bytes_after_prewarm,
        alloc_bytes_total=pool.alloc_bytes,
    )
    return sig, pool


def test_section_a1_qsa_cct() -> int:
    """Constrained Combinatorial Testing for Mystery 1 across all meaningful subsets."""
    # Error-prone boundary values first
    envs = (None, "", "0", "false", "true", "1", "10")
    branches = ("window", "single")
    splits_vals = (1, 2, 8, 16, 17, 32)
    # (kv_heads, tokens): normal Qwen4 (2, 1/4), max-slot edge (16, 4)=64, OOB-slot edge (16, 5)=80 / (65, 1)=65
    shapes = ((2, 4), (2, 1), (16, 4), (16, 5), (65, 1))
    prewarm_modes = ("none", "prewarm_ok", "prewarm_null_stream", "prewarm_capturing")
    capture_flags = (False, True)

    checked = 0
    for env_val, branch, splits, (kv_h, toks), pw_mode, cap in itertools.product(
        envs, branches, splits_vals, shapes, prewarm_modes, capture_flags
    ):
        # Constrain to physically legal branch/token pairings
        if branch == "window" and not (2 <= toks <= 8):
            continue
        if branch == "single" and toks != 1:
            continue

        sig, pool = run_qsa_dispatch_scenario(env_val, branch, splits, kv_h, toks, pw_mode, cap)
        checked += 1

        want_fuse_on = (env_val in ("1", "10"))
        req_slots = (kv_h * toks) if branch == "window" else kv_h
        slot_ok = 1 <= req_slots <= K_QSA_DONE_MAX_SLOTS
        prewarm_allocated = want_fuse_on and (pw_mode == "prewarm_ok")

        # Table-driven exact expected outcome signature
        exp_pw_bytes = K_QSA_DONE_BYTES if prewarm_allocated else 0
        if splits == 1:
            # R2: splits == 1 ALWAYS fused, NEVER allocates done_cnt on dispatch, NEVER launches merge
            exp_done_nonnull = False
            exp_fused = True
            exp_total_bytes = exp_pw_bytes
        elif want_fuse_on and 2 <= splits <= K_QSA_FUSE_MAX_SPLITS and slot_ok:
            if prewarm_allocated or not cap:
                exp_done_nonnull = True
                exp_fused = True
                exp_total_bytes = K_QSA_DONE_BYTES
            else:
                # Fail-closed inside MUSA Graph capture without prior prewarm
                exp_done_nonnull = False
                exp_fused = False
                exp_total_bytes = 0
        else:
            exp_done_nonnull = False
            exp_fused = False
            exp_total_bytes = exp_pw_bytes

        expected = QsaDispatchSig(
            fused=exp_fused,
            done_cnt_nonnull=exp_done_nonnull,
            launches_merge=(not exp_fused),
            alloc_bytes_after_prewarm=exp_pw_bytes,
            alloc_bytes_total=exp_total_bytes,
        )
        assert sig == expected, (
            f"A1 CCT mismatch for env={env_val!r} branch={branch} splits={splits} "
            f"shape=({kv_h},{toks}) pw={pw_mode} cap={cap}: got {sig}, expected {expected}"
        )

        # Lifecycle free checks: OOB devs + idempotent double free + re-alloc after free
        for bad_dev in (-1, -100, 8, 9, 16):
            pool.free(bad_dev)
        pool.free(0)
        pool.free(0)  # idempotent second free
        assert pool.double_frees == 0, f"A1 double free on env={env_val!r}"
        assert pool.bufs[0] is None
        expected_frees = 1 if exp_total_bytes > 0 else 0
        assert pool.free_events == expected_frees, (
            f"A1 free count mismatch: got {pool.free_events}, expected {expected_frees}"
        )

    # Multi-device isolation test (dev 0 vs dev 1)
    mp = QsaDonePoolModel(env_val="1")
    mp.prewarm(0, True, False)
    mp.prewarm(1, True, False)
    assert mp.bufs[0] is not None and mp.bufs[1] is not None and mp.bufs[0] != mp.bufs[1]
    mp.free(1)
    assert mp.bufs[1] is None and mp.bufs[0] is not None
    mp.free(0)
    assert mp.bufs[0] is None and mp.free_events == 2 and mp.double_frees == 0
    # Re-prewarm after free must cleanly allocate a fresh pointer
    mp.prewarm(0, True, False)
    assert mp.bufs[0] is not None and mp.alloc_events == 3
    mp.free(0)
    assert mp.double_frees == 0
    return checked


# --- A2: Mystery 2 — Dual/Single GPU Engine Teardown Total-Order State Machine ---

FORBIDDEN_TEARDOWN_APIS = frozenset({
    "cudaEventDestroy",
    "cudaStreamDestroy",
    "cudaDeviceDisablePeerAccess",
    "mublasDestroy",
})


@dataclass
class MockEngine:
    name: str
    device: int
    next_eng: "MockEngine | None" = None
    st_alive: bool = True
    swap_st_alive: bool = True
    up_alive: bool = True
    rs_alive: bool = True
    graphs: list[str] = field(default_factory=list)
    step_passes: list[int] = field(default_factory=list)
    rec_made: list[int] = field(default_factory=list)
    rec_call: int = 0
    dev_allocs: list[tuple[str, int]] = field(default_factory=list)  # (tag, MiB)


@dataclass
class TeardownWorld:
    """Physics simulator of mtgpu 5.2.0 / MUSA 4.3 Engine::~Engine() teardown."""
    skip_p2p_env: str | None
    sym_pp_ready: bool
    sym_pp_ever_active: bool = False
    cur_dev: int = 0
    bh_states: set[str] = field(default_factory=set)
    sym_graph_lru: dict[int, list[str]] = field(default_factory=lambda: {0: [], 1: []})
    draft_slots: dict[str, str] = field(default_factory=dict)  # eng.name -> ptr_id
    prefill_sgemm: dict[int, tuple[str | None, int, bool]] = field(default_factory=dict)
    prefill_compact: dict[int, tuple[str | None, bool]] = field(default_factory=dict)
    hot_tail: dict[str, str] = field(default_factory=dict)
    qsa_done: dict[int, str] = field(default_factory=dict)
    sym_pp_bos: set[str] = field(default_factory=set)

    # Telemetry & violation detectors
    events: list[tuple[str, str]] = field(default_factory=list)
    freed_ptrs: set[str] = field(default_factory=set)
    double_frees: list[str] = field(default_factory=list)
    bo_leaked_mib: int = 0
    sigabrt_triggers: list[str] = field(default_factory=list)
    destroyed_streams: list[str] = field(default_factory=list)

    def _free_ptr(self, tag: str, ptr: str) -> None:
        if ptr in self.freed_ptrs:
            self.double_frees.append(f"{tag}:{ptr}")
        self.freed_ptrs.add(ptr)

    def sym_cleanup_all(self, caller: str) -> None:
        self.events.append(("sym_cleanup_all_enter", caller))
        if not self.sym_pp_ready:
            return
        self.sym_pp_ready = False
        for d in (0, 1):
            self.cur_dev = d
            self.events.append(("sym_device_sync", f"dev{d}"))
        for ptr in sorted(self.sym_pp_bos):
            self._free_ptr("sym_pp", ptr)
        self.sym_pp_bos.clear()
        self.events.append(("sym_cleanup_all_done", caller))

    def free_prefill_scratches(self, dev: int) -> None:
        if dev < 0 or dev >= 16:
            return
        prev = self.cur_dev
        self.cur_dev = dev
        self.events.append(("free_prefill_scratches", f"dev{dev}"))
        if dev in self.prefill_sgemm:
            ptr, cap, has_last = self.prefill_sgemm[dev]
            if ptr is not None:
                self._free_ptr("prefill_sgemm", ptr)
            self.prefill_sgemm[dev] = (None, 0, False)
        if dev in self.prefill_compact:
            ptr, has_last = self.prefill_compact[dev]
            if ptr is not None:
                self._free_ptr("prefill_compact", ptr)
            self.prefill_compact[dev] = (None, False)
        self.cur_dev = prev

    def pre_engine_destroy(self, e: MockEngine) -> None:
        self.events.append(("pre_engine_destroy_enter", e.name))
        prev = self.cur_dev
        # Step 1
        if e.next_eng is not None and self.sym_pp_ready:
            self.sym_pp_ever_active = True
            self.cur_dev = e.device
            if e.st_alive:
                self.events.append(("step1_sync", e.name))
            self.cur_dev = e.next_eng.device
            if e.next_eng.st_alive:
                self.events.append(("step1_sync", e.next_eng.name))
            self.sym_cleanup_all(f"step1:{e.name}")
        elif self.sym_pp_ready:
            self.sym_pp_ever_active = True

        # Step 2
        self.cur_dev = e.device
        for st_name, alive in (
            ("swap_st", e.swap_st_alive),
            ("up", e.up_alive),
            ("rs", e.rs_alive),
            ("st", e.st_alive),
        ):
            if alive:
                self.events.append((f"step2_sync_{st_name}", e.name))
        dev_idx = 1 if e.device != 0 else 0
        self.sym_graph_lru[dev_idx] = [x for x in self.sym_graph_lru[dev_idx] if x != e.name]
        e.rec_call += 1
        self.events.append(("step2_drop_and_trim", e.name))
        for g in e.graphs:
            self._free_ptr("graph_exec", g)
        if e.graphs:
            self.events.append(("step2_graphs_destroyed", e.name))
        e.graphs.clear()
        e.step_passes.clear()
        e.rec_made.clear()

        # Step 3
        if e.name in self.draft_slots:
            self._free_ptr("draft_slots", self.draft_slots.pop(e.name))
            self.events.append(("step3_draft_slots_freed", e.name))
        self.free_prefill_scratches(e.device)

        # Step 4
        skip_p2p = not (self.skip_p2p_env is not None and len(self.skip_p2p_env) > 0 and self.skip_p2p_env[0] == "0")
        if skip_p2p and self.sym_pp_ever_active:
            e.st_alive = False
            self.events.append(("step4_null_st", e.name))
        self.cur_dev = prev
        self.events.append(("pre_engine_destroy_exit", e.name))

    def seams_cuda_destroy(self, e: MockEngine) -> None:
        self.events.append(("destroy_enter", e.name))
        if e.name in self.bh_states:
            self.events.append(("bh_retire", e.name))
            self.bh_states.remove(e.name)
        # Unconditionally outside bh::states() branch!
        self.pre_engine_destroy(e)
        if e.name in self.hot_tail:
            self._free_ptr("hot_tail", self.hot_tail.pop(e.name))
            self.events.append(("hot_tail_freed", e.name))
        if e.device in self.qsa_done:
            self._free_ptr("qsa_done", self.qsa_done.pop(e.device))
            self.events.append(("qsa_done_freed", f"dev{e.device}"))
        self.original_engine_dtor(e)

    def original_engine_dtor(self, e: MockEngine) -> None:
        self.events.append(("original_destroy_enter", e.name))
        if e.next_eng is not None:
            nxt = e.next_eng
            e.next_eng = None
            self.events.append(("next_reset", e.name))
            self.seams_cuda_destroy(nxt)
        # Upstream Engine::~Engine() frees dev_allocs_ BEFORE upstream non-Metal graphs_ loop!
        for ptr, mib in e.dev_allocs:
            if e.graphs:
                # mtgpu 5.2.0 BO reference retention physics: live GraphExec pins dense_ BO!
                self.bo_leaked_mib += mib
            self._free_ptr("dev_alloc", ptr)
        e.dev_allocs.clear()
        self.events.append(("dev_allocs_freed", e.name))
        for g in e.graphs:
            self._free_ptr("graph_exec_late", g)
        e.graphs.clear()
        if e.st_alive:
            self.destroyed_streams.append(e.name)
            if self.sym_pp_ever_active:
                self.sigabrt_triggers.append(f"p2p_stream_destroy:{e.name}")
            e.st_alive = False
        self.events.append(("original_destroy_exit", e.name))


def _idx(events: list[tuple[str, str]], kind: str, target: str) -> int:
    return events.index((kind, target))


def test_section_a2_teardown_cct() -> int:
    """Constrained Combinatorial Testing for Mystery 2 teardown ordering & zero-leak physics."""
    topologies = ("dual_p2p", "dual_no_p2p", "single_gpu")
    bh_modes = ((False, False), (True, False), (False, True), (True, True))
    skip_envs = (None, "1", "0")
    graph_modes = ((True, True), (False, True), (True, False), (False, False))
    resource_flags = (True, False)  # covers hot_tail/qsa_done/prefill/draft_slots

    checked = 0
    for topo, (bh0, bh1), skip_env, (g0, g1), res_on in itertools.product(
        topologies, bh_modes, skip_envs, graph_modes, resource_flags
    ):
        is_dual = topo != "single_gpu"
        if not is_dual and (bh1 or g1):
            continue  # physically impossible: no e1 on single-GPU

        sym_ready = (topo == "dual_p2p")
        e1 = (
            MockEngine(
                name="e1",
                device=1,
                graphs=["g1_a", "g1_b"] if g1 else [],
                step_passes=[1] if g1 else [],
                rec_made=[1] if g1 else [],
                dev_allocs=[("e1_dense_bo", 720), ("e1_kv_bo", 52)],
            )
            if is_dual
            else None
        )
        e0 = MockEngine(
            name="e0",
            device=0,
            next_eng=e1,
            graphs=["g0_a"] if g0 else [],
            step_passes=[1] if g0 else [],
            rec_made=[1] if g0 else [],
            dev_allocs=[("e0_dense_bo", 720)],
        )

        w = TeardownWorld(
            skip_p2p_env=skip_env,
            sym_pp_ready=sym_ready,
            cur_dev=0,
            bh_states=({x for x, flag in (("e0", bh0), ("e1", bh1)) if flag}),
            sym_graph_lru={0: ["e0"], 1: ["e1"] if is_dual else []},
            draft_slots=({"e0": "ds0", **({"e1": "ds1"} if is_dual else {})} if res_on else {}),
            prefill_sgemm=({0: ("sg0", 64, True), **({1: ("sg1", 64, True)} if is_dual else {})} if res_on else {}),
            prefill_compact=({0: ("cm0", True), **({1: ("cm1", True)} if is_dual else {})} if res_on else {}),
            hot_tail=({"e0": "ht0", **({"e1": "ht1"} if is_dual else {})} if res_on else {}),
            qsa_done=({0: "qd0", **({1: "qd1"} if is_dual else {})} if res_on else {}),
            sym_pp_bos=({"pp_inbox1_0", "pp_flag1", "ep_in_buf"} if sym_ready else set()),
        )

        w.seams_cuda_destroy(e0)
        # Process-exit std::atexit second call + third redundant call (idempotency!)
        w.sym_cleanup_all("atexit")
        w.sym_cleanup_all("terminate_redundant")
        # Out-of-bounds dev guard on prefill scratches
        w.free_prefill_scratches(-1)
        w.free_prefill_scratches(16)
        checked += 1

        # 1. Zero BO leak & zero double-free in EVERY combination
        assert w.bo_leaked_mib == 0, f"A2 BO leak {w.bo_leaked_mib} MiB in {topo}/{skip_env}"
        assert not w.double_frees, f"A2 double free {w.double_frees} in {topo}/{skip_env}"

        # 2. All resources strictly reclaimed & LRU purged & device restored
        assert not w.sym_pp_bos and not w.sym_pp_ready
        assert not w.draft_slots and not w.hot_tail and not w.qsa_done
        assert not w.sym_graph_lru[0] and not w.sym_graph_lru[1]
        for dev, (p, cap, hl) in w.prefill_sgemm.items():
            assert p is None and cap == 0 and not hl
        for dev, (p, hl) in w.prefill_compact.items():
            assert p is None and not hl
        assert w.cur_dev == 0

        # 3. Strict partial-order invariants across e0 and (if dual) e1
        engs = (e0, e1) if is_dual else (e0,)
        for eng in engs:
            ev = w.events
            i_pre = _idx(ev, "pre_engine_destroy_enter", eng.name)
            i_pre_out = _idx(ev, "pre_engine_destroy_exit", eng.name)
            i_orig = _idx(ev, "original_destroy_enter", eng.name)
            i_dev_free = _idx(ev, "dev_allocs_freed", eng.name)
            i_sync_st = _idx(ev, "step2_sync_st", eng.name)
            i_drop = _idx(ev, "step2_drop_and_trim", eng.name)
            i_prefill = _idx(ev, "free_prefill_scratches", f"dev{eng.device}")

            assert i_pre < i_sync_st < i_drop < i_prefill < i_pre_out < i_orig < i_dev_free
            if res_on:
                assert i_pre_out < _idx(ev, "hot_tail_freed", eng.name) < i_orig
                assert i_pre_out < _idx(ev, "qsa_done_freed", f"dev{eng.device}") < i_orig
                assert i_drop < _idx(ev, "step3_draft_slots_freed", eng.name) < i_prefill

        # 4. Dual-GPU P2P specific invariants: sym_cleanup_all < next_reset AND BOTH e0/e1 st_ nulled!
        if sym_ready:
            assert _idx(w.events, "step1_sync", "e0") < _idx(w.events, "sym_cleanup_all_enter", "step1:e0")
            assert _idx(w.events, "step1_sync", "e1") < _idx(w.events, "sym_cleanup_all_enter", "step1:e0")
            assert _idx(w.events, "sym_cleanup_all_done", "step1:e0") < _idx(w.events, "next_reset", "e0")
            if skip_env != "0":
                assert not w.sigabrt_triggers, f"A2 P2P stream not suppressed: {w.sigabrt_triggers}"
                assert ("step4_null_st", "e0") in w.events
                assert ("step4_null_st", "e1") in w.events, "e1 missed s_sym_pp_ever_active!"
                assert w.destroyed_streams == []
            else:
                # Explicit HERD_MUSA_SKIP_P2P_STREAM_DESTROY=0 debug escape hatch
                assert w.destroyed_streams == ["e1", "e0"]
        else:
            # Non-P2P must NOT null st_; normal stream teardown proceeds
            assert not w.sigabrt_triggers
            assert ("step4_null_st", "e0") not in w.events
            expected_streams = ["e1", "e0"] if is_dual else ["e0"]
            assert w.destroyed_streams == expected_streams

    return checked


# ============================================================================
# SECTION B: Lexical Balanced-Brace Static Contract Auditor (Zero Cross-Func Bleed)
# ============================================================================

def strip_cpp_comments(src: str) -> str:
    """Remove // and /* */ comments while preserving string/char literals and newlines."""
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
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def find_matching_brace(code: str, open_idx: int) -> int:
    """Given index of '{', return index of its balanced matching '}' (string/char-aware)."""
    assert code[open_idx] == "{"
    depth = 0
    i = open_idx
    n = len(code)
    while i < n:
        c = code[i]
        if c == '"' or c == "'":
            quote = c
            i += 1
            while i < n:
                ch = code[i]
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                i += 1
                if ch == quote:
                    break
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_block_after(code: str, pattern: str, start: int = 0) -> tuple[str, int, int] | None:
    """Match regex ending at or right before '{' and return (body_including_braces, match_start, close_idx)."""
    m = re.search(pattern, code[start:], flags=re.S)
    if not m:
        return None
    m_start = start + m.start()
    brace_pos = code.find("{", start + m.end() - 1)
    if brace_pos < 0:
        return None
    # Guard against matching a forward declaration ';' before '{'
    semi_pos = code.find(";", start + m.end() - 1)
    if 0 <= semi_pos < brace_pos:
        return None
    close_pos = find_matching_brace(code, brace_pos)
    if close_pos < 0:
        return None
    return code[brace_pos : close_pos + 1], m_start, close_pos


def extract_function_body(code: str, fn_name: str) -> tuple[str, int, int] | None:
    """Locate a C/C++ function definition by name (skipping declarations ending in ';')."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(code):
        # Scan balanced parens of parameter list
        p = m.end() - 1
        depth = 0
        n = len(code)
        while p < n:
            if code[p] == "(":
                depth += 1
            elif code[p] == ")":
                depth -= 1
                if depth == 0:
                    p += 1
                    break
            p += 1
        else:
            continue
        # Skip optional qualifiers (const, noexcept, __attribute__((...)), trailing return)
        q = p
        while q < n and code[q] not in "{;":
            q += 1
        if q < n and code[q] == "{":
            # Ensure we are at a definition header, not a call like `if (foo(...)) {`
            line_start = code.rfind("\n", 0, m.start()) + 1
            prefix = code[line_start : m.start()].strip()
            if re.search(r"\b(if|while|for|switch|return|else)\b\s*\(?$", prefix):
                continue
            if prefix.endswith("=") or prefix.endswith("&&") or prefix.endswith("||"):
                continue
            close_pos = find_matching_brace(code, q)
            if close_pos >= 0:
                return code[q : close_pos + 1], m.start(), close_pos
    return None


def is_under_musa_guard(code: str, offset: int) -> bool:
    """Walk preprocessor #if/#elif/#else/#endif stack up to offset; True iff __MUSA_BUILD__ active."""
    stack: list[tuple[bool, bool]] = []  # (is_musa_guard, currently_active_branch)
    pos = 0
    for line in code.splitlines(keepends=True):
        if pos > offset:
            break
        s = line.lstrip()
        if s.startswith("#"):
            directive = s[1:].lstrip()
            if re.match(r"if(def)?\b", directive):
                has_musa = "__MUSA_BUILD__" in directive and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", directive)
                stack.append((has_musa, has_musa))
            elif directive.startswith("ifndef"):
                stack.append((False, False))
            elif directive.startswith("elif"):
                if stack:
                    has_musa = "__MUSA_BUILD__" in directive and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", directive)
                    stack[-1] = (has_musa, has_musa)
            elif directive.startswith("else"):
                if stack:
                    was_musa, _ = stack[-1]
                    stack[-1] = (was_musa, not was_musa and False)
            elif directive.startswith("endif"):
                if stack:
                    stack.pop()
        pos += len(line)
    return any(active for _, active in stack)


def _audit_attention_overhaul(raw: str, defects: list[Defect]) -> None:
    fn = "attention_overhaul.hip"
    code = strip_cpp_comments(raw)

    # R1: ov_musa_qsa_fuse_merge_enabled() must default OFF (strict opt-in == '1')
    fm = extract_function_body(code, "ov_musa_qsa_fuse_merge_enabled")
    if not fm:
        defects.append(Defect("QSA_MISSING_FUSE_TOGGLE", "R1", fn, "ov_musa_qsa_fuse_merge_enabled() not found"))
    else:
        body, start, _ = fm
        if not is_under_musa_guard(code, start):
            defects.append(Defect("QSA_FUSE_TOGGLE_UNGUARDED", "R12", fn, "ov_musa_qsa_fuse_merge_enabled outside __MUSA_BUILD__"))
        if "HERD_MUSA_QSA_FUSE_MERGE" not in body:
            defects.append(Defect("QSA_FUSE_ENV_MISSING", "R1", fn, "HERD_MUSA_QSA_FUSE_MERGE env missing"))
        if re.search(r"!\s*v\s*\|\|\s*v\s*\[\s*0\s*\]\s*!=\s*'0'", body):
            defects.append(Defect("QSA_FUSE_DEFAULT_ON", "R1", fn, "HERD_MUSA_QSA_FUSE_MERGE must default OFF, found default-ON (!v || v[0] != '0')"))
        if not re.search(r"\bv\s*&&\s*v\s*\[\s*0\s*\]\s*==\s*'1'", body):
            defects.append(Defect("QSA_FUSE_NOT_STRICT_OPT_IN", "R1", fn, "ov_musa_qsa_fuse_merge_enabled must strictly check v && v[0] == '1'"))

    # R2: Both window and single-token branches decouple skinny_splits == 1 from fuse_on
    launcher = extract_function_body(code, "ov_launch_saw4_hot_tail_musa")
    if not launcher:
        defects.append(Defect("QSA_MISSING_LAUNCHER", "R2", fn, "ov_launch_saw4_hot_tail_musa() not found"))
    else:
        lbody, lstart, _ = launcher
        if not is_under_musa_guard(code, lstart):
            defects.append(Defect("QSA_LAUNCHER_UNGUARDED", "R12", fn, "ov_launch_saw4_hot_tail_musa outside __MUSA_BUILD__"))

        win_blk = extract_block_after(lbody, r"if\s*\(\s*tokens\s*>=\s*2\s*&&\s*tokens\s*<=\s*8\s*\)\s*\{")
        single_blk = extract_block_after(lbody, r"for\s*\(\s*int\s+t\s*=\s*0\s*;\s*t\s*<\s*tokens\s*;\s*\+\+t\s*\)\s*\{")
        branch_specs = (
            ("window", win_blk, "QSA_WINDOW"),
            ("single", single_blk, "QSA_SINGLE"),
        )
        decoupled_re = re.compile(
            r"(?:\bconst\s+bool\s+fused\s*=\s*\(\s*skinny_splits\s*==\s*1\s*\)\s*\|\|\s*"
            r"\(\s*fuse_on\s*&&\s*skinny_splits\s*<=\s*kMusaQsaFuseMaxSplits\s*&&\s*done_cnt\s*!=\s*nullptr\s*\)"
            r"|\bif\s*\(\s*skinny_splits\s*==\s*1\s*\)\s*\{[^}]*QsaFuseMode::kDirectSplit1)"
        )
        coupled_bad_re = re.compile(r"\bfused\s*=\s*fuse_on\s*&&\s*\(\s*skinny_splits\s*==\s*1\b")
        done_guard_re = re.compile(
            r"(?:done_cnt\s*=\s*\(\s*fuse_on\s*&&\s*skinny_splits\s*>=\s*2\s*&&\s*skinny_splits\s*<=\s*kMusaQsaFuseMaxSplits\s*\)"
            r"|if\s*\(\s*skinny_splits\s*==\s*1\s*\)\s*\{[^}]*\}\s*else\s*\{\s*uint32_t\s*\*\s*done_cnt\s*=\s*\(\s*fuse_on\s*&&\s*skinny_splits\s*<=\s*kMusaQsaFuseMaxSplits\s*\)\s*\?\s*ov_musa_qsa_done_cnt)"
        )
        for bname, blk, prefix in branch_specs:
            if not blk:
                defects.append(Defect(f"{prefix}_BRANCH_MISSING", "R2", fn, f"{bname} branch missing in ov_launch_saw4_hot_tail_musa"))
                continue
            bbody, _, _ = blk
            if coupled_bad_re.search(bbody):
                defects.append(Defect(f"{prefix}_SPLITS1_COUPLED", "R2", fn, f"{bname} branch still gates skinny_splits == 1 behind fuse_on"))
            if not decoupled_re.search(bbody):
                defects.append(Defect(f"{prefix}_SPLITS1_NOT_DECOUPLED", "R2", fn, f"{bname} branch missing decoupled fused=(skinny_splits==1)||(fuse_on && ...)"))
            if not done_guard_re.search(bbody):
                defects.append(Defect(f"{prefix}_DONE_CNT_BAD_GUARD", "R2", fn, f"{bname} branch done_cnt allocation must require fuse_on && skinny_splits >= 2 && <= kMusaQsaFuseMaxSplits"))

    # R2 (kernel-side null safety): splits == 1 passes done_cnt == nullptr; kernel MUST return before atomicAdd(&done_cnt[...])
    kbody_res = extract_function_body(code, "ov_saw_skinny_body")
    if kbody_res:
        kbody, _, _ = kbody_res
        m_atomic = re.search(r"atomicAdd\s*\(\s*&\s*done_cnt\s*\[", kbody)
        if m_atomic:
            before_atomic = kbody[: m_atomic.start()]
            s1_returns = 0
            pos = 0
            while True:
                blk = extract_block_after(before_atomic, r"if\s*\(\s*splits\s*==\s*1\s*\)\s*\{", start=pos)
                if not blk:
                    break
                if re.search(r"\breturn\s*;", blk[0]) and "done_cnt" not in blk[0]:
                    s1_returns += 1
                pos = blk[2] + 1
            if s1_returns < 2:
                defects.append(Defect("QSA_KERNEL_SPLITS1_NULL_DEREF_RISK", "R2", fn, f"ov_saw_skinny_body must have >=2 splits==1 early-return blocks (empty + normal) without done_cnt before atomicAdd; found {s1_returns}"))
            if not re.search(r"if\s*\(\s*!\s*done_cnt\s*\)\s*return\s*;", before_atomic):
                defects.append(Defect("QSA_KERNEL_EMPTY_SPLIT_MISSING_NULL_GUARD", "R2", fn, "ov_saw_skinny_body missing `if (!done_cnt) return;` guard before atomicAdd"))

    # R3: Exported prewarm (no-op when fuse OFF) and safe idempotent free
    pw = extract_function_body(code, "herd_musa_prewarm_qsa_done_cnt")
    if not pw:
        defects.append(Defect("QSA_MISSING_PREWARM_EXPORT", "R3", fn, "herd_musa_prewarm_qsa_done_cnt export missing"))
    else:
        pbody, pstart, _ = pw
        pheader = code[max(0, pstart - 96) : pstart]
        if 'extern "C"' not in pheader:
            defects.append(Defect("QSA_PREWARM_NOT_EXTERN_C", "R12", fn, "herd_musa_prewarm_qsa_done_cnt must be extern \"C\""))
        if not is_under_musa_guard(code, pstart):
            defects.append(Defect("QSA_PREWARM_UNGUARDED", "R12", fn, "herd_musa_prewarm_qsa_done_cnt outside __MUSA_BUILD__"))
        if not re.search(r"if\s*\(\s*!\s*ov_musa_qsa_fuse_merge_enabled\s*\(\s*\)", pbody):
            defects.append(Defect("QSA_PREWARM_NOT_GATED_BY_FUSE_ON", "R3", fn, "prewarm must early-return when ov_musa_qsa_fuse_merge_enabled() is false"))
        if "ov_musa_qsa_done_cnt" not in pbody:
            defects.append(Defect("QSA_PREWARM_NO_ALLOC_CALL", "R3", fn, "prewarm must call ov_musa_qsa_done_cnt"))

    fr = extract_function_body(code, "herd_musa_free_qsa_done_cnt")
    if not fr:
        defects.append(Defect("QSA_MISSING_FREE_EXPORT", "R3", fn, "herd_musa_free_qsa_done_cnt export missing"))
    else:
        fbody, fstart, _ = fr
        fheader = code[max(0, fstart - 96) : fstart]
        if 'extern "C"' not in fheader:
            defects.append(Defect("QSA_FREE_NOT_EXTERN_C", "R12", fn, "herd_musa_free_qsa_done_cnt must be extern \"C\""))
        if not is_under_musa_guard(code, fstart):
            defects.append(Defect("QSA_FREE_UNGUARDED", "R12", fn, "herd_musa_free_qsa_done_cnt outside __MUSA_BUILD__"))

        # Support BOTH direct implementation inside herd_musa_free_qsa_done_cnt AND delegation to ov_musa_qsa_done_cnt(..., do_free=true, dev)
        free_impl = fbody
        if "ov_musa_qsa_done_cnt" in fbody and "hipFree" not in fbody:
            helper = extract_function_body(code, "ov_musa_qsa_done_cnt")
            if helper:
                do_free_blk = extract_block_after(helper[0], r"if\s*\(\s*do_free\s*\)\s*\{")
                if do_free_blk:
                    free_impl = do_free_blk[0]
                else:
                    defects.append(Defect("QSA_FREE_DELEGATE_MISSING_BRANCH", "R3", fn, "ov_musa_qsa_done_cnt missing if (do_free) branch"))
                    free_impl = ""
            else:
                defects.append(Defect("QSA_FREE_DELEGATE_MISSING_HELPER", "R3", fn, "ov_musa_qsa_done_cnt helper missing"))
                free_impl = ""

        if free_impl:
            if not re.search(r"<\s*0\s*\|\|\s*\w+\s*>=\s*8", free_impl):
                defects.append(Defect("QSA_FREE_NO_OOB_GUARD", "R3", fn, "QSA done_cnt free missing dev < 0 || dev >= 8 bounds guard"))
            if "lock_guard" not in free_impl:
                defects.append(Defect("QSA_FREE_NO_MUTEX", "R3", fn, "QSA done_cnt free missing mutex lock_guard"))
            if not re.search(r"\.exchange\s*\(\s*nullptr\b", free_impl):
                defects.append(Defect("QSA_FREE_NO_ATOMIC_EXCHANGE_NULL", "R3", fn, "QSA done_cnt free must atomically .exchange(nullptr) to prevent double-free"))
            if "hipFree(" not in free_impl:
                defects.append(Defect("QSA_FREE_NO_HIPFREE", "R3", fn, "QSA done_cnt free missing hipFree(p)"))
            if "hipSetDevice(" not in free_impl:
                defects.append(Defect("QSA_FREE_NO_SET_DEVICE", "R3", fn, "QSA done_cnt free missing hipSetDevice restore"))


def _audit_seams_cuda(raw: str, defects: list[Defect]) -> None:
    fn = "seams_cuda.cpp"
    code = strip_cpp_comments(raw)

    # R4 & R12: Weak extern "C" declarations under __MUSA_BUILD__
    weak_syms = (
        ("herd_musa_prewarm_qsa_done_cnt", "SEAMS_CUDA_WEAK_PREWARM_MISSING"),
        ("herd_musa_free_qsa_done_cnt", "SEAMS_CUDA_WEAK_FREE_QSA_MISSING"),
        ("herd_musa_pre_engine_destroy", "SEAMS_CUDA_WEAK_PRE_DESTROY_MISSING"),
    )
    for sym, dcode in weak_syms:
        m = re.search(
            rf'extern\s+"C"\s+void\s+{sym}\s*\([^)]*\)\s*(?:noexcept\s*)?__attribute__\s*\(\(\s*weak\s*\)\)\s*;',
            code,
        )
        if not m:
            defects.append(Defect(dcode, "R12", fn, f"Missing weak extern \"C\" declaration for {sym}"))
        elif not is_under_musa_guard(code, m.start()):
            defects.append(Defect(f"{dcode}_UNGUARDED", "R12", fn, f"Weak decl {sym} outside __MUSA_BUILD__"))

    # R4: q4_hot_tail_init calls herd_musa_prewarm_qsa_done_cnt AFTER cudaSetDevice(e->device_)
    init_fn = extract_function_body(code, "q4_hot_tail_init")
    if not init_fn:
        defects.append(Defect("SEAMS_CUDA_MISSING_HOT_TAIL_INIT", "R4", fn, "q4_hot_tail_init() not found"))
    else:
        ibody, istart, _ = init_fn
        m_pw = re.search(r"if\s*\([^)]*herd_musa_prewarm_qsa_done_cnt[^)]*\)\s*herd_musa_prewarm_qsa_done_cnt\s*\(", ibody)
        if not m_pw:
            defects.append(Defect("SEAMS_CUDA_INIT_NO_PREWARM", "R4", fn, "q4_hot_tail_init missing guarded herd_musa_prewarm_qsa_done_cnt call"))
        else:
            if not is_under_musa_guard(code, istart + m_pw.start()):
                defects.append(Defect("SEAMS_CUDA_INIT_PREWARM_UNGUARDED", "R12", fn, "prewarm call in q4_hot_tail_init outside __MUSA_BUILD__"))
            m_setdev = re.search(r"cudaSetDevice\s*\(\s*e->device_\s*\)", ibody)
            if not m_setdev or m_setdev.start() >= m_pw.start():
                defects.append(Defect("SEAMS_CUDA_PREWARM_BEFORE_SET_DEVICE", "R4", fn, "q4_hot_tail_init must call cudaSetDevice(e->device_) BEFORE herd_musa_prewarm_qsa_done_cnt(e->st_) so GPU1 prewarms g_buf[1]"))

    # R4 & R11: destroy(Engine* e) calls pre_engine_destroy OUTSIDE bh::states() `if` and BEFORE original_destroy
    dest_fn = extract_function_body(code, "destroy")
    if not dest_fn:
        defects.append(Defect("SEAMS_CUDA_MISSING_DESTROY", "R4", fn, "destroy(Engine* e) not found"))
        return
    dbody, dstart, _ = dest_fn
    bh_if = extract_block_after(dbody, r"if\s*\(\s*auto\s+i\s*=\s*table\.find\s*\(\s*e\s*\)\s*;\s*i\s*!=\s*table\.end\s*\(\s*\)\s*\)\s*\{")
    bh_start, bh_end = (bh_if[1], bh_if[2]) if bh_if else (-1, -1)

    m_pre = re.search(r"if\s*\(\s*herd_musa_pre_engine_destroy\s*\)\s*herd_musa_pre_engine_destroy\s*\(\s*e\s*\)\s*;", dbody)
    m_ht = re.search(r"\bq4_hot_tail_free\s*\(\s*e\s*\)\s*;", dbody)
    m_fq = re.search(r"if\s*\(\s*herd_musa_free_qsa_done_cnt\s*\)\s*herd_musa_free_qsa_done_cnt\s*\(\s*e->device_\s*\)\s*;", dbody)
    m_orig = re.search(r"\boriginal_destroy\s*\(\s*e\s*\)\s*;", dbody)

    if not m_orig:
        defects.append(Defect("SEAMS_CUDA_NO_ORIG_DESTROY", "R4", fn, "original_destroy(e) missing in destroy()"))
        return
    if not m_pre:
        defects.append(Defect("SEAMS_CUDA_NO_PRE_DESTROY_CALL", "R4", fn, "destroy() missing guarded herd_musa_pre_engine_destroy(e)"))
    else:
        if bh_start <= m_pre.start() <= bh_end:
            defects.append(Defect("SEAMS_CUDA_PRE_DESTROY_INSIDE_BH_IF", "R4", fn, "herd_musa_pre_engine_destroy(e) MUST be outside bh::states() if-block (Qwen4 is not in bh::states()!)"))
        if not is_under_musa_guard(code, dstart + m_pre.start()):
            defects.append(Defect("SEAMS_CUDA_PRE_DESTROY_UNGUARDED", "R12", fn, "herd_musa_pre_engine_destroy(e) call outside __MUSA_BUILD__"))
        if m_pre.start() >= m_orig.start():
            defects.append(Defect("SEAMS_CUDA_PRE_DESTROY_AFTER_ORIG", "R11", fn, "herd_musa_pre_engine_destroy(e) must precede original_destroy(e)"))

    if not m_ht:
        defects.append(Defect("SEAMS_CUDA_NO_HOT_TAIL_FREE", "R4", fn, "destroy() missing q4_hot_tail_free(e)"))
    elif m_pre and not (m_pre.start() < m_ht.start() < m_orig.start()):
        defects.append(Defect("SEAMS_CUDA_HOT_TAIL_FREE_ORDER", "R11", fn, "Order must satisfy pre_engine_destroy < q4_hot_tail_free < original_destroy"))

    if not m_fq:
        defects.append(Defect("SEAMS_CUDA_NO_FREE_QSA_CALL", "R4", fn, "destroy() missing guarded herd_musa_free_qsa_done_cnt(e->device_)"))
    else:
        if bh_start <= m_fq.start() <= bh_end:
            defects.append(Defect("SEAMS_CUDA_FREE_QSA_INSIDE_BH_IF", "R4", fn, "herd_musa_free_qsa_done_cnt must be outside bh::states() if-block"))
        if m_pre and not (m_pre.start() < m_fq.start() < m_orig.start()):
            defects.append(Defect("SEAMS_CUDA_FREE_QSA_ORDER", "R11", fn, "Order must satisfy pre_engine_destroy < free_qsa_done_cnt < original_destroy"))


def _audit_musa_sym_pp(raw: str, defects: list[Defect]) -> None:
    fn = "musa_sym_pp.hip"
    code = strip_cpp_comments(raw)

    # R5: Exported extern "C" herd_musa_sym_cleanup_all()
    exp = extract_function_body(code, "herd_musa_sym_cleanup_all")
    if not exp:
        defects.append(Defect("SYM_PP_MISSING_CLEANUP_EXPORT", "R5", fn, "extern \"C\" herd_musa_sym_cleanup_all() export missing"))
    else:
        ebody, estart, _ = exp
        eheader = code[max(0, estart - 96) : estart]
        if 'extern "C"' not in eheader:
            defects.append(Defect("SYM_PP_EXPORT_NOT_EXTERN_C", "R12", fn, "herd_musa_sym_cleanup_all must be extern \"C\""))
        if not is_under_musa_guard(code, estart):
            defects.append(Defect("SYM_PP_EXPORT_UNGUARDED", "R12", fn, "herd_musa_sym_cleanup_all outside __MUSA_BUILD__"))
        if "sym_cleanup_all()" not in ebody:
            defects.append(Defect("SYM_PP_EXPORT_NO_DELEGATE", "R5", fn, "herd_musa_sym_cleanup_all must invoke sym_cleanup_all()"))

    # R5: sym_cleanup_all() strict idempotency + forbidden mtgpu 5.2.0 teardown APIs
    cl = extract_function_body(code, "sym_cleanup_all")
    if not cl:
        defects.append(Defect("SYM_PP_MISSING_CLEANUP_IMPL", "R5", fn, "sym_cleanup_all() not found"))
        return
    cbody, _, _ = cl
    if not re.search(r"if\s*\(\s*!\s*rt\.ready\.exchange\s*\(\s*false\b", cbody):
        defects.append(Defect("SYM_PP_CLEANUP_NOT_ATOMIC_IDEMPOTENT", "R5", fn, "sym_cleanup_all() must guard idempotency with rt.ready.exchange(false, ...)"))
    for bad_api in ("cudaEventDestroy", "cudaStreamDestroy", "cudaDeviceDisablePeerAccess", "mublasDestroy"):
        if re.search(rf"\b{bad_api}\s*\(", cbody):
            defects.append(Defect(f"SYM_PP_FORBIDDEN_{bad_api.upper()}", "R5", fn, f"sym_cleanup_all() MUST NOT call {bad_api}() on mtgpu 5.2.0 teardown!"))


def _audit_prefill(raw: str, defects: list[Defect]) -> None:
    fn = "prefill.hip"
    code = strip_cpp_comments(raw)

    # R6: Exported extern "C" herd_musa_free_prefill_scratches(int dev)
    exp = extract_function_body(code, "herd_musa_free_prefill_scratches")
    if not exp:
        defects.append(Defect("PREFILL_MISSING_FREE_EXPORT", "R6", fn, "extern \"C\" herd_musa_free_prefill_scratches(int dev) export missing"))
        return
    body, start, _ = exp
    header = code[max(0, start - 96) : start]
    if 'extern "C"' not in header:
        defects.append(Defect("PREFILL_EXPORT_NOT_EXTERN_C", "R12", fn, "herd_musa_free_prefill_scratches must be extern \"C\""))
    if not is_under_musa_guard(code, start):
        defects.append(Defect("PREFILL_EXPORT_UNGUARDED", "R12", fn, "herd_musa_free_prefill_scratches outside __MUSA_BUILD__"))

    # Bounds guard & device restore
    if not re.search(r"if\s*\(\s*dev\s*<\s*0\s*\|\|\s*dev\s*>=\s*16\s*\)\s*return\s*;", body):
        defects.append(Defect("PREFILL_FREE_NO_DEV_OOB_GUARD", "R6", fn, "Missing dev < 0 || dev >= 16 bounds check"))
    if "cudaSetDevice(" not in body or "prev_dev" not in body:
        defects.append(Defect("PREFILL_FREE_NO_DEV_RESTORE", "R6", fn, "Missing cudaSetDevice(dev) and prev_dev restoration"))

    # Both contexts: lock, cudaFree, null pointer & state reset
    if "musa_sgemm_ctx(dev)" not in body or "ctx.scratch" not in body:
        defects.append(Defect("PREFILL_FREE_MISSING_SGEMM_CTX", "R6", fn, "Missing musa_sgemm_ctx(dev).scratch cleanup"))
    if not re.search(r"ctx\.cap_bytes\s*=\s*0\s*;", body):
        defects.append(Defect("PREFILL_FREE_MISSING_CAP_BYTES_RESET", "R6", fn, "Must reset ctx.cap_bytes = 0 after freeing sgemm scratch"))
    if "musa_compact_ctx(dev)" not in body or "ctx.buf" not in body:
        defects.append(Defect("PREFILL_FREE_MISSING_COMPACT_CTX", "R6", fn, "Missing musa_compact_ctx(dev).buf cleanup"))
    if len(re.findall(r"ctx\.has_last\s*=\s*false\s*;", body)) < 2:
        defects.append(Defect("PREFILL_FREE_MISSING_HAS_LAST_RESET", "R6", fn, "Both sgemm and compact ctx must reset ctx.has_last = false"))
    if len(re.findall(r"ctx\.acquire\s*\(\s*\)\s*;", body)) < 2 or len(re.findall(r"ctx\.release\s*\(\s*\)\s*;", body)) < 2:
        defects.append(Defect("PREFILL_FREE_MISSING_SPINLOCK", "R6", fn, "Both sgemm and compact ctx must bracket free with ctx.acquire()/ctx.release()"))
    else:
        for acq_m, rel_m in zip(
            re.finditer(r"ctx\.acquire\s*\(\s*\)\s*;", body),
            re.finditer(r"ctx\.release\s*\(\s*\)\s*;", body),
        ):
            if acq_m.end() > rel_m.start() or re.search(r"\breturn\b", body[acq_m.end() : rel_m.start()]):
                defects.append(Defect("PREFILL_SPINLOCK_EARLY_RETURN_DEADLOCK", "R6", fn, "Spinlock critical section between ctx.acquire() and ctx.release() must NEVER early-return (deadlock!)"))
    if len(re.findall(r"\bcudaFree\s*\(", body)) < 2:
        defects.append(Defect("PREFILL_FREE_MISSING_CUDAFREE", "R6", fn, "Must call cudaFree on both ctx.scratch and ctx.buf"))

    # STRICT mtgpu 5.2.0 prohibition: NEVER destroy events, mublas handles, or streams!
    for bad_api in ("cudaEventDestroy", "mublasDestroy", "cudaStreamDestroy", "cudaDeviceDisablePeerAccess"):
        if re.search(rf"\b{bad_api}\s*\(", body):
            defects.append(Defect(f"PREFILL_FORBIDDEN_{bad_api.upper()}", "R6", fn, f"herd_musa_free_prefill_scratches MUST NOT call {bad_api}() on mtgpu 5.2.0!"))


def _audit_seams_cpp(raw: str, defects: list[Defect]) -> None:
    fn = "seams.cpp"
    code = strip_cpp_comments(raw)

    # Weak C declarations under __MUSA_BUILD__
    for sym, dcode in (
        ("herd_musa_sym_cleanup_all", "SEAMS_WEAK_SYM_CLEANUP_MISSING"),
        ("herd_musa_free_prefill_scratches", "SEAMS_WEAK_PREFILL_FREE_MISSING"),
    ):
        m = re.search(
            rf'extern\s+"C"\s+void\s+{sym}\s*\([^)]*\)\s*(?:noexcept\s*)?__attribute__\s*\(\(\s*weak\s*\)\)\s*;',
            code,
        )
        if not m:
            defects.append(Defect(dcode, "R12", fn, f"Missing weak extern \"C\" declaration for {sym}"))
        elif not is_under_musa_guard(code, m.start()):
            defects.append(Defect(f"{dcode}_UNGUARDED", "R12", fn, f"Weak decl {sym} outside __MUSA_BUILD__"))

    fn_res = extract_function_body(code, "herd_musa_pre_engine_destroy")
    if not fn_res:
        defects.append(Defect("SEAMS_MISSING_PRE_ENGINE_DESTROY", "R7", fn, "herd_musa_pre_engine_destroy(void*) not found"))
        return
    body, start, _ = fn_res
    header = code[max(0, start - 96) : start]
    if 'extern "C"' not in header:
        defects.append(Defect("SEAMS_PRE_DESTROY_NOT_EXTERN_C", "R12", fn, "herd_musa_pre_engine_destroy must be extern \"C\""))
    if not is_under_musa_guard(code, start):
        defects.append(Defect("SEAMS_PRE_DESTROY_UNGUARDED", "R12", fn, "herd_musa_pre_engine_destroy outside __MUSA_BUILD__"))

    # Step 1 (R7): sym_pp cleanup while e->next_ is alive + persistent s_sym_pp_ever_active
    m_ever = re.search(r"static\s+std::atomic<bool>\s+s_sym_pp_ever_active\s*\{\s*false\s*\}", body)
    if not m_ever:
        defects.append(Defect("SEAMS_MISSING_SYM_PP_EVER_ACTIVE", "R10", fn, "Must track persistent static std::atomic<bool> s_sym_pp_ever_active so e1 teardown remembers P2P after e0 Step 1 clears sym_pp_is_ready()"))
    m_s1_cond = re.search(r"if\s*\(\s*e->next_\s*&&\s*(?:herd::grouped_moe::)?sym_pp_is_ready\s*\(\s*\)\s*\)", body)
    m_s1_call = re.search(r"if\s*\(\s*herd_musa_sym_cleanup_all\s*\)\s*herd_musa_sym_cleanup_all\s*\(\s*\)\s*;", body)
    if not m_s1_cond or not m_s1_call:
        defects.append(Defect("SEAMS_STEP1_INCOMPLETE", "R7", fn, "Step 1 missing e->next_ && sym_pp_is_ready() -> herd_musa_sym_cleanup_all()"))
    if not re.search(r"e->next_->st_", body):
        defects.append(Defect("SEAMS_STEP1_NO_PEER_SYNC", "R7", fn, "Step 1 must synchronize peer stream e->next_->st_ before sym_cleanup_all()"))

    # Step 2 (R8): sync all 4 streams, purge sym_graph_lru, drop_recordings, trim_step_graphs(0,true), cudaGraphExecDestroy, clear vectors
    for st_field in ("e->swap_st_", "e->up_", "e->rs_", "e->st_"):
        if not re.search(rf"cudaStreamSynchronize\s*\([^)]*{re.escape(st_field)}", body):
            defects.append(Defect(f"SEAMS_STEP2_NO_SYNC_{st_field.split('->')[1].upper()}", "R8", fn, f"Step 2 missing cudaStreamSynchronize({st_field})"))
    m_lru = re.search(r"\bsym_graph_lru\s*\(", body)
    m_drop = re.search(r"\be->drop_recordings\s*\(\s*\)\s*;", body)
    m_trim = re.search(r"\be->trim_step_graphs\s*\(\s*0\s*,\s*true\s*\)\s*;", body)
    m_gdest = re.search(r"\bcudaGraphExecDestroy\s*\(", body)
    m_gclr = re.search(r"\be->graphs_\.clear\s*\(\s*\)\s*;", body)
    m_spclr = re.search(r"\be->step_passes_\.clear\s*\(\s*\)\s*;", body)
    m_rmclr = re.search(r"\be->rec_made_\.clear\s*\(\s*\)\s*;", body)
    for m_obj, code_id, desc in (
        (m_lru, "SEAMS_STEP2_NO_LRU_PURGE", "sym_graph_lru purge"),
        (m_drop, "SEAMS_STEP2_NO_DROP_REC", "e->drop_recordings()"),
        (m_trim, "SEAMS_STEP2_NO_TRIM_GRAPHS", "e->trim_step_graphs(0, true)"),
        (m_gdest, "SEAMS_STEP2_NO_GRAPH_EXEC_DESTROY", "cudaGraphExecDestroy loop over e->graphs_"),
        (m_gclr, "SEAMS_STEP2_NO_GRAPHS_CLEAR", "e->graphs_.clear()"),
        (m_spclr, "SEAMS_STEP2_NO_STEP_PASSES_CLEAR", "e->step_passes_.clear()"),
        (m_rmclr, "SEAMS_STEP2_NO_REC_MADE_CLEAR", "e->rec_made_.clear()"),
    ):
        if not m_obj:
            defects.append(Defect(code_id, "R8", fn, f"Step 2 missing {desc}"))

    # Step 3 (R9): g_draft_slots lock+free AND weak herd_musa_free_prefill_scratches(e->device_)
    m_slots_lock = re.search(r"g_draft_slots_lock\.exchange\s*\(\s*true\b", body)
    m_slots_free = re.search(r"cudaFree\s*\(\s*g_draft_slots\s*\[\s*i\s*\]\.dev_slots\s*\)", body)
    m_slots_unlock = re.search(r"g_draft_slots_lock\.store\s*\(\s*false\b", body)
    m_prefill_call = re.search(
        r"if\s*\(\s*herd_musa_free_prefill_scratches\s*\)\s*herd_musa_free_prefill_scratches\s*\(\s*e->device_\s*\)\s*;",
        body,
    )
    if not (m_slots_lock and m_slots_free and m_slots_unlock):
        defects.append(Defect("SEAMS_STEP3_DRAFT_SLOTS_INCOMPLETE", "R9", fn, "Step 3 missing locked g_draft_slots[i].dev_slots cudaFree + unlock"))
    elif m_slots_lock.end() > m_slots_unlock.start() or re.search(r"\breturn\b", body[m_slots_lock.end() : m_slots_unlock.start()]):
        defects.append(Defect("SEAMS_DRAFT_LOCK_EARLY_RETURN_DEADLOCK", "R9", fn, "g_draft_slots_lock critical section must NEVER early-return before store(false)"))
    if not m_prefill_call:
        defects.append(Defect("SEAMS_STEP3_MISSING_PREFILL_FREE", "R9", fn, "Step 3 missing weak call herd_musa_free_prefill_scratches(e->device_)"))

    # Step 4 (R10): HERD_MUSA_SKIP_P2P_STREAM_DESTROY (default ON) + s_sym_pp_ever_active -> e->st_ = nullptr + restore prev_dev
    m_env4 = re.search(r'std::getenv\s*\(\s*"HERD_MUSA_SKIP_P2P_STREAM_DESTROY"\s*\)', body)
    m_def_on = re.search(r"!\s*\(\s*v\s*&&\s*v\s*\[\s*0\s*\]\s*==\s*'0'\s*\)|!\s*v\s*\|\|\s*v\s*\[\s*0\s*\]\s*!=\s*'0'", body)
    m_null_st = re.search(r"\be->st_\s*=\s*nullptr\s*;", body)
    m_uses_ever = re.search(r"s_sym_pp_ever_active\.load\s*\(", body)
    m_restore = re.search(r"cudaSetDevice\s*\(\s*prev_dev\s*\)\s*;", body)
    if not m_env4:
        defects.append(Defect("SEAMS_STEP4_MISSING_ENV", "R10", fn, "Step 4 missing HERD_MUSA_SKIP_P2P_STREAM_DESTROY env"))
    if not m_def_on:
        defects.append(Defect("SEAMS_STEP4_NOT_DEFAULT_ON", "R10", fn, "HERD_MUSA_SKIP_P2P_STREAM_DESTROY must default ON (disabled only when =='0')"))
    if not m_uses_ever:
        defects.append(Defect("SEAMS_STEP4_DOES_NOT_CHECK_EVER_ACTIVE", "R10", fn, "Step 4 must gate e->st_ = nullptr on s_sym_pp_ever_active.load(...)"))
    if not m_null_st:
        defects.append(Defect("SEAMS_STEP4_MISSING_NULL_ST", "R10", fn, "Step 4 missing e->st_ = nullptr"))
    if not m_restore:
        defects.append(Defect("SEAMS_MISSING_RESTORE_PREV_DEV", "R10", fn, "Missing cudaSetDevice(prev_dev) before return"))

    # R11: Strict total ordering Step 1 < Step 2 < Step 3 < Step 4 < restore prev_dev
    anchors = [
        ("Step1:sym_cleanup_all", m_s1_call),
        ("Step2:drop_recordings", m_drop),
        ("Step2:GraphExecDestroy", m_gdest),
        ("Step2:graphs_clear", m_gclr),
        ("Step3:draft_slots_free", m_slots_free),
        ("Step3:free_prefill_scratches", m_prefill_call),
        ("Step4:null_st", m_null_st),
        ("Exit:restore_prev_dev", m_restore),
    ]
    present = [(name, m.start()) for name, m in anchors if m is not None]
    for (n1, p1), (n2, p2) in zip(present, present[1:]):
        if p1 >= p2:
            defects.append(Defect("SEAMS_STEP_ORDER_VIOLATION", "R11", fn, f"Teardown order violated: {n1} (pos {p1}) must precede {n2} (pos {p2})"))


def _count_c_params(param_str: str) -> int:
    s = param_str.strip()
    if not s or s == "void":
        return 0
    return s.count(",") + 1


def _audit_cross_tu_weak_symbols(sources: dict[str, str], defects: list[Defect]) -> None:
    """R12 Cross-TU link-time symbol agreement: every weak extern "C" hook MUST match an exact
    strong extern "C" visibility("default") definition with identical symbol name & arity
    (prevents silent nullptr weak-link disconnect on non--rdynamic static builds!)."""
    weak_decl_re = re.compile(
        r'extern\s+"C"\s+void\s+(herd_musa_\w+)\s*\(([^)]*)\)\s*(?:noexcept\s*)?__attribute__\s*\(\(\s*weak\s*\)\)\s*;'
    )
    strong_def_re = re.compile(
        r'extern\s+"C"\s+__attribute__\s*\(\(\s*visibility\s*\(\s*"default"\s*\)\s*\)\)\s+void\s+(herd_musa_\w+)\s*\(([^)]*)\)\s*(?:noexcept\s*)?\{'
    )
    strong_defs: dict[str, tuple[str, int]] = {}
    weak_refs: list[tuple[str, str, int]] = []
    for fname, raw in sources.items():
        code = strip_cpp_comments(raw)
        for m in strong_def_re.finditer(code):
            strong_defs[m.group(1)] = (fname, _count_c_params(m.group(2)))
        for m in weak_decl_re.finditer(code):
            weak_refs.append((fname, m.group(1), _count_c_params(m.group(2))))

    for fname, sym, arity in weak_refs:
        if sym not in strong_defs:
            defects.append(Defect("CROSS_TU_WEAK_SYMBOL_UNRESOLVED", "R12", fname, f"Weak symbol {sym} has NO matching extern \"C\" visibility(\"default\") strong definition across audited TUs (silent nullptr at runtime!)"))
        else:
            def_file, def_arity = strong_defs[sym]
            if def_arity != arity:
                defects.append(Defect("CROSS_TU_WEAK_SYMBOL_ARITY_MISMATCH", "R12", fname, f"Weak symbol {sym} arity {arity} mismatches definition in {def_file} (arity {def_arity})"))


def audit_sources(sources: dict[str, str]) -> list[Defect]:
    defects: list[Defect] = []
    _audit_attention_overhaul(sources["attention_overhaul.hip"], defects)
    _audit_seams_cuda(sources["seams_cuda.cpp"], defects)
    _audit_musa_sym_pp(sources["musa_sym_pp.hip"], defects)
    _audit_prefill(sources["prefill.hip"], defects)
    _audit_seams_cpp(sources["seams.cpp"], defects)
    _audit_cross_tu_weak_symbols(sources, defects)
    return defects


# ============================================================================
# SECTION C: Adversarial Negative-Mutation Self-Checks (31 Targeted Mutations)
# ============================================================================

def _make_clean_synthetic_baseline() -> dict[str, str]:
    """Minimal faithful 5-file synthetic reference that MUST pass audit_sources() with 0 defects."""
    return {
        "attention_overhaul.hip": """
#if defined(__MUSA_BUILD__)
template <bool Fused>
__device__ void ov_saw_skinny_body(int splits, uint32_t* done_cnt, int slot) {
    if (true) {
        if constexpr (Fused) {
            if (splits == 1) { return; }
        }
        if (!done_cnt) return;
    }
    if constexpr (Fused) {
        if (splits == 1) { return; }
    }
    if constexpr (Fused) {
        (void)atomicAdd(&done_cnt[slot * 16], 1u);
    }
}
static inline bool ov_musa_qsa_fuse_merge_enabled() {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_QSA_FUSE_MERGE");
        return v && v[0] == '1';
    }();
    return enabled;
}
static uint32_t* ov_musa_qsa_done_cnt(int slots, void* stream, bool do_free = false, int free_dev = -1) {
    static std::atomic<uint32_t*> g_buf[8]{};
    static std::mutex g_mu;
    if (do_free) {
        if (free_dev < 0 || free_dev >= 8) return nullptr;
        std::lock_guard<std::mutex> lock(g_mu);
        uint32_t* p = g_buf[free_dev].exchange(nullptr, std::memory_order_acq_rel);
        if (!p) return nullptr;
        int prev_dev = 0;
        const bool got = (hipGetDevice(&prev_dev) == hipSuccess);
        if (got && prev_dev != free_dev) (void)hipSetDevice(free_dev);
        (void)hipFree(p);
        if (got && prev_dev != free_dev) (void)hipSetDevice(prev_dev);
        return nullptr;
    }
    return nullptr;
}
extern "C" __attribute__((visibility("default"))) void herd_musa_prewarm_qsa_done_cnt(void* stream) noexcept {
    if (!ov_musa_qsa_fuse_merge_enabled() || !stream) return;
    (void)ov_musa_qsa_done_cnt(kMusaQsaDoneMaxSlots, stream);
}
extern "C" __attribute__((visibility("default"))) void herd_musa_free_qsa_done_cnt(int dev) noexcept {
    (void)ov_musa_qsa_done_cnt(0, nullptr, true, dev);
}
static void ov_launch_saw4_hot_tail_musa(int tokens, int kv_heads, void* s) {
    const bool fuse_on = ov_musa_qsa_fuse_merge_enabled();
    if (tokens >= 2 && tokens <= 8) {
        const int skinny_splits = 2;
        uint32_t* done_cnt = (fuse_on && skinny_splits >= 2 && skinny_splits <= kMusaQsaFuseMaxSplits)
                                 ? ov_musa_qsa_done_cnt(kv_heads * tokens, s) : nullptr;
        const bool fused = (skinny_splits == 1) ||
                           (fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits && done_cnt != nullptr);
        (void)fused;
        return;
    }
    for (int t = 0; t < tokens; ++t) {
        const int skinny_splits = 2;
        uint32_t* done_cnt = (fuse_on && skinny_splits >= 2 && skinny_splits <= kMusaQsaFuseMaxSplits)
                                 ? ov_musa_qsa_done_cnt(kv_heads, s) : nullptr;
        const bool fused = (skinny_splits == 1) ||
                           (fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits && done_cnt != nullptr);
        (void)fused;
    }
}
#endif
""",
        "seams_cuda.cpp": """
#if defined(__MUSA_BUILD__)
extern "C" void herd_musa_prewarm_qsa_done_cnt(void* stream) noexcept __attribute__((weak));
extern "C" void herd_musa_free_qsa_done_cnt(int dev) noexcept __attribute__((weak));
extern "C" void herd_musa_pre_engine_destroy(void* engine_ptr) noexcept __attribute__((weak));
#endif
void q4_hot_tail_init(Qwen4* e) {
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    if (prev_dev != e->device_) cudaSetDevice(e->device_);
#if defined(__MUSA_BUILD__)
    if (herd_musa_prewarm_qsa_done_cnt && e->st_) herd_musa_prewarm_qsa_done_cnt(e->st_);
#endif
}
void destroy(Engine* e) {
    auto& table = bh::states();
    if (auto i = table.find(e); i != table.end()) {
        table.erase(i);
    }
#if defined(__MUSA_BUILD__)
    if (herd_musa_pre_engine_destroy) herd_musa_pre_engine_destroy(e);
    q4_hot_tail_free(e);
    if (herd_musa_free_qsa_done_cnt) herd_musa_free_qsa_done_cnt(e->device_);
#endif
    original_destroy(e);
}
""",
        "musa_sym_pp.hip": """
#if defined(__MUSA_BUILD__)
namespace herd::grouped_moe {
void sym_cleanup_all() noexcept {
    auto& rt = sym_rt();
    if (!rt.ready.exchange(false, std::memory_order_acq_rel)) return;
    for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d);
        (void)cudaDeviceSynchronize();
    }
}
}
extern "C" __attribute__((visibility("default"))) void herd_musa_sym_cleanup_all() noexcept {
    herd::grouped_moe::sym_cleanup_all();
}
#endif
""",
        "prefill.hip": """
#if defined(__MUSA_BUILD__)
extern "C" __attribute__((visibility("default"))) void herd_musa_free_prefill_scratches(int dev) noexcept {
    if (dev < 0 || dev >= 16) return;
    int prev_dev = 0;
    const bool got = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (got && prev_dev != dev) (void)cudaSetDevice(dev);
    {
        auto& ctx = herd::grouped_moe::musa_sgemm_ctx(dev);
        ctx.acquire();
        if (ctx.scratch) {
            (void)cudaFree(ctx.scratch);
            ctx.scratch = nullptr;
            ctx.cap_bytes = 0;
            ctx.has_last = false;
        }
        ctx.release();
    }
    {
        auto& ctx = herd::grouped_moe::musa_compact_ctx(dev);
        ctx.acquire();
        if (ctx.buf) {
            (void)cudaFree(ctx.buf);
            ctx.buf = nullptr;
            ctx.has_last = false;
        }
        ctx.release();
    }
    if (got && prev_dev != dev) (void)cudaSetDevice(prev_dev);
}
#endif
""",
        "seams.cpp": """
#if defined(__MUSA_BUILD__)
extern "C" void herd_musa_sym_cleanup_all() noexcept __attribute__((weak));
extern "C" void herd_musa_free_prefill_scratches(int dev) noexcept __attribute__((weak));
extern "C" __attribute__((visibility("default"))) void herd_musa_pre_engine_destroy(void* engine_ptr) noexcept {
    auto* e = static_cast<Engine*>(engine_ptr);
    if (!e) return;
    static std::atomic<bool> s_sym_pp_ever_active{false};
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    if (e->next_ && herd::grouped_moe::sym_pp_is_ready()) {
        s_sym_pp_ever_active.store(true, std::memory_order_relaxed);
        (void)cudaSetDevice(e->device_);
        if (e->st_) (void)cudaStreamSynchronize(e->st_);
        (void)cudaSetDevice(e->next_->device_);
        if (e->next_->st_) (void)cudaStreamSynchronize(e->next_->st_);
        if (herd_musa_sym_cleanup_all) herd_musa_sym_cleanup_all();
    }
    (void)cudaSetDevice(e->device_);
    if (e->swap_st_) (void)cudaStreamSynchronize(e->swap_st_);
    if (e->up_) (void)cudaStreamSynchronize(e->up_);
    if (e->rs_) (void)cudaStreamSynchronize(e->rs_);
    if (e->st_) (void)cudaStreamSynchronize(e->st_);
    auto& lru = sym_graph_lru(e->device_ != 0 ? 1 : 0);
    lru.clear();
    e->drop_recordings();
    e->trim_step_graphs(0, true);
    for (void* g : e->graphs_) if (g) (void)cudaGraphExecDestroy(g);
    e->graphs_.clear();
    e->step_passes_.clear();
    e->rec_made_.clear();
    while (g_draft_slots_lock.exchange(true, std::memory_order_acquire)) {}
    for (int i = 0; i < 8; ++i) {
        if (g_draft_slots[i].eng == e) {
            if (g_draft_slots[i].dev_slots) (void)cudaFree(g_draft_slots[i].dev_slots);
            break;
        }
    }
    g_draft_slots_lock.store(false, std::memory_order_release);
    if (herd_musa_free_prefill_scratches) herd_musa_free_prefill_scratches(e->device_);
    static const bool skip_p2p = [] {
        const char* v = std::getenv("HERD_MUSA_SKIP_P2P_STREAM_DESTROY");
        return !(v && v[0] == '0');
    }();
    if (skip_p2p && s_sym_pp_ever_active.load(std::memory_order_relaxed)) {
        e->st_ = nullptr;
    }
    (void)cudaSetDevice(prev_dev);
}
#endif
""",
    }


def _rep(s: str, old: str, new: str, count: int = 1) -> str:
    assert old in s, f"Mutation setup error: pattern not found: {old!r}"
    return s.replace(old, new, count)


def test_section_c_adversarial_mutations() -> int:
    """Verify 0 false positives on clean synthetic baseline AND 100% detection across 25 mutations."""
    base = _make_clean_synthetic_baseline()
    base_defects = audit_sources(base)
    assert not base_defects, f"Clean synthetic baseline unexpectedly failed: {base_defects}"

    # Decoy non-violation check: forbidden API in a NEIGHBORING function must NOT cause false positive!
    decoy_ok = dict(base)
    decoy_ok["prefill.hip"] += "\n#if defined(__MUSA_BUILD__)\nvoid other_fn(void* ev, void* h) { cudaEventDestroy(ev); mublasDestroy(h); }\n#endif\n"
    assert not audit_sources(decoy_ok), "False positive: cross-function brace bleed detected!"

    # Direct-free variant (without delegation to ov_musa_qsa_done_cnt) must also pass cleanly!
    direct_free_ok = dict(base)
    direct_free_ok["attention_overhaul.hip"] = _rep(
        base["attention_overhaul.hip"],
        'extern "C" __attribute__((visibility("default"))) void herd_musa_free_qsa_done_cnt(int dev) noexcept {\n'
        "    (void)ov_musa_qsa_done_cnt(0, nullptr, true, dev);\n}",
        'extern "C" __attribute__((visibility("default"))) void herd_musa_free_qsa_done_cnt(int dev) noexcept {\n'
        "    if (dev < 0 || dev >= 8) return;\n"
        "    std::lock_guard<std::mutex> lock(g_mu);\n"
        "    uint32_t* p = g_buf[dev].exchange(nullptr, std::memory_order_acq_rel);\n"
        "    if (!p) return;\n"
        "    int prev_dev = 0; hipGetDevice(&prev_dev); hipSetDevice(dev); hipFree(p); hipSetDevice(prev_dev);\n}",
    )
    assert not audit_sources(direct_free_ok), f"False positive on direct-free style: {audit_sources(direct_free_ok)}"

    # Table-driven 25 adversarial mutations: (name, file, mutator, expected_req_or_code_substr)
    mutations: list[tuple[str, str, Callable[[str], str], str]] = [
        ("M01_qsa_default_on", "attention_overhaul.hip",
         lambda s: _rep(s, "return v && v[0] == '1';", "return !v || v[0] != '0';"), "QSA_FUSE_DEFAULT_ON"),
        ("M02_qsa_window_splits1_coupled", "attention_overhaul.hip",
         lambda s: _rep(s, "const bool fused = (skinny_splits == 1) ||\n                           (fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits && done_cnt != nullptr);",
                        "const bool fused = fuse_on && (skinny_splits == 1 || (skinny_splits <= kMusaQsaFuseMaxSplits && done_cnt != nullptr));", 1),
         "QSA_WINDOW_SPLITS1_COUPLED"),
        ("M03_qsa_single_splits1_coupled", "attention_overhaul.hip",
         lambda s: s[::-1].replace(
             "const bool fused = (skinny_splits == 1) ||\n                           (fuse_on && skinny_splits <= kMusaQsaFuseMaxSplits && done_cnt != nullptr);"[::-1],
             "const bool fused = fuse_on && (skinny_splits == 1 || (skinny_splits <= kMusaQsaFuseMaxSplits && done_cnt != nullptr));"[::-1],
             1,
         )[::-1],
         "QSA_SINGLE_SPLITS1_COUPLED"),
        ("M04_qsa_splits1_allocs_done_cnt", "attention_overhaul.hip",
         lambda s: _rep(s, "fuse_on && skinny_splits >= 2 && skinny_splits <= kMusaQsaFuseMaxSplits",
                        "fuse_on && skinny_splits >= 1 && skinny_splits <= kMusaQsaFuseMaxSplits", 1),
         "QSA_WINDOW_DONE_CNT_BAD_GUARD"),
        ("M05_qsa_prewarm_unconditional_alloc", "attention_overhaul.hip",
         lambda s: _rep(s, "if (!ov_musa_qsa_fuse_merge_enabled() || !stream) return;", "if (!stream) return;"),
         "QSA_PREWARM_NOT_GATED_BY_FUSE_ON"),
        ("M06_qsa_free_no_atomic_null", "attention_overhaul.hip",
         lambda s: _rep(s, "g_buf[free_dev].exchange(nullptr, std::memory_order_acq_rel)", "g_buf[free_dev].load()"),
         "QSA_FREE_NO_ATOMIC_EXCHANGE_NULL"),
        ("M07_qsa_free_no_oob_guard", "attention_overhaul.hip",
         lambda s: _rep(s, "if (free_dev < 0 || free_dev >= 8) return nullptr;", ""),
         "QSA_FREE_NO_OOB_GUARD"),
        ("M08_seams_cuda_pre_destroy_inside_bh_if", "seams_cuda.cpp",
         lambda s: _rep(
             _rep(s, "    if (herd_musa_pre_engine_destroy) herd_musa_pre_engine_destroy(e);\n", ""),
             "        table.erase(i);\n",
             "        table.erase(i);\n        if (herd_musa_pre_engine_destroy) herd_musa_pre_engine_destroy(e);\n",
         ),
         "SEAMS_CUDA_PRE_DESTROY_INSIDE_BH_IF"),
        ("M09_seams_cuda_pre_destroy_after_orig", "seams_cuda.cpp",
         lambda s: _rep(
             _rep(s, "    if (herd_musa_pre_engine_destroy) herd_musa_pre_engine_destroy(e);\n", ""),
             "    original_destroy(e);\n",
             "    original_destroy(e);\n    if (herd_musa_pre_engine_destroy) herd_musa_pre_engine_destroy(e);\n",
         ),
         "SEAMS_CUDA_PRE_DESTROY_AFTER_ORIG"),
        ("M10_seams_cuda_free_qsa_before_pre_destroy", "seams_cuda.cpp",
         lambda s: _rep(
             s,
             "    if (herd_musa_pre_engine_destroy) herd_musa_pre_engine_destroy(e);\n    q4_hot_tail_free(e);\n    if (herd_musa_free_qsa_done_cnt) herd_musa_free_qsa_done_cnt(e->device_);",
             "    if (herd_musa_free_qsa_done_cnt) herd_musa_free_qsa_done_cnt(e->device_);\n    if (herd_musa_pre_engine_destroy) herd_musa_pre_engine_destroy(e);\n    q4_hot_tail_free(e);",
         ),
         "SEAMS_CUDA_FREE_QSA_ORDER"),
        ("M11_seams_cuda_missing_prewarm_in_init", "seams_cuda.cpp",
         lambda s: _rep(s, "if (herd_musa_prewarm_qsa_done_cnt && e->st_) herd_musa_prewarm_qsa_done_cnt(e->st_);", ""),
         "SEAMS_CUDA_INIT_NO_PREWARM"),
        ("M12_sym_pp_missing_export", "musa_sym_pp.hip",
         lambda s: _rep(s, "herd_musa_sym_cleanup_all", "other_cleanup_name"),
         "SYM_PP_MISSING_CLEANUP_EXPORT"),
        ("M13_sym_pp_forbidden_event_destroy", "musa_sym_pp.hip",
         lambda s: _rep(s, "(void)cudaDeviceSynchronize();", "(void)cudaDeviceSynchronize(); cudaEventDestroy(rt.ev);"),
         "SYM_PP_FORBIDDEN_CUDAEVENTDESTROY"),
        ("M14_sym_pp_forbidden_stream_destroy", "musa_sym_pp.hip",
         lambda s: _rep(s, "(void)cudaDeviceSynchronize();", "(void)cudaDeviceSynchronize(); cudaStreamDestroy(rt.st);"),
         "SYM_PP_FORBIDDEN_CUDASTREAMDESTROY"),
        ("M15_sym_pp_not_atomic_idempotent", "musa_sym_pp.hip",
         lambda s: _rep(s, "if (!rt.ready.exchange(false, std::memory_order_acq_rel)) return;", "if (!rt.ready.load()) return;"),
         "SYM_PP_CLEANUP_NOT_ATOMIC_IDEMPOTENT"),
        ("M16_prefill_missing_export", "prefill.hip",
         lambda s: _rep(s, "herd_musa_free_prefill_scratches", "other_free_scratches"),
         "PREFILL_MISSING_FREE_EXPORT"),
        ("M17_prefill_forbidden_event_destroy", "prefill.hip",
         lambda s: _rep(s, "ctx.has_last = false;", "ctx.has_last = false; cudaEventDestroy(ctx.done_ev);", 1),
         "PREFILL_FORBIDDEN_CUDAEVENTDESTROY"),
        ("M18_prefill_forbidden_mublas_destroy", "prefill.hip",
         lambda s: _rep(s, "ctx.cap_bytes = 0;", "ctx.cap_bytes = 0; mublasDestroy(ctx.handle);", 1),
         "PREFILL_FORBIDDEN_MUBLASDESTROY"),
        ("M19_prefill_missing_cap_bytes_reset", "prefill.hip",
         lambda s: _rep(s, "ctx.cap_bytes = 0;", ""),
         "PREFILL_FREE_MISSING_CAP_BYTES_RESET"),
        ("M20_seams_missing_prefill_free_call", "seams.cpp",
         lambda s: _rep(s, "if (herd_musa_free_prefill_scratches) herd_musa_free_prefill_scratches(e->device_);", "// omitted"),
         "SEAMS_STEP3_MISSING_PREFILL_FREE"),
        ("M21_seams_comment_spoof_prefill_call", "seams.cpp",
         lambda s: _rep(s, "if (herd_musa_free_prefill_scratches) herd_musa_free_prefill_scratches(e->device_);",
                        "/* if (herd_musa_free_prefill_scratches) herd_musa_free_prefill_scratches(e->device_); */"),
         "SEAMS_STEP3_MISSING_PREFILL_FREE"),
        ("M22_seams_missing_graph_exec_destroy", "seams.cpp",
         lambda s: _rep(s, "for (void* g : e->graphs_) if (g) (void)cudaGraphExecDestroy(g);", ""),
         "SEAMS_STEP2_NO_GRAPH_EXEC_DESTROY"),
        ("M23_seams_e1_forgets_ever_active", "seams.cpp",
         lambda s: _rep(s, "if (skip_p2p && s_sym_pp_ever_active.load(std::memory_order_relaxed))",
                        "if (skip_p2p && herd::grouped_moe::sym_pp_is_ready())"),
         "SEAMS_STEP4_DOES_NOT_CHECK_EVER_ACTIVE"),
        ("M24_seams_step4_before_step3", "seams.cpp",
         lambda s: _rep(
             _rep(s, "    if (herd_musa_free_prefill_scratches) herd_musa_free_prefill_scratches(e->device_);\n", ""),
             "    (void)cudaSetDevice(prev_dev);\n",
             "    if (herd_musa_free_prefill_scratches) herd_musa_free_prefill_scratches(e->device_);\n    (void)cudaSetDevice(prev_dev);\n",
         ),
         "SEAMS_STEP_ORDER_VIOLATION"),
        ("M25_seams_skip_p2p_default_off", "seams.cpp",
         lambda s: _rep(s, "return !(v && v[0] == '0');", "return v && v[0] == '1';"),
         "SEAMS_STEP4_NOT_DEFAULT_ON"),
        ("M26_seams_missing_musa_guard", "seams.cpp",
         lambda s: _rep(s, "#if defined(__MUSA_BUILD__)", "#if 1"),
         "SEAMS_PRE_DESTROY_UNGUARDED"),
        ("M27_cross_tu_weak_symbol_typo_silent_null", "seams_cuda.cpp",
         lambda s: _rep(s, "herd_musa_prewarm_qsa_done_cnt", "herd_musa_prewarm_qsa_done_cnt_typo"),
         "CROSS_TU_WEAK_SYMBOL_UNRESOLVED"),
        ("M28_prewarm_before_set_device", "seams_cuda.cpp",
         lambda s: _rep(
             s,
             "    if (prev_dev != e->device_) cudaSetDevice(e->device_);\n#if defined(__MUSA_BUILD__)\n    if (herd_musa_prewarm_qsa_done_cnt && e->st_) herd_musa_prewarm_qsa_done_cnt(e->st_);\n#endif",
             "#if defined(__MUSA_BUILD__)\n    if (herd_musa_prewarm_qsa_done_cnt && e->st_) herd_musa_prewarm_qsa_done_cnt(e->st_);\n#endif\n    if (prev_dev != e->device_) cudaSetDevice(e->device_);",
         ),
         "SEAMS_CUDA_PREWARM_BEFORE_SET_DEVICE"),
        ("M29_prefill_spinlock_early_return_deadlock", "prefill.hip",
         lambda s: _rep(s, "if (ctx.scratch) {", "if (!ctx.scratch) return;\n        if (ctx.scratch) {"),
         "PREFILL_SPINLOCK_EARLY_RETURN_DEADLOCK"),
        ("M30_seams_draft_lock_early_return_deadlock", "seams.cpp",
         lambda s: _rep(s, "break;\n        }\n    }\n    g_draft_slots_lock", "return;\n        }\n    }\n    g_draft_slots_lock"),
         "SEAMS_DRAFT_LOCK_EARLY_RETURN_DEADLOCK"),
        ("M31_kernel_splits1_missing_return_null_deref", "attention_overhaul.hip",
         lambda s: _rep(s, "if (splits == 1) { return; }", "if (splits == 1) { (void)0; }", 1),
         "QSA_KERNEL_SPLITS1_NULL_DEREF_RISK"),
    ]

    for mname, target_file, mutator, want_code in mutations:
        mutated = dict(base)
        mutated[target_file] = mutator(base[target_file])
        found = audit_sources(mutated)
        codes = {d.code for d in found}
        assert want_code in codes, (
            f"Mutation {mname} ESCAPED auditor! Expected {want_code}, got {sorted(codes)}"
        )

    return len(mutations)


# ============================================================================
# SECTION D: Live Repository Audit
# ============================================================================

def audit_live_repo() -> list[Defect]:
    sources: dict[str, str] = {}
    for key, path in TARGET_PATHS.items():
        if not path.is_file():
            return [Defect("MISSING_TARGET_FILE", "R12", key, f"Target file does not exist: {path}")]
        sources[key] = path.read_text(encoding="utf-8", errors="replace")
    return audit_sources(sources)


def main() -> int:
    a1_cases = test_section_a1_qsa_cct()
    print(f"[PASS] Section A1 (Mystery 1 QSA CCT matrix + multi-dev lifecycle): {a1_cases} constrained combos verified")

    a2_cases = test_section_a2_teardown_cct()
    print(f"[PASS] Section A2 (Mystery 2 Teardown physics + total-order CCT): {a2_cases} constrained combos verified")

    c_muts = test_section_c_adversarial_mutations()
    print(f"[PASS] Section C  (Adversarial negative-mutation self-checks): {c_muts}/{c_muts} mutations caught, 0 false positives")

    live_defects = audit_live_repo()
    if live_defects:
        by_req: dict[str, list[Defect]] = {}
        for d in live_defects:
            by_req.setdefault(d.req, []).append(d)
        print(f"[FAIL] Section D  (Live repo audit): {len(live_defects)} defect(s) across {len(by_req)} requirement(s):")
        for req in ALL_REQS:
            if req in by_req:
                for d in by_req[req]:
                    print(f"  - [{d.req}] {d.file} :: {d.code} -> {d.message}")
        return 1

    print(f"[PASS] Section D  (Live repo audit): all {len(ALL_REQS)} requirements (R1..R12) verified across {len(TARGET_PATHS)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
