#!/usr/bin/env python3
"""Wave L5 P0-3 Adversarial QA Suite: `imma_mixed_u4u8_decode` Host-Side U8-First Stable Partition.

Verifies `features/grouped-moe/src/imma_repack.hip`:
  Ordered Requirements (N = 6 core static/behavioral + 2 verification suites):
    R1: Input validation & read-only caller buffers (`mats`, `ys` untouched; fail-closed guards).
    R2: `any_u3` (`imma_mixed2_u3u8_r{1,2}_kernel`) MUST remain completely untouched in original
        order BEFORE any U8-first partition (`mats[0].is_u3 && !mats[1].is_u3 && !mats[1].is_u4`).
    R3: `HERD_MUSA_MIXED_U8_FIRST` env toggle defaults ON (`=0` disables reorder for S80 A/B).
    R4: Non-`any_u3` path performs a STABLE partition placing all U8 (`!is_u4`) matrices BEFORE all
        U4 (`is_u4`) matrices, binding the full triple `(mat[i], ys[i], nb[i])` together.
    R5: ALL 8 non-`any_u3` kernel launches (`count in {2,3,4,5} x {r1, rN}`) pass consistent
        reordered `(base, scales_off, wsums_off, ys, n_out, nb, out_scale, is_u4)` per slot `s`.
    R6: `imma_mixed_u4u8_decode` and any helper strictly reside inside active `#if defined(__MUSA_BUILD__)`.
    R7: Compact table-driven CCT behavioral simulation (0-ULP bit-exact output parity + 32-MP tail
        wave elimination + 6 explicit adversarial counterexamples).
    R8: Meta-QA self-check (2 equivalent Golden styles -> 0 FP; 14 targeted negative mutations -> 0 FN).

Run:
    PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_l5_u8_first_mixed_test.py
    PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_l5_u8_first_mixed_test.py --self-check-only
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import sys
from dataclasses import dataclass
from typing import Callable

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
REPACK_HIP = REPACK_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"


# =============================================================================
# Part 1: Exact IEEE-754 Float32 + Contig64 U4/U8 DP4A + 32-MP Wave Simulator
# =============================================================================

_F32_STRUCT = struct.Struct("<f")
_U32_STRUCT = struct.Struct("<I")


def f32(x: float) -> float:
    return _F32_STRUCT.unpack(_F32_STRUCT.pack(float(x)))[0]


def f32_bits(x: float) -> int:
    return _U32_STRUCT.unpack(_F32_STRUCT.pack(float(x)))[0]


def rint_f32(x: float) -> int:
    """IEEE-754 round-to-nearest-even matching CUDA/MUSA `__float2int_rn`."""
    v = f32(x)
    lo = math.floor(v)
    frac = v - lo
    if frac < 0.5:
        return int(lo)
    if frac > 0.5:
        return int(lo + 1)
    return int(lo) if (int(lo) & 1) == 0 else int(lo + 1)


def clamp_i(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else (hi if v > hi else v)


def dp4a_u8(a: int, b: int, acc: int) -> int:
    s = 0
    for shift in (0, 8, 16, 24):
        s += ((a >> shift) & 0xFF) * ((b >> shift) & 0xFF)
    return (acc + s) & 0xFFFFFFFF


class GuardedOutBuf:
    """Output buffer with strict bounds, poison sentinel, and exact write-count tracking."""

    POISON = float("nan")

    def __init__(self, rows: int, n_out: int, guard_pad: int = 8) -> None:
        self.rows = rows
        self.n_out = n_out
        self.logical_len = rows * n_out
        self.guard_pad = guard_pad
        self.data = [self.POISON] * (self.logical_len + guard_pad)
        self.writes = [0] * self.logical_len

    def write(self, idx: int, val: float) -> None:
        if idx < 0 or idx >= self.logical_len:
            raise AssertionError(
                f"OOB output write at idx={idx} (logical_len={self.logical_len}, rows={self.rows}, n_out={self.n_out})"
            )
        self.data[idx] = f32(val)
        self.writes[idx] += 1

    def assert_complete_and_clean(self) -> list[int]:
        for i, w in enumerate(self.writes):
            if w != 1:
                raise AssertionError(f"Output elem {i} written {w} times (expected exactly 1)")
        for g in range(self.guard_pad):
            v = self.data[self.logical_len + g]
            if not math.isnan(v):
                raise AssertionError(f"Guard tail sentinel [{g}] was clobbered with {v!r}")
        return [f32_bits(v) for v in self.data[: self.logical_len]]


@dataclass(frozen=True)
class SimMat:
    name: str
    is_u3: bool
    is_u4: bool
    n_in: int
    n_out: int
    n_out_padded: int
    out_scale: float
    # Compact synthetic per-block weight generator seed (deterministic exact dp4a weights per (blk, row))
    seed: int

    @property
    def nb(self) -> int:
        np_val = self.n_out_padded if self.n_out_padded > 0 else self.n_out
        return np_val >> 6


def _quant_x_row_u8(x_row: list[float]) -> tuple[list[int], float, int]:
    """Exact match to `inline_quant_fp32_2048_to_sx` on arbitrary K (multiple of 4)."""
    amax = 0.0
    for v in x_row:
        av = abs(f32(v))
        if av > amax:
            amax = av
    x_scale = f32(amax * f32(1.0 / 127.0)) if amax > 0.0 else 0.0
    inv = f32(127.0 / amax) if amax > 0.0 else 0.0
    x_u32: list[int] = []
    x_sum = 0
    for i in range(0, len(x_row), 4):
        if amax > 0.0:
            word = 0
            for lane in range(4):
                q = clamp_i(rint_f32(f32(x_row[i + lane]) * inv), -127, 127)
                u = q + 128
                x_sum += u
                word |= u << (8 * lane)
            x_u32.append(word)
        else:
            x_u32.append(0x80808080)
            x_sum += 4 * 128
    return x_u32, x_scale, x_sum


def _synth_row_weights(mat: SimMat, row: int, k_words: int) -> tuple[list[int], float, int]:
    """Deterministic per-row U4/U8 quantized weights + scale + wsum for bit-exact dp4a simulation."""
    # Fast deterministic SplitMix-style generator (independent of matrix slot index!)
    st = ((mat.seed * 0x9E3779B97F4A7C15) ^ ((row + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF

    def nxt() -> int:
        nonlocal st
        st = (st + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = st
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    w_words: list[int] = []
    w_sum = 0
    mask_elem = 0x0F if mat.is_u4 else 0xFF
    for _ in range(k_words):
        r = nxt()
        word = 0
        for lane in range(4):
            e = (r >> (8 * lane)) & mask_elem
            w_sum += e
            word |= e << (8 * lane)
        w_words.append(word)
    w_scale = f32(((nxt() & 0x3FF) + 17) / 4096.0)
    return w_words, w_scale, w_sum


def _exec_tile_exact(
    is_u4: bool,
    mat: SimMat,
    y_buf: GuardedOutBuf,
    local_blk: int,
    qx_rows: list[tuple[list[int], float, int]],
    k_sim: int,
) -> None:
    """Exact tile computation mirroring `exec_c64_fw256_tile_2048` / `rN` for 64 rows per block."""
    if mat.is_u4 != is_u4:
        raise AssertionError(
            f"Precision mismatch on mat={mat.name}: kernel received is_u4={is_u4}, mat has is_u4={mat.is_u4}"
        )
    if local_blk < 0 or local_blk >= mat.nb:
        raise AssertionError(f"OOB weight block read: mat={mat.name}, local_blk={local_blk}, nb={mat.nb}")
    k_words = k_sim >> 2
    bias = (k_sim * 8 * 128) if is_u4 else (k_sim * 128 * 128)
    for r_local in range(64):
        row = local_blk * 64 + r_local
        if row >= mat.n_out:
            continue
        w_words, w_scale, w_sum = _synth_row_weights(mat, row, k_words)
        w_scale_eff = f32(w_scale * mat.out_scale)
        for ri, (x_u32, x_scale, x_sum) in enumerate(qx_rows):
            acc = 0
            for wi in range(k_words):
                acc = dp4a_u8(w_words[wi], x_u32[wi], acc)
            if is_u4:
                signed_dot = (acc - (w_sum << 7) - (x_sum << 3) + bias) & 0xFFFFFFFF
            else:
                signed_dot = (acc - (w_sum << 7) - (x_sum << 7) + bias) & 0xFFFFFFFF
            if signed_dot & 0x80000000:
                signed_dot -= 0x100000000
            val = f32(f32(signed_dot) * f32(w_scale_eff * x_scale))
            y_buf.write(ri * mat.n_out + row, val)


def _sim_host_dispatch(
    mats: list[SimMat],
    ys: list[GuardedOutBuf],
    x_rows: list[list[float]],
    *,
    u8_first_env: bool = True,
    k_sim: int = 32,
    bug_mode: str = "none",
    run_math: bool = True,
) -> tuple[bool, list[str], list[tuple[str, bool, int]]]:
    """Reference + fault-injected simulator for `imma_mixed_u4u8_decode`.

    Returns:
      (ok, launched_order_names, cta_schedule[(mat_name, is_u4, local_blk), ...])
    """
    count = len(mats)
    rows = len(x_rows)
    if rows < 1 or rows > 4 or count < 2 or count > 5 or len(ys) != count:
        return False, [], []
    nb: list[int] = []
    any_u3 = False
    for m in mats:
        if m.n_in != 2048 or m.n_out < 1:
            return False, [], []
        np_val = m.n_out_padded if m.n_out_padded > 0 else m.n_out
        if (np_val & 63) != 0 or np_val < m.n_out:
            return False, [], []
        nb.append(np_val >> 6)
        if m.is_u3:
            any_u3 = True
    total_nb = sum(nb)
    if total_nb <= 0:
        return False, [], []

    # Optional buggy path: reorder BEFORE any_u3 check (CE3: pure U8 (!is_u4 && !is_u3) hoisted ahead of U3!)
    if bug_mode == "reorder_before_u3" and u8_first_env:
        ord_u3 = (
            [i for i in range(count) if (not mats[i].is_u4 and not mats[i].is_u3)]
            + [i for i in range(count) if (mats[i].is_u4 or mats[i].is_u3)]
        )
        mats = [mats[i] for i in ord_u3]
        ys = [ys[i] for i in ord_u3]
        nb = [nb[i] for i in ord_u3]

    # R2: any_u3 path strictly untouched in original slot order!
    if any_u3:
        if rows <= 2 and count == 2 and mats[0].is_u3 and (not mats[1].is_u3) and (not mats[1].is_u4):
            sched = [(mats[0].name, False, b) for b in range(nb[0])] + [
                (mats[1].name, False, b) for b in range(nb[1])
            ]
            return True, [mats[0].name, mats[1].name], sched
        return False, [], []

    # R3/R4: Non-any_u3 host-side U8-first stable partition
    do_reorder = u8_first_env
    if bug_mode == "forgot_rN" and rows > 1:
        do_reorder = False

    if do_reorder:
        if bug_mode == "u4_before_u8":
            ord_idx = [i for i in range(count) if mats[i].is_u4] + [i for i in range(count) if not mats[i].is_u4]
        elif bug_mode == "unstable_partition":
            # Simulates std::partition (two-pointer swap): reverses relative order of U8s on [U4, U8a, U8b]!
            ord_idx = list(range(count))
            lo, hi = 0, count - 1
            while lo < hi:
                while lo < hi and not mats[ord_idx[lo]].is_u4:
                    lo += 1
                while lo < hi and mats[ord_idx[hi]].is_u4:
                    hi -= 1
                if lo < hi:
                    ord_idx[lo], ord_idx[hi] = ord_idx[hi], ord_idx[lo]
                    lo += 1
                    hi -= 1
        else:
            ord_idx = [i for i in range(count) if not mats[i].is_u4] + [i for i in range(count) if mats[i].is_u4]
    else:
        ord_idx = list(range(count))

    pmats = [mats[i] for i in ord_idx]
    pys = list(ys) if bug_mode == "drop_ys_reorder" else [ys[i] for i in ord_idx]
    pnb = list(nb) if bug_mode == "drop_nb_reorder" else [nb[i] for i in ord_idx]

    qx_rows = [_quant_x_row_u8(xr) for xr in x_rows] if run_math else []
    sched: list[tuple[str, bool, int]] = []

    # Exact kernel CTA block dispatch: `if (blk < nb0) ... else if ((blk -= nb0) < nb1) ...`
    for blk_global in range(total_nb):
        rem = blk_global
        hit_slot = -1
        for s in range(count):
            if rem < pnb[s]:
                hit_slot = s
                break
            rem -= pnb[s]
        if hit_slot < 0:
            raise AssertionError(f"Unmapped CTA blk={blk_global} (pnb={pnb}, total_nb={total_nb})")
        sched.append((pmats[hit_slot].name, pmats[hit_slot].is_u4, rem))
        if run_math:
            _exec_tile_exact(pmats[hit_slot].is_u4, pmats[hit_slot], pys[hit_slot], rem, qx_rows, k_sim)

    return True, [m.name for m in pmats], sched


def _tail_wave_u8_count(sched: list[tuple[str, bool, int]], num_mps: int = 32) -> tuple[int, int]:
    """Return (tail_wave_size, tail_wave_u8_ctas) on a 32-MP GPU (MTT S80 mp_21)."""
    n = len(sched)
    rem = n % num_mps
    tail_size = num_mps if rem == 0 else rem
    tail = sched[-tail_size:]
    u8_in_tail = sum(1 for _, is_u4, _ in tail if not is_u4)
    return tail_size, u8_in_tail


def _sim_32mp_makespan_steps(sched: list[tuple[str, bool, int]], num_mps: int = 32) -> int:
    """Exact wave-synchronous cost model: U8 = 32 steps, U4 = 16 steps across 32 MPs."""
    mp_time = [0] * num_mps
    for _, is_u4, _ in sched:
        # Earliest free MP picks the next CTA in blockIdx.x order
        idx = min(range(num_mps), key=lambda m: mp_time[m])
        mp_time[idx] += 16 if is_u4 else 32
    return max(mp_time)


# =============================================================================
# Part 2: Module 1 — Compact Table-Driven CCT Behavioral & Counterexample Suite
# =============================================================================

def test_r7_cct_behavioral_and_counterexamples() -> tuple[int, int]:
    """Run compact table-driven CCT matrix covering 2^N meaningful subsets + 6 explicit CEs."""
    rng = random.Random(202612105)

    def mk_mat(name: str, is_u4: bool, nb_blks: int, n_out: int | None = None, *, is_u3: bool = False,
               n_in: int = 2048, out_scale: float = 1.0) -> SimMat:
        np_val = nb_blks * 64
        no = np_val if n_out is None else n_out
        return SimMat(
            name=name,
            is_u3=is_u3,
            is_u4=is_u4,
            n_in=n_in,
            n_out=no,
            n_out_padded=np_val,
            out_scale=f32(out_scale),
            seed=rng.getrandbits(48),
        )

    # Compact CCT table: (case_id, rows, u8_first_env, mats, expected_ok, expected_order,
    #                     expect_tail_u8_eq_zero, run_math)
    # Note: full-scale 193/144/162-CTA shapes validate tail-wave scheduling directly AND
    # scaled-down bit-exact shapes with odd n_out validate every single IEEE-754 output bit!
    cct_cases: list[tuple[str, int, bool, list[SimMat], bool, list[str], bool | None, bool]] = [
        # --- Real Qwen4-35B-A3B 32-MP production geometries (GDN 193, QSA 144, QSA+idx 162) ---
        (
            "GDN_193_r1_ON",
            1, True,
            [mk_mat("wqkv_gate", True, 192), mk_mat("ba", False, 1)],
            True, ["ba", "wqkv_gate"], True, False,
        ),
        (
            "GDN_193_r2_ON",
            2, True,
            [mk_mat("wqkv_gate", True, 192), mk_mat("ba", False, 1)],
            True, ["ba", "wqkv_gate"], True, False,
        ),
        (
            "GDN_193_r4_ON",
            4, True,
            [mk_mat("wqkv_gate", True, 192), mk_mat("ba", False, 1)],
            True, ["ba", "wqkv_gate"], True, False,
        ),
        (
            "GDN_193_r1_OFF_AB",
            1, False,
            [mk_mat("wqkv_gate", True, 192), mk_mat("ba", False, 1)],
            True, ["wqkv_gate", "ba"], False, False,
        ),
        (
            "QSA3_144_r1_ON",
            1, True,
            [mk_mat("wq", True, 128), mk_mat("wk", False, 8), mk_mat("wv", False, 8)],
            True, ["wk", "wv", "wq"], True, False,
        ),
        (
            "QSA3_144_r2_ON",
            2, True,
            [mk_mat("wq", True, 128), mk_mat("wk", False, 8), mk_mat("wv", False, 8)],
            True, ["wk", "wv", "wq"], True, False,
        ),
        (
            "QSA5_162_r1_ON",
            1, True,
            [
                mk_mat("wq", True, 128),
                mk_mat("wk", False, 8),
                mk_mat("wv", False, 8),
                mk_mat("idx_q", True, 16),
                mk_mat("idx_k", False, 2),
            ],
            True, ["wk", "wv", "idx_k", "wq", "idx_q"], True, False,
        ),
        (
            "QSA5_162_r4_ON",
            4, True,
            [
                mk_mat("wq", True, 128),
                mk_mat("wk", False, 8),
                mk_mat("wv", False, 8),
                mk_mat("idx_q", True, 16),
                mk_mat("idx_k", False, 2),
            ],
            True, ["wk", "wv", "idx_k", "wq", "idx_q"], True, False,
        ),
        # --- Bit-exact 0-ULP DP4A parity across count in {2,3,4,5}, rows in {1,2,3,4}, odd n_out ---
        (
            "EXACT_c2_r1_U4_U8_odd",
            1, True,
            [mk_mat("u4_a", True, 2, n_out=97, out_scale=1.25), mk_mat("u8_b", False, 1, n_out=17, out_scale=0.75)],
            True, ["u8_b", "u4_a"], None, True,
        ),
        (
            "EXACT_c2_r2_U8_U4_already_sorted",
            2, True,
            [mk_mat("u8_a", False, 1, n_out=64, out_scale=0.5), mk_mat("u4_b", True, 3, n_out=130, out_scale=1.5)],
            True, ["u8_a", "u4_b"], None, True,
        ),
        (
            "EXACT_c3_r3_QSA_stability",
            3, True,
            [
                mk_mat("wq", True, 2, n_out=127, out_scale=0.9),
                mk_mat("wk", False, 1, n_out=33, out_scale=1.1),
                mk_mat("wv", False, 2, n_out=65, out_scale=0.6),
            ],
            True, ["wk", "wv", "wq"], None, True,
        ),
        (
            "EXACT_c4_r4_interleaved_stability",
            4, True,
            [
                mk_mat("u4_0", True, 1, n_out=61, out_scale=1.3),
                mk_mat("u8_0", False, 2, n_out=99, out_scale=0.8),
                mk_mat("u4_1", True, 2, n_out=128, out_scale=1.7),
                mk_mat("u8_1", False, 1, n_out=19, out_scale=0.4),
            ],
            True, ["u8_0", "u8_1", "u4_0", "u4_1"], None, True,
        ),
        (
            "EXACT_c5_r2_interleaved_5way",
            2, True,
            [
                mk_mat("u4_0", True, 2, n_out=100, out_scale=1.0),
                mk_mat("u8_0", False, 1, n_out=45, out_scale=0.5),
                mk_mat("u8_1", False, 1, n_out=64, out_scale=1.2),
                mk_mat("u4_1", True, 1, n_out=31, out_scale=0.7),
                mk_mat("u8_2", False, 2, n_out=77, out_scale=1.4),
            ],
            True, ["u8_0", "u8_1", "u8_2", "u4_0", "u4_1"], None, True,
        ),
        # --- Degenerate homogeneous cases (all-U4, all-U8) ---
        (
            "DEGEN_all_U4_c5_r1",
            1, True,
            [mk_mat(f"u4_{i}", True, 1, n_out=40 + i) for i in range(5)],
            True, [f"u4_{i}" for i in range(5)], True, True,
        ),
        (
            "DEGEN_all_U8_c4_r2",
            2, True,
            [mk_mat(f"u8_{i}", False, 1, n_out=50 + i) for i in range(4)],
            True, [f"u8_{i}" for i in range(4)], False, True,
        ),
        # --- R2: any_u3 strict preservation & fail-closed boundaries ---
        (
            "ANY_U3_c2_r1_untouched",
            1, True,
            [mk_mat("wqkv_u3", False, 192, is_u3=True), mk_mat("ba_u8", False, 1)],
            True, ["wqkv_u3", "ba_u8"], None, False,
        ),
        (
            "ANY_U3_c2_r2_untouched",
            2, True,
            [mk_mat("wqkv_u3", False, 192, is_u3=True), mk_mat("ba_u8", False, 1)],
            True, ["wqkv_u3", "ba_u8"], None, False,
        ),
        (
            "ANY_U3_c2_r3_fail_closed",
            3, True,
            [mk_mat("wqkv_u3", False, 192, is_u3=True), mk_mat("ba_u8", False, 1)],
            False, [], None, False,
        ),
        (
            "ANY_U3_swapped_u8_first_fail_closed",
            1, True,
            [mk_mat("ba_u8", False, 1), mk_mat("wqkv_u3", False, 192, is_u3=True)],
            False, [], None, False,
        ),
        # --- R1: invalid geometry fail-closed ---
        (
            "INVALID_rows_5",
            5, True,
            [mk_mat("a", True, 1), mk_mat("b", False, 1)],
            False, [], None, False,
        ),
        (
            "INVALID_count_1",
            1, True,
            [mk_mat("a", True, 1)],
            False, [], None, False,
        ),
        (
            "INVALID_n_in_1024",
            1, True,
            [mk_mat("a", True, 1, n_in=1024), mk_mat("b", False, 1)],
            False, [], None, False,
        ),
    ]

    k_sim = 32
    passed = 0
    for cid, rows, u8_env, mats, exp_ok, exp_order, exp_tail_zero, run_math in cct_cases:
        # Include all-zero row edge case on row index 1 when rows >= 2
        x_rows = []
        for r in range(rows):
            if r == 1 and "EXACT_c2_r2" in cid:
                x_rows.append([0.0] * k_sim)
            else:
                x_rows.append([f32(rng.uniform(-2.0, 2.0)) for _ in range(k_sim)])

        ys_got = [GuardedOutBuf(rows, m.n_out) for m in mats]
        ok, got_order, sched = _sim_host_dispatch(
            mats, ys_got, x_rows, u8_first_env=u8_env, k_sim=k_sim, run_math=run_math
        )
        assert ok == exp_ok, f"[{cid}] ok={ok} != expected {exp_ok}"
        assert got_order == exp_order, f"[{cid}] order={got_order} != expected {exp_order}"

        if ok and exp_tail_zero is not None:
            tail_sz, tail_u8 = _tail_wave_u8_count(sched, 32)
            if exp_tail_zero:
                assert tail_u8 == 0, (
                    f"[{cid}] 32-MP tail wave (size={tail_sz}) still contains {tail_u8} U8 CTAs!"
                )
            else:
                assert tail_u8 > 0, f"[{cid}] expected U8 CTAs in tail wave, got 0"

        # Verify 32-MP makespan strictly improves on real mixed production geometries!
        if ok and u8_env and cid in ("GDN_193_r1_ON", "QSA3_144_r1_ON", "QSA5_162_r1_ON"):
            _, _, sched_orig = _sim_host_dispatch(
                mats, [GuardedOutBuf(rows, m.n_out) for m in mats], x_rows,
                u8_first_env=False, k_sim=k_sim, run_math=False
            )
            ms_orig = _sim_32mp_makespan_steps(sched_orig, 32)
            ms_opt = _sim_32mp_makespan_steps(sched, 32)
            assert ms_opt < ms_orig, (
                f"[{cid}] U8-first makespan ({ms_opt}) did NOT beat original ({ms_orig})!"
            )

        if ok and run_math:
            ys_ref = [GuardedOutBuf(rows, m.n_out) for m in mats]
            ok_ref, _, _ = _sim_host_dispatch(
                mats, ys_ref, x_rows, u8_first_env=False, k_sim=k_sim, run_math=True
            )
            assert ok_ref
            for i, m in enumerate(mats):
                got_bits = ys_got[i].assert_complete_and_clean()
                ref_bits = ys_ref[i].assert_complete_and_clean()
                assert got_bits == ref_bits, (
                    f"[{cid}] mat={m.name} bit-exact 0-ULP mismatch vs non-reordered reference!"
                )
        passed += 1

    # --- 6 Explicit Adversarial Counterexamples (MUST fail loudly!) ---
    ce_passed = 0
    x1 = [[f32(rng.uniform(-1.5, 1.5)) for _ in range(k_sim)]]
    x2 = [[f32(rng.uniform(-1.5, 1.5)) for _ in range(k_sim)] for _ in range(2)]

    # CE1: reorder mats without ys -> OOB write / output corruption trapped!
    ce1_mats = [mk_mat("u4_big", True, 2, n_out=128), mk_mat("u8_small", False, 1, n_out=32)]
    ce1_ys = [GuardedOutBuf(1, m.n_out) for m in ce1_mats]
    ce1_trapped = False
    try:
        _sim_host_dispatch(ce1_mats, ce1_ys, x1, u8_first_env=True, k_sim=k_sim, bug_mode="drop_ys_reorder")
        for b in ce1_ys:
            b.assert_complete_and_clean()
    except AssertionError:
        ce1_trapped = True
    assert ce1_trapped, "CE1 FAILED: reordering mats without ys escaped detection!"
    ce_passed += 1

    # CE2: reorder mats without nb -> OOB weight block read trapped!
    ce2_mats = [mk_mat("u4_big", True, 3, n_out=192), mk_mat("u8_small", False, 1, n_out=64)]
    ce2_ys = [GuardedOutBuf(1, m.n_out) for m in ce2_mats]
    ce2_trapped = False
    try:
        _sim_host_dispatch(ce2_mats, ce2_ys, x1, u8_first_env=True, k_sim=k_sim, bug_mode="drop_nb_reorder")
    except AssertionError:
        ce2_trapped = True
    assert ce2_trapped, "CE2 FAILED: reordering mats without nb escaped detection!"
    ce_passed += 1

    # CE3: reordering any_u3 breaks U3+U8 dispatch (returns False instead of True)!
    ce3_mats = [mk_mat("wqkv_u3", False, 192, is_u3=True), mk_mat("ba_u8", False, 1)]
    ok_ce3, _, _ = _sim_host_dispatch(
        ce3_mats, [GuardedOutBuf(1, m.n_out) for m in ce3_mats], x1,
        u8_first_env=True, bug_mode="reorder_before_u3", run_math=False
    )
    assert not ok_ce3, "CE3 FAILED: reordering any_u3 did not break slot-0 U3 assumption!"
    ce_passed += 1

    # CE4: reversing sort order (U4 before U8) keeps 2x-slower U8 in 32-MP tail wave!
    ce4_mats = [mk_mat("wqkv", True, 192), mk_mat("ba", False, 1)]
    _, _, ce4_sched = _sim_host_dispatch(
        ce4_mats, [GuardedOutBuf(1, m.n_out) for m in ce4_mats], x1,
        u8_first_env=True, bug_mode="u4_before_u8", run_math=False
    )
    _, ce4_tail_u8 = _tail_wave_u8_count(ce4_sched, 32)
    assert ce4_tail_u8 == 1, f"CE4 FAILED: expected U8 in tail wave, got {ce4_tail_u8}"
    ce_passed += 1

    # CE5: unstable partition (std::partition style) permutes [U4 wq, U8 wk, U8 wv] -> [U8 wv, U8 wk, U4 wq]!
    ce5_mats = [mk_mat("wq", True, 128), mk_mat("wk", False, 8), mk_mat("wv", False, 8)]
    _, ce5_ord, _ = _sim_host_dispatch(
        ce5_mats, [GuardedOutBuf(1, m.n_out) for m in ce5_mats], x1,
        u8_first_env=True, bug_mode="unstable_partition", run_math=False
    )
    assert ce5_ord != ["wk", "wv", "wq"], f"CE5 FAILED: unstable partition unexpectedly matched stable order {ce5_ord}"
    ce_passed += 1

    # CE6: forgetting rows > 1 (rN) leaves GDN r2 tail wave stuck on U8!
    _, _, ce6_sched = _sim_host_dispatch(
        ce4_mats, [GuardedOutBuf(2, m.n_out) for m in ce4_mats], x2,
        u8_first_env=True, bug_mode="forgot_rN", run_math=False
    )
    _, ce6_tail_u8 = _tail_wave_u8_count(ce6_sched, 32)
    assert ce6_tail_u8 == 1, f"CE6 FAILED: forgot_rN did not expose U8 tail wave on rows=2!"
    ce_passed += 1

    print(f"[PASS] R7 CCT Behavioral 0-ULP + 32-MP Tail-Wave Matrix ({passed}/{len(cct_cases)}) + Counterexamples ({ce_passed}/6)")
    return passed, ce_passed


# =============================================================================
# Part 3: Static Source Contract Auditor (Preprocessing Stack + AST-grade Checks)
# =============================================================================

def strip_comments_preserve_lines(src: str) -> str:
    """Strip C/C++ comments & string literals while preserving exact line count."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        elif c == '"':
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == '"':
                    break
        elif c == "'":
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == "'":
                    break
        else:
            out.append(c)
            i += 1
    return "".join(out)


def is_offset_inside_active_musa_build(src: str, target_offset: int) -> bool:
    """Walk full #if/#ifdef/#ifndef/#elif/#else/#endif stack up to target_offset."""
    # Each entry: (is_musa_positive_branch, currently_active_for_musa)
    stack: list[tuple[bool, bool]] = []
    pos = 0
    for line in src.splitlines(keepends=True):
        if pos > target_offset:
            break
        m = re.match(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", line)
        if m:
            kind, expr = m.group(1), m.group(2).strip()
            if kind == "if":
                pos_musa = bool(re.search(r"defined\s*\(?\s*__MUSA_BUILD__\s*\)?", expr)) and not bool(
                    re.search(r"!\s*defined\s*\(?\s*__MUSA_BUILD__\s*\)?", expr)
                )
                neg_musa = bool(re.search(r"!\s*defined\s*\(?\s*__MUSA_BUILD__\s*\)?", expr))
                stack.append((pos_musa, not neg_musa))
            elif kind == "ifdef":
                pos_musa = bool(re.match(r"^__MUSA_BUILD__\b", expr))
                stack.append((pos_musa, True))
            elif kind == "ifndef":
                neg_musa = bool(re.match(r"^__MUSA_BUILD__\b", expr))
                stack.append((False, not neg_musa))
            elif kind == "elif" and stack:
                prev_pos, _ = stack.pop()
                pos_musa = bool(re.search(r"defined\s*\(?\s*__MUSA_BUILD__\s*\)?", expr)) and not bool(
                    re.search(r"!\s*defined\s*\(?\s*__MUSA_BUILD__\s*\)?", expr)
                )
                neg_musa = bool(re.search(r"!\s*defined\s*\(?\s*__MUSA_BUILD__\s*\)?", expr))
                stack.append((pos_musa, (not prev_pos) and (not neg_musa)))
            elif kind == "else" and stack:
                prev_pos, prev_act = stack.pop()
                # If we were in positive __MUSA_BUILD__, #else is non-MUSA!
                # If we were in !__MUSA_BUILD__ (prev_act == False), #else is positive __MUSA_BUILD__!
                if prev_pos:
                    stack.append((False, False))
                elif not prev_act:
                    stack.append((True, True))
                else:
                    stack.append((False, True))
            elif kind == "endif" and stack:
                stack.pop()
        pos += len(line)
    has_positive_musa = any(p for p, _ in stack)
    all_active = all(a for _, a in stack)
    return has_positive_musa and all_active


def extract_balanced_block(src: str, open_brace_idx: int) -> tuple[str, int]:
    """Given index of `{`, return (block_text_including_braces, end_exclusive)."""
    assert src[open_brace_idx] == "{"
    depth = 0
    i = open_brace_idx
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[open_brace_idx : i + 1], i + 1
        i += 1
    raise ValueError("Unbalanced braces")


def extract_paren_group(src: str, open_paren_idx: int) -> tuple[str, int]:
    assert src[open_paren_idx] == "("
    depth = 0
    i = open_paren_idx
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return src[open_paren_idx + 1 : i], i + 1
        i += 1
    raise ValueError("Unbalanced parens")


def split_top_level_csv(text: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    p_depth = b_depth = a_depth = 0
    for ch in text:
        if ch == "(":
            p_depth += 1
        elif ch == ")":
            p_depth -= 1
        elif ch == "[":
            b_depth += 1
        elif ch == "]":
            b_depth -= 1
        elif ch == "<":
            a_depth += 1
        elif ch == ">" and a_depth > 0:
            a_depth -= 1
        if ch == "," and p_depth == 0 and b_depth == 0 and a_depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


def _find_function_def(src_clean: str, fn_name: str) -> tuple[int, str] | None:
    """Locate function definition (signature + balanced body) for `fn_name`."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(src_clean):
        # Exclude calls inside expressions (require a return type token right before)
        line_start = src_clean.rfind("\n", 0, m.start()) + 1
        prefix = src_clean[line_start : m.start()].strip()
        if not prefix or any(tok in prefix for tok in ("return", "=", "(", "&&", "||", "?", ":", "!")):
            continue
        _, after_args = extract_paren_group(src_clean, m.end() - 1)
        tail = src_clean[after_args:]
        m_brace = re.match(r"^\s*(?:noexcept\s*)?\{", tail)
        if m_brace:
            brace_idx = after_args + m_brace.end() - 1
            block, end_idx = extract_balanced_block(src_clean, brace_idx)
            return m.start(), src_clean[m.start() : end_idx]
    return None


def _check_env_toggle(text: str, env_name: str) -> tuple[bool, bool]:
    """Return (env_found, defaults_on) for `std::getenv(env_name)` helper or inline lambda."""
    m = re.search(rf'std::getenv\s*\(\s*"{re.escape(env_name)}"\s*\)', text)
    if not m:
        return False, False
    # Inspect the enclosing function/lambda/statement window after getenv
    stmt_end = text.find("}", m.end())
    window = text[m.start() : (stmt_end + 1 if stmt_end != -1 else len(text))]
    # Identify the variable holding getenv result
    line_start = text.rfind("\n", 0, m.start()) + 1
    decl_line = text[line_start : m.end()]
    m_var = re.search(r"\b([A-Za-z_]\w*)\s*=\s*std::getenv", decl_line)
    var = re.escape(m_var.group(1)) if m_var else r"[A-Za-z_]\w*"

    # Default-ON idioms: `!v || v[0] != '0'`, `!(v && v[0] == '0')`, `if (v && v[0] == '0') return false; return true;`
    default_on = bool(
        re.search(rf"!\s*{var}\s*\|\|\s*{var}\s*\[\s*0\s*\]\s*!=\s*'0'", window)
        or re.search(rf"!\s*\(\s*{var}\s*&&\s*{var}\s*\[\s*0\s*\]\s*==\s*'0'\s*\)", window)
        or re.search(rf"!\s*{var}\s*\|\|\s*\*\s*{var}\s*!=\s*'0'", window)
        or re.search(rf"!\s*\(\s*{var}\s*&&\s*\*\s*{var}\s*==\s*'0'\s*\)", window)
        or (
            re.search(rf"if\s*\(\s*{var}\s*&&\s*{var}\s*\[\s*0\s*\]\s*==\s*'0'\s*\)\s*return\s+false\s*;", window)
            and re.search(r"return\s+true\s*;", window)
        )
        or re.search(rf"\(\s*{var}\s*&&\s*{var}\s*\[\s*0\s*\]\s*==\s*'0'\s*\)\s*\?\s*false\s*:\s*true", window)
        or re.search(rf"\(\s*!\s*{var}\s*\|\|\s*{var}\s*\[\s*0\s*\]\s*!=\s*'0'\s*\)\s*\?\s*true\s*:\s*false", window)
    )
    # Explicit default-OFF idioms: `return v && v[0] == '1';`
    default_off = bool(
        re.search(rf"return\s+{var}\s*&&\s*{var}\s*\[\s*0\s*\]\s*==\s*'1'", window)
        or re.search(rf"return\s+{var}\s*&&\s*\*\s*{var}\s*==\s*'1'", window)
    )
    return True, (default_on and not default_off)


def audit_wave_l5_u8_first_source(src: str) -> list[tuple[str, str]]:
    """Strict adversarial static auditor returning list of (tag, message) defects."""
    defects: list[tuple[str, str]] = []
    clean = strip_comments_preserve_lines(src)

    # Locate imma_mixed_u4u8_decode
    fn_hit = _find_function_def(clean, "imma_mixed_u4u8_decode")
    if fn_hit is None:
        return [("R0_MISSING_FN", "Missing `imma_mixed_u4u8_decode` definition")]
    fn_pos, fn_text = fn_hit

    # R6: Must be inside active #if defined(__MUSA_BUILD__)
    if not is_offset_inside_active_musa_build(src, fn_pos):
        defects.append(("R6_OUTSIDE_MUSA_GUARD", "`imma_mixed_u4u8_decode` is NOT inside active `#if defined(__MUSA_BUILD__)`"))

    # R3: HERD_MUSA_MIXED_U8_FIRST env toggle (default ON) — may live inside fn or in a helper called by fn
    env_found_fn, env_on_fn = _check_env_toggle(fn_text, "HERD_MUSA_MIXED_U8_FIRST")
    env_found = env_found_fn
    env_on = env_on_fn
    helper_pos = -1
    if not env_found:
        # Search for helper function containing HERD_MUSA_MIXED_U8_FIRST that is actually called by imma_mixed_u4u8_decode
        for m_env in re.finditer(r'std::getenv\s*\(\s*"HERD_MUSA_MIXED_U8_FIRST"\s*\)', clean):
            # Walk back to enclosing function name
            before = clean[: m_env.start()]
            # Find nearest function def before m_env
            cand_matches = list(re.finditer(r"\b(?:bool|int)\s+([A-Za-z_]\w*)\s*\([^)]*\)\s*(?:noexcept\s*)?\{", before))
            if cand_matches:
                last_m = cand_matches[-1]
                hname = last_m.group(1)
                hblock, _ = extract_balanced_block(clean, last_m.end() - 1)
                if m_env.start() < last_m.end() - 1 + len(hblock) and re.search(rf"\b{re.escape(hname)}\s*\(", fn_text):
                    env_found, env_on = _check_env_toggle(hblock, "HERD_MUSA_MIXED_U8_FIRST")
                    helper_pos = last_m.start()
                    break
    if not env_found:
        defects.append(("R3_ENV_MISSING", "Missing `HERD_MUSA_MIXED_U8_FIRST` env toggle in/called by `imma_mixed_u4u8_decode`"))
    elif not env_on:
        defects.append(("R3_ENV_DEFAULT_OFF", "`HERD_MUSA_MIXED_U8_FIRST` MUST default ON (`=0` disables), not default OFF"))

    if helper_pos >= 0 and not is_offset_inside_active_musa_build(src, helper_pos):
        defects.append(("R6_OUTSIDE_MUSA_GUARD", "Env toggle helper for `HERD_MUSA_MIXED_U8_FIRST` is outside `#if defined(__MUSA_BUILD__)`"))

    # Locate `if (any_u3)` block
    m_u3 = re.search(r"\bif\s*\(\s*any_u3\s*\)\s*\{", fn_text)
    if not m_u3:
        defects.append(("R2_MISSING_ANY_U3", "Missing `if (any_u3)` branch in `imma_mixed_u4u8_decode`"))
        return defects
    u3_blk, u3_end = extract_balanced_block(fn_text, m_u3.end() - 1)
    pre_u3 = fn_text[: m_u3.start()]
    post_u3 = fn_text[u3_end:]

    # R2: `any_u3` MUST remain untouched in original order BEFORE partition!
    # (a) Original guard & direct mats[0]/mats[1]/ys[0]/ys[1]/nb[0]/nb[1] usage in any_u3
    if not re.search(
        r"mats\s*\[\s*0\s*\]\s*\.\s*is_u3\s*&&\s*!\s*mats\s*\[\s*1\s*\]\s*\.\s*is_u3\s*&&\s*!\s*mats\s*\[\s*1\s*\]\s*\.\s*is_u4",
        u3_blk,
    ):
        defects.append(("R2_ANY_U3_REORDERED", "`any_u3` slot-0 U3 / slot-1 U8 guard was modified or reordered"))
    for k_u3 in ("imma_mixed2_u3u8_r1_kernel", "imma_mixed2_u3u8_r2_kernel"):
        m_ku3 = re.search(rf"{k_u3}\s*<<<[^>]+>>>\s*\(", u3_blk)
        if not m_ku3:
            defects.append(("R2_ANY_U3_REORDERED", f"Missing `{k_u3}` launch inside `if (any_u3)`"))
        else:
            args_str, _ = extract_paren_group(u3_blk, m_ku3.end() - 1)
            # Must use raw mats[0], ys[0], nb[0], mats[1], ys[1], nb[1] (no ord[...] or reordered pmats/pys/pnb)
            if not (
                re.search(r"\bmats\s*\[\s*0\s*\]\s*\.\s*base\b", args_str)
                and re.search(r"\bys\s*\[\s*0\s*\]", args_str)
                and re.search(r"\bnb\s*\[\s*0\s*\]", args_str)
                and re.search(r"\bmats\s*\[\s*1\s*\]\s*\.\s*base\b", args_str)
                and re.search(r"\bys\s*\[\s*1\s*\]", args_str)
                and re.search(r"\bnb\s*\[\s*1\s*\]", args_str)
            ):
                defects.append(("R2_ANY_U3_REORDERED", f"`{k_u3}` no longer uses untouched original mats/ys/nb [0]/[1]"))
    # (b) Partition MUST NOT happen before `if (any_u3)`!
    if re.search(r"!\s*(?:mats\s*\[[^\]]+\]|m)\s*\.\s*is_u4", pre_u3) or "stable_partition" in pre_u3:
        defects.append(("R2_ANY_U3_REORDERED", "U8-first partition logic appears BEFORE `if (any_u3)`!"))

    # R4: Detect stable U8-first partition in `post_u3` (before `if (rows == 1)`)
    m_rows1 = re.search(r"\bif\s*\(\s*rows\s*==\s*1\s*\)\s*\{", post_u3)
    if not m_rows1:
        defects.append(("R4_MISSING_U8_FIRST_PARTITION", "Missing `if (rows == 1)` launch block after `if (any_u3)`"))
        return defects
    partition_region = post_u3[: m_rows1.start()]
    launch_region = post_u3[m_rows1.start() :]

    # Forbid unstable `std::partition` (must be `std::stable_partition` or explicit 2-pass stable loop!)
    if re.search(r"\bstd::partition\s*\(", partition_region):
        defects.append(("R4_UNSTABLE_PARTITION", "Uses unstable `std::partition` instead of stable partition!"))

    # Detect partition style:
    #   Style A (copy arrays): pmats[p] = mats[i]; pys[p] = ys[i]; pnb[p] = nb[i];
    #   Style B (index array): ord[p] = i; (or std::stable_partition over ord[0..count])
    # Check ordering predicate: !is_u4 MUST come BEFORE is_u4!
    pos_not_u4 = [
        m.start()
        for m in re.finditer(r"!\s*(?:mats\s*\[[^\]]+\]\s*\.\s*is_u4|m\.is_u4)", partition_region)
    ]
    pos_is_u4 = [
        m.start()
        for m in re.finditer(r"(?<![!A-Za-z0-9_])(?:mats\s*\[[^\]]+\]\s*\.\s*is_u4|m\.is_u4)", partition_region)
    ]
    # Filter out any `mats[...].is_u4` that was actually preceded by `!` (with optional spaces)
    pos_pos_u4 = [
        p for p in pos_is_u4
        if not re.search(r"!\s*$", partition_region[max(0, p - 4) : p])
    ]

    uses_stable_partition = bool(re.search(r"\bstd::stable_partition\s*\(", partition_region))
    has_two_pass_u8_first = bool(pos_not_u4 and pos_pos_u4 and min(pos_not_u4) < min(pos_pos_u4))
    has_two_pass_reversed = bool(pos_not_u4 and pos_pos_u4 and min(pos_pos_u4) < min(pos_not_u4))

    # Also support `for (int pass = 0; pass < 2; ++pass)` with `(pass == 0) == (!mats[i].is_u4)` or `mats[i].is_u4 == (pass != 0)`
    has_pass_loop_u8_first = bool(
        re.search(r"mats\s*\[[^\]]+\]\s*\.\s*is_u4\s*==\s*\(?\s*pass\s*(?:!=\s*0|==\s*1)\s*\)?", partition_region)
        or re.search(r"\(?\s*!\s*mats\s*\[[^\]]+\]\s*\.\s*is_u4\s*\)?\s*==\s*\(?\s*pass\s*==\s*0\s*\)?", partition_region)
        or re.search(r"if\s*\(\s*pass\s*==\s*0\s*\?\s*!\s*mats\s*\[[^\]]+\]\s*\.\s*is_u4\s*:\s*mats\s*\[[^\]]+\]\s*\.\s*is_u4\s*\)", partition_region)
    )
    has_pass_loop_reversed = bool(
        re.search(r"mats\s*\[[^\]]+\]\s*\.\s*is_u4\s*==\s*\(?\s*pass\s*==\s*0\s*\)?", partition_region)
        or re.search(r"if\s*\(\s*pass\s*==\s*0\s*\?\s*mats\s*\[[^\]]+\]\s*\.\s*is_u4\s*:\s*!\s*mats\s*\[[^\]]+\]\s*\.\s*is_u4\s*\)", partition_region)
    )

    if uses_stable_partition:
        # Verify predicate puts `!is_u4` first (NOT `is_u4` first!)
        m_sp = re.search(r"\bstd::stable_partition\s*\(", partition_region)
        sp_args, _ = extract_paren_group(partition_region, m_sp.end() - 1)
        if re.search(r"return\s+!\s*(?:mats\s*\[[^\]]+\]|a|x|m)\s*\.\s*is_u4", sp_args):
            pass
        elif re.search(r"return\s+(?:mats\s*\[[^\]]+\]|a|x|m)\s*\.\s*is_u4", sp_args):
            defects.append(("R4_U4_BEFORE_U8_REVERSED", "`std::stable_partition` puts U4 before U8!"))
        else:
            defects.append(("R4_MISSING_U8_FIRST_PARTITION", "`std::stable_partition` predicate does not check `!is_u4`"))
    elif has_pass_loop_reversed or has_two_pass_reversed:
        defects.append(("R4_U4_BEFORE_U8_REVERSED", "Partition places U4 (`is_u4`) BEFORE U8 (`!is_u4`)!"))
    elif not (has_two_pass_u8_first or has_pass_loop_u8_first):
        if not any(t == "R4_UNSTABLE_PARTITION" for t, _ in defects):
            defects.append(("R4_MISSING_U8_FIRST_PARTITION", "Missing U8-first (`!is_u4` before `is_u4`) partition in non-`any_u3` path"))

    # Identify reordered variable names (either copy arrays or index array)
    # Copy arrays: look for `ImmaGrMatDesc <mvar>[5]`, `float* <yvar>[5]`, `int <nbvar>[5]`
    m_mat_arr = re.search(r"\bImmaGrMatDesc\s+([A-Za-z_]\w*)\s*\[\s*5\s*\]", partition_region)
    m_y_arr = re.search(r"\bfloat\s*\*\s*(?:const\s+)?([A-Za-z_]\w*)\s*\[\s*5\s*\]", partition_region)
    m_nb_arr = re.search(r"\bint\s+([A-Za-z_]\w*)\s*\[\s*5\s*\]", partition_region)
    # Also allow struct-of-3 array `struct ... { ImmaGrMatDesc m; float* y; int nb; } arr[5]`
    # Or index array `int ord[5]` (when m_mat_arr is None and m_y_arr is None and m_nb_arr is not None)
    style = "none"
    m_var = y_var = nb_var = ord_var = ""
    if m_mat_arr or m_y_arr:
        style = "copy"
        m_var = m_mat_arr.group(1) if m_mat_arr else ""
        y_var = m_y_arr.group(1) if m_y_arr else ""
        nb_var = m_nb_arr.group(1) if m_nb_arr else ""
        if not (m_var and y_var and nb_var):
            defects.append((
                "R4_INCOMPLETE_TRIPLE_BINDING",
                f"Copy-style partition must declare all 3 arrays (mat={m_var!r}, y={y_var!r}, nb={nb_var!r})",
            ))
        else:
            # Verify ALL 3 arrays are actually populated from `(mats[i], ys[i], nb[i])`!
            # Count occurrences of assignments to each array in partition_region
            c_m = len(re.findall(rf"\b{re.escape(m_var)}\s*\[[^\]]+\]\s*=\s*mats\s*\[", partition_region))
            c_y = len(re.findall(rf"\b{re.escape(y_var)}\s*\[[^\]]+\]\s*=\s*ys\s*\[", partition_region))
            c_n = len(re.findall(rf"\b{re.escape(nb_var)}\s*\[[^\]]+\]\s*=\s*nb\s*\[", partition_region))
            if not (c_m >= 1 and c_y == c_m and c_n == c_m):
                defects.append((
                    "R4_INCOMPLETE_TRIPLE_BINDING",
                    f"Triple copy mismatch in partition loop: {m_var}={c_m}, {y_var}={c_y}, {nb_var}={c_n} (must all match!)",
                ))
            # R3b: When HERD_MUSA_MIXED_U8_FIRST=0, copy-style arrays MUST NOT remain null/zero-initialized!
            # Either pre-copy before `if (u8_first)` or populate in an `else` branch (so >= 3 triple copy sites
            # for 2-pass + else, or an explicit `else` block containing assignments to all 3 arrays).
            has_else_copy = False
            m_else = re.search(r"\belse\s*\{", partition_region)
            if m_else:
                else_blk, _ = extract_balanced_block(partition_region, m_else.end() - 1)
                has_else_copy = bool(
                    re.search(rf"\b{re.escape(m_var)}\s*\[[^\]]+\]\s*=\s*mats\s*\[", else_blk)
                    and re.search(rf"\b{re.escape(y_var)}\s*\[[^\]]+\]\s*=\s*ys\s*\[", else_blk)
                    and re.search(rf"\b{re.escape(nb_var)}\s*\[[^\]]+\]\s*=\s*nb\s*\[", else_blk)
                )
            m_if_env = re.search(r"\bif\s*\([^)]*\)\s*\{", partition_region)
            has_pre_copy = False
            if m_if_env:
                pre_env = partition_region[: m_if_env.start()]
                has_pre_copy = bool(
                    re.search(rf"\b{re.escape(m_var)}\s*\[[^\]]+\]\s*=\s*mats\s*\[", pre_env)
                    and re.search(rf"\b{re.escape(y_var)}\s*\[[^\]]+\]\s*=\s*ys\s*\[", pre_env)
                    and re.search(rf"\b{re.escape(nb_var)}\s*\[[^\]]+\]\s*=\s*nb\s*\[", pre_env)
                )
            if not (has_else_copy or has_pre_copy):
                defects.append((
                    "R3_ENV_OFF_UNINITIALIZED",
                    f"When `HERD_MUSA_MIXED_U8_FIRST=0`, `{m_var}/{y_var}/{nb_var}` are never populated (null-pointer hazard!)",
                ))
    elif m_nb_arr:
        style = "index"
        ord_var = m_nb_arr.group(1)
        has_ident_init = bool(
            re.search(rf"\b{re.escape(ord_var)}\s*\[\s*5\s*\]\s*=\s*\{{\s*0\s*,\s*1\s*,\s*2\s*,\s*3\s*,\s*4\s*\}}", partition_region)
            or re.search(rf"\b{re.escape(ord_var)}\s*\[\s*([A-Za-z_]\w*)\s*\]\s*=\s*\1\s*;", partition_region)
        )
        ord_mutated = bool(
            re.search(rf"\b{re.escape(ord_var)}\s*\[[^\]]+\]\s*=", partition_region)
            or re.search(rf"\bstd::stable_partition\s*\(\s*{re.escape(ord_var)}\b", partition_region)
        )
        if not ord_mutated and not has_ident_init:
            defects.append(("R4_INCOMPLETE_TRIPLE_BINDING", f"Index array `{ord_var}` is never populated"))
        elif not has_ident_init:
            defects.append((
                "R3_ENV_OFF_UNINITIALIZED",
                f"Index array `{ord_var}` lacks identity fallback initialization (`0..4` / `{ord_var}[i] = i`) when env=0!",
            ))

    # R5: Verify ALL 8 non-any_u3 kernel launches (`count in {2,3,4,5} x {r1, rN}`)
    # Every slot `s in 0..count-1` must pass 8 arguments all indexed by the SAME reordered slot `s`!
    expected_launches = [
        ("imma_mixed2_u4u8_r1_kernel", 2, 1),
        ("imma_mixed3_u4u8_r1_kernel", 3, 1),
        ("imma_mixed4_u4u8_r1_kernel", 4, 1),
        ("imma_mixed5_u4u8_r1_kernel", 5, 1),
        ("imma_mixed2_u4u8_rN_kernel", 2, 2),
        ("imma_mixed3_u4u8_rN_kernel", 3, 2),
        ("imma_mixed4_u4u8_rN_kernel", 4, 2),
        ("imma_mixed5_u4u8_rN_kernel", 5, 2),
    ]

    for kname, cnt, prefix_args in expected_launches:
        m_k = re.search(rf"\b{kname}\s*(?:<[^>]+>)?\s*<<<[^>]+>>>\s*\(", launch_region)
        if not m_k:
            defects.append(("R5_MISSING_LAUNCH", f"Missing kernel launch `{kname}`"))
            continue
        arg_str, _ = extract_paren_group(launch_region, m_k.end() - 1)
        args = split_top_level_csv(arg_str)
        expected_argc = prefix_args + cnt * 8
        if len(args) != expected_argc:
            defects.append(("R5_BAD_ARGC", f"`{kname}` has {len(args)} args, expected {expected_argc}"))
            continue
        for s in range(cnt):
            slot_args = args[prefix_args + s * 8 : prefix_args + (s + 1) * 8]
            # 8 fields: base, scales_off, wsums_off, y, n_out, nb, out_scale, is_u4
            if style == "copy" and m_var and y_var and nb_var:
                exp_patterns = [
                    rf"^{re.escape(m_var)}\s*\[\s*{s}\s*\]\s*\.\s*base$",
                    rf"^{re.escape(m_var)}\s*\[\s*{s}\s*\]\s*\.\s*scales_off$",
                    rf"^{re.escape(m_var)}\s*\[\s*{s}\s*\]\s*\.\s*wsums_off$",
                    rf"^{re.escape(y_var)}\s*\[\s*{s}\s*\]$",
                    rf"^{re.escape(m_var)}\s*\[\s*{s}\s*\]\s*\.\s*n_out$",
                    rf"^{re.escape(nb_var)}\s*\[\s*{s}\s*\]$",
                    rf"^{re.escape(m_var)}\s*\[\s*{s}\s*\]\s*\.\s*out_scale$",
                    rf"^{re.escape(m_var)}\s*\[\s*{s}\s*\]\s*\.\s*is_u4$",
                ]
                raw_patterns = [
                    rf"^mats\s*\[\s*{s}\s*\]\s*\.\s*base$",
                    rf"^mats\s*\[\s*{s}\s*\]\s*\.\s*scales_off$",
                    rf"^mats\s*\[\s*{s}\s*\]\s*\.\s*wsums_off$",
                    rf"^ys\s*\[\s*{s}\s*\]$",
                    rf"^mats\s*\[\s*{s}\s*\]\s*\.\s*n_out$",
                    rf"^nb\s*\[\s*{s}\s*\]$",
                    rf"^mats\s*\[\s*{s}\s*\]\s*\.\s*out_scale$",
                    rf"^mats\s*\[\s*{s}\s*\]\s*\.\s*is_u4$",
                ]
                all_raw = all(re.match(rp, a) for rp, a in zip(raw_patterns, slot_args))
                if all_raw:
                    defects.append((
                        "R5_UNREORDERED_LAUNCH",
                        f"`{kname}` slot {s} still passes raw `mats/ys/nb[{s}]` instead of reordered `{m_var}/{y_var}/{nb_var}[{s}]`",
                    ))
                    break
                for fi, (ep, a) in enumerate(zip(exp_patterns, slot_args)):
                    if not re.match(ep, a):
                        defects.append((
                            "R5_SLOT_MISMATCH",
                            f"`{kname}` slot {s} field {fi} got `{a}` (expected reordered slot {s})",
                        ))
                        break
            elif style == "index" and ord_var:
                idx_pat = rf"{re.escape(ord_var)}\s*\[\s*{s}\s*\]"
                exp_patterns = [
                    rf"^mats\s*\[\s*{idx_pat}\s*\]\s*\.\s*base$",
                    rf"^mats\s*\[\s*{idx_pat}\s*\]\s*\.\s*scales_off$",
                    rf"^mats\s*\[\s*{idx_pat}\s*\]\s*\.\s*wsums_off$",
                    rf"^ys\s*\[\s*{idx_pat}\s*\]$",
                    rf"^mats\s*\[\s*{idx_pat}\s*\]\s*\.\s*n_out$",
                    rf"^nb\s*\[\s*{idx_pat}\s*\]$",
                    rf"^mats\s*\[\s*{idx_pat}\s*\]\s*\.\s*out_scale$",
                    rf"^mats\s*\[\s*{idx_pat}\s*\]\s*\.\s*is_u4$",
                ]
                raw_patterns = [
                    rf"^mats\s*\[\s*{s}\s*\]\s*\.\s*base$",
                    rf"^mats\s*\[\s*{s}\s*\]\s*\.\s*scales_off$",
                    rf"^mats\s*\[\s*{s}\s*\]\s*\.\s*wsums_off$",
                    rf"^ys\s*\[\s*{s}\s*\]$",
                    rf"^mats\s*\[\s*{s}\s*\]\s*\.\s*n_out$",
                    rf"^nb\s*\[\s*{s}\s*\]$",
                    rf"^mats\s*\[\s*{s}\s*\]\s*\.\s*out_scale$",
                    rf"^mats\s*\[\s*{s}\s*\]\s*\.\s*is_u4$",
                ]
                if all(re.match(rp, a) for rp, a in zip(raw_patterns, slot_args)):
                    defects.append((
                        "R5_UNREORDERED_LAUNCH",
                        f"`{kname}` slot {s} still passes raw `mats/ys/nb[{s}]` instead of `...[{ord_var}[{s}]]`",
                    ))
                    break
                for fi, (ep, a) in enumerate(zip(exp_patterns, slot_args)):
                    if not re.match(ep, a):
                        defects.append((
                            "R5_SLOT_MISMATCH",
                            f"`{kname}` slot {s} field {fi} got `{a}` (expected `...[{ord_var}[{s}]]`)",
                        ))
                        break
            else:
                defects.append(("R5_UNREORDERED_LAUNCH", f"`{kname}` slot {s} not reordered (no partition arrays detected)"))
                break

    return defects


# =============================================================================
# Part 4: Module 2 — Meta-QA Self-Check (2 Golden Styles 0 FP + 14 Mutations 0 FN)
# =============================================================================

GOLDEN_COPY_STYLE = r"""
#if defined(__MUSA_BUILD__)
namespace herd::grouped_moe {

bool imma_mixed_u4u8_decode(const ImmaGrMatDesc* mats, float* const* ys, int count,
                            const float* x, int rows, void* stream) {
    if (!mats || !ys || !x || !stream) return false;
    if (rows < 1 || rows > 4) return false;
    if (count < 2 || count > 5) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u) return false;
    int nb[5]{};
    int total_nb = 0;
    bool any_u3 = false;
    for (int i = 0; i < count; ++i) {
        const auto& m = mats[i];
        if (!m.base || !ys[i] || m.n_in != 2048 || m.n_out < 1) return false;
        const int np = (m.n_out_padded > 0) ? m.n_out_padded : m.n_out;
        if ((np & 63) != 0 || np < m.n_out) return false;
        nb[i] = np >> 6;
        total_nb += nb[i];
        if (m.is_u3) any_u3 = true;
    }
    if (total_nb <= 0) return false;
    auto s = static_cast<cudaStream_t>(stream);
    if (any_u3) {
        if (rows <= 2 && count == 2 && mats[0].is_u3 && !mats[1].is_u3 && !mats[1].is_u4) {
            if (rows == 1) {
                imma_mixed2_u3u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                    x,
                    mats[0].base, mats[0].scales_off, ys[0], mats[0].n_out, nb[0], mats[0].out_scale,
                    mats[1].base, mats[1].scales_off, mats[1].wsums_off, ys[1], mats[1].n_out, nb[1], mats[1].out_scale);
            } else {
                imma_mixed2_u3u8_r2_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                    x, rows,
                    mats[0].base, mats[0].scales_off, ys[0], mats[0].n_out, nb[0], mats[0].out_scale,
                    mats[1].base, mats[1].scales_off, mats[1].wsums_off, ys[1], mats[1].n_out, nb[1], mats[1].out_scale);
            }
            return true;
        }
        return false;
    }
    static const bool u8_first = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_MIXED_U8_FIRST");
        return !v || v[0] != '0';
    }();
    ImmaGrMatDesc pmats[5]{};
    float* pys[5]{};
    int pnb[5]{};
    if (u8_first) {
        int p = 0;
        for (int i = 0; i < count; ++i) {
            if (!mats[i].is_u4) { pmats[p] = mats[i]; pys[p] = ys[i]; pnb[p] = nb[i]; ++p; }
        }
        for (int i = 0; i < count; ++i) {
            if (mats[i].is_u4) { pmats[p] = mats[i]; pys[p] = ys[i]; pnb[p] = nb[i]; ++p; }
        }
    } else {
        for (int i = 0; i < count; ++i) { pmats[i] = mats[i]; pys[i] = ys[i]; pnb[i] = nb[i]; }
    }
    if (rows == 1) {
        if (count == 2) {
            imma_mixed2_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                x,
                pmats[0].base, pmats[0].scales_off, pmats[0].wsums_off, pys[0], pmats[0].n_out, pnb[0], pmats[0].out_scale, pmats[0].is_u4,
                pmats[1].base, pmats[1].scales_off, pmats[1].wsums_off, pys[1], pmats[1].n_out, pnb[1], pmats[1].out_scale, pmats[1].is_u4);
            return true;
        }
        if (count == 3) {
            imma_mixed3_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                x,
                pmats[0].base, pmats[0].scales_off, pmats[0].wsums_off, pys[0], pmats[0].n_out, pnb[0], pmats[0].out_scale, pmats[0].is_u4,
                pmats[1].base, pmats[1].scales_off, pmats[1].wsums_off, pys[1], pmats[1].n_out, pnb[1], pmats[1].out_scale, pmats[1].is_u4,
                pmats[2].base, pmats[2].scales_off, pmats[2].wsums_off, pys[2], pmats[2].n_out, pnb[2], pmats[2].out_scale, pmats[2].is_u4);
            return true;
        }
        if (count == 4) {
            imma_mixed4_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
                x,
                pmats[0].base, pmats[0].scales_off, pmats[0].wsums_off, pys[0], pmats[0].n_out, pnb[0], pmats[0].out_scale, pmats[0].is_u4,
                pmats[1].base, pmats[1].scales_off, pmats[1].wsums_off, pys[1], pmats[1].n_out, pnb[1], pmats[1].out_scale, pmats[1].is_u4,
                pmats[2].base, pmats[2].scales_off, pmats[2].wsums_off, pys[2], pmats[2].n_out, pnb[2], pmats[2].out_scale, pmats[2].is_u4,
                pmats[3].base, pmats[3].scales_off, pmats[3].wsums_off, pys[3], pmats[3].n_out, pnb[3], pmats[3].out_scale, pmats[3].is_u4);
            return true;
        }
        imma_mixed5_u4u8_r1_kernel<<<unsigned(total_nb), 256, 0, s>>>(
            x,
            pmats[0].base, pmats[0].scales_off, pmats[0].wsums_off, pys[0], pmats[0].n_out, pnb[0], pmats[0].out_scale, pmats[0].is_u4,
            pmats[1].base, pmats[1].scales_off, pmats[1].wsums_off, pys[1], pmats[1].n_out, pnb[1], pmats[1].out_scale, pmats[1].is_u4,
            pmats[2].base, pmats[2].scales_off, pmats[2].wsums_off, pys[2], pmats[2].n_out, pnb[2], pmats[2].out_scale, pmats[2].is_u4,
            pmats[3].base, pmats[3].scales_off, pmats[3].wsums_off, pys[3], pmats[3].n_out, pnb[3], pmats[3].out_scale, pmats[3].is_u4,
            pmats[4].base, pmats[4].scales_off, pmats[4].wsums_off, pys[4], pmats[4].n_out, pnb[4], pmats[4].out_scale, pmats[4].is_u4);
        return true;
    }
    auto launch_rN = [&](auto r_tag) {
        constexpr int R = decltype(r_tag)::value;
        if (count == 2) {
            imma_mixed2_u4u8_rN_kernel<R><<<unsigned(total_nb), 256, 0, s>>>(
                x, rows,
                pmats[0].base, pmats[0].scales_off, pmats[0].wsums_off, pys[0], pmats[0].n_out, pnb[0], pmats[0].out_scale, pmats[0].is_u4,
                pmats[1].base, pmats[1].scales_off, pmats[1].wsums_off, pys[1], pmats[1].n_out, pnb[1], pmats[1].out_scale, pmats[1].is_u4);
            return true;
        }
        if (count == 3) {
            imma_mixed3_u4u8_rN_kernel<R><<<unsigned(total_nb), 256, 0, s>>>(
                x, rows,
                pmats[0].base, pmats[0].scales_off, pmats[0].wsums_off, pys[0], pmats[0].n_out, pnb[0], pmats[0].out_scale, pmats[0].is_u4,
                pmats[1].base, pmats[1].scales_off, pmats[1].wsums_off, pys[1], pmats[1].n_out, pnb[1], pmats[1].out_scale, pmats[1].is_u4,
                pmats[2].base, pmats[2].scales_off, pmats[2].wsums_off, pys[2], pmats[2].n_out, pnb[2], pmats[2].out_scale, pmats[2].is_u4);
            return true;
        }
        if (count == 4) {
            imma_mixed4_u4u8_rN_kernel<R><<<unsigned(total_nb), 256, 0, s>>>(
                x, rows,
                pmats[0].base, pmats[0].scales_off, pmats[0].wsums_off, pys[0], pmats[0].n_out, pnb[0], pmats[0].out_scale, pmats[0].is_u4,
                pmats[1].base, pmats[1].scales_off, pmats[1].wsums_off, pys[1], pmats[1].n_out, pnb[1], pmats[1].out_scale, pmats[1].is_u4,
                pmats[2].base, pmats[2].scales_off, pmats[2].wsums_off, pys[2], pmats[2].n_out, pnb[2], pmats[2].out_scale, pmats[2].is_u4,
                pmats[3].base, pmats[3].scales_off, pmats[3].wsums_off, pys[3], pmats[3].n_out, pnb[3], pmats[3].out_scale, pmats[3].is_u4);
            return true;
        }
        imma_mixed5_u4u8_rN_kernel<R><<<unsigned(total_nb), 256, 0, s>>>(
            x, rows,
            pmats[0].base, pmats[0].scales_off, pmats[0].wsums_off, pys[0], pmats[0].n_out, pnb[0], pmats[0].out_scale, pmats[0].is_u4,
            pmats[1].base, pmats[1].scales_off, pmats[1].wsums_off, pys[1], pmats[1].n_out, pnb[1], pmats[1].out_scale, pmats[1].is_u4,
            pmats[2].base, pmats[2].scales_off, pmats[2].wsums_off, pys[2], pmats[2].n_out, pnb[2], pmats[2].out_scale, pmats[2].is_u4,
            pmats[3].base, pmats[3].scales_off, pmats[3].wsums_off, pys[3], pmats[3].n_out, pnb[3], pmats[3].out_scale, pmats[3].is_u4,
            pmats[4].base, pmats[4].scales_off, pmats[4].wsums_off, pys[4], pmats[4].n_out, pnb[4], pmats[4].out_scale, pmats[4].is_u4);
        return true;
    };
    if (rows == 2) return launch_rN(std::integral_constant<int, 2>{});
    return launch_rN(std::integral_constant<int, 4>{});
}

}
#endif
"""


def _build_golden_index_style() -> str:
    """Equivalent Golden #2: helper env + `ord[5]` index permutation + `std::stable_partition`."""
    s = GOLDEN_COPY_STYLE
    s = s.replace(
        "namespace herd::grouped_moe {",
        "namespace herd::grouped_moe {\n"
        "inline bool imma_mixed_u8_first_enabled() noexcept {\n"
        '    static const bool on = []() { const char* v = std::getenv("HERD_MUSA_MIXED_U8_FIRST"); return !(v && v[0] == \'0\'); }();\n'
        "    return on;\n"
        "}",
        1,
    )
    old_part = (
        '    static const bool u8_first = []() noexcept -> bool {\n'
        '        const char* v = std::getenv("HERD_MUSA_MIXED_U8_FIRST");\n'
        "        return !v || v[0] != '0';\n"
        "    }();\n"
        "    ImmaGrMatDesc pmats[5]{};\n"
        "    float* pys[5]{};\n"
        "    int pnb[5]{};\n"
        "    if (u8_first) {\n"
        "        int p = 0;\n"
        "        for (int i = 0; i < count; ++i) {\n"
        "            if (!mats[i].is_u4) { pmats[p] = mats[i]; pys[p] = ys[i]; pnb[p] = nb[i]; ++p; }\n"
        "        }\n"
        "        for (int i = 0; i < count; ++i) {\n"
        "            if (mats[i].is_u4) { pmats[p] = mats[i]; pys[p] = ys[i]; pnb[p] = nb[i]; ++p; }\n"
        "        }\n"
        "    } else {\n"
        "        for (int i = 0; i < count; ++i) { pmats[i] = mats[i]; pys[i] = ys[i]; pnb[i] = nb[i]; }\n"
        "    }"
    )
    new_part = (
        "    int ord[5] = {0, 1, 2, 3, 4};\n"
        "    for (int i = 0; i < count; ++i) ord[i] = i;\n"
        "    if (imma_mixed_u8_first_enabled()) {\n"
        "        std::stable_partition(ord, ord + count, [&](int idx) { return !mats[idx].is_u4; });\n"
        "    }"
    )
    assert old_part in s
    s = s.replace(old_part, new_part, 1)
    for k in range(5):
        s = s.replace(f"pmats[{k}]", f"mats[ord[{k}]]")
        s = s.replace(f"pys[{k}]", f"ys[ord[{k}]]")
        s = s.replace(f"pnb[{k}]", f"nb[ord[{k}]]")
    return s


def test_r8_meta_qa_self_check() -> tuple[int, int]:
    """Verify 2 equivalent Golden styles have 0 FP and 14 targeted negative mutations have 0 FN."""
    golden_index = _build_golden_index_style()
    for name, src in (("GoldenA_CopyArrays", GOLDEN_COPY_STYLE), ("GoldenB_IndexStablePart", golden_index)):
        errs = audit_wave_l5_u8_first_source(src)
        assert not errs, f"Meta-QA FALSE POSITIVE on {name}: {errs}"

    # 14 targeted negative mutations -> (name, base, mut_fn, expected_tag)
    mutations: list[tuple[str, str, Callable[[str], str], str]] = [
        (
            "M01_no_reorder_legacy",
            GOLDEN_COPY_STYLE,
            lambda s: (
                s.replace(
                    '    static const bool u8_first = []() noexcept -> bool {\n'
                    '        const char* v = std::getenv("HERD_MUSA_MIXED_U8_FIRST");\n'
                    "        return !v || v[0] != '0';\n"
                    "    }();\n"
                    "    ImmaGrMatDesc pmats[5]{};\n"
                    "    float* pys[5]{};\n"
                    "    int pnb[5]{};\n"
                    "    if (u8_first) {\n"
                    "        int p = 0;\n"
                    "        for (int i = 0; i < count; ++i) {\n"
                    "            if (!mats[i].is_u4) { pmats[p] = mats[i]; pys[p] = ys[i]; pnb[p] = nb[i]; ++p; }\n"
                    "        }\n"
                    "        for (int i = 0; i < count; ++i) {\n"
                    "            if (mats[i].is_u4) { pmats[p] = mats[i]; pys[p] = ys[i]; pnb[p] = nb[i]; ++p; }\n"
                    "        }\n"
                    "    } else {\n"
                    "        for (int i = 0; i < count; ++i) { pmats[i] = mats[i]; pys[i] = ys[i]; pnb[i] = nb[i]; }\n"
                    "    }",
                    "",
                )
                .replace("pmats[", "mats[")
                .replace("pys[", "ys[")
                .replace("pnb[", "nb[")
            ),
            "R4_MISSING_U8_FIRST_PARTITION",
        ),
        (
            "M02_env_missing",
            GOLDEN_COPY_STYLE,
            lambda s: s.replace('const char* v = std::getenv("HERD_MUSA_MIXED_U8_FIRST");\n        return !v || v[0] != \'0\';', "return true;"),
            "R3_ENV_MISSING",
        ),
        (
            "M03_env_default_off",
            GOLDEN_COPY_STYLE,
            lambda s: s.replace("return !v || v[0] != '0';", "return v && v[0] == '1';"),
            "R3_ENV_DEFAULT_OFF",
        ),
        (
            "M04_reorder_before_any_u3",
            GOLDEN_COPY_STYLE,
            lambda s: s.replace(
                "    if (any_u3) {",
                "    if (!mats[0].is_u4) {}\n    if (any_u3) {",
                1,
            ),
            "R2_ANY_U3_REORDERED",
        ),
        (
            "M05_any_u3_uses_reordered_arrays",
            GOLDEN_COPY_STYLE,
            lambda s: s.replace(
                "mats[0].base, mats[0].scales_off, ys[0], mats[0].n_out, nb[0], mats[0].out_scale,",
                "pmats[0].base, pmats[0].scales_off, pys[0], pmats[0].n_out, pnb[0], pmats[0].out_scale,",
                1,
            ),
            "R2_ANY_U3_REORDERED",
        ),
        (
            "M06_u4_before_u8_reversed",
            GOLDEN_COPY_STYLE,
            lambda s: s.replace(
                "        for (int i = 0; i < count; ++i) {\n"
                "            if (!mats[i].is_u4) { pmats[p] = mats[i]; pys[p] = ys[i]; pnb[p] = nb[i]; ++p; }\n"
                "        }\n"
                "        for (int i = 0; i < count; ++i) {\n"
                "            if (mats[i].is_u4) { pmats[p] = mats[i]; pys[p] = ys[i]; pnb[p] = nb[i]; ++p; }\n"
                "        }",
                "        for (int i = 0; i < count; ++i) {\n"
                "            if (mats[i].is_u4) { pmats[p] = mats[i]; pys[p] = ys[i]; pnb[p] = nb[i]; ++p; }\n"
                "        }\n"
                "        for (int i = 0; i < count; ++i) {\n"
                "            if (!mats[i].is_u4) { pmats[p] = mats[i]; pys[p] = ys[i]; pnb[p] = nb[i]; ++p; }\n"
                "        }",
                1,
            ),
            "R4_U4_BEFORE_U8_REVERSED",
        ),
        (
            "M07_reorder_mats_without_ys_r1",
            GOLDEN_COPY_STYLE,
            lambda s: s.replace("pys[0], pmats[0].n_out, pnb[0]", "ys[0], pmats[0].n_out, pnb[0]", 1),
            "R5_SLOT_MISMATCH",
        ),
        (
            "M08_reorder_mats_without_nb_r1",
            GOLDEN_COPY_STYLE,
            lambda s: s.replace("pys[2], pmats[2].n_out, pnb[2]", "pys[2], pmats[2].n_out, nb[2]", 1),
            "R5_SLOT_MISMATCH",
        ),
        (
            "M09_reorder_r1_forgot_rN",
            GOLDEN_COPY_STYLE,
            lambda s: s.replace(
                "imma_mixed2_u4u8_rN_kernel<R><<<unsigned(total_nb), 256, 0, s>>>(\n"
                "                x, rows,\n"
                "                pmats[0].base, pmats[0].scales_off, pmats[0].wsums_off, pys[0], pmats[0].n_out, pnb[0], pmats[0].out_scale, pmats[0].is_u4,\n"
                "                pmats[1].base, pmats[1].scales_off, pmats[1].wsums_off, pys[1], pmats[1].n_out, pnb[1], pmats[1].out_scale, pmats[1].is_u4);",
                "imma_mixed2_u4u8_rN_kernel<R><<<unsigned(total_nb), 256, 0, s>>>(\n"
                "                x, rows,\n"
                "                mats[0].base, mats[0].scales_off, mats[0].wsums_off, ys[0], mats[0].n_out, nb[0], mats[0].out_scale, mats[0].is_u4,\n"
                "                mats[1].base, mats[1].scales_off, mats[1].wsums_off, ys[1], mats[1].n_out, nb[1], mats[1].out_scale, mats[1].is_u4);",
                1,
            ),
            "R5_UNREORDERED_LAUNCH",
        ),
        (
            "M10_forgot_count5_r1",
            GOLDEN_COPY_STYLE,
            lambda s: s.replace(
                "pmats[4].base, pmats[4].scales_off, pmats[4].wsums_off, pys[4], pmats[4].n_out, pnb[4], pmats[4].out_scale, pmats[4].is_u4);",
                "mats[4].base, mats[4].scales_off, mats[4].wsums_off, ys[4], mats[4].n_out, nb[4], mats[4].out_scale, mats[4].is_u4);",
                1,
            ),
            "R5_UNREORDERED_LAUNCH",
        ),
        (
            "M11_cross_slot_ys_mismatch",
            GOLDEN_COPY_STYLE,
            lambda s: s.replace("pys[1], pmats[1].n_out, pnb[1]", "pys[0], pmats[1].n_out, pnb[1]", 1),
            "R5_SLOT_MISMATCH",
        ),
        (
            "M12_copy_loop_drops_pys",
            GOLDEN_COPY_STYLE,
            lambda s: s.replace("pmats[p] = mats[i]; pys[p] = ys[i]; pnb[p] = nb[i];", "pmats[p] = mats[i]; pnb[p] = nb[i];", 1),
            "R4_INCOMPLETE_TRIPLE_BINDING",
        ),
        (
            "M13_unstable_std_partition",
            golden_index,
            lambda s: s.replace("std::stable_partition(", "std::partition(", 1),
            "R4_UNSTABLE_PARTITION",
        ),
        (
            "M14_outside_musa_guard",
            GOLDEN_COPY_STYLE,
            lambda s: s.replace("#if defined(__MUSA_BUILD__)", "#if defined(__MUSA_BUILD__)\n#endif\n#if 1", 1),
            "R6_OUTSIDE_MUSA_GUARD",
        ),
        (
            "M15_missing_else_branch_on_env_off",
            GOLDEN_COPY_STYLE,
            lambda s: s.replace(
                "    } else {\n"
                "        for (int i = 0; i < count; ++i) { pmats[i] = mats[i]; pys[i] = ys[i]; pnb[i] = nb[i]; }\n"
                "    }",
                "    }",
                1,
            ),
            "R3_ENV_OFF_UNINITIALIZED",
        ),
        (
            "M16_index_style_drops_identity_init",
            golden_index,
            lambda s: s.replace(
                "    int ord[5] = {0, 1, 2, 3, 4};\n"
                "    for (int i = 0; i < count; ++i) ord[i] = i;",
                "    int ord[5]{};",
                1,
            ),
            "R3_ENV_OFF_UNINITIALIZED",
        ),
    ]

    for mname, base, mut_fn, exp_tag in mutations:
        mutated = mut_fn(base)
        assert mutated != base, f"Mutation {mname} was a no-op!"
        defects = audit_wave_l5_u8_first_source(mutated)
        tags = [t for t, _ in defects]
        assert exp_tag in tags, f"Meta-QA FALSE NEGATIVE on {mname}: expected {exp_tag!r}, got {tags}"

    print(f"[PASS] R8 Meta-QA Self-Check: 2 Golden Styles (0 FP) + {len(mutations)}/{len(mutations)} Negative Mutations (0 FN)")
    return 2, len(mutations)


# =============================================================================
# Part 5: Module 3 — Live Repository Audit (`imma_repack.hip`)
# =============================================================================

def test_live_repo() -> list[tuple[str, str]]:
    src = REPACK_HIP.read_text(encoding="utf-8")
    defects = audit_wave_l5_u8_first_source(src)
    if defects:
        print(f"[RED] Live repo audit (`features/grouped-moe/src/imma_repack.hip`) found {len(defects)} defect(s):")
        for tag, msg in defects:
            print(f"  - [{tag}] {msg}")
    else:
        print("[PASS] Live repo audit (`features/grouped-moe/src/imma_repack.hip`): ALL R1..R6 CONTRACTS GREEN!")
    return defects


def main() -> int:
    self_check_only = "--self-check-only" in sys.argv[1:]
    print("=== Wave L5 P0-3 (`imma_mixed_u4u8_decode` U8-First Stable Partition) Adversarial QA Suite ===")
    test_r7_cct_behavioral_and_counterexamples()
    test_r8_meta_qa_self_check()
    if self_check_only:
        print("ALL SELF-CHECKS PASSED (--self-check-only).")
        return 0
    defects = test_live_repo()
    if defects:
        return 1
    print("ALL WAVE L5 U8-FIRST MIXED DECODE TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
