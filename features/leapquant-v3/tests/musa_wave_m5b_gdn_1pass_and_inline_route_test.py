#!/usr/bin/env python3
"""Wave M5-B Adversarial TDD & Constrained Combinatorial Test (CCT) Suite.

Targets (0-ULP MTT S80 Roofline Sprint):
  - Wave M5-B1 (`features/leapquant-v3/src/gdn_leap.hip`):
      R1.1: `leap_q4_gdn_raw_fp16_head32_512_musa_kernel` 3rd template param
            `bool WRITE_Q8 = true`, `if constexpr (WRITE_Q8)` pruning (preserving
            `out_p` writeback), and explicit `out_xq/out_q8 != nullptr` dispatch
            at all 3 host launch sites (`decode_fused`, `state_only_rN`,
            `step_seqs_fused`).
      R1.2: 1-Pass FP16 unpack + `* dc` reuse (0 duplicate `__half2float` on
            state registers, strict `fmaf(delta, k, f)` 0-ULP rounding order),
            `__floats2half2_rn` packing (0 scalar `__float2half_rn` shift-OR),
            and 0 non-`__shared__` local stack arrays (0-LMEM on mp_21).
      R1.3: `s_warp[8..11]` physical isolation in RMSNorm (guarded by
            `tid < kHeadDim` to prevent `s_warp[16..23]` OOB!), legal removal
            of inter-iteration `if (t + 1 < rows) __syncthreads()`, register
            retention of `qk_val` in `INLINE_L2_QK`, and `float4` 128-bit LDS
            loads for `k8`/`q8`.
      R1.4: Bit-exact 0-ULP equivalence against 2-Pass reference oracle across
            normal / subnormal / -0.0 / FP16-saturation / all-zero / tie inputs.
  - Wave M5-B2 (`features/grouped-moe/src/imma_u4_experts.hip`):
      R2.1: Zero SMEM delta for `INLINE_TOP8` in
            `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel`: merge `wb[2][8]`
            and `tv` into `sm` union (0 standalone `s_tv`/`s_e`/`s_wb`; `R==2`
            static SMEM strictly <= 2,112 B).
      R2.2: Double-buffered `wb[j & 1]` halving loop syncs (1 sync/iter + 1
            post-loop sync = 9 syncs), 0-ULP tree warp-shuffle softmax (`1->2->4`
            preserving `((e0+e1)+(e2+e3))+((e4+e5)+(e6+e7))` and `6.103515625e-5f`
            floor, 0 `s_e`), and mandatory convergent `__syncthreads()` after
            `b32 == 0 && a == 0` writes `d_ids`/`d_wts` to prevent
            `sm.rt.tv -> sm.sx` WAR clobbering.
      R2.3: `HERD_MUSA_MOE_DEDUP_INLINE_ROUTE` default OFF; when `=1 && R==2 &&
            do_inline_route`, invoke a standalone helper launching
            `INLINE_TOP8=true` while skipping `imma_u4_route_top8_batch_kernel`,
            and NEVER emit `<..., true>` directly inside
            `imma_launch_moe_dedup_rN` (protects `musa_wave_l5_dedup_lmhead_test.py`).
  - R3 (Algorithm-G CCT + Closed-Loop Meta-QA):
      22-row CCT matrix, 10 constructive counterexamples, 2 stylistically
      distinct Golden C++ implementations (0 FP), and 23 single-point source
      mutants (100% kill, 0 FN).

Stdlib-only; compatible with both `pytest` and direct execution:
  PYTHONDONTWRITEBYTECODE=1 python3 features/leapquant-v3/tests/musa_wave_m5b_gdn_1pass_and_inline_route_test.py
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path
import re
import struct
import sys
import unittest
from typing import Dict, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[3]
GDN_HIP_PATH = REPO_ROOT / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"
EXPERTS_HIP_PATH = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"

# Ordered requirement list (N = 7, error-prone first) for Algorithm-G CCT tracking.
ORDERED_REQS: Tuple[str, ...] = (
    "R1.3_SWARP8_ISOLATION_NO_TAIL_SYNC",
    "R2.2_DBLBUF_WARP_SOFTMAX_WAR_SYNC",
    "R1.2_1PASS_UNPACK_H2PACK_0LMEM",
    "R2.1_INLINE_TOP8_ZERO_SMEM_DELTA",
    "R1.1_WRITE_Q8_CONSTEXPR_DISPATCH",
    "R2.3_INLINE_ROUTE_ENV_GUARD_HELPER",
    "R1.4_BIT_EXACT_0ULP_ORACLE",
)


# =============================================================================
# 1. Bit-Exact IEEE-754 Binary32 / Binary16 / FMA Arithmetic Engine
# =============================================================================

_HAS_MATH_FMA = hasattr(math, "fma")


def f32(x: float) -> float:
    """Round Python float to IEEE-754 binary32 (overflow -> +-inf)."""
    if math.isnan(x):
        return float("nan")
    if math.isinf(x):
        return math.copysign(float("inf"), x)
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(float("inf"), x)


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def bits_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _fraction_to_f32_rne(val: Fraction, zero_sign: float = 0.0) -> float:
    """Exact round-to-nearest-even from rational Fraction to IEEE-754 binary32."""
    if val == 0:
        return zero_sign
    neg = val < 0
    if neg:
        val = -val
    num, den = val.numerator, val.denominator
    # Find floor(log2(num / den))
    e = num.bit_length() - den.bit_length()
    if e >= 0:
        if num < (den << e):
            e -= 1
    else:
        if (num << (-e)) < den:
            e -= 1
    # Subnormal range: exponent < -126 -> quantum is 2^-149
    if e < -126:
        shift = 149
        scaled_num = num << shift
        q, rem = divmod(scaled_num, den)
        twice_rem = rem << 1
        if twice_rem > den or (twice_rem == den and (q & 1) == 1):
            q += 1
        if q == 0:
            return -0.0 if neg else 0.0
        if q >= (1 << 23):
            bits = (1 << 23)  # smallest normal
        else:
            bits = q
        if neg:
            bits |= 0x80000000
        return bits_to_f32(bits)
    if e > 127:
        return float("-inf") if neg else float("inf")
    # Normal: 24-bit significand scaled by 2^(23 - e)
    shift = 23 - e
    if shift >= 0:
        scaled_num = num << shift
        scaled_den = den
    else:
        scaled_num = num
        scaled_den = den << (-shift)
    q, rem = divmod(scaled_num, scaled_den)
    twice_rem = rem << 1
    if twice_rem > scaled_den or (twice_rem == scaled_den and (q & 1) == 1):
        q += 1
    if q == (1 << 24):
        q >>= 1
        e += 1
        if e > 127:
            return float("-inf") if neg else float("inf")
    bits = ((e + 127) << 23) | (q & 0x7FFFFF)
    if neg:
        bits |= 0x80000000
    return bits_to_f32(bits)


def fma32(a: float, b: float, c: float) -> float:
    """Exact IEEE-754 binary32 fused multiply-add (single rounding)."""
    a = f32(a)
    b = f32(b)
    c = f32(c)
    if math.isnan(a) or math.isnan(b) or math.isnan(c):
        return float("nan")
    if math.isinf(a) or math.isinf(b) or math.isinf(c):
        return f32(a * b + c)
    # Exact signed zero check per IEEE-754 RNE
    prod_sign = -1.0 if (math.copysign(1.0, a) * math.copysign(1.0, b)) < 0 else 1.0
    if (a == 0.0 or b == 0.0) and c == 0.0:
        if prod_sign < 0 and math.copysign(1.0, c) < 0:
            return -0.0
        return 0.0
    # Use exact rational arithmetic so binary32 has zero double-rounding even on Python < 3.13.
    exact = Fraction(a) * Fraction(b) + Fraction(c)
    return _fraction_to_f32_rne(exact, zero_sign=0.0)


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def f32_div(a: float, b: float) -> float:
    a, b = f32(a), f32(b)
    if b == 0.0:
        if a == 0.0:
            return float("nan")
        return math.copysign(float("inf"), a * b)
    return f32(a / b)


def f32_rsqrt(x: float) -> float:
    x = f32(x)
    return f32(1.0 / math.sqrt(x))


def f32_exp(x: float) -> float:
    x = f32(x)
    if x < -104.0:
        return 0.0
    if x > 89.0:
        return float("inf")
    return f32(math.exp(x))


def f32_to_f16_rn_u16(x: float) -> int:
    """IEEE-754 binary16 round-to-nearest-even matching `__float2half_rn`."""
    x = f32(x)
    if math.isnan(x):
        return 0x7E00
    if math.isinf(x):
        return 0xFC00 if x < 0 else 0x7C00
    try:
        return struct.unpack("<H", struct.pack("<e", x))[0]
    except OverflowError:
        return 0xFC00 if x < 0 else 0x7C00


def f16_u16_to_f32(h: int) -> float:
    return f32(struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0])


def pack_scalar_half2_u32(a: float, b: float) -> int:
    return f32_to_f16_rn_u16(a) | (f32_to_f16_rn_u16(b) << 16)


def pack_floats2half2_rn_u32(a: float, b: float) -> int:
    """Model `__floats2half2_rn(a, b)` bit representation (low=a, high=b)."""
    return f32_to_f16_rn_u16(a) | (f32_to_f16_rn_u16(b) << 16)


def u4_route_float_to_sortable_u32(v: float) -> int:
    u = f32_bits(v)
    return (u ^ 0xFFFFFFFF) if (u & 0x80000000) else (u ^ 0x80000000)


# =============================================================================
# 2. GuardedSmem: Deterministic CTA-Level SMEM Hazard & Bounds Detector
# =============================================================================

class SmemHazardError(RuntimeError):
    pass


class SmemOobError(SmemHazardError):
    pass


class SmemWarHazardError(SmemHazardError):
    pass


class SmemRawHazardError(SmemHazardError):
    pass


class SmemWawHazardError(SmemHazardError):
    pass


class GuardedSmem:
    """Tracks per-word read/write epochs across `__syncthreads()` barriers.

    Detects:
      - OOB accesses (e.g., `s_warp[8 + (tid >> 5)]` without `tid < 128`)
      - Cross-warp WAR hazards without an intervening `__syncthreads()`
      - Cross-warp RAW hazards without an intervening `__syncthreads()`
      - Cross-warp WAW hazards without an intervening `__syncthreads()`
    """

    def __init__(self, size_words: int, name: str = "smem") -> None:
        self.size_words = size_words
        self.name = name
        self.data: List[int] = [0] * size_words
        self.epoch: int = 1
        self.sync_count: int = 0
        self.last_w_epoch: List[int] = [0] * size_words
        self.last_w_owner: List[int] = [-1] * size_words
        self.last_r_epoch: List[int] = [0] * size_words
        self.last_r_owners: List[set] = [set() for _ in range(size_words)]

    def _check_bounds(self, addr: int, op: str) -> None:
        if addr < 0 or addr >= self.size_words:
            raise SmemOobError(
                f"{self.name}: {op} OOB addr={addr} (valid 0..{self.size_words - 1})"
            )

    def write_u32(self, addr: int, val: int, owner: int) -> None:
        self._check_bounds(addr, "write")
        if self.last_r_epoch[addr] == self.epoch:
            other_readers = self.last_r_owners[addr] - {owner}
            if other_readers:
                raise SmemWarHazardError(
                    f"{self.name}: WAR hazard at word {addr} in epoch {self.epoch} "
                    f"(writer={owner}, prior_readers={sorted(other_readers)[:4]})"
                )
        if self.last_w_epoch[addr] == self.epoch and self.last_w_owner[addr] != owner:
            raise SmemWawHazardError(
                f"{self.name}: WAW hazard at word {addr} in epoch {self.epoch} "
                f"(writer={owner}, prior_writer={self.last_w_owner[addr]})"
            )
        self.data[addr] = val & 0xFFFFFFFF
        self.last_w_epoch[addr] = self.epoch
        self.last_w_owner[addr] = owner

    def read_u32(self, addr: int, owner: int) -> int:
        self._check_bounds(addr, "read")
        if self.last_w_epoch[addr] == self.epoch and self.last_w_owner[addr] != owner:
            raise SmemRawHazardError(
                f"{self.name}: RAW hazard at word {addr} in epoch {self.epoch} "
                f"(reader={owner}, writer={self.last_w_owner[addr]})"
            )
        if self.last_r_epoch[addr] != self.epoch:
            self.last_r_epoch[addr] = self.epoch
            self.last_r_owners[addr] = {owner}
        else:
            self.last_r_owners[addr].add(owner)
        return self.data[addr]

    def write_f32(self, addr: int, val: float, owner: int) -> None:
        self.write_u32(addr, f32_bits(val), owner)

    def read_f32(self, addr: int, owner: int) -> float:
        return bits_to_f32(self.read_u32(addr, owner))

    def write_u64(self, word_addr: int, val: int, owner: int) -> None:
        self.write_u32(word_addr, val & 0xFFFFFFFF, owner)
        self.write_u32(word_addr + 1, (val >> 32) & 0xFFFFFFFF, owner)

    def read_u64(self, word_addr: int, owner: int) -> int:
        lo = self.read_u32(word_addr, owner)
        hi = self.read_u32(word_addr + 1, owner)
        return lo | (hi << 32)

    def syncthreads(self) -> None:
        self.epoch += 1
        self.sync_count += 1


# =============================================================================
# 3. Behavioral Oracles & Fault Models for GDN (M5-B1) and Dedup (M5-B2)
# =============================================================================

HEAD_DIM = 128
# SMEM layout in head32_512 (words):
#   s_q[0..127], s_k[128..255], s_v[256..383], s_out[384..511], s_warp[512..527]
_OFF_SQ = 0
_OFF_SK = 128
_OFF_SV = 256
_OFF_SOUT = 384
_OFF_SWARP = 512
_GDN_SMEM_WORDS = 528  # 2,112 bytes


def _dev_output_gate(z: float, output_sigmoid: bool) -> float:
    z = f32(z)
    if output_sigmoid:
        # Match dev_output_gate: 1 / (1 + exp(-z))
        return f32_div(1.0, f32_add(1.0, f32_exp(f32(-z))))
    # SiLU: z / (1 + exp(-z))
    return f32_div(z, f32_add(1.0, f32_exp(f32(-z))))


def _q8_1_quant_block(vals: Sequence[float]) -> Tuple[int, int, Tuple[int, ...]]:
    """Exact Q8_1 block quantizer for 32 floats matching `head32_512`."""
    amax = 0.0
    qsum = 0.0
    for v in vals:
        av = abs(v)
        if av > amax:
            amax = av
        qsum = f32_add(qsum, v)
    d_q = f32_div(amax, 127.0) if math.isfinite(amax) else 0.0
    if not math.isfinite(d_q):
        d_q = 0.0
    inv = f32_div(127.0, amax) if amax > 0.0 else 0.0
    qs: List[int] = []
    for v in vals:
        if amax <= 0.0 or not math.isfinite(v):
            q = 0
        else:
            r = round(f32_mul(v, inv))
            q = max(-127, min(127, int(r)))
        qs.append(q)
    fs = qsum if math.isfinite(qsum) else 0.0
    return f32_to_f16_rn_u16(d_q), f32_to_f16_rn_u16(fs), tuple(qs)


def _make_gdn_inputs(profile: str, rows: int, seed: int) -> Dict[str, object]:
    """Deterministic test vectors spanning edge/adversarial numeric profiles."""
    # Simple LCG for zero-dependency reproducibility
    st = (seed * 1103515245 + 12345) & 0x7FFFFFFF

    def nxt() -> float:
        nonlocal st
        st = (st * 1103515245 + 12345) & 0x7FFFFFFF
        return ((st / 0x7FFFFFFF) * 2.0) - 1.0

    # State: [128][128] raw FP16 stored as 128 rows x 64 uint32 (each holds 2 FP16)
    init_state_u16: List[List[int]] = []
    for r in range(HEAD_DIM):
        row_h: List[int] = []
        for c in range(HEAD_DIM):
            if profile == "all_zero":
                v = 0.0
            elif profile == "subnormal":
                # FP16 subnormals around 2^-24..2^-15 with mixed signs
                sign = -1.0 if ((r + c) & 1) else 1.0
                v = sign * (2.0 ** -18) * ((r * 7 + c * 13) % 19 + 1)
            elif profile == "neg_zero":
                v = -0.0 if ((r + c) & 1) else 0.0
            elif profile == "fp16_sat":
                v = (65000.0 if (r & 1) == 0 else -65000.0) * (0.5 + 0.6 * abs(nxt()))
            elif profile == "ulp_tie":
                # Craft values that exercise FMA rounding and FP16 half-to-even ties
                v = f32((1.0 + ((r * 3 + c) % 16) * 2.0**-10) * (1.0 if (c & 1) == 0 else -1.0))
            else:
                v = f32(nxt() * 0.75)
            row_h.append(f32_to_f16_rn_u16(v))
        init_state_u16.append(row_h)

    q_rows: List[List[float]] = []
    k_rows: List[List[float]] = []
    v_rows: List[List[float]] = []
    z_rows: List[List[float]] = []
    decays: List[float] = []
    shares: List[float] = []
    for t in range(rows):
        if profile == "all_zero":
            q_rows.append([0.0] * HEAD_DIM)
            k_rows.append([0.0] * HEAD_DIM)
            v_rows.append([0.0] * HEAD_DIM)
            z_rows.append([0.0] * HEAD_DIM)
            decays.append(f32(0.0))
            shares.append(f32(0.0))
        elif profile == "neg_zero":
            q_rows.append([-0.0 if (i & 1) else 0.0 for i in range(HEAD_DIM)])
            k_rows.append([-0.0 if (i & 2) else 0.0 for i in range(HEAD_DIM)])
            v_rows.append([-0.0 for _ in range(HEAD_DIM)])
            z_rows.append([-0.0 for _ in range(HEAD_DIM)])
            decays.append(f32(0.5))
            shares.append(f32(0.25))
        elif profile == "subnormal":
            q_rows.append([f32(2.0**-16 * ((i % 7) - 3)) for i in range(HEAD_DIM)])
            k_rows.append([f32(2.0**-15 * ((i % 5) - 2)) for i in range(HEAD_DIM)])
            v_rows.append([f32(2.0**-17 * ((i % 9) - 4)) for i in range(HEAD_DIM)])
            z_rows.append([f32(0.1 * ((i % 5) - 2)) for i in range(HEAD_DIM)])
            decays.append(f32(0.9375))
            shares.append(f32(0.125))
        elif profile == "fp16_sat":
            q_rows.append([f32(0.25 * (1.0 if (i & 1) == 0 else -1.0)) for i in range(HEAD_DIM)])
            k_rows.append([f32(1.5 if (i & 3) == 0 else -0.5) for i in range(HEAD_DIM)])
            v_rows.append([f32(80000.0 if (i & 1) == 0 else -80000.0) for i in range(HEAD_DIM)])
            z_rows.append([f32(4.0 * nxt()) for i in range(HEAD_DIM)])
            decays.append(f32(0.99))
            shares.append(f32(0.85))
        elif profile == "ulp_tie":
            q_rows.append([f32(0.1234567 + i * 0.00137) for i in range(HEAD_DIM)])
            k_rows.append([f32((0.33333334 if (i & 1) == 0 else -0.7777778) + t * 0.1111111) for i in range(HEAD_DIM)])
            v_rows.append([f32(0.61803399 * ((i % 11) - 5)) for i in range(HEAD_DIM)])
            z_rows.append([f32(-0.5 + i * 0.02) for i in range(HEAD_DIM)])
            decays.append(f32(0.7310586))
            shares.append(f32(0.41421356))
        else:
            q_rows.append([f32(nxt() * 0.5) for _ in range(HEAD_DIM)])
            k_rows.append([f32(nxt() * 0.5) for _ in range(HEAD_DIM)])
            v_rows.append([f32(nxt() * 0.8) for _ in range(HEAD_DIM)])
            z_rows.append([f32(nxt() * 1.5) for _ in range(HEAD_DIM)])
            decays.append(f32(0.5 + 0.45 * abs(nxt())))
            shares.append(f32(0.1 + 0.8 * abs(nxt())))
    o_norm = [f32(0.8 + 0.003 * i) for i in range(HEAD_DIM)]
    return {
        "state_u16": init_state_u16,
        "q": q_rows,
        "k": k_rows,
        "v": v_rows,
        "z": z_rows,
        "decay": decays,
        "share": shares,
        "o_norm": o_norm,
        "eps": f32(1e-6),
    }


def _sim_gdn_head32_512(
    inp: Dict[str, object],
    *,
    rows: int,
    inline_l2_qk: bool,
    write_q8: bool,
    snaps: int,
    output_sigmoid: bool,
    mode: str,
    # Fault injection knobs for constructive counterexamples:
    bug_swarp03_no_tail_sync: bool = False,
    bug_swarp8_no_tid_guard: bool = False,
    bug_write_q8_false_drops_out: bool = False,
    bug_reverse_fma_order: bool = False,
    bug_host_misroute_q8_false: bool = False,
) -> Dict[str, object]:
    """Full 512-thread CTA simulation of `leap_q4_gdn_raw_fp16_head32_512_musa_kernel`.

    Modes:
      - "ref_2pass": original 2-Pass unpack, `s_warp[0..3]`, tail `if (t+1<rows) __syncthreads()`.
      - "new_1pass": Wave M5-B1 1-Pass unpack, `__floats2half2_rn`, `s_warp[8..11]`,
                     no tail sync, `if constexpr (WRITE_Q8)`.
    """
    smem = GuardedSmem(_GDN_SMEM_WORDS, name=f"gdn_{mode}")
    # Deep copy state [128][128] uint16
    state: List[List[int]] = [row[:] for row in inp["state_u16"]]  # type: ignore[index]
    q_rows: List[List[float]] = inp["q"]  # type: ignore[assignment]
    k_rows: List[List[float]] = inp["k"]  # type: ignore[assignment]
    v_rows: List[List[float]] = inp["v"]  # type: ignore[assignment]
    z_rows: List[List[float]] = inp["z"]  # type: ignore[assignment]
    decays: List[float] = inp["decay"]  # type: ignore[assignment]
    shares: List[float] = inp["share"]  # type: ignore[assignment]
    o_norm: List[float] = inp["o_norm"]  # type: ignore[assignment]
    eps: float = inp["eps"]  # type: ignore[assignment]

    out_rows: List[List[int]] = [[0] * HEAD_DIM for _ in range(rows)]
    q8_out: List[Optional[List[Tuple[int, int, Tuple[int, ...]]]]] = [None] * rows
    snap_slots: Dict[int, List[List[int]]] = {}

    eff_write_q8 = False if bug_host_misroute_q8_false else write_q8
    inv_sqrt_d = f32(1.0 / math.sqrt(float(HEAD_DIM)))

    for t in range(rows):
        # 1. Load q/k/v into SMEM (or register-retained qk_val for INLINE_L2_QK)
        qk_reg = [0.0] * 512
        for tid in range(512):
            warp = tid >> 5
            if tid < HEAD_DIM:
                val = q_rows[t][tid]
                qk_reg[tid] = val
                if not (mode == "new_1pass" and inline_l2_qk):
                    smem.write_f32(_OFF_SQ + tid, val, owner=warp)
            elif tid < 2 * HEAD_DIM:
                val = k_rows[t][tid - HEAD_DIM]
                qk_reg[tid] = val
                if not (mode == "new_1pass" and inline_l2_qk):
                    smem.write_f32(_OFF_SK + (tid - HEAD_DIM), val, owner=warp)
            elif tid < 3 * HEAD_DIM:
                smem.write_f32(_OFF_SV + (tid - 2 * HEAD_DIM), v_rows[t][tid - 2 * HEAD_DIM], owner=warp)

        if inline_l2_qk:
            for w in range(8):  # warps 0..7 cover tid < 256
                sq_sum = 0.0
                for lane in range(32):
                    tid = (w << 5) + lane
                    if mode == "ref_2pass":
                        qv = smem.read_f32(_OFF_SQ + tid, owner=w) if tid < HEAD_DIM else smem.read_f32(_OFF_SK + (tid - HEAD_DIM), owner=w)
                        qk_reg[tid] = qv
                    else:
                        qv = qk_reg[tid]
                    sq_sum = f32_add(sq_sum, f32_mul(qv, qv))
                # Tree shfl_xor reduction order 16->8->4->2->1 (exact match)
                lanes = [f32_mul(qk_reg[(w << 5) + l], qk_reg[(w << 5) + l]) for l in range(32)]
                for off in (16, 8, 4, 2, 1):
                    lanes = [f32_add(lanes[i], lanes[i ^ off]) for i in range(32)]
                smem.write_f32(_OFF_SWARP + w, lanes[0], owner=w)
            smem.syncthreads()
            for tid in range(2 * HEAD_DIM):
                w = tid >> 5
                if tid < HEAD_DIM:
                    ss = f32_add(
                        f32_add(smem.read_f32(_OFF_SWARP + 0, w), smem.read_f32(_OFF_SWARP + 1, w)),
                        f32_add(smem.read_f32(_OFF_SWARP + 2, w), smem.read_f32(_OFF_SWARP + 3, w)),
                    )
                    smem.write_f32(_OFF_SQ + tid, f32_mul(f32_mul(qk_reg[tid], f32_rsqrt(f32_add(ss, eps))), inv_sqrt_d), owner=w)
                else:
                    ss = f32_add(
                        f32_add(smem.read_f32(_OFF_SWARP + 4, w), smem.read_f32(_OFF_SWARP + 5, w)),
                        f32_add(smem.read_f32(_OFF_SWARP + 6, w), smem.read_f32(_OFF_SWARP + 7, w)),
                    )
                    smem.write_f32(_OFF_SK + (tid - HEAD_DIM), f32_mul(qk_reg[tid], f32_rsqrt(f32_add(ss, eps))), owner=w)
            smem.syncthreads()
        else:
            smem.syncthreads()

        dc = decays[t]
        sh = shares[t]

        # 2. Recurrence across 128 rows x 4 threads/row
        for row in range(HEAD_DIM):
            # Each of g in 0..3 computes 4 blocks of 8 elements
            pred_g = [0.0] * 4
            f_saved: List[List[List[float]]] = [[[0.0] * 8 for _ in range(4)] for _ in range(4)]
            for g in range(4):
                tid = (row << 2) + g
                w = tid >> 5
                p_total = 0.0
                for p in range(4):
                    kb = (p * 4 + g) * 8
                    k8 = [smem.read_f32(_OFF_SK + kb + i, owner=w) for i in range(8)]
                    f8 = [f32_mul(f16_u16_to_f32(state[row][kb + i]), dc) for i in range(8)]
                    f_saved[g][p] = f8
                    acc = f32_mul(f8[0], k8[0])
                    for i in range(1, 8):
                        acc = fma32(f8[i], k8[i], acc)
                    p_total = f32_add(p_total, acc)
                pred_g[g] = p_total
            # shfl_xor(1) then shfl_xor(2)
            p01 = f32_add(pred_g[0], pred_g[1])
            p23 = f32_add(pred_g[2], pred_g[3])
            pred = f32_add(p01, p23)

            v_row = smem.read_f32(_OFF_SV + row, owner=(row << 2) >> 5)
            delta = f32_mul(f32_add(v_row, f32(-pred)), sh)

            o_g = [0.0] * 4
            for g in range(4):
                tid = (row << 2) + g
                w = tid >> 5
                o_acc = 0.0
                for p in range(4):
                    kb = (p * 4 + g) * 8
                    k8 = [smem.read_f32(_OFF_SK + kb + i, owner=w) for i in range(8)]
                    q8 = [smem.read_f32(_OFF_SQ + kb + i, owner=w) for i in range(8)]
                    n8: List[float] = []
                    for i in range(8):
                        if bug_reverse_fma_order:
                            # Fault: reversed FMA rounds (delta * k) first, then fma(w, dc, dk) -> non-0-ULP!
                            w_f = f16_u16_to_f32(state[row][kb + i])
                            ni = fma32(w_f, dc, f32_mul(delta, k8[i]))
                        elif mode == "ref_2pass":
                            # Original 2-pass re-unpacks FP16 and multiplies by dc
                            f_re = f32_mul(f16_u16_to_f32(state[row][kb + i]), dc)
                            ni = fma32(delta, k8[i], f_re)
                        else:
                            # Wave M5-B1 1-Pass: reuses f_saved directly!
                            ni = fma32(delta, k8[i], f_saved[g][p][i])
                        o_acc = fma32(ni, q8[i], o_acc)
                        n8.append(ni)
                    # Pack back to FP16 pairs
                    for pair in range(4):
                        a, b = n8[2 * pair], n8[2 * pair + 1]
                        packed = (
                            pack_scalar_half2_u32(a, b)
                            if mode == "ref_2pass"
                            else pack_floats2half2_rn_u32(a, b)
                        )
                        state[row][kb + 2 * pair] = packed & 0xFFFF
                        state[row][kb + 2 * pair + 1] = (packed >> 16) & 0xFFFF
                o_g[g] = o_acc
            o_final = f32_add(f32_add(o_g[0], o_g[1]), f32_add(o_g[2], o_g[3]))
            smem.write_f32(_OFF_SOUT + row, o_final, owner=(row << 2) >> 5)

        smem.syncthreads()

        # 3. RMSNorm reduction
        o_vals = [smem.read_f32(_OFF_SOUT + tid, owner=(tid >> 5)) if tid < HEAD_DIM else 0.0 for tid in range(512)]
        use_swarp8 = (mode == "new_1pass") and (not bug_swarp03_no_tail_sync)
        if use_swarp8:
            # Wave M5-B1: write s_warp[8..11], guarded by tid < kHeadDim!
            warp_limit = 16 if bug_swarp8_no_tid_guard else 4
            for w in range(warp_limit):
                lanes = [f32_mul(o_vals[(w << 5) + l], o_vals[(w << 5) + l]) for l in range(32)]
                for off in (16, 8, 4, 2, 1):
                    lanes = [f32_add(lanes[i], lanes[i ^ off]) for i in range(32)]
                # Note: if bug_swarp8_no_tid_guard is True, w >= 8 writes s_warp[16..23] -> OOB!
                smem.write_f32(_OFF_SWARP + 8 + w, lanes[0], owner=w)
        else:
            # Legacy s_warp[0..15]
            for w in range(16):
                lanes = [f32_mul(o_vals[(w << 5) + l], o_vals[(w << 5) + l]) for l in range(32)]
                for off in (16, 8, 4, 2, 1):
                    lanes = [f32_add(lanes[i], lanes[i ^ off]) for i in range(32)]
                smem.write_f32(_OFF_SWARP + w, lanes[0], owner=w)
        smem.syncthreads()

        # 4. Output + optional Q8_1
        vals_row = [0.0] * HEAD_DIM
        sw_base = (_OFF_SWARP + 8) if use_swarp8 else _OFF_SWARP
        for tid in range(HEAD_DIM):
            w = tid >> 5
            ssum = f32_add(
                f32_add(smem.read_f32(sw_base + 0, w), smem.read_f32(sw_base + 1, w)),
                f32_add(smem.read_f32(sw_base + 2, w), smem.read_f32(sw_base + 3, w)),
            )
            rms = f32_rsqrt(f32_add(f32_div(ssum, float(HEAD_DIM)), eps))
            val = f32_mul(
                f32_mul(f32_mul(o_vals[tid], rms), o_norm[tid]),
                _dev_output_gate(z_rows[t][tid], output_sigmoid),
            )
            vals_row[tid] = val
            if not (bug_write_q8_false_drops_out and not eff_write_q8):
                out_rows[t][tid] = f32_bits(val)

        if eff_write_q8:
            q8_out[t] = [_q8_1_quant_block(vals_row[b * 32 : (b + 1) * 32]) for b in range(4)]

        # 5. Snapshot bitmask with __popc packing (`leap_snap_of`)
        if (snaps & (1 << t)) != 0:
            slot_idx = bin(snaps & ((1 << t) - 1)).count("1")
            snap_slots[slot_idx] = [row[:] for row in state]

        # 6. Inter-iteration sync: ONLY in ref_2pass; REMOVED in new_1pass!
        if mode == "ref_2pass" and (t + 1 < rows):
            smem.syncthreads()

    return {
        "state_u16": state,
        "out_bits": out_rows,
        "q8": q8_out,
        "snaps": snap_slots,
        "sync_count": smem.sync_count,
    }


# Dedup INLINE_TOP8 simulator (M5-B2)
def _make_router_logits(profile: str, n: int, n_expert: int, seed: int) -> List[List[float]]:
    st = (seed * 1664525 + 1013904223) & 0xFFFFFFFF

    def nxt() -> float:
        nonlocal st
        st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
        return ((st / 0xFFFFFFFF) * 6.0) - 3.0

    out: List[List[float]] = []
    for tok in range(n):
        if profile == "tie_break_equal_logits":
            # Multiple exact ties spanning both halves (lt and lt+128) -> must pick smaller id!
            row = [f32(-10.0)] * n_expert
            for idx in (200, 135, 130, 128, 70, 50, 12, 3, 1, 0):
                if idx < n_expert:
                    row[idx] = f32(2.5)
            out.append(row)
        elif profile == "neg_extreme_floor":
            # Huge spread where 7 experts underflow expf() to 0.0 and even top-0 is tested near floor
            row = [f32(-120.0)] * n_expert
            for j in range(8):
                row[j * 17 % n_expert] = f32(-100.0 - j * 0.25)
            out.append(row)
        elif profile == "dup_across_tokens":
            # Identical top-8 across all tokens to stress dedup
            if tok == 0:
                out.append([f32(nxt()) for _ in range(n_expert)])
            else:
                out.append(out[0][:])
        elif profile == "all_zero_logits":
            out.append([f32(0.0)] * n_expert)
        elif profile == "ulp_softmax_order":
            # Exact descending logits where ((e0+e1)+(e2+e3))+((e4+e5)+(e6+e7)) (0x40cc6792)
            # differs by 1 ULP from 4->2->1 shfl ((e0+e4)+(e2+e6))+((e1+e5)+(e3+e7)) (0x40cc6793)!
            row = [f32(-50.0)] * n_expert
            chosen = [0.0, 0.0, -0.2, -0.23, -0.27, -0.31, -0.39, -0.51]
            for j, val in enumerate(chosen):
                row[j * 19 + tok] = f32(val)
            out.append(row)
        else:
            out.append([f32(nxt()) for _ in range(n_expert)])
    return out


def _sim_dedup_inline_top8(
    logits: List[List[float]],
    *,
    R: int,
    n: int,
    n_expert: int = 256,
    mode: str = "new_dblbuf",
    # Fault injection knobs:
    bug_single_buf_1sync: bool = False,
    bug_missing_post_loop_sync: bool = False,
    bug_missing_war_sync_before_sx: bool = False,
    bug_softmax_order_421: bool = False,
    bug_missing_floor: bool = False,
    bug_extra_smem: bool = False,
) -> Dict[str, object]:
    """Simulates `INLINE_TOP8` on CTA (b32=0, a=0) with `sm` union aliasing `sm.rt` & `sm.sx`.

    Memory map (words, 4B each) for R==2:
      sm union (512 words = 2048 B):
        - sm.sx[0..511]
        - sm.rt.wb[2][8] -> words [0..31] (16 uint64 = 32 words = 128 B)
        - sm.rt.tv[0..kMaxSlots-1] -> words [32..32+kMaxSlots-1]
      s_ti[0..kMaxSlots-1]: separate 64B (R==2) / 128B (R==4)
    """
    assert R in (2, 4)
    k_max_slots = R * 8
    k_sx_words = 512 if R == 2 else 2048
    sm_words = k_sx_words
    # Union region + separate s_ti
    total_words = sm_words + k_max_slots
    off_wb = 0          # 32 words (2 x 8 uint64)
    off_tv = 32         # k_max_slots words
    off_sti = sm_words  # separate __shared__ int32_t s_ti[kMaxSlots]
    smem = GuardedSmem(total_words, name=f"dedup_R{R}_{mode}")

    static_smem_bytes = (sm_words + k_max_slots) * 4
    if bug_extra_smem:
        # Simulates standalone s_tv[32] (128B) + s_e[32] (128B) + s_wb[8] (64B) = +320 B
        static_smem_bytes += 320

    # Initialize s_ti = -1 (tid < kMaxSlots)
    for tid in range(k_max_slots):
        smem.write_u32(off_sti + tid, 0xFFFFFFFF, owner=(tid >> 5))

    # Per-thread state
    if R == 2:
        n_grp = 2
        tpg = 128  # threads per group (4 warps)
        wpg = 4
        v_per_t = 2
    else:
        n_grp = 4
        tpg = 64   # threads per group (2 warps)
        wpg = 2
        v_per_t = 4

    v_arr = [[-3.4e38] * v_per_t for _ in range(256)]
    k_arr = [[0] * v_per_t for _ in range(256)]
    for tid in range(256):
        grp = tid // tpg
        lt = tid % tpg
        if grp < n:
            for c in range(v_per_t):
                eid = lt + c * tpg
                if eid < n_expert:
                    vv = logits[grp][eid]
                    v_arr[tid][c] = vv
                    k_arr[tid][c] = (u4_route_float_to_sortable_u32(vv) << 32) | (255 - eid)

    # 8-round Top-8 selection
    for j in range(8):
        buf_idx = 0 if (mode == "ref_singlebuf" or bug_single_buf_1sync) else (j & 1)
        wb_base = off_wb + buf_idx * 16  # 8 uint64 = 16 words
        # Each warp reduces its 32 threads and warp leader writes wb
        for w in range(8):
            grp = (w * 32) // tpg
            lt_base = (w * 32) % tpg
            best = 0
            for lane in range(32):
                tid = w * 32 + lane
                for c in range(v_per_t):
                    if k_arr[tid][c] > best:
                        best = k_arr[tid][c]
            slot = grp * wpg + (lt_base // 32)
            smem.write_u64(wb_base + slot * 2, best, owner=w)

        smem.syncthreads()

        for tid in range(256):
            grp = tid // tpg
            lt = tid % tpg
            w = tid >> 5
            if grp < n:
                win = 0
                for s in range(wpg):
                    cand = smem.read_u64(wb_base + (grp * wpg + s) * 2, owner=w)
                    if cand > win:
                        win = cand
                win_id = 255 - (win & 0xFF)
                if lt == 0:
                    smem.write_u32(off_sti + grp * 8 + j, win_id, owner=w)
                for c in range(v_per_t):
                    if lt + c * tpg == win_id:
                        smem.write_f32(off_tv + grp * 8 + j, v_arr[tid][c], owner=w)
                        k_arr[tid][c] = 0

        if mode == "ref_singlebuf":
            smem.syncthreads()

    # Post-loop sync required in double-buffer mode so s_ti and sm.rt.tv are visible to all warps
    if mode != "ref_singlebuf" and not bug_missing_post_loop_sync:
        smem.syncthreads()

    loop_plus_post_syncs = smem.sync_count

    # CTA (b32=0, a=0) softmax + d_ids/d_wts writeback
    d_ids = [-1] * (n * 8)
    d_wts = [0] * (n * 8)
    for grp in range(n):
        w_grp = (grp * tpg) >> 5  # lt < 8 all live in the first warp of each grp!
        tv0 = smem.read_f32(off_tv + grp * 8 + 0, owner=w_grp)
        exps = [f32_exp(f32_add(smem.read_f32(off_tv + grp * 8 + lt, owner=w_grp), f32(-tv0))) for lt in range(8)]
        if bug_softmax_order_421:
            # Fault: 4 -> 2 -> 1 shfl_xor reduction gives ((e0+e4)+(e2+e6))+((e1+e5)+(e3+e7))
            s = exps[:]
            for off in (4, 2, 1):
                s = [f32_add(s[i], s[i ^ off]) for i in range(8)]
            ssum = s[0]
        elif mode == "ref_singlebuf":
            # Reference explicit balanced tree
            ssum = f32_add(
                f32_add(f32_add(exps[0], exps[1]), f32_add(exps[2], exps[3])),
                f32_add(f32_add(exps[4], exps[5]), f32_add(exps[6], exps[7])),
            )
        else:
            # New warp shuffle 1 -> 2 -> 4 (exact balanced tree!)
            s = exps[:]
            for off in (1, 2, 4):
                s = [f32_add(s[i], s[i ^ off]) for i in range(8)]
            ssum = s[0]
        denom = ssum if bug_missing_floor else max(ssum, f32(6.103515625e-5))
        for lt in range(8):
            d_ids[grp * 8 + lt] = smem.read_u32(off_sti + grp * 8 + lt, owner=w_grp)
            d_wts[grp * 8 + lt] = f32_bits(f32_div(exps[lt], denom))

    # Convergent WAR barrier before non-(lt<8) warps overwrite sm.sx[tid]!
    if not bug_missing_war_sync_before_sx:
        smem.syncthreads()

    # Now ALL warps proceed to read s_ti[a] and load sm.sx[tid] = x0[tid]
    # Simulate non-first warps (e.g., warp 1 = tid 32..63) writing sm.sx[32..63],
    # which directly aliases sm.rt.tv[0..kMaxSlots-1]!
    for tid in range(256):
        w = tid >> 5
        _ = smem.read_u32(off_sti + (tid % (n * 8)), owner=w)
        smem.write_u32(tid, 0x12345678 ^ tid, owner=w)

    return {
        "d_ids": d_ids,
        "d_wts_bits": d_wts,
        "loop_plus_post_syncs": loop_plus_post_syncs,
        "total_syncs_cta0": smem.sync_count,
        "static_smem_bytes": static_smem_bytes,
    }


def _sim_dedup_launcher_dispatch(
    *,
    R: int,
    do_inline_route: bool,
    env_inline_route: int,
    has_shared: bool,
) -> Dict[str, object]:
    """Contract model for `imma_launch_moe_dedup_rN` dispatch policy (R2.3)."""
    use_inline_helper = (R == 2) and do_inline_route and (env_inline_route == 1)
    if use_inline_helper:
        return {
            "preroute_launched": False,
            "inline_helper_called": True,
            "gu_inline_top8": True,
            "gu_has_shared": has_shared,
        }
    return {
        "preroute_launched": bool(do_inline_route),
        "inline_helper_called": False,
        "gu_inline_top8": False,
        "gu_has_shared": has_shared,
    }


# =============================================================================
# 4. C++ / HIP Static Semantic Auditing Utilities (R1.1..R1.3 & R2.1..R2.3)
# =============================================================================

@dataclass(frozen=True)
class Violation:
    code: str
    detail: str


def strip_comments_preserve_lines(src: str) -> str:
    """Replace C/C++ comments with spaces while preserving newlines & offsets."""
    out: List[str] = []
    i, n = 0, len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            out.append("  ")
            i += 2
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            out.append("  ")
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_matching_delim(text: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    depth = 0
    in_str: Optional[str] = None
    i, n = open_pos, len(text)
    while i < n:
        ch = text[i]
        if in_str is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def is_inside_musa_build_guard(clean: str, pos: int) -> bool:
    """Nesting-aware preprocessor stack check for `#if defined(__MUSA_BUILD__)`."""
    stack: List[Tuple[bool, bool]] = []  # (is_musa_positive, active_in_else)
    for m in re.finditer(r"^[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b([^\n]*)", clean[:pos], re.M):
        dir_kw = m.group(1)
        expr = m.group(2)
        if dir_kw in ("if", "ifdef", "ifndef"):
            has_musa = bool(re.search(r"\b__MUSA_BUILD__\b", expr))
            is_pos = has_musa and (dir_kw != "ifndef") and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)
            stack.append((is_pos, False))
        elif dir_kw == "elif":
            if stack:
                has_musa = bool(re.search(r"\b__MUSA_BUILD__\b", expr))
                is_pos = has_musa and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)
                stack[-1] = (is_pos, False)
        elif dir_kw == "else":
            if stack:
                was_pos, _ = stack[-1]
                stack[-1] = (not was_pos if was_pos else False, True)
        elif dir_kw == "endif":
            if stack:
                stack.pop()
    return any(pos_flag for pos_flag, _ in stack)


def extract_function(clean: str, fn_name: str, *, require_global: bool = False) -> Optional[Tuple[str, str, int]]:
    """Return (header_including_template, body, start_pos) for function definition `fn_name`."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(clean):
        # Skip calls preceded by `.` or `->` or `=` or `return`
        prefix_line_start = clean.rfind("\n", 0, m.start()) + 1
        line_prefix = clean[prefix_line_start : m.start()]
        if re.search(r"(?:\.|->|=|\breturn\b|\belse\b)\s*$", line_prefix):
            continue
        lparen = m.end() - 1
        rparen = find_matching_delim(clean, lparen, "(", ")")
        if rparen < 0:
            continue
        # Scan qualifiers (const/noexcept) until `{` or `;`
        j = rparen + 1
        while j < len(clean) and clean[j] in " \t\r\n":
            j += 1
        tail_m = re.match(r"(?:(?:const|noexcept|override|final)\b\s*)*\{", clean[j:])
        if not tail_m:
            continue
        brace_open = j + tail_m.end() - 1
        brace_close = find_matching_delim(clean, brace_open, "{", "}")
        if brace_close < 0:
            continue
        # Backtrack header (up to 600 chars before name, stopping at previous `}` or `;` or `#`)
        hdr_start = max(0, m.start() - 600)
        for sep in ("}", ";"):
            p = clean.rfind(sep, hdr_start, m.start())
            if p != -1:
                hdr_start = max(hdr_start, p + 1)
        hdr = clean[hdr_start : brace_open].strip()
        if require_global and "__global__" not in hdr:
            continue
        return hdr, clean[brace_open + 1 : brace_close], hdr_start
    return None


def split_top_level(text: str, sep: str = ",") -> List[str]:
    parts: List[str] = []
    depth_p = depth_a = depth_b = 0
    cur: List[str] = []
    for ch in text:
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p = max(0, depth_p - 1)
        elif ch == "<":
            depth_a += 1
        elif ch == ">":
            depth_a = max(0, depth_a - 1)
        elif ch == "[":
            depth_b += 1
        elif ch == "]":
            depth_b = max(0, depth_b - 1)
        if ch == sep and depth_p == 0 and depth_a == 0 and depth_b == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def extract_kernel_launches(body: str, kernel_name: Optional[str] = None) -> List[Dict[str, str]]:
    """Find all `name<tpl><<<grid>>>(args)` launches inside `body`."""
    results: List[Dict[str, str]] = []
    pat = re.compile(r"\b([A-Za-z_]\w*)\s*(?:<([^<>]*(?:<[^<>]*>[^<>]*)*)>)?\s*<<<")
    for m in pat.finditer(body):
        name = m.group(1)
        if kernel_name is not None and name != kernel_name:
            continue
        tpl = (m.group(2) or "").strip()
        end_cfg = body.find(">>>", m.end())
        if end_cfg < 0:
            continue
        cfg = body[m.end() : end_cfg].strip()
        lp = body.find("(", end_cfg + 3)
        if lp < 0:
            continue
        rp = find_matching_delim(body, lp, "(", ")")
        if rp < 0:
            continue
        args = body[lp + 1 : rp].strip()
        results.append({
            "name": name,
            "tpl": tpl,
            "cfg": cfg,
            "args": args,
            "pos": str(m.start()),
            "end": str(rp + 1),
        })
    return results


def strip_shared_struct_union_blocks(body: str) -> str:
    """Mask out `__shared__ (union|struct) { ... } name;` bodies before scanning for local arrays."""
    out = list(body)
    for m in re.finditer(r"\b__shared__\s+(?:union|struct)\b[^{;]*\{", body):
        open_b = m.end() - 1
        close_b = find_matching_delim(body, open_b, "{", "}")
        if close_b > 0:
            semi = body.find(";", close_b)
            end = (semi + 1) if semi > 0 else (close_b + 1)
            for k in range(m.start(), end):
                if out[k] != "\n":
                    out[k] = " "
    return "".join(out)


def find_non_shared_local_arrays(body: str) -> List[str]:
    """Detect non-`__shared__` local stack arrays (LMEM spill risk on MTT S80)."""
    masked = strip_shared_struct_union_blocks(body)
    found: List[str] = []
    # Match statements like `float f[32];` or `uint32_t arr[4] = ...;`
    type_kw = r"(?:(?:unsigned|signed|const|volatile|short|long)\s+)*(?:float|double|int|int8_t|int16_t|int32_t|int64_t|uint8_t|uint16_t|uint32_t|uint64_t|size_t|half|__half|__half2|uint2|uint4|float2|float4|std::(?:int|uint)(?:8|16|32|64)_t|std::size_t)"
    pat = re.compile(rf"(?:^|[;{{}}\n])([^\n;{{}}]*\b{type_kw}\s+([A-Za-z_]\w*)\s*\[[^\]]+\][^;]*;)", re.M)
    for m in pat.finditer(masked):
        stmt = m.group(1).strip()
        if "__shared__" in stmt or "__constant__" in stmt or "static " in stmt or "constexpr " in stmt:
            continue
        if "*" in stmt.split("[")[0]:
            continue
        found.append(stmt)
    return found


def extract_block_after_regex(text: str, regex: str) -> Optional[Tuple[str, int, int]]:
    blocks = extract_all_blocks_after_regex(text, regex)
    return blocks[0] if blocks else None


def extract_all_blocks_after_regex(text: str, regex: str) -> List[Tuple[str, int, int]]:
    out: List[Tuple[str, int, int]] = []
    pos = 0
    pat = re.compile(regex)
    while pos < len(text):
        m = pat.search(text, pos)
        if not m:
            break
        brace = text.find("{", m.end() - 1)
        if brace < 0:
            break
        end = find_matching_delim(text, brace, "{", "}")
        if end < 0:
            break
        out.append((text[brace + 1 : end], m.start(), end + 1))
        pos = end + 1
    return out


# =============================================================================
# 5. Wave M5-B1 Static Auditor: `gdn_leap.hip`
# =============================================================================

def _extract_called_device_helpers(clean: str, kbody: str) -> Dict[str, str]:
    """Find `__device__` helper definitions called from `kbody` (e.g., `raw_fp16_*`)."""
    helpers: Dict[str, str] = {}
    called = set(re.findall(r"\b(raw_fp16_\w+)\s*\(", kbody))
    for fn in called:
        res = extract_function(clean, fn)
        if res is not None:
            helpers[fn] = res[0] + " {\n" + res[1] + "\n}"
    return helpers


def _check_launch_q8_dispatch(
    clean: str,
    fn_name: str,
    ptr_names: Tuple[str, ...],
    req_use_seqs: bool,
    req_inline_l2: bool,
) -> List[Violation]:
    vs: List[Violation] = []
    fn = extract_function(clean, fn_name)
    if fn is None:
        return [Violation("R1.1_LAUNCHER_MISSING", f"Missing host launcher `{fn_name}`")]
    _, body, _ = fn
    launches = extract_kernel_launches(body, "leap_q4_gdn_raw_fp16_head32_512_musa_kernel")
    # Filter to launches matching req_use_seqs (for step_seqs_fused which also has a single-seq fast path)
    matched: List[Tuple[List[str], Dict[str, str]]] = []
    for L in launches:
        targs = split_top_level(L["tpl"])
        u_seq = (len(targs) >= 1 and targs[0] == "true")
        if u_seq == req_use_seqs:
            matched.append((targs, L))
    if not matched:
        return [Violation("R1.1_LAUNCH_MISSING", f"`{fn_name}` does not launch head32_512 with USE_SEQS={req_use_seqs}")]

    has_true = False
    has_false = False
    for targs, L in matched:
        if len(targs) < 3:
            vs.append(
                Violation(
                    "R1.1_LAUNCH_MISSING_WRITE_Q8_ARG",
                    f"`{fn_name}` launches head32_512 with <{L['tpl']}> (missing explicit 3rd WRITE_Q8 template arg)",
                )
            )
            continue
        il2 = (targs[1] == "true")
        if il2 != req_inline_l2:
            vs.append(
                Violation(
                    "R1.1_LAUNCH_WRONG_INLINE_L2",
                    f"`{fn_name}` expected INLINE_L2_QK={req_inline_l2}, got <{L['tpl']}>",
                )
            )
        w8 = targs[2]
        if w8 == "true":
            has_true = True
        elif w8 == "false":
            has_false = True
        else:
            vs.append(Violation("R1.1_LAUNCH_NONBOOL_WRITE_Q8", f"`{fn_name}` non-literal WRITE_Q8 `{w8}`"))

        # Check branch polarity immediately preceding launch (catch inverted `if (out_xq) <.., false>`)
        lpos = int(L["pos"])
        ctx_before = body[max(0, lpos - 260) : lpos]
        ptr_pat = "|".join(re.escape(p) for p in ptr_names)
        # Look for closest `if (...)` / `else` guard
        last_else = ctx_before.rfind("else")
        m_pos_if = list(re.finditer(rf"\bif\s*\(\s*(?:{ptr_pat})\s*(?:!=\s*nullptr)?\s*\)", ctx_before))
        m_neg_if = list(re.finditer(rf"\bif\s*\(\s*(?:!\s*(?:{ptr_pat})|(?:{ptr_pat})\s*==\s*nullptr)\s*\)", ctx_before))
        pos_idx = m_pos_if[-1].start() if m_pos_if else -1
        neg_idx = m_neg_if[-1].start() if m_neg_if else -1
        # If positive `if (out_xq)` is closest and NOT followed by `else`, launch must be `true`.
        if pos_idx > max(neg_idx, last_else) and w8 == "false":
            vs.append(
                Violation(
                    "R1.1_LAUNCH_POLARITY_INVERTED",
                    f"`{fn_name}` appears to dispatch WRITE_Q8=false inside positive `{ptr_names}` branch!",
                )
            )
        if neg_idx > max(pos_idx, last_else) and w8 == "true":
            vs.append(
                Violation(
                    "R1.1_LAUNCH_POLARITY_INVERTED",
                    f"`{fn_name}` appears to dispatch WRITE_Q8=true inside null `{ptr_names}` branch!",
                )
            )

    if not (has_true and has_false):
        vs.append(
            Violation(
                "R1.1_LAUNCH_NOT_DUAL_DISPATCH",
                f"`{fn_name}` must explicitly dispatch BOTH WRITE_Q8=true and WRITE_Q8=false "
                f"(found true={has_true}, false={has_false})",
            )
        )
    # Must actually check one of ptr_names in the launcher body
    if not any(re.search(rf"\b{re.escape(p)}\b", body) for p in ptr_names):
        vs.append(Violation("R1.1_LAUNCH_NO_PTR_CHECK", f"`{fn_name}` does not reference {ptr_names}"))
    return vs


def audit_gdn_leap_m5b1(src: str) -> List[Violation]:
    vs: List[Violation] = []
    clean = strip_comments_preserve_lines(src)

    kfn = extract_function(clean, "leap_q4_gdn_raw_fp16_head32_512_musa_kernel", require_global=True)
    if kfn is None:
        return [Violation("R1.1_KERNEL_MISSING", "Missing `leap_q4_gdn_raw_fp16_head32_512_musa_kernel`")]
    khdr, kbody, kpos = kfn

    if not is_inside_musa_build_guard(clean, kpos):
        vs.append(Violation("R1.1_KERNEL_MUSA_GUARD", "head32_512 kernel is outside `#if defined(__MUSA_BUILD__)`"))
    if "leap_q4_gdn_raw_fp16_head32_512_musa_body<" in kbody:
        bfn = extract_function(clean, "leap_q4_gdn_raw_fp16_head32_512_musa_body", require_global=False)
        if bfn is not None:
            if not is_inside_musa_build_guard(clean, bfn[2]):
                vs.append(Violation("R1.1_KERNEL_MUSA_GUARD", "head32_512 body is outside `#if defined(__MUSA_BUILD__)`"))
            kbody = kbody + "\n" + bfn[1]

    # WRITE_Q8 stays the third parameter, even when the kernel supports fixed rows.
    m_tpl = re.search(r"template\s*<([^>]+)>", khdr)
    write_q8_param: Optional[str] = None
    if not m_tpl:
        vs.append(Violation("R1.1_TPL_MISSING", "head32_512 missing `template<...>` header"))
    else:
        tparams = split_top_level(m_tpl.group(1))
        if len(tparams) not in (3, 4):
            vs.append(Violation("R1.1_TPL_ARITY", f"expected three bool parameters and an optional row count: {tparams}"))
        else:
            if not all(re.fullmatch(r"bool\s+[A-Za-z_]\w*\s*=\s*false", p.strip()) for p in tparams[:2]):
                vs.append(Violation("R1.1_TPL_BOOL_DEFAULTS", "USE_SEQS and INLINE_L2_QK must default to false"))
            if len(tparams) == 4 and not re.fullmatch(r"int\s+[A-Za-z_]\w*\s*=\s*0", tparams[3].strip()):
                vs.append(Violation("R1.1_TPL_ROWS_DEFAULT", "the optional row count must default to dynamic (0)"))
            m_p3 = re.match(r"bool\s+([A-Za-z_]\w*)\s*=\s*true$", tparams[2].strip())
            if not m_p3:
                vs.append(
                    Violation(
                        "R1.1_TPL_WRITE_Q8_DEFAULT",
                        f"3rd template param must be `bool <NAME> = true`, got `{tparams[2]}`",
                    )
                )
            else:
                write_q8_param = m_p3.group(1)

    if write_q8_param is not None:
        q8_blks = extract_all_blocks_after_regex(kbody, rf"\bif\s+constexpr\s*\(\s*{re.escape(write_q8_param)}\s*\)")
        if not q8_blks:
            vs.append(
                Violation(
                    "R1.1_MISSING_IF_CONSTEXPR_WRITE_Q8",
                    f"Q8_1 writeback in head32_512 must be guarded by `if constexpr ({write_q8_param})`",
                )
            )
        else:
            q8_joined = "\n".join(b[0] for b in q8_blks)
            if "LeapQ8Block" not in q8_joined or "q8_1_quant" not in q8_joined:
                vs.append(
                    Violation(
                        "R1.1_Q8_BLOCK_INCOMPLETE",
                        "`if constexpr (WRITE_Q8)` block(s) must enclose LeapQ8Block & q8_1_quant",
                    )
                )
            if "out_p[" in q8_joined:
                vs.append(
                    Violation(
                        "R1.1_OUT_P_TRAPPED_IN_WRITE_Q8",
                        "`out_p[...]` store was mistakenly moved inside `if constexpr (WRITE_Q8)` (drops FP32 output!)",
                    )
                )
            quant_blks = [b[0] for b in q8_blks if "q8_1_quant" in b[0]]
            if quant_blks and not any(re.search(r"\bif\s*\([^)]*\bq8_p\b", qb) for qb in quant_blks):
                vs.append(
                    Violation(
                        "R1.1_Q8_MISSING_RUNTIME_NULL_GUARD",
                        "`if constexpr (WRITE_Q8)` quant block must keep runtime `q8_p` null guard",
                    )
                )
            # Mask out all `if constexpr (WRITE_Q8)` blocks and verify no `q8_1_quant` leaks outside
            chars = list(kbody)
            for _, bs, be in q8_blks:
                for idx in range(bs, be):
                    if chars[idx] != "\n":
                        chars[idx] = " "
            outside_q8 = "".join(chars)
            if "q8_1_quant" in outside_q8:
                vs.append(
                    Violation(
                        "R1.1_Q8_QUANT_OUTSIDE_CONSTEXPR",
                        "`q8_1_quant` still exists outside `if constexpr (WRITE_Q8)`!",
                    )
                )
            if "out_p[" not in outside_q8:
                vs.append(Violation("R1.1_OUT_P_MISSING", "Missing `out_p[...]` FP32 output store outside WRITE_Q8"))

    # --- R1.1: 3 host launch sites ---
    vs.extend(_check_launch_q8_dispatch(clean, "leap_q4_gdn_raw_fp16_decode_fused", ("out_xq",), False, False))
    vs.extend(_check_launch_q8_dispatch(clean, "leap_q4_gdn_raw_fp16_state_only_rN", ("out_xq",), False, True))
    vs.extend(_check_launch_q8_dispatch(clean, "leap_q4_gdn_raw_fp16_step_seqs_fused", ("out_q8",), True, False))

    # --- R1.2: 1-Pass unpack + __floats2half2_rn + 0-LMEM ---
    helpers = _extract_called_device_helpers(clean, kbody)
    lmem_kernel = find_non_shared_local_arrays(kbody)
    for hname, htxt in helpers.items():
        lmem_kernel.extend([f"{hname}: {x}" for x in find_non_shared_local_arrays(htxt)])
    # Also check any struct passed as return/param to helpers for embedded fixed arrays (e.g. `struct F8 { float f[8]; }`)
    for s_m in re.finditer(r"\bstruct\s+([A-Za-z_]\w*)\s*\{", clean):
        sname = s_m.group(1)
        if re.search(rf"\b{re.escape(sname)}\b", kbody):
            s_end = find_matching_delim(clean, s_m.end() - 1, "{", "}")
            if s_end > 0:
                s_body = clean[s_m.end() : s_end]
                if re.search(r"\bfloat\s+[A-Za-z_]\w*\s*\[\s*\d+\s*\]", s_body):
                    lmem_kernel.append(f"struct {sname} contains local float array")
    if lmem_kernel:
        vs.append(Violation("R1.2_LOCAL_ARRAY_LMEM", f"Non-shared local array(s) risk LMEM spill: {lmem_kernel[:3]}"))

    # Wave M10-A2: Real S80 ELF proved 32 live f00..f37 scalars in Wave M5-B1 pushed VGPR to 120-147 (1 CTA/MP).
    # Allow either Wave M5-B1 1-pass `raw_fp16_update8_dotq_from_f` (with strict 0-duplicate-unpack check)
    # OR Wave M10-A2 streaming `raw_fp16_dot8_decay` + `raw_fp16_update8_dotq` (which keeps float4 LDS + __floats2half2_rn + 0-ULP).
    uses_streaming_m10 = bool(
        re.search(r"\braw_fp16_dot8_decay\s*\(", kbody)
        and re.search(r"\braw_fp16_update8_dotq\s*\(", kbody)
    )
    if re.search(r"\braw_fp16_update8_dotq\s*\(", kbody) and not uses_streaming_m10:
        vs.append(
            Violation(
                "R1.2_LEGACY_2PASS_UPDATE_CALLED",
                "head32_512 calls `raw_fp16_update8_dotq(...)` without matching streaming `raw_fp16_dot8_decay(...)`!",
            )
        )

    # Combine kernel recurrence + called helpers to inspect unpack / fma / pack / float4
    combined_1pass = kbody + "\n" + "\n".join(helpers.values())

    # Identify pass-2 update/pack helpers strictly as helpers called AFTER `delta` computation
    # (never via naive substring matching like `"pack"` which false-matches `"unpack"`!).
    m_delta = re.search(r"\bconst\s+float\s+delta\s*=", kbody)
    after_delta_called: set = set()
    if m_delta is not None:
        after_delta_called = set(re.findall(r"\b(raw_fp16_\w+)\s*\(", kbody[m_delta.end() :]))
    update_helpers = [(hn, ht) for hn, ht in helpers.items() if hn in after_delta_called]

    # When using saved-scalar 1-pass helpers (not M10-A2 streaming), enforce 0 duplicate FP16 unpack / decay mul
    if not uses_streaming_m10:
        for hn, ht in update_helpers:
            if re.search(r"__half2float|__half22float2|__ushort_as_half", ht):
                vs.append(
                    Violation(
                        "R1.2_DUPLICATE_FP16_UNPACK",
                        f"Update helper `{hn}` still unpacks FP16 (must reuse decayed FP32 scalars from pass-1!)",
                    )
                )
            if re.search(r"\*\s*dc\b", ht):
                vs.append(
                    Violation(
                        "R1.2_DUPLICATE_DECAY_MUL",
                        f"Update helper `{hn}` still multiplies by `dc` (must reuse pre-decayed f0..f7!)",
                    )
                )

    # If inline inside kbody (no separate update helper), verify no `__half2float` after `delta`
    if m_delta is None:
        vs.append(Violation("R1.2_DELTA_MISSING", "Missing `delta` computation in head32_512"))
    elif not uses_streaming_m10:
        after_delta = kbody[m_delta.end() :]
        if re.search(r"__half2float|__half22float2|__ushort_as_half", after_delta):
            vs.append(
                Violation(
                    "R1.2_DUPLICATE_FP16_UNPACK_INLINE",
                    "FP16 unpack found after `delta` in head32_512 (duplicate 2nd pass!)",
                )
            )

    # Must NOT reverse FMA rounding order (`fmaf(..., dc, delta * ...)` or `fmaf(w..., dc, ...)`)
    if re.search(r"\bfmaf\s*\([^;]*\bdc\b\s*,\s*[^;]*\bdelta\s*\*", combined_1pass):
        vs.append(
            Violation(
                "R1.2_REVERSED_FMA_ORDER",
                "Reversed FMA `fmaf(..., dc, delta * k)` breaks 0-ULP! Must compute `fmaf(delta, k, f)`",
            )
        )
    if not re.search(r"\bfmaf\s*\(\s*delta\s*,", combined_1pass):
        vs.append(Violation("R1.2_MISSING_DELTA_FMA", "Missing `fmaf(delta, k, f)` update in 1-Pass path"))

    # Must use `__floats2half2_rn` and forbid scalar `__float2half_rn` shift-OR in 1-Pass update path
    pack_scope = ("\n".join(ht for _, ht in update_helpers)) if update_helpers else (kbody[m_delta.end() :] if m_delta else kbody)
    if "__floats2half2_rn" not in pack_scope:
        vs.append(
            Violation(
                "R1.2_MISSING_FLOATS2HALF2_RN",
                "State FP16 writeback must use `__floats2half2_rn` packing",
            )
        )
    if "__float2half_rn" in pack_scope:
        vs.append(
            Violation(
                "R1.2_SCALAR_FLOAT2HALF_RN_REMAINS",
                "Scalar `__float2half_rn` shift-OR packing remains in head32_512 update path (replace with `__floats2half2_rn`)",
            )
        )

    # --- R1.3: `float4` 128-bit LDS for k8/q8, register-retained `qk_val`, `s_warp[8..11]`, no tail sync ---
    if not re.search(r"\bfloat4\b", combined_1pass):
        vs.append(
            Violation(
                "R1.3_MISSING_FLOAT4_LDS",
                "1-Pass `k8`/`q8` loads must use `float4` 128-bit LDS vectorization",
            )
        )

    # INLINE_L2_QK must retain `qk_val` in register (no `qk_val = s_q[tid]` / `s_k[tid - kHeadDim]` re-read!)
    m_l2 = extract_block_after_regex(kbody, r"\bif\s+constexpr\s*\(\s*INLINE_L2_QK\s*\)")
    if m_l2 is None:
        vs.append(Violation("R1.3_INLINE_L2_MISSING", "Missing `if constexpr (INLINE_L2_QK)` block"))
    else:
        l2_txt = m_l2[0]
        if re.search(r"=\s*s_[qk]\s*\[", l2_txt):
            vs.append(
                Violation(
                    "R1.3_INLINE_L2_SMEM_REREAD",
                    "`INLINE_L2_QK` still re-reads `s_q`/`s_k` from SMEM instead of keeping `qk_val` in register",
                )
            )

    # RMSNorm isolation: must write `s_warp[8 + (tid >> 5)]` (or `(tid >> 5) + 8`), guarded by `tid < kHeadDim` (or `tid < 128`),
    # and sum `s_warp[8..11]` (NEVER `s_warp[0..3]`!).
    m_sout = re.search(r"s_out\s*\[\s*row\s*\]\s*=", kbody)
    if m_sout is None:
        vs.append(Violation("R1.3_SOUT_MISSING", "Missing `s_out[row] =` anchor in head32_512"))
    else:
        rmsnorm_tail = kbody[m_sout.end() :]
        # Forbid writing `s_warp[tid >> 5]` (clobbers s_warp[0..7]!)
        if re.search(r"s_warp\s*\[\s*tid\s*>>\s*5\s*\]\s*=", rmsnorm_tail):
            vs.append(
                Violation(
                    "R1.3_RMSNORM_WRITES_SWARP_0_7",
                    "RMSNorm still writes `s_warp[tid >> 5]` (WAR race with next-iter INLINE_L2_QK `s_warp[0..7]`!)",
                )
            )
        # Require writing `s_warp[8 + (tid >> 5)]` or `s_warp[(tid >> 5) + 8]`
        m_sw8 = re.search(
            r"s_warp\s*\[\s*(?:8\s*\+\s*\(?\s*tid\s*>>\s*5\s*\)?|\(?\s*tid\s*>>\s*5\s*\)?\s*\+\s*8)\s*\]\s*=",
            rmsnorm_tail,
        )
        if m_sw8 is None:
            vs.append(
                Violation(
                    "R1.3_RMSNORM_MISSING_SWARP_8_11_WRITE",
                    "RMSNorm must write `s_warp[8 + (tid >> 5)]` to physically isolate from `s_warp[0..7]`",
                )
            )
        else:
            # Verify `tid < kHeadDim` (or `tid < 128`) strictly guards this write (via enclosing `if (... tid < ...)`
            # block OR on the same `if (...)` statement — NEVER fooled by an unrelated ternary `(tid < kHeadDim) ?`!).
            sw8_pos = m_sw8.start()
            line_start = rmsnorm_tail.rfind("\n", 0, sw8_pos) + 1
            same_stmt = rmsnorm_tail[line_start : sw8_pos]
            tid_if_pat = r"\bif\s*\((?:[^()]|\([^()]*\))*\btid\s*<\s*(?:kHeadDim|128)\b(?:[^()]|\([^()]*\))*\)"
            guarded_same_if = bool(re.search(tid_if_pat, same_stmt))
            guarded_enclosing = False
            for _, bs, be in extract_all_blocks_after_regex(rmsnorm_tail, tid_if_pat):
                if bs <= sw8_pos < be:
                    guarded_enclosing = True
                    break
            if not (guarded_same_if or guarded_enclosing):
                vs.append(
                    Violation(
                        "R1.3_RMSNORM_SWARP8_OOB_NO_TID_GUARD",
                        "`s_warp[8 + (tid >> 5)] =` is NOT guarded by `tid < kHeadDim` (warps 8..15 OOB `s_warp[16..23]`!)",
                    )
                )
        # Require reading s_warp[8..11] and forbid reading s_warp[0..3] in RMSNorm
        for idx in (8, 9, 10, 11):
            if not re.search(rf"s_warp\s*\[\s*{idx}\s*\]", rmsnorm_tail):
                vs.append(
                    Violation(
                        "R1.3_RMSNORM_MISSING_SWARP_8_11_READ",
                        f"RMSNorm reduction must read `s_warp[{idx}]`",
                    )
                )
        if re.search(r"s_warp\s*\[\s*[0-3]\s*\]", rmsnorm_tail):
            vs.append(
                Violation(
                    "R1.3_RMSNORM_STILL_READS_SWARP_0_3",
                    "RMSNorm reduction still reads `s_warp[0..3]` instead of `s_warp[8..11]`",
                )
            )

    # Inter-iteration tail sync `if (t + 1 < rows) __syncthreads();` MUST be deleted!
    m_for_t = extract_block_after_regex(kbody, r"\bfor\s*\(\s*int\s+t\s*=\s*0\s*;\s*t\s*<\s*(?:rows|loop_rows)\s*;")
    if m_for_t is None:
        vs.append(Violation("R1.3_MAIN_LOOP_MISSING", "Missing `for (int t = 0; t < rows; ++t)` loop"))
    else:
        loop_txt = m_for_t[0]
        if re.search(r"if\s*\(\s*t\s*\+\s*1\s*<\s*(?:rows|loop_rows)\s*\)\s*(?:\{\s*)?__syncthreads\s*\(\s*\)", loop_txt):
            vs.append(
                Violation(
                    "R1.3_TAIL_SYNC_NOT_REMOVED",
                    "Inter-iteration `if (t + 1 < rows) __syncthreads()` was NOT removed after `s_warp[8..11]` isolation!",
                )
            )
        # Also catch unconditional `__syncthreads()` after `out_p[` / `leap_snap_of` at end of loop
        m_out_store = re.search(r"\bout_p\s*\[", loop_txt)
        if m_out_store and "__syncthreads()" in loop_txt[m_out_store.end() :]:
            vs.append(
                Violation(
                    "R1.3_EXTRA_SYNC_AFTER_OUT",
                    "Extra `__syncthreads()` remains after `out_p[...]` at end of `for (t)` loop",
                )
            )

    return vs


# =============================================================================
# 6. Wave M5-B2 Static Auditor: `imma_u4_experts.hip`
# =============================================================================

_TYPE_BYTES: Dict[str, int] = {
    "uint32_t": 4,
    "int32_t": 4,
    "unsigned int": 4,
    "unsigned": 4,
    "int": 4,
    "float": 4,
    "uint64_t": 8,
    "int64_t": 8,
    "double": 8,
    "uint16_t": 2,
    "int16_t": 2,
    "uint8_t": 1,
    "int8_t": 1,
}


def _eval_dim_r2(expr: str) -> Optional[int]:
    e = expr.strip()
    e = re.sub(r"\bkSxWords\b", "512", e)
    e = re.sub(r"\bkSubR\b", "2", e)
    e = re.sub(r"\bkMaxSlots\b", "16", e)
    e = re.sub(r"\bR\b", "2", e)
    if not re.fullmatch(r"[0-9\s\+\-\*\/\(\)]+", e):
        return None
    try:
        return int(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return None


def _estimate_decl_bytes_r2(decl: str) -> Optional[int]:
    """Compute byte size of a C scalar/array declaration for R==2."""
    d = decl.strip().rstrip(";").strip()
    # Match `<type> <name>[d1][d2]...`
    m = re.match(
        r"^(?:__shared__\s+)?(unsigned\s+int|unsigned|uint64_t|int64_t|uint32_t|int32_t|uint16_t|int16_t|uint8_t|int8_t|float|double|int)\s+[A-Za-z_]\w*((?:\s*\[[^\]]+\])+)$",
        d,
    )
    if not m:
        return None
    tname = re.sub(r"\s+", " ", m.group(1).strip())
    tb = _TYPE_BYTES.get(tname)
    if tb is None:
        return None
    prod = tb
    for dm in re.finditer(r"\[([^\]]+)\]", m.group(2)):
        v = _eval_dim_r2(dm.group(1))
        if v is None:
            return None
        prod *= v
    return prod


def _estimate_struct_or_union_bytes_r2(body: str, is_union: bool) -> int:
    """Recursively compute static byte footprint of a struct/union for R==2."""
    # Parse top-level members (nested struct/union or array decls)
    i, n = 0, len(body)
    sizes: List[int] = []
    cur: List[str] = []
    while i < n:
        m_nested = re.match(r"\s*(struct|union)\b[^{;]*\{", body[i:])
        if m_nested and not "".join(cur).strip():
            kind = m_nested.group(1)
            ob = i + m_nested.end() - 1
            cb = find_matching_delim(body, ob, "{", "}")
            if cb < 0:
                break
            semi = body.find(";", cb)
            end = (semi + 1) if semi > 0 else (cb + 1)
            sub_sz = _estimate_struct_or_union_bytes_r2(body[ob + 1 : cb], is_union=(kind == "union"))
            sizes.append(sub_sz)
            i = end
            continue
        ch = body[i]
        if ch == ";":
            stmt = "".join(cur).strip()
            cur = []
            if stmt:
                sz = _estimate_decl_bytes_r2(stmt)
                if sz is not None:
                    sizes.append(sz)
        else:
            cur.append(ch)
        i += 1
    if not sizes:
        return 0
    return max(sizes) if is_union else sum(sizes)


def _compute_dedup_kernel_smem_r2(kbody: str) -> Tuple[int, List[str]]:
    """Return (total_static_smem_bytes_for_R2, standalone_shared_decls)."""
    total = 0
    standalone: List[str] = []
    i, n = 0, len(kbody)
    for m in re.finditer(r"\b__shared__\b", kbody):
        pos = m.start()
        if pos < i:
            continue
        rest = kbody[m.end() :]
        m_agg = re.match(r"\s*(union|struct)\b[^{;]*\{", rest)
        if m_agg:
            kind = m_agg.group(1)
            ob = m.end() + m_agg.end() - 1
            cb = find_matching_delim(kbody, ob, "{", "}")
            if cb > 0:
                semi = kbody.find(";", cb)
                end = (semi + 1) if semi > 0 else (cb + 1)
                total += _estimate_struct_or_union_bytes_r2(kbody[ob + 1 : cb], is_union=(kind == "union"))
                i = end
                continue
        semi = kbody.find(";", pos)
        if semi > 0:
            decl = kbody[pos : semi + 1].strip()
            standalone.append(decl)
            sz = _estimate_decl_bytes_r2(decl)
            if sz is not None:
                total += sz
            i = semi + 1
    return total, standalone


def _check_env_default_off(clean: str, env_name: str) -> List[Violation]:
    """Verify env var exists and defaults to OFF when unset."""
    vs: List[Violation] = []
    m_env = re.search(rf'std::getenv\s*\(\s*"{re.escape(env_name)}"\s*\)|getenv\s*\(\s*"{re.escape(env_name)}"\s*\)', clean)
    if m_env is None:
        return [Violation("R2.3_ENV_MISSING", f"Missing env gate `{env_name}`")]
    # Grab enclosing statement/function snippet (~320 chars after getenv)
    ctx = clean[m_env.start() : min(len(clean), m_env.start() + 360)]
    # Catch classic default-ON mistakes: `!v || v[0] != '0'`, `return !e || ...`, `atoi(...) != 0` with `!e` returning true
    if re.search(r"!\s*[A-Za-z_]\w*\s*\|\|", ctx) or re.search(r"==\s*nullptr\s*\|\|", ctx) or re.search(r"if\s*\(\s*!\s*[A-Za-z_]\w*\s*\)\s*return\s+true", ctx):
        vs.append(
            Violation(
                "R2.3_ENV_DEFAULT_ON_BUG",
                f"`{env_name}` appears to default to ON when unset (must default OFF to protect baseline!)",
            )
        )
    # Require explicit opt-in check (e.g. `e && e[0] == '1'` or `e && std::atoi(e) == 1` / `!= 0`)
    if not re.search(r"&&\s*(?:\(?\s*[A-Za-z_]\w*\s*\[\s*0\s*\]\s*==\s*'1'|std::atoi|atoi|std::strcmp|strcmp|\*?[A-Za-z_]\w*\s*==\s*'1')", ctx) and not re.search(r"if\s*\(\s*!\s*[A-Za-z_]\w*\s*\)\s*return\s+false", ctx):
        vs.append(
            Violation(
                "R2.3_ENV_NO_EXPLICIT_OPT_IN",
                f"`{env_name}` must explicitly require opt-in (default OFF when unset)",
            )
        )
    return vs


def audit_dedup_inline_route_m5b2(src: str) -> List[Violation]:
    vs: List[Violation] = []
    clean = strip_comments_preserve_lines(src)

    # --- Inspect `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel` ---
    kfn = extract_function(clean, "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel", require_global=True)
    if kfn is None:
        return [Violation("R2.1_KERNEL_MISSING", "Missing `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel`")]
    _, kbody, _ = kfn

    # 0-LMEM check
    lmem = find_non_shared_local_arrays(kbody)
    if lmem:
        vs.append(Violation("R2.1_LOCAL_ARRAY_LMEM", f"Non-shared local arrays in dedup_gu: {lmem[:3]}"))

    # --- R2.1: `sm` union contains route workspace (`wb[2][8]` + `tv`), 0 standalone `__shared__` in INLINE_TOP8, SMEM <= 2,112 B ---
    m_sm = re.search(r"\b__shared__\s+union\s*\{", kbody)
    sm_union_body = ""
    if m_sm is None:
        vs.append(Violation("R2.1_SM_UNION_MISSING", "Missing `__shared__ union { ... } sm;` in dedup_gu"))
    else:
        sm_end = find_matching_delim(kbody, m_sm.end() - 1, "{", "}")
        if sm_end > 0:
            sm_union_body = kbody[m_sm.end() : sm_end]
            has_wb2 = bool(re.search(r"\buint64_t\s+[A-Za-z_]\w*\s*\[\s*2\s*\]\s*\[\s*8\s*\]", sm_union_body))
            has_tv = bool(re.search(r"\bfloat\s+[A-Za-z_]\w*\s*\[\s*(?:32|kMaxSlots|R\s*\*\s*8)\s*\]", sm_union_body))
            if not has_wb2:
                vs.append(
                    Violation(
                        "R2.1_UNION_MISSING_WB2X8",
                        "`sm` union must house double-buffered `uint64_t wb[2][8]` for INLINE_TOP8",
                    )
                )
            if not has_tv:
                vs.append(
                    Violation(
                        "R2.1_UNION_MISSING_TV",
                        "`sm` union must house `float tv[32|kMaxSlots]` for INLINE_TOP8",
                    )
                )

    smem_r2, _ = _compute_dedup_kernel_smem_r2(kbody)
    if smem_r2 > 2112:
        vs.append(
            Violation(
                "R2.1_SMEM_EXCEEDS_2112B",
                f"R==2 static SMEM is {smem_r2} B > 2,112 B (must have 0 B delta when INLINE_TOP8=true!)",
            )
        )

    m_inline = extract_block_after_regex(kbody, r"\bif\s+constexpr\s*\(\s*INLINE_TOP8\s*\)")
    if m_inline is None:
        vs.append(Violation("R2.1_INLINE_TOP8_BLOCK_MISSING", "Missing `if constexpr (INLINE_TOP8)` block"))
    else:
        it_txt, it_start, it_end = m_inline
        if "__shared__" in it_txt:
            vs.append(
                Violation(
                    "R2.1_STANDALONE_SHARED_IN_INLINE_TOP8",
                    "`if constexpr (INLINE_TOP8)` must NOT declare standalone `__shared__` (s_tv/s_e/s_wb) — move into `sm` union!",
                )
            )
        if re.search(r"\bs_e\b", it_txt):
            vs.append(
                Violation(
                    "R2.2_SE_ARRAY_REMAINS",
                    "`s_e` array remains in INLINE_TOP8 (replace with warp-shuffle softmax!)",
                )
            )

        # --- R2.2: Double-buffered `wb[j & 1]` with 1 sync/iter + 1 post-loop sync ---
        # Inspect the `R == 2` branch (and `else` branch if present)
        m_r2 = extract_block_after_regex(it_txt, r"\bif\s+constexpr\s*\(\s*R\s*==\s*2\s*\)")
        if m_r2 is None:
            vs.append(Violation("R2.2_R2_BRANCH_MISSING", "Missing `if constexpr (R == 2)` inside INLINE_TOP8"))
        else:
            r2_txt = m_r2[0]
            m_loop = extract_block_after_regex(r2_txt, r"\bfor\s*\(\s*int\s+j\s*=\s*0\s*;\s*j\s*<\s*8\s*;")
            if m_loop is None:
                vs.append(Violation("R2.2_TOP8_LOOP_MISSING", "Missing `for (int j = 0; j < 8; ++j)` in R==2 INLINE_TOP8"))
            else:
                loop_txt, _, loop_end = m_loop
                # Must index wb with `j & 1` or `j % 2`
                if not re.search(r"\[\s*(?:\(?\s*j\s*&\s*1\s*\)?|\(?\s*j\s*%\s*2\s*\)?|[A-Za-z_]\w*)\s*\]\s*\[", loop_txt) or not re.search(r"\bj\s*(?:&\s*1|%\s*2)\b", loop_txt):
                    vs.append(
                        Violation(
                            "R2.2_NO_DBLBUF_J_PARITY",
                            "R==2 Top-8 loop must double-buffer `wb` using `j & 1` (or `j % 2`)",
                        )
                    )
                n_loop_syncs = len(re.findall(r"__syncthreads\s*\(\s*\)", loop_txt))
                if n_loop_syncs != 1:
                    vs.append(
                        Violation(
                            "R2.2_LOOP_SYNC_COUNT_NOT_1",
                            f"R==2 Top-8 double-buffered loop must have EXACTLY 1 `__syncthreads()` per iter (found {n_loop_syncs})",
                        )
                    )
                # Post-loop sync before `if (b32 == 0 && a == 0)`
                after_loop = r2_txt[loop_end:]
                m_b0 = extract_block_after_regex(after_loop, r"\bif\s*\(\s*b32\s*==\s*0\s*&&\s*a\s*==\s*0\s*\)")
                if m_b0 is None:
                    vs.append(Violation("R2.2_B32_0_A_0_MISSING", "Missing `if (b32 == 0 && a == 0)` block in R==2 INLINE_TOP8"))
                else:
                    b0_txt, b0_start, b0_end = m_b0
                    between_loop_and_b0 = after_loop[:b0_start]
                    if "__syncthreads()" not in between_loop_and_b0:
                        vs.append(
                            Violation(
                                "R2.2_MISSING_POST_LOOP_SYNC",
                                "Missing post-loop `__syncthreads()` after `for (j < 8)` before `b32 == 0 && a == 0` / `s_ti` reads!",
                            )
                        )

                    # Warp-shuffle softmax in `b32 == 0 && a == 0`:
                    # Must use __shfl_xor_sync with offsets 1, 2, 4 in STRICT 1 -> 2 -> 4 order!
                    shfl_offs = [
                        int(m.group(1))
                        for m in re.finditer(r"__shfl_xor_sync\s*\([^,]+,\s*[^,]+,\s*(\d+)", b0_txt)
                    ]
                    if shfl_offs != [1, 2, 4]:
                        vs.append(
                            Violation(
                                "R2.2_WARP_SOFTMAX_ORDER",
                                f"Warp softmax must use `__shfl_xor_sync` in exact `1 -> 2 -> 4` tree order for 0-ULP (found {shfl_offs})",
                            )
                        )
                    if "6.103515625e-5f" not in b0_txt:
                        vs.append(
                            Violation(
                                "R2.2_SOFTMAX_FLOOR_MISSING",
                                "Warp softmax must preserve `6.103515625e-5f` floor in `fmaxf(..., 6.103515625e-5f)`",
                            )
                        )
                    if "d_ids[" not in b0_txt or "d_wts[" not in b0_txt:
                        vs.append(
                            Violation(
                                "R2.2_MISSING_DIDS_DWTS_WRITE",
                                "`if (b32 == 0 && a == 0)` must write both `d_ids[...]` and `d_wts[...]`",
                            )
                        )

                    # Convergent WAR barrier after `d_ids`/`d_wts` writes and BEFORE `sm.sx` writes!
                    # Legal positions:
                    #   (a) inside `if (b32 == 0 && a == 0)` AFTER the `d_wts[...]` store AND outside any `if (lt < 8)` block, OR
                    #   (b) after `if (b32 == 0 && a == 0)` inside `r2_txt` / `it_txt`, OR
                    #   (c) between `it_end` and first `sm.sx` write (only if inside `if constexpr (INLINE_TOP8)` or unconditional).
                    # Check (a): strip `if (lt < 8) { ... }` inside b0_txt, check `__syncthreads()` after last `d_wts[`!
                    last_dwts = max(b0_txt.rfind("d_wts["), b0_txt.rfind("d_ids["))
                    # Mask out `if (... lt < 8 ...) { ... }` to detect divergent sync inside `lt < 8`!
                    b0_masked = list(b0_txt)
                    for m_lt in re.finditer(r"\bif\s*\([^)]*\blt\s*<\s*8\b[^)]*\)\s*\{", b0_txt):
                        ob = m_lt.end() - 1
                        cb = find_matching_delim(b0_txt, ob, "{", "}")
                        if cb > 0:
                            inner_lt = b0_txt[ob + 1 : cb]
                            if "__syncthreads()" in inner_lt:
                                vs.append(
                                    Violation(
                                        "R2.2_DIVERGENT_SYNC_IN_LT8",
                                        "Convergent `__syncthreads()` MUST NOT be placed inside divergent `if (lt < 8)`!",
                                    )
                                )
                            for k in range(ob, cb + 1):
                                b0_masked[k] = " "
                    b0_unmasked_after = "".join(b0_masked)[last_dwts:] if last_dwts >= 0 else ""
                    sync_in_b0_tail = "__syncthreads()" in b0_unmasked_after
                    sync_after_b0_in_r2 = "__syncthreads()" in after_loop[b0_end:]
                    sync_after_r2_in_it = "__syncthreads()" in it_txt[m_r2[2] :]
                    if not (sync_in_b0_tail or sync_after_b0_in_r2 or sync_after_r2_in_it):
                        vs.append(
                            Violation(
                                "R2.2_MISSING_SM_RT_TO_SX_WAR_SYNC",
                                "Missing convergent `__syncthreads()` after `b32 == 0 && a == 0` writes `d_ids`/`d_wts` "
                                "(other warps will clobber `sm.rt.tv` with `sm.sx`!)",
                            )
                        )

    # --- R2.3: Env gate (default OFF) + standalone helper + protect `imma_launch_moe_dedup_rN` ---
    vs.extend(_check_env_default_off(clean, "HERD_MUSA_MOE_DEDUP_INLINE_ROUTE"))

    lfn = extract_function(clean, "imma_launch_moe_dedup_rN")
    if lfn is None:
        vs.append(Violation("R2.3_LAUNCHER_MISSING", "Missing `imma_launch_moe_dedup_rN`"))
        return vs
    _, lbody, _ = lfn

    # FORBID direct `<..., true>` inside `imma_launch_moe_dedup_rN` body (protects `musa_wave_l5_dedup_lmhead_test.py:726`)!
    for gl in extract_kernel_launches(lbody, "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel"):
        targs = split_top_level(gl["tpl"])
        if len(targs) >= 3 and targs[2] == "true":
            vs.append(
                Violation(
                    "R2.3_DIRECT_INLINE_TOP8_IN_DEDUP_LAUNCHER",
                    f"`imma_launch_moe_dedup_rN` directly launches `<{gl['tpl']}>` with INLINE_TOP8=true "
                    "(violates `musa_wave_l5_dedup_lmhead_test.py:726` — must delegate to a standalone helper!)",
                )
            )

    # Find standalone helper launching `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, *, true>`
    # Scan all launches of dedup_gu across the entire file with 3rd arg == `true`
    helper_candidates: List[Tuple[str, str]] = []
    for fn_m in re.finditer(r"(?:static\s+inline|inline\s+static|static)\s+void\s+([A-Za-z_]\w*)\s*\(", clean):
        fname = fn_m.group(1)
        if fname == "imma_launch_moe_dedup_rN":
            continue
        ef = extract_function(clean, fname)
        if ef is None:
            continue
        _, fbody, _ = ef
        gu_true = [
            L
            for L in extract_kernel_launches(fbody, "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel")
            if len(split_top_level(L["tpl"])) >= 3 and split_top_level(L["tpl"])[2] == "true"
        ]
        if gu_true:
            helper_candidates.append((fname, fbody))

    if not helper_candidates:
        vs.append(
            Violation(
                "R2.3_STANDALONE_INLINE_HELPER_MISSING",
                "Missing standalone helper function launching `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, *, true>`",
            )
        )
    else:
        called_helpers = [
            (fn, fb) for fn, fb in helper_candidates if re.search(rf"\b{re.escape(fn)}\s*(?:<[^>]*>)?\s*\(", lbody)
        ]
        if not called_helpers:
            vs.append(
                Violation(
                    "R2.3_INLINE_HELPER_NOT_CALLED",
                    f"Standalone inline helper(s) {[x[0] for x in helper_candidates]} never called from `imma_launch_moe_dedup_rN`",
                )
            )
        else:
            hname, hbody = called_helpers[0]
            m_call = re.search(rf"\b{re.escape(hname)}\s*(?:<([^>]*)>)?\s*\(", lbody)
            assert m_call is not None
            call_tpl_arg = (m_call.group(1) or "").strip()

            # Check if helper call sits inside a compile-time `if constexpr (R == 2)` block
            in_constexpr_r2 = False
            for _, bs, be in extract_all_blocks_after_regex(lbody, r"\bif\s+constexpr\s*\([^)]*\bR\s*==\s*2\b[^)]*\)"):
                if bs <= m_call.start() < be:
                    in_constexpr_r2 = True
                    break

            # Helper must pass router logits & d_ids/d_wts (not `nullptr, 0`), cover both HAS_SHARED true & false,
            # and NEVER cause dead R==4/8 template instantiations of INLINE_TOP8=true!
            h_launches = extract_kernel_launches(hbody, "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel")
            has_sh_t = has_sh_f = False
            for hl in h_launches:
                targs = split_top_level(hl["tpl"])
                if len(targs) < 3 or targs[2] != "true":
                    continue
                if targs[0] != "2":
                    # Allowed ONLY if call site passes `<2>` explicitly OR is enclosed in `if constexpr (R == 2)`!
                    if not (call_tpl_arg == "2" or in_constexpr_r2):
                        vs.append(
                            Violation(
                                "R2.3_DEAD_INSTANTIATION_NON_CONSTEXPR_R2",
                                f"Helper `{hname}` instantiates `<{hl['tpl']}>` from runtime `if (R == 2)` "
                                f"(forces 4 dead R=4/8 INLINE_TOP8=true kernel instantiations — use `if constexpr (R == 2)` or `<2, *, true>`!)",
                            )
                        )
                if targs[1] == "true":
                    has_sh_t = True
                elif targs[1] == "false":
                    has_sh_f = True
                # Check args pass rl / n_expert / d_ids / d_wts (not `nullptr, 0`)
                args = split_top_level(hl["args"])
                if len(args) >= 5 and (args[1] == "nullptr" or args[2] == "0" or args[4] == "nullptr"):
                    vs.append(
                        Violation(
                            "R2.3_HELPER_NULL_ROUTER_ARGS",
                            f"Inline helper `{hname}` passes null router args ({args[1:5]}) to INLINE_TOP8=true kernel!",
                        )
                    )
            if not (has_sh_t and has_sh_f):
                vs.append(
                    Violation(
                        "R2.3_HELPER_MISSING_SHARED_VARIANTS",
                        f"Standalone helper `{hname}` must dispatch both HAS_SHARED=true and HAS_SHARED=false",
                    )
                )

            # In `imma_launch_moe_dedup_rN`:
            # 1) Helper call must be gated by `R == 2` and `do_inline_route` and env gate.
            # 2) When helper is taken, `imma_u4_route_top8_batch_kernel` MUST be skipped (mutual exclusion!).
            before_call = lbody[: m_call.start()]
            if not re.search(r"\bR\s*==\s*2\b", before_call):
                vs.append(
                    Violation(
                        "R2.3_HELPER_NOT_GATED_BY_R2",
                        f"Call to `{hname}` in `imma_launch_moe_dedup_rN` must be gated by `R == 2`",
                    )
                )
            if "do_inline_route" not in before_call:
                vs.append(
                    Violation(
                        "R2.3_HELPER_NOT_GATED_BY_DO_INLINE",
                        f"Call to `{hname}` must be gated by `do_inline_route`",
                    )
                )
            # Check mutual exclusion between helper call and `imma_u4_route_top8_batch_kernel`!
            # Either helper is in `if (use_inline_top8) { helper(); } else { if (do_inline_route) route_top8...; gu_false...; }`
            # or `if (do_inline_route && !use_inline_top8) route_top8...`.
            m_pre = re.search(r"\bimma_u4_route_top8_batch_kernel\s*<<<", lbody)
            if m_pre is None:
                vs.append(
                    Violation(
                        "R2.3_PREROUTE_FALLBACK_DELETED",
                        "Default OFF fallback `imma_u4_route_top8_batch_kernel` was deleted from `imma_launch_moe_dedup_rN`!",
                    )
                )
            else:
                if m_pre.start() < m_call.start():
                    # Pre-route appears BEFORE helper call: verify pre-route is negated by inline flag or in an `else`
                    pre_ctx = lbody[max(0, m_pre.start() - 220) : m_pre.start()]
                    if not re.search(r"!\s*[A-Za-z_]\w*inline\w*|\belse\b", pre_ctx, re.I):
                        vs.append(
                            Violation(
                                "R2.3_DOUBLE_ROUTE_LAUNCH",
                                "`imma_u4_route_top8_batch_kernel` runs unconditionally BEFORE inline helper (double routing!)",
                            )
                        )
                else:
                    # Helper appears BEFORE pre-route: verify an `else` separates them (mutually exclusive!)
                    between = lbody[m_call.end() : m_pre.start()]
                    if not re.search(r"\belse\b", between):
                        vs.append(
                            Violation(
                                "R2.3_DOUBLE_ROUTE_LAUNCH",
                                "Inline helper and `imma_u4_route_top8_batch_kernel` lack `else` mutual exclusion (double routing!)",
                            )
                        )

    return vs


# =============================================================================
# 7. Two Stylistically Distinct Golden C++ Implementations (Meta-QA 0-FP)
# =============================================================================

GOLDEN_GDN_STYLE_A = r'''
#if defined(__MUSA_BUILD__)
__device__ __forceinline__ float raw_fp16_dot8_decay_save(
    uint4 w, float dc, const float* __restrict__ k8,
    float& f0, float& f1, float& f2, float& f3,
    float& f4, float& f5, float& f6, float& f7) {
    const float4 ka = reinterpret_cast<const float4*>(k8)[0];
    const float4 kb = reinterpret_cast<const float4*>(k8)[1];
    f0 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.x & 0xffffu))) * dc;
    f1 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.x >> 16))) * dc;
    f2 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.y & 0xffffu))) * dc;
    f3 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.y >> 16))) * dc;
    f4 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.z & 0xffffu))) * dc;
    f5 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.z >> 16))) * dc;
    f6 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.w & 0xffffu))) * dc;
    f7 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.w >> 16))) * dc;
    float p = f0 * ka.x;
    p = fmaf(f1, ka.y, p); p = fmaf(f2, ka.z, p); p = fmaf(f3, ka.w, p);
    p = fmaf(f4, kb.x, p); p = fmaf(f5, kb.y, p); p = fmaf(f6, kb.z, p); p = fmaf(f7, kb.w, p);
    return p;
}

__device__ __forceinline__ uint4 raw_fp16_update8_dotq_from_f(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7,
    float delta, const float* __restrict__ k8, const float* __restrict__ q8, float& o_acc) {
    const float4 ka = reinterpret_cast<const float4*>(k8)[0];
    const float4 kb = reinterpret_cast<const float4*>(k8)[1];
    const float4 qa = reinterpret_cast<const float4*>(q8)[0];
    const float4 qb = reinterpret_cast<const float4*>(q8)[1];
    const float n0 = fmaf(delta, ka.x, f0);
    const float n1 = fmaf(delta, ka.y, f1);
    const float n2 = fmaf(delta, ka.z, f2);
    const float n3 = fmaf(delta, ka.w, f3);
    const float n4 = fmaf(delta, kb.x, f4);
    const float n5 = fmaf(delta, kb.y, f5);
    const float n6 = fmaf(delta, kb.z, f6);
    const float n7 = fmaf(delta, kb.w, f7);
    o_acc = fmaf(n0, qa.x, o_acc); o_acc = fmaf(n1, qa.y, o_acc);
    o_acc = fmaf(n2, qa.z, o_acc); o_acc = fmaf(n3, qa.w, o_acc);
    o_acc = fmaf(n4, qb.x, o_acc); o_acc = fmaf(n5, qb.y, o_acc);
    o_acc = fmaf(n6, qb.z, o_acc); o_acc = fmaf(n7, qb.w, o_acc);
    uint4 out_w;
    const __half2 h01 = __floats2half2_rn(n0, n1);
    const __half2 h23 = __floats2half2_rn(n2, n3);
    const __half2 h45 = __floats2half2_rn(n4, n5);
    const __half2 h67 = __floats2half2_rn(n6, n7);
    out_w.x = *reinterpret_cast<const unsigned*>(&h01);
    out_w.y = *reinterpret_cast<const unsigned*>(&h23);
    out_w.z = *reinterpret_cast<const unsigned*>(&h45);
    out_w.w = *reinterpret_cast<const unsigned*>(&h67);
    return out_w;
}

template <bool USE_SEQS = false, bool INLINE_L2_QK = false, bool WRITE_Q8 = true>
__global__ void __launch_bounds__(512) leap_q4_gdn_raw_fp16_head32_512_musa_kernel(
    const float* __restrict__ qkv, const float* __restrict__ decay, const float* __restrict__ share,
    float* __restrict__ state_fp16, SeqBatch seqs, float* __restrict__ out,
    const float* __restrict__ z_base, std::size_t z_row_stride, const float* __restrict__ o_norm,
    void* __restrict__ out_q8, int k_heads, int v_heads, int rows_in,
    float eps, bool output_sigmoid, float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps_in) {
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_warp[16];
    for (int t = 0; t < rows; ++t) {
        float qk_val = 0.0f;
        if (tid < kHeadDim) {
            qk_val = qkv_t[hk * kHeadDim + tid];
            if constexpr (!INLINE_L2_QK) s_q[tid] = qk_val;
        } else if (tid < 2 * kHeadDim) {
            qk_val = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
            if constexpr (!INLINE_L2_QK) s_k[tid - kHeadDim] = qk_val;
        } else if (tid < 3 * kHeadDim) {
            s_v[tid - 2 * kHeadDim] = qkv_t[(2 * k_heads + h) * kHeadDim + (tid - 2 * kHeadDim)];
        }
        if constexpr (INLINE_L2_QK) {
            float sq = qk_val * qk_val;
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            if ((tid & 31) == 0 && tid < 2 * kHeadDim) s_warp[tid >> 5] = sq;
            __syncthreads();
            if (tid < kHeadDim) {
                const float ss = (s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]);
                s_q[tid] = qk_val * rsqrtf(ss + eps) * (1.0f / sqrtf(float(kHeadDim)));
            } else if (tid < 2 * kHeadDim) {
                const float ss = (s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]);
                s_k[tid - kHeadDim] = qk_val * rsqrtf(ss + eps);
            }
            __syncthreads();
        } else {
            __syncthreads();
        }
        float a0, a1, a2, a3, a4, a5, a6, a7;
        float b0, b1, b2, b3, b4, b5, b6, b7;
        float c0, c1, c2, c3, c4, c5, c6, c7;
        float d0, d1, d2, d3, d4, d5, d6, d7;
        float pred = raw_fp16_dot8_decay_save(s0, dc, s_k + k_off0, a0, a1, a2, a3, a4, a5, a6, a7)
                   + raw_fp16_dot8_decay_save(s1, dc, s_k + k_off1, b0, b1, b2, b3, b4, b5, b6, b7)
                   + raw_fp16_dot8_decay_save(s2, dc, s_k + k_off2, c0, c1, c2, c3, c4, c5, c6, c7)
                   + raw_fp16_dot8_decay_save(s3, dc, s_k + k_off3, d0, d1, d2, d3, d4, d5, d6, d7);
        pred += __shfl_xor_sync(0xffffffffu, pred, 1);
        pred += __shfl_xor_sync(0xffffffffu, pred, 2);
        const float delta = (s_v[row] - pred) * sh;
        float o = 0.0f;
        s0 = raw_fp16_update8_dotq_from_f(a0, a1, a2, a3, a4, a5, a6, a7, delta, s_k + k_off0, s_q + k_off0, o);
        s1 = raw_fp16_update8_dotq_from_f(b0, b1, b2, b3, b4, b5, b6, b7, delta, s_k + k_off1, s_q + k_off1, o);
        s2 = raw_fp16_update8_dotq_from_f(c0, c1, c2, c3, c4, c5, c6, c7, delta, s_k + k_off2, s_q + k_off2, o);
        s3 = raw_fp16_update8_dotq_from_f(d0, d1, d2, d3, d4, d5, d6, d7, delta, s_k + k_off3, s_q + k_off3, o);
        if (g == 0) s_out[row] = o;
        __syncthreads();
        const float o_val = (tid < kHeadDim) ? s_out[tid] : 0.0f;
        if (tid < kHeadDim) {
            float o_sq = o_val * o_val;
            for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
            if ((tid & 31) == 0) s_warp[8 + (tid >> 5)] = o_sq;
        }
        __syncthreads();
        float val = 0.0f;
        if (tid < kHeadDim) {
            const float sum = (s_warp[8] + s_warp[9]) + (s_warp[10] + s_warp[11]);
            val = o_val * rsqrtf(sum / float(kHeadDim) + eps) * o_norm[tid] * dev_output_gate(z_val, output_sigmoid);
            out_p[out_base + tid] = val;
        }
        if constexpr (WRITE_Q8) {
            if (q8_p) {
                auto* blocks = static_cast<LeapQ8Block*>(q8_p) + out_base / 32;
                const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                blocks[tid >> 5].qs[tid & 31] = q_i;
            }
        }
        if (float* dst_snap = leap_snap_of(snap_state_h, snap_stride, snaps, t)) {
            uint4* snp = reinterpret_cast<uint4*>(dst_snap) + std::size_t(row) * 16u;
            snp[g] = s0;
        }
    }
}

void leap_q4_gdn_raw_fp16_decode_fused(void* out_xq) {
    if (out_xq != nullptr) {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, true><<<v_heads, 512, 0, st>>>(a);
    } else {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, false><<<v_heads, 512, 0, st>>>(a);
    }
}

void leap_q4_gdn_raw_fp16_state_only_rN(void* out_xq) {
    if (out_xq != nullptr) {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, true><<<v_heads, 512, 0, st>>>(a);
    } else {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, false><<<v_heads, 512, 0, st>>>(a);
    }
}

void leap_q4_gdn_raw_fp16_step_seqs_fused(void* out_q8) {
    if (out_q8 != nullptr) {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(a);
    } else {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(a);
    }
}
#endif
'''

GOLDEN_GDN_STYLE_B = r'''
#if defined(__MUSA_BUILD__)
struct RawFp16Octet { float x0, x1, x2, x3, x4, x5, x6, x7; };

__device__ __forceinline__ RawFp16Octet raw_fp16_unpack_decay_dot(uint4 w, float dc, const float4* k4, float& dot_out) {
    RawFp16Octet r;
    const float4 k0 = k4[0], k1 = k4[1];
    r.x0 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.x & 0xffffu))) * dc;
    r.x1 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.x >> 16))) * dc;
    r.x2 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.y & 0xffffu))) * dc;
    r.x3 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.y >> 16))) * dc;
    r.x4 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.z & 0xffffu))) * dc;
    r.x5 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.z >> 16))) * dc;
    r.x6 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.w & 0xffffu))) * dc;
    r.x7 = __half2float(__ushort_as_half(static_cast<unsigned short>(w.w >> 16))) * dc;
    float p = r.x0 * k0.x;
    p = fmaf(r.x1, k0.y, p); p = fmaf(r.x2, k0.z, p); p = fmaf(r.x3, k0.w, p);
    p = fmaf(r.x4, k1.x, p); p = fmaf(r.x5, k1.y, p); p = fmaf(r.x6, k1.z, p); p = fmaf(r.x7, k1.w, p);
    dot_out += p;
    return r;
}

__device__ __forceinline__ uint4 raw_fp16_step8_pack_h2(RawFp16Octet f, float delta, const float4* k4, const float4* q4, float& o_acc) {
    const float4 k0 = k4[0], k1 = k4[1], q0 = q4[0], q1 = q4[1];
    const float n0 = fmaf(delta, k0.x, f.x0), n1 = fmaf(delta, k0.y, f.x1);
    const float n2 = fmaf(delta, k0.z, f.x2), n3 = fmaf(delta, k0.w, f.x3);
    const float n4 = fmaf(delta, k1.x, f.x4), n5 = fmaf(delta, k1.y, f.x5);
    const float n6 = fmaf(delta, k1.z, f.x6), n7 = fmaf(delta, k1.w, f.x7);
    o_acc = fmaf(n0, q0.x, o_acc); o_acc = fmaf(n1, q0.y, o_acc);
    o_acc = fmaf(n2, q0.z, o_acc); o_acc = fmaf(n3, q0.w, o_acc);
    o_acc = fmaf(n4, q1.x, o_acc); o_acc = fmaf(n5, q1.y, o_acc);
    o_acc = fmaf(n6, q1.z, o_acc); o_acc = fmaf(n7, q1.w, o_acc);
    uint4 out_w;
    __half2 p0 = __floats2half2_rn(n0, n1), p1 = __floats2half2_rn(n2, n3);
    __half2 p2 = __floats2half2_rn(n4, n5), p3 = __floats2half2_rn(n6, n7);
    out_w.x = *reinterpret_cast<const unsigned*>(&p0);
    out_w.y = *reinterpret_cast<const unsigned*>(&p1);
    out_w.z = *reinterpret_cast<const unsigned*>(&p2);
    out_w.w = *reinterpret_cast<const unsigned*>(&p3);
    return out_w;
}

template <bool USE_SEQS = false, bool INLINE_L2_QK = false, bool EMIT_Q8 = true>
__global__ void __launch_bounds__(512) leap_q4_gdn_raw_fp16_head32_512_musa_kernel(int dummy) {
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_warp[16];
    for (int t = 0; t < rows; ++t) {
        float qk_val = 0.0f;
        if (tid < kHeadDim) qk_val = qkv_t[hk * kHeadDim + tid];
        else if (tid < 2 * kHeadDim) qk_val = qkv_t[(hk + k_heads) * kHeadDim + (tid - kHeadDim)];
        else if (tid < 3 * kHeadDim) s_v[tid - 2 * kHeadDim] = qkv_t[(2 * k_heads + h) * kHeadDim + (tid - 2 * kHeadDim)];
        if constexpr (INLINE_L2_QK) {
            float sq = qk_val * qk_val;
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            if ((tid & 31) == 0 && tid < 2 * kHeadDim) s_warp[tid >> 5] = sq;
            __syncthreads();
            if (tid < kHeadDim) s_q[tid] = qk_val * rsqrtf((s_warp[0] + s_warp[1]) + (s_warp[2] + s_warp[3]) + eps) * inv_d;
            else if (tid < 2 * kHeadDim) s_k[tid - kHeadDim] = qk_val * rsqrtf((s_warp[4] + s_warp[5]) + (s_warp[6] + s_warp[7]) + eps);
            __syncthreads();
        } else {
            if (tid < kHeadDim) s_q[tid] = qk_val;
            else if (tid < 2 * kHeadDim) s_k[tid - kHeadDim] = qk_val;
            __syncthreads();
        }
        float pred = 0.0f;
        RawFp16Octet f0 = raw_fp16_unpack_decay_dot(s0, dc, reinterpret_cast<const float4*>(s_k + k_off0), pred);
        RawFp16Octet f1 = raw_fp16_unpack_decay_dot(s1, dc, reinterpret_cast<const float4*>(s_k + k_off1), pred);
        RawFp16Octet f2 = raw_fp16_unpack_decay_dot(s2, dc, reinterpret_cast<const float4*>(s_k + k_off2), pred);
        RawFp16Octet f3 = raw_fp16_unpack_decay_dot(s3, dc, reinterpret_cast<const float4*>(s_k + k_off3), pred);
        const float delta = (s_v[row] - pred) * sh;
        float o = 0.0f;
        s0 = raw_fp16_step8_pack_h2(f0, delta, reinterpret_cast<const float4*>(s_k + k_off0), reinterpret_cast<const float4*>(s_q + k_off0), o);
        s1 = raw_fp16_step8_pack_h2(f1, delta, reinterpret_cast<const float4*>(s_k + k_off1), reinterpret_cast<const float4*>(s_q + k_off1), o);
        s2 = raw_fp16_step8_pack_h2(f2, delta, reinterpret_cast<const float4*>(s_k + k_off2), reinterpret_cast<const float4*>(s_q + k_off2), o);
        s3 = raw_fp16_step8_pack_h2(f3, delta, reinterpret_cast<const float4*>(s_k + k_off3), reinterpret_cast<const float4*>(s_q + k_off3), o);
        if (g == 0) s_out[row] = o;
        __syncthreads();
        const float o_val = (tid < 128) ? s_out[tid] : 0.0f;
        float o_sq = o_val * o_val;
        for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);
        if ((tid & 31) == 0 && tid < 128) s_warp[(tid >> 5) + 8] = o_sq;
        __syncthreads();
        float val = 0.0f;
        if (tid < kHeadDim) {
            const float sum = (s_warp[8] + s_warp[9]) + (s_warp[10] + s_warp[11]);
            val = o_val * rsqrtf(sum / float(kHeadDim) + eps) * o_norm[tid];
            out_p[out_base + tid] = val;
        }
        if constexpr (EMIT_Q8) {
            if (q8_p != nullptr) {
                auto* blocks = static_cast<LeapQ8Block*>(q8_p) + out_base / 32;
                const std::int8_t q_i = strata::kernels::q8_1_quant(val, d_q, amax);
                blocks[tid >> 5].qs[tid & 31] = q_i;
            }
        }
    }
}

void leap_q4_gdn_raw_fp16_decode_fused(void* out_xq) {
    if (!out_xq) {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, false><<<v_heads, 512, 0, st>>>(0);
    } else {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, true><<<v_heads, 512, 0, st>>>(0);
    }
}

void leap_q4_gdn_raw_fp16_state_only_rN(void* out_xq) {
    if (out_xq) {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, true><<<v_heads, 512, 0, st>>>(0);
    } else {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, false><<<v_heads, 512, 0, st>>>(0);
    }
}

void leap_q4_gdn_raw_fp16_step_seqs_fused(void* out_q8) {
    if (out_q8) {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(0);
    } else {
        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(0);
    }
}
#endif
'''

GOLDEN_DEDUP_STYLE_A = r'''
static bool musa_moe_dedup_inline_route_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("HERD_MUSA_MOE_DEDUP_INLINE_ROUTE");
        return e && e[0] == '1';
    }();
    return enabled;
}

template <int R, bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, R == 2 ? 4 : 3)
imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel(const void* const* d_slots_layer, const float* rl, int n_expert,
                                              int32_t* d_ids, float* d_wts, const uint32_t* x_u32) {
    constexpr int kSubR = (R == 2) ? 2 : 4;
    constexpr int kSxWords = (R == 2) ? 512 : (kSubR * 512);
    constexpr int kMaxSlots = R * 8;
    __shared__ union {
        uint32_t sx[kSxWords];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
        struct {
            uint64_t wb[2][8];
            float tv[32];
        } rt;
    } sm;
    __shared__ int32_t s_ti[kMaxSlots];

    if (!is_sh) {
        if constexpr (INLINE_TOP8) {
            if constexpr (R <= 4) {
                if (tid < kMaxSlots) s_ti[tid] = -1;
                if constexpr (R == 2) {
                    const int grp = tid >> 7;
                    const int lt = tid & 127;
                    for (int j = 0; j < 8; ++j) {
                        uint64_t best = mx2(k0, k1);
                        if ((lt & 31) == 0) sm.rt.wb[j & 1][grp * 4 + (lt >> 5)] = best;
                        __syncthreads();
                        const uint64_t win = mx2(mx2(sm.rt.wb[j & 1][grp * 4 + 0], sm.rt.wb[j & 1][grp * 4 + 1]),
                                                 mx2(sm.rt.wb[j & 1][grp * 4 + 2], sm.rt.wb[j & 1][grp * 4 + 3]));
                        const int win_id = 255 - int(win & 0xFFu);
                        if (lt == 0) s_ti[grp * 8 + j] = win_id;
                        if (lt == win_id) { sm.rt.tv[grp * 8 + j] = v0; k0 = 0ULL; }
                        if (lt + 128 == win_id) { sm.rt.tv[grp * 8 + j] = v1; k1 = 0ULL; }
                    }
                    __syncthreads();
                    if (b32 == 0 && a == 0) {
                        if (lt < 8) {
                            const float e = __expf(sm.rt.tv[grp * 8 + lt] - sm.rt.tv[grp * 8]);
                            float sum = e;
                            sum += __shfl_xor_sync(0xffu, sum, 1);
                            sum += __shfl_xor_sync(0xffu, sum, 2);
                            sum += __shfl_xor_sync(0xffu, sum, 4);
                            const float denom = fmaxf(sum, 6.103515625e-5f);
                            d_ids[grp * 8 + lt] = s_ti[grp * 8 + lt];
                            d_wts[grp * 8 + lt] = e / denom;
                        }
                        __syncthreads();
                    }
                }
            }
        } else {
            if (tid < kMaxSlots) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
            __syncthreads();
        }
    }
    sm.sx[tid] = x_u32[tid];
}

static inline void imma_launch_moe_dedup_gu_inline_r2(const void* const* d_slots_layer,
                                                      const ImmaU4InlineRoute* inline_route,
                                                      bool run_sh_gu, int y_gu, cudaStream_t st) {
    if (run_sh_gu) {
        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, true, true><<<dim3(16, y_gu), 256, 0, st>>>(
            d_slots_layer, inline_route->rl, inline_route->n_expert,
            inline_route->d_ids, inline_route->d_wts, cx.x_u32);
    } else {
        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
            d_slots_layer, inline_route->rl, inline_route->n_expert,
            inline_route->d_ids, inline_route->d_wts, cx.x_u32);
    }
}

template <int R>
static inline void imma_launch_moe_dedup_rN(const void* const* d_slots_layer,
                                            const ImmaU4InlineRoute* inline_route,
                                            bool do_inline_route, bool run_sh_gu, cudaStream_t st) {
    const int y_gu = run_sh_gu ? (rr + 1) : rr;
    if constexpr (R == 2) {
        if (do_inline_route && musa_moe_dedup_inline_route_enabled()) {
            imma_launch_moe_dedup_gu_inline_r2(d_slots_layer, inline_route, run_sh_gu, y_gu, st);
        } else {
            if (do_inline_route) {
                imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(
                    inline_route->rl, inline_route->n_expert, inline_route->d_ids, inline_route->d_wts);
            }
            imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, false><<<dim3(16, y_gu), 256, 0, st>>>(
                d_slots_layer, nullptr, 0, const_cast<int32_t*>(ids_use), nullptr, cx.x_u32);
        }
    } else {
        if (do_inline_route) {
            imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(
                inline_route->rl, inline_route->n_expert, inline_route->d_ids, inline_route->d_wts);
        }
        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, false><<<dim3(16, y_gu), 256, 0, st>>>(
            d_slots_layer, nullptr, 0, const_cast<int32_t*>(ids_use), nullptr, cx.x_u32);
    }
}
'''

GOLDEN_DEDUP_STYLE_B = r'''
static bool env_inline_route_on() noexcept {
    const char* v = getenv("HERD_MUSA_MOE_DEDUP_INLINE_ROUTE");
    if (!v) return false;
    return std::atoi(v) == 1;
}

template <int R, bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, R == 2 ? 4 : 3)
imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel(const void* const* d_slots_layer, const float* rl, int n_expert,
                                              int32_t* d_ids, float* d_wts, const uint32_t* x_u32) {
    constexpr int kSubR = (R == 2) ? 2 : 4;
    constexpr int kSxWords = (R == 2) ? 512 : (kSubR * 512);
    constexpr int kMaxSlots = R * 8;
    __shared__ union {
        uint32_t sx[kSxWords];
        struct {
            unsigned int sp_g[kSubR * 32];
            unsigned int sp_u[kSubR * 32];
        } sp;
        struct {
            uint64_t buf[2][8];
            float vals[kMaxSlots];
        } route_tmp;
    } sm;
    __shared__ int32_t s_ti[kMaxSlots];

    if (!is_sh) {
        if constexpr (INLINE_TOP8) {
            if constexpr (R <= 4) {
                if constexpr (R == 2) {
                    for (int j = 0; j < 8; ++j) {
                        const int p = j % 2;
                        if ((lt & 31) == 0) sm.route_tmp.buf[p][grp * 4 + (lt >> 5)] = best;
                        __syncthreads();
                        const uint64_t win = sm.route_tmp.buf[p][grp * 4 + 0];
                        if (lt == 0) s_ti[grp * 8 + j] = win_id;
                        if (lt == win_id) { sm.route_tmp.vals[grp * 8 + j] = v0; k0 = 0ULL; }
                    }
                    __syncthreads();
                    if (b32 == 0 && a == 0) {
                        const float e = (lt < 8) ? __expf(sm.route_tmp.vals[grp * 8 + lt] - sm.route_tmp.vals[grp * 8]) : 0.0f;
                        float s = e + __shfl_xor_sync(0xffffffffu, e, 1);
                        s = s + __shfl_xor_sync(0xffffffffu, s, 2);
                        s = s + __shfl_xor_sync(0xffffffffu, s, 4);
                        if (lt < 8) {
                            const float denom = fmaxf(s, 6.103515625e-5f);
                            d_ids[grp * 8 + lt] = s_ti[grp * 8 + lt];
                            d_wts[grp * 8 + lt] = e / denom;
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
    sm.sx[tid] = x_u32[tid];
}

static void launch_dedup_r2_inline_top8(const void* const* d_slots_layer,
                                        const ImmaU4InlineRoute* inline_route,
                                        bool run_sh_gu, int y_gu, cudaStream_t st) {
    if (run_sh_gu) {
        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, true, true><<<dim3(16, y_gu), 256, 0, st>>>(
            d_slots_layer, inline_route->rl, inline_route->n_expert,
            inline_route->d_ids, inline_route->d_wts, cx.x_u32);
    } else {
        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, true><<<dim3(16, y_gu), 256, 0, st>>>(
            d_slots_layer, inline_route->rl, inline_route->n_expert,
            inline_route->d_ids, inline_route->d_wts, cx.x_u32);
    }
}

template <int R>
static inline void imma_launch_moe_dedup_rN(const void* const* d_slots_layer,
                                            const ImmaU4InlineRoute* inline_route,
                                            bool do_inline_route, bool run_sh_gu, cudaStream_t st) {
    const bool use_inline_r2 = (R == 2) && do_inline_route && env_inline_route_on();
    if (do_inline_route && !use_inline_r2) {
        imma_u4_route_top8_batch_kernel<<<unsigned(n), 256, 0, st>>>(
            inline_route->rl, inline_route->n_expert, inline_route->d_ids, inline_route->d_wts);
    }
    if (use_inline_r2) {
        launch_dedup_r2_inline_top8(d_slots_layer, inline_route, run_sh_gu, y_gu, st);
    } else {
        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, false><<<dim3(16, y_gu), 256, 0, st>>>(
            d_slots_layer, nullptr, 0, const_cast<int32_t*>(ids_use), nullptr, cx.x_u32);
    }
}
'''


# =============================================================================
# 8. Test Cases (CCT Matrix, Adversarial Counterexamples, Meta-QA, Live Audit)
# =============================================================================

class TestWaveM5B_GDN1PassAndDedupInlineRoute(unittest.TestCase):
    """Comprehensive Adversarial TDD & CCT Suite for Wave M5-B."""

    # -------------------------------------------------------------------------
    # Module 1: Compact Table-Driven CCT Matrix (22 rows >= 18)
    # -------------------------------------------------------------------------
    def test_01_cct_matrix_gdn_and_dedup_0ulp_and_zero_hazard(self) -> None:
        # Part A: GDN head32_512 (12 constrained combinations)
        # Tuple: (id, rows, inline_l2, write_q8, snaps, out_sig, profile, req_subset)
        gdn_cct_rows = [
            ("G01_b2_state_only_norm",     2, True,  False, 1, False, "normal",    ("R1.3", "R1.2", "R1.1", "R1.4")),
            ("G02_b2_state_only_q8_snap3", 2, True,  True,  3, True,  "ulp_tie",   ("R1.3", "R1.2", "R1.1", "R1.4")),
            ("G03_b1_decode_q8_on",        1, False, True,  0, False, "normal",    ("R1.2", "R1.1", "R1.4")),
            ("G04_b1_state_only_q8_off",   1, True,  False, 1, True,  "subnormal", ("R1.3", "R1.2", "R1.1", "R1.4")),
            ("G05_b4_window_inline_q8",    4, True,  True,  5, False, "normal",    ("R1.3", "R1.2", "R1.1", "R1.4")),
            ("G06_b4_window_noq8_snap2",   4, True,  False, 2, True,  "ulp_tie",   ("R1.3", "R1.2", "R1.1", "R1.4")),
            ("G07_b2_subnormal_no_l2",     2, False, False, 3, False, "subnormal", ("R1.3", "R1.2", "R1.1", "R1.4")),
            ("G08_b2_neg_zero_l2_q8",      2, True,  True,  2, True,  "neg_zero",  ("R1.3", "R1.2", "R1.1", "R1.4")),
            ("G09_b2_fp16_sat_l2_noq8",    2, True,  False, 1, False, "fp16_sat",  ("R1.3", "R1.2", "R1.1", "R1.4")),
            ("G10_b4_fp16_sat_q8_on",      4, False, True,  9, True,  "fp16_sat",  ("R1.3", "R1.2", "R1.1", "R1.4")),
            ("G11_b2_all_zero_l2_q8",      2, True,  True,  0, False, "all_zero",  ("R1.3", "R1.2", "R1.1", "R1.4")),
            ("G12_b4_all_zero_noq8",       4, False, False, 15, True, "all_zero",  ("R1.3", "R1.2", "R1.1", "R1.4")),
        ]
        for idx, (cid, rows, il2, wq8, snaps, osig, prof, _reqs) in enumerate(gdn_cct_rows):
            with self.subTest(case=cid):
                inp = _make_gdn_inputs(prof, rows, seed=101 + idx)
                ref = _sim_gdn_head32_512(
                    inp, rows=rows, inline_l2_qk=il2, write_q8=wq8,
                    snaps=snaps, output_sigmoid=osig, mode="ref_2pass",
                )
                new = _sim_gdn_head32_512(
                    inp, rows=rows, inline_l2_qk=il2, write_q8=wq8,
                    snaps=snaps, output_sigmoid=osig, mode="new_1pass",
                )
                # 0-ULP bit-exact state, out, snaps, and q8!
                self.assertEqual(new["state_u16"], ref["state_u16"], f"{cid}: state_fp16 0-ULP mismatch")
                self.assertEqual(new["out_bits"], ref["out_bits"], f"{cid}: out_p 0-ULP mismatch")
                self.assertEqual(new["snaps"], ref["snaps"], f"{cid}: snap_state 0-ULP mismatch")
                self.assertEqual(new["q8"], ref["q8"], f"{cid}: Q8_1 mismatch")
                if not wq8:
                    self.assertTrue(all(x is None for x in new["q8"]), f"{cid}: WRITE_Q8=false touched q8!")
                else:
                    self.assertTrue(all(x is not None for x in new["q8"]), f"{cid}: WRITE_Q8=true missed q8!")
                # Verify inter-iteration sync savings: strictly rows - 1 fewer barriers!
                self.assertEqual(
                    ref["sync_count"] - new["sync_count"],
                    rows - 1,
                    f"{cid}: expected {rows - 1} fewer __syncthreads() (ref={ref['sync_count']}, new={new['sync_count']})",
                )

        # Part B: Dedup INLINE_TOP8 + Env Dispatch (10 constrained combinations -> total 22 rows!)
        # Tuple: (id, R, n, has_shared, do_inline, env_on, profile, expect_helper, expect_preroute)
        dedup_cct_rows = [
            ("D01_r2_env1_distinct",       2, 2, True,  True,  1, "distinct",               True,  False),
            ("D02_r2_env1_tie_break",      2, 2, False, True,  1, "tie_break_equal_logits", True,  False),
            ("D03_r2_env1_neg_floor",      2, 2, True,  True,  1, "neg_extreme_floor",      True,  False),
            ("D04_r2_env1_dup_tokens",     2, 2, True,  True,  1, "dup_across_tokens",      True,  False),
            ("D05_r2_env1_all_zero",       2, 2, False, True,  1, "all_zero_logits",        True,  False),
            ("D06_r2_env1_ulp_softmax",    2, 2, True,  True,  1, "ulp_softmax_order",      True,  False),
            ("D07_r2_env0_default_off",    2, 2, True,  True,  0, "distinct",               False, True),
            ("D08_r2_env1_no_inline_flag", 2, 2, True,  False, 1, "distinct",               False, False),
            ("D09_r4_env1_stays_preroute", 4, 3, True,  True,  1, "tie_break_equal_logits", False, True),
            ("D10_r8_env1_stays_preroute", 8, 8, True,  True,  1, "distinct",               False, True),
        ]
        for idx, (cid, R, n, has_sh, do_in, env_on, prof, exp_helper, exp_pre) in enumerate(dedup_cct_rows):
            with self.subTest(case=cid):
                disp = _sim_dedup_launcher_dispatch(
                    R=R, do_inline_route=do_in, env_inline_route=env_on, has_shared=has_sh
                )
                self.assertEqual(disp["inline_helper_called"], exp_helper, f"{cid}: inline helper dispatch mismatch")
                self.assertEqual(disp["preroute_launched"], exp_pre, f"{cid}: preroute dispatch mismatch")
                self.assertFalse(
                    disp["inline_helper_called"] and disp["preroute_launched"],
                    f"{cid}: double routing (both preroute & inline helper)!",
                )
                if R in (2, 4):
                    logits = _make_router_logits(prof, n, 256, seed=307 + idx)
                    ref = _sim_dedup_inline_top8(logits, R=R, n=n, mode="ref_singlebuf")
                    new = _sim_dedup_inline_top8(logits, R=R, n=n, mode="new_dblbuf")
                    self.assertEqual(new["d_ids"], ref["d_ids"], f"{cid}: d_ids mismatch (tie-break!)")
                    self.assertEqual(new["d_wts_bits"], ref["d_wts_bits"], f"{cid}: d_wts 0-ULP mismatch")
                    self.assertEqual(new["loop_plus_post_syncs"], 9, f"{cid}: expected 8+1=9 syncs")
                    self.assertEqual(ref["loop_plus_post_syncs"], 16, f"{cid}: ref baseline should be 16 syncs")
                    if R == 2:
                        self.assertEqual(new["static_smem_bytes"], 2112, f"{cid}: R==2 SMEM must stay 2,112 B")
                    if prof == "tie_break_equal_logits":
                        # Verify tie-break strictly chose the 8 smallest IDs from {0,1,3,12,50,70,128,130,135,200}
                        self.assertEqual(new["d_ids"][:8], [0, 1, 3, 12, 50, 70, 128, 130])

    # -------------------------------------------------------------------------
    # Module 2: 10 Constructive Adversarial Counterexamples (>= 8 required)
    # -------------------------------------------------------------------------
    def test_02_adversarial_counterexamples_falsify_shortcuts(self) -> None:
        # CE01: GDN RMSNorm still writes s_warp[0..3] after deleting tail sync -> WAR hazard on t=0 -> t=1!
        inp2 = _make_gdn_inputs("normal", rows=2, seed=701)
        with self.assertRaises(SmemWarHazardError, msg="CE01 failed to catch s_warp[0..3] WAR hazard!"):
            _sim_gdn_head32_512(
                inp2, rows=2, inline_l2_qk=True, write_q8=False, snaps=0, output_sigmoid=False,
                mode="new_1pass", bug_swarp03_no_tail_sync=True,
            )

        # CE02: GDN RMSNorm writes s_warp[8 + (tid >> 5)] WITHOUT `tid < kHeadDim` guard -> OOB s_warp[16..23]!
        with self.assertRaises(SmemOobError, msg="CE02 failed to catch s_warp[16..23] OOB write!"):
            _sim_gdn_head32_512(
                inp2, rows=1, inline_l2_qk=True, write_q8=False, snaps=0, output_sigmoid=False,
                mode="new_1pass", bug_swarp8_no_tid_guard=True,
            )

        # CE03: `WRITE_Q8=false` accidentally drops `out_p` FP32 output writeback!
        ref_ce3 = _sim_gdn_head32_512(
            inp2, rows=2, inline_l2_qk=True, write_q8=False, snaps=0, output_sigmoid=False, mode="ref_2pass"
        )
        bug_ce3 = _sim_gdn_head32_512(
            inp2, rows=2, inline_l2_qk=True, write_q8=False, snaps=0, output_sigmoid=False,
            mode="new_1pass", bug_write_q8_false_drops_out=True,
        )
        self.assertNotEqual(bug_ce3["out_bits"], ref_ce3["out_bits"], "CE03 must falsify dropped out_p!")
        self.assertTrue(all(b == 0 for row in bug_ce3["out_bits"] for b in row))

        # CE04: Host launcher passes `out_xq != nullptr` but wrongly invokes `WRITE_Q8=false`!
        ref_ce4 = _sim_gdn_head32_512(
            inp2, rows=2, inline_l2_qk=True, write_q8=True, snaps=0, output_sigmoid=False, mode="ref_2pass"
        )
        bug_ce4 = _sim_gdn_head32_512(
            inp2, rows=2, inline_l2_qk=True, write_q8=True, snaps=0, output_sigmoid=False,
            mode="new_1pass", bug_host_misroute_q8_false=True,
        )
        self.assertNotEqual(bug_ce4["q8"], ref_ce4["q8"], "CE04 must falsify misrouted WRITE_Q8=false!")
        self.assertTrue(all(x is None for x in bug_ce4["q8"]))

        # CE05: Reversed FMA `fmaf(w, dc, delta * k)` vs `fmaf(delta, k, f32(w * dc))` breaks 0-ULP!
        inp_tie = _make_gdn_inputs("ulp_tie", rows=2, seed=705)
        ref_ce5 = _sim_gdn_head32_512(
            inp_tie, rows=2, inline_l2_qk=True, write_q8=False, snaps=0, output_sigmoid=False, mode="ref_2pass"
        )
        bug_ce5 = _sim_gdn_head32_512(
            inp_tie, rows=2, inline_l2_qk=True, write_q8=False, snaps=0, output_sigmoid=False,
            mode="new_1pass", bug_reverse_fma_order=True,
        )
        self.assertNotEqual(
            bug_ce5["out_bits"], ref_ce5["out_bits"],
            "CE05 must demonstrate real >=1 ULP drift when FMA order is reversed!",
        )

        # CE06: Standalone s_tv/s_e/s_wb in INLINE_TOP8 blows R==2 SMEM budget (> 2,112 B)!
        logits2 = _make_router_logits("distinct", n=2, n_expert=256, seed=706)
        bug_ce6 = _sim_dedup_inline_top8(logits2, R=2, n=2, mode="new_dblbuf", bug_extra_smem=True)
        self.assertGreater(bug_ce6["static_smem_bytes"], 2112, "CE06 must exceed 2,112 B SMEM!")

        # CE07: Missing convergent `__syncthreads()` after `b32 == 0 && a == 0` -> `sm.rt.tv -> sm.sx` WAR clobber!
        with self.assertRaises(SmemWarHazardError, msg="CE07 failed to catch sm.rt.tv -> sm.sx WAR hazard!"):
            _sim_dedup_inline_top8(
                logits2, R=2, n=2, mode="new_dblbuf", bug_missing_war_sync_before_sx=True
            )

        # CE08: Single-buffered `wb` with only 1 sync/iter -> WAR hazard on j=0 -> j=1!
        with self.assertRaises(SmemWarHazardError, msg="CE08 failed to catch single-buffer wb 1-sync WAR!"):
            _sim_dedup_inline_top8(
                logits2, R=2, n=2, mode="new_dblbuf", bug_single_buf_1sync=True
            )

        # CE09: Missing post-loop `__syncthreads()` after 8 double-buffered iters -> RAW hazard on s_ti!
        with self.assertRaises(SmemRawHazardError, msg="CE09 failed to catch missing post-loop s_ti RAW hazard!"):
            _sim_dedup_inline_top8(
                logits2, R=2, n=2, mode="new_dblbuf", bug_missing_post_loop_sync=True
            )

        # CE10: Unbalanced 4->2->1 warp softmax breaks 0-ULP AND missing 6.103515625e-5f floor breaks underflow!
        logits_ord = _make_router_logits("ulp_softmax_order", n=2, n_expert=256, seed=710)
        ref_ord = _sim_dedup_inline_top8(logits_ord, R=2, n=2, mode="ref_singlebuf")
        bug_ord = _sim_dedup_inline_top8(logits_ord, R=2, n=2, mode="new_dblbuf", bug_softmax_order_421=True)
        self.assertNotEqual(
            bug_ord["d_wts_bits"], ref_ord["d_wts_bits"],
            "CE10a must falsify 4->2->1 warp softmax breaking 0-ULP against ((e0+e1)+(e2+e3))+((e4+e5)+(e6+e7))!",
        )
        # Also test missing floor when all expf terms sum below 6.103515625e-5f (via direct subnormal sum check)
        # In practice when max logit is finite, exp(0)=1, so test extreme NaN/underflow floor witness directly:
        sub_sum = f32(1e-6)
        with_floor = f32_div(sub_sum, max(sub_sum, f32(6.103515625e-5)))
        no_floor = f32_div(sub_sum, sub_sum)
        self.assertNotEqual(f32_bits(with_floor), f32_bits(no_floor), "CE10b floor must bound sub-floor sums!")

    # -------------------------------------------------------------------------
    # Module 3: Meta-QA 0-FP Check (2 Stylistically Distinct Golden Samples)
    # -------------------------------------------------------------------------
    def test_03_meta_qa_two_golden_styles_zero_false_positives(self) -> None:
        self.assertEqual(audit_gdn_leap_m5b1(GOLDEN_GDN_STYLE_A), [], "GDN Golden Style A had false positives!")
        self.assertEqual(audit_gdn_leap_m5b1(GOLDEN_GDN_STYLE_B), [], "GDN Golden Style B had false positives!")
        self.assertEqual(audit_dedup_inline_route_m5b2(GOLDEN_DEDUP_STYLE_A), [], "Dedup Golden Style A had false positives!")
        self.assertEqual(audit_dedup_inline_route_m5b2(GOLDEN_DEDUP_STYLE_B), [], "Dedup Golden Style B had false positives!")

    # -------------------------------------------------------------------------
    # Module 4: Meta-QA 0-FN Check (23 Single-Point Mutants -> 100% Kill!)
    # -------------------------------------------------------------------------
    def test_04_meta_qa_23_single_point_mutants_100pct_killed(self) -> None:
        gdn_mutants: List[Tuple[str, str, str, str]] = [
            (
                "M01_drop_write_q8_tparam",
                "template <bool USE_SEQS = false, bool INLINE_L2_QK = false, bool WRITE_Q8 = true>",
                "template <bool USE_SEQS = false, bool INLINE_L2_QK = false>",
                "R1.1_TPL_ARITY",
            ),
            (
                "M02_drop_if_constexpr_write_q8",
                "if constexpr (WRITE_Q8) {",
                "if (true) {",
                "R1.1_MISSING_IF_CONSTEXPR_WRITE_Q8",
            ),
            (
                "M03_trap_out_p_in_write_q8",
                "out_p[out_base + tid] = val;\n        }\n        if constexpr (WRITE_Q8) {",
                "}\n        if constexpr (WRITE_Q8) {\n            out_p[out_base + tid] = val;",
                "R1.1_OUT_P_TRAPPED_IN_WRITE_Q8",
            ),
            (
                "M04_state_only_no_dual_dispatch",
                "    if (out_xq != nullptr) {\n        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, true><<<v_heads, 512, 0, st>>>(a);\n    } else {\n        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true, false><<<v_heads, 512, 0, st>>>(a);\n    }",
                "    leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, true><<<v_heads, 512, 0, st>>>(a);",
                "R1.1_LAUNCH_MISSING_WRITE_Q8_ARG",
            ),
            (
                "M05_decode_fused_inverted_polarity",
                "    if (out_xq != nullptr) {\n        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, true><<<v_heads, 512, 0, st>>>(a);\n    } else {\n        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, false><<<v_heads, 512, 0, st>>>(a);\n    }",
                "    if (out_xq != nullptr) {\n        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, false><<<v_heads, 512, 0, st>>>(a);\n    } else {\n        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<false, false, true><<<v_heads, 512, 0, st>>>(a);\n    }",
                "R1.1_LAUNCH_POLARITY_INVERTED",
            ),
            (
                "M06_step_seqs_missing_dual_dispatch",
                "    if (out_q8 != nullptr) {\n        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(a);\n    } else {\n        leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, false><<<dim3(v_heads, seqs.n), 512, 0, st>>>(a);\n    }",
                "    leap_q4_gdn_raw_fp16_head32_512_musa_kernel<true, false, true><<<dim3(v_heads, seqs.n), 512, 0, st>>>(a);",
                "R1.1_LAUNCH_NOT_DUAL_DISPATCH",
            ),
            (
                "M07_local_stack_array_lmem",
                "float a0, a1, a2, a3, a4, a5, a6, a7;",
                "float f_lmem[32]; float a0, a1, a2, a3, a4, a5, a6, a7;",
                "R1.2_LOCAL_ARRAY_LMEM",
            ),
            (
                "M08_duplicate_fp16_unpack_in_update",
                "const float n0 = fmaf(delta, ka.x, f0);",
                "const float n0 = fmaf(delta, ka.x, __half2float(__ushort_as_half(0)) * dc);",
                "R1.2_DUPLICATE_FP16_UNPACK",
            ),
            (
                "M09_reversed_fma_order",
                "const float n0 = fmaf(delta, ka.x, f0);",
                "const float n0 = fmaf(f0, dc, delta * ka.x);",
                "R1.2_REVERSED_FMA_ORDER",
            ),
            (
                "M10_scalar_float2half_rn_instead_of_h2",
                "const __half2 h01 = __floats2half2_rn(n0, n1);\n    const __half2 h23 = __floats2half2_rn(n2, n3);\n    const __half2 h45 = __floats2half2_rn(n4, n5);\n    const __half2 h67 = __floats2half2_rn(n6, n7);",
                "out_w.x = __half_as_ushort(__float2half_rn(n0)) | (__half_as_ushort(__float2half_rn(n1)) << 16);",
                "R1.2_MISSING_FLOATS2HALF2_RN",
            ),
            (
                "M11_rmsnorm_writes_swarp03_and_reads_03",
                "if ((tid & 31) == 0) s_warp[8 + (tid >> 5)] = o_sq;",
                "if ((tid & 31) == 0) s_warp[tid >> 5] = o_sq;",
                "R1.3_RMSNORM_WRITES_SWARP_0_7",
            ),
            (
                "M12_rmsnorm_swarp8_no_tid_guard_oob",
                "        if (tid < kHeadDim) {\n            float o_sq = o_val * o_val;\n            for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);\n            if ((tid & 31) == 0) s_warp[8 + (tid >> 5)] = o_sq;\n        }",
                "        const float o_val2 = o_val;\n        float o_sq = o_val2 * o_val2;\n        for (int off = 16; off > 0; off >>= 1) o_sq += __shfl_xor_sync(0xffffffffu, o_sq, off);\n        if ((tid & 31) == 0) s_warp[8 + (tid >> 5)] = o_sq;",
                "R1.3_RMSNORM_SWARP8_OOB_NO_TID_GUARD",
            ),
            (
                "M13_tail_sync_left_behind",
                "            snp[g] = s0;\n        }\n    }",
                "            snp[g] = s0;\n        }\n        if (t + 1 < rows) __syncthreads();\n    }",
                "R1.3_TAIL_SYNC_NOT_REMOVED",
            ),
            (
                "M14_inline_l2_rereads_smem",
                "if constexpr (INLINE_L2_QK) {\n            float sq = qk_val * qk_val;",
                "if constexpr (INLINE_L2_QK) {\n            qk_val = s_q[tid];\n            float sq = qk_val * qk_val;",
                "R1.3_INLINE_L2_SMEM_REREAD",
            ),
        ]
        for mname, old, new, exp_code in gdn_mutants:
            with self.subTest(mutant=mname):
                self.assertIn(old, GOLDEN_GDN_STYLE_A, f"{mname}: anchor missing in Golden")
                mutated = GOLDEN_GDN_STYLE_A.replace(old, new, 1)
                vs = audit_gdn_leap_m5b1(mutated)
                codes = [v.code for v in vs]
                self.assertIn(exp_code, codes, f"{mname} escaped audit! Got codes={codes}")

        # M15..M22: 8 Dedup single-point mutants
        dedup_mutants: List[Tuple[str, str, str, str]] = [
            (
                "M15_standalone_shared_in_inline_top8",
                "if (tid < kMaxSlots) s_ti[tid] = -1;",
                "__shared__ float s_tv[32];\n                if (tid < kMaxSlots) s_ti[tid] = -1;",
                "R2.1_STANDALONE_SHARED_IN_INLINE_TOP8",
            ),
            (
                "M16_single_buf_wb_no_j_parity",
                "sm.rt.wb[j & 1][grp * 4 + (lt >> 5)] = best;\n                        __syncthreads();\n                        const uint64_t win = mx2(mx2(sm.rt.wb[j & 1][grp * 4 + 0], sm.rt.wb[j & 1][grp * 4 + 1]),\n                                                 mx2(sm.rt.wb[j & 1][grp * 4 + 2], sm.rt.wb[j & 1][grp * 4 + 3]));",
                "sm.rt.wb[0][grp * 4 + (lt >> 5)] = best;\n                        __syncthreads();\n                        const uint64_t win = mx2(mx2(sm.rt.wb[0][grp * 4 + 0], sm.rt.wb[0][grp * 4 + 1]),\n                                                 mx2(sm.rt.wb[0][grp * 4 + 2], sm.rt.wb[0][grp * 4 + 3]));",
                "R2.2_NO_DBLBUF_J_PARITY",
            ),
            (
                "M17_loop_still_has_2_syncs",
                "if (lt + 128 == win_id) { sm.rt.tv[grp * 8 + j] = v1; k1 = 0ULL; }\n                    }",
                "if (lt + 128 == win_id) { sm.rt.tv[grp * 8 + j] = v1; k1 = 0ULL; }\n                        __syncthreads();\n                    }",
                "R2.2_LOOP_SYNC_COUNT_NOT_1",
            ),
            (
                "M18_missing_post_loop_sync",
                "                    }\n                    __syncthreads();\n                    if (b32 == 0 && a == 0) {",
                "                    }\n                    if (b32 == 0 && a == 0) {",
                "R2.2_MISSING_POST_LOOP_SYNC",
            ),
            (
                "M19_warp_softmax_wrong_421_order",
                "sum += __shfl_xor_sync(0xffu, sum, 1);\n                            sum += __shfl_xor_sync(0xffu, sum, 2);\n                            sum += __shfl_xor_sync(0xffu, sum, 4);",
                "sum += __shfl_xor_sync(0xffu, sum, 4);\n                            sum += __shfl_xor_sync(0xffu, sum, 2);\n                            sum += __shfl_xor_sync(0xffu, sum, 1);",
                "R2.2_WARP_SOFTMAX_ORDER",
            ),
            (
                "M20_missing_war_sync_after_b32_0_a_0",
                "                            d_wts[grp * 8 + lt] = e / denom;\n                        }\n                        __syncthreads();\n                    }",
                "                            d_wts[grp * 8 + lt] = e / denom;\n                        }\n                    }",
                "R2.2_MISSING_SM_RT_TO_SX_WAR_SYNC",
            ),
            (
                "M21_env_default_on_bug",
                "return e && e[0] == '1';",
                "return !e || e[0] != '0';",
                "R2.3_ENV_DEFAULT_ON_BUG",
            ),
            (
                "M22_direct_inline_top8_inside_dedup_launcher",
                "imma_launch_moe_dedup_gu_inline_r2(d_slots_layer, inline_route, run_sh_gu, y_gu, st);",
                "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, true, true><<<dim3(16, y_gu), 256, 0, st>>>(d_slots_layer, inline_route->rl, inline_route->n_expert, inline_route->d_ids, inline_route->d_wts, cx.x_u32);",
                "R2.3_DIRECT_INLINE_TOP8_IN_DEDUP_LAUNCHER",
            ),
            (
                "M23_runtime_if_R_eq_2_dead_instantiation",
                "static inline void imma_launch_moe_dedup_gu_inline_r2(const void* const* d_slots_layer,\n                                                      const ImmaU4InlineRoute* inline_route,\n                                                      bool run_sh_gu, int y_gu, cudaStream_t st) {\n    if (run_sh_gu) {\n        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, true, true><<<dim3(16, y_gu), 256, 0, st>>>(\n            d_slots_layer, inline_route->rl, inline_route->n_expert,\n            inline_route->d_ids, inline_route->d_wts, cx.x_u32);\n    } else {\n        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2, false, true><<<dim3(16, y_gu), 256, 0, st>>>(\n            d_slots_layer, inline_route->rl, inline_route->n_expert,\n            inline_route->d_ids, inline_route->d_wts, cx.x_u32);\n    }\n}\n\ntemplate <int R>\nstatic inline void imma_launch_moe_dedup_rN(const void* const* d_slots_layer,\n                                            const ImmaU4InlineRoute* inline_route,\n                                            bool do_inline_route, bool run_sh_gu, cudaStream_t st) {\n    const int y_gu = run_sh_gu ? (rr + 1) : rr;\n    if constexpr (R == 2) {\n        if (do_inline_route && musa_moe_dedup_inline_route_enabled()) {\n            imma_launch_moe_dedup_gu_inline_r2(d_slots_layer, inline_route, run_sh_gu, y_gu, st);",
                "template <int R>\nstatic inline void imma_launch_moe_dedup_gu_inline_r2(const void* const* d_slots_layer,\n                                                      const ImmaU4InlineRoute* inline_route,\n                                                      bool run_sh_gu, int y_gu, cudaStream_t st) {\n    if (run_sh_gu) {\n        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, true><<<dim3(16, y_gu), 256, 0, st>>>(\n            d_slots_layer, inline_route->rl, inline_route->n_expert,\n            inline_route->d_ids, inline_route->d_wts, cx.x_u32);\n    } else {\n        imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, true><<<dim3(16, y_gu), 256, 0, st>>>(\n            d_slots_layer, inline_route->rl, inline_route->n_expert,\n            inline_route->d_ids, inline_route->d_wts, cx.x_u32);\n    }\n}\n\ntemplate <int R>\nstatic inline void imma_launch_moe_dedup_rN(const void* const* d_slots_layer,\n                                            const ImmaU4InlineRoute* inline_route,\n                                            bool do_inline_route, bool run_sh_gu, cudaStream_t st) {\n    const int y_gu = run_sh_gu ? (rr + 1) : rr;\n    if (R == 2) {\n        if (do_inline_route && musa_moe_dedup_inline_route_enabled()) {\n            imma_launch_moe_dedup_gu_inline_r2<R>(d_slots_layer, inline_route, run_sh_gu, y_gu, st);",
                "R2.3_DEAD_INSTANTIATION_NON_CONSTEXPR_R2",
            ),
        ]
        for mname, old, new, exp_code in dedup_mutants:
            with self.subTest(mutant=mname):
                self.assertIn(old, GOLDEN_DEDUP_STYLE_A, f"{mname}: anchor missing in Golden")
                mutated = GOLDEN_DEDUP_STYLE_A.replace(old, new, 1)
                vs = audit_dedup_inline_route_m5b2(mutated)
                codes = [v.code for v in vs]
                self.assertIn(exp_code, codes, f"{mname} escaped audit! Got codes={codes}")

    # -------------------------------------------------------------------------
    # Module 5: Live Repo Contract Audit (R1.1..R1.3 & R2.1..R2.3)
    # -------------------------------------------------------------------------
    def test_05_live_repo_m5b_contract_audit(self) -> None:
        self.assertTrue(GDN_HIP_PATH.is_file(), f"Missing {GDN_HIP_PATH}")
        self.assertTrue(EXPERTS_HIP_PATH.is_file(), f"Missing {EXPERTS_HIP_PATH}")

        gdn_vs = audit_gdn_leap_m5b1(GDN_HIP_PATH.read_text(encoding="utf-8"))
        dedup_vs = audit_dedup_inline_route_m5b2(EXPERTS_HIP_PATH.read_text(encoding="utf-8"))

        all_vs = [("gdn_leap.hip", v) for v in gdn_vs] + [("imma_u4_experts.hip", v) for v in dedup_vs]
        if all_vs:
            lines = [f"Wave M5-B Live Repo Audit: {len(all_vs)} defect(s) detected:"]
            for fname, v in all_vs:
                lines.append(f"  - [{v.code}] {fname} :: {v.detail}")
            self.fail("\n".join(lines))


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestWaveM5B_GDN1PassAndDedupInlineRoute)
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
