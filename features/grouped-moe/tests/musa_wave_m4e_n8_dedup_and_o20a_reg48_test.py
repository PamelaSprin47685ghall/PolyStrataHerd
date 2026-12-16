#!/usr/bin/env python3
"""Wave M4-E2 (n=8 Global 8-Row MoE Dedup) + Wave M4-F2 (O-20a ROUTER_SHGU <=48 VGPR & SMEM Union)
Adversarial TDD RED & Constrained Combinatorial Testing (CCT) Suite.

Zero external dependencies (Python stdlib only); runnable directly or via pytest:
    PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_m4e_n8_dedup_and_o20a_reg48_test.py

Ordered Requirement Vector (N = 9, precedence & execution order preserved):
  R1.1 [N8_DISPATCH_BOUNDS] (`features/grouped-moe/src/imma_u4_experts.hip` `imma_u4_moe_decode`):
       - Lift `n <= 4` dedup ceiling to `n >= 2 && n <= 8`; keep `n == 1` STRICTLY excluded
         from dedup (dedicated `gu_sk2_256` single-row path).
       - Dispatch `n == 2 -> <2>`, `n in {3, 4} -> <4>`, `n in {5..8} -> <8>` via
         `imma_launch_moe_dedup_rN<R>`.
  R1.2 [N8_STATIC_ASSERT_AND_STI64] (`gu_sk2_dedup_rN_256_kernel` & `down_fw256_dedup_rN_inline_q512_kernel`):
       - Allow `R == 8` in `static_assert` (`R == 2 || R == 4 || R == 8`).
       - Expand `s_ti` to hold all `8 * R` slots (64 slots for `R == 8`) and load all
         `rr <= 64` entries (`tid < 64` or `tid < R * 8`), NEVER truncating at `tid < 32`.
  R1.3 [N8_U64_PACKING] (both dedup kernels):
       - Upgrade `dst_pack` and `tok_pack` (GU) / `dst_pack` (DOWN) to `uint64_t` (8 bytes for
         up to 8 matched slots `0..63`).
       - Shared-expert fast-path initializes `0x0706050403020100ULL` (NOT 32-bit `0x03020100u`!).
       - Every dynamic shift into `dst_pack` / `tok_pack` casts operand to `uint64_t(...)`
         BEFORE `<< (cnt * 8)` (prevents C++ 32-bit shift >= 32 UB truncation!).
  R1.4 [N8_CHUNK4_LOOP_SMEM_ZERO_ATOMIC_LMEM] (both dedup kernels):
       - Partition K-loop into 4-row chunks (`for (int off = 0; off < cnt; off += 4)` or `+= kSubR`
         where `kSubR == 4` for `R == 8`), computing `m_sub = min(4, cnt - off)` (or `min(kSubR, ...)`).
       - Sub-chunk row guards MUST gate on `m_sub >= 2/3/4` (NEVER `cnt >= 2/3/4`, which clobbers
         slot 0 when `cnt == 5` and `off == 4` leaves `m_sub == 1`!).
       - Extract chunk slots using `(off + j) * 8` (or `uint64_t` shift by `off * 8`) with fresh
         zeroed accumulators & `wp[0]` reload per chunk, plus a convergent `__syncthreads()`
         between chunks (prevents chunk `k+1` WAR corruption of chunk `k`'s `sp_g/sp_u`/`sh`/`s_hsc`).
       - Static SMEM for `R == 8` (under `INLINE_TOP8=false`) MUST be `<= 8,704 B` (forbids
         16 KiB `sx[8*512]` and un-unioned 9,472 B `sx + sp_g + sp_u`; if `sp_g/sp_u` aliases `sx`,
         MUST place a convergent `__syncthreads()` after K-loop before writing `sp_g/sp_u`!).
       - Strictly ZERO `atomicAdd`/`atomicCAS`/`atomicExch`/`atomicMax` (mp_21 3.65x Static
         Global-Atomic Degrade Law) and ZERO non-`__shared__` local arrays (0-LMEM Iron Law).
  R2.1 [O20A_GRID64_GUARDS_AND_TOGGLE] (`features/grouped-moe/src/imma_repack.hip` & `seams.cpp`):
       - `imma_u8_router_shgate_shgu_r1` retains exact 64-CTA grid `((w_router.n_out + 7) >> 3) + 32u`.
       - `imma_u8_router_shgate_shgu_inline_r1_kernel` lives under `#if defined(__MUSA_BUILD__)`,
         keeps `__launch_bounds__(256, 4)`, 0 global atomics, 0 non-`__shared__` local arrays,
         and `seams.cpp` retains the `HERD_MUSA_ROUTER_SHGU` runtime opt-in toggle.
  R2.2 [O20A_SMEM_UNION_AND_WAR] (`imma_u8_router_shgate_shgu_inline_r1_kernel`):
       - Mutually-exclusive SMEM buffers (`sx[512]`, `sf[8]`, `sr[64]`, `{sp_g[64], sp_u[64]}`)
         MUST share a `union` so total static SMEM (including `inline_quant_fp32_2048_to_sx`'s
         64 B `s_wmax+s_wsum` if invoked) is `<= 2,240 B` (`<= 3,072 B` S80 4-Cluster cliff).
       - Every union role transition MUST have a convergent `__syncthreads()` WAR fence:
         (a) after `blk == 0` `sh_gate` (`sf`) before `inline_quant` (`sx`);
         (b) after Router K-loop (`sx` reads) before `sr[...]` writes;
         (c) after Shared_GU K-loop (`sx` reads) before `sp_g/sp_u` writes.
  R2.3 [O20A_SHGU_PREOFFSET_REG48] (`imma_u8_router_shgate_shgu_inline_r1_kernel`):
       - Shared_GU 4-tile loop MUST eliminate cross-loop 64-bit `w_base`/`o` addressing and
         dynamic `kt_beg`/`kt_end` bounds: pre-offset `wgp`/`wup` before the loop, advance via
         `wgp += 256u` / `wup += 256u` (and `xp += 32` strictly AFTER `au` dp4a), run fixed
         4-step `for (int k = 0; k < 4; ++k)` with tail-guarded in-place `g` reload (`k + 1 < 4`
         or `k < 3`), keep `#pragma unroll 1` and `<= 2` `uint4` weight vars (0-VGPR ping-pong).
       - Epilogue (`shfl_xor` -> `sp_g/sp_u` -> `tid < 16` output) MUST re-derive CTA/thread
         coordinates (`k_sub`, `lane64`/col, `k4`, `b16`) locally from `threadIdx.x`/`blockIdx.x`
         rather than carrying `b16`/`k_sub`/`lane64`/`k4`/`kt_beg`/`kt_end` live across K-loop,
         and keep weight scale/wsum pointers sunk into the epilogue.
  R3.1 [CCT_0ULP_ORACLE_AND_OOB_SIM] (Algorithm-G direct-product coordinates):
       - 18-row CCT table for `n=1..8` dedup (all-unique `cnt=1`, `cnt=4`, cross-chunk `cnt=5`,
         all-collide `cnt=8`, mixed `{1,2,4,5,8}`, degenerate intra-token dup, null slot, clamp,
         `HAS_SHARED`), proving 0-ULP bit-exactness vs non-dedup oracle, exact weight-read counts
         `ceil(c/4)` (`cnt<=4` strictly 1 read; `is_sh n=8` strictly 2 reads vs 8 legacy), and
         0 OOB/WAR violations under `GuardedBuffer`.
       - 12-row CCT table for O-20a pre-offset + SMEM union (`SHGATE_BF16`, `sh_clamp`, `n_expert`,
         boundary `b64=7, k_sub=3, k=3`, zero/extreme inputs, `moe_slot_bar`), proving 0-ULP
         exactness vs original `w_base + kt*256` oracle and 0 OOB/WAR hazards.
  R3.2 [COUNTEREXAMPLES_AND_META_QA]:
       - 8 behavioral fault-injection counterexamples proving the simulator catches every classic
         DevOps bug.
       - 2 distinct Golden coding styles (0 false positives) + 16 single-fault mutations (16/16 killed).
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import sys
from dataclasses import dataclass
from typing import Callable, Sequence

ROOT = pathlib.Path(__file__).resolve().parents[3]
IMMA_U4_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
IMMA_REPACK_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
SEAMS_CPP = ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

DEDUP_GU_KERNEL = "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel"
DEDUP_DN_KERNEL = "imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel"
DEDUP_LAUNCHER = "imma_launch_moe_dedup_rN"
MOE_DECODE_FN = "imma_u4_moe_decode"
O20A_KERNEL = "imma_u8_router_shgate_shgu_inline_r1_kernel"
O20A_LAUNCHER = "imma_u8_router_shgate_shgu_r1"

N8_SMEM_CAP_BYTES = 8704
O20A_SMEM_CAP_BYTES = 2240
S80_SMEM_CLIFF_BYTES = 3072


# ===========================================================================
# 1. Float32 / IEEE-754 Exact Math & Guarded OOB/WAR Memory Primitives
# ===========================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def bf16_to_f32(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]


def rint_ties_to_even(x: float) -> int:
    """Matches CUDA/MUSA __float2int_rn (round-to-nearest-even)."""
    xf = f32(x)
    lo = math.floor(xf)
    frac = xf - lo
    if frac < 0.5:
        return int(lo)
    if frac > 0.5:
        return int(lo + 1)
    return int(lo) if (int(lo) & 1) == 0 else int(lo + 1)


def dp4a_u8(a: int, b: int, acc: int) -> int:
    s = acc
    for sh in (0, 8, 16, 24):
        s += ((a >> sh) & 0xFF) * ((b >> sh) & 0xFF)
    return s & 0xFFFFFFFF


def i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if (x & 0x80000000) else x


class GuardedBuffer:
    """Exact-bounds buffer that immediately raises IndexError on any OOB read/write."""

    def __init__(self, data: Sequence, name: str):
        self.data = list(data)
        self.name = name
        self.reads = 0
        self.writes = 0

    def __len__(self) -> int:
        return len(self.data)

    def read(self, idx: int):
        if idx < 0 or idx >= len(self.data):
            raise IndexError(f"OOB READ on {self.name}[{idx}] (len={len(self.data)})")
        self.reads += 1
        return self.data[idx]

    def write(self, idx: int, val) -> None:
        if idx < 0 or idx >= len(self.data):
            raise IndexError(f"OOB WRITE on {self.name}[{idx}] (len={len(self.data)})")
        self.writes += 1
        self.data[idx] = val


class GuardedUnionSmem:
    """Tracks shared-memory role ownership to catch missing __syncthreads() WAR races."""

    def __init__(self, cap_bytes: int):
        self.cap_bytes = cap_bytes
        self.role: str | None = None
        self.dirty_without_sync = False

    def use_role(self, new_role: str, size_bytes: int, writing: bool) -> None:
        if size_bytes > self.cap_bytes:
            raise MemoryError(f"SMEM overflow: role {new_role} needs {size_bytes} B > {self.cap_bytes} B")
        if self.role is not None and self.role != new_role and self.dirty_without_sync:
            raise RuntimeError(
                f"SMEM WAR RACE: switched role '{self.role}' -> '{new_role}' without convergent __syncthreads()!"
            )
        self.role = new_role
        if writing:
            self.dirty_without_sync = True
        else:
            # Reading in one warp while another warp immediately switches role without sync is ALSO a WAR hazard!
            self.dirty_without_sync = True

    def syncthreads(self) -> None:
        self.dirty_without_sync = False


# ===========================================================================
# 2. Behavioral Reference Oracles & Fault-Injectable Simulators
# ===========================================================================

def quant_row_u8(vals: Sequence[float]) -> tuple[list[int], float, int]:
    """Matches inline_quant_fp32_2048_to_sx / u4_quant_h512_256t exact U8+128 quantization."""
    n = len(vals)
    assert n % 4 == 0
    amax = 0.0
    for v in vals:
        av = abs(f32(v))
        if av > amax:
            amax = av
    scale = f32(amax * f32(1.0 / 127.0)) if amax > 0.0 else 0.0
    inv = f32(127.0 / amax) if amax > 0.0 else 0.0
    words: list[int] = []
    lsum = 0
    for i in range(0, n, 4):
        if amax > 0.0:
            bs = []
            for j in range(4):
                q = max(-127, min(127, rint_ties_to_even(f32(f32(vals[i + j]) * inv))))
                u = (q + 128) & 0xFF
                lsum += u
                bs.append(u)
            words.append(bs[0] | (bs[1] << 8) | (bs[2] << 16) | (bs[3] << 24))
        else:
            words.append(0x80808080)
            lsum += 4 * 128
    return words, scale, lsum


def pack_u4_words(nibbles_lo_hi: Sequence[int]) -> list[int]:
    """Pack 8 4-bit unsigned nibbles [lo0..3, hi0..3] per 32-bit word (matches Contig64 U4 layout)."""
    assert len(nibbles_lo_hi) % 8 == 0
    out: list[int] = []
    for i in range(0, len(nibbles_lo_hi), 8):
        w = 0
        for b in range(4):
            lo = nibbles_lo_hi[i + b] & 0xF
            hi = nibbles_lo_hi[i + 4 + b] & 0xF
            w |= (lo | (hi << 4)) << (b * 8)
        out.append(w)
    return out


def u4_dot_packed(w_words: Sequence[int], x_words: Sequence[int]) -> int:
    """Exact __dp4a U4 dot across K elements (each w_word encodes 2 x_words: lo & hi)."""
    acc = 0
    for i, w in enumerate(w_words):
        acc = dp4a_u8(w & 0x0F0F0F0F, x_words[2 * i], acc)
        acc = dp4a_u8((w >> 4) & 0x0F0F0F0F, x_words[2 * i + 1], acc)
    return acc


def swiglu_u4_scalar(
    dg: int,
    du: int,
    wg_sum: int,
    wu_sum: int,
    wg_sc: float,
    wu_sc: float,
    g_oscale: float,
    u_oscale: float,
    x_sum: int,
    x_scale: float,
    k_dim: int,
    clamp: float,
) -> float:
    bias = (k_dim << 10) & 0xFFFFFFFF
    sg_i = i32(dg - ((wg_sum << 7) & 0xFFFFFFFF) - ((x_sum << 3) & 0xFFFFFFFF) + bias)
    su_i = i32(du - ((wu_sum << 7) & 0xFFFFFFFF) - ((x_sum << 3) & 0xFFFFFFFF) + bias)
    gv = f32(f32(sg_i) * f32(f32(wg_sc * g_oscale) * x_scale))
    uv = f32(f32(su_i) * f32(f32(wu_sc * u_oscale) * x_scale))
    if clamp > 0.0:
        gv = min(gv, f32(clamp))
        uv = min(max(uv, f32(-clamp)), f32(clamp))
    sig = f32(1.0 / f32(1.0 + f32(math.exp(max(-80.0, min(80.0, -gv))))))
    return f32(f32(gv * sig) * uv)


@dataclass
class DedupSimResult:
    h_buf: list[float]
    sh_h_buf: list[float]
    d_buf: list[float]
    sh_out: list[float]
    routed_gu_weight_reads: int
    shared_gu_weight_reads: int
    routed_dn_weight_reads: int
    shared_dn_weight_reads: int
    early_exit_ctas: int


def make_synthetic_moe_problem(
    seed: int,
    n: int,
    d_ids: list[int],
    null_experts: set[int],
    k_embd: int = 32,
    k_ff: int = 16,
    clamp: float = 7.0,
    sh_clamp: float = 0.0,
    has_shared: bool = True,
    sh_g_scale: float = 1.125,
    sh_u_scale: float = 0.875,
    sh_d_scale: float = 1.25,
):
    """Build compact exact-math U4 MoE problem preserving every Contig64 U4 bit invariant."""
    rng = random.Random(seed)
    n_experts = max(max(d_ids) + 1, 16)
    x_f32 = [[f32(rng.uniform(-2.0, 2.0)) for _ in range(k_embd)] for _ in range(n)]
    x_u32_rows, x_scales, x_sums = [], [], []
    for r in range(n):
        w, sc, su = quant_row_u8(x_f32[r])
        x_u32_rows.append(w)
        x_scales.append(sc)
        x_sums.append(su)

    def mk_mat(rows_out: int, k_in: int):
        mat_w, mat_sc, mat_su = [], [], []
        for _ in range(rows_out):
            nibs = [rng.randint(0, 15) for _ in range(k_in)]
            mat_w.append(pack_u4_words(nibs))
            mat_sc.append(f32(rng.uniform(0.01, 0.25)))
            mat_su.append(sum(nibs))
        return mat_w, mat_sc, mat_su

    experts = {}
    for e in range(n_experts):
        if e in null_experts:
            experts[e] = None
        else:
            experts[e] = {
                "g": mk_mat(k_ff, k_embd),
                "u": mk_mat(k_ff, k_embd),
                "d": mk_mat(k_embd, k_ff),
            }
    shared = {
        "g": mk_mat(k_ff, k_embd),
        "u": mk_mat(k_ff, k_embd),
        "d": mk_mat(k_embd, k_ff),
    }
    return {
        "n": n,
        "rr": 8 * n,
        "d_ids": list(d_ids),
        "k_embd": k_embd,
        "k_ff": k_ff,
        "clamp": clamp,
        "sh_clamp": sh_clamp,
        "has_shared": has_shared,
        "sh_g_scale": sh_g_scale,
        "sh_u_scale": sh_u_scale,
        "sh_d_scale": sh_d_scale,
        "x_u32_rows": x_u32_rows,
        "x_scales": x_scales,
        "x_sums": x_sums,
        "experts": experts,
        "shared": shared,
    }


def run_moe_non_dedup_oracle(prob: dict) -> tuple[list[float], list[float], list[float], list[float]]:
    """Ground-truth per-slot non-dedup oracle (exact same arithmetic order)."""
    n, rr = prob["n"], prob["rr"]
    k_embd, k_ff = prob["k_embd"], prob["k_ff"]
    h_buf = [0.0] * (rr * k_ff)
    sh_h_buf = [0.0] * (n * k_ff)
    d_buf = [0.0] * (rr * k_embd)
    sh_out = [0.0] * (n * k_embd)

    for a in range(rr):
        tok = a >> 3
        eid = prob["d_ids"][a]
        exp = prob["experts"][eid]
        if exp is None:
            continue
        gw, gsc, gsu = exp["g"]
        uw, usc, usu = exp["u"]
        for row in range(k_ff):
            dg = u4_dot_packed(gw[row], prob["x_u32_rows"][tok])
            du = u4_dot_packed(uw[row], prob["x_u32_rows"][tok])
            h_buf[a * k_ff + row] = swiglu_u4_scalar(
                dg, du, gsu[row], usu[row], gsc[row], usc[row],
                1.0, 1.0, prob["x_sums"][tok], prob["x_scales"][tok], k_embd, prob["clamp"],
            )
        hq_w, hsc, hsu = quant_row_u8(h_buf[a * k_ff : (a + 1) * k_ff])
        dw, dsc, dsu = exp["d"]
        bias_d = (k_ff << 10) & 0xFFFFFFFF
        for col in range(k_embd):
            dd = u4_dot_packed(dw[col], hq_w)
            sd = i32(dd - ((dsu[col] << 7) & 0xFFFFFFFF) - ((hsu << 3) & 0xFFFFFFFF) + bias_d)
            d_buf[a * k_embd + col] = f32(f32(sd) * f32(f32(dsc[col] * 1.0) * hsc))

    if prob["has_shared"]:
        sh = prob["shared"]
        gw, gsc, gsu = sh["g"]
        uw, usc, usu = sh["u"]
        dw, dsc, dsu = sh["d"]
        bias_d = (k_ff << 10) & 0xFFFFFFFF
        for tk in range(n):
            for row in range(k_ff):
                dg = u4_dot_packed(gw[row], prob["x_u32_rows"][tk])
                du = u4_dot_packed(uw[row], prob["x_u32_rows"][tk])
                sh_h_buf[tk * k_ff + row] = swiglu_u4_scalar(
                    dg, du, gsu[row], usu[row], gsc[row], usc[row],
                    prob["sh_g_scale"], prob["sh_u_scale"],
                    prob["x_sums"][tk], prob["x_scales"][tk], k_embd, prob["sh_clamp"],
                )
            hq_w, hsc, hsu = quant_row_u8(sh_h_buf[tk * k_ff : (tk + 1) * k_ff])
            for col in range(k_embd):
                dd = u4_dot_packed(dw[col], hq_w)
                sd = i32(dd - ((dsu[col] << 7) & 0xFFFFFFFF) - ((hsu << 3) & 0xFFFFFFFF) + bias_d)
                sh_out[tk * k_embd + col] = f32(f32(sd) * f32(f32(dsc[col] * prob["sh_d_scale"]) * hsc))

    return h_buf, sh_h_buf, d_buf, sh_out


def run_moe_dedup_n8_sim(
    prob: dict,
    *,
    fault: str | None = None,
) -> DedupSimResult:
    """Faithful discrete simulation of R in {2,4,8} Global Dedup + 4-Row Chunking.

    Supported fault injections (for adversarial counterexample verification):
      - 'u32_pack_trunc'    : simulates 32-bit dst_pack/tok_pack & 0x03020100u bug
      - 'cnt_instead_msub'  : simulates gating on `cnt >= 2/3/4` instead of `m_sub >= 2/3/4`
      - 'sti_32_trunc'      : simulates loading only `tid < 32` into `s_ti`
      - 'no_chunk_zero_acc' : simulates forgetting to reset `ag/au` between chunks
      - 'no_chunk_sync_war' : simulates missing convergent `__syncthreads()` between chunks
    """
    n, rr = prob["n"], prob["rr"]
    R = 2 if n == 2 else (4 if n <= 4 else 8)
    kSubR = 2 if R == 2 else 4
    k_embd, k_ff = prob["k_embd"], prob["k_ff"]

    h_buf = GuardedBuffer([0.0] * (rr * k_ff), "h_buf")
    sh_h_buf = GuardedBuffer([0.0] * (n * k_ff), "sh_h_buf")
    d_buf = GuardedBuffer([0.0] * (rr * k_embd), "d_buf")
    sh_out = GuardedBuffer([0.0] * (n * k_embd), "sh_out")
    x_buf = GuardedBuffer(prob["x_u32_rows"], "x_u32")

    routed_gu_reads = 0
    shared_gu_reads = 0
    routed_dn_reads = 0
    shared_dn_reads = 0
    early_exits = 0

    def build_dedup_lists(a: int, is_sh: bool):
        nonlocal early_exits
        s_ti_cap = 32 if fault == "sti_32_trunc" else (R * 8)
        s_ti = [-1] * (R * 8)
        for tid in range(min(s_ti_cap, rr)):
            s_ti[tid] = prob["d_ids"][tid]
        if is_sh:
            cnt = n
            if fault == "u32_pack_trunc":
                dst_pack = 0x03020100
                tok_pack = 0x03020100
            else:
                dst_pack = 0x0706050403020100
                tok_pack = 0x0706050403020100
            return cnt, dst_pack, tok_pack, -1
        tok = a >> 3
        slot = a & 7
        eid = s_ti[a]
        if eid < 0:
            early_exits += 1
            return 0, 0, 0, -1
        first_in_tok = True
        for s in range(slot):
            if s_ti[tok * 8 + s] == eid:
                first_in_tok = False
        if first_in_tok:
            for idx in range(tok * 8):
                if s_ti[idx] == eid:
                    early_exits += 1
                    return 0, 0, 0, -1
            cnt = 1
            dst_pack = a
            tok_pack = tok
            for tn in range(tok + 1, n):
                for s in range(8):
                    if s_ti[tn * 8 + s] == eid:
                        da = tn * 8 + s
                        if fault == "u32_pack_trunc":
                            # 32-bit UB truncation: shifts >= 32 mask mod 32 or drop
                            if cnt < 4:
                                dst_pack = (dst_pack | (da << (cnt * 8))) & 0xFFFFFFFF
                                tok_pack = (tok_pack | (tn << (cnt * 8))) & 0xFFFFFFFF
                        else:
                            dst_pack |= (da & 0xFF) << (cnt * 8)
                            tok_pack |= (tn & 0xFF) << (cnt * 8)
                        cnt += 1
                        break
            return cnt, dst_pack, tok_pack, eid
        return 1, a, tok, eid

    y_cnt = rr + (1 if prob["has_shared"] else 0)

    # --- Phase 1: GU dedup kernel ---
    for a in range(y_cnt):
        is_sh = prob["has_shared"] and (a == rr)
        cnt, dst_pack, tok_pack, eid = build_dedup_lists(a, is_sh)
        if cnt == 0:
            continue
        if is_sh:
            exp = prob["shared"]
            g_os, u_os, cl = prob["sh_g_scale"], prob["sh_u_scale"], prob["sh_clamp"]
            out_g = sh_h_buf
        else:
            exp = prob["experts"][eid]
            if exp is None:
                continue
            g_os, u_os, cl = 1.0, 1.0, prob["clamp"]
            out_g = h_buf

        gw, gsc, gsu = exp["g"]
        uw, usc, usu = exp["u"]
        smem = GuardedUnionSmem(N8_SMEM_CAP_BYTES)
        carry_ag = [0] * kSubR
        carry_au = [0] * kSubR

        for off in range(0, cnt, kSubR):
            m_sub = min(kSubR, cnt - off)
            smem.use_role("sx", kSubR * 512 * 4, writing=True)
            sx_rows = []
            for j in range(m_sub):
                tk = (tok_pack >> ((off + j) * 8)) & 0xFF
                sx_rows.append(x_buf.read(tk))
            smem.syncthreads()

            if is_sh:
                shared_gu_reads += 1
            else:
                routed_gu_reads += 1

            # K-loop reads sx
            smem.use_role("sx", kSubR * 512 * 4, writing=False)
            eff_n = cnt if fault == "cnt_instead_msub" else m_sub
            eff_n = min(eff_n, kSubR)
            smem.syncthreads()  # WAR fence before writing sp_g/sp_u in union!
            smem.use_role("sp_gu", kSubR * 64 * 4, writing=True)
            smem.syncthreads()
            smem.use_role("sp_gu", kSubR * 64 * 4, writing=False)

            for row in range(k_ff):
                for j in range(eff_n):
                    sh_bits = (off + j) * 8
                    slot_idx = (dst_pack >> sh_bits) & 0xFF
                    tk = (tok_pack >> sh_bits) & 0xFF
                    xw = sx_rows[j] if j < len(sx_rows) else x_buf.read(tk)
                    dg = u4_dot_packed(gw[row], xw)
                    du = u4_dot_packed(uw[row], xw)
                    if fault == "no_chunk_zero_acc":
                        dg = (dg + carry_ag[j]) & 0xFFFFFFFF
                        du = (du + carry_au[j]) & 0xFFFFFFFF
                        carry_ag[j] = dg
                        carry_au[j] = du
                    val = swiglu_u4_scalar(
                        dg, du, gsu[row], usu[row], gsc[row], usc[row],
                        g_os, u_os, prob["x_sums"][tk], prob["x_scales"][tk], k_embd, cl,
                    )
                    out_g.write(slot_idx * k_ff + row, val)
            if off + kSubR < cnt and fault != "no_chunk_sync_war":
                smem.syncthreads()

    # --- Phase 2: DOWN dedup kernel ---
    bias_d = (k_ff << 10) & 0xFFFFFFFF
    for a in range(y_cnt):
        is_sh = prob["has_shared"] and (a == rr)
        cnt, dst_pack, _, eid = build_dedup_lists(a, is_sh)
        if cnt == 0:
            continue
        if is_sh:
            exp = prob["shared"]
            h_src = sh_h_buf
            out_d = sh_out
            d_os = prob["sh_d_scale"]
        else:
            exp = prob["experts"][eid]
            if exp is None:
                continue
            h_src = h_buf
            out_d = d_buf
            d_os = 1.0
        dw, dsc, dsu = exp["d"]
        smem_dn = GuardedUnionSmem(3072)

        for off in range(0, cnt, kSubR):
            m_sub = min(kSubR, cnt - off)
            smem_dn.use_role("sh_quant", kSubR * 128 * 4, writing=True)
            hq_rows, hscs, hsus = [], [], []
            for j in range(m_sub):
                slot_idx = (dst_pack >> ((off + j) * 8)) & 0xFF
                h_vals = [h_src.read(slot_idx * k_ff + r) for r in range(k_ff)]
                hw, hsc, hsu = quant_row_u8(h_vals)
                hq_rows.append(hw)
                hscs.append(hsc)
                hsus.append(hsu)
            smem_dn.syncthreads()

            if is_sh:
                shared_dn_reads += 1
            else:
                routed_dn_reads += 1

            eff_n = cnt if fault == "cnt_instead_msub" else m_sub
            eff_n = min(eff_n, kSubR)
            smem_dn.use_role("sh_epilogue", kSubR * 128 * 4, writing=False)
            for col in range(k_embd):
                for j in range(eff_n):
                    slot_idx = (dst_pack >> ((off + j) * 8)) & 0xFF
                    hw = hq_rows[j] if j < len(hq_rows) else hq_rows[0]
                    hsc = hscs[j] if j < len(hscs) else hscs[0]
                    hsu = hsus[j] if j < len(hsus) else hsus[0]
                    dd = u4_dot_packed(dw[col], hw)
                    sd = i32(dd - ((dsu[col] << 7) & 0xFFFFFFFF) - ((hsu << 3) & 0xFFFFFFFF) + bias_d)
                    out_d.write(slot_idx * k_embd + col, f32(f32(sd) * f32(f32(dsc[col] * d_os) * hsc)))
            if off + kSubR < cnt and fault != "no_chunk_sync_war":
                smem_dn.syncthreads()

    return DedupSimResult(
        h_buf=h_buf.data,
        sh_h_buf=sh_h_buf.data,
        d_buf=d_buf.data,
        sh_out=sh_out.data,
        routed_gu_weight_reads=routed_gu_reads,
        shared_gu_weight_reads=shared_gu_reads,
        routed_dn_weight_reads=routed_dn_reads,
        shared_dn_weight_reads=shared_dn_reads,
        early_exit_ctas=early_exits,
    )


def run_o20a_shgu_preoffset_sim(
    seed: int,
    *,
    shgate_bf16: bool,
    sh_clamp: float,
    n_expert: int,
    zero_x: bool = False,
    extreme_x: bool = False,
    has_slot_bar: bool = True,
    fault: str | None = None,
) -> tuple[float, list[float], list[float], list[int] | None]:
    """0-ULP reference vs pre-offset + SMEM-union O-20a Shared_GU & Router simulator.

    Tests the exact Contig64 SK4 4-tile pre-offset pointer arithmetic:
      `wgp = wg_u4 + b64 * 16 * 256 + sub16 * 64 + lane64 + kt_beg * 256`
      with `k in 0..3`, `xp += 32`, tail-guarded `k + 1 < 4` reload, and SMEM union WAR checks.

    Fault injections:
      - 'miss_kt_beg'     : forgets `kt_beg * 256` in initial `wgp`/`wup` pre-offset
      - 'oob_k3_reload'   : reloads `wgp[256]` unconditionally at `k == 3` -> OOB at `b64=7, k_sub=3`!
      - 'xp_before_au'    : advances `xp += 32` between `ag` and `au`
      - 'no_war_sync'     : skips `__syncthreads()` between K-loop `sx` reads and `sp_g/sp_u` writes
    """
    rng = random.Random(seed)
    k_in = 2048
    n_ff = 512
    # Generate compact representative rows: check ALL 32 Shared_GU CTAs' boundary tiles (b16 in 0, 15, 31)
    # and Router CTA 0 (sh_gate + slot_bar + CompactX) with exact 2048-dim quantization!
    if zero_x:
        xn = [0.0] * k_in
    elif extreme_x:
        xn = [f32(rng.choice([-64.0, 64.0, -1e-4, 1e-4])) for _ in range(k_in)]
    else:
        xn = [f32(rng.uniform(-3.0, 3.0)) for _ in range(k_in)]

    # 1) sh_gate on CTA 0
    if shgate_bf16:
        w_sh_u16 = [rng.randint(0, 0x3F80) for _ in range(k_in)]
        sg_ref = 0.0
        for i in range(k_in):
            sg_ref = f32(sg_ref + f32(bf16_to_f32(w_sh_u16[i]) * xn[i]))
    else:
        w_sh_f32 = [f32(rng.uniform(-1.0, 1.0)) for _ in range(k_in)]
        sg_ref = 0.0
        for i in range(k_in):
            sg_ref = f32(sg_ref + f32(w_sh_f32[i] * xn[i]))

    sx_words, x_scale, x_sum = quant_row_u8(xn)
    assert len(sx_words) == 512

    # 2) slot_bar check (16 slots x stride 16 = 256 uint32_t = 1024 B)
    slot_bar = [0xDEADBEEF] * 256 if has_slot_bar else None
    if slot_bar is not None:
        for tid in range(16):
            slot_bar[tid * 16] = 0

    # 3) Shared_GU Contig64 U4 weights: [8 b64 tiles][16 kt][256 uint4] -> flattened uint4 buffer!
    # Populate only the 3 sampled b16 CTAs (0, 15, 31 -> b64 in {0, 3, 7}) into full-sized GuardedBuffer
    # for exact OOB detection at b64=7, k_sub=3, k=3 (word index = 8 * 16 * 256 = 32768)!
    total_u4 = 8 * 16 * 256
    wg_raw = [(0, 0, 0, 0)] * total_u4
    wu_raw = [(0, 0, 0, 0)] * total_u4
    wg_sc = [f32(rng.uniform(0.02, 0.2)) for _ in range(n_ff)]
    wu_sc = [f32(rng.uniform(0.02, 0.2)) for _ in range(n_ff)]
    wg_su = [rng.randint(8000, 20000) for _ in range(n_ff)]
    wu_su = [rng.randint(8000, 20000) for _ in range(n_ff)]
    sh_g_scale, sh_u_scale = f32(1.05), f32(0.95)

    sampled_b16 = (0, 15, 31)
    for b16 in sampled_b16:
        b64 = b16 >> 2
        sub16 = b16 & 3
        for kt in range(16):
            for lane64 in range(64):
                idx = b64 * 16 * 256 + kt * 256 + sub16 * 64 + lane64
                wg_raw[idx] = tuple(rng.getrandbits(32) for _ in range(4))
                wu_raw[idx] = tuple(rng.getrandbits(32) for _ in range(4))

    wg_buf = GuardedBuffer(wg_raw, "sh_gate_u4")
    wu_buf = GuardedBuffer(wu_raw, "sh_up_u4")
    sx_buf = GuardedBuffer(sx_words, "sx[512]")

    def dp_u4_vec(w: tuple[int, int, int, int], xp_off: int, acc: int) -> int:
        for i, wi in enumerate(w):
            acc = dp4a_u8(wi & 0x0F0F0F0F, sx_buf.read(xp_off + i * 8), acc)
            acc = dp4a_u8((wi >> 4) & 0x0F0F0F0F, sx_buf.read(xp_off + i * 8 + 4), acc)
        return acc

    ref_out: list[float] = []
    sim_out: list[float] = []

    for b16 in sampled_b16:
        b64 = b16 >> 2
        sub16 = b16 & 3
        # Reference: legacy w_base + kt * 256
        sp_g_ref = [0] * 64
        sp_u_ref = [0] * 64
        for k_sub in range(4):
            kt_beg = k_sub * 4
            for lane64 in range(64):
                k4 = lane64 & 3
                w_base = b64 * 16 * 256 + sub16 * 64 + lane64
                ag = au = 0
                for kt in range(kt_beg, kt_beg + 4):
                    o = w_base + kt * 256
                    xp = kt * 32 + k4
                    ag = dp_u4_vec(wg_buf.read(o), xp, ag)
                    au = dp_u4_vec(wu_buf.read(o), xp, au)
                sp_g_ref[k_sub * 16 + (lane64 >> 2)] = (sp_g_ref[k_sub * 16 + (lane64 >> 2)] + ag) & 0xFFFFFFFF
                sp_u_ref[k_sub * 16 + (lane64 >> 2)] = (sp_u_ref[k_sub * 16 + (lane64 >> 2)] + au) & 0xFFFFFFFF

        for t in range(16):
            row = b16 * 16 + t
            dg = (sp_g_ref[t] + sp_g_ref[16 + t] + sp_g_ref[32 + t] + sp_g_ref[48 + t]) & 0xFFFFFFFF
            du = (sp_u_ref[t] + sp_u_ref[16 + t] + sp_u_ref[32 + t] + sp_u_ref[48 + t]) & 0xFFFFFFFF
            ref_out.append(swiglu_u4_scalar(
                dg, du, wg_su[row], wu_su[row], wg_sc[row], wu_sc[row],
                sh_g_scale, sh_u_scale, x_sum, x_scale, k_in, sh_clamp,
            ))

        # Pre-offset + SMEM union simulation (strictly checks WAR & OOB!)
        smem = GuardedUnionSmem(O20A_SMEM_CAP_BYTES)
        smem.use_role("sf", 32, writing=True)
        smem.syncthreads()
        smem.use_role("sx", 2048, writing=True)
        smem.syncthreads()

        sp_g_sim = [0] * 64
        sp_u_sim = [0] * 64
        lane_ag = [0] * 256
        lane_au = [0] * 256
        smem.use_role("sx", 2048, writing=False)
        for tid in range(256):
            k_sub = tid >> 6
            lane64 = tid & 63
            k4 = lane64 & 3
            kt_beg = 0 if fault == "miss_kt_beg" else (k_sub * 4)
            wgp = b64 * 16 * 256 + sub16 * 64 + lane64 + kt_beg * 256
            wup = wgp
            xp = kt_beg * 32 + k4
            ag = au = 0
            g = wg_buf.read(wgp)
            for k in range(4):
                u = wu_buf.read(wup)
                ag = dp_u4_vec(g, xp, ag)
                if fault == "oob_k3_reload":
                    wgp += 256
                    g = wg_buf.read(wgp)
                elif k + 1 < 4:
                    wgp += 256
                    g = wg_buf.read(wgp)
                if fault == "xp_before_au":
                    xp += 32
                au = dp_u4_vec(u, xp, au)
                wup += 256
                if fault != "xp_before_au":
                    xp += 32
            lane_ag[tid] = ag
            lane_au[tid] = au

        # Convergent WAR barrier before writing sp_g/sp_u into union!
        if fault != "no_war_sync":
            smem.syncthreads()
        smem.use_role("sp_gu", 512, writing=True)
        for tid in range(256):
            # Re-derived coordinates strictly from tid & blockIdx.x
            ep_k_sub = tid >> 6
            ep_lane64 = tid & 63
            if (ep_lane64 & 3) == 0:
                col = ep_lane64 >> 2
                ag_sum = (lane_ag[tid] + lane_ag[tid + 1] + lane_ag[tid + 2] + lane_ag[tid + 3]) & 0xFFFFFFFF
                au_sum = (lane_au[tid] + lane_au[tid + 1] + lane_au[tid + 2] + lane_au[tid + 3]) & 0xFFFFFFFF
                sp_g_sim[ep_k_sub * 16 + col] = ag_sum
                sp_u_sim[ep_k_sub * 16 + col] = au_sum
        smem.syncthreads()
        smem.use_role("sp_gu", 512, writing=False)
        for t in range(16):
            row = b16 * 16 + t
            dg = (sp_g_sim[t] + sp_g_sim[16 + t] + sp_g_sim[32 + t] + sp_g_sim[48 + t]) & 0xFFFFFFFF
            du = (sp_u_sim[t] + sp_u_sim[16 + t] + sp_u_sim[32 + t] + sp_u_sim[48 + t]) & 0xFFFFFFFF
            sim_out.append(swiglu_u4_scalar(
                dg, du, wg_su[row], wu_su[row], wg_sc[row], wu_sc[row],
                sh_g_scale, sh_u_scale, x_sum, x_scale, k_in, sh_clamp,
            ))

    return sg_ref, ref_out, sim_out, slot_bar


# ===========================================================================
# 3. C++ / HIP Comment-Stripping, Brace-Balanced Parsing & SMEM/Guard Auditors
# ===========================================================================

def strip_comments(src: str) -> str:
    out: list[str] = []
    i, n = 0, len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
        elif c == "/" and nxt == "/":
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
            if c == '"':
                in_str = True
            elif c == "'":
                in_chr = True
            out.append(c)
            i += 1
    return "".join(out)


def find_matching_brace(s: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"Unbalanced brace at offset {open_idx}")


def extract_function_block(clean: str, fn_name: str) -> tuple[str, str, int]:
    """Return (header_including_template_and_attrs, body_inside_braces, start_offset)."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\s*\(")
    for m in pat.finditer(clean):
        # Walk backwards to check if this is a definition (followed by ')' ... '{', not ';')
        pos = m.end() - 1
        pdepth = 0
        end_paren = -1
        for i in range(pos, len(clean)):
            if clean[i] == "(":
                pdepth += 1
            elif clean[i] == ")":
                pdepth -= 1
                if pdepth == 0:
                    end_paren = i
                    break
        if end_paren < 0:
            continue
        tail = clean[end_paren + 1 :]
        tm = re.match(r"[\s\w:<>()*&,\n]*?([\{;])", tail)
        if not tm or tm.group(1) != "{":
            continue
        # Ensure it's not a call inside another function (previous non-ws token must not be '.' / '->' / '=' / '(' / ',')
        prefix = clean[: m.start()].rstrip()
        if prefix.endswith((".", "->", "=", "(", ",", "return", "!", "&&", "||")):
            continue
        brace_open = end_paren + 1 + tm.start(1)
        brace_close = find_matching_brace(clean, brace_open)
        # Capture preceding declaration header (template / __global__ / __launch_bounds__)
        hdr_start = max(0, m.start() - 320)
        # Trim to after last ';' or '}' before template/return type
        chunk = clean[hdr_start : m.start()]
        cut = max(chunk.rfind(";"), chunk.rfind("}"))
        if cut >= 0:
            hdr_start = hdr_start + cut + 1
        header = clean[hdr_start:brace_open]
        body = clean[brace_open + 1 : brace_close]
        return header, body, m.start()
    raise KeyError(f"Function definition '{fn_name}' not found")


def is_under_musa_guard(clean: str, offset: int) -> bool:
    """Verify offset lies inside an active `#if defined(__MUSA_BUILD__)` preprocessor region."""
    stack: list[bool] = []
    pos = 0
    for line in clean.splitlines(keepends=True):
        if pos >= offset:
            break
        s = line.strip()
        if re.match(r"^#\s*if\b", s) or re.match(r"^#\s*ifdef\b", s) or re.match(r"^#\s*ifndef\b", s):
            is_musa = bool(re.search(r"__MUSA_BUILD__", s)) and not bool(re.match(r"^#\s*ifndef\b", s)) and "!" not in s
            stack.append(is_musa)
        elif re.match(r"^#\s*elif\b", s):
            if stack:
                stack[-1] = bool(re.search(r"__MUSA_BUILD__", s)) and "!" not in s
        elif re.match(r"^#\s*else\b", s):
            if stack:
                stack[-1] = False
        elif re.match(r"^#\s*endif\b", s):
            if stack:
                stack.pop()
        pos += len(line)
    return any(stack)


def eval_int_expr(expr: str, env: dict[str, int]) -> int:
    """Safe integer expression evaluator for C++ SMEM array dimensions (supports ternary, arithmetic)."""
    e = expr.strip()
    e = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", e)
    # Convert C++ ternary `cond ? a : b` recursively
    def parse_ternary(s: str) -> str:
        s = s.strip()
        # Strip redundant outer parens
        while s.startswith("(") and s.endswith(")"):
            d = 0
            ok = True
            for idx, ch in enumerate(s):
                if ch == "(":
                    d += 1
                elif ch == ")":
                    d -= 1
                    if d == 0 and idx < len(s) - 1:
                        ok = False
                        break
            if ok:
                s = s[1:-1].strip()
            else:
                break
        depth = 0
        q_idx = -1
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "?" and depth == 0:
                q_idx = i
                break
        if q_idx < 0:
            return s
        # Find matching ':'
        depth = 0
        q_nest = 0
        c_idx = -1
        for i in range(q_idx + 1, len(s)):
            ch = s[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "?" and depth == 0:
                q_nest += 1
            elif ch == ":" and depth == 0:
                if q_nest == 0:
                    c_idx = i
                    break
                q_nest -= 1
        if c_idx < 0:
            return s
        cond = parse_ternary(s[:q_idx])
        t_br = parse_ternary(s[q_idx + 1 : c_idx])
        f_br = parse_ternary(s[c_idx + 1 :])
        return f"(({t_br}) if ({cond}) else ({f_br}))"

    py_e = parse_ternary(e)
    py_e = py_e.replace("&&", " and ").replace("||", " or ").replace("/", "//")
    py_e = re.sub(r"\bsizeof\s*\(\s*float\s*\)", "4", py_e)
    py_e = re.sub(r"\bsizeof\s*\(\s*(?:uint32_t|int32_t|unsigned\s+int|int)\s*\)", "4", py_e)
    py_e = re.sub(r"\bsizeof\s*\(\s*(?:uint64_t|int64_t)\s*\)", "8", py_e)
    return int(eval(py_e, {"__builtins__": {"min": min, "max": max}}, dict(env)))


TYPE_SIZES = {
    "uint8_t": 1, "int8_t": 1, "char": 1, "bool": 1,
    "uint16_t": 2, "int16_t": 2, "__half": 2,
    "uint32_t": 4, "int32_t": 4, "unsigned int": 4, "unsigned": 4, "int": 4, "float": 4,
    "uint64_t": 8, "int64_t": 8, "double": 8, "uint2": 8, "float2": 8,
    "uint4": 16, "float4": 16,
}


def prune_constexpr_inline_top8_false(body: str) -> str:
    """Remove dead `if constexpr (INLINE_TOP8) { ... }` branches (keeping `else { ... }`)."""
    out = body
    pat = re.compile(r"\bif\s+constexpr\s*\(\s*INLINE_TOP8\s*\)\s*\{")
    while True:
        m = pat.search(out)
        if not m:
            break
        open_b = m.end() - 1
        close_b = find_matching_brace(out, open_b)
        after = out[close_b + 1 :]
        em = re.match(r"\s*else\s*\{", after)
        if em:
            e_open = close_b + 1 + em.end() - 1
            e_close = find_matching_brace(out, e_open)
            out = out[: m.start()] + out[e_open + 1 : e_close] + out[e_close + 1 :]
        else:
            out = out[: m.start()] + out[close_b + 1 :]
    return out


def extract_constexpr_ints(body: str, base_env: dict[str, int]) -> dict[str, int]:
    env = dict(base_env)
    for m in re.finditer(r"\bconstexpr\s+(?:int|unsigned(?:\s+int)?|size_t)\s+(\w+)\s*=\s*([^;]+);", body):
        name, expr = m.group(1), m.group(2)
        try:
            env[name] = eval_int_expr(expr, env)
        except Exception:
            pass
    return env


def _sizeof_fields(block: str, env: dict[str, int], is_union: bool) -> int:
    """Recursively compute byte size of fields inside a struct or union body."""
    sizes: list[int] = []
    i = 0
    n = len(block)
    while i < n:
        # Skip whitespace / semicolons
        while i < n and block[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        # Check nested struct / union
        nm = re.match(r"(?:alignas\s*\([^)]*\)\s*)?(struct|union)\s*(?:\w+\s*)?\{", block[i:])
        if nm:
            sub_is_union = nm.group(1) == "union"
            b_open = i + nm.end() - 1
            b_close = find_matching_brace(block, b_open)
            sub_sz = _sizeof_fields(block[b_open + 1 : b_close], env, sub_is_union)
            # Check trailing array dims `[N]` after closing brace
            semi = block.find(";", b_close + 1)
            tail = block[b_close + 1 : semi] if semi >= 0 else ""
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", tail):
                mult *= eval_int_expr(dm.group(1), env)
            sizes.append(sub_sz * mult)
            i = (semi + 1) if semi >= 0 else n
            continue
        # Plain field declaration up to ';'
        semi = block.find(";", i)
        if semi < 0:
            break
        stmt = block[i:semi].strip()
        i = semi + 1
        if not stmt or stmt.startswith("static_assert"):
            continue
        # Strip alignas(...)
        stmt = re.sub(r"alignas\s*\([^)]*\)\s*", "", stmt).strip()
        # Match type + declarator list
        tm = re.match(r"(unsigned\s+int|uint8_t|int8_t|uint16_t|int16_t|__half|uint32_t|int32_t|uint64_t|int64_t|float4|float2|uint4|uint2|float|double|unsigned|int|char|bool)\s+(.*)", stmt)
        if not tm:
            continue
        t_sz = TYPE_SIZES[re.sub(r"\s+", " ", tm.group(1))]
        for decl in tm.group(2).split(","):
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", decl):
                mult *= eval_int_expr(dm.group(1), env)
            sizes.append(t_sz * mult)
    if not sizes:
        return 0
    return max(sizes) if is_union else sum(sizes)


def compute_static_smem_bytes(body: str, env: dict[str, int], *, include_inline_quant_helper: bool = False) -> tuple[int, list[tuple[str, int]]]:
    """Compute exact static `__shared__` byte footprint of a kernel body."""
    full_env = extract_constexpr_ints(body, env)
    items: list[tuple[str, int]] = []
    i = 0
    n = len(body)
    pat = re.compile(r"__shared__\s+")
    while i < n:
        m = pat.search(body, i)
        if not m:
            break
        j = m.end()
        # Nested union or struct?
        nm = re.match(r"(?:alignas\s*\([^)]*\)\s*)?(struct|union)\s*(?:\w+\s*)?\{", body[j:])
        if nm:
            is_u = nm.group(1) == "union"
            b_open = j + nm.end() - 1
            b_close = find_matching_brace(body, b_open)
            sz = _sizeof_fields(body[b_open + 1 : b_close], full_env, is_u)
            semi = body.find(";", b_close + 1)
            tail = body[b_close + 1 : semi].strip() if semi >= 0 else ""
            mult = 1
            for dm in re.finditer(r"\[([^\]]+)\]", tail):
                mult *= eval_int_expr(dm.group(1), full_env)
            items.append((f"{nm.group(1)} {tail or 'anon'}", sz * mult))
            i = (semi + 1) if semi >= 0 else n
        else:
            semi = body.find(";", j)
            if semi < 0:
                break
            stmt = body[j:semi].strip()
            sz = _sizeof_fields(stmt + ";", full_env, is_union=False)
            items.append((stmt, sz))
            i = semi + 1

    if include_inline_quant_helper and "inline_quant_fp32_2048_to_sx(" in body:
        # inline_quant_fp32_2048_to_sx declares __shared__ float s_wmax[8] (32B) + uint32_t s_wsum[8] (32B)
        items.append(("inline_quant_fp32_2048_to_sx::(s_wmax[8]+s_wsum[8])", 64))

    return sum(sz for _, sz in items), items


def find_global_atomics(body: str) -> list[str]:
    return re.findall(r"\b(atomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)|__hip_atomic_\w+)\b", body)


def find_local_stack_arrays(body: str) -> list[str]:
    """Detect non-__shared__ stack-allocated arrays inside a kernel body (LMEM hazard)."""
    hits: list[str] = []
    # Mask out __shared__ union/struct blocks so struct member arrays aren't misread as locals
    masked = list(body)
    for m in re.finditer(r"__shared__\s+(?:alignas\s*\([^)]*\)\s*)?(?:struct|union)\s*(?:\w+\s*)?\{", body):
        b_open = m.end() - 1
        b_close = find_matching_brace(body, b_open)
        semi = body.find(";", b_close + 1)
        end_i = (semi + 1) if semi >= 0 else (b_close + 1)
        for k in range(m.start(), end_i):
            if masked[k] != "\n":
                masked[k] = " "
    text = "".join(masked)
    arr_pat = re.compile(
        r"(?:^|[;{}])\s*(?:const\s+)?(?:unsigned\s+int|uint8_t|int8_t|uint16_t|int16_t|__half|"
        r"uint32_t|int32_t|uint64_t|int64_t|float4|float2|uint4|uint2|float|double|unsigned|int|bool)\s+"
        r"(\w+)\s*\[[^\]]+\]\s*(?:=|;)"
    )
    for line in text.splitlines():
        if "__shared__" in line or "static_assert" in line:
            continue
        for m in arr_pat.finditer(line):
            hits.append(line.strip())
    return hits


# ===========================================================================
# 4. Live Repo & Mutation Static Contract Auditors (R1.1..R1.4, R2.1..R2.3)
# ===========================================================================

def audit_r1_n8_dedup(u4_src: str) -> dict[str, list[str]]:
    """Audit R1.1..R1.4 on `imma_u4_experts.hip` source text."""
    clean = strip_comments(u4_src)
    errs: dict[str, list[str]] = {"R1.1": [], "R1.2": [], "R1.3": [], "R1.4": []}

    # --- R1.1: imma_u4_moe_decode dispatch bounds ---
    try:
        _, dec_body, _ = extract_function_block(clean, MOE_DECODE_FN)
    except KeyError as ex:
        errs["R1.1"].append(str(ex))
        dec_body = ""
    if dec_body:
        m_ud = re.search(r"const\s+bool\s+use_dedup\s*=\s*([^;]+);", dec_body)
        if not m_ud:
            errs["R1.1"].append("R1.1: missing `const bool use_dedup = ...` in imma_u4_moe_decode")
        else:
            cond = re.sub(r"\s+", " ", m_ud.group(1))
            if not re.search(r"\bn\s*>=\s*2\b", cond):
                errs["R1.1"].append(f"R1.1: use_dedup MUST strictly enforce `n >= 2` (n==1 forbidden!): got `{cond}`")
            if not re.search(r"\bn\s*<=\s*(?:8|16)\b", cond):
                errs["R1.1"].append(f"R1.1: use_dedup MUST lift ceiling to `n <= 8` or `n <= 16`: got `{cond}`")
            if re.search(r"\bn\s*>=\s*1\b", cond):
                errs["R1.1"].append("R1.1: `n >= 1` illegally drags single-row n==1 into dedup!")
        # Verify 3-way dispatch: <2>, <4>, <8>
        if not re.search(rf"{DEDUP_LAUNCHER}\s*<\s*2\s*>", dec_body):
            errs["R1.1"].append("R1.1: missing imma_launch_moe_dedup_rN<2> dispatch")
        if not re.search(rf"{DEDUP_LAUNCHER}\s*<\s*4\s*>", dec_body):
            errs["R1.1"].append("R1.1: missing imma_launch_moe_dedup_rN<4> dispatch")
        if not re.search(rf"{DEDUP_LAUNCHER}\s*<\s*8\s*>", dec_body):
            errs["R1.1"].append("R1.1: missing imma_launch_moe_dedup_rN<8> dispatch for n in 5..8")
        # Ensure `if (n == 2) ... else if (n <= 4) ... else ... <8>` ordering (not routing n=5..8 to <4>)
        m_if = re.search(r"if\s*\(\s*use_dedup\s*\)\s*\{", dec_body)
        if m_if:
            ub = dec_body[m_if.end() : find_matching_brace(dec_body, m_if.end() - 1)]
            p2 = ub.find("<2>")
            p4 = ub.find("<4>")
            p8 = ub.find("<8>")
            if not (0 <= p2 < p4 < p8):
                errs["R1.1"].append("R1.1: dedup dispatch inside `if (use_dedup)` must order <2>, <4>, <8>")
            if not re.search(r"n\s*<=\s*4", ub):
                errs["R1.1"].append("R1.1: dedup dispatch must guard `<4>` with `n <= 4` so n in {5..8} reaches `<8>`")

    # --- R1.2, R1.3, R1.4 on BOTH dedup kernels ---
    for tag, kname, is_gu in (("GU", DEDUP_GU_KERNEL, True), ("DOWN", DEDUP_DN_KERNEL, False)):
        try:
            hdr, body, off = extract_function_block(clean, kname)
        except KeyError as ex:
            errs["R1.2"].append(str(ex))
            continue

        if not is_under_musa_guard(clean, off):
            errs["R1.2"].append(f"R1.2[{tag}]: {kname} must remain inside #if defined(__MUSA_BUILD__)")

        # R1.2: static_assert allows R == 8 & s_ti holds 64 slots
        sa_m = re.search(r"static_assert\s*\(([^;]+)\);", body)
        if not sa_m or not re.search(r"\bR\s*==\s*8\b", sa_m.group(1)):
            errs["R1.2"].append(f"R1.2[{tag}]: static_assert must allow `R == 8` (got `{sa_m.group(1) if sa_m else 'none'}`)")

        body_prod = prune_constexpr_inline_top8_false(body) if is_gu else body
        # Check s_ti array dimension for R == 8.
        # Repin (Wave M10-P2 union routing scratch): bare `int32_t s_ti[...]`
        # became a union member `int32_t ids[kMaxSlots]` (kMaxSlots=R*8,
        # imma_u4_experts.hip:4356 GU / :4949 DOWN) aliased by
        # `auto& s_ti = s_ti_u.ids;` (GU) / `route.ids` (DOWN). Accept the
        # union declaration, still require it evals to >=64 slots at R==8.
        sti_m = re.search(r"\bint32_t\s+(?:s_ti|ti|ids)\s*\[([^\]]+)\]", body_prod)
        if not sti_m:
            errs["R1.2"].append(f"R1.2[{tag}]: missing `int32_t s_ti[...]` shared routing table")
        else:
            env8 = extract_constexpr_ints(body_prod, {"R": 8})
            try:
                sti_len = eval_int_expr(sti_m.group(1), env8)
            except Exception:
                sti_len = -1
            if sti_len < 64:
                errs["R1.2"].append(f"R1.2[{tag}]: s_ti length for R==8 is {sti_len} (< 64 slots!)")

        # Check s_ti load upper bound (must NOT hardcode `tid < 32` for R==8!)
        # Repin: DOWN loads via `if (tid < kMaxSlots) s_ti[tid] = ...`
        # (imma_u4_experts.hip:4975); GU loads per-group via lt<kMaxSlots
        # writes (`s_ti[grp * 8 + j]`, :4408) -- accept either guarded form,
        # still require the bound evals to >=64 at R==8.
        load_m = re.search(r"if\s*\(\s*tid\s*<\s*([^)&|]+)\)\s*[\w.->]*(?:s_ti|ti)\s*\[\s*tid\s*\]\s*=", body_prod)
        if not load_m:
            load_m = re.search(r"if\s*\(\s*(?:lt|tid)\s*<\s*([^)&|]+)\)[\s\S]{0,120}?\bs_ti\s*\[", body_prod)
        if not load_m:
            errs["R1.2"].append(f"R1.2[{tag}]: missing `if (tid < ...) s_ti[tid] = ...` routing load")
        else:
            env8 = extract_constexpr_ints(body_prod, {"R": 8})
            try:
                load_lim = eval_int_expr(load_m.group(1), env8)
            except Exception:
                load_lim = -1
            if load_lim < 64:
                errs["R1.2"].append(f"R1.2[{tag}]: s_ti load guard `tid < {load_m.group(1).strip()}` evaluates to {load_lim} < 64 for R==8!")

        # R1.3: uint64_t dst_pack (and tok_pack for GU) + 64-bit shared literal + 64-bit shift cast
        if not re.search(r"\buint64_t\s+dst_pack\b", body_prod):
            errs["R1.3"].append(f"R1.3[{tag}]: `dst_pack` MUST be `uint64_t` (32-bit overflows for cnt > 4)")
        if is_gu and not re.search(r"\buint64_t\s+tok_pack\b", body_prod):
            errs["R1.3"].append("R1.3[GU]: `tok_pack` MUST be `uint64_t` (32-bit overflows for cnt > 4)")
        if re.search(r"\b(?:dst_pack|tok_pack)\s*=\s*0x03020100[uU]?\b", body_prod):
            errs["R1.3"].append(f"R1.3[{tag}]: stale 32-bit `0x03020100u` shared-expert pack (truncates rows 4..7!)")
        if not re.search(r"\bdst_pack\s*=\s*0x0706050403020100[uU][lL]{2}\b", body_prod):
            errs["R1.3"].append(f"R1.3[{tag}]: `is_sh` MUST set `dst_pack = 0x0706050403020100ULL`")
        if is_gu and not re.search(r"\btok_pack\s*=\s*0x0706050403020100[uU][lL]{2}\b", body_prod):
            errs["R1.3"].append("R1.3[GU]: `is_sh` MUST set `tok_pack = 0x0706050403020100ULL`")
        # Forbid 32-bit shift UB `uint32_t(da) << (cnt * 8)`
        if re.search(r"\b(?:dst_pack|tok_pack)\s*\|=\s*uint32_t\s*\(", body_prod):
            errs["R1.3"].append(f"R1.3[{tag}]: 32-bit UB `uint32_t(...) << (cnt * 8)` truncates slots >= 4; MUST cast to `uint64_t(...)`!")
        if not re.search(r"\bdst_pack\s*\|=\s*uint64_t\s*\([^)]+\)\s*<<\s*\(\s*cnt\s*\*\s*8\s*\)", body_prod):
            errs["R1.3"].append(f"R1.3[{tag}]: missing `dst_pack |= uint64_t(...) << (cnt * 8)`")
        if is_gu and not re.search(r"\btok_pack\s*\|=\s*uint64_t\s*\([^)]+\)\s*<<\s*\(\s*cnt\s*\*\s*8\s*\)", body_prod):
            errs["R1.3"].append("R1.3[GU]: missing `tok_pack |= uint64_t(...) << (cnt * 8)`")

        # R1.4: 4-row chunk loop, m_sub gating, inter-chunk sync, SMEM <= 8704 B, 0 atomic, 0 LMEM
        atomics = find_global_atomics(body_prod)
        if atomics:
            errs["R1.4"].append(f"R1.4[{tag}]: global atomics forbidden (mp_21 3.65x degrade law): {atomics}")
        locals_arr = find_local_stack_arrays(body_prod)
        if locals_arr:
            errs["R1.4"].append(f"R1.4[{tag}]: non-__shared__ local array(s) violate 0-LMEM law: {locals_arr[:2]}")

        smem_b, smem_items = compute_static_smem_bytes(body_prod, {"R": 8})
        if smem_b > N8_SMEM_CAP_BYTES:
            errs["R1.4"].append(
                f"R1.4[{tag}]: static SMEM for R==8 is {smem_b} B > {N8_SMEM_CAP_BYTES} B limit ({smem_items})"
            )

        # Locate 4-row chunk loop `for (int off = 0; off < cnt; off += 4|kSubR)`
        cm = re.search(r"for\s*\(\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*cnt\s*;\s*\1\s*\+=\s*(4|\w+)\s*\)\s*\{", body_prod)
        if not cm:
            errs["R1.4"].append(f"R1.4[{tag}]: missing 4-row chunk loop `for (int off = 0; off < cnt; off += 4|kSubR)`")
        else:
            off_var = cm.group(1)
            step_tok = cm.group(2)
            env8 = extract_constexpr_ints(body_prod, {"R": 8})
            step_val = 4 if step_tok == "4" else env8.get(step_tok, -1)
            if step_val != 4:
                errs["R1.4"].append(f"R1.4[{tag}]: chunk step `{step_tok}` evaluates to {step_val} != 4 for R==8")
            chunk_body = body_prod[cm.end() : find_matching_brace(body_prod, cm.end() - 1)]

            # Must compute m_sub = min(4|kSubR, cnt - off)
            mm = re.search(rf"\bconst\s+int\s+(\w+)\s*=\s*(?:min|std::min)\s*\(\s*(?:4|{re.escape(step_tok)})\s*,\s*cnt\s*-\s*{re.escape(off_var)}\s*\)", chunk_body)
            if not mm:
                # Also allow `cnt - off < 4 ? cnt - off : 4`
                mm = re.search(rf"\bconst\s+int\s+(\w+)\s*=\s*\(?cnt\s*-\s*{re.escape(off_var)}\)?", chunk_body)
            if not mm:
                errs["R1.4"].append(f"R1.4[{tag}]: missing `m_sub = min(4, cnt - {off_var})` inside chunk loop")
            else:
                msub = mm.group(1)
                # Catch deadly shortcut: gating sub-rows on `cnt >= 2/3/4` instead of `m_sub >= 2/3/4`!
                if re.search(r"\bif\s*\(\s*cnt\s*>=\s*[234]\s*\)", chunk_body):
                    errs["R1.4"].append(
                        f"R1.4[{tag}]: FATAL `if (cnt >= 2/3/4)` inside chunk loop clobbers slot 0 when cnt==5 (m_sub==1)! MUST use `{msub} >= 2/3/4`!"
                    )
                for k_min in (2, 3, 4):
                    if not re.search(rf"\b{re.escape(msub)}\s*>=\s*{k_min}\b", chunk_body):
                        errs["R1.4"].append(f"R1.4[{tag}]: missing `{msub} >= {k_min}` sub-row guard inside chunk loop")

            # Must have fresh zeroed accumulators INSIDE the chunk loop (not leaking across chunks)
            if is_gu:
                if not re.search(r"\bunsigned\s+int\s+ag0\s*=\s*0u", chunk_body):
                    errs["R1.4"].append("R1.4[GU]: `ag0..3/au0..3` accumulators MUST be initialized to 0u inside each chunk")
                if not re.search(r"\buint4\s+g\s*=\s*wgp\s*\[\s*0\s*\]", chunk_body):
                    errs["R1.4"].append("R1.4[GU]: `g = wgp[0]` MUST reload cleanly inside each chunk")
            else:
                if not re.search(r"\bunsigned\s+int\s+a0_0\s*=\s*0u", chunk_body):
                    errs["R1.4"].append("R1.4[DOWN]: `a0_0..3/a1_0..3` accumulators MUST be initialized to 0u inside each chunk")
                if not re.search(r"\buint4\s+w0\s*=\s*wp0\s*\[\s*0\s*\]", chunk_body):
                    errs["R1.4"].append("R1.4[DOWN]: `w0 = wp0[0]` MUST reload cleanly inside each chunk")

            # Must unpack using chunk-shifted pack (`dst_pack >> (off * 8)` or `(off + j) * 8`)
            if not (
                re.search(rf"\bdst_pack\s*>>\s*\(?\s*{re.escape(off_var)}\s*\*\s*8", chunk_body)
                or re.search(rf"\(\s*{re.escape(off_var)}\s*\+\s*[0-3]\s*\)\s*\*\s*8", chunk_body)
            ):
                errs["R1.4"].append(f"R1.4[{tag}]: chunk body never shifts `dst_pack` by `{off_var} * 8` (chunk 1 overwrites chunk 0!)")

            # Must have convergent __syncthreads() at tail of chunk (after epilogue) so chunk k+1
            # cannot clobber chunk k's SMEM (`sp_g/sp_u` or `sh/s_hsc/s_hsu`)!
            # Find the last epilogue write (`out_base[` or `out_r[`) and check for __syncthreads() after it
            ep_matches = list(re.finditer(r"\b(out_base|out_r)\s*\[|\bemit_(?:row|pair)\s*\(", chunk_body))
            if not ep_matches:
                errs["R1.4"].append(f"R1.4[{tag}]: could not locate epilogue output write inside chunk loop")
            else:
                after_ep = chunk_body[ep_matches[-1].end() :]
                if "__syncthreads()" not in after_ep:
                    errs["R1.4"].append(
                        f"R1.4[{tag}]: MISSING inter-chunk convergent `__syncthreads()` after epilogue! "
                        "Fast warps starting chunk k+1 will corrupt chunk k's SMEM!"
                    )

            # In GU: if `sp_g`/`sp_u` shares a union with `sx`, verify WAR `__syncthreads()` between
            # K-loop end and `sp_g`/`sp_u` write!
            if is_gu and re.search(r"__shared__\s+(?:alignas\s*\([^)]*\)\s*)?union\b", body_prod):
                kloop_m = re.search(r"for\s*\(\s*int\s+k\s*=\s*0\s*;\s*k\s*<\s*8\s*;\s*\+\+k\s*\)\s*\{", chunk_body)
                spw_m = re.search(r"if\s*\(\s*half\s*==\s*1\s*&&\s*k4\s*==\s*0\s*\)\s*\{", chunk_body)
                if kloop_m and spw_m:
                    kloop_end = find_matching_brace(chunk_body, kloop_m.end() - 1)
                    between = chunk_body[kloop_end : spw_m.start()]
                    if "__syncthreads()" not in between:
                        errs["R1.4"].append(
                            "R1.4[GU]: SMEM union WAR RACE! Missing convergent `__syncthreads()` after K-loop "
                            "before `if (half == 1 && k4 == 0)` writes union-aliased `sp_g/sp_u`!"
                        )

    return errs


def audit_r2_o20a_reg48(repack_src: str, seams_src: str) -> dict[str, list[str]]:
    """Audit R2.1..R2.3 on `imma_repack.hip` and `seams.cpp`."""
    clean_r = strip_comments(repack_src)
    clean_s = strip_comments(seams_src)
    errs: dict[str, list[str]] = {"R2.1": [], "R2.2": [], "R2.3": []}

    # --- R2.1: 64-CTA grid, MUSA guard, launch_bounds, 0 atomic, 0 LMEM, seams toggle ---
    try:
        _, launch_body, _ = extract_function_block(clean_r, O20A_LAUNCHER)
    except KeyError as ex:
        errs["R2.1"].append(str(ex))
        launch_body = ""
    if launch_body:
        if not (
            re.search(r"n_b8\s*=\s*unsigned\s*\(\s*\(\s*w_router\.n_out\s*\+\s*7\s*\)\s*>>\s*3\s*\)", launch_body)
            or re.search(r"\(\s*w_router\.n_out\s*\+\s*7\s*\)\s*>>\s*3", launch_body)
            or re.search(r"w_router\.n_out\s*>>\s*3", launch_body)
        ) or not re.search(r"\+\s*32u?\b", launch_body):
            errs["R2.1"].append("R2.1: `imma_u8_router_shgate_shgu_r1` MUST keep 64-CTA balanced grid `(n_out+7)>>3 + 32u`")

    if "HERD_MUSA_ROUTER_SHGU" not in clean_s:
        errs["R2.1"].append("R2.1: `seams.cpp` MUST preserve `HERD_MUSA_ROUTER_SHGU` toggle")

    try:
        khdr, kbody, koff = extract_function_block(clean_r, O20A_KERNEL)
    except KeyError as ex:
        errs["R2.1"].append(str(ex))
        return errs

    if not is_under_musa_guard(clean_r, koff):
        errs["R2.1"].append("R2.1: O-20a kernel must remain inside `#if defined(__MUSA_BUILD__)`")
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", khdr):
        errs["R2.1"].append("R2.1: O-20a kernel MUST retain `__launch_bounds__(256, 4)`")
    atomics = find_global_atomics(kbody)
    if atomics:
        errs["R2.1"].append(f"R2.1: global atomics forbidden (mp_21 3.65x degrade law): {atomics}")
    locals_arr = find_local_stack_arrays(kbody)
    if locals_arr:
        errs["R2.1"].append(f"R2.1: non-__shared__ local array(s) violate 0-LMEM law: {locals_arr[:2]}")

    # --- R2.2: SMEM union <= 2,240 B + WAR __syncthreads() at every role transition ---
    if not re.search(r"__shared__\s+(?:alignas\s*\([^)]*\)\s*)?union\b", kbody):
        errs["R2.2"].append("R2.2: O-20a kernel MUST declare a `__shared__ union` reusing `sx[512]` with `sf/sr/sp_g/sp_u`")
    smem_b, smem_items = compute_static_smem_bytes(kbody, {}, include_inline_quant_helper=True)
    if smem_b > O20A_SMEM_CAP_BYTES:
        errs["R2.2"].append(
            f"R2.2: static SMEM is {smem_b} B > {O20A_SMEM_CAP_BYTES} B cap (must union sx/sf/sr/sp_g/sp_u!): {smem_items}"
        )
    # Check standalone non-union sf/sr/sp_g/sp_u declarations were eliminated
    if re.search(r"__shared__\s+unsigned\s+int\s+(?:sr|sp_g|sp_u)\s*\[", kbody):
        errs["R2.2"].append("R2.2: standalone `__shared__ unsigned int sr/sp_g/sp_u[...]` still exists outside union!")
    if re.search(r"__shared__\s+float\s+sf\s*\[", kbody):
        errs["R2.2"].append("R2.2: standalone `__shared__ float sf[8]` still exists outside union!")

    # Split kernel into Router branch (`if (blk < n_b8) { ... return; }`) and Shared_GU branch (after it)
    rb_m = re.search(r"if\s*\(\s*blk\s*<\s*n_b8\s*\)\s*\{", kbody)
    if not rb_m:
        errs["R2.2"].append("R2.2: missing `if (blk < n_b8)` Router branch")
        return errs
    rb_open = rb_m.end() - 1
    rb_close = find_matching_brace(kbody, rb_open)
    pre_router = kbody[: rb_m.start()]
    router_body = kbody[rb_open + 1 : rb_close]
    shgu_body = kbody[rb_close + 1 :]

    # Transition (a): after blk==0 sh_gate before inline_quant
    iq_m = re.search(r"inline_quant_fp32_2048_to_sx\s*\(", pre_router)
    if iq_m:
        if "__syncthreads()" not in pre_router[: iq_m.start()]:
            errs["R2.2"].append("R2.2: WAR RACE — missing `__syncthreads()` after `blk==0` sh_gate (`sf`) before `inline_quant` (`sx`)")

    # Transition (b): Router K-loop end -> convergent `__syncthreads()` -> write to `sr`
    rk_m = re.search(r"for\s*\(\s*int\s+kt\s*=\s*k_sub\s*;\s*kt\s*<\s*32\s*;\s*kt\s*\+=\s*8\s*\)\s*\{", router_body)
    srw_m = re.search(r"if\s*\(\s*k4\s*==\s*0\s*\)\s*[\w.->]*sr\s*\[", router_body)
    if not rk_m:
        errs["R2.2"].append("R2.2: missing Router SK8 loop `for (int kt = k_sub; kt < 32; kt += 8)`")
    elif not srw_m:
        errs["R2.2"].append("R2.2: missing Router `if (k4 == 0) ...sr[...] = acc;` store")
    else:
        rk_end = find_matching_brace(router_body, rk_m.end() - 1)
        between_r = router_body[rk_end : srw_m.start()]
        if "__syncthreads()" not in between_r:
            errs["R2.2"].append(
                "R2.2: SMEM union WAR RACE in Router half! Missing convergent `__syncthreads()` after K-loop "
                "before `if (k4 == 0)` writes union-aliased `sr[...]`!"
            )

    # --- R2.3: Shared_GU pre-offset pointers, fixed k < 4 loop, 0-VGPR ping-pong, epilogue coord re-derivation ---
    # Locate Shared_GU 4-tile loop
    sk_m = re.search(r"#pragma\s+unroll\s+1\s*for\s*\(([^)]+)\)\s*\{", shgu_body)
    if not sk_m:
        errs["R2.3"].append("R2.3: missing `#pragma unroll 1` 4-tile `for (...)` loop in Shared_GU half")
        return errs
    loop_hdr = sk_m.group(1)
    loop_open = sk_m.end() - 1
    loop_close = find_matching_brace(shgu_body, loop_open)
    zone_a = shgu_body[: sk_m.start()]
    zone_b = shgu_body[loop_open + 1 : loop_close]
    zone_c = shgu_body[loop_close + 1 :]

    # Transition (c): Shared_GU K-loop end -> convergent `__syncthreads()` -> write to `sp_g`/`sp_u`
    spw_m = re.search(r"\b(?:[\w.->]*sp_g|[\w.->]*\.g)\s*\[", zone_c)
    if not spw_m:
        errs["R2.3"].append("R2.3: missing `sp_g[...]` write in Shared_GU epilogue")
    else:
        if "__syncthreads()" not in zone_c[: spw_m.start()]:
            errs["R2.2"].append(
                "R2.2: SMEM union WAR RACE in Shared_GU half! Missing convergent `__syncthreads()` after K-loop "
                "before `if (k4 == 0)` writes union-aliased `sp_g/sp_u`!"
            )

    # Check fixed 4-iteration loop `for (int k = 0; k < 4; ++k)` (forbid dynamic `kt_beg`/`kt_end`)
    lm = re.match(r"\s*int\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*4\s*;\s*(?:\+\+\1|\1\+\+)\s*$", loop_hdr)
    if not lm:
        errs["R2.3"].append(
            f"R2.3: Shared_GU loop MUST use constant 4-tile header `for (int k = 0; k < 4; ++k)` "
            f"(no live `kt_beg`/`kt_end`!), got `for ({loop_hdr.strip()})`"
        )
        k_var = "k"
    else:
        k_var = lm.group(1)

    # Forbid 64-bit w_base / o / kt_beg / kt_end inside loop or cross-loop
    for bad_sym in ("w_base", "kt_end"):
        if re.search(rf"\b{bad_sym}\b", zone_b):
            errs["R2.3"].append(f"R2.3: forbidden cross-loop 64-bit/dynamic symbol `{bad_sym}` inside Shared_GU K-loop")
    if re.search(r"\b(?:wg_u4|wu_u4)\s*\[", zone_b):
        errs["R2.3"].append("R2.3: Shared_GU K-loop MUST index pre-offset `wgp`/`wup`, NOT base `wg_u4[o]`/`wu_u4[o]`!")

    # Verify pre-offset `wgp += 256u` and `wup += 256u` and `xp += 32`
    if not (re.search(r"\bwgp\s*\+=\s*256u?\b", zone_b) or re.search(r"\bwgp\s*=\s*wgp\s*\+\s*256u?\b", zone_b)):
        errs["R2.3"].append("R2.3: Shared_GU K-loop MUST advance pre-offset `wgp += 256u`")
    if not (re.search(r"\bwup\s*\+=\s*256u?\b", zone_b) or re.search(r"\bwup\s*=\s*wup\s*\+\s*256u?\b", zone_b)):
        errs["R2.3"].append("R2.3: Shared_GU K-loop MUST advance pre-offset `wup += 256u`")
    if not (re.search(r"\bxp\s*\+=\s*32u?\b", zone_b) or re.search(r"\bxp\s*=\s*xp\s*\+\s*32u?\b", zone_b)):
        errs["R2.3"].append("R2.3: Shared_GU K-loop MUST advance `xp += 32` instead of recomputing `sx + kt * 32 + k4`")

    # Verify 0-VGPR ping-pong 2-deep ordering & tail guard inside Zone B:
    # u load -> 8 ag __dp4a -> tail-guarded g reload -> 8 au __dp4a -> xp += 32 (NEVER before au!)
    ag_pos = [m.start() for m in re.finditer(r"\bag\s*=\s*__dp4a\s*\(", zone_b)]
    au_pos = [m.start() for m in re.finditer(r"\bau\s*=\s*__dp4a\s*\(", zone_b)]
    if len(ag_pos) != 8 or len(au_pos) != 8:
        errs["R2.3"].append(f"R2.3: Shared_GU K-loop must execute 8 `ag` + 8 `au` __dp4a (got {len(ag_pos)}, {len(au_pos)})")
    else:
        # Tail-guarded g reload between last ag and first au (or guarded anywhere after last ag)
        tg_m = re.search(
            rf"if\s*\(\s*(?:{re.escape(k_var)}\s*\+\s*1\s*<\s*4|{re.escape(k_var)}\s*<\s*3)\s*\)[^{{;]*(?:\{{[^}}]*\}}|[^;]*;)",
            zone_b,
        )
        if not tg_m or not re.search(r"\bg\s*=\s*(?:\*\s*wgp|wgp\s*\[)", tg_m.group(0)):
            errs["R2.3"].append(
                f"R2.3: Shared_GU K-loop MUST reload `g` in-place under tail guard `if ({k_var} + 1 < 4)` or `if ({k_var} < 3)`!"
            )
        elif tg_m.start() < ag_pos[-1]:
            errs["R2.3"].append("R2.3: in-place `g` reload happens BEFORE all 8 `ag = __dp4a(...)` finish consuming `g`!")
        # xp += 32 MUST happen STRICTLY AFTER all 8 `au = __dp4a(...)`!
        xp_m = re.search(r"\bxp\s*\+=\s*32u?\b|\bxp\s*=\s*xp\s*\+\s*32u?\b", zone_b)
        if xp_m and xp_m.start() < au_pos[-1]:
            errs["R2.3"].append("R2.3: FATAL `xp += 32` placed BEFORE `au = __dp4a(...)` completes (multiplies wrong K-tile!)")

    # Max 2 uint4 weight vars in Zone A + Zone B (0 extra VGPR)
    u4_decls = re.findall(r"\b(?:const\s+)?uint4\s+(\w+)\b", zone_a + "\n" + zone_b)
    if len(set(u4_decls)) > 2:
        errs["R2.3"].append(f"R2.3: Shared_GU declares >2 `uint4` weight vars ({set(u4_decls)}), breaking 0-VGPR ping-pong!")
    # Pre-loop `g` load must exist in Zone A
    if not re.search(r"\buint4\s+g\s*=\s*(?:\*\s*wgp|wgp\s*\[\s*0\s*\])", zone_a):
        errs["R2.3"].append("R2.3: missing pre-loop `uint4 g = wgp[0]` (or `*wgp`) in Shared_GU Zone A")

    # Epilogue coordinate re-derivation in Zone C (no live b16/k_sub/lane64/k4 carried across K-loop)
    # 1. Zone C MUST re-derive from threadIdx.x (for k_sub / lane64 / k4) AND blockIdx.x (for b16 / row)
    if not re.search(r"\b(?:tid|threadIdx\.x)\s*>>\s*6\b", zone_c):
        errs["R2.3"].append("R2.3: Shared_GU epilogue MUST re-derive `k_sub = tid >> 6` locally (avoid carrying across K-loop!)")
    if not (re.search(r"\b(?:tid|threadIdx\.x)\s*&\s*63\b", zone_c) or re.search(r"\b(?:tid|threadIdx\.x)\s*&\s*3\b", zone_c)):
        errs["R2.3"].append("R2.3: Shared_GU epilogue MUST re-derive `lane64`/`k4` from `tid` locally!")
    if not re.search(r"\b(?:blk|blockIdx\.x)\s*-\s*(?:n_b8|\(\s*\(\s*n_expert)", zone_c):
        errs["R2.3"].append("R2.3: Shared_GU epilogue MUST re-derive `b16 = blk - n_b8` (or `blockIdx.x - ...`) locally!")
    # 2. Forbid epilogue weight scale/sum pointers declared in Zone A (must stay sunk in Zone C!)
    for ep_sym in ("sh_g_sc_off", "sh_g_su_off", "sh_u_sc_off", "sh_u_su_off", "sh_h_out", "sh_clamp", "sh_g_scale", "sh_u_scale"):
        if re.search(rf"\b{ep_sym}\b", zone_a + "\n" + zone_b):
            errs["R2.3"].append(f"R2.3: epilogue param `{ep_sym}` referenced before/inside Shared_GU K-loop (register pressure!)")

    return errs


# ===========================================================================
# 5. Table-Driven Algorithm-G CCT Execution & Counterexamples (R3.1 + R3.2)
# ===========================================================================

def run_r3_n8_cct_and_counterexamples() -> None:
    """18-row Algorithm-G CCT table for n=1..8 Global Dedup + 5 adversarial counterexamples."""
    # Columns: (case_id, n, pattern, null_set, has_shared, clamp, sh_clamp)
    # Patterns:
    #   'all_unique'    : all 8*n routed experts distinct (cnt=1 everywhere)
    #   'cnt4_hot'      : 4 tokens share hotspot experts -> cnt=4 (exact 1-chunk boundary!)
    #   'cnt5_boundary' : 5 tokens share hotspot experts -> cnt=5 (chunk 0=4, chunk 1 m_sub=1!)
    #   'cnt8_all'      : all n tokens pick identical 8 experts -> cnt=n (full 2-chunk for n=8!)
    #   'mixed_12458'   : simultaneous mix of cnt in {1, 2, 4, 5, 8} across experts!
    #   'intra_dup'     : degenerate duplicate eid within same token (tests first_in_tok guard)
    #   'all_null'      : degenerate all-null expert slots
    cct_rows = [
        # (name, n, pattern, null_set, has_shared, clamp, sh_clamp)
        ("C01_n2_unique_sh",        2, "all_unique",    set(),    True,  7.0, 0.0),
        ("C02_n2_all_collide_nosh", 2, "cnt8_all",      set(),    False, 0.0, 0.0),
        ("C03_n3_mixed_sh",         3, "mixed_12458",   set(),    True,  5.0, 3.0),
        ("C04_n4_cnt4_exact_sh",    4, "cnt4_hot",      set(),    True,  7.0, 7.0),
        ("C05_n5_cnt5_msub1_sh",    5, "cnt5_boundary", set(),    True,  7.0, 0.0),  # Deadly m_sub==1 trap!
        ("C06_n5_cnt5_msub1_nosh",  5, "cnt5_boundary", set(),    False, 0.0, 0.0),
        ("C07_n5_all_unique_sh",    5, "all_unique",    set(),    True,  3.5, 2.5),
        ("C08_n6_mixed_sh",         6, "mixed_12458",   set(),    True,  7.0, 4.0),
        ("C09_n6_all_collide_sh",   6, "cnt8_all",      set(),    True,  0.0, 0.0),
        ("C10_n7_cnt5_boundary_sh", 7, "cnt5_boundary", set(),    True,  6.0, 6.0),
        ("C11_n7_intra_dup_degen",  7, "intra_dup",     set(),    True,  7.0, 0.0),
        ("C12_n8_all_unique_sh",    8, "all_unique",    set(),    True,  7.0, 0.0),
        ("C13_n8_cnt4_boundary_sh", 8, "cnt4_hot",      set(),    True,  7.0, 5.0),
        ("C14_n8_cnt5_boundary_sh", 8, "cnt5_boundary", set(),    True,  7.0, 0.0),
        ("C15_n8_all_collide_sh",   8, "cnt8_all",      set(),    True,  7.0, 7.0),
        ("C16_n8_mixed_12458_sh",   8, "mixed_12458",   set(),    True,  4.0, 2.0),
        ("C17_n8_mixed_null_exp",   8, "mixed_12458",   {0, 3},   True,  7.0, 0.0),
        ("C18_n8_all_null_degen",   8, "all_null",      set(range(64)), True, 7.0, 0.0),
    ]

    def build_ids(n: int, pattern: str, seed: int) -> list[int]:
        rng = random.Random(seed)
        if pattern == "all_unique":
            return list(range(8 * n))
        if pattern == "cnt8_all":
            return [s for _ in range(n) for s in range(8)]
        if pattern == "cnt4_hot":
            ids = []
            for t in range(n):
                if t < 4:
                    ids.extend([0, 1, 2, 3, 10 + t * 4, 11 + t * 4, 12 + t * 4, 13 + t * 4])
                else:
                    ids.extend([40 + (t - 4) * 8 + s for s in range(8)])
            return ids
        if pattern == "cnt5_boundary":
            ids = []
            for t in range(n):
                if t < 5:
                    ids.extend([0, 1, 2, 20 + t * 5, 21 + t * 5, 22 + t * 5, 23 + t * 5, 24 + t * 5])
                else:
                    ids.extend([60 + (t - 5) * 8 + s for s in range(8)])
            return ids
        if pattern == "mixed_12458":
            # Constructs exact mix: eid 0 appears n times (8 for n=8), eid 1 appears min(5,n),
            # eid 2 appears min(4,n), eid 3 appears min(2,n), remaining unique!
            ids = []
            nxt_u = 16
            for t in range(n):
                row = [0]
                if t < 5:
                    row.append(1)
                if t < 4:
                    row.append(2)
                if t < 2:
                    row.append(3)
                while len(row) < 8:
                    row.append(nxt_u)
                    nxt_u += 1
                rng.shuffle(row)  # Shuffle slot positions to stress non-zero slot indices!
                ids.extend(row)
            return ids
        if pattern == "intra_dup":
            ids = []
            for t in range(n):
                # Deliberately repeat eid 0 twice inside token 0 and token 4
                if t in (0, 4):
                    ids.extend([0, 0, 1, 2, 3, 4, 5, 6])
                else:
                    ids.extend([0, 10 + t, 20 + t, 30 + t, 40 + t, 50 + t, 60 + t, 70 + t])
            return ids
        if pattern == "all_null":
            return [s for _ in range(n) for s in range(8)]
        raise ValueError(pattern)

    for idx, (cid, n, pat, nulls, has_sh, cl, sh_cl) in enumerate(cct_rows):
        d_ids = build_ids(n, pat, 1000 + idx)
        prob = make_synthetic_moe_problem(
            seed=2000 + idx, n=n, d_ids=d_ids, null_experts=nulls,
            clamp=cl, sh_clamp=sh_cl, has_shared=has_sh,
        )
        ref_h, ref_sh, ref_d, ref_so = run_moe_non_dedup_oracle(prob)
        sim = run_moe_dedup_n8_sim(prob)

        # 0-ULP bit-exactness across all 4 outputs!
        for oname, got, exp in (
            ("h_buf", sim.h_buf, ref_h),
            ("sh_h_buf", sim.sh_h_buf, ref_sh),
            ("d_buf", sim.d_buf, ref_d),
            ("sh_out", sim.sh_out, ref_so),
        ):
            assert len(got) == len(exp), f"{cid} {oname} len mismatch"
            for i, (g, e) in enumerate(zip(got, exp)):
                assert f32_bits(g) == f32_bits(e), f"{cid} {oname}[{i}] bit mismatch: got={g} exp={e}"

        # Exact mathematical weight-read accounting!
        kSubR = 2 if n == 2 else 4
        exp_sh_reads = math.ceil(n / kSubR) if has_sh else 0
        assert sim.shared_gu_weight_reads == exp_sh_reads, f"{cid}: sh GU reads {sim.shared_gu_weight_reads} != {exp_sh_reads}"
        assert sim.shared_dn_weight_reads == exp_sh_reads, f"{cid}: sh DN reads {sim.shared_dn_weight_reads} != {exp_sh_reads}"
        if pat != "intra_dup":
            # Count unique non-null experts & per-expert multiplicity
            counts: dict[int, int] = {}
            for a, eid in enumerate(d_ids):
                if eid not in nulls:
                    counts[eid] = counts.get(eid, 0) + 1
            exp_r_reads = sum(math.ceil(c / kSubR) for c in counts.values())
            assert sim.routed_gu_weight_reads == exp_r_reads, (
                f"{cid}: routed GU reads {sim.routed_gu_weight_reads} != exact ceil(c/4) sum {exp_r_reads}"
            )
            assert sim.routed_dn_weight_reads == exp_r_reads, (
                f"{cid}: routed DN reads {sim.routed_dn_weight_reads} != exact ceil(c/4) sum {exp_r_reads}"
            )

    # --- 6 Adversarial Fault-Injection Counterexamples for n=8 Dedup ---
    p_n5_sh = make_synthetic_moe_problem(
        seed=9001, n=5, d_ids=build_ids(5, "cnt5_boundary", 9001), null_experts=set(), has_shared=True
    )
    ref_n5_sh = run_moe_non_dedup_oracle(p_n5_sh)
    p_n5_nosh = make_synthetic_moe_problem(
        seed=9002, n=5, d_ids=build_ids(5, "cnt5_boundary", 9002), null_experts=set(), has_shared=False
    )
    ref_n5_nosh = run_moe_non_dedup_oracle(p_n5_nosh)

    for label, prob_ce, ref_ce, fault_name, expect_exc in (
        ("CE1_u32_pack_trunc", p_n5_sh, ref_n5_sh, "u32_pack_trunc", None),
        ("CE2a_cnt_instead_msub_shared_oob", p_n5_sh, ref_n5_sh, "cnt_instead_msub", IndexError),
        ("CE2b_cnt_instead_msub_routed_clobber_slot0", p_n5_nosh, ref_n5_nosh, "cnt_instead_msub", None),
        ("CE3_sti_32_trunc", p_n5_sh, ref_n5_sh, "sti_32_trunc", None),
        ("CE4_no_chunk_zero_acc", p_n5_sh, ref_n5_sh, "no_chunk_zero_acc", None),
        ("CE5_no_chunk_sync_war", p_n5_sh, ref_n5_sh, "no_chunk_sync_war", RuntimeError),
    ):
        caught = False
        try:
            bad = run_moe_dedup_n8_sim(prob_ce, fault=fault_name)
            if expect_exc is None:
                # Must visibly diverge from 0-ULP oracle!
                if (
                    any(f32_bits(a) != f32_bits(b) for a, b in zip(bad.h_buf, ref_ce[0]))
                    or any(f32_bits(a) != f32_bits(b) for a, b in zip(bad.sh_h_buf, ref_ce[1]))
                    or any(f32_bits(a) != f32_bits(b) for a, b in zip(bad.d_buf, ref_ce[2]))
                    or any(f32_bits(a) != f32_bits(b) for a, b in zip(bad.sh_out, ref_ce[3]))
                ):
                    caught = True
        except (IndexError, RuntimeError) as exc:
            caught = expect_exc is not None and isinstance(exc, expect_exc)
        assert caught, f"Counterexample '{label}' (fault='{fault_name}') was NOT caught by n=8 dedup simulator!"


def run_r3_o20a_cct_and_counterexamples() -> None:
    """12-row Algorithm-G CCT table for O-20a pre-offset + SMEM union + 3 fault counterexamples."""
    cct_rows = [
        # (cid, shgate_bf16, sh_clamp, n_expert, zero_x, extreme_x, has_bar)
        ("O01_f32_cl0_e256_bar",     False, 0.0, 256, False, False, True),
        ("O02_bf16_cl0_e256_bar",    True,  0.0, 256, False, False, True),
        ("O03_f32_cl7_e256_bar",     False, 7.0, 256, False, False, True),
        ("O04_bf16_cl2p5_e256_bar",  True,  2.5, 256, False, False, True),
        ("O05_f32_cl0_e64_nobar",    False, 0.0, 64,  False, False, False),
        ("O06_bf16_cl7_e64_nobar",   True,  7.0, 64,  False, False, False),
        ("O07_f32_zero_x_e256",      False, 7.0, 256, True,  False, True),
        ("O08_bf16_zero_x_e256",     True,  0.0, 256, True,  False, False),
        ("O09_f32_extreme_x_cl7",    False, 7.0, 256, False, True,  True),
        ("O10_bf16_extreme_x_cl2p5", True,  2.5, 256, False, True,  True),
        ("O11_f32_extreme_cl0",      False, 0.0, 256, False, True,  False),
        ("O12_bf16_cl1_e256_bar",    True,  1.0, 256, False, False, True),
    ]
    for idx, (cid, bf16, cl, nexp, zx, ex, bar) in enumerate(cct_rows):
        sg, ref, sim, sb = run_o20a_shgu_preoffset_sim(
            seed=3000 + idx, shgate_bf16=bf16, sh_clamp=cl, n_expert=nexp,
            zero_x=zx, extreme_x=ex, has_slot_bar=bar,
        )
        assert math.isfinite(sg), f"{cid}: non-finite sg_out"
        assert len(ref) == len(sim) == 3 * 16
        for i, (g, e) in enumerate(zip(sim, ref)):
            assert f32_bits(g) == f32_bits(e), f"{cid} out[{i}] 0-ULP mismatch: got={g} exp={e}"
        if bar:
            assert sb is not None
            for s in range(16):
                assert sb[s * 16] == 0, f"{cid}: slot_bar[{s}*16] not zeroed"
                assert sb[s * 16 + 1] == 0xDEADBEEF, f"{cid}: slot_bar corrupted neighbor slot!"

    # --- 4 Adversarial Fault-Injection Counterexamples for O-20a ---
    for fault_name, expect_exc in (
        ("miss_kt_beg", None),
        ("oob_k3_reload", IndexError),
        ("xp_before_au", IndexError),
        ("no_war_sync", RuntimeError),
    ):
        caught = False
        try:
            _, ref, sim, _ = run_o20a_shgu_preoffset_sim(
                seed=9100, shgate_bf16=False, sh_clamp=7.0, n_expert=256, fault=fault_name,
            )
            if expect_exc is None:
                caught = any(f32_bits(a) != f32_bits(b) for a, b in zip(sim, ref))
        except (IndexError, RuntimeError) as exc:
            caught = expect_exc is not None and isinstance(exc, expect_exc)
        assert caught, f"Counterexample fault '{fault_name}' was NOT caught by O-20a simulator!"


# ===========================================================================
# 6. Meta-QA Self-Verification: 2 Golden Coding Styles (0 FP) + 16 Mutants
# ===========================================================================

GOLDEN_U4_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
template <int R, bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, R == 2 ? 4 : 3)
imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
                                              const float* __restrict__ rl, int n_expert,
                                              int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                              const uint32_t* __restrict__ x_u32,
                                              const float* __restrict__ x_scales,
                                              const uint32_t* __restrict__ x_sums,
                                              float* __restrict__ h_buf,
                                              size_t gate_off, size_t up_off,
                                              size_t gu_scales_off, size_t gu_wsums_off,
                                              int n, int rr, float clamp_limit,
                                              const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                              const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                              float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = (R == 2) ? 2 : 4;
    const int b32 = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);

    __shared__ int32_t s_ti[R * 8];
    __shared__ union {
        uint32_t sx[kSubR * 512];
        struct {
            unsigned int g[kSubR * 32];
            unsigned int u[kSubR * 32];
        } sp;
    } smem_u;

    if (!is_sh) {
        if constexpr (INLINE_TOP8) {
            __shared__ float s_tv[32];
        } else {
            if (tid < R * 8) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
            __syncthreads();
        }
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    uint64_t tok_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        dst_pack = 0x0706050403020100ULL;
        tok_pack = 0x0706050403020100ULL;
    } else {
        const int tok = a >> 3;
        const int slot = a & 7;
        eid = s_ti[a];
        cnt = 1;
        dst_pack = uint64_t(a);
        tok_pack = uint64_t(tok);
        for (int tn = tok + 1; tn < n; ++tn) {
            for (int s = 0; s < 8; ++s) {
                if (s_ti[tn * 8 + s] == eid) {
                    const int da = tn * 8 + s;
                    dst_pack |= uint64_t(da) << (cnt * 8);
                    tok_pack |= uint64_t(tn) << (cnt * 8);
                    ++cnt;
                    break;
                }
            }
        }
    }

    const uint4* wgp = reinterpret_cast<const uint4*>(sh_gate_base);
    const uint4* wup = reinterpret_cast<const uint4*>(sh_up_base);
    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const int kt_beg = half * 8;
    float* out_base = h_buf;

    for (int off = 0; off < cnt; off += 4) {
        const int m_sub = min(4, cnt - off);
        const uint64_t sub_dst = dst_pack >> (off * 8);
        const uint64_t sub_tok = tok_pack >> (off * 8);
        uint32_t* sx = smem_u.sx;
        sx[tid] = x_u32[size_t(sub_tok & 0xFFu) * 512u + tid];
        if (m_sub >= 2) sx[512 + tid] = x_u32[size_t((sub_tok >> 8) & 0xFFu) * 512u + tid];
        if constexpr (kSubR == 4) {
            if (m_sub >= 3) sx[1024 + tid] = x_u32[size_t((sub_tok >> 16) & 0xFFu) * 512u + tid];
            if (m_sub >= 4) sx[1536 + tid] = x_u32[size_t((sub_tok >> 24) & 0xFFu) * 512u + tid];
        }
        __syncthreads();

        unsigned int ag0 = 0u, ag1 = 0u, ag2 = 0u, ag3 = 0u;
        unsigned int au0 = 0u, au1 = 0u, au2 = 0u, au3 = 0u;
        uint4 g = wgp[0];
        uint4 u = wup[0];
#pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            const int ko = (kt_beg + k) * 32 + k4;
            ag0 = __dp4a(g.x & 0x0F0F0F0Fu, sx[ko], ag0);
            if (m_sub >= 2) ag1 = __dp4a(g.x & 0x0F0F0F0Fu, sx[512 + ko], ag1);
            if constexpr (kSubR == 4) {
                if (m_sub >= 3) ag2 = __dp4a(g.x & 0x0F0F0F0Fu, sx[1024 + ko], ag2);
                if (m_sub >= 4) ag3 = __dp4a(g.x & 0x0F0F0F0Fu, sx[1536 + ko], ag3);
            }
            if (k + 1 < 8) g = wgp[size_t(k + 1) * 256u];
            au0 = __dp4a(u.x & 0x0F0F0F0Fu, sx[ko], au0);
            if (k + 1 < 8) u = wup[size_t(k + 1) * 256u];
        }
        __syncthreads();
        if (half == 1 && k4 == 0) {
            const int col = lt >> 2;
            smem_u.sp.g[col] = ag0; smem_u.sp.u[col] = au0;
            if (m_sub >= 2) { smem_u.sp.g[32 + col] = ag1; smem_u.sp.u[32 + col] = au1; }
            if constexpr (kSubR == 4) {
                if (m_sub >= 3) { smem_u.sp.g[64 + col] = ag2; smem_u.sp.u[64 + col] = au2; }
                if (m_sub >= 4) { smem_u.sp.g[96 + col] = ag3; smem_u.sp.u[96 + col] = au3; }
            }
        }
        __syncthreads();
        if (half == 0 && k4 == 0) {
            const int col = lt >> 2;
            const int row = b32 * 32 + col;
            out_base[size_t(sub_dst & 0xFFu) * 512u + row] = float(ag0 + smem_u.sp.g[col]);
            if (m_sub >= 2) out_base[size_t((sub_dst >> 8) & 0xFFu) * 512u + row] = float(ag1 + smem_u.sp.g[32 + col]);
            if constexpr (kSubR == 4) {
                if (m_sub >= 3) out_base[size_t((sub_dst >> 16) & 0xFFu) * 512u + row] = float(ag2 + smem_u.sp.g[64 + col]);
                if (m_sub >= 4) out_base[size_t((sub_dst >> 24) & 0xFFu) * 512u + row] = float(ag3 + smem_u.sp.g[96 + col]);
            }
        }
        if (off + 4 < cnt) __syncthreads();
    }
}

template <int R, bool HAS_SHARED>
__global__ void __launch_bounds__(256, 3)
imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(const void* const* __restrict__ d_slots_layer,
                                                          const int32_t* __restrict__ d_ids,
                                                          const float* __restrict__ h_buf,
                                                          float* __restrict__ d_buf,
                                                          size_t down_off, size_t d_scales_off, size_t d_wsums_off,
                                                          int n_embd, int n, int rr,
                                                          const uint8_t* __restrict__ sh_down_base,
                                                          size_t sh_d_sc_off, size_t sh_d_su_off,
                                                          const float* __restrict__ sh_h_buf,
                                                          float* __restrict__ sh_out, float sh_d_scale) {
    static_assert(R == 2 || R == 4 || R == 8);
    constexpr int kSubR = (R == 2) ? 2 : 4;
    const int bx = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);

    __shared__ int32_t s_ti[R * 8];
    __shared__ uint32_t sh[kSubR * 128];
    __shared__ float s_wmax[8];
    __shared__ uint32_t s_wsum[8];
    __shared__ float s_hsc[kSubR];
    __shared__ uint32_t s_hsu[kSubR];

    if (!is_sh) {
        if (tid < R * 8) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }

    int cnt = 0;
    uint64_t dst_pack = 0ULL;
    int eid = 0;
    if (is_sh) {
        cnt = n;
        dst_pack = 0x0706050403020100ULL;
    } else {
        const int tok = a >> 3;
        eid = s_ti[a];
        cnt = 1;
        dst_pack = uint64_t(a);
        for (int tn = tok + 1; tn < n; ++tn) {
            for (int s = 0; s < 8; ++s) {
                if (s_ti[tn * 8 + s] == eid) {
                    const int da = tn * 8 + s;
                    dst_pack |= uint64_t(da) << (cnt * 8);
                    ++cnt;
                    break;
                }
            }
        }
    }
    const uint4* wp0 = reinterpret_cast<const uint4*>(sh_down_base);
    const uint4* wp1 = wp0 + 1024;
    const int k4 = tid & 3;
    float* out_base = d_buf;

    for (int off = 0; off < cnt; off += 4) {
        const int m_sub = min(4, cnt - off);
        const uint64_t sub_dst = dst_pack >> (off * 8);
        __syncthreads();
        unsigned int a0_0 = 0u, a0_1 = 0u, a0_2 = 0u, a0_3 = 0u;
        unsigned int a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
        uint4 w0 = wp0[0];
        uint4 w1 = wp1[0];
#pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            const int ko = kt * 32 + k4;
            a0_0 = __dp4a(w0.x, sh[ko], a0_0);
            if (m_sub >= 2) a0_1 = __dp4a(w0.x, sh[128 + ko], a0_1);
            if constexpr (kSubR == 4) {
                if (m_sub >= 3) a0_2 = __dp4a(w0.x, sh[256 + ko], a0_2);
                if (m_sub >= 4) a0_3 = __dp4a(w0.x, sh[384 + ko], a0_3);
            }
            if (kt + 1 < 4) w0 = wp0[size_t(kt + 1) * 256u];
            if (kt + 1 < 4) w1 = wp1[size_t(kt + 1) * 256u];
        }
        if (k4 == 0) {
            float* out_r = out_base + size_t(sub_dst & 0xFFu) * size_t(n_embd);
            out_r[0] = float(a0_0);
            if (m_sub >= 2) out_base[size_t((sub_dst >> 8) & 0xFFu) * size_t(n_embd)] = float(a0_1);
            if constexpr (kSubR == 4) {
                if (m_sub >= 3) out_base[size_t((sub_dst >> 16) & 0xFFu) * size_t(n_embd)] = float(a0_2);
                if (m_sub >= 4) out_base[size_t((sub_dst >> 24) & 0xFFu) * size_t(n_embd)] = float(a0_3);
            }
        }
        if (off + 4 < cnt) __syncthreads();
    }
}

bool imma_u4_moe_decode(int n) {
    const bool use_dedup =
        imma_musa_moe_dedup_enabled() && (n >= 2 && n <= 8) && !info.is_u3;
    if (use_dedup) {
        if (n == 2) {
            imma_launch_moe_dedup_rN<2>();
        } else if (n <= 4) {
            imma_launch_moe_dedup_rN<4>();
        } else {
            imma_launch_moe_dedup_rN<8>();
        }
        return true;
    }
    return false;
}
#endif
"""

# Style B: union includes s_ti + `off += kSubR` + `cnt - off` indexing via `(off + j) * 8`
GOLDEN_U4_STYLE_B = (
    GOLDEN_U4_STYLE_A
    .replace(
        "    __shared__ int32_t s_ti[R * 8];\n    __shared__ union {\n",
        "    __shared__ union {\n        int32_t s_ti[R * 8];\n",
    )
    .replace("if (tid < R * 8) s_ti[tid]", "if (tid < R * 8) smem_u.s_ti[tid]")
    .replace("eid = s_ti[a];", "eid = smem_u.s_ti[a];")
    .replace("s_ti[tn * 8 + s]", "smem_u.s_ti[tn * 8 + s]")
    .replace("for (int off = 0; off < cnt; off += 4)", "for (int off = 0; off < cnt; off += kSubR)")
    .replace("const int m_sub = min(4, cnt - off);", "const int m_sub = min(kSubR, cnt - off);")
    .replace("if (off + 4 < cnt) __syncthreads();", "if (off + kSubR < cnt) __syncthreads();")
)

GOLDEN_REPACK_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_shgu_inline_r1_kernel(const uint4* __restrict__ w64,
                                            const float* __restrict__ w_scales,
                                            const uint32_t* __restrict__ w_sums,
                                            const void* __restrict__ w_shgate,
                                            const uint8_t* __restrict__ sh_gate_base,
                                            size_t sh_g_sc_off, size_t sh_g_su_off,
                                            const uint8_t* __restrict__ sh_up_base,
                                            size_t sh_u_sc_off, size_t sh_u_su_off,
                                            const float* __restrict__ xn_f32,
                                            uint32_t* __restrict__ xn_u32_out,
                                            float* __restrict__ xn_sc_out,
                                            uint32_t* __restrict__ xn_su_out,
                                            float* __restrict__ rl_out,
                                            float* __restrict__ sg_out,
                                            float* __restrict__ sh_h_out,
                                            uint32_t* __restrict__ moe_slot_bar,
                                            float router_scale, float sh_g_scale, float sh_u_scale,
                                            float sh_clamp, int n_expert) {
    const int blk = int(blockIdx.x);
    const int n_b8 = (n_expert + 7) >> 3;
    const int tid = int(threadIdx.x);

    __shared__ union {
        uint32_t sx[512];
        float sf[8];
        unsigned int sr[64];
        struct {
            unsigned int g[64];
            unsigned int u[64];
        } sp;
    } smem_u;

    if (blk == 0) {
        float acc = 0.0f;
        const float tot = imma_block_sum_f_256_shfl(acc, smem_u.sf);
        if (tid == 0) sg_out[0] = tot;
        __syncthreads();
    }

    float x_scale;
    uint32_t x_sum;
    inline_quant_fp32_2048_to_sx(xn_f32, smem_u.sx, x_scale, x_sum);

    if (blk < n_b8) {
        const int b64 = blk >> 3;
        const int sub16 = (blk >> 1) & 3;
        const int sub8 = blk & 1;
        const int lane32 = tid & 31;
        const int k_sub = tid >> 5;
        const int k4 = tid & 3;
        const uint4* wp = w64 + ((size_t(b64) * 32u * 4u + size_t(sub16)) * 64u + size_t(sub8) * 32u + size_t(lane32));
        unsigned int acc = 0u;
        uint4 wv = wp[size_t(k_sub) * 256u];
#pragma unroll 1
        for (int kt = k_sub; kt < 32; kt += 8) {
            const uint4 wv_nxt = (kt + 8 < 32) ? wp[size_t(kt + 8) * 256u] : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t* xp = smem_u.sx + kt * 16 + k4;
            acc = __dp4a(wv.x, xp[0], acc);
            acc = __dp4a(wv.y, xp[4], acc);
            acc = __dp4a(wv.z, xp[8], acc);
            acc = __dp4a(wv.w, xp[12], acc);
            wv = wv_nxt;
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        __syncthreads();
        if (k4 == 0) smem_u.sr[k_sub * 8 + (lane32 >> 2)] = acc;
        __syncthreads();
        if (tid < 8) {
            const int mr = blk * 8 + tid;
            if (mr < n_expert) rl_out[mr] = float(smem_u.sr[tid]);
        }
        return;
    }

    if (blk - n_b8 >= 32) return;
    const uint4* wgp;
    const uint4* wup;
    const uint32_t* xp;
    {
        const int b16 = blk - n_b8;
        const int k_sub = tid >> 6;
        const int lane64 = tid & 63;
        const int k4 = lane64 & 3;
        const int b64 = b16 >> 2;
        const int sub16 = b16 & 3;
        const size_t base_off = size_t(b64) * 16u * 256u + size_t(sub16) * 64u + size_t(lane64) + size_t(k_sub * 4) * 256u;
        wgp = reinterpret_cast<const uint4*>(sh_gate_base) + base_off;
        wup = reinterpret_cast<const uint4*>(sh_up_base) + base_off;
        xp = smem_u.sx + (k_sub * 4) * 32 + k4;
    }

    unsigned int ag = 0u, au = 0u;
    uint4 g = wgp[0];
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
        const uint4 u = wup[0];
        ag = __dp4a(g.x & 0x0F0F0F0Fu, xp[0],  ag); ag = __dp4a((g.x >> 4) & 0x0F0F0F0Fu, xp[4],  ag);
        ag = __dp4a(g.y & 0x0F0F0F0Fu, xp[8],  ag); ag = __dp4a((g.y >> 4) & 0x0F0F0F0Fu, xp[12], ag);
        ag = __dp4a(g.z & 0x0F0F0F0Fu, xp[16], ag); ag = __dp4a((g.z >> 4) & 0x0F0F0F0Fu, xp[20], ag);
        ag = __dp4a(g.w & 0x0F0F0F0Fu, xp[24], ag); ag = __dp4a((g.w >> 4) & 0x0F0F0F0Fu, xp[28], ag);
        if (k + 1 < 4) { wgp += 256u; g = wgp[0]; }
        au = __dp4a(u.x & 0x0F0F0F0Fu, xp[0],  au); au = __dp4a((u.x >> 4) & 0x0F0F0F0Fu, xp[4],  au);
        au = __dp4a(u.y & 0x0F0F0F0Fu, xp[8],  au); au = __dp4a((u.y >> 4) & 0x0F0F0F0Fu, xp[12], au);
        au = __dp4a(u.z & 0x0F0F0F0Fu, xp[16], au); au = __dp4a((u.z >> 4) & 0x0F0F0F0Fu, xp[20], au);
        au = __dp4a(u.w & 0x0F0F0F0Fu, xp[24], au); au = __dp4a((u.w >> 4) & 0x0F0F0F0Fu, xp[28], au);
        wup += 256u;
        xp += 32;
    }

    ag += __shfl_xor_sync(0xffffffffu, ag, 1); ag += __shfl_xor_sync(0xffffffffu, ag, 2);
    au += __shfl_xor_sync(0xffffffffu, au, 1); au += __shfl_xor_sync(0xffffffffu, au, 2);
    __syncthreads();
    {
        const int ep_k_sub = tid >> 6;
        const int ep_lane64 = tid & 63;
        if ((ep_lane64 & 3) == 0) {
            smem_u.sp.g[ep_k_sub * 16 + (ep_lane64 >> 2)] = ag;
            smem_u.sp.u[ep_k_sub * 16 + (ep_lane64 >> 2)] = au;
        }
    }
    __syncthreads();
    if (tid < 16) {
        const int b16 = blk - n_b8;
        const int row = b16 * 16 + tid;
        const uint32_t dg = smem_u.sp.g[tid] + smem_u.sp.g[16 + tid] + smem_u.sp.g[32 + tid] + smem_u.sp.g[48 + tid];
        const uint32_t du = smem_u.sp.u[tid] + smem_u.sp.u[16 + tid] + smem_u.sp.u[32 + tid] + smem_u.sp.u[48 + tid];
        const float* wg_sc = reinterpret_cast<const float*>(sh_gate_base + sh_g_sc_off);
        const uint32_t* wg_sum = reinterpret_cast<const uint32_t*>(sh_gate_base + sh_g_su_off);
        const float* wu_sc = reinterpret_cast<const float*>(sh_up_base + sh_u_sc_off);
        const uint32_t* wu_sum = reinterpret_cast<const uint32_t*>(sh_up_base + sh_u_su_off);
        const int32_t sg_i = int32_t(dg - (wg_sum[row] << 7) - (x_sum << 3) + (2048u << 10));
        const int32_t su_i = int32_t(du - (wu_sum[row] << 7) - (x_sum << 3) + (2048u << 10));
        float gv = float(sg_i) * (wg_sc[row] * sh_g_scale * x_scale);
        float uv = float(su_i) * (wu_sc[row] * sh_u_scale * x_scale);
        if (sh_clamp > 0.0f) { gv = fminf(gv, sh_clamp); uv = fminf(fmaxf(uv, -sh_clamp), sh_clamp); }
        sh_h_out[row] = (gv / (1.0f + __expf(-gv))) * uv;
    }
}

bool imma_u8_router_shgate_shgu_r1(const ImmaU8Meta& w_router) {
    const unsigned n_b8 = unsigned((w_router.n_out + 7) >> 3);
    const unsigned grid_x = n_b8 + 32u;
    (void)grid_x;
    return true;
}
#endif
"""

GOLDEN_REPACK_STYLE_B = (
    GOLDEN_REPACK_STYLE_A
    .replace("if (k + 1 < 4) { wgp += 256u; g = wgp[0]; }", "if (k < 3) g = wgp[256u]; wgp += 256u;")
    .replace("const int b16 = blk - n_b8;\n        const int row = b16 * 16 + tid;", "const int row = (blockIdx.x - n_b8) * 16 + tid;")
)

GOLDEN_SEAMS = 'static const bool router_shgu_on = [] { const char* v = std::getenv("HERD_MUSA_ROUTER_SHGU"); return v && v[0] == \'1\'; }();'


def run_meta_qa_self_check() -> None:
    """Verify 0 false positives on 2 distinct Golden styles + 16/16 single-fault mutants killed."""
    # 1) Zero false positives on both golden styles
    for gname, u4_g, rep_g in (
        ("StyleA", GOLDEN_U4_STYLE_A, GOLDEN_REPACK_STYLE_A),
        ("StyleB", GOLDEN_U4_STYLE_B, GOLDEN_REPACK_STYLE_B),
    ):
        e1 = audit_r1_n8_dedup(u4_g)
        e2 = audit_r2_o20a_reg48(rep_g, GOLDEN_SEAMS)
        flat = [msg for d in (e1, e2) for msgs in d.values() for msg in msgs]
        assert not flat, f"Meta-QA FALSE POSITIVE on Golden {gname}: {flat}"

    # 2) 16 Single-Fault Adversarial Mutations (each MUST be killed by its exact expected rule!)
    mutations: list[tuple[str, str, Callable[[], tuple[str, str, str]]]] = [
        ("M01_n4_cap_still_present", "R1.1",
         lambda: (GOLDEN_U4_STYLE_A.replace("n <= 8", "n <= 4"), GOLDEN_REPACK_STYLE_A, GOLDEN_SEAMS)),
        ("M02_n1_dragged_into_dedup", "R1.1",
         lambda: (GOLDEN_U4_STYLE_A.replace("n >= 2", "n >= 1"), GOLDEN_REPACK_STYLE_A, GOLDEN_SEAMS)),
        ("M03_missing_r8_dispatch", "R1.1",
         lambda: (GOLDEN_U4_STYLE_A.replace("imma_launch_moe_dedup_rN<8>()", "imma_launch_moe_dedup_rN<4>()"), GOLDEN_REPACK_STYLE_A, GOLDEN_SEAMS)),
        ("M04_static_assert_missing_r8", "R1.2",
         lambda: (GOLDEN_U4_STYLE_A.replace("R == 2 || R == 4 || R == 8", "R == 2 || R == 4", 1), GOLDEN_REPACK_STYLE_A, GOLDEN_SEAMS)),
        ("M05_sti_truncated_at_32", "R1.2",
         lambda: (GOLDEN_U4_STYLE_A.replace("if (tid < R * 8) s_ti[tid]", "if (tid < 32) s_ti[tid]", 1), GOLDEN_REPACK_STYLE_A, GOLDEN_SEAMS)),
        ("M06a_u32_dst_pack", "R1.3",
         lambda: (GOLDEN_U4_STYLE_A.replace("uint64_t dst_pack = 0ULL;", "uint32_t dst_pack = 0u;", 1), GOLDEN_REPACK_STYLE_A, GOLDEN_SEAMS)),
        ("M06b_u32_shift_ub", "R1.3",
         lambda: (GOLDEN_U4_STYLE_A.replace("dst_pack |= uint64_t(da) << (cnt * 8);", "dst_pack |= uint32_t(da) << (cnt * 8);", 1), GOLDEN_REPACK_STYLE_A, GOLDEN_SEAMS)),
        ("M07_n8_smem_16kb_blowup", "R1.4",
         lambda: (GOLDEN_U4_STYLE_A.replace("uint32_t sx[kSubR * 512];", "uint32_t sx[R * 512];", 1), GOLDEN_REPACK_STYLE_A, GOLDEN_SEAMS)),
        ("M08_cnt_instead_of_msub_clobber_slot0", "R1.4",
         lambda: (GOLDEN_U4_STYLE_A.replace("if (m_sub >= 2) ag1", "if (cnt >= 2) ag1", 1), GOLDEN_REPACK_STYLE_A, GOLDEN_SEAMS)),
        ("M09_missing_interchunk_sync", "R1.4",
         lambda: (GOLDEN_U4_STYLE_A.replace("if (off + 4 < cnt) __syncthreads();", "", 1), GOLDEN_REPACK_STYLE_A, GOLDEN_SEAMS)),
        ("M10_atomic_in_dedup_kernel", "R1.4",
         lambda: (GOLDEN_U4_STYLE_A.replace("if (off + 4 < cnt) __syncthreads();", "atomicAdd(d_ids, 1); if (off + 4 < cnt) __syncthreads();", 1), GOLDEN_REPACK_STYLE_A, GOLDEN_SEAMS)),
        ("M11_o20a_no_union_smem_bloat", "R2.2",
         lambda: (GOLDEN_U4_STYLE_A,
                  GOLDEN_REPACK_STYLE_A.replace("__shared__ union {", "__shared__ struct {"),
                  GOLDEN_SEAMS)),
        ("M12_o20a_missing_shgu_war_sync", "R2.2",
         lambda: (GOLDEN_U4_STYLE_A,
                  GOLDEN_REPACK_STYLE_A.replace(
                      "au += __shfl_xor_sync(0xffffffffu, au, 2);\n    __syncthreads();",
                      "au += __shfl_xor_sync(0xffffffffu, au, 2);",
                  ),
                  GOLDEN_SEAMS)),
        ("M13_o20a_dynamic_kt_end_and_wbase", "R2.3",
         lambda: (GOLDEN_U4_STYLE_A,
                  GOLDEN_REPACK_STYLE_A.replace("for (int k = 0; k < 4; ++k)", "for (int kt = kt_beg; kt < kt_end; ++kt)"),
                  GOLDEN_SEAMS)),
        ("M14_o20a_xp_advances_before_au", "R2.3",
         lambda: (GOLDEN_U4_STYLE_A,
                  GOLDEN_REPACK_STYLE_A.replace(
                      "if (k + 1 < 4) { wgp += 256u; g = wgp[0]; }",
                      "if (k + 1 < 4) { wgp += 256u; g = wgp[0]; } xp += 32;",
                  ).replace("        xp += 32;\n    }", "    }"),
                  GOLDEN_SEAMS)),
        ("M15_o20a_epilogue_missing_rederive", "R2.3",
         lambda: (GOLDEN_U4_STYLE_A,
                  GOLDEN_REPACK_STYLE_A.replace("const int b16 = blk - n_b8;\n        const int row = b16 * 16 + tid;", "const int row = b16 * 16 + tid;"),
                  GOLDEN_SEAMS)),
        ("M16_seams_dropped_toggle", "R2.1",
         lambda: (GOLDEN_U4_STYLE_A, GOLDEN_REPACK_STYLE_A, "// toggle removed")),
    ]

    for mname, expected_rule, build_fn in mutations:
        u4_m, rep_m, seams_m = build_fn()
        all_errs = {}
        all_errs.update(audit_r1_n8_dedup(u4_m))
        all_errs.update(audit_r2_o20a_reg48(rep_m, seams_m))
        assert all_errs.get(expected_rule), (
            f"Meta-QA MUTANT SURVIVED! `{mname}` was NOT killed by expected rule `{expected_rule}` (errs={all_errs})"
        )


# ===========================================================================
# 7. Pytest Entrypoints & Direct CLI Runner
# ===========================================================================

def test_r3_n8_dedup_cct_and_counterexamples() -> None:
    run_r3_n8_cct_and_counterexamples()


def test_r3_o20a_preoffset_cct_and_counterexamples() -> None:
    run_r3_o20a_cct_and_counterexamples()


def test_r3_meta_qa_golden_and_mutations() -> None:
    run_meta_qa_self_check()


def test_live_repo_r1_n8_dedup_contract() -> None:
    errs = audit_r1_n8_dedup(IMMA_U4_HIP.read_text(encoding="utf-8"))
    flat = [m for k in ("R1.1", "R1.2", "R1.3", "R1.4") for m in errs[k]]
    assert not flat, "Live repo R1 (n=8 Global MoE Dedup) violations:\n  - " + "\n  - ".join(flat)


def test_live_repo_r2_o20a_reg48_contract() -> None:
    errs = audit_r2_o20a_reg48(
        IMMA_REPACK_HIP.read_text(encoding="utf-8"),
        SEAMS_CPP.read_text(encoding="utf-8"),
    )
    flat = [m for k in ("R2.1", "R2.2", "R2.3") for m in errs[k]]
    assert not flat, "Live repo R2 (O-20a ROUTER_SHGU <=48 VGPR & SMEM Union) violations:\n  - " + "\n  - ".join(flat)


def main() -> int:
    run_r3_n8_cct_and_counterexamples()
    print("PASS: R3.1a n=1..8 Global MoE Dedup 18-row CCT (0-ULP + ceil(c/4) reads) + 6/6 counterexamples")

    run_r3_o20a_cct_and_counterexamples()
    print("PASS: R3.1b O-20a Pre-Offset + SMEM Union 12-row CCT (0-ULP + OOB/WAR) + 4/4 counterexamples")

    run_meta_qa_self_check()
    print("PASS: R3.2 Meta-QA self-check (2 Golden styles 0 FP, 17/17 adversarial mutations killed)")

    u4_errs = audit_r1_n8_dedup(IMMA_U4_HIP.read_text(encoding="utf-8"))
    o20_errs = audit_r2_o20a_reg48(
        IMMA_REPACK_HIP.read_text(encoding="utf-8"),
        SEAMS_CPP.read_text(encoding="utf-8"),
    )

    print("\n=== Wave M4-E2 + M4-F2 Live Repo Contract Audit ===")
    all_groups = {**u4_errs, **o20_errs}
    failed_groups = 0
    for rule in ("R1.1", "R1.2", "R1.3", "R1.4", "R2.1", "R2.2", "R2.3"):
        msgs = all_errs_r = all_groups[rule]
        if not msgs:
            print(f"  [PASS] {rule}")
        else:
            failed_groups += 1
            print(f"  [RED ] {rule} ({len(msgs)} violation(s)):")
            for msg in msgs:
                print(f"         - {msg}")

    if failed_groups == 0:
        print("\nSUMMARY: GREEN (7/7 live contract groups passing)")
        return 0
    print(f"\nSUMMARY: RED ({7 - failed_groups}/7 passing, {failed_groups}/7 failing — TDD RED active)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
