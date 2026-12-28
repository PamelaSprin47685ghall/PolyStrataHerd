#!/usr/bin/env python3
"""Wave M10-D Adversarial TDD & Constrained Combinatorial Test Suite:
192-CTA 4-Pass K-Quarter <= 3 KiB SMEM Zero-Barrier GDN Causal-Window Fusion
(`imma_mixed2_gdn_conv_gates_rN<3, 4>` + `seams.cpp` C ABI + `seams_qwen4.cpp` dispatch).

Ordered Requirement Set (N = 6, R01..R06):
  R01_API_AND_BACKWARD_COMPAT:
    - `imma_repack.hpp` declares `imma_mixed2_gdn_conv_gates_rN(..., int rows, ...)` while
      preserving `imma_mixed2_gdn_conv_gates_r1` and `_r2`.
    - `imma_repack.hip` preserves `_r1`/`_r2` launchers+kernels; `_rN` launcher forwards
      `rows==1 -> _r1`, `rows==2 -> _r2`, `rows==3 -> _rN_kernel<3>`, `rows==4 -> _rN_kernel<4>`;
      rejects invalid `rows` (`<1 || >4`), null pointers, bad dims, `nb_wqkv < ba.n_out`,
      non-U4/U3 `wqkv`, non-U8/U3 `ba`; launches strict `unsigned(nb_wqkv)` CTAs (192-CTA,
      NEVER `nb_wqkv + 1`) with `sn_p = snap_past ? snaps : 0u`.
  R02_4PASS_SMEM3K_0LMEM_0ATOM:
    - `__launch_bounds__(256, 4)` on `imma_mixed2_gdn_conv_gates_rN_kernel<R>`.
    - Static SMEM (kernel + called quant helper): R=3 <= 1,568 B raw (~2,100 B ELF <= 3,072 B),
      R=4 <= 2,080 B raw (~2,612 B ELF <= 3,072 B). Forbids 2-Pass `sx[768]`/`sx[1024]`/
      `sx[R*256]` and extra `s_conv` arrays.
    - 0 thread-local arrays (0 B/thread LMEM) and 0 static `atomic*` instructions.
  R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK:
    - 0-reload 4-Pass K-Quarter quantizer (`inline_quant_fp32_2048_r4_qtr0` or `template <int R>`
      equivalent; Pass 0 in `sx[ri*128+tid]`, remaining 3 quarters in scalar registers).
    - Pass 0..3 loop: U4 `wqkv_gate` 4 steps/pass (`kt_abs = p*4 + kt`) with 2-deep prefetch
      guarded by `< 16`; U8 `beta_alpha` piggybacked strictly inside `b64 < ba_n_out && tid < 4`
      with 8 steps/pass (`kt_abs = p*8 + kt`) and Contig64 offset `b64 * 4 + k4` (or `tid`);
      NO legacy `blk == 0` / `b64 = blk - 1` tail-wave architecture.
    - Pass swap (`if (p < 3)` or 3 explicit inter-pass swaps) has BOTH WAR and RAW
      `__syncthreads()` strictly CTA-uniform & all-`b64`-uniform (NEVER inside `tid < ...` or
      `b64 < ba_n_out`); `__shfl_xor_sync(0xffffffffu, ...)` NEVER inside `tid < 4`.
  R04_CAUSAL_CONV4_0ULP_AND_ARBITRARY_SNAPS_BITMASK:
    - 0-ULP IEEE-754 float32 causal 4-tap conv `(s0, s1, s2)` with `fmaf`/`__fmul_rn`,
      exact `expf` (NEVER `__expf`), `> 20.0f` softplus overflow guard, and arbitrary
      bitmask `snaps` across ALL `r in 0..R-1` using compact popcount/incremental slot stride
      (NEVER hardcoded `snaps & 1u`/`2u` only, NEVER sparse `r * snap_stride`).
    - `past[mr*3..+2]` written once with final state; `mr >= conv_dim` writes `qkv_gate_out`;
      `beta_out` / `alpha_out` guarded by `b64 < v_heads` / `i < v_heads`.
  R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE:
    - `seams.cpp` exports `extern "C" __attribute__((visibility("default"))) bool
      herd_imma_gdn_mixed2_conv_gates_rN(..., int rows, ...) noexcept` with env gate,
      `rows >= 1 && rows <= 4`, `!tp2`, `u4_wqkv && !u4_wqkv->is_u3 && u8_ba`, and preserves `_r1`/`_r2`.
    - `seams_qwen4.cpp` declares weak `herd_imma_gdn_mixed2_conv_gates_rN` + `dlsym` fallback,
      strictly preserves `!e->rows_of_` single-seq fence (NEVER routes multi-seq `B=4/8` into
      single-`past*` kernel), enables `raw_fp16 && n >= 1 && n <= 4`, chains `state_only_r1`
      (`n==1`) / `state_only_rN` (`n in 2..4`), and cleanly falls back to `lin_mixed` +
      `decode_fused` on failure.
  R06_META_QA_AND_LIVE_AUDIT:
    - Closed-loop Meta-QA: 3 distinct legal C++ styles -> 0% FP; 32 targeted single-fault
      mutants -> 32/32 (100%) killed on exact rule prefix.
    - Live repository static contract audit across all 4 production files.
"""

from __future__ import annotations

import math
import pathlib
import re
import struct
import unittest
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
REPACK_HPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hpp"
REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
SEAMS_QWEN4_CPP = REPO_ROOT / "features" / "leapquant-v3" / "src" / "seams_qwen4.cpp"

S80_ELF_SMEM_OVERHEAD_BYTES = 532
S80_SMEM_4CLUSTER_CLIFF_BYTES = 3072


# ============================================================================
# 1. Exact IEEE-754 binary32 math helpers (0-ULP Oracle for fmaf / __fmul_rn)
# ============================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def fmaf_f32(a: float, b: float, c: float) -> float:
    """Exact IEEE-754 single-rounding FMA in binary32 using exact rational arithmetic."""
    fa, fb, fc = f32(a), f32(b), f32(c)
    if not (math.isfinite(fa) and math.isfinite(fb) and math.isfinite(fc)):
        return f32(fa * fb + fc)
    exact = Fraction(fa) * Fraction(fb) + Fraction(fc)
    return f32(float(exact))


def fmul_rn_f32(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def expf_f32(x: float) -> float:
    fx = f32(x)
    try:
        return f32(math.exp(fx))
    except OverflowError:
        return float("inf")


def logf_f32(x: float) -> float:
    fx = f32(x)
    if fx <= 0.0:
        return float("-inf") if fx == 0.0 else float("nan")
    if math.isinf(fx):
        return float("inf")
    return f32(math.log(fx))


def silu_f32(x: float) -> float:
    fx = f32(x)
    denom = f32(1.0 + expf_f32(-fx))
    return f32(fx * f32(1.0 / denom))


def sigmoid_f32(x: float) -> float:
    fx = f32(x)
    return f32(1.0 / f32(1.0 + expf_f32(-fx)))


def softplus_alpha_f32(val: float, dt: float, a: float, use_guard: bool = True) -> float:
    g = f32(f32(val) + f32(dt))
    if use_guard and g > 20.0:
        sp = g
    else:
        sp = logf_f32(f32(1.0 + expf_f32(g)))
    return expf_f32(f32(sp * f32(a)))


def popcount(x: int) -> int:
    return bin(x & 0xFFFFFFFF).count("1")


def leap_snap_slot(snaps: int, row: int) -> Optional[int]:
    """Exact mirror of `leap_snap_of` in features/leapquant-v3/src/gdn_leap.hip:141-145."""
    if ((snaps >> row) & 1) == 0:
        return None
    return popcount(snaps & ((1 << row) - 1))


# ============================================================================
# 2. Behavioral Simulation Models (4-Pass K-Quarter Quant/GEMV + Causal Conv4)
# ============================================================================

def pack4_u8(vals4: Sequence[float], inv: float) -> Tuple[int, int]:
    """Mirror `pack4_u8_from_f4`: round(v*inv)+128 clamped to [1,255], packed into uint32."""
    word = 0
    lsum = 0
    for j, v in enumerate(vals4):
        q = int(math.floor(f32(v) * inv + 0.5)) + 128
        if q < 1:
            q = 1
        elif q > 255:
            q = 255
        word |= (q & 0xFF) << (j * 8)
        lsum += q
    return word, lsum


def dp4a_u8(a: int, b: int, acc: int) -> int:
    s = acc
    for j in range(4):
        s += ((a >> (j * 8)) & 0xFF) * ((b >> (j * 8)) & 0xFF)
    return s & 0xFFFFFFFF


def simulate_4pass_kquarter_quant_and_gemv(
    x_rows: List[List[float]],
    R: int,
    w_u4_nibbles: List[List[int]],
    w_u4_scales: List[float],
    w_u8_bytes: List[List[int]],
    w_u8_scales: List[float],
    ba_n_out: int,
    bug_mode: str = "none",
) -> Tuple[List[List[float]], List[List[float]]]:
    """Simulate 4-Pass K-Quarter 0-reload quant + 192-CTA U4 wqkv + piggybacked U8 ba.

    Uses scaled K=256 (64 words = 4 quarters x 16 words/quarter, 256/4 = 64 threads/CTA
    proportional to K=2048 -> 512 words = 4 quarters x 128 words/quarter on 256 threads)
    while preserving EXACT 4-Pass quarter residency, register carry `(q_a, q_b)`,
    inter-pass swap semantics, U4 nibble low/high split, and U8 Contig64 `b64 < ba_n_out`
    piggyback indexing.
    """
    K = len(x_rows[0])
    assert K % 16 == 0
    words_per_row = K // 4
    qtr_words = words_per_row // 4
    rows = len(x_rows)
    assert 1 <= rows <= R

    # Step 1: 0-reload quantize -> sx holds quarter 0 (`R * qtr_words` uint32s);
    # q_a holds quarter 1 (for tid < qtr_words) and quarter 2 (for tid >= qtr_words);
    # q_b holds quarter 3 (for tid >= qtr_words).
    sx = [0x80808080] * (R * qtr_words)
    q_a = [[0x80808080] * (2 * qtr_words) for _ in range(R)]
    q_b = [[0x80808080] * (2 * qtr_words) for _ in range(R)]
    xsc = [0.0] * R
    xsu = [0] * R

    for ri in range(R):
        if ri < rows:
            row = x_rows[ri]
            row_amax = max(abs(f32(v)) for v in row)
            xsc[ri] = f32(row_amax * (1.0 / 127.0)) if row_amax > 0.0 else 0.0
            inv = f32(127.0 / row_amax) if row_amax > 0.0 else 0.0
            lsum_tot = 0
            for tid in range(2 * qtr_words):
                if row_amax > 0.0:
                    v_lo, s0 = pack4_u8(row[tid * 4 : tid * 4 + 4], inv)
                    v_hi, s1 = pack4_u8(row[(2 * qtr_words + tid) * 4 : (2 * qtr_words + tid) * 4 + 4], inv)
                    lsum_tot += s0 + s1
                else:
                    v_lo = v_hi = 0x80808080
                    lsum_tot += 8 * 128
                if tid < qtr_words:
                    sx[ri * qtr_words + tid] = v_lo
                    q_a[ri][tid] = v_hi
                else:
                    q_a[ri][tid] = v_lo
                    q_b[ri][tid] = v_hi
            xsu[ri] = lsum_tot
        else:
            for tid in range(qtr_words):
                sx[ri * qtr_words + tid] = 0x80808080

    # Per-CTA simulation: CTA b64 owns 1 representative U4 output row + piggybacked U8 row b64 (if b64 < ba_n_out)
    n_u4 = len(w_u4_nibbles)
    u4_out = [[0.0] * n_u4 for _ in range(rows)]
    u8_out = [[0.0] * ba_n_out for _ in range(rows)]

    for b64 in range(n_u4):
        sx_cta = list(sx)
        acc = [0] * R
        ba_acc = [0] * R
        w4_row = w_u4_nibbles[b64]
        w4_sum = sum(w4_row)
        w8_row = w_u8_bytes[b64] if b64 < ba_n_out else None
        w8_sum = sum(w8_row) if w8_row is not None else 0

        for p in range(4):
            # U4 wqkv_gate: quarter p (elements [p*(K/4) .. (p+1)*(K/4)))
            k_base = p * (K // 4)
            for qw in range(qtr_words):
                w_word = 0
                for j in range(4):
                    w_word |= (w4_row[k_base + qw * 4 + j] & 0xF) << (j * 8)
                for ri in range(R):
                    acc[ri] = dp4a_u8(w_word, sx_cta[ri * qtr_words + qw], acc[ri])

            # Piggybacked U8 beta_alpha: only when b64 < ba_n_out
            if b64 < ba_n_out and w8_row is not None:
                k_ba = 0 if bug_mode == "ba_forgot_pass_offset" else k_base
                for qw in range(qtr_words):
                    bw = 0
                    for j in range(4):
                        bw |= (w8_row[k_ba + qw * 4 + j] & 0xFF) << (j * 8)
                    for ri in range(R):
                        ba_acc[ri] = dp4a_u8(bw, sx_cta[ri * qtr_words + qw], ba_acc[ri])

            # Inter-pass quarter swap
            if p < 3:
                if bug_mode == "no_swap":
                    pass
                elif bug_mode == "swap_only_ba_ctas" and b64 >= ba_n_out:
                    pass
                else:
                    # Exact quarter-swap schedule:
                    #   p==0 -> load Quarter 1 (tid>=qtr_words writes q_a[ri][tid] to sx[ri*qtr + (tid-qtr)])
                    #   p==1 -> load Quarter 2 (tid<qtr_words  writes q_a[ri][tid] to sx[ri*qtr + tid])
                    #   p==2 -> load Quarter 3 (tid>=qtr_words writes q_b[ri][tid] to sx[ri*qtr + (tid-qtr)])
                    for ri in range(R):
                        if p == 0:
                            for tid in range(qtr_words, 2 * qtr_words):
                                sx_cta[ri * qtr_words + (tid - qtr_words)] = q_a[ri][tid]
                        elif p == 1:
                            for tid in range(qtr_words):
                                sx_cta[ri * qtr_words + tid] = q_a[ri][tid]
                        else:
                            for tid in range(qtr_words, 2 * qtr_words):
                                sx_cta[ri * qtr_words + (tid - qtr_words)] = q_b[ri][tid]

        # Dequantize epilogue
        ws4 = f32(w_u4_scales[b64])
        for ri in range(rows):
            raw_i = (acc[ri] - (w4_sum << 7) - (xsu[ri] << 3) + (K << 10)) & 0xFFFFFFFF
            if raw_i & 0x80000000:
                raw_i -= 0x100000000
            u4_out[ri][b64] = f32(float(raw_i) * f32(ws4 * xsc[ri]))

        if b64 < ba_n_out:
            ws8 = f32(w_u8_scales[b64])
            for ri in range(rows):
                raw_i = (ba_acc[ri] - ((w8_sum + xsu[ri]) << 7) + K * 16384) & 0xFFFFFFFF
                if raw_i & 0x80000000:
                    raw_i -= 0x100000000
                u8_out[ri][b64] = f32(float(raw_i) * f32(ws8 * xsc[ri]))

    return u4_out, u8_out


def simulate_causal_conv4_epilogue(
    v_rows: List[float],
    R: int,
    conv_w4: Sequence[float],
    past_init3: Sequence[float],
    snaps: int,
    has_snap_past: bool,
    snap_stride: int,
    mr: int,
    bug_mode: str = "none",
) -> Tuple[List[float], List[float], Optional[List[float]], int]:
    """Simulate register-resident causal conv4 + SiLU + past + arbitrary snaps bitmask.

    Returns (qkv_out_rows, past_final3, snap_buf_with_canary, past_write_count).
    """
    rows = len(v_rows)
    assert 1 <= rows <= R
    wc0, wc1, wc2, wc3 = (f32(w) for w in conv_w4)
    s0, s1, s2 = (f32(p) for p in past_init3)
    CANARY = f32(-999999.25)

    n_snap_slots = popcount(snaps & ((1 << rows) - 1)) if has_snap_past else 0
    # Allocate exact compact slot count + 1 canary guard slot after end
    snap_buf = [CANARY] * ((n_snap_slots + 1) * snap_stride) if has_snap_past else None

    qkv_out = [CANARY] * (rows + 1)  # trailing canary at index `rows`
    past_writes = 0

    for r in range(R):
        if r >= rows:
            continue
        vr = f32(v_rows[r])
        if bug_mode == "non_fma_assoc":
            t0 = f32(f32(s0 * wc0) + f32(s1 * wc1))
            t1 = f32(t0 + f32(s2 * wc2))
            s = f32(t1 + f32(vr * wc3))
        else:
            s = fmaf_f32(vr, wc3, fmaf_f32(s2, wc2, fmaf_f32(s1, wc1, fmul_rn_f32(s0, wc0))))

        s0, s1, s2 = s1, s2, vr

        if bug_mode == "hardcode_snaps_1_2":
            take_snap = (r == 0 and (snaps & 1)) or (r == 1 and (snaps & 2))
        else:
            take_snap = bool((snaps >> r) & 1)

        if bug_mode == "null_snap_deref" and take_snap and not has_snap_past:
            raise RuntimeError("NULL_DEREF: wrote snap_past when snap_past == nullptr")

        if has_snap_past and take_snap:
            assert snap_buf is not None
            if bug_mode == "sparse_row_stride":
                slot = r
            else:
                slot = popcount(snaps & ((1 << r) - 1))
            base = slot * snap_stride + mr * 3
            if base + 3 > len(snap_buf):
                raise IndexError(f"OOB_SNAP_WRITE: slot={slot} base={base} len={len(snap_buf)}")
            snap_buf[base + 0] = s0
            snap_buf[base + 1] = s1
            snap_buf[base + 2] = s2

        qkv_out[r] = silu_f32(s)

    past_final = [s0, s1, s2]
    past_writes = 1
    return qkv_out, past_final, snap_buf, past_writes


def oracle_step_by_step_conv4(
    v_rows: List[float],
    conv_w4: Sequence[float],
    past_init3: Sequence[float],
    snaps: int,
    has_snap_past: bool,
    snap_stride: int,
    mr: int,
) -> Tuple[List[float], List[float], Optional[List[float]]]:
    """Independent 1-row-at-a-time reference oracle matching `r1` kernel + `leap_snap_of`."""
    wc0, wc1, wc2, wc3 = (f32(w) for w in conv_w4)
    st = [f32(p) for p in past_init3]
    CANARY = f32(-999999.25)
    rows = len(v_rows)
    n_slots = popcount(snaps & ((1 << rows) - 1)) if has_snap_past else 0
    snap_buf = [CANARY] * ((n_slots + 1) * snap_stride) if has_snap_past else None
    out: List[float] = []
    for r, vr_in in enumerate(v_rows):
        vr = f32(vr_in)
        s = fmaf_f32(vr, wc3, fmaf_f32(st[2], wc2, fmaf_f32(st[1], wc1, fmul_rn_f32(st[0], wc0))))
        st = [st[1], st[2], vr]
        out.append(silu_f32(s))
        slot = leap_snap_slot(snaps, r) if has_snap_past else None
        if slot is not None:
            assert snap_buf is not None
            base = slot * snap_stride + mr * 3
            snap_buf[base : base + 3] = list(st)
    return out, st, snap_buf


def simulate_seams_qwen4_dispatch(
    rows_of: bool,
    raw_fp16: bool,
    n: int,
    env_fuse: bool,
    allow_epi: bool,
    link_mode: str,  # "weak", "dlsym", "missing"
    is_u3: bool,
    is_tp2: bool,
    nb_wqkv_lt_ba: bool,
    kernel_ok: bool,
    bug_drop_rows_of_fence: bool = False,
) -> Tuple[str, str]:
    """Simulate full `seams_qwen4.cpp -> seams.cpp -> imma_repack.hip` dispatch contract.

    Returns (proj_path, state_path) compact outcome signature.
    """
    if rows_of and not bug_drop_rows_of_fence:
        return ("MULTI_SEQ_ROWS_OF", "MULTI_SEQ_GDN")
    if rows_of and bug_drop_rows_of_fence:
        # Buggy path leaks multi-seq batch into single-past* kernel!
        if raw_fp16 and 1 <= n <= 4 and env_fuse and allow_epi:
            return ("CORRUPT_SINGLE_PAST_ON_MULTI_SEQ", "CORRUPT")

    if n >= 16:
        return ("PREFILL_OR_LARGE_N", "PREFILL_GDN")

    if raw_fp16 and (1 <= n <= 4) and env_fuse and allow_epi:
        has_sym = link_mode in ("weak", "dlsym")
        c_abi_ok = (
            has_sym
            and (1 <= n <= 4)
            and (not is_tp2)
            and (not is_u3)
            and (not nb_wqkv_lt_ba)
            and kernel_ok
        )
        if c_abi_ok:
            if n == 1:
                return ("FUSED_R1_192CTA", "STATE_ONLY_R1")
            if n == 2:
                return ("FUSED_R2_192CTA", "STATE_ONLY_RN")
            if n == 3:
                return ("FUSED_R3_192CTA", "STATE_ONLY_RN")
            return ("FUSED_R4_192CTA", "STATE_ONLY_RN")

    if raw_fp16:
        return ("FALLBACK_LIN_MIXED", "DECODE_FUSED")
    return ("FALLBACK_LIN_MIXED", "NON_RAW_FP16")


# ============================================================================
# 3. Anti-Fragile C++ Lexical & Block-Scope Control-Flow Static Auditor
# ============================================================================

def strip_cpp_comments_and_strings(src: str, preserve_strings: bool = False) -> str:
    """Strip C++ // and /* */ comments (and optionally string literals) while preserving newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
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
        elif c == '"':
            if preserve_strings:
                out.append(c)
            else:
                out.append('"')
            i += 1
            while i < n and src[i] != '"':
                if src[i] == "\\" and i + 1 < n:
                    if preserve_strings:
                        out.append(src[i : i + 2])
                    i += 2
                else:
                    if preserve_strings:
                        out.append(src[i])
                    elif src[i] == "\n":
                        out.append("\n")
                    i += 1
            if i < n:
                out.append('"')
                i += 1
        elif c == "'":
            out.append("'")
            i += 1
            while i < n and src[i] != "'":
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                else:
                    i += 1
            if i < n:
                out.append("'")
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def find_matching_delim(s: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(open_idx, len(s)):
        ch = s[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_function_def(clean_src: str, func_name: str) -> Optional[Tuple[str, str, str]]:
    """Extract (prefix_header_with_template_and_attrs, param_list, body) for a function definition."""
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
    for m in pat.finditer(clean_src):
        # Ensure this is not a call inside another expression (must follow return type / qualifier)
        lparen = m.end() - 1
        rparen = find_matching_delim(clean_src, lparen, "(", ")")
        if rparen < 0:
            continue
        # Skip optional noexcept / const / trailing qualifiers before `{`
        j = rparen + 1
        while j < len(clean_src) and clean_src[j].isspace():
            j += 1
        tail = clean_src[j : j + 64]
        if re.match(r"noexcept\b", tail):
            j += len("noexcept")
            while j < len(clean_src) and clean_src[j].isspace():
                j += 1
        if j >= len(clean_src) or clean_src[j] != "{":
            continue
        rbrace = find_matching_delim(clean_src, j, "{", "}")
        if rbrace < 0:
            continue
        # Walk backwards up to 400 chars to capture template<...> / __launch_bounds__ / extern "C"
        hdr_start = max(0, m.start() - 400)
        # Trim before previous top-level `;` or `}`
        chunk = clean_src[hdr_start : m.start()]
        last_sep = max(chunk.rfind(";"), chunk.rfind("}"))
        if last_sep >= 0:
            hdr_start = hdr_start + last_sep + 1
        header = clean_src[hdr_start : m.start()].strip()
        params = clean_src[lparen + 1 : rparen]
        body = clean_src[j + 1 : rbrace]
        return header, params, body
    return None


def eval_int_expr(expr: str, env: Dict[str, int]) -> Optional[int]:
    """Safely evaluate simple C++ constant integer expressions like `R * 128`, `512`, `384`."""
    e = expr.strip()
    e = re.sub(r"\b(?:size_t|int|unsigned|uint32_t)\s*\(([^)]+)\)", r"(\1)", e)
    e = re.sub(r"(\d+)[uUlL]+\b", r"\1", e)
    for k, v in env.items():
        e = re.sub(rf"\b{re.escape(k)}\b", str(v), e)
    if not re.fullmatch(r"[\d\s+\-*/()<>|&]+", e):
        return None
    try:
        val = eval(e.replace("/", "//"), {"__builtins__": {}}, {})
        return int(val)
    except Exception:
        return None


def compute_shared_mem_bytes(body: str, R_val: int) -> Tuple[int, List[str]]:
    """Parse all `__shared__` declarations in a function body and return (total_bytes, detail_tags)."""
    type_sizes = {
        "uint32_t": 4, "int32_t": 4, "unsigned int": 4, "unsigned": 4, "int": 4, "float": 4,
        "uint16_t": 2, "int16_t": 2, "half": 2, "__half": 2,
        "uint8_t": 1, "int8_t": 1, "char": 1,
        "uint64_t": 8, "int64_t": 8, "double": 8, "size_t": 8,
        "uint4": 16, "float4": 16, "int4": 16,
    }
    env = {"R": R_val}
    # Also harvest local `constexpr int NAME = EXPR;`
    for cm in re.finditer(r"\bconstexpr\s+(?:int|size_t|unsigned(?:\s+int)?)\s+(\w+)\s*=\s*([^;]+);", body):
        v = eval_int_expr(cm.group(2), env)
        if v is not None:
            env[cm.group(1)] = v

    total = 0
    details: List[str] = []
    pos = 0
    for m in re.finditer(r"\b__shared__\b", body):
        if m.start() < pos:
            continue
        rest = body[m.end() :].lstrip()
        if rest.startswith("union"):
            brace_idx = body.find("{", m.end())
            if brace_idx < 0:
                continue
            rbrace = find_matching_delim(body, brace_idx, "{", "}")
            if rbrace < 0:
                continue
            ubody = body[brace_idx + 1 : rbrace]
            max_m = 0
            for fm in re.finditer(
                r"\b(unsigned\s+int|uint32_t|int32_t|uint16_t|int16_t|uint8_t|int8_t|uint64_t|int64_t|float4|uint4|int4|float|double|int|unsigned|half|__half|char)\s+(\w+)\s*(?:\[\s*([^\]]+)\s*\])?\s*;",
                ubody,
            ):
                tsz = type_sizes[re.sub(r"\s+", " ", fm.group(1))]
                cnt = eval_int_expr(fm.group(3), env) if fm.group(3) else 1
                if cnt is not None:
                    max_m = max(max_m, tsz * cnt)
            total += max_m
            details.append(f"union({max_m}B)")
            semi = body.find(";", rbrace)
            pos = semi + 1 if semi >= 0 else rbrace + 1
        else:
            semi = body.find(";", m.end())
            if semi < 0:
                continue
            decl = body[m.end() : semi].strip()
            dm = re.match(
                r"(?:const\s+|volatile\s+)?(unsigned\s+int|uint32_t|int32_t|uint16_t|int16_t|uint8_t|int8_t|uint64_t|int64_t|float4|uint4|int4|float|double|int|unsigned|half|__half|char)\s+(.*)",
                decl,
                re.DOTALL,
            )
            if dm:
                tsz = type_sizes[re.sub(r"\s+", " ", dm.group(1))]
                for item in dm.group(2).split(","):
                    am = re.match(r"\s*(\w+)\s*(?:\[\s*([^\]]+)\s*\])?", item)
                    if am:
                        cnt = eval_int_expr(am.group(2), env) if am.group(2) else 1
                        if cnt is not None:
                            sz = tsz * cnt
                            total += sz
                            details.append(f"{am.group(1)}({sz}B)")
            pos = semi + 1
    return total, details


def find_thread_local_arrays(body: str) -> List[str]:
    """Detect non-__shared__ thread-local array declarations (LMEM spill hazards on S80)."""
    # Remove __shared__ blocks/statements first
    scrubbed = []
    i = 0
    n = len(body)
    while i < n:
        m = re.search(r"\b__shared__\b", body[i:])
        if not m:
            scrubbed.append(body[i:])
            break
        scrubbed.append(body[i : i + m.start()])
        j = i + m.end()
        # If union/struct {...} name;, skip past matching } and ;
        k = j
        while k < n and body[k].isspace():
            k += 1
        if body[k : k + 5] == "union" or body[k : k + 6] == "struct":
            ob = body.find("{", k)
            if ob >= 0:
                cb = find_matching_delim(body, ob, "{", "}")
                if cb >= 0:
                    semi = body.find(";", cb)
                    i = semi + 1 if semi >= 0 else cb + 1
                    continue
        semi = body.find(";", j)
        i = semi + 1 if semi >= 0 else n
    text = "".join(scrubbed)

    hits: List[str] = []
    # Match declarations like `float v[4];` or `unsigned int acc[R] = {};`
    arr_pat = re.compile(
        r"(?:^|[;{}])\s*(?:const\s+|volatile\s+)?"
        r"(unsigned\s+int|uint32_t|int32_t|uint16_t|int16_t|uint8_t|int8_t|uint64_t|int64_t|"
        r"float4|uint4|int4|float|double|int|unsigned|size_t|half|__half|bool)\s+"
        r"(\w+)\s*\[\s*([^\]]+)\s*\]",
        re.MULTILINE,
    )
    for m in arr_pat.finditer(text):
        hits.append(f"{m.group(1)} {m.group(2)}[{m.group(3).strip()}]")
    return hits


def iter_calls_with_cond_stack(body: str, call_re: str) -> List[Tuple[str, List[str]]]:
    """Walk C++ block/control-flow structure and return (matched_call_text, enclosing_if_conditions)."""
    results: List[Tuple[str, List[str]]] = []
    compiled = re.compile(call_re)

    # Tokenize control keywords (`if`, `else if`, `else`, `{`, `}`, `;`) and target calls
    # Build brace-level condition stack; also handle single-statement `if (...) stmt;`
    n = len(body)
    i = 0
    brace_stack: List[Optional[str]] = []
    pending_cond: Optional[str] = None
    in_single_stmt_cond: Optional[str] = None

    while i < n:
        ch = body[i]
        if ch.isspace():
            i += 1
            continue

        # Check target call at current index
        cm = compiled.match(body, i)
        if cm:
            active_conds = [c for c in brace_stack if c is not None]
            if in_single_stmt_cond is not None:
                active_conds.append(in_single_stmt_cond)
            elif pending_cond is not None:
                active_conds.append(pending_cond)
            results.append((cm.group(0), active_conds))
            i = cm.end()
            continue

        # Check `if` (including `if constexpr`)
        if_m = re.match(r"\bif\b(?:\s+constexpr\b)?\s*\(", body[i:])
        if if_m:
            lp = i + if_m.end() - 1
            rp = find_matching_delim(body, lp, "(", ")")
            if rp > lp:
                cond_txt = body[lp + 1 : rp].strip()
                pending_cond = cond_txt
                i = rp + 1
                continue

        # Check `for` / `while` header so inner `;` doesn't clear single-stmt state prematurely
        loop_m = re.match(r"\b(?:for|while)\b\s*\(", body[i:])
        if loop_m:
            lp = i + loop_m.end() - 1
            rp = find_matching_delim(body, lp, "(", ")")
            if rp > lp:
                i = rp + 1
                continue

        if ch == "{":
            brace_stack.append(pending_cond)
            pending_cond = None
            in_single_stmt_cond = None
            i += 1
            continue
        if ch == "}":
            if brace_stack:
                brace_stack.pop()
            pending_cond = None
            in_single_stmt_cond = None
            i += 1
            continue
        if ch == ";":
            pending_cond = None
            in_single_stmt_cond = None
            i += 1
            continue

        # Entering a single-statement body right after `if (...)` without `{`
        if pending_cond is not None:
            in_single_stmt_cond = pending_cond
            pending_cond = None

        # Advance by identifier or single character
        id_m = re.match(r"[A-Za-z_]\w*", body[i:])
        if id_m:
            i += id_m.end()
        else:
            i += 1

    return results


def audit_wave_m10d(
    repack_hpp_src: str,
    repack_hip_src: str,
    seams_cpp_src: str,
    seams_qwen4_src: str,
) -> Dict[str, List[str]]:
    """Audit all 4 files against ordered contract R01..R05. Returns dict rule -> violations."""
    errs: Dict[str, List[str]] = {
        "R01_API_AND_BACKWARD_COMPAT": [],
        "R02_4PASS_SMEM3K_0LMEM_0ATOM": [],
        "R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK": [],
        "R04_CAUSAL_CONV4_0ULP_AND_ARBITRARY_SNAPS_BITMASK": [],
        "R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE": [],
    }

    hpp_clean = strip_cpp_comments_and_strings(repack_hpp_src)
    hip_clean = strip_cpp_comments_and_strings(repack_hip_src)
    seams_clean = strip_cpp_comments_and_strings(seams_cpp_src)
    seams_str = strip_cpp_comments_and_strings(seams_cpp_src, preserve_strings=True)
    qwen4_clean = strip_cpp_comments_and_strings(seams_qwen4_src)
    qwen4_str = strip_cpp_comments_and_strings(seams_qwen4_src, preserve_strings=True)

    # ------------------------------------------------------------------
    # R01: API & Backward Compatibility (imma_repack.hpp + imma_repack.hip)
    # ------------------------------------------------------------------
    for legacy_fn in ("imma_mixed2_gdn_conv_gates_r1", "imma_mixed2_gdn_conv_gates_r2"):
        if not re.search(rf"\bbool\s+{legacy_fn}\s*\(", hpp_clean):
            errs["R01_API_AND_BACKWARD_COMPAT"].append(
                f"R01: imma_repack.hpp missing backward-compat declaration `{legacy_fn}`"
            )
        if extract_function_def(hip_clean, legacy_fn) is None:
            errs["R01_API_AND_BACKWARD_COMPAT"].append(
                f"R01: imma_repack.hip missing backward-compat implementation `{legacy_fn}`"
            )

    rn_decl = re.search(r"\bbool\s+imma_mixed2_gdn_conv_gates_rN\s*\(([^;]+)\)\s*;", hpp_clean, re.DOTALL)
    if not rn_decl:
        errs["R01_API_AND_BACKWARD_COMPAT"].append(
            "R01: imma_repack.hpp missing declaration `bool imma_mixed2_gdn_conv_gates_rN(...)`"
        )
    else:
        decl_params = rn_decl.group(1)
        if not re.search(r"\bint\s+rows\b", decl_params):
            errs["R01_API_AND_BACKWARD_COMPAT"].append(
                "R01: `imma_mixed2_gdn_conv_gates_rN` declaration missing `int rows` parameter"
            )

    rn_def = extract_function_def(hip_clean, "imma_mixed2_gdn_conv_gates_rN")
    if not rn_def:
        errs["R01_API_AND_BACKWARD_COMPAT"].append(
            "R01: imma_repack.hip missing launcher `imma_mixed2_gdn_conv_gates_rN`"
        )
    else:
        _, rn_params, rn_body = rn_def
        if not re.search(r"\bint\s+rows\b", rn_params):
            errs["R01_API_AND_BACKWARD_COMPAT"].append("R01: launcher missing `int rows` param")
        if not re.search(r"rows\s*==\s*1[^;]*imma_mixed2_gdn_conv_gates_r1\s*\(", rn_body, re.DOTALL):
            errs["R01_API_AND_BACKWARD_COMPAT"].append("R01: launcher must forward `rows == 1` to `_r1`")
        if not re.search(r"rows\s*==\s*2[^;]*imma_mixed2_gdn_conv_gates_r2\s*\(", rn_body, re.DOTALL):
            errs["R01_API_AND_BACKWARD_COMPAT"].append("R01: launcher must forward `rows == 2` to `_r2`")
        if not re.search(r"rows\s*<\s*1|rows\s*>\s*4|rows\s*!=\s*3\s*&&\s*rows\s*!=\s*4", rn_body):
            errs["R01_API_AND_BACKWARD_COMPAT"].append("R01: launcher missing `rows < 1 || rows > 4` guard")
        if not re.search(r"nb_wqkv\s*<\s*ba\.n_out", rn_body):
            errs["R01_API_AND_BACKWARD_COMPAT"].append("R01: launcher missing `nb_wqkv < ba.n_out` guard")
        if not re.search(r"!\s*wqkv\.is_u4|wqkv\.is_u3|ba\.is_u4|ba\.is_u3", rn_body):
            errs["R01_API_AND_BACKWARD_COMPAT"].append("R01: launcher missing U4/U8/!is_u3 type guard")
        if not re.search(r"snap_past\s*\?\s*snaps\s*:\s*0u?", rn_body):
            errs["R01_API_AND_BACKWARD_COMPAT"].append("R01: launcher must mask `snap_past ? snaps : 0u`")

        # Check kernel launches for <3> and <4> and exact nb_wqkv grid (NEVER nb_wqkv + 1)
        launches = re.findall(
            r"imma_mixed2_gdn_conv_gates_rN_kernel\s*<\s*([^>]+)\s*>\s*<<<\s*([^,]+)\s*,\s*([^,>]+)",
            rn_body,
        )
        launched_r = set()
        for r_arg, grid_expr, blk_expr in launches:
            r_clean = r_arg.strip()
            launched_r.add(r_clean)
            g_clean = re.sub(r"\s+", "", grid_expr)
            if "+" in g_clean or "ba" in g_clean:
                errs["R01_API_AND_BACKWARD_COMPAT"].append(
                    f"R01: kernel<{r_clean}> grid `{grid_expr.strip()}` MUST be strict `unsigned(nb_wqkv)` (192-CTA), never tail-wave `+1`"
                )
            elif "nb_wqkv" not in g_clean:
                errs["R01_API_AND_BACKWARD_COMPAT"].append(
                    f"R01: kernel<{r_clean}> grid `{grid_expr.strip()}` does not use `nb_wqkv`"
                )
            if blk_expr.strip().rstrip("uU") != "256":
                errs["R01_API_AND_BACKWARD_COMPAT"].append(
                    f"R01: kernel<{r_clean}> blockDim `{blk_expr.strip()}` must be 256"
                )
        if "3" not in launched_r:
            errs["R01_API_AND_BACKWARD_COMPAT"].append("R01: launcher missing `imma_mixed2_gdn_conv_gates_rN_kernel<3>` launch for `rows == 3`")
        if "4" not in launched_r:
            errs["R01_API_AND_BACKWARD_COMPAT"].append("R01: launcher missing `imma_mixed2_gdn_conv_gates_rN_kernel<4>` launch for `rows == 4`")

    # ------------------------------------------------------------------
    # R02, R03, R04: Kernel `imma_mixed2_gdn_conv_gates_rN_kernel<R>`
    # ------------------------------------------------------------------
    kdef = extract_function_def(hip_clean, "imma_mixed2_gdn_conv_gates_rN_kernel")
    if not kdef:
        errs["R02_4PASS_SMEM3K_0LMEM_0ATOM"].append(
            "R02: imma_repack.hip missing `imma_mixed2_gdn_conv_gates_rN_kernel`"
        )
        errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
            "R03: imma_repack.hip missing `imma_mixed2_gdn_conv_gates_rN_kernel`"
        )
        errs["R04_CAUSAL_CONV4_0ULP_AND_ARBITRARY_SNAPS_BITMASK"].append(
            "R04: imma_repack.hip missing `imma_mixed2_gdn_conv_gates_rN_kernel`"
        )
    else:
        khdr, kparams, kbody = kdef
        # --- R02: __launch_bounds__, SMEM <= 3 KiB, 0 LMEM, 0 ATOM ---
        if not re.search(r"template\s*<\s*int\s+R\s*>", khdr):
            errs["R02_4PASS_SMEM3K_0LMEM_0ATOM"].append("R02: kernel must be `template <int R>`")
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", khdr):
            errs["R02_4PASS_SMEM3K_0LMEM_0ATOM"].append("R02: kernel missing `__launch_bounds__(256, 4)`")

        # Locate called inline_quant helper(s) to include their __shared__ rbuf in SMEM budget
        called_quants = sorted(set(re.findall(r"\b(inline_quant_fp32_2048_\w+)\b", kbody)))
        helper_bodies: List[Tuple[str, str]] = []
        for qn in called_quants:
            qd = extract_function_def(hip_clean, qn)
            if qd:
                helper_bodies.append((qn, qd[2]))

        for r_val, max_raw in ((3, 1568), (4, 2080)):
            k_smem, k_det = compute_shared_mem_bytes(kbody, r_val)
            h_smem = 0
            h_det: List[str] = []
            for qn, hb in helper_bodies:
                hs, hd = compute_shared_mem_bytes(hb, r_val)
                h_smem = max(h_smem, hs)
                h_det.extend(f"{qn}:{d}" for d in hd)
            raw_tot = k_smem + h_smem
            elf_est = raw_tot + S80_ELF_SMEM_OVERHEAD_BYTES
            if k_smem == 0:
                errs["R02_4PASS_SMEM3K_0LMEM_0ATOM"].append(
                    f"R02: R={r_val} kernel missing `__shared__ uint32_t sx[...]` declaration"
                )
            elif raw_tot > max_raw or elf_est > S80_SMEM_4CLUSTER_CLIFF_BYTES:
                errs["R02_4PASS_SMEM3K_0LMEM_0ATOM"].append(
                    f"R02: R={r_val} static SMEM={raw_tot} B (est ELF={elf_est} B) exceeds budget "
                    f"(max raw={max_raw} B, cliff={S80_SMEM_4CLUSTER_CLIFF_BYTES} B; details={k_det + h_det})"
                )

        if re.search(r"\bs_conv\b|\bs_past\b", kbody):
            errs["R02_4PASS_SMEM3K_0LMEM_0ATOM"].append(
                "R02: kernel must NOT allocate extra `s_conv`/`s_past` SMEM (keep conv state in 3 scalar registers)"
            )

        lmem_arrs = find_thread_local_arrays(kbody)
        if lmem_arrs:
            errs["R02_4PASS_SMEM3K_0LMEM_0ATOM"].append(
                f"R02: thread-local array(s) cause S80 LMEM spill: {lmem_arrs}"
            )

        atom_pat = r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\b"
        if re.search(atom_pat, kbody) or any(re.search(atom_pat, hb) for _, hb in helper_bodies):
            errs["R02_4PASS_SMEM3K_0LMEM_0ATOM"].append(
                "R02: kernel/helper contains forbidden static global atomic instruction (3.65x S80 degrade law)"
            )

        # --- R03: 4-Pass K-Quarter, Convergent Swap, 192-CTA BA Piggyback ---
        if not called_quants:
            errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                "R03: kernel must call 4-Pass K-Quarter quantizer (`inline_quant_fp32_2048_r4_qtr0` or `template <int R>` equivalent)"
            )
        else:
            has_qtr_quant = any("qtr0" in qn for qn in called_quants)
            if not has_qtr_quant:
                errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                    f"R03: expected 4-Pass K-Quarter quantizer (`*_qtr0`), found {called_quants}"
                )
            for qn, hb in helper_bodies:
                if "rbuf" in hb and "__syncthreads()" not in hb:
                    errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                        f"R03: quant helper `{qn}` reuses `rbuf` without convergent `__syncthreads()`"
                    )

        # Forbid legacy 193-CTA `blk == 0` / `b64 = blk - 1` architecture
        if re.search(r"\bblk\s*==\s*0\b|\bb64\s*=\s*blk\s*-\s*1\b", kbody):
            errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                "R03: forbidden legacy 193-CTA `blk == 0` / `b64 = blk - 1` split architecture"
            )

        # Require EVERY `ba_base`/`ba_wp` load and `beta_out`/`alpha_out` write to be enclosed by `b64 < ba_n_out`!
        ba_accesses = iter_calls_with_cond_stack(kbody, r"\bba_base\b|\bba_wp\s*\[")
        if not ba_accesses:
            errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                "R03: missing piggybacked U8 beta_alpha load (`ba_base` / `ba_wp`)"
            )
        for acc_txt, cstack in ba_accesses:
            joined = " && ".join(cstack)
            if not re.search(r"\bb64\s*<\s*ba_n_out\b", joined):
                errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                    f"R03: UNGUARDED beta_alpha access `{acc_txt}` outside `if (b64 < ba_n_out)`! (conds={cstack})"
                )
            if acc_txt.startswith("ba_wp") and not re.search(r"\btid\s*<\s*4\b", joined):
                errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                    f"R03: K-loop `{acc_txt}` load outside `if (tid < 4)`!"
                )
        for out_tok in (r"\bbeta_out\s*\[", r"\balpha_out\s*\["):
            out_hits = iter_calls_with_cond_stack(kbody, out_tok)
            if not out_hits:
                errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                    f"R03: missing `{out_tok}` epilogue write"
                )
            for hit_txt, cstack in out_hits:
                if not re.search(r"\bb64\s*<\s*ba_n_out\b", " && ".join(cstack)):
                    errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                        f"R03: UNGUARDED `{hit_txt}` write outside `if (b64 < ba_n_out)`!"
                    )
        if not re.search(r"\bb64\s*\*\s*4\s*\+\s*(?:k4|tid)\b", kbody):
            errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                "R03: missing Contig64 `b64 * 4 + k4` (or `tid`) offset for piggybacked U8 beta_alpha"
            )

        # Require all R rows (0..3) swapped in inter-pass quarter swap & shuffled in 4-lane warp reduction!
        for ri in range(4):
            if not re.search(rf"sx\s*\[[^\]]+\]\s*=\s*q_a{ri}\b", kbody):
                errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                    f"R03: inter-pass swap missing row {ri} quarter reload `sx[...] = q_a{ri}`"
                )
            if not re.search(rf"sx\s*\[[^\]]+\]\s*=\s*q_b{ri}\b", kbody):
                errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                    f"R03: inter-pass swap missing row {ri} quarter-3 reload `sx[...] = q_b{ri}`"
                )
            for acc_prefix in ("acc", "ba_acc"):
                for mask in (1, 2):
                    if not re.search(
                        rf"__shfl_xor_sync\s*\([^,]+,\s*{acc_prefix}{ri}\s*,\s*{mask}\s*\)", kbody
                    ):
                        errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                            f"R03: missing 4-lane warp reduction `__shfl_xor_sync(..., {acc_prefix}{ri}, {mask})`"
                        )

        # Require 4-Pass structure (`p < 4` loop OR 4 explicit passes) & U4/U8 step strides + 2-deep prefetch
        has_p4_loop = bool(re.search(r"for\s*\(\s*int\s+\w+\s*=\s*0\s*;\s*\w+\s*<\s*4\s*;", kbody))
        if not has_p4_loop:
            errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                "R03: missing 4-Pass outer loop (`for (int p = 0; p < 4; ++p)`)"
            )
        if not re.search(r"w_nxt|w_cur", kbody):
            errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                "R03: missing 2-deep `w_cur`/`w_nxt` prefetch in U4 K-loop"
            )
        if not re.search(r"<\s*(?:16|k128)\b", kbody):
            errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                "R03: missing `< 16` / `< k128` OOB prefetch guard on U4 K-loop"
            )
        if not re.search(r"\*\s*8\s*\+|\bkt\s*<\s*8\b", kbody):
            errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                "R03: missing 8-step/pass U8 beta_alpha quarter loop (`kt < 8` / `p * 8 + kt`)"
            )

        # Inspect every `__syncthreads()` call & its enclosing condition stack!
        sync_calls = iter_calls_with_cond_stack(kbody, r"\b__syncthreads\s*\(\s*\)")
        if len(sync_calls) < 2:
            errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                f"R03: inter-pass quarter swap requires both WAR and RAW `__syncthreads()` (found {len(sync_calls)})"
            )
        div_tok_re = re.compile(r"\b(?:tid|threadIdx|k4|r64|lane|mr|ba_n_out)\b")
        for _, cstack in sync_calls:
            for cond in cstack:
                if div_tok_re.search(cond):
                    errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                        f"R03: DIVERGENT/PARTIAL `__syncthreads()` inside `if ({cond})`!"
                    )

        # Inspect every `__shfl_xor_sync` call: 0xffffffffu NEVER inside `tid < 4`
        shfl_calls = iter_calls_with_cond_stack(kbody, r"\b__shfl_xor_sync\s*\([^)]*\)")
        for call_txt, cstack in shfl_calls:
            if re.search(r"0xffffffffu?", call_txt, re.IGNORECASE):
                for cond in cstack:
                    if re.search(r"\btid\s*<\s*(?:4|8|16)\b", cond):
                        errs["R03_4PASS_CONVERGENT_SWAP_AND_BA_PIGGYBACK"].append(
                            f"R03: full-warp `__shfl_xor_sync(0xffffffffu, ...)` inside sub-warp `if ({cond})`! Use `tid < 32` or `0xfu`"
                        )

        # --- R04: 0-ULP Causal Conv4 + Exact expf + Softplus Guard + Arbitrary snaps ---
        if re.search(r"\b__expf\b", kbody):
            errs["R04_CAUSAL_CONV4_0ULP_AND_ARBITRARY_SNAPS_BITMASK"].append(
                "R04: forbidden fast approximate `__expf`; MUST use exact `expf`"
            )
        if not re.search(r"\bexpf\s*\(", kbody):
            errs["R04_CAUSAL_CONV4_0ULP_AND_ARBITRARY_SNAPS_BITMASK"].append(
                "R04: missing exact `expf(...)` in SiLU / beta / alpha epilogue"
            )
        if not re.search(r">\s*20\.0f\b", kbody):
            errs["R04_CAUSAL_CONV4_0ULP_AND_ARBITRARY_SNAPS_BITMASK"].append(
                "R04: missing `> 20.0f` softplus overflow guard"
            )
        else:
            # Verify EVERY `logf(1.0f + expf(VAR))` softplus call is guarded by `VAR > 20.0f`!
            sp_calls = list(re.finditer(r"\blogf\s*\(\s*1\.0f?\s*\+\s*expf\s*\(\s*(\w+)\s*\)\s*\)", kbody))
            if not sp_calls:
                errs["R04_CAUSAL_CONV4_0ULP_AND_ARBITRARY_SNAPS_BITMASK"].append(
                    "R04: missing `logf(1.0f + expf(...))` softplus calculation"
                )
            for sp_m in sp_calls:
                var_name = sp_m.group(1)
                prefix = kbody[max(0, sp_m.start() - 80) : sp_m.start()]
                if not re.search(rf"\b{re.escape(var_name)}\s*>\s*20\.0f\s*\?\s*{re.escape(var_name)}\s*:", prefix):
                    # Also accept enclosing `if (var > 20.0f) ... else ... logf(...)`
                    if not re.search(rf"\bif\s*\([^)]*\b{re.escape(var_name)}\s*>\s*20\.0f", prefix):
                        errs["R04_CAUSAL_CONV4_0ULP_AND_ARBITRARY_SNAPS_BITMASK"].append(
                            f"R04: UNGUARDED softplus `logf(1.0f + expf({var_name}))` missing `{var_name} > 20.0f` overflow guard!"
                        )
        if not (re.search(r"\bfmaf\s*\(", kbody) and re.search(r"\b__fmul_rn\s*\(", kbody)):
            errs["R04_CAUSAL_CONV4_0ULP_AND_ARBITRARY_SNAPS_BITMASK"].append(
                "R04: causal conv4 MUST preserve `fmaf` + `__fmul_rn` 0-ULP associativity"
            )

        # Arbitrary snaps bitmask check (accepts __popc OR incremental snap_slot, rejects hardcoded &1/&2 or sparse r*snap_stride)
        has_popc_snap = bool(re.search(r"__popc\s*\(\s*snaps\s*&\s*\(\s*\(\s*1u?\s*<<", kbody))
        has_inc_snap = bool(
            re.search(r"\b(?:snap_slot|s_slot|slot_idx)\s*\+\+|\+\+\s*(?:snap_slot|s_slot|slot_idx)\b", kbody)
        )
        has_sparse_bug = bool(
            re.search(r"snap_past\s*\+\s*(?:size_t\s*\(\s*r\s*\)|r)\s*\*\s*snap_stride", kbody)
            or re.search(r"=\s*(?:size_t\s*\(\s*r\s*\)|r)\s*\*\s*snap_stride", kbody)
        )
        has_generic_shift = bool(re.search(r"\(\s*snaps\s*>>\s*\w+\s*\)\s*&\s*1u?", kbody))
        has_hardcode_r2 = bool(
            re.search(r"snaps\s*&\s*1u?", kbody)
            and re.search(r"snaps\s*&\s*2u?", kbody)
            and not re.search(r"snaps\s*&\s*4u?", kbody)
            and not has_generic_shift
        )

        if has_sparse_bug:
            errs["R04_CAUSAL_CONV4_0ULP_AND_ARBITRARY_SNAPS_BITMASK"].append(
                "R04: WRONG sparse snapshot offset `r * snap_stride`! Must compact via `__popc(snaps & ((1u << r) - 1u)) * snap_stride`"
            )
        if has_hardcode_r2:
            errs["R04_CAUSAL_CONV4_0ULP_AND_ARBITRARY_SNAPS_BITMASK"].append(
                "R04: hardcoded `snaps & 1u`/`2u` misses row 2 (and row 3 for R=4)!"
            )
        if not (has_popc_snap or has_inc_snap):
            errs["R04_CAUSAL_CONV4_0ULP_AND_ARBITRARY_SNAPS_BITMASK"].append(
                "R04: missing compact snapshot slot indexing (`__popc(snaps & ((1u << r) - 1u))` or sequential `snap_slot++`)"
            )
        if not (has_generic_shift or re.search(r"snaps\s*&\s*4u?", kbody)):
            errs["R04_CAUSAL_CONV4_0ULP_AND_ARBITRARY_SNAPS_BITMASK"].append(
                "R04: missing row >= 2 snapshot bit test (`(snaps >> r) & 1u` or explicit `snaps & 4u`)"
            )
        if not re.search(r"mr\s*<\s*conv_dim", kbody):
            errs["R04_CAUSAL_CONV4_0ULP_AND_ARBITRARY_SNAPS_BITMASK"].append(
                "R04: missing `mr < conv_dim` split between conv4 and z-gate writeout"
            )
        # Verify full R=3/4 row writeout coverage for z-gate (`qkv_gate_out`), `beta_out`, and `alpha_out`
        for ri in range(4):
            has_z_row = bool(
                re.search(rf"qkv_gate_out\s*\[[^\]]*\]\s*=\s*v{ri}\b", kbody)
                or re.search(rf"\bstore_z\s*\(\s*{ri}\s*,\s*v{ri}\b", kbody)
            )
            if not has_z_row:
                errs["R04_CAUSAL_CONV4_0ULP_AND_ARBITRARY_SNAPS_BITMASK"].append(
                    f"R04: z-gate epilogue missing row {ri} writeout `qkv_gate_out[...] = v{ri}`"
                )
            has_beta_row = bool(
                re.search(rf"beta_out\s*\[[^\]]*\]\s*=\s*[^;]*\bval{ri}\b", kbody)
                or re.search(rf"\bstore_beta\s*\(\s*{ri}\s*,\s*val{ri}\b", kbody)
            )
            if not has_beta_row:
                errs["R04_CAUSAL_CONV4_0ULP_AND_ARBITRARY_SNAPS_BITMASK"].append(
                    f"R04: beta_out epilogue missing row {ri} writeout for `val{ri}`"
                )
            has_alpha_row = bool(
                re.search(rf"\bstore_alpha\s*\(\s*{ri}\s*,\s*val{ri}\b", kbody)
                or re.search(rf"alpha_out\s*\[[^\]]*\]\s*=\s*[^;]*\bg{ri}\b", kbody)
            )
            if not has_alpha_row:
                errs["R04_CAUSAL_CONV4_0ULP_AND_ARBITRARY_SNAPS_BITMASK"].append(
                    f"R04: alpha_out epilogue missing row {ri} writeout for `val{ri}`/`g{ri}`"
                )
        if not (re.search(r"b64\s*<\s*v_heads", kbody) and re.search(r"\bi\s*<\s*v_heads", kbody)):
            errs["R04_CAUSAL_CONV4_0ULP_AND_ARBITRARY_SNAPS_BITMASK"].append(
                "R04: missing `b64 < v_heads` / `i < v_heads` guards on beta_out / alpha_out"
            )

    # ------------------------------------------------------------------
    # R05: C ABI export (`seams.cpp`) & Single-Seq Fence (`seams_qwen4.cpp`)
    # ------------------------------------------------------------------
    for legacy_c in ("herd_imma_gdn_mixed2_conv_gates_r1", "herd_imma_gdn_mixed2_conv_gates_r2"):
        if extract_function_def(seams_clean, legacy_c) is None:
            errs["R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE"].append(
                f"R05: seams.cpp missing backward-compat C export `{legacy_c}`"
            )

    c_rn = extract_function_def(seams_str, "herd_imma_gdn_mixed2_conv_gates_rN")
    if not c_rn:
        errs["R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE"].append(
            "R05: seams.cpp missing C export `herd_imma_gdn_mixed2_conv_gates_rN`"
        )
    else:
        c_hdr, c_params, c_body = c_rn
        if 'extern "C"' not in c_hdr or 'visibility("default")' not in c_hdr:
            errs["R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE"].append(
                'R05: `herd_imma_gdn_mixed2_conv_gates_rN` must be `extern "C" __attribute__((visibility("default")))`'
            )
        if not re.search(r"\bint\s+rows\b", c_params):
            errs["R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE"].append(
                "R05: `herd_imma_gdn_mixed2_conv_gates_rN` missing `int rows` parameter"
            )
        if "HERD_MUSA_GDN_FUSE_CONV_EPILOGUE" not in c_body:
            errs["R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE"].append(
                "R05: `herd_imma_gdn_mixed2_conv_gates_rN` missing `HERD_MUSA_GDN_FUSE_CONV_EPILOGUE` env gate"
            )
        if not re.search(r"rows\s*<\s*1\s*\|\|\s*rows\s*>\s*4|!\s*\(\s*rows\s*>=\s*1\s*&&\s*rows\s*<=\s*4\s*\)", c_body):
            errs["R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE"].append(
                "R05: `herd_imma_gdn_mixed2_conv_gates_rN` missing `rows < 1 || rows > 4` guard"
            )
        if "tp2_lookup_dense" not in c_body:
            errs["R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE"].append(
                "R05: `herd_imma_gdn_mixed2_conv_gates_rN` missing `tp2_lookup_dense` exclusion"
            )
        if not re.search(r"u4_wqkv->is_u3", c_body):
            errs["R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE"].append(
                "R05: `herd_imma_gdn_mixed2_conv_gates_rN` missing `!u4_wqkv->is_u3` guard"
            )
        if not re.search(r"imma_mixed2_gdn_conv_gates_rN\s*\(", c_body):
            errs["R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE"].append(
                "R05: `herd_imma_gdn_mixed2_conv_gates_rN` does not forward to `gm::imma_mixed2_gdn_conv_gates_rN`"
            )

    # seams_qwen4.cpp audit
    if not re.search(
        r'extern\s+"C"\s+__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)\s+bool\s+herd_imma_gdn_mixed2_conv_gates_rN\s*\(|'
        r'extern\s+"C"\s+bool\s+herd_imma_gdn_mixed2_conv_gates_rN\s*\([^;]*__attribute__\s*\(\s*\(\s*weak\s*\)\s*\)',
        qwen4_str,
        re.DOTALL,
    ):
        errs["R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE"].append(
            "R05: seams_qwen4.cpp missing weak declaration of `herd_imma_gdn_mixed2_conv_gates_rN`"
        )

    if not re.search(r'dlsym\s*\(\s*RTLD_DEFAULT\s*,\s*"herd_imma_gdn_mixed2_conv_gates_rN"\s*\)', qwen4_str):
        errs["R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE"].append(
            'R05: seams_qwen4.cpp missing `dlsym(RTLD_DEFAULT, "herd_imma_gdn_mixed2_conv_gates_rN")` fallback'
        )

    # Verify the fused dispatch lives strictly inside `!e->rows_of_` single-seq fence
    fused_calls = iter_calls_with_cond_stack(qwen4_clean, r"\bleap_q4_gdn_raw_fp16_state_only_rN\s*\(")
    if not fused_calls:
        errs["R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE"].append(
            "R05: seams_qwen4.cpp missing `leap_q4_gdn_raw_fp16_state_only_rN` downstream call"
        )
    else:
        for _, cstack in fused_calls:
            joined = " && ".join(cstack)
            if not re.search(r"!\s*e->rows_of_", joined):
                errs["R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE"].append(
                    "R05: CRITICAL FENCE VIOLATION — fused GDN conv epilogue is NOT enclosed by `!e->rows_of_` single-seq guard!"
                )
            if not (
                re.search(r"\bn\s*>=\s*1\s*&&\s*n\s*<=\s*4\b", joined)
                or re.search(r"\bn\s*<=\s*4\b", joined)
                or re.search(r"\bn\s*==\s*3\b.*\bn\s*==\s*4\b", joined)
            ):
                errs["R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE"].append(
                    f"R05: seams_qwen4.cpp fused dispatch condition `{joined}` does not enable `n in 1..4`"
                )
            if "musa_gdn_fuse_conv_epilogue_enabled" not in joined or "leap_q4_gdn_raw_fp16_conv_epilogue_allowed" not in joined:
                errs["R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE"].append(
                    "R05: seams_qwen4.cpp missing `musa_gdn_fuse_conv_epilogue_enabled()` or `leap_q4_gdn_raw_fp16_conv_epilogue_allowed()` gate"
                )

    # Verify `n == 1` uses `state_only_r1` and `n in 2..4` does NOT route to `state_only_r1`
    r1_calls = iter_calls_with_cond_stack(qwen4_clean, r"\bleap_q4_gdn_raw_fp16_state_only_r1\s*\(")
    if not r1_calls:
        errs["R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE"].append(
            "R05: seams_qwen4.cpp missing `leap_q4_gdn_raw_fp16_state_only_r1` for `n == 1`"
        )
    else:
        for _, cstack in r1_calls:
            joined = " && ".join(cstack)
            if re.search(r"\bn\s*==\s*3\b|\bn\s*<=\s*3\b|\bn\s*<=\s*4\b", cstack[-1] if cstack else ""):
                errs["R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE"].append(
                    f"R05: `state_only_r1` mistakenly guarded by `{cstack[-1]}` instead of `n == 1`"
                )
            elif not re.search(r"\bn\s*==\s*1\b", joined):
                errs["R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE"].append(
                    "R05: `state_only_r1` must be guarded by `n == 1`"
                )

    # Verify fallback to lin_mixed + leap_q4_gdn_raw_fp16_decode_fused remains intact
    if "e->lin_mixed(" not in qwen4_clean or "leap_q4_gdn_raw_fp16_decode_fused(" not in qwen4_clean:
        errs["R05_C_ABI_EXPORT_AND_SEAMS_QWEN4_SINGLE_SEQ_FENCE"].append(
            "R05: seams_qwen4.cpp missing fallback to `e->lin_mixed` + `leap_q4_gdn_raw_fp16_decode_fused`"
        )

    return errs


# ============================================================================
# 4. Meta-QA Fixtures: 3 Heterogenous Legal Golden C++ Styles + 28 Mutants
# ============================================================================

GOLDEN_HPP_A = """
namespace herd::grouped_moe {
bool imma_mixed2_gdn_conv_gates_r1(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream);
bool imma_mixed2_gdn_conv_gates_r2(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream);
bool imma_mixed2_gdn_conv_gates_rN(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, int rows, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream);
}
"""

GOLDEN_HIP_A = """
template <int R>
__device__ __forceinline__ void
inline_quant_fp32_2048_rN_qtr0(const float* __restrict__ x, int rows, uint32_t* sx,
                               float& xsc0, uint32_t& xsu0, uint32_t& q_a0, uint32_t& q_b0,
                               float& xsc1, uint32_t& xsu1, uint32_t& q_a1, uint32_t& q_b1,
                               float& xsc2, uint32_t& xsu2, uint32_t& q_a2, uint32_t& q_b2,
                               float& xsc3, uint32_t& xsu3, uint32_t& q_a3, uint32_t& q_b3) {
    const int tid = int(threadIdx.x);
    __shared__ union {
        float wmax[8];
        uint32_t wsum[8];
    } rbuf;
    for (int ri = 0; ri < R; ++ri) {
        __syncthreads();
        if (tid < 128) sx[ri * 128 + tid] = 0x80808080u;
        __syncthreads();
    }
}

template <int R>
__global__ void __launch_bounds__(256, 4) imma_mixed2_gdn_conv_gates_rN_kernel(
    const float* __restrict__ x, int rows,
    const void* ba_base, size_t ba_sc_off, size_t ba_ws_off, int ba_n_out, float ba_os,
    const void* wqkv_base, size_t wqkv_sc_off, size_t wqkv_ws_off, int wqkv_n_out, int nb_wqkv, float wqkv_os,
    float* __restrict__ qkv_gate_out,
    const float* __restrict__ conv_w, float* __restrict__ past, float* __restrict__ qkv_out,
    const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ alpha_out, float* __restrict__ beta_out,
    int conv_dim, int v_heads,
    float* __restrict__ snap_past, size_t snap_stride, unsigned snaps) {
    __shared__ uint32_t sx[R * 128];
    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;
    uint32_t xsu0 = 0u, xsu1 = 0u, xsu2 = 0u, xsu3 = 0u;
    uint32_t q_a0 = 0u, q_b0 = 0u, q_a1 = 0u, q_b1 = 0u, q_a2 = 0u, q_b2 = 0u, q_a3 = 0u, q_b3 = 0u;
    inline_quant_fp32_2048_rN_qtr0<R>(
        x, rows, sx, xsc0, xsu0, q_a0, q_b0, xsc1, xsu1, q_a1, q_b1,
        xsc2, xsu2, q_a2, q_b2, xsc3, xsu3, q_a3, q_b3);
    const int b64 = int(blockIdx.x);
    if (b64 >= nb_wqkv) return;
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int r64 = tid >> 2;
    constexpr int k128 = 16;
    const auto* wb = static_cast<const uint8_t*>(wqkv_base);
    const uint4* wp = reinterpret_cast<const uint4*>(wb) + size_t(b64) * size_t(k128) * 256u + size_t(tid);
    unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    unsigned int ba_acc0 = 0u, ba_acc1 = 0u, ba_acc2 = 0u, ba_acc3 = 0u;
    uint4 w_cur = wp[0];
    for (int p = 0; p < 4; ++p) {
        for (int kt = 0; kt < 4; ++kt) {
            const int kt_abs = p * 4 + kt;
            uint4 w_nxt;
            if (kt_abs + 1 < k128) w_nxt = wp[size_t(kt_abs + 1) * 256u];
            const int ko = kt * 32 + k4;
            acc0 = __dp4a(w_cur.x, sx[ko], acc0);
            acc1 = __dp4a(w_cur.y, sx[128 + ko], acc1);
            acc2 = __dp4a(w_cur.z, sx[256 + ko], acc2);
            if constexpr (R >= 4) acc3 = __dp4a(w_cur.w, sx[384 + ko], acc3);
            w_cur = w_nxt;
        }
        if (b64 < ba_n_out && tid < 4) {
            const uint4* ba_wp = reinterpret_cast<const uint4*>(ba_base) + size_t(b64 * 4 + k4);
            uint4 bw_cur = ba_wp[size_t(p * 8) * 256u];
            for (int kt = 0; kt < 8; ++kt) {
                const int kt_abs = p * 8 + kt;
                uint4 bw_nxt;
                if (kt + 1 < 8) bw_nxt = ba_wp[size_t(kt_abs + 1) * 256u];
                const int ko = kt * 16 + k4;
                ba_acc0 = __dp4a(bw_cur.x, sx[ko], ba_acc0);
                ba_acc1 = __dp4a(bw_cur.x, sx[128 + ko], ba_acc1);
                ba_acc2 = __dp4a(bw_cur.x, sx[256 + ko], ba_acc2);
                if constexpr (R >= 4) ba_acc3 = __dp4a(bw_cur.x, sx[384 + ko], ba_acc3);
                bw_cur = bw_nxt;
            }
        }
        if (p < 3) {
            __syncthreads();
            if (p == 0 && tid >= 128) {
                const int t = tid - 128;
                sx[0 * 128 + t] = q_a0; sx[1 * 128 + t] = q_a1; sx[2 * 128 + t] = q_a2;
                if constexpr (R >= 4) sx[3 * 128 + t] = q_a3;
            } else if (p == 1 && tid < 128) {
                sx[0 * 128 + tid] = q_a0; sx[1 * 128 + tid] = q_a1; sx[2 * 128 + tid] = q_a2;
                if constexpr (R >= 4) sx[3 * 128 + tid] = q_a3;
            } else if (p == 2 && tid >= 128) {
                const int t = tid - 128;
                sx[0 * 128 + t] = q_b0; sx[1 * 128 + t] = q_b1; sx[2 * 128 + t] = q_b2;
                if constexpr (R >= 4) sx[3 * 128 + t] = q_b3;
            }
            __syncthreads();
        }
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1); acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    if constexpr (R >= 4) {
        acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1); acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    }
    if (k4 == 0) {
        const int mr = b64 * 64 + r64;
        if (mr < wqkv_n_out) {
            const float v0 = float(acc0), v1 = float(acc1), v2 = float(acc2), v3 = float(acc3);
            if (mr < conv_dim) {
                const float* wc = conv_w + size_t(mr) * 4u;
                float* st = past + size_t(mr) * 3u;
                float s0 = st[0], s1 = st[1], s2 = st[2];
                auto step_conv = [&](int r, float vr) {
                    const float sum = fmaf(vr, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
                    s0 = s1; s1 = s2; s2 = vr;
                    if (snap_past && ((snaps >> r) & 1u)) {
                        const size_t slot = size_t(__popc(snaps & ((1u << r) - 1u))) * snap_stride;
                        float* dst = snap_past + slot + size_t(mr) * 3u;
                        dst[0] = s0; dst[1] = s1; dst[2] = s2;
                    }
                    qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
                };
                step_conv(0, v0);
                if (1 < rows) step_conv(1, v1);
                if (2 < rows) step_conv(2, v2);
                if constexpr (R >= 4) { if (3 < rows) step_conv(3, v3); }
                st[0] = s0; st[1] = s1; st[2] = s2;
            } else {
                qkv_gate_out[size_t(0) * size_t(wqkv_n_out) + size_t(mr)] = v0;
                qkv_gate_out[size_t(1) * size_t(wqkv_n_out) + size_t(mr)] = v1;
                qkv_gate_out[size_t(2) * size_t(wqkv_n_out) + size_t(mr)] = v2;
                if constexpr (R >= 4) qkv_gate_out[size_t(3) * size_t(wqkv_n_out) + size_t(mr)] = v3;
            }
        }
    }
    if (b64 < ba_n_out) {
        if (tid < 32) {
            ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 1); ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 2);
            ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 1); ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 2);
            ba_acc2 += __shfl_xor_sync(0xffffffffu, ba_acc2, 1); ba_acc2 += __shfl_xor_sync(0xffffffffu, ba_acc2, 2);
            if constexpr (R >= 4) {
                ba_acc3 += __shfl_xor_sync(0xffffffffu, ba_acc3, 1); ba_acc3 += __shfl_xor_sync(0xffffffffu, ba_acc3, 2);
            }
            if (tid == 0) {
                const float val0 = float(ba_acc0), val1 = float(ba_acc1), val2 = float(ba_acc2), val3 = float(ba_acc3);
                if (b64 < v_heads) {
                    beta_out[size_t(0) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val0));
                    beta_out[size_t(1) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val1));
                    beta_out[size_t(2) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val2));
                    if constexpr (R >= 4) beta_out[size_t(3) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val3));
                } else {
                    const int i = b64 - v_heads;
                    if (i < v_heads) {
                        const float g0 = val0 + dt[i], g1 = val1 + dt[i], g2 = val2 + dt[i], g3 = val3 + dt[i];
                        alpha_out[size_t(0) * size_t(v_heads) + size_t(i)] = expf((g0 > 20.0f ? g0 : logf(1.0f + expf(g0))) * a[i]);
                        alpha_out[size_t(1) * size_t(v_heads) + size_t(i)] = expf((g1 > 20.0f ? g1 : logf(1.0f + expf(g1))) * a[i]);
                        alpha_out[size_t(2) * size_t(v_heads) + size_t(i)] = expf((g2 > 20.0f ? g2 : logf(1.0f + expf(g2))) * a[i]);
                        if constexpr (R >= 4) alpha_out[size_t(3) * size_t(v_heads) + size_t(i)] = expf((g3 > 20.0f ? g3 : logf(1.0f + expf(g3))) * a[i]);
                    }
                }
            }
        }
    }
}

bool imma_mixed2_gdn_conv_gates_r1(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream) { return true; }

bool imma_mixed2_gdn_conv_gates_r2(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream) { return true; }

bool imma_mixed2_gdn_conv_gates_rN(const ImmaGrMatDesc& wqkv, const ImmaGrMatDesc& ba,
                                   const float* x, int rows, float* qkv_gate_out,
                                   const float* conv_w, float* past, float* qkv_out,
                                   const float* dt, const float* a,
                                   float* alpha_out, float* beta_out,
                                   int k_heads, int v_heads,
                                   float* snap_past, size_t snap_stride, unsigned snaps,
                                   void* stream) {
    if (rows == 1) {
        return imma_mixed2_gdn_conv_gates_r1(wqkv, ba, x, qkv_gate_out, conv_w, past, qkv_out,
                                             dt, a, alpha_out, beta_out, k_heads, v_heads,
                                             snap_past, snap_stride, snaps, stream);
    }
    if (rows == 2) {
        return imma_mixed2_gdn_conv_gates_r2(wqkv, ba, x, qkv_gate_out, conv_w, past, qkv_out,
                                             dt, a, alpha_out, beta_out, k_heads, v_heads,
                                             snap_past, snap_stride, snaps, stream);
    }
    if (rows < 1 || rows > 4) return false;
    if (!wqkv.base || !ba.base || !x || !qkv_gate_out || !conv_w || !past || !qkv_out ||
        !dt || !a || !alpha_out || !beta_out) return false;
    if (wqkv.n_in != 2048 || ba.n_in != 2048) return false;
    if (!wqkv.is_u4 || wqkv.is_u3 || ba.is_u4 || ba.is_u3) return false;
    if (k_heads <= 0 || v_heads <= 0 || v_heads > 32) return false;
    if (ba.n_out != 2 * v_heads) return false;
    const int conv_dim = (2 * k_heads + v_heads) * 128;
    const int d_inner = v_heads * 128;
    if (wqkv.n_out != conv_dim + d_inner) return false;
    const int wqkv_np = (wqkv.n_out_padded > 0) ? wqkv.n_out_padded : wqkv.n_out;
    const int ba_np = (ba.n_out_padded > 0) ? ba.n_out_padded : ba.n_out;
    if ((wqkv_np & 63) != 0 || (ba_np & 63) != 0 || ba_np != 64) return false;
    const int nb_wqkv = wqkv_np >> 6;
    if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;
    const unsigned sn_p = snap_past ? snaps : 0u;
    auto s = static_cast<cudaStream_t>(stream);
    if (rows == 3) {
        imma_mixed2_gdn_conv_gates_rN_kernel<3><<<unsigned(nb_wqkv), 256, 0, s>>>(
            x, rows, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    } else {
        imma_mixed2_gdn_conv_gates_rN_kernel<4><<<unsigned(nb_wqkv), 256, 0, s>>>(
            x, rows, ba.base, ba.scales_off, ba.wsums_off, ba.n_out, ba.out_scale,
            wqkv.base, wqkv.scales_off, wqkv.wsums_off, wqkv.n_out, nb_wqkv, wqkv.out_scale,
            qkv_gate_out, conv_w, past, qkv_out, dt, a, alpha_out, beta_out,
            conv_dim, v_heads, snap_past, snap_stride, sn_p);
    }
    return true;
}
"""

GOLDEN_SEAMS_A = """
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_r1(
    const void* wqkv_gate_p) noexcept { return true; }
extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_r2(
    const void* wqkv_gate_p) noexcept { return true; }

extern "C" __attribute__((visibility("default"))) bool herd_imma_gdn_mixed2_conv_gates_rN(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, int rows, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_EPILOGUE");
        return !v || v[0] != '0';
    }();
    if (!enabled || !wqkv_gate_p || !ba_p || !x || rows < 1 || rows > 4) return false;
    if (wqkv_n_in != 2048 || ba_n_in != 2048) return false;
    if (gm::tp2_lookup_dense(wqkv_gate_p) || gm::tp2_lookup_dense(ba_p)) return false;
    const gm::ImmaU4DenseMeta* u4_wqkv = gm::imma_lookup_u4_dense(wqkv_gate_p);
    const gm::ImmaU8Meta* u8_ba = gm::imma_lookup_u8(ba_p);
    if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;
    if (u4_wqkv->n_in != 2048 || u4_wqkv->n_out != wqkv_n_out) return false;
    if (u8_ba->n_in != 2048 || u8_ba->n_out != ba_n_out) return false;
    return gm::imma_mixed2_gdn_conv_gates_rN(
        d_wqkv, d_ba, x, rows, qkv_gate_out, conv_w, past, qkv_out,
        dt, a, alpha_out, beta_out, k_heads, v_heads,
        snap_past, snap_stride, snaps, stream);
}
"""

GOLDEN_QWEN4_A = """
extern "C" __attribute__((weak)) bool herd_imma_gdn_mixed2_conv_gates_r1(void*) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_gdn_mixed2_conv_gates_r2(void*) noexcept;
extern "C" __attribute__((weak)) bool herd_imma_gdn_mixed2_conv_gates_rN(
    const void* wqkv_gate_p, float wqkv_scale, int wqkv_n_in, int wqkv_n_out,
    const void* ba_p, float ba_scale, int ba_n_in, int ba_n_out,
    const float* x, int rows, float* qkv_gate_out,
    const float* conv_w, float* past, float* qkv_out,
    const float* dt, const float* a, float* alpha_out, float* beta_out,
    int k_heads, int v_heads,
    float* snap_past, std::size_t snap_stride, unsigned snaps,
    void* stream) noexcept;

void q4_gdn_step(Qwen4* e, Qwen4::Block& b, int n) {
    if (!e->rows_of_ && b.wqkv_gate.p && b.beta_alpha.p &&
        e->s_dim_ == herd::leapquant::kHeadDim && n < 16) {
        if (raw_fp16 && n >= 1 && n <= 4 && musa_gdn_fuse_conv_epilogue_enabled() &&
            herd::leapquant::leap_q4_gdn_raw_fp16_conv_epilogue_allowed()) {
            static const GdnMixedConvRnFn gdn_mixed2_conv_rN = []() noexcept -> GdnMixedConvRnFn {
                if (herd_imma_gdn_mixed2_conv_gates_rN != nullptr) return &herd_imma_gdn_mixed2_conv_gates_rN;
                return reinterpret_cast<GdnMixedConvRnFn>(dlsym(RTLD_DEFAULT, "herd_imma_gdn_mixed2_conv_gates_rN"));
            }();
            bool fused_ok = false;
            if (n == 1) {
                fused_ok = gdn_mixed2_conv_r1 != nullptr && gdn_mixed2_conv_r1(e);
            } else if (n == 2) {
                fused_ok = gdn_mixed2_conv_r2 != nullptr && gdn_mixed2_conv_r2(e);
            } else {
                fused_ok = gdn_mixed2_conv_rN != nullptr && gdn_mixed2_conv_rN(
                    b.wqkv_gate.p, b.wqkv_gate.scale, int(b.wqkv_gate.n_in), int(b.wqkv_gate.n_out),
                    b.beta_alpha.p, b.beta_alpha.scale, int(b.beta_alpha.n_in), int(b.beta_alpha.n_out),
                    e->xn_, n, e->qkv_gate_,
                    strata::poly::fp(b.conv), b.past, e->qkv_,
                    strata::poly::fp(b.dt), strata::poly::fp(b.a), e->alpha_, e->beta_,
                    e->k_heads_, e->v_heads_,
                    e->snap_bits_ ? e->snap_at_ + (b.past - e->state_) : nullptr,
                    e->rec_n_, e->snap_bits_, e->st_);
            }
            if (fused_ok) {
                void* const raw_wo_q8 = musa_gdn_skip_wo_q8(e, b, n) ? nullptr : wo_q8;
                if (n == 1) {
                    herd::leapquant::leap_q4_gdn_raw_fp16_state_only_r1(e);
                } else {
                    herd::leapquant::leap_q4_gdn_raw_fp16_state_only_rN(e, n);
                }
                e->lin(b.wo, e->gated_, e->ao_, n, raw_wo_q8);
                return;
            }
        }
        e->lin_mixed(ws, ys, 2, n);
        herd::leapquant::leap_q4_gdn_raw_fp16_decode_fused(e);
    }
}
"""

# Golden Style B: reuses inline_quant_fp32_2048_r4_qtr0, uses incremental `snap_slot++`,
# uses `0xfu` sub-warp shuffle inside `tid < 4`, and dispatches all `n in 1..4` via `rN`.
GOLDEN_HIP_B = GOLDEN_HIP_A.replace(
    "inline_quant_fp32_2048_rN_qtr0",
    "inline_quant_fp32_2048_r4_qtr0",
).replace(
    "inline_quant_fp32_2048_r4_qtr0<R>(",
    "inline_quant_fp32_2048_r4_qtr0(",
).replace(
    """                auto step_conv = [&](int r, float vr) {
                    const float sum = fmaf(vr, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
                    s0 = s1; s1 = s2; s2 = vr;
                    if (snap_past && ((snaps >> r) & 1u)) {
                        const size_t slot = size_t(__popc(snaps & ((1u << r) - 1u))) * snap_stride;
                        float* dst = snap_past + slot + size_t(mr) * 3u;
                        dst[0] = s0; dst[1] = s1; dst[2] = s2;
                    }
                    qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
                };""",
    """                size_t snap_slot = 0u;
                auto step_conv = [&](int r, float vr) {
                    const float sum = fmaf(vr, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))));
                    s0 = s1; s1 = s2; s2 = vr;
                    if (snap_past && ((snaps >> r) & 1u)) {
                        float* dst = snap_past + (snap_slot++) * snap_stride + size_t(mr) * 3u;
                        dst[0] = s0; dst[1] = s1; dst[2] = s2;
                    }
                    qkv_out[size_t(r) * size_t(conv_dim) + size_t(mr)] = sum * (1.0f / (1.0f + expf(-sum)));
                };""",
).replace(
    """        if (tid < 32) {
            ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 1); ba_acc0 += __shfl_xor_sync(0xffffffffu, ba_acc0, 2);
            ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 1); ba_acc1 += __shfl_xor_sync(0xffffffffu, ba_acc1, 2);
            ba_acc2 += __shfl_xor_sync(0xffffffffu, ba_acc2, 1); ba_acc2 += __shfl_xor_sync(0xffffffffu, ba_acc2, 2);
            if constexpr (R >= 4) {
                ba_acc3 += __shfl_xor_sync(0xffffffffu, ba_acc3, 1); ba_acc3 += __shfl_xor_sync(0xffffffffu, ba_acc3, 2);
            }""",
    """        if (tid < 4) {
            ba_acc0 += __shfl_xor_sync(0xfu, ba_acc0, 1); ba_acc0 += __shfl_xor_sync(0xfu, ba_acc0, 2);
            ba_acc1 += __shfl_xor_sync(0xfu, ba_acc1, 1); ba_acc1 += __shfl_xor_sync(0xfu, ba_acc1, 2);
            ba_acc2 += __shfl_xor_sync(0xfu, ba_acc2, 1); ba_acc2 += __shfl_xor_sync(0xfu, ba_acc2, 2);
            if constexpr (R >= 4) {
                ba_acc3 += __shfl_xor_sync(0xfu, ba_acc3, 1); ba_acc3 += __shfl_xor_sync(0xfu, ba_acc3, 2);
            }""",
)

GOLDEN_QWEN4_B = GOLDEN_QWEN4_A.replace(
    """            bool fused_ok = false;
            if (n == 1) {
                fused_ok = gdn_mixed2_conv_r1 != nullptr && gdn_mixed2_conv_r1(e);
            } else if (n == 2) {
                fused_ok = gdn_mixed2_conv_r2 != nullptr && gdn_mixed2_conv_r2(e);
            } else {
                fused_ok = gdn_mixed2_conv_rN != nullptr && gdn_mixed2_conv_rN(""",
    """            const bool fused_ok = (gdn_mixed2_conv_rN != nullptr) && gdn_mixed2_conv_rN(""",
).replace(
    """                    e->rec_n_, e->snap_bits_, e->st_);
            }""",
    """                    e->rec_n_, e->snap_bits_, e->st_);""",
)

# Golden Style C: comment decoys containing forbidden tokens (`atomicAdd`, `__expf`, `float v[4]`, `blk == 0`)
GOLDEN_HIP_C = (
    "// Decoy comments: atomicAdd(p, 1); __expf(-x); float v[4]; __shared__ float s_conv[256];\n"
    "/* Also never do: if (blk == 0) b64 = blk - 1; sx[R * 256]; */\n"
    + GOLDEN_HIP_A
)


# ============================================================================
# 5. Unittest Suite (6 Structured Adversarial Tests covering R01..R06)
# ============================================================================

class TestWaveM10DGdnConvR3R4(unittest.TestCase):
    """Adversarial CCT + 0-ULP Oracle + Closed-Loop Meta-QA + Live Repo Audit."""

    def test_01_cct_4pass_quant_gemv_and_ba_piggyback(self) -> None:
        """R01/R02/R03 CCT: 4-Pass K-Quarter 0-reload quant + U4 wqkv + U8 ba piggyback & 4 fault witnesses."""
        K = 64  # Scaled K (16 words = 4 quarters x 4 words/quarter), exact quarter-swap semantics
        ba_n_out = 4
        n_u4 = 8  # > ba_n_out to test both piggyback CTAs (0..3) and pure U4 CTAs (4..7)

        # Deterministic varied weights
        w_u4 = [[((r * 7 + k * 3 + 5) & 0xF) for k in range(K)] for r in range(n_u4)]
        w_u4_sc = [f32(0.015 + 0.003 * r) for r in range(n_u4)]
        w_u8 = [[((r * 13 + k * 11 + 17) & 0xFF) for k in range(ba_n_out * 0 + K)] for r in range(ba_n_out)]
        w_u8_sc = [f32(0.008 + 0.002 * r) for r in range(ba_n_out)]

        # CCT matrix: (R, rows, x_pattern)
        cases = [
            (3, 3, "mixed_signs"),
            (3, 3, "zero_row_mid"),
            (4, 4, "mixed_signs"),
            (4, 3, "partial_rows_in_r4"),
            (4, 4, "extreme_dynamic_range"),
        ]

        def make_x(rows: int, pat: str) -> List[List[float]]:
            xs: List[List[float]] = []
            for ri in range(rows):
                if pat == "zero_row_mid" and ri == 1:
                    xs.append([0.0] * K)
                elif pat == "extreme_dynamic_range":
                    xs.append([f32(((k - 31) * (ri + 1)) * (0.25 if k % 5 else 3.5)) for k in range(K)])
                else:
                    xs.append([f32(math.sin(0.37 * k + 1.9 * ri) * (1.2 + 0.4 * ri)) for k in range(K)])
            return xs

        for R, rows, pat in cases:
            with self.subTest(R=R, rows=rows, pat=pat):
                x_rows = make_x(rows, pat)
                u4_4p, u8_4p = simulate_4pass_kquarter_quant_and_gemv(
                    x_rows, R, w_u4, w_u4_sc, w_u8, w_u8_sc, ba_n_out, bug_mode="none"
                )
                # Reference: direct full-K quantized dot product (no quarter swap)
                for ri in range(rows):
                    amax = max(abs(f32(v)) for v in x_rows[ri])
                    xsc = f32(amax * (1.0 / 127.0)) if amax > 0.0 else 0.0
                    inv = f32(127.0 / amax) if amax > 0.0 else 0.0
                    qx = [
                        max(1, min(255, int(math.floor(f32(v) * inv + 0.5)) + 128)) if amax > 0.0 else 128
                        for v in x_rows[ri]
                    ]
                    xsu = sum(qx)
                    for b in range(n_u4):
                        acc = sum(w_u4[b][k] * qx[k] for k in range(K))
                        wsu = sum(w_u4[b])
                        ref = f32(float(acc - (wsu << 7) - (xsu << 3) + (K << 10)) * f32(w_u4_sc[b] * xsc))
                        self.assertEqual(f32_bits(u4_4p[ri][b]), f32_bits(ref))
                    for b in range(ba_n_out):
                        acc = sum(w_u8[b][k] * qx[k] for k in range(K))
                        wsu = sum(w_u8[b])
                        ref = f32(float(acc - ((wsu + xsu) << 7) + K * 16384) * f32(w_u8_sc[b] * xsc))
                        self.assertEqual(f32_bits(u8_4p[ri][b]), f32_bits(ref))

        # Constructive fault witnesses proving quarter swap & pass offsets are load-bearing
        x3 = make_x(3, "mixed_signs")
        ref_u4, ref_u8 = simulate_4pass_kquarter_quant_and_gemv(x3, 3, w_u4, w_u4_sc, w_u8, w_u8_sc, ba_n_out)
        bad_noswap_u4, _ = simulate_4pass_kquarter_quant_and_gemv(
            x3, 3, w_u4, w_u4_sc, w_u8, w_u8_sc, ba_n_out, bug_mode="no_swap"
        )
        self.assertNotEqual(bad_noswap_u4, ref_u4, "No-swap bug must corrupt U4 outputs")

        bad_div_u4, _ = simulate_4pass_kquarter_quant_and_gemv(
            x3, 3, w_u4, w_u4_sc, w_u8, w_u8_sc, ba_n_out, bug_mode="swap_only_ba_ctas"
        )
        # CTAs 0..3 match, CTAs 4..7 corrupted!
        self.assertEqual([r[:ba_n_out] for r in bad_div_u4], [r[:ba_n_out] for r in ref_u4])
        self.assertNotEqual([r[ba_n_out:] for r in bad_div_u4], [r[ba_n_out:] for r in ref_u4])

        _, bad_ba_u8 = simulate_4pass_kquarter_quant_and_gemv(
            x3, 3, w_u4, w_u4_sc, w_u8, w_u8_sc, ba_n_out, bug_mode="ba_forgot_pass_offset"
        )
        self.assertNotEqual(bad_ba_u8, ref_u8, "Missing p*8 pass offset must corrupt beta_alpha")

    def test_02_cct_causal_conv4_0ulp_and_arbitrary_snaps(self) -> None:
        """R04 CCT: (R in {3,4}) x (arbitrary snaps bitmask) x (snap_past null/valid) 0-ULP & 5 witnesses."""
        conv_w = [f32(0.3125), f32(-0.6875), f32(0.9375), f32(-0.4375)]
        past0 = [f32(1.125), f32(-0.75), f32(0.5)]
        v4_all = [f32(0.875), f32(-1.3125), f32(2.0625), f32(-0.625)]
        snap_stride = 12
        mr = 2
        CANARY = f32(-999999.25)

        # Compact table-driven CCT covering all critical (R, rows, snaps, has_snap_past) interactions
        cct_rows = [
            # R=3 wlen=3 core cases (including B=2 2-step MTP snaps=0b11!)
            (3, 3, 0b000, False),
            (3, 3, 0b000, True),
            (3, 3, 0b001, True),
            (3, 3, 0b010, True),
            (3, 3, 0b011, True),   # B=2 2-step MTP dual snapshot!
            (3, 3, 0b100, True),   # sparse row 2 only -> slot 0!
            (3, 3, 0b101, True),   # sparse row 0 & 2 -> slots 0, 1!
            (3, 3, 0b110, True),
            (3, 3, 0b111, True),
            (3, 3, 0b111, False),  # snap_past == nullptr with nonzero snaps!
            # R=4 full & partial rows
            (4, 4, 0b0000, True),
            (4, 4, 0b0011, True),
            (4, 4, 0b0111, True),
            (4, 4, 0b1001, True),  # sparse row 0 & 3 -> slots 0, 1!
            (4, 4, 0b1010, True),
            (4, 4, 0b1111, True),
            (4, 4, 0b1111, False),
            (4, 3, 0b1111, True),  # rows=3 in R=4: bit 3 must NOT write row 3 or advance past!
        ]

        for R, rows, snaps, has_snap in cct_rows:
            with self.subTest(R=R, rows=rows, snaps=bin(snaps), has_snap=has_snap):
                v_in = v4_all[:rows]
                qkv, past_f, sbuf, pwrites = simulate_causal_conv4_epilogue(
                    v_in, R, conv_w, past0, snaps, has_snap, snap_stride, mr
                )
                ref_qkv, ref_past, ref_sbuf = oracle_step_by_step_conv4(
                    v_in, conv_w, past0, snaps, has_snap, snap_stride, mr
                )
                self.assertEqual(pwrites, 1, "past must be written exactly once with final state")
                self.assertEqual([f32_bits(x) for x in qkv[:rows]], [f32_bits(x) for x in ref_qkv])
                self.assertEqual(f32_bits(qkv[rows]), f32_bits(CANARY), "qkv_out OOB canary clobbered")
                self.assertEqual([f32_bits(x) for x in past_f], [f32_bits(x) for x in ref_past])
                if has_snap:
                    assert sbuf is not None and ref_sbuf is not None
                    self.assertEqual([f32_bits(x) for x in sbuf], [f32_bits(x) for x in ref_sbuf])
                else:
                    self.assertIsNone(sbuf)

        # Witness 1: Missing >20.0f softplus guard overflows expf(90.0f) -> +inf -> alpha=0/NaN!
        a_neg = f32(-0.15)
        alpha_guarded = softplus_alpha_f32(f32(85.0), f32(5.0), a_neg, use_guard=True)
        alpha_unguarded = softplus_alpha_f32(f32(85.0), f32(5.0), a_neg, use_guard=False)
        self.assertTrue(math.isfinite(alpha_guarded) and alpha_guarded > 0.0)
        self.assertEqual(alpha_unguarded, 0.0, "Unguarded softplus at g=90 must collapse via expf overflow")
        self.assertNotEqual(f32_bits(alpha_guarded), f32_bits(alpha_unguarded))

        # Witness 2: Hardcoded snaps & 1 / & 2 misses row 2 in snaps=0b111
        _, _, bad_hc_sbuf, _ = simulate_causal_conv4_epilogue(
            v4_all[:3], 3, conv_w, past0, 0b111, True, snap_stride, mr, bug_mode="hardcode_snaps_1_2"
        )
        _, _, ref_sbuf_111 = oracle_step_by_step_conv4(v4_all[:3], conv_w, past0, 0b111, True, snap_stride, mr)
        self.assertNotEqual(bad_hc_sbuf, ref_sbuf_111)

        # Witness 3: Sparse `r * snap_stride` clobbers canary on `snaps=0b1001` (2 slots allocated, r=3 writes slot 3!)
        with self.assertRaises(IndexError):
            simulate_causal_conv4_epilogue(
                v4_all[:4], 4, conv_w, past0, 0b1001, True, snap_stride, mr, bug_mode="sparse_row_stride"
            )

        # Witness 4: Non-FMA associativity drifts by >= 1 ULP on cancellation-sensitive binary32 inputs
        w_sens = [f32(1.0000001), f32(-1.0000001), f32(1.0000002), f32(-1.0000002)]
        p_sens = [f32(1.3333334), f32(1.3333334), f32(0.7777778)]
        v_sens = [f32(0.7777778), f32(0.33333334), f32(-0.6666667)]
        q_fma, _, _, _ = simulate_causal_conv4_epilogue(v_sens, 3, w_sens, p_sens, 0, False, snap_stride, 0)
        q_nofma, _, _, _ = simulate_causal_conv4_epilogue(
            v_sens, 3, w_sens, p_sens, 0, False, snap_stride, 0, bug_mode="non_fma_assoc"
        )
        self.assertNotEqual(
            [f32_bits(x) for x in q_fma[:3]],
            [f32_bits(x) for x in q_nofma[:3]],
            "Non-FMA associativity witness must expose >= 1 ULP divergence",
        )

        # Witness 5: Dereferencing null snap_past when snaps != 0
        with self.assertRaises(RuntimeError):
            simulate_causal_conv4_epilogue(
                v4_all[:3], 3, conv_w, past0, 0b011, False, snap_stride, mr, bug_mode="null_snap_deref"
            )

    def test_03_cct_c_abi_and_seams_qwen4_dispatch(self) -> None:
        """R05 CCT: 18-row table-driven dispatch contract across single-seq/multi-seq/fallback/symbol axes."""
        # (rows_of, raw_fp16, n, env_fuse, allow_epi, link_mode, is_u3, is_tp2, nb_lt_ba, kernel_ok) -> expected
        table = [
            # Single-seq happy paths n=1..4 (weak & dlsym)
            ((False, True,  1, True,  True,  "weak",    False, False, False, True),  ("FUSED_R1_192CTA", "STATE_ONLY_R1")),
            ((False, True,  2, True,  True,  "weak",    False, False, False, True),  ("FUSED_R2_192CTA", "STATE_ONLY_RN")),
            ((False, True,  3, True,  True,  "weak",    False, False, False, True),  ("FUSED_R3_192CTA", "STATE_ONLY_RN")),
            ((False, True,  4, True,  True,  "weak",    False, False, False, True),  ("FUSED_R4_192CTA", "STATE_ONLY_RN")),
            ((False, True,  3, True,  True,  "dlsym",   False, False, False, True),  ("FUSED_R3_192CTA", "STATE_ONLY_RN")),
            ((False, True,  4, True,  True,  "dlsym",   False, False, False, True),  ("FUSED_R4_192CTA", "STATE_ONLY_RN")),
            # CRITICAL single-seq fence: multi-seq B=4/8 (`rows_of_ != nullptr`) MUST NEVER hit single-past* kernel!
            ((True,  True,  2, True,  True,  "weak",    False, False, False, True),  ("MULTI_SEQ_ROWS_OF", "MULTI_SEQ_GDN")),
            ((True,  True,  3, True,  True,  "weak",    False, False, False, True),  ("MULTI_SEQ_ROWS_OF", "MULTI_SEQ_GDN")),
            ((True,  True,  4, True,  True,  "weak",    False, False, False, True),  ("MULTI_SEQ_ROWS_OF", "MULTI_SEQ_GDN")),
            # Out-of-range n=5 / n=0 / n=16
            ((False, True,  5, True,  True,  "weak",    False, False, False, True),  ("FALLBACK_LIN_MIXED", "DECODE_FUSED")),
            ((False, True, 16, True,  True,  "weak",    False, False, False, True),  ("PREFILL_OR_LARGE_N", "PREFILL_GDN")),
            # Env/gate/symbol/type/TP2/geometry rejection -> clean fallback
            ((False, True,  3, False, True,  "weak",    False, False, False, True),  ("FALLBACK_LIN_MIXED", "DECODE_FUSED")),
            ((False, True,  3, True,  False, "weak",    False, False, False, True),  ("FALLBACK_LIN_MIXED", "DECODE_FUSED")),
            ((False, True,  3, True,  True,  "missing", False, False, False, True),  ("FALLBACK_LIN_MIXED", "DECODE_FUSED")),
            ((False, True,  3, True,  True,  "weak",    True,  False, False, True),  ("FALLBACK_LIN_MIXED", "DECODE_FUSED")),
            ((False, True,  3, True,  True,  "weak",    False, True,  False, True),  ("FALLBACK_LIN_MIXED", "DECODE_FUSED")),
            ((False, True,  4, True,  True,  "weak",    False, False, True,  True),  ("FALLBACK_LIN_MIXED", "DECODE_FUSED")),
            ((False, False, 3, True,  True,  "weak",    False, False, False, True),  ("FALLBACK_LIN_MIXED", "NON_RAW_FP16")),
        ]
        for args, expected in table:
            with self.subTest(args=args):
                self.assertEqual(simulate_seams_qwen4_dispatch(*args), expected)

        # Counterexample witness: dropping `!e->rows_of_` fence corrupts multi-seq B=4!
        corrupt = simulate_seams_qwen4_dispatch(
            True, True, 4, True, True, "weak", False, False, False, True, bug_drop_rows_of_fence=True
        )
        self.assertEqual(corrupt[0], "CORRUPT_SINGLE_PAST_ON_MULTI_SEQ")

    def test_04_meta_qa_three_goldens_zero_fp(self) -> None:
        """R06 Meta-QA: 3 distinct legal C++ styles (incl. comment decoys) achieve 0% false positives."""
        goldens = [
            ("GOLDEN_STYLE_A_popc_split_r1r2_rN", GOLDEN_HPP_A, GOLDEN_HIP_A, GOLDEN_SEAMS_A, GOLDEN_QWEN4_A),
            ("GOLDEN_STYLE_B_inc_slot_0xfu_unified_rN", GOLDEN_HPP_A, GOLDEN_HIP_B, GOLDEN_SEAMS_A, GOLDEN_QWEN4_B),
            ("GOLDEN_STYLE_C_comment_decoys", GOLDEN_HPP_A, GOLDEN_HIP_C, GOLDEN_SEAMS_A, GOLDEN_QWEN4_A),
        ]
        for name, hpp, hip, seams, qwen4 in goldens:
            with self.subTest(golden=name):
                res = audit_wave_m10d(hpp, hip, seams, qwen4)
                all_errs = [e for v in res.values() for e in v]
                self.assertEqual(all_errs, [], f"{name} produced false positives: {all_errs}")

    def test_05_meta_qa_32_mutants_100pct_killed(self) -> None:
        """R06 Meta-QA: 32 single-fault adversarial mutants killed 32/32 on exact target rule prefix."""
        # Each entry: (mutant_id, expected_rule_prefix, target_file_idx, old_sub, new_sub)
        # target_file_idx: 0=hpp, 1=hip, 2=seams, 3=qwen4
        mutants = [
            # R01 mutants (M01..M06)
            ("M01_drop_r2_hpp_compat", "R01", 0, "imma_mixed2_gdn_conv_gates_r2(", "imma_mixed2_gdn_conv_gates_r2_gone("),
            ("M02_r3_launches_r4", "R01", 1, "imma_mixed2_gdn_conv_gates_rN_kernel<3>", "imma_mixed2_gdn_conv_gates_rN_kernel<4>"),
            ("M03_tail_wave_193cta", "R01", 1, "<<<unsigned(nb_wqkv), 256", "<<<unsigned(nb_wqkv + 1), 256"),
            ("M04_missing_nb_lt_ba_guard", "R01", 1, "if (nb_wqkv <= 0 || nb_wqkv < ba.n_out) return false;", "if (nb_wqkv <= 0) return false;"),
            ("M05_missing_rows_gt4_guard", "R01", 1, "if (rows < 1 || rows > 4) return false;", "/* no rows guard */"),
            ("M06_missing_snap_null_mask", "R01", 1, "const unsigned sn_p = snap_past ? snaps : 0u;", "const unsigned sn_p = snaps;"),
            # R02 mutants (M07..M12)
            ("M07_2pass_sx_r256_smem_cliff", "R02", 1, "__shared__ uint32_t sx[R * 128];", "__shared__ uint32_t sx[R * 256];"),
            ("M08_extra_s_conv_smem", "R02", 1, "__shared__ uint32_t sx[R * 128];", "__shared__ uint32_t sx[R * 128]; __shared__ float s_conv[256];"),
            ("M09_local_array_lmem_float", "R02", 1, "const float v0 = float(acc0), v1 = float(acc1), v2 = float(acc2), v3 = float(acc3);", "float v[4]; v[0] = float(acc0); const float v0 = v[0], v1 = v[1], v2 = v[2], v3 = v[3];"),
            ("M10_local_array_lmem_acc", "R02", 1, "unsigned int acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;", "unsigned int acc[4]; unsigned int acc0 = acc[0], acc1 = acc[1], acc2 = acc[2], acc3 = acc[3];"),
            ("M11_dead_atomic_add", "R02", 1, "st[0] = s0; st[1] = s1; st[2] = s2;", "if (false) atomicAdd(st, 0.0f); st[0] = s0; st[1] = s1; st[2] = s2;"),
            ("M12_drop_launch_bounds", "R02", 1, "__launch_bounds__(256, 4) ", ""),
            # R03 mutants (M13..M18)
            ("M13_sync_inside_b64_lt_ba", "R03", 1, "        if (p < 3) {\n            __syncthreads();", "        if (b64 < ba_n_out) {\n            __syncthreads();"),
            ("M14_sync_inside_tid_lt_128", "R03", 1, "        if (p < 3) {\n            __syncthreads();", "        if (tid < 128) {\n            __syncthreads();"),
            ("M15_full_mask_shfl_in_tid4", "R03", 1, "if (tid < 32) {\n            ba_acc0 += __shfl_xor_sync(0xffffffffu", "if (tid < 4) {\n            ba_acc0 += __shfl_xor_sync(0xffffffffu"),
            ("M16_missing_ba_n_out_guard", "R03", 1, "if (b64 < ba_n_out && tid < 4)", "if (tid < 4)"),
            ("M17_legacy_blk0_tail_wave", "R03", 1, "const int b64 = int(blockIdx.x);", "const int blk = int(blockIdx.x); if (blk == 0) return; const int b64 = blk - 1;"),
            ("M18_missing_war_syncthreads", "R03", 1, "        if (p < 3) {\n            __syncthreads();", "        if (p < 3) {\n            /* missing WAR barrier */"),
            # R04 mutants (M19..M23)
            ("M19_approx_fast_expf", "R04", 1, "expf(-sum)", "__expf(-sum)"),
            ("M20_drop_softplus_20f_guard", "R04", 1, "(g0 > 20.0f ? g0 : logf(1.0f + expf(g0)))", "logf(1.0f + expf(g0))"),
            ("M21_hardcode_snaps_1_2_only", "R04", 1, "if (snap_past && ((snaps >> r) & 1u)) {\n                        const size_t slot = size_t(__popc(snaps & ((1u << r) - 1u))) * snap_stride;", "if (snap_past && (snaps & 1u)) { float* d0 = snap_past; } if (snap_past && (snaps & 2u)) {\n                        const size_t slot = snap_stride;"),
            ("M22_sparse_r_snap_stride", "R04", 1, "const size_t slot = size_t(__popc(snaps & ((1u << r) - 1u))) * snap_stride;", "const size_t slot = size_t(r) * snap_stride;"),
            ("M23_drop_fmaf_fmul_rn", "R04", 1, "fmaf(vr, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], __fmul_rn(s0, wc[0]))))", "s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + vr * wc[3]"),
            # R05 mutants (M24..M28)
            ("M24_c_abi_allow_u3", "R05", 2, "if (!u4_wqkv || u4_wqkv->is_u3 || !u8_ba) return false;", "if (!u4_wqkv || !u8_ba) return false;"),
            ("M25_c_abi_missing_rows_guard", "R05", 2, "|| rows < 1 || rows > 4", ""),
            ("M26_drop_single_seq_rows_of_fence", "R05", 3, "if (!e->rows_of_ && b.wqkv_gate.p", "if (b.wqkv_gate.p"),
            ("M27_stuck_at_n_le_2", "R05", 3, "raw_fp16 && n >= 1 && n <= 4", "raw_fp16 && (n == 1 || n == 2)"),
            ("M28_missing_dlsym_fallback", "R05", 3, 'dlsym(RTLD_DEFAULT, "herd_imma_gdn_mixed2_conv_gates_rN")', "nullptr"),
            # Extra full-row adversarial mutants (M29..M32)
            ("M29_swap_drops_row2_qb2", "R03", 1, "sx[2 * 128 + t] = q_b2;", "/* forgot row 2 q_b2 */"),
            ("M30_shfl_drops_ba_acc2", "R03", 1, "ba_acc2 += __shfl_xor_sync(0xffffffffu, ba_acc2, 1); ba_acc2 += __shfl_xor_sync(0xffffffffu, ba_acc2, 2);", "/* forgot ba_acc2 reduce */"),
            ("M31_zgate_drops_row2_v2", "R04", 1, "qkv_gate_out[size_t(2) * size_t(wqkv_n_out) + size_t(mr)] = v2;", "/* forgot z-gate row 2 */"),
            ("M32_beta_drops_row2_val2", "R04", 1, "beta_out[size_t(2) * size_t(v_heads) + size_t(b64)] = 1.0f / (1.0f + expf(-val2));", "/* forgot beta row 2 */"),
        ]

        self.assertEqual(len(mutants), 32)
        for mid, expected_prefix, fidx, old_s, new_s in mutants:
            with self.subTest(mutant=mid):
                srcs = [GOLDEN_HPP_A, GOLDEN_HIP_A, GOLDEN_SEAMS_A, GOLDEN_QWEN4_A]
                self.assertIn(old_s, srcs[fidx], f"Mutant {mid} anchor missing in golden")
                srcs[fidx] = srcs[fidx].replace(old_s, new_s, 1)
                res = audit_wave_m10d(*srcs)
                matching_rule_errs = [
                    e for k, v in res.items() if k.startswith(expected_prefix) for e in v
                ]
                self.assertTrue(
                    len(matching_rule_errs) > 0,
                    f"Mutant {mid} SURVIVED {expected_prefix}! Full audit: {res}",
                )

    def test_06_live_repo_contract_audit(self) -> None:
        """R06 Live Audit: Verify real working-tree files against ordered contract R01..R05."""
        res = audit_wave_m10d(
            REPACK_HPP.read_text(encoding="utf-8"),
            REPACK_HIP.read_text(encoding="utf-8"),
            SEAMS_CPP.read_text(encoding="utf-8"),
            SEAMS_QWEN4_CPP.read_text(encoding="utf-8"),
        )
        all_errs = [e for v in res.values() for e in v]
        if all_errs:
            summary = "\n  - ".join(all_errs)
            self.fail(
                f"Wave M10-D live repo contract audit RED ({len(all_errs)} violation(s) across "
                f"{sum(1 for v in res.values() if v)}/{len(res)} rules):\n  - {summary}"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
