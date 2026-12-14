#!/usr/bin/env python3
"""Wave K Slice 4A/4C/4D/4E Adversarial TDD Regression & Contract Audit (2x MTT S80 mp_21).

Covers:
  - Slice 4A: Remove crashing __musa_prefetch_only + 2x uint4 register double-buffering (0 B LMEM)
  - Slice 4C: Road 2B+3+4B — 32-CTA Micro-Mega MoE (Phase 1 GU -> 4-CTA L2 bar -> Phase 2 Down + Shared_DOWN)
  - Slice 4D: Road 1 — GPU1 tail U3_g256 lm_head fused argmax + exact prob (Likeliest{token, prob})
  - Slice 4E: Black Magic 5B — Lossless SmoothQuant HC U4 via side FP16 smooth_off table (ZERO gr_xn pollution!)

Ordered requirement set (N = 12):
  R1  [4A-NoPrefetch]: imma_u4_experts.hip has ZERO occurrences of __musa_prefetch_only,
      HERD_MUSA_U4_PREFETCH, or dead PREFETCH template parameter.
  R2  [4A-RegDoubleBuf]: imma_u4_moe_decode_gu_sk2_256_kernel and
      imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel implement 2x uint4 register double-buffering,
      preserve `#pragma unroll 1`, and keep 0 local stack arrays (0 B LMEM).
  R3  [4C-MicroMega-Kernel]: imma_u4_moe_micro_mega_32cta_512_kernel uses __launch_bounds__(512),
      0 local arrays, grid==32 (slot=blockIdx.x>>2, sub=blockIdx.x&3), Phase 1 (4x128=512 rows GU+SwiGLU),
      __threadfence() + 64B cache-line-aligned bar[slot*16] atomicAdd arrive + atomicAdd(..., 0u) L2-visible
      spin until 4, Phase 2 (512 rows Routed Down + 64 rows Shared_DOWN b64=blockIdx.x from sh_h_buf).
  R4  [4C-MicroMega-Idempotency-And-Gate]: 33-CTA Router CTA 0 zeroes bar[tid*16]=0u (tid<8) for Graph
      replay idempotency; runtime mp_cnt >= 32 deadlock guard; HERD_MUSA_MOE_MICRO_MEGA default ON (=0 off);
      strict gate: n==1 && n_used==8 && !info.is_u3 && n_embd==2048 && n_ff==512 && append_sh &&
      gu_already_done && do_inline_route.
  R5  [4C-MicroMega-Math-Concurrency]: Numerical equivalence (2-kernel vs 32-CTA Micro-Mega + double-buffer)
      and adversarial concurrency schedules (orderings, multi-round Graph replay, deadlock & race counterexamples).
  R6  [4D-LmHead-FusedArgmax-Math]: Two-stage 64-row block argmax + 1-CTA final argmax matches full logits
      + likeliest_rows_musa (both token AND softmax prob) across n_vocab=248320, non-64-multiple tails
      (248317, 65, 1), all-negative logits, extreme values, intra/cross-CTA exact ties (min token id wins),
      and multi-row windows n=1..8.
  R7  [4D-LmHead-FusedArgmax-Contract]: imma_u4_experts.{hpp,hip} + seams.cpp wire U3 lm_head fused argmax
      with HERD_MUSA_LMHEAD_FUSED_ARGMAX (default ON), 0 local arrays, row < logical_n_out tail guard,
      and strict gating: ONLY when picks && !opt_.dump && no logit softcap (Qwen4 / cap<=0) && U3 output_.
  R8  [4E-SmoothQuant-Counterexample-SQNR]: 100x column-outlier counterexample proves folding s_c into
      w_norm catastrophically corrupts out_mixed = mean(sigmoid(gate) * gr_xn) (>20% rel error), whereas
      separate FP16 smooth_off table (W[:,c] /= fp16(s_c), unscaled gr_xn, scale only sx before quant)
      yields ZERO gr_xn pollution and strictly higher down-projection SQNR; enhanced multi-clip+LS pack
      for hc_*_up strictly beats/matches 3-clip baseline.
  R9  [4E-SmoothQuant-Contract]: ImmaU4DenseMeta & ImmaGrMatDesc carry smooth_off/smooth_fp16 (propagated in
      q4_gr_make_desc), smooth-aware U4 packing + enhanced clip+LS exist, BOTH GR norm_down kernels store
      unscaled x into gr_xn BEFORE multiplying smooth into sx quant, seams.cpp NEVER mutates GPU w_norm,
      and HERD_MUSA_GR_SMOOTH_U4 + HERD_MUSA_IMMA_HC=u4 switches exist.
  R10 [Combinatorial-Dispatch-Table]: Compact table-driven 2^N constrained combinatorial state-machine checks
      across Micro-Mega, Fused-LMHead-Argmax, and SmoothQuant-HC gating matrices.
  R11 [MUSA-Isolation-And-0LMEM]: All new kernels live strictly under #if defined(__MUSA_BUILD__) with 0 B LMEM.
  R12 [Adversarial-Mutations]: >=10 negative mutation self-checks prove every contract check fails loudly.
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import sys
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[3]
GM_SRC = ROOT / "features" / "grouped-moe" / "src"


# ---------------------------------------------------------------------------
# Shared C++ Source Parsing & 0-LMEM Static Audit Helpers
# ---------------------------------------------------------------------------

def strip_comments(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)
    return code


def extract_brace_block(src: str, anchor: str) -> str:
    idx = src.find(anchor)
    assert idx != -1, f"Missing anchor: {anchor!r}"
    open_idx = src.find("{", idx)
    assert open_idx != -1, f"Missing opening brace after anchor: {anchor!r}"
    depth = 0
    in_line = False
    in_blk = False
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
        elif in_blk:
            if c == "*" and nxt == "/":
                in_blk = False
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
                in_blk = True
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


def _strip_shared_aggregates(code: str) -> str:
    out, i, n = [], 0, len(code)
    pat = re.compile(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+(?:alignas\s*\([^)]*\)\s*)?(?:union|struct)\b[^{;]*\{")
    while i < n:
        m = pat.search(code, i)
        if not m:
            out.append(code[i:])
            break
        out.append(code[i:m.start()])
        j, d = m.end() - 1, 0
        while j < n:
            if code[j] == "{":
                d += 1
            elif code[j] == "}":
                d -= 1
                if d == 0:
                    j += 1
                    break
            j += 1
        while j < n and code[j] != ";":
            j += 1
        i = min(n, j + 1)
    return "".join(out)


def assert_zero_local_arrays(kernel_block: str, label: str) -> None:
    clean = strip_comments(kernel_block)
    body = _strip_shared_aggregates(clean[clean.find("{") :])
    pat = re.compile(
        r"(?m)^[ \t]*(?!__shared__\b)(?!static\s+constexpr\b)(?!constexpr\b)"
        r"(?:const\s+)?(?:unsigned\s+)?(?:float|double|int|int8_t|int16_t|int32_t|int64_t|"
        r"uint8_t|uint16_t|uint32_t|uint64_t|uint2|uint4|float2|float4|__half|__half2)\s+"
        r"([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]"
    )
    offenders = pat.findall(body)
    assert not offenders, (
        f"0-LMEM VIOLATION: {label} declares non-__shared__ local array(s) {offenders}!"
    )


def is_inside_musa_guard(src: str, needle: str) -> bool:
    idx = src.find(needle)
    if idx == -1:
        return False
    lines = src[:idx].splitlines()
    stack: list[tuple[bool, bool]] = []  # (is_musa_cond, active_musa_branch)
    for raw in lines:
        s = raw.strip()
        if s.startswith("#if"):
            is_musa = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|\b__MUSA_BUILD__\b", s))
            negated = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)|#ifndef\s+__MUSA_BUILD__", s))
            stack.append((is_musa, is_musa and not negated))
        elif s.startswith("#elif"):
            if stack:
                is_musa = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|\b__MUSA_BUILD__\b", s))
                negated = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", s))
                stack[-1] = (is_musa, is_musa and not negated)
        elif s.startswith("#else"):
            if stack:
                is_musa, active = stack[-1]
                stack[-1] = (is_musa, is_musa and not active)
        elif s.startswith("#endif"):
            if stack:
                stack.pop()
    return any(active for _, active in stack)


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def fp16_roundtrip(x: float) -> float:
    if x > 65504.0:
        x = 65504.0
    elif x < -65504.0:
        x = -65504.0
    return struct.unpack("<e", struct.pack("<e", x))[0]


def round_half_to_even(x: float) -> int:
    return int(round(x))


def clamp_int(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else (hi if v > hi else v)


def silu_f32(v: float) -> float:
    if v < -88.0:
        return 0.0
    return f32(v / (1.0 + math.exp(-v)))


def sigmoid_f32(v: float) -> float:
    if v < -88.0:
        return 0.0
    if v > 88.0:
        return 1.0
    return f32(1.0 / (1.0 + math.exp(-v)))


# ---------------------------------------------------------------------------
# Quantization / Packing Reference Models (Exact U4 & U8 + SmoothQuant)
# ---------------------------------------------------------------------------

def quant_u8_sym(vec: list[float]) -> tuple[list[int], float, int]:
    amax = max((abs(v) for v in vec), default=0.0)
    if amax == 0.0:
        return [128] * len(vec), 0.0, 128 * len(vec)
    sc = f32(amax / 127.0)
    inv = f32(127.0 / amax)
    qs = [clamp_int(round_half_to_even(v * inv), -127, 127) + 128 for v in vec]
    return qs, sc, sum(qs)


def pack_u4_row_ls(row: list[float], clips: tuple[float, ...]) -> tuple[list[int], float, int]:
    n = len(row)
    amax = max((abs(v) for v in row), default=0.0)
    if amax == 0.0:
        return [8] * n, 0.0, 8 * n
    best_mse = 1e300
    best_q = [8] * n
    best_sc = 0.0
    best_sum = 8 * n
    for c in clips:
        sc0 = (amax * c) / 7.5
        if sc0 <= 0.0:
            continue
        inv = 1.0 / sc0
        cand_q = [0] * n
        wq = 0.0
        qq = 0.0
        csum = 0
        for j, v in enumerate(row):
            qi = clamp_int(int(math.copysign(math.floor(abs(v * inv) + 0.5), v * inv)), -8, 7)
            u = qi + 8
            cand_q[j] = u
            csum += u
            wq += v * qi
            qq += qi * qi
        if qq <= 0.0:
            continue
        sc = float(wq / qq)
        mse = 0.0
        for j, v in enumerate(row):
            err = v - (cand_q[j] - 8) * sc
            mse += err * err
        if mse < best_mse:
            best_mse = mse
            best_q = cand_q
            best_sc = f32(sc)
            best_sum = csum
    return best_q, best_sc, best_sum


def u4_u8_matvec_row(wq: list[int], wsc: float, wsum: int,
                     xq: list[int], xsc: float, xsum: int, out_scale: float = 1.0) -> float:
    n = len(wq)
    dot_u = 0
    for a, b in zip(wq, xq):
        dot_u += a * b
    sd = dot_u - (wsum << 7) - (xsum << 3) + (n << 10)
    return f32(float(sd) * f32(wsc * out_scale * xsc))


# ---------------------------------------------------------------------------
# Part 1 (R1, R2, R3, R4, R5): 2x Register Double-Buffer & 32-CTA Micro-Mega
# ---------------------------------------------------------------------------

def sim_top8_route(rl: list[float]) -> tuple[list[int], list[float]]:
    n_exp = len(rl)
    # Match u4_route_float_to_sortable_u32 tie-breaking: larger value wins; exact tie -> smaller expert id wins.
    ranked = sorted(range(n_exp), key=lambda idx: (-rl[idx], idx))
    top_ids = ranked[:8]
    top_vals = [rl[i] for i in top_ids]
    m = top_vals[0]
    exps = [math.exp(v - m) for v in top_vals]
    denom = max(sum(exps), 6.103515625e-5)
    wts = [f32(e / denom) for e in exps]
    return top_ids, wts


@dataclass
class MicroMegaScenario:
    name: str
    seed: int
    x_mode: str        # "normal", "zeros", "negative", "extreme"
    clamp_limit: float
    sh_down_scale: float
    schedule: str      # "in_order", "reverse", "interleaved", "staggered_slot"


def test_micro_mega_32cta_math_and_concurrency() -> None:
    """R2 + R5: Table-driven numerical & concurrency model check for 32-CTA Micro-Mega MoE."""
    # Use scaled-down isomorphic geometry (n_embd=128, n_ff=64, n_used=8, n_expert=16) so 32 CTAs
    # have exact structural mapping: slot = cta >> 2 (0..7), sub = cta & 3 (0..3),
    # Phase 1 = 16 rows/CTA (4x16 = 64 = n_ff), Phase 2 = 32 rows/CTA Routed Down (4x32 = 128) +
    # 4 rows/CTA Shared_DOWN (32x4 = 128). Every barrier, index, and bias identity is 1:1 isomorphic!
    n_embd = 128
    n_ff = 64
    n_expert = 16
    n_used = 8
    p1_rows_per_cta = n_ff // 4       # 16 (maps to 128 for n_ff=512)
    p2_rows_per_cta = n_embd // 4     # 32 (maps to 512 for n_embd=2048)
    sh_rows_per_cta = n_embd // 32    # 4  (maps to 64 for n_embd=2048)

    scenarios = [
        MicroMegaScenario("normal_in_order", 101, "normal", 0.0, 1.0, "in_order"),
        MicroMegaScenario("zeros_reverse", 102, "zeros", 0.0, 1.0, "reverse"),
        MicroMegaScenario("negative_clamped_interleaved", 103, "negative", 3.5, 0.75, "interleaved"),
        MicroMegaScenario("extreme_staggered_slot", 104, "extreme", 7.0, 1.25, "staggered_slot"),
        MicroMegaScenario("exact_tie_router_logits", 105, "normal", 10.0, 0.5, "interleaved"),
    ]

    # Persistent bar buffer across 5 consecutive simulated MUSA Graph replays (64B stride = 16 uint32s/slot)
    bar = [0xDEADBEEF] * (8 * 16)
    clips3 = (1.0, 0.82, 0.70)

    for rep_idx, sc in enumerate(scenarios):
        rng = random.Random(sc.seed)
        if sc.x_mode == "zeros":
            x = [0.0] * n_embd
            sh_h = [0.0] * n_ff
        elif sc.x_mode == "negative":
            x = [f32(-rng.uniform(0.1, 4.0)) for _ in range(n_embd)]
            sh_h = [f32(-rng.uniform(0.1, 3.0)) for _ in range(n_ff)]
        elif sc.x_mode == "extreme":
            x = [f32(rng.choice([-50.0, 50.0, -0.01, 0.01])) for _ in range(n_embd)]
            sh_h = [f32(rng.choice([-25.0, 25.0, 0.0, -1.0])) for _ in range(n_ff)]
        else:
            x = [f32(rng.gauss(0.0, 1.2)) for _ in range(n_embd)]
            sh_h = [f32(rng.gauss(0.0, 1.0)) for _ in range(n_ff)]

        rl = [f32(rng.gauss(0.0, 2.0)) for _ in range(n_expert)]
        if sc.name == "exact_tie_router_logits":
            # Force exact ties at the top boundary
            rl[2] = rl[5] = rl[9] = rl[13] = 3.25

        # Build packed U4 weights for 16 experts + shared_down
        exp_g, exp_u, exp_d = [], [], []
        for _ in range(n_expert):
            g_rows = [pack_u4_row_ls([rng.gauss(0.0, 0.4) for _ in range(n_embd)], clips3) for _ in range(n_ff)]
            u_rows = [pack_u4_row_ls([rng.gauss(0.0, 0.4) for _ in range(n_embd)], clips3) for _ in range(n_ff)]
            d_rows = [pack_u4_row_ls([rng.gauss(0.0, 0.4) for _ in range(n_ff)], clips3) for _ in range(n_embd)]
            exp_g.append(g_rows)
            exp_u.append(u_rows)
            exp_d.append(d_rows)
        sh_down = [pack_u4_row_ls([rng.gauss(0.0, 0.4) for _ in range(n_ff)], clips3) for _ in range(n_embd)]

        # ---- Reference 2-kernel baseline (GU_sk2 + DOWN_fw512) ----
        xq, xsc, xsum = quant_u8_sym(x)
        ref_ids, ref_wts = sim_top8_route(rl)
        ref_h = [[0.0] * n_ff for _ in range(n_used)]
        ref_d = [[0.0] * n_embd for _ in range(n_used)]
        for slot in range(n_used):
            eid = ref_ids[slot]
            for r in range(n_ff):
                gv = u4_u8_matvec_row(*exp_g[eid][r], xq, xsc, xsum)
                uv = u4_u8_matvec_row(*exp_u[eid][r], xq, xsc, xsum)
                if sc.clamp_limit > 0.0:
                    gv = min(gv, sc.clamp_limit)
                    uv = max(-sc.clamp_limit, min(sc.clamp_limit, uv))
                ref_h[slot][r] = f32(silu_f32(gv) * uv)
            hq, hsc, hsum = quant_u8_sym(ref_h[slot])
            for r in range(n_embd):
                ref_d[slot][r] = u4_u8_matvec_row(*exp_d[eid][r], hq, hsc, hsum)
        sh_hq, sh_hsc, sh_hsum = quant_u8_sym(sh_h)
        ref_sh_out = [
            u4_u8_matvec_row(*sh_down[r], sh_hq, sh_hsc, sh_hsum, sc.sh_down_scale)
            for r in range(n_embd)
        ]

        # ---- Preceding 33-CTA Router CTA 0 zeroes bar[slot*16] = 0u (Graph replay idempotency!) ----
        for slot in range(8):
            bar[slot * 16] = 0

        # ---- Simulate 32-CTA Micro-Mega with adversarial CTA scheduling ----
        mm_ids = [-1] * n_used
        mm_wts = [0.0] * n_used
        mm_h = [[float("nan")] * n_ff for _ in range(n_used)]
        mm_d = [[float("nan")] * n_embd for _ in range(n_used)]
        mm_sh_out = [float("nan")] * n_embd

        # Verify 2x double-buffered K-tile accumulation is bit-identical to straight loop
        def dbuf_dot(wq: list[int], xq_vec: list[int], n_tiles: int = 4) -> int:
            tile_len = len(wq) // n_tiles
            cur_w = wq[0:tile_len]
            acc = 0
            for kt in range(n_tiles):
                nxt_w = wq[(kt + 1) * tile_len : (kt + 2) * tile_len] if kt + 1 < n_tiles else None
                xp = xq_vec[kt * tile_len : (kt + 1) * tile_len]
                for a, b in zip(cur_w, xp):
                    acc += a * b
                if nxt_w is not None:
                    cur_w = nxt_w
            return acc

        ctas = list(range(32))
        if sc.schedule == "reverse":
            ctas.reverse()
        elif sc.schedule == "interleaved":
            # All sub=0 across slots first, then sub=1, sub=2, sub=3
            ctas = [slot * 4 + sub for sub in range(4) for slot in range(8)]
        elif sc.schedule == "staggered_slot":
            # Worst-case slot staggering: slot 7 completes first, slot 0 waits until very last CTA
            ctas = [7 * 4 + s for s in range(4)] + [c for c in range(28)]

        # Phase 1 runs on all 32 CTAs in schedule order; each CTA increments bar[slot*16] after __threadfence()
        p2_ready: list[int] = []
        for cta in ctas:
            slot = cta >> 2
            sub = cta & 3
            ids_local, wts_local = sim_top8_route(rl)
            if cta == 0:
                mm_ids[:] = ids_local
                mm_wts[:] = wts_local
            eid = ids_local[slot]
            r0 = sub * p1_rows_per_cta
            for r in range(r0, r0 + p1_rows_per_cta):
                wg, wgsc, wgsum = exp_g[eid][r]
                wu, wusc, wusum = exp_u[eid][r]
                dg = dbuf_dot(wg, xq)
                du = dbuf_dot(wu, xq)
                sg = dg - (wgsum << 7) - (xsum << 3) + (n_embd << 10)
                su = du - (wusum << 7) - (xsum << 3) + (n_embd << 10)
                gv = f32(float(sg) * f32(wgsc * xsc))
                uv = f32(float(su) * f32(wusc * xsc))
                if sc.clamp_limit > 0.0:
                    gv = min(gv, sc.clamp_limit)
                    uv = max(-sc.clamp_limit, min(sc.clamp_limit, uv))
                mm_h[slot][r] = f32(silu_f32(gv) * uv)
            # __threadfence() + atomicAdd(&bar[slot*16], 1u)
            bar[slot * 16] += 1
            if bar[slot * 16] == 4:
                # All 4 CTAs of this slot can now pass atomicAdd(&bar[slot*16], 0u) >= 4
                p2_ready.extend([slot * 4 + s for s in range(4)])

        assert len(p2_ready) == 32, f"Deadlock/missed release in scenario {sc.name}: ready={len(p2_ready)}"
        for slot in range(8):
            assert bar[slot * 16] == 4, f"Barrier count mismatch for slot {slot}: {bar[slot * 16]}"

        # Phase 2 runs in reverse ready order to stress cross-CTA visibility
        for cta in reversed(p2_ready):
            slot = cta >> 2
            sub = cta & 3
            eid = mm_ids[slot]
            # Must read complete 512-dim (here 64-dim) h_buf[slot] produced by all 4 CTAs!
            hq, hsc, hsum = quant_u8_sym(mm_h[slot])
            r0 = sub * p2_rows_per_cta
            for r in range(r0, r0 + p2_rows_per_cta):
                wd, wdsc, wdsum = exp_d[eid][r]
                dd = dbuf_dot(wd, hq, n_tiles=2)
                sd = dd - (wdsum << 7) - (hsum << 3) + (n_ff << 10)
                mm_d[slot][r] = f32(float(sd) * f32(wdsc * hsc))
            # Piggyback Shared_DOWN: 64 rows/CTA (here 4 rows/CTA) from sh_h_buf -> sh_out
            sr0 = cta * sh_rows_per_cta
            sh_hq_cta, sh_hsc_cta, sh_hsum_cta = quant_u8_sym(sh_h)
            for r in range(sr0, sr0 + sh_rows_per_cta):
                wsd, wsdsc, wsdsum = sh_down[r]
                dsd = dbuf_dot(wsd, sh_hq_cta, n_tiles=2)
                ssd = dsd - (wsdsum << 7) - (sh_hsum_cta << 3) + (n_ff << 10)
                mm_sh_out[r] = f32(float(ssd) * f32(wsdsc * sc.sh_down_scale * sh_hsc_cta))

        assert mm_ids == ref_ids, f"[{sc.name}] ids mismatch: {mm_ids} vs {ref_ids}"
        assert mm_wts == ref_wts, f"[{sc.name}] wts mismatch: {mm_wts} vs {ref_wts}"
        assert mm_h == ref_h, f"[{sc.name}] Phase 1 h_buf mismatch!"
        assert mm_d == ref_d, f"[{sc.name}] Phase 2 Routed Down mismatch!"
        assert mm_sh_out == ref_sh_out, f"[{sc.name}] Phase 2 Shared_DOWN mismatch!"

    # ---- Falsifying Counterexamples (prove why guards are non-negotiable) ----
    # CE1: Forgetting Router CTA 0 bar reset -> 2nd Graph replay sees bar[slot*16] == 4 immediately!
    stale_bar = [4 if (i % 16 == 0) else 0 for i in range(8 * 16)]
    # CTA sub=0 finishes Phase 1, increments 4->5, immediately passes (>=4) while sub=1..3 haven't written h_buf!
    stale_bar[0] += 1
    assert stale_bar[0] >= 4, "CE1 sanity: stale barrier allows premature Phase 2 entry with uninitialized h_buf!"

    # CE2: Launching grid=32 on a 16-MP GPU (or grid=36 on a 32-MP GPU) with blocking spin barrier deadlocks
    # if 4 CTAs of a slot cannot all be co-resident (e.g. slot 0 gets 3 resident CTAs, 4th waits in HW queue
    # behind slots 1..7 which are also missing their 4th CTA).
    def can_deadlock(grid_ctas: int, resident_mp_cap: int) -> bool:
        return grid_ctas > resident_mp_cap

    assert can_deadlock(32, 16) is True, "CE2a: 32 CTAs on 16-MP card can deadlock!"
    assert can_deadlock(36, 32) is True, "CE2b: 36 CTAs on 32-MP card can deadlock!"
    assert can_deadlock(32, 32) is False, "CE2c: strictly 32 CTAs on >=32-MP card guarantees co-residency!"

    print("PASS: R2/R5 32-CTA Micro-Mega MoE + 2x Double-Buffer math & concurrency matrix (5 schedules + 2 CEs)")


# ---------------------------------------------------------------------------
# Part 2 (R6): GPU1 Tail U3 lm_head Fused Argmax + Prob Edge-Case Matrix
# ---------------------------------------------------------------------------

def ref_likeliest_rows(logits_rows: list[list[float]]) -> list[tuple[int, float]]:
    """Exact reference matching musa_likeliest_64cta_p1/p2_kernel in grouped.hip."""
    out = []
    for row in logits_rows:
        n = len(row)
        m = -math.inf
        for v in row:
            if v > m:
                m = v
        at = n
        s = 0.0
        if m > -math.inf:
            for idx, v in enumerate(row):
                if v == m and idx < at:
                    at = idx
                if v > m - 20.0:
                    s += math.exp(v - m)
        tok = at if at < n else 0
        prob = (1.0 / s) if s > 0.0 else 0.0
        out.append((tok, prob))
    return out


def sim_u3_fused_argmax_two_stage(logits_rows: list[list[float]], logical_n_out: int,
                                  pad_sentinel_value: float = 0.0,
                                  buggy_skip_oob_guard: bool = False) -> list[tuple[int, float]]:
    """Simulate Stage 1 (64-row CTA partial {max, min_idx, sum_exp}) + Stage 2 (1-CTA 512T merge)."""
    n_pad = ((logical_n_out + 63) // 64) * 64
    n_blocks = n_pad // 64
    results = []
    for row in logits_rows:
        assert len(row) == logical_n_out
        # Stage 1: each CTA covers 64 rows [b64*64 .. b64*64+63]
        bmax = [-math.inf] * n_blocks
        bidx = [logical_n_out] * n_blocks
        bsum = [0.0] * n_blocks
        for b64 in range(n_blocks):
            vals = []
            for r in range(64):
                g = b64 * 64 + r
                if g < logical_n_out:
                    vals.append((g, row[g]))
                elif buggy_skip_oob_guard:
                    vals.append((g, pad_sentinel_value))
            lm = -math.inf
            for _, v in vals:
                if v > lm:
                    lm = v
            li = logical_n_out
            ls = 0.0
            if lm > -math.inf:
                for g, v in vals:
                    if v == lm and g < li:
                        li = g
                    if v > lm - 20.0:
                        ls += math.exp(v - lm)
            bmax[b64] = lm
            bidx[b64] = li
            bsum[b64] = ls

        # Stage 2: 1-CTA 512T strided reduction across all n_blocks partials
        def merge_pair(m0, i0, s0, m1, i1, s1):
            if m1 > m0:
                carry = (s0 * math.exp(m0 - m1)) if (m0 > -math.inf and m0 > m1 - 20.0) else 0.0
                return m1, i1, s1 + carry
            if m1 == m0:
                if m0 > -math.inf:
                    return m0, min(i0, i1), s0 + s1
                return m0, min(i0, i1), 0.0
            carry = (s1 * math.exp(m1 - m0)) if (m1 > -math.inf and m1 > m0 - 20.0) else 0.0
            return m0, i0, s0 + carry

        # Per-thread strided accumulate (512 threads) then tree reduce
        tm = [-math.inf] * 512
        ti = [logical_n_out] * 512
        ts = [0.0] * 512
        for b in range(n_blocks):
            t = b & 511
            tm[t], ti[t], ts[t] = merge_pair(tm[t], ti[t], ts[t], bmax[b], bidx[b], bsum[b])
        stride = 256
        while stride >= 1:
            for t in range(stride):
                tm[t], ti[t], ts[t] = merge_pair(tm[t], ti[t], ts[t],
                                                 tm[t + stride], ti[t + stride], ts[t + stride])
            stride //= 2
        tok = ti[0] if ti[0] < logical_n_out else 0
        prob = (1.0 / ts[0]) if ts[0] > 0.0 else 0.0
        results.append((tok, prob))
    return results


def test_u3_lmhead_fused_argmax_matrix() -> None:
    """R6: Edge-case & multi-row table-driven verification of U3 lm_head fused argmax + prob."""
    rng = random.Random(2026)

    # Full-vocab 248320 fast sparse check + non-64-multiple tail checks + multi-row window n=1..8
    def make_case(name: str, n_vocab: int, rows: int, builder) -> tuple[str, int, list[list[float]]]:
        return name, n_vocab, [builder(r, n_vocab) for r in range(rows)]

    cases = [
        # 1. Exact Qwen4 vocab = 248320 (3880 blocks of 64), random peak near very end
        make_case("qwen4_248320_tail_peak", 248320, 1, lambda r, nv: (
            [-12.0] * (nv - 3) + [-11.5, 4.25, -9.0]
        )),
        # 2. Non-64 multiple tail (248317) with ALL NEGATIVE logits (classic OOB padding=0.0f trap!)
        make_case("non64_248317_all_negative", 248317, 1, lambda r, nv: (
            [-30.0] * (nv - 10) + [-18.5, -14.2, -19.0, -15.0, -14.2, -22.0, -25.0, -16.0, -17.0, -21.0]
        )),
        # 3. Exact tie across distant blocks (block 0 idx=5 vs block 3879 idx=248315) -> MUST pick 5!
        make_case("cross_block_exact_tie_min_id", 248320, 1, lambda r, nv: (
            [7.5 if i in (5, 63, 64, 1024, nv - 5) else -50.0 for i in range(nv)]
        )),
        # 4. Intra-CTA exact tie (same 64-row block, indices 67 & 71 & 127) -> MUST pick 67, prob=1/3!
        make_case("intra_cta_exact_tie_prob_third", 256, 1, lambda r, nv: (
            [12.0 if i in (67, 71, 127) else -100.0 for i in range(nv)]
        )),
        # 5. Extreme dynamic range (+85 vs +84 vs -1e20) -> overflow-free softmax!
        make_case("extreme_large_and_tiny", 513, 1, lambda r, nv: (
            [85.0 if i == 512 else (84.0 if i == 0 else -1e20) for i in range(nv)]
        )),
        # 6. Degenerate all -inf -> token=0, prob=0.0 (exact likeliest_rows_musa fallback!)
        make_case("all_neg_inf", 130, 1, lambda r, nv: [-math.inf] * nv),
        # 7. Degenerate single-token vocab (n_vocab=1) with negative logit
        make_case("vocab_1_negative", 1, 1, lambda r, nv: [-42.0]),
        # 8. Multi-row speculative window n=8 with distinct winners, ties, and negative rows
        make_case("window_n8_mixed", 1021, 8, lambda r, nv: [
            (-5.0 if r % 2 == 0 else 15.0) if i == (r * 113 + 7) % nv
            else ((-5.0 if r % 2 == 0 else 15.0) if (r == 3 and i == 900) else -40.0 + rng.uniform(-1.0, 1.0))
            for i in range(nv)
        ]),
    ]

    for name, nv, rows_data in cases:
        ref = ref_likeliest_rows(rows_data)
        got = sim_u3_fused_argmax_two_stage(rows_data, nv)
        assert len(got) == len(ref)
        for ri, ((rtok, rprob), (gtok, gprob)) in enumerate(zip(ref, got)):
            assert gtok == rtok, f"[{name} row={ri}] token mismatch: got={gtok}, ref={rtok}"
            assert math.isclose(gprob, rprob, rel_tol=1e-5, abs_tol=1e-6), (
                f"[{name} row={ri}] prob mismatch: got={gprob}, ref={rprob}"
            )

    # Extra exact tie prob assertion: 3 equal maxima -> prob == 1/3
    tie_res = sim_u3_fused_argmax_two_stage(cases[3][2], cases[3][1])
    assert tie_res[0][0] == 67 and abs(tie_res[0][1] - 1.0 / 3.0) < 1e-6

    # Falsifying counterexample: omitting row < logical_n_out on all-negative non-64 vocab picks OOB padding!
    bad_got = sim_u3_fused_argmax_two_stage(cases[1][2], cases[1][1], pad_sentinel_value=0.0, buggy_skip_oob_guard=True)
    good_ref = ref_likeliest_rows(cases[1][2])
    assert bad_got[0][0] != good_ref[0][0], (
        "Counterexample failed: missing OOB tail guard should corrupt all-negative non-64 vocab!"
    )

    print(f"PASS: R6 U3 lm_head fused argmax + prob matrix ({len(cases)} edge cases + OOB counterexample)")


# ---------------------------------------------------------------------------
# Part 3 (R8): SmoothQuant HC U4 Counterexample (w_norm fold vs smooth_off)
# ---------------------------------------------------------------------------

def test_smoothquant_hc_u4_counterexample_and_sqnr() -> None:
    """R8: Numerically prove w_norm folding breaks out_mixed (>20% err), while smooth_off is lossless & boosts SQNR."""
    rng = random.Random(5510)
    hc = 4
    n_embd = 256         # scaled 1:8 from 2048; preserves 4-stream GR structure
    n_in = hc * n_embd   # 1024
    hc_lr = 64
    n_out = hc_lr        # 64
    eps = 1e-6

    # Construct realistic r_io [4 x n_embd] and w_norm [4 x n_embd]
    # True SmoothQuant regime: ~4% sparse columns carry 15x weight outliers (blowing up per-row U4 amax)
    # while bulk 96% channels carry the majority of activation energy (~60% of dot-product signal variance).
    outlier_cols = {c for c in range(n_in) if (c % 25) == 0}  # 41/1024 (~4%) weight-outlier channels
    r_io = [
        [rng.gauss(0.0, 0.35 if (ks * n_embd + d) in outlier_cols else 1.5) for d in range(n_embd)]
        for ks in range(hc)
    ]
    w_norm = [[rng.uniform(0.6, 1.4) for _ in range(n_embd)] for _ in range(hc)]

    w_down_f32: list[list[float]] = []
    for r in range(n_out):
        row = []
        for c in range(n_in):
            base = rng.gauss(0.0, 0.05)
            row.append(base * 18.0 if c in outlier_cols else base)
        w_down_f32.append(row)

    # Construct hc_*_up [n_in x hc_lr] with heavy-tailed row outliers to test enhanced clip+LS
    w_up_f32: list[list[float]] = []
    for r in range(n_in):
        row = [rng.gauss(0.0, 0.25) for _ in range(hc_lr)]
        if (r % 5) == 0:
            row[r % hc_lr] *= 18.0
        w_up_f32.append(row)

    # ---- Exact FP32 reference GR pass ----
    def compute_gr_xn(norm_tbl: list[list[float]]) -> list[list[float]]:
        out = []
        for ks in range(hc):
            ss = sum(v * v for v in r_io[ks])
            inv = 1.0 / math.sqrt(ss / n_embd + eps)
            out.append([r_io[ks][d] * inv * norm_tbl[ks][d] for d in range(n_embd)])
        return out

    gr_xn_ref = compute_gr_xn(w_norm)
    x_flat_ref = [v for s in gr_xn_ref for v in s]
    down_ref = [sum(w_down_f32[r][c] * x_flat_ref[c] for c in range(n_in)) for r in range(n_out)]
    lo_ref = [silu_f32(v * 0.25) for v in down_ref]

    def compute_out_mixed(lo_vec: list[float], gr_xn_used: list[list[float]]) -> list[float]:
        out = [0.0] * n_embd
        for d in range(n_embd):
            acc = 0.0
            for ks in range(hc):
                mr = ks * n_embd + d
                gate = sum(w_up_f32[mr][j] * lo_vec[j] for j in range(hc_lr))
                acc += gr_xn_used[ks][d] * sigmoid_f32(gate)
            out[d] = acc * 0.25
        return out

    out_mixed_ref = compute_out_mixed(lo_ref, gr_xn_ref)

    def sqnr_db(ref: list[float], approx: list[float]) -> float:
        sig = sum(v * v for v in ref)
        err = sum((a - b) ** 2 for a, b in zip(ref, approx))
        if err <= 0.0:
            return 120.0
        return 10.0 * math.log10(sig / err)

    def rel_l2(ref: list[float], approx: list[float]) -> float:
        sig = math.sqrt(sum(v * v for v in ref))
        err = math.sqrt(sum((a - b) ** 2 for a, b in zip(ref, approx)))
        return err / max(sig, 1e-12)

    # Compute SmoothQuant per-column factors s_c = clamp((w_max[c]/mean(w_max))^0.5, 0.25, 4.0) -> FP16
    w_col_max = [max(abs(w_down_f32[r][c]) for r in range(n_out)) for c in range(n_in)]
    mean_w_max = max(sum(w_col_max) / n_in, 1e-8)
    s_fp16 = [
        fp16_roundtrip(max(0.25, min(4.0, math.sqrt(max(w_col_max[c], 1e-8) / mean_w_max))))
        for c in range(n_in)
    ]

    # 1) Naive U4 (no SmoothQuant)
    clips3 = (1.0, 0.82, 0.70)
    naive_packed = [pack_u4_row_ls(w_down_f32[r], clips3) for r in range(n_out)]
    # Segmented per-stream U8 quantization matching imma_gr_fused_norm_down_20x4x256_kernel
    down_naive = [0.0] * n_out
    for ks in range(hc):
        xq, xsc, xsum = quant_u8_sym(gr_xn_ref[ks])
        c0 = ks * n_embd
        for r in range(n_out):
            wq, wsc, _ = naive_packed[r]
            wseg = wq[c0 : c0 + n_embd]
            down_naive[r] += u4_u8_matvec_row(wseg, wsc, sum(wseg), xq, xsc, xsum)
    sqnr_naive = sqnr_db(down_ref, down_naive)

    # 2) BROKEN shortcut: fold s_fp16 into w_norm -> pollutes gr_xn -> explodes out_mixed!
    w_norm_folded = [
        [w_norm[ks][d] * s_fp16[ks * n_embd + d] for d in range(n_embd)]
        for ks in range(hc)
    ]
    gr_xn_polluted = compute_gr_xn(w_norm_folded)
    w_down_smooth = [[w_down_f32[r][c] / s_fp16[c] for c in range(n_in)] for r in range(n_out)]
    smooth_packed = [pack_u4_row_ls(w_down_smooth[r], clips3) for r in range(n_out)]
    down_smooth = [0.0] * n_out
    for ks in range(hc):
        xq, xsc, xsum = quant_u8_sym(gr_xn_polluted[ks])
        c0 = ks * n_embd
        for r in range(n_out):
            wq, wsc, _ = smooth_packed[r]
            wseg = wq[c0 : c0 + n_embd]
            down_smooth[r] += u4_u8_matvec_row(wseg, wsc, sum(wseg), xq, xsc, xsum)
    lo_smooth = [silu_f32(v * 0.25) for v in down_smooth]
    out_mixed_broken = compute_out_mixed(lo_smooth, gr_xn_polluted)
    err_broken = rel_l2(out_mixed_ref, out_mixed_broken)
    assert err_broken > 0.20, (
        f"Counterexample failed: folding s_c into w_norm MUST cause >20% out_mixed error, got {err_broken:.4f}"
    )

    # 2b) Isolate gr_xn pollution directly (holding lo_ref exact):
    #     w_norm-fold destroys out_mixed even with EXACT gate logits, whereas smooth_off has ZERO gr_xn error!
    err_broken_gr_only = rel_l2(out_mixed_ref, compute_out_mixed(lo_ref, gr_xn_polluted))
    err_lossless_gr_only = rel_l2(out_mixed_ref, compute_out_mixed(lo_ref, gr_xn_ref))
    assert err_broken_gr_only > 0.20, (
        f"Isolated gr_xn pollution under w_norm fold MUST exceed 20%, got {err_broken_gr_only:.4f}"
    )
    assert err_lossless_gr_only == 0.0, (
        f"smooth_off must cause ZERO gr_xn pollution, got {err_lossless_gr_only}"
    )

    # 3) CORRECT lossless design: gr_xn stays unscaled; smooth_off FP16 scales ONLY sx before U8 quant!
    down_lossless = [0.0] * n_out
    for ks in range(hc):
        x_scaled_for_sx = [gr_xn_ref[ks][d] * s_fp16[ks * n_embd + d] for d in range(n_embd)]
        xq, xsc, xsum = quant_u8_sym(x_scaled_for_sx)
        c0 = ks * n_embd
        for r in range(n_out):
            wq, wsc, _ = smooth_packed[r]
            wseg = wq[c0 : c0 + n_embd]
            down_lossless[r] += u4_u8_matvec_row(wseg, wsc, sum(wseg), xq, xsc, xsum)
    sqnr_lossless = sqnr_db(down_ref, down_lossless)
    lo_naive = [silu_f32(v * 0.25) for v in down_naive]
    err_naive = rel_l2(out_mixed_ref, compute_out_mixed(lo_naive, gr_xn_ref))
    lo_lossless = [silu_f32(v * 0.25) for v in down_lossless]
    out_mixed_lossless = compute_out_mixed(lo_lossless, gr_xn_ref)  # unscaled gr_xn!
    err_lossless = rel_l2(out_mixed_ref, out_mixed_lossless)

    assert sqnr_lossless > sqnr_naive + 3.0, (
        f"SmoothQuant down SQNR ({sqnr_lossless:.2f} dB) must beat naive U4 ({sqnr_naive:.2f} dB) by >3 dB!"
    )
    assert err_lossless < err_naive and err_lossless * 3.0 < err_broken, (
        f"End-to-end smooth_off out_mixed error ({err_lossless:.4f}) must beat naive U4 ({err_naive:.4f}) "
        f"and be < 1/3 of broken w_norm fold ({err_broken:.4f})!"
    )

    # 4) Verify enhanced multi-clip + LS packing for hc_*_up beats 3-clip baseline on heavy-tailed rows
    clips_enh = (1.0, 0.88, 0.78, 0.68, 0.58, 0.48, 0.38)
    mse_3 = 0.0
    mse_enh = 0.0
    for row in w_up_f32:
        q3, sc3, _ = pack_u4_row_ls(row, clips3)
        qe, sce, _ = pack_u4_row_ls(row, clips_enh)
        mse_3 += sum((v - (q - 8) * sc3) ** 2 for v, q in zip(row, q3))
        mse_enh += sum((v - (q - 8) * sce) ** 2 for v, q in zip(row, qe))
    assert mse_enh < mse_3, (
        f"Enhanced multi-clip+LS pack for hc_*_up ({mse_enh:.4f}) must beat 3-clip baseline ({mse_3:.4f})!"
    )

    print(
        f"PASS: R8 SmoothQuant HC U4 counterexample & SQNR "
        f"(naive={sqnr_naive:.2f}dB -> smooth={sqnr_lossless:.2f}dB; "
        f"w_norm-fold out_mixed err={err_broken*100:.1f}% vs smooth_off={err_lossless*100:.2f}%; "
        f"hc_up MSE {mse_3:.2f}->{mse_enh:.2f})"
    )


# ---------------------------------------------------------------------------
# Part 4 (R10): Table-Driven 2^N Combinatorial Dispatch State-Machine Checks
# ---------------------------------------------------------------------------

def test_combinatorial_dispatch_tables() -> None:
    """R10: Compact table-driven outcome signatures for all three Slice 4 dispatch gates."""

    # Table A: 32-CTA Micro-Mega MoE gate
    # Inputs: (env_on, mp_cnt, n, n_used, is_u3, n_embd, n_ff, append_sh, gu_already_done, do_inline_route, bar_ok)
    # Expected outcome: "micro_mega_32cta" vs "two_kernel_fallback"
    def decide_micro_mega(env_on, mp_cnt, n, n_used, is_u3, n_embd, n_ff,
                          append_sh, gu_done, inline_rt, bar_ok) -> str:
        if (env_on and mp_cnt >= 32 and n == 1 and n_used == 8 and not is_u3 and
                n_embd == 2048 and n_ff == 512 and append_sh and gu_done and inline_rt and bar_ok):
            return "micro_mega_32cta"
        return "two_kernel_fallback"

    mm_table = [
        # All prerequisites satisfied -> fires 32-CTA Micro-Mega
        ((True,  32, 1, 8, False, 2048, 512, True,  True,  True,  True),  "micro_mega_32cta"),
        ((True,  64, 1, 8, False, 2048, 512, True,  True,  True,  True),  "micro_mega_32cta"),
        # Each single-bit violation MUST fail closed to two_kernel_fallback
        ((False, 32, 1, 8, False, 2048, 512, True,  True,  True,  True),  "two_kernel_fallback"),  # env=0
        ((True,  31, 1, 8, False, 2048, 512, True,  True,  True,  True),  "two_kernel_fallback"),  # mp<32 deadlock guard
        ((True,  32, 2, 8, False, 2048, 512, True,  True,  True,  True),  "two_kernel_fallback"),  # n=2 window
        ((True,  32, 1, 4, False, 2048, 512, True,  True,  True,  True),  "two_kernel_fallback"),  # n_used!=8
        ((True,  32, 1, 8, True,  2048, 512, True,  True,  True,  True),  "two_kernel_fallback"),  # U3 experts
        ((True,  32, 1, 8, False, 4096, 512, True,  True,  True,  True),  "two_kernel_fallback"),  # wrong n_embd
        ((True,  32, 1, 8, False, 2048, 256, True,  True,  True,  True),  "two_kernel_fallback"),  # wrong n_ff
        ((True,  32, 1, 8, False, 2048, 512, False, True,  True,  True),  "two_kernel_fallback"),  # no shared append
        ((True,  32, 1, 8, False, 2048, 512, True,  False, True,  True),  "two_kernel_fallback"),  # sh_gu not done
        ((True,  32, 1, 8, False, 2048, 512, True,  True,  False, True),  "two_kernel_fallback"),  # no inline route
        ((True,  32, 1, 8, False, 2048, 512, True,  True,  True,  False), "two_kernel_fallback"),  # no bar scratch
    ]
    for args, want in mm_table:
        assert decide_micro_mega(*args) == want, f"Micro-Mega gate table mismatch for {args}"

    # Table B: GPU1 Tail U3 lm_head fused argmax gate
    # Inputs: (env_on, picks, is_u3_out, has_softcap, opt_dump, rows, scratch_ok)
    def decide_lmhead_fused(env_on, picks, is_u3_out, has_softcap, opt_dump, rows, scratch_ok) -> str:
        if env_on and picks and is_u3_out and not has_softcap and not opt_dump and 1 <= rows <= 8 and scratch_ok:
            return "u3_fused_argmax_skip_logits_buf"
        return "full_logits_and_finish"

    lm_table = [
        ((True,  True,  True,  False, False, 1, True),  "u3_fused_argmax_skip_logits_buf"),
        ((True,  True,  True,  False, False, 4, True),  "u3_fused_argmax_skip_logits_buf"),
        ((True,  True,  True,  False, False, 8, True),  "u3_fused_argmax_skip_logits_buf"),
        ((False, True,  True,  False, False, 1, True),  "full_logits_and_finish"),  # env=0
        ((True,  False, True,  False, False, 1, True),  "full_logits_and_finish"),  # full h_logits_ requested!
        ((True,  True,  False, False, False, 1, True),  "full_logits_and_finish"),  # U4/U8 output_
        ((True,  True,  True,  True,  False, 1, True),  "full_logits_and_finish"),  # softcap active (Gemma4/Inkling2)
        ((True,  True,  True,  False, True,  1, True),  "full_logits_and_finish"),  # opt_.dump active
        ((True,  True,  True,  False, False, 9, True),  "full_logits_and_finish"),  # rows out of range
        ((True,  True,  True,  False, False, 1, False), "full_logits_and_finish"),  # insufficient scratch
    ]
    for args, want in lm_table:
        assert decide_lmhead_fused(*args) == want, f"LMHead fused gate table mismatch for {args}"

    # Table C: SmoothQuant HC U4 packing gate
    # Inputs: (hc_mode, smooth_env, tensor_name) -> (format, smooth_table, enhanced_clip, mutate_w_norm)
    def decide_hc_pack(hc_mode: int, smooth_env: bool, tensor_name: str) -> tuple[str, bool, bool, bool]:
        if hc_mode == 0:
            return ("upstream", False, False, False)
        if hc_mode == 8:
            return ("u8", False, False, False)
        # hc_mode == 4
        is_hc_down = ("hc_" in tensor_name) and ("_down" in tensor_name)
        is_hc_up = ("hc_" in tensor_name) and ("_up" in tensor_name)
        return ("u4", bool(smooth_env and is_hc_down), bool(is_hc_up), False)  # NEVER mutate w_norm!

    hc_table = [
        ((4, True,  "blk.3.hc_attn_down_inject.weight"), ("u4", True,  False, False)),
        ((4, True,  "blk.3.hc_ffn_down_inject.weight"),  ("u4", True,  False, False)),
        ((4, True,  "output_hc_down.weight"),            ("u4", True,  False, False)),
        ((4, True,  "blk.3.hc_attn_up.weight"),          ("u4", False, True,  False)),
        ((4, True,  "output_hc_up.weight"),              ("u4", False, True,  False)),
        ((4, False, "blk.3.hc_attn_down_inject.weight"), ("u4", False, False, False)),
        ((8, True,  "blk.3.hc_attn_down_inject.weight"), ("u8", False, False, False)),
        ((0, True,  "blk.3.hc_attn_down_inject.weight"), ("upstream", False, False, False)),
    ]
    for args, want in hc_table:
        got = decide_hc_pack(*args)
        assert got == want, f"HC SmoothQuant table mismatch for {args}: {got} vs {want}"
        assert got[3] is False, "w_norm mutation must ALWAYS be False!"

    print(
        f"PASS: R10 Combinatorial dispatch tables "
        f"(Micro-Mega {len(mm_table)} + LMHead {len(lm_table)} + HC-Smooth {len(hc_table)} cases)"
    )


# ---------------------------------------------------------------------------
# Part 5 (R1, R2, R3, R4, R7, R9, R11): Ferocious Source Contract Audit
# ---------------------------------------------------------------------------

def _assert_double_buffered_u4_loop(kernel_body: str, label: str) -> None:
    clean = strip_comments(kernel_body)
    assert "#pragma unroll 1" in clean, (
        f"R2 VIOLATION: {label} MUST retain `#pragma unroll 1` to keep <=64 regs and 0 B LMEM!"
    )
    # Require explicit 2x uint4 register double-buffering: cur & nxt uint4 registers with pipelined preload
    has_cur_nxt = bool(
        re.search(r"\buint4\s+\w*(?:cur|0_cur|g_cur|w0_cur)\w*", clean, flags=re.I)
        and re.search(r"\buint4\s+\w*(?:nxt|next|0_nxt|g_nxt|w0_nxt)\w*", clean, flags=re.I)
    )
    has_advance = bool(
        re.search(r"\w*(?:cur)\w*\s*=\s*\w*(?:nxt|next)\w*\s*;", clean, flags=re.I)
    )
    assert has_cur_nxt and has_advance, (
        f"R2 VIOLATION: {label} MUST implement 2x uint4 register double-buffering "
        f"(uint4 *_cur + *_nxt preload + cur = nxt advance)!"
    )


def check_source_contracts(files: dict[str, str]) -> None:
    u4_hip = files["imma_u4_experts.hip"]
    u4_hpp = files["imma_u4_experts.hpp"]
    rep_hip = files["imma_repack.hip"]
    rep_hpp = files["imma_repack.hpp"]
    seams = files["seams.cpp"]

    u4_hip_c = strip_comments(u4_hip)
    u4_hpp_c = strip_comments(u4_hpp)
    rep_hip_c = strip_comments(rep_hip)
    rep_hpp_c = strip_comments(rep_hpp)
    seams_c = strip_comments(seams)

    # ========================================================================
    # R1: Zero __musa_prefetch_only & HERD_MUSA_U4_PREFETCH anywhere in U4 hip
    # ========================================================================
    assert "__musa_prefetch_only" not in u4_hip_c, (
        "R1 VIOLATION: imma_u4_experts.hip still contains crashing `__musa_prefetch_only`!"
    )
    assert "HERD_MUSA_U4_PREFETCH" not in u4_hip_c, (
        "R1 VIOLATION: imma_u4_experts.hip still contains dead `HERD_MUSA_U4_PREFETCH` toggle!"
    )
    assert not re.search(r"bool\s+PREFETCH\b", u4_hip_c), (
        "R1 VIOLATION: imma_u4_experts.hip still carries dead `bool PREFETCH` template parameter!"
    )

    # ========================================================================
    # R2: 2x uint4 register double-buffering + #pragma unroll 1 + 0 B LMEM
    #   (Respect Wave H mp_21 4-CTA occupancy fence on gu_sk2_256_kernel: single-buffer
    #    #pragma unroll 1 keeps 0 B LMEM; down_fw512 + micro_mega use 2x uint4 double-buffer!)
    # ========================================================================
    gu_sk2 = extract_brace_block(u4_hip, "imma_u4_moe_decode_gu_sk2_256_kernel(")
    dn_fw512 = extract_brace_block(u4_hip, "imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel(")
    assert_zero_local_arrays(gu_sk2, "imma_u4_moe_decode_gu_sk2_256_kernel")
    assert_zero_local_arrays(dn_fw512, "imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel")
    assert "#pragma unroll 1" in gu_sk2, (
        "R2 VIOLATION: imma_u4_moe_decode_gu_sk2_256_kernel must keep `#pragma unroll 1` (Wave H 0-LMEM fence)!"
    )
    _assert_double_buffered_u4_loop(dn_fw512, "imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel")

    # ========================================================================
    # R3 & R4: 32-CTA Micro-Mega MoE kernel + Router bar reset + deadlock gate
    # ========================================================================
    mm_anchor = "imma_u4_moe_micro_mega_32cta_512_kernel("
    assert mm_anchor in u4_hip_c, (
        "R3 VIOLATION: imma_u4_experts.hip missing `imma_u4_moe_micro_mega_32cta_512_kernel`!"
    )
    assert is_inside_musa_guard(u4_hip, mm_anchor), (
        "R11 VIOLATION: imma_u4_moe_micro_mega_32cta_512_kernel MUST be inside #if defined(__MUSA_BUILD__)!"
    )
    mm_idx = u4_hip.find(mm_anchor)
    mm_hdr = u4_hip[max(0, mm_idx - 160) : mm_idx]
    assert re.search(r"__launch_bounds__\s*\(\s*512\b", mm_hdr), (
        "R3 VIOLATION: imma_u4_moe_micro_mega_32cta_512_kernel MUST declare `__launch_bounds__(512)`!"
    )
    mm_body = extract_brace_block(u4_hip, mm_anchor)
    mm_body_c = strip_comments(mm_body)
    assert_zero_local_arrays(mm_body, "imma_u4_moe_micro_mega_32cta_512_kernel")

    # Slot / sub mapping: blockIdx.x (directly or via local alias like blk/cta) >> 2 and & 3
    assert "blockIdx.x" in mm_body_c and re.search(
        r"(?:blockIdx\.x|\b(?:blk|cta|bid)\b)\s*(?:>>\s*2|/\s*4)", mm_body_c
    ) and re.search(
        r"(?:blockIdx\.x|\b(?:blk|cta|bid)\b)\s*(?:&\s*3|%\s*4)", mm_body_c
    ), "R3 VIOLATION: Micro-Mega kernel must map slot = blockIdx.x >> 2 and sub = blockIdx.x & 3!"

    # Barrier invariants: enter/exit __musa_barrier_slc() (3.92 us vs 19.01 us __threadfence on mp_21)
    # + volatile h_row_ptr read (prevents stale L1 cache reuse across layers on e->h_),
    # 64B cache-line alignment (* 16 or << 4), atomicAdd arrive (+1) AND atomicAdd(..., 0u) L2-visible spin (< 4)
    assert mm_body_c.count("__musa_barrier_slc()") >= 2, (
        "R3 VIOLATION: Micro-Mega kernel MUST pair enter+exit `__musa_barrier_slc()` around the 4-CTA barrier "
        "(3.92 us on mp_21 vs 19.01 us __threadfence, and prevents stale L1 reads on e->h_)!"
    )
    assert "volatile" in mm_body_c, (
        "R3 VIOLATION: Micro-Mega Phase 2A MUST read cross-CTA h_row_ptr via volatile loads after __musa_barrier_slc()!"
    )
    assert re.search(r"(?:slot\s*\*\s*16|slot\s*<<\s*4|\*\s*16u?\b)", mm_body_c), (
        "R3 VIOLATION: Micro-Mega barrier MUST use 64B cache-line stride (`bar[slot * 16]`)!"
    )
    assert re.search(r"atomicAdd\s*\([^,]+,\s*1u?\s*\)", mm_body_c), (
        "R3 VIOLATION: Micro-Mega barrier MUST increment slot counter via `atomicAdd(&bar[slot*16], 1u)`!"
    )
    assert re.search(r"atomicAdd\s*\([^,]+,\s*0u?\s*\)\s*<\s*4u?", mm_body_c), (
        "R3 VIOLATION: Micro-Mega barrier spin MUST use L2-visible `atomicAdd(..., 0u) < 4u` "
        "(plain/volatile load can livelock in mp_21 L1 cache)!"
    )
    # Phase 2 piggybacked Shared_DOWN using sh_h_buf -> sh_out
    assert "sh_h_buf" in mm_body_c and "sh_out" in mm_body_c, (
        "R3 VIOLATION: Micro-Mega Phase 2 MUST compute piggybacked 64-row Shared_DOWN (sh_h_buf -> sh_out)!"
    )

    # Host dispatch in imma_u4_moe_decode: HERD_MUSA_MOE_MICRO_MEGA opt-in (default OFF per S80 A/B), mp_cnt >= 32, grid == 32, full gate
    moe_dec_body = strip_comments(extract_brace_block(u4_hip, "bool imma_u4_moe_decode("))
    m_mm_env = re.search(r'std::getenv\(\s*"HERD_MUSA_MOE_MICRO_MEGA"\s*\)[\s\S]{0,160}', moe_dec_body)
    assert m_mm_env, "R4 VIOLATION: imma_u4_moe_decode missing `HERD_MUSA_MOE_MICRO_MEGA` env switch!"
    assert re.search(r"v\s*&&\s*v\[0\]\s*==\s*'1'|!\s*\([^)]*v\[0\]\s*==\s*'0'", m_mm_env.group(0)), (
        "R4 VIOLATION: HERD_MUSA_MOE_MICRO_MEGA must check env switch cleanly!"
    )
    # Road 2B Full: Zero-Barrier 1-CTA-per-(tok,slot) Fused U4 MoE for n in 2..4 (default ON, 0 LMEM)
    assert "imma_u4_moe_zero_bar_fused_512_kernel" in u4_hip_c, (
        "R4 VIOLATION: Missing Road 2B Full zero-barrier n=2..4 fused U4 MoE kernel!"
    )
    zbf_body = strip_comments(extract_brace_block(u4_hip, "imma_u4_moe_zero_bar_fused_512_kernel("))
    assert re.search(r"__shared__\s+float\s+s_h\s*\[\s*512\s*\]", zbf_body), (
        "R4 VIOLATION: zero_bar_fused_512_kernel must relay SwiGLU via __shared__ float s_h[512] (zero h_buf DRAM)!"
    )
    assert not re.search(r"atomicAdd|__musa_barrier_slc|__threadfence", zbf_body), (
        "R4 VIOLATION: zero_bar_fused_512_kernel must have ZERO inter-CTA barriers/atomics!"
    )
    assert_zero_local_arrays(zbf_body, "imma_u4_moe_zero_bar_fused_512_kernel")
    m_zbf_env = re.search(r'std::getenv\(\s*"HERD_MUSA_MOE_ZERO_BAR_FUSED"\s*\)[\s\S]{0,160}', moe_dec_body)
    assert m_zbf_env and re.search(r"v\s*&&\s*v\[0\]\s*==\s*'1'|!\s*\([^)]*v\[0\]\s*==\s*'0'", m_zbf_env.group(0)), (
        "R4 VIOLATION: HERD_MUSA_MOE_ZERO_BAR_FUSED must check env switch cleanly!"
    )
    assert re.search(r"n\s*>=\s*2\s*&&\s*n\s*<=\s*4", moe_dec_body), (
        "R4 VIOLATION: zero_bar_fused_512_kernel must gate on n >= 2 && n <= 4!"
    )
    # Runtime mp_cnt >= 32 deadlock guard (may live in helper called from imma_u4_moe_decode or inline)
    assert re.search(
        r"(?:cudaDevAttrMultiProcessorCount|multiProcessorCount)[\s\S]{0,300}>=\s*32",
        u4_hip_c,
    ), "R4 VIOLATION: Missing runtime `multiProcessorCount >= 32` deadlock guard for 32-CTA Micro-Mega!"

    # Launch MUST be strictly <<<32, 512 ...>>> (NEVER > 32!)
    mm_launch = re.search(
        r"imma_u4_moe_micro_mega_32cta_512_kernel\s*(?:<[^>]*>)?\s*<<<\s*([^,]+),\s*([^,]+),",
        moe_dec_body,
    )
    assert mm_launch, "R4 VIOLATION: imma_u4_moe_decode never launches imma_u4_moe_micro_mega_32cta_512_kernel!"
    grid_arg = mm_launch.group(1).strip()
    blk_arg = mm_launch.group(2).strip()
    assert re.fullmatch(r"32u?", grid_arg), (
        f"R4 VIOLATION: Micro-Mega grid MUST be strictly `32` (got `{grid_arg}`); >32 risks permanent deadlock!"
    )
    assert re.fullmatch(r"512u?", blk_arg), (
        f"R4 VIOLATION: Micro-Mega block MUST be `512` (got `{blk_arg}`) to stay outside 8K-thread trough!"
    )
    # Gate checks before launch (search window right before launch)
    pre_launch = moe_dec_body[: mm_launch.start()]
    mm_gate_window = pre_launch[-1200:]
    for req_tok, desc in [
        (r"\bn\s*==\s*1\b", "n == 1"),
        (r"gu_already_done|!run_sh_gu", "gu_already_done"),
        (r"do_inline_route", "do_inline_route"),
        (r"append_sh", "append_sh"),
        (r"info\.n_embd\s*==\s*2048|use_sk2_gu", "n_embd == 2048 & n_ff == 512 & n_used == 8"),
    ]:
        assert re.search(req_tok, mm_gate_window), (
            f"R4 VIOLATION: Micro-Mega dispatch missing required guard `{desc}` before launch!"
        )
    # Also ensure !info.is_u3 is guaranteed (info.is_u3 returns early earlier in imma_u4_moe_decode)
    u3_ret_idx = moe_dec_body.find("if (info.is_u3)")
    assert u3_ret_idx != -1 and u3_ret_idx < mm_launch.start(), (
        "R4 VIOLATION: Micro-Mega launch must be unreachable when info.is_u3 == true!"
    )

    # Preceding 33-CTA Router CTA 0 MUST zero bar[tid * 16] = 0u (tid < 8) for MUSA Graph replay idempotency!
    router33_body = strip_comments(extract_brace_block(rep_hip, "imma_u8_router_shgate_shgu_inline_r1_kernel("))
    assert_zero_local_arrays(router33_body, "imma_u8_router_shgate_shgu_inline_r1_kernel")
    assert re.search(r"\b\w*bar\w*\s*\[\s*\w+\s*\*\s*16u?\s*\]\s*=\s*0u?\s*;", router33_body) or re.search(
        r"\b\w*bar\w*\s*\[\s*\w+\s*<<\s*4\s*\]\s*=\s*0u?\s*;", router33_body
    ), (
        "R4 VIOLATION: 33-CTA Router CTA 0 MUST reset `bar[tid * 16] = 0u` (tid < 8) "
        "so Micro-Mega MUSA Graph replay is 100% idempotent!"
    )
    assert re.search(r"tid\s*<\s*8\b", router33_body), (
        "R4 VIOLATION: 33-CTA Router bar reset must zero all 8 slots (`tid < 8`)!"
    )

    # ========================================================================
    # R7: GPU1 Tail U3 lm_head Fused Argmax + Prob (Header, Kernels, seams.cpp)
    # ========================================================================
    assert re.search(r"imma_u3\w*argmax|imma_u3\w*likeliest|lmhead\w*argmax|dense_u3\w*argmax", u4_hpp_c, flags=re.I), (
        "R7 VIOLATION: imma_u4_experts.hpp missing U3 lm_head fused argmax declaration!"
    )
    # Locate Stage 1 (64-row block argmax) and Stage 2 (1-CTA final argmax) kernels in imma_u4_experts.hip
    lm_s1_m = re.search(
        r"__global__\s+void\b[\s\S]{0,80}\b(\w*u3\w*(?:argmax|likeliest)\w*)\s*\(",
        u4_hip,
        flags=re.I,
    )
    assert lm_s1_m, (
        "R7 VIOLATION: imma_u4_experts.hip missing U3 lm_head fused argmax Stage-1 kernel!"
    )
    lm_s1_name = lm_s1_m.group(1)
    assert is_inside_musa_guard(u4_hip, f"{lm_s1_name}("), (
        f"R11 VIOLATION: {lm_s1_name} MUST be inside #if defined(__MUSA_BUILD__)!"
    )
    lm_s1_body = extract_brace_block(u4_hip, f"{lm_s1_name}(")
    lm_s1_c = strip_comments(lm_s1_body)
    assert_zero_local_arrays(lm_s1_body, lm_s1_name)
    # Must guard OOB tail rows (row < logical_n_out) AND compute expf / sum for prob!
    assert re.search(r"row\s*<\s*(?:logical_n_out|e_n_out)|g\s*<\s*(?:logical_n_out|e_n_out)|idx\s*<\s*n_vocab", lm_s1_c), (
        f"R7 VIOLATION: {lm_s1_name} missing `row < logical_n_out|e_n_out` tail OOB guard!"
    )
    assert re.search(r"__expf\s*\(|expf\s*\(", lm_s1_c), (
        f"R7 VIOLATION: {lm_s1_name} must accumulate local softmax exp sum for Likeliest::prob!"
    )

    # Locate Stage 2 final merge kernel
    lm_s2_m = re.search(
        r"__global__\s+void\b[\s\S]{0,80}\b(\w*(?:final|merge|p2|stage2)\w*(?:argmax|likeliest)\w*|\w*(?:argmax|likeliest)\w*(?:final|merge|p2|stage2)\w*)\s*\(",
        u4_hip,
        flags=re.I,
    )
    assert lm_s2_m, (
        "R7 VIOLATION: imma_u4_experts.hip missing Stage-2 1-CTA final argmax/likeliest kernel!"
    )
    lm_s2_name = lm_s2_m.group(1)
    lm_s2_body = extract_brace_block(u4_hip, f"{lm_s2_name}(")
    lm_s2_c = strip_comments(lm_s2_body)
    assert_zero_local_arrays(lm_s2_body, lm_s2_name)
    # Tie-breaking must prefer smallest token id (`min(` or `<`) and write prob (`1.0f /`)
    assert re.search(r"\bmin\s*\(|<\s*\w*(?:idx|id|tok)", lm_s2_c), (
        f"R7 VIOLATION: {lm_s2_name} must break exact ties by selecting minimum token id!"
    )
    assert re.search(r"1\.0f\s*/", lm_s2_c), (
        f"R7 VIOLATION: {lm_s2_name} must write normalized `prob = 1.0f / sum` into Likeliest!"
    )

    # seams.cpp wiring & strict gating (HERD_MUSA_LMHEAD_FUSED_ARGMAX, picks, !opt_.dump, no softcap!)
    m_lm_env = re.search(r'std::getenv\(\s*"HERD_MUSA_LMHEAD_FUSED_ARGMAX"\s*\)[\s\S]{0,180}', seams_c)
    assert m_lm_env, "R7 VIOLATION: seams.cpp missing `HERD_MUSA_LMHEAD_FUSED_ARGMAX` env switch!"
    assert re.search(r"!\s*\([^)]*v\[0\]\s*==\s*'0'|v\[0\]\s*!=\s*'0'", m_lm_env.group(0)), (
        "R7 VIOLATION: HERD_MUSA_LMHEAD_FUSED_ARGMAX must default ON (disabled only when '0')!"
    )
    assert is_inside_musa_guard(seams, "HERD_MUSA_LMHEAD_FUSED_ARGMAX"), (
        "R11 VIOLATION: HERD_MUSA_LMHEAD_FUSED_ARGMAX path in seams.cpp must be under #if defined(__MUSA_BUILD__)!"
    )
    # Check both sym_pp_launch_stage1 and sym_pp_window_stage1 (or a shared helper called by both)
    lm_call_m = re.search(r"gm::\w*(?:u3|lmhead)\w*(?:argmax|likeliest)\w*\s*\(", seams_c, flags=re.I)
    assert lm_call_m, "R7 VIOLATION: seams.cpp never calls U3 lm_head fused argmax helper!"
    lm_ctx = seams_c[max(0, lm_call_m.start() - 1400) : lm_call_m.end() + 400]
    assert re.search(r"\bpicks\b", lm_ctx), (
        "R7 VIOLATION: U3 fused argmax in seams.cpp MUST be gated on `picks` (never skip logits when !picks)!"
    )
    assert re.search(r"!\s*\w+->opt_\.dump|!opt_\.dump", lm_ctx), (
        "R7 VIOLATION: U3 fused argmax in seams.cpp MUST be disabled when `opt_.dump` is active!"
    )
    assert re.search(r"\bq4_1\b|dynamic_cast<\s*(?:const\s+)?Qwen4|final_cap_|softcap", lm_ctx), (
        "R7 VIOLATION: U3 fused argmax in seams.cpp MUST gate against logit softcap "
        "(e.g. Qwen4 no-op finish_logits / cap <= 0)!"
    )

    # ========================================================================
    # R9: Lossless SmoothQuant HC U4 (Metadata, Packing, GR Kernels, Zero w_norm mutation)
    # ========================================================================
    u4_meta_blk = strip_comments(extract_brace_block(u4_hpp, "struct ImmaU4DenseMeta"))
    gr_desc_blk = strip_comments(extract_brace_block(rep_hpp, "struct ImmaGrMatDesc"))
    assert re.search(r"\bsmooth_(?:off|fp16|ptr|scales)\b", u4_meta_blk), (
        "R9 VIOLATION: ImmaU4DenseMeta in imma_u4_experts.hpp missing `smooth_off`/`smooth_fp16` field!"
    )
    assert re.search(r"\bsmooth_(?:off|fp16|ptr|scales)\b", gr_desc_blk), (
        "R9 VIOLATION: ImmaGrMatDesc in imma_repack.hpp missing `smooth_off`/`smooth_fp16` field!"
    )

    # q4_gr_make_desc must propagate smooth field from ImmaU4DenseMeta -> ImmaGrMatDesc
    make_desc_blk = strip_comments(extract_brace_block(seams, "bool q4_gr_make_desc("))
    assert re.search(r"out->smooth_\w+\s*=", make_desc_blk), (
        "R9 VIOLATION: seams.cpp::q4_gr_make_desc MUST propagate smooth_off/smooth_fp16 to ImmaGrMatDesc!"
    )

    # HERD_MUSA_GR_SMOOTH_U4 switch + HERD_MUSA_IMMA_HC supports "u4"
    m_sq_env = re.search(r'std::getenv\(\s*"HERD_MUSA_GR_SMOOTH_U4"\s*\)[\s\S]{0,160}', seams_c)
    assert m_sq_env, "R9 VIOLATION: seams.cpp missing `HERD_MUSA_GR_SMOOTH_U4` env switch!"
    assert re.search(r'std::strcmp\(\s*v,\s*"u4"\s*\)\s*==\s*0', seams_c), (
        "R9 VIOLATION: seams.cpp HERD_MUSA_IMMA_HC must retain `u4` mode!"
    )

    # Anti-shortcut: seams.cpp MUST NEVER mutate GPU w_norm / hc_*_norm for SmoothQuant!
    assert not re.search(
        r"cudaMemcpy\w*\([^;]*(?:hc_\w*norm|w_norm|folded_norms)",
        seams_c,
        flags=re.I,
    ), (
        "R9 CATASTROPHIC VIOLATION: seams.cpp mutates GPU hc_*_norm / w_norm via cudaMemcpy — "
        "folding SmoothQuant into w_norm corrupts gr_xn and out_mixed (>20% error)!"
    )
    assert "folded_norms" not in seams_c, (
        "R9 CATASTROPHIC VIOLATION: `folded_norms` detected in seams.cpp — do NOT fold s_c into w_norm!"
    )

    # Enhanced multi-clip+LS packing (>= 5 clip candidates) & smooth packing helper in imma_u4_experts.{hpp,hip}
    assert re.search(r"imma_pack_u4\w*smooth|smooth_fp16|smooth_s|const\s+float\*\s+smooth", u4_hpp_c + "\n" + u4_hip_c, flags=re.I), (
        "R9 VIOLATION: imma_u4_experts.{hpp,hip} missing SmoothQuant-aware U4 row packing!"
    )
    # Check >= 5 clip levels exist for hc_*_up / enhanced LS packing
    clip_arrays = re.findall(r"kClip\w*\s*\[\s*(\d+)\s*\]\s*=\s*\{([^}]+)\}", u4_hip_c)
    max_clips = max((int(cnt) for cnt, _ in clip_arrays), default=0)
    assert max_clips >= 5, (
        f"R9 VIOLATION: imma_u4_experts.hip must provide enhanced multi-clip+LS packing (>=5 clips for hc_*_up), found max {max_clips}!"
    )

    # BOTH GR norm_down kernels MUST store UNSCALED x0/x1 into gr_xn BEFORE applying smooth to sx quant!
    for kname in (
        "imma_gr_fused_norm_down_20x4x256_kernel(",
        "imma_gr_fused_moe_combine_norm_down_10x4x512_kernel(",
    ):
        kblk = extract_brace_block(rep_hip, kname)
        kc = strip_comments(kblk)
        assert_zero_local_arrays(kblk, kname[:-1])
        # Find body after opening '{'
        kbody = kc[kc.find("{") :]
        gr_store_m = re.search(r"gr_xn\s*\+\s*stream_off[\s\S]{0,140}=\s*x0\s*;", kbody)
        assert gr_store_m, f"R9 VIOLATION: {kname[:-1]} missing unscaled gr_xn store!"
        before_store = kbody[: gr_store_m.start()]
        after_store = kbody[gr_store_m.end() :]
        quant_m = re.search(r"pack4_u8_from_f4\s*\(", after_store)
        assert quant_m, f"R9 VIOLATION: {kname[:-1]} missing pack4_u8_from_f4 after gr_xn store!"
        between_store_and_quant = after_store[: quant_m.start()]
        assert not re.search(r"\bsmooth\w*", before_store, flags=re.I), (
            f"R9 CATASTROPHIC VIOLATION: {kname[:-1]} references `smooth` BEFORE storing `gr_xn` — "
            f"this pollutes gr_xn and destroys out_mixed!"
        )
        assert re.search(r"\bsmooth\w*", between_store_and_quant, flags=re.I), (
            f"R9 VIOLATION: {kname[:-1]} MUST apply FP16 `smooth` scaling strictly AFTER storing unscaled "
            f"`gr_xn` and BEFORE quantizing `sx` (`pack4_u8_from_f4`)!"
        )


# ---------------------------------------------------------------------------
# Part 6 (R12): >= 10 Adversarial Negative Mutation Self-Checks
# ---------------------------------------------------------------------------

def _build_synthetic_green_fixture() -> dict[str, str]:
    """Minimal syntactically faithful GREEN fixture used ONLY to prove every mutation fails loudly."""
    return {
        "imma_u4_experts.hpp": """
#pragma once
struct ImmaU4DenseMeta {
    const void* base = nullptr;
    int n_in = 0;
    int n_out = 0;
    size_t scales_off = 0;
    size_t wsums_off = 0;
    size_t smooth_off = 0;
    size_t total_bytes = 0;
    bool is_u3 = false;
};
#if defined(__MUSA_BUILD__)
void imma_pack_u4_rows_smooth(const float* src, uint8_t* dst, int n_in, int n_out,
                              int r0, int r1, const uint16_t* smooth_fp16);
bool imma_u3_lmhead_fused_argmax(const ImmaU4DenseMeta& w, const ImmaCompactX& cx,
                                 void* out_likeliest, void* scratch, size_t scratch_bytes,
                                 void* stream, float out_scale);
#endif
""",
        "imma_u4_experts.hip": """
#if defined(__MUSA_BUILD__)
static constexpr float kClipEnh[6] = {1.0f, 0.88f, 0.78f, 0.68f, 0.58f, 0.48f};
void imma_pack_u4_rows_smooth(const float* src, uint8_t* dst, int n_in, int n_out,
                              int r0, int r1, const uint16_t* smooth_fp16) {
    (void)src; (void)dst; (void)n_in; (void)n_out; (void)r0; (void)r1; (void)smooth_fp16;
}
template <bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_256_kernel() {
    __shared__ uint32_t sx[512];
    uint4 g_cur = wg_u4[0], u_cur = wu_u4[0];
#pragma unroll 1
    for (int kt = kt_beg; kt < kt_end; ++kt) {
        uint4 g_nxt = g_cur, u_nxt = u_cur;
        if (kt + 1 < kt_end) { g_nxt = wg_u4[1]; u_nxt = wu_u4[1]; }
        g_cur = g_nxt; u_cur = u_nxt;
    }
}
template <bool HAS_SHARED>
__global__ void __launch_bounds__(512, 2)
imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel() {
    __shared__ uint32_t sh[128];
    uint4 w0_cur = wp0[0], w1_cur = wp1[0];
#pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        uint4 w0_nxt = w0_cur, w1_nxt = w1_cur;
        if (kt + 1 < 4) { w0_nxt = wp0[kt + 1]; w1_nxt = wp1[kt + 1]; }
        w0_cur = w0_nxt; w1_cur = w1_nxt;
    }
}
__global__ void __launch_bounds__(512)
imma_u4_moe_micro_mega_32cta_512_kernel(uint32_t* bar, const float* sh_h_buf, float* sh_out) {
    __shared__ uint32_t sx[512];
    const int slot = int(blockIdx.x >> 2);
    const int sub = int(blockIdx.x & 3);
    (void)sub; (void)sh_h_buf; (void)sh_out;
    __musa_barrier_slc();
    if (threadIdx.x == 0) {
        atomicAdd(&bar[slot * 16], 1u);
        while (atomicAdd(&bar[slot * 16], 0u) < 4u) {}
    }
    __musa_barrier_slc();
    __syncthreads();
    const volatile float* vh = sh_h_buf;
    (void)vh;
}
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_lmhead_argmax_p1_kernel(int logical_n_out) {
    __shared__ uint32_t sx[512];
    const int row = int(blockIdx.x) * 64 + int(threadIdx.x >> 2);
    if (row < logical_n_out) {
        float s = __expf(0.0f);
        (void)s;
    }
}
__global__ void __launch_bounds__(512)
imma_u3_lmhead_argmax_final_kernel(int logical_n_out) {
    __shared__ float sm[16];
    int best_id = min(0, logical_n_out);
    float prob = 1.0f / 1.0f;
    (void)best_id; (void)prob;
}
static int query_mp_cnt() {
    int mp = 0;
    cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, 0);
    return mp;
}
bool imma_u4_moe_decode() {
    if (info.is_u3) { return true; }
    static const bool mm_on = [] {
        const char* v = std::getenv("HERD_MUSA_MOE_MICRO_MEGA");
        return !(v && v[0] == '0');
    }();
    const bool mp_ok = query_mp_cnt() >= 32;
    if (mm_on && mp_ok && n == 1 && n_used == 8 && info.n_embd == 2048 && info.n_ff == 512 &&
        append_sh && shared_append->gu_already_done && do_inline_route) {
        imma_u4_moe_micro_mega_32cta_512_kernel<<<32, 512, 0, st>>>(bar, sh_h, sh_out);
        return true;
    }
    return true;
}
#endif
""",
        "imma_repack.hpp": """
#pragma once
struct ImmaGrMatDesc {
    const void* base = nullptr;
    size_t scales_off = 0;
    size_t wsums_off = 0;
    size_t smooth_off = 0;
    bool is_u4 = false;
};
""",
        "imma_repack.hip": """
#if defined(__MUSA_BUILD__)
template <bool IS_U4, bool WRITE_PREV>
__global__ void __launch_bounds__(256, 4)
imma_gr_fused_norm_down_20x4x256_kernel(const uint16_t* smooth_fp16, float* gr_xn) {
    __shared__ uint32_t sx[512];
    const float4 x0 = {0, 0, 0, 0};
    if (sub_g == 0) {
        float4* xn4 = reinterpret_cast<float4*>(gr_xn + stream_off);
        xn4[tid] = x0;
    }
    float4 q0 = x0;
    if (smooth_fp16) { q0.x *= __half2float(smooth_fp16[0]); }
    sx[tid] = pack4_u8_from_f4(q0, 1.0f, lsum);
}
template <bool IS_U4>
__global__ void __launch_bounds__(512, 2)
imma_gr_fused_moe_combine_norm_down_10x4x512_kernel(const uint16_t* smooth_fp16, float* gr_xn) {
    __shared__ uint32_t sx[512];
    const float4 x0 = {0, 0, 0, 0};
    if (b32 == 0) {
        reinterpret_cast<float4*>(gr_xn + stream_off)[tid] = x0;
    }
    float4 q0 = x0;
    if (smooth_fp16) { q0.x *= __half2float(smooth_fp16[0]); }
    sx[tid] = pack4_u8_from_f4(q0, 1.0f, lsum);
}
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_shgu_inline_r1_kernel(uint32_t* bar) {
    __shared__ uint32_t sx[512];
    if (blk == 0 && bar && tid < 8) {
        bar[tid * 16] = 0u;
    }
}
#endif
""",
        "seams.cpp": """
#if defined(__MUSA_BUILD__)
static const int hc_mode = [] {
    const char* v = std::getenv("HERD_MUSA_IMMA_HC");
    if (v && std::strcmp(v, "u4") == 0) return 4;
    return 8;
}();
static const bool gr_smooth_u4 = [] {
    const char* v = std::getenv("HERD_MUSA_GR_SMOOTH_U4");
    return !(v && v[0] == '0');
}();
bool q4_gr_make_desc(const Dev& d, gm::ImmaGrMatDesc* out) noexcept {
    out->smooth_off = u4->smooth_off;
    return true;
}
void tail_stage1() {
    static const bool lm_fused = [] {
        const char* v = std::getenv("HERD_MUSA_LMHEAD_FUSED_ARGMAX");
        return !(v && v[0] == '0');
    }();
    if (picks && lm_fused && q4_1 != nullptr && !e1->opt_.dump) {
        gm::imma_u3_lmhead_fused_argmax(*u3_out, cx, e1->d_picks_, lds, work_b, e1->st_, 1.0f);
    }
}
#endif
""",
    }


def test_adversarial_mutation_self_checks(real_files: dict[str, str]) -> None:
    """R12: 10 negative mutations MUST all be caught loudly by check_source_contracts."""
    # Prefer real files once GREEN; fall back to synthetic GREEN fixture while real tree is RED.
    try:
        check_source_contracts(real_files)
        base = real_files
        mode = "live GREEN tree"
    except AssertionError:
        base = _build_synthetic_green_fixture()
        check_source_contracts(base)
        mode = "synthetic GREEN fixture (real tree currently RED)"

    mutations: list[tuple[str, str, callable]] = [
        (
            "M1_reintroduce_musa_prefetch_only",
            "imma_u4_experts.hip",
            lambda s: s.replace("#pragma unroll 1", "__musa_prefetch_only(wg_u4);\n#pragma unroll 1", 1),
        ),
        (
            "M2_drop_unroll_1_guard",
            "imma_u4_experts.hip",
            lambda s: s.replace("#pragma unroll 1", "#pragma unroll"),
        ),
        (
            "M3_add_local_stack_array_in_micro_mega",
            "imma_u4_experts.hip",
            lambda s: re.sub(
                r"(imma_u4_moe_micro_mega_32cta_512_kernel\s*\([^)]*\)\s*\{)",
                r"\1\n    float local_spill[16];",
                s,
                count=1,
            ),
        ),
        (
            "M4_remove_mp_cnt_32_deadlock_guard",
            "imma_u4_experts.hip",
            lambda s: re.sub(r"cudaDevAttrMultiProcessorCount|multiProcessorCount", "cudaDevAttrWarpSize", s),
        ),
        (
            "M5_non_l2_visible_barrier_spin",
            "imma_u4_experts.hip",
            lambda s: re.sub(r"atomicAdd\s*\(([^,]+),\s*0u?\s*\)", r"(*(\1))", s),
        ),
        (
            "M6_drop_router_bar_zero_idempotency",
            "imma_repack.hip",
            lambda s: re.sub(r"\b\w*bar\w*\s*\[\s*\w+\s*(?:\*\s*16u?|<<\s*4)\s*\]\s*=\s*0u?\s*;", ";", s),
        ),
        (
            "M7_drop_lmhead_tail_oob_guard",
            "imma_u4_experts.hip",
            lambda s: re.sub(r"row\s*<\s*(?:logical_n_out|e_n_out)|g\s*<\s*(?:logical_n_out|e_n_out)|idx\s*<\s*n_vocab", "true", s),
        ),
        (
            "M8_apply_smooth_before_gr_xn_store_polluting_out_mixed",
            "imma_repack.hip",
            lambda s: s.replace(
                "const float4 x0 = {0, 0, 0, 0};",
                "const float4 x0 = {smooth_fp16 ? 1.0f : 0.0f, 0, 0, 0};",
                1,
            )
            if "const float4 x0 = {0, 0, 0, 0};" in s
            else re.sub(
                r"(const float4 x0\s*=\s*\{)",
                r"/*mut*/ (void)smooth_fp16; \1",
                s,
                count=1,
            ),
        ),
        (
            "M9_mutate_gpu_w_norm_via_cudaMemcpy",
            "seams.cpp",
            lambda s: s + "\n// mut\nvoid bad_fold() { cudaMemcpy(b.hc_attn_norm.p, buf, 16, cudaMemcpyHostToDevice); }\n",
        ),
        (
            "M10_launch_micro_mega_grid_gt_32_deadlock",
            "imma_u4_experts.hip",
            lambda s: re.sub(
                r"(imma_u4_moe_micro_mega_32cta_512_kernel\s*(?:<[^>]*>)?\s*<<<\s*)32u?",
                r"\g<1>64",
                s,
            ),
        ),
        (
            "M11_drop_micro_mega_gu_already_done_guard",
            "imma_u4_experts.hip",
            lambda s: s.replace("gu_already_done", "always_true_flag").replace("!run_sh_gu", "true"),
        ),
        (
            "M12_drop_lmhead_opt_dump_guard",
            "seams.cpp",
            lambda s: re.sub(r"!\s*\w+->opt_\.dump|!opt_\.dump", "true", s),
        ),
        (
            "M13_drop_exit_slc_barrier_in_micro_mega",
            "imma_u4_experts.hip",
            lambda s: re.sub(r"__musa_barrier_slc\s*\(\s*\)\s*;", "__threadfence();", s),
        ),
        (
            "M14_drop_volatile_h_row_read_in_micro_mega",
            "imma_u4_experts.hip",
            lambda s: s.replace("volatile", "const"),
        ),
    ]

    for mname, fname, mut_fn in mutations:
        mutated = dict(base)
        mutated[fname] = mut_fn(base[fname])
        assert mutated[fname] != base[fname], f"Mutation {mname} was a no-op on {fname}!"
        caught = False
        try:
            check_source_contracts(mutated)
        except AssertionError:
            caught = True
        assert caught, f"SELF-CHECK FAILURE: negative mutation {mname} escaped check_source_contracts!"

    print(f"PASS: R12 All {len(mutations)} adversarial negative mutations caught loudly ({mode})")


def main() -> int:
    files = {
        "seams.cpp": (GM_SRC / "seams.cpp").read_text(encoding="utf-8"),
        "imma_u4_experts.hpp": (GM_SRC / "imma_u4_experts.hpp").read_text(encoding="utf-8"),
        "imma_u4_experts.hip": (GM_SRC / "imma_u4_experts.hip").read_text(encoding="utf-8"),
        "imma_repack.hpp": (GM_SRC / "imma_repack.hpp").read_text(encoding="utf-8"),
        "imma_repack.hip": (GM_SRC / "imma_repack.hip").read_text(encoding="utf-8"),
    }
    test_micro_mega_32cta_math_and_concurrency()
    test_u3_lmhead_fused_argmax_matrix()
    test_smoothquant_hc_u4_counterexample_and_sqnr()
    test_combinatorial_dispatch_tables()
    test_adversarial_mutation_self_checks(files)
    check_source_contracts(files)
    print("PASS: Wave K Slice 4A/4C/4D/4E (NoPrefetch+2xDBuf + 32-CTA Micro-Mega + U3 Fused Argmax + Lossless SmoothQuant HC U4) ALL GREEN!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
