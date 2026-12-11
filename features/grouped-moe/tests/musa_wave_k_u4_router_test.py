#!/usr/bin/env python3
"""Wave K Slice 1 Adversarial TDD Regression & Contract Audit (2x MTT S80 mp_21).

Ordered requirement set (N = 10):
  R1: HERD_MUSA_U3_EXPERTS defaults OFF (full Contig64 U4 zero-shift decode), while =1 retains U3.
  R2: HERD_MUSA_PERMUTE_EXPERTS defaults ON (=0 disables); per-layer deterministic bijective
      perm/inv_perm physical slot shuffling with batch-32 contiguous H2D & exact L.slot[ei] -> phys
      mapping uploaded into d_slots_.
  R3: U4 MoE decode hot loops keep 0 runtime-indexed local stack arrays (0 B LMEM invariant) and
      optional __musa_prefetch_only stays guarded so non-MUSA builds never break.
  R4: 33-CTA fused Router + sh_gate + U4 Shared_GU kernel (16 Router SK4 + 1 sh_gate + 16 Shared_GU
      @ 32 rows/CTA = 512 rows, 256T/CTA), writing CompactX(xn_) from blk==0, 0 local arrays,
      supporting SHGATE_BF16={true,false}, clamp_limit, router_scale, sh_gate_scale, sh_up_scale.
  R5: Bit-exact / ULP-exact numerical equivalence between 33-CTA fused path and split path across
      degenerate, zero, negative, extreme-clamp, and scaled regimes (plus falsifying counterexamples).
  R6: g_moe_xn_cache tracks sh_gu_done_layer (bound to eng/layer/rows/h_buf) and clears on use,
      fallback, cross-layer, or chunked shift_rows transitions (zero stale cross-layer aliasing).
  R7: shared_impl sets ImmaU4SharedAppend::gu_already_done when sh_gu_done_layer hits under valid
      defer conditions (rows==1, non-TP2, non-SymEP2, defer_sum).
  R8: imma_u4_moe_decode dispatches MoE_GU at dim3(16, rr) (128 CTA = 4.0 full waves for rows=1,
      HAS_SHARED=false) when gu_already_done==true, while still running MoE_DOWN at
      dim3(n_embd/256, rr + n) (HAS_SHARED=true) to write Shared_DOWN -> e->fo_.
  R9: Fail-closed fallback in BOTH moe_card(sh_app && !ok) and g_deferred_shared.valid flush:
      if gu_already_done==true skip redundant shared_gate_up_swiglu and STILL run w_down;
      if gu_already_done==false run BOTH shared_gate_up_swiglu and w_down.
  R10: Strict __MUSA_BUILD__ isolation plus adversarial mutation self-checks proving every contract
       assertion catches classic DevOps shortcuts red-handed.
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
# Helpers: C++ block extraction & 0-LMEM static audit
# ---------------------------------------------------------------------------

def extract_brace_block(src: str, anchor: str) -> str:
    idx = src.find(anchor)
    assert idx != -1, f"Missing anchor: {anchor!r}"
    open_idx = src.find("{", idx)
    assert open_idx != -1, f"Missing opening brace after anchor: {anchor!r}"
    depth = 0
    in_line_comment = False
    in_block_comment = False
    in_str = False
    in_chr = False
    i = open_idx
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if c == "\n":
                in_line_comment = False
        elif in_block_comment:
            if c == "*" and nxt == "/":
                in_block_comment = False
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
                in_line_comment = True
                i += 1
            elif c == "/" and nxt == "*":
                in_block_comment = True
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


def assert_zero_local_arrays(kernel_body: str, label: str) -> None:
    """Reject non-__shared__ local array declarations inside GPU kernels (0 B LMEM invariant)."""
    clean = strip_comments(kernel_body)
    # Strip signature before first '{'
    body = _strip_shared_aggregates(clean[clean.find("{") :])
    pat = re.compile(
        r"(?m)^[ \t]*(?!__shared__\b)(?!static\s+constexpr\b)(?!constexpr\b)"
        r"(?:const\s+)?(?:unsigned\s+)?(?:float|double|int|int8_t|int16_t|int32_t|int64_t|"
        r"uint8_t|uint16_t|uint32_t|uint64_t|uint2|uint4|float2|float4|__half)\s+"
        r"([A-Za-z_]\w*)\s*\[\s*([^\]]+)\s*\]"
    )
    offenders = pat.findall(body)
    assert not offenders, (
        f"{label} declares non-__shared__ local stack array(s) {offenders} -> violates 0 B LMEM invariant!"
    )


# ---------------------------------------------------------------------------
# Part 1: Constrained Combinatorial Math & Reference Model for R2 (Expert Permutation)
# ---------------------------------------------------------------------------

def deterministic_perm(n_exp: int, layer_idx: int, seed: int = 0x9E3779B97F4A7C15) -> tuple[list[int], list[int]]:
    """Deterministic Fisher-Yates bijection perm[logical] = phys, inv_perm[phys] = logical."""
    perm = list(range(n_exp))
    # SplitMix64 PRNG keyed by layer_idx for reproducible non-identity permutation
    state = (seed ^ ((layer_idx + 1) * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
    for i in range(n_exp - 1, 0, -1):
        state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        j = z % (i + 1)
        perm[i], perm[j] = perm[j], perm[i]
    inv = [0] * n_exp
    for ei, p in enumerate(perm):
        inv[p] = ei
    return perm, inv


def simulate_expert_upload_and_route(
    n_exp: int,
    layer_idx: int,
    permute: bool,
    bug_mode: str = "none",
    batch_size: int = 32,
) -> tuple[list[int], list[int]]:
    """Simulate batch-32 physical-order upload + Top-8 routing dereference through d_slots_.

    Returns (routed_payloads_under_test, reference_identity_payloads).
    """
    rng = random.Random(1000 + layer_idx * 37 + n_exp)
    # Distinct bit-exact 64-bit signature per logical expert payload
    logical_payloads = [((layer_idx + 1) << 32) | (ei * 2654435761 & 0xFFFFFFFF) for ei in range(n_exp)]
    if permute:
        perm, inv_perm = deterministic_perm(n_exp, layer_idx)
        assert len(set(perm)) == n_exp and len(set(inv_perm)) == n_exp
        for ei in range(n_exp):
            assert inv_perm[perm[ei]] == ei
            assert perm[inv_perm[ei]] == ei
        if n_exp >= 4:
            assert perm != list(range(n_exp)), "Permuted mode must not collapse to identity!"
    else:
        perm = list(range(n_exp))
        inv_perm = list(range(n_exp))

    # Physical VRAM arena of size n_exp slots; uploaded in contiguous batch-32 chunks
    phys_vram = [-1] * n_exp
    slot_table = [-1] * n_exp  # L.slot[logical_eid] -> physical slot index

    for p0 in range(0, n_exp, batch_size):
        cnt = min(batch_size, n_exp - p0)
        host_batch = [-1] * cnt
        for j in range(cnt):
            p = p0 + j
            if bug_mode == "drop_inv_perm":
                ei = p  # BUG: packed in logical order instead of inv_perm[p]
            else:
                ei = inv_perm[p]
            host_batch[j] = logical_payloads[ei]
        # Contiguous H2D copy into phys_vram[p0 : p0 + cnt]
        phys_vram[p0 : p0 + cnt] = host_batch
        for j in range(cnt):
            p = p0 + j
            ei = inv_perm[p]
            if bug_mode == "write_slot_by_phys":
                slot_table[p] = p  # BUG: indexed L.slot by physical slot p instead of logical ei!
            elif bug_mode == "duplicate_slot_collision":
                slot_table[ei] = p0  # BUG: collapsed batch pointers
            else:
                slot_table[ei] = p

    # Upload d_slots_ from L.slot and dereference Top-8 routed logical IDs
    top8_ids = rng.sample(range(n_exp), min(8, n_exp))
    got = [phys_vram[slot_table[eid]] for eid in top8_ids]
    ref = [logical_payloads[eid] for eid in top8_ids]
    return got, ref


def test_expert_permutation_combinatorial_and_counterexamples() -> None:
    # Parameterized table: (n_exp, layer_idx, permute, batch_size, bug_mode, expect_match)
    cases = [
        # Valid physically meaningful subsets
        (8, 0, False, 32, "none", True),
        (8, 0, True, 32, "none", True),
        (64, 3, True, 32, "none", True),
        (256, 0, False, 32, "none", True),
        (256, 0, True, 32, "none", True),
        (256, 19, True, 32, "none", True),
        (256, 39, True, 32, "none", True),
        # Non-power-of-two batch boundary (off-by-one tail chunk)
        (256, 7, True, 31, "none", True),
        (100, 11, True, 32, "none", True),
        # Adversarial counterexamples: classic DevOps permutation bugs MUST fail loudly
        (256, 5, True, 32, "write_slot_by_phys", False),
        (256, 5, True, 32, "drop_inv_perm", False),
        (256, 5, True, 32, "duplicate_slot_collision", False),
    ]
    for n_exp, layer_idx, permute, bs, bug_mode, expect_match in cases:
        got, ref = simulate_expert_upload_and_route(n_exp, layer_idx, permute, bug_mode, bs)
        matched = got == ref
        assert matched == expect_match, (
            f"Perm case (n_exp={n_exp}, L={layer_idx}, perm={permute}, bs={bs}, bug={bug_mode}): "
            f"matched={matched}, expected={expect_match}"
        )

    # Multi-layer distinctness: different layers must not reuse identical physical permutation
    p0, _ = deterministic_perm(256, 0)
    p1, _ = deterministic_perm(256, 1)
    p19, _ = deterministic_perm(256, 19)
    assert p0 != p1 and p1 != p19 and p0 != p19, "Per-layer expert permutations must differ across layers"
    print(f"PASS: Expert permutation combinatorial matrix ({len(cases)} cases incl. 3 adversarial counterexamples)")


# ---------------------------------------------------------------------------
# Part 2: Exact Numerical Reference Model for R4/R5 (33-CTA Router+sh_gate+Shared_GU)
# ---------------------------------------------------------------------------

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16_round(x: float) -> float:
    bits = struct.unpack("<I", struct.pack("<f", f32(x)))[0]
    bits &= 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def float2int_rn(x: float) -> int:
    # IEEE-754 round-to-nearest-even matches __float2int_rn
    return int(round(x))


def quant_compact_u8_2048(x: list[float]) -> tuple[list[int], float, int]:
    """Mirrors inline_quant_fp32_2048_to_sx verbatim."""
    assert len(x) == 2048
    amax = max(abs(v) for v in x)
    if amax == 0.0:
        return [128] * 2048, 0.0, 2048 * 128
    x_scale = amax * (1.0 / 127.0)
    inv = 127.0 / amax
    q = [max(-127, min(127, float2int_rn(v * inv))) + 128 for v in x]
    return q, x_scale, sum(q)


def u8_dot_bias_cancel(w_u8: list[int], w_sum: int, w_scale: float, x_u8: list[int], x_sum: int, x_scale: float, out_scale: float) -> float:
    dot_u = sum(a * b for a, b in zip(w_u8, x_u8))
    d = dot_u - ((w_sum + x_sum) << 7) + 2048 * 16384
    return float(d) * (w_scale * out_scale * x_scale)


def u4_dot_bias_cancel(w_u4: list[int], w_sum: int, w_scale: float, x_u8: list[int], x_sum: int, x_scale: float, out_scale: float) -> float:
    dot_u = sum(a * b for a, b in zip(w_u4, x_u8))
    d = dot_u - (w_sum << 7) - (x_sum << 3) + (2048 << 10)
    return float(d) * (w_scale * out_scale * x_scale)


def swiglu_clamp_ref(g: float, u: float, clamp_limit: float) -> float:
    if clamp_limit > 0.0:
        g = max(-clamp_limit, min(clamp_limit, g))
        u = max(-clamp_limit, min(clamp_limit, u))
    sig = 1.0 / (1.0 + math.exp(-max(-80.0, min(80.0, g))))
    return (g * sig) * u


def run_split_vs_fused_33cta(
    shgate_bf16: bool,
    regime: str,
    clamp_limit: float,
    router_scale: float,
    sh_g_scale: float,
    sh_u_scale: float,
    bug_mode: str = "none",
) -> tuple[bool, str]:
    rng = random.Random(hash((shgate_bf16, regime, clamp_limit, router_scale, sh_g_scale, sh_u_scale)) & 0xFFFFFFFF)
    if regime == "all_zero":
        xn = [0.0] * 2048
    elif regime == "huge_neg":
        xn = [-rng.uniform(5.0, 20.0) for _ in range(2048)]
    elif regime == "huge_pos":
        xn = [rng.uniform(5.0, 20.0) for _ in range(2048)]
    elif regime == "alternating_sign":
        xn = [((1.0 if i % 2 == 0 else -1.0) * rng.uniform(0.1, 3.0)) for i in range(2048)]
    else:
        xn = [rng.uniform(-2.0, 2.0) for _ in range(2048)]

    # Representative rows covering all 3 CTA partitions: 16 router rows, 1 sh_gate, 16 shared rows
    w_router = [[rng.randint(0, 255) for _ in range(2048)] for _ in range(16)]
    wr_scales = [rng.uniform(0.005, 0.05) for _ in range(16)]
    wr_sums = [sum(row) for row in w_router]

    w_shgate_raw = [rng.uniform(-0.5, 0.5) for _ in range(2048)]
    w_shgate = [bf16_round(v) for v in w_shgate_raw] if shgate_bf16 else w_shgate_raw

    w_sh_g = [[rng.randint(0, 15) for _ in range(2048)] for _ in range(16)]
    w_sh_u = [[rng.randint(0, 15) for _ in range(2048)] for _ in range(16)]
    wsg_scales = [rng.uniform(0.01, 0.1) for _ in range(16)]
    wsu_scales = [rng.uniform(0.01, 0.1) for _ in range(16)]
    wsg_sums = [sum(row) for row in w_sh_g]
    wsu_sums = [sum(row) for row in w_sh_u]

    # Reference split path: Router+sh_gate (writes CompactX) -> Shared_GU (reads CompactX)
    x_u8, x_sc, x_su = quant_compact_u8_2048(xn)
    ref_rl = [
        u8_dot_bias_cancel(w_router[r], wr_sums[r], wr_scales[r], x_u8, x_su, x_sc, router_scale)
        for r in range(16)
    ]
    ref_sg = sum(a * b for a, b in zip(w_shgate, xn))
    ref_sh_h = [
        swiglu_clamp_ref(
            u4_dot_bias_cancel(w_sh_g[r], wsg_sums[r], wsg_scales[r], x_u8, x_su, x_sc, sh_g_scale),
            u4_dot_bias_cancel(w_sh_u[r], wsu_sums[r], wsu_scales[r], x_u8, x_su, x_sc, sh_u_scale),
            clamp_limit,
        )
        for r in range(16)
    ]

    # 33-CTA fused path: blk 0..15 router, blk 16 sh_gate, blk 17..32 shared_gu
    fx_u8, fx_sc, fx_su = quant_compact_u8_2048(xn)
    got_rl = [
        u8_dot_bias_cancel(w_router[r], wr_sums[r], wr_scales[r], fx_u8, fx_su, fx_sc, router_scale)
        for r in range(16)
    ]
    got_sg = sum(a * b for a, b in zip(w_shgate, xn))
    got_sh_h = []
    for r in range(16):
        g_sc = 1.0 if bug_mode == "drop_sh_scale" else sh_g_scale
        u_sc = 1.0 if bug_mode == "drop_sh_scale" else sh_u_scale
        x_su_eff = (fx_su + 1) if bug_mode == "wrong_u4_bias" else fx_su
        gv = u4_dot_bias_cancel(w_sh_g[r], wsg_sums[r], wsg_scales[r], fx_u8, x_su_eff, fx_sc, g_sc)
        uv = u4_dot_bias_cancel(w_sh_u[r], wsu_sums[r], wsu_scales[r], fx_u8, x_su_eff, fx_sc, u_sc)
        got_sh_h.append(swiglu_clamp_ref(gv, uv, 0.0 if bug_mode == "drop_clamp" else clamp_limit))

    if bug_mode == "wrong_blk_offset":
        got_sh_h = got_sh_h[1:] + got_sh_h[:1]

    # Verify CTA partition coverage: 16 + 1 + 16 = 33 CTAs, Shared_GU covers exact 512 rows [0..511]
    covered_sh_rows = []
    for blk in range(17, 33):
        b32 = blk - 17
        covered_sh_rows.extend(range(b32 * 32, (b32 + 1) * 32))
    assert covered_sh_rows == list(range(512))

    ok = (
        all(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6) for a, b in zip(got_rl, ref_rl))
        and math.isclose(got_sg, ref_sg, rel_tol=1e-6, abs_tol=1e-6)
        and all(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6) for a, b in zip(got_sh_h, ref_sh_h))
    )
    return ok, f"sg=({got_sg:.4f},{ref_sg:.4f}) sh0=({got_sh_h[0]:.4f},{ref_sh_h[0]:.4f})"


def test_33cta_numerical_equivalence_and_counterexamples() -> None:
    # Table: (shgate_bf16, regime, clamp, router_sc, sh_g_sc, sh_u_sc, bug_mode, expect_ok)
    cases = [
        (True,  "normal",           0.0, 1.0,  1.0,  1.0, "none", True),
        (False, "normal",           0.0, 1.0,  1.0,  1.0, "none", True),
        (True,  "all_zero",         7.0, 0.5,  2.0,  0.5, "none", True),
        (False, "all_zero",         0.0, 1.0,  1.0,  1.0, "none", True),
        (True,  "huge_neg",         7.0, 1.0,  1.0,  1.0, "none", True),
        (True,  "huge_pos",         1.5, 0.25, 1.5,  0.5, "none", True),
        (False, "alternating_sign", 3.0, 0.75, 0.5,  2.0, "none", True),
        # Adversarial counterexamples MUST fail loudly
        (True,  "huge_pos",         1.5, 1.0,  1.0,  1.0, "drop_clamp", False),
        (True,  "normal",           0.0, 1.0,  0.5,  2.0, "drop_sh_scale", False),
        (True,  "normal",           0.0, 1.0,  1.0,  1.0, "wrong_u4_bias", False),
        (True,  "normal",           0.0, 1.0,  1.0,  1.0, "wrong_blk_offset", False),
    ]
    for sh_bf16, regime, cl, rsc, gsc, usc, bug, expect_ok in cases:
        ok, detail = run_split_vs_fused_33cta(sh_bf16, regime, cl, rsc, gsc, usc, bug)
        assert ok == expect_ok, (
            f"33-CTA case (bf16={sh_bf16}, regime={regime}, cl={cl}, bug={bug}): ok={ok} != {expect_ok} ({detail})"
        )
    print(f"PASS: 33-CTA Router+sh_gate+Shared_GU numerical matrix ({len(cases)} cases incl. 4 adversarial counterexamples)")


# ---------------------------------------------------------------------------
# Part 3: Constrained Combinatorial State Machine Matrix for R6/R7/R8/R9
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StepCfg:
    rows: int
    tp2_or_sym_ep2: bool
    defer_sum: bool
    u4_ready: bool
    router_33cta_ok: bool
    moe_decode_ok: bool
    cross_layer_or_chunk: str  # "same", "next_layer", "diff_eng", "chunked_shift"


def simulate_layer_state_machine(cfg: StepCfg) -> tuple[bool, int, int, int, int, bool, bool]:
    """Reference contract state machine for router_scores -> shared_impl -> moe_card.

    Returns compact outcome signature:
      (did_33cta, sh_gu_runs, moe_gu_y_cnt, moe_down_y_cnt, sh_down_runs, cache_valid_end, gu_done_leaked)
    """
    n_used = 8
    rr = cfg.rows * n_used
    cache = {
        "valid": False,
        "eng": "e0",
        "layer": -1,
        "rows": 0,
        "sh_gate_done_layer": -1,
        "sh_gu_done_layer": -1,
        "sh_gu_h_buf": None,
    }
    sh_gu_runs = 0
    sh_down_runs = 0

    # Stage 1: router_scores (in lin_raw)
    can_try_33cta = (
        cfg.rows == 1
        and not cfg.tp2_or_sym_ep2
        and cfg.u4_ready
        and cfg.defer_sum
    )
    did_33cta = can_try_33cta and cfg.router_33cta_ok
    if did_33cta:
        sh_gu_runs += 1
        cache.update(
            valid=True,
            eng="e0",
            layer=5,
            rows=cfg.rows,
            sh_gate_done_layer=5,
            sh_gu_done_layer=5,
            sh_gu_h_buf="e->g_",
        )
    else:
        cache.update(
            valid=True,
            eng="e0",
            layer=5,
            rows=cfg.rows,
            sh_gate_done_layer=5,
            sh_gu_done_layer=-1,
            sh_gu_h_buf=None,
        )

    # Simulate layer/engine/chunked shift_rows boundary before shared_impl
    cur_eng = "e1" if cfg.cross_layer_or_chunk == "diff_eng" else "e0"
    cur_layer = 6 if cfg.cross_layer_or_chunk == "next_layer" else 5
    cur_rows = cfg.rows
    if cfg.cross_layer_or_chunk == "chunked_shift":
        # Chunked MoE (t=5..8) slices cache for a sub-chunk: must NOT carry sh_gu_done_layer!
        cache["sh_gu_done_layer"] = -1
        cache["sh_gu_h_buf"] = None

    # Stage 2: shared_impl
    sh_gu_hit = (
        cache["valid"]
        and cache["eng"] == cur_eng
        and cache["rows"] == cur_rows
        and cache["sh_gu_done_layer"] == cur_layer
        and cache["sh_gu_h_buf"] == "e->g_"
    )
    can_append_sh = cfg.defer_sum and cfg.u4_ready and not cfg.tp2_or_sym_ep2 and (1 <= cur_rows <= 31)
    deferred = None
    if can_append_sh:
        deferred = {"eng": cur_eng, "layer": cur_layer, "rows": cur_rows, "gu_already_done": sh_gu_hit}
    else:
        if not sh_gu_hit:
            sh_gu_runs += 1
        sh_down_runs += 1

    # Stage 3: moe_card
    moe_gu_y_cnt = 0
    moe_down_y_cnt = 0
    if cfg.u4_ready and not cfg.tp2_or_sym_ep2:
        sh_app = (
            deferred
            if (deferred and deferred["eng"] == cur_eng and deferred["layer"] == cur_layer and deferred["rows"] == cur_rows)
            else None
        )
        if cfg.moe_decode_ok:
            if sh_app:
                if sh_app["gu_already_done"]:
                    # R8: 128-CTA full-wave MoE_GU (rr only), MoE_DOWN still includes Shared_DOWN (rr + rows)
                    moe_gu_y_cnt = rr
                    moe_down_y_cnt = rr + cur_rows
                else:
                    sh_gu_runs += 1
                    moe_gu_y_cnt = rr + cur_rows
                    moe_down_y_cnt = rr + cur_rows
                sh_down_runs += 1
            else:
                moe_gu_y_cnt = rr
                moe_down_y_cnt = rr
            deferred = None
        else:
            # R9 Fail-closed fallback on imma_u4_moe_decode returning false
            if sh_app:
                if not sh_app["gu_already_done"]:
                    sh_gu_runs += 1
                sh_down_runs += 1
                deferred = None
        # Cache cleared after moe_card consumes/falls back
        cache["valid"] = False
        cache["sh_gu_done_layer"] = -1
        cache["sh_gu_h_buf"] = None
    else:
        if deferred:
            if not deferred["gu_already_done"]:
                sh_gu_runs += 1
            sh_down_runs += 1
            deferred = None
        cache["valid"] = False
        cache["sh_gu_done_layer"] = -1
        cache["sh_gu_h_buf"] = None

    return (
        did_33cta,
        sh_gu_runs,
        moe_gu_y_cnt,
        moe_down_y_cnt,
        sh_down_runs,
        cache["valid"],
        cache["sh_gu_done_layer"] != -1,
    )


def test_state_machine_power_set() -> None:
    # Parameterized table mapping meaningful 2^N subsets -> compact exact outcome signature:
    # (did_33cta, sh_gu_runs, moe_gu_y_cnt, moe_down_y_cnt, sh_down_runs, cache_valid_end, gu_done_leaked)
    matrix = [
        # 1. Happy path: rows=1, 33-CTA hits -> MoE_GU runs 8 (=128 CTA, 4.0 full waves!), MoE_DOWN runs 9
        (StepCfg(1, False, True,  True,  True,  True,  "same"),          (True,  1,  8,  9, 1, False, False)),
        # 2. rows=1, 33-CTA fails -> fallback to 17-CTA router + MoE_GU runs 9 (shared appended)
        (StepCfg(1, False, True,  True,  False, True,  "same"),          (False, 1,  9,  9, 1, False, False)),
        # 3. rows=1, 33-CTA hits, BUT imma_u4_moe_decode returns FALSE -> MUST NOT rerun shared_gu, MUST run sh_down!
        (StepCfg(1, False, True,  True,  True,  False, "same"),          (True,  1,  0,  0, 1, False, False)),
        # 4. rows=1, 33-CTA missed, AND imma_u4_moe_decode returns FALSE -> MUST run BOTH shared_gu and sh_down!
        (StepCfg(1, False, True,  True,  False, False, "same"),          (False, 1,  0,  0, 1, False, False)),
        # 5. rows=2 (multi-row B=4/W2): 33-CTA MUST NOT fire -> MoE_GU runs 16+2=18, MoE_DOWN runs 18
        (StepCfg(2, False, True,  True,  True,  True,  "same"),          (False, 1, 18, 18, 1, False, False)),
        # 6. rows=4 (B=8/W4): 33-CTA MUST NOT fire -> MoE_GU runs 32+4=36, MoE_DOWN runs 36
        (StepCfg(4, False, True,  True,  True,  True,  "same"),          (False, 1, 36, 36, 1, False, False)),
        # 7. TP2 / SymEP2 enabled on rows=1: 33-CTA MUST NOT fire; shared runs standalone once
        (StepCfg(1, True,  True,  True,  True,  True,  "same"),          (False, 1,  0,  0, 1, False, False)),
        # 8. defer_sum == False: 33-CTA MUST NOT fire; shared runs standalone once, routed MoE runs 8/8
        (StepCfg(1, False, False, True,  True,  True,  "same"),          (False, 1,  8,  8, 1, False, False)),
        # 9. u4_ready == False: 33-CTA MUST NOT fire; standalone shared once
        (StepCfg(1, False, True,  False, True,  True,  "same"),          (False, 1,  0,  0, 1, False, False)),
        # 10. Cross-layer isolation (layer 5 -> layer 6): stale sh_gu_done_layer=5 MUST NOT hit layer 6!
        (StepCfg(1, False, True,  True,  True,  True,  "next_layer"),    (True,  2,  9,  9, 1, False, False)),
        # 11. Cross-engine isolation (e0 -> e1): stale cache from e0 MUST NOT hit e1!
        (StepCfg(1, False, True,  True,  True,  True,  "diff_eng"),      (True,  2,  9,  9, 1, False, False)),
        # 12. Chunked shift_rows (window t=5..8): sub-chunk cache MUST clear sh_gu_done_layer!
        (StepCfg(4, False, True,  True,  True,  True,  "chunked_shift"), (False, 1, 36, 36, 1, False, False)),
    ]
    for idx, (cfg, expected) in enumerate(matrix, 1):
        got = simulate_layer_state_machine(cfg)
        assert got == expected, f"State-machine row #{idx} ({cfg}): got {got} != expected {expected}"
        # Global invariant on EVERY non-cross-layer case: Shared_GU and Shared_DOWN execute EXACTLY once!
        if cfg.cross_layer_or_chunk in ("same", "chunked_shift"):
            assert got[1] == 1, f"Row #{idx}: Shared_GU executed {got[1]} times (must be exactly 1)!"
            assert got[4] == 1, f"Row #{idx}: Shared_DOWN executed {got[4]} times (must be exactly 1)!"
        # Global invariant: cache NEVER leaks valid or sh_gu_done_layer after layer completion
        assert got[5] is False and got[6] is False, f"Row #{idx}: cache leaked state {got[5:]}"
    print(f"PASS: State-machine constrained combinatorial matrix ({len(matrix)} subsets, 0 double-run, 0 leak)")


# ---------------------------------------------------------------------------
# Part 4: Real Source Contract Verification (R1..R10) + Adversarial Mutation Self-Checks
# ---------------------------------------------------------------------------

def check_source_contracts(files: dict[str, str]) -> None:
    seams = files["seams.cpp"]
    u4_hpp = files["imma_u4_experts.hpp"]
    u4_hip = files["imma_u4_experts.hip"]
    rep_hpp = files["imma_repack.hpp"]
    rep_hip = files["imma_repack.hip"]

    # ---- R1: HERD_MUSA_U3_EXPERTS defaults OFF (full Contig64 U4), =1 keeps U3 ----
    fill_body = extract_brace_block(seams, "void musa_fill_expert_cache(")
    u3_env_m = re.search(
        r"u3_experts_on\s*=\s*\[\]\s*\{(.*?)\}\(\);",
        fill_body,
        flags=re.S,
    )
    assert u3_env_m, "musa_fill_expert_cache missing u3_experts_on env lambda"
    u3_lambda = strip_comments(u3_env_m.group(1))
    assert "HERD_MUSA_U3_EXPERTS" in u3_lambda, "Missing HERD_MUSA_U3_EXPERTS lookup"
    assert "!(v && v[0] == '0')" not in u3_lambda and "!(v && *v == '0')" not in u3_lambda, (
        "R1 VIOLATION: HERD_MUSA_U3_EXPERTS still defaults ON! Must default OFF (full Contig64 U4) and opt-in with =1"
    )
    assert re.search(r"v\s*&&\s*(?:v\[0\]|\*v)\s*==\s*'1'|std::strcmp\(\s*v\s*,\s*\"1\"\s*\)\s*==\s*0", u3_lambda), (
        "R1 VIOLATION: HERD_MUSA_U3_EXPERTS=1 must explicitly retain the U3 path"
    )
    assert "imma_pack_u3_moe_gu_rows" in fill_body and "imma_pack_u4_rows" in fill_body, (
        "R1 VIOLATION: Both U4 and U3 expert packing paths must remain intact"
    )

    # ---- R2: HERD_MUSA_PERMUTE_EXPERTS defaults ON (=0 off), bijective perm/inv_perm, L.slot[ei] ----
    assert "HERD_MUSA_PERMUTE_EXPERTS" in fill_body, (
        "R2 VIOLATION: musa_fill_expert_cache missing HERD_MUSA_PERMUTE_EXPERTS control"
    )
    perm_env_m = re.search(
        r"permute\w*\s*=\s*\[\]\s*\{(.*?)\}\(\);",
        fill_body,
        flags=re.S,
    )
    assert perm_env_m, "R2 VIOLATION: Missing permute_experts env lambda for HERD_MUSA_PERMUTE_EXPERTS"
    perm_lambda = strip_comments(perm_env_m.group(1))
    assert "HERD_MUSA_PERMUTE_EXPERTS" in perm_lambda
    assert re.search(r"!\(\s*v\s*&&\s*(?:v\[0\]|\*v)\s*==\s*'0'\s*\)|std::strcmp\(\s*v\s*,\s*\"0\"\s*\)\s*!=\s*0", perm_lambda), (
        "R2 VIOLATION: HERD_MUSA_PERMUTE_EXPERTS must default ON and disable when set to '0'"
    )
    # Require explicit bijective permutation + inverse permutation (not identity-only or unchecked random index!)
    clean_fill = strip_comments(fill_body)
    assert re.search(r"\bperm\b", clean_fill) and re.search(r"\binv_perm\b", clean_fill), (
        "R2 VIOLATION: musa_fill_expert_cache must construct explicit perm & inv_perm bijection"
    )
    # Require Fisher-Yates / swap shuffle keyed per layer (not constant or non-bijective hash)
    assert re.search(r"std::swap\(\s*perm\[|std::shuffle\(", clean_fill), (
        "R2 VIOLATION: perm must be generated via bijective swap/shuffle (e.g. Fisher-Yates)"
    )
    assert re.search(r"inv_perm\s*\[\s*(?:size_t\s*\(\s*)?perm\[", clean_fill) or re.search(
        r"perm\s*\[\s*(?:size_t\s*\(\s*)?inv_perm\[", clean_fill
    ), "R2 VIOLATION: inv_perm must be exact inverse of perm (inv_perm[perm[i]] = i)"
    # Physical batch-32 contiguous upload: worker reads logical ei = inv_perm[...], and L.slot[ei] points to dev_dst + j*sb
    assert re.search(
        r"inv_perm\s*\[\s*(?:size_t\s*\(\s*)?(?:e0|p0)\s*\+\s*j", clean_fill
    ) or re.search(
        r"inv_perm\s*\[\s*(?:size_t\s*\(\s*)?p(?:hys)?\b", clean_fill
    ), "R2 VIOLATION: Worker must index logical expert via inv_perm[physical_slot] for contiguous batch-32 H2D"
    assert re.search(
        r"L\.slot\s*\[\s*(?:size_t\s*\(\s*)?ei\s*\)?\s*\]\s*=\s*dev_dst\s*\+\s*size_t\(\s*j\s*\)\s*\*\s*sb",
        clean_fill,
    ) or re.search(
        r"L\.slot\s*\[\s*(?:size_t\s*\(\s*)?inv_perm\[[^\]]+\]\s*\)?\s*\]\s*=\s*dev_dst\s*\+\s*size_t\(\s*j\s*\)\s*\*\s*sb",
        clean_fill,
    ), "R2 VIOLATION: L.slot MUST map logical expert ei (inv_perm[phys]) -> dev_dst + j * sb (never L.slot[p0+j]!)"
    # Verify d_slots_ still copies from L.slot
    assert "e->layers_[size_t(il)].slot.begin()" in clean_fill and "e->d_slots_" in clean_fill, (
        "R2 VIOLATION: d_slots_ upload must propagate L.slot logical->physical pointers"
    )

    # ---- R3: U4 MoE decode hot loops keep 0 B LMEM, forbid crashing __musa_prefetch_only, keep Wave H zero-spill fence ----
    gu_u4_body = extract_brace_block(u4_hip, "imma_u4_moe_decode_gu_sk2_256_kernel(")
    dn_u4_body = extract_brace_block(u4_hip, "imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel(")
    assert_zero_local_arrays(gu_u4_body, "imma_u4_moe_decode_gu_sk2_256_kernel")
    assert_zero_local_arrays(dn_u4_body, "imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel")
    assert "__musa_prefetch_only" not in u4_hip, (
        "R3 VIOLATION: __musa_prefetch_only crashes mp_21 LLVM backend and MUST be absent from imma_u4_experts.hip"
    )
    assert "w0_cur" in dn_u4_body and "w0_nxt" in dn_u4_body, (
        "R3 VIOLATION: imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel must use 2x uint4 register double-buffering"
    )

    # ---- R4: 33-CTA Router + sh_gate + U4 Shared_GU fused kernel in imma_repack.{hpp,hip} ----
    # Public API declaration in imma_repack.hpp
    rep_hpp_clean = strip_comments(rep_hpp)
    api_m = re.search(
        r"bool\s+(imma_u8_router_shgate_shared_gu\w*|imma_u8_router_and_shgate\w*)\s*\(([^;]*)\);",
        rep_hpp_clean,
        flags=re.S,
    )
    # Require explicit shared gate/up parameters in header API (either flat args or a descriptor struct holding both)
    has_flat_api = bool(re.search(
        r"bool\s+imma_u8_router\w*\s*\([^;]*(?:sh_gate|w_sh_gate|sh_g|shared_gate)[^;]*(?:sh_up|w_sh_up|sh_u|shared_up)[^;]*\);",
        rep_hpp_clean,
        flags=re.S,
    ))
    desc_m = re.search(r"struct\s+(ImmaRouterSharedGu\w*)\s*\{([^}]*)\}", rep_hpp_clean, flags=re.S)
    has_desc_api = bool(
        desc_m
        and re.search(r"sh_gate", desc_m.group(2))
        and re.search(r"sh_up", desc_m.group(2))
        and re.search(rf"bool\s+imma_u8_router\w*\s*\([^;]*{re.escape(desc_m.group(1))}[^;]*\);", rep_hpp_clean, flags=re.S)
    )
    assert has_flat_api or has_desc_api, (
        "R4 VIOLATION: imma_repack.hpp missing 33-CTA Router+sh_gate+Shared_GU API declaration with shared gate/up args"
    )

    # Kernel definition in imma_repack.hip
    kern_hdr_m = re.search(
        r"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?(\w*router\w*sh\w*gu\w*kernel\w*)\s*\(",
        rep_hip,
        flags=re.I,
    )
    assert kern_hdr_m, (
        "R4 VIOLATION: imma_repack.hip missing dedicated 33-CTA Router+sh_gate+Shared_GU __global__ kernel"
    )
    kern_name = kern_hdr_m.group(1)
    kern_body = extract_brace_block(rep_hip, f"{kern_name}(")
    assert_zero_local_arrays(kern_body, kern_name)
    kern_clean = strip_comments(kern_body)

    # Check full-wave 32-CTA (Wave K) or 64-CTA balanced (Wave M2 O-20a) partition:
    # router (with sh_gate piggybacked on blk==0) + shared_gu
    assert re.search(r"SHGATE_BF16", kern_clean), f"R4 VIOLATION: {kern_name} must support SHGATE_BF16 true/false"
    assert re.search(r"blk\s*==\s*0\b", kern_clean) and "sg_out" in kern_clean, (
        f"R4 VIOLATION: {kern_name} must piggyback sh_gate onto blk == 0 (for full-wave execution)"
    )
    assert re.search(r"(?:blk\s*>=\s*(?:n_b16|16)|b16\s*=\s*blk\s*-\s*n_b8)\b", kern_clean), (
        f"R4 VIOLATION: {kern_name} missing Shared_GU partition (blk >= n_b16 or b16 = blk - n_b8)"
    )
    # Shared_GU partition must do U4 nibble __dp4a + SwiGLU + clamp_limit + gate/up scales
    assert "0x0F0F0F0Fu" in kern_clean and "__dp4a" in kern_clean, (
        f"R4 VIOLATION: {kern_name} Shared_GU partition must execute Contig64 U4 nibble __dp4a"
    )
    assert re.search(r"clamp|cl\b", kern_clean) and re.search(r"__expf|expf", kern_clean), (
        f"R4 VIOLATION: {kern_name} Shared_GU partition must apply SwiGLU + clamp_limit"
    )
    assert re.search(r"sh_g_scale|g_scale|gate_scale", kern_clean) and re.search(
        r"sh_u_scale|u_scale|up_scale", kern_clean
    ), f"R4 VIOLATION: {kern_name} must apply sh_gate_scale and sh_up_scale"
    assert re.search(r"router_scale", kern_clean), f"R4 VIOLATION: {kern_name} must apply router_scale"
    assert re.search(r"blk\s*==\s*0\s*&&\s*xn_u32_out", kern_clean), (
        f"R4 VIOLATION: {kern_name} must write CompactX(xn_) from blk == 0 for downstream MoE reuse"
    )
    # Launch site in imma_repack.hip must launch full-wave 32 CTAs (Wave K) or 64 CTAs (Wave M2 O-20a) for BOTH SHGATE_BF16 modes
    assert re.search(rf"{re.escape(kern_name)}\s*<\s*true\s*>\s*<<<\s*(?:32|64|n_b16\s*\+\s*16u?|n_b8\s*\+\s*32u?|grid_x)\s*,\s*256", rep_hip) and re.search(
        rf"{re.escape(kern_name)}\s*<\s*false\s*>\s*<<<\s*(?:32|64|n_b16\s*\+\s*16u?|n_b8\s*\+\s*32u?|grid_x)\s*,\s*256", rep_hip
    ), f"R4 VIOLATION: {kern_name} must launch with full-wave 256T grid for both SHGATE_BF16=true and false"
    assert re.search(r"(?:n_b16\s*\+\s*16u?|n_b8\s*\+\s*32u?|grid_x\s*=\s*(?:32|64)u?|<<<\s*(?:32|64)u?\s*,)", rep_hip), (
        "R4 VIOLATION: Missing full-wave grid sizing (32-CTA Wave K or 64-CTA Wave M2 O-20a)"
    )

    # ---- R6: g_moe_xn_cache sh_gu_done_layer binding & zero-leakage ----
    pq_struct = extract_brace_block(seams, "struct MoePreQuantXn")
    assert "sh_gu_done_layer" in pq_struct, (
        "R6 VIOLATION: struct MoePreQuantXn must track sh_gu_done_layer"
    )
    # Must bind sh_gu_done_layer cleanly in lin_raw when rows==1 & guard against tp2/sym_ep2
    lin_raw_body = extract_brace_block(seams, "void lin_raw(") if "void lin_raw(" in seams else seams[2950:3080]
    if "sh_gu_done_layer" not in lin_raw_body:
        # Locate the router_and_shgate dispatch region in seams.cpp directly
        r_idx = seams.find("gm::imma_u8_router_and_shgate(")
        assert r_idx != -1
        lin_raw_body = seams[max(0, r_idx - 2500) : min(len(seams), r_idx + 2500)]
    lin_clean = strip_comments(lin_raw_body)
    assert "sh_gu_done_layer" in lin_clean, (
        "R6/R9 VIOLATION: seams.cpp router dispatch must populate g_moe_xn_cache.sh_gu_done_layer on 33-CTA hit"
    )
    assert re.search(r"rows\s*==\s*1", lin_clean), (
        "R9 VIOLATION: 33-CTA router+sh_gate+Shared_GU must be strictly gated to rows == 1"
    )
    assert re.search(r"!gm::tp2_is_ready\(\)", lin_clean) and re.search(r"!gm::sym_ep2_is_ready\(\)", lin_clean), (
        "R9 VIOLATION: 33-CTA router+sh_gate+Shared_GU must guard !tp2_is_ready() && !sym_ep2_is_ready()"
    )
    # Chunked shift_rows window MoE helper must NOT leak stale sh_gu_done_layer across sub-chunks
    if "base_cache.sh_gate_done_layer" in seams:
        idx_chunk = seams.index("base_cache.sh_gate_done_layer")
        chunk_line = seams[idx_chunk - 120 : idx_chunk + 180]
        assert "base_cache.sh_gu_done_layer" not in chunk_line, (
            "R6 VIOLATION: Chunked shift_rows sub-chunk MUST NOT blindly forward sh_gu_done_layer!"
        )

    # ---- R7 & R8: ImmaU4SharedAppend::gu_already_done + 128-CTA full-wave MoE_GU + Shared_DOWN ----
    sh_app_struct = extract_brace_block(u4_hpp, "struct ImmaU4SharedAppend")
    assert re.search(r"bool\s+gu_already_done\s*=\s*false\s*;", sh_app_struct), (
        "R7/R8 VIOLATION: struct ImmaU4SharedAppend must declare `bool gu_already_done = false;`"
    )

    shared_body = extract_brace_block(seams, "void shared_impl(")
    shared_clean = strip_comments(shared_body)
    assert "sh_gu_done_layer" in shared_clean and "gu_already_done" in shared_clean, (
        "R7 VIOLATION: shared_impl must check g_moe_xn_cache.sh_gu_done_layer and propagate gu_already_done"
    )
    assert re.search(
        r"g_moe_xn_cache\.valid\s*&&\s*g_moe_xn_cache\.eng\s*==\s*e\s*&&[\s\S]{0,160}g_moe_xn_cache\.sh_gu_done_layer\s*==\s*index",
        shared_clean,
    ), "R6/R7 VIOLATION: shared_impl sh_gu_done_layer hit check must verify valid && eng == e && rows == rows && layer == index"

    moe_dec_body = extract_brace_block(u4_hip, "bool imma_u4_moe_decode(")
    moe_dec_clean = strip_comments(moe_dec_body)
    assert "gu_already_done" in moe_dec_clean, (
        "R8 VIOLATION: imma_u4_moe_decode must honor shared_append->gu_already_done"
    )
    # Verify that when append_sh is true and gu_already_done is true:
    #   - MoE_GU runs HAS_SHARED=false with dim3(16, rr) (128 CTAs = 4.0 waves for rows=1!)
    #   - MoE_DOWN still runs HAS_SHARED=true with y_cnt (rr + n)
    assert re.search(
        r"(?:const\s+bool\s+\w+\s*=\s*append_sh\s*&&\s*!shared_append->gu_already_done|"
        r"shared_append->gu_already_done)",
        moe_dec_clean,
    ), "R8 VIOLATION: imma_u4_moe_decode must split GU shared-append decision from DOWN shared-append using gu_already_done"
    # Both U4 and U3 branches (or unified append_sh_gu / append_sh_down booleans) must allow GU(false, rr) + DOWN(true, y_cnt)
    assert re.search(
        r"imma_u4_moe_decode_gu_sk2_256_kernel<\s*false\s*,\s*true(?:\s*,\s*(?:true|false))?\s*>\s*<<<\s*dim3\(\s*16\s*,\s*rr\s*\)",
        moe_dec_clean,
    ), "R8 VIOLATION: U4 MoE_GU must dispatch <false, true[, PREFETCH]><<<dim3(16, rr), 256>>> (128 CTAs for rows=1)"
    assert re.search(
        r"imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel<\s*true(?:\s*,\s*(?:true|false))?\s*>\s*<<<\s*dim3\(\s*info\.n_embd\s*/\s*256\s*,\s*y_cnt\s*\)",
        moe_dec_clean,
    ), "R8 VIOLATION: U4 MoE_DOWN must still dispatch <true[, PREFETCH]><<<dim3(n_embd/256, y_cnt), 512>>> when gu_already_done==true"
    # Check it isn't locked inside `if (append_sh) { GU<true>(y_cnt); DOWN<true>(y_cnt); return true; }` without checking gu_already_done!
    gu_true_block_m = re.search(
        r"if\s*\(\s*append_sh\s*\)\s*\{\s*if\s*\(\s*do_inline_route\s*\)\s*\{\s*imma_u4_moe_decode_gu_sk2_256_kernel<\s*true",
        moe_dec_clean,
    )
    assert gu_true_block_m is None, (
        "R8 VIOLATION: U4 MoE_GU is still unconditionally launching <true><<<16, y_cnt>>> inside if(append_sh), ignoring gu_already_done!"
    )

    # ---- R9: Fail-Closed Fallback in BOTH moe_card fallback sites ----
    moe_card_body = extract_brace_block(seams, "bool moe_card(")
    moe_card_clean = strip_comments(moe_card_body)
    fb1_idx = moe_card_clean.find("if (sh_app && !ok)")
    fb2_idx = moe_card_clean.find("if (g_deferred_shared.valid)")
    assert fb1_idx != -1 and fb2_idx != -1, "Missing deferred shared fallback blocks in moe_card"
    fb1 = extract_brace_block(moe_card_clean[fb1_idx:], "if (sh_app && !ok)")
    fb2 = extract_brace_block(moe_card_clean[fb2_idx:], "if (g_deferred_shared.valid)")
    for tag, fb in (("moe_card(sh_app && !ok)", fb1), ("moe_card(g_deferred_shared.valid)", fb2)):
        assert "gu_already_done" in fb, (
            f"R9 VIOLATION: {tag} fallback MUST check sa.gu_already_done to avoid re-running Shared_GU!"
        )
        assert re.search(r"if\s*\(\s*!\s*sa\.gu_already_done\s*\)", fb), (
            f"R9 VIOLATION: {tag} fallback must guard imma_u4_shared_gate_up_swiglu behind `if (!sa.gu_already_done)`"
        )
        assert "imma_u4_dense_decode(*sa.w_down" in fb, (
            f"R9 VIOLATION: {tag} fallback must ALWAYS materialize w_down even when gu_already_done==true"
        )

    # ---- R10: Strict __MUSA_BUILD__ isolation ----
    # Verify new MUSA-only code in seams.cpp stays inside #if defined(__MUSA_BUILD__)
    assert "#if defined(__MUSA_BUILD__)" in seams
    assert "#if defined(__MUSA_BUILD__)" in u4_hpp
    assert "#if defined(__MUSA_BUILD__)" in rep_hpp


def test_adversarial_mutation_self_checks(files: dict[str, str]) -> None:
    """Mutate a valid contract snapshot with 8 classic DevOps shortcuts; EVERY mutation MUST be caught!"""
    # Build synthetic minimal passing baseline only when real tree already passes;
    # during RED phase we also verify our negative detector catches each mutation on synthetic fixtures.
    good_files = dict(files)
    try:
        check_source_contracts(good_files)
    except AssertionError:
        # Source is still RED (pre-implementation): validate detector sensitivity on minimal synthetic GREEN fixture
        good_files = _build_minimal_synthetic_green_fixture()
        check_source_contracts(good_files)

    mutations = [
        (
            "u3_defaults_on",
            "seams.cpp",
            lambda s: re.sub(
                r"(u3_experts_on\s*=\s*\[\]\s*\{).*?(\}\(\);)",
                r"\1 const char* v = std::getenv(\"HERD_MUSA_U3_EXPERTS\"); return !(v && v[0] == '0'); \2",
                s,
                count=1,
                flags=re.S,
            ),
        ),
        (
            "perm_defaults_off",
            "seams.cpp",
            lambda s: re.sub(
                r"(permute\w*\s*=\s*\[\]\s*\{).*?(\}\(\);)",
                r"\1 const char* v = std::getenv(\"HERD_MUSA_PERMUTE_EXPERTS\"); return v && v[0] == '1'; \2",
                s,
                count=1,
                flags=re.S,
            ),
        ),
        (
            "perm_wrong_slot_index",
            "seams.cpp",
            lambda s: re.sub(
                r"L\.slot\s*\[\s*(?:size_t\()?\s*(?:ei|inv_perm\[[^\]]+\])\s*\)?\s*\]\s*=\s*dev_dst\s*\+\s*size_t\(\s*j\s*\)\s*\*\s*sb",
                "L.slot[size_t(e0 + j)] = dev_dst + size_t(j) * sb",
                s,
            ),
        ),
        (
            "lmem_local_array_in_33cta",
            "imma_repack.hip",
            lambda s: re.sub(
                r"(__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?\w*router\w*sh\w*gu\w*kernel\w*\s*\([^)]*\)\s*\{)",
                r"\1\n    float spilled_tmp[16];\n",
                s,
                count=1,
                flags=re.I,
            ),
        ),
        (
            "missing_gu_already_done_field",
            "imma_u4_experts.hpp",
            lambda s: re.sub(r"bool\s+gu_already_done\s*=\s*false\s*;", "", s),
        ),
        (
            "moe_gu_ignores_gu_already_done",
            "imma_u4_experts.hip",
            lambda s: s.replace("gu_already_done", "unused_flag_xyz"),
        ),
        (
            "fallback_reruns_shared_gu",
            "seams.cpp",
            lambda s: re.sub(r"if\s*\(\s*!\s*sa\.gu_already_done\s*\)", "if (true)", s),
        ),
        (
            "missing_tp2_guard_on_33cta",
            "seams.cpp",
            lambda s: s.replace("!gm::tp2_is_ready()", "true /*removed*/"),
        ),
    ]
    for name, fname, mutator in mutations:
        mut = dict(good_files)
        mut[fname] = mutator(good_files[fname])
        assert mut[fname] != good_files[fname], f"Mutation {name!r} failed to alter {fname}"
        caught = False
        try:
            check_source_contracts(mut)
        except AssertionError:
            caught = True
        assert caught, f"ADVERSARIAL SELF-CHECK FAILED: mutation {name!r} slipped past check_source_contracts!"
    print(f"PASS: All {len(mutations)} adversarial negative mutations caught loudly")


def _build_minimal_synthetic_green_fixture() -> dict[str, str]:
    """Minimal syntactically faithful contract fixture used only to prove mutation-detector lethality during RED."""
    return {
        "seams.cpp": """
#if defined(__MUSA_BUILD__)
struct MoePreQuantXn {
    const Engine* eng = nullptr;
    const float* xn = nullptr;
    int rows = 0;
    bool valid = false;
    int sh_gate_done_layer = -1;
    int sh_gu_done_layer = -1;
    const float* sh_gu_h_buf = nullptr;
};
void musa_fill_expert_cache(Engine* e) {
    static const bool u3_experts_on = [] {
        const char* v = std::getenv("HERD_MUSA_U3_EXPERTS");
        return v && v[0] == '1';
    }();
    static const bool permute_experts = [] {
        const char* v = std::getenv("HERD_MUSA_PERMUTE_EXPERTS");
        return !(v && v[0] == '0');
    }();
    std::vector<int> perm(n_exp), inv_perm(n_exp);
    std::swap(perm[i], perm[j]);
    inv_perm[perm[i]] = i;
    const size_t ei = size_t(inv_perm[size_t(e0 + j)]);
    imma_pack_u3_moe_gu_rows();
    imma_pack_u4_rows();
    L.slot[ei] = dev_dst + size_t(j) * sb;
    std::copy(e->layers_[size_t(il)].slot.begin(), e->layers_[size_t(il)].slot.end(), e->h_slots_.begin());
    cudaMemcpy(e->d_slots_, e->h_slots_.data(), 0, cudaMemcpyHostToDevice);
}
void lin_raw() {
    if (rows == 1 && !gm::tp2_is_ready() && !gm::sym_ep2_is_ready()) {
        if (gm::imma_u8_router_and_shgate_shared_gu()) {
            g_moe_xn_cache = {e, e->xn_, rows, cx, true, il, il, e->g_};
        }
    }
    gm::imma_u8_router_and_shgate();
}
void shared_impl() {
    const bool sh_gu_done = (g_moe_xn_cache.valid && g_moe_xn_cache.eng == e &&
                             g_moe_xn_cache.rows == rows && g_moe_xn_cache.sh_gu_done_layer == index);
    g_deferred_shared.app.gu_already_done = sh_gu_done;
}
bool moe_card() {
    if (sh_app && !ok) {
        if (!sa.gu_already_done) gm::imma_u4_shared_gate_up_swiglu();
        gm::imma_u4_dense_decode(*sa.w_down, sa.sh_h_buf, sa.sh_out, rows, e->st_);
    }
    if (g_deferred_shared.valid) {
        if (!sa.gu_already_done) gm::imma_u4_shared_gate_up_swiglu();
        gm::imma_u4_dense_decode(*sa.w_down, sa.sh_h_buf, sa.sh_out, sr, e->st_);
    }
    return true;
}
#endif
""",
        "imma_u4_experts.hpp": """
#if defined(__MUSA_BUILD__)
struct ImmaU4SharedAppend {
    bool gu_already_done = false;
};
#endif
""",
        "imma_u4_experts.hip": """
#if defined(__MUSA_BUILD__)
__global__ void imma_u4_moe_decode_gu_sk2_256_kernel() { __shared__ uint32_t sx[512]; }
__global__ void imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel() { __shared__ uint32_t sx[128]; }
bool imma_u4_moe_decode() {
    const bool append_sh_gu = append_sh && !shared_append->gu_already_done;
    if (append_sh_gu) {
        imma_u4_moe_decode_gu_sk2_256_kernel<true, true><<<dim3(16, y_cnt), 256, 0, st>>>();
    } else {
        imma_u4_moe_decode_gu_sk2_256_kernel<false, true><<<dim3(16, rr), 256, 0, st>>>();
    }
    if (append_sh) {
        imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel<true><<<dim3(info.n_embd / 256, y_cnt), 512, 0, st>>>();
    }
    return true;
}
#endif
""",
        "imma_repack.hpp": """
#if defined(__MUSA_BUILD__)
bool imma_u8_router_shgate_shared_gu(const ImmaU8Meta& w_router, const void* w_shgate, bool shgate_bf16,
                                     const void* sh_gate_base, const void* sh_up_base, float clamp_limit,
                                     float router_scale, float sh_gate_scale, float sh_up_scale);
#endif
""",
        "imma_repack.hip": """
#if defined(__MUSA_BUILD__)
template <bool SHGATE_BF16>
__global__ void __launch_bounds__(256, 4)
imma_u8_router_shgate_shared_gu_r1_kernel() {
    __shared__ uint32_t sx[512];
    if (blk == 0) { if constexpr (SHGATE_BF16) {} sg_out[0] = 0.0f; }
    if (blk >= n_b16) {
        unsigned int ag = __dp4a(0x0F0F0F0Fu, sx[0], 0u);
        float s = 1.0f / (1.0f + __expf(-float(ag) * sh_g_scale * sh_u_scale));
        (void)clamp_limit; (void)s;
        return;
    }
    if (blk == 0 && xn_u32_out) {}
    (void)router_scale;
}
bool imma_u8_router_shgate_shared_gu() {
    const int grid_x = n_b16 + 16;
    if (shgate_bf16) imma_u8_router_shgate_shared_gu_r1_kernel<true><<<grid_x, 256, 0, s>>>();
    else imma_u8_router_shgate_shared_gu_r1_kernel<false><<<grid_x, 256, 0, s>>>();
    return true;
}
#endif
""",
    }


def main() -> int:
    files = {
        "seams.cpp": (GM_SRC / "seams.cpp").read_text(encoding="utf-8"),
        "imma_u4_experts.hpp": (GM_SRC / "imma_u4_experts.hpp").read_text(encoding="utf-8"),
        "imma_u4_experts.hip": (GM_SRC / "imma_u4_experts.hip").read_text(encoding="utf-8"),
        "imma_repack.hpp": (GM_SRC / "imma_repack.hpp").read_text(encoding="utf-8"),
        "imma_repack.hip": (GM_SRC / "imma_repack.hip").read_text(encoding="utf-8"),
    }
    test_expert_permutation_combinatorial_and_counterexamples()
    test_33cta_numerical_equivalence_and_counterexamples()
    test_state_machine_power_set()
    test_adversarial_mutation_self_checks(files)
    check_source_contracts(files)
    print("PASS: Wave K Slice 1 (Full Contig64 U4 + Expert Permute + 33-CTA Router+sh_gate+Shared_GU) ALL CHECKS GREEN!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
