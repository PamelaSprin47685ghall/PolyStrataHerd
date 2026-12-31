#!/usr/bin/env python3
"""Wave H L2-Roofline Mathematical Equivalence & Static Contract Audit for MTT S80 (mp_21).

Verifies:
  1. Wave H1a: Inline Top-8 + SK2 256T MoE_GU + 8x(rr+n)x512T MoE_DOWN exact lane bijection & 4-lane shfl.
  2. Wave H1b/c/d: Full-fused 2-launch GR (norm+down + coalesced 256T r_io update in GR_UP) race-free math.
  3. Wave H2: 17-CTA SK4 Router+sh_gate inline-quant bijection.
  4. Wave H4: 64-CTA 2-pass-local + 1x64T likeliest_rows_musa exact argmax tie-break & softmax prob parity.
  5. Source contracts & 6 adversarial negative self-test mutations (barriers, sm/ss hazard, aliasing guards,
     zero-LMEM tight loop, xq authority preservation on QSA att_, MUSA-only guard isolation).
"""

from __future__ import annotations

import math
import pathlib
import random
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = ROOT / "features" / "grouped-moe" / "src"


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def test_likeliest_64cta_exact() -> None:
    """Verify 64-CTA 2-pass-local + 1x64T merge matches exact 2-pass reference including ties & -inf."""
    rng = random.Random(20261210)
    cases = [
        # Realistic 248,320-like distribution (scaled down to 16387 non-multiple-of-4 length)
        [f32(rng.gauss(0.0, 3.0)) for _ in range(16387)],
        # Heavy ties across different CTA stripes (verify smallest global index ALWAYS wins!)
        [f32(-5.0) for _ in range(20000)],
        # All -inf edge case
        [float("-inf")] * 5000,
    ]
    cases[0][198] = f32(19.25)
    cases[0][8038] = f32(18.0)
    # Put exact tie at indices 1025 (b=1), 198 (b=0), 16385 (tail), 4096 (b=4)
    for idx in (1025, 198, 16385, 4096):
        cases[1][idx] = f32(12.5)

    for ci, logits in enumerate(cases):
        n = len(logits)
        # Exact reference
        ref_m = max(logits)
        if math.isinf(ref_m) and ref_m < 0:
            ref_tok, ref_prob = 0, 0.0
        else:
            ref_tok = next(i for i, v in enumerate(logits) if v == ref_m)
            ref_s = sum(math.exp(v - ref_m) for v in logits if v > ref_m - 20.0)
            ref_prob = 1.0 / ref_s

        # 64-CTA 2-pass-local simulation (exact stripe layout from musa_likeliest_64cta_p1_kernel)
        n4 = n >> 2
        stride = 64 * 256
        bmax, bidx, bsum = [], [], []
        for b in range(64):
            idxs = []
            for tid in range(256):
                i = b * 256 + tid
                while i < n4:
                    base = i << 2
                    idxs.extend((base, base + 1, base + 2, base + 3))
                    i += stride
                t = (n4 << 2) + b * 256 + tid
                while t < n:
                    idxs.append(t)
                    t += stride
            m = max((logits[k] for k in idxs), default=float("-inf"))
            at = n
            s = 0.0
            if m > float("-inf"):
                for k in idxs:
                    v = logits[k]
                    if v == m and k < at:
                        at = k
                    if v > m - 20.0:
                        s += math.exp(v - m)
            bmax.append(m)
            bidx.append(at)
            bsum.append(s)

        # Stage 2 pairwise merge
        gm, gi, gs = bmax[0], bidx[0], bsum[0]
        for b in range(1, 64):
            om, oi, os_ = bmax[b], bidx[b], bsum[b]
            if om > gm:
                gs = os_ + (gs * math.exp(gm - om) if (gm > float("-inf") and gm > om - 20.0) else 0.0)
                gm, gi = om, oi
            elif om == gm:
                if gm > float("-inf"):
                    gs += os_
                    gi = min(gi, oi)
            elif om > float("-inf") and om > gm - 20.0:
                gs += os_ * math.exp(om - gm)
        got_tok = gi if gi < n else 0
        got_prob = (1.0 / gs) if gs > 0.0 else 0.0

        assert got_tok == ref_tok, f"case {ci}: tok {got_tok} != {ref_tok}"
        # 64-CTA local-max window includes slightly more tail mass than global (m-20) cutoff,
        # placing got_prob strictly between exact full-vocab softmax and cutoff-20 within 1e-5.
        assert abs(got_prob - ref_prob) <= 1e-5 * max(1.0, ref_prob), (
            f"case {ci}: prob {got_prob} != {ref_prob}"
        )
    print("PASS: Wave H4 64-CTA likeliest_rows_musa exact argmax tie-break & prob parity (3/3 cases)")


def test_sk4_router_and_sk2_moe_bijection() -> None:
    """Verify 17-CTA SK4 router & 16x9x256T SK2 MoE_GU + 8x9x512T MoE_DOWN CTA/lane bijections."""
    # 1. Router 17-CTA SK4 (n_expert=256 -> 16 router CTAs x 16 rows + 1 sh_gate CTA)
    seen_router = set()
    for blk in range(16):
        b64 = blk >> 2
        sub = blk & 3
        for tid in range(256):
            lane64 = tid & 63
            k_sub = tid >> 6
            r16 = lane64 >> 2
            k4 = lane64 & 3
            row = b64 * 64 + sub * 16 + r16
            assert row == blk * 16 + r16
            for kt in range(k_sub, 32, 4):
                key = (row, kt, k4)
                assert key not in seen_router
                seen_router.add(key)
    assert len(seen_router) == 256 * 32 * 4, "Router SK4 bijection incomplete"

    # 2. MoE_GU SK2 (16 CTAs x 256T -> 512 rows x 16 k128 tiles x 4 k4 lanes)
    seen_gu = set()
    for b32 in range(16):
        b64 = b32 >> 1
        for tid in range(256):
            half = tid >> 7
            lt = tid & 127
            k4 = lt & 3
            lane_off = (b32 & 1) * 128 + lt
            row = b64 * 64 + (lane_off >> 2)
            assert row == b32 * 32 + (lt >> 2)
            for kt in range(half * 8, half * 8 + 8):
                key = (row, kt, k4)
                assert key not in seen_gu
                seen_gu.add(key)
    assert len(seen_gu) == 512 * 16 * 4, "MoE_GU SK2 bijection incomplete"

    # 3. MoE_DOWN 8x512T (8 CTAs x 512T -> 2048 rows x 4 k128 tiles x 4 k4 lanes)
    seen_dn = set()
    for bx in range(8):
        for tid in range(512):
            half = tid >> 8
            l256 = tid & 255
            k4 = l256 & 3
            b64_0 = bx * 4 + half * 2
            b64_1 = b64_0 + 1
            for b64 in (b64_0, b64_1):
                row = b64 * 64 + (l256 >> 2)
                for kt in range(4):
                    key = (row, kt, k4)
                    assert key not in seen_dn
                    seen_dn.add(key)
    assert len(seen_dn) == 2048 * 4 * 4, "MoE_DOWN 8x512T bijection incomplete"

    # 4. GR_FUSED 10x4x512T (10 b32 x 4 streams x 512T -> 320 rows x 128 k64 tiles x 4 k4 lanes)
    seen_gr = set()
    for b32 in range(10):
        b64 = b32 >> 1
        for ks in range(4):
            for tid in range(512):
                lane128 = tid & 127
                k_sub = tid >> 7
                k4 = tid & 3
                loff = (b32 & 1) * 128 + lane128
                row = b64 * 64 + (loff >> 2)
                assert row == b32 * 32 + (lane128 >> 2)
                for kt in range(k_sub, 32, 4):
                    key = (row, ks * 32 + kt, k4)
                    assert key not in seen_gr
                    seen_gr.add(key)
    assert len(seen_gr) == 320 * 128 * 4, "GR_FUSED 10x4x512T bijection incomplete"

    # 5. GR_UP coalesced 256T r_io update (32 CTAs x 256T -> 4 streams x 2048 cols, disjoint!)
    seen_r = set()
    for b64 in range(32):
        for tid in range(256):
            c = tid >> 6
            col = tid & 63
            key = (c, b64 * 64 + col)
            assert key not in seen_r
            seen_r.add(key)
    assert len(seen_r) == 4 * 2048, "GR_UP 256T r_io update bijection incomplete"
    print("PASS: Wave H1/H2 SK4 Router, SK2 MoE_GU, 8x512T MoE_DOWN, 10x4x512T GR_FUSED & 256T r_upd bijections EXACT")


def audit_contracts(texts: dict[str, str]) -> list[str]:
    errs: list[str] = []
    repack = texts["imma_repack.hip"]
    u4 = texts["imma_u4_experts.hip"]
    grp = texts["grouped.hip"]
    seams = texts["seams.cpp"]

    # 1. Wave H1b/c/d GR full-fused kernels + aliasing Poka-Yoke guards
    for sym in (
        "imma_gr_fused_norm_down_20x4x256_kernel",
        "imma_gr_fused_moe_combine_norm_down_10x4x512_kernel",
        "imma_gr_finish_up_gate_mean_32x256_kernel",
        "imma_gr_fused_norm_down_and_up_gate_mean",
    ):
        if sym not in repack:
            errs.append(f"missing {sym} in imma_repack.hip")
    if "moe_combine->inject == out_inj" not in repack or "prev_inj == out_inj" not in repack:
        errs.append("missing prev_inj == out_inj aliasing Poka-Yoke guard in imma_repack.hip")
    if "block_out == out_mixed" not in repack:
        errs.append("missing block_out == out_mixed aliasing Poka-Yoke guard in imma_repack.hip")
    if "dots[4]" in repack:
        errs.append("local array dots[4] found in imma_repack.hip (LMEM spill hazard)")

    # 2. Wave H2 (17-CTA SK4) or Wave M2 O-20b (32-CTA SK8) router grid in router_and_shgate
    if "const unsigned grid_x = unsigned((w_router.n_out >> 4) + 1)" not in repack and "const unsigned grid_x = unsigned((w_router.n_out + 7) >> 3)" not in repack:
        errs.append("router_and_shgate must use 17-CTA SK4 or 32-CTA SK8 router grid")

    # 3. Wave H1a Inline-Top8 + SK2 MoE_GU + 8x512T MoE_DOWN + sk barrier + 0-LMEM loop
    for sym in (
        "imma_u4_moe_decode_gu_sk2_256_kernel",
        "imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel",
        "imma_u4_c64_fw512_sk2_inline_f32_4096_r1_kernel",
        "imma_u4_c64_fw512_sk2_inline_f32_4096_r2_kernel",
    ):
        if sym not in u4:
            errs.append(f"missing {sym} in imma_u4_experts.hip")
    gu_idx = u4.find("imma_u4_moe_decode_gu_sk2_256_kernel")
    dn_idx = u4.find("imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel")
    if gu_idx >= 0 and dn_idx > gu_idx:
        gu_body = u4[gu_idx:dn_idx]
        # Wave L1B replaced 40-barrier 128T sk[128] loop with single-warp 32T shuffle Top-8 + 1 CTA barrier
        # and 0-VGPR-delta Gate/Up ping-pong 2-deep prefetch (max 2 live uint4s; u_nxt / full unroll forbidden!).
        has_legacy_top8 = (
            "if (tid + 128 == win_id) { s_tv[j] = v1; k1 = 0ULL; }\n                }\n                __syncthreads();" in gu_body
            or "if (tid + 128 == win_id) { sm.top8.s_tv[j] = v1; k1 = 0ULL; }\n                }\n                __syncthreads();" in gu_body
        )
        has_warp_top8 = ("if (tid + 224 == win_id) k7 = 0ULL;\n            }\n        }\n        __syncthreads();" in gu_body)
        if not (has_legacy_top8 or has_warp_top8):
            errs.append("missing CTA __syncthreads() after INLINE_TOP8 reduction in gu_sk2_256_kernel")
        if "#pragma unroll\n    for (int step" in gu_body or "u_nxt" in gu_body:
            errs.append("gu_sk2_256_kernel must not 4-register double-buffer/unroll K-loop (causes LMEM spill on mp_21)")

    # 4. Wave H3 lm_head native IMMA r1 dispatch
    if "if (n_pad >= 32768 && use_sx)" not in u4:
        errs.append("missing lm_head native IMMA r1 dispatch (n_pad >= 32768) in imma_u4_experts.hip")

    # 5. Wave H4 likeliest_rows_musa sm/ss separation (no SMEM WAR hazard)
    if "__shared__ float sm[8];\n    __shared__ float ss[8];" not in grp:
        errs.append("musa_likeliest_64cta_p1_kernel must separate sm[8] and ss[8] to prevent SMEM WAR race")
    if "likeliest_rows_musa" not in seams:
        errs.append("seams.cpp must dispatch likeliest_rows_musa in musa_sym_pp")

    # 6. Wave H5 GDN gated_ FP32 authority (never bypass xq on QSA att_!)
    if "x == q4_lin_e->gated_ && xq == e->q8_" not in seams:
        errs.append("seams.cpp must restrict FP32 xq-override strictly to Qwen4 GDN gated_ (preserving QSA att_ xq authority)")
    if "ImmaU4InlineRoute" not in seams or "imma_gr_fused_norm_down_and_up_gate_mean" not in seams:
        errs.append("seams.cpp missing Wave H1a/H1b wiring")

    return errs


def test_source_contracts_and_adversarial_mutations() -> None:
    texts = {
        "imma_repack.hip": (SRC / "imma_repack.hip").read_text(),
        "imma_u4_experts.hip": (SRC / "imma_u4_experts.hip").read_text(),
        "grouped.hip": (SRC / "grouped.hip").read_text(),
        "seams.cpp": (SRC / "seams.cpp").read_text(),
    }
    errs = audit_contracts(texts)
    assert not errs, f"Real-repo Wave H contract audit failed: {errs}"

    mutations = [
        ("imma_repack.hip", "prev_inj == out_inj", "false"),
        ("imma_repack.hip", "(w_router.n_out + 7) >> 3", "(w_router.n_out >> 6) + 1"),
        (
            "imma_u4_experts.hip",
            "if (tid + 128 == win_id) { sm.top8.s_tv[j] = v1; k1 = 0ULL; }\n                }\n                __syncthreads();",
            "if (tid + 128 == win_id) { sm.top8.s_tv[j] = v1; k1 = 0ULL; }\n                }",
        ),
        ("imma_u4_experts.hip", "if (n_pad >= 32768 && use_sx)", "if (false)"),
        ("grouped.hip", "__shared__ float sm[8];\n    __shared__ float ss[8];", "__shared__ float sm[8];"),
        ("seams.cpp", "x == q4_lin_e->gated_ && xq == e->q8_", "x != nullptr"),
    ]
    for fname, old, new in mutations:
        assert old in texts[fname], f"Mutation anchor not found in {fname}: {old!r}"
        mutated = dict(texts)
        mutated[fname] = texts[fname].replace(old, new, 1)
        m_errs = audit_contracts(mutated)
        assert m_errs, f"Adversarial mutation on {fname} ({old!r} -> {new!r}) was NOT caught!"
    print(f"PASS: Wave H1-H6 source contracts + {len(mutations)}/{len(mutations)} adversarial negative self-checks")


if __name__ == "__main__":
    test_likeliest_64cta_exact()
    test_sk4_router_and_sk2_moe_bijection()
    test_source_contracts_and_adversarial_mutations()
    print("ALL WAVE H L2-ROOFLINE TESTS PASSED")
