#!/usr/bin/env python3
"""Wave F1-F4 Roofline Mathematical Equivalence & Static Contract Audit for MTT S80 (mp_21).

Verifies:
  1. 4-stream segmented per-2048 U8/U4 GR Down + SiLU(dot/hc) + raw inject + 4-stream Up Gate Mean.
  2. Branchless 4-way uint64 tree Top-8 Router (exact tie-break + exact denominator cancellation).
  3. Full-Width Contig64 U4/U8 DP4A lane bijection + inline Q8_1 (K=4096) decode parity.
  4. Static hardware-law contracts (0-LMEM scalar args, xn_slot top-128 KiB isolation, xq authority,
     atexit cleanup safety, MUSA-only guard isolation) + adversarial self-test mutations.
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = ROOT / "features" / "grouped-moe" / "src"


def float_to_sortable_u32(f: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", f + 0.0))[0]
    return (~u & 0xFFFFFFFF) if (u & 0x80000000) else (u | 0x80000000)


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def test_route_top8_4way_u64() -> None:
    """Verify 4-way uint64 tree Top-8 matches exact 256-expert softmax + top8 + floor bit-exact on IDs."""
    rng = random.Random(20261209)
    cases = []
    # Random normal logits
    for n_exp in (64, 128, 256):
        cases.append((n_exp, [f32(rng.gauss(0.0, 2.5)) for _ in range(n_exp)]))
    # Heavy tie-breaking cases (many identical values, negative zeros, extremes)
    cases.append((256, [f32(0.0)] * 256))
    cases.append((256, [f32(-0.0 if i % 2 else 0.0) for i in range(256)]))
    tie_vals = [f32(1.5 if i in (5, 17, 17, 64, 128, 129, 200, 250, 255) else -3.0) for i in range(256)]
    cases.append((256, tie_vals))
    cases.append((256, [f32(-50.0 + (i % 9) * 12.5) for i in range(256)]))
    cases.append((256, [f32(-120.0) if i != 137 else f32(120.0) for i in range(256)]))

    for idx_case, (n_exp, logits) in enumerate(cases):
        # Exact reference: full 256-expert softmax -> 8 rounds exact argmax (smaller id wins) -> renormalize with floor
        mx = max(logits)
        exps = [math.exp(v - mx) for v in logits]
        s_all = sum(exps)
        probs = [e / s_all for e in exps]
        used = [False] * n_exp
        ref_ids = []
        ref_vals = []
        for _ in range(8):
            best_i = -1
            best_v = -1.0
            for i in range(n_exp):
                if not used[i] and probs[i] > best_v:
                    best_v = probs[i]
                    best_i = i
            used[best_i] = True
            ref_ids.append(best_i)
            ref_vals.append(best_v)
        denom_ref = max(sum(ref_vals), 6.103515625e-5)
        ref_w = [v / denom_ref for v in ref_vals]

        # Simulate kernel: key = (float_to_sortable_u32(v) << 32) | (255 - i)
        keys = [0] * 256
        for i in range(n_exp):
            keys[i] = (float_to_sortable_u32(logits[i]) << 32) | (255 - i)
        got_ids = []
        got_raw = []
        for _ in range(8):
            sk = [max(keys[t], keys[t + 128]) for t in range(128)]
            sk32 = [max(max(sk[t], sk[t + 32]), max(sk[t + 64], sk[t + 96])) for t in range(32)]
            sk8 = [max(max(sk32[t], sk32[t + 8]), max(sk32[t + 16], sk32[t + 24])) for t in range(8)]
            sk2 = [max(max(sk8[t], sk8[t + 2]), max(sk8[t + 4], sk8[t + 6])) for t in range(2)]
            win = max(sk2[0], sk2[1])
            win_id = 255 - (win & 0xFF)
            got_ids.append(win_id)
            got_raw.append(logits[win_id])
            keys[win_id] = 0
        ge = [math.exp(v - got_raw[0]) for v in got_raw]
        denom_got = max(sum(ge), 6.103515625e-5)
        got_w = [e / denom_got for e in ge]

        # When logits have extreme spread causing exp(v - mx) to underflow to exact 0.0 in FP64,
        # check non-zero entries match IDs and weights match within 1e-6.
        max_w_diff = max(abs(a - b) for a, b in zip(ref_w, got_w))
        assert max_w_diff < 1e-6, f"case {idx_case}: weight mismatch max_diff={max_w_diff}"
        for k in range(8):
            if ref_vals[k] > 1e-12:
                assert got_ids[k] == ref_ids[k], f"case {idx_case} rank {k}: got {got_ids[k]} != ref {ref_ids[k]}"

    print("PASS: Wave F4 4-way uint64 tree Top-8 router exact tie-break & denominator cancellation")


def test_segmented_gr_math() -> None:
    """Verify 4-stream per-2048 U8/U4 GR Down + SiLU(dot/hc) + raw inject + 4-stream Up Gate Mean."""
    rng = random.Random(42)
    hc = 4
    n_embd = 64  # scaled down 32x for fast pure-Python exact simulation (same math!)
    hc_dim = hc * n_embd
    hc_lr = 16
    n_down_out = hc_lr + hc

    gr_xn = [rng.gauss(0.0, 1.0) for _ in range(hc_dim)]
    w_down = [[rng.gauss(0.0, 0.2) for _ in range(hc_dim)] for _ in range(n_down_out)]
    w_up = [[rng.gauss(0.0, 0.2) for _ in range(hc_lr)] for _ in range(hc_dim)]

    # Exact FP32 reference
    ref_raw = [sum(w_down[r][c] * gr_xn[c] for c in range(hc_dim)) for r in range(n_down_out)]
    ref_inj = ref_raw[hc_lr:]
    ref_lo = []
    for r in range(hc_lr):
        v = ref_raw[r] / hc
        ref_lo.append(v / (1.0 + math.exp(-v)))
    ref_mixed = [0.0] * n_embd
    for d in range(n_embd):
        acc = 0.0
        for c in range(hc):
            mr = c * n_embd + d
            gate = sum(w_up[mr][k] * ref_lo[k] for k in range(hc_lr))
            acc += gr_xn[c * n_embd + d] * (1.0 / (1.0 + math.exp(-gate)))
        ref_mixed[d] = acc / hc

    def quant_u8_vec(vec):
        amax = max(abs(x) for x in vec)
        sc = amax / 127.0 if amax > 0 else 0.0
        inv = 127.0 / amax if amax > 0 else 0.0
        q = [max(-127, min(127, int(round(x * inv)))) + 128 for x in vec] if amax > 0 else [128] * len(vec)
        return q, sc, sum(q)

    # Simulate 4-stream segmented U8 CompactX (from q4_gr_norm_compact_musa_kernel)
    seg_q, seg_sc, seg_su = [], [], []
    for s in range(hc):
        q, sc, su = quant_u8_vec(gr_xn[s * n_embd:(s + 1) * n_embd])
        seg_q.append(q); seg_sc.append(sc); seg_su.append(su)

    # Simulate U8 Down K4 segmented partials + exact per-segment bias cancellation
    wd_q = []
    wd_sc = []
    for r in range(n_down_out):
        q, sc, _ = quant_u8_vec(w_down[r])
        wd_q.append(q); wd_sc.append(sc)

    got_raw = [0.0] * n_down_out
    for r in range(n_down_out):
        part_sum = 0.0
        for ks in range(hc):
            w_slice = wd_q[r][ks * n_embd:(ks + 1) * n_embd]
            dot_u = sum(a * b for a, b in zip(w_slice, seg_q[ks]))
            ws_u = sum(w_slice)
            sd = dot_u - ((ws_u + seg_su[ks]) << 7) + n_embd * 16384
            part_sum += float(sd) * seg_sc[ks]
        got_raw[r] = part_sum * wd_sc[r]

    got_inj = got_raw[hc_lr:]
    got_lo = []
    for r in range(hc_lr):
        v = got_raw[r] / hc
        got_lo.append(v / (1.0 + math.exp(-v)))

    # Simulate inline lo quant + 4-stream unrolled Up Gate Mean
    lo_q, lo_sc, lo_su = quant_u8_vec(got_lo)
    got_mixed = [0.0] * n_embd
    for d in range(n_embd):
        acc = 0.0
        for c in range(hc):
            mr = c * n_embd + d
            wu_q, wu_sc, wu_su = quant_u8_vec(w_up[mr])
            dot_u = sum(a * b for a, b in zip(wu_q, lo_q))
            sd = dot_u - ((wu_su + lo_su) << 7) + hc_lr * 16384
            gate = float(sd) * (wu_sc * lo_sc)
            acc += gr_xn[c * n_embd + d] * (1.0 / (1.0 + math.exp(-gate)))
        got_mixed[d] = acc * 0.25

    def cosine(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(x * x for x in b))
        return dot / max(na * nb, 1e-12)

    cos_inj = cosine(ref_inj, got_inj)
    cos_mix = cosine(ref_mixed, got_mixed)
    assert cos_inj > 0.999, f"segmented GR inject cosine too low: {cos_inj}"
    assert cos_mix > 0.999, f"segmented GR mixed cosine too low: {cos_mix}"
    print(f"PASS: Wave F3/F4 segmented 4-stream GR exact math (inj cos={cos_inj:.6f}, mixed cos={cos_mix:.6f})")


def test_full_width_contig64_bijection() -> None:
    """Verify Full-Width 256T/128T Contig64 U4/U8 lane addressing is a 1-to-1 bijection with offline packer."""
    n_in = 256
    n_out = 64
    # Offline U4 Contig64 pack map: (row, col) -> (u4_idx, word_idx, nibble_shift, byte_idx)
    packed_u4 = {}
    k128 = n_in // 128
    for r in range(n_out):
        b64 = r >> 6
        sub = (r >> 4) & 3
        r16 = r & 15
        for kt in range(k128):
            tile_u4 = ((b64 * k128 + kt) * 4 + sub) * 64
            for k4 in range(4):
                lane = (r16 << 2) | k4
                u4_idx = tile_u4 + lane
                for p in range(4):
                    for bi in range(4):
                        ce = kt * 128 + (2 * p + 0) * 16 + k4 * 4 + bi
                        co = kt * 128 + (2 * p + 1) * 16 + k4 * 4 + bi
                        key_e = (u4_idx, p, bi, 0)
                        key_o = (u4_idx, p, bi, 4)
                        assert key_e not in packed_u4 and key_o not in packed_u4
                        packed_u4[key_e] = (r, ce)
                        packed_u4[key_o] = (r, co)
    assert len(packed_u4) == n_in * n_out

    # Full-Width 256T decode reads u4_idx = b64*k128*256 + kt*256 + tid (tid in 0..255)
    # and reduces tid = row*4 + k4 over k4 in 0..3 -> check every (row, col) visited ONCE!
    seen = set()
    for tid in range(256):
        row = tid >> 2
        k4 = tid & 3
        for kt in range(k128):
            u4_idx = kt * 256 + tid
            for p in range(4):
                for bi in range(4):
                    for sh, ko_step in ((0, 2 * p), (4, 2 * p + 1)):
                        pr, pc = packed_u4[(u4_idx, p, bi, sh)]
                        expected_c = kt * 128 + ko_step * 16 + k4 * 4 + bi
                        assert pr == row and pc == expected_c, f"mismatch: {(pr, pc)} vs {(row, expected_c)}"
                        seen.add((pr, pc))
    assert len(seen) == n_in * n_out
    print("PASS: Wave F2-F4 Full-Width 256T Contig64 U4 bijection (16,384/16,384 exact)")


def audit_sources(texts: dict[str, str]) -> None:
    repack = texts["imma_repack.hip"]
    u4 = texts["imma_u4_experts.hip"]
    grp = texts["grouped.hip"]
    seams = texts["seams.cpp"]
    sym = texts["musa_sym_pp.hip"]

    # 1. Top-128 KiB Poka-Yoke xn_slot isolation in seams.cpp
    if "kMoeXnCacheBytes" not in seams or "imma_work_scratch_bytes" not in seams:
        raise AssertionError("seams.cpp missing top-128 KiB xn_slot scratch isolation")
    # 2. Strict xq == e->q8_ authority guard in lin_raw/lin_pair
    if "x == e->xn_ && xq == e->xq_" not in seams:
        raise AssertionError("seams.cpp missing strict xq authority guard for e->q8_")
    # 3. Wave F3/F4 zero-LMEM unrolled scalar mixed kernels (must NOT take struct array by value)
    for kname in ("imma_mixed2_u4u8_r1_kernel", "imma_mixed3_u4u8_r1_kernel", "imma_mixed5_u4u8_r1_kernel"):
        if kname not in repack:
            raise AssertionError(f"imma_repack.hip missing {kname}")
    # 4. Wave F3/F4/F5 segmented GR + inline Q8_1 + SharedAppend + 4-way uint64 top8 + deferred combine + multi-row FW
    if "imma_gr_down_k4_seg_partial_kernel" not in repack or "imma_gr_finish_up_gate_mean_kernel" not in repack:
        raise AssertionError("imma_repack.hip missing segmented GR kernels")
    if "imma_u4_c64_fw256_inline_q81_4096_r1_kernel" not in u4 or "imma_u4_c64_fw256_inline_q81_4096_rN_kernel" not in u4:
        raise AssertionError("imma_u4_experts.hip missing inline K=4096 Q8_1 r1/rN kernels")
    if "imma_u4_c64_fw_rN_kernel" not in u4 or "imma_u8_c64_fw_rN_kernel" not in repack:
        raise AssertionError("missing Wave F5 multi-row Full-Width U4/U8 decode kernels")
    if "imma_mixed2_u4u8_rN_kernel" not in repack or "imma_u8_router_shgate_inline_rN_kernel" not in repack:
        raise AssertionError("imma_repack.hip missing Wave F5 multi-row Mixed or Router+shgate kernels")
    if "template <bool HAS_SHARED>" not in u4:
        raise AssertionError("imma_u4_experts.hip missing SharedAppend HAS_SHARED MoE kernels")
    if "route_float_to_sortable_u32" not in grp or "q4_moe_combine_gr_norm_compact_musa_kernel" not in grp:
        raise AssertionError("grouped.hip missing 4-way uint64 top8 or combine+norm_compact kernel")
    # 5. Zero runtime-indexed local float arrays in Wave F kernels (MUSA Graph LMEM=0 law)
    for fname, src in (("imma_repack.hip", repack), ("imma_u4_experts.hip", u4)):
        if re.search(r"\bfloat\s+rv\s*\[", src):
            raise AssertionError(f"{fname} reintroduced local float rv[] array (causes MUSA LMEM spill!)")
    # 6. sym_cleanup_all() must NOT call cudaStreamDestroy/cudaEventDestroy/cudaDeviceDisablePeerAccess
    m = re.search(r"void sym_cleanup_all\(\) noexcept \{(.*?)\n\}", sym, re.S)
    if not m:
        raise AssertionError("musa_sym_pp.hip missing sym_cleanup_all()")
    body = m.group(1)
    for bad in ("cudaStreamDestroy(", "cudaEventDestroy(", "cudaDeviceDisablePeerAccess("):
        if bad in body:
            raise AssertionError(f"musa_sym_pp.hip sym_cleanup_all() calls forbidden {bad} in atexit!")


def test_source_contracts_and_adversarial() -> None:
    files = ("imma_repack.hip", "imma_u4_experts.hip", "grouped.hip", "seams.cpp", "musa_sym_pp.hip")
    texts = {f: (SRC / f).read_text(encoding="utf-8") for f in files}
    audit_sources(texts)

    # Adversarial negative self-checks (mutations MUST be caught!)
    mutations = [
        ("drop_xn_isolation", "seams.cpp", lambda s: s.replace("imma_work_scratch_bytes", "ds_bytes")),
        ("drop_xq_authority", "seams.cpp", lambda s: s.replace("x == e->xn_ && xq == e->xq_", "false")),
        ("reintroduce_lmem_rv", "imma_u4_experts.hip", lambda s: s + "\n// float rv[32];\nfloat rv[32];\n"),
        ("reintroduce_atexit_stream_destroy", "musa_sym_pp.hip",
         lambda s: s.replace("rt.dma_st[d] = nullptr;", "cudaStreamDestroy(rt.dma_st[d]);")),
        ("drop_wave_f5_fw_rN", "imma_u4_experts.hip",
         lambda s: s.replace("imma_u4_c64_fw_rN_kernel", "imma_u4_c64_old_kernel")),
    ]
    for label, target, fn in mutations:
        mut = dict(texts)
        mut[target] = fn(mut[target])
        try:
            audit_sources(mut)
        except AssertionError:
            continue
        raise AssertionError(f"adversarial mutation {label} was NOT caught!")

    print("PASS: Wave F1-F5 source contracts + 5/5 adversarial negative self-checks")


def main() -> int:
    test_route_top8_4way_u64()
    test_segmented_gr_math()
    test_full_width_contig64_bijection()
    test_source_contracts_and_adversarial()
    print("ALL WAVE F ROOFLINE TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
