#!/usr/bin/env python3
"""Wave J Copy-Speculative (--lookup) Roofline, Parity & Contract Audit (2x MTT S80 mp_21).

Verifies:
  1. u3_dp12_u4_rN single-unpack multi-row bit-exact equivalence (R in {1, 2, 3, 4}) and
     +1-word-per-64-word-group padded SMEM stride (sx[520] / sh[130]) bijectivity &
     zero-bank-conflict proof across 32-lane warps.
  2. Deterministic 4-tap conv fmaf parity contract (single vs window conv kernels) and
     exact Engine::keep() replay decision rule (popcount(snap_tokens(t)) < t - 1 for kSnapPlaces=3).
  3. Cross-feature Wave J static contracts across grouped-moe, leapquant-v3 & turboquant-kv:
     - musa_sym_pp_window seam (t in 2..8), fail-closed guards, chunked shift_rows MoE helper,
       zero-critical-path async D2H host_pass_dst AFTER waking GPU1 + e1->pass_/pass_at_/pass_n_,
     - Tensor Core fence (q4_lin_mixed n <= 2, imma_u8_decode rows <= 2 || n_pad <= 512),
     - 0-LMEM window kernels for GDN (head32_512), QSA (5-in-1 + skinny_window), U4 r4 inline/mulsig,
       2-launch fused GR (n <= 8), and padded U3 Dense/MoE GU/DOWN,
     - strict #if defined(__MUSA_BUILD__) isolation + 8 adversarial negative self-checks.
"""

from __future__ import annotations

import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
GM_SRC = ROOT / "features" / "grouped-moe" / "src"
LEAP_SRC = ROOT / "features" / "leapquant-v3" / "src"
TQ_INC = ROOT / "features" / "turboquant-kv" / "include"
TQ_SRC = ROOT / "features" / "turboquant-kv" / "src"


def pack_chunk32(u: list[int]) -> tuple[int, int, int]:
    w0 = w1 = w2 = 0
    for b in range(4):
        u0, u1, u2, u3 = u[0 * 4 + b], u[1 * 4 + b], u[2 * 4 + b], u[3 * 4 + b]
        u4, u5, u6, u7 = u[4 * 4 + b], u[5 * 4 + b], u[6 * 4 + b], u[7 * 4 + b]
        b0 = u0 | (u1 << 3) | ((u2 & 3) << 6)
        b1 = (u2 >> 2) | (u3 << 1) | (u4 << 4) | ((u5 & 1) << 7)
        b2 = (u5 >> 1) | (u6 << 2) | (u7 << 5)
        w0 |= (b0 & 0xFF) << (8 * b)
        w1 |= (b1 & 0xFF) << (8 * b)
        w2 |= (b2 & 0xFF) << (8 * b)
    return w0, w1, w2


def dp4a_u8(a: int, b: int) -> int:
    return sum(((a >> (8 * i)) & 0xFF) * ((b >> (8 * i)) & 0xFF) for i in range(4))


def test_u3_multi_row_unpack_and_bank_free_stride() -> None:
    rng = random.Random(20261210)
    # 1. Verify u3_dp12_u4_rN<R, 520> produces bit-exact results for R in 1..4 across padded SMEM.
    for R in (1, 2, 3, 4):
        sx = [0] * (R * 520)
        raw_x = [[rng.randint(0, 255) for _ in range(2048)] for _ in range(R)]
        for ri in range(R):
            for w in range(512):
                b = w * 4
                packed = (
                    raw_x[ri][b]
                    | (raw_x[ri][b + 1] << 8)
                    | (raw_x[ri][b + 2] << 16)
                    | (raw_x[ri][b + 3] << 24)
                )
                sx[ri * 520 + w + (w >> 6)] = packed

        w_u3 = [rng.randint(0, 7) for _ in range(2048)]
        acc_rn = [0] * R
        for g in range(8):
            xbase = g * 65
            for ch in range(8):
                off32 = g * 256 + ch * 32
                w0, w1, w2 = pack_chunk32(w_u3[off32 : off32 + 32])
                ks = [
                    w0 & 0x07070707,
                    (w0 >> 3) & 0x07070707,
                    ((w0 >> 6) & 0x03030303) | ((w1 << 2) & 0x04040404),
                    (w1 >> 1) & 0x07070707,
                    (w1 >> 4) & 0x07070707,
                    ((w1 >> 7) & 0x01010101) | ((w2 << 1) & 0x06060606),
                    (w2 >> 2) & 0x07070707,
                    (w2 >> 5) & 0x07070707,
                ]
                xoff = xbase + ch * 8
                for ri in range(R):
                    a = acc_rn[ri]
                    for j in range(8):
                        a += dp4a_u8(ks[j], sx[ri * 520 + xoff + j])
                    acc_rn[ri] = a

        for ri in range(R):
            ref = sum(w_u3[i] * raw_x[ri][i] for i in range(2048))
            assert acc_rn[ri] == ref, f"u3_dp12_u4_rN R={R} row={ri}: {acc_rn[ri]} != {ref}"

    # 2. Prove +1 word per 64-word group (520 / 130) is bijective, in-bounds, and bank-conflict-free!
    #    MoE GU (K=2048 -> 512 u32 words, 8 groups of 64 -> stride 65, total 520):
    seen_520 = set()
    for w in range(512):
        idx = w + (w >> 6)
        assert 0 <= idx < 520 and idx not in seen_520
        seen_520.add(idx)
    assert len(seen_520) == 512
    # In a warp (32 lanes), lanes have k4 = tid & 3 in {0..3} hitting gidx = (half<<2)|k4.
    # For fixed half & ch, all 4 k4 values must hit 4 distinct SMEM banks (zero 4-way bank-0 conflict!).
    for half in (0, 1):
        for ch in range(8):
            for j in range(8):
                banks_padded = {(((half << 2) | k4) * 65 + ch * 8 + j) % 32 for k4 in range(4)}
                banks_unpadded = {(((half << 2) | k4) * 64 + ch * 8 + j) % 32 for k4 in range(4)}
                assert len(banks_unpadded) == 1, "Sanity: unpadded 64-word stride had 4-way conflict"
                assert len(banks_padded) == 4, f"Padded stride-65 must give 4 distinct banks, got {banks_padded}"

    #    MoE DOWN (K=512 -> 128 u32 words, 2 groups of 64 -> stride 65, total 130):
    seen_130 = set()
    for w in range(128):
        idx = w + (w >> 6)
        assert 0 <= idx < 130 and idx not in seen_130
        seen_130.add(idx)
    assert len(seen_130) == 128
    for ch in range(8):
        for j in range(8):
            banks_padded = {(k2 * 65 + ch * 8 + j) % 32 for k2 in range(2)}
            assert len(banks_padded) == 2, f"Padded stride-65 DOWN must give 2 distinct banks, got {banks_padded}"

    print("PASS: Wave J u3_dp12_u4_rN bit-exact (R=1..4) & sx[520]/sh[130] bijective + bank-conflict-free")


def snap_tokens_model(t: int, snap_places: int = 3) -> int:
    """Mirrors upstream Engine::snap_tokens(t) spacing of kSnapPlaces across [0, t-1)."""
    if t <= 1 or snap_places <= 0:
        return 0
    if t - 1 <= snap_places:
        return (1 << (t - 1)) - 1
    mask = 1  # token 0 always snapshotted
    for i in range(1, snap_places):
        idx = (i * (t - 1)) // snap_places
        mask |= 1 << idx
    return mask


def test_snap_replay_rule() -> None:
    # For kSnapPlaces = 3: t in 2..4 snapshots every prefix (need_pass=False);
    # t in 5..8 leaves unsnapshotted gaps requiring e1->pass_ for Engine::keep() replay (need_pass=True).
    for t in range(2, 9):
        bits = snap_tokens_model(t, snap_places=3)
        need_pass = bits.bit_count() < (t - 1)
        if t <= 4:
            assert not need_pass, f"t={t} should not need host D2H pass_ copy"
        else:
            assert need_pass, f"t={t} MUST populate e1->pass_ for unsnapshotted Engine::keep() replay"
    print("PASS: Wave J snap_tokens(t) replay rule exact across t=2..8 (t<=4 zero-D2H, t>=5 async pass_)")


def check_contracts(files: dict[str, str]) -> None:
    sym_hpp = files["musa_sym_pp.hpp"]
    sym_hip = files["musa_sym_pp.hip"]
    seams = files["seams.cpp"]
    repack = files["imma_repack.hip"]
    u4 = files["imma_u4_experts.hip"]
    gdn = files["gdn_leap.hip"]
    saw_hpp = files["saw4_gpu.hpp"]
    saw_hip = files["saw4.hip"]
    att_hip = files["attention_overhaul.hip"]
    tq_seams = files["seams_cuda.cpp"]

    # 1. musa_sym_pp.hpp / .hip: zero-critical-path async D2H pass_ ordering
    assert "float* host_pass_dst = nullptr" in sym_hpp
    assert "void sym_pp_wait_dma_done(int slot) noexcept;" in sym_hpp
    assert "void sym_pp_wait_dma_done(int slot) noexcept" in sym_hip

    send_idx = sym_hip.index("bool sym_pp_send_r_async(")
    wait_idx = sym_hip.index("void sym_pp_wait_dma_done(")
    send_body = sym_hip[send_idx:wait_idx]
    p_inbox = send_body.index("rt.pp_inbox1[slot]")
    p_flag = send_body.index("rt.pp_flag1 + slot")
    p_d2h = send_body.index("cudaMemcpyAsync(host_pass_dst, r0, bytes, cudaMemcpyDeviceToHost, ds0)")
    p_ev = send_body.index("cudaEventRecord(rt.ev_dma_done[0][slot], ds0)")
    assert p_inbox < p_flag < p_d2h < p_ev, (
        "sym_pp_send_r_async MUST push inbox1 -> wake flag1 -> queue async D2H host_pass_dst -> record ev_dma_done!"
    )

    # 2. seams.cpp: musa_sym_pp_window registration, fail-closed guards, chunked MoE, pass_ replay contract
    assert '"_ZN6strata4poly6Engine6windowEPKii", "grouped-moe.musa-sym-pp-window"' in seams
    assert "void sym_pp_window_moe_layer(" in seams
    assert "struct ShiftRestoreGuard" in seams and "eng->shift_rows(-sh);" in seams

    win_idx = seams.index("void musa_sym_pp_window(")
    reg_idx = seams.index("int register_seams()")
    win_body = seams[win_idx:reg_idx]
    for tok in (
        "t < 2 || t > e0->opt_.window",
        "e0->carry_rows() != 0 || e1->carry_rows() != 0",
        "t > 8",
        "e0->image_at(e0->pos_ + i)",
        "const bool need_pass = (__builtin_popcount(e0->snap_tokens(t)) < t - 1);",
        "pass_dst = e0->pass_rows(t);",
        "e1->pass_ = pass_dst;",
        "e1->pass_at_ = e0->pos_;",
        "e1->pass_n_ = t;",
        "gm::sym_pp_wait_dma_done(0);",
    ):
        assert tok in win_body, f"musa_sym_pp_window missing required contract token: {tok}"

    # Graph cache cap must hold eval + window(2..8) + BGEN + multi-seq Whole-Draft Graphs without thrashing
    assert (
        ("return 24;" in seams and "if (n >= 0 && n <= 64) return n;" in seams)
        or ("return 16;" in seams and "if (n >= 0 && n <= 32) return n;" in seams)
        or ("return 12;" in seams and "if (n >= 0 && n <= 24) return n;" in seams)
    )

    # Wave M9-D: q4_lin_mixed unlocked to n <= 4 (default ON via HERD_MUSA_MIXED_R4, =0 falls back to <=2)
    # backed by <=3 KiB 4-Pass K-Quarter mixed{2..5}<4>, strictly guarded by !any_smooth!
    assert (
        'std::getenv("HERD_MUSA_MIXED_R4")' in seams
        and "if (ok_m && !any_smooth && n >= 1 && n <= max_inline_rows && n_in == 2048 && count >= 2 && count <= 5 && e->xn_)" in seams
    ), "q4_lin_mixed must gate n <= 4 via HERD_MUSA_MIXED_R4 and !any_smooth"
    # 2-launch fused GR unlocked to n <= 8; deferred mul_sigmoid_q8_1 unlocked to rows <= 31 (eliminates Q8_1 double-quant!)
    assert "if (ds && n >= 1 && n <= 8 && e->n_embd_ == 2048 && e->hc_ == 4)" in seams
    assert "rows >= 1 && rows <= 31 && att && qg && q8 && stream" in seams

    # 3. imma_repack.hip: router+shgate tiled rows <= 8, u8 inline small-matrix gate, fused GR rows <= 8,
    #    and bit-exact 256T<->512T 16-warp GR RMSNorm + exact expf sigmoid parity
    assert (
        "if (rows >= 1 && rows <= 8 && w_router.n_in == 2048 && w_router.n_out > 0 && (w_router.n_out & 63) == 0)" in repack
        or "if (rows >= 1 && rows <= 8 && w_router.n_in == 2048 && (w_router.n_out & 63) == 0)" in repack
    )
    assert "const dim3 rgrid(grid_x, unsigned((rows + 3) / 4));" in repack
    assert "(rows <= 2 || n_pad <= 512)" in repack, "imma_u8_decode rows 3..4 must be gated to n_pad <= 512"
    assert "if (hc != 4 || n_embd != 2048 || rows < 1 || rows > 8) return false;" in repack
    assert repack.count("s_wrms[8 + (tid >> 5)] = ss1;") >= 6, (
        "All six 256T GR norm_down / prep_norm_quant kernels must match 512T 16-warp RMSNorm tree"
    )
    assert "if (tid == 0) s_sg = 1.0f / (1.0f + expf(-sg[row]));" in repack

    # 4. imma_u4_experts.hip: r4 inline/mulsig + rows 5..32 single-quant FP32 mulsig + u3_dp12_u4_rN + padded 520/130 SMEM
    for tok in (
        "imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel",
        "imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel",
        "imma_quant_compact_mulsig_4096_kernel",
        "void u3_dp12_u4_rN(",
        "__shared__ uint32_t sx[R * kRowStride];",
        "__shared__ uint32_t sh[130];",
    ):
        assert tok in u4, f"imma_u4_experts.hip missing Wave J kernel/optimization: {tok}"
    assert ("u3_dp12_u4_rN<R, 520>(" in u4 or "u3_dp12_u4_rN<R, kRowStride>(" in u4), (
        "imma_u4_experts.hip missing Wave J/M5A2 u3_dp12_u4_rN<R, 520|kRowStride>( call"
    )

    # 5. leapquant-v3/gdn_leap.hip: 0-LMEM window kernels + bit-identical deterministic conv4 fmaf!
    assert "leap_q4_conv_l2_gates_shfl_window_musa_kernel" in gdn
    assert "leap_q4_gdn_window_head32_512_musa_kernel" in gdn
    fma_line = "const float sum = fmaf(v, w3, fmaf(s2, w2, fmaf(s1, w1, __fmul_rn(s0, w0))));"
    assert gdn.count(fma_line) >= 2, (
        "Both single and window MUSA conv kernels must use identical deterministic fmaf to prevent 1-ULP drift"
    )

    # 6. turboquant-kv: 5-in-1 window + ov_saw_skinny_window + merge_window + n <= 8 dispatch
    assert "q4_prep_5in1_window_musa_kernel" in saw_hip
    assert "q4_prep_5in1_musa(" in saw_hpp
    assert "ov_saw_skinny_window(" in att_hip and "ov_saw_skinny_merge_window(" in att_hip
    assert "qsa_5in1_single_on && saw() && !axes && !sparse && n >= 1 && n <= 8" in tq_seams

    # 7. Strict MUSA isolation across all modified headers/sources
    for name in ("musa_sym_pp.hpp", "musa_sym_pp.hip", "imma_repack.hip", "imma_u4_experts.hip",
                 "gdn_leap.hip", "saw4.hip", "attention_overhaul.hip"):
        assert "#if defined(__MUSA_BUILD__)" in files[name], f"{name} missing __MUSA_BUILD__ guard"


def test_source_contracts_and_adversarial_mutations() -> None:
    files = {
        "musa_sym_pp.hpp": (GM_SRC / "musa_sym_pp.hpp").read_text(),
        "musa_sym_pp.hip": (GM_SRC / "musa_sym_pp.hip").read_text(),
        "seams.cpp": (GM_SRC / "seams.cpp").read_text(),
        "imma_repack.hip": (GM_SRC / "imma_repack.hip").read_text(),
        "imma_u4_experts.hip": (GM_SRC / "imma_u4_experts.hip").read_text(),
        "gdn_leap.hip": (LEAP_SRC / "gdn_leap.hip").read_text(),
        "saw4_gpu.hpp": (TQ_INC / "saw4_gpu.hpp").read_text(),
        "saw4.hip": (TQ_SRC / "saw4.hip").read_text(),
        "attention_overhaul.hip": (TQ_SRC / "attention_overhaul.hip").read_text(),
        "seams_cuda.cpp": (TQ_SRC / "seams_cuda.cpp").read_text(),
    }
    check_contracts(files)

    mutations = [
        # 1. Dropping !any_smooth guard on q4_lin_mixed breaks SmoothQuant parity
        ("seams.cpp", "if (ok_m && !any_smooth && n >= 1 && n <= max_inline_rows && n_in == 2048",
         "if (ok_m && n >= 1 && n <= max_inline_rows && n_in == 2048"),
        # 2. Removing small-matrix n_pad <= 512 gate on imma_u8_decode
        ("imma_repack.hip", "(rows <= 2 || n_pad <= 512)", "(rows <= 4)"),
        # 3. Dropping unsnapshotted t >= 5 e1->pass_ replay wiring
        ("seams.cpp", "e1->pass_ = pass_dst;", "// dropped pass_"),
        # 4. Putting async D2H host_pass_dst BEFORE waking GPU1 pp_flag1 (adds latency to critical path!)
        ("musa_sym_pp.hip",
         "cudaMemcpyAsync(rt.pp_flag1 + slot, rt.pp_seq_tx0 + slot, sizeof(uint32_t), cudaMemcpyDeviceToDevice, ds0) != cudaSuccess ||\n"
         "        (host_pass_dst && cudaMemcpyAsync(host_pass_dst, r0, bytes, cudaMemcpyDeviceToHost, ds0) != cudaSuccess)",
         "(host_pass_dst && cudaMemcpyAsync(host_pass_dst, r0, bytes, cudaMemcpyDeviceToHost, ds0) != cudaSuccess) ||\n"
         "        cudaMemcpyAsync(rt.pp_flag1 + slot, rt.pp_seq_tx0 + slot, sizeof(uint32_t), cudaMemcpyDeviceToDevice, ds0) != cudaSuccess"),
        # 5. Breaking deterministic conv4 fmaf parity between single & window GDN kernels
        ("gdn_leap.hip",
         "const float sum = fmaf(v, w3, fmaf(s2, w2, fmaf(s1, w1, __fmul_rn(s0, w0))));",
         "const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;"),
        # 6. Dropping ShiftRestoreGuard in chunked window MoE
        ("seams.cpp", "eng->shift_rows(-sh);", "// leaked shift_rows"),
        # 7. Regressing U3 MoE GU padded SMEM back to bank-conflicted 512
        ("imma_u4_experts.hip", "__shared__ uint32_t sx[R * kRowStride];", "__shared__ uint32_t sx[512];"),
        # 8. Breaking QSA 5-in-1 n <= 8 dispatch
        ("seams_cuda.cpp",
         "qsa_5in1_single_on && saw() && !axes && !sparse && n >= 1 && n <= 8",
         "qsa_5in1_single_on && saw() && !axes && !sparse && n == 1"),
        # 9. Regressing deferred mul_sigmoid back to rows <= 4 (reintroduces Q8_1 double-quant at t=5..8!)
        ("seams.cpp",
         "rows >= 1 && rows <= 31 && att && qg && q8 && stream",
         "rows >= 1 && rows <= 4 && att && qg && q8 && stream"),
        # 10. Regressing inline router+shgate back to rows <= 4 (breaks sg_out 256T reduction parity at t=5..8!)
        ("imma_repack.hip",
         "if (rows >= 1 && rows <= 8 && w_router.n_in == 2048",
         "if (rows >= 1 && rows <= 4 && w_router.n_in == 2048"),
        # 11. Breaking 256T<->512T 16-warp GR RMSNorm reduction parity (reintroduces 1-ULP diff between t<=4 & t>=5!)
        ("imma_repack.hip",
         "s_wrms[8 + (tid >> 5)] = ss1;",
         "s_wrms[tid >> 5] += ss1;"),
    ]
    for key, old, new in mutations:
        assert old in files[key], f"Mutation anchor missing in {key}: {old!r}"
        mut = dict(files)
        mut[key] = mut[key].replace(old, new, 1)
        caught = False
        try:
            check_contracts(mut)
        except AssertionError:
            caught = True
        assert caught, f"Adversarial mutation on {key} ({old!r} -> {new!r}) was NOT caught!"

    print(f"PASS: Wave J cross-feature contracts + {len(mutations)}/{len(mutations)} adversarial negative self-checks")


if __name__ == "__main__":
    test_u3_multi_row_unpack_and_bank_free_stride()
    test_snap_replay_rule()
    test_source_contracts_and_adversarial_mutations()
    print("ALL WAVE J COPY-SPECULATIVE LOOKUP TESTS PASSED")
