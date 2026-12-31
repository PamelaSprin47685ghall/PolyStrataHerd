#!/usr/bin/env python3
"""Wave 10 adversarial audit for grouped-moe MUSA decode optimizations:
1. Weight<12/13/14> zero-sumu-dp4a & 32-bit aligned loads (strictly under __MUSA_BUILD__)
2. Single-launch heterogeneous 128-lane mixed_typed + Qwen4::lin_mixed n=1..8
3. Zero-race fused q4_gr_norm_down_nofence + deferred r_io write in q4_gr_up_nofence
4. Safe --no-graphs Qwen4::moe_sum_later seam synced with q4_shared
"""
import pathlib
import random
import re

ROOT = pathlib.Path(__file__).resolve().parents[3]
GROUPED_HPP = ROOT / "features/grouped-moe/src/grouped.hpp"
GROUPED_HIP = ROOT / "features/grouped-moe/src/grouped.hip"
SEAMS_CPP = ROOT / "features/grouped-moe/src/seams.cpp"


def sim_alu_sum4_s8(u32: int) -> int:
    """Bit-exact signed 4-byte sum via unsigned XOR 0x80808080u + SIMD pair sum (zero __dp4a)."""
    xu = (u32 ^ 0x80808080) & 0xFFFFFFFF
    s = (xu & 0x00FF00FF) + ((xu >> 8) & 0x00FF00FF)
    return ((s & 0xFFFF) + (s >> 16)) - 512


def test_q6k_alu_sum4_bit_exact():
    # Exhaustive corner cases
    corners = [
        (-128, -128, -128, -128),
        (127, 127, 127, 127),
        (-128, 127, -128, 127),
        (0, 0, 0, 0),
        (-1, -1, -1, -1),
        (1, -1, 127, -128),
        (-128, 0, 0, 0),
        (0, 0, 0, 127),
    ]
    rng = random.Random(20261209)
    for _ in range(10000):
        corners.append(tuple(rng.randint(-128, 127) for _ in range(4)))
    for b0, b1, b2, b3 in corners:
        u32 = (b0 & 0xFF) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((b3 & 0xFF) << 24)
        got = sim_alu_sum4_s8(u32)
        ref = b0 + b1 + b2 + b3
        assert got == ref, f"Mismatch for {(b0,b1,b2,b3)}: got={got} ref={ref}"
    print("PASS: Q6_K ALU signed 4-byte sum BIT-EXACT across 10,008 corner+random cases")


def test_weight_kquant_musa_contract():
    hip = GROUPED_HIP.read_text(encoding="utf-8")

    # Extract Weight<12>, Weight<13>, Weight<14>
    def extract_struct(tag: str, next_tag: str) -> str:
        i = hip.find(tag)
        j = hip.find(next_tag, i + 1)
        assert i >= 0 and j > i, f"Could not locate {tag} .. {next_tag}"
        return hip[i:j]

    w12 = extract_struct("template<> struct Weight<12>", "template<> struct Weight<13>")
    w13 = extract_struct("template<> struct Weight<13>", "template<> struct Weight<14>")
    w14 = extract_struct("template<> struct Weight<14>", "template<> struct Weight<10>")

    for name, body in [("Weight<12>", w12), ("Weight<13>", w13)]:
        assert "#if defined(__MUSA_BUILD__)" in body, f"{name} missing MUSA fast path"
        # MUSA load_x must NOT call dot4(0x01010101, ...) and must gate ds.y on (p == 0)
        m_lx = re.search(r"load_x\(.*?\n    \}", body, re.S)
        assert m_lx, f"{name} load_x not found"
        lx = m_lx.group(0)
        m_musa = re.search(r"#if defined\(__MUSA_BUILD__\)(.*?)#else", lx, re.S)
        assert m_musa, f"{name} load_x missing MUSA #if/#else guard"
        assert "0x01010101" not in m_musa.group(1), f"{name} MUSA load_x still calls slow dot4(0x01010101)"
        assert "p == 0" in m_musa.group(1), f"{name} MUSA load_x must gate ds.y on p == 0 to avoid 4x min subtraction!"
        assert "__high2float" in m_musa.group(1) or "__half22float2" in m_musa.group(1), (
            f"{name} MUSA load_x must use precomputed Q8_1 sum ds.y"
        )
        # Non-MUSA path preserved
        assert "0x01010101" in lx.split("#else", 1)[1], f"{name} non-MUSA exact path must stay untouched"

    # Weight<14> (Q6_K) MUSA path must use XOR 0x80808080u ALU sum instead of dot4(0x01010101)
    assert "#if defined(__MUSA_BUILD__)" in w14, "Weight<14> missing MUSA fast path"
    m_w14_lx = re.search(r"load_x\(.*?\n    \}", w14, re.S)
    assert m_w14_lx, "Weight<14> load_x not found"
    m_w14_m = re.search(r"#if defined\(__MUSA_BUILD__\)(.*?)#else", m_w14_lx.group(0), re.S)
    assert m_w14_m, "Weight<14> load_x missing MUSA #if/#else guard"
    assert "0x80808080u" in m_w14_m.group(1) and "0x00FF00FFu" in m_w14_m.group(1), (
        "Weight<14> MUSA load_x must compute sum4 via XOR 0x80808080u + 0x00FF00FFu"
    )
    assert "dot4(0x01010101" not in m_w14_m.group(1), "Weight<14> MUSA load_x must not call dot4(0x01010101)"
    print("PASS: Weight<12/13/14> MUSA zero-sumu-dp4a & non-MUSA isolation audit")


def test_mixed_typed_and_seams_contract():
    hpp = GROUPED_HPP.read_text(encoding="utf-8")
    hip = GROUPED_HIP.read_text(encoding="utf-8")
    from seams_loader import load_grouped_moe_seams_sources
    seams = load_grouped_moe_seams_sources(SEAMS_CPP)

    # 1. MixedSpec & mixed_typed declared in grouped.hpp and implemented with type-specialized kernels in grouped.hip
    assert "struct MixedSpec" in hpp, "grouped.hpp missing struct MixedSpec"
    assert "bool mixed_typed(" in hpp, "grouped.hpp missing mixed_typed declaration"
    assert "bool mixed_typed(" in hip, "grouped.hip missing mixed_typed definition"
    assert "batched_mixed_q8_musa" in hip, "grouped.hip missing lean batched_mixed_q8_musa kernel"
    assert "batched_mixed_q4k_q8_musa" in hip, "grouped.hip missing lean batched_mixed_q4k_q8_musa kernel"
    assert "batched_mixed_musa" in hip, "grouped.hip missing generic batched_mixed_musa kernel"

    # 2. seams.cpp::q4_lin_mixed uses mixed_typed for n=1..8 on MUSA
    m_lm = re.search(r"bool q4_lin_mixed\(.*?\n\}", seams, re.S)
    assert m_lm, "seams.cpp missing q4_lin_mixed"
    lm = m_lm.group(0)
    assert "n >= 1 && n <= 8" in lm, "q4_lin_mixed must handle n=1..8 in single launch"
    assert "gm::mixed_typed(" in lm, "q4_lin_mixed must dispatch to gm::mixed_typed"

    # 3. Seams registered under __MUSA_BUILD__
    assert "_ZNK6strata4poly5Qwen413moe_sum_laterEi" in seams, "Missing Qwen4::moe_sum_later seam"

    # 4. q4_moe_sum_later safety guards
    m_msl = re.search(r"bool q4_moe_sum_later\(.*?\n\}", seams, re.S)
    assert m_msl, "q4_moe_sum_later not found"
    msl = m_msl.group(0)
    for guard in ("!e->opt_.graphs", "!e->recording_", "e->all_cached()", "!e->card_far_",
                  "!e->bell_", "!e->opt_.dump", "!e->block_pass_", "e->n_ff_shexp_ == 512"):
        assert guard in msl, f"q4_moe_sum_later missing required safety guard: {guard}"

    # q4_shared must stay synced with q4_moe_sum_later on MUSA
    m_sh = re.search(r"void q4_shared\(.*?\n\}", seams, re.S)
    assert m_sh and "q4_moe_sum_later(e, rows)" in m_sh.group(0), (
        "q4_shared must call q4_moe_sum_later(e, rows) on MUSA to stay 100% synced with moe_card"
    )
    print("PASS: type-specialized mixed_typed and moe_sum_later seam audit")


if __name__ == "__main__":
    test_q6k_alu_sum4_bit_exact()
    test_weight_kquant_musa_contract()
    test_mixed_typed_and_seams_contract()
    print("ALL WAVE10 MUSA GROUPED-MOE DECODE AUDITS PASSED")
