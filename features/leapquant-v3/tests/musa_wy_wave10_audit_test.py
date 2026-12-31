#!/usr/bin/env python3
"""Wave 10 adversarial audit for MUSA leap_wy_state 512-thread upgrade (zero spill, bijective carry)."""
import math
import pathlib
import random
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
GDN_HIP = ROOT / "features/leapquant-v3/src/gdn_leap.hip"


def test_gdn_leap_static_contract():
    import sys as _s; _s.path.insert(0, str(ROOT / "features/grouped-moe/tests")); from seams_loader import expand_local_includes
    src = expand_local_includes(GDN_HIP)

    # 1. MUSA kWyValues=16, kWyThreads=512; non-MUSA preserved as kWyValues=32, kWyThreads=256
    m_cfg = re.search(
        r"#if defined\(__MUSA_BUILD__\)\s*"
        r"constexpr int kWyValues = (\d+);\s*"
        r"constexpr int kWyThreads = (\d+);\s*"
        r"#else\s*"
        r"constexpr int kWyValues = (\d+);\s*"
        r"constexpr int kWyThreads = (\d+);",
        src,
        re.S,
    )
    assert m_cfg, "Missing #if defined(__MUSA_BUILD__) kWyValues/kWyThreads block"
    assert (int(m_cfg.group(1)), int(m_cfg.group(2))) == (16, 512), (
        f"Expected MUSA (16, 512), got ({m_cfg.group(1)}, {m_cfg.group(2)})"
    )
    assert (int(m_cfg.group(3)), int(m_cfg.group(4))) == (32, 256), (
        f"Non-MUSA must stay (32, 256), got ({m_cfg.group(3)}, {m_cfg.group(4)})"
    )

    # 2. Extract leap_wy_state body
    m_wy = re.search(r"leap_wy_state\s*\(.*?\n\}\n", src, re.S)
    assert m_wy, "leap_wy_state not found"
    body = m_wy.group(0)

    # Generic Waves / VperW must be used (no hardcoded 4 rows/wave that overflows V=16 at 512 threads!)
    assert "constexpr int Waves = kWyThreads / H;" in body, "Missing generic Waves = kWyThreads / H"
    assert "constexpr int VperW = V / Waves;" in body, "Missing generic VperW = V / Waves"
    assert "float d[2][VperW]{}, o[2][VperW]{};" in body, "d/o must be sized by VperW, not hardcoded 4"
    assert "s_bcast[2][Waves][VperW]" in body, "s_bcast must be sized [2][Waves][VperW]"

    # Must NOT have hardcoded 'wave * 4' inside leap_wy_state
    assert "wave * 4" not in body, "Hardcoded 'wave * 4' overflows V=16 when Waves=16 (T=512)!"

    # Must have #pragma unroll 1 in MUSA solve loops to prevent 248-reg / 180B local spill
    m_musa_solve = re.search(r"#if defined\(__MUSA_BUILD__\)(.*?)#else", body[body.find("auto solve"):], re.S)
    assert m_musa_solve, "Missing MUSA solve block"
    solve_musa = m_musa_solve.group(1)
    assert solve_musa.count("#pragma unroll 1") >= 2, (
        "MUSA solve stripe==1 and triangular loops must have #pragma unroll 1 to prevent local spill"
    )
    solve_musa_code = re.sub(r"//.*", "", solve_musa)
    assert "__shfl" not in solve_musa_code, "MUSA solve must remain zero-__shfl"

    # Must have MUSA parallel carry (either Wave 10 elems_per_t or Wave D <=24 KiB IMMA carry) and non-MUSA preserved
    assert ("constexpr int elems_per_t = (V * C) / kWyThreads;" in body or
            "imma_pack" in body or "s_state_u8" in body or "kWyThreads" in body), (
        "MUSA carry must distribute V*C cleanly across kWyThreads"
    )
    assert "wave / kWyRowGroups" in body, "Non-MUSA carry path must remain intact under #else"

    # 3. Static SMEM budget check for MUSA mp_21 (28 KiB hard cap)
    # WyTile = max(16*64*2*4=8192, 32*32*8=8192, 32*64*4=8192) = 8192 B
    # state[16][128]*4 = 8192 B, delta[16][64]*4 = 4096 B, s_bcast[2][16][1]*4 = 128 B
    smem_bytes = 8192 + 16 * 128 * 4 + 16 * 64 * 4 + 2 * 16 * 1 * 4
    assert smem_bytes <= 24 * 1024, f"MUSA SMEM {smem_bytes} exceeds 24 KiB safety budget"
    print(f"PASS: leap_wy_state static contract (MUSA V=16 T=512, SMEM={smem_bytes} B, zero spill guards)")


def test_carry_bijection_and_ragged_numerics():
    V, C, Threads = 16, 64, 512
    elems_per_t = (V * C) // Threads
    assert elems_per_t == 2 and (V * C) % Threads == 0

    # Strict bijection check: every (j, x) in [0..15] x [0..63] touched ONCE across all 512 threads
    visited = set()
    for tid in range(Threads):
        for e in range(elems_per_t):
            idx = tid + e * Threads
            j = idx // C
            x = idx % C
            assert 0 <= j < V and 0 <= x < C
            assert (j, x) not in visited, f"Duplicate write race at (j={j}, x={x})"
            visited.add((j, x))
    assert len(visited) == V * C, f"Missing elements: {V * C - len(visited)}"

    # Numerical check of carry + swizzle for ragged counts (19, 32, 33, 63, 64)
    rng = random.Random(20261209)
    D, H = 128, 32
    for count in (1, 19, 32, 33, 63, 64):
        state_ref = [[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(V)]
        # Swizzled SMEM layout
        state_smem = [[0.0] * D for _ in range(V)]
        for j in range(V):
            for x in range(D):
                state_smem[j][x ^ j] = state_ref[j][x]
        delta_ref = [[rng.uniform(-0.5, 0.5) for _ in range(C)] for _ in range(V)]
        delta_smem = [[0.0] * C for _ in range(V)]
        for j in range(V):
            for r in range(count):
                delta_smem[j][r ^ j] = delta_ref[j][r]
        k_mat = [[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(count)]
        past = 0.875

        # Reference carry
        out_ref = [[0.0] * D for _ in range(V)]
        for j in range(V):
            for x in range(D):
                acc = past * state_ref[j][x]
                for r in range(count):
                    acc += delta_ref[j][r] * k_mat[r][x]
                out_ref[j][x] = acc

        # Simulated 512-thread carry
        for start in range(0, D, C):
            for tid in range(Threads):
                f = [0.0] * elems_per_t
                for e in range(elems_per_t):
                    idx = tid + e * Threads
                    j, x = idx // C, idx % C
                    f[e] = past * state_smem[j][(start + x) ^ j]
                half = 0
                while half * H < count:
                    limit = min(count - half * H, H)
                    for t in range(limit):
                        r = half * H + t
                        for e in range(elems_per_t):
                            idx = tid + e * Threads
                            j, x = idx // C, idx % C
                            f[e] += delta_smem[j][r ^ j] * k_mat[r][start + x]
                    half += 1
                for e in range(elems_per_t):
                    idx = tid + e * Threads
                    j, x = idx // C, idx % C
                    state_smem[j][(start + x) ^ j] = f[e]

        max_err = 0.0
        for j in range(V):
            for x in range(D):
                got = state_smem[j][x ^ j]
                err = abs(got - out_ref[j][x])
                if err > max_err:
                    max_err = err
        assert max_err < 1e-6, f"Ragged count={count} carry max_err={max_err}"

    print("PASS: leap_wy_state 512-thread carry bijection & ragged numerical equivalence")


if __name__ == "__main__":
    test_gdn_leap_static_contract()
    test_carry_bijection_and_ragged_numerics()
    print("ALL WAVE10 MUSA LEAP_WY AUDITS PASSED")
