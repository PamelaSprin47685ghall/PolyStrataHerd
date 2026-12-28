"""Wave X64 D1-H unit test: GDN Raw-FP16 2-Kernel zero-barrier Split-V=2/4."""

from __future__ import annotations

import math
from pathlib import Path
import random
import re
import sys


REPO_ROOT = Path(__file__).resolve().parents[3]
GDN_HIP = REPO_ROOT / "features/leapquant-v3/src/gdn_leap.hip"


def _extract_block(text: str, marker: str) -> str:
    idx = text.find(marker)
    assert idx != -1, f"missing marker: {marker}"
    brace_start = text.find("{", idx)
    assert brace_start != -1, f"missing opening brace for: {marker}"
    depth = 0
    for i in range(brace_start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[idx : i + 1]
    raise AssertionError(f"unterminated block for: {marker}")


def test_env_parser_fail_closed_default_off() -> None:
    src = GDN_HIP.read_text(encoding="utf-8")
    fn = _extract_block(src, "inline int musa_gdn_split_v_2k_mode() noexcept")
    assert 'std::getenv("HERD_MUSA_GDN_SPLIT_V_2K")' in fn
    assert "return 0;" in fn
    assert "v[0] == '2' && v[1] == '\\0'" in fn and "return 2;" in fn
    assert "v[0] == '4' && v[1] == '\\0'" in fn and "return 4;" in fn
    assert "fail-closed to 0" in fn
    assert "std::fprintf(stderr" in fn


def test_kernels_zero_barrier_zero_atomic_zero_shfl() -> None:
    src = GDN_HIP.read_text(encoding="utf-8")
    k1 = _extract_block(src, "leap_q4_gdn_fp16_splitv_2k_k1_musa_kernel(")
    k2 = _extract_block(src, "leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel(")
    for name, body in (("k1", k1), ("k2", k2)):
        assert "__musa_barrier_slc" not in body, f"{name} must not use __musa_barrier_slc"
        assert not re.search(r"\batomic[A-Za-z0-9_]*", body), f"{name} must not use atomics"
        assert "__shfl" not in body, f"{name} must not use __shfl"
        assert "std::uint16_t" not in body, f"{name} avoids uint16_t cast"


def test_dparity_and_rows2_snap_preserved() -> None:
    src = GDN_HIP.read_text(encoding="utf-8")
    k1 = _extract_block(src, "leap_q4_gdn_fp16_splitv_2k_k1_musa_kernel(")
    assert "const bool flip = (d_parity != nullptr) && (d_parity[s] != 0u);" in k1
    assert "float* cur_base = (flip && bank1 != nullptr) ? bank1 : bank0;" in k1
    assert "float* alt_base = (flip && bank1 != nullptr) ? bank0 : bank1;" in k1
    assert "const unsigned snaps = (row_cnt == 2 && alt_base != nullptr) ? 1u : 0u;" in k1
    assert "if (alt_base != nullptr && leap_snap_hit(snaps, t))" in k1
    assert "head_red[h].part_sq[global_row][tile] = psum;" in k1


def test_dispatch_wiring_and_gates() -> None:
    src = GDN_HIP.read_text(encoding="utf-8")
    fn = _extract_block(src, "void leap_q4_gdn_raw_fp16_state_only_seqs4_dparity(")
    assert "const int split_v_2k = musa_gdn_split_v_2k_mode();" in fn
    assert "(split_v_2k == 2 || split_v_2k == 4) && !musa_gdn_int8_state_env()" in fn
    assert "rows <= kMaxSplitRows" in fn
    assert "leap_q4_gdn_fp16_splitv_2k_k1_musa_kernel<2>" in fn
    assert "leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel<2, false, true>" in fn
    assert "leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel<2, true, false>" in fn
    assert "leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel<2, false, false>" in fn
    assert "leap_q4_gdn_fp16_splitv_2k_k1_musa_kernel<4>" in fn
    assert "leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel<4, false, true>" in fn
    assert "leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel<4, true, false>" in fn
    assert "leap_q4_gdn_fp16_splitv_2k_k2_musa_kernel<4, false, false>" in fn


def _chunk32_tree_sum(vals: list[float]) -> float:
    assert len(vals) == 32
    bs = []
    for j in range(4):
        u_lo = (vals[j] + vals[j + 16]) + (vals[j + 8] + vals[j + 24])
        u_hi = (vals[j + 4] + vals[j + 20]) + (vals[j + 12] + vals[j + 28])
        bs.append(u_lo + u_hi)
    return (bs[0] + bs[2]) + (bs[1] + bs[3])


def test_splitv_2k_numerical_parity_oracle() -> None:
    rng = random.Random(20261219)
    d = 128
    eps = 1e-6
    o = [rng.uniform(-2.0, 2.0) for _ in range(d)]
    z = [rng.uniform(-2.0, 2.0) for _ in range(d)]
    on = [rng.uniform(0.5, 1.5) for _ in range(d)]
    sq = [x * x for x in o]

    chunks = [_chunk32_tree_sum(sq[i : i + 32]) for i in range(0, d, 32)]
    ref_ss = (chunks[0] + chunks[1]) + (chunks[2] + chunks[3])
    ref_inv = 1.0 / math.sqrt(ref_ss / d + eps)
    ref_out = [
        o[i] * ref_inv * on[i] * (z[i] / (1.0 + math.exp(-z[i])))
        for i in range(d)
    ]

    for v_splits in (2, 4):
        tile_rows = d // v_splits
        part_sq = []
        for t in range(v_splits):
            n_c = tile_rows // 32
            psum = 0.0
            for c in range(n_c):
                start = t * tile_rows + c * 32
                psum += _chunk32_tree_sum(sq[start : start + 32])
            part_sq.append(psum)
        ss = (part_sq[0] + part_sq[1]) if v_splits == 2 else ((part_sq[0] + part_sq[1]) + (part_sq[2] + part_sq[3]))
        assert ss == ref_ss, f"V_SPLITS={v_splits}: ss mismatch {ss!r} vs {ref_ss!r}"
        inv = 1.0 / math.sqrt(ss / d + eps)
        got_out = [
            o[i] * inv * on[i] * (z[i] / (1.0 + math.exp(-z[i])))
            for i in range(d)
        ]
        assert got_out == ref_out, f"V_SPLITS={v_splits}: output mismatch"


def main() -> int:
    tests = [
        test_env_parser_fail_closed_default_off,
        test_kernels_zero_barrier_zero_atomic_zero_shfl,
        test_dparity_and_rows2_snap_preserved,
        test_dispatch_wiring_and_gates,
        test_splitv_2k_numerical_parity_oracle,
    ]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"OK: {len(tests)}/{len(tests)} tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
