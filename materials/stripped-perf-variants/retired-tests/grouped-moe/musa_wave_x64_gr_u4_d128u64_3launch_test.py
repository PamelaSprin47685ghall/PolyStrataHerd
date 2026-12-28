#!/usr/bin/env python3
"""Static contract test for Wave X64 D1-A:
1. MUSA 0-shfl 3-launch finish_up_gate_mean_128cta (no bare __shfl*/atomic*, __launch_bounds__(256, 4))
2. Fail-closed HERD_MUSA_GR_U4_ASYM_3LAUNCH opt-in gate (default OFF)
3. Separate down_group / up_group supporting d128u64 (down=G128, up=G64) alongside uniform G64/G128
4. Backward-compatible exported API signature
5. MUSA <128, 2> down register pressure relief (no 2-deep wv_next prefetch)
"""

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
HIP = ROOT / "features/grouped-moe/src/imma_gr_u4_asym.hip"
HPP = ROOT / "features/grouped-moe/src/imma_gr_u4_asym.hpp"


def extract_block(text: str, start_marker: str, end_marker: str) -> str:
    i = text.index(start_marker)
    j = text.index(end_marker, i + len(start_marker))
    return text[i:j]


def main() -> int:
    hip = HIP.read_text(encoding="utf-8")
    hpp = HPP.read_text(encoding="utf-8")

    # 1. finish_up_gate_mean_u4_asym_128cta_rN_kernel must NOT be inside HIP-only guard,
    #    must keep __launch_bounds__(256, 4), and must have 0 __shfl* and 0 atomic*.
    k4b = extract_block(
        hip,
        "// Kernel 4b (Wave R13-C + X64 D1-A, MUSA 0-shfl & HIP)",
        "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)\n// ============================================================================\n// Kernel 4c (Wave R17-D, HIP-only)",
    )
    assert "#if defined(STRATA_USE_HIP)" not in k4b, "128cta kernel must not be HIP-only"
    assert "__launch_bounds__(256, 4)" in k4b, "128cta kernel must have __launch_bounds__(256, 4)"
    assert "imma_gr_finish_up_gate_mean_u4_asym_128cta_rN_kernel" in k4b
    # Strip comments before scanning for __shfl / atomic
    k4b_code = re.sub(r"//.*", "", k4b)
    k4b_code = re.sub(r"/\*.*?\*/", "", k4b_code, flags=re.S)
    assert not re.search(r"\b__shfl", k4b_code), "128cta kernel must have zero __shfl*"
    assert not re.search(r"\batomic[A-Z]", k4b_code), "128cta kernel must have zero atomic*"
    assert "s_red_f[lane] = am;" in k4b_code and "s_red_i[lane] = qs;" in k4b_code, (
        "128cta kernel must use 0-shfl SMEM tree reductions"
    )

    # 2. launch_gr_finish_up_128cta_kernel must be visible outside HIP-only guard
    l128 = extract_block(
        hip,
        "void launch_gr_finish_up_128cta_kernel(",
        "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)\ntemplate <int G, int R>\nvoid launch_gr_finish_up_64cta_kernel(",
    )
    assert "#if defined(STRATA_USE_HIP)" not in l128

    # 3. Fail-closed HERD_MUSA_GR_U4_ASYM_3LAUNCH (default OFF)
    env_fn = extract_block(
        hip,
        "inline bool imma_gr_u4_asym_3launch_enabled() noexcept {",
        "inline bool imma_gr_u4_asym_inplace_r_enabled() noexcept {",
    )
    assert 'std::getenv("HERD_MUSA_GR_U4_ASYM_3LAUNCH")' in env_fn
    assert "if (!v || !*v) return false;" in env_fn
    assert "std::abort();" in env_fn
    assert "const bool use_fused_up_128cta = !fused2_on && imma_gr_u4_asym_3launch_enabled() && (rows >= 2);" in hip

    # 4. Separate down_group / up_group supporting d128u64 in both .hip and .hpp
    assert "template <int G_DOWN, int G_UP>\nbool dispatch_gr_fused_g(" in hip
    assert "constexpr int kSegGroups = 2048 / G_DOWN;" in hip
    assert "constexpr int kUpGroups = 256 / G_UP;" in hip
    assert "dispatch_gr_fused_g<64, 64>(" in hip
    assert "dispatch_gr_fused_g<128, 64>(" in hip
    assert "dispatch_gr_fused_g<128, 128>(" in hip
    for name, txt in [("hip", hip), ("hpp", hpp)]:
        assert "const bool d128u64 = (w_down.group_size == 128 && w_up.group_size == 64);" in txt, (
            f"{name} missing d128u64 validation"
        )
        assert "if (!same_g && !d128u64) return false;" in txt, (
            f"{name} missing fail-closed group_size guard"
        )

    # 5. MUSA <128, 2> down register pressure relief
    assert "constexpr bool kMusaDownNoPrefetch2 = (G == 128 && R == 2);" in hip
    assert "if constexpr (kMusaDownNoPrefetch2) {" in hip

    # 6. Preprocessor #if / #endif balance and no google.com URL corruption
    for path in (HIP, HPP):
        txt = path.read_text(encoding="utf-8")
        assert "google.com" not in txt, f"unexpected google.com URL in {path}"
        depth = 0
        for lineno, line in enumerate(txt.splitlines(), 1):
            s = line.lstrip()
            if s.startswith("#if"):  # #if, #ifdef, #ifndef
                depth += 1
            elif s.startswith("#endif"):
                depth -= 1
                assert depth >= 0, f"unmatched #endif in {path}:{lineno}"
        assert depth == 0, f"unbalanced preprocessor directives in {path}: depth={depth}"

    # 7. Ensure backward-compatible exported API signature is unchanged in header
    assert "bool imma_gr_u4_asym_fused_norm_down_and_up_gate_mean(\n" in hpp
    assert "bool skip_prep = false) noexcept;" in hpp

    print("PASS: musa_wave_x64_gr_u4_d128u64_3launch_test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
