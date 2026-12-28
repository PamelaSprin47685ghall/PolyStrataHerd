#!/usr/bin/env python3
"""Static contract checks for Wave X72 HERD_MUSA_GDN_HEAD32_RS4 2-kernel Row-Split=4 raw-FP16 GDN."""

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
GDN_HIP = ROOT / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"

def extract_block(src: str, start_marker: str, end_marker: str) -> str:
    s = src.index(start_marker)
    e = src.index(end_marker, s)
    return src[s:e]

def main() -> None:
    src = GDN_HIP.read_text(encoding="utf-8")

    # 1. Fail-closed env switch right after tid_fence
    env_fn = extract_block(
        src,
        "inline bool musa_gdn_head32_rs4_enabled() noexcept {",
        "struct GdnRs4Ws {",
    )
    assert 'std::getenv("HERD_MUSA_GDN_HEAD32_RS4")' in env_fn
    assert "return false;" in env_fn
    assert "return true;" in env_fn
    assert "std::fprintf(stderr," in env_fn
    assert "std::abort();" in env_fn
    assert src.index("musa_gdn_head32_tid_fence_enabled()") < src.index(
        "musa_gdn_head32_rs4_enabled()"
    )

    # 2. Capture-safe lazy per-device workspace + prewarm
    ws_fn = extract_block(
        src,
        "inline const GdnRs4Ws* musa_gdn_rs4_ws(",
        "#if defined(__MUSA_BUILD__)",
    )
    assert "ws_by_dev[8]" in ws_fn
    assert "leap_gdn_stream_is_capturing(stream)" in ws_fn
    assert "cudaMalloc(&raw, kTotalBytes)" in ws_fn
    assert "std::uint8_t*" in ws_fn
    assert "https://" not in ws_fn

    prewarm = extract_block(
        src,
        "void leap_gdn_raw_fp16_prewarm_barrier(",
        "void leap_q4_gdn_raw_fp16_decode_fused(",
    )
    assert "musa_gdn_rs4_ws(kMaxSplitVHeads, kMaxSplitRows, stream)" in prewarm

    # 3. State & Tail kernels: launch bounds, zero atomics, zero shuffles, exact (p0+p1)+(p2+p3) sum
    rs4_kernels = extract_block(
        src,
        "leap_q4_gdn_raw_fp16_head32_rs4_state_kernel(",
        "inline bool musa_gdn_split_mega_enabled() noexcept {",
    )
    assert "__launch_bounds__(512, 2)" in src[: src.index("leap_q4_gdn_raw_fp16_head32_rs4_state_kernel(")][-80:]
    assert "__launch_bounds__(128, 4)" in rs4_kernels
    assert "atomic" not in rs4_kernels.lower(), "RS4 kernels must be atomic-free"
    assert "__shfl_xor_sync" not in rs4_kernels, "RS4 kernels must be 0-shfl on MUSA"
    assert "leap_snap_hit(snaps, t)" in rs4_kernels
    assert "const float sum = (p0 + p1) + (p2 + p3);" in rs4_kernels
    assert "herd::musa_math::rsqrtf_fast(sum / float(kHeadDim) + eps)" in rs4_kernels
    assert "dev_output_gate(z_val, output_sigmoid)" in rs4_kernels

    # 4. Dispatch hook inside state_only_rN (!INT8_STATE && !WRITE_Q8)
    dispatch = extract_block(
        src,
        "void leap_q4_gdn_raw_fp16_state_only_rN(",
        "void leap_q4_gdn_raw_fp16_state_only_r1(",
    )
    assert "musa_gdn_head32_rs4_enabled()" in dispatch
    assert "rows >= 1 && rows <= 4" in dispatch
    assert "const dim3 st_grid(static_cast<unsigned>(v_heads), 4u);" in dispatch
    assert "const dim3 tl_grid(static_cast<unsigned>(v_heads), static_cast<unsigned>(rows));" in dispatch
    assert "leap_q4_gdn_raw_fp16_head32_rs4_tail_kernel<true>" in dispatch
    assert "leap_q4_gdn_raw_fp16_head32_rs4_tail_kernel<false>" in dispatch

    # 5. Legacy static locks intact
    assert "__launch_bounds__(512, 2) leap_q4_gdn_raw_fp16_head32_512_musa_kernel(" in src
    assert "HERD_MUSA_GDN_VSPLIT_WO" not in src, "gdn_leap.hip must not introduce HERD_MUSA_GDN_VSPLIT_WO"
    assert len(re.findall(r'asm volatile\("" : "\+R"\(s[0-3]\.[xyzw]\)\);', src)) >= 16
    assert "if (v_heads > 0)" in src

    print("PASS: musa_x72_gdn_rs4_test.py")

if __name__ == "__main__":
    main()
