#!/usr/bin/env python3
"""Static contract test for HERD_MUSA_MOE_COMBINE_128CTA in grouped.hip."""

from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
TARGET = REPO_ROOT / "features/grouped-moe/src/grouped.hip"

def extract_block(text: str, start_marker: str) -> str:
    idx = text.find(start_marker)
    assert idx != -1, f"Missing marker: {start_marker}"
    brace = text.find("{", idx)
    assert brace != -1, f"Missing opening brace after: {start_marker}"
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[idx : i + 1]
    raise AssertionError(f"Unclosed block for: {start_marker}")

def main() -> int:
    with open(TARGET, "r", encoding="utf-8") as f:
        text = f.read()

    # 1. Kernel contract: __launch_bounds__(32), 0-atomic, 0-shfl, sequential fmaf.
    k_marker = "__global__ void __launch_bounds__(32) q4_moe_combine_gr_write_musa_128cta_kernel"
    k_body = extract_block(text, k_marker)
    assert "atomic" not in k_body, "128cta kernel must not use atomics"
    assert "__shfl" not in k_body, "128cta kernel must not use warp shuffle"
    assert "int(blockIdx.x) * 32 + tid" in k_body, "Expected 32-thread block indexing"
    assert "fmaf(s_w[k]" in k_body and "fmaf(f, s_gw[c], *rp)" in k_body, "Expected sequential fmaf accumulation"
    assert "if constexpr (HAS_TAP)" in k_body, "Expected HAS_TAP template guard"
    assert "__shared__ float s_w[16];" in k_body
    assert "__shared__ float s_gw[8];" in k_body
    assert "__shared__ float s_sg;" in k_body

    # 2. Env helper contract: default OFF + fail-closed.
    h_body = extract_block(text, "static inline bool q4_moe_combine_128cta_enabled()")
    assert 'std::getenv("HERD_MUSA_MOE_COMBINE_128CTA")' in h_body
    assert "if (!s || s[0] == '\\0' || (s[0] == '0' && s[1] == '\\0')) return false;" in h_body
    assert "if (s[0] == '1' && s[1] == '\\0') return true;" in h_body
    assert "std::fprintf(stderr," in h_body and "std::abort();" in h_body, "Env helper must fail closed with fprintf+abort"

    # 3. Launcher dispatch contract.
    l_body = extract_block(text, "bool q4_moe_combine_gr_write_musa(")
    branch_idx = l_body.find("if (rows <= 4 && n_embd >= 1024 && (n_embd & 63) == 0)")
    assert branch_idx != -1, "Missing rows<=4 && n_embd>=1024 && (n_embd&63)==0 guard"
    sub = l_body[branch_idx:]
    assert "if (q4_moe_combine_128cta_enabled())" in sub
    assert "dim3 grid(unsigned(n_embd >> 5), unsigned(rows))" in sub
    assert "q4_moe_combine_gr_write_musa_128cta_kernel<true><<<grid, 32, 0, s>>>" in sub
    assert "q4_moe_combine_gr_write_musa_128cta_kernel<false><<<grid, 32, 0, s>>>" in sub
    assert 'check_launch("q4_moe_combine_gr_write_musa_128cta");' in sub
    # Ensure 32cta fallback path remains intact.
    assert "dim3 grid(unsigned(n_embd >> 6), unsigned(rows))" in sub
    assert "q4_moe_combine_gr_write_musa_32cta_kernel<true><<<grid, 64, 0, s>>>" in sub
    assert "q4_moe_combine_gr_write_musa_32cta_kernel<false><<<grid, 64, 0, s>>>" in sub

    # Ensure no stray atomic/shfl introduced in launcher either.
    assert not re.compile(r"\batomic\w*|\b__shfl\w*").search(l_body), "Launcher must not contain atomic or shfl"

    print("PASS: musa_x73_moe_combine_128cta_test")
    return 0

if __name__ == "__main__":
    sys.exit(main())
