#!/usr/bin/env python3
"""Wave X71 static audit test for GDN Split-V=4, ZERO_SHFL, INLINE_L2, +R pins, and S80.md."""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
GDN_HIP = ROOT / "features/leapquant-v3/src/gdn_leap.hip"
SEAMS_CPP = ROOT / "features/leapquant-v3/src/seams_qwen4.cpp"
SRC_DIR = ROOT / "features/leapquant-v3/src"
S80_MD = ROOT / "S80.md"

def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//.*", "", text)
    return text

def extract_function_block(text: str, marker: str) -> str:
    idx = text.find(marker)
    if idx < 0:
        raise AssertionError(f"missing marker: {marker}")
    brace = text.find("{", idx)
    if brace < 0:
        raise AssertionError(f"missing opening brace after: {marker}")
    depth = 0
    for i in range(brace, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[idx : i + 1]
    raise AssertionError(f"unmatched brace for: {marker}")

def strip_non_musa_else_blocks(code: str) -> str:
    """Remove top-level #else ... #endif branches paired with #if defined(__MUSA_BUILD__)."""
    lines = code.splitlines()
    out: list[str] = []
    stack: list[tuple[bool, bool]] = []
    for line in lines:
        s = line.strip()
        if s.startswith("#if"):
            is_musa = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", s)) and "!" not in s
            stack.append((is_musa, False))
            out.append(line)
            continue
        if s.startswith("#else"):
            if stack:
                is_musa, _ = stack[-1]
                stack[-1] = (is_musa, True)
            out.append(line)
            continue
        if s.startswith("#endif"):
            if stack:
                stack.pop()
            out.append(line)
            continue
        if any(is_musa and in_else for is_musa, in_else in stack):
            continue
        out.append(line)
    return "\n".join(out)

def test_vsplit_wo_single_source_and_fail_closed() -> None:
    hits = 0
    for path in sorted(SRC_DIR.rglob("*")):
        if path.suffix not in {".h", ".hpp", ".c", ".cc", ".cpp", ".cu", ".hip"}:
            continue
        clean = strip_comments(path.read_text(encoding="utf-8"))
        hits += len(re.findall(r'"HERD_MUSA_GDN_VSPLIT_WO"', clean))
    assert hits == 1, f'expected exactly 1 literal "HERD_MUSA_GDN_VSPLIT_WO" in {SRC_DIR}, got {hits}'

    seams_clean = strip_comments(SEAMS_CPP.read_text(encoding="utf-8"))
    fn = extract_function_block(seams_clean, "int musa_gdn_vsplit_wo_mode()")
    assert "return 0;" in fn, "musa_gdn_vsplit_wo_mode must default to 0"
    assert re.search(r"v\[0\]\s*==\s*'2'\s*&&\s*v\[1\]\s*==\s*'\\0'", fn), "must explicitly check '2'"
    assert "std::abort()" in fn, "must fail-closed abort on '2'"
    assert re.search(r"v\[0\]\s*==\s*'4'\s*&&\s*v\[1\]\s*==\s*'\\0'", fn), "must allow exact '4'"

def test_zero_shfl_and_inline_l2_default_off_fail_closed() -> None:
    gdn_clean = strip_comments(GDN_HIP.read_text(encoding="utf-8"))
    for fn_name, env_name in (
        ("inline bool musa_gdn_seqs8_zero_shfl_enabled()", "HERD_MUSA_GDN_SEQS8_ZERO_SHFL"),
        ("inline bool musa_gdn_seqs8_inline_l2_enabled()", "HERD_MUSA_GDN_SEQS8_INLINE_L2"),
    ):
        fn = extract_function_block(gdn_clean, fn_name)
        assert f'std::getenv("{env_name}")' in fn, f"{fn_name} missing getenv({env_name})"
        assert "return false;" in fn, f"{fn_name} must default OFF"
        assert "return true;" in fn, f"{fn_name} must support '1' opt-in"
        assert "std::abort()" in fn, f"{fn_name} must fail-closed abort on invalid value"

def test_splitv_v4_musa_path_0atomic_0shfl_and_smem_budget() -> None:
    gdn_raw = GDN_HIP.read_text(encoding="utf-8")
    kern_raw = extract_function_block(gdn_raw, "leap_q4_gdn_fp16_splitv_scaled_musa_kernel(")
    musa_only = strip_comments(strip_non_musa_else_blocks(kern_raw))

    atomics = re.findall(r"\batomic\w*\s*\(", musa_only)
    shfls = re.findall(r"\b__shfl\w*\s*\(", musa_only)
    assert not atomics, f"Split-V MUSA path must be 0-atomic, found: {atomics}"
    assert not shfls, f"Split-V MUSA path must be 0-shfl, found: {shfls}"
    assert "s_red[128]" in musa_only, "Split-V must keep s_red[128] 0-shfl scratch"
    assert "} s_args;" in musa_only, "Split-V must keep s_args register-offload struct"
    assert "static_assert" in musa_only and "2200" in musa_only, "Split-V must include <=2200 B static_assert"

    s_args_block = extract_function_block(musa_only, "__shared__ struct {")
    n_64 = len(re.findall(r"\b(?:uint64_t|std::size_t)\b", s_args_block))
    n_32 = len(re.findall(r"\b(?:uint32_t|float|int|unsigned)\b", s_args_block))
    n_16 = len(re.findall(r"\buint16_t\b", s_args_block))
    n_8 = len(re.findall(r"\buint8_t\b", s_args_block))
    s_args_raw = n_64 * 8 + n_32 * 4 + n_16 * 2 + n_8 * 1
    s_args_aligned = ((s_args_raw + 7) // 8) * 8

    # V4: kHeadDim=128, kRowsPerCta=32 -> s_q[128], s_k[128], s_v[32], s_out[32], s_red[128] (all float)
    v4_arrays = (128 + 128 + 32 + 32 + 128) * 4
    v4_total = v4_arrays + s_args_aligned
    assert v4_total <= 2200, f"V4 static SMEM budget exceeded: {v4_total} B > 2200 B"
    assert v4_total < 3072, f"V4 static SMEM must stay below 3072 B cliff: {v4_total} B"

def test_head32_body_preserves_x33c2_and_r_pins() -> None:
    gdn_raw = GDN_HIP.read_text(encoding="utf-8")
    body = extract_function_block(gdn_raw, "leap_q4_gdn_raw_fp16_head32_512_musa_body(")
    assert "if (v_heads > 0)" in body, "Wave X33-C2 guard `if (v_heads > 0)` missing in head32 body"
    assert "__launch_bounds__(512, 2)" in gdn_raw, "head32 __launch_bounds__(512, 2) missing"
    for reg in ("s0", "s1", "s2", "s3"):
        for comp in ("x", "y", "z", "w"):
            pin = f'asm volatile("" : "+R"({reg}.{comp}))'
            assert pin in body, f"missing +R pin: {pin}"

def test_s80_md_updated() -> None:
    text = S80_MD.read_text(encoding="utf-8")
    assert "HERD_MUSA_GDN_SEQS8_ZERO_SHFL" in text, "S80.md must name HERD_MUSA_GDN_SEQS8_ZERO_SHFL"
    assert "HERD_MUSA_GDN_SEQS8_INLINE_L2" in text, "S80.md must name HERD_MUSA_GDN_SEQS8_INLINE_L2"
    assert "StructurizeCFG" in text, "S80.md must record the MTGPU StructurizeCFG hang finding"
    assert "1,936 B" in text or "1936 B" in text, "S80.md must record Split-V=4 SMEM ~1,936 B"
    assert "已内置 0-shfl" in text, "S80.md must clarify Split-V=4 already has built-in 0-shfl"

def main() -> int:
    tests = [
        test_vsplit_wo_single_source_and_fail_closed,
        test_zero_shfl_and_inline_l2_default_off_fail_closed,
        test_splitv_v4_musa_path_0atomic_0shfl_and_smem_budget,
        test_head32_body_preserves_x33c2_and_r_pins,
        test_s80_md_updated,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} PASS")
    return 0

if __name__ == "__main__":
    sys.exit(main())
