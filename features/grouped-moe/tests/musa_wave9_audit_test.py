#!/usr/bin/env python3
"""Wave 9 adversarial audit:
1. prefill.hip: single_dense must accept mmq_own's non-null bounds=[0,rows] & compact_imma_chunks_kernel (zero-D2H)
2. gdn_leap.hip: MUSA leap_wy_state eliminates slow __shfl in solve via delta reuse (stripe 1) + s_bcast[2]
3. grouped.hip: q4_gr_down_q8_nofence_kernel caches xn_xq in SMEM for MAX_T <= 2 (eliminating 32x DRAM re-reads)
4. seams.cpp: MUSA hooks Qwen4::lin_mixed to bypass bx=32 native_mmvq_mixed* for 128-lane grouped-moe kernels.
"""

from __future__ import annotations

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def preprocess_conditional(text: str, defines: set[str]) -> str:
    out: list[str] = []
    stack: list[tuple[bool, bool, bool]] = []

    def eval_expr(expr: str) -> bool:
        e = re.sub(r"//.*", "", expr)
        e = re.sub(r"/\*.*?\*/", "", e).strip()
        e = re.sub(
            r"defined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)|defined\s+([A-Za-z_][A-Za-z0-9_]*)",
            lambda m: "True" if (m.group(1) or m.group(2)) in defines else "False",
            e,
        )
        e = e.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
        for sym in ("__CUDACC__", "__HIPCC__", "__MUSA_BUILD__", "__HIP_PLATFORM_AMD__", "STRATA_USE_HIP", "STRATA_GPU_METAL"):
            e = re.sub(rf"\b{sym}\b", "True" if sym in defines else "False", e)
        try:
            return bool(eval(e, {"__builtins__": {}}, {}))
        except Exception:
            return True

    for line in text.splitlines():
        s = line.strip()
        parent_active = all(a for _, a, _ in stack)
        if s.startswith("#ifdef "):
            cond = s.split()[1] in defines
            stack.append((parent_active, parent_active and cond, cond))
        elif s.startswith("#ifndef "):
            cond = s.split()[1] not in defines
            stack.append((parent_active, parent_active and cond, cond))
        elif s.startswith("#if "):
            cond = eval_expr(s[4:])
            stack.append((parent_active, parent_active and cond, cond))
        elif s.startswith("#elif "):
            p_act, _, taken = stack.pop()
            cond = (not taken) and eval_expr(s[6:])
            stack.append((p_act, p_act and cond, taken or cond))
        elif s.startswith("#else"):
            p_act, _, taken = stack.pop()
            stack.append((p_act, p_act and (not taken), True))
        elif s.startswith("#endif"):
            stack.pop()
        elif parent_active:
            out.append(line)
    require(not stack, "unbalanced #if/#endif directives")
    return "\n".join(out)


def extract_function_body(text: str, sig_prefix: str) -> str:
    idx = text.find(sig_prefix)
    require(idx >= 0, f"function not found: {sig_prefix}")
    brace = text.find("{", idx)
    require(brace >= 0, f"missing opening brace for {sig_prefix}")
    depth = 0
    for pos in range(brace, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace : pos + 1]
    raise AssertionError(f"unbalanced braces in {sig_prefix}")


def test_prefill_single_dense_and_compact_chunks() -> None:
    raw = (ROOT / "features/grouped-moe/src/prefill.hip").read_text(encoding="utf-8")
    musa = preprocess_conditional(raw, {"__CUDACC__", "__MUSA_BUILD__", "HERD_IMMA_REPACK_ENGINE"})
    hip = preprocess_conditional(raw, {"__HIPCC__", "__HIP_PLATFORM_AMD__", "STRATA_USE_HIP"})

    dispatch = re.sub(r"//.*", "", extract_function_body(musa, "bool prefill_i8("))
    require("!bounds && matrices == 1" not in dispatch,
            "MUSA single_dense must NOT reject mmq_own.cu's non-null bounds=[0,rows]!")
    require("matrices == 1 && !ids && !from && !offsets && rows == max_rows" in dispatch,
            "MUSA single_dense must key on matrices==1 && !ids && !from && !offsets && rows==max_rows")

    compact_k = re.sub(r"//.*", "", extract_function_body(musa, "compact_imma_chunks_kernel("))
    require("bounds" in compact_k and "total_out" in compact_k,
            "compact_imma_chunks_kernel must build prefix-summed non-empty chunk descriptors")
    imma_k = re.sub(r"//.*", "", extract_function_body(musa, "imma_prefill("))
    require("compact_chunks" in imma_k and "compact_total" in imma_k,
            "imma_prefill must consume optional compact_chunks & compact_total to eliminate empty CTAs")
    require("launch_imma<14, 64, 1, 2>" in dispatch,
            "MUSA prefill_i8 must route dense Q6_K to bit-exact 64x64 IMMA (avoiding mublasSgemm TF32 drift)")
    require("compact_imma_chunks_kernel" not in hip,
            "HIP build must not contain MUSA-only compact_imma_chunks_kernel")
    print("PASS: Wave 9 prefill.hip single_dense & zero-D2H compact_imma_chunks audit")


def test_leap_wy_state_musa_no_shfl() -> None:
    from seams_loader import expand_local_includes
    raw = expand_local_includes(ROOT / "features/leapquant-v3/src/gdn_leap.hip")
    musa = preprocess_conditional(raw, {"__CUDACC__", "__MUSA_BUILD__", "HERD_IMMA_REPACK_ENGINE"})
    hip = preprocess_conditional(raw, {"__HIPCC__", "__HIP_PLATFORM_AMD__", "STRATA_USE_HIP"})

    wy_musa = re.sub(r"//.*", "", extract_function_body(musa, "leap_wy_state("))
    require("__shfl(" not in wy_musa,
            "MUSA leap_wy_state must eliminate slow __shfl() inside solve loop")
    require("s_bcast" in wy_musa,
            "MUSA leap_wy_state must use double-buffered SMEM broadcast for triangular stripes")

    wy_hip = re.sub(r"//.*", "", extract_function_body(hip, "leap_wy_state("))
    require("__shfl(" in wy_hip,
            "HIP leap_wy_state must preserve native fast __shfl() path")
    print("PASS: Wave 9 gdn_leap.hip MUSA leap_wy_state zero-shfl audit")


def test_gr_down_smem_and_lin_mixed_seam() -> None:
    from seams_loader import expand_local_includes
    grp = expand_local_includes(ROOT / "features/grouped-moe/src/grouped.hip")
    grp_musa = preprocess_conditional(grp, {"__CUDACC__", "__MUSA_BUILD__", "HERD_IMMA_REPACK_ENGINE"})
    down_k = re.sub(r"//.*", "", extract_function_body(grp_musa, "q4_gr_down_q8_nofence_kernel("))
    require("s_xq" in down_k and "s_xd" in down_k,
            "q4_gr_down_q8_nofence_kernel must cache xn_xq in SMEM for MAX_T <= 2 to eliminate 32x DRAM re-reads")
    require("__threadfence" not in down_k,
            "q4_gr_down_q8_nofence_kernel must stay strictly fence-free")

    from seams_loader import load_grouped_moe_seams_sources
    seams = load_grouped_moe_seams_sources(ROOT / "features/grouped-moe/src/seams.cpp")
    seams_musa = preprocess_conditional(seams, {"__CUDACC__", "__MUSA_BUILD__", "HERD_IMMA_REPACK_ENGINE"})
    seams_cuda = preprocess_conditional(seams, {"__CUDACC__"})
    seams_hip = preprocess_conditional(seams, {"__HIPCC__", "STRATA_USE_HIP"})
    sym = '"_ZN6strata4poly5Qwen49lin_mixedEPKPKNS0_3DevEPKPfii"'
    require(sym in seams_musa and "grouped-moe.qwen4-lin-mixed" in seams_musa,
            "MUSA seams.cpp must hook Qwen4::lin_mixed to bypass bx=32 native_mmvq_mixed*")
    require("grouped-moe.qwen4-lin-mixed" not in seams_cuda and "grouped-moe.qwen4-lin-mixed" not in seams_hip,
            "CUDA and HIP builds must NOT install MUSA-only grouped-moe.qwen4-lin-mixed")
    print("PASS: Wave 9 grouped.hip SMEM q4_gr_down & seams.cpp Qwen4::lin_mixed audit")


if __name__ == "__main__":
    test_prefill_single_dense_and_compact_chunks()
    test_leap_wy_state_musa_no_shfl()
    test_gr_down_smem_and_lin_mixed_seam()
    print("ALL WAVE9 MUSA PREFILL+DECODE AUDITS PASSED")
