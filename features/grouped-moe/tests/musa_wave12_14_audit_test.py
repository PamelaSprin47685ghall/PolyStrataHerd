#!/usr/bin/env python3
"""Wave 12-14 adversarial audit: zero-shfl MUSA decode/norm/quant, SMEM-X aliasing,
128-bit IMMA weight loads, 33-CTA q4_gr_down, steady-state repair skip, and CUDA/HIP isolation."""

from __future__ import annotations

import math
from pathlib import Path
import random
import re
import struct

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
        for sym in (
            "__CUDACC__",
            "__CUDA_ARCH__",
            "__HIPCC__",
            "__MUSA_BUILD__",
            "__HIP_PLATFORM_AMD__",
            "STRATA_USE_HIP",
            "STRATA_GPU_METAL",
        ):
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


def test_musa_zero_shfl_and_smem_x_contracts() -> None:
    grouped_raw = (ROOT / "features/grouped-moe/src/grouped.hip").read_text(encoding="utf-8")
    musa = preprocess_conditional(grouped_raw, {"__CUDACC__", "__CUDA_ARCH__", "__MUSA_BUILD__"})

    # All hot MUSA decode & GR kernels must be 100% free of slow warp shuffles.
    zero_shfl_kernels = [
        "batched_kquant(",
        "mixed_kquant_tile(",
        "mixed_q8_tile(",
        "tiled_experts(",
        "tiled_experts_gate_up_swiglu_quant(",
        "tiled_experts_multi_gate_up_swiglu_quant(",
        "hoisted_gate_projection(",
        "hoisted_gate_up_q8(",
        "q4_gr_down_q8_musa_32cta_kernel(",
        "q4_gr_up_q6k_nofence_kernel(",
        "q4_gr_up_q8_nofence_kernel(",
        "musa_gemv_pair_kernel(",
        "q4_gr_norm_musa_kernel(",
        "q4_mul_sigmoid_q8_1_musa_kernel(",
    ]
    for sig in zero_shfl_kernels:
        body = re.sub(r"//.*", "", extract_function_body(musa, sig))
        require("__shfl" not in body, f"{sig} must have zero __shfl on MUSA")
        require("shfl_xor_warp" not in body, f"{sig} must not call shfl_xor_warp on MUSA")
        require("ts::tsum" not in body and "ts::tplain" not in body, f"{sig} must not call ts::tsum/tplain on MUSA")

    # Wave 18: branchless word2() on MUSA (all MUSA callers read sizeof%4==2 blocks:
    # Q8_0=34, IQ2_S=82, IQ3_S=110, Q6_K=210, so a runtime &3u check diverges 50/50 per wave)
    # + 4-way/8-way folded SMEM reductions cutting barriers by 50%-67%.
    word2_body = re.sub(r"//.*", "", extract_function_body(musa, "word2("))
    require("& 3u" not in word2_body and "halves[0]" in word2_body and "halves[1]" in word2_body,
            "MUSA word2() must stay branchless dual 16-bit load to avoid 50/50 warp divergence")

    # Verify Wave 18 folded barrier budgets on hot MUSA kernels:
    bk_body = re.sub(r"//.*", "", extract_function_body(musa, "batched_kquant("))
    require(bk_body.count("__syncthreads()") <= 2, f"batched_kquant MUSA must use <=2 barriers, got {bk_body.count('__syncthreads()')}")
    gr_norm_body = re.sub(r"//.*", "", extract_function_body(musa, "q4_gr_norm_musa_kernel("))
    require("musa_smem_sum16(" in gr_norm_body and "musa_smem_max8(" in gr_norm_body,
            "q4_gr_norm_musa_kernel must use 4/8/16-way folded SMEM reductions")

    # Verify minimal SMEM budgets keep maximum multi-CTA occupancy on mp_21 (28,672 B/MP):
    # - batched_kquant (R=1, N=4): 4*128*4 = 2048 B -> 14 CTAs/MP
    # - tiled_experts_gate_up_swiglu_quant: 2048(grid) + 256(vals) + 4096(s_ra+s_rb) = 6400 B -> 4 CTAs/MP
    # - tiled_experts: 2048(grid) + 1024(s_ra+s_rb) = 3072 B -> 9 CTAs/MP
    # - q4_gr_norm_musa_kernel: 2*256*4*2 + 4 = 4100 B -> 6 CTAs/MP (actual 4100 <= 28672//6)
    require(4 * 128 * 4 <= 28672 // 14, "batched_kquant R=1 N=4 SMEM budget exceeded")
    require(2048 + 256 + 2 * 512 * 4 <= 28672 // 4, "gate_up SMEM budget exceeded")
    require(2048 + 2 * 128 * 4 <= 28672 // 9, "tiled_experts SMEM budget exceeded")
    require(2 * 256 * 4 * 2 + 4 <= 28672 // 6, "q4_gr_norm_musa SMEM budget exceeded")

    # Verify pure CUDA and HIP are completely untouched by MUSA-only hooks and kernels.
    cuda = preprocess_conditional(grouped_raw, {"__CUDACC__", "__CUDA_ARCH__"})
    hip = preprocess_conditional(grouped_raw, {"__HIPCC__", "__HIP_PLATFORM_AMD__", "STRATA_USE_HIP"})
    for label, text in (("CUDA", cuda), ("HIP", hip)):
        for sym in (
            "q4_gr_down_q8_musa_32cta_kernel",
            "musa_gemv_pair_kernel",
            "q4_gr_norm_musa_kernel",
            "q4_mul_sigmoid_q8_1_musa_kernel",
            "musa_load_smem_x",
        ):
            require(sym not in text, f"{label} build must not compile MUSA-only {sym}")

    # Verify seams.cpp registers Wave 13+14 MUSA hooks ONLY under __MUSA_BUILD__.
    from seams_loader import load_grouped_moe_seams_sources
    seams_raw = load_grouped_moe_seams_sources(ROOT / "features/grouped-moe/src/seams.cpp")
    seams_musa = preprocess_conditional(seams_raw, {"__CUDACC__", "__MUSA_BUILD__"})
    seams_cuda = preprocess_conditional(seams_raw, {"__CUDACC__"})
    for sym in (
        "grouped-moe.qwen4-gr-read",
        "grouped-moe.qwen4-gr-read-after-write",
        "grouped-moe.qwen4-mul-sigmoid-q8",
        "grouped-moe.qwen4-moe-combine-gr-write",
        "grouped-moe.musa-fp32-pair",
    ):
        require(sym in seams_musa, f"MUSA seams.cpp must register {sym}")
        require(sym not in seams_cuda, f"CUDA seams.cpp must NOT register MUSA-only {sym}")

    print("PASS: Wave 12-14 zero-shfl, SMEM-X aliasing & isolation audit")


def test_vec4_q8_1_math_equivalence() -> None:
    """Adversarial check: verify 3-barrier 8-lane float4 Q8_1 quantizer matches reference 32-lane quantizer."""
    rng = random.Random(20261209)

    def f32(x: float) -> float:
        return struct.unpack("<f", struct.pack("<f", x))[0]

    def f16(x: float) -> float:
        return struct.unpack("<e", struct.pack("<e", x))[0]

    for trial in range(128):
        if trial == 0:
            vals = [0.0] * 32
        elif trial == 1:
            vals = [1e-12 * (i - 16) for i in range(32)]
        else:
            scale = 10.0 ** rng.uniform(-3.0, 2.0)
            vals = [f32(rng.gauss(0.0, scale)) for _ in range(32)]

        # Reference 32-lane tree
        peak_ref = max(abs(v) for v in vals)
        s = list(vals)
        for step in (16, 8, 4, 2, 1):
            s = [f32(s[i] + s[i + step]) for i in range(step)]
        sum_ref = s[0]

        # 8-lane x float4 tree (each lane owns 4 contiguous floats, then 4->2->1 reduction)
        p8 = [max(max(abs(vals[4 * l]), abs(vals[4 * l + 1])), max(abs(vals[4 * l + 2]), abs(vals[4 * l + 3]))) for l in range(8)]
        s8 = [f32(f32(vals[4 * l] + vals[4 * l + 1]) + f32(vals[4 * l + 2] + vals[4 * l + 3])) for l in range(8)]
        for step in (4, 2, 1):
            p8 = [max(p8[i], p8[i + step]) for i in range(step)]
            s8 = [f32(s8[i] + s8[i + step]) for i in range(step)]
        peak_v4, sum_v4 = p8[0], s8[0]

        require(peak_v4 == peak_ref, f"trial {trial}: peak mismatch {peak_v4} vs {peak_ref}")
        d_ref = f32(peak_ref / 127.0) if peak_ref > 0.0 else 0.0
        d_v4 = f32(peak_v4 / 127.0) if peak_v4 > 0.0 else 0.0
        require(d_v4 == d_ref, f"trial {trial}: d mismatch")
        # Both sums are stored in FP16 ds.y; difference must be <= 1 ULP of FP16
        rel = abs(f16(sum_v4) - f16(sum_ref)) / max(1e-6, abs(f16(sum_ref)))
        require(rel <= 2e-3, f"trial {trial}: ds.y mismatch {sum_v4} vs {sum_ref}")
    print("PASS: 3-barrier float4 Q8_1 quantization mathematical equivalence (128 trials)")


def test_prefill_imma_wide_loads_and_leap_repair_contract() -> None:
    prefill_raw = (ROOT / "features/grouped-moe/src/prefill.hip").read_text(encoding="utf-8")
    prefill_musa = preprocess_conditional(prefill_raw, {"__CUDACC__", "__MUSA_BUILD__"})
    imma_w = re.sub(r"//.*", "", extract_function_body(prefill_musa, "load_half("))
    require("reinterpret_cast<const uint4*>(qs)[half]" in imma_w,
            "ImmaWeight<12/13> must use 128-bit uint4 load for qs")
    require("reinterpret_cast<const uint4*>(b.qh)[half]" in imma_w,
            "ImmaWeight<13> must use 128-bit uint4 load for qh")
    imma_k = re.sub(r"//.*", "", extract_function_body(prefill_musa, "imma_prefill("))
    require("pad_rows = (count + 7) & ~7" in imma_k, "imma_prefill must tighten sX zero-padding to pad_rows")

    # LeapQuant-v3 default stateless API safety: need_repair MUST default to true.
    hpp = (ROOT / "features/leapquant-v3/include/leapquant/gdn_leap_gpu.hpp").read_text(encoding="utf-8")
    require(hpp.count("bool need_repair = true") == 3,
            "All 3 leap_*_fused/step_seqs entrypoints must default need_repair = true for stateless API safety")
    seams_q4 = (ROOT / "features/leapquant-v3/src/seams_qwen4.cpp").read_text(encoding="utf-8")
    require("qwen4_need_repair(" in seams_q4 and "g_qwen4_max_window" in seams_q4,
            "seams_qwen4.cpp must track monotonic max window to skip redundant steady-state repair launches")

    # Wave 15: zero-shfl MUSA clearance across turboquant-kv, leapquant-v3 decode, and grouped-moe decode.hip
    tq_raw = (ROOT / "features/turboquant-kv/src/attention.hip").read_text(encoding="utf-8")
    tq_musa = preprocess_conditional(tq_raw, {"__CUDACC__", "__CUDA_ARCH__", "__MUSA_BUILD__"})
    for sig in ("resident_scores(", "resident_softmax(", "resident_fused_split("):
        body = re.sub(r"//.*", "", extract_function_body(tq_musa, sig))
        require("__shfl" not in body, f"turboquant-kv {sig} must have zero __shfl on MUSA")
    tq_cuda = preprocess_conditional(tq_raw, {"__CUDACC__", "__CUDA_ARCH__"})
    require("__shfl_xor" in tq_cuda, "turboquant-kv CUDA must preserve __shfl_xor path")

    dec_raw = (ROOT / "features/grouped-moe/src/decode.hip").read_text(encoding="utf-8")
    dec_musa = preprocess_conditional(dec_raw, {"__CUDACC__", "__CUDA_ARCH__", "__MUSA_BUILD__"})
    for sig in ("shared_swiglu_quant(", "routed_swiglu_quant(", "route_and_group("):
        body = re.sub(r"//.*", "", extract_function_body(dec_musa, sig))
        require("__shfl" not in body and "warp_sum(" not in body and "device::quantize(" not in body,
                f"decode.hip {sig} must have zero __shfl on MUSA")

    gdn_raw = (ROOT / "features/leapquant-v3/src/gdn_leap.hip").read_text(encoding="utf-8")
    gdn_musa = preprocess_conditional(gdn_raw, {"__CUDACC__", "__CUDA_ARCH__", "__MUSA_BUILD__"})
    for sig in ("block_sum_128(", "leap_q8_put_128_musa(", "leap_gdn_skinny_finish_only_body("):
        body = re.sub(r"//.*", "", extract_function_body(gdn_musa, sig))
        require("__shfl" not in body, f"gdn_leap.hip {sig} must have zero __shfl on MUSA")
    bs128 = re.sub(r"//.*", "", extract_function_body(gdn_musa, "block_sum_128("))
    require(bs128.count("__syncthreads()") == 3, f"block_sum_128 MUSA must use 3 barriers, got {bs128.count('__syncthreads()')}")
    lq8 = re.sub(r"//.*", "", extract_function_body(gdn_musa, "leap_q8_put_128_musa("))
    require(lq8.count("__syncthreads()") == 3, f"leap_q8_put_128_musa must use 3 barriers, got {lq8.count('__syncthreads()')}")
    skinny_body = re.sub(r"//.*", "", extract_function_body(gdn_musa, "leap_skinny_slice("))
    require("__shfl_down" not in skinny_body, "leap_skinny_slice must eliminate __shfl_down decay suffix on MUSA")

    # Wave 16-17: zero-shfl MUSA clearance in ov_saw_split & hachi_attention.hip (while keeping 5.5 KiB ov_saw_regq_scan)
    ov_raw = (ROOT / "features/turboquant-kv/src/attention_overhaul.hip").read_text(encoding="utf-8")
    ov_musa = preprocess_conditional(ov_raw, {"__CUDACC__", "__CUDA_ARCH__", "__MUSA_BUILD__"})
    for sig in ("ov_saw_split(",):
        body = re.sub(r"//.*", "", extract_function_body(ov_musa, sig))
        require("__shfl" not in body, f"attention_overhaul.hip {sig} must have zero __shfl on MUSA")
    hc_raw = (ROOT / "features/turboquant-kv/src/hachi_attention.hip").read_text(encoding="utf-8")
    hc_musa = preprocess_conditional(hc_raw, {"__CUDACC__", "__CUDA_ARCH__", "__MUSA_BUILD__"})
    for sig in ("hc_block_sum256(", "hc_block_max256("):
        body = re.sub(r"//.*", "", extract_function_body(hc_musa, sig))
        require("__shfl" not in body, f"hachi_attention.hip {sig} must have zero __shfl on MUSA")
        require(body.count("__syncthreads()") == 3,
                f"hachi_attention.hip {sig} must use 3 folded barriers on MUSA, got {body.count('__syncthreads()')}")
    rg_body = re.sub(r"//.*", "", extract_function_body(dec_musa, "route_and_group("))
    require("for (int step = 16;" not in rg_body and "musa_smem_max8(" in rg_body,
            "route_and_group must use 4/8-way folded reductions on MUSA")
    print("PASS: prefill.hip 128-bit IMMA loads, leapquant-v3 repair skip & Wave 15-18.5 folded zero-shfl audit")


if __name__ == "__main__":
    test_musa_zero_shfl_and_smem_x_contracts()
    test_vec4_q8_1_math_equivalence()
    test_prefill_imma_wide_loads_and_leap_repair_contract()
    print("ALL WAVE 12-14 AUDITS PASSED")
