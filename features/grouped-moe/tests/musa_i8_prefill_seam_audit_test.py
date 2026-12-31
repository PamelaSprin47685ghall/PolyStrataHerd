#!/usr/bin/env python3
"""Static & conditional-preprocessor audit for MUSA/HIP/CUDA grouped-moe prefill & GR nofence seams."""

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
        for sym in ("__CUDACC__", "__HIPCC__", "__MUSA_BUILD__", "STRATA_USE_HIP", "STRATA_GPU_METAL"):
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


def test_seams_musa_vs_cuda_vs_hip() -> None:
    from seams_loader import load_grouped_moe_seams_sources
    seams_path = ROOT / "features/grouped-moe/src/seams.cpp"
    raw = load_grouped_moe_seams_sources(seams_path)
    gr_sym = '"_ZN6strata4poly5Qwen49gr_finishERKNS1_9GrWeightsEbPfPvS5_i"'

    # 1. MUSA build: gemm_iq_i8_takes gates strictly on {8,12,13,14,17,18,21,22}, fail-closed i8_prefill,
    #    and registers zero-fence grouped-moe.qwen4-gr-finish.
    musa = preprocess_conditional(raw, {"__CUDACC__", "__MUSA_BUILD__", "HERD_IMMA_REPACK_ENGINE"})
    require('"_ZN6strata7kernels16gemm_iq_i8_takesEii"' in musa,
            "MUSA seams.cpp missing _ZN6strata7kernels16gemm_iq_i8_takesEii seam")
    require("grouped-moe.musa-i8-takes" in musa and "Pad::compiler, true" in musa,
            "MUSA musa-i8-takes seam missing Pad::compiler or grouped_prompt=true")

    takes_body = extract_function_body(musa, "bool musa_i8_takes(")
    require("k <= 0" in takes_body, "musa_i8_takes must reject k <= 0")
    require("type == 8" in takes_body and "k % 32 == 0" in takes_body,
            "musa_i8_takes must gate type 8 on k%32==0")
    for t in ("12", "13", "14", "17", "18", "21", "22"):
        require(f"type == {t}" in takes_body, f"musa_i8_takes missing type {t}")
    require("k % 256 == 0" in takes_body, "musa_i8_takes must gate K-quant & IQ2/IQ3 types on k%256==0")
    for forbidden in ("type == 19", "type == 39", "type == 40", "type == 42"):
        require(forbidden not in takes_body, f"musa_i8_takes must NOT claim unsupported {forbidden}")

    prefill_body = extract_function_body(musa, "bool i8_prefill(")
    prefill_code = re.sub(r"//.*", "", prefill_body)
    require("original_i8_prefill" not in prefill_code,
            "MUSA i8_prefill must NOT fall back to Ampere mma.sync original_i8_prefill!")
    require("return false;" in prefill_code, "MUSA i8_prefill must fail closed returning false")
    require("gm::cuda_prefill_i8(" in prefill_code, "MUSA i8_prefill must call gm::cuda_prefill_i8 unconditionally")

    require(gr_sym in musa and "grouped-moe.qwen4-gr-finish" in musa,
            "MUSA seams.cpp must register grouped-moe.qwen4-gr-finish")
    gr_body = re.sub(r"//.*", "", extract_function_body(musa, "void q4_gr_finish("))
    require("gm::q4_gr_up_nofence(" in gr_body,
            "MUSA q4_gr_finish must dispatch up projection to gm::q4_gr_up_nofence")
    require("gr_q8_cnt_" not in gr_body,
            "MUSA q4_gr_finish must NEVER pass gr_q8_cnt_ (would re-enable __threadfence() path!)")

    # 2. Pure CUDA build: must NOT install musa-i8-takes OR qwen4-gr-finish; preserve original_i8_prefill fallback
    cuda = preprocess_conditional(raw, {"__CUDACC__"})
    require("grouped-moe.musa-i8-takes" not in cuda, "pure CUDA build must NOT register musa-i8-takes")
    require("grouped-moe.qwen4-gr-finish" not in cuda, "pure CUDA build must NOT register qwen4-gr-finish")
    cuda_prefill = extract_function_body(cuda, "bool i8_prefill(")
    require("original_i8_prefill(" in cuda_prefill and "model != Family::none" in cuda_prefill,
            "pure CUDA i8_prefill semantics altered")

    # 3. HIP build: must NOT install musa-i8-takes or MUSA-only qwen4-gr-finish;
    #    must route K-quant dense matrices in routed_prefill to prefill_i8.
    hip = preprocess_conditional(raw, {"STRATA_USE_HIP", "__HIPCC__"})
    require("grouped-moe.musa-i8-takes" not in hip, "HIP build must NOT register musa-i8-takes")
    require("grouped-moe.qwen4-gr-finish" not in hip,
            "HIP build must NOT register MUSA-only qwen4-gr-finish (native RDNA2 GR is faster)")
    hip_rp = extract_function_body(hip, "bool routed_prefill(")
    require("ggml_q4_K" in hip_rp and "ggml_q5_K" in hip_rp and "ggml_q6_K" in hip_rp,
            "HIP routed_prefill must accelerate dense Q4_K/Q5_K/Q6_K matrices")
    print("PASS: grouped-moe seams.cpp MUSA/CUDA/HIP conditional audit")


def test_prefill_hip_musa_smem_caps_and_kquants() -> None:
    prefill_path = ROOT / "features/grouped-moe/src/prefill.hip"
    raw = prefill_path.read_text(encoding="utf-8")
    for label, defs in (("MUSA", {"__CUDACC__", "__MUSA_BUILD__", "HERD_IMMA_REPACK_ENGINE"}), ("HIP", {"__HIPCC__", "STRATA_USE_HIP"})):
        code = preprocess_conditional(raw, defs)
        for t in ("12", "13", "14"):
            require(f"struct Weight<{t}>" in code, f"{label} prefill.hip missing Weight<{t}>")
            require(f"LAUNCH({t}, 32)" in code and f"LAUNCH({t}, 64)" in code,
                    f"{label} prefill.hip missing LAUNCH({t}, 32/64)")
    musa = preprocess_conditional(raw, {"__CUDACC__", "__MUSA_BUILD__", "HERD_IMMA_REPACK_ENGINE"})
    dispatch = extract_function_body(musa, "bool prefill_i8(")
    require("LAUNCH(17, 32)" in dispatch and "LAUNCH(17, 64)" not in dispatch,
            "MUSA prefill.hip must cap Type 17 at Rows=32 for 28 KiB mp_21 SMEM")
    require("LAUNCH(22, 32)" in dispatch and "LAUNCH(22, 64)" not in dispatch,
            "MUSA prefill.hip must cap Type 22 at Rows=32 for 28 KiB mp_21 SMEM")
    require("__dp4a(" in musa, "MUSA prefill.hip must use hardware __dp4a")
    print("PASS: prefill.hip MUSA/HIP K-quant support, 28 KiB SMEM cap and __dp4a audit")


def test_grouped_hip_nofence_quant_contract() -> None:
    grouped_path = ROOT / "features/grouped-moe/src/grouped.hip"
    from seams_loader import expand_local_includes
    raw = expand_local_includes(grouped_path)
    require("device::quantize(" in extract_function_body(raw, "q4_gr_up_q6k_nofence_kernel("),
            "q4_gr_up_q6k_nofence_kernel must reuse epilogue.cuh device::quantize for exact ds.y=sum(x)")
    require("device::quantize(" in extract_function_body(raw, "q4_gr_up_q8_nofence_kernel("),
            "q4_gr_up_q8_nofence_kernel must reuse epilogue.cuh device::quantize for exact ds.y=sum(x)")
    require("__threadfence" not in extract_function_body(raw, "q4_gr_up_q6k_nofence_kernel("),
            "q4_gr_up_q6k_nofence_kernel must have zero __threadfence()")
    require("__threadfence" not in extract_function_body(raw, "q4_gr_up_q8_nofence_kernel("),
            "q4_gr_up_q8_nofence_kernel must have zero __threadfence()")
    print("PASS: grouped.hip zero-fence & exact device::quantize contract audit")


if __name__ == "__main__":
    test_seams_musa_vs_cuda_vs_hip()
    test_prefill_hip_musa_smem_caps_and_kquants()
    test_grouped_hip_nofence_quant_contract()
    print("ALL MUSA/HIP/CUDA WAVE4 SEAM & CONTRACT AUDITS PASSED")
